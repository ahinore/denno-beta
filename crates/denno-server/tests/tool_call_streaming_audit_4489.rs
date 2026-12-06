//! Task 4489 (server 側): tool-calling / structured output / SSE delta 境界の
//! CPU-only 監査。
//!
//! 対象:
//! - `denno_server::extract_tool_calls` (非ストリーミング抽出器) と、それを
//!   delta へ移植した `StreamAssembler` (OpenAI / Anthropic ストリーム)
//! - `crates/denno-server/src/ollama.rs` の `tool_calls_json` / `NdjsonStream`
//! - OpenAI / Anthropic / Ollama の `tools` / `tool_choice` 検証
//!
//! 固定する不変量:
//!
//! 1. tool 引数 JSON の不正 / 切詰め / 深い入れ子 / マルチバイト UTF-8 分割は
//!    panic も 500 も起こさず、既存契約どおり「block 全体を本文テキストとして
//!    残す」に縮退する。完全な block は 1 バイト刻みで届いても同じ値に復元される。
//! 2. `tools: []` + `tool_choice`、未知の `tool_choice` ターゲット、重複ツール名
//!    (Anthropic)、巨大 description (Anthropic)、必須フィールド欠落は、
//!    各プロトコル固有の 4xx 封筒で返る (500 / panic なし)。
//! 3. SSE / NDJSON の tool delta を連結すると、非ストリーミングと同じ引数へ
//!    戻る。OpenAI は `finish_reason: "tool_calls"`、Anthropic は
//!    `stop_reason: "tool_use"`、Ollama は `tool_calls` オブジェクトを返す。
//! 4. テキスト + 複数の並列 tool call を 1 ターンで混在させても、本文と
//!    各引数が独立に保たれる。
//!
//! GPU / 実モデル / 実ネットワークは使わない。ScriptModel 相当の決定論モデルで
//! 生成列を固定し、`taskset -c 0,1` でも安定する (固定 sleep なし)。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use anyhow::Result as AnyResult;
use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_tokenizer, tool_tokenizer_with, DUMMY_EOS, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{extract_tool_calls, AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

// ---------------------------------------------------------------------------
// 決定論モデル (固定トークン列を one-hot で出す)
// ---------------------------------------------------------------------------

/// `ScriptModel` のテストローカル版。コンテキスト長を広くとり、深い入れ子の
/// 引数 (数百トークン) を流せるようにする。prefill も 1 forward として数える。
struct ScriptedModel {
    script: Vec<u32>,
    fallback: u32,
    vocab: usize,
    calls: usize,
}

impl ScriptedModel {
    fn new(script: Vec<u32>, vocab: usize) -> Self {
        Self { script, fallback: 0, vocab, calls: 0 }
    }
}

impl Model for ScriptedModel {
    fn context(&self) -> usize {
        4096
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> AnyResult<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&t) = self.script.get(idx) {
            logits[t as usize] = 5.0;
        }
        if (self.fallback as usize) < self.vocab
            && Some(self.fallback) != self.script.get(idx).copied()
        {
            logits[self.fallback as usize] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

fn app_with(tok: DennoTokenizer, script: Vec<u32>) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptedModel::new(script, 64)),
        tok,
        MODEL,
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

/// 既定の tool 語彙 (TOOL_VOCAB) で app を作る。
fn script_app(script: Vec<u32>) -> Router {
    app_with(tool_tokenizer().unwrap(), script)
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn ids(pieces: &[&str]) -> Vec<u32> {
    pieces.iter().map(|p| tid(p)).collect()
}

/// 1 個の XML tool_call block の piece 列。`value` が None なら引数なし。
fn block_pieces<'a>(name: &'a str, value: Option<&'a str>) -> Vec<&'a str> {
    let mut v = vec![OPEN, "Ċ", "<function=", name, ">", "Ċ"];
    if let Some(val) = value {
        v.extend(["<parameter=", "city", ">", "Ċ", val, "Ċ", "</parameter>", "Ċ"]);
    }
    v.extend(["</function>", "Ċ", CLOSE]);
    v
}

/// 先頭テキスト + 2 個の並列 tool block + EOS。
fn text_two_blocks_script() -> Vec<u32> {
    let mut pieces = vec!["Checking."];
    pieces.extend(block_pieces("get_weather", Some("Tokyo")));
    pieces.extend(block_pieces("run_tool", Some("天気")));
    pieces.push("eos");
    ids(&pieces)
}

/// テキスト → block → テキスト → block → テキスト + EOS (1 ターンに混在)。
fn interleaved_script() -> Vec<u32> {
    let mut pieces = vec!["Checking."];
    pieces.extend(block_pieces("get_weather", Some("Tokyo")));
    pieces.push("Checking.");
    pieces.extend(block_pieces("run_tool", Some("天気")));
    pieces.push("Checking.");
    pieces.push("eos");
    ids(&pieces)
}

// ---------------------------------------------------------------------------
// HTTP / SSE / NDJSON ハーネス
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes).expect("応答バイト列が妥当な UTF-8 ではない")
    }
    fn json(&self) -> Value {
        serde_json::from_str(self.text())
            .unwrap_or_else(|e| panic!("本文が JSON でない ({e}): {:?}", self.text()))
    }
}

async fn call(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    Resp { status, ctype, bytes }
}

fn oa_body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

fn an_body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

fn ol_body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
        "options": {"temperature": 0, "num_predict": 512},
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

fn oa_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }, {
        "type": "function",
        "function": {"name": "run_tool", "description": "Run a tool"}
    }])
}

fn an_tools() -> Value {
    json!([{
        "name": "get_weather",
        "description": "Get current weather",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }, {
        "name": "run_tool",
        "description": "Run a tool",
        "input_schema": {"type": "object", "properties": {}}
    }])
}

/// OpenAI SSE の `data:` 行を JSON chunk 列にする (`[DONE]` と keep-alive は捨てる)。
fn oa_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

#[derive(Debug, Default)]
struct OaAssembled {
    content: String,
    /// index -> (name, arguments の連結)
    calls: BTreeMap<u64, (String, String)>,
    finish: Option<String>,
    order: Vec<u64>,
}

/// OpenAI ストリームを厳密に検証しながら 1 応答へ組み上げる。
fn oa_assemble(text: &str) -> OaAssembled {
    let chunks = oa_chunks(text);
    assert!(!chunks.is_empty(), "chunk が 1 個も無い: {text}");
    let mut a = OaAssembled::default();
    let mut started: Vec<u64> = Vec::new();
    for c in &chunks {
        let choices = c["choices"].as_array().expect("choices が配列でない");
        if choices.is_empty() {
            continue; // usage chunk
        }
        assert_eq!(choices.len(), 1);
        let ch = &choices[0];
        if let Some(t) = ch["delta"]["content"].as_str() {
            a.content.push_str(t);
        }
        if let Some(tcs) = ch["delta"]["tool_calls"].as_array() {
            assert_eq!(tcs.len(), 1, "tool_calls が 1 要素でない: {c}");
            let tc = &tcs[0];
            let idx = tc["index"].as_u64().expect("tool_call.index が無い");
            match tc["function"]["name"].as_str() {
                Some(name) => {
                    assert!(!started.contains(&idx), "index {idx} の start が重複: {c}");
                    started.push(idx);
                    assert!(
                        tc["id"].as_str().map(|s| s.starts_with("call_")).unwrap_or(false),
                        "start chunk の id が call_ で始まらない: {c}"
                    );
                    assert_eq!(tc["type"], "function", "start chunk の type: {c}");
                    assert_eq!(
                        tc["function"]["arguments"], "",
                        "start chunk の arguments は空文字のはず: {c}"
                    );
                    a.calls.insert(idx, (name.to_string(), String::new()));
                    a.order.push(idx);
                }
                None => {
                    assert!(tc.get("id").is_none(), "id が引数 chunk で再送: {c}");
                    assert!(tc.get("type").is_none(), "type が引数 chunk で再送: {c}");
                    assert!(started.contains(&idx), "未 start の index {idx} に引数: {c}");
                    let args = tc["function"]["arguments"]
                        .as_str()
                        .expect("引数 chunk に arguments が無い");
                    a.calls
                        .get_mut(&idx)
                        .expect("start 済み index の引数が引けない")
                        .1
                        .push_str(args);
                }
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            a.finish = Some(f.to_string());
        }
    }
    a
}

/// Anthropic SSE を `(event, data)` 列にする。keep-alive コメント行は捨てる。
fn an_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if line.starts_with(':') {
            continue;
        }
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(pending.is_none(), "event 行が連続: {pending:?}");
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            let name = pending.take().expect("data 行に対応する event 行が無い");
            assert_eq!(name, v["type"].as_str().unwrap_or_default());
            out.push((name, v));
        } else {
            assert!(line.trim().is_empty(), "解釈できない SSE 行: {line:?}");
        }
    }
    assert!(pending.is_none(), "event 行だけのフレームが残った");
    out
}

#[derive(Debug, Default)]
struct AnAssembled {
    text: String,
    /// block index -> (name, partial_json の連結)
    tools: BTreeMap<u64, (String, String)>,
    stop_reason: Option<String>,
    /// start で開いた順
    order: Vec<u64>,
}

fn an_assemble(frames: &[(String, Value)]) -> AnAssembled {
    let mut a = AnAssembled::default();
    let mut open: Option<u64> = None;
    for (ty, ev) in frames {
        match ty.as_str() {
            "content_block_start" => {
                if ev["content_block"]["type"] == "tool_use" {
                    let idx = ev["index"].as_u64().expect("start.index が無い");
                    assert!(open.is_none(), "block が open のまま start: {ev}");
                    let name = ev["content_block"]["name"]
                        .as_str()
                        .expect("tool_use.name が無い")
                        .to_string();
                    assert_eq!(
                        ev["content_block"]["input"],
                        json!({}),
                        "start 時点の input は空 object のはず: {ev}"
                    );
                    a.tools.insert(idx, (name, String::new()));
                    a.order.push(idx);
                    open = Some(idx);
                }
            }
            "content_block_delta" => {
                let idx = ev["index"].as_u64().expect("delta.index が無い");
                match ev["delta"]["type"].as_str() {
                    Some("text_delta") => a
                        .text
                        .push_str(ev["delta"]["text"].as_str().unwrap_or_default()),
                    Some("input_json_delta") => {
                        let o = open.expect("input_json_delta が open block の外");
                        assert_eq!(idx, o, "open block と違う index の delta: {ev}");
                        a.tools
                            .get_mut(&idx)
                            .expect("start 済み tool block が無い")
                            .1
                            .push_str(ev["delta"]["partial_json"].as_str().unwrap_or_default());
                    }
                    other => panic!("未知の delta.type: {other:?}"),
                }
            }
            "content_block_stop" => {
                let idx = ev["index"].as_u64().expect("stop.index が無い");
                if open == Some(idx) {
                    open = None;
                }
            }
            "message_delta" => {
                a.stop_reason = ev["delta"]["stop_reason"].as_str().map(str::to_string);
            }
            _ => {}
        }
    }
    assert!(open.is_none(), "stop されていない tool block が残った");
    a
}

fn ndjson(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {l:?}")))
        .collect()
}

#[derive(Debug, Default)]
struct OlAssembled {
    content: String,
    tool_calls: Vec<Value>,
    done_reason: Option<String>,
}

fn ol_assemble(text: &str) -> OlAssembled {
    let mut a = OlAssembled::default();
    for l in ndjson(text) {
        if l["done"] == true {
            a.done_reason = l["done_reason"].as_str().map(str::to_string);
        } else {
            a.content.push_str(l["message"]["content"].as_str().unwrap_or_default());
            if let Some(tcs) = l["message"]["tool_calls"].as_array() {
                a.tool_calls.extend(tcs.iter().cloned());
            }
        }
    }
    a
}

fn assert_no_fffd(r: &Resp) {
    const FFFD: &[u8] = &[0xEF, 0xBF, 0xBD];
    assert!(
        !r.bytes.windows(FFFD.len()).any(|w| w == FFFD),
        "応答に U+FFFD が含まれる"
    );
    assert!(!r.text().contains('\u{FFFD}'), "応答テキストに U+FFFD が含まれる");
}

// エラー封筒の検証 ---------------------------------------------------------

fn assert_oa_400(r: &Resp, needle: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    let v = r.json();
    let e = &v["error"];
    assert!(e.is_object(), "OpenAI の error が object でない: {v}");
    assert_eq!(e["type"], "invalid_request_error", "type: {v}");
    let msg = e["message"].as_str().unwrap_or_default();
    assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
}

fn assert_an_400(r: &Resp, needle: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    let v = r.json();
    assert_eq!(v["type"], "error", "Anthropic の type: {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
}

// ---------------------------------------------------------------------------
// 1. 引数 JSON の不正 / 切詰め / 深い入れ子 / マルチバイト
// ---------------------------------------------------------------------------

#[test]
fn json_arguments_with_multibyte_and_escapes_roundtrip() {
    // emoji / CJK / エスケープされた引用符・バックスラッシュ / サロゲートペア。
    let args = r#"{"city":"東京🙂","esc":"a\"b\\c","sur":"\ud83d\ude42","n":[-0,1e-9,9007199254740993]}"#;
    let full = format!(
        "前置き\n{OPEN}\n{{\"name\":\"get_weather\",\"arguments\":{args}}}\n{CLOSE}\n後置き"
    );
    let (text, calls) = extract_tool_calls(&full);
    assert_eq!(text, "前置き\n\n後置き");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].input["city"], json!("東京🙂"));
    assert_eq!(calls[0].input["esc"], json!("a\"b\\c"));
    // `\ud83d\ude42` はサロゲートペア -> 🙂 に復元される。
    assert_eq!(calls[0].input["sur"], json!("🙂"));
    assert_eq!(calls[0].input["n"][0], json!(-0.0));
    assert_eq!(calls[0].input["n"][1], json!(1e-9));
    assert_eq!(calls[0].input["n"][2], json!(9007199254740993u64));
}

#[test]
fn truncated_and_malformed_arguments_degrade_to_text() {
    let cases = [
        // 文字列内のエスケープ開始直後
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"x\\",
        // Unicode エスケープ途中
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"x\\u00",
        // サロゲートペアの片割れまで
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"\\ud83d\\",
        // 絵文字の直前で切れる
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{\"s\":\"🙂",
        // close tag の途中
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":{}}\n</tool_ca",
        // 空の function 名 (XML)
        "A<tool_call>\n<function=>\n</function>\n</tool_call>",
        // arguments が非オブジェクト (null)
        "A<tool_call>\n{\"name\":\"f\",\"arguments\":null}\n</tool_call>",
    ];
    for case in cases {
        let (text, calls) = extract_tool_calls(case);
        assert!(calls.is_empty(), "切詰め/不正が call になった: {case:?}");
        assert_eq!(text, case.trim(), "縮退テキストが化けた: {case:?}");
    }
}

fn nested_args(depth: usize) -> String {
    let mut s = String::from("{\"d\":");
    s.push_str(&"[".repeat(depth));
    s.push('0');
    s.push_str(&"]".repeat(depth));
    s.push_str(",\"s\":\"東京🙂\"}");
    s
}

#[test]
fn deeply_nested_arguments_64_exact_and_128_clean() {
    let full64 = format!("{OPEN}\n{{\"name\":\"f\",\"arguments\":{}}}\n{CLOSE}", nested_args(64));
    let (_, calls) = extract_tool_calls(&full64);
    assert_eq!(calls.len(), 1, "深さ 64 が call にならない");
    assert_eq!(calls[0].input["s"], json!("東京🙂"));
    let mut v = &calls[0].input["d"];
    for _ in 0..64 {
        v = &v[0];
    }
    assert_eq!(*v, json!(0));

    // serde_json の再帰上限 (128) に当たる深さは panic せず block を本文へ戻す。
    let full128 = format!("{OPEN}\n{{\"name\":\"f\",\"arguments\":{}}}\n{CLOSE}", nested_args(128));
    let (text, calls) = extract_tool_calls(&full128);
    assert!(calls.is_empty(), "深さ 128 が call になった");
    assert_eq!(text, full128.trim(), "深さ 128 で block が欠落した");
}

// ---------------------------------------------------------------------------
// 2. tools / tool_choice 検証 (プロトコル固有 4xx、500 なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_tool_choice_and_tool_def_validation_is_400() {
    // tools: [] + tool_choice
    let mut body = oa_body(false, Some(json!([])));
    body["tool_choice"] = json!("auto");
    let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
    assert_oa_400(&r, "tool_choice is only allowed when tools are provided");

    // 未知の tool_choice ターゲット
    let mut body = oa_body(false, Some(oa_tools()));
    body["tool_choice"] = json!({"type": "function", "function": {"name": "nope"}});
    let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
    assert_oa_400(&r, "is not defined in tools");

    // 不正な tool_choice 値
    for bad in [json!("bogus"), json!({"type": "function"}), json!(42)] {
        let mut body = oa_body(false, Some(oa_tools()));
        body["tool_choice"] = bad.clone();
        let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "tool_choice = {bad}: {}", r.text());
        assert!(r.json()["error"].is_object(), "封筒が壊れた: {bad}");
    }

    // 必須フィールド欠落 (name 空 / parameters 非 object)
    let body = oa_body(false, Some(json!([{"type": "function", "function": {"name": ""}}])));
    let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
    assert_oa_400(&r, "non-empty string");
    let body = oa_body(
        false,
        Some(json!([{"type": "function", "function": {"name": "f", "parameters": "x"}}])),
    );
    let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
    assert_oa_400(&r, "must be a JSON object");
}

#[tokio::test]
async fn anthropic_tool_choice_and_tool_def_validation_is_400() {
    // tools: [] + tool_choice
    let mut body = an_body(false, Some(json!([])));
    body["tool_choice"] = json!({"type": "auto"});
    let r = call(&script_app(vec![tid("eos")]), "/v1/messages", &body).await;
    assert_an_400(&r, "tool_choice is only allowed when tools are provided");

    // 重複ツール名
    let mut body = an_body(false, Some(an_tools()));
    body["tools"] = json!([
        {"name": "dup", "input_schema": {"type": "object"}},
        {"name": "dup", "input_schema": {"type": "object"}}
    ]);
    let r = call(&script_app(vec![tid("eos")]), "/v1/messages", &body).await;
    assert_an_400(&r, "duplicate tool name");

    // 未知の tool_choice ターゲット
    let mut body = an_body(false, Some(an_tools()));
    body["tool_choice"] = json!({"type": "tool", "name": "nope"});
    let r = call(&script_app(vec![tid("eos")]), "/v1/messages", &body).await;
    assert_an_400(&r, "is not defined in tools");

    // 巨大 description (16 KiB 超)
    let huge = "x".repeat(17 * 1024);
    let body = an_body(
        false,
        Some(json!([{"name": "f", "description": huge, "input_schema": {"type": "object"}}])),
    );
    let r = call(&script_app(vec![tid("eos")]), "/v1/messages", &body).await;
    assert_an_400(&r, "description is too large");

    // 必須フィールド欠落 (input_schema 非 object / name 空)
    let body = an_body(false, Some(json!([{"name": "f", "input_schema": "x"}])));
    let r = call(&script_app(vec![tid("eos")]), "/v1/messages", &body).await;
    assert_an_400(&r, "input_schema must be an object");
    let body = an_body(false, Some(json!([{"name": "  ", "input_schema": {"type": "object"}}])));
    let r = call(&script_app(vec![tid("eos")]), "/v1/messages", &body).await;
    assert_an_400(&r, "non-empty string");
}

#[tokio::test]
async fn openai_accepts_duplicate_and_oversized_defs_without_500() {
    // OpenAI 経路は重複名を受理する既存契約 (Anthropic だけが 400)。
    let body = oa_body(
        false,
        Some(json!([
            {"type": "function", "function": {"name": "f"}},
            {"type": "function", "function": {"name": "f"}}
        ])),
    );
    let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
    assert_eq!(r.status, StatusCode::OK, "重複名で 500/4xx: {}", r.text());

    // 巨大 description も OpenAI は拒否しない (500 にしない)。
    let huge = "x".repeat(32 * 1024);
    let body = oa_body(
        false,
        Some(json!([{"type": "function", "function": {"name": "f", "description": huge}}])),
    );
    let r = call(&script_app(vec![tid("eos")]), "/v1/chat/completions", &body).await;
    assert_eq!(r.status, StatusCode::OK, "巨大 description で 500/4xx: {}", r.text());
}

#[tokio::test]
async fn ollama_empty_or_nonarray_tools_disable_extraction_and_never_500() {
    for tools in [json!([]), json!("nope"), json!([{}]), json!([5])] {
        let body = ol_body(false, Some(tools.clone()));
        let r = call(&script_app(text_two_blocks_script()), "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::OK, "tools = {tools}: {}", r.text());
        let v = r.json();
        assert!(
            v["message"]["tool_calls"].is_null(),
            "tools = {tools} で tool_calls が出た: {v}"
        );
        let content = v["message"]["content"].as_str().unwrap_or_default();
        assert!(
            content.contains(OPEN) && content.contains(CLOSE),
            "tools = {tools} で block が本文に残らない: {v}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. SSE / NDJSON の delta 組み上げ (テキスト + 並列 tool call)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_stream_mixed_text_and_parallel_calls_assemble_exactly() {
    let app = script_app(text_two_blocks_script());
    let r = call(&app, "/v1/chat/completions", &oa_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "OpenAI stream の content-type: {}",
        r.ctype
    );
    let a = oa_assemble(r.text());

    assert_eq!(a.content, "Checking.", "本文: {:?}", a.content);
    assert_eq!(a.finish.as_deref(), Some("tool_calls"));
    assert_eq!(a.order, vec![0, 1], "index が送出順でない: {:?}", a.order);
    assert_eq!(a.calls.len(), 2);
    assert_eq!(a.calls[&0].0, "get_weather");
    assert_eq!(a.calls[&1].0, "run_tool");
    let args0: Value = serde_json::from_str(&a.calls[&0].1).expect("args0 が JSON でない");
    let args1: Value = serde_json::from_str(&a.calls[&1].1).expect("args1 が JSON でない");
    assert_eq!(args0, json!({"city": "Tokyo"}));
    assert_eq!(args1, json!({"city": "天気"}));
}

#[tokio::test]
async fn anthropic_stream_mixed_text_and_parallel_calls_assemble_exactly() {
    let app = script_app(text_two_blocks_script());
    let r = call(&app, "/v1/messages", &an_body(true, Some(an_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = an_frames(r.text());
    let a = an_assemble(&frames);

    assert_eq!(a.text, "Checking.", "本文: {:?}", a.text);
    assert_eq!(a.stop_reason.as_deref(), Some("tool_use"));
    assert_eq!(a.order, vec![1, 2], "tool block index: {:?}", a.order);
    assert_eq!(a.tools.len(), 2);
    assert_eq!(a.tools[&1].0, "get_weather");
    assert_eq!(a.tools[&2].0, "run_tool");
    let input0: Value = serde_json::from_str(&a.tools[&1].1).expect("partial_json0 が JSON でない");
    let input1: Value = serde_json::from_str(&a.tools[&2].1).expect("partial_json1 が JSON でない");
    assert_eq!(input0, json!({"city": "Tokyo"}));
    assert_eq!(input1, json!({"city": "天気"}));
}

#[tokio::test]
async fn ollama_stream_mixed_text_and_parallel_calls_assemble_exactly() {
    let app = script_app(text_two_blocks_script());
    let r = call(&app, "/api/chat", &ol_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = ol_assemble(r.text());

    assert_eq!(a.content, "Checking.", "本文: {:?}", a.content);
    assert_eq!(a.done_reason.as_deref(), Some("stop"));
    assert_eq!(a.tool_calls.len(), 2, "tool_calls: {:?}", a.tool_calls);
    assert_eq!(a.tool_calls[0]["function"]["name"], "get_weather");
    assert_eq!(a.tool_calls[0]["function"]["arguments"], json!({"city": "Tokyo"}));
    assert_eq!(a.tool_calls[1]["function"]["name"], "run_tool");
    assert_eq!(a.tool_calls[1]["function"]["arguments"], json!({"city": "天気"}));
    // block の断片が content に漏れていない。
    assert!(!a.content.contains(OPEN), "block 断片が漏れた: {:?}", a.content);
}

// ---------------------------------------------------------------------------
// 4. マルチバイト UTF-8 をトークン境界で分割
// ---------------------------------------------------------------------------

/// GPT-2 ByteLevel の byte -> unicode 写像 (tokenizers の ByteLevel と同一)。
fn byte_to_unicode_table() -> [char; 256] {
    fn direct(b: u8) -> bool {
        matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
    }
    let mut table = ['\0'; 256];
    for b in 0..=255u8 {
        if direct(b) {
            table[b as usize] = b as char;
        }
    }
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !direct(b) {
            table[b as usize] = char::from_u32(256 + n).expect("byte_to_unicode");
            n += 1;
        }
    }
    table
}

/// 東 (E6 9D B1) / 京 (E4 BA AC) / 🙂 (F0 9F 99 82) の各バイトを別トークンにした
/// トークナイザと、その id を返す。
fn split_tokenizer() -> (DennoTokenizer, [u32; 10]) {
    let table = byte_to_unicode_table();
    let piece = |b: u8| table[b as usize].to_string();
    let extras: Vec<String> = vec![
        piece(0xE6), piece(0x9D), piece(0xB1), // 東
        piece(0xE4), piece(0xBA), piece(0xAC), // 京
        piece(0xF0), piece(0x9F), piece(0x99), piece(0x82), // 🙂
    ];
    let refs: Vec<&str> = extras.iter().map(String::as_str).collect();
    let tok = tool_tokenizer_with(&refs).expect("分割語彙のトークナイザ");
    let ids: [u32; 10] = std::array::from_fn(|i| 40 + i as u32);
    (tok, ids)
}

/// 引数値 "東京🙂" を 10 個のバイトトークンで組んだ tool_call block スクリプト。
fn split_multibyte_script() -> Vec<u32> {
    let (_, b) = split_tokenizer();
    let mut s = ids(&[
        "Checking.", OPEN, "Ċ", "<function=", "get_weather", ">", "Ċ",
        "<parameter=", "city", ">", "Ċ",
    ]);
    s.extend_from_slice(&b);
    s.extend(ids(&["Ċ", "</parameter>", "Ċ", "</function>", "Ċ", CLOSE, "eos"]));
    s
}

#[test]
fn split_pieces_really_split_multibyte() {
    // 前提: 部分バイト単体では文字にならず、連結して初めて完成する。
    let (tok, b) = split_tokenizer();
    assert_eq!(tok.decode(&b[0..3]).expect("decode 東"), "東");
    assert_eq!(tok.decode(&b[3..6]).expect("decode 京"), "京");
    assert_eq!(tok.decode(&b[6..10]).expect("decode emoji"), "🙂");
    assert_ne!(tok.decode(&[b[0]]).expect("decode 1 byte"), "東");
}

#[tokio::test]
async fn openai_stream_multibyte_argument_split_across_tokens() {
    let (tok, _) = split_tokenizer();
    let app = app_with(tok, split_multibyte_script());
    let r = call(&app, "/v1/chat/completions", &oa_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_fffd(&r);
    let a = oa_assemble(r.text());
    assert_eq!(a.finish.as_deref(), Some("tool_calls"));
    assert_eq!(a.calls.len(), 1);
    let args: Value = serde_json::from_str(&a.calls[&0].1).expect("連結 arguments が JSON でない");
    assert_eq!(args, json!({"city": "東京🙂"}), "arguments = {:?}", a.calls[&0].1);
}

#[tokio::test]
async fn anthropic_stream_multibyte_argument_split_across_tokens() {
    let (tok, _) = split_tokenizer();
    let app = app_with(tok, split_multibyte_script());
    let r = call(&app, "/v1/messages", &an_body(true, Some(an_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_fffd(&r);
    let a = an_assemble(&an_frames(r.text()));
    assert_eq!(a.stop_reason.as_deref(), Some("tool_use"));
    assert_eq!(a.tools.len(), 1);
    let input: Value = serde_json::from_str(&a.tools[&1].1).expect("partial_json が JSON でない");
    assert_eq!(input, json!({"city": "東京🙂"}), "partial_json = {:?}", a.tools[&1].1);
}

// ---------------------------------------------------------------------------
// 5. 不正 / 未完結 block のストリーム縮退 (500 / panic なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_stream_malformed_and_incomplete_blocks_degrade_to_text() {
    // 空 function 名 (パース失敗 block)
    let malformed = ids(&[
        "Checking.", OPEN, "Ċ", "<function=", ">", "Ċ", "</function>", "Ċ", CLOSE, "eos",
    ]);
    let app = script_app(malformed);
    let r = call(&app, "/v1/chat/completions", &oa_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = oa_assemble(r.text());
    assert!(a.calls.is_empty(), "不正 block が call になった: {:?}", a.calls);
    assert_eq!(a.finish.as_deref(), Some("stop"));
    assert!(a.content.contains(OPEN), "block が本文に残らない: {:?}", a.content);

    // CLOSE の無い未完結 block
    let incomplete = ids(&[
        "Checking.", OPEN, "Ċ", "<function=", "get_weather", ">", "eos",
    ]);
    let app = script_app(incomplete);
    let r = call(&app, "/v1/chat/completions", &oa_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = oa_assemble(r.text());
    assert!(a.calls.is_empty(), "未完結 block が call になった: {:?}", a.calls);
    assert_eq!(a.finish.as_deref(), Some("stop"));
    assert!(a.content.contains(OPEN), "未完結 block が欠落した: {:?}", a.content);
}

#[tokio::test]
async fn anthropic_stream_malformed_block_degrades_to_text_with_stop_reason() {
    let malformed = ids(&[
        "Checking.", OPEN, "Ċ", "<function=", ">", "Ċ", "</function>", "Ċ", CLOSE, "eos",
    ]);
    let app = script_app(malformed);
    let r = call(&app, "/v1/messages", &an_body(true, Some(an_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = an_assemble(&an_frames(r.text()));
    assert!(a.tools.is_empty(), "不正 block が tool_use になった: {:?}", a.tools);
    // tool_use が 1 個も無いので engine の stop_reason (end_turn) をそのまま使う。
    assert_ne!(a.stop_reason.as_deref(), Some("tool_use"));
    assert!(a.text.contains(OPEN), "block が本文に残らない: {:?}", a.text);
}

// ---------------------------------------------------------------------------
// 6. テキストと tool block が交互に混在する 1 ターン
// ---------------------------------------------------------------------------

/// 非ストリーム / 各ストリームで「テキスト→block→テキスト→block→テキスト」が
/// 本文・引数とも欠落なく復元されること。
#[tokio::test]
async fn interleaved_text_and_calls_are_preserved_across_protocols() {
    let expected_text = "Checking.Checking.Checking.";

    // OpenAI: 非ストリームとのパリティ
    let app = script_app(interleaved_script());
    let r = call(&app, "/v1/chat/completions", &oa_body(false, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let ns = r.json();
    let ns_content = ns["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    let ns_calls = ns["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(ns_calls.len(), 2);
    assert_eq!(ns["choices"][0]["finish_reason"], "tool_calls");

    let app = script_app(interleaved_script());
    let r = call(&app, "/v1/chat/completions", &oa_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = oa_assemble(r.text());
    assert_eq!(a.content, ns_content, "OpenAI 本文が非ストリームと違う");
    assert_eq!(a.content, expected_text);
    assert_eq!(a.finish.as_deref(), Some("tool_calls"));
    assert_eq!(a.order, vec![0, 1], "OpenAI index: {:?}", a.order);
    assert_eq!(
        serde_json::from_str::<Value>(&a.calls[&0].1).unwrap(),
        json!({"city": "Tokyo"})
    );
    assert_eq!(
        serde_json::from_str::<Value>(&a.calls[&1].1).unwrap(),
        json!({"city": "天気"})
    );

    // Anthropic: tool block の index は間に挟まるテキスト block の分だけ飛ぶ。
    let app = script_app(interleaved_script());
    let r = call(&app, "/v1/messages", &an_body(true, Some(an_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = an_assemble(&an_frames(r.text()));
    assert_eq!(a.text, expected_text, "Anthropic 本文: {:?}", a.text);
    assert_eq!(a.stop_reason.as_deref(), Some("tool_use"));
    assert_eq!(a.tools.len(), 2);
    assert_eq!(a.tools[&1].0, "get_weather");
    assert_eq!(a.tools[&3].0, "run_tool", "テキスト block を挟んだ index: {:?}", a.order);
    assert_eq!(
        serde_json::from_str::<Value>(&a.tools[&1].1).unwrap(),
        json!({"city": "Tokyo"})
    );
    assert_eq!(
        serde_json::from_str::<Value>(&a.tools[&3].1).unwrap(),
        json!({"city": "天気"})
    );

    // Ollama: content と tool_calls が 1 行にまとまる。
    let app = script_app(interleaved_script());
    let r = call(&app, "/api/chat", &ol_body(true, Some(oa_tools()))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let a = ol_assemble(r.text());
    assert_eq!(a.content, expected_text, "Ollama 本文: {:?}", a.content);
    assert_eq!(a.done_reason.as_deref(), Some("stop"));
    assert_eq!(a.tool_calls.len(), 2);
    assert_eq!(a.tool_calls[0]["function"]["arguments"], json!({"city": "Tokyo"}));
    assert_eq!(a.tool_calls[1]["function"]["arguments"], json!({"city": "天気"}));
}
