//! Task 4269: streaming tool-call delta fragmentation / malformed JSON recovery
//! audit across the three OpenAI / Anthropic / Ollama compatible surfaces.
//!
//! 監査対象:
//! - OpenAI `/v1/chat/completions` (`src/openai.rs` の `stream_response` /
//!   `OaToolDeltaTranslator`、境界検出は `stream_asm::StreamAssembler`)
//! - Anthropic `/v1/messages` (`StreamAssembler` → Anthropic SSE)
//! - Ollama `/api/chat` (`NdjsonStream` の buffered + `extract_tool_calls`)
//!
//! 固定する不変量:
//! - `<tool_call>` / JSON 引数が 1 バイトずつ (マルチバイト UTF-8 の途中を含む)
//!   届いても欠落・重複せず、引数 JSON が妥当で、CJK / emoji / `\"` /
//!   ネスト `{}` が保存される。
//! - 複数 tool call は index が 0 始まりで単調増加し、id が空でなく相異なる。
//!   終端理由は OpenAI `tool_calls` / Anthropic `tool_use`。
//! - 不正 / 切詰め / 未閉の `<tool_call>` は panic せず 500 も出さず、
//!   ストリームが `[DONE]` / `message_stop` / `done: true` で綺麗に終わる。
//! - think タグはテキストとして保存され、任意のトークン境界で分割しても
//!   後続の `<tool_call>` が正しく解釈される。
//!
//! fixture は `think_tool_parser_4029.rs` / `openai_stream_tools_3291.rs` と同じ
//! (ByteLevel デコーダ + `ScriptModel`)。GPU・ネットワーク・固定ポート・
//! sleep・乱数なしで決定的。engine の数値経路と既定値には触れない。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const EOS_ID: u32 = 12;
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

// ---------------------------------------------------------------------------
// バイトレベル語彙 (任意のバイト境界 / マルチバイト途中で分割できる)
// ---------------------------------------------------------------------------

/// GPT-2 byte-level 写像: 1 バイト -> トークン文字列を構成する 1 文字。
fn bl_char(b: u8) -> char {
    match b {
        0..=32 => char::from_u32(256 + b as u32).unwrap(),
        127..=160 => char::from_u32(289 + (b as u32 - 127)).unwrap(),
        173 => char::from_u32(323).unwrap(),
        _ => char::from_u32(b as u32).unwrap(),
    }
}

/// 生バイト列 -> トークン文字列 (語彙キー)。
fn piece(bs: &[u8]) -> String {
    bs.iter().map(|&b| bl_char(b)).collect()
}

/// 語彙 (トークン文字列, id) と script (id 列) を組み立てる。
fn build_vocab(pieces: &[Vec<u8>]) -> (Vec<(String, u32)>, Vec<u32>) {
    let mut vocab: Vec<(String, u32)> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut next = 0u32;
    for p in pieces {
        let key = piece(p);
        let id = match vocab.iter().find(|(t, _)| *t == key) {
            Some((_, id)) => *id,
            None => {
                if next == EOS_ID {
                    next += 1;
                }
                vocab.push((key, next));
                next += 1;
                next - 1
            }
        };
        ids.push(id);
    }
    vocab.push(("eos".to_string(), EOS_ID));
    (vocab, ids)
}

/// テスト用トークナイザ (`decoder: ByteLevel`)。
fn tokenizer(vocab: &[(String, u32)]) -> DennoTokenizer {
    let mut map = serde_json::Map::new();
    let mut max_id = 0;
    for (t, id) in vocab {
        map.insert(t.clone(), json!(id));
        max_id = max_id.max(*id);
    }
    if !map.contains_key("[UNK]") {
        map.insert("[UNK]".to_string(), json!(max_id + 1));
    }
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {"type": "WordLevel", "vocab": map, "unk_token": "[UNK]"}
    })
    .to_string();
    DennoTokenizer::from_json_str(&tok_json, None).unwrap()
}

/// `ScriptModel` を包み、コンテキスト長を 8192 に広げたモデル
/// (巨大引数 payload も途中で切れないように)。
struct BigContextScript(ScriptModel);

impl Model for BigContextScript {
    fn context(&self) -> usize {
        8192
    }

    fn eos_ids(&self) -> &[u32] {
        self.0.eos_ids()
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.0.forward(tokens, cache)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 8192)
    }
}

fn app(script: Vec<u32>, vocab: &[(String, u32)]) -> Router {
    let mut inner = ScriptModel::new(script, 0);
    inner.vocab = vocab
        .iter()
        .map(|(_, id)| *id as usize + 1)
        .max()
        .unwrap_or(16);
    let model = BigContextScript(inner);
    let tok = tokenizer(vocab);
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

// ---------------------------------------------------------------------------
// 分割ヘルパ
// ---------------------------------------------------------------------------

fn bytes_of(s: &str) -> Vec<Vec<u8>> {
    s.as_bytes().iter().map(|b| vec![*b]).collect()
}

fn chars_of(s: &str) -> Vec<Vec<u8>> {
    s.chars().map(|c| c.to_string().into_bytes()).collect()
}

/// 任意のバイト長で切る (文字境界に丸める)。`n = 1` は 1 バイトずつ。
fn chunks_of(s: &str, n: usize) -> Vec<Vec<u8>> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let mut end = (pos + n).min(bytes.len());
        while end < bytes.len() && !s.is_char_boundary(end) {
            end += 1;
        }
        out.push(bytes[pos..end].to_vec());
        pos = end;
    }
    out
}

/// script を作る (末尾に eos)。
fn app_of(pieces: &[Vec<u8>]) -> Router {
    let (vocab, mut script) = build_vocab(pieces);
    script.push(EOS_ID);
    app(script, &vocab)
}

// ---------------------------------------------------------------------------
// リクエスト / HTTP
// ---------------------------------------------------------------------------

fn openai_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4096,
        "temperature": 0.0,
        "stream": stream,
        "tools": [
            {"type": "function", "function": {
                "name": "get_weather", "description": "Get current weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
            {"type": "function", "function": {
                "name": "run_tool", "description": "Run a tool"}}
        ],
    })
}

fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 4096,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [
            {"name": "get_weather", "description": "Get current weather",
             "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
            {"name": "run_tool", "description": "Run a tool",
             "input_schema": {"type": "object", "properties": {}}}
        ],
    })
}

fn ollama_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
        "options": {"temperature": 0, "num_predict": 4096},
        "tools": [
            {"type": "function", "function": {
                "name": "get_weather", "description": "Get current weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
            {"type": "function", "function": {
                "name": "run_tool", "description": "Run a tool"}}
        ],
    })
}

async fn post(app: &Router, uri: &str, body: &Value) -> (StatusCode, String, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).expect("応答本文が UTF-8 でない");
    (status, ct, text)
}

// ---------------------------------------------------------------------------
// OpenAI SSE の組み上げ
// ---------------------------------------------------------------------------

fn openai_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data 行が JSON でない"))
        .collect()
}

fn openai_has_done(text: &str) -> bool {
    text.lines()
        .any(|l| l.strip_prefix("data: ").map(str::trim) == Some("[DONE]"))
}

/// `call_` + 24 桁の小文字 hex か。
fn is_call_id(s: &str) -> bool {
    s.strip_prefix("call_")
        .map(|h| {
            h.len() == 24
                && h.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .unwrap_or(false)
}

#[derive(Default, Debug)]
struct OaAssembled {
    content: String,
    /// index -> (id, name, arguments)
    calls: BTreeMap<u64, (String, String, String)>,
    order: Vec<u64>,
    starts: usize,
    finish: Option<String>,
    finish_chunks: usize,
    last_tool_at: Option<usize>,
    finish_at: Option<usize>,
}

fn assemble_openai(text: &str) -> OaAssembled {
    let chunks = openai_chunks(text);
    assert!(!chunks.is_empty(), "chunk が 1 個も無い: {text}");
    let mut a = OaAssembled::default();
    let mut started: Vec<u64> = Vec::new();
    for (n, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk {n}: {c}");
        let choices = c["choices"].as_array().expect("choices が配列でない");
        if choices.is_empty() {
            continue;
        }
        assert_eq!(choices.len(), 1, "chunk {n}: choices 長が 1 でない");
        let ch = &choices[0];
        let delta = &ch["delta"];
        if let Some(s) = delta["content"].as_str() {
            a.content.push_str(s);
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            a.last_tool_at = Some(n);
            assert_eq!(tcs.len(), 1, "chunk {n}: tool_calls が 1 要素でない: {c}");
            let tc = &tcs[0];
            let index = tc["index"].as_u64().expect("tool_call に index が無い");
            if tc["function"]["name"].is_string() {
                assert!(
                    !started.contains(&index),
                    "index {index} の start が重複: {c}"
                );
                started.push(index);
                a.starts += 1;
                let id = tc["id"].as_str().expect("start chunk に id が無い");
                assert!(is_call_id(id), "id の形が OpenAI 互換でない: {id}");
                assert_eq!(tc["type"], "function", "start chunk の type: {c}");
                assert_eq!(
                    tc["function"]["arguments"], "",
                    "start chunk の arguments は空文字のはず: {c}"
                );
                a.calls.insert(
                    index,
                    (
                        id.to_string(),
                        tc["function"]["name"].as_str().unwrap().to_string(),
                        String::new(),
                    ),
                );
                a.order.push(index);
            } else {
                assert!(tc.get("id").is_none(), "id が引数 chunk で再送: {c}");
                assert!(tc.get("type").is_none(), "type が引数 chunk で再送: {c}");
                assert!(
                    started.contains(&index),
                    "start していない index {index} に引数: {c}"
                );
                let args = tc["function"]["arguments"]
                    .as_str()
                    .expect("引数 chunk に arguments が無い");
                a.calls
                    .get_mut(&index)
                    .expect("start 済み index の引数が引けない")
                    .2
                    .push_str(args);
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            a.finish_chunks += 1;
            a.finish = Some(f.to_string());
            a.finish_at = Some(n);
        }
    }
    a
}

/// (name, parsed arguments) を index 順に。
fn oa_calls(a: &OaAssembled) -> Vec<(String, Value)> {
    a.calls
        .values()
        .map(|(_, n, args)| {
            let parsed: Value = serde_json::from_str(args)
                .unwrap_or_else(|e| panic!("arguments が JSON でない ({e}): {args:?}"));
            (n.clone(), parsed)
        })
        .collect()
}

async fn openai_stream(pieces: &[Vec<u8>], max_tokens: usize) -> (OaAssembled, String) {
    let app = app_of(pieces);
    let mut body = openai_body(true);
    body["max_tokens"] = json!(max_tokens);
    let (status, ct, text) = post(&app, "/v1/chat/completions", &body).await;
    assert_eq!(status, StatusCode::OK, "stream が OK でない: {text}");
    assert!(ct.starts_with("text/event-stream"), "content-type = {ct}");
    assert!(!text.contains('\u{FFFD}'), "SSE 本文に U+FFFD が混入");
    (assemble_openai(&text), text)
}

// ---------------------------------------------------------------------------
// Anthropic SSE の組み上げ
// ---------------------------------------------------------------------------

fn sse_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| serde_json::from_str::<Value>(d).expect("SSE data 行が JSON でない"))
        .collect()
}

fn text_deltas(events: &[Value]) -> String {
    let mut out = String::new();
    for ev in events {
        if ev["type"] == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(
                ev["delta"]["text"]
                    .as_str()
                    .expect("text_delta に text が無い"),
            );
        }
    }
    out
}

fn tool_uses(events: &[Value]) -> Vec<(String, String, Value)> {
    let mut current: Option<(String, String)> = None;
    let mut out = Vec::new();
    for ev in events {
        match ev["type"].as_str().unwrap_or_default() {
            "content_block_start" => {
                current = if ev["content_block"]["type"] == "tool_use" {
                    Some((
                        ev["content_block"]["id"].as_str().unwrap().to_string(),
                        ev["content_block"]["name"].as_str().unwrap().to_string(),
                    ))
                } else {
                    None
                };
            }
            "content_block_delta" if ev["delta"]["type"] == "input_json_delta" => {
                let parsed: Value =
                    serde_json::from_str(ev["delta"]["partial_json"].as_str().unwrap())
                        .expect("partial_json が JSON でない");
                let (id, name) = current.clone().expect("tool_use 外の input_json_delta");
                out.push((id, name, parsed));
            }
            "content_block_stop" => current = None,
            _ => {}
        }
    }
    out
}

fn stop_reason(events: &[Value]) -> String {
    events
        .iter()
        .find(|e| e["type"] == "message_delta")
        .expect("message_delta が無い")["delta"]["stop_reason"]
        .as_str()
        .expect("stop_reason が文字列でない")
        .to_string()
}

fn assert_anthropic_invariants(events: &[Value]) {
    assert_eq!(events.first().unwrap()["type"], "message_start");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    let count = |ty: &str| events.iter().filter(|e| e["type"] == ty).count();
    assert_eq!(count("message_start"), 1);
    assert_eq!(count("message_stop"), 1);
    assert_eq!(count("message_delta"), 1);
    let mut open: Vec<u64> = Vec::new();
    let mut tool_blocks = 0usize;
    for ev in events {
        match ev["type"].as_str().unwrap() {
            "content_block_start" => {
                let idx = ev["index"].as_u64().expect("start に index が無い");
                open.push(idx);
                if ev["content_block"]["type"] == "tool_use" {
                    tool_blocks += 1;
                    assert!(ev["content_block"]["id"]
                        .as_str()
                        .unwrap()
                        .starts_with("toolu_"));
                }
            }
            "content_block_delta" => {
                let idx = ev["index"].as_u64().unwrap();
                assert!(open.contains(&idx), "closed block {idx} への delta: {ev}");
            }
            "content_block_stop" => {
                let idx = ev["index"].as_u64().unwrap();
                let pos = open
                    .iter()
                    .position(|&i| i == idx)
                    .unwrap_or_else(|| panic!("未 open の block {idx} を stop: {ev}"));
                open.remove(pos);
            }
            _ => {}
        }
    }
    assert!(open.is_empty(), "stop されていない block: {open:?}");
    if tool_blocks > 0 {
        assert_eq!(stop_reason(events), "tool_use");
    } else {
        assert_ne!(stop_reason(events), "tool_use");
    }
}

async fn anthropic_stream(pieces: &[Vec<u8>], max_tokens: usize) -> (Vec<Value>, String) {
    let app = app_of(pieces);
    let mut body = anthropic_body(true);
    body["max_tokens"] = json!(max_tokens);
    let (status, ct, text) = post(&app, "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "stream が OK でない: {text}");
    assert!(ct.starts_with("text/event-stream"), "content-type = {ct}");
    assert!(!text.contains('\u{FFFD}'), "SSE 本文に U+FFFD が混入");
    let events = sse_events(&text);
    assert_anthropic_invariants(&events);
    (events, text)
}

// ---------------------------------------------------------------------------
// Ollama NDJSON の組み上げ
// ---------------------------------------------------------------------------

fn ndjson_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {l:?}"))
        })
        .collect()
}

#[derive(Default, Debug)]
struct OlAssembled {
    content: String,
    calls: Vec<(String, Value)>,
    done_seen: bool,
    last_is_done: bool,
    done_reason: String,
}

fn assemble_ollama(text: &str) -> OlAssembled {
    let lines = ndjson_lines(text);
    assert!(!lines.is_empty(), "NDJSON が空");
    let mut a = OlAssembled::default();
    for (n, v) in lines.iter().enumerate() {
        if let Some(c) = v["message"]["content"].as_str() {
            a.content.push_str(c);
        }
        if let Some(tcs) = v["message"]["tool_calls"].as_array() {
            for tc in tcs {
                let name = tc["function"]["name"]
                    .as_str()
                    .unwrap_or_else(|| panic!("tool_call に name が無い: {tc}"))
                    .to_string();
                let args = tc["function"]["arguments"].clone();
                assert!(
                    args.is_object(),
                    "Ollama の arguments は object のはず: {tc}"
                );
                a.calls.push((name, args));
            }
        }
        if v["done"] == json!(true) {
            a.done_seen = true;
            a.last_is_done = n + 1 == lines.len();
            a.done_reason = v["done_reason"].as_str().unwrap_or_default().to_string();
        }
    }
    a
}

async fn ollama_stream(pieces: &[Vec<u8>], max_tokens: usize) -> OlAssembled {
    let app = app_of(pieces);
    let mut body = ollama_body(true);
    body["options"]["num_predict"] = json!(max_tokens);
    let (status, ct, text) = post(&app, "/api/chat", &body).await;
    assert_eq!(status, StatusCode::OK, "stream が OK でない: {text}");
    assert!(
        ct.starts_with("application/x-ndjson"),
        "content-type = {ct}"
    );
    assert!(!text.contains('\u{FFFD}'), "NDJSON 本文に U+FFFD が混入");
    assemble_ollama(&text)
}

// ---------------------------------------------------------------------------
// ツールブロック / 期待値ヘルパ
// ---------------------------------------------------------------------------

fn block(name: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("{OPEN}\n<function={name}>\n");
    for (k, v) in params {
        s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    s.push_str(&format!("</function>\n{CLOSE}"));
    s
}

/// 非ストリーミング抽出器の期待値 (テキスト, [(name, input)])。
fn expected(full: &str) -> (String, Vec<(String, Value)>) {
    let (text, calls) = denno_server::extract_tool_calls(full);
    (text, calls.into_iter().map(|c| (c.name, c.input)).collect())
}

// ---------------------------------------------------------------------------
// 1. OpenAI: 1 バイト分割 + マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_single_byte_utf8_split_inside_tool_call() {
    let full = format!(
        "前置き\n{}\n後置き",
        block("get_weather", &[("city", "東京🙂")])
    );
    let (st, raw) = openai_stream(&bytes_of(&full), 4096).await;

    assert!(openai_has_done(&raw), "末尾に [DONE] が無い");
    let (expect_text, _expect_calls) = expected(&full);
    assert_eq!(st.content, expect_text, "テキストが抽出器と不一致");
    assert_eq!(st.calls.len(), 1, "call 数: {:?}", st.calls);
    assert_eq!(st.order, vec![0], "index: {:?}", st.order);
    assert_eq!(
        oa_calls(&st),
        vec![("get_weather".to_string(), json!({"city": "東京🙂"}))]
    );
    assert_eq!(st.finish.as_deref(), Some("tool_calls"));
    assert_eq!(st.finish_chunks, 1, "finish chunk が 1 個でない");
    // 各 call の id は空でなく相異なる
    let ids: Vec<&String> = st.calls.values().map(|(id, _, _)| id).collect();
    assert!(ids.iter().all(|id| is_call_id(id)));
    assert_eq!(ids.len(), 1);
}

#[tokio::test]
async fn openai_escaped_quotes_and_nested_braces() {
    // 引数 JSON の文字列内に `\"` とネストした `{}` / `[]` を含める。
    let nested = r#"{"a":"b\"c","n":{"x":[1,2]}}"#;
    let quoted = r#""say \"hi\" 東京""#;
    let full = format!(
        "{}\n{}",
        block("get_weather", &[("city", nested), ("note", quoted)]),
        "tail"
    );
    for pieces in [bytes_of(&full), chunks_of(&full, 3)] {
        let (st, raw) = openai_stream(&pieces, 4096).await;
        assert!(openai_has_done(&raw));
        let (expect_text, expect_calls) = expected(&full);
        assert_eq!(st.content, expect_text);
        assert_eq!(st.calls.len(), 1);
        assert_eq!(oa_calls(&st), expect_calls, "引数が抽出器と不一致");
        let parsed = &oa_calls(&st)[0].1;
        assert_eq!(parsed["city"], json!({"a": "b\"c", "n": {"x": [1, 2]}}));
        assert_eq!(parsed["note"], json!("say \"hi\" 東京"));
        assert_eq!(st.finish.as_deref(), Some("tool_calls"));
    }
}

// ---------------------------------------------------------------------------
// 2. OpenAI: 複数連続 tool call
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_multiple_sequential_calls_are_distinct_and_monotonic() {
    let full = format!(
        "A\n{}\nB\n{}\nC",
        block("get_weather", &[("city", "東京")]),
        block("run_tool", &[])
    );
    let (st, raw) = openai_stream(&chars_of(&full), 4096).await;

    assert!(openai_has_done(&raw));
    let (expect_text, expect_calls) = expected(&full);
    assert_eq!(st.content, expect_text);
    assert_eq!(st.order, vec![0, 1], "index が 0 始まりの連番でない");
    assert_eq!(st.starts, 2);
    assert_eq!(st.calls.len(), 2);
    assert_eq!(oa_calls(&st), expect_calls);
    assert_eq!(st.finish.as_deref(), Some("tool_calls"));
    assert_eq!(st.finish_chunks, 1);
    assert!(
        st.finish_at.unwrap() > st.last_tool_at.unwrap(),
        "finish が tool より前"
    );

    let ids: Vec<String> = st.calls.values().map(|(id, _, _)| id.clone()).collect();
    assert!(ids.iter().all(|id| is_call_id(id)), "id の形: {ids:?}");
    let mut uniq = ids.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), ids.len(), "id が重複: {ids:?}");
}

// ---------------------------------------------------------------------------
// 3. OpenAI: 不正 / 切詰め JSON は panic せず綺麗に終わる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_unclosed_tool_call_at_eof_terminates_cleanly() {
    let full = format!("A{OPEN}\n<function=get_weather>\n<parameter=city>\n東京🙂");
    let pieces = bytes_of(&full);
    let n = pieces.len();
    let (st, raw) = openai_stream(&pieces, n).await;

    assert!(openai_has_done(&raw), "切詰めでも [DONE] が要る");
    assert!(
        st.calls.is_empty(),
        "未閉 block を tool call にしてはいけない"
    );
    assert_ne!(st.finish.as_deref(), Some("tool_calls"));
    // 未完結 block は本文として残る (先頭 trim のみ)
    assert_eq!(st.content, full.trim());
    assert_eq!(st.finish_chunks, 1);
}

#[tokio::test]
async fn openai_invalid_json_inside_tag_becomes_text() {
    let full = format!("A{OPEN}\n{{not valid json}}\n{CLOSE}B");
    let (st, raw) = openai_stream(&chars_of(&full), 4096).await;

    assert!(openai_has_done(&raw));
    assert!(
        st.calls.is_empty(),
        "不正 JSON を tool call にしてはいけない"
    );
    let (expect_text, expect_calls) = expected(&full);
    assert!(expect_calls.is_empty());
    assert_eq!(st.content, expect_text);
    assert_ne!(st.finish.as_deref(), Some("tool_calls"));
}

// ---------------------------------------------------------------------------
// 4. OpenAI: 巨大引数 payload (panic / OOB しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_json_format_tool_call_with_nested_braces() {
    // JSON 形式 (`<tool_call>{"name":...,"arguments":{...}}</tool_call>`) を
    // 1 バイトずつ流す。文字列内の `\"` とネスト `{}` / `[]` が保存される。
    let inner = r#"{"name": "get_weather", "arguments": {"city": "東京🙂", "meta": {"q": "a\"b", "xs": [1, {"y": 2}]}}}"#;
    let full = format!("A{OPEN}{inner}{CLOSE}B");
    for pieces in [bytes_of(&full), chunks_of(&full, 3)] {
        let (st, raw) = openai_stream(&pieces, 4096).await;
        assert!(openai_has_done(&raw));
        let (expect_text, expect_calls) = expected(&full);
        assert_eq!(st.content, expect_text);
        assert_eq!(st.calls.len(), 1);
        assert_eq!(oa_calls(&st), expect_calls);
        assert_eq!(st.finish.as_deref(), Some("tool_calls"));
        let args = &oa_calls(&st)[0].1;
        assert_eq!(args["city"], json!("東京🙂"));
        assert_eq!(args["meta"], json!({"q": "a\"b", "xs": [1, {"y": 2}]}));
    }
}

#[tokio::test]
async fn openai_huge_argument_payload_is_parsed_or_text_without_panic() {
    let big = "x".repeat(1200);
    let full = format!("{}\n{}", block("get_weather", &[("city", &big)]), "z");
    let (st, raw) = openai_stream(&bytes_of(&full), 4096).await;

    assert!(openai_has_done(&raw));
    let (expect_text, expect_calls) = expected(&full);
    assert_eq!(st.content, expect_text);
    assert_eq!(st.calls.len(), 1);
    assert_eq!(oa_calls(&st), expect_calls);
    assert_eq!(st.finish.as_deref(), Some("tool_calls"));
}

// ---------------------------------------------------------------------------
// 5. Anthropic: 1 バイト分割 + マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_single_byte_utf8_split_inside_tool_call() {
    let full = format!(
        "前置き\n{}\n後置き",
        block("get_weather", &[("city", "東京🙂")])
    );
    let (events, _raw) = anthropic_stream(&bytes_of(&full), 4096).await;

    let (expect_text, _expect_calls) = expected(&full);
    assert_eq!(
        text_deltas(&events),
        expect_text,
        "テキストが抽出器と不一致"
    );
    let uses = tool_uses(&events);
    assert_eq!(uses.len(), 1, "tool_use 数: {uses:?}");
    assert_eq!(uses[0].1, "get_weather");
    assert_eq!(uses[0].2, json!({"city": "東京🙂"}));
    assert!(uses[0].0.starts_with("toolu_"));
    assert_eq!(stop_reason(&events), "tool_use");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
}

#[tokio::test]
async fn anthropic_multiple_tool_use_have_distinct_ids() {
    let full = format!(
        "A\n{}\nB\n{}\nC",
        block("get_weather", &[("city", "東京")]),
        block("run_tool", &[])
    );
    let (events, _raw) = anthropic_stream(&chars_of(&full), 4096).await;

    let (expect_text, expect_calls) = expected(&full);
    assert_eq!(text_deltas(&events), expect_text);
    let uses = tool_uses(&events);
    assert_eq!(uses.len(), 2, "tool_use 数: {uses:?}");
    assert_eq!(
        uses.iter().map(|(_, n, _)| n.clone()).collect::<Vec<_>>(),
        vec!["get_weather".to_string(), "run_tool".to_string()]
    );
    assert_eq!(uses[0].2, expect_calls[0].1);
    assert_eq!(uses[1].2, expect_calls[1].1);
    let mut ids: Vec<&String> = uses.iter().map(|(id, _, _)| id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 2, "tool_use id が重複: {uses:?}");
    assert_eq!(stop_reason(&events), "tool_use");
}

#[tokio::test]
async fn anthropic_unclosed_tool_call_ends_with_message_stop() {
    let full = format!("A{OPEN}\n<function=get_weather>\n<parameter=city>\n東京🙂");
    let pieces = bytes_of(&full);
    let n = pieces.len();
    let (events, _raw) = anthropic_stream(&pieces, n).await;

    assert!(
        tool_uses(&events).is_empty(),
        "未閉 block を tool_use にしてはいけない"
    );
    assert_ne!(stop_reason(&events), "tool_use");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    assert_eq!(text_deltas(&events), full.trim());
}

#[tokio::test]
async fn anthropic_invalid_json_block_becomes_text() {
    let full = format!("A{OPEN}\n{{broken: }}\n{CLOSE}B");
    let (events, _raw) = anthropic_stream(&chars_of(&full), 4096).await;

    assert!(tool_uses(&events).is_empty());
    let (expect_text, expect_calls) = expected(&full);
    assert!(expect_calls.is_empty());
    assert_eq!(text_deltas(&events), expect_text);
    assert_ne!(stop_reason(&events), "tool_use");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
}

// ---------------------------------------------------------------------------
// 6. Ollama: 1 バイト分割 + マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_single_byte_utf8_split_inside_tool_call() {
    let full = format!(
        "前置き\n{}\n後置き",
        block("get_weather", &[("city", "東京🙂")])
    );
    let a = ollama_stream(&bytes_of(&full), 4096).await;

    assert!(a.done_seen && a.last_is_done, "done: true が最終行でない");
    let (expect_text, expect_calls) = expected(&full);
    assert_eq!(a.content, expect_text, "テキストが抽出器と不一致");
    assert_eq!(a.calls, expect_calls, "tool_calls が抽出器と不一致");
    assert_eq!(a.calls.len(), 1);
    assert_eq!(a.calls[0].0, "get_weather");
    assert_eq!(a.calls[0].1, json!({"city": "東京🙂"}));
}

#[tokio::test]
async fn ollama_multiple_tool_calls_in_one_message() {
    let full = format!(
        "A\n{}\nB\n{}\nC",
        block("get_weather", &[("city", "東京")]),
        block("run_tool", &[])
    );
    let a = ollama_stream(&chars_of(&full), 4096).await;

    assert!(a.done_seen && a.last_is_done);
    let (expect_text, expect_calls) = expected(&full);
    assert_eq!(a.content, expect_text);
    assert_eq!(a.calls, expect_calls);
    assert_eq!(a.calls.len(), 2);
}

#[tokio::test]
async fn ollama_truncated_tool_call_terminates_with_done_true() {
    let full = format!("A{OPEN}\n<function=get_weather>\n<parameter=city>\n東京🙂");
    let pieces = bytes_of(&full);
    let n = pieces.len();
    let a = ollama_stream(&pieces, n).await;

    assert!(
        a.done_seen && a.last_is_done,
        "切詰めでも done: true が要る"
    );
    assert!(
        a.calls.is_empty(),
        "未閉 block を tool_calls にしてはいけない"
    );
    assert_eq!(a.content, full.trim());
}

#[tokio::test]
async fn ollama_invalid_json_block_becomes_text() {
    let full = format!("A{OPEN}\n{{not json}}\n{CLOSE}B");
    let a = ollama_stream(&chars_of(&full), 4096).await;

    assert!(a.done_seen && a.last_is_done);
    assert!(a.calls.is_empty());
    let (expect_text, expect_calls) = expected(&full);
    assert!(expect_calls.is_empty());
    assert_eq!(a.content, expect_text);
}

// ---------------------------------------------------------------------------
// 7. think タグ + 後続 tool_call を任意のトークン境界で分割
// ---------------------------------------------------------------------------

#[tokio::test]
async fn think_then_tool_openai_across_arbitrary_boundaries() {
    let full = format!(
        "前置き\n思考: 日本語テキストと絵文字🙂\n</think>\n{}\n末尾",
        block("get_weather", &[("city", "京都🙂")])
    );
    for pieces in [bytes_of(&full), chars_of(&full), chunks_of(&full, 3)] {
        let (st, raw) = openai_stream(&pieces, 4096).await;
        assert!(openai_has_done(&raw));
        let (expect_text, expect_calls) = expected(&full);
        // think タグはテキストとして保存される (抽出器と同一)
        assert_eq!(st.content, expect_text);
        assert!(
            st.content.contains("思考"),
            "think 本文が欠落: {:?}",
            st.content
        );
        assert!(!st.content.contains(OPEN), "tool タグ片が本文へ漏れた");
        assert_eq!(oa_calls(&st), expect_calls);
        assert_eq!(st.finish.as_deref(), Some("tool_calls"));
    }
}

#[tokio::test]
async fn think_then_tool_anthropic_across_arbitrary_boundaries() {
    let full = format!(
        "前置き\n思考: 日本語🙂\n</think>\n{}\n末尾",
        block("get_weather", &[("city", "京都🙂")])
    );
    for pieces in [bytes_of(&full), chars_of(&full), chunks_of(&full, 4)] {
        let (events, _raw) = anthropic_stream(&pieces, 4096).await;
        let (expect_text, expect_calls) = expected(&full);
        assert_eq!(text_deltas(&events), expect_text);
        assert!(text_deltas(&events).contains("思考"));
        let uses = tool_uses(&events);
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].2, expect_calls[0].1);
        assert_eq!(stop_reason(&events), "tool_use");
    }
}

#[tokio::test]
async fn think_then_tool_ollama_across_arbitrary_boundaries() {
    let full = format!(
        "前置き\n思考: 日本語🙂\n</think>\n{}\n末尾",
        block("get_weather", &[("city", "京都🙂")])
    );
    for pieces in [bytes_of(&full), chars_of(&full), chunks_of(&full, 2)] {
        let a = ollama_stream(&pieces, 4096).await;
        assert!(a.done_seen && a.last_is_done);
        let (expect_text, expect_calls) = expected(&full);
        assert_eq!(a.content, expect_text);
        assert!(a.content.contains("思考"));
        assert_eq!(a.calls, expect_calls);
    }
}
