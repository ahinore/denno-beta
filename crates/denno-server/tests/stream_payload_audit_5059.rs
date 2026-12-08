//! task 5059: denno-server の OpenAI / Anthropic / Ollama ストリーミングと
//! tool-call 引数集約・ペイロード境界の敵対的 CPU 監査。
//!
//! 対象 (すべて in-process の `tower::oneshot`、GPU / 実モデル / 実ソケット不使用):
//! - OpenAI `/v1/chat/completions` (SSE, `delta.tool_calls` の引数集約)
//! - Anthropic `/v1/messages` (SSE, `tool_use` block の `input_json_delta`)
//! - Ollama `/api/chat` (NDJSON, `message.tool_calls` のオブジェクト引数)
//! - リクエスト本文の `Content-Length` / chunked 上限、`Authorization` / `x-api-key`
//! - ストリーム途中のクライアント切断によるスロット解放
//!
//! 固定する契約:
//! 1. 1 ターンに複数の tool call を出すと、OpenAI は `index` 0,1.. で各引数を
//!    独立に集約でき、`finish_reason` は `tool_calls`。Anthropic は tool_use block の
//!    `input_json_delta` を連結すると各 `input` に戻り、`stop_reason` は `tool_use`。
//!    Ollama は `message.tool_calls[]` に `arguments` オブジェクトを並べる。
//! 2. 空 block (`<tool_call></tool_call>`) は tool call にせず本文テキストとして
//!    残す (空の `tool_calls` を 1 件も出さない)。重複した完全 block は 2 件とも
//!    独立した tool call になる (黙って 1 件へ潰さない)。
//! 3. 深すぎる JSON 引数 (深さ 200) は serde の再帰上限でパースに失敗し、
//!    block 全体が本文へ縮退する (panic / 500 / 無言切断にしない)。
//! 4. `Content-Length` が上限超過の要求は読み込み前に 413、`Content-Length` を
//!    持たない chunked ボディも上限超過で 413。どちらも経路固有の JSON 封筒。
//! 5. 不正 / 欠落した `Authorization` / `x-api-key` は 401 で fail-closed。
//!    非 UTF-8 ヘッダ・別スキーム (`Basic`) も panic せず 401。
//! 6. ストリーム途中でクライアントが切断すると、有限時間でスロットが解放され
//!    (`in_flight == 0`)、後続リクエストが完了する。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const EOS_ID: u32 = 12;
const CONTEXT: usize = 40_000;
const OA_CHAT: &str = "/v1/chat/completions";
const ANTHROPIC: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";

// ---------------------------------------------------------------------------
// バイトレベル語彙 (任意のバイト列をトークン化し、任意の境界で delta 分割する)
// ---------------------------------------------------------------------------

fn bl_char(b: u8) -> char {
    match b {
        0..=32 => char::from_u32(256 + b as u32).unwrap(),
        127..=160 => char::from_u32(289 + (b as u32 - 127)).unwrap(),
        173 => char::from_u32(323).unwrap(),
        _ => char::from_u32(b as u32).unwrap(),
    }
}

fn piece(bs: &[u8]) -> String {
    bs.iter().map(|&b| bl_char(b)).collect()
}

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

fn vocab_len_of(vocab: &[(String, u32)]) -> usize {
    vocab
        .iter()
        .map(|(_, id)| *id as usize + 2)
        .max()
        .unwrap_or(16)
        .max(EOS_ID as usize + 1)
}

/// script の id 列を 1 forward ごとに 1 個ずつ出力するモデル。
/// `forwards` があれば forward 回数を数える (切断テスト用)。
struct ResetScript {
    script: Vec<u32>,
    vocab: usize,
    calls: usize,
    forwards: Option<Arc<AtomicUsize>>,
}

impl Model for ResetScript {
    fn context(&self) -> usize {
        CONTEXT
    }
    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        if let Some(n) = &self.forwards {
            n.fetch_add(1, Ordering::SeqCst);
        }
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&t) = self.script.get(idx) {
            logits[t as usize] = 5.0;
        }
        Ok(logits)
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

/// 1 forward あたり `delay` だけ眠る、EOS を出さないモデル (切断テスト用)。
struct SlowModel {
    token: u32,
    vocab: usize,
    delay: Duration,
    forwards: Arc<AtomicUsize>,
}

impl Model for SlowModel {
    fn context(&self) -> usize {
        CONTEXT
    }
    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        self.forwards.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        let mut logits = vec![0.0f32; self.vocab];
        logits[self.token as usize] = 5.0;
        Ok(logits)
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

fn state_from_model(
    model: Box<dyn Model>,
    tok: DennoTokenizer,
    api_key: Option<String>,
) -> Arc<AppState> {
    let engine = Engine::from_parts(model, tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

/// 生成テキストを `chunk` バイト刻みのトークン列で出し、末尾に EOS を足す Router。
fn app_of_chunks(text: &str, chunk: usize) -> Router {
    let bytes = text.as_bytes();
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let end = (pos + chunk).min(bytes.len());
        parts.push(bytes[pos..end].to_vec());
        pos = end;
    }
    let (vocab, mut script) = build_vocab(&parts);
    script.push(EOS_ID);
    let model = ResetScript {
        script,
        vocab: vocab_len_of(&vocab),
        calls: 0,
        forwards: None,
    };
    denno_server::router(state_from_model(Box::new(model), tokenizer(&vocab), None))
}

/// 任意テキストを 1 トークンで出す Router (フレーミング検査用)。
fn _app_of_text(text: &str) -> Router {
    app_of_chunks(text, text.len().max(1))
}

fn dummy_state(api_key: Option<String>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    state_from_model(Box::new(DummyModel), tok, api_key)
}

// ---------------------------------------------------------------------------
// HTTP / パーサ
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes).into_owned()
    }
    fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.bytes).ok()
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    collect(app.clone().oneshot(req).await.unwrap()).await
}

async fn collect(resp: axum::response::Response) -> Resp {
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Resp {
        status,
        ctype,
        bytes,
    }
}

/// OpenAI SSE の `data:` ペイロード列 (`[DONE]` 含む)。
fn openai_frames(r: &Resp) -> Vec<String> {
    let text = r.text();
    assert!(
        text.ends_with("\n\n"),
        "SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        for line in frame.split('\n') {
            let data = line
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("data: で始まらない行: {line:?}"));
            out.push(data.to_string());
        }
    }
    out
}

/// Anthropic SSE の (event, data) 列。
fn anthropic_frames(r: &Resp) -> Vec<(String, Value)> {
    let text = r.text();
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(lines.len(), 2, "event+data の 2 行でない: {frame:?}");
        let ty = lines[0]
            .strip_prefix("event: ")
            .unwrap_or_else(|| panic!("event 行でない: {frame:?}"))
            .to_string();
        let data = lines[1]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("data 行でない: {frame:?}"));
        let v: Value =
            serde_json::from_str(data).unwrap_or_else(|e| panic!("data が JSON でない: {e}"));
        out.push((ty, v));
    }
    out
}

fn ndjson_lines(r: &Resp) -> Vec<Value> {
    let text = r.text();
    assert!(text.ends_with('\n'), "NDJSON が改行で終わっていない");
    assert!(!text.ends_with("\n\n"), "NDJSON 末尾に空行");
    text.lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {l:?}"))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// ツール定義 / リクエスト本文
// ---------------------------------------------------------------------------

fn oa_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }])
}

fn an_tools() -> Value {
    json!([{
        "name": "get_weather",
        "description": "weather",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
    }])
}

fn oa_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": oa_tools(),
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn an_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": an_tools(),
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn ol_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }}],
        "options": {"temperature": 0.0, "num_predict": 64},
        "stream": stream,
    })
}

fn xml_block(city: &str) -> String {
    format!(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>"
    )
}

// ---------------------------------------------------------------------------
// 1. 複数 tool call の引数集約
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_stream_accumulates_two_tool_calls() {
    let text = format!("{}\n{}", xml_block("Tokyo"), xml_block("Osaka"));
    let app = app_of_chunks(&text, 3);
    let r = post(&app, OA_CHAT, &oa_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "ctype = {}",
        r.ctype
    );

    let frames = openai_frames(&r);
    assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
    assert_eq!(frames.iter().filter(|f| *f == "[DONE]").count(), 1);

    // index -> 連結 arguments
    let mut args: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    let mut names: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    let mut finish: Option<String> = None;
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        if let Some(tc) = v["choices"][0]["delta"]["tool_calls"].as_array() {
            for c in tc {
                let idx = c["index"].as_u64().expect("tool_calls[].index");
                if let Some(n) = c["function"]["name"].as_str() {
                    names.insert(idx, n.to_string());
                }
                if let Some(a) = c["function"]["arguments"].as_str() {
                    args.entry(idx).or_default().push_str(a);
                }
            }
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(fr.to_string());
        }
    }
    assert_eq!(finish.as_deref(), Some("tool_calls"), "finish_reason");
    assert_eq!(args.len(), 2, "tool call 数: {args:?}");
    for (idx, expected) in [(0u64, "Tokyo"), (1u64, "Osaka")] {
        assert_eq!(names.get(&idx).map(String::as_str), Some("get_weather"));
        let parsed: Value = serde_json::from_str(&args[&idx]).unwrap_or_else(|e| {
            panic!(
                "index {idx} の arguments が JSON でない ({e}): {:?}",
                args[&idx]
            )
        });
        assert_eq!(parsed, json!({"city": expected}), "index {idx}");
    }
}

#[tokio::test]
async fn anthropic_stream_accumulates_two_tool_use_blocks() {
    let text = format!("{}\n{}", xml_block("Tokyo"), xml_block("Osaka"));
    let app = app_of_chunks(&text, 3);
    let r = post(&app, ANTHROPIC, &an_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let frames = anthropic_frames(&r);
    // 各 tool_use block の index -> 連結 input_json_delta
    let mut partial: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    let mut tool_starts = 0usize;
    let mut stop_reason: Option<String> = None;
    for (ty, v) in &frames {
        match ty.as_str() {
            "content_block_start" if v["content_block"]["type"] == "tool_use" => {
                tool_starts += 1;
                let idx = v["index"].as_u64().unwrap();
                partial.entry(idx).or_default();
                assert_eq!(v["content_block"]["name"], "get_weather");
            }
            "content_block_delta" if v["delta"]["type"] == "input_json_delta" => {
                let idx = v["index"].as_u64().unwrap();
                partial
                    .entry(idx)
                    .or_default()
                    .push_str(v["delta"]["partial_json"].as_str().unwrap());
            }
            "message_delta" => {
                stop_reason = v["delta"]["stop_reason"].as_str().map(String::from);
            }
            _ => {}
        }
    }
    assert_eq!(tool_starts, 2, "tool_use block 数");
    assert_eq!(stop_reason.as_deref(), Some("tool_use"), "stop_reason");
    let mut vals: Vec<Value> = partial
        .values()
        .map(|s| serde_json::from_str(s).expect("input_json_delta 連結が JSON でない"))
        .collect();
    vals.sort_by(|a, b| a["city"].as_str().cmp(&b["city"].as_str()));
    assert_eq!(
        vals,
        vec![json!({"city": "Osaka"}), json!({"city": "Tokyo"})]
    );
}

#[tokio::test]
async fn ollama_stream_returns_two_tool_calls_with_object_arguments() {
    let text = format!("{}\n{}", xml_block("Tokyo"), xml_block("Osaka"));
    let app = app_of_chunks(&text, 3);
    let r = post(&app, OLLAMA_CHAT, &ol_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let lines = ndjson_lines(&r);
    assert_eq!(lines.last().unwrap()["done"], true, "最終行が done でない");
    let calls: Vec<Value> = lines
        .iter()
        .flat_map(|l| {
            l["message"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    assert_eq!(calls.len(), 2, "tool_calls 数: {calls:?}");
    let mut cities: Vec<String> = calls
        .iter()
        .map(|c| {
            assert_eq!(c["function"]["name"], "get_weather");
            c["function"]["arguments"]["city"]
                .as_str()
                .expect("arguments はオブジェクト")
                .to_string()
        })
        .collect();
    cities.sort();
    assert_eq!(cities, vec!["Osaka".to_string(), "Tokyo".to_string()]);
}

// ---------------------------------------------------------------------------
// 2. 空 / 重複 tool call
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_tool_call_block_is_text_not_a_tool_call() {
    let empty = "<tool_call></tool_call>";
    let app = app_of_chunks(empty, 2);
    let r = post(&app, OA_CHAT, &oa_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r);
    let mut saw_tool = false;
    let mut content = String::new();
    let mut finish: Option<String> = None;
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        if v["choices"][0]["delta"]["tool_calls"].is_array() {
            saw_tool = true;
        }
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(fr.to_string());
        }
    }
    assert!(!saw_tool, "空 block が tool_calls として出た");
    assert_eq!(finish.as_deref(), Some("stop"), "空 block は stop のはず");
    assert!(
        content.contains("<tool_call>"),
        "空 block が本文に残っていない: {content:?}"
    );
}

#[tokio::test]
async fn duplicate_identical_tool_call_blocks_emit_two_calls() {
    let text = format!("{}\n{}", xml_block("Tokyo"), xml_block("Tokyo"));
    let app = app_of_chunks(&text, 4);
    let r = post(&app, OA_CHAT, &oa_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r);
    let mut indices = std::collections::BTreeSet::new();
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        if let Some(tc) = v["choices"][0]["delta"]["tool_calls"].as_array() {
            for c in tc {
                indices.insert(c["index"].as_u64().unwrap());
            }
        }
    }
    assert_eq!(
        indices,
        [0u64, 1u64].into_iter().collect(),
        "重複 block が 1 件に潰れた"
    );
}

// ---------------------------------------------------------------------------
// 2b. マルチバイト UTF-8 をトークン境界で分断しても本文が壊れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn split_multibyte_utf8_reassembles_without_replacement_char() {
    // "a😀b" を 1 バイトずつ別トークンにして、4 バイト絵文字を 4 トークンへ分断する。
    let bytes: Vec<Vec<u8>> = vec![
        vec![b'a'],
        vec![0xF0],
        vec![0x9F],
        vec![0x98],
        vec![0x80],
        vec![b'b'],
    ];
    let (vocab, mut script) = build_vocab(&bytes);
    script.push(EOS_ID);
    let model = ResetScript {
        script,
        vocab: vocab_len_of(&vocab),
        calls: 0,
        forwards: None,
    };
    // tools 無し = 生 delta 経路 (OpenAI はアセンブラを通さない)。
    let app = denno_server::router(state_from_model(Box::new(model), tokenizer(&vocab), None));
    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": true,
    });
    let r = post(&app, OA_CHAT, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r);
    let mut content = String::new();
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
    }
    assert_eq!(content, "a😀b", "本文が壊れた: {content:?}");
    assert!(!content.contains('\u{FFFD}'), "U+FFFD が出た: {content:?}");
}

// ---------------------------------------------------------------------------
// 2c. tool_choice: none では完全な block も本文のまま (tool_calls にしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_choice_none_keeps_block_as_text() {
    let text = xml_block("Tokyo");
    let app = app_of_chunks(&text, 3);
    let mut body = oa_body(true);
    body["tool_choice"] = json!("none");
    let r = post(&app, OA_CHAT, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r);
    let mut saw_tool = false;
    let mut content = String::new();
    let mut finish: Option<String> = None;
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        if v["choices"][0]["delta"]["tool_calls"].is_array() {
            saw_tool = true;
        }
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(fr.to_string());
        }
    }
    assert!(!saw_tool, "tool_choice:none なのに tool_calls が出た");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(
        content.contains("<tool_call>"),
        "block が本文に残っていない: {content:?}"
    );
}

// ---------------------------------------------------------------------------
// 3. 深すぎる JSON 引数 (block は本文へ縮退)
// ---------------------------------------------------------------------------

fn nested_object(depth: usize) -> String {
    let mut s = String::new();
    for _ in 0..depth {
        s.push_str("{\"a\":");
    }
    s.push('0');
    for _ in 0..depth {
        s.push('}');
    }
    s
}

#[tokio::test]
async fn deeply_nested_tool_arguments_degrade_to_text_without_panic() {
    // JSON 形式の tool_call block の arguments を深さ 200 の入れ子にする。
    // serde の再帰上限 (128) を超えるのでパースに失敗し、block 全体が本文へ。
    let inner = nested_object(200);
    let text = format!("<tool_call>{{\"name\":\"f\",\"arguments\":{inner}}}</tool_call>");
    let app = app_of_chunks(&text, 64);
    let r = post(&app, OA_CHAT, &oa_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r);
    let mut saw_tool = false;
    let mut finish: Option<String> = None;
    for f in &frames[..frames.len() - 1] {
        let v: Value = serde_json::from_str(f).unwrap();
        if v["choices"][0]["delta"]["tool_calls"].is_array() {
            saw_tool = true;
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(fr.to_string());
        }
    }
    assert!(!saw_tool, "深すぎる引数が tool_call として出た");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));
}

// ---------------------------------------------------------------------------
// 4. ペイロード上限 (Content-Length / chunked)
// ---------------------------------------------------------------------------

const LIMIT: usize = 4096;

fn limited_app(api_key: Option<String>) -> Router {
    let state = dummy_state(api_key);
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        LIMIT,
    )
}

fn proto_error(v: &Value, proto: &str, label: &str) {
    match proto {
        "anthropic" => {
            assert_eq!(v["type"], "error", "{label}: {v}");
            assert!(v["error"]["message"].is_string(), "{label}: {v}");
        }
        "openai" => {
            assert!(v["error"]["message"].is_string(), "{label}: {v}");
            assert!(v["error"]["type"].is_string(), "{label}: {v}");
        }
        "ollama" => {
            assert!(v["error"].is_string(), "{label}: {v}");
        }
        _ => unreachable!(),
    }
    let msg = v.to_string();
    for leak in ["panicked", "src/", "unwrap()"] {
        assert!(!msg.contains(leak), "{label}: 内部情報の漏れ: {msg}");
    }
}

#[tokio::test]
async fn oversized_content_length_is_413_before_read() {
    let app = limited_app(None);
    for (uri, proto) in [
        (ANTHROPIC, "anthropic"),
        (OA_CHAT, "openai"),
        (OLLAMA_CHAT, "ollama"),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, (LIMIT + 1).to_string())
            .body(Body::from("{}"))
            .unwrap();
        let r = collect(app.clone().oneshot(req).await.unwrap()).await;
        assert_eq!(
            r.status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{uri}: {}",
            r.text()
        );
        proto_error(&r.json().expect("JSON 封筒"), proto, uri);
    }
}

#[tokio::test]
async fn chunked_body_over_limit_is_413() {
    let app = limited_app(None);
    for (uri, proto) in [
        (ANTHROPIC, "anthropic"),
        (OA_CHAT, "openai"),
        (OLLAMA_CHAT, "ollama"),
    ] {
        // Content-Length を付けず、上限を超えるボディをストリームで送る。
        let big = vec![b' '; LIMIT + 1];
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::TRANSFER_ENCODING, "chunked")
            .body(Body::from(big))
            .unwrap();
        let r = collect(app.clone().oneshot(req).await.unwrap()).await;
        assert_eq!(
            r.status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{uri}: {}",
            r.text()
        );
        proto_error(&r.json().expect("JSON 封筒"), proto, uri);
    }
}

// ---------------------------------------------------------------------------
// 5. 認証ヘッダ (fail-closed)
// ---------------------------------------------------------------------------

async fn post_with_headers(
    app: &Router,
    uri: &str,
    headers: &[(&str, HeaderValue)],
    body: &str,
) -> Resp {
    let mut b = Request::builder().method("POST").uri(uri);
    for (k, v) in headers {
        b = b.header(*k, v.clone());
    }
    let req = b.body(Body::from(body.to_string())).unwrap();
    collect(app.clone().oneshot(req).await.unwrap()).await
}

#[tokio::test]
async fn malformed_or_missing_auth_is_401_per_protocol() {
    const KEY: &str = "secret-key-5059";
    let app = limited_app(Some(KEY.to_string()));
    let valid =
        r#"{"model":"denno-test","max_tokens":1,"messages":[{"role":"user","content":"t0"}]}"#;

    let cases: Vec<(&str, Vec<(&str, HeaderValue)>)> = vec![
        ("missing", vec![]),
        (
            "wrong x-api-key",
            vec![("x-api-key", HeaderValue::from_static("nope"))],
        ),
        (
            "wrong bearer",
            vec![("authorization", HeaderValue::from_static("Bearer nope"))],
        ),
        (
            "basic scheme",
            vec![("authorization", HeaderValue::from_static("Basic c2VjcmV0"))],
        ),
        (
            "empty bearer",
            vec![("authorization", HeaderValue::from_static("Bearer "))],
        ),
        (
            "tab bearer",
            vec![(
                "authorization",
                HeaderValue::from_static("Bearer\tsecret-key-5059"),
            )],
        ),
    ];

    for (uri, proto) in [
        (ANTHROPIC, "anthropic"),
        (OA_CHAT, "openai"),
        (OLLAMA_CHAT, "ollama"),
    ] {
        for (label, headers) in &cases {
            let r = post_with_headers(&app, uri, headers, valid).await;
            assert_eq!(
                r.status,
                StatusCode::UNAUTHORIZED,
                "{uri} {label}: {}",
                r.text()
            );
            proto_error(&r.json().expect("JSON 封筒"), proto, label);
        }
    }

    // 非 UTF-8 のヘッダ値でも panic せず 401。
    let bad = HeaderValue::from_bytes(b"\xff\xfe\xfd").unwrap();
    for uri in [ANTHROPIC, OA_CHAT, OLLAMA_CHAT] {
        let r = post_with_headers(&app, uri, &[("x-api-key", bad.clone())], valid).await;
        assert_eq!(
            r.status,
            StatusCode::UNAUTHORIZED,
            "{uri} invalid-utf8: {}",
            r.text()
        );
    }

    // 正しい鍵は両ヘッダ経路で通る (401 でないこと)。
    for uri in [ANTHROPIC, OA_CHAT, OLLAMA_CHAT] {
        for h in [
            ("x-api-key", HeaderValue::from_static(KEY)),
            (
                "authorization",
                HeaderValue::from_static("Bearer secret-key-5059"),
            ),
        ] {
            let r = post_with_headers(&app, uri, &[h], valid).await;
            assert_ne!(
                r.status,
                StatusCode::UNAUTHORIZED,
                "{uri} 正しい鍵が拒否された: {}",
                r.text()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 7. 敵対的リクエスト本文で 5xx / panic を出さない (fail-closed)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn adversarial_request_bodies_never_5xx() {
    let app = denno_server::router(dummy_state(None));
    let deep = nested_object(200);
    let bodies: Vec<String> = vec![
        String::new(),
        "{".to_string(),
        "[]".to_string(),
        "null".to_string(),
        "{\"messages\":[]}".to_string(),
        "{\"messages\":\"x\"}".to_string(),
        "{\"model\":123,\"messages\":[{\"role\":\"user\",\"content\":\"t0\"}]}".to_string(),
        "{\"stream\":true,\"stream\":false}".to_string(),
        "{\"tools\":{}}".to_string(),
        format!(
            "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":{deep}}}]}}"
        ),
        format!("{{\"model\":\"denno-test\",\"tools\":{deep}}}"),
    ];
    for uri in [
        ANTHROPIC,
        OA_CHAT,
        "/v1/completions",
        OLLAMA_CHAT,
        "/api/generate",
    ] {
        for (i, body) in bodies.iter().enumerate() {
            let req = Request::builder()
                .method("POST")
                .uri(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.clone()))
                .unwrap();
            let r = collect(app.clone().oneshot(req).await.unwrap()).await;
            assert!(
                !r.status.is_server_error(),
                "{uri} body#{i}: 5xx が返った: {} {}",
                r.status,
                r.text()
            );
            if let Some(v) = r.json() {
                let s = v.to_string();
                for leak in ["panicked", "src/", "stack overflow"] {
                    assert!(!s.contains(leak), "{uri} body#{i}: 内部情報の漏れ: {s}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. ストリーム途中の切断でスロットが解放される
// ---------------------------------------------------------------------------

#[tokio::test]
async fn disconnect_mid_stream_releases_slot() {
    // tools 非公開の Ollama ストリームは delta ごとに 1 行流す (buffer しない)。
    // EOS を出さない遅いモデルで、最初の 1 行を読んだ直後にボディを drop する。
    let (vocab, script) = build_vocab(&[b"x".to_vec()]);
    let token = script[0];
    let forwards = Arc::new(AtomicUsize::new(0));
    let model = SlowModel {
        token,
        vocab: vocab_len_of(&vocab),
        delay: Duration::from_millis(5),
        forwards: forwards.clone(),
    };
    let state = state_from_model(Box::new(model), tokenizer(&vocab), None);
    let app = denno_server::router(state.clone());

    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"temperature": 0.0, "num_predict": 400},
        "stream": true,
    });
    let req = Request::builder()
        .method("POST")
        .uri(OLLAMA_CHAT)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 最初の 1 フレームを読んでからボディを落とす (= クライアント切断)。
    let mut body = resp.into_body();
    let first = body.frame().await.expect("最初のフレームが無い").unwrap();
    assert!(!first.into_data().unwrap_or_default().is_empty());
    drop(body);

    // 有限時間でスロットが解放される。
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.scheduler.in_flight() != 0 {
        assert!(
            Instant::now() < deadline,
            "切断後も in_flight が 0 にならない"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // 打ち切り後、生成は走り続けない (forward 回数が伸びない)。
    let at_abort = forwards.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        at_abort,
        "切断後も forward が進んでいる"
    );

    // 後続リクエストが完了する (ワーカーが詰まらない)。
    let app2 = app.clone();
    let ok = post(
        &app2,
        OLLAMA_CHAT,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "options": {"temperature": 0.0, "num_predict": 1},
            "stream": false,
        }),
    )
    .await;
    assert_eq!(
        ok.status,
        StatusCode::OK,
        "後続リクエストが失敗: {}",
        ok.text()
    );
}
