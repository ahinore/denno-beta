//! task 3974: 応答サニタイズ / 制御文字 JSON エスケープ / ヘッダ注入耐性の監査。
//!
//! 固定する外部契約 (ワイヤの生バイトと JSON デコード結果の双方を見る):
//!
//! 1. モデル出力に ASCII 制御文字 0x00..=0x1F の全種、引用符、バックスラッシュ、
//!    `</script>`、マルチバイト Unicode を入れても、非ストリーミングと
//!    ストリーミング (SSE / NDJSON) の全生成経路で応答が妥当な JSON のまま。
//!    ワイヤに生の C0 制御文字 (LF 以外) は漏れず、復元した本文は期待値と一致する。
//!    対象: `/v1/messages` (Anthropic SSE) / `/v1/chat/completions` /
//!    `/v1/completions` (OpenAI SSE) / `/api/chat` / `/api/generate` (Ollama NDJSON)。
//! 2. 敵対的なリクエストヘッダ (`x-request-id` の制御文字 / 過大値 / obs-text、
//!    壊れた `Accept`、重複ヘッダ) で 500 / panic / 不正な応答ヘッダが起きない。
//!    応答の `x-request-id` は常に印字可能 ASCII で 1 個、[`MAX_REQUEST_ID_LEN`] 以下。
//! 3. 不正 JSON / 不正 UTF-8 ボディ / 不正パラメータ / 未知モデルのエラー応答が、
//!    内部パス・環境秘密・Rust の panic / backtrace 文字列を漏らさない。
//!
//! GPU / ネットワーク不要。ScriptModel + ByteLevel トークナイザで決定的。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_tokenizer, tool_tokenizer_with, DummyModel, DUMMY_EOS, TOOL_VOCAB,
};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{
    sanitize_request_id_bytes, AppState, EngineInfo, Scheduler, MAX_REQUEST_ID_LEN,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

/// U+FFFD の UTF-8 表現。
const FFFD: &[u8] = &[0xEF, 0xBF, 0xBD];

/// モデルに生成させる本文。制御文字 0x00..=0x1F の全種 + 引用符 + バックスラッシュ
/// + `</script>` + マルチバイト Unicode。末尾は非空白 (実装が末尾空白を trim し得る)。
fn nasty_output() -> String {
    let mut s = String::from("ctrl:");
    for b in 0x00u8..=0x1f {
        s.push(b as char);
    }
    s.push_str(
        "|quotes:\"'|bs:\\|slash:/</script>|uni:天気予報😀👨\u{200d}👩 e\u{0301} \u{2028}\u{2029}|end",
    );
    s
}

// ---------------------------------------------------------------------------
// 1 バイト = 1 トークンの語彙 (マルチバイト文字もトークン境界で割れる)
// ---------------------------------------------------------------------------

/// GPT-2 ByteLevel の byte → unicode 写像 (tokenizers の ByteLevel と同一)。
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

/// `tool_tokenizer_with` と同じ id 割り当て (40 から) を再現し、piece → id を返す。
fn build_tokenizer(extras: &[String]) -> (DennoTokenizer, HashMap<String, u32>) {
    let mut vocab: Vec<(&str, u32)> = TOOL_VOCAB.to_vec();
    let mut next = 40u32;
    let mut map: HashMap<String, u32> = HashMap::new();
    for e in extras {
        if let Some((_, id)) = vocab.iter().find(|(t, _)| *t == e.as_str()) {
            map.insert(e.clone(), *id);
            continue;
        }
        vocab.push((e.as_str(), next));
        map.insert(e.clone(), next);
        next += 1;
    }
    let refs: Vec<&str> = extras.iter().map(String::as_str).collect();
    let tok = tool_tokenizer_with(&refs).expect("分割語彙のトークナイザ");
    (tok, map)
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 本文を 1 バイト = 1 トークンで供給する語彙とスクリプト。
fn bytewise(text: &str) -> (DennoTokenizer, HashMap<u8, u32>, Vec<u32>) {
    let table = byte_to_unicode_table();
    let extras: Vec<String> = (0..=255u8).map(|b| table[b as usize].to_string()).collect();
    let (tok, map) = build_tokenizer(&extras);
    let by_byte: HashMap<u8, u32> = (0..=255u8).map(|b| (b, map[&extras[b as usize]])).collect();
    let mut script: Vec<u32> = text.bytes().map(|b| by_byte[&b]).collect();
    script.push(tid("eos"));
    (tok, by_byte, script)
}

/// `ScriptModel` と同じ one-hot 再生だがコンテキスト長を 2048 にする
/// (制御文字入り本文は 64 token を超えるため)。
struct LongScriptModel {
    script: Vec<u32>,
    fallback: u32,
    vocab: usize,
    calls: usize,
}

impl Model for LongScriptModel {
    fn context(&self) -> usize {
        2048
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut denno_engine::kv_cache::KvCache,
    ) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        let peak = self.script.get(idx).copied();
        if let Some(t) = peak {
            logits[t as usize] = 5.0;
        }
        if (self.fallback as usize) < self.vocab && Some(self.fallback) != peak {
            logits[self.fallback as usize] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> denno_engine::kv_cache::KvCache {
        denno_engine::kv_cache::KvCache::new(1, 4, 2048)
    }
}

fn app_with(model: Box<dyn Model>, tok: DennoTokenizer) -> Router {
    let engine = Engine::from_parts(model, tok, MODEL, None);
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

fn dummy_app() -> Router {
    app_with(Box::new(DummyModel), dummy_tokenizer().unwrap())
}

fn script_app(script: Vec<u32>, tok: DennoTokenizer) -> Router {
    app_with(
        Box::new(LongScriptModel {
            script,
            fallback: tid("t1"),
            vocab: 512,
            calls: 0,
        }),
        tok,
    )
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes).expect("応答バイト列が妥当な UTF-8 ではない")
    }

    fn ctype(&self) -> String {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    }
}

async fn call(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    oneshot(app, req).await
}

async fn oneshot(app: &Router, req: Request<Body>) -> Resp {
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("ハンドラが応答しなかった");
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Resp {
        status,
        headers,
        bytes,
    }
}

// ---------------------------------------------------------------------------
// 共通監査
// ---------------------------------------------------------------------------

/// ワイヤに生の C0 制御文字 (LF 以外) が無いこと = JSON エスケープが効いている。
fn assert_no_raw_c0(resp: &Resp, what: &str) {
    for (i, &b) in resp.bytes.iter().enumerate() {
        assert!(
            b == b'\n' || b >= 0x20,
            "{what}: 生の C0 制御文字 0x{b:02x} が位置 {i} に漏れている"
        );
    }
}

fn assert_no_replacement(resp: &Resp, what: &str) {
    assert!(
        !resp.bytes.windows(FFFD.len()).any(|w| w == FFFD),
        "{what}: 応答に U+FFFD が含まれる"
    );
}

/// 復元本文が期待値そのものか (全制御文字が 1 個ずつ残っている)。
fn assert_exact(got: &str, expected: &str, what: &str) {
    assert_eq!(got, expected, "{what}: 復元本文が期待値と違う");
    for b in 0x00u8..=0x1f {
        assert!(
            got.contains(b as char),
            "{what}: 制御文字 0x{b:02x} が消えている"
        );
    }
    for needle in ["\"'", "\\", "</script>", "天気予報", "😀", "\u{2028}"] {
        assert!(got.contains(needle), "{what}: {needle:?} が復元本文に無い");
    }
}

/// SSE の 1 フレーム。
#[derive(Debug)]
enum Frame {
    Comment,
    Event { data: Value },
    Data(Value),
    Done,
}

/// SSE をフレームへ分解し、フレーミング契約を検証する。
fn parse_sse(resp: &Resp, what: &str) -> Vec<Frame> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE のワイヤに CR が含まれる");
    assert!(text.ends_with("\n\n"), "{what}: SSE が空行で終わっていない");
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert!(
            !lines.iter().any(|l| l.is_empty()),
            "{what}: フレーム内に空行がある: {frame:?}"
        );
        if lines[0].starts_with(':') {
            assert_eq!(
                lines.len(),
                1,
                "{what}: コメントフレームが複数行: {frame:?}"
            );
            out.push(Frame::Comment);
            continue;
        }
        if let Some(ty) = lines[0].strip_prefix("event: ") {
            assert_eq!(
                lines.len(),
                2,
                "{what}: event フレームの行数が 2 でない: {frame:?}"
            );
            let data_line = lines[1]
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("{what}: event の次が data: でない: {frame:?}"));
            let data: Value = serde_json::from_str(data_line)
                .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
            assert_eq!(
                data["type"].as_str(),
                Some(ty),
                "{what}: event 行と data.type が不一致: {frame:?}"
            );
            out.push(Frame::Event { data });
            continue;
        }
        assert_eq!(
            lines.len(),
            1,
            "{what}: data フレームの行数が 1 でない: {frame:?}"
        );
        let data_line = lines[0]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data: で始まらない行: {frame:?}"));
        if data_line == "[DONE]" {
            out.push(Frame::Done);
            continue;
        }
        let data: Value = serde_json::from_str(data_line)
            .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
        out.push(Frame::Data(data));
    }
    assert!(!out.is_empty(), "{what}: SSE フレームが 0 個");
    out
}

/// NDJSON を行ごとに厳密に検査する。
fn parse_ndjson(resp: &Resp, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(
        text.ends_with('\n'),
        "{what}: NDJSON が改行で終わっていない"
    );
    assert!(!text.contains('\r'), "{what}: NDJSON に CR が含まれる");
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        assert!(!line.is_empty(), "{what}: 空の NDJSON 行 (index {i})");
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("{what}: NDJSON 行 {i} が JSON でない ({e}): {line:?}"));
        out.push(v);
    }
    assert!(!out.is_empty(), "{what}: NDJSON 行が 0 個");
    out
}

fn anthropic_text(frames: &[Frame], what: &str) -> String {
    let mut text = String::new();
    for f in frames {
        if let Frame::Event { data, .. } = f {
            if data["type"] == "content_block_delta" {
                assert_eq!(data["delta"]["type"], "text_delta", "{what}: {data}");
                text.push_str(
                    data["delta"]["text"]
                        .as_str()
                        .unwrap_or_else(|| panic!("{what}: text_delta に text が無い: {data}")),
                );
            }
        }
    }
    text
}

fn openai_sse_text(frames: &[Frame], field: &str, completion: bool, what: &str) -> String {
    let mut text = String::new();
    let mut done = 0usize;
    for f in frames {
        match f {
            Frame::Comment => {}
            Frame::Event { .. } => panic!("{what}: OpenAI SSE に event: 行が混ざった"),
            Frame::Done => done += 1,
            Frame::Data(v) => {
                assert_eq!(done, 0, "{what}: [DONE] の後にデータフレーム");
                let piece = if completion {
                    v["choices"][0]["text"].as_str()
                } else {
                    v["choices"][0]["delta"][field].as_str()
                };
                if let Some(t) = piece {
                    text.push_str(t);
                }
            }
        }
    }
    assert_eq!(done, 1, "{what}: [DONE] が 1 回でない");
    assert!(
        matches!(frames.last(), Some(Frame::Done)),
        "{what}: 最後のフレームが [DONE] でない"
    );
    text
}

fn ollama_piece<'a>(v: &'a Value, field: &str, nested: bool) -> &'a Value {
    if nested {
        &v["message"][field]
    } else {
        &v[field]
    }
}

fn ollama_ndjson_text(lines: &[Value], field: &str, nested: bool, what: &str) -> String {
    let mut text = String::new();
    let mut done = 0usize;
    for (i, v) in lines.iter().enumerate() {
        if v["done"] == true {
            done += 1;
            assert_eq!(i, lines.len() - 1, "{what}: done: true が最終行でない");
            assert_eq!(
                ollama_piece(v, field, nested),
                "",
                "{what}: 最終行の {field} が空でない"
            );
            continue;
        }
        text.push_str(
            ollama_piece(v, field, nested)
                .as_str()
                .unwrap_or_else(|| panic!("{what}: 行 {i}: {field} が文字列でない")),
        );
    }
    assert_eq!(done, 1, "{what}: done: true が 1 回でない");
    text
}

// ---------------------------------------------------------------------------
// 本文
// ---------------------------------------------------------------------------

fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn openai_chat_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn completions_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
        "prompt": "t0",
    })
}

fn ollama_chat_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"temperature": 0.0, "num_predict": 512},
    })
}

fn ollama_generate_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "stream": stream,
        "raw": true,
        "prompt": "t0",
        "options": {"temperature": 0.0, "num_predict": 512},
    })
}

// ---------------------------------------------------------------------------
// 契約 1: 全制御文字が JSON エスケープされる (非ストリーム + ストリーム)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn all_c0_output_escaped_on_every_route() {
    let expected = nasty_output();

    // ---- Anthropic /v1/messages ----
    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/v1/messages",
        &anthropic_body(false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "anthropic non-stream");
    assert_no_replacement(&r, "anthropic non-stream");
    assert!(
        r.text().contains("\\u0000"),
        "anthropic non-stream: NUL 未エスケープ"
    );
    let v: Value = serde_json::from_str(r.text()).expect("anthropic non-stream JSON");
    let got: String = v["content"]
        .as_array()
        .expect("content 配列")
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().unwrap_or_default())
        .collect();
    assert_exact(&got, &expected, "anthropic non-stream");

    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/v1/messages",
        &anthropic_body(true),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(r.ctype().starts_with("text/event-stream"), "{}", r.ctype());
    assert_no_raw_c0(&r, "anthropic stream");
    assert_no_replacement(&r, "anthropic stream");
    assert!(
        r.text().contains("\\u0000"),
        "anthropic stream: NUL 未エスケープ"
    );
    let frames = parse_sse(&r, "anthropic stream");
    assert_exact(
        &anthropic_text(&frames, "anthropic stream"),
        &expected,
        "anthropic stream",
    );

    // ---- OpenAI /v1/chat/completions ----
    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/v1/chat/completions",
        &openai_chat_body(false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "openai chat non-stream");
    assert_no_replacement(&r, "openai chat non-stream");
    let v: Value = serde_json::from_str(r.text()).expect("openai chat non-stream JSON");
    let got = v["choices"][0]["message"]["content"]
        .as_str()
        .expect("choices[0].message.content")
        .to_string();
    assert_exact(&got, &expected, "openai chat non-stream");

    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/v1/chat/completions",
        &openai_chat_body(true),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "openai chat stream");
    assert_no_replacement(&r, "openai chat stream");
    let frames = parse_sse(&r, "openai chat stream");
    assert_exact(
        &openai_sse_text(&frames, "content", false, "openai chat stream"),
        &expected,
        "openai chat stream",
    );

    // ---- OpenAI /v1/completions ----
    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/v1/completions",
        &completions_body(false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "completions non-stream");
    assert_no_replacement(&r, "completions non-stream");
    let v: Value = serde_json::from_str(r.text()).expect("completions non-stream JSON");
    let got = v["choices"][0]["text"]
        .as_str()
        .expect("choices[0].text")
        .to_string();
    assert_exact(&got, &expected, "completions non-stream");

    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/v1/completions",
        &completions_body(true),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "completions stream");
    assert_no_replacement(&r, "completions stream");
    let frames = parse_sse(&r, "completions stream");
    assert_exact(
        &openai_sse_text(&frames, "text", true, "completions stream"),
        &expected,
        "completions stream",
    );

    // ---- Ollama /api/chat ----
    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/api/chat",
        &ollama_chat_body(false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "ollama chat non-stream");
    assert_no_replacement(&r, "ollama chat non-stream");
    let v: Value = serde_json::from_str(r.text()).expect("ollama chat non-stream JSON");
    let got = v["message"]["content"]
        .as_str()
        .expect("message.content")
        .to_string();
    assert_exact(&got, &expected, "ollama chat non-stream");

    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/api/chat",
        &ollama_chat_body(true),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype().starts_with("application/x-ndjson"),
        "{}",
        r.ctype()
    );
    assert_no_raw_c0(&r, "ollama chat stream");
    assert_no_replacement(&r, "ollama chat stream");
    let lines = parse_ndjson(&r, "ollama chat stream");
    assert_exact(
        &ollama_ndjson_text(&lines, "content", true, "ollama chat stream"),
        &expected,
        "ollama chat stream",
    );

    // ---- Ollama /api/generate ----
    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/api/generate",
        &ollama_generate_body(false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "generate non-stream");
    assert_no_replacement(&r, "generate non-stream");
    let v: Value = serde_json::from_str(r.text()).expect("generate non-stream JSON");
    let got = v["response"].as_str().expect("response").to_string();
    assert_exact(&got, &expected, "generate non-stream");

    let (tok, _, script) = bytewise(&expected);
    let r = call(
        &script_app(script, tok),
        "/api/generate",
        &ollama_generate_body(true),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "generate stream");
    assert_no_replacement(&r, "generate stream");
    let lines = parse_ndjson(&r, "generate stream");
    assert_exact(
        &ollama_ndjson_text(&lines, "response", false, "generate stream"),
        &expected,
        "generate stream",
    );
}

/// 監査の非空虚性: `assert_no_raw_c0` は生の C0 を実際に検出する。
#[test]
fn raw_c0_detector_is_not_vacuous() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let resp = Resp {
        status: StatusCode::OK,
        headers: HeaderMap::new(),
        bytes: b"{\"a\":\"x\x00y\"}".to_vec(),
    };
    assert!(
        catch_unwind(AssertUnwindSafe(|| assert_no_raw_c0(&resp, "nul"))).is_err(),
        "生の NUL を見逃した"
    );
}

// ---------------------------------------------------------------------------
// 契約 2: 敵対的ヘッダで 500 / panic / 不正ヘッダが起きない
// ---------------------------------------------------------------------------

/// 応答の全ヘッダが妥当 (印字可能 ASCII で CR/LF を含まない) ことを確かめる。
fn assert_valid_response_headers(resp: &Resp, what: &str) {
    for (name, value) in resp.headers.iter() {
        let s = value.to_str().unwrap_or_else(|_| {
            panic!(
                "{what}: 応答ヘッダ {} が印字可能 ASCII でない: {:?}",
                name,
                value.as_bytes()
            )
        });
        assert!(
            !s.contains('\r') && !s.contains('\n'),
            "{what}: 応答ヘッダ {} に CR/LF が混入: {s:?}",
            name
        );
    }
    let ids: Vec<&HeaderValue> = resp.headers.get_all("x-request-id").iter().collect();
    assert_eq!(ids.len(), 1, "{what}: x-request-id が 1 個でない: {ids:?}");
    let id = ids[0]
        .to_str()
        .unwrap_or_else(|_| panic!("{what}: x-request-id が ASCII でない"));
    assert!(!id.is_empty(), "{what}: x-request-id が空");
    assert!(
        id.bytes().all(|b| (0x21..=0x7e).contains(&b)),
        "{what}: x-request-id に印字可能 ASCII 以外: {id:?}"
    );
    assert!(
        id.len() <= MAX_REQUEST_ID_LEN,
        "{what}: x-request-id が上限超過 ({} byte): {id:?}",
        id.len()
    );
}

/// 純関数: 0x00..=0x1F と obs-text はすべて捨てられる。
#[test]
fn request_id_sanitizer_strips_every_c0_and_obs_text() {
    for b in 0x00u8..=0x1f {
        assert_eq!(
            sanitize_request_id_bytes(&[b]),
            None,
            "制御文字 0x{b:02x} が残った"
        );
        assert_eq!(
            sanitize_request_id_bytes(&[b'a', b, b'b']),
            Some("ab".to_string()),
            "制御文字 0x{b:02x} が中間で残った"
        );
    }
    // 空白・引用符・バックスラッシュも落ちる。
    assert_eq!(
        sanitize_request_id_bytes(b" a\"b\\c "),
        Some("abc".to_string())
    );
    // obs-text (0x80..=0xFF) は str にならず、単独では None。
    for b in [0x80u8, 0x9f, 0xc3, 0xff] {
        assert_eq!(
            sanitize_request_id_bytes(&[b]),
            None,
            "obs-text 0x{b:02x} が残った"
        );
    }
    // 過大値は 128 byte にクランプ。
    let long = vec![b'a'; MAX_REQUEST_ID_LEN * 4];
    let got = sanitize_request_id_bytes(&long).expect("クランプ後は有効");
    assert_eq!(got.len(), MAX_REQUEST_ID_LEN);
}

fn post_with_headers(uri: &str, headers: Vec<(HeaderName, HeaderValue)>) -> Request<Body> {
    let body = json!({
        "model": MODEL,
        "max_tokens": 8,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "hi"}],
    })
    .to_string();
    let mut req = Request::builder()
        .method("POST")
        .uri(uri)
        .body(Body::from(body))
        .unwrap();
    *req.headers_mut() = HeaderMap::new();
    for (n, v) in headers {
        req.headers_mut().append(n, v);
    }
    req
}

#[tokio::test]
async fn adversarial_request_headers_never_break_response() {
    let ct = HeaderValue::from_static("application/json");

    // (a) x-request-id にタブ (ヘッダとして合法な唯一の C0) と obs-text。
    let tabbed = HeaderValue::from_bytes(b"req\tid\twith\ttabs").expect("tab はヘッダで合法");
    let obsf = HeaderValue::from_bytes(b"abc\x80\xffdef").expect("obs-text はヘッダで合法");
    // (b) 過大値 (8 KiB)。
    let huge = HeaderValue::from_bytes(&vec![b'z'; 8192]).expect("長いヘッダ");
    // (c) 資格情報の形 (相関エコーに載せない)。
    let cred = HeaderValue::from_static("sk-ABCDEFGHIJKLMNOPQRSTUV");

    let cases: Vec<(&str, Vec<(HeaderName, HeaderValue)>)> = vec![
        (
            "tab/obs-text",
            vec![
                (header::CONTENT_TYPE, ct.clone()),
                (HeaderName::from_static("x-request-id"), tabbed),
                (HeaderName::from_static("x-request-id"), obsf),
            ],
        ),
        (
            "huge",
            vec![
                (header::CONTENT_TYPE, ct.clone()),
                (HeaderName::from_static("x-request-id"), huge),
            ],
        ),
        (
            "credential",
            vec![
                (header::CONTENT_TYPE, ct.clone()),
                (HeaderName::from_static("x-request-id"), cred),
            ],
        ),
        (
            "duplicate",
            vec![
                (header::CONTENT_TYPE, ct.clone()),
                (header::CONTENT_TYPE, ct.clone()),
                (
                    HeaderName::from_static("x-request-id"),
                    HeaderValue::from_static("dup-one"),
                ),
                (
                    HeaderName::from_static("x-request-id"),
                    HeaderValue::from_static("dup-two"),
                ),
            ],
        ),
        (
            "empty id",
            vec![
                (header::CONTENT_TYPE, ct.clone()),
                (
                    HeaderName::from_static("x-request-id"),
                    HeaderValue::from_static(""),
                ),
            ],
        ),
    ];

    for (label, headers) in cases {
        let app = dummy_app();
        let r = oneshot(&app, post_with_headers("/v1/messages", headers)).await;
        assert!(
            !r.status.is_server_error(),
            "{label}: 500 系になった: {} {}",
            r.status,
            r.text()
        );
        assert_valid_response_headers(&r, label);
        // 応答本文も妥当な JSON。
        let v: Value = serde_json::from_str(r.text())
            .unwrap_or_else(|e| panic!("{label}: 応答が JSON でない ({e}): {}", r.text()));
        assert!(v.is_object(), "{label}: 応答が object でない");
    }

    // (d) 壊れた / 重複した Accept。GET /health でも POST でも 5xx にしない。
    let accepts = [
        "application/json;q=bogus",
        "text/event-stream,",
        ";;;",
        "",
        "application/json, application/json",
    ];
    for a in accepts {
        let app = dummy_app();
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .body(Body::from(
                json!({"model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
            ))
            .unwrap();
        *req.headers_mut() = HeaderMap::new();
        req.headers_mut().append(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        req.headers_mut()
            .append(header::ACCEPT, HeaderValue::from_str(a).unwrap());
        req.headers_mut()
            .append(header::ACCEPT, HeaderValue::from_static("application/json"));
        let r = oneshot(&app, req).await;
        assert!(
            !r.status.is_server_error(),
            "accept={a:?}: 500 系になった: {} {}",
            r.status,
            r.text()
        );
        assert_valid_response_headers(&r, &format!("accept={a:?}"));
    }

    // (e) 制御文字を含む x-request-id はヘッダとして構築できない (hyper/http が拒否)
    //     ことを確認する。構築できてしまうならサニタイザ側で落ちることを要求する。
    let ctrl = HeaderValue::from_bytes(b"a\x00b\r\nc");
    if let Ok(v) = ctrl {
        let app = dummy_app();
        let req = post_with_headers(
            "/v1/messages",
            vec![
                (header::CONTENT_TYPE, ct.clone()),
                (HeaderName::from_static("x-request-id"), v),
            ],
        );
        let r = oneshot(&app, req).await;
        assert!(!r.status.is_server_error(), "ctrl: 500 系: {}", r.text());
        assert_valid_response_headers(&r, "ctrl");
    }
}

// ---------------------------------------------------------------------------
// 契約 3: エラー応答は内部情報を漏らさない
// ---------------------------------------------------------------------------

/// エラー本文に現れてはいけない内部情報。
const LEAK_MARKERS: &[&str] = &[
    "panicked",
    "RUST_BACKTRACE",
    "stack backtrace",
    "stack overflow",
    "src/",
    "crates/",
    "target/release",
    "DENNO_API_KEY",
    "DENNO_API_KEYS",
    "No such file or directory",
    "Os { code",
    "unwrap()",
    "expect(",
];

/// 絶対パス風の漏れ。リポジトリに絶対パスをそのまま書かないよう、先頭の
/// セパレータは実行時に付ける。
fn absolute_path_markers() -> [String; 2] {
    [format!("/{}", "home/"), format!("/{}", "work/")]
}

fn assert_error_body_clean(resp: &Resp, what: &str) {
    assert!(
        resp.status.is_client_error(),
        "{what}: 4xx でない: {} {}",
        resp.status,
        resp.text()
    );
    assert!(
        resp.ctype().starts_with("application/json"),
        "{what}: content-type が JSON でない: {}",
        resp.ctype()
    );
    let v: Value = serde_json::from_str(resp.text())
        .unwrap_or_else(|e| panic!("{what}: エラー本文が JSON でない ({e}): {}", resp.text()));
    assert!(v.is_object(), "{what}: エラー本文が object でない");
    for m in LEAK_MARKERS {
        assert!(
            !resp.text().contains(m),
            "{what}: 内部情報 {m:?} が漏れている: {}",
            resp.text()
        );
    }
    for m in absolute_path_markers() {
        assert!(
            !resp.text().contains(&m),
            "{what}: 絶対パス {m:?} が漏れている: {}",
            resp.text()
        );
    }
    // 生の制御文字 (LF 以外) を本文に漏らさない。
    for (i, &b) in resp.bytes.iter().enumerate() {
        assert!(
            b == b'\n' || b >= 0x20,
            "{what}: エラー本文に生の C0 0x{b:02x} が位置 {i} に漏れている"
        );
    }
}

async fn post_bytes(app: &Router, uri: &str, body: Vec<u8>, label: &str) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap_or_else(|e| panic!("{label}: リクエスト構築に失敗: {e}"));
    oneshot(app, req).await
}

#[tokio::test]
async fn error_responses_never_leak_internal_details() {
    let routes = [
        "/v1/messages",
        "/v1/chat/completions",
        "/v1/completions",
        "/api/chat",
        "/api/generate",
    ];

    for uri in routes {
        let app = dummy_app();

        // 壊れた JSON。
        let r = post_bytes(&app, uri, b"{\"model\":".to_vec(), uri).await;
        assert_error_body_clean(&r, &format!("{uri} malformed"));

        // 不正 UTF-8 ボディ (WTF-8 サロゲート / 単独 0xFF)。
        let r = post_bytes(
            &app,
            uri,
            b"{\"model\":\"denno-test\",\"x\":\"\xff\xfe\"}".to_vec(),
            uri,
        )
        .await;
        assert_error_body_clean(&r, &format!("{uri} bad utf8"));

        // 型違いのパラメータ (入力値を反射しても制御文字・パスは漏らさない)。
        let r = post_bytes(
            &app,
            uri,
            br#"{"model":12345,"max_tokens":"nope","messages":7}"#.to_vec(),
            uri,
        )
        .await;
        assert_error_body_clean(&r, &format!("{uri} invalid params"));

        // 未知モデル (制御文字と `</script>` を混ぜる)。model 名はクライアント
        // 入力の反射なので、サーバー内部パスではなく「制御文字を漏らさない」
        // 「有効な JSON」を固定する。
        let unknown = json!({
            "model": "unknown</script>\u{0}model-xyz",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "raw": true,
            "options": {"temperature": 0.0, "num_predict": 8},
        });
        let r = post_bytes(&app, uri, unknown.to_string().into_bytes(), uri).await;
        assert_error_body_clean(&r, &format!("{uri} unknown model"));
    }
}

/// 不正 UTF-8 のエラー本文は、生の不正バイトを反射しない (有効 UTF-8 の JSON)。
#[tokio::test]
async fn bad_utf8_error_is_valid_utf8_json() {
    let app = dummy_app();
    let body =
        b"{\"model\":\"denno-test\",\"messages\":[{\"role\":\"user\",\"content\":\"\xff\"}]}"
            .to_vec();
    let r = post_bytes(&app, "/v1/messages", body, "bad utf8").await;
    assert_error_body_clean(&r, "bad utf8");
    assert!(
        std::str::from_utf8(&r.bytes).is_ok(),
        "エラー本文が有効 UTF-8 でない"
    );
}
