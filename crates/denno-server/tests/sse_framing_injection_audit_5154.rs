//! task 5154: denno-server の SSE フレーミング / ツール呼び出し / 敵対的パラメータ
//! の CPU 監査 (回帰テスト)。
//!
//! 既存の監査 (task 2936 / 4099 / 4489 / 4834 / 4984 / 5059) が「モデル出力の
//! デルタ本文」由来のフレーム詐称を固定しているのに対し、ここでは **本文以外の
//! 反射経路** と **パラメータ境界** を固定する:
//!
//! 1. SSE の `error` イベントに載るエンジン原文 (`error.message`) が CR/LF/NUL を
//!    含んでも、`data:` 行は 1 行のまま JSON エスケープされ、偽イベントを
//!    注入できない (Anthropic / OpenAI 両ストリーム)。
//! 2. `message_delta.delta.stop_sequence` はクライアント指定の stop 文字列を
//!    そのまま返すため、CR/LF を含む stop 文字列でも同じ不変条件が要る。
//! 3. ストリーミング要求の `model` に制御文字を入れても、404 本文は制御文字を
//!    可視エスケープし、ヘッダ / ボディに生の CR/NUL を出さない。
//! 4. 敵対的パラメータ (`max_tokens` 0/負/巨大、`n`、`best_of`、巨大 `stop`、
//!    深いネスト、`NaN` リテラル、誤 Content-Type) は 4xx か 200 に収まり、
//!    5xx / panic を出さない。
//! 5. ツール引数に NUL / CRLF が入っても、tool_use の `input` は JSON として
//!    妥当で、フレームは壊れない。
//!
//! すべて in-process (`tower::oneshot`)。GPU / 実モデル / 実ソケット不使用。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const EOS_ID: u32 = 12;
const CONTEXT: usize = 40_000;
const ANTHROPIC: &str = "/v1/messages";
const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";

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
struct ResetScript {
    script: Vec<u32>,
    vocab: usize,
    calls: usize,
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

/// `fail_at` 回目 (1 起点) の forward で `message` を本文に持つエラーを返すモデル。
struct FailScript {
    fail_at: usize,
    message: String,
    vocab: usize,
    calls: usize,
}

impl Model for FailScript {
    fn context(&self) -> usize {
        CONTEXT
    }
    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        self.calls += 1;
        if self.calls >= self.fail_at {
            return Err(anyhow::anyhow!(self.message.clone()));
        }
        let mut logits = vec![0.0f32; self.vocab];
        logits[0] = 5.0;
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

/// `text` を `chunk` バイト刻みのトークン列で出し、末尾に EOS を足す Router。
fn app_of_chunks(text: &str, chunk: usize) -> Router {
    let bytes = text.as_bytes();
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let end = (pos + chunk).min(bytes.len());
        parts.push(bytes[pos..end].to_vec());
        pos = end;
    }
    if parts.is_empty() {
        parts.push(Vec::new());
    }
    let (vocab, mut script) = build_vocab(&parts);
    script.push(EOS_ID);
    let model = ResetScript {
        script,
        vocab: vocab_len_of(&vocab),
        calls: 0,
    };
    denno_server::router(state_from_model(Box::new(model), tokenizer(&vocab), None))
}

fn dummy_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    denno_server::router(state_from_model(Box::new(DummyModel), tok, None))
}

// ---------------------------------------------------------------------------
// HTTP / SSE パーサ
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

async fn post_raw(app: &Router, uri: &str, ctype: &str, body: &str) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, ctype)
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

/// SSE ボディに生の CR / NUL が現れていないこと (フレーム区切りは `\n` のみ)。
fn assert_no_raw_control(r: &Resp, label: &str) {
    assert!(
        !r.bytes.contains(&b'\r'),
        "{label}: 生の CR が SSE ボディに混入している"
    );
    assert!(
        !r.bytes.contains(&0u8),
        "{label}: 生の NUL が SSE ボディに混入している"
    );
    assert!(
        !r.bytes.windows(2).any(|w| w == b"\r\n"),
        "{label}: CRLF が生で出ている"
    );
}

/// Anthropic SSE を (event, data) の列にする。コメント行は無視する。
/// 各フレームは `event: <ty>` + `data: <json>` の 2 行でなければならない。
fn anthropic_frames(r: &Resp, label: &str) -> Vec<(String, Value)> {
    assert_no_raw_control(r, label);
    let text = r.text();
    assert!(
        text.ends_with("\n\n"),
        "{label}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(
            lines.len(),
            2,
            "{label}: event+data の 2 行でない (フレーム詐称の疑い): {frame:?}"
        );
        let ty = lines[0]
            .strip_prefix("event: ")
            .unwrap_or_else(|| panic!("{label}: event 行でない: {frame:?}"))
            .to_string();
        assert!(
            !ty.contains('\r') && !ty.contains('\n'),
            "{label}: event 名に制御文字: {ty:?}"
        );
        let data = lines[1]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{label}: data 行でない: {frame:?}"));
        let v: Value = serde_json::from_str(data)
            .unwrap_or_else(|e| panic!("{label}: data が JSON でない ({e}): {data:?}"));
        out.push((ty, v));
    }
    out
}

/// OpenAI SSE の data ペイロード列 (`[DONE]` は文字列のまま返す)。
fn openai_frames(r: &Resp, label: &str) -> Vec<String> {
    assert_no_raw_control(r, label);
    let text = r.text();
    assert!(
        text.ends_with("\n\n"),
        "{label}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(lines.len(), 1, "{label}: data が複数行 (詐称の疑い): {frame:?}");
        let data = lines[0]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{label}: data 行でない: {frame:?}"));
        out.push(data.to_string());
    }
    out
}

fn an_body(stream: bool, stop: Option<Value>) -> Value {
    let mut v = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(s) = stop {
        v["stop_sequences"] = s;
    }
    v
}

fn oa_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
    })
}

// ---------------------------------------------------------------------------
// 1. エンジン原文 (error.message) の CR/LF/NUL はフレームを割らない
// ---------------------------------------------------------------------------

/// 改行で偽の `event:` / `data:` を継ぎ足そうとする原文。
const NASTY_ERR: &str =
    "engine boom\r\n\r\nevent: error\r\ndata: {\"type\":\"error\",\"error\":{\"message\":\"forged\"}}\r\n\r\n\0tail";

fn fail_app(message: &str, fail_at: usize) -> Router {
    let (vocab, _) = build_vocab(&[b"x".to_vec()]);
    let model = FailScript {
        fail_at,
        message: message.to_string(),
        vocab: vocab_len_of(&vocab),
        calls: 0,
    };
    denno_server::router(state_from_model(Box::new(model), tokenizer(&vocab), None))
}

#[tokio::test]
async fn anthropic_error_message_control_chars_cannot_forge_frames() {
    // prefill (forward 1) で失敗させる。
    let app = fail_app(NASTY_ERR, 1);
    let r = post(&app, ANTHROPIC, &an_body(true, None)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(r.ctype.starts_with("text/event-stream"), "{}", r.ctype);
    let frames = anthropic_frames(&r, "anthropic error");
    let errors: Vec<&Value> = frames
        .iter()
        .filter(|(t, _)| t == "error")
        .map(|(_, v)| v)
        .collect();
    assert_eq!(errors.len(), 1, "error イベントが 1 件でない: {frames:?}");
    let msg = errors[0]["error"]["message"]
        .as_str()
        .expect("error.message が文字列でない");
    assert_eq!(msg, NASTY_ERR, "error.message が原文と一致しない (切り詰め?)");
    assert!(
        r.text().contains("\\r\\n\\r\\nevent: error"),
        "CRLF が JSON エスケープされていない"
    );
    assert!(r.text().contains("\\u0000"), "NUL が JSON エスケープされていない");
    assert!(
        !frames.iter().any(|(t, _)| t == "message_delta" || t == "message_stop"),
        "error 経路で終端イベントを出している: {frames:?}"
    );
}

#[tokio::test]
async fn openai_error_message_control_chars_cannot_forge_frames() {
    let app = fail_app(NASTY_ERR, 1);
    let r = post(&app, OA_CHAT, &oa_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r, "openai error");
    let mut errs = Vec::new();
    let mut done = 0usize;
    for f in &frames {
        if f == "[DONE]" {
            done += 1;
            continue;
        }
        let v: Value = serde_json::from_str(f).expect("OpenAI chunk が JSON でない");
        if let Some(e) = v.get("error") {
            errs.push(e.clone());
        }
    }
    assert_eq!(errs.len(), 1, "error chunk が 1 件でない: {frames:?}");
    assert_eq!(
        errs[0]["message"].as_str(),
        Some(NASTY_ERR),
        "error.message が原文と一致しない"
    );
    assert_eq!(done, 1, "[DONE] が 1 回でない (偽 [DONE] の疑い)");
    assert!(r.text().contains("\\u0000"));
}

// ---------------------------------------------------------------------------
// 2. stop_sequence の反射 (message_delta) もエスケープされる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_stop_sequence_with_crlf_is_escaped_and_reported_verbatim() {
    // 生成本文 "hello" の直後に stop 文字列を出す。engine は stop を検出して
    // stop_reason = stop_sequence / stop_sequence = 指定文字列 を返す。
    let stop = "\r\n\r\nevent: message_stop\r\ndata: forged\r\n\r\n";
    let full = format!("hello{stop}");
    let app = app_of_chunks(&full, 1);
    let mut body = an_body(true, Some(json!([stop])));
    body["max_tokens"] = json!(256);
    let r = post(&app, ANTHROPIC, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, "anthropic stop_sequence");

    let mut text = String::new();
    let mut delta = None;
    let mut stops = 0usize;
    for (ty, v) in &frames {
        if ty == "content_block_delta" && v["delta"]["type"] == "text_delta" {
            text.push_str(v["delta"]["text"].as_str().unwrap_or_default());
        }
        if ty == "message_delta" {
            delta = Some(v.clone());
        }
        if ty == "message_stop" {
            stops += 1;
        }
    }
    assert_eq!(text, "hello", "stop 前の本文が欠落/混入: {text:?}");
    let delta = delta.expect("message_delta が無い");
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(
        delta["delta"]["stop_sequence"].as_str(),
        Some(stop),
        "stop_sequence が指定文字列と一致しない"
    );
    assert_eq!(stops, 1, "message_stop が 1 回でない (偽イベントの疑い)");
    assert!(
        r.text().contains("\\r\\n\\r\\nevent: message_stop"),
        "stop_sequence の CRLF が JSON エスケープされていない"
    );
}

// ---------------------------------------------------------------------------
// 3. ストリーミング要求の model に制御文字 → 404 でも反射は無害
// ---------------------------------------------------------------------------

#[tokio::test]
async fn model_with_control_chars_is_escaped_in_404_body() {
    let app = dummy_app();
    let bad_model = format!("{MODEL}\r\n\r\nevent: forged\0x");
    for (uri, stream_body) in [
        (ANTHROPIC, an_body(true, None)),
        (OA_CHAT, oa_body(true)),
        (OA_CMPL, json!({"model": MODEL, "prompt": "t0", "max_tokens": 1, "stream": true})),
    ] {
        let mut body = stream_body;
        body["model"] = json!(bad_model);
        let r = post(&app, uri, &body).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{uri}: {}", r.text());
        assert!(
            !r.ctype.starts_with("text/event-stream"),
            "{uri}: 404 が SSE になっている"
        );
        assert_no_raw_control(&r, uri);
        let v = r.json().unwrap_or_else(|| panic!("{uri}: 404 が JSON でない"));
        let msg = v
            .pointer("/error/message")
            .or_else(|| v.get("error").and_then(|e| e.get("message")))
            .and_then(|m| m.as_str())
            .unwrap_or_else(|| panic!("{uri}: error.message が無い: {v}"));
        assert!(
            msg.contains("\\r\\n\\r\\nevent: forged"),
            "{uri}: 制御文字が可視エスケープされていない: {msg:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 敵対的パラメータは 5xx を出さない
// ---------------------------------------------------------------------------

fn assert_client_error_or_ok(r: &Resp, label: &str) {
    assert!(
        r.status == StatusCode::OK || r.status.is_client_error(),
        "{label}: 5xx が返った ({}): {}",
        r.status,
        r.text()
    );
}

#[tokio::test]
async fn adversarial_params_never_5xx() {
    let app = dummy_app();
    let base = an_body(false, None);
    let cases: Vec<(&str, Value)> = vec![
        ("max_tokens=0", json!({"max_tokens": 0})),
        ("max_tokens=-1", json!({"max_tokens": -1})),
        ("max_tokens=i64max", json!({"max_tokens": i64::MAX})),
        ("max_tokens=u64max", json!({"max_tokens": u64::MAX})),
        ("max_tokens=float", json!({"max_tokens": 4.5})),
        ("max_tokens=string", json!({"max_tokens": "8"})),
        ("empty stop", json!({"stop_sequences": [""]})),
        ("huge stop", json!({"stop_sequences": vec!["x"; 5000]})),
        ("stop non-string", json!({"stop_sequences": [1, true, null]})),
        ("deep nesting", json!({"messages": [{"role": "user", "content": nested(200)}]})),
        ("unknown field", json!({"totally_unknown": {"a": [1, 2, 3]}})),
    ];
    for (label, patch) in &cases {
        let mut body = base.clone();
        if let Value::Object(m) = patch {
            for (k, v) in m {
                body[k] = v.clone();
            }
        }
        let r = post(&app, ANTHROPIC, &body).await;
        assert_client_error_or_ok(&r, &format!("anthropic {label}"));
    }

    // OpenAI: n / best_of / stop 境界 + 非有限リテラル + 誤 Content-Type。
    let oa_cases: Vec<(&str, Value)> = vec![
        ("n=0", json!({"n": 0})),
        ("n=-1", json!({"n": -1})),
        ("n=2", json!({"n": 2})),
        ("huge stop", json!({"stop": vec!["x"; 5000]})),
        ("stop non-string elems", json!({"stop": [1, true, null]})),
        ("temperature=-1", json!({"temperature": -1.0})),
        ("temperature=3", json!({"temperature": 3.0})),
        ("top_p=0", json!({"top_p": 0.0})),
        ("top_p=2", json!({"top_p": 2.0})),
        ("top_logprobs w/o logprobs", json!({"top_logprobs": 3})),
    ];
    for (label, patch) in &oa_cases {
        let mut body = oa_body(false);
        if let Value::Object(m) = patch {
            for (k, v) in m {
                body[k] = v.clone();
            }
        }
        let r = post(&app, OA_CHAT, &body).await;
        assert_client_error_or_ok(&r, &format!("openai {label}"));
    }

    // best_of は旧 completions のみ。
    let mut body = json!({"model": MODEL, "prompt": "t0", "max_tokens": 1});
    body["best_of"] = json!(2);
    assert_client_error_or_ok(&post(&app, OA_CMPL, &body).await, "completions best_of=2");

    // NaN / Infinity リテラルは JSON として不正 → 400 (panic しない)。
    for raw in [
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"temperature":NaN}"#,
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"top_p":Infinity}"#,
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"max_tokens":1e400}"#,
    ] {
        for uri in [ANTHROPIC, OA_CHAT] {
            let r = post_raw(&app, uri, "application/json", raw).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{uri} {raw}: {}",
                r.text()
            );
        }
    }

    // 誤 Content-Type でもボディは JSON として解釈する (415 にしない既存契約)。
    let r = post_raw(
        &app,
        OA_CHAT,
        "text/plain",
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"max_tokens":1}"#,
    )
    .await;
    assert_client_error_or_ok(&r, "openai text/plain");
    assert_ne!(r.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

fn nested(depth: usize) -> Value {
    let mut v = json!({"x": 1});
    for _ in 0..depth {
        v = json!([v]);
    }
    v
}

// ---------------------------------------------------------------------------
// 5. ツール引数内の NUL / CRLF はフレームを壊さない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_arguments_with_nul_and_crlf_stay_json_safe() {
    // 引数値に CR/LF/NUL を入れる (生の制御文字が JSON へ混入しないこと)。
    let value = "\r\nline1\0line2\r\n";
    let text = format!(
        "<tool_call>\n<function=echo>\n<parameter=payload>\n{value}\n</parameter>\n</function>\n</tool_call>"
    );
    let app = app_of_chunks(&text, 2);

    let mut body = an_body(true, None);
    body["max_tokens"] = json!(256);
    body["tools"] = json!([{
        "name": "echo",
        "description": "echo",
        "input_schema": {"type": "object", "properties": {"payload": {"type": "string"}}}
    }]);
    let r = post(&app, ANTHROPIC, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, "anthropic tool args");

    let mut input: Option<Value> = None;
    let mut stops = 0usize;
    for (ty, v) in &frames {
        if ty == "content_block_start" && v["content_block"]["type"] == "tool_use" {
            assert_eq!(v["content_block"]["name"], "echo");
        }
        if ty == "content_block_delta" && v["delta"]["type"] == "input_json_delta" {
            let s = v["delta"]["partial_json"].as_str().expect("partial_json");
            input = Some(serde_json::from_str(s).expect("partial_json が JSON でない"));
        }
        if ty == "message_delta" {
            assert_eq!(v["delta"]["stop_reason"], "tool_use");
        }
        if ty == "message_stop" {
            stops += 1;
        }
    }
    let input = input.expect("input_json_delta が無い");
    let payload = input["payload"].as_str().expect("payload が文字列でない");
    assert_eq!(
        payload, "\r\nline1\0line2\r\n",
        "引数値の NUL/CRLF が往復しない: {payload:?}"
    );
    assert_eq!(stops, 1);

    // OpenAI 側も同じ本文で chunk が JSON として壊れないこと。
    let app = app_of_chunks(&text, 2);
    let mut body = oa_body(true);
    body["max_tokens"] = json!(256);
    body["tools"] = json!([{
        "type": "function",
        "function": {
            "name": "echo",
            "parameters": {"type": "object", "properties": {"payload": {"type": "string"}}}
        }
    }]);
    let r = post(&app, OA_CHAT, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = openai_frames(&r, "openai tool args");
    let mut args = String::new();
    for f in &frames {
        if f == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(f).expect("chunk が JSON でない");
        if let Some(tc) = v["choices"][0]["delta"].get("tool_calls") {
            if let Some(a) = tc[0]["function"]["arguments"].as_str() {
                args.push_str(a);
            }
        }
    }
    let parsed: Value = serde_json::from_str(&args).expect("集約した arguments が JSON でない");
    assert!(parsed["payload"].as_str().is_some_and(|s| s.contains('\0')));
}

// ---------------------------------------------------------------------------
// 6. 資格情報形のクライアント入力は 400 本文で伏せる (fail-closed)
// ---------------------------------------------------------------------------

/// OpenAI 経路 (`P2921`) と同じ規則: 反射する role / block type は
/// `redact_credential_tokens` を通す。Anthropic 経路は role と system block type を
/// `{:?}` でそのまま反射しており、資格情報形の値が `error.message` に漏れていた。
#[tokio::test]
async fn anthropic_reflected_role_and_system_type_are_redacted() {
    const CANARY: &str = "sk-live-ABCDEFGH1234567890";
    let app = dummy_app();

    // messages[].role
    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}, {"role": CANARY, "content": "t1"}],
        "max_tokens": 4,
    });
    let r = post(&app, ANTHROPIC, &body).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    let msg = r.json().expect("JSON 封筒")["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(msg.contains("messages[].role"), "{msg}");
    assert!(
        !msg.contains(CANARY),
        "role の資格情報が error.message に漏れている: {msg}"
    );
    assert!(msg.contains("<redacted>"), "role が伏せられていない: {msg}");

    // system[].type
    let body = json!({
        "model": MODEL,
        "system": [{"type": CANARY, "text": "hi"}],
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 4,
    });
    let r = post(&app, ANTHROPIC, &body).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    let msg = r.json().expect("JSON 封筒")["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(msg.contains("system[0].type"), "{msg}");
    assert!(
        !msg.contains(CANARY),
        "system block type の資格情報が error.message に漏れている: {msg}"
    );
    assert!(msg.contains("<redacted>"), "system type が伏せられていない: {msg}");
}

// ---------------------------------------------------------------------------
// 7. 大量 stop 配列は 400 (上限超過) で 5xx にしない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_stop_array_is_clean_400() {
    let app = dummy_app();
    let r = post(&app, ANTHROPIC, &an_body(false, Some(json!(vec!["s"; 5000])))).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    let v = r.json().expect("JSON 封筒");
    assert_eq!(v["type"], "error");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("too many items"),
        "{v}"
    );

    let mut body = oa_body(false);
    body["stop"] = json!(vec!["s"; 5000]);
    let r = post(&app, OA_CHAT, &body).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    let v = r.json().expect("JSON 封筒");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("too many items"),
        "{v}"
    );
    assert_eq!(v["error"]["param"], "stop");
}
