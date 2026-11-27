//! Task 2474: OpenAI `stream_options.include_usage` の
//! true / false / null / 不正値と、SSE トレーラのフレーミング境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `openai_stream_usage_936.rs` / `openai_stream_usage_1501.rs`:
//!   usage の値のパリティ (stream と non-stream の一致)、`param` 付き 400
//! - `stream_usage_edge_1144.rs`: usage chunk の境界値
//! - 本ファイル: **ワイヤの形** に限定する
//!   - `include_usage: true` の本文が `data: <json>\n\n` の連結だけで、
//!     空行区切り・CR 無し・`event:`/`id:`/コメント行なしで終端が
//!     `data: [DONE]\n\n` であること
//!   - usage chunk が `[DONE]` の直前 1 個だけで、その前が finish_reason
//!     chunk、それ以外の chunk は `"usage": null` を持つこと
//!   - `false` / `null` / 未指定 / 未知フィールドは usage を一切出さず、
//!     未指定と本数・形が同じであること
//!   - `stream: false` では `stream_options` を無視する (拒否しない) こと
//!   - 不正な `include_usage` / `stream_options` は SSE を開始せず 400 で
//!     拒否されること
//!
//! ダミートークナイザと決定的モデルで HTTP ワイヤだけを見る。`src/` は
//! 変更しない (test-only スコープ)。sleep は使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_engine, dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";
const TEST_CONTEXT: usize = 512;

/// 決定的ダミーモデル (peak = 直前トークン + 1)。EOS を引かないので
/// `finish_reason = "length"` で止まる。
struct SeqModel;

impl Model for SeqModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let peak = (last + 1) % DUMMY_VOCAB;
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

fn app_from_engine(engine: Engine) -> Router {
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

/// `finish_reason = "length"` 側。
fn length_app() -> Router {
    app_from_engine(Engine::from_parts(
        Box::new(SeqModel),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    ))
}

/// greedy で t5..t11 → EOS 停止する `finish_reason = "stop"` 側。
fn stop_app() -> Router {
    app_from_engine(dummy_engine("denno-test", None).unwrap())
}

struct Resp {
    status: StatusCode,
    ctype: String,
    text: String,
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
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
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        ctype,
        text: String::from_utf8(bytes.to_vec()).unwrap(),
    }
}

/// SSE 本文を「イベント 1 個 = `data: <payload>` 1 行」に分解し、payload を
/// 到着順で返す。フレーミング自体もここで検査する:
/// - CR を含まない
/// - `\n\n` で終わる (最後の空行まで揃っている)
/// - 各ブロックは空でなく、1 行だけで、必ず `data: ` で始まる
///   (= `event:` / `id:` / `: ping` コメント行が混ざらない)
fn sse_payloads(text: &str) -> Vec<String> {
    assert!(
        !text.contains('\r'),
        "SSE 本文に CR が混ざっている: {text:?}"
    );
    let body = text
        .strip_suffix("\n\n")
        .unwrap_or_else(|| panic!("SSE 本文が空行で終わっていない: {text:?}"));
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        assert!(!block.is_empty(), "空のイベントブロックがある: {text:?}");
        assert!(
            !block.contains('\n'),
            "1 イベントが複数行になっている: {block:?}"
        );
        let payload = block
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("`data: ` 以外で始まる行がある: {block:?}"));
        out.push(payload.to_string());
    }
    out
}

/// `[DONE]` を除いた chunk を到着順で返す。
fn chunks(payloads: &[String]) -> Vec<Value> {
    payloads
        .iter()
        .filter(|p| p.as_str() != "[DONE]")
        .map(|p| serde_json::from_str(p).expect("SSE data が JSON でない"))
        .collect()
}

/// 本文比較用の正規化: `id` はリクエスト毎のランダム値なので伏せる。
/// それ以外 (created / model / fingerprint / choices / usage) はそのまま。
fn normalized(payloads: &[String]) -> Vec<Value> {
    payloads
        .iter()
        .map(|p| {
            if p.as_str() == "[DONE]" {
                Value::String("[DONE]".to_string())
            } else {
                let mut v: Value = serde_json::from_str(p).expect("SSE data が JSON でない");
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("id".to_string(), Value::String("<id>".to_string()));
                }
                v
            }
        })
        .collect()
}

/// `[DONE]` がちょうど 1 個で最後のイベントであることを確かめる。
fn assert_single_done_last(payloads: &[String]) {
    assert_eq!(
        payloads.iter().filter(|p| p.as_str() == "[DONE]").count(),
        1,
        "[DONE] が 1 個でない: {payloads:?}"
    );
    assert_eq!(
        payloads.last().map(String::as_str),
        Some("[DONE]"),
        "最後のイベントが [DONE] でない: {payloads:?}"
    );
}

fn assert_sse_ok(r: &Resp) {
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        r.ctype
    );
}

fn usage_triple(v: &Value) -> (u64, u64, u64) {
    let usage = &v["usage"];
    assert!(usage.is_object(), "usage が object でない: {v}");
    let p = usage["prompt_tokens"].as_u64().expect("prompt_tokens");
    let c = usage["completion_tokens"]
        .as_u64()
        .expect("completion_tokens");
    let t = usage["total_tokens"].as_u64().expect("total_tokens");
    assert_eq!(t, p + c, "total_tokens != prompt + completion: {usage}");
    (p, c, t)
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn completion_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "prompt": "t0 t1 t2",
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": stream,
    })
}

/// `include_usage: true` の本文が満たすべきトレーラ構造を丸ごと検査し、
/// usage 3 フィールドを返す。
fn assert_include_usage_trailer(text: &str) -> (u64, u64, u64) {
    let payloads = sse_payloads(text);
    assert_single_done_last(&payloads);
    let cs = chunks(&payloads);
    assert!(cs.len() >= 3, "chunk が少なすぎる: {cs:?}");

    // usage chunk はちょうど 1 個で、[DONE] の直前。
    let usage_idx: Vec<usize> = cs
        .iter()
        .enumerate()
        .filter(|(_, c)| c["usage"].is_object())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(usage_idx, vec![cs.len() - 1], "usage chunk の位置: {cs:?}");
    let usage_chunk = &cs[cs.len() - 1];
    assert_eq!(usage_chunk["choices"], json!([]), "usage chunk の choices");
    assert_eq!(
        payloads[payloads.len() - 2],
        usage_chunk.to_string(),
        "usage chunk が [DONE] の直前のイベントでない"
    );

    // その前は finish_reason 付き chunk。
    let finish = &cs[cs.len() - 2];
    assert_eq!(finish["choices"].as_array().map(Vec::len), Some(1));
    assert!(
        ["stop", "length", "tool_calls"].contains(
            &finish["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or_default()
        ),
        "finish_reason が想定外: {finish}"
    );

    // それ以外の chunk は `"usage": null` を明示的に持つ。
    for c in &cs[..cs.len() - 1] {
        assert_eq!(
            c.get("usage"),
            Some(&Value::Null),
            "非 usage chunk の usage が null でない: {c}"
        );
    }

    // usage chunk は他 chunk と同じ id / created / model / object。
    for key in ["id", "created", "model", "object", "system_fingerprint"] {
        assert_eq!(usage_chunk[key], cs[0][key], "usage chunk の {key} が違う");
    }
    assert_eq!(usage_chunk["object"], "chat.completion.chunk");
    usage_triple(usage_chunk)
}

// ---------------------------------------------------------------------------
// include_usage: true — トレーラのフレーミング
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_include_usage_true_exact_trailer_framing() {
    let app = length_app();
    let mut body = chat_body(true);
    body["stream_options"] = json!({"include_usage": true});
    let r = post(&app, CHAT, &body).await;
    assert_sse_ok(&r);

    let payloads = sse_payloads(&r.text);
    // 本文全体が `data: <json>` の連続で、終端は `data: [DONE]\n\n`。
    assert!(
        r.text.ends_with("data: [DONE]\n\n"),
        "終端が `data: [DONE]\\n\\n` でない: {:?}",
        &r.text[r.text.len().saturating_sub(32)..]
    );
    assert!(
        r.text.starts_with("data: {"),
        "先頭が `data: {{` でない: {:?}",
        &r.text[..r.text.len().min(16)]
    );
    let (p, c, t) = assert_include_usage_trailer(&r.text);
    assert!(p > 0 && c > 0, "usage = ({p}, {c}, {t})");
    assert!(c <= 6, "completion_tokens が max_tokens 超: {c}");

    // 全 payload は 1 行 JSON として再パースできる (途中改行なし)。
    for payload in &payloads {
        assert!(!payload.contains('\n'), "payload に改行: {payload:?}");
        if payload != "[DONE]" {
            serde_json::from_str::<Value>(payload).expect("payload が JSON でない");
        }
    }

    // length 打ち切り側なので finish_reason は "length"。
    let cs = chunks(&payloads);
    assert_eq!(cs[cs.len() - 2]["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn chat_include_usage_true_trailer_framing_on_stop() {
    let app = stop_app();
    let mut body = chat_body(true);
    body["max_tokens"] = json!(32);
    body["stream_options"] = json!({"include_usage": true});
    let r = post(&app, CHAT, &body).await;
    assert_sse_ok(&r);
    let (p, c, _) = assert_include_usage_trailer(&r.text);
    assert!(p > 0 && c > 0, "usage = ({p}, {c})");
    let cs = chunks(&sse_payloads(&r.text));
    assert_eq!(cs[cs.len() - 2]["choices"][0]["finish_reason"], "stop");
}

// ---------------------------------------------------------------------------
// include_usage: false / null / 未指定 / 未知フィールド
// ---------------------------------------------------------------------------

/// usage を出さない応答に共通のフレーミング検査 (usage 文字列ゼロ)。
fn assert_no_usage_trailer(text: &str) -> usize {
    let payloads = sse_payloads(text);
    assert_single_done_last(&payloads);
    assert!(!text.contains("\"usage\""), "usage キーが出ている: {text}");
    let cs = chunks(&payloads);
    assert!(cs.len() >= 2, "chunk が少なすぎる: {cs:?}");
    // 最後の chunk は finish_reason 付き (usage chunk ではない)。
    let last = &cs[cs.len() - 1];
    assert_eq!(last["choices"].as_array().map(Vec::len), Some(1));
    assert!(
        ["stop", "length", "tool_calls"].contains(
            &last["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or_default()
        ),
        "最後の chunk に finish_reason が無い: {last}"
    );
    cs.len()
}

#[tokio::test]
async fn chat_include_usage_false_matches_omitted() {
    let app = length_app();
    let omitted = post(&app, CHAT, &chat_body(true)).await;
    assert_sse_ok(&omitted);
    let n_omitted = assert_no_usage_trailer(&omitted.text);

    let mut body = chat_body(true);
    body["stream_options"] = json!({"include_usage": false});
    let r = post(&app, CHAT, &body).await;
    assert_sse_ok(&r);
    let n_false = assert_no_usage_trailer(&r.text);

    assert_eq!(
        n_false, n_omitted,
        "include_usage: false で chunk 本数が変わる"
    );
    // 未指定と false は chunk 本数だけでなく中身も同じ (決定的モデル)。
    assert_eq!(
        normalized(&sse_payloads(&r.text)),
        normalized(&sse_payloads(&omitted.text)),
        "include_usage: false と未指定で本文が違う"
    );
}

#[tokio::test]
async fn chat_stream_options_null_and_empty_are_omitted() {
    let app = length_app();
    let omitted = post(&app, CHAT, &chat_body(true)).await;
    assert_sse_ok(&omitted);
    let base = normalized(&sse_payloads(&omitted.text));

    for so in [Value::Null, json!({})] {
        let mut body = chat_body(true);
        body["stream_options"] = so.clone();
        let r = post(&app, CHAT, &body).await;
        assert_eq!(r.status, StatusCode::OK, "so = {so}: {}", r.text);
        assert_no_usage_trailer(&r.text);
        assert_eq!(
            normalized(&sse_payloads(&r.text)),
            base,
            "so = {so} が未指定と違う本文になった"
        );
    }
}

/// 未知フィールドは OpenAI と同じく無視される (`include_usage` の値だけが効く)。
#[tokio::test]
async fn chat_stream_options_unknown_field_is_ignored() {
    let app = length_app();

    let mut b_true = chat_body(true);
    b_true["stream_options"] = json!({"include_usage": true, "future_flag": 42});
    let with_unknown = post(&app, CHAT, &b_true).await;
    assert_sse_ok(&with_unknown);
    assert_include_usage_trailer(&with_unknown.text);

    let mut b_plain = chat_body(true);
    b_plain["stream_options"] = json!({"include_usage": true});
    let plain = post(&app, CHAT, &b_plain).await;
    assert_sse_ok(&plain);
    assert_eq!(
        normalized(&sse_payloads(&with_unknown.text)),
        normalized(&sse_payloads(&plain.text)),
        "未知フィールドで本文が変わる"
    );

    // include_usage が無く未知フィールドだけなら false 扱い。
    let mut b_off = chat_body(true);
    b_off["stream_options"] = json!({"future_flag": true});
    let off = post(&app, CHAT, &b_off).await;
    assert_sse_ok(&off);
    assert_no_usage_trailer(&off.text);
}

// ---------------------------------------------------------------------------
// stream: false — 拒否せず無視する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_non_stream_ignores_stream_options() {
    let app = length_app();
    let plain = post(&app, CHAT, &chat_body(false)).await;
    assert_eq!(plain.status, StatusCode::OK, "{}", plain.text);
    assert!(
        plain.ctype.starts_with("application/json"),
        "非ストリームの content-type: {}",
        plain.ctype
    );
    assert!(
        !plain.text.contains("data: "),
        "非ストリームに SSE data 行がある: {}",
        plain.text
    );
    let plain_v: Value = serde_json::from_str(&plain.text).unwrap();
    assert_eq!(plain_v["object"], "chat.completion");
    assert_eq!(plain_v["choices"].as_array().map(Vec::len), Some(1));
    let plain_usage = usage_triple(&plain_v);

    for so in [
        json!({"include_usage": true}),
        json!({"include_usage": false}),
        json!({}),
        Value::Null,
    ] {
        let mut body = chat_body(false);
        body["stream_options"] = so.clone();
        let r = post(&app, CHAT, &body).await;
        assert_eq!(r.status, StatusCode::OK, "so = {so}: {}", r.text);
        assert!(
            !r.ctype.starts_with("text/event-stream"),
            "so = {so} で SSE になった: {}",
            r.ctype
        );
        let v: Value = serde_json::from_str(&r.text).expect("非ストリーム本文が JSON でない");
        assert_eq!(v["object"], "chat.completion", "so = {so}");
        assert_eq!(usage_triple(&v), plain_usage, "so = {so} で usage が変わる");
        assert_eq!(
            v["choices"].as_array().map(Vec::len),
            Some(1),
            "so = {so} で choices が変わる"
        );
        // usage は応答直下に 1 個だけ (chunk ではない)。
        assert!(v["usage"].is_object(), "so = {so} で usage が無い");
    }
}

// ---------------------------------------------------------------------------
// 不正値 — SSE を開始する前に 400
// ---------------------------------------------------------------------------

fn assert_pre_sse_400(r: &Resp, want_param: &str) {
    assert_eq!(
        r.status,
        StatusCode::BAD_REQUEST,
        "400 でない: {} {}",
        r.status,
        r.text
    );
    assert!(
        !r.ctype.starts_with("text/event-stream"),
        "400 なのに SSE の content-type: {}",
        r.ctype
    );
    assert!(
        !r.text.contains("data: "),
        "400 なのに SSE data 行がある: {}",
        r.text
    );
    let v: Value = serde_json::from_str(&r.text).expect("エラー本文が JSON でない");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["param"], want_param, "body = {v}");
}

#[tokio::test]
async fn chat_invalid_include_usage_is_rejected_before_sse() {
    let app = length_app();
    for bad in [
        Value::Null,
        json!("true"),
        json!(1),
        json!(0),
        json!([]),
        json!({}),
        json!([true]),
    ] {
        let mut body = chat_body(true);
        body["stream_options"] = json!({"include_usage": bad.clone()});
        let r = post(&app, CHAT, &body).await;
        assert_pre_sse_400(&r, "stream_options.include_usage");
        let v: Value = serde_json::from_str(&r.text).unwrap();
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            msg.contains("stream_options.include_usage") && msg.contains("boolean"),
            "message が想定外: {msg:?}"
        );
    }
}

#[tokio::test]
async fn chat_invalid_stream_options_is_rejected_before_sse() {
    let app = length_app();
    for bad in [
        json!("on"),
        json!(1),
        json!(0),
        json!(true),
        json!(false),
        json!([]),
        json!([{"include_usage": true}]),
    ] {
        let mut body = chat_body(true);
        body["stream_options"] = bad.clone();
        let r = post(&app, CHAT, &body).await;
        assert_pre_sse_400(&r, "stream_options");
        let v: Value = serde_json::from_str(&r.text).unwrap();
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            msg.contains("stream_options") && msg.contains("object"),
            "message が想定外: {msg:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// /v1/completions でも同じトレーラ構造
// ---------------------------------------------------------------------------

#[tokio::test]
async fn completions_include_usage_trailer_framing() {
    let app = length_app();

    let mut body = completion_body(true);
    body["stream_options"] = json!({"include_usage": true});
    let r = post(&app, COMPLETIONS, &body).await;
    assert_sse_ok(&r);
    assert!(
        r.text.ends_with("data: [DONE]\n\n"),
        "終端が `data: [DONE]\\n\\n` でない"
    );
    let payloads = sse_payloads(&r.text);
    assert_single_done_last(&payloads);
    let cs = chunks(&payloads);
    assert!(cs.len() >= 3, "chunk が少なすぎる: {cs:?}");
    let usage_chunk = &cs[cs.len() - 1];
    assert_eq!(usage_chunk["choices"], json!([]));
    assert!(
        usage_chunk["usage"].is_object(),
        "末尾が usage chunk でない"
    );
    for c in &cs[..cs.len() - 1] {
        assert_eq!(
            c.get("usage"),
            Some(&Value::Null),
            "usage が null でない: {c}"
        );
        assert_eq!(c["object"], "text_completion", "chunk の object: {c}");
    }
    let (p, c, _) = usage_triple(usage_chunk);
    assert!(p > 0 && c > 0, "usage = ({p}, {c})");

    // false は usage 無しで、終端構造は同じ。
    let mut body = completion_body(true);
    body["stream_options"] = json!({"include_usage": false});
    let r = post(&app, COMPLETIONS, &body).await;
    assert_sse_ok(&r);
    let payloads = sse_payloads(&r.text);
    assert_single_done_last(&payloads);
    assert!(
        !r.text.contains("\"usage\""),
        "usage が出ている: {}",
        r.text
    );
}
