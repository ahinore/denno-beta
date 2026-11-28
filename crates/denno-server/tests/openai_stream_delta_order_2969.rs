//! Task 2969: OpenAI `/v1/chat/completions` の SSE delta 順序と role 監査。
//!
//! 監査対象 (`src/openai.rs` の `stream_response`) を HTTP ワイヤで確認する:
//!
//! 1. 先頭 chunk だけが `delta.role == "assistant"` を持ち、中間 chunk は
//!    `delta.content` のみ (role を再送しない)。最終の choices 付き chunk は
//!    `delta: {}` かつ `finish_reason` が `"stop"` / `"length"` /
//!    `"tool_calls"` のいずれかで、ストリームは `data: [DONE]` で終わる。
//! 2. 同一 seed / temperature 0 の決定的モデルで、ストリームの
//!    `delta.content` 連結が非ストリームの `choices[0].message.content` と
//!    バイト単位で一致する。
//! 3. `id` / `model` / `created` は usage chunk を含む全 chunk で同一。
//!
//! ダミーモデル + ダミートークナイザで `src/` は変更しない (test-only)。
//! sleep は使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_engine, dummy_tokenizer, tool_tokenizer, ScriptModel, DUMMY_EOS, DUMMY_VOCAB, TOOL_VOCAB,
};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const TEST_CONTEXT: usize = 512;
const SEED: u64 = 42;

/// 決定的ダミーモデル (peak = 直前トークン + 1)。EOS を引かないので
/// `max_tokens` で `finish_reason = "length"` になる。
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

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 本文 "Checking." + 完全な tool_call block 1 個 (`city=Tokyo`) + eos。
fn tool_script() -> Vec<u32> {
    [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        ">",
        "Ċ",
        "<parameter=",
        "city",
        ">",
        "Ċ",
        "Tokyo",
        "Ċ",
        "</parameter>",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

/// `finish_reason = "tool_calls"` 側。
fn tool_app() -> Router {
    let model = ScriptModel::new(tool_script(), tid("t1"));
    app_from_engine(Engine::from_parts(
        Box::new(model),
        tool_tokenizer().unwrap(),
        "denno-test",
        None,
    ))
}

fn tools_json() -> Value {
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
    }])
}

struct Resp {
    status: StatusCode,
    ctype: String,
    text: String,
}

async fn post(app: &Router, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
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
        text: String::from_utf8(bytes.to_vec()).expect("応答が妥当な UTF-8 ではない"),
    }
}

/// SSE 本文を data payload 列に分解する (`: ping` コメント行は捨てる)。
fn sse_payloads(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        let frame = frame.trim_end_matches('\n');
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let data = frame
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("`data: ` で始まらない SSE フレーム: {frame:?}"));
        assert!(
            !data.contains('\n'),
            "1 フレームに複数行の data がある: {frame:?}"
        );
        out.push(data.to_string());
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

/// 終端が `[DONE]` 1 個だけであることを検査する。
fn assert_done_last(payloads: &[String]) {
    assert_eq!(
        payloads.iter().filter(|p| p.as_str() == "[DONE]").count(),
        1,
        "[DONE] が 1 個でない: {payloads:?}"
    );
    assert_eq!(
        payloads.last().map(String::as_str),
        Some("[DONE]"),
        "最後が [DONE] でない: {payloads:?}"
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

fn non_stream_content(v: &Value) -> String {
    v["choices"][0]["message"]["content"]
        .as_str()
        .expect("非ストリームに content が無い")
        .to_string()
}

/// ストリームの delta 順序 / role / finish_reason を検査し、content 連結と
/// 先頭 chunk を返す。
///
/// - chunk 0 だけが `delta.role == "assistant"` (content は空文字)
/// - それ以降の chunk は role を持たない
/// - finish_reason は最終の choices 付き chunk だけ非 null で、delta は `{}`
/// - usage chunk があれば choices は空配列
fn audit_stream(r: &Resp, expected_finish: &str) -> (String, Value) {
    assert_sse_ok(r);
    let payloads = sse_payloads(&r.text);
    assert_done_last(&payloads);
    let cs = chunks(&payloads);
    assert!(cs.len() >= 2, "chunk が少なすぎる: {cs:?}");

    let first = &cs[0];
    let first_choice = &first["choices"][0];
    assert_eq!(
        first_choice["delta"]["role"], "assistant",
        "先頭 chunk の role が assistant でない: {first}"
    );
    assert_eq!(
        first_choice["delta"]["content"], "",
        "先頭 chunk の content が空文字でない: {first}"
    );
    assert!(
        first_choice["finish_reason"].is_null(),
        "先頭 chunk に finish_reason がある: {first}"
    );

    // id / model / created は usage chunk を含む全 chunk で同一。
    for (i, c) in cs.iter().enumerate() {
        assert_eq!(c["id"], first["id"], "chunk {i} で id が揺れている: {c}");
        assert_eq!(
            c["model"], first["model"],
            "chunk {i} で model が揺れている: {c}"
        );
        assert_eq!(
            c["created"], first["created"],
            "chunk {i} で created が揺れている: {c}"
        );
        assert!(
            c["id"]
                .as_str()
                .map(|s| s.starts_with("chatcmpl-"))
                .unwrap_or(false),
            "chunk {i} の id の形が想定外: {c}"
        );
        assert_eq!(c["object"], "chat.completion.chunk", "chunk {i}: {c}");
    }

    let mut content = String::new();
    let mut finish_positions: Vec<usize> = Vec::new();
    let mut generation_last: Option<usize> = None;
    for (i, c) in cs.iter().enumerate() {
        let choices = c["choices"]
            .as_array()
            .unwrap_or_else(|| panic!("chunk {i} の choices が配列でない: {c}"));
        if choices.is_empty() {
            // usage chunk (choices: [])。生成 chunk ではない。
            assert!(
                c["usage"].is_object(),
                "chunk {i} が空 choices なのに usage が無い: {c}"
            );
            continue;
        }
        assert_eq!(choices.len(), 1, "chunk {i} の choices 長が 1 でない: {c}");
        let choice = &choices[0];
        assert_eq!(choice["index"], 0, "chunk {i} の index が 0 でない: {c}");
        let delta = &choice["delta"];

        if i == 0 {
            assert_eq!(delta["role"], "assistant", "先頭 chunk: {c}");
        } else {
            assert!(
                delta.get("role").is_none(),
                "chunk {i} が role を再送している: {c}"
            );
        }
        if let Some(t) = delta["content"].as_str() {
            content.push_str(t);
        }
        if !choice["finish_reason"].is_null() {
            finish_positions.push(i);
            assert_eq!(
                delta,
                &json!({}),
                "finish_reason chunk {i} の delta が空でない: {c}"
            );
            assert_eq!(
                choice["finish_reason"], expected_finish,
                "chunk {i} の finish_reason が想定外: {c}"
            );
        }
        generation_last = Some(i);
    }

    assert_eq!(
        finish_positions.len(),
        1,
        "finish_reason 非 null が 1 個でない: {finish_positions:?} / {cs:?}"
    );
    assert_eq!(
        Some(finish_positions[0]),
        generation_last,
        "finish_reason が最終の生成 chunk に無い: {cs:?}"
    );
    (content, first.clone())
}

fn chat_body(stream: bool, max_tokens: u64) -> Value {
    json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": SEED,
        "stream": stream,
    })
}

// ---------------------------------------------------------------------------
// 1. stop: role / delta 順序 / finish_reason / [DONE] / content パリティ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_stream_delta_order_and_content_parity() {
    let app = stop_app();
    let body = chat_body(false, 32);

    let ns = post(&app, &body).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text);
    let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
    assert_eq!(ns_v["choices"][0]["finish_reason"], "stop");
    let expected = non_stream_content(&ns_v);
    assert!(!expected.is_empty(), "非ストリームの content が空");

    let mut sb = body.clone();
    sb["stream"] = json!(true);
    let s = post(&app, &sb).await;
    let (streamed, _first) = audit_stream(&s, "stop");
    assert_eq!(
        streamed, expected,
        "stream の delta.content 連結が非ストリームと一致しない"
    );
}

// ---------------------------------------------------------------------------
// 2. length: 打ち切りでも同じ不変条件 + content パリティ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn length_stream_delta_order_and_content_parity() {
    let app = length_app();
    let body = chat_body(false, 6);

    let ns = post(&app, &body).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text);
    let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
    assert_eq!(ns_v["choices"][0]["finish_reason"], "length");
    let expected = non_stream_content(&ns_v);
    assert!(!expected.is_empty(), "非ストリームの content が空");

    let mut sb = body.clone();
    sb["stream"] = json!(true);
    let s = post(&app, &sb).await;
    let (streamed, _first) = audit_stream(&s, "length");
    assert_eq!(
        streamed, expected,
        "stream の delta.content 連結が非ストリームと一致しない"
    );
}

// ---------------------------------------------------------------------------
// 3. tool_calls: finish_reason の厳密一致 (delta は tool_calls / 空)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_calls_stream_finish_reason_and_content_parity() {
    let app = tool_app();
    let mut body = chat_body(false, 64);
    body["tools"] = tools_json();

    let ns = post(&app, &body).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text);
    let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
    assert_eq!(ns_v["choices"][0]["finish_reason"], "tool_calls");
    assert!(
        ns_v["choices"][0]["message"]["tool_calls"].is_array(),
        "非ストリームに tool_calls が無い: {ns_v}"
    );
    let expected = non_stream_content(&ns_v);

    let mut sb = body.clone();
    sb["stream"] = json!(true);
    // ScriptModel は 1 エンジン 1 スクリプトなので、stream 用に新しい app を作る。
    let stream_app = tool_app();
    let s = post(&stream_app, &sb).await;
    let (streamed, _first) = audit_stream(&s, "tool_calls");
    assert_eq!(
        streamed, expected,
        "stream の delta.content 連結が非ストリームと一致しない"
    );
}

// ---------------------------------------------------------------------------
// 4. include_usage: usage chunk を挟んでも共通フィールドが揺れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn include_usage_keeps_id_model_created_stable() {
    let app = stop_app();
    let mut body = chat_body(true, 32);
    body["stream_options"] = json!({"include_usage": true});

    let s = post(&app, &body).await;
    let (_content, first) = audit_stream(&s, "stop");

    let payloads = sse_payloads(&s.text);
    assert_done_last(&payloads);
    let cs = chunks(&payloads);
    let usage_chunks: Vec<&Value> = cs.iter().filter(|c| c["usage"].is_object()).collect();
    assert_eq!(usage_chunks.len(), 1, "usage chunk が 1 個でない: {cs:?}");
    let usage = usage_chunks[0];
    assert_eq!(
        usage["choices"],
        json!([]),
        "usage chunk の choices: {usage}"
    );
    assert_eq!(usage["id"], first["id"], "usage chunk の id が揺れている");
    assert_eq!(
        usage["model"], first["model"],
        "usage chunk の model が揺れている"
    );
    assert_eq!(
        usage["created"], first["created"],
        "usage chunk の created が揺れている"
    );
}
