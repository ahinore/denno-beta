//! task 3296: `/v1/chat/completions` の `max_tokens` と
//! `max_completion_tokens` の相互作用監査 (両方指定 / 片方 0 / 負値 / 巨大値 / null /
//! 型違い)。
//!
//! 規則 (docs/api.md §POST /v1/chat/completions):
//! - `max_tokens` 優先。`max_tokens` が無い (未指定 or null) 時だけ
//!   `max_completion_tokens` を使う。
//! - 未指定は既定 1024 (`DEFAULT_MAX_TOKENS`)、明示は上限 4096
//!   (`MAX_TOKENS_CLAMP`) で clamp。0 は「prefill のみ」の明示指定として尊重。
//! - 負値は 400 `invalid_request_error` で `error.param` にフィールド名。
//! - 型違い / i64 に収まらない巨大値も 400。負値と同じく `error.param` を持つ
//!   (本タスクで揃えた)。
//!
//! 生成は EOS を決して選ばないローカルダミーモデル (EndlessModel) で行うため、
//! 生成は必ず実効 max_tokens で打ち切られ、`usage.completion_tokens` と
//! `finish_reason = "length"` から実効値を直接観測できる。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, DEFAULT_MAX_TOKENS, MAX_TOKENS_CLAMP};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// テスト用モデルのコンテキスト長 (clamp 上限 4096 + プロンプトが収まる大きさ)
const TEST_CONTEXT: usize = 8192;

/// EOS を決して出力しない決定論的ダミーモデル (max_tokens_default.rs と同一方式)。
struct EndlessModel;

impl Model for EndlessModel {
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
        let peak = if peak == DUMMY_EOS as usize { peak + 1 } else { peak };
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(EndlessModel), tok, "denno-test", None);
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

async fn post_chat(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

/// 非ストリームの実効 max_tokens を `usage.completion_tokens` で観測する。
async fn completion_tokens(app: &Router, body: Value) -> u64 {
    let (status, v) = post_chat(app, body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "body = {v}");
    v["usage"]["completion_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("completion_tokens missing: {v}"))
}

/// 400 の共通形 (`error.type` / `error.param`) を検査する。
fn assert_invalid_param(v: &Value, param: &str) {
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["param"], param, "body = {v}");
}

fn chat_body(extra: Value) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    });
    if let (Some(dst), Some(src)) = (body.as_object_mut(), extra.as_object()) {
        for (k, val) in src {
            dst.insert(k.clone(), val.clone());
        }
    }
    body
}

// ---------- 両方指定 ----------

#[tokio::test]
async fn both_set_max_tokens_wins() {
    let app = test_app();
    let n = completion_tokens(
        &app,
        chat_body(json!({"max_tokens": 5, "max_completion_tokens": 9})),
    )
    .await;
    assert_eq!(n, 5);
}

/// max_tokens 側が clamp される場合も優先順位は変わらない
/// (max_tokens=5000 → 4096。alias=5 には落ちない。docs/api.md の規則どおり)。
#[tokio::test]
async fn both_set_max_tokens_clamped_not_alias() {
    let app = test_app();
    let n = completion_tokens(
        &app,
        chat_body(json!({"max_tokens": 5000, "max_completion_tokens": 5})),
    )
    .await;
    assert_eq!(n, MAX_TOKENS_CLAMP as u64);
}

// ---------- 0 ----------

#[tokio::test]
async fn max_tokens_zero_wins_over_alias() {
    let app = test_app();
    let (status, v) = post_chat(
        &app,
        chat_body(json!({"max_tokens": 0, "max_completion_tokens": 9})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "body = {v}");
    assert_eq!(v["usage"]["completion_tokens"], 0);
    assert_eq!(v["choices"][0]["message"]["content"], "");
}

#[tokio::test]
async fn alias_zero_only_is_respected() {
    let app = test_app();
    let n = completion_tokens(&app, chat_body(json!({"max_completion_tokens": 0}))).await;
    assert_eq!(n, 0);
}

#[tokio::test]
async fn both_zero_is_zero() {
    let app = test_app();
    let n = completion_tokens(
        &app,
        chat_body(json!({"max_tokens": 0, "max_completion_tokens": 0})),
    )
    .await;
    assert_eq!(n, 0);
}

// ---------- 負値 ----------

#[tokio::test]
async fn negative_max_tokens_is_400_with_param() {
    let app = test_app();
    let (status, v) = post_chat(&app, chat_body(json!({"max_tokens": -1}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_tokens");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("must be >= 0"), "message = {msg}");
}

#[tokio::test]
async fn negative_alias_is_400_with_param() {
    let app = test_app();
    let (status, v) = post_chat(&app, chat_body(json!({"max_completion_tokens": -7}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_completion_tokens");
}

/// 両方負値 → 検証順で max_tokens を報告 (決定的)。
#[tokio::test]
async fn both_negative_reports_max_tokens_first() {
    let app = test_app();
    let (status, v) = post_chat(
        &app,
        chat_body(json!({"max_tokens": -2, "max_completion_tokens": -3})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_tokens");
}

/// max_tokens が負値なら、alias が有効でも 400 (優先順位より検証が先)。
#[tokio::test]
async fn negative_max_tokens_rejected_even_with_valid_alias() {
    let app = test_app();
    let (status, v) = post_chat(
        &app,
        chat_body(json!({"max_tokens": -1, "max_completion_tokens": 9})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_tokens");
}

// ---------- 巨大値 ----------

#[tokio::test]
async fn huge_max_tokens_is_clamped() {
    let app = test_app();
    let n = completion_tokens(&app, chat_body(json!({"max_tokens": i64::MAX}))).await;
    assert_eq!(n, MAX_TOKENS_CLAMP as u64);
}

#[tokio::test]
async fn huge_alias_only_is_clamped() {
    let app = test_app();
    let n = completion_tokens(&app, chat_body(json!({"max_completion_tokens": i64::MAX}))).await;
    assert_eq!(n, MAX_TOKENS_CLAMP as u64);
}

/// i64 に収まらない整数は 400 (silent clamp しない) で param 付き。
#[tokio::test]
async fn beyond_i64_is_400_with_param() {
    let app = test_app();
    let body = format!(
        r#"{{"model":"denno-test","temperature":0.0,"messages":[{{"role":"user","content":"t0"}}],"max_tokens":{}}}"#,
        u64::MAX
    );
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    assert_invalid_param(&v, "max_tokens");
}

// ---------- null ----------

#[tokio::test]
async fn null_both_uses_default() {
    let app = test_app();
    let n = completion_tokens(
        &app,
        chat_body(json!({"max_tokens": Value::Null, "max_completion_tokens": Value::Null})),
    )
    .await;
    assert_eq!(n, DEFAULT_MAX_TOKENS as u64);
}

#[tokio::test]
async fn null_max_tokens_falls_back_to_alias() {
    let app = test_app();
    let n = completion_tokens(
        &app,
        chat_body(json!({"max_tokens": Value::Null, "max_completion_tokens": 7})),
    )
    .await;
    assert_eq!(n, 7);
}

// ---------- 型違い ----------

#[tokio::test]
async fn wrong_type_max_tokens_is_400_with_param() {
    let app = test_app();
    let (status, v) = post_chat(&app, chat_body(json!({"max_tokens": "5"}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_tokens");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("invalid type"), "message = {msg}");
    assert!(msg.contains("expected i64"), "message = {msg}");
}

#[tokio::test]
async fn wrong_type_alias_is_400_with_param() {
    let app = test_app();
    let (status, v) = post_chat(&app, chat_body(json!({"max_completion_tokens": [5]}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_completion_tokens");
}

#[tokio::test]
async fn float_max_tokens_is_400_with_param() {
    let app = test_app();
    let (status, v) = post_chat(&app, chat_body(json!({"max_tokens": 5.5}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_invalid_param(&v, "max_tokens");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("expected i64"), "message = {msg}");
}

// ---------- ストリーム ----------

/// stream=true でも同じ実効値 (最終 chunk の finish_reason と usage chunk)。
#[tokio::test]
async fn stream_both_set_uses_max_tokens() {
    let app = test_app();
    let body = chat_body(json!({
        "max_tokens": 5,
        "max_completion_tokens": 9,
        "stream": true,
        "stream_options": {"include_usage": true},
    }));
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();

    let mut finish = None;
    let mut usage = None;
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if v["choices"][0]["finish_reason"].is_string() {
                    finish = Some(v["choices"][0]["finish_reason"].clone());
                }
                if v["usage"].is_object() {
                    usage = Some(v["usage"]["completion_tokens"].clone());
                }
            }
        }
    }
    assert_eq!(finish, Some(json!("length")), "SSE:\n{text}");
    assert_eq!(usage, Some(json!(5)), "SSE:\n{text}");
}
