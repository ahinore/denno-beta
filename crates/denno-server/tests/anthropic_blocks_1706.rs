//! Task 1706: `/v1/messages` と `/v1/messages/count_tokens` の
//! 非対応 content block / 空 content 配列 / malformed `tool_use.input` 監査。
//!
//! 監査対象 (すべて Anthropic の 400 封筒 `{"type":"error","error":{...}}`):
//! - 非対応 block type (`image` / `document` / 未知 type) が message content /
//!   system / `tool_result.content` に入った場合
//! - 空の content 配列 `content: []` (user / assistant / 途中メッセージ /
//!   `stream: true`) — 黙って空文字メッセージとして生成へ流さない
//! - `tool_use.input` が object でない値 (明示 `null` / 文字列 / 配列 / 数値 /
//!   bool)。`input` 省略は引数なしツールとして `{}` を許容 (従来挙動の固定)
//! - 両端点が同じ status / 同じ `error.type` / 同じ `error.message` を返す
//! - 封筒に内部情報や base64 ペイロード (`AAAA`) が漏れない
//!
//! fixture は `tests/anthropic_blocks_edge_1264.rs` と同一 (dummy モデル +
//! dummy トークナイザ。GPU 不要・sleep 無し)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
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

async fn post_full(app: &Router, uri: &str, body: Value) -> (StatusCode, HeaderMap, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, v)
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 32,
        "temperature": 0.0,
    })
}

fn tool_defs() -> Value {
    json!([{
        "name": "get_weather",
        "description": "weather lookup",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
    }])
}

/// Anthropic のエラー封筒を厳密に検証し、`error.message` を返す。
///
/// - status 400 / content-type application/json
/// - トップレベル keys は `type` と `error` のみ
/// - `error` の keys は `type` と `message` のみ、`type` は invalid_request_error
/// - `message` は非空で、panic / backtrace / base64 断片を含まない
fn assert_clean_error(
    status: StatusCode,
    headers: &HeaderMap,
    v: &Value,
    must_contain: &[&str],
) -> String {
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    let ct = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "エラー封筒が JSON でない (content-type = {ct:?}): body = {v}"
    );

    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("body が object でない: {v}"));
    let mut top_keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    top_keys.sort_unstable();
    assert_eq!(top_keys, vec!["error", "type"], "封筒のトップレベルが余計: {v}");

    assert_eq!(v["type"], "error", "body = {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut err_keys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    err_keys.sort_unstable();
    assert_eq!(err_keys, vec!["message", "type"], "error のキーが余計: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");

    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace", "AAAA"] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    for needle in must_contain {
        assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
    }
    msg.to_string()
}

/// 両端点で同じ 400 封筒 (同じ error.type / error.message) になることを確認する。
async fn assert_both_endpoints_400(app: &Router, body: Value, must_contain: &[&str]) -> String {
    let (s1, h1, v1) = post_full(app, MESSAGES, body.clone()).await;
    let msg1 = assert_clean_error(s1, &h1, &v1, must_contain);
    let (s2, h2, v2) = post_full(app, COUNT, body).await;
    let msg2 = assert_clean_error(s2, &h2, &v2, must_contain);
    assert_eq!(v1["error"]["type"], v2["error"]["type"], "error.type 不一致");
    assert_eq!(msg1, msg2, "両端点で error.message が違う");
    msg1
}

fn media_block(ty: &str, media_type: &str) -> Value {
    json!({
        "type": ty,
        "source": {"type": "base64", "media_type": media_type, "data": "AAAA"}
    })
}

// ---------------------------------------------------------------------------
// 空 content 配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_content_array_in_user_message_is_400_on_both_endpoints() {
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([{"role": "user", "content": []}]);
    assert_both_endpoints_400(&app, body, &["at least one content block"]).await;
}

#[tokio::test]
async fn empty_content_array_in_assistant_message_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": []},
    ]);
    assert_both_endpoints_400(&app, body, &["at least one content block"]).await;
}

#[tokio::test]
async fn empty_content_array_after_valid_blocks_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([
        {"role": "user", "content": [{"type": "text", "text": "ok"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "fine"}]},
        {"role": "user", "content": []},
    ]);
    assert_both_endpoints_400(&app, body, &["at least one content block"]).await;
}

#[tokio::test]
async fn empty_content_array_with_stream_is_json_400_not_sse() {
    let app = test_app();
    let mut body = base_body();
    body["stream"] = json!(true);
    body["messages"] = json!([{"role": "user", "content": []}]);
    let (status, headers, v) = post_full(&app, MESSAGES, body).await;
    // content-type は assert_clean_error が application/json を要求する
    assert_clean_error(status, &headers, &v, &["at least one content block"]);
}

#[tokio::test]
async fn single_block_content_array_is_still_accepted() {
    // 空配列だけを拒否し、1 個以上のブロックは従来どおり受理する
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([{
        "role": "user",
        "content": [{"type": "text", "text": "hello"}],
    }]);
    let (status, _, v) = post_full(&app, COUNT, body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert!(v["input_tokens"].as_u64().unwrap_or(0) > 0, "body = {v}");
}

// ---------------------------------------------------------------------------
// 非対応 block type (message content / system / tool_result.content)
// ---------------------------------------------------------------------------

const UNSUPPORTED: [(&str, &str); 6] = [
    ("image", "image/png"),
    ("document", "application/pdf"),
    ("audio", "audio/wav"),
    ("video", "video/mp4"),
    ("thinking", "text/plain"),
    ("image_url", "text/plain"),
];

#[tokio::test]
async fn unsupported_blocks_in_message_content_are_400_on_both_endpoints() {
    let app = test_app();
    for (ty, media) in UNSUPPORTED {
        let mut body = base_body();
        body["messages"] = json!([{
            "role": "user",
            "content": [{"type": "text", "text": "look"}, media_block(ty, media)],
        }]);
        let msg = assert_both_endpoints_400(
            &app,
            body,
            &["unsupported content block type", ty],
        )
        .await;
        assert!(!msg.contains(media), "{media} が message に出ている: {msg}");
    }
}

#[tokio::test]
async fn unsupported_blocks_in_system_are_400_on_both_endpoints() {
    let app = test_app();
    for (ty, media) in UNSUPPORTED {
        let mut body = base_body();
        body["system"] = json!([{"type": "text", "text": "ok"}, media_block(ty, media)]);
        assert_both_endpoints_400(&app, body, &["system[1].type", ty]).await;
    }
}

#[tokio::test]
async fn unsupported_block_without_type_field_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([{
        "role": "user",
        "content": [{"text": "no type here"}],
    }]);
    assert_both_endpoints_400(&app, body, &["unsupported content block type"]).await;
}

#[tokio::test]
async fn non_object_block_in_content_array_is_400() {
    let app = test_app();
    for block in [json!("plain"), json!(7), json!([1, 2]), json!(null)] {
        let mut body = base_body();
        body["messages"] = json!([{"role": "user", "content": [block]}]);
        assert_both_endpoints_400(&app, body, &["unsupported content block type"]).await;
    }
}

#[tokio::test]
async fn unsupported_block_inside_tool_result_content_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [{
            "type": "tool_use",
            "id": "toolu_1",
            "name": "get_weather",
            "input": {"city": "Tokyo"}
        }]},
        {"role": "user", "content": [{
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": [media_block("image", "image/png")]
        }]},
    ]);
    assert_both_endpoints_400(
        &app,
        body,
        &["unsupported tool_result content block type", "image"],
    )
    .await;
}

// ---------------------------------------------------------------------------
// malformed tool_use.input
// ---------------------------------------------------------------------------

fn body_with_assistant_tool_use(block: Value) -> Value {
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [block]},
        {"role": "user", "content": "thanks"},
    ]);
    body
}

#[tokio::test]
async fn tool_use_input_null_is_400_on_both_endpoints() {
    let app = test_app();
    let body = body_with_assistant_tool_use(json!({
        "type": "tool_use",
        "id": "toolu_1",
        "name": "get_weather",
        "input": null
    }));
    assert_both_endpoints_400(&app, body, &["tool_use.input must be an object"]).await;
}

#[tokio::test]
async fn tool_use_input_non_object_values_are_400_on_both_endpoints() {
    let app = test_app();
    for input in [
        json!("city=Tokyo"),
        json!([1, 2]),
        json!(3),
        json!(true),
    ] {
        let body = body_with_assistant_tool_use(json!({
            "type": "tool_use",
            "id": "toolu_1",
            "name": "get_weather",
            "input": input
        }));
        let msg =
            assert_both_endpoints_400(&app, body, &["tool_use.input must be an object"]).await;
        // 入力値そのものがエラーメッセージへ漏れない
        assert!(!msg.contains("city=Tokyo"), "input が漏れている: {msg}");
    }
}

#[tokio::test]
async fn tool_use_input_omitted_is_treated_as_empty_object() {
    // 引数なしツールのため `input` を省略するクライアントは従来どおり受理し、
    // 明示 `{}` と同じ input_tokens になることを固定する。
    let app = test_app();
    let omitted = body_with_assistant_tool_use(json!({
        "type": "tool_use",
        "id": "toolu_1",
        "name": "get_weather"
    }));
    let explicit = body_with_assistant_tool_use(json!({
        "type": "tool_use",
        "id": "toolu_1",
        "name": "get_weather",
        "input": {}
    }));
    let (s1, _, a) = post_full(&app, COUNT, omitted).await;
    assert_eq!(s1, StatusCode::OK, "body = {a}");
    let (s2, _, b) = post_full(&app, COUNT, explicit).await;
    assert_eq!(s2, StatusCode::OK, "body = {b}");
    assert_eq!(
        a["input_tokens"], b["input_tokens"],
        "input 省略と {{}} で input_tokens が違う: {a} vs {b}"
    );
}
