//! Task 2391: Anthropic `/v1/messages` content block 解析の監査。
//!
//! 監査対象 (すべて Anthropic の 400 封筒 `{"type":"error","error":{...}}` か、
//! 正しい多ブロック会話としての 200):
//!
//! - 非対応 block type (`image` / `document` / `audio` / `video` / `thinking` /
//!   `image_url` / `redacted_thinking` / 未知 type) が message content に入った場合
//! - 必須フィールドの欠落 (`tool_use.id` / `tool_use.name` / `tool_result.tool_use_id`)
//! - 重複する `tool_use.id` (同一メッセージ内 / 異なる assistant メッセージ間)
//! - 空配列 (`content: []` と `tool_result.content: []`)
//! - 正常な text + tool_use + tool_result の多ブロック会話が通ること
//! - malformed block の error.message が資格情報の形をした値を反射しないこと
//!   (`redact_credential_tokens` と同じ規則)
//!
//! fixture は `tests/anthropic_blocks_1706.rs` と同一 (dummy モデル +
//! dummy トークナイザ。GPU 不要・sleep 無し・ネットワーク不要)。
//!
//! `src/` の数値経路には触れない。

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

/// 資格情報の形をした canary (`redact_credential_tokens` が伏せる綴り)。
const SECRET: &str = "sk-canary2391xyz987654321";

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

fn media_block(ty: &str, media_type: &str) -> Value {
    json!({
        "type": ty,
        "source": {"type": "base64", "media_type": media_type, "data": "AAAA"}
    })
}

/// Anthropic の 400 封筒を厳密に検証し、`error.message` を返す。
///
/// - status 400 / content-type application/json
/// - トップレベル keys は `type` と `error` のみ、`error` は `type` と `message` のみ
/// - `type` は `error` / `error.type` は `invalid_request_error`
/// - `message` は非空で、panic / backtrace / base64 断片 / canary 秘密を含まない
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
    assert_eq!(
        top_keys,
        vec!["error", "type"],
        "封筒のトップレベルが余計: {v}"
    );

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
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace", "AAAA", SECRET] {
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

/// 両端点 (`/v1/messages` と `/v1/messages/count_tokens`) が同じ 400 封筒を
/// 返すことを確認する。
async fn assert_both_400(app: &Router, body: Value, must_contain: &[&str]) -> String {
    let (s1, h1, v1) = post_full(app, MESSAGES, body.clone()).await;
    let msg1 = assert_clean_error(s1, &h1, &v1, must_contain);
    let (s2, h2, v2) = post_full(app, COUNT, body).await;
    let msg2 = assert_clean_error(s2, &h2, &v2, must_contain);
    assert_eq!(
        v1["error"]["type"], v2["error"]["type"],
        "error.type 不一致"
    );
    assert_eq!(msg1, msg2, "両端点で error.message が違う");
    msg1
}

fn user(content: Value) -> Value {
    json!({"role": "user", "content": content})
}

fn assistant(content: Value) -> Value {
    json!({"role": "assistant", "content": content})
}

fn tool_use_block(id: &str, name: &str, input: Value) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": input})
}

fn tool_result_block(tool_use_id: &str, content: Value) -> Value {
    json!({"type": "tool_result", "tool_use_id": tool_use_id, "content": content})
}

/// tool_use 1 件 + その tool_result 1 件の 3 メッセージ会話。
fn round_trip() -> Value {
    json!([
        user(json!("weather in tokyo?")),
        assistant(json!([tool_use_block(
            "toolu_1",
            "get_weather",
            json!({"city": "Tokyo"})
        )])),
        user(json!([tool_result_block("toolu_1", json!("sunny 25C"))])),
    ])
}

// ---------------------------------------------------------------------------
// A. 非対応 block type
// ---------------------------------------------------------------------------

const UNSUPPORTED: [(&str, &str); 8] = [
    ("image", "image/png"),
    ("document", "application/pdf"),
    ("audio", "audio/wav"),
    ("video", "video/mp4"),
    ("thinking", "text/plain"),
    ("image_url", "text/plain"),
    ("redacted_thinking", "text/plain"),
    ("mystery_block", "text/plain"),
];

#[tokio::test]
async fn unsupported_block_types_are_400_on_both_endpoints() {
    let app = test_app();
    for (ty, media) in UNSUPPORTED {
        let mut body = base_body();
        body["messages"] = json!([{
            "role": "user",
            "content": [{"type": "text", "text": "look"}, media_block(ty, media)],
        }]);
        let msg = assert_both_400(&app, body, &["unsupported content block type", ty]).await;
        // base64 ペイロードは message へ漏れない
        assert!(!msg.contains("AAAA"), "base64 が漏れている: {msg}");
    }
}

#[tokio::test]
async fn unsupported_block_without_type_field_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([user(json!([{"text": "no type here"}]))]);
    assert_both_400(&app, body, &["unsupported content block type"]).await;
}

#[tokio::test]
async fn non_object_block_in_content_array_is_400() {
    let app = test_app();
    for block in [
        json!("plain"),
        json!(7),
        json!([1, 2]),
        json!(null),
        json!(true),
    ] {
        let mut body = base_body();
        body["messages"] = json!([user(json!([block]))]);
        assert_both_400(&app, body, &["unsupported content block type"]).await;
    }
}

// ---------------------------------------------------------------------------
// B. 必須フィールドの欠落
// ---------------------------------------------------------------------------

/// assistant メッセージ 1 件だけを持つ、tool_use block 差し替え用の会話。
fn assistant_with_block(block: Value) -> Value {
    json!([user(json!("weather?")), assistant(json!([block]))])
}

#[tokio::test]
async fn tool_use_missing_or_empty_id_is_400() {
    let app = test_app();
    for block in [
        json!({"type": "tool_use", "name": "get_weather", "input": {}}),
        json!({"type": "tool_use", "id": "", "name": "get_weather", "input": {}}),
        json!({"type": "tool_use", "id": null, "name": "get_weather", "input": {}}),
        json!({"type": "tool_use", "id": 7, "name": "get_weather", "input": {}}),
    ] {
        let mut body = base_body();
        body["tools"] = tool_defs();
        body["messages"] = assistant_with_block(block);
        assert_both_400(&app, body, &["tool_use.id must be a non-empty string"]).await;
    }
}

#[tokio::test]
async fn tool_use_missing_or_empty_name_is_400() {
    let app = test_app();
    for block in [
        json!({"type": "tool_use", "id": "toolu_1", "input": {}}),
        json!({"type": "tool_use", "id": "toolu_1", "name": "", "input": {}}),
        json!({"type": "tool_use", "id": "toolu_1", "name": null, "input": {}}),
        json!({"type": "tool_use", "id": "toolu_1", "name": 3, "input": {}}),
    ] {
        let mut body = base_body();
        body["tools"] = tool_defs();
        body["messages"] = assistant_with_block(block);
        assert_both_400(&app, body, &["tool_use.name must be a non-empty string"]).await;
    }
}

#[tokio::test]
async fn tool_use_non_object_input_is_400() {
    let app = test_app();
    for input in [
        json!(null),
        json!("city=Tokyo"),
        json!([1, 2]),
        json!(3),
        json!(true),
    ] {
        let mut body = base_body();
        body["tools"] = tool_defs();
        body["messages"] = assistant_with_block(tool_use_block("toolu_1", "get_weather", input));
        assert_both_400(&app, body, &["tool_use.input must be an object"]).await;
    }
}

#[tokio::test]
async fn tool_result_missing_or_empty_tool_use_id_is_400() {
    let app = test_app();
    for block in [
        json!({"type": "tool_result", "content": "x"}),
        json!({"type": "tool_result", "tool_use_id": "", "content": "x"}),
        json!({"type": "tool_result", "tool_use_id": null, "content": "x"}),
        json!({"type": "tool_result", "tool_use_id": 7, "content": "x"}),
    ] {
        let mut body = base_body();
        body["tools"] = tool_defs();
        body["messages"] = json!([
            user(json!("weather?")),
            assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
            user(json!([block])),
        ]);
        assert_both_400(
            &app,
            body,
            &["tool_result.tool_use_id must be a non-empty string"],
        )
        .await;
    }
}

#[tokio::test]
async fn tool_result_unknown_tool_use_id_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("weather?")),
        assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
        user(json!([tool_result_block("toolu_unknown", json!("x"))])),
    ]);
    assert_both_400(
        &app,
        body,
        &["does not match any tool_use block in a previous assistant message"],
    )
    .await;
}

#[tokio::test]
async fn tool_result_wrong_content_type_is_400() {
    let app = test_app();
    for content in [json!(3), json!(true), json!({"a": 1})] {
        let mut body = base_body();
        body["tools"] = tool_defs();
        body["messages"] = json!([
            user(json!("weather?")),
            assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
            user(json!([tool_result_block("toolu_1", content)])),
        ]);
        assert_both_400(
            &app,
            body,
            &["tool_result.content must be a string or an array of text blocks"],
        )
        .await;
    }
}

#[tokio::test]
async fn tool_result_text_item_non_string_text_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("weather?")),
        assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
        user(json!([tool_result_block(
            "toolu_1",
            json!([{"type": "text", "text": 7}])
        )])),
    ]);
    assert_both_400(&app, body, &["tool_result.content[].text must be a string"]).await;
}

#[tokio::test]
async fn tool_result_non_text_item_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("weather?")),
        assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
        user(json!([tool_result_block(
            "toolu_1",
            json!([media_block("image", "image/png")])
        )])),
    ]);
    assert_both_400(
        &app,
        body,
        &["unsupported tool_result content block type", "image"],
    )
    .await;
}

// ---------------------------------------------------------------------------
// C. 重複 tool_use id
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_tool_use_id_in_same_message_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("two lookups")),
        assistant(json!([
            tool_use_block("toolu_dup", "get_weather", json!({"city": "A"})),
            tool_use_block("toolu_dup", "get_weather", json!({"city": "B"})),
        ])),
    ]);
    assert_both_400(&app, body, &["duplicate id", "toolu_dup"]).await;
}

#[tokio::test]
async fn duplicate_tool_use_id_across_messages_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("first")),
        assistant(json!([tool_use_block(
            "toolu_dup",
            "get_weather",
            json!({})
        )])),
        user(json!([tool_result_block("toolu_dup", json!("ok"))])),
        assistant(json!([tool_use_block(
            "toolu_dup",
            "get_weather",
            json!({})
        )])),
    ]);
    assert_both_400(&app, body, &["duplicate id", "toolu_dup"]).await;
}

// ---------------------------------------------------------------------------
// D. 空配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_message_content_array_is_400() {
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([user(json!([]))]);
    assert_both_400(&app, body, &["at least one content block"]).await;
}

#[tokio::test]
async fn empty_tool_result_content_array_is_handled_without_panic() {
    // Anthropic は空 tool_result を実質空応答として扱う。denno は 400 にせず
    // `<tool_response>` の空本文として受理する (従来挙動の固定)。
    // 重要なのは panic / 500 にならず、正しい封筒 (200) を返すこと。
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("weather?")),
        assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
        user(json!([tool_result_block("toolu_1", json!([]))])),
    ]);
    let (status, _, v) = post_full(&app, COUNT, body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "空 tool_result が 500 になった: {v}"
    );
    assert!(
        v["input_tokens"].as_u64().unwrap_or(0) > 0,
        "input_tokens が 0: {v}"
    );
}

// ---------------------------------------------------------------------------
// E. 正常な多ブロック会話
// ---------------------------------------------------------------------------

#[tokio::test]
async fn valid_multiblock_conversation_is_accepted() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!([{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}])),
        assistant(json!([
            {"type": "text", "text": "checking"},
            tool_use_block("toolu_a", "get_weather", json!({"city": "Tokyo"})),
            tool_use_block("toolu_b", "get_weather", json!({"city": "Osaka"})),
        ])),
        user(json!([
            tool_result_block("toolu_a", json!("sunny")),
            tool_result_block("toolu_b", json!([{"type": "text", "text": "rain"}])),
        ])),
    ]);
    let (status, _, v) = post_full(&app, COUNT, body).await;
    assert_eq!(status, StatusCode::OK, "多ブロック会話が拒否された: {v}");
    assert!(
        v["input_tokens"].as_u64().unwrap_or(0) > 0,
        "input_tokens が 0: {v}"
    );
}

#[tokio::test]
async fn distinct_tool_use_ids_in_sequence_are_accepted() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = round_trip();
    // 2 ラウンド目 (別 id) を足しても通る
    body["messages"].as_array_mut().unwrap().extend(
        json!([
            assistant(json!([tool_use_block("toolu_2", "get_weather", json!({}))])),
            user(json!([tool_result_block("toolu_2", json!("cloudy"))])),
        ])
        .as_array()
        .unwrap()
        .clone(),
    );
    let (status, _, v) = post_full(&app, COUNT, body).await;
    assert_eq!(status, StatusCode::OK, "連続する別 id が拒否された: {v}");
}

// ---------------------------------------------------------------------------
// F. error.message が資格情報を反射しないこと
// ---------------------------------------------------------------------------

#[tokio::test]
async fn reflected_tool_use_id_is_redacted() {
    // 重複 id のメッセージは id を error.message へ反射する。資格情報の形なら伏せる。
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("x")),
        assistant(json!([
            tool_use_block(SECRET, "get_weather", json!({})),
            tool_use_block(SECRET, "get_weather", json!({})),
        ])),
    ]);
    // assert_clean_error が SECRET の非漏洩を検証する
    let msg = assert_both_400(&app, body, &["duplicate id"]).await;
    assert!(msg.contains("<redacted>"), "id が伏されていない: {msg}");
}

#[tokio::test]
async fn reflected_tool_result_id_is_redacted() {
    let app = test_app();
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = json!([
        user(json!("x")),
        assistant(json!([tool_use_block("toolu_1", "get_weather", json!({}))])),
        user(json!([tool_result_block(SECRET, json!("y"))])),
    ]);
    let msg = assert_both_400(
        &app,
        body,
        &["does not match any tool_use block in a previous assistant message"],
    )
    .await;
    assert!(
        msg.contains("<redacted>"),
        "tool_use_id が伏されていない: {msg}"
    );
}

#[tokio::test]
async fn reflected_block_type_is_redacted() {
    // 未知 type は error.message へ type を反射する。資格情報の形なら伏せる。
    let app = test_app();
    let mut body = base_body();
    body["messages"] = json!([user(json!([{"type": SECRET}])),]);
    let msg = assert_both_400(&app, body, &["unsupported content block type"]).await;
    assert!(msg.contains("<redacted>"), "type が伏されていない: {msg}");
}
