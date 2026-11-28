//! Task 2734: `/v1/messages/count_tokens` の境界 / マルチモーダル / エラー
//! パリティ監査。
//!
//! 固定する契約:
//! - system の表現 (文字列 / text block 配列) と multi-turn / tools 宣言が
//!   `input_tokens` に決定的に反映されること
//! - 空文字 / 空白のみの message・system が panic せず、決定的な
//!   `{"input_tokens": N}` を返すこと
//! - 壊れた JSON / 必須フィールド欠落 / 未知モデル / マルチモーダル
//!   (image 等) ブロックが **構造化された 4xx Anthropic 封筒** になり、
//!   500 も panic も起きないこと
//! - 上限超過ボディが JSON の 413 封筒になること
//! - `input_tokens` が「長いメッセージ -> 非減少」であること
//! - 応答 JSON が **ちょうど** `{"input_tokens": N}` (キー 1 個・整数) であること
//!
//! fixture は `tests/count_tokens_edge_1506.rs` と同じ (dummy モデル + tools を
//! 描画する最小テンプレート + WordLevel 決定的トークナイザ)。GPU 不要・sleep 無し。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{DummyModel, TOKENIZER_JSON};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// tools の name / description と messages を素直に並べる最小テンプレート。
/// Whitespace 前処理の WordLevel 語彙なので、区切りは空白で入れる。
const TEMPLATE: &str = "{% for m in messages %}{{ m.role }} {{ m.content }} \
{% endfor %}{% if tools %}{% for t in tools %}{{ t.function.name }} \
{{ t.function.description }} {% endfor %}{% endif %}assistant";

const COUNT_URI: &str = "/v1/messages/count_tokens";
const MESSAGES_URI: &str = "/v1/messages";

fn test_tokenizer() -> DennoTokenizer {
    DennoTokenizer::from_json_str(TOKENIZER_JSON, Some(TEMPLATE.to_string())).unwrap()
}

fn state() -> Arc<AppState> {
    let engine = Engine::from_parts(Box::new(DummyModel), test_tokenizer(), "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router(state())
}

/// ボディ上限を明示したルーター (レート制限は無効)。
fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

async fn post_raw(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, String) {
    post_raw(app, uri, &body.to_string()).await
}

/// count_tokens の成功応答を読み、`input_tokens` を返す。
/// 応答形が **ちょうど** `{"input_tokens": N}` であることも同時に検証する。
async fn count_ok(app: &Router, body: &Value) -> u64 {
    let (status, text) = post_json(app, COUNT_URI, body).await;
    assert_eq!(status, StatusCode::OK, "count_tokens body = {text}");
    let v: Value = serde_json::from_str(&text).expect("count_tokens が JSON でない");
    let obj = v.as_object().unwrap_or_else(|| panic!("応答が object でない: {v}"));
    assert_eq!(
        obj.len(),
        1,
        "応答に余計なキーがある (期待は input_tokens のみ): {v}"
    );
    assert!(
        obj.contains_key("input_tokens"),
        "input_tokens キーが無い: {v}"
    );
    let n = v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が非負整数でない: {v}"));
    n
}

/// /v1/messages の `usage.input_tokens` を読む。
async fn usage_input_tokens(app: &Router, body: &Value) -> u64 {
    let (status, text) = post_json(app, MESSAGES_URI, body).await;
    assert_eq!(status, StatusCode::OK, "messages body = {text}");
    let v: Value = serde_json::from_str(&text).expect("/v1/messages が JSON でない");
    v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.input_tokens が数値でない: {v}"))
}

/// 4xx が Anthropic の構造化エラー封筒であることを検証する。
/// ここを通れば 500 / 空ボディ / 平文は無い (= panic していない)。
fn assert_error_envelope(status: StatusCode, text: &str, label: &str) {
    assert!(
        status.is_client_error(),
        "{label}: 4xx でない (status={status}) body={text}"
    );
    let v: Value = serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("{label}: エラー本文が JSON でない ({e}): {text}"));
    assert_eq!(v["type"], "error", "{label}: Anthropic 封筒でない: {text}");
    let kind = v["error"]["type"]
        .as_str()
        .unwrap_or_else(|| panic!("{label}: error.type が文字列でない: {text}"));
    assert!(!kind.is_empty(), "{label}: error.type が空: {text}");
    assert!(
        v["error"]["message"].is_string(),
        "{label}: error.message が文字列でない: {text}"
    );
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "system": "t1 t2",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn tool_defs() -> Value {
    json!([
        {
            "name": "t3",
            "description": "t4",
            "input_schema": {"type": "object", "properties": {}}
        },
        {
            "name": "t4",
            "description": "t5",
            "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}
        }
    ])
}

// ---------------------------------------------------------------------------
// 1. system 表現 / multi-turn / tools
// ---------------------------------------------------------------------------

#[tokio::test]
async fn system_string_and_block_array_agree() {
    let app = app();
    let plain = base_body();
    let mut blocks = base_body();
    blocks["system"] = json!([
        {"type": "text", "text": "t1 "},
        {"type": "text", "text": "t2", "cache_control": {"type": "ephemeral"}}
    ]);

    let c_plain = count_ok(&app, &plain).await;
    let c_blocks = count_ok(&app, &blocks).await;
    assert_eq!(
        c_plain, c_blocks,
        "system の表現で count_tokens が変わった (string={c_plain}, blocks={c_blocks})"
    );
    // 生成経路の usage とも一致する (count_tokens の存在意義)。
    assert_eq!(usage_input_tokens(&app, &plain).await, c_plain);
    assert_eq!(usage_input_tokens(&app, &blocks).await, c_blocks);
}

#[tokio::test]
async fn multi_turn_history_is_counted() {
    let app = app();
    let one = base_body();
    let mut three = base_body();
    three["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2"}
    ]);

    let c_one = count_ok(&app, &one).await;
    let c_three = count_ok(&app, &three).await;
    assert!(
        c_three > c_one,
        "multi-turn の履歴が count に反映されていない (1 turn={c_one}, 3 turn={c_three})"
    );
    assert_eq!(usage_input_tokens(&app, &three).await, c_three);
}

#[tokio::test]
async fn tool_definitions_are_counted() {
    let app = app();
    let mut with_tools = base_body();
    with_tools["tools"] = tool_defs();

    let without = count_ok(&app, &base_body()).await;
    let with = count_ok(&app, &with_tools).await;
    assert!(
        with > without,
        "tools 宣言が count に反映されていない (tools 無し={without}, 有り={with})"
    );
    assert_eq!(usage_input_tokens(&app, &with_tools).await, with);

    // tool_choice=none は tools を非公開にする。
    let mut choice_none = with_tools.clone();
    choice_none["tool_choice"] = json!("none");
    assert_eq!(
        count_ok(&app, &choice_none).await,
        without,
        "tool_choice=none が tools を非公開にしていない"
    );
}

// ---------------------------------------------------------------------------
// 2. 空文字 / 空白のみの message・system
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_and_whitespace_string_messages_are_accepted() {
    let app = app();
    let base = count_ok(&app, &base_body()).await;

    for content in ["", "   ", "\n\t "] {
        let mut body = base_body();
        body["messages"] = json!([{"role": "user", "content": content}]);
        let n = count_ok(&app, &body).await;
        assert!(
            n <= base,
            "空/空白 message が基底より多く数えられた (content={content:?}, {n} > {base})"
        );
        // 同一入力 -> 同一値 (決定的)。
        assert_eq!(count_ok(&app, &body).await, n, "count_tokens が非決定的");
    }
}

#[tokio::test]
async fn whitespace_only_text_block_message_is_accepted() {
    let app = app();
    let mut body = base_body();
    body["messages"] = json!([
        {"role": "user", "content": [{"type": "text", "text": "   "}]}
    ]);
    // 文字列 "   " と同じく受理され、決定的。
    let n = count_ok(&app, &body).await;
    assert_eq!(count_ok(&app, &body).await, n);

    // 空文字列も受理する (空白のみと同じ扱い)。
    let mut empty_block = base_body();
    empty_block["messages"] = json!([
        {"role": "user", "content": [{"type": "text", "text": ""}]}
    ]);
    let n = count_ok(&app, &empty_block).await;
    assert_eq!(count_ok(&app, &empty_block).await, n);
}

#[tokio::test]
async fn non_string_or_missing_message_text_is_rejected() {
    // task 2734: 旧実装は message の text block の `text` 欠落 / null /
    // 非文字列を空文字へ潰して 200 を返していた (内容が静かに消える)。
    // system block と同じく 400 にする。
    let app = app();
    for bad in [
        json!({"type": "text", "text": 42}),
        json!({"type": "text", "text": true}),
        json!({"type": "text", "text": null}),
        json!({"type": "text"}),
        json!({"type": "text", "text": ["t0"]}),
    ] {
        let mut body = base_body();
        body["messages"] = json!([{"role": "user", "content": [bad.clone()]}]);
        let (status, text) = post_json(&app, COUNT_URI, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "block={bad} body={text}");
        assert_error_envelope(status, &text, &format!("text block {bad}"));
    }
}

#[tokio::test]
async fn empty_string_system_and_whitespace_system_are_accepted() {
    let app = app();
    for system in [json!(""), json!("   ")] {
        let mut body = base_body();
        body["system"] = system.clone();
        let n = count_ok(&app, &body).await;
        assert_eq!(count_ok(&app, &body).await, n, "system={system} が非決定的");
    }
}

#[tokio::test]
async fn empty_content_array_is_rejected_with_envelope() {
    let app = app();
    let mut body = base_body();
    body["messages"] = json!([{"role": "user", "content": []}]);
    let (status, text) = post_json(&app, COUNT_URI, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {text}");
    assert_error_envelope(status, &text, "content 空配列");
}

#[tokio::test]
async fn whitespace_only_system_block_is_rejected_with_envelope() {
    let app = app();
    let mut body = base_body();
    body["system"] = json!([{"type": "text", "text": "   "}]);
    let (status, text) = post_json(&app, COUNT_URI, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {text}");
    assert_error_envelope(status, &text, "system 空白 block");
}

// ---------------------------------------------------------------------------
// 3. 不正ペイロード / マルチモーダル: 構造化 4xx・panic 無し
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_json_is_structured_400() {
    let app = app();
    let raws = [
        "{\"model\": \"denno-test\", \"messages\": [",
        "",
        "not json at all",
        "{\"model\":\"denno-test\",\"messages\":[{\"role\":\"user\",\"content\":\"t0\"}],}",
    ];
    for raw in raws {
        let (status, text) = post_raw(&app, COUNT_URI, raw).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "raw={raw:?} body={text}");
        assert_error_envelope(status, &text, &format!("壊れた JSON {raw:?}"));
    }
}

#[tokio::test]
async fn missing_or_wrong_typed_fields_are_structured_400() {
    let app = app();

    let mut missing_model = base_body();
    missing_model.as_object_mut().unwrap().remove("model");

    let mut missing_messages = base_body();
    missing_messages.as_object_mut().unwrap().remove("messages");

    let mut model_wrong_type = base_body();
    model_wrong_type["model"] = json!(123);

    let mut messages_not_array = base_body();
    messages_not_array["messages"] = json!("t0");

    let mut empty_messages = base_body();
    empty_messages["messages"] = json!([]);

    let mut bad_role = base_body();
    bad_role["messages"] = json!([{"role": "system", "content": "t0"}]);

    let mut content_object = base_body();
    content_object["messages"] = json!([{"role": "user", "content": {"text": "t0"}}]);

    let cases: Vec<(&str, Value)> = vec![
        ("model 欠落", missing_model),
        ("messages 欠落", missing_messages),
        ("model 非文字列", model_wrong_type),
        ("messages 非配列", messages_not_array),
        ("messages 空", empty_messages),
        ("role 不正", bad_role),
        ("content が object", content_object),
    ];
    for (label, body) in cases {
        let (status, text) = post_json(&app, COUNT_URI, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: body={text}");
        assert_error_envelope(status, &text, label);
    }
}

#[tokio::test]
async fn unknown_model_is_structured_404() {
    let app = app();
    let mut body = base_body();
    body["model"] = json!("no-such-model");
    let (status, text) = post_json(&app, COUNT_URI, &body).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "body = {text}");
    assert_error_envelope(status, &text, "未知モデル");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "not_found_error", "body = {text}");
}

#[tokio::test]
async fn multimodal_blocks_are_rejected_with_envelope() {
    let app = app();

    // 画像ブロックはテキスト専用モデルでは解釈できない -> 400 (黙って落とさない)。
    let mut image_in_message = base_body();
    image_in_message["messages"] = json!([{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        ]
    }]);

    let mut image_in_system = base_body();
    image_in_system["system"] = json!([
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    ]);

    let mut document_in_message = base_body();
    document_in_message["messages"] = json!([{
        "role": "user",
        "content": [{"type": "document", "source": {"type": "text", "data": "t0"}}]
    }]);

    let mut empty_block_in_message = base_body();
    empty_block_in_message["messages"] = json!([{"role": "user", "content": [{}]}]);

    let cases: Vec<(&str, Value)> = vec![
        ("message の image", image_in_message),
        ("system の image", image_in_system),
        ("message の document", document_in_message),
        ("type 欠落 block", empty_block_in_message),
    ];
    for (label, body) in cases {
        let (status, text) = post_json(&app, COUNT_URI, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: body={text}");
        assert_error_envelope(status, &text, label);
    }
}

// ---------------------------------------------------------------------------
// 4. 上限超過ボディ -> JSON 413
// ---------------------------------------------------------------------------

fn padded_body(padding_bytes: usize) -> Vec<u8> {
    let mut v = base_body();
    if padding_bytes > 0 {
        v["metadata"] = json!({"pad": "a".repeat(padding_bytes)});
    }
    serde_json::to_vec(&v).unwrap()
}

#[tokio::test]
async fn oversized_payload_returns_json_413() {
    let limit = 1024usize;
    let app = app_with_body_limit(limit);
    let body = padded_body(8 * 1024);

    let req = Request::builder()
        .method("POST")
        .uri(COUNT_URI)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();

    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "body = {text}");
    assert!(
        ct.to_ascii_lowercase().starts_with("application/json"),
        "content-type = {ct:?} (JSON 封筒でない): {text}"
    );
    let v: Value = serde_json::from_str(&text).expect("413 のボディが JSON でない");
    assert_eq!(v["type"], "error", "封筒の形が違う: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains(&limit.to_string()),
        "メッセージに上限 ({limit}) が無い: {msg}"
    );
}

#[tokio::test]
async fn under_limit_payload_is_counted() {
    let limit = 1024 * 1024;
    let app = app_with_body_limit(limit);
    let body = padded_body(64 * 1024);
    let text = String::from_utf8(body).unwrap();
    let (status, resp) = post_raw(&app, COUNT_URI, &text).await;
    assert_eq!(status, StatusCode::OK, "body = {resp}");
    let v: Value = serde_json::from_str(&resp).unwrap();
    assert!(v["input_tokens"].as_u64().is_some(), "body = {resp}");
}

// ---------------------------------------------------------------------------
// 5. 単調性と応答形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn input_tokens_is_non_decreasing_with_longer_messages() {
    let app = app();
    let mut previous = 0u64;
    for words in [1usize, 2, 4, 8, 16, 64, 256] {
        let mut body = base_body();
        body["messages"] = json!([{
            "role": "user",
            "content": vec!["t0"; words].join(" ")
        }]);
        let n = count_ok(&app, &body).await;
        assert!(
            n >= previous,
            "長いメッセージで count が減った (words={words}, {n} < {previous})"
        );
        previous = n;
    }
    // 最長は最短より明確に多い (単調が「定数」でないことの確認)。
    assert!(previous > 1, "最長メッセージの count が増えていない: {previous}");
}

#[tokio::test]
async fn response_shape_is_exactly_input_tokens() {
    let app = app();
    let (status, text) = post_json(&app, COUNT_URI, &base_body()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let obj = v.as_object().expect("応答が object でない");
    assert_eq!(obj.len(), 1, "余計なキーがある: {text}");
    assert!(v["input_tokens"].is_u64(), "input_tokens が整数でない: {text}");
}
