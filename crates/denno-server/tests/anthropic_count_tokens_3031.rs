//! Task 3031: `/v1/messages/count_tokens` の auth / rate-limit / body-limit /
//! malformed JSON / 空 messages / tool 定義の監査。
//!
//! 既存の `anthropic_count_tokens_audit_2231.rs` / `anthropic_count_tokens_edges_2734.rs`
//! が数え方・エラー封筒・認証・drain を見ているので、ここでは主に
//! **レート制限** と **ボディ上限** が count_tokens にも一貫して効くこと、
//! および 6 つの入力面 (auth / rate-limit / body-limit / malformed JSON /
//! 空 messages / tool 定義) を 1 か所で固定することを狙う。
//!
//! 決定性: レート制限は `rpm` を小さく / `burst` を固定し、1 回のリクエスト間に
//! 補充されるトークン (rpm/60 秒あたり) が 1 未満になる範囲でだけ使う。
//! sleep もスレッド競合も使わない。GPU 不要・実モデル不要。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{DummyModel, TOKENIZER_JSON};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter, RATE_LIMIT_ERROR_CODE, RATE_LIMIT_ERROR_TYPE};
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

fn state_with_key(api_key: Option<&str>) -> Arc<AppState> {
    let engine = Engine::from_parts(Box::new(DummyModel), test_tokenizer(), "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router(state_with_key(None))
}

fn app_with_key(key: &str) -> Router {
    denno_server::router(state_with_key(Some(key)))
}

/// レート制限付きルーター (ボディ上限は既定)。
fn app_with_rate_limit(rpm: u32, burst: u32) -> Router {
    let limiter = RateLimiter::from_config(RateLimitConfig::new(rpm, Some(burst)));
    denno_server::router_with_rate_limit(state_with_key(None), CorsConfig::default(), limiter)
}

/// ボディ上限付きルーター (レート制限は無効)。
fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state_with_key(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).into_owned())
}

fn post_raw(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn post_with_header(uri: &str, body: &str, name: &str, value: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header(name, value)
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn tool_defs() -> Value {
    json!([{
        "name": "t3",
        "description": "t4",
        "input_schema": {"type": "object", "properties": {}}
    }])
}

/// count_tokens の `{"input_tokens": N}` を読む (200 前提)。
async fn count_ok(app: &Router, body: &Value) -> u64 {
    let (status, _h, text) = send(app, post_raw(COUNT_URI, &body.to_string())).await;
    assert_eq!(status, StatusCode::OK, "count_tokens body = {text}");
    let v: Value = serde_json::from_str(&text).expect("count_tokens が JSON でない");
    // 応答はちょうどキー 1 個。
    assert_eq!(v.as_object().map(|o| o.len()), Some(1), "余計なキー: {text}");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {v}"))
}

/// Anthropic のエラー封筒か確かめ、`error.type` を返す。
fn assert_anthropic_error(text: &str, want_type: &str) {
    let v: Value = serde_json::from_str(text)
        .unwrap_or_else(|_| panic!("エラーが JSON でない: {text}"));
    assert_eq!(v["type"], "error", "Anthropic 封筒でない: {text}");
    assert_eq!(v["error"]["type"], want_type, "error.type 不一致: {text}");
    assert!(
        v["error"]["message"].is_string(),
        "error.message が無い: {text}"
    );
}

// ---------------------------------------------------------------------------
// 1. 認証: 本文パースより先に効く
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_is_enforced_before_body_parsing() {
    let key = "k3031-secret";
    let app = app_with_key(key);
    let body = base_body().to_string();

    // ヘッダ無し → 401、設定キーを反射しない。
    let (s, _h, text) = send(&app, post_raw(COUNT_URI, &body)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "body = {text}");
    assert_anthropic_error(&text, "authentication_error");
    assert!(!text.contains(key), "401 本文に設定キーが漏れた: {text}");

    // 誤ったキー → 401。
    let (s, _h, text) = send(&app, post_with_header(COUNT_URI, &body, "x-api-key", "wrong-3031")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "body = {text}");
    assert!(!text.contains("wrong-3031"), "送信キーが漏れた: {text}");

    // 未認証なら壊れた本文でも 401 (認証がパースより先)。
    let (s, _h, _t) = send(&app, post_raw(COUNT_URI, "{\"messages\": ")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "認証よりパースが先に走った");

    // 正しいキー: x-api-key / Bearer のどちらでも 200。
    let (s, _h, text) = send(&app, post_with_header(COUNT_URI, &body, "x-api-key", key)).await;
    assert_eq!(s, StatusCode::OK, "body = {text}");
    let bearer = format!("Bearer {key}");
    let (s, _h, text) = send(&app, post_with_header(COUNT_URI, &body, "authorization", &bearer)).await;
    assert_eq!(s, StatusCode::OK, "body = {text}");

    // 正しいキー + 壊れた本文 → 400。
    let (s, _h, _t) = send(&app, post_with_header(COUNT_URI, "not json", "x-api-key", key)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------
// 2. レート制限: count_tokens もバケットを消費し、429 は Anthropic 封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rate_limit_applies_to_count_tokens() {
    // burst = 1 / rpm = 1: 1 回で枯れ、補充は 1/60 トークン毎秒なので
    // 連続呼び出しの間には回復しない。
    let app = app_with_rate_limit(1, 1);
    let body = base_body().to_string();

    let (s, _h, text) = send(&app, post_raw(COUNT_URI, &body)).await;
    assert_eq!(s, StatusCode::OK, "1 回目が通らない: {text}");

    let (s, headers, text) = send(&app, post_raw(COUNT_URI, &body)).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "2 回目が 429 でない: {text}");
    assert_anthropic_error(&text, RATE_LIMIT_ERROR_TYPE);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], RATE_LIMIT_ERROR_CODE, "code 不一致: {text}");
    assert_eq!(v["error"]["param"], Value::Null, "param は null のはず: {text}");
    let retry = headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .expect("429 に Retry-After が無い");
    assert!(
        retry.parse::<u64>().map(|n| n >= 1).unwrap_or(false),
        "Retry-After が正整数でない: {retry}"
    );
}

#[tokio::test]
async fn rate_limit_bucket_is_shared_with_messages() {
    // count_tokens と /v1/messages は同じバケットを消費する。
    let app = app_with_rate_limit(1, 1);
    let body = base_body().to_string();

    let (s, _h, text) = send(&app, post_raw(COUNT_URI, &body)).await;
    assert_eq!(s, StatusCode::OK, "count_tokens が通らない: {text}");

    // 直後の /v1/messages は同じバケットで枯れているので 429。
    let (s, _h, text) = send(&app, post_raw(MESSAGES_URI, &body)).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "共有バケットでない: {text}");
    assert_anthropic_error(&text, RATE_LIMIT_ERROR_TYPE);
}

#[tokio::test]
async fn rate_limit_ignores_non_post_on_count_tokens() {
    // GET (405) はバケットを消費しない → その後の POST は 200。
    let app = app_with_rate_limit(1, 1);
    let body = base_body().to_string();

    let get = Request::builder()
        .method("GET")
        .uri(COUNT_URI)
        .body(Body::empty())
        .unwrap();
    let (s, _h, _t) = send(&app, get).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "GET は 405 のはず");

    let (s, _h, text) = send(&app, post_raw(COUNT_URI, &body)).await;
    assert_eq!(s, StatusCode::OK, "GET がバケットを消費した: {text}");
}

// ---------------------------------------------------------------------------
// 3. ボディ上限: 413 は Anthropic 封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn body_limit_rejects_oversized_count_tokens_body() {
    // 小さな上限で、上限内 / 超過の両方を見る。
    let limit = 128usize;
    let app = app_with_body_limit(limit);

    // 上限内: 通る。
    let small = base_body();
    let (s, _h, text) = send(&app, post_raw(COUNT_URI, &small.to_string())).await;
    assert_eq!(s, StatusCode::OK, "上限内が拒否された: {text}");

    // 上限超過 (Content-Length 明示): 413 + JSON 封筒。
    let big = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "x ".repeat(limit)}],
        "max_tokens": 8,
    })
    .to_string();
    assert!(big.len() > limit);
    let req = Request::builder()
        .method("POST")
        .uri(COUNT_URI)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, big.len().to_string())
        .body(Body::from(big))
        .unwrap();
    let (s, headers, text) = send(&app, req).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "超過が 413 でない: {text}");
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    assert!(ct.starts_with("application/json"), "413 が JSON でない: {ct}");
    assert_anthropic_error(&text, "invalid_request_error");
    assert!(
        text.contains(&limit.to_string()),
        "413 本文に上限値が無い: {text}"
    );
}

// ---------------------------------------------------------------------------
// 4. malformed JSON / 空 messages は Anthropic 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_and_empty_inputs_are_anthropic_400() {
    let app = app();

    let mut empty_messages = base_body();
    empty_messages["messages"] = json!([]);

    let mut missing_messages = base_body();
    missing_messages.as_object_mut().unwrap().remove("messages");

    let mut wrong_type = base_body();
    wrong_type["messages"] = json!("not an array");

    let raws: Vec<(&str, String)> = vec![
        ("空ボディ", String::new()),
        ("壊れた JSON", "{\"messages\": ".to_string()),
        ("JSON でない", "not json".to_string()),
        ("messages 空配列", empty_messages.to_string()),
        ("messages 欠落", missing_messages.to_string()),
        ("messages 型不正", wrong_type.to_string()),
    ];

    for (label, raw) in raws {
        let (s, _h, text) = send(&app, post_raw(COUNT_URI, &raw)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{label}: status={s} body={text}");
        assert_anthropic_error(&text, "invalid_request_error");
        // /v1/messages と同じ status / 封筒 (同じ正規化経路)。
        let (s_msg, _h, b_msg) = send(&app, post_raw(MESSAGES_URI, &raw)).await;
        assert_eq!(s_msg, s, "{label}: /v1/messages と status が違う");
        assert_eq!(
            serde_json::from_str::<Value>(&b_msg).unwrap(),
            serde_json::from_str::<Value>(&text).unwrap(),
            "{label}: /v1/messages と本文が違う"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. tool 定義: input_tokens に反映され、生成の usage と一致する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_definitions_are_counted_and_match_generation() {
    let app = app();

    let without_tools = base_body();
    let n_without = count_ok(&app, &without_tools).await;

    let mut with_tools = base_body();
    with_tools["tools"] = tool_defs();
    let n_with = count_ok(&app, &with_tools).await;
    assert!(
        n_with > n_without,
        "tool 定義が数えられていない (without={n_without}, with={n_with})"
    );

    // 同じ本文の /v1/messages の usage.input_tokens と一致する。
    let (s, _h, text) = send(&app, post_raw(MESSAGES_URI, &with_tools.to_string())).await;
    assert_eq!(s, StatusCode::OK, "messages body = {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let usage_n = v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.input_tokens が数値でない: {v}"));
    assert_eq!(
        usage_n, n_with,
        "count_tokens({n_with}) と usage.input_tokens({usage_n}) が不一致"
    );
}
