//! task 2621: OpenAI 互換 `/v1/chat/completions` と `/v1/completions` の
//! 応答ヘッダ / content-type 契約の監査。
//!
//! 対象はヘッダの境界だけで、生成内容そのものは検証しない
//! (dummy モデル + dummy トークナイザ。GPU 不要・決定論的)。
//!
//! 固定する現行契約:
//! - `x-content-type-options: nosniff` が全応答 (200/400/401/405/413/429/503)
//!   に付く。
//! - 推論パス (`/v1/chat/completions` / `/v1/completions`) は成功・エラーを
//!   問わず `cache-control: no-store`。
//! - `content-type`: 2xx JSON は `application/json; charset=utf-8`、
//!   エラー封筒は charset 無しの `application/json`。
//! - SSE (`stream: true`) は `text/event-stream` + `cache-control: no-store` +
//!   `x-accel-buffering: no`。charset は付けない (仕様上 UTF-8)。
//! - `x-request-id` は全応答で 1 本だけ。クライアント値は無害化してエコーし、
//!   空 / 空白のみなら `req-` 接頭辞の生成 ID に置き換える。
//! - 許可オリジン (既定はループバック) からのリクエストには
//!   `access-control-allow-origin` / `access-control-expose-headers` /
//!   `vary: origin` が成功・エラー双方に付く。許可外オリジンには付かない。
//!   プリフライトは 204 + allow-methods / allow-headers / max-age。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

/// 既定 CORS (ループバック許可)・レート制限無効・既定ボディ上限のルーター。
fn app(api_key: Option<&str>) -> Router {
    denno_server::router(state(api_key))
}

/// 明示設定のルーター。
fn app_with(
    state: Arc<AppState>,
    cors: CorsConfig,
    limiter: RateLimiter,
    max_body_bytes: usize,
) -> Router {
    denno_server::router_with_body_limit(state, cors, limiter, max_body_bytes)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn post(uri: &str, body: &str, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn post_json(uri: &str, body: &Value, headers: &[(&str, &str)]) -> Request<Body> {
    post(uri, &body.to_string(), headers)
}

fn get(uri: &str, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder().method("GET").uri(uri);
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    builder.body(Body::empty()).unwrap()
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

fn ct(headers: &HeaderMap) -> String {
    hdr(headers, "content-type").unwrap_or_default()
}

fn json_body(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("本文が JSON ではない: {e}: {text}"))
}

// ---------------------------------------------------------------------------
// 契約アサータ

/// 全応答に共通のヘッダ (nosniff + x-request-id が 1 本)。
fn assert_common_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: x-content-type-options"
    );
    let ids: Vec<_> = headers.get_all("x-request-id").iter().collect();
    assert_eq!(ids.len(), 1, "{label}: x-request-id は 1 本だけ");
    let rid = ids[0].to_str().unwrap_or_default();
    assert!(!rid.is_empty(), "{label}: x-request-id が空");
}

/// 推論パスの全応答に付く no-store。
fn assert_no_store(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: cache-control"
    );
}

/// 2xx JSON の content-type。
fn assert_json_success(headers: &HeaderMap, label: &str) {
    assert_eq!(
        ct(headers),
        "application/json; charset=utf-8",
        "{label}: content-type"
    );
    assert_common_headers(headers, label);
    assert_no_store(headers, label);
}

/// エラー封筒の content-type (charset 無し) + 共通ヘッダ。
fn assert_json_error(headers: &HeaderMap, label: &str) {
    assert_eq!(ct(headers), "application/json", "{label}: content-type");
    assert_common_headers(headers, label);
    assert_no_store(headers, label);
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn completions_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "prompt": "hello",
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": stream,
    })
}

const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";

// ---------------------------------------------------------------------------
// 200

#[tokio::test]
async fn success_json_headers_on_both_routes() {
    let app = app(None);
    for (uri, body) in [
        (CHAT, chat_body(false)),
        (COMPLETIONS, completions_body(false)),
    ] {
        let (s, h, text) = send(
            &app,
            post_json(uri, &body, &[("x-request-id", "hdr-2621-ok")]),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{uri}: {text}");
        assert_json_success(&h, &format!("{uri} 200"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-ok"),
            "{uri}: x-request-id のエコー"
        );
        let v = json_body(&text);
        assert!(v["choices"].is_array(), "{uri}: 本文 {text}");
    }
}

#[tokio::test]
async fn success_sse_headers_on_both_routes() {
    let app = app(None);
    for (uri, body) in [
        (CHAT, chat_body(true)),
        (COMPLETIONS, completions_body(true)),
    ] {
        let (s, h, text) = send(&app, post_json(uri, &body, &[])).await;
        assert_eq!(s, StatusCode::OK, "{uri}: {text}");
        assert_eq!(ct(&h), "text/event-stream", "{uri}: SSE content-type");
        assert_common_headers(&h, &format!("{uri} SSE"));
        assert_no_store(&h, &format!("{uri} SSE"));
        assert_eq!(
            hdr(&h, "x-accel-buffering").as_deref(),
            Some("no"),
            "{uri}: SSE x-accel-buffering"
        );
        assert!(
            text.contains("data: [DONE]"),
            "{uri}: SSE の終端が無い: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 400 / 401 / 405

#[tokio::test]
async fn bad_request_headers_on_both_routes() {
    let app = app(None);

    // 壊れた JSON
    for uri in [CHAT, COMPLETIONS] {
        let (s, h, text) = send(
            &app,
            post(uri, "{not json", &[("x-request-id", "hdr-2621-400")]),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{uri}: {text}");
        assert_json_error(&h, &format!("{uri} 400 (壊れた JSON)"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-400"),
            "{uri}: 400 の x-request-id"
        );
        let v = json_body(&text);
        assert_eq!(v["error"]["type"], "invalid_request_error", "{uri}: {text}");
    }

    // 空 messages / prompt 欠落 (スキーマ 400)
    let (s, h, text) = send(
        &app,
        post_json(CHAT, &json!({"model": "denno-test", "messages": []}), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{CHAT}: {text}");
    assert_json_error(&h, "chat 400 (messages 空)");

    let (s, h, text) = send(
        &app,
        post_json(COMPLETIONS, &json!({"model": "denno-test"}), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{COMPLETIONS}: {text}");
    assert_json_error(&h, "completions 400 (prompt 欠落)");
}

#[tokio::test]
async fn unauthorized_headers_on_both_routes() {
    const KEY: &str = "sk-test-2621";
    let app = app(Some(KEY));
    for (uri, body) in [
        (CHAT, chat_body(false)),
        (COMPLETIONS, completions_body(false)),
    ] {
        // 未指定 -> 401
        let (s, h, text) = send(
            &app,
            post_json(uri, &body, &[("x-request-id", "hdr-2621-401")]),
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}: {text}");
        assert_json_error(&h, &format!("{uri} 401"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-401"),
            "{uri}: 401 の x-request-id"
        );
        let v = json_body(&text);
        assert_eq!(v["error"]["type"], "authentication_error", "{uri}: {text}");
        assert!(!text.contains(KEY), "{uri}: 応答本文にキーが漏れている");

        // 不正キー -> 401
        let (s, _, _) = send(&app, post_json(uri, &body, &[("x-api-key", "sk-wrong")])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}: 不正キー");

        // 正しいキー -> 200 (ヘッダ契約も成功側)
        let (s, h, text) = send(&app, post_json(uri, &body, &[("x-api-key", KEY)])).await;
        assert_eq!(s, StatusCode::OK, "{uri}: {text}");
        assert_json_success(&h, &format!("{uri} 200 (x-api-key)"));
        assert!(!text.contains(KEY), "{uri}: 応答本文にキーが漏れている");
    }
}

#[tokio::test]
async fn method_not_allowed_headers_on_both_routes() {
    let app = app(None);
    for uri in [CHAT, COMPLETIONS] {
        let (s, h, text) = send(&app, get(uri, &[("x-request-id", "hdr-2621-405")])).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{uri}: {text}");
        assert_json_error(&h, &format!("{uri} 405"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-405"),
            "{uri}: 405 の x-request-id"
        );
        let v = json_body(&text);
        assert_eq!(v["error"]["code"], "method_not_allowed", "{uri}: {text}");
    }
}

// ---------------------------------------------------------------------------
// 413 / 429 / 503

#[tokio::test]
async fn payload_too_large_headers_on_both_routes() {
    let limit = 8 * 1024;
    let app = app_with(
        state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        limit,
    );
    let big = format!("{{\"pad\":\"{}\"}}", "a".repeat(limit * 2));
    for uri in [CHAT, COMPLETIONS] {
        let n = big.len();
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header("content-length", n)
            .header("x-request-id", "hdr-2621-413")
            .body(Body::from(big.clone()))
            .unwrap();
        let (s, h, text) = send(&app, req).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "{uri}: {text}");
        assert_json_error(&h, &format!("{uri} 413"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-413"),
            "{uri}: 413 の x-request-id"
        );
        // 本文は JSON (現行は Anthropic 形の封筒だが、ここでは JSON であることだけ固定)
        let v = json_body(&text);
        assert!(v["error"].is_object(), "{uri}: {text}");
    }
}

#[tokio::test]
async fn rate_limited_headers_on_both_routes() {
    // バケットはアプリ全体で共有されるので、URI ごとに新しいアプリを組む
    // (1 本目で消費 -> 2 本目で 429 の順序を固定する)。
    for (uri, body) in [
        (CHAT, chat_body(false)),
        (COMPLETIONS, completions_body(false)),
    ] {
        let limiter = RateLimiter::from_config(RateLimitConfig::new(1, Some(1)));
        let app = app_with(
            state(None),
            CorsConfig::default(),
            limiter,
            16 * 1024 * 1024,
        );

        // 1 本目はバケットを消費して成功する。
        let (s, _, text) = send(&app, post_json(uri, &body, &[])).await;
        assert_eq!(s, StatusCode::OK, "{uri}: 1 本目 {text}");

        // 2 本目は 429。
        let (s, h, text) = send(
            &app,
            post_json(uri, &body, &[("x-request-id", "hdr-2621-429")]),
        )
        .await;
        assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{uri}: {text}");
        assert_json_error(&h, &format!("{uri} 429"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-429"),
            "{uri}: 429 の x-request-id"
        );
        let retry = hdr(&h, "retry-after").unwrap_or_default();
        assert!(
            retry.parse::<u64>().is_ok_and(|v| v >= 1),
            "{uri}: retry-after = {retry:?}"
        );
        let v = json_body(&text);
        assert_eq!(v["error"]["code"], "rate_limit_exceeded", "{uri}: {text}");
    }
}

#[tokio::test]
async fn draining_service_unavailable_headers_on_both_routes() {
    let st = state(None);
    let app = app_with(
        st.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
    );
    st.scheduler.lifecycle().begin_drain();

    for (uri, body) in [
        (CHAT, chat_body(false)),
        (COMPLETIONS, completions_body(false)),
    ] {
        let (s, h, text) = send(
            &app,
            post_json(uri, &body, &[("x-request-id", "hdr-2621-503")]),
        )
        .await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {text}");
        assert_json_error(&h, &format!("{uri} 503"));
        assert_eq!(
            hdr(&h, "x-request-id").as_deref(),
            Some("hdr-2621-503"),
            "{uri}: 503 の x-request-id"
        );
        let v = json_body(&text);
        assert_eq!(v["error"]["type"], "server_error", "{uri}: {text}");
    }
}

// ---------------------------------------------------------------------------
// CORS

const ORIGIN: &str = "http://localhost:3000";

#[tokio::test]
async fn cors_headers_on_success_and_error_statuses() {
    const KEY: &str = "sk-test-2621";
    // レート制限のバケットはアプリ全体で共有されるので、429 だけ別アプリにする
    // (他の状態は無効なリミッタで、状態の順序に依存させない)。
    let app = app_with(
        state(Some(KEY)),
        CorsConfig::default(),
        RateLimiter::disabled(),
        8 * 1024,
    );

    // 200
    let (s, h, text) = send(
        &app,
        post_json(
            CHAT,
            &chat_body(false),
            &[("origin", ORIGIN), ("x-api-key", KEY)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    assert_cors(&h, "200");

    // 400 (壊れた JSON)
    let (s, h, _) = send(
        &app,
        post(CHAT, "{not json", &[("origin", ORIGIN), ("x-api-key", KEY)]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_cors(&h, "400");

    // 401 (キー無し)
    let (s, h, _) = send(
        &app,
        post_json(CHAT, &chat_body(false), &[("origin", ORIGIN)]),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_cors(&h, "401");

    // 405 (GET)
    let (s, h, _) = send(&app, get(CHAT, &[("origin", ORIGIN), ("x-api-key", KEY)])).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_cors(&h, "405");

    // 413 (ボディ超過)
    let big = format!("{{\"pad\":\"{}\"}}", "a".repeat(32 * 1024));
    let n = big.len();
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .header("content-length", n)
        .header("origin", ORIGIN)
        .header("x-api-key", KEY)
        .body(Body::from(big))
        .unwrap();
    let (s, h, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_cors(&h, "413");

    // 429 (バケット枯渇; 専用アプリで 1 本目 200 -> 2 本目 429)
    let limited = app_with(
        state(Some(KEY)),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
        16 * 1024 * 1024,
    );
    let (s, _, text) = send(
        &limited,
        post_json(
            CHAT,
            &chat_body(false),
            &[("origin", ORIGIN), ("x-api-key", KEY)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let (s, h, _) = send(
        &limited,
        post_json(
            CHAT,
            &chat_body(false),
            &[("origin", ORIGIN), ("x-api-key", KEY)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert_cors(&h, "429");

    // 503 (drain)
    let st = state(Some(KEY));
    let draining = app_with(
        st.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
    );
    st.scheduler.lifecycle().begin_drain();
    let (s, h, _) = send(
        &draining,
        post_json(
            CHAT,
            &chat_body(false),
            &[("origin", ORIGIN), ("x-api-key", KEY)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    assert_cors(&h, "503");
}

fn assert_cors(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "access-control-allow-origin").as_deref(),
        Some(ORIGIN),
        "{label}: access-control-allow-origin"
    );
    let expose = hdr(headers, "access-control-expose-headers").unwrap_or_default();
    assert!(
        expose.to_ascii_lowercase().contains("x-request-id"),
        "{label}: expose-headers = {expose:?}"
    );
    assert_eq!(
        hdr(headers, "vary").as_deref(),
        Some("Origin"),
        "{label}: vary"
    );
}

#[tokio::test]
async fn cors_foreign_origin_gets_no_headers() {
    let app = app(None);
    for (uri, body) in [
        (CHAT, chat_body(false)),
        (COMPLETIONS, completions_body(false)),
    ] {
        let (s, h, text) = send(
            &app,
            post_json(uri, &body, &[("origin", "https://evil.example")]),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{uri}: {text}");
        assert!(h.get("access-control-allow-origin").is_none(), "{uri}");
        assert!(h.get("access-control-expose-headers").is_none(), "{uri}");
    }
}

#[tokio::test]
async fn cors_preflight_contract() {
    let app = app(None);
    let req = Request::builder()
        .method("OPTIONS")
        .uri(CHAT)
        .header("origin", ORIGIN)
        .header("access-control-request-method", "POST")
        .header("access-control-request-headers", "content-type")
        .body(Body::empty())
        .unwrap();
    let (s, h, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::NO_CONTENT, "プリフライトは 204");
    assert_eq!(
        hdr(&h, "access-control-allow-origin").as_deref(),
        Some(ORIGIN)
    );
    let methods = hdr(&h, "access-control-allow-methods").unwrap_or_default();
    assert!(methods.contains("POST"), "allow-methods = {methods:?}");
    assert_eq!(
        hdr(&h, "access-control-allow-headers").as_deref(),
        Some("content-type"),
        "要求ヘッダのエコー"
    );
    assert_eq!(hdr(&h, "access-control-max-age").as_deref(), Some("86400"));
    assert_eq!(
        hdr(&h, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
}

// ---------------------------------------------------------------------------
// x-request-id の生成 / 無害化

#[tokio::test]
async fn request_id_is_generated_when_missing_or_empty() {
    let app = app(None);
    for headers in [&[][..], &[("x-request-id", "")], &[("x-request-id", "   ")]] {
        let (s, h, text) = send(&app, post_json(CHAT, &chat_body(false), headers)).await;
        assert_eq!(s, StatusCode::OK, "{text}");
        let rid = hdr(&h, "x-request-id").unwrap_or_default();
        assert!(rid.starts_with("req-"), "生成 ID = {rid:?}");
        assert!(!rid.contains(' '), "生成 ID に空白: {rid:?}");
    }

    // 空白は落として残った ASCII を使う (制御文字はヘッダに載せられない)。
    let (s, h, _) = send(
        &app,
        post_json(CHAT, &chat_body(false), &[("x-request-id", "a b\tc")]),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some("abc"));
}

/// エラー経路でも `cache-control` が消えないこと (413 はボディ上限の層、
/// 429 はレート制限の層で、どちらもハンドラより外側で返る)。
#[tokio::test]
async fn no_store_survives_middleware_generated_errors() {
    // 413 (ボディ上限)
    let app = app_with(
        state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        1024,
    );
    let big = "a".repeat(4096);
    let n = big.len();
    let req = Request::builder()
        .method("POST")
        .uri(COMPLETIONS)
        .header("content-type", "application/json")
        .header("content-length", n)
        .body(Body::from(big))
        .unwrap();
    let (s, h, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_no_store(&h, "413 (ミドルウェア生成)");
    assert_eq!(ct(&h), "application/json", "413 content-type");

    // 429 (レート制限)。バケットは POST なら 413 でも消費されるので、
    // 413 の後に新しいアプリを組み、1 本目 200 -> 2 本目 429 の順で踏む。
    let limited = app_with(
        state(None),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
        16 * 1024 * 1024,
    );
    let (s, _, text) = send(
        &limited,
        post_json(COMPLETIONS, &completions_body(false), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let (s, h, _) = send(
        &limited,
        post_json(COMPLETIONS, &completions_body(false), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert_no_store(&h, "429 (ミドルウェア生成)");
    assert_eq!(ct(&h), "application/json", "429 content-type");
    assert_eq!(
        hdr(&h, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
}
