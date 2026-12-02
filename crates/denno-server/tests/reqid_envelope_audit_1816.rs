//! task 1816: `x-request-id` / セキュリティヘッダ / エラー封筒の横断監査。
//!
//! 対象は `src/lib.rs` の `sanitize_request_id_bytes` / `log_requests` /
//! `header_hygiene` / `route_not_found` / `method_not_allowed` と、
//! `src/openai.rs` / `src/ollama.rs` のエラー封筒。
//!
//! 監査で確認・固定した契約:
//!
//! - 過大 (128 byte 超) / 制御文字 / CRLF / 空 / obs-text / 引用符の
//!   `x-request-id` は無害化され、200/400/401/404/405/413/429/503 のすべてで
//!   `req-` 形式か可視 ASCII の引き継ぎ値になる (空・重複ヘッダは 1 個だけ)。
//! - 重複した `x-request-id` は先頭だけが採用され、応答ヘッダは必ず 1 個。
//! - 全応答に `x-content-type-options: nosniff` が 1 個。`cache-control` は
//!   推論系 / `/metrics` / prefix cache 管理だけ `no-store` (`/health` には付けない)。
//! - エラー封筒は経路のプロトコルに従う (Anthropic / OpenAI / Ollama)。
//!   404 / 405 は OpenAI 封筒 (プロトコル非依存)、413 は共通ミドルウェアの
//!   Anthropic 封筒で 3 経路一致 (task 1334 の契約を維持)。
//! - 認証エラーは送られた鍵を反射しない。未知ルートのメッセージはクエリを
//!   含まない。ボディの型エラーは受け取った値を反射しない (task 1816 で修正)。
//!
//! CPU のみ・決定論的。ダミーモデルで完走する設定だけを使う。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{
    json_body_error_message, sanitize_request_id, sanitize_request_id_bytes, AppState, CorsConfig,
    EngineInfo, Scheduler, MAX_REQUEST_ID_LEN,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture

fn build_state(api_key: Option<&str>, ready: bool) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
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
    denno_server::router(build_state(None, true))
}

fn app_auth() -> Router {
    denno_server::router(build_state(Some("secret-key"), true))
}

fn app_not_ready() -> Router {
    denno_server::router(build_state(None, false))
}

fn app_small_body() -> Router {
    denno_server::router_with_body_limit(
        build_state(None, true),
        CorsConfig::default(),
        RateLimiter::disabled(),
        64,
    )
}

fn app_rate_limited() -> Router {
    denno_server::router_with_rate_limit(
        build_state(None, true),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
    )
}

// ---------------------------------------------------------------------------
// request helpers

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn get_rid(uri: &str, rid: HeaderValue) -> Request<Body> {
    let mut req = get(uri);
    req.headers_mut().insert("x-request-id", rid);
    req
}

fn post_raw(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    post_raw(uri, &body.to_string())
}

fn post_json_rid(uri: &str, body: &Value, rid: HeaderValue) -> Request<Body> {
    let mut req = post_json(uri, body);
    req.headers_mut().insert("x-request-id", rid);
    req
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

fn json_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or_else(|e| {
        panic!(
            "body が JSON でない ({e}): {:?}",
            String::from_utf8_lossy(bytes)
        )
    })
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

// ---------------------------------------------------------------------------
// header assertions

fn all<'a>(headers: &'a HeaderMap, name: &str) -> Vec<&'a str> {
    headers
        .get_all(name)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect()
}

fn one<'a>(headers: &'a HeaderMap, name: &str, label: &str) -> &'a str {
    let vals = all(headers, name);
    assert_eq!(
        vals.len(),
        1,
        "{label}: {name} が {} 個ある: {vals:?}",
        vals.len()
    );
    vals[0]
}

fn assert_generated_rid(id: &str, label: &str) {
    assert!(id.starts_with("req-"), "{label}: 生成 ID でない: {id:?}");
    assert_eq!(id.len(), 24, "{label}: 生成 ID の長さ: {id:?}");
    assert!(
        id["req-".len()..].chars().all(|c| c.is_ascii_hexdigit()),
        "{label}: 生成 ID が hex でない: {id:?}"
    );
}

fn assert_safe_rid(id: &str, label: &str) {
    assert!(!id.is_empty(), "{label}: x-request-id が空");
    assert!(
        id.len() <= MAX_REQUEST_ID_LEN,
        "{label}: {} byte (上限 {MAX_REQUEST_ID_LEN})",
        id.len()
    );
    assert!(
        id.bytes().all(|b| (0x21..=0x7e).contains(&b)),
        "{label}: 可視 ASCII 以外が混じる: {id:?}"
    );
    assert!(
        !id.contains('\r') && !id.contains('\n') && !id.contains('"') && !id.contains('\\'),
        "{label}: 危険な文字: {id:?}"
    );
}

fn assert_common_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(
        one(headers, "x-content-type-options", label),
        "nosniff",
        "{label}: x-content-type-options"
    );
    assert_safe_rid(one(headers, "x-request-id", label), label);
    for name in [
        "content-type",
        "x-request-id",
        "x-content-type-options",
        "cache-control",
        "content-length",
    ] {
        let n = headers.get_all(name).iter().count();
        assert!(n <= 1, "{label}: {name} が {n} 個重複");
    }
    assert!(headers.get("server").is_none(), "{label}: server ヘッダ");
    assert!(
        headers.get("x-powered-by").is_none(),
        "{label}: x-powered-by ヘッダ"
    );
    let ct = one(headers, "content-type", label).to_ascii_lowercase();
    assert!(
        ct.starts_with("application/json") || ct.starts_with("text/plain"),
        "{label}: 想定外の content-type = {ct:?}"
    );
}

fn assert_no_store(headers: &HeaderMap, label: &str) {
    assert_eq!(
        one(headers, "cache-control", label),
        "no-store",
        "{label}: cache-control"
    );
}

// ---------------------------------------------------------------------------
// 1. 無害化の純関数 (監査で使う入力の代表)

#[test]
fn sanitizer_contract_for_audit_payloads() {
    // 過大: 128 byte で切る。
    let long = "z".repeat(MAX_REQUEST_ID_LEN + 172);
    assert_eq!(
        sanitize_request_id(&long),
        Some("z".repeat(MAX_REQUEST_ID_LEN))
    );

    // CRLF 注入の試みは改行だけ落ちる (注入にはならない)。
    assert_eq!(
        sanitize_request_id("abc\r\nX-Injected: yes").as_deref(),
        Some("abcX-Injected:yes")
    );
    assert_eq!(sanitize_request_id("\r\n\r\n"), None);

    // 制御文字・DEL・空白・obs-text・非 ASCII は落ちる。
    assert_eq!(
        sanitize_request_id_bytes(b" a\x00b\x1fc\x7fd ").as_deref(),
        Some("abcd")
    );
    assert_eq!(sanitize_request_id_bytes(&[0x80, 0xff]), None);
    assert_eq!(sanitize_request_id("\u{65e5}\u{672c}\u{8a9e}"), None);

    // 引用符 / バックスラッシュは落ちる (ヘッダ値としては通る文字)。
    assert_eq!(sanitize_request_id("\"a\"\\b\\").as_deref(), Some("ab"));

    // 空・空白のみは None (呼び側が生成 ID を振る)。
    assert_eq!(sanitize_request_id(""), None);
    assert_eq!(sanitize_request_id("   \t "), None);

    // 境界: 128 byte は残り、129 byte は 128 に切れる。
    let exact = "a".repeat(MAX_REQUEST_ID_LEN);
    assert_eq!(sanitize_request_id(&exact).as_deref(), Some(exact.as_str()));
    let over = "a".repeat(MAX_REQUEST_ID_LEN + 1);
    assert_eq!(sanitize_request_id(&over).unwrap().len(), MAX_REQUEST_ID_LEN);
}

// ---------------------------------------------------------------------------
// 2. 過大 ID は全ステータスで同じ規則 (クランプ + 1 個)

#[tokio::test]
async fn oversized_request_id_is_clamped_on_every_status() {
    let big = HeaderValue::from_str(&"z".repeat(MAX_REQUEST_ID_LEN + 100)).unwrap();
    let expected = "z".repeat(MAX_REQUEST_ID_LEN);
    let rl = app_rate_limited();
    let body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    // 429 を作るため 1 本使い切る。
    let (s0, _, _) = send(&rl, post_json("/v1/messages", &body)).await;
    assert_eq!(s0, StatusCode::OK);

    let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
        ("200", app(), get_rid("/health", big.clone()), StatusCode::OK),
        (
            "400",
            app(),
            post_json_rid("/v1/messages", &json!({}), big.clone()),
            StatusCode::BAD_REQUEST,
        ),
        (
            "401",
            app_auth(),
            get_rid("/v1/models", big.clone()),
            StatusCode::UNAUTHORIZED,
        ),
        (
            "404",
            app(),
            get_rid("/nope-1816", big.clone()),
            StatusCode::NOT_FOUND,
        ),
        (
            "405",
            app(),
            get_rid("/v1/messages", big.clone()),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            "413",
            app_small_body(),
            post_json_rid(
                "/v1/messages",
                &json!({
                    "model": "denno-test",
                    "messages": [{"role": "user", "content": "x".repeat(256)}],
                }),
                big.clone(),
            ),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            "429",
            rl,
            post_json_rid("/v1/messages", &body, big.clone()),
            StatusCode::TOO_MANY_REQUESTS,
        ),
        (
            "503",
            app_not_ready(),
            get_rid("/ready", big.clone()),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
    ];

    for (label, router, req, want) in cases {
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        assert_common_headers(&headers, label);
        let id = one(&headers, "x-request-id", label);
        assert_eq!(id, expected, "{label}: 過大 ID のクランプ結果");
    }
}

// ---------------------------------------------------------------------------
// 3. 制御文字 / 空 / obs-text だけの ID は全ステータスで生成 ID に切り替わる

#[tokio::test]
async fn invalid_request_ids_fall_back_to_generated_on_error_responses() {
    let rl = app_rate_limited();
    let body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let (s0, _, _) = send(&rl, post_json("/v1/messages", &body)).await;
    assert_eq!(s0, StatusCode::OK);

    let invalid: Vec<(&str, HeaderValue)> = vec![
        ("empty", HeaderValue::from_static("")),
        ("spaces", HeaderValue::from_static("   \t ")),
        ("tab", HeaderValue::from_static("\t \t ")),
        ("obs-text", HeaderValue::from_bytes(b"\xff\xfe\x80").unwrap()),
        ("quotes", HeaderValue::from_str(&"\"".repeat(16)).unwrap()),
    ];

    for (vlabel, value) in invalid {
        let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
            (
                "200",
                app(),
                get_rid("/health", value.clone()),
                StatusCode::OK,
            ),
            (
                "400",
                app(),
                post_json_rid("/v1/messages", &json!({}), value.clone()),
                StatusCode::BAD_REQUEST,
            ),
            (
                "401",
                app_auth(),
                get_rid("/v1/models", value.clone()),
                StatusCode::UNAUTHORIZED,
            ),
            (
                "404",
                app(),
                get_rid("/nope-1816", value.clone()),
                StatusCode::NOT_FOUND,
            ),
            (
                "405",
                app(),
                get_rid("/v1/messages", value.clone()),
                StatusCode::METHOD_NOT_ALLOWED,
            ),
            (
                "413",
                app_small_body(),
                post_json_rid(
                    "/v1/messages",
                    &json!({
                        "model": "denno-test",
                        "messages": [{"role": "user", "content": "x".repeat(256)}],
                    }),
                    value.clone(),
                ),
                StatusCode::PAYLOAD_TOO_LARGE,
            ),
            (
                "429",
                rl.clone(),
                post_json_rid("/v1/messages", &body, value.clone()),
                StatusCode::TOO_MANY_REQUESTS,
            ),
            (
                "503",
                app_not_ready(),
                get_rid("/ready", value.clone()),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ];
        for (label, router, req, want) in cases {
            let (status, headers, _) = send(&router, req).await;
            let full = format!("{label}/{vlabel}");
            assert_eq!(status, want, "{full}: ステータス");
            assert_common_headers(&headers, &full);
            assert_generated_rid(one(&headers, "x-request-id", &full), &full);
        }
    }

    // 可視文字が残る混在値は、生成 ID ではなく無害化した値を引き継ぐ。
    let mixed = HeaderValue::from_bytes(b"ok\xff\xfeid").unwrap();
    let (s, h, _) = send(&app(), get_rid("/nope-1816", mixed)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(one(&h, "x-request-id", "mixed-obs"), "okid");
}

// ---------------------------------------------------------------------------
// 4. 重複ヘッダ: 先頭だけ採用し、応答は 1 個

#[tokio::test]
async fn duplicate_request_id_headers_yield_exactly_one_response_header() {
    let app = app();

    let mut req = get("/health");
    req.headers_mut()
        .append("x-request-id", HeaderValue::from_static("first-id"));
    req.headers_mut()
        .append("x-request-id", HeaderValue::from_static("second-id"));
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        all(&headers, "x-request-id"),
        vec!["first-id"],
        "重複ヘッダ: 先頭だけを返す"
    );

    // 先頭が無効 (空白のみ) なら 2 個目を採用せず生成 ID を振る
    // (どちらが残るかをクライアントに選ばせない)。
    let mut req = get("/health");
    req.headers_mut()
        .append("x-request-id", HeaderValue::from_static("   "));
    req.headers_mut()
        .append("x-request-id", HeaderValue::from_static("second-id"));
    let (_, headers, _) = send(&app, req).await;
    let id = one(&headers, "x-request-id", "dup-empty-first");
    assert_generated_rid(id, "dup-empty-first");
    assert_ne!(id, "second-id");

    // 重複ヘッダでもエラー応答の規則は同じ (404)。
    let mut req = get("/nope-1816");
    req.headers_mut()
        .append("x-request-id", HeaderValue::from_static("a\"b"));
    req.headers_mut()
        .append("x-request-id", HeaderValue::from_static("c"));
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        one(&headers, "x-request-id", "dup-404"),
        "ab",
        "無害化した先頭値だけを返す"
    );

    // 生成 ID は連番なので、ID 無しの 2 連続要求でも重複しない。
    let (_, h1, _) = send(&app, get("/health")).await;
    let (_, h2, _) = send(&app, get("/health")).await;
    let id1 = one(&h1, "x-request-id", "seq1").to_string();
    let id2 = one(&h2, "x-request-id", "seq2").to_string();
    assert_ne!(id1, id2, "生成 ID が重複した");
}

// ---------------------------------------------------------------------------
// 5. セキュリティヘッダ: 推論系 / ops / admin の全ステータス

#[tokio::test]
async fn security_headers_on_statuses_and_cache_rules() {
    // 200 /health: nosniff のみ (no-store を強制しない)。
    let (s, h, _) = send(&app(), get("/health")).await;
    assert_eq!(s, StatusCode::OK);
    assert_common_headers(&h, "200 /health");
    assert!(
        h.get("cache-control").is_none(),
        "/health に cache-control を付けない"
    );

    // 200 /v1/models: 推論系ではないので no-store ではない。
    let (s, h, _) = send(&app(), get("/v1/models")).await;
    assert_eq!(s, StatusCode::OK);
    assert_common_headers(&h, "200 /v1/models");
    assert!(h.get("cache-control").is_none());

    // 推論系の 200 / 400 / 405 / 413 / 429 は no-store。
    let ok_body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
        "temperature": 0.0,
    });
    let (s, h, _) = send(&app(), post_json("/v1/messages", &ok_body)).await;
    assert_eq!(s, StatusCode::OK);
    assert_common_headers(&h, "200 /v1/messages");
    assert_no_store(&h, "200 /v1/messages");

    let (s, h, _) = send(&app(), post_raw("/v1/messages", "{not json")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_common_headers(&h, "400 /v1/messages");
    assert_no_store(&h, "400 /v1/messages");

    let (s, h, _) = send(&app(), get("/v1/messages")).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_common_headers(&h, "405 /v1/messages");
    assert_no_store(&h, "405 /v1/messages");

    let (s, h, _) = send(
        &app_small_body(),
        post_json(
            "/v1/messages",
            &json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "x".repeat(256)}],
            }),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_common_headers(&h, "413 /v1/messages");
    assert_no_store(&h, "413 /v1/messages");

    let rl = app_rate_limited();
    let (s, _, _) = send(&rl, post_json("/v1/messages", &ok_body)).await;
    assert_eq!(s, StatusCode::OK);
    let (s, h, _) = send(&rl, post_json("/v1/messages", &ok_body)).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    assert_common_headers(&h, "429 /v1/messages");
    assert_no_store(&h, "429 /v1/messages");
    assert!(h.get("retry-after").is_some(), "429 に Retry-After");

    // 404 (未知ルート) と 401 (認証) は推論パスではないので no-store ではない。
    let (s, h, _) = send(&app(), get("/nope-1816")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_common_headers(&h, "404 unknown");
    assert!(h.get("cache-control").is_none());

    let (s, h, _) = send(&app_auth(), get("/v1/models")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_common_headers(&h, "401 /v1/models");
    assert!(h.get("cache-control").is_none());

    // /metrics は Prometheus text で no-store。
    let (s, h, _) = send(&app(), get("/metrics")).await;
    assert_eq!(s, StatusCode::OK);
    assert_common_headers(&h, "200 /metrics");
    assert_no_store(&h, "200 /metrics");
    assert_eq!(
        one(&h, "content-type", "200 /metrics"),
        "text/plain; version=0.0.4; charset=utf-8"
    );

    // /ready 503 も nosniff + JSON。
    let (s, h, _) = send(&app_not_ready(), get("/ready")).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    assert_common_headers(&h, "503 /ready");
}

// ---------------------------------------------------------------------------
// 6. prefix cache 管理 (admin) のヘッダと封筒

#[tokio::test]
async fn admin_endpoints_headers_and_envelopes() {
    // 200: no-store + nosniff + charset。
    let (s, h, _) = send(&app(), get("/v1/cache/stats")).await;
    assert_eq!(s, StatusCode::OK);
    assert_common_headers(&h, "200 /v1/cache/stats");
    assert_no_store(&h, "200 /v1/cache/stats");
    assert_eq!(
        one(&h, "content-type", "200 admin"),
        "application/json; charset=utf-8"
    );

    // 401: Anthropic 封筒 (admin は lib.rs のハンドラ) + no-store。
    let (s, h, b) = send(&app_auth(), get("/v1/cache/stats")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_common_headers(&h, "401 admin");
    assert_no_store(&h, "401 admin");
    let v = json_of(&b);
    assert_eq!(v["type"], "error", "401 admin: {v}");
    assert_eq!(v["error"]["type"], "authentication_error");
    assert_eq!(v["error"]["message"], "invalid x-api-key");

    // 405: OpenAI 封筒 (ルート到達前) + no-store。
    let mut req = Request::builder()
        .method("POST")
        .uri("/v1/cache/stats")
        .body(Body::empty())
        .unwrap();
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("secret-key"));
    let (s, h, b) = send(&app_auth(), req).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_common_headers(&h, "405 admin");
    assert_no_store(&h, "405 admin");
    let v = json_of(&b);
    assert_eq!(v["error"]["code"], "method_not_allowed", "405 admin: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error");

    // DELETE /v1/cache は GET で 405。
    let (s, h, _) = send(&app(), get("/v1/cache")).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_no_store(&h, "405 /v1/cache");
}

// ---------------------------------------------------------------------------
// 7. エラー封筒は経路のプロトコルに従う

#[tokio::test]
async fn error_envelopes_follow_the_route_protocol() {
    // Anthropic: {"type":"error","error":{"type","message"}}
    let (s, _, b) = send(&app(), post_raw("/v1/messages", "{not json")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v = json_of(&b);
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"]["message"].is_string(), "anthropic: {v}");
    assert_eq!(
        v["error"].as_object().unwrap().len(),
        2,
        "anthropic の error キーは type/message だけ: {v}"
    );

    // OpenAI: {"error":{"message","type","param","code"}}
    let (s, _, b) = send(
        &app(),
        post_raw("/v1/chat/completions", "{\"model\":123}"),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v = json_of(&b);
    let err = v["error"].as_object().expect("openai: error object");
    let mut keys: Vec<&str> = err.keys().map(|k| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["code", "message", "param", "type"], "openai: {v}");
    assert_eq!(err["type"], "invalid_request_error");

    // Ollama: {"error": "..."} (error は文字列)。
    let (s, _, b) = send(&app(), post_raw("/api/chat", "{bad json")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v = json_of(&b);
    assert!(v["error"].is_string(), "ollama: {v}");
    assert!(
        v["error"].as_str().unwrap().contains("invalid request body"),
        "ollama: {v}"
    );

    // 未知ルート (404) と未対応メソッド (405) はプロトコル非依存の OpenAI 封筒。
    for (label, req, want) in [
        (
            "404 /api/nope",
            get("/api/nope-1816"),
            StatusCode::NOT_FOUND,
        ),
        (
            "404 /v1/nope",
            get("/v1/nope-1816"),
            StatusCode::NOT_FOUND,
        ),
        (
            "405 /api/chat",
            get("/api/chat"),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
    ] {
        let (s, _, b) = send(&app(), req).await;
        assert_eq!(s, want, "{label}");
        let v = json_of(&b);
        assert!(v["error"].is_object(), "{label}: {v}");
        assert!(
            v["error"]["message"].is_string() && v["error"]["code"].is_string(),
            "{label}: {v}"
        );
    }

    // task 3844: 413 は呼ばれた API 形式の封筒。
    let app = app_small_body();
    let oversized = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "x".repeat(256)}],
    });
    for uri in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        let (s, _, b) = send(&app, post_json(uri, &oversized)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "{uri}");
        let v = json_of(&b);
        if uri.starts_with("/api/") {
            assert!(v["error"].is_string(), "{uri}: {v}");
        } else if uri.starts_with("/v1/messages") {
            assert_eq!(v["type"], "error", "{uri}: {v}");
        } else {
            assert!(v["error"].is_object(), "{uri}: {v}");
        }
    }
}

// ---------------------------------------------------------------------------
// 8. 内部情報・クライアント秘密の非反射

#[tokio::test]
async fn no_secrets_are_reflected_in_errors_or_headers() {
    const WRONG_KEY: &str = "WRONG-KEY-1816";
    const QUERY_SECRET: &str = "SECRETQUERY1816";
    const BODY_SECRET: &str = "sk-LEAK-1816";

    // 401: 送った鍵を本文にもヘッダにも出さない。
    let mut req = get("/v1/models");
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static(WRONG_KEY));
    let (s, h, b) = send(&app_auth(), req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let text = text_of(&b);
    assert!(!text.contains(WRONG_KEY), "401 が鍵を反射: {text}");
    for name in ["x-api-key", "authorization", "set-cookie", "www-authenticate"] {
        assert!(
            h.get(name).is_none(),
            "401 の応答に {name} ヘッダ: {h:?}"
        );
    }
    assert!(!text.contains("/work/") && !text.contains(".rs:"), "401: {text}");

    // 404 / 405: クエリ文字列を本文に出さない (パスだけ)。
    let uri = format!("/nope-1816?api_key={QUERY_SECRET}&token=tok1816");
    let (s, _, b) = send(&app(), get(&uri)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let text = text_of(&b);
    assert!(!text.contains(QUERY_SECRET), "404 がクエリを反射: {text}");
    assert!(!text.contains("tok1816"), "404 がクエリを反射: {text}");
    assert!(text.contains("Unknown route: GET /nope-1816"), "404: {text}");

    let uri = format!("/v1/messages?api_key={QUERY_SECRET}");
    let (s, _, b) = send(&app(), get(&uri)).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    let text = text_of(&b);
    assert!(!text.contains(QUERY_SECRET), "405 がクエリを反射: {text}");
    assert!(text.contains("Method GET not allowed for /v1/messages"), "405: {text}");

    // 400: ボディの型エラーは受け取った値を反射しない (task 1816 の修正)。
    let body = json!({
        "model": "denno-test",
        "messages": [],
        "max_tokens": BODY_SECRET,
    });
    let (s, _, b) = send(&app(), post_json("/v1/chat/completions", &body)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let text = text_of(&b);
    assert!(!text.contains(BODY_SECRET), "OpenAI 400 が値を反射: {text}");
    assert!(text.contains("invalid type"), "OpenAI 400: {text}");
    assert!(text.contains("expected i64"), "OpenAI 400: {text}");
    assert!(text.contains("<redacted>"), "OpenAI 400: {text}");

    let body = json!({
        "model": "denno-test",
        "messages": [],
        "temperature": BODY_SECRET,
    });
    let (s, _, b) = send(&app(), post_json("/v1/messages", &body)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let text = text_of(&b);
    assert!(!text.contains(BODY_SECRET), "Anthropic 400 が値を反射: {text}");
    assert!(text.contains("expected f32"), "Anthropic 400: {text}");

    let body = json!({"model": "denno-test", "messages": BODY_SECRET});
    let (s, _, b) = send(&app(), post_json("/api/chat", &body)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let text = text_of(&b);
    assert!(!text.contains(BODY_SECRET), "Ollama 400 が値を反射: {text}");
    assert!(text.contains("invalid request body"), "Ollama 400: {text}");

    // 500 系の経路でもスタックパスを出さない (503 drain の本文)。
    let (s, _, b) = send(&app_not_ready(), get("/ready")).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    let text = text_of(&b);
    assert!(!text.contains("/work/") && !text.contains(".rs:"), "503: {text}");
}

// ---------------------------------------------------------------------------
// 9. 反射除去の純関数

#[test]
fn json_body_error_message_redacts_only_values() {
    // 型違いの値は伏せ、種類・行・列は残す。
    #[derive(Debug, serde::Deserialize)]
    #[allow(dead_code)]
    struct N {
        max_tokens: i64,
    }
    let err = serde_json::from_str::<N>("{\"max_tokens\":\"sk-SECRET\"}").unwrap_err();
    let msg = json_body_error_message(&err);
    assert!(!msg.contains("sk-SECRET"), "{msg}");
    assert!(msg.contains("invalid type"), "{msg}");
    assert!(msg.contains("expected i64"), "{msg}");
    assert!(msg.contains("<redacted>"), "{msg}");
    assert!(msg.contains("line 1 column"), "{msg}");

    // エスケープされた引用符を含む値も丸ごと伏せる。
    let err = serde_json::from_str::<N>("{\"max_tokens\":\"a\\\"b\\\\c\"}").unwrap_err();
    let msg = json_body_error_message(&err);
    assert!(!msg.contains("a\\\""), "{msg}");
    assert!(msg.contains("<redacted>"), "{msg}");

    // フィールド名 (バッククォート) は残す (クライアントが直せる情報)。
    let err = serde_json::from_str::<N>("{\"nope\":1}").unwrap_err();
    let msg = json_body_error_message(&err);
    assert!(msg.contains("missing field `max_tokens`"), "{msg}");
}
