//! task 3036: `x-request-id` の引き継ぎ・無害化・ヘッダ注入防止の横断監査。
//!
//! 既存の `reqid_*` / `request_id_edge_1104` / `headers_911` は
//! 「無害化の純関数」「200/4xx で 1 個だけ返る」「生成 ID の一意性 (純関数)」
//! を固定している。このファイルは次を補う:
//!
//! - 過大 ID (128 byte 超) が 200 / 4xx / 5xx / SSE / NDJSON のすべてで
//!   同じ規則 (残した文字数で 128 byte にクランプ) になること。
//! - CRLF / 制御文字 / 非 ASCII (obs-text, UTF-8 複数 byte) が応答ヘッダに
//!   決して混じらないこと (ヘッダ注入・別ヘッダ偽装の防止)。
//! - 無効 ID が全 4xx/5xx/ストリームで生成 ID に切り替わること。
//! - 408 Request Timeout (ボディ未着) でも `x-request-id` が付くこと。
//! - ヘッダ欠落時にルーター越しの並列要求で生成 ID が衝突しないこと。
//! - OPTIONS プリフライトでも安全な `x-request-id` が 1 個付くこと。
//! - 資格情報の形をした ID は相関用エコーにも載らないこと (task 2261 の維持)。
//!
//! 対象は `src/lib.rs` の `sanitize_request_id_bytes` / `generate_request_id` /
//! `log_requests`。`src/` は変更しない。CPU のみ・決定論的 (ダミーモデル)。

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{
    sanitize_request_id, sanitize_request_id_bytes, AppState, CorsConfig, EngineInfo,
    RequestTimeouts, Scheduler, MAX_REQUEST_ID_LEN,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;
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

fn app_read_timeout(limit: Duration) -> Router {
    denno_server::router_with_request_timeouts(
        build_state(None, true),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
        RequestTimeouts {
            read_body: Some(limit),
            handler: None,
        },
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

/// ストリーミング応答は本文を読まずヘッダだけを見る (SSE / NDJSON)。
async fn send_headers_only(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap) {
    let resp = app.clone().oneshot(req).await.unwrap();
    (resp.status(), resp.headers().clone())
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

/// 応答ヘッダ値がヘッダ注入に使えない (可視 ASCII だけ・改行/引用符なし)。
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

/// 応答に `x-request-id` がちょうど 1 個あり、注入ヘッダが増えていないこと。
fn assert_single_safe_rid(headers: &HeaderMap, label: &str) -> String {
    let id = one(headers, "x-request-id", label).to_string();
    assert_safe_rid(&id, label);
    // クライアントの rid 値経由で別ヘッダを生やせないこと。
    for injected in ["x-injected", "set-cookie", "x-forwarded-for"] {
        assert!(
            headers.get(injected).is_none(),
            "{label}: 注入ヘッダ {injected} が付いた"
        );
    }
    id
}

// ---------------------------------------------------------------------------
// bodies

fn messages_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn completions_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "prompt": "hi",
        "max_tokens": 8,
        "stream": stream,
    })
}

fn ollama_chat_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
        "options": {"num_predict": 8},
    })
}

fn ollama_generate_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "prompt": "hi",
        "stream": stream,
        "options": {"num_predict": 8},
    })
}

// ---------------------------------------------------------------------------
// 1. 無害化の純関数: 全 256 byte を流しても応答ヘッダとして安全な値だけ残る

#[test]
fn sanitizer_sweep_all_bytes_yields_visible_ascii_only() {
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    let got = sanitize_request_id_bytes(&all_bytes).expect("可視文字は残る");
    assert!(got.len() <= MAX_REQUEST_ID_LEN);
    assert!(
        got.bytes()
            .all(|b| (0x21..=0x7e).contains(&b) && b != b'"' && b != b'\\'),
        "危険な byte が残った: {got:?}"
    );

    // obs-text だけ / UTF-8 複数 byte だけ / 制御文字だけ は None (生成 ID へ)。
    let obs: Vec<u8> = (0x80u8..=0xff).collect();
    assert_eq!(sanitize_request_id_bytes(&obs), None, "obs-text だけ");
    assert_eq!(sanitize_request_id("日本語"), None, "UTF-8 複数 byte");
    assert_eq!(sanitize_request_id("🙂🙂"), None, "4 byte emoji");
    assert_eq!(sanitize_request_id_bytes(&[0x00, 0x1f, 0x7f, 0x20]), None);

    // 境界: 128 byte は残り、129 byte は 128 に切れる。
    let exact = "a".repeat(MAX_REQUEST_ID_LEN);
    assert_eq!(sanitize_request_id(&exact).as_deref(), Some(exact.as_str()));
    let over = "a".repeat(MAX_REQUEST_ID_LEN + 1);
    assert_eq!(sanitize_request_id(&over).unwrap().len(), MAX_REQUEST_ID_LEN);
}

/// 生の CR/LF/NUL はそもそも HTTP ヘッダ値 (`HeaderValue`) にできない。
/// これがヘッダ注入の第一防衛線で、無害化は第二防衛線。
#[test]
fn header_value_layer_rejects_crlf_nul_and_del() {
    for raw in [
        &b"abc\r\ndef"[..],
        &b"abc\ndef"[..],
        &b"abc\rdef"[..],
        &b"abc\0def"[..],
        &b"abc\x7fdef"[..],
    ] {
        assert!(
            HeaderValue::from_bytes(raw).is_err(),
            "危険な制御 byte がヘッダ値として通った: {raw:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 過大 ID は 200 / 4xx / 5xx / SSE / NDJSON で同じ規則でクランプされる

#[tokio::test]
async fn oversized_id_clamped_across_statuses_and_streams() {
    let big = HeaderValue::from_str(&"z".repeat(MAX_REQUEST_ID_LEN + 100)).unwrap();
    let expected = "z".repeat(MAX_REQUEST_ID_LEN);

    // 429 用に 1 本使い切る。
    let rl = app_rate_limited();
    let ok_body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let (s0, _, _) = send(&rl, post_json("/v1/messages", &ok_body)).await;
    assert_eq!(s0, StatusCode::OK);

    let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
        ("200 /health", app(), get_rid("/health", big.clone()), StatusCode::OK),
        (
            "400 malformed",
            app(),
            post_json_rid("/v1/messages", &json!({}), big.clone()),
            StatusCode::BAD_REQUEST,
        ),
        (
            "401 auth",
            app_auth(),
            get_rid("/v1/models", big.clone()),
            StatusCode::UNAUTHORIZED,
        ),
        (
            "404 unknown",
            app(),
            get_rid("/nope-3036", big.clone()),
            StatusCode::NOT_FOUND,
        ),
        (
            "405 wrong method",
            app(),
            get_rid("/v1/messages", big.clone()),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            "413 body",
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
            "429 rate limit",
            rl,
            post_json_rid("/v1/messages", &ok_body, big.clone()),
            StatusCode::TOO_MANY_REQUESTS,
        ),
        (
            "501 unimplemented",
            app(),
            get_rid("/v1/embeddings", big.clone()),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            "503 not ready",
            app_not_ready(),
            get_rid("/ready", big.clone()),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
    ];

    for (label, router, req, want) in cases {
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        let id = assert_single_safe_rid(&headers, label);
        assert_eq!(id, expected, "{label}: クランプ結果");
    }

    // SSE (Anthropic / OpenAI) と NDJSON (Ollama) も同じ規則。
    let streams: Vec<(&str, Request<Body>)> = vec![
        (
            "SSE /v1/messages",
            post_json_rid("/v1/messages", &messages_body(true), big.clone()),
        ),
        (
            "SSE /v1/chat/completions",
            post_json_rid("/v1/chat/completions", &chat_body(true), big.clone()),
        ),
        (
            "SSE /v1/completions",
            post_json_rid("/v1/completions", &completions_body(true), big.clone()),
        ),
        (
            "NDJSON /api/chat",
            post_json_rid("/api/chat", &ollama_chat_body(true), big.clone()),
        ),
        (
            "NDJSON /api/generate",
            post_json_rid("/api/generate", &ollama_generate_body(true), big.clone()),
        ),
    ];
    for (label, req) in streams {
        let (status, headers) = send_headers_only(&app(), req).await;
        assert_eq!(status, StatusCode::OK, "{label}: ステータス");
        let id = assert_single_safe_rid(&headers, label);
        assert_eq!(id, expected, "{label}: クランプ結果");
    }
}

// ---------------------------------------------------------------------------
// 3. CRLF / 制御文字のペイロードは応答ヘッダに注入されない

#[tokio::test]
async fn control_payloads_never_inject_response_headers() {
    // `HeaderValue` が通す範囲 (TAB, 空白, obs-text) と、通らない範囲 (CR/LF/NUL)
    // の両方を突き合わせる。通らない値はヘッダ層で拒否される。
    assert!(HeaderValue::from_bytes(b"a\r\nX-Injected: yes").is_err());
    assert!(HeaderValue::from_bytes(b"a\nb").is_err());

    // 通る値: 制御/空白/TAB/引用符/バックスラッシュを混ぜても、応答は安全な
    // 可視 ASCII に無害化され、注入ヘッダは生えない。
    let messy = HeaderValue::from_bytes(b"  \"ab\" \\cd\\\t? \xff").unwrap();
    // 期待値: 空白・引用符・バックスラッシュ・TAB・obs-text を落とす。
    let expected = "abcd?";

    let cases: Vec<(&str, Router, Request<Body>)> = vec![
        ("200", app(), get_rid("/health", messy.clone())),
        ("404", app(), get_rid("/nope-3036", messy.clone())),
        (
            "400",
            app(),
            post_json_rid("/v1/messages", &json!({}), messy.clone()),
        ),
        (
            "SSE",
            app(),
            post_json_rid("/v1/messages", &messages_body(true), messy.clone()),
        ),
        (
            "NDJSON",
            app(),
            post_json_rid("/api/generate", &ollama_generate_body(true), messy.clone()),
        ),
    ];
    for (label, router, req) in cases {
        let (status, headers) = if label == "SSE" || label == "NDJSON" {
            let (s, h) = send_headers_only(&router, req).await;
            (s, h)
        } else {
            let (s, h, _) = send(&router, req).await;
            (s, h)
        };
        assert!(
            status == StatusCode::OK || status.is_client_error(),
            "{label}: 想定外ステータス {status}"
        );
        let id = assert_single_safe_rid(&headers, label);
        assert_eq!(id, expected, "{label}: 無害化結果");
    }
}

// ---------------------------------------------------------------------------
// 4. 非 ASCII だけの ID は生成 ID に切り替わる (200 / 404 / SSE)

#[tokio::test]
async fn non_ascii_only_id_falls_back_to_generated_on_all_responses() {
    let invalid: Vec<(&str, HeaderValue)> = vec![
        ("obs-text", HeaderValue::from_bytes(b"\xff\xfe\x80").unwrap()),
        (
            "utf8-multibyte",
            HeaderValue::from_bytes("日本語".as_bytes()).unwrap(),
        ),
        (
            "emoji",
            HeaderValue::from_bytes("🙂🙂".as_bytes()).unwrap(),
        ),
    ];

    for (vlabel, value) in invalid {
        let cases: Vec<(&str, Router, Request<Body>)> = vec![
            ("200", app(), get_rid("/health", value.clone())),
            ("404", app(), get_rid("/nope-3036", value.clone())),
            (
                "SSE",
                app(),
                post_json_rid("/v1/messages", &messages_body(true), value.clone()),
            ),
            (
                "NDJSON",
                app(),
                post_json_rid("/api/chat", &ollama_chat_body(true), value.clone()),
            ),
        ];
        for (label, router, req) in cases {
            let full = format!("{label}/{vlabel}");
            let headers = if label == "SSE" || label == "NDJSON" {
                let (_, h) = send_headers_only(&router, req).await;
                h
            } else {
                let (_, h, _) = send(&router, req).await;
                h
            };
            let id = assert_single_safe_rid(&headers, &full);
            assert_generated_rid(&id, &full);
        }
    }

    // 可視文字が混ざれば、その文字だけ残して引き継ぐ (生成 ID ではない)。
    let mixed = HeaderValue::from_bytes(b"ok\xff\xfeid").unwrap();
    let (_, h, _) = send(&app(), get_rid("/health", mixed)).await;
    assert_eq!(assert_single_safe_rid(&h, "mixed"), "okid");
}

// ---------------------------------------------------------------------------
// 5. 無効 ID (空 / 空白 / 引用符だけ) は全 4xx/5xx/ストリームで生成 ID

#[tokio::test]
async fn empty_and_stripped_ids_regenerated_on_all_statuses_and_streams() {
    let rl = app_rate_limited();
    let ok_body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let (s0, _, _) = send(&rl, post_json("/v1/messages", &ok_body)).await;
    assert_eq!(s0, StatusCode::OK);

    let invalid: Vec<(&str, HeaderValue)> = vec![
        ("empty", HeaderValue::from_static("")),
        ("spaces", HeaderValue::from_static("   \t ")),
        ("quotes", HeaderValue::from_str(&"\"".repeat(16)).unwrap()),
        ("backslash", HeaderValue::from_str(&"\\".repeat(8)).unwrap()),
    ];

    for (vlabel, value) in invalid {
        let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
            ("400", app(), post_json_rid("/v1/messages", &json!({}), value.clone()), StatusCode::BAD_REQUEST),
            ("401", app_auth(), get_rid("/v1/models", value.clone()), StatusCode::UNAUTHORIZED),
            ("404", app(), get_rid("/nope-3036", value.clone()), StatusCode::NOT_FOUND),
            ("405", app(), get_rid("/v1/messages", value.clone()), StatusCode::METHOD_NOT_ALLOWED),
            (
                "413",
                app_small_body(),
                post_json_rid(
                    "/v1/messages",
                    &json!({"model": "denno-test", "messages": [{"role": "user", "content": "x".repeat(256)}]}),
                    value.clone(),
                ),
                StatusCode::PAYLOAD_TOO_LARGE,
            ),
            ("429", rl.clone(), post_json_rid("/v1/messages", &ok_body, value.clone()), StatusCode::TOO_MANY_REQUESTS),
            ("501", app(), get_rid("/v1/embeddings", value.clone()), StatusCode::NOT_IMPLEMENTED),
            ("503", app_not_ready(), get_rid("/ready", value.clone()), StatusCode::SERVICE_UNAVAILABLE),
        ];
        for (label, router, req, want) in cases {
            let full = format!("{label}/{vlabel}");
            let (status, headers, _) = send(&router, req).await;
            assert_eq!(status, want, "{full}: ステータス");
            let id = assert_single_safe_rid(&headers, &full);
            assert_generated_rid(&id, &full);
        }

        // ストリームでも同じ。
        let (status, headers) = send_headers_only(
            &app(),
            post_json_rid("/v1/messages", &messages_body(true), value.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "SSE/{vlabel}");
        assert_generated_rid(&assert_single_safe_rid(&headers, &format!("SSE/{vlabel}")), &format!("SSE/{vlabel}"));
    }
}

// ---------------------------------------------------------------------------
// 6. 4xx/5xx とストリームに `x-request-id` が必ず 1 個付く (ID 未指定でも)

#[tokio::test]
async fn request_id_present_on_every_error_and_stream_response() {
    // 429 を先に作る。
    let rl = app_rate_limited();
    let ok_body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let (s0, _, _) = send(&rl, post_json("/v1/messages", &ok_body)).await;
    assert_eq!(s0, StatusCode::OK);

    let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
        ("400", app(), post_raw("/v1/messages", "{not json"), StatusCode::BAD_REQUEST),
        ("401", app_auth(), get("/v1/models"), StatusCode::UNAUTHORIZED),
        ("404", app(), get("/nope-3036"), StatusCode::NOT_FOUND),
        ("405", app(), get("/v1/messages"), StatusCode::METHOD_NOT_ALLOWED),
        ("413", app_small_body(), post_json("/v1/messages", &json!({"model": "denno-test", "messages": [{"role": "user", "content": "x".repeat(256)}]})), StatusCode::PAYLOAD_TOO_LARGE),
        ("429", rl, post_json("/v1/messages", &ok_body), StatusCode::TOO_MANY_REQUESTS),
        ("501", app(), get("/v1/embeddings"), StatusCode::NOT_IMPLEMENTED),
        ("503", app_not_ready(), get("/ready"), StatusCode::SERVICE_UNAVAILABLE),
    ];
    for (label, router, req, want) in cases {
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        assert_generated_rid(&assert_single_safe_rid(&headers, label), label);
    }

    // ストリーム (SSE x3, NDJSON x2)。
    let streams: Vec<(&str, Request<Body>)> = vec![
        ("SSE messages", post_json("/v1/messages", &messages_body(true))),
        ("SSE chat", post_json("/v1/chat/completions", &chat_body(true))),
        ("SSE completions", post_json("/v1/completions", &completions_body(true))),
        ("NDJSON chat", post_json("/api/chat", &ollama_chat_body(true))),
        ("NDJSON generate", post_json("/api/generate", &ollama_generate_body(true))),
    ];
    for (label, req) in streams {
        let (status, headers) = send_headers_only(&app(), req).await;
        assert_eq!(status, StatusCode::OK, "{label}: ステータス");
        assert_generated_rid(&assert_single_safe_rid(&headers, label), label);
    }
}

// ---------------------------------------------------------------------------
// 7. 408 Request Timeout (ボディ未着) でも `x-request-id` が付く

#[tokio::test]
async fn request_timeout_408_carries_safe_request_id() {
    let app = app_read_timeout(Duration::from_millis(50));
    // ボディを送らないストリーム (送信側を保持したまま) → 読み込みがタイムアウト。
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let body = Body::from_stream(ReceiverStream::new(rx));
    let mut req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(body)
        .unwrap();
    req.headers_mut()
        .insert("x-request-id", HeaderValue::from_static("timeout-3036"));

    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::REQUEST_TIMEOUT);
    let id = assert_single_safe_rid(resp.headers(), "408");
    assert_eq!(id, "timeout-3036");
    // 送信側を落としてストリームを閉じる。
    drop(tx);

    // ID 未指定でも 408 に生成 ID が付く。
    let (tx2, rx2) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let req2 = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from_stream(ReceiverStream::new(rx2)))
        .unwrap();
    let resp2 = app.clone().oneshot(req2).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::REQUEST_TIMEOUT);
    assert_generated_rid(&assert_single_safe_rid(resp2.headers(), "408/gen"), "408/gen");
    drop(tx2);
}

// ---------------------------------------------------------------------------
// 8. ヘッダ欠落時、ルーター越しの並列要求で生成 ID が衝突しない

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_router_requests_generate_unique_ids() {
    const N: usize = 48;
    let app = app();
    let mut handles = Vec::with_capacity(N);
    for _ in 0..N {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            let resp = app.oneshot(get("/health")).await.unwrap();
            resp.headers()
                .get("x-request-id")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string())
                .expect("x-request-id が無い")
        }));
    }
    let mut ids = Vec::with_capacity(N);
    for h in handles {
        ids.push(h.await.unwrap());
    }
    for id in &ids {
        assert_generated_rid(id, "concurrent");
    }
    let unique: HashSet<&String> = ids.iter().collect();
    assert_eq!(unique.len(), N, "並列生成 ID が衝突した: {} / {N}", unique.len());
}

// ---------------------------------------------------------------------------
// 9. OPTIONS プリフライトでも安全な `x-request-id` が 1 個付く

#[tokio::test]
async fn options_preflight_carries_safe_request_id() {
    let app = app();
    let req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header("origin", "http://127.0.0.1:12345")
        .header("access-control-request-method", "POST")
        .header("x-request-id", "pre-3036")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert!(
        resp.status().is_success() || resp.status() == StatusCode::NO_CONTENT,
        "プリフライトのステータス: {}",
        resp.status()
    );
    assert_eq!(assert_single_safe_rid(resp.headers(), "preflight"), "pre-3036");
}

// ---------------------------------------------------------------------------
// 10. 資格情報の形をした ID はエコーしない (生成 ID に切り替わる)

#[tokio::test]
async fn credential_like_request_id_is_not_echoed() {
    // `sk-` + 10 文字以上 + 数字 → redact 対象。応答には載せない。
    let secret = "sk-abcdefghij1234567890";
    let (status, headers, _) = send(
        &app(),
        get_rid("/health", HeaderValue::from_static(secret)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let id = assert_single_safe_rid(&headers, "cred");
    assert_ne!(id, secret, "資格情報の形の ID が反射された");
    assert_generated_rid(&id, "cred");
}
