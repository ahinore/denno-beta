//! task 2826: Auth + CORS allowlist + Rate Limiter + Body Limit + Drain を
//! **同一のルータインスタンス** に同時に有効化し、層の優先順位と
//! 秘密 (API キー / canary) の非漏洩を 4 系統 (OpenAI / Anthropic / Ollama /
//! health・metrics) 横断で固定する統合スイープ。
//!
//! 実装 (`crates/denno-server/src/`) の層は外側から次の順:
//!
//! ```text
//! header_hygiene
//!   -> log_requests (x-request-id)
//!     -> cors_middleware (プリフライトはここで 204 を返して完結)
//!       -> rate_limit_middleware (POST かつ推論パスのときだけトークン消費)
//!         -> body_limit_middleware + DefaultBodyLimit (413)
//!           -> [read_body timeout] -> [handler timeout]
//!             -> ルート (check_auth -> reject_if_draining -> parse)
//! ```
//!
//! したがって固定する優先順位は:
//!
//! 1. CORS プリフライト (`OPTIONS` + `Access-Control-Request-Method`) は
//!    認証・レート・ボディ上限・drain・404/405 より先に 204 を返し、
//!    レートのトークンも消費しない。
//! 2. レート制限は認証とボディ上限より外側: バケット枯渇中の POST は
//!    資格情報の有無・ボディ長に依らず 429、容量超過ボディは (トークンが
//!    あれば) 401 ではなく 413。
//! 3. ボディ上限は認証より外側: 上限超過は未認証でも 401 ではなく 413。
//! 4. 認証は drain より内側 (ハンドラ内): drain 中でも資格情報が無ければ 401、
//!    正しければ 503。レートは drain より外側: 枯渇中は 503 ではなく 429。
//! 5. `/health` `/ready` `/metrics` は認証・レートを素通しする。
//! 6. 404 / 405 / 501 のフォールバックは認証を要求しない (ルーティング段で
//!    決まる)。ただし CORS / ヘッダ衛生は掛かる。
//! 7. どの失敗応答 (401/404/405/413/429/501/503) も、ボディにもヘッダにも
//!    サーバの API キーやクライアントが送った資格情報を反射しない。
//!
//! `src/` は変更しない。env を触らず、実時間の sleep も使わない
//! (レート制限は rpm=1 / burst 指定で決定的に枯渇させる)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{
    parse_cors_origin, AppState, CorsConfig, EngineInfo, RequestTimeouts, Scheduler,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// サーバが受理する API キー (canary)。応答に絶対に現れてはいけない。
const KEY: &str = "canary-2826-server-key-do-not-reflect";
/// クライアントが送る誤った資格情報。401 の本文 / ヘッダに反射してはいけない。
const WRONG: &str = "wrong-2826-client-credential";
/// CORS の明示許可オリジン (ループバック既定は無効化される)。
const ORIGIN: &str = "https://app.example.com";
/// 不許可オリジン。
const FOREIGN: &str = "https://evil.example";

/// 生成 POST 6 本 (OpenAI 2 / Anthropic 2 / Ollama 2) とその最小ボディ。
fn inference_routes() -> Vec<(&'static str, Value)> {
    let anthropic = json!({
        "model": "denno-test",
        "max_tokens": 2,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let openai_chat = json!({
        "model": "denno-test",
        "max_tokens": 2,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let openai_compl = json!({
        "model": "denno-test",
        "max_tokens": 2,
        "stream": false,
        "prompt": "t0",
    });
    let ollama_chat = json!({
        "model": "denno-test",
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"num_predict": 2},
    });
    let ollama_gen = json!({
        "model": "denno-test",
        "stream": false,
        "prompt": "t0",
        "options": {"num_predict": 2},
    });
    vec![
        ("/v1/messages", anthropic.clone()),
        ("/v1/messages/count_tokens", anthropic),
        ("/v1/chat/completions", openai_chat),
        ("/v1/completions", openai_compl),
        ("/api/chat", ollama_chat),
        ("/api/generate", ollama_gen),
    ]
}

/// プリフライトを投げる経路 (4 系統 + 未知パス)。
const SWEEP_PATHS: &[&str] = &[
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
    "/v1/models",
    "/api/tags",
    "/health",
    "/ready",
    "/metrics",
    "/v1/cache/stats",
    "/definitely-not-a-route",
];

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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

fn allowlist() -> CorsConfig {
    parse_cors_origin(Some(ORIGIN))
}

fn limiter(rpm: u32, burst: Option<u32>) -> RateLimiter {
    RateLimiter::from_config(RateLimitConfig::new(rpm, burst))
}

/// 全ミドルウェアを同時に有効化したルータ。`rpm == 0` でレート無効。
fn app_full(
    api_key: Option<&str>,
    rpm: u32,
    burst: Option<u32>,
    max_body_bytes: usize,
) -> (Router, Arc<AppState>) {
    let st = state(api_key);
    let router = denno_server::router_with_request_timeouts(
        st.clone(),
        allowlist(),
        limiter(rpm, burst),
        max_body_bytes,
        RequestTimeouts::disabled(),
    );
    (router, st)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn hdr_count(headers: &HeaderMap, name: &str) -> usize {
    headers.get_all(name).iter().count()
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or(Value::Null)
}

fn req(method: &str, uri: &str, headers: &[(&str, &str)], body: Vec<u8>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    b.body(Body::from(body)).unwrap()
}

fn post_json(uri: &str, body: &Value, extra: &[(&str, &str)]) -> Request<Body> {
    let mut headers = vec![("content-type", "application/json")];
    headers.extend_from_slice(extra);
    req("POST", uri, &headers, body.to_string().into_bytes())
}

fn preflight(uri: &str, origin: Option<&str>, method: &str, declared_len: Option<&str>) -> Request<Body> {
    let mut headers: Vec<(&str, &str)> = vec![("access-control-request-method", method)];
    if let Some(o) = origin {
        headers.push(("origin", o));
    }
    if let Some(n) = declared_len {
        headers.push(("content-length", n));
    }
    req("OPTIONS", uri, &headers, Vec::new())
}

fn auth_header() -> Vec<(&'static str, &'static str)> {
    vec![("x-api-key", KEY)]
}

// ---------------------------------------------------------------------------
// 共通アサーション
// ---------------------------------------------------------------------------

/// 応答のボディにもヘッダ (名前・値) にも秘密が現れないこと。
fn assert_no_secret(headers: &HeaderMap, body: &str, label: &str) {
    for needle in [KEY, WRONG] {
        assert!(
            !body.contains(needle),
            "{label}: ボディに秘密が漏れている: {body}"
        );
        for (name, value) in headers.iter() {
            assert!(
                !name.as_str().to_ascii_lowercase().contains(&needle.to_ascii_lowercase()),
                "{label}: ヘッダ名に秘密: {name}"
            );
            let v = value.to_str().unwrap_or("");
            assert!(!v.contains(needle), "{label}: ヘッダ {name} に秘密: {v}");
        }
    }
    // 資格情報ヘッダを応答へ反射しない。
    assert_eq!(hdr(headers, "x-api-key"), None, "{label}");
    assert_eq!(hdr(headers, "authorization"), None, "{label}");
}

/// 全応答に掛かるヘッダ衛生 (task 1036)。
fn assert_hygiene(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: nosniff が無い"
    );
    let rid = hdr(headers, "x-request-id").unwrap_or_default();
    assert!(!rid.is_empty(), "{label}: x-request-id が無い");
}

/// 許可オリジンに対する通常応答の CORS ヘッダ。
fn assert_cors_allowed(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "access-control-allow-origin").as_deref(),
        Some(ORIGIN),
        "{label}: Allow-Origin が echo されない"
    );
    let expose = hdr(headers, "access-control-expose-headers").unwrap_or_default();
    assert!(
        expose.contains("x-request-id"),
        "{label}: expose に x-request-id が無い: {expose}"
    );
    assert_eq!(hdr(headers, "vary").as_deref(), Some("Origin"), "{label}");
    assert_eq!(hdr_count(headers, "vary"), 1, "{label}: Vary が重複");
}

/// プリフライト応答の共通形。
fn assert_preflight(headers: &HeaderMap, body: &str, label: &str) {
    assert!(body.is_empty(), "{label}: プリフライトにボディは無い");
    assert_eq!(
        hdr(headers, "access-control-allow-origin").as_deref(),
        Some(ORIGIN),
        "{label}"
    );
    assert_eq!(
        hdr(headers, "access-control-allow-methods").as_deref(),
        Some("GET, POST, OPTIONS"),
        "{label}"
    );
    assert_eq!(
        hdr(headers, "access-control-max-age").as_deref(),
        Some("86400"),
        "{label}"
    );
    assert_eq!(hdr(headers, "vary").as_deref(), Some("Origin"), "{label}");
    assert_eq!(hdr_count(headers, "vary"), 1, "{label}");
}

// ---------------------------------------------------------------------------
// 1. CORS プリフライトは最外で完結する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn preflight_bypasses_auth_rate_body_limit_and_routing() {
    // auth + rate (burst 1) + ボディ上限 256 byte を同時に有効化。
    let (app, _st) = app_full(Some(KEY), 1, Some(1), 256);

    // 大量のプリフライトを全経路へ。Content-Length を上限超で偽装して
    // ボディ上限層より外側であることも突く。
    for path in SWEEP_PATHS {
        for method in ["POST", "GET", "DELETE"] {
            let (s, h, body) = send(
                &app,
                preflight(path, Some(ORIGIN), method, Some("999999")),
            )
            .await;
            assert_eq!(s, StatusCode::NO_CONTENT, "OPTIONS {path}");
            assert_preflight(&h, &body, &format!("OPTIONS {path}"));
            assert_hygiene(&h, &format!("OPTIONS {path}"));
            assert_no_secret(&h, &body, &format!("OPTIONS {path}"));
        }
    }

    // 不許可オリジンのプリフライトは 204 だが CORS ヘッダを出さない。
    let (s, h, body) = send(&app, preflight("/v1/messages", Some(FOREIGN), "POST", None)).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    assert!(body.is_empty());
    assert_eq!(hdr(&h, "access-control-allow-origin"), None);

    // プリフライトはトークンを消費していない: 直後の認証付き POST は 200。
    let (path, body) = inference_routes().remove(0);
    let mut extra = auth_header();
    extra.push(("origin", ORIGIN));
    let (s, h, resp) = send(&app, post_json(path, &body, &extra)).await;
    assert_eq!(s, StatusCode::OK, "プリフライトでトークンが減った: {resp}");
    assert_cors_allowed(&h, "post after preflight");
}

#[tokio::test]
async fn preflight_under_drain_still_returns_204() {
    let (app, st) = app_full(Some(KEY), 1, Some(1), 64);
    st.scheduler.lifecycle().begin_drain();
    let (s, h, body) = send(&app, preflight("/v1/messages", Some(ORIGIN), "POST", None)).await;
    assert_eq!(s, StatusCode::NO_CONTENT, "drain 中でもプリフライトは 204");
    assert_preflight(&h, &body, "draining preflight");
}

// ---------------------------------------------------------------------------
// 2. レート制限は認証・ボディ上限より外側
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rate_limit_precedes_auth_and_body_limit() {
    let (app, _st) = app_full(Some(KEY), 1, Some(1), 64);

    // (a) 容量超過ボディ + 未認証: レートは通り、ボディ上限が 413 を返す
    //     (401 ではない = ボディ上限が認証より外側)。
    let big = vec![b'x'; 128];
    let (s, h, body) = send(
        &app,
        req(
            "POST",
            "/v1/messages",
            &[("content-type", "application/json"), ("content-length", "128")],
            big,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "上限超過は 401 ではなく 413: {body}");
    assert_hygiene(&h, "413");
    assert_no_secret(&h, &body, "413");

    // この時点でバケットは空。(b) 未認証の通常ボディは 401 ではなく 429。
    let (path, good) = inference_routes().remove(0);
    let (s, h, body) = send(&app, post_json(path, &good, &[])).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "枯渇中は 401 より 429 が先: {body}");
    assert!(hdr(&h, "retry-after").is_some(), "429 に Retry-After が無い");
    let v = json_of(&body);
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "rate_limit_error");
    assert_eq!(v["error"]["code"], "rate_limit_exceeded");
    assert_no_secret(&h, &body, "429 anthropic");

    // (c) 正しい資格情報でもバケットが空なら 429 (レートが認証より外側)。
    let (s, _h, body) = send(&app, post_json(path, &good, &auth_header())).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "認証成功でも 429: {body}");

    // (d) プロトコル別の 429 封筒 (OpenAI / Ollama)。
    let (s, _h, body) = send(&app, post_json("/v1/chat/completions", &good, &[])).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    let v = json_of(&body);
    assert_eq!(v["error"]["type"], "rate_limit_error", "OpenAI 429: {body}");
    assert_eq!(v["error"]["code"], "rate_limit_exceeded");

    let (s, _h, body) = send(&app, post_json("/api/chat", &good, &[])).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
    let v = json_of(&body);
    assert!(
        v["error"].is_string(),
        "Ollama 429 は {{\"error\": \"...\"}}: {body}"
    );

    // (e) 非 POST はバケットを消費しない: GET は 405 まで到達する。
    let (s, _h, _b) = send(&app, req("GET", "/v1/messages", &[], Vec::new())).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "GET は 429 にならない");
}

// ---------------------------------------------------------------------------
// 3. ボディ上限は認証より外側 (3 プロトコル横断)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn body_limit_precedes_auth_across_protocols() {
    let (app, _st) = app_full(Some(KEY), 0, None, 64);
    let big = vec![b'x'; 128];

    let mut bodies = Vec::new();
    for (path, _good) in inference_routes() {
        for creds in [Vec::new(), auth_header(), vec![("x-api-key", WRONG)]] {
            let mut headers = vec![("content-type", "application/json"), ("content-length", "128")];
            headers.extend_from_slice(&creds);
            let (s, h, body) =
                send(&app, req("POST", path, &headers, big.clone())).await;
            assert_eq!(
                s,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{path}: 上限超過は資格情報に依らず 413: {body}"
            );
            assert_hygiene(&h, &format!("413 {path}"));
            assert_no_secret(&h, &body, &format!("413 {path}"));
            bodies.push((path.to_string(), body));
        }
    }
    // task 3844: 413 の封筒は同じ API 形式の中でのみ byte 一致する。
    let proto_of = |path: &str| {
        if path.starts_with("/api/") {
            "ollama"
        } else if path.starts_with("/v1/messages") {
            "anthropic"
        } else {
            "openai"
        }
    };
    let mut first_by_proto: std::collections::BTreeMap<&str, &String> =
        std::collections::BTreeMap::new();
    for (path, b) in &bodies {
        match first_by_proto.get(proto_of(path)) {
            None => {
                first_by_proto.insert(proto_of(path), b);
            }
            Some(expected) => assert_eq!(b, *expected, "413 の本文が同じ形式の経路で違う"),
        }
    }

    // 小さなボディなら認証が評価される: 未認証は 401 (3 プロトコル)。
    for (path, proto) in [
        ("/v1/messages", "anthropic"),
        ("/v1/chat/completions", "openai"),
        ("/api/chat", "ollama"),
    ] {
        let (s, h, body) = send(&app, post_json(path, &json!({}), &[("x-api-key", WRONG)])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{path}: {body}");
        assert_no_secret(&h, &body, &format!("401 {path}"));
        match proto {
            "anthropic" => {
                assert_eq!(json_of(&body)["type"], "error");
                assert_eq!(json_of(&body)["error"]["type"], "authentication_error");
            }
            "openai" => {
                assert_eq!(json_of(&body)["error"]["type"], "authentication_error");
            }
            _ => {
                assert_eq!(json_of(&body)["error"], "invalid x-api-key");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 認証は drain より内側、レートは drain より外側
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_precedes_drain_across_protocols() {
    let (app, st) = app_full(Some(KEY), 0, None, 256);
    st.scheduler.lifecycle().begin_drain();

    for (path, good) in inference_routes() {
        // 資格情報が無ければ drain 中でも 401 (認証が先)。
        let (s, _h, body) = send(&app, post_json(path, &good, &[])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{path}: 認証が drain より先: {body}");
        // 正しければ 503 overloaded_error。
        let (s, h, body) = send(&app, post_json(path, &good, &auth_header())).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{path}: {body}");
        // 503 の種別はプロトコル別 (Anthropic=overloaded_error /
        // OpenAI=server_error へ寄せる / Ollama=文字列)。共通して
        // drain のメッセージを含み、秘密は含まない。
        assert!(
            body.contains("draining"),
            "{path}: drain の説明が無い: {body}"
        );
        match path {
            "/v1/messages" | "/v1/messages/count_tokens" => {
                assert_eq!(json_of(&body)["error"]["type"], "overloaded_error", "{path}: {body}");
            }
            "/api/chat" | "/api/generate" => {
                assert!(json_of(&body)["error"].is_string(), "{path}: {body}");
            }
            _ => {
                assert_eq!(json_of(&body)["error"]["type"], "server_error", "{path}: {body}");
            }
        }
        assert_hygiene(&h, &format!("503 {path}"));
        assert_no_secret(&h, &body, &format!("503 {path}"));
    }

    // drain は生成経路だけ。読み取りは認証だけを見る。
    let (s, _h, _b) = send(&app, req("GET", "/v1/models", &[], Vec::new())).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "models は認証必須");
    let (s, _h, body) = send(&app, req("GET", "/v1/models", &auth_header(), Vec::new())).await;
    assert_eq!(s, StatusCode::OK, "models は drain 中でも 200: {body}");

    // 監視系: health 200 / ready 503(draining) / metrics 200。
    let (s, _h, body) = send(&app, req("GET", "/health", &[], Vec::new())).await;
    assert_eq!(s, StatusCode::OK, "{body}");
    let (s, _h, body) = send(&app, req("GET", "/ready", &[], Vec::new())).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    let v = json_of(&body);
    assert_eq!(v["status"], "draining");
    assert_eq!(v["draining"], true);
    let (s, _h, _b) = send(&app, req("GET", "/metrics", &[], Vec::new())).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn rate_limit_precedes_drain() {
    let (app, st) = app_full(Some(KEY), 1, Some(1), 256);
    st.scheduler.lifecycle().begin_drain();

    let (path, good) = inference_routes().remove(0);
    // 1 本目はレートを通り、ハンドラの drain 判定で 503 (トークンは消費)。
    let (s, _h, body) = send(&app, post_json(path, &good, &auth_header())).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    // 2 本目はバケット枯渇 → 503 ではなく 429 (レートが drain より外側)。
    let (s, h, body) = send(&app, post_json(path, &good, &auth_header())).await;
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "枯渇中は 503 より 429: {body}");
    assert!(hdr(&h, "retry-after").is_some());
    assert_no_secret(&h, &body, "draining 429");
}

// ---------------------------------------------------------------------------
// 5. 監視系は認証・レートを素通しする
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ops_routes_bypass_auth_and_rate() {
    let (app, _st) = app_full(Some(KEY), 1, Some(1), 256);

    for path in ["/health", "/ready", "/metrics"] {
        for _ in 0..5 {
            let (s, h, body) = send(&app, req("GET", path, &[], Vec::new())).await;
            assert_eq!(s, StatusCode::OK, "{path} は認証不要: {body}");
            assert_hygiene(&h, path);
            assert_no_secret(&h, &body, path);
        }
    }

    // 監視系の GET はトークンを消費していない: 認証付き POST が 200 で通る
    // (GET が消費していれば 429 になる。認証より先にレートが評価されるため、
    // ここで未認証 POST を挟むとそれ自身がトークンを消費してしまう)。
    let (path, good) = inference_routes().remove(0);
    let (s, _h, body) = send(&app, post_json(path, &good, &auth_header())).await;
    assert_eq!(
        s,
        StatusCode::OK,
        "監視 GET がトークンを消費した (429 になった): {body}"
    );

    // /v1/models は保護される (認証あり)。
    let (s, _h, _b) = send(&app, req("GET", "/v1/models", &[], Vec::new())).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// 6. 404 / 405 / 501 フォールバックは認証を要求しないが CORS は掛かる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn fallbacks_skip_auth_but_keep_cors_and_hygiene() {
    let (app, _st) = app_full(Some(KEY), 0, None, 256);

    // 未知ルート: 未認証でも 404 unknown_route。
    let (s, h, body) = send(
        &app,
        req("GET", "/definitely-not-a-route", &[("origin", ORIGIN)], Vec::new()),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND, "404 は認証を要求しない: {body}");
    assert_eq!(json_of(&body)["error"]["code"], "unknown_route");
    assert_cors_allowed(&h, "404");
    assert_hygiene(&h, "404");
    assert_no_secret(&h, &body, "404");

    // 未実装の既知 OpenAI 経路は 501。
    let (s, h, body) = send(
        &app,
        req("GET", "/v1/embeddings", &[("origin", ORIGIN)], Vec::new()),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(json_of(&body)["error"]["code"], "not_implemented");
    assert_cors_allowed(&h, "501");
    assert_no_secret(&h, &body, "501");

    // 既知ルートへの未対応メソッドは 405 (未認証のまま)。
    for (method, path) in [
        ("POST", "/health"),
        ("DELETE", "/v1/messages"),
        ("PUT", "/v1/chat/completions"),
        ("POST", "/api/tags"),
    ] {
        let (s, h, body) = send(&app, req(method, path, &[("origin", ORIGIN)], Vec::new())).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}: {body}");
        assert_eq!(json_of(&body)["error"]["code"], "method_not_allowed");
        assert_cors_allowed(&h, &format!("405 {method} {path}"));
        assert_no_secret(&h, &body, &format!("405 {method} {path}"));
    }

    // Access-Control-Request-Method の無い OPTIONS はプリフライトではない → 405。
    let (s, h, body) = send(
        &app,
        req("OPTIONS", "/health", &[("origin", ORIGIN)], Vec::new()),
    )
    .await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{body}");
    assert_cors_allowed(&h, "non-preflight OPTIONS 405");

    // 不許可オリジンでは 404 にも CORS ヘッダを出さない。
    let (s, h, _b) = send(
        &app,
        req("GET", "/definitely-not-a-route", &[("origin", FOREIGN)], Vec::new()),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(hdr(&h, "access-control-allow-origin"), None);
    assert_eq!(hdr(&h, "vary"), None);
}

// ---------------------------------------------------------------------------
// 7. 全失敗ステータスに CORS / ヘッダ衛生が掛かる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cors_and_hygiene_apply_to_every_failure_status() {
    let origin = [("origin", ORIGIN)];
    let small = json!({});

    // 401
    {
        let (app, _st) = app_full(Some(KEY), 0, None, 256);
        let (s, h, body) =
            send(&app, post_json("/v1/messages", &small, &origin)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{body}");
        assert_cors_allowed(&h, "401");
        assert_hygiene(&h, "401");
        assert_no_secret(&h, &body, "401");
    }

    // 404
    {
        let (app, _st) = app_full(Some(KEY), 0, None, 256);
        let (s, h, body) = send(&app, req("GET", "/nope", &origin, Vec::new())).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{body}");
        assert_cors_allowed(&h, "404");
        assert_hygiene(&h, "404");
    }

    // 405
    {
        let (app, _st) = app_full(Some(KEY), 0, None, 256);
        let (s, h, body) = send(&app, req("POST", "/health", &origin, Vec::new())).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{body}");
        assert_cors_allowed(&h, "405");
        assert_hygiene(&h, "405");
    }

    // 413
    {
        let (app, _st) = app_full(Some(KEY), 0, None, 64);
        let mut headers = vec![("origin", ORIGIN), ("content-type", "application/json")];
        headers.push(("content-length", "128"));
        let (s, h, body) = send(&app, req("POST", "/v1/messages", &headers, vec![b'x'; 128])).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_cors_allowed(&h, "413");
        assert_hygiene(&h, "413");
        assert_no_secret(&h, &body, "413");
    }

    // 429
    {
        let (app, _st) = app_full(Some(KEY), 1, Some(1), 256);
        let (path, good) = inference_routes().remove(0);
        let (s, _h, _b) = send(&app, post_json(path, &good, &auth_header())).await;
        assert_eq!(s, StatusCode::OK, "1 本目は通る");
        let (s, h, body) = send(&app, post_json(path, &good, &origin)).await;
        assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert_cors_allowed(&h, "429");
        assert_hygiene(&h, "429");
        assert_no_secret(&h, &body, "429");
    }

    // 501
    {
        let (app, _st) = app_full(Some(KEY), 0, None, 256);
        let (s, h, body) = send(&app, req("GET", "/v1/responses", &origin, Vec::new())).await;
        assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert_cors_allowed(&h, "501");
        assert_hygiene(&h, "501");
    }

    // 503 (drain)
    {
        let (app, st) = app_full(Some(KEY), 0, None, 256);
        st.scheduler.lifecycle().begin_drain();
        let (path, good) = inference_routes().remove(0);
        let mut extra = auth_header();
        extra.extend_from_slice(&origin);
        let (s, h, body) = send(&app, post_json(path, &good, &extra)).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_cors_allowed(&h, "503");
        assert_hygiene(&h, "503");
        assert_no_secret(&h, &body, "503");
    }
}

// ---------------------------------------------------------------------------
// 8. 失敗の全組み合わせで秘密 / canary が漏れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn no_secret_leakage_across_failure_combinations() {
    let (app, st) = app_full(Some(KEY), 1, Some(1), 64);

    let cases: Vec<(&str, Request<Body>)> = vec![
        // 誤った x-api-key → 401
        (
            "401 wrong x-api-key",
            post_json("/v1/messages", &json!({}), &[("x-api-key", WRONG)]),
        ),
        // 誤った Bearer → 401
        (
            "401 wrong bearer",
            post_json(
                "/v1/messages",
                &json!({}),
                &[("authorization", "Bearer wrong-2826-client-credential")],
            ),
        ),
        // クエリに本物のキーを入れても未認証は 401 で、本文にキーが無い
        (
            "401 key in query",
            post_json(
                "/v1/messages?api_key=canary-2826-server-key-do-not-reflect",
                &json!({}),
                &[],
            ),
        ),
        // 上限超過 + 本物のキー → 413 (トークンは消費)
        (
            "413 with key",
            req(
                "POST",
                "/v1/messages",
                &[
                    ("content-type", "application/json"),
                    ("content-length", "128"),
                    ("x-api-key", KEY),
                ],
                vec![b'x'; 128],
            ),
        ),
        // 枯渇後の本物のキー → 429
        (
            "429 with key",
            post_json("/v1/messages", &json!({}), &auth_header()),
        ),
        // 未知ルート (クエリにキー) → 404
        (
            "404 key in query",
            req(
                "GET",
                "/nope?token=canary-2826-server-key-do-not-reflect",
                &[],
                Vec::new(),
            ),
        ),
        // 405 (本物のキー付き)
        (
            "405 with key",
            req("POST", "/health", &[("x-api-key", KEY)], Vec::new()),
        ),
    ];

    for (label, request) in cases {
        let (s, h, body) = send(&app, request).await;
        assert!(s.is_client_error(), "{label}: 想定外のステータス {s}: {body}");
        assert_no_secret(&h, &body, label);
        assert_hygiene(&h, label);
    }

    // 503 も同様。
    st.scheduler.lifecycle().begin_drain();
    let (path, good) = inference_routes().remove(0);
    let (s, h, body) = send(&app, post_json(path, &good, &auth_header())).await;
    // バケットは上の 429 で空 → 429 が先。429 でも漏れないことを確認。
    assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{body}");
    assert_no_secret(&h, &body, "draining 429 with key");

    // 別のアプリで drain 503 を直接踏む。
    let (app2, st2) = app_full(Some(KEY), 0, None, 256);
    st2.scheduler.lifecycle().begin_drain();
    let (s, h, body) = send(&app2, post_json(path, &good, &auth_header())).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_no_secret(&h, &body, "draining 503 with key");
}
