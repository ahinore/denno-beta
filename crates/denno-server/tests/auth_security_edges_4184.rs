//! task 4184: 認証ヘッダの表記ゆれ・重複・近似キー、CORS プリフライト、
//! 公開 / 保護ルート行列の境界を経路横断で固定する。
//!
//! `auth_cors_contract_3929` が「全経路で同じ入力 → 同じ 401 封筒」と
//! キー非漏洩を固定済み。本ファイルはそこから一段深い境界だけを扱う:
//!
//! - `Authorization` のスキーム区切りが **1 個の半角空白** であること
//!   (`Bearer  KEY` の複数空白 / 末尾空白は trim 後に一致、タブ区切りや
//!   `Bearer` 単体・空トークンは 401)。OpenAI / Anthropic / Ollama /
//!   cache admin の 4 系統で同じ分類になる。
//! - `Authorization` が重複したときの決定的な扱い (先頭値のみ参照)。
//!   1 本目が不正なら 2 本目が正しくても 401 (fail-closed)。
//! - 設定キーの接頭辞 / 接尾辞 / 延長 / 短縮 / 空文字は厳密に 401 で、
//!   応答本文・ヘッダにキーを echo しない。
//! - CORS プリフライトは認証の有無に依らず 204 で完結し、要求ヘッダを
//!   そのまま返し、不許可オリジンには CORS ヘッダを出さない。
//! - 公開 (`/health` / `/metrics`) と保護 (`/v1/models` / cache admin /
//!   推論 POST) の行列。公開ルートは不正な `Authorization` が付いていても
//!   認証エラーにしない (公開免除)。
//!
//! 監査結果: `crates/denno-server/src/lib.rs` の `check_auth` /
//! `bearer_credential` / `cors_middleware` に認証バイパス・キー漏洩・
//! 不正ヘッダでの panic は見つからなかった。`src/` は変更しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const KEY: &str = "sk-4184-SECRET-DO-NOT-LEAK";
const OTHER_KEY: &str = "sk-4184-other";
const AUTH_MESSAGE: &str = "invalid x-api-key";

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

fn app(api_key: Option<&str>) -> Router {
    denno_server::router(state(api_key))
}

fn app_with_cors(api_key: Option<&str>, cors: CorsConfig) -> Router {
    denno_server::router_with_cors(state(api_key), cors)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

fn request(method: &str, path: &str, body: &str) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(path);
    if method != "GET" {
        builder = builder.header("content-type", "application/json");
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn with_header(mut req: Request<Body>, name: &'static str, value: &str) -> Request<Body> {
    req.headers_mut()
        .append(name, HeaderValue::from_str(value).unwrap());
    req
}

fn header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or(Value::Null)
}

/// 401 の封筒 (経路のプロトコル) と固定メッセージを確認する。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Envelope {
    Anthropic,
    OpenAi,
    Ollama,
}

fn assert_401(envelope: Envelope, status: StatusCode, headers: &HeaderMap, body: &[u8]) {
    assert_eq!(
        status,
        StatusCode::UNAUTHORIZED,
        "status (body = {})",
        String::from_utf8_lossy(body)
    );
    let v = json(body);
    match envelope {
        Envelope::Anthropic => {
            assert_eq!(v["type"], "error", "anthropic envelope: {v}");
            assert_eq!(v["error"]["type"], "authentication_error", "anthropic: {v}");
            assert_eq!(v["error"]["message"], AUTH_MESSAGE, "anthropic: {v}");
        }
        Envelope::OpenAi => {
            assert_eq!(v["error"]["type"], "authentication_error", "openai: {v}");
            assert_eq!(v["error"]["message"], AUTH_MESSAGE, "openai: {v}");
        }
        Envelope::Ollama => {
            assert_eq!(v["error"], AUTH_MESSAGE, "ollama: {v}");
        }
    }
    assert_key_not_leaked(headers, body, KEY);
}

/// 本文 / ヘッダ名 / ヘッダ値のどこにも設定キーが現れないこと。
fn assert_key_not_leaked(headers: &HeaderMap, body: &[u8], key: &str) {
    let text = String::from_utf8_lossy(body);
    assert!(!text.contains(key), "本文にキーが漏れている: {text}");
    for (name, value) in headers.iter() {
        assert!(!name.as_str().contains(key), "ヘッダ名にキー: {name}");
        let value = String::from_utf8_lossy(value.as_bytes());
        assert!(!value.contains(key), "ヘッダ {} にキー: {value}", name);
    }
}

/// 4 系統 (Anthropic / OpenAI / Ollama / cache admin) の代表経路。
struct Route {
    method: &'static str,
    path: &'static str,
    body: &'static str,
    envelope: Envelope,
}

const ROUTES: &[Route] = &[
    Route {
        method: "POST",
        path: "/v1/messages",
        body: "{}",
        envelope: Envelope::Anthropic,
    },
    Route {
        method: "POST",
        path: "/v1/chat/completions",
        body: "{}",
        envelope: Envelope::OpenAi,
    },
    Route {
        method: "POST",
        path: "/api/chat",
        body: "{}",
        envelope: Envelope::Ollama,
    },
    Route {
        method: "GET",
        path: "/v1/cache/stats",
        body: "",
        envelope: Envelope::Anthropic,
    },
];

// ---------------------------------------------------------------------------
// Authorization スキームと空白の境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bearer_whitespace_variants_are_deterministic_across_protocols() {
    let app = app(Some(KEY));

    // 受理: スキーム後の複数空白 / 末尾の空白は trim される。
    for value in [
        format!("Bearer  {KEY}"),
        format!("Bearer   {KEY}"),
        format!("Bearer {KEY}   "),
        format!("bearer  {KEY}\t"),
    ] {
        for route in ROUTES {
            let req = with_header(
                request(route.method, route.path, route.body),
                "authorization",
                &value,
            );
            let (status, _, body) = send(&app, req).await;
            assert_ne!(
                status,
                StatusCode::UNAUTHORIZED,
                "{} {} value = {value:?} は受理されるはず body = {}",
                route.method,
                route.path,
                String::from_utf8_lossy(&body)
            );
        }
    }

    // 拒否: 空トークン / スキーム単体 / タブ区切り / 空白入りスキーム /
    // 別スキーム。いずれも 401 でネイティブ封筒、キーは echo しない。
    for value in [
        "Bearer ".to_string(),
        "Bearer".to_string(),
        "Bearer    ".to_string(),
        "Bearer\t".to_string(),
        format!("Bearer\t{KEY}"),
        format!("Bear er {KEY}"),
        format!("Basic {KEY}"),
        format!("Token {KEY}"),
        format!("Bearer,{KEY}"),
    ] {
        for route in ROUTES {
            let req = with_header(
                request(route.method, route.path, route.body),
                "authorization",
                &value,
            );
            let (status, headers, body) = send(&app, req).await;
            assert_401(route.envelope, status, &headers, &body);
        }
    }
}

#[tokio::test]
async fn empty_authorization_header_is_rejected_on_every_protocol() {
    let app = app(Some(KEY));
    for route in ROUTES {
        let req = with_header(
            request(route.method, route.path, route.body),
            "authorization",
            "",
        );
        let (status, headers, body) = send(&app, req).await;
        assert_401(route.envelope, status, &headers, &body);
    }
}

// ---------------------------------------------------------------------------
// Authorization の重複: 先頭値のみ参照 (決定的)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_authorization_headers_are_fail_closed_on_first_value() {
    let app = app(Some(KEY));

    for route in ROUTES {
        // 1 本目が不正・2 本目が正しい → 401 (先頭値のみ参照)。
        let mut req = request(route.method, route.path, route.body);
        req.headers_mut()
            .append("authorization", HeaderValue::from_static(OTHER_KEY));
        req.headers_mut().append(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {KEY}")).unwrap(),
        );
        let (status, headers, body) = send(&app, req).await;
        assert_401(route.envelope, status, &headers, &body);

        // 1 本目が正しい → 2 本目が不正でも受理 (既存の先頭値挙動)。
        let mut req = request(route.method, route.path, route.body);
        req.headers_mut().append(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {KEY}")).unwrap(),
        );
        req.headers_mut()
            .append("authorization", HeaderValue::from_static(OTHER_KEY));
        let (status, _, body) = send(&app, req).await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "{} {} 先頭値が正なら受理 body = {}",
            route.method,
            route.path,
            String::from_utf8_lossy(&body)
        );

        // 両方不正 → 401。
        let mut req = request(route.method, route.path, route.body);
        req.headers_mut()
            .append("authorization", HeaderValue::from_static(OTHER_KEY));
        req.headers_mut()
            .append("authorization", HeaderValue::from_static("Basic nope"));
        let (status, headers, body) = send(&app, req).await;
        assert_401(route.envelope, status, &headers, &body);
    }
}

// ---------------------------------------------------------------------------
// 近似キー: 接頭辞 / 接尾辞 / 延長 / 短縮 / 空
// ---------------------------------------------------------------------------

#[tokio::test]
async fn near_miss_keys_are_strictly_rejected_without_echo() {
    let app = app(Some(KEY));
    let without_last = &KEY[..KEY.len() - 1];
    let first_half = &KEY[..KEY.len() / 2];
    let near_misses = [
        format!("{KEY}x"),
        format!("x{KEY}"),
        without_last.to_string(),
        first_half.to_string(),
        format!("{KEY}{KEY}"),
        KEY.to_ascii_uppercase(),
        String::new(),
    ];

    for route in ROUTES {
        for bad in &near_misses {
            // x-api-key 経由。
            let req = with_header(
                request(route.method, route.path, route.body),
                "x-api-key",
                bad,
            );
            let (status, headers, body) = send(&app, req).await;
            assert_401(route.envelope, status, &headers, &body);

            // Authorization: Bearer 経由。
            let req = with_header(
                request(route.method, route.path, route.body),
                "authorization",
                &format!("Bearer {bad}"),
            );
            let (status, headers, body) = send(&app, req).await;
            assert_401(route.envelope, status, &headers, &body);
        }
    }
}

// ---------------------------------------------------------------------------
// CORS プリフライト: 認証の有無に依らない
// ---------------------------------------------------------------------------

const ORIGIN: &str = "http://localhost:5173";

fn preflight(path: &str, origin: &str, method: &str, headers: Option<&str>) -> Request<Body> {
    let mut builder = Request::builder()
        .method("OPTIONS")
        .uri(path)
        .header("origin", origin)
        .header("access-control-request-method", method);
    if let Some(h) = headers {
        builder = builder.header("access-control-request-headers", h);
    }
    builder.body(Body::empty()).unwrap()
}

#[tokio::test]
async fn cors_preflight_is_independent_of_auth_state() {
    // 認証有効 / 無効のどちらでも、資格情報なしのプリフライトが 204 で通る。
    for api_key in [Some(KEY), None] {
        let app = app_with_cors(api_key, CorsConfig::default());
        let req = preflight(
            "/v1/messages",
            ORIGIN,
            "POST",
            Some("x-api-key, authorization"),
        );
        let (status, headers, body) = send(&app, req).await;
        assert_eq!(
            status,
            StatusCode::NO_CONTENT,
            "auth = {api_key:?} preflight body = {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(
            header_str(&headers, "access-control-allow-origin").as_deref(),
            Some(ORIGIN),
            "auth = {api_key:?}: ACAO"
        );
        assert_eq!(
            header_str(&headers, "access-control-allow-headers").as_deref(),
            Some("x-api-key, authorization"),
            "auth = {api_key:?}: 要求ヘッダをそのまま返す"
        );
        let methods = header_str(&headers, "access-control-allow-methods").unwrap_or_default();
        assert!(
            methods.contains("POST") && methods.contains("GET") && methods.contains("OPTIONS"),
            "auth = {api_key:?}: methods = {methods}"
        );
        assert!(
            header_str(&headers, "access-control-allow-credentials").is_none(),
            "auth = {api_key:?}: credentials は出さない"
        );
    }
}

#[tokio::test]
async fn cors_preflight_rejects_disallowed_origin_and_echoes_defaults() {
    let app = app_with_cors(Some(KEY), CorsConfig::default());

    // 不許可オリジン: 204 だが CORS ヘッダなし (認証有効でも 401 にしない)。
    let req = preflight("/v1/messages", "https://evil.example", "POST", Some("x-api-key"));
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(header_str(&headers, "access-control-allow-origin").is_none());
    assert!(header_str(&headers, "access-control-allow-headers").is_none());

    // 要求ヘッダ無し: 既定の許可ヘッダ一覧を返す。
    let req = preflight("/v1/models", ORIGIN, "GET", None);
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert_eq!(
        header_str(&headers, "access-control-allow-origin").as_deref(),
        Some(ORIGIN)
    );
    let allowed = header_str(&headers, "access-control-allow-headers").unwrap_or_default();
    assert!(
        allowed.contains("x-api-key") && allowed.contains("authorization"),
        "既定の allow-headers = {allowed}"
    );
    assert!(header_str(&headers, "vary")
        .unwrap_or_default()
        .contains("Origin"));

    // 任意オリジン許可 (`*`) は不許可のはずのオリジンにも `*` を返す。
    let any = CorsConfig { allow_any: true, origins: Vec::new(), allow_loopback: false };
    let app = app_with_cors(Some(KEY), any);
    let req = preflight("/v1/messages", "https://evil.example", "POST", Some("x-api-key"));
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert_eq!(
        header_str(&headers, "access-control-allow-origin").as_deref(),
        Some("*")
    );
}

// ---------------------------------------------------------------------------
// 公開 / 保護ルートの行列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn public_routes_bypass_auth_even_with_bad_authorization() {
    let app = app(Some(KEY));

    // 公開: 資格情報なしでも、壊れた Authorization 付きでも 200。
    for path in ["/health", "/metrics"] {
        let (status, _, body) = send(&app, request("GET", path, "")).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{path} は認証不要 body = {}",
            String::from_utf8_lossy(&body)
        );

        let req = with_header(
            request("GET", path, ""),
            "authorization",
            &format!("Basic {KEY}"),
        );
        let (status, _, body) = send(&app, req).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{path} は公開免除 (不正ヘッダでも 200) body = {}",
            String::from_utf8_lossy(&body)
        );
    }
}

#[tokio::test]
async fn protected_route_matrix_requires_credentials() {
    let app = app(Some(KEY));

    // 保護: 資格情報なし / 近似キー / 不正スキームは 401。
    let protected: &[(&str, &str, &str, Envelope)] = &[
        ("GET", "/v1/models", "", Envelope::Anthropic),
        ("GET", "/v1/cache/stats", "", Envelope::Anthropic),
        ("DELETE", "/v1/cache", "", Envelope::Anthropic),
        ("POST", "/v1/messages", "{}", Envelope::Anthropic),
        ("POST", "/v1/chat/completions", "{}", Envelope::OpenAi),
        ("POST", "/api/chat", "{}", Envelope::Ollama),
    ];

    for (method, path, body, envelope) in protected {
        let (status, headers, resp) = send(&app, request(method, path, body)).await;
        assert_401(*envelope, status, &headers, &resp);

        let req = with_header(
            request(method, path, body),
            "authorization",
            &format!("Bearer {}", &KEY[..KEY.len() - 1]),
        );
        let (status, headers, resp) = send(&app, req).await;
        assert_401(*envelope, status, &headers, &resp);

        // 正しいキーなら 401 にならない。
        let req = with_header(request(method, path, body), "x-api-key", KEY);
        let (status, _, resp) = send(&app, req).await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "{method} {path} 正キーで 401 body = {}",
            String::from_utf8_lossy(&resp)
        );
    }
}
