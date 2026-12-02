//! task 3929: 認証・CORS・ヘルス系経路のアクセス契約を経路横断で固定する。
//!
//! 既存の `auth_951` / `auth_edge_1159` / `auth_scheme_edge_2244` /
//! `auth_multi_key_edge_2504` / `auth_precedence_3216` / `cors_*` は個別の
//! 性質を詳しく見ている。本ファイルは「全 API 経路で同じ入力に対して同じ
//! 分類 (401) と各プロトコルのネイティブな JSON 封筒が返る」ことを 1 つの
//! 行列として固定し、設定キーが応答へ漏れないことを全応答で走査する。
//!
//! 固定する契約:
//!
//! - キー設定時: 正しい `x-api-key` / `Authorization: Bearer <key>` は受理。
//!   欠落・空値・空白のみ・別キー・大文字小文字違い・`x-api-key` への
//!   Bearer 形式・`Authorization` の非 Bearer スキーム・64 KiB ヘッダ・
//!   非 ASCII バイトは、いずれも **401** で各経路の封筒
//!   (Anthropic `{"type":"error",...}` / OpenAI `{"error":{...}}` /
//!   Ollama `{"error":"..."}`) を返す。
//! - `x-api-key` の前後 ASCII OWS (空白 / タブ) は HTTP の OWS として
//!   trim される。これは task 951 / 1159 / 2244 が固定済みの意図的な挙動で
//!   あり、空白のみ (`"   "`) は trim 後に空なので 401。キー内部の空白は
//!   落とさない (別キー)。
//! - 設定キーの文字列は 401 の本文にも応答ヘッダの値にも現れない。
//! - `/health` / `/ready` / `/metrics` は認証不要、`/v1/models` は認証必須
//!   (`docs/SECURITY.md` §2.3 / §2.4 の記載どおり)。
//! - 認証無効 (`api_key = None`) では全経路が資格情報なしで受理される
//!   (401 を返さない)。
//! - CORS: プリフライトは 204 で完結し、実リクエスト / 401 にも許可
//!   オリジンのヘッダが付く。不許可・重複 `Origin` はヘッダを出さず、
//!   どのケースも 500 にならない。
//!
//! 監査結果: 実装 (`crates/denno-server/src/lib.rs` の `check_auth` /
//! `cors_middleware`) に認証バイパス・キー漏洩・panic は見つからなかった。
//! `src/` は変更しない。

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

const KEY: &str = "sk-3929-secret-do-not-leak";
const OTHER_KEY: &str = "sk-3929-wrong";
const AUTH_MESSAGE: &str = "invalid x-api-key";

/// 401 の封筒の形 (経路のプロトコル)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Envelope {
    Anthropic,
    OpenAi,
    Ollama,
}

/// 保護される全経路。`body` は POST 用の最小 JSON (`{}` でよい — 認証は
/// ボディ解析より先に走る)。
struct Route {
    method: &'static str,
    path: &'static str,
    body: &'static str,
    envelope: Envelope,
    /// 資格情報なし (認証無効時) に期待する成功ステータス。POST は本文検証で
    /// 4xx になり得るので None (= 401 でなければよい)。
    open_ok: Option<StatusCode>,
}

const ROUTES: &[Route] = &[
    Route {
        method: "GET",
        path: "/v1/models",
        body: "",
        // lib.rs の `models` は `ApiError` を返すので Anthropic 形式の封筒
        // (task 951 が固定済み)。OpenAI 形式なのは openai.rs のハンドラだけ。
        envelope: Envelope::Anthropic,
        open_ok: Some(StatusCode::OK),
    },
    Route {
        method: "GET",
        path: "/v1/models/denno-test",
        body: "",
        envelope: Envelope::OpenAi,
        open_ok: Some(StatusCode::OK),
    },
    Route {
        method: "POST",
        path: "/v1/messages",
        body: "{}",
        envelope: Envelope::Anthropic,
        open_ok: None,
    },
    Route {
        method: "POST",
        path: "/v1/messages/count_tokens",
        body: "{}",
        envelope: Envelope::Anthropic,
        open_ok: None,
    },
    Route {
        method: "POST",
        path: "/v1/chat/completions",
        body: "{}",
        envelope: Envelope::OpenAi,
        open_ok: None,
    },
    Route {
        method: "POST",
        path: "/v1/completions",
        body: "{}",
        envelope: Envelope::OpenAi,
        open_ok: None,
    },
    Route {
        method: "GET",
        path: "/api/tags",
        body: "",
        envelope: Envelope::Ollama,
        open_ok: Some(StatusCode::OK),
    },
    Route {
        method: "GET",
        path: "/api/version",
        body: "",
        envelope: Envelope::Ollama,
        open_ok: Some(StatusCode::OK),
    },
    Route {
        method: "POST",
        path: "/api/chat",
        body: "{}",
        envelope: Envelope::Ollama,
        open_ok: None,
    },
    Route {
        method: "POST",
        path: "/api/generate",
        body: "{}",
        envelope: Envelope::Ollama,
        open_ok: None,
    },
    Route {
        method: "POST",
        path: "/api/show",
        body: "{}",
        envelope: Envelope::Ollama,
        open_ok: None,
    },
    Route {
        method: "GET",
        path: "/api/ps",
        body: "",
        envelope: Envelope::Ollama,
        open_ok: Some(StatusCode::OK),
    },
    Route {
        method: "GET",
        path: "/v1/cache/stats",
        body: "",
        envelope: Envelope::Anthropic,
        open_ok: Some(StatusCode::OK),
    },
    Route {
        method: "DELETE",
        path: "/v1/cache",
        body: "",
        envelope: Envelope::Anthropic,
        open_ok: Some(StatusCode::OK),
    },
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

fn with_header_bytes(mut req: Request<Body>, name: &'static str, value: &[u8]) -> Request<Body> {
    req.headers_mut()
        .append(name, HeaderValue::from_bytes(value).unwrap());
    req
}

fn json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or(Value::Null)
}

fn header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

/// 401 が経路のネイティブ封筒で、メッセージが固定文言であることを確認する。
fn assert_native_401(envelope: Envelope, status: StatusCode, headers: &HeaderMap, body: &[u8]) {
    assert_eq!(
        status,
        StatusCode::UNAUTHORIZED,
        "status (body = {})",
        String::from_utf8_lossy(body)
    );
    assert_eq!(
        header_str(headers, "content-type").as_deref(),
        Some("application/json"),
        "401 は application/json"
    );
    let v = json(body);
    match envelope {
        Envelope::Anthropic => {
            assert_eq!(v["type"], "error", "anthropic envelope: {v}");
            assert_eq!(
                v["error"]["type"], "authentication_error",
                "anthropic type: {v}"
            );
            assert_eq!(
                v["error"]["message"], AUTH_MESSAGE,
                "anthropic message: {v}"
            );
        }
        Envelope::OpenAi => {
            assert_eq!(
                v["error"]["type"], "authentication_error",
                "openai type: {v}"
            );
            assert_eq!(v["error"]["message"], AUTH_MESSAGE, "openai message: {v}");
            assert!(v["error"].get("param").is_some(), "openai param key: {v}");
            assert!(v["error"]["param"].is_null(), "openai param null: {v}");
            assert!(v["error"].get("code").is_some(), "openai code key: {v}");
            assert!(v["error"]["code"].is_null(), "openai code null: {v}");
        }
        Envelope::Ollama => {
            assert_eq!(v["error"], AUTH_MESSAGE, "ollama envelope: {v}");
        }
    }
}

/// 応答本文・ヘッダ名・ヘッダ値のどこにも設定キーが出ていないこと。
fn assert_key_not_leaked(headers: &HeaderMap, body: &[u8], key: &str) {
    let text = String::from_utf8_lossy(body);
    assert!(!text.contains(key), "本文にキーが漏れている: {text}");
    for (name, value) in headers.iter() {
        assert!(!name.as_str().contains(key), "ヘッダ名にキー: {name}");
        let value = String::from_utf8_lossy(value.as_bytes());
        assert!(!value.contains(key), "ヘッダ {} にキー: {value}", name);
    }
}

/// 保護経路の 401 行列で使う「不正な資格情報」の作り方。
fn bad_credentials() -> Vec<(&'static str, Request<Body>)> {
    // ベースは GET /v1/models で、ヘッダだけ差し替える。経路ごとの行列は
    // `every_protected_route_rejects_bad_credentials` が同じヘッダ集合を
    // 各経路へ載せ替えて回す。
    vec![
        ("missing", request("GET", "/v1/models", "")),
        (
            "empty",
            with_header(request("GET", "/v1/models", ""), "x-api-key", ""),
        ),
        (
            "whitespace-only",
            with_header(request("GET", "/v1/models", ""), "x-api-key", "   "),
        ),
        (
            "padded-wrong-key",
            with_header(
                request("GET", "/v1/models", ""),
                "x-api-key",
                "  sk-3929-wrong  ",
            ),
        ),
        (
            "wrong-key",
            with_header(request("GET", "/v1/models", ""), "x-api-key", OTHER_KEY),
        ),
        (
            "wrong-case",
            with_header(
                request("GET", "/v1/models", ""),
                "x-api-key",
                "SK-3929-SECRET-DO-NOT-LEAK",
            ),
        ),
        (
            "bearer-in-x-api-key",
            with_header(
                request("GET", "/v1/models", ""),
                "x-api-key",
                &format!("Bearer {KEY}"),
            ),
        ),
        (
            "wrong-scheme",
            with_header(
                request("GET", "/v1/models", ""),
                "authorization",
                &format!("Basic {KEY}"),
            ),
        ),
        (
            "raw-key-in-authorization",
            with_header(request("GET", "/v1/models", ""), "authorization", KEY),
        ),
    ]
}

/// 上記ヘッダ集合を別メソッド / パスへ載せ替える (body と method を差し替え)。
fn transplant(route: &Route, headers: &HeaderMap) -> Request<Body> {
    let mut req = request(route.method, route.path, route.body);
    for (name, value) in headers.iter() {
        req.headers_mut().append(name.clone(), value.clone());
    }
    req
}

// ---------------------------------------------------------------------------
// 認証: 正しい資格情報は全経路で受理
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_protected_route_accepts_valid_credentials() {
    let app = app(Some(KEY));
    for route in ROUTES {
        let label = format!("{} {}", route.method, route.path);

        let req = with_header(
            request(route.method, route.path, route.body),
            "x-api-key",
            KEY,
        );
        let (status, _, body) = send(&app, req).await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "x-api-key で 401: {label} body = {}",
            String::from_utf8_lossy(&body)
        );

        let req = with_header(
            request(route.method, route.path, route.body),
            "authorization",
            &format!("Bearer {KEY}"),
        );
        let (status, _, body) = send(&app, req).await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "bearer で 401: {label} body = {}",
            String::from_utf8_lossy(&body)
        );
    }
}

#[tokio::test]
async fn bearer_scheme_is_case_insensitive_on_every_route() {
    let app = app(Some(KEY));
    for route in ROUTES {
        for scheme in ["bearer", "BEARER", "BeArEr"] {
            let req = with_header(
                request(route.method, route.path, route.body),
                "authorization",
                &format!("{scheme} {KEY}"),
            );
            let (status, _, body) = send(&app, req).await;
            assert_ne!(
                status,
                StatusCode::UNAUTHORIZED,
                "{} {} scheme = {scheme} body = {}",
                route.method,
                route.path,
                String::from_utf8_lossy(&body)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 認証: 不正な資格情報は全経路で 401 + ネイティブ封筒、キーは漏れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_protected_route_rejects_bad_credentials() {
    let app = app(Some(KEY));
    for route in ROUTES {
        for (label, req) in bad_credentials() {
            let req = transplant(route, req.headers());
            let (status, headers, body) = send(&app, req).await;
            assert_native_401(route.envelope, status, &headers, &body);
            assert_key_not_leaked(&headers, &body, KEY);
            assert!(
                !body.windows(KEY.len()).any(|w| w == KEY.as_bytes()),
                "{} {} [{label}] の本文にキーが漏れた",
                route.method,
                route.path
            );
        }
    }
}

#[tokio::test]
async fn oversized_header_is_rejected_without_panic() {
    let app = app(Some(KEY));
    let big = "a".repeat(64 * 1024);

    for route in ROUTES {
        // x-api-key: 64 KiB
        let req = with_header(
            request(route.method, route.path, route.body),
            "x-api-key",
            &big,
        );
        let (status, headers, body) = send(&app, req).await;
        assert_native_401(route.envelope, status, &headers, &body);

        // Authorization: "Bearer " + 64 KiB
        let bearer = format!("Bearer {big}");
        let req = with_header(
            request(route.method, route.path, route.body),
            "authorization",
            &bearer,
        );
        let (status, headers, body) = send(&app, req).await;
        assert_native_401(route.envelope, status, &headers, &body);
        assert_key_not_leaked(&headers, &body, KEY);
    }
}

#[tokio::test]
async fn non_ascii_header_bytes_are_rejected_without_panic() {
    let app = app(Some(KEY));
    // 0x80 以上は HTTP の obs-text。`HeaderValue::to_str` は失敗するので
    // 候補なし = 401。UTF-8 の非 ASCII (全角文字) も同様。
    let raw = [0xffu8, 0x80, 0x81, 0xfe];
    let utf8 = "キー".as_bytes();

    for route in ROUTES {
        for bytes in [raw.as_slice(), utf8] {
            let req = with_header_bytes(
                request(route.method, route.path, route.body),
                "x-api-key",
                bytes,
            );
            let (status, headers, body) = send(&app, req).await;
            assert_native_401(route.envelope, status, &headers, &body);

            let mut bearer = b"Bearer ".to_vec();
            bearer.extend_from_slice(bytes);
            let req = with_header_bytes(
                request(route.method, route.path, route.body),
                "authorization",
                &bearer,
            );
            let (status, headers, body) = send(&app, req).await;
            assert_native_401(route.envelope, status, &headers, &body);
        }
    }
}

#[tokio::test]
async fn ascii_ows_padding_is_trimmed_but_whitespace_only_is_rejected() {
    let app = app(Some(KEY));

    // task 951 / 1159 / 2244 の固定済み契約: 前後の ASCII OWS は trim される。
    for value in [format!(" {KEY}"), format!("{KEY} "), format!("\t {KEY} \t")] {
        for route in ROUTES {
            let req = with_header(
                request(route.method, route.path, route.body),
                "x-api-key",
                &value,
            );
            let (status, _, body) = send(&app, req).await;
            assert_ne!(
                status,
                StatusCode::UNAUTHORIZED,
                "{} {} padded = {value:?} body = {}",
                route.method,
                route.path,
                String::from_utf8_lossy(&body)
            );
        }
    }

    // 空白のみは trim 後に空 = 401。
    for value in ["", " ", "\t", "   \t  "] {
        let req = with_header(request("GET", "/v1/models", ""), "x-api-key", value);
        let (status, headers, body) = send(&app, req).await;
        assert_native_401(Envelope::Anthropic, status, &headers, &body);
    }
}

#[tokio::test]
async fn duplicate_headers_are_fail_closed_on_the_first_value() {
    let app = app(Some(KEY));

    // 1 本目が不正・2 本目が正しい → 401 (先頭値のみ参照)。
    let mut req = request("GET", "/v1/models", "");
    req.headers_mut()
        .append("x-api-key", HeaderValue::from_static(OTHER_KEY));
    req.headers_mut()
        .append("x-api-key", HeaderValue::from_static(KEY));
    let (status, headers, body) = send(&app, req).await;
    assert_native_401(Envelope::Anthropic, status, &headers, &body);
    assert_key_not_leaked(&headers, &body, KEY);

    // 1 本目が正しい → 2 本目が何でも受理 (文書化された既存挙動)。
    let mut req = request("GET", "/v1/models", "");
    req.headers_mut()
        .append("x-api-key", HeaderValue::from_static(KEY));
    req.headers_mut()
        .append("x-api-key", HeaderValue::from_static(OTHER_KEY));
    let (status, headers, body) = send(&app, req).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "body = {}",
        String::from_utf8_lossy(&body)
    );
    assert_key_not_leaked(&headers, &body, KEY);
}

// ---------------------------------------------------------------------------
// ヘルス / readiness / models の文書化された認証ポリシー
// ---------------------------------------------------------------------------

#[tokio::test]
async fn documented_health_policy_holds_with_keys_configured() {
    let app = app(Some(KEY));

    // docs/SECURITY.md §2.4: 監視系は認証不要。
    for uri in ["/health", "/ready", "/metrics"] {
        let (status, _, body) = send(&app, request("GET", uri, "")).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{uri} は認証不要 (body = {})",
            String::from_utf8_lossy(&body)
        );
    }

    // §2.3: /v1/models は認証必須。
    let (status, headers, body) = send(&app, request("GET", "/v1/models", "")).await;
    assert_native_401(Envelope::Anthropic, status, &headers, &body);

    let req = with_header(request("GET", "/v1/models", ""), "x-api-key", KEY);
    let (status, _, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn auth_disabled_accepts_every_route_without_credentials() {
    let app = app(None);
    for route in ROUTES {
        let (status, _, body) = send(&app, request(route.method, route.path, route.body)).await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "認証無効時に 401: {} {} body = {}",
            route.method,
            route.path,
            String::from_utf8_lossy(&body)
        );
        if let Some(ok) = route.open_ok {
            assert_eq!(
                status,
                ok,
                "{} {} は 200 のはず body = {}",
                route.method,
                route.path,
                String::from_utf8_lossy(&body)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// CORS: プリフライトと通常リクエスト
// ---------------------------------------------------------------------------

const ORIGIN: &str = "http://localhost:5173";

fn preflight(path: &str) -> Request<Body> {
    Request::builder()
        .method("OPTIONS")
        .uri(path)
        .header("origin", ORIGIN)
        .header("access-control-request-method", "POST")
        .header("access-control-request-headers", "authorization, x-api-key")
        .body(Body::empty())
        .unwrap()
}

#[tokio::test]
async fn cors_preflight_is_clean_on_every_route_family() {
    let app = app_with_cors(Some(KEY), CorsConfig::default());

    for path in [
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/chat/completions",
        "/v1/completions",
        "/api/chat",
        "/api/generate",
        "/v1/models",
        "/health",
    ] {
        let (status, headers, body) = send(&app, preflight(path)).await;
        assert_eq!(
            status,
            StatusCode::NO_CONTENT,
            "{path} preflight body = {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(
            header_str(&headers, "access-control-allow-origin").as_deref(),
            Some(ORIGIN),
            "{path}: ACAO"
        );
        let methods = header_str(&headers, "access-control-allow-methods").unwrap_or_default();
        assert!(
            methods.contains("POST") && methods.contains("OPTIONS"),
            "{path}: methods = {methods}"
        );
        assert_eq!(
            header_str(&headers, "access-control-allow-headers").as_deref(),
            Some("authorization, x-api-key"),
            "{path}: allow-headers は要求値をそのまま返す"
        );
        assert_eq!(
            header_str(&headers, "access-control-max-age").as_deref(),
            Some("86400"),
            "{path}: max-age"
        );
        assert!(header_str(&headers, "vary")
            .unwrap_or_default()
            .contains("Origin"));
        assert!(
            header_str(&headers, "access-control-allow-credentials").is_none(),
            "{path}: credentials は出さない"
        );
    }
}

#[tokio::test]
async fn cors_preflight_rejects_foreign_and_duplicate_origins_without_500() {
    let app = app_with_cors(Some(KEY), CorsConfig::default());

    // 不許可オリジン: 204 だが CORS ヘッダなし。
    let req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header("origin", "https://evil.example")
        .header("access-control-request-method", "POST")
        .body(Body::empty())
        .unwrap();
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(header_str(&headers, "access-control-allow-origin").is_none());
    assert!(header_str(&headers, "vary").is_none());

    // 重複 Origin は許可判定に使わない (fail-closed) が 500 にはしない。
    let mut req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header("access-control-request-method", "POST")
        .body(Body::empty())
        .unwrap();
    req.headers_mut()
        .append("origin", HeaderValue::from_static(ORIGIN));
    req.headers_mut()
        .append("origin", HeaderValue::from_static("https://evil.example"));
    let (status, headers, _) = send(&app, req).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(header_str(&headers, "access-control-allow-origin").is_none());

    // OPTIONS でも Access-Control-Request-Method が無ければプリフライト扱い
    // しない (405 系)。500 にはしない。
    let req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header("origin", ORIGIN)
        .body(Body::empty())
        .unwrap();
    let (status, _, _) = send(&app, req).await;
    assert!(!status.is_server_error(), "status = {status}");
}

#[tokio::test]
async fn cors_headers_apply_to_success_and_auth_failure() {
    let app = app_with_cors(Some(KEY), CorsConfig::default());

    // 成功応答 (GET /v1/models + 正キー + Origin)。
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("origin", ORIGIN)
        .header("x-api-key", KEY)
        .body(Body::empty())
        .unwrap();
    let (status, headers, body) = send(&app, req).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "body = {}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(
        header_str(&headers, "access-control-allow-origin").as_deref(),
        Some(ORIGIN)
    );
    assert!(header_str(&headers, "access-control-expose-headers")
        .unwrap_or_default()
        .contains("x-request-id"));

    // 401 にも CORS ヘッダが付く (ブラウザがエラー本文を読める)。
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("origin", ORIGIN)
        .header("content-type", "application/json")
        .body(Body::from("{}"))
        .unwrap();
    let (status, headers, body) = send(&app, req).await;
    assert_native_401(Envelope::Anthropic, status, &headers, &body);
    assert_eq!(
        header_str(&headers, "access-control-allow-origin").as_deref(),
        Some(ORIGIN)
    );

    // 実リクエストでも重複 Origin はヘッダを出さない (500 にもしない)。
    let mut req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-api-key", KEY)
        .body(Body::empty())
        .unwrap();
    req.headers_mut()
        .append("origin", HeaderValue::from_static(ORIGIN));
    req.headers_mut()
        .append("origin", HeaderValue::from_static("https://evil.example"));
    let (status, headers, _) = send(&app, req).await;
    assert!(!status.is_server_error());
    assert!(header_str(&headers, "access-control-allow-origin").is_none());
}
