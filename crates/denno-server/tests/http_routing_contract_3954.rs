//! task 3954: HTTP ルーティング / メソッド / `Content-Type` / 未知パスの
//! 複合エッジ契約を 1 ファイルで固定する。
//!
//! 既存テストとの分担 (重複を避ける):
//!
//! - `error_404_405_matrix_2519.rs`: 未知パスの形と 404 / 405 の message 形。
//! - `http_method_matrix_3144.rs`: 登録済み全ルート × 7 メソッドの `Allow`。
//! - `content_type_matrix_3316.rs`: 6 推論経路 × 15 種の `Content-Type`。
//! - `fallback_routes_3354.rs`: エンコード / トラバーサルの生パス反射。
//!
//! 本ファイルは「実運用でクライアントが踏む組み合わせ」を横断で固定する:
//!
//! 1. POST 推論経路への誤メソッド (GET / PUT / DELETE / PATCH / HEAD) は
//!    500 ではなく 405 `method_not_allowed`。`Allow: POST` を伴う。
//! 2. GET 専用経路への POST / PUT / DELETE / PATCH は 405 で `Allow: GET,HEAD`。
//! 3. 未知パス (`/v1/does-not-exist`, `/api/does-not-exist`,
//!    `/../../etc/passwd` など) は 404 `unknown_route`。パストラバーサルは
//!    正規化されず、ファイルにも別ルートにも解決しない。本文に出るのは
//!    クライアントが送った生パスだけで、解決後のファイルシステムパスや
//!    ファイル内容は出ない (task 3354 と同じ契約)。
//! 4. POST JSON 経路の `Content-Type` 変種 (`application/json`,
//!    `application/json; charset=utf-8`, ヘッダ無し, `text/plain`,
//!    `application/octet-stream`, `multipart/form-data`) は、正しい JSON なら
//!    200、壊れた JSON なら 400。415 も 500 も出さない。
//! 5. 空ボディは `Content-Type` に依らず 400 のエラー封筒。
//! 6. `/health`, `/v1/models`, `/api/version` の GET は 200 JSON、
//!    HEAD は 200 でボディ空 (GET と同じ `Content-Type`)。
//!
//! 実装 (`crates/denno-server/src/`) は変更しない。CPU のみ (ダミーモデル)・
//! 実モデル / ループバック不要・決定論的。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const DEFAULT_BODY_LIMIT: usize = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router_with_body_limit(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        DEFAULT_BODY_LIMIT,
    )
}

// ---------------------------------------------------------------------------
// oneshot クライアント
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    raw: String,
    json: Value,
}

impl Resp {
    fn hdr(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    fn err(&self) -> &Value {
        &self.json["error"]
    }

    fn message(&self) -> &str {
        self.err()["message"].as_str().unwrap_or("")
    }
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    content_type: Option<&str>,
    body: &[u8],
) -> Resp {
    let mut req = Request::builder().method(method).uri(uri);
    if let Some(ct) = content_type {
        req = req.header(header::CONTENT_TYPE, ct);
    }
    let resp = app
        .clone()
        .oneshot(req.body(Body::from(body.to_vec())).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp {
        status,
        headers,
        raw,
        json,
    }
}

// ---------------------------------------------------------------------------
// 共通アサーション
// ---------------------------------------------------------------------------

/// 404 / 405 の 4 キー OpenAI 封筒と共通ヘッダ。
fn assert_envelope(resp: &Resp, status: StatusCode, code: &str, label: &str) {
    assert_eq!(
        resp.status,
        status,
        "{label}: status が {} でなく {}: {}",
        status.as_u16(),
        resp.status.as_u16(),
        resp.raw
    );
    assert_ne!(
        resp.status,
        StatusCode::INTERNAL_SERVER_ERROR,
        "{label}: 500 を返した: {}",
        resp.raw
    );
    assert_eq!(
        resp.hdr("content-type"),
        Some("application/json"),
        "{label}: content-type が charset 無しの application/json でない"
    );
    assert_eq!(
        resp.hdr("x-content-type-options"),
        Some("nosniff"),
        "{label}: nosniff が無い"
    );
    assert!(
        resp.hdr("x-request-id").is_some_and(|v| !v.is_empty()),
        "{label}: x-request-id が無い"
    );
    let err = resp.err();
    assert!(
        err.is_object(),
        "{label}: 本文が OpenAI 封筒でない: {}",
        resp.raw
    );
    let mut keys: Vec<&str> = err
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "{label}: 封筒が 4 キーでない: {err}"
    );
    assert_eq!(err["type"], "invalid_request_error", "{label}: {err}");
    assert_eq!(err["code"], code, "{label}: {err}");
    assert_eq!(err["param"], Value::Null, "{label}: {err}");
    assert!(!resp.message().is_empty(), "{label}: message が空: {err}");
}

/// 3 プロトコル共通で「エラー本文」と判定できるか。
///
/// OpenAI / Anthropic は `error` がオブジェクト、Ollama はネイティブの
/// `{"error": "message"}` (文字列) を返す。どちらも封筒として有効。
fn is_error_body(resp: &Resp) -> bool {
    resp.json.get("error").is_some()
}

fn assert_405(resp: &Resp, method: &str, path: &str, allow: &str) {
    let label = format!("{method} {path}");
    assert_envelope(
        resp,
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        &label,
    );
    assert_eq!(resp.hdr("allow"), Some(allow), "{label}: Allow が違う");
    assert_eq!(
        resp.message(),
        format!("Method {method} not allowed for {path}"),
        "{label}: 405 の message"
    );
}

fn assert_404(resp: &Resp, method: &str, path: &str) {
    let label = format!("{method} {path}");
    assert_envelope(resp, StatusCode::NOT_FOUND, "unknown_route", &label);
    assert_eq!(
        resp.hdr("allow"),
        None,
        "{label}: 未知ルートに Allow が付いた"
    );
    // 反射されるのは送った生パスだけ。解決後の絶対パス / ファイル内容は出ない。
    assert_eq!(
        resp.message(),
        format!("Unknown route: {method} {path}"),
        "{label}: 404 の message"
    );
}

/// 本文にファイル内容やサーバ側のパスが漏れていないこと。
fn assert_no_file_leak(resp: &Resp, label: &str) {
    for marker in [
        "root:",
        "root:x:",
        "/bin/",
        "/sbin/",
        "nologin",
        "daemon:",
        "passwd:",
        "panicked",
        "RUST_BACKTRACE",
        "backtrace",
    ] {
        assert!(
            !resp.raw.contains(marker),
            "{label}: 本文に {marker:?} が出た: {}",
            resp.raw
        );
    }
}

// ---------------------------------------------------------------------------
// 経路表
// ---------------------------------------------------------------------------

/// POST 専用の推論 / 管理経路と、その最小の有効ボディ。
struct PostRoute {
    path: &'static str,
    body: Value,
}

fn post_routes() -> Vec<PostRoute> {
    let chat = json!({
        "model": CANONICAL,
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    });
    vec![
        PostRoute {
            path: "/v1/messages",
            body: chat.clone(),
        },
        PostRoute {
            path: "/v1/messages/count_tokens",
            body: chat.clone(),
        },
        PostRoute {
            path: "/v1/chat/completions",
            body: chat,
        },
        PostRoute {
            path: "/v1/completions",
            body: json!({
                "model": CANONICAL,
                "prompt": "t0",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
            }),
        },
        PostRoute {
            path: "/api/chat",
            body: json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0},
            }),
        },
        PostRoute {
            path: "/api/generate",
            body: json!({
                "model": CANONICAL,
                "prompt": "t0",
                "stream": false,
                "options": {"temperature": 0.0},
            }),
        },
        PostRoute {
            path: "/api/show",
            body: json!({"model": CANONICAL}),
        },
    ]
}

/// GET 専用経路 (HEAD は `get()` が暗黙に受ける)。
const GET_ROUTES: &[&str] = &[
    "/health",
    "/metrics",
    "/ready",
    "/v1/models",
    "/v1/models/denno-test",
    "/api/tags",
    "/api/version",
    "/api/ps",
];

// ---------------------------------------------------------------------------
// 1. POST 推論経路への誤メソッドは 405
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wrong_methods_on_post_routes_are_405_not_500() {
    let app = app();
    for route in post_routes() {
        let valid = serde_json::to_vec(&route.body).unwrap();
        for method in ["GET", "PUT", "DELETE", "PATCH", "HEAD"] {
            // ボディを付けても付けなくても 405 (メソッド判定が先)。
            let resp = send(&app, method, route.path, Some("application/json"), &valid).await;
            assert_405(&resp, method, route.path, "POST");
            if method != "HEAD" {
                assert_no_file_leak(&resp, &format!("{method} {}", route.path));
            }
        }
    }
}

#[tokio::test]
async fn post_on_get_only_routes_is_405() {
    let app = app();
    for path in GET_ROUTES {
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            let resp = send(&app, method, path, Some("application/json"), b"{}").await;
            assert_405(&resp, method, path, "GET,HEAD");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 未知パスは clean 404 (トラバーサルを含む)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_paths_are_clean_404_without_file_leak() {
    let app = app();
    let paths = [
        "/v1/does-not-exist",
        "/api/does-not-exist",
        "/v1/does-not-exist/deeper",
        "/../../etc/passwd",
        "/v1/../../etc/passwd",
        "/v1/..%2F..%2Fetc%2Fpasswd",
        "/api/..%2f..%2fetc%2fpasswd",
    ];
    for path in paths {
        for method in ["GET", "POST", "PUT", "DELETE", "PATCH"] {
            let resp = send(&app, method, path, Some("application/json"), b"{}").await;
            assert_404(&resp, method, path);
            assert_no_file_leak(&resp, &format!("{method} {path}"));
            assert_ne!(resp.status, StatusCode::OK, "{method} {path}: 200 になった");
        }
    }
}

#[tokio::test]
async fn traversal_paths_never_resolve_to_registered_routes() {
    let app = app();
    // 正規化すれば既知経路になる形でも、文字列のまま 404。`assert_404` が
    // message の完全一致 (= 生パスのまま) を要求するので、正規化されて
    // 既知ルートへ化けたらここで落ちる。
    let paths = [
        "/v1/models/../models",
        "/v1/models/../../etc/passwd",
        "/api/tags/../version",
        "/v1/./models",
    ];
    for path in paths {
        let resp = send(&app, "GET", path, None, b"").await;
        assert_404(&resp, "GET", path);
        assert_ne!(resp.status, StatusCode::OK, "GET {path}: 200 になった");
    }
}

// ---------------------------------------------------------------------------
// 3. Content-Type 変種 (POST JSON 経路)
// ---------------------------------------------------------------------------

const CONTENT_TYPES: &[(&str, Option<&str>)] = &[
    ("json", Some("application/json")),
    ("json+charset", Some("application/json; charset=utf-8")),
    ("missing", None),
    ("text-plain", Some("text/plain")),
    ("octet-stream", Some("application/octet-stream")),
    (
        "multipart",
        Some("multipart/form-data; boundary=--denno3954"),
    ),
];

#[tokio::test]
async fn valid_json_is_200_for_every_content_type() {
    let app = app();
    for route in post_routes() {
        let valid = serde_json::to_vec(&route.body).unwrap();
        for (label, ct) in CONTENT_TYPES {
            let resp = send(&app, "POST", route.path, *ct, &valid).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "{} ({label}): 415/4xx/5xx にせず 200 にすべき: {}",
                route.path,
                resp.raw
            );
            assert_ne!(
                resp.status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{} ({label}): 415 を返した",
                route.path
            );
            assert!(
                resp.json.is_object() && resp.json.get("error").is_none(),
                "{} ({label}): 成功応答が JSON オブジェクトでない: {}",
                route.path,
                resp.raw
            );
            // 成功応答は axum の `Json` 経由なので charset 付きで返る。
            assert!(
                resp.hdr("content-type")
                    .is_some_and(|v| v.starts_with("application/json")),
                "{} ({label}): 応答 Content-Type が JSON でない: {:?}",
                route.path,
                resp.hdr("content-type")
            );
        }
    }
}

#[tokio::test]
async fn malformed_json_is_400_for_every_content_type() {
    let app = app();
    for route in post_routes() {
        for (label, ct) in CONTENT_TYPES {
            let resp = send(&app, "POST", route.path, *ct, b"{not json").await;
            assert_eq!(
                resp.status,
                StatusCode::BAD_REQUEST,
                "{} ({label}): 壊れた JSON は 400: {}",
                route.path,
                resp.raw
            );
            assert_ne!(
                resp.status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{} ({label}): 415 を返した",
                route.path
            );
            assert!(
                is_error_body(&resp),
                "{} ({label}): 400 がエラー封筒でない: {}",
                route.path,
                resp.raw
            );
            assert!(
                resp.hdr("content-type")
                    .is_some_and(|v| v.starts_with("application/json")),
                "{} ({label}): 400 の Content-Type が JSON でない: {:?}",
                route.path,
                resp.hdr("content-type")
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 空ボディは 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_body_on_post_routes_is_400_for_every_content_type() {
    let app = app();
    for route in post_routes() {
        for (label, ct) in CONTENT_TYPES {
            let resp = send(&app, "POST", route.path, *ct, b"").await;
            assert_eq!(
                resp.status,
                StatusCode::BAD_REQUEST,
                "{} ({label}): 空ボディは 400: {}",
                route.path,
                resp.raw
            );
            assert!(
                is_error_body(&resp),
                "{} ({label}): 400 がエラー封筒でない: {}",
                route.path,
                resp.raw
            );
            assert!(
                resp.hdr("content-type")
                    .is_some_and(|v| v.starts_with("application/json")),
                "{} ({label}): 400 の Content-Type が JSON でない: {:?}",
                route.path,
                resp.hdr("content-type")
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. health / version / models の GET と HEAD
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_version_models_get_and_head_are_clean() {
    let app = app();
    for path in ["/health", "/v1/models", "/api/version"] {
        let get = send(&app, "GET", path, None, b"").await;
        assert_eq!(get.status, StatusCode::OK, "GET {path}: {}", get.raw);
        assert!(
            get.json.is_object(),
            "GET {path}: JSON オブジェクトでない: {}",
            get.raw
        );
        assert!(get.json.get("error").is_none(), "GET {path}: error 付き");
        assert_eq!(
            get.hdr("content-type").map(str::to_ascii_lowercase),
            Some("application/json; charset=utf-8".to_string()),
            "GET {path}: content-type"
        );

        let head = send(&app, "HEAD", path, None, b"").await;
        assert_eq!(head.status, StatusCode::OK, "HEAD {path}: {}", head.raw);
        assert!(
            head.raw.is_empty(),
            "HEAD {path}: ボディが空でない: {:?}",
            head.raw
        );
        assert_eq!(
            head.hdr("content-type"),
            get.hdr("content-type"),
            "HEAD {path}: GET と content-type が違う"
        );
        assert_eq!(
            head.hdr("x-content-type-options"),
            Some("nosniff"),
            "HEAD {path}: nosniff が無い"
        );
    }
}

#[tokio::test]
async fn head_on_post_routes_is_405_with_allow() {
    let app = app();
    for route in post_routes() {
        let resp = send(&app, "HEAD", route.path, None, b"").await;
        assert_eq!(
            resp.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "HEAD {}: status: {}",
            route.path,
            resp.raw
        );
        assert_eq!(
            resp.hdr("allow"),
            Some("POST"),
            "HEAD {}: Allow",
            route.path
        );
    }
}
