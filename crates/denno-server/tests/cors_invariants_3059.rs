//! task 3059: CORS 応答ヘッダの不変条件監査。
//!
//! 既存の `cors_916.rs` / `cors_edge_1094.rs` / `cors_matrix_edge_1994.rs` /
//! `cors_security_audit_2496.rs` / `cors_methods_edge_2514.rs` は主経路・
//! 正規化・なりすまし・経路横断の行列を固定している。本ファイルは個別ケースの
//! 追加ではなく、プリフライトと実リクエストの両方に共通して成り立つべき
//! 「ヘッダ集合の不変条件」を検査する。
//!
//! - 明示許可一覧: 許可応答の `Access-Control-Allow-Origin` は要求された
//!   Origin とバイト単位で一致する 1 本だけ (正規化後の値へ書き換えない)。
//!   プリフライトと実リクエストで許可判定が一致する。
//! - 不許可オリジン: `Access-Control-*` を 1 つも出さない (既知の名前だけで
//!   なく接頭辞で全走査する)。`Vary` も出さない。
//! - `Vary: Origin` は許可された非ワイルドカード応答でちょうど 1 本。
//!   ワイルドカード (`*`) と不許可応答では 0 本。他のトークンと混ぜない。
//! - `Origin: null` はどの構成でも echo しない (`Access-Control-Allow-Origin:
//!   null` は事実上のワイルドカード)。ワイルドカード構成では値に依らず `*`。
//! - `Access-Control-Allow-Credentials` は Cookie / Authorization を送っても、
//!   プリフライトで `authorization` を要求しても、どの構成でも出さない。
//! - プリフライト専用ヘッダ (Allow-Methods / Allow-Headers / Max-Age) と
//!   実リクエスト専用ヘッダ (Expose-Headers) を混在させない。
//!
//! 実装 (`crates/denno-server/src/lib.rs`) は変更しない。監査の結果、
//! 上記の不変条件はすべて現行実装で成立していた (修正なし)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{parse_cors_origin, AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;

const LOOPBACK: &str = "http://localhost:5173";
const OTHER_LOOPBACK: &str = "http://127.0.0.1:3000";
const APP: &str = "https://app.example.com";
const FOREIGN: &str = "https://evil.example";

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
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

fn app_with(cors: CorsConfig) -> Router {
    denno_server::router_with_cors(state(), cors)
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

/// `Access-Control-*` を接頭辞で全走査した名前と値の一覧。
/// 固定リストの検査漏れ (将来ヘッダが増えた場合) を防ぐ。
fn access_control_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter(|(name, _)| name.as_str().starts_with("access-control-"))
        .map(|(name, value)| {
            (
                name.as_str().to_string(),
                String::from_utf8_lossy(value.as_bytes()).to_string(),
            )
        })
        .collect()
}

fn get(uri: &str, origin: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("GET").uri(uri);
    if let Some(o) = origin {
        b = b.header("origin", o);
    }
    b.body(Body::empty()).unwrap()
}

/// Cookie / Authorization 付きの実リクエスト (資格情報付きアクセスの監査用)。
fn get_credentialed(uri: &str, origin: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .header("origin", origin)
        .header("cookie", "session=abc123")
        .header("authorization", "Bearer test-token")
        .body(Body::empty())
        .unwrap()
}

fn preflight(uri: &str, origin: &str, method: &str, req_headers: Option<&str>) -> Request<Body> {
    let mut b = Request::builder()
        .method("OPTIONS")
        .uri(uri)
        .header("origin", origin)
        .header("access-control-request-method", method);
    if let Some(h) = req_headers {
        b = b.header("access-control-request-headers", h);
    }
    b.body(Body::empty()).unwrap()
}

/// 不許可応答: `Access-Control-*` も `Vary` も 1 つも無いこと。
fn assert_no_cors_at_all(headers: &HeaderMap, label: &str) {
    let leaked = access_control_headers(headers);
    assert!(
        leaked.is_empty(),
        "不許可オリジンに Access-Control-* を出してはいけない: {label} / {leaked:?}"
    );
    assert_eq!(
        hdr(headers, "vary"),
        None,
        "不許可応答に Vary を出さない: {label}"
    );
}

/// 許可された非ワイルドカード応答: 生の Origin を 1 本だけ echo し、
/// `Vary: Origin` をちょうど 1 本付ける。
fn assert_echoed_once(headers: &HeaderMap, raw: &str, label: &str) {
    assert_eq!(
        hdr_count(headers, "access-control-allow-origin"),
        1,
        "Allow-Origin は 1 本だけ: {label}"
    );
    assert_eq!(
        hdr(headers, "access-control-allow-origin").as_deref(),
        Some(raw),
        "生の Origin をそのまま返す: {label}"
    );
    assert_eq!(hdr(headers, "vary").as_deref(), Some("Origin"), "{label}");
    assert_eq!(hdr_count(headers, "vary"), 1, "Vary は 1 本だけ: {label}");
    assert_eq!(
        hdr(headers, "access-control-allow-credentials"),
        None,
        "資格情報は許可しない: {label}"
    );
}

/// 応答の Allow-Origin 値が「単一のオリジン」か `*` であること。
fn assert_single_origin_value(value: &str, label: &str) {
    assert!(
        !value.contains(','),
        "Allow-Origin に複数値を詰めない: {label} / {value:?}"
    );
    assert_eq!(
        value,
        value.trim(),
        "Allow-Origin に前後空白を入れない: {label}"
    );
    assert!(
        !value.chars().any(char::is_whitespace),
        "Allow-Origin に空白を入れない: {label} / {value:?}"
    );
}

// ---------- 明示許可一覧: echo はバイト一致・1 本だけ ----------

#[tokio::test]
async fn allowlist_echoes_requested_origin_verbatim_and_preflight_agrees() {
    let a = app_with(parse_cors_origin(Some(APP)));
    // 一覧エントリと大小・末尾スラッシュだけが違う表記も許可されるが、
    // 応答は「要求された生の値」で、一覧の正規化値へ書き換えない。
    for raw in [APP, "HTTPS://APP.EXAMPLE.COM", "https://app.example.com/"] {
        let (s, h, _) = send(&a, get("/v1/models", Some(raw))).await;
        assert_eq!(s, StatusCode::OK, "{raw}");
        assert_echoed_once(&h, raw, &format!("actual {raw}"));
        assert_single_origin_value(raw, "request value");

        let (s, h, body) = send(&a, preflight("/v1/messages", raw, "POST", None)).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{raw}");
        assert!(body.is_empty(), "{raw}");
        assert_echoed_once(&h, raw, &format!("preflight {raw}"));
    }

    // 一覧外は実リクエストもプリフライトも同じ「ヘッダ無し」判定。
    for raw in [FOREIGN, LOOPBACK, "https://app.example.com.evil.example"] {
        let (s, h, _) = send(&a, get("/v1/models", Some(raw))).await;
        assert_eq!(s, StatusCode::OK, "{raw}");
        assert_no_cors_at_all(&h, &format!("actual {raw}"));

        let (s, h, body) = send(&a, preflight("/v1/messages", raw, "POST", None)).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{raw}");
        assert!(body.is_empty(), "{raw}");
        assert_no_cors_at_all(&h, &format!("preflight {raw}"));
    }
}

#[tokio::test]
async fn allow_decision_is_identical_for_preflight_and_actual_across_configs() {
    let configs: [(&str, Router); 3] = [
        ("default", app()),
        ("allowlist", app_with(parse_cors_origin(Some(APP)))),
        ("wildcard", app_with(parse_cors_origin(Some("*")))),
    ];
    let origins = [
        LOOPBACK,
        OTHER_LOOPBACK,
        APP,
        FOREIGN,
        "null",
        "HTTP://LOCALHOST:5173",
    ];
    for (label, a) in configs {
        for origin in origins {
            let (_, actual, _) = send(&a, get("/v1/models", Some(origin))).await;
            let (_, pre, _) = send(&a, preflight("/v1/models", origin, "GET", None)).await;
            let actual_allowed = hdr(&actual, "access-control-allow-origin").is_some();
            let pre_allowed = hdr(&pre, "access-control-allow-origin").is_some();
            assert_eq!(
                actual_allowed, pre_allowed,
                "プリフライトと実リクエストの許可判定が食い違う: {label} {origin}"
            );
            if actual_allowed {
                assert_eq!(
                    hdr(&actual, "access-control-allow-origin"),
                    hdr(&pre, "access-control-allow-origin"),
                    "Allow-Origin の値も一致する: {label} {origin}"
                );
            } else {
                assert_no_cors_at_all(&actual, &format!("actual {label} {origin}"));
                assert_no_cors_at_all(&pre, &format!("preflight {label} {origin}"));
            }
        }
    }
}

// ---------- Vary: Origin ----------

#[tokio::test]
async fn vary_origin_is_exactly_one_token_only_on_allowed_non_wildcard_responses() {
    let cases: [(&str, Router, &str); 3] = [
        ("default", app(), LOOPBACK),
        ("allowlist", app_with(parse_cors_origin(Some(APP))), APP),
        ("wildcard", app_with(parse_cors_origin(Some("*"))), FOREIGN),
    ];
    for (label, a, allowed) in cases {
        // 実リクエスト (200 / 404 / 405) とプリフライトの両方。
        for (method, path, expected) in [
            ("GET", "/v1/models", StatusCode::OK),
            ("GET", "/no-such-route", StatusCode::NOT_FOUND),
            ("DELETE", "/v1/models", StatusCode::METHOD_NOT_ALLOWED),
        ] {
            let req = Request::builder()
                .method(method)
                .uri(path)
                .header("origin", allowed)
                .body(Body::empty())
                .unwrap();
            let (s, h, _) = send(&a, req).await;
            assert_eq!(s, expected, "{label} {method} {path}");
            let vary = hdr(&h, "vary");
            if label == "wildcard" {
                assert_eq!(vary, None, "`*` では Vary を出さない: {method} {path}");
                assert_eq!(hdr_count(&h, "vary"), 0, "{method} {path}");
            } else {
                assert_eq!(vary.as_deref(), Some("Origin"), "{label} {method} {path}");
                assert_eq!(
                    hdr_count(&h, "vary"),
                    1,
                    "Vary を重複させない: {method} {path}"
                );
                // 他のトークンと混ぜていない (単独の Origin のみ)。
                assert_eq!(
                    vary.as_deref().unwrap().split(',').count(),
                    1,
                    "{method} {path}"
                );
            }
        }

        // 不許可オリジンは 200 でも Vary を出さない (ワイルドカードは全許可なので対象外)。
        if label != "wildcard" {
            let (s, h, _) = send(&a, get("/v1/models", Some("https://other.example"))).await;
            assert_eq!(s, StatusCode::OK, "{label}");
            assert_no_cors_at_all(&h, &format!("disallowed {label}"));
        }
    }
}

// ---------- 資格情報フラグ ----------

#[tokio::test]
async fn credentials_flag_is_never_emitted_for_credentialed_requests() {
    let cases: [(&str, Router); 3] = [
        ("default", app()),
        ("allowlist", app_with(parse_cors_origin(Some(APP)))),
        ("wildcard", app_with(parse_cors_origin(Some("*")))),
    ];
    for (label, a) in cases {
        for origin in [LOOPBACK, APP, FOREIGN, "null"] {
            // Cookie / Authorization を送っても Allow-Credentials は出さない。
            let (s, h, _) = send(&a, get_credentialed("/v1/models", origin)).await;
            assert_eq!(s, StatusCode::OK, "{label} {origin}");
            assert_eq!(
                hdr_count(&h, "access-control-allow-credentials"),
                0,
                "資格情報付き要求でも Allow-Credentials を出さない: {label} {origin}"
            );
            if let Some(acao) = hdr(&h, "access-control-allow-origin") {
                assert_single_origin_value(&acao, &format!("{label} {origin}"));
                assert_ne!(acao, "null", "`null` を echo しない: {label} {origin}");
            }

            // プリフライトで authorization / cookie を要求しても同様。
            let (s, h, body) = send(
                &a,
                preflight(
                    "/v1/messages",
                    origin,
                    "POST",
                    Some("authorization, cookie, x-api-key"),
                ),
            )
            .await;
            assert_eq!(s, StatusCode::NO_CONTENT, "{label} {origin}");
            assert!(body.is_empty(), "{label} {origin}");
            assert_eq!(
                hdr_count(&h, "access-control-allow-credentials"),
                0,
                "プリフライトでも Allow-Credentials を出さない: {label} {origin}"
            );
            if let Some(acao) = hdr(&h, "access-control-allow-origin") {
                assert_ne!(acao, "null", "`null` を echo しない: {label} {origin}");
                if acao == "*" {
                    assert_eq!(
                        hdr(&h, "access-control-allow-credentials"),
                        None,
                        "`*` と資格情報を同時に出さない: {label} {origin}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn null_origin_is_never_echoed_in_any_configuration() {
    let listed = app_with(parse_cors_origin(Some("https://app.example.com, null")));
    let cases: [(&str, Router); 3] = [
        ("default", app()),
        ("allowlist-with-null", listed),
        ("wildcard", app_with(parse_cors_origin(Some("*")))),
    ];
    for (label, a) in cases {
        for raw in ["null", "NULL", " null ", "null/"] {
            let (s, h, _) = send(&a, get("/v1/models", Some(raw))).await;
            assert_eq!(s, StatusCode::OK, "{label} {raw:?}");
            let acao = hdr(&h, "access-control-allow-origin");
            assert_ne!(
                acao.as_deref(),
                Some("null"),
                "null を echo しない: {label} {raw:?}"
            );
            if label == "wildcard" {
                assert_eq!(acao.as_deref(), Some("*"), "{label} {raw:?}");
                assert_eq!(hdr(&h, "vary"), None, "{label} {raw:?}");
            } else {
                assert_no_cors_at_all(&h, &format!("{label} {raw:?}"));
            }

            let (s, h, body) = send(&a, preflight("/v1/models", raw, "GET", None)).await;
            assert_eq!(s, StatusCode::NO_CONTENT, "{label} {raw:?}");
            assert!(body.is_empty(), "{label} {raw:?}");
            assert_ne!(
                hdr(&h, "access-control-allow-origin").as_deref(),
                Some("null"),
                "プリフライトでも null を echo しない: {label} {raw:?}"
            );
        }
    }
}

// ---------- プリフライト / 実リクエストのヘッダ集合 ----------

#[tokio::test]
async fn preflight_and_actual_header_sets_stay_partitioned() {
    let a = app();
    let (s, h, body) = send(&a, preflight("/v1/messages", LOOPBACK, "POST", None)).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    assert!(body.is_empty());
    for name in [
        "access-control-allow-origin",
        "access-control-allow-methods",
        "access-control-allow-headers",
        "access-control-max-age",
        "vary",
    ] {
        assert!(hdr(&h, name).is_some(), "プリフライトに {name} が無い");
    }
    assert_eq!(
        hdr(&h, "access-control-expose-headers"),
        None,
        "プリフライトに Expose-Headers を出さない"
    );
    assert_eq!(
        hdr(&h, "access-control-allow-credentials"),
        None,
        "プリフライトに Allow-Credentials を出さない"
    );

    let (s, h, _) = send(&a, get("/v1/models", Some(LOOPBACK))).await;
    assert_eq!(s, StatusCode::OK);
    assert!(hdr(&h, "access-control-expose-headers").is_some());
    for name in [
        "access-control-allow-methods",
        "access-control-allow-headers",
        "access-control-max-age",
    ] {
        assert_eq!(
            hdr(&h, name),
            None,
            "実リクエストにプリフライト専用ヘッダ {name} を出さない"
        );
    }
    assert_eq!(
        hdr(&h, "access-control-allow-credentials"),
        None,
        "実リクエストに Allow-Credentials を出さない"
    );
}

#[tokio::test]
async fn disallowed_origin_gets_no_access_control_headers_on_any_response_class() {
    let a = app();
    let cases: [(&str, &str, StatusCode); 7] = [
        ("GET", "/health", StatusCode::OK),
        ("GET", "/metrics", StatusCode::OK),
        ("GET", "/v1/models", StatusCode::OK),
        ("GET", "/api/tags", StatusCode::OK),
        ("GET", "/no-such-route", StatusCode::NOT_FOUND),
        ("DELETE", "/v1/models", StatusCode::METHOD_NOT_ALLOWED),
        ("POST", "/health", StatusCode::METHOD_NOT_ALLOWED),
    ];
    for (method, path, expected) in cases {
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header("origin", FOREIGN)
            .body(Body::empty())
            .unwrap();
        let (s, h, _) = send(&a, req).await;
        assert_eq!(s, expected, "{method} {path}");
        assert_no_cors_at_all(&h, &format!("{method} {path}"));
    }

    // プリフライトも不許可なら Access-Control-* ゼロ。
    let (s, h, body) = send(&a, preflight("/v1/messages", FOREIGN, "POST", None)).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    assert!(body.is_empty());
    assert_no_cors_at_all(&h, "preflight foreign");
}
