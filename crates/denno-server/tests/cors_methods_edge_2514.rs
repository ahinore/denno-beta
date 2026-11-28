//! task 2514: CORS の許可 / 不許可オリジン、ワイルドカード、ループバック既定、
//! および `Vary: Origin` の不変条件を固定する契約テスト。
//!
//! 既存の `cors_916.rs` / `cors_edge_1094.rs` / `cors_matrix_edge_1994.rs` が
//! 主経路・正規化・経路横断の行列を押さえている。本ファイルは重複を避けて
//! 次を追加で検査する。
//!
//! - 既定設定が許可するループバック表記の全バリエーション
//!   (`localhost` / `127.0.0.1` / `[::1]`、http/https、任意ポート、末尾スラッシュ、
//!   大文字 scheme/host)。許可時は要求された生の Origin を echo する。
//! - 既定設定が拒否する見せかけホスト (接尾辞一致) と非 http(s) scheme。
//! - 明示許可一覧がループバック既定を無効化すること、および一覧の
//!   大小・末尾スラッシュ・空白の正規化。
//! - 明示一覧が前方一致しないこと (ポート違い・接尾辞違いは別オリジン)。
//! - ワイルドカード (`*`) が単独でも明示一覧と混在しても `*` を返し、
//!   `Vary` を出さないこと。
//! - 空 / 空白のみ / 空要素だけの設定が既定 (ループバック) に戻ること。
//! - `Vary: Origin` は許可応答でちょうど 1 本、不許可応答と `*` では 0 本。
//! - 禁止メソッドのプリフライトは 204 のまま許可メソッドを増やさず、
//!   実リクエストの 405 にも同じ CORS / `Vary` 規則が掛かること。
//!
//! 実装 (`crates/denno-server/src/`) は変更しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{parse_cors_origin, AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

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

/// 同名ヘッダの出現回数 (`Vary` の重複検出用)。
fn hdr_count(headers: &HeaderMap, name: &str) -> usize {
    headers.get_all(name).iter().count()
}

fn get(uri: &str, origin: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .header("origin", origin)
        .body(Body::empty())
        .unwrap()
}

fn method_on(method: &str, uri: &str, origin: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("origin", origin)
        .body(Body::empty())
        .unwrap()
}

fn preflight(uri: &str, origin: &str, method: &str) -> Request<Body> {
    Request::builder()
        .method("OPTIONS")
        .uri(uri)
        .header("origin", origin)
        .header("access-control-request-method", method)
        .body(Body::empty())
        .unwrap()
}

fn assert_no_cors(headers: &HeaderMap, label: &str) {
    for name in [
        "access-control-allow-origin",
        "access-control-allow-methods",
        "access-control-allow-headers",
        "access-control-max-age",
        "access-control-expose-headers",
        "vary",
    ] {
        assert_eq!(
            hdr(headers, name),
            None,
            "{name} を出してはいけない: {label}"
        );
    }
}

// ---------- 既定: ループバック許可の全表記 ----------

#[tokio::test]
async fn default_allows_every_loopback_spelling_and_echoes_raw_origin() {
    let a = app();
    let allowed = [
        "http://localhost",
        "http://localhost:5173",
        "https://localhost:8443",
        "http://127.0.0.1",
        "http://127.0.0.1:3000",
        "https://127.0.0.1:9443",
        "http://[::1]",
        "http://[::1]:8080",
        "https://[::1]:443",
        // 末尾スラッシュは比較時に落とすが、応答は生の値を echo する。
        "http://localhost:5173/",
        // scheme / host の大小は区別しない。
        "HTTP://LOCALHOST:5173",
        "HTTPS://LOCALHOST:8443/",
    ];
    for origin in allowed {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "{origin}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(origin),
            "生の Origin を echo する: {origin}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{origin}");
        assert_eq!(hdr_count(&h, "vary"), 1, "Vary は 1 本だけ: {origin}");
    }
}

#[tokio::test]
async fn default_rejects_lookalike_hosts_and_non_http_schemes() {
    let a = app();
    let rejected = [
        // 接尾辞一致による見せかけ。
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        "https://notlocalhost",
        "https://localhost.attacker.test:5173",
        // 非 http(s) scheme。
        "ftp://localhost",
        "file://localhost",
        "ws://localhost:5173",
        // ポートが数値でない / 空。
        "http://localhost:port",
        "http://localhost:",
        "http://127.0.0.1:80abc",
        "http://[::1]:x",
        // ループバック名ではないホスト。
        "http://192.0.2.10:5173",
    ];
    for origin in rejected {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "{origin}");
        assert_no_cors(&h, origin);
    }
}

#[tokio::test]
async fn default_preflight_accepts_loopback_port_variants() {
    let a = app();
    for origin in [
        "http://localhost:9999",
        "https://127.0.0.1:1",
        "http://[::1]:1234",
    ] {
        let (s, h, body) = send(&a, preflight("/v1/models", origin, "GET")).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{origin}");
        assert!(body.is_empty(), "{origin}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(origin),
            "{origin}"
        );
        assert_eq!(
            hdr(&h, "access-control-allow-methods").as_deref(),
            Some("GET, POST, OPTIONS"),
            "{origin}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{origin}");
        assert_eq!(hdr_count(&h, "vary"), 1, "{origin}");
    }
}

// ---------- 明示許可一覧 ----------

#[tokio::test]
async fn explicit_allowlist_disables_loopback_default() {
    let a = app_with(parse_cors_origin(Some("https://app.example.com")));

    let (s, h, _) = send(&a, get("/v1/models", "https://app.example.com")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        hdr(&h, "access-control-allow-origin").as_deref(),
        Some("https://app.example.com")
    );
    assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"));

    // 一覧に無いループバックは既定では許可されない。
    for origin in ["http://localhost:5173", "http://127.0.0.1:3000"] {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "{origin}");
        assert_no_cors(&h, origin);
    }
}

#[tokio::test]
async fn explicit_allowlist_normalizes_case_slash_and_spaces() {
    let a = app_with(parse_cors_origin(Some(
        "  HTTPS://App.Example.COM/ , http://localhost:3000/ , ",
    )));

    for (raw, label) in [
        ("https://app.example.com", "小文字"),
        ("HTTPS://APP.EXAMPLE.COM/", "大文字 + 末尾スラッシュ"),
        ("http://localhost:3000", "一覧内ループバック"),
        ("HTTP://LOCALHOST:3000/", "一覧内ループバック別表記"),
    ] {
        let (s, h, _) = send(&a, get("/v1/models", raw)).await;
        assert_eq!(s, StatusCode::OK, "{label}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(raw),
            "生の Origin を echo する: {label}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{label}");
        assert_eq!(hdr_count(&h, "vary"), 1, "{label}");
    }

    // 一覧に無いループバックは既定の許可に戻らない。
    let (s, h, _) = send(&a, get("/v1/models", "http://localhost:5173")).await;
    assert_eq!(s, StatusCode::OK);
    assert_no_cors(&h, "http://localhost:5173");
}

#[tokio::test]
async fn explicit_allowlist_does_not_prefix_or_port_match() {
    let a = app_with(parse_cors_origin(Some("https://app.example.com")));
    for origin in [
        "https://app.example.com.evil.example",
        "https://app.example.com:8443",
        "https://app.example.com/path",
        "http://app.example.com",
    ] {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "{origin}");
        assert_no_cors(&h, origin);
    }
}

#[tokio::test]
async fn explicit_allowlist_preflight_rejects_unlisted_origin() {
    let a = app_with(parse_cors_origin(Some("https://app.example.com")));
    for origin in ["https://other.example", FOREIGN, "http://localhost:5173"] {
        let (s, h, body) = send(&a, preflight("/v1/messages", origin, "POST")).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{origin}");
        assert!(body.is_empty(), "{origin}");
        assert_no_cors(&h, origin);
    }
}

// ---------- ワイルドカード ----------

#[tokio::test]
async fn wildcard_alone_allows_any_origin_without_vary() {
    let a = app_with(parse_cors_origin(Some("*")));
    for origin in [
        FOREIGN,
        "http://localhost:5173",
        "https://anything.test:8443",
    ] {
        let (s, h, _) = send(&a, get("/v1/models", origin)).await;
        assert_eq!(s, StatusCode::OK, "{origin}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "{origin}"
        );
        assert_eq!(hdr(&h, "vary"), None, "`*` では Vary を出さない: {origin}");

        let (s, h, body) = send(&a, preflight("/v1/models", origin, "GET")).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{origin}");
        assert!(body.is_empty(), "{origin}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "{origin}"
        );
        assert_eq!(hdr(&h, "vary"), None, "{origin}");
    }
}

#[tokio::test]
async fn wildcard_mixed_with_explicit_list_still_returns_star() {
    for raw in [
        "https://app.example.com, *",
        "*, https://app.example.com",
        " , * , ",
    ] {
        let cfg = parse_cors_origin(Some(raw));
        assert!(cfg.allow_any, "`*` が含まれたら allow_any: {raw:?}");
        let a = app_with(cfg);
        let (s, h, _) = send(&a, get("/v1/models", FOREIGN)).await;
        assert_eq!(s, StatusCode::OK, "{raw:?}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "{raw:?}"
        );
        assert_eq!(hdr(&h, "vary"), None, "{raw:?}");
    }
}

// ---------- 空設定は既定に戻る ----------

#[tokio::test]
async fn empty_configs_fall_back_to_loopback_default() {
    for raw in [None, Some(""), Some("   "), Some(", ,"), Some(" , ")] {
        let cfg = parse_cors_origin(raw);
        assert_eq!(cfg, CorsConfig::default(), "既定に戻る: {raw:?}");
        assert!(cfg.allows("http://localhost:5173"), "{raw:?}");
        assert!(cfg.allows("https://[::1]:8080"), "{raw:?}");
        assert!(!cfg.allows(FOREIGN), "{raw:?}");
    }

    let a = app_with(parse_cors_origin(Some("  ")));
    let (s, h, _) = send(&a, get("/v1/models", "http://localhost:5173")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        hdr(&h, "access-control-allow-origin").as_deref(),
        Some("http://localhost:5173")
    );
    assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"));
}

// ---------- Vary: Origin の不変条件 ----------

#[tokio::test]
async fn vary_origin_is_single_only_on_allowed_non_wildcard_responses() {
    let a = app();
    for path in ["/v1/models", "/api/tags", "/health", "/ready", "/metrics"] {
        let (s, h, _) = send(&a, get(path, "http://localhost:5173")).await;
        assert_eq!(s, StatusCode::OK, "{path}");
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{path}");
        assert_eq!(hdr_count(&h, "vary"), 1, "Vary を重複させない: {path}");

        let (s, h, _) = send(&a, get(path, FOREIGN)).await;
        assert_eq!(s, StatusCode::OK, "{path}");
        assert_eq!(hdr(&h, "vary"), None, "不許可では Vary 無し: {path}");
    }

    let wildcard = app_with(parse_cors_origin(Some("*")));
    let (s, h, _) = send(&wildcard, get("/v1/models", FOREIGN)).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(hdr(&h, "vary"), None, "`*` では Vary 無し");
}

// ---------- 405 とのパリティ ----------

#[tokio::test]
async fn preflight_for_forbidden_methods_keeps_fixed_allow_methods() {
    let a = app();
    for method in ["DELETE", "PUT", "PATCH", "HEAD"] {
        let (s, h, body) = send(&a, preflight("/v1/models", "http://localhost:5173", method)).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{method}");
        assert!(body.is_empty(), "{method}");
        assert_eq!(
            hdr(&h, "access-control-allow-methods").as_deref(),
            Some("GET, POST, OPTIONS"),
            "禁止メソッドを載せない: {method}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{method}");
        assert_eq!(hdr_count(&h, "vary"), 1, "{method}");
    }
}

#[tokio::test]
async fn method_not_allowed_gets_cors_headers_for_allowed_origin() {
    let a = app();
    for (method, path) in [
        ("DELETE", "/v1/models"),
        ("PUT", "/v1/chat/completions"),
        ("POST", "/health"),
        ("DELETE", "/metrics"),
        ("PATCH", "/api/tags"),
    ] {
        let (s, h, body) = send(&a, method_on(method, path, "http://localhost:5173")).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
        assert_eq!(
            hdr(&h, "content-type").as_deref(),
            Some("application/json"),
            "{method} {path}"
        );
        let v: Value = serde_json::from_str(&body).expect("405 は JSON");
        assert_eq!(v["error"]["code"], "method_not_allowed", "{method} {path}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("http://localhost:5173"),
            "405 にも CORS が掛かる: {method} {path}"
        );
        assert_eq!(
            hdr(&h, "vary").as_deref(),
            Some("Origin"),
            "{method} {path}"
        );
        assert_eq!(hdr_count(&h, "vary"), 1, "{method} {path}");
        // プリフライト専用ヘッダは 405 に漏らさない。
        assert_eq!(
            hdr(&h, "access-control-allow-methods"),
            None,
            "{method} {path}"
        );
        assert_eq!(hdr(&h, "access-control-max-age"), None, "{method} {path}");
    }
}

#[tokio::test]
async fn method_not_allowed_has_no_cors_for_disallowed_origin() {
    let a = app();
    for (method, path) in [("DELETE", "/v1/models"), ("PUT", "/v1/chat/completions")] {
        let (s, h, body) = send(&a, method_on(method, path, FOREIGN)).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
        let v: Value = serde_json::from_str(&body).expect("405 は JSON");
        assert_eq!(v["error"]["code"], "method_not_allowed", "{method} {path}");
        assert_no_cors(&h, &format!("{method} {path}"));
    }
}

#[tokio::test]
async fn method_not_allowed_with_wildcard_gets_star_without_vary() {
    let a = app_with(parse_cors_origin(Some("*")));
    let (s, h, _) = send(&a, method_on("DELETE", "/metrics", FOREIGN)).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdr(&h, "access-control-allow-origin").as_deref(), Some("*"));
    assert_eq!(hdr(&h, "vary"), None, "`*` では Vary 無し");
}
