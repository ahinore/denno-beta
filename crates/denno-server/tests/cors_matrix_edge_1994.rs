//! task 1994: CORS のプリフライト・オリジン許可一覧・禁止メソッドの
//! エッジケースを 4 プロトコル (OpenAI / Anthropic / Ollama / 運用) の
//! 経路横断で固定する契約テスト。
//!
//! task 916 (`cors_916.rs`) が主経路、task 1094 (`cors_edge_1094.rs`) が
//! 正規化・見せかけドメイン・封筒のキー集合を固定している。本ファイルは
//! 重複を避けて次を追加で検査する。
//!
//! - 許可 / 不許可オリジンのプリフライトが、互換 API と運用エンドポイントの
//!   どれに対しても同じ規則で 204 になること (ルーティングより手前で完結)。
//! - ワイルドカード (`*`) と明示カンマ一覧の差 (echo か `*` か、`Vary` の有無)。
//! - `Access-Control-Request-Headers` の `authorization` / `x-api-key` /
//!   `anthropic-version` / `x-request-id` をそのまま返すこと。指定が無い
//!   プリフライトでは既定の許可ヘッダ集合が返ること。
//! - `Access-Control-Request-Method` が許可メソッド外 (DELETE / PUT / PATCH)
//!   でも 204 のまま、`Allow-Methods` に混ぜないこと (禁止メソッドの境界)。
//! - 非 OPTIONS 応答が `Vary: Origin` を重複させず、プリフライト専用ヘッダ
//!   (`Allow-Methods` / `Allow-Headers` / `Max-Age`) を漏らさないこと。
//! - 405 (禁止メソッド) にも CORS ヘッダが掛かること。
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
use serde_json::{json, Value};
use tower::ServiceExt;

const LOOPBACK: &str = "http://localhost:5173";
const FOREIGN: &str = "https://evil.example";

/// 4 プロトコルの経路 + 運用エンドポイント。プリフライトはルーティング前に
/// 完結するため、GET 専用の経路にも POST のプリフライトを投げてよい。
const MATRIX: &[(&str, &str)] = &[
    // OpenAI 互換
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("GET", "/v1/models"),
    // Anthropic 互換
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
    // Ollama 互換
    ("POST", "/api/chat"),
    ("POST", "/api/generate"),
    ("GET", "/api/tags"),
    ("GET", "/api/version"),
    // 運用
    ("GET", "/health"),
    ("GET", "/ready"),
    ("GET", "/metrics"),
    ("GET", "/v1/cache/stats"),
];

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

fn simple(method: &str, uri: &str, origin: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some(o) = origin {
        b = b.header("origin", o);
    }
    b.body(Body::empty()).unwrap()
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

fn post_json(uri: &str, body: &Value, origin: Option<&str>) -> Request<Body> {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    if let Some(o) = origin {
        b = b.header("origin", o);
    }
    b.body(Body::from(body.to_string())).unwrap()
}

/// プリフライト応答の共通形 (204 / 空ボディ / 許可メソッド / Max-Age)。
fn assert_preflight_core(status: StatusCode, headers: &HeaderMap, body: &str) {
    assert_eq!(status, StatusCode::NO_CONTENT, "プリフライトは 204");
    assert!(body.is_empty(), "プリフライトにボディは無い");
    assert_eq!(
        hdr(headers, "access-control-allow-methods").as_deref(),
        Some("GET, POST, OPTIONS"),
        "許可メソッドは固定"
    );
    assert_eq!(
        hdr(headers, "access-control-max-age").as_deref(),
        Some("86400")
    );
}

// ---------- プリフライト: 経路横断の許可オリジン ----------

#[tokio::test]
async fn preflight_allows_loopback_across_every_protocol_endpoint() {
    let a = app();
    for (method, path) in MATRIX {
        let (s, h, body) = send(&a, preflight(path, LOOPBACK, method, None)).await;
        assert_preflight_core(s, &h, &body);
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(LOOPBACK),
            "{method} {path}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{path}");
        assert_eq!(hdr_count(&h, "vary"), 1, "Vary は 1 本だけ: {path}");
        // 通常応答用の Expose-Headers はプリフライトには出さない。
        assert_eq!(hdr(&h, "access-control-expose-headers"), None, "{path}");
    }
}

#[tokio::test]
async fn preflight_rejects_foreign_origin_across_every_endpoint() {
    let a = app();
    for (method, path) in MATRIX {
        let (s, h, body) = send(&a, preflight(path, FOREIGN, method, None)).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{path}");
        assert!(body.is_empty(), "{path}");
        for name in [
            "access-control-allow-origin",
            "access-control-allow-methods",
            "access-control-allow-headers",
            "access-control-max-age",
            "vary",
        ] {
            assert_eq!(hdr(&h, name), None, "{name} を出してはいけない: {path}");
        }
    }
}

#[tokio::test]
async fn preflight_without_origin_has_no_cors_headers() {
    let a = app();
    let req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/chat/completions")
        .header("access-control-request-method", "POST")
        .body(Body::empty())
        .unwrap();
    let (s, h, body) = send(&a, req).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
    assert!(body.is_empty());
    assert_eq!(hdr(&h, "access-control-allow-origin"), None);
    assert_eq!(hdr(&h, "access-control-allow-methods"), None);
    assert_eq!(hdr(&h, "vary"), None);
}

// ---------- ワイルドカード vs 明示一覧 ----------

#[tokio::test]
async fn wildcard_preflight_is_star_without_vary_across_endpoints() {
    let a = app_with(parse_cors_origin(Some("*")));
    for (method, path) in MATRIX {
        let (s, h, body) = send(&a, preflight(path, FOREIGN, method, None)).await;
        assert_preflight_core(s, &h, &body);
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some("*"),
            "{method} {path}"
        );
        assert_eq!(hdr(&h, "vary"), None, "`*` では Vary を出さない: {path}");
    }
}

#[tokio::test]
async fn explicit_allowlist_preflight_varies_and_skips_others_across_endpoints() {
    let a = app_with(parse_cors_origin(Some(
        " https://App.Example.com/ , http://localhost:5173 ",
    )));
    for (method, path) in MATRIX {
        // 一覧内 (大小 + 末尾スラッシュ違い) は生の値を echo する。
        let raw = "HTTPS://APP.EXAMPLE.COM/";
        let (s, h, body) = send(&a, preflight(path, raw, method, None)).await;
        assert_preflight_core(s, &h, &body);
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(raw),
            "{method} {path}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{path}");

        // 一覧に無いオリジンはヘッダ無しの 204。
        let (s, h, body) = send(&a, preflight(path, "https://other.example", method, None)).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{path}");
        assert!(body.is_empty(), "{path}");
        assert_eq!(hdr(&h, "access-control-allow-origin"), None, "{path}");
        assert_eq!(hdr(&h, "access-control-allow-methods"), None, "{path}");
        assert_eq!(hdr(&h, "vary"), None, "{path}");
    }
}

// ---------- Access-Control-Request-Headers ----------

#[tokio::test]
async fn custom_request_headers_are_echoed_verbatim() {
    let a = app();
    for name in [
        "authorization",
        "x-api-key",
        "anthropic-version",
        "x-request-id",
    ] {
        let (s, h, body) = send(&a, preflight("/v1/messages", LOOPBACK, "POST", Some(name))).await;
        assert_preflight_core(s, &h, &body);
        assert_eq!(
            hdr(&h, "access-control-allow-headers").as_deref(),
            Some(name),
            "要求ヘッダをそのまま返す: {name}"
        );
    }
}

#[tokio::test]
async fn combined_request_headers_are_echoed_in_requested_order() {
    let a = app();
    let requested = "authorization, x-api-key, anthropic-version, x-request-id";
    let (s, h, body) = send(
        &a,
        preflight("/v1/messages", LOOPBACK, "POST", Some(requested)),
    )
    .await;
    assert_preflight_core(s, &h, &body);
    assert_eq!(
        hdr(&h, "access-control-allow-headers").as_deref(),
        Some(requested),
        "カンマ区切りは順序も保つ"
    );
}

#[tokio::test]
async fn preflight_without_request_headers_uses_default_allow_set() {
    let a = app();
    let (s, h, body) = send(&a, preflight("/v1/messages", LOOPBACK, "POST", None)).await;
    assert_preflight_core(s, &h, &body);
    let allow = hdr(&h, "access-control-allow-headers").unwrap_or_default();
    for name in [
        "content-type",
        "authorization",
        "x-api-key",
        "anthropic-version",
        "x-request-id",
    ] {
        assert!(
            allow.contains(name),
            "既定の許可ヘッダに {name} が無い: {allow}"
        );
    }
}

// ---------- 禁止メソッドの境界 ----------

#[tokio::test]
async fn preflight_for_forbidden_methods_never_advertises_them() {
    let a = app();
    for method in ["DELETE", "PUT", "PATCH", "HEAD"] {
        let (s, h, body) = send(&a, preflight("/v1/models", LOOPBACK, method, None)).await;
        assert_eq!(
            s,
            StatusCode::NO_CONTENT,
            "プリフライト自体は 204: {method}"
        );
        assert!(body.is_empty(), "{method}");
        let allow = hdr(&h, "access-control-allow-methods").unwrap_or_default();
        assert_eq!(allow, "GET, POST, OPTIONS", "{method}");
        assert!(
            !allow.contains(method),
            "禁止メソッドを Allow-Methods に載せない: {method} / {allow}"
        );
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(LOOPBACK),
            "{method}"
        );
    }
}

#[tokio::test]
async fn forbidden_method_on_ops_and_compat_paths_carries_cors_headers() {
    let a = app();
    for (method, path) in [
        ("POST", "/health"),
        ("DELETE", "/metrics"),
        ("POST", "/api/tags"),
        ("DELETE", "/v1/models"),
        ("PUT", "/v1/chat/completions"),
    ] {
        let (s, h, body) = send(&a, simple(method, path, Some(LOOPBACK))).await;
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
            Some(LOOPBACK),
            "405 にも CORS が掛かる: {method} {path}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{path}");
    }
}

// ---------- 非 OPTIONS 応答のヘッダ衛生 ----------

#[tokio::test]
async fn non_options_responses_keep_origin_and_vary_clean_across_endpoints() {
    let a = app();
    for (method, path) in MATRIX {
        // 読み取り経路だけを実際に叩く (POST は生成テストで別途確認)。
        if *method != "GET" {
            continue;
        }
        let (s, h, _) = send(&a, simple("GET", path, Some(LOOPBACK))).await;
        assert_eq!(s, StatusCode::OK, "{path}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(LOOPBACK),
            "{path}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{path}");
        assert_eq!(hdr_count(&h, "vary"), 1, "Vary を重複させない: {path}");
        let expose = hdr(&h, "access-control-expose-headers").unwrap_or_default();
        for name in ["x-request-id", "x-denno-ttft-ms", "x-denno-decode-tps"] {
            assert!(expose.contains(name), "expose に {name} が無い: {path}");
        }
        // プリフライト専用ヘッダを通常応答に漏らさない。
        assert_eq!(hdr(&h, "access-control-allow-methods"), None, "{path}");
        assert_eq!(hdr(&h, "access-control-allow-headers"), None, "{path}");
        assert_eq!(hdr(&h, "access-control-max-age"), None, "{path}");
    }
}

#[tokio::test]
async fn non_options_foreign_origin_gets_no_cors_headers_across_endpoints() {
    let a = app();
    for (method, path) in MATRIX {
        if *method != "GET" {
            continue;
        }
        let (s, h, _) = send(&a, simple("GET", path, Some(FOREIGN))).await;
        assert_eq!(s, StatusCode::OK, "{path}");
        for name in [
            "access-control-allow-origin",
            "access-control-expose-headers",
            "vary",
        ] {
            assert_eq!(hdr(&h, name), None, "{name} を出してはいけない: {path}");
        }
    }
}

#[tokio::test]
async fn wildcard_non_options_sets_star_without_vary() {
    let a = app_with(parse_cors_origin(Some("*")));
    let (s, h, _) = send(&a, simple("GET", "/v1/models", Some(FOREIGN))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(hdr(&h, "access-control-allow-origin").as_deref(), Some("*"));
    assert_eq!(hdr(&h, "vary"), None);
    let expose = hdr(&h, "access-control-expose-headers").unwrap_or_default();
    assert!(expose.contains("x-request-id"), "expose = {expose}");
}

#[tokio::test]
async fn explicit_allowlist_non_options_echoes_listed_origin_only() {
    let a = app_with(parse_cors_origin(Some("https://app.example.com")));
    let (s, h, _) = send(
        &a,
        simple("GET", "/api/tags", Some("HTTPS://APP.EXAMPLE.COM/")),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        hdr(&h, "access-control-allow-origin").as_deref(),
        Some("HTTPS://APP.EXAMPLE.COM/")
    );
    assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"));

    let (s, h, _) = send(&a, simple("GET", "/api/tags", Some(LOOPBACK))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(hdr(&h, "access-control-allow-origin"), None);
    assert_eq!(hdr(&h, "vary"), None);
}

// ---------- 生成経路 (非 OPTIONS POST) でも同じヘッダ ----------

#[tokio::test]
async fn generation_posts_carry_cors_headers_across_protocols() {
    let a = app();
    let anthropic = json!({
        "model": "denno-test",
        "max_tokens": 2,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let openai = json!({
        "model": "denno-test",
        "max_tokens": 2,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let ollama_chat = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "stream": false,
        "options": {"num_predict": 2},
    });
    let ollama_generate = json!({
        "model": "denno-test",
        "prompt": "t0",
        "stream": false,
        "options": {"num_predict": 2},
    });

    for (path, body) in [
        ("/v1/messages", &anthropic),
        ("/v1/chat/completions", &openai),
        ("/api/chat", &ollama_chat),
        ("/api/generate", &ollama_generate),
    ] {
        let (s, h, resp) = send(&a, post_json(path, body, Some(LOOPBACK))).await;
        assert_eq!(s, StatusCode::OK, "{path}: {resp}");
        assert_eq!(
            hdr(&h, "access-control-allow-origin").as_deref(),
            Some(LOOPBACK),
            "{path}"
        );
        assert_eq!(hdr(&h, "vary").as_deref(), Some("Origin"), "{path}");
        assert_eq!(hdr_count(&h, "vary"), 1, "{path}");
        let expose = hdr(&h, "access-control-expose-headers").unwrap_or_default();
        assert!(expose.contains("x-request-id"), "{path}: {expose}");
        assert_eq!(hdr(&h, "access-control-allow-methods"), None, "{path}");
        assert_eq!(hdr(&h, "access-control-max-age"), None, "{path}");
    }
}
