//! task 3144: 登録済み全ルート × 全 HTTP メソッドの行列。
//!
//! `crates/denno-server/src/lib.rs` の `router()` が登録する全 18 経路
//! (`/health` 〜 `/v1/telemetry/ws`、`cache_admin_router` / `ollama::admin_router`
//! のサブルータを含む) について、GET / POST / PUT / PATCH / DELETE / HEAD /
//! OPTIONS の 7 メソッドを総当たりし、次を固定する:
//!
//! - 許可メソッドは登録どおりの成功ステータス (200、WS の GET だけは
//!   アップグレード無しの 400)。POST は最小の正しい JSON を送る。
//! - 未対応メソッドは 405 `method_not_allowed` の JSON 封筒で、`Allow`
//!   ヘッダがその経路の登録メソッドと一致する (`GET` 経路は暗黙の
//!   `GET,HEAD`、POST 専用は `POST`、DELETE 専用は `DELETE`、WebSocket の
//!   HEAD は `GET`)。`Allow` は成功応答には付けない。
//! - OPTIONS はプリフライトヘッダ (`Access-Control-Request-Method`) が
//!   無ければ通常リクエストとして 405。付いていれば経路の登録有無に
//!   かかわらず 204 で、`Access-Control-Allow-Methods` は固定の
//!   `GET, POST, OPTIONS` のまま (DELETE 専用経路でも増えない)。
//! - 405 / 404 には許可オリジンの CORS ヘッダ (`Allow-Origin` echo と
//!   `Vary: Origin` 1 本) が付き、プリフライト専用ヘッダ
//!   (`Allow-Methods` / `Max-Age`) は漏れない。
//! - 未知経路はメソッドに依らず 404 `unknown_route` で、`Allow` を付けない。
//! - どの組み合わせでもハンドラは panic しない (テストが完走することで担保)。
//!
//! 既存の `error_404_405_matrix_2519.rs` / `cors_methods_edge_2514.rs` は
//! 経路の形・CORS の許可判定を個別に押さえている。本ファイルは
//! 「登録ルート × 7 メソッド」の全組み合わせと `Allow` の一致を主眼にする。
//!
//! task 3144 で見つけた実バグ: `GET /v1/telemetry/ws` は `get()` が HEAD を
//! 暗黙に受けるが、`WebSocketUpgrade` 抽出器が HEAD を 405 で弾くため
//! `method_not_allowed_fallback` を通らず、`Allow` ヘッダも JSON 封筒も
//! 付かなかった。`telemetry_ws` が抽出前に HEAD を判定し、ルータの他メソッドと
//! 同じ 405 (`Allow: GET,HEAD`) を返すよう修正した。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const ORIGIN: &str = "http://localhost:5173";
const METHODS: [&str; 7] = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"];

const MSG_BODY: &str =
    r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
const COUNT_BODY: &str =
    r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}]}"#;
const COMPLETION_BODY: &str = r#"{"model":"denno-test","prompt":"hi","max_tokens":1}"#;
const OLLAMA_CHAT_BODY: &str =
    r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
const OLLAMA_GENERATE_BODY: &str =
    r#"{"model":"denno-test","prompt":"hi","stream":false}"#;
const SHOW_BODY: &str = r#"{"model":"denno-test"}"#;

/// 1 経路ぶんの期待値。
struct Route {
    path: &'static str,
    /// ルータに登録されたメソッド (`get()` の暗黙 HEAD は含めない)。
    allowed: &'static [&'static str],
    /// 405 の `Allow` ヘッダ (axum の表記。カンマの後に空白を入れない)。
    allow: &'static str,
    /// 許可メソッドへ送るボディ (空なら送らない)。
    body: &'static str,
    /// 許可メソッドの成功ステータス。
    ok: u16,
    /// 成功応答の content-type に含まれるべき文字列。
    ok_content_type: &'static str,
    /// HEAD の期待 (GET 経路は 200、それ以外は 405)。
    head_ok: bool,
}

const ROUTES: &[Route] = &[
    Route { path: "/health", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/metrics", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "text/plain", head_ok: true },
    Route { path: "/ready", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/v1/models", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/v1/models/denno-test", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/v1/cache/stats", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/api/tags", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/api/version", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    Route { path: "/api/ps", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 200, ok_content_type: "application/json", head_ok: true },
    // アップグレードヘッダ無しの GET は 400 (text/plain)。HEAD は 405。
    Route { path: "/v1/telemetry/ws", allowed: &["GET"], allow: "GET,HEAD", body: "", ok: 400, ok_content_type: "text/plain", head_ok: false },
    Route { path: "/v1/messages", allowed: &["POST"], allow: "POST", body: MSG_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/v1/messages/count_tokens", allowed: &["POST"], allow: "POST", body: COUNT_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/v1/chat/completions", allowed: &["POST"], allow: "POST", body: MSG_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/v1/completions", allowed: &["POST"], allow: "POST", body: COMPLETION_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/api/chat", allowed: &["POST"], allow: "POST", body: OLLAMA_CHAT_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/api/generate", allowed: &["POST"], allow: "POST", body: OLLAMA_GENERATE_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/api/show", allowed: &["POST"], allow: "POST", body: SHOW_BODY, ok: 200, ok_content_type: "application/json", head_ok: false },
    Route { path: "/v1/cache", allowed: &["DELETE"], allow: "DELETE", body: "", ok: 200, ok_content_type: "application/json", head_ok: false },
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

struct Sent {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
}

async fn send(app: &Router, method: &str, uri: &str, body: &str) -> Sent {
    let mut b = Request::builder()
        .method(method)
        .uri(uri)
        .header("origin", ORIGIN);
    if !body.is_empty() {
        b = b.header("content-type", "application/json");
    }
    let req = b.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Sent {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

/// プリフライト (`OPTIONS` + `Access-Control-Request-Method`) を送る。
async fn preflight(app: &Router, uri: &str) -> Sent {
    let req = Request::builder()
        .method("OPTIONS")
        .uri(uri)
        .header("origin", ORIGIN)
        .header("access-control-request-method", "POST")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Sent {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

fn hdr<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn hdr_count(headers: &HeaderMap, name: &str) -> usize {
    headers.get_all(name).iter().count()
}

fn json_body(body: &str, ctx: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{ctx}: JSON でない ({e}): {body}"))
}

/// 405 の封筒 / ヘッダ / `Allow` / CORS をまとめて検査する。
fn assert_method_not_allowed(sent: &Sent, method: &str, route: &Route) {
    let ctx = format!("{method} {}", route.path);
    assert_eq!(sent.status, StatusCode::METHOD_NOT_ALLOWED, "{ctx}: status");
    assert_eq!(
        hdr(&sent.headers, "allow"),
        Some(route.allow),
        "{ctx}: Allow が登録メソッドと一致しない"
    );
    assert_eq!(
        hdr(&sent.headers, "content-type"),
        Some("application/json"),
        "{ctx}: 405 の content-type"
    );
    assert_eq!(
        hdr(&sent.headers, "x-content-type-options"),
        Some("nosniff"),
        "{ctx}: nosniff"
    );
    assert!(
        hdr(&sent.headers, "x-request-id").is_some_and(|v| !v.is_empty()),
        "{ctx}: x-request-id が無い"
    );

    // HEAD の応答ボディは経路によって差がある (axum の `get()` 経由は空、
    // `method_not_allowed_fallback` 経由は封筒が残る)。RFC 上 HEAD の
    // ボディは意味を持たないので、ここでは中身を検査しない。
    if method != "HEAD" {
        let v = json_body(&sent.body, &ctx);
        let err = v["error"]
            .as_object()
            .unwrap_or_else(|| panic!("{ctx}: error がオブジェクトでない: {v}"));
        let mut keys: Vec<&str> = err.keys().map(|k| k.as_str()).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            ["code", "message", "param", "type"],
            "{ctx}: 封筒のキーが 4 つちょうどでない: {v}"
        );
        assert_eq!(err["type"], "invalid_request_error", "{ctx}: type");
        assert!(err["param"].is_null(), "{ctx}: param は null: {v}");
        assert_eq!(err["code"], "method_not_allowed", "{ctx}: code");
        assert_eq!(
            err["message"],
            format!("Method {method} not allowed for {}", route.path),
            "{ctx}: 405 の message"
        );
    }

    // 許可オリジンには CORS が掛かる。プリフライト専用ヘッダは漏らさない。
    assert_eq!(
        hdr(&sent.headers, "access-control-allow-origin"),
        Some(ORIGIN),
        "{ctx}: 405 の Allow-Origin"
    );
    assert_eq!(
        hdr(&sent.headers, "vary"),
        Some("Origin"),
        "{ctx}: 405 の Vary"
    );
    assert_eq!(hdr_count(&sent.headers, "vary"), 1, "{ctx}: Vary の重複");
    assert_eq!(
        hdr(&sent.headers, "access-control-allow-methods"),
        None,
        "{ctx}: Allow-Methods を漏らしている"
    );
    assert_eq!(
        hdr(&sent.headers, "access-control-max-age"),
        None,
        "{ctx}: Max-Age を漏らしている"
    );
}

/// 許可メソッドの成功応答 (HEAD はボディ空) を検査する。
fn assert_success(sent: &Sent, method: &str, route: &Route) {
    let ctx = format!("{method} {}", route.path);
    assert_eq!(sent.status.as_u16(), route.ok, "{ctx}: status");
    assert_eq!(
        hdr(&sent.headers, "access-control-allow-origin"),
        Some(ORIGIN),
        "{ctx}: 成功応答の Allow-Origin"
    );
    assert_eq!(
        hdr(&sent.headers, "vary"),
        Some("Origin"),
        "{ctx}: 成功応答の Vary"
    );
    let ct = hdr(&sent.headers, "content-type").unwrap_or("");
    assert!(
        ct.contains(route.ok_content_type),
        "{ctx}: content-type が {ct:?} (期待: {})",
        route.ok_content_type
    );
    if method == "HEAD" {
        assert!(sent.body.is_empty(), "{ctx}: HEAD のボディは空: {:?}", sent.body);
    } else if route.ok_content_type == "application/json" {
        json_body(&sent.body, &ctx);
    }
}

// ---------- 全ルート × 全メソッド ----------

#[tokio::test]
async fn every_route_rejects_every_unregistered_method_with_405_and_allow() {
    let a = app();
    for route in ROUTES {
        for method in METHODS {
            let is_head_ok = method == "HEAD" && route.head_ok;
            let is_registered = route.allowed.contains(&method);
            if is_registered || is_head_ok {
                continue;
            }
            // 許可オリジンを付けて CORS 規則も同時に検査する。
            let req = Request::builder()
                .method(method)
                .uri(route.path)
                .header("origin", ORIGIN)
                .body(Body::empty())
                .unwrap();
            let resp = a.clone().oneshot(req).await.unwrap();
            let status = resp.status();
            let headers = resp.headers().clone();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let sent = Sent {
                status,
                headers,
                body: String::from_utf8_lossy(&bytes).to_string(),
            };
            assert_method_not_allowed(&sent, method, route);
        }
    }
}

#[tokio::test]
async fn every_route_accepts_its_registered_methods() {
    let a = app();
    for route in ROUTES {
        for method in route.allowed {
            let sent = send(&a, method, route.path, route.body).await;
            assert_success(&sent, method, route);
            assert_eq!(
                hdr(&sent.headers, "allow"),
                None,
                "{method} {}: 成功応答に Allow を付けない",
                route.path
            );
        }
        // GET 経路の HEAD は暗黙に許可され、ボディだけが落ちる。
        if route.head_ok {
            let sent = send(&a, "HEAD", route.path, "").await;
            assert_success(&sent, "HEAD", route);
        }
    }
}

#[tokio::test]
async fn all_eighteen_registered_routes_are_covered() {
    // ルータの登録数 (lib.rs の 16 本 + cache_admin_router 2 本 ... ではなく
    // サブルータを含めた実経路 18 本) を取りこぼさないための固定。
    assert_eq!(ROUTES.len(), 18);
    let mut paths: Vec<&str> = ROUTES.iter().map(|r| r.path).collect();
    paths.sort_unstable();
    paths.dedup();
    assert_eq!(paths.len(), 18, "経路の重複");
}

// ---------- プリフライト ----------

#[tokio::test]
async fn preflight_is_204_with_fixed_allow_methods_on_every_route() {
    let a = app();
    for route in ROUTES {
        let sent = preflight(&a, route.path).await;
        let ctx = format!("OPTIONS(preflight) {}", route.path);
        assert_eq!(sent.status, StatusCode::NO_CONTENT, "{ctx}: status");
        assert!(sent.body.is_empty(), "{ctx}: 204 のボディは空");
        assert_eq!(
            hdr(&sent.headers, "access-control-allow-origin"),
            Some(ORIGIN),
            "{ctx}: Allow-Origin"
        );
        assert_eq!(
            hdr(&sent.headers, "access-control-allow-methods"),
            Some("GET, POST, OPTIONS"),
            "{ctx}: 固定の Allow-Methods (登録メソッドで増減しない)"
        );
        assert_eq!(
            hdr(&sent.headers, "access-control-allow-headers"),
            Some("content-type, x-api-key, authorization, anthropic-version, x-request-id"),
            "{ctx}: 要求ヘッダが無いときの既定 Allow-Headers"
        );
        assert!(
            hdr(&sent.headers, "access-control-max-age").is_some(),
            "{ctx}: Max-Age"
        );
        assert_eq!(hdr(&sent.headers, "vary"), Some("Origin"), "{ctx}: Vary");
        assert_eq!(hdr_count(&sent.headers, "vary"), 1, "{ctx}: Vary の重複");
    }
}

#[tokio::test]
async fn preflight_is_204_even_for_unknown_paths() {
    let a = app();
    for path in ["/nope", "/v1/nope", "/v1/models/denno-test/extra"] {
        let sent = preflight(&a, path).await;
        assert_eq!(sent.status, StatusCode::NO_CONTENT, "{path}");
        assert!(sent.body.is_empty(), "{path}");
        assert_eq!(
            hdr(&sent.headers, "access-control-allow-methods"),
            Some("GET, POST, OPTIONS"),
            "{path}"
        );
    }
}

// ---------- 未知経路 ----------

#[tokio::test]
async fn unknown_paths_are_404_for_every_method_and_never_set_allow() {
    let a = app();
    for path in ["/nope", "/v1/nope", "/api/nope", "/v1/models/denno-test/extra"] {
        for method in METHODS {
            let sent = send(&a, method, path, "").await;
            let ctx = format!("{method} {path}");
            assert_eq!(sent.status, StatusCode::NOT_FOUND, "{ctx}: status");
            assert_eq!(hdr(&sent.headers, "allow"), None, "{ctx}: 404 に Allow");
            assert_eq!(
                hdr(&sent.headers, "content-type"),
                Some("application/json"),
                "{ctx}: content-type"
            );
            let v = json_body(&sent.body, &ctx);
            assert_eq!(v["error"]["code"], "unknown_route", "{ctx}: code");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{ctx}: type");
            assert!(v["error"]["param"].is_null(), "{ctx}: param");
            assert_eq!(
                v["error"]["message"],
                format!("Unknown route: {method} {path}"),
                "{ctx}: message"
            );
        }
    }
}

// ---------- HEAD / OPTIONS の個別固定 ----------

#[tokio::test]
async fn head_on_get_routes_is_200_with_empty_body() {
    let a = app();
    for route in ROUTES.iter().filter(|r| r.head_ok) {
        let sent = send(&a, "HEAD", route.path, "").await;
        assert_eq!(sent.status, StatusCode::OK, "HEAD {}", route.path);
        assert!(sent.body.is_empty(), "HEAD {}: ボディが空でない", route.path);
        let ct = hdr(&sent.headers, "content-type").unwrap_or("");
        assert!(
            ct.contains(route.ok_content_type),
            "HEAD {}: content-type {ct:?}",
            route.path
        );
    }
}

#[tokio::test]
async fn head_on_post_and_delete_routes_is_405_with_allow() {
    let a = app();
    for route in ROUTES.iter().filter(|r| !r.head_ok) {
        let sent = send(&a, "HEAD", route.path, "").await;
        assert_method_not_allowed(&sent, "HEAD", route);
    }
}

#[tokio::test]
async fn options_without_preflight_header_is_405_with_allow() {
    let a = app();
    for route in ROUTES {
        let sent = send(&a, "OPTIONS", route.path, "").await;
        assert_method_not_allowed(&sent, "OPTIONS", route);
    }
}

// ---------- 全組み合わせで panic しないことの掃引 ----------

#[tokio::test]
async fn full_method_matrix_sweep_completes_without_panics() {
    let a = app();
    for route in ROUTES {
        for method in METHODS {
            // 未対応メソッドにもボディを付けてみる (抽出器より手前で
            // 405 になることを確認する。パースで panic しない)。
            let sent = send(&a, method, route.path, r#"{"unexpected":true}"#).await;
            assert!(
                sent.status.is_success()
                    || sent.status == StatusCode::METHOD_NOT_ALLOWED
                    || sent.status == StatusCode::BAD_REQUEST,
                "{method} {}: 想定外のステータス {}",
                route.path,
                sent.status
            );
        }
    }
}
