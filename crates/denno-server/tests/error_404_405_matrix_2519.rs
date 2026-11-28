//! task 2519: 未知ルート 404 と未対応メソッド 405 の封筒 / ヘッダ行列。
//!
//! 既存の `cors_916.rs` / `middleware_edge_1454.rs` / `openai_routes_audit_1676.rs`
//! / `ops_models_edge_2004.rs` が個別の経路と CORS 連携を押さえている。本ファイルは
//! 重複を避けて「経路の形」と「メソッドの形」の行列を固定する:
//!
//! - 未知パスの掃引: 先頭 / 中間 / 末尾の空セグメント (二重スラッシュ)、
//!   大文字小文字、深いパス、既知経路の 1 セグメント違い。すべて 404
//!   `unknown_route` で、message は `Unknown route: METHOD path`。
//! - 404 / 405 の封筒は OpenAI 形式の 4 キー
//!   (`message` / `type` / `param` / `code`) を過不足なく持つ。
//! - クエリ文字列は 404 / 405 のどちらの message にも載せない
//!   (値だけでなく `?` 以降そのものを反響しない)。
//! - 既知経路への誤メソッドは 405 `method_not_allowed` で、
//!   message は `Method METHOD not allowed for path`。経路の完全一致が先。
//! - 未知経路はメソッドが何であれ 404 が勝つ (405 に昇格しない)。
//! - 404 / 405 共通のヘッダ: `content-type: application/json`、
//!   `x-content-type-options: nosniff`、`x-request-id` が付く。
//!
//! 実装 (`crates/denno-server/src/`) は変更しない。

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

async fn send(app: &Router, method: &str, uri: &str) -> (StatusCode, HeaderMap, String) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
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

/// 404 / 405 の共通ヘッダと封筒の形。`error` は 4 キーちょうど。
fn assert_error_envelope(
    status: StatusCode,
    headers: &HeaderMap,
    body: &str,
    want_status: StatusCode,
    want_code: &str,
    ctx: &str,
) -> Value {
    assert_eq!(status, want_status, "{ctx}: status");
    assert_eq!(
        hdr(headers, "content-type").as_deref(),
        Some("application/json"),
        "{ctx}: エラー封筒の content-type"
    );
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{ctx}: nosniff"
    );
    let rid = hdr(headers, "x-request-id").unwrap_or_else(|| panic!("{ctx}: x-request-id が無い"));
    assert!(!rid.is_empty(), "{ctx}: x-request-id が空");

    let v: Value = serde_json::from_str(body).unwrap_or_else(|e| {
        panic!("{ctx}: JSON でない ({e}): {body}");
    });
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
    assert_eq!(err["code"], want_code, "{ctx}: code");
    v
}

fn assert_unknown_route(
    status: StatusCode,
    headers: &HeaderMap,
    body: &str,
    method: &str,
    path: &str,
    ctx: &str,
) -> Value {
    let v = assert_error_envelope(
        status,
        headers,
        body,
        StatusCode::NOT_FOUND,
        "unknown_route",
        ctx,
    );
    assert_eq!(
        v["error"]["message"],
        format!("Unknown route: {method} {path}"),
        "{ctx}: 404 の message"
    );
    v
}

fn assert_method_not_allowed(
    status: StatusCode,
    headers: &HeaderMap,
    body: &str,
    method: &str,
    path: &str,
    ctx: &str,
) -> Value {
    let v = assert_error_envelope(
        status,
        headers,
        body,
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        ctx,
    );
    assert_eq!(
        v["error"]["message"],
        format!("Method {method} not allowed for {path}"),
        "{ctx}: 405 の message"
    );
    v
}

// ---------- 未知パスの掃引 ----------

#[tokio::test]
async fn unknown_path_sweep_is_404_unknown_route() {
    let a = app();
    let paths = [
        "/",
        "/nope",
        "/nope/deeper",
        "/v1",
        "/v1/nope",
        "/v1/nope/deeper",
        // 大文字小文字は別経路 (完全一致)。
        "/V1/models",
        "/v1/MODELS",
        // 既知経路の 1 セグメント違い / 接尾辞違い。
        "/v1/modelsx",
        "/v1/models/denno-test/extra",
        "/v1/chat",
        "/v1/chat/completions/extra",
        "/v2/models",
        "/api/nope",
        "/api/tags/extra",
        "/health/extra",
        "/metrics/extra",
    ];
    for path in paths {
        for method in ["GET", "POST", "PUT", "DELETE"] {
            let (s, h, b) = send(&a, method, path).await;
            assert_unknown_route(s, &h, &b, method, path, &format!("{method} {path}"));
        }
    }
}

#[tokio::test]
async fn trailing_slash_on_known_path_is_404_not_405() {
    let a = app();
    for (method, path) in [
        ("GET", "/v1/models/"),
        ("POST", "/v1/messages/"),
        ("POST", "/v1/chat/completions/"),
        ("GET", "/health/"),
        ("GET", "/metrics/"),
        ("GET", "/api/tags/"),
    ] {
        let (s, h, b) = send(&a, method, path).await;
        assert_unknown_route(s, &h, &b, method, path, &format!("{method} {path}"));
        assert_ne!(s, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
    }
}

#[tokio::test]
async fn double_slash_paths_are_not_normalized() {
    let a = app();
    // 空セグメントはルータの経路一致を崩す。正規化せず、生の path を
    // message に載せた 404 のままにする (既知経路へ化けない)。
    let paths = [
        "//v1/models",
        "/v1//models",
        "/v1/models//",
        "/v1/models///",
        "/v1//chat//completions",
        "/v1/messages//count_tokens",
        "/api//tags",
        "/health//",
    ];
    for path in paths {
        let (s, h, b) = send(&a, "GET", path).await;
        assert_unknown_route(s, &h, &b, "GET", path, path);
        assert_ne!(s, StatusCode::OK, "{path}");
    }
}

// ---------- クエリは反響しない ----------

#[tokio::test]
async fn query_strings_never_leak_into_404_message() {
    let a = app();
    let cases = [
        ("/v1/nope?token=TOKEN_CANARY_2519", "/v1/nope"),
        ("/nope?a=1&b=2", "/nope"),
        ("/v1/ghost?api_key=sk-live-CANARY2519", "/v1/ghost"),
        ("/v1//models?debug=1", "/v1//models"),
        ("/?x=1", "/"),
        (
            "/v1/nope?next=%2Fv1%2Fmodels&q=%E6%97%A5%E6%9C%AC",
            "/v1/nope",
        ),
    ];
    for (uri, path) in cases {
        let (s, h, b) = send(&a, "GET", uri).await;
        assert_unknown_route(s, &h, &b, "GET", path, uri);
        for canary in [
            "TOKEN_CANARY_2519",
            "api_key",
            "sk-live",
            "CANARY2519",
            "debug=1",
            "next=",
            "%2Fv1%2Fmodels",
            "%E6%97%A5%E6%9C%AC",
            "a=1",
        ] {
            assert!(
                !b.contains(canary),
                "{uri}: 404 の本文がクエリを反響している ({canary}): {b}"
            );
        }
        assert!(!b.contains('?'), "{uri}: 本文に `?` が残る: {b}");
    }
}

#[tokio::test]
async fn query_strings_never_leak_into_405_message() {
    let a = app();
    let cases = [
        (
            "DELETE",
            "/v1/models?api_key=sk-live-CANARY2519",
            "/v1/models",
        ),
        ("POST", "/health?probe=TOKEN_CANARY_2519", "/health"),
        ("GET", "/v1/messages?trace=1&x=2", "/v1/messages"),
        ("PUT", "/api/tags?q=%E6%97%A5%E6%9C%AC", "/api/tags"),
    ];
    for (method, uri, path) in cases {
        let (s, h, b) = send(&a, method, uri).await;
        assert_method_not_allowed(s, &h, &b, method, path, uri);
        for canary in [
            "TOKEN_CANARY_2519",
            "api_key",
            "sk-live",
            "CANARY2519",
            "probe=",
            "trace=1",
            "%E6%97%A5%E6%9C%AC",
        ] {
            assert!(
                !b.contains(canary),
                "{method} {uri}: 405 の本文がクエリを反響している ({canary}): {b}"
            );
        }
        assert!(!b.contains('?'), "{method} {uri}: 本文に `?` が残る: {b}");
    }
}

// ---------- 既知経路への誤メソッド ----------

#[tokio::test]
async fn wrong_method_matrix_is_405_method_not_allowed() {
    let a = app();
    // (経路, その経路が受けるメソッド, 405 になるメソッド)
    let cases: &[(&str, &[&str], &[&str])] = &[
        ("/health", &["GET"], &["POST", "PUT", "PATCH", "DELETE"]),
        ("/metrics", &["GET"], &["POST", "PUT", "DELETE"]),
        ("/ready", &["GET"], &["POST", "PUT", "DELETE"]),
        ("/v1/models", &["GET"], &["POST", "PUT", "PATCH", "DELETE"]),
        ("/api/tags", &["GET"], &["POST", "PUT", "DELETE"]),
        ("/api/version", &["GET"], &["POST", "DELETE"]),
        (
            "/v1/messages",
            &["POST"],
            &["GET", "PUT", "PATCH", "DELETE"],
        ),
        ("/v1/chat/completions", &["POST"], &["GET", "PUT", "DELETE"]),
        ("/v1/completions", &["POST"], &["GET", "PUT", "DELETE"]),
        ("/api/chat", &["POST"], &["GET", "PUT", "DELETE"]),
        ("/api/generate", &["POST"], &["GET", "PUT", "DELETE"]),
        (
            "/v1/messages/count_tokens",
            &["POST"],
            &["GET", "PUT", "DELETE"],
        ),
    ];
    for (path, allowed, wrong) in cases {
        for method in *allowed {
            let (s, _, _) = send(&a, method, path).await;
            assert_ne!(
                s,
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {path} は許可メソッドのはず"
            );
        }
        for method in *wrong {
            let (s, h, b) = send(&a, method, path).await;
            assert_method_not_allowed(s, &h, &b, method, path, &format!("{method} {path}"));
        }
    }
}

#[tokio::test]
async fn head_is_405_only_where_get_is_not_registered() {
    let a = app();
    // GET 経路は HEAD を暗黙に受ける (405 にしない)。
    for path in ["/health", "/metrics", "/v1/models", "/api/tags"] {
        let (s, _, _) = send(&a, "HEAD", path).await;
        assert_ne!(s, StatusCode::METHOD_NOT_ALLOWED, "HEAD {path}");
    }
    // POST 専用経路の HEAD は 405。
    for path in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        let (s, h, b) = send(&a, "HEAD", path).await;
        assert_method_not_allowed(s, &h, &b, "HEAD", path, &format!("HEAD {path}"));
    }
}

#[tokio::test]
async fn options_without_preflight_header_is_405_on_known_routes() {
    let a = app();
    // Access-Control-Request-Method が無い OPTIONS はプリフライトではなく
    // 通常リクエストとしてルーティングされ、405 の封筒になる。
    for path in ["/health", "/v1/models", "/v1/messages", "/api/tags"] {
        let (s, h, b) = send(&a, "OPTIONS", path).await;
        assert_method_not_allowed(s, &h, &b, "OPTIONS", path, path);
    }
}

// ---------- 404 と 405 の優先順位 ----------

#[tokio::test]
async fn unknown_path_beats_wrong_method() {
    let a = app();
    // 経路が無ければ、メソッドの可否より先に 404。405 には昇格しない。
    for (method, path) in [
        ("DELETE", "/v1/nope"),
        ("PUT", "/v2/chat/completions"),
        ("PATCH", "/nope"),
        ("OPTIONS", "/v1/nope"),
        ("TRACE", "/nope"),
    ] {
        let (s, h, b) = send(&a, method, path).await;
        assert_unknown_route(s, &h, &b, method, path, &format!("{method} {path}"));
    }
}
