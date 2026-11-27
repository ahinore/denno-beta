//! task 2406: denno-server 全ルートの応答ヘッダ監査。
//!
//! `router()` が登録する全ルート (推論 / メタデータ / 管理 / テレメトリ /
//! 404 / 405 / プリフライト) に実際にリクエストを流し、応答ヘッダの衛生を
//! 横断的に固定する。個別タスクのテスト (1036 / 1746 / 2054 等) が
//! 「そのルートの期待値」を見るのに対し、ここでは **ルート集合そのもの** を
//! 検査対象にする:
//!
//! - `x-content-type-options` / `x-request-id` / `cache-control` / `vary` は
//!   各応答で高々 1 個 (重複しない)。
//! - `server` / `x-powered-by` / `x-api-key` / `authorization` /
//!   `proxy-authorization` / `set-cookie` は応答に出さない。
//! - ヘッダ名は小文字 ASCII (HTTP/2 の要件。hyper の出力を固定する)。
//! - 推論系 / `/metrics` / prefix cache 管理は `cache-control: no-store`。
//!   それ以外の経路でも `cache-control` は `no-store` 以外を名乗らない。
//! - 非ストリーミング応答の `content-length` は本文長と一致し、
//!   `transfer-encoding` と同居しない。
//! - クライアントが送った `x-api-key` / `authorization` は応答へ echo しない。
//!
//! ルート表は `src/lib.rs` / `src/ollama.rs` の `.route("...")` 行から機械的に
//! 突き合わせる。新しいルートを足してこの表を更新し忘れると
//! [`every_registered_route_is_audited`] が落ちる。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, MAX_REQUEST_ID_LEN};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const LOOPBACK_ORIGIN: &str = "http://localhost:4321";
const CACHE_STATS: &str = "/v1/cache/stats";
const CACHE_FLUSH: &str = "/v1/cache";

fn state_with(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router(state_with(None))
}

fn app_with_key(key: &str) -> Router {
    denno_server::router(state_with(Some(key)))
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

// ---------------------------------------------------------------------------
// リクエスト生成
// ---------------------------------------------------------------------------

fn req(method: &str, uri: &str, origin: bool, body: Option<Value>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if origin {
        b = b.header("origin", LOOPBACK_ORIGIN);
    }
    match body {
        Some(v) => b
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => b.body(Body::empty()).unwrap(),
    }
}

fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
    })
}

fn openai_chat_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
    })
}

fn openai_completions_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
        "prompt": "hello",
    })
}

fn ollama_chat_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
        "options": {"num_predict": 4, "temperature": 0.0},
    })
}

fn ollama_generate_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "prompt": "hello",
        "stream": stream,
        "options": {"num_predict": 4, "temperature": 0.0},
    })
}

/// 監査対象の 1 ケース。
struct Case {
    label: &'static str,
    req: Request<Body>,
    /// `cache-control: no-store` が必須か。
    no_store: bool,
    /// ボディが終わらない応答 (SSE / NDJSON)。content-length を持たない。
    streaming: bool,
}

fn cases(origin: bool) -> Vec<Case> {
    let mut v = Vec::new();
    let mut push = |label, req, no_store, streaming| {
        v.push(Case {
            label,
            req,
            no_store,
            streaming,
        });
    };

    // 運用 / メタデータ (GET)。
    push(
        "GET /health",
        req("GET", "/health", origin, None),
        false,
        false,
    );
    push(
        "GET /metrics",
        req("GET", "/metrics", origin, None),
        true,
        false,
    );
    push(
        "GET /ready",
        req("GET", "/ready", origin, None),
        false,
        false,
    );
    push(
        "GET /v1/models",
        req("GET", "/v1/models", origin, None),
        false,
        false,
    );
    push(
        "GET /v1/models/:id",
        req("GET", "/v1/models/denno-test", origin, None),
        false,
        false,
    );
    push(
        "GET /api/tags",
        req("GET", "/api/tags", origin, None),
        false,
        false,
    );
    push(
        "GET /api/version",
        req("GET", "/api/version", origin, None),
        false,
        false,
    );
    push(
        "GET /api/ps",
        req("GET", "/api/ps", origin, None),
        false,
        false,
    );
    push(
        "POST /api/show",
        req("POST", "/api/show", origin, Some(json!({"model": MODEL}))),
        false,
        false,
    );

    // prefix cache 管理。
    push(
        "GET /v1/cache/stats",
        req("GET", CACHE_STATS, origin, None),
        true,
        false,
    );
    push(
        "DELETE /v1/cache",
        req("DELETE", CACHE_FLUSH, origin, None),
        true,
        false,
    );

    // 推論 (非ストリーミング)。
    push(
        "POST /v1/messages",
        req("POST", "/v1/messages", origin, Some(anthropic_body(false))),
        true,
        false,
    );
    push(
        "POST /v1/messages/count_tokens",
        req(
            "POST",
            "/v1/messages/count_tokens",
            origin,
            Some(anthropic_body(false)),
        ),
        true,
        false,
    );
    push(
        "POST /v1/chat/completions",
        req(
            "POST",
            "/v1/chat/completions",
            origin,
            Some(openai_chat_body(false)),
        ),
        true,
        false,
    );
    push(
        "POST /v1/completions",
        req(
            "POST",
            "/v1/completions",
            origin,
            Some(openai_completions_body(false)),
        ),
        true,
        false,
    );
    push(
        "POST /api/chat",
        req("POST", "/api/chat", origin, Some(ollama_chat_body(false))),
        true,
        false,
    );
    push(
        "POST /api/generate",
        req(
            "POST",
            "/api/generate",
            origin,
            Some(ollama_generate_body(false)),
        ),
        true,
        false,
    );

    // 推論 (ストリーミング)。
    push(
        "POST /v1/messages (stream)",
        req("POST", "/v1/messages", origin, Some(anthropic_body(true))),
        true,
        true,
    );
    push(
        "POST /v1/chat/completions (stream)",
        req(
            "POST",
            "/v1/chat/completions",
            origin,
            Some(openai_chat_body(true)),
        ),
        true,
        true,
    );
    push(
        "POST /api/chat (stream)",
        req("POST", "/api/chat", origin, Some(ollama_chat_body(true))),
        true,
        true,
    );

    // テレメトリ (無効時は 503。ヘッダ衛生は同じ層が付ける)。
    push(
        "GET /v1/telemetry/ws",
        req("GET", "/v1/telemetry/ws", origin, None),
        false,
        false,
    );

    // ルータ層のエラー。
    push(
        "GET /definitely-not-a-route",
        req("GET", "/definitely-not-a-route", origin, None),
        false,
        false,
    );
    push(
        "DELETE /v1/models (405)",
        req("DELETE", "/v1/models", origin, None),
        false,
        false,
    );

    // プリフライト (204 / ボディ無し)。`origin` 無しでは CORS 層が何も付けない。
    if origin {
        let preflight = Request::builder()
            .method("OPTIONS")
            .uri("/v1/messages")
            .header("origin", LOOPBACK_ORIGIN)
            .header("access-control-request-method", "POST")
            .header("access-control-request-headers", "content-type, x-api-key")
            .body(Body::empty())
            .unwrap();
        push("OPTIONS /v1/messages (preflight)", preflight, false, false);
    }

    v
}

// ---------------------------------------------------------------------------
// 監査ロジック
// ---------------------------------------------------------------------------

/// 応答に現れてはいけないヘッダ。
const FORBIDDEN_HEADERS: &[&str] = &[
    "server",
    "x-powered-by",
    "x-api-key",
    "authorization",
    "proxy-authorization",
    "set-cookie",
];

fn count(headers: &HeaderMap, name: &str) -> usize {
    headers.get_all(name).iter().count()
}

fn one(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string()
}

/// 1 応答分のヘッダ監査。違反はラベル付きで panic する。
fn audit_headers(
    label: &str,
    no_store: bool,
    streaming: bool,
    headers: &HeaderMap,
    body_len: usize,
) {
    // ヘッダ名は小文字 ASCII。
    for name in headers.keys() {
        let n = name.as_str();
        assert_eq!(
            n,
            n.to_ascii_lowercase(),
            "{label}: ヘッダ名が小文字でない: {n}"
        );
        assert!(
            n.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
            "{label}: ヘッダ名が HTTP トークンでない: {n}"
        );
    }

    // サーバ実装 / 資格情報の漏洩。
    for bad in FORBIDDEN_HEADERS {
        assert_eq!(count(headers, bad), 0, "{label}: 応答に {bad} が漏れている");
    }

    // 重複禁止のヘッダ。
    for name in [
        "x-content-type-options",
        "x-request-id",
        "cache-control",
        "vary",
    ] {
        assert!(count(headers, name) <= 1, "{label}: {name} が重複している");
    }

    // nosniff は全応答に 1 個だけ。
    assert_eq!(
        count(headers, "x-content-type-options"),
        1,
        "{label}: nosniff が無い"
    );
    assert_eq!(
        one(headers, "x-content-type-options"),
        "nosniff",
        "{label}: nosniff の値"
    );

    // x-request-id は全応答に 1 個だけ。長さと文字種も固定する。
    assert_eq!(
        count(headers, "x-request-id"),
        1,
        "{label}: x-request-id が無い"
    );
    let rid = one(headers, "x-request-id");
    assert!(!rid.is_empty(), "{label}: x-request-id が空");
    assert!(
        rid.len() <= MAX_REQUEST_ID_LEN,
        "{label}: x-request-id が長すぎる ({} > {MAX_REQUEST_ID_LEN})",
        rid.len()
    );
    assert!(
        rid.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        "{label}: x-request-id に想定外の文字: {rid}"
    );

    // cache-control は no-store 以外を名乗らない。
    let cc = headers.get("cache-control").and_then(|v| v.to_str().ok());
    if no_store {
        assert_eq!(
            cc,
            Some("no-store"),
            "{label}: cache-control が no-store でない"
        );
    } else if let Some(cc) = cc {
        assert_eq!(cc, "no-store", "{label}: 想定外の cache-control: {cc}");
    }

    // vary は Origin のみ (CORS 層が付ける)。
    if count(headers, "vary") == 1 {
        assert_eq!(one(headers, "vary"), "Origin", "{label}: vary の値");
    }

    // content-length は本文長と一致し、transfer-encoding と同居しない。
    let cl = headers.get("content-length").and_then(|v| v.to_str().ok());
    assert!(
        count(headers, "content-length") <= 1,
        "{label}: content-length が重複"
    );
    if streaming {
        assert!(
            cl.is_none(),
            "{label}: ストリーミング応答に content-length がある"
        );
    } else if body_len > 0 {
        let cl = cl.unwrap_or_else(|| panic!("{label}: content-length が無い (本文 {body_len} B)"));
        assert_eq!(
            cl.parse::<usize>().expect("content-length が数値でない"),
            body_len,
            "{label}: content-length と本文長が違う"
        );
        assert_eq!(
            count(headers, "transfer-encoding"),
            0,
            "{label}: content-length と chunked が同居"
        );
    } else if let Some(cl) = cl {
        assert_eq!(cl, "0", "{label}: ボディ無しなのに content-length = {cl}");
    }
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

/// 全ルートを 1 周し、ヘッダ衛生の共通不変条件を検査する。
#[tokio::test]
async fn all_routes_have_single_hygiene_headers() {
    let app = app();
    for case in cases(true) {
        let Case {
            label,
            req,
            no_store,
            streaming,
        } = case;
        let (status, headers, body) = send(&app, req).await;
        assert!(
            !status.is_server_error() || label.contains("telemetry"),
            "{label}: 想定外の 5xx ({status})"
        );
        audit_headers(label, no_store, streaming, &headers, body.len());
        // CORS の Origin を送っているので、応答には Vary: Origin が 1 個付く。
        assert_eq!(count(&headers, "vary"), 1, "{label}: Vary が付かない");
    }
}

/// Origin を送らなければ Vary も CORS ヘッダも付かない (ヘッダは増えない)。
#[tokio::test]
async fn without_origin_no_vary_and_no_cors_headers() {
    let app = app();
    for case in cases(false) {
        let Case {
            label,
            req,
            no_store,
            streaming,
        } = case;
        let (_, headers, body) = send(&app, req).await;
        audit_headers(label, no_store, streaming, &headers, body.len());
        assert_eq!(count(&headers, "vary"), 0, "{label}: Origin 無しで Vary");
        assert_eq!(
            count(&headers, "access-control-allow-origin"),
            0,
            "{label}: Origin 無しで Allow-Origin"
        );
    }
}

/// 推論 / metrics / cache 管理は厳密に no-store。メタデータ経路は付けない。
#[tokio::test]
async fn no_store_coverage_is_exact() {
    let app = app();
    let expected: &[(&str, bool)] = &[
        ("/health", false),
        ("/ready", false),
        ("/v1/models", false),
        ("/api/tags", false),
        ("/api/version", false),
        ("/api/ps", false),
        ("/metrics", true),
        ("/v1/cache/stats", true),
        ("/v1/messages", true),
        ("/v1/messages/count_tokens", true),
        ("/v1/chat/completions", true),
        ("/v1/completions", true),
        ("/api/chat", true),
        ("/api/generate", true),
    ];
    for (path, want) in expected {
        let (status, headers, body) = send(&app, req("GET", path, false, None)).await;
        // GET が 405 でも経路ベースの層は掛かるので、no-store の有無は同じ。
        let cc = headers
            .get("cache-control")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        if *want {
            assert_eq!(
                cc.as_deref(),
                Some("no-store"),
                "{path} ({status}): {body:?}"
            );
        } else {
            assert_eq!(
                cc, None,
                "{path} ({status}) に no-store 以外の cache-control"
            );
        }
    }
    // DELETE /v1/cache も管理経路。
    let (status, headers, _) = send(&app, req("DELETE", CACHE_FLUSH, false, None)).await;
    assert_eq!(
        headers.get("cache-control").and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "DELETE {CACHE_FLUSH} ({status})"
    );
}

/// クライアントの資格情報は応答ヘッダにも本文にも echo しない。
#[tokio::test]
async fn client_credentials_are_never_echoed() {
    const KEY: &str = "sk-audit-2406-canary";
    let app = app_with_key(KEY);
    for path in ["/v1/messages", "/v1/cache/stats", "/metrics", "/v1/models"] {
        let b = Request::builder()
            .method(if path == "/v1/cache/stats" || path == "/v1/models" {
                "GET"
            } else {
                "POST"
            })
            .uri(path)
            .header("x-api-key", KEY)
            .header("authorization", format!("Bearer {KEY}"));
        let req = if path == "/v1/messages" {
            b.header("content-type", "application/json")
                .body(Body::from(anthropic_body(false).to_string()))
                .unwrap()
        } else {
            b.body(Body::empty()).unwrap()
        };
        let (_, headers, body) = send(&app, req).await;
        for bad in ["x-api-key", "authorization"] {
            assert_eq!(count(&headers, bad), 0, "{path}: {bad} を応答へ echo");
        }
        let text = String::from_utf8_lossy(&body);
        assert!(!text.contains(KEY), "{path}: 本文に鍵が漏れている");
        assert!(
            !headers
                .iter()
                .any(|(_, v)| v.to_str().map(|s| s.contains(KEY)).unwrap_or(false)),
            "{path}: ヘッダ値に鍵が漏れている"
        );
    }
}

/// プリフライトは 204 で、ヘッダは 1 個ずつ・CORS の 4 種が揃う。
#[tokio::test]
async fn preflight_headers_are_single_and_correct() {
    let app = app();
    let preflight = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header("origin", LOOPBACK_ORIGIN)
        .header("access-control-request-method", "POST")
        .header("access-control-request-headers", "content-type, x-api-key")
        .body(Body::empty())
        .unwrap();
    let (status, headers, body) = send(&app, preflight).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(body.is_empty(), "プリフライトにボディ");
    for name in [
        "access-control-allow-origin",
        "access-control-allow-methods",
        "access-control-allow-headers",
        "access-control-max-age",
        "vary",
        "x-request-id",
        "x-content-type-options",
    ] {
        assert_eq!(
            count(&headers, name),
            1,
            "プリフライト: {name} が 1 個でない"
        );
    }
    assert_eq!(
        one(&headers, "access-control-allow-origin"),
        LOOPBACK_ORIGIN
    );
    assert_eq!(one(&headers, "vary"), "Origin");
    // 204 の content-length: axum の `RouteFuture` が middleware の外側で
    // 空ボディに `content-length: 0` を挿すため、層からは消せない
    // (axum 0.7 `routing/route.rs` の `set_content_length`)。hyper は
    // 204 では content-length を送らない (`Server::can_have_content_length`
    // が 204 で false) ので、ワイヤ上は付かない。ここでは高々 1 個で
    // 値が 0 であることだけ固定する。
    assert!(
        count(&headers, "content-length") <= 1,
        "204 に content-length が重複"
    );
    if let Some(cl) = headers.get("content-length") {
        assert_eq!(cl, "0", "204 の content-length");
    }
}

/// クライアントの x-request-id を引き継いでも 1 個のまま。
#[tokio::test]
async fn client_request_id_is_echoed_once() {
    let app = app();
    let r = Request::builder()
        .method("GET")
        .uri("/health")
        .header("x-request-id", "audit-2406-rid")
        .body(Body::empty())
        .unwrap();
    let (_, headers, _) = send(&app, r).await;
    assert_eq!(count(&headers, "x-request-id"), 1, "x-request-id が重複");
    assert_eq!(one(&headers, "x-request-id"), "audit-2406-rid");

    // 無害化対象 (制御文字入り) は捨てて新しい ID を 1 個だけ返す。
    let r = Request::builder()
        .method("GET")
        .uri("/health")
        .header("x-request-id", "bad\tid")
        .body(Body::empty())
        .unwrap();
    let (_, headers, _) = send(&app, r).await;
    assert_eq!(count(&headers, "x-request-id"), 1, "無害化後も 1 個");
    assert_ne!(one(&headers, "x-request-id"), "bad\tid");
}

/// 監査表がルータの全 `.route(...)` を覆っていること。
#[test]
fn every_registered_route_is_audited() {
    let registered = registered_routes();
    let covered: Vec<String> = cases(false)
        .iter()
        .map(|c| c.req.uri().path().to_string())
        .collect();
    for path in &registered {
        let needle = normalize_path(path);
        assert!(
            covered.iter().any(|c| normalize_path(c) == needle),
            "ルート {path} がヘッダ監査の表に無い (http_headers_audit_2406 を更新する)"
        );
    }
    // 表の側にだけある経路 (404 / 405 / プリフライト) は実ルートでなくてよい。
    for path in &covered {
        if path == "/definitely-not-a-route" {
            continue;
        }
        assert!(
            registered
                .iter()
                .any(|r| normalize_path(r) == normalize_path(path)),
            "監査表の {path} はルータに登録されていない"
        );
    }
}

/// `:id` などのパラメータを固定文字列へ寄せる。
fn normalize_path(p: &str) -> String {
    p.split('/')
        .map(|seg| {
            if seg.starts_with(':') {
                "denno-test"
            } else {
                seg
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// `src/lib.rs` と `src/ollama.rs` の `.route(...)` から登録パスを集める。
fn registered_routes() -> Vec<String> {
    let mut out = Vec::new();
    for src in [
        include_str!("../src/lib.rs"),
        include_str!("../src/ollama.rs"),
    ] {
        for line in src.lines() {
            let Some(rest) = line.trim().strip_prefix(".route(") else {
                continue;
            };
            if let Some(inner) = rest.strip_prefix('"') {
                let end = inner.find('"').expect("route パスの閉じ引用符が無い");
                out.push(inner[..end].to_string());
            } else {
                // 定数で渡している経路はここで明示的に足す (追加時は気付けるようにする)。
                assert!(
                    rest.starts_with("CACHE_STATS_PATH") || rest.starts_with("CACHE_FLUSH_PATH"),
                    "定数ルートが監査対象に無い: {line}"
                );
            }
        }
    }
    out.push(CACHE_STATS.to_string());
    out.push(CACHE_FLUSH.to_string());
    out.sort();
    out.dedup();
    out
}
