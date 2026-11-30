//! task 3419: denno-server のヘッダ衛生行列 (全ステータス × 全ルート群)。
//!
//! 対象ヘッダ:
//!
//! - `x-content-type-options: nosniff` — 全応答にちょうど 1 本。
//! - `x-request-id` — 全応答にちょうど 1 本。クライアント指定値は無害化して
//!   そのまま返す (空にならない)。
//! - `cache-control` — キャッシュ可能なディレクティブ (`public` / `max-age` /
//!   `s-maxage` / `immutable` / `stale-while-revalidate`) を出さない。
//!   推論系 (`INFERENCE_PATHS`) / `/metrics` / prefix cache 管理
//!   (`/v1/cache/stats`, `/v1/cache`) / SSE は `no-store` をちょうど 1 本。
//!   それ以外の経路は「無し」または `no-store` (実装は無し)。
//!
//! ステータス:
//!
//! 200 / 204 / 400 / 401 / 404 / 405 / 413 / 429 / 501 / 503 を実際に発生させ、
//! Anthropic / OpenAI / Ollama / 管理 / 運用の各ルート群で同じ規則が効くことを
//! 固定する。
//!
//! 415 について: 現行実装は `Content-Type` を検査せず (`Bytes` 抽出器)、
//! 構文が正しい JSON は `text/plain` でも 200 になる。この「415 を出さない」
//! 契約は task 3069 / 3316 が既に固定しているため、本行列でも 415 を
//! **発生させない**ことを明示的に確認し、代わりに `text/plain` の 200 / 400 が
//! 同じヘッダ規則に従うことを確かめる。`src/` は変更しない。
//!
//! 実時間・乱数・環境変数に依存しない (レート制限はバースト 1、503 は
//! readiness と drain を直接遷移させる)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const API_KEY: &str = "secret-3419-header-hygiene";
const SMALL_BODY_LIMIT: usize = 64;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// 認証なし・準備完了・上限/制限なし。
    Plain,
    /// API キー設定 (401 用)。
    Auth,
    /// ボディ上限 64 byte (413 用)。
    Small,
    /// バースト 1 のレート制限 (429 用)。
    RateLimited,
    /// readiness 未完了 (503 用)。
    NotReady,
    /// drain 中 (503 用)。
    Drain,
}

fn state(api_key: Option<&str>, ready: bool) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn make(kind: Kind) -> Router {
    let api_key = if kind == Kind::Auth {
        Some(API_KEY)
    } else {
        None
    };
    let st = state(api_key, kind != Kind::NotReady);
    let app = match kind {
        Kind::Small => denno_server::router_with_body_limit(
            st.clone(),
            CorsConfig::default(),
            RateLimiter::disabled(),
            SMALL_BODY_LIMIT,
        ),
        Kind::RateLimited => denno_server::router_with_rate_limit(
            st.clone(),
            CorsConfig::default(),
            RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
        ),
        _ => denno_server::router(st.clone()),
    };
    if kind == Kind::Drain {
        st.scheduler.lifecycle().begin_drain();
    }
    app
}

// ---------------------------------------------------------------------------
// リクエスト組み立て
// ---------------------------------------------------------------------------

fn get(uri: &str, rid: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("GET").uri(uri);
    if let Some(rid) = rid {
        b = b.header("x-request-id", rid);
    }
    b.body(Body::empty()).unwrap()
}

fn delete(uri: &str, rid: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("DELETE").uri(uri);
    if let Some(rid) = rid {
        b = b.header("x-request-id", rid);
    }
    b.body(Body::empty()).unwrap()
}

fn put(uri: &str, rid: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("PUT").uri(uri);
    if let Some(rid) = rid {
        b = b.header("x-request-id", rid);
    }
    b.body(Body::empty()).unwrap()
}

fn post(uri: &str, body: &str, content_type: &str, rid: Option<&str>) -> Request<Body> {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", content_type);
    if let Some(rid) = rid {
        b = b.header("x-request-id", rid);
    }
    b.body(Body::from(body.to_string())).unwrap()
}

fn preflight(uri: &str, rid: Option<&str>) -> Request<Body> {
    let mut b = Request::builder()
        .method("OPTIONS")
        .uri(uri)
        .header("origin", "http://127.0.0.1:3000")
        .header("access-control-request-method", "POST");
    if let Some(rid) = rid {
        b = b.header("x-request-id", rid);
    }
    b.body(Body::empty()).unwrap()
}

// 各プロトコルの最小有効ボディ。
fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": CANONICAL,
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

fn openai_chat_body(stream: bool) -> Value {
    json!({
        "model": CANONICAL,
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

fn openai_completions_body() -> Value {
    json!({"model": CANONICAL, "prompt": "hi", "max_tokens": 2, "temperature": 0.0})
}

fn ollama_chat_body(stream: bool) -> Value {
    json!({
        "model": CANONICAL,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
        "options": {"num_predict": 2, "temperature": 0.0},
    })
}

fn ollama_generate_body(stream: bool) -> Value {
    json!({
        "model": CANONICAL,
        "prompt": "hi",
        "stream": stream,
        "options": {"num_predict": 2, "temperature": 0.0},
    })
}

fn json_string(v: &Value) -> String {
    serde_json::to_string(v).unwrap()
}

// ---------------------------------------------------------------------------
// 応答取得とヘッダ検査
// ---------------------------------------------------------------------------

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

fn values(headers: &HeaderMap, name: &str) -> Vec<String> {
    headers
        .get_all(name)
        .iter()
        .map(|v| String::from_utf8_lossy(v.as_bytes()).to_string())
        .collect()
}

/// 推論系 / metrics / prefix cache 管理は `no-store` を要求する。
fn wants_no_store(path: &str) -> bool {
    denno_server::is_inference_path(path)
        || path == "/metrics"
        || path == "/v1/cache/stats"
        || path == "/v1/cache"
}

fn assert_not_cacheable(headers: &HeaderMap, label: &str) {
    for cc in values(headers, "cache-control") {
        let lc = cc.to_ascii_lowercase();
        for bad in [
            "public",
            "max-age",
            "s-maxage",
            "immutable",
            "stale-while-revalidate",
        ] {
            assert!(
                !lc.contains(bad),
                "{label}: キャッシュ可能な cache-control = {lc:?}"
            );
        }
    }
}

fn assert_content_type(status: StatusCode, headers: &HeaderMap, label: &str) {
    let cts = values(headers, "content-type");
    assert!(
        cts.len() <= 1,
        "{label}: content-type が {} 個ある: {cts:?}",
        cts.len()
    );
    if status == StatusCode::NO_CONTENT {
        assert!(cts.is_empty(), "{label}: 204 に content-type: {cts:?}");
        return;
    }
    assert_eq!(cts.len(), 1, "{label}: content-type が無い");
    let lc = cts[0].to_ascii_lowercase();
    assert!(
        lc.starts_with("application/json")
            || lc.starts_with("text/event-stream")
            || lc.starts_with("application/x-ndjson")
            || lc.starts_with("text/plain"),
        "{label}: 想定外の content-type = {:?}",
        cts[0]
    );
    assert!(!lc.contains("text/html"), "{label}: HTML を返した: {lc:?}");
}

/// 1 応答に対する衛生契約。
fn assert_hygiene(label: &str, reply: &Reply, path: &str, sent_rid: Option<&str>) {
    let h = &reply.headers;

    // nosniff はちょうど 1 本。
    let nosniff = values(h, "x-content-type-options");
    assert_eq!(nosniff.len(), 1, "{label}: nosniff の本数: {nosniff:?}");
    assert_eq!(nosniff[0], "nosniff", "{label}: nosniff の値");

    // x-request-id はちょうど 1 本・非空・印字可能 ASCII。
    let rids = values(h, "x-request-id");
    assert_eq!(rids.len(), 1, "{label}: x-request-id の本数: {rids:?}");
    let rid = &rids[0];
    assert!(!rid.is_empty(), "{label}: x-request-id が空");
    assert!(
        rid.bytes().all(|b| (0x21..=0x7e).contains(&b)),
        "{label}: x-request-id に印字可能 ASCII 以外: {rid:?}"
    );
    if let Some(sent) = sent_rid {
        assert_eq!(rid, sent, "{label}: クライアント指定 ID を返していない");
    }

    // cache-control は経路クラスで決まる。
    let ccs = values(h, "cache-control");
    assert!(
        ccs.len() <= 1,
        "{label}: cache-control が {} 個ある: {ccs:?}",
        ccs.len()
    );
    if wants_no_store(path) {
        assert_eq!(
            ccs.len(),
            1,
            "{label}: no-store 経路に cache-control が無い"
        );
        assert_eq!(ccs[0], "no-store", "{label}: cache-control の値");
    }
    assert_not_cacheable(h, label);

    assert_content_type(reply.status, h, label);

    if reply.status == StatusCode::NO_CONTENT {
        assert!(reply.body.is_empty(), "{label}: 204 にボディがある");
    }

    // サーバ実装を晒すヘッダは出さない (既存契約の再確認)。
    assert!(h.get("server").is_none(), "{label}: server ヘッダ");
    assert!(
        h.get("x-powered-by").is_none(),
        "{label}: x-powered-by ヘッダ"
    );
}

/// ルータを組み立てて 1 ケースを実行し、ステータスとヘッダを検証する。
async fn check(
    label: &str,
    kind: Kind,
    req: Request<Body>,
    want: StatusCode,
    path: &str,
    rid: Option<&str>,
) -> Reply {
    let app = make(kind);
    let reply = send(&app, req).await;
    assert_eq!(
        reply.status,
        want,
        "{label}: ステータスが {} でない: {}",
        want,
        String::from_utf8_lossy(&reply.body)
    );
    assert_hygiene(label, &reply, path, rid);
    reply
}

// ---------------------------------------------------------------------------
// 200: 各ルート群の成功応答 + ストリーミング
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_200_headers_on_every_route_group() {
    let mut cases: Vec<(&str, Request<Body>, &str)> = vec![
        // 運用
        (
            "GET /health",
            get("/health", Some("h3419-200-health")),
            "/health",
        ),
        (
            "GET /metrics",
            get("/metrics", Some("h3419-200-metrics")),
            "/metrics",
        ),
        // Anthropic
        (
            "GET /v1/models",
            get("/v1/models", Some("h3419-200-models")),
            "/v1/models",
        ),
        (
            "POST /v1/messages",
            post(
                "/v1/messages",
                &json_string(&anthropic_body(false)),
                "application/json",
                Some("h3419-200-messages"),
            ),
            "/v1/messages",
        ),
        (
            "POST /v1/messages/count_tokens",
            post(
                "/v1/messages/count_tokens",
                &json_string(&json!({
                    "model": CANONICAL,
                    "messages": [{"role": "user", "content": "hi"}],
                })),
                "application/json",
                Some("h3419-200-count"),
            ),
            "/v1/messages/count_tokens",
        ),
        // OpenAI
        (
            "GET /v1/models/:id",
            get("/v1/models/denno-test", Some("h3419-200-model-id")),
            "/v1/models/denno-test",
        ),
        (
            "POST /v1/chat/completions",
            post(
                "/v1/chat/completions",
                &json_string(&openai_chat_body(false)),
                "application/json",
                Some("h3419-200-chat"),
            ),
            "/v1/chat/completions",
        ),
        (
            "POST /v1/completions",
            post(
                "/v1/completions",
                &json_string(&openai_completions_body()),
                "application/json",
                Some("h3419-200-completions"),
            ),
            "/v1/completions",
        ),
        // Ollama
        (
            "GET /api/tags",
            get("/api/tags", Some("h3419-200-tags")),
            "/api/tags",
        ),
        (
            "GET /api/version",
            get("/api/version", Some("h3419-200-version")),
            "/api/version",
        ),
        (
            "GET /api/ps",
            get("/api/ps", Some("h3419-200-ps")),
            "/api/ps",
        ),
        (
            "POST /api/show",
            post(
                "/api/show",
                &json_string(&json!({"model": CANONICAL})),
                "application/json",
                Some("h3419-200-show"),
            ),
            "/api/show",
        ),
        (
            "POST /api/chat",
            post(
                "/api/chat",
                &json_string(&ollama_chat_body(false)),
                "application/json",
                Some("h3419-200-api-chat"),
            ),
            "/api/chat",
        ),
        (
            "POST /api/generate",
            post(
                "/api/generate",
                &json_string(&ollama_generate_body(false)),
                "application/json",
                Some("h3419-200-api-generate"),
            ),
            "/api/generate",
        ),
        // 管理
        (
            "GET /v1/cache/stats",
            get("/v1/cache/stats", Some("h3419-200-cache-stats")),
            "/v1/cache/stats",
        ),
        (
            "DELETE /v1/cache",
            delete("/v1/cache", Some("h3419-200-cache-flush")),
            "/v1/cache",
        ),
    ];

    // ストリーミング (SSE / NDJSON) も 200 の一部。
    cases.push((
        "POST /v1/messages SSE",
        post(
            "/v1/messages",
            &json_string(&anthropic_body(true)),
            "application/json",
            Some("h3419-200-sse"),
        ),
        "/v1/messages",
    ));
    cases.push((
        "POST /api/generate NDJSON",
        post(
            "/api/generate",
            &json_string(&ollama_generate_body(true)),
            "application/json",
            Some("h3419-200-ndjson"),
        ),
        "/api/generate",
    ));

    for (label, req, path) in cases {
        let rid = req
            .headers()
            .get("x-request-id")
            .map(|v| v.to_str().unwrap().to_string());
        check(
            label,
            Kind::Plain,
            req,
            StatusCode::OK,
            path,
            rid.as_deref(),
        )
        .await;
    }
}

#[tokio::test]
async fn streaming_200_sets_no_store_and_no_buffering() {
    let app = make(Kind::Plain);
    for (label, req, wants_buffering) in [
        (
            "SSE",
            post(
                "/v1/messages",
                &json_string(&anthropic_body(true)),
                "application/json",
                None,
            ),
            true,
        ),
        (
            "NDJSON",
            post(
                "/api/generate",
                &json_string(&ollama_generate_body(true)),
                "application/json",
                None,
            ),
            false,
        ),
    ] {
        let reply = send(&app, req).await;
        assert_eq!(reply.status, StatusCode::OK, "{label}");
        assert_eq!(
            values(&reply.headers, "cache-control"),
            vec!["no-store"],
            "{label}"
        );
        // `x-accel-buffering: no` は SSE (`text/event-stream`) だけに付く。
        // NDJSON は P1036 の対象外なので付けない (既存契約を固定する)。
        if wants_buffering {
            assert_eq!(
                values(&reply.headers, "x-accel-buffering"),
                vec!["no"],
                "{label}: プロキシのバッファリング抑止"
            );
        } else {
            assert!(
                reply.headers.get("x-accel-buffering").is_none(),
                "{label}: NDJSON に x-accel-buffering"
            );
        }
        assert!(
            reply.headers.get("content-length").is_none(),
            "{label}: ストリームに content-length"
        );
    }
}

// ---------------------------------------------------------------------------
// 204: CORS プリフライト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_204_preflight_headers_on_every_route_group() {
    for (label, uri, rid) in [
        ("OPTIONS /v1/messages", "/v1/messages", "h3419-204-messages"),
        (
            "OPTIONS /v1/chat/completions",
            "/v1/chat/completions",
            "h3419-204-chat",
        ),
        ("OPTIONS /api/chat", "/api/chat", "h3419-204-api-chat"),
        (
            "OPTIONS /v1/cache/stats",
            "/v1/cache/stats",
            "h3419-204-cache",
        ),
        ("OPTIONS /health", "/health", "h3419-204-health"),
    ] {
        let reply = check(
            label,
            Kind::Plain,
            preflight(uri, Some(rid)),
            StatusCode::NO_CONTENT,
            uri,
            Some(rid),
        )
        .await;
        assert!(
            reply.headers.get("access-control-allow-origin").is_some(),
            "{label}: プリフライトに Allow-Origin が無い"
        );
    }
}

// ---------------------------------------------------------------------------
// 400 / 401 / 404 / 405 / 413 / 501 / 503
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_400_headers_on_every_protocol() {
    for (label, uri, rid) in [
        ("400 /v1/messages", "/v1/messages", "h3419-400-messages"),
        (
            "400 /v1/chat/completions",
            "/v1/chat/completions",
            "h3419-400-chat",
        ),
        ("400 /api/chat", "/api/chat", "h3419-400-api-chat"),
        ("400 /api/generate", "/api/generate", "h3419-400-api-gen"),
    ] {
        check(
            label,
            Kind::Plain,
            post(uri, "{not json", "application/json", Some(rid)),
            StatusCode::BAD_REQUEST,
            uri,
            Some(rid),
        )
        .await;
    }
}

#[tokio::test]
async fn status_401_headers_on_every_protected_group() {
    for (label, req, uri, rid) in [
        (
            "401 GET /v1/models",
            get("/v1/models", Some("h3419-401-models")),
            "/v1/models",
            "h3419-401-models",
        ),
        (
            "401 POST /v1/chat/completions",
            post(
                "/v1/chat/completions",
                &json_string(&openai_chat_body(false)),
                "application/json",
                Some("h3419-401-chat"),
            ),
            "/v1/chat/completions",
            "h3419-401-chat",
        ),
        (
            "401 GET /api/tags",
            get("/api/tags", Some("h3419-401-tags")),
            "/api/tags",
            "h3419-401-tags",
        ),
        (
            "401 GET /v1/cache/stats",
            get("/v1/cache/stats", Some("h3419-401-cache")),
            "/v1/cache/stats",
            "h3419-401-cache",
        ),
    ] {
        check(
            label,
            Kind::Auth,
            req,
            StatusCode::UNAUTHORIZED,
            uri,
            Some(rid),
        )
        .await;
    }
}

#[tokio::test]
async fn status_404_headers_on_every_route_group() {
    for (label, uri, rid) in [
        (
            "404 under /v1/messages",
            "/v1/messages/no-such-op-3419",
            "h3419-404-messages",
        ),
        (
            "404 under /v1/chat/completions",
            "/v1/chat/completions/no-such-op-3419",
            "h3419-404-chat",
        ),
        (
            "404 under /api/chat",
            "/api/chat/no-such-op-3419",
            "h3419-404-api-chat",
        ),
        ("404 root", "/no-such-route-3419", "h3419-404-root"),
    ] {
        check(
            label,
            Kind::Plain,
            get(uri, Some(rid)),
            StatusCode::NOT_FOUND,
            uri,
            Some(rid),
        )
        .await;
    }
}

#[tokio::test]
async fn status_405_headers_on_every_route_group() {
    for (label, req, uri, rid) in [
        (
            "405 GET /v1/messages",
            get("/v1/messages", Some("h3419-405-messages")),
            "/v1/messages",
            "h3419-405-messages",
        ),
        (
            "405 GET /v1/chat/completions",
            get("/v1/chat/completions", Some("h3419-405-chat")),
            "/v1/chat/completions",
            "h3419-405-chat",
        ),
        (
            "405 GET /api/chat",
            get("/api/chat", Some("h3419-405-api-chat")),
            "/api/chat",
            "h3419-405-api-chat",
        ),
        (
            "405 PUT /v1/models",
            put("/v1/models", Some("h3419-405-models")),
            "/v1/models",
            "h3419-405-models",
        ),
    ] {
        check(
            label,
            Kind::Plain,
            req,
            StatusCode::METHOD_NOT_ALLOWED,
            uri,
            Some(rid),
        )
        .await;
    }
}

#[tokio::test]
async fn status_413_headers_on_every_protocol() {
    let pad = "x".repeat(SMALL_BODY_LIMIT * 2);
    for (label, uri, body, rid) in [
        (
            "413 /v1/messages",
            "/v1/messages",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": pad}],
            }),
            "h3419-413-messages",
        ),
        (
            "413 /v1/chat/completions",
            "/v1/chat/completions",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": pad}],
            }),
            "h3419-413-chat",
        ),
        (
            "413 /api/chat",
            "/api/chat",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": pad}],
                "zz_pad": pad,
            }),
            "h3419-413-api-chat",
        ),
    ] {
        check(
            label,
            Kind::Small,
            post(uri, &json_string(&body), "application/json", Some(rid)),
            StatusCode::PAYLOAD_TOO_LARGE,
            uri,
            Some(rid),
        )
        .await;
    }
}

#[tokio::test]
async fn status_429_headers_on_every_protocol() {
    for (label, uri, body, rid) in [
        (
            "429 /v1/messages",
            "/v1/messages",
            anthropic_body(false),
            "h3419-429-messages",
        ),
        (
            "429 /v1/chat/completions",
            "/v1/chat/completions",
            openai_chat_body(false),
            "h3419-429-chat",
        ),
        (
            "429 /api/chat",
            "/api/chat",
            ollama_chat_body(false),
            "h3419-429-api-chat",
        ),
    ] {
        let app = make(Kind::RateLimited);
        // バースト 1 を使い切る (1 本目は 200)。
        let first = send(
            &app,
            post(
                uri,
                &json_string(&body),
                "application/json",
                Some("h3419-429-prep"),
            ),
        )
        .await;
        assert_eq!(first.status, StatusCode::OK, "{label}: 準備リクエスト");
        assert_hygiene(
            &format!("{label} prep"),
            &first,
            uri,
            Some("h3419-429-prep"),
        );

        let second = send(
            &app,
            post(uri, &json_string(&body), "application/json", Some(rid)),
        )
        .await;
        assert_eq!(
            second.status,
            StatusCode::TOO_MANY_REQUESTS,
            "{label}: 2 本目が 429 でない"
        );
        assert_hygiene(label, &second, uri, Some(rid));
        assert!(
            second.headers.get("retry-after").is_some(),
            "{label}: 429 に Retry-After が無い"
        );
    }
}

#[tokio::test]
async fn status_501_headers_on_unimplemented_openai_paths() {
    for (label, req, uri, rid) in [
        (
            "501 GET /v1/embeddings",
            get("/v1/embeddings", Some("h3419-501-emb-get")),
            "/v1/embeddings",
            "h3419-501-emb-get",
        ),
        (
            "501 POST /v1/embeddings",
            post(
                "/v1/embeddings",
                "{}",
                "application/json",
                Some("h3419-501-emb"),
            ),
            "/v1/embeddings",
            "h3419-501-emb",
        ),
        (
            "501 POST /v1/responses",
            post(
                "/v1/responses",
                "{}",
                "application/json",
                Some("h3419-501-resp"),
            ),
            "/v1/responses",
            "h3419-501-resp",
        ),
    ] {
        check(
            label,
            Kind::Plain,
            req,
            StatusCode::NOT_IMPLEMENTED,
            uri,
            Some(rid),
        )
        .await;
    }
}

#[tokio::test]
async fn status_503_headers_for_readiness_and_drain() {
    // readiness 未完了 (/ready は 503)。
    let reply = check(
        "503 GET /ready",
        Kind::NotReady,
        get("/ready", Some("h3419-503-ready")),
        StatusCode::SERVICE_UNAVAILABLE,
        "/ready",
        Some("h3419-503-ready"),
    )
    .await;
    assert_eq!(
        values(&reply.headers, "cache-control"),
        Vec::<String>::new()
    );

    // drain 中の推論は 503 (経路クラスは no-store のまま)。
    for (label, uri, body, rid) in [
        (
            "503 drain /v1/messages",
            "/v1/messages",
            anthropic_body(false),
            "h3419-503-messages",
        ),
        (
            "503 drain /v1/chat/completions",
            "/v1/chat/completions",
            openai_chat_body(false),
            "h3419-503-chat",
        ),
        (
            "503 drain /api/chat",
            "/api/chat",
            ollama_chat_body(false),
            "h3419-503-api-chat",
        ),
    ] {
        check(
            label,
            Kind::Drain,
            post(uri, &json_string(&body), "application/json", Some(rid)),
            StatusCode::SERVICE_UNAVAILABLE,
            uri,
            Some(rid),
        )
        .await;
    }
}

// ---------------------------------------------------------------------------
// 415: 現行実装は出さない (3069 / 3316 の契約) — 代わりに同じ衛生規則を確認
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_415_is_not_emitted_and_text_plain_keeps_hygiene() {
    // 構文的に正しい JSON は `text/plain` でも受理される (415 は出ない)。
    let ok = check(
        "415-not-emitted: text/plain 200",
        Kind::Plain,
        post(
            "/v1/messages",
            &json_string(&anthropic_body(false)),
            "text/plain",
            Some("h3419-415-ok"),
        ),
        StatusCode::OK,
        "/v1/messages",
        Some("h3419-415-ok"),
    )
    .await;
    assert_ne!(
        ok.status,
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "415 を出している (3069 / 3316 の契約に反する)"
    );

    // 構文不正なら Content-Type に依らず 400。ヘッダ規則は同じ。
    check(
        "415-not-emitted: text/plain 400",
        Kind::Plain,
        post(
            "/v1/messages",
            "{not json",
            "text/plain",
            Some("h3419-415-bad"),
        ),
        StatusCode::BAD_REQUEST,
        "/v1/messages",
        Some("h3419-415-bad"),
    )
    .await;

    // Ollama 経路も同じ (Content-Type を検査しない)。
    check(
        "415-not-emitted: /api/chat text/plain 200",
        Kind::Plain,
        post(
            "/api/chat",
            &json_string(&ollama_chat_body(false)),
            "text/plain",
            Some("h3419-415-ollama"),
        ),
        StatusCode::OK,
        "/api/chat",
        Some("h3419-415-ollama"),
    )
    .await;
}

// ---------------------------------------------------------------------------
// 横断: 要求されたステータスが実際に発生していること
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_required_status_is_actually_produced() {
    let mut seen: Vec<u16> = Vec::new();

    let mut record = |status: StatusCode| {
        let code = status.as_u16();
        if !seen.contains(&code) {
            seen.push(code);
        }
    };

    let app = make(Kind::Plain);
    record(send(&app, get("/health", None)).await.status);
    record(send(&app, preflight("/v1/messages", None)).await.status);
    record(
        send(
            &app,
            post("/v1/messages", "{not json", "application/json", None),
        )
        .await
        .status,
    );
    record(send(&app, get("/nope-3419", None)).await.status);
    record(send(&app, get("/v1/messages", None)).await.status);
    record(
        send(&app, post("/v1/embeddings", "{}", "application/json", None))
            .await
            .status,
    );

    let auth = make(Kind::Auth);
    record(send(&auth, get("/v1/models", None)).await.status);

    let small = make(Kind::Small);
    let big = json_string(&json!({
        "model": CANONICAL,
        "messages": [{"role": "user", "content": "x".repeat(SMALL_BODY_LIMIT * 2)}],
    }));
    record(
        send(&small, post("/v1/messages", &big, "application/json", None))
            .await
            .status,
    );

    let limited = make(Kind::RateLimited);
    let body = json_string(&anthropic_body(false));
    let _ = send(
        &limited,
        post("/v1/messages", &body, "application/json", None),
    )
    .await;
    record(
        send(
            &limited,
            post("/v1/messages", &body, "application/json", None),
        )
        .await
        .status,
    );

    let not_ready = make(Kind::NotReady);
    record(send(&not_ready, get("/ready", None)).await.status);

    let drain = make(Kind::Drain);
    record(
        send(
            &drain,
            post("/v1/messages", &body, "application/json", None),
        )
        .await
        .status,
    );

    seen.sort_unstable();
    let mut expected = vec![200u16, 204, 400, 401, 404, 405, 413, 429, 501, 503];
    expected.sort_unstable();
    assert_eq!(
        seen, expected,
        "要求されたステータスの網羅に過ぎ不足がある (415 は 3069/3316 の契約で発生しない)"
    );
    assert!(
        !seen.contains(&415),
        "415 が発生した (Content-Type を検査していない契約に反する)"
    );
}
