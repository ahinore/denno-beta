//! task 1709: Anthropic `/v1/messages` のリクエスト / 応答ヘッダ契約。
//!
//! 対象はヘッダの境界だけで、生成内容そのものは検証しない
//! (dummy モデル + dummy トークナイザ。GPU 不要・決定論的)。
//!
//! 固定する現行契約:
//! - `anthropic-version` は **受け取るが検証しない**。未指定・既知・未知・空・
//!   長大値・重複のいずれでも本文は変わらず、応答にもエコーしない。
//! - `anthropic-beta` も同じく **受け取るが検証しない** (未知トークンや
//!   カンマ区切りの複数指定も素通し)。応答にエコーしない。
//! - `x-api-key` は認証が有効なときだけ評価する (`Authorization: Bearer` も可)。
//!   失敗は 401 `authentication_error`、値は応答ヘッダ / 本文に出さない。
//! - `x-request-id` は成功・エラー (400 / 401 / 404 / 405) の全応答でエコーし、
//!   空 / 空白のみなら生成 ID (`req-` 接頭辞) に置き換える。応答では 1 本だけ。
//! - `content-type`: 2xx JSON は `application/json; charset=utf-8`、
//!   エラー封筒は charset 無しの `application/json`、SSE は `text/event-stream`。
//! - `cache-control: no-store`: 推論パス (`/v1/messages` と
//!   `/v1/messages/count_tokens`) は成功・エラーを問わず付く。ただし
//!   `/v1/messages/<unknown>` は推論パス完全一致ではないので付かない。
//! - 全応答に `x-content-type-options: nosniff`。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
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

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

/// 任意ヘッダ (重複可) 付きの POST。ヘッダは順序どおりに積む。
fn post(uri: &str, body: &str, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn post_json(uri: &str, body: &Value, headers: &[(&str, &str)]) -> Request<Body> {
    post(uri, &body.to_string(), headers)
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

fn ct(headers: &HeaderMap) -> String {
    hdr(headers, "content-type").unwrap_or_default()
}

fn json_body(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("本文が JSON ではない: {e}: {text}"))
}

/// 生成本文のうち、リクエストごとに変わる値を落とした比較用の形。
///
/// `id` は毎回ランダムで、`usage.cache_creation_input_tokens` /
/// `cache_read_input_tokens` は prefix cache の初回 / 2 回目以降で変わる。
/// ヘッダの有無で **生成内容** が変わっていないことを見たいので、
/// 本文と入出力トークン数だけを残す。
fn stable(body: &Value) -> Value {
    json!({
        "content": body["content"],
        "model": body["model"],
        "role": body["role"],
        "stop_reason": body["stop_reason"],
        "type": body["type"],
        "input_tokens": body["usage"]["input_tokens"],
        "output_tokens": body["usage"]["output_tokens"],
    })
}

fn messages_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn count_tokens_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
    })
}

/// 成功 JSON 応答の共通ヘッダ契約。
fn assert_success_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(
        ct(headers),
        "application/json; charset=utf-8",
        "{label}: content-type"
    );
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: cache-control"
    );
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: x-content-type-options"
    );
    assert!(
        hdr(headers, "x-request-id").is_some(),
        "{label}: x-request-id が無い"
    );
}

/// エラー封筒の共通ヘッダ契約 (charset 無し / no-store / nosniff)。
fn assert_anthropic_error_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(ct(headers), "application/json", "{label}: content-type");
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: cache-control"
    );
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: x-content-type-options"
    );
    assert!(
        hdr(headers, "x-request-id").is_some(),
        "{label}: x-request-id が無い"
    );
}

// ---------------------------------------------------------------------------
// anthropic-version

#[tokio::test]
async fn anthropic_version_is_accepted_ignored_and_not_echoed() {
    let app = app(None);
    let (s, h, base) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    assert_success_headers(&h, "version 未指定");
    assert!(
        h.get("anthropic-version").is_none(),
        "応答に anthropic-version をエコーしてはいけない"
    );
    let baseline = stable(&json_body(&base));

    let long_value = "v".repeat(512);
    let variants: &[&str] = &[
        "2023-06-01",
        "1999-01-01",
        "",
        "not-a-date",
        "2023-06-01, 2024-01-01",
        long_value.as_str(),
    ];
    for v in variants {
        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[("anthropic-version", v)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "version={v:?}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "version={v:?}: 本文が変わった (ヘッダを解釈している)"
        );
        assert_success_headers(&h, &format!("version={v:?}"));
        assert!(
            h.get("anthropic-version").is_none(),
            "version={v:?}: エコー"
        );
    }

    // 重複指定 (競合する値) も素通し。
    let (s, _, body) = send(
        &app,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[
                ("anthropic-version", "2023-06-01"),
                ("anthropic-version", "1999-01-01"),
            ],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(stable(&json_body(&body)), baseline);
}

// ---------------------------------------------------------------------------
// anthropic-beta

#[tokio::test]
async fn anthropic_beta_is_accepted_ignored_and_not_echoed() {
    let app = app(None);
    let (s, _, base) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let baseline = stable(&json_body(&base));

    for v in [
        "prompt-caching-2024-07-31",
        "messages-2023-12-15, prompt-caching-2024-07-31",
        "unknown-beta-token-2099",
        "",
    ] {
        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[("anthropic-beta", v)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "beta={v:?}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "beta={v:?}: 本文が変わった"
        );
        assert_success_headers(&h, &format!("beta={v:?}"));
        assert!(h.get("anthropic-beta").is_none(), "beta={v:?}: エコー");
    }
}

/// version と beta を同時に付けても SSE の契約は変わらない。
#[tokio::test]
async fn version_and_beta_do_not_change_sse_contract() {
    let app = app(None);
    let headers = [
        ("anthropic-version", "2023-06-01"),
        ("anthropic-beta", "prompt-caching-2024-07-31"),
    ];
    let (s, h, body) = send(
        &app,
        post_json("/v1/messages", &messages_body(true), &headers),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(ct(&h), "text/event-stream", "SSE content-type");
    assert_eq!(
        hdr(&h, "cache-control").as_deref(),
        Some("no-store"),
        "SSE cache-control"
    );
    assert_eq!(
        hdr(&h, "x-accel-buffering").as_deref(),
        Some("no"),
        "SSE x-accel-buffering"
    );
    assert_eq!(
        hdr(&h, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
    assert!(body.contains("event: message_start"), "SSE 本文: {body}");
}

// ---------------------------------------------------------------------------
// エラー応答でも version / beta は無視される

#[tokio::test]
async fn error_responses_ignore_version_and_beta_headers() {
    let app = app(None);
    let headers = [
        ("anthropic-version", "2023-06-01"),
        ("anthropic-beta", "unknown-beta-token-2099"),
        ("x-request-id", "hdr-1709-err"),
    ];

    // 壊れた JSON -> 400 invalid_request_error
    let (s, h, body) = send(&app, post("/v1/messages", "{not json", &headers)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
    let v = json_body(&body);
    assert_eq!(v["type"], "error", "{body}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
    assert_anthropic_error_headers(&h, "400");
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some("hdr-1709-err"));

    // 未知モデル -> 404 not_found_error (Anthropic 封筒)
    let mut unknown = messages_body(false);
    unknown["model"] = json!("no-such-model-1709");
    let (s, h, body) = send(&app, post_json("/v1/messages", &unknown, &headers)).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{body}");
    let v = json_body(&body);
    assert_eq!(v["type"], "error", "{body}");
    assert_eq!(v["error"]["type"], "not_found_error", "{body}");
    assert_anthropic_error_headers(&h, "404 model");

    // 既知ルートへの未対応メソッド -> 405 (OpenAI 封筒だがヘッダ衛生は同じ)
    let mut req = get("/v1/messages");
    for (k, v) in headers {
        req.headers_mut().append(k, v.parse().unwrap());
    }
    let (s, h, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{body}");
    assert_anthropic_error_headers(&h, "405");
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some("hdr-1709-err"));

    // 未知の Anthropic サブパス -> 404。推論パス完全一致ではないので
    // cache-control は付かない (現行契約)。
    let mut req = get("/v1/messages/nope");
    for (k, v) in headers {
        req.headers_mut().append(k, v.parse().unwrap());
    }
    let (s, h, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(ct(&h), "application/json", "404 route content-type");
    assert_eq!(hdr(&h, "cache-control"), None, "404 route cache-control");
    assert_eq!(
        hdr(&h, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some("hdr-1709-err"));
}

// ---------------------------------------------------------------------------
// x-api-key

#[tokio::test]
async fn x_api_key_contract_when_auth_is_enabled() {
    const KEY: &str = "sk-test-1709";
    let app = app(Some(KEY));
    let body = messages_body(false);

    // 未指定 -> 401
    let (s, h, text) = send(&app, post_json("/v1/messages", &body, &[])).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{text}");
    let v = json_body(&text);
    assert_eq!(v["type"], "error", "{text}");
    assert_eq!(v["error"]["type"], "authentication_error", "{text}");
    assert_eq!(v["error"]["message"], "invalid x-api-key", "{text}");
    assert_anthropic_error_headers(&h, "401 missing key");
    assert!(!text.contains(KEY), "応答本文にキーが漏れている");

    // 不正キー -> 401
    let (s, _, _) = send(
        &app,
        post_json("/v1/messages", &body, &[("x-api-key", "sk-wrong")]),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);

    // 正しいキー (x-api-key) -> 200。応答にキーを出さない。
    let (s, h, text) = send(
        &app,
        post_json("/v1/messages", &body, &[("x-api-key", KEY)]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    assert_success_headers(&h, "200 x-api-key");
    assert!(
        h.get("x-api-key").is_none(),
        "応答に x-api-key を出してはいけない"
    );
    assert!(!text.contains(KEY), "応答本文にキーが漏れている");

    // 正しいキー (Authorization: Bearer) -> 200
    let bearer = format!("Bearer {KEY}");
    let (s, _, text) = send(
        &app,
        post_json("/v1/messages", &body, &[("authorization", &bearer)]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");

    // Bearer 以外のスキームは不可 -> 401
    let basic = format!("Basic {KEY}");
    let (s, _, _) = send(
        &app,
        post_json("/v1/messages", &body, &[("authorization", &basic)]),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);

    // count_tokens も同じ認証契約。
    let (s, _, _) = send(
        &app,
        post_json("/v1/messages/count_tokens", &count_tokens_body(), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let (s, h, text) = send(
        &app,
        post_json(
            "/v1/messages/count_tokens",
            &count_tokens_body(),
            &[("x-api-key", KEY)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");
    assert_success_headers(&h, "count_tokens 200");
    let v = json_body(&text);
    assert!(v["input_tokens"].is_number(), "{text}");
}

/// 認証が無効 (api_key = None) のときは x-api-key の有無で挙動が変わらない。
#[tokio::test]
async fn x_api_key_is_ignored_when_auth_is_disabled() {
    let app = app(None);
    let (s, _, base) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let baseline = stable(&json_body(&base));
    for key in ["", "sk-anything", "with space"] {
        let (s, _, body) = send(
            &app,
            post_json("/v1/messages", &messages_body(false), &[("x-api-key", key)]),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "key={key:?}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "key={key:?}: 本文が変わった"
        );
    }
}

// ---------------------------------------------------------------------------
// x-request-id

#[tokio::test]
async fn x_request_id_is_echoed_on_success_and_every_error_class() {
    const RID: &str = "hdr-1709-rid";
    let open = app(None);
    let authed = app(Some("sk-test-1709"));

    // 200
    let (s, h, body) = send(
        &open,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[("x-request-id", RID)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some(RID));

    // 400
    let (s, h, _) = send(
        &open,
        post("/v1/messages", "{bad", &[("x-request-id", RID)]),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some(RID));

    // 401
    let (s, h, _) = send(
        &authed,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[("x-request-id", RID)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some(RID));

    // 404 (未知ルート)
    let mut req = get("/v1/messages/nope");
    req.headers_mut()
        .insert("x-request-id", RID.parse().unwrap());
    let (s, h, _) = send(&open, req).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some(RID));

    // 405
    let mut req = get("/v1/messages");
    req.headers_mut()
        .insert("x-request-id", RID.parse().unwrap());
    let (s, h, _) = send(&open, req).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some(RID));
}

#[tokio::test]
async fn blank_x_request_id_is_replaced_by_generated_id() {
    let app = app(None);
    for blank in ["", "   ", "\t"] {
        let (s, h, _) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[("x-request-id", blank)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        let got = hdr(&h, "x-request-id").expect("x-request-id が無い");
        assert!(got.starts_with("req-"), "blank={blank:?}: {got}");
    }
}

/// 重複した x-request-id は先頭を採用し、応答は 1 本だけにする。
#[tokio::test]
async fn duplicate_x_request_id_uses_first_and_returns_one_value() {
    let app = app(None);
    let (s, h, body) = send(
        &app,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[
                ("x-request-id", "first-1709"),
                ("x-request-id", "second-1709"),
            ],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(hdr(&h, "x-request-id").as_deref(), Some("first-1709"));
    assert_eq!(
        h.get_all("x-request-id").iter().count(),
        1,
        "応答の x-request-id が複数ある"
    );
}

// ---------------------------------------------------------------------------
// content-type / cache-control の一覧

#[tokio::test]
async fn content_type_and_cache_control_matrix() {
    let open = app(None);
    let authed = app(Some("sk-test-1709"));

    // 2xx JSON: charset 付き + no-store
    let (s, h, body) = send(
        &open,
        post_json("/v1/messages/count_tokens", &count_tokens_body(), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_success_headers(&h, "count_tokens");

    // 400: charset 無し + no-store
    let (s, h, _) = send(&open, post("/v1/messages", "[]", &[])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_anthropic_error_headers(&h, "400");

    // 401: charset 無し + no-store
    let (s, h, _) = send(
        &authed,
        post_json("/v1/messages", &messages_body(false), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_anthropic_error_headers(&h, "401");

    // 405: charset 無し + no-store
    let (s, h, _) = send(&open, get("/v1/messages")).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
    assert_anthropic_error_headers(&h, "405");
}
