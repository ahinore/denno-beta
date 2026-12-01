//! Task 2529: prefix cache 管理エンドポイント (`GET /v1/cache/stats` /
//! `DELETE /v1/cache`) の認証マトリクス・`cache-control: no-store` 全応答
//! 保証・冪等 DELETE を固定する統合テスト。
//!
//! `cache_admin_edge_1119.rs` (認証の基本組み合わせ) と
//! `cache_admin_ops_edge_2254.rs` (メソッド x パスの表) を補完し、ここでは
//! **認証済み / 未認証 / 誤資格情報** を両エンドポイントへ同じ表で当て、
//! 200 / 401 / 405 / 204 (CORS preflight) のどの応答にも `no-store` が
//! 付くことをステータス横断で固定する。
//!
//! 確認する契約 (実装は `src/lib.rs` の `cache_admin_router` /
//! `check_auth` / `header_hygiene`):
//!
//! - `x-api-key` と `Authorization: Bearer ...` のどちらでも受理する。
//!   両方あるときは「どれか 1 つが一致」で通る。
//! - 資格情報が無い / 誤っている場合は 401 (`authentication_error`)。
//!   401 本文に鍵の値は出ない。
//! - 未許可メソッドの 405 は認証より手前で返る (鍵なしでも 405)。
//! - 管理パスの応答はステータスに依らず `cache-control: no-store` と
//!   `x-content-type-options: nosniff` を持つ。
//! - 未認証の DELETE はキャッシュを消さない。正規 DELETE は冪等で、
//!   2 回目以降は `flushed = 0`。累積カウンタ (hits / misses) は不変。
//!
//! カウンタはプロセス全体の累積 (Relaxed の原子) なので、このバイナリの
//! テストは `gate()` で直列化する。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// このバイナリのテストを直列化する (グローバルカウンタの読み書きのため)。
static COUNTER_GATE: Mutex<()> = Mutex::new(());

fn gate() -> MutexGuard<'static, ()> {
    COUNTER_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

const STATS: &str = "/v1/cache/stats";
const FLUSH: &str = "/v1/cache";
const KEY: &str = "secret-2529";

fn state_with_model(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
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

fn app_with(api_key: Option<&str>) -> Router {
    denno_server::router(state_with_model(api_key))
}

fn app() -> Router {
    app_with(None)
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

/// 認証ヘッダ付きのリクエスト。`body` は 405 の検査用に JSON を載せられる。
fn req(method: &str, uri: &str, auth: Option<(&str, &str)>, body: Option<Value>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some((name, value)) = auth {
        b = b.header(name, value);
    }
    match body {
        Some(v) => b
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => b.body(Body::empty()).unwrap(),
    }
}

/// 複数の認証ヘッダを同時に載せる (「どれか 1 つ一致で通る」の検査用)。
fn req_multi(
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        b = b.header(*name, *value);
    }
    match body {
        Some(v) => b
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => b.body(Body::empty()).unwrap(),
    }
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn json_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or(Value::Null)
}

async fn get(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Value) {
    let (s, h, b) = send(app, req("GET", uri, None, None)).await;
    (s, h, json_of(&b))
}

async fn get_auth(app: &Router, uri: &str, auth: (&str, &str)) -> (StatusCode, HeaderMap, Value) {
    let (s, h, b) = send(app, req("GET", uri, Some(auth), None)).await;
    (s, h, json_of(&b))
}

async fn delete(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Value) {
    let (s, h, b) = send(app, req("DELETE", uri, None, None)).await;
    (s, h, json_of(&b))
}

async fn delete_auth(
    app: &Router,
    uri: &str,
    auth: (&str, &str),
) -> (StatusCode, HeaderMap, Value) {
    let (s, h, b) = send(app, req("DELETE", uri, Some(auth), None)).await;
    (s, h, json_of(&b))
}

async fn chat(app: &Router, text: &str, max_tokens: u32) -> (StatusCode, Value) {
    let body = json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    let (s, _, b) = send(
        app,
        req("POST", "/v1/messages", Some(("x-api-key", KEY)), Some(body)),
    )
    .await;
    (s, json_of(&b))
}

const STATS_KEYS: &[&str] = &[
    "slots_used",
    "slots_capacity",
    "hits",
    "misses",
    "hit_rate",
    "total_reused_tokens",
    "kv_slots",
    "kv_slots_busy",
];
const FLUSH_KEYS: &[&str] = &["flushed", "slots_used", "slots_capacity"];

fn assert_exact_keys(v: &Value, expected: &[&str], label: &str) {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{label}: JSON オブジェクトでない: {v}"));
    let mut got: Vec<&str> = obj.keys().map(|s| s.as_str()).collect();
    let mut want: Vec<&str> = expected.to_vec();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want, "{label}: キー集合が変わった: {v}");
}

fn assert_stats_schema(v: &Value, label: &str) {
    assert_exact_keys(v, STATS_KEYS, label);
    for key in [
        "slots_used",
        "slots_capacity",
        "hits",
        "misses",
        "total_reused_tokens",
        "kv_slots",
        "kv_slots_busy",
    ] {
        assert!(
            v[key].as_u64().is_some(),
            "{label}: {key} が非負整数でない: {v}"
        );
    }
    let rate = v["hit_rate"]
        .as_f64()
        .unwrap_or_else(|| panic!("{label}: hit_rate が数値でない: {v}"));
    assert!(rate.is_finite(), "{label}: hit_rate が非有限: {rate}");
    assert!(
        (0.0..=1.0).contains(&rate),
        "{label}: hit_rate が範囲外: {rate}"
    );
}

fn assert_flush_schema(v: &Value, label: &str) {
    assert_exact_keys(v, FLUSH_KEYS, label);
    for key in FLUSH_KEYS {
        assert!(
            v[*key].as_u64().is_some(),
            "{label}: {key} が非負整数でない: {v}"
        );
    }
}

/// 管理パスの応答は、成功でも 401 / 405 / 204 でも `no-store` でなければならない。
fn assert_admin_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: cache-control が no-store でない"
    );
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: nosniff が無い"
    );
}

fn assert_auth_error(bytes: &[u8], label: &str) {
    let v = json_of(bytes);
    assert_eq!(v["type"], "error", "{label}: 封筒の外枠: {v}");
    assert_eq!(
        v["error"]["type"], "authentication_error",
        "{label}: error.type: {v}"
    );
    assert!(
        !String::from_utf8_lossy(bytes).contains(KEY),
        "{label}: 401 本文に鍵が漏れた"
    );
}

// ---------------------------------------------------------------------------
// 認証マトリクス: 正しい資格情報は通り、無い / 誤りは 401
// ---------------------------------------------------------------------------

#[tokio::test]
async fn credentials_matrix_accepts_valid_and_rejects_missing_or_wrong() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // (認証ヘッダ, 期待ステータス)。stats は GET、flush は DELETE で当てる。
    let cases: &[(Option<(&str, &str)>, StatusCode)] = &[
        (None, StatusCode::UNAUTHORIZED),
        (Some(("x-api-key", "wrong")), StatusCode::UNAUTHORIZED),
        (
            Some(("authorization", "Bearer wrong")),
            StatusCode::UNAUTHORIZED,
        ),
        (
            Some(("authorization", "Basic secret-2529")),
            StatusCode::UNAUTHORIZED,
        ),
        (Some(("x-api-key", KEY)), StatusCode::OK),
        (
            Some(("authorization", "Bearer secret-2529")),
            StatusCode::OK,
        ),
        // スキーム名は大文字小文字を無視する。
        (
            Some(("authorization", "bearer secret-2529")),
            StatusCode::OK,
        ),
    ];

    for (auth, want) in cases {
        let label = format!("GET {STATS} (auth = {auth:?})");
        let (status, headers, bytes) = send(&app, req("GET", STATS, *auth, None)).await;
        assert_eq!(status, *want, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        if *want == StatusCode::UNAUTHORIZED {
            assert_auth_error(&bytes, &label);
        } else {
            assert_stats_schema(&json_of(&bytes), &label);
        }

        let label = format!("DELETE {FLUSH} (auth = {auth:?})");
        let (status, headers, bytes) = send(&app, req("DELETE", FLUSH, *auth, None)).await;
        assert_eq!(status, *want, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        if *want == StatusCode::UNAUTHORIZED {
            assert_auth_error(&bytes, &label);
        } else {
            assert_flush_schema(&json_of(&bytes), &label);
        }
    }
}

/// 両ヘッダが同時に付いたときは「どれか 1 つが一致」で受理する。
#[tokio::test]
async fn any_matching_header_is_enough_when_both_are_present() {
    let _g = gate();
    let app = app_with(Some(KEY));

    let combos: &[&[(&str, &str)]] = &[
        &[("x-api-key", KEY), ("authorization", "Bearer wrong")],
        &[
            ("x-api-key", "wrong"),
            ("authorization", "Bearer secret-2529"),
        ],
        &[
            ("x-api-key", "wrong"),
            ("authorization", "Bearer secret-2529"),
            ("x-api-key", "also-wrong"),
        ],
    ];
    for headers in combos {
        let (status, h, bytes) = send(&app, req_multi("GET", STATS, headers, None)).await;
        let label = format!("GET {STATS} (multi = {headers:?})");
        assert_eq!(status, StatusCode::OK, "{label}: {bytes:?}");
        assert_admin_headers(&h, &label);
        assert_stats_schema(&json_of(&bytes), &label);
    }

    // どのヘッダも一致しなければ 401。
    let (status, h, bytes) = send(
        &app,
        req_multi(
            "DELETE",
            FLUSH,
            &[("x-api-key", "wrong"), ("authorization", "Bearer wrong")],
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{bytes:?}");
    assert_admin_headers(&h, "DELETE flush all-wrong");
    assert_auth_error(&bytes, "DELETE flush all-wrong");
}

/// 認証無効サーバ (api_key = None) は資格情報なしで 200。no-store は同じ。
#[tokio::test]
async fn open_server_allows_requests_without_credentials() {
    let _g = gate();
    let app = app();

    let (status, headers, v) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_admin_headers(&headers, "open GET stats");
    assert_stats_schema(&v, "open GET stats");

    let (status, headers, v) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_admin_headers(&headers, "open DELETE flush");
    assert_flush_schema(&v, "open DELETE flush");
}

// ---------------------------------------------------------------------------
// no-store はステータス横断 (200 / 401 / 405 / 204)
// ---------------------------------------------------------------------------

/// (メソッド, パス, 認証ヘッダ, 期待ステータス, 本文を載せるか)。
type AuthCase = (&'static str, &'static str, Option<(&'static str, &'static str)>, StatusCode, bool);

#[tokio::test]
async fn no_store_is_present_on_every_admin_response_status() {
    let _g = gate();
    let app = app_with(Some(KEY));
    let ok = Some(("x-api-key", KEY));

    // (メソッド, パス, 認証, 期待ステータス, 本文を載せるか)
    let cases: &[AuthCase] = &[
        ("GET", STATS, ok, StatusCode::OK, false),
        ("HEAD", STATS, ok, StatusCode::OK, false),
        ("GET", STATS, None, StatusCode::UNAUTHORIZED, false),
        ("HEAD", STATS, None, StatusCode::UNAUTHORIZED, false),
        ("DELETE", FLUSH, ok, StatusCode::OK, false),
        ("DELETE", FLUSH, None, StatusCode::UNAUTHORIZED, false),
        ("POST", STATS, ok, StatusCode::METHOD_NOT_ALLOWED, true),
        ("PUT", STATS, ok, StatusCode::METHOD_NOT_ALLOWED, true),
        ("DELETE", STATS, ok, StatusCode::METHOD_NOT_ALLOWED, false),
        ("GET", FLUSH, ok, StatusCode::METHOD_NOT_ALLOWED, false),
        ("HEAD", FLUSH, ok, StatusCode::METHOD_NOT_ALLOWED, false),
        ("POST", FLUSH, ok, StatusCode::METHOD_NOT_ALLOWED, true),
        ("PUT", FLUSH, ok, StatusCode::METHOD_NOT_ALLOWED, true),
        // 不正メソッドは鍵なしでも 405 (認証より手前)。
        ("POST", STATS, None, StatusCode::METHOD_NOT_ALLOWED, true),
        ("GET", FLUSH, None, StatusCode::METHOD_NOT_ALLOWED, false),
    ];

    for (method, uri, auth, want, with_body) in cases {
        let body = with_body.then(|| json!({"flush": true}));
        let (status, headers, bytes) = send(&app, req(method, uri, *auth, body)).await;
        let label = format!("{method} {uri} (auth = {})", auth.is_some());
        assert_eq!(status, *want, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        let is_head = *method == "HEAD";
        // HEAD は HTTP の仕様で本文が落ちるので、封筒の検査は GET/POST 系だけで行う。
        if !is_head && *want == StatusCode::METHOD_NOT_ALLOWED {
            let v = json_of(&bytes);
            assert_eq!(
                v["error"]["code"], "method_not_allowed",
                "{label}: 405 の封筒が変わった: {v}"
            );
            assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
        }
        if !is_head && *want == StatusCode::UNAUTHORIZED {
            assert_auth_error(&bytes, &label);
        }
        if is_head && *want != StatusCode::METHOD_NOT_ALLOWED {
            assert!(bytes.is_empty(), "{label}: HEAD に本文が付いた");
        }
    }
}

/// CORS preflight (OPTIONS + Access-Control-Request-Method) の 204 にも no-store。
#[tokio::test]
async fn cors_preflight_on_admin_paths_carries_no_store() {
    let _g = gate();
    let app = app_with(Some(KEY));

    for uri in [STATS, FLUSH] {
        let request = Request::builder()
            .method("OPTIONS")
            .uri(uri)
            .header("origin", "https://example.test")
            .header("access-control-request-method", "GET")
            .body(Body::empty())
            .unwrap();
        let (status, headers, bytes) = send(&app, request).await;
        let label = format!("OPTIONS {uri}");
        assert_eq!(status, StatusCode::NO_CONTENT, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
    }
}

// ---------------------------------------------------------------------------
// 405 は認証より手前で返り、副作用も無い
// ---------------------------------------------------------------------------

#[tokio::test]
async fn method_405_precedes_auth_and_never_flushes() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // 認証付きで prefix エントリを積む。
    for text in ["keep-a", "keep-b"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, before) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_stats_schema(&before, "before rejected methods");
    assert!(before["slots_used"].as_u64().unwrap() >= 1, "{before}");

    // 鍵なしでも未許可メソッドは 405 (401 に化けない)。
    let cases = [
        ("GET", FLUSH),
        ("HEAD", FLUSH),
        ("POST", FLUSH),
        ("PUT", FLUSH),
        ("PATCH", FLUSH),
        ("DELETE", STATS),
        ("POST", STATS),
        ("PUT", STATS),
    ];
    for (method, uri) in cases {
        let (status, headers, bytes) =
            send(&app, req(method, uri, None, Some(json!({"x": 1})))).await;
        let label = format!("{method} {uri} (no auth)");
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        let v = json_of(&bytes);
        assert_eq!(v["error"]["code"], "method_not_allowed", "{label}: {v}");
    }

    // キャッシュもカウンタも動いていない。
    let (_, _, after) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_stats_schema(&after, "after rejected methods");
    assert_eq!(after["slots_used"], before["slots_used"], "{after}");
    assert_eq!(after["hits"], before["hits"], "{after}");
    assert_eq!(after["misses"], before["misses"], "{after}");

    // 正規 DELETE は今度も実際に捨てる。
    let (status, _, v) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(v["flushed"].as_u64().unwrap() >= 1, "{v}");
    assert_eq!(v["slots_used"], 0, "{v}");
}

// ---------------------------------------------------------------------------
// 未認証 DELETE はキャッシュを消さない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unauthenticated_delete_does_not_mutate_cache() {
    let _g = gate();
    let app = app_with(Some(KEY));

    for text in ["mut-a", "mut-b"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, before) = get_auth(&app, STATS, ("authorization", "Bearer secret-2529")).await;
    assert_stats_schema(&before, "before unauthorized delete");
    let used_before = before["slots_used"].as_u64().unwrap();
    assert!(used_before >= 1, "{before}");

    // 鍵なし / 誤鍵の DELETE は 401 で、中身は残る。
    for auth in [None, Some(("x-api-key", "wrong"))] {
        let (status, headers, bytes) = send(&app, req("DELETE", FLUSH, auth, None)).await;
        let label = format!("DELETE {FLUSH} (auth = {auth:?})");
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        assert_auth_error(&bytes, &label);
    }

    let (_, _, after) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_stats_schema(&after, "after unauthorized delete");
    assert_eq!(after["slots_used"], used_before, "{after}");
    assert_eq!(after["hits"], before["hits"], "{after}");
    assert_eq!(after["misses"], before["misses"], "{after}");

    // 認証済み DELETE なら消える。
    let (status, headers, v) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_admin_headers(&headers, "authorized delete");
    assert_eq!(v["flushed"].as_u64().unwrap(), used_before, "{v}");
    assert_eq!(v["slots_used"], 0, "{v}");
}

// ---------------------------------------------------------------------------
// 冪等 DELETE (認証あり)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_authenticated_delete_is_idempotent() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // 空のキャッシュへの連続 DELETE は常に 200 / flushed = 0。
    for i in 0..4 {
        let (status, headers, v) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
        let label = format!("empty delete {i}");
        assert_eq!(status, StatusCode::OK, "{label}: {v}");
        assert_admin_headers(&headers, &label);
        assert_flush_schema(&v, &label);
        assert_eq!(v["flushed"], 0, "{label}: {v}");
        assert_eq!(v["slots_used"], 0, "{label}: {v}");
        assert!(v["slots_capacity"].as_u64().unwrap() > 0, "{label}: {v}");
    }

    // エントリを積んでから: 1 回目だけ捨て、以降は 0。
    for text in ["idem-a", "idem-b"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, before) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_stats_schema(&before, "before idempotent delete");
    let used_before = before["slots_used"].as_u64().unwrap();
    let hits_before = before["hits"].as_u64().unwrap();
    let misses_before = before["misses"].as_u64().unwrap();
    assert!(used_before >= 1, "{before}");

    let (status, headers, first) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_admin_headers(&headers, "first authorized delete");
    assert_flush_schema(&first, "first authorized delete");
    assert_eq!(first["flushed"].as_u64().unwrap(), used_before, "{first}");
    assert_eq!(first["slots_used"], 0, "{first}");
    assert_eq!(
        first["slots_capacity"], before["slots_capacity"],
        "flush が予算を元に戻していない: {first}"
    );

    for i in 0..4 {
        let (status, headers, v) =
            delete_auth(&app, FLUSH, ("authorization", "Bearer secret-2529")).await;
        let label = format!("repeat delete {i}");
        assert_eq!(status, StatusCode::OK, "{label}: {v}");
        assert_admin_headers(&headers, &label);
        assert_flush_schema(&v, &label);
        assert_eq!(v["flushed"], 0, "{label}: {v}");
        assert_eq!(v["slots_used"], 0, "{label}: {v}");
        assert_eq!(
            v["slots_capacity"], first["slots_capacity"],
            "{label}: 予算が変わった: {v}"
        );
    }

    // DELETE は累積カウンタを動かさない。
    let (_, _, after) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_stats_schema(&after, "after idempotent deletes");
    assert_eq!(after["hits"], hits_before, "{after}");
    assert_eq!(after["misses"], misses_before, "{after}");
    assert_eq!(after["slots_used"], 0, "{after}");
}
