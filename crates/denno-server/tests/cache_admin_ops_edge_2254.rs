//! Task 2254: prefix cache 管理エンドポイント (`GET /v1/cache/stats` /
//! `DELETE /v1/cache`) の操作マトリクス・`no-store` ヘッダ・統計スキーマ・
//! 冪等 DELETE の境界テスト。
//!
//! `cache_admin_edge_1119.rs` (認証の組み合わせと冪等性) と
//! `admin_security_1746.rs` (監査: スキーマ完全一致と同時実行) を補完し、
//! ここでは「メソッド x パス x 認証有無」の全組み合わせを 1 つの表で固定する。
//!
//! 確認する契約 (実装は `src/lib.rs` の `cache_admin_router` と
//! `header_hygiene`):
//!
//! - stats は GET (と axum が自動で割り当てる HEAD)、flush は DELETE のみ。
//!   それ以外の組は 405 (`error.code = "method_not_allowed"`)。
//! - `cache-control: no-store` は **ステータスに依らず** 管理パスに付く。
//!   200 だけでなく 401 (認証失敗) と 405 (メソッド不許可) にも付くので、
//!   エラー応答が中間キャッシュに残らない。
//! - 405 は認証より手前で返り、副作用も無い (flush が走らない)。
//! - stats の JSON は 8 キー固定、flush は 3 キー固定。
//! - 空 / 空でないキャッシュへの DELETE は何度でも 200 で、2 回目以降は
//!   `flushed = 0`。累積カウンタ (hits / misses) は DELETE で変わらない。
//!
//! カウンタはプロセス全体の累積 (Relaxed の原子) なので、このバイナリの
//! テストは `gate()` で直列化する (`cache_admin_926` と同じ方針)。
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
const KEY: &str = "secret-2254";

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

async fn delete(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Value) {
    let (s, h, b) = send(app, req("DELETE", uri, None, None)).await;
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
    let (s, _, b) = send(app, req("POST", "/v1/messages", None, Some(body))).await;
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
    assert!(
        v["slots_capacity"].as_u64().unwrap() > 0,
        "{label}: slots_capacity が 0 (LRU 予算が消えた): {v}"
    );
    assert!(
        v["kv_slots_busy"].as_u64().unwrap() <= v["kv_slots"].as_u64().unwrap(),
        "{label}: kv_slots_busy が kv_slots を超えた: {v}"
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

/// 管理パスの応答は、成功でも 401 / 405 でも `no-store` でなければならない。
fn assert_no_store(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: cache-control が no-store でない"
    );
}

// ---------------------------------------------------------------------------
// メソッド x パスの全組み合わせ (200 / 405)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn method_matrix_returns_200_or_405_and_always_no_store() {
    let _g = gate();
    let app = app();

    // (メソッド, パス, 期待ステータス)。HEAD は axum が GET ルートにだけ
    // 自動で割り当てるので stats は 200、flush は 405。
    let cases = [
        ("GET", STATS, StatusCode::OK),
        ("HEAD", STATS, StatusCode::OK),
        ("DELETE", FLUSH, StatusCode::OK),
        ("GET", FLUSH, StatusCode::METHOD_NOT_ALLOWED),
        ("HEAD", FLUSH, StatusCode::METHOD_NOT_ALLOWED),
        ("DELETE", STATS, StatusCode::METHOD_NOT_ALLOWED),
        ("POST", STATS, StatusCode::METHOD_NOT_ALLOWED),
        ("POST", FLUSH, StatusCode::METHOD_NOT_ALLOWED),
        ("PUT", STATS, StatusCode::METHOD_NOT_ALLOWED),
        ("PUT", FLUSH, StatusCode::METHOD_NOT_ALLOWED),
    ];

    for (method, uri, want) in cases {
        // ボディを載せても 405 の判定はボディ抽出より手前で終わる。
        let body = if method == "POST" || method == "PUT" {
            Some(json!({"flush": true}))
        } else {
            None
        };
        let (status, headers, bytes) = send(&app, req(method, uri, None, body)).await;
        let label = format!("{method} {uri}");
        assert_eq!(status, want, "{label}: status が変わった: {bytes:?}");
        assert_no_store(&headers, &label);
        assert_eq!(
            hdr(&headers, "x-content-type-options").as_deref(),
            Some("nosniff"),
            "{label}: nosniff が無い"
        );
        if status == StatusCode::METHOD_NOT_ALLOWED {
            let v = json_of(&bytes);
            assert_eq!(
                v["error"]["code"], "method_not_allowed",
                "{label}: 405 の封筒が変わった: {v}"
            );
            assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
        }
        if method == "HEAD" && status == StatusCode::OK {
            assert!(bytes.is_empty(), "{label}: HEAD 200 に本文が付いた");
        }
    }
}

/// クエリ付きでも同じルートに当たり、`no-store` は変わらない。
#[tokio::test]
async fn query_string_does_not_change_admin_behavior() {
    let _g = gate();
    let app = app();

    let (status, headers, v) = get(&app, "/v1/cache/stats?verbose=1").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_no_store(&headers, "GET stats?verbose=1");
    assert_stats_schema(&v, "GET stats?verbose=1");

    let (status, headers, v) = delete(&app, "/v1/cache?force=1").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_no_store(&headers, "DELETE cache?force=1");
    assert_flush_schema(&v, "DELETE cache?force=1");
}

// ---------------------------------------------------------------------------
// 401 にも no-store が付く
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unauthorized_responses_carry_no_store() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // 許可メソッドの組だけが認証まで到達する (不正メソッドは 405 が先)。
    let cases = [
        ("GET", STATS, None),
        ("DELETE", FLUSH, None),
        ("GET", STATS, Some(("x-api-key", "wrong"))),
        ("DELETE", FLUSH, Some(("authorization", "Bearer wrong"))),
    ];
    for (method, uri, auth) in cases {
        let (status, headers, bytes) = send(&app, req(method, uri, auth, None)).await;
        let label = format!("{method} {uri} (auth = {})", auth.is_some());
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{label}: {bytes:?}");
        assert_no_store(&headers, &label);
        assert_eq!(
            hdr(&headers, "content-type").as_deref(),
            Some("application/json"),
            "{label}: 401 の content-type に charset が付いた"
        );
        let v = json_of(&bytes);
        assert_eq!(v["type"], "error", "{label}: 封筒の外枠: {v}");
        assert_eq!(
            v["error"]["type"], "authentication_error",
            "{label}: error.type: {v}"
        );
        assert!(
            !String::from_utf8_lossy(&bytes).contains(KEY),
            "{label}: 401 本文に鍵が漏れた"
        );
    }
}

// ---------------------------------------------------------------------------
// stats スキーマ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stats_schema_is_exact_on_empty_warm_and_flushed_cache() {
    let _g = gate();
    let app = app();

    let (status, headers, empty) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_no_store(&headers, "empty stats");
    assert_stats_schema(&empty, "empty");
    assert_eq!(empty["slots_used"], 0, "{empty}");
    // カウンタはバイナリ全体で累積するので、hit_rate は hits / (hits + misses)
    // と一致することだけを固定する (分母 0 のときは 0.0)。
    let expected_rate = {
        let hits = empty["hits"].as_f64().unwrap();
        let misses = empty["misses"].as_f64().unwrap();
        if hits + misses == 0.0 {
            0.0
        } else {
            hits / (hits + misses)
        }
    };
    assert!(
        (empty["hit_rate"].as_f64().unwrap() - expected_rate).abs() < 1e-12,
        "hit_rate が hits/misses と一致しない: {empty}"
    );

    // 2 会話を積む (2 本目の同一会話は hit)。
    for text in ["alpha", "beta"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (status, _, warm) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{warm}");
    assert_stats_schema(&warm, "warm");
    assert!(warm["slots_used"].as_u64().unwrap() >= 1, "{warm}");

    // flush 後もキー集合は同じで、slots_used だけ 0 に戻る。
    let (status, headers, flushed) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{flushed}");
    assert_no_store(&headers, "flush");
    assert_flush_schema(&flushed, "flush");
    assert_eq!(flushed["slots_used"], 0, "{flushed}");

    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after flush");
    assert_eq!(after["slots_used"], 0, "{after}");
}

// ---------------------------------------------------------------------------
// 冪等 DELETE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_delete_is_idempotent_and_keeps_cumulative_counters() {
    let _g = gate();
    let app = app();

    // 空のキャッシュへの連続 DELETE は常に 200 / flushed=0。
    for i in 0..4 {
        let (status, headers, v) = delete(&app, FLUSH).await;
        assert_eq!(status, StatusCode::OK, "{i} 回目: {v}");
        assert_no_store(&headers, &format!("empty delete {i}"));
        assert_flush_schema(&v, &format!("empty delete {i}"));
        assert_eq!(v["flushed"], 0, "{i} 回目: {v}");
        assert_eq!(v["slots_used"], 0, "{i} 回目: {v}");
    }

    // エントリを積んでから: 1 回目だけ捨て、以降は 0。
    for text in ["one", "two"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, before) = get(&app, STATS).await;
    assert_stats_schema(&before, "before flush");
    let used_before = before["slots_used"].as_u64().unwrap();
    assert!(used_before >= 1, "{before}");
    let hits_before = before["hits"].as_u64().unwrap();
    let misses_before = before["misses"].as_u64().unwrap();

    let (status, headers, first) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_no_store(&headers, "first delete");
    assert_flush_schema(&first, "first delete");
    assert_eq!(
        first["flushed"].as_u64().unwrap(),
        used_before,
        "flushed が直前の slots_used と一致しない: before = {before}, flush = {first}"
    );
    assert_eq!(first["slots_used"], 0, "{first}");
    assert_eq!(
        first["slots_capacity"], before["slots_capacity"],
        "flush が予算を元に戻していない: {first}"
    );

    for i in 0..4 {
        let (status, headers, v) = delete(&app, FLUSH).await;
        assert_eq!(status, StatusCode::OK, "{i} 回目: {v}");
        assert_no_store(&headers, &format!("repeat delete {i}"));
        assert_eq!(v["flushed"], 0, "{i} 回目: {v}");
        assert_eq!(v["slots_used"], 0, "{i} 回目: {v}");
        assert_eq!(
            v["slots_capacity"], first["slots_capacity"],
            "{i} 回目で予算が変わった: {v}"
        );
    }

    // DELETE は累積カウンタを動かさない。
    let (_, _, after) = get(&app, STATS).await;
    assert_stats_schema(&after, "after deletes");
    assert_eq!(after["hits"], hits_before, "{after}");
    assert_eq!(after["misses"], misses_before, "{after}");
    assert_eq!(after["slots_used"], 0, "{after}");
}

// ---------------------------------------------------------------------------
// 405 は副作用を起こさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rejected_methods_do_not_flush_or_change_counters() {
    let _g = gate();
    let app = app();

    // prefix エントリを 1 本積む。
    for _ in 0..2 {
        let (status, body) = chat(&app, "keep", 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, before) = get(&app, STATS).await;
    assert_stats_schema(&before, "before rejected methods");
    assert!(before["slots_used"].as_u64().unwrap() >= 1, "{before}");

    // 不正メソッドを一通り叩く (ボディ付きも含む)。
    let cases = [
        ("GET", FLUSH),
        ("POST", FLUSH),
        ("PUT", FLUSH),
        ("DELETE", STATS),
        ("POST", STATS),
        ("PUT", STATS),
    ];
    for (method, uri) in cases {
        let (status, headers, bytes) =
            send(&app, req(method, uri, None, Some(json!({"flush": true})))).await;
        let label = format!("{method} {uri}");
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{label}: {bytes:?}");
        assert_no_store(&headers, &label);
    }

    // キャッシュは残ったまま (405 が flush を起こしていない)。
    let (_, _, after) = get(&app, STATS).await;
    assert_stats_schema(&after, "after rejected methods");
    assert_eq!(after["slots_used"], before["slots_used"], "{after}");
    assert_eq!(after["hits"], before["hits"], "{after}");
    assert_eq!(after["misses"], before["misses"], "{after}");

    // 正規の DELETE は今度も実際に捨てる。
    let (status, _, v) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(v["flushed"].as_u64().unwrap() >= 1, "{v}");
    assert_eq!(v["slots_used"], 0, "{v}");
}
