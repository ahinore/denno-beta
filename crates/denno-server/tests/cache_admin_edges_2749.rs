//! Task 2749: prefix cache / KV 管理ルートの「空 / 充填 / 連続 clear /
//! 不正クエリ・不正ボディ / 認証有無 / 推論との同時実行」を固定する統合テスト。
//!
//! 既存テストとの役割分担:
//! - `cache_admin_ops_edge_2254.rs`: メソッド x パスの表とスキーマ。
//! - `cache_admin_auth_edge_2529.rs`: 資格情報の組み合わせと no-store。
//! - `cache_admin_edge_1119.rs` / `admin_security_1746.rs`: 推論中の多重呼び出し。
//! - ここでは **クエリ / ボディの不正入力** (未知パラメータ、壊れた JSON、
//!   宣言サイズ超過) が管理操作の結果を書き換えないこと、KV スロット数を
//!   返す別ルート (`/api/show`) との整合、API キー設定時 / 開放時の差、
//!   認証付きの clear + 推論同時実行を追加で固定する。
//!
//! 確認する契約 (実装は `src/lib.rs` の `cache_admin_router` /
//! `cache_flush` / `cache_stats` / `check_auth`、`src/ollama.rs` の `show` /
//! `ps`):
//!
//! - `GET /v1/cache/stats` は 8 キー固定、`DELETE /v1/cache` は 3 キー固定。
//!   クエリ文字列はハンドラが読まないので、どんな値でも結果は変わらない。
//! - `DELETE /v1/cache` はボディを読まない。壊れた JSON / 巨大 JSON /
//!   `{"flushed": 999}` を載せても、応答の `flushed` は実測値。
//! - 宣言された `Content-Length` がボディ上限を超える DELETE は 413 で
//!   拒否され、キャッシュは消えない (副作用より手前で止まる)。
//! - `api_key` 設定時は stats / flush / `/api/show` / `/api/ps` の全てが
//!   401 になり、開放時は資格情報の有無・正誤に依らず 200。
//! - stats の `kv_slots` は `/api/show` の `model_info.denno.kv_slot_count`
//!   と一致する (KV 管理情報の単一の真実)。
//! - 認証付きで clear と推論を同時に流してもデッドロック / panic せず、
//!   応答は常に上記スキーマを満たし、事後の flush で 0 件に戻る。
//!
//! カウンタはプロセス全体の累積 (Relaxed の原子) なので、このバイナリの
//! テストは `gate()` で直列化する。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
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
const SHOW: &str = "/api/show";
const PS: &str = "/api/ps";
const KEY: &str = "secret-2749";

fn state_with_model(api_key: Option<&str>, model: Box<dyn Model>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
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
    denno_server::router(state_with_model(api_key, Box::new(DummyModel)))
}

fn app() -> Router {
    app_with(None)
}

/// ボディ上限を明示したルーター (レート制限は無効)。
fn app_with_body_limit(state: Arc<AppState>, max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

/// ヘッダ列と生ボディからリクエストを組む。`content_length` を明示すると
/// `Content-Length` をそのまま載せる (宣言サイズ超過の検査用)。
fn req_raw(
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
    content_length: Option<usize>,
) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        b = b.header(*name, *value);
    }
    if let Some(n) = content_length {
        b = b.header("content-length", n.to_string());
    }
    match body {
        Some(bytes) => b.body(Body::from(bytes)).unwrap(),
        None => b.body(Body::empty()).unwrap(),
    }
}

fn req(method: &str, uri: &str, auth: Option<(&str, &str)>, body: Option<Value>) -> Request<Body> {
    let mut headers: Vec<(&str, &str)> = Vec::new();
    if let Some((name, value)) = auth {
        headers.push((name, value));
    }
    let bytes = body.map(|v| {
        headers.push(("content-type", "application/json"));
        v.to_string().into_bytes()
    });
    req_raw(method, uri, &headers, bytes, None)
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

fn chat_body(text: &str, max_tokens: u32) -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    })
}

async fn chat(app: &Router, text: &str, max_tokens: u32) -> (StatusCode, Value) {
    let (s, _, b) = send(
        app,
        req(
            "POST",
            "/v1/messages",
            Some(("x-api-key", KEY)),
            Some(chat_body(text, max_tokens)),
        ),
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

/// stats の期待ヒット率 (分母 0 なら 0.0)。
fn expected_hit_rate(hits: u64, misses: u64) -> f64 {
    let lookups = hits + misses;
    if lookups == 0 {
        0.0
    } else {
        hits as f64 / lookups as f64
    }
}

fn assert_hit_rate_matches(v: &Value, label: &str) {
    let hits = v["hits"].as_u64().unwrap();
    let misses = v["misses"].as_u64().unwrap();
    let rate = v["hit_rate"].as_f64().unwrap();
    let want = expected_hit_rate(hits, misses);
    assert!(
        (rate - want).abs() < 1e-12,
        "{label}: hit_rate が hits/misses と一致しない: {v}"
    );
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
    assert!(
        v["slots_capacity"].as_u64().unwrap() > 0,
        "{label}: slots_capacity が 0 (LRU 予算が消えた): {v}"
    );
    assert!(
        v["kv_slots_busy"].as_u64().unwrap() <= v["kv_slots"].as_u64().unwrap(),
        "{label}: kv_slots_busy が kv_slots を超えた: {v}"
    );
    assert_hit_rate_matches(v, label);
}

fn assert_flush_schema(v: &Value, label: &str) {
    assert_exact_keys(v, FLUSH_KEYS, label);
    for key in FLUSH_KEYS {
        assert!(
            v[*key].as_u64().is_some(),
            "{label}: {key} が非負整数でない: {v}"
        );
    }
    assert!(
        v["slots_capacity"].as_u64().unwrap() > 0,
        "{label}: slots_capacity が 0 (flush が予算を戻していない): {v}"
    );
}

/// 管理パスの応答は、成功でも 401 / 405 / 413 でも `no-store` + `nosniff`。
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

/// 統計の hits / misses が公開カウンタと一致すること。
fn assert_counters_match_api(v: &Value, label: &str) {
    let (hits, misses, reused) = denno_server::prefix_cache_counters();
    assert_eq!(
        v["hits"].as_u64().unwrap(),
        hits,
        "{label}: hits がずれた: {v}"
    );
    assert_eq!(
        v["misses"].as_u64().unwrap(),
        misses,
        "{label}: misses がずれた: {v}"
    );
    assert_eq!(
        v["total_reused_tokens"].as_u64().unwrap(),
        reused,
        "{label}: total_reused_tokens がずれた: {v}"
    );
}

// ---------------------------------------------------------------------------
// 空キャッシュ / 充填 / 連続 clear
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_cache_stats_and_repeated_clear_are_exact() {
    let _g = gate();
    let app = app();

    let (status, headers, empty) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_admin_headers(&headers, "empty stats");
    assert_stats_schema(&empty, "empty stats");
    assert_counters_match_api(&empty, "empty stats");
    assert_eq!(empty["slots_used"], 0, "{empty}");

    let capacity = empty["slots_capacity"].as_u64().unwrap();
    let hits = empty["hits"].as_u64().unwrap();
    let misses = empty["misses"].as_u64().unwrap();

    // 空のキャッシュへの連続 DELETE は常に 200 / flushed = 0 / 予算不変。
    for i in 0..5 {
        let (status, headers, v) = delete(&app, FLUSH).await;
        let label = format!("empty delete {i}");
        assert_eq!(status, StatusCode::OK, "{label}: {v}");
        assert_admin_headers(&headers, &label);
        assert_flush_schema(&v, &label);
        assert_eq!(v["flushed"], 0, "{label}: {v}");
        assert_eq!(v["slots_used"], 0, "{label}: {v}");
        assert_eq!(
            v["slots_capacity"].as_u64().unwrap(),
            capacity,
            "{label}: 予算が変わった: {v}"
        );
    }

    let (_, _, after) = get(&app, STATS).await;
    assert_stats_schema(&after, "after empty deletes");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert_eq!(after["hits"].as_u64().unwrap(), hits, "{after}");
    assert_eq!(after["misses"].as_u64().unwrap(), misses, "{after}");
    assert_counters_match_api(&after, "after empty deletes");
}

#[tokio::test]
async fn populated_cache_clear_cycle_reports_truthful_counts() {
    let _g = gate();
    let app = app();

    for text in ["cycle-a", "cycle-b"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }

    let (status, headers, warm) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{warm}");
    assert_admin_headers(&headers, "warm stats");
    assert_stats_schema(&warm, "warm stats");
    assert_counters_match_api(&warm, "warm stats");
    let used_before = warm["slots_used"].as_u64().unwrap();
    assert!(used_before >= 1, "{warm}");
    let hits_before = warm["hits"].as_u64().unwrap();
    let misses_before = warm["misses"].as_u64().unwrap();
    let capacity = warm["slots_capacity"].as_u64().unwrap();

    // 1 回目の DELETE は実測値を返し、予算を戻す。
    let (status, headers, first) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_admin_headers(&headers, "first clear");
    assert_flush_schema(&first, "first clear");
    assert_eq!(
        first["flushed"].as_u64().unwrap(),
        used_before,
        "flushed が直前の slots_used と一致しない: warm = {warm}, clear = {first}"
    );
    assert_eq!(first["slots_used"], 0, "{first}");
    assert_eq!(
        first["slots_capacity"].as_u64().unwrap(),
        capacity,
        "{first}"
    );

    // 2 回目以降は冪等 (flushed = 0、予算不変)。
    for i in 0..4 {
        let (status, _, v) = delete(&app, FLUSH).await;
        let label = format!("repeat clear {i}");
        assert_eq!(status, StatusCode::OK, "{label}: {v}");
        assert_flush_schema(&v, &label);
        assert_eq!(v["flushed"], 0, "{label}: {v}");
        assert_eq!(v["slots_used"], 0, "{label}: {v}");
        assert_eq!(
            v["slots_capacity"].as_u64().unwrap(),
            capacity,
            "{label}: 予算が変わった: {v}"
        );
    }

    // clear は累積カウンタを動かさない。stats のスキーマも不変。
    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after clear");
    assert_counters_match_api(&after, "after clear");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert_eq!(after["hits"].as_u64().unwrap(), hits_before, "{after}");
    assert_eq!(after["misses"].as_u64().unwrap(), misses_before, "{after}");

    // clear 後の推論は (live スロット経由の再利用を含め) 必ず 1 本ぶん
    // hits / misses のどちらかに数えられる。prefix ストアへの再登録も起きる。
    let (status, body) = chat(&app, "cycle-a", 4).await;
    assert_eq!(status, StatusCode::OK, "post-clear chat: {body}");
    let (_, _, post) = get(&app, STATS).await;
    assert_stats_schema(&post, "post-clear stats");
    assert_counters_match_api(&post, "post-clear stats");
    assert!(
        post["hits"].as_u64().unwrap() + post["misses"].as_u64().unwrap()
            > hits_before + misses_before,
        "clear 後の推論がカウンタに載っていない: before = {warm}, after = {post}"
    );
    assert!(
        post["slots_used"].as_u64().unwrap() >= 1,
        "clear 後の推論で prefix エントリが再登録されていない: {post}"
    );
}

// ---------------------------------------------------------------------------
// 不正クエリ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_query_strings_are_ignored_on_both_admin_routes() {
    let _g = gate();
    let app = app();

    // 予算を固定するため、先に 1 本積んで基準を取る。
    let (status, body) = chat(&app, "query-base", 4).await;
    assert_eq!(status, StatusCode::OK, "warmup: {body}");
    let (_, _, base) = get(&app, STATS).await;
    assert_stats_schema(&base, "query base");
    let capacity = base["slots_capacity"].as_u64().unwrap();
    let used = base["slots_used"].as_u64().unwrap();
    assert!(used >= 1, "{base}");

    // 構文として壊れた / 未知 / 値を書き換えようとするクエリ。どれも
    // ハンドラは読まないので 200 で同じスキーマ、予算は変わらない。
    let huge = "k=v&".repeat(200).to_string();
    let queries = [
        "?",
        "?=",
        "?%",
        "?%zz=1",
        "?x=%FF&y=%00",
        "?slots_used=abc&limit=-1&offset=1e999",
        "?slots_capacity=0&slots_used=0&flush=1",
        "?verbose=true&format=xml&pretty=1",
        "?__proto__[polluted]=1&constructor=1",
        "?slots_used=999999999999999999999999999999",
    ];
    for q in queries {
        let uri = format!("{STATS}{q}");
        let (status, headers, v) = get(&app, &uri).await;
        let label = format!("GET {uri}");
        assert_eq!(status, StatusCode::OK, "{label}: {v}");
        assert_admin_headers(&headers, &label);
        assert_stats_schema(&v, &label);
        assert_counters_match_api(&v, &label);
        assert_eq!(v["slots_used"].as_u64().unwrap(), used, "{label}: {v}");
        assert_eq!(
            v["slots_capacity"].as_u64().unwrap(),
            capacity,
            "{label}: クエリで予算が変わった: {v}"
        );
    }
    let uri = format!("{STATS}?{huge}");
    let (status, _, v) = get(&app, &uri).await;
    assert_eq!(status, StatusCode::OK, "huge query: {v}");
    assert_stats_schema(&v, "huge query");

    // DELETE 側: クエリで flushed や予算を偽装できない。各回の直前の
    // slots_used を stats で読み、flushed がその実測値と一致すること。
    for q in [
        "?slots_capacity=0",
        "?flushed=999",
        "?slots_used=7",
        "?force=1&dry_run=1",
    ] {
        let (_, _, pre) = get(&app, STATS).await;
        assert_stats_schema(&pre, "pre-query delete");
        let remaining = pre["slots_used"].as_u64().unwrap();
        let uri = format!("{FLUSH}{q}");
        let (status, headers, v) = delete(&app, &uri).await;
        let label = format!("DELETE {uri}");
        assert_eq!(status, StatusCode::OK, "{label}: {v}");
        assert_admin_headers(&headers, &label);
        assert_flush_schema(&v, &label);
        assert_eq!(
            v["flushed"].as_u64().unwrap(),
            remaining,
            "{label}: クエリで flushed が偽装された: pre = {pre}, flush = {v}"
        );
        assert_eq!(v["slots_used"], 0, "{label}: {v}");
        assert_eq!(
            v["slots_capacity"].as_u64().unwrap(),
            capacity,
            "{label}: クエリで予算が変わった: {v}"
        );
    }

    // カウンタも動いていない。
    let (_, _, after) = get(&app, STATS).await;
    assert_stats_schema(&after, "after malformed queries");
    assert_eq!(after["hits"], base["hits"], "{after}");
    assert_eq!(after["misses"], base["misses"], "{after}");
}

// ---------------------------------------------------------------------------
// 不正ボディ (DELETE はボディを読まない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_bodies_never_override_flush_counts() {
    let _g = gate();
    let app = app();

    for text in ["body-a", "body-b"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, base) = get(&app, STATS).await;
    assert_stats_schema(&base, "body base");
    let used = base["slots_used"].as_u64().unwrap();
    assert!(used >= 1, "{base}");
    let capacity = base["slots_capacity"].as_u64().unwrap();

    // 壊れた JSON を載せた DELETE でも、実測どおり used 件を捨てる。
    let (status, headers, bytes) = send(
        &app,
        req_raw(
            "DELETE",
            FLUSH,
            &[("content-type", "application/json")],
            Some(b"{not json".to_vec()),
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    assert_admin_headers(&headers, "malformed json delete");
    let v = json_of(&bytes);
    assert_flush_schema(&v, "malformed json delete");
    assert_eq!(
        v["flushed"].as_u64().unwrap(),
        used,
        "壊れたボディが flushed を書き換えた: base = {base}, flush = {v}"
    );
    assert_eq!(v["slots_used"], 0, "{v}");

    // ボディで応答値を偽装しようとしても無視される (キャッシュは空のまま)。
    let fake = json!({"flushed": 999, "slots_used": 7, "slots_capacity": 1});
    for body in [
        fake.to_string().into_bytes(),
        b"[]".to_vec(),
        b"\"string\"".to_vec(),
        b"null".to_vec(),
        format!("{}{}", "[".repeat(200), "]".repeat(200)).into_bytes(),
    ] {
        let (status, headers, bytes) = send(
            &app,
            req_raw(
                "DELETE",
                FLUSH,
                &[("content-type", "application/json")],
                Some(body),
                None,
            ),
        )
        .await;
        let label = format!("fake-body delete ({})", bytes.len());
        assert_eq!(status, StatusCode::OK, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        let v = json_of(&bytes);
        assert_flush_schema(&v, &label);
        assert_eq!(v["flushed"], 0, "{label}: {v}");
        assert_eq!(v["slots_used"], 0, "{label}: {v}");
        assert_eq!(
            v["slots_capacity"].as_u64().unwrap(),
            capacity,
            "{label}: ボディで予算が変わった: {v}"
        );
    }

    // text/plain のゴミボディも同様。
    let (status, _, bytes) = send(
        &app,
        req_raw(
            "DELETE",
            FLUSH,
            &[("content-type", "text/plain")],
            Some(b"\x00\x01garbage".to_vec()),
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    assert_flush_schema(&json_of(&bytes), "text/plain delete");

    // GET stats に壊れたボディを載せても無視され、スキーマは不変。
    let (status, _, bytes) = send(
        &app,
        req_raw(
            "GET",
            STATS,
            &[("content-type", "application/json")],
            Some(b"{broken".to_vec()),
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    assert_stats_schema(&json_of(&bytes), "GET with malformed body");
}

/// 宣言サイズが上限を超えるボディは 413 で止まり、flush は走らない。
/// 宣言の無い (chunked 相当) ボディはハンドラが読まないので無視される。
#[tokio::test]
async fn oversized_declared_body_is_rejected_before_flush() {
    let _g = gate();
    const LIMIT: usize = 1024;
    let state = state_with_model(None, Box::new(DummyModel));
    let app = app_with_body_limit(state, LIMIT);

    for text in ["limit-a", "limit-b"] {
        let (status, body) = chat(&app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "chat: {body}");
    }
    let (_, _, base) = get(&app, STATS).await;
    assert_stats_schema(&base, "limit base");
    let used = base["slots_used"].as_u64().unwrap();
    assert!(used >= 1, "{base}");

    // 上限 + 1 を宣言した DELETE は 413。管理パスなので no-store も付く。
    let oversize = vec![b'a'; LIMIT + 1];
    let (status, headers, bytes) = send(
        &app,
        req_raw(
            "DELETE",
            FLUSH,
            &[("content-type", "application/json")],
            Some(oversize.clone()),
            Some(oversize.len()),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{bytes:?}");
    assert_admin_headers(&headers, "oversized delete");
    let v = json_of(&bytes);
    // task 3844: `/v1/cache` は OpenAI 系の封筒。
    assert!(v["error"].is_object(), "413 の封筒: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "413: {v}");

    // 副作用なし: エントリもカウンタも残っている。
    let (_, _, after_413) = get(&app, STATS).await;
    assert_stats_schema(&after_413, "after 413");
    assert_eq!(
        after_413["slots_used"].as_u64().unwrap(),
        used,
        "{after_413}"
    );
    assert_eq!(after_413["hits"], base["hits"], "{after_413}");
    assert_eq!(after_413["misses"], base["misses"], "{after_413}");

    // 宣言の無い巨大ボディは上限層を通り抜けるが、ハンドラが読まないので
    // 通常の DELETE として動く (panic も 413 も起きない)。
    let (status, _, bytes) = send(
        &app,
        req_raw(
            "DELETE",
            FLUSH,
            &[("content-type", "application/json")],
            Some(oversize),
            None,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    let v = json_of(&bytes);
    assert_flush_schema(&v, "undeclared oversized delete");
    assert_eq!(v["flushed"].as_u64().unwrap(), used, "{v}");
    assert_eq!(v["slots_used"], 0, "{v}");
}

// ---------------------------------------------------------------------------
// 認証: API キー設定時 vs 開放時
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_is_enforced_on_all_admin_routes_when_key_configured() {
    let _g = gate();
    // カンマ区切りの複数キー。前後の空白は無視される。
    let keys = "alpha-2749, beta-2749";
    let app = app_with(Some(keys));

    // (ヘッダ列, 期待ステータス)
    let cases: Vec<(Vec<(&str, &str)>, StatusCode)> = vec![
        (vec![], StatusCode::UNAUTHORIZED),
        (vec![("x-api-key", "alpha-2749")], StatusCode::OK),
        (vec![("x-api-key", " beta-2749 ")], StatusCode::OK),
        (vec![("authorization", "Bearer alpha-2749")], StatusCode::OK),
        (vec![("authorization", "bearer beta-2749")], StatusCode::OK),
        (vec![("x-api-key", "ALPHA-2749")], StatusCode::UNAUTHORIZED),
        (vec![("x-api-key", "")], StatusCode::UNAUTHORIZED),
        (vec![("authorization", "Bearer")], StatusCode::UNAUTHORIZED),
        (
            vec![("authorization", "Basic alpha-2749")],
            StatusCode::UNAUTHORIZED,
        ),
        (
            vec![("x-api-key", "wrong"), ("authorization", "Bearer wrong")],
            StatusCode::UNAUTHORIZED,
        ),
        (
            vec![
                ("x-api-key", "wrong"),
                ("authorization", "Bearer alpha-2749"),
            ],
            StatusCode::OK,
        ),
    ];

    for (headers, want) in &cases {
        let label = format!("GET {STATS} ({headers:?})");
        let (status, h, bytes) = send(&app, req_raw("GET", STATS, headers, None, None)).await;
        assert_eq!(status, *want, "{label}: {bytes:?}");
        assert_admin_headers(&h, &label);
        if *want == StatusCode::UNAUTHORIZED {
            assert_auth_error(&bytes, &label);
        } else {
            assert_stats_schema(&json_of(&bytes), &label);
        }

        let label = format!("DELETE {FLUSH} ({headers:?})");
        let (status, h, bytes) = send(&app, req_raw("DELETE", FLUSH, headers, None, None)).await;
        assert_eq!(status, *want, "{label}: {bytes:?}");
        assert_admin_headers(&h, &label);
        if *want == StatusCode::UNAUTHORIZED {
            assert_auth_error(&bytes, &label);
        } else {
            assert_flush_schema(&json_of(&bytes), &label);
        }

        // KV 管理情報を返す /api/show と /api/ps も同じ鍵で守られる。
        let show_body = br#"{"model":"denno-test"}"#.to_vec();
        let label = format!("POST {SHOW} ({headers:?})");
        let mut show_headers: Vec<(&str, &str)> = headers.clone();
        show_headers.push(("content-type", "application/json"));
        let (status, _, bytes) = send(
            &app,
            req_raw("POST", SHOW, &show_headers, Some(show_body), None),
        )
        .await;
        assert_eq!(status, *want, "{label}: {bytes:?}");
        if *want == StatusCode::UNAUTHORIZED {
            let v = json_of(&bytes);
            assert!(v["error"].is_string(), "{label}: {v}");
            assert!(
                !String::from_utf8_lossy(&bytes).contains("alpha-2749"),
                "{label}: 401 本文に鍵が漏れた"
            );
        }

        let label = format!("GET {PS} ({headers:?})");
        let (status, _, bytes) = send(&app, req_raw("GET", PS, headers, None, None)).await;
        assert_eq!(status, *want, "{label}: {bytes:?}");
        if *want == StatusCode::UNAUTHORIZED {
            let v = json_of(&bytes);
            assert!(v["error"].is_string(), "{label}: {v}");
        }
    }
}

#[tokio::test]
async fn open_mode_accepts_any_or_no_credentials() {
    let _g = gate();
    let app = app();

    let cases: Vec<Vec<(&str, &str)>> = vec![
        vec![],
        vec![("x-api-key", "")],
        vec![("x-api-key", "anything")],
        vec![("authorization", "Bearer wrong")],
        vec![("authorization", "Basic nonsense")],
        vec![("x-api-key", "wrong"), ("authorization", "Bearer wrong")],
    ];
    for headers in &cases {
        let (status, h, bytes) = send(&app, req_raw("GET", STATS, headers, None, None)).await;
        let label = format!("open GET {STATS} ({headers:?})");
        assert_eq!(status, StatusCode::OK, "{label}: {bytes:?}");
        assert_admin_headers(&h, &label);
        assert_stats_schema(&json_of(&bytes), &label);

        let (status, h, bytes) = send(&app, req_raw("DELETE", FLUSH, headers, None, None)).await;
        let label = format!("open DELETE {FLUSH} ({headers:?})");
        assert_eq!(status, StatusCode::OK, "{label}: {bytes:?}");
        assert_admin_headers(&h, &label);
        assert_flush_schema(&json_of(&bytes), &label);

        let mut show_headers: Vec<(&str, &str)> = headers.clone();
        show_headers.push(("content-type", "application/json"));
        let (status, _, bytes) = send(
            &app,
            req_raw(
                "POST",
                SHOW,
                &show_headers,
                Some(br#"{"model":"denno-test"}"#.to_vec()),
                None,
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "open POST {SHOW} ({headers:?}): {bytes:?}"
        );

        let (status, _, bytes) = send(&app, req_raw("GET", PS, headers, None, None)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "open GET {PS} ({headers:?}): {bytes:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// KV スロット数の整合 (stats と /api/show)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn kv_slot_count_is_consistent_across_admin_inspection_routes() {
    let _g = gate();
    let app = app();

    let (status, _, stats) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{stats}");
    assert_stats_schema(&stats, "kv consistency stats");
    let kv_slots = stats["kv_slots"].as_u64().unwrap();
    assert!(kv_slots > 0, "kv_slots が 0: {stats}");

    let (status, _, bytes) = send(
        &app,
        req("POST", SHOW, None, Some(json!({"model": "denno-test"}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    let show = json_of(&bytes);
    assert_eq!(
        show["model_info"]["denno.kv_slot_count"].as_u64().unwrap(),
        kv_slots,
        "stats.kv_slots と /api/show の kv_slot_count が不一致: stats = {stats}, show = {show}"
    );

    // 空のまま推論を挟んでも KV スロット数は不変 (prefix エントリとは別)。
    let (status, body) = chat(&app, "kv-consistency", 4).await;
    assert_eq!(status, StatusCode::OK, "chat: {body}");
    let (_, _, after) = get(&app, STATS).await;
    assert_stats_schema(&after, "after chat");
    assert_eq!(after["kv_slots"].as_u64().unwrap(), kv_slots, "{after}");
}

// ---------------------------------------------------------------------------
// 認証付き clear + 推論の同時実行
// ---------------------------------------------------------------------------

/// EOS を出さない決定論モデル。`max_tokens` まで走るので生成の in-flight
/// 窓が広く、管理呼び出しと確実に重なる。
struct NeverEosModel {
    ctx: usize,
}

impl Model for NeverEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let mut peak = (last + 1) % DUMMY_VOCAB;
        if peak as u32 == DUMMY_EOS {
            peak = (peak + 1) % DUMMY_VOCAB;
        }
        let mut second = (peak + 1) % DUMMY_VOCAB;
        if second as u32 == DUMMY_EOS {
            second = (second + 1) % DUMMY_VOCAB;
        }
        logits[peak] = 5.0;
        logits[second] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

/// `in_flight` が `want` 以上になるまで期限付きで待つ (観測値のバリア)。
async fn wait_in_flight(state: &AppState, want: usize) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    while tokio::time::Instant::now() < deadline {
        if state.scheduler.in_flight() >= want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "生成が in-flight にならない (in_flight = {})",
        state.scheduler.in_flight()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_clear_and_inference_never_deadlocks_or_panics() {
    let _g = gate();
    let state = state_with_model(Some(KEY), Box::new(NeverEosModel { ctx: 8192 }));
    let app = denno_server::router(state.clone());

    // prefix エントリを積む (clear が実際に何か捨てる状態にする)。
    for _ in 0..2 {
        let (status, body) = chat(&app, "concurrent-warm", 8).await;
        assert_eq!(status, StatusCode::OK, "warmup: {body}");
    }
    let (_, _, base) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_stats_schema(&base, "concurrency base");
    let base_hits = base["hits"].as_u64().unwrap();
    let base_misses = base["misses"].as_u64().unwrap();

    let observed_busy = Arc::new(AtomicUsize::new(0));
    let admin_calls = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();

    // 推論: 長い生成を 4 本並列に流す。
    for _ in 0..4 {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..3 {
                let (status, body) = chat(&a, "concurrent-gen", 512).await;
                assert_eq!(status, StatusCode::OK, "chat: {body}");
            }
        }));
    }

    // 生成が実際に in-flight になってから管理呼び出しを始める。
    wait_in_flight(&state, 3).await;

    // 管理: stats と clear を交互に多重で叩く (認証付き)。
    for _ in 0..3 {
        let a = app.clone();
        let n = admin_calls.clone();
        let seen = observed_busy.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..30 {
                let (status, headers, stats) = get_auth(&a, STATS, ("x-api-key", KEY)).await;
                assert_eq!(status, StatusCode::OK, "stats: {stats}");
                assert_admin_headers(&headers, "concurrent stats");
                assert_stats_schema(&stats, "concurrent stats");
                seen.fetch_max(
                    stats["kv_slots_busy"].as_u64().unwrap() as usize,
                    Ordering::Relaxed,
                );

                let (status, headers, flushed) = delete_auth(&a, FLUSH, ("x-api-key", KEY)).await;
                assert_eq!(status, StatusCode::OK, "flush: {flushed}");
                assert_admin_headers(&headers, "concurrent flush");
                assert_flush_schema(&flushed, "concurrent flush");
                assert_eq!(flushed["slots_used"], 0, "{flushed}");
                n.fetch_add(1, Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        }));
    }

    // 誤った鍵は同時実行中でも 401 のまま (認証がキャッシュ操作に化けない)。
    {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..20 {
                let (status, _, bytes) =
                    send(&a, req("GET", STATS, Some(("x-api-key", "wrong")), None)).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{bytes:?}");
                assert_auth_error(&bytes, "concurrent bad auth GET");
                let (status, _, bytes) =
                    send(&a, req("DELETE", FLUSH, Some(("x-api-key", "wrong")), None)).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{bytes:?}");
                assert_auth_error(&bytes, "concurrent bad auth DELETE");
            }
        }));
    }

    // デッドロック検知: 全タスクを上限付きで待つ。panic は JoinError で出る。
    let all = async {
        for t in tasks {
            t.await
                .expect("タスクが panic した (panic / mutex poison / デッドロック)");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("clear と推論の同時実行が 120 秒以内に終わらない (デッドロック)");

    assert_eq!(
        admin_calls.load(Ordering::Relaxed),
        90,
        "管理呼び出しの回数が足りない"
    );
    assert!(
        observed_busy.load(Ordering::Relaxed) > 0,
        "推論 in-flight の瞬間を観測できなかった (kv_slots_busy が常に 0)"
    );

    // 事後: 最終 clear で 0 件。エンジンロックが poison していないこと
    // (stats が 200 を返せば `.lock().unwrap()` が通っている)。
    let (status, _, flushed) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{flushed}");
    assert_flush_schema(&flushed, "final flush");

    let (status, _, after) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after concurrency");
    assert_counters_match_api(&after, "after concurrency");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert!(
        after["hits"].as_u64().unwrap() >= base_hits,
        "hits が減った: base = {base}, after = {after}"
    );
    assert!(
        after["misses"].as_u64().unwrap() >= base_misses,
        "misses が減った: base = {base}, after = {after}"
    );
}
