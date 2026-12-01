//! Task 3064: prefix cache 管理エンドポイント (`GET /v1/cache/stats` /
//! `DELETE /v1/cache`) の同時実行・認証・メソッド制限・JSON 一貫性の監査。
//!
//! `admin_security_1746.rs` (基本の同時実行) と
//! `cache_admin_ops_edge_2254.rs` / `cache_admin_auth_edge_2529.rs`
//! (メソッド / 認証 / スキーマの静的な表) を補完し、ここでは **同時に**
//! 叩いたときの不変条件を固定する:
//!
//! - stats の読み出しと flush (LRU eviction による clear) が重なっても、
//!   どの stats 応答もキー集合・型・`hit_rate` の関係が崩れず、
//!   `slots_capacity` (LRU 予算) が 0 に落ちた中間状態を観測しない。
//!   flush は「予算 0 で全 eviction → 元の予算へ復元」を 1 つのエンジン
//!   ロック内で行うため、外から見える予算は常に元の値のまま。
//! - 複数の flush を同時に投げても、各エントリはちょうど 1 回だけ
//!   evict され、`flushed` の合計が直前の `slots_used` と一致する。
//! - 認証有効サーバでは、資格情報なし / 誤りの stats / flush を同時に
//!   投げても全て 401 で、本文に鍵が漏れず、キャッシュもカウンタも
//!   変化しない。
//! - 未許可メソッドは同時でも常に 405 (`error.code = "method_not_allowed"`)
//!   で、認証より手前・副作用なし。
//! - 生成 (chat) と管理呼び出しが重なってもデッドロックせず、完了後の
//!   flush でエントリは 0 に戻り、累積カウンタは単調のまま。
//!
//! カウンタはプロセス全体の累積 (Relaxed の原子) なので、このバイナリの
//! テストは `gate()` で直列化する (`cache_admin_926` と同じ方針)。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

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
const KEY: &str = "secret-3064";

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

async fn get_auth(app: &Router, uri: &str, auth: (&str, &str)) -> (StatusCode, HeaderMap, Value) {
    let (s, h, b) = send(app, req("GET", uri, Some(auth), None)).await;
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

/// stats の型・`hit_rate` の関係・`kv_slots_busy <= kv_slots` を検査する。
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
    let hits = v["hits"].as_u64().unwrap() as f64;
    let misses = v["misses"].as_u64().unwrap() as f64;
    let expected = if hits + misses == 0.0 {
        0.0
    } else {
        hits / (hits + misses)
    };
    assert!(
        (rate - expected).abs() < 1e-12,
        "{label}: hit_rate が hits/misses と一致しない: {v}"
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
    assert!(
        v["slots_capacity"].as_u64().unwrap() > 0,
        "{label}: slots_capacity が 0 (LRU 予算が消えた): {v}"
    );
}

/// 管理パスの応答は、成功でも 401 / 405 でも `no-store` / `nosniff`。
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
        v["error"]["message"].is_string(),
        "{label}: error.message が無い: {v}"
    );
    assert!(
        !String::from_utf8_lossy(bytes).contains(KEY),
        "{label}: 401 本文に鍵が漏れた"
    );
}

fn assert_method_error(bytes: &[u8], label: &str) {
    let v = json_of(bytes);
    assert_eq!(
        v["error"]["code"], "method_not_allowed",
        "{label}: 405 の封筒が変わった: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
}

/// 会話を 2 本積んで prefix エントリを作る。積めた本数を返す。
async fn warm_cache(app: &Router) -> u64 {
    for text in ["alpha-3064", "beta-3064"] {
        let (status, body) = chat(app, text, 4).await;
        assert_eq!(status, StatusCode::OK, "warmup chat: {body}");
    }
    let (status, _, stats) = get(app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{stats}");
    assert_stats_schema(&stats, "warmup stats");
    let used = stats["slots_used"].as_u64().unwrap();
    assert!(used >= 1, "prefix エントリが積まれていない: {stats}");
    used
}

// ---------------------------------------------------------------------------
// 同時 stats / clear: 予算が中間状態 (0) を露出しない
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_stats_and_flush_keep_schema_and_capacity() {
    let _g = gate();
    let app = app();

    let used_before = warm_cache(&app).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();

    let stats_calls = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();

    // stats 読み出し: flush と重なっても常に同じ形・同じ予算。
    for _ in 0..4 {
        let a = app.clone();
        let n = stats_calls.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..25 {
                let (status, headers, stats) = get(&a, STATS).await;
                assert_eq!(status, StatusCode::OK, "concurrent stats: {stats}");
                assert_admin_headers(&headers, "concurrent stats");
                assert_stats_schema(&stats, "concurrent stats");
                assert_eq!(
                    stats["slots_capacity"].as_u64().unwrap(),
                    capacity,
                    "flush 中に予算が変わって見えた: {stats}"
                );
                assert!(
                    stats["slots_used"].as_u64().unwrap() <= used_before,
                    "slots_used が直前の保持数を超えた: {stats}"
                );
                n.fetch_add(1, Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        }));
    }

    // flush: 同時に走っても応答は 3 キー固定・予算は元のまま・slots_used は 0。
    for _ in 0..2 {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..10 {
                let (status, headers, f) = delete(&a, FLUSH).await;
                assert_eq!(status, StatusCode::OK, "concurrent flush: {f}");
                assert_admin_headers(&headers, "concurrent flush");
                assert_flush_schema(&f, "concurrent flush");
                assert_eq!(f["slots_used"], 0, "flush 後に保持が残った: {f}");
                assert_eq!(
                    f["slots_capacity"].as_u64().unwrap(),
                    capacity,
                    "flush が予算を元に戻していない: {f}"
                );
                tokio::task::yield_now().await;
            }
        }));
    }

    let all = async {
        for t in tasks {
            t.await.expect("同時タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("同時 stats / flush が 120 秒以内に終わらない (デッドロック)");

    assert_eq!(stats_calls.load(Ordering::Relaxed), 100);

    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after concurrent stats/flush");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert_eq!(after["slots_capacity"].as_u64().unwrap(), capacity, "{after}");
}

// ---------------------------------------------------------------------------
// 同時 clear: 各エントリはちょうど 1 回だけ evict される
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_flushes_evict_each_entry_exactly_once() {
    let _g = gate();
    let app = app();

    let used_before = warm_cache(&app).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();

    // 8 本の flush を同時に投げ、各応答の flushed を合計する。エンジンロックで
    // 直列化されるので、エントリを持つのは最初の 1 本だけで、残りは 0 を返す。
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            let (status, headers, f) = delete(&a, FLUSH).await;
            assert_eq!(status, StatusCode::OK, "concurrent flush: {f}");
            assert_admin_headers(&headers, "concurrent flush");
            assert_flush_schema(&f, "concurrent flush");
            assert_eq!(f["slots_used"], 0, "flush 後に保持が残った: {f}");
            assert_eq!(
                f["slots_capacity"].as_u64().unwrap(),
                capacity,
                "flush が予算を元に戻していない: {f}"
            );
            f["flushed"].as_u64().unwrap()
        }));
    }

    let mut total_flushed = 0u64;
    for t in tasks {
        total_flushed += t.await.expect("flush タスクが panic した");
    }
    assert_eq!(
        total_flushed, used_before,
        "同時 flush の flushed 合計が保持数と一致しない (二重 evict か取りこぼし)"
    );

    // 事後は空で、予算も保持数も安定。
    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after concurrent flushes");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert_eq!(after["slots_capacity"].as_u64().unwrap(), capacity, "{after}");
}

// ---------------------------------------------------------------------------
// 同時 401: 未認証 / 誤資格情報はキャッシュもカウンタも動かさない
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_unauthenticated_calls_are_rejected_without_mutation() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // 認証済みで温める (chat は認証有効サーバなので鍵付きで流す)。
    let body = |text: &str| {
        json!({
            "model": "denno-test",
            "system": "You are a test.",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 4,
            "temperature": 0.0,
        })
    };
    for text in ["mut-alpha", "mut-beta"] {
        let (s, _, b) = send(
            &app,
            req("POST", "/v1/messages", Some(("x-api-key", KEY)), Some(body(text))),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "warmup: {}", String::from_utf8_lossy(&b));
    }
    let (status, _, before) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{before}");
    assert_stats_schema(&before, "before concurrent 401");
    let used_before = before["slots_used"].as_u64().unwrap();
    let hits_before = before["hits"].as_u64().unwrap();
    let misses_before = before["misses"].as_u64().unwrap();
    assert!(used_before >= 1, "{before}");

    let rejected = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();
    for _ in 0..4 {
        let a = app.clone();
        let n = rejected.clone();
        tasks.push(tokio::spawn(async move {
            for i in 0..10 {
                // 資格情報なし / 誤った x-api-key / 誤った Bearer を混ぜる。
                let auth: Option<(&str, &str)> = match i % 3 {
                    0 => None,
                    1 => Some(("x-api-key", "wrong-3064")),
                    _ => Some(("authorization", "Bearer wrong-3064")),
                };
                let (s, h, b) = send(&a, req("GET", STATS, auth, None)).await;
                assert_eq!(s, StatusCode::UNAUTHORIZED, "GET stats: {b:?}");
                assert_admin_headers(&h, "unauthenticated GET stats");
                assert_auth_error(&b, "unauthenticated GET stats");

                let (s, h, b) = send(&a, req("DELETE", FLUSH, auth, None)).await;
                assert_eq!(s, StatusCode::UNAUTHORIZED, "DELETE flush: {b:?}");
                assert_admin_headers(&h, "unauthenticated DELETE flush");
                assert_auth_error(&b, "unauthenticated DELETE flush");
                n.fetch_add(1, Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        }));
    }

    let all = async {
        for t in tasks {
            t.await.expect("401 タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("同時 401 呼び出しが 120 秒以内に終わらない");

    assert_eq!(rejected.load(Ordering::Relaxed), 40);

    // 未認証 DELETE は 1 本もキャッシュを消していない。
    let (status, _, after) = get_auth(&app, STATS, ("authorization", "Bearer secret-3064")).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after concurrent 401");
    assert_eq!(after["slots_used"].as_u64().unwrap(), used_before, "{after}");
    assert_eq!(after["hits"], hits_before, "{after}");
    assert_eq!(after["misses"], misses_before, "{after}");

    // 認証済み DELETE なら今度も実際に消える。
    let (status, _, f) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "authorized delete after 401s");
    assert_eq!(f["flushed"].as_u64().unwrap(), used_before, "{f}");
    assert_eq!(f["slots_used"], 0, "{f}");
}

// ---------------------------------------------------------------------------
// 同時 405: 未許可メソッドは認証より手前で返り、副作用なし
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_wrong_methods_return_405_without_side_effects() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // 認証有効サーバだが、405 は認証より手前なので鍵なしで温められない。
    // chat は認証が要るため鍵付きで流す。
    let body = json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "m405"}],
        "max_tokens": 4,
        "temperature": 0.0,
    });
    for _ in 0..2 {
        let (s, _, b) = send(
            &app,
            req("POST", "/v1/messages", Some(("x-api-key", KEY)), Some(body.clone())),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "warmup: {}", String::from_utf8_lossy(&b));
    }
    let (status, _, before) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{before}");
    assert_stats_schema(&before, "before concurrent 405");
    let used_before = before["slots_used"].as_u64().unwrap();
    let hits_before = before["hits"].as_u64().unwrap();
    let misses_before = before["misses"].as_u64().unwrap();
    assert!(used_before >= 1, "{before}");

    // (メソッド, パス)。HEAD flush も 405 (HEAD は GET ルートにだけ付く)。
    let cases: &[(&str, &str)] = &[
        ("POST", STATS),
        ("PUT", STATS),
        ("PATCH", STATS),
        ("DELETE", STATS),
        ("GET", FLUSH),
        ("HEAD", FLUSH),
        ("POST", FLUSH),
        ("PUT", FLUSH),
        ("PATCH", FLUSH),
    ];
    // 鍵なし / 正しい鍵 / 誤った鍵を混ぜても 405 のまま。
    let auths: &[Option<(&str, &str)>] = &[
        None,
        Some(("x-api-key", KEY)),
        Some(("x-api-key", "wrong-3064")),
    ];

    let calls = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();
    for worker in 0..4 {
        let a = app.clone();
        let n = calls.clone();
        tasks.push(tokio::spawn(async move {
            for round in 0..6 {
                let (method, uri) = cases[(worker + round) % cases.len()];
                let auth = auths[(worker + round) % auths.len()];
                let with_body = matches!(method, "POST" | "PUT" | "PATCH");
                let payload = with_body.then(|| json!({"flush": true}));
                let (s, h, b) = send(&a, req(method, uri, auth, payload)).await;
                let label = format!("{method} {uri} (auth = {})", auth.is_some());
                assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{label}: {b:?}");
                assert_admin_headers(&h, &label);
                // HEAD 405 は既存のメソッド表テストと同じく本文の有無を固定しない
                // (axum の 405 フォールバックは HEAD でも封筒を返す)。GET/POST 系
                // だけ封筒の形を検査する。
                if method != "HEAD" {
                    assert_method_error(&b, &label);
                }
                n.fetch_add(1, Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        }));
    }

    let all = async {
        for t in tasks {
            t.await.expect("405 タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("同時 405 呼び出しが 120 秒以内に終わらない");

    assert_eq!(calls.load(Ordering::Relaxed), 24);

    // 405 は flush もカウンタも動かしていない。
    let (status, _, after) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after concurrent 405");
    assert_eq!(after["slots_used"].as_u64().unwrap(), used_before, "{after}");
    assert_eq!(after["hits"], hits_before, "{after}");
    assert_eq!(after["misses"], misses_before, "{after}");

    // 正規 DELETE は今度も実際に消える。
    let (status, _, f) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_eq!(f["flushed"].as_u64().unwrap(), used_before, "{f}");
    assert_eq!(f["slots_used"], 0, "{f}");
}

// ---------------------------------------------------------------------------
// 生成と管理呼び出しの重なり
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_generation_and_admin_calls_stay_consistent() {
    let _g = gate();
    let app = app();

    warm_cache(&app).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();
    let base_hits = base["hits"].as_u64().unwrap();
    let base_misses = base["misses"].as_u64().unwrap();

    let mut tasks = Vec::new();

    // 管理: stats と flush を交互に。
    for _ in 0..3 {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..15 {
                let (s, _, stats) = get(&a, STATS).await;
                assert_eq!(s, StatusCode::OK, "stats: {stats}");
                assert_stats_schema(&stats, "concurrent stats");
                let (s, _, f) = delete(&a, FLUSH).await;
                assert_eq!(s, StatusCode::OK, "flush: {f}");
                assert_flush_schema(&f, "concurrent flush");
                tokio::task::yield_now().await;
            }
        }));
    }

    // 生成: 管理呼び出しと重なるように短い生成を流す。
    for i in 0..2 {
        let a = app.clone();
        tasks.push(tokio::spawn(async move {
            for round in 0..3 {
                let text = format!("gen-{i}-{round}");
                let (s, out) = chat(&a, &text, 4).await;
                assert_eq!(s, StatusCode::OK, "chat: {out}");
                assert!(
                    out["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
                    "生成が空: {out}"
                );
            }
        }));
    }

    let all = async {
        for t in tasks {
            t.await.expect("同時タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), all)
        .await
        .expect("生成と管理呼び出しが 120 秒以内に終わらない (デッドロック)");

    // 事後: flush して 0 件、カウンタは単調 (減らない)、予算は不変。
    let (status, _, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "final flush");
    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after generation overlap");
    assert_eq!(after["slots_used"], 0, "{after}");
    assert_eq!(after["slots_capacity"].as_u64().unwrap(), capacity, "{after}");
    assert!(after["hits"].as_u64().unwrap() >= base_hits, "{after}");
    assert!(after["misses"].as_u64().unwrap() >= base_misses, "{after}");

    // 実装のカウンタ読み出しと一致する (別経路の値が混ざっていない)。
    let (hits, misses, _reused) = denno_server::prefix_cache_counters();
    assert_eq!(after["hits"].as_u64().unwrap(), hits, "{after}");
    assert_eq!(after["misses"].as_u64().unwrap(), misses, "{after}");
}
