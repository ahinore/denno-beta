//! Task 3341: prefix cache 管理 (`GET /v1/cache/stats` / `DELETE /v1/cache`) の
//! **同時生成・認証有無・drain 中・連続 clear** の競合監査。
//!
//! 既存テストとの役割分担:
//! - `cache_admin_edge_1119.rs` / `cache_admin_concurrency_3064.rs`: 推論中の
//!   多重呼び出しと、同時 stats / flush の基本不変条件。
//! - `cache_admin_edges_2749.rs`: 空 / 充填 / 連続 clear / 不正入力。
//! - `drain_idempotent_edge_2539.rs`: drain 中のルート行列 (200 / 503)。
//! - ここでは上記を横断し、**実際に生成が in-flight の窓の中で** stats / clear を
//!   認証有効 / 無効の両方で叩き、drain を途中で立てたときの挙動まで固定する。
//!
//! 固定する契約 (実装は `src/lib.rs` の `cache_stats` / `cache_flush` /
//! `check_auth` / `reject_if_draining`、`src/scheduler.rs`):
//!
//! - `/v1/cache/clear` という別名ルートは存在しない (404 `unknown_route`)。
//!   キャッシュを消すのは `DELETE /v1/cache` だけ。
//! - 生成が in-flight の最中でも stats / clear は 200 で、stats は 8 キー固定、
//!   clear は 3 キー固定、`slots_capacity` は中間状態 (0) を露出しない。
//!   管理呼び出しはデッドロックせず、完了後の生成出力も空でない。
//! - 認証有効サーバでは、生成中に投げた資格情報なし / 誤りの stats / clear は
//!   全て 401 で、キャッシュも累積カウンタも動かさない (鍵も漏れない)。
//! - clear を何度重ねても 2 回目以降は `flushed = 0` で、予算は不変。
//! - drain 中でも stats / clear は 200 のまま (生成系だけ 503
//!   `overloaded_error`)。認証は drain 中も同じく効く。
//! - 生成中に drain を立てても、走っている生成は完走し、管理呼び出しは
//!   デッドロックしない。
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
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_EOS, DUMMY_VOCAB};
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
/// 存在しない別名 (監査対象)。
const CLEAR_ALIAS: &str = "/v1/cache/clear";
const KEY: &str = "secret-3341";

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

fn app_with_state(api_key: Option<&str>, model: Box<dyn Model>) -> (Router, Arc<AppState>) {
    let state = state_with_model(api_key, model);
    let app = denno_server::router(state.clone());
    (app, state)
}

fn app_with(api_key: Option<&str>) -> Router {
    app_with_state(api_key, Box::new(DummyModel)).0
}

fn app() -> Router {
    app_with(None)
}

/// EOS を出さない決定論モデル。`max_tokens` (サーバ側で 4096 に clamp) まで
/// 走り続けるので、生成 1 本の in-flight 窓が長くなる。管理呼び出しを
/// 「生成が実際に in-flight になった」バリアの後ろに置くための fixture。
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
        // 直近トークン +1 をピークにするが EOS は避ける (max_tokens まで走る)。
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

/// `in_flight` が `want` 以上になるまで期限付きで待つ (時間ではなく観測値のバリア)。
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

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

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
            None,
            Some(chat_body(text, max_tokens)),
        ),
    )
    .await;
    (s, json_of(&b))
}

async fn chat_auth(app: &Router, text: &str, max_tokens: u32) -> (StatusCode, Value) {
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
        "{label}: slots_capacity が 0 (flush が予算を戻していない): {v}"
    );
}

/// 管理パスの応答は、成功でも 401 / 404 / 405 でも `nosniff`。
/// 成功 / 401 はさらに `no-store` (管理情報を共有キャッシュに残さない)。
fn assert_admin_headers(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: nosniff が無い"
    );
}

fn assert_no_store(headers: &HeaderMap, label: &str) {
    assert_eq!(
        hdr(headers, "cache-control").as_deref(),
        Some("no-store"),
        "{label}: cache-control が no-store でない"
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

/// 会話を 2 本積んで prefix エントリを作る。積めた本数を返す。
async fn warm_cache(app: &Router, auth: bool) -> u64 {
    for text in ["alpha-3341", "beta-3341"] {
        let (status, body) = if auth {
            chat_auth(app, text, 4).await
        } else {
            chat(app, text, 4).await
        };
        assert_eq!(status, StatusCode::OK, "warmup chat: {body}");
    }
    let (status, _, stats) = if auth {
        get_auth(app, STATS, ("x-api-key", KEY)).await
    } else {
        get(app, STATS).await
    };
    assert_eq!(status, StatusCode::OK, "{stats}");
    assert_stats_schema(&stats, "warmup stats");
    let used = stats["slots_used"].as_u64().unwrap();
    assert!(used >= 1, "prefix エントリが積まれていない: {stats}");
    used
}

// ---------------------------------------------------------------------------
// 1. `/v1/cache/clear` は別名ルートではない (404 で副作用なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cache_clear_alias_is_unknown_route_and_does_not_mutate() {
    let _g = gate();
    let app = app();

    let used_before = warm_cache(&app, false).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();

    // GET / DELETE / POST のどれでも 404 `unknown_route`。管理ヘッダは nosniff。
    for method in ["GET", "DELETE", "POST"] {
        let (status, headers, bytes) = send(&app, req(method, CLEAR_ALIAS, None, None)).await;
        let label = format!("{method} {CLEAR_ALIAS}");
        assert_eq!(status, StatusCode::NOT_FOUND, "{label}: {bytes:?}");
        assert_admin_headers(&headers, &label);
        let v = json_of(&bytes);
        assert_eq!(v["error"]["code"], "unknown_route", "{label}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
    }

    // 別名を叩いてもキャッシュは消えない。
    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after alias probes");
    assert_eq!(
        after["slots_used"].as_u64().unwrap(),
        used_before,
        "別名ルートがキャッシュを消した: {after}"
    );
    assert_eq!(
        after["slots_capacity"].as_u64().unwrap(),
        capacity,
        "{after}"
    );

    // 正規の DELETE /v1/cache だけが消す。
    let (status, _, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "canonical clear");
    assert_eq!(f["flushed"].as_u64().unwrap(), used_before, "{f}");
}

// ---------------------------------------------------------------------------
// 2. 同時生成 + stats / clear (認証なし)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stats_and_clear_race_active_generation_without_auth() {
    let _g = gate();
    let (app, state) = app_with_state(None, Box::new(NeverEosModel { ctx: 8192 }));

    let used_before = warm_cache(&app, false).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();

    // 生成: 4 本並列 x 8 リクエスト (各 1024 ステップ)。
    let mut gens = Vec::new();
    for i in 0..4 {
        let a = app.clone();
        gens.push(tokio::spawn(async move {
            let mut out = Vec::new();
            for j in 0..8 {
                out.push(chat(&a, &format!("gen-{i}-{j}"), 1024).await);
            }
            out
        }));
    }

    // 観測バリア: 4 本が実際に in-flight に載るまで待つ。
    wait_in_flight(&state, 4).await;

    // 管理: stats と clear を交互に多重で叩く。clear は常に「直後 0 件」。
    let observed_busy = Arc::new(AtomicUsize::new(0));
    let stats_calls = Arc::new(AtomicUsize::new(0));
    let mut admins = Vec::new();
    for _ in 0..4 {
        let a = app.clone();
        let seen = observed_busy.clone();
        let n = stats_calls.clone();
        admins.push(tokio::spawn(async move {
            for _ in 0..40 {
                let (status, headers, stats) = get(&a, STATS).await;
                assert_eq!(status, StatusCode::OK, "stats: {stats}");
                assert_admin_headers(&headers, "concurrent stats");
                assert_no_store(&headers, "concurrent stats");
                assert_stats_schema(&stats, "concurrent stats");
                assert_eq!(
                    stats["slots_capacity"].as_u64().unwrap(),
                    capacity,
                    "生成中に予算が変わって見えた: {stats}"
                );
                seen.fetch_max(
                    stats["kv_slots_busy"].as_u64().unwrap_or(0) as usize,
                    Ordering::Relaxed,
                );
                n.fetch_add(1, Ordering::Relaxed);

                let (status, headers, f) = delete(&a, FLUSH).await;
                assert_eq!(status, StatusCode::OK, "clear: {f}");
                assert_admin_headers(&headers, "concurrent clear");
                assert_no_store(&headers, "concurrent clear");
                assert_flush_schema(&f, "concurrent clear");
                assert_eq!(f["slots_used"], 0, "clear 後に保持が残った: {f}");
                assert_eq!(
                    f["slots_capacity"].as_u64().unwrap(),
                    capacity,
                    "clear が予算を元に戻していない: {f}"
                );
                tokio::task::yield_now().await;
            }
        }));
    }

    // デッドロック検知: 管理呼び出しを上限付きで待つ。
    let admins_all = async {
        for a in admins {
            a.await.expect("管理タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), admins_all)
        .await
        .expect("生成中の stats / clear がデッドロックした (120 秒超過)");

    assert_eq!(stats_calls.load(Ordering::Relaxed), 160);
    assert!(
        observed_busy.load(Ordering::Relaxed) > 0,
        "生成 in-flight の瞬間を観測できなかった (kv_slots_busy が常に 0)"
    );

    // 生成を回収: 出力は空でなく、1 本も失敗していない。
    let gens_all = async {
        for g in gens {
            let outs = g.await.expect("生成タスクが panic した");
            for (status, body) in outs {
                assert_eq!(status, StatusCode::OK, "生成が失敗: {body}");
                assert!(
                    body["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
                    "生成が空: {body}"
                );
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(120), gens_all)
        .await
        .expect("生成が 120 秒以内に完了しない");

    // 事後: 累積カウンタは単調、最後に 1 回 clear すれば 0 件。
    let (status, _, after) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after generation");
    assert!(
        after["hits"].as_u64().unwrap() + after["misses"].as_u64().unwrap() >= used_before,
        "生成がカウンタに載っていない: {after}"
    );
    let (status, _, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "final clear");
    assert_eq!(f["slots_used"], 0, "{f}");
    assert_eq!(f["slots_capacity"].as_u64().unwrap(), capacity, "{f}");
}

// ---------------------------------------------------------------------------
// 3. 認証有効: 生成中に投げた未認証 stats / clear は 401 で無変化
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auth_enabled_rejects_admin_calls_during_generation() {
    let _g = gate();
    let (app, state) = app_with_state(Some(KEY), Box::new(NeverEosModel { ctx: 8192 }));

    // 認証付きで温める (chat は鍵付きで流す)。
    for text in ["auth-alpha", "auth-beta"] {
        let (s, body) = chat_auth(&app, text, 4).await;
        assert_eq!(s, StatusCode::OK, "warmup: {body}");
    }
    let (status, _, before) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{before}");
    assert_stats_schema(&before, "before 401 storm");
    let used_before = before["slots_used"].as_u64().unwrap();
    let hits_before = before["hits"].as_u64().unwrap();
    let misses_before = before["misses"].as_u64().unwrap();
    assert!(used_before >= 1, "{before}");

    // 生成は認証付きで 4 本並列。
    let mut gens = Vec::new();
    for i in 0..4 {
        let a = app.clone();
        gens.push(tokio::spawn(async move {
            let mut out = Vec::new();
            for j in 0..8 {
                out.push(chat_auth(&a, &format!("ag-{i}-{j}"), 1024).await);
            }
            out
        }));
    }
    wait_in_flight(&state, 4).await;

    // 管理: 資格情報なし / 誤 x-api-key / 誤 Bearer を混ぜて stats / clear。
    let rejected = Arc::new(AtomicUsize::new(0));
    let mut admins = Vec::new();
    for _ in 0..4 {
        let a = app.clone();
        let n = rejected.clone();
        admins.push(tokio::spawn(async move {
            for i in 0..10 {
                let auth: Option<(&str, &str)> = match i % 3 {
                    0 => None,
                    1 => Some(("x-api-key", "wrong-3341")),
                    _ => Some(("authorization", "Bearer wrong-3341")),
                };
                let (s, h, b) = send(&a, req("GET", STATS, auth, None)).await;
                assert_eq!(s, StatusCode::UNAUTHORIZED, "GET stats: {b:?}");
                assert_admin_headers(&h, "unauth stats");
                assert_no_store(&h, "unauth stats");
                assert_auth_error(&b, "unauth stats");

                let (s, h, b) = send(&a, req("DELETE", FLUSH, auth, None)).await;
                assert_eq!(s, StatusCode::UNAUTHORIZED, "DELETE clear: {b:?}");
                assert_admin_headers(&h, "unauth clear");
                assert_no_store(&h, "unauth clear");
                assert_auth_error(&b, "unauth clear");
                n.fetch_add(1, Ordering::Relaxed);
                tokio::task::yield_now().await;
            }
        }));
    }

    let admins_all = async {
        for a in admins {
            a.await.expect("401 タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), admins_all)
        .await
        .expect("生成中の 401 バーストが 120 秒以内に終わらない");
    assert_eq!(rejected.load(Ordering::Relaxed), 40);

    // 生成を回収。
    let gens_all = async {
        for g in gens {
            let outs = g.await.expect("生成タスクが panic した");
            for (status, body) in outs {
                assert_eq!(status, StatusCode::OK, "生成が失敗: {body}");
                assert!(
                    body["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
                    "生成が空: {body}"
                );
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(120), gens_all)
        .await
        .expect("生成が 120 秒以内に完了しない");

    // 未認証 clear は 1 本も消していない: エントリは残り、カウンタは単調。
    let (status, _, after) =
        get_auth(&app, STATS, ("authorization", &format!("Bearer {KEY}"))).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_stats_schema(&after, "after 401 storm");
    assert!(
        after["slots_used"].as_u64().unwrap() >= 1,
        "未認証 clear がエントリを消した: {after}"
    );
    assert!(
        after["hits"].as_u64().unwrap() >= hits_before,
        "hits が減った: before = {before}, after = {after}"
    );
    assert!(
        after["misses"].as_u64().unwrap() >= misses_before,
        "misses が減った: before = {before}, after = {after}"
    );

    // 認証済み clear なら今度は実際に消える。
    let (status, _, f) = delete_auth(&app, FLUSH, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "authorized clear");
    assert!(f["flushed"].as_u64().unwrap() >= 1, "{f}");
    assert_eq!(f["slots_used"], 0, "{f}");
}

// ---------------------------------------------------------------------------
// 4. 生成中の連続 clear は冪等
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repeated_clear_during_generation_is_idempotent() {
    let _g = gate();
    let (app, state) = app_with_state(None, Box::new(NeverEosModel { ctx: 8192 }));

    let used_before = warm_cache(&app, false).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();

    let mut gens = Vec::new();
    for i in 0..4 {
        let a = app.clone();
        gens.push(tokio::spawn(async move {
            let mut out = Vec::new();
            for j in 0..8 {
                out.push(chat(&a, &format!("rep-{i}-{j}"), 1024).await);
            }
            out
        }));
    }
    wait_in_flight(&state, 4).await;

    // 8 本並列 x 8 回の連続 clear。全て 200 / 3 キー / slots_used=0 / 予算不変。
    let mut clears = Vec::new();
    for _ in 0..8 {
        let a = app.clone();
        clears.push(tokio::spawn(async move {
            let mut flushed = 0u64;
            for _ in 0..8 {
                let (status, headers, f) = delete(&a, FLUSH).await;
                assert_eq!(status, StatusCode::OK, "repeated clear: {f}");
                assert_admin_headers(&headers, "repeated clear");
                assert_no_store(&headers, "repeated clear");
                assert_flush_schema(&f, "repeated clear");
                assert_eq!(f["slots_used"], 0, "clear 後に保持が残った: {f}");
                assert_eq!(
                    f["slots_capacity"].as_u64().unwrap(),
                    capacity,
                    "clear が予算を変えた: {f}"
                );
                flushed += f["flushed"].as_u64().unwrap();
                tokio::task::yield_now().await;
            }
            flushed
        }));
    }

    let clears_all = async {
        let mut total = 0u64;
        for c in clears {
            total += c.await.expect("clear タスクが panic した");
        }
        total
    };
    let total_flushed = tokio::time::timeout(Duration::from_secs(120), clears_all)
        .await
        .expect("連続 clear が 120 秒以内に終わらない");
    assert!(
        total_flushed >= used_before,
        "連続 clear の flushed 合計が直前の保持数に届かない: {total_flushed} < {used_before}"
    );

    let gens_all = async {
        for g in gens {
            let outs = g.await.expect("生成タスクが panic した");
            for (status, body) in outs {
                assert_eq!(status, StatusCode::OK, "生成が失敗: {body}");
                assert!(
                    body["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
                    "生成が空: {body}"
                );
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(120), gens_all)
        .await
        .expect("生成が 120 秒以内に完了しない");

    // 完了後: 2 回目以降の clear は flushed=0 (冪等)。
    let (status, _, f1) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f1}");
    assert_flush_schema(&f1, "post-generation clear");
    assert_eq!(f1["slots_used"], 0, "{f1}");
    let (status, _, f2) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f2}");
    assert_flush_schema(&f2, "post-generation clear repeat");
    assert_eq!(f2["flushed"], 0, "空への再 clear が 0 でない: {f2}");
    assert_eq!(f2["slots_used"], 0, "{f2}");
    assert_eq!(f2["slots_capacity"].as_u64().unwrap(), capacity, "{f2}");
}

// ---------------------------------------------------------------------------
// 5. drain 中でも stats / clear は 200、認証は同じく効く
// ---------------------------------------------------------------------------

#[tokio::test]
async fn drain_active_keeps_admin_routes_available_and_idempotent() {
    let _g = gate();

    // app と state を同時に持つ形で組む。
    let (app, state) = app_with_state(None, Box::new(DummyModel));
    let used_before = warm_cache(&app, false).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();
    state.scheduler.lifecycle().begin_drain();

    // stats は drain 中も 200 / 8 キー / 予算不変。
    let (status, headers, stats) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "drain 中 stats: {stats}");
    assert_admin_headers(&headers, "drain 中 stats");
    assert_no_store(&headers, "drain 中 stats");
    assert_stats_schema(&stats, "drain 中 stats");
    assert_eq!(
        stats["slots_used"].as_u64().unwrap(),
        used_before,
        "{stats}"
    );
    assert_eq!(
        stats["slots_capacity"].as_u64().unwrap(),
        capacity,
        "{stats}"
    );
    assert_eq!(stats["kv_slots_busy"], 0, "drain 中に busy が残る: {stats}");

    // 生成系は 503 overloaded_error。
    let (status, _, bytes) = send(
        &app,
        req(
            "POST",
            "/v1/messages",
            None,
            Some(chat_body("drain-gen", 8)),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{bytes:?}");
    let v = json_of(&bytes);
    assert_eq!(v["error"]["type"], "overloaded_error", "{v}");
    assert_eq!(state.scheduler.pending(), 0, "拒否がキューに積まれた");

    // clear は drain 中でも 200。1 回目で全消し、以降は冪等。
    let (status, headers, first) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "drain 中 clear: {first}");
    assert_admin_headers(&headers, "drain 中 clear");
    assert_no_store(&headers, "drain 中 clear");
    assert_flush_schema(&first, "drain 中 clear");
    assert_eq!(first["flushed"].as_u64().unwrap(), used_before, "{first}");
    assert_eq!(first["slots_used"], 0, "{first}");
    assert_eq!(
        first["slots_capacity"].as_u64().unwrap(),
        capacity,
        "{first}"
    );
    for i in 0..5 {
        let (status, _, f) = delete(&app, FLUSH).await;
        assert_eq!(status, StatusCode::OK, "drain 中 clear {i}: {f}");
        assert_flush_schema(&f, "drain 中 clear repeat");
        assert_eq!(f["flushed"], 0, "drain 中 clear {i} が冪等でない: {f}");
        assert_eq!(f["slots_used"], 0, "{f}");
        assert_eq!(f["slots_capacity"].as_u64().unwrap(), capacity, "{f}");
    }

    // /ready は draining、stats は最後まで 200。
    let (status, _, ready) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{ready}");
    assert_eq!(ready["status"], "draining", "{ready}");
    let (status, _, final_stats) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{final_stats}");
    assert_stats_schema(&final_stats, "drain 中の最終 stats");
    assert_eq!(final_stats["slots_used"], 0, "{final_stats}");
}

#[tokio::test]
async fn drain_active_still_enforces_auth_on_admin_routes() {
    let _g = gate();
    let (app, state) = app_with_state(Some(KEY), Box::new(DummyModel));

    for text in ["drain-auth-a", "drain-auth-b"] {
        let (s, body) = chat_auth(&app, text, 4).await;
        assert_eq!(s, StatusCode::OK, "warmup: {body}");
    }
    let (status, _, base) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{base}");
    let used_before = base["slots_used"].as_u64().unwrap();
    assert!(used_before >= 1, "{base}");

    state.scheduler.lifecycle().begin_drain();

    // drain 中も未認証は 401 (認証は drain より先に効く)。
    let (s, h, b) = send(&app, req("GET", STATS, None, None)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{b:?}");
    assert_admin_headers(&h, "drain 中 unauth stats");
    assert_auth_error(&b, "drain 中 unauth stats");
    let (s, h, b) = send(
        &app,
        req("DELETE", FLUSH, Some(("x-api-key", "wrong")), None),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{b:?}");
    assert_admin_headers(&h, "drain 中 unauth clear");
    assert_auth_error(&b, "drain 中 unauth clear");

    // 未認証 clear でキャッシュは消えていない。
    let (status, _, mid) = get_auth(&app, STATS, ("x-api-key", KEY)).await;
    assert_eq!(status, StatusCode::OK, "{mid}");
    assert_eq!(mid["slots_used"].as_u64().unwrap(), used_before, "{mid}");

    // 認証済み clear は drain 中でも通る。
    let (status, _, f) =
        delete_auth(&app, FLUSH, ("authorization", &format!("Bearer {KEY}"))).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush_schema(&f, "drain 中 authorized clear");
    assert_eq!(f["flushed"].as_u64().unwrap(), used_before, "{f}");
    assert_eq!(f["slots_used"], 0, "{f}");
}

// ---------------------------------------------------------------------------
// 6. 生成の途中で drain を立てても、管理呼び出しと生成が破綻しない
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drain_begin_mid_generation_does_not_break_admin_races() {
    let _g = gate();
    let (app, state) = app_with_state(None, Box::new(NeverEosModel { ctx: 8192 }));

    let used_before = warm_cache(&app, false).await;
    let (_, _, base) = get(&app, STATS).await;
    let capacity = base["slots_capacity"].as_u64().unwrap();

    let mut gens = Vec::new();
    for i in 0..4 {
        let a = app.clone();
        gens.push(tokio::spawn(async move {
            let mut out = Vec::new();
            for j in 0..8 {
                out.push(chat(&a, &format!("dr-{i}-{j}"), 1024).await);
            }
            out
        }));
    }
    wait_in_flight(&state, 4).await;

    // 生成の途中で drain を立てる。
    state.scheduler.lifecycle().begin_drain();

    // 新規生成は 503。
    let (status, _, bytes) = send(
        &app,
        req("POST", "/v1/messages", None, Some(chat_body("dr-new", 8))),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{bytes:?}");
    assert_eq!(
        json_of(&bytes)["error"]["type"],
        "overloaded_error",
        "{bytes:?}"
    );

    // drain 中でも管理呼び出しは 200 を返し続ける。
    let mut admins = Vec::new();
    for _ in 0..4 {
        let a = app.clone();
        admins.push(tokio::spawn(async move {
            for _ in 0..20 {
                let (status, headers, stats) = get(&a, STATS).await;
                assert_eq!(status, StatusCode::OK, "drain 中 stats: {stats}");
                assert_admin_headers(&headers, "drain 中 stats");
                assert_stats_schema(&stats, "drain 中 stats");
                assert_eq!(
                    stats["slots_capacity"].as_u64().unwrap(),
                    capacity,
                    "{stats}"
                );
                let (status, _, f) = delete(&a, FLUSH).await;
                assert_eq!(status, StatusCode::OK, "drain 中 clear: {f}");
                assert_flush_schema(&f, "drain 中 clear");
                assert_eq!(f["slots_used"], 0, "{f}");
                tokio::task::yield_now().await;
            }
        }));
    }

    let admins_all = async {
        for a in admins {
            a.await.expect("管理タスクが panic した");
        }
    };
    tokio::time::timeout(Duration::from_secs(120), admins_all)
        .await
        .expect("drain 中の管理呼び出しがデッドロックした");

    // 走っていた生成は drain 後も完走する。drain 開始時点で in-flight だった
    // 4 本は 200 で完了し、drain 後に投入された残りは 503 overloaded_error。
    let gens_all = async {
        let mut completed = 0usize;
        for g in gens {
            let outs = g.await.expect("生成タスクが panic した");
            for (status, body) in outs {
                if status == StatusCode::OK {
                    assert!(
                        body["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
                        "生成が空: {body}"
                    );
                    completed += 1;
                } else {
                    assert_eq!(
                        status,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "想定外の生成応答: {body}"
                    );
                    assert_eq!(
                        body["error"]["type"], "overloaded_error",
                        "drain 後の生成が overloaded_error でない: {body}"
                    );
                }
            }
        }
        completed
    };
    let completed = tokio::time::timeout(Duration::from_secs(120), gens_all)
        .await
        .expect("drain 中に開始済みの生成が 120 秒以内に完了しない");
    assert!(
        completed >= 4,
        "drain 開始時に in-flight だった生成が完走しなかった (完了 {completed} 本)"
    );
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が漏れた");
    assert_eq!(state.scheduler.pending(), 0, "pending が漏れた");

    // 最後の clear 後は 0 件・予算不変。
    let (status, _, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_eq!(f["slots_used"], 0, "{f}");
    assert_eq!(f["slots_capacity"].as_u64().unwrap(), capacity, "{f}");
    let (status, _, final_stats) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{final_stats}");
    assert_stats_schema(&final_stats, "drain 移行後の stats");
    assert_eq!(final_stats["slots_used"], 0, "{final_stats}");
    assert_eq!(final_stats["kv_slots_busy"], 0, "{final_stats}");
    assert!(
        final_stats["hits"].as_u64().unwrap() + final_stats["misses"].as_u64().unwrap()
            >= used_before,
        "生成がカウンタに載っていない: {final_stats}"
    );
}
