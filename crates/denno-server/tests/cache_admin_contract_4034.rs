//! Task 4034: prefix cache 管理エンドポイント (`GET /v1/cache/stats` /
//! `DELETE /v1/cache`) とマルチセッション分離の契約を固定する。
//!
//! 既存テストとの役割分担:
//! - `cache_admin_926.rs`: 基本形・再利用の計上・in-flight 不可侵・認証。
//! - `cache_admin_concurrency_3064.rs` / `cache_admin_races_3341.rs`: 同時
//!   stats / flush / 401 の不変条件と drain 連携。
//! - ここでは **管理 API の会計と多重 clear の契約** を、実際の推論
//!   (ダミーモデル) を走らせたまま 1 本のテスト群で固定する:
//!
//! 1. 初期 stats は 8 キー固定で、件数は非負整数。新規エンジンでは
//!    `slots_used == 0` / `kv_slots_busy == 0` / `slots_capacity > 0`。
//! 2. 空キャッシュへの `DELETE`、充填後の `DELETE`、連続 2 回の `DELETE` は
//!    すべて 200 で 3 キー固定。`slots_used` は 0 に戻り、LRU 予算は不変。
//! 3. `DELETE` は累積カウンタ (hits / misses / total_reused_tokens) を動かさない。
//! 4. 生成が in-flight の最中に `DELETE` を多重に投げてもデッドロックせず、
//!    走っている生成の出力は単独実行と完全一致する。
//! 5. clear 後の再リクエストは成功し、出力は clear 前と完全一致する。
//!    完了したリクエストはちょうど 1 回だけ hits+misses に計上される。
//! 6. 異なるセッション (プロンプト) を交互に流しても互いの出力を汚さず、
//!    それぞれ単独実行と完全一致する (マルチセッション分離)。
//! 7. API キー設定時は両ルートが 401 (資格情報なし / 誤り) で、401 は
//!    キャッシュもカウンタも動かさず、鍵を本文へ漏らさない。
//!
//! カウンタはプロセス全体の累積 (Relaxed の原子) なので、このバイナリの
//! テストは `gate()` で直列化し、値は「前後の差分」で見る
//! (`cache_admin_926` と同じ方針)。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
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
const KEY: &str = "secret-4034";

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

/// 1 forward ごとに `delay` だけ眠るダミーモデル。生成 1 本の in-flight 窓を
/// 広げ、`DELETE` を「生成が実際に走っている最中」に重ねるための fixture。
/// logits は `DummyModel` と同一 (KV の内容に依存しない = prefix 再利用で
/// 数値が変わらないという本物のモデルの契約を壊さない)。
struct SlowModel {
    inner: DummyModel,
    delay: Duration,
    /// 最初の forward で true になる (生成開始のバリア)。
    started: Option<Arc<AtomicBool>>,
}

impl Model for SlowModel {
    fn context(&self) -> usize {
        self.inner.context()
    }

    fn eos_ids(&self) -> &[u32] {
        self.inner.eos_ids()
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if let Some(sig) = &self.started {
            sig.store(true, Ordering::SeqCst);
        }
        std::thread::sleep(self.delay);
        self.inner.forward(tokens, cache)
    }

    fn new_cache(&self) -> KvCache {
        self.inner.new_cache()
    }
}

fn slow_app(delay_ms: u64, started: Option<Arc<AtomicBool>>) -> Router {
    denno_server::router(state_with_model(
        None,
        Box::new(SlowModel {
            inner: DummyModel,
            delay: Duration::from_millis(delay_ms),
            started,
        }),
    ))
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn req(method: &str, uri: &str, auth: Option<(&str, &str)>) -> Request<Body> {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some((name, value)) = auth {
        b = b.header(name, value);
    }
    b.body(Body::empty()).unwrap()
}

async fn get(app: &Router, uri: &str) -> (StatusCode, Value) {
    send(app, req("GET", uri, None)).await
}

async fn delete(app: &Router, uri: &str) -> (StatusCode, Value) {
    send(app, req("DELETE", uri, None)).await
}

async fn chat(app: &Router, text: &str, max_tokens: u32) -> (StatusCode, Value) {
    let body = json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    send(
        app,
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

fn counters() -> (u64, u64, u64) {
    denno_server::prefix_cache_counters()
}

fn lookups() -> u64 {
    let (h, m, _) = counters();
    h + m
}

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

/// stats の型・件数の非負性・`hit_rate` の関係・KV スロット占有の整合を検査する。
fn assert_stats(v: &Value, label: &str) -> (u64, u64, u64, u64) {
    assert_exact_keys(v, STATS_KEYS, label);
    let mut nums = Vec::new();
    for key in [
        "slots_used",
        "slots_capacity",
        "hits",
        "misses",
        "total_reused_tokens",
        "kv_slots",
        "kv_slots_busy",
    ] {
        let n = v[key]
            .as_u64()
            .unwrap_or_else(|| panic!("{label}: {key} が非負整数でない: {v}"));
        nums.push(n);
    }
    let (slots_used, capacity, hits, misses, _reused, kv_slots, kv_busy) = (
        nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6],
    );
    assert!(capacity > 0, "{label}: slots_capacity が 0: {v}");
    assert!(
        kv_busy <= kv_slots,
        "{label}: kv_slots_busy > kv_slots: {v}"
    );
    let rate = v["hit_rate"]
        .as_f64()
        .unwrap_or_else(|| panic!("{label}: hit_rate が数値でない: {v}"));
    let want = if hits + misses == 0 {
        0.0
    } else {
        hits as f64 / (hits + misses) as f64
    };
    assert!(
        rate.is_finite() && (rate - want).abs() < 1e-12,
        "{label}: hit_rate が hits/misses と一致しない: {v}"
    );
    (slots_used, capacity, hits, misses)
}

fn assert_flush(v: &Value, label: &str) -> u64 {
    assert_exact_keys(v, FLUSH_KEYS, label);
    for key in FLUSH_KEYS {
        assert!(
            v[*key].as_u64().is_some(),
            "{label}: {key} が非負整数でない: {v}"
        );
    }
    assert!(
        v["slots_capacity"].as_u64().unwrap() > 0,
        "{label}: 予算が 0: {v}"
    );
    assert_eq!(v["slots_used"], 0, "{label}: flush 後に保持が残った: {v}");
    v["flushed"].as_u64().unwrap()
}

// ---------------------------------------------------------------------------
// 1. 初期 stats の形と非負カウント
// ---------------------------------------------------------------------------

#[tokio::test]
async fn initial_stats_shape_and_zero_counts() {
    let _g = gate();
    let app = app();
    let (status, stats) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "body = {stats}");
    let (used, _capacity, hits, misses) = assert_stats(&stats, "initial stats");
    assert_eq!(used, 0, "新規エンジンで prefix エントリがある: {stats}");
    assert_eq!(
        stats["kv_slots_busy"], 0,
        "新規エンジンで busy slot: {stats}"
    );
    // カウンタは公開 API と同一 (プロセス累積)。
    let (h, m, r) = counters();
    assert_eq!(hits, h, "{stats}");
    assert_eq!(misses, m, "{stats}");
    assert_eq!(stats["total_reused_tokens"].as_u64().unwrap(), r, "{stats}");
}

// ---------------------------------------------------------------------------
// 2/3. 空 / 充填後 / 連続 2 回の DELETE とカウンタ不変
// ---------------------------------------------------------------------------

#[tokio::test]
async fn delete_is_clean_idempotent_and_does_not_touch_counters() {
    let _g = gate();
    let app = app();
    let (_, base) = get(&app, STATS).await;
    let (_, capacity, _, _) = assert_stats(&base, "baseline");
    let before = counters();

    // 空キャッシュへの DELETE (2 回連続)。どちらも 200 で flushed = 0。
    for i in 0..2 {
        let (status, f) = delete(&app, FLUSH).await;
        assert_eq!(status, StatusCode::OK, "empty flush #{i}: {f}");
        assert_eq!(
            assert_flush(&f, "empty flush"),
            0,
            "空 clear の flushed: {f}"
        );
        assert_eq!(f["slots_capacity"].as_u64().unwrap(), capacity, "{f}");
    }
    assert_eq!(counters(), before, "空 clear がカウンタを動かした");

    // 充填: 同じ会話を 2 回 → 2 回目は prefix を再利用する。
    let (s1, first) = chat(&app, "t1", 4).await;
    assert_eq!(s1, StatusCode::OK, "{first}");
    let (s2, second) = chat(&app, "t1", 4).await;
    assert_eq!(s2, StatusCode::OK, "{second}");
    assert_eq!(
        first["content"], second["content"],
        "再利用で出力が変わった"
    );
    let (_, filled) = get(&app, STATS).await;
    let (used, cap2, hits, misses) = assert_stats(&filled, "filled");
    assert!(used >= 1, "prefix エントリが積まれていない: {filled}");
    assert_eq!(cap2, capacity, "{filled}");
    assert_eq!(hits, before.0 + 1, "hit の計上が違う: {filled}");
    assert_eq!(misses, before.1 + 1, "miss の計上が違う: {filled}");
    let counters_at_flush = counters();

    // 充填後の DELETE は保持数ぶんを消し、カウンタは据え置き。
    let (status, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_eq!(
        assert_flush(&f, "populated flush"),
        used,
        "flushed が保持数と違う: {f}"
    );
    assert_eq!(
        counters(),
        counters_at_flush,
        "clear が累積カウンタを動かした"
    );

    let (_, after) = get(&app, STATS).await;
    let (used_after, cap_after, hits_after, misses_after) = assert_stats(&after, "after flush");
    assert_eq!(used_after, 0, "{after}");
    assert_eq!(cap_after, capacity, "予算が変わった: {after}");
    assert_eq!((hits_after, misses_after), (hits, misses), "{after}");

    // 直後の 2 回目の DELETE も 200 / flushed = 0 / 予算不変。
    let (status, f2) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f2}");
    assert_eq!(assert_flush(&f2, "second populated flush"), 0, "{f2}");
    assert_eq!(f2["slots_capacity"].as_u64().unwrap(), capacity, "{f2}");
}

// ---------------------------------------------------------------------------
// 4/5. 生成 in-flight 中の多重 DELETE と、clear 後の再リクエスト
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_delete_during_generation_keeps_response_exact() {
    let _g = gate();
    // 単独実行の基準出力 (別エンジン・同一モデルなので決定的)。
    let solo_app = slow_app(5, None);
    let (status, solo) = chat(&solo_app, "t2", 24).await;
    assert_eq!(status, StatusCode::OK, "{solo}");

    let started = Arc::new(AtomicBool::new(false));
    let app = slow_app(5, Some(started.clone()));
    let (status, base) = get(&app, STATS).await;
    assert_eq!(status, StatusCode::OK, "{base}");
    let (_, capacity, _, _) = assert_stats(&base, "pre-flight stats");
    let lookups_before = lookups();

    // 生成を開始し、最初の forward が走ったこと (in-flight) を待つ。
    let app_gen = app.clone();
    let gen = tokio::spawn(async move { chat(&app_gen, "t2", 24).await });
    for _ in 0..2000 {
        if started.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    assert!(started.load(Ordering::SeqCst), "生成が開始されなかった");
    assert!(
        !gen.is_finished(),
        "DELETE を投げる前に生成が完了してしまった"
    );

    // in-flight の最中に DELETE を多重に投げる。全て 200 / 3 キー固定。
    let mut flushes = Vec::new();
    for _ in 0..4 {
        let a = app.clone();
        flushes.push(tokio::spawn(async move {
            let mut out = Vec::new();
            for _ in 0..2 {
                let (status, f) = delete(&a, FLUSH).await;
                assert_eq!(status, StatusCode::OK, "concurrent flush: {f}");
                out.push(f);
            }
            out
        }));
    }
    for t in flushes {
        for f in t.await.expect("DELETE タスクが panic した") {
            assert_flush(&f, "concurrent flush");
            assert_eq!(f["slots_capacity"].as_u64().unwrap(), capacity, "{f}");
        }
    }

    // 生成は完走し、出力は単独実行と完全一致する (clear に汚されない)。
    let (status, out) = tokio::time::timeout(Duration::from_secs(60), gen)
        .await
        .expect("in-flight 生成が 60 秒以内に終わらない (デッドロック)")
        .expect("生成タスクが panic した");
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["content"], solo["content"], "clear が生成出力を変えた");
    assert_eq!(
        out["usage"]["output_tokens"],
        solo["usage"]["output_tokens"]
    );

    // 完了したリクエストはちょうど 1 回だけ計上される。
    assert_eq!(
        lookups(),
        lookups_before + 1,
        "in-flight リクエストの計上が 1 回でない"
    );

    // clear 後の再リクエストは成功し、出力は clear 前と完全一致。
    let (status, again) = chat(&app, "t2", 24).await;
    assert_eq!(status, StatusCode::OK, "{again}");
    assert_eq!(
        again["content"], solo["content"],
        "clear 後の出力が変わった"
    );
    assert_eq!(
        lookups(),
        lookups_before + 2,
        "再リクエストの計上が 1 回でない"
    );

    // 事後の stats は形・予算とも安定している。
    let (_, after) = get(&app, STATS).await;
    let (_, cap_after, hits_after, misses_after) = assert_stats(&after, "post-flight stats");
    assert_eq!(cap_after, capacity, "{after}");
    assert_eq!(hits_after + misses_after, lookups_before + 2, "{after}");
}

// ---------------------------------------------------------------------------
// 6. マルチセッション分離 (異なるプロンプトの交互実行)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn interleaved_sessions_stay_isolated_and_exact() {
    let _g = gate();
    let session_a = "t3";
    let session_b = "t3 t4 t5"; // プロンプト長が A と異なる (再利用長で区別できる)

    // 各セッションを単独エンジンで 2 回流し、基準出力と「2 回目の再利用長」を得る。
    let ref_a = app();
    let (s, solo_a) = chat(&ref_a, session_a, 6).await;
    assert_eq!(s, StatusCode::OK, "{solo_a}");
    let (s, a2) = chat(&ref_a, session_a, 6).await;
    assert_eq!(s, StatusCode::OK, "{a2}");
    assert_eq!(
        a2["content"], solo_a["content"],
        "A の再利用で出力が変わった"
    );
    let reuse_a = a2["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert!(reuse_a > 0, "A の 2 回目が再利用していない: {a2}");

    let ref_b = app();
    let (s, solo_b) = chat(&ref_b, session_b, 6).await;
    assert_eq!(s, StatusCode::OK, "{solo_b}");
    let (s, b2) = chat(&ref_b, session_b, 6).await;
    assert_eq!(s, StatusCode::OK, "{b2}");
    assert_eq!(
        b2["content"], solo_b["content"],
        "B の再利用で出力が変わった"
    );
    let reuse_b = b2["usage"]["cache_read_input_tokens"].as_u64().unwrap();
    assert!(reuse_b > 0, "B の 2 回目が再利用していない: {b2}");
    assert_ne!(reuse_a, reuse_b, "セッション長が違うのに再利用長が同じ");

    // 同一エンジンで A / B / A / B と交互に流す。
    let app = app();
    let (_, base) = get(&app, STATS).await;
    let (_, capacity, _, _) = assert_stats(&base, "multi-session baseline");
    let lookups_before = lookups();

    let (s, a1) = chat(&app, session_a, 6).await;
    assert_eq!(s, StatusCode::OK, "{a1}");
    assert_eq!(
        a1["content"], solo_a["content"],
        "A の初回出力が単独実行と違う"
    );
    let (s, b1) = chat(&app, session_b, 6).await;
    assert_eq!(s, StatusCode::OK, "{b1}");
    assert_eq!(
        b1["content"], solo_b["content"],
        "B の初回出力が単独実行と違う"
    );

    // 2 周目: 各セッションは自分の prefix だけを再利用する (長さが一致する)。
    let (s, a3) = chat(&app, session_a, 6).await;
    assert_eq!(s, StatusCode::OK, "{a3}");
    assert_eq!(
        a3["content"], solo_a["content"],
        "A の 2 回目出力が混線した"
    );
    assert_eq!(
        a3["usage"]["cache_read_input_tokens"].as_u64().unwrap(),
        reuse_a,
        "A が別セッションの prefix を再利用した: {a3}"
    );
    let (s, b3) = chat(&app, session_b, 6).await;
    assert_eq!(s, StatusCode::OK, "{b3}");
    assert_eq!(
        b3["content"], solo_b["content"],
        "B の 2 回目出力が混線した"
    );
    assert_eq!(
        b3["usage"]["cache_read_input_tokens"].as_u64().unwrap(),
        reuse_b,
        "B が別セッションの prefix を再利用した: {b3}"
    );

    // 計上はちょうど 4 回。2 周目の 2 本は自分の prefix を再利用して hit になる
    // (B の初回は A と共通のテンプレート接頭辞だけを partial hit し得る)。
    assert_eq!(
        lookups(),
        lookups_before + 4,
        "4 リクエストの計上が 4 回でない"
    );
    let (_, stats) = get(&app, STATS).await;
    let (used, cap, hits, misses) = assert_stats(&stats, "multi-session stats");
    assert!(used >= 1, "交互実行後に prefix エントリが無い: {stats}");
    assert_eq!(cap, capacity, "{stats}");
    assert_eq!(hits + misses, lookups_before + 4, "{stats}");
    assert!(
        hits >= base["hits"].as_u64().unwrap() + 2,
        "2 周目の 2 本が hit していない: {stats}"
    );
    assert!(
        misses <= base["misses"].as_u64().unwrap() + 2,
        "miss が 2 本を超えた: {stats}"
    );

    // clear してもう一度流しても、各セッションの出力は不変。
    let (status, f) = delete(&app, FLUSH).await;
    assert_eq!(status, StatusCode::OK, "{f}");
    assert_flush(&f, "multi-session clear");
    for (text, want) in [(session_a, &solo_a), (session_b, &solo_b)] {
        let (status, out) = chat(&app, text, 6).await;
        assert_eq!(status, StatusCode::OK, "post-clear {text}: {out}");
        assert_eq!(
            out["content"], want["content"],
            "clear 後の出力が変わった ({text})"
        );
    }
}

// ---------------------------------------------------------------------------
// 7. 認証 (両ルート) と 401 の無副作用
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_enforced_on_both_routes_without_mutation() {
    let _g = gate();
    let app = app_with(Some(KEY));

    // 認証付きで 1 本流し、キャッシュを温める。
    let body = json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "t4"}],
        "max_tokens": 4,
        "temperature": 0.0,
    });
    let (s, b) = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .header("x-api-key", KEY)
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{b}");

    let (s, before) = send(&app, req("GET", STATS, Some(("x-api-key", KEY)))).await;
    assert_eq!(s, StatusCode::OK, "{before}");
    let (used_before, capacity, hits_before, misses_before) = assert_stats(&before, "auth before");
    assert!(used_before >= 1, "{before}");
    let counters_before = counters();

    // 資格情報なし / 誤った x-api-key / 誤った Bearer は両ルートとも 401。
    let cases: [Option<(&str, &str)>; 3] = [
        None,
        Some(("x-api-key", "wrong-4034")),
        Some(("authorization", "Bearer wrong-4034")),
    ];
    for auth in cases {
        for method in ["GET", "DELETE"] {
            let uri = if method == "GET" { STATS } else { FLUSH };
            let (status, body) = send(&app, req(method, uri, auth)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}: {body}");
            assert_eq!(body["type"], "error", "{method} {uri}: {body}");
            assert_eq!(
                body["error"]["type"], "authentication_error",
                "{method} {uri}: {body}"
            );
            assert!(
                !body.to_string().contains(KEY),
                "{method} {uri}: 401 本文に鍵が漏れた: {body}"
            );
        }
    }
    // 401 はキャッシュもカウンタも動かさない。
    assert_eq!(counters(), counters_before, "401 がカウンタを動かした");
    let (s, after) = send(&app, req("GET", STATS, Some(("x-api-key", KEY)))).await;
    assert_eq!(s, StatusCode::OK, "{after}");
    let (used_after, cap_after, hits_after, misses_after) = assert_stats(&after, "auth after");
    assert_eq!(used_after, used_before, "401 がキャッシュを消した: {after}");
    assert_eq!(cap_after, capacity, "{after}");
    assert_eq!(
        (hits_after, misses_after),
        (hits_before, misses_before),
        "{after}"
    );

    // 正しい鍵 (x-api-key / Bearer) なら 200。
    let (s, stats) = send(
        &app,
        req("GET", STATS, Some(("authorization", "Bearer secret-4034"))),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{stats}");
    assert_stats(&stats, "auth bearer stats");
    let (s, f) = send(&app, req("DELETE", FLUSH, Some(("x-api-key", KEY)))).await;
    assert_eq!(s, StatusCode::OK, "{f}");
    assert_eq!(assert_flush(&f, "auth flush"), used_before, "{f}");
}
