//! Task 2144: lifecycle の状態遷移マトリクス・probe 整合・冪等性・
//! タイムアウト意味論のエッジケース。
//!
//! 既存の `lifecycle_unit_1074.rs` (境界の縮退ケース) と
//! `lifecycle_stress_944.rs` (負荷・進行中ありの経路) を補完する:
//!
//! - `ready` / `worker_alive` / `draining` の 8 通りすべてについて
//!   `serves_requests()` の真理値表を固定する。
//! - 同じ遷移の繰り返しが冪等であること、`draining` と
//!   `worker_alive` の false が一方向であることを固定する。
//! - 遷移中に並行して読むスレッドが、巻き戻ったフラグを観測しないこと。
//! - `/ready` が 8 状態すべてで本文と HTTP コードを一致させること。
//! - `wait_for_idle` の戻り値と打ち切り時刻、`drain_step` /
//!   `resolve_drain_timeout` の境界意味論。
//!
//! 契約は `src/lifecycle.rs` と `src/lib.rs` の実装に合わせる。
//! `/ready` の 200 条件は `ready && worker_alive && !draining` の 3 つだけ。
//! `/health` は liveness で常に 200。`begin_drain` は取り消せない。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::dummy_tokenizer;
use denno_engine::Engine;
use denno_server::{
    drain_step, resolve_drain_timeout, wait_for_idle, AppState, DrainStep, EngineInfo, Lifecycle,
    Scheduler, DEFAULT_DRAIN_TIMEOUT_SECS, MAX_DRAIN_TIMEOUT_SECS,
};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// app / HTTP ヘルパ
// ---------------------------------------------------------------------------

/// `ready` を指定して state を作る。`false` は起動直後 (`loading`) と同じ。
fn app_state(ready: bool) -> (Router, Arc<AppState>) {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(
        Box::new(denno_engine::testutil::DummyModel),
        tok,
        "denno-test",
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    (denno_server::router(state.clone()), state)
}

async fn get(app: &Router, uri: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// `/ready` の 1 観測を、期待する 3 フラグと突き合わせる。
/// 本文の `status` / `ready` / `model_loaded` / `worker_alive` / `draining` と
/// HTTP コードが同じ状態を指していること、`/health` が 200 のままであること。
async fn assert_ready_state(app: &Router, want_ready: bool, want_alive: bool, want_draining: bool) {
    let serving = want_ready && want_alive && !want_draining;
    let want_status = if serving {
        "ready"
    } else if want_draining {
        "draining"
    } else {
        "loading"
    };
    let (code, body) = get(app, "/ready").await;
    assert_eq!(body["status"], want_status, "body = {body}");
    assert_eq!(body["ready"], serving, "body = {body}");
    assert_eq!(body["model_loaded"], want_ready, "body = {body}");
    assert_eq!(body["worker_alive"], want_alive, "body = {body}");
    assert_eq!(body["draining"], want_draining, "body = {body}");
    assert_eq!(body["pending"], 0, "body = {body}");
    assert_eq!(body["in_flight"], 0, "body = {body}");
    let want_code = if serving {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    assert_eq!(code, want_code, "body = {body}");

    let (hcode, hbody) = get(app, "/health").await;
    assert_eq!(hcode, StatusCode::OK, "/health = {hbody}");
    assert_eq!(hbody["status"], "ok");
}

// ---------------------------------------------------------------------------
// 1. 3 フラグの全 8 状態に対する真理値表
// ---------------------------------------------------------------------------

/// `Lifecycle` の公開 API だけで作れる 8 状態すべてを列挙し、
/// `serves_requests()` が `ready && worker_alive && !draining` に一致することを固定する。
/// 同時に、503 の理由 (`loading` / `draining`) の振り分けも数える。
#[test]
fn serves_requests_truth_table_covers_all_eight_states() {
    let mut ready_count = 0usize;
    let mut draining_count = 0usize;
    let mut loading_count = 0usize;
    let mut seen = Vec::new();

    for ready in [false, true] {
        for dead in [false, true] {
            for drain in [false, true] {
                let lc = Lifecycle::new(ready);
                if dead {
                    lc.mark_worker_dead();
                }
                if drain {
                    lc.begin_drain();
                }

                // 入力どおりの状態になっている (fixture の前提)。
                assert_eq!(
                    lc.is_ready(),
                    ready,
                    "ready={ready} dead={dead} drain={drain}"
                );
                assert_eq!(
                    lc.worker_alive(),
                    !dead,
                    "ready={ready} dead={dead} drain={drain}"
                );
                assert_eq!(
                    lc.is_draining(),
                    drain,
                    "ready={ready} dead={dead} drain={drain}"
                );

                let want = ready && !dead && !drain;
                assert_eq!(
                    lc.serves_requests(),
                    want,
                    "serves_requests が不一致: ready={ready} dead={dead} drain={drain}"
                );

                let label = if want {
                    "ready"
                } else if drain {
                    "draining"
                } else {
                    "loading"
                };
                match label {
                    "ready" => ready_count += 1,
                    "draining" => draining_count += 1,
                    _ => loading_count += 1,
                }
                seen.push((ready, !dead, drain));
            }
        }
    }

    // 8 通りすべてが重複無く踏まれたこと。
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 8, "状態の組み合わせが 8 通りに満たない");

    // 200 はちょうど 1 通り。drain 中は 4 通りすべて 503 の draining、
    // 残る 3 通り (未 ready・ワーカー死亡) が loading。
    assert_eq!(ready_count, 1);
    assert_eq!(draining_count, 4);
    assert_eq!(loading_count, 3);
}

// ---------------------------------------------------------------------------
// 2. 繰り返し遷移の冪等性と一方向性
// ---------------------------------------------------------------------------

/// 同じ遷移を繰り返しても状態が揺れないこと。
/// `set_ready(false)` は drain 前なら loading に戻せるが、
/// `begin_drain` / `mark_worker_dead` は取り消せない。
#[test]
fn repeated_transitions_are_idempotent_and_one_way() {
    let lc = Lifecycle::new(false);
    assert!(!lc.is_ready());
    assert!(lc.worker_alive());
    assert!(!lc.is_draining());
    assert!(!lc.serves_requests());

    // ready の立て直しは冪等 (起動経路の二重呼び出しを想定)。
    for i in 0..100u32 {
        lc.set_ready(true);
        assert!(lc.is_ready(), "反復 {i}: ready が立たない");
        assert!(lc.serves_requests(), "反復 {i}: 受付可能にならない");
        assert!(!lc.is_draining(), "反復 {i}: drain が勝手に立った");
    }

    // drain 前なら ready を下ろせる (loading に戻る)。これは冪等。
    for i in 0..100u32 {
        lc.set_ready(false);
        assert!(!lc.is_ready(), "反復 {i}: ready が下りない");
        assert!(!lc.serves_requests(), "反復 {i}: loading なのに受付可能");
        assert!(!lc.is_draining(), "反復 {i}: drain が立った");
    }

    lc.set_ready(true);
    // begin_drain の連打は冪等で、以後 ready/alive が真でも受付は false のまま。
    for i in 0..100u32 {
        lc.begin_drain();
        assert!(lc.is_draining(), "反復 {i}: draining が立たない");
        assert!(lc.is_ready(), "反復 {i}: ready フラグを巻き戻した");
        assert!(lc.worker_alive(), "反復 {i}: ワーカー生存を変えた");
        assert!(!lc.serves_requests(), "反復 {i}: drain 中に受付可能");
    }

    // drain 後に ready を立て直しても 200 には戻らない (一方向)。
    lc.set_ready(true);
    assert!(lc.is_ready());
    assert!(!lc.serves_requests(), "drain は取り消せない");

    // worker 死亡の連打も冪等。false から true へは戻らない。
    for i in 0..100u32 {
        lc.mark_worker_dead();
        assert!(!lc.worker_alive(), "反復 {i}: worker_alive が戻った");
        assert!(!lc.serves_requests(), "反復 {i}: 死亡中に受付可能");
        assert!(lc.is_draining(), "反復 {i}: draining を巻き戻した");
    }

    // 最終状態: ready=true / alive=false / draining=true でも受付は false。
    assert!(lc.is_ready());
    assert!(!lc.worker_alive());
    assert!(lc.is_draining());
    assert!(!lc.serves_requests());
}

// ---------------------------------------------------------------------------
// 3. /ready の 8 状態マトリクス (HTTP 越し)
// ---------------------------------------------------------------------------

/// 2 つの app を使って 8 状態すべてを HTTP で観測する。
/// `ready` を下ろす経路と、drain が先に立つ経路の両方を通す。
#[tokio::test]
async fn ready_probe_matches_every_state_in_the_matrix() {
    let mut seen: Vec<(bool, bool, bool)> = Vec::new();

    // app A: loading から始め、ready の上げ下げ -> worker 死亡 -> drain。
    let (app_a, state_a) = app_state(false);
    let lc_a = state_a.scheduler.lifecycle();
    let mut step = |ready: bool, alive: bool, draining: bool| {
        seen.push((ready, alive, draining));
    };

    assert_ready_state(&app_a, false, true, false).await; // loading
    step(false, true, false);

    lc_a.set_ready(true);
    assert_ready_state(&app_a, true, true, false).await; // ready
    step(true, true, false);

    lc_a.set_ready(false);
    assert_ready_state(&app_a, false, true, false).await; // loading に戻る
    step(false, true, false);

    lc_a.set_ready(true);
    lc_a.mark_worker_dead();
    assert_ready_state(&app_a, true, false, false).await; // 死亡 + ready
    step(true, false, false);

    lc_a.set_ready(false);
    assert_ready_state(&app_a, false, false, false).await; // 死亡 + 未 ready
    step(false, false, false);

    lc_a.set_ready(true);
    assert_ready_state(&app_a, true, false, false).await;
    step(true, false, false);

    lc_a.begin_drain();
    assert_ready_state(&app_a, true, false, true).await; // 死亡 + drain
    step(true, false, true);

    lc_a.set_ready(false);
    assert_ready_state(&app_a, false, false, true).await;
    step(false, false, true);

    // app B: ready のまま drain し、drain 中に ready を下ろす。
    let (app_b, state_b) = app_state(true);
    let lc_b = state_b.scheduler.lifecycle();

    assert_ready_state(&app_b, true, true, false).await;
    step(true, true, false);

    lc_b.begin_drain();
    assert_ready_state(&app_b, true, true, true).await; // ready + alive + drain
    step(true, true, true);

    lc_b.set_ready(false);
    assert_ready_state(&app_b, false, true, true).await;
    step(false, true, true);

    // drain 後に ready を立て直しても 200 には戻らない。
    lc_b.set_ready(true);
    let (code, body) = get(&app_b, "/ready").await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["status"], "draining");
    assert_eq!(body["draining"], true);

    // 8 通りすべてが HTTP 越しに観測されたこと。
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 8, "HTTP で観測できた状態: {seen:?}");
}

// ---------------------------------------------------------------------------
// 4. 遷移中の並行リーダ (巻き戻しを観測しない)
// ---------------------------------------------------------------------------

/// 書き手が ready を高速に上げ下げしたあと drain / worker 死亡へ進む間、
/// 複数スレッドが `Lifecycle` を読み続ける。一度立った `draining` と
/// 一度落ちた `worker_alive` が巻き戻って見えないこと。
#[test]
fn concurrent_readers_never_observe_rolled_back_flags() {
    let lc = Lifecycle::new(false);
    let done = Arc::new(AtomicBool::new(false));
    let observations = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(AtomicUsize::new(0));

    let mut readers = Vec::new();
    for _ in 0..8 {
        let lc = lc.clone();
        let done = done.clone();
        let observations = observations.clone();
        let started = started.clone();
        readers.push(std::thread::spawn(move || {
            let mut saw_drain = false;
            let mut saw_dead = false;
            started.fetch_add(1, Ordering::SeqCst);
            while !done.load(Ordering::Acquire) {
                let draining = lc.is_draining();
                if saw_drain {
                    assert!(draining, "draining が true から false に戻って見えた");
                }
                saw_drain |= draining;

                let alive = lc.worker_alive();
                if saw_dead {
                    assert!(!alive, "worker_alive が false から true に戻って見えた");
                }
                saw_dead |= !alive;

                // drain を観測済みなら、その後の読みで受付可能になってはいけない。
                let serving = lc.serves_requests();
                if saw_drain {
                    assert!(!serving, "drain 後も serves_requests が true");
                }
                observations.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // リーダ全員が走り出し、観測ループが回っていることを確認してから書き始める
    // (書き手が先に終わって観測 0 回、を防ぐ)。期限付きで待つ。
    let deadline = Instant::now() + Duration::from_secs(5);
    while (started.load(Ordering::SeqCst) < 8 || observations.load(Ordering::Relaxed) < 100)
        && Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    assert_eq!(started.load(Ordering::SeqCst), 8, "リーダが起動しない");
    assert!(
        observations.load(Ordering::Relaxed) >= 100,
        "リーダの観測ループが回らない"
    );

    // 書き手: ready を 2000 回往復 -> ready に固定 -> drain -> worker 死亡。
    for i in 0..2000u32 {
        lc.set_ready(i % 2 == 0);
    }
    lc.set_ready(true);
    lc.begin_drain();
    lc.mark_worker_dead();
    done.store(true, Ordering::Release);

    for (i, r) in readers.into_iter().enumerate() {
        r.join()
            .unwrap_or_else(|_| panic!("リーダ {i} が panic した"));
    }

    assert!(
        observations.load(Ordering::Relaxed) > 0,
        "リーダが 1 回も観測していない"
    );
    assert!(lc.is_draining());
    assert!(!lc.worker_alive());
    assert!(!lc.serves_requests());
}

/// 遷移中に `/ready` を並行で叩いても、各応答の中でコードと本文が矛盾しないこと。
/// (200 は必ず `status=ready` / `ready=true`、503 は必ず `ready=false` で
/// 理由が `loading` か `draining`。)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_ready_probes_stay_self_consistent_during_transitions() {
    let (app, state) = app_state(true);
    let lc = state.scheduler.lifecycle().clone();

    let writer = tokio::spawn(async move {
        for i in 0..200u32 {
            lc.set_ready(i % 2 == 0);
            tokio::task::yield_now().await;
        }
        lc.set_ready(true);
        lc.begin_drain();
    });

    let mut probes = Vec::new();
    for _ in 0..4 {
        let a = app.clone();
        probes.push(tokio::spawn(async move {
            for _ in 0..80u32 {
                let (code, body) = get(&a, "/ready").await;
                match code {
                    StatusCode::OK => {
                        assert_eq!(body["status"], "ready", "body = {body}");
                        assert_eq!(body["ready"], true, "body = {body}");
                        assert_eq!(body["draining"], false, "body = {body}");
                        assert_eq!(body["worker_alive"], true, "body = {body}");
                    }
                    StatusCode::SERVICE_UNAVAILABLE => {
                        assert_eq!(body["ready"], false, "body = {body}");
                        assert!(
                            body["status"] == "loading" || body["status"] == "draining",
                            "503 の理由が不明: {body}"
                        );
                    }
                    other => panic!("想定外の /ready ステータス {other}: {body}"),
                }
                // 本文の形は状態に関係なく一定。
                for key in ["model_loaded", "worker_alive", "draining"] {
                    assert!(body[key].is_boolean(), "{key} が boolean でない: {body}");
                }
                assert!(body["pending"].is_u64(), "body = {body}");
                assert!(body["in_flight"].is_u64(), "body = {body}");
            }
        }));
    }

    writer.await.expect("書き手タスクが panic した");
    for (i, p) in probes.into_iter().enumerate() {
        p.await
            .unwrap_or_else(|_| panic!("プローブ {i} が panic した"));
    }

    // 収束後: drain 済みで 503 / draining、ワーカーは生存のまま。
    let (code, body) = get(&app, "/ready").await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["status"], "draining");
    assert_eq!(body["ready"], false);
    assert_eq!(body["draining"], true);
    assert_eq!(body["worker_alive"], true, "drain はワーカーを殺さない");
}

// ---------------------------------------------------------------------------
// 5. タイムアウトの戻り値意味論
// ---------------------------------------------------------------------------

/// `wait_for_idle` は「アイドル = true」「上限到達 = false」を返し、
/// 上限を超えて寝ない。0 上限は待たない。
#[tokio::test]
async fn wait_for_idle_returns_true_only_when_idle_and_stops_at_timeout() {
    // アイドルなら上限 0 でも true。
    let start = Instant::now();
    assert!(wait_for_idle(|| true, Duration::ZERO, Duration::from_millis(5)).await);
    assert!(start.elapsed() < Duration::from_millis(500));

    // 非アイドル + 上限 0 は待たずに false。
    let start = Instant::now();
    assert!(!wait_for_idle(|| false, Duration::ZERO, Duration::from_millis(5)).await);
    assert!(start.elapsed() < Duration::from_millis(500));

    // 上限まで待って false。上限より早く false を返さない。
    let timeout = Duration::from_millis(80);
    let start = Instant::now();
    assert!(!wait_for_idle(|| false, timeout, Duration::from_millis(5)).await);
    let elapsed = start.elapsed();
    assert!(
        elapsed >= timeout,
        "上限より早く false を返した: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "上限を大きく超えた: {elapsed:?}"
    );

    // poll が上限より長くても、sleep は残り時間で切られる。
    let timeout = Duration::from_millis(30);
    let start = Instant::now();
    assert!(!wait_for_idle(|| false, timeout, Duration::from_secs(5)).await);
    let elapsed = start.elapsed();
    assert!(
        elapsed >= timeout,
        "上限より早く false を返した: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(1),
        "poll 間隔ぶん余計に寝た: {elapsed:?}"
    );

    // 途中でアイドルになれば true。
    let n = AtomicUsize::new(3);
    let f = || {
        if n.load(Ordering::SeqCst) == 0 {
            true
        } else {
            n.fetch_sub(1, Ordering::SeqCst);
            false
        }
    };
    assert!(wait_for_idle(f, Duration::from_secs(5), Duration::from_millis(5)).await);
}

/// `drain_step` の境界 (`elapsed == timeout` は打ち切り、アイドルが勝つ) と
/// `resolve_drain_timeout` の優先順・クランプ・0 保持を公開 API 越しに固定する。
#[test]
fn drain_step_and_timeout_resolution_keep_boundary_semantics() {
    let timeout = Duration::from_millis(100);

    assert_eq!(
        drain_step(true, Duration::ZERO, Duration::ZERO),
        DrainStep::Idle,
        "上限 0 でもアイドルは成功"
    );
    assert_eq!(
        drain_step(false, Duration::ZERO, Duration::ZERO),
        DrainStep::TimedOut,
        "上限 0 で非アイドルは即打ち切り"
    );
    assert_eq!(
        drain_step(false, Duration::from_millis(99), timeout),
        DrainStep::Wait
    );
    assert_eq!(
        drain_step(false, timeout, timeout),
        DrainStep::TimedOut,
        "境界は >= で打ち切り"
    );
    assert_eq!(
        drain_step(true, Duration::from_secs(9), timeout),
        DrainStep::Idle,
        "アイドルは上限超過でも Idle が勝つ"
    );

    for (step, want_final) in [
        (DrainStep::Idle, true),
        (DrainStep::Wait, false),
        (DrainStep::TimedOut, true),
    ] {
        assert_eq!(step.is_final(), want_final, "step = {step:?}");
    }

    // secs が最優先、ms はフォールバック、どちらも無効なら既定。
    assert_eq!(
        resolve_drain_timeout(Some("3"), Some("9000")),
        Duration::from_secs(3)
    );
    assert_eq!(
        resolve_drain_timeout(Some("abc"), Some("250")),
        Duration::from_millis(250)
    );
    assert_eq!(
        resolve_drain_timeout(None, None),
        Duration::from_secs(DEFAULT_DRAIN_TIMEOUT_SECS)
    );

    // 上限 600 s にクランプ。0 は「待たない」として保持。
    assert_eq!(
        resolve_drain_timeout(Some("999999"), None),
        Duration::from_secs(MAX_DRAIN_TIMEOUT_SECS)
    );
    assert_eq!(
        resolve_drain_timeout(None, Some("999999999")),
        Duration::from_millis(MAX_DRAIN_TIMEOUT_SECS * 1_000)
    );
    assert_eq!(resolve_drain_timeout(Some("0"), None), Duration::ZERO);
    assert_eq!(resolve_drain_timeout(None, Some("0")), Duration::ZERO);
}
