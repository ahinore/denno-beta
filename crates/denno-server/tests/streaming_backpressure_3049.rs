//! Task 3049: ストリーミングのバックプレッシャ / 受信側 close / 零リーク監査。
//!
//! 対象は denno-server の応答イベントチャネル (Anthropic SSE / OpenAI SSE /
//! Ollama NDJSON の 3 経路)。実装 (`src/scheduler.rs` の `send_bounded` /
//! `send_raw_bounded` / `Run::client_gone` / ステップ境界スイープ) が満たす
//! 契約を、実装を変えずにテストで固定する:
//!
//! - 応答バッファは有界 (64 本)。読み手が止まっても容量を超えて積まれない。
//! - 受信側 (Receiver) が drop されると、送信期限 (`Limits::send`) を待たずに
//!   次の送信試行で閉鎖を検知して Run を打ち切り、KV スロットと受付許可を
//!   解放する。drop のタイミング (0 chunk / 途中 / バッファ満杯) に依らない。
//! - 打ち切りは `aborted_disconnected` にだけ数えられ、期限打ち切り
//!   (`aborted_timeout`) には化けない。
//! - 遅いが前進する読み手は、チャネル容量 1 でも打ち切られず完走する
//!   (送信期限はイベント 1 本ごとに評価される)。
//! - 繰り返し打ち切ってもワーカースレッドは増えず、`Scheduler` を drop すると
//!   ワーカースレッドが終了して元のスレッド数に戻る (バックグラウンドタスクの
//!   漏れなし)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` / チャネル長を期限付きでポーリングする。
//! モデルは EOS を出さず 1 forward ごとに短い delay を挟むため、打ち切りが
//! 無ければ期限までに完了しない長さになる (打ち切りの効果だけを観測できる)。
//!
//! スレッド数を数えるテストは Linux の `/proc/self/task` を使う。このファイル
//! 内のテストは `SERIAL` で直列化し、他テストのワーカースレッドが計数に
//! 混ざらないようにする。

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::response::sse::Event;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{Limits, Scheduler};
use tokio::sync::mpsc::{error::TryRecvError, Receiver};
use tokio::time::sleep;

/// 本番の応答バッファ容量 (`channel(64)`)。3 経路とも同じ値。
const BUF_CAP: usize = 64;
/// 1 forward あたりの delay。
const DELAY_MS: u64 = 1;
/// 状態遷移の期限。
const WAIT: Duration = Duration::from_secs(30);

/// このファイル内のテストを直列化する (スレッド計数を決定的にするため)。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn serial() -> tokio::sync::MutexGuard<'static, ()> {
    SERIAL.lock().await
}

/// EOS を出さず forward ごとに sleep するモデル (既存切断テストと同一契約)。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

fn engine(delay_ms: u64) -> Arc<Mutex<Engine>> {
    let tok = dummy_tokenizer().unwrap();
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(delay_ms),
        ctx: 256,
    });
    Arc::new(Mutex::new(Engine::from_parts(
        model,
        tok,
        "denno-test",
        None,
    )))
}

fn scheduler(engine: &Arc<Mutex<Engine>>) -> Scheduler {
    Scheduler::spawn_with_limits(engine.clone(), 8, Limits::default())
}

fn msg(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content: text.to_string(),
    }]
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..GenParams::default()
    }
}

fn slot_busy(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_busy_count()
}

/// 会計と engine のスロットがすべて 0 に戻るまで待つ。
///
/// worker は `in_flight` を減らしてから `release_run`(スロット解放) を呼ぶので、
/// 会計だけを見ると「スロット解放前」の窓を観測しうる。scheduler.rs が保証する
/// 不変条件は `in_flight == 0` / `pending == 0` / `slot_busy_count() == 0` の
/// 3 つ同時なので、3 つとも観測可能な状態として揃うまで待つ
/// (host の速さに依存しない)。
async fn wait_idle(engine: &Arc<Mutex<Engine>>, sched: &Scheduler, secs: u64) {
    wait_until("会計とスロットが 0 に戻る", secs, || {
        sched.pending() == 0 && sched.in_flight() == 0 && slot_busy(engine) == 0
    })
    .await;
}

async fn wait_until(what: &str, secs: u64, pred: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: {secs}s 以内に条件が成立しない");
}

/// チャネルから 1 本取り出す (非ブロッキング)。
enum Poll {
    Got,
    Empty,
    Closed,
}

fn poll_any<T>(rx: &mut Receiver<T>) -> Poll {
    match rx.try_recv() {
        Ok(_) => Poll::Got,
        Err(TryRecvError::Empty) => Poll::Empty,
        Err(TryRecvError::Disconnected) => Poll::Closed,
    }
}

/// イベントを `n` 本読むまで待つ。閉鎖は失敗として扱う。
async fn drain_n<T>(rx: &mut Receiver<T>, n: usize, label: &str) {
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut got = 0usize;
    while got < n {
        assert!(
            Instant::now() < deadline,
            "{label}: {n} 本読めない (got = {got})"
        );
        match poll_any(rx) {
            Poll::Got => got += 1,
            Poll::Empty => sleep(Duration::from_millis(1)).await,
            Poll::Closed => panic!("{label}: {n} 本読む前にチャネルが閉じた (got = {got})"),
        }
    }
}

/// 打ち切り後の不変条件 (会計・スロット・計数)。
fn assert_aborted_cleanly(
    sched: &Scheduler,
    engine: &Arc<Mutex<Engine>>,
    label: &str,
    disconnected: usize,
    timeout: usize,
) {
    assert_eq!(sched.in_flight(), 0, "{label}: in_flight が残る");
    assert_eq!(sched.pending(), 0, "{label}: pending が残る");
    assert_eq!(slot_busy(engine), 0, "{label}: KV スロットが漏れる");
    let st = sched.stats();
    assert_eq!(
        st.aborted_disconnected, disconnected,
        "{label}: 切断打ち切り数が違う: {st:?}"
    );
    assert_eq!(
        st.aborted_timeout, timeout,
        "{label}: 期限打ち切りに化けた: {st:?}"
    );
    assert_eq!(st.aborted_error, 0, "{label}: エラー打ち切り: {st:?}");
}

/// 打ち切り後に同じサーバーで非ストリーム要求が完走する (許可の漏れなし)。
async fn followup_completes(
    sched: &Scheduler,
    engine: &Arc<Mutex<Engine>>,
    label: &str,
    expect_completed: usize,
) {
    let rx = sched
        .submit_chat(None, msg("t0"), params(8), None, None, None)
        .expect("submit_chat");
    let out = tokio::time::timeout(Duration::from_secs(20), rx)
        .await
        .unwrap_or_else(|_| panic!("{label}: 後続要求が完了しない"))
        .expect("scheduler が応答を捨てた");
    assert!(out.is_ok(), "{label}: 後続要求が失敗: {out:?}");
    assert_eq!(
        sched.stats().completed,
        expect_completed,
        "{label}: completed 計数が違う"
    );
    assert_eq!(slot_busy(engine), 0, "{label}: 後続要求後にスロットが busy");
    assert_eq!(sched.in_flight(), 0);
    assert_eq!(sched.pending(), 0);
}

// ---------------------------------------------------------------------------
// 1. バッファ満杯で受信側 drop: 有界 + 期限を待たない打ち切り
// ---------------------------------------------------------------------------

/// 1 本も読まずにバッファが容量 (64) で止まることを確認し、その状態で
/// Receiver を drop する。閉鎖は次の送信試行で検知され、送信期限 (既定 30s)
/// を待たずに打ち切られる。バッファ長が容量を超えないことも見る。
async fn drop_at_full_buffer<T>(
    label: &str,
    engine: &Arc<Mutex<Engine>>,
    sched: &Scheduler,
    submit: impl FnOnce() -> Receiver<T>,
) {
    let rx = submit();
    wait_until("バッファが容量に達する", 15, || rx.len() >= BUF_CAP).await;
    assert_eq!(
        rx.len(),
        BUF_CAP,
        "{label}: 容量を超えて積まれた ({} 本)",
        rx.len()
    );
    // 読み手が止まったままモデルが進んでも、それ以上は積まれない (有界)。
    sleep(Duration::from_millis(120)).await;
    assert_eq!(
        rx.len(),
        BUF_CAP,
        "{label}: 有界バッファを超えた ({} 本)",
        rx.len()
    );

    let started = Instant::now();
    drop(rx);
    wait_idle(engine, sched, WAIT.as_secs()).await;
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{label}: 閉鎖検知が遅い ({:?}) — 送信期限を待っている可能性",
        started.elapsed()
    );
    assert_aborted_cleanly(sched, engine, label, 1, 0);
    followup_completes(sched, engine, label, 1).await;
}

#[tokio::test]
async fn anthropic_sse_drop_at_full_buffer_is_bounded_and_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_at_full_buffer("anthropic", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(BUF_CAP);
        sched
            .submit_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn openai_sse_drop_at_full_buffer_is_bounded_and_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_at_full_buffer("openai", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
        sched
            .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn ollama_ndjson_drop_at_full_buffer_is_bounded_and_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_at_full_buffer("ollama", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
        sched
            .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

// ---------------------------------------------------------------------------
// 2. 途中 / 0 chunk で受信側 drop: タイミングに依らず clean
// ---------------------------------------------------------------------------

async fn drop_after_partial_drain<T>(
    label: &str,
    engine: &Arc<Mutex<Engine>>,
    sched: &Scheduler,
    submit: impl FnOnce() -> Receiver<T>,
) {
    let mut rx = submit();
    drain_n(&mut rx, 3, label).await;
    drop(rx);
    wait_idle(engine, sched, WAIT.as_secs()).await;
    assert_aborted_cleanly(sched, engine, label, 1, 0);
    followup_completes(sched, engine, label, 1).await;
}

#[tokio::test]
async fn anthropic_sse_drop_after_partial_drain_is_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_after_partial_drain("anthropic", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(BUF_CAP);
        sched
            .submit_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn openai_sse_drop_after_partial_drain_is_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_after_partial_drain("openai", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
        sched
            .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn ollama_ndjson_drop_after_partial_drain_is_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_after_partial_drain("ollama", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
        sched
            .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

async fn drop_before_any_event<T>(
    label: &str,
    engine: &Arc<Mutex<Engine>>,
    sched: &Scheduler,
    submit: impl FnOnce() -> Receiver<T>,
) {
    let rx = submit();
    drop(rx);
    wait_idle(engine, sched, WAIT.as_secs()).await;
    assert_aborted_cleanly(sched, engine, label, 1, 0);
    followup_completes(sched, engine, label, 1).await;
}

#[tokio::test]
async fn anthropic_sse_drop_before_any_event_is_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_before_any_event("anthropic", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(BUF_CAP);
        sched
            .submit_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn openai_sse_drop_before_any_event_is_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_before_any_event("openai", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
        sched
            .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn ollama_ndjson_drop_before_any_event_is_clean() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    drop_before_any_event("ollama", &engine, &sched, || {
        let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
        sched
            .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

// ---------------------------------------------------------------------------
// 3. 遅いが前進する読み手: 容量 1 でも打ち切られない
// ---------------------------------------------------------------------------

async fn slow_reader_completes<T>(
    label: &str,
    engine: &Arc<Mutex<Engine>>,
    sched: &Scheduler,
    total: usize,
    submit: impl FnOnce() -> Receiver<T>,
) {
    let mut rx = submit();
    let mut got = 0usize;
    loop {
        match poll_any(&mut rx) {
            Poll::Got => {
                got += 1;
                // 1 本ごとに 2ms 待つ遅い読み手。送信期限 (既定 30s) より
                // 十分遅いが前進するので、打ち切られてはならない。
                sleep(Duration::from_millis(2)).await;
            }
            Poll::Empty => sleep(Duration::from_millis(1)).await,
            Poll::Closed => break,
        }
    }
    wait_idle(engine, sched, WAIT.as_secs()).await;
    let st = sched.stats();
    assert_eq!(
        st.completed, 1,
        "{label}: 遅い読み手が完走していない: {st:?}"
    );
    assert_eq!(
        st.aborted_timeout, 0,
        "{label}: 前進する読み手が打ち切られた: {st:?}"
    );
    assert_eq!(st.aborted_disconnected, 0, "{label}: {st:?}");
    assert_eq!(slot_busy(engine), 0, "{label}: スロットが漏れる");
    assert_eq!(sched.in_flight(), 0);
    assert_eq!(sched.pending(), 0);
    assert!(
        got > total,
        "{label}: イベントが途中で切れた (got = {got}, total = {total})"
    );
}

#[tokio::test]
async fn anthropic_sse_slow_reader_with_capacity_one_completes() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    slow_reader_completes("anthropic", &engine, &sched, 20, || {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(1);
        sched
            .submit_stream(None, msg("t0"), params(20), None, None, None, tx)
            .expect("submit_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn openai_sse_slow_reader_with_capacity_one_completes() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    slow_reader_completes("openai", &engine, &sched, 20, || {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        sched
            .submit_openai_stream(None, msg("t0"), params(20), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

#[tokio::test]
async fn ollama_ndjson_slow_reader_with_capacity_one_completes() {
    let _g = serial().await;
    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    slow_reader_completes("ollama", &engine, &sched, 20, || {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        sched
            .submit_openai_stream(None, msg("t0"), params(20), None, None, None, tx)
            .expect("submit_openai_stream");
        rx
    })
    .await;
}

// ---------------------------------------------------------------------------
// 4. 零リーク: 反復打ち切りでスレッドが増えず、drop でワーカーが終了する
// ---------------------------------------------------------------------------

/// `denno-scheduler` という名前のスレッド数 (プロセス全体)。
///
/// プロセス全体のスレッド数を数えてはいけない: libtest はテストごとにワーカー
/// スレッドを立てては畳むので、`--test-threads=N` では数がテストの途中で
/// 変わる (host の速さにも左右される)。Scheduler のワーカーは
/// `denno-scheduler` と命名されているので、名前で数えれば他のスレッドの
/// 出入りに影響されない。
#[cfg(target_os = "linux")]
fn scheduler_thread_count() -> usize {
    std::fs::read_dir("/proc/self/task")
        .map(|it| {
            it.filter_map(|e| e.ok())
                .filter(|e| {
                    std::fs::read_to_string(e.path().join("comm"))
                        .map(|s| s.trim() == "denno-scheduler")
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0)
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn repeated_aborted_streams_do_not_leak_scheduler_threads() {
    let _g = serial().await;

    // 直前のテストの Scheduler は drop で送信側を閉じるだけなので、ワーカーの
    // 終了はこのテストの開始に間に合わないことがある (固定 sleep では測れない)。
    // 終了という観測可能な状態を期限付きで待ってから基準を取る。
    wait_until("前のテストのワーカースレッド終了", 10, || {
        scheduler_thread_count() == 0
    })
    .await;
    assert_eq!(
        scheduler_thread_count(),
        0,
        "直列化しているのに既存のワーカースレッドが居る"
    );

    let engine = engine(DELAY_MS);
    let sched = scheduler(&engine);
    wait_until("ワーカースレッドの起動", 5, || scheduler_thread_count() == 1).await;
    assert_eq!(
        scheduler_thread_count(),
        1,
        "Scheduler::spawn でワーカースレッドが 1 本だけ増えない"
    );

    let cycles = 12usize;
    for cycle in 0..cycles {
        // 0 / 1 / 2 本読んでから drop する (3 経路を巡回)。
        let read = cycle % 3;
        match cycle % 3 {
            0 => {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(8);
                sched
                    .submit_stream(None, msg("t0"), params(256), None, None, None, tx)
                    .expect("submit_stream");
                drain_n(&mut rx, read, "anthropic").await;
                drop(rx);
            }
            1 => {
                let (tx, mut rx) = tokio::sync::mpsc::channel(8);
                sched
                    .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
                    .expect("submit_openai_stream");
                drain_n(&mut rx, read, "openai").await;
                drop(rx);
            }
            _ => {
                let (tx, mut rx) = tokio::sync::mpsc::channel(8);
                sched
                    .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
                    .expect("submit_openai_stream");
                drain_n(&mut rx, read, "ollama").await;
                drop(rx);
            }
        }

        wait_idle(&engine, &sched, WAIT.as_secs()).await;
        assert_eq!(slot_busy(&engine), 0, "cycle {cycle}: スロットが漏れる");
        assert_eq!(sched.in_flight(), 0, "cycle {cycle}: in_flight");
        assert_eq!(sched.pending(), 0, "cycle {cycle}: pending");
        assert_eq!(
            scheduler_thread_count(),
            1,
            "cycle {cycle}: ワーカースレッドが増減した"
        );
    }

    let st = sched.stats();
    assert_eq!(
        st.aborted_disconnected, cycles,
        "全サイクルが切断打ち切りに数えられていない: {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "期限打ち切りに化けた: {st:?}");
    assert_eq!(st.completed, 0, "打ち切りが完了に数えられた: {st:?}");

    // Scheduler を drop すると送信側が閉じ、ワーカーは recv の Err で終了する。
    drop(sched);
    wait_until("ワーカースレッドの終了", 10, || scheduler_thread_count() == 0).await;
    assert_eq!(
        scheduler_thread_count(),
        0,
        "Scheduler を drop してもワーカースレッドが残る"
    );
}
