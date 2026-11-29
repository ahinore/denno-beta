//! Task 3134: 同時リクエストのキャンセル (要求 future の drop) を全段階で監査する。
//!
//! 監査対象の段階 (実装 `src/scheduler.rs` の worker / admit_job / sweep):
//!
//! 1. **queued** — 受付済みでワーカーがまだ pull していない段階で受信側を drop。
//!    pull 時の `admit` または次のステップ境界スイープが切断を検知し、
//!    `aborted_disconnected` に 1 本だけ数える。
//! 2. **prefill** — エンジンロックを握った prefill forward の実行中に drop。
//!    forward が返った直後の境界で打ち切り、decode は 1 回も走らない。
//! 3. **mid-decode** — decode が数步進んだ時点で drop。打ち切り後に forward が
//!    増えない (生成が続かない) ことまで見る。
//! 4. **post-decode** — 生成が完了して `completed` に計上された後に受信側を drop
//!    しても計数は変わらない (完了が切断で上書きされない)。
//!
//! 固定する会計不変条件:
//!
//! - `in_flight <= MAX_ACTIVE_SESSIONS` (同時実行上限)。
//! - `pending <= max_queue` (待ち行列深度)。容量超過の submit は `QueueFull` で
//!   拒否され、待ち行列・in_flight を消費しない。
//! - 全リクエストについて
//!   `completed + aborted_timeout + aborted_disconnected + aborted_error`
//!   が受付数と厳密に一致する (二重計上も取りこぼしも無い)。
//! - 打ち切り / 完了後は `in_flight == 0` / `pending == 0` /
//!   `slot_busy_count() == 0` / `slot_reserved_total() == 0`。
//!
//! 決定論性: 固定 sleep で段階を作らない。prefill はモデル側のゲートで forward を
//! 止め、mid-decode は forward 回数の観測、post-decode は `stats().completed` の
//! 観測で遷移させる (すべて期限付きポーリング)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{Limits, Scheduler, MAX_ACTIVE_SESSIONS};
use tokio::time::timeout;

/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// ゲート待ちの上限。
const GATE_WAIT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------
// モデル: EOS を出さない決定論的モデル (max_tokens でのみ停止)
// ---------------------------------------------------------------------------

/// prefill / decode の forward 回数。
#[derive(Default)]
struct Counts {
    prefill: AtomicUsize,
    decode: AtomicUsize,
}

impl Counts {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn prefill(&self) -> usize {
        self.prefill.load(Ordering::SeqCst)
    }

    fn decode(&self) -> usize {
        self.decode.load(Ordering::SeqCst)
    }
}

/// prefill forward を入口で止めるゲート (テストが `release` するまで返らない)。
#[derive(Default)]
struct Gate {
    /// prefill forward に入った回数。
    entered: AtomicUsize,
    /// 解放済みの世代番号。
    released: AtomicUsize,
    pair: Mutex<()>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// 世代 `gen` まで解放されるのを待つ (期限付き。ハングさせない)。
    fn wait(&self, gen: usize) {
        let deadline = Instant::now() + GATE_WAIT;
        let mut g = self.pair.lock().unwrap();
        while self.released.load(Ordering::SeqCst) < gen {
            let now = Instant::now();
            if now >= deadline {
                // 期限切れでも forward は返す (テストは計数の不一致で落ちる)。
                return;
            }
            let (g2, _) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = g2;
        }
    }

    fn release(&self, gen: usize) {
        self.released.store(gen, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

/// EOS を出さないモデル。`delay` で 1 forward の実時間を制御する。
/// `gate` が Some のとき prefill forward は入口で止まる。
struct NoEosModel {
    delay: Duration,
    ctx: usize,
    counts: Arc<Counts>,
    gate: Option<Arc<Gate>>,
}

impl Model for NoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if tokens.len() > 1 {
            let gen = self.counts.prefill.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(gate) = &self.gate {
                gate.entered.fetch_add(1, Ordering::SeqCst);
                gate.wait(gen);
            }
        } else {
            self.counts.decode.fetch_add(1, Ordering::SeqCst);
        }
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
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

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn engine_with(model: Box<dyn Model>) -> Arc<Mutex<Engine>> {
    let tok = dummy_tokenizer().unwrap();
    Arc::new(Mutex::new(Engine::from_parts(model, tok, "denno-test", None)))
}

fn no_eos_engine(delay: Duration) -> (Arc<Mutex<Engine>>, Arc<Counts>) {
    let counts = Counts::new();
    let model = Box::new(NoEosModel { delay, ctx: 256, counts: counts.clone(), gate: None });
    (engine_with(model), counts)
}

fn params(max_tokens: usize) -> GenParams {
    GenParams { max_tokens, temperature: Some(0.0), ..Default::default() }
}

fn user_msg() -> Vec<ChatMessage> {
    vec![ChatMessage { role: "user".into(), content: "t0 t1 t2 t3".into() }]
}

/// 条件が真になるまで待つ (期限付き)。
fn wait_until(mut cond: impl FnMut() -> bool, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    cond()
}

/// 会計が 0 に戻るまで待つ。
fn wait_idle(sched: &Scheduler, secs: u64) -> bool {
    wait_until(|| sched.in_flight() == 0 && sched.pending() == 0, secs)
}

fn slot_busy(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_reserved_total()
}

/// 全リクエストがちょうど 1 つの終端状態に数えられていることを確認する。
fn assert_accounted(sched: &Scheduler, submitted: usize) {
    let st = sched.stats();
    let sum = st.completed + st.aborted_timeout + st.aborted_disconnected + st.aborted_error;
    assert_eq!(
        sum, submitted,
        "終端計数の合計が受付数と一致しない (submitted = {submitted}): {st:?}"
    );
}

fn assert_clean(engine: &Arc<Mutex<Engine>>, sched: &Scheduler) {
    assert!(wait_idle(sched, WAIT.as_secs()), "in_flight/pending が 0 に戻らない");
    assert_eq!(sched.in_flight(), 0, "in_flight が残っている");
    assert_eq!(sched.pending(), 0, "pending が残っている");
    assert_eq!(slot_busy(engine), 0, "KV スロットが漏れている");
    assert_eq!(slot_reserved(engine), 0, "KV 予約トークンが漏れている");
}

// ---------------------------------------------------------------------------
// 1. queued: pull 前の drop
// ---------------------------------------------------------------------------

/// ワーカーをエンジンロックで止めたまま、1 本を実行中・3 本を待ち行列に積む。
/// 待ちの 3 本の受信側を drop してからロックを解放すると、3 本は pull 時に
/// 打ち切られ、実行中の 1 本は正常完了する (計数は 3 + 1 で厳密)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queued_drop_before_pull_is_counted_once() {
    let (engine, _counts) = no_eos_engine(Duration::from_millis(5));
    let sched = Scheduler::spawn_with_limits(engine.clone(), 4, Limits::default());

    let guard = engine.lock().unwrap();
    let rx_running = sched
        .submit_chat(None, user_msg(), params(2), None, None, None)
        .expect("1 本目は受理されるべき");
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "1 本目が pull されない (in_flight = {})",
        sched.in_flight()
    );

    let mut queued = Vec::new();
    for i in 0..3 {
        queued.push(
            sched
                .submit_chat(None, user_msg(), params(2), None, None, None)
                .unwrap_or_else(|_| panic!("待ち {i} 本目が QueueFull で拒否された")),
        );
    }
    assert!(wait_until(|| sched.pending() == 3, 5), "3 本が待ち行列に入らない");
    assert_eq!(sched.in_flight(), 1, "待ちを積んだ時点で実行数が変わった");

    // 待ち行列中の 3 本を drop する (ワーカーはまだ pull していない)。
    drop(queued);
    assert_eq!(sched.pending(), 3, "受信側の drop が待ち行列を消費した");

    drop(guard);

    let out = timeout(Duration::from_secs(20), rx_running)
        .await
        .expect("実行中の 1 本が 20s 以内に完了しない")
        .expect("応答チャネルが落ちた")
        .expect("実行中の 1 本がエラー");
    assert_eq!(out.output_tokens, 2);

    assert_clean(&engine, &sched);
    let st = sched.stats();
    assert_eq!(st.completed, 1, "正常完了が 1 でない: {st:?}");
    assert_eq!(st.aborted_disconnected, 3, "待ち行列中の drop が 3 でない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, 4);
}

// ---------------------------------------------------------------------------
// 2. prefill: forward 実行中の drop
// ---------------------------------------------------------------------------

/// prefill forward をゲートで止め、その間に受信側を drop する。ゲート解放後の
/// 境界スイープで打ち切り、decode は 1 回も走らない。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prefill_drop_aborts_before_first_decode() {
    let counts = Counts::new();
    let gate = Gate::new();
    let model = Box::new(NoEosModel {
        delay: Duration::ZERO,
        ctx: 256,
        counts: counts.clone(),
        gate: Some(gate.clone()),
    });
    let engine = engine_with(model);
    let sched = Scheduler::spawn_with_limits(engine.clone(), 4, Limits::default());

    let rx = sched
        .submit_chat(None, user_msg(), params(200), None, None, None)
        .expect("受理されるべき");
    assert!(
        wait_until(|| gate.entered.load(Ordering::SeqCst) == 1 && sched.in_flight() == 1, 10),
        "prefill の forward に入らない (in_flight = {})",
        sched.in_flight()
    );
    assert_eq!(counts.prefill(), 1, "prefill forward が 1 回でない");

    // prefill の forward が止まったまま受信側を drop し、forward を解放する。
    drop(rx);
    gate.release(1);

    assert_clean(&engine, &sched);
    assert_eq!(counts.prefill(), 1, "prefill forward が増えた");
    assert_eq!(counts.decode(), 0, "打ち切られた Run が decode を実行した");

    let st = sched.stats();
    assert_eq!(st.aborted_disconnected, 1, "prefill 中の drop が数えられていない: {st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, 1);
}

// ---------------------------------------------------------------------------
// 3. mid-decode: decode 途中の drop
// ---------------------------------------------------------------------------

/// decode が 3 步進んだ時点で受信側を drop する。打ち切り後は forward が
/// 1 回も増えない (生成が続かない)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mid_decode_drop_stops_generation_and_counts_disconnected() {
    let (engine, counts) = no_eos_engine(Duration::from_millis(10));
    let sched = Scheduler::spawn_with_limits(engine.clone(), 4, Limits::default());

    let rx = sched
        .submit_chat(None, user_msg(), params(200), None, None, None)
        .expect("受理されるべき");
    assert!(
        wait_until(|| counts.decode() >= 3 && sched.in_flight() == 1, 15),
        "decode が進まない (decode = {})",
        counts.decode()
    );

    drop(rx);
    assert_clean(&engine, &sched);

    let decode_at_abort = counts.decode();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        counts.decode(),
        decode_at_abort,
        "打ち切り後も decode forward が走った (生成が続いている)"
    );

    let st = sched.stats();
    assert_eq!(st.aborted_disconnected, 1, "mid-decode の drop が数えられていない: {st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, 1);
}

// ---------------------------------------------------------------------------
// 4. post-decode: 完了計上後の drop
// ---------------------------------------------------------------------------

/// 生成が完了して `completed` に計上された後に受信側を drop しても、計数は
/// 完了のまま (切断で上書きされない)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn post_decode_drop_does_not_change_completed_count() {
    let (engine, _counts) = no_eos_engine(Duration::ZERO);
    let sched = Scheduler::spawn_with_limits(engine.clone(), 4, Limits::default());

    let rx = sched
        .submit_chat(None, user_msg(), params(3), None, None, None)
        .expect("受理されるべき");
    assert!(
        wait_until(|| sched.stats().completed == 1, 10),
        "3 トークンの生成が完了しない: {:?}",
        sched.stats()
    );

    // 応答を受信せずに drop する (post-decode)。
    drop(rx);
    assert_clean(&engine, &sched);

    let st = sched.stats();
    assert_eq!(st.completed, 1, "完了計数が変わった: {st:?}");
    assert_eq!(st.aborted_disconnected, 0, "完了後の drop が切断として数えられた: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, 1);
}

// ---------------------------------------------------------------------------
// 5. ストリーム経路の mid-decode drop
// ---------------------------------------------------------------------------

/// SSE ストリーム (Job::Stream) でも、イベント受信側を decode 途中で drop すると
/// 同じ会計経路で打ち切られる (`aborted_disconnected` に 1 本)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_mid_decode_drop_counts_disconnected() {
    let (engine, counts) = no_eos_engine(Duration::from_millis(5));
    let sched = Scheduler::spawn_with_limits(engine.clone(), 4, Limits::default());

    let (tx, rx_events) = tokio::sync::mpsc::channel(64);
    sched
        .submit_stream(None, user_msg(), params(200), None, None, None, tx)
        .expect("受理されるべき");
    assert!(
        wait_until(|| counts.decode() >= 2 && sched.in_flight() == 1, 15),
        "decode が進まない (decode = {})",
        counts.decode()
    );

    drop(rx_events);
    assert_clean(&engine, &sched);

    let decode_at_abort = counts.decode();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(counts.decode(), decode_at_abort, "打ち切り後も decode が走った");

    let st = sched.stats();
    assert_eq!(st.aborted_disconnected, 1, "ストリームの drop が数えられていない: {st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, 1);
}

// ---------------------------------------------------------------------------
// 6. 高並列: 全段階の drop を同時に起こしても計数が厳密
// ---------------------------------------------------------------------------

/// 12 本を同時に投入し (上限 4 + 待ち 8)、すべての受信側を即座に drop する。
/// 各時点で `in_flight <= MAX_ACTIVE_SESSIONS` / `pending <= max_queue` を確認し、
/// 最終的に 12 本すべてが `aborted_disconnected` に 1 回ずつ数えられる。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn high_concurrency_drops_keep_counters_exact() {
    const N: usize = 12;
    let (engine, _counts) = no_eos_engine(Duration::from_millis(5));
    let max_queue = 32;
    let sched = Scheduler::spawn_with_limits(engine.clone(), max_queue, Limits::default());

    let mut rxs = Vec::new();
    for i in 0..N {
        let rx = sched
            .submit_chat(None, user_msg(), params(200), None, None, None)
            .unwrap_or_else(|_| panic!("{i} 本目が QueueFull で拒否された"));
        rxs.push(rx);
        // 投入の各時点で上限不変条件を確認する。
        assert!(
            sched.in_flight() <= MAX_ACTIVE_SESSIONS,
            "{i} 本目投入後: in_flight が上限超過 (in_flight = {})",
            sched.in_flight()
        );
        assert!(
            sched.pending() <= max_queue,
            "{i} 本目投入後: pending が max_queue 超過 (pending = {})",
            sched.pending()
        );
    }

    // 実行中・待ちを問わず全 12 本の受信側を drop する。
    drop(rxs);

    assert_clean(&engine, &sched);
    let st = sched.stats();
    assert_eq!(st.aborted_disconnected, N, "全 drop が {N} 本数えられていない: {st:?}");
    assert_eq!(st.completed, 0, "drop した要求が完了として数えられた: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, N);
}

// ---------------------------------------------------------------------------
// 7. 待ち行列深度の上限と拒否の非消費性
// ---------------------------------------------------------------------------

/// `max_queue = 4` で 1 本を実行中に 4 本を待ち行列へ積み、さらに 3 本を投入する。
/// 超過分は `QueueFull` で拒否され、`pending` は 4 のまま。受信側を drop して
/// ロックを解放すると、待ちの 4 本は打ち切られ、実行中の 1 本は完了する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_depth_bounded_and_rejections_do_not_consume_capacity() {
    const MAX_QUEUE: usize = 4;
    let (engine, _counts) = no_eos_engine(Duration::from_millis(5));
    let sched = Scheduler::spawn_with_limits(engine.clone(), MAX_QUEUE, Limits::default());

    let guard = engine.lock().unwrap();
    let rx_running = sched
        .submit_chat(None, user_msg(), params(2), None, None, None)
        .expect("1 本目は受理されるべき");
    assert!(wait_until(|| sched.in_flight() == 1, 5), "1 本目が pull されない");

    let mut queued = Vec::new();
    for i in 0..MAX_QUEUE {
        queued.push(
            sched
                .submit_chat(None, user_msg(), params(2), None, None, None)
                .unwrap_or_else(|_| panic!("待ち {i} 本目が QueueFull で拒否された")),
        );
    }
    assert_eq!(sched.pending(), MAX_QUEUE, "待ち行列が max_queue に達していない");

    // 容量超過分は拒否され、待ち行列を消費しない。
    let mut rejected = 0;
    for _ in 0..3 {
        if sched
            .submit_chat(None, user_msg(), params(2), None, None, None)
            .is_err()
        {
            rejected += 1;
        }
    }
    assert_eq!(rejected, 3, "容量超過の 3 本が QueueFull で拒否されなかった");
    assert_eq!(sched.pending(), MAX_QUEUE, "拒否が待ち行列を消費した");
    assert_eq!(sched.in_flight(), 1, "拒否が実行数を変えた");

    // 待ちの 4 本を drop してロックを解放する。
    drop(queued);
    drop(guard);

    let out = timeout(Duration::from_secs(20), rx_running)
        .await
        .expect("実行中の 1 本が 20s 以内に完了しない")
        .expect("応答チャネルが落ちた")
        .expect("実行中の 1 本がエラー");
    assert_eq!(out.output_tokens, 2);

    assert_clean(&engine, &sched);
    let st = sched.stats();
    assert_eq!(st.completed, 1, "正常完了が 1 でない: {st:?}");
    assert_eq!(st.aborted_disconnected, MAX_QUEUE, "待ちの drop が数えられていない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    // 拒否された 3 本は受付されていないので会計に入らない。
    assert_accounted(&sched, 1 + MAX_QUEUE);
}

// ---------------------------------------------------------------------------
// 8. 正常完了と打ち切りの混在: 合計が受付数と一致
// ---------------------------------------------------------------------------

/// 6 本を正常完了させた後に 6 本を投入し、実行中 4 本 + 待ち 2 本を drop する。
/// `completed == 6` / `aborted_disconnected == 6` で、合計が 12 に一致する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn healthy_and_aborted_mix_sums_to_submitted() {
    const SHORT: usize = 6;
    const LONG: usize = 6;
    let (engine, counts) = no_eos_engine(Duration::from_millis(10));
    let sched = Scheduler::spawn_with_limits(engine.clone(), 32, Limits::default());

    let mut shorts = Vec::new();
    for i in 0..SHORT {
        shorts.push(
            sched
                .submit_chat(None, user_msg(), params(2), None, None, None)
                .unwrap_or_else(|_| panic!("正常 {i} 本目が拒否された")),
        );
    }
    for (i, rx) in shorts.into_iter().enumerate() {
        let out = timeout(Duration::from_secs(20), rx)
            .await
            .unwrap_or_else(|_| panic!("正常 {i} 本目が完了しない"))
            .expect("応答チャネルが落ちた")
            .expect("正常要求がエラー");
        assert_eq!(out.output_tokens, 2);
    }
    assert!(wait_until(|| sched.stats().completed == SHORT, 10), "正常完了が数えられていない");
    let decode_before = counts.decode();

    let mut longs = Vec::new();
    for i in 0..LONG {
        longs.push(
            sched
                .submit_chat(None, user_msg(), params(200), None, None, None)
                .unwrap_or_else(|_| panic!("長い {i} 本目が拒否された")),
        );
    }
    assert!(
        wait_until(
            || sched.in_flight() == MAX_ACTIVE_SESSIONS && counts.decode() >= decode_before + 4,
            15
        ),
        "長い要求が実行に入らない (in_flight = {}, decode = {})",
        sched.in_flight(),
        counts.decode()
    );

    drop(longs);
    assert_clean(&engine, &sched);

    let st = sched.stats();
    assert_eq!(st.completed, SHORT, "正常完了が {SHORT} でない: {st:?}");
    assert_eq!(st.aborted_disconnected, LONG, "打ち切りが {LONG} でない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_accounted(&sched, SHORT + LONG);
}

// ---------------------------------------------------------------------------
// 9. 打ち切りサイクルの繰り返し: 計数がドリフトしない
// ---------------------------------------------------------------------------

/// 4 本ずつの drop を 3 サイクル繰り返す。各サイクル後に打ち切り計数が
/// ちょうど 4 ずつ増え、完了は 0、会計とスロットが 0 に戻る (二重計上・漏れ無し)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repeated_abort_cycles_do_not_drift_counters() {
    const PER_CYCLE: usize = 4;
    const CYCLES: usize = 3;
    let (engine, counts) = no_eos_engine(Duration::from_millis(5));
    let sched = Scheduler::spawn_with_limits(engine.clone(), 32, Limits::default());

    for cycle in 0..CYCLES {
        let decode_before = counts.decode();
        let mut rxs = Vec::new();
        for i in 0..PER_CYCLE {
            rxs.push(
                sched
                    .submit_chat(None, user_msg(), params(200), None, None, None)
                    .unwrap_or_else(|_| panic!("cycle {cycle}: {i} 本目が拒否された")),
            );
        }
        assert!(
            wait_until(
                || sched.in_flight() == MAX_ACTIVE_SESSIONS && counts.decode() > decode_before,
                10
            ),
            "cycle {cycle}: 実行に入らない (in_flight = {}, decode = {})",
            sched.in_flight(),
            counts.decode()
        );
        drop(rxs);
        assert_clean(&engine, &sched);

        let st = sched.stats();
        let want = PER_CYCLE * (cycle + 1);
        assert_eq!(
            st.aborted_disconnected, want,
            "cycle {cycle}: 打ち切り計数が {want} でない: {st:?}"
        );
        assert_eq!(st.completed, 0, "cycle {cycle}: {st:?}");
        assert_eq!(st.aborted_timeout, 0, "cycle {cycle}: {st:?}");
        assert_eq!(st.aborted_error, 0, "cycle {cycle}: {st:?}");
        assert_accounted(&sched, want);
        assert!(
            counts.decode() > decode_before,
            "cycle {cycle}: decode が一度も走っていない"
        );
    }
}
