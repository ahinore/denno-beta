//! Task 2081: スケジューラの admission control / 待ちタイムアウト /
//! 同時キャンセルの監査テスト。
//!
//! 監査する不変条件 (実装は `src/scheduler.rs` の worker / admit_job / enqueue):
//!
//! 1. **会計の完全分配**: 受付したジョブは必ず `completed` / `aborted_timeout` /
//!    `aborted_disconnected` / `aborted_error` のどれか 1 つにだけ計上され、
//!    4 つの合計が受付数に一致する (二重計上も取りこぼしも無い)。
//! 2. **ゼロ復帰**: 成功・キャンセル・待ちタイムアウト・エラーが混在した波の後で、
//!    `pending` と `in_flight` は厳密に 0 に戻り、KV スロットの busy 数も 0 になる
//!    (permit / slot の漏れが無い)。
//! 3. **待ちタイムアウトはスロットを取らない**: `Limits::admit` を超えて待った
//!    ジョブは、KV スロットを install せずにエラーで返る。高同時度で大量に
//!    タイムアウトさせても後続の正常ジョブが全スロットを使える。
//! 4. **キュー深度上限**: `max_queue` を超える受付は `QueueFull` で拒否され、
//!    拒否は `pending` を消費しない。実効容量は `max_queue.max(1)`。
//! 5. **同時実行上限**: 同時に進行するジョブ数は `MAX_ACTIVE_SESSIONS` を超えない。
//!
//! 同期方針: 壁時計の sleep で順序を作らない箇所は、エンジン Mutex をテストが
//! 保持してワーカーを admit で止める / Condvar ゲートで decode を止める、の
//! 2 種類だけ。待ちはすべて上限付きで、上限に達したらパニックする。
//! CPU のみ (ダミーモデル / ダミートークナイザ)。実モデルは使わない。

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams};
use denno_server::{Limits, Scheduler, MAX_ACTIVE_SESSIONS};

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

/// 決定論モデル。`fail_on` の印トークンを含む prefill は必ず失敗する。
/// EOS を返さないので、生成は常に `max_tokens` で止まる (完走が決定的)。
struct AuditModel {
    delay: Duration,
    fail_on: Option<u32>,
}

impl AuditModel {
    /// 入力から content の印 (語彙内・EOS 以外の最初のトークン) を選ぶ。
    /// ダミーの fallback chat template のトークンは語彙外 ([UNK] = 20) なので、
    /// 最初に現れる語彙内トークンが content の先頭語になる。
    fn marker(tokens: &[u32]) -> Option<u32> {
        tokens
            .iter()
            .copied()
            .find(|&t| (t as usize) < DUMMY_VOCAB && t != DUMMY_EOS)
    }

    fn next_logits(tokens: &[u32]) -> Vec<f32> {
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        logits
    }
}

impl Model for AuditModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if tokens.len() > 1 {
            if let Some(m) = Self::marker(tokens) {
                if self.fail_on == Some(m) {
                    anyhow::bail!("synthetic prefill failure (marker {m})");
                }
            }
        }
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        // P17e: 需要ベース確保 (書き込み前に容量確保) のダミー側契約
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        Ok(Self::next_logits(tokens))
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

/// prefill は通し、decode (KV が空でない forward) だけ Condvar ゲートで止める。
/// テストが `release` するまでどの Run も完了しない = キャンセル検知の時点を
/// 決定的にできる。
struct GatedModel {
    gate: Arc<(Mutex<bool>, Condvar)>,
}

fn release(gate: &Arc<(Mutex<bool>, Condvar)>) {
    let (lock, cv) = &**gate;
    *lock.lock().unwrap() = true;
    cv.notify_all();
}

impl Model for GatedModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if !cache.is_empty() {
            let (lock, cv) = &*self.gate;
            let mut open = lock.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        Ok(AuditModel::next_logits(tokens))
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn user_msg(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn engine_with(model: Box<dyn Model>) -> Arc<Mutex<Engine>> {
    let tok = dummy_tokenizer().unwrap();
    Arc::new(Mutex::new(Engine::from_parts(
        model,
        tok,
        "denno-test",
        None,
    )))
}

fn scheduler_with(
    model: Box<dyn Model>,
    max_queue: usize,
    limits: Limits,
) -> (Scheduler, Arc<Mutex<Engine>>) {
    let engine = engine_with(model);
    let sched = Scheduler::spawn_with_limits(engine.clone(), max_queue, limits);
    (sched, engine)
}

fn slot_busy(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_busy_count()
}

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

fn wait_idle(sched: &Scheduler, secs: u64) -> bool {
    wait_until(|| sched.in_flight() == 0 && sched.pending() == 0, secs)
}

async fn run_chat(
    sched: &Scheduler,
    content: &str,
    max_tokens: usize,
) -> anyhow::Result<ChatOutput> {
    let rx = sched
        .submit_chat(
            None,
            user_msg(content),
            params(max_tokens),
            None,
            None,
            None,
        )
        .expect("Chat が QueueFull で拒否された (テストの max_queue を見直す)");
    tokio::time::timeout(Duration::from_secs(30), rx)
        .await
        .expect("Chat が 30s 以内に返らない (ワーカーが塞がっている)")
        .expect("Chat の応答チャネルが落ちた")
}

// ---------------------------------------------------------------------------
// 1. 成功 / キャンセル / 待ちタイムアウト / エラーを 1 本の波に混ぜる
// ---------------------------------------------------------------------------

/// 4 種の結末を 1 つのスケジューラで作る。各ジョブは必ず 1 つだけ計上され、
/// 波の後に `pending` / `in_flight` / busy スロットが 0 に戻る。
///
/// 手順 (順序はエンジン Mutex で固定):
/// 1. エンジン Mutex を保持したまま T を受付 (worker は pull して admit で止まる)。
/// 2. `admit` 予算 (150ms) を超えるまで待つ。
/// 3. S (成功) と C (キャンセル) を受付して C の受信側を drop。
/// 4. Mutex を解放 -> T はタイムアウト、S は完走、C は切断として回収。
/// 5. 最後に prefill が失敗する E を流す。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_wave_partitions_every_request_and_returns_to_zero() {
    let (sched, engine) = scheduler_with(
        Box::new(AuditModel {
            delay: Duration::from_millis(1),
            fail_on: Some(9),
        }),
        16,
        Limits {
            admit: Duration::from_millis(150),
            ..Limits::default()
        },
    );

    let guard = engine.lock().unwrap();

    // T: 待ちタイムアウトの対象
    let t_rx = sched
        .submit_chat(None, user_msg("t13"), params(2), None, None, None)
        .expect("T が拒否された");
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "T が pull されない (in_flight={})",
        sched.in_flight()
    );
    // admit 予算 (150ms) を確実に超えさせる
    std::thread::sleep(Duration::from_millis(400));

    // S: 成功するジョブ / C: キュー内でキャンセルされるジョブ
    let s_rx = sched
        .submit_chat(None, user_msg("t14"), params(2), None, None, None)
        .expect("S が拒否された");
    let c_rx = sched
        .submit_chat(None, user_msg("t15"), params(2), None, None, None)
        .expect("C が拒否された");
    drop(c_rx);

    drop(guard);

    let s_out = tokio::time::timeout(Duration::from_secs(20), s_rx)
        .await
        .expect("S が 20s 以内に返らない")
        .expect("S の応答チャネルが落ちた")
        .expect("S がエラー");
    assert_eq!(s_out.output_tokens, 2, "S の生成数が違う");

    let t_err = tokio::time::timeout(Duration::from_secs(20), t_rx)
        .await
        .expect("T が 20s 以内に返らない (ワーカーが塞がっている)")
        .expect("T の応答チャネルが落ちた")
        .expect_err("T (待ちタイムアウト) が成功してしまった");
    assert!(
        format!("{t_err:#}").contains("queue/slot wait"),
        "T の打ち切り理由が想定外: {t_err:#}"
    );

    // E: install 後の prefill で失敗するジョブ
    let e_err = run_chat(&sched, "t9", 2)
        .await
        .expect_err("E (prefill 失敗) が成功してしまった");
    assert!(
        format!("{e_err:#}").contains("synthetic prefill failure"),
        "E のエラー理由が想定外: {e_err:#}"
    );

    assert!(
        wait_idle(&sched, 10),
        "波の後に idle に戻らない (in_flight={}, pending={})",
        sched.in_flight(),
        sched.pending()
    );
    let st = sched.stats();
    assert_eq!(st.completed, 1, "成功計数が違う: {st:?}");
    assert_eq!(st.aborted_timeout, 1, "タイムアウト計数が違う: {st:?}");
    assert_eq!(st.aborted_disconnected, 1, "切断計数が違う: {st:?}");
    assert_eq!(st.aborted_error, 1, "エラー計数が違う: {st:?}");
    assert_eq!(
        st.completed + st.aborted_timeout + st.aborted_disconnected + st.aborted_error,
        4,
        "4 つの計数の合計が受付数 (4) と一致しない: {st:?}"
    );
    assert_eq!(slot_busy(&engine), 0, "波の後に KV スロットが漏れている");
}

// ---------------------------------------------------------------------------
// 2. 高同時度の待ちタイムアウト: スロットを取らず、後続は全スロットを使える
// ---------------------------------------------------------------------------

/// `MAX_ACTIVE_SESSIONS` の 10 倍のジョブを待ち行列に積み、全件を admit 予算
/// 超過でタイムアウトさせる。1 件も KV スロットを install せず、会計は 0 に戻り、
/// 直後の正常ジョブが完走する (permit / slot の漏れが無い)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[allow(clippy::assertions_on_constants)] // 前提条件を定数で固定する
async fn many_queued_waiters_time_out_without_taking_slots() {
    const N: usize = 40;
    assert!(
        N > MAX_ACTIVE_SESSIONS * 4,
        "前提: N は同時実行上限より十分大きい"
    );

    let (sched, engine) = scheduler_with(
        Box::new(AuditModel {
            delay: Duration::ZERO,
            fail_on: None,
        }),
        64,
        Limits {
            admit: Duration::from_millis(100),
            ..Limits::default()
        },
    );

    let guard = engine.lock().unwrap();
    let mut rxs = Vec::new();
    for _ in 0..N {
        let rx = sched
            .submit_chat(None, user_msg("t13"), params(2), None, None, None)
            .unwrap_or_else(|_| panic!("{N} 件が max_queue=64 で拒否された"));
        rxs.push(rx);
    }
    // worker は先頭 1 件を pull して admit で止まっている (残りは待ち行列)
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "ワーカーが 1 件目を pull しない (in_flight={})",
        sched.in_flight()
    );
    assert!(
        wait_until(|| sched.in_flight() + sched.pending() == N, 5),
        "受付が計上されない (in_flight={}, pending={})",
        sched.in_flight(),
        sched.pending()
    );

    // 全件を admit 予算 (100ms) 超過にする
    std::thread::sleep(Duration::from_millis(400));
    drop(guard);

    for (i, rx) in rxs.into_iter().enumerate() {
        let res = tokio::time::timeout(Duration::from_secs(30), rx)
            .await
            .unwrap_or_else(|_| panic!("{i} 件目が 30s 以内に返らない (ワーカーが塞がっている)"))
            .unwrap_or_else(|_| panic!("{i} 件目の応答チャネルが落ちた"));
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("{i} 件目 (待ちタイムアウト) が成功してしまった"),
        };
        assert!(
            format!("{err:#}").contains("queue/slot wait"),
            "{i} 件目の打ち切り理由が想定外: {err:#}"
        );
    }

    assert!(
        wait_idle(&sched, 10),
        "タイムアウト波の後に idle に戻らない (in_flight={}, pending={})",
        sched.in_flight(),
        sched.pending()
    );
    let st = sched.stats();
    assert_eq!(st.aborted_timeout, N, "タイムアウト計数が違う: {st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(
        slot_busy(&engine),
        0,
        "タイムアウトした待ち行列がスロットを漏らした"
    );

    // 回復: 正常ジョブがスロットを取って完走する
    let out = run_chat(&sched, "t14", 2)
        .await
        .expect("タイムアウト波の後の正常ジョブがエラー");
    assert_eq!(out.output_tokens, 2);
    assert!(wait_idle(&sched, 10), "正常ジョブの後に idle に戻らない");
    assert_eq!(sched.stats().completed, 1, "{:?}", sched.stats());
    assert_eq!(
        slot_busy(&engine),
        0,
        "正常ジョブの後に KV スロットが漏れている"
    );
}

// ---------------------------------------------------------------------------
// 3. 複数スレッドからの同時受付 + キャンセル (permit / slot の漏れ)
// ---------------------------------------------------------------------------

/// 4 スレッドが並行に受付し、半分の受信側を即座に drop する。decode はゲートで
/// 止めてあるので、キャンセルされたジョブが「完了」に化けることはない。
/// 波の後、会計は受付数に完全分配され、`pending` / `in_flight` / busy は 0。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_submitters_with_cancellations_partition_and_return_to_zero() {
    const THREADS: usize = 4;
    const PER_THREAD: usize = 12;
    const TOTAL: usize = THREADS * PER_THREAD;

    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let (sched, engine) = scheduler_with(
        Box::new(GatedModel { gate: gate.clone() }),
        128,
        Limits::default(),
    );
    let sched = Arc::new(sched);

    let mut handles = Vec::new();
    for t in 0..THREADS {
        let sched = sched.clone();
        handles.push(std::thread::spawn(move || {
            let mut keep = Vec::new();
            for i in 0..PER_THREAD {
                let content = format!("t{} t13", (t * PER_THREAD + i) % 12);
                let rx = sched
                    .submit_chat(None, user_msg(&content), params(2), None, None, None)
                    .expect("同時受付が QueueFull で拒否された (max_queue=128)");
                if (t + i) % 2 == 0 {
                    drop(rx); // キュー内 / 進行中のキャンセル
                } else {
                    keep.push(rx);
                }
            }
            keep
        }));
    }
    let mut keep = Vec::new();
    for h in handles {
        keep.extend(h.join().expect("受付スレッドがパニックした"));
    }
    let survivors = keep.len();
    let cancelled = TOTAL - survivors;
    assert!(
        survivors > 0 && cancelled > 0,
        "キャンセルと成功の両方が無い"
    );

    // すべてのキャンセル (drop) が済んでから decode を解放する。
    // ゲート閉の間に worker は同時実行上限まで pull し、decode で止まる
    // (キャンセル分が sweep で抜けるため、進行数は上限ちょうどとは限らない)。
    assert!(
        wait_until(|| sched.in_flight() > 0, 10),
        "decode ゲート閉の間に進行中の Run が無い"
    );
    let in_flight = sched.in_flight();
    assert!(
        in_flight <= MAX_ACTIVE_SESSIONS,
        "同時進行が上限を超えた: in_flight={in_flight} > {MAX_ACTIVE_SESSIONS}"
    );
    release(&gate);

    for (i, rx) in keep.into_iter().enumerate() {
        let out = tokio::time::timeout(Duration::from_secs(30), rx)
            .await
            .unwrap_or_else(|_| panic!("{i} 件目の生存ジョブが 30s 以内に完了しない"))
            .unwrap_or_else(|_| panic!("{i} 件目の応答チャネルが落ちた"))
            .unwrap_or_else(|e| panic!("{i} 件目の生存ジョブがエラー: {e:#}"));
        assert_eq!(out.output_tokens, 2, "{i} 件目の生成数が違う");
    }

    assert!(
        wait_idle(&sched, 10),
        "同時波の後に idle に戻らない (in_flight={}, pending={})",
        sched.in_flight(),
        sched.pending()
    );
    let st = sched.stats();
    assert_eq!(st.completed, survivors, "成功計数が生存数と違う: {st:?}");
    assert_eq!(
        st.aborted_disconnected, cancelled,
        "キャンセル計数が drop 数と違う: {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(
        st.completed + st.aborted_timeout + st.aborted_disconnected + st.aborted_error,
        TOTAL,
        "4 つの計数の合計が受付数と一致しない: {st:?}"
    );
    assert_eq!(sched.in_flight(), 0, "idle 判定後も in_flight が残っている");
    assert_eq!(
        slot_busy(&engine),
        0,
        "同時波の後に KV スロットが漏れている"
    );
}

// ---------------------------------------------------------------------------
// 4. キュー深度上限: 超過は拒否され、拒否は会計を汚さない
// ---------------------------------------------------------------------------

/// `max_queue = 3` のとき、ワーカーを止めた状態で待ち行列に 3 件だけ入り、
/// 4 件目は `QueueFull` で拒否される。拒否は `pending` を消費せず、解放後は
/// 受付済み 4 件 (進行中 1 + 待ち 3) がすべて完走する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_depth_cap_rejects_overflow_without_accounting_leak() {
    const CAP: usize = 3;
    let (sched, engine) = scheduler_with(
        Box::new(AuditModel {
            delay: Duration::from_millis(1),
            fail_on: None,
        }),
        CAP,
        Limits::default(),
    );
    assert_eq!(sched.max_queue(), CAP);

    let guard = engine.lock().unwrap();
    let a = sched
        .submit_chat(None, user_msg("t13"), params(2), None, None, None)
        .expect("A が拒否された");
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "A が pull されない (in_flight={})",
        sched.in_flight()
    );

    let mut rxs = Vec::new();
    for i in 0..CAP {
        let content = format!("t{} t13", 13 + i);
        let rx = sched
            .submit_chat(None, user_msg(&content), params(2), None, None, None)
            .unwrap_or_else(|_| panic!("{i} 件目 (容量内) が拒否された"));
        rxs.push(rx);
    }
    assert_eq!(sched.pending(), CAP, "容量内の受付が待ち行列に載っていない");

    // 容量 + 1 件目は拒否され、会計 (pending) を動かさない
    let overflow = sched.submit_chat(None, user_msg("t15"), params(2), None, None, None);
    assert!(
        overflow.is_err(),
        "キュー深度上限を超えた受付が通ってしまった"
    );
    assert_eq!(sched.pending(), CAP, "拒否が pending を消費した");
    assert_eq!(sched.in_flight(), 1, "拒否が in_flight を動かした");

    drop(guard);

    let out = tokio::time::timeout(Duration::from_secs(20), a)
        .await
        .expect("A が 20s 以内に返らない")
        .expect("A の応答チャネルが落ちた")
        .expect("A がエラー");
    assert_eq!(out.output_tokens, 2);
    for (i, rx) in rxs.into_iter().enumerate() {
        let out = tokio::time::timeout(Duration::from_secs(20), rx)
            .await
            .unwrap_or_else(|_| panic!("待ち {i} 件目が 20s 以内に返らない"))
            .unwrap_or_else(|_| panic!("待ち {i} 件目の応答チャネルが落ちた"))
            .unwrap_or_else(|e| panic!("待ち {i} 件目がエラー: {e:#}"));
        assert_eq!(out.output_tokens, 2);
    }

    assert!(wait_idle(&sched, 10), "完了後に idle に戻らない");
    let st = sched.stats();
    assert_eq!(st.completed, CAP + 1, "受付済みの完了数が違う: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&engine), 0, "完了後に KV スロットが漏れている");
}

// ---------------------------------------------------------------------------
// 5. `max_queue = 0` の実効容量は 1 (床)
// ---------------------------------------------------------------------------

/// `max_queue = 0` でも実効容量は `max_queue.max(1) = 1` で、待ち 1 件までは
/// 受付でき、2 件目は拒否される。`max_queue()` は設定値 (0) を返す。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zero_max_queue_behaves_as_capacity_one() {
    let (sched, engine) = scheduler_with(
        Box::new(AuditModel {
            delay: Duration::from_millis(1),
            fail_on: None,
        }),
        0,
        Limits::default(),
    );
    assert_eq!(sched.max_queue(), 0, "設定値はそのまま返る");

    let guard = engine.lock().unwrap();
    let a = sched
        .submit_chat(None, user_msg("t13"), params(2), None, None, None)
        .expect("A が拒否された");
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "A が pull されない (in_flight={})",
        sched.in_flight()
    );

    let b = sched
        .submit_chat(None, user_msg("t14"), params(2), None, None, None)
        .expect("実効容量 1 の 1 件目が拒否された");
    assert_eq!(sched.pending(), 1, "実効容量 1 の待ちが載っていない");

    let c = sched.submit_chat(None, user_msg("t15"), params(2), None, None, None);
    assert!(c.is_err(), "実効容量 1 を超えた 2 件目が通ってしまった");
    assert_eq!(sched.pending(), 1, "拒否が pending を消費した");

    drop(guard);

    for (i, rx) in [a, b].into_iter().enumerate() {
        let out = tokio::time::timeout(Duration::from_secs(20), rx)
            .await
            .unwrap_or_else(|_| panic!("{i} 件目が 20s 以内に返らない"))
            .expect("応答チャネルが落ちた")
            .expect("ジョブがエラー");
        assert_eq!(out.output_tokens, 2);
    }

    assert!(wait_idle(&sched, 10), "完了後に idle に戻らない");
    assert_eq!(sched.stats().completed, 2, "{:?}", sched.stats());
    assert_eq!(slot_busy(&engine), 0, "完了後に KV スロットが漏れている");
}
