//! Task 2631: スケジューラの FIFO 公平性・32 同時バースト (短/長混在) の
//! 無飢餓・ゼロリーク監査。
//!
//! 監査した不変条件 (実装は `src/scheduler.rs` の worker / admit_job):
//!
//! 1. **FIFO 公平性**: 受付キューは `mpsc::sync_channel` (FIFO)。worker は
//!    「空きスロット (MAX_ACTIVE_SESSIONS) がある限り先頭から pull し、pull 順に
//!    prefill する」ため、受付順 = prefill 開始順。生成長 (短/長) が混在しても
//!    後から入った短いジョブが先に prefill されることはない。
//! 2. **無飢餓**: 受付数 (32) が同時実行上限 (4) を大きく超えても全件が
//!    QueueFull で取りこぼされずに完了する。進行中は上限を超えない。
//! 3. **ゼロリーク**: 全件完了後に `in_flight == 0` / `pending == 0` /
//!    `slot_busy_count() == 0` / 打ち切り計数 0 に戻る。
//! 4. **飽和時のゼロリーク**: キュー容量を超えた分は `QueueFull` で即座に返り、
//!    受理済みの分は順番どおりに完走し、拒否が容量や KV スロットを消費しない。
//!
//! すべて CPU のみ (ダミーモデル / テスト用トークナイザ)。実モデルは使わない。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{DUMMY_CONTEXT, DUMMY_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{Scheduler, MAX_ACTIVE_SESSIONS};
use serde_json::json;

// ---------------------------------------------------------------------------
// モデル: prefill (入力長 > 1 の forward) の入力トークン列を記録する
// ---------------------------------------------------------------------------

/// prefill のたびに入力トークン列を `prefills` へ追記する。
/// decode の forward は入力長 1 なので記録されない — `prefills` の並びが
/// そのまま「prefill 開始順」になる。
///
/// EOS は出さない (`eos = false`) ので、生成は必ず `max_tokens` で止まる。
/// これで「短いジョブ」と「長いジョブ」の生成長を混在させられる。
struct AuditModel {
    delay: Duration,
    prefills: Arc<Mutex<Vec<Vec<u32>>>>,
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
            self.prefills.lock().unwrap().push(tokens.to_vec());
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
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

// ---------------------------------------------------------------------------
// トークナイザ: t0..t31 を一意な id 0..31 に割り当てる (Whitespace 分割)
// ---------------------------------------------------------------------------

/// 32 ジョブを一意に識別するための語彙。`t{i}` の id は `i`。
/// `[UNK]` は 32 (fallback テンプレートの "user:" / "assistant:" が落ちる)。
///
/// fallback テンプレートは `"user: {content}\n\nassistant:"` を Whitespace で
/// 分割するので、prompt は `[32, marker, 32]` になる。prefix cache の live
/// 再利用は「直前の prompt との共通接頭辞」を最大 `len - 1` まで取るが、
/// marker はジョブごとに一意なので共通接頭辞は高々 1 (先頭の UNK) に留まり、
/// 記録される prefill には必ず marker が含まれる。
fn marker_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for i in 0..32u32 {
        vocab.insert(format!("t{i}"), json!(i));
    }
    vocab.insert("[UNK]".to_string(), json!(32));
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]",
        },
    })
    .to_string();
    DennoTokenizer::from_json_str(&tok_json, None).expect("テスト用トークナイザの構築に失敗")
}

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn engine_with(prefills: Arc<Mutex<Vec<Vec<u32>>>>, delay: Duration) -> Arc<Mutex<Engine>> {
    let model = AuditModel { delay, prefills };
    Arc::new(Mutex::new(Engine::from_parts(
        Box::new(model),
        marker_tokenizer(),
        "denno-test",
        None,
    )))
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

/// ジョブ `i` のプロンプト (marker が一意になる)。
fn user_msg(i: usize) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: format!("t{i}"),
    }]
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

/// prefill 記録から marker トークン (id 0..=31) を出現順に抜き出す。
fn prefill_markers(prefills: &Arc<Mutex<Vec<Vec<u32>>>>) -> Vec<u32> {
    let seen = prefills.lock().unwrap();
    seen.iter()
        .map(|v| {
            *v.iter()
                .find(|&&t| t < 32)
                .unwrap_or_else(|| panic!("prefill に marker が無い: {v:?}"))
        })
        .collect()
}

/// `in_flight` の最大値を 1ms 間隔で採取するモニタ。
struct FlightMonitor {
    done: Arc<AtomicBool>,
    max_in_flight: Arc<AtomicUsize>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl FlightMonitor {
    fn start(sched: Arc<Scheduler>) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let handle = {
            let done = done.clone();
            let max_in_flight = max_in_flight.clone();
            std::thread::spawn(move || {
                while !done.load(Ordering::SeqCst) {
                    max_in_flight.fetch_max(sched.in_flight(), Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(1));
                }
            })
        };
        Self {
            done,
            max_in_flight,
            handle: Some(handle),
        }
    }

    fn finish(mut self) -> usize {
        self.done.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.max_in_flight.load(Ordering::SeqCst)
    }
}

// ---------------------------------------------------------------------------
// 1. 32 同時バースト (短/長混在): FIFO prefill 順 + 無飢餓 + ゼロリーク
// ---------------------------------------------------------------------------

/// エンジンロックを握って worker を 1 件目の admit で止め、32 件の受付順を
/// 確定させてからロックを解放する。解放後は 32 件が同時に処理され、
/// 短いジョブ (max_tokens = 2) と長いジョブ (max_tokens = 24) が混在しても
/// prefill 開始順は受付順のまま (FIFO) で、全件が完走する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_32_mixed_short_long_is_fifo_and_leaks_nothing() {
    const N: usize = 32;
    let prefills = Arc::new(Mutex::new(Vec::new()));
    // 1 forward = 1ms の遅延で「同時進行 (最大 4)」をモニタが観測できる幅を作る
    // (遅延 0 だとテストが数 ms で終わり、1ms 間隔の採取では 1 しか見えない)。
    let engine = engine_with(prefills.clone(), Duration::from_millis(1));
    let sched = Arc::new(Scheduler::spawn(engine.clone(), 64));

    // 短/長混在: 偶数 index = 短 (2)、奇数 index = 長 (24)
    let max_tokens_for = |i: usize| if i.is_multiple_of(2) { 2 } else { 24 };

    let guard = engine.lock().unwrap();

    // 1 件目が pull されて (in_flight = 1) admit で止まるまで待つ。
    let mut rxs = Vec::with_capacity(N);
    let rx0 = sched
        .submit_chat(
            None,
            user_msg(0),
            params(max_tokens_for(0)),
            None,
            None,
            None,
        )
        .expect("1 件目が受理されない (max_queue=64)");
    rxs.push(rx0);
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "1 件目が pull されない (in_flight={})",
        sched.in_flight()
    );

    // 残り 31 件は worker がエンジンロック待ちで止まっている間に積む
    // (= 32 件が「同時」に受け付けられた状態)。
    for i in 1..N {
        let rx = sched
            .submit_chat(
                None,
                user_msg(i),
                params(max_tokens_for(i)),
                None,
                None,
                None,
            )
            .unwrap_or_else(|_| panic!("{i} 件目が QueueFull で拒否された (max_queue=64)"));
        rxs.push(rx);
    }
    assert_eq!(sched.pending(), N - 1, "待ち行列に 31 件そろっていない");

    let monitor = FlightMonitor::start(sched.clone());
    drop(guard);

    // 全件完走 (飢餓なし) + 生成長が期待どおり
    for (i, rx) in rxs.into_iter().enumerate() {
        let out = tokio::time::timeout(Duration::from_secs(60), rx)
            .await
            .unwrap_or_else(|_| panic!("{i} 件目が 60s 以内に完了しない (飢餓)"))
            .unwrap_or_else(|_| panic!("{i} 件目の応答チャネルが落ちた"))
            .unwrap_or_else(|e| panic!("{i} 件目がエラー: {e:#}"));
        assert_eq!(
            out.output_tokens,
            max_tokens_for(i),
            "{i} 件目の生成数が違う"
        );
    }
    let max_in_flight = monitor.finish();

    assert!(
        wait_idle(&sched, 10),
        "完了後に in_flight/pending が 0 に戻らない"
    );

    // FIFO: prefill 開始順 = 受付順
    let order = prefill_markers(&prefills);
    let expected: Vec<u32> = (0..N as u32).collect();
    assert_eq!(
        order, expected,
        "prefill の開始順が受付順と違う (FIFO 公平性の破れ): {order:?}"
    );

    // ゼロリーク: 計数と KV スロット
    let st = sched.stats();
    assert_eq!(st.completed, N, "完了計数が受付数と一致しない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    {
        let g = engine.lock().unwrap();
        assert_eq!(
            g.slot_busy_count(),
            0,
            "完了後も KV スロットが busy のまま (リーク)"
        );
        assert!(
            g.slot_count() >= MAX_ACTIVE_SESSIONS,
            "スロット数が同時実行上限より少ない: {}",
            g.slot_count()
        );
    }

    // 進行中は上限を超えず、実際に並行していた (テストの前提確認)
    assert!(
        max_in_flight <= MAX_ACTIVE_SESSIONS,
        "進行中が上限を超えた: max={max_in_flight}"
    );
    assert!(
        max_in_flight >= 2,
        "並行進行が観測できない (max={max_in_flight}) — テストの前提が崩れている"
    );
}

// ---------------------------------------------------------------------------
// 2. 飽和バースト: 容量超過分は QueueFull、受理分は FIFO で完走・ゼロリーク
// ---------------------------------------------------------------------------

/// キュー容量 8 の状態で 32 件を投入する。worker は 1 件目を pull して
/// エンジンロック待ちで止まっているので、キューには先頭から 8 件だけが入り、
/// 残り 23 件は `QueueFull` で即座に返る。ロック解放後、受理済み 9 件は
/// 受付順 (marker 0..=8) に prefill され、拒否は容量も KV スロットも消費しない。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn saturated_burst_rejects_excess_without_leaking_capacity() {
    const N: usize = 32;
    const QUEUE: usize = 8;
    let prefills = Arc::new(Mutex::new(Vec::new()));
    let engine = engine_with(prefills.clone(), Duration::ZERO);
    let sched = Arc::new(Scheduler::spawn(engine.clone(), QUEUE));

    let guard = engine.lock().unwrap();

    // 1 件目: worker が pull してエンジンロック待ちになる
    let mut accepted = Vec::new();
    let rx0 = sched
        .submit_chat(None, user_msg(0), params(3), None, None, None)
        .expect("1 件目が受理されない");
    accepted.push((0usize, rx0));
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "1 件目が pull されない (in_flight={})",
        sched.in_flight()
    );

    // 残り 31 件: キュー容量 8 に収まる 8 件だけが受理され、23 件は拒否される
    let mut rejected = 0usize;
    for i in 1..N {
        match sched.submit_chat(None, user_msg(i), params(3), None, None, None) {
            Ok(rx) => accepted.push((i, rx)),
            Err(_) => rejected += 1,
        }
    }
    assert_eq!(accepted.len(), QUEUE + 1, "受理数が容量と一致しない");
    assert_eq!(rejected, N - QUEUE - 1, "拒否数が想定と違う");
    assert_eq!(sched.pending(), QUEUE, "拒否が待ち行列を消費した (pending)");
    assert_eq!(sched.in_flight(), 1, "拒否が進行中を消費した (in_flight)");

    drop(guard);

    for (i, rx) in accepted {
        let out = tokio::time::timeout(Duration::from_secs(60), rx)
            .await
            .unwrap_or_else(|_| panic!("受理済み {i} 件目が 60s 以内に完了しない"))
            .unwrap_or_else(|_| panic!("受理済み {i} 件目の応答チャネルが落ちた"))
            .unwrap_or_else(|e| panic!("受理済み {i} 件目がエラー: {e:#}"));
        assert_eq!(out.output_tokens, 3, "受理済み {i} 件目の生成数が違う");
    }

    assert!(
        wait_idle(&sched, 10),
        "完了後に in_flight/pending が 0 に戻らない"
    );

    // 受理分は受付順に prefill された (FIFO)
    let order = prefill_markers(&prefills);
    assert_eq!(
        order,
        (0..=(QUEUE as u32)).collect::<Vec<_>>(),
        "受理済みジョブの prefill 順が受付順と違う: {order:?}"
    );

    // ゼロリーク
    let st = sched.stats();
    assert_eq!(
        st.completed,
        QUEUE + 1,
        "完了計数が受理数と一致しない: {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    {
        let g = engine.lock().unwrap();
        assert_eq!(
            g.slot_busy_count(),
            0,
            "完了後も KV スロットが busy のまま (リーク)"
        );
    }
}
