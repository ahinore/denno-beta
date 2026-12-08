//! task 4749: 待ち行列中のクライアント切断の即時容量回収と Admit/Done 会計の監査。
//!
//! 背景 (br4709 の失敗): 切断済みの待ち行列エントリを reaper が `Job` ごと
//! 取り出して容量を返す実装は、そのジョブを一度も admit しないため
//! `SessionAdmit`/`SessionDone` の対 (task 1761) を落としていた。
//!
//! 本ファイルは「容量は pull を待たずに返す」ことと「切断・キャンセル・拒否・
//! 完了のどの終了経路でも Admit/Done が厳密に釣り合う」ことを同時に固定する。
//! 決定論のため、decode を Condvar ゲートで止めて「4 スロットが埋まり worker が
//! 次のジョブを pull しない」状態を作る (固定 sleep で状態を作らない)。
//!
//! すべて CPU のみ (ダミーモデル + ダミートークナイザ)。
//!
//! task 4934: telemetry の受信キューはプロセス共有なので、このファイル内の
//! テストを並列実行すると `admit_done_balanced_across_all_exits` が他テストの
//! Admit/Done まで拾って落ちる。3 本を `TEST_LOCK` で直列化する。
#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{wait_for_idle, AppState, EngineInfo, Scheduler};
use denno_telemetry::Frame;
use tokio::time::sleep;
use tower::ServiceExt;

const WAIT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(5);

/// ゲート付きテストで使う待ち行列容量。4 本の active を一括で積めるよう
/// `MAX_ACTIVE_SESSIONS` 以上にする。
const QUEUE_CAP: usize = 4;

/// telemetry の受信キュー (プロセス共有) を触るテストの直列化ゲート。
static TEST_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// ゲート付きモデル: prefill は通し、decode (2 回目以降の forward) を止める。
// worker がエンジン Mutex を握ったままゲートで待つので、4 スロットが埋まった
// 時点で worker は新しいジョブを pull しない (待ち行列が決定的に残る)。
// ---------------------------------------------------------------------------

struct GateState {
    open: bool,
    decode_waiting: bool,
}

struct GatedModel {
    gate: Arc<(Mutex<GateState>, Condvar)>,
}

impl GatedModel {
    fn new() -> (Self, Arc<(Mutex<GateState>, Condvar)>) {
        let gate = Arc::new((
            Mutex::new(GateState {
                open: false,
                decode_waiting: false,
            }),
            Condvar::new(),
        ));
        (Self { gate: gate.clone() }, gate)
    }
}

fn release(gate: &Arc<(Mutex<GateState>, Condvar)>) {
    let (lock, cv) = &**gate;
    lock.lock().unwrap().open = true;
    cv.notify_all();
}

fn decode_waiting(gate: &Arc<(Mutex<GateState>, Condvar)>) -> bool {
    gate.0.lock().unwrap().decode_waiting
}

impl Model for GatedModel {
    fn context(&self) -> usize {
        256
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        // 最初の forward (prefill) は通し、decode だけゲートで止める。
        if !cache.is_empty() {
            let (lock, cv) = &*self.gate;
            let mut st = lock.lock().unwrap();
            st.decode_waiting = true;
            cv.notify_all();
            while !st.open {
                st = cv.wait(st).unwrap();
            }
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
        KvCache::new(1, 4, self.context())
    }
}

// ---------------------------------------------------------------------------
// ゲート無しの単純モデル (通常完了 / drain 拒否のシナリオ用)
// ---------------------------------------------------------------------------

struct TinyModel;

impl Model for TinyModel {
    fn context(&self) -> usize {
        256
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.context())
    }
}

// ---------------------------------------------------------------------------
// app 構築
// ---------------------------------------------------------------------------

fn make_state(model: Box<dyn Model>, max_queue: usize) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn gated_state(max_queue: usize) -> (Arc<AppState>, Arc<(Mutex<GateState>, Condvar)>) {
    let (model, gate) = GatedModel::new();
    (make_state(Box::new(model), max_queue), gate)
}

fn plain_state(max_queue: usize) -> Arc<AppState> {
    make_state(Box::new(TinyModel), max_queue)
}

fn user_msg() -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: "t0".into(),
    }]
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

type Events = tokio::sync::mpsc::Receiver<
    Result<axum::response::sse::Event, std::convert::Infallible>,
>;
type EventsTx =
    tokio::sync::mpsc::Sender<Result<axum::response::sse::Event, std::convert::Infallible>>;

/// ストリームジョブを 1 本積む。戻り値は (受信側, 送信側)。
fn stream_job(state: &AppState, max_tokens: usize) -> (Events, EventsTx) {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    state
        .scheduler
        .submit_stream(None, user_msg(), params(max_tokens), None, None, None, tx.clone())
        .expect("submit_stream が QueueFull");
    (rx, tx)
}

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + WAIT;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(POLL).await;
    }
    panic!("{what}: {} 秒以内に条件が満たされない", WAIT.as_secs());
}

fn stats_total(state: &AppState) -> usize {
    let s = state.scheduler.stats();
    s.completed + s.aborted_timeout + s.aborted_disconnected + s.aborted_error
}

/// 4 本の stream を一括で積み、worker が 4 本を admit して decode で止まるまで
/// 待つ。一括で積むのは、worker が prefill の前に空きスロット分をまとめて
/// pull するため (1 本ずつ待つと decode で止まって次を pull しない)。
/// 戻り値は 4 本の受信側 (drop すると切断扱い)。
async fn fill_four(state: &AppState, gate: &Arc<(Mutex<GateState>, Condvar)>) -> Vec<Events> {
    let mut rxs = Vec::new();
    for _ in 0..Scheduler::max_active_sessions() {
        rxs.push(stream_job(state, 8).0);
    }
    wait_until("4 本が in_flight になる", || {
        state.scheduler.in_flight() == Scheduler::max_active_sessions()
    })
    .await;
    wait_until("worker が decode ゲートで待つ", || decode_waiting(gate)).await;
    rxs
}

// ---------------------------------------------------------------------------
// 1. 切断済みの待ち行列エントリは worker の pull を待たずに容量を返す
// ---------------------------------------------------------------------------

#[tokio::test]
async fn queued_disconnect_frees_capacity_without_worker_pull() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (state, gate) = gated_state(QUEUE_CAP);
    let actives = fill_four(&state, &gate).await;

    // キュー容量を生きた要求で埋める。
    let mut queued = Vec::new();
    for _ in 0..QUEUE_CAP {
        queued.push(stream_job(&state, 8).0);
    }
    assert_eq!(state.scheduler.pending(), QUEUE_CAP, "キューが満杯でない");

    // 追加は容量超過で拒否される (worker は decode で止まっている)。
    let (tx_extra, _rx_extra) = tokio::sync::mpsc::channel(64);
    assert!(
        state
            .scheduler
            .submit_stream(None, user_msg(), params(8), None, None, None, tx_extra)
            .is_err(),
        "満杯のキューへの追加が QueueFull にならない"
    );
    assert_eq!(state.scheduler.pending(), QUEUE_CAP, "拒否がキュー容量を動かした");

    // 先頭のクライアントが切断。worker は pull しないが容量は即座に返る。
    let dead = queued.remove(0);
    drop(dead);
    assert_eq!(
        state.scheduler.drain_pending(),
        QUEUE_CAP - 1,
        "切断済みエントリの容量が worker の pull を待たずに返らない"
    );
    // 未 pull 数 (pending) は worker が後始末するまで残る。
    assert_eq!(
        state.scheduler.pending(),
        QUEUE_CAP,
        "未 pull の会計が worker の処理を待てない"
    );
    // worker はまだ 4 本を抱えたまま (pull していない) ことを確認する。
    assert_eq!(
        state.scheduler.in_flight(),
        Scheduler::max_active_sessions(),
        "前提が崩れた: worker が待ち行列を pull してしまった"
    );

    // 返った容量で新しい要求が通る。
    let (q_extra, _q_extra_tx) = stream_job(&state, 8);
    assert_eq!(
        state.scheduler.drain_pending(),
        QUEUE_CAP,
        "回収後の再受付ができない"
    );

    // 後始末: 4 本は正常完了させ、待ち行列の切断済み 5 本は worker が
    // admit → ステップ境界 abort する。
    drop(q_extra);
    drop(queued);
    release(&gate);
    wait_until("全ジョブが処理される", || {
        state.scheduler.in_flight() == 0 && stats_total(&state) >= 9
    })
    .await;
    drop(actives);
    assert_eq!(state.scheduler.pending(), 0, "pending が 0 に戻らない");
    let s = state.scheduler.stats();
    assert_eq!(s.completed, 4, "正常完了が 4 でない: {s:?}");
    assert_eq!(s.aborted_disconnected, 5, "切断が 5 でない: {s:?}");
}

// ---------------------------------------------------------------------------
// 2. graceful drain は切断済みの待ち行列エントリで止まらない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn drain_ignores_disconnected_queued_entries() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (state, gate) = gated_state(QUEUE_CAP);
    let actives = fill_four(&state, &gate).await;

    let (q1, _q1tx) = stream_job(&state, 8);
    assert_eq!(state.scheduler.pending(), 1, "キューが 1 でない");

    drop(q1);
    // drain の idle 判定は容量 (drain_pending) を見る。切断済みの待ちは即座に
    // 除外され、worker の pull を待たない。in_flight は実処理中の 4 本だけ。
    assert_eq!(
        state.scheduler.drain_pending(),
        0,
        "drain の idle 判定が切断済みの待ち行列エントリで止まる"
    );
    assert_eq!(state.scheduler.in_flight(), Scheduler::max_active_sessions());

    // 進行中の 4 本を手放せば drain は完了する。
    drop(actives);
    release(&gate);
    let idle = wait_for_idle(
        || state.scheduler.drain_idle(),
        Duration::from_secs(10),
        Duration::from_millis(10),
    )
    .await;
    assert!(idle, "切断済み待ちを抱えたまま drain が完了しない");
}

// ---------------------------------------------------------------------------
// 3. 全終了経路で Admit/Done が厳密に釣り合う
// ---------------------------------------------------------------------------

struct TelemetryOn;

impl TelemetryOn {
    fn enable() -> Self {
        denno_telemetry::set_enabled_for_tests(true);
        Self
    }
}

impl Drop for TelemetryOn {
    fn drop(&mut self) {
        denno_telemetry::set_enabled_for_tests(false);
    }
}

fn pair_event(f: &Frame) -> Option<(u32, char)> {
    match f {
        Frame::SessionAdmit { session, .. } => Some((*session, 'A')),
        Frame::SessionDone { session, .. } => Some((*session, 'D')),
        _ => None,
    }
}

fn drain_now(ev: &mut Vec<(u32, char)>) {
    while let Some(f) = denno_telemetry::try_recv_nowait() {
        if let Some(e) = pair_event(&f) {
            ev.push(e);
        }
    }
}

/// worker が空になり、フレームが `quiet` 回連続で途切れるまで拾う。
async fn settle(state: &AppState, ev: &mut Vec<(u32, char)>) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            break;
        }
        sleep(POLL).await;
    }
    let mut quiet = 0;
    while quiet < 10 {
        let before = ev.len();
        drain_now(ev);
        if ev.len() == before {
            quiet += 1;
        } else {
            quiet = 0;
        }
        sleep(Duration::from_millis(10)).await;
    }
}

async fn post(app: &Router, uri: &str, body: &serde_json::Value) -> StatusCode {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    app.clone().oneshot(req).await.unwrap().status()
}

#[tokio::test]
async fn admit_done_balanced_across_all_exits() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = TelemetryOn::enable();
    let mut all: Vec<(u32, char)> = Vec::new();

    // --- A. 切断済み待ち + queue-full 拒否 + 正常完了 (gated, 4 スロット) ---
    {
        let (state, gate) = gated_state(QUEUE_CAP);
        let actives = fill_four(&state, &gate).await;

        // キューを 4 本の生きた要求で埋め、追加を queue-full で拒否。
        let mut queued = Vec::new();
        for _ in 0..QUEUE_CAP {
            queued.push(stream_job(&state, 8).0);
        }
        let (tx3, _rx3) = tokio::sync::mpsc::channel(64);
        assert!(
            state
                .scheduler
                .submit_stream(None, user_msg(), params(8), None, None, None, tx3)
                .is_err(),
            "queue-full が QueueFull にならない"
        );

        // 待ち行列のクライアントが全員切断。容量は即座に返る。
        for q in queued.drain(..) {
            drop(q);
        }
        assert_eq!(
            state.scheduler.drain_pending(),
            0,
            "切断済み待ちの容量が返らない"
        );

        // 4 本は正常完了させ、待ち行列の 4 本 (切断済み) は worker が
        // admit → ステップ境界 abort する。全 8 本が 1 対 1 の対になる。
        release(&gate);
        wait_until("8 本すべてが処理される", || {
            state.scheduler.in_flight() == 0 && stats_total(&state) >= 8
        })
        .await;
        drop(actives);
        settle(&state, &mut all).await;
        let s = state.scheduler.stats();
        assert_eq!(s.completed, 4, "正常完了が 4 でない: {s:?}");
        assert_eq!(s.aborted_disconnected, 4, "切断が 4 でない: {s:?}");
    }

    // --- B. 通常完了 (ゲート無し, 単独) ---
    {
        let state = plain_state(8);
        let rx = state
            .scheduler
            .submit_chat(None, user_msg(), params(4), None, None, None)
            .expect("submit_chat が QueueFull");
        let out = tokio::time::timeout(WAIT, rx)
            .await
            .expect("通常ジョブが完了しない")
            .expect("応答チャネルが落ちた")
            .expect("通常ジョブがエラー");
        assert_eq!(out.output_tokens, 4);
        settle(&state, &mut all).await;
        assert_eq!(state.scheduler.stats().completed, 1);
    }

    // --- C. 生成中のキャンセル (gated, 単独) ---
    {
        let (state, gate) = gated_state(QUEUE_CAP);
        let (rx, _tx) = stream_job(&state, 400);
        wait_until("1 本が decode で待つ", || {
            state.scheduler.in_flight() == 1 && decode_waiting(&gate)
        })
        .await;
        drop(rx);
        release(&gate);
        wait_until("キャンセルが回収される", || {
            state.scheduler.in_flight() == 0 && stats_total(&state) >= 1
        })
        .await;
        settle(&state, &mut all).await;
        assert_eq!(state.scheduler.stats().aborted_disconnected, 1);
    }

    // --- D. drain 拒否 (HTTP 503, フレームを出さない) ---
    {
        let state = plain_state(8);
        let app: Router = denno_server::router(state.clone());
        state.scheduler.lifecycle().begin_drain();
        let status = post(
            &app,
            "/v1/messages",
            &serde_json::json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": false,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "drain 中が 503 でない");
        // 拒否はエンジンに届かないので Admit/Done を出さない。
        drain_now(&mut all);
    }

    // --- 全体の不変条件 ---
    let admits: Vec<u32> = all.iter().filter(|e| e.1 == 'A').map(|e| e.0).collect();
    let dones: Vec<u32> = all.iter().filter(|e| e.1 == 'D').map(|e| e.0).collect();
    // A: 4 完了 + 4 切断 = 8, B: 1 完了, C: 1 キャンセル = 10 対。
    assert_eq!(admits.len(), 10, "Admit の枚数が想定と違う: {all:?}");
    assert_eq!(dones.len(), admits.len(), "Admit と Done の枚数が違う: {all:?}");
    let mut a_sorted = admits.clone();
    let mut d_sorted = dones.clone();
    a_sorted.sort_unstable();
    d_sorted.sort_unstable();
    assert_eq!(
        a_sorted, d_sorted,
        "Admit と Done の session id が対応していない: {all:?}"
    );
    // 各セッションはちょうど 1 回 Admit され 1 回 Done される。
    for id in &a_sorted {
        assert_eq!(
            admits.iter().filter(|x| *x == id).count(),
            1,
            "session {id} の Admit が重複: {all:?}"
        );
        assert_eq!(
            dones.iter().filter(|x| *x == id).count(),
            1,
            "session {id} の Done が重複: {all:?}"
        );
    }
}
