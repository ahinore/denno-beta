//! task 5104: denno-server の「同時キャンセル x graceful drain x `/metrics` 会計」
//! を横断する敵対的 CPU 監査 (決定論・GPU 無し)。
//!
//! 既存監査との分担 (重複を避け、境界の外側だけを固定する):
//! - `concurrency_abort_metrics_4574`: 実 TCP でのバースト / RST・FIN 切断 /
//!   `/metrics` の in-flight・queued・zero-token・completed 計数。
//! - `scheduler_reap_telemetry_4749` / `scheduler_stress_abort_audit_4874`:
//!   切断済み待ち行列の容量回収と Admit/Done の 1 対 1。
//! - `drain_inflight_audit_1821` / `shutdown_inflight_3599`: 受付済み要求の完走と
//!   停止順序。
//!
//! 本ファイルはそれらを繰り返さず、**キャンセルと drain を交差させたとき**の
//! 次の不変条件を固定する:
//!
//! 1. `/metrics` の `denno_server_ready` と `denno_server_draining` は 1 回の
//!    スクレイプ内で同時に 1 にならない (drain 遷移の最中でも矛盾しない)。
//!    旧実装は 2 つのフラグを別々に読んでいたため、遷移の窓で両方が 1 に
//!    なり得た (task 3709 の `/ready` と同じ種類のバグ)。
//! 2. drain 開始後も受付済み (in-flight) の生成は完走し、`drain_idle()` が
//!    期限内に真になる (ハングしない)。drain 中の新規生成は 503。
//! 3. 待ち行列中の切断と実行中のキャンセルを drain と交差させても、
//!    キュー容量 (`drain_pending`)・in-flight・KV スロットがすべて 0 に戻り、
//!    キュー許可が漏れない (`drain_pending() == 0` が「予約 0」を意味する)。
//!
//! 決定論性: 固定 sleep で状態を作らず、decode を Condvar ゲートで止めて
//! 「受付済みだが未完了」「待ち行列が残る」を確定させ、待ちは期限付きポーリング。
//! モデルは EOS を出さず `max_tokens` で停止するダミー。実モデル・GPU・外部
//! ネットワーク不要。プロセス共有の telemetry 計器は読まないので直列化不要。

#![allow(clippy::await_holding_lock)]

use std::convert::Infallible;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::time::sleep;
use tower::ServiceExt;

/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// 条件待ちのポーリング間隔。
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// ゲート付きモデル: prefill は通し、decode (2 回目以降の forward) を止める。
// worker がエンジン Mutex を握ったままゲートで待つので、4 スロットが埋まった
// 時点で worker は次のジョブを pull しない (待ち行列が決定的に残る)。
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
// app 構築 / 観測ヘルパ
// ---------------------------------------------------------------------------

fn gated_state(max_queue: usize) -> (Arc<AppState>, Arc<(Mutex<GateState>, Condvar)>) {
    let (model, gate) = GatedModel::new();
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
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
    (state, gate)
}

type Events = tokio::sync::mpsc::Receiver<Result<axum::response::sse::Event, Infallible>>;
type EventsTx = tokio::sync::mpsc::Sender<Result<axum::response::sse::Event, Infallible>>;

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

/// ストリームジョブを 1 本積む。戻り値は (受信側, 送信側)。受信側を drop すると
/// クライアント切断として worker が観測する。
fn stream_job(state: &AppState, max_tokens: usize) -> (Events, EventsTx) {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    state
        .scheduler
        .submit_stream(
            None,
            user_msg(),
            params(max_tokens),
            None,
            None,
            None,
            tx.clone(),
        )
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

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

async fn get(app: &Router, path: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("GET")
        .uri(path)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// Prometheus 本文から `name` または `name{...}` 完全一致の値を読む。
fn metric_value(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            if k.trim() == series {
                v.trim().parse::<f64>().ok()
            } else {
                None
            }
        })
        .next()
}

fn gauge(text: &str, name: &str) -> f64 {
    metric_value(text, name).unwrap_or_else(|| panic!("{name} が /metrics に無い:\n{text}"))
}

/// 4 スロットを stream で埋め、worker が decode ゲートで止まるまで待つ。
async fn fill_four(state: &AppState, gate: &Arc<(Mutex<GateState>, Condvar)>) -> Vec<Events> {
    let mut rxs = Vec::new();
    for _ in 0..Scheduler::max_active_sessions() {
        rxs.push(stream_job(state, 8).0);
    }
    wait_until("4 本が in_flight になる", || {
        state.scheduler.in_flight() == Scheduler::max_active_sessions()
    })
    .await;
    wait_until("worker が decode ゲートで待つ", || {
        decode_waiting(gate)
    })
    .await;
    rxs
}

// ---------------------------------------------------------------------------
// 1. drain 中の /metrics ゲージが矛盾しない + 受付済みは完走する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metrics_gauges_stay_consistent_and_inflight_completes_during_drain() {
    let (state, gate) = gated_state(8);
    let app = denno_server::router(state.clone());

    // 4 本を受付させ、decode で止める (drain 中も in-flight として残る)。
    let rxs = fill_four(&state, &gate).await;
    assert_eq!(
        state.scheduler.in_flight(),
        Scheduler::max_active_sessions()
    );

    // 停止要求。新規生成は 503、受付済みは完走させる。
    state.scheduler.lifecycle().begin_drain();
    assert!(state.scheduler.lifecycle().is_draining());

    // drain 中 (4 本がまだ in-flight) に /metrics を多数スクレイプする。
    // ready=1 と draining=1 が同時に出ないこと、draining=1 / ready=0 であること、
    // in-flight が上限内であることを固定する。
    for _ in 0..200 {
        let (status, body) = get(&app, "/metrics").await;
        assert_eq!(status, StatusCode::OK, "/metrics が 200 でない");
        let ready = gauge(&body, "denno_server_ready");
        let draining = gauge(&body, "denno_server_draining");
        assert!(
            !(ready == 1.0 && draining == 1.0),
            "ready=1 と draining=1 が同時 (矛盾したスクレイプ):\n{body}"
        );
        assert_eq!(draining, 1.0, "drain 中に draining が 1 でない:\n{body}");
        assert_eq!(ready, 0.0, "drain 中に ready が 1:\n{body}");
        let in_flight = gauge(&body, "denno_requests_in_flight");
        assert!(
            in_flight >= 1.0 && in_flight <= Scheduler::max_active_sessions() as f64,
            "drain 中の in_flight が上限外: {in_flight}\n{body}"
        );
    }

    // /ready も同じ状態 (503 draining) を返す。
    let (status, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "/ready = {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "draining", "/ready = {v}");

    // drain 中の新規生成は 503 (受けない)。Anthropic 経路で確認する。
    // `/metrics` の HTTP カウンタがその 503 を error status code として数えることも
    // 差分で固定する (このテストは /v1/messages を 1 回しか送らない)。
    let (_, before_metrics) = get(&app, "/metrics").await;
    let before_503 = metric_value(
        &before_metrics,
        "denno_http_requests_total{endpoint=\"/v1/messages\",status=\"503\"}",
    )
    .unwrap_or(0.0);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "denno-test",
                "max_tokens": 4,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "t0"}]
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "drain 中の新規生成が 503 でない"
    );
    let (_, after_metrics) = get(&app, "/metrics").await;
    let after_503 = metric_value(
        &after_metrics,
        "denno_http_requests_total{endpoint=\"/v1/messages\",status=\"503\"}",
    )
    .unwrap_or(0.0);
    assert_eq!(
        after_503 - before_503,
        1.0,
        "drain 拒否の 503 が /metrics の HTTP カウンタに計上されていない:\n{after_metrics}"
    );

    // ゲートを開いて受付済み 4 本を完走させる。drain_idle が期限内に真になる。
    release(&gate);
    wait_until("drain_idle が真になる", || {
        state.scheduler.drain_idle()
    })
    .await;
    wait_until("会計が 0 に戻る", || {
        state.scheduler.in_flight() == 0
            && state.scheduler.pending() == 0
            && state.scheduler.drain_pending() == 0
    })
    .await;

    // 会計・スロット・ゲージがすべて 0。drain は一方向なので draining は 1 のまま。
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "pending が残る");
    assert_eq!(
        state.scheduler.drain_pending(),
        0,
        "キュー容量 (予約) が残る"
    );
    assert_eq!(slot_busy(&state), 0, "KV スロットが busy のまま");
    assert_eq!(slot_reserved(&state), 0, "KV 予約トークンが残る");
    let st = state.scheduler.stats();
    assert_eq!(
        st.completed,
        Scheduler::max_active_sessions(),
        "受付済み 4 本が完走していない: {st:?}"
    );
    assert_eq!(st.aborted_disconnected, 0, "完走が切断に化けた: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "期限超過に化けた: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラーに化けた: {st:?}");

    let (_, body) = get(&app, "/metrics").await;
    assert_eq!(gauge(&body, "denno_server_ready"), 0.0, "{body}");
    assert_eq!(gauge(&body, "denno_server_draining"), 1.0, "{body}");
    assert_eq!(gauge(&body, "denno_requests_in_flight"), 0.0, "{body}");
    assert_eq!(gauge(&body, "denno_requests_queued"), 0.0, "{body}");

    drop(rxs);
}

// ---------------------------------------------------------------------------
// 2. 待ち行列切断 + 実行中キャンセルを drain と交差させても許可・スロットが漏れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn interleaved_cancel_and_drain_releases_capacity_and_slots() {
    let (state, gate) = gated_state(4);

    // 4 スロットを stream で埋め、decode で止める (worker は次を pull しない)。
    let active = fill_four(&state, &gate).await;
    assert_eq!(
        state.scheduler.in_flight(),
        Scheduler::max_active_sessions()
    );

    // 待ち行列に 4 本積む。うち 2 本は積んだ直後に受信側を drop して切断させる。
    let mut queued: Vec<Option<Events>> = Vec::new();
    for i in 0..4 {
        let (rx, _tx) = stream_job(&state, 8);
        if i < 2 {
            drop(rx); // 待ち行列中の切断
            queued.push(None);
        } else {
            queued.push(Some(rx));
        }
    }
    wait_until("4 本が待ち行列に載る", || {
        state.scheduler.pending() == 4
    })
    .await;
    assert_eq!(
        state.scheduler.in_flight(),
        Scheduler::max_active_sessions(),
        "待ち行列中に pull された"
    );

    // 切断済み待ちの容量は即座に回収される (worker の pull を待たない)。
    // 残る生きた容量は 2。`pending()` は未 pull 本数なので 4 のまま (契約)。
    assert_eq!(
        state.scheduler.drain_pending(),
        2,
        "切断済み待ちの容量が回収されていない"
    );
    assert_eq!(
        state.scheduler.pending(),
        4,
        "pending は未 pull 本数 (切断済みも pull まで含む) であるべき"
    );

    // 停止要求。残りの待ちも切断し、実行中もキャンセルする。
    state.scheduler.lifecycle().begin_drain();
    for rx in queued.drain(..).flatten() {
        drop(rx);
    }
    for rx in active {
        drop(rx);
    }
    assert_eq!(
        state.scheduler.drain_pending(),
        0,
        "全切断後もキュー容量 (予約) が残る"
    );

    // ゲートを開くと worker がキャンセルを観測して打ち切る。
    release(&gate);
    wait_until("drain_idle が真になる", || {
        state.scheduler.drain_idle()
    })
    .await;
    wait_until("会計が 0 に戻る", || {
        state.scheduler.in_flight() == 0
            && state.scheduler.pending() == 0
            && state.scheduler.drain_pending() == 0
    })
    .await;

    // 許可・スロットの漏れが無い。全 8 本 (実行 4 + 待ち 4) が切断で打ち切られる。
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "pending が残る");
    assert_eq!(state.scheduler.drain_pending(), 0, "キュー容量が残る");
    assert_eq!(slot_busy(&state), 0, "KV スロットが busy のまま");
    assert_eq!(slot_reserved(&state), 0, "KV 予約が残る");
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 0, "切断が完了に化けた: {st:?}");
    assert_eq!(
        st.aborted_disconnected, 8,
        "切断打ち切り数が合わない (実行 4 + 待ち 4): {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "期限超過に化けた: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラーに化けた: {st:?}");

    // drain 後も /metrics のゲージは 0 (in-flight / queued)、ready=0 / draining=1。
    let app = denno_server::router(state.clone());
    let (_, body) = get(&app, "/metrics").await;
    assert_eq!(gauge(&body, "denno_server_ready"), 0.0, "{body}");
    assert_eq!(gauge(&body, "denno_server_draining"), 1.0, "{body}");
    assert_eq!(gauge(&body, "denno_requests_in_flight"), 0.0, "{body}");
    assert_eq!(gauge(&body, "denno_requests_queued"), 0.0, "{body}");
}
