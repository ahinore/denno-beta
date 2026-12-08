//! task 4874: 同時多セッションのバースト・prefill/decode 途中の中断・
//! graceful drain を in-process + ephemeral TCP (`127.0.0.1:0`) で監査する。
//!
//! 対象の不変条件:
//!
//! 1. バースト: 実行中スロット ([`Scheduler::max_active_sessions`]) と待ち行列
//!    (`max_queue`) を同時に超える 32+ 本の要求を、Anthropic / OpenAI / Ollama
//!    の各経路へストリーミング / 非ストリーミング混在で投げても、
//!    あふれた分は native な封筒 (503 / 429) で即座に返り、受理分は 200 で完走する。
//!    収束後は `in_flight == 0 && pending == 0`、busy スロット 0。
//!
//! 2. 中断: prefill 途中 / decode 途中のクライアント切断 (SSE 応答ボディの drop
//!    と TCP ソケットの RST) を正常完了と混在させても、KV スロットの漏れ・
//!    テレメトリの `SessionAdmit`/`SessionDone` の不均衡・デッドロック・panic が
//!    無い。task 1761 の会計 (Admit と Done が session id 単位で厳密に 1 対 1) を
//!    全終了経路で固定する。
//!
//! 3. drain: 実行中と切断済みの待ち行列が同居する状態で `begin_drain` すると、
//!    新規推論要求は即座に 503 になり、進行中を手放すと drain は速やかに完了する
//!    (ハングしない)。
//!
//! 注: 本クレート (`denno-server`) には `POST /v1/abort` エンドポイントは無い。
//! 中断はクライアント切断 (SSE 応答ボディの drop / 非ストリームの respond
//! レシーバ drop / TCP の RST) として scheduler に観測される。`/v1/abort` は
//! `denno-cli` の `serve_flash.rs` 側の管理経路で、本クレートのスコープ外
//! (dev5 のガードレールで `serve_flash.rs` は編集禁止)。したがって本監査は
//! scheduler が実際に扱う切断経路を対象にする。
//!
//! 決定論のため固定 sleep で状態を作らず、Condvar ゲートと条件待ちだけを使う。
//! すべて CPU のみ (ダミーモデル + ダミートークナイザ)。
//!
//! task 4934: telemetry の受信キューはプロセス共有なので、このファイル内の
//! テストを並列実行すると Admit/Done の突き合わせが他テストの分まで拾って
//! 落ちる。3 本を `TEST_LOCK` で直列化する。
#![allow(clippy::await_holding_lock)]

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// telemetry の受信キュー (プロセス共有) を触るテストの直列化ゲート。
static TEST_LOCK: Mutex<()> = Mutex::new(());

use axum::response::sse::Event;
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::ratelimit::RateLimiter;
use denno_server::{
    wait_for_idle, AppState, CorsConfig, EngineInfo, Scheduler, QUEUE_RETRY_AFTER_SECS,
};
use denno_telemetry::Frame;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

const CANONICAL: &str = "denno-test";
const CTX: usize = 4096;
/// 実行中スロット数 (コンパイル時定数)。
const ACTIVE: usize = 4;
/// 生成長。ゲートを arm する前に完走しない程度に大きくとる。
const HOLD_TOKENS: usize = 2000;
/// 1 forward あたりの sleep。ゲート解放後の drain を短く保つ。
const FORWARD_DELAY: Duration = Duration::from_micros(100);
const IO_TIMEOUT: Duration = Duration::from_secs(60);
const COND_TIMEOUT: Duration = Duration::from_secs(30);

// ---------------------------------------------------------------------------
// prefill / decode を別々に止められる Condvar ゲート
// ---------------------------------------------------------------------------

#[derive(Default)]
struct GateState {
    open: bool,
    block_prefill: bool,
    block_decode: bool,
    prefill_entered: usize,
    decode_entered: usize,
}

struct Gate {
    st: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            st: Mutex::new(GateState::default()),
            cv: Condvar::new(),
        })
    }

    /// 以後の prefill (cache が空の forward) を release まで止める。
    fn arm_prefill(&self) {
        self.st.lock().unwrap().block_prefill = true;
    }

    /// 以後の decode (cache が非空の forward) を release まで止める。
    fn arm_decode(&self) {
        self.st.lock().unwrap().block_decode = true;
    }

    fn release(&self) {
        let mut st = self.st.lock().unwrap();
        st.open = true;
        self.cv.notify_all();
    }

    fn prefill_entered(&self) -> usize {
        self.st.lock().unwrap().prefill_entered
    }

    fn decode_entered(&self) -> usize {
        self.st.lock().unwrap().decode_entered
    }

    fn wait(&self, prefill: bool) {
        let mut st = self.st.lock().unwrap();
        if prefill {
            if !st.block_prefill {
                return;
            }
            st.prefill_entered += 1;
        } else {
            if !st.block_decode {
                return;
            }
            st.decode_entered += 1;
        }
        self.cv.notify_all();
        while !st.open {
            st = self.cv.wait(st).unwrap();
        }
    }
}

struct GatedModel {
    gate: Arc<Gate>,
}

impl Model for GatedModel {
    fn context(&self) -> usize {
        CTX
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        // 最初の forward (cache 空) = prefill、それ以降 = decode。
        self.gate.wait(cache.is_empty());
        if !FORWARD_DELAY.is_zero() {
            std::thread::sleep(FORWARD_DELAY);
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
        KvCache::new(1, Scheduler::max_active_sessions(), CTX)
    }
}

// ---------------------------------------------------------------------------
// app / ルータ / TCP
// ---------------------------------------------------------------------------

fn make_state(gate: Arc<Gate>, max_queue: usize) -> Arc<AppState> {
    let model = Box::new(GatedModel { gate });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn make_router(state: Arc<AppState>) -> Router {
    // レート制限はテストの外乱なので明示的に無効化する。
    denno_server::router_with_rate_limit(state, CorsConfig::default(), RateLimiter::disabled())
}

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app = make_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

#[derive(Clone, Copy, Debug)]
enum Route {
    AnthropicMessages,
    OpenAiChat,
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

impl Route {
    fn path(self) -> &'static str {
        match self {
            Route::AnthropicMessages => "/v1/messages",
            Route::OpenAiChat => "/v1/chat/completions",
            Route::OpenAiCompletions => "/v1/completions",
            Route::OllamaChat => "/api/chat",
            Route::OllamaGenerate => "/api/generate",
        }
    }

    fn body(self, stream: bool, max_tokens: usize) -> String {
        let prompt = "t0 t1 t2 t3 t4 t5 t6 t7";
        let v = match self {
            Route::AnthropicMessages | Route::OpenAiChat => json!({
                "model": CANONICAL,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
            }),
            Route::OpenAiCompletions => json!({
                "model": CANONICAL,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
            }),
            Route::OllamaChat => json!({
                "model": CANONICAL,
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
            Route::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": prompt,
                "stream": stream,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
        };
        v.to_string()
    }
}

fn status_of(resp: &[u8]) -> u16 {
    let head = std::str::from_utf8(&resp[..resp.len().min(64)]).unwrap_or("");
    let line = head.lines().next().unwrap_or("");
    line.split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("HTTP ステータス行が読めない: {line:?}"))
}

/// 1 本の HTTP 要求を送り、`Connection: close` で応答を読み切って status を返す。
async fn tcp_post(addr: std::net::SocketAddr, path: &str, body: &str) -> u16 {
    let mut s = TcpStream::connect(addr).await.expect("TCP 接続に失敗");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = Vec::new();
    timeout(IO_TIMEOUT, s.read_to_end(&mut buf))
        .await
        .expect("応答が IO_TIMEOUT 以内に読み切れない")
        .expect("応答読み取りが失敗");
    status_of(&buf)
}

/// 要求を送って応答を読まずにソケットを返す (中断シナリオ用)。
async fn tcp_open(addr: std::net::SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.expect("TCP 接続に失敗");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

/// ソケットを RST で切る (SO_LINGER = 0)。突然の TCP 切断を模す。
#[allow(deprecated)] // SO_LINGER による即時 RST を意図的に使う (テスト専用)
fn abrupt_close(s: TcpStream) {
    let _ = s.set_linger(Some(Duration::ZERO));
    drop(s);
}

// ---------------------------------------------------------------------------
// 観測ヘルパ
// ---------------------------------------------------------------------------

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + COND_TIMEOUT;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: {COND_TIMEOUT:?} 以内に条件が満たされない");
}

async fn wait_idle(state: &AppState) {
    wait_until("in_flight / pending が 0 に戻らない", || {
        state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0
    })
    .await;
}

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn assert_quiescent(state: &AppState, what: &str) {
    assert_eq!(
        state.scheduler.in_flight(),
        0,
        "{what}: in_flight が残っている"
    );
    assert_eq!(state.scheduler.pending(), 0, "{what}: pending が残っている");
    assert_eq!(slot_busy(state), 0, "{what}: busy スロットが残っている");
    assert_eq!(
        state.engine.lock().unwrap().slot_reserved_total(),
        0,
        "{what}: KV 予約が残っている"
    );
}

fn user_msg(tag: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: format!("{tag} t1 t2 t3 t4"),
    }]
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

type Events = tokio::sync::mpsc::Receiver<Result<Event, Infallible>>;

fn stream_job(state: &AppState, tag: &str, max_tokens: usize) -> Events {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    state
        .scheduler
        .submit_stream(
            None,
            user_msg(tag),
            params(max_tokens),
            None,
            None,
            None,
            tx,
        )
        .expect("submit_stream が QueueFull");
    rx
}

/// 受信側を最後まで消費する drainer (正常完了する Run の送信バッファ詰まり防止)。
fn spawn_drainer(rx: Events) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut rx = rx;
        while rx.recv().await.is_some() {}
    })
}

fn stats_total(state: &AppState) -> usize {
    let s = state.scheduler.stats();
    s.completed + s.aborted_timeout + s.aborted_disconnected + s.aborted_error
}

// ---------------------------------------------------------------------------
// テレメトリ収集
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

/// テレメトリのハブを常時ドレインする収集スレッド。
///
/// 生成中の Token / KvUsage フレームは 1 秒あたり数万枚に達し、4096 本の
/// 有界ハブを溢れさせ得る (溢れると Admit/Done の対が欠けて会計が読めない)。
/// 位相の合間にまとめて読むのではなく、テスト中ずっと 1ms 間隔で吸い出す。
fn start_collector() -> (Arc<AtomicBool>, std::thread::JoinHandle<Vec<(u32, char)>>) {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    let handle = std::thread::spawn(move || {
        let mut buf: Vec<(u32, char)> = Vec::new();
        while !s.load(Ordering::Relaxed) {
            drain_now(&mut buf);
            std::thread::sleep(Duration::from_millis(1));
        }
        drain_now(&mut buf);
        buf
    });
    (stop, handle)
}

// ---------------------------------------------------------------------------
// 1. 32+ バースト: 5 経路 × stream/非 stream 混在、飽和は native 封筒で即返る
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_of_36_mixed_endpoints_exceeding_capacity_leaks_nothing() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const BURST: usize = 36;
    const QUEUE_CAP: usize = 4;

    assert_eq!(
        Scheduler::max_active_sessions(),
        ACTIVE,
        "同時実行上限の契約が変わっている"
    );

    let gate = Gate::new();
    let state = make_state(gate.clone(), QUEUE_CAP);
    let addr = serve(state.clone()).await;

    // 実行中スロットを 4 本埋める。ゲートはまだ arm しない (各要求が prefill まで進む)。
    // 1 本ずつ積み、in_flight の増加を待つことで「4 本が同時に実行中」を決定的にする。
    let active_mix = [
        (Route::AnthropicMessages, true),
        (Route::OpenAiChat, false),
        (Route::OllamaChat, true),
        (Route::OpenAiCompletions, false),
    ];
    let mut accepted = Vec::new();
    for (i, (route, stream)) in active_mix.iter().enumerate() {
        let path = route.path().to_string();
        let body = route.body(*stream, HOLD_TOKENS);
        let a = addr;
        accepted.push(tokio::spawn(async move { tcp_post(a, &path, &body).await }));
        wait_until("in_flight が増えない", || {
            state.scheduler.in_flight() == i + 1
        })
        .await;
    }
    // 4 本が実行中になったら decode を止める (以降 worker は新しいジョブを pull しない)。
    gate.arm_decode();
    wait_until("decode ゲートで forward が止まらない", || {
        gate.decode_entered() >= 1
    })
    .await;

    // 待ち行列 (max_queue = 4) を 4 本で埋める。
    let queued_mix = [
        (Route::AnthropicMessages, false),
        (Route::OllamaGenerate, true),
        (Route::OpenAiChat, true),
        (Route::OllamaChat, false),
    ];
    for (route, stream) in queued_mix.iter() {
        let path = route.path().to_string();
        let body = route.body(*stream, HOLD_TOKENS);
        let a = addr;
        accepted.push(tokio::spawn(async move { tcp_post(a, &path, &body).await }));
    }
    wait_until("待ち行列が満杯にならない", || {
        state.scheduler.pending() == QUEUE_CAP
    })
    .await;

    // 飽和点: 残り 28 本を同時に投げる — すべて 429/503 で即座に返る。
    let overflow_n = BURST - ACTIVE - QUEUE_CAP;
    let mut overflow = Vec::new();
    let all_routes = [
        Route::AnthropicMessages,
        Route::OpenAiChat,
        Route::OpenAiCompletions,
        Route::OllamaChat,
        Route::OllamaGenerate,
    ];
    for i in 0..overflow_n {
        let route = all_routes[i % all_routes.len()];
        let stream = i % 2 == 0;
        let path = route.path().to_string();
        let body = route.body(stream, 8);
        let a = addr;
        overflow.push(tokio::spawn(async move { tcp_post(a, &path, &body).await }));
    }
    for (i, h) in overflow.into_iter().enumerate() {
        let status = timeout(IO_TIMEOUT, h)
            .await
            .expect("飽和応答が返らない (ハング)")
            .unwrap();
        assert!(
            status == 429 || status == 503,
            "飽和 ({i}) の応答が native 封筒でない: {status}"
        );
    }
    // 飽和応答はキューもスロットも消費しない。
    assert_eq!(
        state.scheduler.in_flight(),
        ACTIVE,
        "飽和応答が進行中を動かした"
    );
    assert_eq!(
        state.scheduler.pending(),
        QUEUE_CAP,
        "飽和応答がキューを動かした"
    );
    assert_eq!(QUEUE_RETRY_AFTER_SECS, 1, "Retry-After は 1 秒の契約");

    // 解放して受理済み 8 本を完走させる。
    gate.release();
    for (i, h) in accepted.into_iter().enumerate() {
        let status = timeout(IO_TIMEOUT, h)
            .await
            .unwrap_or_else(|_| panic!("受理済み ({i}) が完了しない"))
            .unwrap();
        assert_eq!(status, 200, "受理済み ({i}) が 200 でない: {status}");
    }
    wait_idle(&state).await;
    assert_quiescent(&state, "バースト収束後");

    let s = state.scheduler.stats();
    assert_eq!(
        s.completed,
        ACTIVE + QUEUE_CAP,
        "完了数が受理数と違う: {s:?}"
    );
    assert_eq!(s.aborted_error, 0, "バーストで内部エラーが出ている: {s:?}");
    assert_eq!(s.aborted_timeout, 0, "バーストで期限切れが出ている: {s:?}");
    assert_eq!(s.aborted_disconnected, 0, "バーストで切断が出ている: {s:?}");

    // 回復: 後続の 4 本が 200 で通る (許可が漏れていない)。
    for route in all_routes {
        let status = tcp_post(addr, route.path(), &route.body(false, 4)).await;
        assert_eq!(
            status,
            200,
            "回復後の {} が 200 でない: {status}",
            route.path()
        );
    }
    wait_idle(&state).await;
    assert_quiescent(&state, "バースト回復後");
}

// ---------------------------------------------------------------------------
// 2. prefill / decode 途中の中断 + 正常完了の混在で Admit/Done が厳密に釣り合う
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mid_prefill_and_mid_decode_aborts_keep_telemetry_balanced() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = TelemetryOn::enable();
    let dropped_before = denno_telemetry::dropped();
    let (collector_stop, collector) = start_collector();

    // --- A. prefill 途中の切断 (チャネル drop, 決定的) ---
    {
        let gate = Gate::new();
        let state = make_state(gate.clone(), 4);
        gate.arm_prefill();
        let rx = stream_job(&state, "prefill-abort", 400);
        wait_until("prefill ゲートで forward が止まらない", || {
            state.scheduler.in_flight() == 1 && gate.prefill_entered() >= 1
        })
        .await;
        // クライアント切断: 応答ボディの受信側を drop。
        drop(rx);
        gate.release();
        wait_idle(&state).await;
        sleep(Duration::from_millis(5)).await;
        let s = state.scheduler.stats();
        assert_eq!(
            s.aborted_disconnected, 1,
            "prefill 中断が切断に数えられない: {s:?}"
        );
        assert_eq!(s.completed, 0, "prefill 中断が完了に数えられた: {s:?}");
        assert_quiescent(&state, "prefill 中断");
    }

    // --- B. decode 途中の切断 (チャネル drop, 決定的) ---
    {
        let gate = Gate::new();
        let state = make_state(gate.clone(), 4);
        gate.arm_decode();
        let rx = stream_job(&state, "decode-abort", 400);
        wait_until("decode ゲートで forward が止まらない", || {
            state.scheduler.in_flight() == 1 && gate.decode_entered() >= 1
        })
        .await;
        drop(rx);
        gate.release();
        wait_idle(&state).await;
        sleep(Duration::from_millis(5)).await;
        let s = state.scheduler.stats();
        assert_eq!(
            s.aborted_disconnected, 1,
            "decode 中断が切断に数えられない: {s:?}"
        );
        assert_eq!(s.completed, 0, "decode 中断が完了に数えられた: {s:?}");
        assert_quiescent(&state, "decode 中断");
    }

    // --- C. 4 本実行中 + 2 本切断済み待ちの混在 (2 中断 + 2 正常完了 + 2 待ち切断) ---
    {
        let gate = Gate::new();
        let state = make_state(gate.clone(), 4);
        // 1 本ずつ積んで 4 本を実行中にする (ゲート未 arm なので prefill まで進む)。
        let mut rxs: Vec<Events> = Vec::new();
        for i in 0..ACTIVE {
            rxs.push(stream_job(&state, &format!("mix{i}"), HOLD_TOKENS));
            wait_until("in_flight が増えない", || {
                state.scheduler.in_flight() == i + 1
            })
            .await;
        }
        gate.arm_decode();
        wait_until("decode ゲートで forward が止まらない", || {
            gate.decode_entered() >= 1
        })
        .await;

        // 実行中の 2 本を切断 (rx[0], rx[1])。生存 2 本は drainer で消費する。
        let rx0 = rxs.remove(0);
        let rx1 = rxs.remove(0);
        drop(rx0);
        drop(rx1);
        let drainers: Vec<_> = rxs.into_iter().map(spawn_drainer).collect();

        // 待ち行列を 2 本で埋め、そのクライアントも切断する。
        let q1 = stream_job(&state, "queued-dead-1", 8);
        let q2 = stream_job(&state, "queued-dead-2", 8);
        wait_until("待ち行列が 2 にならない", || {
            state.scheduler.pending() == 2
        })
        .await;
        drop(q1);
        drop(q2);

        gate.release();
        wait_idle(&state).await;
        for d in drainers {
            let _ = d.await;
        }
        sleep(Duration::from_millis(5)).await;
        let s = state.scheduler.stats();
        assert_eq!(s.completed, 2, "正常完了が 2 でない: {s:?}");
        assert_eq!(s.aborted_disconnected, 4, "切断が 4 でない: {s:?}");
        assert_eq!(s.aborted_error, 0, "混在で内部エラーが出ている: {s:?}");
        assert_quiescent(&state, "混在");
    }

    // --- D. decode 途中の突然の TCP 切断 (RST) ---
    {
        let gate = Gate::new();
        let state = make_state(gate.clone(), 4);
        let addr = serve(state.clone()).await;
        gate.arm_decode();
        let s = tcp_open(
            addr,
            Route::AnthropicMessages.path(),
            &Route::AnthropicMessages.body(true, 400),
        )
        .await;
        wait_until("decode ゲートで forward が止まらない", || {
            state.scheduler.in_flight() == 1 && gate.decode_entered() >= 1
        })
        .await;
        abrupt_close(s);
        // RST をカーネルが配送するのを待ってからゲートを開ける。
        sleep(Duration::from_millis(20)).await;
        gate.release();
        wait_idle(&state).await;
        sleep(Duration::from_millis(5)).await;
        let st = state.scheduler.stats();
        assert_eq!(
            st.aborted_disconnected, 1,
            "TCP 切断が切断に数えられない: {st:?}"
        );
        assert_eq!(st.completed, 0, "TCP 切断が完了に数えられた: {st:?}");
        assert_quiescent(&state, "TCP 切断");
    }

    // 収集スレッドを止めて、ドレイン済みのフレームを受け取る。
    sleep(Duration::from_millis(50)).await;
    collector_stop.store(true, Ordering::Relaxed);
    let all = collector
        .join()
        .expect("テレメトリ収集スレッドがパニックした");

    // --- 全体の不変条件: session id 単位で Admit/Done が厳密に 1 対 1 ---
    // A=1, B=1, C=6 (4 中断 + 2 完了), D=1 → 合計 9 対。
    let admits: Vec<u32> = all.iter().filter(|e| e.1 == 'A').map(|e| e.0).collect();
    let dones: Vec<u32> = all.iter().filter(|e| e.1 == 'D').map(|e| e.0).collect();
    assert_eq!(admits.len(), 9, "Admit の枚数が想定と違う: {all:?}");
    assert_eq!(dones.len(), 9, "Done の枚数が想定と違う: {all:?}");
    let mut a_sorted = admits.clone();
    let mut d_sorted = dones.clone();
    a_sorted.sort_unstable();
    d_sorted.sort_unstable();
    assert_eq!(
        a_sorted, d_sorted,
        "Admit と Done の session id が対応していない: {all:?}"
    );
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
    // テレメトリのフレームを溢れで落としていない (4096 本の有界ハブ)。
    assert_eq!(
        denno_telemetry::dropped(),
        dropped_before,
        "テレメトリフレームが溢れでドロップした"
    );
}

// ---------------------------------------------------------------------------
// 3. 実行中 + 切断済み待ちの同居下で drain がハングしない
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drain_with_active_and_disconnected_queued_jobs_completes_promptly() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gate = Gate::new();
    let state = make_state(gate.clone(), 4);
    let addr = serve(state.clone()).await;

    // 実行中 4 本 (ゲート未 arm で prefill まで進めてから decode を止める)。
    let mut rxs: Vec<Events> = Vec::new();
    for i in 0..ACTIVE {
        rxs.push(stream_job(&state, &format!("drain{i}"), HOLD_TOKENS));
        wait_until("in_flight が増えない", || {
            state.scheduler.in_flight() == i + 1
        })
        .await;
    }
    let drainers: Vec<_> = rxs.into_iter().map(spawn_drainer).collect();
    gate.arm_decode();
    wait_until("decode ゲートで forward が止まらない", || {
        gate.decode_entered() >= 1
    })
    .await;

    // 切断済みの待ち行列 2 本。
    let q1 = stream_job(&state, "drain-queued-dead-1", 8);
    let q2 = stream_job(&state, "drain-queued-dead-2", 8);
    wait_until("待ち行列が 2 にならない", || {
        state.scheduler.pending() == 2
    })
    .await;
    drop(q1);
    drop(q2);

    // drain 開始: 新規推論要求は即座に 503。
    state.scheduler.lifecycle().begin_drain();
    let t0 = Instant::now();
    let status = tcp_post(
        addr,
        Route::AnthropicMessages.path(),
        &Route::AnthropicMessages.body(false, 8),
    )
    .await;
    let elapsed = t0.elapsed();
    assert_eq!(status, 503, "drain 中の新規要求が 503 でない: {status}");
    assert!(
        elapsed < Duration::from_secs(5),
        "drain 中の 503 が即座でない: {elapsed:?}"
    );
    // 拒否はキューも進行中も動かさない。
    assert_eq!(
        state.scheduler.in_flight(),
        ACTIVE,
        "拒否が進行中を動かした"
    );
    assert_eq!(state.scheduler.pending(), 2, "拒否がキューを動かした");
    // 進行中が残る限り drain は idle にならない。
    assert!(
        !state.scheduler.drain_idle(),
        "進行中があるのに drain が idle"
    );

    // 進行中を手放すと drain は速やかに完了する (ハングしない)。
    gate.release();
    let t1 = Instant::now();
    let idle = wait_for_idle(
        || state.scheduler.drain_idle(),
        Duration::from_secs(10),
        Duration::from_millis(10),
    )
    .await;
    let drain_elapsed = t1.elapsed();
    assert!(idle, "切断済み待ちを抱えたまま drain が完了しない (ハング)");
    assert!(
        drain_elapsed < Duration::from_secs(10),
        "drain の完了が遅い: {drain_elapsed:?}"
    );

    // 後始末まで含めて収束し、会計が釣り合う (切断済み待ちも worker が処理する)。
    wait_idle(&state).await;
    for d in drainers {
        let _ = d.await;
    }
    assert_quiescent(&state, "drain 後");
    let s = state.scheduler.stats();
    assert_eq!(s.completed, ACTIVE, "drain 中の正常完了が 4 でない: {s:?}");
    assert_eq!(
        s.aborted_disconnected, 2,
        "切断済み待ちの回収が 2 でない: {s:?}"
    );
    assert_eq!(s.aborted_error, 0, "drain で内部エラーが出ている: {s:?}");
    assert_eq!(
        stats_total(&state),
        ACTIVE + 2,
        "会計の総数が受付数と違う: {s:?}"
    );
}
