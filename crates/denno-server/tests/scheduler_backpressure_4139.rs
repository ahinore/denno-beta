//! task 4139: denno-server のスケジューラ背圧・同時バースト・キャンセル・
//! スロット非漏洩を in-process で固定する (CPU のみ・実モデル/GPU/実ソケット不要)。
//!
//! 固定する不変条件:
//! 1. 実行中スロット ([`Scheduler::max_active_sessions`]) と待ち行列
//!    (`max_queue`) が両方埋まった状態で追加要求を投げると、Anthropic / OpenAI /
//!    Ollama の各経路が **待たされずに** native な封筒 (503 `overloaded_error` /
//!    429 `rate_limit_exceeded` / 503 `{"error":"..."}`) + `Retry-After: 1` で
//!    失敗する。500 にもハングにもならない。拒否はキュー容量もスロットも消費せず、
//!    受理済みの要求は解放後にすべて 200 で完走する。
//! 2. 待ち行列中 (pull 前) と生成中 (decode 中) の future / 受信側を drop すると、
//!    許可と KV スロットが回収され、後続の要求が飢餓せずに完走する。
//! 3. 正常完了 / 400 / 429・503 拒否 / 途中キャンセルを混ぜた波の後で、
//!    `/health` は ok、`/ready` と `/metrics` の in-flight / queued ゲージは 0 に戻り、
//!    `completed` と `aborted_*` の計数は受付数と厳密に一致する。
//! 4. 逐次 30 本と 3 経路インターリーブ 12 本のバーストが、期限付きウォッチドッグ
//!    内にデッドロック・panic 無しで完走する。
//!
//! バックエンドは `forward` をテストのバリアで止められる合成モデル。ループバックも
//! 実ソケットも使わず、`tower::oneshot` でルータへ直接リクエストを流す。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::ratelimit::RateLimiter;
use denno_server::{
    AppState, CorsConfig, EngineInfo, Limits, Scheduler, QUEUE_RETRY_AFTER_SECS,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";

/// 同時実行上限 (サーバのコンパイル時定数)。前提が変わったら明示的に落とす。
const ACTIVE: usize = 4;

/// ダミーモデルのコンテキスト長 (プロンプト + 保持トークンに足りる)。
const CTX: usize = 1024;

/// 実行中として保持する生成長。バリアを arm する猶予を作る。
const HOLD_TOKENS: usize = 200;

/// 1 forward あたりの sleep (保持中の生成が arm 前に完走するのを防ぐ)。
const FORWARD_DELAY: Duration = Duration::from_micros(100);

/// 1 リクエストの応答を待つ上限 (ハング検出)。
const IO_TIMEOUT: Duration = Duration::from_secs(20);

/// 飽和応答が「即座」に返ることを示す上限。
const FAIL_FAST_BUDGET: Duration = Duration::from_secs(5);

/// 状態遷移 (回収・idle) の上限。
const SETTLE: Duration = Duration::from_secs(10);

/// 逐次 / バーストの完了ウォッチドッグ。
const BURST_BUDGET: Duration = Duration::from_secs(60);

/// `/metrics` の完了 / 打ち切り計数はプロセス全体の static カウンタで、同じ
/// テストバイナリ内の全テストが共有する。このファイルの 4 テストを並列実行すると
/// 他テストの完走がこのテストの差分に混入するため、1 本ずつ直列に走らせる。
/// (サーバは 1 プロセス 1 アプリなので本番の計数意味は変わらない。テスト隔離の話。)
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// 解放バリア付きの合成バックエンド
// ---------------------------------------------------------------------------

/// `forward` をテストが解放するまでブロックするバリア。`arm()` まで素通りし、
/// `release()` で待機中の forward を一斉に再開する。`reset()` は idle 時のみ呼ぶ
/// (待機中の forward が無いことを前提に、次の波のために閉じ直す)。
#[derive(Default)]
struct Barrier {
    armed: AtomicBool,
    open: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
}

impl Barrier {
    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    /// 待機中の forward が無い状態で次の波のために閉じ直す (idle 時のみ呼ぶ)。
    fn reset(&self) {
        self.armed.store(false, Ordering::SeqCst);
        *self.open.lock().unwrap() = false;
        self.entered.store(0, Ordering::SeqCst);
    }

    /// arm 済みなら release まで待つ (未 arm なら即座に返る)。
    fn wait(&self) {
        if !self.armed.load(Ordering::SeqCst) {
            return;
        }
        let mut open = self.open.lock().unwrap();
        self.entered.fetch_add(1, Ordering::SeqCst);
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }
}

/// `forward` がバリアで止まる合成モデル。EOS を出さないので生成は常に
/// `max_tokens` で止まる (保持時間をテストが支配できる)。
struct BarrierModel {
    barrier: Arc<Barrier>,
    ctx: usize,
}

impl Model for BarrierModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.barrier.wait();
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
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
}

// ---------------------------------------------------------------------------
// Scheduler 直操作テスト用の決定論モデル (forward 回数を数える)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Counts {
    prefill: AtomicUsize,
    decode: AtomicUsize,
}

impl Counts {
    fn decode(&self) -> usize {
        self.decode.load(Ordering::SeqCst)
    }
}

/// EOS を出さないモデル。`tokens.len() > 1` を prefill、1 を decode として数える。
struct NoEosModel {
    delay: Duration,
    ctx: usize,
    counts: Arc<Counts>,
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
            self.counts.prefill.fetch_add(1, Ordering::SeqCst);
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
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
}

fn no_eos_engine(delay: Duration) -> (Arc<Mutex<Engine>>, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let model = Box::new(NoEosModel { delay, ctx: CTX, counts: counts.clone() });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, CANONICAL, None);
    (Arc::new(Mutex::new(engine)), counts)
}

fn params(max_tokens: usize) -> GenParams {
    GenParams { max_tokens, temperature: Some(0.0), ..Default::default() }
}

fn user_msg() -> Vec<ChatMessage> {
    vec![ChatMessage { role: "user".into(), content: "t0 t1 t2 t3".into() }]
}

// ---------------------------------------------------------------------------
// ルータ / リクエスト
// ---------------------------------------------------------------------------

fn app_with(barrier: Arc<Barrier>, max_queue: usize) -> (Arc<AppState>, Router) {
    let model = Box::new(BarrierModel { barrier, ctx: CTX });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    // レート制限はテストの外乱なので明示的に無効化する。
    let router = denno_server::router_with_rate_limit(
        state.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
    );
    (state, router)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Anthropic,
    OpenAi,
    Ollama,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    AnthropicMessages,
    OpenAiChat,
    OllamaChat,
}

const ROUTES: [Route; 3] = [Route::AnthropicMessages, Route::OpenAiChat, Route::OllamaChat];

impl Route {
    fn path(self) -> &'static str {
        match self {
            Route::AnthropicMessages => "/v1/messages",
            Route::OpenAiChat => "/v1/chat/completions",
            Route::OllamaChat => "/api/chat",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Route::AnthropicMessages => "anthropic/messages",
            Route::OpenAiChat => "openai/chat",
            Route::OllamaChat => "ollama/chat",
        }
    }

    fn style(self) -> Style {
        match self {
            Route::AnthropicMessages => Style::Anthropic,
            Route::OpenAiChat => Style::OpenAi,
            Route::OllamaChat => Style::Ollama,
        }
    }

    /// プロンプトは必ず複数トークンにする (1 トークンだと prefill と decode の
    /// 区別が付かず、バリアの入り方が経路依存になる)。
    fn body(self, stream: bool, max_tokens: usize) -> Value {
        let prompt = "t0 t1 t2 t3 t4 t5 t6 t7";
        match self {
            Route::AnthropicMessages | Route::OpenAiChat => json!({
                "model": CANONICAL,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
            }),
            Route::OllamaChat => json!({
                "model": CANONICAL,
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
        }
    }
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
    elapsed: Duration,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "本文が JSON でない ({e}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn retry_after(&self) -> u64 {
        self.headers
            .get(axum::http::header::RETRY_AFTER)
            .expect("飽和応答に Retry-After が無い")
            .to_str()
            .unwrap()
            .parse::<u64>()
            .expect("Retry-After が秒数でない")
    }
}

async fn send_value(app: &Router, path: &str, body: Value) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let t0 = Instant::now();
    let resp = tokio::time::timeout(IO_TIMEOUT, app.clone().oneshot(req))
        .await
        .unwrap_or_else(|_| panic!("{path}: {IO_TIMEOUT:?} 以内に応答ヘッダが返らない"))
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = tokio::time::timeout(IO_TIMEOUT, resp.into_body().collect())
        .await
        .unwrap_or_else(|_| panic!("{path}: {IO_TIMEOUT:?} 以内に本文が読み切れない"))
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply { status, headers, body: bytes, elapsed: t0.elapsed() }
}

async fn send(app: &Router, route: Route, stream: bool, max_tokens: usize) -> Reply {
    send_value(app, route.path(), route.body(stream, max_tokens)).await
}

fn spawn_send(
    app: Router,
    route: Route,
    stream: bool,
    max_tokens: usize,
) -> tokio::task::JoinHandle<Reply> {
    tokio::spawn(async move { send(&app, route, stream, max_tokens).await })
}

// ---------------------------------------------------------------------------
// 観測ヘルパ
// ---------------------------------------------------------------------------

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + SETTLE;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: {SETTLE:?} 以内に条件が満たされない");
}

async fn wait_in_flight(state: &Arc<AppState>, want: usize) {
    wait_until(&format!("in_flight が {want} にならない"), || {
        state.scheduler.in_flight() == want
    })
    .await;
}

async fn wait_pending(state: &Arc<AppState>, want: usize) {
    wait_until(&format!("pending が {want} にならない"), || {
        state.scheduler.pending() == want
    })
    .await;
}

async fn wait_idle(state: &Arc<AppState>) {
    wait_until("in_flight / pending が 0 に戻らない", || {
        state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0
    })
    .await;
}

async fn wait_entered(barrier: &Barrier) {
    wait_until("バリアで forward が止まらない", || barrier.entered() >= 1).await;
}

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

fn slot_busy_engine(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved_engine(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_reserved_total()
}

// ---------------------------------------------------------------------------
// 封筒の検証
// ---------------------------------------------------------------------------

fn assert_overflow(route: Route, stream: bool, reply: &Reply) {
    let ctx = format!("{} (stream = {stream})", route.label());
    assert_ne!(reply.status, StatusCode::INTERNAL_SERVER_ERROR, "{ctx}: 500 に化けた");
    assert!(
        reply.elapsed < FAIL_FAST_BUDGET,
        "{ctx}: 飽和応答に {:?} かかった (上限 {FAIL_FAST_BUDGET:?})",
        reply.elapsed
    );
    let v = reply.json();
    match route.style() {
        Style::Anthropic => {
            assert_eq!(reply.status, StatusCode::SERVICE_UNAVAILABLE, "{ctx}: body = {v}");
            assert_eq!(v["type"], "error", "{ctx}: body = {v}");
            assert_eq!(v["error"]["type"], "overloaded_error", "{ctx}: body = {v}");
            let msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(msg.contains("queue is full"), "{ctx}: キュー満杯を説明していない: {v}");
        }
        Style::OpenAi => {
            assert_eq!(reply.status, StatusCode::TOO_MANY_REQUESTS, "{ctx}: body = {v}");
            assert_eq!(v["error"]["type"], "rate_limit_exceeded", "{ctx}: body = {v}");
            let msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(msg.contains("queue is full"), "{ctx}: キュー満杯を説明していない: {v}");
        }
        Style::Ollama => {
            assert_eq!(reply.status, StatusCode::SERVICE_UNAVAILABLE, "{ctx}: body = {v}");
            let msg = v["error"]
                .as_str()
                .unwrap_or_else(|| panic!("{ctx}: Ollama の本文が文字列でない: {v}"));
            assert!(msg.contains("queue is full"), "{ctx}: キュー満杯を説明していない: {v}");
        }
    }
    assert_eq!(
        reply.retry_after(),
        QUEUE_RETRY_AFTER_SECS,
        "{ctx}: Retry-After が契約と違う"
    );
    assert_eq!(QUEUE_RETRY_AFTER_SECS, 1, "Retry-After は 1 秒の契約");
}

fn assert_ok(ctx: &str, reply: &Reply) {
    assert_eq!(
        reply.status,
        StatusCode::OK,
        "{ctx}: body = {:?}",
        String::from_utf8_lossy(&reply.body)
    );
    let v = reply.json();
    assert!(v.get("error").is_none(), "{ctx}: 正常応答に error が付いた: {v}");
}

fn assert_stream_ok(ctx: &str, reply: &Reply) {
    assert_eq!(
        reply.status,
        StatusCode::OK,
        "{ctx}: body = {:?}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(!reply.body.is_empty(), "{ctx}: ストリーム本文が空");
    let text = String::from_utf8_lossy(&reply.body);
    assert!(
        !text.contains("\"type\":\"error\"") && !text.contains("\"error\""),
        "{ctx}: ストリームに error が混ざった: {text}"
    );
}

// ---------------------------------------------------------------------------
// /metrics / /ready / /health の読み取り
// ---------------------------------------------------------------------------

fn gauge(text: &str, name: &str) -> u64 {
    let prefix = format!("{name} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{name} が /metrics に無い"))
}

fn labeled(text: &str, name: &str, label: &str) -> u64 {
    let prefix = format!("{name}{{{label}}} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{name}{{{label}}} が /metrics に無い"))
}

async fn get_text(app: &Router, uri: &str) -> String {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{uri}");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

async fn get_json(app: &Router, uri: &str) -> Value {
    let body = get_text(app, uri).await;
    serde_json::from_str(&body).unwrap_or_else(|e| panic!("{uri} が JSON ではない ({e}): {body:?}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Snap {
    in_flight: u64,
    queued: u64,
    completed: u64,
    aborted_timeout: u64,
    aborted_disconnected: u64,
    aborted_error: u64,
}

async fn snapshot(app: &Router) -> Snap {
    let m = get_text(app, "/metrics").await;
    Snap {
        in_flight: gauge(&m, "denno_requests_in_flight"),
        queued: gauge(&m, "denno_requests_queued"),
        completed: gauge(&m, "denno_requests_completed_total"),
        aborted_timeout: labeled(&m, "denno_requests_aborted_total", "reason=\"timeout\""),
        aborted_disconnected: labeled(
            &m,
            "denno_requests_aborted_total",
            "reason=\"disconnected\"",
        ),
        aborted_error: labeled(&m, "denno_requests_aborted_total", "reason=\"error\""),
    }
}

fn assert_gauges_zero(ctx: &str, s: &Snap) {
    assert_eq!(s.in_flight, 0, "{ctx}: in_flight が 0 に戻っていない: {s:?}");
    assert_eq!(s.queued, 0, "{ctx}: queued が 0 に戻っていない: {s:?}");
}

async fn assert_health_ready_baseline(app: &Router, ctx: &str) {
    let health = get_json(app, "/health").await;
    assert_eq!(health["status"], "ok", "{ctx}: /health = {health}");
    let ready = get_json(app, "/ready").await;
    assert_eq!(ready["status"], "ready", "{ctx}: /ready = {ready}");
    assert_eq!(ready["in_flight"], 0, "{ctx}: /ready = {ready}");
    assert_eq!(ready["pending"], 0, "{ctx}: /ready = {ready}");
}

// ---------------------------------------------------------------------------
// 1. 飽和バースト: 全スロット + キュー満杯で 3 経路が native 封筒で fail fast
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_exceeding_active_and_queue_gets_native_envelopes() {
    let _serial = SERIAL.lock().await;
    assert_eq!(
        Scheduler::max_active_sessions(),
        ACTIVE,
        "同時実行上限の契約が変わっている"
    );
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier.clone(), 2);

    // 4 本で実行中スロットを埋める。1 本ずつ入れて in_flight の増加を待つ。
    let mut admitted = Vec::new();
    for i in 0..ACTIVE {
        let route = if i % 2 == 0 { Route::AnthropicMessages } else { Route::OpenAiChat };
        admitted.push(spawn_send(app.clone(), route, false, HOLD_TOKENS));
        wait_in_flight(&state, i + 1).await;
    }
    // 4 本が実行中になったらバリアを arm して次の forward で止める。
    barrier.arm();
    wait_entered(&barrier).await;

    // キュー (max_queue = 2) を 2 本で埋める。
    for _ in 0..2 {
        admitted.push(spawn_send(app.clone(), Route::OllamaChat, false, 8));
    }
    wait_pending(&state, 2).await;
    assert_eq!(state.scheduler.in_flight(), ACTIVE);
    assert_eq!(state.scheduler.pending(), 2);

    // 飽和点: 3 経路 x stream / 非 stream x 2 回の追加要求はすべて native 封筒。
    for route in ROUTES {
        for stream in [false, true] {
            for _ in 0..2 {
                let reply = send(&app, route, stream, 8).await;
                assert_overflow(route, stream, &reply);
            }
        }
    }
    // 拒否はキューもスロットも消費しない。
    assert_eq!(state.scheduler.in_flight(), ACTIVE);
    assert_eq!(state.scheduler.pending(), 2);

    // 解放して受理済み 6 本を完走させる。
    barrier.release();
    for h in admitted {
        let reply = h.await.unwrap();
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "受理済みが完了しない: {:?}",
            String::from_utf8_lossy(&reply.body)
        );
    }
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "完走後に busy スロットが残っている");
    assert_eq!(slot_reserved(&state), 0, "完走後に予約トークンが残っている");
    assert_eq!(
        state.scheduler.stats().completed,
        ACTIVE + 2,
        "受理済みの完走数が合わない"
    );

    // 回復: 3 経路の通常要求 (非 stream / stream) が 200 で通る。
    for route in ROUTES {
        assert_ok(&format!("飽和回復後 {}", route.label()), &send(&app, route, false, 4).await);
        assert_stream_ok(
            &format!("飽和回復後 {}", route.label()),
            &send(&app, route, true, 4).await,
        );
    }
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "回復後に busy スロットが残っている");
    assert_eq!(state.scheduler.stats().aborted_error, 0, "飽和が内部エラーに化けている");
}

// ---------------------------------------------------------------------------
// 2. 待ち行列中 / 生成中のキャンセルで許可とスロットが回収される
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_queued_and_midflight_releases_permits() {
    let _serial = SERIAL.lock().await;
    let (engine, counts) = no_eos_engine(Duration::from_millis(2));
    let sched = Scheduler::spawn_with_limits(engine.clone(), 8, Limits::default());

    // --- 待ち行列中 (pull 前) のキャンセル ---
    // エンジンロックを握ってワーカーを build_run で止め、1 本を in_flight、
    // 4 本を待ち行列に積む。
    let guard = engine.lock().unwrap();
    let rx_running = sched
        .submit_chat(None, user_msg(), params(20), None, None, None)
        .expect("1 本目は受理されるべき");
    assert!(
        wait_sync(|| sched.in_flight() == 1),
        "1 本目が pull されない (in_flight = {})",
        sched.in_flight()
    );

    let mut queued = Vec::new();
    for i in 0..4 {
        queued.push(
            sched
                .submit_chat(None, user_msg(), params(20), None, None, None)
                .unwrap_or_else(|_| panic!("待ち {i} 本目が QueueFull で拒否された")),
        );
    }
    assert!(wait_sync(|| sched.pending() == 4), "4 本が待ち行列に入らない");

    // 待ち行列中の受信側を drop してからロックを解放する。
    drop(queued);
    drop(guard);

    let out = tokio::time::timeout(SETTLE, rx_running)
        .await
        .expect("実行中の 1 本が期限内に完了しない")
        .expect("応答チャネルが落ちた")
        .expect("実行中の 1 本がエラー");
    assert_eq!(out.output_tokens, 20);

    assert!(
        wait_sync(|| sched.in_flight() == 0 && sched.pending() == 0),
        "待ち行列キャンセル後に in_flight/pending が 0 に戻らない"
    );
    let st = sched.stats();
    assert_eq!(st.completed, 1, "正常完了が 1 でない: {st:?}");
    assert_eq!(st.aborted_disconnected, 4, "待ち行列中の drop が 4 でない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy_engine(&engine), 0, "待ち行列キャンセルで KV スロットが漏れた");
    assert_eq!(slot_reserved_engine(&engine), 0, "予約トークンが漏れた");

    // 後続要求が飢餓せずに完走する。
    let rx = sched
        .submit_chat(None, user_msg(), params(2), None, None, None)
        .expect("キャンセル後の後続要求が受理されるべき");
    let out = tokio::time::timeout(SETTLE, rx)
        .await
        .expect("後続要求が期限内に完了しない")
        .expect("後続要求の応答チャネルが落ちた")
        .expect("後続要求がエラー");
    assert_eq!(out.output_tokens, 2);
    assert!(wait_sync(|| sched.in_flight() == 0), "後続要求後に in_flight が 0 でない");

    // --- 生成中 (decode 中) のキャンセル ---
    let decode_before = counts.decode();
    let rx = sched
        .submit_chat(None, user_msg(), params(200), None, None, None)
        .expect("長い生成が受理されるべき");
    assert!(
        wait_sync(|| counts.decode() >= decode_before + 3 && sched.in_flight() == 1),
        "decode が進まない (decode = {})",
        counts.decode()
    );
    drop(rx);

    assert!(
        wait_sync(|| sched.in_flight() == 0 && sched.pending() == 0),
        "生成中キャンセル後に in_flight/pending が 0 に戻らない"
    );
    let st = sched.stats();
    assert_eq!(st.aborted_disconnected, 5, "生成中の drop が数えられていない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy_engine(&engine), 0, "生成中キャンセルで KV スロットが漏れた");
    assert_eq!(slot_reserved_engine(&engine), 0, "予約トークンが漏れた");

    // 生成中キャンセルの後も後続要求が通る。
    let rx = sched
        .submit_chat(None, user_msg(), params(2), None, None, None)
        .expect("生成中キャンセル後の後続要求が受理されるべき");
    let out = tokio::time::timeout(SETTLE, rx)
        .await
        .expect("後続要求が期限内に完了しない")
        .expect("後続要求の応答チャネルが落ちた")
        .expect("後続要求がエラー");
    assert_eq!(out.output_tokens, 2);
    assert!(wait_sync(|| sched.in_flight() == 0), "最終的に in_flight が 0 でない");
}

/// 同期 (std thread) の期限付き待ち。スケジューラ直操作テストで使う。
fn wait_sync(mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + SETTLE;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    pred()
}

// ---------------------------------------------------------------------------
// 3. 正常完了 / 400 / 429・503 拒否 / キャンセル混在後のメトリクス基準復帰
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_health_return_to_baseline_after_mixed_waves() {
    let _serial = SERIAL.lock().await;
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier.clone(), 2);

    // 事前基準 (このプロセス内で先行テストがあっても差分で見る)。
    let before = snapshot(&app).await;
    assert_gauges_zero("事前", &before);
    assert_health_ready_baseline(&app, "事前").await;

    // --- 正常完了の波 (3 経路 x stream / 非 stream) ---
    for route in ROUTES {
        assert_ok(&format!("正常 {}", route.label()), &send(&app, route, false, 4).await);
        assert_stream_ok(
            &format!("正常 stream {}", route.label()),
            &send(&app, route, true, 4).await,
        );
    }
    wait_idle(&state).await;
    let after_normal = snapshot(&app).await;
    assert_gauges_zero("正常完了後", &after_normal);
    assert_eq!(
        after_normal.completed,
        before.completed + 6,
        "正常完了の計数が合わない: before={before:?} after={after_normal:?}"
    );
    assert_eq!(after_normal.aborted_timeout, before.aborted_timeout);
    assert_eq!(after_normal.aborted_disconnected, before.aborted_disconnected);
    assert_eq!(after_normal.aborted_error, before.aborted_error);

    // --- 400 の波 (スケジューラに到達しない検証エラー) ---
    let bad = json!({
        "model": CANONICAL,
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 3.0,
    });
    let reply = send_value(&app, "/v1/chat/completions", bad).await;
    assert_eq!(
        reply.status,
        StatusCode::BAD_REQUEST,
        "400 にならない: {:?}",
        String::from_utf8_lossy(&reply.body)
    );
    wait_idle(&state).await;
    let after_400 = snapshot(&app).await;
    assert_gauges_zero("400 後", &after_400);
    assert_eq!(after_400.completed, after_normal.completed, "400 が完了に数えられた");
    assert_eq!(after_400.aborted_timeout, before.aborted_timeout);
    assert_eq!(after_400.aborted_disconnected, before.aborted_disconnected);
    assert_eq!(after_400.aborted_error, before.aborted_error);

    // --- 429 / 503 拒否の波 (全スロット + キュー満杯) ---
    let mut admitted = Vec::new();
    for i in 0..ACTIVE {
        let route = if i % 2 == 0 { Route::AnthropicMessages } else { Route::OpenAiChat };
        admitted.push(spawn_send(app.clone(), route, false, HOLD_TOKENS));
        wait_in_flight(&state, i + 1).await;
    }
    barrier.arm();
    wait_entered(&barrier).await;
    for _ in 0..2 {
        admitted.push(spawn_send(app.clone(), Route::OllamaChat, false, 8));
    }
    wait_pending(&state, 2).await;

    let r = send(&app, Route::OpenAiChat, false, 8).await;
    assert_eq!(r.status, StatusCode::TOO_MANY_REQUESTS, "OpenAI の拒否が 429 でない");
    let r = send(&app, Route::AnthropicMessages, false, 8).await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "Anthropic の拒否が 503 でない");
    let r = send(&app, Route::OllamaChat, true, 8).await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "Ollama の拒否が 503 でない");

    let after_reject = snapshot(&app).await;
    assert_eq!(
        after_reject.completed, after_400.completed,
        "拒否が完了に数えられた: {after_reject:?}"
    );
    assert_eq!(after_reject.aborted_timeout, before.aborted_timeout);
    assert_eq!(after_reject.aborted_disconnected, before.aborted_disconnected);
    assert_eq!(after_reject.aborted_error, before.aborted_error);

    barrier.release();
    for h in admitted {
        let reply = h.await.unwrap();
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "受理済みが完了しない: {:?}",
            String::from_utf8_lossy(&reply.body)
        );
    }
    wait_idle(&state).await;
    let after_admitted = snapshot(&app).await;
    assert_gauges_zero("飽和受理分の完走後", &after_admitted);
    assert_eq!(
        after_admitted.completed,
        after_400.completed + (ACTIVE as u64 + 2),
        "飽和受理分の完了計数が合わない"
    );

    // --- 途中キャンセルの波 (実行中 4 本の受信側を drop) ---
    // 同じ scheduler を idle 状態から再びバリアで止め、受信側を drop する。
    barrier.reset();
    let mut cancelled = Vec::new();
    for i in 0..ACTIVE {
        // max_queue = 2 なので、ワーカーが pull するまで僅かに待って再試行する。
        let rx = loop {
            match state.scheduler.submit_chat(None, user_msg(), params(600), None, None, None) {
                Ok(rx) => break rx,
                Err(_) => tokio::time::sleep(Duration::from_millis(2)).await,
            }
        };
        cancelled.push(rx);
        wait_in_flight(&state, i + 1).await;
    }
    barrier.arm();
    wait_entered(&barrier).await;
    drop(cancelled);
    barrier.release();
    wait_idle(&state).await;
    let cst = state.scheduler.stats();
    assert_eq!(
        cst.completed as u64,
        after_admitted.completed - before.completed,
        "キャンセルが完了に数えられた: {cst:?}"
    );
    assert_eq!(
        cst.aborted_disconnected as u64, ACTIVE as u64,
        "キャンセル数が合わない: {cst:?}"
    );
    assert_eq!(cst.aborted_timeout, 0, "{cst:?}");
    assert_eq!(cst.aborted_error, 0, "{cst:?}");
    assert_eq!(slot_busy(&state), 0, "キャンセル後に busy スロットが残っている");
    assert_eq!(slot_reserved(&state), 0, "キャンセル後に予約トークンが残っている");

    let after_cancel = snapshot(&app).await;
    assert_gauges_zero("キャンセル後", &after_cancel);
    assert_eq!(
        after_cancel.completed, after_admitted.completed,
        "キャンセルが完了に数えられた: {after_cancel:?}"
    );
    assert_eq!(
        after_cancel.aborted_disconnected,
        before.aborted_disconnected + ACTIVE as u64,
        "キャンセル数が合わない: {after_cancel:?}"
    );
    assert_eq!(after_cancel.aborted_timeout, before.aborted_timeout);
    assert_eq!(after_cancel.aborted_error, before.aborted_error);

    // --- 最終基準復帰 ---
    assert_health_ready_baseline(&app, "混在波の後").await;
    let m = get_text(&app, "/metrics").await;
    assert_eq!(gauge(&m, "denno_requests_in_flight"), 0, "/metrics in_flight が 0 でない");
    assert_eq!(gauge(&m, "denno_requests_queued"), 0, "/metrics queued が 0 でない");
    assert_eq!(
        labeled(&m, "denno_requests_aborted_total", "reason=\"disconnected\""),
        after_cancel.aborted_disconnected
    );
    assert_eq!(
        labeled(&m, "denno_requests_aborted_total", "reason=\"timeout\""),
        after_cancel.aborted_timeout
    );
    assert_eq!(
        labeled(&m, "denno_requests_aborted_total", "reason=\"error\""),
        after_cancel.aborted_error
    );

    assert_eq!(slot_busy(&state), 0, "混在波の後に busy スロットが残っている");
    assert_eq!(slot_reserved(&state), 0, "混在波の後に予約トークンが残っている");
    let st = state.scheduler.stats();
    assert_eq!(st.aborted_error, 0, "混在波で内部エラーが出ている: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "混在波でタイムアウトが出ている: {st:?}");

    // 後続の通常要求が通る (回復)。
    for route in ROUTES {
        assert_ok(&format!("混在波の後 {}", route.label()), &send(&app, route, false, 4).await);
    }
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "回復後に busy スロットが残っている");
}

// ---------------------------------------------------------------------------
// 4. 逐次 + インターリーブ多端点バーストが期限内に完走する
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rapid_sequential_and_interleaved_bursts_complete_bounded() {
    let _serial = SERIAL.lock().await;
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier, 64);

    // 逐次 30 本 (3 経路 x stream / 非 stream を巡回)。
    let t0 = Instant::now();
    for i in 0..30usize {
        let route = ROUTES[i % ROUTES.len()];
        let stream = i % 2 == 1;
        let reply = send(&app, route, stream, 4).await;
        if stream {
            assert_stream_ok(&format!("逐次 {i} {}", route.label()), &reply);
        } else {
            assert_ok(&format!("逐次 {i} {}", route.label()), &reply);
        }
    }
    assert!(
        t0.elapsed() < BURST_BUDGET,
        "逐次 30 本が {BURST_BUDGET:?} を超えた ({:?})",
        t0.elapsed()
    );
    wait_idle(&state).await;
    assert_eq!(state.scheduler.stats().completed, 30, "逐次バーストの完了数が合わない");

    // 3 経路インターリーブ 12 本の同時バースト。
    let mut handles = Vec::new();
    for i in 0..12usize {
        let route = ROUTES[i % ROUTES.len()];
        let stream = i % 2 == 0;
        handles.push((i, route, stream, spawn_send(app.clone(), route, stream, 4)));
    }
    let join = async move {
        for (i, route, stream, h) in handles {
            let reply = h.await.expect("バーストのタスクが panic した");
            if stream {
                assert_stream_ok(&format!("バースト {i} {}", route.label()), &reply);
            } else {
                assert_ok(&format!("バースト {i} {}", route.label()), &reply);
            }
        }
    };
    tokio::time::timeout(BURST_BUDGET, join)
        .await
        .expect("インターリーブバーストが期限内に完了しない (デッドロック)");

    wait_idle(&state).await;
    assert_eq!(state.scheduler.in_flight(), 0, "バースト後に in_flight が残っている");
    assert_eq!(state.scheduler.pending(), 0, "バースト後に pending が残っている");
    assert_eq!(state.scheduler.stats().completed, 42, "合計完了数が合わない");
    assert_eq!(state.scheduler.stats().aborted_error, 0, "バーストで内部エラーが出ている");
    assert_eq!(slot_busy(&state), 0, "バースト後に busy スロットが残っている");
    assert_eq!(slot_reserved(&state), 0, "バースト後に予約トークンが残っている");
}





