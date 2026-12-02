//! task 3924: 同時実行上限・待ち行列の背圧・スロット許可の非漏洩を in-process で固定する。
//!
//! 対象の不変条件:
//! 1. 実行中スロット ([`Scheduler::max_active_sessions`]) と待ち行列 (`max_queue`) が
//!    両方埋まった状態では、Anthropic / OpenAI / Ollama の各経路への追加要求が
//!    **待たされずに** その経路の native な封筒 (503 `overloaded_error` /
//!    429 `rate_limit_exceeded` / 503 `{"error": "..."}`) と `Retry-After: 1` で
//!    失敗する (ストリーミング / 非ストリーミングの両方)。
//! 2. 実行中 (ストリーミング / 非ストリーミング) の要求を解放またはキャンセル
//!    (future を drop) すると、全 KV スロットと受付許可が返り、後続の要求波が
//!    200 OK で成功する。
//! 3. 32 本の同時バーストに即時キャンセルを混ぜても、許可 (semaphore 相当の
//!    `in_flight` / `pending` / KV スロット) が 1 本も漏れない。
//!
//! バックエンドは実モデルではなく、`forward` がテストの解放バリア
//! ([`Barrier`]) でブロックする合成モデル。ループバックも実ソケットも使わず、
//! `tower::oneshot` でルータへ直接リクエストを流す (CPU のみ)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler, QUEUE_RETRY_AFTER_SECS};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";

/// 同時実行上限 (この値はサーバのコンパイル時定数)。テストは前提が変わったら
/// 明示的に落とす。
const ACTIVE: usize = 4;

/// ダミーモデルのコンテキスト長 (プロンプト + 保持トークンに足りる)。
const CTX: usize = 1024;

/// 実行中として保持する生成長。テストがバリアを arm するまでの猶予を作る
/// (短すぎると、arm する前に生成が完走して in_flight が 4 に届かない)。
const HOLD_TOKENS: usize = 200;

/// 1 forward あたりの sleep。保持中の生成が「arm する前に完走する」のを防ぎ、
/// 解放後の drain も短く保つ (200 × 100µs ≈ 20ms / 本)。
const FORWARD_DELAY: Duration = Duration::from_micros(100);

/// 1 リクエストの応答を待つ上限 (ハング検出)。
const IO_TIMEOUT: Duration = Duration::from_secs(20);

/// 飽和応答が「即座」に返ることを示す上限。
const FAIL_FAST_BUDGET: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// 解放バリア付きの合成バックエンド
// ---------------------------------------------------------------------------

/// `forward` をテストが解放するまでブロックするバリア。
///
/// `arm()` を呼ぶまでは素通りする。テストは「実行中スロットが 4 本埋まった」を
/// 観測してから arm するので、ワーカーが 1 本目で固まって残りを pull できない
/// 状態にはならない (arm 前に生成は進み続ける)。arm 後は次の forward から
/// ブロックし、`release()` で一斉に再開する。
///
/// `entered` は arm 後にバリアで止まった forward の数。
#[derive(Default)]
struct Barrier {
    armed: std::sync::atomic::AtomicBool,
    open: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
}

impl Barrier {
    /// 以後の forward をブロック対象にする。
    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    /// ブロック中の forward をすべて再開する。
    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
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
        // スロット数は MAX_ACTIVE_SESSIONS と一致させる (engine の契約)。
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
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
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

const ROUTES: [Route; 5] = [
    Route::AnthropicMessages,
    Route::OpenAiChat,
    Route::OpenAiCompletions,
    Route::OllamaChat,
    Route::OllamaGenerate,
];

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

    fn label(self) -> &'static str {
        match self {
            Route::AnthropicMessages => "anthropic/messages",
            Route::OpenAiChat => "openai/chat",
            Route::OpenAiCompletions => "openai/completions",
            Route::OllamaChat => "ollama/chat",
            Route::OllamaGenerate => "ollama/generate",
        }
    }

    fn style(self) -> Style {
        match self {
            Route::AnthropicMessages => Style::Anthropic,
            Route::OpenAiChat | Route::OpenAiCompletions => Style::OpenAi,
            Route::OllamaChat | Route::OllamaGenerate => Style::Ollama,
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
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない ({e}): {:?}", String::from_utf8_lossy(&self.body)))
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

async fn send(app: &Router, route: Route, stream: bool, max_tokens: usize) -> Reply {
    let body = route.body(stream, max_tokens).to_string();
    let req = Request::builder()
        .method("POST")
        .uri(route.path())
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let t0 = Instant::now();
    let resp = tokio::time::timeout(IO_TIMEOUT, app.clone().oneshot(req))
        .await
        .unwrap_or_else(|_| panic!("{}: {IO_TIMEOUT:?} 以内に応答ヘッダが返らない", route.label()))
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = tokio::time::timeout(IO_TIMEOUT, resp.into_body().collect())
        .await
        .unwrap_or_else(|_| panic!("{}: {IO_TIMEOUT:?} 以内に本文が読み切れない", route.label()))
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply { status, headers, body: bytes, elapsed: t0.elapsed() }
}

/// 応答を待つ要求をタスクとして投げる (キャンセルは `JoinHandle::abort` で行う)。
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
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: 10s 以内に条件が満たされない");
}

async fn wait_entered(barrier: &Barrier) {
    wait_until("バリアで forward が止まらない", || barrier.entered() >= 1).await;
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

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

// ---------------------------------------------------------------------------
// 封筒の検証
// ---------------------------------------------------------------------------

fn assert_saturated(route: Route, stream: bool, reply: &Reply) {
    let ctx = format!("{} (stream = {stream})", route.label());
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

/// ストリーミング応答の成功 (200 + 空でない本文) を検証する。本文は SSE / NDJSON
/// なので JSON としては解釈しない。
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

/// 3 スタイルそれぞれのストリーミング要求が 200 で通ることを確かめる。
async fn assert_streams_ok(app: &Router, ctx: &str) {
    for route in [Route::AnthropicMessages, Route::OpenAiChat, Route::OllamaChat] {
        let reply = send(app, route, true, 4).await;
        assert_stream_ok(&format!("{ctx} {}", route.label()), &reply);
    }
}

// ---------------------------------------------------------------------------
// 1. 飽和: 全スロット + キュー満杯で 3 経路が native 封筒で fail fast
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn saturated_routes_fail_fast_with_native_envelopes() {
    assert_eq!(Scheduler::max_active_sessions(), ACTIVE, "同時実行上限の契約が変わっている");
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier.clone(), 2);

    // 4 本で実行中スロットを埋める。1 本ずつ入れて in_flight の増加を待つ —
    // max_queue = 2 のキューを先に溢れさせないため (ワーカーが pull してから次を積む)。
    let mut held = Vec::new();
    for i in 0..ACTIVE {
        let route = if i % 2 == 0 { Route::AnthropicMessages } else { Route::OpenAiChat };
        held.push(spawn_send(app.clone(), route, false, HOLD_TOKENS));
        wait_in_flight(&state, i + 1).await;
    }
    // 4 本が実行中になったらバリアを arm して次の forward で止める
    // (以降ワーカーはジョブを pull しない = キューが満杯のまま保たれる)。
    barrier.arm();
    wait_entered(&barrier).await;

    // キュー (max_queue = 2) を 2 本で埋める。
    let mut queued = Vec::new();
    for _ in 0..2 {
        queued.push(spawn_send(app.clone(), Route::OllamaChat, false, 8));
    }
    wait_pending(&state, 2).await;
    assert_eq!(state.scheduler.in_flight(), ACTIVE);
    assert_eq!(state.scheduler.pending(), 2);

    // 飽和点: 5 経路 × stream / 非 stream の追加要求はすべて native 封筒で失敗する。
    for route in ROUTES {
        for stream in [false, true] {
            let reply = send(&app, route, stream, 8).await;
            assert_saturated(route, stream, &reply);
        }
    }
    // 飽和応答はキューもスロットも消費しない。
    assert_eq!(state.scheduler.in_flight(), ACTIVE);
    assert_eq!(state.scheduler.pending(), 2);

    // 解放して受理済みを完走させる。
    barrier.release();
    for h in held.into_iter().chain(queued) {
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

    // 回復: 後続の要求 (非 stream 4 本 + 3 スタイルの stream) が 200 で通る。
    // max_queue = 2 のままなので、波は 1 本ずつ流す (同時 4 本はキュー溢れになる)。
    for route in [Route::AnthropicMessages, Route::OpenAiChat, Route::OllamaChat, Route::OpenAiCompletions] {
        let reply = send(&app, route, false, 4).await;
        assert_ok("飽和回復後", &reply);
    }
    assert_streams_ok(&app, "飽和回復後").await;
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "回復後に busy スロットが残っている");
    assert_eq!(state.scheduler.stats().aborted_error, 0, "飽和で内部エラーに化けている");
}

// ---------------------------------------------------------------------------
// 2. キャンセル: 実行中 (stream / 非 stream) の drop で全スロットが返る
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_in_flight_requests_release_every_slot() {
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier.clone(), 8);

    // 実行中 4 本を stream / 非 stream 混在で埋める。
    let mut held = Vec::new();
    held.push(spawn_send(app.clone(), Route::AnthropicMessages, true, HOLD_TOKENS));
    held.push(spawn_send(app.clone(), Route::OpenAiChat, true, HOLD_TOKENS));
    held.push(spawn_send(app.clone(), Route::OllamaChat, false, HOLD_TOKENS));
    held.push(spawn_send(app.clone(), Route::OpenAiCompletions, false, HOLD_TOKENS));
    wait_in_flight(&state, ACTIVE).await;
    barrier.arm();
    wait_entered(&barrier).await;

    // クライアント切断相当: future を drop する。
    for h in &held {
        h.abort();
    }
    for h in held {
        let _ = h.await;
    }
    // ワーカーは forward から戻った境界で切断を検知して回収する。
    barrier.release();
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "キャンセル後に busy スロットが残っている");

    // 後続の波 (stream / 非 stream 混在) が 200 で通る = 許可が漏れていない。
    let mut wave = Vec::new();
    for route in [Route::AnthropicMessages, Route::OpenAiChat, Route::OllamaChat, Route::OpenAiCompletions] {
        wave.push(spawn_send(app.clone(), route, false, 4));
    }
    for h in wave {
        let reply = h.await.unwrap();
        assert_ok("キャンセル後の波", &reply);
    }
    assert_streams_ok(&app, "キャンセル後").await;
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "後続波の後に busy スロットが残っている");
    assert_eq!(state.scheduler.stats().aborted_error, 0, "キャンセルが内部エラーに化けている");
}

// ---------------------------------------------------------------------------
// 3. 32 本バースト + 即時 drop で許可が 1 本も漏れない
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_of_32_with_immediate_drops_leaks_no_permits() {
    const BURST: usize = 32;
    // 32 本がすべて受理されるよう、待ち行列はバースト長と同じにする
    // (4 本が実行中、残り 28 本が待ち行列)。溢れ応答はこのテストの対象ではない。
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier.clone(), BURST);

    let mut handles = Vec::with_capacity(BURST);
    for i in 0..BURST {
        let route = match i % 3 {
            0 => Route::OpenAiChat,
            1 => Route::AnthropicMessages,
            _ => Route::OllamaChat,
        };
        handles.push(spawn_send(app.clone(), route, false, HOLD_TOKENS));
    }
    wait_in_flight(&state, ACTIVE).await;
    wait_pending(&state, BURST - ACTIVE).await;
    barrier.arm();
    wait_entered(&barrier).await;

    // 半分を即時キャンセル (実行中と待ち行列の両方に混ざる)。
    let mut survivors = Vec::new();
    for (i, h) in handles.into_iter().enumerate() {
        if i % 2 == 0 {
            h.abort();
            let _ = h.await;
        } else {
            survivors.push(h);
        }
    }

    barrier.release();
    for h in survivors {
        let reply = h.await.unwrap();
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "バースト生存分が失敗: {:?}",
            String::from_utf8_lossy(&reply.body)
        );
    }
    wait_idle(&state).await;
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が漏れている");
    assert_eq!(state.scheduler.pending(), 0, "pending が漏れている");
    assert_eq!(slot_busy(&state), 0, "busy スロットが漏れている");
    assert_eq!(state.scheduler.stats().aborted_error, 0, "バーストで内部エラーが出ている");

    // 最終確認: 4 本の波が 200 で完走する (許可が戻っている)。
    let mut wave = Vec::new();
    for route in [Route::AnthropicMessages, Route::OpenAiChat, Route::OllamaChat, Route::OpenAiCompletions] {
        wave.push(spawn_send(app.clone(), route, false, 4));
    }
    for h in wave {
        let reply = h.await.unwrap();
        assert_ok("バースト後の波", &reply);
    }
    assert_streams_ok(&app, "バースト後").await;
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "最終確認後に busy スロットが残っている");
}

// ---------------------------------------------------------------------------
// 4. 飽和したキューへの 32 本バースト (溢れ応答 + 即時 drop 混在)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_under_saturation_with_overflow_leaks_no_permits() {
    const BURST: usize = 32;
    // 実行中 4 + 待ち行列 4 で飽和させ、残り 24 本は 429/503 の溢れ応答になる。
    let barrier = Arc::new(Barrier::default());
    let (state, app) = app_with(barrier.clone(), 4);

    // 実行中スロットを 1 本ずつ埋める (max_queue = 4 を先に溢れさせない)。
    let mut accepted = Vec::new();
    for i in 0..ACTIVE {
        let route = if i % 2 == 0 { Route::AnthropicMessages } else { Route::OpenAiChat };
        accepted.push(spawn_send(app.clone(), route, false, HOLD_TOKENS));
        wait_in_flight(&state, i + 1).await;
    }
    barrier.arm();
    wait_entered(&barrier).await;

    // 待ち行列 (4 本) を埋める。
    for i in 0..4 {
        let route = if i % 2 == 0 { Route::OllamaChat } else { Route::OpenAiCompletions };
        accepted.push(spawn_send(app.clone(), route, false, 8));
    }
    wait_pending(&state, 4).await;

    // 残り 24 本を同時に投げる — すべて溢れ応答 (429/503) で即座に返る。
    let mut overflow = Vec::new();
    for i in 0..(BURST - ACTIVE - 4) {
        let route = match i % 3 {
            0 => Route::OpenAiChat,
            1 => Route::AnthropicMessages,
            _ => Route::OllamaChat,
        };
        overflow.push(spawn_send(app.clone(), route, false, 4));
    }
    for h in overflow {
        let reply = h.await.unwrap();
        assert!(
            matches!(
                reply.status,
                StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
            ),
            "飽和中の追加要求が溢れ応答でない: {} body={:?}",
            reply.status,
            String::from_utf8_lossy(&reply.body)
        );
    }
    // 溢れ応答はキューもスロットも消費しない。
    assert_eq!(state.scheduler.in_flight(), ACTIVE);
    assert_eq!(state.scheduler.pending(), 4);

    // 受理済み 8 本の半分を即時キャンセルする (実行中 2 + 待ち 2)。
    let mut survivors = Vec::new();
    for (i, h) in accepted.into_iter().enumerate() {
        if i % 2 == 0 {
            h.abort();
            let _ = h.await;
        } else {
            survivors.push(h);
        }
    }

    barrier.release();
    for h in survivors {
        let reply = h.await.unwrap();
        assert_ok("飽和バースト生存分", &reply);
    }
    wait_idle(&state).await;
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が漏れている");
    assert_eq!(state.scheduler.pending(), 0, "pending が漏れている");
    assert_eq!(slot_busy(&state), 0, "busy スロットが漏れている");
    assert_eq!(state.scheduler.stats().aborted_error, 0, "バーストで内部エラーが出ている");

    // 許可が戻っている: 4 本が順に 200 で完走する。
    for route in [Route::AnthropicMessages, Route::OpenAiChat, Route::OllamaChat, Route::OpenAiCompletions] {
        let reply = send(&app, route, false, 4).await;
        assert_ok("飽和バースト後の回復", &reply);
    }
    assert_streams_ok(&app, "飽和バースト後").await;
    wait_idle(&state).await;
    assert_eq!(slot_busy(&state), 0, "回復後に busy スロットが残っている");
}
