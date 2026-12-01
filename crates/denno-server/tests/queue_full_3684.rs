//! task 3684: 待ち行列が満杯のときの 3 API スタイルの溢れ応答と回復。
//!
//! P2534 は in-process (`Router::oneshot`) で `max_queue` = 1 / 2 / 4 の飽和を
//! 固定したが、覆っていなかったのは:
//!
//! - **実 TCP ソケット**越しの溢れ応答 (ハングしないこと・応答時間)。
//! - **全 5 経路** (Anthropic `/v1/messages`、OpenAI `/v1/chat/completions` と
//!   `/v1/completions`、Ollama `/api/chat` と `/api/generate`) をストリーミング /
//!   非ストリーミングの両方で同時に飽和させること。
//! - 飽和 → 解放 → 正常応答のサイクルを **20 回** 繰り返したときに
//!   `in_flight` / `pending` / KV スロット / 予約トークンが漏れないこと。
//!
//! 飽和を決定的にするため、モデルの `forward` を「decode 1 トークンのときだけ
//! ゲートで止める」形にする。テストは
//!
//! 1. 4 本 (= [`Scheduler::max_active_sessions`] の上限。この値はコンパイル時
//!    定数で、サーバがサポートする最小の同時実行上限) を非ストリーミングで
//!    流し、`in_flight == 4` になるまで待つ。
//! 2. ゲートを閉じ、ワーカーが次の decode forward で止まったことを確認する。
//!    以降ワーカーはジョブを pull しない。
//! 3. キュー (`max_queue = 1`、サーバがサポートする最小値) を 1 本で埋める。
//! 4. 全 5 経路 × ストリーミング / 非ストリーミングの溢れ要求を送り、
//!    ステータス・封筒・`Retry-After`・応答時間 (< 5 秒) を検証する。
//! 5. ゲートを開いて受理済みを完走させ、会計 / KV / 予約が 0 に戻り、
//!    全 5 経路の通常要求が 200 で返ることを検証する。
//!
//! GPU・実モデル不要 (ダミーモデル / ダミートークナイザ、実 TCP ソケット)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, QUEUE_RETRY_AFTER_SECS};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

/// 飽和 → 解放 → 回復の繰り返し回数。
const CYCLES: usize = 20;

/// サーバがサポートする最小の待ち行列長。
const MAX_QUEUE: usize = 1;

/// 実行中として保持する生成長 (ctx 4096 に収まる)。
const HOLD_TOKENS: usize = 600;

/// 1 forward あたりの sleep。保持中の生成が「待つ前に完走してしまう」のを防ぎ、
/// 解放後の drain も短く保つ (600 × 100µs ≈ 60ms / 本)。
const FORWARD_DELAY: Duration = Duration::from_micros(100);

/// ダミーモデルのコンテキスト長。600 トークンの生成に足りる長さ。
const HOLD_CONTEXT: usize = 4096;

/// 溢れ応答の上限 (ハング検出。ホスト速度に依存させない)。
const OVERFLOW_BUDGET: Duration = Duration::from_secs(5);

/// 1 ソケットの読み書きの上限 (正常系の待ち)。
const IO_TIMEOUT: Duration = Duration::from_secs(30);

const CANONICAL: &str = "denno-test";

// ---------------------------------------------------------------------------
// decode を止めるゲート
// ---------------------------------------------------------------------------

/// `forward` が decode 1 トークンのときだけ閉じられるゲート。
///
/// `entered` は「ゲートで止まった forward の数」。テストはこれが 1 以上に
/// なったことを見て「ワーカーはジョブを pull できない」状態を確定させる。
#[derive(Default)]
struct Hold {
    closed: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
}

impl Hold {
    /// ゲートを開閉する。開くときは待っている forward を全て起こす。
    fn set(&self, closed: bool) {
        let mut c = self.closed.lock().unwrap();
        *c = closed;
        if !closed {
            self.cv.notify_all();
        }
    }

    /// 閉じていれば開くまで待つ (decode の forward からのみ呼ぶ)。
    fn wait_if_closed(&self) {
        let mut c = self.closed.lock().unwrap();
        if !*c {
            return;
        }
        self.entered.fetch_add(1, Ordering::SeqCst);
        while *c {
            c = self.cv.wait(c).unwrap();
        }
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }
}

/// decode (1 トークン) の forward だけゲートで止めるダミーモデル。
///
/// prefill は複数トークンの 1 forward なのでゲートを通らない — 4 本が
/// すべて admit されてから decode で止まる、という順序を保証する。
struct HeldModel {
    hold: Arc<Hold>,
    ctx: usize,
}

impl Model for HeldModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        // EOS を出さない (max_tokens でだけ止まる = 保持時間を支配できる)。
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if tokens.len() == 1 {
            self.hold.wait_if_closed();
        }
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

fn test_app(hold: Arc<Hold>) -> Arc<AppState> {
    let model = Box::new(HeldModel {
        hold,
        ctx: HOLD_CONTEXT,
    });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), MAX_QUEUE);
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

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app: Router = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 経路 (3 API スタイルの全推論経路)
// ---------------------------------------------------------------------------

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

    /// 実行中として保持する要求 (非ストリーミング・長い生成)。
    fn held_body(self) -> Vec<u8> {
        // prefill が 1 forward で済むよう、必ず複数トークンのプロンプトにする
        // (1 トークンだと prefill がゲートに当たり、admit の順序が崩れる)。
        let prompt = "t0 t1 t2 t3 t4 t5 t6 t7";
        let v = match self {
            Route::AnthropicMessages => json!({
                "model": CANONICAL,
                "max_tokens": HOLD_TOKENS,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": prompt}],
            }),
            Route::OpenAiChat => json!({
                "model": CANONICAL,
                "max_tokens": HOLD_TOKENS,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": prompt}],
            }),
            Route::OpenAiCompletions => json!({
                "model": CANONICAL,
                "prompt": prompt,
                "max_tokens": HOLD_TOKENS,
                "temperature": 0.0,
                "stream": false,
            }),
            Route::OllamaChat => json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.0, "num_predict": HOLD_TOKENS},
            }),
            Route::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": prompt,
                "stream": false,
                "options": {"temperature": 0.0, "num_predict": HOLD_TOKENS},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }

    /// 溢れさせる要求のボディ (受理されないので生成長は最小)。
    fn overflow_body(self, stream: bool) -> Vec<u8> {
        let v = match self {
            Route::AnthropicMessages => json!({
                "model": CANONICAL,
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Route::OpenAiChat => json!({
                "model": CANONICAL,
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Route::OpenAiCompletions => json!({
                "model": CANONICAL,
                "prompt": "t0",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": stream,
            }),
            Route::OllamaChat => json!({
                "model": CANONICAL,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": 8},
            }),
            Route::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": "t0",
                "stream": stream,
                "options": {"temperature": 0.0, "num_predict": 8},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }

    /// 健常性確認用の非ストリーミング要求 (8 トークンで完走)。
    fn plain_body(self) -> Vec<u8> {
        self.overflow_body(false)
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (実ソケット)
// ---------------------------------------------------------------------------

struct RawResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
    elapsed: Duration,
}

impl RawResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない ({e}): {:?}", self.body))
    }
}

async fn post(addr: std::net::SocketAddr, path: &str, body: &[u8]) -> RawResponse {
    let t0 = Instant::now();
    let mut s = TcpStream::connect(addr).await.expect("TCP connect");
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = Vec::new();
    timeout(IO_TIMEOUT, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{path}: 応答が {IO_TIMEOUT:?} 以内に読み切れない"))
        .unwrap();
    let elapsed = t0.elapsed();

    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text.as_str(), ""));
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("{path}: ステータス行が不正: {status_line:?}"));
    let headers = lines
        .filter_map(|l| {
            l.split_once(':')
                .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        })
        .collect();
    RawResponse {
        status,
        headers,
        body: body.to_string(),
        elapsed,
    }
}

/// 状態 `pred` が真になるまで待つ (期限付き)。
async fn wait_until<F: Fn() -> bool>(what: &str, limit: Duration, pred: F) {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: {limit:?} 以内に条件が満たされない");
}

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

async fn wait_idle(state: &AppState, what: &str) {
    wait_until(what, Duration::from_secs(10), || {
        state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0
    })
    .await;
}

// ---------------------------------------------------------------------------
// 検証
// ---------------------------------------------------------------------------

/// 溢れ応答が「その API スタイルの封筒 + 明確なステータス + Retry-After +
/// 5 秒未満」であることを検証する。
fn assert_overflow(route: Route, stream: bool, resp: &RawResponse) {
    let ctx = format!("{} (stream = {stream})", route.label());
    assert!(
        resp.elapsed < OVERFLOW_BUDGET,
        "{ctx}: 溢れ応答に {:?} かかった (上限 {OVERFLOW_BUDGET:?})",
        resp.elapsed
    );
    let v = resp.json();
    match route.style() {
        Style::Anthropic => {
            assert_eq!(resp.status, 503, "{ctx}: body = {v}");
            assert_eq!(v["type"], "error", "{ctx}: body = {v}");
            assert_eq!(v["error"]["type"], "overloaded_error", "{ctx}: body = {v}");
            let msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.contains("queue is full"),
                "{ctx}: 本文がキュー満杯を説明していない: {v}"
            );
        }
        Style::OpenAi => {
            assert_eq!(resp.status, 429, "{ctx}: body = {v}");
            assert_eq!(
                v["error"]["type"], "rate_limit_exceeded",
                "{ctx}: body = {v}"
            );
            let msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.contains("queue is full"),
                "{ctx}: 本文がキュー満杯を説明していない: {v}"
            );
        }
        Style::Ollama => {
            assert_eq!(resp.status, 503, "{ctx}: body = {v}");
            let msg = v["error"]
                .as_str()
                .unwrap_or_else(|| panic!("{ctx}: Ollama の本文が文字列でない: {v}"));
            assert!(
                msg.contains("queue is full"),
                "{ctx}: 本文がキュー満杯を説明していない: {v}"
            );
        }
    }
    // コードが Retry-After を設定している経路はすべて 1 秒を返す契約。
    let retry = resp
        .header("retry-after")
        .unwrap_or_else(|| panic!("{ctx}: Retry-After が無い"));
    assert_eq!(
        retry.parse::<u64>().unwrap(),
        QUEUE_RETRY_AFTER_SECS,
        "{ctx}: Retry-After = {retry}"
    );
}

/// 正常応答 (200 + そのスタイルの成功 JSON) を検証する。
fn assert_ok(route: Route, ctx: &str, resp: &RawResponse) {
    assert_eq!(
        resp.status,
        200,
        "{} {ctx}: body = {:?}",
        route.label(),
        resp.body
    );
    let v = resp.json();
    assert!(
        v.get("error").is_none(),
        "{} {ctx}: 正常応答に error が付いた: {v}",
        route.label()
    );
}

/// サイクル 1 回分。`cycle` はメッセージ用。
async fn run_cycle(state: &Arc<AppState>, addr: std::net::SocketAddr, hold: &Hold, cycle: usize) {
    let active = Scheduler::max_active_sessions();
    assert_eq!(active, 4, "同時実行上限の契約が変わっている");

    // 1) 上限まで実行中にする (ゲートは開いたまま = 生成は進む)。
    // 待ち行列長は 1 なので、4 本を一度に投げると溢れて in_flight が 4 に
    // ならない。1 本ずつ「admit された」ことを確認してから次を送る。
    let mut held = Vec::with_capacity(active);
    for (i, route) in ROUTES.iter().take(active).copied().enumerate() {
        held.push(tokio::spawn(async move {
            (route, post(addr, route.path(), &route.held_body()).await)
        }));
        wait_until(
            &format!("cycle {cycle}: in_flight == {}", i + 1),
            Duration::from_secs(10),
            || state.scheduler.in_flight() == i + 1 && state.scheduler.pending() == 0,
        )
        .await;
    }
    wait_until(
        &format!("cycle {cycle}: in_flight == {active}"),
        Duration::from_secs(10),
        || state.scheduler.in_flight() == active && state.scheduler.pending() == 0,
    )
    .await;

    // 2) 次の decode forward でワーカーを止める (以降 pull しない)。
    hold.set(true);
    wait_until(
        &format!("cycle {cycle}: ワーカーがゲートで止まる"),
        Duration::from_secs(10),
        || hold.entered() >= 1,
    )
    .await;

    // 3) 待ち行列 (最小値 = 1) を埋める。
    let queued_route = *ROUTES.last().unwrap();
    let queued =
        tokio::spawn(
            async move { post(addr, queued_route.path(), &queued_route.plain_body()).await },
        );
    wait_until(
        &format!("cycle {cycle}: pending == {MAX_QUEUE}"),
        Duration::from_secs(10),
        || state.scheduler.pending() == MAX_QUEUE,
    )
    .await;
    assert_eq!(state.scheduler.in_flight(), active, "cycle {cycle}");

    // 4) 全経路 × ストリーミング / 非ストリーミングの溢れ要求。
    for route in ROUTES {
        for stream in [false, true] {
            let resp = post(addr, route.path(), &route.overflow_body(stream)).await;
            assert_overflow(route, stream, &resp);
        }
    }
    // 溢れ応答はキューもスロットも消費しない。
    assert_eq!(
        state.scheduler.in_flight(),
        active,
        "cycle {cycle}: 溢れで in_flight が動いた"
    );
    assert_eq!(
        state.scheduler.pending(),
        MAX_QUEUE,
        "cycle {cycle}: 溢れで pending が動いた"
    );

    // 5) 解放して受理済みを完走させる。
    hold.set(false);
    for h in held {
        let (route, resp) = h.await.expect("保持した要求のタスクが落ちた");
        assert_ok(route, &format!("cycle {cycle} 保持"), &resp);
    }
    let resp = queued.await.expect("待ち行列の要求のタスクが落ちた");
    assert_ok(queued_route, &format!("cycle {cycle} 待ち行列"), &resp);

    // 6) 会計と KV がアイドルへ戻る (漏れなし)。
    wait_idle(state, &format!("cycle {cycle}: 解放後の idle")).await;
    assert_eq!(state.scheduler.in_flight(), 0, "cycle {cycle}");
    assert_eq!(state.scheduler.pending(), 0, "cycle {cycle}");
    assert_eq!(
        slot_busy(state),
        0,
        "cycle {cycle}: KV スロットが漏れている"
    );
    assert_eq!(
        slot_reserved(state),
        0,
        "cycle {cycle}: KV 予約が漏れている"
    );

    // 7) 全 5 経路が通常どおり 200 で返る。
    for route in ROUTES {
        let resp = post(addr, route.path(), &route.plain_body()).await;
        assert_ok(route, &format!("cycle {cycle} 回復"), &resp);
    }
    wait_idle(state, &format!("cycle {cycle}: 回復後の idle")).await;
    assert_eq!(
        slot_busy(state),
        0,
        "cycle {cycle}: 回復後にスロットが busy"
    );

    // 計数: 1 サイクルで完了するのは「保持 4 + 待ち 1 + 回復 5」= 10 本。
    // 溢れは QueueFull なので completed にも aborted にも数えない。
    let st = state.scheduler.stats();
    assert_eq!(
        st.completed,
        10 * (cycle + 1),
        "cycle {cycle}: completed = {st:?}"
    );
    assert_eq!(st.aborted_error, 0, "cycle {cycle}: aborted_error = {st:?}");
    assert_eq!(
        st.aborted_timeout, 0,
        "cycle {cycle}: aborted_timeout = {st:?}"
    );
    assert_eq!(
        st.aborted_disconnected, 0,
        "cycle {cycle}: aborted_disconnected = {st:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_full_overflow_is_clear_and_recovers_20_times() {
    let hold = Arc::new(Hold::default());
    let state = test_app(hold.clone());
    let addr = serve(state.clone()).await;

    wait_idle(&state, "基点").await;
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);

    for cycle in 0..CYCLES {
        run_cycle(&state, addr, &hold, cycle).await;
    }
}

/// `Retry-After` の契約値 (全経路で同じ 1 秒)。
#[test]
fn retry_after_contract_is_one_second() {
    assert_eq!(QUEUE_RETRY_AFTER_SECS, 1);
}
