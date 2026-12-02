//! task 3839: クライアント切断でスロット / キュー会計が解放され、生成が止まる。
//!
//! 対象は denno-server の 5 つの生成経路 (Anthropic messages / OpenAI chat /
//! OpenAI completions / Ollama chat / Ollama generate) × stream / 非 stream。
//! 各経路で次の 3 つの切断時点を実ソケット (loopback) で踏む:
//!
//! 1. 最初のトークンより前 (ジョブが pull され in_flight == 1 になった直後) に切断
//! 2. ストリーム途中 (2 イベント読んでから切断)
//! 3. 待ち行列中 (全 KV スロットが埋まっている間に受付だけされて pending に居る) 切断
//!
//! 各切断の後に検証する不変条件:
//!
//! - 10 秒以内に `in_flight == 0` / `pending == 0` / `slot_busy_count() == 0` /
//!   `slot_reserved_total() == 0` に戻る (スロット・キューの会計が漏れない)
//! - idle 復帰後に forward 回数が増えない (打ち切った生成が走り続けない)
//! - 打ち切りは `aborted_disconnected` に 1 本ずつ数えられ、`completed` は
//!   正常に終わったリクエストだけ、`aborted_error` / `aborted_timeout` は 0
//! - 後続の通常リクエストが 200 で完了する (ワーカーが詰まらない)
//!
//! 加えて、切断されたリクエストと**同時に**走らせた無関係な短いリクエストの
//! 出力テキストが、単独実行時と完全一致することを確認する (バッチ構成が
//! 他リクエストの数値に影響しないという engine の契約を切断下でも固定する)。
//!
//! GPU・実モデル・外部ネットワーク不要 (ダミーモデル + 127.0.0.1 の実 TCP)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

/// 切断しなければ完了しない生成長 (ctx 256 にクランプされる)。
const LONG_TOKENS: usize = 400;

/// 1 forward あたりの sleep。256 token で ~1.3s なので、切断しなければ
/// テスト中に完了してしまうことはない。
const DELAY_MS: u64 = 5;

/// 短い比較用リクエストの生成長。
const SHORT_TOKENS: usize = 16;

/// 後始末 (idle 復帰) を待つ上限。
const RECLAIM_TIMEOUT: Duration = Duration::from_secs(10);

/// 後続リクエストの完了を待つ上限。
const HEALTH_TIMEOUT: Duration = Duration::from_secs(20);

/// EOS を出さず forward ごとに sleep するモデル (既存の切断テストと同系)。
/// forward 回数を数え、打ち切り後に生成が続いていないことを観測できる。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
    forwards: Arc<AtomicUsize>,
    /// prompt (tokens.len() > 1) の forward = prefill の回数。
    prefills: Arc<AtomicUsize>,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.forwards.fetch_add(1, Ordering::SeqCst);
        if tokens.len() > 1 {
            self.prefills.fetch_add(1, Ordering::SeqCst);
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

fn test_app() -> (Arc<AppState>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let forwards = Arc::new(AtomicUsize::new(0));
    let prefills = Arc::new(AtomicUsize::new(0));
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(DELAY_MS),
        ctx: 256,
        forwards: forwards.clone(),
        prefills: prefills.clone(),
    });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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
    (state, forwards, prefills)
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
// 経路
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

    /// ストリームのイベント区切り (SSE は空行、NDJSON は改行)。
    fn event_delim(self) -> &'static str {
        match self.style() {
            Style::Anthropic | Style::OpenAi => "\n\n",
            Style::Ollama => "\n",
        }
    }

    fn body(self, max_tokens: usize, stream: bool) -> Vec<u8> {
        let v = match self {
            Route::AnthropicMessages => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
            }),
            Route::OpenAiChat => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
            }),
            Route::OpenAiCompletions => json!({
                "model": "denno-test",
                "prompt": "t0 t1 t2 t3",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
            }),
            Route::OllamaChat => json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
            Route::OllamaGenerate => json!({
                "model": "denno-test",
                "prompt": "t0 t1 t2 t3",
                "stream": stream,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント
// ---------------------------------------------------------------------------

async fn post_raw(addr: std::net::SocketAddr, path: &str, body: &[u8]) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body).await.unwrap();
    s.flush().await.unwrap();
    s
}

fn body_region(buf: &str) -> &str {
    buf.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("")
}

/// イベントが `want` 個そろうまで読む (期限内に届かなければ false)。
async fn read_events(
    stream: &mut TcpStream,
    buf: &mut String,
    delim: &str,
    want: usize,
    secs: u64,
) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 8192];
    while body_region(buf).matches(delim).count() < want {
        let remain = deadline.saturating_duration_since(Instant::now());
        if remain.is_zero() {
            return false;
        }
        match timeout(remain, stream.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => return false,
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }
    true
}

async fn wait_until<F: Fn() -> bool>(what: &str, limit: Duration, pred: F) {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!("{what}: {limit:?} 以内に条件が満たされない");
}

async fn wait_idle(state: &AppState, what: &str) {
    let deadline = Instant::now() + RECLAIM_TIMEOUT;
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "{what}: 会計が {RECLAIM_TIMEOUT:?} 以内に 0 に戻らない (in_flight = {} / pending = {})",
        state.scheduler.in_flight(),
        state.scheduler.pending()
    );
}

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

/// idle 復帰後に生成が続いていないこと (forward 回数が増えない)。
async fn assert_generation_stopped(forwards: &AtomicUsize, ctx: &str) {
    let at_rest = forwards.load(Ordering::SeqCst);
    sleep(Duration::from_millis(150)).await;
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        at_rest,
        "{ctx}: idle 復帰後も forward が増えている (生成が走り続けている)"
    );
}

/// スロット / キュー会計が完全に idle であること。
fn assert_idle_counters(state: &AppState, ctx: &str) {
    assert_eq!(state.scheduler.in_flight(), 0, "{ctx}: in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "{ctx}: pending が残る");
    assert_eq!(slot_busy(state), 0, "{ctx}: KV スロットが busy のまま");
    assert_eq!(slot_reserved(state), 0, "{ctx}: KV 予約トークンが残る");
}

/// 後続の非ストリーム要求が 200 で完了すること (ワーカーが詰まっていない)。
async fn followup_ok(addr: std::net::SocketAddr, route: Route, ctx: &str) {
    let mut s = post_raw(addr, route.path(), &route.body(8, false)).await;
    let mut buf = Vec::new();
    timeout(HEALTH_TIMEOUT, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{} {ctx}: 後続要求が返らない", route.label()))
        .unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{} {ctx}: 後続要求が 200 でない: {text}",
        route.label()
    );
    let v: Value = serde_json::from_str(body_region(&text))
        .unwrap_or_else(|e| panic!("{} {ctx}: 後続応答が JSON でない ({e}): {text}", route.label()));
    assert!(
        v.get("error").is_none(),
        "{} {ctx}: 後続応答に error が付いた: {text}",
        route.label()
    );
}

/// スケジューラ直叩きの短い非ストリーム生成 (比較用)。出力テキストを返す。
async fn short_generation(scheduler: &Scheduler, max_tokens: usize) -> String {
    let rx = scheduler
        .submit_chat(
            None,
            vec![ChatMessage { role: "user".into(), content: "t0 t1".into() }],
            GenParams { max_tokens, temperature: Some(0.0), ..Default::default() },
            None,
            None,
            None,
        )
        .unwrap();
    let out = timeout(HEALTH_TIMEOUT, rx)
        .await
        .expect("短いリクエストが完了しない")
        .expect("scheduler が応答を落とした")
        .expect("短いリクエストが失敗した");
    out.text
}

// ---------------------------------------------------------------------------
// シナリオ 1: 最初のトークンより前の切断 (stream / 非 stream)
// ---------------------------------------------------------------------------

async fn before_first_token(state: &AppState, addr: std::net::SocketAddr, route: Route, stream: bool) {
    let ctx = format!(
        "{} before-first-token ({})",
        route.label(),
        if stream { "stream" } else { "nonstream" }
    );
    let before = state.scheduler.stats();

    let s = post_raw(addr, route.path(), &route.body(LONG_TOKENS, stream)).await;
    // 応答を 1 バイトも読まずに、ジョブが pull された (in_flight == 1) のを待って切断。
    wait_until(&format!("{ctx}: in_flight"), Duration::from_secs(5), || {
        state.scheduler.in_flight() == 1
    })
    .await;
    drop(s);

    wait_idle(state, &ctx).await;
    assert_idle_counters(state, &ctx);
    let after = state.scheduler.stats();
    assert_eq!(
        after.aborted_disconnected,
        before.aborted_disconnected + 1,
        "{ctx}: aborted_disconnected が 1 本増えていない: {after:?}"
    );
    assert_eq!(
        after.aborted_error, before.aborted_error,
        "{ctx}: aborted_error が増えた: {after:?}"
    );
    assert_eq!(
        after.aborted_timeout, before.aborted_timeout,
        "{ctx}: aborted_timeout が増えた: {after:?}"
    );
    assert_eq!(
        after.completed, before.completed,
        "{ctx}: 切断が completed に数えられた: {after:?}"
    );
    followup_ok(addr, route, &ctx).await;
}

// ---------------------------------------------------------------------------
// シナリオ 2: ストリーム途中の切断
// ---------------------------------------------------------------------------

async fn mid_stream(state: &AppState, addr: std::net::SocketAddr, route: Route) {
    let ctx = format!("{} mid-stream", route.label());
    let before = state.scheduler.stats();

    let mut s = post_raw(addr, route.path(), &route.body(LONG_TOKENS, true)).await;
    let mut buf = String::new();
    assert!(
        read_events(&mut s, &mut buf, route.event_delim(), 2, 10).await,
        "{ctx}: 最初のイベントが届かない: {buf}"
    );
    wait_until(&format!("{ctx}: in_flight"), Duration::from_secs(5), || {
        state.scheduler.in_flight() == 1
    })
    .await;
    drop(s);

    wait_idle(state, &ctx).await;
    assert_idle_counters(state, &ctx);
    let after = state.scheduler.stats();
    assert_eq!(
        after.aborted_disconnected,
        before.aborted_disconnected + 1,
        "{ctx}: aborted_disconnected が 1 本増えていない: {after:?}"
    );
    assert_eq!(
        after.completed, before.completed,
        "{ctx}: 切断が completed に数えられた: {after:?}"
    );
    followup_ok(addr, route, &ctx).await;
}

// ---------------------------------------------------------------------------
// シナリオ 3: 待ち行列中 (pull 前) の切断
// ---------------------------------------------------------------------------

async fn queued_wait(state: &AppState, addr: std::net::SocketAddr, route: Route, stream: bool) {
    let ctx = format!(
        "{} queued-wait ({})",
        route.label(),
        if stream { "stream" } else { "nonstream" }
    );
    let before = state.scheduler.stats();

    // 全 KV スロットを長いストリームで埋める (worker が pull 済み = in_flight)。
    let mut fillers = Vec::new();
    for i in 0..Scheduler::max_active_sessions() {
        let mut s = post_raw(addr, route.path(), &route.body(LONG_TOKENS, true)).await;
        let mut buf = String::new();
        assert!(
            read_events(&mut s, &mut buf, route.event_delim(), 1, 10).await,
            "{ctx}: filler {i} の最初のイベントが届かない: {buf}"
        );
        fillers.push(s);
    }
    wait_until(
        &format!("{ctx}: 全スロット稼働"),
        Duration::from_secs(5),
        || state.scheduler.in_flight() == Scheduler::max_active_sessions(),
    )
    .await;

    // 対象リクエストは受付だけされて待ち行列に残る。
    let target = post_raw(addr, route.path(), &route.body(LONG_TOKENS, stream)).await;
    wait_until(&format!("{ctx}: pending"), Duration::from_secs(5), || {
        state.scheduler.pending() == 1
    })
    .await;
    assert_eq!(state.scheduler.in_flight(), Scheduler::max_active_sessions(), "{ctx}: 対象が pull されてしまった");

    // 待ち行列中のクライアントだけ切断する (ジョブはまだキューに残る)。
    drop(target);
    sleep(Duration::from_millis(100)).await;

    // スロットを解放して、worker が切断済みジョブを pull するまで進める。
    drop(fillers);

    wait_idle(state, &ctx).await;
    assert_idle_counters(state, &ctx);
    let after = state.scheduler.stats();
    assert_eq!(
        after.aborted_disconnected,
        before.aborted_disconnected + Scheduler::max_active_sessions() + 1,
        "{ctx}: 切断 {} 本 + 待ち 1 本が aborted_disconnected に数えられていない: {after:?}",
        Scheduler::max_active_sessions()
    );
    assert_eq!(
        after.completed, before.completed,
        "{ctx}: 切断が completed に数えられた: {after:?}"
    );
    followup_ok(addr, route, &ctx).await;
}

// ---------------------------------------------------------------------------
// シナリオ 4: 切断と同時に走る無関係なリクエストの出力一致
// ---------------------------------------------------------------------------

async fn concurrent_request_matches_baseline(
    state: &AppState,
    addr: std::net::SocketAddr,
    route: Route,
) {
    let ctx = format!("{} concurrent", route.label());

    // 単独実行時の出力 (基準)。
    let baseline = short_generation(&state.scheduler, SHORT_TOKENS).await;
    assert!(!baseline.is_empty(), "{ctx}: 基準出力が空");

    // 長いストリームを走らせ、その最中に同じ短いリクエストを出す。
    let mut long = post_raw(addr, route.path(), &route.body(LONG_TOKENS, true)).await;
    let mut buf = String::new();
    assert!(
        read_events(&mut long, &mut buf, route.event_delim(), 1, 10).await,
        "{ctx}: 長いストリームの最初のイベントが届かない: {buf}"
    );

    let concurrent = short_generation(&state.scheduler, SHORT_TOKENS).await;
    assert_eq!(
        concurrent, baseline,
        "{ctx}: 切断されるリクエストと並走した短いリクエストの出力が単独実行と一致しない"
    );

    // 長いストリームを途中で切って後始末。
    drop(long);
    wait_idle(state, &ctx).await;
    assert_idle_counters(state, &ctx);
}

// ---------------------------------------------------------------------------
// 経路ごとの行列
// ---------------------------------------------------------------------------

async fn run_route(route: Route) {
    let (state, forwards, _prefills) = test_app();
    let addr = serve(state.clone()).await;

    wait_idle(&state, &format!("{} 基点", route.label())).await;
    assert_idle_counters(&state, &format!("{} 基点", route.label()));

    for stream in [true, false] {
        before_first_token(&state, addr, route, stream).await;
        assert_generation_stopped(
            &forwards,
            &format!("{} before-first-token", route.label()),
        )
        .await;
    }

    mid_stream(&state, addr, route).await;
    assert_generation_stopped(&forwards, &format!("{} mid-stream", route.label())).await;

    for stream in [true, false] {
        queued_wait(&state, addr, route, stream).await;
        assert_generation_stopped(&forwards, &format!("{} queued-wait", route.label())).await;
    }

    concurrent_request_matches_baseline(&state, addr, route).await;
    assert_generation_stopped(&forwards, &format!("{} concurrent", route.label())).await;
}

#[tokio::test]
async fn anthropic_messages_disconnect_frees_slot_and_stops_generation() {
    run_route(Route::AnthropicMessages).await;
}

#[tokio::test]
async fn openai_chat_disconnect_frees_slot_and_stops_generation() {
    run_route(Route::OpenAiChat).await;
}

#[tokio::test]
async fn openai_completions_disconnect_frees_slot_and_stops_generation() {
    run_route(Route::OpenAiCompletions).await;
}

#[tokio::test]
async fn ollama_chat_disconnect_frees_slot_and_stops_generation() {
    run_route(Route::OllamaChat).await;
}

#[tokio::test]
async fn ollama_generate_disconnect_frees_slot_and_stops_generation() {
    run_route(Route::OllamaGenerate).await;
}

// ---------------------------------------------------------------------------
// 回帰: 待ち行列中の OpenAI ストリーム切断は prefill 前に打ち切られる
// ---------------------------------------------------------------------------

/// task 3839 の修正 (openai.rs の転送タスクが応答ボディの drop を観測する) を
/// 固定する。修正前は転送タスクが `raw_rx.recv()` で待ったまま `raw_rx` を
/// 握り続け、スケジューラの `raw.is_closed()` が false だったため、切断済み
/// クライアントのジョブが pull 時に prefill を 1 回走らせていた。
///
/// `/v1/messages` と Ollama は受信側の drop を直接観測するので prefill しない。
/// OpenAI の 2 ストリーム経路も同じになることを prefill 回数で確認する。
#[tokio::test]
async fn queued_openai_stream_disconnect_skips_prefill() {
    for route in [Route::OpenAiChat, Route::OpenAiCompletions] {
        let ctx = format!("{} queued-skip-prefill", route.label());
        let (state, _forwards, prefills) = test_app();
        let addr = serve(state.clone()).await;

        // 4 スロットを長い非ストリーム (Job::Chat) で埋める。
        let mut fillers = Vec::new();
        for _ in 0..Scheduler::max_active_sessions() {
            let rx = state
                .scheduler
                .submit_chat(
                    None,
                    vec![ChatMessage { role: "user".into(), content: "t0 t1 t2 t3".into() }],
                    GenParams { max_tokens: LONG_TOKENS, temperature: Some(0.0), ..Default::default() },
                    None,
                    None,
                    None,
                )
                .unwrap();
            fillers.push(rx);
        }
        wait_until(&format!("{ctx}: filler の prefill"), Duration::from_secs(10), || {
            prefills.load(Ordering::SeqCst) == Scheduler::max_active_sessions()
        })
        .await;
        let baseline = prefills.load(Ordering::SeqCst);

        // 対象は待ち行列に入るだけ。ソケットを落としてから、スロットを解放する。
        let target = post_raw(addr, route.path(), &route.body(LONG_TOKENS, true)).await;
        wait_until(&format!("{ctx}: pending"), Duration::from_secs(5), || {
            state.scheduler.pending() == 1
        })
        .await;
        drop(target);
        // SSE の keep-alive (2 秒間隔) の書き込み失敗で応答ボディが落ちるのを待つ。
        sleep(Duration::from_millis(2500)).await;
        drop(fillers);

        wait_idle(&state, &ctx).await;
        assert_idle_counters(&state, &ctx);
        assert_eq!(
            prefills.load(Ordering::SeqCst),
            baseline,
            "{ctx}: 切断済みクライアントのジョブが prefill を走らせた"
        );
        let st = state.scheduler.stats();
        assert_eq!(
            st.aborted_disconnected,
            Scheduler::max_active_sessions() + 1,
            "{ctx}: 切断が aborted_disconnected に数えられていない: {st:?}"
        );
    }
}
