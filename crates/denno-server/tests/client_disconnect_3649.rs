//! task 3649: クライアントが途中で消える推論ストリームの行列。
//!
//! P3589 は「壊れたボディ」を 6 経路 × 17 ケースで固定したが、テストされて
//! いなかったのは **接続そのものが消える** ケース:
//!
//! - ストリーム (Anthropic / OpenAI は SSE、Ollama は NDJSON) を開き、数イベント
//!   読んでからソケットを drop する (mid-stream)。
//! - 最初の 1 バイトも読まずにキャンセルする (cancel-before-first-byte)。
//! - それぞれを 3 API スタイルの全ストリーミング経路で 50 回ずつ繰り返す。
//!
//! 生成が走り続ける・スロット / 待ち行列が解放されない・接続数が戻らない、と
//! いった漏れは長いサービングでしか表面化しないため、各バッチの後に
//!
//! 1. 通常 (非ストリーム) リクエストが 10 秒以内に 200 で返ること、
//! 2. `in_flight` / `pending` / `slot_busy_count` / `slot_reserved_total` が
//!    アイドル値 (0) に戻っていること、
//! 3. 打ち切られた Run が以後 forward を 1 回も増やさないこと、
//! 4. 打ち切りが `aborted_disconnected` に数えられ、`completed` / `aborted_error`
//!    に混ざっていないこと、
//!
//! を検証する。GPU・実モデル不要 (ダミーモデル、実 TCP ソケット)。
//!
//! 期待値は現行実装の契約 (tests/client_disconnect_reclaim_3041.rs と同じ
//! `Run::client_gone` / `abort_disconnected` / ステップ境界スイープ) に合わせて
//! ある。もしこの行列がハング・漏れ・計数の取り違えを返したら、製品コードの
//! 修正対象になる (task 3649 の手順 4)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

/// 1 経路・1 シナリオあたりの繰り返し回数。
const REPEATS: usize = 50;

/// 切断しなければ完了しない生成長 (ctx 256 に収まる)。
const LONG_TOKENS: usize = 400;

/// 1 forward あたりの sleep。切断しなければ ~1.2s かかる長さにする
/// (切断検知が遅れてもバッチが長引かない程度に小さく、完了してしまうほど
/// 小さくはしない)。
const DELAY_MS: u64 = 3;

/// 1 リクエストの後始末 (idle 復帰) を待つ上限。
const RECLAIM_TIMEOUT: Duration = Duration::from_secs(10);

/// 後続の通常リクエストが返る上限 (ホスト速度に依存しないハング検出)。
const HEALTH_TIMEOUT: Duration = Duration::from_secs(10);

/// EOS を出さず forward ごとに sleep するモデル (client_disconnect.rs と同系)。
/// forward 回数を数え、打ち切り後に生成が続いていないことを観測できる。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
    forwards: Arc<AtomicUsize>,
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
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        // P17e: 需要ベース確保 (書き込み前に容量確保) のダミー側契約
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

fn test_app() -> (Arc<AppState>, Arc<AtomicUsize>) {
    let forwards = Arc::new(AtomicUsize::new(0));
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(DELAY_MS),
        ctx: 256,
        forwards: forwards.clone(),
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
    (state, forwards)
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
// 経路 (3 API スタイルのストリーミング経路すべて)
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

    /// ストリーミング要求のボディ。
    fn stream_body(self, max_tokens: usize) -> Vec<u8> {
        let v = match self {
            Route::AnthropicMessages => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
            }),
            Route::OpenAiChat => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
            }),
            Route::OpenAiCompletions => json!({
                "model": "denno-test",
                "prompt": "t0 t1 t2 t3",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true,
            }),
            Route::OllamaChat => json!({
                "model": "denno-test",
                "stream": true,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
            Route::OllamaGenerate => json!({
                "model": "denno-test",
                "prompt": "t0 t1 t2 t3",
                "stream": true,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }

    /// 健常性確認用の非ストリーミング要求のボディ (8 トークンで完走)。
    fn plain_body(self) -> Vec<u8> {
        let v = match self {
            Route::AnthropicMessages => json!({
                "model": "denno-test",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Route::OpenAiChat => json!({
                "model": "denno-test",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Route::OpenAiCompletions => json!({
                "model": "denno-test",
                "prompt": "t0",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": false,
            }),
            Route::OllamaChat => json!({
                "model": "denno-test",
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": 8},
            }),
            Route::OllamaGenerate => json!({
                "model": "denno-test",
                "prompt": "t0",
                "stream": false,
                "options": {"temperature": 0.0, "num_predict": 8},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント
// ---------------------------------------------------------------------------

/// 生 HTTP POST (Connection: close)。応答は呼び出し側で読む。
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

/// ヘッダ区切りより後ろ (ボディ領域) を返す。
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

/// 状態 `pred` が真になるまで待つ (期限付き)。
async fn wait_until<F: Fn() -> bool>(what: &str, timeout: Duration, pred: F) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!("{what}: {timeout:?} 以内に条件が満たされない");
}

/// 会計 (`in_flight` / `pending`) が 0 に戻るまで待つ。
async fn wait_idle(state: &AppState, what: &str) {
    let deadline = Instant::now() + RECLAIM_TIMEOUT;
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "{what}: 会計が {:?} 以内に 0 に戻らない (in_flight = {} / pending = {})",
        RECLAIM_TIMEOUT,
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

/// 非ストリーム要求を送り、10 秒以内に 200 が返り、JSON ボディが読めることを
/// 確認する (サーバが健常であることの直接確認)。
async fn followup_ok(addr: std::net::SocketAddr, route: Route, ctx: &str) {
    let mut s = post_raw(addr, route.path(), &route.plain_body()).await;
    let mut buf = Vec::new();
    timeout(HEALTH_TIMEOUT, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| {
            panic!(
                "{} {ctx}: 後続要求が {:?} 以内に返らない",
                route.label(),
                HEALTH_TIMEOUT
            )
        })
        .unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{} {ctx}: 後続要求が 200 でない: {text}",
        route.label()
    );
    let body = body_region(&text);
    let v: Value = serde_json::from_str(body).unwrap_or_else(|e| {
        panic!(
            "{} {ctx}: 後続応答が JSON でない ({e}): {text}",
            route.label()
        )
    });
    assert!(
        v.get("error").is_none(),
        "{} {ctx}: 後続応答に error が付いた: {text}",
        route.label()
    );
}

/// 1 バッチ分の後始末を検証する。
///
/// - idle 会計 (in_flight / pending / slot busy / slot reserved)
/// - 打ち切り後に forward が増えない (生成が走り続けていない)
/// - 計数: `aborted_disconnected` が切断本数に一致、`completed` は後続要求の
///   本数だけ、`aborted_error` / `aborted_timeout` は 0
/// - 通常要求が 200 で返る
async fn assert_batch_healthy(
    state: &AppState,
    forwards: &AtomicUsize,
    addr: std::net::SocketAddr,
    route: Route,
    scenario: &str,
    disconnected_total: usize,
    followups: usize,
) {
    let ctx = format!("{scenario} batch");
    wait_idle(state, &ctx).await;
    assert_eq!(
        state.scheduler.in_flight(),
        0,
        "{} {ctx}: in_flight が残る",
        route.label()
    );
    assert_eq!(
        state.scheduler.pending(),
        0,
        "{} {ctx}: pending が残る",
        route.label()
    );
    assert_eq!(
        slot_busy(state),
        0,
        "{} {ctx}: KV スロットが漏れている",
        route.label()
    );
    assert_eq!(
        slot_reserved(state),
        0,
        "{} {ctx}: KV 予約トークンが漏れている",
        route.label()
    );

    // 打ち切り後に forward が増えないこと (漏れた生成が走り続けていない)。
    let at_rest = forwards.load(Ordering::SeqCst);
    sleep(Duration::from_millis(100)).await;
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        at_rest,
        "{} {ctx}: idle 後も forward が増えている (生成が続いている)",
        route.label()
    );

    let st = state.scheduler.stats();
    assert_eq!(
        st.aborted_disconnected,
        disconnected_total,
        "{} {ctx}: aborted_disconnected が {disconnected_total} でない: {st:?}",
        route.label()
    );
    assert_eq!(
        st.aborted_error,
        0,
        "{} {ctx}: aborted_error が 0 でない: {st:?}",
        route.label()
    );
    assert_eq!(
        st.aborted_timeout,
        0,
        "{} {ctx}: aborted_timeout が 0 でない: {st:?}",
        route.label()
    );
    assert_eq!(
        st.completed,
        followups,
        "{} {ctx}: completed が {followups} でない: {st:?}",
        route.label()
    );

    followup_ok(addr, route, &ctx).await;
    assert_eq!(
        state.scheduler.in_flight(),
        0,
        "{} {ctx}: 後続後に in_flight が残る",
        route.label()
    );
    assert_eq!(
        slot_busy(state),
        0,
        "{} {ctx}: 後続後にスロットが busy",
        route.label()
    );
}

// ---------------------------------------------------------------------------
// シナリオ 1: ストリーム途中の切断 (数イベント読んで drop)
// ---------------------------------------------------------------------------

async fn mid_stream_disconnect_batch(state: &AppState, addr: std::net::SocketAddr, route: Route) {
    for i in 0..REPEATS {
        let mut s = post_raw(addr, route.path(), &route.stream_body(LONG_TOKENS)).await;
        let mut buf = String::new();
        let got = read_events(&mut s, &mut buf, route.event_delim(), 2, 10).await;
        assert!(
            got,
            "{} mid-stream {i}: 最初のイベントが届かない: {buf}",
            route.label()
        );
        // ジョブが pull され実行中であることを確認してから切断する。
        wait_until(
            &format!("{} mid-stream {i}: in_flight", route.label()),
            Duration::from_secs(5),
            || state.scheduler.in_flight() == 1,
        )
        .await;
        drop(s); // ソケット close (mid-stream 切断)
        wait_idle(state, &format!("{} mid-stream {i}", route.label())).await;
    }
}

// ---------------------------------------------------------------------------
// シナリオ 2: 最初の 1 バイトも読まずにキャンセル
// ---------------------------------------------------------------------------

async fn cancel_before_first_byte_batch(
    state: &AppState,
    addr: std::net::SocketAddr,
    route: Route,
) {
    for i in 0..REPEATS {
        let s = post_raw(addr, route.path(), &route.stream_body(LONG_TOKENS)).await;
        // 応答を 1 バイトも読まずにキャンセルする。ジョブが pull されたこと
        // (in_flight == 1) を確認してから drop し、待ち行列 / pull 時点の
        // 切断経路を確実に踏む。
        wait_until(
            &format!("{} cancel-before-first-byte {i}: in_flight", route.label()),
            Duration::from_secs(5),
            || state.scheduler.in_flight() == 1,
        )
        .await;
        drop(s);
        wait_idle(
            state,
            &format!("{} cancel-before-first-byte {i}", route.label()),
        )
        .await;
    }
}

/// 1 経路ぶんの行列: 2 シナリオ × 50 回、各バッチの後に健常性を検証する。
async fn run_route(route: Route) {
    let (state, forwards) = test_app();
    let addr = serve(state.clone()).await;

    // 基点: 何も送っていない状態で idle であること。
    wait_idle(&state, &format!("{} 基点", route.label())).await;
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);

    mid_stream_disconnect_batch(&state, addr, route).await;
    assert_batch_healthy(&state, &forwards, addr, route, "mid-stream", REPEATS, 0).await;

    cancel_before_first_byte_batch(&state, addr, route).await;
    assert_batch_healthy(
        &state,
        &forwards,
        addr,
        route,
        "cancel-before-first-byte",
        2 * REPEATS,
        1,
    )
    .await;
}

#[tokio::test]
async fn anthropic_messages_client_disconnects_are_reclaimed() {
    run_route(Route::AnthropicMessages).await;
}

#[tokio::test]
async fn openai_chat_client_disconnects_are_reclaimed() {
    run_route(Route::OpenAiChat).await;
}

#[tokio::test]
async fn openai_completions_client_disconnects_are_reclaimed() {
    run_route(Route::OpenAiCompletions).await;
}

#[tokio::test]
async fn ollama_chat_client_disconnects_are_reclaimed() {
    run_route(Route::OllamaChat).await;
}

#[tokio::test]
async fn ollama_generate_client_disconnects_are_reclaimed() {
    run_route(Route::OllamaGenerate).await;
}
