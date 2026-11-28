//! Task 2774: graceful shutdown 中の in-flight drain 契約。
//!
//! 実装 (`src/lifecycle.rs` / `src/scheduler.rs` / `src/lib.rs` /
//! `src/openai.rs` / `src/ollama.rs`) が固定している契約を、**実際に生成中の
//! リクエストを抱えたまま drain を開始する**形で検査する。task 2539 は
//! 「drain 済みの状態で叩く」行列だったが、ここでは遷移の瞬間を見る:
//!
//! - drain 開始時点で進行中の非ストリーム / SSE 要求は**中断されず完走する**
//!   (`completed` が増え、`aborted_*` は増えない)。
//! - drain 開始後に届いた新規 POST は、進行中の生成がエンジン Mutex を握って
//!   いても**即座に** 503 を返す (ハンドラはロックを取らない)。封筒は系統ごとに
//!   Anthropic `{"type":"error","error":{...}}` / OpenAI `{"error":{...}}` /
//!   Ollama `{"error":"..."}` で、SSE を開かず `application/json`。
//!   `Retry-After` は付かない (キュー満杯の 503 だけが持つ)。
//! - `begin_drain` の逐次 / 並行の繰り返しは冪等で、パニックもハングもしない。
//!   進行中の会計 (`in_flight`) は変化しない。
//! - `/health` は drain 中も 200 `{"status":"ok"}`、`/ready` は 503 で
//!   `status=draining` / `ready=false` / `draining=true` を返し、
//!   `pending` / `in_flight` は現在の会計をそのまま映す。
//!   どちらも生成中に**速く**応答する (エンジン Mutex と無関係)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` を期限付きでポーリングする。モデルは EOS を
//! 出さず 1 forward ごとに短い delay を挟むため、drain の検査を終えるまで
//! 生成は完了しない長さになる。

use std::sync::Arc;
use std::sync::Mutex;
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

/// 1 forward あたりの delay。drain 検査の間は生成が終わらない長さにする。
const DELAY_MS: u64 = 2;
/// in-flight 要求の生成上限。`DELAY_MS` と合わせて ~0.8 s の生成になる。
const MAX_TOKENS: usize = 400;
/// 状態遷移の期限 (deadlock / hang を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// 「即座に 503」の上限。エンジン Mutex を待っていたら余裕で超える。
const IMMEDIATE: Duration = Duration::from_secs(2);

/// EOS を出さず forward ごとに sleep するモデル (既存切断テストと同一契約)。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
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

fn test_state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(DELAY_MS),
        ctx: 256,
    });
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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
// 生 HTTP ヘルパ
// ---------------------------------------------------------------------------

/// 1 応答分。ヘッダは小文字化して保持する。
struct Resp {
    status: u16,
    headers: String,
    body: String,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        let needle = format!("{name}:");
        self.headers
            .lines()
            .find_map(|l| l.strip_prefix(&needle).map(|v| v.trim()))
    }

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn json(&self, what: &str) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が JSON でない ({e}): {}", self.body))
    }
}

/// 生 HTTP 応答をパースする (ヘッダ / ボディは `\r\n\r\n` 区切り)。
fn split_resp(text: &str) -> Resp {
    let (head, body) = text
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("HTTP ヘッダとボディの区切りが無い: {text}"));
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("ステータス行が不正: {status_line}"));
    Resp {
        status,
        headers: lines.collect::<Vec<_>>().join("\n").to_ascii_lowercase(),
        body: body.to_string(),
    }
}

/// 生 HTTP POST (Connection: close)。応答全体を期限付きで読む。
async fn post(addr: std::net::SocketAddr, path: &str, body: &str) -> Resp {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    read_resp(&mut s).await
}

/// 生 HTTP GET (Connection: close)。
async fn get(addr: std::net::SocketAddr, path: &str) -> Resp {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    read_resp(&mut s).await
}

async fn read_resp(s: &mut TcpStream) -> Resp {
    let mut buf = Vec::new();
    timeout(Duration::from_secs(WAIT.as_secs()), s.read_to_end(&mut buf))
        .await
        .expect("HTTP 応答が完了しない (hang)")
        .expect("HTTP 応答の読み取りに失敗");
    split_resp(&String::from_utf8_lossy(&buf))
}

/// in-flight 用に要求を投げ、応答を読む future を返す (spawn して drain と並行させる)。
async fn start_inflight(
    addr: std::net::SocketAddr,
    path: &'static str,
    body: String,
) -> tokio::task::JoinHandle<Resp> {
    tokio::spawn(async move { post(addr, path, &body).await })
}

// ---------------------------------------------------------------------------
// プロトコル定義
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Anthropic,
    OpenAi,
    Ollama,
}

impl Family {
    fn path(self, _stream: bool) -> &'static str {
        match self {
            Family::Anthropic => "/v1/messages",
            Family::OpenAi => "/v1/chat/completions",
            Family::Ollama => "/api/chat",
        }
    }

    fn body(self, stream: bool, max_tokens: usize) -> String {
        match self {
            Family::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}]
            }),
            Family::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}]
            }),
            Family::Ollama => json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens}
            }),
        }
        .to_string()
    }
}

/// drain の 503 を封筒ごと検査する。
fn assert_drain_rejection(family: Family, resp: &Resp) {
    let route = family.path(true);
    assert_eq!(resp.status, 503, "{family:?}: drain 中は 503: {}", resp.body);
    assert!(
        resp.header("retry-after").is_none(),
        "{family:?}: drain の 503 に Retry-After を付けてはいけない"
    );
    let ct = resp.content_type();
    assert!(
        ct.starts_with("application/json"),
        "{family:?}: drain の拒否は JSON 本文 (content-type = {ct})"
    );
    assert!(
        !ct.contains("event-stream") && !ct.contains("ndjson"),
        "{family:?}: drain の拒否でストリームを開いてはいけない (content-type = {ct})"
    );
    let body = resp.json(route);
    let message = match family {
        Family::Anthropic => {
            assert_eq!(body["type"], "error", "body = {body}");
            assert_eq!(body["error"]["type"], "overloaded_error", "body = {body}");
            body["error"]["message"].as_str().unwrap_or_default().to_string()
        }
        Family::OpenAi => {
            assert_eq!(body["error"]["type"], "server_error", "body = {body}");
            body["error"]["message"].as_str().unwrap_or_default().to_string()
        }
        Family::Ollama => {
            assert!(body["error"].is_string(), "body = {body}");
            body["error"].as_str().unwrap_or_default().to_string()
        }
    };
    assert!(
        message.contains("draining"),
        "{family:?}: 拒否理由に draining が無い: {message}"
    );
}

// ---------------------------------------------------------------------------
// 会計ヘルパ
// ---------------------------------------------------------------------------

fn slots_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + WAIT;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!("{what}: {} 秒以内に条件が満たされない", WAIT.as_secs());
}

async fn wait_idle(state: &AppState) {
    wait_until("会計が 0 に戻る", || {
        state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
    })
    .await;
}

// ---------------------------------------------------------------------------
// 1. in-flight の非ストリーム + SSE を抱えたまま drain → 完走 / 新規は即 503
// ---------------------------------------------------------------------------

#[tokio::test]
async fn drain_with_inflight_nonstream_and_sse_finishes_them_and_rejects_new() {
    let state = test_state();
    let addr = serve(state.clone()).await;

    // drain 前: ready で会計は 0。
    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 200, "drain 前の /ready: {}", ready.body);
    let v = ready.json("/ready");
    assert_eq!(v["status"], "ready");
    assert_eq!(v["draining"], false);

    // 非ストリーム (Anthropic) と SSE (OpenAI) を同時に走らせる。
    let nonstream = start_inflight(
        addr,
        Family::Anthropic.path(false),
        Family::Anthropic.body(false, MAX_TOKENS),
    )
    .await;
    let sse = start_inflight(
        addr,
        Family::OpenAi.path(true),
        Family::OpenAi.body(true, MAX_TOKENS),
    )
    .await;

    // 両方が worker に pull され、生成中になるまで待つ。
    wait_until("2 件が in-flight になる", || {
        state.scheduler.in_flight() == 2 && state.scheduler.pending() == 0
    })
    .await;

    // SIGTERM 相当。drain 開始時点で生成中だった要求は中断しない。
    let lc = state.scheduler.lifecycle().clone();
    lc.begin_drain();

    // --- 新規 POST はエンジン Mutex を待たずに即 503 ---
    for family in [Family::Anthropic, Family::OpenAi, Family::Ollama] {
        for stream in [false, true] {
            let started = Instant::now();
            let resp = post(addr, family.path(stream), &family.body(stream, 8)).await;
            let elapsed = started.elapsed();
            assert_drain_rejection(family, &resp);
            assert!(
                elapsed <= IMMEDIATE,
                "{family:?} (stream={stream}): drain の 503 が遅い ({elapsed:?} > {IMMEDIATE:?}) \
                 — ハンドラがエンジン Mutex を待っている疑い"
            );
        }
    }

    // --- begin_drain の繰り返し (逐次 + 並行) は冪等で、in-flight を動かさない ---
    let ready_during = get(addr, "/ready").await;
    assert_eq!(ready_during.status, 503, "drain 中の /ready: {}", ready_during.body);
    let baseline = ready_during.json("/ready");
    for _ in 0..32 {
        lc.begin_drain();
    }
    let mut handles = Vec::new();
    for _ in 0..8 {
        let lc = lc.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..64 {
                lc.begin_drain();
            }
        }));
    }
    for h in handles {
        h.join().expect("begin_drain スレッドがパニックした");
    }
    let again = get(addr, "/ready").await;
    assert_eq!(again.status, 503);
    let v = again.json("/ready");
    for key in ["status", "ready", "draining", "model_loaded", "worker_alive", "pending", "in_flight"] {
        assert_eq!(
            v[key], baseline[key],
            "begin_drain の繰り返しで /ready の {key} が変わった"
        );
    }
    assert_eq!(
        state.scheduler.in_flight(),
        2,
        "drain の繰り返しで進行中の要求が消えた"
    );

    // --- /health と /ready は shutdown window を正しく映す ---
    let started = Instant::now();
    let health = get(addr, "/health").await;
    assert!(
        started.elapsed() <= IMMEDIATE,
        "/health が生成中に遅い ({:?})",
        started.elapsed()
    );
    assert_eq!(health.status, 200, "drain 中も liveness は 200: {}", health.body);
    assert_eq!(health.json("/health"), json!({"status": "ok"}));

    let started = Instant::now();
    let ready_window = get(addr, "/ready").await;
    assert!(
        started.elapsed() <= IMMEDIATE,
        "/ready が生成中に遅い ({:?})",
        started.elapsed()
    );
    assert_eq!(ready_window.status, 503, "body = {}", ready_window.body);
    let v = ready_window.json("/ready");
    assert_eq!(v["status"], "draining");
    assert_eq!(v["ready"], false);
    assert_eq!(v["draining"], true);
    assert_eq!(v["model_loaded"], true);
    assert_eq!(v["worker_alive"], true);
    assert_eq!(v["pending"], 0, "drain 中の pending が 0 でない: {v}");
    assert_eq!(v["in_flight"], 2, "drain 中の in_flight が会計と不一致: {v}");

    // --- in-flight は中断されず完走する ---
    let nonstream = timeout(WAIT, nonstream)
        .await
        .expect("非ストリーム要求が drain 中にハングした")
        .expect("非ストリーム要求タスクがパニック");
    assert_eq!(nonstream.status, 200, "in-flight 非ストリーム: {}", nonstream.body);
    let v = nonstream.json("non-stream");
    assert_eq!(v["type"], "message", "body = {v}");
    assert_eq!(v["stop_reason"], "max_tokens", "body = {v}");
    // 出力数は文脈長 (256) とプロンプト長で頭打ちになる。契約は「中断されず
    // max_tokens まで生成し切った」こと。
    assert!(
        v["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
        "in-flight 非ストリームが 0 トークンで終わった: body = {v}"
    );

    let sse = timeout(WAIT, sse)
        .await
        .expect("SSE 要求が drain 中にハングした")
        .expect("SSE 要求タスクがパニック");
    assert_eq!(sse.status, 200, "in-flight SSE: {}", sse.body);
    assert!(
        sse.content_type().contains("text/event-stream"),
        "in-flight SSE の content-type が違う: {}",
        sse.content_type()
    );
    assert!(
        sse.body.contains("data: [DONE]"),
        "in-flight SSE が終端まで届かなかった: {}",
        sse.body
    );
    assert!(
        !sse.body.contains("\"error\""),
        "in-flight SSE にエラーイベントが混ざった: {}",
        sse.body
    );

    // --- 後始末: 会計 / スロットが 0 に戻り、完了として数えられている ---
    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 2, "in-flight が完了として数えられていない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "drain で期限打ち切りされた: {st:?}");
    assert_eq!(st.aborted_disconnected, 0, "drain で切断扱いになった: {st:?}");
    assert_eq!(st.aborted_error, 0, "drain でエラーになった: {st:?}");
    assert_eq!(slots_busy(&state), 0, "KV スロットが漏れた");

    // drain は一方向: 空になっても /ready は 503 のまま。
    let after = get(addr, "/ready").await;
    assert_eq!(after.status, 503);
    let v = after.json("/ready");
    assert_eq!(v["status"], "draining");
    assert_eq!(v["pending"], 0);
    assert_eq!(v["in_flight"], 0);
}

// ---------------------------------------------------------------------------
// 2. shutdown window 中の繰り返し drain は冪等 (パニック / ハングしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_drain_during_window_is_idempotent_and_non_destructive() {
    let state = test_state();
    let addr = serve(state.clone()).await;

    let inflight = start_inflight(
        addr,
        Family::Ollama.path(false),
        Family::Ollama.body(false, MAX_TOKENS),
    )
    .await;
    wait_until("1 件が in-flight になる", || state.scheduler.in_flight() == 1).await;

    let lc = state.scheduler.lifecycle().clone();
    lc.begin_drain();

    let first = get(addr, "/ready").await.json("/ready");
    assert_eq!(first["status"], "draining");
    assert_eq!(first["in_flight"], 1, "body = {first}");

    // 逐次 256 回 + 8 スレッド x 256 回。AtomicBool の store だけなので
    // パニックもハングもしない (join が返ること自体が検証)。
    for _ in 0..256 {
        lc.begin_drain();
    }
    let mut handles = Vec::new();
    for _ in 0..8 {
        let lc = lc.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..256 {
                lc.begin_drain();
            }
        }));
    }
    for h in handles {
        h.join().expect("並行 begin_drain がパニックした");
    }

    assert!(lc.is_draining());
    assert!(!lc.serves_requests());
    let again = get(addr, "/ready").await.json("/ready");
    for key in ["status", "ready", "draining", "pending", "in_flight"] {
        assert_eq!(again[key], first[key], "繰り返し drain で {key} が変わった");
    }

    // 進行中の要求は影響を受けず完走する。
    let done = timeout(WAIT, inflight)
        .await
        .expect("繰り返し drain で in-flight がハングした")
        .expect("in-flight タスクがパニック");
    assert_eq!(done.status, 200, "body = {}", done.body);
    let v = done.json("ollama");
    assert_eq!(v["done"], json!(true), "body = {v}");
    assert!(v["message"]["content"].is_string(), "body = {v}");

    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 1, "in-flight が完了として数えられていない: {st:?}");
    assert_eq!(st.aborted_timeout, 0);
    assert_eq!(st.aborted_disconnected, 0);
    assert_eq!(st.aborted_error, 0);
    assert_eq!(slots_busy(&state), 0);
}

// ---------------------------------------------------------------------------
// 3. /health /ready は生成中でも速く、drain 状態をそのまま映す
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_and_ready_stay_fast_and_accurate_during_shutdown_window() {
    let state = test_state();
    let addr = serve(state.clone()).await;

    let inflight = start_inflight(
        addr,
        Family::OpenAi.path(false),
        Family::OpenAi.body(false, MAX_TOKENS),
    )
    .await;
    wait_until("1 件が in-flight になる", || state.scheduler.in_flight() == 1).await;

    state.scheduler.lifecycle().begin_drain();

    // 生成がエンジン Mutex を握っている間に 16 往復。どれも期限内に返る。
    for round in 0..16 {
        let started = Instant::now();
        let health = get(addr, "/health").await;
        assert!(
            started.elapsed() <= IMMEDIATE,
            "round {round}: /health が {IMMEDIATE:?} を超えた ({:?})",
            started.elapsed()
        );
        assert_eq!(health.status, 200);
        assert_eq!(health.json("/health"), json!({"status": "ok"}));

        let started = Instant::now();
        let ready = get(addr, "/ready").await;
        assert!(
            started.elapsed() <= IMMEDIATE,
            "round {round}: /ready が {IMMEDIATE:?} を超えた ({:?})",
            started.elapsed()
        );
        assert_eq!(ready.status, 503);
        let v = ready.json("/ready");
        assert_eq!(v["status"], "draining", "round {round}: body = {v}");
        assert_eq!(v["ready"], false, "round {round}: body = {v}");
        assert_eq!(v["draining"], true, "round {round}: body = {v}");
        assert_eq!(v["pending"], 0, "round {round}: body = {v}");
        // 生成がまだ進行中なら in_flight は 1。完了後は 0 (どちらも会計と一致)。
        assert_eq!(
            v["in_flight"],
            state.scheduler.in_flight(),
            "round {round}: /ready の in_flight が会計と不一致"
        );
    }

    let done = timeout(WAIT, inflight)
        .await
        .expect("in-flight がハングした")
        .expect("in-flight タスクがパニック");
    assert_eq!(done.status, 200, "body = {}", done.body);
    let v = done.json("openai");
    assert_eq!(v["object"], "chat.completion", "body = {v}");
    assert!(
        v["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "in-flight 非ストリームが 0 トークンで終わった: body = {v}"
    );

    wait_idle(&state).await;
    assert_eq!(state.scheduler.stats().completed, 1);
    assert_eq!(slots_busy(&state), 0);
}
