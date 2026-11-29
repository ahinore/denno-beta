//! task 3149: auth / レート制限 / ボディ上限 / graceful drain を 1 本の
//! ライフサイクルで通し、状態遷移 `ready -> draining -> empty -> shutdown` と
//! ガード層の優先順を実プロセス相当の axum::serve で固定する。
//!
//! 既存テストとの役割分担:
//! - `shutdown_drain_edges_2774.rs` は drain 中の生成完走と冪等性。
//! - `rate_limit_burst_3146.rs` はバケット単体の精度。
//! - `json_body_edges_3139.rs` は 413 の封筒。
//!
//! 本ファイルはそれらを **同時に有効化** したときの層の順序を固定する。
//! 実装の層は外側から
//! `header_hygiene -> log_requests -> CORS -> rate limit -> body limit -> route`
//! で、ルート内は `auth -> drain -> parse`。したがって drain 中の要求は
//! 429 > 413 > 401 > 503 の順で決まる。
//!
//! 停止経路は `drain_on_signal` と同じ順序を公開 API で再現する:
//! 1. `Lifecycle::begin_drain` (新規生成は 503)
//! 2. `wait_for_idle` で pending/in_flight が 0 になるまで待つ
//! 3. 空になったら axum の graceful shutdown を開始 (listener を閉じる)
//!
//! 実装の `drain_on_signal` は 2 の後に expert 使用回数の blocking flush を
//! 行う。その区間は listener がまだ生きているので、テストは同じ長さの猶予
//! (`POST_IDLE_GRACE`) を置いて「空になった直後の /ready」を観測する。

use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, Notify};
use tokio::time::{sleep, timeout};

/// 1 forward あたりの delay。drain 検査の間は生成が終わらない長さにする。
const DELAY_MS: u64 = 2;
/// in-flight 要求の生成上限。`DELAY_MS` と合わせて ~0.8 s の生成になる。
const MAX_TOKENS: usize = 400;
/// 状態遷移の期限 (deadlock / hang を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// ボディ上限。413 の早期判定に使う小さな値。
const MAX_BODY_BYTES: usize = 2048;
/// drain 完了後、axum の停止を始めるまでの猶予 (実装の flush 区間の代役)。
const POST_IDLE_GRACE: Duration = Duration::from_millis(300);
/// 有効な API キー (カンマ区切りの 1 本で持つ実装に合わせる)。
const KEY: &str = "alpha";

// ---------------------------------------------------------------------------
// モデル / state
// ---------------------------------------------------------------------------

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

fn test_state(api_key: Option<&str>) -> Arc<AppState> {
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
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

// ---------------------------------------------------------------------------
// サーバ: drain_on_signal と同じ順序で停止する
// ---------------------------------------------------------------------------

struct Harness {
    addr: std::net::SocketAddr,
    state: Arc<AppState>,
    stop: Option<oneshot::Sender<()>>,
    stopped: Arc<Notify>,
    join: tokio::task::JoinHandle<()>,
}

impl Harness {
    /// SIGTERM 相当の停止を要求する (drain 開始)。
    fn signal(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }

    /// 停止を要求し、listener が閉じるまで待つ。
    async fn shutdown(mut self) {
        self.signal();
        timeout(WAIT, self.stopped.notified())
            .await
            .expect("drain が期限までに空にならなかった");
        timeout(WAIT, self.join)
            .await
            .expect("axum::serve が drain 後に終了しなかった")
            .expect("axum::serve タスクがパニックした");
        wait_listener_closed(self.addr).await;
    }
}

async fn start(api_key: Option<&str>, limiter: RateLimiter) -> Harness {
    let state = test_state(api_key);
    let app: Router = denno_server::router_with_body_limit(
        state.clone(),
        CorsConfig::default(),
        limiter,
        MAX_BODY_BYTES,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, rx) = oneshot::channel::<()>();
    let stopped = Arc::new(Notify::new());
    let stopped_in_future = stopped.clone();
    let drain_state = state.clone();
    let join = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
                // 1. SIGTERM 相当: 以後の生成要求は 503。
                let lc = drain_state.scheduler.lifecycle().clone();
                lc.begin_drain();
                // 2. pending / in_flight が 0 になるまで待つ。
                let idle = denno_server::wait_for_idle(
                    || {
                        drain_state.scheduler.pending() == 0
                            && drain_state.scheduler.in_flight() == 0
                    },
                    WAIT,
                    Duration::from_millis(5),
                )
                .await;
                assert!(idle, "drain が {:?} 以内に空にならなかった", WAIT);
                // 3. 実装はここで blocking flush を行う。同じ長さだけ受付を残す。
                sleep(POST_IDLE_GRACE).await;
                stopped_in_future.notify_one();
            })
            .await
            .expect("axum::serve が失敗した");
    });
    Harness { addr, state, stop: Some(stop), stopped, join }
}

/// listener が閉じた (新規接続が拒否される) ことを確認する。
async fn wait_listener_closed(addr: std::net::SocketAddr) {
    let deadline = Instant::now() + WAIT;
    loop {
        match TcpStream::connect(addr).await {
            Err(_) => return,
            Ok(_) if Instant::now() >= deadline => {
                panic!("drain 完了後も listener が接続を受け付けている")
            }
            Ok(_) => sleep(Duration::from_millis(10)).await,
        }
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP ヘルパ
// ---------------------------------------------------------------------------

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

/// 生 HTTP 要求 (Connection: close)。応答全体を期限付きで読む。
async fn send(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Resp {
    let mut s = TcpStream::connect(addr)
        .await
        .unwrap_or_else(|e| panic!("{method} {path}: 接続できない: {e}"));
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    read_resp(&mut s).await
}

async fn get(addr: std::net::SocketAddr, path: &str) -> Resp {
    send(addr, "GET", path, &[], None).await
}

async fn post(
    addr: std::net::SocketAddr,
    path: &str,
    key: Option<&str>,
    body: &str,
) -> Resp {
    let mut headers: Vec<(&str, &str)> = vec![("Content-Type", "application/json")];
    if let Some(k) = key {
        headers.push(("x-api-key", k));
    }
    send(addr, "POST", path, &headers, Some(body)).await
}

async fn read_resp(s: &mut TcpStream) -> Resp {
    let mut buf = Vec::new();
    timeout(WAIT, s.read_to_end(&mut buf))
        .await
        .expect("HTTP 応答が完了しない (hang)")
        .expect("HTTP 応答の読み取りに失敗");
    split_resp(&String::from_utf8_lossy(&buf))
}

// ---------------------------------------------------------------------------
// 本文 / 会計ヘルパ
// ---------------------------------------------------------------------------

fn anthropic_body(stream: bool) -> String {
    json!({
        "model": "denno-test",
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}]
    })
    .to_string()
}

fn openai_body(stream: bool) -> String {
    json!({
        "model": "denno-test",
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}]
    })
    .to_string()
}

fn ollama_body() -> String {
    json!({
        "model": "denno-test",
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"temperature": 0.0, "num_predict": MAX_TOKENS}
    })
    .to_string()
}

/// ボディ上限を確実に超える JSON (Content-Length も上限超え)。
fn oversize_body() -> String {
    let filler = "a".repeat(MAX_BODY_BYTES + 512);
    format!("{{\"model\":\"denno-test\",\"messages\":[],\"pad\":\"{filler}\"}}")
}

fn assert_auth_error(resp: &Resp) {
    assert_eq!(resp.status, 401, "auth 失敗は 401: {}", resp.body);
    assert!(
        resp.header("retry-after").is_none(),
        "401 に Retry-After を付けてはいけない"
    );
    assert!(
        resp.content_type().starts_with("application/json"),
        "401 は JSON 封筒 (content-type = {})",
        resp.content_type()
    );
    let v = resp.json("401");
    assert_eq!(v["type"], "error", "body = {v}");
    assert_eq!(v["error"]["type"], "authentication_error", "body = {v}");
    assert_eq!(v["error"]["message"], "invalid x-api-key", "body = {v}");
    assert!(!resp.body.contains(KEY), "401 本文に正しいキーが漏れた");
}

fn assert_rate_limited(resp: &Resp) {
    assert_eq!(resp.status, 429, "レート制限は 429: {}", resp.body);
    let retry = resp
        .header("retry-after")
        .unwrap_or_else(|| panic!("429 に Retry-After が無い: {}", resp.body));
    assert!(
        retry.chars().all(|c| c.is_ascii_digit()) && !retry.starts_with('0'),
        "Retry-After が正の整数秒でない: {retry:?}"
    );
    let v = resp.json("429");
    assert_eq!(v["error"]["type"], "rate_limit_error", "body = {v}");
    assert_eq!(v["error"]["code"], "rate_limit_exceeded", "body = {v}");
}

fn assert_too_large(resp: &Resp) {
    assert_eq!(resp.status, 413, "ボディ上限超過は 413: {}", resp.body);
    assert!(
        resp.content_type().starts_with("application/json"),
        "413 は JSON 封筒 (content-type = {})",
        resp.content_type()
    );
    let v = resp.json("413");
    assert_eq!(v["type"], "error", "body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let message = v["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(&MAX_BODY_BYTES.to_string()),
        "413 の本文に上限値が無い: {message}"
    );
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Anthropic,
    OpenAi,
    Ollama,
}

fn assert_drain_rejection(family: Family, resp: &Resp) {
    assert_eq!(resp.status, 503, "{family:?}: drain 中は 503: {}", resp.body);
    assert!(
        resp.header("retry-after").is_none(),
        "{family:?}: drain の 503 に Retry-After を付けてはいけない"
    );
    let ct = resp.content_type();
    assert!(
        ct.starts_with("application/json"),
        "{family:?}: drain の拒否は JSON (content-type = {ct})"
    );
    assert!(
        !ct.contains("event-stream") && !ct.contains("ndjson"),
        "{family:?}: drain の拒否でストリームを開いてはいけない (content-type = {ct})"
    );
    let v = resp.json("drain 503");
    let message = match family {
        Family::Anthropic => {
            assert_eq!(v["type"], "error", "body = {v}");
            assert_eq!(v["error"]["type"], "overloaded_error", "body = {v}");
            v["error"]["message"].as_str().unwrap_or_default().to_string()
        }
        Family::OpenAi => {
            // OpenAI 封筒は外枠を持たず、overloaded_error は server_error に寄る。
            assert_eq!(v["error"]["type"], "server_error", "body = {v}");
            v["error"]["message"].as_str().unwrap_or_default().to_string()
        }
        Family::Ollama => {
            assert!(v["error"].is_string(), "body = {v}");
            v["error"].as_str().unwrap_or_default().to_string()
        }
    };
    assert!(message.contains("draining"), "{family:?}: 拒否理由に draining が無い: {message}");
}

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
    panic!("{what}: {:?} 以内に条件が満たされない", WAIT);
}

// ---------------------------------------------------------------------------
// 1. ready -> draining -> empty -> shutdown の全遷移
// ---------------------------------------------------------------------------

#[tokio::test]
async fn lifecycle_ready_draining_empty_shutdown_with_all_guards_enabled() {
    // 認証 + レート制限 (十分なバースト) + 小さなボディ上限を同時に有効化する。
    let limiter = RateLimiter::from_config(RateLimitConfig::new(1, Some(1000)));
    let mut h = start(Some(KEY), limiter).await;
    let addr = h.addr;
    let state = h.state.clone();

    // --- ready ---
    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 200, "起動直後の /ready: {}", ready.body);
    let v = ready.json("/ready");
    assert_eq!(v["status"], "ready", "body = {v}");
    assert_eq!(v["ready"], true, "body = {v}");
    assert_eq!(v["draining"], false, "body = {v}");
    assert_eq!(v["model_loaded"], true, "body = {v}");
    assert_eq!(v["worker_alive"], true, "body = {v}");
    assert_eq!(v["pending"], 0, "body = {v}");
    assert_eq!(v["in_flight"], 0, "body = {v}");

    // ready 中でもガードは効く: 鍵なし 401、上限超え 413、正当キーは通る。
    assert_auth_error(&post(addr, "/v1/messages", None, &anthropic_body(false)).await);
    assert_too_large(&post(addr, "/v1/messages", Some(KEY), &oversize_body()).await);
    // 413 は受理前に落ちるのでレート制限のバケットも消費している (外側の層)。
    // ここではバースト 1000 なので後続は通る。

    // --- in-flight を 2 本 (非ストリーム + SSE) 走らせる ---
    let nonstream = tokio::spawn({
        let body = anthropic_body(false);
        async move { post(addr, "/v1/messages", Some(KEY), &body).await }
    });
    let sse = tokio::spawn({
        let body = openai_body(true);
        async move { post(addr, "/v1/chat/completions", Some(KEY), &body).await }
    });
    wait_until("2 件が in-flight になる", || {
        state.scheduler.in_flight() == 2 && state.scheduler.pending() == 0
    })
    .await;

    // --- draining ---
    h.signal();

    wait_until("drain 開始が反映される", || {
        state.scheduler.lifecycle().is_draining()
    })
    .await;

    let health = get(addr, "/health").await;
    assert_eq!(health.status, 200, "drain 中も liveness は 200: {}", health.body);
    assert_eq!(health.json("/health"), json!({"status": "ok"}));

    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 503, "drain 中の /ready: {}", ready.body);
    let v = ready.json("/ready");
    assert_eq!(v["status"], "draining", "body = {v}");
    assert_eq!(v["ready"], false, "body = {v}");
    assert_eq!(v["draining"], true, "body = {v}");
    assert_eq!(v["worker_alive"], true, "body = {v}");
    assert_eq!(v["pending"], 0, "body = {v}");
    assert_eq!(v["in_flight"], 2, "drain 中の in_flight が会計と不一致: {v}");
    assert_eq!(v["aborts"]["completed"], 0, "body = {v}");

    // 層の優先順: 429 > 413 > 401 > 503 (このテストではバケットに余裕がある)。
    // auth は drain より先: 誤った鍵は 503 ではなく 401。
    assert_auth_error(&post(addr, "/v1/messages", Some("wrong"), &anthropic_body(false)).await);
    // ボディ上限は auth / drain より先: 鍵なし・drain 中でも 413。
    assert_too_large(&post(addr, "/v1/messages", None, &oversize_body()).await);
    // 正当キーの生成要求だけが drain の 503 になる (3 系統)。
    assert_drain_rejection(
        Family::Anthropic,
        &post(addr, "/v1/messages", Some(KEY), &anthropic_body(false)).await,
    );
    assert_drain_rejection(
        Family::OpenAi,
        &post(addr, "/v1/chat/completions", Some(KEY), &openai_body(false)).await,
    );
    assert_drain_rejection(
        Family::Ollama,
        &post(addr, "/api/chat", Some(KEY), &ollama_body()).await,
    );
    // count_tokens も生成と同じく drain で拒否する。
    assert_drain_rejection(
        Family::Anthropic,
        &post(
            addr,
            "/v1/messages/count_tokens",
            Some(KEY),
            &anthropic_body(false),
        )
        .await,
    );
    // 管理系 GET は drain 中も応答する (認証は要求する)。
    let models = send(addr, "GET", "/v1/models", &[("x-api-key", KEY)], None).await;
    assert_eq!(models.status, 200, "drain 中の /v1/models: {}", models.body);
    let models_no_key = get(addr, "/v1/models").await;
    assert_auth_error(&models_no_key);

    // --- in-flight は中断されず完走する ---
    let nonstream = timeout(WAIT, nonstream)
        .await
        .expect("非ストリームが drain 中にハングした")
        .expect("非ストリームタスクがパニック");
    assert_eq!(nonstream.status, 200, "in-flight 非ストリーム: {}", nonstream.body);
    let v = nonstream.json("non-stream");
    assert_eq!(v["type"], "message", "body = {v}");
    assert_eq!(v["stop_reason"], "max_tokens", "body = {v}");

    let sse = timeout(WAIT, sse)
        .await
        .expect("SSE が drain 中にハングした")
        .expect("SSE タスクがパニック");
    assert_eq!(sse.status, 200, "in-flight SSE: {}", sse.body);
    assert!(
        sse.content_type().contains("text/event-stream"),
        "in-flight SSE の content-type が違う: {}",
        sse.content_type()
    );
    assert!(
        sse.body.contains("data: [DONE]"),
        "in-flight SSE が終端まで届かなかった"
    );
    assert!(
        !sse.body.contains("\"error\""),
        "in-flight SSE にエラーイベントが混ざった"
    );

    // --- empty ---
    wait_until("会計が 0 に戻る", || {
        state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
    })
    .await;
    let empty = get(addr, "/ready").await;
    assert_eq!(empty.status, 503, "空になっても drain は一方向: {}", empty.body);
    let v = empty.json("/ready");
    assert_eq!(v["status"], "draining", "body = {v}");
    assert_eq!(v["draining"], true, "body = {v}");
    assert_eq!(v["pending"], 0, "body = {v}");
    assert_eq!(v["in_flight"], 0, "body = {v}");
    assert_eq!(v["aborts"]["completed"], 2, "完了数が会計と不一致: {v}");

    let st = state.scheduler.stats();
    assert_eq!(st.completed, 2, "in-flight が完了として数えられていない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "drain で期限打ち切りされた: {st:?}");
    assert_eq!(st.aborted_disconnected, 0, "drain で切断扱いになった: {st:?}");
    assert_eq!(st.aborted_error, 0, "drain でエラーになった: {st:?}");
    assert_eq!(slots_busy(&state), 0, "KV スロットが漏れた");

    // --- shutdown ---
    h.shutdown().await;
    assert!(state.scheduler.lifecycle().is_draining());
    assert_eq!(state.scheduler.pending(), 0);
    assert_eq!(state.scheduler.in_flight(), 0);
}

// ---------------------------------------------------------------------------
// 2. レート制限は最外層: drain 中でも 429 が 413 / 401 / 503 より先
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rate_limit_precedes_body_limit_auth_and_drain_during_shutdown() {
    // バースト 1: in-flight が唯一のトークンを消費する。
    let limiter = RateLimiter::from_config(RateLimitConfig::new(1, Some(1)));
    let mut h = start(Some(KEY), limiter).await;
    let addr = h.addr;
    let state = h.state.clone();

    let inflight = tokio::spawn({
        let body = anthropic_body(false);
        async move { post(addr, "/v1/messages", Some(KEY), &body).await }
    });
    wait_until("in-flight が始まる", || state.scheduler.in_flight() == 1).await;

    h.signal();
    wait_until("drain 開始が反映される", || {
        state.scheduler.lifecycle().is_draining()
    })
    .await;

    // 誤った鍵でも 401 ではなく 429 (レート制限が auth より外側)。
    assert_rate_limited(&post(addr, "/v1/messages", Some("wrong"), &anthropic_body(false)).await);
    // 上限超えでも 413 ではなく 429 (レート制限がボディ上限より外側)。
    assert_rate_limited(&post(addr, "/v1/messages", Some(KEY), &oversize_body()).await);
    // 正当キーでも 503 ではなく 429 (レート制限が drain 判定より外側)。
    assert_rate_limited(&post(addr, "/v1/chat/completions", Some(KEY), &openai_body(false)).await);

    // /ready /health はレート制限の対象外なので、枯渇中でも drain 状態を映す。
    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 503, "body = {}", ready.body);
    let v = ready.json("/ready");
    assert_eq!(v["status"], "draining", "body = {v}");
    assert_eq!(v["in_flight"], 1, "body = {v}");
    assert_eq!(get(addr, "/health").await.status, 200);

    // 進行中の要求は影響を受けず完走する。
    let done = timeout(WAIT, inflight)
        .await
        .expect("in-flight がハングした")
        .expect("in-flight タスクがパニック");
    assert_eq!(done.status, 200, "body = {}", done.body);

    wait_until("会計が 0 に戻る", || {
        state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
    })
    .await;
    assert_eq!(state.scheduler.stats().completed, 1);
    assert_eq!(slots_busy(&state), 0);

    h.shutdown().await;
}

// ---------------------------------------------------------------------------
// 3. in-flight が無い drain は即座に empty -> shutdown
// ---------------------------------------------------------------------------

#[tokio::test]
async fn idle_drain_goes_empty_immediately_then_shuts_down() {
    let mut h = start(Some(KEY), RateLimiter::disabled()).await;
    let addr = h.addr;
    let state = h.state.clone();

    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 200, "body = {}", ready.body);

    let started = Instant::now();
    h.signal();
    wait_until("drain 開始が反映される", || {
        state.scheduler.lifecycle().is_draining()
    })
    .await;
    // in-flight が無いので wait_for_idle は最初の判定で Idle になる。
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "空の drain が遅い ({:?})",
        started.elapsed()
    );

    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 503, "body = {}", ready.body);
    let v = ready.json("/ready");
    assert_eq!(v["status"], "draining", "body = {v}");
    assert_eq!(v["pending"], 0, "body = {v}");
    assert_eq!(v["in_flight"], 0, "body = {v}");
    assert_eq!(v["aborts"]["completed"], 0, "body = {v}");

    assert_drain_rejection(
        Family::Anthropic,
        &post(addr, "/v1/messages", Some(KEY), &anthropic_body(false)).await,
    );

    h.shutdown().await;
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 0, "空の drain で完了数が動いた: {st:?}");
    assert_eq!(st.aborted_timeout, 0);
    assert_eq!(st.aborted_disconnected, 0);
    assert_eq!(st.aborted_error, 0);
    assert_eq!(slots_busy(&state), 0);
}
