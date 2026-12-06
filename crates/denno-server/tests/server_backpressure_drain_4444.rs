//! task 4444: denno-server の背圧 (queue saturation)・トークンバケット・
//! 同時キャンセル・graceful drain を **実ループバック** (`127.0.0.1` の実 TCP
//! ソケット) で固定する。CPU のみ・外部ネットワーク無し。
//!
//! 固定する不変条件:
//! 1. トークンバケットのバースト枯渇 -> 429 + `Retry-After` (正の整数秒) +
//!    プロトコル別封筒 (Anthropic `type: error` / OpenAI `error.type` /
//!    Ollama `{"error": "..."}`)。拒否は `in_flight` / KV スロット予約を
//!    一切消費せず、補充後は同じ接続先で 200 に回復する。
//! 2. 実行中スロット ([`Scheduler::max_active_sessions`]) + 待ち行列が満杯の
//!    追加要求は、3 経路とも native 封筒 (503 `overloaded_error` /
//!    429 `rate_limit_exceeded` / 503 `{"error": "..."}`) + `Retry-After: 1` で
//!    **待たされずに** 返り、スロット予約を漏らさない。解放後の後続要求は 200。
//! 3. ストリーミングが進行中の状態で drain を開始すると、新規 POST は即 503
//!    (`Retry-After` 無し) になり、進行中は完走する。最後に
//!    `in_flight == 0 / pending == 0 / slot_busy == 0 / 予約トークン == 0`。
//! 4. 背圧下で混在プロトコルの受信側を同時に drop (キャンセル) しても、
//!    スロットは漏れず `/metrics` の計数が受付数と一致する
//!    (`completed + aborted_*` の差分が受付数、ゲージは 0 に戻る)。
//!
//! 同期方針: 固定 sleep で状態を作らない。合成モデルの `forward` をゲートで
//! 止めて「受付済み未完了」を決定的に作り、待ちは期限付きポーリングにする
//! (task 4394 の方針)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler, QUEUE_RETRY_AFTER_SECS};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const CANONICAL: &str = "denno-test";

/// 同時実行上限 (サーバのコンパイル時定数)。前提が変わったら明示的に落とす。
const ACTIVE: usize = 4;

/// ダミーモデルのコンテキスト長。
const CTX: usize = 1024;

/// 1 応答を待つ上限 (ハング検出)。
const IO_TIMEOUT: Duration = Duration::from_secs(20);

/// 状態遷移 (回収・idle) の上限。
const SETTLE: Duration = Duration::from_secs(15);

/// 飽和 / drain 拒否が「即座」に返ることを示す上限。
const FAIL_FAST: Duration = Duration::from_secs(5);

/// レート制限の補充待ちの上限 (rpm=60 なら 1 秒で 1 トークン)。
const REFILL_BUDGET: Duration = Duration::from_secs(10);

/// `/metrics` の完了 / 打ち切り計数はプロセス全体の static カウンタで、同じ
/// テストバイナリ内の全テストが共有する。差分で読む前提を守るため 1 本ずつ
/// 直列に走らせる (ゲートは `--test-threads=1` だが、単体実行でも安全にする)。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// 合成バックエンド
// ---------------------------------------------------------------------------

/// decode の `forward` をテストが凍結・解放できるゲート。
///
/// 生成長を長く (数百トークン) して 1 step を短くしておくことで、ワーカーが
/// 受付ループを回り続け、複数リクエストが同時に in-flight になる。テストが
/// `freeze()` した後は次の decode forward がここで止まり、`release()` で
/// 一斉に再開する。固定 sleep で状態を作らないための同期点。
#[derive(Default)]
struct Gate {
    frozen: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
}

impl Gate {
    fn freeze(&self) {
        *self.frozen.lock().unwrap() = true;
    }

    fn release(&self) {
        *self.frozen.lock().unwrap() = false;
        self.cv.notify_all();
    }

    fn wait(&self) {
        let mut frozen = self.frozen.lock().unwrap();
        self.entered.fetch_add(1, Ordering::SeqCst);
        while *frozen {
            frozen = self.cv.wait(frozen).unwrap();
        }
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }
}

/// 1 decode step の遅延。生成長 (`GEN_TOKENS`) と組み合わせて、受付ループが
/// 複数リクエストを pull できる時間窓を作る。
const DECODE_DELAY: Duration = Duration::from_micros(500);

/// 保持用の生成長 (prompt + これが CTX に収まること)。
const GEN_TOKENS: usize = 800;

/// decode がゲートで止まる合成モデル。EOS を出さないので生成は必ず
/// `max_tokens` で止まる。
struct GateModel {
    gate: Arc<Gate>,
    ctx: usize,
}

impl Model for GateModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        // prefill (cache が空) は通し、decode だけゲートで止める。これで
        // 「受付・prefill 済みで decode 中の Run」を決定的に作れる (スロットは
        // 既に確保済み)。
        if !cache.is_empty() {
            self.gate.wait();
            std::thread::sleep(DECODE_DELAY);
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

fn app_with_model(model: Box<dyn Model>, max_queue: usize) -> Arc<AppState> {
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

fn gated_app(max_queue: usize) -> (Arc<AppState>, Arc<Gate>) {
    let gate = Arc::new(Gate::default());
    let state = app_with_model(
        Box::new(GateModel {
            gate: gate.clone(),
            ctx: CTX,
        }),
        max_queue,
    );
    (state, gate)
}

/// 実 TCP ポート (127.0.0.1) で serve する。
async fn serve(state: Arc<AppState>, limiter: RateLimiter) -> std::net::SocketAddr {
    let app: Router = denno_server::router_with_rate_limit(state, CorsConfig::default(), limiter);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (Connection: close で 1 応答を読み切る)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    AnthropicMessages,
    OpenAiChat,
    OllamaChat,
}

const ROUTES: [Route; 3] = [
    Route::AnthropicMessages,
    Route::OpenAiChat,
    Route::OllamaChat,
];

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

    /// プロンプトは必ず複数トークンにする (prefill と decode を区別できる)。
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
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    elapsed: Duration,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "本文が JSON でない ({e}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn retry_after(&self) -> u64 {
        let raw = self
            .header("retry-after")
            .unwrap_or_else(|| panic!("応答に Retry-After が無い: {:?}", self.text()));
        assert!(
            !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) && raw.as_bytes()[0] != b'0',
            "Retry-After が正の整数秒の形式でない: {raw:?}"
        );
        raw.parse::<u64>().expect("Retry-After が u64 でない")
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_chunked(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = find_subslice(raw, b"\r\n") else {
            break;
        };
        let line = std::str::from_utf8(&raw[..pos]).expect("chunk サイズ行が UTF-8 でない");
        let size_str = line.split(';').next().unwrap().trim();
        let size = usize::from_str_radix(size_str, 16)
            .unwrap_or_else(|_| panic!("chunk サイズが不正: {line:?}"));
        raw = &raw[pos + 2..];
        if size == 0 {
            break;
        }
        assert!(raw.len() >= size + 2, "chunk 本文が途中で切れた");
        out.extend_from_slice(&raw[..size]);
        assert_eq!(&raw[size..size + 2], b"\r\n", "chunk の終端が CRLF でない");
        raw = &raw[size + 2..];
    }
    out
}

fn parse_reply(raw: &[u8]) -> Reply {
    let head_end = find_subslice(raw, b"\r\n\r\n").expect("応答ヘッダの終端が無い");
    let head = std::str::from_utf8(&raw[..head_end]).expect("応答ヘッダが UTF-8 でない");
    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("ステータス行が無い");
    assert!(
        status_line.starts_with("HTTP/1.1 "),
        "ステータス行が HTTP/1.1 でない: {status_line:?}"
    );
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("ステータスコードが読めない: {status_line:?}"))
        .parse()
        .unwrap_or_else(|_| panic!("ステータスコードが読めない: {status_line:?}"));
    let mut headers = Vec::new();
    for line in lines {
        let (k, v) = line
            .split_once(':')
            .unwrap_or_else(|| panic!("ヘッダ行が不正: {line:?}"));
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let raw_body = &raw[head_end + 4..];
    let chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.eq_ignore_ascii_case("chunked"));
    let body = if chunked {
        decode_chunked(raw_body)
    } else {
        raw_body.to_vec()
    };
    Reply {
        status,
        headers,
        body,
        elapsed: Duration::ZERO,
    }
}

fn request_bytes(path: &str, body: &Value) -> Vec<u8> {
    let payload = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .into_bytes()
}

async fn connect(addr: std::net::SocketAddr) -> TcpStream {
    tokio::time::timeout(IO_TIMEOUT, TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない")
}

async fn read_all(stream: &mut TcpStream) -> Vec<u8> {
    let mut raw = Vec::new();
    tokio::time::timeout(IO_TIMEOUT, stream.read_to_end(&mut raw))
        .await
        .unwrap_or_else(|_| panic!("{IO_TIMEOUT:?} 以内に応答が読み切れない"))
        .expect("応答の読み取りに失敗");
    raw
}

/// POST して 1 応答を読み切る。
async fn post(addr: std::net::SocketAddr, route: Route, stream: bool, max_tokens: usize) -> Reply {
    let t0 = Instant::now();
    let mut conn = connect(addr).await;
    conn.write_all(&request_bytes(
        route.path(),
        &route.body(stream, max_tokens),
    ))
    .await
    .expect("リクエスト送信に失敗");
    conn.flush().await.unwrap();
    let raw = read_all(&mut conn).await;
    let mut reply = parse_reply(&raw);
    reply.elapsed = t0.elapsed();
    reply
}

async fn post_value(addr: std::net::SocketAddr, path: &str, body: &Value) -> Reply {
    let t0 = Instant::now();
    let mut conn = connect(addr).await;
    conn.write_all(&request_bytes(path, body))
        .await
        .expect("リクエスト送信に失敗");
    conn.flush().await.unwrap();
    let raw = read_all(&mut conn).await;
    let mut reply = parse_reply(&raw);
    reply.elapsed = t0.elapsed();
    reply
}

/// 接続を張ってリクエストだけ送る (応答は読まない。キャンセル用)。
async fn open_request(addr: std::net::SocketAddr, route: Route, max_tokens: usize) -> TcpStream {
    let mut conn = connect(addr).await;
    conn.write_all(&request_bytes(route.path(), &route.body(true, max_tokens)))
        .await
        .expect("リクエスト送信に失敗");
    conn.flush().await.unwrap();
    conn
}

async fn get(addr: std::net::SocketAddr, uri: &str) -> Reply {
    let mut conn = connect(addr).await;
    let req = format!("GET {uri} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    conn.write_all(req.as_bytes()).await.unwrap();
    conn.flush().await.unwrap();
    let raw = read_all(&mut conn).await;
    parse_reply(&raw)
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
    let deadline = Instant::now() + SETTLE;
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!(
        "in_flight が {want} にならない: in_flight={} pending={} stats={:?}",
        state.scheduler.in_flight(),
        state.scheduler.pending(),
        state.scheduler.stats()
    );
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

fn slot_reserved_total(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

fn assert_slots_released(state: &AppState, ctx: &str) {
    let busy = slot_busy(state);
    let reserved = slot_reserved_total(state);
    assert_eq!(busy, 0, "{ctx}: busy スロットが残った ({busy})");
    assert_eq!(reserved, 0, "{ctx}: 予約トークンが残った ({reserved})");
}

// ---------------------------------------------------------------------------
// 封筒の検証
// ---------------------------------------------------------------------------

/// レート制限 429 のプロトコル別封筒。`Retry-After` は別途検証する。
fn assert_rate_limited(route: Route, reply: &Reply) {
    let ctx = format!("{} 429", route.label());
    assert_eq!(reply.status, 429, "{ctx}: body = {:?}", reply.text());
    let v = reply.json();
    let msg = match route {
        Route::AnthropicMessages => {
            assert_eq!(v["type"], "error", "{ctx}: body = {v}");
            assert_eq!(v["error"]["type"], "rate_limit_error", "{ctx}: body = {v}");
            assert_eq!(
                v["error"]["code"], "rate_limit_exceeded",
                "{ctx}: body = {v}"
            );
            v["error"]["message"].as_str().unwrap_or("").to_string()
        }
        Route::OpenAiChat => {
            assert_eq!(v["error"]["type"], "rate_limit_error", "{ctx}: body = {v}");
            assert_eq!(
                v["error"]["code"], "rate_limit_exceeded",
                "{ctx}: body = {v}"
            );
            v["error"]["message"].as_str().unwrap_or("").to_string()
        }
        Route::OllamaChat => {
            assert_eq!(
                v.as_object().map(|o| o.len()),
                Some(1),
                "{ctx}: Ollama 封筒は error 1 キー: {v}"
            );
            v["error"].as_str().unwrap_or("").to_string()
        }
    };
    assert!(
        msg.contains("retry after"),
        "{ctx}: 理由文に retry after が無い: {msg:?}"
    );
    let secs = reply.retry_after();
    assert!(secs >= 1, "{ctx}: Retry-After が 0");
    assert!(
        msg.contains(&format!("retry after {secs}s")),
        "{ctx}: ヘッダ ({secs}s) と本文が一致しない: {msg:?}"
    );
}

/// キュー満杯の拒否封筒 (プロトコル別) + `Retry-After: 1`。
fn assert_queue_full(route: Route, reply: &Reply) {
    let ctx = format!("{} キュー満杯", route.label());
    assert_ne!(reply.status, 500, "{ctx}: 500 に化けた: {:?}", reply.text());
    let v = reply.json();
    match route {
        Route::AnthropicMessages => {
            assert_eq!(reply.status, 503, "{ctx}: body = {v}");
            assert_eq!(v["type"], "error", "{ctx}: body = {v}");
            assert_eq!(v["error"]["type"], "overloaded_error", "{ctx}: body = {v}");
        }
        Route::OpenAiChat => {
            assert_eq!(reply.status, 429, "{ctx}: body = {v}");
            assert_eq!(
                v["error"]["type"], "rate_limit_exceeded",
                "{ctx}: body = {v}"
            );
        }
        Route::OllamaChat => {
            assert_eq!(reply.status, 503, "{ctx}: body = {v}");
            assert_eq!(
                v.as_object().map(|o| o.len()),
                Some(1),
                "{ctx}: Ollama 封筒は error 1 キー: {v}"
            );
            assert!(v["error"].is_string(), "{ctx}: body = {v}");
        }
    }
    assert_eq!(
        reply.retry_after(),
        QUEUE_RETRY_AFTER_SECS,
        "{ctx}: Retry-After が契約と違う"
    );
}

/// drain 中の新規要求は全経路 503 (Retry-After 無し)。OpenAI は
/// `overloaded_error` が `server_error` に寄る。
fn assert_drain_rejected(route: Route, reply: &Reply) {
    let ctx = format!("{} drain 拒否", route.label());
    assert_eq!(reply.status, 503, "{ctx}: body = {:?}", reply.text());
    let v = reply.json();
    match route {
        Route::AnthropicMessages => {
            assert_eq!(v["type"], "error", "{ctx}: body = {v}");
            assert_eq!(v["error"]["type"], "overloaded_error", "{ctx}: body = {v}");
        }
        Route::OpenAiChat => {
            assert_eq!(v["error"]["type"], "server_error", "{ctx}: body = {v}");
            assert!(v["error"]["param"].is_null(), "{ctx}: body = {v}");
        }
        Route::OllamaChat => {
            assert_eq!(
                v.as_object().map(|o| o.len()),
                Some(1),
                "{ctx}: Ollama 封筒は error 1 キー: {v}"
            );
            assert!(v["error"].is_string(), "{ctx}: body = {v}");
        }
    }
    assert!(
        reply.header("retry-after").is_none(),
        "{ctx}: drain の 503 に Retry-After が付いた"
    );
}

fn assert_ok(ctx: &str, reply: &Reply) {
    assert_eq!(
        reply.status,
        200,
        "{ctx}: body = {:?}",
        String::from_utf8_lossy(&reply.body)
    );
    let v = reply.json();
    assert!(v.get("error").is_none(), "{ctx}: 正常応答に error: {v}");
}

// ---------------------------------------------------------------------------
// /metrics の読み取り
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Snap {
    in_flight: u64,
    queued: u64,
    completed: u64,
    aborted_timeout: u64,
    aborted_disconnected: u64,
    aborted_error: u64,
}

async fn snapshot(addr: std::net::SocketAddr) -> Snap {
    let m = get(addr, "/metrics").await.text();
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

// ---------------------------------------------------------------------------
// 1. トークンバケット: バースト枯渇 -> 429 -> 補充後に回復、漏れなし
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn token_bucket_burst_429_then_recovers_without_leaking() {
    let _serial = SERIAL.lock().await;

    // rpm=60 (1 token/sec) / burst=2。枯渇後は 1 秒で 1 トークン回復する。
    let limiter = RateLimiter::from_config(RateLimitConfig::new(60, Some(2)));
    assert!(limiter.is_enabled());
    let state = app_with_model(Box::new(DummyModel), 8);
    let addr = serve(state.clone(), limiter).await;

    // バースト 2 本は 200。
    for i in 0..2 {
        let reply = post(addr, Route::AnthropicMessages, false, 4).await;
        assert_ok(&format!("burst #{i}"), &reply);
    }

    // 枯渇: 3 経路とも 429 + プロトコル別封筒 + Retry-After。
    for route in ROUTES {
        let reply = post(addr, route, false, 4).await;
        assert_rate_limited(route, &reply);
        assert!(
            reply.elapsed < FAIL_FAST,
            "{}: 429 に {:?} かかった",
            route.label(),
            reply.elapsed
        );
    }

    // 拒否は受付に到達しない: スロット予約も in_flight も動かない。
    wait_idle(&state).await;
    assert_slots_released(&state, "429 直後");

    // 補充後に回復する (期限付きポーリング。固定 sleep は使わない)。
    let deadline = Instant::now() + REFILL_BUDGET;
    let mut recovered = false;
    while Instant::now() < deadline {
        let reply = post(addr, Route::OpenAiChat, false, 4).await;
        if reply.status == 200 {
            assert_ok("補充後", &reply);
            recovered = true;
            break;
        }
        assert_eq!(
            reply.status,
            429,
            "補充待ちの応答が 429/200 以外: {:?}",
            reply.text()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(recovered, "{REFILL_BUDGET:?} 以内にバケットが補充されない");

    wait_idle(&state).await;
    assert_slots_released(&state, "回復後");
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
}

// ---------------------------------------------------------------------------
// 2. キュー飽和: max-pending 拒否 -> native 封筒 -> 解放後に 200
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_saturation_rejects_cleanly_and_recovers_after_drain() {
    let _serial = SERIAL.lock().await;
    assert_eq!(
        Scheduler::max_active_sessions(),
        ACTIVE,
        "同時実行上限の契約が変わっている"
    );

    let (state, gate) = gated_app(1);
    let addr = serve(state.clone(), RateLimiter::disabled()).await;

    // 4 本で全スロットを埋める。生成を長くしてあるので、ワーカーが受付ループを
    // 回っている間に 4 本とも in-flight になる。キュー容量が小さいので、
    // 1 本ずつ受付を確認してから次を送る (同時バーストは容量 1 で弾かれる)。
    let mut held = Vec::new();
    let fill = [
        Route::AnthropicMessages,
        Route::OpenAiChat,
        Route::OllamaChat,
        Route::AnthropicMessages,
    ];
    for (i, route) in fill.into_iter().enumerate() {
        held.push(tokio::spawn(post(addr, route, false, GEN_TOKENS)));
        wait_in_flight(&state, i + 1).await;
    }
    wait_in_flight(&state, ACTIVE).await;
    // 4 本そろったところで decode を凍結し、状態を固定する。
    gate.freeze();
    wait_until("gate に decode forward が到達しない", || {
        gate.entered() >= 1
    })
    .await;

    // 待ち行列を 1 本で満たす。
    let queued = tokio::spawn(post(addr, Route::OpenAiChat, false, GEN_TOKENS));
    wait_pending(&state, 1).await;

    // 飽和: 3 経路とも待たされずに拒否封筒 + Retry-After: 1。
    for route in ROUTES {
        let reply = post(addr, route, false, 4).await;
        assert_queue_full(route, &reply);
        assert!(
            reply.elapsed < FAIL_FAST,
            "{}: 飽和拒否に {:?} かかった",
            route.label(),
            reply.elapsed
        );
    }
    // 拒否はキュー容量もスロットも消費しない。
    assert_eq!(state.scheduler.pending(), 1, "拒否がキュー容量を消費した");
    assert_eq!(state.scheduler.in_flight(), ACTIVE);

    // 解放 -> 受付済み 5 本はすべて 200 で完走する。
    gate.release();
    for (i, h) in held.into_iter().enumerate() {
        let reply = h.await.expect("保持中の要求が panic");
        assert_ok(&format!("保持中 #{i}"), &reply);
    }
    let reply = queued.await.expect("待ち行列の要求が panic");
    assert_ok("待ち行列", &reply);

    wait_idle(&state).await;
    assert_slots_released(&state, "解放後");

    // 後続要求は 200 (飢餓しない)。
    let reply = post(addr, Route::OllamaChat, false, 4).await;
    assert_ok("解放後の後続", &reply);
    wait_idle(&state).await;
    assert_slots_released(&state, "後続完了後");
}

// ---------------------------------------------------------------------------
// 3. graceful drain: 進行中ストリームは完走、新規は即 503、最後は全ゼロ
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graceful_drain_while_streaming_rejects_new_and_finishes_inflight() {
    let _serial = SERIAL.lock().await;

    let (state, gate) = gated_app(8);
    let addr = serve(state.clone(), RateLimiter::disabled()).await;

    // 3 経路のストリーミングを進行中にする。
    let mut inflight = Vec::new();
    for route in ROUTES {
        inflight.push(tokio::spawn(post(addr, route, true, GEN_TOKENS)));
    }
    wait_in_flight(&state, ROUTES.len()).await;
    gate.freeze();
    wait_until("gate に decode forward が到達しない", || {
        gate.entered() >= 1
    })
    .await;

    // drain 開始 (シグナル経路と同じ 1 呼び出し)。
    state.scheduler.lifecycle().begin_drain();

    // /ready は即 503 status=draining。/health (liveness) は 200 のまま。
    let ready = get(addr, "/ready").await;
    assert_eq!(ready.status, 503, "/ready が 503 でない");
    let body = ready.json();
    assert_eq!(body["status"], "draining", "/ready = {body}");
    assert_eq!(body["draining"], true, "/ready = {body}");
    let health = get(addr, "/health").await;
    assert_eq!(health.status, 200, "/health が 200 でない");

    // 新規 POST は 6 経路すべて即 503 (Retry-After 無し)。
    for (path, body) in inference_requests() {
        let reply = post_value(addr, path, &body).await;
        let route = match path {
            "/v1/messages" => Route::AnthropicMessages,
            "/v1/chat/completions" | "/v1/completions" => Route::OpenAiChat,
            _ => Route::OllamaChat,
        };
        assert_drain_rejected(route, &reply);
        assert!(
            reply.elapsed < FAIL_FAST,
            "{path}: drain 拒否に {:?} かかった",
            reply.elapsed
        );
    }

    // 実際の drain 待ち (lifecycle::wait_for_idle) を並行に走らせる。
    let st = state.clone();
    let waiter = tokio::spawn(async move {
        let is_idle = move || st.scheduler.pending() == 0 && st.scheduler.in_flight() == 0;
        denno_server::wait_for_idle(is_idle, Duration::from_secs(10), Duration::from_millis(5))
            .await
    });

    // 進行中を解放 -> 完走。
    gate.release();
    assert!(
        waiter.await.expect("drain 待ちが panic"),
        "進行中が完走したのに drain 待ちが false"
    );
    for (i, h) in inflight.into_iter().enumerate() {
        let reply = h.await.expect("進行中の要求が panic");
        let route = ROUTES[i];
        assert_eq!(
            reply.status,
            200,
            "{}: drain 中に進行中が失敗: {:?}",
            route.label(),
            reply.text()
        );
        let text = reply.text();
        assert!(!text.is_empty(), "{}: ストリーム本文が空", route.label());
        assert!(
            !text.contains("\"error\""),
            "{}: ストリームに error が混ざった: {text}",
            route.label()
        );
        match route {
            Route::AnthropicMessages => assert!(
                text.contains("message_stop"),
                "anthropic: message_stop が無い: {text}"
            ),
            Route::OpenAiChat => assert!(text.contains("[DONE]"), "openai: [DONE] が無い: {text}"),
            Route::OllamaChat => assert!(
                text.contains("\"done\":true"),
                "ollama: done=true が無い: {text}"
            ),
        }
    }

    // 最終状態: すべてゼロ。
    wait_idle(&state).await;
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
    assert_slots_released(&state, "drain 完了後");
}

/// drain 中に投げる推論要求の一覧 (6 経路。ストリーム指定も混ぜる)。
fn inference_requests() -> Vec<(&'static str, Value)> {
    vec![
        (
            "/v1/messages",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "t0 t1"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false,
            }),
        ),
        (
            "/v1/messages",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "t0 t1"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": true,
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "t0 t1"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false,
            }),
        ),
        (
            "/v1/completions",
            json!({
                "model": CANONICAL,
                "prompt": "t0 t1",
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": true,
            }),
        ),
        (
            "/api/chat",
            json!({
                "model": CANONICAL,
                "messages": [{"role": "user", "content": "t0 t1"}],
                "stream": false,
                "options": {"num_predict": 4, "temperature": 0.0},
            }),
        ),
        (
            "/api/generate",
            json!({
                "model": CANONICAL,
                "prompt": "t0 t1",
                "stream": false,
                "options": {"num_predict": 4, "temperature": 0.0},
            }),
        ),
    ]
}

// ---------------------------------------------------------------------------
// 4. 背圧下の混在プロトコル同時キャンセル: スロットも計数も壊れない
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mixed_protocol_cancellations_under_backpressure_leak_nothing() {
    let _serial = SERIAL.lock().await;

    let (state, gate) = gated_app(1);
    let addr = serve(state.clone(), RateLimiter::disabled()).await;

    // 計数は static (プロセス共有) なので差分で読む。
    let before = snapshot(addr).await;

    // 4 本を進行中にし、1 本を待ち行列に積む。キュー容量が 1 なので 1 本ずつ
    // 受付を確認してから次を送る。
    let mut conns = Vec::new();
    let fill = [
        Route::AnthropicMessages,
        Route::OpenAiChat,
        Route::OllamaChat,
        Route::AnthropicMessages,
    ];
    for (i, route) in fill.into_iter().enumerate() {
        conns.push(open_request(addr, route, GEN_TOKENS).await);
        wait_in_flight(&state, i + 1).await;
    }
    gate.freeze();
    wait_until("gate に decode forward が到達しない", || {
        gate.entered() >= 1
    })
    .await;

    let queued = open_request(addr, Route::OpenAiChat, GEN_TOKENS).await;
    wait_pending(&state, 1).await;

    // 飽和の追加要求は拒否され、キュー容量を消費しない。
    let rejected = post(addr, Route::OpenAiChat, true, 4).await;
    assert_queue_full(Route::OpenAiChat, &rejected);
    assert_eq!(state.scheduler.pending(), 1);

    // 受信側を同時に drop する (TCP 切断 = クライアント切断)。
    drop(conns);
    drop(queued);

    // ワーカーを解放 -> ステップ境界スイープが切断済み Run を回収する。
    gate.release();
    wait_idle(&state).await;

    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が残った");
    assert_eq!(state.scheduler.pending(), 0, "pending が残った");
    assert_slots_released(&state, "同時キャンセル後");

    // /metrics のゲージと計数が壊れていない。
    let after = snapshot(addr).await;
    assert_eq!(after.in_flight, 0, "in_flight ゲージが 0 でない: {after:?}");
    assert_eq!(after.queued, 0, "queued ゲージが 0 でない: {after:?}");

    let accepted = (ACTIVE + 1) as u64; // 4 active + 1 queued
    let completed = after.completed - before.completed;
    let disconnected = after.aborted_disconnected - before.aborted_disconnected;
    let timeout = after.aborted_timeout - before.aborted_timeout;
    let error = after.aborted_error - before.aborted_error;
    assert_eq!(
        completed + disconnected + timeout + error,
        accepted,
        "計数の差分が受付数と一致しない: completed={completed} disconnected={disconnected} \
         timeout={timeout} error={error} accepted={accepted}"
    );
    assert_eq!(completed, 0, "キャンセルが完了として数えられた: {after:?}");
    assert_eq!(
        disconnected, accepted,
        "切断として数えられていない: {after:?}"
    );
}
