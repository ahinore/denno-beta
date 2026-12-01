//! task 3599: 配信中に停止シグナルを受けたときの in-flight 契約。
//!
//! task 3149 (`full_lifecycle_drain_3149.rs`) は 1 本のライフサイクルで
//! 層の優先順を固定し、task 2774 (`shutdown_drain_edges_2774.rs`) は
//! 進行中 2 本 + 冪等性を見る。本ファイルはそれらを繰り返さず、
//! **N 本 (N = 1 / 8 / 32) を 3 系統 (Anthropic / OpenAI / Ollama) の
//! ストリーム + 非ストリームで同時に走らせ、停止のタイミングを 3 点
//! (最初のトークン前 / ストリーム中盤 / 最後のチャンク) で変える** 行列を固定する。
//!
//! 検査する契約:
//! - パニックしない (クライアントタスク / axum::serve タスクの join が Ok)。
//! - 非ストリームは完全な 200 本文、または文書化されたエラー (503/429 の
//!   JSON 封筒)。途中で切れた 200 は無い。
//! - ストリームは系統ごとの終端イベントまで届く
//!   (OpenAI = `data: [DONE]`、Anthropic = `event: message_stop`、
//!   Ollama = `done: true` の NDJSON 行)。半端なイベントは無い。
//! - 停止開始後の新規要求はストリームを開かず即座に拒否される
//!   (503 + JSON 封筒 + `draining`、`Retry-After` 無し)。listener が既に
//!   閉じていた場合は接続拒否も「きれいな拒否」として許容し、どちらを
//!   観測したかを記録する。
//! - サーバタスクはホスト速度に依存しない上限 (ハング検出専用の 120 s)
//!   以内に終わる。
//!
//! 停止経路は `drain_on_signal` と同じ順序を公開 API で再現する
//! (実装は private かつ OS シグナル待ちなので、既存テストと同じ流儀):
//! 1. `Lifecycle::begin_drain` — 以後の生成要求は 503
//! 2. `wait_for_idle` で pending / in_flight が 0 になるまで待つ
//! 3. 返ると axum の graceful shutdown が listener を閉じ、残接続を待つ
//!
//! 決定論性: 固定 sleep でタイミングを作らず、モデルの forward 回数
//! (`calls`) とスケジューラ会計 (`pending` / `in_flight`) を期限付きで
//! ポーリングして停止点を決める。モデルは EOS を出さず 1 forward ごとに
//! 短い delay を挟むので、生成は停止点まで必ず継続する。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
use tokio::sync::{oneshot, Notify};
use tokio::time::{sleep, timeout};

/// 1 forward あたりの delay。
const DELAY_MS: u64 = 3;
/// 1 リクエストの生成上限 (N=32 でも全体が 1 s 未満になる長さ)。
const MAX_TOKENS: usize = 24;
/// ハング検出専用の上限。ホスト速度の上限ではなく「止まったら失敗」の番犬。
const WAIT: Duration = Duration::from_secs(120);
/// drain の待ち上限。生成は WAIT より十分短いが、並列負荷でも余裕を持たせる。
const DRAIN_TIMEOUT: Duration = Duration::from_secs(60);
/// キュー容量。N=32 をすべて受付させる。
const QUEUE_DEPTH: usize = 64;
/// 停止開始後の拒否を「即座」とみなす上限。
const IMMEDIATE: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// モデル / state
// ---------------------------------------------------------------------------

/// EOS を出さず forward ごとに sleep するモデル。`calls` で生成の進みを観測する。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
    calls: Arc<AtomicUsize>,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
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

fn test_state(calls: Arc<AtomicUsize>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(DELAY_MS),
        ctx: 512,
        calls,
    });
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), QUEUE_DEPTH);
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

// ---------------------------------------------------------------------------
// サーバ: drain_on_signal と同じ順序で停止する
// ---------------------------------------------------------------------------

struct Harness {
    addr: std::net::SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    stopped: Arc<Notify>,
    idle_ok: Arc<AtomicBool>,
    join: tokio::task::JoinHandle<()>,
}

impl Harness {
    fn signal(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }

    /// 停止要求からサーバタスクの終了までを測って返す。
    async fn shutdown(mut self) -> Duration {
        let started = Instant::now();
        self.signal();
        timeout(WAIT, self.stopped.notified())
            .await
            .expect("drain が期限までに空にならなかった");
        timeout(WAIT, self.join)
            .await
            .expect("axum::serve が drain 後に終了しなかった")
            .expect("axum::serve タスクがパニックした");
        let elapsed = started.elapsed();
        assert!(
            self.idle_ok.load(Ordering::SeqCst),
            "drain が pending/in_flight を空にできなかった"
        );
        elapsed
    }
}

async fn start(state: Arc<AppState>) -> Harness {
    let app: Router = denno_server::router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, rx) = oneshot::channel::<()>();
    let stopped = Arc::new(Notify::new());
    let stopped_in_future = stopped.clone();
    let idle_ok = Arc::new(AtomicBool::new(false));
    let idle_ok_in_future = idle_ok.clone();
    let drain_state = state.clone();
    let join = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
                // 1. SIGTERM 相当: 以後の生成要求は 503。
                let lc = drain_state.scheduler.lifecycle().clone();
                lc.begin_drain();
                // 2. キュー待ち + 進行中が 0 になるまで待つ。
                let idle = denno_server::wait_for_idle(
                    || {
                        drain_state.scheduler.pending() == 0
                            && drain_state.scheduler.in_flight() == 0
                    },
                    DRAIN_TIMEOUT,
                    Duration::from_millis(5),
                )
                .await;
                idle_ok_in_future.store(idle, Ordering::SeqCst);
                stopped_in_future.notify_one();
                // 3. 返ると axum が listener を閉じ、残接続の終了を待つ。
            })
            .await
            .expect("axum::serve が失敗した");
    });
    Harness {
        addr,
        stop: Some(stop),
        stopped,
        idle_ok,
        join,
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP ヘルパ
// ---------------------------------------------------------------------------

struct Resp {
    status: u16,
    headers: String,
    body: Vec<u8>,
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

    fn text(&self) -> String {
        String::from_utf8(self.body.clone()).expect("応答本文が妥当な UTF-8 でない")
    }

    fn json(&self, what: &str) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が JSON でない ({e}): {:?}", self.text()))
    }
}

fn parse_resp(raw: &[u8]) -> Resp {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| {
            panic!(
                "HTTP ヘッダとボディの区切りが無い: {:?}",
                String::from_utf8_lossy(raw)
            )
        });
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("ステータス行が不正: {status_line}"));
    let headers = lines.collect::<Vec<_>>().join("\n").to_ascii_lowercase();
    let mut body = raw[split + 4..].to_vec();
    if headers.contains("transfer-encoding: chunked") {
        body = dechunk(&body);
    }
    Resp {
        status,
        headers,
        body,
    }
}

/// HTTP/1.1 chunked のボディを実体バイト列へ戻す。
fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = b
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk サイズ行が壊れている (半端なチャンク)");
        let size_str = std::str::from_utf8(&b[..line_end]).expect("chunk サイズ行が UTF-8 でない");
        let size = usize::from_str_radix(size_str.split(';').next().unwrap().trim(), 16)
            .expect("chunk サイズが 16 進でない");
        b = &b[line_end + 2..];
        if size == 0 {
            break;
        }
        assert!(b.len() >= size + 2, "chunk 本体が途中で切れている");
        out.extend_from_slice(&b[..size]);
        assert_eq!(&b[size..size + 2], b"\r\n", "chunk 終端が CRLF でない");
        b = &b[size + 2..];
    }
    out
}

fn request_bytes(method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(b) = body {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    req.into_bytes()
}

/// 1 要求を送り、応答全体を期限付きで読む。
async fn send(addr: std::net::SocketAddr, path: &str, body: Option<&str>) -> std::io::Result<Resp> {
    send_req(addr, "POST", path, body).await
}

async fn send_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> std::io::Result<Resp> {
    let mut s = TcpStream::connect(addr).await?;
    s.write_all(&request_bytes(method, path, body)).await?;
    s.flush().await?;
    let mut raw = Vec::new();
    timeout(WAIT, s.read_to_end(&mut raw))
        .await
        .expect("HTTP 応答が完了しない (hang)")
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    // 応答ヘッダが 1 バイトも無い / 途中で切れた場合は「応答前の close」として
    // io エラーにする (graceful shutdown が idle 接続を閉じる正常経路)。
    if !raw.windows(4).any(|w| w == b"\r\n\r\n") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "応答ヘッダが揃う前に接続が閉じた",
        ));
    }
    Ok(parse_resp(&raw))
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

#[derive(Clone, Copy, Debug)]
struct Spec {
    family: Family,
    stream: bool,
}

impl Spec {
    fn path(self) -> &'static str {
        match self.family {
            Family::Anthropic => "/v1/messages",
            Family::OpenAi => "/v1/chat/completions",
            Family::Ollama => "/api/chat",
        }
    }

    fn body(self) -> String {
        match self.family {
            Family::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "stream": self.stream,
                "messages": [{"role": "user", "content": "t0"}]
            }),
            Family::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "stream": self.stream,
                "messages": [{"role": "user", "content": "t0"}]
            }),
            Family::Ollama => json!({
                "model": "denno-test",
                "stream": self.stream,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": MAX_TOKENS}
            }),
        }
        .to_string()
    }
}

/// 3 系統 × stream/非 stream を巡回する混合集合。
fn mix(n: usize) -> Vec<Spec> {
    let cycle = [
        Spec {
            family: Family::Anthropic,
            stream: true,
        },
        Spec {
            family: Family::OpenAi,
            stream: false,
        },
        Spec {
            family: Family::Ollama,
            stream: true,
        },
        Spec {
            family: Family::Anthropic,
            stream: false,
        },
        Spec {
            family: Family::OpenAi,
            stream: true,
        },
        Spec {
            family: Family::Ollama,
            stream: false,
        },
    ];
    (0..n).map(|i| cycle[i % cycle.len()]).collect()
}

// ---------------------------------------------------------------------------
// 本文検証
// ---------------------------------------------------------------------------

/// 非ストリームの完全な 200 本文を系統ごとに検査する。
fn assert_nonstream_complete(spec: Spec, resp: &Resp) {
    if resp.status != 200 {
        assert_documented_error(spec, resp);
        return;
    }
    assert!(
        !resp.content_type().contains("event-stream") && !resp.content_type().contains("ndjson"),
        "{spec:?}: 非ストリーム要求がストリームを返した (content-type = {})",
        resp.content_type()
    );
    let v = resp.json("非ストリーム本文");
    match spec.family {
        Family::Anthropic => {
            assert_eq!(v["type"], "message", "body = {v}");
            assert_eq!(v["stop_reason"], "max_tokens", "body = {v}");
            assert!(v["content"].is_array(), "body = {v}");
            assert!(
                v["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
                "0 トークンで終わった: body = {v}"
            );
        }
        Family::OpenAi => {
            assert_eq!(v["object"], "chat.completion", "body = {v}");
            assert_eq!(v["choices"][0]["finish_reason"], "length", "body = {v}");
            assert!(
                v["choices"][0]["message"]["content"].is_string(),
                "body = {v}"
            );
            assert!(
                v["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
                "0 トークンで終わった: body = {v}"
            );
        }
        Family::Ollama => {
            assert_eq!(v["done"], true, "body = {v}");
            assert!(v["message"]["content"].is_string(), "body = {v}");
        }
    }
}

/// 文書化されたエラー (JSON 封筒・ストリームでない・半端な本文でない)。
fn assert_documented_error(spec: Spec, resp: &Resp) {
    assert!(
        matches!(resp.status, 429 | 503),
        "{spec:?}: 想定外のステータス {} (200 か 429/503 のみ): {}",
        resp.status,
        resp.text()
    );
    let ct = resp.content_type();
    assert!(
        ct.starts_with("application/json"),
        "{spec:?}: エラーが JSON 封筒でない (content-type = {ct})"
    );
    assert!(
        !ct.contains("event-stream") && !ct.contains("ndjson"),
        "{spec:?}: エラーでストリームを開いている (content-type = {ct})"
    );
    let _ = resp.json("エラー封筒");
}

/// ストリームの完全な終端を系統ごとに検査する。半端なイベントは失敗。
fn assert_stream_complete(spec: Spec, resp: &Resp) {
    if resp.status != 200 {
        assert_documented_error(spec, resp);
        return;
    }
    let ct = resp.content_type();
    match spec.family {
        Family::Anthropic => {
            assert!(
                ct.starts_with("text/event-stream"),
                "Anthropic SSE の content-type が違う: {ct}"
            );
            let text = resp.text();
            assert!(
                text.ends_with("\n\n"),
                "SSE が空行で終わっていない: {text:?}"
            );
            let frames = sse_frames(&text);
            assert!(!frames.is_empty(), "SSE フレームが無い");
            let mut starts = 0usize;
            let mut deltas = 0usize;
            for (i, (event, data)) in frames.iter().enumerate() {
                let v: Value = serde_json::from_str(data)
                    .unwrap_or_else(|e| panic!("Anthropic data が JSON でない ({e}): {data:?}"));
                let ty = v["type"].as_str().unwrap_or_default();
                assert_eq!(
                    event.as_deref(),
                    Some(ty),
                    "event 行と data.type が不一致: {event:?} vs {ty:?}"
                );
                if ty == "message_start" {
                    starts += 1;
                }
                if ty == "content_block_delta" {
                    deltas += 1;
                }
                let last = i + 1 == frames.len();
                if last {
                    assert_eq!(
                        ty, "message_stop",
                        "終端イベントが message_stop でない: {v}"
                    );
                }
            }
            assert_eq!(starts, 1, "message_start が 1 回でない");
            assert!(deltas > 0, "content_block_delta が 1 つも無い");
        }
        Family::OpenAi => {
            assert!(
                ct.starts_with("text/event-stream"),
                "OpenAI SSE の content-type が違う: {ct}"
            );
            let text = resp.text();
            assert!(
                text.ends_with("data: [DONE]\n\n"),
                "終端が厳密に `data: [DONE]\\n\\n` でない。末尾: {:?}",
                &text[text.len().saturating_sub(64)..]
            );
            let frames = sse_frames(&text);
            let done = frames.iter().filter(|(_, d)| d == "[DONE]").count();
            assert_eq!(done, 1, "[DONE] が 1 回でない");
            assert_eq!(
                frames.last().map(|(_, d)| d.as_str()),
                Some("[DONE]"),
                "最後のフレームが [DONE] でない"
            );
            for (event, data) in &frames[..frames.len() - 1] {
                assert!(
                    event.is_none(),
                    "OpenAI SSE に event 行が混ざった: {event:?}"
                );
                let _: Value = serde_json::from_str(data)
                    .unwrap_or_else(|e| panic!("OpenAI data が JSON でない ({e}): {data:?}"));
            }
        }
        Family::Ollama => {
            assert!(
                ct.starts_with("application/x-ndjson"),
                "Ollama NDJSON の content-type が違う: {ct}"
            );
            let text = resp.text();
            assert!(
                text.ends_with('\n'),
                "NDJSON が改行で終わっていない: {text:?}"
            );
            let lines: Vec<&str> = text.split('\n').filter(|l| !l.is_empty()).collect();
            assert!(lines.len() >= 2, "NDJSON 行が少なすぎる: {lines:?}");
            let mut done = 0usize;
            for (i, line) in lines.iter().enumerate() {
                let v: Value = serde_json::from_str(line)
                    .unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {line:?}"));
                let is_done = v["done"].as_bool().unwrap_or(false);
                if is_done {
                    done += 1;
                    assert_eq!(i + 1, lines.len(), "done:true が最終行でない: {line:?}");
                }
            }
            assert_eq!(done, 1, "done:true が 1 回でない");
        }
    }
}

/// SSE を (event 行, data 行) の列へ分解する。コメント行は keep-alive のみ許容。
fn sse_frames(text: &str) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find("\n\n") {
        let frame = &rest[..pos];
        rest = &rest[pos + 2..];
        if frame.is_empty() {
            continue;
        }
        if frame.starts_with(':') {
            assert_eq!(frame, ": ping", "keep-alive 以外のコメント行: {frame:?}");
            continue;
        }
        let mut event = None;
        let mut data = None;
        for line in frame.lines() {
            if let Some(e) = line.strip_prefix("event: ") {
                event = Some(e.to_string());
            } else if let Some(d) = line.strip_prefix("data: ") {
                assert!(!d.is_empty(), "空の data 行: {frame:?}");
                assert!(data.is_none(), "1 フレームに data 行が複数: {frame:?}");
                data = Some(d.to_string());
            } else {
                panic!("未知の SSE 行: {line:?} (frame = {frame:?})");
            }
        }
        out.push((event, data.expect("data 行の無いフレーム")));
    }
    assert!(rest.is_empty(), "フレーム区切りの後に残りがある: {rest:?}");
    out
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
        sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: {} 秒以内に条件が満たされない", WAIT.as_secs());
}

/// 停止点。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trigger {
    /// 全要求が受付された直後 (まだトークンを待たない)。
    BeforeFirstToken,
    /// 生成のおよそ半分が進んだ時点。
    MidStream,
    /// 最後の数トークンだけが残った時点。
    LastChunk,
}

/// 停止点に達するまで待ち、そのときの forward 回数を返す。
async fn wait_for_trigger(
    trigger: Trigger,
    n: usize,
    calls: &Arc<AtomicUsize>,
    finished: &Arc<AtomicUsize>,
) -> usize {
    let total = n * MAX_TOKENS;
    let threshold = match trigger {
        Trigger::BeforeFirstToken => 0,
        Trigger::MidStream => total / 2,
        Trigger::LastChunk => total.saturating_sub(4 * n),
    };
    if threshold > 0 {
        let calls = calls.clone();
        let finished = finished.clone();
        wait_until("生成が停止点に達する", move || {
            calls.load(Ordering::SeqCst) >= threshold || finished.load(Ordering::SeqCst) >= n
        })
        .await;
    }
    calls.load(Ordering::SeqCst)
}

/// 1 ケースの観測値 (レポート用)。
#[derive(Debug)]
struct CaseObs {
    n: usize,
    trigger: Trigger,
    calls_at_signal: usize,
    in_flight_at_signal: usize,
    pending_at_signal: usize,
    shutdown: Duration,
    probes_rejected: usize,
    probes_refused: usize,
}

/// 1 ケース実行: N 本を投げ、停止点で drain し、全クライアントの終端を検査する。
async fn run_case(specs: Vec<Spec>, trigger: Trigger) -> CaseObs {
    let n = specs.len();
    let calls = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicUsize::new(0));
    let state = test_state(calls.clone());
    let mut h = start(state.clone()).await;
    let addr = h.addr;

    // クライアントを起動する。
    let mut clients = Vec::with_capacity(n);
    for spec in specs.iter().copied() {
        let finished = finished.clone();
        clients.push(tokio::spawn(async move {
            let body = spec.body();
            let resp = send(addr, spec.path(), Some(&body))
                .await
                .unwrap_or_else(|e| panic!("{spec:?}: 要求に失敗: {e}"));
            finished.fetch_add(1, Ordering::SeqCst);
            (spec, resp)
        }));
    }

    // 全要求が受付される (pending + in_flight == n) まで待つ。
    wait_until("全要求が受付される", || {
        state.scheduler.pending() + state.scheduler.in_flight() == n
    })
    .await;

    let calls_at_signal = wait_for_trigger(trigger, n, &calls, &finished).await;
    let in_flight_at_signal = state.scheduler.in_flight();
    let pending_at_signal = state.scheduler.pending();

    // --- SIGTERM 相当 ---
    h.signal();
    wait_until("drain 開始が反映される", || {
        state.scheduler.lifecycle().is_draining()
    })
    .await;

    // --- /ready は draining、/health は 200 のまま (listener が閉じた後は省略) ---
    match send_req(addr, "GET", "/ready", None).await {
        Ok(ready) => {
            assert_eq!(ready.status, 503, "drain 中の /ready: {}", ready.text());
            let v = ready.json("/ready");
            assert_eq!(v["status"], "draining", "body = {v}");
            assert_eq!(v["draining"], true, "body = {v}");
        }
        Err(_) => {}
    }
    match send_req(addr, "GET", "/health", None).await {
        Ok(health) => {
            assert_eq!(
                health.status,
                200,
                "drain 中も liveness は 200: {}",
                health.text()
            );
            assert_eq!(health.json("/health"), json!({"status": "ok"}));
        }
        Err(_) => {}
    }

    // --- 停止開始後の新規要求はきれいに拒否される ---
    let mut probes_rejected = 0usize;
    let mut probes_refused = 0usize;
    for spec in [
        Spec {
            family: Family::Anthropic,
            stream: true,
        },
        Spec {
            family: Family::OpenAi,
            stream: false,
        },
        Spec {
            family: Family::Ollama,
            stream: true,
        },
        Spec {
            family: Family::Ollama,
            stream: false,
        },
    ] {
        let started = Instant::now();
        match send(addr, spec.path(), Some(&spec.body())).await {
            Ok(resp) => {
                probes_rejected += 1;
                assert_eq!(
                    resp.status,
                    503,
                    "{spec:?}: drain 中は 503: {}",
                    resp.text()
                );
                assert!(
                    resp.header("retry-after").is_none(),
                    "{spec:?}: drain の 503 に Retry-After を付けてはいけない"
                );
                let ct = resp.content_type();
                assert!(
                    ct.starts_with("application/json"),
                    "{spec:?}: 拒否が JSON でない (content-type = {ct})"
                );
                assert!(
                    !ct.contains("event-stream") && !ct.contains("ndjson"),
                    "{spec:?}: 拒否でストリームを開いた (content-type = {ct})"
                );
                let v = resp.json("drain 503");
                let message = match spec.family {
                    Family::Anthropic => v["error"]["message"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                    Family::OpenAi => v["error"]["message"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                    Family::Ollama => v["error"].as_str().unwrap_or_default().to_string(),
                };
                assert!(
                    message.contains("draining"),
                    "{spec:?}: 拒否理由に draining が無い: {message}"
                );
                assert!(
                    started.elapsed() <= IMMEDIATE,
                    "{spec:?}: drain の 503 が遅い ({:?})",
                    started.elapsed()
                );
            }
            Err(_) => {
                // drain が完了して listener が閉じた後の接続拒否も「きれいな拒否」。
                probes_refused += 1;
            }
        }
    }

    // --- 全クライアントが期限までに終わる ---
    let mut nonstream_ok = 0usize;
    let mut stream_ok = 0usize;
    let mut documented_errors = 0usize;
    for client in clients {
        let (spec, resp) = timeout(WAIT, client)
            .await
            .unwrap_or_else(|_| panic!("{specs:?}: クライアントが drain 中にハングした"))
            .unwrap_or_else(|e| panic!("{specs:?}: クライアントタスクがパニックした: {e}"));
        if spec.stream {
            assert_stream_complete(spec, &resp);
            if resp.status == 200 {
                stream_ok += 1;
            } else {
                documented_errors += 1;
            }
        } else {
            assert_nonstream_complete(spec, &resp);
            if resp.status == 200 {
                nonstream_ok += 1;
            } else {
                documented_errors += 1;
            }
        }
    }
    assert_eq!(
        nonstream_ok + stream_ok + documented_errors,
        n,
        "検査したクライアント数が N と不一致"
    );

    // --- サーバタスクは番犬の上限内に終わる ---
    let shutdown = h.shutdown().await;
    assert!(
        shutdown <= WAIT,
        "停止が番犬の上限 ({:?}) を超えた: {shutdown:?}",
        WAIT
    );

    // --- 会計: 全ジョブ完了・打ち切り 0・スロット漏れ 0 ---
    let st = state.scheduler.stats();
    assert_eq!(st.completed, n, "完了数が N と不一致: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "drain で期限打ち切りされた: {st:?}");
    assert_eq!(
        st.aborted_disconnected, 0,
        "drain で切断扱いになった: {st:?}"
    );
    assert_eq!(st.aborted_error, 0, "drain でエラーになった: {st:?}");
    assert_eq!(slots_busy(&state), 0, "KV スロットが漏れた");
    assert_eq!(state.scheduler.pending(), 0);
    assert_eq!(state.scheduler.in_flight(), 0);

    CaseObs {
        n,
        trigger,
        calls_at_signal,
        in_flight_at_signal,
        pending_at_signal,
        shutdown,
        probes_rejected,
        probes_refused,
    }
}

fn log_case(obs: &CaseObs) {
    eprintln!(
        "case n={} trigger={:?} calls_at_signal={} in_flight={} pending={} shutdown={:?} probes(503/refused)={}/{}",
        obs.n,
        obs.trigger,
        obs.calls_at_signal,
        obs.in_flight_at_signal,
        obs.pending_at_signal,
        obs.shutdown,
        obs.probes_rejected,
        obs.probes_refused
    );
}

/// 3 つの停止点すべてで N=1 / 8 / 32 を回す共通本体。
async fn run_matrix(trigger: Trigger) {
    let mut cases = vec![
        vec![Spec {
            family: Family::Anthropic,
            stream: true,
        }],
        vec![Spec {
            family: Family::OpenAi,
            stream: false,
        }],
        vec![Spec {
            family: Family::Ollama,
            stream: true,
        }],
    ];
    cases.push(mix(8));
    cases.push(mix(32));
    for specs in cases {
        let obs = run_case(specs, trigger).await;
        log_case(&obs);
    }
}

// ---------------------------------------------------------------------------
// 1. 最初のトークン前 (全要求受付直後) に停止
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_before_first_token_completes_every_client() {
    run_matrix(Trigger::BeforeFirstToken).await;
}

// ---------------------------------------------------------------------------
// 2. ストリーム中盤に停止
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_mid_stream_completes_every_client() {
    run_matrix(Trigger::MidStream).await;
}

// ---------------------------------------------------------------------------
// 3. 最後のチャンク付近で停止
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_during_last_chunk_completes_every_client() {
    run_matrix(Trigger::LastChunk).await;
}
