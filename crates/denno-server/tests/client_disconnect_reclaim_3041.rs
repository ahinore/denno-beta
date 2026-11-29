//! Task 3041: クライアントの突然の切断 (SSE 途中 / prefill 途中 / 待ち行列中) に
//! おける KV・スケジューラスロットの即時回収と metrics / in_flight 計数の監査。
//!
//! 監査で固定する契約 (実装 `src/scheduler.rs` の `Run::client_gone` /
//! `abort_disconnected` / ステップ境界スイープ / `admit_job`、`src/lib.rs` の
//! `/metrics`、`denno-engine` の `Engine::slot_busy_count` / `slot_reserved_total`
//! に一致):
//!
//! - **prefill 途中** (エンジンロックを握った 1 forward の実行中) に切断しても、
//!   その forward が返った直後からステップ境界スイープが働き、Run は打ち切られて
//!   `in_flight == 0` / `pending == 0` / `slot_busy_count() == 0` /
//!   `slot_reserved_total() == 0` に戻る。打ち切り後に forward が 1 回も増えない
//!   (漏れたタスクが無い)。切断の検知は「閉じた接続への最初の書き込みが失敗する
//!   まで」遅れるため、打ち切り直前までに decode が数歩走ることはある — これは
//!   漏れではなく、打ち切り後の停止で判定する。
//! - prefill 中の切断検知は「実行中の forward が返るまで」遅れる (エンジンロックは
//!   途中で手放せない)。したがって後始末の上限は forward 1 回分 + 余裕で有界。
//! - **待ち行列中** (ワーカーが pull する前) に切断したストリームも、pull 時の
//!   `admit` の送信失敗 (または次のステップ境界) で打ち切られ、
//!   `aborted_disconnected` に 1 本ずつ数えられ、キュー・KV は 0 に戻る。
//!   キュー容量は pull まで占有される (既知の限界。漏れではない)。
//! - `/metrics` の `denno_requests_in_flight` / `denno_requests_queued` は
//!   実行中・待ちの現在値と一致し、切断後は 0。
//!   `denno_requests_aborted_total{reason="disconnected"}` は切断本数に一致し、
//!   `denno_requests_completed_total` は切断では増えない。
//! - 正常に完了したストリームは `completed` に数えられ、切断計数には入らない
//!   (計数の取り違えが無いことの対照)。
//!
//! 決定論性: 固定 sleep で状態を作らない。prefill 途中の切断は、モデルの forward
//! が「prefill に入った」ことを観測してからソケットを drop し、テストが明示的に
//! forward を解放するゲートで作る (タイミング依存なし)。その他の状態遷移も
//! `in_flight()` / `pending()` / `stats()` / `slot_busy_count()` の期限付き
//! ポーリングで作る。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// prefill 途中切断の後始末上限 (forward 1 回分 = ゲート待ちの解放 + 余裕)。
const PROMPT: Duration = Duration::from_secs(5);
/// 切断しなければ完了しない生成長 (ctx 256 に収まる)。
const LONG_TOKENS: usize = 200;
/// 待ち行列 / 同時接続のテスト用の 1 forward あたりの delay。
const DELAY_MS: u64 = 120;

/// `/metrics` の完了計数 (`COMPLETED_REQUESTS_TOTAL`) はプロセス全体で共有される
/// ため、それを読む / 動かすテストは直列化する (`health_metrics_format_2744.rs`
/// と同じ方式)。--test-threads=1 でも害は無い。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// prefill forward の入口で止まるゲート。テストが `release` するまで forward は
/// 返らない (エンジンロックを握ったまま = まさに prefill 途中)。
#[derive(Default)]
struct Gate {
    /// prefill forward に入った回数 (forward 入口で加算)。
    entered: AtomicUsize,
    /// 解放済みの世代番号。
    released: AtomicUsize,
    pair: Mutex<()>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// 世代 `gen` まで解放されるのを待つ (期限付き。ハングさせない)。
    fn wait(&self, gen: usize) {
        let deadline = Instant::now() + PROMPT;
        let mut g = self.pair.lock().unwrap();
        while self.released.load(Ordering::SeqCst) < gen {
            let now = Instant::now();
            if now >= deadline {
                // 期限切れでも forward は返す (テストは計数の不一致で落ちる)。
                return;
            }
            let (g2, _) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = g2;
        }
    }

    fn release(&self, gen: usize) {
        self.released.store(gen, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

/// forward 回数を数えるモデルの計数 (テスト側から読む)。
#[derive(Default)]
struct Counts {
    /// 複数トークン forward = prefill
    prefill: AtomicUsize,
    /// 1 トークン forward = decode
    decode: AtomicUsize,
}

impl Counts {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn prefill(&self) -> usize {
        self.prefill.load(Ordering::SeqCst)
    }

    fn decode(&self) -> usize {
        self.decode.load(Ordering::SeqCst)
    }
}

/// EOS を出さないモデル。`gate` が Some のとき prefill forward は入口で止まる。
/// 1 forward ごとに `delay` だけ sleep する (切断しなければ完了しない生成)。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
    counts: Arc<Counts>,
    gate: Option<Arc<Gate>>,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if tokens.len() > 1 {
            let gen = self.counts.prefill.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(gate) = &self.gate {
                gate.entered.fetch_add(1, Ordering::SeqCst);
                gate.wait(gen);
            }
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
        KvCache::new(1, 4, self.ctx)
    }
}

/// すぐ EOS を出すモデル (正常完了の対照)。
struct EosModel;

impl Model for EosModel {
    fn context(&self) -> usize {
        256
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[DUMMY_EOS as usize] = 5.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 256)
    }
}

fn app_with(model: Box<dyn Model>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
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

/// ゲート付きアプリ (prefill 途中の切断を作る)。
fn gated_app() -> (Arc<AppState>, Arc<Counts>, Arc<Gate>) {
    let counts = Counts::new();
    let gate = Gate::new();
    let model = Box::new(SlowNoEosModel {
        delay: Duration::ZERO,
        ctx: 256,
        counts: counts.clone(),
        gate: Some(gate.clone()),
    });
    (app_with(model), counts, gate)
}

/// delay 付きアプリ (待ち行列 / 同時接続 / metrics 用)。
fn slow_app() -> (Arc<AppState>, Arc<Counts>) {
    let counts = Counts::new();
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(DELAY_MS),
        ctx: 256,
        counts: counts.clone(),
        gate: None,
    });
    (app_with(model), counts)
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

/// 監査対象の 3 プロトコル。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

impl Proto {
    fn path(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    /// ストリーミング / 非ストリーミングの要求本文。content は prefill が
    /// 複数トークンになる長さにする。
    fn body(self, stream: bool, max_tokens: usize) -> String {
        match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}]
            })
            .to_string(),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}]
            })
            .to_string(),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens}
            })
            .to_string(),
        }
    }

    /// ストリーム終端マーカー。
    fn terminal(self) -> &'static str {
        match self {
            Proto::Anthropic => "event: message_stop",
            Proto::OpenAi => "data: [DONE]",
            Proto::Ollama => "\"done\":true",
        }
    }
}

/// 生 HTTP POST (Connection: close)。応答は自前で読む。
async fn post_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

/// 生 HTTP GET (Connection: close)。応答全体を返す。
async fn get_raw(addr: std::net::SocketAddr, path: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = Vec::new();
    timeout(Duration::from_secs(10), s.read_to_end(&mut buf))
        .await
        .expect("GET が終わらない")
        .expect("GET 読み取り失敗");
    String::from_utf8_lossy(&buf).into_owned()
}

/// 終端マーカーが届くまで読む (期限内に届かなければ false)。
async fn read_until_marker(stream: &mut TcpStream, buf: &mut String, marker: &str, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 4096];
    while !buf.contains(marker) {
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

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

/// 状態 `pred` が真になるまで待つ (期限付き)。
async fn wait_until<F: Fn() -> bool>(what: &str, secs: u64, pred: F) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!("{what}: {secs}s 以内に条件が満たされない");
}

/// 会計が 0 に戻るまで待つ (`pending` と `in_flight` の両方)。
async fn wait_idle(state: &AppState, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0 {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "会計が 0 に戻らない ({}s 経過・in_flight = {} / pending = {})",
        secs,
        state.scheduler.in_flight(),
        state.scheduler.pending()
    );
}

/// 後始末が完全であることの共通検査 (会計 / スロット / 予約 / 計数)。
async fn assert_reclaimed(state: &AppState, disconnected: usize) {
    wait_idle(state, WAIT.as_secs()).await;
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が残っている");
    assert_eq!(state.scheduler.pending(), 0, "pending が残っている");
    assert_eq!(slot_busy(state), 0, "KV スロットが漏れている");
    assert_eq!(slot_reserved(state), 0, "KV 予約トークンが漏れている");
    let st = state.scheduler.stats();
    assert_eq!(
        st.aborted_disconnected, disconnected,
        "切断打ち切り数が {disconnected} でない: {st:?}"
    );
    assert_eq!(st.completed, 0, "切断が完了として数えられた: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "期限超過として数えられた: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラーとして数えられた: {st:?}");
}

fn parse_json_body(buf: &str) -> Value {
    let body = buf
        .split("\r\n\r\n")
        .nth(1)
        .expect("HTTP ヘッダとボディの区切りが無い");
    serde_json::from_str(body).expect("応答ボディが JSON ではない")
}

/// 後続の非ストリーム要求が 8 トークンで完走することを確認する
/// (ワーカー / KV スロットが健常であることの確認)。
async fn followup_ok(addr: std::net::SocketAddr, proto: Proto) {
    let mut s = post_raw(addr, proto.path(), &proto.body(false, 8)).await;
    let mut buf = Vec::new();
    timeout(Duration::from_secs(20), s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{:?}: 後続要求が完了しない", proto))
        .unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{proto:?}: 後続要求が 200 でない: {text}"
    );
    let v = parse_json_body(&text);
    match proto {
        Proto::Anthropic => {
            assert_eq!(v["type"], "message", "body = {text}");
            assert_eq!(v["usage"]["output_tokens"], 8, "body = {text}");
        }
        Proto::OpenAi => {
            assert_eq!(v["object"], "chat.completion", "body = {text}");
            assert_eq!(v["usage"]["completion_tokens"], 8, "body = {text}");
        }
        Proto::Ollama => {
            assert_eq!(v["done"], json!(true), "body = {text}");
            assert!(v["message"]["content"].is_string(), "body = {text}");
        }
    }
}

/// Prometheus 本文から系列 `series` の値を読む (ラベル付きは完全一致)。
fn metric_value(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            if k.trim() == series {
                v.trim().parse::<f64>().ok()
            } else {
                None
            }
        })
        .next()
}

fn assert_metric(text: &str, series: &str, want: f64) {
    assert_eq!(
        metric_value(text, series),
        Some(want),
        "metrics の {series} が {want} でない:\n{text}"
    );
}

// ---------------------------------------------------------------------------
// 1. prefill 途中の切断 (エンジンロックを握った forward の実行中)
// ---------------------------------------------------------------------------

/// prefill の forward が入口で止まっている間にソケットを drop する。forward を
/// 解放すると、次のステップ境界スイープが打ち切り、スロットを解放する。
/// 打ち切り後は forward が 1 回も増えない (打ち切られた Run が生成を続けない)。
async fn mid_prefill_disconnect(proto: Proto) {
    let (state, counts, gate) = gated_app();
    let addr = serve(state.clone()).await;

    let s = post_raw(addr, proto.path(), &proto.body(true, LONG_TOKENS)).await;
    wait_until("prefill の forward に入る", 15, || {
        gate.entered.load(Ordering::SeqCst) == 1
    })
    .await;
    assert_eq!(state.scheduler.in_flight(), 1, "prefill 中に in_flight != 1");
    assert_eq!(counts.prefill(), 1, "prefill forward が 1 回でない");

    // prefill の forward が止まったまま、クライアント切断。
    drop(s);
    let started = Instant::now();
    gate.release(1);
    assert_reclaimed(&state, 1).await;
    assert!(
        started.elapsed() <= PROMPT,
        "{proto:?}: prefill 途中の切断の後始末が遅い ({:?})",
        started.elapsed()
    );

    // 打ち切られた Run は以後 forward を 1 回も実行しない (漏れたタスク無し)。
    // 打ち切り直前の decode は「閉じた接続への書き込み失敗」が観測されるまで
    // 走り得る (検知の遅れであって漏れではない)。
    assert_eq!(counts.prefill(), 1, "{proto:?}: prefill forward が増えた");
    let decode_at_abort = counts.decode();
    sleep(Duration::from_millis(300)).await;
    assert_eq!(counts.prefill(), 1, "{proto:?}: 遅れて prefill が再実行された");
    assert_eq!(
        counts.decode(),
        decode_at_abort,
        "{proto:?}: 打ち切り後も decode forward が走った (生成が続いている)"
    );
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(slot_busy(&state), 0);

    // `/metrics` の計数 (in_flight / queued / 切断)。
    let text = get_raw(addr, "/metrics").await;
    assert!(text.starts_with("HTTP/1.1 200"), "/metrics が 200 でない");
    assert_metric(&text, "denno_requests_in_flight", 0.0);
    assert_metric(&text, "denno_requests_queued", 0.0);
    assert_metric(
        &text,
        "denno_requests_aborted_total{reason=\"disconnected\"}",
        1.0,
    );

    // 解放されたスロットで後続要求が完走する。
    followup_ok(addr, proto).await;
    assert_eq!(state.scheduler.stats().completed, 1);
    assert_eq!(state.scheduler.stats().aborted_disconnected, 1);
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);
}

#[tokio::test]
async fn anthropic_mid_prefill_disconnect_reclaims_slot() {
    let _g = SERIAL.lock().await;
    mid_prefill_disconnect(Proto::Anthropic).await;
}

#[tokio::test]
async fn openai_mid_prefill_disconnect_reclaims_slot() {
    let _g = SERIAL.lock().await;
    mid_prefill_disconnect(Proto::OpenAi).await;
}

#[tokio::test]
async fn ollama_mid_prefill_disconnect_reclaims_slot() {
    let _g = SERIAL.lock().await;
    mid_prefill_disconnect(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 2. prefill 途中切断の繰り返し (漏れたタスクが累積しない)
// ---------------------------------------------------------------------------

/// 5 サイクル、毎回まっさらなサーバーで prefill 途中に切断する。各サイクルで
/// prefill forward はちょうど 1 回・スロットは 0 に戻り、打ち切り後に forward が
/// 増えない (漏れたタスクが無い)。
#[tokio::test]
async fn repeated_mid_prefill_disconnects_do_not_leak_tasks() {
    let _g = SERIAL.lock().await;
    for cycle in 0..5 {
        let (state, counts, gate) = gated_app();
        let addr = serve(state.clone()).await;

        let s = post_raw(addr, Proto::OpenAi.path(), &Proto::OpenAi.body(true, LONG_TOKENS)).await;
        wait_until("prefill の forward に入る", 15, || {
            gate.entered.load(Ordering::SeqCst) == 1
        })
        .await;
        drop(s);
        gate.release(1);

        assert_reclaimed(&state, 1).await;
        assert_eq!(counts.prefill(), 1, "cycle {cycle}: prefill 回数");
        let decode_at_abort = counts.decode();

        sleep(Duration::from_millis(200)).await;
        assert_eq!(counts.prefill(), 1, "cycle {cycle}: 遅れて prefill");
        assert_eq!(
            counts.decode(),
            decode_at_abort,
            "cycle {cycle}: 打ち切り後も decode が走った"
        );
        assert_eq!(slot_busy(&state), 0, "cycle {cycle}: スロットが busy");
    }
}

// ---------------------------------------------------------------------------
// 3. 待ち行列中 (pull 前) の切断
// ---------------------------------------------------------------------------

/// 4 本を実行中にし、3 本を待ち行列に積む。待ちの 3 本を先に drop し、続いて
/// 実行中の 4 本も drop する。待ちの 3 本は pull 時に `admit` が切断を検知して
/// 打ち切られ、7 本すべてが `aborted_disconnected` に数えられる。
#[tokio::test]
async fn queued_stream_disconnects_are_reclaimed_at_pull() {
    let _g = SERIAL.lock().await;
    let (state, _counts) = slow_app();
    let addr = serve(state.clone()).await;

    let mut running = Vec::new();
    for _ in 0..Scheduler::max_active_sessions() {
        running.push(post_raw(addr, Proto::OpenAi.path(), &Proto::OpenAi.body(true, LONG_TOKENS)).await);
    }
    wait_until("4 本が実行に入る", 15, || {
        state.scheduler.in_flight() == Scheduler::max_active_sessions()
    })
    .await;

    let mut queued = Vec::new();
    for _ in 0..3 {
        queued.push(post_raw(addr, Proto::OpenAi.path(), &Proto::OpenAi.body(true, LONG_TOKENS)).await);
    }
    wait_until("3 本が待ち行列に入る", 15, || {
        state.scheduler.pending() == 3
    })
    .await;
    assert_eq!(
        state.scheduler.in_flight(),
        Scheduler::max_active_sessions(),
        "待ちを積んだ時点で実行数が変わった"
    );

    // 待ち行列の 3 本を切断 (この時点ではまだ worker が pull していない)。
    for s in queued {
        drop(s);
    }
    // 実行中の 4 本も切断してスロットを明け渡す (待ちの 3 本が pull される)。
    for s in running {
        drop(s);
    }

    assert_reclaimed(&state, 7).await;

    // キュー容量とスロットが戻っている: 後続要求が完走する。
    followup_ok(addr, Proto::OpenAi).await;
    assert_eq!(state.scheduler.stats().completed, 1);
    assert_eq!(state.scheduler.stats().aborted_disconnected, 7);
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);

    let text = get_raw(addr, "/metrics").await;
    assert_metric(&text, "denno_requests_in_flight", 0.0);
    assert_metric(&text, "denno_requests_queued", 0.0);
    assert_metric(
        &text,
        "denno_requests_aborted_total{reason=\"disconnected\"}",
        7.0,
    );
}

// ---------------------------------------------------------------------------
// 4. metrics の現在値が実行中 / 待ちの実態と一致する
// ---------------------------------------------------------------------------

/// 4 本実行中 + 2 本待ちの状態で `/metrics` を読み、`denno_requests_in_flight`
/// が 4・`denno_requests_queued` が 2 であること、切断後は 0 になることを見る。
/// 切断は `completed_total` を増やさない。
#[tokio::test]
async fn metrics_track_in_flight_and_queued_across_disconnects() {
    let _g = SERIAL.lock().await;
    let (state, _counts) = slow_app();
    let addr = serve(state.clone()).await;

    let before = get_raw(addr, "/metrics").await;
    let completed_before =
        metric_value(&before, "denno_requests_completed_total").expect("completed_total が無い");

    let mut conns = Vec::new();
    for _ in 0..Scheduler::max_active_sessions() {
        conns.push(post_raw(addr, Proto::Anthropic.path(), &Proto::Anthropic.body(true, LONG_TOKENS)).await);
    }
    wait_until("4 本が実行に入る", 15, || {
        state.scheduler.in_flight() == Scheduler::max_active_sessions()
    })
    .await;
    for _ in 0..2 {
        conns.push(post_raw(addr, Proto::Anthropic.path(), &Proto::Anthropic.body(true, LONG_TOKENS)).await);
    }
    wait_until("2 本が待ち行列に入る", 15, || {
        state.scheduler.pending() == 2
    })
    .await;

    let text = get_raw(addr, "/metrics").await;
    assert_metric(
        &text,
        "denno_requests_in_flight",
        Scheduler::max_active_sessions() as f64,
    );
    assert_metric(&text, "denno_requests_queued", 2.0);
    assert_metric(&text, "denno_requests_aborted_total{reason=\"disconnected\"}", 0.0);
    assert_eq!(
        metric_value(&text, "denno_requests_completed_total"),
        Some(completed_before),
        "切断前から completed_total が動いた:\n{text}"
    );

    for s in conns {
        drop(s);
    }

    assert_reclaimed(&state, 6).await;

    let text = get_raw(addr, "/metrics").await;
    assert_metric(&text, "denno_requests_in_flight", 0.0);
    assert_metric(&text, "denno_requests_queued", 0.0);
    assert_metric(
        &text,
        "denno_requests_aborted_total{reason=\"disconnected\"}",
        6.0,
    );
    assert_eq!(
        metric_value(&text, "denno_requests_completed_total"),
        Some(completed_before),
        "切断が completed_total を増やした:\n{text}"
    );
}

// ---------------------------------------------------------------------------
// 5. 対照: 正常完了は completed に数え、切断計数には入れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn healthy_stream_completes_and_is_not_counted_as_disconnected() {
    let _g = SERIAL.lock().await;
    let state = app_with(Box::new(EosModel));
    let addr = serve(state.clone()).await;

    let before = get_raw(addr, "/metrics").await;
    let completed_before =
        metric_value(&before, "denno_requests_completed_total").expect("completed_total が無い");

    let mut s = post_raw(addr, Proto::Anthropic.path(), &Proto::Anthropic.body(true, 32)).await;
    let mut buf = String::new();
    assert!(
        read_until_marker(&mut s, &mut buf, Proto::Anthropic.terminal(), 15).await,
        "正常ストリームが終端しない: {buf}"
    );
    drop(s);

    wait_idle(&state, WAIT.as_secs()).await;
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 1, "正常完了が completed に数えられていない: {st:?}");
    assert_eq!(st.aborted_disconnected, 0, "正常完了が切断として数えられた: {st:?}");
    assert_eq!(st.aborted_timeout, 0);
    assert_eq!(st.aborted_error, 0);
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);

    let text = get_raw(addr, "/metrics").await;
    assert_metric(&text, "denno_requests_in_flight", 0.0);
    assert_metric(&text, "denno_requests_queued", 0.0);
    assert_metric(&text, "denno_requests_aborted_total{reason=\"disconnected\"}", 0.0);
    assert_eq!(
        metric_value(&text, "denno_requests_completed_total"),
        Some(completed_before + 1.0),
        "正常完了で completed_total が 1 増えていない:\n{text}"
    );
}
