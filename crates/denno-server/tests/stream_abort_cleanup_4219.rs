//! Task 4219: ストリーミング中の**強制切断 (TCP RST)** に対する
//! スロット解放・バックプレッシャ・metrics 会計の監査。
//!
//! 既存の切断テスト (`client_disconnect_3839`, `stream_disconnect_recovery_2791`)
//! は graceful close (FIN) を主に扱う。ここではクライアントが `SO_LINGER=0` で
//! ソケットを閉じ、サーバー側の write が ECONNRESET になる「abrupt disconnect」を
//! 3 プロトコル (OpenAI SSE / Anthropic SSE / Ollama NDJSON) で踏む。
//!
//! 固定する契約 (実装 `src/scheduler.rs` の `client_gone` / `abort_disconnected` /
//! `send_bounded`, `src/metrics.rs` の `/metrics` ゲージ):
//!
//! 1. 生成の途中で RST しても、その Run は 3 秒以内に会計から外れ、
//!    `in_flight == 0` / `pending == 0` / `slot_busy_count() == 0` /
//!    `slot_reserved_total() == 0` に戻る (slot leak 無し)。
//! 2. `/metrics` の `denno_requests_in_flight` / `denno_requests_queued` が 0 に
//!    戻り、`denno_requests_aborted_total{reason="disconnected"}` だけが増える
//!    (timeout / error へ化けない)。
//! 3. idle 復帰後に forward 回数が増えない (打ち切った生成が走り続けない =
//!    タスクが無限スピンしない)。
//! 4. 後続の通常リクエストが 429 / 503 を返さず 200 で完走する。
//! 5. 全 KV スロットを埋めた状態で全クライアントが RST しても、後続要求は
//!    スロットを再利用して成功する (slot 枯渇の恒久化が無い)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` / `slot_reserved_total()` / forward 回数を
//! 期限付きでポーリングする。モデルは EOS を出さず 1 forward ごとに短い delay を
//! 挟むため、切断しなければテスト中に完了しない長さになる。
//!
//! プロセス全体の metrics 計器 (`AtomicU64` / `Mutex<BTreeMap>`) を検査する
//! テストは `SERIAL` で直列化し、並列実行時の取り合いでフレークしないようにする。
//! GPU・実モデル・外部ネットワーク不要 (ダミーモデル + 127.0.0.1 の実 TCP)。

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

/// 切断しなければ完了しない生成上限。
const MAX_TOKENS: usize = 120;
/// 「生成の途中」= 生成上限の半分。
const HALF: usize = MAX_TOKENS / 2;
/// 1 forward あたりの delay。
const DELAY_MS: u64 = 2;
/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(20);
/// 切断後の後始末が「promptly」であることの上限。
const PROMPT: Duration = Duration::from_secs(3);
/// 後続要求の完了を待つ上限。
const HEALTH: Duration = Duration::from_secs(20);

/// プロセス全体の metrics 計器を検査するテストの直列化。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn serial() -> tokio::sync::MutexGuard<'static, ()> {
    SERIAL.lock().await
}

/// EOS を出さず forward ごとに sleep するモデル。forward 回数を数え、
/// 打ち切り後に生成が続いていないことを観測できる。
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
// 3 プロトコル
// ---------------------------------------------------------------------------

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

    fn label(self) -> &'static str {
        match self {
            Proto::Anthropic => "anthropic/messages",
            Proto::OpenAi => "openai/chat",
            Proto::Ollama => "ollama/chat",
        }
    }

    /// ストリーミング要求の本文。切断しなければ `MAX_TOKENS` まで伸びる。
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

    /// 受信済みバッファ内の「content chunk」数。
    fn chunks(self, buf: &str) -> usize {
        match self {
            Proto::Anthropic => buf.matches("event: content_block_delta").count(),
            Proto::OpenAi => complete_lines(buf)
                .filter_map(|l| l.trim_end_matches('\r').strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter(|v| {
                    v["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(|t| !t.is_empty())
                        .unwrap_or(false)
                })
                .count(),
            Proto::Ollama => complete_lines(buf)
                .filter_map(|l| serde_json::from_str::<Value>(l.trim_end_matches('\r')).ok())
                .filter(|v| v["done"] == json!(false))
                .filter(|v| {
                    v["message"]["content"]
                        .as_str()
                        .map(|t| !t.is_empty())
                        .unwrap_or(false)
                })
                .count(),
        }
    }

    /// ストリーム終端マーカー (途中切断の検査に使う)。
    fn terminal(self) -> &'static str {
        match self {
            Proto::Anthropic => "event: message_stop",
            Proto::OpenAi => "data: [DONE]",
            Proto::Ollama => "\"done\":true",
        }
    }
}

/// バッファ内の完結した行だけを返す (末尾の途中行は捨てる)。
fn complete_lines(buf: &str) -> impl Iterator<Item = &str> {
    let mut lines: Vec<&str> = buf.split('\n').collect();
    if !buf.ends_with('\n') {
        lines.pop();
    }
    lines.into_iter()
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (RST 切断付き)
// ---------------------------------------------------------------------------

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

/// `SO_LINGER` を (on=1, linger=0) にすると close() で RST を送る。
#[cfg(target_os = "linux")]
fn set_linger_zero(s: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct Linger {
        l_onoff: i32,
        l_linger: i32,
    }
    extern "C" {
        fn setsockopt(
            fd: i32,
            level: i32,
            optname: i32,
            optval: *const core::ffi::c_void,
            optlen: u32,
        ) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_LINGER: i32 = 13;
    let l = Linger {
        l_onoff: 1,
        l_linger: 0,
    };
    // SAFETY: `l` はローカル値、`s` は有効な TcpStream で fd は生きており、
    // setsockopt は SO_LINGER にこの構造体を読むだけ。
    unsafe {
        let _ = setsockopt(
            s.as_raw_fd(),
            SOL_SOCKET,
            SO_LINGER,
            &l as *const Linger as *const core::ffi::c_void,
            std::mem::size_of::<Linger>() as u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn set_linger_zero(_s: &TcpStream) {}

/// クライアント側から強制切断 (RST)。FIN を待たずに接続を捨てる。
fn abrupt_close(s: TcpStream) {
    set_linger_zero(&s);
    drop(s);
}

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

/// `proto` の chunk が `want` 個届くまで読む (期限内に届かなければ false)。
async fn read_until_chunks(
    stream: &mut TcpStream,
    buf: &mut String,
    proto: Proto,
    want: usize,
    secs: u64,
) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 4096];
    while proto.chunks(buf) < want {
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

/// 会計・スロットが完全に idle であること。
fn assert_idle(state: &AppState, ctx: &str) {
    assert_eq!(state.scheduler.in_flight(), 0, "{ctx}: in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "{ctx}: pending が残る");
    assert_eq!(slot_busy(state), 0, "{ctx}: KV スロットが busy のまま");
    assert_eq!(
        slot_reserved(state),
        0,
        "{ctx}: KV 予約トークンが残る"
    );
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

fn parse_json_body(buf: &str) -> Value {
    let body = buf
        .split("\r\n\r\n")
        .nth(1)
        .expect("HTTP ヘッダとボディの区切りが無い");
    serde_json::from_str(body).expect("応答ボディが JSON ではない")
}

/// 後続の非ストリーム要求が 200 で完走すること (429 / 503 を返さない)。
async fn followup_ok(addr: std::net::SocketAddr, proto: Proto, ctx: &str) {
    let mut s = post_raw(addr, proto.path(), &proto.body(false, 8)).await;
    let mut buf = Vec::new();
    timeout(HEALTH, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{} {ctx}: 後続要求が完了しない", proto.label()))
        .unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{} {ctx}: 後続要求が 200 でない (429/503 の疑い): {text}",
        proto.label()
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

/// Prometheus 本文から `name` の値を読む (ラベル付きは `name{...}` 完全一致)。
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

/// `/metrics` の in-flight / queued ゲージが 0 であること。
async fn assert_metrics_idle(addr: std::net::SocketAddr, ctx: &str) {
    let text = get_raw(addr, "/metrics").await;
    assert!(text.starts_with("HTTP/1.1 200"), "{ctx}: /metrics が 200 でない");
    assert_eq!(
        metric_value(&text, "denno_requests_in_flight"),
        Some(0.0),
        "{ctx}: denno_requests_in_flight が 0 でない:\n{text}"
    );
    assert_eq!(
        metric_value(&text, "denno_requests_queued"),
        Some(0.0),
        "{ctx}: denno_requests_queued が 0 でない:\n{text}"
    );
}

// ---------------------------------------------------------------------------
// 1. 途中 RST → 3 秒以内に解放・metrics 0・生成停止・後続 200
// ---------------------------------------------------------------------------

async fn mid_stream_abrupt_disconnect(proto: Proto) {
    let _guard = serial().await;
    let (state, forwards) = test_app();
    let addr = serve(state.clone()).await;
    let ctx = proto.label();

    let mut s = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;
    let mut buf = String::new();
    assert!(
        read_until_chunks(&mut s, &mut buf, proto, 3, 15).await,
        "{ctx}: 最初の 3 chunk が届かない: {buf}"
    );
    assert!(
        !buf.contains(proto.terminal()),
        "{ctx}: 途中で切断する前にストリームが終端した: {buf}"
    );
    wait_until(&format!("{ctx}: in_flight"), 5, || {
        state.scheduler.in_flight() == 1
    })
    .await;

    let started = Instant::now();
    abrupt_close(s);
    wait_idle(&state, WAIT.as_secs()).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed <= PROMPT,
        "{ctx}: RST 後の後始末が遅い ({elapsed:?} > {PROMPT:?})"
    );

    assert_idle(&state, ctx);
    let st = state.scheduler.stats();
    assert_eq!(
        st.aborted_disconnected, 1,
        "{ctx}: 切断打ち切り数が合わない: {st:?}"
    );
    assert_eq!(st.completed, 0, "{ctx}: 切断が完了として数えられた: {st:?}");
    assert_eq!(
        st.aborted_timeout, 0,
        "{ctx}: 切断が期限超過に化けた: {st:?}"
    );
    assert_eq!(
        st.aborted_error, 0,
        "{ctx}: 切断がエラーに化けた: {st:?}"
    );

    assert_metrics_idle(addr, ctx).await;
    let text = get_raw(addr, "/metrics").await;
    assert_eq!(
        metric_value(
            &text,
            "denno_requests_aborted_total{reason=\"disconnected\"}"
        ),
        Some(1.0),
        "{ctx}: 切断計数が 1 でない:\n{text}"
    );

    assert_generation_stopped(&forwards, ctx).await;

    // 3 プロトコルの後続要求がすべて 200 で完走する (ワーカー / スロット健常)。
    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p, ctx).await;
    }
    assert_eq!(state.scheduler.stats().completed, 3, "{ctx}: 後続完了数が合わない");
    assert_idle(&state, ctx);
}

#[tokio::test]
async fn openai_abrupt_rst_mid_stream_releases_slot_and_metrics() {
    mid_stream_abrupt_disconnect(Proto::OpenAi).await;
}

#[tokio::test]
async fn anthropic_abrupt_rst_mid_stream_releases_slot_and_metrics() {
    mid_stream_abrupt_disconnect(Proto::Anthropic).await;
}

#[tokio::test]
async fn ollama_abrupt_rst_mid_stream_releases_slot_and_metrics() {
    mid_stream_abrupt_disconnect(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 2. 切断点 0 / 1 / 半分 を巡回する 12 連続 RST (プロトコル混在)
// ---------------------------------------------------------------------------

fn drop_point(cycle: usize) -> usize {
    match cycle % 3 {
        0 => 0,
        1 => 1,
        _ => HALF,
    }
}

#[tokio::test]
async fn abrupt_rst_at_zero_one_and_half_chunks_leaves_no_residue() {
    let _guard = serial().await;
    let (state, forwards) = test_app();
    let addr = serve(state.clone()).await;
    let protos = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

    const CYCLES: usize = 12;
    for cycle in 0..CYCLES {
        let proto = protos[cycle % protos.len()];
        let want = drop_point(cycle);
        let ctx = format!("{} cycle {cycle} (drop {want})", proto.label());

        let mut s = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;
        let mut buf = String::new();
        if want == 0 {
            wait_until(&format!("{ctx}: in_flight"), 15, || {
                state.scheduler.in_flight() == 1
            })
            .await;
        } else {
            assert!(
                read_until_chunks(&mut s, &mut buf, proto, want, 15).await,
                "{ctx}: {want} chunk が届かない: {buf}"
            );
            if want == HALF {
                assert!(
                    !buf.contains(proto.terminal()),
                    "{ctx}: 半分で切断する前に終端した: {buf}"
                );
            }
        }

        let started = Instant::now();
        abrupt_close(s);
        wait_idle(&state, WAIT.as_secs()).await;
        assert!(
            started.elapsed() <= PROMPT,
            "{ctx}: 後始末が遅い ({:?})",
            started.elapsed()
        );
        assert_idle(&state, &ctx);
        assert_eq!(
            state.scheduler.stats().aborted_disconnected,
            cycle + 1,
            "{ctx}: 切断計数が合わない: {:?}",
            state.scheduler.stats()
        );
        assert_eq!(
            state.scheduler.stats().aborted_timeout,
            0,
            "{ctx}: 期限超過に化けた"
        );
    }

    // 12 サイクル後: 遅れて動くゾンビが居ないこと。
    let settled = state.scheduler.stats();
    sleep(Duration::from_millis(200)).await;
    assert_eq!(
        state.scheduler.stats(),
        settled,
        "後始末後に計数が遅れて動いた (ゾンビの疑い): {settled:?}"
    );
    assert_idle(&state, "12 cycles");
    assert_metrics_idle(addr, "12 cycles").await;
    assert_generation_stopped(&forwards, "12 cycles").await;

    let text = get_raw(addr, "/metrics").await;
    assert_eq!(
        metric_value(
            &text,
            "denno_requests_aborted_total{reason=\"disconnected\"}"
        ),
        Some(CYCLES as f64),
        "切断計数が {CYCLES} でない:\n{text}"
    );

    for p in protos {
        followup_ok(addr, p, "12 cycles").await;
    }
    assert_idle(&state, "12 cycles followups");
}

// ---------------------------------------------------------------------------
// 3. 全スロット占有 → 全クライアント RST → 後続要求がスロットを再利用できる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn all_slots_aborted_abruptly_then_followups_succeed() {
    let _guard = serial().await;
    let (state, _forwards) = test_app();
    let addr = serve(state.clone()).await;
    let slots = Scheduler::max_active_sessions();
    let proto = Proto::OpenAi;

    let mut streams = Vec::new();
    for i in 0..slots {
        let mut s = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;
        let mut buf = String::new();
        assert!(
            read_until_chunks(&mut s, &mut buf, proto, 2, 15).await,
            "filler {i}: 最初の chunk が届かない: {buf}"
        );
        streams.push(s);
    }
    wait_until("全スロット稼働", 10, || state.scheduler.in_flight() == slots).await;

    // 全クライアントを同時に RST。
    for s in streams {
        abrupt_close(s);
    }
    let started = Instant::now();
    wait_idle(&state, WAIT.as_secs()).await;
    assert!(
        started.elapsed() <= PROMPT,
        "全スロット RST 後の解放が遅い ({:?} > {PROMPT:?})",
        started.elapsed()
    );
    assert_idle(&state, "all slots");
    assert_eq!(
        state.scheduler.stats().aborted_disconnected,
        slots,
        "切断計数がスロット数と一致しない: {:?}",
        state.scheduler.stats()
    );

    // 解放済みスロットで 3 プロトコルの後続要求が 200 で完走する。
    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p, "all slots").await;
    }
    assert_idle(&state, "all slots followups");
    assert_metrics_idle(addr, "all slots").await;
}

// ---------------------------------------------------------------------------
// 4. 待ち行列中 (pull 前) の RST でも、後続処理で回収されて漏れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn queued_request_aborted_abruptly_is_reclaimed() {
    let _guard = serial().await;
    let (state, _forwards) = test_app();
    let addr = serve(state.clone()).await;
    let slots = Scheduler::max_active_sessions();
    let proto = Proto::OpenAi;

    // 全スロットを長いストリームで埋める。
    let mut fillers = Vec::new();
    for i in 0..slots {
        let mut s = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;
        let mut buf = String::new();
        assert!(
            read_until_chunks(&mut s, &mut buf, proto, 1, 15).await,
            "filler {i}: 最初の chunk が届かない: {buf}"
        );
        fillers.push(s);
    }
    wait_until("全スロット稼働", 10, || state.scheduler.in_flight() == slots).await;

    // 受付だけされて待ち行列に残る要求を作り、そのクライアントを RST。
    let target = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;
    wait_until("待ち行列に載る", 5, || state.scheduler.pending() == 1).await;
    assert_eq!(
        state.scheduler.in_flight(),
        slots,
        "対象要求が pull されてしまった"
    );
    abrupt_close(target);

    // スロットを解放すると、ワーカーは切断済みジョブを pull して回収する。
    for s in fillers {
        abrupt_close(s);
    }

    let started = Instant::now();
    wait_idle(&state, WAIT.as_secs()).await;
    assert!(
        started.elapsed() <= PROMPT,
        "待ち行列 RST の回収が遅い ({:?} > {PROMPT:?})",
        started.elapsed()
    );
    assert_idle(&state, "queued rst");
    assert_eq!(
        state.scheduler.stats().aborted_disconnected,
        slots + 1,
        "切断計数が合わない (待ち行列分が回収されていない): {:?}",
        state.scheduler.stats()
    );
    assert_metrics_idle(addr, "queued rst").await;

    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p, "queued rst").await;
    }
    assert_idle(&state, "queued rst followups");
}

// ---------------------------------------------------------------------------
// 5. 切断と並行する通常リクエストが 429/503 無しで完走する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn concurrent_normal_request_completes_during_abrupt_abort() {
    let _guard = serial().await;
    let (state, _forwards) = test_app();
    let addr = serve(state.clone()).await;

    // 24 token の非ストリーム要求 (切断ストリームと並行に走らせる)。
    let mut normal = post_raw(addr, "/v1/chat/completions", &Proto::OpenAi.body(false, 24)).await;
    let normal_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        timeout(HEALTH, normal.read_to_end(&mut buf))
            .await
            .expect("並行する通常要求が完了しない")
            .expect("並行する通常要求の読み取り失敗");
        String::from_utf8_lossy(&buf).into_owned()
    });

    // 通常要求が pull されるのを待ってから、別ストリームを途中で RST。
    wait_until("通常要求が in_flight", 10, || {
        state.scheduler.in_flight() >= 1
    })
    .await;
    let mut s = post_raw(addr, "/v1/messages", &Proto::Anthropic.body(true, MAX_TOKENS)).await;
    let mut buf = String::new();
    assert!(
        read_until_chunks(&mut s, &mut buf, Proto::Anthropic, 2, 15).await,
        "並行ストリームの chunk が届かない: {buf}"
    );
    abrupt_close(s);

    let text = normal_task.await.unwrap();
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "並行する通常要求が 200 でない (429/503 の疑い): {text}"
    );
    let v = parse_json_body(&text);
    assert_eq!(v["object"], "chat.completion", "body = {text}");
    assert_eq!(v["usage"]["completion_tokens"], 24, "body = {text}");

    wait_idle(&state, WAIT.as_secs()).await;
    assert_idle(&state, "concurrent");
    assert_eq!(
        state.scheduler.stats().completed, 1,
        "通常要求の完了数が合わない: {:?}",
        state.scheduler.stats()
    );
    assert_eq!(
        state.scheduler.stats().aborted_disconnected, 1,
        "切断打ち切り数が合わない: {:?}",
        state.scheduler.stats()
    );
    assert_metrics_idle(addr, "concurrent").await;

    // 後始末後も通常要求は 200 で通る。
    followup_ok(addr, Proto::OpenAi, "concurrent").await;
}
