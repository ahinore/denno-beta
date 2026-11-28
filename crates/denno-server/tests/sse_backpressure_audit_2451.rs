//! Task 2451: 遅い読み手 (slow consumer) の配信監査 — Anthropic SSE /
//! OpenAI SSE / Ollama NDJSON。
//!
//! 監査で固定する契約 (実装 `src/scheduler.rs` の `send_bounded` /
//! `send_raw_bounded` / `expired` と、`src/lib.rs` / `src/openai.rs` /
//! `src/ollama.rs` の応答チャネル生成に一致):
//!
//! - 応答イベントのバッファは有界 (64 本。3 経路とも `channel(64)`)。
//!   読み手が完全に止まっても worker は容量を超えて積まず、`Limits::send` の
//!   期限で諦めて Run を打ち切る (`send_dead` → ステップ境界の `expired` →
//!   `aborted_timeout`)。打ち切り時にチャネルに残るのは容量ちょうど 64 本。
//! - 打ち切り後は `in_flight == 0` / `pending == 0` /
//!   `Engine::slot_busy_count() == 0` に戻り、同じサーバーで後続要求が完走する
//!   (スロット / キュー許可の漏れなし)。
//! - 送信期限は「イベント 1 本ごと」に評価されるため、遅くても前進する読み手は
//!   打ち切られない (`aborted_timeout == 0` / `completed == 1`)。
//! - HTTP 経路でも、読み手が一時停止 (数百 ms) してもバッファが吸収し、
//!   ストリームは正常終了して計数は `completed` にだけ入る。途中で切断した
//!   場合は `aborted_disconnected` にだけ入り、スロットは解放される。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` を期限付きでポーリングする。生成モデルは
//! EOS を出さず 1 forward ごとに短い delay を挟むため、打ち切りが無ければ
//! 期限までに完了しない長さになる (打ち切りの効果だけを観測できる)。

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::response::sse::Event;
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{AppState, EngineInfo, Limits, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout, Instant as TokioInstant};

/// 本番の応答バッファ容量 (`channel(64)`)。3 経路とも同じ値。
const BUF_CAP: usize = 64;
/// 1 forward あたりの delay。
const DELAY_MS: u64 = 2;
/// 状態遷移の期限。
const WAIT: Duration = Duration::from_secs(30);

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

fn engine(delay_ms: u64) -> Arc<Mutex<Engine>> {
    let tok = dummy_tokenizer().unwrap();
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(delay_ms),
        ctx: 256,
    });
    Arc::new(Mutex::new(Engine::from_parts(
        model,
        tok,
        "denno-test",
        None,
    )))
}

fn msg(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content: text.to_string(),
    }]
}

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..GenParams::default()
    }
}

fn slot_busy(engine: &Arc<Mutex<Engine>>) -> usize {
    engine.lock().unwrap().slot_busy_count()
}

async fn wait_idle(sched: &Scheduler, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if sched.pending() == 0 && sched.in_flight() == 0 {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "会計が 0 に戻らない ({}s 経過・in_flight = {} / pending = {})",
        secs,
        sched.in_flight(),
        sched.pending()
    );
}

/// 監査対象の 3 経路。スケジューラ側では Anthropic が `Job::Stream`、
/// OpenAI と Ollama は同じ `Job::OpenaiStream` (RawEvent) を通る — 差は
/// HTTP 側の組み立てだけなので、HTTP テストでその差を踏む。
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

    fn body(self, max_tokens: usize) -> String {
        match self {
            Proto::Anthropic | Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true,
                "messages": [{"role": "user", "content": "t0"}]
            })
            .to_string(),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": true,
                "messages": [{"role": "user", "content": "t0"}],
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
}

fn complete_lines(buf: &str) -> impl Iterator<Item = &str> {
    let mut lines: Vec<&str> = buf.split('\n').collect();
    if !buf.ends_with('\n') {
        lines.pop();
    }
    lines.into_iter()
}

/// 生 HTTP POST (Connection: close)。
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

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app: Router = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

fn app_state(engine: Arc<Mutex<Engine>>, limits: Limits) -> Arc<AppState> {
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), 8, limits);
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
// 1. 止まった読み手: 有界バッファ + 打ち切り + 漏れなし (スケジューラ直)
// ---------------------------------------------------------------------------

/// 応答チャネルを 1 本も読まない読み手。容量 (64) を超えて積まれず、
/// `Limits::send` の期限で打ち切られ、スロットとキューが解放される。
async fn stalled_reader_is_bounded_and_aborted(proto: Proto) {
    let limits = Limits {
        admit: Duration::from_secs(10),
        stall: Duration::from_secs(60),
        send: Duration::from_millis(60),
        request: Duration::ZERO,
    };
    let engine = engine(DELAY_MS);
    let sched = Scheduler::spawn_with_limits(engine.clone(), 8, limits);

    match proto {
        Proto::Anthropic => {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(BUF_CAP);
            sched
                .submit_stream(None, msg("t0"), params(256), None, None, None, tx)
                .expect("submit_stream");
            wait_idle(&sched, WAIT.as_secs()).await;
            // 有界バッファ: 打ち切り時点で溜まっているのは容量ちょうど。
            assert_eq!(
                rx.len(),
                BUF_CAP,
                "{proto:?}: 打ち切り時のバッファ長が容量でない ({} 本)",
                rx.len()
            );
            let mut drained = 0usize;
            while let Ok(Some(_)) = timeout(Duration::from_secs(5), rx.recv()).await {
                drained += 1;
            }
            // 容量 (64) ちょうど + 打ち切り通知 1 本まで。打ち切り通知は
            // 読み手が drain を始めて空きができたときに入り得る (最後の 1 本)。
            assert!(
                (BUF_CAP..=BUF_CAP + 1).contains(&drained),
                "{proto:?}: 容量を超えて積まれた ({} 本)",
                drained
            );
        }
        Proto::OpenAi | Proto::Ollama => {
            let (tx, mut rx) = tokio::sync::mpsc::channel(BUF_CAP);
            sched
                .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
                .expect("submit_openai_stream");
            wait_idle(&sched, WAIT.as_secs()).await;
            assert_eq!(
                rx.len(),
                BUF_CAP,
                "{proto:?}: 打ち切り時のバッファ長が容量でない ({} 本)",
                rx.len()
            );
            let mut drained = 0usize;
            while let Ok(Some(_)) = timeout(Duration::from_secs(5), rx.recv()).await {
                drained += 1;
            }
            // 容量 (64) ちょうど + 打ち切り通知 1 本まで。打ち切り通知は
            // 読み手が drain を始めて空きができたときに入り得る (最後の 1 本)。
            assert!(
                (BUF_CAP..=BUF_CAP + 1).contains(&drained),
                "{proto:?}: 容量を超えて積まれた ({} 本)",
                drained
            );
        }
    }

    assert_eq!(sched.in_flight(), 0, "{proto:?}: in_flight が残る");
    assert_eq!(sched.pending(), 0, "{proto:?}: pending が残る");
    assert_eq!(slot_busy(&engine), 0, "{proto:?}: KV スロットが漏れる");
    let st = sched.stats();
    assert_eq!(
        st.aborted_timeout, 1,
        "{proto:?}: 打ち切りが期限に数えられていない: {st:?}"
    );
    assert_eq!(st.aborted_disconnected, 0, "{proto:?}: {st:?}");
    assert_eq!(st.aborted_error, 0, "{proto:?}: {st:?}");
    assert_eq!(st.completed, 0, "{proto:?}: {st:?}");

    // 漏れなし: 後続の非ストリーム要求が完走し、計数とスロットが正しい。
    let rx2 = sched
        .submit_chat(None, msg("t0"), params(8), None, None, None)
        .expect("submit_chat");
    let out = timeout(Duration::from_secs(20), rx2)
        .await
        .unwrap_or_else(|_| panic!("{proto:?}: 後続要求が完了しない"))
        .expect("scheduler が応答を捨てた");
    assert!(out.is_ok(), "{proto:?}: 後続要求が失敗");
    assert_eq!(sched.stats().completed, 1, "{proto:?}: {st:?}");
    assert_eq!(
        slot_busy(&engine),
        0,
        "{proto:?}: 後続要求後にスロットが busy"
    );
    assert_eq!(sched.in_flight(), 0);
    assert_eq!(sched.pending(), 0);
}

#[tokio::test]
async fn anthropic_sse_stalled_reader_is_bounded_and_aborted() {
    stalled_reader_is_bounded_and_aborted(Proto::Anthropic).await;
}

#[tokio::test]
async fn openai_sse_stalled_reader_is_bounded_and_aborted() {
    stalled_reader_is_bounded_and_aborted(Proto::OpenAi).await;
}

#[tokio::test]
async fn ollama_ndjson_stalled_reader_is_bounded_and_aborted() {
    stalled_reader_is_bounded_and_aborted(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 2. 遅いが前進する読み手: 打ち切られない (送信期限はイベント単位)
// ---------------------------------------------------------------------------

/// 1 本ずつ 5ms 間隔で読む読み手。`Limits::send` (80ms) より遅いが前進する
/// ので、打ち切りは起きずに生成が完走する。
async fn slow_but_progressing_reader_completes(proto: Proto) {
    let limits = Limits {
        admit: Duration::from_secs(10),
        stall: Duration::from_secs(60),
        send: Duration::from_millis(80),
        request: Duration::ZERO,
    };
    let engine = engine(DELAY_MS);
    let sched = Scheduler::spawn_with_limits(engine.clone(), 8, limits);

    // チャネル容量 1 + 5ms 間隔の読み手 (送信は最大 5ms 待つだけ)。
    let total = 24usize;
    match proto {
        Proto::Anthropic => {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(1);
            sched
                .submit_stream(None, msg("t0"), params(total), None, None, None, tx)
                .expect("submit_stream");
            let mut got = 0usize;
            loop {
                match timeout(Duration::from_secs(10), rx.recv()).await {
                    Ok(Some(_)) => got += 1,
                    Ok(None) => break,
                    Err(_) => panic!("{proto:?}: ストリームが閉じない (got = {got})"),
                }
                sleep(Duration::from_millis(5)).await;
            }
            assert!(got > 0, "{proto:?}: イベントが 1 本も来ない");
        }
        Proto::OpenAi | Proto::Ollama => {
            let (tx, mut rx) = tokio::sync::mpsc::channel(1);
            sched
                .submit_openai_stream(None, msg("t0"), params(total), None, None, None, tx)
                .expect("submit_openai_stream");
            let mut got = 0usize;
            loop {
                match timeout(Duration::from_secs(10), rx.recv()).await {
                    Ok(Some(_)) => got += 1,
                    Ok(None) => break,
                    Err(_) => panic!("{proto:?}: ストリームが閉じない (got = {got})"),
                }
                sleep(Duration::from_millis(5)).await;
            }
            assert!(got > 0, "{proto:?}: イベントが 1 本も来ない");
        }
    }

    wait_idle(&sched, WAIT.as_secs()).await;
    let st = sched.stats();
    assert_eq!(
        st.completed, 1,
        "{proto:?}: 遅い読み手が完走していない: {st:?}"
    );
    assert_eq!(
        st.aborted_timeout, 0,
        "{proto:?}: 前進する読み手が打ち切られた: {st:?}"
    );
    assert_eq!(st.aborted_disconnected, 0, "{proto:?}: {st:?}");
    assert_eq!(slot_busy(&engine), 0, "{proto:?}: スロットが漏れる");
}

#[tokio::test]
async fn anthropic_sse_slow_but_progressing_reader_completes() {
    slow_but_progressing_reader_completes(Proto::Anthropic).await;
}

#[tokio::test]
async fn openai_sse_slow_but_progressing_reader_completes() {
    slow_but_progressing_reader_completes(Proto::OpenAi).await;
}

#[tokio::test]
async fn ollama_ndjson_slow_but_progressing_reader_completes() {
    slow_but_progressing_reader_completes(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 3. 3 プロトコル混在の止まった読み手 6 本 (スロット 4 + 待ち 2)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn mixed_stalled_readers_abort_and_server_recovers() {
    let limits = Limits {
        admit: Duration::from_secs(10),
        stall: Duration::from_secs(60),
        send: Duration::from_millis(60),
        request: Duration::ZERO,
    };
    let engine = engine(DELAY_MS);
    let sched = Scheduler::spawn_with_limits(engine.clone(), 8, limits);

    // 6 本を全部受付させてから待つ (4 本が実行・2 本が待ち行列)。
    let mut rx_anth: Vec<tokio::sync::mpsc::Receiver<Result<Event, Infallible>>> = Vec::new();
    let mut rx_raw: Vec<tokio::sync::mpsc::Receiver<_>> = Vec::new();
    for proto in [
        Proto::Anthropic,
        Proto::OpenAi,
        Proto::Ollama,
        Proto::Anthropic,
        Proto::OpenAi,
        Proto::Ollama,
    ] {
        match proto {
            Proto::Anthropic => {
                let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(BUF_CAP);
                sched
                    .submit_stream(None, msg("t0"), params(256), None, None, None, tx)
                    .expect("submit_stream");
                rx_anth.push(rx);
            }
            Proto::OpenAi | Proto::Ollama => {
                let (tx, rx) = tokio::sync::mpsc::channel(BUF_CAP);
                sched
                    .submit_openai_stream(None, msg("t0"), params(256), None, None, None, tx)
                    .expect("submit_openai_stream");
                rx_raw.push(rx);
            }
        }
    }
    assert_eq!(
        sched.in_flight() + sched.pending(),
        6,
        "6 本が受付されていない (in_flight = {} / pending = {})",
        sched.in_flight(),
        sched.pending()
    );

    wait_idle(&sched, WAIT.as_secs()).await;
    let st = sched.stats();
    assert_eq!(
        st.aborted_timeout, 6,
        "6 本すべてが期限で打ち切られていない: {st:?}"
    );
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(slot_busy(&engine), 0, "KV スロットが漏れている");
    assert_eq!(sched.in_flight(), 0);
    assert_eq!(sched.pending(), 0);

    // 打ち切りはすべて容量ちょうどで止まっている (有界)。
    for rx in rx_anth.iter_mut() {
        assert_eq!(rx.len(), BUF_CAP, "Anthropic: バッファ長が容量でない");
    }
    for rx in rx_raw.iter_mut() {
        assert_eq!(rx.len(), BUF_CAP, "OpenAI/Ollama: バッファ長が容量でない");
    }

    // 全 4 スロット分の後続要求を同時に受付させ、すべて完走することを確認する
    // (受付は先に全部済ませ、応答は順に待つ — ワーカーは既に並行実行する)。
    let mut rxs = Vec::new();
    for _ in 0..Scheduler::max_active_sessions() {
        rxs.push(
            sched
                .submit_chat(None, msg("t0"), params(8), None, None, None)
                .expect("submit_chat"),
        );
    }
    for rx in rxs {
        let out = timeout(Duration::from_secs(20), rx)
            .await
            .expect("後続要求が完了しない")
            .expect("scheduler が応答を捨てた");
        assert!(out.is_ok(), "後続要求が失敗");
    }
    assert_eq!(sched.stats().completed, 4);
    assert_eq!(slot_busy(&engine), 0, "後続要求後にスロットが busy");
    assert_eq!(sched.in_flight(), 0);
    assert_eq!(sched.pending(), 0);
}

// ---------------------------------------------------------------------------
// 4. HTTP 経路: 読み手の一時停止は吸収され、正常終了する
// ---------------------------------------------------------------------------

/// ヘッダ + 数 chunk 読んだあと 500ms 読まない (が接続は保持) 読み手。
/// バッファが吸収して生成は完走し、計数は `completed` にだけ入る。
async fn http_pause_is_absorbed(proto: Proto) {
    let state = app_state(engine(5), Limits::default());
    let addr = serve(state.clone()).await;

    let mut s = post_raw(addr, proto.path(), &proto.body(120)).await;
    let mut buf = String::new();
    let mut tmp = [0u8; 4096];

    // 最初の 2 chunk を読む。
    let deadline = TokioInstant::now() + Duration::from_secs(15);
    while proto.chunks(&buf) < 2 {
        let remain = deadline.saturating_duration_since(TokioInstant::now());
        assert!(
            !remain.is_zero(),
            "{proto:?}: 最初の chunk が届かない: {buf}"
        );
        match timeout(remain, s.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => panic!("{proto:?}: 早期に切断された: {buf}"),
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }

    // 500ms 読まない (接続は保持)。この間のイベントはバッファに溜まる。
    sleep(Duration::from_millis(500)).await;

    // 再開して最後まで読む。
    let mut rest = Vec::new();
    timeout(Duration::from_secs(30), s.read_to_end(&mut rest))
        .await
        .unwrap_or_else(|_| panic!("{proto:?}: 再開後にストリームが終わらない"))
        .expect("読み取り失敗");
    buf.push_str(&String::from_utf8_lossy(&rest));

    assert!(
        proto.chunks(&buf) >= 100,
        "{proto:?}: 生成が途中で切れている ({} chunk)",
        proto.chunks(&buf)
    );
    match proto {
        Proto::Anthropic => {
            assert!(
                buf.contains("event: message_stop"),
                "終端イベントが無い: {buf}"
            );
        }
        Proto::OpenAi => {
            assert!(buf.contains("data: [DONE]"), "終端イベントが無い: {buf}");
        }
        Proto::Ollama => {
            // chunked 転送のサイズ行 (例 "1a") も JSON 数値として解釈され得るため、
            // オブジェクトだけを NDJSON の行として扱う。
            let last = complete_lines(&buf)
                .filter_map(|l| serde_json::from_str::<Value>(l.trim_end_matches('\r')).ok())
                .filter(|v| v.is_object())
                .last()
                .expect("NDJSON 行が無い");
            assert_eq!(
                last["done"],
                json!(true),
                "終端行が done=true でない: {last}"
            );
        }
    }

    wait_idle(&state.scheduler, WAIT.as_secs()).await;
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 1, "{proto:?}: {st:?}");
    assert_eq!(
        st.aborted_timeout, 0,
        "{proto:?}: 一時停止が打ち切りに化けた: {st:?}"
    );
    assert_eq!(st.aborted_disconnected, 0, "{proto:?}: {st:?}");
    assert_eq!(slot_busy(&state.engine), 0, "{proto:?}: スロットが漏れる");
}

#[tokio::test]
async fn http_anthropic_sse_pause_is_absorbed() {
    http_pause_is_absorbed(Proto::Anthropic).await;
}

#[tokio::test]
async fn http_openai_sse_pause_is_absorbed() {
    http_pause_is_absorbed(Proto::OpenAi).await;
}

#[tokio::test]
async fn http_ollama_ndjson_pause_is_absorbed() {
    http_pause_is_absorbed(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 5. HTTP 経路: 途中切断は打ち切りに数えられ、スロットが戻る
// ---------------------------------------------------------------------------

async fn http_disconnect_midstream(proto: Proto) {
    let state = app_state(engine(5), Limits::default());
    let addr = serve(state.clone()).await;

    let mut s = post_raw(addr, proto.path(), &proto.body(400)).await;
    let mut buf = String::new();
    let mut tmp = [0u8; 4096];
    let deadline = TokioInstant::now() + Duration::from_secs(15);
    while proto.chunks(&buf) < 2 {
        let remain = deadline.saturating_duration_since(TokioInstant::now());
        assert!(!remain.is_zero(), "{proto:?}: chunk が届かない: {buf}");
        match timeout(remain, s.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => panic!("{proto:?}: 早期に切断された: {buf}"),
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }
    drop(s);

    wait_idle(&state.scheduler, WAIT.as_secs()).await;
    let st = state.scheduler.stats();
    assert_eq!(
        st.aborted_disconnected, 1,
        "{proto:?}: 切断が数えられていない: {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "{proto:?}: {st:?}");
    assert_eq!(st.completed, 0, "{proto:?}: {st:?}");
    assert_eq!(slot_busy(&state.engine), 0, "{proto:?}: スロットが漏れる");
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
}

#[tokio::test]
async fn http_anthropic_sse_disconnect_releases_slot() {
    http_disconnect_midstream(Proto::Anthropic).await;
}

#[tokio::test]
async fn http_openai_sse_disconnect_releases_slot() {
    http_disconnect_midstream(Proto::OpenAi).await;
}

#[tokio::test]
async fn http_ollama_ndjson_disconnect_releases_slot() {
    http_disconnect_midstream(Proto::Ollama).await;
}
