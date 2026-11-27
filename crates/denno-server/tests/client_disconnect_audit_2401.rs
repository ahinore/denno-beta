//! Task 2401: クライアント切断後始末の横断監査 (Anthropic SSE / OpenAI SSE /
//! Ollama NDJSON / 待ち行列の非ストリーム)。
//!
//! 監査で固定する契約 (実装 `src/scheduler.rs` の `Run::client_gone` と
//! ステップ境界スイープに一致):
//!
//! - 応答ストリームを 0 / 1 / 3 chunk 受信した時点で drop しても、該当 Run は
//!   打ち切られ、`in_flight == 0` / `pending == 0` /
//!   `Engine::slot_busy_count() == 0` に戻る。
//! - 同時接続 (スロット 4 本を超える本数) でも、各 Run の後始末は独立で
//!   残留しない。切断は `aborted_disconnected` にだけ数えられる。
//! - スロット待ち (`pending`) の非ストリーム要求を切断しても、worker が pull
//!   した時点で打ち切られ、キューと KV スロットの両方が 0 に戻る
//!   (キュー容量は pull まで占有される — 既知の限界で、漏れではない)。
//! - 後始末の後、同じサーバーで 3 プロトコル / 全スロット分の後続要求が
//!   正常に完了する。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` を期限付きでポーリングする。生成モデルは
//! EOS を出さず 1 forward ごとに短い delay を挟むため、切断しなければ完了しない
//! 長さの生成になる (切断の効果だけを観測できる)。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout, Instant};

/// 1 forward あたりの delay。ctx 256 と組み合わせて「切断しなければ数秒では
/// 完了しない」生成にする。
const DELAY_MS: u64 = 30;
/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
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

fn test_app() -> Arc<AppState> {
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

    /// ストリーミング / 非ストリーミングの要求本文。切断ケースでは
    /// 切断しなければ ctx クランプまで伸びる長さ (400) を使う。
    fn body(self, stream: bool, max_tokens: usize) -> String {
        match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}]
            })
            .to_string(),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}]
            })
            .to_string(),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": stream,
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

/// バッファ内の完結した行だけを返す (末尾の途中行は捨てる)。
fn complete_lines(buf: &str) -> impl Iterator<Item = &str> {
    let mut lines: Vec<&str> = buf.split('\n').collect();
    if !buf.ends_with('\n') {
        lines.pop();
    }
    lines.into_iter()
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

/// 会計が 0 に戻るまで待つ (`pending` と `in_flight` の両方)。
async fn wait_idle(state: &AppState, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0 {
            return;
        }
        sleep(Duration::from_millis(10)).await;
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
        sleep(Duration::from_millis(10)).await;
    }
    panic!("{what}: {secs}s 以内に条件が満たされない");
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
            assert_eq!(v["stop_reason"], "max_tokens", "body = {text}");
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

/// 切断 1 回分の後始末を検査する (会計 0 / スロット 0 / 計数 / 後続要求)。
async fn assert_clean_after_drop(state: &AppState, drops: usize) {
    wait_idle(state, WAIT.as_secs()).await;
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が残っている");
    assert_eq!(state.scheduler.pending(), 0, "pending が残っている");
    assert_eq!(slot_busy(state), 0, "KV スロットが漏れている");
    let st = state.scheduler.stats();
    assert_eq!(
        st.aborted_disconnected, drops,
        "切断打ち切り数が {drops} でない: {st:?}"
    );
    assert_eq!(st.completed, 0, "切断が完了として数えられた: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "期限超過として数えられた: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラーとして数えられた: {st:?}");
}

// ---------------------------------------------------------------------------
// 1. プロトコル別: 0 / 1 / 3 chunk で drop (3 本同時) → 残留なし
// ---------------------------------------------------------------------------

/// 3 本を同時に接続し、0 / 1 / 3 chunk 受信時点でそれぞれ drop する。
/// すべて打ち切られ、会計・スロットが戻り、後続要求が完走することを確認する。
async fn drop_at_0_1_3_chunks_concurrently(proto: Proto) {
    let state = test_app();
    let addr = serve(state.clone()).await;

    // 3 本を先に全部接続する (worker は 4 スロットなので 3 本とも実行に入る)。
    let mut streams: Vec<Option<TcpStream>> = Vec::new();
    for _ in 0..3 {
        streams.push(Some(
            post_raw(addr, proto.path(), &proto.body(true, 400)).await,
        ));
    }

    // 3 本とも実行に入る (pull 済み) のを待ってから切断する。待たずに切ると
    // 0 chunk の 1 本目が pull 前で、切断対象の Run がまだ存在しない。
    wait_until("3 本が実行に入る", 15, || {
        state.scheduler.in_flight() == 3
    })
    .await;

    let mut bufs: Vec<String> = vec![String::new(); 3];
    for (i, want) in [0usize, 1, 3].into_iter().enumerate() {
        let stream = streams[i].as_mut().unwrap();
        if want > 0 {
            assert!(
                read_until_chunks(stream, &mut bufs[i], proto, want, 15).await,
                "{proto:?}: {want} chunk が届かない: {}",
                bufs[i]
            );
        }
        // ソケット close = クライアント切断
        drop(streams[i].take());
    }

    assert_clean_after_drop(&state, 3).await;
    followup_ok(addr, proto).await;
    assert_eq!(
        slot_busy(&state),
        0,
        "{proto:?}: 後続要求後にスロットが busy"
    );
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
}

#[tokio::test]
async fn anthropic_sse_drop_0_1_3_chunks_cleans_up() {
    drop_at_0_1_3_chunks_concurrently(Proto::Anthropic).await;
}

#[tokio::test]
async fn openai_sse_drop_0_1_3_chunks_cleans_up() {
    drop_at_0_1_3_chunks_concurrently(Proto::OpenAi).await;
}

#[tokio::test]
async fn ollama_ndjson_drop_0_1_3_chunks_cleans_up() {
    drop_at_0_1_3_chunks_concurrently(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 2. 3 プロトコル混在の同時切断 (6 本: スロット 4 本 + 待ち 2 本)
// ---------------------------------------------------------------------------

/// 6 本 (各プロトコル 2 本) を同時に接続し、0 / 1 / 3 chunk を混ぜて drop する。
/// スロットを超える本数なので、待ち行列に入ったストリームの切断も含む。
#[tokio::test]
async fn mixed_protocol_concurrent_drops_leave_no_residue() {
    let state = test_app();
    let addr = serve(state.clone()).await;

    let cases = [
        (Proto::Anthropic, 0usize),
        (Proto::OpenAi, 1),
        (Proto::Ollama, 3),
        (Proto::Anthropic, 3),
        (Proto::OpenAi, 0),
        (Proto::Ollama, 1),
    ];

    let mut streams: Vec<Option<TcpStream>> = Vec::new();
    for (proto, _) in cases {
        streams.push(Some(
            post_raw(addr, proto.path(), &proto.body(true, 400)).await,
        ));
    }
    // 全 6 本が受付済み (キュー + 実行中) になるまで待つ。
    wait_until("6 本が受付される", 15, || {
        state.scheduler.in_flight() + state.scheduler.pending() == 6
    })
    .await;

    let mut bufs: Vec<String> = vec![String::new(); cases.len()];
    for (i, (proto, want)) in cases.into_iter().enumerate() {
        let stream = streams[i].as_mut().unwrap();
        if want > 0 {
            assert!(
                read_until_chunks(stream, &mut bufs[i], proto, want, 20).await,
                "{proto:?} #{i}: {want} chunk が届かない: {}",
                bufs[i]
            );
        }
        drop(streams[i].take());
    }

    assert_clean_after_drop(&state, cases.len()).await;

    // 全 4 スロット分の後続要求を同時に投げ、すべて完走することを確認する。
    let mut tasks = Vec::new();
    for proto in [
        Proto::Anthropic,
        Proto::OpenAi,
        Proto::Ollama,
        Proto::Anthropic,
    ] {
        let a = addr;
        tasks.push(tokio::spawn(async move { followup_ok(a, proto).await }));
    }
    for t in tasks {
        t.await.expect("後続要求のタスクが失敗");
    }
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
    assert_eq!(slot_busy(&state), 0, "後続要求後にスロットが busy");
    assert_eq!(state.scheduler.stats().completed, 4);
}

// ---------------------------------------------------------------------------
// 3. 待ち行列の非ストリーム要求を切断 (スロット 4 本 + 待ち 4 本)
// ---------------------------------------------------------------------------

/// 8 本の非ストリーム要求 (4 実行中 + 4 待ち) を同時に切断する。
/// worker が pull した時点で打ち切られ、キュー・スロット・会計が 0 に戻る。
#[tokio::test]
async fn queued_nonstream_disconnects_release_queue_and_slots() {
    let state = test_app();
    let addr = serve(state.clone()).await;

    let mut conns = Vec::new();
    for _ in 0..8 {
        conns.push(post_raw(addr, "/v1/messages", &Proto::Anthropic.body(false, 400)).await);
    }
    // 4 本が実行中・4 本が待ちになるまで待つ (生成は長いので状態は安定する)。
    wait_until("4 実行中 + 4 待ちになる", 20, || {
        state.scheduler.in_flight() == Scheduler::max_active_sessions()
            && state.scheduler.pending() == 8 - Scheduler::max_active_sessions()
    })
    .await;

    // 実行中・待ちの両方を切断する (非ストリームは hyper が handler future を
    // キャンセル → respond の Receiver drop → sweep が拾う)。
    for c in conns {
        drop(c);
    }

    assert_clean_after_drop(&state, 8).await;

    // 全スロット分の後続要求が完走する。
    let mut tasks = Vec::new();
    for _ in 0..Scheduler::max_active_sessions() {
        let a = addr;
        tasks.push(tokio::spawn(async move {
            followup_ok(a, Proto::Anthropic).await;
        }));
    }
    for t in tasks {
        t.await.expect("後続要求のタスクが失敗");
    }
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
    assert_eq!(slot_busy(&state), 0, "後続要求後にスロットが busy");
    assert_eq!(
        state.scheduler.stats().completed,
        Scheduler::max_active_sessions()
    );
}
