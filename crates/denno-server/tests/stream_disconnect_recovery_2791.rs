//! Task 2791: マルチプロトコルのストリーミング切断・逆圧・スロット回復監査
//! (Anthropic SSE / OpenAI SSE / Ollama NDJSON)。
//!
//! 監査で固定する契約 (実装 `src/scheduler.rs` の `Run::client_gone` /
//! `abort_disconnected` / ステップ境界スイープ、`src/lib.rs` の `/metrics`、
//! `denno-engine` の `Engine::slot_busy_count` / `slot_reserved_total` に一致):
//!
//! - 応答ボディの読み手を 0 chunk / 1 chunk / 生成の半分で drop しても、
//!   該当 Run は `aborted_disconnected` に 1 回だけ数えられ、
//!   `in_flight == 0` / `pending == 0` / `slot_busy_count() == 0` /
//!   `slot_reserved_total() == 0` に戻る (ゾンビ無し・スロット漏れ無し)。
//! - 20 連続の切断サイクルでも、各サイクルの後始末は独立で残留しない。
//!   サイクルごとに「切断 → 会計 0」への遷移は 3 秒以内 (promptly)。
//! - `/metrics` の `denno_requests_in_flight` / `denno_requests_queued` は
//!   切断後に 0、`denno_requests_aborted_total{reason="disconnected"}` は
//!   サイクル数に一致する。
//! - 全サイクルの後、3 プロトコルの後続要求がすべて完走する
//!   (ワーカー / KV スロットが健常)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` / `slot_reserved_total()` を期限付きで
//! ポーリングする。生成モデルは EOS を出さず 1 forward ごとに短い delay を
//! 挟むため、切断しなければ完了しない長さの生成になる (切断の効果だけを観測
//! できる)。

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

/// 1 サイクルあたりの生成上限 (この半分で「途中」切断する)。
const MAX_TOKENS: usize = 100;
/// 「生成の途中」= 生成上限の半分の chunk を読んだ時点。
const HALF: usize = MAX_TOKENS / 2;
/// 連続切断サイクル数。
const CYCLES: usize = 20;
/// 1 forward あたりの delay。
const DELAY_MS: u64 = 2;
/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(20);
/// 切断後の後始末が「promptly」であることの上限。
const PROMPT: Duration = Duration::from_secs(3);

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

    /// ストリーミング要求の本文。切断しなければ `MAX_TOKENS` まで伸びる。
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

/// 切断打ち切り数が `want` に達するまで待つ。
///
/// worker は切断した Run を `active` から外すとき `in_flight` を減算した後に
/// `aborted_disconnected` を加算する。よって [`wait_idle`] が in_flight == 0 を
/// 観測した直後はまだ加算前のことがあり、負荷時に 1 サイクル前の計数を見て
/// flake する (task 4394)。計数まで期限付きで待ってから厳密一致を検証する。
async fn wait_aborted_disconnected(state: &AppState, want: usize, ctx: &str) {
    wait_until(&format!("{ctx}: 切断打ち切り数の計上"), 5, || {
        state.scheduler.stats().aborted_disconnected == want
    })
    .await;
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

fn parse_json_body(buf: &str) -> Value {
    let body = buf
        .split("\r\n\r\n")
        .nth(1)
        .expect("HTTP ヘッダとボディの区切りが無い");
    serde_json::from_str(body).expect("応答ボディが JSON ではない")
}

/// 後続の非ストリーム要求が 8 トークンで完走することを確認する。
async fn followup_ok(addr: std::net::SocketAddr, proto: Proto) {
    let mut s = post_raw(addr, proto.path(), &proto.body(false, 8)).await;
    let mut buf = Vec::new();
    timeout(Duration::from_secs(20), s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{proto:?}: 後続要求が完了しない"))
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

/// サイクル番号から切断点 (chunk 数) を決める: 0 / 1 / 半分 を巡回。
fn drop_point(cycle: usize) -> usize {
    match cycle % 3 {
        0 => 0,
        1 => 1,
        _ => HALF,
    }
}

// ---------------------------------------------------------------------------
// 1. 20 連続切断サイクル (0 / 1 / 半分) → 毎回 会計・スロット・metrics が 0
// ---------------------------------------------------------------------------

async fn twenty_disconnect_cycles(proto: Proto) {
    let state = test_app();
    let addr = serve(state.clone()).await;

    for cycle in 0..CYCLES {
        let want = drop_point(cycle);
        let mut s = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;

        let mut buf = String::new();
        if want == 0 {
            // pull 前だと切断対象の Run がまだ存在しないので、実行に入るまで待つ。
            wait_until("実行に入る", 15, || state.scheduler.in_flight() == 1).await;
        } else {
            assert!(
                read_until_chunks(&mut s, &mut buf, proto, want, 15).await,
                "{proto:?} cycle {cycle}: {want} chunk が届かない: {buf}"
            );
            // 「生成の途中」であること: 終端マーカーはまだ来ていない。
            if want == HALF {
                assert!(
                    !buf.contains(proto.terminal()),
                    "{proto:?} cycle {cycle}: 半分で切断する前にストリームが終端した: {buf}"
                );
            }
        }

        // ソケット close = クライアント切断。
        drop(s);

        let started = Instant::now();
        wait_idle(&state, WAIT.as_secs()).await;
        let elapsed = started.elapsed();
        assert!(
            elapsed <= PROMPT,
            "{proto:?} cycle {cycle}: 後始末が遅い ({:?} > {PROMPT:?})",
            elapsed
        );

        assert_eq!(
            state.scheduler.in_flight(),
            0,
            "{proto:?} cycle {cycle}: in_flight が残る"
        );
        assert_eq!(
            state.scheduler.pending(),
            0,
            "{proto:?} cycle {cycle}: pending が残る"
        );
        assert_eq!(
            slot_busy(&state),
            0,
            "{proto:?} cycle {cycle}: KV スロットが busy のまま"
        );
        assert_eq!(
            slot_reserved(&state),
            0,
            "{proto:?} cycle {cycle}: KV 予約トークンが残る"
        );

        wait_aborted_disconnected(&state, cycle + 1, &format!("{proto:?} cycle {cycle}")).await;
        let st = state.scheduler.stats();
        assert_eq!(
            st.aborted_disconnected,
            cycle + 1,
            "{proto:?} cycle {cycle}: 切断打ち切り数が合わない: {st:?}"
        );
        assert_eq!(
            st.completed, 0,
            "{proto:?} cycle {cycle}: 切断が完了として数えられた: {st:?}"
        );
        assert_eq!(
            st.aborted_timeout, 0,
            "{proto:?} cycle {cycle}: 期限超過として数えられた: {st:?}"
        );
        assert_eq!(
            st.aborted_error, 0,
            "{proto:?} cycle {cycle}: エラーとして数えられた: {st:?}"
        );
    }

    // 20 サイクル後: ゾンビが居れば遅れて会計 / 計数が動く。動かないことを見る。
    let settled = state.scheduler.stats();
    sleep(Duration::from_millis(200)).await;
    assert_eq!(
        state.scheduler.stats(),
        settled,
        "{proto:?}: 後始末後に計数が遅れて動いた (ゾンビの疑い): {settled:?}"
    );
    assert_eq!(state.scheduler.in_flight(), 0, "{proto:?}: in_flight が復活");
    assert_eq!(state.scheduler.pending(), 0, "{proto:?}: pending が復活");
    assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが復活");
    assert_eq!(slot_reserved(&state), 0, "{proto:?}: 予約が復活");

    // `/metrics` の in-flight / queued / 切断計数。
    let text = get_raw(addr, "/metrics").await;
    assert!(text.starts_with("HTTP/1.1 200"), "/metrics が 200 でない");
    assert_eq!(
        metric_value(&text, "denno_requests_in_flight"),
        Some(0.0),
        "{proto:?}: denno_requests_in_flight が 0 でない:\n{text}"
    );
    assert_eq!(
        metric_value(&text, "denno_requests_queued"),
        Some(0.0),
        "{proto:?}: denno_requests_queued が 0 でない:\n{text}"
    );
    assert_eq!(
        metric_value(
            &text,
            "denno_requests_aborted_total{reason=\"disconnected\"}"
        ),
        Some(CYCLES as f64),
        "{proto:?}: 切断計数が {CYCLES} でない:\n{text}"
    );

    // 後始末の後、3 プロトコルの後続要求がすべて完走する (ワーカー健常)。
    for p in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        followup_ok(addr, p).await;
    }
    assert_eq!(
        state.scheduler.stats().completed,
        3,
        "{proto:?}: 後続要求の完了数が合わない"
    );
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
    assert_eq!(slot_busy(&state), 0, "{proto:?}: 後続要求後にスロットが busy");
    assert_eq!(slot_reserved(&state), 0, "{proto:?}: 後続要求後に予約が残る");
}

#[tokio::test]
async fn anthropic_sse_twenty_disconnect_cycles_recover() {
    twenty_disconnect_cycles(Proto::Anthropic).await;
}

#[tokio::test]
async fn openai_sse_twenty_disconnect_cycles_recover() {
    twenty_disconnect_cycles(Proto::OpenAi).await;
}

#[tokio::test]
async fn ollama_ndjson_twenty_disconnect_cycles_recover() {
    twenty_disconnect_cycles(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 2. 3 プロトコル混在の 20 連続切断 (サイクルごとにプロトコルを回す)
// ---------------------------------------------------------------------------

/// プロトコルを巡回させながら 20 回切断する。混在でも後始末は独立で、
/// どの Run も残らないことを確認する。
#[tokio::test]
async fn mixed_protocol_twenty_disconnect_cycles_leave_no_residue() {
    let state = test_app();
    let addr = serve(state.clone()).await;

    let protos = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];
    for cycle in 0..CYCLES {
        let proto = protos[cycle % protos.len()];
        let want = drop_point(cycle);
        let mut s = post_raw(addr, proto.path(), &proto.body(true, MAX_TOKENS)).await;

        let mut buf = String::new();
        if want == 0 {
            wait_until("実行に入る", 15, || state.scheduler.in_flight() == 1).await;
        } else {
            assert!(
                read_until_chunks(&mut s, &mut buf, proto, want, 15).await,
                "{proto:?} cycle {cycle}: {want} chunk が届かない: {buf}"
            );
        }
        drop(s);

        let started = Instant::now();
        wait_idle(&state, WAIT.as_secs()).await;
        assert!(
            started.elapsed() <= PROMPT,
            "cycle {cycle}: 後始末が遅い ({:?})",
            started.elapsed()
        );
        assert_eq!(slot_busy(&state), 0, "cycle {cycle}: スロットが漏れる");
        assert_eq!(slot_reserved(&state), 0, "cycle {cycle}: 予約が漏れる");
        wait_aborted_disconnected(&state, cycle + 1, &format!("cycle {cycle}")).await;
        assert_eq!(
            state.scheduler.stats().aborted_disconnected,
            cycle + 1,
            "cycle {cycle}: 切断打ち切り数が合わない: {:?}",
            state.scheduler.stats()
        );
    }

    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);

    let text = get_raw(addr, "/metrics").await;
    assert_eq!(
        metric_value(&text, "denno_requests_in_flight"),
        Some(0.0),
        "denno_requests_in_flight が 0 でない:\n{text}"
    );
    assert_eq!(
        metric_value(
            &text,
            "denno_requests_aborted_total{reason=\"disconnected\"}"
        ),
        Some(CYCLES as f64),
        "切断計数が {CYCLES} でない:\n{text}"
    );

    // 全 3 プロトコルの後続要求が完走する。
    for p in protos {
        followup_ok(addr, p).await;
    }
    assert_eq!(state.scheduler.stats().completed, 3);
    assert_eq!(state.scheduler.stats().aborted_disconnected, CYCLES);
    assert_eq!(slot_busy(&state), 0);
    assert_eq!(slot_reserved(&state), 0);
}
