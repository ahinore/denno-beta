//! task 4309: HTTP トランスポート境界の監査 (実 TCP ソケット)。
//!
//! `Router::oneshot` ではなく、生のバイト列を `TcpStream` に書いて応答を
//! 自前でパースする。対象は 4 系統:
//!
//! 1. `Transfer-Encoding: chunked` の JSON POST を **小さな TCP 書き込みに
//!    分割** して 3 API 形式 (Anthropic / OpenAI / Ollama) すべてで受理する。
//!    チャンクサイズ行そのものを途中で分断しても hyper が正しく再構成する。
//! 2. 上限超過ボディ (Content-Length 宣言 / chunked 実測) は OOM も接続ハングも
//!    起こさず HTTP 413 の JSON 封筒で返り、**後続の正常リクエストは 200**。
//! 3. SSE の遅い読み手が途中で FIN / RST したとき、サーバは期限内にストリームを
//!    打ち切り、KV スロット / 予約 / in-flight を 0 に戻す (slot leak 無し)。
//! 4. CORS プリフライト (OPTIONS) と、不正 / 欠落 `Content-Type` の POST。
//!
//! `Content-Type` についての現行契約: ハンドラはボディを `Bytes` で受け
//! `Content-Type` を検査しない (task 3069 / 3316 が「415 を出さない」ことを
//! 固定済み)。したがって **構文的に正しい JSON はどの Content-Type でも 200**
//! であり、これは意図的な後方互換契約。本ファイルはその契約を弱めずに、
//! 「5xx を出さない」「構文不正は Content-Type に依らず 400 の JSON 封筒」
//! を全経路で固定する。
//!
//! 決定論的・CPU のみ・実モデル不要 (ダミーモデル + 127.0.0.1 の実 TCP)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

/// 通常ボディは通り、413 のパディングだけ超える上限。
const SMALL_LIMIT: usize = 1024;
/// 応答待ちの上限 (ハングを失敗として表面化させる)。
const REPLY_WAIT: Duration = Duration::from_secs(20);
/// 切断後の後始末が「promptly」であることの上限。
const PROMPT: Duration = Duration::from_secs(3);
/// 状態遷移の期限。
const STATE_WAIT: Duration = Duration::from_secs(20);

// ---------------------------------------------------------------------------
// サーバ fixture
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(
        Box::new(denno_engine::testutil::DummyModel),
        tok,
        "denno-test",
        None,
    );
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

/// EOS を出さず forward ごとに短い delay を挟むモデル。切断しなければ
/// テスト中に完了しない長さの生成になり、途中切断の観測が決定的になる。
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

fn slow_state() -> (Arc<AppState>, Arc<AtomicUsize>) {
    let forwards = Arc::new(AtomicUsize::new(0));
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(2),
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

fn app_with(state: Arc<AppState>, cors: CorsConfig, max_body: usize) -> Router {
    denno_server::router_with_body_limit(state, cors, RateLimiter::disabled(), max_body)
}

async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント
// ---------------------------------------------------------------------------

struct WireReply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl WireReply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("応答ボディが JSON でない ({e}): {}", self.text()))
    }
}

struct RawConn {
    stream: TcpStream,
    buf: Vec<u8>,
}

async fn connect(addr: std::net::SocketAddr) -> RawConn {
    let stream = timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない");
    RawConn {
        stream,
        buf: Vec::new(),
    }
}

impl RawConn {
    async fn write_raw(&mut self, bytes: &[u8]) {
        timeout(Duration::from_secs(10), self.stream.write_all(bytes))
            .await
            .expect("書き込みがタイムアウト")
            .expect("書き込み失敗");
        self.stream.flush().await.unwrap();
    }

    async fn write_str(&mut self, s: &str) {
        self.write_raw(s.as_bytes()).await;
    }

    async fn read_more(&mut self) {
        let mut tmp = [0u8; 8192];
        let n = timeout(REPLY_WAIT, self.stream.read(&mut tmp))
            .await
            .expect("応答の読み取りがタイムアウト")
            .expect("応答の読み取りに失敗");
        assert!(
            n > 0,
            "応答が途中で切れた (EOF)。ここまで: {:?}",
            String::from_utf8_lossy(&self.buf)
        );
        self.buf.extend_from_slice(&tmp[..n]);
    }

    async fn fill_until_headers(&mut self) {
        while find_subslice(&self.buf, b"\r\n\r\n").is_none() {
            self.read_more().await;
        }
    }

    /// 1 応答を読む (Content-Length 有り / 204 の両対応)。
    async fn read_reply(&mut self) -> WireReply {
        self.fill_until_headers().await;
        let head_end = find_subslice(&self.buf, b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&self.buf[..head_end]).into_owned();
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
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
        self.buf.drain(..head_end + 4);

        let content_length = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .map(|(_, v)| v.parse::<usize>().expect("Content-Length が数値でない"));

        let body = match content_length {
            Some(n) => {
                while self.buf.len() < n {
                    self.read_more().await;
                }
                self.buf.drain(..n).collect()
            }
            None if status == 204 || status == 304 => Vec::new(),
            None => Vec::new(),
        };

        WireReply {
            status,
            headers,
            body,
        }
    }

    /// サーバが接続を閉じたか (EOF まで読み切れるか)。
    async fn is_closed(&mut self) -> bool {
        let mut tmp = [0u8; 1024];
        match timeout(Duration::from_millis(500), self.stream.read(&mut tmp)).await {
            Ok(Ok(0)) => true,
            Ok(Ok(_)) => false,
            Ok(Err(_)) => true,
            Err(_) => false,
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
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

// ---------------------------------------------------------------------------
// リクエスト / ボディ
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

const PROTOS: [Proto; 3] = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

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

    fn body(self, stream: bool, max_tokens: usize) -> String {
        match self {
            Proto::Anthropic | Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
            })
            .to_string(),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2 t3"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            })
            .to_string(),
        }
    }

    /// 非ストリーム応答の期待形。
    fn assert_completion(self, v: &Value, ctx: &str) {
        match self {
            Proto::Anthropic => {
                assert_eq!(v["type"], "message", "{ctx}: 応答が Anthropic 形式でない: {v}")
            }
            Proto::OpenAi => assert_eq!(
                v["object"], "chat.completion",
                "{ctx}: 応答が OpenAI 形式でない: {v}"
            ),
            Proto::Ollama => assert_eq!(
                v["done"],
                json!(true),
                "{ctx}: 応答が Ollama 形式でない: {v}"
            ),
        }
    }

    /// エラー封筒の形 (プロトコル別)。
    fn assert_error_envelope(self, v: &Value, ctx: &str) {
        match self {
            Proto::Anthropic => {
                assert_eq!(v["type"], "error", "{ctx}: Anthropic エラー封筒でない: {v}");
                assert!(
                    v["error"]["message"].is_string(),
                    "{ctx}: error.message が無い: {v}"
                );
            }
            Proto::OpenAi => {
                assert!(
                    v["error"]["message"].is_string(),
                    "{ctx}: OpenAI エラー封筒でない: {v}"
                );
                assert!(v["error"]["type"].is_string(), "{ctx}: error.type が無い: {v}");
            }
            Proto::Ollama => {
                assert!(
                    v["error"].is_string(),
                    "{ctx}: Ollama エラー封筒でない: {v}"
                );
            }
        }
    }
}

fn get_req(path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n")
}

fn post_json_req(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

fn post_with_content_type(path: &str, body: &str, ct: Option<&str>) -> String {
    let ct_line = match ct {
        Some(v) => format!("Content-Type: {v}\r\n"),
        None => String::new(),
    };
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\n{ct_line}Content-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

/// chunked の 1 リクエスト (`chunks` を順に `size\r\n<data>\r\n` で書く)。
fn chunked_post_req(path: &str, chunks: &[&[u8]]) -> Vec<u8> {
    let mut out = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    .into_bytes();
    for c in chunks {
        out.extend_from_slice(format!("{:x}\r\n", c.len()).as_bytes());
        out.extend_from_slice(c);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}

/// `bytes` を小さい断片 (1..=13 byte) に分けて書き、毎回タスクを譲る。
/// チャンクサイズ行の途中でも TCP セグメントが切れる状況を作る。
async fn write_in_tiny_fragments(conn: &mut RawConn, bytes: &[u8]) {
    const SIZES: [usize; 7] = [1, 2, 3, 5, 7, 11, 13];
    let mut i = 0;
    let mut k = 0;
    while i < bytes.len() {
        let n = SIZES[k % SIZES.len()].min(bytes.len() - i);
        conn.write_raw(&bytes[i..i + n]).await;
        i += n;
        k += 1;
        tokio::task::yield_now().await;
    }
}

// ---------------------------------------------------------------------------
// 1. chunked を小さな TCP 書き込みに分割 (3 API 形式)
// ---------------------------------------------------------------------------

async fn chunked_split_accepted(proto: Proto) {
    let addr = serve(app_with(
        state(None),
        CorsConfig::default(),
        SMALL_LIMIT * 64,
    ))
    .await;
    let mut conn = connect(addr).await;

    let body = proto.body(false, 2);
    let b = body.as_bytes();
    // 4 つの chunk に分け、さらに TCP 上では 1..13 byte に分断する。
    let q = b.len() / 4;
    let req = chunked_post_req(
        proto.path(),
        &[&b[..q], &b[q..2 * q], &b[2 * q..3 * q], &b[3 * q..]],
    );
    write_in_tiny_fragments(&mut conn, &req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}: chunked 分割書き込み: {}", proto.label(), r.text());
    assert_eq!(r.header("content-type"), Some("application/json; charset=utf-8"));
    proto.assert_completion(&r.json(), proto.label());
}

#[tokio::test]
async fn chunked_split_anthropic_messages_is_accepted() {
    chunked_split_accepted(Proto::Anthropic).await;
}

#[tokio::test]
async fn chunked_split_openai_chat_is_accepted() {
    chunked_split_accepted(Proto::OpenAi).await;
}

#[tokio::test]
async fn chunked_split_ollama_chat_is_accepted() {
    chunked_split_accepted(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 2. 上限超過ボディ -> 413 / 後続 200
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_content_length_is_413_and_next_request_succeeds() {
    let addr = serve(app_with(state(None), CorsConfig::default(), SMALL_LIMIT)).await;

    // Content-Length だけで上限超過を宣言する (本文は送らない)。サーバは
    // 本文を読む前に 413 を返すので、ここでハングしたら失敗。
    let mut conn = connect(addr).await;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        SMALL_LIMIT * 8
    );
    conn.write_str(&head).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 413, "CL 上限超過: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));
    let v = r.json();
    Proto::OpenAi.assert_error_envelope(&v, "CL 413");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&SMALL_LIMIT.to_string()),
        "413 メッセージに上限が無い: {v}"
    );

    // 413 の後は未読ボディを捨てるため接続は閉じられる。新しい接続での
    // 正常リクエストは 200 で完走する (サーバが生存している)。
    assert!(conn.is_closed().await, "413 後に接続が閉じられない");

    let mut fresh = connect(addr).await;
    let body = Proto::OpenAi.body(false, 2);
    fresh
        .write_str(&post_json_req(Proto::OpenAi.path(), &body))
        .await;
    let r = fresh.read_reply().await;
    assert_eq!(r.status, 200, "413 後の正常リクエスト: {}", r.text());
    Proto::OpenAi.assert_completion(&r.json(), "413 後");
}

#[tokio::test]
async fn oversized_chunked_body_is_413_and_next_request_succeeds() {
    let addr = serve(app_with(state(None), CorsConfig::default(), SMALL_LIMIT)).await;

    let mut conn = connect(addr).await;
    // 1 KiB chunk x 8 = 8 KiB (上限の 8 倍)。サイズで弾かれるので中身は
    // 何でもよい (JSON として解釈される前に 413 になる)。
    let chunk = vec![b'a'; 1024];
    let chunks: Vec<&[u8]> = (0..8).map(|_| chunk.as_slice()).collect();
    let req = chunked_post_req(Proto::Anthropic.path(), &chunks);
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 413, "chunked 上限超過: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));
    let v = r.json();
    Proto::Anthropic.assert_error_envelope(&v, "chunked 413");
    assert!(conn.is_closed().await, "chunked 413 後に接続が閉じられない");

    let mut fresh = connect(addr).await;
    let body = Proto::Anthropic.body(false, 2);
    fresh
        .write_str(&post_json_req(Proto::Anthropic.path(), &body))
        .await;
    let r = fresh.read_reply().await;
    assert_eq!(r.status, 200, "chunked 413 後の正常リクエスト: {}", r.text());
    Proto::Anthropic.assert_completion(&r.json(), "chunked 413 後");
}

// ---------------------------------------------------------------------------
// 3. 遅い SSE 読み手 + FIN / RST
// ---------------------------------------------------------------------------

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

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

async fn assert_followup_ok(addr: std::net::SocketAddr, proto: Proto, ctx: &str) {
    let mut s = connect(addr).await;
    s.write_str(&post_json_req(proto.path(), &proto.body(false, 4)))
        .await;
    let r = s.read_reply().await;
    assert_eq!(r.status, 200, "{ctx}: 後続要求が 200 でない: {}", r.text());
    proto.assert_completion(&r.json(), ctx);
}

/// SSE を 3 chunk 読んだ後、読み取りを止めて 150 ms 放置し、`abrupt` なら RST、
/// そうでなければ FIN で閉じる。期限内にスロットが解放されることを固定する。
async fn slow_reader_disconnect(abrupt: bool) {
    let (state, forwards) = slow_state();
    let addr = serve(app_with(state.clone(), CorsConfig::default(), SMALL_LIMIT * 64)).await;
    let ctx = if abrupt { "RST" } else { "FIN" };

    let mut s = connect(addr).await;
    let body = Proto::Anthropic.body(true, 120);
    s.write_str(&post_json_req(Proto::Anthropic.path(), &body))
        .await;

    // 最初の 3 つの content_block_delta が届くまで読む。
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut buf = String::new();
    let mut tmp = [0u8; 4096];
    while buf.matches("event: content_block_delta").count() < 3 {
        let remain = deadline.saturating_duration_since(Instant::now());
        assert!(!remain.is_zero(), "{ctx}: 最初の chunk が届かない: {buf}");
        let n = timeout(remain, s.stream.read(&mut tmp))
            .await
            .expect("SSE 読み取りがタイムアウト")
            .expect("SSE 読み取り失敗");
        assert!(n > 0, "{ctx}: 途中で EOF: {buf}");
        buf.push_str(&String::from_utf8_lossy(&tmp[..n]));
    }
    assert!(
        !buf.contains("event: message_stop"),
        "{ctx}: 切断前にストリームが終端した"
    );

    // 遅い読み手: 150 ms 読まずに放置する (サーバは書き続ける)。
    sleep(Duration::from_millis(150)).await;

    let started = Instant::now();
    if abrupt {
        set_linger_zero(&s.stream);
        drop(s);
    } else {
        let _ = s.stream.shutdown().await;
        drop(s);
    }

    wait_idle(&state, STATE_WAIT.as_secs()).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed <= PROMPT,
        "{ctx}: 切断後の後始末が遅い ({elapsed:?} > {PROMPT:?})"
    );
    assert_eq!(state.scheduler.in_flight(), 0, "{ctx}: in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "{ctx}: pending が残る");
    assert_eq!(slot_busy(&state), 0, "{ctx}: KV スロットが busy のまま");
    assert_eq!(slot_reserved(&state), 0, "{ctx}: KV 予約が残る");

    // 打ち切った生成が走り続けていないこと。
    let at_rest = forwards.load(Ordering::SeqCst);
    sleep(Duration::from_millis(150)).await;
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        at_rest,
        "{ctx}: idle 復帰後も forward が増えている"
    );

    assert_followup_ok(addr, Proto::Anthropic, ctx).await;
}

#[tokio::test]
async fn slow_sse_reader_fin_releases_slot_promptly() {
    slow_reader_disconnect(false).await;
}

#[tokio::test]
async fn slow_sse_reader_rst_releases_slot_promptly() {
    slow_reader_disconnect(true).await;
}

// ---------------------------------------------------------------------------
// 4. CORS プリフライト
// ---------------------------------------------------------------------------

fn preflight_req(path: &str, origin: &str) -> String {
    format!(
        "OPTIONS {path} HTTP/1.1\r\nHost: localhost\r\nOrigin: {origin}\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: content-type, x-api-key\r\n\r\n"
    )
}

#[tokio::test]
async fn cors_preflight_all_post_routes_is_204_with_headers() {
    let addr = serve(app_with(state(None), CorsConfig::default(), SMALL_LIMIT * 64)).await;
    let origin = "http://localhost:3000";

    for proto in PROTOS {
        let mut conn = connect(addr).await;
        conn.write_str(&preflight_req(proto.path(), origin)).await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 204, "{}: プリフライト: {}", proto.label(), r.text());
        assert_eq!(
            r.header("access-control-allow-origin"),
            Some(origin),
            "{}: ACAO が echo されない",
            proto.label()
        );
        assert!(
            r.header("access-control-allow-methods")
                .unwrap_or("")
                .contains("POST"),
            "{}: ACAM に POST が無い",
            proto.label()
        );
        assert_eq!(
            r.header("access-control-allow-headers"),
            Some("content-type, x-api-key"),
            "{}: ACAH が要求を反映しない",
            proto.label()
        );
        assert_eq!(r.header("access-control-max-age"), Some("86400"));
        assert_eq!(r.header("vary"), Some("Origin"));
        assert!(r.body.is_empty(), "{}: 204 にボディがある", proto.label());
    }
}

#[tokio::test]
async fn cors_preflight_disallowed_origin_omits_cors_headers() {
    let addr = serve(app_with(state(None), CorsConfig::default(), SMALL_LIMIT * 64)).await;
    let mut conn = connect(addr).await;
    conn.write_str(&preflight_req(
        Proto::OpenAi.path(),
        "https://evil.example",
    ))
    .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 204, "不許可オリジンでもプリフライト自体は 204");
    assert_eq!(r.header("access-control-allow-origin"), None);
    assert_eq!(r.header("access-control-allow-methods"), None);
    assert_eq!(r.header("vary"), None);
}

// ---------------------------------------------------------------------------
// 5. 不正 / 欠落 Content-Type の POST
// ---------------------------------------------------------------------------

/// 現行契約 (task 3069 / 3316): Content-Type は検査されない。構文的に正しい
/// JSON はどの値でも 200。5xx にはならない。
async fn valid_body_any_content_type(proto: Proto) {
    let addr = serve(app_with(state(None), CorsConfig::default(), SMALL_LIMIT * 64)).await;
    let body = proto.body(false, 2);
    for ct in [
        Some("text/plain"),
        Some("application/octet-stream"),
        Some("application/json; charset=iso-8859-1"),
        None,
    ] {
        let mut conn = connect(addr).await;
        conn.write_str(&post_with_content_type(proto.path(), &body, ct))
            .await;
        let r = conn.read_reply().await;
        assert_eq!(
            r.status,
            200,
            "{} (Content-Type {ct:?}): 正しい JSON は受理すべき: {}",
            proto.label(),
            r.text()
        );
        proto.assert_completion(&r.json(), proto.label());
    }
}

#[tokio::test]
async fn valid_body_with_unusual_content_type_anthropic() {
    valid_body_any_content_type(Proto::Anthropic).await;
}

#[tokio::test]
async fn valid_body_with_unusual_content_type_openai() {
    valid_body_any_content_type(Proto::OpenAi).await;
}

#[tokio::test]
async fn valid_body_with_unusual_content_type_ollama() {
    valid_body_any_content_type(Proto::Ollama).await;
}

/// 構文不正な JSON は Content-Type に依らず 400 の JSON 封筒 (500 ではない)。
async fn malformed_body_any_content_type(proto: Proto) {
    let addr = serve(app_with(state(None), CorsConfig::default(), SMALL_LIMIT * 64)).await;
    let body = "{not valid json";
    for ct in [
        Some("application/json"),
        Some("text/plain"),
        Some("application/octet-stream"),
        None,
    ] {
        let mut conn = connect(addr).await;
        conn.write_str(&post_with_content_type(proto.path(), body, ct))
            .await;
        let r = conn.read_reply().await;
        assert_eq!(
            r.status,
            400,
            "{} (Content-Type {ct:?}): 構文不正は 400 であるべき: {}",
            proto.label(),
            r.text()
        );
        assert_eq!(
            r.header("content-type"),
            Some("application/json"),
            "{} (Content-Type {ct:?}): エラー封筒が JSON でない",
            proto.label()
        );
        proto.assert_error_envelope(&r.json(), proto.label());
    }
}

#[tokio::test]
async fn malformed_json_any_content_type_is_400_anthropic() {
    malformed_body_any_content_type(Proto::Anthropic).await;
}

#[tokio::test]
async fn malformed_json_any_content_type_is_400_openai() {
    malformed_body_any_content_type(Proto::OpenAi).await;
}

#[tokio::test]
async fn malformed_json_any_content_type_is_400_ollama() {
    malformed_body_any_content_type(Proto::Ollama).await;
}

// ---------------------------------------------------------------------------
// 6. 認証 / ヘッダ衛生
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_401_is_json_envelope_without_key_leak_and_health_stays_open() {
    const KEY: &str = "sk-4309-secret-value";
    let addr = serve(app_with(
        state(Some(KEY)),
        CorsConfig::default(),
        SMALL_LIMIT * 64,
    ))
    .await;
    let body = Proto::Anthropic.body(false, 2);

    // 資格情報なし + 許可オリジン: 401 でも CORS ヘッダと nosniff が付き、
    // 本文にキーが現れない。
    let mut conn = connect(addr).await;
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        Proto::Anthropic.path(),
        body.len(),
        body
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 401, "認証なし: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));
    assert_eq!(r.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(
        r.header("access-control-allow-origin"),
        Some("http://localhost:3000"),
        "401 にも CORS ヘッダが付く"
    );
    Proto::Anthropic.assert_error_envelope(&r.json(), "401");
    assert!(
        !r.text().contains(KEY),
        "401 本文に設定キーが漏れている: {}",
        r.text()
    );

    // 正しいキーなら 200。
    let mut ok = connect(addr).await;
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: localhost\r\nx-api-key: {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        Proto::Anthropic.path(),
        body.len(),
        body
    );
    ok.write_str(&req).await;
    let r = ok.read_reply().await;
    assert_eq!(r.status, 200, "正しいキー: {}", r.text());
    Proto::Anthropic.assert_completion(&r.json(), "認証 200");

    // /health は認証不要。
    let mut health = connect(addr).await;
    health.write_str(&get_req("/health")).await;
    let r = health.read_reply().await;
    assert_eq!(r.status, 200, "/health は認証不要: {}", r.text());
}
