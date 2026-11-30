//! Task 3206: HTTP/1.1 の `Connection` ヘッダ (close / keep-alive / 複数トークン)
//! と HTTP/1.0 の接続寿命、複数リクエストの持続接続、待機中ソケット (idle socket)
//! の後始末を実ループバックソケットで固定する。
//!
//! 既存テストとの分担:
//! - `http_wire_edges_2801.rs` … keep-alive 4 往復 / pipelining / chunked / 431
//! - `http1_framing_resilience_3051.rs` … フレーミング境界 (chunked 境界 / 切断 /
//!   slowloris) と `Connection: close` / HTTP/1.0 の 1 本ずつ
//! - 本ファイル … `Connection` ヘッダの解釈そのもの (大小文字 / 複数トークン /
//!   競合時の優先順位)、HTTP/1.0 + keep-alive の持続、複数接続の持続往復、
//!   **idle socket がサーバ資源を握らないこと** と **クライアントが閉じた idle
//!   socket の fd が回収されること**
//!
//! 監査で確定した実挙動 (axum 0.7.9 / hyper 1.12 のサーバ、2026-11-30 実測):
//! - HTTP/1.1 の既定は keep-alive。応答に `Connection` ヘッダは付かない。
//! - `Connection: close` は応答に `connection: close` を返して閉じる。
//!   複数トークン (`keep-alive, close`) でも close が勝つ。トークンは大小文字を
//!   区別しない。
//! - HTTP/1.0 は `Connection: keep-alive` を付けたときだけ持続する。その応答は
//!   `HTTP/1.0` + `connection: keep-alive`。付けなければ 1 往復で閉じ、応答に
//!   `Connection` ヘッダは付かない (`Connection: close` を明示しても付かない)。
//! - サーバ側に idle タイムアウトは無い (hyper 既定)。idle の keep-alive 接続は
//!   開いたまま残るが、スケジューラのスロット / in_flight / pending は握らない。
//! - クライアントが idle 接続を閉じると、サーバ側の受け入れ済み fd は回収される
//!   (テストはプロセス内の `/proc/self/fd` 本数で確認する)。
//! - 既知の上流制約 (テストでは固定しない): 要求を書いた直後、サーバが読む前に
//!   FIN が届くと hyper 1.12 は応答を返さず接続を畳む (即時 half-close で 0/5、
//!   1 ms 待つと 5/5 応答)。RFC 7230 §6.6 は half-close 後も応答を求める。
//!
//! 応答はすべてバイト列から自前でパースする (`Router::oneshot` を通さない)。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};

const BODY_LIMIT: usize = 64 * 1024;

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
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

fn app_with(state: Arc<AppState>) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

/// 実 TCP ポートで serve する。状態 (スケジューラ計数) を読めるよう Arc も返す。
async fn serve() -> (std::net::SocketAddr, Arc<AppState>) {
    let st = state();
    let app = app_with(st.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, st)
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

/// 生の HTTP/1.x 接続。応答はバイト列から自前で切り出す。
struct RawConn {
    stream: TcpStream,
    buf: Vec<u8>,
}

struct WireReply {
    version: String,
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

    fn connection(&self) -> Option<String> {
        self.header("connection").map(|v| v.to_ascii_lowercase())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("応答ボディが JSON でない ({e}): {}", self.text()))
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
        let n = timeout(Duration::from_secs(20), self.stream.read(&mut tmp))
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

    /// 1 応答を読み切る (Content-Length 有り / chunked / ボディ無し)。
    async fn read_reply(&mut self) -> WireReply {
        self.fill_until_headers().await;
        let head_end = find_subslice(&self.buf, b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&self.buf[..head_end]).into_owned();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().expect("ステータス行が無い");
        let mut parts = status_line.split_whitespace();
        let version = parts.next().unwrap_or("").to_string();
        assert!(
            version == "HTTP/1.1" || version == "HTTP/1.0",
            "ステータス行が HTTP/1.x でない: {status_line:?}"
        );
        let status: u16 = parts
            .next()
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
        let chunked = headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding") && v.eq_ignore_ascii_case("chunked")
        });

        let body = if let Some(n) = content_length {
            while self.buf.len() < n {
                self.read_more().await;
            }
            self.buf.drain(..n).collect()
        } else if chunked {
            self.read_chunked_body().await
        } else {
            Vec::new()
        };

        WireReply {
            version,
            status,
            headers,
            body,
        }
    }

    async fn read_chunked_body(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let pos = loop {
                if let Some(pos) = find_subslice(&self.buf, b"\r\n") {
                    break pos;
                }
                self.read_more().await;
            };
            let line = String::from_utf8_lossy(&self.buf[..pos]).into_owned();
            let size_str = line.split(';').next().unwrap().trim().to_string();
            let size = usize::from_str_radix(&size_str, 16)
                .unwrap_or_else(|_| panic!("chunk サイズが不正: {line:?}"));
            self.buf.drain(..pos + 2);
            if size == 0 {
                while find_subslice(&self.buf, b"\r\n").is_none() {
                    self.read_more().await;
                }
                let p = find_subslice(&self.buf, b"\r\n").unwrap();
                self.buf.drain(..p + 2);
                return out;
            }
            while self.buf.len() < size + 2 {
                self.read_more().await;
            }
            out.extend_from_slice(&self.buf[..size]);
            assert_eq!(
                &self.buf[size..size + 2],
                b"\r\n",
                "chunk の終端が CRLF でない"
            );
            self.buf.drain(..size + 2);
        }
    }

    /// サーバが接続を閉じたか (EOF まで読み切れるか) を確かめる。
    async fn is_closed(&mut self) -> bool {
        let mut tmp = [0u8; 1024];
        match timeout(probe_window(), self.stream.read(&mut tmp)).await {
            Ok(Ok(0)) => true,
            Ok(Ok(_)) => false,
            Ok(Err(_)) => true,
            Err(_) => false, // タイムアウト = 開いたまま
        }
    }

    /// 何も届かないこと (閉じている or 無音) を確かめ、閉じていれば true。
    async fn expect_silence_or_eof(&mut self, secs: u64) -> bool {
        let mut tmp = [0u8; 1024];
        match timeout(Duration::from_secs(secs), self.stream.read(&mut tmp)).await {
            Ok(Ok(0)) => true,
            Ok(Ok(n)) => panic!(
                "閉じたはずの接続から {n} バイト届いた: {:?}",
                String::from_utf8_lossy(&tmp[..n])
            ),
            Ok(Err(_)) => true,
            Err(_) => false,
        }
    }

    async fn shutdown_write(&mut self) {
        self.stream.shutdown().await.unwrap();
    }
}

/// ソケットが開いたままかを確かめる観測窓 (task 3579)。
///
/// サーバは応答を書き終えた直後に (閉じる接続なら) 同期的に close するので、
/// 閉じる接続なら EOF はすぐ読める。開いたままの接続だけが窓いっぱい待つ。
/// 既定 250 ms は「閉じるなら即 EOF」という性質に対する十分な余裕で、
/// `DENNO_TEST_SOCKET_PROBE_MS` で延ばせる。
fn probe_window() -> Duration {
    let ms = std::env::var("DENNO_TEST_SOCKET_PROBE_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .unwrap_or(250);
    Duration::from_millis(ms)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn chat_body(max_tokens: usize) -> String {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    })
    .to_string()
}

fn get_req(path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n")
}

fn get_req_with_connection(path: &str, connection: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: {connection}\r\n\r\n")
}

fn post_json_req_with_connection(path: &str, body: &str, connection: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: {connection}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

/// サーバがまだ正常に応答できること (ループが落ちていない) を新規接続で確かめる。
async fn assert_server_alive(addr: std::net::SocketAddr) {
    let mut c = connect(addr).await;
    c.write_str(&get_req("/health")).await;
    let r = c.read_reply().await;
    assert_eq!(r.status, 200, "サーバループが死んでいる: {}", r.text());
}

fn in_flight(st: &AppState) -> usize {
    st.scheduler.in_flight()
}

fn pending(st: &AppState) -> usize {
    st.scheduler.pending()
}

async fn wait_idle(st: &AppState, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if in_flight(st) == 0 && pending(st) == 0 {
            return;
        }
        sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "スケジューラが idle に戻らない: in_flight={} pending={}",
        in_flight(st),
        pending(st)
    );
}

/// プロセス内の開いている fd 本数 (サーバは同一プロセスで動く)。
fn fd_count() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("/proc/self/fd が読めない")
        .count()
}

/// fd 本数が `at_most` 以下になるまで待つ (回収は非同期なので期限付きで待つ)。
async fn wait_fd_count_at_most(at_most: usize, secs: u64) -> usize {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        let n = fd_count();
        if n <= at_most {
            return n;
        }
        if Instant::now() >= deadline {
            return n;
        }
        sleep(Duration::from_millis(25)).await;
    }
}

// ---------------------------------------------------------------------------
// 1. Connection: close
// ---------------------------------------------------------------------------

/// `Connection: close` は応答に `connection: close` を返し、ボディ送出後に閉じる。
/// 同じソケットへ次のリクエストを書いても応答は来ない。
#[tokio::test]
async fn connection_close_is_echoed_and_socket_shuts_after_response() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    conn.write_str(&get_req_with_connection("/health", "close"))
        .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(
        r.connection().as_deref(),
        Some("close"),
        "Connection: close の応答に connection: close が無い: {:?}",
        r.headers
    );
    assert_eq!(r.text(), r#"{"status":"ok"}"#);
    assert!(conn.is_closed().await, "Connection: close なのに閉じない");

    // 閉じたソケットへの後続リクエストに応答は無い (書き込み自体は成功しうる)。
    let _ = conn.stream.write_all(get_req("/health").as_bytes()).await;
    let _ = conn.expect_silence_or_eof(2).await;

    wait_idle(&st, 5).await;
    assert_eq!((in_flight(&st), pending(&st)), (0, 0));
}

/// 推論 (POST) でも `Connection: close` はボディ全体を返してから閉じる。
/// 応答は完全な JSON で、フレーミングは content-length のまま。
#[tokio::test]
async fn connection_close_on_chat_completion_delivers_full_body_then_closes() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    conn.write_str(&post_json_req_with_connection(
        "/v1/chat/completions",
        &body,
        "close",
    ))
    .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.connection().as_deref(), Some("close"));
    assert!(
        r.header("content-length").is_some(),
        "content-length が無い"
    );
    let v = r.json();
    assert_eq!(v["object"], "chat.completion", "応答が壊れている: {v}");
    assert_eq!(v["usage"]["completion_tokens"], 4);
    assert!(conn.is_closed().await, "推論の close で閉じない");

    wait_idle(&st, 5).await;
    assert_eq!((in_flight(&st), pending(&st)), (0, 0));
    assert_server_alive(addr).await;
}

// ---------------------------------------------------------------------------
// 2. Connection: keep-alive
// ---------------------------------------------------------------------------

/// HTTP/1.1 で `Connection: keep-alive` を明示しても応答に `Connection` は付かず、
/// 接続は開いたまま 5 往復できる。毎回 x-request-id が進む。
#[tokio::test]
async fn explicit_keep_alive_keeps_http11_socket_open_for_five_requests() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    let mut ids = Vec::new();
    for i in 0..5 {
        conn.write_str(&get_req_with_connection("/health", "keep-alive"))
            .await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 200, "#{i}: {}", r.text());
        assert_eq!(
            r.connection(),
            None,
            "#{i}: HTTP/1.1 keep-alive なのに Connection ヘッダが付いた: {:?}",
            r.headers
        );
        ids.push(
            r.header("x-request-id")
                .unwrap_or_else(|| panic!("#{i}: x-request-id が無い"))
                .to_string(),
        );
    }
    let unique: std::collections::HashSet<&String> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "x-request-id が重複: {ids:?}");
    assert!(!conn.is_closed().await, "keep-alive 5 往復で閉じた");
    wait_idle(&st, 5).await;
}

/// `Connection` のトークンは大小文字を区別しない。
/// 大文字の CLOSE は閉じ、`Keep-Alive` は開いたまま。
#[tokio::test]
async fn connection_tokens_are_case_insensitive() {
    let (addr, _st) = serve().await;

    let mut upper_close = connect(addr).await;
    upper_close
        .write_str("GET /health HTTP/1.1\r\nHost: localhost\r\nCONNECTION: CLOSE\r\n\r\n")
        .await;
    let r = upper_close.read_reply().await;
    assert_eq!(r.status, 200);
    assert_eq!(r.connection().as_deref(), Some("close"));
    assert!(upper_close.is_closed().await, "大文字 CLOSE で閉じない");

    let mut mixed_keep = connect(addr).await;
    mixed_keep
        .write_str("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: Keep-Alive\r\n\r\n")
        .await;
    let r = mixed_keep.read_reply().await;
    assert_eq!(r.status, 200);
    assert_eq!(
        r.connection(),
        None,
        "Keep-Alive に Connection ヘッダが付いた"
    );
    assert!(!mixed_keep.is_closed().await, "Keep-Alive で閉じた");
}

/// 複数トークンで close と keep-alive が並ぶときは close が勝つ (どちらの順でも)。
#[tokio::test]
async fn close_token_wins_over_keep_alive_in_multi_token_header() {
    let (addr, _st) = serve().await;

    for header in ["keep-alive, close", "close, keep-alive"] {
        let mut conn = connect(addr).await;
        conn.write_str(&get_req_with_connection("/health", header))
            .await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 200, "{header}: {}", r.text());
        assert_eq!(
            r.connection().as_deref(),
            Some("close"),
            "{header}: close が勝たない: {:?}",
            r.headers
        );
        assert!(conn.is_closed().await, "{header}: 閉じない");
    }
}

// ---------------------------------------------------------------------------
// 3. HTTP/1.0
// ---------------------------------------------------------------------------

/// HTTP/1.0 で `Connection` を付けない要求は 1 往復で閉じる。
/// 応答バージョンは HTTP/1.0 で、`Connection` ヘッダは付かない。
#[tokio::test]
async fn http10_plain_request_is_single_shot() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    conn.write_str("GET /health HTTP/1.0\r\n\r\n").await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(
        r.version, "HTTP/1.0",
        "HTTP/1.0 要求への応答が {}",
        r.version
    );
    assert_eq!(
        r.connection(),
        None,
        "HTTP/1.0 に Connection ヘッダが付いた"
    );
    assert_eq!(r.text(), r#"{"status":"ok"}"#);
    assert!(conn.is_closed().await, "HTTP/1.0 が閉じない");

    wait_idle(&st, 5).await;
    assert_server_alive(addr).await;
}

/// HTTP/1.0 + `Connection: keep-alive` は持続する。応答は HTTP/1.0 で
/// `connection: keep-alive` を返し、3 往復しても開いたまま。
#[tokio::test]
async fn http10_with_keep_alive_token_persists_across_three_requests() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    for i in 0..3 {
        conn.write_str("GET /health HTTP/1.0\r\nConnection: keep-alive\r\n\r\n")
            .await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 200, "#{i}: {}", r.text());
        assert_eq!(r.version, "HTTP/1.0", "#{i}: 応答が {}", r.version);
        assert_eq!(
            r.connection().as_deref(),
            Some("keep-alive"),
            "#{i}: HTTP/1.0 keep-alive の応答に connection: keep-alive が無い: {:?}",
            r.headers
        );
    }
    assert!(
        !conn.is_closed().await,
        "HTTP/1.0 keep-alive が 3 往復で閉じた"
    );
    wait_idle(&st, 5).await;
}

/// HTTP/1.0 の POST は Content-Length でフレーミングされ、推論を完了して閉じる。
/// (Host ヘッダ無しでも受理される。)
#[tokio::test]
async fn http10_post_with_content_length_completes_and_closes() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    let body = chat_body(3);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.version, "HTTP/1.0");
    let v = r.json();
    assert_eq!(v["object"], "chat.completion", "応答が壊れている: {v}");
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert!(conn.is_closed().await, "HTTP/1.0 POST の後に閉じない");

    wait_idle(&st, 5).await;
    assert_server_alive(addr).await;
}

/// HTTP/1.0 に `Connection: close` を明示しても 1 往復で閉じる
/// (HTTP/1.0 では close が既定なので応答ヘッダは付かない)。
#[tokio::test]
async fn http10_explicit_close_is_single_shot() {
    let (addr, _st) = serve().await;
    let mut conn = connect(addr).await;

    conn.write_str("GET /health HTTP/1.0\r\nConnection: close\r\n\r\n")
        .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.version, "HTTP/1.0");
    assert!(conn.is_closed().await, "HTTP/1.0 + close が閉じない");
}

// ---------------------------------------------------------------------------
// 4. 複数リクエスト / 複数接続の持続
// ---------------------------------------------------------------------------

/// 1 本の keep-alive 接続で 25 往復しても壊れない (逐次)。ID は毎回別。
#[tokio::test]
async fn persistent_connection_survives_25_sequential_requests() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    let mut ids = std::collections::HashSet::new();
    for i in 0..25 {
        conn.write_str(&get_req("/health")).await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 200, "#{i}: {}", r.text());
        let id = r
            .header("x-request-id")
            .unwrap_or_else(|| panic!("#{i}: x-request-id が無い"))
            .to_string();
        assert!(ids.insert(id.clone()), "#{i}: x-request-id が重複: {id}");
        assert_eq!((in_flight(&st), pending(&st)), (0, 0), "#{i}: 計数が残った");
    }
    assert!(!conn.is_closed().await, "25 往復で接続が閉じた");
}

/// 4 本の持続接続を交互に使う (各 5 往復)。接続ごとに独立して応答し、
/// どれも閉じない。最後に 4 本とも 1 往復追加で使える。
#[tokio::test]
async fn four_persistent_connections_interleaved_stay_independent() {
    let (addr, st) = serve().await;
    let mut conns = Vec::new();
    for _ in 0..4 {
        conns.push(connect(addr).await);
    }

    for round in 0..5 {
        for (i, c) in conns.iter_mut().enumerate() {
            c.write_str(&get_req("/health")).await;
            let r = c.read_reply().await;
            assert_eq!(r.status, 200, "conn {i} round {round}: {}", r.text());
            assert_eq!(r.text(), r#"{"status":"ok"}"#);
        }
    }
    for (i, c) in conns.iter_mut().enumerate() {
        assert!(!c.is_closed().await, "conn {i} が途中で閉じた");
        c.write_str(&get_req("/v1/models")).await;
        let r = c.read_reply().await;
        assert_eq!(r.status, 200, "conn {i} 追加往復: {}", r.text());
        assert!(r.json()["data"].is_array(), "conn {i} が /v1/models でない");
    }
    wait_idle(&st, 5).await;
}

// ---------------------------------------------------------------------------
// 5. idle socket の後始末
// ---------------------------------------------------------------------------

/// 応答後に何も送らない keep-alive 接続は、サーバ側の idle タイムアウトでは
/// 切られない (hyper 既定 = 無し)。idle 中もスケジューラ資源を握らず、
/// 別クライアントは即応答でき、idle 接続は後から再利用できる。
#[tokio::test]
async fn idle_keep_alive_socket_holds_no_scheduler_resources_and_stays_usable() {
    let (addr, st) = serve().await;

    let mut idle = connect(addr).await;
    idle.write_str(&get_req("/health")).await;
    let r = idle.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());

    // idle 中: 計数は 0 のまま。
    for _ in 0..6 {
        sleep(Duration::from_millis(250)).await; // 計 1.5 秒
        assert_eq!(
            (in_flight(&st), pending(&st)),
            (0, 0),
            "idle 接続がスケジューラ資源を握っている"
        );
    }

    // 別クライアントは即応答。
    let mut other = connect(addr).await;
    other.write_str(&get_req("/health")).await;
    let r = timeout(Duration::from_secs(5), other.read_reply())
        .await
        .expect("idle 接続に引きずられて別クライアントが応答しない");
    assert_eq!(r.status, 200, "{}", r.text());

    // idle だった接続は 1.5 秒後も再利用できる (サーバ側 idle タイムアウト無し)。
    idle.write_str(&get_req("/v1/models")).await;
    let r = timeout(Duration::from_secs(5), idle.read_reply())
        .await
        .expect("idle 後の再利用に応答が無い");
    assert_eq!(r.status, 200, "idle 後の再利用: {}", r.text());
    assert!(r.json()["data"].is_array());
    assert!(!idle.is_closed().await, "idle 後に接続が閉じた");
}

/// クライアントが idle 接続を閉じると、サーバ側の受け入れ済み fd は回収される。
/// 16 本を同時に開いて 1 往復ずつ使い、全部閉じたあと fd 本数が元に戻る。
#[tokio::test]
async fn idle_sockets_closed_by_client_are_reclaimed() {
    let (addr, st) = serve().await;

    // 1 本ウォームアップして、初回の遅延した fd 確保を baseline の前に済ませる。
    {
        let mut warm = connect(addr).await;
        warm.write_str(&get_req("/health")).await;
        let r = warm.read_reply().await;
        assert_eq!(r.status, 200);
    }
    sleep(Duration::from_millis(100)).await;
    let baseline = fd_count();

    const N: usize = 16;
    let mut conns = Vec::new();
    for _ in 0..N {
        conns.push(connect(addr).await);
    }
    for c in conns.iter_mut() {
        c.write_str(&get_req("/health")).await;
        let r = c.read_reply().await;
        assert_eq!(r.status, 200, "{}", r.text());
    }
    // クライアント側の fd も含めて増えているはず (回収前の対照)。
    let during = fd_count();
    assert!(
        during >= baseline + N,
        "接続を開いても fd が増えていない: baseline={baseline} during={during}"
    );

    // クライアント側を全部閉じる → サーバ側の受け入れ fd も回収される。
    drop(conns);
    let after = wait_fd_count_at_most(baseline, 10).await;
    assert!(
        after <= baseline,
        "idle 接続を閉じても fd が回収されない: baseline={baseline} after={after}"
    );

    wait_idle(&st, 5).await;
    assert_server_alive(addr).await;
}

/// 1 バイトも送らないまま放棄された接続 (silent socket) も、クライアントが
/// 閉じればサーバ側 fd が回収される。サーバループは生きている。
#[tokio::test]
async fn abandoned_silent_sockets_do_not_leak_server_fds() {
    let (addr, st) = serve().await;
    sleep(Duration::from_millis(100)).await;
    let baseline = fd_count();

    const N: usize = 12;
    let mut silent = Vec::new();
    for _ in 0..N {
        silent.push(connect(addr).await);
    }
    let during = fd_count();
    assert!(
        during >= baseline + N,
        "silent 接続で fd が増えていない: baseline={baseline} during={during}"
    );

    drop(silent);
    let after = wait_fd_count_at_most(baseline, 10).await;
    assert!(
        after <= baseline,
        "silent 接続の fd が回収されない: baseline={baseline} after={after}"
    );

    wait_idle(&st, 5).await;
    assert_server_alive(addr).await;
}

/// 応答を読み切ったあとクライアントが書き込み側だけ閉じる (half-close) と、
/// サーバは idle 接続の EOF を見て自分の側を閉じ、fd を回収する。
///
/// 参考 (テストでは固定しない実測): 要求を書いた直後、サーバが読む前に FIN が
/// 届くと、hyper 1.12 はディスパッチせず接続を畳み、応答を返さない
/// (0/5)。1 ms 待つと 5/5 で応答する。RFC 7230 §6.6 は half-close 後も応答を
/// 返すことを求めているので、これは上流 (hyper) 側の制約として REPORT に書く。
#[tokio::test]
async fn half_closed_idle_socket_is_closed_by_server_and_reclaimed() {
    let (addr, st) = serve().await;
    sleep(Duration::from_millis(100)).await;
    let baseline = fd_count();

    let mut conn = connect(addr).await;
    conn.write_str(&get_req("/health")).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());

    // 書き込み側だけ閉じる。サーバは idle 接続の EOF で閉じる。
    conn.shutdown_write().await;
    assert!(
        conn.expect_silence_or_eof(5).await,
        "half-close された idle 接続をサーバが閉じない"
    );
    drop(conn);

    let after = wait_fd_count_at_most(baseline, 10).await;
    assert!(
        after <= baseline,
        "half-close した接続の fd が回収されない: baseline={baseline} after={after}"
    );

    wait_idle(&st, 5).await;
    assert_server_alive(addr).await;
}

/// 正常終了した持続接続がスケジューラ計数に残らないことの対照:
/// 推論を 3 本同じ接続で流し、終了後 in_flight / pending が 0。
#[tokio::test]
async fn persistent_connection_chat_completions_leave_no_counters() {
    let (addr, st) = serve().await;
    let mut conn = connect(addr).await;

    let body = chat_body(2);
    for i in 0..3 {
        conn.write_str(&post_json_req_with_connection(
            "/v1/chat/completions",
            &body,
            "keep-alive",
        ))
        .await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 200, "#{i}: {}", r.text());
        assert_eq!(r.json()["object"], "chat.completion", "#{i}");
        assert_eq!((in_flight(&st), pending(&st)), (0, 0), "#{i}: 計数が残った");
    }
    assert!(!conn.is_closed().await, "推論 3 本で接続が閉じた");
}
