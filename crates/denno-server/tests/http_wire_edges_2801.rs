//! task 2801: HTTP/1.1 ワイヤレベルの端 (keep-alive / pipelining /
//! chunked 転送 / 過大ヘッダ) を実ソケットで固定する。
//!
//! これまでの HTTP テストは `Router::oneshot` (プロセス内) か、
//! `Connection: close` の 1 往復だけで、**ハイパーの HTTP/1.1 実装が
//! ワイヤ上でどう振る舞うか** (接続再利用・pipelining・chunked デコード・
//! ヘッダ上限) は検証されていなかった。ここでは生のバイト列を
//! `TcpStream` に書き、応答も自前でパースする。
//!
//! - 1 本の keep-alive 接続で health -> 推論 -> metrics -> 404 を順に往復
//! - 同じ接続へ 2 リクエストをまとめて書く pipelining でも両方返る
//! - `Transfer-Encoding: chunked` の JSON POST (小分け / 0 バイト / 上限超過)
//! - 過大ヘッダ (431) / 重複 Content-Length (400) / 不正リクエスト行 (400)
//!   の後もサーバループが生きている (新規接続で 200)

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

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

fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

/// 実 TCP ポートで serve する (バックグラウンドタスク)。
async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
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

/// 生の HTTP/1.1 接続。応答はバイト列から自前で切り出す。
struct RawConn {
    stream: TcpStream,
    buf: Vec<u8>,
}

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

    /// ヘッダ終端 (\r\n\r\n) までバッファを埋める。
    async fn fill_until_headers(&mut self) {
        loop {
            if let Some(pos) = find_subslice(&self.buf, b"\r\n\r\n") {
                let _ = pos;
                return;
            }
            self.read_more().await;
        }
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

    /// 1 応答を読み切る (Content-Length 有り / 無しの両対応)。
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
            status,
            headers,
            body,
        }
    }

    /// すでに `self.buf` に読み始めた chunked ボディをデコードする。
    async fn read_chunked_body(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            // サイズ行を待つ。
            loop {
                if let Some(pos) = find_subslice(&self.buf, b"\r\n") {
                    let line = String::from_utf8_lossy(&self.buf[..pos]).into_owned();
                    let size_str = line.split(';').next().unwrap().trim().to_string();
                    let size = usize::from_str_radix(&size_str, 16)
                        .unwrap_or_else(|_| panic!("chunk サイズが不正: {line:?}"));
                    self.buf.drain(..pos + 2);
                    if size == 0 {
                        // 終端チャンク + trailer 終端。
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
                    assert_eq!(&self.buf[size..size + 2], b"\r\n", "chunk の終端が CRLF でない");
                    self.buf.drain(..size + 2);
                    break;
                }
                self.read_more().await;
            }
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

fn post_json_req(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

/// chunked の 1 リクエスト。`chunks` を順に `size\r\n<data>\r\n` で書き、0 で閉じる。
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

// ---------------------------------------------------------------------------
// 1. keep-alive で 1 本の接続を使い回す
// ---------------------------------------------------------------------------

#[tokio::test]
async fn keep_alive_connection_serves_four_requests_in_sequence() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    // (1) health
    conn.write_str(&get_req("/health")).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "health: {}", r.text());
    assert_eq!(
        r.header("connection").map(str::to_ascii_lowercase).as_deref(),
        None,
        "HTTP/1.1 の keep-alive で Connection: close を返してはいけない"
    );

    // (2) 推論 (同じ接続のまま)
    let body = chat_body(4);
    conn.write_str(&post_json_req("/v1/chat/completions", &body))
        .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "inference: {}", r.text());
    let v = r.json();
    assert_eq!(v["object"], "chat.completion", "推論の応答が想定外: {v}");

    // (3) metrics
    conn.write_str(&get_req("/metrics")).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "metrics: {}", r.text());
    assert!(
        r.text().contains("denno_http_requests_total"),
        "metrics の本文が想定外"
    );

    // (4) 404 (同じ接続のまま)
    conn.write_str(&get_req("/definitely-not-a-route")).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 404, "404 経路: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));

    // 4 往復を終えても接続は開いたまま (keep-alive が効いている)。
    assert!(!conn.is_closed().await, "4 往復後に接続が閉じられた");
}

/// 同じ接続へ 2 リクエストをまとめて書く (HTTP/1.1 pipelining) と、
/// 応答も書いた順に 2 つ返る。
#[tokio::test]
async fn pipelined_requests_on_one_connection_both_answered() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let mut both = get_req("/health");
    both.push_str(&get_req("/ready"));
    conn.write_str(&both).await;

    let first = conn.read_reply().await;
    let second = conn.read_reply().await;
    assert_eq!(first.status, 200, "pipelined #1 (health): {}", first.text());
    assert!(
        second.status == 200 || second.status == 503,
        "pipelined #2 (ready) は 200/503 のどちらか: {} {}",
        second.status,
        second.text()
    );
    assert!(!conn.is_closed().await, "pipelining 後に接続が閉じられた");
}

/// `Expect: 100-continue` を送ると、ボディを送る前に `100 Continue` が返り、
/// 続けて本文を送れば通常の応答が返る (keep-alive も維持)。
#[tokio::test]
async fn expect_100_continue_is_honoured_before_body() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    conn.write_str(&head).await;

    // 100 Continue は空ヘッダで返る (本文なし)。
    let interim = conn.read_reply().await;
    assert_eq!(interim.status, 100, "100 Continue が返らない");

    // 本文を送ると通常の応答。
    conn.write_str(&body).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "100-continue 後の本文: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
    assert!(!conn.is_closed().await, "100-continue 後に接続が閉じられた");
}

/// `Transfer-Encoding: chunked` と `Content-Length` が同居したら
/// RFC 7230 §3.3.3 どおり TE を優先して本文を読み、曖昧さを残さないため
/// 接続を閉じる (リクエストスマグリング対策)。
#[tokio::test]
async fn chunked_with_content_length_prefers_transfer_encoding() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let mut req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
        body.len(),
        body.len()
    )
    .into_bytes();
    req.extend_from_slice(body.as_bytes());
    req.extend_from_slice(b"\r\n0\r\n\r\n");
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "TE + CL 同居: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
    assert_eq!(
        r.header("connection").map(str::to_ascii_lowercase).as_deref(),
        Some("close"),
        "TE と CL の同居は曖昧なので接続を閉じる"
    );
}

// ---------------------------------------------------------------------------
// 2. Transfer-Encoding: chunked
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chunked_json_body_split_into_three_chunks_is_accepted() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let b = body.as_bytes();
    let a = b.len() / 3;
    let req = chunked_post_req("/v1/chat/completions", &[&b[..a], &b[a..2 * a], &b[2 * a..]]);
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "chunked の小分けボディ: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// 0 バイト (即終端) の chunked ボディは空ボディ扱いで 400。
#[tokio::test]
async fn chunked_zero_byte_body_is_400_json_error() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let req = chunked_post_req("/v1/chat/completions", &[]);
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 400, "0 バイト chunked: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));
    let v = r.json();
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
}

/// 上限を超える chunked ボディは 413 (JSON 封筒・上限値をメッセージに含む)。
#[tokio::test]
async fn oversized_chunked_body_is_413_with_limit_in_message() {
    let limit = 1024;
    let addr = serve(app_with_body_limit(limit)).await;
    let mut conn = connect(addr).await;

    // 1 KB の chunk を 8 個 = 8 KB (上限の 8 倍)。
    let chunk = vec![b'a'; 1024];
    let chunks: Vec<&[u8]> = (0..8).map(|_| chunk.as_slice()).collect();
    let req = chunked_post_req("/v1/chat/completions", &chunks);
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 413, "chunked 上限超過: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));
    let v = r.json();
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&limit.to_string()),
        "413 メッセージに上限 ({limit}) が無い: {v}"
    );

    // 413 (ボディを読み切らずに返した) の後は hyper が接続を閉じる。
    // 同じ接続での後続リクエストは期待せず、新しい接続でサーバが健常なことを見る。
    assert!(
        conn.is_closed().await,
        "ボディ上限超過の 413 後は接続が閉じられる (未読ボディを捨てるため)"
    );
    let body = chat_body(4);
    let mut fresh = connect(addr).await;
    fresh
        .write_str(&post_json_req("/v1/chat/completions", &body))
        .await;
    let r = fresh.read_reply().await;
    assert_eq!(r.status, 200, "413 後の後続リクエスト: {}", r.text());
}

// ---------------------------------------------------------------------------
// 3. 過大ヘッダ / 重複 Content-Length / 不正リクエスト行
// ---------------------------------------------------------------------------

/// サーバがまだ正常に応答できること (ループが落ちていない) を新規接続で確かめる。
async fn assert_server_alive(addr: std::net::SocketAddr) {
    let mut c = connect(addr).await;
    c.write_str(&get_req("/health")).await;
    let r = c.read_reply().await;
    assert_eq!(r.status, 200, "サーバループが死んでいる: {}", r.text());
}

#[tokio::test]
async fn too_many_headers_is_431_and_loop_survives() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    // ヘッダ本数の上限 (hyper 既定 100) を超える 200 本を送る。
    let mut req = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    for i in 0..200 {
        req.push_str(&format!("X-Pad-{i}: v\r\n"));
    }
    req.push_str("\r\n");

    let mut conn = connect(addr).await;
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 431, "過大ヘッダ (200 本) は 431: {}", r.text());

    assert_server_alive(addr).await;
}

#[tokio::test]
async fn oversized_single_header_is_rejected_and_loop_survives() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    // 1 本が 512 KiB のヘッダ (hyper の読み取りバッファ上限を超える)。
    let big = "x".repeat(512 * 1024);
    let req = format!("GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: {big}\r\n\r\n");

    let mut conn = connect(addr).await;
    // サーバが途中で 431 を返して書き込み側が切られる場合があるので、
    // 書き込みエラーは無視して応答だけ読む。
    let _ = timeout(Duration::from_secs(10), conn.stream.write_all(req.as_bytes())).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 431, "過大な単一ヘッダは 431: {}", r.text());

    assert_server_alive(addr).await;
}

/// 矛盾する Content-Length (値が違う重複) はリクエストスマグリングの温床なので
/// 400 で拒否される。同じ値の重複は RFC 7230 §3.3.2 が許すため hyper は受理する
/// (そちらは下のテストで 200 を固定する)。
#[tokio::test]
async fn conflicting_content_length_is_400_and_loop_survives() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let body = chat_body(4);

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nContent-Length: {m}\r\n\r\n{body}",
        n = body.len(),
        m = body.len() + 1,
    );
    let mut conn = connect(addr).await;
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(
        r.status,
        400,
        "矛盾する Content-Length は 400: {}",
        r.text()
    );

    assert_server_alive(addr).await;
}

/// 同じ値の Content-Length 重複は RFC 7230 §3.3.2 の許容範囲なので、
/// hyper は受理して通常どおり処理する (拒否しない = 仕様どおり)。
#[tokio::test]
async fn identical_duplicate_content_length_is_accepted() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let body = chat_body(4);

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nContent-Length: {n}\r\n\r\n{body}",
        n = body.len()
    );
    let mut conn = connect(addr).await;
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(
        r.status,
        200,
        "同一値の重複 Content-Length は受理される: {}",
        r.text()
    );
    assert_eq!(r.json()["object"], "chat.completion");

    assert_server_alive(addr).await;
}

#[tokio::test]
async fn invalid_request_line_is_400_and_loop_survives() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    let mut conn = connect(addr).await;
    conn.write_str("NOT-A-METHOD /health HTTP/9.9\r\nHost: localhost\r\n\r\n")
        .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 400, "不正リクエスト行は 400: {}", r.text());

    assert_server_alive(addr).await;
}

#[tokio::test]
async fn truncated_request_headers_do_not_kill_loop() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    // ヘッダ終端の無いまま接続を閉じる。
    let mut conn = connect(addr).await;
    conn.write_str("GET /health HTTP/1.1\r\nHost: localhost\r\n")
        .await;
    drop(conn);

    assert_server_alive(addr).await;
}
