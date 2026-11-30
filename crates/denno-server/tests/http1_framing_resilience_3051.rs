//! task 3051: HTTP/1.1 のフレーミング (keep-alive 再利用 / pipelining /
//! chunked デコード / 巨大 chunk サイズ / 途中で切れるボディ / 過大ヘッダ)
//! を実ソケットで固定する。
//!
//! `http_wire_edges_2801.rs` がワイヤレベルの基本 (keep-alive 4 往復 /
//! 2 本の pipelining / chunked 3 分割 / 431) を押さえているのに対し、ここでは
//! **フレーミングの境界で壊れやすい組み合わせ**を足す:
//!
//! - 1 本の接続で 6 経路を往復し、`x-request-id` が毎回別物になる
//! - 3 本の pipelining (GET / GET / POST) が書いた順に返る
//! - chunked POST の直後に別リクエストを同じ write で積んでも、
//!   chunked デコーダが次のリクエストを食わない
//! - chunk 拡張 (`1a;ext=1`) を受ける
//! - chunk サイズの u64 オーバーフローは 400、サーバループは生きている
//! - 巨大 chunk を宣言して途中で切る / Content-Length を宣言して途中で切る
//!   どちらもサーバループを殺さない
//! - 遅いヘッダ / 遅いボディの接続が、別クライアントの応答をブロックしない
//! - 過大ヘッダ (431) の後も新しい keep-alive 接続は 3 往復できる
//! - `Content-Length: 0` の直後に積んだリクエストは次のリクエストとして読む
//! - `Connection: close` と HTTP/1.0 は閉じる
//!
//! 応答はすべて自前でバイト列からパースする (`Router::oneshot` を通さない)。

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

    /// ヘッダ終端 (`\r\n\r\n`) までバッファを埋める。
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

    /// すでに `self.buf` に読み始めた chunked ボディをデコードする。
    async fn read_chunked_body(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            // サイズ行 (拡張子付き可) を待つ。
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

    /// EOF まで読み切って集める (サーバが何を返してもよい場面用)。
    async fn read_until_eof(&mut self) -> Vec<u8> {
        loop {
            let mut tmp = [0u8; 8192];
            match timeout(Duration::from_secs(5), self.stream.read(&mut tmp)).await {
                Ok(Ok(0)) | Ok(Err(_)) => return self.buf.clone(),
                Ok(Ok(n)) => self.buf.extend_from_slice(&tmp[..n]),
                Err(_) => return self.buf.clone(),
            }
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
    chunked_post_req_with_extension(path, chunks, None)
}

fn chunked_post_req_with_extension(
    path: &str,
    chunks: &[&[u8]],
    extension: Option<&str>,
) -> Vec<u8> {
    let mut out = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    .into_bytes();
    for c in chunks {
        match extension {
            Some(ext) => out.extend_from_slice(format!("{:x};{ext}\r\n", c.len()).as_bytes()),
            None => out.extend_from_slice(format!("{:x}\r\n", c.len()).as_bytes()),
        }
        out.extend_from_slice(c);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}

/// サーバがまだ正常に応答できること (ループが落ちていない) を新規接続で確かめる。
async fn assert_server_alive(addr: std::net::SocketAddr) {
    let mut c = connect(addr).await;
    c.write_str(&get_req("/health")).await;
    let r = c.read_reply().await;
    assert_eq!(r.status, 200, "サーバループが死んでいる: {}", r.text());
}

// ---------------------------------------------------------------------------
// 1. keep-alive の再利用とリクエスト ID
// ---------------------------------------------------------------------------

/// 1 本の接続で 6 経路を順に往復し、毎回 `x-request-id` が別物になる。
/// 途中に 404 / 405 を挟んでも接続は閉じない (HTTP/1.1 の既定 keep-alive)。
#[tokio::test]
async fn keep_alive_reuse_across_six_routes_with_unique_request_ids() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let cases: Vec<(&str, String, u16)> = vec![
        ("/health", get_req("/health"), 200),
        ("/metrics", get_req("/metrics"), 200),
        ("/v1/models", get_req("/v1/models"), 200),
        ("/definitely-not-a-route", get_req("/definitely-not-a-route"), 404),
        ("DELETE /health", "DELETE /health HTTP/1.1\r\nHost: localhost\r\n\r\n".to_string(), 405),
        (
            "POST /v1/chat/completions",
            post_json_req("/v1/chat/completions", &body),
            200,
        ),
    ];

    let mut ids = Vec::new();
    for (label, req, expected) in cases {
        conn.write_str(&req).await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, expected, "{label}: {}", r.text());
        assert_eq!(
            r.header("connection").map(str::to_ascii_lowercase).as_deref(),
            None,
            "{label}: keep-alive なのに Connection ヘッダが付いた"
        );
        // エラー経路 (404 / 405) は OpenAI 封筒 (JSON)。
        if expected >= 400 {
            assert_eq!(
                r.header("content-type"),
                Some("application/json"),
                "{label}: エラー応答が JSON でない"
            );
            let v = r.json();
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "{label}: error.type が違う: {v}"
            );
        }
        let id = r
            .header("x-request-id")
            .unwrap_or_else(|| panic!("{label}: x-request-id が無い"))
            .to_string();
        assert!(!id.is_empty(), "{label}: x-request-id が空");
        ids.push(id);
    }

    // 6 本とも別 ID (連番が応答ごとに進んでいる)。
    let unique: std::collections::HashSet<&String> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "x-request-id が重複した: {ids:?}");

    assert!(!conn.is_closed().await, "6 往復後に接続が閉じられた");
}

/// クライアント指定の `x-request-id` はそのまま (無害化して) 返る。
#[tokio::test]
async fn client_supplied_request_id_is_echoed_on_keep_alive() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    for id in ["audit-3051-a", "audit-3051-b"] {
        let req = format!(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nx-request-id: {id}\r\n\r\n"
        );
        conn.write_str(&req).await;
        let r = conn.read_reply().await;
        assert_eq!(r.status, 200, "{}", r.text());
        assert_eq!(
            r.header("x-request-id"),
            Some(id),
            "クライアント指定の ID が返らない"
        );
    }
    assert!(!conn.is_closed().await, "keep-alive が途切れた");
}

// ---------------------------------------------------------------------------
// 2. pipelining
// ---------------------------------------------------------------------------

/// 3 リクエスト (GET / GET / POST) を 1 回の write で積むと、書いた順に返る。
#[tokio::test]
async fn pipelined_three_requests_are_answered_in_order() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let mut all = get_req("/health");
    all.push_str(&get_req("/v1/models"));
    all.push_str(&post_json_req("/v1/chat/completions", &body));
    conn.write_str(&all).await;

    let first = conn.read_reply().await;
    assert_eq!(first.status, 200, "pipelined #1 (health): {}", first.text());

    let second = conn.read_reply().await;
    assert_eq!(second.status, 200, "pipelined #2 (models): {}", second.text());
    let models = second.json();
    assert!(
        models["data"].is_array(),
        "pipelined #2 が /v1/models の応答でない: {models}"
    );

    let third = conn.read_reply().await;
    assert_eq!(third.status, 200, "pipelined #3 (chat): {}", third.text());
    assert_eq!(
        third.json()["object"],
        "chat.completion",
        "pipelined #3 が推論の応答でない"
    );

    assert!(!conn.is_closed().await, "pipelining 後に接続が閉じられた");
}

/// chunked POST の終端直後に GET を同じ write で積んでも、chunked デコーダが
/// 次のリクエストのバイトを食わない (chunk 境界 = メッセージ境界)。
#[tokio::test]
async fn chunked_post_pipelined_with_get_keeps_message_boundary() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let b = body.as_bytes();
    let a = b.len() / 3;
    let mut req = chunked_post_req("/v1/chat/completions", &[&b[..a], &b[a..2 * a], &b[2 * a..]]);
    req.extend_from_slice(get_req("/health").as_bytes());
    conn.write_raw(&req).await;

    let chat = conn.read_reply().await;
    assert_eq!(chat.status, 200, "chunked POST: {}", chat.text());
    assert_eq!(chat.json()["object"], "chat.completion");

    let health = conn.read_reply().await;
    assert_eq!(
        health.status,
        200,
        "chunked の直後に積んだ GET が壊れた: {}",
        health.text()
    );
    assert!(
        health.text().contains("ok"),
        "2 本目が /health の応答でない: {}",
        health.text()
    );

    assert!(
        !conn.is_closed().await,
        "chunked + pipelined GET の後に接続が閉じられた"
    );
}

// ---------------------------------------------------------------------------
// 3. chunked の境界 (拡張 / 巨大サイズ / 途中終了)
// ---------------------------------------------------------------------------

/// chunk 拡張 (`1a;ext=1`) 付きのサイズ行は受理される。
#[tokio::test]
async fn chunk_extensions_are_accepted() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let body = chat_body(4);
    let b = body.as_bytes();
    let a = b.len() / 2;
    let req = chunked_post_req_with_extension(
        "/v1/chat/completions",
        &[&b[..a], &b[a..]],
        Some("ext=1"),
    );
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "chunk 拡張付き: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// chunk サイズが u64 をオーバーフローする hex は 400。サーバループは生きている。
#[tokio::test]
async fn overflowing_chunk_size_is_400_and_loop_survives() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    // 17 桁の hex = u64 の範囲外。
    let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
               Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n\
               1ffffffffffffffff\r\n"
        .to_string();
    conn.write_str(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 400, "chunk サイズのオーバーフローは 400: {}", r.text());

    assert_server_alive(addr).await;
}

/// 巨大 chunk サイズ (2 GiB) を宣言して数バイトだけ送って閉じる。
/// サーバは 200 を返さず、ループも死なない。
#[tokio::test]
async fn giant_chunk_size_then_eof_does_not_kill_server() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
               Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n\
               80000000\r\n{\"model\":\"denno-test\""
        .to_string();
    conn.write_str(&req).await;
    // 書き込み側を閉じる (宣言した chunk を送り切らない)。
    conn.stream.shutdown().await.unwrap();
    let raw = conn.read_until_eof().await;
    let head = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    assert!(
        !head.starts_with("http/1.1 200"),
        "未完了の chunked ボディに 200 を返した: {:?}",
        String::from_utf8_lossy(&raw)
    );

    assert_server_alive(addr).await;
}

/// `Content-Length` を宣言して途中で切る (truncated body)。サーバは 200 を返さず、
/// ループも死なない。
#[tokio::test]
async fn truncated_content_length_body_does_not_kill_server() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
               Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n\
               {\"model\":\"denno-test\""
        .to_string();
    conn.write_str(&req).await;
    conn.stream.shutdown().await.unwrap();
    let raw = conn.read_until_eof().await;
    let head = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    assert!(
        !head.starts_with("http/1.1 200"),
        "未完了のボディに 200 を返した: {:?}",
        String::from_utf8_lossy(&raw)
    );

    assert_server_alive(addr).await;
}

/// 1 個の巨大 chunk (上限の 32 倍) を一括で送ると 413 で、接続は閉じられる
/// (未読ボディを捨てるため)。
#[tokio::test]
async fn single_giant_chunk_over_limit_is_413() {
    let limit = 64 * 1024;
    let addr = serve(app_with_body_limit(limit)).await;
    let mut conn = connect(addr).await;

    let chunk = vec![b'a'; limit * 32];
    let req = chunked_post_req("/v1/chat/completions", &[chunk.as_slice()]);
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 413, "巨大 chunk は 413: {}", r.text());
    assert_eq!(r.header("content-type"), Some("application/json"));
    let v = r.json();
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&limit.to_string()),
        "413 メッセージに上限 ({limit}) が無い: {v}"
    );
    assert!(
        conn.is_closed().await,
        "413 の後は未読ボディを捨てるため接続が閉じられる"
    );

    assert_server_alive(addr).await;
}

// ---------------------------------------------------------------------------
// 4. 遅いクライアント (slowloris) が他をブロックしない
// ---------------------------------------------------------------------------

/// ヘッダを少しずつ送っている接続が居ても、別接続の health は即 200。
/// 遅い接続を最後まで送れば、その接続も 200 になる。
#[tokio::test]
async fn slow_header_connection_does_not_block_other_clients() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    let mut slow = connect(addr).await;
    slow.write_str("GET /health HTTP/1.1\r\nHost: local").await;

    // 遅い接続がヘッダ途中のまま、別クライアントが完走する。
    let mut fast = connect(addr).await;
    fast.write_str(&get_req("/health")).await;
    let r = timeout(Duration::from_secs(5), fast.read_reply())
        .await
        .expect("遅い接続に引きずられて別クライアントが応答しない");
    assert_eq!(r.status, 200, "並行クライアント: {}", r.text());

    // 遅い接続のヘッダを完成させると、こちらも 200。
    slow.write_str("host\r\n\r\n").await;
    let r = timeout(Duration::from_secs(10), slow.read_reply())
        .await
        .expect("完成したヘッダに応答が無い");
    assert_eq!(r.status, 200, "slowloris 完了後: {}", r.text());
}

/// ボディを送り切っていない接続が居ても、別接続の health は即 200。
/// 残りを送れば元の接続も推論を完了する。
#[tokio::test]
async fn slow_body_connection_does_not_block_other_clients() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    let body = chat_body(4);
    let b = body.as_bytes();
    let cut = b.len() / 2;

    let mut slow = connect(addr).await;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        b.len()
    );
    slow.write_str(&head).await;
    slow.write_raw(&b[..cut]).await;

    let mut fast = connect(addr).await;
    fast.write_str(&get_req("/health")).await;
    let r = timeout(Duration::from_secs(5), fast.read_reply())
        .await
        .expect("ボディ途中の接続に引きずられて別クライアントが応答しない");
    assert_eq!(r.status, 200, "並行クライアント: {}", r.text());

    slow.write_raw(&b[cut..]).await;
    let r = timeout(Duration::from_secs(10), slow.read_reply())
        .await
        .expect("ボディ完成後に応答が無い");
    assert_eq!(r.status, 200, "ボディ完成後: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

// ---------------------------------------------------------------------------
// 5. 過大ヘッダ
// ---------------------------------------------------------------------------

/// 過大ヘッダの 431 はその接続だけを閉じ、次の keep-alive 接続は 3 往復できる。
/// 8 KiB 程度の大きめヘッダは通常どおり受理される。
#[tokio::test]
async fn oversized_headers_431_do_not_poison_following_keep_alive() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;

    // (a) ヘッダ本数超過 (hyper 既定 100 本) → 431。
    let mut req = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    for i in 0..200 {
        req.push_str(&format!("X-Pad-{i}: v\r\n"));
    }
    req.push_str("\r\n");
    let mut conn = connect(addr).await;
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 431, "ヘッダ 200 本は 431: {}", r.text());

    // (b) 単一ヘッダの過大 (512 KiB) → 431。書き込み側が切られることがある。
    let big = "x".repeat(512 * 1024);
    let req = format!("GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: {big}\r\n\r\n");
    let mut conn = connect(addr).await;
    let _ = timeout(Duration::from_secs(10), conn.stream.write_all(req.as_bytes())).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 431, "512 KiB ヘッダは 431: {}", r.text());

    // (c) 新しい keep-alive 接続は 3 往復できる (431 がサーバ状態を汚さない)。
    let mut fresh = connect(addr).await;
    for _ in 0..3 {
        fresh.write_str(&get_req("/health")).await;
        let r = fresh.read_reply().await;
        assert_eq!(r.status, 200, "431 後の keep-alive: {}", r.text());
    }
    assert!(!fresh.is_closed().await, "431 後の keep-alive が途切れた");

    // (d) 8 KiB のヘッダは受理され、同じ接続で続けて使える。
    let pad = "y".repeat(8 * 1024);
    let req = format!("GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: {pad}\r\n\r\n");
    let mut c = connect(addr).await;
    c.write_str(&req).await;
    let r = c.read_reply().await;
    assert_eq!(r.status, 200, "8 KiB ヘッダは受理される: {}", r.text());
    c.write_str(&get_req("/health")).await;
    let r = c.read_reply().await;
    assert_eq!(r.status, 200, "8 KiB ヘッダ後の keep-alive: {}", r.text());
}

// ---------------------------------------------------------------------------
// 6. Content-Length: 0 のフレーミング / 接続終了
// ---------------------------------------------------------------------------

/// `Content-Length: 0` の POST はボディ 0 として扱われ (空ボディ = 400)、
/// 直後に積んだリクエストは次のリクエストとして読まれる。
#[tokio::test]
async fn content_length_zero_with_trailing_bytes_keeps_framing() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    let mut req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
                   Content-Type: application/json\r\nContent-Length: 0\r\n\r\n"
        .to_string();
    req.push_str(&get_req("/health"));
    conn.write_str(&req).await;

    let first = conn.read_reply().await;
    assert_eq!(
        first.status, 400,
        "Content-Length: 0 は空ボディ = 400: {}",
        first.text()
    );

    let second = conn.read_reply().await;
    assert_eq!(
        second.status, 200,
        "CL:0 の直後に積んだリクエストが次のリクエストとして読まれない: {}",
        second.text()
    );
    assert!(
        second.text().contains("ok"),
        "2 本目が /health の応答でない: {}",
        second.text()
    );
    assert!(!conn.is_closed().await, "CL:0 の後に接続が閉じられた");
}

/// `Connection: close` は応答後に閉じる。
#[tokio::test]
async fn connection_close_is_honoured() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    conn.write_str("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(
        r.header("connection").map(str::to_ascii_lowercase).as_deref(),
        Some("close"),
        "Connection: close が返らない"
    );
    assert!(conn.is_closed().await, "Connection: close なのに閉じない");
}

/// HTTP/1.0 は keep-alive を要求しない限り閉じる。
#[tokio::test]
async fn http10_without_keep_alive_closes_after_response() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;

    conn.write_str("GET /health HTTP/1.0\r\n\r\n").await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "HTTP/1.0: {}", r.text());
    assert!(
        r.version == "HTTP/1.0" || r.version == "HTTP/1.1",
        "HTTP/1.0 リクエストへの応答バージョンが想定外: {}",
        r.version
    );
    assert!(conn.is_closed().await, "HTTP/1.0 なのに閉じない");
}
