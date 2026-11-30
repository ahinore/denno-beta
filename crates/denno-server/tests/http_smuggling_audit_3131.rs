//! task 3131: HTTP/1.1 の**フレーミング攻撃面**を実ソケットで監査する。
//!
//! 対象は 4 系統:
//!
//! 1. `Content-Length` と実ボディの不一致 (過大 / 過小 / 0 / 不正値)
//! 2. 重複 `Content-Length` (同一値 / 矛盾 / カンマ連結)
//! 3. `Content-Length` と `Transfer-Encoding: chunked` の同居 (smuggling)
//! 4. `Expect: 100-continue` の扱い (通常 / 上限超過 / chunked / CL:0 / GET / 未知トークン / HTTP/1.0)
//!
//! `http_wire_edges_2801.rs` が「矛盾 CL は 400 / 同一 CL は 200 / TE+CL は TE
//! 優先 + close / 100-continue は 100 を返す」の 1 例ずつを、
//! `http1_framing_resilience_3051.rs` が keep-alive・pipelining・chunk 境界を
//! 押さえている。ここでは **攻撃フレームそのもの** (残りバイトを次リクエストと
//! して解釈させる / ボディへ飲み込ませる / 100 を出させる前に弾く) を固定し、
//! 「サーバが曖昧さを残さない」ことを 1 ケース 1 テストで示す。
//!
//! 応答はすべてバイト列から自前でパースする (`Router::oneshot` を通さない)。
//! 監査の結論: 全ベクタで hyper/axum は RFC 7230 §3.3 に沿って拒否または
//! 一意に解釈し、スマグリングは成立しない (詳細は REPORT_P3131.md)。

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

// ---------------------------------------------------------------------------
// サーバ起動 (2801 / 3051 と同じ構成)
// ---------------------------------------------------------------------------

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

    fn is_close(&self) -> bool {
        self.header("connection")
            .map(|v| v.eq_ignore_ascii_case("close"))
            .unwrap_or(false)
    }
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

    /// 書き込みエラーを無視して送る (サーバが先に閉じる場面用)。
    async fn try_write_raw(&mut self, bytes: &[u8]) {
        let _ = timeout(Duration::from_secs(10), self.stream.write_all(bytes)).await;
        let _ = self.stream.flush().await;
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

    /// 1 応答を読み切る (Content-Length / chunked / ボディ無し)。
    /// `100 Continue` のような interim 応答も 1 応答として返す。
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
            assert_eq!(&self.buf[size..size + 2], b"\r\n", "chunk の終端が CRLF でない");
            self.buf.drain(..size + 2);
        }
    }

    /// サーバが接続を閉じたか (2 秒待って EOF か)。
    async fn is_closed(&mut self) -> bool {
        let mut tmp = [0u8; 1024];
        match timeout(probe_window(), self.stream.read(&mut tmp)).await {
            Ok(Ok(0)) => true,
            Ok(Ok(_)) => false,
            Ok(Err(_)) => true,
            Err(_) => false,
        }
    }

    /// EOF まで読み切って集める (応答が来ないことの確認用)。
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

// ---------------------------------------------------------------------------
// リクエスト組み立て
// ---------------------------------------------------------------------------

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

/// サーバがまだ正常に応答できること (ループが落ちていない) を新規接続で確かめる。
async fn assert_server_alive(addr: std::net::SocketAddr) {
    let mut c = connect(addr).await;
    c.write_str(&get_req("/health")).await;
    let r = c.read_reply().await;
    assert_eq!(r.status, 200, "サーバループが死んでいる: {}", r.text());
    assert_eq!(r.json()["status"], "ok");
}

/// 400 応答の共通形 (OpenAI 封筒か、hyper のヘッダのみ 400)。
fn assert_error_400(r: &WireReply, label: &str) {
    assert_eq!(r.status, 400, "{label}: 400 でない: {}", r.text());
}

// ===========================================================================
// 1. Content-Length と実ボディの不一致
// ===========================================================================

/// CL が実ボディより大きいまま接続を閉じる。サーバは 200 を返さず、
/// ループも死なない (不完全なメッセージは処理しない)。
#[tokio::test]
async fn content_length_larger_than_sent_body_then_eof_is_not_processed() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len() + 50
    );
    conn.write_str(&head).await;
    conn.write_raw(body.as_bytes()).await;
    conn.stream.shutdown().await.unwrap();

    let raw = conn.read_until_eof().await;
    let head_text = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    assert!(
        !head_text.starts_with("http/1.1 200"),
        "CL を満たさないボディに 200 を返した: {:?}",
        String::from_utf8_lossy(&raw)
    );
    assert_server_alive(addr).await;
}

/// CL が「実ボディ + 後続リクエスト」をちょうど覆う大きさのとき、後続リクエストの
/// バイトはボディの一部として飲み込まれ、**実行されない** (400 / JSON エラー)。
/// その後もフレーミングは同期しており、新しい GET は正しく次リクエストになる。
#[tokio::test]
async fn content_length_swallowing_pipelined_request_does_not_execute_it() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let smuggled = get_req("/v1/models");
    let total = body.len() + smuggled.len();

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {total}\r\n\r\n{body}{smuggled}"
    );
    conn.write_str(&req).await;

    // 飲み込まれた GET は本文の末尾ゴミになるので JSON エラー 400。
    let first = conn.read_reply().await;
    assert_eq!(first.status, 400, "飲み込んだボディ: {}", first.text());
    assert_eq!(first.header("content-type"), Some("application/json"));
    assert_eq!(first.json()["error"]["type"], "invalid_request_error");

    // もし GET /v1/models が実行されていれば、次に models の JSON が来る。
    // 実際には次は自分で送る /health の応答でなければならない。
    conn.write_str(&get_req("/health")).await;
    let second = conn.read_reply().await;
    assert_eq!(second.status, 200, "後続 GET: {}", second.text());
    assert_eq!(
        second.json()["status"], "ok",
        "飲み込んだ GET /v1/models が実行された疑い: {}",
        second.text()
    );
}

/// CL が実ボディより小さいとき、超過バイトは次メッセージとして解釈される。
/// ゴミなら 400 で接続は閉じ、サーバは生きている。
#[tokio::test]
async fn content_length_smaller_than_body_leaves_extra_bytes_as_next_message() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n{body}"
    );
    conn.write_str(&req).await;

    // 先頭 10 バイトは壊れた JSON → 400。
    let first = conn.read_reply().await;
    assert_error_400(&first, "CL < body (先頭 10 バイト)");

    // 残りはリクエスト行として解釈できず 400 / close。
    let second = conn.read_reply().await;
    assert_error_400(&second, "CL < body (残りバイト)");
    assert!(
        second.is_close() || conn.is_closed().await,
        "フレーミング破綻の後は接続を閉じるべき"
    );
    assert_server_alive(addr).await;
}

/// `Content-Length: 0` の直後に完全な有効リクエストを積んでも、0 バイトの
/// ボディは空として扱われ、後続は独立した次リクエストになる。
#[tokio::test]
async fn content_length_zero_does_not_swallow_following_request() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let mut req = String::from(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n",
    );
    req.push_str(&format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ));
    conn.write_str(&req).await;

    let first = conn.read_reply().await;
    assert_error_400(&first, "CL:0 は空ボディ = 400");

    let second = conn.read_reply().await;
    assert_eq!(second.status, 200, "CL:0 の後続リクエスト: {}", second.text());
    assert_eq!(second.json()["object"], "chat.completion");
    assert!(!conn.is_closed().await, "CL:0 の後に接続が閉じられた");
}

/// 不正な Content-Length 値 (負 / 非数値 / hex / 先頭 + / u64 超過) は
/// すべて 400 で、接続は閉じ、サーバループは生きている。
#[tokio::test]
async fn malformed_content_length_values_are_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let body = chat_body(4);
    let bad = ["-5", "abc", "0x1f", "+12", "99999999999999999999"];

    for v in bad {
        let mut conn = connect(addr).await;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {v}\r\n\r\n{body}"
        );
        conn.try_write_raw(req.as_bytes()).await;
        let r = conn.read_reply().await;
        assert_error_400(&r, &format!("Content-Length: {v}"));
        assert!(
            r.is_close() || conn.is_closed().await,
            "Content-Length: {v} の後は接続を閉じるべき"
        );
    }
    assert_server_alive(addr).await;
}

/// 先頭ゼロ付きの CL (`0073`) は数値として等しく、正規のボディ長なら受理される。
#[tokio::test]
async fn content_length_with_leading_zeros_is_accepted() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 00{}\r\n\r\n{body}",
        body.len()
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "先頭ゼロの CL: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// ヘッダ名と値の間に空白 (`Content-Length : N`) は不正ヘッダとして 400。
#[tokio::test]
async fn content_length_space_before_colon_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length : {}\r\n\r\n{body}",
        body.len()
    );
    conn.try_write_raw(req.as_bytes()).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "Content-Length : N");
    assert_server_alive(addr).await;
}

// ===========================================================================
// 2. 重複 Content-Length
// ===========================================================================

/// 同一値の重複 CL (2 本) は RFC 7230 §3.3.2 の許容範囲なので受理される。
#[tokio::test]
async fn duplicate_identical_content_length_two_is_accepted() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nContent-Length: {n}\r\n\r\n{body}"
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "同一値の重複 CL: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// 同一値の重複 CL (3 本) も受理される。
#[tokio::test]
async fn duplicate_identical_content_length_three_is_accepted() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nContent-Length: {n}\r\nContent-Length: {n}\r\n\r\n{body}"
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "同一値 3 本の重複 CL: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// 矛盾する重複 CL (n と n+1) は曖昧なので 400 / close。
#[tokio::test]
async fn duplicate_conflicting_content_length_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nContent-Length: {}\r\n\r\n{body}",
        n + 1
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "矛盾する重複 CL");
    assert!(
        r.is_close() || conn.is_closed().await,
        "矛盾 CL の後は接続を閉じるべき"
    );
    assert_server_alive(addr).await;
}

/// カンマ連結の CL (`n, n`) は同一値でも 400 (リクエストの CL にリスト形式は
/// 許されず、曖昧さの温床なので hyper は拒否する)。
#[tokio::test]
async fn comma_separated_identical_content_length_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}, {n}\r\n\r\n{body}"
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "カンマ連結 CL (同一値)");
    assert_server_alive(addr).await;
}

/// カンマ連結で値が違う CL (`n, n+1`) も 400。
#[tokio::test]
async fn comma_separated_conflicting_content_length_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}, {}\r\n\r\n{body}",
        n + 1
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "カンマ連結 CL (矛盾)");
    assert_server_alive(addr).await;
}

// ===========================================================================
// 3. Content-Length + Transfer-Encoding の同居 (smuggling)
// ===========================================================================

/// CL と TE: chunked が同居したら TE を優先して本文を読み、曖昧さを残さない
/// ため応答後に接続を閉じる。CL の値には従わない。
#[tokio::test]
async fn transfer_encoding_wins_over_content_length_and_closes() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let mut req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
        n
    )
    .into_bytes();
    req.extend_from_slice(body.as_bytes());
    req.extend_from_slice(b"\r\n0\r\n\r\n");
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "TE + CL 同居: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
    assert!(r.is_close(), "TE と CL の同居は接続を閉じるべき");
    assert!(conn.is_closed().await, "close 宣言後に閉じていない");
}

/// CL が chunked 実体より大きい (999) 場合も CL は無視され、TE の chunked で
/// 読む。応答は 200 で接続は閉じる (CL の 999 バイトを待たない)。
#[tokio::test]
async fn oversized_content_length_with_chunked_is_ignored() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let mut req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 999\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
        n
    )
    .into_bytes();
    req.extend_from_slice(body.as_bytes());
    req.extend_from_slice(b"\r\n0\r\n\r\n");
    conn.write_raw(&req).await;

    let r = timeout(Duration::from_secs(10), conn.read_reply())
        .await
        .expect("CL 999 バイトを待って応答しない (TE 優先が効いていない)");
    assert_eq!(r.status, 200, "TE 優先 (CL 過大): {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
    assert!(r.is_close(), "TE+CL の同居は接続を閉じるべき");
}

/// chunked の終端 (0 チャンク) の後に積んだ GET は、次メッセージとして正しく
/// 処理される。chunked デコーダが次リクエストを食わない = スマグリング不可。
#[tokio::test]
async fn chunked_terminator_is_a_clean_message_boundary() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let b = body.as_bytes();
    let a = b.len() / 2;
    let mut req = chunked_post_req("/v1/chat/completions", &[&b[..a], &b[a..]]);
    req.extend_from_slice(get_req("/health").as_bytes());
    conn.write_raw(&req).await;

    let chat = conn.read_reply().await;
    assert_eq!(chat.status, 200, "chunked POST: {}", chat.text());
    assert_eq!(chat.json()["object"], "chat.completion");

    let health = conn.read_reply().await;
    assert_eq!(health.status, 200, "chunked 後の GET: {}", health.text());
    assert_eq!(health.json()["status"], "ok");
    assert!(!conn.is_closed().await, "chunked + GET の後に接続が閉じられた");
}

/// chunk のデータ部に HTTP リクエストの形をした文字列を入れても、それは
/// ボディとして扱われる (JSON エラー 400)。リクエストとして実行されない。
#[tokio::test]
async fn http_request_bytes_inside_chunk_data_are_not_executed() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let fake = get_req("/v1/models");
    let req = chunked_post_req("/v1/chat/completions", &[fake.as_bytes()]);
    conn.write_raw(&req).await;

    let first = conn.read_reply().await;
    assert_eq!(first.status, 400, "chunk 内の偽リクエスト: {}", first.text());
    assert_eq!(first.json()["error"]["type"], "invalid_request_error");

    conn.write_str(&get_req("/health")).await;
    let second = conn.read_reply().await;
    assert_eq!(second.status, 200, "後続 GET: {}", second.text());
    assert_eq!(
        second.json()["status"], "ok",
        "chunk 内の偽リクエストが実行された疑い: {}",
        second.text()
    );
}

/// `Transfer-Encoding: chunked, gzip` のように chunked が最終エンコーディングで
/// ない場合はボディ長を確定できないので 400 / close。
#[tokio::test]
async fn chunked_not_final_transfer_encoding_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked, gzip\r\n\r\n";
    conn.write_str(req).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "TE: chunked, gzip");
    assert_server_alive(addr).await;
}

/// `Transfer-Encoding: identity` はリクエストでは受理されない (400 / close)。
#[tokio::test]
async fn transfer_encoding_identity_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: identity\r\n\r\n{body}"
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "TE: identity");
    assert_server_alive(addr).await;
}

/// `Transfer-Encoding: gzip, chunked` は chunked が最終なのでフレーミングは
/// 確定し、chunked として読める (gzip 前段は hyper が素通しする)。
/// 曖昧さは無いのでスマグリングにはならない。
#[tokio::test]
async fn transfer_encoding_gzip_then_chunked_frames_as_chunked() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let mut req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: gzip, chunked\r\n\r\n{:x}\r\n",
        n
    )
    .into_bytes();
    req.extend_from_slice(body.as_bytes());
    req.extend_from_slice(b"\r\n0\r\n\r\n");
    conn.write_raw(&req).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "TE: gzip, chunked: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// 折り返し (obs-fold) でヘッダを継続させる `Transfer-Encoding:\r\n chunked` は
/// 不正ヘッダとして 400 (smuggling の古典)。
#[tokio::test]
async fn folded_transfer_encoding_header_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: \r\n chunked\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
        n
    );
    conn.try_write_raw(req.as_bytes()).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "折り返し TE");
    assert_server_alive(addr).await;
}

/// 折り返しで CL を継続させる `Content-Length: N\r\n N` も 400。
#[tokio::test]
async fn folded_content_length_header_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let n = body.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {n}\r\n {n}\r\n\r\n{body}"
    );
    conn.try_write_raw(req.as_bytes()).await;
    let r = conn.read_reply().await;
    assert_error_400(&r, "折り返し CL");
    assert_server_alive(addr).await;
}

// ===========================================================================
// 4. Expect: 100-continue
// ===========================================================================

/// 通常の 100-continue: ヘッダだけ送ると 100 が返り、本文を送ると 200。
/// 100 は空ヘッダ・本文なし。keep-alive は維持される。
#[tokio::test]
async fn expect_100_continue_then_body_yields_200() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    conn.write_str(&head).await;

    let interim = conn.read_reply().await;
    assert_eq!(interim.status, 100, "100 Continue が返らない");
    assert!(interim.body.is_empty(), "100 に本文が付いた");
    assert!(
        interim.header("content-length").is_none(),
        "100 に Content-Length が付いた"
    );

    conn.write_str(&body).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "100-continue 後の本文: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
    assert!(!conn.is_closed().await, "100-continue 後に接続が閉じられた");
}

/// 100 を待たずに本文をヘッダと同時に送っても、100 → 200 の順で返る。
#[tokio::test]
async fn expect_100_continue_with_immediate_body_still_100_then_200() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    conn.write_str(&req).await;

    let interim = conn.read_reply().await;
    assert_eq!(interim.status, 100, "即時ボディでも 100 が先に返るべき");
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "100 の後の本文応答: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// CL がボディ上限を超える場合、サーバは 100 を出さずに 413 を返す。
/// クライアントに無駄なアップロードをさせない (期待どおりの防御)。
#[tokio::test]
async fn expect_100_continue_over_limit_is_413_without_100() {
    let limit = 64 * 1024;
    let addr = serve(app_with_body_limit(limit)).await;
    let mut conn = connect(addr).await;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
        limit * 4
    );
    conn.write_str(&head).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 413, "上限超過の 100-continue は 413: {}", r.text());
    assert_ne!(r.status, 100, "413 の前に 100 を出してはいけない");
    assert_eq!(r.header("content-type"), Some("application/json"));
    let v = r.json();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&limit.to_string()),
        "413 メッセージに上限 ({limit}) が無い: {v}"
    );
    assert!(
        r.is_close() || conn.is_closed().await,
        "413 の後は未読ボディを捨てるため接続を閉じるべき"
    );
    assert_server_alive(addr).await;
}

/// chunked の 100-continue は 100 を返し、上限を超えるチャンクを送ると 413。
#[tokio::test]
async fn expect_100_continue_chunked_over_limit_is_100_then_413() {
    let limit = 64 * 1024;
    let addr = serve(app_with_body_limit(limit)).await;
    let mut conn = connect(addr).await;
    conn.write_str(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\n\r\n",
    )
    .await;

    let interim = conn.read_reply().await;
    assert_eq!(interim.status, 100, "chunked の 100-continue が 100 を返さない");

    // 上限 (64 KiB) の 2 倍を送る。
    let chunk = vec![b'a'; 8 * 1024];
    let mut payload = Vec::new();
    for _ in 0..16 {
        payload.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        payload.extend_from_slice(&chunk);
        payload.extend_from_slice(b"\r\n");
    }
    payload.extend_from_slice(b"0\r\n\r\n");
    conn.try_write_raw(&payload).await;

    let r = conn.read_reply().await;
    assert_eq!(r.status, 413, "chunked 上限超過: {}", r.text());
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
    assert_server_alive(addr).await;
}

/// `Content-Length: 0` + `Expect: 100-continue` は送る本文が無いので 100 を
/// 出さず、空ボディとして即 400。
#[tokio::test]
async fn expect_100_continue_with_zero_content_length_skips_100() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    conn.write_str(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: 0\r\n\r\n",
    )
    .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 400, "CL:0 + Expect は空ボディ 400: {}", r.text());
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
}

/// ボディを読まない GET に `Expect: 100-continue` と CL>0 を付けても、
/// サーバは 100 を出さずに 200 を返す (読み手が居ないボディを要求しない)。
#[tokio::test]
async fn expect_100_continue_on_bodyless_route_skips_100() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    conn.write_str(
        "GET /health HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n",
    )
    .await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "GET + Expect: {}", r.text());
    assert_eq!(r.json()["status"], "ok");
}

/// 未知の Expect トークンは無視され、通常どおり処理される (417 にしない)。
#[tokio::test]
async fn unknown_expect_token_is_ignored() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 200-ok\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "未知 Expect は無視される: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}

/// HTTP/1.0 の `Expect: 100-continue` は無視され、100 を出さずに 200。
#[tokio::test]
async fn expect_100_continue_on_http10_is_ignored() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    conn.write_str(&req).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "HTTP/1.0 + Expect: {}", r.text());
    assert!(
        r.version == "HTTP/1.0" || r.version == "HTTP/1.1",
        "想定外の応答バージョン: {}",
        r.version
    );
    assert_eq!(r.json()["object"], "chat.completion");
}

/// 100 の後に壊れた JSON を送ると 400。100 を出したこと自体は状態を汚さない。
#[tokio::test]
async fn expect_100_continue_then_bad_json_is_400() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    conn.write_str(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n",
    )
    .await;
    let interim = conn.read_reply().await;
    assert_eq!(interim.status, 100, "100 が返らない");

    conn.write_str("abcde").await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 400, "100 後の壊れた JSON: {}", r.text());
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
    assert_server_alive(addr).await;
}

/// 重複した `Expect: 100-continue` でも 100 は 1 回だけ。
#[tokio::test]
async fn duplicate_expect_headers_emit_single_100() {
    let addr = serve(app_with_body_limit(64 * 1024)).await;
    let mut conn = connect(addr).await;
    let body = chat_body(4);
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    conn.write_str(&head).await;

    let interim = conn.read_reply().await;
    assert_eq!(interim.status, 100, "100 が返らない");
    conn.write_str(&body).await;
    let r = conn.read_reply().await;
    assert_eq!(r.status, 200, "重複 Expect 後の本文: {}", r.text());
    assert_eq!(r.json()["object"], "chat.completion");
}
