//! task 3369: denno-view の上流プロキシ (`/api/*`, `/chat`) を
//! 「上流 5xx の素通し」「空本文」「非 UTF-8 本文」「巨大ヘッダ」の 4 軸で監査する。
//!
//! 見ているもの:
//!   1. 上流が 500 / 502 / 503 を返したとき、ステータスと本文 (JSON) を
//!      そのまま返し、Content-Type を保ち、内部ホスト・ポートを足さない
//!   2. 上流の空本文 (Content-Length: 0 / close 区切り / Content-Type 無し) は
//!      空本文のまま返り、/chat の SSE に偽の `event: error` を混ぜない
//!   3. 上流の非 UTF-8 本文はバイト列のまま (lossy 変換せず) 返り、
//!      NUL や不正シーケンスで panic しない
//!   4. 上流の巨大ヘッダ (40 × 4 KiB / 単一 64 KiB / 100 本超) は
//!      allowlist 外を中継せず、ヘッダ本数の上限超過は固定 502 に落とす。
//!      クライアントが巨大ヘッダを送っても上流へは転送しない
//!   5. どの応答も 500 の内部エラーや panic 文言を出さず、処理後も
//!      `GET /` が 200 を返す (プロセスが落ちていない)
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。
//! 上流モックは 127.0.0.1 だけで待ち受ける (外部ネットワークは使わない)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

/// 生の HTTP 応答。ヘッダ名は小文字、値は trim 済み。
struct Raw {
    status: u16,
    headers: Vec<(String, String)>,
    /// ヘッダ終端より後ろの生バイト列 (chunked のフレーミング込み)。
    body: Vec<u8>,
    /// 応答全体 (ヘッダ + 本文)。漏えい検査はこちらで行う。
    raw: Vec<u8>,
}

impl Raw {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
    }

    /// ヘッダ部だけを小文字化せずに取り出す (反射検査用)。
    fn head_text(&self) -> String {
        match self.raw.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(p) => String::from_utf8_lossy(&self.raw[..p]).into_owned(),
            None => String::new(),
        }
    }

    /// chunked なら本文をデコードする。chunked でなければ生本文を返す。
    fn dechunk(&self) -> Vec<u8> {
        let chunked = self
            .header("transfer-encoding")
            .map(|v| v.to_ascii_lowercase().contains("chunked"))
            .unwrap_or(false);
        if !chunked {
            return self.body.clone();
        }
        let b = &self.body;
        let mut out = Vec::new();
        let mut i = 0usize;
        loop {
            let Some(nl) = b[i..].windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let line = String::from_utf8_lossy(&b[i..i + nl]).into_owned();
            let size_str = line.split(';').next().unwrap_or("").trim().to_string();
            let Ok(size) = usize::from_str_radix(&size_str, 16) else {
                break;
            };
            i += nl + 2;
            if size == 0 || i + size > b.len() {
                break;
            }
            out.extend_from_slice(&b[i..i + size]);
            i += size + 2;
            if i > b.len() {
                break;
            }
        }
        out
    }
}

fn parse(raw: Vec<u8>) -> Option<Raw> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Raw {
        status,
        headers,
        body,
        raw,
    })
}

/// 1 往復して EOF まで読む。`extra` は追加の要求ヘッダ。
fn request(addr: &str, method: &str, target: &str, extra: &[(&str, &str)], body: &[u8]) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra {
        let lower = k.to_ascii_lowercase();
        if lower == "content-length" || lower == "host" {
            continue;
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).expect("write request head");
    if !body.is_empty() {
        s.write_all(body).expect("write request body");
    }
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

/// 失敗しても panic しない 1 往復 (起動確認 / 生存確認用)。
fn try_probe(addr: &str) -> Option<Raw> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(raw)
}

// ───────────────────────── 上流の TCP モック ─────────────────────────

/// モックが受けた要求 (ヘッダは小文字、値は trim 済み)。
#[derive(Clone, Debug)]
struct Seen {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body_len: usize,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// 要求ヘッダ + 本文 (Content-Length 分) を読む。
fn read_request(s: &mut TcpStream) -> Option<Seen> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next()?;
    let mut it = first.split_whitespace();
    let method = it.next()?.to_string();
    let target = it.next()?.to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let want: usize = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < want {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    Some(Seen {
        method,
        target,
        headers,
        body_len: body.len(),
    })
}

/// 固定バイト列を 1 接続 1 応答で返す上流モック。
struct Mock {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    /// `resp` はそのままソケットへ書く生の HTTP/1.1 応答。
    fn start(resp: Vec<u8>) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let seen3 = seen2.clone();
                        let resp = resp.clone();
                        thread::spawn(move || {
                            let mut s = stream;
                            s.set_read_timeout(Some(Duration::from_secs(5))).ok();
                            let Some(req) = read_request(&mut s) else {
                                return;
                            };
                            // pump_upstream の WS ハンドシェイクは記録せず閉じる。
                            if req.target.starts_with("/v1/telemetry/ws") {
                                return;
                            }
                            seen3.lock().unwrap().push(req);
                            let _ = s.write_all(&resp);
                            let _ = s.flush();
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Mock {
            port,
            seen,
            stop,
            handle: Some(handle),
        }
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// `Content-Length` 付きの固定応答を作る。
fn response(status_line: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut resp = format!("HTTP/1.1 {status_line}\r\n");
    for (k, v) in headers {
        resp.push_str(&format!("{k}: {v}\r\n"));
    }
    resp.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    let mut out = resp.into_bytes();
    out.extend_from_slice(body);
    out
}

// ───────────────────────── denno-view 起動 ─────────────────────────

fn free_port() -> u16 {
    use std::sync::atomic::AtomicU16;
    // 並列に走るテスト同士が同じ番号を引くと、先に起動した子プロセスが相手の
    // 接続にも応答し、そのテスト終了時に相手側が RST / ConnectionRefused に
    // なる。プロセス内カウンタで必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000 + (std::process::id() % 400) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn get(&self, target: &str) -> Raw {
        request(&self.addr(), "GET", target, &[], b"")
    }

    fn post_json(&self, target: &str, body: &[u8]) -> Raw {
        request(
            &self.addr(),
            "POST",
            target,
            &[("Content-Type", "application/json")],
            body,
        )
    }

    /// プロセスが生きていること (GET / が 200 + HTML) を確かめる。
    fn assert_alive(&self, label: &str) {
        let r = self.get("/");
        assert_eq!(r.status, 200, "{label} の後に GET / が 200 でない");
        assert!(
            String::from_utf8_lossy(&r.body).starts_with("<!DOCTYPE html>"),
            "{label} の後に GET / が HTML を返さない"
        );
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。
fn start_view(mock: &Mock) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", mock.upstream())
            // 上流が黙り込むケースは無いが、念のため短く保つ。
            .env("VIEW_API_TIMEOUT_MS", "2000")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
            .env("VIEW_PROXY_MAX_BODY", "8388608")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break;
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200
                    && String::from_utf8_lossy(&r.body).starts_with("<!DOCTYPE html>")
                {
                    return View { child, port };
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve / on any candidate port");
}

// ───────────────────────── 監査ヘルパ ─────────────────────────

/// 応答全体 (ヘッダ + 本文) に内部エンドポイントの痕跡が無いこと。
fn assert_no_leak(label: &str, r: &Raw, upstream_port: u16) {
    let all = String::from_utf8_lossy(&r.raw).into_owned();
    let needles = [
        format!(":{upstream_port}"),
        "127.0.0.1".to_string(),
        "0.0.0.0".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "https://".to_string(),
        "ws://".to_string(),
        "connection refused".to_string(),
        "Connection refused".to_string(),
        "os error".to_string(),
        "panicked at".to_string(),
        "RUST_BACKTRACE".to_string(),
        "internal server error".to_string(),
    ];
    for needle in &needles {
        assert!(
            !all.contains(needle.as_str()),
            "{label} が内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

/// 厳格 CSP と nosniff。
fn assert_security_headers(label: &str, r: &Raw) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{label} に CSP が無い"));
    assert!(
        csp.to_ascii_lowercase().contains("default-src 'self'"),
        "{label} の CSP: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label} の x-content-type-options"
    );
}

/// 5xx のステータスと本文が上流のまま返ることを確かめる。
fn assert_5xx_passthrough(v: &View, mock: &Mock, status_line: &str, code: u16, body: &[u8]) {
    let label = format!("{code} /api");
    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, code, "{label} のステータスが上流と違う");
    assert_eq!(
        api.content_type().to_ascii_lowercase(),
        "application/json",
        "{label} の Content-Type"
    );
    assert_eq!(api.body, body, "{label} の本文が上流と違う");
    assert_eq!(
        api.content_length(),
        Some(body.len()),
        "{label} の Content-Length が本文長と違う"
    );
    assert_eq!(
        api.header("cache-control"),
        Some("no-store"),
        "{label} の no-store"
    );
    assert_security_headers(&label, &api);
    assert_no_leak(&label, &api, mock.port);

    let label = format!("{code} /chat");
    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, code, "{label} のステータスが上流と違う");
    assert_eq!(
        chat.content_type().to_ascii_lowercase(),
        "application/json",
        "{label} の Content-Type"
    );
    assert_eq!(chat.dechunk(), body, "{label} の本文が上流と違う");
    assert_eq!(
        chat.header("cache-control"),
        Some("no-cache"),
        "{label} の no-cache"
    );
    assert_eq!(
        chat.header("x-accel-buffering"),
        Some("no"),
        "{label} の x-accel-buffering"
    );
    // 正常に終わった SSE に偽のエラーフレームを足さない。
    let raw_text = String::from_utf8_lossy(&chat.dechunk()).into_owned();
    assert!(
        !raw_text.contains("event: error"),
        "{label} に偽の event: error が混ざる: {raw_text:?}"
    );
    assert_security_headers(&label, &chat);
    assert_no_leak(&label, &chat, mock.port);

    // 上流へは /api が GET、/chat が POST の 2 往復だけ。
    let seen = mock.seen();
    assert_eq!(seen.len(), 2, "{code} で上流が見た要求数: {seen:?}");
    assert_eq!(seen[0].method, "GET", "{code} の /api が上流へ届いていない");
    assert_eq!(
        seen[1].method, "POST",
        "{code} の /chat が上流へ届いていない"
    );
    assert_eq!(seen[1].target, "/v1/messages", "{code} の /chat の転送先");

    v.assert_alive(&format!("{status_line} の応答後"));
}

// ───────────────── 1. 上流 5xx のステータス・本文 ─────────────────

#[test]
fn upstream_5xx_status_and_json_body_pass_through_cleanly() {
    for (status_line, code) in [
        ("500 Internal Server Error", 500u16),
        ("502 Bad Gateway", 502u16),
        ("503 Service Unavailable", 503u16),
    ] {
        let body = format!("{{\"error\":{{\"message\":\"upstream-{code}\"}}}}");
        let mock = Mock::start(response(
            status_line,
            &[("Content-Type", "application/json")],
            body.as_bytes(),
        ));
        let v = start_view(&mock);
        assert_5xx_passthrough(&v, &mock, status_line, code, body.as_bytes());
    }
}

// ───────────────── 2. 上流の空本文 ─────────────────

#[test]
fn upstream_empty_bodies_are_relayed_without_fake_errors() {
    // (a) Content-Length: 0 の 500。
    let mock = Mock::start(
        b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec(),
    );
    let v = start_view(&mock);
    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 500, "空本文 500 /api のステータス");
    assert!(api.body.is_empty(), "空本文 500 /api に本文がある");
    assert_eq!(
        api.content_length(),
        Some(0),
        "空本文 500 /api の Content-Length"
    );
    assert_security_headers("空本文 500 /api", &api);
    assert_no_leak("空本文 500 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 500, "空本文 500 /chat のステータス");
    assert!(chat.dechunk().is_empty(), "空本文 500 /chat に本文がある");
    assert_eq!(
        String::from_utf8_lossy(&chat.dechunk()).contains("event: error"),
        false,
        "空本文 500 /chat に偽の event: error が混ざる"
    );
    assert_no_leak("空本文 500 /chat", &chat, mock.port);
    v.assert_alive("空本文 500 の応答後");
    drop(v);

    // (b) Content-Length 無し + close 区切りの 502 (本文 0 バイト)。
    let mock = Mock::start(
        b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n"
            .to_vec(),
    );
    let v = start_view(&mock);
    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 502, "close 区切り 502 /api のステータス");
    assert!(api.body.is_empty(), "close 区切り 502 /api に本文がある");
    assert_eq!(
        api.content_length(),
        Some(0),
        "close 区切り 502 /api に Content-Length: 0 が付かない"
    );
    assert_eq!(
        api.content_type(),
        "text/plain",
        "close 区切り 502 /api の Content-Type"
    );
    assert_no_leak("close 区切り 502 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 502, "close 区切り 502 /chat のステータス");
    assert!(
        chat.dechunk().is_empty(),
        "close 区切り 502 /chat に本文がある"
    );
    assert_no_leak("close 区切り 502 /chat", &chat, mock.port);
    v.assert_alive("close 区切り 502 の応答後");
    drop(v);

    // (c) Content-Type 無し + Content-Length: 0 の 503 → 既定 JSON 型。
    let mock = Mock::start(
        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_vec(),
    );
    let v = start_view(&mock);
    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 503, "無型 503 /api のステータス");
    assert!(api.body.is_empty(), "無型 503 /api に本文がある");
    assert_eq!(
        api.content_type().to_ascii_lowercase(),
        "application/json",
        "無型 503 /api の Content-Type が既定に落ちていない"
    );
    assert_no_leak("無型 503 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 503, "無型 503 /chat のステータス");
    assert!(chat.dechunk().is_empty(), "無型 503 /chat に本文がある");
    assert_no_leak("無型 503 /chat", &chat, mock.port);
    v.assert_alive("無型 503 の応答後");
}

// ───────────────── 3. 上流の非 UTF-8 本文 ─────────────────

#[test]
fn upstream_non_utf8_body_is_relayed_byte_exact() {
    // 不正な UTF-8 (\xff\xfe, 途中で切れた \xc3) と NUL を含む。
    let body: &[u8] = b"\xff\xfe\x00\x80abc\xc3\x28\xed\xa0\x80";

    let mock = Mock::start(response(
        "200 OK",
        &[("Content-Type", "application/octet-stream")],
        body,
    ));
    let v = start_view(&mock);
    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 200, "非 UTF-8 200 /api のステータス");
    assert_eq!(api.body, body, "非 UTF-8 200 /api の本文がバイト一致しない");
    assert_eq!(
        api.content_length(),
        Some(body.len()),
        "非 UTF-8 200 /api の Content-Length"
    );
    assert_eq!(
        api.content_type(),
        "application/octet-stream",
        "非 UTF-8 200 /api の Content-Type"
    );
    assert_no_leak("非 UTF-8 200 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 200, "非 UTF-8 200 /chat のステータス");
    assert_eq!(
        chat.dechunk(),
        body,
        "非 UTF-8 200 /chat の本文がバイト一致しない (lossy 変換している)"
    );
    assert_no_leak("非 UTF-8 200 /chat", &chat, mock.port);
    v.assert_alive("非 UTF-8 200 の応答後");
    drop(v);

    // エラーステータスでも本文はそのまま (バイト列を捨てない)。
    let mock = Mock::start(response(
        "500 Internal Server Error",
        &[("Content-Type", "application/octet-stream")],
        body,
    ));
    let v = start_view(&mock);
    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 500, "非 UTF-8 500 /api のステータス");
    assert_eq!(api.body, body, "非 UTF-8 500 /api の本文がバイト一致しない");
    assert_no_leak("非 UTF-8 500 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 500, "非 UTF-8 500 /chat のステータス");
    assert_eq!(
        chat.dechunk(),
        body,
        "非 UTF-8 500 /chat の本文がバイト一致しない"
    );
    assert_no_leak("非 UTF-8 500 /chat", &chat, mock.port);
    v.assert_alive("非 UTF-8 500 の応答後");
}

// ───────────────── 4. 上流の巨大ヘッダ ─────────────────

/// `X-Pad-<i>: aaaa...` を `n` 本並べたヘッダブロック。
fn pad_headers(n: usize, value_len: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        s.push_str(&format!("X-Pad-{i}: {}\r\n", "a".repeat(value_len)));
    }
    s
}

#[test]
fn upstream_huge_headers_do_not_leak_or_break_the_proxy() {
    let body = b"{\"ok\":true}";

    // (a) 40 本 × 4 KiB (約 160 KiB) のヘッダは中継せず、本文だけ返す。
    let mut resp = String::from("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n");
    resp.push_str(&pad_headers(40, 4000));
    resp.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    let mut resp = resp.into_bytes();
    resp.extend_from_slice(body);
    let mock = Mock::start(resp);
    let v = start_view(&mock);

    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 200, "巨大ヘッダ 200 /api のステータス");
    assert_eq!(api.body, body, "巨大ヘッダ 200 /api の本文");
    assert_eq!(
        api.content_type(),
        "application/json",
        "巨大ヘッダ 200 /api の Content-Type"
    );
    let head = api.head_text();
    assert!(
        !head.to_ascii_lowercase().contains("x-pad"),
        "上流の X-Pad ヘッダがクライアントへ中継されている"
    );
    assert!(
        !head.contains(&"a".repeat(64)),
        "上流の巨大ヘッダ値がクライアントへ漏れている"
    );
    assert_no_leak("巨大ヘッダ 200 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 200, "巨大ヘッダ 200 /chat のステータス");
    assert_eq!(chat.dechunk(), body, "巨大ヘッダ 200 /chat の本文");
    assert!(
        !chat.head_text().to_ascii_lowercase().contains("x-pad"),
        "上流の X-Pad ヘッダが /chat でクライアントへ中継されている"
    );
    assert_no_leak("巨大ヘッダ 200 /chat", &chat, mock.port);
    v.assert_alive("巨大ヘッダ 200 の応答後");
    drop(v);

    // (b) 単一 64 KiB ヘッダ + 502 空本文。ヘッダは中継しない。
    let mut resp = String::from("HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\n");
    resp.push_str(&format!("X-Big: {}\r\n", "b".repeat(64 * 1024)));
    resp.push_str("Content-Length: 0\r\nConnection: close\r\n\r\n");
    let mock = Mock::start(resp.into_bytes());
    let v = start_view(&mock);

    let api = v.get("/api/v1/intervene");
    assert_eq!(api.status, 502, "単一巨大ヘッダ 502 /api のステータス");
    assert!(api.body.is_empty(), "単一巨大ヘッダ 502 /api に本文がある");
    assert!(
        !api.head_text().to_ascii_lowercase().contains("x-big"),
        "単一巨大ヘッダがクライアントへ中継されている"
    );
    assert_no_leak("単一巨大ヘッダ 502 /api", &api, mock.port);

    let chat = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(chat.status, 502, "単一巨大ヘッダ 502 /chat のステータス");
    assert!(
        chat.dechunk().is_empty(),
        "単一巨大ヘッダ 502 /chat に本文がある"
    );
    assert!(
        !chat.head_text().to_ascii_lowercase().contains("x-big"),
        "単一巨大ヘッダが /chat でクライアントへ中継されている"
    );
    assert_no_leak("単一巨大ヘッダ 502 /chat", &chat, mock.port);
    v.assert_alive("単一巨大ヘッダ 502 の応答後");
    drop(v);

    // (c) ヘッダ本数が上流クライアントの上限 (100) を超える 503。
    //     上流の応答を読めないので 502 に落ちるか、読めれば 503 を素通しする。
    //     どちらでも「内部情報を出さない・panic しない・X-H を中継しない」を固定する。
    let mut resp = String::from("HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\n");
    for i in 0..120 {
        resp.push_str(&format!("X-H-{i}: v\r\n"));
    }
    resp.push_str("Content-Length: 0\r\nConnection: close\r\n\r\n");
    let mock = Mock::start(resp.into_bytes());
    let v = start_view(&mock);

    for (label, r) in [
        ("120 ヘッダ /api", v.get("/api/v1/intervene")),
        (
            "120 ヘッダ /chat",
            v.post_json("/chat", b"{\"messages\":[]}"),
        ),
    ] {
        assert!(
            matches!(r.status, 502 | 503),
            "{label} のステータスが 502/503 でない: {}",
            r.status
        );
        assert!(
            !r.head_text().to_ascii_lowercase().contains("x-h-"),
            "{label} で上流のヘッダが中継されている"
        );
        assert_no_leak(label, &r, mock.port);
        assert_security_headers(label, &r);
        if r.status == 502 {
            // 固定の秘匿文言だけを返す。
            assert_eq!(
                r.dechunk(),
                b"{\"error\":{\"message\":\"upstream unreachable\",\"type\":\"api_error\"}}",
                "{label} の 502 本文が固定文言と違う"
            );
        }
    }
    v.assert_alive("120 ヘッダの応答後");
}

// ───────────────── 5. クライアントの巨大ヘッダ ─────────────────

#[test]
fn huge_client_headers_are_not_forwarded_upstream() {
    let body = b"{\"ok\":true}";
    let mock = Mock::start(response(
        "200 OK",
        &[("Content-Type", "application/json")],
        body,
    ));
    let v = start_view(&mock);

    let big = "c".repeat(100 * 1024);
    let api = request(
        &v.addr(),
        "GET",
        "/api/v1/intervene",
        &[("X-Client-Big", big.as_str())],
        b"",
    );
    assert_eq!(
        api.status, 200,
        "巨大なクライアントヘッダ付き /api のステータス"
    );
    assert_eq!(api.body, body, "巨大なクライアントヘッダ付き /api の本文");
    assert_no_leak("クライアント巨大ヘッダ /api", &api, mock.port);

    let chat = request(
        &v.addr(),
        "POST",
        "/chat",
        &[
            ("Content-Type", "application/json"),
            ("X-Client-Big", big.as_str()),
        ],
        b"{\"messages\":[]}",
    );
    assert_eq!(
        chat.status, 200,
        "巨大なクライアントヘッダ付き /chat のステータス"
    );
    assert_eq!(
        chat.dechunk(),
        body,
        "巨大なクライアントヘッダ付き /chat の本文"
    );
    assert_no_leak("クライアント巨大ヘッダ /chat", &chat, mock.port);

    let seen = mock.seen();
    assert_eq!(
        seen.len(),
        2,
        "巨大ヘッダ付きの要求が上流へ届いていない: {seen:?}"
    );
    assert_eq!(seen[0].body_len, 0, "GET /api に本文が付いている");
    assert_eq!(
        seen[1].body_len,
        b"{\"messages\":[]}".len(),
        "/chat の本文長が上流で違う"
    );
    for s in &seen {
        assert!(
            s.header("x-client-big").is_none(),
            "クライアントの巨大ヘッダが上流へ転送されている"
        );
        for (k, val) in &s.headers {
            assert!(
                !val.contains("cccccccc"),
                "上流への {k} にクライアントの巨大ヘッダ値が混ざっている"
            );
        }
    }
    v.assert_alive("クライアント巨大ヘッダの応答後");
}
