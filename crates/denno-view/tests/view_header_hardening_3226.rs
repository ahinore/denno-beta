//! task 3226: denno-view のリバースプロキシ (`/api/*`, `/chat`) と
//! SSE (`/events`) を「なりすまし転送ヘッダ」「Host / Origin の反射」
//! 「オープンリダイレクト」の軸で監査する。
//!
//! 見ているもの:
//!   1. `X-Forwarded-For` / `X-Forwarded-Host` / `X-Forwarded-Proto` /
//!      `X-Real-IP` / `Forwarded` / `Origin` / `Referer` / クライアントの
//!      `Host` は上流へ 1 本も転送されない。上流が受ける `Host` は
//!      reqwest が URL から組む上流自身の authority (127.0.0.1:<mock>) で、
//!      クライアントの `Host` ではない。
//!   2. なりすましヘッダの値 (`evil.example` / `10.9.9.9` など) は応答の
//!      ヘッダにも本文にも反射しない。`Access-Control-Allow-Origin` も
//!      付けないので、別オリジンの JS から応答を読めない。
//!   3. 上流が `Location: https://evil.example/...` を返しても、プロキシは
//!      status だけ中継し `Location` を落とす (オープンリダイレクトにしない)。
//!      プロキシ自身が 3xx を発行する経路も無い。
//!   4. `/events` はなりすまし `Host` / `Origin` / `X-Forwarded-*` を無視して
//!      `text/event-stream` を返し、値を反射しない。
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋る。上流モックは 127.0.0.1 だけで待ち受ける (外部ネットワークは使わない)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

/// 生の HTTP 応答。ヘッダ名は小文字、値は trim 済み。
struct Raw {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// 応答全体 (ヘッダ + 本文)。反射・漏えい検査はこちらで行う。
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn all(&self) -> String {
        String::from_utf8_lossy(&self.raw).into_owned()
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

/// 1 往復して EOF まで読む。`host` は要求の `Host` 行に使う値。
/// `extra` は追加の要求ヘッダ (host / content-length は無視)。
fn request_with_host(
    addr: &str,
    host: &str,
    method: &str,
    target: &str,
    extra: &[(&str, &str)],
    body: &[u8],
) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {host}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra {
        let lower = k.to_ascii_lowercase();
        if lower == "content-length" || lower == "host" {
            continue; // 上の行が正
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

/// ストリーム応答 (`/events`) の先頭を、`: connected` を含むまでか 3 秒まで読む。
/// 接続は開いたままなので `read_to_end` は使わない。
fn request_stream_prefix(addr: &str, host: &str, target: &str, extra: &[(&str, &str)]) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_millis(200)))
        .unwrap();
    s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut req = format!("GET {target} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
    for (k, v) in extra {
        if k.eq_ignore_ascii_case("host") || k.eq_ignore_ascii_case("connection") {
            continue;
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).expect("write request head");
    s.flush().unwrap();
    let mut raw = Vec::new();
    let mut tmp = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&tmp[..n]);
                if find(&raw, b": connected").is_some() {
                    break;
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                // ヘッダだけでも届いていれば十分なので、少し待って打ち切る。
                if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    parse(raw).unwrap_or_else(|| panic!("no header terminator for GET {target}"))
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

// ───────────────────────── 上流の TCP モック ─────────────────────────

#[derive(Clone, Copy, Debug)]
enum Fault {
    /// 200 {"ok":true}
    Ok,
    /// 302 + 攻撃者が制御する Location。
    Redirect,
}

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

fn handle_conn(mut s: TcpStream, seen: Arc<Mutex<Vec<Seen>>>, fault: Fault) {
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let Some(req) = read_request(&mut s) else {
        return;
    };
    // pump_upstream の WS ハンドシェイクは常に失敗させる (応答せず閉じる)。
    if req.target.starts_with("/v1/telemetry/ws") {
        return;
    }
    seen.lock().unwrap().push(req);
    let resp = match fault {
        Fault::Ok => {
            let body = "{\"ok\":true}";
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        }
        Fault::Redirect => {
            // 上流がオープンリダイレクトを仕込んできた想定。
            "HTTP/1.1 302 Found\r\n\
             Location: https://evil.example/phish\r\n\
             Content-Type: text/html\r\n\
             Content-Length: 0\r\n\
             Connection: close\r\n\r\n"
                .to_string()
        }
    };
    let _ = s.write_all(resp.as_bytes());
    let _ = s.flush();
}

/// 127.0.0.1 で待ち受ける上流モック。Drop で accept スレッドを止める。
struct Mock {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(fault: Fault) -> Mock {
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
                        thread::spawn(move || handle_conn(stream, seen3, fault));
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

    fn authority(&self) -> String {
        format!("127.0.0.1:{}", self.port)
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

// ───────────────────────── denno-view 起動 ─────────────────────────

fn free_port() -> u16 {
    // 並列に走るテスト同士が同じ番号を引かないよう、プロセス内カウンタで
    // 必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 26000 + (std::process::id() % 400) as u16 * 16;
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
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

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

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。
fn start_view(mock: &Mock) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", mock.upstream())
            .env("VIEW_API_TIMEOUT_MS", "2000")
            .env("VIEW_PROXY_MAX_BODY", "8388608")
            // /events の keepalive は長く取り、テスト中に余計な行を出さない。
            .env("VIEW_SSE_KEEPALIVE_MS", "60000")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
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
                if r.status == 200 && r.text().starts_with("<!DOCTYPE html>") {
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

/// なりすましに使う値。応答に 1 つでも現れたら反射とみなす。
const SPOOF_SENTINELS: &[&str] = &["evil.example", "10.9.9.9", "for=10.9.9.9", "x-spoof-3226"];

/// なりすまし要求ヘッダ一式。`X-Forwarded-*` / `Forwarded` / `Origin` /
/// `Referer` と、クライアント側の `Host` を別途与える。
fn spoof_headers() -> Vec<(&'static str, &'static str)> {
    vec![
        ("X-Forwarded-For", "10.9.9.9, 10.8.8.8"),
        ("X-Forwarded-Host", "evil.example"),
        ("X-Forwarded-Proto", "https"),
        ("X-Forwarded-Port", "443"),
        ("Forwarded", "for=10.9.9.9;host=evil.example;proto=https"),
        ("X-Real-IP", "10.9.9.9"),
        ("X-Original-URL", "https://evil.example/x-spoof-3226"),
        ("Origin", "https://evil.example"),
        ("Referer", "https://evil.example/x-spoof-3226"),
        ("Content-Type", "application/json"),
    ]
}

/// 応答全体にスプーフ値が 1 つも現れないこと。
fn assert_no_reflection(label: &str, r: &Raw) {
    let all = r.all();
    for s in SPOOF_SENTINELS {
        assert!(
            !all.contains(s),
            "{label} がスプーフ値 {s:?} を反射している: {all:?}"
        );
    }
}

/// 3xx でも `Location` を返さないこと (オープンリダイレクト封じ)。
fn assert_no_location(label: &str, r: &Raw) {
    assert!(
        r.header("location").is_none(),
        "{label} が Location を返している: {:?}",
        r.header("location")
    );
    assert!(
        !r.all().to_ascii_lowercase().contains("\r\nlocation:"),
        "{label} の生応答に Location 行がある"
    );
}

// ─────────────── 1. なりすまし転送ヘッダは上流へ渡らない ───────────────

#[test]
fn spoofed_forwarding_and_host_headers_are_not_relayed_upstream() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

    // クライアントの Host を攻撃者ホストに偽装して POST する。
    let r = request_with_host(
        &v.addr(),
        "evil.example",
        "POST",
        "/api/v1/intervene",
        &spoof_headers(),
        b"{\"x\":1}",
    );
    assert_eq!(r.status, 200, "POST /api/... は中継されるはず");
    assert_no_reflection("POST /api (spoof)", &r);
    assert_no_location("POST /api (spoof)", &r);

    let seen = mock.seen();
    assert_eq!(seen.len(), 1, "上流が見た要求数");
    let s = &seen[0];
    assert_eq!(s.method, "POST", "上流が見たメソッド");
    assert_eq!(s.target, "/v1/intervene", "上流が見たパス");
    for name in [
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-forwarded-port",
        "forwarded",
        "x-real-ip",
        "x-original-url",
        "origin",
        "referer",
    ] {
        assert!(
            s.header(name).is_none(),
            "クライアントの {name} が上流へ渡っている: {:?}",
            s.header(name)
        );
    }

    // 上流が受けた Host は上流自身の authority で、クライアントの Host ではない。
    let host = s.header("host").expect("上流への要求に Host が無い");
    assert_eq!(
        host,
        mock.authority(),
        "上流の Host がクライアントの Host を引き継いでいる: {host:?}"
    );
    assert_ne!(
        host, "evil.example",
        "上流の Host が攻撃者ホストになっている"
    );

    // 転送してよい content-type は渡り、本文も届く。
    assert_eq!(
        s.header("content-type"),
        Some("application/json"),
        "content-type が上流へ渡っていない"
    );
    assert_eq!(s.body_len, 7, "本文が上流へ渡っていない");

    // 上流への全ヘッダ値にスプーフ値が混ざっていない。
    for (k, val) in &s.headers {
        for sentinel in SPOOF_SENTINELS {
            assert!(
                !val.contains(sentinel),
                "上流への {k} にスプーフ値 {sentinel:?} が混ざっている: {val:?}"
            );
        }
    }
}

#[test]
fn chat_proxy_does_not_relay_spoofed_headers() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

    let r = request_with_host(
        &v.addr(),
        "evil.example",
        "POST",
        "/chat",
        &spoof_headers(),
        b"{\"messages\":[]}",
    );
    assert_eq!(r.status, 200, "POST /chat は中継されるはず");
    assert_no_reflection("POST /chat (spoof)", &r);
    assert_no_location("POST /chat (spoof)", &r);

    let seen = mock.seen();
    assert_eq!(seen.len(), 1, "上流が見た要求数");
    let s = &seen[0];
    assert_eq!(s.target, "/v1/messages", "POST /chat の転送先");
    for name in [
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "x-real-ip",
        "origin",
        "referer",
    ] {
        assert!(
            s.header(name).is_none(),
            "クライアントの {name} が /chat 経由で上流へ渡っている: {:?}",
            s.header(name)
        );
    }
    assert_eq!(
        s.header("host"),
        Some(mock.authority().as_str()),
        "/chat の上流 Host がクライアント Host を引き継いでいる"
    );
}

// ─────────────── 2. なりすましヘッダは応答に反射しない ───────────────

#[test]
fn spoofed_headers_are_not_reflected_on_static_and_status_routes() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

    // Host / Origin / X-Forwarded-* を付けても、静的配信と status は
    // 値を反射せず、リダイレクトもしない (/events はストリームなので別テスト)。
    for target in ["/", "/2d", "/3d", "/status", "/healthz"] {
        let r = request_with_host(
            &v.addr(),
            "evil.example",
            "GET",
            target,
            &spoof_headers(),
            b"",
        );
        assert_eq!(r.status, 200, "GET {target} の status");
        assert_no_reflection(&format!("GET {target} (spoof)"), &r);
        assert_no_location(&format!("GET {target} (spoof)"), &r);
        // 別オリジン JS から応答を読めない (CORS ヘッダを付けない)。
        assert!(
            r.header("access-control-allow-origin").is_none(),
            "GET {target} が Access-Control-Allow-Origin を付けている"
        );
        // 反射防止系のヘッダが維持されている。
        assert_eq!(r.header("x-content-type-options"), Some("nosniff"));
        assert!(
            r.header("content-security-policy").is_some(),
            "GET {target} に CSP が無い"
        );
    }
}

// ─────────────── 3. 上流の Location を中継しない ───────────────

#[test]
fn upstream_redirect_location_is_dropped_by_proxies() {
    let mock = Mock::start(Fault::Redirect);
    let v = start_view(&mock);

    for (label, r) in [
        (
            "GET /api (302)",
            request_with_host(
                &v.addr(),
                "evil.example",
                "GET",
                "/api/v1/audit/redirect",
                &spoof_headers(),
                b"",
            ),
        ),
        (
            "POST /chat (302)",
            request_with_host(
                &v.addr(),
                "evil.example",
                "POST",
                "/chat",
                &spoof_headers(),
                b"{\"messages\":[]}",
            ),
        ),
    ] {
        assert_eq!(r.status, 302, "{label} は上流の status を中継する");
        assert_no_location(label, &r);
        assert_no_reflection(label, &r);
        let low = r.all().to_ascii_lowercase();
        assert!(
            !low.contains("evil.example"),
            "{label} が上流の Location のホストを漏らしている"
        );
    }
}

// ─────────────── 4. /events はスプーフを無視して SSE を返す ───────────────

#[test]
fn events_ignores_spoofed_host_and_origin() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

    let r = request_stream_prefix(&v.addr(), "evil.example", "/events", &spoof_headers());
    assert_eq!(r.status, 200, "GET /events の status");
    assert!(
        r.content_type()
            .to_ascii_lowercase()
            .starts_with("text/event-stream"),
        "GET /events の Content-Type: {:?}",
        r.content_type()
    );
    assert_no_reflection("GET /events (spoof)", &r);
    assert_no_location("GET /events (spoof)", &r);
    assert!(
        r.header("access-control-allow-origin").is_none(),
        "/events が Access-Control-Allow-Origin を付けている"
    );
    // SSE の初期コメントが届いている (ストリームが成立している)。
    assert!(
        r.text().contains(": connected") || r.all().contains(": connected"),
        "GET /events が SSE の初期コメントを返していない: {:?}",
        r.text()
    );
    // なりすまし要求が上流へ転送されていない (pump の WS 以外は 0 件)。
    assert_eq!(
        mock.seen().len(),
        0,
        "/events のなりすましヘッダが上流へ届いている"
    );
}
