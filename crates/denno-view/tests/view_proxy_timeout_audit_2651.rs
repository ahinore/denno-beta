//! task 2651: denno-view の上流プロキシ (`/api/*`, `/chat`, `/v1/limits`) を
//! 「上流が途中で切れる」「上流が黙り込む」「上流が不正なヘッダを返す」の 3 軸で
//! 監査し、応答 (本文・ヘッダ) に内部ホスト / ポートが漏れないことを固定する。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。上流は
//! 127.0.0.1 の TCP モック (シナリオ別に応答を変える) を立てる。
//!
//! 見ているもの:
//!   1. 上流が無応答のまま切れる / ヘッダの途中で切れる → 502、本文は契約の
//!      "upstream unreachable" だけで、宛先ホスト・ポートを出さない
//!   2. 上流が接続だけして黙り込む → VIEW_API_TIMEOUT_MS で 504、本文は
//!      "upstream timeout" だけで内部情報を出さない (504 にも CSP / nosniff が付く)
//!   3. 上流の余計なヘッダ (Set-Cookie / Location / X-Internal-Host /
//!      X-Powered-By / Server) は中継で落ち、内部ホスト・ポートが反射しない。
//!      不正な Content-Type (非 ASCII) は既定へフォールバックする
//!   4. SSE の途中で上流が切れる (Content-Length 未達) → 固定文言の
//!      `event: error` フレームを流し、部分データは保持しつつ宛先を出さない
//!   5. /v1/limits は上流が黙り込んでも既定値フォールバックを返す
//!
//! 上流のモックは 127.0.0.1 だけで待ち受け、外部ネットワークは使わない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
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

/// `Connection: close` で 1 往復し、EOF まで読む。
fn request(addr: &str, method: &str, target: &str, body: &str) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

// ───────────────────────── 上流の TCP モック ─────────────────────────

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// 上流の 1 接続を処理する。要求を 1 本読み、シナリオに応じて応答する。
fn handle_conn(mut s: TcpStream, port: u16, limits_stall: bool) {
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let Some((_method, target, body)) = read_request(&mut s) else {
        return;
    };
    // pump_upstream の WS ハンドシェイクは失敗させる (応答せず閉じる)。
    if target.starts_with("/v1/telemetry/ws") {
        return;
    }
    let path = target.split('?').next().unwrap_or(target.as_str());
    let body_str = String::from_utf8_lossy(&body);
    match path {
        "/v1/limits" => {
            if limits_stall {
                thread::sleep(Duration::from_millis(1500));
                return;
            }
            write_json(
                &mut s,
                200,
                r#"{"max_tokens_default":1234,"max_tokens_limit":1234,"max_context_tokens":65536}"#,
            );
        }
        "/v1/messages" => handle_messages(&mut s, &body_str),
        p if p.starts_with("/v1/audit/") => handle_audit(&mut s, p, port),
        _ => write_json(&mut s, 404, r#"{"error":{"message":"no route"}}"#),
    }
}

fn read_request(s: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            let mut lines = head.split("\r\n");
            let first = lines.next()?;
            let mut it = first.split_whitespace();
            let method = it.next()?.to_string();
            let target = it.next()?.to_string();
            let want = lines
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let mut body = buf[pos + 4..].to_vec();
            while body.len() < want {
                let n = s.read(&mut tmp).ok()?;
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&tmp[..n]);
            }
            body.truncate(want);
            return Some((method, target, body));
        }
    }
}

fn write_json(s: &mut TcpStream, status: u16, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = s.write_all(resp.as_bytes());
    let _ = s.flush();
}

fn handle_audit(s: &mut TcpStream, path: &str, port: u16) {
    match path {
        "/v1/audit/ok" => write_json(s, 200, r#"{"ok":true}"#),
        // 何も書かずに閉じる (接続確立 → 即 EOF)。
        "/v1/audit/early-close" => {}
        // ヘッダの途中で閉じる (終端 \r\n\r\n が無い)。
        "/v1/audit/partial-headers" => {
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n");
            let _ = s.flush();
        }
        // 接続を保ったまま黙り込む。
        "/v1/audit/stall" => thread::sleep(Duration::from_millis(1500)),
        // 中継で落とすべきヘッダを山ほど付ける。
        "/v1/audit/internal-headers" => {
            let resp = format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: application/json\r\n\
                 Set-Cookie: session=leak; Path=/\r\n\
                 Location: http://127.0.0.1:{port}/admin\r\n\
                 X-Internal-Host: 127.0.0.1:{port}\r\n\
                 X-Powered-By: denno-internal\r\n\
                 Server: internal-upstream\r\n\
                 Content-Length: 11\r\n\
                 Connection: close\r\n\
                 \r\n\
                 {{\"ok\":true}}"
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
        }
        // Content-Type に非 ASCII バイト (obs-text) を混ぜる。
        "/v1/audit/invalid-content-type" => {
            let mut resp = Vec::new();
            resp.extend_from_slice(b"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=");
            resp.push(0xFF);
            resp.extend_from_slice(
                b"\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}",
            );
            let _ = s.write_all(&resp);
            let _ = s.flush();
        }
        // 302 + 内部ホストへの Location。
        "/v1/audit/redirect" => {
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{port}/admin\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
        }
        _ => write_json(s, 404, r#"{"error":{"message":"no route"}}"#),
    }
}

fn handle_messages(s: &mut TcpStream, body: &str) {
    if body.contains("sse_truncated") {
        // Content-Length を大きく宣言し、途中まで書いて閉じる。
        // hyper は未達を検出してストリームエラーにする。
        let partial = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n: pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad pad\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n{partial}"
        );
        let _ = s.write_all(resp.as_bytes());
        let _ = s.flush();
        return;
    }
    if body.contains("sse_early_close") {
        // ヘッダすら返さずに閉じる。
        return;
    }
    // 既定: 正常な SSE を最後まで流す。
    let stream_body = "event: message_start\ndata: {\"type\":\"message_start\"}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{stream_body}",
        stream_body.len()
    );
    let _ = s.write_all(resp.as_bytes());
    let _ = s.flush();
}

/// 127.0.0.1 で待ち受ける上流モック。Drop で accept スレッドを止める。
struct Mock {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(limits_stall: bool) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        thread::spawn(move || handle_conn(stream, port, limits_stall));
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
            stop,
            handle: Some(handle),
        }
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

// ───────────────────────── denno-view 起動 ─────────────────────────

fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    // 並列に走るテスト同士が同じ番号を引くと、先に起動した子プロセスが相手の
    // 接続にも応答し、そのテスト終了時に相手側が RST / ConnectionRefused に
    // なる (bind に失敗した方は readiness 判定を通ってしまう)。
    // プロセス内カウンタで必ず別の番号を選び、bind 可否で空きを確かめる。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000 + (std::process::id() % 400) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    // 候補が全部埋まるのは異常時だけ。従来どおり OS 任せにフォールバックする。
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
        request(&self.addr(), "GET", target, "")
    }

    fn post(&self, target: &str, body: &str) -> Raw {
        request(&self.addr(), "POST", target, body)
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
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", mock.upstream())
            // 上流の黙り込みを 500ms で打ち切る (テストを短く保つ)。
            .env("VIEW_API_TIMEOUT_MS", "500")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn denno-view binary");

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

/// 応答全体 (ヘッダ + 本文) に内部エンドポイントの痕跡が無いこと。
fn assert_no_leak(label: &str, r: &Raw, port: u16) {
    let all = String::from_utf8_lossy(&r.raw).into_owned();
    let needles = [
        format!(":{port}"),
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "https://".to_string(),
        "ws://".to_string(),
        "connection refused".to_string(),
        "Connection refused".to_string(),
        "os error".to_string(),
        "panicked at".to_string(),
        "RUST_BACKTRACE".to_string(),
    ];
    for needle in &needles {
        assert!(
            !all.contains(needle.as_str()),
            "{label} が内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

/// 全応答クラスで CSP と nosniff が付いていること (task 2111 の維持)。
fn assert_security_headers(label: &str, r: &Raw) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{label} に CSP が無い"));
    assert!(csp.contains("default-src"), "{label} の CSP: {csp}");
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label} の x-content-type-options"
    );
}

// ───────────────────────── 1. 早期切断 → 502 ─────────────────────────

#[test]
fn upstream_early_close_and_partial_headers_return_502_without_leak() {
    let mock = Mock::start(false);
    let v = start_view(&mock);

    // 陽性対照: 正常な上流は 200 を素通しする。
    let ok = v.get("/api/v1/audit/ok");
    assert_eq!(ok.status, 200, "GET /api/v1/audit/ok");
    assert_eq!(ok.content_type(), "application/json");
    assert_eq!(ok.text(), r#"{"ok":true}"#);
    assert_no_leak("GET /api/v1/audit/ok", &ok, mock.port);

    for (label, target) in [
        ("early close", "/api/v1/audit/early-close"),
        ("partial headers", "/api/v1/audit/partial-headers"),
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 502, "{label}: {target} は上流エラーで 502");
        assert_eq!(
            r.content_type(),
            "application/json",
            "{label} の Content-Type"
        );
        let body = r.text();
        assert!(
            body.contains("upstream unreachable"),
            "{label} の本文が契約と違う: {body:?}"
        );
        assert!(
            body.contains("\"api_error\""),
            "{label} の本文に error.type が無い: {body:?}"
        );
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "{label} の Content-Length が本文長と一致しない"
        );
        assert_security_headers(label, &r);
        assert_no_leak(label, &r, mock.port);
    }

    // 一連の失敗の後もサーバーは生きている。
    assert_eq!(v.get("/").status, 200, "失敗後にサーバーが死んだ");
}

// ───────────────────────── 2. 黙り込み → 504 ─────────────────────────

#[test]
fn stalled_upstream_returns_504_within_timeout_without_leak() {
    let mock = Mock::start(false);
    let v = start_view(&mock);

    let t0 = Instant::now();
    let r = v.get("/api/v1/audit/stall");
    let elapsed = t0.elapsed();

    assert_eq!(r.status, 504, "黙り込む上流は 504");
    assert!(
        elapsed < Duration::from_secs(5),
        "504 まで {elapsed:?} かかった (タイムアウトが効いていない)"
    );
    assert_eq!(r.content_type(), "application/json", "504 の Content-Type");
    let body = r.text();
    assert!(
        body.contains("upstream timeout"),
        "504 の本文が契約と違う: {body:?}"
    );
    assert!(
        body.contains("\"api_error\""),
        "504 の本文に error.type が無い: {body:?}"
    );
    assert_eq!(
        r.content_length(),
        Some(r.body.len()),
        "504 の Content-Length が本文長と一致しない"
    );
    assert_security_headers("504", &r);
    assert_no_leak("504", &r, mock.port);

    // タイムアウト後も通常の上流応答は通る。
    let ok = v.get("/api/v1/audit/ok");
    assert_eq!(ok.status, 200, "504 の後に上流が復帰しても通らない");
    assert_no_leak("復帰後 /api/v1/audit/ok", &ok, mock.port);
}

// ───────────────────────── 3. ヘッダ剥離 / 不正ヘッダ ─────────────────────────

#[test]
fn upstream_headers_are_stripped_and_internal_endpoint_never_reflected() {
    let mock = Mock::start(false);
    let v = start_view(&mock);

    // 余計なヘッダ (Set-Cookie / Location / X-Internal-Host / X-Powered-By /
    // Server) は中継で落ち、本文だけ素通しする。
    let r = v.get("/api/v1/audit/internal-headers");
    assert_eq!(r.status, 200, "internal-headers は 200");
    assert_eq!(r.content_type(), "application/json");
    assert_eq!(r.text(), r#"{"ok":true}"#);
    for forbidden in [
        "set-cookie",
        "location",
        "x-internal-host",
        "x-powered-by",
        "server",
    ] {
        assert!(
            r.header(forbidden).is_none(),
            "上流の {forbidden} が中継で漏れている: {:?}",
            r.header(forbidden)
        );
    }
    assert_no_leak("internal-headers", &r, mock.port);

    // 302 の Location は落ちる (オープンリダイレクトにも内部ホスト漏えいにもならない)。
    let red = v.get("/api/v1/audit/redirect");
    assert_eq!(red.status, 302, "redirect は status を素通しする");
    assert!(
        red.header("location").is_none(),
        "上流の Location が中継で漏れている: {:?}",
        red.header("location")
    );
    assert_no_leak("redirect", &red, mock.port);

    // 非 ASCII の Content-Type は既定 (application/json) へ落ちる。
    let bad = v.get("/api/v1/audit/invalid-content-type");
    assert_eq!(bad.status, 200, "invalid-content-type は 200");
    assert_eq!(
        bad.content_type(),
        "application/json",
        "不正な Content-Type がフォールバックしていない: {:?}",
        bad.content_type()
    );
    assert_eq!(bad.text(), r#"{"ok":true}"#);
    assert_no_leak("invalid-content-type", &bad, mock.port);
}

// ───────────────────────── 4. SSE の途中切断 ─────────────────────────

#[test]
fn truncated_sse_emits_fixed_error_frame_without_leak() {
    let mock = Mock::start(false);
    let v = start_view(&mock);

    // 陽性対照: 正常な SSE はそのまま流れる。
    let ok = v.post(
        "/chat",
        r#"{"model":"denno","stream":true,"mode":"sse_ok"}"#,
    );
    assert_eq!(ok.status, 200, "正常な SSE は 200");
    assert!(
        ok.content_type().starts_with("text/event-stream"),
        "SSE の Content-Type: {:?}",
        ok.content_type()
    );
    let ok_text = ok.text();
    assert!(
        ok_text.contains("event: content_block_delta"),
        "正常な SSE が途中で欠けた: {ok_text:?}"
    );
    assert!(
        !ok_text.contains("event: error"),
        "正常な SSE にエラーフレームが混ざった: {ok_text:?}"
    );
    assert_no_leak("sse_ok", &ok, mock.port);

    // Content-Length 未達で切れる → 固定文言の error フレームを足す。
    let tr = v.post(
        "/chat",
        r#"{"model":"denno","stream":true,"mode":"sse_truncated"}"#,
    );
    assert_eq!(tr.status, 200, "切断された SSE もヘッダは 200");
    assert!(
        tr.content_type().starts_with("text/event-stream"),
        "切断 SSE の Content-Type: {:?}",
        tr.content_type()
    );
    let tr_text = tr.text();
    assert!(
        tr_text.contains("event: message_start"),
        "切断前に流れた部分データが消えた: {tr_text:?}"
    );
    assert!(
        tr_text.contains("event: error"),
        "切断時に error フレームが出ていない: {tr_text:?}"
    );
    assert!(
        tr_text.contains("upstream read error"),
        "error フレームの文言が固定でない: {tr_text:?}"
    );
    assert_no_leak("sse_truncated", &tr, mock.port);

    // ヘッダ前に切れる → 502 で内部情報を出さない。
    let early = v.post(
        "/chat",
        r#"{"model":"denno","stream":true,"mode":"sse_early_close"}"#,
    );
    assert_eq!(early.status, 502, "ヘッダ前切断は 502");
    assert!(
        early.text().contains("upstream unreachable"),
        "502 の本文が契約と違う: {:?}",
        early.text()
    );
    assert_no_leak("sse_early_close", &early, mock.port);
}

// ───────────────────────── 5. /v1/limits のフォールバック ─────────────────────────

#[test]
fn limits_proxy_forwards_when_healthy_and_falls_back_on_stall() {
    // 正常系: 上流の値をそのまま返す。
    let healthy = Mock::start(false);
    let v = start_view(&healthy);
    let r = v.get("/v1/limits");
    assert_eq!(r.status, 200, "GET /v1/limits");
    assert_eq!(r.content_type(), "application/json");
    let j: serde_json::Value =
        serde_json::from_str(&r.text()).unwrap_or_else(|e| panic!("limits が JSON でない: {e}"));
    assert_eq!(j["max_tokens_default"], 1234, "上流の値が中継されていない");
    assert_no_leak("limits healthy", &r, healthy.port);

    // 上流が黙り込む → 既定値 (4096) にフォールバックし、内部情報を出さない。
    let stalled = Mock::start(true);
    let v = start_view(&stalled);
    let t0 = Instant::now();
    let r = v.get("/v1/limits");
    let elapsed = t0.elapsed();
    assert_eq!(r.status, 200, "黙り込む上流でも /v1/limits は 200");
    assert!(
        elapsed < Duration::from_secs(5),
        "/v1/limits のフォールバックまで {elapsed:?} かかった"
    );
    let j: serde_json::Value = serde_json::from_str(&r.text())
        .unwrap_or_else(|e| panic!("limits フォールバックが JSON でない: {e}"));
    assert_eq!(j["max_tokens_default"], 4096, "フォールバック既定値");
    assert_eq!(j["max_tokens_limit"], 4096, "フォールバック上限");
    assert_no_leak("limits stalled", &r, stalled.port);
}
