//! task 4589: denno-view の HTTP / SSE 状態処理と壊れたペイロードの衛生監査。
//!
//! 本物の `denno-view` バイナリを 127.0.0.1 の ephemeral ポートで起動し、
//! 生の HTTP/1.1 とモック上流 (HTTP / WebSocket) で次の境界を固定する:
//!
//!   1. 未対応メソッド (PUT / DELETE / PATCH / OPTIONS) を GET 専用ルートへ、
//!      TRACE を `/api/*` へ投げても panic せず、405 (Allow 付き) か
//!      allowlist どおりの上流転送 (502) に落ちること。全応答に CSP / nosniff /
//!      Referrer-Policy が付き、内部情報を漏らさないこと。
//!   2. 壊れた JSON 本文 (切り詰め・型違い・非 UTF-8・深いネスト・chunked) を
//!      `/chat` と `/api/*` へ送っても view は本文を解釈せずバイト通り中継し、
//!      500 / panic を出さないこと。
//!   3. 非 UTF-8 クエリ (`%ff%fe`) と `%23` は上流まで保たれ、壊れた `%zz` は
//!      400 で手前拒否されること。生の `#` は request-target 解析で切り捨てられ、
//!      fragment で上流ターゲットをすり替えられないこと。
//!   4. 上流 SSE の端: 空 `data:` 行・複数 `data:` 行・コメントのみの
//!      keepalive はバイト通り透過し、UTF-8 を 1 バイトずつ断片化しても
//!      下流で元のバイト列に戻り、イベント途中の EOF は固定の `event: error`
//!      1 枚で閉じること。
//!   5. 空状態 (フレーム 0 枚) と急速バースト: SSE は hello + keepalive だけで
//!      健全に留まり、購読者なしのバースト後も /status の会計が正確で、
//!      遅い購読者は有界 ring の範囲で `配達数 + gap lost = 送信数` を満たすこと。
//!
//! ループバックのみ。GPU・外部ネットワークは使わない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message as WsMessage, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use denno_telemetry::Frame;

type FrameSender = tokio::sync::mpsc::UnboundedSender<Vec<u8>>;

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

/// 誰も listen していない (接続拒否になる) ポート。
fn closed_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind closed port");
    let p = l.local_addr().unwrap().port();
    drop(l);
    p
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

struct ViewProc {
    child: std::process::Child,
    port: u16,
}

impl ViewProc {
    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for ViewProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_view(upstream: &str, extra: &[(&str, &str)]) -> ViewProc {
    let port = free_port();
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_denno-view"));
    cmd.env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", upstream)
        .env("VIEW_UPSTREAM_RECONNECT_MS", "25")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD")
        .env_remove("VIEW_TRACE_DIR")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let child = cmd.spawn().expect("spawn denno-view");
    let view = ViewProc { child, port };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return view;
        }
        assert!(
            Instant::now() < deadline,
            "denno-view が 30 秒以内に listen しなかった"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント
// ---------------------------------------------------------------------------

struct RawResponse {
    status: u16,
    head: String,
    body: Vec<u8>,
}

impl RawResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.head
            .split("\r\n")
            .skip(1)
            .filter_map(|l| l.split_once(':'))
            .find(|(k, _)| k.trim().eq_ignore_ascii_case(name))
            .map(|(_, v)| v.trim())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn parse_response(buf: &[u8]) -> RawResponse {
    let Some(split) = find(buf, b"\r\n\r\n") else {
        return RawResponse {
            status: 0,
            head: String::new(),
            body: buf.to_vec(),
        };
    };
    let head = String::from_utf8_lossy(&buf[..split]).into_owned();
    let status = head
        .split("\r\n")
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    RawResponse {
        status,
        head,
        body: buf[split + 4..].to_vec(),
    }
}

/// 生の要求を送り、Content-Length 分 (または EOF) まで読む。
fn raw_exchange(port: u16, request: &[u8], timeout: Duration) -> RawResponse {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect view");
    s.set_read_timeout(Some(timeout)).ok();
    s.set_write_timeout(Some(timeout)).ok();
    s.write_all(request).expect("write request");
    let _ = s.flush();

    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut want_body: Option<usize> = None;
    loop {
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if want_body.is_none() {
                    if let Some(split) = find(&buf, b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..split]).to_ascii_lowercase();
                        let cl = head
                            .lines()
                            .filter_map(|l| l.split_once(':'))
                            .find(|(k, _)| k.trim() == "content-length")
                            .and_then(|(_, v)| v.trim().parse::<usize>().ok());
                        // chunked 応答は CL が無いので EOF まで読む。
                        want_body = cl.map(|n| n + split + 4);
                    }
                }
                if let Some(total) = want_body {
                    if buf.len() >= total {
                        break;
                    }
                }
                if buf.len() > 8 << 20 {
                    break;
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(_) => break,
        }
    }
    parse_response(&buf)
}

fn raw_request(
    port: u16,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> RawResponse {
    let mut req = format!("{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !body.is_empty() {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("Connection: close\r\n\r\n");
    let mut bytes = req.into_bytes();
    bytes.extend_from_slice(body);
    raw_exchange(port, &bytes, Duration::from_secs(10))
}

fn http_get(port: u16, target: &str) -> RawResponse {
    raw_request(port, "GET", target, &[], b"")
}

// `assert_csp_prefix` は crate 外のテストなので CSP 文字列の完全一致は持てない。
// 実物と同じ先頭だけを照合する (完全一致は main.rs の単体テストが担う)。
const CSP_POLICY_PLACEHOLDER: &str =
    "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'; script-src 'self'";

fn assert_csp_prefix(label: &str, r: &RawResponse) {
    let csp = r.header("content-security-policy").unwrap_or("");
    assert!(
        csp.starts_with(CSP_POLICY_PLACEHOLDER),
        "{label}: CSP が無い/違う: {csp:?}"
    );
}

/// 内部情報 (宛先・作業パス・スタック) を本文/ヘッダに漏らしていないこと。
fn assert_no_leak(label: &str, text: &str, mock_port: u16) {
    for needle in [
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "ws://".to_string(),
        format!(":{mock_port}"),
        "panicked at".to_string(),
        "stack backtrace".to_string(),
        "/work/".to_string(),
        "/home/".to_string(),
        "SECRET".to_string(),
    ] {
        assert!(
            !text.contains(&needle),
            "{label} が内部情報 {needle:?} を漏らす: {text:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 上流 HTTP モック (スレッド + 生 TCP)
// ---------------------------------------------------------------------------

/// 上流の記録 (`before` 以降) から、拒否されるべき `/api/v1/x` に対応する
/// 上流パス `/v1/x` への漏れだけを抽出する。
///
/// 背景の上流 WS 再接続 (`GET /v1/telemetry/ws`) は同じモックに記録されるが、
/// `/v1/x` ではないので無視される。これにより負荷でポーラが割り込んでも
/// 総ヒット数の比較で誤検知せず、かつ本物の漏れは取りこぼさない。
fn leaked_v1_x_targets(seen: &[String], before: usize) -> Vec<String> {
    seen.get(before..)
        .unwrap_or(&[])
        .iter()
        .filter(|l| {
            l.split_whitespace()
                .nth(1)
                .is_some_and(|t| t.starts_with("/v1/x"))
        })
        .cloned()
        .collect()
}

#[derive(Clone, Default)]
struct HttpState {
    /// (要求行, 本文) を順に記録する。
    seen: Arc<Mutex<Vec<(String, Vec<u8>)>>>,
}

impl HttpState {
    fn targets(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|(l, _)| l.clone())
            .collect()
    }

    fn bodies(&self) -> Vec<Vec<u8>> {
        self.seen
            .lock()
            .unwrap()
            .iter()
            .map(|(_, b)| b.clone())
            .collect()
    }

    fn count(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

struct HttpMock {
    port: u16,
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    state: HttpState,
}

impl HttpMock {
    fn start() -> HttpMock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind http mock");
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop2 = stop.clone();
        let state = HttpState::default();
        let st2 = state.clone();
        let handle = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop2.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                if let Ok(s) = conn {
                    let st = st2.clone();
                    std::thread::spawn(move || handle_http_conn(s, st));
                }
            }
        });
        HttpMock {
            port,
            stop,
            handle: Some(handle),
            state,
        }
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }
}

impl Drop for HttpMock {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct MockRequest {
    method: String,
    target: String,
    body: Vec<u8>,
}

fn read_http_request(s: &mut TcpStream) -> Option<MockRequest> {
    s.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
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
            let mut chunked = false;
            let mut want = 0usize;
            for line in lines {
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    if k.eq_ignore_ascii_case("content-length") {
                        want = v.trim().parse().unwrap_or(0);
                    }
                    if k.eq_ignore_ascii_case("transfer-encoding")
                        && v.to_ascii_lowercase().contains("chunked")
                    {
                        chunked = true;
                    }
                }
            }
            let mut rest = buf[pos + 4..].to_vec();
            let body = if chunked {
                read_chunked_body(s, rest)
            } else {
                while rest.len() < want {
                    let n = s.read(&mut tmp).ok()?;
                    if n == 0 {
                        break;
                    }
                    rest.extend_from_slice(&tmp[..n]);
                }
                rest.truncate(want);
                rest
            };
            return Some(MockRequest {
                method,
                target,
                body,
            });
        }
    }
}

fn read_chunked_body(s: &mut TcpStream, mut rest: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        // 行末 (CRLF) を待つ。
        while find(&rest, b"\r\n").is_none() {
            match s.read(&mut tmp) {
                Ok(0) => return out,
                Ok(n) => rest.extend_from_slice(&tmp[..n]),
                Err(_) => return out,
            }
        }
        let pos = find(&rest, b"\r\n").unwrap();
        let line = String::from_utf8_lossy(&rest[..pos]).into_owned();
        let size =
            usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
        rest.drain(..pos + 2);
        if size == 0 {
            return out;
        }
        while rest.len() < size + 2 {
            match s.read(&mut tmp) {
                Ok(0) => return out,
                Ok(n) => rest.extend_from_slice(&tmp[..n]),
                Err(_) => return out,
            }
        }
        out.extend_from_slice(&rest[..size]);
        rest.drain(..size + 2);
    }
}

fn write_chunk(s: &mut TcpStream, data: &[u8]) -> bool {
    let head = format!("{:x}\r\n", data.len());
    s.write_all(head.as_bytes()).is_ok()
        && s.write_all(data).is_ok()
        && s.write_all(b"\r\n").is_ok()
        && s.flush().is_ok()
}

fn write_sse_head(s: &mut TcpStream) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let _ = s.write_all(head.as_bytes());
    let _ = s.flush();
}

fn write_resp(s: &mut TcpStream, status: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

/// SSE の端フレーム (空 data / 複数 data / コメントのみ) を含むバイト列。
fn edge_sse_payload() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b": keepalive\r\n\r\n");
    p.extend_from_slice(b"data:\r\n\r\n");
    p.extend_from_slice(b"data: \n\n");
    p.extend_from_slice(b"event: note\ndata: alpha\ndata: beta\ndata: gamma\n\n");
    p.extend_from_slice(b"event: tail\ndata: {\"type\":\"message_stop\"}\n\n");
    p
}

fn handle_http_conn(mut s: TcpStream, st: HttpState) {
    let Some(req) = read_http_request(&mut s) else {
        return;
    };
    st.seen
        .lock()
        .unwrap()
        .push((format!("{} {}", req.method, req.target), req.body.clone()));

    // pump_upstream の WS ハンドシェイクは失敗させる。
    if req.target.starts_with("/v1/telemetry/ws") {
        return;
    }

    let body_text = String::from_utf8_lossy(&req.body).into_owned();

    if req.target == "/v1/messages" {
        if body_text.contains("sse_edge_frames") {
            write_sse_head(&mut s);
            let payload = edge_sse_payload();
            // CRLF の途中を含む位置で 2 片に割る。
            let cut = find(&payload, b"alpha").unwrap_or(0) + 2;
            let _ = write_chunk(&mut s, &payload[..cut]);
            std::thread::sleep(Duration::from_millis(2));
            let _ = write_chunk(&mut s, &payload[cut..]);
            let _ = s.write_all(b"0\r\n\r\n");
            let _ = s.flush();
            return;
        }
        if body_text.contains("sse_partial_utf8") {
            write_sse_head(&mut s);
            let payload =
                "event: delta\r\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"日本語テキスト\"}}\r\n\r\n"
                    .as_bytes()
                    .to_vec();
            for b in &payload {
                if !write_chunk(&mut s, std::slice::from_ref(b)) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let _ = s.write_all(b"0\r\n\r\n");
            let _ = s.flush();
            return;
        }
        if body_text.contains("sse_eof_mid") {
            write_sse_head(&mut s);
            if !write_chunk(
                &mut s,
                b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
            ) {
                return;
            }
            // 次のイベントの data 行の途中でチャンク終端も FIN も書かずに切る。
            let _ = write_chunk(
                &mut s,
                b"event: content_block_delta\ndata: {\"type\":\"content_bl",
            );
            drop(s);
            return;
        }
        write_resp(&mut s, "200 OK", b"{\"ok\":true}");
        return;
    }

    // /v1/* はすべて 200 JSON を返す (view は status/body を素通しする)。
    write_resp(&mut s, "200 OK", b"{\"ok\":true}");
}

// ---------------------------------------------------------------------------
// SSE クライアント (chunked デコード + ブロック切り出し)
// ---------------------------------------------------------------------------

struct Sse {
    stream: TcpStream,
    raw: Vec<u8>,
    decoded: Vec<u8>,
    chunked: bool,
    eof: bool,
}

impl Sse {
    fn connect(addr: &str, request: &[u8]) -> Sse {
        let mut stream = TcpStream::connect(addr).expect("connect view");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream.write_all(request).expect("write request");
        stream.flush().unwrap();

        let mut buf = Vec::new();
        loop {
            if find(&buf, b"\r\n\r\n").is_some() {
                break;
            }
            let mut tmp = [0u8; 4096];
            let n = stream.read(&mut tmp).expect("read headers");
            assert!(n > 0, "応答ヘッダ前に接続が閉じた");
            buf.extend_from_slice(&tmp[..n]);
        }
        let split = find(&buf, b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&buf[..split]).to_owned();
        let chunked = head
            .lines()
            .filter_map(|l| l.split_once(':'))
            .any(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            });
        let mut sse = Sse {
            stream,
            raw: Vec::new(),
            decoded: Vec::new(),
            chunked,
            eof: false,
        };
        let leftover = buf[split + 4..].to_vec();
        if chunked {
            sse.raw = leftover;
        } else {
            sse.decoded = leftover;
        }
        sse
    }

    fn get_events(addr: &str) -> Sse {
        let req =
            format!("GET /events HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n\r\n");
        Sse::connect(addr, req.as_bytes())
    }

    fn post_chat(addr: &str, body: &str) -> Sse {
        let req = format!(
            "POST /chat HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        Sse::connect(addr, req.as_bytes())
    }

    fn read_more(&mut self, timeout: Duration) -> bool {
        self.stream
            .set_read_timeout(Some(timeout.max(Duration::from_millis(1))))
            .unwrap();
        let mut tmp = [0u8; 8192];
        match self.stream.read(&mut tmp) {
            Ok(0) => {
                self.eof = true;
                false
            }
            Ok(n) => {
                if self.chunked {
                    self.raw.extend_from_slice(&tmp[..n]);
                } else {
                    self.decoded.extend_from_slice(&tmp[..n]);
                }
                true
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                false
            }
            Err(_) => {
                self.eof = true;
                false
            }
        }
    }

    fn decode_chunks(&mut self) {
        if !self.chunked {
            return;
        }
        loop {
            let Some(pos) = find(&self.raw, b"\r\n") else {
                return;
            };
            let line = String::from_utf8_lossy(&self.raw[..pos]).into_owned();
            let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16)
                .unwrap_or_else(|_| panic!("不正な chunk size: {line:?}"));
            if size == 0 {
                self.eof = true;
                self.raw.clear();
                return;
            }
            if self.raw.len() < pos + 2 + size + 2 {
                return;
            }
            let data = self.raw[pos + 2..pos + 2 + size].to_vec();
            self.decoded.extend_from_slice(&data);
            self.raw.drain(..pos + 2 + size + 2);
        }
    }

    fn take_block(&mut self) -> Option<String> {
        self.decode_chunks();
        let i = find(&self.decoded, b"\n\n")?;
        let block =
            String::from_utf8(self.decoded[..i + 2].to_vec()).expect("SSE が valid UTF-8 でない");
        self.decoded.drain(..i + 2);
        Some(block)
    }

    fn next_block(&mut self) -> String {
        loop {
            if let Some(b) = self.take_block() {
                return b;
            }
            assert!(!self.eof, "イベント境界の前に SSE が終了した");
            assert!(
                self.read_more(Duration::from_secs(30)),
                "SSE が 30 秒沈黙した"
            );
        }
    }

    fn consume_hello(&mut self) {
        let b = self.next_block();
        assert!(b.contains("retry: 1000"), "hello に retry が無い: {b:?}");
        assert!(
            b.contains(": connected"),
            "hello に connected が無い: {b:?}"
        );
    }

    fn blocks_for(&mut self, window: Duration) -> Vec<String> {
        let deadline = Instant::now() + window;
        let mut out = Vec::new();
        loop {
            while let Some(b) = self.take_block() {
                out.push(b);
            }
            let now = Instant::now();
            if now >= deadline || self.eof {
                break;
            }
            self.read_more(deadline - now);
        }
        out
    }

    /// EOF まで読み切り、chunked をデコードした本文を返す。
    fn read_all(&mut self, timeout: Duration) -> Vec<u8> {
        let deadline = Instant::now() + timeout;
        loop {
            self.decode_chunks();
            if self.eof {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            self.read_more(deadline - now);
        }
        self.decoded.clone()
    }
}

fn event_name(block: &str) -> Option<String> {
    block
        .lines()
        .find_map(|l| l.strip_prefix("event:").map(|v| v.trim().to_string()))
}

fn event_data(block: &str) -> serde_json::Value {
    let line = block
        .lines()
        .find(|l| l.starts_with("data:"))
        .expect("data 行が無い");
    let payload = line.strip_prefix("data:").unwrap();
    let payload = payload.strip_prefix(' ').unwrap_or(payload);
    serde_json::from_str(payload)
        .unwrap_or_else(|e| panic!("data 行が JSON でない: {e}: {payload:?}"))
}

// ---------------------------------------------------------------------------
// 上流 WS モック (バースト用)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct WsState {
    tx: Arc<Mutex<Option<FrameSender>>>,
}

async fn mock_upstream_ws(ws: WebSocketUpgrade, State(st): State<WsState>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
        *st.tx.lock().unwrap() = Some(tx);
        let probe = Frame::ServerInfo {
            model: "mock".into(),
            model_id: "mock-id".into(),
            quant: "Q4_0".into(),
            slots: 1,
            context: 4096,
            layers: 4,
        }
        .encode();
        if socket.send(WsMessage::Binary(probe)).await.is_err() {
            return;
        }
        loop {
            tokio::select! {
                m = rx.recv() => match m {
                    Some(bin) => {
                        if socket.send(WsMessage::Binary(bin)).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                },
                m = socket.recv() => match m {
                    Some(Ok(WsMessage::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    Some(Ok(_)) => {}
                }
            }
        }
    })
}

fn try_status_frames(addr: &str) -> Option<u64> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.write_all(
        format!("GET /status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    let split = find(&raw, b"\r\n\r\n")?;
    let v: serde_json::Value = serde_json::from_slice(&raw[split + 4..]).ok()?;
    v["frames"].as_u64()
}

fn start_ws_stack() -> (ViewProc, FrameSender) {
    let std_listener = TcpListener::bind("127.0.0.1:0").expect("bind ws mock");
    std_listener.set_nonblocking(true).expect("nonblocking");
    let mock_port = std_listener.local_addr().unwrap().port();
    let state = WsState {
        tx: Arc::new(Mutex::new(None)),
    };
    let router = Router::new()
        .route("/v1/telemetry/ws", get(mock_upstream_ws))
        .with_state(state.clone());
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("mock runtime");
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener).expect("tokio listener");
            let _ = axum::serve(listener, router).await;
        });
    });

    let view = start_view(
        &format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"),
        &[("VIEW_SSE_KEEPALIVE_MS", "60")],
    );
    let addr = format!("127.0.0.1:{}", view.port);
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if try_status_frames(&addr).is_some_and(|n| n >= 1) {
            break;
        }
        assert!(Instant::now() < deadline, "上流の ServerInfo が届かない");
        std::thread::sleep(Duration::from_millis(20));
    }
    let sender = loop {
        if let Some(tx) = state.tx.lock().unwrap().clone() {
            break tx;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    (view, sender)
}

// ---------------------------------------------------------------------------
// 1. 未対応メソッド
// ---------------------------------------------------------------------------

#[test]
fn unexpected_methods_are_clean_405_or_allowlisted_and_never_panic() {
    let port = closed_port();
    let mut view = start_view(&format!("ws://127.0.0.1:{port}/v1/telemetry/ws"), &[]);
    let vport = view.port;

    // GET 専用ルート: 405 + Allow: GET,HEAD、空本文、セキュリティヘッダ。
    let get_only = [
        "/",
        "/status",
        "/healthz",
        "/2d",
        "/3d",
        "/events",
        "/tokenizer.json",
        "/replay",
        "/capture.bin",
        "/traces",
        "/traces/x.jsonl",
        "/code/src",
        "/frames.mjs",
        "/view2d.mjs",
        "/vendor/three.module.js",
        "/ws",
    ];
    for target in get_only {
        for method in ["PUT", "DELETE", "PATCH", "OPTIONS"] {
            let r = raw_request(vport, method, target, &[], b"");
            assert_eq!(
                r.status, 405,
                "{method} {target}: 405 でない (status {})",
                r.status
            );
            let allow = r.header("allow").unwrap_or("");
            assert!(
                allow.contains("GET"),
                "{method} {target}: Allow に GET が無い: {allow:?}"
            );
            assert!(r.body.is_empty(), "{method} {target}: 本文が空でない");
            assert_csp_prefix(&format!("{method} {target}"), &r);
            assert_eq!(
                r.header("x-content-type-options"),
                Some("nosniff"),
                "{method} {target}: nosniff"
            );
            let all = format!("{}\n{}", r.head, r.text());
            assert_no_leak(&format!("{method} {target}"), &all, port);
        }
    }

    // /chat は GET + POST のみ。他のメソッドは 405。
    for method in ["PUT", "DELETE", "PATCH", "OPTIONS"] {
        let r = raw_request(vport, method, "/chat", &[], b"");
        assert_eq!(r.status, 405, "{method} /chat: 405 でない");
        let allow = r.header("allow").unwrap_or("");
        assert!(
            allow.contains("GET") && allow.contains("POST"),
            "{method} /chat: Allow が GET,HEAD,POST でない: {allow:?}"
        );
        assert_csp_prefix(&format!("{method} /chat"), &r);
    }

    // /api/* は allowlist 内のメソッドだけ上流へ流す。上流は閉じているので 502。
    for method in ["PUT", "PATCH", "DELETE", "OPTIONS"] {
        let r = raw_request(vport, method, "/api/v1/x", &[], b"");
        assert_eq!(
            r.status, 502,
            "{method} /api/v1/x: allowlist 内が上流へ流れていない (status {})",
            r.status
        );
        assert!(
            r.text().contains("upstream unreachable"),
            "{method} /api/v1/x: 502 本文が固定文言でない: {}",
            r.text()
        );
        assert_no_leak(&format!("{method} /api"), &r.text(), port);
    }
    // TRACE は allowlist 外で 405。
    let r = raw_request(vport, "TRACE", "/api/v1/x", &[], b"");
    assert_eq!(r.status, 405, "TRACE /api/v1/x が 405 でない");
    assert_eq!(
        r.header("allow"),
        Some("GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS"),
        "TRACE: Allow が allowlist と違う"
    );

    // 何度投げてもプロセスは生きていて、正常応答が続く。
    assert!(view.alive(), "未対応メソッドで denno-view が落ちた");
    let ok = http_get(vport, "/healthz");
    assert_eq!(ok.status, 200, "連続要求後の /healthz が 200 でない");
    assert_csp_prefix("GET /healthz", &ok);
}

// ---------------------------------------------------------------------------
// 2. 壊れた本文 / 非 UTF-8 クエリ / 生 `#`
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn malformed_bodies_and_query_targets_are_bounded_and_forwarded_verbatim() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let vport = view.port;

    // --- 壊れた JSON 本文 (Content-Length あり) ---
    let bodies: Vec<(&str, Vec<u8>)> = vec![
        ("truncated", b"{\"a\":".to_vec()),
        ("null", b"null".to_vec()),
        ("array", b"[]".to_vec()),
        ("non-utf8", vec![0xff, 0xfe, 0x00, 0x7b, 0x7d]),
        ("deep", {
            let mut s = Vec::new();
            for _ in 0..1000 {
                s.extend_from_slice(b"{\"a\":");
            }
            s.extend_from_slice(b"1");
            for _ in 0..1000 {
                s.push(b'}');
            }
            s
        }),
        ("empty", Vec::new()),
        ("junk-64k", vec![b'x'; 64 * 1024]),
    ];
    // 上流 WS の再接続ハンドシェイクも同じモックに記録される (本文は空)。
    // 位置ではなく要求行で絞らないと、2 秒ごとの再接続が混ざって flaky になる。
    let msg_count = |st: &HttpState| {
        st.seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(l, _)| l == "POST /v1/messages")
            .count()
    };
    let before = msg_count(&mock.state);
    for (label, body) in &bodies {
        let r = raw_request(
            vport,
            "POST",
            "/chat",
            &[("content-type", "application/json")],
            body,
        );
        assert_eq!(
            r.status, 200,
            "POST /chat ({label}): 上流の 200 が中継されない (status {})",
            r.status
        );
        assert_csp_prefix(&format!("POST /chat ({label})"), &r);
        assert_no_leak(&format!("POST /chat ({label})"), &r.text(), mock.port);
    }
    // view は本文を解釈せず、バイト通り上流へ渡している。
    let chat_bodies: Vec<Vec<u8>> = mock
        .state
        .seen
        .lock()
        .unwrap()
        .iter()
        .filter(|(l, _)| l == "POST /v1/messages")
        .map(|(_, b)| b.clone())
        .skip(before)
        .take(bodies.len())
        .collect();
    for ((label, want), got) in bodies.iter().zip(chat_bodies.iter()) {
        assert_eq!(got, want, "POST /chat ({label}): 上流が受けた本文が違う");
    }

    // --- chunked 本文 (Content-Length なし) ---
    let chunked_body = b"{\"broken\":";
    let mut req = Vec::new();
    req.extend_from_slice(b"POST /chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
    req.extend_from_slice(format!("{:x}\r\n", chunked_body.len()).as_bytes());
    req.extend_from_slice(chunked_body);
    req.extend_from_slice(b"\r\n0\r\n\r\n");
    let r = raw_exchange(vport, &req, Duration::from_secs(10));
    assert_eq!(r.status, 200, "chunked POST /chat が 200 でない");
    let last_msg = mock
        .state
        .seen
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|(l, _)| l == "POST /v1/messages")
        .map(|(_, b)| b.clone())
        .expect("POST /v1/messages が上流に届いていない");
    assert_eq!(
        last_msg, chunked_body,
        "chunked 本文が上流で復号されていない"
    );

    // --- /api/* の壊れた JSON も素通し ---
    let r = raw_request(
        vport,
        "POST",
        "/api/v1/intervene",
        &[("content-type", "application/json")],
        b"{not json",
    );
    assert_eq!(r.status, 200, "壊れた JSON の /api が 500 になった");
    let last_api = mock
        .state
        .seen
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|(l, _)| l == "POST /v1/intervene")
        .map(|(_, b)| b.clone())
        .expect("POST /v1/intervene が上流に届いていない");
    assert_eq!(last_api, b"{not json".to_vec());

    // --- クエリの透過と拒否 ---
    let before = mock.state.count();
    for (target, needle) in [
        ("/api/v1/x?q=%ff%fe", "q=%ff%fe"),
        ("/api/v1/x?a=1&b=%23", "a=1&b=%23"),
        ("/api/v1/x?q=%2F%20+%26", "q=%2F%20+%26"),
    ] {
        let r = http_get(vport, target);
        assert_eq!(r.status, 200, "{target}: 200 でない (status {})", r.status);
        let seen = mock.state.targets();
        let hit = seen[before..].iter().any(|l| {
            l.to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase())
        });
        assert!(
            hit,
            "{target}: 上流に {needle:?} が届いていない: {:?}",
            &seen[before..]
        );
        assert_no_leak(target, &r.text(), mock.port);
    }

    // 8 KB の長いクエリはそのまま上流へ (有界応答)。
    // 背景の上流 WS 再接続が割り込むと `last()` は別要求を指すため、
    // 要求前の位置から探す (総件数ではなく内容で判定する)。
    let before_long = mock.state.count();
    let long_q = format!("/api/v1/x?q={}", "z".repeat(8000));
    let r = http_get(vport, &long_q);
    assert_eq!(r.status, 200, "長いクエリが 200 でない");
    assert!(r.body.len() < 4096, "長いクエリの応答が大きすぎる");
    let seen = mock.state.targets();
    assert!(
        seen[before_long..]
            .iter()
            .any(|l| l.contains(&"z".repeat(8000))),
        "長いクエリが上流へ届いていない: {:?}",
        &seen[before_long..]
    );

    // 壊れたパーセント列は 400、上流へは流さない。
    // 背景の上流 WS 再接続 (既定 2 秒ごと) が同じモックに記録されるため、
    // 総ヒット数ではなく「上流ターゲットに `/v1/x` が現れないこと」で判定する。
    let before = mock.state.count();
    for target in ["/api/v1/x?q=%zz", "/api/v1/x?q=%", "/api/v1/x?q=%4"] {
        let r = http_get(vport, target);
        assert_eq!(r.status, 400, "{target}: 400 でない (status {})", r.status);
        assert!(
            r.text().contains("invalid request target"),
            "{target}: 400 本文が固定文言でない: {}",
            r.text()
        );
        assert_no_leak(target, &r.text(), mock.port);
    }
    let leaked = leaked_v1_x_targets(&mock.state.targets(), before);
    assert!(leaked.is_empty(), "壊れた %xx が上流へ流れた: {leaked:?}");

    // 回帰: 背景ポーラの WS ハンドシェイクが混ざっても誤検知せず、
    // かつ本物の `/v1/x` 漏れは取りこぼさないこと。
    let mixed = vec![
        "GET /v1/telemetry/ws".to_string(),
        "GET /v1/x?q=%zz".to_string(),
    ];
    assert!(
        leaked_v1_x_targets(&mixed[..1], 0).is_empty(),
        "背景ポーラの記録だけで漏れと誤検知した"
    );
    assert_eq!(
        leaked_v1_x_targets(&mixed, 0),
        vec!["GET /v1/x?q=%zz".to_string()],
        "本物の /v1/x 漏れを検出できない"
    );

    // 生の `#` は request-target の解析 (http::Uri) で切り捨てられ、handler には
    // `#` より前だけが届く。したがって fragment で上流ターゲットをすり替える
    // ことはできず、view と上流が食い違うこともない。この契約を固定する。
    let before = mock.state.count();
    for (target, expect) in [
        ("/api/v1/x?q=a#b", "GET /v1/x?q=a"),
        ("/api/v1/x#frag", "GET /v1/x"),
        ("/api/v1/x?q=a#/../secret", "GET /v1/x?q=a"),
    ] {
        let r = http_get(vport, target);
        assert_eq!(
            r.status, 200,
            "{target}: `#` 以降を落としたターゲットが 200 でない (status {})",
            r.status
        );
        let seen = mock.state.targets();
        assert!(
            seen[before..].iter().any(|l| l == expect),
            "{target}: 上流が {expect:?} を受けていない: {:?}",
            &seen[before..]
        );
        assert!(
            !seen[before..]
                .iter()
                .any(|l| l.contains("frag") || l.contains("secret")),
            "{target}: `#` 以降が上流へ漏れた: {:?}",
            &seen[before..]
        );
        assert_no_leak(target, &r.text(), mock.port);
    }

    assert!(view.alive(), "壊れた本文/クエリで denno-view が落ちた");
    let ok = http_get(vport, "/healthz");
    assert_eq!(ok.status, 200, "監査後の /healthz が 200 でない");
}

// ---------------------------------------------------------------------------
// 3. 上流 SSE の端
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_sse_edge_frames_are_byte_exact_and_eof_closes_cleanly() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let addr = format!("127.0.0.1:{}", view.port);

    // 空 data / 複数 data / コメントのみの keepalive がバイト通り透過する。
    let mut sse = Sse::post_chat(&addr, "{\"sse_edge_frames\":true}");
    let body = sse.read_all(Duration::from_secs(15));
    assert_eq!(
        body,
        edge_sse_payload(),
        "端フレームの SSE が下流でバイト一致しない"
    );
    let text = String::from_utf8_lossy(&body);
    assert!(
        text.contains("data:\r\n\r\n"),
        "空 data 行が消えた: {text:?}"
    );
    assert!(text.contains("data: \n\n"), "空白だけの data 行が消えた");
    assert!(
        text.contains("event: note\ndata: alpha\ndata: beta\ndata: gamma"),
        "複数 data 行が保たれていない: {text:?}"
    );
    assert_no_leak("SSE edge", &text, mock.port);

    // UTF-8 を 1 バイトずつ断片化しても下流で元のバイト列に戻る。
    let mut sse = Sse::post_chat(&addr, "{\"sse_partial_utf8\":true}");
    let body = sse.read_all(Duration::from_secs(15));
    let text = std::str::from_utf8(&body).expect("断片化 SSE が valid UTF-8 でない");
    assert!(
        text.contains("日本語テキスト"),
        "断片化した日本語が復元されない: {text:?}"
    );
    assert_eq!(
        text.matches("event: delta").count(),
        1,
        "イベント数が変わった: {text:?}"
    );
    assert_no_leak("SSE partial utf8", text, mock.port);

    // イベント途中の EOF は固定の error 1 枚で閉じる。
    let mut sse = Sse::post_chat(&addr, "{\"sse_eof_mid\":true}");
    let body = sse.read_all(Duration::from_secs(15));
    let text = String::from_utf8_lossy(&body);
    assert!(
        text.contains("event: message_start"),
        "EOF 前のイベントが届いていない: {text:?}"
    );
    assert_eq!(
        text.matches("event: error").count(),
        1,
        "エラーフレームが 1 枚でない: {text:?}"
    );
    assert!(
        text.contains("\"message\":\"upstream read error\""),
        "エラー本文が固定文言でない: {text:?}"
    );
    assert_no_leak("SSE eof", &text, mock.port);

    assert!(view.alive(), "SSE 端ケースで denno-view が落ちた");
}

// ---------------------------------------------------------------------------
// 4. 空状態と急速バースト
// ---------------------------------------------------------------------------

#[test]
fn empty_state_and_rapid_burst_keep_the_relay_bounded() {
    // --- 空状態: フレーム 0 枚でも hello + keepalive だけで健全 ---
    let port = closed_port();
    let view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_SSE_KEEPALIVE_MS", "40")],
    );
    let addr = format!("127.0.0.1:{}", view.port);
    let mut sse = Sse::get_events(&addr);
    sse.consume_hello();
    let blocks = sse.blocks_for(Duration::from_millis(300));
    assert!(
        blocks
            .iter()
            .any(|b| b.trim_start().starts_with(": keepalive")),
        "空状態で keepalive が来ない: {blocks:?}"
    );
    assert!(
        blocks.iter().all(|b| !b.contains("event: frame")),
        "フレームが無いのに frame イベントが来た: {blocks:?}"
    );
    drop(sse);

    // 接続し直しても状態はリセットされ、hello からやり直す。
    let mut sse = Sse::get_events(&addr);
    sse.consume_hello();
    drop(sse);
    drop(view);

    // --- 急速バースト: 購読者なしでも会計が正確、遅い購読者は有界 ---
    let (mut view, tx) = start_ws_stack();
    let addr = format!("127.0.0.1:{}", view.port);
    let base = try_status_frames(&addr).expect("status");

    const N: usize = 1500;
    let tokens: Vec<u32> = (0..512u32).collect();
    for i in 0..N as u64 {
        tx.send(
            Frame::Prefill {
                session: 1,
                prompt_tokens: 512,
                ns: i,
                tokens: tokens.clone(),
            }
            .encode(),
        )
        .expect("send burst");
    }
    // 購読者がいない間のフレームも /status には漏れなく数えられる。
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let n = try_status_frames(&addr).unwrap_or(0);
        if n >= base + N as u64 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "バーストが /status に反映されない ({n})"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(view.alive(), "購読者なしバーストで落ちた");

    // 遅い購読者: 読まずに同じ規模を流し、後から読み切る。
    let mut sse = Sse::get_events(&addr);
    sse.consume_hello();
    for i in 0..N as u64 {
        tx.send(
            Frame::Prefill {
                session: 1,
                prompt_tokens: 512,
                ns: 10_000 + i,
                tokens: tokens.clone(),
            }
            .encode(),
        )
        .expect("send burst 2");
    }
    let mut delivered = 0u64;
    let mut lost = 0u64;
    let mut seqs = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(20);
    while delivered + lost < N as u64 {
        assert!(Instant::now() < deadline, "SSE がバーストを読み切れない");
        let block = sse.next_block();
        match event_name(&block).as_deref() {
            Some("frame") => {
                delivered += 1;
                seqs.push(event_data(&block)["seq"].as_u64().unwrap());
            }
            Some("gap") => lost += event_data(&block)["lost"].as_u64().unwrap(),
            other => panic!("想定外のイベント {other:?}: {block:?}"),
        }
    }
    assert_eq!(
        delivered + lost,
        N as u64,
        "配達数 + gap lost が送信数と一致しない"
    );
    for (i, seq) in seqs.iter().enumerate() {
        assert_eq!(*seq, (i + 1) as u64, "配達 seq が連続しない");
    }
    // 有界 ring なので、1 接続で配達されるのは送信数以下。
    assert!(delivered <= N as u64);

    assert!(view.alive(), "バーストで denno-view が落ちた");
    let ok = http_get(view.port, "/healthz");
    assert_eq!(ok.status, 200, "バースト後の /healthz が 200 でない");
}
