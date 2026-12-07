//! task 4864: denno-view の **プロキシ / リプレイ・キャプチャ配信 / トレース取得 /
//! SSE・WS 切断処理** を敵対的 CPU 入力で監査する。
//!
//! denno-view はバイナリ crate なので、既存の監査テスト群と同じく本物のバイナリを
//! 127.0.0.1 の ephemeral ポートで起動し、生の HTTP/1.1 / WebSocket を喋って
//! status / ヘッダ / 本文をそのまま見る。上流はすべて 127.0.0.1 のモックで、
//! 外部ネットワーク・GPU は使わない。
//!
//! 見ているもの:
//!   1. `/traces/<name>` のパストラバーサル (`..` / `%2e%2e` / バックスラッシュ /
//!      NUL / 空名 / 非 `.jsonl` / ディレクトリ外シンボリックリンク)。canary を
//!      1 バイトも返さず 400/404 に落ち、サーバーは生き続ける
//!   2. `/replay` / `/capture.bin` のレコード列: 切り詰め `[u32 len][bytes]`、
//!      `u32::MAX` 長ヘッダ、空ファイルを **バイト透過** で返し、ヘッダ値で
//!      サーバー側が確保しない。存在しないパスは 404、通常ファイル以外
//!      (ディレクトリ / FIFO) と上限超は読まずに 404/413 (OOM / ハング防止)
//!   3. `/api/*` と `/chat` のプロキシ: `VIEW_PROXY_MAX_BODY` 超過は 413、
//!      `VIEW_API_TIMEOUT_MS` 超過は 504、上流 5xx は本文を保ったまま
//!      hop-by-hop / Set-Cookie / 内部ヘッダを落とし、接続拒否は内部情報の無い
//!      502 JSON にする。要求側も content-type 以外を上流へ流さない
//!   4. `/events` の keepalive が設定間隔で出て、切断後も本体が生きる
//!   5. `/ws` の不正フレーム (未マスク / 不正 UTF-8) と遅いクライアントの切断で
//!      panic / タスク残留が起きず、新しい接続が普通にフレームを受け取れる

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use denno_telemetry::Frame;

// ---------------------------------------------------------------------------
// 生 HTTP クライアント
// ---------------------------------------------------------------------------

/// 生の HTTP 応答。ヘッダ名は小文字、値は trim 済み。
struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    /// ヘッダ終端より後ろの生バイト列 (chunked のフレーミング込み)。
    body: Vec<u8>,
}

impl Resp {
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

fn parse(raw: &[u8]) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Resp {
        status,
        headers,
        body,
    })
}

/// 1 往復。`extra` は追加の要求ヘッダ。Content-Length は自動で付ける。
fn request(addr: &str, method: &str, target: &str, extra: &[(&str, &str)], body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra {
        let lower = k.to_ascii_lowercase();
        if lower == "content-length" || lower == "host" || lower == "transfer-encoding" {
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
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

/// `Transfer-Encoding: chunked` で本文を送る (Content-Length 無し)。
fn chunked_request(addr: &str, method: &str, target: &str, body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let head = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\n\
         Content-Type: application/json\r\nConnection: close\r\n\r\n"
    );
    s.write_all(head.as_bytes()).expect("write chunked head");
    // 途中で切らずに 2 チャンクで送り切る。
    let mid = body.len() / 2;
    for part in [&body[..mid], &body[mid..]] {
        if part.is_empty() {
            continue;
        }
        s.write_all(format!("{:x}\r\n", part.len()).as_bytes())
            .unwrap();
        s.write_all(part).unwrap();
        s.write_all(b"\r\n").unwrap();
    }
    s.write_all(b"0\r\n\r\n").unwrap();
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

fn try_probe(addr: &str) -> Option<Resp> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(&raw)
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

// ---------------------------------------------------------------------------
// 一時ディレクトリ
// ---------------------------------------------------------------------------

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "denno-view-4864-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create scratch dir");
        Scratch { root }
    }

    fn traces(&self) -> PathBuf {
        let p = self.root.join("traces");
        std::fs::create_dir_all(&p).expect("create trace dir");
        p
    }

    fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write scratch file");
        p
    }

    fn path(&self, rel: &str) -> String {
        self.root.join(rel).to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

// ---------------------------------------------------------------------------
// denno-view 子プロセス
// ---------------------------------------------------------------------------

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn get(&self, target: &str) -> Resp {
        request(&self.addr(), "GET", target, &[], b"")
    }

    fn post(&self, target: &str, body: &[u8]) -> Resp {
        request(
            &self.addr(),
            "POST",
            target,
            &[("Content-Type", "application/json")],
            body,
        )
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_view(upstream: &str, envs: &[(&str, String)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view", "denno-view binary path"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", upstream)
            .env("VIEW_UPSTREAM_RECONNECT_MS", "50")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("spawn denno-view binary");
        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break;
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 {
                    return View { child, port };
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve /healthz on any candidate port");
}

// ---------------------------------------------------------------------------
// 共通アサーション
// ---------------------------------------------------------------------------

fn assert_security_headers(r: &Resp, ctx: &str) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{ctx}: CSP ヘッダが無い"));
    assert!(
        csp.contains("default-src 'self'") && csp.contains("frame-ancestors 'none'"),
        "{ctx}: CSP が契約と違う: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{ctx}: nosniff が無い"
    );
}

fn assert_no_internal_leak(r: &Resp, ctx: &str, upstream_port: u16) {
    let all = format!("{:?}{}", r.headers, r.text());
    for needle in [
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "https://".to_string(),
        "ws://".to_string(),
        format!(":{upstream_port}"),
        "panicked at".to_string(),
        "RUST_BACKTRACE".to_string(),
        "os error".to_string(),
        "Connection refused".to_string(),
        "connection refused".to_string(),
    ] {
        assert!(
            !all.contains(&needle),
            "{ctx}: 内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. /traces のパストラバーサル
// ---------------------------------------------------------------------------

#[test]
fn traces_traversal_and_symlink_escape_are_rejected() {
    let scratch = Scratch::new("traces");
    let traces = scratch.traces();
    let sentinel = b"CANARY-4864-DO-NOT-SERVE";
    scratch.write("traces/ok.jsonl", b"{\"kind\":\"Step\"}\n");
    scratch.write("traces/notes.txt", b"not a trace\n");
    scratch.write("outside/secret.jsonl", sentinel);
    std::fs::create_dir_all(traces.join("evil.jsonl")).unwrap();
    scratch.write("traces/evil.jsonl/inner.jsonl", b"{}\n");
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        scratch.root.join("outside/secret.jsonl"),
        traces.join("escape.jsonl"),
    )
    .expect("create symlink");

    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );

    let attempts = [
        // 生の `..` とエンコード形
        "/traces/../outside/secret.jsonl",
        "/traces/..%2foutside%2fsecret.jsonl",
        "/traces/%2e%2e%2foutside%2fsecret.jsonl",
        "/traces/%2E%2E%2Foutside%2Fsecret.jsonl",
        "/traces/.%2e/.%2e/outside/secret.jsonl",
        "/traces/%252e%252e%252foutside%252fsecret.jsonl",
        // バックスラッシュ / NUL / 絶対パス / 空名
        "/traces/..%5coutside%5csecret.jsonl",
        "/traces/%2e%2e%5csecret.jsonl",
        "/traces/ok.jsonl%00",
        "/traces/..%00.jsonl",
        "/traces/%2fetc%2fpasswd",
        "/traces//etc/passwd",
        "/traces/",
        // 非 jsonl / ディレクトリ / シンボリックリンク
        "/traces/notes.txt",
        "/traces/evil.jsonl",
        "/traces/evil.jsonl/inner.jsonl",
        "/traces/escape.jsonl",
    ];
    for target in attempts {
        let r = view.get(target);
        assert!(
            r.status == 400 || r.status == 404,
            "{target}: 400/404 で拒否する (実際: {})",
            r.status
        );
        assert!(
            !r.body.windows(sentinel.len()).any(|w| w == sentinel),
            "{target}: canary が返った"
        );
        assert_security_headers(&r, target);
        assert!(
            !r.text().contains("panicked at"),
            "{target}: panic を漏らした"
        );
    }

    // 正当な名前は依然として 200 で、内容はバイト一致。
    let r = view.get("/traces/ok.jsonl");
    assert_eq!(r.status, 200, "正当な名前は配信する: {:?}", r.text());
    assert_eq!(r.body, b"{\"kind\":\"Step\"}\n");

    let mut view = view;
    assert!(view.alive(), "トラバーサル試行で denno-view が落ちた");
    assert_eq!(view.get("/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 2. /replay & /capture.bin のレコード列
// ---------------------------------------------------------------------------

/// `[u32 len][bytes]` の切り詰めレコード。len は 100 だが実体は 5 バイト。
fn truncated_record() -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&100u32.to_le_bytes());
    v.extend_from_slice(b"ABCDE");
    v
}

/// `u32::MAX` の長さヘッダ + 数バイト。ヘッダを信じて確保すると 4 GiB になる。
fn u32_max_record() -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(b"DNTL\x01\x09\x03\x00");
    v.extend_from_slice(&u32::MAX.to_le_bytes());
    v.extend_from_slice(b"\x00\x01\x02\x03");
    v
}

#[test]
fn replay_and_capture_are_byte_transparent_for_hostile_records() {
    let scratch = Scratch::new("records");
    let replay = truncated_record();
    let capture = u32_max_record();
    scratch.write("replay.bin", &replay);
    scratch.write("capture.bin", &capture);

    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[
            ("VIEW_REPLAY", scratch.path("replay.bin")),
            ("VIEW_CAPTURE", scratch.path("capture.bin")),
        ],
    );

    let r = view.get("/replay");
    assert_eq!(r.status, 200, "/replay: {:?}", r.text());
    assert_eq!(r.content_type(), "application/octet-stream");
    assert_eq!(r.body, replay, "/replay はレコードを解釈せずバイト透過");
    assert_security_headers(&r, "/replay");

    let r = view.get("/capture.bin");
    assert_eq!(r.status, 200, "/capture.bin: {:?}", r.text());
    assert_eq!(r.content_type(), "application/octet-stream");
    assert_eq!(r.body, capture, "/capture.bin は u32::MAX でも全バイト透過");
    assert!(
        r.body.len() < 64,
        "u32::MAX ヘッダでサーバーが確保していない (応答 {} バイト)",
        r.body.len()
    );
    assert_security_headers(&r, "/capture.bin");
}

#[test]
fn replay_empty_file_and_missing_capture_are_clean() {
    let scratch = Scratch::new("empty");
    scratch.write("empty.bin", b"");
    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[
            ("VIEW_REPLAY", scratch.path("empty.bin")),
            ("VIEW_CAPTURE", scratch.path("does-not-exist.bin")),
        ],
    );

    let r = view.get("/replay");
    assert_eq!(r.status, 200, "空の記録は 200 + 空本文");
    assert_eq!(r.body.len(), 0);
    assert_eq!(r.header("content-length"), Some("0"));

    let r = view.get("/capture.bin");
    assert_eq!(r.status, 404, "存在しないキャプチャは 404");
    assert!(r.content_type().starts_with("text/plain"));
    assert!(
        r.text().contains("capture read failed"),
        "404 の本文: {:?}",
        r.text()
    );
    let root = scratch.root.display().to_string();
    assert!(
        !r.text().contains(&root),
        "404 が内部パスを漏らす: {:?}",
        r.text()
    );
    assert_security_headers(&r, "/capture.bin (missing)");
}

#[test]
fn replay_and_capture_reject_non_regular_and_oversized_files() {
    let scratch = Scratch::new("guards");
    // 256 MiB + 1 のスパースファイル (ディスクは食わない)。読む前に 413。
    let huge = scratch.root.join("huge.bin");
    let f = std::fs::File::create(&huge).expect("create sparse");
    f.set_len((256u64 << 20) + 1).expect("set_len");
    drop(f);
    // ディレクトリを記録ファイルとして指定 (通常ファイルでない)。
    let dir = scratch.root.join("adir");
    std::fs::create_dir_all(&dir).unwrap();

    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[
            ("VIEW_REPLAY", huge.to_string_lossy().into_owned()),
            ("VIEW_CAPTURE", dir.to_string_lossy().into_owned()),
        ],
    );

    let r = view.get("/replay");
    assert_eq!(r.status, 413, "上限超は 413: {:?}", r.text());
    assert!(
        r.text().contains("256 MiB"),
        "413 が上限を伝えない: {:?}",
        r.text()
    );
    assert!(
        r.body.len() < 1024,
        "413 の本文が大きい ({} バイト)",
        r.body.len()
    );

    let r = view.get("/capture.bin");
    assert_eq!(r.status, 404, "ディレクトリは 404: {:?}", r.text());
    assert!(
        r.text().contains("not a regular file"),
        "404 の本文: {:?}",
        r.text()
    );
}

// ---------------------------------------------------------------------------
// 3. プロキシ (上流 HTTP モック)
// ---------------------------------------------------------------------------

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

fn http_response(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut out = format!("HTTP/1.1 {status}\r\n").into_bytes();
    for (k, v) in headers {
        out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    out.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    out.extend_from_slice(b"Connection: close\r\n\r\n");
    out.extend_from_slice(body);
    out
}

/// 経路で応答を変える上流モック。
struct HttpMock {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl HttpMock {
    fn start() -> HttpMock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let handle = std::thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let seen3 = seen2.clone();
                        std::thread::spawn(move || {
                            let mut s = stream;
                            s.set_read_timeout(Some(Duration::from_secs(5))).ok();
                            let Some(req) = read_request(&mut s) else {
                                return;
                            };
                            // pump_upstream の WS ハンドシェイクは記録しない。
                            if req.target.starts_with("/v1/telemetry/ws") {
                                let _ = s.write_all(&http_response(
                                    "400 Bad Request",
                                    &[("Content-Type", "text/plain")],
                                    b"not a websocket",
                                ));
                                return;
                            }
                            seen3.lock().unwrap().push(req.clone());
                            let resp = match req.target.split('?').next().unwrap_or("") {
                                "/v1/boom" => http_response(
                                    "503 Service Unavailable",
                                    &[
                                        ("Content-Type", "application/json"),
                                        ("Set-Cookie", "session=SECRET-4864"),
                                        ("X-Internal-Host", "internal-4864"),
                                        ("Keep-Alive", "timeout=5"),
                                        ("Upgrade", "h2c"),
                                    ],
                                    b"{\"error\":{\"message\":\"overloaded\",\"type\":\"api_error\"}}",
                                ),
                                "/v1/messages" => http_response(
                                    "503 Service Unavailable",
                                    &[
                                        ("Content-Type", "application/json"),
                                        ("Set-Cookie", "chat=SECRET-4864"),
                                        ("X-Powered-By", "internal-4864"),
                                    ],
                                    b"{\"error\":{\"message\":\"overloaded\",\"type\":\"api_error\"}}",
                                ),
                                _ => http_response(
                                    "200 OK",
                                    &[
                                        ("Content-Type", "application/json"),
                                        ("Set-Cookie", "ok=SECRET-4864"),
                                        ("X-Internal-Host", "internal-4864"),
                                    ],
                                    b"{\"ok\":true}",
                                ),
                            };
                            let _ = s.write_all(&resp);
                            let _ = s.flush();
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        HttpMock {
            port,
            seen,
            stop,
            handle: Some(handle),
        }
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    fn seen_for(&self, path: &str) -> Option<Seen> {
        self.seen()
            .into_iter()
            .find(|s| s.target.split('?').next().unwrap_or("") == path)
    }
}

impl Drop for HttpMock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// 接続だけして応答しない上流 (タイムアウト用)。
struct SlowMock {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SlowMock {
    fn start() -> SlowMock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind slow mock");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handle = std::thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let stop3 = stop2.clone();
                        std::thread::spawn(move || {
                            let mut s = stream;
                            s.set_read_timeout(Some(Duration::from_secs(1))).ok();
                            // 要求は読み切るが応答は書かない。
                            let _ = read_request(&mut s);
                            for _ in 0..3000 {
                                if stop3.load(Ordering::Relaxed) {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(10));
                            }
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        SlowMock {
            port,
            stop,
            handle: Some(handle),
        }
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }
}

impl Drop for SlowMock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn proxy_5xx_passes_body_but_strips_internal_headers() {
    let mock = HttpMock::start();
    let mut view = start_view(
        &mock.upstream(),
        &[("VIEW_API_TIMEOUT_MS", "5000".to_string())],
    );

    // /api: 503 の本文は素通し、Set-Cookie / hop-by-hop / 内部ヘッダは落とす。
    let r = view.get("/api/v1/boom");
    assert_eq!(r.status, 503, "/api 5xx: {:?}", r.text());
    assert_eq!(r.content_type(), "application/json");
    assert_eq!(
        r.body,
        b"{\"error\":{\"message\":\"overloaded\",\"type\":\"api_error\"}}"
    );
    for banned in ["set-cookie", "x-internal-host", "keep-alive", "upgrade"] {
        assert!(
            r.header(banned).is_none(),
            "/api 応答が {banned:?} を中継した: {:?}",
            r.headers
        );
    }
    assert!(!r.text().contains("SECRET-4864"));
    assert_security_headers(&r, "/api 5xx");
    assert_no_internal_leak(&r, "/api 5xx", mock.port);

    // /chat: 上流 SSE 経路でも 5xx の本文を保ち、ヘッダを落とす。
    let r = view.post("/chat", b"{\"model\":\"denno\",\"messages\":[]}");
    assert_eq!(r.status, 503, "/chat 5xx: {:?}", r.text());
    assert_eq!(
        r.dechunk(),
        b"{\"error\":{\"message\":\"overloaded\",\"type\":\"api_error\"}}".to_vec()
    );
    for banned in ["set-cookie", "x-powered-by"] {
        assert!(
            r.header(banned).is_none(),
            "/chat 応答が {banned:?} を中継した: {:?}",
            r.headers
        );
    }
    assert!(!r.text().contains("SECRET-4864"));

    // 正常系も壊れていない。
    let r = view.get("/api/v1/ok");
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"{\"ok\":true}");
    assert!(r.header("set-cookie").is_none());

    assert!(view.alive(), "プロキシ監査で denno-view が落ちた");
}

#[test]
fn proxy_body_limit_rejects_oversize_without_forwarding() {
    let mock = HttpMock::start();
    let view = start_view(
        &mock.upstream(),
        &[
            ("VIEW_API_TIMEOUT_MS", "5000".to_string()),
            ("VIEW_PROXY_MAX_BODY", "256".to_string()),
        ],
    );
    let big = vec![b'x'; 4096];

    // Content-Length で宣言された超過は読まずに 413。
    let r = view.post("/api/v1/big", &big);
    assert_eq!(r.status, 413, "/api 413: {:?}", r.text());
    assert!(
        r.text().contains("request body too large"),
        "413 の本文: {:?}",
        r.text()
    );
    assert!(r.body.len() < 1024, "413 の本文が大きい");
    assert_security_headers(&r, "/api 413");

    let r = view.post("/chat", &big);
    assert_eq!(r.status, 413, "/chat 413: {:?}", r.text());
    assert!(r.text().contains("request body too large"));

    // chunked で宣言無しでも上限で止まる。
    let r = chunked_request(&view.addr(), "POST", "/api/v1/chunked", &big);
    assert_eq!(r.status, 413, "chunked 413: {:?}", r.text());

    // 413 にした要求は上流へ 1 本も流れていない。
    for path in ["/v1/big", "/v1/messages", "/v1/chunked"] {
        assert!(
            mock.seen_for(path).is_none(),
            "413 の要求が上流 {path} へ流れた"
        );
    }
}

#[test]
fn proxy_forwards_only_content_type_upstream() {
    let mock = HttpMock::start();
    let view = start_view(
        &mock.upstream(),
        &[("VIEW_API_TIMEOUT_MS", "5000".to_string())],
    );

    let r = request(
        &view.addr(),
        "POST",
        "/api/v1/echo",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", "Bearer SECRET-4864"),
            ("Cookie", "sid=SECRET-4864"),
            ("Proxy-Authorization", "Basic SECRET-4864"),
            ("TE", "trailers"),
            ("Upgrade", "h2c"),
            ("X-Forwarded-For", "10.9.8.7"),
        ],
        b"{\"a\":1}",
    );
    assert_eq!(r.status, 200, "GET/POST 中継: {:?}", r.text());

    let seen = mock
        .seen_for("/v1/echo")
        .expect("upstream が要求を受けていない");
    assert_eq!(seen.method, "POST");
    assert_eq!(seen.body_len, 7);
    assert_eq!(
        seen.header("content-type"),
        Some("application/json"),
        "content-type が転送されていない: {:?}",
        seen.headers
    );
    for banned in [
        "authorization",
        "cookie",
        "proxy-authorization",
        "te",
        "upgrade",
        "x-forwarded-for",
    ] {
        assert!(
            seen.header(banned).is_none(),
            "上流へ {banned:?} が転送された: {:?}",
            seen.headers
        );
    }
    let dump = format!("{:?}", seen.headers);
    assert!(
        !dump.contains("SECRET-4864"),
        "認証情報が上流へ漏れた: {dump}"
    );
}

#[test]
fn proxy_timeout_maps_to_504_for_api_and_chat() {
    let mock = SlowMock::start();
    let view = start_view(
        &mock.upstream(),
        &[("VIEW_API_TIMEOUT_MS", "300".to_string())],
    );

    let started = Instant::now();
    let r = view.get("/api/v1/slow");
    assert_eq!(r.status, 504, "上流無応答の /api: {:?}", r.text());
    assert!(
        r.text().contains("upstream timeout"),
        "504 の本文: {:?}",
        r.text()
    );
    assert_no_internal_leak(&r, "/api 504", mock.port);
    assert_security_headers(&r, "/api 504");

    let r = view.post("/chat", b"{\"model\":\"denno\",\"messages\":[]}");
    assert_eq!(r.status, 504, "上流無応答の /chat: {:?}", r.text());
    assert!(r.text().contains("upstream timeout"));
    assert_no_internal_leak(&r, "/chat 504", mock.port);

    assert!(
        started.elapsed() < Duration::from_secs(5),
        "タイムアウトが実時間で掛かりすぎた: {:?}",
        started.elapsed()
    );
}

#[test]
fn proxy_connection_refused_is_clean_502() {
    // 閉じたポート (127.0.0.1:1) を上流にする。
    let view = start_view("ws://127.0.0.1:1/v1/telemetry/ws", &[]);

    for (label, r) in [
        ("GET /api", view.get("/api/v1/x")),
        (
            "POST /chat",
            view.post("/chat", b"{\"model\":\"denno\",\"messages\":[]}"),
        ),
    ] {
        assert_eq!(r.status, 502, "{label}: {:?}", r.text());
        let body = r.text();
        assert!(
            body.contains("upstream unreachable"),
            "{label}: 502 の本文: {body}"
        );
        for needle in [
            "127.0.0.1",
            "localhost",
            "http://",
            "os error",
            "connection refused",
            "Connection refused",
        ] {
            assert!(
                !body.contains(needle),
                "{label}: {needle:?} を漏らす: {body}"
            );
        }
        assert_security_headers(&r, label);
    }
}

// ---------------------------------------------------------------------------
// 4. /events の keepalive と切断
// ---------------------------------------------------------------------------

#[test]
fn sse_keepalive_is_emitted_and_disconnect_is_clean() {
    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_SSE_KEEPALIVE_MS", "50".to_string())],
    );

    for _ in 0..4 {
        let mut s = TcpStream::connect(view.addr()).expect("connect /events");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let req = format!(
            "GET /events HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\n\r\n",
            view.addr()
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();

        // hello (`retry: 1000`) と keepalive コメントが来るまで読む。
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            match s.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf);
                    if text.contains("retry: 1000") && text.contains(": keepalive") {
                        break;
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    break
                }
                Err(e) => panic!("SSE read error: {e}"),
            }
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        assert!(text.contains("retry: 1000"), "SSE hello が無い: {text:?}");
        assert!(
            text.contains(": keepalive"),
            "keepalive が設定間隔で来ない: {text:?}"
        );
        assert!(
            !text.contains("panicked at"),
            "SSE に panic が漏れた: {text:?}"
        );
        // 途中で切る (切断時の後始末はサーバー側)。
        drop(s);
    }

    let mut view = view;
    assert!(view.alive(), "SSE 切断後に denno-view が落ちた");
    assert_eq!(view.get("/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 5. /ws の不正フレームと遅いクライアント
// ---------------------------------------------------------------------------

const OP_TEXT: u8 = 0x1;
const OP_CLOSE: u8 = 0x8;

struct RawWs {
    s: TcpStream,
}

impl RawWs {
    fn connect(addr: &str) -> RawWs {
        let mut s = TcpStream::connect(addr).expect("connect ws");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\n\
             Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            let n = s.read(&mut byte).expect("ws handshake read");
            assert_eq!(n, 1, "ws handshake closed early");
            head.push(byte[0]);
            assert!(head.len() < 8192, "ws handshake too long");
        }
        let text = String::from_utf8_lossy(&head).into_owned();
        assert!(
            text.starts_with("HTTP/1.1 101"),
            "ws handshake が 101 でない: {text:?}"
        );
        RawWs { s }
    }

    fn send_frame(&mut self, opcode: u8, payload: &[u8], masked: bool) {
        let mask = [0x11u8, 0x22, 0x33, 0x44];
        let mut out = vec![0x80 | opcode];
        let len = payload.len();
        let mask_bit = if masked { 0x80 } else { 0x00 };
        assert!(len < 126, "test frame too large");
        out.push(mask_bit | len as u8);
        if masked {
            out.extend_from_slice(&mask);
            out.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        } else {
            out.extend_from_slice(payload);
        }
        self.s.write_all(&out).expect("ws write");
        self.s.flush().unwrap();
    }

    /// Close フレームか EOF が来るまで読む。戻り値は (close code, EOF か)。
    fn read_until_close(&mut self, timeout: Duration) -> (Option<u16>, bool) {
        self.s.set_read_timeout(Some(timeout)).unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            match self.s.read(&mut chunk) {
                Ok(0) => return (None, true),
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    return (None, false)
                }
                Err(_) => return (None, true),
            }
            // フレームを切り出す (サーバー → クライアントはマスク無し)。
            let mut i = 0usize;
            while buf.len() >= i + 2 {
                let op = buf[i] & 0x0f;
                let mut len = (buf[i + 1] & 0x7f) as usize;
                let mut off = i + 2;
                if len == 126 {
                    if buf.len() < off + 2 {
                        break;
                    }
                    len = u16::from_be_bytes([buf[off], buf[off + 1]]) as usize;
                    off += 2;
                } else if len == 127 {
                    if buf.len() < off + 8 {
                        break;
                    }
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&buf[off..off + 8]);
                    len = u64::from_be_bytes(b) as usize;
                    off += 8;
                }
                if buf.len() < off + len {
                    break;
                }
                if op == OP_CLOSE {
                    let code = if len >= 2 {
                        Some(u16::from_be_bytes([buf[off], buf[off + 1]]))
                    } else {
                        None
                    };
                    return (code, false);
                }
                i = off + len;
            }
            buf.drain(..i);
        }
    }
}

#[test]
fn ws_malformed_client_frames_close_connection_but_not_server() {
    let view = start_view("ws://127.0.0.1:1/v1/telemetry/ws", &[]);

    // (a) 未マスクのテキストフレーム (クライアントはマスク必須)。
    let mut ws = RawWs::connect(&view.addr());
    ws.send_frame(OP_TEXT, b"unmasked", false);
    let (code, eof) = ws.read_until_close(Duration::from_secs(5));
    assert!(
        code == Some(1002) || eof,
        "未マスクフレームが 1002/EOF で閉じない: code={code:?} eof={eof}"
    );
    drop(ws);

    // (b) マスク済みだが不正 UTF-8 のテキストフレーム。
    let mut ws = RawWs::connect(&view.addr());
    ws.send_frame(OP_TEXT, &[0xff, 0xfe, 0x80], true);
    let (code, eof) = ws.read_until_close(Duration::from_secs(5));
    assert!(
        code == Some(1002) || eof,
        "不正 UTF-8 が 1002/EOF で閉じない: code={code:?} eof={eof}"
    );
    drop(ws);

    // 壊れたクライアントの後でも新しい接続は成立する。
    let mut ws = RawWs::connect(&view.addr());
    ws.send_frame(OP_CLOSE, &[], true);
    drop(ws);

    let mut view = view;
    assert!(view.alive(), "不正フレームで denno-view が落ちた");
    assert_eq!(view.get("/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 6. /ws の遅いクライアント (フレーム洪水を読まない) と後始末
// ---------------------------------------------------------------------------

mod slow_ws {
    use super::*;
    use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
    use axum::response::Response;
    use axum::routing::get;
    use axum::Router;
    use denno_telemetry::Frame;
    use futures_util::StreamExt;

    fn server_info() -> Vec<u8> {
        Frame::ServerInfo {
            model: "mock".into(),
            model_id: "mock-id".into(),
            quant: "Q4_0".into(),
            slots: 1,
            context: 4096,
            layers: 4,
        }
        .encode()
    }

    async fn blast(ws: WebSocketUpgrade) -> Response {
        ws.on_upgrade(|mut socket: WebSocket| async move {
            if socket.send(Message::Binary(server_info())).await.is_err() {
                return;
            }
            let token = Frame::Token {
                session: 1,
                token: 4242,
                pos: 0,
            }
            .encode();
            for i in 0..4000u32 {
                if socket.send(Message::Binary(token.clone())).await.is_err() {
                    return;
                }
                if i % 64 == 0 {
                    tokio::task::yield_now().await;
                }
            }
            // 接続は保つ (クライアントが切るまで)。
            while let Some(Ok(_)) = socket.recv().await {}
        })
    }

    pub async fn mock_upstream() -> u16 {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock ws");
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
        let router = Router::new().route("/v1/telemetry/ws", get(blast));
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        port
    }

    pub async fn recv_first_binary(port: u16) -> Vec<u8> {
        let url = format!("ws://127.0.0.1:{port}/ws");
        let (mut client, _) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("connect /ws");
        let msg = tokio::time::timeout(Duration::from_secs(10), client.next())
            .await
            .expect("新規クライアントにフレームが届かない")
            .expect("WS が閉じた")
            .expect("WS エラー");
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(b) => b,
            other => panic!("バイナリフレームでない: {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ws_slow_client_disconnect_leaves_no_stuck_relay() {
    let mock_port = slow_ws::mock_upstream().await;
    let mut view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"), &[]);

    // 遅いクライアント: ハンドシェイク後、洪水の間まったく読まない。
    let url = format!("ws://127.0.0.1:{}/ws", view.port);
    let (client, _) = tokio_tungstenite::connect_async(&url)
        .await
        .expect("connect slow /ws");
    tokio::time::sleep(Duration::from_millis(300)).await;
    // 読まずに切る (サーバー側の send は失敗し、タスクは回収されるはず)。
    drop(client);
    tokio::time::sleep(Duration::from_millis(100)).await;

    // 新しいクライアントは即座にスナップショット (ServerInfo) を受け取れる。
    let bin = slow_ws::recv_first_binary(view.port).await;
    match Frame::decode(&bin).expect("snapshot が壊れている") {
        Frame::ServerInfo { .. } => {}
        other => panic!("新規クライアントの先頭が ServerInfo でない: {other:?}"),
    }

    // 本体は生きている。
    assert!(view.alive(), "遅いクライアントの切断で denno-view が落ちた");
    let r = view.get("/healthz");
    assert_eq!(r.status, 200, "遅いクライアント切断後の /healthz");
}
