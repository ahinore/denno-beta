//! task 4144: denno-view の HTTP API / トレース配信 / 上流プロキシを
//! 「壊れた JSONL」「異常なメソッド・クエリ」「到達不能・リセットされる上流」
//! 「2xx/4xx/5xx のセキュリティヘッダ一貫性」「起動時設定検証」の軸で固定する。
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 既存テスト (2169 / 2651 / 2709 / 3074 / 3154 / 3164 / 3369) と同じ方針で
//! 本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ /
//! 本文バイト列をそのまま見る (クライアント側の URL 正規化に頼らない)。
//!
//! 見ているもの:
//!   1. トレース取得は有効行・壊れた行・空行・CRLF・CJK/emoji・末尾の改行なし
//!      部分行を混ぜてもバイト単位でそのまま返し、panic も 500 も出さない
//!   2. 上流が閉じたポート / 接続直後リセット / 本文途中リセットなら 502、
//!      接続だけして黙り込むなら 504。本文は固定文言だけで内部ホスト・パスを
//!      漏らさず、CSP / nosniff が付く
//!   3. 未対応メソッド (OPTIONS/PATCH/PUT/TRACE) と異常クエリ (重複キー、
//!      `%00` / `%0D%0A`、長大クエリ) が UI/API/trace の各ルートで 500 や
//!      panic にならず、ヘッダに注入トークンが現れない
//!   4. CSP / X-Content-Type-Options / Referrer-Policy は 2xx でも 4xx/5xx でも
//!      同一で、エラー応答は no-store
//!   5. `VIEW_PORT` / `VIEW_UPSTREAM` の不正値は起動を拒否し、存在しない
//!      `VIEW_TRACE_DIR` は起動後に 404 JSON を返して絶対パスを漏らさない
//!
//! ネットワークは 127.0.0.1 のループバックだけで、外部サービスは使わない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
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
    body: Vec<u8>,
    /// 応答全体 (ヘッダ + 本文)。漏えい・注入検査はこちらで行う。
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

    fn head_text(&self) -> String {
        match self.raw.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(p) => String::from_utf8_lossy(&self.raw[..p]).into_owned(),
            None => String::new(),
        }
    }
}

fn parse(raw: Vec<u8>) -> Option<Raw> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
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
fn request(addr: &str, method: &str, raw_target: &str, extra: &[(&str, &str)], body: &[u8]) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n",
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
    parse(raw).unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
}

/// 失敗しても panic しない 1 往復 (起動確認 / 生存確認用)。
fn try_probe(addr: &str) -> Option<Raw> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(raw)
}

fn free_port() -> u16 {
    // OS に空きポートを選ばせる (port 0)。別テストバイナリの子プロセスと
    // 同じ番号を引かないよう ephemeral に任せる。
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

/// 誰も listen していないことが保証されたポート。
fn closed_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = l.local_addr().unwrap().port();
    drop(l);
    port
}

// ───────────────────────── 一時ディレクトリ ─────────────────────────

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
            "denno-view-4144-{tag}-{}-{nanos}",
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
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

// ───────────────────────── 上流モック ─────────────────────────

#[derive(Clone, Copy)]
enum Upstream {
    /// 接続を読まずに即座に閉じる (接続直後リセット相当)。
    ResetImmediately,
    /// ヘッダだけ返して本文の途中で切る。
    PartialBody,
    /// 要求を読んだまま応答しない (黙り込む)。
    Silent,
}

struct Mock {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(kind: Upstream) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        thread::spawn(move || {
                            let mut s = stream;
                            s.set_read_timeout(Some(Duration::from_secs(5))).ok();
                            match kind {
                                Upstream::ResetImmediately => drop(s),
                                Upstream::PartialBody => {
                                    let mut buf = [0u8; 4096];
                                    let _ = s.read(&mut buf);
                                    let _ = s.write_all(
                                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 64\r\nConnection: close\r\n\r\n{\"partial\":",
                                    );
                                    let _ = s.flush();
                                    drop(s);
                                }
                                Upstream::Silent => {
                                    let mut buf = [0u8; 4096];
                                    let _ = s.read(&mut buf);
                                    thread::sleep(Duration::from_secs(3));
                                }
                            }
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

    fn req(&self, method: &str, target: &str, body: &[u8]) -> Raw {
        request(&self.addr(), method, target, &[], body)
    }

    fn assert_alive(&self, label: &str) {
        let r = self.get("/healthz");
        assert_eq!(r.status, 200, "{label} の後に /healthz が 200 でない");
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn base_env(cmd: &mut Command, port: u16, upstream: &str) {
    cmd.env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", upstream)
        .env("VIEW_API_TIMEOUT_MS", "1500")
        .env("VIEW_UPSTREAM_RECONNECT_MS", "5000")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD")
        .env_remove("VIEW_TRACE_DIR")
        .env_remove("VIEW_PROXY_MAX_BODY")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
}

/// 本物のバイナリを立て、`/healthz` が 200 を返すまで待つ。
fn start_view(upstream: &str, envs: &[(&str, String)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        base_env(&mut cmd, port, upstream);
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break; // bind 失敗などで即終了した個体
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 {
                    return View { child, port };
                }
                break; // 別プロセスが応答している — このポートは捨てる
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve /healthz on any candidate port");
}

// ───────────────────────── 監査ヘルパ ─────────────────────────

fn assert_security_headers(label: &str, r: &Raw) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{label} に CSP が無い"));
    assert!(
        csp.contains("default-src 'self'"),
        "{label} の CSP が default-src 'self' でない: {csp:?}"
    );
    assert!(
        !csp.contains("unsafe-eval") && !csp.contains('*'),
        "{label} の CSP が緩い: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label} の x-content-type-options"
    );
    assert_eq!(
        r.header("referrer-policy"),
        Some("no-referrer"),
        "{label} の referrer-policy"
    );
}

/// 本文・ヘッダに内部パス / 宛先 / panic / OS エラー文字列が無いこと。
fn assert_no_leak(label: &str, r: &Raw, scratch: Option<&Path>, upstream_port: Option<u16>) {
    let all = String::from_utf8_lossy(&r.raw).into_owned();
    let mut needles = vec![
        "panicked at".to_string(),
        "RUST_BACKTRACE".to_string(),
        "os error".to_string(),
        "Connection refused".to_string(),
        "connection refused".to_string(),
        "No such file".to_string(),
        "Permission denied".to_string(),
        "internal server error".to_string(),
    ];
    if let Some(p) = scratch {
        needles.push(p.display().to_string());
    }
    if let Some(port) = upstream_port {
        needles.push(format!(":{port}"));
    }
    for needle in &needles {
        assert!(
            !all.contains(needle.as_str()),
            "{label} が内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

fn assert_502(label: &str, r: &Raw) {
    assert_eq!(r.status, 502, "{label}: 502 でない");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json",
        "{label}: Content-Type"
    );
    assert_eq!(
        r.text(),
        "{\"error\":{\"message\":\"upstream unreachable\",\"type\":\"api_error\"}}",
        "{label}: 502 の本文"
    );
    assert_eq!(
        r.header("cache-control"),
        Some("no-store"),
        "{label}: no-store"
    );
    assert_security_headers(label, r);
}

// ───────────────────────── 1. 壊れた JSONL ─────────────────────────

#[test]
fn trace_jsonl_mixed_corrupt_utf8_and_partial_lines_are_verbatim() {
    let scratch = Scratch::new("jsonl");
    let traces = scratch.traces();
    // 有効行 / 空行 / 壊れた行 / CRLF / CJK + emoji / 末尾に改行の無い部分行。
    let mut content: Vec<u8> = Vec::new();
    content.extend_from_slice(b"{\"kind\":\"Step\",\"i\":1}\n");
    content.extend_from_slice(b"\n");
    content.extend_from_slice(b"{this is not json\n");
    content.extend_from_slice(b"{\"kind\":\"Step\",\"i\":2,\"nested\":{\"x\":[1,2,\n");
    content.extend_from_slice(b"\r\n");
    content.extend_from_slice("{\"text\":\"日本語のトークン🙂é\"}\n".as_bytes());
    content.extend_from_slice(b"{\"kind\":\"Step\",\"i\":3}");
    // 末尾は改行なしの部分行のまま。
    scratch.write("traces/mixed.jsonl", &content);

    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );

    let list = view.get("/traces");
    assert_eq!(list.status, 200);
    assert_security_headers("GET /traces (mixed)", &list);
    let v: serde_json::Value = serde_json::from_str(&list.text()).expect("listing JSON");
    let entry = v["traces"]
        .as_array()
        .expect("traces array")
        .iter()
        .find(|t| t["name"] == "mixed.jsonl")
        .expect("mixed.jsonl が一覧に無い")
        .clone();
    assert_eq!(
        entry["size"].as_u64(),
        Some(content.len() as u64),
        "一覧の size が実ファイル長と違う"
    );

    // 取得はバイト単位でそのまま。壊れた行も部分行もサーバー側で解釈しない。
    let got = view.get("/traces/mixed.jsonl");
    assert_eq!(got.status, 200, "壊れた行を含むトレースは 200");
    assert_eq!(
        got.content_type().to_ascii_lowercase(),
        "application/x-ndjson; charset=utf-8"
    );
    assert_eq!(got.header("cache-control"), Some("no-store"));
    assert_eq!(got.body, content, "配信バイト列がファイルと違う");
    assert_security_headers("GET /traces/mixed.jsonl", &got);
    assert_no_leak("GET /traces/mixed.jsonl", &got, Some(&scratch.root), None);

    // 繰り返しても同じで、UTF-8 として壊れていない。
    for _ in 0..3 {
        let again = view.get("/traces/mixed.jsonl");
        assert_eq!(again.status, 200);
        assert_eq!(again.body, content);
    }
    let text = String::from_utf8(got.body).expect("配信本文は有効 UTF-8");
    assert!(
        text.contains("日本語のトークン🙂"),
        "CJK/emoji が欠けた: {text:?}"
    );

    // 空行だけのトレースも 200 + 空ボディ。
    scratch.write("traces/blank.jsonl", b"\n\n\n");
    let blank = view.get("/traces/blank.jsonl");
    assert_eq!(blank.status, 200);
    assert_eq!(blank.body, b"\n\n\n");

    view.assert_alive("trace JSONL 異常系");
}

// ───────────────────────── 2. 到達不能 / タイムアウト ─────────────────────────

#[test]
fn unreachable_upstream_is_502_and_silent_upstream_is_504_without_leak() {
    // 閉じたポート (誰も listen していない)。
    let port = closed_port();
    let view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_API_TIMEOUT_MS", "800".to_string())],
    );

    for (method, target) in [
        ("GET", "/api/v1/model/shape"),
        ("POST", "/api/v1/intervene"),
        ("PATCH", "/api/v1/config"),
        ("OPTIONS", "/api/v1/model/shape"),
    ] {
        let r = view.req(method, target, b"{}");
        assert_502(&format!("{method} {target} (closed port)"), &r);
        assert_no_leak(
            &format!("{method} {target} (closed port)"),
            &r,
            None,
            Some(port),
        );
    }

    let chat = view.req("POST", "/chat", b"{\"messages\":[]}");
    assert_502("POST /chat (closed port)", &chat);
    assert_no_leak("POST /chat (closed port)", &chat, None, Some(port));

    // /v1/limits は上流断でも既定値へフォールバックする。
    let limits = view.get("/v1/limits");
    assert_eq!(limits.status, 200, "/v1/limits はフォールバックで 200");
    assert_security_headers("GET /v1/limits (closed port)", &limits);
    let v: serde_json::Value = serde_json::from_str(&limits.text()).expect("limits JSON");
    assert_eq!(v["max_tokens_default"].as_u64(), Some(4096));

    view.assert_alive("到達不能上流");
    drop(view);

    // 接続だけして黙り込む上流 → VIEW_API_TIMEOUT_MS で 504。
    let mock = Mock::start(Upstream::Silent);
    let view = start_view(
        &mock.upstream(),
        &[("VIEW_API_TIMEOUT_MS", "300".to_string())],
    );
    let r = view.get("/api/v1/model/shape");
    assert_eq!(r.status, 504, "黙り込む上流は 504");
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/json",
        "504 の Content-Type"
    );
    assert_eq!(
        r.text(),
        "{\"error\":{\"message\":\"upstream timeout\",\"type\":\"api_error\"}}",
        "504 の本文"
    );
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_security_headers("GET /api (silent upstream)", &r);
    assert_no_leak("GET /api (silent upstream)", &r, None, Some(mock.port));
    view.assert_alive("黙り込む上流");
}

// ───────────────────────── 3. 上流の唐突な切断 ─────────────────────────

#[test]
fn abrupt_upstream_reset_is_clean_502() {
    // 接続直後に切る。
    let mock = Mock::start(Upstream::ResetImmediately);
    let view = start_view(
        &mock.upstream(),
        &[("VIEW_API_TIMEOUT_MS", "800".to_string())],
    );
    let r = view.get("/api/v1/model/shape");
    assert_502("GET /api (reset)", &r);
    assert_no_leak("GET /api (reset)", &r, None, Some(mock.port));
    let chat = view.req("POST", "/chat", b"{\"messages\":[]}");
    assert_502("POST /chat (reset)", &chat);
    view.assert_alive("接続直後リセット");
    drop(view);

    // ヘッダだけ返して本文の途中で切る。
    let mock = Mock::start(Upstream::PartialBody);
    let view = start_view(
        &mock.upstream(),
        &[("VIEW_API_TIMEOUT_MS", "800".to_string())],
    );
    let r = view.get("/api/v1/model/shape");
    assert_502("GET /api (partial body)", &r);
    assert_no_leak("GET /api (partial body)", &r, None, Some(mock.port));
    view.assert_alive("本文途中リセット");
}

// ───────────────────────── 4. 異常メソッド ─────────────────────────

#[test]
fn unusual_methods_are_bounded_across_routes() {
    let scratch = Scratch::new("methods");
    let traces = scratch.traces();
    scratch.write("traces/a.jsonl", b"{\"kind\":\"Step\"}\n");
    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );

    let static_routes = [
        "/",
        "/2d",
        "/3d",
        "/status",
        "/healthz",
        "/traces",
        "/traces/a.jsonl",
        "/chat",
    ];
    for method in ["OPTIONS", "PATCH", "PUT", "TRACE"] {
        for target in static_routes {
            let r = view.req(method, target, b"");
            assert_eq!(
                r.status, 405,
                "{method} {target}: GET 専用ルートは 405 (実際 {})",
                r.status
            );
            assert_security_headers(&format!("{method} {target}"), &r);
            let body = r.text();
            assert!(
                !body.contains("panicked") && !body.contains("Internal Server Error"),
                "{method} {target}: 本文が panic/500 文言: {body:?}"
            );
            assert_no_leak(&format!("{method} {target}"), &r, Some(&scratch.root), None);
        }
    }

    // /api/* は allowlist 内 (OPTIONS/PATCH/PUT) を上流へ流す。上流は閉じているので
    // 502、TRACE は手前で 405。どちらも 500 にはしない。
    for method in ["OPTIONS", "PATCH", "PUT"] {
        let r = view.req(method, "/api/v1/model/shape", b"{}");
        assert_eq!(
            r.status, 502,
            "{method} /api/*: 上流断は 502 (実際 {})",
            r.status
        );
        assert_security_headers(&format!("{method} /api/*"), &r);
    }
    let trace_method = view.req("TRACE", "/api/v1/model/shape", b"");
    assert_eq!(trace_method.status, 405, "TRACE /api/* は 405");
    assert_eq!(
        trace_method.header("allow"),
        Some("GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS"),
        "405 の Allow"
    );
    assert_security_headers("TRACE /api/*", &trace_method);

    view.assert_alive("異常メソッド");
}

// ───────────────────────── 5. 異常クエリ ─────────────────────────

#[test]
fn strange_query_strings_are_bounded_and_do_not_inject_headers() {
    let scratch = Scratch::new("query");
    let traces = scratch.traces();
    scratch.write("traces/a.jsonl", b"{\"kind\":\"Step\"}\n");
    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );

    let long_query = format!("?x={}", "a".repeat(2000));
    let queries = [
        "?a=1&a=2",
        "?a=%00",
        "?a=%0D%0AInjected:%20yes",
        "?%00=%00",
        "?a=%zz",
        "?&&&=",
        long_query.as_str(),
    ];

    // 静的な UI / 状態 / トレース一覧: クエリは無視され、正常応答のまま。
    for target in ["/status", "/healthz", "/traces"] {
        for q in queries {
            let t = format!("{target}{q}");
            let r = view.get(&t);
            assert_eq!(r.status, 200, "GET {t}: クエリで壊れてはいけない");
            assert_security_headers(&format!("GET {t}"), &r);
            assert!(
                !r.head_text().to_ascii_lowercase().contains("injected"),
                "GET {t}: ヘッダに注入トークンが現れた: {:?}",
                r.head_text()
            );
        }
    }

    // トレース個別取得: クエリでパスや本文が変わらない。
    let base = view.get("/traces/a.jsonl");
    for q in [
        "?a=1&a=2",
        "?a=%00",
        "?a=%0D%0AInjected:%20yes",
        long_query.as_str(),
    ] {
        let t = format!("/traces/a.jsonl{q}");
        let r = view.get(&t);
        assert_eq!(r.status, 200, "GET {t}: 200 でない");
        assert_eq!(r.body, base.body, "GET {t}: 本文が変わった");
        assert!(
            !r.head_text().to_ascii_lowercase().contains("injected"),
            "GET {t}: ヘッダ注入"
        );
    }

    // /api/*: 正常なパーセント列は上流へ (閉じているので 502)、壊れた列は 400。
    for q in [
        "?a=1&a=2",
        "?a=%00",
        "?a=%0D%0AInjected:%20yes",
        long_query.as_str(),
    ] {
        let t = format!("/api/v1/model/shape{q}");
        let r = view.get(&t);
        assert_eq!(r.status, 502, "GET {t}: 上流断は 502 (実際 {})", r.status);
        assert_security_headers(&format!("GET {t}"), &r);
        assert!(
            !r.head_text().to_ascii_lowercase().contains("injected"),
            "GET {t}: ヘッダ注入"
        );
        assert_no_leak(&format!("GET {t}"), &r, Some(&scratch.root), None);
    }
    let bad = view.get("/api/v1/model/shape?a=%zz");
    assert_eq!(bad.status, 400, "壊れたパーセント列は上流へ流さず 400");
    assert_eq!(bad.header("cache-control"), Some("no-store"));
    assert_security_headers("GET /api (bad percent)", &bad);

    view.assert_alive("異常クエリ");
}

// ───────────────────────── 6. セキュリティヘッダの一貫性 ─────────────────────────

#[test]
fn security_headers_are_identical_on_2xx_4xx_5xx() {
    let scratch = Scratch::new("headers");
    let traces = scratch.traces();
    scratch.write("traces/ok.jsonl", b"{}\n");
    let port = closed_port();
    let view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );

    let cases = [
        ("GET", "/", 200u16),
        ("GET", "/status", 200),
        ("GET", "/traces/ok.jsonl", 200),
        ("GET", "/does-not-exist", 404),
        ("GET", "/traces/bad%20name.jsonl", 400),
        ("PATCH", "/status", 405),
        ("GET", "/api/v1/model/shape", 502),
    ];

    let mut csp: Option<String> = None;
    for (method, target, want) in cases {
        let r = view.req(method, target, b"");
        assert_eq!(r.status, want, "{method} {target}: 期待ステータス");
        assert_security_headers(&format!("{method} {target}"), &r);
        if r.status >= 400 {
            assert_eq!(
                r.header("cache-control"),
                Some("no-store"),
                "{method} {target}: エラー応答は no-store"
            );
        }
        let got = r
            .header("content-security-policy")
            .expect("CSP")
            .to_string();
        match &csp {
            None => csp = Some(got),
            Some(prev) => assert_eq!(prev, &got, "{method} {target}: CSP が他と違う"),
        }
    }

    view.assert_alive("セキュリティヘッダ一貫性");
}

// ───────────────────────── 7. 起動時設定検証 ─────────────────────────

struct Run {
    status: Option<i32>,
    stderr: Vec<u8>,
}

fn run_once(envs: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
    for (k, v) in [
        ("VIEW_PORT", "8093"),
        ("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws"),
    ] {
        cmd.env(k, v);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::null())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    let mut child = cmd.spawn().expect("spawn denno-view binary");
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(s) => break s.code(),
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("denno-view did not exit for invalid config: {envs:?}");
            }
            None => thread::sleep(Duration::from_millis(20)),
        }
    };
    let mut stderr = Vec::new();
    if let Some(mut e) = child.stderr.take() {
        let _ = e.read_to_end(&mut stderr);
    }
    Run { status, stderr }
}

#[test]
fn cli_config_validation_rejects_invalid_values_and_missing_trace_dir() {
    for (label, envs, needle) in [
        (
            "invalid port",
            vec![("VIEW_PORT", "abc")],
            "invalid VIEW_PORT",
        ),
        (
            "out-of-range port",
            vec![("VIEW_PORT", "70000")],
            "invalid VIEW_PORT",
        ),
        ("zero port", vec![("VIEW_PORT", "0")], "invalid VIEW_PORT"),
        (
            "invalid upstream scheme",
            vec![("VIEW_UPSTREAM", "http://127.0.0.1:8080/v1/telemetry/ws")],
            "invalid VIEW_UPSTREAM",
        ),
        (
            "upstream without host",
            vec![("VIEW_UPSTREAM", "ws:///v1/telemetry/ws")],
            "invalid VIEW_UPSTREAM",
        ),
    ] {
        let run = run_once(&envs);
        assert_eq!(run.status, Some(2), "{label}: 終了コード 2 でない");
        let err = String::from_utf8_lossy(&run.stderr);
        assert!(
            err.contains(needle),
            "{label}: stderr に {needle:?} が無い: {err:?}"
        );
    }

    // 存在しない VIEW_TRACE_DIR は起動自体は成功し、404 JSON を返す。
    let scratch = Scratch::new("missingdir");
    let missing = scratch.root.join("does-not-exist");
    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", missing.display().to_string())],
    );
    for target in ["/traces", "/traces/a.jsonl"] {
        let r = view.get(target);
        assert_eq!(r.status, 404, "{target}: 不在ディレクトリは 404");
        assert_security_headers(target, &r);
        assert_eq!(r.header("cache-control"), Some("no-store"));
        let v: serde_json::Value = serde_json::from_str(&r.text()).expect("404 も JSON");
        assert!(
            v["error"]["message"].is_string() && v["error"]["type"].is_string(),
            "{target}: エラー封筒でない: {:?}",
            r.text()
        );
        assert_no_leak(target, &r, Some(&scratch.root), None);
    }
    view.assert_alive("不在トレースディレクトリ");
}
