//! task 3894: denno-view の境界監査 — 上流プロキシの query / percent-encoding、
//! `/traces` の脱出拒否、壊れた上流 WS / SSE フレームからの再接続、そして
//! エラー本文・応答ヘッダへの資格情報の非反射。
//!
//! 見ているもの:
//!   1. `/api/*` は query をバイト通り上流へ渡す (`%2F` `%20` `+` 重複キー等)。
//!      ただし `.` / `..` を percent-decode したセグメントは WHATWG URL の
//!      正規化で `/api` のマウント外へ抜けるため 400 で断る
//!   2. `/traces` は `../` / `%2e%2e` / `..%2f` / シンボリックリンク脱出 /
//!      不正 UTF-8 / 1 MiB 超の行 / 非 jsonl をすべて拒否し、内部パス・
//!      ディレクトリ外の内容を漏らさない
//!   3. 壊れた上流 WS フレーム (magic 不一致 / 切り詰め / 空 / 未知 kind) は
//!      下流へ 1 枚も流さず、上流の突然の EOF 後も再接続して正常フレームを届ける
//!   4. 壊れた上流 SSE (NUL / 非 UTF-8 / 途中切断) でも `/chat` は panic せず、
//!      エラーイベントは内部エンドポイントを含まず、次の要求は正常に通る
//!   5. 要求側の Authorization / Cookie / X-Api-Key は上流へ転送せず、上流の
//!      Set-Cookie / Authorization / X-Api-Key もクライアントへ返さない。
//!      400 / 502 の本文にも資格情報を反射しない
//!
//! denno-view はバイナリ crate なので、既存テストと同じく本物のバイナリを
//! 127.0.0.1 の OS 割り当てポート (`:0`) で起動し、生の HTTP/1.1 を喋る。
//! 外部ネットワーク・GPU・固定ポートは使わない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message as AxumMessage, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use denno_telemetry::Frame;
use futures_util::StreamExt;

const CLIENT_SECRET: &str = "CLIENT_SECRET_3894";
const UPSTREAM_SECRET: &str = "UPSTREAM_SECRET_3894";

// ---------------------------------------------------------------------------
// 生 HTTP クライアント
// ---------------------------------------------------------------------------

struct Raw {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// ヘッダ + 本文。反射検査はこちらで行う。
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

    fn all_text(&self) -> String {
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

/// 1 往復。`target` は生のままリクエスト行へ載せる (percent-encoding を保つ)。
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

// ---------------------------------------------------------------------------
// 上流の TCP モック (HTTP を記録して固定応答)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Seen {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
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
    Some(Seen {
        method,
        target,
        headers,
    })
}

struct RecordMock {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl RecordMock {
    /// `resp` はそのままソケットへ書く生の HTTP/1.1 応答。
    fn start(resp: Vec<u8>) -> RecordMock {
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
                            // telemetry の WS ハンドシェイクは記録せず閉じる。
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
        RecordMock {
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

impl Drop for RecordMock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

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

// ---------------------------------------------------------------------------
// denno-view 起動
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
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

    fn get_with(&self, target: &str, extra: &[(&str, &str)]) -> Raw {
        request(&self.addr(), "GET", target, extra, b"")
    }

    fn assert_alive(&self, label: &str) {
        let r = self.get("/healthz");
        assert_eq!(r.status, 200, "{label} の後に GET /healthz が 200 でない");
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
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", upstream)
            .env("VIEW_UPSTREAM_RECONNECT_MS", "25")
            .env("VIEW_API_TIMEOUT_MS", "3000")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
            .env_remove("VIEW_SSE_KEEPALIVE_MS")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(15);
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
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve /healthz on any candidate port");
}

// ---------------------------------------------------------------------------
// スクラッチディレクトリ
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
            "denno-view-3894-{tag}-{}-{nanos}",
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

// ---------------------------------------------------------------------------
// 共通の漏えい検査
// ---------------------------------------------------------------------------

fn assert_no_secret(label: &str, r: &Raw) {
    let all = r.all_text();
    for needle in [CLIENT_SECRET, UPSTREAM_SECRET] {
        assert!(
            !all.contains(needle),
            "{label} が資格情報 {needle:?} を反射した: {all:?}"
        );
    }
    for name in [
        "set-cookie",
        "authorization",
        "x-api-key",
        "proxy-authorization",
    ] {
        assert!(
            r.header(name).is_none(),
            "{label} が上流の資格情報ヘッダ {name:?} を返した: {:?}",
            r.header(name)
        );
    }
}

fn assert_error_envelope(label: &str, r: &Raw) {
    let v: serde_json::Value = serde_json::from_str(&r.text())
        .unwrap_or_else(|_| panic!("{label}: エラー本文が JSON でない: {:?}", r.text()));
    assert!(
        v["error"]["message"].is_string() && v["error"]["type"].is_string(),
        "{label}: エラー封筒の形が違う: {:?}",
        r.text()
    );
    for needle in ["panicked at", "RUST_BACKTRACE", "os error", "No such file"] {
        assert!(
            !r.text().contains(needle),
            "{label}: 本文が {needle:?} を含む: {:?}",
            r.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 1. /api/* の query passthrough と percent-encoding
// ---------------------------------------------------------------------------

#[test]
fn api_query_and_percent_encoding_passthrough() {
    let body = b"{\"ok\":true}";
    let mock = RecordMock::start(response(
        "200 OK",
        &[
            ("Content-Type", "application/json"),
            ("Set-Cookie", "session=UPSTREAM_SECRET_3894; Path=/"),
            ("Authorization", "Bearer UPSTREAM_SECRET_3894"),
            ("X-Api-Key", "UPSTREAM_SECRET_3894"),
        ],
        body,
    ));
    let view = start_view(&mock.upstream(), &[]);

    // query はバイト通り、パスの percent-encoding も保たれる。
    let cases = [
        (
            "/api/v1/model/shape?slots=4&ctx=4096",
            "/v1/model/shape?slots=4&ctx=4096",
        ),
        ("/api/v1/x?q=a%2Fb&y=%E3%81%82", "/v1/x?q=a%2Fb&y=%E3%81%82"),
        ("/api/v1/a%2Fb/c%20d?k=%25&e=", "/v1/a%2Fb/c%20d?k=%25&e="),
        ("/api/v1/x?a=1&a=2&b=&c=x+y", "/v1/x?a=1&a=2&b=&c=x+y"),
        (
            "/api/v1/x?space=%20&plus=+&semi=%3B",
            "/v1/x?space=%20&plus=+&semi=%3B",
        ),
        // 空の query は `?` ごと落ちる (文書化)。
        ("/api/v1/x?", "/v1/x"),
    ];
    for (target, want) in cases {
        let before = mock.seen().len();
        let r = view.get(target);
        assert_eq!(r.status, 200, "GET {target} の status");
        assert_eq!(r.body, body, "GET {target} の本文");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/json",
            "GET {target} の Content-Type"
        );
        assert_no_secret(&format!("GET {target}"), &r);

        let seen = mock.seen();
        assert_eq!(seen.len(), before + 1, "GET {target}: 上流への要求数");
        let got = &seen[before];
        assert_eq!(got.method, "GET", "GET {target}: 上流のメソッド");
        assert_eq!(
            got.target, want,
            "GET {target}: 上流が受けた request-target が違う"
        );
    }

    // 壊れた percent 列は上流へ 1 件も流さず 400。
    for target in [
        "/api/v1/x?q=%zz",
        "/api/v1/%zz",
        "/api/v1/x?q=%2",
        "/api/v1/x?q=%",
        "/api/v1/x?q=%G0",
    ] {
        let before = mock.seen().len();
        let r = view.get(target);
        assert_eq!(r.status, 400, "GET {target}: 壊れた percent は 400");
        assert_error_envelope(target, &r);
        assert_no_secret(target, &r);
        assert_eq!(
            mock.seen().len(),
            before,
            "GET {target}: 400 なのに上流へ要求が飛んだ"
        );
    }

    // percent-decode すると `.` / `..` になるセグメントは URL 正規化で
    // `/api` の外へ抜けるため 400。`%2F` を含む通常名は上のケースで通している。
    for target in [
        "/api/v1/%2e%2e/secret",
        "/api/v1/../secret",
        "/api/..%2fsecret",
        "/api/v1/a%2f..%2fb",
        "/api/v1/%2E%2E%2Fsecret",
        "/api/v1/a/./b",
    ] {
        let before = mock.seen().len();
        let r = view.get(target);
        assert_eq!(
            r.status, 400,
            "GET {target}: ドットセグメントは 400 (上流の外へ抜けない)"
        );
        assert_error_envelope(target, &r);
        assert_no_secret(target, &r);
        assert_eq!(
            mock.seen().len(),
            before,
            "GET {target}: 400 なのに上流へ要求が飛んだ"
        );
    }

    view.assert_alive("api passthrough");
}

// ---------------------------------------------------------------------------
// 2. /traces の脱出・壊れた内容の拒否
// ---------------------------------------------------------------------------

#[test]
fn traces_traversal_symlink_and_bad_content_are_rejected() {
    let scratch = Scratch::new("traces");
    let traces = scratch.traces();
    scratch.write("traces/ok.jsonl", b"{\"step\":1}\n{\"step\":2}\n");
    scratch.write("traces/notes.txt", b"not a trace\n");
    scratch.write("traces/bad.jsonl", b"\xff\xfe\n");
    // 1 MiB を 1 バイト超える 1 行。
    let mut big = vec![b'a'; (1 << 20) + 1];
    big.push(b'\n');
    scratch.write("traces/big.jsonl", &big);
    // ディレクトリ外の秘密ファイルへのシンボリックリンク。
    let secret = scratch.write("outside/secret.jsonl", b"TOPSECRET-3894\n");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&secret, traces.join("escape.jsonl"))
            .expect("create escape symlink");
        // ディレクトリ自体へのリンク (名前は .jsonl でないので一覧に出ない)。
        std::os::unix::fs::symlink(&traces, traces.join("loop")).expect("create dir symlink");
    }

    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );

    // 正常系はそのまま NDJSON。
    let r = view.get("/traces/ok.jsonl");
    assert_eq!(r.status, 200);
    assert_eq!(
        r.content_type().to_ascii_lowercase(),
        "application/x-ndjson; charset=utf-8"
    );
    assert_eq!(r.body, b"{\"step\":1}\n{\"step\":2}\n");

    // 一覧はシンボリックリンクを出さない。
    let listing = view.get("/traces");
    assert_eq!(listing.status, 200);
    let v: serde_json::Value = serde_json::from_str(&listing.text()).expect("listing JSON");
    let names: Vec<&str> = v["traces"]
        .as_array()
        .expect("traces array")
        .iter()
        .map(|t| t["name"].as_str().expect("name"))
        .collect();
    assert!(names.contains(&"ok.jsonl"), "一覧: {names:?}");
    assert!(
        !names.contains(&"escape.jsonl"),
        "一覧が symlink を出した: {names:?}"
    );
    assert!(
        !names.contains(&"loop"),
        "一覧が dir symlink を出した: {names:?}"
    );

    // 脱出系はすべて 4xx。内容 (TOPSECRET) もスクラッチの絶対パスも出さない。
    let traversal = [
        "/traces/../outside/secret.jsonl",
        "/traces/%2e%2e/outside/secret.jsonl",
        "/traces/..%2foutside%2fsecret.jsonl",
        "/traces/%2E%2E%2Foutside%2Fsecret.jsonl",
        "/traces/....//outside/secret.jsonl",
        "/traces/escape.jsonl",
        "/traces/loop/ok.jsonl",
        "/traces/ok.jsonl%00",
        "/traces/%00ok.jsonl",
    ];
    for target in traversal {
        let r = view.get(target);
        assert!(
            (400..500).contains(&r.status),
            "GET {target}: 脱出系は 4xx (実際 {})",
            r.status
        );
        assert_error_envelope(target, &r);
        assert!(
            !r.all_text().contains("TOPSECRET"),
            "GET {target}: ディレクトリ外の内容が漏れた"
        );
        assert!(
            !r.all_text().contains(&scratch.root.display().to_string()),
            "GET {target}: 内部の絶対パスが漏れた"
        );
    }

    // 不正 UTF-8 は 400、1 MiB 超の行は 413、非 jsonl は 404。
    let r = view.get("/traces/bad.jsonl");
    assert_eq!(r.status, 400, "不正 UTF-8 は 400");
    assert_error_envelope("/traces/bad.jsonl", &r);

    let r = view.get("/traces/big.jsonl");
    assert_eq!(r.status, 413, "1 MiB 超の行は 413");
    assert_error_envelope("/traces/big.jsonl", &r);

    let r = view.get("/traces/notes.txt");
    assert_eq!(r.status, 404, "非 jsonl は 404");
    assert_error_envelope("/traces/notes.txt", &r);

    // 一連の拒否の後も本体は生きている。
    view.assert_alive("traces rejection");
}

// ---------------------------------------------------------------------------
// 3. 壊れた上流 WS フレームと再接続
// ---------------------------------------------------------------------------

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

fn prefill(ns: u64) -> Vec<u8> {
    Frame::Prefill {
        session: 1,
        prompt_tokens: 3,
        ns,
        tokens: vec![1000, 1001, 1002],
    }
    .encode()
}

fn token(pos: u32) -> Vec<u8> {
    Frame::Token {
        session: 1,
        token: 4242,
        pos,
    }
    .encode()
}

async fn serve_mock(router: Router) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().unwrap().port();
    let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    port
}

#[derive(Clone)]
struct WsMock {
    conns: Arc<AtomicUsize>,
}

async fn ws_handler(ws: WebSocketUpgrade, State(st): State<WsMock>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        let n = st.conns.fetch_add(1, Ordering::SeqCst) + 1;
        if socket
            .send(AxumMessage::Binary(server_info()))
            .await
            .is_err()
        {
            return;
        }
        if n == 1 {
            // 壊れたフレームを混ぜ、Close を送らずに切る (突然の EOF)。
            let mut valid = prefill(1);
            let mut truncated = valid.clone();
            truncated.truncate(truncated.len() - 4);
            let cases: Vec<Vec<u8>> = vec![
                b"NOT-A-FRAME-3894".to_vec(),
                truncated,
                Vec::new(),
                b"DNTL\x01\xc8".to_vec(),
                b"DNTL\x02\x01".to_vec(),
            ];
            for bin in cases {
                if socket.send(AxumMessage::Binary(bin)).await.is_err() {
                    return;
                }
            }
            valid.clear();
            return;
        }
        // 再接続後は正常フレームを流し続ける (クライアントの /ws 購読が
        // 再接続より遅れても、次の周期で必ず届くようにする)。
        loop {
            if socket
                .send(AxumMessage::Binary(prefill(n as u64)))
                .await
                .is_err()
            {
                return;
            }
            if socket.send(AxumMessage::Binary(token(7))).await.is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ws_malformed_frames_dropped_and_reconnect_recovers() {
    let conns = Arc::new(AtomicUsize::new(0));
    let mock_port = serve_mock(
        Router::new()
            .route("/v1/telemetry/ws", get(ws_handler))
            .with_state(WsMock {
                conns: conns.clone(),
            }),
    )
    .await;

    let view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"), &[]);
    let ws_url = format!("ws://127.0.0.1:{}/ws", view.port);
    let (mut client, _) = tokio_tungstenite::connect_async(&ws_url)
        .await
        .expect("connect /ws");

    let mut prefill_seen = false;
    let mut token_seen = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    while !(prefill_seen && token_seen) {
        let msg = tokio::time::timeout_at(deadline, client.next())
            .await
            .expect("再接続後の正常フレームが届かない")
            .expect("下流 WS が閉じた")
            .expect("WS メッセージエラー");
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(bin) => {
                let f = Frame::decode(&bin).unwrap_or_else(|e| {
                    panic!(
                        "中継が壊れたフレームを下流へ流した: {e} / {} bytes",
                        bin.len()
                    )
                });
                match f {
                    Frame::Prefill { .. } => prefill_seen = true,
                    Frame::Token { .. } => token_seen = true,
                    _ => {}
                }
            }
            tokio_tungstenite::tungstenite::Message::Close(_) => {
                panic!("壊れたフレーム / 上流 EOF で下流 WS が閉じた")
            }
            _ => {}
        }
    }

    assert!(
        conns.load(Ordering::SeqCst) >= 2,
        "上流が再接続されていない (conns={})",
        conns.load(Ordering::SeqCst)
    );
    assert!(
        view.get("/healthz").status == 200,
        "WS 監査後に本体が落ちた"
    );
}

// ---------------------------------------------------------------------------
// 4. 壊れた上流 SSE と回復
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SseMock {
    calls: Arc<AtomicUsize>,
}

async fn chat_upstream(State(st): State<SseMock>) -> Response {
    let n = st.calls.fetch_add(1, Ordering::SeqCst);
    if n == 0 {
        // 正常イベント 1 枚 → NUL / 非 UTF-8 / 偽イベント境界 → 途中で切断。
        let stream = futures_util::stream::unfold(0u8, |state| async move {
            match state {
                0 => Some((
                    Ok::<_, std::io::Error>(axum::body::Bytes::from_static(
                        b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
                    )),
                    1u8,
                )),
                1 => Some((
                    Ok(axum::body::Bytes::from(vec![
                        0x00, 0xff, 0xfe, b'\n', b'd', b'a', b't', b'a', b':', b' ', b'i', b'n',
                        b'j', b'e', b'c', b't', b'e', b'd', b'\r', b'\n', b'\r', b'\n',
                    ])),
                    2u8,
                )),
                2 => {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    Some((
                        Err(std::io::Error::new(
                            std::io::ErrorKind::ConnectionReset,
                            "reset by 192.0.2.9:65530 during relay",
                        )),
                        3u8,
                    ))
                }
                _ => None,
            }
        });
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(axum::body::Body::from_stream(stream))
            .unwrap()
    } else {
        // 2 回目は正常な SSE を最後まで。
        let stream = futures_util::stream::unfold(0u8, |state| async move {
            match state {
                0 => Some((
                    Ok::<_, std::io::Error>(axum::body::Bytes::from_static(
                        b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
                    )),
                    1u8,
                )),
                1 => Some((
                    Ok(axum::body::Bytes::from_static(
                        b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                    )),
                    2u8,
                )),
                _ => None,
            }
        });
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(axum::body::Body::from_stream(stream))
            .unwrap()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sse_malformed_upstream_and_recovery() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mock_port = serve_mock(
        Router::new()
            .route("/v1/messages", post(chat_upstream))
            .with_state(SseMock {
                calls: calls.clone(),
            }),
    )
    .await;

    let view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"), &[]);
    let client = reqwest::Client::new();
    let url = format!("http://{}/chat", view.addr());

    // 1 回目: 壊れた SSE + 途中切断。panic せず、エラーはサニタイズされる。
    let resp = client
        .post(&url)
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {CLIENT_SECRET}"))
        .header("cookie", format!("sid={CLIENT_SECRET}"))
        .body("{\"messages\":[]}")
        .send()
        .await
        .expect("POST /chat (malformed)");
    assert_eq!(resp.status(), 200, "上流 200 を素通しする契約");
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(
        ctype.starts_with("text/event-stream"),
        "Content-Type: {ctype}"
    );
    let body = resp.text().await.expect("SSE 本文");
    assert!(
        body.contains("event: message_start"),
        "上流の先頭イベントが届いていない: {body:?}"
    );
    assert!(
        body.contains("event: error") && body.contains("upstream read error"),
        "途中切断がサニタイズ済みエラーイベントにならない: {body:?}"
    );
    for needle in [
        "192.0.2.9",
        "65530",
        "reset by",
        CLIENT_SECRET,
        "panicked at",
    ] {
        assert!(
            !body.contains(needle),
            "壊れた SSE の本文が {needle:?} を漏らす: {body:?}"
        );
    }

    // 2 回目: 上流が正常なら通常の SSE が最後まで通る (回復)。
    let resp = client
        .post(&url)
        .header("content-type", "application/json")
        .body("{\"messages\":[]}")
        .send()
        .await
        .expect("POST /chat (recovered)");
    assert_eq!(resp.status(), 200);
    let body = resp.text().await.expect("SSE 本文 (2)");
    assert!(body.contains("event: message_start"), "2 回目: {body:?}");
    assert!(body.contains("event: message_stop"), "2 回目: {body:?}");
    assert!(
        !body.contains("upstream read error"),
        "正常な 2 回目にエラーイベントが混ざった: {body:?}"
    );
    assert!(
        calls.load(Ordering::SeqCst) >= 2,
        "上流が 2 回呼ばれていない"
    );

    assert_eq!(view.get("/healthz").status, 200, "SSE 監査後に本体が落ちた");
}

// ---------------------------------------------------------------------------
// 5. 資格情報の非転送・非反射
// ---------------------------------------------------------------------------

#[test]
fn credentials_are_not_forwarded_or_reflected() {
    let mock = RecordMock::start(response(
        "200 OK",
        &[
            ("Content-Type", "application/json"),
            ("Set-Cookie", "session=UPSTREAM_SECRET_3894; Path=/"),
            ("Authorization", "Bearer UPSTREAM_SECRET_3894"),
            ("X-Api-Key", "UPSTREAM_SECRET_3894"),
        ],
        b"{\"ok\":true}",
    ));
    let view = start_view(&mock.upstream(), &[]);

    let creds = [
        ("Authorization", format!("Bearer {CLIENT_SECRET}")),
        ("Cookie", format!("sid={CLIENT_SECRET}")),
        ("X-Api-Key", CLIENT_SECRET.to_string()),
        ("Proxy-Authorization", format!("Basic {CLIENT_SECRET}")),
        ("Accept", format!("text/x-{CLIENT_SECRET}")),
        ("Connection", "keep-alive".to_string()),
        ("Upgrade", "websocket".to_string()),
        ("TE", "trailers".to_string()),
    ];
    let extra: Vec<(&str, &str)> = creds.iter().map(|(k, v)| (*k, v.as_str())).collect();

    let r = view.get_with("/api/v1/x?q=1", &extra);
    assert_eq!(r.status, 200);
    assert_no_secret("GET /api with credentials", &r);

    let seen = mock.seen();
    let last = seen.last().expect("上流が要求を受けていない");
    assert_eq!(last.target, "/v1/x?q=1");
    for forbidden in [
        "authorization",
        "cookie",
        "x-api-key",
        "proxy-authorization",
        "connection",
        "upgrade",
        "te",
    ] {
        assert!(
            last.header(forbidden).is_none(),
            "上流へ {forbidden:?} を転送した: {:?}",
            last.headers
        );
    }
    // 転送してよいのは content-type と reqwest 自身が足す accept/host だけ。
    // クライアントが送った Accept の値は転送しない (reqwest の既定 `*/*`)。
    for (name, value) in &last.headers {
        assert!(
            name == "host"
                || name == "content-length"
                || name == "content-type"
                || name == "accept",
            "allowlist 外のヘッダ {name:?} を転送した: {:?}",
            last.headers
        );
        if name == "accept" {
            assert_eq!(
                value, "*/*",
                "クライアントの Accept が転送された: {value:?}"
            );
        }
    }
    assert!(
        !last.headers.iter().any(|(_, v)| v.contains(CLIENT_SECRET)),
        "クライアントの資格情報がヘッダ値として上流へ渡った: {:?}",
        last.headers
    );

    // 400 の本文にも資格情報を反射しない (上流へは飛ばない)。
    let before = mock.seen().len();
    let r = view.get_with("/api/v1/x?q=%zz", &extra);
    assert_eq!(r.status, 400);
    assert_no_secret("GET /api 400", &r);
    assert_eq!(mock.seen().len(), before, "400 なのに上流へ飛んだ");

    // 上流が落ちているときの 502 も固定 JSON で、資格情報も内部宛先も出さない。
    let closed = free_port();
    let down = start_view(
        &format!("ws://127.0.0.1:{closed}/v1/telemetry/ws"),
        &[("VIEW_API_TIMEOUT_MS", "1000".to_string())],
    );
    let r = down.get_with("/api/v1/x", &extra);
    assert_eq!(r.status, 502, "上流不在は 502");
    assert_error_envelope("GET /api 502", &r);
    assert_no_secret("GET /api 502", &r);
    for needle in [
        "127.0.0.1".to_string(),
        format!(":{closed}"),
        "http://".to_string(),
        "connection refused".to_string(),
    ] {
        assert!(
            !r.all_text().contains(&needle),
            "502 が内部情報 {needle:?} を漏らす: {:?}",
            r.all_text()
        );
    }
    down.assert_alive("502");
}

// 未使用警告を避けるための小さな参照 (Path を型として使う)。
#[allow(dead_code)]
fn _path_type(_p: &Path) {}
