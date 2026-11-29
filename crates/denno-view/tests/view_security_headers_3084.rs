//! task 3084: denno-view の **セキュリティヘッダ行列**。
//!
//! 全ルートクラス (200 / 400 / 404 / 405 / 502 / 504) と特殊なストリーム
//! (`/events`)・トレース配信 (`/traces`, `/traces/<name>`)・上流中継
//! (`/api/*`, `/chat`) に、次のヘッダが **同一値** で付くことを固定する。
//!
//!   - `Content-Security-Policy`: `frame-ancestors 'none'` を含み、既存の
//!     `CSP_POLICY` から 1 バイトも弱められていない (完全一致)
//!   - `X-Content-Type-Options: nosniff`
//!   - `Referrer-Policy: no-referrer`
//!
//! さらに、エラー応答 (400 / 404 / 405 / 502 / 504) が `Cache-Control:
//! no-store` を持ち、本文・ヘッダに上流のホスト / ポート / URL を漏らさない
//! ことを確認する。
//!
//! denno-view はバイナリ crate なので、既存テストと同じく本物のバイナリを
//! 空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文を見る。
//! 上流モックは 127.0.0.1 だけで待ち受ける (外部ネットワークは使わない)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// main.rs の `CSP_POLICY` と完全一致でなければならない。
/// 完全一致で比べることで、ヘッダ追加時に CSP を弱める変更を検出する。
const CSP_POLICY: &str = "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; \
     object-src 'none'; script-src 'self' \
     'sha256-Nhb19X1reCLOO/jEJYHmShGmrjiFimzLznbm6NzYyHY=' \
     'sha256-Wxea6xEQHb30lSIIbQrKjjJ4RVgj0Llrjuqve0uhlSU=' \
     'sha256-Z9jCzNCuwOK7f3Ke6YIGC8Yi9x36E8CArsTJzZX9dUU=' \
     'sha256-fupO30f08BjaQfHk2UTt2wN3GUriJu1qaRV/FecJKeg=' \
     'sha256-lwS2ILbKjyniafdrJkuBGDaADizKDsLbUP7n/Jg/efo=' \
     'sha256-rU/AN4Fb9XkFBhCExGeTkkeMGqt7JjnWM1mhZUNXZJU=' \
     'sha256-syvuY+jSZ/55pUJcLLpAmgBb4iJk132cU1K8RuPgDcM=' \
     'sha256-yWuRUXNdH7KPm77QXSxtplK+NuDRMeuHAZHPfb5H7G8='; \
     style-src 'self' 'unsafe-inline'; \
     img-src 'self' data: blob:; font-src 'self'; form-action 'self'";

/// main.rs の `REFERRER_POLICY` と一致。
const REFERRER_POLICY: &str = "no-referrer";

/// 応答本文・ヘッダに現れてはいけない上流の断片。
const LEAK_MARKERS: &[&str] = &[
    "127.0.0.1",
    "0.0.0.0",
    "localhost",
    "[::1]",
    "ws://",
    "wss://",
    "http://",
    "https://",
    "/v1/telemetry",
];

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

/// 生の HTTP 応答。ヘッダ名は小文字、値は trim 済み。
struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn content_type_lower(&self) -> String {
        self.header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    fn cache_control(&self) -> String {
        self.header("cache-control")
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    fn csp(&self) -> Option<&str> {
        self.header("content-security-policy")
    }
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse(raw: &[u8], what: &str) -> Option<Resp> {
    let split = find_sub(raw, b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("bad status line for {what}: {head:?}"));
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

/// `raw_target` をそのままリクエスト行に載せる (`%zz` を正規化させない)。
fn request(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {raw_target}"))
        .unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
}

/// ヘッダだけを読む。`/events` (SSE) は本文が終わらないのでこちらを使う。
fn request_head(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    let mut buf = [0u8; 1024];
    let deadline = Instant::now() + Duration::from_secs(10);
    while find_sub(&raw, b"\r\n\r\n").is_none() {
        if Instant::now() > deadline {
            panic!("{method} {raw_target}: ヘッダ終端が来ない");
        }
        match s.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e) => panic!("{method} {raw_target}: ヘッダ読み出し失敗: {e}"),
        }
    }
    parse(&raw, &format!("{method} {raw_target}"))
        .unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
}

/// 失敗しても panic しない 1 往復 (起動確認用)。
fn try_probe(addr: &str) -> Option<Resp> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(&raw, "probe")
}

fn free_port() -> u16 {
    use std::sync::atomic::AtomicU16;
    // 並列に走るテスト同士が同じ番号を引くと、先に起動した子プロセスが相手の
    // 接続にも応答する。プロセス内カウンタで必ず別の番号を選び、bind 可否で
    // 空きを確かめる。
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

// ───────────────────────── 上流モック (HTTP + 停滞) ─────────────────────────

/// 127.0.0.1 だけで待ち受ける上流モック。
/// `/v1/slow` は接続を保持したまま黙り込み、それ以外の HTTP は 200 JSON を返す。
/// WS ハンドシェイク (pump 用) は即座に閉じる。
struct MockUpstream {
    port: u16,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl MockUpstream {
    fn start() -> MockUpstream {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let join = thread::spawn(move || {
            while !stop_thread.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        thread::spawn(move || handle_conn(stream));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        MockUpstream {
            port,
            stop,
            join: Some(join),
        }
    }
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // accept を起こすために 1 回だけ接続する。
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn handle_conn(mut s: TcpStream) {
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let mut raw = Vec::new();
    let mut buf = [0u8; 1024];
    while find_sub(&raw, b"\r\n\r\n").is_none() {
        match s.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(_) => return,
        }
    }
    let head = String::from_utf8_lossy(&raw);
    let first = head.lines().next().unwrap_or("");
    if first.contains(" /v1/slow ") {
        // 応答せず保持する (view 側の VIEW_API_TIMEOUT_MS で 504 になる)。
        thread::sleep(Duration::from_secs(5));
        return;
    }
    if head.to_ascii_lowercase().contains("upgrade: websocket") {
        // pump の WS 接続は閉じる (再接続ループはテストに影響しない)。
        return;
    }
    let body = r#"{"ok":true}"#;
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = s.write_all(resp.as_bytes());
    let _ = s.flush();
}

// ───────────────────────── denno-view 起動 ─────────────────────────

/// 起動中の denno-view。Drop で子プロセスを落とす。
struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn get(&self, target: &str) -> Resp {
        request(&self.addr(), "GET", target)
    }

    fn head(&self, target: &str) -> Resp {
        request_head(&self.addr(), "GET", target)
    }

    fn method(&self, method: &str, target: &str) -> Resp {
        request(&self.addr(), method, target)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。
/// `envs` は追加の環境変数 (VIEW_TRACE_DIR / VIEW_API_TIMEOUT_MS など)。
fn start_view(upstream: &str, envs: &[(&str, String)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", upstream)
            // 配信経路の分岐を固定する (テストランナーの環境変数に依存しない)。
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
            .env_remove("VIEW_API_TIMEOUT_MS")
            .env_remove("VIEW_PROXY_MAX_BODY")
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
                break; // bind 失敗で即終了した個体
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 && r.text().starts_with("<!DOCTYPE html>") {
                    return View { child, port };
                }
                break; // 別プロセスが応答している — このポートは捨てる
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve / on any candidate port");
}

/// テスト用トレースディレクトリ。Drop で丸ごと消す。
struct TraceDir {
    path: PathBuf,
}

impl TraceDir {
    fn new() -> TraceDir {
        use std::sync::atomic::AtomicU64;
        // 同一プロセス内で並列に走るテスト同士の衝突を避ける。
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "denno-view-3084-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("create trace dir");
        std::fs::write(
            path.join("ok.jsonl"),
            "{\"seq\":1,\"kind\":\"ServerInfo\"}\n{\"seq\":2,\"kind\":\"KvUsage\"}\n",
        )
        .expect("write trace file");
        // 一覧に出てはいけないもの (サブディレクトリ / 非 jsonl / ドットファイル)。
        std::fs::create_dir_all(path.join("sub")).expect("create subdir");
        std::fs::write(path.join("notes.txt"), "not a trace\n").expect("write non-jsonl");
        std::fs::write(path.join(".hidden.jsonl"), "{}\n").expect("write dotfile");
        TraceDir { path }
    }

    fn path_str(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TraceDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ───────────────────────── 共通の検証 ─────────────────────────

fn assert_csp_exact(r: &Resp, what: &str) {
    let csp = r
        .csp()
        .unwrap_or_else(|| panic!("{what}: CSP ヘッダが無い"));
    assert_eq!(
        csp, CSP_POLICY,
        "{what}: CSP が既存ポリシーから変わっている (弱体化の疑い)"
    );
    let lower = csp.to_ascii_lowercase();
    for needle in [
        "default-src 'self'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "object-src 'none'",
        "form-action 'self'",
    ] {
        assert!(
            lower.contains(needle),
            "{what}: CSP に {needle:?} が無い: {csp:?}"
        );
    }
    assert!(
        !lower.contains("unsafe-eval"),
        "{what}: CSP が unsafe-eval を許す: {csp:?}"
    );
    assert!(
        !lower.contains("frame-ancestors 'self'") && !lower.contains("frame-ancestors *"),
        "{what}: frame-ancestors が 'none' 以外: {csp:?}"
    );
    for scheme in ["http:", "https:", "ws:", "wss:"] {
        assert!(
            !lower.contains(scheme),
            "{what}: CSP が外部スキーム {scheme:?} を許す: {csp:?}"
        );
    }
}

fn assert_uniform_security_headers(r: &Resp, what: &str) {
    assert_csp_exact(r, what);
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: X-Content-Type-Options は nosniff"
    );
    assert_eq!(
        r.header("referrer-policy"),
        Some(REFERRER_POLICY),
        "{what}: Referrer-Policy は {REFERRER_POLICY}"
    );
}

fn assert_no_leak(r: &Resp, what: &str) {
    let body = r.text();
    for marker in LEAK_MARKERS {
        assert!(
            !body.contains(marker),
            "{what}: 本文に上流情報 {marker:?} が漏れている: {body:?}"
        );
    }
    for (k, val) in &r.headers {
        for marker in LEAK_MARKERS {
            assert!(
                !val.contains(marker),
                "{what}: ヘッダ {k} に上流情報 {marker:?} が漏れている: {val:?}"
            );
        }
    }
    assert!(
        r.header("x-powered-by").is_none(),
        "{what}: x-powered-by を漏らしている"
    );
}

// ───────────────────────── テスト ─────────────────────────

/// 1. 200 / 400 / 404 / 405 / 502 / 504 と /events /traces /api/* /chat の
///    すべてに CSP / nosniff / Referrer-Policy が同一値で付く。
#[test]
fn security_headers_are_uniform_across_every_route_class() {
    let traces = TraceDir::new();
    let closed = "ws://127.0.0.1:1/v1/telemetry/ws";
    let a = start_view(closed, &[("VIEW_TRACE_DIR", traces.path_str())]);

    let mock = MockUpstream::start();
    let b = start_view(
        &format!("ws://127.0.0.1:{}/v1/telemetry/ws", mock.port),
        &[("VIEW_API_TIMEOUT_MS", "300".to_string())],
    );

    // (label, 期待 status, Resp)
    let samples: Vec<(&str, u16, Resp)> = vec![
        ("GET / (200)", 200, a.get("/")),
        ("GET /status (200)", 200, a.get("/status")),
        ("GET /healthz (200)", 200, a.get("/healthz")),
        ("GET /traces (200)", 200, a.get("/traces")),
        ("GET /traces/ok.jsonl (200)", 200, a.get("/traces/ok.jsonl")),
        ("GET /events (200)", 200, a.head("/events")),
        ("GET /ws (400)", 400, a.get("/ws")),
        ("GET /api/%zz (400)", 400, a.get("/api/%zz")),
        (
            "GET /no-such-route-3084 (404)",
            404,
            a.get("/no-such-route-3084"),
        ),
        (
            "GET /traces/missing.jsonl (404)",
            404,
            a.get("/traces/missing.jsonl"),
        ),
        ("POST / (405)", 405, a.method("POST", "/")),
        ("HEAD /ws (405)", 405, a.method("HEAD", "/ws")),
        (
            "GET /api/v1/model/shape (502)",
            502,
            a.get("/api/v1/model/shape"),
        ),
        ("POST /chat (502)", 502, a.method("POST", "/chat")),
        ("GET /api/v1/slow (504)", 504, b.get("/api/v1/slow")),
        ("GET /api/v1/ok (200)", 200, b.get("/api/v1/ok")),
        ("POST /chat (200)", 200, b.method("POST", "/chat")),
    ];

    let mut seen_status = Vec::new();
    let mut csp_values: Vec<(String, String)> = Vec::new();
    let mut referrer_values: Vec<(String, String)> = Vec::new();

    for (label, want, r) in &samples {
        assert_eq!(r.status, *want, "{label}: status");
        seen_status.push(*want);

        assert_uniform_security_headers(r, label);
        // 上流情報の漏えい検査はエラー応答だけを対象にする
        // (同梱 HTML は SVG の xmlns などで "http://" を正当に含む)。
        if *want >= 400 {
            assert_no_leak(r, label);
        }

        csp_values.push((label.to_string(), r.csp().unwrap().to_string()));
        referrer_values.push((
            label.to_string(),
            r.header("referrer-policy").unwrap().to_string(),
        ));

        // エラー応答は必ず no-store。
        if *want >= 400 {
            assert!(
                r.cache_control().contains("no-store"),
                "{label}: エラー応答が no-store でない: {:?}",
                r.header("cache-control")
            );
        }
    }

    // 要求した status クラスが全部標本に入っていること (空振り防止)。
    for want in [200u16, 400, 404, 405, 502, 504] {
        assert!(
            seen_status.contains(&want),
            "status {want} の標本が無い: {seen_status:?}"
        );
    }

    // 全標本で値が完全一致していること。
    let (first_label, first_csp) = csp_values.first().expect("標本が空").clone();
    for (label, csp) in &csp_values {
        assert_eq!(
            csp, &first_csp,
            "{label}: CSP が {first_label} と異なる: {csp:?} vs {first_csp:?}"
        );
    }
    for (label, rp) in &referrer_values {
        assert_eq!(
            rp, REFERRER_POLICY,
            "{label}: Referrer-Policy が想定と異なる: {rp:?}"
        );
    }
}

/// 2. `/events` (SSE) はストリームでもヘッダが揃い、CSP が弱まっていない。
#[test]
fn sse_stream_carries_security_headers_before_body() {
    let a = start_view("ws://127.0.0.1:1/v1/telemetry/ws", &[]);
    let r = a.head("/events");

    assert_eq!(r.status, 200, "GET /events");
    assert!(
        r.content_type_lower().starts_with("text/event-stream"),
        "GET /events の Content-Type: {:?}",
        r.header("content-type")
    );
    assert_uniform_security_headers(&r, "GET /events");
    assert!(
        r.cache_control().contains("no-cache"),
        "GET /events は no-cache: {:?}",
        r.header("cache-control")
    );
}

/// 3. frame-ancestors の行列: どのルートでも `frame-ancestors 'none'` が
///    ちょうど 1 回だけ現れ、ALLOW-FROM / ワイルドカード / 'self' が無い。
#[test]
fn frame_ancestors_is_none_on_every_route() {
    let traces = TraceDir::new();
    let a = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.path_str())],
    );

    let mut samples: Vec<(String, Resp)> = Vec::new();
    for path in [
        "/",
        "/2d",
        "/3d",
        "/chat",
        "/status",
        "/healthz",
        "/traces",
        "/traces/ok.jsonl",
        "/frames.mjs",
        "/vendor/three.module.js",
    ] {
        samples.push((format!("GET {path}"), a.get(path)));
    }
    samples.push(("GET /events".to_string(), a.head("/events")));
    for path in ["/ws", "/api/%zz"] {
        samples.push((format!("GET {path}"), a.get(path)));
    }
    samples.push(("GET /missing-3084".to_string(), a.get("/missing-3084")));
    samples.push(("POST /".to_string(), a.method("POST", "/")));
    samples.push(("POST /chat".to_string(), a.method("POST", "/chat")));

    for (label, r) in &samples {
        let csp = r
            .csp()
            .unwrap_or_else(|| panic!("{label}: CSP ヘッダが無い"));
        let lower = csp.to_ascii_lowercase();
        let count = lower.matches("frame-ancestors").count();
        assert_eq!(count, 1, "{label}: frame-ancestors が 1 回でない: {csp:?}");
        assert!(
            lower.contains("frame-ancestors 'none'"),
            "{label}: frame-ancestors が 'none' でない: {csp:?}"
        );
        assert!(
            !lower.contains("frame-ancestors 'self'")
                && !lower.contains("frame-ancestors *")
                && !lower.contains("allow-from"),
            "{label}: frame-ancestors が弱められている: {csp:?}"
        );
    }
}

/// 4. Referrer-Policy は全ルートで `no-referrer` のみ。
///    `unsafe-url` / `origin-when-cross-origin` / 複数値の混入を許さない。
#[test]
fn referrer_policy_is_no_referrer_everywhere() {
    let traces = TraceDir::new();
    let a = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.path_str())],
    );

    let mut samples: Vec<(String, Resp)> = Vec::new();
    for path in [
        "/",
        "/2d",
        "/3d",
        "/chat",
        "/status",
        "/traces",
        "/traces/ok.jsonl",
        "/replay",
        "/capture.bin",
        "/tokenizer.json",
        "/frames.mjs",
        "/vendor/three.module.js",
    ] {
        samples.push((format!("GET {path}"), a.get(path)));
    }
    samples.push(("GET /events".to_string(), a.head("/events")));
    for path in ["/ws", "/api/%zz", "/api/v1/model/shape"] {
        samples.push((format!("GET {path}"), a.get(path)));
    }
    samples.push(("GET /missing-3084".to_string(), a.get("/missing-3084")));
    samples.push(("POST /".to_string(), a.method("POST", "/")));
    samples.push(("POST /chat".to_string(), a.method("POST", "/chat")));

    for (label, r) in &samples {
        let rp = r
            .header("referrer-policy")
            .unwrap_or_else(|| panic!("{label}: Referrer-Policy ヘッダが無い"));
        assert_eq!(rp, REFERRER_POLICY, "{label}: Referrer-Policy");
        let lower = rp.to_ascii_lowercase();
        assert!(
            !lower.contains("unsafe-url")
                && !lower.contains("origin-when-cross-origin")
                && !lower.contains(','),
            "{label}: Referrer-Policy が弱い/複数値: {rp:?}"
        );
    }
}
