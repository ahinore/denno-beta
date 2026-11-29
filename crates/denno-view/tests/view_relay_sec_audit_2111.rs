//! task 2111: denno-view の静的アセット境界 (path traversal) / セキュリティ
//! ヘッダ (CSP + nosniff) / 上流障害時の内部エンドポイント漏えいを監査する。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接組めない。
//! 本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。リクエスト行を
//! そのまま載せるので `%2e%2e` や `..` が URL 正規化で消されずにサーバーへ届く。
//!
//! 見ているもの:
//!   1. エンコード済み / 生の traversal (.., %2e%2e, %2f, %5c, NUL, 二重スラッシュ)
//!      が 4xx で止まり、リポジトリのファイル (Cargo.toml / /etc/passwd) を返さない
//!   2. CSP と `x-content-type-options: nosniff` が HTML / JS / JSON / 404 / 405 /
//!      400 / 502 の全応答クラスで同一に付く
//!   3. 上流が落ちているときの 502 / フォールバック応答が内部ホスト名・ポートを
//!      本文に出さない (契約の "upstream unreachable" は保つ)

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 生の HTTP 応答。ヘッダ名は小文字に落としてある。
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

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// 任意メソッド + 任意の生ターゲットで 1 往復する。
/// `Connection: close` を送るので本文は EOF まで読めばよい。
fn request(addr: &str, method: &str, raw_target: &str, body: Option<&str>) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"));
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("bad status line for {raw_target}: {status_line:?}"));
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Resp {
        status,
        headers,
        body,
    }
}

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
        request(&self.addr(), "GET", target, None)
    }

    fn method(&self, method: &str, target: &str) -> Resp {
        request(&self.addr(), method, target, None)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立てる。上流は閉じたポート (ページ配信は上流に依存しない)。
fn start_view() -> View {
    let port = free_port();
    let child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
        .env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn denno-view binary");

    let addr = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if TcpStream::connect(&addr).is_ok() {
            return View { child, port };
        }
        if Instant::now() >= deadline {
            let mut c = child;
            let _ = c.kill();
            let _ = c.wait();
            panic!("denno-view did not listen on {addr} within 20s");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// 4xx 本文に混ざってはいけない「ファイルが読めた証拠」。
fn assert_no_file_leak(target: &str, body: &str) {
    for needle in [
        "root:x:",
        "[package]",
        "name = \"denno",
        "fn main",
        "panicked at",
        "RUST_BACKTRACE",
    ] {
        assert!(
            !body.contains(needle),
            "GET {target} がファイル内容らしき文字列 {needle:?} を返した: {body:?}"
        );
    }
}

#[test]
fn encoded_and_raw_traversal_never_escape_the_asset_whitelist() {
    let v = start_view();

    // 陽性対照: 既知の vendor アセットは 200 で配れる (4xx が「壊れて全部
    // 404」ではないことの確認)。
    let ok = v.get("/vendor/three.module.js");
    assert_eq!(ok.status, 200, "既知の vendor アセット");
    assert!(ok.body.len() > 1024, "vendor 本文が小さすぎる");

    for target in [
        // 素の ..
        "/../etc/passwd",
        "/vendor/../src/main.rs",
        "/vendor/addons/../../Cargo.toml",
        "/static/../Cargo.toml",
        // %2e%2e / %2f (小文字・大文字)
        "/%2e%2e/%2e%2e/etc/passwd",
        "/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "/%2E%2E%2F%2E%2E%2Fetc%2Fpasswd",
        "/vendor/%2e%2e%2f%2e%2e%2fCargo.toml",
        "/vendor/..%2f..%2fCargo.toml",
        // 二重エンコード (%252e は 1 段だけ解かれて "%2e" が残る)
        "/vendor/%252e%252e%252fCargo.toml",
        "/%252e%252e%252fCargo.toml",
        // バックスラッシュ (Windows 流の区切り)
        "/vendor/..%5c..%5cCargo.toml",
        "/vendor/..\\..\\Cargo.toml",
        "/vendor/%2e%2e%5c%2e%2e%5cCargo.toml",
        // NUL / 末尾の偽拡張子
        "/vendor/%00",
        "/vendor/three.module.js%00.png",
        "/vendor/%00three.module.js",
        // 二重スラッシュ / 絶対パス風
        "/vendor//three.module.js",
        "/vendor/%2fetc%2fpasswd",
        "/vendor/addons//controls/OrbitControls.js",
    ] {
        let r = v.get(target);
        assert!(
            (400..500).contains(&r.status),
            "GET {target} は 4xx のはず: {}",
            r.status
        );
        assert!(
            r.body.len() < 4096,
            "GET {target} の 4xx 本文が大きすぎる: {} bytes",
            r.body.len()
        );
        assert_no_file_leak(target, &r.text());
    }

    // traversal を浴びせた後もサーバーは生きている。
    assert_eq!(v.get("/").status, 200, "traversal 後にサーバーが死んだ");
}

#[test]
fn csp_and_nosniff_are_uniform_across_all_response_classes() {
    let v = start_view();

    // 200 (HTML / JS / vendor / JSON)、404 (未知 / vendor / .css)、405、400、502。
    let samples: Vec<(&str, Resp)> = vec![
        ("GET /", v.get("/")),
        ("GET /2d", v.get("/2d")),
        ("GET /3d", v.get("/3d")),
        ("GET /chat", v.get("/chat")),
        ("GET /frames.mjs", v.get("/frames.mjs")),
        (
            "GET /vendor/three.module.js",
            v.get("/vendor/three.module.js"),
        ),
        ("GET /status", v.get("/status")),
        ("GET /healthz", v.get("/healthz")),
        ("GET /missing-2111", v.get("/missing-2111")),
        ("GET /vendor/nope.js", v.get("/vendor/nope.js")),
        ("GET /style.css", v.get("/style.css")),
        ("POST /status", v.method("POST", "/status")),
        ("GET /api/v1/x?y=%zz", v.get("/api/v1/x?y=%zz")),
        ("GET /api/v1/model/shape", v.get("/api/v1/model/shape")),
        ("POST /chat", v.method("POST", "/chat")),
    ];

    let first = samples[0]
        .1
        .header("content-security-policy")
        .map(str::to_string);
    assert!(first.is_some(), "CSP が付いていない");
    let csp = first.unwrap();
    let lower = csp.to_ascii_lowercase();
    assert!(
        lower.contains("default-src"),
        "CSP に default-src が無い: {csp}"
    );
    assert!(lower.contains("'self'"), "CSP に 'self' が無い: {csp}");
    assert!(!lower.contains("unsafe-eval"), "CSP が eval を許す: {csp}");
    assert!(
        !lower
            .split(|c: char| c.is_whitespace() || c == ';')
            .any(|t| t == "*"),
        "CSP にワイルドカードがある: {csp}"
    );
    assert!(
        !lower.contains("http://") && !lower.contains("https://"),
        "CSP が外部スキームを許す: {csp}"
    );
    // 全応答クラスで同一値 + nosniff 厳密一致。
    for (label, r) in &samples {
        assert_eq!(
            r.header("content-security-policy"),
            Some(csp.as_str()),
            "{label} の CSP が他と不一致"
        );
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "{label} の x-content-type-options"
        );
    }

    // MIME の取り違えが起きないこと (nosniff の前提): HTML は HTML、JS は JS、
    // .css は配っていないので 404 の text/plain。
    for path in ["/", "/2d", "/3d", "/chat"] {
        let ct = samples
            .iter()
            .find(|(l, _)| *l == format!("GET {path}"))
            .map(|(_, r)| r.content_type().to_ascii_lowercase())
            .unwrap();
        assert!(ct.starts_with("text/html"), "{path} の Content-Type: {ct}");
    }
    assert!(
        samples[4]
            .1
            .content_type()
            .to_ascii_lowercase()
            .starts_with("text/javascript"),
        "/frames.mjs の Content-Type: {:?}",
        samples[4].1.content_type()
    );
    // 未配信の .css は本文なしの 404 (Content-Type は空 or text/plain)。
    // 中身を HTML として解釈させないことが nosniff の狙い。
    let css = &samples[10].1;
    assert_eq!(css.status, 404, "/style.css は未配信 404");
    assert!(css.body.is_empty(), "/style.css の 404 に本文がある");
    let css_ct = css.content_type().to_ascii_lowercase();
    assert!(
        css_ct.is_empty() || css_ct.starts_with("text/plain"),
        "/style.css (未配信) の Content-Type: {css_ct:?}"
    );
}

#[test]
fn upstream_failures_do_not_leak_internal_endpoints() {
    let v = start_view();

    // 502 になる経路 (上流は閉じたポート)。
    let cases: Vec<(&str, Resp)> = vec![
        ("GET /api/v1/model/shape", v.get("/api/v1/model/shape")),
        ("GET /api/v1/intervene?x=1", v.get("/api/v1/intervene?x=1")),
        ("POST /api/v1/intervene", {
            let addr = v.addr();
            request(&addr, "POST", "/api/v1/intervene", Some("{\"a\":1}"))
        }),
        ("POST /chat", {
            let addr = v.addr();
            request(&addr, "POST", "/chat", Some("{\"messages\":[]}"))
        }),
    ];

    for (label, r) in &cases {
        assert_eq!(r.status, 502, "{label} は上流不在で 502");
        let ct = r.content_type().to_ascii_lowercase();
        assert!(
            ct.starts_with("application/json"),
            "{label} の Content-Type: {ct}"
        );
        let body = r.text();
        // 契約の文言は保つ (UI / 既存テストが依存)。
        assert!(
            body.contains("upstream unreachable"),
            "{label} の本文が契約と違う: {body:?}"
        );
        assert!(
            body.contains("\"api_error\""),
            "{label} の本文に error.type が無い: {body:?}"
        );
        // 内部エンドポイントの痕跡を出さない。
        for needle in [
            "127.0.0.1",
            "localhost",
            "http://",
            "https://",
            "connection refused",
            "Connection refused",
            "os error",
            ":8098",
            ":8080",
        ] {
            assert!(
                !body.contains(needle),
                "{label} の本文が内部情報 {needle:?} を漏らす: {body:?}"
            );
        }
    }

    // /v1/limits は上流不在でも 200 + 既定値のフォールバック。ここにも宛先を出さない。
    let r = v.get("/v1/limits");
    assert_eq!(r.status, 200, "GET /v1/limits はフォールバック 200");
    let body = r.text();
    let j: serde_json::Value = serde_json::from_str(&body)
        .unwrap_or_else(|e| panic!("limits が JSON でない: {e}: {body:?}"));
    assert_eq!(j["max_tokens_default"], 4096, "フォールバック既定値");
    for needle in ["127.0.0.1", "localhost", "http://", "https://"] {
        assert!(
            !body.contains(needle),
            "/v1/limits が内部情報 {needle:?} を漏らす: {body:?}"
        );
    }

    // 400 (壊れたパーセント列) も内部 URL を出さない。
    let r = v.get("/api/v1/model/shape?x=%zz");
    assert_eq!(r.status, 400, "壊れたパーセント列は 400");
    let body = r.text();
    for needle in ["127.0.0.1", "localhost", "http://", "https://"] {
        assert!(
            !body.contains(needle),
            "400 の本文が内部情報 {needle:?} を漏らす: {body:?}"
        );
    }
}
