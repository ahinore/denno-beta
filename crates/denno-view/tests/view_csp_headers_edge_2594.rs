//! task 2594: denno-view の CSP / `x-content-type-options: nosniff` /
//! `Cache-Control` を **全 status クラス** (200 / 400 / 404 / 405 / 502) で固定し、
//! 502 の本文が上流 URL を漏らさないことを検査する。
//!
//! `view_csp_xss_audit_2486.rs` は 200 / 404 / 405 の CSP を見ているが、
//! 400 と 502 のヘッダ、および `Cache-Control` の路由ごとの意味論は未固定。
//! 本ファイルはその隙間だけを見る。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status / ヘッダ / 本文バイト列をそのまま見る。
//!
//! 上流 (denno サーバー) は存在しない前提。`VIEW_UPSTREAM` は閉じたポートを指す。
//!
//! 見ているもの:
//!   1. 200 / 400 / 404 / 405 / 502 の全クラスに CSP と nosniff が同一値で付く
//!   2. `Cache-Control` が路由の意味論どおり:
//!      - 動的 JSON / エラー / 未設定 404 は `no-store`
//!      - 同梱 JS と上流中継の 200 は `no-cache`
//!      - 同梱 vendor の 200 だけ `public, max-age` (404 は `no-store`)
//!      - HTML と未知ルートの 404/405 は公開キャッシュを名乗らない
//!   3. 502 の本文が固定 JSON (`upstream unreachable` / `api_error`) で、
//!      scheme / host / port / upstream path を一切含まない
//!   4. 400 の本文も同様に内部 URL を含まない

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 502 の契約本文 (これ以外の情報を足さない)。
const BAD_GATEWAY_BODY: &str = r#"{"error":{"message":"upstream unreachable","type":"api_error"}}"#;

/// 上流 URL の断片。応答本文・ヘッダのどちらにも現れてはいけない。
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
    "8098",
    "8090",
];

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

    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない: {e}: {}", self.text()))
    }
}

fn parse(raw: &[u8], what: &str) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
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
        request(&self.addr(), "GET", target)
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
fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            // 上流は意図的に閉じたポート。ページ配信は上流に依存しない。
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
            // 配信経路の分岐を固定する (テストランナーの環境変数に依存しない)。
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

/// 200 / 400 / 404 / 405 / 502 を 1 つ以上ずつ含む標本。
/// `(label, 期待 status, Resp)`。
fn status_classes(v: &View) -> Vec<(&'static str, u16, Resp)> {
    vec![
        ("/ (200)", 200, v.get("/")),
        ("/status (200)", 200, v.get("/status")),
        ("/frames.mjs (200)", 200, v.get("/frames.mjs")),
        (
            "/vendor/three.module.js (200)",
            200,
            v.get("/vendor/three.module.js"),
        ),
        ("GET /ws (400)", 400, v.get("/ws")),
        ("GET /api/%zz (400)", 400, v.get("/api/%zz")),
        (
            "GET /no-such-route-2594 (404)",
            404,
            v.get("/no-such-route-2594"),
        ),
        ("GET /tokenizer.json (404)", 404, v.get("/tokenizer.json")),
        ("POST / (405)", 405, v.method("POST", "/")),
        ("HEAD /ws (405)", 405, v.method("HEAD", "/ws")),
        (
            "GET /api/v1/model/shape (502)",
            502,
            v.get("/api/v1/model/shape"),
        ),
        ("POST /chat (502)", 502, v.method("POST", "/chat")),
    ]
}

fn assert_no_leak(r: &Resp, what: &str) {
    let body = r.text();
    for marker in LEAK_MARKERS {
        assert!(
            !body.contains(marker),
            "{what} の本文に上流情報 {marker:?} が漏れている: {body:?}"
        );
    }
    for (k, val) in &r.headers {
        for marker in LEAK_MARKERS {
            assert!(
                !val.contains(marker),
                "{what} のヘッダ {k} に上流情報 {marker:?} が漏れている: {val:?}"
            );
        }
    }
}

/// 1. CSP と nosniff が 200 / 400 / 404 / 405 / 502 のすべてに同一値で付く。
#[test]
fn csp_and_nosniff_are_uniform_across_every_status_class() {
    let v = start_view();
    let samples = status_classes(&v);

    let mut seen_status = Vec::new();
    let mut csp_values: Vec<(String, String)> = Vec::new();

    for (label, want, r) in &samples {
        assert_eq!(r.status, *want, "{label}: status");
        seen_status.push(*want);

        let csp = r
            .header("content-security-policy")
            .unwrap_or_else(|| panic!("{label}: CSP ヘッダが無い"))
            .to_string();
        assert!(!csp.trim().is_empty(), "{label}: CSP ヘッダが空: {csp:?}");
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "{label}: x-content-type-options は nosniff"
        );

        // report-only があるなら本番 CSP と同じ基準で厳格性を見る。
        if let Some(ro) = r.header("content-security-policy-report-only") {
            assert_strict_csp(ro, &format!("{label} (report-only)"));
        }
        csp_values.push((label.to_string(), csp));
    }

    // 5 クラスすべてが標本に入っていること (空振り防止)。
    for want in [200u16, 400, 404, 405, 502] {
        assert!(
            seen_status.contains(&want),
            "status {want} の標本が無い: {seen_status:?}"
        );
    }

    let (first_label, first_csp) = csp_values.first().expect("標本が空").clone();
    for (label, csp) in &csp_values {
        assert_eq!(
            csp, &first_csp,
            "{label}: CSP が {first_label} と異なる: {csp:?} vs {first_csp:?}"
        );
        assert_strict_csp(csp, label);
    }
}

fn assert_strict_csp(csp: &str, ctx: &str) {
    let lower = csp.to_ascii_lowercase();
    for needle in [
        "default-src 'self'",
        "script-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "form-action 'self'",
    ] {
        assert!(
            lower.contains(needle),
            "{ctx}: CSP に {needle:?} が無い: {csp:?}"
        );
    }
    assert!(
        !lower.contains("unsafe-eval"),
        "{ctx}: CSP が unsafe-eval を許す: {csp:?}"
    );
    assert!(
        !lower
            .split(|c: char| c.is_whitespace() || c == ';')
            .any(|t| t == "*"),
        "{ctx}: CSP にワイルドカードがある: {csp:?}"
    );
    for scheme in ["http:", "https:", "ws:", "wss:"] {
        assert!(
            !lower.contains(scheme),
            "{ctx}: CSP が外部スキーム {scheme:?} を許す: {csp:?}"
        );
    }
}

/// 2. `Cache-Control` が路由の意味論どおり。
#[test]
fn cache_control_matches_each_route_class() {
    let v = start_view();

    // 動的 JSON と未設定 404 は no-store。
    for path in ["/status", "/healthz"] {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path}");
        assert_eq!(r.cache_control(), "no-store", "GET {path} は no-store");
    }
    for path in ["/tokenizer.json", "/replay", "/capture.bin"] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は未設定で 404");
        assert_eq!(
            r.cache_control(),
            "no-store",
            "GET {path} の 404 は no-store"
        );
    }

    // 同梱 JS は no-cache (毎回再検証。ビルド世代の取り違えを避ける)。
    for path in [
        "/frames.mjs",
        "/view2d.mjs",
        "/dash.mjs",
        "/chat.mjs",
        "/reconnect.mjs",
        "/arch2d.mjs",
        "/nodes2d.mjs",
        "/hud2d.mjs",
        "/keys3d.mjs",
    ] {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path}");
        assert_eq!(r.cache_control(), "no-cache", "GET {path} は no-cache");
    }

    // 上流中継の 200 (/v1/limits は上流断でも fallback 200) は no-cache。
    let limits = v.get("/v1/limits");
    assert_eq!(limits.status, 200, "GET /v1/limits");
    assert_eq!(
        limits.cache_control(),
        "no-cache",
        "GET /v1/limits は no-cache"
    );

    // 同梱 vendor だけが公開キャッシュ可。404 は no-store。
    let vendor = v.get("/vendor/three.module.js");
    assert_eq!(vendor.status, 200, "GET vendor");
    assert_eq!(
        vendor.cache_control(),
        "public, max-age=3600",
        "vendor 200 の Cache-Control"
    );
    let vendor_404 = v.get("/vendor/no-such-asset-2594.js");
    assert_eq!(vendor_404.status, 404, "GET 未知 vendor");
    assert_eq!(
        vendor_404.cache_control(),
        "no-store",
        "vendor 404 は no-store"
    );

    // エラー応答 (400 / 502) は no-store。
    let bad = v.get("/api/%zz");
    assert_eq!(bad.status, 400, "GET /api/%zz");
    assert_eq!(bad.cache_control(), "no-store", "400 は no-store");
    let gw = v.get("/api/v1/model/shape");
    assert_eq!(gw.status, 502, "GET /api/…");
    assert_eq!(gw.cache_control(), "no-store", "502 は no-store");
    let chat = v.method("POST", "/chat");
    assert_eq!(chat.status, 502, "POST /chat");
    assert_eq!(
        chat.cache_control(),
        "no-store",
        "POST /chat の 502 は no-store"
    );

    // HTML / 実装ソース JSON / axum 既定の 404・405 は公開キャッシュを名乗らない。
    let mut no_public: Vec<(&str, Resp)> = vec![
        ("/", v.get("/")),
        ("/2d", v.get("/2d")),
        ("/3d", v.get("/3d")),
        ("/chat", v.get("/chat")),
        ("/code/src", v.get("/code/src")),
        ("unknown 404", v.get("/no-such-route-2594")),
        ("POST / 405", v.method("POST", "/")),
        ("GET /ws 400", v.get("/ws")),
    ];
    for (label, r) in no_public.drain(..) {
        let cc = r.cache_control();
        assert!(
            !cc.contains("public") && !cc.contains("max-age"),
            "{label} が公開キャッシュを名乗る: {cc:?}"
        );
    }

    // 全標本を通した不変条件: `public` を名乗るのは 200 の vendor だけ。
    let vendor_ok = v.get("/vendor/addons/controls/OrbitControls.js");
    assert_eq!(vendor_ok.status, 200, "GET vendor addon");
    assert!(
        vendor_ok.cache_control().contains("public"),
        "vendor addon 200 は public: {:?}",
        vendor_ok.cache_control()
    );
    for (label, _, r) in status_classes(&v) {
        let cc = r.cache_control();
        if cc.contains("public") {
            assert!(
                label.contains("/vendor/"),
                "{label}: 200 vendor 以外が public を名乗る: {cc:?}"
            );
        }
    }
}

/// 3. 502 の本文は固定 JSON で、上流 URL を一切含まない。
#[test]
fn bad_gateway_is_fixed_json_without_upstream_url() {
    let v = start_view();

    let expected: serde_json::Value =
        serde_json::from_str(BAD_GATEWAY_BODY).expect("BAD_GATEWAY_BODY が JSON でない");

    for target in [
        "/api/v1/model/shape",
        "/api/v1/model/shape?q=%41",
        "/api/v1/intervene",
        "/api/v1/limits",
        "/api/%41%42%43",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 502, "GET {target} は上流不在で 502");
        assert!(
            r.content_type_lower().starts_with("application/json"),
            "GET {target} の Content-Type: {:?}",
            r.header("content-type")
        );
        assert_eq!(r.cache_control(), "no-store", "GET {target} は no-store");
        assert_eq!(r.text(), BAD_GATEWAY_BODY, "GET {target} の 502 本文");
        assert_eq!(r.json(), expected, "GET {target} の 502 JSON");
        assert_no_leak(&r, &format!("GET {target}"));
    }

    // メソッドを変えても同じ本文 (中継は any())。
    for method in ["POST", "PUT", "DELETE", "OPTIONS"] {
        let r = v.method(method, "/api/v1/intervene");
        assert_eq!(r.status, 502, "{method} /api/… は 502");
        assert_eq!(r.text(), BAD_GATEWAY_BODY, "{method} /api/… の 502 本文");
        assert_no_leak(&r, &format!("{method} /api/…"));
    }

    // HEAD はヘッダだけ (本文なし) でも同じ status / セキュリティヘッダ。
    let head = v.method("HEAD", "/api/v1/model/shape");
    assert_eq!(head.status, 502, "HEAD /api/…");
    assert!(head.body.is_empty(), "HEAD /api/… に本文が付く");
    assert_eq!(
        head.header("x-content-type-options"),
        Some("nosniff"),
        "HEAD 502 の nosniff"
    );
    assert!(
        head.header("content-security-policy").is_some(),
        "HEAD 502 の CSP"
    );

    // POST /chat も同じ 502 契約。
    let chat = v.method("POST", "/chat");
    assert_eq!(chat.status, 502, "POST /chat");
    assert_eq!(chat.text(), BAD_GATEWAY_BODY, "POST /chat の 502 本文");
    assert_eq!(chat.json(), expected, "POST /chat の 502 JSON");
    assert_no_leak(&chat, "POST /chat");

    // 400 も内部 URL を出さない (壊れたパーセント列は上流へ流さない)。
    for target in ["/api/%zz", "/api/v1/model/shape?x=%zz", "/api/v1/%zz"] {
        let r = v.get(target);
        assert_eq!(r.status, 400, "GET {target} は 400");
        assert_eq!(
            r.json()["error"]["type"],
            "invalid_request_error",
            "GET {target}: {}",
            r.text()
        );
        assert_no_leak(&r, &format!("GET {target}"));
    }
}
