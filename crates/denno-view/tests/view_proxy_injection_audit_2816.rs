//! task 2816: denno-view のアセット配信と上流プロキシを
//! 「クエリ注入の反射」と「上流の 4 つの壊れ方」の軸で監査する。
//!
//! 1. HTML / JS / CSS 系の配信ルート (`/`, `/2d`, `/3d`, `/vendor/*`, `*.mjs`) が
//!    - クエリ文字列を本文・ヘッダへ一切反射しない (バイト列がクエリ無しと同一)
//!    - 厳格な CSP と `x-content-type-options: nosniff` を付ける
//!    - 資産種別ごとの正確な Content-Type を返す
//! 2. 上流プロキシ (`/api/*`, `/chat`) をローカルの TCP モックに向け、
//!    (a) 接続拒否 (b) タイムアウト超の黙り込み (c) 壊れた HTTP 応答
//!    (d) 巨大ヘッダ の 4 通りで、内部ホスト / ポートを漏らさず panic せずに
//!    502 / 504 を返すことを固定する。
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。
//! 上流モックは 127.0.0.1 だけで待ち受ける (外部ネットワークは使わない)。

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

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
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

/// 上流の壊れ方。
#[derive(Clone, Copy, Debug)]
enum Fault {
    /// 正常応答 (陽性対照)。
    Ok,
    /// 黙り込む (要求は読むが応答を書かない)。
    Hang,
    /// HTTP として解釈できないバイト列を返す。
    Malformed,
    /// 巨大ヘッダを返す (ヘッダ上限超過)。
    OversizedHeaders,
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_request(s: &mut TcpStream) -> Option<(String, String)> {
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
            return Some((method, target));
        }
    }
}

fn handle_conn(mut s: TcpStream, _port: u16, fault: Fault) {
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let Some((_method, target)) = read_request(&mut s) else {
        return;
    };
    // pump_upstream の WS ハンドシェイクは常に失敗させる (応答せず閉じる)。
    if target.starts_with("/v1/telemetry/ws") {
        return;
    }
    match fault {
        Fault::Ok => {
            let body = "{\"ok\":true}";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
        }
        Fault::Hang => {
            // 接続は保ったまま応答しない。テスト側は 500ms で打ち切る。
            thread::sleep(Duration::from_secs(30));
        }
        Fault::Malformed => {
            // status 行が HTTP として不正 + 制御バイト混じりのヘッダ。
            let _ = s.write_all(b"NOT-HTTP/1.1 200 OK\r\n\x01\x02bad header\r\n\r\n");
            let _ = s.write_all(b"HTTP/1.1 XX Nope\r\n\r\n");
            let _ = s.flush();
        }
        Fault::OversizedHeaders => {
            // 1 本 8 KiB のヘッダを 200 本 (= 1.6 MiB) 返す。hyper のヘッダ
            // バッファ上限を超えるので、上流応答として解釈できず 502 になる。
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\n");
            let pad = "x".repeat(8 * 1024);
            for i in 0..200 {
                let _ = s.write_all(format!("X-Pad-{i}: {pad}\r\n").as_bytes());
            }
            let _ = s.write_all(b"Content-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}");
            let _ = s.flush();
        }
    }
}

/// 127.0.0.1 で待ち受ける上流モック。Drop で accept スレッドを止める。
struct Mock {
    port: u16,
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
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        thread::spawn(move || handle_conn(stream, port, fault));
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

    /// 接続拒否の上流: 空きポートを確保してすぐ手放す (誰も待ち受けない)。
    fn refused() -> Mock {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind reserved port");
        let port = l.local_addr().unwrap().port();
        drop(l);
        Mock {
            port,
            stop: Arc::new(AtomicBool::new(true)),
            handle: None,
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
            // 上流の黙り込みは 500ms で打ち切る (テストを短く保つ)。
            .env("VIEW_API_TIMEOUT_MS", "500")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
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
    ];
    for needle in &needles {
        assert!(
            !all.contains(needle.as_str()),
            "{label} が内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

/// 厳格 CSP と nosniff。CSP はワイルドカード源も外部ホストも持たない。
fn assert_security_headers(label: &str, r: &Raw) -> String {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{label} に CSP が無い"))
        .to_string();
    let lower = csp.to_ascii_lowercase();
    for needle in [
        "default-src 'self'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "object-src 'none'",
    ] {
        assert!(
            lower.contains(needle),
            "{label} の CSP に {needle:?} が無い: {csp:?}"
        );
    }
    assert!(
        !csp.contains('*'),
        "{label} の CSP にワイルドカードがある: {csp:?}"
    );
    assert!(
        !lower.contains("http://") && !lower.contains("https://"),
        "{label} の CSP に外部ホストがある: {csp:?}"
    );
    assert!(
        !lower.contains("unsafe-eval"),
        "{label} の CSP が unsafe-eval を許す: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label} の x-content-type-options"
    );
    csp
}

// ────────────── 1. アセット配信: クエリ反射なし / MIME / CSP ──────────────

/// (ルート, 期待する Content-Type)。CSS は各ページの `<style>` に埋め込まれて
/// いるので独立した CSS ルートは無く、代わりに 404 側で `text/css` を名乗らない
/// ことを見る。
const ASSETS: &[(&str, &str)] = &[
    ("/", "text/html; charset=utf-8"),
    ("/2d", "text/html; charset=utf-8"),
    ("/3d", "text/html; charset=utf-8"),
    ("/chat", "text/html; charset=utf-8"),
    ("/frames.mjs", "text/javascript; charset=utf-8"),
    ("/view2d.mjs", "text/javascript; charset=utf-8"),
    ("/dash.mjs", "text/javascript; charset=utf-8"),
    ("/vendor/three.module.js", "text/javascript; charset=utf-8"),
    (
        "/vendor/addons/controls/OrbitControls.js",
        "text/javascript; charset=utf-8",
    ),
    (
        "/vendor/addons/postprocessing/Pass.js",
        "text/javascript; charset=utf-8",
    ),
    (
        "/vendor/addons/shaders/CopyShader.js",
        "text/javascript; charset=utf-8",
    ),
];

/// 反射していれば応答に現れるはずの断片。
const INJECTIONS: &[(&str, &[&str])] = &[
    (
        "?x=%3Cscript%3Ealert(1)%3C%2Fscript%3E",
        &["<script>alert(1)</script>", "alert(1)"],
    ),
    (
        "?next=//evil.example%2Fpwn&q=%22%3E%3Cimg%20src=x%20onerror=alert(1)%3E",
        &["evil.example", "onerror=alert(1)"],
    ),
    ("?%0d%0aX-Injected:%20yes", &["X-Injected", "X-injected"]),
    ("?path=..%2F..%2Fetc%2Fpasswd", &["../..", "etc/passwd"]),
];

#[test]
fn asset_routes_do_not_reflect_query_and_keep_exact_mime_and_csp() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

    for (path, want_ctype) in ASSETS {
        let base = v.get(path);
        assert_eq!(base.status, 200, "GET {path} status");
        assert_eq!(
            base.content_type(),
            *want_ctype,
            "GET {path} の Content-Type が資産種別と違う"
        );
        assert_eq!(
            base.content_length(),
            Some(base.body.len()),
            "GET {path} の Content-Length が本文長と一致しない"
        );
        let base_csp = assert_security_headers(&format!("GET {path}"), &base);
        assert!(
            !base.body.is_empty(),
            "GET {path} の本文が空 (配信されていない)"
        );

        for (query, needles) in INJECTIONS {
            let target = format!("{path}{query}");
            let r = v.get(&target);
            assert_eq!(r.status, 200, "GET {target} status");
            assert_eq!(
                r.content_type(),
                *want_ctype,
                "GET {target} の Content-Type がクエリで変わった"
            );
            assert_eq!(
                r.body, base.body,
                "GET {target} の本文がクエリ無しと不一致 (クエリを反射している)"
            );
            assert_eq!(
                r.content_length(),
                Some(r.body.len()),
                "GET {target} の Content-Length が本文長と一致しない"
            );
            // CSP はクエリで変わらない (応答ごとに動的生成していない)。
            assert_eq!(
                assert_security_headers(&format!("GET {target}"), &r),
                base_csp,
                "GET {target} の CSP がクエリ無しと違う"
            );
            let all = String::from_utf8_lossy(&r.raw).into_owned();
            for needle in *needles {
                assert!(
                    !all.contains(needle),
                    "GET {target} がクエリ断片 {needle:?} を反射している"
                );
            }
            // 注入クエリで余計なヘッダが生えていない。
            for forbidden in ["set-cookie", "location", "x-injected", "refresh"] {
                assert!(
                    r.header(forbidden).is_none(),
                    "GET {target} に {forbidden} ヘッダが生えた: {:?}",
                    r.header(forbidden)
                );
            }
        }
    }

    // 未知の vendor パスは 404 で、クエリを付けても 200 にならない。
    for target in [
        "/vendor/nope.js",
        "/vendor/nope.js?x=1",
        "/vendor/addons/../../../etc/passwd",
        "/vendor/%2e%2e%2f%2e%2e%2fetc%2fpasswd?cb=%3Cscript%3E",
        "/vendor/nope.js?cb=<script>",
    ] {
        let r = v.get(target);
        assert!(
            r.status == 404 || r.status == 400,
            "GET {target} は 404/400 のはず (got {})",
            r.status
        );
        assert!(
            !r.content_type().starts_with("text/html"),
            "GET {target} の拒否応答が HTML MIME: {:?}",
            r.content_type()
        );
        let body = r.text();
        // 生の `<` など URI として不正な文字は hyper がルーティング前に 400 で
        // 弾く。この 400 はミドルウェアを通らないので CSP が付かないが、本文は
        // 空で反射も無い — 安全側なので許容する。axum まで届いた応答は必ず
        // セキュリティヘッダを持つ。
        if r.status == 400 && r.body.is_empty() {
            assert!(
                r.header("content-security-policy").is_none()
                    && r.header("x-content-type-options").is_none(),
                "GET {target}: 空の 400 に中途半端なヘッダが付いている"
            );
        } else {
            assert_security_headers(&format!("GET {target}"), &r);
        }
        for needle in ["<script>", "passwd", "root:x:", "/work/", "/etc/"] {
            assert!(
                !body.contains(needle),
                "GET {target} の拒否本文に {needle:?} が漏れる: {body:?}"
            );
        }
    }
}

// ────────────── 2. 上流の壊れ方ごとの 502 / 504 ──────────────

/// 陽性対照 + 接続拒否。
#[test]
fn refused_upstream_returns_502_without_leak_for_api_and_chat() {
    let ok = Mock::start(Fault::Ok);
    let v = start_view(&ok);
    let good = v.get("/api/v1/model/shape");
    assert_eq!(good.status, 200, "正常な上流は 200 を素通しする");
    assert_no_leak("ok /api", &good, ok.port);

    let refused = Mock::refused();
    let v = start_view(&refused);

    let r = v.get("/api/v1/model/shape");
    assert_eq!(r.status, 502, "接続拒否の上流は 502");
    assert_eq!(r.content_type(), "application/json", "502 の Content-Type");
    let body = r.text();
    assert!(
        body.contains("upstream unreachable") && body.contains("\"api_error\""),
        "502 の本文が契約と違う: {body:?}"
    );
    assert_eq!(
        r.content_length(),
        Some(r.body.len()),
        "502 の Content-Length が本文長と一致しない"
    );
    assert_security_headers("502 /api", &r);
    assert_no_leak("502 /api", &r, refused.port);

    let c = v.post("/chat", r#"{"model":"denno","stream":false}"#);
    assert_eq!(c.status, 502, "接続拒否の上流は /chat でも 502");
    assert!(
        c.text().contains("upstream unreachable"),
        "/chat 502 の本文が契約と違う: {:?}",
        c.text()
    );
    assert_no_leak("/chat 502", &c, refused.port);

    // 一連の失敗の後もサーバーは生きている (panic していない)。
    assert_eq!(v.get("/").status, 200, "失敗後にサーバーが死んだ");
}

/// 黙り込む上流 → /api も /chat も 504 で打ち切る。
#[test]
fn hanging_upstream_returns_504_within_timeout_for_api_and_chat() {
    let mock = Mock::start(Fault::Hang);
    let v = start_view(&mock);

    let t0 = Instant::now();
    let r = v.get("/api/v1/model/shape");
    let api_elapsed = t0.elapsed();
    assert_eq!(r.status, 504, "黙り込む上流は /api で 504");
    assert!(
        api_elapsed < Duration::from_secs(5),
        "/api の 504 まで {api_elapsed:?} かかった (タイムアウトが効いていない)"
    );
    let body = r.text();
    assert!(
        body.contains("upstream timeout") && body.contains("\"api_error\""),
        "504 の本文が契約と違う: {body:?}"
    );
    assert_security_headers("504 /api", &r);
    assert_no_leak("504 /api", &r, mock.port);

    // /chat は接続と応答ヘッダの待ちに同じ上限が掛かる (SSE 本文は対象外)。
    let t0 = Instant::now();
    let c = v.post("/chat", r#"{"model":"denno","stream":true}"#);
    let chat_elapsed = t0.elapsed();
    assert_eq!(c.status, 504, "黙り込む上流は /chat でも 504");
    assert!(
        chat_elapsed < Duration::from_secs(5),
        "/chat の 504 まで {chat_elapsed:?} かかった (タイムアウトが効いていない)"
    );
    assert!(
        c.text().contains("upstream timeout"),
        "/chat 504 の本文が契約と違う: {:?}",
        c.text()
    );
    assert_security_headers("504 /chat", &c);
    assert_no_leak("504 /chat", &c, mock.port);

    assert_eq!(v.get("/").status, 200, "504 の後にサーバーが死んだ");
}

/// 壊れた HTTP 応答 (不正な status 行 / 制御バイト入りヘッダ) → 502。
#[test]
fn malformed_upstream_response_returns_502_without_leak() {
    let mock = Mock::start(Fault::Malformed);
    let v = start_view(&mock);

    let r = v.get("/api/v1/model/shape");
    assert_eq!(r.status, 502, "壊れた上流応答は 502");
    assert_eq!(r.content_type(), "application/json", "502 の Content-Type");
    assert!(
        r.text().contains("upstream unreachable"),
        "502 の本文が契約と違う: {:?}",
        r.text()
    );
    assert_security_headers("502 malformed", &r);
    assert_no_leak("502 malformed", &r, mock.port);

    let c = v.post("/chat", r#"{"model":"denno","stream":false}"#);
    assert_eq!(c.status, 502, "壊れた上流応答は /chat でも 502");
    assert_no_leak("/chat malformed", &c, mock.port);

    assert_eq!(v.get("/").status, 200, "502 の後にサーバーが死んだ");
}

/// 巨大ヘッダ (ヘッダ上限超過) → 502。部分データを本文へ漏らさない。
#[test]
fn oversized_upstream_headers_return_502_without_leak() {
    let mock = Mock::start(Fault::OversizedHeaders);
    let v = start_view(&mock);

    let t0 = Instant::now();
    let r = v.get("/api/v1/model/shape");
    let elapsed = t0.elapsed();
    assert_eq!(r.status, 502, "巨大ヘッダの上流は 502");
    assert!(
        elapsed < Duration::from_secs(10),
        "巨大ヘッダの 502 まで {elapsed:?} かかった"
    );
    assert_eq!(r.content_type(), "application/json", "502 の Content-Type");
    let body = r.text();
    assert!(
        body.contains("upstream unreachable"),
        "502 の本文が契約と違う: {body:?}"
    );
    // 上流の巨大ヘッダ (X-Pad-*) が中継で漏れていない。
    assert!(
        !body.contains("X-Pad-") && !body.to_ascii_lowercase().contains("x-pad-"),
        "上流のヘッダが 502 本文に漏れている"
    );
    assert_eq!(
        r.content_length(),
        Some(r.body.len()),
        "502 の Content-Length が本文長と一致しない"
    );
    assert_security_headers("502 oversized", &r);
    assert_no_leak("502 oversized", &r, mock.port);

    assert_eq!(v.get("/").status, 200, "502 の後にサーバーが死んだ");
}
