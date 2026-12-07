//! task 6001: `/game` (Brain-Probe 尋問ゲーム) と 3 つの ES モジュールの
//! ルート契約を固定する。
//!
//! 見ているもの:
//!   1. `/game` は 200 + `text/html; charset=utf-8` + DOCTYPE で、本文は
//!      `game.html` の埋め込み実体とバイト一致する
//!   2. `/brain_map.mjs` `/game_engine.mjs` `/game_scene.mjs` は 200 +
//!      `text/javascript; charset=utf-8` で、埋め込み実体とバイト一致する
//!   3. CSP は既存ページと同一で `script-src 'self'` を含み、nosniff が付く
//!   4. HEAD は GET と status / Content-Type / Content-Length が一致し本文が空
//!   5. POST は 405 + `Allow: GET, HEAD` + 空本文
//!   6. `game.html` にはインライン `<script>` も外部 URL も無い
//!
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。
//! 上流は閉じたポート。ページ配信は上流に依存しない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const GAME_HTML: &str = include_str!("../src/game.html");
const BRAIN_MAP: &str = include_str!("../src/brain_map.mjs");
const GAME_ENGINE: &str = include_str!("../src/game_engine.mjs");
const GAME_SCENE: &str = include_str!("../src/game_scene.mjs");
const GAME_PROGRESSION: &str = include_str!("../src/game_progression.mjs");
const GAME_AUDIO: &str = include_str!("../src/game_audio.mjs");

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

    fn content_type(&self) -> String {
        self.header("content-type").unwrap_or("").to_ascii_lowercase()
    }

    fn cache_control(&self) -> String {
        self.header("cache-control").unwrap_or("").to_ascii_lowercase()
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn allow_set(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .header("allow")
            .unwrap_or("")
            .split(',')
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .collect();
        v.sort();
        v.dedup();
        v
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

fn request(addr: &str, method: &str, target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {target}"))
        .unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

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

fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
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

/// `<script ...>` の開始タグを集める (終了タグは含めない)。
fn script_open_tags(html: &str) -> Vec<String> {
    let lower = html.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find("<script") {
        let start = from + rel;
        let rest = &html[start..];
        let end = rest.find('>').map(|p| start + p).unwrap_or(html.len());
        out.push(html[start..end].to_string());
        from = end + 1;
    }
    out
}

#[test]
fn game_page_is_served_with_embedded_bytes_and_zero_inline_scripts() {
    let v = start_view();
    let r = v.get("/game");
    assert_eq!(r.status, 200, "GET /game status");
    assert_eq!(
        r.content_type(),
        "text/html; charset=utf-8",
        "GET /game content-type"
    );
    assert_eq!(r.cache_control(), "no-cache", "GET /game cache-control");
    assert_eq!(
        r.content_length(),
        Some(r.body.len()),
        "GET /game content-length"
    );
    assert_eq!(r.body, GAME_HTML.as_bytes(), "GET /game が game.html と違う");
    assert!(r.text().starts_with("<!DOCTYPE html>"));

    // インライン script を 1 つも持たない (すべて src 付き)。
    let tags = script_open_tags(&r.text());
    assert!(!tags.is_empty(), "/game に script タグが無い");
    for tag in &tags {
        assert!(
            tag.to_ascii_lowercase().contains("src="),
            "インライン script がある: {tag}"
        );
    }
    // 外部 URL を持たない。
    let lower = r.text().to_ascii_lowercase();
    assert!(!lower.contains("http://"), "/game に外部 URL がある");
    assert!(!lower.contains("https://"), "/game に外部 URL がある");
    assert!(!lower.contains("onclick="), "/game にインラインイベントがある");

    // game.html が参照する画面足場が実際に 200 で解決する。
    let scene = v.get("/game_scene.mjs");
    assert_eq!(scene.status, 200, "GET /game_scene.mjs status");
}

#[test]
fn game_modules_are_served_as_embedded_javascript() {
    let v = start_view();
    for (route, src) in [
        ("/brain_map.mjs", BRAIN_MAP),
        ("/game_engine.mjs", GAME_ENGINE),
        ("/game_scene.mjs", GAME_SCENE),
        ("/game_progression.mjs", GAME_PROGRESSION),
        ("/game_audio.mjs", GAME_AUDIO),
    ] {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        assert_eq!(
            r.content_type(),
            "text/javascript; charset=utf-8",
            "GET {route} content-type"
        );
        assert_eq!(r.cache_control(), "no-cache", "GET {route} cache-control");
        assert_eq!(r.body, src.as_bytes(), "GET {route} が埋め込み実体と違う");
        assert!(!r.body.is_empty(), "GET {route} 本文が空");
        assert!(!r.text().contains('\u{0}'), "GET {route} に NUL バイト");
    }
}

#[test]
fn game_routes_share_csp_and_nosniff_with_existing_pages() {
    let v = start_view();
    let base = v.get("/3d");
    assert_eq!(base.status, 200);
    let base_csp = base
        .header("content-security-policy")
        .expect("GET /3d に CSP が無い")
        .to_string();

    for route in [
        "/game",
        "/brain_map.mjs",
        "/game_engine.mjs",
        "/game_scene.mjs",
        "/game_progression.mjs",
        "/game_audio.mjs",
    ] {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        assert_eq!(
            r.header("content-security-policy"),
            Some(base_csp.as_str()),
            "GET {route} の CSP が既存ページと違う"
        );
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "GET {route} に nosniff が無い"
        );
        assert_eq!(
            r.header("referrer-policy"),
            Some("no-referrer"),
            "GET {route} に no-referrer が無い"
        );
    }
    assert!(
        base_csp.contains("script-src 'self'"),
        "CSP に script-src 'self' が無い: {base_csp}"
    );
    // style-src はインライン属性のため 'unsafe-inline' のまま。script-src は
    // 'self' + 既存ページのハッシュだけで、/game 用に緩めていない。
    let script_src = base_csp
        .split(';')
        .find(|d| d.trim_start().starts_with("script-src"))
        .unwrap_or("");
    assert!(
        !script_src.contains("'unsafe-inline'") && !script_src.contains("'unsafe-eval'"),
        "script-src が緩い: {script_src}"
    );
}

#[test]
fn game_routes_head_matches_get_and_post_is_405() {
    let v = start_view();
    for route in [
        "/game",
        "/brain_map.mjs",
        "/game_engine.mjs",
        "/game_scene.mjs",
        "/game_progression.mjs",
        "/game_audio.mjs",
    ] {
        let get = v.get(route);
        assert_eq!(get.status, 200, "GET {route} status");
        let head = v.method("HEAD", route);
        assert_eq!(head.status, get.status, "HEAD {route} status");
        assert!(head.body.is_empty(), "HEAD {route} に本文が付いている");
        assert_eq!(
            head.content_type(),
            get.content_type(),
            "HEAD {route} の Content-Type"
        );
        assert_eq!(
            head.content_length(),
            get.content_length(),
            "HEAD {route} の Content-Length"
        );

        for method in ["POST", "PUT", "DELETE"] {
            let r = v.method(method, route);
            assert_eq!(r.status, 405, "{method} {route} は 405");
            assert_eq!(
                r.allow_set(),
                vec!["GET".to_string(), "HEAD".to_string()],
                "{method} {route} の Allow"
            );
            assert!(r.body.is_empty(), "{method} {route} の本文は空");
            assert!(
                !r.content_type().starts_with("text/html"),
                "{method} {route} の 405 が HTML MIME"
            );
        }
    }
}
