//! task 6005: `/game` 全体のセキュリティ / CSP / XSS / 契約監査。
//!
//! 見ているもの:
//!   1. `/game` と 6001-6004 で足した全 `.mjs` ルートが GET 200 /
//!      正しい MIME / 埋め込み実体とバイト一致 / 有効な UTF-8
//!   2. HEAD は GET と status / Content-Type / Content-Length が一致し本文が空
//!   3. POST / PUT / DELETE は 405 + `Allow: GET, HEAD` + 空本文 + 非 HTML MIME
//!   4. CSP は既存ページと完全一致し、`script-src 'self'` を含み、
//!      `'unsafe-inline'` / `'unsafe-eval'` / 外部スキーム / ワイルドカードを
//!      script-src に持たない。`x-content-type-options: nosniff` が付く
//!   5. 配信バイト列の静的走査: インライン `<script>` 0、`innerHTML` /
//!      `outerHTML` / `insertAdjacentHTML` / `document.write` 0、`eval(` /
//!      `new Function` 0、外部 `http://` / `https://` の script・asset URL 0
//!
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status / ヘッダ / 本文バイト列をそのまま見る。上流は閉じたポート。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const GAME_HTML: &str = include_str!("../src/game.html");
const BRAIN_MAP: &str = include_str!("../src/brain_map.mjs");
const GAME_ENGINE: &str = include_str!("../src/game_engine.mjs");
const GAME_SCENE: &str = include_str!("../src/game_scene.mjs");
const GAME_LIVE: &str = include_str!("../src/game_live.mjs");
const GAME_PROGRESSION: &str = include_str!("../src/game_progression.mjs");
const GAME_AUDIO: &str = include_str!("../src/game_audio.mjs");

/// `(route, embedded source, is_html)`。6001-6004 で足した全ルート。
fn game_routes() -> Vec<(&'static str, &'static str, bool)> {
    vec![
        ("/game", GAME_HTML, true),
        ("/brain_map.mjs", BRAIN_MAP, false),
        ("/game_engine.mjs", GAME_ENGINE, false),
        ("/game_scene.mjs", GAME_SCENE, false),
        ("/game_live.mjs", GAME_LIVE, false),
        ("/game_progression.mjs", GAME_PROGRESSION, false),
        ("/game_audio.mjs", GAME_AUDIO, false),
    ]
}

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

/// 指定ディレクティブ (`script-src` など) の中身を返す。
fn csp_directive<'a>(csp: &'a str, name: &str) -> &'a str {
    csp.split(';')
        .map(|d| d.trim())
        .find(|d| d.split_whitespace().next() == Some(name))
        .unwrap_or("")
}

#[test]
fn every_game_route_serves_embedded_utf8_with_exact_mime() {
    let v = start_view();
    for (route, src, is_html) in game_routes() {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        let want_mime = if is_html {
            "text/html; charset=utf-8"
        } else {
            "text/javascript; charset=utf-8"
        };
        assert_eq!(r.content_type(), want_mime, "GET {route} content-type");
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "GET {route} content-length"
        );
        assert_eq!(r.body, src.as_bytes(), "GET {route} が埋め込み実体と違う");
        assert!(!r.body.is_empty(), "GET {route} 本文が空");
        assert!(
            std::str::from_utf8(&r.body).is_ok(),
            "GET {route} が有効な UTF-8 でない"
        );
        assert!(!r.body.contains(&0), "GET {route} に NUL バイト");
        if is_html {
            assert!(
                r.text().starts_with("<!DOCTYPE html>"),
                "GET {route} が DOCTYPE で始まらない"
            );
        }
    }
}

#[test]
fn head_matches_get_and_write_methods_are_405() {
    let v = start_view();
    for (route, _, _) in game_routes() {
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
        assert_eq!(
            head.header("content-security-policy"),
            get.header("content-security-policy"),
            "HEAD {route} の CSP"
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
            assert_eq!(
                r.header("x-content-type-options"),
                Some("nosniff"),
                "{method} {route} に nosniff が無い"
            );
        }
    }
}

#[test]
fn game_routes_share_strict_csp_with_existing_pages() {
    let v = start_view();
    let base = v.get("/3d");
    assert_eq!(base.status, 200);
    let base_csp = base
        .header("content-security-policy")
        .expect("GET /3d に CSP が無い")
        .to_string();
    let script_src = csp_directive(&base_csp, "script-src");
    assert!(
        script_src.contains("'self'"),
        "script-src に 'self' が無い: {script_src:?}"
    );
    assert!(
        !script_src.contains("'unsafe-inline'"),
        "script-src が 'unsafe-inline' を含む: {script_src:?}"
    );
    assert!(
        !script_src.contains("'unsafe-eval'"),
        "script-src が 'unsafe-eval' を含む: {script_src:?}"
    );
    assert!(
        !base_csp.contains('*'),
        "CSP にワイルドカードがある: {base_csp:?}"
    );
    for scheme in ["http:", "https:", "ws:", "wss:", "//"] {
        assert!(
            !base_csp.to_ascii_lowercase().contains(scheme),
            "CSP に外部スキーム {scheme:?} がある: {base_csp:?}"
        );
    }

    for (route, _, _) in game_routes() {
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
}

#[test]
fn served_game_assets_have_no_inline_script_or_dangerous_dom_sinks() {
    let v = start_view();
    // 危険な sink。ゲームのどのモジュールにも 1 つも無いことを固定する
    // (表示はすべて textContent / createElement で組む)。
    const FORBIDDEN: &[&str] = &[
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "document.writeln",
        "eval(",
        "new Function",
        "srcdoc=",
    ];
    for (route, _, is_html) in game_routes() {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        let body = r.text();
        for needle in FORBIDDEN {
            assert!(
                !body.contains(needle),
                "{route} に危険な sink {needle:?} がある"
            );
        }
        // 外部 URL (script / asset) を持たない。
        assert!(
            !body.to_ascii_lowercase().contains("http://"),
            "{route} に外部 http:// URL がある"
        );
        assert!(
            !body.to_ascii_lowercase().contains("https://"),
            "{route} に外部 https:// URL がある"
        );
        if is_html {
            let tags = script_open_tags(&body);
            assert!(!tags.is_empty(), "{route} に script タグが無い");
            for tag in &tags {
                assert!(
                    tag.to_ascii_lowercase().contains("src="),
                    "{route} にインライン script がある: {tag}"
                );
            }
            assert!(
                !body.to_ascii_lowercase().contains("onclick="),
                "{route} にインラインイベントハンドラがある"
            );
        }
    }
}
