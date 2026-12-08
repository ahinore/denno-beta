//! task 4974: denno-view の Sculta GLB ローダー / 解剖ガイド / 軟組織物理 /
//! 合成 Web Audio の敵対的 CPU 監査 (HTTP / CSP 面)。
//!
//! 対象ルート: `/game`, `/glb_loader.mjs`, `/brain_anatomy_guide.mjs`,
//! `/brain_physics.mjs`, `/game_audio.mjs`, `/game_scene.mjs`,
//! `/assets/brain_sculta.glb`。
//!
//! 見ているもの:
//!   1. すべて 200 で、`X-Content-Type-Options: nosniff` と厳格な CSP が付く
//!   2. CSP の `script-src` は `'self'` のみで `'unsafe-inline'` / `'unsafe-eval'` /
//!      ワイルドカード / 外部 URL を含まない
//!   3. `HEAD` は GET と同じ content-type / content-length で本文なし
//!   4. 書き込み系メソッドは 405 + `Allow: GET,HEAD` で本文を反射しない
//!   5. `/assets/brain_sculta.glb` は正しい glTF バイナリ (magic / version / chunk)
//!   6. game.html と新モジュールに inline script / inline handler / 外部 URL /
//!      innerHTML sink が無い (XSS / prototype-pollution の入口を残さない)
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存の `assets_audit_1309.rs` と同じく、本物のバイナリを空きポートで起動し、
//! 生の HTTP/1.1 を喋って応答をそのまま見る。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn allow(&self) -> Vec<String> {
        self.header("allow")
            .unwrap_or("")
            .split(',')
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// CSP の指定ディレクティブ (`script-src` など) の中身だけ返す。
    fn csp_directive(&self, name: &str) -> Option<String> {
        let policy = self.header("content-security-policy")?;
        policy.split(';').find_map(|part| {
            let mut it = part.trim().split_whitespace();
            let key = it.next()?;
            if key.eq_ignore_ascii_case(name) {
                Some(it.collect::<Vec<_>>().join(" "))
            } else {
                None
            }
        })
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

/// 監査対象ルートと期待 content-type の先頭。
const ROUTES: &[(&str, &str)] = &[
    ("/game", "text/html"),
    ("/glb_loader.mjs", "text/javascript"),
    ("/brain_anatomy_guide.mjs", "text/javascript"),
    ("/brain_physics.mjs", "text/javascript"),
    ("/game_audio.mjs", "text/javascript"),
    ("/game_scene.mjs", "text/javascript"),
    ("/assets/brain_sculta.glb", "model/gltf-binary"),
];

#[test]
fn sculta_routes_have_nosniff_and_strict_csp() {
    let v = start_view();
    for (route, ct) in ROUTES {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        assert!(
            r.content_type().starts_with(ct),
            "GET {route} content-type: {:?}",
            r.content_type()
        );
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "GET {route} に nosniff が無い"
        );
        assert_eq!(
            r.header("cache-control"),
            Some("no-cache"),
            "GET {route} cache-control"
        );

        let csp = r
            .header("content-security-policy")
            .unwrap_or_else(|| panic!("GET {route} に CSP が無い"));
        assert!(
            csp.contains("default-src 'self'"),
            "GET {route} CSP に default-src 'self' が無い: {csp}"
        );
        assert!(
            csp.contains("frame-ancestors 'none'"),
            "GET {route} CSP に frame-ancestors 'none' が無い: {csp}"
        );
        assert!(
            !csp.contains("http://") && !csp.contains("https://"),
            "GET {route} CSP に外部 URL: {csp}"
        );
        assert!(
            !csp.split_whitespace().any(|t| t == "*"),
            "GET {route} CSP にワイルドカード: {csp}"
        );

        // script-src は 'self' と sha256 ハッシュだけ。inline / eval は不可。
        let script_src = r
            .csp_directive("script-src")
            .unwrap_or_else(|| panic!("GET {route} CSP に script-src が無い: {csp}"));
        assert!(
            script_src.split_whitespace().any(|t| t == "'self'"),
            "GET {route} script-src に 'self' が無い: {script_src}"
        );
        assert!(
            !script_src.contains("'unsafe-inline'"),
            "GET {route} script-src が 'unsafe-inline' を許す: {script_src}"
        );
        assert!(
            !script_src.contains("'unsafe-eval'"),
            "GET {route} script-src が 'unsafe-eval' を許す: {script_src}"
        );
        assert!(
            !script_src.contains('*'),
            "GET {route} script-src にワイルドカード: {script_src}"
        );
        assert!(
            !script_src.contains("http"),
            "GET {route} script-src に外部 URL: {script_src}"
        );
    }
}

#[test]
fn sculta_routes_support_head_and_reject_writes() {
    let v = start_view();
    for (route, _) in ROUTES {
        let get = v.get(route);
        assert_eq!(get.status, 200, "GET {route}");

        let head = v.method("HEAD", route);
        assert_eq!(head.status, 200, "HEAD {route} status");
        assert_eq!(
            head.content_type(),
            get.content_type(),
            "HEAD {route} content-type が GET と違う"
        );
        assert!(
            head.body.is_empty(),
            "HEAD {route} が本文 {} bytes を返した",
            head.body.len()
        );
        if let (Some(h), Some(g)) = (head.content_length(), get.content_length()) {
            assert_eq!(h, g, "HEAD {route} content-length が GET と違う");
        }

        for method in ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"] {
            let r = v.method(method, route);
            assert_eq!(r.status, 405, "{method} {route} は 405 のはず");
            let allow = r.allow();
            assert!(
                allow.contains(&"GET".to_string()),
                "{method} {route} の Allow に GET が無い: {allow:?}"
            );
            assert!(
                allow.contains(&"HEAD".to_string()),
                "{method} {route} の Allow に HEAD が無い: {allow:?}"
            );
            assert!(
                !allow.contains(&method.to_string()),
                "{method} {route} の Allow が自分を含む: {allow:?}"
            );
            assert!(
                r.body.is_empty(),
                "{method} {route} の 405 本文が空でない: {} bytes",
                r.body.len()
            );
        }
    }
}

#[test]
fn served_glb_is_valid_gltf_binary() {
    let v = start_view();
    let r = v.get("/assets/brain_sculta.glb");
    assert_eq!(r.status, 200);
    assert_eq!(r.content_type(), "model/gltf-binary");
    let body = &r.body;
    assert!(body.len() > 12, "glb が短すぎる: {} bytes", body.len());
    assert_eq!(
        r.content_length(),
        Some(body.len()),
        "content-length 不一致"
    );

    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]])
    };
    assert_eq!(&body[0..4], b"glTF", "magic が glTF でない");
    assert_eq!(u32_at(4), 2, "glTF version が 2 でない");
    let total = u32_at(8) as usize;
    assert!(
        total <= body.len(),
        "total length {total} > body {}",
        body.len()
    );
    assert!(total >= 20, "total length {total} が小さすぎる");

    // 最初の chunk は JSON。長さがバッファ内に収まること。
    let chunk_len = u32_at(12) as usize;
    let chunk_type = u32_at(16);
    assert_eq!(chunk_type, 0x4e4f534a, "先頭 chunk が JSON でない");
    assert!(
        20 + chunk_len <= total,
        "JSON chunk {chunk_len}B が total {total}B を超える"
    );
    let json = std::str::from_utf8(&body[20..20 + chunk_len]).expect("JSON chunk が UTF-8 でない");
    assert!(
        json.contains("\"accessors\""),
        "JSON chunk に accessors が無い"
    );
    assert!(json.contains("\"meshes\""), "JSON chunk に meshes が無い");
}

#[test]
fn game_html_and_guide_have_no_inline_or_external_xss_vectors() {
    let v = start_view();

    let html = v.get("/game").text();
    let lower = html.to_ascii_lowercase();
    assert!(!lower.contains("<script>"), "game.html に inline <script>");
    assert!(
        !lower.contains("javascript:"),
        "game.html に javascript: URL"
    );
    assert!(
        !lower.contains("http://") && !lower.contains("https://"),
        "game.html に外部 URL"
    );
    // 属性としての inline handler (` on...=`) を検出する。
    let bytes = html.as_bytes();
    for i in 0..bytes.len().saturating_sub(3) {
        if bytes[i] == b' ' && (bytes[i + 1] == b'o' || bytes[i + 1] == b'O') {
            let rest = &lower[i + 1..];
            if let Some(eq) = rest.find('=') {
                let name = &rest[..eq];
                if name.len() <= 16
                    && name.starts_with('o')
                    && name.chars().all(|c| c.is_ascii_alphanumeric())
                {
                    panic!("game.html に inline handler の疑い: on{}=...", &name[1..]);
                }
            }
        }
    }
    // 新モジュールは外部 URL も innerHTML sink も持たない。
    for route in [
        "/brain_anatomy_guide.mjs",
        "/glb_loader.mjs",
        "/brain_physics.mjs",
        "/game_audio.mjs",
        "/game_scene.mjs",
    ] {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route}");
        let src = r.text();
        assert!(
            !src.contains("http://") && !src.contains("https://"),
            "{route} に外部 URL"
        );
        assert!(!src.contains("innerHTML"), "{route} に innerHTML sink");
        assert!(!src.contains("document.write"), "{route} に document.write");
        assert!(!src.contains("eval("), "{route} に eval(");
    }

    // 解剖ガイドは純データ。配信バイト列にタグを埋め込んでいないこと。
    let guide = v.get("/brain_anatomy_guide.mjs").text();
    assert!(
        !guide.contains("<script"),
        "brain_anatomy_guide.mjs に <script"
    );
    assert!(
        !guide.contains("onerror=") && !guide.contains("onload="),
        "brain_anatomy_guide.mjs に inline handler 文字列"
    );
}
