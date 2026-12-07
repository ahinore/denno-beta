//! task 6008: `/brain_anatomy_guide.mjs` の HTTP 契約。
//!
//! 3D 脳の 11 パーツ + 6 機能領域の対訳ガイドを配る純モジュール。
//! 見ているもの:
//!   1. GET は 200 + `text/javascript; charset=utf-8` + `no-cache` で
//!      埋め込み実体とバイト一致する
//!   2. CSP (`script-src 'self'`) と nosniff / no-referrer が既存ページと同一
//!   3. HEAD は GET と status / Content-Type / Content-Length が一致し本文が空
//!   4. POST / PUT / DELETE は 405 + `Allow: GET, HEAD`
//!   5. 配信本文が 11 パーツ / 6 領域の ID と純関数の export を持つ
//!
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const GUIDE: &str = include_str!("../src/brain_anatomy_guide.mjs");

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
            let mut s = match TcpStream::connect(&addr) {
                Ok(s) => s,
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };
            s.set_read_timeout(Some(Duration::from_secs(5))).ok();
            let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
            if s.write_all(req.as_bytes()).is_err() {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            let mut raw = Vec::new();
            let _ = s.read_to_end(&mut raw);
            if let Some(r) = parse(&raw, "probe") {
                if r.status == 200 && r.text().starts_with("<!DOCTYPE html>") {
                    return View { child, port };
                }
            }
            break;
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve / on any candidate port");
}

#[test]
fn guide_module_is_served_with_embedded_bytes() {
    let v = start_view();
    let r = v.get("/brain_anatomy_guide.mjs");
    assert_eq!(r.status, 200, "GET /brain_anatomy_guide.mjs status");
    assert_eq!(
        r.content_type(),
        "text/javascript; charset=utf-8",
        "GET /brain_anatomy_guide.mjs content-type"
    );
    assert_eq!(
        r.header("cache-control").unwrap_or("").to_ascii_lowercase(),
        "no-cache",
        "GET /brain_anatomy_guide.mjs cache-control"
    );
    assert_eq!(r.content_length(), Some(r.body.len()));
    assert_eq!(r.body, GUIDE.as_bytes(), "配信本文が埋め込み実体と違う");
    assert!(!r.body.is_empty());
}

#[test]
fn guide_route_shares_csp_and_nosniff() {
    let v = start_view();
    let base = v.get("/3d");
    assert_eq!(base.status, 200);
    let base_csp = base
        .header("content-security-policy")
        .expect("GET /3d に CSP が無い")
        .to_string();
    let r = v.get("/brain_anatomy_guide.mjs");
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-security-policy"), Some(base_csp.as_str()));
    assert_eq!(r.header("x-content-type-options"), Some("nosniff"));
    assert_eq!(r.header("referrer-policy"), Some("no-referrer"));
    assert!(base_csp.contains("script-src 'self'"), "CSP が script-src 'self' でない");
}

#[test]
fn guide_head_matches_get_and_post_is_405() {
    let v = start_view();
    let route = "/brain_anatomy_guide.mjs";
    let get = v.get(route);
    let head = v.method("HEAD", route);
    assert_eq!(head.status, get.status);
    assert!(head.body.is_empty(), "HEAD に本文が付いている");
    assert_eq!(head.content_type(), get.content_type());
    assert_eq!(head.content_length(), get.content_length());

    for method in ["POST", "PUT", "DELETE"] {
        let r = v.method(method, route);
        assert_eq!(r.status, 405, "{method} {route} は 405");
        assert_eq!(
            r.allow_set(),
            vec!["GET".to_string(), "HEAD".to_string()],
            "{method} {route} の Allow"
        );
        assert!(r.body.is_empty());
    }
}

#[test]
fn served_module_covers_all_parts_regions_and_exports() {
    let v = start_view();
    let body = v.get("/brain_anatomy_guide.mjs").text();
    for id in [
        "cerebrum_left",
        "cerebrum_right",
        "cerebellum_left",
        "cerebellum_right",
        "cerebellum_vermis",
        "brainstem",
        "corpus_callosum",
        "thalamus",
        "hippocampus",
        "amygdala",
        "pituitary",
    ] {
        assert!(body.contains(&format!("'{id}'")), "配信本文に {id} が無い");
    }
    for id in ["prefrontal", "broca", "wernicke", "parietal"] {
        assert!(body.contains(&format!("'{id}'")), "配信本文に領域 {id} が無い");
    }
    for export in [
        "export function getAnatomyGuide(",
        "export function listAnatomyGuides(",
        "export function resolveGuideForHit(",
    ] {
        assert!(body.contains(export), "配信本文に {export} が無い");
    }
    // 外部 URL / インライン script を持たない純モジュール。
    assert!(!body.contains("http://") && !body.contains("https://"));
}
