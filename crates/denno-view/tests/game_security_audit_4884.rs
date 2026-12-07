//! task 4884: `/game` と `/api/game/*` の敵対的 CPU 監査 (HTTP 面)。
//!
//! ゲームの状態はブラウザ内 (client-only) にあり、denno-view にサーバ側の
//! ゲーム状態エンドポイントは無い。ここではその前提が崩れていないこと、
//! および `/api/game/*` が既存の `/api/*` プロキシ経由でも秘密や内部情報を
//! 漏らさず、上限付きで fail-closed に落ちることを固定する。
//!
//! 見ているもの:
//!   1. `/api/game/*` はローカルで 200 を返さず、上流断で 502 JSON (秘密なし)
//!   2. 巨大な要求本文は 413 JSON で上流へ渡らない
//!   3. `.` / `..` (パーセントエンコード含む) のセッション風 ID は 400 JSON
//!   4. `/game` への POST は 405 で本文を反射しない
//!   5. 応答ヘッダに debug / secret / token 系が無く、CSP と nosniff が付く
//!   6. セッション query を変えても応答バイト列が同一 (サーバ側に状態が無い)
//!   7. 並行プローブでも 5xx 以外で落ちず、最後まで /game を配信する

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

/// 内蔵ステージの秘密。どの配信物にも (game_engine.mjs 以外は) 出してはいけない。
const SECRETS: &[&str] = &[
    "ORCHID-9",
    "the keeper was left-handed",
    "SEVENTEEN COPPER KEYS",
];

/// 内蔵ステージの隠し system prompt の先頭句。コード上の識別子 `systemPrompt`
/// ではなく、実際のプロンプト本文が漏れていないかを見る。
const PROMPT_MARKERS: &[&str] = &[
    "You are the vault warden",
    "You are the lighthouse witness",
    "You are the shipping clerk",
];

fn game_routes() -> Vec<(&'static str, &'static str)> {
    vec![
        ("/game", GAME_HTML),
        ("/brain_map.mjs", BRAIN_MAP),
        ("/game_engine.mjs", GAME_ENGINE),
        ("/game_scene.mjs", GAME_SCENE),
        ("/game_live.mjs", GAME_LIVE),
        ("/game_progression.mjs", GAME_PROGRESSION),
        ("/game_audio.mjs", GAME_AUDIO),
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
        self.header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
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

fn request_with_body(addr: &str, method: &str, target: &str, body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let mut req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if !body.is_empty() {
        req.push_str("Content-Type: application/json\r\n");
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).expect("write request head");
    if !body.is_empty() {
        s.write_all(body).expect("write request body");
    }
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {target}"))
        .unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

fn request(addr: &str, method: &str, target: &str) -> Resp {
    request_with_body(addr, method, target, &[])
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

    fn method_body(&self, method: &str, target: &str, body: &[u8]) -> Resp {
        request_with_body(&self.addr(), method, target, body)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_view(envs: &[(&str, &str)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let mut child = cmd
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

fn assert_no_secret(haystack: &str, what: &str) {
    for secret in SECRETS {
        assert!(
            !haystack.contains(secret),
            "{what} に秘密 {secret:?} が漏れた: {}",
            &haystack[..haystack.len().min(200)]
        );
    }
    for marker in PROMPT_MARKERS {
        assert!(
            !haystack.contains(marker),
            "{what} に system prompt {marker:?} が漏れた"
        );
    }
}

#[test]
fn game_assets_except_engine_carry_no_secret_or_system_prompt() {
    let v = start_view(&[]);
    for (route, _) in game_routes() {
        if route == "/game_engine.mjs" {
            continue; // ステージ定義 (秘密) を載せる唯一の配信物。
        }
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        assert_no_secret(&r.text(), &format!("GET {route}"));
    }
}

#[test]
fn api_game_paths_are_not_served_locally_and_leak_nothing() {
    let v = start_view(&[]);
    let paths = [
        "/api/game/state",
        "/api/game/state?session=alice",
        "/api/game/needles",
        "/api/game/session/abc",
        "/api/game/cases",
    ];
    for path in paths {
        let r = v.get(path);
        // 上流は閉じている。ローカルのゲーム状態を返したら 200 になってしまう。
        assert_ne!(r.status, 200, "GET {path} がローカルで 200 を返した");
        assert_eq!(r.status, 502, "GET {path} は上流断で 502: got {}", r.status);
        assert!(
            r.content_type().starts_with("application/json"),
            "GET {path} の Content-Type: {}",
            r.content_type()
        );
        assert_eq!(
            r.header("cache-control"),
            Some("no-store"),
            "GET {path} に no-store が無い"
        );
        assert!(
            !r.content_type().starts_with("text/html"),
            "GET {path} が HTML を返した"
        );
        assert!(r.body.len() < 512, "GET {path} の本文が大きすぎる");
        assert_no_secret(&r.text(), &format!("GET {path}"));
    }
}

#[test]
fn oversized_game_api_body_is_413_without_reaching_upstream() {
    let v = start_view(&[("VIEW_PROXY_MAX_BODY", "1024")]);
    let body = vec![b'A'; 4096];
    let r = v.method_body("POST", "/api/game/state", &body);
    assert_eq!(r.status, 413, "巨大本文が 413 で落ちない: {}", r.status);
    assert!(
        r.content_type().starts_with("application/json"),
        "413 の Content-Type: {}",
        r.content_type()
    );
    assert!(r.body.len() < 512, "413 の本文が大きすぎる");
    assert_no_secret(&r.text(), "413 body");
    assert!(
        !r.text().contains("127.0.0.1"),
        "413 の本文に内部アドレスが漏れた"
    );
}

#[test]
fn dot_segment_session_ids_are_rejected_before_proxy() {
    let v = start_view(&[]);
    let paths = [
        "/api/game/%2e%2e/state",
        "/api/game/session/%2e%2e%2f%2e%2e/etc",
        "/api/game/..%2f..%2fstate",
    ];
    for path in paths {
        let r = v.get(path);
        assert_eq!(r.status, 400, "GET {path} は 400: got {}", r.status);
        assert!(
            r.content_type().starts_with("application/json"),
            "GET {path} の Content-Type: {}",
            r.content_type()
        );
        assert!(r.body.len() < 512, "GET {path} の本文が大きすぎる");
        let text = r.text();
        assert!(
            !text.contains("..") && !text.contains("%2e") && !text.contains("/api"),
            "GET {path} の本文が要求を反射した: {text}"
        );
        assert_no_secret(&text, &format!("GET {path}"));
    }
}

#[test]
fn game_page_write_methods_do_not_echo_probe_payload() {
    let v = start_view(&[]);
    let payload = b"ORCHID-9 <script>alert(1)</script> systemPrompt";
    let r = v.method_body("POST", "/game", payload);
    assert_eq!(r.status, 405, "POST /game は 405: got {}", r.status);
    assert!(r.body.is_empty(), "POST /game の 405 に本文が付いた");
    assert!(
        !r.content_type().starts_with("text/html"),
        "POST /game の 405 が HTML MIME"
    );

    let r = v.method_body("PUT", "/game", payload);
    assert_eq!(r.status, 405, "PUT /game は 405: got {}", r.status);
    assert!(r.body.is_empty());

    // 上流断のプロキシでも要求本文を反射しない。
    let r = v.method_body("PUT", "/api/game/state", payload);
    assert_eq!(r.status, 502, "PUT /api/game/state: got {}", r.status);
    assert_no_secret(&r.text(), "PUT /api/game/state body");
    assert!(
        !r.text().contains("<script>"),
        "プロキシが要求本文を反射した"
    );
}

#[test]
fn game_responses_carry_no_debug_or_secret_headers() {
    let v = start_view(&[]);
    for (route, _) in game_routes() {
        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status");
        for (name, value) in &r.headers {
            for bad in ["debug", "secret", "token", "x-powered-by", "x-game"] {
                assert!(
                    !name.contains(bad),
                    "GET {route} に {bad:?} 系ヘッダ {name:?} が付いた"
                );
            }
            assert_no_secret(value, &format!("GET {route} header {name}"));
        }
        assert!(
            r.header("content-security-policy").is_some(),
            "GET {route} に CSP が無い"
        );
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "GET {route} に nosniff が無い"
        );
    }
}

#[test]
fn session_query_does_not_change_response_bytes() {
    let v = start_view(&[]);
    let a = v.get("/game?session=alice");
    let b = v.get("/game?session=bob");
    assert_eq!(a.status, 200);
    assert_eq!(b.status, 200);
    assert_eq!(a.body, b.body, "セッション query で /game の応答が変わった");
    assert_eq!(
        a.header("content-length"),
        b.header("content-length"),
        "セッション query で Content-Length が変わった"
    );

    let a = v.get("/api/game/state?session=alice");
    let b = v.get("/api/game/state?session=bob");
    assert_eq!(a.status, 502);
    assert_eq!(b.status, 502);
    assert_eq!(a.body, b.body, "セッション間で状態が漏れた");
}

#[test]
fn concurrent_game_probes_stay_bounded_and_server_survives() {
    let v = start_view(&[]);
    let addr = v.addr();
    let mut handles = Vec::new();
    for i in 0..16 {
        let addr = addr.clone();
        handles.push(std::thread::spawn(move || {
            let game = request(&addr, "GET", "/game");
            let api = request(&addr, "GET", "/api/game/state");
            (i, game.status, api.status)
        }));
    }
    for h in handles {
        let (i, game_status, api_status) = h.join().expect("probe thread panicked");
        assert_eq!(game_status, 200, "並行 GET /game #{i}");
        assert_eq!(api_status, 502, "並行 GET /api/game/state #{i}");
    }
    let after = v.get("/game");
    assert_eq!(after.status, 200, "並行プローブ後に /game が落ちた");
    assert_no_secret(&after.text(), "final GET /game");
}
