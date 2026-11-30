//! task 3364: denno-view の **静的配信ルート** における HEAD / GET パリティ。
//!
//! 対象は「本文がメモリ上の固定バイト列か、設定済みファイルから決まる」ルート:
//!   - HTML ページ: `/`, `/2d`, `/3d`, `/chat`
//!   - JS モジュール: `/chat.mjs`, `/view2d.mjs`, `/reconnect.mjs`,
//!     `/arch2d.mjs`, `/nodes2d.mjs`, `/hud2d.mjs`, `/dash.mjs`,
//!     `/keys3d.mjs`, `/frames.mjs`
//!   - 同梱アセット: `/vendor/three.module.js` ほか addons、未知名の 404
//!   - 設定ファイル配信: `/tokenizer.json`, `/replay`, `/capture.bin`
//!   - トレース配信: `/traces`, `/traces/<name>.jsonl` (200) と未知名 (404)
//!   - 固定 JSON: `/status`, `/healthz`, `/code/src`
//!
//! 各ルートについて次を固定する:
//!   1. HEAD の status は GET と同じ
//!   2. HEAD のヘッダは GET と同一 (Date は応答時刻なので除外)
//!   3. GET の `Content-Length` は本文の実バイト数と完全一致
//!   4. HEAD の `Content-Length` は GET の値と同一
//!   5. HEAD の本文は 0 バイト
//!
//! ストリーム (`/events`) とプロトコル切替 (`/ws`)、上流依存 (`/api/*`) は
//! 「静的」ではないので対象外。
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::time::{Duration, Instant};

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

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

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|v| v.parse().ok())
    }
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse(raw: &[u8], what: &str) -> Resp {
    let split = find_sub(raw, b"\r\n\r\n")
        .unwrap_or_else(|| panic!("{what}: ヘッダ終端 (\\r\\n\\r\\n) が無い"));
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("{what}: 不正なステータス行: {head:?}"));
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

/// `Connection: close` で 1 往復し、サーバーが閉じるまで読む。
/// HEAD では本文が無いので `read_to_end` はヘッダ直後に終わる。
fn request(addr: &str, method: &str, target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {target}"))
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
    Some(parse(&raw, "probe"))
}

fn free_port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 31000 + (std::process::id() % 400) as u16 * 16;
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

// ───────────────────────── テスト用の配信ファイル ─────────────────────────

/// `/tokenizer.json` `/replay` `/capture.bin` `/traces` を 200 で返させるための
/// 一時ディレクトリ。Drop で丸ごと消す。
struct Fixtures {
    dir: PathBuf,
}

impl Fixtures {
    fn new() -> Fixtures {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "denno-view-3364-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        // tokenizer は JSON として配る (中身は何でもよい)。
        std::fs::write(
            dir.join("tokenizer.json"),
            "{\"model\":{\"type\":\"BPE\"}}\n",
        )
        .expect("write tokenizer");
        // replay / capture はバイナリ (NUL と非 UTF-8 を含め、バイト一致を見る)。
        let replay: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        std::fs::write(dir.join("replay.bin"), &replay).expect("write replay");
        let capture: Vec<u8> = b"DNTL\x01\x00\x02\xff".repeat(257);
        std::fs::write(dir.join("capture.bin"), &capture).expect("write capture");
        // トレースは 1 ファイルだけ置く。
        std::fs::write(
            dir.join("ok.jsonl"),
            "{\"seq\":1,\"kind\":\"ServerInfo\"}\n{\"seq\":2,\"kind\":\"KvUsage\"}\n",
        )
        .expect("write trace");
        Fixtures { dir }
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).to_string_lossy().into_owned()
    }

    fn dir_str(&self) -> String {
        self.dir.to_string_lossy().into_owned()
    }
}

impl Drop for Fixtures {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

// ───────────────────────── denno-view 起動 ─────────────────────────

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_view(fx: &Fixtures) -> View {
    // 上流は閉じたポート。静的ルートは上流に触れない。
    let upstream = "ws://127.0.0.1:1/v1/telemetry/ws";
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", upstream)
            .env("VIEW_TOKENIZER", fx.path("tokenizer.json"))
            .env("VIEW_REPLAY", fx.path("replay.bin"))
            .env("VIEW_CAPTURE", fx.path("capture.bin"))
            .env("VIEW_TRACE_DIR", fx.dir_str())
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_API_TIMEOUT_MS")
            .env_remove("VIEW_PROXY_MAX_BODY")
            .env_remove("VIEW_SSE_KEEPALIVE_MS")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break;
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 && r.body.starts_with(b"<!DOCTYPE html>") {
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

// ───────────────────────── パリティ検証 ─────────────────────────

/// Date は応答時刻なので比較から外す。それ以外の全ヘッダ (順序は問わない) を
/// 名前→値の多重集合として比べる。
fn headers_except_date(r: &Resp) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = r
        .headers
        .iter()
        .filter(|(k, _)| k != "date")
        .cloned()
        .collect();
    v.sort();
    v
}

/// 1 ルートの GET / HEAD を突き合わせる。
fn assert_parity(view: &View, target: &str, expected_status: u16) {
    let addr = view.addr();
    let get = request(&addr, "GET", target);
    let head = request(&addr, "HEAD", target);

    assert_eq!(
        get.status, expected_status,
        "GET {target}: 期待 status {expected_status} だが {}",
        get.status
    );
    assert_eq!(
        head.status, get.status,
        "HEAD {target}: status が GET と違う ({} vs {})",
        head.status, get.status
    );

    assert_eq!(
        headers_except_date(&head),
        headers_except_date(&get),
        "HEAD {target}: ヘッダが GET と一致しない\n  GET : {:?}\n  HEAD: {:?}",
        headers_except_date(&get),
        headers_except_date(&head)
    );

    let get_cl = get
        .content_length()
        .unwrap_or_else(|| panic!("GET {target}: Content-Length が無い"));
    assert_eq!(
        get_cl,
        get.body.len(),
        "GET {target}: Content-Length {get_cl} が実本文 {} バイトと一致しない",
        get.body.len()
    );

    let head_cl = head
        .content_length()
        .unwrap_or_else(|| panic!("HEAD {target}: Content-Length が無い"));
    assert_eq!(
        head_cl, get_cl,
        "HEAD {target}: Content-Length {head_cl} が GET の {get_cl} と違う"
    );

    assert!(
        head.body.is_empty(),
        "HEAD {target}: 本文が空でない ({} バイト)",
        head.body.len()
    );
}

fn assert_parity_nonempty(view: &View, target: &str) {
    let get = request(&view.addr(), "GET", target);
    assert_eq!(get.status, 200, "GET {target}: status {}", get.status);
    assert!(
        !get.body.is_empty(),
        "GET {target}: 200 なのに本文が空 (パリティ検査が空虚になる)"
    );
    assert_parity(view, target, 200);
}

// ───────────────────────── テスト ─────────────────────────

/// 1. HTML ページ 4 本。
#[test]
fn html_pages_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    for target in ["/", "/2d", "/3d", "/chat"] {
        assert_parity_nonempty(&v, target);
    }
}

/// 2. JS モジュール 9 本。
#[test]
fn js_modules_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    for target in [
        "/chat.mjs",
        "/view2d.mjs",
        "/reconnect.mjs",
        "/arch2d.mjs",
        "/nodes2d.mjs",
        "/hud2d.mjs",
        "/dash.mjs",
        "/keys3d.mjs",
        "/frames.mjs",
    ] {
        assert_parity_nonempty(&v, target);
    }
}

/// 3. 同梱 vendor アセット (全 12 本) と未知名の 404。
#[test]
fn vendor_assets_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    let assets = [
        "/vendor/three.module.js",
        "/vendor/addons/controls/OrbitControls.js",
        "/vendor/addons/postprocessing/EffectComposer.js",
        "/vendor/addons/postprocessing/Pass.js",
        "/vendor/addons/postprocessing/RenderPass.js",
        "/vendor/addons/postprocessing/ShaderPass.js",
        "/vendor/addons/postprocessing/MaskPass.js",
        "/vendor/addons/postprocessing/UnrealBloomPass.js",
        "/vendor/addons/postprocessing/OutputPass.js",
        "/vendor/addons/shaders/CopyShader.js",
        "/vendor/addons/shaders/LuminosityHighPassShader.js",
        "/vendor/addons/shaders/OutputShader.js",
    ];
    for target in assets {
        assert_parity_nonempty(&v, target);
    }
    // 未知のアセットは 404 でもヘッダ / Content-Length / 空 HEAD 本文が揃う。
    assert_parity(&v, "/vendor/no-such-asset-3364.js", 404);
}

/// 4. 設定ファイル配信 (tokenizer / replay / capture) の 200 バイト列。
#[test]
fn configured_files_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    for target in ["/tokenizer.json", "/replay", "/capture.bin"] {
        assert_parity_nonempty(&v, target);
    }
}

/// 5. トレース配信の 200 と 404。
#[test]
fn traces_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    assert_parity_nonempty(&v, "/traces");
    assert_parity_nonempty(&v, "/traces/ok.jsonl");
    assert_parity(&v, "/traces/missing-3364.jsonl", 404);
}

/// 6. 固定 JSON (`/status`, `/healthz`, `/code/src`)。
#[test]
fn fixed_json_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    for target in ["/status", "/healthz", "/code/src"] {
        assert_parity_nonempty(&v, target);
    }
}

/// 7. 未定義ルートの 404 も HEAD / GET でヘッダと空本文が揃う。
#[test]
fn unknown_route_head_get_parity() {
    let fx = Fixtures::new();
    let v = start_view(&fx);
    assert_parity(&v, "/no-such-route-3364", 404);
}
