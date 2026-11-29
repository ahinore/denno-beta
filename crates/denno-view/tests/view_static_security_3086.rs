//! task 3086: denno-view の **静的配信のセキュリティ監査**。
//!
//! 対象は「同梱して配る静的ルート」(HTML ページ / .mjs / vendor / 未設定で 404 を
//! 返す配信経路) と、そのメソッド境界・エラー応答・ディレクトリ列挙・バイト一致。
//!
//! 固定する性質:
//!   1. 静的資産はディスク上の実体と **バイト一致** で配られ、HEAD は
//!      Content-Length / Content-Type だけを返す (本文は空)。
//!   2. 静的ルートの GET/HEAD 以外 (POST/PUT/DELETE/OPTIONS) は 405 + `Allow`。
//!      未知ルートはどのメソッドでも 404。どちらも本文に HTML を返さない。
//!   3. エラー応答 (404/405) にも CSP / nosniff / `Cache-Control: no-store` が
//!      一律で付き、内部パス・上流 URL を漏らさない。
//!   4. ディレクトリ風のパス (`/vendor/`, `/traces/`, `/src/` など) は列挙を
//!      返さない。`/traces` の一覧は `*.jsonl` の通常ファイル名だけで、
//!      サブディレクトリ・非 jsonl・ドットファイルを含まない。
//!
//! 既存テストとの分担:
//!   - `view_static_integrity_2989.rs` はページ/vendor の厳密 MIME と代表ルートの
//!     メソッド行列、`view_csp_headers_edge_2594.rs` は status クラス横断の CSP。
//!   - 本ファイルは **全静的ルート x 全メソッド**、**エラー応答のキャッシュ方針**、
//!     **ディレクトリ列挙の不在**、**ディスク実体とのバイト一致** を担当する。
//!
//! denno-view はバイナリ crate なので、既存テストと同じく本物のバイナリを空き
//! ポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文を見る。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// main.rs の `CSP_POLICY` と完全一致でなければならない。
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

/// 同梱 HTML ページ (ルート, src/ 配下のファイル名)。
const HTML_ASSETS: &[(&str, &str)] = &[
    ("/", "index.html"),
    ("/2d", "index2d.html"),
    ("/3d", "index3d.html"),
    ("/chat", "chat.html"),
];

/// 同梱 JS モジュール (ルート, src/ 配下のファイル名)。
const MJS_ASSETS: &[(&str, &str)] = &[
    ("/frames.mjs", "frames.mjs"),
    ("/view2d.mjs", "view2d.mjs"),
    ("/arch2d.mjs", "arch2d.mjs"),
    ("/nodes2d.mjs", "nodes2d.mjs"),
    ("/hud2d.mjs", "hud2d.mjs"),
    ("/dash.mjs", "dash.mjs"),
    ("/keys3d.mjs", "keys3d.mjs"),
    ("/chat.mjs", "chat.mjs"),
    ("/reconnect.mjs", "reconnect.mjs"),
];

/// vendor ハンドラの match 腕と 1:1 の許可リスト。
const VENDOR_ASSETS: &[&str] = &[
    "three.module.js",
    "addons/controls/OrbitControls.js",
    "addons/postprocessing/EffectComposer.js",
    "addons/postprocessing/Pass.js",
    "addons/postprocessing/RenderPass.js",
    "addons/postprocessing/ShaderPass.js",
    "addons/postprocessing/MaskPass.js",
    "addons/postprocessing/UnrealBloomPass.js",
    "addons/postprocessing/OutputPass.js",
    "addons/shaders/CopyShader.js",
    "addons/shaders/LuminosityHighPassShader.js",
    "addons/shaders/OutputShader.js",
];

/// GET だけで 200 を返す静的/準静的ルート (上流が閉じていても 200)。
/// `/chat` は POST を中継するのでここには入れない (別扱い)。
const GET_ONLY_ROUTES: &[&str] = &[
    "/",
    "/2d",
    "/3d",
    "/status",
    "/healthz",
    "/code/src",
    "/v1/limits",
    "/frames.mjs",
    "/view2d.mjs",
    "/arch2d.mjs",
    "/nodes2d.mjs",
    "/hud2d.mjs",
    "/dash.mjs",
    "/keys3d.mjs",
    "/chat.mjs",
    "/reconnect.mjs",
    "/vendor/three.module.js",
    "/vendor/addons/controls/OrbitControls.js",
    "/vendor/addons/postprocessing/Pass.js",
];

/// 環境変数未設定で 404 を返す配信経路 (ルート自体は存在する)。
const UNCONFIGURED_404_ROUTES: &[&str] = &["/tokenizer.json", "/replay", "/capture.bin", "/traces"];

/// ディレクトリ風のパス。列挙を返してはいけない。
const DIRECTORY_LIKE_PATHS: &[&str] = &[
    "/vendor/",
    "/vendor",
    "/vendor/addons",
    "/vendor/addons/",
    "/vendor/addons/postprocessing/",
    "/vendor/addons/shaders/",
    "/src/",
    "/src",
    "/assets/",
    "/static/",
    "/code/",
    "/traces/",
    "/traces/sub/",
    "/2d/",
    "/3d/",
    "/chat/",
];

/// ディレクトリ列挙の痕跡。1 つでも本文に出たら失敗。
const LISTING_MARKERS: &[&str] = &[
    "index of",
    "directory listing",
    "parent directory",
    "<a href=",
    "up to higher level",
    "[to parent directory]",
];

/// エラー本文/ヘッダに漏れてはいけない内部情報。
const LEAK_MARKERS: &[&str] = &[
    "/work/",
    "/home/",
    "C:\\",
    "ws://",
    "http://127.0.0.1",
    "https://127.0.0.1",
];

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

    fn cache_control(&self) -> String {
        self.header("cache-control").unwrap_or("").to_ascii_lowercase()
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn parse(raw: &[u8], what: &str) -> Resp {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("{what}: ヘッダ終端 (CRLFCRLF) が無い"));
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("{what}: status 行が壊れている: {head:?}"));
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

/// 生の HTTP/1.1 を 1 往復。`extra` はリクエスト行直後に差し込む追加ヘッダ。
fn request(addr: &str, method: &str, raw_target: &str, extra: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\n{extra}Connection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {raw_target}"))
}

fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    // 並列に走るテスト同士が同じ番号を引くと、先に起動した子プロセスが相手の
    // 接続にも応答してしまう。プロセス内カウンタで必ず別の番号を選ぶ。
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 23000 + (std::process::id() % 300) as u16 * 16;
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

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn get(&self, target: &str) -> Resp {
        request(&self.addr(), "GET", target, "")
    }

    fn method(&self, method: &str, target: &str) -> Resp {
        request(&self.addr(), method, target, "")
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。
/// `envs` は追加の環境変数 (VIEW_TRACE_DIR など)。
fn start_view_with_env(envs: &[(&str, String)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!(
            "CARGO_BIN_EXE_denno-view"
        ));
        cmd.env("VIEW_PORT", port.to_string())
            // 上流は意図的に閉じたポート。静的配信は上流に依存しない。
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
            // テストランナーの環境変数に配信経路を左右させない。
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_TRACE_DIR")
            .env_remove("VIEW_RECORD")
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
                break; // bind 失敗などで即終了した個体
            }
            let probe = TcpStream::connect(&addr).ok().and_then(|mut s| {
                s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
                s.write_all(
                    format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
                        .as_bytes(),
                )
                .ok()?;
                s.flush().ok()?;
                let mut raw = Vec::new();
                s.read_to_end(&mut raw).ok()?;
                Some(parse(&raw, "probe"))
            });
            if let Some(r) = probe {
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

fn start_view() -> View {
    start_view_with_env(&[])
}

fn manifest_src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn assert_error_headers(r: &Resp, what: &str) {
    assert_eq!(
        r.header("content-security-policy"),
        Some(CSP_POLICY),
        "{what}: エラー応答の CSP が main.rs の CSP_POLICY と一致しない: {:?}",
        r.header("content-security-policy")
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: エラー応答に nosniff が無い"
    );
    assert!(
        r.cache_control().contains("no-store"),
        "{what}: エラー応答は no-store でキャッシュさせない: {:?}",
        r.header("cache-control")
    );
    let ct = r.content_type().to_ascii_lowercase();
    assert!(
        !ct.starts_with("text/html"),
        "{what}: エラー応答が HTML を返している: {ct:?}"
    );
}

fn assert_no_leak(r: &Resp, what: &str) {
    let body = r.text();
    for marker in LEAK_MARKERS {
        assert!(
            !body.contains(marker),
            "{what}: 本文に内部情報 {marker:?} が漏れている: {body:?}"
        );
    }
    for (k, v) in &r.headers {
        for marker in LEAK_MARKERS {
            assert!(
                !v.contains(marker),
                "{what}: ヘッダ {k} に内部情報 {marker:?} が漏れている: {v:?}"
            );
        }
    }
}

fn assert_no_listing(r: &Resp, what: &str) {
    let body = r.text().to_ascii_lowercase();
    for marker in LISTING_MARKERS {
        assert!(
            !body.contains(marker),
            "{what}: ディレクトリ列挙の痕跡 {marker:?} がある: {:?}",
            r.text()
        );
    }
}

/// 1. 同梱資産はディスク上の実体とバイト一致で配られ、HEAD は
///    Content-Length / Content-Type だけを返す。リクエスト間でも揺れない。
#[test]
fn static_assets_are_byte_exact_and_head_is_header_only() {
    let v = start_view();
    let src = manifest_src();

    let mut cases: Vec<(String, PathBuf, &str)> = Vec::new();
    for (route, file) in HTML_ASSETS {
        cases.push((route.to_string(), src.join(file), "text/html; charset=utf-8"));
    }
    for (route, file) in MJS_ASSETS {
        cases.push((
            route.to_string(),
            src.join(file),
            "text/javascript; charset=utf-8",
        ));
    }
    for name in VENDOR_ASSETS {
        cases.push((
            format!("/vendor/{name}"),
            src.join("vendor").join(name),
            "text/javascript; charset=utf-8",
        ));
    }

    for (route, path, expected_ct) in &cases {
        let on_disk = std::fs::read(path)
            .unwrap_or_else(|e| panic!("GET {route}: 実体 {} を読めない: {e}", path.display()));
        assert!(
            !on_disk.is_empty(),
            "GET {route}: 同梱ファイル {} が空",
            path.display()
        );

        let r = v.get(route);
        assert_eq!(r.status, 200, "GET {route} status (got {})", r.status);
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            *expected_ct,
            "GET {route} の Content-Type"
        );
        assert_eq!(
            r.body, on_disk,
            "GET {route} の本文がディスク実体 {} とバイト一致しない ({} vs {} bytes)",
            path.display(),
            r.body.len(),
            on_disk.len()
        );
        assert_eq!(
            r.content_length(),
            Some(on_disk.len()),
            "GET {route} の Content-Length が実体長と一致しない"
        );

        // 2 回目も同一バイト列 (埋め込みがリクエストで変わらない)。
        let again = v.get(route);
        assert_eq!(again.body, on_disk, "GET {route} の 2 回目が揺れる");

        // HEAD: 本文なし、ヘッダは GET と一致。
        let head = v.method("HEAD", route);
        assert_eq!(head.status, 200, "HEAD {route} status");
        assert!(
            head.body.is_empty(),
            "HEAD {route} に本文が付く ({} bytes)",
            head.body.len()
        );
        assert_eq!(
            head.content_type().to_ascii_lowercase(),
            *expected_ct,
            "HEAD {route} の Content-Type"
        );
        assert_eq!(
            head.content_length(),
            Some(on_disk.len()),
            "HEAD {route} の Content-Length"
        );
        assert_error_headers_for_success(&head, route);
    }
}

/// 200 応答にも CSP / nosniff が付く (エラー専用ではない)。
fn assert_error_headers_for_success(r: &Resp, what: &str) {
    assert_eq!(
        r.header("content-security-policy"),
        Some(CSP_POLICY),
        "HEAD {what}: CSP が無い/違う"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "HEAD {what}: nosniff が無い"
    );
}

/// 2. 全静的ルートのメソッド境界。GET/HEAD は 200、書き込み系は 405 + Allow。
///    405 にも CSP / nosniff / no-store が付き、本文は空。行列の後も生存。
#[test]
fn write_methods_are_rejected_with_allow_on_every_static_route() {
    let v = start_view();

    for target in GET_ONLY_ROUTES {
        let get = v.get(target);
        assert_eq!(get.status, 200, "GET {target} status");

        let head = v.method("HEAD", target);
        assert_eq!(head.status, 200, "HEAD {target} status");
        assert!(head.body.is_empty(), "HEAD {target} に本文が付く");

        for method in ["POST", "PUT", "DELETE", "OPTIONS"] {
            let r = v.method(method, target);
            assert_eq!(
                r.status, 405,
                "{method} {target} は 405 (got {}) — 静的ルートが書き込みを受けた",
                r.status
            );
            assert!(
                r.body.is_empty(),
                "{method} {target} の 405 に本文が付く: {:?}",
                r.text()
            );
            let allow = r.header("allow").unwrap_or("").to_ascii_uppercase();
            assert!(
                allow.contains("GET") && allow.contains("HEAD"),
                "{method} {target} の Allow に GET,HEAD が無い: {allow:?}"
            );
            assert!(
                !allow.contains(method),
                "{method} {target} の Allow が拒否したメソッドを含む: {allow:?}"
            );
            assert_error_headers(&r, &format!("{method} {target}"));
            assert_no_leak(&r, &format!("{method} {target}"));
        }
    }

    // `/chat` は GET/HEAD がページ、POST は上流へ中継 (閉じた上流なので 502)、
    // PUT/DELETE/OPTIONS は 405。POST を 405 にするとチャットが壊れる。
    let chat = v.get("/chat");
    assert_eq!(chat.status, 200, "GET /chat status");
    let chat_head = v.method("HEAD", "/chat");
    assert_eq!(chat_head.status, 200, "HEAD /chat status");
    assert!(chat_head.body.is_empty(), "HEAD /chat に本文が付く");
    let chat_post = v.method("POST", "/chat");
    assert_eq!(
        chat_post.status, 502,
        "POST /chat は上流不在で 502 (405 ではない): {}",
        chat_post.status
    );
    for method in ["PUT", "DELETE", "OPTIONS"] {
        let r = v.method(method, "/chat");
        assert_eq!(r.status, 405, "{method} /chat は 405");
        assert!(r.body.is_empty(), "{method} /chat の 405 本文");
        assert_error_headers(&r, &format!("{method} /chat"));
    }

    // 行列の後もプロセスが生存している (panic / abort していない)。
    let after = v.get("/");
    assert_eq!(after.status, 200, "メソッド行列後に GET / が 200 でない");
}

/// 3. 未知ルートはどのメソッドでも 404。ディレクトリ風パスは列挙を返さない。
///    エラー応答は CSP / nosniff / no-store 付きで、内部パスを漏らさない。
#[test]
fn unknown_and_directory_paths_never_list_and_always_404() {
    let v = start_view();

    // 完全な未知ルート: 本文は空 (axum の既定 404)。
    let unknown = ["/no-such-route-3086", "/favicon.ico", "/index.html", "/robots.txt"];
    for target in unknown {
        for method in ["GET", "HEAD", "POST", "PUT", "DELETE"] {
            let r = v.method(method, target);
            assert_eq!(
                r.status, 404,
                "{method} {target} は 404 (got {})",
                r.status
            );
            assert!(
                r.body.is_empty(),
                "{method} {target} の 404 に本文が付く: {:?}",
                r.text()
            );
            assert_error_headers(&r, &format!("{method} {target}"));
            assert_no_leak(&r, &format!("{method} {target}"));
        }
    }

    // ディレクトリ風パス: 404 で、本文に列挙の痕跡を出さない。
    // (wildcard 配信の 404 は "not found" の短い text/plain を返してよい。)
    for target in DIRECTORY_LIKE_PATHS {
        let r = v.get(target);
        assert_eq!(
            r.status, 404,
            "GET {target} は 404 (ディレクトリ列挙を返した疑い): {}",
            r.status
        );
        assert_no_listing(&r, &format!("GET {target}"));
        assert!(
            !r.content_type()
                .to_ascii_lowercase()
                .starts_with("text/html"),
            "GET {target} が HTML を返している: {:?}",
            r.content_type()
        );
        assert_error_headers(&r, &format!("GET {target}"));
        assert_no_leak(&r, &format!("GET {target}"));

        let head = v.method("HEAD", target);
        assert_eq!(head.status, 404, "HEAD {target} は 404");
        assert!(head.body.is_empty(), "HEAD {target} に本文が付く");
        assert_error_headers(&head, &format!("HEAD {target}"));
    }

    // 環境変数未設定の配信経路も 404 + 一貫ヘッダ + 内部情報なし。
    for target in UNCONFIGURED_404_ROUTES {
        let r = v.get(target);
        assert_eq!(r.status, 404, "GET {target} は未設定で 404");
        assert_error_headers(&r, &format!("GET {target} (unconfigured)"));
        assert_no_leak(&r, &format!("GET {target} (unconfigured)"));
        assert_no_listing(&r, &format!("GET {target} (unconfigured)"));

        let head = v.method("HEAD", target);
        assert_eq!(head.status, 404, "HEAD {target} は 404");
        assert!(head.body.is_empty(), "HEAD {target} に本文が付く");
        assert_eq!(
            head.content_length(),
            Some(r.body.len()),
            "HEAD {target} の Content-Length が GET の本文長と一致しない"
        );
        assert_error_headers(&head, &format!("HEAD {target} (unconfigured)"));
    }
}

/// 一時ディレクトリ (Drop で削除)。
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "denno-view-3086-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 4. `/traces` の一覧は配信ディレクトリ直下の `*.jsonl` 通常ファイルだけ。
///    サブディレクトリ・非 jsonl・ドットファイルを列挙せず、一覧自体も HTML でない。
#[test]
fn trace_listing_exposes_only_jsonl_files_and_never_directories() {
    let dir = TempDir::new("traces");
    std::fs::write(dir.path().join("a.jsonl"), b"{\"i\":1}\n").unwrap();
    std::fs::write(dir.path().join("b.jsonl"), b"{\"i\":2}\n").unwrap();
    // 列挙してはいけないもの。
    std::fs::write(dir.path().join("notes.txt"), b"secret\n").unwrap();
    std::fs::write(dir.path().join(".hidden.jsonl"), b"{}\n").unwrap();
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("sub/inner.jsonl"), b"{}\n").unwrap();

    let v = start_view_with_env(&[(
        "VIEW_TRACE_DIR",
        dir.path().to_string_lossy().into_owned(),
    )]);

    let r = v.get("/traces");
    assert_eq!(r.status, 200, "GET /traces status: {:?}", r.text());
    assert!(
        r.content_type()
            .to_ascii_lowercase()
            .starts_with("application/json"),
        "GET /traces は JSON: {:?}",
        r.content_type()
    );
    assert!(
        r.cache_control().contains("no-store"),
        "GET /traces は no-store: {:?}",
        r.header("cache-control")
    );
    assert_eq!(
        r.header("content-security-policy"),
        Some(CSP_POLICY),
        "GET /traces の CSP"
    );
    assert_no_listing(&r, "GET /traces");
    assert_no_leak(&r, "GET /traces");

    let json: serde_json::Value =
        serde_json::from_slice(&r.body).unwrap_or_else(|e| panic!("一覧が JSON でない: {e}"));
    let traces = json
        .get("traces")
        .and_then(|t| t.as_array())
        .unwrap_or_else(|| panic!("traces 配列が無い: {json}"));
    let names: Vec<&str> = traces
        .iter()
        .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
        .collect();
    assert_eq!(
        names,
        vec!["a.jsonl", "b.jsonl"],
        "一覧が直下の *.jsonl だけになっていない: {names:?}"
    );
    let body = r.text();
    for forbidden in ["notes.txt", ".hidden", "sub", "inner.jsonl"] {
        assert!(
            !body.contains(forbidden),
            "一覧に {forbidden:?} が現れる (ディレクトリ/非 jsonl の列挙): {body}"
        );
    }

    // サブディレクトリへの直接アクセスは配信しない。
    for target in ["/traces/sub", "/traces/sub/", "/traces/sub/inner.jsonl"] {
        let r = v.get(target);
        assert!(
            r.status == 400 || r.status == 404,
            "GET {target} は 400/404 (got {}) — サブディレクトリを配信した疑い",
            r.status
        );
        assert_no_listing(&r, &format!("GET {target}"));
        assert_error_headers(&r, &format!("GET {target}"));
        assert_no_leak(&r, &format!("GET {target}"));
    }

    // 非 jsonl は存在を探らせず 404。
    let txt = v.get("/traces/notes.txt");
    assert_eq!(txt.status, 404, "GET /traces/notes.txt は 404");
    assert_error_headers(&txt, "GET /traces/notes.txt");

    // 一覧・拒否の後も生存。
    assert_eq!(v.get("/").status, 200, "trace 検査後に GET / が 200 でない");
}
