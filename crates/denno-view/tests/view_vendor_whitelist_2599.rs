//! task 2599: `/vendor/*` の **ホワイトリスト完全一致** と、未知パス・
//! 符号化 traversal の拒否、Content-Type の境界を固定する。
//!
//! `view_assets_mime_2279.rs` は同梱アセット全体の MIME / キャッシュ / traversal を
//! 横断的に見ているが、vendor ハンドラ固有の「許可リスト以外は何であれ 404」という
//! 契約と、大文字小文字・末尾スラッシュ・クエリ・パーセント復号・HEAD/Range の
//! 境界は固定されていない。本ファイルはその隙間だけを見る。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋って
//! status / ヘッダ / 本文バイト列をそのまま見る (クライアント側の正規化を挟まない)。
//!
//! 上流 (denno サーバー) は存在しない前提。`VIEW_UPSTREAM` は閉じたポートを指す。
//!
//! 見ているもの:
//!   1. 許可された 12 アセットが 200 + `text/javascript; charset=utf-8` で、
//!      本文が空でなく厳密な UTF-8、`Content-Length` が本文長と一致する。
//!      許可リストが `src/vendor/` の実ファイル集合と過不足なく一致する
//!      (どちらかに足した/消したのに片方だけ直すと落ちる)。
//!   2. 許可リストに無い vendor パスは 404 + `text/plain` + 固定本文
//!      `not found`。`text/javascript` / `text/html` を名乗らない。
//!   3. `/vendor/` 配下の符号化 traversal (`..` / `%2e%2e` / `%2f` / `%5c` /
//!      二重符号化 / NUL / 絶対パス) は 200 にならず、本文に内部情報を漏らさない。
//!   4. クエリは資産選択に影響せず、末尾スラッシュ・二重スラッシュ・空白付き・
//!      大文字小文字違いは 404。パーセント復号した許可パスは同じバイト列を返す。
//!      ETag 未実装 / Range 無視 / HEAD はヘッダのみ、POST は 405。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 許可される vendor アセット (vendor ハンドラの match 腕と 1:1)。
const VENDOR_WHITELIST: &[&str] = &[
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

/// vendor ハンドラの 404 固定本文。
const VENDOR_NOT_FOUND: &[u8] = b"not found";

/// 拒否応答の本文に漏れてはいけないマーカー。
const LEAK_MARKERS: &[&str] = &[
    "/home/",
    "/work/",
    "/etc/passwd",
    "root:x:",
    "[package]",
    "include_bytes!",
    "include_str!",
    "fn vendor(",
    "Cargo.toml",
    "panicked at",
    "RUST_BACKTRACE",
    "file://",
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

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn content_type_lower(&self) -> String {
        self.content_type().to_ascii_lowercase()
    }

    fn cache_control(&self) -> String {
        self.header("cache-control")
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// 本文が厳密に valid UTF-8 であることを確かめて &str を返す
    /// (lossy 変換で壊れたバイトを隠さない)。
    fn utf8(&self, what: &str) -> &str {
        std::str::from_utf8(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が valid UTF-8 でない: {e}"))
    }
}

fn parse(raw: &[u8]) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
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

/// `extra` はリクエスト行の直後に差し込む追加ヘッダ (CRLF 終端込み)。
fn request(addr: &str, method: &str, raw_target: &str, extra: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\n{extra}Connection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
}

/// 起動確認用の 1 往復 (失敗しても panic しない)。
fn try_probe(addr: &str) -> Option<Resp> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(&raw)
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
        request(&self.addr(), "GET", target, "")
    }

    fn get_with(&self, target: &str, extra: &str) -> Resp {
        request(&self.addr(), "GET", target, extra)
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
fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            // 上流は意図的に閉じたポート。ページ配信は上流に依存しない。
            .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
            // 配信経路の分岐をテストランナーの環境変数に依存させない。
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

/// `src/vendor/` 配下の全ファイルを、`/vendor/` からの相対パス (`/` 区切り) で返す。
fn on_disk_vendor_files() -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let entries = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read_dir {} に失敗: {e}", dir.display()));
        for entry in entries {
            let entry = entry.expect("vendor ディレクトリのエントリ読み取り");
            let path: PathBuf = entry.path();
            if path.is_dir() {
                walk(root, &path, out);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(root)
                    .expect("vendor 配下の相対パス")
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push(rel);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vendor");
    let mut out = Vec::new();
    walk(&root, &root, &mut out);
    out.sort();
    out
}

/// 拒否応答の共通検査。200 にならず、JS / HTML を名乗らず、内部情報を漏らさない。
fn assert_vendor_rejection(r: &Resp, target: &str) {
    assert!(
        r.status == 404 || r.status == 400,
        "GET {target} は 404/400 のはず (got {}) — 許可外パスが配信された疑い",
        r.status
    );
    let ct = r.content_type_lower();
    assert!(
        !ct.starts_with("text/javascript") && !ct.starts_with("application/javascript"),
        "GET {target} の拒否応答が JS MIME を名乗る: {:?}",
        r.content_type()
    );
    assert!(
        !ct.starts_with("text/html"),
        "GET {target} の拒否応答が HTML MIME を名乗る: {:?}",
        r.content_type()
    );
    let body = r.text();
    for marker in LEAK_MARKERS {
        assert!(
            !body.contains(marker),
            "GET {target} の本文に漏洩マーカー {marker:?} がある: {body:?}"
        );
    }
    assert!(
        !body.contains("three.module.js") && !body.contains("OrbitControls"),
        "GET {target} の本文が同梱資産の中身を漏らしている: {body:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "GET {target}: X-Content-Type-Options は nosniff"
    );
    assert!(
        r.header("content-security-policy").is_some(),
        "GET {target}: CSP ヘッダが無い"
    );
    let cc = r.cache_control();
    assert!(
        !cc.contains("public") && !cc.contains("max-age"),
        "GET {target} の拒否応答を公開キャッシュ不可: {cc:?}"
    );
}

/// 1. 許可リストの全アセットが 200 + JS MIME + 完全な本文で配信され、
///    許可リストが `src/vendor/` の実ファイル集合と過不足なく一致する。
#[test]
fn whitelisted_vendor_assets_are_served_as_complete_javascript() {
    let v = start_view();

    for name in VENDOR_WHITELIST {
        let target = format!("/vendor/{name}");
        let r = v.get(&target);
        assert_eq!(r.status, 200, "GET {target} status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {target} の Content-Type: {:?}",
            r.content_type()
        );
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "GET {target} の Content-Length が本文長と一致しない"
        );
        assert!(
            !r.body.is_empty(),
            "GET {target} の本文が空 (埋め込みが欠けている)"
        );
        let body = r.utf8(&target);
        assert!(
            !body.contains('\u{0}'),
            "GET {target} の本文に NUL バイトが混じる"
        );
        assert!(
            !body.contains('\u{fffd}'),
            "GET {target} の本文に置換文字 (U+FFFD) が混じる — 文字コード破損"
        );
        assert!(
            !body
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("<!doctype"),
            "GET {target} が JS MIME なのに HTML を返している"
        );
        assert_ne!(
            r.body, VENDOR_NOT_FOUND,
            "GET {target} が 200 で 404 本文を返している"
        );
        assert_eq!(
            r.cache_control(),
            "public, max-age=3600",
            "GET {target} の 200 はキャッシュ可"
        );
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "GET {target}: nosniff"
        );
        assert!(
            r.header("content-security-policy").is_some(),
            "GET {target}: CSP ヘッダが無い"
        );

        // 同じ資産を 2 回取ってもバイト列が揺れない (ビルド埋め込みの安定性)。
        let again = v.get(&target);
        assert_eq!(again.status, 200, "GET {target} の 2 回目 status");
        assert_eq!(
            again.body, r.body,
            "GET {target} の本文がリクエスト間で揺れる"
        );
    }

    // 許可リストと実ファイル集合の一致 (片方だけ更新した drift を検出する)。
    let mut declared: Vec<String> = VENDOR_WHITELIST.iter().map(|s| s.to_string()).collect();
    declared.sort();
    let on_disk = on_disk_vendor_files();
    assert!(
        !on_disk.is_empty(),
        "src/vendor/ にファイルが無い — 埋め込み元が消えている"
    );
    assert_eq!(
        declared,
        on_disk,
        "vendor 許可リストと src/vendor/ の実ファイル集合が一致しない\n  \
         許可リストのみ: {:?}\n  実ファイルのみ: {:?}",
        declared
            .iter()
            .filter(|p| !on_disk.contains(p))
            .collect::<Vec<_>>(),
        on_disk
            .iter()
            .filter(|p| !declared.contains(p))
            .collect::<Vec<_>>()
    );

    // 実ファイル集合の全要素が実際に 200 で配信される (上と重複するが、
    // ディスク走査由来のパスで URL を組んで取りこぼしを防ぐ)。
    for name in &on_disk {
        let target = format!("/vendor/{name}");
        let r = v.get(&target);
        assert_eq!(r.status, 200, "GET {target} (ディスク上のファイル) status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {target} の Content-Type"
        );
    }
}

/// 2. 許可リストに無い vendor パスは 404 + `text/plain` + 固定本文 `not found`。
#[test]
fn unknown_vendor_paths_are_404_text_plain_and_never_javascript() {
    let v = start_view();

    let unknown: &[&str] = &[
        "/vendor/no-such-asset-2599.js",
        "/vendor/three.js",
        "/vendor/three.core.js",
        "/vendor/three.module.mjs",
        "/vendor/three.module.js.map",
        "/vendor/addons/controls/DragControls.js",
        "/vendor/addons/postprocessing/SMAAPass.js",
        "/vendor/addons/postprocessing/index.js",
        "/vendor/addons/shaders/index.js",
        "/vendor/addons/controls/OrbitControls",
        "/vendor/addons",
        "/vendor/addons/controls",
        "/vendor/main.rs",
        "/vendor/Cargo.toml",
        "/vendor/../src/main.rs",
        "/vendor/.env",
        "/vendor/.git/config",
        "/vendor/index.html",
        "/vendor/three.module.js/index.html",
    ];
    for target in unknown {
        let r = v.get(target);
        assert_eq!(
            r.status, 404,
            "GET {target} は許可外なので 404 (got {})",
            r.status
        );
        assert_eq!(
            r.content_type_lower(),
            "text/plain; charset=utf-8",
            "GET {target} の 404 Content-Type: {:?}",
            r.content_type()
        );
        assert_eq!(
            r.body, VENDOR_NOT_FOUND,
            "GET {target} の 404 本文は固定の not found"
        );
        assert_eq!(
            r.content_length(),
            Some(VENDOR_NOT_FOUND.len()),
            "GET {target} の Content-Length"
        );
        assert_eq!(
            r.cache_control(),
            "no-store",
            "GET {target} の 404 は no-store"
        );
        assert_vendor_rejection(&r, target);
    }

    // 大文字小文字を変えただけのパスも許可しない (match は完全一致)。
    for target in [
        "/vendor/THREE.MODULE.JS",
        "/vendor/Three.Module.Js",
        "/vendor/addons/controls/orbitcontrols.js",
        "/vendor/addons/postprocessing/pass.js",
        "/vendor/addons/shaders/copyshader.js",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 404, "GET {target} は大小文字違いで 404");
        assert_eq!(r.content_type_lower(), "text/plain; charset=utf-8");
        assert_eq!(r.body, VENDOR_NOT_FOUND);
    }

    // `/vendor` と `/vendor/` は vendor ルート自体を配信しない (ルータの 404)。
    for target in ["/vendor", "/vendor/"] {
        let r = v.get(target);
        assert_eq!(r.status, 404, "GET {target} は 404");
        let ct = r.content_type_lower();
        assert!(
            !ct.starts_with("text/javascript") && !ct.starts_with("text/html"),
            "GET {target} が {ct:?} を名乗る"
        );
        assert!(
            r.body.len() < 512,
            "GET {target} の 404 本文が大きすぎる: {} bytes",
            r.body.len()
        );
        assert_vendor_rejection(&r, target);
    }

    // 対照: 許可済みアセットは同じプロセスで 200 のまま。
    for name in ["three.module.js", "addons/postprocessing/Pass.js"] {
        let r = v.get(&format!("/vendor/{name}"));
        assert_eq!(r.status, 200, "GET /vendor/{name} は 200 のまま");
    }
}

/// 3. `/vendor/` 配下の符号化 traversal は 200 にならず、内部情報を漏らさない。
#[test]
fn encoded_traversal_under_vendor_is_rejected() {
    let v = start_view();

    // UTF-8 として妥当な符号化は 404 (vendor の許可リスト不一致)。
    let traversal: &[&str] = &[
        "/vendor/../three.module.js",
        "/vendor/../index.html",
        "/vendor/../../etc/passwd",
        "/vendor/%2e%2e/three.module.js",
        "/vendor/%2E%2E%2Fthree.module.js",
        "/vendor/..%2fthree.module.js",
        "/vendor/..%5cthree.module.js",
        "/vendor/%2e%2e%2fvendor/three.module.js",
        "/vendor/%252e%252e%252fvendor/three.module.js",
        "/vendor/%2fthree.module.js",
        "/vendor/%5cthree.module.js",
        "/vendor/....//three.module.js",
        "/vendor/addons/../../three.module.js",
        "/vendor/addons/../three.module.js",
        "/vendor/addons/controls/../../../three.module.js",
        "/vendor/%00three.module.js",
        "/vendor/three.module.js%00",
        "/vendor/three.module.js/../index.html",
        "/vendor//three.module.js",
        "/vendor/./three.module.js",
        "/vendor/three.module.js/",
        "/vendor/three.module.js%20",
        "/vendor/three.module.js;.js",
        "/%2e%2e%2fetc%2fpasswd",
        "/..%2f..%2fetc%2fpasswd",
        "/vendor/%2e%2e%5c%2e%2e%5cetc%5cpasswd",
    ];
    for target in traversal {
        let r = v.get(target);
        assert_eq!(
            r.status, 404,
            "GET {target} は 404 (got {}) — traversal が解決された疑い",
            r.status
        );
        assert_vendor_rejection(&r, target);
        let cc = r.cache_control();
        assert!(
            cc.is_empty() || cc.contains("no-store"),
            "GET {target} の 404 Cache-Control は no-store: {cc:?}"
        );
    }

    // UTF-8 として不正な符号化は URI 解析段階で 400。200 にはしない。
    for target in [
        "/vendor/%c0%ae%c0%ae/three.module.js",
        "/vendor/%ff%fe.js",
        "/vendor/%ed%a0%80.js",
    ] {
        let r = v.get(target);
        assert_eq!(
            r.status, 400,
            "GET {target} は不正 UTF-8 path として 400 (got {})",
            r.status
        );
        assert_vendor_rejection(&r, target);
    }

    // 対照: 許可済みアセットが traversal 検査で巻き添えになっていない。
    let ok = v.get("/vendor/three.module.js");
    assert_eq!(ok.status, 200, "GET /vendor/three.module.js は 200 のまま");
    assert_eq!(
        ok.content_type_lower(),
        "text/javascript; charset=utf-8",
        "許可済みアセットの Content-Type が変わった"
    );
}

/// 4. クエリ / パーセント復号 / HEAD / Range / 条件付き GET の Content-Type 境界。
#[test]
fn vendor_content_type_and_request_edges() {
    let v = start_view();

    let base = v.get("/vendor/three.module.js");
    assert_eq!(base.status, 200, "GET /vendor/three.module.js status");
    assert!(!base.body.is_empty(), "three.module.js の本文が空");

    // クエリは資産選択に影響しない (同じバイト列)。
    for target in [
        "/vendor/three.module.js?x=1",
        "/vendor/three.module.js?",
        "/vendor/three.module.js?v=2599&x=%2e%2e",
        "/vendor/addons/shaders/OutputShader.js?cachebust=2599",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 200, "GET {target} status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {target} の Content-Type"
        );
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "GET {target} の Content-Length"
        );
        if target.starts_with("/vendor/three.module.js?") {
            assert_eq!(r.body, base.body, "GET {target} がクエリで本文を変えた");
        }
    }

    // パーセント復号した許可パスは同じ資産として解決される (復号 → 完全一致)。
    let encoded = v.get("/vendor/%74hree.module.js");
    assert_eq!(encoded.status, 200, "GET 復号した許可パス status");
    assert_eq!(
        encoded.content_type_lower(),
        "text/javascript; charset=utf-8",
        "復号した許可パスの Content-Type"
    );
    assert_eq!(encoded.body, base.body, "復号した許可パスの本文が異なる");

    // ETag 未実装: 未知の validator で 304 を返さない (誤った鮮度判定の禁止)。
    assert!(
        base.header("etag").is_none(),
        "vendor に ETag を付けるなら本テストの期待値を更新すること"
    );
    let cond = v.get_with(
        "/vendor/three.module.js",
        "If-None-Match: \"denno-unknown-2599\"\r\n",
    );
    assert_eq!(cond.status, 200, "未知の If-None-Match で 304 を返した");
    assert_eq!(cond.body, base.body, "条件付き GET で本文が変わった");

    // Range は無視して 200 + 全文 (部分配信を装わない)。
    let ranged = v.get_with("/vendor/three.module.js", "Range: bytes=0-15\r\n");
    assert_eq!(ranged.status, 200, "Range 付き GET が 200 でない");
    assert_eq!(ranged.body, base.body, "Range 付き GET の本文が部分化した");
    assert_eq!(
        ranged.content_length(),
        Some(base.body.len()),
        "Range 付き GET の Content-Length が全文長でない"
    );

    // HEAD はヘッダのみ: 本文なし、CT と Content-Length は GET と一致。
    let head = v.method("HEAD", "/vendor/three.module.js");
    assert_eq!(head.status, 200, "HEAD /vendor/three.module.js status");
    assert!(head.body.is_empty(), "HEAD に本文が付く");
    assert_eq!(
        head.content_type_lower(),
        "text/javascript; charset=utf-8",
        "HEAD の Content-Type"
    );
    assert_eq!(
        head.content_length(),
        Some(base.body.len()),
        "HEAD の Content-Length が GET と一致しない"
    );
    assert_eq!(
        head.header("x-content-type-options"),
        Some("nosniff"),
        "HEAD の nosniff"
    );

    let head_404 = v.method("HEAD", "/vendor/no-such-asset-2599.js");
    assert_eq!(head_404.status, 404, "HEAD 未知 vendor status");
    assert!(head_404.body.is_empty(), "HEAD 404 に本文が付く");
    assert_eq!(
        head_404.content_type_lower(),
        "text/plain; charset=utf-8",
        "HEAD 404 の Content-Type"
    );

    // GET 以外のメソッドは 405 で、JS MIME を名乗らない。
    for method in ["POST", "PUT", "DELETE"] {
        let r = v.method(method, "/vendor/three.module.js");
        assert_eq!(
            r.status, 405,
            "{method} /vendor/… は 405 (got {})",
            r.status
        );
        assert!(
            !r.content_type_lower().starts_with("text/javascript"),
            "{method} の 405 が JS MIME を名乗る: {:?}",
            r.content_type()
        );
        assert!(
            r.header("content-security-policy").is_some(),
            "{method} の 405 に CSP が無い"
        );
    }
}
