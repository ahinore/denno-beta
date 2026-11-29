//! task 2279: denno-view の埋め込みアセット配信を「完全性 / MIME / セキュリティ
//! ヘッダ / ETag・キャッシュ / 404 安全側」の 5 軸で固定する。
//!
//! `assets_audit_1309.rs` (参照の整合・ゼロ CDN) と `view_http_edge_2169.rs`
//! (MIME 行列・405・壊れたクエリ) の隙間を埋める。denno-view はバイナリ crate
//! なので Router を統合テストから直接は組めない。既存テストと同じく本物の
//! バイナリを空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ /
//! 本文バイト列をそのまま見る (クライアント側の URL 正規化を挟まない)。
//!
//! 見ているもの:
//!   1. 配信される HTML / JS (vendor 含む) とインライン CSS が空でなく、
//!      厳密な UTF-8 (lossy 変換なし) で、資産種別ごとの Content-Type が正確。
//!      CSS は同梱ファイルではなく各ページの `<style>` に埋め込まれている。
//!   2. CSP と X-Content-Type-Options: nosniff が 200 でも 404 でも付き、
//!      内容が全応答で同一かつ厳格。フレームワーク素性を漏らさない。
//!   3. 未知ルートとパーセント符号化した traversal (`..` / `%2e%2e` / `%2f` /
//!      `%5c` / 二重符号化) が 200 にならず、404 (UTF-8 として不正な path は
//!      400) で、本文にファイルシステムやソースの断片を漏らさない。
//!   4. Cache-Control が資産種別ごとに安全側 (HTML は公開キャッシュ不可、
//!      JS は no-cache、vendor 200 は max-age、404 は no-store)。
//!      ETag は現状未実装 — 実装された場合の書式・安定性・条件付き GET (304)
//!      だけを条件付きで固定し、未実装なら未知の validator で 304 を返さない
//!      こと (誤った鮮度判定をしないこと) を固定する。
//!
//! 上流 (denno サーバー) は存在しない前提。VIEW_UPSTREAM は閉じたポートを指す。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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

    /// 本文が厳密に valid UTF-8 であることを確かめて &str を返す
    /// (from_utf8_lossy は使わない — 壊れたバイトを U+FFFD に潰して隠さない)。
    fn utf8(&self, what: &str) -> &str {
        std::str::from_utf8(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が valid UTF-8 でない: {e}"))
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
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
fn request(addr: &str, target: &str, extra: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!("GET {target} HTTP/1.1\r\nHost: {addr}\r\n{extra}Connection: close\r\n\r\n");
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for GET {target}"))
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
        request(&self.addr(), target, "")
    }

    fn get_with(&self, target: &str, extra: &str) -> Resp {
        request(&self.addr(), target, extra)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。ポート競合に
/// 備えて別ポートで数回やり直す (`assets_audit_1309.rs` と同じ防御)。
fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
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
            if TcpStream::connect(&addr).is_ok() {
                let r = request(&addr, "/", "");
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

const HTML_PAGES: &[&str] = &["/", "/2d", "/3d", "/chat"];

/// ルートで明示配信される JS モジュール。
const JS_MODULES: &[&str] = &[
    "/frames.mjs",
    "/view2d.mjs",
    "/arch2d.mjs",
    "/nodes2d.mjs",
    "/hud2d.mjs",
    "/dash.mjs",
    "/keys3d.mjs",
    "/chat.mjs",
    "/reconnect.mjs",
];

/// /vendor/* 配下 (three.js 本体と addons)。
const VENDOR_FILES: &[&str] = &[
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

/// 全 200 配信アセット。
fn all_assets() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    v.extend_from_slice(HTML_PAGES);
    v.extend_from_slice(JS_MODULES);
    v.extend_from_slice(VENDOR_FILES);
    v
}

/// `<style>...</style>` の中身をすべて取り出す。denno-view の CSS は全ページ
/// インラインなので、これが配信される CSS の実体。閉じタグが無ければ末尾まで。
fn style_blocks(html: &str) -> Vec<&str> {
    let lower = html.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(pos) = lower[cursor..].find("<style") {
        let open_start = cursor + pos;
        let Some(tag_end_rel) = html[open_start..].find('>') else {
            break;
        };
        let body_start = open_start + tag_end_rel + 1;
        match lower[body_start..].find("</style") {
            Some(end) => {
                out.push(&html[body_start..body_start + end]);
                cursor = body_start + end + "</style".len();
            }
            None => {
                out.push(&html[body_start..]);
                break;
            }
        }
    }
    out
}

/// 本文に漏れてはいけないマーカー。ファイルシステムのパス・ソース断片・
/// スタックトレース・エラーの生表示をまとめて検出する。
fn leak_marker(body: &str) -> Option<&'static str> {
    const MARKERS: &[&str] = &[
        "/home/",
        "/work/",
        "/etc/passwd",
        "root:x:",
        "[package]",
        "include_str!",
        "use axum",
        "fn main(",
        "Cargo.toml",
        "panicked at",
        "RUST_BACKTRACE",
        "\\\\Users\\\\",
        "file://",
    ];
    MARKERS.iter().copied().find(|m| body.contains(m))
}

/// CSP / nosniff を全応答 (200 も 404 も) で要求する。`what` は失敗時の文脈。
fn assert_security_headers(r: &Resp, what: &str) -> String {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{what}: Content-Security-Policy が無い"));
    let lower = csp.to_ascii_lowercase();
    assert!(
        lower.contains("default-src"),
        "{what}: CSP に default-src が無い: {csp:?}"
    );
    assert!(
        lower.contains("'self'"),
        "{what}: CSP が 'self' を許可していない: {csp:?}"
    );
    assert!(
        !csp.contains('*'),
        "{what}: CSP にワイルドカード源がある: {csp:?}"
    );
    assert!(
        !lower.contains("http://") && !lower.contains("https://"),
        "{what}: CSP に外部ホストを列挙している: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: X-Content-Type-Options は nosniff"
    );
    // フレームワーク素性・版数を漏らさない。
    for name in ["server", "x-powered-by"] {
        if let Some(v) = r.header(name) {
            let lv = v.to_ascii_lowercase();
            assert!(
                !lv.contains("axum") && !lv.contains("hyper") && !lv.contains("tokio"),
                "{what}: {name} がフレームワーク素性を漏らす: {v:?}"
            );
        }
    }
    csp.to_string()
}

/// 404 (または安全側の 400) の共通検査: 本文が小さく、HTML でもソースでもなく、
/// ファイルシステムやスタックトレースを漏らさず、セキュリティヘッダは付く。
fn assert_safe_rejection(r: &Resp, target: &str) {
    assert!(
        r.status == 404 || r.status == 400,
        "GET {target} は 404/400 のはず (got {})",
        r.status
    );
    let ct = r.content_type_lower();
    assert!(
        !ct.starts_with("text/html"),
        "GET {target} の拒否応答を HTML MIME で返している: {:?}",
        r.content_type()
    );
    assert!(
        r.body.len() < 512,
        "GET {target} の拒否応答が大きすぎる ({} bytes) — 内容を漏らしている疑い",
        r.body.len()
    );
    let body = r.text();
    if let Some(m) = leak_marker(&body) {
        panic!("GET {target} の本文に漏洩マーカー {m:?} がある: {body:?}");
    }
    assert_security_headers(r, &format!("GET {target}"));

    // Cache-Control が付くなら必ず no-store (拒否応答をキャッシュさせない)。
    let cc = r.cache_control();
    if !cc.is_empty() {
        assert!(
            cc.contains("no-store"),
            "GET {target} の拒否応答 Cache-Control は no-store: {cc:?}"
        );
        assert!(
            !cc.contains("public") && !cc.contains("max-age"),
            "GET {target} の拒否応答を公開キャッシュ不可: {cc:?}"
        );
    }
}

/// 1. アセット本文の完全性と MIME。HTML / JS / vendor は厳密な UTF-8 で空でなく、
///    インライン CSS も空でない。宣言 MIME と実体が食い違わない。
#[test]
fn served_assets_are_nonempty_valid_utf8_with_exact_mime() {
    let v = start_view();
    let mut css_bytes = 0usize;
    let mut css_blocks_seen = 0usize;

    for path in HTML_PAGES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.content_type_lower(),
            "text/html; charset=utf-8",
            "GET {path} の Content-Type: {:?}",
            r.content_type()
        );
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "GET {path} の Content-Length が本文長と一致しない"
        );
        let body = r.utf8(path);
        assert!(
            body.len() > 1000,
            "GET {path} 本文が小さすぎる: {}",
            body.len()
        );
        let lower = body.to_ascii_lowercase();
        assert!(
            lower.starts_with("<!doctype html>"),
            "GET {path} が DOCTYPE で始まらない"
        );
        assert!(lower.contains("<html"), "GET {path} に <html> が無い");
        assert!(lower.contains("<head"), "GET {path} に <head> が無い");
        assert!(lower.contains("<body"), "GET {path} に <body> が無い");
        assert!(
            !body.contains('\u{0}'),
            "GET {path} 本文に NUL バイトが混じる"
        );

        // 同梱 CSS は <style> にインライン埋め込みされている。
        let blocks = style_blocks(body);
        assert!(
            !blocks.is_empty(),
            "GET {path} にインライン <style> が無い (CSS の実体が配信されていない)"
        );
        for (i, css) in blocks.iter().enumerate() {
            assert!(!css.trim().is_empty(), "GET {path} の <style> #{i} が空");
            assert!(
                css.contains('{') && css.contains('}'),
                "GET {path} の <style> #{i} が CSS の規則を含まない"
            );
            assert!(
                !css.to_ascii_lowercase().contains("@import"),
                "GET {path} の <style> #{i} が @import を持つ (外部 CSS 依存)"
            );
            css_bytes += css.len();
            css_blocks_seen += 1;
        }
    }
    assert!(
        css_blocks_seen >= HTML_PAGES.len(),
        "インライン CSS ブロックを {css_blocks_seen} 個しか見ていない"
    );
    assert!(
        css_bytes > 2000,
        "配信されるインライン CSS が合計 {css_bytes} bytes しかない"
    );

    for path in JS_MODULES.iter().chain(VENDOR_FILES.iter()) {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {path} の Content-Type: {:?}",
            r.content_type()
        );
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "GET {path} の Content-Length が本文長と一致しない"
        );
        let body = r.utf8(path);
        assert!(!body.is_empty(), "GET {path} 本文が空");
        assert!(
            !body.contains('\u{0}'),
            "GET {path} 本文に NUL バイトが混じる"
        );
        assert!(
            !body.contains('\u{fffd}'),
            "GET {path} 本文に置換文字 (U+FFFD) が混じる — 文字コード破損"
        );
        assert!(
            !body
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("<!doctype"),
            "GET {path} が JS MIME なのに HTML を返している"
        );
    }

    // CSS を独立ファイルとして配っていない (存在しない .css を text/css や HTML で
    // 返すと、スニッフィングで注入扱いになり得る)。CSS の実体は上のインラインのみ。
    for path in ["/style.css", "/app.css", "/theme.css", "/vendor/theme.css"] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は未同梱で 404");
        let ct = r.content_type_lower();
        assert!(
            !ct.starts_with("text/css") && !ct.starts_with("text/html"),
            "GET {path} が存在しないのに {ct:?} を名乗る"
        );
    }
}

/// 2. セキュリティヘッダは 200 でも 404 でも付き、全応答で同一かつ厳格。
#[test]
fn security_headers_are_strict_and_present_on_200_and_404() {
    let v = start_view();
    let mut csps: Vec<String> = Vec::new();

    for path in all_assets() {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        csps.push(assert_security_headers(&r, &format!("200 {path}")));
    }

    // 404 の 3 経路: axum のルータ 404 / vendor の 404 / 未設定アセット。
    for path in [
        "/no-such-route-2279",
        "/vendor/nonexistent-addon-2279.js",
        "/style.css",
        "/capture.bin",
        "/tokenizer.json",
        "/replay",
    ] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は 404");
        csps.push(assert_security_headers(&r, &format!("404 {path}")));
    }

    // CSP は全応答で同一 (ページ間・status 間で揺れない)。
    let first = csps[0].clone();
    for (i, csp) in csps.iter().enumerate() {
        assert_eq!(
            *csp, first,
            "CSP が応答間で不一致 (index {i}): {csp:?} != {first:?}"
        );
    }
}

/// 3. 未知ルートと符号化 traversal は 200 にならず、安全側で拒否される。
#[test]
fn unknown_and_encoded_traversal_targets_are_rejected_safely() {
    let v = start_view();

    // UTF-8 として妥当な符号化 traversal / 未知ルートは 404。
    let traversal_404: &[&str] = &[
        "/vendor/../index.html",
        "/vendor/%2e%2e/index.html",
        "/vendor/%2E%2E%2Findex.html",
        "/vendor/..%2findex.html",
        "/vendor/..%5cindex.html",
        "/vendor/%2Fetc%2Fpasswd",
        "/vendor/%252e%252e%252findex.html",
        "/vendor/....//index.html",
        "/vendor/addons/../../index.html",
        "/vendor/%2e%2e%2fvendor/three.module.js",
        "/vendor/%00index.html",
        "/%2e%2e/%2e%2e/etc/passwd",
        "/..%2f..%2fetc%2fpasswd",
        "/static/../index.html",
        "/index.html",
        "/main.rs",
        "/vendor/main.rs",
        "/no-such-route-2279",
        "/assets/app.css",
        "/evil.mjs",
    ];
    for target in traversal_404 {
        let r = v.get(target);
        assert_eq!(
            r.status, 404,
            "GET {target} は 404 のはず (got {}) — traversal が解決された疑い",
            r.status
        );
        assert_safe_rejection(&r, target);
    }

    // UTF-8 として不正な符号化 path は URI 解析段階で 400。200 にならず、
    // 本文に内部情報を出さないことだけを固定する (404 に丸めない)。
    for target in ["/vendor/%c0%ae%c0%ae/index.html", "/vendor/%ff%fe.js"] {
        let r = v.get(target);
        assert_eq!(
            r.status, 400,
            "GET {target} は不正 UTF-8 path として 400 (got {})",
            r.status
        );
        assert_safe_rejection(&r, target);
    }

    // 正常アセットが traversal 検査で巻き添えになっていない (対照)。
    for path in ["/", "/vendor/three.module.js", "/frames.mjs"] {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} は 200 のまま");
    }
}

/// 4. Cache-Control の資産種別ごとの安全側の値と、条件付き GET の扱い。
///    ETag は現状未実装。実装された場合だけ書式・安定性・304 を固定し、
///    未実装なら未知の validator で 304 を返さないことを固定する。
#[test]
fn cache_control_and_conditional_validators_are_safe() {
    let v = start_view();

    // HTML は動的ビュー — 公開キャッシュ不可 (public / max-age を付けない)。
    for path in HTML_PAGES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        let cc = r.cache_control();
        assert!(
            !cc.contains("public"),
            "GET {path} を public キャッシュ不可: {cc:?}"
        );
        assert!(
            !cc.contains("max-age"),
            "GET {path} に max-age を付けない: {cc:?}"
        );
    }

    // 同梱 .mjs は常に no-cache (更新を即反映する)。
    for path in JS_MODULES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(r.cache_control(), "no-cache", "GET {path} の Cache-Control");
    }

    // vendor の 200 はキャッシュ可 (public + max-age)、404 は no-store。
    for path in VENDOR_FILES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        let cc = r.cache_control();
        assert!(
            cc.contains("public") && cc.contains("max-age="),
            "vendor 200 {path} はキャッシュ可: {cc:?}"
        );
    }
    for path in ["/vendor/nonexistent-addon-2279.js", "/capture.bin"] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は 404");
        let cc = r.cache_control();
        assert!(cc.contains("no-store"), "404 {path} は no-store: {cc:?}");
        assert!(
            !cc.contains("public") && !cc.contains("max-age"),
            "404 {path} を公開キャッシュ不可: {cc:?}"
        );
    }

    // 条件付き GET: 未知の validator で 304 を返さない (誤った鮮度判定の禁止)。
    for path in ["/", "/frames.mjs", "/vendor/three.module.js"] {
        let base = v.get(path);
        assert_eq!(base.status, 200, "GET {path} status");

        let unknown = v.get_with(path, "If-None-Match: \"denno-unknown-2279\"\r\n");
        assert_eq!(
            unknown.status, 200,
            "GET {path}: 未知の If-None-Match で 304 を返した"
        );
        assert_eq!(
            unknown.body, base.body,
            "GET {path}: 条件付きで本文が変わった"
        );

        let ims = v.get_with(path, "If-Modified-Since: Wed, 21 Oct 2015 07:28:00 GMT\r\n");
        assert_eq!(
            ims.status, 200,
            "GET {path}: Last-Modified を出していないのに 304 を返した"
        );
        assert_eq!(
            ims.body, base.body,
            "GET {path}: If-Modified-Since で本文が変わった"
        );

        // ETag が実装されていれば: quoted 形式・2 回で安定・一致する
        // If-None-Match で 304 + 空本文。未実装 (現状) はこのブロックを飛ばす。
        let etag = base.header("etag").map(str::to_string);
        if let Some(tag) = etag {
            let quoted = (tag.starts_with('"') && tag.ends_with('"'))
                || (tag.starts_with("W/\"") && tag.ends_with('"'));
            assert!(quoted, "GET {path}: ETag が quoted 形式でない: {tag:?}");
            assert!(tag.len() > 2, "GET {path}: ETag が空: {tag:?}");
            let again = v.get(path);
            assert_eq!(
                again.header("etag"),
                Some(tag.as_str()),
                "GET {path}: ETag がリクエスト間で揺れる"
            );
            let cond = v.get_with(path, &format!("If-None-Match: {tag}\r\n"));
            assert_eq!(
                cond.status, 304,
                "GET {path}: 一致する If-None-Match で 304 にならない"
            );
            assert!(
                cond.body.is_empty(),
                "GET {path}: 304 の本文が空でない ({} bytes)",
                cond.body.len()
            );
        }
    }
}
