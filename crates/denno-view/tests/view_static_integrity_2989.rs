//! task 2989: denno-view の **静的配信の完全性** (UTF-8 / 厳密 Content-Type /
//! Content-Length 一致 / CSP + nosniff) と、静的ルートに対する
//! HEAD / OPTIONS / POST / PUT / DELETE のメソッド境界、および同梱 HTML/JS に
//! 私設 LAN IP・外部 CDN URL が紛れ込んでいないことを固定する。
//!
//! `view_vendor_whitelist_2599.rs` は vendor の許可リストと traversal、
//! `view_assets_mime_2279.rs` は同梱アセット全体の MIME を見ているが、
//! 本ファイルは「ページ (`/`, `/2d`, `/3d`) と全許可 vendor 資産を同じ検査器で
//! 横断し、本文長と Content-Length の一致・厳密 UTF-8・CSP の完全一致まで
//! 一度に固定する」点と、「静的ルートの全メソッド行列」および
//! 「フロントエンド資産の外部依存ゼロ」を担当する。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status / ヘッダ / 本文バイト列をそのまま見る。
//!
//! 上流 (denno サーバー) は存在しない前提。`VIEW_UPSTREAM` は閉じたポートを指す。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 全応答に付く CSP (main.rs の `CSP_POLICY` と完全一致でなければならない)。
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

/// HTML ページ (ルートと期待 Content-Type)。
const HTML_ROUTES: &[(&str, &str)] = &[
    ("/", "text/html; charset=utf-8"),
    ("/2d", "text/html; charset=utf-8"),
    ("/3d", "text/html; charset=utf-8"),
];

/// 同梱 JS モジュールのルート (GET で配信されるもの)。
const MJS_ROUTES: &[&str] = &[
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
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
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

/// 200 の静的応答に共通して要求するもの:
/// 厳密 Content-Type、非空本文、Content-Length と本文長の一致、
/// 厳密 CSP、nosniff、NUL / 置換文字なし。
fn assert_static_ok(r: &Resp, target: &str, expected_ct: &str) {
    assert_eq!(r.status, 200, "GET {target} status (got {})", r.status);
    assert_eq!(
        r.content_type_lower(),
        expected_ct,
        "GET {target} の Content-Type が厳密一致しない: {:?}",
        r.content_type()
    );
    assert!(
        !r.body.is_empty(),
        "GET {target} の本文が空 (埋め込みが欠けている)"
    );
    assert_eq!(
        r.content_length(),
        Some(r.body.len()),
        "GET {target} の Content-Length が本文長と一致しない"
    );
    let body = r.utf8(target);
    assert!(
        !body.contains('\u{0}'),
        "GET {target} の本文に NUL バイトが混じる"
    );
    assert!(
        !body.contains('\u{fffd}'),
        "GET {target} の本文に置換文字 (U+FFFD) が混じる — 文字コード破損"
    );
    assert_eq!(
        r.header("content-security-policy"),
        Some(CSP_POLICY),
        "GET {target} の CSP が main.rs の CSP_POLICY と一致しない: {:?}",
        r.header("content-security-policy")
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "GET {target}: X-Content-Type-Options は nosniff"
    );
}

/// 1. `/`, `/2d`, `/3d` と全許可 vendor 資産が厳密 Content-Type / 完全本文 /
///    厳密 CSP / nosniff で配信される。本文はリクエスト間で揺れない。
#[test]
fn static_pages_and_vendor_assets_are_served_completely() {
    let v = start_view();

    for (target, expected_ct) in HTML_ROUTES {
        let r = v.get(target);
        assert_static_ok(&r, target, expected_ct);
        let body = r.utf8(target);
        assert!(
            body.trim_start()
                .to_ascii_lowercase()
                .starts_with("<!doctype html>"),
            "GET {target} が HTML ページとして始まらない: {:?}",
            &body[..body.len().min(40)]
        );
        assert!(
            body.contains("</html>"),
            "GET {target} の HTML が閉じていない — 埋め込みが途中で切れている"
        );

        // 2 回目も同一バイト列 (埋め込みの安定性)。
        let again = v.get(target);
        assert_eq!(again.status, 200, "GET {target} の 2 回目 status");
        assert_eq!(
            again.body, r.body,
            "GET {target} の本文がリクエスト間で揺れる"
        );
    }

    for name in VENDOR_WHITELIST {
        let target = format!("/vendor/{name}");
        let r = v.get(&target);
        assert_static_ok(&r, &target, "text/javascript; charset=utf-8");
        let body = r.utf8(&target);
        assert!(
            !body
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("<!doctype"),
            "GET {target} が JS MIME なのに HTML を返している"
        );
    }

    // 対照: 未知の vendor は 200 にならない (許可リストが効いている)。
    let unknown = v.get("/vendor/no-such-asset-2989.js");
    assert_eq!(unknown.status, 404, "未知 vendor は 404");
    assert_eq!(
        unknown.content_type_lower(),
        "text/plain; charset=utf-8",
        "未知 vendor の 404 Content-Type"
    );
}

/// 2. 静的ルートのメソッド行列: HEAD はヘッダのみ 200、GET/HEAD 以外は
///    405 + `Allow: GET,HEAD` + 空本文。どのメソッドでも panic せず、
///    その後もプロセスは正常に応答する。
#[test]
fn method_matrix_on_static_routes_is_consistent() {
    let v = start_view();

    let routes: &[&str] = &[
        "/",
        "/2d",
        "/3d",
        "/vendor/three.module.js",
        "/vendor/addons/postprocessing/Pass.js",
        "/view2d.mjs",
    ];

    for target in routes {
        let get = v.get(target);
        assert_eq!(get.status, 200, "GET {target} status");
        let get_ct = get.content_type_lower();

        // HEAD: 本文なし、Content-Type / Content-Length は GET と一致。
        let head = v.method("HEAD", target);
        assert_eq!(
            head.status, 200,
            "HEAD {target} status (got {})",
            head.status
        );
        assert!(head.body.is_empty(), "HEAD {target} に本文が付く");
        assert_eq!(
            head.content_type_lower(),
            get_ct,
            "HEAD {target} の Content-Type が GET と一致しない"
        );
        assert_eq!(
            head.content_length(),
            Some(get.body.len()),
            "HEAD {target} の Content-Length が GET の本文長と一致しない"
        );
        assert_eq!(
            head.header("content-security-policy"),
            Some(CSP_POLICY),
            "HEAD {target} の CSP"
        );
        assert_eq!(
            head.header("x-content-type-options"),
            Some("nosniff"),
            "HEAD {target} の nosniff"
        );

        // GET/HEAD 以外は 405。本文は空、Allow に GET,HEAD、セキュリティヘッダは付く。
        for method in ["OPTIONS", "POST", "PUT", "DELETE"] {
            let r = v.method(method, target);
            assert_eq!(
                r.status, 405,
                "{method} {target} は 405 (got {}) — 静的ルートが書き込みを受けた疑い",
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
            assert_eq!(
                r.header("content-security-policy"),
                Some(CSP_POLICY),
                "{method} {target} の 405 に CSP が無い/違う"
            );
            assert_eq!(
                r.header("x-content-type-options"),
                Some("nosniff"),
                "{method} {target} の 405 に nosniff が無い"
            );
        }
    }

    // メソッド行列の後もプロセスが生存している (panic / abort していない)。
    let after = v.get("/");
    assert_eq!(after.status, 200, "メソッド行列後に GET / が 200 でない");
}

/// IPv4 風トークンを走査し、RFC1918 / ループバック / リンクローカルの
/// アドレスが現れたらその文字列を返す。`172.16` などの前方一致だけでは
/// 誤検出するため、4 オクテットを数値として分類する。
fn find_private_ipv4(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        // 数字とドットの連続を 1 トークンとして切り出す。
        let start = i;
        let mut j = i;
        while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'.') {
            j += 1;
        }
        let token = &text[start..j];
        i = j;
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 4 || parts.iter().any(|p| p.is_empty() || p.len() > 3) {
            continue;
        }
        let octets: Option<Vec<u8>> = parts.iter().map(|p| p.parse::<u8>().ok()).collect();
        let Some(o) = octets else { continue };
        let private = o[0] == 10
            || o[0] == 127
            || (o[0] == 192 && o[1] == 168)
            || (o[0] == 172 && (16..=31).contains(&o[1]))
            || (o[0] == 169 && o[1] == 254);
        if private {
            return Some(token.to_string());
        }
    }
    None
}

/// 外部 CDN / 第三者ホストの識別子。フロントエンドは完全に同梱 (`'self'`) で
/// 動く前提なので、これらが 1 つでも現れたら失敗させる。
const EXTERNAL_HOST_MARKERS: &[&str] = &[
    "unpkg.com",
    "cdn.jsdelivr.net",
    "cdnjs.cloudflare.com",
    "esm.sh",
    "skypack.dev",
    "jspm.io",
    "googleapis.com",
    "gstatic.com",
    "cdn.",
];

/// 許容する URL リテラル (XML 名前空間は通信を行わない識別子)。
const ALLOWED_URL_PREFIXES: &[&str] = &["http://www.w3.org/"];

/// 本文中に現れる `http://` / `https://` の URL リテラルを抽出する。
fn url_literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for scheme in ["https://", "http://"] {
        let mut from = 0;
        while let Some(pos) = text[from..].find(scheme) {
            let start = from + pos;
            let rest = &text[start..];
            let end = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '<' | '>' | '`')
                })
                .unwrap_or(rest.len());
            out.push(rest[..end].to_string());
            from = start + scheme.len();
        }
    }
    out
}

/// フロントエンド資産 (HTML / 同梱 JS) の外部依存ゼロを検査する。
fn assert_no_private_ip_or_external_url(text: &str, what: &str) {
    if let Some(ip) = find_private_ipv4(text) {
        panic!("{what}: 私設/ループバック IP がハードコードされている: {ip}");
    }
    let lower = text.to_ascii_lowercase();
    for marker in EXTERNAL_HOST_MARKERS {
        assert!(
            !lower.contains(marker),
            "{what}: 外部 CDN / 第三者ホスト {marker:?} への参照がある"
        );
    }
    for url in url_literals(text) {
        let allowed = ALLOWED_URL_PREFIXES.iter().any(|p| url.starts_with(p));
        assert!(
            allowed,
            "{what}: 外部 URL リテラルがハードコードされている: {url}"
        );
    }
}

/// `src/` 直下のフロントエンド資産 (vendor を除く)。
fn first_party_files() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    let entries = std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("read_dir {} に失敗: {e}", root.display()));
    for entry in entries {
        let path = entry.expect("src のエントリ読み取り").path();
        if !path.is_file() {
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "html" || ext == "mjs" {
            out.push(path);
        }
    }
    out.sort();
    assert!(
        out.iter().any(|p| p.ends_with("index.html")),
        "src/ に index.html が無い — 走査対象が空"
    );
    out
}

/// 検出器そのものの自己検査 (空振りで通るテストにしない)。
#[test]
fn private_ip_detector_classifies_rfc1918_and_public_addresses() {
    for hit in [
        "const u = 'http://192.168.1.20:8098/';",
        "ws://10.0.0.5:9000/ws",
        "172.16.4.4",
        "172.31.255.255",
        "127.0.0.1",
        "169.254.10.1",
    ] {
        assert!(
            find_private_ipv4(hit).is_some(),
            "私設/ループバック IP を検出できていない: {hit}"
        );
    }
    for miss in [
        "172.32.0.1",
        "8.8.8.8",
        "1.2.3.4",
        "three.module.js v0.1.0",
        "2026.11.29",
    ] {
        assert!(
            find_private_ipv4(miss).is_none(),
            "公開アドレスを私設と誤検出した: {miss}"
        );
    }
}

/// URL 抽出器の自己検査: XML 名前空間だけを許容し、CDN は拾う。
#[test]
fn url_literal_detector_separates_namespaces_from_cdn_urls() {
    let ns = r#"const NS = 'http://www.w3.org/2000/svg';"#;
    let urls = url_literals(ns);
    assert_eq!(urls, vec!["http://www.w3.org/2000/svg".to_string()]);
    assert!(ALLOWED_URL_PREFIXES.iter().any(|p| urls[0].starts_with(p)));

    let cdn =
        r#"<script src="https://cdn.jsdelivr.net/npm/three@0.160/build/three.module.js"></script>"#;
    let urls = url_literals(cdn);
    assert!(
        urls.iter()
            .any(|u| u.starts_with("https://cdn.jsdelivr.net/")),
        "CDN URL を抽出できていない: {urls:?}"
    );
    assert!(
        !ALLOWED_URL_PREFIXES.iter().any(|p| urls[0].starts_with(p)),
        "CDN URL を許容扱いしている"
    );
}

/// 3. 同梱 HTML/JS に私設 LAN IP も外部 CDN URL も無い。ディスク上のソースと
///    実際に配信される本文の両方を走査する (埋め込み世代のズレも検出する)。
#[test]
fn embedded_frontend_has_no_private_ips_or_external_cdn_urls() {
    // (a) ソースファイル (HTML + 同梱 .mjs)。
    for path in first_party_files() {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{} の読み取りに失敗: {e}", path.display()));
        assert_no_private_ip_or_external_url(&text, &path.display().to_string());
    }

    // (b) 実際に配信される本文 (HTML 3 ページ + 全 .mjs)。
    let v = start_view();
    for (target, _) in HTML_ROUTES {
        let r = v.get(target);
        assert_eq!(r.status, 200, "GET {target} status");
        let body = r.utf8(target).to_string();
        assert_no_private_ip_or_external_url(&body, target);
    }
    for target in MJS_ROUTES {
        let r = v.get(target);
        assert_eq!(r.status, 200, "GET {target} status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {target} の Content-Type"
        );
        let body = r.utf8(target).to_string();
        assert_no_private_ip_or_external_url(&body, target);
    }
}
