//! task 1724: denno-view の全ルートに対する応答ヘッダ・メソッド・クエリ・
//! 埋め込みスクリプト衛生の境界検査。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! `routes_edge_1564.rs` / `security_assets_1664.rs` と同じ方針で、本物のバイナリを
//! 空きポートで起動し、生の HTTP/1.1 を喋って status / ヘッダ / 本文バイト列を
//! そのまま見る (URL 正規化を挟まない)。
//!
//! 見ているもの:
//!   1. 全静的路由で HEAD が GET と status / Content-Type / Content-Length を
//!      一致させ、本文を返さない (ルート間のパリティ)
//!   2. クエリ文字列を付けても status / Content-Type / 本文が変わらない。
//!      クエリ経由のヘッダ注入 (`%0d%0a`) が応答ヘッダに現れない
//!   3. GET/HEAD/POST/PUT/DELETE/OPTIONS のメソッド行列: GET 専用ルートは
//!      405 + Allow、/chat は GET/POST、/api/* は any() 中継、/ws は GET 以外 405
//!   4. CSP ヘッダは全ページで一貫し、存在するなら default-src を持ち
//!      `unsafe-eval` / ワイルドカード / 外部スキームを含まない。CORS を
//!      ワイルドカードで開かない
//!   5. Content-Type が路由の種別どおりで、HTML を別 MIME で配らない
//!   6. 埋め込み HTML の <script> が自己完結: 外部 src 無し、eval / new Function /
//!      document.write / javascript: 無し、外部 URL は XML 名前空間のみ
//!   7. 応答本文に /home パス・LAN IP・panic/backtrace の痕跡が無い
//!
//! 上流 (denno サーバー) は存在しない前提。VIEW_UPSTREAM は閉じたポートを指す。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 生の HTTP 応答。ヘッダ名は小文字に落としてある。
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
    }

    /// `Allow` をカンマ区切りの大文字トークンへ分解する。
    fn allow(&self) -> Vec<String> {
        self.header("allow")
            .unwrap_or("")
            .split(',')
            .map(|s| s.trim().to_ascii_uppercase())
            .filter(|s| !s.is_empty())
            .collect()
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

/// `method` と生の `raw_target` をそのままリクエスト行に載せる。
fn request(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
}

/// 失敗しても panic しない 1 往復 (起動確認用)。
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

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。
/// `free_port()` は bind → 解放なので競合の窓がある。子が生きていて `/` を
/// 実際に配信している個体だけを採用し、駄目なら別ポートで再試行する。
fn start_view() -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
            .env("VIEW_PORT", port.to_string())
            // 上流は意図的に閉じたポート。ページ配信は上流に依存しない。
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

/// 埋め込み HTML ページ (include_str! の実体)。配信バイト列との一致も見る。
const HTML_ASSETS: &[(&str, &str)] = &[
    ("/", include_str!("../src/index.html")),
    ("/2d", include_str!("../src/index2d.html")),
    ("/3d", include_str!("../src/index3d.html")),
    ("/chat", include_str!("../src/chat.html")),
];

const HTML_ROUTES: &[&str] = &["/", "/2d", "/3d", "/chat"];

const JS_ROUTES: &[&str] = &[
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

const VENDOR_ROUTES: &[&str] = &[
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

/// 上流無しでも固定本文を返す JSON 路由。
const JSON_OK_ROUTES: &[&str] = &["/status", "/healthz", "/code/src", "/v1/limits"];

/// 環境変数未設定で 404 を返す路由 (配信経路そのものは存在する)。
const UNCONFIGURED_ROUTES: &[&str] = &["/tokenizer.json", "/replay", "/capture.bin"];

/// GET 専用で 200/404 を返す路由 (HEAD パリティとクエリ不変の対象)。
fn static_routes() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    v.extend_from_slice(HTML_ROUTES);
    v.extend_from_slice(JS_ROUTES);
    v.extend_from_slice(VENDOR_ROUTES);
    v.extend_from_slice(JSON_OK_ROUTES);
    v.extend_from_slice(UNCONFIGURED_ROUTES);
    v
}

/// `<script>...</script>` / `<style>` の中身をすべて取り出す。
fn blocks<'a>(html: &'a str, tag: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let lower = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}");
    let mut cursor = 0usize;
    while let Some(pos) = lower[cursor..].find(&open) {
        let open_start = cursor + pos;
        let Some(tag_end_rel) = html[open_start..].find('>') else {
            break;
        };
        // `<scripture>` のような別タグを拾わない。
        let after = html[open_start + open.len()..].chars().next();
        if !after.map_or(true, |c| c.is_whitespace() || c == '>') {
            cursor = open_start + open.len();
            continue;
        }
        let body_start = open_start + tag_end_rel + 1;
        match lower[body_start..].find(&close) {
            Some(end) => {
                out.push(&html[body_start..body_start + end]);
                cursor = body_start + end + close.len();
            }
            None => {
                out.push(&html[body_start..]);
                break;
            }
        }
    }
    out
}

/// `attr="..."` / `attr='...'` の値を取り出す。直前が空白か `<` のときだけ
/// 属性名とみなす (`data-src=` などを拾わない)。
fn attr_values<'a>(html: &'a str, attr: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(pos) = html[cursor..].find(attr) {
        let start = cursor + pos;
        cursor = start + attr.len();
        let boundary = html[..start]
            .chars()
            .next_back()
            .map_or(true, |c| c.is_whitespace() || c == '<');
        if !boundary {
            continue;
        }
        let mut j = cursor;
        while let Some(c) = html[j..].chars().next() {
            if c.is_whitespace() {
                j += c.len_utf8();
            } else {
                break;
            }
        }
        if !html[j..].starts_with('=') {
            continue;
        }
        j += 1;
        while let Some(c) = html[j..].chars().next() {
            if c.is_whitespace() {
                j += c.len_utf8();
            } else {
                break;
            }
        }
        let quote = match html[j..].chars().next() {
            Some(q @ ('"' | '\'')) => q,
            _ => continue,
        };
        j += quote.len_utf8();
        let rest = &html[j..];
        if let Some(end) = rest.find(quote) {
            out.push(&rest[..end]);
            cursor = j + end + quote.len_utf8();
        }
    }
    out
}

/// JS のコメントだけを空白に置き換える。文字列リテラルの中身は残す
/// (SVG 名前空間やコメント中の案内 URL を「取得先」と誤検出しないため)。
fn strip_js_comments(src: &str) -> String {
    #[derive(Clone, Copy, PartialEq)]
    enum St {
        Code,
        Line,
        Block,
        Single,
        Double,
        Template,
    }
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut st = St::Code;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        match st {
            St::Code => {
                if c == '/' && next == Some('/') {
                    st = St::Line;
                    i += 2;
                } else if c == '/' && next == Some('*') {
                    st = St::Block;
                    i += 2;
                } else {
                    if c == '\'' {
                        st = St::Single;
                    } else if c == '"' {
                        st = St::Double;
                    } else if c == '`' {
                        st = St::Template;
                    }
                    out.push(c);
                    i += 1;
                }
            }
            St::Line => {
                if c == '\n' {
                    out.push('\n');
                    st = St::Code;
                }
                i += 1;
            }
            St::Block => {
                if c == '*' && next == Some('/') {
                    st = St::Code;
                    i += 2;
                } else {
                    if c == '\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            St::Single | St::Double | St::Template => {
                out.push(c);
                if c == '\\' {
                    if let Some(n) = next {
                        out.push(n);
                        i += 2;
                        continue;
                    }
                }
                let closes = match st {
                    St::Single => c == '\'',
                    St::Double => c == '"',
                    _ => c == '`',
                };
                if closes {
                    st = St::Code;
                }
                i += 1;
            }
        }
    }
    out
}

/// `callee(` の呼び出しか。直前が識別子文字なら別名 (`retrieval(` など) を除外する。
fn has_call(code: &str, callee: &str) -> bool {
    let needle = format!("{callee}(");
    let mut cursor = 0usize;
    while let Some(pos) = code[cursor..].find(&needle) {
        let start = cursor + pos;
        cursor = start + needle.len();
        let before = code[..start].chars().next_back();
        if before.map_or(true, |c| !(c.is_alphanumeric() || c == '_' || c == '$')) {
            return true;
        }
    }
    false
}

/// `http(s)://` で始まるトークンを集める。
fn external_tokens(code: &str) -> Vec<&str> {
    code.split(|c: char| {
        c.is_whitespace()
            || c == '"'
            || c == '\''
            || c == '`'
            || c == '('
            || c == ')'
            || c == '='
            || c == ';'
            || c == ','
            || c == '<'
            || c == '>'
            || c == '{'
            || c == '}'
    })
    .filter(|t| t.starts_with("http://") || t.starts_with("https://"))
    .collect()
}

/// SVG / XML の名前空間 URI は取得先ではない。
fn is_namespace_uri(token: &str) -> bool {
    token.starts_with("http://www.w3.org/") || token.starts_with("https://www.w3.org/")
}

fn is_external_url(value: &str) -> bool {
    let v = value.trim().to_ascii_lowercase();
    v.starts_with("http://") || v.starts_with("https://") || v.starts_with("//")
}

/// GET と HEAD が status / Content-Type / Content-Length を一致させ、
/// HEAD の本文が空であること。静的路由のパリティを一括で固定する。
#[test]
fn head_mirrors_get_on_every_static_route() {
    let v = start_view();
    let mut checked = 0usize;

    for target in static_routes() {
        let get = v.get(target);
        let head = v.method("HEAD", target);
        assert_eq!(head.status, get.status, "HEAD {target} の status");
        assert!(
            head.body.is_empty(),
            "HEAD {target} に本文が付いている: {} bytes",
            head.body.len()
        );
        assert_eq!(
            head.content_type().to_ascii_lowercase(),
            get.content_type().to_ascii_lowercase(),
            "HEAD {target} の Content-Type が GET と異なる"
        );
        assert_eq!(
            head.content_length(),
            get.content_length(),
            "HEAD {target} の Content-Length が GET と異なる"
        );
        assert_eq!(
            get.content_length(),
            Some(get.body.len()),
            "GET {target} の Content-Length が本文長と一致しない"
        );
        checked += 1;
    }

    // 一覧外の代表的な境界: 未知ルートは HEAD でも空の 404。
    let head = v.method("HEAD", "/does-not-exist");
    assert_eq!(head.status, 404, "HEAD 未知ルート");
    assert!(head.body.is_empty(), "HEAD 未知ルートに本文");

    assert!(
        checked >= 30,
        "HEAD パリティを見た路由が少なすぎる: {checked}"
    );
}

/// クエリ文字列は配信内容に影響しない。クエリ経由のヘッダ注入も起きない。
#[test]
fn query_strings_do_not_change_payload_or_inject_headers() {
    let v = start_view();

    for target in static_routes() {
        let bare = v.get(target);
        let query = v.get(&format!("{target}?v=1724&x=%2e%2e&empty="));
        assert_eq!(query.status, bare.status, "GET {target}?… の status");
        assert_eq!(
            query.content_type().to_ascii_lowercase(),
            bare.content_type().to_ascii_lowercase(),
            "GET {target}?… の Content-Type が変わった"
        );
        assert_eq!(
            query.body, bare.body,
            "GET {target}?… の本文がクエリで変わった"
        );
    }

    // /ws はクエリを付けても同じく 400 (アップグレード無し)。
    let ws = v.get("/ws");
    let ws_q = v.get("/ws?token=abc");
    assert_eq!(ws.status, 400, "GET /ws はアップグレード無しで 400");
    assert_eq!(ws_q.status, ws.status, "GET /ws?… の status");
    assert_eq!(ws_q.body, ws.body, "GET /ws?… の本文");

    // CRLF / NUL をパーセントエンコードで混ぜても、応答ヘッダに現れない。
    let bare = v.get("/");
    let injected = v.get("/?x=%0d%0aX-Injected:%20yes&y=%00&z=%0aSet-Cookie:%20a=b");
    assert_eq!(injected.status, 200, "注入クエリで / が壊れた");
    assert_eq!(injected.body, bare.body, "注入クエリで / の本文が変わった");
    assert!(
        injected.header("x-injected").is_none(),
        "クエリ経由で X-Injected ヘッダが注入された"
    );
    assert!(
        injected.header("set-cookie").is_none(),
        "クエリ経由で Set-Cookie が注入された"
    );
    for (k, val) in &injected.headers {
        let line = format!("{k}: {val}").to_ascii_lowercase();
        assert!(
            !line.contains("x-injected") && !line.contains("set-cookie"),
            "注入トークンが応答ヘッダに残っている: {line:?}"
        );
    }

    // /api はクエリをそのまま上流へ渡す路由。上流不在でも status 種別は保つ。
    let api = v.get("/api/v1/model/shape?x=1&y=2");
    assert_eq!(api.status, 502, "GET /api/…?… は上流不在で 502");
    assert!(
        api.content_type()
            .to_ascii_lowercase()
            .starts_with("application/json"),
        "GET /api/…?… の Content-Type: {:?}",
        api.content_type()
    );
}

/// GET/HEAD/POST のメソッド行列を全ルートで固定する。
#[test]
fn method_matrix_matches_route_intent() {
    let v = start_view();

    // GET 専用ルートは書き込み系メソッドを 405 + Allow: GET,HEAD で拒否する。
    // `/chat` は POST を持つので別枠 (下で検証する)。
    for target in static_routes().into_iter().filter(|t| *t != "/chat") {
        for method in ["POST", "PUT", "DELETE", "OPTIONS", "PATCH"] {
            let r = v.method(method, target);
            assert_eq!(r.status, 405, "{method} {target} は 405 のはず");
            let allow = r.allow();
            assert!(
                allow.contains(&"GET".to_string()),
                "{method} {target} の Allow に GET が無い: {allow:?}"
            );
            assert!(
                allow.contains(&"HEAD".to_string()),
                "{method} {target} の Allow に HEAD が無い: {allow:?}"
            );
            assert!(
                !allow.contains(&method.to_string()),
                "{method} {target} の Allow が自分を含む: {allow:?}"
            );
            assert!(
                r.body.is_empty(),
                "{method} {target} の 405 本文は空: {} bytes",
                r.body.len()
            );
        }
    }

    // /chat は GET (画面) と POST (上流 /v1/messages 中継) の二本立て。
    let page = v.get("/chat");
    assert_eq!(page.status, 200, "GET /chat");
    assert!(
        page.content_type()
            .to_ascii_lowercase()
            .starts_with("text/html"),
        "GET /chat の Content-Type: {:?}",
        page.content_type()
    );
    let head = v.method("HEAD", "/chat");
    assert_eq!(head.status, 200, "HEAD /chat");
    assert!(head.body.is_empty(), "HEAD /chat に本文");
    let post = v.method("POST", "/chat");
    assert_eq!(
        post.status, 502,
        "POST /chat は上流不在で 502 (405 ではない)"
    );
    assert!(
        post.content_type()
            .to_ascii_lowercase()
            .starts_with("application/json"),
        "POST /chat の Content-Type: {:?}",
        post.content_type()
    );
    let body = post.text();
    assert!(
        body.contains("upstream unreachable") && body.contains("api_error"),
        "POST /chat の 502 本文が契約と違う: {body:?}"
    );
    let del = v.method("DELETE", "/chat");
    assert_eq!(del.status, 405, "DELETE /chat");
    let allow = del.allow();
    assert!(
        allow.contains(&"GET".to_string()),
        "DELETE /chat Allow: {allow:?}"
    );
    assert!(
        allow.contains(&"POST".to_string()),
        "DELETE /chat Allow: {allow:?}"
    );
    assert!(
        !allow.contains(&"DELETE".to_string()),
        "DELETE /chat Allow: {allow:?}"
    );

    // /api/* は any() なので全メソッドが中継される (405 にしない)。
    for method in ["GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS"] {
        let r = v.method(method, "/api/v1/intervene");
        assert_eq!(
            r.status, 502,
            "{method} /api/v1/intervene は中継され 502 のはず (405/404 ではない)"
        );
        assert!(
            r.content_type()
                .to_ascii_lowercase()
                .starts_with("application/json"),
            "{method} /api/… の Content-Type: {:?}",
            r.content_type()
        );
        if method == "HEAD" {
            assert!(r.body.is_empty(), "HEAD /api/… に本文");
        } else {
            assert!(
                r.text().contains("upstream unreachable"),
                "{method} /api/… の 502 本文が契約と違う"
            );
        }
    }

    // /ws は GET のみ。アップグレード無しの GET は 400、それ以外は 405。
    assert_eq!(v.get("/ws").status, 400, "GET /ws (アップグレード無し)");
    for method in ["HEAD", "POST", "PUT", "DELETE"] {
        assert_eq!(v.method(method, "/ws").status, 405, "{method} /ws は 405");
    }

    // 未知ルートはメソッドに依らず 404 で空本文。
    for method in ["GET", "HEAD", "POST", "DELETE"] {
        let r = v.method(method, "/does-not-exist");
        assert_eq!(r.status, 404, "{method} 未知ルート");
        assert!(r.body.is_empty(), "{method} 未知ルートの本文は空");
    }
}

/// CSP は全ページで一貫。存在するなら default-src を持ち、unsafe-eval /
/// ワイルドカード / 外部スキームを含まない。CORS をワイルドカードで開かない。
#[test]
fn csp_headers_are_absent_or_strict_and_uniform() {
    let v = start_view();

    let mut seen: Vec<(&str, Option<String>)> = Vec::new();
    for path in HTML_ROUTES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        seen.push((
            path,
            r.header("content-security-policy").map(str::to_string),
        ));
        // 参考: report-only も同じ基準で見る。
        if let Some(ro) = r.header("content-security-policy-report-only") {
            assert_strict_csp(ro, &format!("{path} (report-only)"));
        }
    }

    let first = seen[0].1.clone();
    for (path, csp) in &seen {
        assert_eq!(
            *csp, first,
            "CSP がページ間で不一致: / は {first:?}, {path} は {csp:?}"
        );
    }
    if let Some(csp) = &first {
        assert_strict_csp(csp, "全ページ共通 CSP");
    }

    // 全ルートで CORS のワイルドカード解放と x-powered-by を禁止する。
    for target in static_routes() {
        let r = v.get(target);
        if let Some(origin) = r.header("access-control-allow-origin") {
            assert_ne!(
                origin.trim(),
                "*",
                "GET {target} が CORS をワイルドカードで開いている"
            );
        }
        assert!(
            r.header("x-powered-by").is_none(),
            "GET {target} が x-powered-by を漏らしている"
        );
    }
}

fn assert_strict_csp(csp: &str, ctx: &str) {
    let lower = csp.to_ascii_lowercase();
    assert!(
        lower.contains("default-src"),
        "{ctx}: CSP に default-src が無い: {csp:?}"
    );
    assert!(
        !lower.contains("unsafe-eval"),
        "{ctx}: CSP が unsafe-eval を許可している: {csp:?}"
    );
    assert!(
        !lower
            .split(|c: char| c.is_whitespace() || c == ';')
            .any(|t| t == "*"),
        "{ctx}: CSP にワイルドカードがある: {csp:?}"
    );
    assert!(
        !lower.contains("http://") && !lower.contains("https://"),
        "{ctx}: CSP が外部スキームを許可している: {csp:?}"
    );
}

/// Content-Type が路由の種別どおりで、HTML を別 MIME で配らない。
#[test]
fn served_headers_are_typed_and_not_sniffable() {
    let v = start_view();

    for path in HTML_ROUTES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        let ct = r.content_type().to_ascii_lowercase();
        assert!(
            ct.starts_with("text/html") && ct.contains("charset=utf-8"),
            "GET {path} は text/html; charset=utf-8: {:?}",
            r.content_type()
        );
        let cc = r.header("cache-control").unwrap_or("").to_ascii_lowercase();
        assert!(
            !cc.contains("public") && !cc.contains("max-age"),
            "HTML {path} を公開キャッシュ可能にしない: {cc:?}"
        );
    }

    for path in JS_ROUTES.iter().chain(VENDOR_ROUTES.iter()) {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "text/javascript; charset=utf-8",
            "GET {path} の Content-Type"
        );
        assert!(!r.body.is_empty(), "GET {path} 本文が空");
    }

    for path in JSON_OK_ROUTES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert!(
            r.content_type()
                .to_ascii_lowercase()
                .starts_with("application/json"),
            "GET {path} は application/json: {:?}",
            r.content_type()
        );
        assert!(!r.body.is_empty(), "GET {path} 本文が空");
    }

    for path in UNCONFIGURED_ROUTES {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は未設定で 404");
        assert!(
            !r.content_type()
                .to_ascii_lowercase()
                .starts_with("text/html"),
            "GET {path} の 404 に HTML を返さない: {:?}",
            r.content_type()
        );
    }
    // capture の 404 は no-store を明示する (キャッシュ汚染を避ける)。
    let cap = v.get("/capture.bin");
    assert!(
        cap.header("cache-control")
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("no-store"),
        "capture 未設定の 404 は no-store"
    );

    // 配信 HTML は埋め込みアセットのバイト列と一致する (配信経路のパリティ)。
    for (path, asset) in HTML_ASSETS {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.body,
            asset.as_bytes(),
            "GET {path} の本文が include_str! の実体と一致しない"
        );
    }
}

/// 埋め込み HTML のスクリプトが自己完結していること。
#[test]
fn embedded_scripts_are_self_contained_and_have_no_dynamic_code() {
    // 検出器の健全性 (空振りしていないこと) を先に固定する。
    assert!(has_call("x = eval('1')", "eval"));
    assert!(!has_call("const retrieval = 1; retrieval(2)", "eval"));
    assert!(has_call("document.write('<b>')", "document.write"));
    assert_eq!(
        external_tokens("f('https://cdn.invalid/a.js')"),
        vec!["https://cdn.invalid/a.js"]
    );
    assert!(is_namespace_uri("http://www.w3.org/2000/svg"));
    assert!(is_external_url("//cdn.invalid/a.js"));
    assert!(!is_external_url("/vendor/three.module.js"));
    let stripped = strip_js_comments("a(); // fetch('https://cdn.invalid/x')\nb();");
    assert!(!stripped.contains("cdn.invalid"));
    assert!(stripped.contains("a();") && stripped.contains("b();"));

    let mut scripts_seen = 0usize;
    let mut script_bytes = 0usize;
    let mut attrs_seen = 0usize;

    for (name, html) in HTML_ASSETS {
        let lower = html.to_ascii_lowercase();
        assert!(
            lower.contains("<!doctype html>"),
            "{name} に DOCTYPE 宣言が無い"
        );
        // <base href> は相対参照の基準を書き換えるので置かない。
        assert!(
            !lower.contains("<base"),
            "{name} に <base> タグがある (相対 URL の基準を書き換えられる)"
        );

        // <script src> / <link href> は同一オリジンのローカル参照のみ。
        for attr in ["src", "href"] {
            for value in attr_values(html, attr) {
                attrs_seen += 1;
                let v = value.trim().to_ascii_lowercase();
                assert!(
                    !is_external_url(value),
                    "{name} の {attr} が外部を指す: {value:?}"
                );
                assert!(
                    !v.starts_with("javascript:"),
                    "{name} の {attr} が javascript: スキーム: {value:?}"
                );
            }
        }

        let scripts = blocks(html, "script");
        assert!(
            !scripts.is_empty(),
            "{name} に <script> が無い (抽出の空振り)"
        );
        for script in scripts {
            scripts_seen += 1;
            script_bytes += script.len();
            let code = strip_js_comments(script);

            for callee in ["eval", "document.write", "document.writeln"] {
                assert!(
                    !has_call(&code, callee),
                    "{name} のインライン script が {callee}() を呼ぶ"
                );
            }
            assert!(
                !code.contains("new Function"),
                "{name} のインライン script が new Function を使う"
            );
            assert!(
                !code.to_ascii_lowercase().contains("javascript:"),
                "{name} のインライン script に javascript: スキームがある"
            );

            for token in external_tokens(&code) {
                assert!(
                    is_namespace_uri(token),
                    "{name} のインライン script が外部 URL を持つ: {token:?}"
                );
            }
        }
    }

    assert!(
        scripts_seen >= 7,
        "走査した <script> が少なすぎる: {scripts_seen}"
    );
    assert!(
        script_bytes > 50_000,
        "走査したインライン script が小さすぎる: {script_bytes} bytes"
    );
    assert!(
        attrs_seen >= 4,
        "src/href 属性を {attrs_seen} 個しか見ていない (抽出漏れの疑い)"
    );
}

/// 応答本文に /home パス・LAN IP・panic/backtrace の痕跡が無いこと。
#[test]
fn served_bodies_do_not_leak_paths_or_debug_state() {
    let v = start_view();

    let mut routes: Vec<String> = static_routes().iter().map(|s| s.to_string()).collect();
    routes.push("/ws".to_string());
    routes.push("/does-not-exist".to_string());
    routes.push("/api/v1/model/shape".to_string());

    for target in &routes {
        let r = v.get(target);
        let body = r.text();
        for needle in [
            "/home/",
            "panicked at",
            "RUST_BACKTRACE",
            "Backtrace",
            "root:x:",
            "192.168.",
            "10.0.0.",
            "172.16.",
        ] {
            assert!(
                !body.contains(needle),
                "GET {target} の本文に {needle:?} が漏れている"
            );
        }
        // 4xx 本文は列挙の手掛かりにしない。
        if (400..500).contains(&r.status) {
            assert!(
                r.body.len() < 4096,
                "GET {target} の 4xx 本文が大きすぎる: {} bytes",
                r.body.len()
            );
        }
    }

    // 5xx を返すのは上流不在を表す /api と POST /chat だけ。
    for target in static_routes() {
        let r = v.get(target);
        assert!(r.status < 500, "GET {target} が 5xx を返した: {}", r.status);
    }
}
