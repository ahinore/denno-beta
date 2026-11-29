//! task 2486: denno-view の XSS 対策 / CSP 厳格性 / 静的アセットの監査。
//!
//! 見ているもの (Rust から静的に、かつ実バイナリの HTTP 応答で):
//!   1. CSP と `x-content-type-options: nosniff` が全応答クラス
//!      (HTML / JS / JSON / 404 / 405) で同一値で付き、`unsafe-eval` と
//!      ワイルドカードと外部スキームを含まないこと
//!   2. クエリに載せた `<script>` 入りのマーカーが静的ルート / 404 / 502 の
//!      本文へ反射しないこと (モデル名・トレース名・エラー文字列の反射防止)
//!   3. HTML の `innerHTML` へ埋め込む信頼できない値 (トークン文字列・
//!      モデル名・トレースのラベル・エラー文言) が必ず `esc()` を通ること。
//!      テンプレートリテラルの `${...}` を字句走査して検査する
//!   4. トークン文字列を `innerHTML` に置く TopK バーのエスケープ、
//!      リクエストログの method / path のエスケープ
//!   5. モデル名・トレース情報・エラーは `textContent` で描くこと
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status / ヘッダ / 本文バイト列をそのまま見る。上流は閉じたポート。
//!
//! DOM には触らない。`cargo test -p denno-view` で走る。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const SRC_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const HTML_FILES: &[&str] = &["index.html", "index2d.html", "index3d.html", "chat.html"];

fn read_src(name: &str) -> String {
    let p = Path::new(SRC_DIR).join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {name} に失敗: {e}"))
}

// ---------------------------------------------------------------------------
// 生 HTTP クライアント (既存の view_routes_sec_2379 と同じ流儀)
// ---------------------------------------------------------------------------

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

fn request(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw, &format!("{method} {raw_target}"))
        .unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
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
            // 上流は意図的に閉じたポート。ページ配信は上流に依存しない。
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

// ---------------------------------------------------------------------------
// 1. CSP / nosniff の均一性と厳格性
// ---------------------------------------------------------------------------

/// 全応答クラスの標本。`(label, Resp)`。
fn response_classes(v: &View) -> Vec<(&'static str, Resp)> {
    vec![
        ("/ (html)", v.get("/")),
        ("/2d (html)", v.get("/2d")),
        ("/3d (html)", v.get("/3d")),
        ("/chat (html)", v.get("/chat")),
        ("/status (json)", v.get("/status")),
        ("/healthz (json)", v.get("/healthz")),
        ("/frames.mjs (js)", v.get("/frames.mjs")),
        (
            "/vendor/three.module.js (js)",
            v.get("/vendor/three.module.js"),
        ),
        ("unknown (404)", v.get("/definitely-not-a-route-2486")),
        ("POST /status (405)", v.method("POST", "/status")),
    ]
}

#[test]
fn csp_and_nosniff_are_identical_and_strict_on_every_response_class() {
    let v = start_view();
    let samples = response_classes(&v);

    let mut first_csp: Option<String> = None;
    for (label, r) in &samples {
        let csp = r
            .header("content-security-policy")
            .unwrap_or_else(|| panic!("{label}: CSP ヘッダが無い (status {})", r.status))
            .to_string();
        assert_eq!(
            r.header("x-content-type-options"),
            Some("nosniff"),
            "{label}: x-content-type-options は nosniff"
        );

        // 全応答で同じ CSP を配る (ページごとに緩めない)。
        match &first_csp {
            None => first_csp = Some(csp.clone()),
            Some(f) => assert_eq!(f, &csp, "{label}: CSP が他と違う: {csp:?}"),
        }

        for needle in [
            "default-src 'self'",
            "base-uri 'none'",
            "frame-ancestors 'none'",
            "object-src 'none'",
            "script-src 'self'",
            "form-action 'self'",
        ] {
            assert!(
                csp.contains(needle),
                "{label}: CSP に {needle:?} が無い: {csp:?}"
            );
        }
    }

    let csp = first_csp.expect("標本が空");
    let lower = csp.to_ascii_lowercase();
    // eval とワイルドカードと外部スキームを許さない。
    assert!(
        !lower.contains("unsafe-eval"),
        "CSP が eval を許す: {csp:?}"
    );
    assert!(!lower.contains('*'), "CSP がワイルドカードを含む: {csp:?}");
    for scheme in ["http:", "https:", "ws:", "wss:", "//"] {
        assert!(
            !lower.contains(scheme),
            "CSP に外部スキーム {scheme:?} が入っている: {csp:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. <script> 入りクエリの非反射 (モデル名 / トレース名 / エラー文言の代理)
// ---------------------------------------------------------------------------

#[test]
fn script_marker_in_query_is_not_reflected_by_any_static_or_error_route() {
    let v = start_view();
    // どの静的ページのソースにも現れない一意マーカー。
    const MARKER: &str = "zqx2486marker";
    let target_suffix = format!("q={MARKER}%3Cscript%3Ealert(1)%3C%2Fscript%3E");

    let routes = [
        "/",
        "/2d",
        "/3d",
        "/chat",
        "/status",
        "/healthz",
        "/frames.mjs",
        "/vendor/three.module.js",
        "/definitely-not-a-route-2486",
        // 上流は閉じているので /api は 502 の固定本文になる。
        "/api/v1/model/shape",
    ];
    for route in routes {
        let sep = if route.contains('?') { '&' } else { '?' };
        let target = format!("{route}{sep}{target_suffix}");
        let r = v.get(&target);
        let body = r.text();
        assert!(
            !body.contains(MARKER),
            "{route}: クエリのマーカーが本文へ反射している (status {}): {body:?}",
            r.status
        );
        // 反射が無いことの裏取り: エラー応答は HTML を名乗らない。
        if matches!(r.status, 400 | 404 | 405 | 502) {
            let ct = r.header("content-type").unwrap_or("").to_ascii_lowercase();
            assert!(
                !ct.starts_with("text/html"),
                "{route}: エラー応答を HTML MIME で返している: {ct:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. HTML の esc ヘルパがメタ文字を全部潰すこと
// ---------------------------------------------------------------------------

/// `function esc(s) { ... }` の本体を抜く (次の `\n}` まで)。
fn esc_body(src: &str) -> String {
    let start = src
        .find("function esc(s)")
        .unwrap_or_else(|| panic!("esc(s) が無い"));
    let tail = &src[start..];
    let end = tail.find("\n}").expect("esc(s) の終端が無い");
    tail[..end].to_string()
}

#[test]
fn html_escape_helpers_cover_all_metacharacters() {
    for file in ["index.html", "index2d.html"] {
        let src = read_src(file);
        let body = esc_body(&src);
        for ent in ["&amp;", "&lt;", "&gt;", "&quot;"] {
            assert!(
                body.contains(ent),
                "{file}: esc() が {ent} を出さない: {body:?}"
            );
        }
        // 置換対象の文字クラスに & < > " が入っている。
        assert!(
            body.contains("[&<>") || body.contains("[&<>\""),
            "{file}: esc() の対象文字クラスが & < > \" を覆っていない: {body:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. TopK のトークン文字列 / リクエストログのエスケープ
// ---------------------------------------------------------------------------

#[test]
fn topk_token_text_is_escaped_before_innerhtml() {
    let src = read_src("index.html");
    // tokenizer.json 由来のトークン文字列は `<script>` 等を含み得る。
    // innerHTML に置く 2 箇所 (ライブ / リプレイ) は esc() を通す。
    let wrapped = src.matches("esc((tokText(id)").count();
    assert_eq!(
        wrapped, 2,
        "TopK の tokText を esc() で包む箇所が 2 つでない: {wrapped}"
    );
    // 生の `>${(tokText(` が残っていないこと。
    assert!(
        !src.contains(">${(tokText("),
        "TopK の bar-label に生の tokText が残っている"
    );
}

#[test]
fn request_log_escapes_method_and_path() {
    let src = read_src("index2d.html");
    // logReq は innerHTML で行を組む。method / path は esc() を通す。
    assert!(
        src.contains("esc(method)") && src.contains("esc(path)"),
        "logReq が method / path をエスケープしていない"
    );
    assert!(
        !src.contains("+ method + ' ' + path +"),
        "logReq に生の method / path 連結が残っている"
    );
}

// ---------------------------------------------------------------------------
// 5. innerHTML の `${...}` へ信頼できない値を生で埋めないこと (字句走査)
// ---------------------------------------------------------------------------

/// 信頼できない入力に由来しうる識別子。innerHTML の補間式にこれらが
/// 現れたら `esc(` を通していることを要求する。
const UNTRUSTED_WORDS: &[&str] = &[
    "tokText", "model", "model_id", "label", "name", "trace", "err", "error", "message", "path",
    "method", "banner", "why", "at", "session", "src", "text",
];

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

/// `hay` に `word` が識別子境界付きで現れるか。
fn contains_word(hay: &str, word: &str) -> bool {
    let bytes = hay.as_bytes();
    let w = word.as_bytes();
    if w.is_empty() || bytes.len() < w.len() {
        return false;
    }
    let mut i = 0;
    while i + w.len() <= bytes.len() {
        if &bytes[i..i + w.len()] == w {
            let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
            let after = i + w.len();
            let after_ok = after == bytes.len() || !is_word_byte(bytes[after]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// 文字列リテラル ('", `) を飛ばして `;` まで 1 文を抜く。
fn statement_after(src: &[u8], from: usize) -> String {
    let mut i = from;
    let mut depth = 0i32;
    while i < src.len() {
        let c = src[i];
        match c {
            b'\'' | b'"' | b'`' => {
                let q = c;
                i += 1;
                while i < src.len() {
                    if src[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if src[i] == q {
                        break;
                    }
                    i += 1;
                }
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b';' if depth <= 0 => break,
            _ => {}
        }
        i += 1;
    }
    String::from_utf8_lossy(&src[from..i.min(src.len())]).into_owned()
}

/// 1 文中のテンプレート補間 `${...}` を全部抜く (波括弧の対応を取る)。
fn template_interpolations(stmt: &str) -> Vec<String> {
    let bytes = stmt.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'$' && bytes[i + 1] == b'{' {
            let start = i + 2;
            let mut j = start;
            let mut depth = 1i32;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    b'\'' | b'"' | b'`' => {
                        let q = bytes[j];
                        j += 1;
                        while j < bytes.len() {
                            if bytes[j] == b'\\' {
                                j += 2;
                                continue;
                            }
                            if bytes[j] == q {
                                break;
                            }
                            j += 1;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if depth == 0 && j > start {
                out.push(stmt[start..j - 1].to_string());
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

#[test]
fn innerhtml_interpolations_of_untrusted_fields_are_escaped() {
    let mut violations = Vec::new();
    for file in HTML_FILES {
        let src = read_src(file);
        let bytes = src.as_bytes();
        let mut from = 0usize;
        while let Some(rel) = src[from..].find("innerHTML") {
            let at = from + rel;
            // コメント行の中の言及は飛ばす。
            let line_start = src[..at].rfind('\n').map(|p| p + 1).unwrap_or(0);
            let line = &src[line_start..at];
            if line.trim_start().starts_with("//") || line.trim_start().starts_with('*') {
                from = at + "innerHTML".len();
                continue;
            }
            let stmt = statement_after(bytes, at);
            for expr in template_interpolations(&stmt) {
                if expr.contains("esc(") {
                    continue;
                }
                if let Some(word) = UNTRUSTED_WORDS.iter().find(|w| contains_word(&expr, w)) {
                    violations.push(format!(
                        "{file}: innerHTML の ${{{expr}}} に {word:?} が生で入る"
                    ));
                }
            }
            from = at + "innerHTML".len();
        }
    }
    assert!(
        violations.is_empty(),
        "innerHTML への未エスケープ埋め込み:\n{}",
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 6. モデル名 / トレース情報 / エラーは textContent で描く
// ---------------------------------------------------------------------------

#[test]
fn model_trace_and_error_renderers_use_textcontent() {
    let i2 = read_src("index2d.html");
    // モデル名 (カタログのラベル) は <option>.textContent。
    assert!(
        i2.contains("o.textContent = modelOptionText(c)"),
        "モデル選択のラベルが textContent で描かれていない"
    );
    // トレースの状態 / エラーは textContent。
    assert!(
        i2.contains("$('tr-info').textContent"),
        "トレース情報が textContent で描かれていない"
    );
    assert!(
        i2.contains("$('tr-err').textContent"),
        "トレースのエラーが textContent で描かれていない"
    );
    // トレース由来の why / at を innerHTML に置く箇所は esc() を通す。
    assert!(
        i2.contains("esc(lastReset.why)") && i2.contains("esc(lastReset.at)"),
        "トレース / キャッシュ情報の why / at がエスケープされていない"
    );

    // ルートページの ServerInfo (モデル名) は textContent。
    let i1 = read_src("index.html");
    assert!(
        i1.contains("srv.textContent ="),
        "ServerInfo のモデル名が textContent で描かれていない"
    );
}

// 使っていない補助の警告を避ける (PathBuf は将来の拡張用)。
#[allow(dead_code)]
fn _src_dir_pathbuf() -> PathBuf {
    Path::new(SRC_DIR).to_path_buf()
}
