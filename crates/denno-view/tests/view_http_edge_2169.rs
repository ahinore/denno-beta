//! task 2169: denno-view の HTTP 応答を「資産種別ごとの MIME」「未対応メソッドの
//! 405」「壊れたクエリ文字列」「セキュリティヘッダの一貫性」の 4 軸で固定する。
//!
//! `http_contract_949.rs` (ルート / MIME の基本 / path traversal) と
//! `csp_routes_edge_1724.rs` (HEAD パリティ / メソッド行列 / CSP の厳格さ) の
//! 隙間を埋める。denno-view はバイナリ crate なので Router を統合テストから
//! 直接は組めない。1724 と同じく本物のバイナリを空きポートで起動し、生の
//! HTTP/1.1 を喋って status / ヘッダ / 本文バイト列をそのまま見る
//! (クライアント側の URL 正規化を挟まない)。
//!
//! 見ているもの:
//!   1. MIME の正確さ: HTML は `text/html; charset=utf-8`、JS は
//!      `text/javascript; charset=utf-8`、JSON は `application/json`。
//!      宣言 MIME と本文の実体が食い違わない (HTML 宣言なら DOCTYPE で始まる)。
//!      存在しない `.css` を HTML として返さない (MIME フォールバックの禁止)
//!   2. 未対応メソッド (POST/PUT/DELETE/PATCH/OPTIONS/TRACE/CONNECT) は
//!      全ルートで 405 + 正確な Allow + 空本文 + HTML 以外の MIME
//!   3. 壊れたクエリ (`?%`, `?a=%`, `?a=%ZZ`, `?&&&`, CRLF 注入, NUL,
//!      長大クエリ, 配列記法) で静的路由の status / MIME / 本文が変わらず、
//!      応答ヘッダに注入トークンが現れない
//!   4. セキュリティヘッダ (X-Content-Type-Options / CSP / X-Frame-Options /
//!      Referrer-Policy) は「全応答で無い」か「全応答で同一」のどちらかで、
//!      在るなら厳格。フレームワーク素性 (x-powered-by / server の版数) を漏らさない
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
    /// ヘッダ終端までの生テキスト (CRLF 注入の検査に使う)。
    raw_head: String,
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length").and_then(|s| s.parse().ok())
    }

    /// `Allow` を大文字トークンの集合として返す (順序に依存しない比較用)。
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

fn parse(raw: &[u8]) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let raw_head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = raw_head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Resp {
        status,
        headers,
        raw_head,
        body,
    })
}

/// `method` と生の `raw_target` をそのままリクエスト行に載せる。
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
const JSON_ROUTES: &[&str] = &["/status", "/healthz", "/v1/limits", "/code/src"];

/// 200 を返す静的路由の全体 (MIME と 405 の対象)。
fn static_routes() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    v.extend_from_slice(HTML_ROUTES);
    v.extend_from_slice(JS_ROUTES);
    v.extend_from_slice(VENDOR_ROUTES);
    v.extend_from_slice(JSON_ROUTES);
    v
}

/// 1. MIME の正確さ。宣言した種別と本文の実体を突き合わせる。
#[test]
fn mime_types_match_the_declared_asset_class() {
    let v = start_view();

    for path in HTML_ROUTES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.content_type_lower(),
            "text/html; charset=utf-8",
            "GET {path} は text/html; charset=utf-8"
        );
        let body = r.text().to_ascii_lowercase();
        assert!(
            body.starts_with("<!doctype html>"),
            "GET {path} が HTML MIME なのに DOCTYPE で始まらない: {:?}",
            body.chars().take(32).collect::<String>()
        );
    }

    for path in JS_ROUTES.iter().chain(VENDOR_ROUTES.iter()) {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {path} の JavaScript MIME"
        );
        assert!(!r.body.is_empty(), "GET {path} 本文が空");
        let body = r.text();
        assert!(
            !body.starts_with("<!DOCTYPE html>"),
            "GET {path} が JS MIME なのに HTML を返している"
        );
        assert!(
            !body.contains("\u{fffd}"),
            "GET {path} が UTF-8 として壊れたバイト列を含む"
        );
    }

    for path in JSON_ROUTES {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        let ct = r.content_type_lower();
        assert!(
            ct.starts_with("application/json"),
            "GET {path} は application/json: {:?}",
            r.content_type()
        );
        assert!(
            !ct.starts_with("text/html"),
            "GET {path} の JSON を HTML MIME で配っている"
        );
        let body = r.text();
        let trimmed = body.trim();
        assert!(
            trimmed.starts_with('{') && trimmed.ends_with('}'),
            "GET {path} の本文が JSON オブジェクトでない: {:?}",
            trimmed.chars().take(32).collect::<String>()
        );
    }

    // CSS は同梱していない。存在しない `.css` を HTML として返すと、
    // ブラウザの MIME スニッフィングで注入 HTML として解釈され得る。
    for path in [
        "/style.css",
        "/app.css",
        "/theme.css",
        "/vendor/theme.css",
        "/vendor/addons/controls/controls.css",
    ] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は未同梱で 404");
        assert!(
            !r.content_type_lower().starts_with("text/html"),
            "GET {path} の 404 を HTML MIME で返している: {:?}",
            r.content_type()
        );
        assert!(
            !r.content_type_lower().starts_with("text/css"),
            "GET {path} は存在しないのに text/css を名乗っている"
        );
        assert!(
            !r.text().contains("<html"),
            "GET {path} の 404 に HTML 本文"
        );
    }

    // 200 の応答は必ず Content-Type を持つ (MIME 無しはスニッフィングの余地)。
    for path in static_routes() {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert!(
            !r.content_type().is_empty(),
            "GET {path} の 200 に Content-Type が無い"
        );
        assert_eq!(
            r.content_length(),
            Some(r.body.len()),
            "GET {path} の Content-Length が本文長と一致しない"
        );
    }
}

/// 2. 未対応メソッドは全ルートで 405 + 正確な Allow + 空本文。
#[test]
fn unsupported_methods_get_405_with_exact_allow_and_empty_body() {
    let v = start_view();

    let methods = [
        "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "CONNECT",
    ];
    let get_head = vec!["GET".to_string(), "HEAD".to_string()];

    // /chat は POST (中継) を持つので、この一括行列からは外して下で別枠に検証する。
    for target in static_routes().into_iter().filter(|t| *t != "/chat") {
        for method in methods {
            let r = v.method(method, target);
            assert_eq!(
                r.status, 405,
                "{method} {target} は 405 のはず (got {})",
                r.status
            );
            assert_eq!(
                r.allow_set(),
                get_head,
                "{method} {target} の Allow は GET,HEAD のみ: {:?}",
                r.header("allow")
            );
            assert!(
                r.body.is_empty(),
                "{method} {target} の 405 本文は空: {} bytes",
                r.body.len()
            );
            assert!(
                !r.content_type_lower().starts_with("text/html"),
                "{method} {target} の 405 を HTML MIME で返している: {:?}",
                r.content_type()
            );
            // 405 の本文/ヘッダにメソッド名を反射しない (Allow 以外)。
            for (k, val) in &r.headers {
                if k == "allow" {
                    continue;
                }
                assert!(
                    !val.to_ascii_uppercase().contains(method),
                    "{method} {target} の {k} にメソッド名が反射している: {val:?}"
                );
            }
        }
    }

    // /chat は GET (画面) + POST (中継) の二本立て。
    let chat_allow = vec!["GET".to_string(), "HEAD".to_string(), "POST".to_string()];
    for method in ["PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "CONNECT"] {
        let r = v.method(method, "/chat");
        assert_eq!(r.status, 405, "{method} /chat は 405");
        assert_eq!(
            r.allow_set(),
            chat_allow,
            "{method} /chat の Allow: {:?}",
            r.header("allow")
        );
        assert!(r.body.is_empty(), "{method} /chat の 405 本文は空");
    }

    // 未知ルートはメソッドに依らず 404 で、405 に化けない。
    for method in ["POST", "PUT", "DELETE", "OPTIONS", "TRACE"] {
        let r = v.method(method, "/no-such-route-2169");
        assert_eq!(r.status, 404, "{method} 未知ルートは 404");
        assert!(r.body.is_empty(), "{method} 未知ルートの本文は空");
    }

    // /ws は GET 専用。HEAD はアップグレード抽出で 405 (本文は空)。
    for method in ["HEAD", "POST", "PUT", "DELETE", "OPTIONS"] {
        let r = v.method(method, "/ws");
        assert_eq!(r.status, 405, "{method} /ws は 405");
        assert!(r.body.is_empty(), "{method} /ws の 405 本文は空");
    }
}

/// 3. 壊れたクエリ文字列で静的路由の応答が変わらないこと。
#[test]
fn malformed_query_strings_do_not_change_static_responses() {
    let v = start_view();

    // 本文が小さい順から中程度まで。巨大な /code/src と vendor 本体は外す。
    let routes = [
        "/",
        "/2d",
        "/chat",
        "/frames.mjs",
        "/vendor/addons/shaders/CopyShader.js",
        "/status",
        "/healthz",
        "/v1/limits",
    ];

    let queries = [
        "?",
        "?%",
        "?a=%",
        "?a=%2",
        "?a=%ZZ",
        "?a=%%",
        "?&&&",
        "?=",
        "?a=1&a=2",
        "?a=1&&b=2",
        "?q=%00",
        "?q=%ff%fe",
        "?q=%E0%A4%AA",
        "?q=../..%2fetc%2fpasswd",
        "?a[]=1&a[b]=2",
        "?q=%3Cscript%3Ealert(1)%3C%2Fscript%3E",
        "?q=%0d%0aX-Injected:%20yes",
        "?q=%0aSet-Cookie:%20a=b",
    ];

    for route in routes {
        let bare = v.get(route);
        assert_eq!(bare.status, 200, "GET {route} status");
        for q in queries {
            let target = format!("{route}{q}");
            let r = v.get(&target);
            assert_eq!(r.status, bare.status, "GET {target} の status が変わった");
            assert_eq!(
                r.content_type_lower(),
                bare.content_type_lower(),
                "GET {target} の Content-Type が変わった"
            );
            assert_eq!(r.body, bare.body, "GET {target} の本文がクエリで変わった");
            assert_eq!(
                r.content_length(),
                Some(r.body.len()),
                "GET {target} の Content-Length が本文長と一致しない"
            );

            // ヘッダ注入: 注入トークンが独立ヘッダとして現れない。
            let lower_head = r.raw_head.to_ascii_lowercase();
            assert!(
                !lower_head.contains("x-injected"),
                "GET {target} で X-Injected ヘッダが注入された"
            );
            assert!(
                !lower_head.contains("set-cookie"),
                "GET {target} で Set-Cookie が注入された"
            );
            // ヘッダ行数が解析結果と一致する (CRLF で行を割られていない)。
            let line_count = r.raw_head.split("\r\n").count();
            assert_eq!(
                line_count,
                r.headers.len() + 1,
                "GET {target} のヘッダ行数が解析結果と食い違う (CRLF 注入の疑い)"
            );
            for (k, val) in &r.headers {
                assert!(
                    !val.contains('\r') && !val.contains('\n'),
                    "GET {target} の {k} に制御文字が入っている"
                );
            }
        }
    }

    // 長大クエリ (1024 バイト) でも 200 と本文が保たれる。
    let long = format!("/?a={}", "x".repeat(1024));
    let r = v.get(&long);
    assert_eq!(r.status, 200, "長大クエリで / が壊れた");
    assert_eq!(r.body, v.get("/").body, "長大クエリで / の本文が変わった");

    // /ws はクエリの内容に依らず同じ 400 (アップグレード無し)。
    let ws = v.get("/ws");
    assert_eq!(ws.status, 400, "GET /ws はアップグレード無しで 400");
    for q in ["?token=abc", "?%", "?a=%ZZ", "?q=%0d%0aX-Injected:%20yes"] {
        let r = v.get(&format!("/ws{q}"));
        assert_eq!(r.status, ws.status, "GET /ws{q} の status");
        assert_eq!(r.body, ws.body, "GET /ws{q} の本文");
        assert!(
            !r.raw_head.to_ascii_lowercase().contains("x-injected"),
            "GET /ws{q} でヘッダ注入"
        );
    }

    // /api/* の壊れたパーセント列は 400 JSON。上流 URL を本文に出さない。
    // (400 分岐そのものは view_edges_1711 が見る。ここでは注入の不在を見る。)
    for q in ["?x=%ZZ", "?x=%", "?x=%2", "?x=%%"] {
        let r = v.get(&format!("/api/v1/model/shape{q}"));
        assert_eq!(r.status, 400, "GET /api/…{q} は 400");
        assert!(
            r.content_type_lower().starts_with("application/json"),
            "GET /api/…{q} の Content-Type: {:?}",
            r.content_type()
        );
        let body = r.text();
        assert!(
            body.contains("invalid_request_error"),
            "GET /api/…{q} の本文が契約と違う: {body:?}"
        );
        assert!(
            !body.contains("http://") && !body.contains("https://"),
            "GET /api/…{q} が上流 URL を漏らす: {body:?}"
        );
        assert!(
            !r.raw_head.to_ascii_lowercase().contains("x-injected"),
            "GET /api/…{q} でヘッダ注入"
        );
    }
}

/// 4. セキュリティヘッダは「全応答で無い」か「全応答で同一」のどちらか。
#[test]
fn security_headers_are_uniform_across_all_response_classes() {
    let v = start_view();

    // 200 (HTML / JS / vendor / JSON)、404、405、400 (/ws, /api)、502 (POST /chat) を
    // ひとつの標本列にまとめ、クラスを跨いだ一貫性を見る。
    let mut samples: Vec<(String, Resp)> = Vec::new();
    for path in ["/", "/2d", "/3d", "/chat"] {
        samples.push((format!("GET {path}"), v.get(path)));
    }
    for path in ["/frames.mjs", "/vendor/three.module.js"] {
        samples.push((format!("GET {path}"), v.get(path)));
    }
    for path in JSON_ROUTES {
        samples.push((format!("GET {path}"), v.get(path)));
    }
    samples.push(("GET /missing-2169".to_string(), v.get("/missing-2169")));
    samples.push(("GET /ws".to_string(), v.get("/ws")));
    samples.push((
        "GET /api/v1/model/shape?x=%ZZ".to_string(),
        v.get("/api/v1/model/shape?x=%ZZ"),
    ));
    samples.push(("POST /".to_string(), v.method("POST", "/")));
    samples.push(("DELETE /status".to_string(), v.method("DELETE", "/status")));
    samples.push(("POST /chat".to_string(), v.method("POST", "/chat")));

    // 各ヘッダは「全部無い」か「全部同じ値」のどちらか。混在は設定漏れ。
    for name in [
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "content-security-policy",
        "content-security-policy-report-only",
        "permissions-policy",
    ] {
        let first = samples[0].1.header(name).map(str::to_string);
        for (label, r) in &samples {
            assert_eq!(
                r.header(name).map(str::to_string),
                first,
                "{label} の {name} が他と不一致 (全応答で揃えるか全応答で外す)"
            );
        }
    }

    // 在るなら値が正しい。nosniff は厳密一致。
    if let Some(v_) = samples[0].1.header("x-content-type-options") {
        assert_eq!(v_, "nosniff", "X-Content-Type-Options は nosniff のみ");
    }
    if let Some(v_) = samples[0].1.header("x-frame-options") {
        let up = v_.to_ascii_uppercase();
        assert!(
            up == "DENY" || up == "SAMEORIGIN",
            "X-Frame-Options は DENY / SAMEORIGIN: {v_:?}"
        );
    }
    if let Some(csp) = samples[0].1.header("content-security-policy") {
        assert_strict_csp(csp, "共通 CSP");
    }
    if let Some(csp) = samples[0].1.header("content-security-policy-report-only") {
        assert_strict_csp(csp, "共通 CSP (report-only)");
    }

    // フレームワーク素性とバージョンを漏らさない。
    for (label, r) in &samples {
        assert!(
            r.header("x-powered-by").is_none(),
            "{label} が x-powered-by を漏らしている"
        );
        if let Some(server) = r.header("server") {
            let lower = server.to_ascii_lowercase();
            assert!(
                !lower.contains("axum") && !lower.contains("hyper"),
                "{label} の Server がフレームワーク名を漏らす: {server:?}"
            );
            assert!(
                !server.chars().any(|c| c.is_ascii_digit()),
                "{label} の Server が版数を漏らす: {server:?}"
            );
        }
        for (k, val) in &r.headers {
            assert!(
                val.is_ascii(),
                "{label} の {k} に非 ASCII が入っている (ヘッダ汚染)"
            );
        }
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
