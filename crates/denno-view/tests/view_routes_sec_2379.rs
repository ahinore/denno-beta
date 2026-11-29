//! task 2379: denno-view の「ルート行列」「壊れたパーセント符号化」
//! 「メソッドごとの status」「エラー応答の上流 URL 非漏洩」を 1 本に固定する。
//!
//! `view_http_edge_2169.rs` (MIME / 405 / 壊れたクエリ) と
//! `view_edges_1711.rs` (空ストリーム / /api の 400) の隙間を埋める。
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status / ヘッダ / 本文バイト列をそのまま見る (クライアント側の
//! URL 正規化を挟まない)。
//!
//! 見ているもの:
//!   1. 主要ルートの行列: `/status` と `/healthz` は 200 JSON + no-store、
//!      `/` は 200 HTML (インライン CSS)、`.mjs` は 200 JS。CSS ファイルは
//!      同梱しないので `.css` は 404 で、HTML / text/css を名乗らない
//!   2. HEAD は GET と status / Content-Type / Content-Length を一致させ、
//!      本文を返さない。POST / PUT / DELETE は GET 専用ルートで 405 +
//!      `Allow: GET, HEAD` + 空本文、未知ルートでは 404
//!   3. 壊れたパーセント符号化 (`%zz`, `%`, `%2e%2e%2f`) は静的路由を
//!      200 のまま変えず、path 側は 404 (または安全側の 400) に落ちる。
//!      `/api/*` の壊れた列は 400 `invalid_request_error` で上流へ流さない
//!   4. 400 / 404 / 405 / 502 のどのエラー本文にも上流 URL (scheme / host /
//!      port) やファイルシステムの断片を出さない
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない: {e}: {}", self.text()))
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

/// `raw_target` をそのままリクエスト行に載せる (`%zz` を正規化させない)。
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

/// エラー本文にあってはいけない内部情報 (上流 URL / FS / ソース断片)。
fn leak_marker(body: &str) -> Option<&'static str> {
    const MARKERS: &[&str] = &[
        "http://",
        "https://",
        "ws://",
        "wss://",
        "file://",
        "127.0.0.1",
        "[package]",
        "[dependencies]",
        "root:",
        "/etc/",
    ];
    MARKERS.iter().copied().find(|m| body.contains(m))
}

/// 拒否・エラー応答 (400/404/405/502) の共通検査。
fn assert_safe_rejection(r: &Resp, what: &str) {
    assert!(
        matches!(r.status, 400 | 404 | 405 | 502),
        "{what} は 400/404/405/502 のはず (got {})",
        r.status
    );
    assert!(
        r.body.len() < 512,
        "{what} の本文が大きすぎる ({} bytes) — 内容を漏らしている疑い",
        r.body.len()
    );
    assert!(
        !r.content_type_lower().starts_with("text/html"),
        "{what} の拒否応答を HTML MIME で返している: {:?}",
        r.content_type()
    );
    let body = r.text();
    if let Some(m) = leak_marker(&body) {
        panic!("{what} の本文に漏洩マーカー {m:?} がある: {body:?}");
    }
}

/// 1. 主要ルートの行列: JSON / HTML / JS / CSS の status と MIME。
#[test]
fn status_healthz_html_and_js_assets_match_the_route_matrix() {
    let v = start_view();

    // /status は上流断でも 200。フレーム統計と upstream の鮮度を持つ。
    let status = v.get("/status");
    assert_eq!(status.status, 200, "GET /status");
    assert!(
        status.content_type_lower().starts_with("application/json"),
        "GET /status の Content-Type: {:?}",
        status.content_type()
    );
    assert_eq!(
        status.cache_control(),
        "no-store",
        "GET /status は no-store"
    );
    assert_eq!(
        status.content_length(),
        Some(status.body.len()),
        "GET /status の Content-Length"
    );
    let j = status.json();
    assert_eq!(j["schema"], 1, "/status schema: {j}");
    assert_eq!(j["service"], "denno-view", "/status service: {j}");
    assert_eq!(j["ok"], true, "/status ok: {j}");
    assert_eq!(j["frames"], 0, "フレーム未受信なので frames=0: {j}");
    assert_eq!(j["bytes"], 0, "フレーム未受信なので bytes=0: {j}");
    assert_eq!(j["upstream"]["connected"], false, "/status upstream: {j}");

    // /healthz は最小のヘルスチェック。上流は見ない。
    let health = v.get("/healthz");
    assert_eq!(health.status, 200, "GET /healthz");
    assert!(
        health.content_type_lower().starts_with("application/json"),
        "GET /healthz の Content-Type: {:?}",
        health.content_type()
    );
    assert_eq!(
        health.cache_control(),
        "no-store",
        "GET /healthz は no-store"
    );
    let h = health.json();
    assert_eq!(h["schema"], 1, "/healthz schema: {h}");
    assert_eq!(h["service"], "denno-view", "/healthz service: {h}");
    assert_eq!(h["ok"], true, "/healthz ok: {h}");

    // root は 200 HTML。CSS は外部ファイルではなくページ内の <style>。
    let root = v.get("/");
    assert_eq!(root.status, 200, "GET /");
    assert_eq!(
        root.content_type_lower(),
        "text/html; charset=utf-8",
        "GET / の Content-Type"
    );
    let html = root.text();
    assert!(
        html.starts_with("<!DOCTYPE html>"),
        "GET / が DOCTYPE で始まらない"
    );
    assert!(html.contains("<style"), "GET / にインライン CSS が無い");
    assert!(
        !html.contains("rel=\"stylesheet\""),
        "GET / が外部スタイルシートを参照している"
    );
    assert!(
        !html.contains("href=\"http"),
        "GET / が外部 URL を参照している"
    );

    // 同梱 JS は 200 + JavaScript MIME。
    for path in [
        "/frames.mjs",
        "/dash.mjs",
        "/view2d.mjs",
        "/chat.mjs",
        "/reconnect.mjs",
        "/vendor/three.module.js",
        "/vendor/addons/controls/OrbitControls.js",
    ] {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        assert_eq!(
            r.content_type_lower(),
            "text/javascript; charset=utf-8",
            "GET {path} の Content-Type"
        );
        assert!(!r.body.is_empty(), "GET {path} の本文が空");
        assert!(
            !r.text().starts_with("<!DOCTYPE html>"),
            "GET {path} が JS なのに HTML を返している"
        );
    }

    // CSS ファイルは同梱していない。404 を HTML / text/css で返さない。
    for path in ["/style.css", "/app.css", "/theme.css", "/vendor/theme.css"] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は未同梱で 404");
        let ct = r.content_type_lower();
        assert!(
            !ct.starts_with("text/html"),
            "GET {path} の 404 を HTML MIME で返している: {:?}",
            r.content_type()
        );
        assert!(
            !ct.starts_with("text/css"),
            "GET {path} は存在しないのに text/css を名乗っている"
        );
        assert!(
            !r.text().contains("<html"),
            "GET {path} の 404 に HTML 本文"
        );
        assert_safe_rejection(&r, &format!("GET {path}"));
    }
}

/// 2. HEAD は GET とパリティ。POST / PUT / DELETE は 405 (未知ルートは 404)。
#[test]
fn head_and_unsupported_methods_have_expected_status_codes() {
    let v = start_view();

    let routes = [
        "/",
        "/status",
        "/healthz",
        "/frames.mjs",
        "/vendor/three.module.js",
    ];

    // HEAD は GET と同じ status / Content-Type / Content-Length で本文は空。
    for target in routes {
        let get = v.get(target);
        assert_eq!(get.status, 200, "GET {target} status");
        let head = v.method("HEAD", target);
        assert_eq!(head.status, get.status, "HEAD {target} の status");
        assert!(
            head.body.is_empty(),
            "HEAD {target} に本文が付いている: {} bytes",
            head.body.len()
        );
        assert_eq!(
            head.content_type_lower(),
            get.content_type_lower(),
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
    }

    // GET 専用ルートの POST / PUT / DELETE は 405 + Allow: GET, HEAD + 空本文。
    let get_head = vec!["GET".to_string(), "HEAD".to_string()];
    for target in routes {
        for method in ["POST", "PUT", "DELETE"] {
            let r = v.method(method, target);
            assert_eq!(
                r.status, 405,
                "{method} {target} は 405 のはず (got {})",
                r.status
            );
            assert_eq!(
                r.allow_set(),
                get_head,
                "{method} {target} の Allow: {:?}",
                r.header("allow")
            );
            assert!(
                r.body.is_empty(),
                "{method} {target} の 405 本文は空: {} bytes",
                r.body.len()
            );
            assert!(
                !r.content_type_lower().starts_with("text/html"),
                "{method} {target} の 405 を HTML MIME で返している"
            );
            // Allow 以外のヘッダにメソッド名を反射しない。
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

    // 未知ルートはメソッドに依らず 404 で、405 に化けない。
    for method in ["HEAD", "POST", "PUT", "DELETE"] {
        let r = v.method(method, "/no-such-route-2379");
        assert_eq!(r.status, 404, "{method} 未知ルートは 404");
        assert!(r.body.is_empty(), "{method} 未知ルートの本文は空");
    }

    // /ws は GET 専用 (HEAD もアップグレード抽出で 405)。
    let r = v.method("HEAD", "/ws");
    assert_eq!(r.status, 405, "HEAD /ws は 405");
    assert!(r.body.is_empty(), "HEAD /ws の 405 本文は空");
}

/// 3. 壊れたパーセント符号化は静的路由を変えず、path 側は安全側に落ちる。
#[test]
fn malformed_percent_encoding_never_serves_content_or_reaches_upstream() {
    let v = start_view();

    // クエリ側の壊れた列は静的路由の status / MIME / 本文を変えない。
    let queries = [
        "?x=%zz",
        "?x=%2e%2e%2f",
        "?x=%",
        "?x=%2",
        "?%zz",
        "?x=%zz&y=%2e%2e%2f",
    ];
    for route in ["/", "/status", "/healthz", "/frames.mjs"] {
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
        }
    }

    // path 側の符号化 traversal / 壊れた列は 200 にならない。
    // (`%2e%2e%2f` は UTF-8 として妥当なので 404、`%zz` は経路により 400/404)
    for target in [
        "/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "/vendor/%2e%2e%2f%2e%2e%2fCargo.toml",
        "/vendor/..%2f..%2fCargo.toml",
        "/frames.mjs%2f%2e%2e%2fCargo.toml",
        "/status%2e%2e%2f",
        "/%zz",
        "/vendor/%zz.js",
        "/status%zz",
    ] {
        let r = v.get(target);
        assert!(
            r.status == 400 || r.status == 404,
            "GET {target} は 400/404 のはず (got {}) — traversal / 壊れた符号化が解決された疑い",
            r.status
        );
        assert!(
            !r.text().contains("<!DOCTYPE html>"),
            "GET {target} が HTML を返している"
        );
        assert_safe_rejection(&r, &format!("GET {target}"));
    }

    // /api/* の壊れた列は上流へ流す前に 400 JSON。
    for target in [
        "/api/%zz",
        "/api/v1/model/shape?x=%zz",
        "/api/v1/model/shape?x=%",
        "/api/v1/%zz",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 400, "GET {target} は 400");
        assert!(
            r.content_type_lower().starts_with("application/json"),
            "GET {target} の Content-Type: {:?}",
            r.content_type()
        );
        let j = r.json();
        assert_eq!(
            j["error"]["type"], "invalid_request_error",
            "GET {target}: {j}"
        );
        assert_safe_rejection(&r, &format!("GET {target}"));
    }

    // 妥当な `%2e%2e%2f` は 400 分岐ではなく中継へ回る (上流は落ちているので 502)。
    // 400 分岐が「壊れた列」だけで発火していることの対照。
    let r = v.get("/api/v1/model/shape?q=%2e%2e%2f");
    assert_eq!(r.status, 502, "GET /api/…?q=%2e%2e%2f は 502");
    assert!(
        r.text().contains("upstream unreachable"),
        "502 の本文: {}",
        r.text()
    );
    assert_safe_rejection(&r, "GET /api/…?q=%2e%2e%2f");

    // POST でも壊れた列は同じ 400 (メソッドで分岐しない)。
    let r = v.method("POST", "/api/v1/model/shape?x=%zz");
    assert_eq!(r.status, 400, "POST /api/…?x=%zz は 400");
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
    assert_safe_rejection(&r, "POST /api/…?x=%zz");
}

/// 4. エラー応答 (400/404/405/502) に上流 URL / FS の断片を漏らさない。
#[test]
fn error_responses_do_not_leak_internal_upstream_urls() {
    let v = start_view();

    // 正常系の JSON にも上流の scheme / host を出さない。
    for path in ["/status", "/healthz"] {
        let r = v.get(path);
        assert_eq!(r.status, 200, "GET {path} status");
        let body = r.text();
        for marker in ["ws://", "wss://", "http://", "https://", "127.0.0.1"] {
            assert!(
                !body.contains(marker),
                "GET {path} が上流情報 {marker:?} を漏らす: {body}"
            );
        }
    }

    // 未設定の記録系 404 は設定方法だけを案内し、パスや URL を出さない。
    for path in ["/replay", "/capture.bin", "/tokenizer.json"] {
        let r = v.get(path);
        assert_eq!(r.status, 404, "GET {path} は 404");
        assert_safe_rejection(&r, &format!("GET {path}"));
    }

    // 上流到達不能の 502 は宛先 URL を本文に出さない (reqwest の Display を捨てる)。
    for target in [
        "/api/v1/model/shape",
        "/api/v1/model/shape?q=%41",
        "/api/v1/limits",
    ] {
        let r = v.get(target);
        assert_eq!(r.status, 502, "GET {target} は 502");
        assert!(
            r.text().contains("upstream unreachable"),
            "GET {target} の 502 本文: {}",
            r.text()
        );
        assert_safe_rejection(&r, &format!("GET {target}"));
        // ヘッダにも上流ホストを載せない。
        for (k, val) in &r.headers {
            assert!(
                !val.contains("127.0.0.1") && !val.contains("://"),
                "GET {target} の {k} に上流情報が漏れている: {val:?}"
            );
        }
    }

    // 405 / 404 / 400 の本文も同様。
    let r = v.method("DELETE", "/status");
    assert_eq!(r.status, 405);
    assert_safe_rejection(&r, "DELETE /status");

    let r = v.get("/missing-2379");
    assert_eq!(r.status, 404);
    assert_safe_rejection(&r, "GET /missing-2379");

    let r = v.get("/api/v1/model/shape?x=%zz");
    assert_eq!(r.status, 400);
    assert_safe_rejection(&r, "GET /api/…?x=%zz");
}
