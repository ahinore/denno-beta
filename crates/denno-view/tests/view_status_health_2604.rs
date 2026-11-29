//! task 2604: `/status` と `/healthz` の **メソッド境界** を固定する。
//!
//! `status_ux_1521.rs` は GET の本文・スキーマと `no-store` を見ているが、
//! HEAD / POST / DELETE の扱い (200 のヘッダ複製か、405 + Allow か) と、
//! それら全応答で CSP / nosniff が同一値で付くことは未固定。本ファイルは
//! その隙間だけを見る。
//!
//! denno-view はバイナリ crate なので Router を統合テストから直接は組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を
//! 喋って status 行・ヘッダ・本文バイト列をそのまま見る。
//!
//! 上流 (denno サーバー) は存在しない前提。`VIEW_UPSTREAM` は閉じたポートを指す。
//!
//! 見ているもの:
//!   1. GET /status・GET /healthz が 200 `OK` + `application/json; charset=utf-8`
//!      + `no-store` で、本文が期待どおりの JSON であること。
//!   2. HEAD が GET と同じ status / ヘッダ (Content-Type・Cache-Control・CSP・
//!      nosniff) を返し、本文が空であること。
//!   3. POST / DELETE が 405 `Method Not Allowed` + `Allow` に GET/HEAD を含み、
//!      本文が空で、CSP / nosniff が付くこと。
//!   4. 4 メソッドすべてで CSP 値が空でなく、全応答で完全に同一であること。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// 生の HTTP 応答。ヘッダ名は小文字、値は trim 済み。
struct Resp {
    status: u16,
    reason: String,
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

    fn csp(&self) -> Option<&str> {
        self.header("content-security-policy")
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// 本文が厳密に valid UTF-8 であることを確かめて &str を返す。
    fn utf8(&self, what: &str) -> &str {
        std::str::from_utf8(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が valid UTF-8 でない: {e}"))
    }

    fn json(&self, what: &str) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が JSON でない: {e}: {}", self.text()))
    }
}

fn parse(raw: &[u8]) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status_line = lines.next()?;
    let mut parts = status_line.splitn(3, ' ');
    let _version = parts.next()?;
    let status: u16 = parts.next()?.parse().ok()?;
    let reason = parts.next().unwrap_or("").trim().to_string();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Resp {
        status,
        reason,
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
            // 上流は意図的に閉じたポート。status / healthz は上流に依存しない。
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

/// 200 JSON 応答の共通ヘッダ検査。
fn assert_json_ok_headers(r: &Resp, what: &str) {
    assert_eq!(r.status, 200, "{what}: status");
    assert_eq!(r.reason, "OK", "{what}: reason phrase");
    assert_eq!(
        r.content_type_lower(),
        "application/json; charset=utf-8",
        "{what}: Content-Type: {:?}",
        r.content_type()
    );
    assert_eq!(r.cache_control(), "no-store", "{what}: Cache-Control");
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: X-Content-Type-Options"
    );
    let csp = r
        .csp()
        .unwrap_or_else(|| panic!("{what}: CSP ヘッダが無い"));
    assert!(!csp.trim().is_empty(), "{what}: CSP が空: {csp:?}");
    assert!(
        csp.to_ascii_lowercase().contains("default-src 'self'"),
        "{what}: CSP に default-src 'self' が無い: {csp:?}"
    );
    assert!(!r.body.is_empty(), "{what}: 200 なのに本文が空");
}

/// 1. GET /status と GET /healthz が JSON 200 で、本文が契約どおり。
#[test]
fn get_status_and_healthz_return_json_ok() {
    let v = start_view();

    let status = v.get("/status");
    assert_json_ok_headers(&status, "GET /status");
    let sj = status.json("GET /status");
    assert_eq!(sj["schema"], 1, "GET /status: schema");
    assert_eq!(sj["service"], "denno-view", "GET /status: service");
    assert_eq!(sj["status"], "ok", "GET /status: status");
    assert_eq!(sj["ok"], true, "GET /status: ok");
    assert!(
        sj["frames"].as_u64().is_some(),
        "GET /status: frames が数値: {:?}",
        sj["frames"]
    );
    assert!(
        sj["bytes"].as_u64().is_some(),
        "GET /status: bytes が数値: {:?}",
        sj["bytes"]
    );
    let up = &sj["upstream"];
    assert_eq!(
        up["connected"], false,
        "GET /status: 上流は閉じているので connected=false: {up:?}"
    );
    assert_eq!(
        up["stale"], true,
        "GET /status: フレーム未受信なので stale=true: {up:?}"
    );
    assert!(
        up["last_frame_age_ms"].is_null(),
        "GET /status: 未受信なら last_frame_age_ms=null: {up:?}"
    );
    assert!(
        up["stale_after_ms"].as_u64().is_some_and(|ms| ms > 0),
        "GET /status: stale_after_ms が正の数: {up:?}"
    );
    // JSON に HTML 断片やデバッグ出力が混ざっていない。
    let body = status.utf8("GET /status");
    assert!(
        !body.to_ascii_lowercase().contains("<!doctype"),
        "GET /status: JSON 本文に HTML が混ざる"
    );
    for dbg in ["eprintln!", "dbg!", "console.log(", "RUST_BACKTRACE"] {
        assert!(
            !body.contains(dbg),
            "GET /status: 本文にデバッグ出力 {dbg:?} がある"
        );
    }

    let health = v.get("/healthz");
    assert_json_ok_headers(&health, "GET /healthz");
    let hj = health.json("GET /healthz");
    assert_eq!(hj["schema"], 1, "GET /healthz: schema");
    assert_eq!(hj["service"], "denno-view", "GET /healthz: service");
    assert_eq!(hj["status"], "ok", "GET /healthz: status");
    assert_eq!(hj["ok"], true, "GET /healthz: ok");
    // 最小応答なのでキーは 4 個ちょうど。
    assert_eq!(
        hj.as_object().map(|o| o.len()),
        Some(4),
        "GET /healthz: キー数が 4 でない: {hj:?}"
    );
    // 固定本文 (順序も含めて契約)。
    assert_eq!(
        health.utf8("GET /healthz"),
        r#"{"schema":1,"service":"denno-view","status":"ok","ok":true}"#,
        "GET /healthz: 本文"
    );

    // 2 回取っても JSON の意味は変わらない (フレーム未受信で 0 のまま)。
    let again = v.get("/status");
    assert_eq!(again.status, 200, "GET /status の 2 回目");
    assert_eq!(
        again.json("GET /status 2 回目"),
        sj,
        "GET /status の JSON がリクエスト間で揺れる"
    );
}

/// 2. HEAD は GET と同じヘッダを返し、本文は空。
#[test]
fn head_mirrors_get_headers_without_body() {
    let v = start_view();

    for path in ["/status", "/healthz"] {
        let get = v.get(path);
        assert_json_ok_headers(&get, &format!("GET {path}"));

        let head = v.method("HEAD", path);
        assert_eq!(head.status, 200, "HEAD {path}: status");
        assert_eq!(head.reason, "OK", "HEAD {path}: reason phrase");
        assert!(
            head.body.is_empty(),
            "HEAD {path}: 本文が空でない ({} bytes)",
            head.body.len()
        );
        // ヘッダは GET と同一 (Content-Type / Cache-Control / CSP / nosniff)。
        assert_eq!(
            head.content_type_lower(),
            get.content_type_lower(),
            "HEAD {path}: Content-Type が GET と異なる"
        );
        assert_eq!(
            head.cache_control(),
            get.cache_control(),
            "HEAD {path}: Cache-Control が GET と異なる"
        );
        assert_eq!(
            head.header("x-content-type-options"),
            Some("nosniff"),
            "HEAD {path}: X-Content-Type-Options"
        );
        assert_eq!(head.csp(), get.csp(), "HEAD {path}: CSP が GET と異なる");
        assert!(
            head.csp().is_some_and(|c| !c.trim().is_empty()),
            "HEAD {path}: CSP が空"
        );
    }
}

/// 3. POST / DELETE は 405 + Allow: GET/HEAD、本文は空、セキュリティヘッダは付く。
#[test]
fn post_and_delete_are_405_with_allow_and_security_headers() {
    let v = start_view();

    for path in ["/status", "/healthz"] {
        for method in ["POST", "DELETE"] {
            let what = format!("{method} {path}");
            let r = v.method(method, path);
            assert_eq!(r.status, 405, "{what}: status");
            assert_eq!(r.reason, "Method Not Allowed", "{what}: reason phrase");
            assert!(
                r.body.is_empty(),
                "{what}: 405 の本文が空でない ({} bytes)",
                r.body.len()
            );
            // Allow は GET と HEAD を列挙する (順序・空白の揺れは許容)。
            let allow = r
                .header("allow")
                .unwrap_or_else(|| panic!("{what}: Allow ヘッダが無い"));
            let allowed: Vec<String> = allow
                .split(',')
                .map(|m| m.trim().to_ascii_uppercase())
                .filter(|m| !m.is_empty())
                .collect();
            assert!(
                allowed.iter().any(|m| m == "GET"),
                "{what}: Allow に GET が無い: {allow:?}"
            );
            assert!(
                allowed.iter().any(|m| m == "HEAD"),
                "{what}: Allow に HEAD が無い: {allow:?}"
            );
            assert!(
                !allowed.iter().any(|m| m == method),
                "{what}: Allow に拒否した {method} が入っている: {allow:?}"
            );

            // エラーでも CSP / nosniff は付く。公開キャッシュは名乗らない。
            assert_eq!(
                r.header("x-content-type-options"),
                Some("nosniff"),
                "{what}: X-Content-Type-Options"
            );
            assert!(
                r.csp().is_some_and(|c| !c.trim().is_empty()),
                "{what}: CSP ヘッダが無い/空"
            );
            let cc = r.cache_control();
            assert!(
                !cc.contains("public") && !cc.contains("max-age"),
                "{what}: 405 が公開キャッシュを名乗る: {cc:?}"
            );
            // 405 本文が無いので HTML / JSON を名乗らない。
            let ct = r.content_type_lower();
            assert!(
                !ct.starts_with("text/html") && !ct.starts_with("application/json"),
                "{what}: 405 が {ct:?} を名乗る"
            );
        }
    }
}

/// 4. CSP はメソッド・パスをまたいで完全に同一値。
#[test]
fn csp_is_identical_across_methods_and_endpoints() {
    let v = start_view();

    let mut samples: Vec<(String, String)> = Vec::new();
    for path in ["/status", "/healthz"] {
        for method in ["GET", "HEAD", "POST", "DELETE"] {
            let r = v.method(method, path);
            let label = format!("{method} {path}");
            let csp = r
                .csp()
                .unwrap_or_else(|| panic!("{label}: CSP ヘッダが無い"))
                .to_string();
            assert!(!csp.trim().is_empty(), "{label}: CSP が空");
            samples.push((label, csp));
        }
    }

    let (first_label, first_csp) = samples.first().expect("標本が空").clone();
    for (label, csp) in &samples {
        assert_eq!(
            csp, &first_csp,
            "{label}: CSP が {first_label} と異なる: {csp:?} vs {first_csp:?}"
        );
    }
}
