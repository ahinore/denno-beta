//! task 3081: denno-view の `/api/*` と `/chat` プロキシを
//! 「メソッド allowlist」「ホップ単位ヘッダの遮断」「要求本文の上限」
//! 「上流エラーの秘匿」の 4 軸で監査する。
//!
//! 見ているもの:
//!   1. `/api/*` は GET / HEAD / POST / PUT / PATCH / DELETE / OPTIONS だけを
//!      上流へ中継し、TRACE / 拡張メソッド / 小文字メソッドは上流へ 1 バイトも
//!      送らず 405 + 固定 `Allow` + 空本文で切る
//!   2. `/chat` は GET (画面) / HEAD / POST (中継) だけを受け、他は 405
//!   3. 要求本文の上限 (`VIEW_PROXY_MAX_BODY`) を超えた本文は 413 JSON で
//!      手前で切り、上流へは送らない。Content-Length の無い chunked でも
//!      上限で切る。既定 8 MiB は axum 既定の 2 MiB より大きく、3 MiB の
//!      プロンプトが通る
//!   4. ホップ単位ヘッダ (Connection / Keep-Alive / TE / Upgrade / Trailer /
//!      Transfer-Encoding / Proxy-*) は上流へ渡さず、上流が返しても
//!      クライアントへ返さない。Cookie / Authorization も転送しない
//!   5. 上流のタイムアウト / 壊れた応答は 504 / 502 の固定 JSON になり、
//!      内部ホスト・ポート・要求本文・メソッド名を反射しない
//!
//! denno-view はバイナリ crate なので Router を統合テストからは組めない。
//! 既存テストと同じく本物のバイナリを空きポートで起動し、生の HTTP/1.1 を喋る。
//! 上流モックは 127.0.0.1 だけで待ち受ける (外部ネットワークは使わない)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

/// CSP の `'sha256-...'` ハッシュトークンを取り除く。
/// ハッシュは script の内容から決まる定数で、要求メソッドを反射したものでは
/// ない。base64 が偶然メソッド名の部分列を含むことがあるため、反射検査の
/// 前だけ落とす (task 3161)。
fn strip_csp_hashes(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(p) = rest.find("'sha256-") {
        out.push_str(&rest[..p]);
        // 開始クォートの次から閉じクォートまでを捨てる。
        match rest[p + 1..].find('\'') {
            Some(end) => rest = &rest[p + 1 + end + 1..],
            None => rest = "",
        }
    }
    out.push_str(rest);
    out
}

/// 生の HTTP 応答。ヘッダ名は小文字、値は trim 済み。
struct Raw {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// 応答全体 (ヘッダ + 本文)。反射・漏えい検査はこちらで行う。
    raw: Vec<u8>,
}

impl Raw {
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

fn parse(raw: Vec<u8>) -> Option<Raw> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Raw {
        status,
        headers,
        body,
        raw,
    })
}

/// 1 往復して EOF まで読む。`extra` は追加の要求ヘッダ。
fn request(
    addr: &str,
    method: &str,
    target: &str,
    extra: &[(&str, &str)],
    body: &[u8],
) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra {
        let lower = k.to_ascii_lowercase();
        if lower == "content-length" || lower == "host" {
            continue; // 上の行が正
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).expect("write request head");
    if !body.is_empty() {
        s.write_all(body).expect("write request body");
    }
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

/// `Transfer-Encoding: chunked` で 1 チャンクにまとめて送る (Content-Length 無し)。
fn request_chunked(addr: &str, method: &str, target: &str, body: &[u8]) -> Raw {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
        body.len()
    );
    s.write_all(req.as_bytes()).expect("write chunked head");
    s.write_all(body).expect("write chunked body");
    s.write_all(b"\r\n0\r\n\r\n").expect("write chunked end");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(raw).unwrap_or_else(|| panic!("no header terminator for {method} {target}"))
}

/// 失敗しても panic しない 1 往復 (起動確認用)。
fn try_probe(addr: &str) -> Option<Raw> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(raw)
}

// ───────────────────────── 上流の TCP モック ─────────────────────────

/// 上流の壊れ方。
#[derive(Clone, Copy, Debug)]
enum Fault {
    /// 正常応答 (陽性対照)。
    Ok,
    /// 黙り込む (要求は読むが応答を書かない)。
    Hang,
    /// HTTP として解釈できないバイト列を返す。
    Malformed,
}

/// モックが受けた要求 (ヘッダは小文字、値は trim 済み)。
#[derive(Clone, Debug)]
struct Seen {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body_len: usize,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// 要求ヘッダ + 本文 (Content-Length 分) を読む。
fn read_request(s: &mut TcpStream) -> Option<Seen> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next()?;
    let mut it = first.split_whitespace();
    let method = it.next()?.to_string();
    let target = it.next()?.to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let want: usize = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < want {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    Some(Seen {
        method,
        target,
        headers,
        body_len: body.len(),
    })
}

fn handle_conn(
    mut s: TcpStream,
    seen: Arc<Mutex<Vec<Seen>>>,
    fault: Fault,
    extra_headers: Vec<(String, String)>,
) {
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let Some(req) = read_request(&mut s) else {
        return;
    };
    // pump_upstream の WS ハンドシェイクは常に失敗させる (応答せず閉じる)。
    if req.target.starts_with("/v1/telemetry/ws") {
        return;
    }
    seen.lock().unwrap().push(req);
    match fault {
        Fault::Ok => {
            let body = "{\"ok\":true}";
            let mut resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            );
            for (k, v) in &extra_headers {
                resp.push_str(&format!("{k}: {v}\r\n"));
            }
            resp.push_str("Connection: close\r\n\r\n");
            resp.push_str(body);
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
        }
        Fault::Hang => {
            // 接続は保ったまま応答しない。テスト側は 300ms で打ち切る。
            thread::sleep(Duration::from_secs(30));
        }
        Fault::Malformed => {
            let _ = s.write_all(b"NOT-HTTP/1.1 200 OK\r\n\x01\x02bad header\r\n\r\n");
            let _ = s.flush();
        }
    }
}

/// 127.0.0.1 で待ち受ける上流モック。Drop で accept スレッドを止める。
struct Mock {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(fault: Fault) -> Mock {
        Mock::start_with_headers(fault, vec![])
    }

    fn start_with_headers(fault: Fault, extra_headers: Vec<(String, String)>) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let seen3 = seen2.clone();
                        let extra = extra_headers.clone();
                        thread::spawn(move || handle_conn(stream, seen3, fault, extra));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Mock {
            port,
            seen,
            stop,
            handle: Some(handle),
        }
    }

    /// 上流が見た要求 (WS ハンドシェイクを除く)。
    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ───────────────────────── denno-view 起動 ─────────────────────────

fn free_port() -> u16 {
    use std::sync::atomic::AtomicU16;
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

    fn get(&self, target: &str) -> Raw {
        request(&self.addr(), "GET", target, &[], b"")
    }

    fn method(&self, method: &str, target: &str) -> Raw {
        request(&self.addr(), method, target, &[], b"")
    }

    fn post_json(&self, target: &str, body: &[u8]) -> Raw {
        request(
            &self.addr(),
            "POST",
            target,
            &[("Content-Type", "application/json")],
            body,
        )
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`GET /` が 200 + HTML を返すまで待つ。
fn start_view(mock: &Mock) -> View {
    start_view_with(mock, &[])
}

fn start_view_with(mock: &Mock, extra_env: &[(&str, &str)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", mock.upstream())
            // 上流の黙り込みは 300ms で打ち切る (テストを短く保つ)。
            .env("VIEW_API_TIMEOUT_MS", "300")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
            // 既定の上限を引くテストがあるので、環境変数は常に明示する。
            .env("VIEW_PROXY_MAX_BODY", "8388608")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("spawn denno-view binary");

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

// ───────────────────────── 監査ヘルパ ─────────────────────────

/// 応答全体 (ヘッダ + 本文) に内部エンドポイントの痕跡が無いこと。
fn assert_no_leak(label: &str, r: &Raw, port: u16) {
    let all = String::from_utf8_lossy(&r.raw).into_owned();
    let needles = [
        format!(":{port}"),
        "127.0.0.1".to_string(),
        "0.0.0.0".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "https://".to_string(),
        "ws://".to_string(),
        "connection refused".to_string(),
        "Connection refused".to_string(),
        "os error".to_string(),
        "panicked at".to_string(),
        "RUST_BACKTRACE".to_string(),
    ];
    for needle in &needles {
        assert!(
            !all.contains(needle.as_str()),
            "{label} が内部情報 {needle:?} を漏らす: {all:?}"
        );
    }
}

/// 厳格 CSP と nosniff。
fn assert_security_headers(label: &str, r: &Raw) {
    let csp = r
        .header("content-security-policy")
        .unwrap_or_else(|| panic!("{label} に CSP が無い"));
    assert!(
        csp.to_ascii_lowercase().contains("default-src 'self'"),
        "{label} の CSP: {csp:?}"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{label} の x-content-type-options"
    );
}

// ───────────────── 1. /api/* のメソッド allowlist ─────────────────

const API_ALLOW: &[&str] = &[
    "GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS",
];

#[test]
fn api_proxy_relays_only_allowlisted_methods() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

    // allowlist の 7 種は上流へ届く (上流は 200 を返す)。
    for method in API_ALLOW {
        let r = v.method(method, "/api/v1/intervene");
        assert_eq!(r.status, 200, "{method} /api/... は中継されるはず");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/json",
            "{method} /api/... の Content-Type"
        );
        if *method == "HEAD" {
            assert!(r.body.is_empty(), "HEAD /api/... に本文がある");
        } else {
            assert_eq!(r.text(), "{\"ok\":true}", "{method} /api/... の本文");
        }
        assert_security_headers(&format!("{method} /api/..."), &r);
    }

    let before = mock.seen().len();
    assert_eq!(before, API_ALLOW.len(), "allowlist の全メソッドが上流に届く");

    // allowlist 外は上流へ 1 バイトも送らず 405。
    for method in ["TRACE", "CONNECT", "FOO", "PROPFIND", "get", "Post"] {
        let r = v.method(method, "/api/v1/intervene");
        assert_eq!(r.status, 405, "{method} /api/... は 405 のはず");
        assert_eq!(
            r.allow(),
            API_ALLOW.to_vec(),
            "{method} /api/... の Allow が固定 allowlist と違う"
        );
        assert!(r.body.is_empty(), "{method} /api/... の 405 に本文");
        assert!(
            !r.content_type().to_ascii_lowercase().starts_with("text/html"),
            "{method} /api/... の 405 を HTML で返している"
        );
        assert_eq!(
            r.header("cache-control"),
            Some("no-store"),
            "{method} /api/... の 405 に no-store が無い"
        );
        // 405 の本文/ヘッダにメソッド名を反射しない (Allow 以外)。
        for (k, val) in &r.headers {
            if k == "allow" {
                continue;
            }
            // task 3161: CSP の script-src にはインライン script の内容から
            // 決まる base64 ハッシュが並ぶ。ハッシュはリクエストと無関係な
            // 定数で、偶然メソッド名の部分列 (例: "GET") を含み得るため、
            // 反射検査の対象からハッシュだけを除く。
            let scanned = strip_csp_hashes(val);
            assert!(
                !scanned
                    .to_ascii_uppercase()
                    .contains(&method.to_ascii_uppercase()),
                "{method} /api/... の {k} にメソッド名が反射している: {val:?}"
            );
        }
        assert_security_headers(&format!("{method} /api/..."), &r);
    }

    let after = mock.seen();
    assert_eq!(
        after.len(),
        before,
        "allowlist 外のメソッドが上流へ届いている: {:?}",
        after[before..]
            .iter()
            .map(|s| s.method.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        after.iter().all(|s| API_ALLOW.contains(&s.method.as_str())),
        "上流が見たメソッドに allowlist 外がある"
    );
}

// ───────────────── 2. /chat のメソッド allowlist ─────────────────

#[test]
fn chat_proxy_accepts_only_get_head_post() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);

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

    let post = v.post_json("/chat", b"{\"messages\":[]}");
    assert_eq!(post.status, 200, "POST /chat は上流へ中継される");
    // /chat は SSE をそのまま流すので応答は chunked のまま届く。
    assert!(
        post.text().contains("{\"ok\":true}"),
        "POST /chat の本文: {:?}",
        post.text()
    );

    let seen = mock.seen();
    assert_eq!(seen.len(), 1, "POST /chat だけが上流へ届く");
    assert_eq!(seen[0].method, "POST");
    assert_eq!(seen[0].target, "/v1/messages", "POST /chat の転送先");

    for method in ["PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT", "FOO"] {
        let r = v.method(method, "/chat");
        assert_eq!(r.status, 405, "{method} /chat は 405 のはず");
        let allow = r.allow();
        for want in ["GET", "HEAD", "POST"] {
            assert!(
                allow.contains(&want.to_string()),
                "{method} /chat の Allow に {want} が無い: {allow:?}"
            );
        }
        assert!(
            !allow.contains(&method.to_string()),
            "{method} /chat の Allow が自分を含む: {allow:?}"
        );
        assert!(r.body.is_empty(), "{method} /chat の 405 に本文");
        assert_security_headers(&format!("{method} /chat"), &r);
    }
    assert_eq!(mock.seen().len(), 1, "405 のメソッドが上流へ届いている");
}

// ───────────────── 3. 要求本文の上限 ─────────────────

#[test]
fn oversized_bodies_are_rejected_before_reaching_upstream() {
    let mock = Mock::start(Fault::Ok);
    // 上限を 1 KiB に縮めて境界を見る。
    let v = start_view_with(&mock, &[("VIEW_PROXY_MAX_BODY", "1024")]);

    // 上限ちょうどは通る。
    let ok = v.post_json("/api/v1/intervene", &vec![b'a'; 1024]);
    assert_eq!(ok.status, 200, "上限ちょうどの本文は通るはず");

    // 上限 +1 は 413 JSON。上流へは届かない。
    let over = v.post_json("/api/v1/intervene", &vec![b'a'; 1025]);
    assert_eq!(over.status, 413, "上限 +1 の /api は 413");
    assert_eq!(
        over.content_type().to_ascii_lowercase(),
        "application/json",
        "413 の Content-Type: {:?}",
        over.content_type()
    );
    let body = over.text();
    assert!(
        body.contains("request body too large") && body.contains("invalid_request_error"),
        "413 の本文が契約と違う: {body:?}"
    );
    assert_eq!(over.header("cache-control"), Some("no-store"), "413 に no-store が無い");
    assert_no_leak("413 /api", &over, mock.port);
    assert_security_headers("413 /api", &over);

    // /chat も同じ上限。
    let chat = v.post_json("/chat", &vec![b'b'; 2048]);
    assert_eq!(chat.status, 413, "上限超の POST /chat は 413");
    assert!(chat.text().contains("request body too large"), "413 /chat の本文");

    // Content-Length の無い chunked でも上限で切る。
    let chunked = request_chunked(&v.addr(), "POST", "/api/v1/intervene", &vec![b'c'; 2048]);
    assert_eq!(chunked.status, 413, "chunked の上限超は 413");
    assert!(chunked.text().contains("request body too large"), "chunked 413 の本文");

    let seen = mock.seen();
    assert_eq!(seen.len(), 1, "上限超の本文が上流へ届いている");
    assert_eq!(seen[0].body_len, 1024, "上流が受けたのは上限ちょうどの 1 件だけ");
}

/// 既定 8 MiB は axum 既定の 2 MiB より大きい。3 MiB のプロンプトが
/// 切り捨てられず上流へそのまま届くことを固定する。
#[test]
fn default_body_limit_allows_three_mib_prompts() {
    let mock = Mock::start(Fault::Ok);
    let v = start_view(&mock);
    let body = vec![b'x'; 3 * 1024 * 1024];
    let r = v.post_json("/api/v1/intervene", &body);
    assert_eq!(r.status, 200, "3 MiB の本文が 413 になった (上限が 2 MiB のまま)");
    let seen = mock.seen();
    assert_eq!(seen.len(), 1, "3 MiB の POST が上流へ届いていない");
    assert_eq!(seen[0].body_len, body.len(), "上流が受けた本文長");
}

// ───────────────── 4. ホップ単位ヘッダ ─────────────────

#[test]
fn hop_by_hop_headers_do_not_cross_the_proxy() {
    // 上流がホップ単位ヘッダを返してくる。
    let mock = Mock::start_with_headers(
        Fault::Ok,
        vec![
            ("Keep-Alive".into(), "timeout=5".into()),
            ("Upgrade".into(), "h2c".into()),
            ("Proxy-Authenticate".into(), "Basic".into()),
            ("Trailer".into(), "X-T".into()),
        ],
    );
    let v = start_view(&mock);

    let r = request(
        &v.addr(),
        "POST",
        "/api/v1/intervene",
        &[
            ("Content-Type", "application/json"),
            // ホップ単位ヘッダ (中継禁止)。
            ("Keep-Alive", "timeout=5"),
            ("TE", "trailers"),
            ("Upgrade", "websocket"),
            ("Trailer", "X-T"),
            ("Proxy-Authorization", "Basic c2VjcmV0"),
            ("Proxy-Connection", "keep-alive"),
            // ブラウザ文脈の秘密 (転送禁止)。
            ("Cookie", "session=SECRET-COOKIE"),
            ("Authorization", "Bearer SECRET-TOKEN"),
            // クライアントの Connection オプション (中継禁止)。
            ("Connection", "X-Client-Hop"),
        ],
        b"{\"x\":1}",
    );
    assert_eq!(r.status, 200, "POST /api/... は中継されるはず");

    // 上流が返したホップ単位ヘッダはクライアントへ返らない。
    for name in [
        "keep-alive",
        "upgrade",
        "proxy-authenticate",
        "trailer",
        "transfer-encoding",
        "proxy-connection",
    ] {
        assert!(
            r.header(name).is_none(),
            "上流の {name} がクライアントへ漏れている: {:?}",
            r.header(name)
        );
    }

    let seen = mock.seen();
    assert_eq!(seen.len(), 1, "上流が見た要求数");
    let s = &seen[0];
    // 要求側のホップ単位ヘッダ / 秘密ヘッダは上流へ渡さない。
    for name in [
        "keep-alive",
        "te",
        "upgrade",
        "trailer",
        "proxy-authorization",
        "proxy-connection",
        "cookie",
        "authorization",
    ] {
        assert!(
            s.header(name).is_none(),
            "クライアントの {name} が上流へ渡っている: {:?}",
            s.header(name)
        );
    }
    // 中継してよい content-type は渡る。
    assert_eq!(
        s.header("content-type"),
        Some("application/json"),
        "content-type が上流へ渡っていない"
    );
    assert_eq!(s.body_len, 7, "本文が上流へ渡っていない");
    // 上流へ渡すヘッダに秘密の値が混ざっていない (Connection 行の値も含めて)。
    for (k, val) in &s.headers {
        assert!(
            !val.contains("SECRET"),
            "上流への {k} に秘密が混ざっている: {val:?}"
        );
    }
    // 上流への Connection はプロキシ自身の接続管理だけで、クライアントの
    // Connection オプション (X-Client-Hop) を持ち越さない。
    if let Some(conn) = s.header("connection") {
        assert!(
            !conn.to_ascii_lowercase().contains("x-client-hop"),
            "クライアントの Connection オプションが上流へ渡っている: {conn:?}"
        );
    }
}

// ───────────────── 5. 上流エラーの秘匿 ─────────────────

#[test]
fn upstream_errors_are_sanitized_and_do_not_echo_request() {
    // 黙り込む上流 → 504。
    let hang = Mock::start(Fault::Hang);
    let v = start_view(&hang);
    let secret_body = b"{\"prompt\":\"SECRET-PROMPT\"}";
    for (label, r) in [
        ("POST /api", v.post_json("/api/v1/intervene", secret_body)),
        ("POST /chat", v.post_json("/chat", secret_body)),
    ] {
        assert_eq!(r.status, 504, "{label} は上流の黙り込みで 504");
        assert_eq!(
            r.content_type().to_ascii_lowercase(),
            "application/json",
            "{label} の 504 Content-Type: {:?}",
            r.content_type()
        );
        let body = r.text();
        assert!(
            body.contains("upstream timeout") && body.contains("api_error"),
            "{label} の 504 本文が契約と違う: {body:?}"
        );
        assert!(!body.contains("SECRET"), "{label} の 504 が本文を反射している");
        assert!(
            !body.to_ascii_uppercase().contains("POST"),
            "{label} の 504 がメソッド名を反射している: {body:?}"
        );
        assert_no_leak(label, &r, hang.port);
        assert_security_headers(label, &r);
    }
    drop(v);

    // 壊れた上流応答 → 502。
    let bad = Mock::start(Fault::Malformed);
    let v = start_view(&bad);
    for (label, r) in [
        ("POST /api", v.post_json("/api/v1/intervene", secret_body)),
        ("POST /chat", v.post_json("/chat", secret_body)),
    ] {
        assert_eq!(r.status, 502, "{label} は壊れた上流応答で 502");
        let body = r.text();
        assert!(
            body.contains("upstream unreachable") && body.contains("api_error"),
            "{label} の 502 本文が契約と違う: {body:?}"
        );
        assert!(!body.contains("SECRET"), "{label} の 502 が本文を反射している");
        assert_no_leak(label, &r, bad.port);
        assert_security_headers(label, &r);
    }
}
