//! task 4459: denno-view の **プロキシ / SSE / 静的配信の境界監査**。
//!
//! 対象:
//!   1. 静的資産のパストラバーサル (`..` / `%2e%2e` / NUL / バックスラッシュ) が
//!      ディスク上の実体を配らないこと。
//!   2. `/chat` の上流 SSE を 1 バイト境界まで断片化しても下流でバイト一致し、
//!      上流が途中で正常終了 (FIN) したら固定の `event: error` 1 枚で閉じ、
//!      下流クライアントが途中で切れたら上流接続も解放されること (タスク/ソケット
//!      のリーク無し、panic 無し)。
//!   3. 上流の 4xx/5xx / 接続拒否のマッピングと、要求・応答ヘッダのサニタイズ
//!      (Authorization / Cookie / hop-by-hop / Set-Cookie / Location を漏らさない)。
//!   4. 巨大ヘッダ・不正ヘッダ行を受けても落ちず、値を echo しないこと。
//!
//! denno-view はバイナリ crate なので、既存の監査テスト群と同じく本物のバイナリを
//! 127.0.0.1 の ephemeral ポートで起動し、上流はモックで立てる。GPU / 外部
//! ネットワークは使わない。
//!
//! 既存テストとの分担:
//!   - `view_proxy_stream_4279.rs` は断片化 SSE のバイト一致と RST 時のエラー枚数。
//!   - 本ファイルは **トラバーサル全形**、**上流の正常 FIN**、**下流切断時の上流
//!     解放**、**ヘッダの要求/応答両方向サニタイズ**、**巨大/不正ヘッダ** を担当する。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

/// 誰も listen していない (接続拒否になる) ポート。
fn closed_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind closed port");
    let p = l.local_addr().unwrap().port();
    drop(l);
    p
}

/// 起動中の denno-view。Drop で子プロセスを落とす。
struct ViewProc {
    child: std::process::Child,
    port: u16,
}

impl ViewProc {
    fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for ViewProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_view(upstream: &str, extra: &[(&str, &str)]) -> ViewProc {
    let port = free_port();
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_denno-view"));
    cmd.env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", upstream)
        // 上流 WS の再接続を実時間で待たない。
        .env("VIEW_UPSTREAM_RECONNECT_MS", "25")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD")
        .env_remove("VIEW_TRACE_DIR")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let child = cmd.spawn().expect("spawn denno-view");
    let view = ViewProc { child, port };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return view;
        }
        assert!(
            Instant::now() < deadline,
            "denno-view が 30 秒以内に listen しなかった"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// 内部情報 (宛先・作業パス・スタック) を本文/ヘッダに漏らしていないこと。
fn assert_no_internal_leak(label: &str, text: &str, mock_port: u16) {
    for needle in [
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "ws://".to_string(),
        format!(":{mock_port}"),
        "panicked at".to_string(),
        "stack backtrace".to_string(),
        "/work/".to_string(),
        "/home/".to_string(),
        "SECRET".to_string(),
    ] {
        assert!(
            !text.contains(&needle),
            "{label} が内部情報 {needle:?} を漏らす: {text:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント (reqwest は `..` を正規化するので使えない)
// ---------------------------------------------------------------------------

struct RawResponse {
    status: u16,
    headers: String,
    body: Vec<u8>,
}

impl RawResponse {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn header_block_lower(&self) -> String {
        self.headers.to_ascii_lowercase()
    }

    /// 応答ヘッダの名前だけを小文字で返す (status 行は除く)。
    fn header_names(&self) -> Vec<String> {
        self.headers
            .split("\r\n")
            .skip(1)
            .filter_map(|l| l.split_once(':'))
            .map(|(k, _)| k.trim().to_ascii_lowercase())
            .collect()
    }
}

fn parse_response(buf: &[u8]) -> RawResponse {
    let Some(split) = find(buf, b"\r\n\r\n") else {
        return RawResponse {
            status: 0,
            headers: String::new(),
            body: buf.to_vec(),
        };
    };
    let head = String::from_utf8_lossy(&buf[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let status = first
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    RawResponse {
        status,
        headers: head,
        body: buf[split + 4..].to_vec(),
    }
}

/// 生の要求バイト列を送り、Content-Length 分 (または EOF) まで読む。
fn raw_exchange(port: u16, request: &[u8], timeout: Duration) -> RawResponse {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect view");
    s.set_read_timeout(Some(timeout)).ok();
    s.set_write_timeout(Some(timeout)).ok();
    s.write_all(request).expect("write request");
    let _ = s.flush();

    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut want_body: Option<usize> = None;
    loop {
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if want_body.is_none() {
                    if let Some(split) = find(&buf, b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..split]).to_ascii_lowercase();
                        let cl = head
                            .lines()
                            .filter_map(|l| l.split_once(':'))
                            .find(|(k, _)| k.trim() == "content-length")
                            .and_then(|(_, v)| v.trim().parse::<usize>().ok());
                        // Transfer-Encoding: chunked の応答は CL 無しなので EOF まで読む。
                        want_body = cl.map(|n| n + split + 4);
                    }
                }
                if let Some(total) = want_body {
                    if buf.len() >= total {
                        break;
                    }
                }
                if buf.len() > 8 << 20 {
                    break;
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(_) => break,
        }
    }
    parse_response(&buf)
}

fn get(port: u16, target: &str) -> RawResponse {
    let req = format!("GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    raw_exchange(port, req.as_bytes(), Duration::from_secs(5))
}

// ---------------------------------------------------------------------------
// 上流 HTTP モック (スレッド + 生 TCP)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct MockState {
    /// 受けた要求の「要求行 + ヘッダ」を丸ごと記録する。
    seen: Arc<Mutex<Vec<String>>>,
    /// 下流クライアントの切断で上流ソケットが閉じられたか。
    client_gone: Arc<AtomicBool>,
}

impl MockState {
    fn seen_lower(&self) -> String {
        self.seen
            .lock()
            .unwrap()
            .join("\n---\n")
            .to_ascii_lowercase()
    }

    fn client_gone(&self) -> bool {
        self.client_gone.load(Ordering::SeqCst)
    }
}

struct HttpMock {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    state: MockState,
}

impl HttpMock {
    fn start() -> HttpMock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind http mock");
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let state = MockState::default();
        let st2 = state.clone();
        let handle = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(s) = conn {
                    let st = st2.clone();
                    std::thread::spawn(move || handle_http_conn(s, st));
                }
            }
        });
        HttpMock {
            port,
            stop,
            handle: Some(handle),
            state,
        }
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }
}

impl Drop for HttpMock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct MockRequest {
    method: String,
    target: String,
    header_block: String,
    body: Vec<u8>,
}

fn read_http_request(s: &mut TcpStream) -> Option<MockRequest> {
    s.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            let mut lines = head.split("\r\n");
            let first = lines.next()?;
            let mut it = first.split_whitespace();
            let method = it.next()?.to_string();
            let target = it.next()?.to_string();
            let want = lines
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let mut body = buf[pos + 4..].to_vec();
            while body.len() < want {
                let n = s.read(&mut tmp).ok()?;
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&tmp[..n]);
            }
            body.truncate(want);
            return Some(MockRequest {
                method,
                target,
                header_block: head,
                body,
            });
        }
    }
}

fn write_chunk(s: &mut TcpStream, data: &[u8]) -> bool {
    let head = format!("{:x}\r\n", data.len());
    s.write_all(head.as_bytes()).is_ok()
        && s.write_all(data).is_ok()
        && s.write_all(b"\r\n").is_ok()
        && s.flush().is_ok()
}

fn write_sse_head(s: &mut TcpStream) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let _ = s.write_all(head.as_bytes());
    let _ = s.flush();
}

fn write_resp(s: &mut TcpStream, status: &str, extra: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

/// 上流が流す断片化 SSE。1 バイトずつ送っても下流でこのバイト列に戻る。
fn frag_payload() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b":keepalive\r\n\r\n");
    p.extend_from_slice(
        "event: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"日本語テキスト\"}}\r\n\r\n"
            .as_bytes(),
    );
    p.extend_from_slice(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
    p
}

fn handle_http_conn(mut s: TcpStream, st: MockState) {
    let Some(req) = read_http_request(&mut s) else {
        return;
    };
    st.seen
        .lock()
        .unwrap()
        .push(format!("{} {}", req.method, req.header_block));

    // pump_upstream の WS ハンドシェイクは失敗させる (応答せず閉じる)。
    if req.target.starts_with("/v1/telemetry/ws") {
        return;
    }

    let body_text = String::from_utf8_lossy(&req.body).into_owned();

    if req.target == "/v1/messages" {
        if body_text.contains("frag_sse") {
            write_sse_head(&mut s);
            let payload = frag_payload();
            // UTF-8 の途中と CRLF の途中を含む 1 バイト境界で分割する。
            let jp = find(&payload, "日".as_bytes()).expect("日本語の位置");
            let crlf = find(&payload, b"\r\n\r\n").expect("CRLF の位置");
            let mut idx = vec![
                0usize,
                jp + 1,
                jp + 2,
                jp + 3,
                crlf + 1,
                crlf + 2,
                payload.len(),
            ];
            idx.sort_unstable();
            idx.dedup();
            for w in idx.windows(2) {
                if !write_chunk(&mut s, &payload[w[0]..w[1]]) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let _ = s.write_all(b"0\r\n\r\n");
            let _ = s.flush();
            return;
        }
        if body_text.contains("graceful_drop") {
            write_sse_head(&mut s);
            if !write_chunk(
                &mut s,
                b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
            ) {
                return;
            }
            // 次のイベントの途中まで送り、チャンク終端を書かずに FIN で閉じる。
            let _ = write_chunk(
                &mut s,
                b"event: content_block_delta\ndata: {\"type\":\"content_bl",
            );
            drop(s);
            return;
        }
        if body_text.contains("slow_stream") {
            write_sse_head(&mut s);
            if !write_chunk(
                &mut s,
                b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
            ) {
                st.client_gone.store(true, Ordering::SeqCst);
                return;
            }
            // 下流が切れるまで keepalive を流し続け、上流ソケットの EOF / EPIPE を
            // 監視する。ここが閉じないと view 側に接続が残っていることになる。
            s.set_read_timeout(Some(Duration::from_millis(50))).ok();
            let mut tmp = [0u8; 256];
            for _ in 0..200 {
                if !write_chunk(&mut s, b": keepalive\n\n") {
                    st.client_gone.store(true, Ordering::SeqCst);
                    return;
                }
                match s.read(&mut tmp) {
                    Ok(0) => {
                        st.client_gone.store(true, Ordering::SeqCst);
                        return;
                    }
                    Ok(_) => {}
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(_) => {
                        st.client_gone.store(true, Ordering::SeqCst);
                        return;
                    }
                }
            }
            return;
        }
        write_resp(&mut s, "200 OK", "", b"{\"ok\":true}");
        return;
    }

    if req.target.starts_with("/v1/model/") {
        if req.target.contains("missing") {
            write_resp(
                &mut s,
                "404 Not Found",
                "",
                b"{\"error\":{\"message\":\"upstream not found\"}}",
            );
            return;
        }
        if req.target.contains("boom") {
            write_resp(
                &mut s,
                "500 Internal Server Error",
                "",
                b"{\"error\":{\"message\":\"upstream internal error\"}}",
            );
            return;
        }
        // 応答ヘッダに hop-by-hop / 秘匿情報をこれでもかと載せる。
        let extra = "Connection: keep-alive\r\n\
                     Keep-Alive: timeout=5\r\n\
                     Proxy-Authenticate: Basic realm=\"upstream\"\r\n\
                     Upgrade: h2c\r\n\
                     Trailer: X-Checksum\r\n\
                     TE: trailers\r\n\
                     Set-Cookie: sid=SECRET-COOKIE\r\n\
                     X-Upstream-Secret: SECRET-TOKEN\r\n\
                     Server: internal-upstream/1.0\r\n\
                     Location: /admin\r\n";
        write_resp(&mut s, "200 OK", extra, b"{\"ok\":true}");
        return;
    }

    write_resp(&mut s, "404 Not Found", "", b"{}");
}

// ---------------------------------------------------------------------------
// 1. 静的資産のパストラバーサル
// ---------------------------------------------------------------------------

#[test]
fn static_path_traversal_never_serves_files_outside_the_allowlist() {
    let port = closed_port();
    let mut view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        // トレース名の検証経路も有効にする (ディレクトリは実在すればよい)。
        &[("VIEW_TRACE_DIR", env!("CARGO_MANIFEST_DIR"))],
    );
    let vport = view.port;

    // 正規の同梱資産は 200 のまま (サーバーが健全であることの対照)。
    let ok = get(vport, "/vendor/three.module.js");
    assert_eq!(ok.status, 200, "正規の vendor 資産が 200 でない");
    assert!(ok.body.len() > 1000, "vendor 資産の本文が小さすぎる");

    // `..` / `%2e%2e` / 二重エンコード / バックスラッシュ / NUL を混ぜた標的。
    // どれも 200 で実体を返してはいけない。
    let targets = [
        "/../Cargo.toml",
        "/vendor/../../Cargo.toml",
        "/vendor/..%2f..%2fCargo.toml",
        "/vendor/%2e%2e/%2e%2e/Cargo.toml",
        "/vendor/%2e%2e%2fdenno-view%2fCargo.toml",
        "/vendor/addons%5ccontrols%5cOrbitControls.js",
        "/vendor/three.module.js%00.png",
        "/vendor/%00/three.module.js",
        // 不正 UTF-8 のパス断片 (Path<String> のデコードで落ちる)。
        "/vendor/%ff.js",
        "/traces/%ff.jsonl",
        // トレース名の検証 (Path はデコード済みで届く)。
        "/traces/..%2f..%2fetc%2fpasswd.jsonl",
        "/traces/%2e%2e%2fCargo.toml",
        "/traces/..%5cCargo.toml",
    ];
    for t in targets {
        let r = get(vport, t);
        let all = format!("{}\n{}", r.headers, r.text());
        assert_ne!(r.status, 200, "{t} が 200 を返した (トラバーサル成立)");
        assert!(
            r.status == 400 || r.status == 404,
            "{t} の status が 400/404 でない: {}",
            r.status
        );
        // Cargo.toml / passwd の実体や作業パスを返していないこと。
        for needle in [
            "name = \"denno-view\"",
            "root:x:",
            "/work/",
            "/home/",
            "workspace",
        ] {
            assert!(
                !all.contains(needle),
                "{t} の応答がファイル内容 {needle:?} を含む: {all:?}"
            );
        }
    }

    // 生の NUL バイトを要求行に埋め込む。hyper は 400 で拒否し、接続を
    // ハングさせない。
    let raw = b"GET /vendor/three.module.js\x00.png HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let r = raw_exchange(vport, raw, Duration::from_secs(5));
    assert_eq!(
        r.status, 400,
        "生 NUL 入り要求行が 400 でない: {}",
        r.status
    );
    assert!(r.text().len() < 4096, "生 NUL の応答本文が大きすぎる");

    assert!(view.alive(), "トラバーサル要求で denno-view が落ちた");
    // 後続要求は正常に通る。
    let again = get(vport, "/healthz");
    assert_eq!(again.status, 200, "トラバーサル後の /healthz が 200 でない");
}

// ---------------------------------------------------------------------------
// 2. SSE 断片化 / 上流 FIN / 下流切断
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fragmented_sse_is_byte_exact_through_the_proxy() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);

    let resp = reqwest::Client::new()
        .post(format!("{}/chat", view.base()))
        .header("content-type", "application/json")
        .body("{\"frag_sse\":true}")
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .expect("POST /chat");
    assert_eq!(resp.status(), 200);
    let body = resp.bytes().await.expect("body").to_vec();

    assert_eq!(
        body,
        frag_payload(),
        "1 バイト境界まで断片化した SSE が下流でバイト一致しない ({} bytes)",
        body.len()
    );
    assert!(find(&body, b":keepalive\r\n\r\n").is_some());
    assert!(String::from_utf8_lossy(&body).contains("日本語テキスト"));
    assert_no_internal_leak("/chat (frag)", &String::from_utf8_lossy(&body), mock.port);
    assert!(view.alive(), "断片化 SSE で denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_fin_mid_event_yields_one_fixed_error_and_stays_healthy() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let base = view.base();

    let resp = reqwest::Client::new()
        .post(format!("{base}/chat"))
        .header("content-type", "application/json")
        .body("{\"graceful_drop\":true}")
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .expect("POST /chat");
    assert_eq!(resp.status(), 200, "上流 FIN 前のヘッダが 200 でない");
    let body = resp.bytes().await.expect("body").to_vec();
    let text = String::from_utf8_lossy(&body).into_owned();

    assert!(
        text.contains("event: message_start"),
        "FIN 前のイベントが届いていない: {text:?}"
    );
    assert_eq!(
        text.matches("event: error").count(),
        1,
        "エラーフレームが 1 枚でない: {text:?}"
    );
    assert!(
        text.contains("\"message\":\"upstream read error\""),
        "エラー本文が固定文言でない: {text:?}"
    );
    assert_no_internal_leak("/chat (fin)", &text, mock.port);

    assert!(view.alive(), "上流 FIN で denno-view が落ちた");
    let status = reqwest::Client::new()
        .get(format!("{base}/healthz"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .expect("GET /healthz")
        .status();
    assert_eq!(status, 200, "上流 FIN 後の /healthz が 200 でない");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn client_disconnect_mid_stream_releases_the_upstream_connection() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let vport = view.port;

    // 生 TCP で /chat を開き、最初のイベントを受け取ってから黙って切る。
    let mut s = TcpStream::connect(("127.0.0.1", vport)).expect("connect view");
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let body = "{\"slow_stream\":true}";
    let req = format!(
        "POST /chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).expect("write chat request");
    s.flush().ok();

    // 応答ヘッダ + 最初のイベントが届くまで読む。
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(10);
    while find(&buf, b"event: message_start").is_none() {
        assert!(Instant::now() < deadline, "上流の最初のイベントが届かない");
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => break,
        }
    }
    assert!(
        find(&buf, b"event: message_start").is_some(),
        "最初のイベントを受け取れていない: {:?}",
        String::from_utf8_lossy(&buf)
    );

    // 下流を切る。view は SSE 本文ストリームを drop し、上流接続も閉じるはず。
    drop(s);

    let deadline = Instant::now() + Duration::from_secs(8);
    while !mock.state.client_gone() {
        assert!(
            Instant::now() < deadline,
            "下流切断後も view が上流接続を保持している (リーク)"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // サーバー本体は健全。
    assert!(view.alive(), "下流切断で denno-view が落ちた");
    let status = reqwest::Client::new()
        .get(format!("{}/healthz", view.base()))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .expect("GET /healthz")
        .status();
    assert_eq!(status, 200, "下流切断後の /healthz が 200 でない");
}

// ---------------------------------------------------------------------------
// 3. 上流 4xx/5xx / 接続拒否 / ヘッダサニタイズ
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_4xx_5xx_are_mapped_and_response_headers_are_sanitized() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let vport = view.port;

    // 404 / 500 は status と本文をそのまま中継する (UI がモックへ落ちる契約)。
    let r = get(vport, "/api/v1/model/missing");
    assert_eq!(r.status, 404, "上流 404 が中継されない");
    assert_eq!(
        r.text(),
        "{\"error\":{\"message\":\"upstream not found\"}}",
        "上流 404 の本文が変わっている"
    );

    let r = get(vport, "/api/v1/model/boom");
    assert_eq!(r.status, 500, "上流 500 が中継されない");
    assert_eq!(
        r.text(),
        "{\"error\":{\"message\":\"upstream internal error\"}}",
        "上流 500 の本文が変わっている"
    );

    // 上流が hop-by-hop / 秘匿ヘッダを付けても下流へ漏らさない。
    let r = get(vport, "/api/v1/model/shape");
    assert_eq!(r.status, 200, "上流 200 が中継されない");
    assert_eq!(r.text(), "{\"ok\":true}");
    let h = r.header_block_lower();
    let names = r.header_names();
    for banned in [
        "set-cookie",
        "x-upstream-secret",
        "keep-alive",
        "proxy-authenticate",
        "upgrade",
        "trailer",
        "te",
        "server",
        "location",
    ] {
        assert!(
            !names.iter().any(|n| n == banned),
            "応答ヘッダが {banned:?} を漏らす: {names:?}"
        );
    }
    assert!(
        !h.contains("secret") && !r.text().contains("SECRET"),
        "応答に SECRET が漏れている: {h:?}"
    );
    assert_no_internal_leak("/api (headers)", &format!("{h}{}", r.text()), mock.port);

    assert!(view.alive(), "上流ヘッダ中継で denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_credentials_and_hop_headers_are_not_forwarded_upstream() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let vport = view.port;

    let req = "GET /api/v1/model/shape HTTP/1.1\r\n\
               Host: 127.0.0.1\r\n\
               Authorization: Bearer SECRET-AUTH\r\n\
               Cookie: sid=SECRET-COOKIE\r\n\
               X-Api-Key: SECRET-KEY\r\n\
               Proxy-Authorization: Basic SECRET-PROXY\r\n\
               Connection: keep-alive\r\n\
               TE: trailers\r\n\
               X-Forwarded-For: 10.0.0.9\r\n\
               Connection: close\r\n\r\n";
    let r = raw_exchange(vport, req.as_bytes(), Duration::from_secs(5));
    assert_eq!(r.status, 200, "ヘッダ付き /api が 200 でない");

    let seen = mock.state.seen_lower();
    assert!(!seen.is_empty(), "上流が要求を受け取っていない");
    for banned in [
        "authorization",
        "cookie",
        "x-api-key",
        "proxy-authorization",
        "x-forwarded-for",
        "te:",
        "secret",
    ] {
        assert!(
            !seen.contains(banned),
            "上流へ {banned:?} が転送された: {seen:?}"
        );
    }
    assert!(
        seen.contains("host:"),
        "上流要求に Host が無い (reqwest が付けていない): {seen:?}"
    );

    // POST /chat でも content-type 以外の要求ヘッダを渡さない。
    let resp = reqwest::Client::new()
        .post(format!("{}/chat", view.base()))
        .header("content-type", "application/json")
        .header("authorization", "Bearer SECRET-CHAT")
        .header("cookie", "sid=SECRET-CHAT-COOKIE")
        .body("{\"plain\":true}")
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .expect("POST /chat");
    assert_eq!(resp.status(), 200);
    let _ = resp.bytes().await.expect("body");

    let seen = mock.state.seen_lower();
    assert!(
        seen.contains("content-type: application/json"),
        "content-type が転送されていない: {seen:?}"
    );
    assert!(
        !seen.contains("secret-chat"),
        "chat の認証情報が上流へ漏れた"
    );
    assert!(!seen.contains("cookie:"), "chat の Cookie が上流へ漏れた");
    assert!(view.alive(), "ヘッダ監査で denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn connection_refused_is_a_clean_502_without_leak() {
    let port = closed_port();
    let mut view = start_view(&format!("ws://127.0.0.1:{port}/v1/telemetry/ws"), &[]);
    let base = view.base();

    let r = get(view.port, "/api/v1/model/shape");
    assert_eq!(r.status, 502, "接続拒否の /api が 502 でない");
    let v: serde_json::Value = serde_json::from_slice(&r.body).expect("502 JSON");
    assert_eq!(v["error"]["message"], "upstream unreachable");
    assert_no_internal_leak("/api (refused)", &r.text(), port);

    let resp = reqwest::Client::new()
        .post(format!("{base}/chat"))
        .header("content-type", "application/json")
        .body("{\"hello\":true}")
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .expect("POST /chat");
    assert_eq!(resp.status(), 502, "接続拒否の /chat が 502 でない");
    let body = resp.bytes().await.expect("body");
    assert_no_internal_leak("/chat (refused)", &String::from_utf8_lossy(&body), port);

    assert!(view.alive(), "接続拒否で denno-view が落ちた");
}

// ---------------------------------------------------------------------------
// 4. 巨大ヘッダ / 不正ヘッダ行
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_and_malformed_headers_do_not_crash_or_echo() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let vport = view.port;

    // 48 KiB のヘッダ。受理されても上流へは転送せず、値を echo しない。
    let pad = "p".repeat(48 * 1024);
    let req = format!(
        "GET /api/v1/model/shape HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: SECRET-{pad}\r\nConnection: close\r\n\r\n"
    );
    let r = raw_exchange(vport, req.as_bytes(), Duration::from_secs(10));
    assert!(
        r.status == 200 || r.status == 400 || r.status == 431,
        "巨大ヘッダの status が想定外: {}",
        r.status
    );
    let all = format!("{}\n{}", r.headers, r.text());
    assert!(
        !all.contains("SECRET-"),
        "巨大ヘッダの値が echo された ({} bytes)",
        all.len()
    );
    let seen = mock.state.seen_lower();
    assert!(
        !seen.contains("x-pad"),
        "巨大ヘッダが上流へ転送された ({} bytes の記録)",
        seen.len()
    );

    // コロンの無い壊れたヘッダ行は hyper が 400 で拒否する。
    let bad = b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nBrokenHeaderLine\r\n\r\n";
    let r = raw_exchange(vport, bad, Duration::from_secs(5));
    assert!(
        r.status == 400 || r.status == 0,
        "不正ヘッダ行が 400 で拒否されない: {}",
        r.status
    );

    // 不正 UTF-8 のヘッダ値は obs-text (0x80-0xff) として受理され得る。受理する
    // 場合も上流へ転送せず、サーバーが落ちないことを固定する。
    let bad_utf8 = b"GET /api/v1/model/shape HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: \xff\xfe\r\nConnection: close\r\n\r\n";
    let r = raw_exchange(vport, bad_utf8, Duration::from_secs(5));
    assert!(
        r.status == 200 || r.status == 400 || r.status == 0,
        "不正 UTF-8 ヘッダの status が想定外: {}",
        r.status
    );
    assert!(
        !mock.state.seen_lower().contains("x-bad"),
        "不正 UTF-8 ヘッダが上流へ転送された"
    );

    assert!(view.alive(), "巨大/不正ヘッダで denno-view が落ちた");
    let again = get(vport, "/healthz");
    assert_eq!(
        again.status, 200,
        "巨大/不正ヘッダ後の /healthz が 200 でない"
    );
}
