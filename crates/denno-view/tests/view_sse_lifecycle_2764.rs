//! task 2764: denno-view の SSE (`GET /events`) のライフサイクル・
//! keepalive・バックプレッシャ・フレーミング境界を固定する。
//!
//! denno-view はバイナリ crate なので、既存テストと同じく本物のバイナリを
//! 空きポートで起動し、モック上流 WS からフレームを注入する。SSE は生の
//! HTTP/1.1 (chunked) を喋って、status 行・ヘッダ・イベント列をそのまま見る。
//!
//! 見ているもの:
//!   1. 複数クライアント同時接続で `text/event-stream` + `Cache-Control:
//!      no-cache` + `x-accel-buffering: no` が付き、切断後に fd が増えない。
//!   2. 遅い購読者 (読まないクライアント) がいても `/status` `/healthz` が
//!      応答し続け、購読は broadcast の ring で有界 (Gap に lost が出る)。
//!   3. 20 回の connect/disconnect churn 後も fd / スレッドが増えず、
//!      `/status` `/healthz` が応答する。
//!   4. フレーム内の改行・制御文字が data 行でエスケープされ、イベント境界を
//!      spoof できない (1 イベント = event 1 行 + data 1 行)。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message as AxumMessage, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use denno_telemetry::Frame;

type FrameSender = tokio::sync::mpsc::UnboundedSender<Vec<u8>>;

#[derive(Clone)]
struct MockState {
    tx: Arc<Mutex<Option<FrameSender>>>,
}

/// モック上流 WS。接続直後に ServerInfo を 1 枚流して pump の接続を確定させ、
/// 以降はテストが送ったフレームをそのまま流す。
async fn mock_upstream_ws(ws: WebSocketUpgrade, State(st): State<MockState>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
        *st.tx.lock().unwrap() = Some(tx);
        let probe = Frame::ServerInfo {
            model: "mock".into(),
            model_id: "mock-id".into(),
            quant: "Q4_0".into(),
            slots: 1,
            context: 4096,
            layers: 4,
        }
        .encode();
        if socket.send(AxumMessage::Binary(probe)).await.is_err() {
            return;
        }
        loop {
            tokio::select! {
                m = rx.recv() => match m {
                    Some(bin) => {
                        if socket.send(AxumMessage::Binary(bin)).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                },
                m = socket.recv() => match m {
                    Some(Ok(AxumMessage::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    Some(Ok(_)) => {}
                },
            }
        }
    })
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

    fn pid(&self) -> u32 {
        self.child.id()
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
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

fn fd_count(pid: u32) -> usize {
    std::fs::read_dir(format!("/proc/{pid}/fd"))
        .map(|it| it.count())
        .unwrap_or(0)
}

fn thread_count(pid: u32) -> usize {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix("Threads:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("{what}: {timeout:?} 以内に条件を満たさなかった");
}

/// 生の HTTP 応答ヘッド。
struct Head {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Head {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn content_type(&self) -> String {
        self.header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase()
    }
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse_head(raw: &[u8]) -> Option<Head> {
    let split = find_sub(raw, b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status = lines
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Head {
        status,
        headers,
        body,
    })
}

fn try_http_get(addr: &str, path: &str) -> Option<Head> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(10))).ok()?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse_head(&raw)
}

fn http_get(addr: &str, path: &str) -> Head {
    try_http_get(addr, path).unwrap_or_else(|| panic!("GET {path} に失敗した"))
}

/// SSE クライアント (生 HTTP/1.1、chunked をデコードしてイベント境界で切る)。
struct Sse {
    stream: TcpStream,
    /// 未デコードの受信バイト (chunked の chunk header を含む)。
    raw: Vec<u8>,
    /// デコード済み本文。
    decoded: Vec<u8>,
    chunked: bool,
    eof: bool,
}

impl Sse {
    fn connect(addr: &str) -> (Head, Sse) {
        let mut stream = TcpStream::connect(addr).expect("connect /events");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let req =
            format!("GET /events HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n\r\n");
        stream.write_all(req.as_bytes()).expect("write");
        stream.flush().unwrap();

        // ヘッダ終端まで読む。
        let mut buf = Vec::new();
        loop {
            if find_sub(&buf, b"\r\n\r\n").is_some() {
                break;
            }
            let mut tmp = [0u8; 4096];
            let n = stream.read(&mut tmp).expect("read headers");
            assert!(n > 0, "SSE のヘッダ前に接続が閉じた");
            buf.extend_from_slice(&tmp[..n]);
        }
        let split = find_sub(&buf, b"\r\n\r\n").unwrap();
        let head = parse_head(&buf[..split + 4]).expect("parse SSE head");
        let leftover = buf[split + 4..].to_vec();
        let chunked = head
            .header("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let mut sse = Sse {
            stream,
            raw: Vec::new(),
            decoded: Vec::new(),
            chunked,
            eof: false,
        };
        if chunked {
            sse.raw = leftover;
        } else {
            sse.decoded = leftover;
        }
        (head, sse)
    }

    fn read_more(&mut self) {
        let mut tmp = [0u8; 8192];
        match self.stream.read(&mut tmp) {
            Ok(0) => self.eof = true,
            Ok(n) => {
                if self.chunked {
                    self.raw.extend_from_slice(&tmp[..n]);
                } else {
                    self.decoded.extend_from_slice(&tmp[..n]);
                }
            }
            Err(e) => panic!("SSE read error: {e}"),
        }
    }

    /// raw から完成している chunk を decoded へ移す。
    fn decode_chunks(&mut self) {
        if !self.chunked {
            return;
        }
        loop {
            let Some(pos) = find_sub(&self.raw, b"\r\n") else {
                return;
            };
            let line = String::from_utf8_lossy(&self.raw[..pos]).into_owned();
            let size_str = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_str, 16)
                .unwrap_or_else(|_| panic!("不正な chunk size: {line:?}"));
            if size == 0 {
                self.eof = true;
                self.raw.clear();
                return;
            }
            if self.raw.len() < pos + 2 + size + 2 {
                return; // chunk 本体がまだ揃っていない
            }
            let data = self.raw[pos + 2..pos + 2 + size].to_vec();
            self.decoded.extend_from_slice(&data);
            self.raw.drain(..pos + 2 + size + 2);
        }
    }

    /// `\n\n` で終わる 1 ブロック (コメント / event) を返す。
    fn next_block(&mut self) -> String {
        loop {
            if let Some(i) = find_sub(&self.decoded, b"\n\n") {
                let block = String::from_utf8(self.decoded[..i + 2].to_vec())
                    .expect("SSE が valid UTF-8 でない");
                self.decoded.drain(..i + 2);
                return block;
            }
            self.decode_chunks();
            if let Some(i) = find_sub(&self.decoded, b"\n\n") {
                let block = String::from_utf8(self.decoded[..i + 2].to_vec())
                    .expect("SSE が valid UTF-8 でない");
                self.decoded.drain(..i + 2);
                return block;
            }
            assert!(!self.eof, "イベント境界の前に SSE が終了した");
            self.read_more();
        }
    }

    /// コメント (`:` 始まり) と `retry:` 行を飛ばしてイベントだけ返す。
    fn next_event(&mut self) -> String {
        loop {
            let b = self.next_block();
            let trimmed = b.trim_start();
            if trimmed.starts_with(':') || trimmed.starts_with("retry:") {
                continue;
            }
            return b;
        }
    }

    /// 接続直後の `retry: 1000` + `: connected` を消費する。
    fn consume_hello(&mut self) {
        let b = self.next_block();
        assert!(b.contains("retry: 1000"), "hello に retry が無い: {b:?}");
        assert!(
            b.contains(": connected"),
            "hello に connected が無い: {b:?}"
        );
    }
}

/// SSE の data 行を JSON として取り出す (行がちょうど 1 本であることも見る)。
fn event_data(block: &str) -> serde_json::Value {
    let lines: Vec<&str> = block.trim_end_matches('\n').split('\n').collect();
    let data_lines: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| l.starts_with("data:"))
        .collect();
    assert_eq!(
        data_lines.len(),
        1,
        "1 イベントに data 行が {} 本ある: {block:?}",
        data_lines.len()
    );
    let payload = data_lines[0]
        .strip_prefix("data:")
        .unwrap()
        .strip_prefix(' ')
        .unwrap_or_else(|| data_lines[0].strip_prefix("data:").unwrap());
    serde_json::from_str(payload)
        .unwrap_or_else(|e| panic!("data 行が JSON でない: {e}: {payload:?}"))
}

fn event_name(block: &str) -> Option<String> {
    block
        .lines()
        .find_map(|l| l.strip_prefix("event:").map(|v| v.trim().to_string()))
}

/// モック上流 + 本物の denno-view を起動する。
fn start_stack() -> (View, FrameSender) {
    let std_listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
    std_listener.set_nonblocking(true).expect("nonblocking");
    let mock_port = std_listener.local_addr().unwrap().port();
    let state = MockState {
        tx: Arc::new(Mutex::new(None)),
    };
    let router = Router::new()
        .route("/v1/telemetry/ws", get(mock_upstream_ws))
        .with_state(state.clone());
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("mock runtime");
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener).expect("tokio listener");
            let _ = axum::serve(listener, router).await;
        });
    });

    let port = free_port();
    let child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
        .env("VIEW_PORT", port.to_string())
        .env(
            "VIEW_UPSTREAM",
            format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"),
        )
        // keepalive を短くして、無フレームでもイベント境界を観測できるようにする。
        .env("VIEW_SSE_KEEPALIVE_MS", "60")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn denno-view");
    let view = View { child, port };

    let addr = view.addr();
    wait_until("denno-view /healthz", Duration::from_secs(15), || {
        try_http_get(&addr, "/healthz").is_some_and(|r| r.status == 200)
    });
    // pump が上流の ServerInfo を 1 枚受けるまで待つ (= WS 接続確立)。
    wait_until("上流フレーム", Duration::from_secs(15), || {
        try_http_get(&addr, "/status").is_some_and(|r| {
            let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap_or_default();
            v["frames"].as_u64().unwrap_or(0) >= 1
        })
    });
    let sender = loop {
        if let Some(tx) = state.tx.lock().unwrap().clone() {
            break tx;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    (view, sender)
}

fn assert_sse_headers(head: &Head, what: &str) {
    assert_eq!(head.status, 200, "{what}: status");
    assert_eq!(
        head.content_type(),
        "text/event-stream",
        "{what}: Content-Type: {:?}",
        head.header("content-type")
    );
    assert_eq!(
        head.header("cache-control")
            .unwrap_or("")
            .to_ascii_lowercase(),
        "no-cache",
        "{what}: Cache-Control"
    );
    assert_eq!(
        head.header("x-accel-buffering"),
        Some("no"),
        "{what}: x-accel-buffering"
    );
    assert_eq!(
        head.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: X-Content-Type-Options"
    );
    assert!(
        head.header("content-security-policy")
            .is_some_and(|c| !c.trim().is_empty()),
        "{what}: CSP ヘッダが無い"
    );
}

// ---------------------------------------------------------------------------
// 1. 複数クライアント + ヘッダ + 切断後の fd
// ---------------------------------------------------------------------------
#[test]
fn multiple_sse_clients_stream_and_disconnect_without_fd_leak() {
    let (view, tx) = start_stack();
    let addr = view.addr();
    // ベースラインは上流接続とリスナが落ち着いてから。
    std::thread::sleep(Duration::from_millis(150));
    let baseline = fd_count(view.pid());

    let mut clients = Vec::new();
    for i in 0..3 {
        let (head, mut sse) = Sse::connect(&addr);
        assert_sse_headers(&head, &format!("client {i}"));
        sse.consume_hello();
        clients.push(sse);
    }

    // 3 クライアント全員に同じ 3 フレームが届く。
    for i in 0..3u32 {
        tx.send(
            Frame::Token {
                session: 1,
                token: 100 + i,
                pos: i,
            }
            .encode(),
        )
        .expect("send frame");
    }
    for (ci, c) in clients.iter_mut().enumerate() {
        for i in 0..3u32 {
            let block = c.next_event();
            assert_eq!(
                event_name(&block).as_deref(),
                Some("frame"),
                "client {ci}: event 名: {block:?}"
            );
            let v = event_data(&block);
            assert_eq!(
                v["kind"],
                Frame::Token {
                    session: 0,
                    token: 0,
                    pos: 0
                }
                .kind()
            );
            assert_eq!(v["seq"].as_u64(), Some((i + 1) as u64), "client {ci}: seq");
            assert!(
                !block.contains('\r'),
                "client {ci}: 生の CR がイベントに混ざる: {block:?}"
            );
        }
    }

    drop(clients);
    wait_until(
        "SSE 切断後の fd 回収",
        Duration::from_secs(10),
        || fd_count(view.pid()) <= baseline + 2,
    );

    // 切断後もサーバーは正常。
    assert_eq!(http_get(&addr, "/status").status, 200);
    assert_eq!(http_get(&addr, "/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 2. 遅い購読者のバックプレッシャ + 運用エンドポイントの応答性
// ---------------------------------------------------------------------------
#[test]
fn slow_sse_consumer_gets_gap_and_server_stays_responsive() {
    let (view, tx) = start_stack();
    let addr = view.addr();

    let (_, mut slow) = Sse::connect(&addr);
    slow.consume_hello();
    let (_, mut fast) = Sse::connect(&addr);
    fast.consume_hello();

    // 1 枚 ≈ 1 KB の Prefill を 40,000 枚 (≈ 40 MB)。ソケットバッファを
    // 確実に超え、購読が broadcast の ring で Lagged になる。
    const N: usize = 40_000;
    const TOKENS: usize = 512;
    let tokens: Vec<u32> = (0..TOKENS as u32).map(|i| 100 + (i % 50)).collect();
    for i in 0..N as u64 {
        tx.send(
            Frame::Prefill {
                session: 1,
                prompt_tokens: TOKENS as u32,
                ns: i,
                tokens: tokens.clone(),
            }
            .encode(),
        )
        .expect("send flood");
    }

    // 洪水の最中でも /status と /healthz は即応する (SSE で詰まらない)。
    let t = Instant::now();
    let s = http_get(&addr, "/status");
    assert_eq!(s.status, 200, "洪水中の /status");
    assert!(
        t.elapsed() < Duration::from_secs(5),
        "洪水中の /status が {:?} かかった",
        t.elapsed()
    );
    let t = Instant::now();
    let h = http_get(&addr, "/healthz");
    assert_eq!(h.status, 200, "洪水中の /healthz");
    assert!(
        t.elapsed() < Duration::from_secs(5),
        "洪水中の /healthz が {:?} かかった",
        t.elapsed()
    );

    // fast クライアントを読み切る。配達 + Gap の lost = N (黙って落とさない)。
    let mut delivered: u64 = 0;
    let mut lost: u64 = 0;
    while delivered + lost < N as u64 {
        let block = fast.next_event();
        match event_name(&block).as_deref() {
            Some("frame") => delivered += 1,
            Some("gap") => {
                let v = event_data(&block);
                lost += v["lost"].as_u64().expect("gap に lost が無い");
            }
            other => panic!("想定外のイベント: {other:?}: {block:?}"),
        }
    }
    assert_eq!(
        delivered + lost,
        N as u64,
        "配達 + lost が送信数と一致しない"
    );
    assert!(
        lost > 0,
        "遅い購読者が居るのに Gap が出ない = 無界にバッファしている"
    );
    assert!(
        delivered < N as u64 / 2,
        "遅い購読者が {delivered}/{N} 枚も受けた (ring が有界でない疑い)"
    );

    // slow は最後まで読まずに切る。サーバーは応答し続ける。
    drop(slow);
    assert_eq!(http_get(&addr, "/status").status, 200);
    assert_eq!(http_get(&addr, "/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 3. connect/disconnect churn 20 回 + fd / スレッドのリーク
// ---------------------------------------------------------------------------
#[test]
fn rapid_sse_connect_disconnect_churn_leaves_no_fd_or_thread_leak() {
    let (view, _tx) = start_stack();
    let addr = view.addr();
    std::thread::sleep(Duration::from_millis(150));
    let baseline_fd = fd_count(view.pid());
    let baseline_threads = thread_count(view.pid());

    for i in 0..20 {
        let (head, sse) = Sse::connect(&addr);
        assert_sse_headers(&head, &format!("churn {i}"));
        drop(sse);
        // 毎回、運用エンドポイントが詰まっていないことを確認する。
        assert_eq!(http_get(&addr, "/status").status, 200, "churn {i}: /status");
        assert_eq!(
            http_get(&addr, "/healthz").status,
            200,
            "churn {i}: /healthz"
        );
    }

    wait_until("churn 後の fd 回収", Duration::from_secs(10), || {
        fd_count(view.pid()) <= baseline_fd + 2
    });
    wait_until(
        "churn 後のスレッド数",
        Duration::from_secs(10),
        || thread_count(view.pid()) <= baseline_threads + 2,
    );
}

// ---------------------------------------------------------------------------
// 4. 改行・制御文字のエスケープ (境界 spoof 不可)
// ---------------------------------------------------------------------------
#[test]
fn sse_frames_escape_newlines_and_control_characters() {
    let (view, tx) = start_stack();
    let (_, mut sse) = Sse::connect(&view.addr());
    sse.consume_hello();

    // フレーム内に SSE のイベント境界を偽装する文字列を入れる。
    let evil = "evil\r\n\r\nevent: injected\ndata: pwned\u{0}\u{1b}\u{7f}";
    let frame = Frame::ServerInfo {
        model: evil.into(),
        model_id: "id\r\n".into(),
        quant: "Q4_0".into(),
        slots: 1,
        context: 4096,
        layers: 4,
    }
    .encode();
    tx.send(frame).expect("send evil frame");

    let block = sse.next_event();
    assert_eq!(
        event_name(&block).as_deref(),
        Some("frame"),
        "event 名: {block:?}"
    );
    // 生の改行 / CR が data 行に残っていない (境界を spoof できない)。
    assert!(!block.contains('\r'), "生の CR が残る: {block:?}");
    let lines: Vec<&str> = block.trim_end_matches('\n').split('\n').collect();
    let event_lines = lines.iter().filter(|l| l.starts_with("event:")).count();
    let data_lines = lines.iter().filter(|l| l.starts_with("data:")).count();
    assert_eq!(event_lines, 1, "event 行が {} 本: {block:?}", event_lines);
    assert_eq!(data_lines, 1, "data 行が {} 本: {block:?}", data_lines);
    assert!(
        !lines
            .iter()
            .any(|l| l.trim_start().starts_with("event: injected")),
        "注入した event 行が独立行になった: {block:?}"
    );

    let v = event_data(&block);
    assert_eq!(
        v["kind"],
        Frame::ServerInfo {
            model: String::new(),
            model_id: String::new(),
            quant: String::new(),
            slots: 0,
            context: 0,
            layers: 0
        }
        .kind()
    );
    let payload = v["payload"].as_str().expect("payload が文字列でない");
    assert!(
        payload.contains("event: injected"),
        "payload が元の文字列を含まない: {payload:?}"
    );
    // ワイヤ上の data 行 (JSON をデコードする前) にエスケープ列が現れる。
    let data_line = lines
        .iter()
        .find(|l| l.starts_with("data:"))
        .expect("data 行が無い");
    for esc in ["\\u000d", "\\u000a", "\\u0000", "\\u001b", "\\u007f"] {
        assert!(
            data_line.contains(esc),
            "data 行に {esc} が無い: {data_line:?}"
        );
    }

    // 続くフレームは別イベントとして届く (seq が進む)。
    tx.send(
        Frame::Token {
            session: 1,
            token: 7,
            pos: 1,
        }
        .encode(),
    )
    .expect("send second");
    let block2 = sse.next_event();
    let v2 = event_data(&block2);
    assert_eq!(
        v2["kind"],
        Frame::Token {
            session: 0,
            token: 0,
            pos: 0
        }
        .kind()
    );
    assert_eq!(
        v2["seq"].as_u64(),
        Some(v["seq"].as_u64().unwrap() + 1),
        "seq が連続しない"
    );
}

// ---------------------------------------------------------------------------
// 5. 静的監査: SSE はクライアント毎タスクを作らない
// ---------------------------------------------------------------------------
#[test]
fn sse_handler_does_not_spawn_per_client_tasks() {
    let src = include_str!("../src/main.rs");
    let start = src.find("async fn sse_events(").expect("sse_events が無い");
    let rest = &src[start..];
    let end = rest.find("\n/// GET /ws").expect("sse_events の終端が無い");
    let body = &rest[..end];
    assert!(
        !body.contains("tokio::spawn"),
        "SSE ハンドラがクライアント毎タスクを spawn している"
    );
    assert!(
        body.contains("app.bcast.subscribe()"),
        "SSE が broadcast を購読していない"
    );
    assert!(
        body.contains("from_stream"),
        "SSE が本文ストリームを直接返していない"
    );
}
