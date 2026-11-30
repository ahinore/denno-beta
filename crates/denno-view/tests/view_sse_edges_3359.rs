//! task 3359: denno-view `GET /events` (SSE) の境界監査。
//!
//! 本物の denno-view バイナリを 127.0.0.1 の空きポートで起動し、生の HTTP/1.1
//! (chunked) で SSE を読む。見ているもの:
//!
//!   1. `VIEW_SSE_KEEPALIVE_MS` の境界値。`0` / `1` / `10` は下限 10 ms に
//!      クランプされ、無フレームでも keepalive が継続的に届く。解析不能 /
//!      負値 (`abc`, 空, `-1`, `10x`, ` 10`) は既定 15000 ms に戻るため、
//!      短い観測窓では keepalive が 1 本も来ない (10 ms に化けていない)。
//!   2. 遅い購読者で broadcast ring が溢れたときの `event: gap` が
//!      `data: {"lost":N}` の妥当な 1 行 JSON で、`lost >= 1`、余計な
//!      キーが無く、その後も frame イベントが継続する (lag からの復帰)。
//!   3. フレーム内の制御文字 (NUL..US, DEL, 非 ASCII, 引用符, バックスラッシュ)
//!      が data 行で `\u00xx` / `\"` / `\\` にエスケープされ、生の CR/LF や
//!      非 ASCII バイトが data 行に現れない (イベント境界を spoof できない)。
//!
//! ネットワークは 127.0.0.1 のループバックのみ。GPU・外部サービスは使わない。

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

// ---------------------------------------------------------------------------
// 子プロセス
// ---------------------------------------------------------------------------

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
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
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 29000 + (std::process::id() % 300) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

fn base_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
    for key in [
        "VIEW_UPSTREAM",
        "VIEW_PORT",
        "VIEW_RECORD",
        "VIEW_REPLAY",
        "VIEW_CAPTURE",
        "VIEW_TRACE_DIR",
        "VIEW_TOKENIZER",
        "VIEW_SSE_KEEPALIVE_MS",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

struct Head {
    status: u16,
}

fn parse_head(raw: &[u8]) -> Option<Head> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status = head
        .split("\r\n")
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(Head { status })
}

fn try_healthz(addr: &str) -> Option<Head> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse_head(&raw)
}

/// 上流を閉じたポート (`ws://127.0.0.1:1/...`) にして起動する。
/// keepalive だけを観測したいテスト用。
fn start_view_no_upstream(keepalive: Option<&str>) -> View {
    let port = free_port();
    let mut cmd = base_cmd();
    cmd.env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", "ws://127.0.0.1:1/v1/telemetry/ws")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(v) = keepalive {
        cmd.env("VIEW_SSE_KEEPALIVE_MS", v);
    }
    let mut child = cmd.spawn().expect("spawn denno-view binary");
    let addr = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            break;
        }
        if try_healthz(&addr).is_some_and(|r| r.status == 200) {
            return View { child, port };
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
    panic!("denno-view did not serve /healthz on 127.0.0.1:{port}");
}

// ---------------------------------------------------------------------------
// モック上流 WS (フレーム注入用)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MockState {
    tx: Arc<Mutex<Option<FrameSender>>>,
}

async fn mock_upstream_ws(ws: WebSocketUpgrade, State(st): State<MockState>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
        *st.tx.lock().unwrap() = Some(tx);
        // pump の接続を確定させるための 1 枚 (購読前なので SSE には流れない)。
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

/// モック上流 + 本物の denno-view。上流の ServerInfo が 1 枚届くまで待つ。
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
    let mut cmd = base_cmd();
    cmd.env("VIEW_PORT", port.to_string())
        .env(
            "VIEW_UPSTREAM",
            format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"),
        )
        .env("VIEW_SSE_KEEPALIVE_MS", "60000")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = cmd.spawn().expect("spawn denno-view binary");
    let view = View { child, port };
    let addr = view.addr();

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if Instant::now() >= deadline {
            panic!("denno-view /healthz が上がらない");
        }
        if try_healthz(&addr).is_some_and(|r| r.status == 200) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // 上流の ServerInfo を pump が受けるまで待つ (frames >= 1)。
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if Instant::now() >= deadline {
            panic!("上流フレームが来ない");
        }
        if let Some(r) = try_status(&addr) {
            if r >= 1 {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let sender = loop {
        if let Some(tx) = state.tx.lock().unwrap().clone() {
            break tx;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    (view, sender)
}

fn try_status(addr: &str) -> Option<u64> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET /status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let v: serde_json::Value = serde_json::from_slice(&raw[split + 4..]).ok()?;
    v["frames"].as_u64()
}

// ---------------------------------------------------------------------------
// SSE クライアント (chunked デコード + ブロック切り出し)
// ---------------------------------------------------------------------------

struct Sse {
    stream: TcpStream,
    raw: Vec<u8>,
    decoded: Vec<u8>,
    chunked: bool,
    eof: bool,
}

impl Sse {
    fn connect(addr: &str) -> Sse {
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

        let mut buf = Vec::new();
        loop {
            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
            let mut tmp = [0u8; 4096];
            let n = stream.read(&mut tmp).expect("read headers");
            assert!(n > 0, "SSE のヘッダ前に接続が閉じた");
            buf.extend_from_slice(&tmp[..n]);
        }
        let split = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&buf[..split]).into_owned();
        let chunked = head
            .lines()
            .filter_map(|l| l.split_once(':'))
            .any(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            });
        let mut sse = Sse {
            stream,
            raw: Vec::new(),
            decoded: Vec::new(),
            chunked,
            eof: false,
        };
        let leftover = buf[split + 4..].to_vec();
        if chunked {
            sse.raw = leftover;
        } else {
            sse.decoded = leftover;
        }
        sse
    }

    fn read_more(&mut self, timeout: Duration) -> bool {
        self.stream
            .set_read_timeout(Some(timeout.max(Duration::from_millis(1))))
            .unwrap();
        let mut tmp = [0u8; 8192];
        match self.stream.read(&mut tmp) {
            Ok(0) => {
                self.eof = true;
                false
            }
            Ok(n) => {
                if self.chunked {
                    self.raw.extend_from_slice(&tmp[..n]);
                } else {
                    self.decoded.extend_from_slice(&tmp[..n]);
                }
                true
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                false
            }
            Err(e) => panic!("SSE read error: {e}"),
        }
    }

    fn decode_chunks(&mut self) {
        if !self.chunked {
            return;
        }
        loop {
            let Some(pos) = self.raw.windows(2).position(|w| w == b"\r\n") else {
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
                return;
            }
            let data = self.raw[pos + 2..pos + 2 + size].to_vec();
            self.decoded.extend_from_slice(&data);
            self.raw.drain(..pos + 2 + size + 2);
        }
    }

    /// 完成している 1 ブロック (`\n\n` 終端) を取り出す。
    fn take_block(&mut self) -> Option<String> {
        self.decode_chunks();
        let i = self.decoded.windows(2).position(|w| w == b"\n\n")?;
        let block =
            String::from_utf8(self.decoded[..i + 2].to_vec()).expect("SSE が valid UTF-8 でない");
        self.decoded.drain(..i + 2);
        Some(block)
    }

    fn next_block(&mut self) -> String {
        loop {
            if let Some(b) = self.take_block() {
                return b;
            }
            assert!(!self.eof, "イベント境界の前に SSE が終了した");
            assert!(
                self.read_more(Duration::from_secs(30)),
                "SSE が 30 秒沈黙した"
            );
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

    /// `window` の間、届いたブロックをすべて集める (無ければ打ち切る)。
    fn blocks_for(&mut self, window: Duration) -> Vec<String> {
        let deadline = Instant::now() + window;
        let mut out = Vec::new();
        loop {
            while let Some(b) = self.take_block() {
                out.push(b);
            }
            let now = Instant::now();
            if now >= deadline || self.eof {
                break;
            }
            self.read_more(deadline - now);
        }
        out
    }
}

fn is_keepalive(block: &str) -> bool {
    block.trim_start().starts_with(": keepalive")
}

fn event_name(block: &str) -> Option<String> {
    block
        .lines()
        .find_map(|l| l.strip_prefix("event:").map(|v| v.trim().to_string()))
}

/// data 行 (ちょうど 1 本) を JSON として返す。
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
    let payload = data_lines[0].strip_prefix("data:").unwrap();
    let payload = payload.strip_prefix(' ').unwrap_or(payload);
    serde_json::from_str(payload)
        .unwrap_or_else(|e| panic!("data 行が JSON でない: {e}: {payload:?}"))
}

/// 本体のエスケープ規則 (main.rs の `sse_escape_payload` と同じ) は
/// ワイヤ上の data 行を組み立てるのに使う。
fn escape_payload(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. VIEW_SSE_KEEPALIVE_MS の境界値
// ---------------------------------------------------------------------------

#[test]
fn keepalive_floor_clamps_zero_and_tiny_intervals() {
    for value in ["0", "1", "10"] {
        let view = start_view_no_upstream(Some(value));
        let mut sse = Sse::connect(&view.addr());
        sse.consume_hello();

        // task 3579: 下限 10 ms のクランプは 400 ms の窓でも十分観測できる
        // (期待 ~40 本 / 判定は >= 3 本)。既定 15000 ms との区別も保てる。
        let blocks = sse.blocks_for(Duration::from_millis(400));
        let keepalives = blocks.iter().filter(|b| is_keepalive(b)).count();
        // 下限 10 ms なら 400 ms でおよそ 40 本。0 ms のままなら無制限に
        // 近い本数になるので上限で下限クランプを検出する。
        assert!(
            keepalives >= 3,
            "VIEW_SSE_KEEPALIVE_MS={value}: keepalive が {keepalives} 本しか来ない \
             (下限 10 ms が効いていない / 既定 15000 に化けた)"
        );
        assert!(
            keepalives <= 600,
            "VIEW_SSE_KEEPALIVE_MS={value}: keepalive が {keepalives} 本 = 下限 10 ms \
             を下回る間隔で回っている疑い"
        );
        // keepalive は data を持たないコメント 1 行。
        for b in blocks.iter().filter(|b| is_keepalive(b)) {
            assert_eq!(b, ": keepalive\n\n", "keepalive の形が違う: {b:?}");
        }
    }
}

#[test]
fn invalid_keepalive_falls_back_to_default_interval() {
    for value in ["abc", "", "-1", "10x", " 10"] {
        let view = start_view_no_upstream(Some(value));
        let mut sse = Sse::connect(&view.addr());
        sse.consume_hello();

        // 既定 15000 ms なら 200 ms の窓では 1 本も来ない (task 3579: 窓は
        // 「下限 10 ms より十分長く、既定 15000 ms より十分短い」で足りる)。
        let blocks = sse.blocks_for(Duration::from_millis(200));
        let keepalives = blocks.iter().filter(|b| is_keepalive(b)).count();
        assert_eq!(
            keepalives, 0,
            "VIEW_SSE_KEEPALIVE_MS={value:?}: 不正値が既定 15000 ms に戻らず \
             {keepalives} 本の keepalive が来た (10 ms に化けている)"
        );
        assert!(
            blocks.is_empty(),
            "VIEW_SSE_KEEPALIVE_MS={value:?}: 想定外のブロック: {blocks:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. broadcast lag -> event: gap の JSON 妥当性と復帰
// ---------------------------------------------------------------------------

#[test]
fn lag_gap_event_is_valid_json_and_stream_recovers() {
    let (view, tx) = start_stack();
    let mut sse = Sse::connect(&view.addr());
    sse.consume_hello();

    // 1 枚 ≈ 1 KB の Prefill を 6000 枚 (≈ 6 MB)。購読側は読まないので
    // broadcast ring (1024) が溢れ、RecvError::Lagged になる。
    const N: usize = 6000;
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

    // gap が出るまで読む (配達済みの frame が先に何本か来る)。
    let mut frames = 0u64;
    let mut gap: Option<serde_json::Value> = None;
    let mut last_seq = 0u64;
    for _ in 0..4000 {
        let block = sse.next_block();
        match event_name(&block).as_deref() {
            Some("frame") => {
                let v = event_data(&block);
                let seq = v["seq"].as_u64().expect("frame.seq が数値でない");
                assert!(
                    seq > last_seq,
                    "frame.seq が単調増加でない: {seq} <= {last_seq}"
                );
                last_seq = seq;
                assert!(v["len"].as_u64().is_some(), "frame.len が数値でない: {v}");
                frames += 1;
            }
            Some("gap") => {
                gap = Some(event_data(&block));
                break;
            }
            other => panic!("想定外のイベント: {other:?}: {block:?}"),
        }
    }
    let gap = gap.expect("遅い購読者なのに event: gap が来ない (無界にバッファしている)");
    assert!(frames > 0, "gap の前に frame が 1 本も来ない");

    // gap の data は `{"lost":N}` だけの妥当な JSON。
    let obj = gap.as_object().expect("gap の data が object でない");
    assert_eq!(
        obj.keys().collect::<Vec<_>>(),
        vec!["lost"],
        "gap のキー集合が変わった: {gap}"
    );
    let lost = obj["lost"].as_u64().expect("gap.lost が数値でない");
    assert!(lost >= 1, "gap.lost が 0 以下: {lost}");

    // 復帰: gap の後も frame イベントが続き、seq は進み続ける。
    let mut after = 0u64;
    for _ in 0..4000 {
        if after >= 3 {
            break;
        }
        let block = sse.next_block();
        if event_name(&block).as_deref() == Some("frame") {
            let v = event_data(&block);
            let seq = v["seq"].as_u64().expect("frame.seq が数値でない");
            assert!(
                seq > last_seq,
                "gap 後の seq が単調でない: {seq} <= {last_seq}"
            );
            last_seq = seq;
            after += 1;
        }
    }
    assert_eq!(
        after, 3,
        "gap の後に frame が継続しない (lag から復帰していない)"
    );
}

// ---------------------------------------------------------------------------
// 3. 制御文字のエスケープ
// ---------------------------------------------------------------------------

#[test]
fn control_characters_are_escaped_in_single_data_line() {
    let (view, tx) = start_stack();
    let mut sse = Sse::connect(&view.addr());
    sse.consume_hello();

    // C0 制御文字 + DEL + 非 ASCII + 引用符 + バックスラッシュ + 境界偽装文字列。
    let mut evil = String::new();
    for b in 0u8..=0x1f {
        evil.push(b as char);
    }
    evil.push('\u{7f}');
    evil.push('"');
    evil.push('\\');
    evil.push('\u{00ff}');
    evil.push('\u{4e00}');
    evil.push_str("\r\n\r\nevent: injected\ndata: pwned");

    let frame = Frame::ServerInfo {
        model: evil.clone(),
        model_id: "id\r\n".into(),
        quant: "Q4_0".into(),
        slots: 1,
        context: 4096,
        layers: 4,
    }
    .encode();
    tx.send(frame.clone()).expect("send evil frame");

    let block = sse.next_block();
    assert_eq!(
        event_name(&block).as_deref(),
        Some("frame"),
        "event 名: {block:?}"
    );
    assert!(!block.contains('\r'), "生の CR が残る: {block:?}");

    let lines: Vec<&str> = block.trim_end_matches('\n').split('\n').collect();
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("event:")).count(),
        1,
        "event 行が複数: {block:?}"
    );
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("data:")).count(),
        1,
        "data 行が複数: {block:?}"
    );
    assert!(
        !lines
            .iter()
            .any(|l| l.trim_start().starts_with("event: injected")),
        "注入した event 行が独立行になった: {block:?}"
    );

    let data_line = lines
        .iter()
        .find(|l| l.starts_with("data:"))
        .expect("data 行が無い");
    // ワイヤ上の data 行は ASCII 印刷可能文字だけ (生の制御文字/非 ASCII 無し)。
    assert!(
        data_line.chars().all(|c| (' '..='~').contains(&c)),
        "data 行に非 ASCII / 制御文字が残る: {data_line:?}"
    );
    for esc in [
        "\\u0000", "\\u000a", "\\u000d", "\\u001b", "\\u007f", "\\u00c3",
    ] {
        assert!(
            data_line.contains(esc),
            "data 行に {esc} が無い: {data_line:?}"
        );
    }
    // ワイヤ上の payload は本体のエスケープ規則そのもの。
    let wire_payload = format!("\"payload\":\"{}\"", escape_payload(&frame));
    assert!(
        data_line.contains(&wire_payload),
        "ワイヤ上の payload がエスケープ規則と一致しない: {data_line:?}"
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
    assert_eq!(
        v["len"].as_u64(),
        Some(frame.len() as u64),
        "len が実バイト数と違う"
    );
    // JSON デコード後は「バイト列を latin-1 として読んだ文字列」に戻る
    // (エスケープは 1 バイト = 1 コードポイント)。
    let expected: String = frame.iter().map(|&b| b as char).collect();
    assert_eq!(
        v["payload"].as_str(),
        Some(expected.as_str()),
        "payload がフレームのバイト列と一致しない"
    );

    // 続くフレームは別イベントとして届き、seq が進む。
    tx.send(
        Frame::Token {
            session: 1,
            token: 7,
            pos: 1,
        }
        .encode(),
    )
    .expect("send second");
    let block2 = sse.next_block();
    let v2 = event_data(&block2);
    assert_eq!(
        v2["seq"].as_u64(),
        Some(v["seq"].as_u64().unwrap() + 1),
        "seq が連続しない"
    );
}
