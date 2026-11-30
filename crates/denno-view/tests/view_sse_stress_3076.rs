//! task 3076: denno-view の SSE (`GET /events`) を、複数の遅い/速い購読者の
//! 同時接続・gap カウンタの厳密な単調性・keepalive のタイミング境界・ヘッダの
//! 衛生・バースト中の切断という観点で固定する。
//!
//! denno-view はバイナリ crate なので、既存テスト (view_sse_lifecycle_2764) と
//! 同じく本物のバイナリを空きポートで起動し、モック上流 WS からフレームを注入
//! する。SSE は生の HTTP/1.1 (chunked) を喋って、status 行・ヘッダ・イベント列を
//! そのまま見る。127.0.0.1 だけで完結する。
//!
//! 見ているもの:
//!   1. 速い購読者 (常時 read) と遅い購読者 (read しない) を同時接続し、同じ
//!      バーストを流す。各購読者で `配達数 + gap の lost 合計 = 送信数` が厳密に
//!      成り立ち、配達フレームの seq が 1..=配達数 で連続する。遅い購読者は
//!      有界 ring の分だけしか配達されない (無界バッファでない)。
//!   2. 持続的に遅れる購読者で gap が複数回出て、lost が毎回 1 以上・累積が
//!      厳密に単調増加し、最終的に 配達数 + 累積 lost = 送信数 になる。
//!   3. 無フレーム時の keepalive コメントが設定間隔の上下限に収まり、フレーム
//!      形式 (`: keepalive\n\n`) が崩れない。
//!   4. SSE 応答ヘッダが衛生的 (必須ヘッダ・chunked・content-length 無し・
//!      ヘッダ名の重複無し・内部パス/LAN IP を漏らさない)。
//!   5. バーストの最中に購読者を切断しても、残りの購読者の会計が狂わず、fd が
//!      回収され、運用エンドポイントが応答し続ける。

use std::collections::HashSet;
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
                }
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
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000 + (std::process::id() % 400) as u16 * 16;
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

fn fd_count(pid: u32) -> usize {
    std::fs::read_dir(format!("/proc/{pid}/fd"))
        .map(|it| it.count())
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
    /// 受信順のまま (重複検出用に名前は小文字化しない)。
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Head {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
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
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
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
                return;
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
        // keepalive を短くして、無フレームでも境界を決定的に観測できるようにする。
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

/// 1 フレーム ≈ 1 KB の Prefill を `count` 枚送る。`base_ns` から連番。
fn flood_prefill(tx: &FrameSender, base_ns: u64, count: usize) {
    const TOKENS: usize = 512;
    let tokens: Vec<u32> = (0..TOKENS as u32).map(|i| 100 + (i % 50)).collect();
    for i in 0..count as u64 {
        tx.send(
            Frame::Prefill {
                session: 1,
                prompt_tokens: TOKENS as u32,
                ns: base_ns + i,
                tokens: tokens.clone(),
            }
            .encode(),
        )
        .expect("send flood");
    }
}

/// 1 購読者の会計。`配達数 + lost 合計 = 送信数` を厳密に見るための材料。
#[derive(Default, Debug)]
struct Stats {
    delivered: u64,
    lost: u64,
    /// 配達フレームの seq (受信順)。
    seqs: Vec<u64>,
    /// gap イベントの lost (受信順)。
    gap_lost: Vec<u64>,
}

impl Stats {
    fn total(&self) -> u64 {
        self.delivered + self.lost
    }

    /// 配達フレームの seq が 1..=delivered で連続していること。
    fn assert_seq_contiguous(&self, what: &str) {
        assert_eq!(
            self.seqs.len() as u64,
            self.delivered,
            "{what}: seq 数と配達数が違う"
        );
        for (i, &s) in self.seqs.iter().enumerate() {
            assert_eq!(
                s,
                (i + 1) as u64,
                "{what}: seq が連続しない (index {i}, seq {s})"
            );
        }
    }

    /// gap の lost が毎回 1 以上で、累積が厳密に単調増加すること。
    fn assert_gap_monotonic(&self, what: &str) {
        let mut cum = 0u64;
        for (i, &l) in self.gap_lost.iter().enumerate() {
            assert!(l >= 1, "{what}: gap[{i}] の lost が 0 以下 ({l})");
            cum += l;
            if i > 0 {
                assert!(
                    cum > self.gap_lost[..i].iter().sum::<u64>(),
                    "{what}: gap 累積が単調増加しない (index {i})"
                );
            }
        }
        assert_eq!(
            cum, self.lost,
            "{what}: gap lost の合計と lost 合計が違う"
        );
    }
}

/// ブロックを 1 つ読み、Stats に記録する。
fn absorb_block(st: &mut Stats, block: &str, what: &str) {
    match event_name(block).as_deref() {
        Some("frame") => {
            let v = event_data(block);
            let seq = v["seq"].as_u64().unwrap_or_else(|| {
                panic!("{what}: frame に seq が無い: {block:?}")
            });
            st.delivered += 1;
            st.seqs.push(seq);
        }
        Some("gap") => {
            let v = event_data(block);
            let lost = v["lost"]
                .as_u64()
                .unwrap_or_else(|| panic!("{what}: gap に lost が無い: {block:?}"));
            st.lost += lost;
            st.gap_lost.push(lost);
        }
        other => panic!("{what}: 想定外のイベント {other:?}: {block:?}"),
    }
}

/// `total` に達するまで読み切る。
fn drain_to(mut sse: Sse, total: u64, what: &str) -> Stats {
    let mut st = Stats::default();
    while st.total() < total {
        let block = sse.next_event();
        absorb_block(&mut st, &block, what);
    }
    st
}

// ---------------------------------------------------------------------------
// 1. 速い購読者と遅い購読者の同時接続 + 厳密な会計
// ---------------------------------------------------------------------------
#[test]
fn multiple_slow_and_fast_clients_concurrent_exact_accounting() {
    let (view, tx) = start_stack();
    let addr = view.addr();
    std::thread::sleep(Duration::from_millis(150));
    let baseline_fd = fd_count(view.pid());

    const N: usize = 30_000;

    // 速い購読者 2 本: 接続して hello を消費し、別スレッドで流れを読み切る。
    let mut fast_handles = Vec::new();
    for i in 0..2 {
        let (head, mut sse) = Sse::connect(&addr);
        assert_eq!(head.status, 200, "fast {i}: status");
        sse.consume_hello();
        let handle = std::thread::spawn(move || drain_to(sse, N as u64, "fast"));
        fast_handles.push(handle);
    }

    // 遅い購読者 2 本: hello だけ消費し、バースト中は一切 read しない。
    let mut slow_clients = Vec::new();
    for i in 0..2 {
        let (head, mut sse) = Sse::connect(&addr);
        assert_eq!(head.status, 200, "slow {i}: status");
        sse.consume_hello();
        slow_clients.push(sse);
    }

    // 速い購読者が read で待ちに入るのを少し待ってから流す。
    std::thread::sleep(Duration::from_millis(50));
    flood_prefill(&tx, 0, N);

    // 速い購読者は読み切る。会計は厳密。
    let mut fast_stats = Vec::new();
    for (i, h) in fast_handles.into_iter().enumerate() {
        let st = h.join().expect("fast reader thread panicked");
        assert_eq!(
            st.total(),
            N as u64,
            "fast {i}: 配達+lost が送信数と一致しない (delivered={}, lost={})",
            st.delivered,
            st.lost
        );
        st.assert_seq_contiguous(&format!("fast {i}"));
        st.assert_gap_monotonic(&format!("fast {i}"));
        fast_stats.push(st);
    }

    // 遅い購読者を今から読み切る。バースト中 read しなかったので、最初に大きな
    // gap が出て、配達は ring の分だけに有界化されているはず。
    let mut slow_stats = Vec::new();
    for (i, mut sse) in slow_clients.into_iter().enumerate() {
        let mut st = Stats::default();
        while st.total() < N as u64 {
            let block = sse.next_event();
            absorb_block(&mut st, &block, &format!("slow {i}"));
        }
        assert_eq!(
            st.total(),
            N as u64,
            "slow {i}: 配達+lost が送信数と一致しない (delivered={}, lost={})",
            st.delivered,
            st.lost
        );
        st.assert_seq_contiguous(&format!("slow {i}"));
        st.assert_gap_monotonic(&format!("slow {i}"));
        assert!(
            !st.gap_lost.is_empty(),
            "slow {i}: バースト中 read しないのに gap が無い (無界バッファの疑い)"
        );
        assert!(
            st.delivered < N as u64 / 2,
            "slow {i}: 遅い購読者が {} 枚も受けた (ring が有界でない疑い)",
            st.delivered
        );
        assert!(
            st.lost > N as u64 / 2,
            "slow {i}: 遅い購読者の lost が {} 枚しかない",
            st.lost
        );
        slow_stats.push(st);
        drop(sse);
    }

    // 速い購読者は、同時接続した遅い購読者より厳密に多く配達されている
    // (購読者どうしは独立で、遅い側に引きずられない)。読み手は 1 フレーム毎に
    // JSON を parse するので絶対値は環境依存。同 run 内の相対比較で見る。
    let fast_min = fast_stats.iter().map(|s| s.delivered).min().unwrap();
    let slow_max = slow_stats.iter().map(|s| s.delivered).max().unwrap();
    assert!(
        fast_min > slow_max,
        "速い購読者の最小配達 {fast_min} が遅い購読者の最大配達 {slow_max} 以下"
    );
    assert!(
        fast_min > N as u64 / 8,
        "速い購読者の配達が {fast_min} 枚しかない (read しているのに starve している)"
    );

    wait_until("SSE 切断後の fd 回収", Duration::from_secs(10), || {
        fd_count(view.pid()) <= baseline_fd + 2
    });
    assert_eq!(http_get(&addr, "/status").status, 200);
    assert_eq!(http_get(&addr, "/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 2. 持続的に遅れる購読者: gap が複数回・累積が厳密に単調
// ---------------------------------------------------------------------------
#[test]
fn gap_counter_exact_and_monotonic_under_sustained_lag() {
    let (view, tx) = start_stack();
    let addr = view.addr();

    let (_, mut sse) = Sse::connect(&addr);
    sse.consume_hello();

    // 購読者はバースト中ほぼ読まない (1 ラウンド 1 ブロックだけ)。各ラウンドで
    // pump が batch 枚を broadcast へ流し込むのを `/status` の frames で確認して
    // から 1 ブロック読む。batch > ring(1024) + 送信バッファ なので、購読者は必ず
    // 遅れて gap が出る。これを繰り返すと gap が複数回出る。
    const BATCH: usize = 16_000;
    const ROUNDS: usize = 3;
    let total = (BATCH * ROUNDS) as u64;

    let pump_frames = |addr: &str| -> u64 {
        let r = http_get(addr, "/status");
        let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap_or_default();
        v["frames"].as_u64().unwrap_or(0)
    };
    let baseline = pump_frames(&addr);

    let mut st = Stats::default();
    for r in 0..ROUNDS {
        flood_prefill(&tx, (r * BATCH) as u64, BATCH);
        // pump がこのバッチを全部受けて broadcast へ流すまで待つ。
        let want = baseline + ((r + 1) * BATCH) as u64;
        wait_until(
            "pump が batch を broadcast へ流す",
            Duration::from_secs(30),
            || pump_frames(&addr) >= want,
        );
        // 送信バッファに溜まった配達済みフレームを読み切り、このラウンドの gap を
        // 1 回観測するまで読む (バッファの分だけ frame が先に出る)。
        let lost_before = st.lost;
        let mut guard = 0u32;
        while st.lost == lost_before {
            let block = sse.next_event();
            absorb_block(&mut st, &block, "sustained");
            guard += 1;
            assert!(guard < 200_000, "gap が来ないまま読み続けた (round {r})");
        }
    }

    // 残りを読み切る。
    while st.total() < total {
        let block = sse.next_event();
        absorb_block(&mut st, &block, "sustained");
    }

    assert_eq!(
        st.total(),
        total,
        "配達+lost が送信数と一致しない (delivered={}, lost={})",
        st.delivered,
        st.lost
    );
    st.assert_seq_contiguous("sustained");
    st.assert_gap_monotonic("sustained");
    assert!(
        st.gap_lost.len() >= 2,
        "持続的に遅れているのに gap が {} 回しか出ていない: {:?}",
        st.gap_lost.len(),
        st.gap_lost
    );
    assert!(st.lost > 0, "gap の lost 合計が 0");

    drop(sse);
    assert_eq!(http_get(&addr, "/status").status, 200);
}

// ---------------------------------------------------------------------------
// 3. keepalive のタイミング境界とフレーム形式
// ---------------------------------------------------------------------------
#[test]
fn keepalive_timing_within_bounds_and_framing() {
    let (view, _tx) = start_stack();
    let addr = view.addr();

    // 環境変数で 60 ms に設定済み。tokio の timeout は早くは発火しないので、
    // 各 keepalive は [k*下限, k*上限] の範囲で届くはず。
    //
    // 基準は接続前の 1 点 (`t0`) だけにする。読むたびに `prev` をリセットして
    // 差分を取ると、ホストが混んでクライアントのスレッドが止まった間に 2 枚が
    // ソケットに溜まり、次の `next_block()` が即座に返って「間隔 17 ms」に
    // 見える (サーバの周期は正しい)。接続からの経過時間で見れば、遅れは
    // 経過を増やす方向にしか効かないので、下限も上限も host の速さに依らない。
    const LOWER: Duration = Duration::from_millis(40);
    const UPPER: Duration = Duration::from_millis(1_500);
    let t0 = Instant::now();
    let (_, mut sse) = Sse::connect(&addr);
    sse.consume_hello();

    let mut intervals = Vec::new();
    for i in 0..5 {
        let block = sse.next_block();
        let since_connect = t0.elapsed();
        let nth = i as u32 + 1;
        assert!(
            block.trim_end() == ": keepalive",
            "keepalive[{i}] の形式が崩れている: {block:?}"
        );
        assert_eq!(
            block, ": keepalive\n\n",
            "keepalive[{i}] のフレームがちょうど `: keepalive\\n\\n` でない: {block:?}"
        );
        assert!(
            since_connect >= LOWER * nth,
            "keepalive[{i}] が早すぎる: 接続から {since_connect:?} (< {:?})",
            LOWER * nth
        );
        assert!(
            since_connect <= UPPER * nth,
            "keepalive[{i}] が遅すぎる: 接続から {since_connect:?} (> {:?})",
            UPPER * nth
        );
        intervals.push(since_connect);
    }

    // 無フレームのクライアントは frame を 1 枚も受けない (keepalive のみ)。
    // ここまでの block はすべてコメントだった = イベントは出ていない。
    assert!(
        intervals.windows(2).all(|w| w[1] > w[0]),
        "keepalive の到着が単調でない: {intervals:?}"
    );

    drop(sse);
    assert_eq!(http_get(&addr, "/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 4. SSE 応答ヘッダの衛生
// ---------------------------------------------------------------------------
#[test]
fn sse_headers_are_hygienic_and_streaming() {
    let (view, _tx) = start_stack();
    let addr = view.addr();

    let (head, sse) = Sse::connect(&addr);
    assert_eq!(head.status, 200, "status");

    // 必須ヘッダ。
    assert_eq!(head.content_type(), "text/event-stream", "Content-Type");
    assert_eq!(
        head.header("cache-control").unwrap_or("").to_ascii_lowercase(),
        "no-cache",
        "Cache-Control"
    );
    assert_eq!(head.header("x-accel-buffering"), Some("no"), "x-accel-buffering");
    assert_eq!(
        head.header("connection").unwrap_or("").to_ascii_lowercase(),
        "keep-alive",
        "Connection"
    );
    assert_eq!(
        head.header("x-content-type-options"),
        Some("nosniff"),
        "X-Content-Type-Options"
    );
    let csp = head.header("content-security-policy").unwrap_or("");
    assert!(
        csp.contains("default-src 'self'") && csp.contains("frame-ancestors 'none'"),
        "CSP が期待のポリシーでない: {csp:?}"
    );

    // ストリーミング: chunked で、content-length を持たない (無限長)。
    assert!(
        head.header("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked")),
        "Transfer-Encoding が chunked でない: {:?}",
        head.header("transfer-encoding")
    );
    assert_eq!(
        head.header("content-length"),
        None,
        "SSE に Content-Length が付いている (無限長ストリームに矛盾)"
    );

    // ヘッダ名の重複が無い (1 名前 = 1 値)。
    let mut seen = HashSet::new();
    for (k, _) in &head.headers {
        let lower = k.to_ascii_lowercase();
        assert!(
            seen.insert(lower.clone()),
            "ヘッダ {lower:?} が重複している"
        );
    }

    // 内部パス / LAN IP / ホスト名を漏らさない (127.0.0.1 以外の IP も無い)。
    for (k, v) in &head.headers {
        let lv = v.to_ascii_lowercase();
        for needle in ["/home", "/work", "denno-dev"] {
            assert!(
                !lv.contains(needle),
                "ヘッダ {k}: {v:?} が内部パス/ホスト名 {needle:?} を漏らす"
            );
        }
        assert!(
            !lv.contains("192.168.")
                && !lv.contains("172.16.")
                && !lv.contains("172.17.")
                && !lv.contains("10.0."),
            "ヘッダ {k}: {v:?} が private LAN IP を漏らす"
        );
    }

    // ヘッダ値に生の CR/LF が無い (ヘッダ注入不可)。parse_head は行分割済みなので
    // 値に \r\n が残っていれば異常。
    for (k, v) in &head.headers {
        assert!(
            !v.contains('\r') && !v.contains('\n'),
            "ヘッダ {k} の値に生の改行がある: {v:?}"
        );
    }

    // 本体の先頭は hello (retry + connected)。フレーミングの衛生。
    drop(sse);

    let (_, mut sse2) = Sse::connect(&addr);
    let hello = sse2.next_block();
    assert!(
        hello.starts_with("retry: 1000\n") && hello.contains(": connected"),
        "先頭ブロックが hello でない: {hello:?}"
    );

    drop(sse2);
    assert_eq!(http_get(&addr, "/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 5. バースト中の切断: 残りの会計が狂わず fd が回収される
// ---------------------------------------------------------------------------
#[test]
fn burst_traffic_with_client_disconnect_keeps_server_clean() {
    let (view, tx) = start_stack();
    let addr = view.addr();
    std::thread::sleep(Duration::from_millis(150));
    let baseline_fd = fd_count(view.pid());

    const N: usize = 20_000;

    // 残す購読者 2 本は別スレッドで読み切る。
    let mut keep_handles = Vec::new();
    for i in 0..2 {
        let (head, mut sse) = Sse::connect(&addr);
        assert_eq!(head.status, 200, "keep {i}: status");
        sse.consume_hello();
        keep_handles.push(std::thread::spawn(move || drain_to(sse, N as u64, "keep")));
    }

    // バースト中に切る購読者 4 本。
    let mut doomed = Vec::new();
    for i in 0..4 {
        let (head, mut sse) = Sse::connect(&addr);
        assert_eq!(head.status, 200, "doomed {i}: status");
        sse.consume_hello();
        doomed.push(sse);
    }

    std::thread::sleep(Duration::from_millis(50));
    flood_prefill(&tx, 0, N);

    // フレームがまだ流れている最中に、4 本をいきなり切る。
    std::thread::sleep(Duration::from_millis(20));
    drop(doomed);

    // 残した購読者は厳密に会計できる。
    for (i, h) in keep_handles.into_iter().enumerate() {
        let st = h.join().expect("keep reader thread panicked");
        assert_eq!(
            st.total(),
            N as u64,
            "keep {i}: 切断の影響で会計が狂った (delivered={}, lost={})",
            st.delivered,
            st.lost
        );
        st.assert_seq_contiguous(&format!("keep {i}"));
        st.assert_gap_monotonic(&format!("keep {i}"));
    }

    wait_until(
        "バースト中切断後の fd 回収",
        Duration::from_secs(15),
        || fd_count(view.pid()) <= baseline_fd + 2,
    );
    assert_eq!(http_get(&addr, "/status").status, 200);
    assert_eq!(http_get(&addr, "/healthz").status, 200);
}
