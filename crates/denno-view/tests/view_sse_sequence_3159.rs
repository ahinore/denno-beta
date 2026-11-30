//! task 3159: denno-view の `GET /events` (SSE) のイベント順序を監査する。
//!
//! 見ているもの:
//!   1. イベント ID (`seq`) は **接続ごとの配達カウンタ** であって上流の
//!      位置ではない。broadcast の ring があふれて `event: gap` が出ても、
//!      gap の前後のフレームで `seq` は 1 ずつしか進まない (lost 分を
//!      飛ばさない)。gap は `{"lost":N}` だけを持ち `seq` を持たない。
//!   2. 再接続は履歴を再生しない: `Last-Event-ID` を送っても無視され、
//!      新しい接続の `seq` は 1 から振り直される。SSE の `id:` 行は出ない
//!      (= 仕様上の resume は未実装。この契約をここで固定する)。
//!   3. 購読/解除の同時多発 (8 スレッド × 複数回の connect/disconnect) でも
//!      各接続の `seq` は 1 から連続し、サーバーは健全なまま fd も回収される。
//!   4. view プロセスが終了したとき、SSE クライアントはハングも RST もせず
//!      読み取り 0 (EOF) を見る。
//!
//! denno-view はバイナリ crate なので、既存の SSE テスト群と同じく本物の
//! バイナリを空きポートで起動し、モック上流 WS からフレームを注入する。
//! SSE は生の HTTP/1.1 (chunked) を喋ってイベント列をそのまま見る。
//!
//! 注: broadcast の送信側が全滅したとき (`RecvError::Closed`) にストリームが
//! 静かに終わる分岐は、本物のプロセスでは `AppState` が送信側をプロセスの
//! 寿命いっぱい保持するため到達しない。その分岐は `src/main.rs` の
//! ユニットテスト `sse_stream_ends_cleanly_when_broadcast_sender_drops` が
//! 直接叩く。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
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

    /// 終了シーケンスをテストするため、明示的に落とす。
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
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
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 24000 + (std::process::id() % 400) as u16 * 16;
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
        Self::connect_with(addr, &[])
    }

    /// 追加ヘッダ (例: `Last-Event-ID`) 付きで接続する。
    fn connect_with(addr: &str, extra: &[(&str, &str)]) -> (Head, Sse) {
        let mut stream = TcpStream::connect(addr).expect("connect /events");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut req = format!(
            "GET /events HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n"
        );
        for (k, v) in extra {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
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

    /// 1 回読む。EOF は `eof` に、タイムアウトは無視 (呼び出し側がループする)。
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
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut => {}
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

    /// `timeout` 以内に EOF を見るまで読む。EOF を見たら true。
    fn wait_eof(&mut self, timeout: Duration) -> bool {
        self.stream
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            self.decode_chunks();
            if self.eof {
                return true;
            }
            self.read_more();
        }
        self.eof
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

/// イベント列の 1 要素 (順序の検証用)。
#[derive(Debug)]
enum Ev {
    Frame(u64),
    Gap(u64),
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

fn token(session: u32, tok: u32, pos: u32) -> Vec<u8> {
    Frame::Token {
        session,
        token: tok,
        pos,
    }
    .encode()
}

/// 1 枚 ≈ 1 KB の Prefill。`count` 枚でソケットバッファ + ring (1024) を溢れさせる。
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

fn assert_no_id_line(block: &str, what: &str) {
    assert!(
        !block
            .lines()
            .any(|l| l.starts_with("id:") || l.starts_with("id :")),
        "{what}: SSE の `id:` 行が出ている (resume 契約が変わった): {block:?}"
    );
}

// ---------------------------------------------------------------------------
// 1. gap を跨いでも seq は 1 ずつ。gap は lost だけを持ち seq を持たない。
//    さらに再接続は履歴を再生せず seq が 1 に戻る (Last-Event-ID は無視)。
// ---------------------------------------------------------------------------
#[test]
fn seq_contiguous_across_gap_and_reconnect_restarts_sequence() {
    let (view, tx) = start_stack();
    let addr = view.addr();

    let (head, mut slow) = Sse::connect(&addr);
    assert_eq!(head.status, 200);
    slow.consume_hello();

    // pump (mock WS -> broadcast) が全フレームを流し終えたことを観測する
    // ための別接続 (witness)。slow は洪水の間まったく読まないので、
    // witness が全枚数を数え終わった時点で slow は必ず ring を超えて遅れる。
    let (head_w, mut witness) = Sse::connect(&addr);
    assert_eq!(head_w.status, 200, "witness の status");
    witness.consume_hello();

    // 洪水の前に 1 枚だけ読んでおく (seq 1 を確定させる)。
    tx.send(token(1, 4242, 0)).expect("send first token");
    let first = slow.next_event();
    assert_eq!(event_name(&first).as_deref(), Some("frame"), "{first:?}");
    assert_no_id_line(&first, "first frame");
    assert_eq!(event_data(&first)["seq"].as_u64(), Some(1), "最初の seq");

    // 以降は読まずに洪水を流す。ring (1024) を超えて Lagged になる。
    const N: usize = 40_000;
    flood_prefill(&tx, 0, N);

    // pump は非同期なので、witness で「全 N+1 枚 (最初の 1 枚 + 洪水) が
    // broadcast に載った」ことを確認してから slow を読み始める。これを
    // しないと pump が遅い環境では slow が洪水の一部を読めてしまい、
    // 配達数がホスト負荷で変わって flaky になる (sleep では同期できない)。
    let mut seen = 0u64;
    while seen < (N + 1) as u64 {
        let block = witness.next_event();
        match event_name(&block).as_deref() {
            Some("frame") => seen += 1,
            Some("gap") => {
                let lost = event_data(&block)["lost"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("gap に lost が無い: {block:?}"));
                assert!(lost >= 1, "gap の lost が 0: {block:?}");
                seen += lost;
            }
            other => panic!("witness: 想定外のイベント: {other:?}: {block:?}"),
        }
    }
    drop(witness);

    // 先に読んだ 1 枚 (seq 1) を含めて順序を検証する。
    let mut log: Vec<Ev> = vec![Ev::Frame(1)];
    let mut flood_delivered: u64 = 0;
    let mut lost_total: u64 = 0;
    while flood_delivered + lost_total < N as u64 {
        let block = slow.next_event();
        assert_no_id_line(&block, "flood");
        match event_name(&block).as_deref() {
            Some("frame") => {
                let v = event_data(&block);
                let seq = v["seq"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("frame に seq が無い: {block:?}"));
                assert_eq!(
                    v["kind"],
                    Frame::Prefill {
                        session: 0,
                        prompt_tokens: 0,
                        ns: 0,
                        tokens: Vec::new()
                    }
                    .kind(),
                    "洪水は Prefill のはず: {block:?}"
                );
                flood_delivered += 1;
                log.push(Ev::Frame(seq));
            }
            Some("gap") => {
                let v = event_data(&block);
                let obj = v.as_object().expect("gap の data がオブジェクトでない");
                let mut keys: Vec<&str> = obj.keys().map(|s| s.as_str()).collect();
                keys.sort_unstable();
                assert_eq!(
                    keys,
                    vec!["lost"],
                    "gap は lost だけを持つべき (seq を含めない): {block:?}"
                );
                let lost = v["lost"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("gap に lost が無い: {block:?}"));
                assert!(lost >= 1, "gap の lost が 0: {block:?}");
                lost_total += lost;
                log.push(Ev::Gap(lost));
            }
            other => panic!("想定外のイベント: {other:?}: {block:?}"),
        }
    }

    assert!(flood_delivered + lost_total >= N as u64);
    let gaps = log.iter().filter(|e| matches!(e, Ev::Gap(_))).count();
    assert!(gaps >= 1, "遅い購読者なのに gap が出ない = ring が有界でない");
    assert!(
        flood_delivered < N as u64 / 2,
        "遅い購読者が {flood_delivered}/{N} 枚も受けた (ring が有界でない疑い)"
    );

    // 配達フレームの seq は 1 から連続する (lost 分を飛ばさない)。
    let mut expected = 1u64;
    for ev in &log {
        if let Ev::Frame(seq) = ev {
            assert_eq!(
                *seq, expected,
                "seq が連続しない: 期待 {expected}, 実際 {seq}"
            );
            expected += 1;
        }
    }
    assert_eq!(
        expected - 1,
        flood_delivered + 1,
        "配達数と seq の最大値が違う"
    );

    // gap を挟んだ隣接フレームの seq 差分はちょうど 1 (gap は seq を消費しない)。
    for w in log.windows(3) {
        if let [Ev::Frame(a), Ev::Gap(lost), Ev::Frame(b)] = w {
            assert!(*lost >= 1, "gap の lost が 0");
            assert_eq!(
                *b,
                *a + 1,
                "gap の前後で seq が飛んだ: {a} -> {b} (lost が seq に反映されている)"
            );
        }
    }

    // 再接続: Last-Event-ID を送っても履歴は再生されず、seq は 1 から。
    drop(slow);
    let (head2, mut again) = Sse::connect_with(&addr, &[("Last-Event-ID", "424242")]);
    assert_eq!(head2.status, 200, "再接続の status");
    again.consume_hello();
    tx.send(token(1, 777, 1)).expect("send after reconnect");
    let b = again.next_event();
    assert_no_id_line(&b, "reconnect");
    assert_eq!(event_name(&b).as_deref(), Some("frame"), "{b:?}");
    assert_eq!(
        event_data(&b)["seq"].as_u64(),
        Some(1),
        "再接続で seq が 1 に戻らない (履歴再生かカウンタの持ち越し)"
    );
    assert_eq!(
        event_data(&b)["kind"],
        Frame::Token {
            session: 0,
            token: 0,
            pos: 0
        }
        .kind()
    );

    assert_eq!(http_get(&addr, "/healthz").status, 200);
}

// ---------------------------------------------------------------------------
// 2. 購読/解除の同時多発: 各接続の seq は 1 から連続、サーバーは健全、fd 回収。
// ---------------------------------------------------------------------------
#[test]
fn concurrent_subscribe_unsubscribe_keeps_seq_and_server_healthy() {
    let (view, tx) = start_stack();
    let addr = view.addr();
    std::thread::sleep(Duration::from_millis(150));
    let baseline_fd = fd_count(view.pid());

    // 生産者: ワーカーが終わるまで Token を流し続ける。
    let stop = Arc::new(AtomicBool::new(false));
    let producer = {
        let tx = tx.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut pos = 0u32;
            while !stop.load(Ordering::Relaxed) {
                if tx.send(token(1, pos % 97, pos)).is_err() {
                    break;
                }
                pos = pos.wrapping_add(1);
                std::thread::sleep(Duration::from_millis(2));
            }
            pos
        })
    };

    const THREADS: usize = 8;
    const ROUNDS: usize = 6;
    const READ_PER_ROUND: usize = 3;
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let addr = addr.clone();
        handles.push(std::thread::spawn(move || {
            for r in 0..ROUNDS {
                let (head, mut sse) = Sse::connect(&addr);
                assert_eq!(head.status, 200, "t{t} r{r}: status");
                sse.consume_hello();
                let mut first_seq: Option<u64> = None;
                let mut frames = 0usize;
                let mut prev: Option<u64> = None;
                while frames < READ_PER_ROUND {
                    let block = sse.next_event();
                    assert_no_id_line(&block, &format!("t{t} r{r}"));
                    match event_name(&block).as_deref() {
                        Some("frame") => {
                            let v = event_data(&block);
                            let seq = v["seq"]
                                .as_u64()
                                .unwrap_or_else(|| panic!("seq が無い: {block:?}"));
                            if let Some(p) = prev {
                                assert_eq!(
                                    seq,
                                    p + 1,
                                    "t{t} r{r}: 同一接続で seq が飛んだ ({p} -> {seq})"
                                );
                            }
                            prev = Some(seq);
                            first_seq.get_or_insert(seq);
                            frames += 1;
                        }
                        Some("gap") => {
                            // 間に合わなかった場合は gap で飛ぶ。seq は消費しない。
                            let v = event_data(&block);
                            assert!(v["lost"].as_u64().unwrap_or(0) >= 1, "{block:?}");
                            prev = None; // gap の直後は前値と比較しない
                        }
                        other => panic!("t{t} r{r}: 想定外のイベント {other:?}"),
                    }
                }
                assert_eq!(
                    first_seq,
                    Some(1),
                    "t{t} r{r}: 新規接続の最初の frame の seq は 1 のはず"
                );
                // 明示的に読み取り途中で切る (subscribe/unsubscribe の同時性)。
                drop(sse);
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }
    stop.store(true, Ordering::Relaxed);
    let produced = producer.join().expect("producer thread panicked");
    assert!(produced > 0, "生産者が 1 枚も送っていない");

    assert_eq!(http_get(&addr, "/healthz").status, 200, "同時接続後 /healthz");
    assert_eq!(http_get(&addr, "/status").status, 200, "同時接続後 /status");
    wait_until("同時接続後の fd 回収", Duration::from_secs(15), || {
        fd_count(view.pid()) <= baseline_fd + 2
    });
}

// ---------------------------------------------------------------------------
// 3. view プロセスの終了: クライアントはハングも RST もせず EOF を見る。
// ---------------------------------------------------------------------------
#[test]
fn sse_client_sees_eof_when_view_process_exits() {
    let (mut view, tx) = start_stack();
    let addr = view.addr();

    let (head, mut sse) = Sse::connect(&addr);
    assert_eq!(head.status, 200);
    sse.consume_hello();
    tx.send(token(1, 5, 0)).expect("send token");
    let b = sse.next_event();
    assert_eq!(event_name(&b).as_deref(), Some("frame"), "{b:?}");

    // サーバーを落とす。axum::serve に graceful shutdown は無いので、
    // 終端の 0-chunk は送られない — クライアントは EOF を終端として扱う。
    view.kill();

    let t = Instant::now();
    let eof = sse.wait_eof(Duration::from_secs(10));
    assert!(
        eof,
        "プロセス終了後 10 秒以内に EOF が見えない (ハングしている)"
    );
    assert!(
        t.elapsed() < Duration::from_secs(10),
        "EOF まで {:?} かかった",
        t.elapsed()
    );
}
