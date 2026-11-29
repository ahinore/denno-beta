//! task 3079: denno-view の「短時間の接続/切断チャーン」と「巨大テレメトリ
//! ペイロード」を、fd の回収・`/healthz` の応答性・パニック無し・メモリ上限の
//! 観点で固定する。
//!
//! 本物の `denno-view` バイナリを空きポートで起動し、テスト内のモック上流 WS に
//! 繋ぐ (既存の 3076 / 1641 / 2421 と同じ方式)。127.0.0.1 だけで完結する。
//!
//! 見ているもの:
//!   1. `GET /events` (SSE) を 300 回、接続直後に切る / ヘッダだけ読んで切る /
//!      hello まで読んで切る、を混ぜて繰り返しても fd がベースラインへ戻り、
//!      `/healthz` が高速に応答し続け、プロセスがパニックしない。
//!   2. `GET /ws` (WebSocket) を 150 回、ハンドシェイク直後に Close を送らず
//!      切る、を繰り返しても同じく fd が戻り `/healthz` が速い。
//!   3. 巨大ペイロード:
//!      - 上限 ([`MAX_FRAME_BYTES`]) 内の大きい Prefill (約 2 MB) が /ws と
//!        /events の両方へ欠けずに届く (len とトークン数が一致)。
//!      - 長さ宣言が上限を超えるフレーム / 切り詰めフレーム / 非フレームの
//!        バイト列は中継されず、pump は生き続けて次の正常フレームを届ける。
//!      - 一連の巨大ペイロード処理後も RSS がベースライン + 有界の範囲に収まる。
//!   4. 巨大フレームの洪水の最中に SSE を接続/切断し続けても fd が戻り、
//!      `/healthz` が速く、RSS が有界で、パニックしない。

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message as AxumMessage, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use denno_telemetry::{kind, Frame, MAGIC, MAX_FRAME_BYTES, VERSION};
use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

type FrameSender = tokio::sync::mpsc::UnboundedSender<Vec<u8>>;
type WsClient =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

// ---------------------------------------------------------------------------
// モック上流 WS
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MockState {
    tx: Arc<Mutex<Option<FrameSender>>>,
}

/// 接続直後に ServerInfo を 1 枚流して pump の接続を確定させ、以降はテストが
/// 送った生バイト列をそのまま流す。`Frame` を通さないので、壊れた/巨大な
/// フレームもテストから直接注入できる。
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

// ---------------------------------------------------------------------------
// 子プロセス (denno-view)
// ---------------------------------------------------------------------------

struct View {
    child: Child,
    port: u16,
    /// stderr の収集 (パニック検出用)。tracing は stdout に行くので、stderr は
    /// 主に panic メッセージが載る。
    stderr: Arc<Mutex<Vec<u8>>>,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn stderr_text(&self) -> String {
        String::from_utf8_lossy(&self.stderr.lock().unwrap()).into_owned()
    }

    fn assert_no_panic(&mut self) {
        assert!(
            self.alive(),
            "denno-view が終了している (panic / abort の疑い)"
        );
        let err = self.stderr_text();
        assert!(
            !err.contains("panicked") && !err.contains("thread '"),
            "denno-view の stderr に panic が出ている: {err}"
        );
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000 + (std::process::id() % 400) as u16 * 16;
    for _ in 0..512 {
        let port = base + NEXT.fetch_add(1, Ordering::Relaxed) % 512;
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    std::net::TcpListener::bind("127.0.0.1:0")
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

/// `/proc/<pid>/status` の VmRSS (KiB)。
fn rss_kib(pid: u32) -> u64 {
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next() {
                return kb.parse().unwrap_or(0);
            }
        }
    }
    0
}

// ---------------------------------------------------------------------------
// HTTP / SSE / WS ヘルパ
// ---------------------------------------------------------------------------

async fn http_status(port: u16, path: &str) -> Option<u16> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .ok()?;
    let r = client.get(url).send().await.ok()?;
    Some(r.status().as_u16())
}

async fn status_frames(port: u16) -> u64 {
    let url = format!("http://127.0.0.1:{port}/status");
    let Ok(r) = reqwest::get(&url).await else {
        return 0;
    };
    let Ok(text) = r.text().await else {
        return 0;
    };
    let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    v["frames"].as_u64().unwrap_or(0)
}

/// `/healthz` を `n` 回叩き、各応答時間を返す (本文まで読み切る)。
async fn healthz_latencies(port: u16, n: usize) -> Vec<Duration> {
    let url = format!("http://127.0.0.1:{port}/healthz");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .expect("healthz client");
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let t = Instant::now();
        let r = client.get(&url).send().await.expect("healthz send");
        assert_eq!(r.status().as_u16(), 200, "/healthz が 200 でない");
        let _ = r.bytes().await.expect("healthz body");
        out.push(t.elapsed());
    }
    out
}

fn assert_healthz_fast(_port: u16, latencies: &[Duration], label: &str) {
    assert!(!latencies.is_empty());
    let max = *latencies.iter().max().unwrap();
    let mut sorted: Vec<Duration> = latencies.to_vec();
    sorted.sort();
    let p50 = sorted[sorted.len() / 2];
    // CPU のみのホストでも /healthz は上流を見ないので、負荷後に 2 秒を超える
    // のは異常 (キュー詰まり / タスク飢餓)。
    assert!(
        max < Duration::from_secs(2),
        "{label}: /healthz の最大応答が {max:?} (> 2s) — サーバーが詰まっている"
    );
    assert!(
        p50 < Duration::from_millis(250),
        "{label}: /healthz の中央値が {p50:?} (> 250ms)"
    );
}

/// 生 HTTP で `/events` を開き、指定モードで切る。
/// 0 = 送った直後に切る / 1 = 1 回だけ読んで切る / 2 = ヘッダまで読んで切る。
async fn sse_open_and_drop(addr: &str, mode: u8) {
    let Ok(mut s) = TcpStream::connect(addr).await else {
        return;
    };
    let req = format!("GET /events HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n\r\n");
    if s.write_all(req.as_bytes()).await.is_err() {
        return;
    }
    let _ = s.flush().await;
    if mode == 0 {
        return;
    }
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    if mode == 1 {
        let _ = tokio::time::timeout(Duration::from_millis(50), s.read(&mut tmp)).await;
        return;
    }
    // ヘッダ終端まで読む (hello はまだ読まない)。
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_millis(100), s.read(&mut tmp)).await {
            Ok(Ok(0)) | Err(_) => break,
            Ok(Ok(n)) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Ok(Err(_)) => break,
        }
    }
}

async fn ws_connect(port: u16) -> WsClient {
    let url = format!("ws://127.0.0.1:{port}/ws");
    let (mut ws, _resp) = tokio::time::timeout(
        Duration::from_secs(10),
        tokio_tungstenite::connect_async(&url),
    )
    .await
    .expect("WS connect timeout")
    .expect("WS connect failed");
    // 初期スナップショット (ServerInfo) を消費して、購読確立を確定させる。
    let first = tokio::time::timeout(Duration::from_secs(10), ws.next())
        .await
        .expect("初期スナップショットが来ない")
        .expect("WS が閉じた")
        .expect("WS message error");
    match first {
        tokio_tungstenite::tungstenite::Message::Binary(bin) => {
            let f = Frame::decode(&bin).expect("初期スナップショットが壊れている");
            assert!(
                matches!(f, Frame::ServerInfo { .. }),
                "最初のメッセージが ServerInfo でない"
            );
        }
        other => panic!("最初のメッセージがバイナリでない: {other:?}"),
    }
    ws
}

/// WS から次のバイナリフレームを 1 枚読む (Gap は読み飛ばして返さない)。
async fn ws_next_binary(ws: &mut WsClient, timeout: Duration) -> Vec<u8> {
    let deadline = Instant::now() + timeout;
    loop {
        let remain = deadline.saturating_duration_since(Instant::now());
        assert!(!remain.is_zero(), "WS フレームが時間内に来なかった");
        let msg = tokio::time::timeout(remain, ws.next())
            .await
            .expect("WS フレーム待ちタイムアウト")
            .expect("WS が閉じた")
            .expect("WS message error");
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(bin) => return bin,
            tokio_tungstenite::tungstenite::Message::Close(_) => panic!("WS が閉じた"),
            _ => continue,
        }
    }
}

// ---------------------------------------------------------------------------
// スタック起動
// ---------------------------------------------------------------------------

async fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("{what}: {timeout:?} 以内に条件を満たさなかった");
}

async fn start_stack() -> (View, FrameSender) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let mock_port = listener.local_addr().unwrap().port();
    let state = MockState {
        tx: Arc::new(Mutex::new(None)),
    };
    let router = Router::new()
        .route("/v1/telemetry/ws", get(mock_upstream_ws))
        .with_state(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let port = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_denno-view"))
        .env("VIEW_PORT", port.to_string())
        .env(
            "VIEW_UPSTREAM",
            format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"),
        )
        .env("VIEW_SSE_KEEPALIVE_MS", "1000")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn denno-view");

    let stderr = Arc::new(Mutex::new(Vec::new()));
    if let Some(mut err) = child.stderr.take() {
        let sink = stderr.clone();
        std::thread::spawn(move || {
            let mut tmp = [0u8; 4096];
            loop {
                match err.read(&mut tmp) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => sink.lock().unwrap().extend_from_slice(&tmp[..n]),
                }
            }
        });
    }
    let view = View {
        child,
        port,
        stderr,
    };

    // 起動待ち (/healthz)。
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if http_status(port, "/healthz").await == Some(200) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "denno-view が 20 秒以内に /healthz を返さなかった"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // 上流 probe が pump に届くまで待つ (ServerInfo スナップショット確定)。
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if status_frames(port).await >= 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "上流の ServerInfo が pump に届かなかった"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let sender = loop {
        if let Some(tx) = state.tx.lock().unwrap().clone() {
            break tx;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    (view, sender)
}

// ---------------------------------------------------------------------------
// 1. SSE の接続/切断チャーン
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sse_connect_disconnect_churn_returns_fds_and_keeps_healthz_fast() {
    let (mut view, _tx) = start_stack().await;
    let addr = view.addr();
    let pid = view.pid();

    // 起動直後の keep-alive 接続が閉じきるのを待ってベースラインを取る。
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline_fd = fd_count(pid);
    assert!(baseline_fd > 0, "fd 数が読めない (pid={pid})");

    const ROUNDS: usize = 300;
    for i in 0..ROUNDS {
        sse_open_and_drop(&addr, (i % 3) as u8).await;
        if i % 50 == 0 {
            tokio::task::yield_now().await;
        }
    }

    wait_until(
        "SSE チャーン後の fd 回収",
        Duration::from_secs(20),
        || fd_count(pid) <= baseline_fd + 2,
    )
    .await;

    let lat = healthz_latencies(view.port, 20).await;
    assert_healthz_fast(view.port, &lat, "SSE churn");

    assert_eq!(http_status(view.port, "/status").await, Some(200));
    view.assert_no_panic();
}

// ---------------------------------------------------------------------------
// 2. WebSocket の接続/切断チャーン
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ws_connect_disconnect_churn_returns_fds_and_keeps_healthz_fast() {
    let (mut view, _tx) = start_stack().await;
    let pid = view.pid();

    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline_fd = fd_count(pid);

    // ハンドシェイクだけして Close を送らずに切る (異常切断) を繰り返す。
    const ROUNDS: usize = 150;
    for _ in 0..ROUNDS {
        let url = format!("ws://127.0.0.1:{}/ws", view.port);
        if let Ok(Ok((ws, _))) = tokio::time::timeout(
            Duration::from_secs(10),
            tokio_tungstenite::connect_async(&url),
        )
        .await
        {
            drop(ws);
        }
    }

    wait_until(
        "WS チャーン後の fd 回収",
        Duration::from_secs(20),
        || fd_count(pid) <= baseline_fd + 2,
    )
    .await;

    let lat = healthz_latencies(view.port, 20).await;
    assert_healthz_fast(view.port, &lat, "WS churn");

    assert_eq!(http_status(view.port, "/status").await, Some(200));
    view.assert_no_panic();
}

// ---------------------------------------------------------------------------
// 3. 巨大ペイロード: 上限内は通す / 超過・壊れは捨てる / メモリ有界
// ---------------------------------------------------------------------------

/// SSE ストリームから `needle` が現れるまで受信して連結した本文を返す。
async fn sse_read_until(resp: &mut reqwest::Response, needle: &str, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    let mut text = String::new();
    while !text.contains(needle) {
        let remain = deadline.saturating_duration_since(Instant::now());
        assert!(!remain.is_zero(), "SSE に {needle:?} が現れなかった");
        let chunk = tokio::time::timeout(remain, resp.chunk())
            .await
            .expect("SSE 受信タイムアウト")
            .expect("SSE chunk error")
            .unwrap_or_else(|| panic!("SSE が終了した ({needle:?} 待ち)"));
        text.push_str(&String::from_utf8_lossy(&chunk));
    }
    text
}

/// 上限を超える長さを宣言した ServerInfo (本体なし)。`len_prefix` が本体を
/// 読む前に拒否することを狙う。
fn oversized_declared_frame() -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&MAGIC);
    f.push(VERSION);
    f.push(kind::SERVER_INFO);
    denno_telemetry::put_varint_u32(&mut f, (MAX_FRAME_BYTES as u32) + 1);
    f
}

/// token 数を 1000 と宣言しつつ本体を 3 バイトしか持たない切り詰め Prefill。
fn truncated_prefill_frame() -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(&MAGIC);
    f.push(VERSION);
    f.push(kind::PREFILL);
    denno_telemetry::put_varint_u32(&mut f, 1); // session
    denno_telemetry::put_varint_u32(&mut f, 1); // prompt_tokens
    denno_telemetry::put_varint_u64(&mut f, 7); // ns
    denno_telemetry::put_varint_u32(&mut f, 1000); // 宣言だけ大きく
    f.extend_from_slice(&[1, 2, 3]);
    f
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_payloads_bounded_no_panic_and_memory_ceiling() {
    let (mut view, tx) = start_stack().await;
    let pid = view.pid();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let base_rss = rss_kib(pid);

    let mut ws = ws_connect(view.port).await;

    // SSE 購読も同時に張る (巨大フレームが SSE 側で壊れないこと)。
    let mut sse_resp = reqwest::Client::new()
        .get(format!("http://127.0.0.1:{}/events", view.port))
        .send()
        .await
        .expect("connect /events");
    assert_eq!(sse_resp.status().as_u16(), 200);
    let hello = sse_read_until(&mut sse_resp, ": connected", Duration::from_secs(10)).await;
    assert!(
        hello.contains("retry: 1000"),
        "SSE hello が壊れている: {hello:?}"
    );

    // --- 上限内の巨大 Prefill (約 2 MB) は両方へ欠けずに届く ---------------
    const BIG_TOKENS: usize = 2_000_000;
    let tokens: Vec<u32> = (0..BIG_TOKENS as u32).map(|i| 100 + (i % 20)).collect();
    let big = Frame::Prefill {
        session: 1,
        prompt_tokens: BIG_TOKENS as u32,
        ns: 42,
        tokens: tokens.clone(),
    }
    .encode();
    assert!(
        big.len() > 1_500_000 && big.len() < MAX_FRAME_BYTES,
        "巨大フレームのサイズが想定外: {}",
        big.len()
    );
    let frames_before = status_frames(view.port).await;
    tx.send(big.clone()).expect("send big frame");

    let got = ws_next_binary(&mut ws, Duration::from_secs(30)).await;
    assert_eq!(got.len(), big.len(), "/ws の巨大フレーム長が違う");
    match Frame::decode(&got).expect("巨大フレームが decode できない") {
        Frame::Prefill { tokens: t, .. } => {
            assert_eq!(t.len(), BIG_TOKENS, "/ws のトークン数が違う");
            assert_eq!(t[0], tokens[0]);
            assert_eq!(t[BIG_TOKENS - 1], tokens[BIG_TOKENS - 1]);
        }
        other => panic!("/ws が Prefill でない: {other:?}"),
    }
    let needle = format!("\"len\":{}", big.len());
    let sse_text = sse_read_until(&mut sse_resp, &needle, Duration::from_secs(30)).await;
    assert!(
        sse_text.contains("event: frame"),
        "SSE に巨大フレームの frame イベントが無い"
    );
    assert!(
        status_frames(view.port).await > frames_before,
        "巨大フレームが /status に数えられていない"
    );

    // --- 上限超過の長さ宣言 / 切り詰め / 非フレームは中継されない ----------
    let bad_frames: Vec<(&str, Vec<u8>)> = vec![
        ("上限超過の長さ宣言", oversized_declared_frame()),
        ("切り詰め Prefill", truncated_prefill_frame()),
        ("非フレームのバイト列", b"not-a-denno-frame".to_vec()),
    ];
    for (label, raw) in bad_frames {
        let before = status_frames(view.port).await;
        tx.send(raw).expect("send bad frame");
        // pump が受けて decode を弾くまで待つ (FRAMES は decode 前に加算される)。
        let deadline = Instant::now() + Duration::from_secs(10);
        while status_frames(view.port).await <= before {
            assert!(
                Instant::now() < deadline,
                "{label}: pump がフレームを受け取らない"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // 下流へは流れない (この間に来るのは keepalive のみ)。
        let leaked = tokio::time::timeout(Duration::from_millis(300), ws.next()).await;
        assert!(
            leaked.is_err(),
            "{label}: 壊れた/巨大すぎるフレームが /ws へ中継された: {leaked:?}"
        );
    }

    // --- 壊れたフレームの後でも正常フレームは届く (pump 生存) --------------
    let token = Frame::Token {
        session: 1,
        token: 7,
        pos: 9,
    }
    .encode();
    tx.send(token.clone()).expect("send token");
    let got = ws_next_binary(&mut ws, Duration::from_secs(10)).await;
    assert_eq!(got, token, "壊れたフレームの後に正常フレームが届かない");
    let token_needle = format!("\"len\":{}", token.len());
    let sse_text = sse_read_until(&mut sse_resp, &token_needle, Duration::from_secs(10)).await;
    assert!(sse_text.contains("event: frame"), "SSE に Token が届かない");

    // --- メモリ上限: 巨大ペイロード処理後もベースライン + 有界に収まる ----
    tokio::time::sleep(Duration::from_millis(300)).await;
    let rss = rss_kib(pid);
    assert!(rss > 0, "RSS が読めない");
    assert!(
        rss < base_rss + 256 * 1024,
        "巨大ペイロード後の RSS が {rss} KiB (ベースライン {base_rss} KiB + 256 MiB を超過)"
    );

    drop(ws);
    drop(sse_resp);
    let lat = healthz_latencies(view.port, 10).await;
    assert_healthz_fast(view.port, &lat, "oversized payloads");
    view.assert_no_panic();
}

// ---------------------------------------------------------------------------
// 4. 巨大フレーム洪水の最中の SSE チャーン
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn churn_during_oversized_flood_keeps_fds_and_healthz() {
    let (mut view, tx) = start_stack().await;
    let addr = view.addr();
    let pid = view.pid();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline_fd = fd_count(pid);
    let base_rss = rss_kib(pid);

    // 読まない WS 購読者を 1 本張る (巨大フレームが ring に溜まる状況を作る)。
    let _slow_ws = ws_connect(view.port).await;

    const FRAMES: usize = 8;
    const TOKENS: usize = 500_000; // 1 枚 ≈ 0.5 MB
    let tokens: Vec<u32> = vec![100u32; TOKENS];
    let frame = Frame::Prefill {
        session: 2,
        prompt_tokens: TOKENS as u32,
        ns: 1,
        tokens,
    }
    .encode();

    // 洪水を流しながら SSE を 100 回チャーンする。
    for i in 0..FRAMES {
        tx.send(frame.clone()).expect("send flood frame");
        for _ in 0..12 {
            sse_open_and_drop(&addr, (i % 3) as u8).await;
        }
    }

    wait_until(
        "洪水チャーン後の fd 回収",
        Duration::from_secs(20),
        || fd_count(pid) <= baseline_fd + 2,
    )
    .await;

    let lat = healthz_latencies(view.port, 20).await;
    assert_healthz_fast(view.port, &lat, "oversized flood churn");

    tokio::time::sleep(Duration::from_millis(300)).await;
    let rss = rss_kib(pid);
    assert!(
        rss < base_rss + 256 * 1024,
        "洪水後の RSS が {rss} KiB (ベースライン {base_rss} KiB + 256 MiB を超過)"
    );

    assert_eq!(http_status(view.port, "/status").await, Some(200));
    view.assert_no_panic();
}
