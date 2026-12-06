//! task 4279: denno-view の HTTP / SSE / WebSocket 中継を、断片化・異常終了・
//! 遅い相手に対して監査する。
//!
//! 見ているもの:
//!   1. `/chat` の上流 SSE を、行の途中・UTF-8 の途中・CRLF の途中で分割して
//!      流しても、下流の本文が上流のペイロードとバイト単位で一致すること
//!      (コメント行 `:keepalive`、CRLF と LF の混在も含む)。
//!   2. 上流が SSE の途中で TCP RST しても、下流は panic せず、固定の
//!      `event: error` 1 枚で正常終了し、内部エンドポイントを漏らさないこと。
//!   3. 上流の WS が分割フレーム (continuation)、ping/pong、binary、close
//!      ステータス付き、上限超過フレームを送っても、中継が panic せず、
//!      下流の接続を不意に閉じず、上限超過は下流へ流さない (有界メモリ) こと。
//!   4. 上流が接続拒否 / 応答ヘッダを返さない / 502 / 504 のとき、下流へ
//!      内部パスやスタックトレースを漏らさない JSON/HTTP を返すこと。
//!   5. 静的 + `/status` + `/api/*` + `/traces` + `/ws` の同時混在要求を
//!      途中切断込みで浴びせても、後続要求が 200 を返し、fd が回収されること。
//!
//! denno-view はバイナリ crate なので、既存の監査テスト群と同じく本物の
//! バイナリを 127.0.0.1 の ephemeral ポートで起動し、上流はモックで立てる。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::ws::{Message as AxumMessage, WebSocketUpgrade};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use denno_telemetry::Frame;
use futures_util::{SinkExt, StreamExt};
use tokio::sync::broadcast;
use tokio_tungstenite::tungstenite::protocol::frame::coding::{Data, OpCode};
use tokio_tungstenite::tungstenite::protocol::frame::{CloseFrame, Frame as WsFrame};
use tokio_tungstenite::tungstenite::Message as WsMsg;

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

    fn pid(&self) -> u32 {
        self.child.id()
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
        // 上流 WS の再接続を実時間で待たない (既定は 2000 ms のまま)。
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

fn server_info() -> Vec<u8> {
    Frame::ServerInfo {
        model: "mock".into(),
        model_id: "mock-id".into(),
        quant: "Q4_0".into(),
        slots: 1,
        context: 4096,
        layers: 4,
    }
    .encode()
}

fn prefill(ns: u64) -> Vec<u8> {
    Frame::Prefill {
        session: 1,
        prompt_tokens: 3,
        ns,
        tokens: vec![1000, 1001, 1002],
    }
    .encode()
}

fn token(pos: u32) -> Vec<u8> {
    Frame::Token {
        session: 1,
        token: 4242,
        pos,
    }
    .encode()
}

async fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !f() {
        assert!(Instant::now() < deadline, "待機がタイムアウト: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn assert_no_internal_leak(label: &str, body: &[u8], mock_port: u16) {
    let text = String::from_utf8_lossy(body);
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
    ] {
        assert!(
            !text.contains(&needle),
            "{label} の本文が内部情報 {needle:?} を漏らす: {text:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. 上流 SSE の断片化 (行 / UTF-8 / CRLF の途中)
// ---------------------------------------------------------------------------

/// 上流が流す SSE ペイロード。モックとテストで同じ関数から作る。
fn frag_payload() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b":keepalive\r\n\r\n");
    p.extend_from_slice(
        "event: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"日本語のテキスト\"}}\r\n\r\n"
            .as_bytes(),
    );
    p.extend_from_slice(b": another keepalive\n\n");
    p.extend_from_slice(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
    p
}

/// 上流の HTTP モック。1 接続 1 要求を読み、`/v1/messages` の本文で挙動を選ぶ。
struct HttpMock {
    port: u16,
    stop: Arc<AtomicBool>,
    gate: Arc<ResetGate>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl HttpMock {
    fn start() -> HttpMock {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind http mock");
        listener.set_nonblocking(false).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let gate = Arc::new(ResetGate::new());
        let gate2 = gate.clone();
        let handle = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                match conn {
                    Ok(s) => {
                        let gate = gate2.clone();
                        std::thread::spawn(move || handle_http_conn(s, gate));
                    }
                    Err(_) => break,
                }
            }
        });
        HttpMock {
            port,
            stop,
            gate,
            handle: Some(handle),
        }
    }

    fn upstream(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/telemetry/ws", self.port)
    }

    /// 下流が message_start を観測したことを上流モックへ知らせるためのゲート。
    fn gate(&self) -> Arc<ResetGate> {
        self.gate.clone()
    }
}

impl Drop for HttpMock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // accept を起こす。
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_http_request(s: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    s.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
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
            return Some((method, target, body));
        }
    }
}

fn write_chunk(s: &mut TcpStream, data: &[u8]) {
    let head = format!("{:x}\r\n", data.len());
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(data);
    let _ = s.write_all(b"\r\n");
    let _ = s.flush();
}

fn write_head(s: &mut TcpStream, status: &str, ctype: &str, extra: &str) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nCache-Control: no-cache\r\n{extra}Connection: close\r\n\r\n"
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.flush();
}

#[cfg(target_os = "linux")]
fn set_linger_zero(s: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct Linger {
        l_onoff: i32,
        l_linger: i32,
    }
    extern "C" {
        fn setsockopt(
            fd: i32,
            level: i32,
            optname: i32,
            optval: *const core::ffi::c_void,
            optlen: u32,
        ) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_LINGER: i32 = 13;
    let l = Linger {
        l_onoff: 1,
        l_linger: 0,
    };
    // SAFETY: `l` は SO_LINGER が読む POD (repr(C) 相当の i32 2 個) で、
    // setsockopt の呼び出し中はスタック上で有効。fd も呼び出し元の TcpStream が
    // 生存している。失敗しても戻り値は使わない (テストの後始末用)。
    unsafe {
        setsockopt(
            s.as_raw_fd(),
            SOL_SOCKET,
            SO_LINGER,
            &l as *const Linger as *const core::ffi::c_void,
            std::mem::size_of::<Linger>() as u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn set_linger_zero(_s: &TcpStream) {}

/// task 4664: 「下流が message_start を観測した」を上流モックへ伝える片方向
/// ゲート。固定 sleep ではなく明示的な同期で RST を送り、2-vCPU のスケジュー
/// リング揺らぎでも未読の `message_start` を捨てない。
struct ResetGate {
    released: Mutex<bool>,
    cv: Condvar,
}

impl ResetGate {
    fn new() -> ResetGate {
        ResetGate {
            released: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn release(&self) {
        let mut released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        *released = true;
        self.cv.notify_all();
    }

    /// release されるまで待つ (上限付き。超えたら false)。
    fn wait(&self, limit: Duration) -> bool {
        let released = self.released.lock().unwrap_or_else(|e| e.into_inner());
        let (released, _) = self
            .cv
            .wait_timeout_while(released, limit, |r| !*r)
            .unwrap_or_else(|e| e.into_inner());
        *released
    }
}

fn handle_http_conn(mut s: TcpStream, gate: Arc<ResetGate>) {
    let Some((_method, target, body)) = read_http_request(&mut s) else {
        return;
    };
    // pump_upstream の WS ハンドシェイクは失敗させる (応答せず閉じる)。
    if target.starts_with("/v1/telemetry/ws") {
        return;
    }
    let body_text = String::from_utf8_lossy(&body).into_owned();

    if target == "/v1/messages" {
        if body_text.contains("want502") {
            let b = "{\"error\":{\"message\":\"upstream bad gateway\"}}";
            let _ = s.write_all(
                format!(
                    "HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    b.len(),
                    b
                )
                .as_bytes(),
            );
            let _ = s.flush();
            return;
        }
        if body_text.contains("want504") {
            let b = "{\"error\":{\"message\":\"upstream gateway timeout\"}}";
            let _ = s.write_all(
                format!(
                    "HTTP/1.1 504 Gateway Timeout\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    b.len(),
                    b
                )
                .as_bytes(),
            );
            let _ = s.flush();
            return;
        }
        if body_text.contains("frag_sse") {
            write_head(
                &mut s,
                "200 OK",
                "text/event-stream",
                "Transfer-Encoding: chunked\r\n",
            );
            let payload = frag_payload();
            // 行の途中 / UTF-8 の途中 / CRLF の途中 で分割して別チャンクにする。
            let jp = find(&payload, "日".as_bytes()).expect("日本語の位置");
            let crlf = find(&payload, b"\r\n\r\n").expect("CRLF の位置");
            let mut idx = vec![
                0usize,
                jp + 1,
                jp + 4,
                crlf + 1,
                crlf + 3,
                payload.len() / 2,
                payload.len(),
            ];
            idx.sort_unstable();
            idx.dedup();
            for w in idx.windows(2) {
                write_chunk(&mut s, &payload[w[0]..w[1]]);
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = s.write_all(b"0\r\n\r\n");
            let _ = s.flush();
            return;
        }
        if body_text.contains("rst_sse") {
            write_head(
                &mut s,
                "200 OK",
                "text/event-stream",
                "Transfer-Encoding: chunked\r\n",
            );
            write_chunk(
                &mut s,
                b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
            );
            // 次の行の途中まで送ってから RST で切る。
            write_chunk(
                &mut s,
                b"event: content_block_delta\ndata: {\"type\":\"content_bl",
            );
            // task 4664: 下流が message_start を観測するまで待ってから RST。
            // 待たないと 2-vCPU で RST が recv バッファ drain より先に着き、
            // 未読の message_start が捨てられる。
            gate.wait(Duration::from_secs(5));
            set_linger_zero(&s);
            drop(s);
            return;
        }
        if body_text.contains("slow_headers") {
            // ヘッダを返さず黙り込む (VIEW_API_TIMEOUT_MS で 504 になる)。
            std::thread::sleep(Duration::from_millis(2500));
            return;
        }
        // 既定: 小さな JSON。
        let b = "{\"ok\":true}";
        let _ = s.write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                b.len(),
                b
            )
            .as_bytes(),
        );
        let _ = s.flush();
        return;
    }

    if target.starts_with("/v1/model/") {
        if target.contains("broken") {
            let b = "{\"error\":{\"message\":\"upstream timeout probe\"}}";
            let _ = s.write_all(
                format!(
                    "HTTP/1.1 504 Gateway Timeout\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    b.len(),
                    b
                )
                .as_bytes(),
            );
            let _ = s.flush();
            return;
        }
        if target.contains("stall") {
            std::thread::sleep(Duration::from_millis(2500));
            return;
        }
        let b = "{\"shape\":[4,4096]}";
        let _ = s.write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                b.len(),
                b
            )
            .as_bytes(),
        );
        let _ = s.flush();
        return;
    }

    let _ = s.write_all(
        b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    );
    let _ = s.flush();
}

async fn post_chat(base: &str, body: &str) -> (reqwest::StatusCode, Vec<u8>) {
    let r = reqwest::Client::new()
        .post(format!("{base}/chat"))
        .header("content-type", "application/json")
        .body(body.to_string())
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .expect("POST /chat");
    let status = r.status();
    let bytes = r.bytes().await.expect("chat body").to_vec();
    (status, bytes)
}

/// 本文をチャンク単位で読み、`event: message_start` を観測した時点で `gate` を
/// release する。上流モックは release を待ってから RST を送るので、2-vCPU でも
/// RST がプロキシの recv バッファ drain より先に着いて未読データを捨てない。
async fn post_chat_with_gate(
    base: &str,
    body: &str,
    gate: &ResetGate,
) -> (reqwest::StatusCode, Vec<u8>) {
    let mut r = reqwest::Client::new()
        .post(format!("{base}/chat"))
        .header("content-type", "application/json")
        .body(body.to_string())
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .expect("POST /chat");
    let status = r.status();
    let mut bytes = Vec::new();
    let mut released = false;
    while let Some(chunk) = r.chunk().await.expect("chat chunk") {
        bytes.extend_from_slice(&chunk);
        if !released && find(&bytes, b"event: message_start").is_some() {
            gate.release();
            released = true;
        }
    }
    (status, bytes)
}

async fn get_bytes(url: &str) -> (reqwest::StatusCode, Vec<u8>) {
    let r = reqwest::Client::new()
        .get(url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .expect("GET");
    let status = r.status();
    let bytes = r.bytes().await.expect("body").to_vec();
    (status, bytes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sse_fragmented_chunks_are_byte_exact_mid_line_mid_utf8_and_crlf() {
    let mock = HttpMock::start();
    let view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);

    let (status, body) = post_chat(&view.base(), "{\"frag_sse\":true}").await;
    assert_eq!(status, 200, "断片化 SSE の /chat が 200 でない");
    assert_eq!(
        body,
        frag_payload(),
        "断片化した上流 SSE が下流でバイト一致しない ({} bytes)",
        body.len()
    );
    // CRLF と LF が混在したまま、コメント行も落とされていないこと。
    assert!(find(&body, b":keepalive\r\n\r\n").is_some());
    assert!(find(&body, b": another keepalive\n\n").is_some());
    assert!(String::from_utf8_lossy(&body).contains("日本語のテキスト"));
    assert_no_internal_leak("/chat", &body, mock.port);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sse_upstream_rst_mid_stream_yields_one_clean_error_frame() {
    let mock = HttpMock::start();
    let gate = mock.gate();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);

    let (status, body) = post_chat_with_gate(&view.base(), "{\"rst_sse\":true}", &gate).await;
    assert_eq!(status, 200, "RST 前のヘッダが 200 でない");
    // 途中までのイベントは素通しされる。
    assert!(
        find(&body, b"event: message_start").is_some(),
        "RST 前のイベントが届いていない"
    );
    // エラーは固定の 1 枚だけ。内部情報は出さない。
    let text = String::from_utf8_lossy(&body);
    assert_eq!(
        text.matches("event: error").count(),
        1,
        "エラーフレームが 1 枚でない: {text:?}"
    );
    assert!(
        text.contains("\"message\":\"upstream read error\""),
        "エラー本文が固定文言でない"
    );
    assert_no_internal_leak("/chat (rst)", &body, mock.port);
    // 本体は健全。
    assert!(view.alive(), "上流 RST で denno-view が落ちた");
    let (st, sbody) = get_bytes(&format!("{}/status", view.base())).await;
    assert_eq!(st, 200, "RST 後の /status が 200 でない");
    assert_no_internal_leak("/status (rst)", &sbody, mock.port);
}

// ---------------------------------------------------------------------------
// 2. 上流到達不能 / 502 / 504 / ヘッダ無応答
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn connection_refused_returns_clean_502_and_limits_fallback() {
    let port = closed_port();
    let mut view = start_view(&format!("ws://127.0.0.1:{port}/v1/telemetry/ws"), &[]);
    let base = view.base();

    let (status, body) = post_chat(&base, "{\"hello\":true}").await;
    assert_eq!(status, 502, "接続拒否の /chat が 502 でない");
    assert_no_internal_leak("/chat (refused)", &body, port);

    let (status, body) = get_bytes(&format!("{base}/api/v1/model/shape")).await;
    assert_eq!(status, 502, "接続拒否の /api が 502 でない");
    assert_no_internal_leak("/api (refused)", &body, port);

    // /v1/limits は上流断でも 200 のフォールバックを返す。
    let (status, body) = get_bytes(&format!("{base}/v1/limits")).await;
    assert_eq!(status, 200, "/v1/limits のフォールバックが 200 でない");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("limits JSON");
    assert_eq!(v["max_tokens_limit"], 4096);
    assert_no_internal_leak("/v1/limits (refused)", &body, port);

    assert!(view.alive(), "接続拒否で denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn silent_upstream_headers_return_504_without_leak() {
    let mock = HttpMock::start();
    let mut view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "250")]);
    let base = view.base();

    let started = Instant::now();
    let (status, body) = post_chat(&base, "{\"slow_headers\":true}").await;
    assert_eq!(status, 504, "ヘッダ無応答の /chat が 504 でない");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "504 が上限時間内に返らない: {:?}",
        started.elapsed()
    );
    let v: serde_json::Value = serde_json::from_slice(&body).expect("504 JSON");
    assert_eq!(v["error"]["message"], "upstream timeout");
    assert_no_internal_leak("/chat (slow headers)", &body, mock.port);

    // /api も同じ上限で 504。
    let started = Instant::now();
    let (status, body) = get_bytes(&format!("{base}/api/v1/model/stall")).await;
    assert_eq!(status, 504, "ヘッダ無応答の /api が 504 でない");
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_no_internal_leak("/api (slow headers)", &body, mock.port);

    assert!(view.alive(), "ヘッダ無応答で denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_502_and_504_pass_through_without_leak() {
    let mock = HttpMock::start();
    let view = start_view(&mock.upstream(), &[("VIEW_API_TIMEOUT_MS", "5000")]);
    let base = view.base();

    let (status, body) = post_chat(&base, "{\"want502\":true}").await;
    assert_eq!(status, 502, "上流 502 がそのまま返らない");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("502 JSON");
    assert_eq!(v["error"]["message"], "upstream bad gateway");
    assert_no_internal_leak("/chat (upstream 502)", &body, mock.port);

    let (status, body) = post_chat(&base, "{\"want504\":true}").await;
    assert_eq!(status, 504, "上流 504 がそのまま返らない");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("504 JSON");
    assert_eq!(v["error"]["message"], "upstream gateway timeout");
    assert_no_internal_leak("/chat (upstream 504)", &body, mock.port);

    let (status, body) = get_bytes(&format!("{base}/api/v1/model/broken")).await;
    assert_eq!(status, 504, "上流 504 が /api でそのまま返らない");
    assert_no_internal_leak("/api (upstream 504)", &body, mock.port);
}

// ---------------------------------------------------------------------------
// 3. 上流 WS のフレーム境界
// ---------------------------------------------------------------------------

/// 127.0.0.1 の ephemeral ポートで、tungstenite を直に喋る WS 上流を立てる。
#[derive(Clone)]
struct WsMock {
    conns: Arc<AtomicUsize>,
    tx: broadcast::Sender<WsMsg>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl WsMock {
    fn new() -> WsMock {
        let (tx, _) = broadcast::channel(256);
        WsMock {
            conns: Arc::new(AtomicUsize::new(0)),
            tx,
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn conns(&self) -> usize {
        self.conns.load(Ordering::SeqCst)
    }

    fn send(&self, msg: WsMsg) {
        let _ = self.tx.send(msg);
    }

    fn seen_has(&self, needle: &str) -> bool {
        self.seen.lock().unwrap().iter().any(|s| s.contains(needle))
    }
}

fn describe(msg: &WsMsg) -> String {
    match msg {
        WsMsg::Ping(v) => format!("ping:{}", v.len()),
        WsMsg::Pong(v) => format!("pong:{}", String::from_utf8_lossy(v)),
        WsMsg::Close(c) => format!("close:{:?}", c.as_ref().map(|c| c.code)),
        WsMsg::Binary(b) => format!("binary:{}", b.len()),
        WsMsg::Text(t) => format!("text:{}", t.len()),
        WsMsg::Frame(f) => format!("frame:{}", f.payload().len()),
    }
}

async fn ws_mock_conn(stream: tokio::net::TcpStream, st: WsMock) {
    let ws = match tokio_tungstenite::accept_async(stream).await {
        Ok(w) => w,
        Err(_) => return,
    };
    st.conns.fetch_add(1, Ordering::SeqCst);
    let (mut sink, mut read) = ws.split();
    let mut rx = st.tx.subscribe();
    // 接続確立の目印。下流の購読が有効になったことをテストが確認できる。
    if sink.send(WsMsg::Binary(server_info())).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            m = rx.recv() => match m {
                Ok(msg) => {
                    if sink.send(msg).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => break,
            },
            m = read.next() => match m {
                Some(Ok(msg)) => {
                    // ロックを await をまたいで保持しない。
                    let d = describe(&msg);
                    st.seen.lock().unwrap().push(d);
                }
                Some(Err(_)) | None => break,
            },
        }
    }
}

async fn serve_ws_mock(st: WsMock) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ws mock");
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let st = st.clone();
            tokio::spawn(ws_mock_conn(stream, st));
        }
    });
    port
}

type WsClient =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn connect_client(port: u16) -> WsClient {
    let url = format!("ws://127.0.0.1:{port}/ws");
    let (client, _) = tokio_tungstenite::connect_async(&url)
        .await
        .expect("connect /ws");
    client
}

/// 下流で ServerInfo が 1 枚届き、かつ live broadcast が実際に中継されるまで
/// 待つ。
///
/// 注意: denno-view は新規クライアントに「キャッシュ済み ServerInfo」を
/// broadcast 購読より先に送る。そのため ServerInfo が届いただけでは、テストが
/// 直後に流すフレームを下流タスクが購読できている保証にならない (2-vCPU で
/// 負荷が高いと購読前に broadcast され、下流が 20 秒待って落ちていた)。
/// probe の Token を送り、届くまで再送して購読確立を確定させる。
async fn await_downstream_subscribed(client: &mut WsClient, mock: &WsMock) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let msg = tokio::time::timeout_at(deadline, client.next())
            .await
            .expect("ServerInfo が届かない")
            .expect("WS が閉じた")
            .expect("WS エラー");
        if let WsMsg::Binary(bin) = msg {
            if matches!(Frame::decode(&bin), Ok(Frame::ServerInfo { .. })) {
                assert!(mock.conns() >= 1);
                break;
            }
        }
    }
    // live 購読の確定。購読前の probe は broadcast に届かず捨てられるので、
    // 1 個ずつ送って短い期限で読み、届かなければ再送する。
    loop {
        mock.send(WsMsg::Binary(token(0)));
        let probe_deadline =
            (tokio::time::Instant::now() + Duration::from_millis(100)).min(deadline);
        loop {
            match tokio::time::timeout_at(probe_deadline, client.next()).await {
                Err(_) => break,
                Ok(Some(Ok(WsMsg::Binary(bin)))) => {
                    if matches!(Frame::decode(&bin), Ok(Frame::Token { .. })) {
                        return;
                    }
                    // ServerInfo / KvUsage などは読み捨てて probe を待つ。
                }
                Ok(Some(Ok(WsMsg::Close(c)))) => panic!("live 購読待ちで WS が閉じた {c:?}"),
                Ok(None) => panic!("live 購読待ちで WS が終了した"),
                Ok(Some(Err(e))) => panic!("live 購読待ちで WS エラー {e}"),
                Ok(Some(Ok(_))) => {}
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "live broadcast 購読が確立しない"
        );
    }
}

async fn next_binary(client: &mut WsClient, deadline: tokio::time::Instant, what: &str) -> Vec<u8> {
    loop {
        let msg = tokio::time::timeout_at(deadline, client.next())
            .await
            .unwrap_or_else(|_| panic!("{what}: バイナリが届かない"))
            .unwrap_or_else(|| panic!("{what}: 下流 WS が閉じた"))
            .unwrap_or_else(|e| panic!("{what}: WS エラー {e}"));
        match msg {
            WsMsg::Binary(bin) => return bin,
            WsMsg::Close(c) => panic!("{what}: 下流 WS が閉じた {c:?}"),
            _ => {}
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fragmented_continuation_frames_reassemble_to_one_binary() {
    let mock = WsMock::new();
    let port = serve_ws_mock(mock.clone()).await;
    let mut view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_API_TIMEOUT_MS", "5000")],
    );
    let mut client = connect_client(view.port).await;
    await_downstream_subscribed(&mut client, &mock).await;

    // 正常フレームを 3 つの continuation に割り、間に ping を挟む
    // (制御フレームはデータ断片の間に入ってよい)。
    let full = prefill(42);
    let a = full.len() / 3;
    let b = 2 * full.len() / 3;
    mock.send(WsMsg::Frame(WsFrame::message(
        full[..a].to_vec(),
        OpCode::Data(Data::Binary),
        false,
    )));
    mock.send(WsMsg::Ping(b"mid-fragment".to_vec()));
    mock.send(WsMsg::Frame(WsFrame::message(
        full[a..b].to_vec(),
        OpCode::Data(Data::Continue),
        false,
    )));
    mock.send(WsMsg::Frame(WsFrame::message(
        full[b..].to_vec(),
        OpCode::Data(Data::Continue),
        true,
    )));

    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    let bin = next_binary(&mut client, deadline, "分割フレーム").await;
    assert_eq!(
        bin, full,
        "分割された上流フレームが 1 枚に再構成されていない"
    );
    assert!(matches!(Frame::decode(&bin), Ok(Frame::Prefill { .. })));
    assert!(view.alive(), "分割フレームで denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ping_pong_and_binary_frames_keep_connection_healthy() {
    let mock = WsMock::new();
    let port = serve_ws_mock(mock.clone()).await;
    let mut view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_API_TIMEOUT_MS", "5000")],
    );
    let mut client = connect_client(view.port).await;
    await_downstream_subscribed(&mut client, &mock).await;

    mock.send(WsMsg::Ping(b"hb-4279".to_vec()));
    mock.send(WsMsg::Pong(b"peer-pong".to_vec()));
    mock.send(WsMsg::Binary(token(7)));

    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    let mut saw_token = false;
    while !saw_token {
        let bin = next_binary(&mut client, deadline, "ping/pong 後").await;
        if matches!(Frame::decode(&bin), Ok(Frame::Token { .. })) {
            saw_token = true;
        }
    }
    // 中継は ping に pong を返している (tungstenite の自動応答が流れる)。
    let mock2 = mock.clone();
    wait_until(
        "pong が上流に届く",
        Duration::from_secs(10),
        move || mock2.seen_has("pong:hb-4279"),
    )
    .await;
    // 下流へは制御フレームを流さない (バイナリだけ)。
    assert!(view.alive(), "ping/pong で denno-view が落ちた");
    let (st, body) = get_bytes(&format!("{}/status", view.base())).await;
    assert_eq!(st, 200);
    assert_no_internal_leak("/status (ping)", &body, port);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_close_with_status_code_reconnects_without_closing_downstream() {
    let mock = WsMock::new();
    let port = serve_ws_mock(mock.clone()).await;
    let mut view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_API_TIMEOUT_MS", "5000")],
    );
    let mut client = connect_client(view.port).await;
    await_downstream_subscribed(&mut client, &mock).await;

    mock.send(WsMsg::Close(Some(CloseFrame {
        code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Away,
        reason: "going away".into(),
    })));
    let mock2 = mock.clone();
    wait_until("上流の再接続", Duration::from_secs(15), move || {
        mock2.conns() >= 2
    })
    .await;
    mock.send(WsMsg::Binary(prefill(9)));

    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    let mut got = false;
    while !got {
        let bin = next_binary(&mut client, deadline, "close 後の再接続").await;
        if matches!(Frame::decode(&bin), Ok(Frame::Prefill { .. })) {
            got = true;
        }
    }
    assert!(view.alive(), "上流 close で denno-view が落ちた");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_upstream_frame_is_rejected_without_forwarding_or_oom() {
    const OVERSIZE: usize = 17 * 1024 * 1024; // 既定 max_frame_size (16 MiB) 超
    let mock = WsMock::new();
    let port = serve_ws_mock(mock.clone()).await;
    let mut view = start_view(
        &format!("ws://127.0.0.1:{port}/v1/telemetry/ws"),
        &[("VIEW_API_TIMEOUT_MS", "5000")],
    );
    let mut client = connect_client(view.port).await;
    await_downstream_subscribed(&mut client, &mock).await;

    mock.send(WsMsg::Frame(WsFrame::message(
        vec![0xAB; OVERSIZE],
        OpCode::Data(Data::Binary),
        true,
    )));
    let mock2 = mock.clone();
    wait_until(
        "上限超過後の再接続",
        Duration::from_secs(20),
        move || mock2.conns() >= 2,
    )
    .await;
    mock.send(WsMsg::Binary(prefill(11)));

    // 上限超過フレームは下流へ 1 バイトも流さない。正常フレームは届く。
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut got = false;
    while !got {
        let bin = next_binary(&mut client, deadline, "上限超過後の正常フレーム").await;
        assert!(
            bin.len() < 1024 * 1024,
            "上限超過フレームが下流へ転送された ({} bytes)",
            bin.len()
        );
        if matches!(Frame::decode(&bin), Ok(Frame::Prefill { .. })) {
            got = true;
        }
    }

    // 有界メモリ: 17 MiB のフレームを捨てた後でもピーク RSS は小さいまま。
    #[cfg(target_os = "linux")]
    {
        let hwm = peak_rss_kb(view.pid()).expect("VmHWM");
        assert!(
            hwm < 256 * 1024,
            "上限超過フレームでピーク RSS が膨らんだ: {hwm} KiB"
        );
    }
    assert!(view.alive(), "上限超過フレームで denno-view が落ちた");
    let (st, body) = get_bytes(&format!("{}/status", view.base())).await;
    assert_eq!(st, 200, "上限超過後の /status が 200 でない");
    assert_no_internal_leak("/status (oversize)", &body, port);
}

/// 下流クライアントが上限超過フレームを送っても、中継は panic せず Close で
/// 切り、後続の接続は普通に張れる (bounded memory, 接続単位の失敗)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversized_downstream_frame_is_closed_without_killing_the_server() {
    const OVERSIZE: usize = 17 * 1024 * 1024; // 既定 max_frame_size (16 MiB) 超
    let port = closed_port();
    let mut view = start_view(&format!("ws://127.0.0.1:{port}/v1/telemetry/ws"), &[]);

    let mut client = connect_client(view.port).await;
    // 送信が途中で EPIPE になってもよい (相手はヘッダを見て即座に切る)。
    let _ = client
        .send(WsMsg::Frame(WsFrame::message(
            vec![0xCD; OVERSIZE],
            OpCode::Data(Data::Binary),
            true,
        )))
        .await;

    // Close (1002/1009) か、接続断のいずれかで終わる。panic / ハングは不可。
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    let ended: Option<u16> = loop {
        match tokio::time::timeout_at(deadline, client.next()).await {
            Ok(Some(Ok(WsMsg::Close(c)))) => break Some(c.map(|c| u16::from(c.code)).unwrap_or(0)),
            Ok(Some(Ok(_))) => continue,
            Ok(Some(Err(_))) | Ok(None) => break None,
            Err(_) => panic!("上限超過フレーム送信後に接続が終わらない (ハング)"),
        }
    };
    if let Some(code) = ended {
        assert!(
            code == 0 || code == 1002 || code == 1009,
            "上限超過フレームの Close コードが {code} (1002/1009 を期待)"
        );
    }

    // 本体は健全で、新しい /ws 接続も張れる。
    assert!(view.alive(), "下流の上限超過フレームで denno-view が落ちた");
    let (st, body) = get_bytes(&format!("{}/status", view.base())).await;
    assert_eq!(st, 200, "上限超過後の /status が 200 でない");
    assert_no_internal_leak("/status (downstream oversize)", &body, port);
    let mut again = connect_client(view.port).await;
    // 上流は落ちているのでフレームは来ない。少なくとも即座には閉じられない。
    match tokio::time::timeout(Duration::from_millis(500), again.next()).await {
        Err(_) => {}
        Ok(Some(Ok(WsMsg::Close(_)))) | Ok(None) => {
            panic!("上限超過の後、新しい /ws 接続が即座に閉じられた")
        }
        Ok(Some(Err(e))) => panic!("上限超過の後、新しい /ws 接続がエラー: {e}"),
        Ok(Some(Ok(_))) => {}
    }
}

#[cfg(target_os = "linux")]
fn peak_rss_kb(pid: u32) -> Option<u64> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 4. 同時混在要求 + 途中切断
// ---------------------------------------------------------------------------

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("denno-view-4279-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(target_os = "linux")]
fn fd_count(pid: u32) -> usize {
    std::fs::read_dir(format!("/proc/{pid}/fd"))
        .map(|d| d.count())
        .unwrap_or(0)
}

#[cfg(not(target_os = "linux"))]
fn fd_count(_pid: u32) -> usize {
    0
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn concurrent_mixed_requests_with_abrupt_disconnects_stay_healthy() {
    async fn up_ws(ws: WebSocketUpgrade) -> Response {
        ws.on_upgrade(|mut socket| async move {
            let _ = socket.send(AxumMessage::Binary(server_info())).await;
            while let Some(Ok(_)) = socket.recv().await {}
        })
    }
    async fn up_messages() -> Response {
        Response::builder()
            .status(200)
            .header("content-type", "text/event-stream")
            .body(Body::from(
                "event: message_start\ndata: {\"type\":\"message_start\"}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            ))
            .unwrap()
    }
    async fn up_shape() -> Response {
        Response::builder()
            .status(200)
            .header("content-type", "application/json")
            .body(Body::from("{\"shape\":[4,4096]}"))
            .unwrap()
    }
    async fn up_limits() -> Response {
        Response::builder()
            .status(200)
            .header("content-type", "application/json")
            .body(Body::from(
                "{\"max_tokens_default\":4096,\"max_tokens_limit\":4096,\"max_context_tokens\":65536}",
            ))
            .unwrap()
    }

    let upstream = Router::new()
        .route("/v1/telemetry/ws", get(up_ws))
        .route("/v1/messages", post(up_messages))
        .route("/v1/model/shape", get(up_shape))
        .route("/v1/limits", get(up_limits));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind axum mock");
    listener.set_nonblocking(true).unwrap();
    let up_port = listener.local_addr().unwrap().port();
    let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
    tokio::spawn(async move {
        let _ = axum::serve(listener, upstream).await;
    });

    let traces = TempDir::new("traces");
    std::fs::write(traces.path().join("t.jsonl"), "{\"frame\":1}\n").expect("write trace");

    let mut view = start_view(
        &format!("ws://127.0.0.1:{up_port}/v1/telemetry/ws"),
        &[
            ("VIEW_API_TIMEOUT_MS", "3000"),
            (
                "VIEW_TRACE_DIR",
                traces.path().to_str().expect("utf8 temp path"),
            ),
        ],
    );
    let base = view.base();
    let ws_url = format!("ws://127.0.0.1:{}/ws", view.port);
    let baseline_fds = fd_count(view.pid());

    let client = reqwest::Client::new();
    let mut tasks = Vec::new();
    for worker in 0..6u32 {
        let base = base.clone();
        let ws_url = ws_url.clone();
        let client = client.clone();
        tasks.push(tokio::spawn(async move {
            for i in 0..20u32 {
                match (worker + i) % 6 {
                    0 => {
                        let r = client.get(format!("{base}/")).send().await.expect("GET /");
                        assert_eq!(r.status(), 200);
                    }
                    1 => {
                        let r = client
                            .get(format!("{base}/status"))
                            .send()
                            .await
                            .expect("GET /status");
                        assert_eq!(r.status(), 200);
                    }
                    2 => {
                        let r = client
                            .get(format!("{base}/api/v1/model/shape"))
                            .send()
                            .await
                            .expect("GET /api");
                        assert_eq!(r.status(), 200);
                    }
                    3 => {
                        let r = client
                            .get(format!("{base}/traces"))
                            .send()
                            .await
                            .expect("GET /traces");
                        assert_eq!(r.status(), 200);
                    }
                    4 => {
                        // WS を張って即座に切る (ハンドシェイク後の切断)。
                        if let Ok((mut ws, _)) = tokio_tungstenite::connect_async(&ws_url).await {
                            let _ = ws.next().await;
                            drop(ws);
                        }
                    }
                    _ => {
                        // /chat の応答を読まずに切る。
                        let r = client
                            .post(format!("{base}/chat"))
                            .header("content-type", "application/json")
                            .body("{\"abrupt\":true}")
                            .send()
                            .await;
                        drop(r);
                    }
                }
            }
        }));
    }
    for t in tasks {
        t.await.expect("worker が panic");
    }

    // 後続要求はすべて 200。fd も回収される (task leak なし)。
    let (st, body) = get_bytes(&format!("{base}/status")).await;
    assert_eq!(st, 200, "混在負荷後の /status が 200 でない");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("status JSON");
    assert_eq!(v["status"], "ok");
    for path in ["/", "/status", "/api/v1/model/shape", "/traces"] {
        let (st, _) = get_bytes(&format!("{base}{path}")).await;
        assert_eq!(st, 200, "混在負荷後の {path} が 200 でない");
    }
    assert!(view.alive(), "混在負荷で denno-view が落ちた");

    let pid = view.pid();
    wait_until("fd の回収", Duration::from_secs(10), || {
        fd_count(pid) <= baseline_fds + 24
    })
    .await;
}
