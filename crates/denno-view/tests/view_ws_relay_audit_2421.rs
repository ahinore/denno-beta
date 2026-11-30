//! task 2421: denno-view のテレメトリ中継 (/ws) と SSE 転送 (/chat) を、
//! 壊れた上流フレーム・上流の突然の EOF・遅い下流クライアント・短時間の
//! 再接続に対して監査する。
//!
//! 見ているもの:
//!   1. 壊れた上流フレーム (magic 不一致 / 切り詰め / 空 / 未知 kind) を
//!      20,000 枚まとめて流しても、中継は panic せず、下流クライアントへは
//!      デコードできないバイト列を 1 枚も流さない。洪水の間クライアントが
//!      読まなくても、その後の正常フレームは届く (broadcast は有界 + 破棄)。
//!   2. 上流が Close を送らずに切れる (突然の EOF) ことを 3 回繰り返しても、
//!      下流の /ws 接続は切れず、4 回目の上流接続のフレームが同じ下流
//!      ソケットへ届く。下流を Close ハンドシェイク無しで切っても本体は生きる。
//!   3. SSE 転送は上流ストリームのエラーを `event: error` 1 枚に変換して
//!      正常終了し、エラー本文に上流ホスト・ポート・OS エラー文字列を出さない。
//!   4. 応答本文 (/status /healthz / 502) に上流ホスト・ポートが出ない。
//!   5. 静的監査 — 壊れたフレームの破棄枝、broadcast 容量の有界性、
//!      Lagged → Gap、SSE のストリーミング転送 (全読みしない)、デバッグ出力なし。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ws::Message as AxumMessage;
use axum::extract::{State, WebSocketUpgrade};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use denno_telemetry::Frame;
use futures_util::StreamExt;
use tokio::sync::{oneshot, Mutex};

const MAIN_RS: &str = include_str!("../src/main.rs");

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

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
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    // 候補が全部埋まるのは異常時だけ。従来どおり OS 任せにフォールバックする。
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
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

fn start_view(upstream: &str) -> ViewProc {
    let port = free_port();
    let child = std::process::Command::new(env!("CARGO_BIN_EXE_denno-view"))
        .env("VIEW_PORT", port.to_string())
        .env("VIEW_UPSTREAM", upstream)
        // task 3579: 再接続バックオフを短くして、3 回の再接続を実時間 6 秒
        // 待たずに観測する (既定は 2000 ms のまま)。
        .env("VIEW_UPSTREAM_RECONNECT_MS", "25")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn denno-view");
    let view = ViewProc { child, port };
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return view;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "denno-view が 30 秒以内に listen しなかった"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// 127.0.0.1 の ephemeral ポートでモック上流を立て、WS URL を返す。
async fn serve_mock(router: Router) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().unwrap().port();
    let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    port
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

async fn status_json(base: &str) -> serde_json::Value {
    let text = http_get(&format!("{base}/status")).await;
    serde_json::from_str(&text).expect("/status が JSON でない")
}

async fn http_get(url: &str) -> String {
    let r = reqwest::Client::new()
        .get(url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .expect("GET");
    assert!(r.status().is_success(), "GET {url}: {}", r.status());
    r.text().await.expect("body")
}

/// 応答本文に内部上流の痕跡 (ホスト名・ポート・スキーム) が無いこと。
fn assert_no_internal_endpoint(label: &str, body: &str, mock_port: u16) {
    for needle in [
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "http://".to_string(),
        "https://".to_string(),
        "ws://".to_string(),
        format!(":{mock_port}"),
    ] {
        assert!(
            !body.contains(&needle),
            "{label} の本文が内部エンドポイント {needle:?} を漏らす: {body:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. 壊れた上流フレームの洪水
// ---------------------------------------------------------------------------

const MALFORMED_FRAMES: usize = 20_000;

#[derive(Clone)]
struct MalformedMock {
    trigger: Arc<Mutex<Option<oneshot::Receiver<()>>>>,
    sent: Arc<Mutex<Option<oneshot::Sender<()>>>>,
}

async fn malformed_ws(ws: WebSocketUpgrade, State(st): State<MalformedMock>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        // 購読確立の目印になる正常フレームを 1 枚。
        if socket
            .send(AxumMessage::Binary(server_info()))
            .await
            .is_err()
        {
            return;
        }
        if let Some(rx) = st.trigger.lock().await.take() {
            if rx.await.is_err() {
                return;
            }
        }
        let mut valid = prefill(1);
        let mut truncated = valid.clone();
        truncated.truncate(truncated.len() - 4);
        let cases: Vec<Vec<u8>> = vec![
            b"NOT-A-FRAME-2421".to_vec(), // magic 不一致
            truncated,                    // 途中で切れた正常フレーム
            Vec::new(),                   // 空
            b"DNTL\x01\xc8".to_vec(),     // 未知 kind (200)
            b"DNTL\x02\x01".to_vec(),     // 未知バージョン
        ];
        for i in 0..MALFORMED_FRAMES {
            let bin = cases[i % cases.len()].clone();
            if socket.send(AxumMessage::Binary(bin)).await.is_err() {
                break;
            }
        }
        // 洪水の後に正常フレーム 2 枚。壊れた列に飲まれず届くこと。
        if socket
            .send(AxumMessage::Binary(valid.clone()))
            .await
            .is_err()
        {
            return;
        }
        valid = token(7);
        if socket.send(AxumMessage::Binary(valid)).await.is_err() {
            return;
        }
        if let Some(tx) = st.sent.lock().await.take() {
            let _ = tx.send(());
        }
        // テストが読み終えるまで接続を開いたままにする。
        while let Some(Ok(_)) = socket.recv().await {}
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn malformed_upstream_flood_is_dropped_without_panic() {
    let (trigger_tx, trigger_rx) = oneshot::channel::<()>();
    let (sent_tx, sent_rx) = oneshot::channel::<()>();
    let state = MalformedMock {
        trigger: Arc::new(Mutex::new(Some(trigger_rx))),
        sent: Arc::new(Mutex::new(Some(sent_tx))),
    };
    let mock_port = serve_mock(
        Router::new()
            .route("/v1/telemetry/ws", get(malformed_ws))
            .with_state(state),
    )
    .await;

    let mut view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"));
    let ws_url = format!("ws://127.0.0.1:{}/ws", view.port);
    let (mut client, _) = tokio_tungstenite::connect_async(&ws_url)
        .await
        .expect("connect /ws");

    // 洪水の間は読まない (遅い下流クライアント)。
    trigger_tx.send(()).expect("trigger mock");
    tokio::time::timeout(Duration::from_secs(120), sent_rx)
        .await
        .expect("モックが洪水を送り終えない")
        .expect("sent 通知が落ちた");

    // 洪水後に読む。壊れたフレームが 1 枚でも転送されていれば decode で落ちる。
    let mut prefill_seen = false;
    let mut token_seen = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !(prefill_seen && token_seen) {
        let msg = tokio::time::timeout_at(deadline, client.next())
            .await
            .expect("正常フレームが洪水後に届かない")
            .expect("WS が閉じた")
            .expect("WS メッセージエラー");
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(bin) => {
                let f = Frame::decode(&bin).unwrap_or_else(|e| {
                    panic!(
                        "中継が壊れたフレームを下流へ流した: {e} / {} bytes",
                        bin.len()
                    )
                });
                match f {
                    Frame::Prefill { .. } => prefill_seen = true,
                    Frame::Token { .. } => token_seen = true,
                    _ => {}
                }
            }
            tokio_tungstenite::tungstenite::Message::Close(_) => {
                panic!("壊れたフレームの洪水で下流 WS が閉じた")
            }
            _ => {}
        }
    }

    // 洪水を浴びた後も本体は生きている。
    assert!(view.alive(), "壊れたフレームの洪水で denno-view が落ちた");
    let status = status_json(&view.base()).await;
    assert_eq!(status["status"], "ok", "/status が ok でない");
    let frames = status["frames"].as_u64().unwrap_or(0);
    assert!(
        frames >= MALFORMED_FRAMES as u64,
        "受信フレーム数 {frames} が洪水枚数より少ない (pump が止まった疑い)"
    );
    let health = http_get(&format!("{}/healthz", view.base())).await;
    assert_no_internal_endpoint("/healthz", &health, mock_port);
    assert_no_internal_endpoint("/status", &status.to_string(), mock_port);
}

// ---------------------------------------------------------------------------
// 2. 突然の上流 EOF と短時間の再接続
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct FlakyMock {
    conns: Arc<AtomicUsize>,
}

async fn flaky_ws(ws: WebSocketUpgrade, State(st): State<FlakyMock>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        let n = st.conns.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = socket.send(AxumMessage::Binary(server_info())).await;
        if n <= 3 {
            // Close フレームを送らずに drop = 突然の EOF。
            return;
        }
        // 4 回目は正常フレームを流し、接続を保つ。
        let _ = socket.send(AxumMessage::Binary(prefill(n as u64))).await;
        while let Some(Ok(_)) = socket.recv().await {}
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_eof_and_rapid_reconnects_keep_downstream_connected() {
    let conns = Arc::new(AtomicUsize::new(0));
    let mock_port = serve_mock(
        Router::new()
            .route("/v1/telemetry/ws", get(flaky_ws))
            .with_state(FlakyMock {
                conns: conns.clone(),
            }),
    )
    .await;

    let mut view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"));
    let ws_url = format!("ws://127.0.0.1:{}/ws", view.port);
    let (mut client, _) = tokio_tungstenite::connect_async(&ws_url)
        .await
        .expect("connect /ws");

    // 上流が 3 回切れて短い間隔 (VIEW_UPSTREAM_RECONNECT_MS=25) で再接続する。
    // 下流は同じソケットのまま
    // 4 回目の接続の Prefill を受け取れること。
    let deadline = tokio::time::Instant::now() + Duration::from_secs(45);
    let mut got_prefill = false;
    while !got_prefill {
        let msg = tokio::time::timeout_at(deadline, client.next())
            .await
            .expect("上流再接続後のフレームが届かない")
            .expect("下流 WS が切れた")
            .expect("WS メッセージエラー");
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(bin) => {
                let f =
                    Frame::decode(&bin).unwrap_or_else(|e| panic!("壊れたフレームが届いた: {e}"));
                if matches!(f, Frame::Prefill { .. }) {
                    got_prefill = true;
                }
            }
            tokio_tungstenite::tungstenite::Message::Close(_) => {
                panic!("上流の再接続で下流 WS が閉じた")
            }
            _ => {}
        }
    }
    assert!(
        conns.load(Ordering::SeqCst) >= 4,
        "上流の再接続回数が {} 回 (突然の EOF を繰り返していない)",
        conns.load(Ordering::SeqCst)
    );
    let status = status_json(&view.base()).await;
    assert_eq!(
        status["upstream"]["connected"], true,
        "再接続後に connected でない"
    );
    assert!(view.alive(), "再接続の連打で denno-view が落ちた");

    // 下流を Close ハンドシェイク無しで切る (clean shutdown の確認)。
    drop(client);
    let ws_url2 = format!("ws://127.0.0.1:{}/ws", view.port);
    let (mut client2, _) = tokio_tungstenite::connect_async(&ws_url2)
        .await
        .expect("切った直後に再接続できない");
    let first = tokio::time::timeout(Duration::from_secs(10), client2.next())
        .await
        .expect("新規クライアントにスナップショットが来ない")
        .expect("WS が閉じた")
        .expect("WS メッセージエラー");
    match first {
        tokio_tungstenite::tungstenite::Message::Binary(bin) => {
            Frame::decode(&bin).expect("スナップショットが壊れている");
        }
        other => panic!("最初のメッセージがバイナリでない: {other:?}"),
    }
    let health = http_get(&format!("{}/healthz", view.base())).await;
    assert_no_internal_endpoint("/healthz", &health, mock_port);
    assert_no_internal_endpoint("/status", &status.to_string(), mock_port);
}

// ---------------------------------------------------------------------------
// 3. SSE 転送: 上流ストリームの途中エラー
// ---------------------------------------------------------------------------

async fn sse_upstream() -> Response {
    // 1 チャンク流してから接続を切る (chunked の終端を送らない = 突然の EOF)。
    let stream = futures_util::stream::unfold(0u8, |state| async move {
        match state {
            0 => Some((
                Ok::<_, std::io::Error>(axum::body::Bytes::from_static(
                    b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
                )),
                1u8,
            )),
            1 => {
                tokio::time::sleep(Duration::from_millis(50)).await;
                // この文言はクライアントへ漏れてはいけない。
                Some((
                    Err(std::io::Error::new(
                        std::io::ErrorKind::ConnectionReset,
                        "reset by 192.0.2.9:65530 during relay",
                    )),
                    2u8,
                ))
            }
            _ => None,
        }
    });
    Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sse_upstream_abort_becomes_sanitized_error_event() {
    let mock_port = serve_mock(
        Router::new()
            .route("/v1/messages", post(sse_upstream))
            .with_state(()),
    )
    .await;

    let mut view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"));
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/chat", view.base()))
        .header("content-type", "application/json")
        .body("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")
        .send()
        .await
        .expect("POST /chat");
    assert_eq!(resp.status(), 200, "上流 200 を素通しする契約");
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(
        ctype.starts_with("text/event-stream"),
        "Content-Type: {ctype}"
    );
    assert_eq!(
        resp.headers()
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no"),
        "SSE がバッファリングされる設定"
    );
    let body = resp.text().await.expect("SSE 本文");

    assert!(
        body.contains("event: message_start"),
        "上流の先頭イベントが届いていない: {body:?}"
    );
    assert!(
        body.contains("event: error") && body.contains("upstream read error"),
        "途中で切れた SSE が error イベントにならない: {body:?}"
    );
    for needle in [
        "192.0.2.9".to_string(),
        "65530".to_string(),
        "127.0.0.1".to_string(),
        "localhost".to_string(),
        "Connection reset".to_string(),
        "connection reset".to_string(),
        "os error".to_string(),
        format!(":{mock_port}"),
    ] {
        assert!(
            !body.contains(&needle),
            "SSE の error イベントが内部情報 {needle:?} を漏らす: {body:?}"
        );
    }
    // エラーイベントの後に余計なイベントを足していない (1 枚で終わる)。
    let tail = &body[body.find("event: error").unwrap()..];
    assert!(
        !tail.contains("event: message_stop"),
        "エラー後に上流由来のイベントが続いている: {tail:?}"
    );
    assert!(view.alive(), "SSE の上流エラーで denno-view が落ちた");
    let health = http_get(&format!("{}/healthz", view.base())).await;
    assert_no_internal_endpoint("/healthz", &health, mock_port);
}

// ---------------------------------------------------------------------------
// 4. 静的監査
// ---------------------------------------------------------------------------

#[test]
fn relay_drops_malformed_frames_and_keeps_backpressure_bounded() {
    // 壊れたフレームは broadcast / 記録へ流さない (task 2421 の破棄枝)。
    assert!(
        MAIN_RS.contains("malformed upstream frames"),
        "壊れた上流フレームの破棄ログが無い"
    );
    assert!(
        MAIN_RS.contains("bad_pending"),
        "壊れたフレームの件数カウンタが無い"
    );
    // 破棄は broadcast より前 (continue で抜ける) にあること。
    let drop_at = MAIN_RS
        .find("if !valid {")
        .expect("壊れたフレームの破棄分岐が無い");
    let send_at = MAIN_RS
        .find("let _ = bcast.send(bin);")
        .expect("pump がフレームを broadcast へ流していない");
    assert!(
        drop_at < send_at,
        "破棄分岐が broadcast より後ろにある (壊れたフレームが流れる)"
    );

    // broadcast 容量は有界。
    let at = MAIN_RS
        .find("broadcast::channel::<Vec<u8>>(")
        .expect("relay のブロードキャストが無い");
    let rest = &MAIN_RS[at + "broadcast::channel::<Vec<u8>>(".len()..];
    let cap: usize = rest
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .expect("ブロードキャスト容量が数値でない");
    assert!(
        (2..=4096).contains(&cap),
        "ブロードキャスト容量 {cap} が有界でない"
    );

    // 購読遅れは Gap へ (黙って捨てない)。
    assert!(MAIN_RS.contains("RecvError::Lagged(n)"));
    assert!(MAIN_RS.contains("Frame::Gap { lost: n as u32 }"));

    // 下流送信の失敗で購読ループを抜ける (詰まったソケットを抱え続けない)。
    assert!(
        MAIN_RS.contains("socket.send(Message::Binary(bin)).await.is_err()"),
        "view_socket が送信失敗で抜けない"
    );

    // SSE はストリームのまま流す (全本文を溜めない)。
    assert!(
        MAIN_RS.contains("bytes_stream()"),
        "SSE がストリーム転送でない"
    );
    assert!(
        MAIN_RS.contains("from_stream"),
        "SSE 応答がストリームでない"
    );
    assert!(
        MAIN_RS.contains("upstream read error"),
        "SSE のエラーイベント本文が契約と違う"
    );

    // 502 の本文は固定文字列で、宛先 URL を組み立てていない。
    // (main.rs 上では `\"message\":\"upstream unreachable\"` とエスケープされる)
    assert_eq!(
        MAIN_RS
            .matches("\\\"message\\\":\\\"upstream unreachable\\\"")
            .count(),
        2,
        "502 本文の契約文言が 2 箇所 (api / chat) で揃っていない"
    );
    // 502 本文は固定文字列 (URL や reqwest のエラー {e} を埋め込まない)。
    for (idx, _) in MAIN_RS.match_indices("upstream unreachable") {
        let start = idx.saturating_sub(200);
        let ctx = &MAIN_RS[start..idx];
        assert!(
            !ctx.contains("format!(") && !ctx.contains("{e}"),
            "502 本文に動的な値 (URL / エラー) を埋めている: {ctx:?}"
        );
    }

    // /status は上流の宛先を返さない。
    assert!(
        !MAIN_RS.contains("\"upstream_url\"") && !MAIN_RS.contains("\"upstream_host\""),
        "/status が上流の宛先を返している"
    );

    // デバッグ出力を残さない。
    for needle in ["println!(", "eprintln!(", "dbg!("] {
        assert!(
            !MAIN_RS.contains(needle),
            "main.rs に {needle} が残っている"
        );
    }
}
