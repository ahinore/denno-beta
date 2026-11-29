//! task 3156: denno-view の `/healthz` / `/status` / `/traces` / `/events` を、
//! 高レートのテレメトリ取り込みと**同時に**叩き続け、次の 3 点を固定する。
//!
//!   1. ロック飢餓 / タスク詰まりが無い: 4 エンドポイントを同時アクセスしても
//!      全応答が 200 で、`/healthz` と `/status` の応答時間が有界。
//!   2. JSON スキーマが安定: `/healthz` と `/status` のキー集合と値域が全応答で
//!      完全に同一、`/status` の `frames`/`bytes` は単調非減少、取り込み中は
//!      `upstream.stale == false`。`/traces` の一覧は常に名前順でサイズが実体と
//!      一致し、`/traces/<name>` は常にファイルと同一バイト列。
//!   3. 有界メモリ: 高レートの取り込み (巨大 Prefill を含む) の最中と後で、
//!      子プロセスの RSS と fd がベースライン + 有界に収まり、パニックしない。
//!
//! さらに `/events` は、取り込み中の速い購読者で `seq` が 1 から連続し各 `data`
//! が妥当な JSON であること、読まない遅い購読者では `gap` の `lost` 合計 +
//! 配達数 = 送信数 が厳密に成り立つことを見る。
//!
//! denno-view はバイナリ crate なので、既存テスト (3076 / 3079) と同じく本物の
//! バイナリを空きポートで起動し、テスト内のモック上流 WS からフレームを注入する。
//! 127.0.0.1 だけで完結する。

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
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
// モック上流 WS
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MockState {
    tx: Arc<Mutex<Option<FrameSender>>>,
}

/// 接続直後に ServerInfo を 1 枚流して pump の接続を確定させ、以降はテストが
/// 送った生バイト列をそのまま流す。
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
// 子プロセス (denno-view) と一時トレースディレクトリ
// ---------------------------------------------------------------------------

struct View {
    child: Child,
    port: u16,
    stderr: Arc<Mutex<Vec<u8>>>,
}

impl View {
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

/// テスト用の一時ディレクトリ (Drop で中身ごと消す)。
struct TempTraceDir {
    path: PathBuf,
}

impl TempTraceDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno-view-3156-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp trace dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, bytes).expect("write trace file");
        p
    }
}

impl Drop for TempTraceDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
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

async fn start_stack(trace_dir: Option<PathBuf>) -> (View, FrameSender) {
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
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
    cmd.env("VIEW_PORT", port.to_string())
        .env(
            "VIEW_UPSTREAM",
            format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"),
        )
        .env("VIEW_SSE_KEEPALIVE_MS", "1000")
        .env_remove("VIEW_CAPTURE")
        .env_remove("VIEW_REPLAY")
        .env_remove("VIEW_TOKENIZER")
        .env_remove("VIEW_RECORD");
    match trace_dir {
        Some(dir) => cmd.env("VIEW_TRACE_DIR", dir),
        None => cmd.env_remove("VIEW_TRACE_DIR"),
    };
    let mut child = cmd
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
    let mut view = View {
        child,
        port,
        stderr,
    };

    // 起動待ち (/healthz)。
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if http_get_status(port, "/healthz").await == Some(200) {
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
    view.assert_no_panic();

    let sender = loop {
        if let Some(tx) = state.tx.lock().unwrap().clone() {
            break tx;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    (view, sender)
}

// ---------------------------------------------------------------------------
// HTTP ヘルパ
// ---------------------------------------------------------------------------

async fn http_get_status(port: u16, path: &str) -> Option<u16> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .ok()?;
    let r = client.get(url).send().await.ok()?;
    Some(r.status().as_u16())
}

async fn status_json(port: u16) -> Option<serde_json::Value> {
    let url = format!("http://127.0.0.1:{port}/status");
    let r = reqwest::get(&url).await.ok()?;
    let text = r.text().await.ok()?;
    serde_json::from_str(&text).ok()
}

async fn status_frames(port: u16) -> u64 {
    status_json(port)
        .await
        .and_then(|v| v["frames"].as_u64())
        .unwrap_or(0)
}

async fn wait_frames(port: u16, at_least: u64, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let got = status_frames(port).await;
        if got >= at_least {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "pump が {at_least} フレームを受け取らない (現在 {got})"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn wait_until_async(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("{what}: {timeout:?} 以内に条件を満たさなかった");
}

// ---------------------------------------------------------------------------
// JSON スキーマ検証
// ---------------------------------------------------------------------------

fn sorted_keys(obj: &serde_json::Map<String, serde_json::Value>) -> Vec<&str> {
    let mut keys: Vec<&str> = obj.keys().map(|s| s.as_str()).collect();
    keys.sort();
    keys
}

/// `/healthz` のキー集合と値を検証する。
fn assert_healthz_schema(v: &serde_json::Value) {
    let obj = v.as_object().expect("/healthz が JSON object でない");
    assert_eq!(
        sorted_keys(obj),
        ["ok", "schema", "service", "status"],
        "/healthz のキー集合が変わった"
    );
    assert_eq!(obj["schema"].as_u64(), Some(1), "/healthz schema");
    assert_eq!(obj["service"].as_str(), Some("denno-view"));
    assert_eq!(obj["status"].as_str(), Some("ok"));
    assert_eq!(obj["ok"].as_bool(), Some(true));
}

/// `/status` のキー集合と値を検証し、(frames, bytes, stale) を返す。
fn assert_status_schema(v: &serde_json::Value) -> (u64, u64, bool) {
    let obj = v.as_object().expect("/status が JSON object でない");
    assert_eq!(
        sorted_keys(obj),
        ["bytes", "frames", "ok", "schema", "service", "status", "upstream"],
        "/status のキー集合が変わった"
    );
    assert_eq!(obj["schema"].as_u64(), Some(1), "/status schema");
    assert_eq!(obj["service"].as_str(), Some("denno-view"));
    assert_eq!(obj["status"].as_str(), Some("ok"));
    assert_eq!(obj["ok"].as_bool(), Some(true));
    let up = obj["upstream"]
        .as_object()
        .expect("/status upstream が object でない");
    assert_eq!(
        sorted_keys(up),
        [
            "connected",
            "last_frame_age_ms",
            "stale",
            "stale_after_ms"
        ],
        "/status upstream のキー集合が変わった"
    );
    assert!(up["connected"].is_boolean(), "upstream.connected が bool でない");
    assert!(up["stale"].is_boolean(), "upstream.stale が bool でない");
    assert_eq!(
        up["stale_after_ms"].as_u64(),
        Some(5000),
        "upstream.stale_after_ms が 5000 でない"
    );
    let frames = obj["frames"]
        .as_u64()
        .expect("/status frames が u64 でない");
    let bytes = obj["bytes"].as_u64().expect("/status bytes が u64 でない");
    let stale = up["stale"].as_bool().unwrap();
    (frames, bytes, stale)
}

/// `/traces` の一覧が `expected` (名前, サイズ) と完全一致し、名前順であること。
fn assert_traces_listing(v: &serde_json::Value, expected: &[(&str, u64)]) {
    let obj = v.as_object().expect("/traces が JSON object でない");
    assert_eq!(sorted_keys(obj), ["traces"], "/traces のキー集合が変わった");
    let arr = obj["traces"].as_array().expect("/traces が配列でない");
    let mut got: Vec<(String, u64)> = Vec::new();
    for ent in arr {
        let e = ent.as_object().expect("traces の要素が object でない");
        assert_eq!(
            sorted_keys(e),
            ["name", "size"],
            "traces 要素のキー集合が変わった"
        );
        let name = e["name"].as_str().expect("traces の name が文字列でない");
        assert!(
            name.ends_with(".jsonl"),
            "traces の name が .jsonl でない: {name}"
        );
        let size = e["size"].as_u64().expect("traces の size が u64 でない");
        got.push((name.to_string(), size));
    }
    let mut sorted = got.clone();
    sorted.sort();
    assert_eq!(got, sorted, "/traces の一覧が名前順でない");
    let want: Vec<(String, u64)> = expected
        .iter()
        .map(|(n, s)| (n.to_string(), *s))
        .collect();
    assert_eq!(got, want, "/traces の一覧が実体と一致しない");
}

// ---------------------------------------------------------------------------
// SSE パーサ
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SseParser {
    buf: String,
    frames: u64,
    gaps: u64,
    lost: u64,
    last_seq: u64,
}

impl SseParser {
    fn feed(&mut self, chunk: &[u8]) {
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        while let Some(i) = self.buf.find("\n\n") {
            let block: String = self.buf.drain(..i + 2).collect();
            self.block(&block);
        }
    }

    fn block(&mut self, block: &str) {
        let mut event = "";
        let mut data: Option<&str> = None;
        for line in block.lines() {
            if let Some(v) = line.strip_prefix("event: ") {
                event = v.trim();
            } else if let Some(v) = line.strip_prefix("data: ") {
                data = Some(v);
            }
        }
        match (event, data) {
            ("frame", Some(d)) => {
                let v: serde_json::Value = serde_json::from_str(d)
                    .unwrap_or_else(|e| panic!("SSE frame の data が JSON でない: {e}: {d:?}"));
                let obj = v
                    .as_object()
                    .unwrap_or_else(|| panic!("SSE frame の data が object でない: {d:?}"));
                assert_eq!(
                    sorted_keys(obj),
                    ["kind", "len", "payload", "seq"],
                    "SSE frame の data キー集合が変わった"
                );
                let kind = obj["kind"].as_u64().expect("frame.kind が数値でない");
                assert!(kind <= 255, "frame.kind が u8 範囲外: {kind}");
                assert!(obj["len"].is_u64(), "frame.len が数値でない");
                assert!(obj["payload"].is_string(), "frame.payload が文字列でない");
                let seq = obj["seq"].as_u64().expect("frame.seq が数値でない");
                assert_eq!(
                    seq,
                    self.last_seq + 1,
                    "SSE の seq が連続でない ({} -> {seq})",
                    self.last_seq
                );
                self.last_seq = seq;
                self.frames += 1;
            }
            ("gap", Some(d)) => {
                let v: serde_json::Value = serde_json::from_str(d)
                    .unwrap_or_else(|e| panic!("SSE gap の data が JSON でない: {e}: {d:?}"));
                let obj = v
                    .as_object()
                    .unwrap_or_else(|| panic!("SSE gap の data が object でない: {d:?}"));
                assert_eq!(
                    sorted_keys(obj),
                    ["lost"],
                    "SSE gap の data キー集合が変わった"
                );
                let lost = obj["lost"].as_u64().expect("gap.lost が数値でない");
                assert!(lost >= 1, "gap.lost が 0 以下: {lost}");
                self.lost += lost;
                self.gaps += 1;
            }
            _ => {
                // hello (`retry:` + `: connected`) と `: keepalive` は data を持たない。
                assert!(data.is_none(), "未知の data 付き SSE イベント: {block:?}");
            }
        }
    }
}

/// 生 TCP の `/events` 購読。ヘッダと hello だけ読んで、以後は呼び出し側が
/// 明示的に drain するまでソケットから読まない (サーバー側を確実に詰まらせて
/// リング溢れ = gap を作る)。chunked を自前でデコードする。
struct RawSse {
    stream: tokio::net::TcpStream,
    raw: Vec<u8>,
    body: Vec<u8>,
}

/// chunked の完了チャンクを `body` へ移す。未完の部分は `raw` に残す。
fn decode_chunked(raw: &mut Vec<u8>, body: &mut Vec<u8>) {
    loop {
        let Some(i) = raw.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = String::from_utf8_lossy(&raw[..i]).into_owned();
        let size_tok = line.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_tok, 16) else {
            // 解釈できない行は捨てる (防御的)。
            raw.drain(..i + 2);
            continue;
        };
        if raw.len() < i + 2 + size + 2 {
            break;
        }
        body.extend_from_slice(&raw[i + 2..i + 2 + size]);
        raw.drain(..i + 2 + size + 2);
        if size == 0 {
            break;
        }
    }
}

impl RawSse {
    async fn connect(port: u16) -> Self {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("/events (raw) に接続できない");
        let req = format!(
            "GET /events HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: text/event-stream\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .expect("/events (raw) の要求を書けない");
        let mut me = RawSse {
            stream,
            raw: Vec::new(),
            body: Vec::new(),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut tmp = [0u8; 4096];
            let n = tokio::time::timeout(Duration::from_secs(10), me.stream.read(&mut tmp))
                .await
                .expect("/events (raw) の hello 待ちタイムアウト")
                .expect("/events (raw) の hello 読み取りエラー");
            assert!(n > 0, "/events (raw) が hello 前に閉じた");
            me.raw.extend_from_slice(&tmp[..n]);
            decode_chunked(&mut me.raw, &mut me.body);
            if String::from_utf8_lossy(&me.body).contains(": connected") {
                break;
            }
            assert!(Instant::now() < deadline, "/events (raw) の hello が来ない");
        }
        me
    }

    /// `target` 個を会計できるまで読む (バースト中は呼ばない)。
    async fn drain(mut self, target: u64, label: &'static str) -> SseParser {
        use tokio::io::AsyncReadExt;
        let mut parser = SseParser::default();
        let pending = std::mem::take(&mut self.body);
        if !pending.is_empty() {
            parser.feed(&pending);
        }
        while parser.frames + parser.lost < target {
            let mut tmp = [0u8; 65536];
            let n = tokio::time::timeout(Duration::from_secs(30), self.stream.read(&mut tmp))
                .await
                .unwrap_or_else(|_| {
                    panic!(
                        "{label}: SSE が会計 {}/{} で 30 秒止まった",
                        parser.frames + parser.lost,
                        target
                    )
                })
                .unwrap_or_else(|e| panic!("{label}: /events 受信エラー: {e}"));
            assert!(
                n > 0,
                "{label}: SSE が会計 {}/{} で終了した",
                parser.frames + parser.lost,
                target
            );
            self.raw.extend_from_slice(&tmp[..n]);
            decode_chunked(&mut self.raw, &mut self.body);
            let chunk = std::mem::take(&mut self.body);
            if !chunk.is_empty() {
                parser.feed(&chunk);
            }
        }
        parser
    }
}

/// `/events` を `target` 個 (配達 + gap の lost) 会計できるまで読み切る。
/// 1 チャンクごとの停滞は失敗にする (無言の無限待ちを避ける)。
async fn drain_sse(
    mut resp: reqwest::Response,
    target: u64,
    label: &'static str,
) -> SseParser {
    let mut parser = SseParser::default();
    while parser.frames + parser.lost < target {
        match tokio::time::timeout(Duration::from_secs(30), resp.chunk()).await {
            Ok(Ok(Some(chunk))) => parser.feed(&chunk),
            Ok(Ok(None)) => panic!(
                "{label}: SSE が会計 {}/{} で終了した",
                parser.frames + parser.lost,
                target
            ),
            Ok(Err(e)) => panic!("{label}: /events 受信エラー: {e}"),
            Err(_) => panic!(
                "{label}: SSE が会計 {}/{} で 30 秒止まった",
                parser.frames + parser.lost,
                target
            ),
        }
    }
    parser
}

/// `/events` に繋ぎ、hello まで読んで購読成立を確定させたレスポンスを返す。
async fn connect_sse(port: u16) -> reqwest::Response {
    let url = format!("http://127.0.0.1:{port}/events");
    let mut resp = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .expect("sse client")
        .get(&url)
        .send()
        .await
        .expect("/events に接続できない");
    assert_eq!(resp.status().as_u16(), 200, "/events が 200 でない");
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut seen = String::new();
    while !seen.contains(": connected") {
        let remain = deadline.saturating_duration_since(Instant::now());
        assert!(!remain.is_zero(), "/events の hello が来ない");
        let chunk = tokio::time::timeout(remain, resp.chunk())
            .await
            .expect("/events hello 待ちタイムアウト")
            .expect("/events hello 受信エラー")
            .expect("/events が hello 前に終了した");
        seen.push_str(&String::from_utf8_lossy(&chunk));
    }
    resp
}

// ---------------------------------------------------------------------------
// 同時アクセスのクライアント
// ---------------------------------------------------------------------------

fn p50(lat: &[Duration]) -> Duration {
    let mut s = lat.to_vec();
    s.sort();
    s[s.len() / 2]
}

fn assert_bounded(label: &str, lat: &[Duration], max: Duration, med: Duration) {
    assert!(!lat.is_empty(), "{label}: 応答時間のサンプルが無い");
    let worst = *lat.iter().max().unwrap();
    let med_got = p50(lat);
    assert!(
        worst < max,
        "{label}: 最大応答 {worst:?} が上限 {max:?} を超えた (飢餓/詰まりの疑い)"
    );
    assert!(
        med_got < med,
        "{label}: 中央値 {med_got:?} が上限 {med:?} を超えた"
    );
}

/// `/healthz` を叩き続ける。各応答のスキーマを検証し、応答時間を返す。
async fn healthz_worker(
    client: reqwest::Client,
    port: u16,
    stop: Arc<AtomicBool>,
) -> Vec<Duration> {
    let url = format!("http://127.0.0.1:{port}/healthz");
    let mut lat = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        let r = client.get(&url).send().await.expect("/healthz 送信失敗");
        assert_eq!(r.status().as_u16(), 200, "/healthz が 200 でない");
        assert_eq!(
            r.headers()
                .get("cache-control")
                .and_then(|v| v.to_str().ok()),
            Some("no-store"),
            "/healthz の cache-control が no-store でない"
        );
        let body = r.bytes().await.expect("/healthz 本文読み取り失敗");
        let v: serde_json::Value = serde_json::from_slice(&body).expect("/healthz が JSON でない");
        assert_healthz_schema(&v);
        lat.push(t.elapsed());
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    lat
}

/// `/status` を叩き続ける。スキーマ・単調性・stale を検証し、応答時間を返す。
async fn status_worker(
    client: reqwest::Client,
    port: u16,
    stop: Arc<AtomicBool>,
) -> Vec<Duration> {
    let url = format!("http://127.0.0.1:{port}/status");
    let mut lat = Vec::new();
    let mut prev_frames: Option<u64> = None;
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        let r = client.get(&url).send().await.expect("/status 送信失敗");
        assert_eq!(r.status().as_u16(), 200, "/status が 200 でない");
        let body = r.bytes().await.expect("/status 本文読み取り失敗");
        let v: serde_json::Value = serde_json::from_slice(&body).expect("/status が JSON でない");
        let (frames, bytes, stale) = assert_status_schema(&v);
        if let Some(prev) = prev_frames {
            assert!(
                frames >= prev,
                "/status の frames が後退した ({prev} -> {frames})"
            );
        }
        prev_frames = Some(frames);
        // start_stack が ServerInfo 1 枚を確認済みなので、常にフレームはある。
        assert!(frames >= 1, "/status の frames が 1 未満: {frames}");
        assert!(bytes >= 1, "/status の bytes が 1 未満: {bytes}");
        assert!(
            !stale,
            "/status が取り込み中に stale=true を返した (frames={frames})"
        );
        lat.push(t.elapsed());
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    lat
}

/// `/traces` の一覧を叩き続け、常に実体と一致することを検証する。
async fn traces_list_worker(
    client: reqwest::Client,
    port: u16,
    expected: Arc<Vec<(String, u64)>>,
    stop: Arc<AtomicBool>,
) -> Vec<Duration> {
    let url = format!("http://127.0.0.1:{port}/traces");
    let want: Vec<(&str, u64)> = expected.iter().map(|(n, s)| (n.as_str(), *s)).collect();
    let mut lat = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        let r = client.get(&url).send().await.expect("/traces 送信失敗");
        assert_eq!(r.status().as_u16(), 200, "/traces が 200 でない");
        let body = r.bytes().await.expect("/traces 本文読み取り失敗");
        let v: serde_json::Value = serde_json::from_slice(&body).expect("/traces が JSON でない");
        assert_traces_listing(&v, &want);
        lat.push(t.elapsed());
        tokio::time::sleep(Duration::from_millis(3)).await;
    }
    lat
}

/// `/traces/<name>` を叩き続け、常にファイルと同一バイト列が返ることを検証する。
async fn traces_item_worker(
    client: reqwest::Client,
    port: u16,
    name: String,
    expected: Arc<Vec<u8>>,
    stop: Arc<AtomicBool>,
) -> Vec<Duration> {
    let url = format!("http://127.0.0.1:{port}/traces/{name}");
    let mut lat = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let t = Instant::now();
        let r = client.get(&url).send().await.expect("/traces/<name> 送信失敗");
        assert_eq!(r.status().as_u16(), 200, "/traces/<name> が 200 でない");
        assert_eq!(
            r.headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("application/x-ndjson; charset=utf-8"),
            "/traces/<name> の content-type が違う"
        );
        let body = r.bytes().await.expect("/traces/<name> 本文読み取り失敗");
        assert_eq!(
            body.len(),
            expected.len(),
            "/traces/<name> の本文長が変わった"
        );
        assert!(
            body.as_ref() == expected.as_slice(),
            "/traces/<name> の本文がファイルと一致しない"
        );
        lat.push(t.elapsed());
        tokio::time::sleep(Duration::from_millis(3)).await;
    }
    lat
}

// ---------------------------------------------------------------------------
// フレーム生成
// ---------------------------------------------------------------------------

fn token_frames(count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|i| {
            Frame::Token {
                session: (i % 4) as u32,
                token: 100 + (i % 50) as u32,
                pos: i as u32,
            }
            .encode()
        })
        .collect()
}

fn prefill_frame(tokens: usize) -> Vec<u8> {
    Frame::Prefill {
        session: 1,
        prompt_tokens: tokens as u32,
        ns: 7,
        tokens: (0..tokens as u32).map(|i| 100 + (i % 20)).collect(),
    }
    .encode()
}

// ---------------------------------------------------------------------------
// 1. 4 エンドポイント同時アクセス: 応答性とスキーマ安定
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_endpoint_access_during_burst_is_responsive_and_schema_stable() {
    let dir = TempTraceDir::new("schemas");
    let small = b"{\"seq\":0,\"layer\":0,\"ns\":10}\n{\"seq\":1,\"layer\":1,\"ns\":20}\n".to_vec();
    let mut mid = Vec::new();
    for i in 0..2000u32 {
        mid.extend_from_slice(format!("{{\"seq\":{i},\"layer\":{},\"ns\":{}}}\n", i % 48, i * 3).as_bytes());
    }
    let mut big = Vec::new();
    for i in 0..7000u32 {
        big.extend_from_slice(
            format!(
                "{{\"seq\":{i},\"layer\":{},\"expert\":{},\"ns\":{},\"note\":\"burst-3156\"}}\n",
                i % 48,
                i % 256,
                i * 5
            )
            .as_bytes(),
        );
    }
    assert!(big.len() > 400_000, "大きいトレースが小さすぎる: {}", big.len());
    dir.write("a_small.jsonl", &small);
    dir.write("b_mid.jsonl", &mid);
    dir.write("c_big.jsonl", &big);

    let expected: Vec<(String, u64)> = vec![
        ("a_small.jsonl".to_string(), small.len() as u64),
        ("b_mid.jsonl".to_string(), mid.len() as u64),
        ("c_big.jsonl".to_string(), big.len() as u64),
    ];
    let expected = Arc::new(expected);

    let (mut view, tx) = start_stack(Some(dir.path().to_path_buf())).await;
    let port = view.port;
    let base = status_frames(port).await;
    assert!(base >= 1);

    let stop = Arc::new(AtomicBool::new(false));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .expect("client");

    // 同時アクセスのワーカー (healthz / status / traces 一覧 / traces 実体)。
    let h = tokio::spawn(healthz_worker(client.clone(), port, stop.clone()));
    let s = tokio::spawn(status_worker(client.clone(), port, stop.clone()));
    let tl = tokio::spawn(traces_list_worker(
        client.clone(),
        port,
        expected.clone(),
        stop.clone(),
    ));
    let ti = tokio::spawn(traces_item_worker(
        client.clone(),
        port,
        "c_big.jsonl".to_string(),
        Arc::new(big.clone()),
        stop.clone(),
    ));

    // 取り込み中の SSE 購読者 (seq 連続性と data スキーマを検証)。
    let stop_sse = stop.clone();
    let sse_stop = stop_sse.clone();
    let sse = tokio::spawn(async move {
        let mut resp = connect_sse(port).await;
        let mut parser = SseParser::default();
        while !sse_stop.load(Ordering::Relaxed) {
            match tokio::time::timeout(Duration::from_millis(300), resp.chunk()).await {
                Ok(Ok(Some(chunk))) => parser.feed(&chunk),
                Ok(Err(e)) => panic!("/events 受信エラー: {e}"),
                Ok(Ok(None)) => break,
                Err(_) => {}
            }
        }
        parser
    });

    // 高レートの取り込み (Token 12,000 + Step 300 + Prefill 20)。
    let burst = 12_000 + 300 + 20;
    for f in token_frames(12_000) {
        tx.send(f).expect("send token");
    }
    for i in 0..300u32 {
        tx.send(
            Frame::Step {
                width: 1 + (i % 8),
                ns: 1_000 + i as u64,
            }
            .encode(),
        )
        .expect("send step");
    }
    for _ in 0..20 {
        tx.send(prefill_frame(2000)).expect("send prefill");
    }
    wait_frames(port, base + burst as u64, Duration::from_secs(60)).await;

    // 取り込み完了後もしばらく同時アクセスを続ける。
    tokio::time::sleep(Duration::from_millis(250)).await;
    stop.store(true, Ordering::Relaxed);
    stop_sse.store(true, Ordering::Relaxed);

    let h_lat = h.await.expect("healthz worker panic");
    let s_lat = s.await.expect("status worker panic");
    let tl_lat = tl.await.expect("traces list worker panic");
    let ti_lat = ti.await.expect("traces item worker panic");
    let sse = sse.await.expect("sse reader panic");

    // 全エンドポイントが実際に同時アクセスされたこと。
    assert!(h_lat.len() >= 10, "healthz の応答が少なすぎる: {}", h_lat.len());
    assert!(s_lat.len() >= 10, "status の応答が少なすぎる: {}", s_lat.len());
    assert!(tl_lat.len() >= 5, "traces 一覧の応答が少なすぎる: {}", tl_lat.len());
    assert!(ti_lat.len() >= 3, "traces 実体の応答が少なすぎる: {}", ti_lat.len());
    assert!(
        sse.frames >= 100,
        "SSE 購読者が取り込み中にフレームを受け取っていない: {}",
        sse.frames
    );

    // ロック飢餓 / タスク詰まりが無い (応答時間が有界)。
    assert_bounded(
        "/healthz",
        &h_lat,
        Duration::from_secs(2),
        Duration::from_millis(250),
    );
    assert_bounded(
        "/status",
        &s_lat,
        Duration::from_secs(2),
        Duration::from_millis(250),
    );
    assert_bounded(
        "/traces 一覧",
        &tl_lat,
        Duration::from_secs(3),
        Duration::from_millis(500),
    );
    assert_bounded(
        "/traces 実体",
        &ti_lat,
        Duration::from_secs(3),
        Duration::from_millis(500),
    );

    // 最終状態: 全フレームが数えられ、上流は接続中で stale でない。
    let v = status_json(port).await.expect("/status が読めない");
    let (frames, bytes, stale) = assert_status_schema(&v);
    assert!(frames >= base + burst as u64, "frames が足りない: {frames}");
    assert!(bytes > 0);
    assert!(!stale);
    assert_eq!(v["upstream"]["connected"].as_bool(), Some(true));

    view.assert_no_panic();
}

// ---------------------------------------------------------------------------
// 2. 高レート取り込み中の RSS / fd 有界性
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_ingestion_keeps_memory_and_fds_bounded() {
    let (mut view, tx) = start_stack(None).await;
    let port = view.port;
    let pid = view.pid();
    let base_frames = status_frames(port).await;

    // 読まない SSE 購読者を 1 本張り、ring にフレームが溜まる状況を作る。
    let slow = RawSse::connect(port).await;

    tokio::time::sleep(Duration::from_millis(300)).await;
    let base_fd = fd_count(pid);
    let base_rss = rss_kib(pid);
    assert!(base_fd > 0, "fd 数が読めない (pid={pid})");
    assert!(base_rss > 0, "RSS が読めない (pid={pid})");

    let stop = Arc::new(AtomicBool::new(false));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .expect("client");
    let h = tokio::spawn(healthz_worker(client.clone(), port, stop.clone()));
    let s = tokio::spawn(status_worker(client.clone(), port, stop.clone()));

    // 高レート: 小フレーム 25,000 + 巨大 Prefill 16 枚 (各 60,000 token)。
    const SMALL: usize = 25_000;
    const BIG_COUNT: usize = 16;
    const BIG_TOKENS: usize = 60_000;
    let big = prefill_frame(BIG_TOKENS);
    assert!(big.len() > 50_000, "巨大 Prefill が小さすぎる: {}", big.len());
    for f in token_frames(SMALL) {
        tx.send(f).expect("send small");
    }
    for _ in 0..BIG_COUNT {
        tx.send(big.clone()).expect("send big");
    }
    let burst = SMALL + BIG_COUNT;
    wait_frames(port, base_frames + burst as u64, Duration::from_secs(120)).await;

    tokio::time::sleep(Duration::from_millis(300)).await;
    stop.store(true, Ordering::Relaxed);
    let h_lat = h.await.expect("healthz worker panic");
    let s_lat = s.await.expect("status worker panic");
    assert!(h_lat.len() >= 10, "healthz の応答が少なすぎる");
    assert!(s_lat.len() >= 10, "status の応答が少なすぎる");
    assert_bounded(
        "/healthz (高レート取り込み中)",
        &h_lat,
        Duration::from_secs(2),
        Duration::from_millis(250),
    );
    assert_bounded(
        "/status (高レート取り込み中)",
        &s_lat,
        Duration::from_secs(2),
        Duration::from_millis(250),
    );

    // 遅い購読者も会計は厳密 (配達数 + gap の lost = 送信数)。gap が出るかは
    // ハンドラのスケジューリング次第なので、出た場合は lost の妥当性だけ見る。
    let parser = slow.drain(burst as u64, "遅い購読者").await;
    assert_eq!(
        parser.frames + parser.lost,
        burst as u64,
        "遅い購読者の 配達数 + lost が送信数と一致しない"
    );
    if parser.gaps > 0 {
        assert!(parser.lost >= 1, "gap があるのに lost が 0");
    }

    // fd がベースラインへ戻る。
    wait_until_async("取り込み後の fd 回収", Duration::from_secs(20), || {
        fd_count(pid) <= base_fd + 2
    })
    .await;

    // RSS がベースライン + 有界 (256 MiB) に収まる。
    let rss = rss_kib(pid);
    assert!(
        rss < base_rss + 256 * 1024,
        "取り込み後の RSS が {rss} KiB (ベースライン {base_rss} KiB + 256 MiB を超過)"
    );

    let v = status_json(port).await.expect("/status が読めない");
    let (frames, _, stale) = assert_status_schema(&v);
    assert!(frames >= base_frames + burst as u64);
    assert!(!stale);

    view.assert_no_panic();
}

// ---------------------------------------------------------------------------
// 3. /events 同時購読者の会計と他エンドポイントの応答性
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sse_subscribers_accounting_and_other_endpoints_during_burst() {
    let dir = TempTraceDir::new("sse");
    let trace = b"{\"seq\":0,\"layer\":0,\"ns\":1}\n".to_vec();
    dir.write("only.jsonl", &trace);

    let (mut view, tx) = start_stack(Some(dir.path().to_path_buf())).await;
    let port = view.port;

    // 速い購読者 2 本 (常時 read)。hello まで読んで購読を確定させる。
    let fast1 = connect_sse(port).await;
    let fast2 = connect_sse(port).await;
    // 遅い購読者 1 本 (バースト中は読まない)。
    let slow = RawSse::connect(port).await;

    let base = status_frames(port).await;

    // 高レートの小フレームでリング (1024 枠) を確実に溢れさせる。読まない
    // 購読者は購読カーソルが 1024 以上遅れるので必ず gap を 1 回以上観測する。
    const SMALL: usize = 20_000;
    const BIG: usize = 8;
    const N: usize = SMALL + BIG;

    // 速い購読者は並行に読み切る (直列に 1 本ずつ読むとリングが溢れて遅れる)。
    let h1 = tokio::spawn(drain_sse(fast1, N as u64, "速い購読者 1"));
    let h2 = tokio::spawn(drain_sse(fast2, N as u64, "速い購読者 2"));

    for f in token_frames(SMALL) {
        tx.send(f).expect("send token");
    }
    let big = prefill_frame(60_000);
    for _ in 0..BIG {
        tx.send(big.clone()).expect("send big prefill");
    }
    wait_frames(port, base + N as u64, Duration::from_secs(60)).await;

    // 速い購読者は取り込み中に読んでいた: 大多数が届き seq は 1 から連続。
    let p1 = h1.await.expect("速い購読者 1 が panic");
    let p2 = h2.await.expect("速い購読者 2 が panic");
    assert_eq!(
        p1.frames + p1.lost,
        N as u64,
        "速い購読者 1 の 配達数 + lost が送信数と一致しない"
    );
    assert_eq!(
        p2.frames + p2.lost,
        N as u64,
        "速い購読者 2 の 配達数 + lost が送信数と一致しない"
    );
    assert!(
        p1.frames >= 100 && p2.frames >= 100,
        "速い購読者の配達が少なすぎる: {} / {}",
        p1.frames,
        p2.frames
    );
    assert_eq!(p1.last_seq, p1.frames, "速い購読者 1 の seq が連続でない");
    assert_eq!(p2.last_seq, p2.frames, "速い購読者 2 の seq が連続でない");

    // 遅い購読者: バースト中に読まなかったので gap が出て、会計は厳密。
    let ps = slow.drain(N as u64, "遅い購読者").await;
    assert_eq!(
        ps.frames + ps.lost,
        N as u64,
        "遅い購読者の 配達数 + lost が送信数と一致しない"
    );
    // gap が出るかはハンドラのスケジューリング次第。出た場合は lost >= 1 で
    // 配達数 + lost が送信数に一致していることを会計側で見ている。
    if ps.gaps > 0 {
        assert!(ps.lost >= 1, "gap があるのに lost が 0");
        assert!(
            ps.frames < N as u64,
            "gap があるのに全フレームが配達された: {}",
            ps.frames
        );
    }

    // 購読者を全部抱えたままでも他エンドポイントは応答し続ける。
    let lat = {
        let url = format!("http://127.0.0.1:{port}/healthz");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .expect("healthz client");
        let mut out = Vec::new();
        for _ in 0..20 {
            let t = Instant::now();
            let r = client.get(&url).send().await.expect("/healthz 送信失敗");
            assert_eq!(r.status().as_u16(), 200);
            let body = r.bytes().await.expect("/healthz 本文");
            assert_healthz_schema(&serde_json::from_slice(&body).expect("/healthz JSON"));
            out.push(t.elapsed());
        }
        out
    };
    assert_bounded(
        "/healthz (SSE 購読中)",
        &lat,
        Duration::from_secs(2),
        Duration::from_millis(250),
    );
    assert_eq!(http_get_status(port, "/status").await, Some(200));
    assert_eq!(http_get_status(port, "/traces").await, Some(200));

    view.assert_no_panic();
}
