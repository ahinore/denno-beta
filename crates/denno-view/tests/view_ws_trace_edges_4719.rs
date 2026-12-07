//! task 4719: denno-view の **クライアント側** WebSocket 乱用・トレース配信の
//! 破損/回転境界・メソッド/パス正規化境界を、2 vCPU でも決定的に監査する。
//!
//! これまでの監査 (2421 / 3074 / 3154 / 3084) は「壊れた上流」と「トレース
//! ファイルの中身」を見ていた。ここでは視点を変えて、次の 4 点を固定する:
//!
//!   1. `/ws` に接続した **下流クライアント** がバイナリ/壊れた JSON/巨大
//!      ペイロード/ping 洪水を送り、Close ハンドシェイク無しで TCP を切っても、
//!      サーバーは panic せず、別クライアントへの中継を止めず、購読状態を
//!      解放する (切断後に新規クライアントが普通に繋がる)。
//!   2. WebSocket アップグレードの **途中** で TCP を落とす (ヘッダ不全 /
//!      不正 key / 応答を読まずに切断) を繰り返しても、本体は生き続け、
//!      その後の正常なアップグレードが成功する。
//!   3. `/traces/<name>` は切り詰め JSONL をそのまま返し (パーサはブラウザ側)、
//!      非 UTF-8 は 400、1 MiB 超の行は 413、64 MiB 超のファイルは 413 で
//!      失敗し、どれも内部パスを漏らさない。境界値 (ちょうど 1 MiB) は通す。
//!   4. トレース取得中にファイルを原子的に回転 (rename) / 削除・再作成しても
//!      応答は完全な旧/新内容か 404 に限られ、5xx / panic / 部分読みが無い。
//!   5. 全ルートの PUT/PATCH/DELETE/OPTIONS と `/../` `%2e%2e` `//` の
//!      正規化境界で、CSP / X-Content-Type-Options / Cache-Control が保たれ、
//!      マウント範囲外へ抜けず、内部パスを漏らさない。
//!
//! denno-view はバイナリ crate なので、既存監査と同じく本物のバイナリを
//! 空きポートで起動し、生の HTTP/1.1 と本物の WebSocket で叩く。
//! 同期はチャネル/バリアのみで、固定 sleep に依存しない。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::Message as AxumMessage;
use axum::extract::{State, WebSocketUpgrade};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use denno_telemetry::Frame;
use futures_util::{SinkExt, StreamExt};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as WsMessage;

/// main.rs の CSP_POLICY と完全一致。ヘッダ追加時に弱められたら検出する。
const CSP_POLICY: &str = "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; \
     object-src 'none'; script-src 'self' \
     'sha256-Nhb19X1reCLOO/jEJYHmShGmrjiFimzLznbm6NzYyHY=' \
     'sha256-Wxea6xEQHb30lSIIbQrKjjJ4RVgj0Llrjuqve0uhlSU=' \
     'sha256-Z9jCzNCuwOK7f3Ke6YIGC8Yi9x36E8CArsTJzZX9dUU=' \
     'sha256-fupO30f08BjaQfHk2UTt2wN3GUriJu1qaRV/FecJKeg=' \
     'sha256-lwS2ILbKjyniafdrJkuBGDaADizKDsLbUP7n/Jg/efo=' \
     'sha256-rU/AN4Fb9XkFBhCExGeTkkeMGqt7JjnWM1mhZUNXZJU=' \
     'sha256-syvuY+jSZ/55pUJcLLpAmgBb4iJk132cU1K8RuPgDcM=' \
     'sha256-yWuRUXNdH7KPm77QXSxtplK+NuDRMeuHAZHPfb5H7G8='; \
     style-src 'self' 'unsafe-inline'; \
     img-src 'self' data: blob:; font-src 'self'; form-action 'self'";

const REFERRER_POLICY: &str = "no-referrer";

// ───────────────────────── 生 HTTP クライアント ─────────────────────────

struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn parse(raw: &[u8]) -> Option<Resp> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split_whitespace().nth(1)?.parse().ok()?;
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Resp {
        status,
        headers,
        body,
    })
}

/// `method` と生の `raw_target` をそのままリクエスト行に載せる
/// (クライアント側の URL 正規化を挟まない)。
fn request(addr: &str, method: &str, raw_target: &str) -> Resp {
    let mut s = TcpStream::connect(addr).expect("connect to denno-view");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(15))).unwrap();
    let req = format!(
        "{method} {raw_target} HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("write request");
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).expect("read response");
    parse(&raw).unwrap_or_else(|| panic!("no header terminator for {method} {raw_target}"))
}

fn try_probe(addr: &str) -> Option<Resp> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!("GET /healthz HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).ok()?;
    s.flush().ok()?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).ok()?;
    parse(&raw)
}

fn free_port() -> u16 {
    // OS に空きポートを選ばせる (port 0)。固定範囲だと別バイナリの子プロセスと
    // 衝突し得るため ephemeral を使う。
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

// ───────────────────────── denno-view 起動 ─────────────────────────

struct View {
    child: Child,
    port: u16,
}

impl View {
    fn addr(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn ws_url(&self) -> String {
        format!("ws://127.0.0.1:{}/ws", self.port)
    }

    fn get(&self, target: &str) -> Resp {
        request(&self.addr(), "GET", target)
    }

    fn method(&self, method: &str, target: &str) -> Resp {
        request(&self.addr(), method, target)
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 本物のバイナリを立て、`/healthz` が 200 を返すまで待つ。
fn start_view(upstream: &str, envs: &[(&str, String)]) -> View {
    for _ in 0..8 {
        let port = free_port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno-view"));
        cmd.env("VIEW_PORT", port.to_string())
            .env("VIEW_UPSTREAM", upstream)
            // 再接続ループを短くして、テスト終了時に子プロセスが待たないようにする。
            .env("VIEW_UPSTREAM_RECONNECT_MS", "25")
            .env_remove("VIEW_CAPTURE")
            .env_remove("VIEW_REPLAY")
            .env_remove("VIEW_TOKENIZER")
            .env_remove("VIEW_RECORD")
            .env_remove("VIEW_TRACE_DIR")
            .env_remove("VIEW_API_TIMEOUT_MS")
            .env_remove("VIEW_PROXY_MAX_BODY")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("spawn denno-view binary");

        let addr = format!("127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break; // bind 失敗などで即終了した個体
            }
            if let Some(r) = try_probe(&addr) {
                if r.status == 200 {
                    return View { child, port };
                }
                break; // 別プロセスが応答している — このポートは捨てる
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("denno-view did not serve /healthz on any candidate port");
}

// ───────────────────────── 共通の検証 ─────────────────────────

fn assert_security_headers(r: &Resp, what: &str) {
    assert_eq!(
        r.header("content-security-policy"),
        Some(CSP_POLICY),
        "{what}: CSP が既存ポリシーから変わっている (弱体化の疑い)"
    );
    assert_eq!(
        r.header("x-content-type-options"),
        Some("nosniff"),
        "{what}: x-content-type-options が nosniff でない"
    );
    assert_eq!(
        r.header("referrer-policy"),
        Some(REFERRER_POLICY),
        "{what}: referrer-policy が {REFERRER_POLICY} でない"
    );
}

/// 4xx は公開キャッシュ不可。Cache-Control を出すなら no-store のみ。
fn assert_not_publicly_cacheable(r: &Resp, what: &str) {
    let cc = r.header("cache-control").unwrap_or("").to_ascii_lowercase();
    assert!(
        !cc.contains("public") && !cc.contains("max-age"),
        "{what}: 4xx を公開キャッシュ可能にしてはいけない: {cc:?}"
    );
    if !cc.is_empty() {
        assert!(
            cc.contains("no-store"),
            "{what}: 4xx のキャッシュ指示は no-store のみ: {cc:?}"
        );
    }
}

/// 本文に内部パス・OS エラー・panic の痕跡が無いこと。
fn assert_no_leak(r: &Resp, what: &str, extra: &[&str]) {
    let body = r.text();
    let mut needles = vec![
        "panicked at",
        "RUST_BACKTRACE",
        "No such file",
        "Permission denied",
        "Too many levels",
        "os error",
        "/tmp/",
    ];
    needles.extend_from_slice(extra);
    for needle in needles {
        assert!(
            !body.contains(needle),
            "{what}: 本文が {needle:?} を含む: {body:?}"
        );
    }
    for (k, v) in &r.headers {
        for needle in extra {
            assert!(
                !v.contains(needle),
                "{what}: ヘッダ {k} が {needle:?} を含む: {v:?}"
            );
        }
    }
}

// ───────────────────────── 1. 下流 WS クライアントの乱用 ─────────────────────────

#[derive(Clone)]
struct BurstMock {
    /// テストが送る ns を順に frame 化して流す。接続時に 1 度だけ取り出す。
    rx: Arc<Mutex<Option<mpsc::UnboundedReceiver<u64>>>>,
}

fn server_info() -> Vec<u8> {
    Frame::ServerInfo {
        model: "mock-4719".into(),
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
        prompt_tokens: 1,
        ns,
        tokens: vec![7],
    }
    .encode()
}

async fn burst_ws(ws: WebSocketUpgrade, State(st): State<BurstMock>) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        // 新規下流クライアントへ渡るスナップショットの素。
        if socket
            .send(AxumMessage::Binary(server_info()))
            .await
            .is_err()
        {
            return;
        }
        let rx = st.rx.lock().expect("mock state").take();
        let Some(mut rx) = rx else { return };
        while let Some(ns) = rx.recv().await {
            if socket.send(AxumMessage::Binary(prefill(ns))).await.is_err() {
                return;
            }
        }
        // テストが終わるまで接続を保つ。
        while let Some(Ok(_)) = socket.recv().await {}
    })
}

async fn serve_mock(router: Router) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().unwrap().port();
    let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    port
}

/// `target_ns` の Prefill が来るまで読む。来たら true、時間切れは false。
/// それ以外のフレーム (スナップショット等) は読み飛ばすが、中継された
/// バイナリは必ずデコードできること (壊れたバイト列を流していない) を確認する。
async fn wait_for_prefill_ns(
    client: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    target_ns: u64,
    within: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + within;
    loop {
        let msg = match tokio::time::timeout_at(deadline, client.next()).await {
            Ok(Some(Ok(m))) => m,
            _ => return false,
        };
        if let WsMessage::Binary(bin) = msg {
            let f = Frame::decode(&bin).expect("relayed frame must decode");
            if let Frame::Prefill { ns, .. } = f {
                if ns == target_ns {
                    return true;
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ws_client_abuse_keeps_relay_and_subscribers_healthy() {
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<u64>();
    let state = BurstMock {
        rx: Arc::new(Mutex::new(Some(cmd_rx))),
    };
    let mock_port = serve_mock(
        Router::new()
            .route("/v1/telemetry/ws", get(burst_ws))
            .with_state(state),
    )
    .await;

    let mut view = start_view(&format!("ws://127.0.0.1:{mock_port}/v1/telemetry/ws"), &[]);

    // 正常な下流クライアント。購読が確立するまでプローブ ns を 1 枚ずつ送り、
    // 届いたことで「broadcast を購読済み」を確定させる (固定 sleep を使わない)。
    let (mut good, _) = tokio_tungstenite::connect_async(view.ws_url())
        .await
        .expect("connect good client");
    let mut subscribed = false;
    for attempt in 0..50u64 {
        let probe = 100_000 + attempt;
        cmd_tx.send(probe).expect("mock command channel");
        if wait_for_prefill_ns(&mut good, probe, Duration::from_millis(300)).await {
            subscribed = true;
            break;
        }
    }
    assert!(subscribed, "good client never received a relayed frame");

    // 乱用クライアント: 巨大バイナリ / 壊れた JSON / 空フレーム / ping 洪水を
    // 送り、Close ハンドシェイク無しで TCP を切る。
    {
        let (mut bad, _) = tokio_tungstenite::connect_async(view.ws_url())
            .await
            .expect("connect bad client");
        bad.send(WsMessage::Binary(vec![0xABu8; 2 * 1024 * 1024]))
            .await
            .expect("huge binary frame");
        bad.send(WsMessage::Text("{\"not\":\"valid json".into()))
            .await
            .expect("malformed json text");
        bad.send(WsMessage::Binary(Vec::new()))
            .await
            .expect("empty binary frame");
        bad.send(WsMessage::Text(String::new()))
            .await
            .expect("empty text frame");
        for _ in 0..256 {
            bad.send(WsMessage::Ping(Vec::new()))
                .await
                .expect("ping flood");
        }
        // Close を送らずに drop = 突然の TCP 切断。
        drop(bad);
    }

    // 乱用の後でも、正常クライアントへ 64 枚が順序どおり全部届く。
    const N: u64 = 64;
    for ns in 1..=N {
        cmd_tx.send(ns).expect("mock command channel");
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    let mut last = 0u64;
    let mut seen = 0u64;
    while last < N {
        let msg = tokio::time::timeout_at(deadline, good.next())
            .await
            .expect("乱用後にフレームが届かない")
            .expect("下流 WS が閉じた")
            .expect("下流 WS メッセージエラー");
        if let WsMessage::Binary(bin) = msg {
            match Frame::decode(&bin).expect("relayed frame must decode") {
                Frame::Prefill { ns, .. } if (1..=N).contains(&ns) => {
                    assert!(ns > last, "フレーム順序が壊れた: last={last} ns={ns}");
                    last = ns;
                    seen += 1;
                }
                _ => {}
            }
        }
    }
    assert_eq!(seen, N, "乱用後に中継された Prefill の枚数が足りない");

    // 本体は生存し、統計も進んでいる。
    assert!(view.alive(), "下流クライアントの乱用で denno-view が落ちた");
    let status = view.get("/status");
    assert_eq!(status.status, 200);
    let j: serde_json::Value = serde_json::from_str(&status.text()).expect("/status JSON");
    assert_eq!(j["status"], "ok");
    assert!(
        j["frames"].as_u64().unwrap_or(0) >= N,
        "/status の frames が進んでいない: {}",
        j["frames"]
    );
    assert_security_headers(&status, "GET /status after ws abuse");

    // 切断後に新しいクライアントが普通に接続できる (購読状態の解放)。
    let (fresh, _) = tokio_tungstenite::connect_async(view.ws_url())
        .await
        .expect("新規クライアントが乱用後に接続できない");
    drop(fresh);
    assert_eq!(view.get("/healthz").status, 200);
}

// ───────────────────────── 2. アップグレード途中の切断 ─────────────────────────

#[test]
fn ws_abrupt_tcp_close_mid_handshake_leaves_server_healthy() {
    let mut view = start_view("ws://127.0.0.1:1/v1/telemetry/ws", &[]);

    // (a) ヘッダが途中で終わる (空行も Sec-WebSocket-Key も無い)。
    {
        let mut s = TcpStream::connect(view.addr()).expect("connect partial handshake");
        s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(
            b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n",
        )
        .unwrap();
        s.flush().unwrap();
        drop(s);
    }
    // (b) ヘッダは揃っているが key が不正で、応答を読まずに切断。
    {
        let mut s = TcpStream::connect(view.addr()).expect("connect bad key");
        s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(
            b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: not-base64!!\r\n\r\n",
        )
        .unwrap();
        s.flush().unwrap();
        drop(s);
    }
    // (c) 正しい形だが、101 を読む前に切断。
    {
        let mut s = TcpStream::connect(view.addr()).expect("connect full handshake");
        s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(
            b"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .unwrap();
        s.flush().unwrap();
        drop(s);
    }

    // 本体は生存し、その後の正常なアップグレードが成功する。
    assert!(
        view.alive(),
        "ハンドシェイク途中の切断で denno-view が落ちた"
    );
    assert_eq!(view.get("/healthz").status, 200);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let url = view.ws_url();
    rt.block_on(async move {
        let ok = tokio::time::timeout(
            Duration::from_secs(15),
            tokio_tungstenite::connect_async(url),
        )
        .await
        .expect("アップグレードがタイムアウト")
        .expect("正常な WS アップグレードが失敗した");
        drop(ok);
    });
    assert_eq!(view.get("/healthz").status, 200);
}

// ───────────────────────── 3. トレース内容の境界 ─────────────────────────

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Scratch {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "denno-view-4719-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).expect("create scratch dir");
        Scratch { root }
    }

    fn traces(&self) -> PathBuf {
        let p = self.root.join("traces");
        std::fs::create_dir_all(&p).expect("create trace dir");
        p
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.traces().join(name);
        std::fs::write(&p, bytes).expect("write trace");
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[test]
fn trace_payload_edges_fail_closed_without_leaking_paths() {
    const MIB: usize = 1 << 20;
    let scratch = Scratch::new("payload");
    let traces = scratch.traces();

    let truncated = b"{\"seq\":1}\n{\"seq\":2}".to_vec();
    scratch.write("truncated.jsonl", &truncated);
    scratch.write("badutf8.jsonl", b"{\"a\":\"\xff\xfe\"}\n");
    // 1 MiB ちょうどは通す。1 MiB + 1 は 413。
    let mut exact = vec![b'a'; MIB];
    exact.push(b'\n');
    scratch.write("exact1mib.jsonl", &exact);
    let mut over = vec![b'a'; MIB + 1];
    over.push(b'\n');
    scratch.write("over1mib.jsonl", &over);
    // 64 MiB + 1 のスパースファイルはメタデータ段階で 413 (読み出さない)。
    {
        let p = traces.join("huge.jsonl");
        let f = std::fs::File::create(&p).expect("create huge");
        f.set_len((64u64 << 20) + 1).expect("set_len huge");
    }

    let mut view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );
    let trace_dir = traces.display().to_string();
    let extra = [trace_dir.as_str()];

    // 切り詰め (改行なし末尾) は 200 で、バイト列をそのまま返す。
    let r = view.get("/traces/truncated.jsonl");
    assert_eq!(r.status, 200, "切り詰め JSONL はそのまま返す契約");
    assert_eq!(
        r.header("content-type"),
        Some("application/x-ndjson; charset=utf-8")
    );
    assert_eq!(r.header("cache-control"), Some("no-store"));
    assert_eq!(r.body, truncated, "切り詰めを勝手に補正している");
    assert_security_headers(&r, "truncated.jsonl");
    assert_no_leak(&r, "truncated.jsonl", &extra);

    // 非 UTF-8 は 400。
    let r = view.get("/traces/badutf8.jsonl");
    assert_eq!(r.status, 400, "非 UTF-8 トレースは 400");
    assert_eq!(
        r.header("content-type"),
        Some("application/json; charset=utf-8")
    );
    assert_not_publicly_cacheable(&r, "badutf8.jsonl");
    assert_security_headers(&r, "badutf8.jsonl");
    assert_no_leak(&r, "badutf8.jsonl", &extra);
    assert!(r.text().contains("not valid UTF-8"), "本文: {}", r.text());

    // ちょうど 1 MiB の行は通す。
    let r = view.get("/traces/exact1mib.jsonl");
    assert_eq!(r.status, 200, "1 MiB ちょうどの行は境界内");
    assert_eq!(r.body.len(), MIB + 1);
    assert_security_headers(&r, "exact1mib.jsonl");

    // 1 MiB + 1 の行は 413。
    let r = view.get("/traces/over1mib.jsonl");
    assert_eq!(r.status, 413, "1 MiB 超の行は 413");
    assert_eq!(
        r.header("content-type"),
        Some("application/json; charset=utf-8")
    );
    assert_not_publicly_cacheable(&r, "over1mib.jsonl");
    assert_security_headers(&r, "over1mib.jsonl");
    assert_no_leak(&r, "over1mib.jsonl", &extra);
    assert!(r.text().contains("1 MiB"), "本文: {}", r.text());

    // 64 MiB 超のファイルは 413 (読み出し前のメタデータ判定)。
    let started = Instant::now();
    let r = view.get("/traces/huge.jsonl");
    assert_eq!(r.status, 413, "64 MiB 超のファイルは 413");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "巨大ファイルを読み出している疑い: {:?}",
        started.elapsed()
    );
    assert_not_publicly_cacheable(&r, "huge.jsonl");
    assert_security_headers(&r, "huge.jsonl");
    assert_no_leak(&r, "huge.jsonl", &extra);
    assert!(r.text().contains("64 MiB"), "本文: {}", r.text());

    assert!(view.alive());
    assert_eq!(view.get("/healthz").status, 200);
}

// ───────────────────────── 4. 取得中の回転 / 削除 ─────────────────────────

#[test]
fn trace_rotation_and_deletion_during_requests_stay_bounded() {
    let scratch = Scratch::new("rotate");
    let traces = scratch.traces();
    let live = traces.join("live.jsonl");
    let a = b"{\"gen\":\"A\"}\n".to_vec();
    let b = b"{\"gen\":\"B\"}\n".to_vec();
    std::fs::write(&live, &a).expect("seed live trace");

    let mut view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );
    let addr = view.addr();
    let trace_dir = traces.display().to_string();
    let extra = [trace_dir.as_str()];

    // 4a. 原子的 rename による回転。書き手と読み手をチャネルで交互に進めるので、
    //     「回転直後の完全な内容」だけが見えることを決定的に確かめられる。
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let live_w = live.clone();
    let a_w = a.clone();
    let b_w = b.clone();
    let writer = std::thread::spawn(move || {
        for i in 0..200u32 {
            let tmp = live_w.with_extension(format!("tmp{i}"));
            let body = if i % 2 == 0 { &b_w } else { &a_w };
            std::fs::write(&tmp, body).expect("write tmp");
            std::fs::rename(&tmp, &live_w).expect("atomic rename");
            done_tx.send(()).expect("signal rotation");
            go_rx.recv().expect("wait for reader");
        }
    });
    for _ in 0..200 {
        done_rx.recv().expect("rotation signal");
        let r = request(&addr, "GET", "/traces/live.jsonl");
        assert_eq!(r.status, 200, "回転直後の取得は 200");
        assert!(
            r.body == a || r.body == b,
            "回転中に部分読み/混在が見えた: {:?}",
            r.body
        );
        assert_security_headers(&r, "rotating live.jsonl");
        assert_no_leak(&r, "rotating live.jsonl", &extra);
        go_tx.send(()).expect("release writer");
    }
    writer.join().expect("writer thread");

    // 4b. 削除 + 再作成を並行に浴びせる。応答は 200 (完全な A/B) か 404 のみ。
    //     開始は Barrier で揃え、固定 sleep は使わない。
    let stop = Arc::new(AtomicBool::new(false));
    let live_w2 = live.clone();
    let stop_w = stop.clone();
    let a_w2 = a.clone();
    let b_w2 = b.clone();
    let writer2 = std::thread::spawn(move || {
        let mut i = 0u32;
        while !stop_w.load(Ordering::Relaxed) {
            // 削除 (この窓では 404) → tmp に書く → 原子的 rename (完全な A/B)。
            // `std::fs::write` で直接 truncate すると 0 バイトの窓ができて
            // 「部分読み」と区別できないため、必ず rename で差し替える。
            let _ = std::fs::remove_file(&live_w2);
            let tmp = live_w2.with_extension(format!("w2-{i}"));
            let body = if i % 2 == 0 { &a_w2 } else { &b_w2 };
            let _ = std::fs::write(&tmp, body);
            let _ = std::fs::rename(&tmp, &live_w2);
            i = i.wrapping_add(1);
        }
        // 最後は必ず存在させておく。
        let _ = std::fs::write(&live_w2, &a_w2);
    });

    let readers = 2usize;
    let barrier = Arc::new(Barrier::new(readers + 1));
    let mut handles = Vec::new();
    for _ in 0..readers {
        let addr = addr.clone();
        let barrier = barrier.clone();
        let a = a.clone();
        let b = b.clone();
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let mut ok = 0usize;
            let mut not_found = 0usize;
            for _ in 0..400 {
                let r = request(&addr, "GET", "/traces/live.jsonl");
                match r.status {
                    200 => {
                        assert!(
                            r.body == a || r.body == b,
                            "削除/再作成中に部分読みが見えた: {:?}",
                            r.body
                        );
                        assert_security_headers(&r, "churning live.jsonl");
                        ok += 1;
                    }
                    404 => {
                        assert_not_publicly_cacheable(&r, "churning 404");
                        assert_security_headers(&r, "churning 404");
                        not_found += 1;
                    }
                    other => panic!("回転/削除中に想定外の status: {other}"),
                }
            }
            (ok, not_found)
        }));
    }
    barrier.wait();
    // 読み手が終わるのを待ってから書き手を止める (回転は読み手の間ずっと続く)。
    let mut total_ok = 0usize;
    for h in handles {
        let (ok, _) = h.join().expect("reader thread");
        total_ok += ok;
    }
    stop.store(true, Ordering::Relaxed);
    writer2.join().expect("writer2 thread");
    assert!(total_ok > 0, "並行取得で 200 が 1 件も無い");

    assert!(view.alive(), "回転/削除の並行取得で denno-view が落ちた");
    assert_eq!(view.get("/healthz").status, 200);
}

// ───────────────────────── 5. メソッド / パス正規化 ─────────────────────────

#[test]
fn method_and_path_edges_preserve_security_headers() {
    let scratch = Scratch::new("methods");
    let traces = scratch.traces();
    scratch.write("ok.jsonl", b"{\"a\":1}\n");

    let view = start_view(
        "ws://127.0.0.1:1/v1/telemetry/ws",
        &[("VIEW_TRACE_DIR", traces.display().to_string())],
    );
    let trace_dir = traces.display().to_string();
    let extra = [trace_dir.as_str()];

    // 5a. 非 /api ルートは PUT/PATCH/DELETE/OPTIONS を 405 で拒否し、ヘッダを保つ。
    let get_only = [
        "/",
        "/status",
        "/healthz",
        "/2d",
        "/3d",
        "/ws",
        "/events",
        "/traces",
        "/traces/ok.jsonl",
        "/chat",
        "/vendor/three.module.js",
        "/frames.mjs",
        "/reconnect.mjs",
        "/tokenizer.json",
        "/replay",
        "/capture.bin",
    ];
    for method in ["PUT", "PATCH", "DELETE", "OPTIONS"] {
        for target in get_only {
            let r = view.method(method, target);
            assert_eq!(r.status, 405, "{method} {target}: 405 でない");
            let allow = r
                .header("allow")
                .unwrap_or_else(|| panic!("{method} {target}: Allow ヘッダが無い"));
            assert!(
                !allow.split(',').any(|m| m.trim() == method),
                "{method} {target}: Allow が拒否したメソッドを含む: {allow:?}"
            );
            assert_eq!(
                r.header("cache-control"),
                Some("no-store"),
                "{method} {target}: 405 の Cache-Control は no-store"
            );
            assert_security_headers(&r, &format!("{method} {target}"));
            assert_no_leak(&r, &format!("{method} {target}"), &extra);
        }
    }

    // /api/* は PUT/PATCH/DELETE/OPTIONS を上流へ中継する (上流は閉じたポートなので
    // 502)。TRACE は allowlist 外で 405。どちらもヘッダを保つ。
    for method in ["PUT", "PATCH", "DELETE", "OPTIONS"] {
        let r = view.method(method, "/api/v1/x");
        assert_eq!(r.status, 502, "{method} /api/v1/x: 上流へ中継されていない");
        assert_eq!(r.header("cache-control"), Some("no-store"));
        assert_security_headers(&r, &format!("{method} /api/v1/x"));
        assert_no_leak(&r, &format!("{method} /api/v1/x"), &extra);
    }
    let r = view.method("TRACE", "/api/v1/x");
    assert_eq!(r.status, 405, "TRACE /api/v1/x: 405 でない");
    assert_security_headers(&r, "TRACE /api/v1/x");
    assert_no_leak(&r, "TRACE /api/v1/x", &extra);

    // 5b. パス正規化の境界。マウント範囲外へ抜けず、5xx も出さない。
    //     /api の `%2e%2e` は 400、/traces の `..` は 400、`/../` や `//` は
    //     axum のルーティングで 404 になり、いずれも security ヘッダを保つ。
    let cases: &[(&str, &[u16])] = &[
        ("/../healthz", &[404]),
        ("/%2e%2e/healthz", &[404]),
        ("//healthz", &[404]),
        ("/traces/../healthz", &[400]),
        ("/traces/%2e%2e/healthz", &[400]),
        ("/traces/%2e%2e%2fhealthz", &[400]),
        ("/traces//ok.jsonl", &[400]),
        ("/traces/..%2fhealthz", &[400]),
        ("/api/../healthz", &[400]),
        ("/api/%2e%2e/healthz", &[400]),
        ("/api/%2e%2e%2fv1/x", &[400]),
    ];
    for (target, expected) in cases {
        let r = view.get(target);
        assert!(
            expected.contains(&r.status),
            "GET {target}: status {} は想定外 (期待 {expected:?})",
            r.status
        );
        assert!(r.status < 500, "GET {target}: 5xx を返した");
        assert_security_headers(&r, &format!("GET {target}"));
        assert_no_leak(&r, &format!("GET {target}"), &extra);
    }
    // `/api/%2e%2e/healthz` が healthz 本文 (200) に化けていないこと。
    let r = view.get("/api/%2e%2e/healthz");
    assert_eq!(r.status, 400);
    assert!(
        !r.text().contains("\"service\":\"denno-view\""),
        "/api の dot-segment がマウント外の healthz に解決された"
    );

    // 正常系が壊れていない。
    assert_eq!(view.get("/healthz").status, 200);
    assert_eq!(view.get("/traces/ok.jsonl").status, 200);
    assert_eq!(view.get("/").status, 200);
}
