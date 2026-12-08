//! task 4934: denno-server の HTTP/SSE 経路に対する敵対的 CPU 監査。
//!
//! 既存の監査との分担:
//! - `body_limit_946` / `body_limit_edge_1154` / `body_limit_proto_edge_2249` /
//!   `body_limit_chunked_edge_2509`: 上限ちょうど / +1 byte の受理・拒否と
//!   413 封筒、Content-Length 有無、不正 UTF-8 本文。
//! - `bad_request_matrix_3589`: 本文の型・欠落・深いネストの 400 行列。
//! - `client_disconnect_3839` / `shutdown_inflight_3599`: 実ソケット切断と
//!   drain の行列。
//!
//! 本ファイルはそれらを繰り返さず、**境界の外側**だけを固定する:
//!
//! 1. 本文の後ろに残るバイト列 (JSON の trailing garbage / NUL) が 400 になり、
//!    内部パスやスタックトレースを漏らさないこと。
//! 2. 極端に深いネスト (20 万段) がスタックを食い潰さず 400 で弾かれること。
//! 3. ヘッダの不正 UTF-8 (obs-text) でパニックせず、封筒が崩れないこと。
//! 4. Content-Length を持たない / 嘘の Content-Length を持つ **無限ストリーム**
//!    が、上限 + 1 チャンク程度で打ち切られ 413 になること (RAM に読み切らない)。
//! 5. 宣言長だけで上限を超える要求は本文を消費せずに 413 になること。
//! 6. ヘッダ送信前 / 本文送信中 / SSE 配信中のクライアント切断で、
//!    `in_flight` / `pending` / KV スロットが漏れず、後続要求が成功すること。
//! 7. 有効・キャンセル・不正パス・未対応メソッド・壊れた JSON・過大本文を
//!    同時に混ぜたバーストでも封筒が厳格で、内部情報を漏らさず、drain が
//!    きれいに完了すること。
//!
//! CPU のみ。実モデルは使わず、`forward` が短い sleep を挟む合成モデル。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";

/// 1 応答を待つ上限 (ハング検出専用)。
const IO_TIMEOUT: Duration = Duration::from_secs(20);

/// 会計が idle に戻るのを待つ上限。
const IDLE_TIMEOUT: Duration = Duration::from_secs(15);

/// 1 forward あたりの sleep。切断テストで「切断しなければ完走しない」長さを作る。
const DELAY_MS: u64 = 3;

/// 切断しなければテスト中に終わらない生成長 (ctx でクランプされる)。
const LONG_TOKENS: usize = 400;

/// 合成モデルのコンテキスト長。
const CTX: usize = 256;

// ---------------------------------------------------------------------------
// 合成バックエンド
// ---------------------------------------------------------------------------

/// EOS を出さず、forward ごとに短く sleep するモデル。`forwards` で
/// 「切断後に生成が止まった」ことを観測する。
struct SlowModel {
    ctx: usize,
    forwards: Arc<AtomicUsize>,
}

impl Model for SlowModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.forwards.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(DELAY_MS));
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
}

struct Harness {
    state: Arc<AppState>,
    forwards: Arc<AtomicUsize>,
}

fn harness() -> Harness {
    let forwards = Arc::new(AtomicUsize::new(0));
    let model = Box::new(SlowModel {
        ctx: CTX,
        forwards: forwards.clone(),
    });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 32);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    Harness { state, forwards }
}

impl Harness {
    fn app(&self, max_body_bytes: usize) -> Router {
        denno_server::router_with_body_limit(
            self.state.clone(),
            CorsConfig::default(),
            RateLimiter::disabled(),
            max_body_bytes,
        )
    }

    async fn serve(&self, max_body_bytes: usize) -> std::net::SocketAddr {
        let app = self.app(max_body_bytes);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        addr
    }
}

// ---------------------------------------------------------------------------
// 経路 / 封筒
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Anthropic,
    OpenAi,
    Ollama,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Messages,
    ChatCompletions,
    Completions,
    OllamaChat,
    OllamaGenerate,
}

const ROUTES: [Route; 5] = [
    Route::Messages,
    Route::ChatCompletions,
    Route::Completions,
    Route::OllamaChat,
    Route::OllamaGenerate,
];

impl Route {
    fn path(self) -> &'static str {
        match self {
            Route::Messages => "/v1/messages",
            Route::ChatCompletions => "/v1/chat/completions",
            Route::Completions => "/v1/completions",
            Route::OllamaChat => "/api/chat",
            Route::OllamaGenerate => "/api/generate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Route::Messages => "anthropic/messages",
            Route::ChatCompletions => "openai/chat",
            Route::Completions => "openai/completions",
            Route::OllamaChat => "ollama/chat",
            Route::OllamaGenerate => "ollama/generate",
        }
    }

    fn style(self) -> Style {
        match self {
            Route::Messages => Style::Anthropic,
            Route::ChatCompletions | Route::Completions => Style::OpenAi,
            Route::OllamaChat | Route::OllamaGenerate => Style::Ollama,
        }
    }

    fn body(self, stream: bool, max_tokens: usize) -> Vec<u8> {
        let v = match self {
            Route::Messages | Route::ChatCompletions => json!({
                "model": CANONICAL,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2"}],
            }),
            Route::Completions => json!({
                "model": CANONICAL,
                "prompt": "t0 t1 t2",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
            }),
            Route::OllamaChat => json!({
                "model": CANONICAL,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0 t1 t2"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
            Route::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": "t0 t1 t2",
                "stream": stream,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
            }),
        };
        serde_json::to_vec(&v).unwrap()
    }
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない ({e}): {:?}", self.text()))
    }

    fn content_type(&self) -> String {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    /// 封筒がプロトコルごとの形をしていて、内部情報を漏らしていないこと。
    fn assert_error_envelope(&self, route: Route, status: StatusCode, ctx: &str) {
        assert_eq!(
            self.status,
            status,
            "{ctx} {}: body = {}",
            route.label(),
            self.text()
        );
        assert!(
            self.content_type().starts_with("application/json"),
            "{ctx} {}: content-type = {:?}",
            route.label(),
            self.content_type()
        );
        let v = self.json();
        match route.style() {
            Style::Anthropic => {
                assert_eq!(v["type"], "error", "{ctx}: body = {v}");
                assert!(v["error"]["type"].is_string(), "{ctx}: body = {v}");
                assert!(v["error"]["message"].is_string(), "{ctx}: body = {v}");
            }
            Style::OpenAi => {
                assert!(v["error"].is_object(), "{ctx}: body = {v}");
                assert!(v["error"]["message"].is_string(), "{ctx}: body = {v}");
                assert!(v["error"]["type"].is_string(), "{ctx}: body = {v}");
            }
            Style::Ollama => {
                assert!(v["error"].is_string(), "{ctx}: body = {v}");
            }
        }
        assert_no_internal_leak(&self.text(), ctx);
    }
}

/// 内部パス / スタックトレース / デバッグ表現の漏洩を検出する。
fn assert_no_internal_leak(body: &str, ctx: &str) {
    for needle in [
        "src/",
        ".rs:",
        "/work/",
        "/home/",
        "panicked",
        "RUST_BACKTRACE",
        "stack backtrace",
        "denno_server::",
        "denno_engine::",
        "thread '",
    ] {
        assert!(
            !body.contains(needle),
            "{ctx}: 応答に内部情報 {needle:?} が漏れている: {body}"
        );
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = tokio::time::timeout(IO_TIMEOUT, app.clone().oneshot(req))
        .await
        .expect("応答ヘッダが返らない")
        .expect("router が失敗した");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = tokio::time::timeout(IO_TIMEOUT, resp.into_body().collect())
        .await
        .expect("本文が読み切れない")
        .expect("本文の収集に失敗")
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

fn post_json(path: &str, body: Vec<u8>) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap()
}

/// `chunks` 個の `chunk_len` byte チャンクを流すストリーム。`Some(n)` なら
/// n チャンクで止まり、`None` なら受信側が閉じるまで無限に流す。
/// `produced` は送信に成功した byte 数 (受信側が drop したら止まる)。
fn streaming_body(
    chunk_len: usize,
    chunks: Option<usize>,
    produced: Arc<AtomicUsize>,
) -> (Body, tokio::task::JoinHandle<()>) {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let chunk = Bytes::from(vec![b'a'; chunk_len]);
    let handle = tokio::spawn(async move {
        let mut sent = 0usize;
        loop {
            if let Some(n) = chunks {
                if sent >= n {
                    break;
                }
            }
            if tx.send(Ok(chunk.clone())).await.is_err() {
                break;
            }
            produced.fetch_add(chunk_len, Ordering::SeqCst);
            sent += 1;
            tokio::task::yield_now().await;
        }
    });
    (Body::from_stream(ReceiverStream::new(rx)), handle)
}

// ---------------------------------------------------------------------------
// 観測
// ---------------------------------------------------------------------------

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

async fn wait_idle(state: &AppState, ctx: &str) {
    let deadline = Instant::now() + IDLE_TIMEOUT;
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "{ctx}: {IDLE_TIMEOUT:?} 以内に会計が 0 に戻らない (in_flight = {} / pending = {})",
        state.scheduler.in_flight(),
        state.scheduler.pending()
    );
}

fn assert_idle(state: &AppState, ctx: &str) {
    assert_eq!(state.scheduler.in_flight(), 0, "{ctx}: in_flight が残る");
    assert_eq!(state.scheduler.pending(), 0, "{ctx}: pending が残る");
    assert_eq!(slot_busy(state), 0, "{ctx}: KV スロットが busy のまま");
    assert_eq!(slot_reserved(state), 0, "{ctx}: KV 予約が残る");
}

async fn followup_ok(addr: std::net::SocketAddr, ctx: &str) {
    let body = Route::Messages.body(false, 8);
    let mut s = post_raw(addr, Route::Messages.path(), &body).await;
    let mut buf = Vec::new();
    tokio::time::timeout(IO_TIMEOUT, s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("{ctx}: 後続要求が返らない"))
        .unwrap();
    let text = String::from_utf8_lossy(&buf);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "{ctx}: 後続要求が 200 でない: {text}"
    );
    let body = text.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    let v: Value = serde_json::from_str(body)
        .unwrap_or_else(|e| panic!("{ctx}: 後続応答が JSON でない ({e}): {text}"));
    assert!(v.get("error").is_none(), "{ctx}: 後続応答に error: {text}");
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 クライアント
// ---------------------------------------------------------------------------

async fn post_raw(addr: std::net::SocketAddr, path: &str, body: &[u8]) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body).await.unwrap();
    s.flush().await.unwrap();
    s
}

/// ヘッダだけ送って本文を送らない (切断は呼び出し側)。
async fn post_headers_only(
    addr: std::net::SocketAddr,
    path: &str,
    declared_len: usize,
) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {declared_len}\r\nConnection: close\r\n\r\n"
    );
    s.write_all(head.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

/// 最初の SSE / NDJSON イベントが届くまで読む。ヘッダ終端より後ろの本文に
/// 区切り (`\n\n` / `\n`) が 1 つ以上現れたら返す。
async fn read_first_event(s: &mut TcpStream, delim: &str) -> String {
    let mut buf = String::new();
    let mut tmp = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let body_started = buf.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        if body_started.matches(delim).count() >= 1 {
            return buf;
        }
        let remain = deadline.saturating_duration_since(Instant::now());
        assert!(!remain.is_zero(), "最初のイベントが届かない: {buf:?}");
        match tokio::time::timeout(remain, s.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => return buf,
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. trailing bytes / 深いネスト / 不正ヘッダ (in-process)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn trailing_bytes_after_json_are_rejected_on_all_protocols() {
    let h = harness();
    let app = h.app(1024 * 1024);
    for route in ROUTES {
        let valid = route.body(false, 4);
        let mut cases: Vec<(&str, Vec<u8>)> = vec![
            ("garbage", [valid.clone(), b"garbage".to_vec()].concat()),
            ("second_object", [valid.clone(), b"{}".to_vec()].concat()),
            ("nul", [valid.clone(), vec![0u8]].concat()),
            (
                "whitespace_nul",
                [valid.clone(), b"\n\t\x00".to_vec()].concat(),
            ),
        ];
        // 途中の NUL は JSON 文字列の外では構文エラー。
        let mut mid_nul = valid.clone();
        mid_nul.insert(valid.len() / 2, 0);
        cases.push(("mid_nul", mid_nul));
        for (label, body) in cases {
            let ctx = format!("{label}/{}", route.label());
            let reply = send(&app, post_json(route.path(), body)).await;
            reply.assert_error_envelope(route, StatusCode::BAD_REQUEST, &ctx);
        }
    }
    assert_idle(&h.state, "trailing bytes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extremely_deep_json_is_400_not_a_stack_overflow() {
    let h = harness();
    let app = h.app(1024 * 1024);
    // serde_json の再帰上限 (128) で早期に弾かれる。深さ 20 万でも本文は
    // 400 KB 程度なので、本文上限の内側で「構文エラー」として落ちる。
    let depth = 200_000;
    let nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    let started = Instant::now();
    for route in ROUTES {
        let reply = send(&app, post_json(route.path(), nested.clone().into_bytes())).await;
        reply.assert_error_envelope(
            route,
            StatusCode::BAD_REQUEST,
            &format!("deep/{}/{}", depth, route.label()),
        );
    }
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "深いネストの拒否に {:?} かかった (上限 10s)",
        started.elapsed()
    );
    assert_idle(&h.state, "deep json");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn invalid_utf8_headers_do_not_panic_or_break_envelopes() {
    let h = harness();
    let app = h.app(1024 * 1024);

    // Authorization に obs-text (0x80..=0xFF) を入れる。api_key = None なので
    // 認証は通るが、ヘッダのデコードで panic してはならない。
    let mut req = post_json(Route::Messages.path(), Route::Messages.body(false, 4));
    req.headers_mut().insert(
        header::AUTHORIZATION,
        axum::http::HeaderValue::from_bytes(b"Bearer \x80\xff\xfe").unwrap(),
    );
    let reply = send(&app, req).await;
    assert_eq!(
        reply.status,
        StatusCode::OK,
        "不正 UTF-8 の Authorization で 200 にならない: {}",
        reply.text()
    );

    // 未知ヘッダの不正 UTF-8 も無視され、通常どおり処理される。
    let mut req = post_json(Route::OllamaChat.path(), Route::OllamaChat.body(false, 4));
    req.headers_mut().insert(
        "x-adversarial-4934",
        axum::http::HeaderValue::from_bytes(b"\x80\x81\xff").unwrap(),
    );
    let reply = send(&app, req).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert!(reply.json().get("error").is_none(), "{}", reply.text());

    // Content-Type 自体が不正 UTF-8 でも、本文は Bytes 抽出器が受けるため
    // パニックせず通常応答になる (ヘッダを信頼して分岐していない)。
    let mut req = Request::builder()
        .method("POST")
        .uri(Route::Messages.path())
        .body(Body::from(Route::Messages.body(false, 4)))
        .unwrap();
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_bytes(b"application/\xffjson").unwrap(),
    );
    let reply = send(&app, req).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());

    assert_idle(&h.state, "invalid utf8 headers");
}

// ---------------------------------------------------------------------------
// 2. 上限の外側: 無限ストリーム / 宣言長だけ過大
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn infinite_chunked_body_is_cut_off_with_bounded_read() {
    let h = harness();
    const LIMIT: usize = 64 * 1024;
    const CHUNK: usize = 4096;
    let app = h.app(LIMIT);

    // Content-Length 無し (chunked) の無限ストリーム。
    let produced = Arc::new(AtomicUsize::new(0));
    let (body, producer) = streaming_body(CHUNK, None, produced.clone());
    let req = Request::builder()
        .method("POST")
        .uri(Route::Messages.path())
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .unwrap();
    let started = Instant::now();
    let reply = send(&app, req).await;
    let elapsed = started.elapsed();
    // 受信側が閉じたので producer は終了する。念のため中断もする。
    producer.abort();
    reply.assert_error_envelope(
        Route::Messages,
        StatusCode::PAYLOAD_TOO_LARGE,
        "infinite/chunked",
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "無限ストリームの打ち切りに {elapsed:?} かかった"
    );
    let observed = produced.load(Ordering::SeqCst);
    // 上限 + 数チャンクで止まること (無限に読んでいたらここで落ちる)。
    assert!(
        observed <= LIMIT + 8 * CHUNK,
        "無限ストリームを {observed} bytes 読んだ (上限 {LIMIT} + 8 chunk を超える)"
    );
    assert!(
        observed >= LIMIT,
        "上限に達する前に打ち切られた: {observed} bytes"
    );

    // 嘘の Content-Length (上限内) を持つ無限ストリームでも同じ。
    let produced = Arc::new(AtomicUsize::new(0));
    let (body, producer) = streaming_body(CHUNK, None, produced.clone());
    let req = Request::builder()
        .method("POST")
        .uri(Route::OllamaChat.path())
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, (CHUNK * 2).to_string())
        .body(body)
        .unwrap();
    let reply = send(&app, req).await;
    producer.abort();
    reply.assert_error_envelope(
        Route::OllamaChat,
        StatusCode::PAYLOAD_TOO_LARGE,
        "infinite/lying-length",
    );
    let observed = produced.load(Ordering::SeqCst);
    assert!(
        observed <= LIMIT + 8 * CHUNK,
        "嘘の Content-Length 付き無限ストリームを {observed} bytes 読んだ"
    );

    assert_idle(&h.state, "infinite chunked body");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn declared_oversize_is_rejected_without_consuming_body() {
    let h = harness();
    const LIMIT: usize = 64 * 1024;
    let app = h.app(LIMIT);

    // 宣言長だけ 1 GiB。本文は 1 byte も流さない producer を付ける。
    let produced = Arc::new(AtomicUsize::new(0));
    let (body, producer) = streaming_body(4096, None, produced.clone());
    let req = Request::builder()
        .method("POST")
        .uri(Route::Completions.path())
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, (1024u64 * 1024 * 1024).to_string())
        .body(body)
        .unwrap();
    let reply = send(&app, req).await;
    producer.abort();
    reply.assert_error_envelope(
        Route::Completions,
        StatusCode::PAYLOAD_TOO_LARGE,
        "declared/1GiB",
    );
    // producer は容量 1 のチャネルに最初の 1 チャンクを積むところまでは進める
    // (サーバが読んだかどうかとは無関係なテスト側のバッファ)。サーバが本文を
    // 読み始めれば 2 チャンク目以降も送れるので、1 チャンク以下なら
    // 「宣言長だけで拒否し、本文を消費していない」と言える。
    let observed = produced.load(Ordering::SeqCst);
    assert!(
        observed <= 4096,
        "宣言長だけで 413 にできる要求の本文を読んでいる ({observed} bytes 送信)"
    );
    assert!(
        reply.text().contains(&LIMIT.to_string()),
        "413 が実効上限を説明していない: {}",
        reply.text()
    );
    assert_idle(&h.state, "declared oversize");
}

// ---------------------------------------------------------------------------
// 3. 切断 (ヘッダ前 / 本文送信中 / SSE 配信中)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnect_before_headers_and_during_body_upload_leak_no_slot() {
    let h = harness();
    let addr = h.serve(1024 * 1024).await;

    // ヘッダを送らずに即切断。
    for _ in 0..8 {
        let s = TcpStream::connect(addr).await.unwrap();
        drop(s);
    }

    // ヘッダだけ送って本文を送らずに切断 (ハンドラは本文待ちの途中で drop される)。
    for route in ROUTES {
        let mut s = post_headers_only(addr, route.path(), 100_000).await;
        // 一部だけ送ってから切る (TCP の RST/FIN のどちらでもよい)。
        let _ = s.write_all(b"{\"model\":").await;
        drop(s);
    }

    wait_idle(&h.state, "disconnect during body upload").await;
    assert_idle(&h.state, "disconnect during body upload");
    followup_ok(addr, "disconnect during body upload").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnect_mid_sse_stops_generation_and_frees_slot() {
    let h = harness();
    let addr = h.serve(1024 * 1024).await;

    // Anthropic SSE: 最初のイベントを受けてからソケットを落とす。
    let mut s = post_raw(
        addr,
        Route::Messages.path(),
        &Route::Messages.body(true, LONG_TOKENS),
    )
    .await;
    let first = read_first_event(&mut s, "\n\n").await;
    assert!(
        first.starts_with("HTTP/1.1 200"),
        "SSE が 200 で始まらない: {first}"
    );
    assert!(
        first.contains("event:"),
        "SSE イベントが届いていない: {first}"
    );
    drop(s);

    wait_idle(&h.state, "mid-SSE disconnect").await;
    assert_idle(&h.state, "mid-SSE disconnect");

    // 切断後に生成が続いていないこと。
    let at_rest = h.forwards.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        h.forwards.load(Ordering::SeqCst),
        at_rest,
        "idle 復帰後も forward が増えている (生成が走り続けている)"
    );

    // Ollama NDJSON も同様。
    let mut s = post_raw(
        addr,
        Route::OllamaChat.path(),
        &Route::OllamaChat.body(true, LONG_TOKENS),
    )
    .await;
    let first = read_first_event(&mut s, "\n").await;
    assert!(
        first.starts_with("HTTP/1.1 200"),
        "NDJSON が 200 で始まらない: {first}"
    );
    drop(s);
    wait_idle(&h.state, "mid-NDJSON disconnect").await;
    assert_idle(&h.state, "mid-NDJSON disconnect");

    followup_ok(addr, "mid-stream disconnect").await;
}

// ---------------------------------------------------------------------------
// 4. 混在バースト + 厳格な封筒 + drain
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn mixed_burst_keeps_envelopes_strict_and_drains_cleanly() {
    let h = harness();
    const LIMIT: usize = 64 * 1024;
    let app = h.app(LIMIT);

    let mut tasks = Vec::new();

    // 有効 (stream / 非 stream)
    for route in ROUTES {
        for stream in [false, true] {
            let app = app.clone();
            let body = route.body(stream, 8);
            tasks.push(tokio::spawn(async move {
                let reply = send(&app, post_json(route.path(), body)).await;
                (format!("valid/{}/stream={stream}", route.label()), reply)
            }));
        }
    }
    // 即時キャンセル (join handle を abort)
    let mut cancelled = Vec::new();
    for route in ROUTES {
        let app = app.clone();
        let body = route.body(true, LONG_TOKENS);
        let h = tokio::spawn(async move {
            let _ = send(&app, post_json(route.path(), body)).await;
        });
        cancelled.push(h);
    }
    for h in cancelled {
        h.abort();
    }

    // 不正パス / 未対応メソッド
    for path in ["/v1/does-not-exist", "/", "/v1/messages/extra/deep"] {
        let app = app.clone();
        let path = path.to_string();
        tasks.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("GET")
                .uri(path.clone())
                .body(Body::empty())
                .unwrap();
            let reply = send(&app, req).await;
            (format!("unknown/{path}"), reply)
        }));
    }
    {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("GET")
                .uri("/v1/messages")
                .body(Body::empty())
                .unwrap();
            let reply = send(&app, req).await;
            ("method/GET messages".to_string(), reply)
        }));
    }
    {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("DELETE")
                .uri("/health")
                .body(Body::empty())
                .unwrap();
            let reply = send(&app, req).await;
            ("method/DELETE health".to_string(), reply)
        }));
    }

    // 壊れた JSON / 過大本文
    for (label, body) in [
        ("malformed/truncated", b"{\"model\":".to_vec()),
        ("malformed/binary", vec![0xff, 0xfe, 0x00, 0x01]),
        ("oversized/limit+1", vec![b'a'; LIMIT + 1]),
    ] {
        let app = app.clone();
        tasks.push(tokio::spawn(async move {
            let reply = send(&app, post_json("/v1/messages", body)).await;
            (label.to_string(), reply)
        }));
    }

    let mut valid_ok = 0usize;
    for t in tasks {
        let (label, reply) = t.await.expect("バースト中のタスクが panic した");
        if label.starts_with("valid/") {
            assert_eq!(reply.status, StatusCode::OK, "{label}: {}", reply.text());
            // ストリーミング本文は SSE / NDJSON なので JSON として解釈しない。
            if label.ends_with("stream=false") {
                assert!(
                    reply.json().get("error").is_none(),
                    "{label}: 正常応答に error: {}",
                    reply.text()
                );
            } else {
                assert!(!reply.body.is_empty(), "{label}: ストリーム本文が空");
                let text = reply.text();
                assert!(
                    !text.contains("\"type\":\"error\"") && !text.contains("\"error\""),
                    "{label}: ストリームに error が混ざった: {text}"
                );
            }
            valid_ok += 1;
        } else if label.starts_with("unknown/") {
            // 404 / 405 はパスに依らず OpenAI 形式の封筒 (task 916/3144)。
            reply.assert_error_envelope(Route::ChatCompletions, StatusCode::NOT_FOUND, &label);
            let v = reply.json();
            assert_eq!(v["error"]["code"], "unknown_route", "{label}: {v}");
        } else if label.starts_with("method/") {
            reply.assert_error_envelope(
                Route::ChatCompletions,
                StatusCode::METHOD_NOT_ALLOWED,
                &label,
            );
            let v = reply.json();
            assert_eq!(v["error"]["code"], "method_not_allowed", "{label}: {v}");
            assert!(
                reply.headers.get(header::ALLOW).is_some(),
                "{label}: 405 に Allow が無い"
            );
        } else if label.starts_with("malformed/") {
            reply.assert_error_envelope(Route::Messages, StatusCode::BAD_REQUEST, &label);
        } else {
            reply.assert_error_envelope(Route::Messages, StatusCode::PAYLOAD_TOO_LARGE, &label);
        }
    }
    assert_eq!(valid_ok, ROUTES.len() * 2, "有効要求の本数が足りない");

    wait_idle(&h.state, "mixed burst").await;
    assert_idle(&h.state, "mixed burst");

    // drain: 新規生成要求は 503 (draining)、/ready は 503、会計は 0 のまま。
    h.state.scheduler.lifecycle().begin_drain();
    let idle = denno_server::wait_for_idle(
        || h.state.scheduler.drain_idle(),
        Duration::from_secs(10),
        Duration::from_millis(5),
    )
    .await;
    assert!(idle, "drain 後も pending / in_flight が残る");

    let ready = send(
        &app,
        Request::builder()
            .method("GET")
            .uri("/ready")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(
        ready.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "/ready: {}",
        ready.text()
    );

    let reply = send(
        &app,
        post_json(Route::Messages.path(), Route::Messages.body(false, 4)),
    )
    .await;
    reply.assert_error_envelope(
        Route::Messages,
        StatusCode::SERVICE_UNAVAILABLE,
        "drain/new request",
    );
    let text = reply.text();
    assert!(
        text.contains("draining"),
        "drain 中の 503 が理由を説明していない: {text}"
    );
    assert_idle(&h.state, "after drain");
}
