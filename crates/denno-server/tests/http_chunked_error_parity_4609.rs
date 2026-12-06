//! task 4609: 実ループバック TCP (`127.0.0.1` の一時ポート) 上の
//! チャンク転送・不正ボディ・期限/バックエンドエラーの封筒パリティ監査。
//!
//! これまでの多くのテストは `Router::oneshot` (プロセス内) で完結し、実
//! ソケットの HTTP/1.1 フレーミングを経由していなかった。本ファイルは
//! `axum::serve` を一時ポートで起動し、生バイト列を書き込んで応答を読む。
//!
//! 監査する契約:
//!
//! 1. **チャンク超過 (Content-Length 無し) は 413**: `Transfer-Encoding:
//!    chunked` で上限を超えるバイト列を送ると、`DefaultBodyLimit` が読み込み中に
//!    打ち切り、`body_limit_middleware` がプロトコル別の JSON 413 に包む。
//!    終端チャンク (`0\r\n\r\n`) を送らなくても 413 が返る = ボディ全体を
//!    バッファしない (OOM しない) ことの実証。応答後は hyper が接続を閉じる。
//! 2. **不正ボディは 400**: 空ボディ / 不正 UTF-8 / 深い入れ子の壊れた JSON は
//!    `Content-Type` に依らず 400。封筒は呼ばれた API 形式に一致する。
//!    `Content-Type` 自体は検査されない (既存契約 task 3316) ため、正しい
//!    JSON に `text/plain` を付けても 200 になる (415 は出さない)。
//! 3. **期限 / バックエンドエラー**: ボディ読み込み期限 → 408、ハンドラ期限 →
//!    504、エンジン forward 失敗 → 500。いずれもプロトコル別の JSON 封筒で、
//!    内部パス・スタックトレースを漏らさず、スケジューラの `in_flight` と
//!    スロットが 0 に戻る。
//!
//! CPU のみ・決定的。時刻は「十分に長い」方向へだけ固定し、状態は
//! `in_flight()` / `pending()` / `slot_busy_count()` を期限付きでポーリングする。
#![allow(clippy::await_holding_lock)] // エンジン Mutex をテストが保持してワーカーを止める

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, RequestTimeouts, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

const BODY_LIMIT: usize = 4096;

// ---------------------------------------------------------------------------
// 対象プロトコル (4 経路)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endpoint {
    AnthropicMessages,
    OpenAiChat,
    OpenAiCompletions,
    OllamaGenerate,
}

const ENDPOINTS: [Endpoint; 4] = [
    Endpoint::AnthropicMessages,
    Endpoint::OpenAiChat,
    Endpoint::OpenAiCompletions,
    Endpoint::OllamaGenerate,
];

impl Endpoint {
    fn uri(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "/v1/messages",
            Endpoint::OpenAiChat => "/v1/chat/completions",
            Endpoint::OpenAiCompletions => "/v1/completions",
            Endpoint::OllamaGenerate => "/api/generate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "anthropic/messages",
            Endpoint::OpenAiChat => "openai/chat",
            Endpoint::OpenAiCompletions => "openai/completions",
            Endpoint::OllamaGenerate => "ollama/generate",
        }
    }

    fn is_ollama(self) -> bool {
        matches!(self, Endpoint::OllamaGenerate)
    }

    /// ダミーモデルで完走する最小の有効ボディ。
    fn valid_body(self) -> Value {
        match self {
            Endpoint::AnthropicMessages | Endpoint::OpenAiChat => json!({
                "model": "denno-test",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Endpoint::OpenAiCompletions => json!({
                "model": "denno-test",
                "prompt": "t0",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
            }),
            Endpoint::OllamaGenerate => json!({
                "model": "denno-test",
                "prompt": "t0",
                "stream": false,
                "options": {"temperature": 0.0},
            }),
        }
    }

    /// 期限テスト用の、ダミーモデルで完走するボディ。
    fn slow_body(self) -> Value {
        self.valid_body()
    }
}

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

/// 1 forward ごとに `delay` だけ眠る決定的モデル。
struct SlowModel {
    delay: Duration,
}

impl Model for SlowModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

/// forward が必ず失敗するモデル (バックエンドエラー伝播の監査用)。
struct FailingModel;

impl Model for FailingModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, _tokens: &[u32], _cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        Err(anyhow::anyhow!("simulated backend failure 4609"))
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

// ---------------------------------------------------------------------------
// 状態 / サーバ
// ---------------------------------------------------------------------------

fn state_with(model: Box<dyn Model>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn default_state() -> Arc<AppState> {
    state_with(Box::new(DummyModel))
}

fn app(state: Arc<AppState>, timeouts: RequestTimeouts) -> Router {
    denno_server::router_with_request_timeouts(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
        timeouts,
    )
}

/// 実 TCP の一時ポートで serve する。
async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// 生 HTTP/1.1 接続
// ---------------------------------------------------------------------------

struct RawConn {
    stream: TcpStream,
    buf: Vec<u8>,
}

struct WireReply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl WireReply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("応答ボディが JSON でない ({e}): {}", self.text()))
    }
}

async fn connect(addr: std::net::SocketAddr) -> RawConn {
    let stream = timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .expect("接続がタイムアウト")
        .expect("接続できない");
    RawConn {
        stream,
        buf: Vec::new(),
    }
}

impl RawConn {
    async fn write_raw(&mut self, bytes: &[u8]) {
        timeout(Duration::from_secs(10), self.stream.write_all(bytes))
            .await
            .expect("書き込みがタイムアウト")
            .expect("書き込み失敗");
        self.stream.flush().await.unwrap();
    }

    async fn read_more(&mut self) {
        let mut tmp = [0u8; 8192];
        let n = timeout(Duration::from_secs(20), self.stream.read(&mut tmp))
            .await
            .expect("応答の読み取りがタイムアウト")
            .expect("応答の読み取りに失敗");
        assert!(
            n > 0,
            "応答が途中で切れた (EOF)。ここまで: {:?}",
            String::from_utf8_lossy(&self.buf)
        );
        self.buf.extend_from_slice(&tmp[..n]);
    }

    /// 1 応答を読み切る (Content-Length 有り / 無しの両対応)。
    async fn read_reply(&mut self) -> WireReply {
        while find_subslice(&self.buf, b"\r\n\r\n").is_none() {
            self.read_more().await;
        }
        let head_end = find_subslice(&self.buf, b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&self.buf[..head_end]).into_owned();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().expect("ステータス行が無い");
        assert!(
            status_line.starts_with("HTTP/1.1 "),
            "ステータス行が HTTP/1.1 でない: {status_line:?}"
        );
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .unwrap_or_else(|| panic!("ステータスコードが読めない: {status_line:?}"))
            .parse()
            .unwrap_or_else(|_| panic!("ステータスコードが読めない: {status_line:?}"));
        let mut headers = Vec::new();
        for line in lines {
            let (k, v) = line
                .split_once(':')
                .unwrap_or_else(|| panic!("ヘッダ行が不正: {line:?}"));
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
        self.buf.drain(..head_end + 4);

        let content_length = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .map(|(_, v)| v.parse::<usize>().expect("Content-Length が数値でない"));
        let body = if let Some(n) = content_length {
            while self.buf.len() < n {
                self.read_more().await;
            }
            self.buf.drain(..n).collect()
        } else {
            Vec::new()
        };

        WireReply {
            status,
            headers,
            body,
        }
    }

    /// サーバが接続を閉じたか (EOF まで読み切れるか) を確かめる。
    async fn is_closed(&mut self) -> bool {
        let mut tmp = [0u8; 1024];
        match timeout(Duration::from_millis(250), self.stream.read(&mut tmp)).await {
            Ok(Ok(0)) => true,
            Ok(Ok(_)) => false,
            Ok(Err(_)) => true,
            Err(_) => false, // タイムアウト = 開いたまま
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// リクエスト構築
// ---------------------------------------------------------------------------

/// `Content-Length` 付きの POST。`content_type = None` はヘッダを付けない。
fn post_req(uri: &str, content_type: Option<&str>, body: &[u8]) -> Vec<u8> {
    let mut head = format!("POST {uri} HTTP/1.1\r\nHost: localhost\r\n");
    if let Some(ct) = content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    let mut out = head.into_bytes();
    out.extend_from_slice(body);
    out
}

/// 宣言した `Content-Length` を送らない POST (ボディ読み込み期限用)。
fn post_head_only(uri: &str, declared_len: usize) -> Vec<u8> {
    format!(
        "POST {uri} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {declared_len}\r\n\r\n"
    )
    .into_bytes()
}

/// `Transfer-Encoding: chunked` のヘッダ + `chunks` を完全なチャンクとして書く。
/// 終端チャンク (`0\r\n\r\n`) は**付けない** (サーバが全ボディを待たずに
/// 打ち切ることを示すため)。
fn chunked_req_without_terminator(uri: &str, chunks: &[&[u8]]) -> Vec<u8> {
    let mut out = format!(
        "POST {uri} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    .into_bytes();
    for c in chunks {
        out.extend_from_slice(format!("{:x}\r\n", c.len()).as_bytes());
        out.extend_from_slice(c);
        out.extend_from_slice(b"\r\n");
    }
    out
}

// ---------------------------------------------------------------------------
// 封筒の検証
// ---------------------------------------------------------------------------

fn content_type(headers: &[(String, String)]) -> String {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.to_ascii_lowercase())
        .unwrap_or_default()
}

/// 内部パス・スタックトレースの漏洩が無いこと。
fn assert_no_internal_leakage(label: &str, text: &str) {
    let lower = text.to_ascii_lowercase();
    for forbidden in [
        "/work/",
        "/home/",
        "/tmp/",
        "crates/",
        ".rs:",
        ".rs ",
        "src/",
        "panicked at",
        "stack backtrace",
        "backtrace",
        "rust_backtrace",
        "thread '",
        "std::",
        "core::",
        "denno_server::",
        "denno_engine::",
    ] {
        assert!(
            !lower.contains(forbidden),
            "{label}: 内部情報が漏れている ({forbidden:?}): {text}"
        );
    }
}

/// プロトコル別のエラー封筒を検証し、メッセージ本文を返す。
///
/// `anthropic_kind` は Anthropic の `error.type`。OpenAI は
/// `protocol_error_response` と同じ変換規則で `api_error` / `overloaded_error`
/// → `server_error`、`not_found_error` → `invalid_request_error` に寄せる。
fn assert_dialect_error(
    label: &str,
    ep: Endpoint,
    reply: &WireReply,
    expect_status: u16,
    anthropic_kind: &str,
) -> String {
    let openai_kind = match anthropic_kind {
        "api_error" | "overloaded_error" => "server_error",
        "not_found_error" => "invalid_request_error",
        other => other,
    };
    let expect_type = if ep.is_ollama() {
        ""
    } else if matches!(ep, Endpoint::AnthropicMessages) {
        anthropic_kind
    } else {
        openai_kind
    };
    assert_eq!(
        reply.status,
        expect_status,
        "{label}/{}: ステータス違い: {}",
        ep.label(),
        reply.text()
    );
    assert_eq!(
        content_type(&reply.headers),
        "application/json",
        "{label}/{}: エラー封筒の Content-Type は charset 無しの application/json",
        ep.label()
    );
    assert_no_internal_leakage(label, &reply.text());

    let v = reply.json();
    let msg = if ep.is_ollama() {
        // Ollama: {"error":"<message>"} のみ。
        assert_eq!(
            v.as_object().map(|o| o.len()),
            Some(1),
            "{label}/{}: Ollama 封筒は error 1 キー: {v}",
            ep.label()
        );
        let msg = v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("{label}/{}: error が文字列でない: {v}", ep.label()));
        assert!(!msg.is_empty(), "{label}/{}: error が空: {v}", ep.label());
        msg.to_string()
    } else if matches!(ep, Endpoint::AnthropicMessages) {
        // Anthropic: {"type":"error","error":{"type","message"}}。
        assert_eq!(
            v["type"],
            "error",
            "{label}/{}: 外枠 type=error が無い: {v}",
            ep.label()
        );
        assert_eq!(
            v["error"]["type"],
            expect_type,
            "{label}/{}: error.type 違い: {v}",
            ep.label()
        );
        let msg = v["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("{label}/{}: message が文字列でない: {v}", ep.label()));
        assert!(!msg.is_empty(), "{label}/{}: message が空: {v}", ep.label());
        msg.to_string()
    } else {
        // OpenAI: {"error":{message,type,param,code}} の 1 キー封筒。
        assert!(
            v.get("type").is_none(),
            "{label}/{}: top-level type を出してはいけない: {v}",
            ep.label()
        );
        assert_eq!(
            v.as_object().map(|o| o.len()),
            Some(1),
            "{label}/{}: OpenAI 封筒は error 1 キー: {v}",
            ep.label()
        );
        assert_eq!(
            v["error"]["type"],
            expect_type,
            "{label}/{}: error.type 違い: {v}",
            ep.label()
        );
        assert!(
            v["error"].get("param").is_some() && v["error"].get("code").is_some(),
            "{label}/{}: param/code キーが無い: {v}",
            ep.label()
        );
        let msg = v["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("{label}/{}: message が文字列でない: {v}", ep.label()));
        assert!(!msg.is_empty(), "{label}/{}: message が空: {v}", ep.label());
        msg.to_string()
    };
    assert_no_internal_leakage(label, &msg);
    msg
}

// ---------------------------------------------------------------------------
// 1. チャンク超過は 413 (ボディ全体を待たない)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chunked_over_limit_without_content_length_is_413_and_bounded() {
    let addr = serve(app(default_state(), RequestTimeouts::disabled())).await;

    for ep in ENDPOINTS {
        // 1 KiB のチャンクを 5 個 = 5 KiB (上限 4 KiB の 1.25 倍)。
        // 終端チャンクを送らないので、サーバが全ボディをバッファしていたら
        // ここで応答が返らずタイムアウトする。
        let chunk = vec![b'a'; 1024];
        let chunks: Vec<&[u8]> = (0..5).map(|_| chunk.as_slice()).collect();
        let req = chunked_req_without_terminator(ep.uri(), &chunks);

        let mut conn = connect(addr).await;
        conn.write_raw(&req).await;

        let reply = timeout(Duration::from_secs(10), conn.read_reply())
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "{}: 終端チャンク前に 413 が返らない (ボディ全体を待っている)",
                    ep.label()
                )
            });

        let msg = assert_dialect_error(
            "chunked-over-limit",
            ep,
            &reply,
            413,
            "invalid_request_error",
        );
        assert!(
            msg.contains(&BODY_LIMIT.to_string()),
            "{}: 413 メッセージに上限 ({BODY_LIMIT}) が無い: {msg}",
            ep.label()
        );

        // 未読ボディを捨てるため hyper が接続を閉じる。
        assert!(
            conn.is_closed().await,
            "{}: 413 後に接続が閉じられていない",
            ep.label()
        );

        // サーバループは生きている (新規接続で health が 200)。
        let mut fresh = connect(addr).await;
        fresh
            .write_raw(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await;
        let health = fresh.read_reply().await;
        assert_eq!(
            health.status,
            200,
            "{}: 413 後のサーバが死んでいる: {}",
            ep.label(),
            health.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 不正ボディは 400 + プロトコル別封筒 + リーク無し
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_bodies_are_400_with_dialect_envelopes() {
    let addr = serve(app(default_state(), RequestTimeouts::disabled())).await;

    // 深い入れ子の壊れた JSON (閉じ括弧が無い)。
    let deep = vec![b'['; 300];
    // UTF-8 として不正なバイト列。
    let bad_utf8 = vec![0x7b, 0xff, 0xfe, 0x80, 0x7d];

    let cases: [(&str, Vec<u8>, Option<&str>); 4] = [
        ("empty", Vec::new(), Some("application/json")),
        ("invalid-utf8", bad_utf8, Some("application/json")),
        ("deep-nested-invalid", deep, Some("application/json")),
        // 不正 Content-Type でもボディが壊れていれば 400 (415 は出さない)。
        (
            "bad-content-type",
            b"{not json".to_vec(),
            Some("text/plain"),
        ),
    ];

    for ep in ENDPOINTS {
        for (case, body, ct) in &cases {
            let mut conn = connect(addr).await;
            conn.write_raw(&post_req(ep.uri(), *ct, body)).await;
            let reply = conn.read_reply().await;
            assert_dialect_error(case, ep, &reply, 400, "invalid_request_error");
        }

        // Content-Type ヘッダ無しでも壊れた JSON は 400。
        let mut conn = connect(addr).await;
        conn.write_raw(&post_req(ep.uri(), None, b"{not json"))
            .await;
        let reply = conn.read_reply().await;
        assert_dialect_error("no-content-type", ep, &reply, 400, "invalid_request_error");
    }
}

/// Content-Type は検査されない (既存契約 task 3316)。正しい JSON に
/// `text/plain` を付けても 200 で、応答は JSON。415 は出さない。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn valid_json_with_invalid_content_type_is_still_200() {
    let addr = serve(app(default_state(), RequestTimeouts::disabled())).await;

    for ep in ENDPOINTS {
        let body = serde_json::to_vec(&ep.valid_body()).unwrap();
        for ct in ["text/plain", "application/xml", ""] {
            let mut conn = connect(addr).await;
            conn.write_raw(&post_req(ep.uri(), Some(ct), &body)).await;
            let reply = conn.read_reply().await;
            assert_eq!(
                reply.status,
                200,
                "{}: Content-Type {ct:?} で正しい JSON が拒否された: {}",
                ep.label(),
                reply.text()
            );
            assert_ne!(reply.status, 415, "{}: 415 を出してはいけない", ep.label());
            assert!(
                content_type(&reply.headers).starts_with("application/json"),
                "{}: 応答が JSON でない: {:?}",
                ep.label(),
                reply.headers
            );
            assert!(
                reply.json().get("error").is_none(),
                "{}: 成功応答に error: {}",
                ep.label(),
                reply.text()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 期限 / バックエンドエラー + スロット解放
// ---------------------------------------------------------------------------

fn wait_until(mut cond: impl FnMut() -> bool, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    cond()
}

fn wait_idle(state: &Arc<AppState>, secs: u64) -> bool {
    wait_until(
        || state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0,
        secs,
    )
}

fn slot_busy(state: &Arc<AppState>) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

/// ボディ読み込み期限: `Content-Length` を宣言したまま本文を送らないと 408。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn body_read_timeout_is_408_with_dialect_envelope() {
    let timeouts = RequestTimeouts {
        read_body: Some(Duration::from_millis(100)),
        handler: None,
    };
    let addr = serve(app(default_state(), timeouts)).await;

    for ep in ENDPOINTS {
        let mut conn = connect(addr).await;
        conn.write_raw(&post_head_only(ep.uri(), 64)).await;
        let reply = conn.read_reply().await;
        let msg = assert_dialect_error("408", ep, &reply, 408, "api_error");
        assert!(
            msg.contains("request timeout"),
            "{}: 408 の理由が無い: {msg}",
            ep.label()
        );
    }
}

/// ハンドラ期限: 30ms に対し 1 forward 300ms → 504。打ち切り後は
/// `in_flight` とスロットが 0 に戻る。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn handler_timeout_is_504_and_releases_slots() {
    let timeouts = RequestTimeouts {
        read_body: None,
        handler: Some(Duration::from_millis(30)),
    };

    for ep in ENDPOINTS {
        let state = state_with(Box::new(SlowModel {
            delay: Duration::from_millis(300),
        }));
        let addr = serve(app(state.clone(), timeouts)).await;

        let body = serde_json::to_vec(&ep.slow_body()).unwrap();
        let mut conn = connect(addr).await;
        conn.write_raw(&post_req(ep.uri(), Some("application/json"), &body))
            .await;
        let reply = conn.read_reply().await;
        let msg = assert_dialect_error("504", ep, &reply, 504, "api_error");
        assert!(
            msg.contains("gateway timeout"),
            "{}: 504 の理由が無い: {msg}",
            ep.label()
        );

        assert!(
            wait_idle(&state, 15),
            "{}: 504 後に idle に戻らない (in_flight={}, pending={})",
            ep.label(),
            state.scheduler.in_flight(),
            state.scheduler.pending()
        );
        assert_eq!(
            slot_busy(&state),
            0,
            "{}: 504 後にスロットが漏れている",
            ep.label()
        );
    }
}

/// バックエンド (エンジン) エラー: forward 失敗 → 500 のプロトコル別封筒で、
/// 内部パスを漏らさず、スロットを解放する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn backend_error_is_500_and_releases_slots() {
    for ep in ENDPOINTS {
        let state = state_with(Box::new(FailingModel));
        let addr = serve(app(state.clone(), RequestTimeouts::disabled())).await;

        let body = serde_json::to_vec(&ep.valid_body()).unwrap();
        let mut conn = connect(addr).await;
        conn.write_raw(&post_req(ep.uri(), Some("application/json"), &body))
            .await;
        let reply = conn.read_reply().await;
        let msg = assert_dialect_error("500", ep, &reply, 500, "api_error");
        assert!(
            msg.contains("simulated backend failure 4609"),
            "{}: バックエンドの原因が伝わっていない: {msg}",
            ep.label()
        );

        assert!(
            wait_idle(&state, 15),
            "{}: 500 後に idle に戻らない (in_flight={}, pending={})",
            ep.label(),
            state.scheduler.in_flight(),
            state.scheduler.pending()
        );
        assert_eq!(
            slot_busy(&state),
            0,
            "{}: 500 後にスロットが漏れている",
            ep.label()
        );
    }
}
