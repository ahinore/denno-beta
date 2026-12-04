//! task 4254: request-ID 伝播、同時実行/待ち行列の境界、停止時の in-flight 完了契約。
//!
//! 3 つの契約を、`127.0.0.1:0` に実際に bind した axum サーバ + 生 HTTP で固定する
//! (CPU のみ・実 GPU 無し)。
//!
//! 1. `x-request-id`:
//!    - クライアント指定値は無害化して echo する (200 / 4xx / 5xx のすべて)。
//!    - 未指定・無効値は `req-` 形式の生成 ID を振り、同じプロセス内で衝突しない。
//!    - CRLF / 制御文字は落とし、応答ヘッダへ別ヘッダを注入できない。
//! 2. graceful shutdown:
//!    - 停止シグナル時点で受理済みの in-flight / 待ち行列は最後まで完走する。
//!    - 停止後の新規要求は 503 の JSON 封筒 (または接続拒否) で即座に拒否され、
//!      パニックもハングも起きない。
//! 3. 同時実行上限と待ち行列:
//!    - KV スロット 1 個 (= 同時生成 1 本) のエンジンで、生成中の追加要求は
//!      文書化された 429 (slots busy) / 503 (queue full) で fail fast する。
//!    - `max_queue = 1` の待ち行列境界 (1 本目は受付・2 本目は即拒否) を固定する。
//!    - 解放後にスロットが漏れず、後続の要求が 200 で通る。
//!
//! 数値経路 (logits / 生成結果) には触れない。モデルはすべてテスト用ダミー。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, Notify};
use tokio::time::timeout;

// ---------------------------------------------------------------------------
// 定数
// ---------------------------------------------------------------------------

/// ハング検出専用の上限。ホスト速度の上限ではない。
const WAIT: Duration = Duration::from_secs(90);
/// 停止待ちの上限。
const DRAIN_TIMEOUT: Duration = Duration::from_secs(60);
/// fail fast とみなす上限 (飽和応答・停止後拒否)。
const IMMEDIATE: Duration = Duration::from_secs(5);
/// ダミーモデルのコンテキスト長。
const CTX: usize = 1024;
/// バリアで保持する生成長。
const HOLD_TOKENS: usize = 120;
/// 1 forward の sleep。保持中の生成が「arm 前に完走」するのを防ぐ。
const FORWARD_DELAY: Duration = Duration::from_micros(100);
/// graceful shutdown 用の遅いモデルの 1 forward sleep。
const SLOW_DELAY: Duration = Duration::from_millis(3);
/// 生成 ID の期待長 (`req-` + 12 hex + 8 hex)。
const RID_LEN: usize = 24;

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

fn logits_for(tokens: &[u32]) -> Vec<f32> {
    let last = tokens.last().copied().unwrap_or(0) as usize;
    let mut logits = vec![0.0f32; DUMMY_VOCAB];
    logits[(last + 1) % DUMMY_VOCAB] = 5.0;
    logits[(last + 2) % DUMMY_VOCAB] = 1.0;
    logits
}

/// 素早く生成するモデル (request-ID / 正常系用)。
struct QuickModel {
    ctx: usize,
}

impl Model for QuickModel {
    fn context(&self) -> usize {
        self.ctx
    }
    fn eos_ids(&self) -> &[u32] {
        &[]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        Ok(logits_for(tokens))
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
}

/// 常に forward が失敗するモデル (5xx 経路)。
struct FailingModel {
    ctx: usize,
}

impl Model for FailingModel {
    fn context(&self) -> usize {
        self.ctx
    }
    fn eos_ids(&self) -> &[u32] {
        &[]
    }
    fn forward(&mut self, _tokens: &[u32], _cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("injected forward failure (task 4254)")
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
}

/// forward ごとに sleep するモデル (graceful shutdown の in-flight 用)。
struct SlowModel {
    ctx: usize,
    delay: Duration,
}

impl Model for SlowModel {
    fn context(&self) -> usize {
        self.ctx
    }
    fn eos_ids(&self) -> &[u32] {
        &[]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        Ok(logits_for(tokens))
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, Scheduler::max_active_sessions(), self.ctx)
    }
}

/// `forward` をテストが解放するまでブロックするバリア。
#[derive(Default)]
struct Barrier {
    armed: AtomicBool,
    open: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
}

impl Barrier {
    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn wait(&self) {
        if !self.armed.load(Ordering::SeqCst) {
            return;
        }
        let mut open = self.open.lock().unwrap();
        self.entered.fetch_add(1, Ordering::SeqCst);
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }
}

/// KV スロット 1 個 (= 同時生成 1 本) のバリアモデル。
struct SingleSlotBarrierModel {
    ctx: usize,
    barrier: Arc<Barrier>,
}

impl Model for SingleSlotBarrierModel {
    fn context(&self) -> usize {
        self.ctx
    }
    fn eos_ids(&self) -> &[u32] {
        &[]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.barrier.wait();
        std::thread::sleep(FORWARD_DELAY);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        Ok(logits_for(tokens))
    }
    fn new_cache(&self) -> KvCache {
        // スロット数は Engine 側 (DENNO_BATCH_SLOTS) が決める。テストは
        // `DENNO_BATCH_SLOTS=1` を設定して同時生成 1 本を強制する。
        KvCache::new(1, 4, self.ctx)
    }
}

// ---------------------------------------------------------------------------
// テスト直列化 (DENNO_BATCH_SLOTS はプロセス全体の env なので、engine を作る
// テスト同士が干渉しないよう 1 本ずつ走らせる)
// ---------------------------------------------------------------------------

/// スロット数を決める env (engine 側の定数と同じ名前)。
const BATCH_SLOTS_ENV: &str = "DENNO_BATCH_SLOTS";

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `DENNO_BATCH_SLOTS` を一時的に上書きし、drop で元に戻す。
struct BatchSlotsEnv {
    prev: Option<String>,
}

impl BatchSlotsEnv {
    fn set(n: usize) -> Self {
        let prev = std::env::var(BATCH_SLOTS_ENV).ok();
        std::env::set_var(BATCH_SLOTS_ENV, n.to_string());
        Self { prev }
    }
}

impl Drop for BatchSlotsEnv {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(BATCH_SLOTS_ENV, v),
            None => std::env::remove_var(BATCH_SLOTS_ENV),
        }
    }
}

// ---------------------------------------------------------------------------
// state / サーバ
// ---------------------------------------------------------------------------

fn build_state(model: Box<dyn Model>, max_queue: usize) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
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

struct Harness {
    addr: std::net::SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    stopped: Arc<Notify>,
    idle_ok: Arc<AtomicBool>,
    join: tokio::task::JoinHandle<()>,
}

impl Harness {
    async fn start(state: Arc<AppState>) -> Self {
        let app: Router = denno_server::router(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, rx) = oneshot::channel::<()>();
        let stopped = Arc::new(Notify::new());
        let stopped_in_future = stopped.clone();
        let idle_ok = Arc::new(AtomicBool::new(false));
        let idle_ok_in_future = idle_ok.clone();
        let drain_state = state.clone();
        let join = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                    let lc = drain_state.scheduler.lifecycle().clone();
                    lc.begin_drain();
                    let idle = denno_server::wait_for_idle(
                        || {
                            drain_state.scheduler.pending() == 0
                                && drain_state.scheduler.in_flight() == 0
                        },
                        DRAIN_TIMEOUT,
                        Duration::from_millis(5),
                    )
                    .await;
                    idle_ok_in_future.store(idle, Ordering::SeqCst);
                    stopped_in_future.notify_one();
                })
                .await
                .expect("axum::serve が失敗した");
        });
        Harness {
            addr,
            stop: Some(stop),
            stopped,
            idle_ok,
            join,
        }
    }

    fn signal(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
    }

    async fn wait_shutdown(self) -> Duration {
        let started = Instant::now();
        timeout(WAIT, self.stopped.notified())
            .await
            .expect("drain が期限までに空にならなかった");
        timeout(WAIT, self.join)
            .await
            .expect("axum::serve が drain 後に終了しなかった")
            .expect("axum::serve タスクがパニックした");
        let elapsed = started.elapsed();
        assert!(
            self.idle_ok.load(Ordering::SeqCst),
            "drain が pending/in_flight を空にできなかった"
        );
        elapsed
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP クライアント
// ---------------------------------------------------------------------------

struct Resp {
    status: u16,
    headers: String,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        let needle = format!("{name}:");
        self.headers
            .lines()
            .find_map(|l| l.strip_prefix(&needle).map(|v| v.trim()))
    }

    fn header_count(&self, name: &str) -> usize {
        let needle = format!("{name}:");
        self.headers
            .lines()
            .filter(|l| l.starts_with(&needle))
            .count()
    }

    fn content_type(&self) -> &str {
        self.header("content-type").unwrap_or("")
    }

    fn text(&self) -> String {
        String::from_utf8(self.body.clone()).expect("応答本文が妥当な UTF-8 でない")
    }

    fn json(&self, what: &str) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("{what}: 本文が JSON でない ({e}): {:?}", self.text()))
    }
}

fn parse_resp(raw: &[u8]) -> Resp {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| {
            panic!(
                "HTTP ヘッダとボディの区切りが無い: {:?}",
                String::from_utf8_lossy(raw)
            )
        });
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("ステータス行が不正: {status_line}"));
    let headers = lines.collect::<Vec<_>>().join("\n").to_ascii_lowercase();
    let mut body = raw[split + 4..].to_vec();
    if headers.contains("transfer-encoding: chunked") {
        body = dechunk(&body);
    }
    Resp {
        status,
        headers,
        body,
    }
}

fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = b
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk サイズ行が壊れている (半端なチャンク)");
        let size_str = std::str::from_utf8(&b[..line_end]).expect("chunk サイズ行が UTF-8 でない");
        let size = usize::from_str_radix(size_str.split(';').next().unwrap().trim(), 16)
            .expect("chunk サイズが 16 進でない");
        b = &b[line_end + 2..];
        if size == 0 {
            break;
        }
        assert!(b.len() >= size + 2, "chunk 本体が途中で切れている");
        out.extend_from_slice(&b[..size]);
        assert_eq!(&b[size..size + 2], b"\r\n", "chunk 終端が CRLF でない");
        b = &b[size + 2..];
    }
    out
}

/// 生のヘッダ値 byte を指定できるリクエスト。`rid` は `x-request-id` の値。
fn request_bytes(method: &str, path: &str, body: Option<&str>, rid: Option<&[u8]>) -> Vec<u8> {
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n")
        .into_bytes();
    if let Some(b) = body {
        req.extend_from_slice(b"Content-Type: application/json\r\n");
        req.extend_from_slice(format!("Content-Length: {}\r\n", b.len()).as_bytes());
    }
    if let Some(r) = rid {
        req.extend_from_slice(b"X-Request-Id: ");
        req.extend_from_slice(r);
        req.extend_from_slice(b"\r\n");
    }
    req.extend_from_slice(b"\r\n");
    if let Some(b) = body {
        req.extend_from_slice(b.as_bytes());
    }
    req
}

async fn send_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    rid: Option<&[u8]>,
) -> std::io::Result<Resp> {
    let mut s = TcpStream::connect(addr).await?;
    s.write_all(&request_bytes(method, path, body, rid)).await?;
    s.flush().await?;
    let mut raw = Vec::new();
    timeout(WAIT, s.read_to_end(&mut raw))
        .await
        .expect("HTTP 応答が完了しない (hang)")
        .map_err(std::io::Error::other)?;
    if !raw.windows(4).any(|w| w == b"\r\n\r\n") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "応答ヘッダが揃う前に接続が閉じた",
        ));
    }
    Ok(parse_resp(&raw))
}

async fn send(addr: std::net::SocketAddr, path: &str, body: Option<&str>) -> std::io::Result<Resp> {
    send_req(addr, "POST", path, body, None).await
}

// ---------------------------------------------------------------------------
// 本文 / ヘッダ検証
// ---------------------------------------------------------------------------

fn assert_generated_rid(id: &str, label: &str) {
    assert!(
        id.starts_with("req-"),
        "{label}: 生成 ID の形でない: {id:?}"
    );
    assert_eq!(id.len(), RID_LEN, "{label}: 生成 ID の長さ: {id:?}");
    assert!(
        id["req-".len()..].chars().all(|c| c.is_ascii_hexdigit()),
        "{label}: 生成 ID が hex でない: {id:?}"
    );
}

fn assert_safe_rid(id: &str, label: &str) {
    assert!(!id.is_empty(), "{label}: x-request-id が空");
    assert!(
        id.bytes().all(|b| (0x21..=0x7e).contains(&b)),
        "{label}: x-request-id に可視 ASCII 以外が混じる: {id:?}"
    );
    assert!(
        !id.contains('\r') && !id.contains('\n') && !id.contains('"') && !id.contains('\\'),
        "{label}: x-request-id に危険な文字: {id:?}"
    );
}

fn one_rid(resp: &Resp, label: &str) -> String {
    let n = resp.header_count("x-request-id");
    assert_eq!(n, 1, "{label}: x-request-id が {n} 個ある");
    let id = resp.header("x-request-id").unwrap().to_string();
    assert_safe_rid(&id, label);
    id
}

fn anthropic_body(stream: bool, max_tokens: usize) -> String {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0 t1 t2"}]
    })
    .to_string()
}

fn assert_anthropic_ok(resp: &Resp, label: &str) {
    assert_eq!(
        resp.status,
        200,
        "{label}: body = {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    let v = resp.json(label);
    assert_eq!(v["type"], "message", "{label}: body = {v}");
    assert_eq!(v["stop_reason"], "max_tokens", "{label}: body = {v}");
    assert!(
        v["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0,
        "{label}: 0 トークンで終わった: {v}"
    );
}

fn assert_error_envelope(resp: &Resp, label: &str, want: u16) {
    assert_eq!(
        resp.status,
        want,
        "{label}: body = {:?}",
        String::from_utf8_lossy(&resp.body)
    );
    let ct = resp.content_type();
    assert!(
        ct.starts_with("application/json"),
        "{label}: エラーが JSON 封筒でない (content-type = {ct})"
    );
    let _ = resp.json(label);
    one_rid(resp, label);
}

// ---------------------------------------------------------------------------
// 1. request-ID 伝播
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_id_echoed_on_success_and_4xx() {
    let _serial = serial();
    let mut h = Harness::start(build_state(Box::new(QuickModel { ctx: CTX }), 8)).await;
    let addr = h.addr;
    let rid = b"client-4254_ok";

    // 200 生成
    let body = anthropic_body(false, 4);
    let r = send_req(addr, "POST", "/v1/messages", Some(&body), Some(rid))
        .await
        .unwrap();
    assert_anthropic_ok(&r, "200 /v1/messages");
    assert_eq!(one_rid(&r, "200"), "client-4254_ok");

    // 400 (壊れた JSON)
    let r = send_req(addr, "POST", "/v1/messages", Some("{not json"), Some(rid))
        .await
        .unwrap();
    assert_error_envelope(&r, "400", 400);
    assert_eq!(one_rid(&r, "400"), "client-4254_ok");

    // 404 (未知ルート)
    let r = send_req(addr, "GET", "/nope-4254", None, Some(rid))
        .await
        .unwrap();
    assert_error_envelope(&r, "404", 404);
    assert_eq!(one_rid(&r, "404"), "client-4254_ok");

    // 501 (未実装経路)
    let r = send_req(addr, "GET", "/v1/embeddings", None, Some(rid))
        .await
        .unwrap();
    assert_error_envelope(&r, "501", 501);
    assert_eq!(one_rid(&r, "501"), "client-4254_ok");

    h.signal();
    h.wait_shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_id_echoed_on_5xx_engine_failure() {
    let _serial = serial();
    let mut h = Harness::start(build_state(Box::new(FailingModel { ctx: CTX }), 8)).await;
    let addr = h.addr;
    let body = anthropic_body(false, 4);

    for i in 0..3 {
        let rid = format!("client-5xx-{i}");
        let r = send_req(
            addr,
            "POST",
            "/v1/messages",
            Some(&body),
            Some(rid.as_bytes()),
        )
        .await
        .unwrap();
        assert_error_envelope(&r, &format!("500 #{i}"), 500);
        assert_eq!(
            one_rid(&r, &format!("500 #{i}")),
            rid,
            "5xx で ID が変わった"
        );
        let v = r.json("500");
        assert_eq!(v["type"], "error", "500 の封筒が違う: {v}");
        assert_eq!(v["error"]["type"], "api_error", "500 の型が違う: {v}");
    }

    h.signal();
    h.wait_shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generated_request_ids_are_unique_when_absent_or_invalid() {
    let _serial = serial();
    let mut h = Harness::start(build_state(Box::new(QuickModel { ctx: CTX }), 8)).await;
    let addr = h.addr;

    let mut seen = std::collections::HashSet::new();
    // 未指定 (None) と、無害化後に空になる値 (空白・引用符のみ)。
    for i in 0..48 {
        let rid: Option<&[u8]> = match i % 4 {
            0 => None,
            1 => Some(b"   \t "),
            2 => Some(b"\"\"\"\\\\"),
            _ => Some(b"\x80\xfe\xff"),
        };
        let r = send_req(addr, "GET", "/health", None, rid).await.unwrap();
        assert_eq!(r.status, 200, "case {i}: body = {:?}", r.text());
        let id = one_rid(&r, &format!("generated #{i}"));
        assert_generated_rid(&id, &format!("generated #{i}"));
        assert!(seen.insert(id.clone()), "生成 ID が衝突した: {id}");
    }
    assert_eq!(seen.len(), 48, "生成 ID の数が足りない");

    h.signal();
    h.wait_shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_id_sanitizes_messy_but_legal_header() {
    let _serial = serial();
    let mut h = Harness::start(build_state(Box::new(QuickModel { ctx: CTX }), 8)).await;
    let addr = h.addr;

    // 空白・引用符・バックスラッシュは落として引き継ぐ。
    let raw = b"  \"abc\" \\def\\  ";
    let r = send_req(addr, "GET", "/health", None, Some(raw))
        .await
        .unwrap();
    assert_eq!(r.status, 200);
    assert_eq!(one_rid(&r, "sanitize"), "abcdef");

    // 長すぎる値は 128 byte に切る。
    let long = "z".repeat(300);
    let r = send_req(addr, "GET", "/health", None, Some(long.as_bytes()))
        .await
        .unwrap();
    assert_eq!(r.status, 200);
    let id = one_rid(&r, "clamp");
    assert_eq!(id.len(), denno_server::MAX_REQUEST_ID_LEN);
    assert_eq!(id, "z".repeat(denno_server::MAX_REQUEST_ID_LEN));

    h.signal();
    h.wait_shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_id_crlf_and_controls_are_stripped() {
    let _serial = serial();
    // HTTP ヘッダ層は生の CR/LF を拒否するが、防御のため無害化関数も落とす。
    let payloads = [
        "abc\r\nX-Injected: yes",
        "abc\r\nSet-Cookie: sid=1",
        "abc\rdef",
        "abc\ndef",
        "abc\r\n\r\nGET /admin HTTP/1.1",
        "a\u{0}b\u{1}c\u{1f}d\u{7f}e",
    ];
    for raw in payloads {
        let got = denno_server::sanitize_request_id(raw)
            .unwrap_or_else(|| panic!("可視文字が残るはず: {raw:?}"));
        assert!(
            !got.contains('\r') && !got.contains('\n'),
            "CRLF が残った: raw={raw:?} got={got:?}"
        );
        assert_safe_rid(&got, "crlf/control");
    }
    // 制御文字だけなら生成 ID 側へ回る。
    assert_eq!(denno_server::sanitize_request_id("\r\n\t\u{0}\u{7f}"), None);

    // 応答に別ヘッダを注入できないこと: 2 本目のヘッダは単なる別ヘッダとして
    // 扱われ、x-request-id には反映されない。
    let mut h = Harness::start(build_state(Box::new(QuickModel { ctx: CTX }), 8)).await;
    let addr = h.addr;
    let mut req = request_bytes("GET", "/health", None, Some(b"abc"));
    // 途中の `\r\n\r\n` の直前に追加ヘッダを挿す。
    let inject = b"X-Injected: yes\r\n";
    let pos = req
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("ヘッダ終端");
    // 途中の `\r\n\r\n` の 2 バイト目以降 (= x-request-id 行の終端 CRLF の後) に
    // 追加ヘッダを挿す。
    req.splice(pos + 2..pos + 2, inject.iter().copied());

    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(&req).await.unwrap();
    s.flush().await.unwrap();
    let mut raw = Vec::new();
    timeout(WAIT, s.read_to_end(&mut raw))
        .await
        .unwrap()
        .unwrap();
    let r = parse_resp(&raw);
    assert_eq!(r.status, 200);
    assert_eq!(one_rid(&r, "inject"), "abc");
    assert_eq!(r.header_count("x-injected"), 0, "注入ヘッダが応答に載った");

    h.signal();
    h.wait_shutdown().await;
}

// ---------------------------------------------------------------------------
// 2. graceful shutdown
// ---------------------------------------------------------------------------

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!("{what}: 20s 以内に条件が満たされない");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drain_finishes_accepted_work_and_rejects_new_requests() {
    let _serial = serial();
    let state = build_state(
        Box::new(SlowModel {
            ctx: CTX,
            delay: SLOW_DELAY,
        }),
        4,
    );
    let mut h = Harness::start(state.clone()).await;
    let addr = h.addr;

    // 受理済みの in-flight 1 本 (長め) と待ち行列 1 本 (短め)。
    let a =
        tokio::spawn(
            async move { send(addr, "/v1/messages", Some(&anthropic_body(false, 200))).await },
        );
    wait_until("in-flight が 1 にならない", || {
        state.scheduler.in_flight() >= 1
    })
    .await;
    let b =
        tokio::spawn(
            async move { send(addr, "/v1/messages", Some(&anthropic_body(false, 20))).await },
        );
    wait_until("2 本目が受理されない", || {
        state.scheduler.pending() + state.scheduler.in_flight() >= 2
    })
    .await;

    // 停止シグナル。受理済みは完走させる。
    h.signal();
    wait_until("draining にならない", || {
        state.scheduler.lifecycle().is_draining()
    })
    .await;

    // 停止後の新規要求は即座に 503 (JSON 封筒)。接続が既に閉じていた場合は
    // 「きれいな拒否」として接続エラーも許容する。
    let started = Instant::now();
    let c = send_req(
        addr,
        "POST",
        "/v1/messages",
        Some(&anthropic_body(false, 4)),
        Some(b"after-drain"),
    )
    .await;
    match c {
        Ok(r) => {
            assert_error_envelope(&r, "drain reject", 503);
            assert_eq!(one_rid(&r, "drain reject"), "after-drain");
            let v = r.json("drain reject");
            assert_eq!(v["error"]["type"], "overloaded_error", "body = {v}");
            assert!(
                r.header("retry-after").is_none(),
                "drain 拒否に Retry-After が付いた"
            );
        }
        Err(_) => { /* listener が閉じた: 接続拒否も正常 */ }
    }
    assert!(
        started.elapsed() < IMMEDIATE,
        "停止後の拒否に {:?} かかった",
        started.elapsed()
    );

    // 受理済みは完全な 200 本文で終わる。
    let ra = a
        .await
        .expect("in-flight タスクがパニック")
        .expect("in-flight 応答");
    let rb = b
        .await
        .expect("queued タスクがパニック")
        .expect("queued 応答");
    assert_anthropic_ok(&ra, "drain in-flight");
    assert_anthropic_ok(&rb, "drain queued");

    // サーバタスクは期限内に終了し、pending/in_flight は空。
    let elapsed = h.wait_shutdown().await;
    assert!(
        elapsed < DRAIN_TIMEOUT,
        "停止に {elapsed:?} かかった (上限 {DRAIN_TIMEOUT:?})"
    );
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_on_idle_server_terminates_without_panic() {
    let _serial = serial();
    let state = build_state(Box::new(QuickModel { ctx: CTX }), 4);
    let mut h = Harness::start(state.clone()).await;
    h.signal();
    let elapsed = h.wait_shutdown().await;
    assert!(elapsed < DRAIN_TIMEOUT);
    assert!(state.scheduler.lifecycle().is_draining());
    assert_eq!(state.scheduler.in_flight(), 0);
    assert_eq!(state.scheduler.pending(), 0);
}

// ---------------------------------------------------------------------------
// 3. 同時実行上限 1 と待ち行列の境界
// ---------------------------------------------------------------------------

fn queue_full_envelope(resp: &Resp, label: &str) {
    assert_error_envelope(resp, label, 503);
    let v = resp.json(label);
    assert_eq!(v["type"], "error", "{label}: body = {v}");
    assert_eq!(
        v["error"]["type"], "overloaded_error",
        "{label}: body = {v}"
    );
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("queue is full"),
        "{label}: キュー満杯を説明していない: {v}"
    );
    assert_eq!(
        resp.header("retry-after"),
        Some("1"),
        "{label}: Retry-After が契約と違う"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_slot_cap_serializes_and_queue_boundary_is_exact() {
    let _serial = serial();
    let _env = BatchSlotsEnv::set(1);
    assert_eq!(
        Scheduler::max_active_sessions(),
        4,
        "MAX_ACTIVE_SESSIONS の契約が変わっている"
    );
    let barrier = Arc::new(Barrier::default());
    let state = build_state(
        Box::new(SingleSlotBarrierModel {
            ctx: CTX,
            barrier: barrier.clone(),
        }),
        1, // 待ち行列は 1 本だけ
    );
    assert_eq!(
        state.engine.lock().unwrap().slot_count(),
        1,
        "DENNO_BATCH_SLOTS=1 が効いていない"
    );
    let mut h = Harness::start(state.clone()).await;
    let addr = h.addr;

    // 1 本目: forward でバリアに止まる (= エンジン Mutex を握ったまま)。
    barrier.arm();
    let a = tokio::spawn(async move {
        send(
            addr,
            "/v1/messages",
            Some(&anthropic_body(false, HOLD_TOKENS)),
        )
        .await
    });
    wait_until("1 本目が forward で止まらない", || {
        barrier.entered() >= 1
    })
    .await;
    assert_eq!(state.scheduler.in_flight(), 1, "同時生成が 1 本でない");

    // 2 本目: 待ち行列 (容量 1) に収まる。
    let b =
        tokio::spawn(
            async move { send(addr, "/v1/messages", Some(&anthropic_body(false, 8))).await },
        );
    wait_until("待ち行列が 1 にならない", || {
        state.scheduler.pending() == 1
    })
    .await;
    assert_eq!(state.scheduler.in_flight(), 1);

    // 3 本目: 待ち行列が満杯なので即座に 503 queue full。
    let started = Instant::now();
    let r = send(addr, "/v1/messages", Some(&anthropic_body(false, 8)))
        .await
        .unwrap();
    queue_full_envelope(&r, "queue full");
    assert!(
        started.elapsed() < IMMEDIATE,
        "queue full に {:?} かかった",
        started.elapsed()
    );
    // 飽和応答はキューもスロットも消費しない。
    assert_eq!(state.scheduler.pending(), 1);
    assert_eq!(state.scheduler.in_flight(), 1);

    // 解放: 1 本目は 200、2 本目はスロット 1 個のため 429 (slots busy) で
    // 文書化された封筒。どちらもパニックしない。
    barrier.release();
    let ra = a
        .await
        .expect("1 本目タスクがパニック")
        .expect("1 本目応答");
    assert_anthropic_ok(&ra, "single-slot #1");
    let rb = b
        .await
        .expect("2 本目タスクがパニック")
        .expect("2 本目応答");
    assert_eq!(
        rb.status,
        429,
        "スロット 1 個で待ち行列の 2 本目が 429 にならない: {:?}",
        rb.text()
    );
    let v = rb.json("slots busy");
    assert_eq!(v["type"], "error", "body = {v}");
    one_rid(&rb, "slots busy");

    // 解放後: スロットも許可も漏れず、後続が 200 で通る。
    wait_until("idle に戻らない", || {
        state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0
    })
    .await;
    assert_eq!(
        state.engine.lock().unwrap().slot_busy_count(),
        0,
        "完走後に busy スロットが残っている"
    );
    let ok = send(addr, "/v1/messages", Some(&anthropic_body(false, 8)))
        .await
        .unwrap();
    assert_anthropic_ok(&ok, "recovery");

    h.signal();
    h.wait_shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_slot_burst_rejects_excess_without_leaking() {
    let _serial = serial();
    let _env = BatchSlotsEnv::set(1);
    let barrier = Arc::new(Barrier::default());
    let state = build_state(
        Box::new(SingleSlotBarrierModel {
            ctx: CTX,
            barrier: barrier.clone(),
        }),
        1,
    );
    assert_eq!(
        state.engine.lock().unwrap().slot_count(),
        1,
        "DENNO_BATCH_SLOTS=1 が効いていない"
    );
    let mut h = Harness::start(state.clone()).await;
    let addr = h.addr;

    barrier.arm();
    let a = tokio::spawn(async move {
        send(
            addr,
            "/v1/messages",
            Some(&anthropic_body(false, HOLD_TOKENS)),
        )
        .await
    });
    wait_until("1 本目が forward で止まらない", || {
        barrier.entered() >= 1
    })
    .await;
    // 待ち行列を 1 本で埋める。
    let b =
        tokio::spawn(
            async move { send(addr, "/v1/messages", Some(&anthropic_body(false, 8))).await },
        );
    wait_until("待ち行列が 1 にならない", || {
        state.scheduler.pending() == 1
    })
    .await;

    // バースト: 8 本すべてが queue full で即拒否される (受付は増えない)。
    let mut burst = Vec::new();
    for i in 0..8 {
        let addr = addr;
        burst.push(tokio::spawn(async move {
            let rid = format!("burst-{i}");
            let r = send_req(
                addr,
                "POST",
                "/v1/messages",
                Some(&anthropic_body(false, 4)),
                Some(rid.as_bytes()),
            )
            .await;
            (i, r)
        }));
    }
    for t in burst {
        let (i, r) = t.await.expect("バーストタスクがパニック");
        let r = r.expect("バースト応答が接続エラー");
        queue_full_envelope(&r, &format!("burst #{i}"));
        assert_eq!(
            one_rid(&r, &format!("burst #{i}")),
            format!("burst-{i}"),
            "バーストで ID が変わった"
        );
    }
    assert_eq!(state.scheduler.pending(), 1, "バーストで待ち行列が増えた");
    assert_eq!(state.scheduler.in_flight(), 1, "バーストで同時生成が増えた");

    barrier.release();
    let ra = a
        .await
        .expect("1 本目タスクがパニック")
        .expect("1 本目応答");
    assert_anthropic_ok(&ra, "burst #1");
    let rb = b
        .await
        .expect("待ち行列タスクがパニック")
        .expect("待ち行列応答");
    assert_eq!(
        rb.status,
        429,
        "待ち行列の 2 本目が 429 でない: {:?}",
        rb.text()
    );

    wait_until("idle に戻らない", || {
        state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0
    })
    .await;
    assert_eq!(
        state.engine.lock().unwrap().slot_busy_count(),
        0,
        "バースト後に busy スロットが残っている"
    );
    // 回復: 4 本を順に流すとすべて 200。
    for i in 0..4 {
        let r = send(addr, "/v1/messages", Some(&anthropic_body(false, 8)))
            .await
            .unwrap();
        assert_anthropic_ok(&r, &format!("recovery #{i}"));
    }

    h.signal();
    h.wait_shutdown().await;
}
