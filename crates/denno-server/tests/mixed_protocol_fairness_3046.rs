//! Task 3046: OpenAI / Anthropic / Ollama 混在の**公平性**監査 (狭い同時実行
//! 上限 + 狭いキュー上限)。
//!
//! 監査で固定する契約:
//!
//! 1. 同時実行上限 (`Scheduler::max_active_sessions()` = 4) とキュー上限
//!    (`max_queue`) は**プロトコル非依存**。3 プロトコルのどれも同じ本数まで
//!    受理され、それを超えた分はプロトコル別の過負荷封筒で拒否される:
//!      - Anthropic: 503 `{"type":"error","error":{"type":"overloaded_error"}}`
//!      - OpenAI:    429 `{"error":{"type":"rate_limit_exceeded"}}`
//!      - Ollama:    503 `{"error":"..."}`
//!        いずれも `Retry-After: 1`、`application/json`、ストリーム断片 0 バイト。
//!        拒否は会計 (`in_flight` / `pending` / `RunStats`) を動かさない。
//! 2. 拒否の計数 (`denno_http_requests_total{endpoint,status}`) は、拒否した
//!    本数だけ単調増加し、受理 (200) は受理した本数だけ増える。プロトコル間で
//!    計数が混ざらない (公平性の台帳)。
//! 3. 飽和を解放すると、同時に走っていた 3 プロトコルの応答本文はそれぞれ
//!    自分の生成列だけを含み、他プロトコルの断片 (フレーミング) を含まない。
//! 4. 混在の波を繰り返しても KV スロットの予約 / 使用は 0 に戻る (slot leak 0)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` / `slot_reserved_total()` を期限付きで
//! ポーリングする。飽和は「スロット 4 本 + キュー上限」を観測してから作る。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Limits, Scheduler, QUEUE_RETRY_AFTER_SECS};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// このファイル内のテストを直列化する。メトリクス (`denno_http_requests_total`)
/// はプロセス全体の計器なので、2 本が同時にリクエストを投げると、片方の
/// `before` / `after` の差分にもう片方の分が混ざる (host 負荷とは無関係に
/// 既定の `--test-threads` で落ちる)。計器を読むテストは 1 本ずつに絞る。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn serial() -> tokio::sync::MutexGuard<'static, ()> {
    SERIAL.lock().await
}

const CONTEXT: usize = 512;
/// 1 forward あたりの delay (同時性を作るだけ。値は結果に影響しない)。
const DELAY_MS: u64 = 2;
/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// 停止フラグを立てるまで生成し続けるための上限 (到達しない)。
const ENDLESS_MAX_TOKENS: usize = 10_000;
/// 3 プロトコル x stream / 非 stream。
const KINDS: [&str; 6] = [
    "anthropic_json",
    "anthropic_sse",
    "openai_chat_json",
    "openai_chat_sse",
    "ollama_chat_json",
    "ollama_chat_stream",
];
/// スロットを埋める 4 本 (3 プロトコルを混ぜる)。
const HOLDERS: [&str; 4] = [
    "anthropic_json",
    "openai_chat_sse",
    "ollama_chat_json",
    "anthropic_sse",
];

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

/// `stop` が false の間は EOS を出さず生成し続け、true になった次の forward で
/// EOS を出す決定論モデル。`eos_ids()` も同じフラグを読むので、停止前の生成が
/// 途中で EOS 終了することはない。
struct GateModel {
    stop: Arc<AtomicBool>,
    delay: Duration,
}

impl Model for GateModel {
    fn context(&self) -> usize {
        CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        if self.stop.load(Ordering::SeqCst) {
            &[DUMMY_EOS]
        } else {
            &[]
        }
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        if self.stop.load(Ordering::SeqCst) {
            logits[DUMMY_EOS as usize] = 10.0;
        } else {
            logits[(last + 1) % DUMMY_VOCAB] = 5.0;
            logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

fn state_with(model: Box<dyn Model>, max_queue: usize, limits: Limits) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), max_queue, limits);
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

fn gate_state(stop: &Arc<AtomicBool>, max_queue: usize) -> Arc<AppState> {
    state_with(
        Box::new(GateModel { stop: stop.clone(), delay: Duration::from_millis(DELAY_MS) }),
        max_queue,
        Limits::default(),
    )
}

fn dummy_state(max_queue: usize) -> Arc<AppState> {
    state_with(Box::new(DummyModel), max_queue, Limits::default())
}

// ---------------------------------------------------------------------------
// リクエスト定義
// ---------------------------------------------------------------------------

/// プロトコルごとに**違う長さ**の生成をさせる (相互汚染を本文で検出するため)。
/// fallback chat template は末尾が固定トークンなので、プロンプトを変えても
/// 生成列は同じになる。よって max_tokens を 3 / 4 / 5 に分ける。
/// 同一プロトコル内の stream / 非 stream は同じ長さ = 同じ生成列。
fn tokens_for(kind: &str) -> usize {
    if kind.starts_with("anthropic") {
        3
    } else if kind.starts_with("openai") {
        4
    } else {
        5
    }
}

/// fallback chat template では content の語が末尾トークンにならないため、
/// プロンプトは全プロトコル共通でよい (差は max_tokens で付ける)。
const PROMPT: &str = "t0";

fn is_anthropic(kind: &str) -> bool {
    kind.starts_with("anthropic")
}

fn is_openai(kind: &str) -> bool {
    kind.starts_with("openai")
}

fn is_stream(kind: &str) -> bool {
    kind.ends_with("_sse") || kind == "ollama_chat_stream"
}

fn endpoint(kind: &str) -> &'static str {
    if is_anthropic(kind) {
        "/v1/messages"
    } else if is_openai(kind) {
        "/v1/chat/completions"
    } else {
        "/api/chat"
    }
}

fn spec(kind: &str, max_tokens: usize) -> (&'static str, Value) {
    let stream = is_stream(kind);
    let prompt = PROMPT;
    match kind {
        "anthropic_json" | "anthropic_sse" => (
            "/v1/messages",
            json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}]
            }),
        ),
        "openai_chat_json" | "openai_chat_sse" => (
            "/v1/chat/completions",
            json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}]
            }),
        ),
        "ollama_chat_json" | "ollama_chat_stream" => (
            "/api/chat",
            json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.0, "num_predict": max_tokens}
            }),
        ),
        other => panic!("未知の kind: {other}"),
    }
}

// ---------------------------------------------------------------------------
// HTTP ヘルパ
// ---------------------------------------------------------------------------

struct Resp {
    kind: &'static str,
    status: StatusCode,
    headers: HeaderMap,
    body: String,
}

async fn send(app: &Router, kind: &'static str, max_tokens: usize) -> Resp {
    let (uri, body) = spec(kind, max_tokens);
    let req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp { kind, status, headers, body: String::from_utf8_lossy(&bytes).into_owned() }
}

fn header_str(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string()
}

fn json_body(r: &Resp) -> Value {
    serde_json::from_str(&r.body)
        .unwrap_or_else(|e| panic!("[{}] 本文が JSON ではない ({e}): {:?}", r.kind, r.body))
}

fn retry_after_secs(r: &Resp) -> u64 {
    header_str(&r.headers, "retry-after").parse::<u64>().unwrap_or_else(|_| {
        panic!("[{}] Retry-After が無い/秒数でない: {:?}", r.kind, r.headers)
    })
}

async fn metrics_text(app: &Router) -> String {
    let req = Request::builder()
        .method(Method::GET)
        .uri("/metrics")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "/metrics が 200 でない");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Prometheus 本文から完全一致の系列値を読む (無ければ 0)。
fn counter(text: &str, series: &str) -> u64 {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .find_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            if k.trim() == series {
                v.trim().parse::<u64>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0)
}

fn http_series(ep: &str, status: u16) -> String {
    format!("denno_http_requests_total{{endpoint=\"{ep}\",status=\"{status}\"}}")
}

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + WAIT;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("{what}: {WAIT:?} 以内に条件が満たされない");
}

async fn wait_idle(state: &AppState) {
    wait_until("会計が 0 に戻る", || {
        state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
    })
    .await;
}

/// 過負荷 (キュー満杯) のプロトコル別封筒。受付前に拒否されるのでストリームは
/// 1 バイトも流れない。本文に載る `in_flight` の許容条件を呼び出し側が渡す。
fn assert_overflow_envelope_with(r: &Resp, accept: impl Fn(usize) -> bool, what: &str) {
    let ct = header_str(&r.headers, "content-type");
    assert!(
        ct.starts_with("application/json"),
        "[{}] キュー満杯が JSON で返っていない: content-type={ct:?} body={}",
        r.kind,
        r.body
    );
    assert_eq!(
        retry_after_secs(r),
        QUEUE_RETRY_AFTER_SECS,
        "[{}] Retry-After が {QUEUE_RETRY_AFTER_SECS} でない",
        r.kind
    );
    assert!(
        !r.body.contains("event:") && !r.body.starts_with("data:") && !r.body.contains("\"done\":"),
        "[{}] 拒否応答にストリーム断片が混ざる: {}",
        r.kind,
        r.body
    );
    // 生成テキストの混入 (別リクエストの漏れ) が無い。
    assert!(
        !r.body.contains("t5") && !r.body.contains("t6") && !r.body.contains("t7"),
        "[{}] 拒否応答に生成テキストが混ざる: {}",
        r.kind,
        r.body
    );

    let v = json_body(r);
    let check_in_flight = |msg: &str| {
        msg.split("in_flight = ")
            .nth(1)
            .and_then(|rest| {
                rest.split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse::<usize>().ok())
            })
            .is_some_and(&accept)
    };
    if is_anthropic(r.kind) {
        assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "[{}] 503 でない: {}", r.kind, r.body);
        assert_eq!(v["type"], "error", "[{}] body={v}", r.kind);
        assert_eq!(v["error"]["type"], "overloaded_error", "[{}] body={v}", r.kind);
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains("queue is full"), "[{}] 理由が本文に無い: {v}", r.kind);
        assert!(check_in_flight(msg), "[{}] in_flight が{what}: {v}", r.kind);
        assert!(
            v.get("error").and_then(|e| e.get("param")).is_none(),
            "[{}] OpenAI の封筒が混入: {v}",
            r.kind
        );
    } else if is_openai(r.kind) {
        assert_eq!(r.status, StatusCode::TOO_MANY_REQUESTS, "[{}] 429 でない: {}", r.kind, r.body);
        assert_eq!(v["error"]["type"], "rate_limit_exceeded", "[{}] body={v}", r.kind);
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains("queue is full"), "[{}] 理由が本文に無い: {v}", r.kind);
        assert!(check_in_flight(msg), "[{}] in_flight が{what}: {v}", r.kind);
        assert!(v.get("type").is_none(), "[{}] Anthropic の封筒が混入: {v}", r.kind);
    } else {
        assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "[{}] 503 でない: {}", r.kind, r.body);
        let msg = v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("[{}] error が文字列でない: {v}", r.kind));
        assert!(msg.contains("queue is full"), "[{}] 理由が本文に無い: {v}", r.kind);
        assert!(
            v.get("type").is_none() && v.get("error").and_then(|e| e.get("type")).is_none(),
            "[{}] 他プロトコルの封筒が混入: {v}",
            r.kind
        );
    }
}

/// 飽和時点の実測 `in_flight` を要求する。
fn assert_overflow_envelope(r: &Resp, in_flight: usize) {
    assert_overflow_envelope_with(r, |n| n == in_flight, &format!("実測値 {in_flight} でない"));
}

/// `in_flight` が [lo, hi] の範囲なら許す (競争下のバースト用)。
fn assert_overflow_envelope_range(r: &Resp, lo: usize, hi: usize) {
    assert_overflow_envelope_with(
        r,
        |n| (lo..=hi).contains(&n),
        &format!("{lo}..={hi} の範囲外"),
    );
}

/// 成功応答から自分の生成テキストを取り出す。
fn response_text(r: &Resp) -> String {
    if is_anthropic(r.kind) {
        if is_stream(r.kind) {
            r.body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter(|v| v["type"] == "content_block_delta")
                .filter_map(|v| v["delta"]["text"].as_str().map(str::to_string))
                .collect::<Vec<_>>()
                .join("")
        } else {
            json_body(r)["content"][0]["text"].as_str().unwrap_or("").to_string()
        }
    } else if is_openai(r.kind) {
        if is_stream(r.kind) {
            r.body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|d| *d != "[DONE]")
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter_map(|v| {
                    v["choices"][0]["delta"]["content"].as_str().map(str::to_string)
                })
                .collect::<Vec<_>>()
                .join("")
        } else {
            json_body(r)["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string()
        }
    } else if is_stream(r.kind) {
        r.body
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["done"] == json!(false))
            .filter_map(|v| v["message"]["content"].as_str().map(str::to_string))
            .collect::<Vec<_>>()
            .join("")
    } else {
        json_body(r)["message"]["content"].as_str().unwrap_or("").to_string()
    }
}

/// 他プロトコルのフレーミング断片が混ざっていないこと。
fn assert_framing_isolated(r: &Resp) {
    match (is_anthropic(r.kind), is_openai(r.kind)) {
        (true, _) => {
            assert!(!r.body.contains("chat.completion"), "[{}] OpenAI 断片: {}", r.kind, r.body);
            assert!(!r.body.contains("\"done\":true"), "[{}] Ollama 断片: {}", r.kind, r.body);
        }
        (_, true) => {
            assert!(!r.body.contains("message_start"), "[{}] Anthropic 断片: {}", r.kind, r.body);
            assert!(!r.body.contains("\"done\":true"), "[{}] Ollama 断片: {}", r.kind, r.body);
        }
        _ => {
            assert!(!r.body.contains("chat.completion"), "[{}] OpenAI 断片: {}", r.kind, r.body);
            assert!(!r.body.contains("message_start"), "[{}] Anthropic 断片: {}", r.kind, r.body);
        }
    }
}

// ---------------------------------------------------------------------------
// 飽和の組み立て
// ---------------------------------------------------------------------------

/// `kinds` を 1 本ずつ投入し、`in_flight` の増加を観測してから次を投げる
/// (同時投入の競争に依存しない)。
async fn fill_slots(
    app: &Router,
    state: &AppState,
    kinds: &[&'static str],
) -> Vec<tokio::task::JoinHandle<Resp>> {
    let mut handles = Vec::new();
    for (i, kind) in kinds.iter().enumerate() {
        let app = app.clone();
        let kind: &'static str = kind;
        handles.push(tokio::spawn(async move { send(&app, kind, ENDLESS_MAX_TOKENS).await }));
        wait_until("スロットが 1 本埋まる", || state.scheduler.in_flight() == i + 1).await;
    }
    handles
}

/// `kinds` を 1 本ずつ待ち行列へ積み、`pending` の増加を観測する。
async fn queue_jobs(
    app: &Router,
    state: &AppState,
    kinds: &[&'static str],
) -> Vec<tokio::task::JoinHandle<Resp>> {
    let mut handles = Vec::new();
    for (j, kind) in kinds.iter().enumerate() {
        let app = app.clone();
        let kind: &'static str = kind;
        handles.push(tokio::spawn(async move { send(&app, kind, ENDLESS_MAX_TOKENS).await }));
        wait_until("待ち行列が 1 本増える", || state.scheduler.pending() == j + 1).await;
    }
    handles
}

/// 停止フラグで全 Run を解放し、全て 200 で終わることを確かめる。
async fn release_and_drain(
    stop: &Arc<AtomicBool>,
    handles: Vec<tokio::task::JoinHandle<Resp>>,
) {
    stop.store(true, Ordering::SeqCst);
    for (i, h) in handles.into_iter().enumerate() {
        let r = tokio::time::timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("run {i} が停止後に完了しない"))
            .unwrap();
        assert_eq!(r.status, StatusCode::OK, "run {i} が 200 でない: {}", r.body);
    }
}

/// 台帳: 受理 (200) と拒否 (503/429) の増分が、投入した kind の内訳と一致する。
fn assert_http_ledger(before: &str, after: &str, admitted: &[&str], rejected: &[&str]) {
    let mut endpoints: Vec<&'static str> = Vec::new();
    for k in admitted.iter().chain(rejected.iter()) {
        let ep = endpoint(k);
        if !endpoints.contains(&ep) {
            endpoints.push(ep);
        }
    }
    for ep in endpoints {
        let want_ok = admitted.iter().filter(|k| endpoint(k) == ep).count() as u64;
        let series_ok = http_series(ep, 200);
        assert_eq!(
            counter(after, &series_ok) - counter(before, &series_ok),
            want_ok,
            "受理計数が内訳と違う: {series_ok}"
        );
        let want_503 = rejected
            .iter()
            .filter(|k| endpoint(k) == ep && !is_openai(k))
            .count() as u64;
        let series_503 = http_series(ep, 503);
        assert_eq!(
            counter(after, &series_503) - counter(before, &series_503),
            want_503,
            "503 の計数が内訳と違う: {series_503}"
        );
        let want_429 = rejected
            .iter()
            .filter(|k| endpoint(k) == ep && is_openai(k))
            .count() as u64;
        let series_429 = http_series(ep, 429);
        assert_eq!(
            counter(after, &series_429) - counter(before, &series_429),
            want_429,
            "429 の計数が内訳と違う: {series_429}"
        );
        // 拒否が 500 に化けていない。
        let series_500 = http_series(ep, 500);
        assert_eq!(
            counter(after, &series_500),
            counter(before, &series_500),
            "拒否が 500 に化けた: {series_500}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. 上限はプロトコル非依存: 各プロトコルが待ち行列の 1 枠を取れる
// ---------------------------------------------------------------------------

/// 3 プロトコルそれぞれを「キュー最後の 1 枠」に置き、別プロトコルの 3 種が
/// プロトコル別封筒で拒否されることを、6 通りの組で確かめる。
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn tight_caps_are_shared_equally_across_protocols() {
    let _g = serial().await;
    let slots = Scheduler::max_active_sessions();
    for queued in KINDS {
        let stop = Arc::new(AtomicBool::new(false));
        let state = gate_state(&stop, 1);
        let app = denno_server::router(state.clone());
        let before = metrics_text(&app).await;

        let mut handles = fill_slots(&app, &state, &HOLDERS).await;
        assert_eq!(state.scheduler.in_flight(), slots, "スロットが {slots} 本でない");

        handles.extend(queue_jobs(&app, &state, &[queued]).await);
        assert_eq!(state.scheduler.pending(), 1, "キュー上限 1 で待ちが 1 本でない");

        // 3 プロトコル 1 種ずつを拒否させる。
        let rejected = ["anthropic_sse", "openai_chat_sse", "ollama_chat_stream"];
        for kind in rejected {
            let r = send(&app, kind, ENDLESS_MAX_TOKENS).await;
            assert_overflow_envelope(&r, slots);
        }
        // 拒否は会計を動かさない。
        assert_eq!(state.scheduler.in_flight(), slots, "拒否で in_flight が動いた");
        assert_eq!(state.scheduler.pending(), 1, "拒否で pending が動いた");
        let st = state.scheduler.stats();
        assert_eq!(st.completed, 0, "拒否が完了として数えられた: {st:?}");
        assert_eq!(st.aborted_timeout, 0, "{st:?}");
        assert_eq!(st.aborted_disconnected, 0, "{st:?}");
        assert_eq!(st.aborted_error, 0, "{st:?}");

        release_and_drain(&stop, handles).await;
        wait_idle(&state).await;
        let after = metrics_text(&app).await;
        let mut admitted: Vec<&str> = HOLDERS.to_vec();
        admitted.push(queued);
        assert_http_ledger(&before, &after, &admitted, &rejected);
        let st = state.scheduler.stats();
        assert_eq!(st.completed, slots + 1, "完了数が合わない: {st:?}");
        assert_eq!(st.aborted_timeout, 0, "{st:?}");
        assert_eq!(st.aborted_disconnected, 0, "{st:?}");
        assert_eq!(st.aborted_error, 0, "{st:?}");
        assert_eq!(slot_busy(&state), 0, "queued={queued}: KV スロットが busy のまま");
        assert_eq!(slot_reserved(&state), 0, "queued={queued}: KV 予約が残る");
    }
}

// ---------------------------------------------------------------------------
// 2. キュー上限 2 の飽和で 6 種すべてがプロトコル別封筒 + 台帳一致
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn saturated_queue_rejects_every_kind_with_exact_ledger() {
    let _g = serial().await;
    let stop = Arc::new(AtomicBool::new(false));
    let state = gate_state(&stop, 2);
    let app = denno_server::router(state.clone());
    let slots = Scheduler::max_active_sessions();

    let before = metrics_text(&app).await;
    let mut handles = fill_slots(&app, &state, &HOLDERS).await;
    let queued = ["openai_chat_sse", "ollama_chat_stream"];
    handles.extend(queue_jobs(&app, &state, &queued).await);
    assert_eq!(state.scheduler.in_flight(), slots, "飽和時に in_flight が 4 でない");
    assert_eq!(state.scheduler.pending(), 2, "飽和時にキューが 2 でない");

    // 6 種すべてを拒否させる (各プロトコル x stream/非 stream)。
    for kind in KINDS {
        let r = send(&app, kind, ENDLESS_MAX_TOKENS).await;
        assert_overflow_envelope(&r, slots);
    }
    assert_eq!(state.scheduler.in_flight(), slots, "拒否で in_flight が動いた");
    assert_eq!(state.scheduler.pending(), 2, "拒否で pending が動いた");

    release_and_drain(&stop, handles).await;
    wait_idle(&state).await;
    let after = metrics_text(&app).await;
    let mut admitted: Vec<&str> = HOLDERS.to_vec();
    admitted.extend_from_slice(&queued);
    assert_http_ledger(&before, &after, &admitted, &KINDS);
    let st = state.scheduler.stats();
    assert_eq!(st.completed, slots + 2, "完了数が合わない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "飽和解放後に KV スロットが busy");
    assert_eq!(slot_reserved(&state), 0, "飽和解放後に KV 予約が残る");
}

// ---------------------------------------------------------------------------
// 3. 同時実行でも応答本文は自分の生成列だけ (相互汚染ゼロ)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn simultaneous_mixed_protocols_no_cross_leakage() {
    let _g = serial().await;
    // キューを広げて 6 本とも受理させる (拒否の検証は test 1 / 2 / 4 の担当)。
    let state = dummy_state(8);
    let app = denno_server::router(state.clone());

    // 各 kind を単独で走らせた基準本文 (プロトコルごとに生成長が違う)。
    let mut baseline = Vec::new();
    for kind in KINDS {
        let r = send(&app, kind, tokens_for(kind)).await;
        assert_eq!(r.status, StatusCode::OK, "[{kind}] 基準応答が 200 でない: {}", r.body);
        let text = response_text(&r);
        assert!(!text.is_empty(), "[{kind}] 基準本文が空");
        baseline.push((kind, text));
    }
    let stats_before = state.scheduler.stats();
    // 検出可能性の担保: 3 プロトコルの基準本文が互いに違う。
    let text_of = |k: &str| baseline.iter().find(|(b, _)| *b == k).unwrap().1.clone();
    assert_ne!(
        text_of("anthropic_json"),
        text_of("openai_chat_json"),
        "Anthropic と OpenAI の基準本文が同じで、汚染を検出できない"
    );
    assert_ne!(
        text_of("anthropic_json"),
        text_of("ollama_chat_json"),
        "Anthropic と Ollama の基準本文が同じで、汚染を検出できない"
    );
    assert_ne!(
        text_of("openai_chat_json"),
        text_of("ollama_chat_json"),
        "OpenAI と Ollama の基準本文が同じで、汚染を検出できない"
    );

    // 6 種を同時投入 → 全 200 (キュー 8 なので取りこぼし無し)。
    let mut tasks = Vec::new();
    for kind in KINDS {
        let app = app.clone();
        tasks.push(tokio::spawn(async move { send(&app, kind, tokens_for(kind)).await }));
    }
    for t in tasks {
        let r = tokio::time::timeout(WAIT, t).await.expect("同時要求が完了しない").unwrap();
        assert_eq!(r.status, StatusCode::OK, "[{}] 200 でない: {}", r.kind, r.body);
        let want = baseline.iter().find(|(k, _)| *k == r.kind).unwrap().1.clone();
        assert_eq!(
            response_text(&r).trim_end(),
            want.trim_end(),
            "[{}] 自分の生成列と一致しない (汚染): {}",
            r.kind,
            r.body
        );
        assert_framing_isolated(&r);
    }

    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(
        st.completed - stats_before.completed,
        KINDS.len(),
        "完了数が合わない: {st:?} (基準 {stats_before:?})"
    );
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "完了後に KV スロットが busy");
    assert_eq!(slot_reserved(&state), 0, "完了後に KV 予約が残る");
}

// ---------------------------------------------------------------------------
// 4. 狭いキュー上限 (1) で混在バースト: 受理はどれも正しく、漏れは 0
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn tight_cap_mixed_burst_is_all_or_envelope_and_leak_free() {
    let _g = serial().await;
    let state = dummy_state(1);
    let app = denno_server::router(state.clone());

    let mut baseline = Vec::new();
    for kind in KINDS {
        let r = send(&app, kind, tokens_for(kind)).await;
        assert_eq!(r.status, StatusCode::OK, "[{kind}] 基準応答が 200 でない: {}", r.body);
        baseline.push((kind, response_text(&r)));
    }

    let before = metrics_text(&app).await;
    let stats_before = state.scheduler.stats();
    let mut tasks = Vec::new();
    for kind in KINDS {
        let app = app.clone();
        tasks.push(tokio::spawn(async move { send(&app, kind, tokens_for(kind)).await }));
    }

    let mut ok = 0usize;
    let mut rejected = 0usize;
    let mut per_kind_ok = std::collections::HashMap::<&'static str, usize>::new();
    for t in tasks {
        let r = tokio::time::timeout(WAIT, t).await.expect("同時要求が完了しない").unwrap();
        match r.status {
            StatusCode::OK => {
                ok += 1;
                *per_kind_ok.entry(r.kind).or_default() += 1;
                let want = baseline.iter().find(|(k, _)| *k == r.kind).unwrap().1.clone();
                assert_eq!(
                    response_text(&r).trim_end(),
                    want.trim_end(),
                    "[{}] 汚染: {}",
                    r.kind,
                    r.body
                );
                assert_framing_isolated(&r);
            }
            StatusCode::SERVICE_UNAVAILABLE | StatusCode::TOO_MANY_REQUESTS => {
                rejected += 1;
                // 拒否時点の in_flight は 0..=slots。0 は「前の Run が全部終わり、
                // ワーカーがまだ待ちを pull していない」窓で、キューは満杯のまま
                // (この窓の存在自体が観測結果。会計は pending=1 / in_flight=0)。
                assert_overflow_envelope_range(&r, 0, Scheduler::max_active_sessions());
            }
            other => panic!("[{}] 想定外の status {other}: {}", r.kind, r.body),
        }
    }
    assert_eq!(ok + rejected, KINDS.len(), "応答数が合わない");
    // 拒否の本数は投入の重なり方で変わる (全 6 本が隙間なく走れば 0 本もあり得る)。
    // 決定的な拒否の検証は test 1 / 2 が担う。ここでは「200 か封筒のどちらか」と
    // 「どの 200 も自分の生成列」「漏れ 0」を固定する。

    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(
        st.completed - stats_before.completed,
        ok,
        "完了数が 200 の本数と違う: {st:?} ok={ok} (基準 {stats_before:?})"
    );
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "バースト後に KV スロットが busy");
    assert_eq!(slot_reserved(&state), 0, "バースト後に KV 予約が残る");

    // 台帳: 各エンドポイントの 200 は kind 別の成功数と一致し、合計 = 6。
    let after = metrics_text(&app).await;
    let mut total = 0u64;
    for ep in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        let series = http_series(ep, 200);
        let got = counter(&after, &series) - counter(&before, &series);
        let want: usize = per_kind_ok
            .iter()
            .filter(|(k, _)| endpoint(k) == ep)
            .map(|(_, n)| *n)
            .sum();
        assert_eq!(got, want as u64, "200 の計数が内訳と違う: {series}");
        total += got;
    }
    assert_eq!(total, ok as u64, "200 の合計が成功数と違う");
}

// ---------------------------------------------------------------------------
// 5. 混在の波を繰り返してもスロットは毎回 0 に戻る (slot leak 0)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn repeated_mixed_waves_release_every_slot() {
    let _g = serial().await;
    let stop = Arc::new(AtomicBool::new(false));
    let state = gate_state(&stop, 2);
    let app = denno_server::router(state.clone());
    let slots = Scheduler::max_active_sessions();

    let queued_kinds = ["anthropic_sse", "openai_chat_sse"];
    let mut total_completed = 0usize;
    for wave in 0..3usize {
        stop.store(false, Ordering::SeqCst);
        let mut handles = fill_slots(&app, &state, &HOLDERS).await;
        handles.extend(queue_jobs(&app, &state, &queued_kinds).await);
        assert_eq!(state.scheduler.in_flight(), slots, "wave {wave}: in_flight が 4 でない");
        assert_eq!(state.scheduler.pending(), 2, "wave {wave}: pending が 2 でない");

        // 3 プロトコルの拒否封筒を毎波確認 (プロトコルが交互に偏らない)。
        for kind in ["anthropic_json", "openai_chat_json", "ollama_chat_json"] {
            let r = send(&app, kind, ENDLESS_MAX_TOKENS).await;
            assert_overflow_envelope(&r, slots);
        }

        release_and_drain(&stop, handles).await;
        wait_idle(&state).await;
        total_completed += slots + queued_kinds.len();
        let st = state.scheduler.stats();
        assert_eq!(st.completed, total_completed, "wave {wave}: 完了数の累計が合わない: {st:?}");
        assert_eq!(st.aborted_timeout, 0, "wave {wave}: {st:?}");
        assert_eq!(st.aborted_disconnected, 0, "wave {wave}: {st:?}");
        assert_eq!(st.aborted_error, 0, "wave {wave}: {st:?}");
        assert_eq!(slot_busy(&state), 0, "wave {wave}: KV スロットが busy のまま");
        assert_eq!(slot_reserved(&state), 0, "wave {wave}: KV 予約が残る");
    }
}
