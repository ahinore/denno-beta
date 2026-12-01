//! Task 2796: プロトコル混在の同時ストレス (キュー飽和) と
//! キュー満杯 / リクエスト期限の封筒監査。
//!
//! 監査で固定する契約 (実装 `src/scheduler.rs` の `enqueue` / `expired` /
//! `send_error`、`src/lib.rs` の `queue_full_error`、`src/openai.rs` /
//! `src/ollama.rs` の `queue_full`、`src/metrics.rs` の HTTP カウンタ):
//!
//! 1. スロット 4 本を無限生成 (停止フラグで解放) で埋め、キュー容量 4 を
//!    待ち行列 4 本で埋めた **決定的な飽和状態** で、Anthropic / OpenAI /
//!    Ollama の stream / 非 stream の 6 種を投げると、すべて受付前に拒否され、
//!    プロトコル別の封筒で返る:
//!      - Anthropic: 503 `{"type":"error","error":{"type":"overloaded_error",...}}`
//!      - OpenAI:    429 `{"error":{"type":"rate_limit_exceeded",...}}`
//!      - Ollama:    503 `{"error":"..."}`
//!        いずれも `Retry-After: 1` を持ち、SSE / NDJSON を 1 バイトも流さない
//!        (`content-type: application/json`、`event:` / `data:` / `"done":true` 無し)。
//!        拒否は会計 (`in_flight` / `pending` / `RunStats`) を動かさない。
//! 2. 拒否の計数 (`denno_http_requests_total{endpoint,status}`) は波ごとに
//!    ちょうど拒否数だけ単調増加し、受理した要求の 200 は増えない。
//! 3. リクエスト期限 (`Limits::request`) を跨いだ 6 種は、非 stream が 500 の
//!    プロトコル別エラー封筒、stream が 200 + プロトコル別のエラーイベント
//!    (Anthropic `event: error` / OpenAI `data: {"error":...}` + `[DONE]` /
//!    Ollama `{"error":...}` 行) で返り、会計は `aborted_timeout` に 6 回・
//!    スロットは 0 に戻る。
//! 4. 飽和の解放後、6 種の同時要求は自分のプロトコルの封筒と自分の生成列
//!    (`t5 t6 t7 t8`) を返す (相互汚染ゼロ)。
//!
//! 決定論性: 固定 sleep で状態を作らず、`in_flight()` / `pending()` /
//! `stats()` / `slot_busy_count()` を期限付きでポーリングする。飽和は
//! 「スロット 4 本 + キュー 1 本」を観測してから作るため、14 本同時投入の
//! ような競争に依存しない。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Limits, Scheduler, QUEUE_RETRY_AFTER_SECS};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CONTEXT: usize = 512;
/// 1 forward あたりの delay (同時性を確実にするだけ。値は結果に影響しない)。
const DELAY_MS: u64 = 2;
/// 状態遷移の期限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(30);
/// 飽和を作るときのキュー容量。スロット 4 本を埋めた後、この深さまで待ちを
/// 積んでから拒否を測る (容量 1 だと 4 本の同時投入自体が拒否される)。
const MAX_QUEUE: usize = 4;
/// 停止フラグを立てるまで生成し続けるための上限 (到達しない)。
const ENDLESS_MAX_TOKENS: usize = 10_000;

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

/// `stop` が false の間は EOS を出さず生成し続け、true になった次の forward で
/// EOS を出す決定論モデル。`eos_ids()` も同じフラグを読むため、停止前の生成が
/// 途中で EOS 終了することはない (切断 / 期限テストと同じ契約)。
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
            // 停止指示: 次のサンプルを EOS に固定する。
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

// ---------------------------------------------------------------------------
// リクエスト定義 (3 プロトコル x stream / 非 stream)
// ---------------------------------------------------------------------------

const KINDS: [&str; 6] = [
    "anthropic_json",
    "anthropic_sse",
    "openai_chat_json",
    "openai_chat_sse",
    "ollama_chat_json",
    "ollama_chat_stream",
];

fn spec(kind: &str, max_tokens: usize) -> (&'static str, Value) {
    let stream = matches!(kind, "anthropic_sse" | "openai_chat_sse" | "ollama_chat_stream");
    match kind {
        "anthropic_json" | "anthropic_sse" => (
            "/v1/messages",
            json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}]
            }),
        ),
        "openai_chat_json" | "openai_chat_sse" => (
            "/v1/chat/completions",
            json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}]
            }),
        ),
        "ollama_chat_json" | "ollama_chat_stream" => (
            "/api/chat",
            json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens}
            }),
        ),
        other => panic!("未知の kind: {other}"),
    }
}

fn is_anthropic(kind: &str) -> bool {
    kind.starts_with("anthropic")
}

fn is_openai(kind: &str) -> bool {
    kind.starts_with("openai")
}

fn is_stream(kind: &str) -> bool {
    kind.ends_with("_sse") || kind == "ollama_chat_stream"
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
    header_str(&r.headers, "retry-after")
        .parse::<u64>()
        .unwrap_or_else(|_| {
            panic!(
                "[{}] Retry-After が無い/秒数でない: {:?}",
                r.kind, r.headers
            )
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

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

/// 状態 `pred` が真になるまで待つ (期限付き)。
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

/// 会計が 0 に戻るまで待つ (`pending` と `in_flight` の両方)。
async fn wait_idle(state: &AppState) {
    wait_until("会計が 0 に戻る", || {
        state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
    })
    .await;
}

// ---------------------------------------------------------------------------
// 封筒の検証
// ---------------------------------------------------------------------------

/// キュー満杯の封筒。受付前に拒否されるので SSE / NDJSON は始まらない。
/// `in_flight` は飽和時点の実測値 (task 2796 で固定値 1 から修正) を要求する。
fn assert_overflow_envelope(r: &Resp, in_flight: usize) {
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
    // 拒否はストリームを開始しない (SSE / NDJSON の 1 バイトも流れない)。
    assert!(
        !r.body.contains("event:") && !r.body.starts_with("data:") && !r.body.contains("\"done\":"),
        "[{}] 拒否応答にストリーム断片が混ざる: {}",
        r.kind,
        r.body
    );
    // 生成テキストの混入 (別リクエストの漏れ) が無い。
    assert!(
        !r.body.contains("t5"),
        "[{}] 拒否応答に生成テキストが混ざる: {}",
        r.kind,
        r.body
    );

    let v = json_body(r);
    let want_in_flight = format!("in_flight = {in_flight}");
    if is_anthropic(r.kind) {
        assert_eq!(
            r.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "[{}] 503 でない: {}",
            r.kind,
            r.body
        );
        assert_eq!(v["type"], "error", "[{}] body={v}", r.kind);
        assert_eq!(
            v["error"]["type"], "overloaded_error",
            "[{}] body={v}",
            r.kind
        );
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains("queue is full"), "[{}] 理由が本文に無い: {v}", r.kind);
        assert!(
            msg.contains(&want_in_flight),
            "[{}] in_flight が実測値でない: {v}",
            r.kind
        );
        // OpenAI / Ollama の封筒が混ざらない。
        assert!(
            v.get("error").and_then(|e| e.get("param")).is_none(),
            "[{}] OpenAI の封筒が混入: {v}",
            r.kind
        );
    } else if is_openai(r.kind) {
        assert_eq!(
            r.status,
            StatusCode::TOO_MANY_REQUESTS,
            "[{}] 429 でない: {}",
            r.kind,
            r.body
        );
        assert_eq!(
            v["error"]["type"], "rate_limit_exceeded",
            "[{}] body={v}",
            r.kind
        );
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains("queue is full"), "[{}] 理由が本文に無い: {v}", r.kind);
        assert!(
            msg.contains(&want_in_flight),
            "[{}] in_flight が実測値でない: {v}",
            r.kind
        );
        assert!(
            v.get("type").is_none(),
            "[{}] Anthropic の封筒が混入: {v}",
            r.kind
        );
    } else {
        assert_eq!(
            r.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "[{}] 503 でない: {}",
            r.kind,
            r.body
        );
        let msg = v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("[{}] error が文字列でない: {v}", r.kind));
        assert!(
            msg.contains("queue is full"),
            "[{}] 理由が本文に無い: {v}",
            r.kind
        );
        // Anthropic / OpenAI の封筒が混ざらない。
        assert!(
            v.get("type").is_none() && v.get("error").and_then(|e| e.get("type")).is_none(),
            "[{}] 他プロトコルの封筒が混入: {v}",
            r.kind
        );
    }
}

/// リクエスト期限超過の封筒 (非 stream は 500、stream は 200 + エラーイベント)。
fn assert_timeout_envelope(r: &Resp) {
    let timeout_msg = |m: &str| {
        // 2 経路ある: 実行中に期限を跨いだ "request wall clock" と、待ち行列で
        // 期限を跨いだ "queue/slot wait" (admit 予算 = request の min)。どちらも
        // 同じ 500 封筒で、本文に timeout と KV 解放が載る。
        m.contains("timeout")
            && (m.contains("request wall clock") || m.contains("queue/slot wait"))
            && m.contains("KV slot released")
    };
    if !is_stream(r.kind) {
        assert_eq!(
            r.status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "[{}] 期限超過が 500 でない: {}",
            r.kind,
            r.body
        );
        let v = json_body(r);
        if is_anthropic(r.kind) {
            assert_eq!(v["type"], "error", "[{}] body={v}", r.kind);
            assert_eq!(v["error"]["type"], "api_error", "[{}] body={v}", r.kind);
            assert!(
                timeout_msg(v["error"]["message"].as_str().unwrap_or("")),
                "[{}] 本文が期限超過を説明していない: {v}",
                r.kind
            );
            assert!(
                v.get("error").and_then(|e| e.get("param")).is_none(),
                "[{}] OpenAI の封筒が混入: {v}",
                r.kind
            );
        } else if is_openai(r.kind) {
            assert_eq!(v["error"]["type"], "server_error", "[{}] body={v}", r.kind);
            assert!(
                timeout_msg(v["error"]["message"].as_str().unwrap_or("")),
                "[{}] 本文が期限超過を説明していない: {v}",
                r.kind
            );
            assert!(v.get("type").is_none(), "[{}] Anthropic の封筒が混入: {v}", r.kind);
        } else {
            let msg = v["error"]
                .as_str()
                .unwrap_or_else(|| panic!("[{}] error が文字列でない: {v}", r.kind));
            assert!(
                timeout_msg(msg),
                "[{}] 本文が期限超過を説明していない: {v}",
                r.kind
            );
            assert!(
                v.get("type").is_none(),
                "[{}] 他プロトコルの封筒が混入: {v}",
                r.kind
            );
        }
        return;
    }

    // stream: HTTP は 200 で始まり、本文にプロトコル別のエラーが載る。
    assert_eq!(r.status, StatusCode::OK, "[{}] stream が 200 でない: {}", r.kind, r.body);
    if is_anthropic(r.kind) {
        assert_eq!(
            header_str(&r.headers, "content-type"),
            "text/event-stream",
            "[{}] content-type が SSE でない",
            r.kind
        );
        assert!(
            r.body.contains("event: error"),
            "[{}] error イベントが無い: {}",
            r.kind,
            r.body
        );
        let err = r
            .body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v["type"] == "error")
            .unwrap_or_else(|| panic!("[{}] error data が無い: {}", r.kind, r.body));
        assert_eq!(err["error"]["type"], "api_error", "[{}] body={err}", r.kind);
        assert!(
            timeout_msg(err["error"]["message"].as_str().unwrap_or("")),
            "[{}] 本文が期限超過を説明していない: {err}",
            r.kind
        );
    } else if is_openai(r.kind) {
        assert!(
            r.body.trim_end().ends_with("data: [DONE]"),
            "[{}] 終端が [DONE] でない: {}",
            r.kind,
            r.body
        );
        let err = r
            .body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("error").is_some())
            .unwrap_or_else(|| panic!("[{}] error chunk が無い: {}", r.kind, r.body));
        assert_eq!(err["error"]["type"], "server_error", "[{}] body={err}", r.kind);
        assert!(
            timeout_msg(err["error"]["message"].as_str().unwrap_or("")),
            "[{}] 本文が期限超過を説明していない: {err}",
            r.kind
        );
    } else {
        let lines: Vec<Value> = r
            .body
            .lines()
            .map(|l| {
                serde_json::from_str(l)
                    .unwrap_or_else(|e| panic!("[{}] NDJSON 行が JSON でない ({e}): {l:?}", r.kind))
            })
            .collect();
        let last = lines
            .last()
            .unwrap_or_else(|| panic!("[{}] NDJSON が空", r.kind));
        let msg = last["error"]
            .as_str()
            .unwrap_or_else(|| panic!("[{}] 最終行が error でない: {last}", r.kind));
        assert!(
            timeout_msg(msg),
            "[{}] 本文が期限超過を説明していない: {last}",
            r.kind
        );
        assert!(
            !r.body.contains("chat.completion") && !r.body.contains("message_start"),
            "[{}] 他プロトコルの断片が混入: {}",
            r.kind,
            r.body
        );
    }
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
            json_body(r)["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .to_string()
        }
    } else if is_openai(r.kind) {
        if is_stream(r.kind) {
            r.body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|d| *d != "[DONE]")
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter_map(|v| {
                    v["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(str::to_string)
                })
                .collect::<Vec<_>>()
                .join("")
        } else {
            json_body(r)["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string()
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
        json_body(r)["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

// ---------------------------------------------------------------------------
// 1. 決定的な飽和 → 6 種すべてがプロトコル別封筒で拒否され、計数が単調増加
// ---------------------------------------------------------------------------

/// このバイナリのテストはプロセス全体で共有される Prometheus カウンタ
/// (`metrics.rs` の static) の差分を検証する。並列実行すると他のテストの要求が
/// 同じ series を進めて差分がぶれるため、3 本を直列化する。
fn serial() -> &'static tokio::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn saturation_rejects_all_protocols_with_exact_envelopes_and_monotonic_counters() {
    let _serial = serial().lock().await;
    let stop = Arc::new(AtomicBool::new(false));
    let state = state_with(
        Box::new(GateModel { stop: stop.clone(), delay: Duration::from_millis(DELAY_MS) }),
        MAX_QUEUE,
        Limits::default(),
    );
    let app = denno_server::router(state.clone());
    let slots = Scheduler::max_active_sessions();

    // 4 スロットを無限生成で埋める。キュー容量ぶんの余裕があるので、1 本ずつ
    // 投入して in_flight の増加を観測してから次を投げる (同時投入の競争を使わない)。
    let mut holders = Vec::new();
    for (i, kind) in ["anthropic_json", "openai_chat_json", "ollama_chat_json", "anthropic_json"]
        .iter()
        .enumerate()
    {
        let app = app.clone();
        let kind: &'static str = kind;
        holders.push(tokio::spawn(async move { send(&app, kind, ENDLESS_MAX_TOKENS).await }));
        wait_until("スロットが 1 本埋まる", || {
            state.scheduler.in_flight() == i + 1
        })
        .await;
    }
    assert_eq!(state.scheduler.pending(), 0, "スロット充填中に待ちが残った");

    // キュー容量 (MAX_QUEUE) まで待ちを積む。スロットが空かないので pull されない。
    let mut fillers = Vec::new();
    for j in 0..MAX_QUEUE {
        let app = app.clone();
        fillers.push(tokio::spawn(async move { send(&app, "openai_chat_json", ENDLESS_MAX_TOKENS).await }));
        wait_until("待ち行列が 1 本増える", || state.scheduler.pending() == j + 1).await;
    }
    assert_eq!(state.scheduler.in_flight(), slots, "飽和時に in_flight が 4 でない");
    assert_eq!(state.scheduler.pending(), MAX_QUEUE, "飽和時にキューが満杯でない");

    // 飽和を作る前の拒否計数。
    let before = metrics_text(&app).await;
    let a503 = "denno_http_requests_total{endpoint=\"/v1/messages\",status=\"503\"}";
    let o429 = "denno_http_requests_total{endpoint=\"/v1/chat/completions\",status=\"429\"}";
    let l503 = "denno_http_requests_total{endpoint=\"/api/chat\",status=\"503\"}";
    let a200 = "denno_http_requests_total{endpoint=\"/v1/messages\",status=\"200\"}";
    let o200 = "denno_http_requests_total{endpoint=\"/v1/chat/completions\",status=\"200\"}";
    let l200 = "denno_http_requests_total{endpoint=\"/api/chat\",status=\"200\"}";
    let (a0, o0, l0) = (counter(&before, a503), counter(&before, o429), counter(&before, l503));
    let (a2_0, o2_0, l2_0) = (counter(&before, a200), counter(&before, o200), counter(&before, l200));

    // 2 波: 各波 6 種 (stream / 非 stream の両方) を順に投げる。
    for wave in 0..2usize {
        for kind in KINDS {
            let r = send(&app, kind, ENDLESS_MAX_TOKENS).await;
            assert_overflow_envelope(&r, slots);
            let _ = wave;
        }
        // 拒否は会計を動かさない。
        assert_eq!(state.scheduler.in_flight(), slots, "wave {wave}: in_flight が動いた");
        assert_eq!(
            state.scheduler.pending(),
            MAX_QUEUE,
            "wave {wave}: pending が動いた"
        );
        let st = state.scheduler.stats();
        assert_eq!(st.completed, 0, "wave {wave}: 拒否が完了として数えられた: {st:?}");
        assert_eq!(st.aborted_timeout, 0, "wave {wave}: {st:?}");
        assert_eq!(st.aborted_disconnected, 0, "wave {wave}: {st:?}");
        assert_eq!(st.aborted_error, 0, "wave {wave}: {st:?}");
    }

    let after = metrics_text(&app).await;
    // 波ごとにちょうど 2 本ずつ (json + sse) 拒否されている。
    assert_eq!(counter(&after, a503) - a0, 4, "Anthropic 503 の計数が 4 でない");
    assert_eq!(counter(&after, o429) - o0, 4, "OpenAI 429 の計数が 4 でない");
    assert_eq!(counter(&after, l503) - l0, 4, "Ollama 503 の計数が 4 でない");
    // 受理 (200) は 1 本も増えていない (拒否と受理の混線が無い)。
    assert_eq!(counter(&after, a200), a2_0, "Anthropic 200 が増えた");
    assert_eq!(counter(&after, o200), o2_0, "OpenAI 200 が増えた");
    assert_eq!(counter(&after, l200), l2_0, "Ollama 200 が増えた");
    // 単調性 (同じスナップショットの再読みで減らない)。
    let again = metrics_text(&app).await;
    for series in [a503, o429, l503] {
        assert!(
            counter(&again, series) >= counter(&after, series),
            "拒否計数が減った: {series}"
        );
    }

    // 停止フラグでスロット 4 本 + 待ち MAX_QUEUE 本を解放する。
    stop.store(true, Ordering::SeqCst);
    for (i, h) in holders.into_iter().enumerate() {
        let r = tokio::time::timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("holder {i} が停止後に完了しない"))
            .unwrap();
        assert_eq!(r.status, StatusCode::OK, "holder {i} が 200 でない: {}", r.body);
    }
    for (i, h) in fillers.into_iter().enumerate() {
        let r = tokio::time::timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("待ち行列 {i} が停止後に完了しない"))
            .unwrap();
        assert_eq!(r.status, StatusCode::OK, "待ち行列 {i} が 200 でない: {}", r.body);
    }

    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(
        st.completed,
        slots + MAX_QUEUE,
        "完了数が合わない: {st:?}"
    );
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "飽和解放後に KV スロットが busy");
    assert_eq!(slot_reserved(&state), 0, "飽和解放後に KV 予約が残る");
}

// ---------------------------------------------------------------------------
// 2. リクエスト期限 → 6 種すべてがプロトコル別エラー封筒、会計は timeout
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn request_timeout_rejects_all_protocols_with_exact_envelopes() {
    let _serial = serial().lock().await;
    let stop = Arc::new(AtomicBool::new(false));
    let limits = Limits {
        request: Duration::from_millis(150),
        ..Limits::default()
    };
    let state = state_with(
        Box::new(GateModel { stop, delay: Duration::from_millis(DELAY_MS) }),
        8,
        limits,
    );
    let app = denno_server::router(state.clone());

    let before = metrics_text(&app).await;
    let timeout_series = "denno_requests_aborted_total{reason=\"timeout\"}";
    let t0 = counter(&before, timeout_series);

    // 6 種を同時に投げる (スロット 4 本 + 待ち 2 本)。
    let mut tasks = Vec::new();
    for kind in KINDS {
        let app = app.clone();
        tasks.push(tokio::spawn(async move { send(&app, kind, ENDLESS_MAX_TOKENS).await }));
    }
    for t in tasks {
        let r = tokio::time::timeout(WAIT, t)
            .await
            .expect("期限超過の応答が返らない")
            .unwrap();
        assert_timeout_envelope(&r);
    }

    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(st.aborted_timeout, KINDS.len(), "期限打ち切りの計数が合わない: {st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "期限打ち切り後に KV スロットが busy");
    assert_eq!(slot_reserved(&state), 0, "期限打ち切り後に KV 予約が残る");

    let after = metrics_text(&app).await;
    assert_eq!(
        counter(&after, timeout_series) - t0,
        KINDS.len() as u64,
        "timeout 計数が単調増加していない"
    );
    // 非 stream は 500、stream は 200 で、それぞれ 1 本ずつ。
    for (ep, code) in [
        ("/v1/messages", 500),
        ("/v1/chat/completions", 500),
        ("/api/chat", 500),
    ] {
        let series = format!("denno_http_requests_total{{endpoint=\"{ep}\",status=\"{code}\"}}");
        assert_eq!(
            counter(&after, &series) - counter(&before, &series),
            1,
            "500 の計数が 1 でない: {series}"
        );
    }
    for ep in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        let series = format!("denno_http_requests_total{{endpoint=\"{ep}\",status=\"200\"}}");
        assert_eq!(
            counter(&after, &series) - counter(&before, &series),
            1,
            "200 の計数が 1 でない: {series}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 飽和の解放後、6 種の同時要求は自分の生成列だけを返す (相互汚染ゼロ)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn mixed_concurrent_success_has_no_cross_request_leakage() {
    let _serial = serial().lock().await;
    let stop = Arc::new(AtomicBool::new(false));
    let state = state_with(
        Box::new(GateModel { stop, delay: Duration::from_millis(DELAY_MS) }),
        8,
        Limits::default(),
    );
    let app = denno_server::router(state.clone());

    // max_tokens = 4 → 決定的ダミーは "t5 t6 t7 t8" を返す。
    let mut tasks = Vec::new();
    for kind in KINDS {
        let app = app.clone();
        tasks.push(tokio::spawn(async move { send(&app, kind, 4).await }));
    }
    for t in tasks {
        let r = tokio::time::timeout(WAIT, t)
            .await
            .expect("同時要求が完了しない")
            .unwrap();
        assert_eq!(r.status, StatusCode::OK, "[{}] 200 でない: {}", r.kind, r.body);
        assert_eq!(
            response_text(&r).trim_end(),
            "t5 t6 t7 t8",
            "[{}] 自分の生成列と一致しない (汚染): {}",
            r.kind,
            r.body
        );
        // 他プロトコルの断片が混ざらない (フレーミング分離)。
        if is_anthropic(r.kind) {
            assert!(!r.body.contains("chat.completion"), "[{}] OpenAI 断片: {}", r.kind, r.body);
            assert!(!r.body.contains("\"done\":true"), "[{}] Ollama 断片: {}", r.kind, r.body);
        } else if is_openai(r.kind) {
            assert!(!r.body.contains("message_start"), "[{}] Anthropic 断片: {}", r.kind, r.body);
            assert!(!r.body.contains("\"done\":true"), "[{}] Ollama 断片: {}", r.kind, r.body);
        } else {
            assert!(!r.body.contains("chat.completion"), "[{}] OpenAI 断片: {}", r.kind, r.body);
            assert!(!r.body.contains("message_start"), "[{}] Anthropic 断片: {}", r.kind, r.body);
        }
    }

    wait_idle(&state).await;
    let st = state.scheduler.stats();
    assert_eq!(st.completed, KINDS.len(), "完了数が合わない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "完了後に KV スロットが busy");
    assert_eq!(slot_reserved(&state), 0, "完了後に KV 予約が残る");
}
