//! P2534: 待ち行列の上限 (`max_queue`) = 1 / 2 / 4 での飽和と回復の統合テスト。
//!
//! 検証する不変条件:
//! 1. 飽和時は **キュー上限ちょうどまで** 受理し、その次の要求だけが
//!    `QueueFull` になる (過剰に 503 を返さない / 取りこぼさない)。
//! 2. 飽和応答はプロトコル別の封筒で、すべて `Retry-After: 1` を持つ。
//!    - Anthropic (`/v1/messages`): 503 `overloaded_error`
//!    - OpenAI (`/v1/chat/completions`): 429 `rate_limit_exceeded`
//!    - Ollama (`/api/chat`): 503 `{"error": "..."}`
//! 3. スロットが空けば同じスケジューラで通常応答 (200) に戻り、
//!    `in_flight` / `pending` が 0 に戻る (clean recovery)。
//!
//! すべて CPU のみ (ダミーモデル / ダミートークナイザ)。実モデルは使わない。
//! 飽和を決定的にするため、モデルの `forward` をゲートで止め、ワーカーが
//! 1 本目を実行中 (= キューを pull しない) の間に待ち行列を埋める。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Limits, Scheduler, QUEUE_RETRY_AFTER_SECS};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// ゲート付きモデル
// ---------------------------------------------------------------------------

/// `forward` をゲートが開くまでブロックするモデル。
///
/// `entered` は `forward` に入った回数。テストはこれが 1 以上になったことを
/// 見て「ワーカーが 1 本目を実行中で、キューを pull しない状態」を確定させる。
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
    entered: AtomicUsize,
}

impl Gate {
    fn wait(&self) {
        self.entered.fetch_add(1, Ordering::SeqCst);
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.cv.wait(open).unwrap();
        }
    }

    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }
}

struct GateModel {
    gate: Arc<Gate>,
}

impl Model for GateModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.gate.wait();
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

// ---------------------------------------------------------------------------
// App / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state_with(gate: Arc<Gate>, max_queue: usize) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(GateModel { gate }), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), max_queue, Limits::default());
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

fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}]
    })
}

fn openai_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 2,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}]
    })
}

fn ollama_body() -> Value {
    json!({
        "model": "denno-test",
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"num_predict": 2, "temperature": 0.0}
    })
}

async fn post(app: &Router, uri: &str, body: Value) -> (StatusCode, HeaderMap, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(10), app.clone().oneshot(req))
        .await
        .expect("10s 以内に応答が返らない (サーバが無応答)")
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, v)
}

/// 受理済み (200 を待つ) 要求をタスクとして投げる。
fn spawn_accepted(
    app: Router,
    uri: &'static str,
    body: Value,
) -> tokio::task::JoinHandle<(StatusCode, Value)> {
    tokio::spawn(async move {
        let (s, _, v) = post(&app, uri, body).await;
        (s, v)
    })
}

async fn wait_entered(gate: &Gate) -> bool {
    for _ in 0..3000 {
        if gate.entered() >= 1 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    false
}

async fn wait_pending(state: &Arc<AppState>, want: usize) -> bool {
    for _ in 0..3000 {
        if state.scheduler.pending() == want {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    false
}

async fn wait_idle(state: &Arc<AppState>) -> bool {
    for _ in 0..3000 {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    false
}

fn retry_after(headers: &HeaderMap) -> u64 {
    headers
        .get(axum::http::header::RETRY_AFTER)
        .expect("飽和応答に Retry-After が無い")
        .to_str()
        .unwrap()
        .parse::<u64>()
        .expect("Retry-After が秒数でない")
}

/// Anthropic 封筒: 503 `overloaded_error` + `Retry-After: 1`。
fn assert_anthropic_saturated(status: StatusCode, headers: &HeaderMap, v: &Value) {
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body={v}");
    assert_eq!(v["type"], "error", "body={v}");
    assert_eq!(v["error"]["type"], "overloaded_error", "body={v}");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("queue is full"),
        "本文がキュー満杯を説明していない: {v}"
    );
    assert_eq!(retry_after(headers), QUEUE_RETRY_AFTER_SECS, "body={v}");
    assert_eq!(QUEUE_RETRY_AFTER_SECS, 1, "Retry-After は 1 秒の契約");
}

/// OpenAI 封筒: 429 `rate_limit_exceeded` + `Retry-After: 1`。
fn assert_openai_saturated(status: StatusCode, headers: &HeaderMap, v: &Value) {
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "body={v}");
    assert_eq!(v["error"]["type"], "rate_limit_exceeded", "body={v}");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("queue is full"),
        "本文がキュー満杯を説明していない: {v}"
    );
    assert_eq!(retry_after(headers), QUEUE_RETRY_AFTER_SECS, "body={v}");
}

/// Ollama 封筒: 503 `{"error": "..."}` + `Retry-After: 1`。
fn assert_ollama_saturated(status: StatusCode, headers: &HeaderMap, v: &Value) {
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body={v}");
    let msg = v["error"].as_str().expect("Ollama の本文が文字列でない");
    assert!(
        msg.contains("queue is full"),
        "本文がキュー満杯を説明していない: {v}"
    );
    assert_eq!(retry_after(headers), QUEUE_RETRY_AFTER_SECS, "body={v}");
}

// ---------------------------------------------------------------------------
// 共通シナリオ: 深度 depth で「1 本実行中 + depth 本待ち」を作り、
// 次の 1 本だけが飽和応答になることを確かめてから回復させる。
// ---------------------------------------------------------------------------

async fn run_saturation(depth: usize) {
    let gate = Arc::new(Gate::default());
    let state = state_with(gate.clone(), depth);
    let app = denno_server::router(state.clone());

    // 1 本目を投げ、ワーカーが forward に入る (= キューを pull しない) まで待つ。
    let first = spawn_accepted(app.clone(), "/v1/messages", anthropic_body(false));
    assert!(
        wait_entered(&gate).await,
        "ワーカーが 1 本目の prefill を開始しない (depth={depth})"
    );
    assert_eq!(state.scheduler.in_flight(), 1, "depth={depth}");
    assert_eq!(state.scheduler.pending(), 0, "depth={depth}");

    // キュー上限ちょうどまで受理させる (すべて 200 で完了するはず)。
    let mut accepted = Vec::with_capacity(depth);
    for i in 0..depth {
        let uri = if i % 2 == 0 {
            "/v1/chat/completions"
        } else {
            "/api/chat"
        };
        let body = if i % 2 == 0 {
            openai_body()
        } else {
            ollama_body()
        };
        accepted.push(spawn_accepted(app.clone(), uri, body));
    }
    assert!(
        wait_pending(&state, depth).await,
        "キューが上限 {depth} まで埋まらない (pending={}, in_flight={})",
        state.scheduler.pending(),
        state.scheduler.in_flight()
    );

    // ここが飽和点: 上限 + 1 本目だけが QueueFull になる。
    assert_eq!(state.scheduler.in_flight(), 1, "depth={depth}");
    assert_eq!(state.scheduler.pending(), depth, "depth={depth}");

    // プロトコル別の封筒を確認する (いずれもキューを消費しない)。
    let (s, h, v) = post(&app, "/v1/messages", anthropic_body(false)).await;
    assert_anthropic_saturated(s, &h, &v);

    // SSE 要求もストリーム開始前に同じ 503 で弾かれる。
    let (s, h, v) = post(&app, "/v1/messages", anthropic_body(true)).await;
    assert_anthropic_saturated(s, &h, &v);

    let (s, h, v) = post(&app, "/v1/chat/completions", openai_body()).await;
    assert_openai_saturated(s, &h, &v);

    let (s, h, v) = post(&app, "/api/chat", ollama_body()).await;
    assert_ollama_saturated(s, &h, &v);

    // 飽和応答はキューを消費しない (状態は不変)。
    assert_eq!(state.scheduler.in_flight(), 1, "depth={depth}");
    assert_eq!(state.scheduler.pending(), depth, "depth={depth}");

    // ゲートを開いて実行を進める。受理済みはすべて 200 で完了する。
    gate.release();
    let (s, v) = first.await.unwrap();
    assert_eq!(s, StatusCode::OK, "1 本目が完了しない: body={v}");
    for (i, t) in accepted.into_iter().enumerate() {
        let (s, v) = t.await.unwrap();
        assert_eq!(s, StatusCode::OK, "待ち {i} 本目が完了しない: body={v}");
    }

    assert!(
        wait_idle(&state).await,
        "飽和後に in_flight/pending が 0 に戻らない"
    );
    assert_eq!(
        state.scheduler.stats().completed,
        depth + 1,
        "完了計数が受理数と一致しない"
    );

    // clean recovery: 同じスケジューラで通常応答に戻る。
    let (s, _, v) = post(&app, "/v1/messages", anthropic_body(false)).await;
    assert_eq!(s, StatusCode::OK, "飽和後に通常応答へ戻らない: body={v}");
    assert!(
        wait_idle(&state).await,
        "回復後に in_flight/pending が 0 に戻らない"
    );
    assert_eq!(state.scheduler.stats().completed, depth + 2);
}

// ---------------------------------------------------------------------------
// 深度ごとのテスト
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_depth_1_saturates_exactly_and_recovers() {
    run_saturation(1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_depth_2_saturates_exactly_and_recovers() {
    run_saturation(2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_depth_4_saturates_exactly_and_recovers() {
    run_saturation(4).await;
}

// ---------------------------------------------------------------------------
// 定数の契約
// ---------------------------------------------------------------------------

#[test]
fn retry_after_constant_is_one_second() {
    assert_eq!(QUEUE_RETRY_AFTER_SECS, 1);
}
