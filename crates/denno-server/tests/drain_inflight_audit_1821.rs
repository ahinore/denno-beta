//! Task 1821: graceful drain の監査 — 進行中の SSE / 非ストリームと新規拒否。
//!
//! 監査で固定する契約 (実装 `src/lib.rs` / `src/lifecycle.rs` と
//! `docs/TROUBLESHOOTING.md` §drain に一致):
//!
//! - drain 開始 (`begin_drain`) の瞬間に `/ready` は 503 `status == "draining"`
//!   へ落ちる。進行中の生成があっても即時で、`/health` (liveness) は 200 のまま。
//! - drain 中に届いた新規の推論要求は、Anthropic / OpenAI / Ollama のどの経路でも
//!   503 で拒否される。封筒はプロトコル別 (`overloaded_error` / `server_error` /
//!   `{"error": "..."}`) で、本文に drain の理由を含む。`Retry-After` は付けない
//!   (drain は「このサーバーでは受けない」であり、待ち時間の約束ではない。
//!   キュー満杯の 503 / 429 だけが `Retry-After` を伴う)。
//! - 受付済みの要求は drain 中も打ち切られず、SSE は `message_stop` まで流れ、
//!   非ストリームは 200 JSON を返す。完了後に `pending` / `in_flight` は 0 に戻り、
//!   KV スロット (`Engine::slot_busy_count`) も解放される (漏れない)。
//! - drain は一方向かつ冪等: 何度 `begin_drain` しても `/ready` の本文は変わらず、
//!   会計も動かない。上限 (`wait_for_idle`) は進行中が残る限り false で打ち切り、
//!   完了すれば true で終わる。
//!
//! 同期方針: 固定 sleep で状態を作らない。decode を Condvar のゲートで止めて
//! 「受付済みだが未完了」を決定的に作り、待ちは期限付きポーリングにする。

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{wait_for_idle, AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// deadlock を失敗として表面化させる期限。
const WAIT: Duration = Duration::from_secs(30);
/// 状態待ちのポーリング間隔。
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// ゲート付きモデル (decode を止めて in_flight を決定的に作る)
// ---------------------------------------------------------------------------

/// ゲートの状態。
///
/// task 4574: `decode_waiting` は「worker が 1 本目の decode forward に入り、
/// ゲートで止まっている」ことをテストから決定的に観測するためのフラグ。
/// worker は空きスロットがある限り次のジョブを pull してから decode するため、
/// `in_flight == 1` を観測しただけでは「もう pull しない」とは限らない
/// (このフラグが無いと、2 本目の受付が prefill と decode の間に入って
/// pull されてしまい `pending == 1` を観測できずフレークする)。
struct GateState {
    open: bool,
    decode_waiting: bool,
}

/// prefill は通し、decode (2 回目以降の forward) だけゲートで止める。
/// 受付 (admit) と prefill が先に終わるので、`in_flight` と KV スロットの
/// 両方が立った状態を観測できる。
struct GatedModel {
    gate: Arc<(Mutex<GateState>, Condvar)>,
}

impl GatedModel {
    fn new() -> (Self, Arc<(Mutex<GateState>, Condvar)>) {
        let gate = Arc::new((
            Mutex::new(GateState {
                open: false,
                decode_waiting: false,
            }),
            Condvar::new(),
        ));
        (Self { gate: gate.clone() }, gate)
    }
}

fn release(gate: &Arc<(Mutex<GateState>, Condvar)>) {
    let (lock, cv) = &**gate;
    lock.lock().unwrap().open = true;
    cv.notify_all();
}

/// worker が 1 本目の decode でゲート待ちに入ったか (task 4574)。
fn decode_waiting(gate: &Arc<(Mutex<GateState>, Condvar)>) -> bool {
    gate.0.lock().unwrap().decode_waiting
}

impl Model for GatedModel {
    fn context(&self) -> usize {
        256
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        // 最初の forward (prefill) は通し、decode を止める。
        if !cache.is_empty() {
            let (lock, cv) = &*self.gate;
            let mut st = lock.lock().unwrap();
            // task 4574: テストが「worker は decode で止まっている」を決定的に
            // 観測できるよう、待ちに入ったことを記録する。
            st.decode_waiting = true;
            cv.notify_all();
            while !st.open {
                st = cv.wait(st).unwrap();
            }
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.context())
    }
}

// ---------------------------------------------------------------------------
// app / HTTP ヘルパ
// ---------------------------------------------------------------------------

/// `gated_state` が返す (ルータ, 状態, 生成を止めるゲート)。
type GatedState = (Router, Arc<AppState>, Arc<(Mutex<GateState>, Condvar)>);

fn gated_state() -> GatedState {
    let (model, gate) = GatedModel::new();
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    (denno_server::router(state.clone()), state, gate)
}

async fn get_full(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, body)
}

async fn post(app: &Router, uri: &str, body: &Value) -> (StatusCode, HeaderMap, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).into_owned())
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

/// drain の 503 は `Retry-After` を伴わない (待ち時間の約束ではない)。
fn assert_no_retry_after(headers: &HeaderMap, what: &str) {
    assert_eq!(hdr(headers, "retry-after"), None, "{what}: Retry-After");
}

async fn wait_until<F: Fn() -> bool>(what: &str, pred: F) {
    let deadline = Instant::now() + WAIT;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        tokio::time::sleep(POLL).await;
    }
    panic!("{what}: {} 秒以内に条件が満たされない", WAIT.as_secs());
}

fn scheduler_idle(state: &AppState) -> bool {
    state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
}

fn sse_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| serde_json::from_str::<Value>(d).expect("SSE data 行が JSON でない"))
        .collect()
}

fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": stream,
    })
}

/// drain 中に投げる推論要求の一覧 (5 経路。ストリーム指定も混ぜる)。
fn inference_requests() -> Vec<(&'static str, Value)> {
    vec![
        ("/v1/messages", anthropic_body(false)),
        ("/v1/messages", anthropic_body(true)),
        (
            "/v1/chat/completions",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": false,
            }),
        ),
        (
            "/v1/completions",
            json!({
                "model": "denno-test",
                "prompt": "t0",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": true,
            }),
        ),
        (
            "/api/chat",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "stream": false,
                "options": {"num_predict": 8, "temperature": 0.0},
            }),
        ),
        (
            "/api/generate",
            json!({
                "model": "denno-test",
                "prompt": "t0",
                "stream": false,
                "options": {"num_predict": 8, "temperature": 0.0},
            }),
        ),
    ]
}

/// プロトコル別の 503 封筒を検証し、理由文を返す。
fn assert_drain_envelope(uri: &str, text: &str) -> String {
    let v: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    match uri {
        "/v1/messages" => {
            assert_eq!(v["type"], "error", "{uri}: body = {text}");
            assert_eq!(v["error"]["type"], "overloaded_error", "{uri}: body = {text}");
            v["error"]["message"].as_str().unwrap_or("").to_string()
        }
        "/v1/chat/completions" | "/v1/completions" => {
            // Anthropic の overloaded_error は OpenAI 形式で server_error に寄る。
            assert_eq!(v["error"]["type"], "server_error", "{uri}: body = {text}");
            assert!(v["error"]["param"].is_null(), "{uri}: body = {text}");
            v["error"]["message"].as_str().unwrap_or("").to_string()
        }
        "/api/chat" | "/api/generate" => {
            let keys = v.as_object().expect("封筒がオブジェクトでない").keys().count();
            assert_eq!(keys, 1, "{uri}: Ollama 封筒は error 1 キー: {text}");
            v["error"].as_str().unwrap_or("").to_string()
        }
        other => panic!("未知の経路: {other}"),
    }
}

// ---------------------------------------------------------------------------
// 1. drain 開始で /ready は即 503、進行中の SSE は完走、/health は 200
// ---------------------------------------------------------------------------

#[tokio::test]
async fn drain_flips_ready_immediately_with_sse_in_flight() {
    let (app, state, gate) = gated_state();

    // drain 前は 200 ready。
    let (status, _, body) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::OK, "body = {body}");
    assert_eq!(body["status"], "ready");
    assert_eq!(body["draining"], false);

    // ストリーミングを 1 本 in_flight に固定する。
    let a = app.clone();
    let held = tokio::spawn(async move { post(&a, "/v1/messages", &anthropic_body(true)).await });
    wait_until("1 本が in_flight に計上される", || {
        state.scheduler.in_flight() == 1
    })
    .await;

    // drain 開始: 進行中が残っていても /ready は即 503 draining。
    state.scheduler.lifecycle().begin_drain();
    let (status, headers, body) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["status"], "draining", "body = {body}");
    assert_eq!(body["ready"], false);
    assert_eq!(body["draining"], true);
    assert_eq!(body["model_loaded"], true, "body = {body}");
    assert_eq!(body["worker_alive"], true, "body = {body}");
    assert_eq!(body["in_flight"], 1, "drain が会計を動かした: {body}");
    assert_eq!(body["pending"], 0, "body = {body}");
    assert_no_retry_after(&headers, "/ready 503");

    // liveness は drain 中も 200 で、本文は契約どおり {"status":"ok"}。
    let (status, _, body) = get_full(&app, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"status": "ok"}));

    // 受付済みの SSE は完走する (message_stop で終わる)。
    release(&gate);
    let (status, headers, text) = tokio::time::timeout(WAIT, held)
        .await
        .expect("drain 中に SSE が完了しない")
        .unwrap();
    assert_eq!(status, StatusCode::OK, "drain で SSE が打ち切られた: {text}");
    assert_eq!(hdr(&headers, "content-type").as_deref(), Some("text/event-stream"));
    let events = sse_events(&text);
    assert_eq!(events.first().unwrap()["type"], "message_start");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    assert!(
        !events.iter().any(|e| e["type"] == "error"),
        "drain で途中終了した: {text}"
    );

    // 会計は 0 に戻り、KV スロットも解放される。readiness は draining のまま。
    wait_until("完了後に会計が 0 になる", || scheduler_idle(&state)).await;
    let busy = state.engine.lock().unwrap().slot_busy_count();
    assert_eq!(busy, 0, "SSE 完了後に KV スロットが残っている");
    let (status, _, body) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["status"], "draining");
    assert_eq!(body["in_flight"], 0);
    assert_eq!(body["pending"], 0);
}

// ---------------------------------------------------------------------------
// 2. drain 中の新規推論要求は全経路で 503、会計を動かさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn new_inference_requests_are_rejected_on_every_protocol() {
    let (app, state, gate) = gated_state();

    // drain 中も「進行中」が居る状態を作る (拒否が会計を汚さないことの確認)。
    let a = app.clone();
    let held = tokio::spawn(async move { post(&a, "/v1/messages", &anthropic_body(true)).await });
    wait_until("1 本が in_flight に計上される", || {
        state.scheduler.in_flight() == 1
    })
    .await;
    state.scheduler.lifecycle().begin_drain();

    let mut messages = Vec::new();
    for (uri, body) in inference_requests() {
        let (status, headers, text) = post(&app, uri, &body).await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{uri}: 新規要求が拒否されない: {text}"
        );
        let ct = hdr(&headers, "content-type").unwrap_or_default();
        assert!(
            ct.starts_with("application/json"),
            "{uri}: 拒否は JSON 封筒 (SSE を開かない): {ct}"
        );
        assert_no_retry_after(&headers, uri);
        let msg = assert_drain_envelope(uri, &text);
        assert!(msg.contains("draining"), "{uri}: 理由が本文に無い: {msg}");
        messages.push(msg);

        // 拒否はキューに積まない (進行中の 1 本だけが残る)。
        assert_eq!(state.scheduler.pending(), 0, "{uri}: 拒否がキューを増やした");
        assert_eq!(
            state.scheduler.in_flight(),
            1,
            "{uri}: 拒否が進行中の会計を動かした"
        );
    }

    // 3 プロトコルで同じ理由文 (パリティ)。
    let first = &messages[0];
    for msg in &messages[1..] {
        assert_eq!(first, msg, "503 の理由文が経路で異なる");
    }

    // 受付済みの 1 本は完走し、会計とスロットが戻る。
    release(&gate);
    let (status, _, text) = tokio::time::timeout(WAIT, held)
        .await
        .expect("受付済みの要求が完了しない")
        .unwrap();
    assert_eq!(status, StatusCode::OK, "{text}");
    wait_until("完了後に会計が 0 になる", || scheduler_idle(&state)).await;
    assert_eq!(state.engine.lock().unwrap().slot_busy_count(), 0);
}

// ---------------------------------------------------------------------------
// 3. 非ストリームの in-flight は drain 中に 200 で完走し、スロットを漏らさない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn nonstream_in_flight_completes_and_releases_slot() {
    let (app, state, gate) = gated_state();

    let a = app.clone();
    let held = tokio::spawn(async move { post(&a, "/v1/messages", &anthropic_body(false)).await });
    wait_until("1 本が in_flight に計上される", || {
        state.scheduler.in_flight() == 1
    })
    .await;

    state.scheduler.lifecycle().begin_drain();

    // 進行中が残る限り、上限付きの待ちは false で打ち切られる。
    let start = Instant::now();
    let idle = wait_for_idle(|| scheduler_idle(&state), Duration::from_millis(100), POLL).await;
    let elapsed = start.elapsed();
    assert!(!idle, "進行中があるのに idle と判定された");
    assert!(
        elapsed < Duration::from_secs(5),
        "短い上限の待ちが長引いた: {elapsed:?}"
    );
    assert_eq!(state.scheduler.in_flight(), 1);

    // 解放 -> 200 JSON で完走。スロットは解放される。
    release(&gate);
    let (status, headers, text) = tokio::time::timeout(WAIT, held)
        .await
        .expect("drain 中に非ストリーム要求が完了しない")
        .unwrap();
    assert_eq!(status, StatusCode::OK, "受付済みの要求が打ち切られた: {text}");
    assert!(
        hdr(&headers, "content-type")
            .unwrap_or_default()
            .starts_with("application/json"),
        "非ストリームは JSON で返る"
    );
    let v: Value = serde_json::from_str(&text).expect("応答が JSON でない");
    assert_eq!(v["type"], "message", "body = {text}");
    assert_eq!(v["role"], "assistant", "body = {text}");

    wait_until("完了後に会計が 0 になる", || scheduler_idle(&state)).await;
    assert_eq!(
        state.engine.lock().unwrap().slot_busy_count(),
        0,
        "非ストリーム完了後に KV スロットが残っている"
    );

    // 完了後も drain は終わったまま (一方向)。追加の begin_drain は冪等。
    let (status, _, before) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {before}");
    assert_eq!(before["status"], "draining");
    state.scheduler.lifecycle().begin_drain();
    state.scheduler.lifecycle().begin_drain();
    let (status, _, after) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(before, after, "begin_drain の再呼び出しで本文が変わった");
    assert_eq!(get_full(&app, "/health").await.0, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 4. drain 前に受付済みの待ち行列 (pending) も、drain 中に順番どおり完走する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn queued_before_drain_still_completes() {
    let (app, state, gate) = gated_state();

    // 1 本を in_flight に、もう 1 本を pending に固定する。
    let a1 = app.clone();
    let first =
        tokio::spawn(async move { post(&a1, "/v1/messages", &anthropic_body(false)).await });
    wait_until("1 本が in_flight に計上される", || {
        state.scheduler.in_flight() == 1
    })
    .await;
    // task 4574: worker が 1 本目の decode でゲート待ちに入るまで待つ。
    // ここを待たないと、2 本目が prefill と decode の間に受付されて worker に
    // pull され (`in_flight == 2` / `pending == 0`)、`pending == 1` を観測できず
    // フレークする (worker は空きスロットがある限り先に pull するため)。
    wait_until("worker が decode で待機する", || decode_waiting(&gate)).await;
    let a2 = app.clone();
    let second =
        tokio::spawn(async move { post(&a2, "/v1/messages", &anthropic_body(true)).await });
    wait_until("2 本目が pending に計上される", || {
        state.scheduler.pending() == 1
    })
    .await;

    state.scheduler.lifecycle().begin_drain();
    let (status, _, body) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["pending"], 1, "body = {body}");
    assert_eq!(body["in_flight"], 1, "body = {body}");

    // 解放 -> 受付済みの 2 本は drain 中でも完走する。
    release(&gate);
    let (s1, _, t1) = tokio::time::timeout(WAIT, first)
        .await
        .expect("1 本目が完了しない")
        .unwrap();
    let (s2, _, t2) = tokio::time::timeout(WAIT, second)
        .await
        .expect("待ち行列の 2 本目が完了しない")
        .unwrap();
    assert_eq!(s1, StatusCode::OK, "1 本目: {t1}");
    assert_eq!(s2, StatusCode::OK, "2 本目 (drain 前に受付済み): {t2}");
    assert_eq!(sse_events(&t2).last().unwrap()["type"], "message_stop");

    let idle = tokio::time::timeout(
        WAIT,
        wait_for_idle(|| scheduler_idle(&state), Duration::from_secs(10), POLL),
    )
    .await
    .expect("drain の待ちが期限を超えた");
    assert!(idle, "受付済みの 2 本が完了したのに drain が終わらない");
    assert_eq!(state.engine.lock().unwrap().slot_busy_count(), 0);
}

// ---------------------------------------------------------------------------
// 5. 仕様 (docs/openapi.yaml) が drain の 503 を全生成経路で宣言している
// ---------------------------------------------------------------------------

/// 2 スペース字下げのパスキー (`  /v1/messages:`) から次のパスまでを切り出す。
fn openapi_path_block(doc: &str, route: &str) -> String {
    let mut block = String::new();
    let mut inside = false;
    for line in doc.lines() {
        if line.starts_with("  /") && line.trim_end().ends_with(':') {
            inside = line.trim().trim_end_matches(':') == route;
            continue;
        }
        // 2 スペースちょうどの行はパス以外のキー = ブロックの終わり。
        if inside && line.starts_with("  ") && !line.starts_with("   ") {
            inside = false;
        }
        if inside {
            block.push_str(line);
            block.push('\n');
        }
    }
    block
}

#[test]
fn openapi_documents_drain_503_without_retry_after() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/openapi.yaml");
    let doc = std::fs::read_to_string(path).expect("docs/openapi.yaml が読めない");

    for route in [
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/chat/completions",
        "/v1/completions",
        "/api/chat",
        "/api/generate",
    ] {
        let block = openapi_path_block(&doc, route);
        assert!(!block.is_empty(), "{route}: 仕様に経路が無い");
        assert!(
            block.contains("'503':"),
            "{route}: drain の 503 が仕様に無い"
        );
    }

    // 503 の説明は「キュー満杯だけが Retry-After を伴う」ことを明示する
    // (drain の 503 に Retry-After は付かない — 実装とテストの契約)。
    assert!(
        doc.contains("drain responses (server is shutting down) do not."),
        "503 の説明が drain の Retry-After を否定していない"
    );
    assert!(
        !doc.contains("Queue full or draining; carries"),
        "503 の説明が drain にも Retry-After を約束したまま"
    );
}

// ---------------------------------------------------------------------------
// 6. SSE + 非ストリームが同時に in-flight でも、drain は両方の完了で終わる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn mixed_inflight_drain_waits_for_both_and_is_idempotent() {
    // 2 本が同時に in_flight に載るまで待つ。ワーカーは 1 本目の prefill 後すぐ
    // decode (ゲートで停止) に入るため、2 本目の submit がそれより遅いと
    // in_flight は 1 のまま止まる。これは固定 sleep では消せない競合なので、
    // 負けたらゲートを開けて両方完走させ、新しい状態でやり直す。
    let mut ready = None;
    for attempt in 0..20 {
        let (app, state, gate) = gated_state();
        let a1 = app.clone();
        let sse = tokio::spawn(async move { post(&a1, "/v1/messages", &anthropic_body(true)).await });
        let a2 = app.clone();
        let plain = tokio::spawn(async move {
            post(&a2, "/v1/chat/completions", &inference_requests()[2].1).await
        });
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            if state.scheduler.in_flight() == 2 {
                break;
            }
            tokio::time::sleep(POLL).await;
        }
        if state.scheduler.in_flight() == 2 {
            ready = Some((app, state, gate, sse, plain));
            break;
        }
        // 競合に負けた: ゲートを開けて 2 本を完走させてから作り直す。
        release(&gate);
        let _ = sse.await;
        let _ = plain.await;
        assert!(attempt < 19, "2 本を同時に in_flight にできなかった");
    }
    let (app, state, gate, sse, plain) = ready.expect("2 本を同時に in_flight にできなかった");

    state.scheduler.lifecycle().begin_drain();

    // 上限付きの待ちは 2 本残っているので false、会計は 2 のまま。
    let idle = wait_for_idle(|| scheduler_idle(&state), Duration::from_millis(100), POLL).await;
    assert!(!idle, "2 本進行中なのに idle と判定された");
    assert_eq!(state.scheduler.in_flight(), 2);
    assert_eq!(state.scheduler.pending(), 0);

    // 冪等: 何度 drain を打っても /ready の本文は同じ。
    let (_, _, before) = get_full(&app, "/ready").await;
    state.scheduler.lifecycle().begin_drain();
    state.scheduler.lifecycle().begin_drain();
    let (status, _, after) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(before, after, "begin_drain の再呼び出しで本文が変わった");
    assert_eq!(after["in_flight"], 2, "body = {after}");

    // 解放 -> 2 本とも完走し、上限付きの待ちが true で終わる。
    release(&gate);
    let (s1, _, t1) = tokio::time::timeout(WAIT, sse)
        .await
        .expect("SSE が完了しない")
        .unwrap();
    let (s2, _, t2) = tokio::time::timeout(WAIT, plain)
        .await
        .expect("非ストリームが完了しない")
        .unwrap();
    assert_eq!(s1, StatusCode::OK, "SSE: {t1}");
    assert_eq!(s2, StatusCode::OK, "chat: {t2}");
    assert_eq!(sse_events(&t1).last().unwrap()["type"], "message_stop");
    let chat: Value = serde_json::from_str(&t2).expect("chat 応答が JSON でない");
    assert_eq!(chat["object"], "chat.completion", "body = {t2}");

    let idle = tokio::time::timeout(
        WAIT,
        wait_for_idle(|| scheduler_idle(&state), Duration::from_secs(10), POLL),
    )
    .await
    .expect("drain の待ちが期限を超えた");
    assert!(idle, "2 本完了後に drain が終わらない");
    assert_eq!(state.engine.lock().unwrap().slot_busy_count(), 0);

    // 完了後も readiness は draining (ready を立て直しても 200 に戻らない)。
    state.scheduler.lifecycle().set_ready(true);
    let (status, _, body) = get_full(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["status"], "draining");
}
