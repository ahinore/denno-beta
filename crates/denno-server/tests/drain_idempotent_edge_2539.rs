//! Task 2539: graceful drain の冪等性と全ルート 503 マトリクス。
//!
//! 実装 (`src/lifecycle.rs` / `src/lib.rs` / `src/openai.rs` / `src/ollama.rs`)
//! が固定している契約:
//!
//! - `Lifecycle::begin_drain` は `AtomicBool` を true にするだけ。何度呼んでも
//!   (並行に呼んでも) 状態は true のままで、`/ready` の本文も変化しない。
//!   drain は一方向で、`set_ready(true)` でも 200 に戻らない。
//! - drain 中の新規生成要求は 503 `overloaded_error`。**`Retry-After` は付けない**
//!   (`ApiError::overloaded` は retry_after = None。キュー満杯の 503 だけが
//!   `Retry-After` を持つ)。理由は本文の message に "draining" として出る。
//! - 本文の封筒は系統ごとに違う: Anthropic `{"type":"error","error":{...}}` /
//!   OpenAI `{"error":{...}}` / Ollama `{"error":"..."}`。どれも 503 で
//!   `application/json` (SSE を開かない)。
//! - liveness (`/health`)・`/metrics`・モデルカタログ・Ollama 管理・prefix cache
//!   管理は drain 中も 200。503 になるのは `/ready` と生成系ルートだけ。
//! - 拒否はキューに積まないので `pending` / `in_flight` / KV スロットは増えない
//!   (= スロット漏れゼロ)。繰り返し拒否しても会計は 0 のまま。
//!
//! すべてダミーモデル / ダミートークナイザで完結する (GPU・ネットワーク不要)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// deadlock を失敗として表面化させる期限。
const WAIT: Duration = Duration::from_secs(30);
/// 会計待ちのポーリング間隔。
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// fixture / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn app_with_state() -> (Router, Arc<AppState>) {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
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
    // レート制限は無効化して、バーストが 429 に化けないようにする
    // (このテストが見たいのは drain の 503 だけ)。
    let app = denno_server::router_with_rate_limit(
        state.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
    );
    (app, state)
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<&Value>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut req = Request::builder().method(method).uri(uri);
    let body = match body {
        Some(v) => {
            req = req.header("content-type", "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

fn parse_json(route: &str, bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or_else(|e| panic!("{route}: 本文が JSON でない ({e})"))
}

fn content_type(headers: &HeaderMap) -> String {
    headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string()
}

fn assert_no_retry_after(route: &str, headers: &HeaderMap) {
    assert!(
        headers.get("retry-after").is_none(),
        "{route}: drain の 503 に Retry-After を付けてはいけない"
    );
}

async fn get_json(app: &Router, uri: &str) -> (StatusCode, Value) {
    let (status, _headers, bytes) = send(app, "GET", uri, None).await;
    let v = if bytes.is_empty() {
        Value::Null
    } else {
        parse_json(uri, &bytes)
    };
    (status, v)
}

/// run の drain 待ちと同じ条件。
fn scheduler_idle(state: &AppState) -> bool {
    state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0
}

fn slots_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slots_total(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_count()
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

// ---------------------------------------------------------------------------
// ルート表
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Anthropic,
    OpenAi,
    Ollama,
}

/// drain 中に 503 を返すべき生成系ルート (method, path, 本文, 封筒)。
fn generation_routes() -> Vec<(&'static str, &'static str, Value, Family)> {
    vec![
        (
            "POST",
            "/v1/messages",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 8,
                "temperature": 0.0,
            }),
            Family::Anthropic,
        ),
        (
            "POST",
            "/v1/messages/count_tokens",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Family::Anthropic,
        ),
        (
            "POST",
            "/v1/chat/completions",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 8,
                "temperature": 0.0,
            }),
            Family::OpenAi,
        ),
        (
            "POST",
            "/v1/completions",
            json!({
                "model": "denno-test",
                "prompt": "t0",
                "max_tokens": 8,
                "temperature": 0.0,
            }),
            Family::OpenAi,
        ),
        (
            "POST",
            "/api/chat",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "stream": false,
            }),
            Family::Ollama,
        ),
        (
            "POST",
            "/api/generate",
            json!({
                "model": "denno-test",
                "prompt": "t0",
                "stream": false,
            }),
            Family::Ollama,
        ),
    ]
}

/// drain の 503 を封筒ごと検査する。本文 JSON を返す。
fn assert_drain_503(route: &str, headers: &HeaderMap, bytes: &[u8], family: Family) -> Value {
    assert_no_retry_after(route, headers);
    let ct = content_type(headers);
    assert!(
        ct.starts_with("application/json"),
        "{route}: drain の拒否は JSON 本文 (content-type = {ct})"
    );
    let body = parse_json(route, bytes);
    let message = match family {
        Family::Anthropic => {
            assert_eq!(body["type"], "error", "{route}: body = {body}");
            assert_eq!(
                body["error"]["type"], "overloaded_error",
                "{route}: body = {body}"
            );
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        }
        Family::OpenAi => {
            // overloaded_error は OpenAI の server_error に寄る。
            assert_eq!(
                body["error"]["type"], "server_error",
                "{route}: body = {body}"
            );
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        }
        Family::Ollama => {
            assert!(body["error"].is_string(), "{route}: body = {body}");
            body["error"].as_str().unwrap_or_default().to_string()
        }
    };
    assert!(
        message.contains("draining"),
        "{route}: 拒否理由に draining が無い: {message}"
    );
    body
}

// ---------------------------------------------------------------------------
// 1. begin_drain の繰り返し / 並行呼び出しは冪等で一方向
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_begin_drain_is_idempotent_and_monotonic() {
    let (app, state) = app_with_state();

    // drain 前: /ready 200 ready、/health 200。
    let (status, body) = get_json(&app, "/ready").await;
    assert_eq!(status, StatusCode::OK, "body = {body}");
    assert_eq!(body["status"], "ready");
    assert_eq!(body["draining"], false);
    assert_eq!(get_json(&app, "/health").await.0, StatusCode::OK);

    let lc = state.scheduler.lifecycle().clone();
    lc.begin_drain();
    let (status, first) = get_json(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {first}");
    assert_eq!(first["status"], "draining");
    assert_eq!(first["ready"], false);
    assert_eq!(first["draining"], true);

    // 逐次に何度呼んでも状態と本文は不変。
    for _ in 0..8 {
        lc.begin_drain();
        assert!(lc.is_draining(), "begin_drain 後に draining が false");
        assert!(!lc.serves_requests());
        let (status, again) = get_json(&app, "/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {again}");
        assert_eq!(again, first, "begin_drain の繰り返しで本文が変わった");
    }

    // 並行に呼んでも同じ (AtomicBool の store のみ、パニックしない)。
    let mut handles = Vec::new();
    for _ in 0..8 {
        let lc = lc.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..64 {
                lc.begin_drain();
            }
        }));
    }
    for h in handles {
        h.join().expect("begin_drain スレッドがパニックした");
    }
    assert!(lc.is_draining());
    assert!(!lc.serves_requests());
    let (status, after) = get_json(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {after}");
    assert_eq!(after, first, "並行 begin_drain で本文が変わった");

    // 一方向: ready を立て直しても 200 に戻らない。
    lc.set_ready(true);
    let (status, body) = get_json(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["status"], "draining");

    // liveness と metrics は drain 中も 200。metrics は draining=1 を出す。
    let (status, body) = get_json(&app, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    let (status, headers, bytes) = send(&app, "GET", "/metrics", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_no_retry_after("/metrics", &headers);
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.lines().any(|l| l == "denno_server_draining 1"),
        "/metrics に denno_server_draining 1 が無い"
    );
    assert!(
        text.lines().any(|l| l == "denno_server_ready 0"),
        "/metrics に denno_server_ready 0 が無い"
    );

    // 会計は動いていない。
    assert!(scheduler_idle(&state));
    assert_eq!(slots_busy(&state), 0);
}

// ---------------------------------------------------------------------------
// 2. 生成系の全ルートが 503 / Retry-After なし / 封筒が系統どおり
// ---------------------------------------------------------------------------

#[tokio::test]
async fn all_generation_routes_503_without_retry_after() {
    let (app, state) = app_with_state();
    let lc = state.scheduler.lifecycle().clone();
    // 起動経路が複数回 drain を通知しても同じ。
    lc.begin_drain();
    lc.begin_drain();
    lc.begin_drain();

    for (method, route, body, family) in generation_routes() {
        let mut previous: Option<Vec<u8>> = None;
        for round in 0..3 {
            let (status, headers, bytes) = send(&app, method, route, Some(&body)).await;
            assert_eq!(
                status,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route} round {round}: drain 中は 503"
            );
            assert_drain_503(route, &headers, &bytes, family);
            if let Some(prev) = &previous {
                assert_eq!(
                    prev, &bytes,
                    "{route} round {round}: 繰り返し拒否で本文が変わった"
                );
            }
            previous = Some(bytes);
        }
        // 拒否はキューに積まない。
        assert_eq!(state.scheduler.pending(), 0, "{route}: pending が増えた");
        assert_eq!(
            state.scheduler.in_flight(),
            0,
            "{route}: in_flight が増えた"
        );
        assert_eq!(slots_busy(&state), 0, "{route}: KV スロットが漏れた");
    }
}

// ---------------------------------------------------------------------------
// 3. drain 中の全ルート行列 (503 は /ready と生成系だけ)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn route_matrix_during_drain_has_only_expected_503() {
    let (app, state) = app_with_state();
    state.scheduler.lifecycle().begin_drain();

    // 200 のままであるべき制御・参照系ルート。
    for uri in [
        "/health",
        "/metrics",
        "/v1/models",
        "/v1/models/denno-test",
        "/api/tags",
        "/api/version",
        "/api/ps",
        "/v1/cache/stats",
    ] {
        let (status, headers, bytes) = send(&app, "GET", uri, None).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{uri}: body = {}",
            String::from_utf8_lossy(&bytes)
        );
        assert_no_retry_after(uri, &headers);
    }

    // 管理系 POST / DELETE も drain 中に通る。
    let (status, headers, bytes) = send(
        &app,
        "POST",
        "/api/show",
        Some(&json!({"model": "denno-test"})),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "/api/show: body = {}",
        String::from_utf8_lossy(&bytes)
    );
    assert_no_retry_after("/api/show", &headers);

    let (status, headers, bytes) = send(&app, "DELETE", "/v1/cache", None).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "DELETE /v1/cache: body = {}",
        String::from_utf8_lossy(&bytes)
    );
    assert_no_retry_after("DELETE /v1/cache", &headers);

    // /ready だけが 503 (draining)。
    let (status, headers, bytes) = send(&app, "GET", "/ready", None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_no_retry_after("/ready", &headers);
    let body = parse_json("/ready", &bytes);
    assert_eq!(body["status"], "draining");
    assert_eq!(body["ready"], false);
    assert_eq!(body["pending"], 0);
    assert_eq!(body["in_flight"], 0);

    // drain は 404 / 405 を 503 に化けさせない (ルーティングは通常どおり)。
    let (status, headers, bytes) = send(&app, "GET", "/v1/models/not-a-model", None).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "未知モデル: body = {}",
        String::from_utf8_lossy(&bytes)
    );
    assert_no_retry_after("/v1/models/not-a-model", &headers);

    let (status, _headers, bytes) = send(&app, "GET", "/no-such-route", None).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "未知ルート: body = {}",
        String::from_utf8_lossy(&bytes)
    );

    let (status, _headers, bytes) = send(&app, "PUT", "/health", None).await;
    assert_eq!(
        status,
        StatusCode::METHOD_NOT_ALLOWED,
        "未対応メソッド: body = {}",
        String::from_utf8_lossy(&bytes)
    );
}

// ---------------------------------------------------------------------------
// 4. drain 中の繰り返し拒否でスロットが漏れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_drain_rejections_leak_no_slots() {
    let (app, state) = app_with_state();

    // ベースライン: drain 前は生成が通り、会計 / スロットが 0 に戻る。
    let (status, headers, bytes) = send(
        &app,
        "POST",
        "/v1/messages",
        Some(&json!({
            "model": "denno-test",
            "messages": [{"role": "user", "content": "t0"}],
            "max_tokens": 8,
            "temperature": 0.0,
        })),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "drain 前の生成: body = {}",
        String::from_utf8_lossy(&bytes)
    );
    assert_no_retry_after("/v1/messages", &headers);
    wait_until("ベースラインの会計が 0 に戻る", || {
        scheduler_idle(&state)
    })
    .await;
    assert_eq!(slots_busy(&state), 0, "ベースラインでスロットが漏れた");

    let total = slots_total(&state);
    assert!(total > 0, "スロット数が 0 の fixture は不正");

    // drain を繰り返し通知してから、生成系ルートをバーストで叩く。
    let lc = state.scheduler.lifecycle().clone();
    for _ in 0..16 {
        lc.begin_drain();
    }
    let rejected = AtomicUsize::new(0);
    for _ in 0..5 {
        for (method, route, body, family) in generation_routes() {
            let (status, headers, bytes) = send(&app, method, route, Some(&body)).await;
            assert_eq!(
                status,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}: 503 でない"
            );
            assert_drain_503(route, &headers, &bytes, family);
            rejected.fetch_add(1, Ordering::Relaxed);
        }
    }
    assert_eq!(rejected.load(Ordering::Relaxed), 5 * 6);

    // 会計 / スロット / キャッシュ統計のどこにも漏れが無い。
    assert_eq!(state.scheduler.pending(), 0, "拒否で pending が増えた");
    assert_eq!(state.scheduler.in_flight(), 0, "拒否で in_flight が増えた");
    assert_eq!(slots_busy(&state), 0, "拒否で KV スロットが busy のまま");
    assert_eq!(slots_total(&state), total, "スロット数が変わった");

    let (status, stats) = get_json(&app, "/v1/cache/stats").await;
    assert_eq!(status, StatusCode::OK, "body = {stats}");
    assert_eq!(stats["kv_slots_busy"], 0, "cache stats に busy が残る");
    assert_eq!(stats["kv_slots"], total, "cache stats のスロット数が不一致");

    // 最後にもう一度 drain を通知しても会計は 0 のまま。
    lc.begin_drain();
    let (status, body) = get_json(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body = {body}");
    assert_eq!(body["pending"], 0);
    assert_eq!(body["in_flight"], 0);
    assert_eq!(slots_busy(&state), 0);
}
