//! Task 2494: `/health` / `/ready` の Loading / Ready / Draining 遷移マトリクス。
//!
//! 契約は `src/lib.rs` の `health` / `ready` / `header_hygiene` /
//! `method_not_allowed` と `src/lifecycle.rs` の実装に合わせる:
//!
//! - `/health` は liveness。状態に関係なく常に 200 `{"status":"ok"}`。
//! - `/ready` は `ready && worker_alive && !draining` のときだけ 200、
//!   それ以外は 503。本文の `status` は `ready` / `loading` / `draining` で
//!   理由を自己記述し、`ready` は受付可否そのもの。
//! - 本文のキー集合は状態によらず一定 (`status` / `ready` / `draining` /
//!   `model_loaded` / `worker_alive` / `model` / `context_length` /
//!   `pending` / `in_flight` / `aborts` / `limits`)。
//! - HEAD は GET と同じコードを返し、本文は空。
//! - GET 以外のメソッドは 405 の OpenAI 封筒 (`error.code =
//!   "method_not_allowed"`)。405 は認証より手前で決まる。
//! - `/health` / `/ready` は認証を要求しない。API キー設定時でも
//!   ヘッダ無し / 不正な鍵で GET の結果が変わらない。
//!
//! 固定 sleep は使わず、状態は `Lifecycle` の公開 API で直接作る。

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// app / HTTP ヘルパ
// ---------------------------------------------------------------------------

/// `ready` を指定して state を作る。`false` は起動直後 (`loading`)。
fn app_state(ready: bool, api_key: Option<&str>) -> (Router, Arc<AppState>) {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    (denno_server::router(state.clone()), state)
}

/// 3 フラグの組み合わせ 1 つ分の app を作る。
/// `ready=false` は `spawn_not_ready`、`!alive` は `mark_worker_dead`、
/// `draining` は `begin_drain` で作る (どちらも一方向)。
fn state_app(ready: bool, alive: bool, draining: bool, api_key: Option<&str>) -> Router {
    let (app, state) = app_state(ready, api_key);
    let lc = state.scheduler.lifecycle();
    if !alive {
        lc.mark_worker_dead();
    }
    if draining {
        lc.begin_drain();
    }
    // fixture の前提: 作った状態がそのまま観測できる。
    assert_eq!(lc.is_ready(), ready, "fixture: ready");
    assert_eq!(lc.worker_alive(), alive, "fixture: worker_alive");
    assert_eq!(lc.is_draining(), draining, "fixture: draining");
    app
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let payload = match body {
        Some(v) => {
            builder = builder.header("content-type", "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let req = builder.body(payload).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

async fn get(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Value) {
    let (status, headers, bytes) = send(app, "GET", uri, &[], None).await;
    (
        status,
        headers,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn top_level_keys(body: &Value) -> BTreeSet<String> {
    body.as_object()
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default()
}

/// `/ready` の本文キー集合 (状態によらず一定)。
fn ready_key_set() -> BTreeSet<String> {
    [
        "status",
        "ready",
        "draining",
        "model_loaded",
        "worker_alive",
        "model",
        "context_length",
        "pending",
        "in_flight",
        "aborts",
        "limits",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn abort_key_set() -> BTreeSet<String> {
    ["completed", "timeout", "disconnected", "error"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn limit_key_set() -> BTreeSet<String> {
    ["max_queue_depth", "request_timeout_secs"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// 200 / 503 共通のヘッダ衛生。運用プローブは推論系ではないので
/// `cache-control` / `x-accel-buffering` / `Retry-After` を付けない。
fn assert_probe_headers(headers: &HeaderMap, success: bool, what: &str) {
    assert_eq!(
        hdr(headers, "x-content-type-options").as_deref(),
        Some("nosniff"),
        "{what}: x-content-type-options"
    );
    let want_ct = if success {
        "application/json; charset=utf-8"
    } else {
        "application/json"
    };
    assert_eq!(
        hdr(headers, "content-type").as_deref(),
        Some(want_ct),
        "{what}: content-type"
    );
    assert_eq!(hdr(headers, "cache-control"), None, "{what}: cache-control");
    assert_eq!(
        hdr(headers, "x-accel-buffering"),
        None,
        "{what}: x-accel-buffering"
    );
    assert_eq!(hdr(headers, "retry-after"), None, "{what}: Retry-After");
    let rid = hdr(headers, "x-request-id").unwrap_or_default();
    assert!(!rid.is_empty(), "{what}: x-request-id が空");
}

/// 8 状態のうちの 1 つを HTTP で観測し、コード・本文・ヘッダを突き合わせる。
async fn assert_state(app: &Router, ready: bool, alive: bool, draining: bool) {
    let serving = ready && alive && !draining;
    let want_status = if serving {
        "ready"
    } else if draining {
        "draining"
    } else {
        "loading"
    };
    let label = format!("ready={ready} alive={alive} draining={draining}");

    let (status, headers, body) = get(app, "/ready").await;
    assert_eq!(
        status,
        if serving {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        "{label}: /ready code (body = {body})"
    );
    assert_eq!(body["status"], want_status, "{label}: body = {body}");
    assert_eq!(body["ready"], serving, "{label}: body = {body}");
    assert_eq!(body["draining"], draining, "{label}: body = {body}");
    assert_eq!(body["model_loaded"], ready, "{label}: body = {body}");
    assert_eq!(body["worker_alive"], alive, "{label}: body = {body}");
    assert_eq!(body["model"], "denno-test", "{label}: body = {body}");
    assert!(
        body["context_length"].as_u64().unwrap_or(0) > 0,
        "{label}: context_length が正でない: {body}"
    );
    assert_eq!(body["pending"], 0, "{label}: body = {body}");
    assert_eq!(body["in_flight"], 0, "{label}: body = {body}");
    assert_eq!(
        top_level_keys(&body),
        ready_key_set(),
        "{label}: /ready のキー集合が変わった: {body}"
    );
    assert_eq!(
        body["aborts"]
            .as_object()
            .map(|m| m.keys().cloned().collect::<BTreeSet<_>>()),
        Some(abort_key_set()),
        "{label}: aborts のキー集合: {body}"
    );
    for key in ["completed", "timeout", "disconnected", "error"] {
        assert!(
            body["aborts"][key].is_u64(),
            "{label}: aborts.{key} が数値でない: {body}"
        );
    }
    assert_eq!(
        body["limits"]
            .as_object()
            .map(|m| m.keys().cloned().collect::<BTreeSet<_>>()),
        Some(limit_key_set()),
        "{label}: limits のキー集合: {body}"
    );
    assert_eq!(
        body["limits"]["max_queue_depth"], 8,
        "{label}: body = {body}"
    );
    assert!(
        body["limits"]["request_timeout_secs"].is_u64(),
        "{label}: request_timeout_secs が数値でない: {body}"
    );
    assert_probe_headers(&headers, serving, &format!("{label} /ready"));

    // liveness は全状態で 200 かつ status だけ。
    let (hstatus, hheaders, hbody) = get(app, "/health").await;
    assert_eq!(hstatus, StatusCode::OK, "{label}: /health code");
    assert_eq!(hbody, json!({"status": "ok"}), "{label}: /health 本文");
    assert_eq!(
        top_level_keys(&hbody).len(),
        1,
        "{label}: /health は status だけ: {hbody}"
    );
    assert_probe_headers(&hheaders, true, &format!("{label} /health"));
}

// ---------------------------------------------------------------------------
// 1. 8 状態すべてのコード / 本文キー / ヘッダ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn matrix_status_and_payload_for_all_eight_states() {
    let mut seen: Vec<(bool, bool, bool)> = Vec::new();
    for ready in [false, true] {
        for alive in [false, true] {
            for draining in [false, true] {
                let app = state_app(ready, alive, draining, None);
                assert_state(&app, ready, alive, draining).await;
                seen.push((ready, alive, draining));
            }
        }
    }
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 8, "8 通りすべてを踏んでいない: {seen:?}");
}

/// 200 は 1 通りだけ、503 は 7 通り。503 の理由は drain が 4 通り、
/// 残り 3 通りが loading。
#[tokio::test]
async fn matrix_status_code_distribution_is_exact() {
    let mut ok = 0usize;
    let mut unavailable = 0usize;
    let mut ready_reason = 0usize;
    let mut loading_reason = 0usize;
    let mut draining_reason = 0usize;
    for ready in [false, true] {
        for alive in [false, true] {
            for draining in [false, true] {
                let app = state_app(ready, alive, draining, None);
                let (status, _, body) = get(&app, "/ready").await;
                match status {
                    StatusCode::OK => ok += 1,
                    StatusCode::SERVICE_UNAVAILABLE => unavailable += 1,
                    other => panic!("想定外の /ready コード {other}: {body}"),
                }
                match body["status"].as_str() {
                    Some("ready") => ready_reason += 1,
                    Some("loading") => loading_reason += 1,
                    Some("draining") => draining_reason += 1,
                    other => panic!("想定外の /ready status {other:?}: {body}"),
                }
            }
        }
    }
    assert_eq!(ok, 1);
    assert_eq!(unavailable, 7);
    assert_eq!(ready_reason, 1);
    assert_eq!(draining_reason, 4);
    assert_eq!(loading_reason, 3);
}

// ---------------------------------------------------------------------------
// 2. HEAD は GET と同じコードで本文が空
// ---------------------------------------------------------------------------

#[tokio::test]
async fn head_mirrors_get_status_with_empty_body_in_all_states() {
    for ready in [false, true] {
        for alive in [false, true] {
            for draining in [false, true] {
                let app = state_app(ready, alive, draining, None);
                let label = format!("ready={ready} alive={alive} draining={draining}");

                let (get_status, _, _) = get(&app, "/ready").await;
                let (head_status, headers, bytes) = send(&app, "HEAD", "/ready", &[], None).await;
                assert_eq!(head_status, get_status, "{label}: HEAD /ready のコード");
                assert!(bytes.is_empty(), "{label}: HEAD /ready に本文がある");
                assert_eq!(
                    hdr(&headers, "x-content-type-options").as_deref(),
                    Some("nosniff"),
                    "{label}: HEAD /ready nosniff"
                );

                let (head_status, headers, bytes) = send(&app, "HEAD", "/health", &[], None).await;
                assert_eq!(
                    head_status,
                    StatusCode::OK,
                    "{label}: HEAD /health のコード"
                );
                assert!(bytes.is_empty(), "{label}: HEAD /health に本文がある");
                assert_eq!(
                    hdr(&headers, "x-content-type-options").as_deref(),
                    Some("nosniff"),
                    "{label}: HEAD /health nosniff"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. GET 以外は 405 の OpenAI 封筒 (状態・認証と独立)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unsupported_methods_return_405_json_envelope() {
    for (ready, alive, draining) in [
        (false, true, false),
        (true, true, false),
        (true, true, true),
    ] {
        let app = state_app(ready, alive, draining, Some("matrix-secret"));
        for (method, path) in [
            ("POST", "/health"),
            ("PUT", "/health"),
            ("DELETE", "/health"),
            ("POST", "/ready"),
            ("PATCH", "/ready"),
            ("DELETE", "/ready"),
        ] {
            // 正しい鍵を付けても、付けなくても 405 (メソッド判定が先)。
            for headers in [vec![], vec![("authorization", "Bearer matrix-secret")]] {
                let (status, resp_headers, bytes) =
                    send(&app, method, path, &headers, Some(json!({"probe": true}))).await;
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                assert_eq!(
                    status,
                    StatusCode::METHOD_NOT_ALLOWED,
                    "{method} {path} headers={headers:?}: body = {body}"
                );
                assert_eq!(
                    body["error"]["code"], "method_not_allowed",
                    "{method} {path}: body = {body}"
                );
                assert_eq!(
                    body["error"]["type"], "invalid_request_error",
                    "{method} {path}: body = {body}"
                );
                assert_eq!(
                    body["error"]["param"],
                    Value::Null,
                    "{method} {path}: body = {body}"
                );
                let message = body["error"]["message"].as_str().unwrap_or_default();
                assert!(
                    message.contains(method) && message.contains(path),
                    "{method} {path}: メッセージがメソッドとパスを含まない: {body}"
                );
                assert_eq!(
                    hdr(&resp_headers, "content-type").as_deref(),
                    Some("application/json"),
                    "{method} {path}: content-type"
                );
                assert_eq!(
                    hdr(&resp_headers, "x-content-type-options").as_deref(),
                    Some("nosniff"),
                    "{method} {path}: nosniff"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 認証バイパス: 鍵の有無・正誤で GET の結果が変わらない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn probes_bypass_auth_in_every_state() {
    const KEY: &str = "matrix-secret-key";
    let variants: [Vec<(&str, &str)>; 4] = [
        vec![],
        vec![("authorization", "Bearer wrong-key")],
        vec![("x-api-key", "wrong-key")],
        vec![("authorization", "Basic bWF0cml4")],
    ];

    for (ready, alive, draining) in [
        (false, true, false),
        (true, true, false),
        (true, true, true),
        (true, false, false),
    ] {
        let app = state_app(ready, alive, draining, Some(KEY));
        let label = format!("ready={ready} alive={alive} draining={draining}");

        let (base_status, _, base_body) = get(&app, "/ready").await;
        let (base_h_status, _, base_h_body) = get(&app, "/health").await;

        for headers in &variants {
            // クエリ付きでも同じ扱い (プローブはクエリを見ない)。
            for uri in ["/ready", "/ready?verbose=1"] {
                let (status, _, bytes) = send(&app, "GET", uri, headers, None).await;
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                assert_eq!(
                    status, base_status,
                    "{label}: GET {uri} headers={headers:?} でコードが変わった"
                );
                assert_eq!(
                    body, base_body,
                    "{label}: GET {uri} headers={headers:?} で本文が変わった"
                );
            }
            let (status, _, bytes) = send(&app, "GET", "/health", headers, None).await;
            let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            assert_eq!(
                status, base_h_status,
                "{label}: /health headers={headers:?} でコードが変わった"
            );
            assert_eq!(
                body, base_h_body,
                "{label}: /health headers={headers:?} で本文が変わった"
            );
            assert_eq!(body, json!({"status": "ok"}), "{label}: /health 本文");
        }
    }
}
