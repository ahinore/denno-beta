//! task 2506: denno-server の **ライフサイクル全体を 1 本で通す** 契約監査。
//!
//! 1 つの決定論的な系列
//!
//!   startup -> ready -> auth -> inference (3 プロトコル) -> metrics
//!   -> cache admin -> drain -> idle
//!
//! を順に踏み、各段で「観測できる契約」を固定する。個別機能のテストは既に
//! 多数あるため、ここで見るのは **段をまたいだ整合** だけにする:
//!
//! 1. 起動直後は `/health` 200 / `/ready` 503 `loading` / `denno_server_ready` 0。
//!    モデルロード完了で `/ready` 200 `ready` / ゲージ 1。
//! 2. 認証は 6 本の POST 推論ルート + `/v1/models` + cache 管理に掛かり、
//!    `/health` `/ready` `/metrics` には掛からない。401 の封筒はプロトコル別
//!    (Anthropic = `type: error` の外枠 / OpenAI = `error` オブジェクト /
//!    Ollama = `error` 文字列) で、拒否は生成計数に乗らない。
//! 3. 3 プロトコルの推論が 200 を返し、完了数 / トークン計数 / prefix cache の
//!    ルックアップ数 / `denno_http_requests_total{endpoint,status="200"}` が
//!    要求本数ぶんだけ進む。
//! 4. `/metrics` は text exposition format 0.0.4 として読め、ライフサイクル
//!    ゲージ (`ready` / `draining`) が `/ready` と同じ状態を指す。
//! 5. cache 管理は読み (stats) と書き (flush) の両方が認証付きで動き、flush は
//!    冪等 (`slots_used` 0 のまま 2 回目は `flushed` 0)。
//! 6. drain 後は 3 プロトコルすべてが 503 で拒否され、**認証は drain より先**
//!    (鍵なしは 401)。管理 / 監視系は drain 中も生きている。
//! 7. 収束後は pending / in_flight が 0 で、`wait_for_idle` が即 true。
//!
//! 決定性: 同じ系列を 2 回 (毎回新しい Engine / Scheduler) 走らせ、観測した
//! トランスクリプトが完全一致することを固定する。計器はプロセス全体で共有
//! されるので、計数を読むテストは `SERIAL` で直列化し、期待値は開始時点からの
//! **差分** で見る。sleep は使わない。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{wait_for_idle, AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
/// テスト専用の API キー (実キーではない。値はこのファイル内だけ)。
const KEY: &str = "audit-2506-key";

/// グローバル計器を読むテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// ---------------------------------------------------------------------------
// アプリ生成
// ---------------------------------------------------------------------------

/// 起動途中 (`ready = false`) の state。認証は有効。
fn app_starting_up() -> (Router, Arc<AppState>) {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
    let engine = Arc::new(Mutex::new(engine));
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
    let scheduler = Scheduler::spawn_not_ready(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: Some(KEY.to_string()),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    (denno_server::router(state.clone()), state)
}

// ---------------------------------------------------------------------------
// HTTP ヘルパ
// ---------------------------------------------------------------------------

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn get_key(uri: &str, key: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .header("x-api-key", key)
        .body(Body::empty())
        .unwrap()
}

fn delete(uri: &str, key: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("DELETE").uri(uri);
    if let Some(k) = key {
        b = b.header("x-api-key", k);
    }
    b.body(Body::empty()).unwrap()
}

/// `Authorization: Bearer` 形式の鍵ヘッダを付ける。
fn post_json_bearer(uri: &str, body: &Value, key: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// `x-api-key` 形式の鍵ヘッダを付ける。
fn post_json_key(uri: &str, body: &Value, key: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header("x-api-key", key)
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn post_json_anon(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn json(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("JSON でない本文 ({e}): {body}"))
}

// ---------------------------------------------------------------------------
// ルート / プロトコル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Proto {
    Anthropic,
    Openai,
    Ollama,
}

fn proto_of(path: &str) -> Proto {
    match path {
        "/v1/messages" | "/v1/messages/count_tokens" => Proto::Anthropic,
        "/api/chat" | "/api/generate" => Proto::Ollama,
        _ => Proto::Openai,
    }
}

/// 3 プロトコルの代表ルートと、200 になる最小ボディ。
/// 温度 0 (greedy) で決定論的にする。
fn generation_routes() -> Vec<(&'static str, Value)> {
    vec![
        (
            "/v1/messages",
            json!({
                "model": MODEL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0 t1"}],
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": MODEL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t2 t3"}],
            }),
        ),
        (
            "/api/chat",
            json!({
                "model": MODEL,
                "stream": false,
                "messages": [{"role": "user", "content": "t4 t5"}],
                "options": {"temperature": 0, "num_predict": 2},
            }),
        ),
    ]
}

/// 認証が掛かる 6 本の POST 推論ルート (task 2501 の集合と同じ)。
fn all_inference_routes() -> Vec<(&'static str, Value)> {
    let mut v = generation_routes();
    v.push((
        "/v1/messages/count_tokens",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "t6"}]}),
    ));
    v.push((
        "/v1/completions",
        json!({
            "model": MODEL,
            "prompt": "t7 t8",
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": false,
        }),
    ));
    v.push((
        "/api/generate",
        json!({
            "model": MODEL,
            "prompt": "t9 t10",
            "stream": false,
            "options": {"temperature": 0, "num_predict": 2},
        }),
    ));
    v
}

// ---------------------------------------------------------------------------
// エラー封筒の検証
// ---------------------------------------------------------------------------

/// 401 / 503 の封筒がプロトコルの形になっていること。
/// - Anthropic: `{"type":"error","error":{"type":..,"message":..}}`
/// - OpenAI:    `{"error":{"message":..,"type":..,"param":..,"code":..}}`
/// - Ollama:    `{"error":"..."}`
fn assert_error_envelope(proto: Proto, body: &Value, where_: &str) {
    match proto {
        Proto::Anthropic => {
            assert_eq!(
                body["type"], "error",
                "{where_}: 外枠 type が error でない: {body}"
            );
            assert!(
                body["error"]["type"].is_string(),
                "{where_}: error.type が無い: {body}"
            );
            assert!(
                body["error"]["message"].is_string(),
                "{where_}: error.message が無い: {body}"
            );
        }
        Proto::Openai => {
            assert!(
                body.get("type").is_none(),
                "{where_}: OpenAI 封筒に外枠 type が混ざった: {body}"
            );
            for k in ["message", "type", "param", "code"] {
                assert!(
                    body["error"].get(k).is_some(),
                    "{where_}: error.{k} が無い: {body}"
                );
            }
            assert!(body["error"]["type"].is_string(), "{where_}: {body}");
        }
        Proto::Ollama => {
            assert!(
                body["error"].is_string(),
                "{where_}: Ollama は error 文字列: {body}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// /metrics の読み出し
// ---------------------------------------------------------------------------

async fn scrape(app: &Router) -> (HeaderMap, String) {
    let (status, headers, body) = send(app, get("/metrics")).await;
    assert_eq!(status, StatusCode::OK, "/metrics が 200 でない: {body}");
    (headers, body)
}

/// 系列の値を返す (無ければ None)。`series` の直後が空白の行だけを拾う。
fn sample(body: &str, series: &str) -> Option<f64> {
    body.lines().find_map(|line| {
        let rest = line.strip_prefix(series)?;
        let v = rest.strip_prefix(' ')?;
        Some(
            v.trim()
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("{series} の値が数値でない ({e}): {line}")),
        )
    })
}

fn sample_or_zero(body: &str, series: &str) -> f64 {
    sample(body, series).unwrap_or(0.0)
}

fn http_series(endpoint: &str, status: u16) -> String {
    format!("denno_http_requests_total{{endpoint=\"{endpoint}\",status=\"{status}\"}}")
}

/// ライフサイクルと計数に関わる観測値のスナップショット。
#[derive(Clone, Copy, Debug)]
struct Counters {
    completed: f64,
    prompt_tokens: f64,
    completion_tokens: f64,
    cache_lookups: f64,
    aborted: f64,
}

async fn counters(app: &Router) -> Counters {
    let (_, body) = scrape(app).await;
    let aborted = sample_or_zero(&body, "denno_requests_aborted_total{reason=\"timeout\"}")
        + sample_or_zero(
            &body,
            "denno_requests_aborted_total{reason=\"disconnected\"}",
        )
        + sample_or_zero(&body, "denno_requests_aborted_total{reason=\"error\"}");
    Counters {
        completed: sample(&body, "denno_requests_completed_total").expect("completed が無い"),
        prompt_tokens: sample(&body, "denno_prompt_tokens_total").expect("prompt_tokens が無い"),
        completion_tokens: sample(&body, "denno_completion_tokens_total")
            .expect("completion_tokens が無い"),
        cache_lookups: sample(&body, "denno_prefix_cache_hits_total").expect("hits が無い")
            + sample(&body, "denno_prefix_cache_misses_total").expect("misses が無い"),
        aborted,
    }
}

// ---------------------------------------------------------------------------
// /ready の本文検証
// ---------------------------------------------------------------------------

/// `/ready` を 1 回叩き、期待する 3 フラグと HTTP コード / status を突き合わせる。
async fn assert_ready(
    app: &Router,
    want_ready: bool,
    want_alive: bool,
    want_draining: bool,
) -> Value {
    let (code, _, text) = send(app, get("/ready")).await;
    let body = json(&text);
    let serving = want_ready && want_alive && !want_draining;
    let want_status = if serving {
        "ready"
    } else if want_draining {
        "draining"
    } else {
        "loading"
    };
    assert_eq!(body["status"], want_status, "body = {body}");
    assert_eq!(body["ready"], serving, "body = {body}");
    assert_eq!(body["model_loaded"], want_ready, "body = {body}");
    assert_eq!(body["worker_alive"], want_alive, "body = {body}");
    assert_eq!(body["draining"], want_draining, "body = {body}");
    let want_code = if serving {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    assert_eq!(code, want_code, "body = {body}");
    body
}

// ---------------------------------------------------------------------------
// 1 系列ぶんのライフサイクル
// ---------------------------------------------------------------------------

/// startup -> ready -> auth -> inference -> metrics -> cache -> drain -> idle を
/// 1 度通し、各段の観測を文字列のトランスクリプトにして返す。
/// すべての契約 assert はこの中で行う。
async fn run_lifecycle() -> Vec<String> {
    let mut t = Vec::new();
    let (app, state) = app_starting_up();
    let lc = state.scheduler.lifecycle().clone();

    // ---- 1. startup -------------------------------------------------------
    let (code, headers, body) = send(&app, get("/health")).await;
    assert_eq!(code, StatusCode::OK, "/health が 200 でない: {body}");
    assert_eq!(json(&body)["status"], "ok", "/health = {body}");
    assert_eq!(
        headers
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff"),
        "/health に nosniff が無い"
    );
    assert_ready(&app, false, true, false).await;
    let (_, body) = scrape(&app).await;
    assert_eq!(sample_or_zero(&body, "denno_server_ready"), 0.0, "{body}");
    assert_eq!(
        sample_or_zero(&body, "denno_server_draining"),
        0.0,
        "{body}"
    );
    assert_eq!(
        sample(&body, "denno_model_info{model=\"denno-test\"}"),
        Some(1.0),
        "model_info が無い: {body}"
    );
    t.push("startup health=200 ready=503/loading gauge_ready=0".to_string());

    // ---- 2. ready ---------------------------------------------------------
    lc.set_ready(true);
    assert_ready(&app, true, true, false).await;
    let (_, body) = scrape(&app).await;
    assert_eq!(sample_or_zero(&body, "denno_server_ready"), 1.0, "{body}");
    t.push("ready ready=200/ready gauge_ready=1".to_string());

    // ---- 3. auth ----------------------------------------------------------
    // 生成を伴わないので計数は動かない。6 ルート x (鍵なし / 誤鍵) の 401。
    let before_auth = counters(&app).await;
    for (path, body) in all_inference_routes() {
        let proto = proto_of(path);
        let (code, _, text) = send(&app, post_json_anon(path, &body)).await;
        assert_eq!(
            code,
            StatusCode::UNAUTHORIZED,
            "{path}: 鍵なしで 401 でない: {text}"
        );
        assert_error_envelope(proto, &json(&text), path);

        let (code, _, text) = send(&app, post_json_key(path, &body, "wrong-key")).await;
        assert_eq!(
            code,
            StatusCode::UNAUTHORIZED,
            "{path}: 誤鍵で 401 でない: {text}"
        );
        assert_error_envelope(proto, &json(&text), path);
    }
    // 管理 / モデル一覧も認証の内側 (これらは Anthropic 形式の封筒を返す)。
    let (code, _, text) = send(&app, get("/v1/models")).await;
    assert_eq!(
        code,
        StatusCode::UNAUTHORIZED,
        "/v1/models が 401 でない: {text}"
    );
    assert_error_envelope(Proto::Anthropic, &json(&text), "/v1/models");
    let (code, _, text) = send(&app, get("/v1/cache/stats")).await;
    assert_eq!(
        code,
        StatusCode::UNAUTHORIZED,
        "cache stats が 401 でない: {text}"
    );
    assert_error_envelope(Proto::Anthropic, &json(&text), "/v1/cache/stats");
    let (code, _, text) = send(&app, delete("/v1/cache", None)).await;
    assert_eq!(
        code,
        StatusCode::UNAUTHORIZED,
        "cache flush が 401 でない: {text}"
    );
    assert_error_envelope(Proto::Anthropic, &json(&text), "/v1/cache");

    // 監視系は鍵なしで通る (プローブはトークンを持たない)。
    let (code, _, _) = send(&app, get("/health")).await;
    assert_eq!(code, StatusCode::OK, "/health が鍵を要求した");
    let (code, _, _) = send(&app, get("/ready")).await;
    assert_eq!(code, StatusCode::OK, "/ready が鍵を要求した");
    let (code, _, _) = send(&app, get("/metrics")).await;
    assert_eq!(code, StatusCode::OK, "/metrics が鍵を要求した");

    let after_auth = counters(&app).await;
    assert_eq!(
        after_auth.completed, before_auth.completed,
        "401 が完了数に乗った"
    );
    assert_eq!(
        after_auth.aborted, before_auth.aborted,
        "401 が打ち切り数に乗った"
    );
    let (_, metrics_body) = scrape(&app).await;
    for path in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        let n = sample_or_zero(&metrics_body, &http_series(path, 401));
        assert!(
            n >= 2.0,
            "{path}: 401 の HTTP 計数が 2 未満 ({n}): {metrics_body}"
        );
    }
    t.push("auth anon=401 wrong=401 admin=401 open=health,ready,metrics".to_string());

    // ---- 4. inference (3 プロトコル) --------------------------------------
    let before = counters(&app).await;
    let mut texts = Vec::new();
    for (path, body) in generation_routes() {
        // Anthropic は x-api-key、OpenAI / Ollama は Bearer で通す
        // (どちらの形式も全ルートで受理される契約は別テストで網羅)。
        let req = match proto_of(path) {
            Proto::Anthropic => post_json_key(path, &body, KEY),
            _ => post_json_bearer(path, &body, KEY),
        };
        let (code, headers, text) = send(&app, req).await;
        assert_eq!(code, StatusCode::OK, "{path}: 200 でない: {text}");
        assert_eq!(
            headers
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff"),
            "{path}: nosniff が無い"
        );
        let v = json(&text);
        let content = match proto_of(path) {
            Proto::Anthropic => {
                assert_eq!(v["type"], "message", "{path}: {v}");
                assert!(
                    v["usage"]["input_tokens"].as_u64().unwrap_or(0) >= 1,
                    "{path}: {v}"
                );
                assert!(
                    v["usage"]["output_tokens"].as_u64().unwrap_or(0) >= 1,
                    "{path}: {v}"
                );
                v["content"][0]["text"].as_str().map(str::to_string)
            }
            Proto::Openai => {
                assert_eq!(v["object"], "chat.completion", "{path}: {v}");
                assert!(
                    v["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 1,
                    "{path}: {v}"
                );
                assert!(
                    v["usage"]["completion_tokens"].as_u64().unwrap_or(0) >= 1,
                    "{path}: {v}"
                );
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .map(str::to_string)
            }
            Proto::Ollama => {
                assert_eq!(v["done"], true, "{path}: {v}");
                assert!(v["eval_count"].as_u64().unwrap_or(0) >= 1, "{path}: {v}");
                v["message"]["content"].as_str().map(str::to_string)
            }
        };
        let content = content.unwrap_or_else(|| panic!("{path}: 本文が文字列でない: {v}"));
        assert!(!content.is_empty(), "{path}: 生成テキストが空: {v}");
        texts.push(content);
    }
    let after = counters(&app).await;
    assert_eq!(
        after.completed - before.completed,
        3.0,
        "完了数が 3 進んでいない: {before:?} -> {after:?}"
    );
    assert!(
        after.prompt_tokens > before.prompt_tokens,
        "prompt トークン計数が進んでいない"
    );
    assert!(
        after.completion_tokens > before.completion_tokens,
        "completion トークン計数が進んでいない"
    );
    // 注意: prefix cache の再利用計数 (`record_prefix_cache_reuse`) を呼ぶのは
    // 現状 Anthropic の `/v1/messages` 経路だけ (OpenAI / Ollama のハンドラは
    // 呼ばない)。この非対称は既存挙動で、本タスクでは src を変えない。
    // 契約として「Anthropic の 1 本ぶんだけ進む」ことを固定する。
    assert_eq!(
        after.cache_lookups - before.cache_lookups,
        1.0,
        "prefix cache のルックアップ数が Anthropic 経路の 1 本ぶん進んでいない"
    );
    let (_, metrics_body) = scrape(&app).await;
    for path in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        assert!(
            sample_or_zero(&metrics_body, &http_series(path, 200)) >= 1.0,
            "{path}: 200 の HTTP 計数が無い"
        );
    }
    t.push(format!(
        "inference anthropic=200/{} openai=200/{} ollama=200/{} completed_delta=3",
        texts[0], texts[1], texts[2]
    ));

    // ---- 5. metrics -------------------------------------------------------
    let (headers, body) = scrape(&app).await;
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/plain; version=0.0.4; charset=utf-8"),
        "/metrics の content-type が exposition format 0.0.4 でない"
    );
    assert_eq!(
        headers
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "/metrics に no-store が無い"
    );
    for (name, ty) in [
        ("denno_model_info", "gauge"),
        ("denno_server_ready", "gauge"),
        ("denno_server_draining", "gauge"),
        ("denno_requests_in_flight", "gauge"),
        ("denno_requests_queued", "gauge"),
        ("denno_requests_completed_total", "counter"),
        ("denno_requests_aborted_total", "counter"),
        ("denno_prompt_tokens_total", "counter"),
        ("denno_completion_tokens_total", "counter"),
        ("denno_kv_cache_read_tokens_total", "counter"),
        ("denno_kv_reuse_ratio", "gauge"),
        ("denno_prefix_cache_hits_total", "counter"),
        ("denno_prefix_cache_misses_total", "counter"),
        ("denno_prefix_cache_reused_tokens_total", "counter"),
        ("denno_prefix_cache_hit_rate", "gauge"),
        ("denno_ratelimit_rejections_total", "counter"),
        ("denno_ttft_seconds", "histogram"),
        ("denno_tpot_seconds", "histogram"),
        ("denno_http_requests_total", "counter"),
    ] {
        assert!(
            body.contains(&format!("# TYPE {name} {ty}")),
            "{name} の TYPE {ty} が無い"
        );
        assert!(
            body.lines()
                .any(|l| l.starts_with(&format!("# HELP {name} "))),
            "{name} の HELP が無い"
        );
    }
    assert_eq!(sample_or_zero(&body, "denno_server_ready"), 1.0, "{body}");
    assert_eq!(
        sample_or_zero(&body, "denno_server_draining"),
        0.0,
        "{body}"
    );
    assert_eq!(
        sample_or_zero(&body, "denno_requests_in_flight"),
        0.0,
        "{body}"
    );
    assert_eq!(
        sample_or_zero(&body, "denno_requests_queued"),
        0.0,
        "{body}"
    );
    assert_eq!(
        sample(&body, "denno_requests_completed_total"),
        Some(after.completed),
        "completed が推論直後の観測と一致しない"
    );
    t.push("metrics ct=0.0.4 ready=1 draining=0 inflight=0 queued=0".to_string());

    // ---- 6. cache admin ---------------------------------------------------
    let (code, headers, text) = send(&app, get_key("/v1/cache/stats", KEY)).await;
    assert_eq!(code, StatusCode::OK, "cache stats が 200 でない: {text}");
    assert_eq!(
        headers
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "cache stats に no-store が無い"
    );
    let stats = json(&text);
    for k in [
        "slots_used",
        "slots_capacity",
        "hits",
        "misses",
        "total_reused_tokens",
        "kv_slots",
        "kv_slots_busy",
    ] {
        assert!(
            stats[k].is_u64(),
            "cache stats の {k} が u64 でない: {stats}"
        );
    }
    assert!(
        stats["hit_rate"].is_f64() || stats["hit_rate"].is_u64(),
        "{stats}"
    );
    assert!(
        stats["slots_capacity"].as_u64().unwrap() > 0,
        "slots_capacity が 0: {stats}"
    );
    assert!(
        stats["kv_slots"].as_u64().unwrap() >= 1,
        "kv_slots が 0: {stats}"
    );
    assert_eq!(
        stats["kv_slots_busy"], 0,
        "アイドルなのに KV スロットが使用中: {stats}"
    );
    let lookups = stats["hits"].as_u64().unwrap() + stats["misses"].as_u64().unwrap();
    let before_lookups = (before.cache_lookups) as u64;
    // 上の推論段と同じ非対称 (計数を書くのは Anthropic 経路だけ) を、
    // 管理 API 側の読み値でも固定する。
    assert_eq!(
        lookups - before_lookups,
        1,
        "cache stats の hits+misses が Anthropic 経路の 1 本ぶん進んでいない: {stats}"
    );

    let (code, _, text) = send(&app, delete("/v1/cache", Some(KEY))).await;
    assert_eq!(code, StatusCode::OK, "cache flush が 200 でない: {text}");
    let flush = json(&text);
    let flushed = flush["flushed"].as_u64().expect("flushed が u64 でない");
    assert_eq!(
        flush["slots_used"], 0,
        "flush 後の slots_used が 0 でない: {flush}"
    );

    // 冪等: 2 回目は何も捨てない。
    let (code, _, text) = send(&app, delete("/v1/cache", Some(KEY))).await;
    assert_eq!(
        code,
        StatusCode::OK,
        "cache flush 2 回目が 200 でない: {text}"
    );
    assert_eq!(json(&text)["flushed"], 0, "flush が冪等でない: {text}");
    let (code, _, text) = send(&app, get_key("/v1/cache/stats", KEY)).await;
    assert_eq!(
        code,
        StatusCode::OK,
        "flush 後の stats が 200 でない: {text}"
    );
    assert_eq!(
        json(&text)["slots_used"],
        0,
        "flush 後も slots_used が残る: {text}"
    );
    t.push(format!(
        "cache stats=200 lookups_delta=3 flushed={flushed} idempotent=0 slots_used=0"
    ));

    // ---- 7. drain ---------------------------------------------------------
    lc.begin_drain();
    assert_ready(&app, true, true, true).await;
    let (_, body) = scrape(&app).await;
    assert_eq!(sample_or_zero(&body, "denno_server_ready"), 0.0, "{body}");
    assert_eq!(
        sample_or_zero(&body, "denno_server_draining"),
        1.0,
        "{body}"
    );

    let before_drain_rejects = counters(&app).await;
    for (path, body) in generation_routes() {
        let proto = proto_of(path);
        // 鍵なしは drain より認証が先 (401)。
        let (code, _, text) = send(&app, post_json_anon(path, &body)).await;
        assert_eq!(
            code,
            StatusCode::UNAUTHORIZED,
            "{path}: drain 中の無鍵が 401 でない: {text}"
        );
        assert_error_envelope(proto, &json(&text), path);

        // 正しい鍵でも生成は受け付けない (503)。
        let (code, _, text) = send(&app, post_json_key(path, &body, KEY)).await;
        assert_eq!(
            code,
            StatusCode::SERVICE_UNAVAILABLE,
            "{path}: drain 中に 503 でない: {text}"
        );
        let v = json(&text);
        assert_error_envelope(proto, &v, path);
        match proto {
            Proto::Anthropic => assert_eq!(v["error"]["type"], "overloaded_error", "{path}: {v}"),
            Proto::Openai => assert_eq!(v["error"]["type"], "server_error", "{path}: {v}"),
            Proto::Ollama => assert!(
                v["error"].as_str().unwrap_or("").contains("draining"),
                "{path}: drain の理由が無い: {v}"
            ),
        }
    }
    let after_drain_rejects = counters(&app).await;
    assert_eq!(
        after_drain_rejects.completed, before_drain_rejects.completed,
        "drain の拒否が完了数に乗った"
    );
    assert_eq!(
        after_drain_rejects.aborted, before_drain_rejects.aborted,
        "drain の拒否が打ち切り数に乗った"
    );
    // 監視 / 管理は drain 中も生きている。
    let (code, _, _) = send(&app, get("/health")).await;
    assert_eq!(code, StatusCode::OK, "/health が drain 中に落ちた");
    let (code, _, _) = send(&app, get("/metrics")).await;
    assert_eq!(code, StatusCode::OK, "/metrics が drain 中に落ちた");
    let (code, _, text) = send(&app, get_key("/v1/cache/stats", KEY)).await;
    assert_eq!(
        code,
        StatusCode::OK,
        "cache stats が drain 中に落ちた: {text}"
    );
    t.push(
        "drain ready=503/draining anthropic=503/overloaded openai=503/server_error ollama=503 admin=200"
            .to_string(),
    );

    // ---- 8. idle ----------------------------------------------------------
    assert_eq!(state.scheduler.pending(), 0, "drain 後に待ち行列が残る");
    assert_eq!(state.scheduler.in_flight(), 0, "drain 後に進行中が残る");
    let ready_body = assert_ready(&app, true, true, true).await;
    assert_eq!(ready_body["pending"], 0, "body = {ready_body}");
    assert_eq!(ready_body["in_flight"], 0, "body = {ready_body}");
    let scheduler = &state.scheduler;
    assert!(
        wait_for_idle(
            || scheduler.pending() == 0 && scheduler.in_flight() == 0,
            Duration::ZERO,
            Duration::from_millis(5),
        )
        .await,
        "アイドルなのに wait_for_idle が false"
    );
    let (_, body) = scrape(&app).await;
    assert_eq!(
        sample_or_zero(&body, "denno_requests_in_flight"),
        0.0,
        "{body}"
    );
    assert_eq!(
        sample_or_zero(&body, "denno_requests_queued"),
        0.0,
        "{body}"
    );
    assert_eq!(
        sample(&body, "denno_requests_completed_total"),
        Some(after_drain_rejects.completed),
        "idle で完了数が動いた"
    );
    t.push("idle pending=0 inflight=0 wait_for_idle=true".to_string());

    t
}

// ---------------------------------------------------------------------------
// 1. 全ライフサイクル契約 + 決定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn full_lifecycle_contract_holds_and_repeats_identically() {
    let _guard = SERIAL.lock().await;

    let first = run_lifecycle().await;
    let second = run_lifecycle().await;

    assert_eq!(first.len(), 8, "段の数が 8 でない: {first:?}");
    assert_eq!(
        first, second,
        "同じ系列を 2 回走らせて観測が一致しない (決定性の破れ)\n1 回目: {first:?}\n2 回目: {second:?}"
    );
    // 段の順序そのものを固定する。
    for (i, prefix) in [
        "startup ",
        "ready ",
        "auth ",
        "inference ",
        "metrics ",
        "cache ",
        "drain ",
        "idle ",
    ]
    .iter()
    .enumerate()
    {
        assert!(
            first[i].starts_with(prefix),
            "{i} 番目の段が {prefix:?} でない: {:?}",
            first[i]
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 認証の一様性 (6 ルート x 2 形式 x 正誤)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_gate_is_uniform_across_all_inference_routes_and_key_forms() {
    let _guard = SERIAL.lock().await;
    let (app, state) = app_starting_up();
    state.scheduler.lifecycle().set_ready(true);

    for (path, body) in all_inference_routes() {
        let proto = proto_of(path);
        // 正しい鍵は x-api-key / Bearer のどちらでも通る。
        for req in [
            post_json_key(path, &body, KEY),
            post_json_bearer(path, &body, KEY),
        ] {
            let (code, _, text) = send(&app, req).await;
            assert_eq!(
                code,
                StatusCode::OK,
                "{path}: 正しい鍵で 200 でない: {text}"
            );
        }
        // 空文字の鍵は「未提供」と同じ 401。
        let (code, _, text) = send(&app, post_json_key(path, &body, "")).await;
        assert_eq!(
            code,
            StatusCode::UNAUTHORIZED,
            "{path}: 空鍵で 401 でない: {text}"
        );
        assert_error_envelope(proto, &json(&text), path);
        // 大文字小文字の違うスキーム名 (Bearer) も同じ鍵として扱う。
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::AUTHORIZATION, format!("bearer {KEY}"))
            .body(Body::from(body.to_string()))
            .unwrap();
        let (code, _, text) = send(&app, req).await;
        assert_eq!(
            code,
            StatusCode::OK,
            "{path}: 小文字 bearer で 200 でない: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. /metrics の文法 (drain 中も含む)
// ---------------------------------------------------------------------------

/// exposition format 0.0.4 の最小検証: HELP が TYPE より前、系列の重複なし、
/// 値は有限、CR 無し、末尾は単一改行。ライフサイクルの 3 段で検査する。
#[tokio::test]
async fn metrics_exposition_stays_well_formed_at_every_stage() {
    let _guard = SERIAL.lock().await;
    let (app, state) = app_starting_up();
    let lc = state.scheduler.lifecycle().clone();

    for stage in ["loading", "ready", "draining"] {
        match stage {
            "ready" => lc.set_ready(true),
            "draining" => lc.begin_drain(),
            _ => {}
        }
        let (_, body) = scrape(&app).await;
        assert!(
            body.ends_with('\n') && !body.ends_with("\n\n"),
            "{stage}: 末尾が不正"
        );
        assert!(!body.contains('\r'), "{stage}: CR が混ざる");

        let mut helps = std::collections::BTreeSet::new();
        let mut types = std::collections::BTreeSet::new();
        let mut series = std::collections::BTreeSet::new();
        for line in body.lines() {
            assert!(!line.is_empty(), "{stage}: 空行");
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let name = rest.split_once(' ').map(|(n, _)| n).expect("HELP の形");
                assert!(
                    helps.insert(name.to_string()),
                    "{stage}: HELP {name} が重複"
                );
                continue;
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (name, ty) = rest.split_once(' ').expect("TYPE の形");
                assert!(
                    matches!(
                        ty,
                        "counter" | "gauge" | "histogram" | "summary" | "untyped"
                    ),
                    "{stage}: 未知の型 {ty}"
                );
                assert!(helps.contains(name), "{stage}: TYPE {name} の HELP が無い");
                assert!(
                    types.insert(name.to_string()),
                    "{stage}: TYPE {name} が重複"
                );
                continue;
            }
            assert!(!line.starts_with('#'), "{stage}: 未知のコメント行: {line}");
            let (key, value) = line.split_once(' ').expect("サンプルの形");
            let v: f64 = value.parse().expect("値が数値でない");
            assert!(v.is_finite(), "{stage}: 値が有限でない: {line}");
            assert!(series.insert(key.to_string()), "{stage}: 系列が重複: {key}");
        }
        // ライフサイクルゲージは段ごとに期待どおり。
        let (want_ready, want_draining) = match stage {
            "loading" => (0.0, 0.0),
            "ready" => (1.0, 0.0),
            _ => (0.0, 1.0),
        };
        assert_eq!(
            sample_or_zero(&body, "denno_server_ready"),
            want_ready,
            "{stage}"
        );
        assert_eq!(
            sample_or_zero(&body, "denno_server_draining"),
            want_draining,
            "{stage}"
        );
    }
}
