//! task 2626: Ollama 全ルート (`/api/chat` / `/api/generate` / `/api/show` /
//! `/api/tags` / `/api/ps` / `/api/version`) の **エラー封筒マトリクス**。
//!
//! 既存テストが個別に見ている契約を、ここでは 1 枚の表として横断固定する:
//!
//! | クラス | 対象 | 封筒 |
//! |---|---|---|
//! | 401 認証失敗 | 6 ルート全部 | Ollama `{"error": string}` |
//! | 400 ボディ不正 (構文 / 型) | 3 POST ルート | Ollama |
//! | 400 意味検証 (messages / options / prompt / model) | chat, generate, show | Ollama |
//! | 404 未知モデル | chat, generate, show | Ollama |
//! | 405 メソッド不整合 | 6 ルート全部 | **OpenAI** (ルータ層。境界として固定) |
//! | 404 未知 `/api/*` | 6 ルート外 | **OpenAI** (同上) |
//! | 413 ボディ上限 | 3 POST ルート | **OpenAI** (ミドルウェア層。境界として固定) |
//! | 429 レート制限 | chat, generate のみ | Ollama + `Retry-After` |
//! | 503 drain 中 | chat, generate のみ | Ollama |
//! | 503 キュー満杯 | chat, generate のみ | Ollama + `Retry-After` |
//! | 500 engine 失敗 (非ストリーム) | chat, generate | Ollama |
//! | 200 + NDJSON 内 `{"error": ...}` (ストリーム中の engine 失敗) | chat, generate | Ollama |
//! | 504 ハンドラ期限 | chat, generate | Ollama |
//!
//! 認証・レート制限・ボディ上限・ルータ (404/405) はハンドラより外側の層なので、
//! Ollama 経路でも **OpenAI 封筒** になるものがある。これは実装の現状を
//! 「境界」として明示的に固定する (変えるなら別タスクで層ごと変える)。
//!
//! カナリア非反射: 資格情報の形をしたカナリアをヘッダ・クエリ・パス・JSON 値へ
//! 注入し、応答のヘッダ / 本文に現れないことを全クラスで確認する。反射が
//! 設計上あるのは 404 の model 名 (資格情報形だけ `<redacted>`) と
//! `x-request-id` (無害な ID のみ) の 2 か所で、その境界も同時に固定する。
//!
//! CPU のみ・決定論的。数値経路 / CUDA には触れない。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{
    AppState, CorsConfig, EngineInfo, Limits, RequestTimeouts, Scheduler, QUEUE_RETRY_AFTER_SECS,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const KEY: &str = "matrix-key-2626";
const BODY_LIMIT: usize = 64;

const JSON_CT: &[(&str, &str)] = &[("content-type", "application/json")];

/// 資格情報の形をしたカナリア (prefix + 10 文字以上 + 数字を含む)。
fn canary(scope: &str) -> String {
    format!("sk-2626-{scope}-9c4e7a1b2d3f")
}

// ---------------------------------------------------------------------------
// fixture

fn build_state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn build_state_with(model: Box<dyn Model>, max_queue: usize, limits: Limits) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), max_queue, limits);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router(build_state(None))
}

fn auth_app() -> Router {
    denno_server::router(build_state(Some(KEY)))
}

fn draining_app() -> Router {
    let state = build_state(None);
    state.scheduler.lifecycle().begin_drain();
    denno_server::router(state)
}

fn body_limited_app() -> Router {
    denno_server::router_with_body_limit(
        build_state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

/// burst = 1 のレート制限付きルータ (1 本目だけ通る)。
fn rate_limited_app() -> Router {
    denno_server::router_with_rate_limit(
        build_state(None),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
    )
}

fn timeout_app(model: Box<dyn Model>) -> Router {
    denno_server::router_with_request_timeouts(
        build_state_with(model, 8, Limits::default()),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
        RequestTimeouts {
            read_body: None,
            handler: Some(Duration::from_millis(30)),
        },
    )
}

// ---------------------------------------------------------------------------
// モデル (ゲート / 遅延 / 失敗)

/// `forward` をゲートが開くまでブロックする (キュー満杯を決定的に作る)。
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

/// 1 forward ごとに眠る (ハンドラ期限 504 用)。
struct DelayModel {
    delay: Duration,
}

impl Model for DelayModel {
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

/// forward が必ず失敗する (500 / ストリーム内 error 用)。
struct FailingModel;

impl Model for FailingModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, _tokens: &[u32], _cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("engine failure for matrix 2626")
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

// ---------------------------------------------------------------------------
// 送受信ヘルパ

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }

    fn content_type(&self) -> String {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    }

    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    }

    fn header_count(&self, name: &str) -> usize {
        self.headers.get_all(name).iter().count()
    }

    fn headers_text(&self) -> String {
        let mut out = String::new();
        for (name, value) in self.headers.iter() {
            out.push_str(name.as_str());
            out.push_str(": ");
            out.push_str(value.to_str().unwrap_or(""));
            out.push('\n');
        }
        out
    }

    fn error_message(&self) -> String {
        self.json()["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error キーが文字列でない: {:?}", self.body))
            .to_string()
    }
}

async fn send(app: &Router, method: &str, uri: &str, extra: &[(&str, &str)], body: &str) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in extra {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn post(app: &Router, uri: &str, body: &str) -> Resp {
    send(app, "POST", uri, JSON_CT, body).await
}

async fn post_value(app: &Router, uri: &str, body: &Value) -> Resp {
    post(app, uri, &body.to_string()).await
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], "").await
}

// ---------------------------------------------------------------------------
// 封筒の契約

/// Ollama のエラー封筒 `{"error": string}` の全契約。
fn assert_ollama_error(r: &Resp, status: StatusCode, what: &str) {
    assert_eq!(r.status, status, "{what}: status / body = {:?}", r.body);
    assert_eq!(r.content_type(), "application/json", "{what}: content-type");
    assert_eq!(
        r.body.lines().count(),
        1,
        "{what}: 本文が 1 行でない: {:?}",
        r.body
    );
    assert!(!r.body.ends_with('\n'), "{what}: 末尾に改行がある");
    assert_eq!(
        r.header_count("x-request-id"),
        1,
        "{what}: x-request-id の数"
    );
    assert_eq!(
        r.header("x-content-type-options").as_deref(),
        Some("nosniff"),
        "{what}: nosniff が無い"
    );
    let v = r.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{what}: 本文が object でない: {v}"));
    assert_eq!(obj.len(), 1, "{what}: 封筒が error 1 キーでない: {v}");
    let msg = obj
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{what}: error が文字列でない: {v}"));
    assert!(!msg.trim().is_empty(), "{what}: error が空: {v}");
    assert!(!msg.contains('\n'), "{what}: error が複数行: {v}");
}

/// ミドルウェア / ルータ層のエラー (OpenAI 封筒) を固定する。
fn assert_openai_error(r: &Resp, status: StatusCode, what: &str) -> Value {
    assert_eq!(r.status, status, "{what}: status / body = {:?}", r.body);
    assert_eq!(r.content_type(), "application/json", "{what}: content-type");
    assert_eq!(
        r.body.lines().count(),
        1,
        "{what}: 本文が 1 行でない: {:?}",
        r.body
    );
    assert_eq!(
        r.header_count("x-request-id"),
        1,
        "{what}: x-request-id の数"
    );
    let v = r.json();
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("{what}: error が object でない: {v}"));
    assert!(
        err.get("message")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "{what}: message が無い: {v}"
    );
    v
}

fn assert_no_canary(r: &Resp, canary: &str, what: &str) {
    assert!(
        !r.body.contains(canary),
        "{what}: 本文がカナリアを反射: {:?}",
        r.body
    );
    let hdrs = r.headers_text();
    assert!(
        !hdrs.contains(canary),
        "{what}: ヘッダがカナリアを反射: {hdrs}"
    );
}

// ---------------------------------------------------------------------------
// リクエスト本文

fn chat_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"num_predict": 2, "temperature": 0.0},
    })
}

fn generate_body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "prompt": "t0",
        "stream": stream,
        "options": {"num_predict": 2, "temperature": 0.0},
    })
}

fn show_body() -> Value {
    json!({"model": MODEL})
}

/// 全 6 ルートの (method, path, 正常本文)。
fn routes() -> Vec<(&'static str, &'static str, String)> {
    vec![
        ("GET", "/api/tags", String::new()),
        ("GET", "/api/ps", String::new()),
        ("GET", "/api/version", String::new()),
        ("POST", "/api/show", show_body().to_string()),
        ("POST", "/api/chat", chat_body(false).to_string()),
        ("POST", "/api/generate", generate_body(false).to_string()),
    ]
}

// ---------------------------------------------------------------------------
// 0. 正常系 (マトリクスの基準点)

#[tokio::test]
async fn success_baseline_all_six_routes() {
    let app = app();
    for (method, path, body) in routes() {
        let r = send(&app, method, path, JSON_CT, &body).await;
        assert_eq!(r.status, StatusCode::OK, "{method} {path}: {:?}", r.body);
        assert_eq!(
            r.content_type(),
            "application/json; charset=utf-8",
            "{method} {path}"
        );
        let v = r.json();
        assert!(
            v.get("error").is_none(),
            "{method} {path}: 成功本文に error: {v}"
        );
        assert_eq!(r.header_count("x-request-id"), 1, "{method} {path}");
    }
}

// ---------------------------------------------------------------------------
// 1. 401 認証失敗: 全 6 ルートが Ollama 封筒

#[tokio::test]
async fn unauthorized_401_matrix_all_six_routes() {
    let app = auth_app();
    let canary = canary("auth");

    for (method, path, body) in routes() {
        let variants: Vec<Vec<(&str, &str)>> = vec![
            vec![],
            vec![("x-api-key", "wrong-key-2626")],
            vec![(header::AUTHORIZATION.as_str(), canary.as_str())],
            vec![(header::AUTHORIZATION.as_str(), "Basic dXNlcjpwYXNz")],
        ];
        for extra in variants {
            let mut headers = JSON_CT.to_vec();
            headers.extend(extra.iter().copied());
            let r = send(&app, method, path, &headers, &body).await;
            let what = format!("{method} {path} / {extra:?}");
            assert_ollama_error(&r, StatusCode::UNAUTHORIZED, &what);
            assert_eq!(r.error_message(), "invalid x-api-key", "{what}");
            assert_eq!(r.header_count("www-authenticate"), 0, "{what}");
            assert_no_canary(&r, &canary, &what);
            assert!(!r.body.contains(KEY), "{what}: 正規キーが本文に漏れる");
            assert!(!r.body.contains("wrong-key-2626"), "{what}: 入力キーを反射");
        }
    }

    // 正しい資格情報は x-api-key / Bearer のどちらでも通る (全 6 ルート)。
    for (method, path, body) in routes() {
        for (name, value) in [
            ("x-api-key", KEY.to_string()),
            (header::AUTHORIZATION.as_str(), format!("Bearer {KEY}")),
        ] {
            let mut headers = JSON_CT.to_vec();
            headers.push((name, value.as_str()));
            let r = send(&app, method, path, &headers, &body).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{method} {path} / {name}: {:?}",
                r.body
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 400 ボディ不正 (構文 / 型): 3 POST ルート

#[tokio::test]
async fn malformed_and_mistyped_json_400_matrix() {
    let app = app();

    // (path, body, 伏せ字 <redacted> が残るか)
    let canary_chat = canary("chat-body");
    let canary_gen = canary("generate-body");
    let cases: Vec<(&str, String, bool)> = vec![
        // 型違い: serde が受け取った文字列を引用する → 引用部だけ伏せる。
        (
            "/api/chat",
            json!({"model": MODEL, "messages": canary_chat}).to_string(),
            true,
        ),
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [], "stream": canary_chat}).to_string(),
            true,
        ),
        (
            "/api/generate",
            json!({"model": MODEL, "prompt": "hi", "stream": canary_gen}).to_string(),
            true,
        ),
        // 構文エラー: 行・列は残し、入力値は引用しない。
        (
            "/api/chat",
            format!("{{\"model\": \"{MODEL}\", \"messages\": "),
            false,
        ),
        (
            "/api/generate",
            format!("{{\"model\": \"{MODEL}\", \"prompt\": "),
            false,
        ),
        // /api/show の型違いは値が文字列でないので引用されない (診断のみ残す)。
        ("/api/show", json!({"model": 42}).to_string(), false),
        ("/api/show", format!("{{\"model\": "), false),
    ];

    for (path, body, expect_redaction) in cases {
        let r = post(&app, path, &body).await;
        let what = format!("{path} / {body}");
        assert_ollama_error(&r, StatusCode::BAD_REQUEST, &what);
        let msg = r.error_message();
        assert!(
            msg.starts_with("invalid request body"),
            "{what}: 文言が変わった: {msg}"
        );
        assert!(msg.contains("line 1 column"), "{what}: 位置が無い: {msg}");
        if expect_redaction {
            assert!(msg.contains("<redacted>"), "{what}: 伏せ字が無い: {msg}");
        }
        assert!(!r.body.contains(&canary_chat), "{what}: 値を反射: {msg}");
        assert!(!r.body.contains(&canary_gen), "{what}: 値を反射: {msg}");
    }
}

// ---------------------------------------------------------------------------
// 3. 400 意味検証: chat / generate / show

#[tokio::test]
async fn semantic_400_matrix() {
    let app = app();
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "/api/chat",
            json!({"model": MODEL, "messages": []}),
            "messages: at least one message is required",
        ),
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [{"role": "system", "content": "s"}]}),
            "at least one user or assistant message",
        ),
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [{"role": "tool", "content": "t"}]}),
            "unsupported role",
        ),
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "t"}],
                   "options": {"stop": 3}}),
            "options.stop: expected a string or an array of strings",
        ),
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "t"}],
                   "options": {"stop": ["ok", 1]}}),
            "array elements must be strings",
        ),
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "t"}],
                   "options": {"temperature": 1e40}}),
            "options.temperature: must be a finite number",
        ),
        (
            "/api/generate",
            json!({"model": MODEL, "prompt": ""}),
            "prompt: must be a non-empty string",
        ),
        (
            "/api/generate",
            json!({"model": MODEL}),
            "prompt: must be a non-empty string",
        ),
        (
            "/api/generate",
            json!({"model": MODEL, "prompt": "t", "options": {"stop": {"a": 1}}}),
            "options.stop: expected a string or an array of strings",
        ),
        (
            "/api/generate",
            json!({"model": MODEL, "prompt": "t", "options": {"top_p": 1e40}}),
            "options.top_p: must be a finite number",
        ),
        ("/api/show", json!({}), "model: required"),
        ("/api/show", json!({"name": "   "}), "model: required"),
    ];

    for (path, body, fragment) in cases {
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / {body}");
        assert_ollama_error(&r, StatusCode::BAD_REQUEST, &what);
        let msg = r.error_message();
        assert!(
            msg.contains(fragment),
            "{what}: 文言に {fragment:?} が無い: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 404 未知モデル: chat / generate / show (資格情報形は伏せる)

#[tokio::test]
async fn unknown_model_404_matrix_redacts_credential_shaped_name() {
    let app = app();
    let secret = canary("model");

    let cases: Vec<(&str, Value)> = vec![
        (
            "/api/chat",
            json!({"model": secret, "messages": [{"role": "user", "content": "t"}]}),
        ),
        ("/api/generate", json!({"model": secret, "prompt": "t"})),
        ("/api/show", json!({"model": secret})),
    ];
    for (path, body) in cases {
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / unknown model");
        assert_ollama_error(&r, StatusCode::NOT_FOUND, &what);
        let msg = r.error_message();
        assert!(msg.contains("not found"), "{what}: {msg}");
        assert!(msg.contains("try pulling it first"), "{what}: {msg}");
        assert!(msg.contains("<redacted>"), "{what}: 伏せ字が無い: {msg}");
        assert_no_canary(&r, &secret, &what);
    }

    // 資格情報の形でない未知モデルは診断のためそのまま反映する (意図した反射)。
    let r = post(
        &app,
        "/api/show",
        &json!({"model": "no-such-model-2626"}).to_string(),
    )
    .await;
    assert_ollama_error(&r, StatusCode::NOT_FOUND, "show / plain unknown model");
    assert!(
        r.error_message().contains("no-such-model-2626"),
        "診断用のモデル名が消えた: {}",
        r.error_message()
    );
}

// ---------------------------------------------------------------------------
// 5. ルータ層の 404 / 405 は OpenAI 封筒 (境界)

#[tokio::test]
async fn router_level_404_and_405_use_openai_envelope() {
    let app = app();
    let canary = canary("path");

    // 未知 `/api/*` はプロトコルに関係なく OpenAI 404 (`unknown_route`)。
    for (method, path) in [
        ("GET", "/api/nope"),
        ("POST", "/api/nope"),
        ("GET", "/api/tags/"),
        ("GET", "/api/version/"),
    ] {
        let r = send(&app, method, path, &[], "").await;
        let what = format!("{method} {path}");
        let v = assert_openai_error(&r, StatusCode::NOT_FOUND, &what);
        assert_eq!(v["error"]["code"], "unknown_route", "{what}: {v}");
        assert_eq!(v["error"]["param"], Value::Null, "{what}: {v}");
    }

    // 既知ルートへの未対応メソッドは 405 (`method_not_allowed`)。これも OpenAI 封筒。
    for (method, path) in [
        ("POST", "/api/tags"),
        ("DELETE", "/api/ps"),
        ("POST", "/api/version"),
        ("GET", "/api/show"),
        ("GET", "/api/chat"),
        ("GET", "/api/generate"),
    ] {
        let r = send(&app, method, path, &[], "").await;
        let what = format!("{method} {path}");
        let v = assert_openai_error(&r, StatusCode::METHOD_NOT_ALLOWED, &what);
        assert_eq!(v["error"]["code"], "method_not_allowed", "{what}: {v}");
        // Ollama 封筒 (error が文字列) ではないことを明示する。
        assert!(
            v["error"].is_object(),
            "{what}: Ollama 封筒になっている: {v}"
        );
    }

    // パス / クエリのカナリアはルータ層の本文へ漏れない。
    let r = get(&app, &format!("/api/{canary}?token={canary}")).await;
    assert_openai_error(&r, StatusCode::NOT_FOUND, "canary path");
    assert_no_canary(&r, &canary, "canary path");
}

// ---------------------------------------------------------------------------
// 6. 503 drain 中: chat / generate だけ拒否

#[tokio::test]
async fn drain_503_matrix_only_inference_routes_are_rejected() {
    let app = draining_app();
    let secret = canary("drain");

    for (path, body) in [
        (
            "/api/chat",
            json!({"model": MODEL, "messages": [{"role": "user", "content": secret}]}),
        ),
        ("/api/generate", json!({"model": MODEL, "prompt": secret})),
    ] {
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / draining");
        assert_ollama_error(&r, StatusCode::SERVICE_UNAVAILABLE, &what);
        let msg = r.error_message();
        assert!(msg.contains("draining"), "{what}: {msg}");
        assert_eq!(
            r.header("retry-after"),
            None,
            "{what}: drain に Retry-After が付く"
        );
        assert_no_canary(&r, &secret, &what);
    }

    // 照会系は drain を見ない (停止中でも読める)。
    for (method, path, body) in routes() {
        if method == "GET" || path == "/api/show" {
            let r = send(&app, method, path, JSON_CT, &body).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{method} {path} / draining: {:?}",
                r.body
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 7. 429 レート制限: chat / generate のみ Ollama 封筒 + Retry-After

#[tokio::test]
async fn rate_limit_429_matrix_is_ollama_enveloped() {
    for path in ["/api/chat", "/api/generate"] {
        let app = rate_limited_app();
        let body = if path == "/api/chat" {
            chat_body(false)
        } else {
            generate_body(false)
        };

        let first = post_value(&app, path, &body).await;
        assert_eq!(
            first.status,
            StatusCode::OK,
            "{path}: 1 本目が通らない: {:?}",
            first.body
        );

        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / rate limited");
        assert_ollama_error(&r, StatusCode::TOO_MANY_REQUESTS, &what);
        let msg = r.error_message();
        assert!(msg.contains("Rate limit exceeded"), "{what}: {msg}");
        assert!(
            msg.contains("DENNO_RATE_LIMIT_RPM"),
            "{what}: 設定名が無い: {msg}"
        );
        let retry = r
            .header("retry-after")
            .unwrap_or_else(|| panic!("{what}: Retry-After が無い"))
            .parse::<u64>()
            .unwrap_or_else(|_| panic!("{what}: Retry-After が秒数でない"));
        assert!(retry >= 1, "{what}: Retry-After = {retry}");
        // Ollama 封筒は code / type を持たない (OpenAI の 4 キー形にしない)。
        let v = r.json();
        assert_eq!(v.as_object().map(|o| o.len()), Some(1), "{what}: {v}");

        // GET 照会と /api/show はレート制限の対象外 (バケットを消費しない)。
        let tags = get(&app, "/api/tags").await;
        assert_eq!(tags.status, StatusCode::OK, "{what}: GET が 429 になった");
        let show1 = post_value(&app, "/api/show", &show_body()).await;
        let show2 = post_value(&app, "/api/show", &show_body()).await;
        assert_eq!(show1.status, StatusCode::OK, "{what}: show が 429");
        assert_eq!(
            show2.status,
            StatusCode::OK,
            "{what}: show がバケットを消費した"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. 413 ボディ上限はミドルウェア層の OpenAI 封筒 (境界)

#[tokio::test]
async fn body_limit_413_uses_openai_envelope() {
    let app = body_limited_app();
    let secret = canary("body");

    for path in ["/api/chat", "/api/generate", "/api/show"] {
        // Content-Length が上限を超えるので読み込み前に 413 になる。
        let body = json!({"model": MODEL, "pad": format!("{secret}{}", "x".repeat(200))});
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / oversized");
        let v = assert_openai_error(&r, StatusCode::PAYLOAD_TOO_LARGE, &what);
        assert_eq!(v["error"]["type"], "invalid_request_error", "{what}: {v}");
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(msg.contains("request body too large"), "{what}: {msg}");
        assert!(
            msg.contains(&format!("{BODY_LIMIT} bytes")),
            "{what}: 上限値が無い: {msg}"
        );
        assert_no_canary(&r, &secret, &what);
    }
}

// ---------------------------------------------------------------------------
// 9. 503 キュー満杯: chat / generate は Ollama 封筒 + Retry-After

fn spawn_post(
    app: Router,
    path: &'static str,
    body: String,
) -> tokio::task::JoinHandle<StatusCode> {
    tokio::spawn(async move {
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = tokio::time::timeout(Duration::from_secs(10), app.oneshot(req))
            .await
            .expect("10s 以内に応答が返らない")
            .unwrap();
        let status = resp.status();
        let _ = resp.into_body().collect().await.unwrap();
        status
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_full_503_matrix_chat_and_generate() {
    let secret = canary("queue");

    for path in ["/api/chat", "/api/generate"] {
        let gate = Arc::new(Gate::default());
        let state = build_state_with(
            Box::new(GateModel { gate: gate.clone() }),
            1,
            Limits::default(),
        );
        let app = denno_server::router(state.clone());

        let body = if path == "/api/chat" {
            json!({"model": MODEL, "stream": false,
                   "messages": [{"role": "user", "content": secret}],
                   "options": {"num_predict": 2}})
        } else {
            json!({"model": MODEL, "stream": false, "prompt": secret,
                   "options": {"num_predict": 2}})
        }
        .to_string();

        // 1 本目を実行中にし、2 本目でキュー (上限 1) を埋める。
        let first = spawn_post(app.clone(), path, body.clone());
        assert!(
            wait_entered(&gate).await,
            "{path}: ワーカーが forward に入らない"
        );
        let second = spawn_post(app.clone(), path, body.clone());
        assert!(wait_pending(&state, 1).await, "{path}: キューが埋まらない");

        // 3 本目だけが 503。
        let r = post(&app, path, &body).await;
        let what = format!("{path} / queue full");
        assert_ollama_error(&r, StatusCode::SERVICE_UNAVAILABLE, &what);
        let msg = r.error_message();
        assert!(msg.contains("queue is full"), "{what}: {msg}");
        assert!(msg.contains("max_queue = 1"), "{what}: {msg}");
        assert_eq!(
            r.header("retry-after").as_deref(),
            Some(QUEUE_RETRY_AFTER_SECS.to_string().as_str()),
            "{what}: Retry-After"
        );
        assert_no_canary(&r, &secret, &what);

        // ゲートを開くと受理済みの 2 本は 200 で完了する。
        gate.release();
        assert_eq!(first.await.unwrap(), StatusCode::OK, "{path}: 1 本目");
        assert_eq!(second.await.unwrap(), StatusCode::OK, "{path}: 2 本目");
    }
}

// ---------------------------------------------------------------------------
// 10. 500 (非ストリーム) と 200 + NDJSON error (ストリーム中)

#[tokio::test]
async fn engine_failure_500_non_stream_and_ndjson_error_stream() {
    let secret = canary("engine");
    let state = build_state_with(Box::new(FailingModel), 8, Limits::default());
    let app = denno_server::router(state);

    for path in ["/api/chat", "/api/generate"] {
        // 非ストリーム: 500 + Ollama 封筒。
        let mut body = if path == "/api/chat" {
            chat_body(false)
        } else {
            generate_body(false)
        };
        body["messages"] = json!([{"role": "user", "content": secret}]);
        body["prompt"] = json!(secret);
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / engine failure (non-stream)");
        assert_ollama_error(&r, StatusCode::INTERNAL_SERVER_ERROR, &what);
        assert_no_canary(&r, &secret, &what);

        // ストリーム: HTTP は 200 のまま、最終行が `{"error": ...}`。
        let mut body = if path == "/api/chat" {
            chat_body(true)
        } else {
            generate_body(true)
        };
        body["messages"] = json!([{"role": "user", "content": secret}]);
        body["prompt"] = json!(secret);
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / engine failure (stream)");
        assert_eq!(r.status, StatusCode::OK, "{what}: {:?}", r.body);
        assert_eq!(r.content_type(), "application/x-ndjson", "{what}");
        let last = r
            .body
            .lines()
            .filter(|l| !l.trim().is_empty())
            .last()
            .unwrap_or_else(|| panic!("{what}: 本文が空"));
        let v: Value = serde_json::from_str(last)
            .unwrap_or_else(|e| panic!("{what}: 最終行が JSON でない ({e}): {last}"));
        assert!(
            v["error"].as_str().is_some_and(|s| !s.is_empty()),
            "{what}: 最終行が error でない: {v}"
        );
        assert_no_canary(&r, &secret, &what);
    }
}

// ---------------------------------------------------------------------------
// 11. 504 ハンドラ期限: chat / generate は Ollama 封筒

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn handler_timeout_504_matrix_is_ollama_enveloped() {
    let secret = canary("timeout");

    for path in ["/api/chat", "/api/generate"] {
        let app = timeout_app(Box::new(DelayModel {
            delay: Duration::from_millis(300),
        }));
        let body = if path == "/api/chat" {
            json!({"model": MODEL, "stream": false,
                   "messages": [{"role": "user", "content": secret}],
                   "options": {"num_predict": 2}})
        } else {
            json!({"model": MODEL, "stream": false, "prompt": secret,
                   "options": {"num_predict": 2}})
        };
        let r = post_value(&app, path, &body).await;
        let what = format!("{path} / handler timeout");
        assert_ollama_error(&r, StatusCode::GATEWAY_TIMEOUT, &what);
        let msg = r.error_message();
        assert!(msg.contains("gateway timeout"), "{what}: {msg}");
        assert_no_canary(&r, &secret, &what);
    }
}

// ---------------------------------------------------------------------------
// 12. GET 照会系のカナリア非反射と x-request-id の境界

#[tokio::test]
async fn get_routes_do_not_reflect_query_or_request_id_canaries() {
    let app = app();
    let secret = canary("query");
    let plain = "trace-2626-plain";

    for path in ["/api/tags", "/api/ps", "/api/version"] {
        let r = get(
            &app,
            &format!("{path}?api_key={secret}&token={secret}&model={secret}&q={plain}"),
        )
        .await;
        assert_eq!(r.status, StatusCode::OK, "{path}: {:?}", r.body);
        assert_no_canary(&r, &secret, path);
        assert!(
            !r.body.contains(plain),
            "{path}: クエリ値を反射: {:?}",
            r.body
        );
    }

    // 資格情報形の x-request-id は echo しない (新しい req- ID を振る)。
    let r = send(
        &app,
        "GET",
        "/api/version",
        &[("x-request-id", secret.as_str())],
        "",
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_no_canary(&r, &secret, "credential-shaped x-request-id");
    let id = r.header("x-request-id").expect("x-request-id が無い");
    assert!(id.starts_with("req-"), "新しい ID でない: {id}");

    // 無害な x-request-id は相関用に echo する (意図した反射)。
    let r = send(&app, "GET", "/api/version", &[("x-request-id", plain)], "").await;
    assert_eq!(r.header("x-request-id").as_deref(), Some(plain));
}

// ---------------------------------------------------------------------------
// 13. 封筒の一様性: クラスが違っても Ollama 封筒は同じ形

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ollama_error_envelopes_are_uniform_across_classes() {
    let secret = canary("uniform");
    let mut samples: Vec<(String, Resp)> = Vec::new();

    // 400
    samples.push((
        "400".to_string(),
        post(&app(), "/api/chat", "{\"messages\": 1}").await,
    ));
    // 401
    samples.push(("401".to_string(), get(&auth_app(), "/api/tags").await));
    // 404
    samples.push((
        "404".to_string(),
        post(
            &app(),
            "/api/show",
            &json!({"model": "missing-2626"}).to_string(),
        )
        .await,
    ));
    // 429
    let limited = rate_limited_app();
    let _ = post(&limited, "/api/generate", &generate_body(false).to_string()).await;
    samples.push((
        "429".to_string(),
        post(&limited, "/api/generate", &generate_body(false).to_string()).await,
    ));
    // 503 (drain)
    samples.push((
        "503".to_string(),
        post(&draining_app(), "/api/chat", &chat_body(false).to_string()).await,
    ));
    // 500 (engine 失敗)
    let failing = denno_server::router(build_state_with(
        Box::new(FailingModel),
        8,
        Limits::default(),
    ));
    samples.push((
        "500".to_string(),
        post(&failing, "/api/chat", &chat_body(false).to_string()).await,
    ));
    // 504 (ハンドラ期限)
    let slow = timeout_app(Box::new(DelayModel {
        delay: Duration::from_millis(300),
    }));
    samples.push((
        "504".to_string(),
        post(&slow, "/api/generate", &generate_body(false).to_string()).await,
    ));

    let expected = [
        ("400", StatusCode::BAD_REQUEST),
        ("401", StatusCode::UNAUTHORIZED),
        ("404", StatusCode::NOT_FOUND),
        ("429", StatusCode::TOO_MANY_REQUESTS),
        ("503", StatusCode::SERVICE_UNAVAILABLE),
        ("500", StatusCode::INTERNAL_SERVER_ERROR),
        ("504", StatusCode::GATEWAY_TIMEOUT),
    ];
    assert_eq!(samples.len(), expected.len());
    for ((label, r), (want_label, want_status)) in samples.iter().zip(expected) {
        assert_eq!(label, want_label);
        assert_ollama_error(r, want_status, label);
        assert_no_canary(r, &secret, label);
        // 全クラスでヘッダ衛生も同じ。
        assert_eq!(r.header_count("x-request-id"), 1, "{label}");
        assert_eq!(
            r.header("x-content-type-options").as_deref(),
            Some("nosniff"),
            "{label}"
        );
    }
}
