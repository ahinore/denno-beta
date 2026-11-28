//! task 2661: `docs/openapi.yaml` と denno-server の「ステータス・ヘッダ・
//! エラー封筒」のエンドツーエンド監査。
//!
//! 既存テストとの役割の違い:
//!
//! - `openapi_contract.rs` (893/1026) はパス/メソッドと代表ステータス。
//! - `openapi_routes_1636.rs` (1636) は全ルートを 1 回ずつ叩く。
//! - `openapi_schema_audit_2431.rs` (2431) はステータスごとの `required` と型。
//! - このファイルは **ヘッダ契約** を主眼にする。仕様はヘッダを operation ごとに
//!   書かず `info.description` の cross-cutting 節にまとめているので、
//!   仕様の文面と実応答の両方を突き合わせる:
//!
//!   1. 6 つの推論 operation のステータス集合を固定表と両方向で突き合わせる
//!      (仕様の追随漏れと、実装に無い記載の両方を落とす)。
//!   2. トークンバケット拒否の 429 が、仕様が宣言する 429 コンポーネントの
//!      スキーマ (プロトコル別封筒) を満たし、`Retry-After` を持つこと。
//!   3. キュー満杯 503 は `Retry-After: 1` を持ち、drain 503 は持たないこと
//!      (仕様の記述どおり)。
//!   4. `cache-control: no-store` が、仕様が挙げるパス集合 (推論 6 本 /
//!      `/metrics` / prefix cache 管理 2 本) の全応答に付き、それ以外の
//!      ルートには付かないこと。
//!   5. 期限層 (既定 off) の 408 / 504 がプロトコル別封筒で返ること。
//!   6. 仕様内の `$ref` がすべて解決し、各 response コンポーネントが
//!      スキーマを持つこと (仕様の静的な壊れ検出)。
//!
//! YAML ライブラリは使わない (依存を増やさない)。行ベースのパーサは
//! `openapi_schema_audit_2431.rs` と同じ方針で、このファイル内に閉じている。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::ratelimit::{Decision, RateLimitConfig, RateLimiter};
use denno_server::{
    AppState, CorsConfig, EngineInfo, Limits, RequestTimeouts, Scheduler, QUEUE_RETRY_AFTER_SECS,
};
use http_body_util::BodyExt;
use serde_json::Value;
use tokio_stream::StreamExt;
use tower::ServiceExt;

/// 仕様書 (テストファイルからの相対)。
const SPEC: &str = include_str!("../../../docs/openapi.yaml");

const BODY_LIMIT: usize = 64 * 1024;

type Op = (String, String);

fn op(method: &str, path: &str) -> Op {
    (method.to_string(), path.to_string())
}

// ---------------------------------------------------------------------------
// 仕様書パーサ (行ベース)
// ---------------------------------------------------------------------------

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

fn scalar(s: &str) -> String {
    s.trim().trim_matches('\'').trim_matches('"').to_string()
}

/// 1 operation 分。`statuses` は status → response コンポーネント名
/// (インライン schema なら空文字)。
#[derive(Debug, Default, Clone)]
struct OpSpec {
    imp: Option<String>,
    statuses: BTreeMap<u16, String>,
}

fn is_method(t: &str) -> bool {
    matches!(t, "get:" | "post:" | "delete:" | "put:" | "patch:")
}

fn parse_paths() -> BTreeMap<Op, OpSpec> {
    let mut out: BTreeMap<Op, OpSpec> = BTreeMap::new();
    let mut in_paths = false;
    let mut cur_path: Option<String> = None;
    let mut cur_op: Option<Op> = None;
    let mut cur_status: Option<u16> = None;

    for line in SPEC.lines() {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let ind = indent_of(line);
        if ind == 0 {
            in_paths = t == "paths:";
            cur_path = None;
            cur_op = None;
            cur_status = None;
            continue;
        }
        if !in_paths {
            continue;
        }
        if ind == 2 && t.starts_with('/') && t.ends_with(':') {
            cur_path = Some(t.trim_end_matches(':').to_string());
            cur_op = None;
            cur_status = None;
        } else if ind == 4 && is_method(t) {
            let path = cur_path.clone().expect("method の前に path が無い");
            let key = op(&t.trim_end_matches(':').to_uppercase(), &path);
            out.entry(key.clone()).or_default();
            cur_op = Some(key);
            cur_status = None;
        } else if ind == 6 && t.starts_with("x-denno-impl:") {
            let name = scalar(t.trim_start_matches("x-denno-impl:"));
            if let Some(k) = &cur_op {
                out.get_mut(k).unwrap().imp = Some(name);
            }
        } else if ind == 8 && t.starts_with('\'') && t.ends_with(':') {
            let code: u16 = scalar(t.trim_end_matches(':'))
                .parse()
                .expect("status が数値でない");
            if let (Some(k), Some(_)) = (&cur_op, &cur_path) {
                out.get_mut(k).unwrap().statuses.insert(code, String::new());
                cur_status = Some(code);
            }
        } else if ind > 8 {
            if let (Some(k), Some(code)) = (&cur_op, cur_status) {
                if let Some(rest) = t.strip_prefix("$ref: '#/components/responses/") {
                    let name = rest.trim_end_matches('\'').to_string();
                    out.get_mut(k).unwrap().statuses.insert(code, name);
                }
            }
        }
    }
    out
}

/// `components:` 配下の `section:` から「4 スペース字下げのエントリ名 → 本文行」。
fn parse_components(section: &str) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut in_components = false;
    let mut in_section = false;
    let mut cur: Option<String> = None;

    for line in SPEC.lines() {
        let t = line.trim_start();
        if t.is_empty() {
            continue;
        }
        let ind = indent_of(line);
        if ind == 0 {
            in_components = t == "components:";
            in_section = false;
            cur = None;
            continue;
        }
        if !in_components {
            continue;
        }
        if ind == 2 && t.ends_with(':') {
            in_section = t.trim_end_matches(':') == section;
            cur = None;
            continue;
        }
        if !in_section {
            continue;
        }
        if ind == 4 && t.ends_with(':') {
            let name = t.trim_end_matches(':').to_string();
            out.entry(name.clone()).or_default();
            cur = Some(name);
        } else if ind > 4 {
            if let Some(c) = &cur {
                out.get_mut(c).unwrap().push(line.to_string());
            }
        }
    }
    out
}

/// response コンポーネント → 参照する schema 名。
fn response_schemas() -> BTreeMap<String, String> {
    parse_components("responses")
        .into_iter()
        .map(|(name, body)| {
            let schema = body
                .iter()
                .find_map(|l| {
                    let t = l.trim();
                    t.strip_prefix("$ref: '#/components/schemas/")
                        .map(|r| r.trim_end_matches('\'').to_string())
                })
                .unwrap_or_default();
            (name, schema)
        })
        .collect()
}

fn engine_ops(spec: &BTreeMap<Op, OpSpec>) -> Vec<Op> {
    spec.iter()
        .filter(|(_, s)| s.imp.as_deref() == Some("engine"))
        .map(|(k, _)| k.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// プロトコル別のエラー封筒 (仕様の required を固定表として持つ)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

impl Proto {
    fn schema(self) -> &'static str {
        match self {
            Proto::Anthropic => "AnthropicError",
            Proto::OpenAi => "OpenAIError",
            Proto::Ollama => "OllamaError",
        }
    }
}

fn proto_of(path: &str) -> Proto {
    if path.starts_with("/api/") {
        Proto::Ollama
    } else if path.starts_with("/v1/messages") {
        Proto::Anthropic
    } else {
        Proto::OpenAi
    }
}

/// 仕様のスキーマブロックが、このテストが前提にしている `required` と
/// `enum` を実際に宣言しているか (仕様側が変わったら落とす)。
fn assert_schema_contract(name: &str) {
    let schemas = parse_components("schemas");
    let body = schemas
        .get(name)
        .unwrap_or_else(|| panic!("仕様に schemas.{name} が無い"))
        .join("\n");
    let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
    match name {
        "AnthropicError" => {
            assert!(
                flat.contains("required: [type, error]"),
                "AnthropicError の外枠 required が変わった"
            );
            assert!(
                flat.contains("required: [type, message]"),
                "AnthropicError.error の required が変わった"
            );
            assert!(
                flat.contains("rate_limit_error"),
                "AnthropicError.error.type の enum に rate_limit_error が無い"
            );
        }
        "OpenAIError" => {
            assert!(
                flat.contains("required: [error]"),
                "OpenAIError の required が変わった"
            );
            assert!(
                flat.contains("required: [message, type]"),
                "OpenAIError.error の required が変わった"
            );
        }
        "OllamaError" => {
            assert!(
                flat.contains("required: [error]"),
                "OllamaError の required が変わった"
            );
        }
        other => panic!("未知のスキーマ {other}"),
    }
}

/// 仕様の `required` どおりに封筒が組めているか。
fn check_envelope(label: &str, proto: Proto, value: &Value) -> Vec<String> {
    let mut errs = Vec::new();
    let obj = match value.as_object() {
        Some(o) => o,
        None => {
            return vec![format!("{label}: 本文が JSON オブジェクトでない: {value}")];
        }
    };
    match proto {
        Proto::Anthropic => {
            if obj.get("type").and_then(Value::as_str) != Some("error") {
                errs.push(format!(
                    "{label}: Anthropic 外枠 type が error でない: {value}"
                ));
            }
            let err = match obj.get("error").and_then(Value::as_object) {
                Some(e) => e,
                None => {
                    errs.push(format!(
                        "{label}: Anthropic error が object でない: {value}"
                    ));
                    return errs;
                }
            };
            let ty = err.get("type").and_then(Value::as_str).unwrap_or("");
            if ty.is_empty() {
                errs.push(format!("{label}: Anthropic error.type が無い: {value}"));
            }
            let allowed = [
                "invalid_request_error",
                "authentication_error",
                "not_found_error",
                "overloaded_error",
                "rate_limit_error",
                "api_error",
            ];
            if !ty.is_empty() && !allowed.contains(&ty) {
                errs.push(format!(
                    "{label}: Anthropic error.type={ty} は仕様の enum に無い"
                ));
            }
            if err.get("message").and_then(Value::as_str).is_none() {
                errs.push(format!("{label}: Anthropic error.message が無い: {value}"));
            }
        }
        Proto::OpenAi => {
            let err = match obj.get("error").and_then(Value::as_object) {
                Some(e) => e,
                None => {
                    errs.push(format!("{label}: OpenAI error が object でない: {value}"));
                    return errs;
                }
            };
            if err.get("message").and_then(Value::as_str).is_none() {
                errs.push(format!("{label}: OpenAI error.message が無い: {value}"));
            }
            if err.get("type").and_then(Value::as_str).is_none() {
                errs.push(format!("{label}: OpenAI error.type が無い: {value}"));
            }
            for key in ["param", "code"] {
                if !err.contains_key(key) {
                    errs.push(format!("{label}: OpenAI error.{key} が無い: {value}"));
                }
            }
        }
        Proto::Ollama => {
            if obj.get("error").and_then(Value::as_str).is_none() {
                errs.push(format!("{label}: Ollama error が文字列でない: {value}"));
            }
        }
    }
    errs
}

// ---------------------------------------------------------------------------
// フィクスチャ
// ---------------------------------------------------------------------------

struct SlowModel {
    delay: Duration,
}

impl Model for SlowModel {
    fn context(&self) -> usize {
        4096
    }
    fn eos_ids(&self) -> &[u32] {
        &[]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(self.delay);
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        Ok(logits)
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

fn state_with(model: Box<dyn Model>, limits: Limits) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), 1, limits);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-3B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn plain_state() -> Arc<AppState> {
    state_with(Box::new(DummyModel), Limits::default())
}

fn app(state: Arc<AppState>) -> Router {
    denno_server::router(state)
}

/// トークンバケットを空にしたルータ (429)。
fn rate_limited_app() -> Router {
    let limiter = RateLimiter::from_config(RateLimitConfig::new(1, Some(1)));
    assert!(
        matches!(limiter.check("/v1/messages"), Decision::Allow),
        "1 トークン目は通るはず"
    );
    denno_server::router_with_body_limit(plain_state(), CorsConfig::default(), limiter, BODY_LIMIT)
}

fn timeouts_app(
    read_body: Option<Duration>,
    handler: Option<Duration>,
    model: Box<dyn Model>,
) -> Router {
    denno_server::router_with_request_timeouts(
        state_with(model, Limits::default()),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
        RequestTimeouts { read_body, handler },
    )
}

/// キューを決定的に満杯にする (in_flight 1 + pending 1)。
struct QueueFixture {
    app: Router,
    _state: Arc<AppState>,
    _guards: Vec<tokio::sync::oneshot::Receiver<anyhow::Result<denno_engine::ChatOutput>>>,
}

fn queue_full_fixture() -> QueueFixture {
    use denno_engine::GenParams;
    let limits = Limits {
        request: Duration::from_secs(5),
        ..Limits::default()
    };
    let state = state_with(
        Box::new(SlowModel {
            delay: Duration::from_millis(5),
        }),
        limits,
    );
    let app = app(state.clone());
    let g1 = state
        .scheduler
        .submit_completion("t0".to_string(), GenParams::default())
        .expect("1 本目は受付できる");
    for _ in 0..2000 {
        if state.scheduler.in_flight() == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let g2 = state
        .scheduler
        .submit_completion("t0".to_string(), GenParams::default())
        .expect("2 本目はキューに入る");
    for _ in 0..2000 {
        if state.scheduler.pending() == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        state.scheduler.in_flight(),
        1,
        "worker が 1 本目を実行していない"
    );
    assert_eq!(state.scheduler.pending(), 1, "キューが埋まっていない");
    QueueFixture {
        app,
        _state: state,
        _guards: vec![g1, g2],
    }
}

// ---------------------------------------------------------------------------
// リクエスト
// ---------------------------------------------------------------------------

const MSG: &str = r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.0,"stream":false}"#;
const COUNT: &str = r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}]}"#;
const COMPLETION: &str =
    r#"{"model":"denno-test","prompt":"hi","max_tokens":2,"temperature":0.0,"stream":false}"#;
const OLLAMA_CHAT: &str = r#"{"model":"denno-test","stream":false,"messages":[{"role":"user","content":"hi"}],"options":{"num_predict":2,"temperature":0.0}}"#;
const OLLAMA_GEN: &str = r#"{"model":"denno-test","stream":false,"prompt":"hi","options":{"num_predict":2,"temperature":0.0}}"#;

/// 6 つの推論 operation と、その最小の有効ボディ。
fn inference_ops() -> Vec<(&'static str, &'static str)> {
    vec![
        ("/v1/messages", MSG),
        ("/v1/messages/count_tokens", COUNT),
        ("/v1/chat/completions", MSG),
        ("/v1/completions", COMPLETION),
        ("/api/chat", OLLAMA_CHAT),
        ("/api/generate", OLLAMA_GEN),
    ]
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn content_type(&self) -> String {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase()
    }
    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    }
    fn json(&self, label: &str) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("{label}: 本文が JSON でない ({e}): {}", self.text()))
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.expect("ルータが応答しない");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .expect("本文が読めない")
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

fn post(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.as_bytes().to_vec()))
        .unwrap()
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

/// `delay` 待ってからボディを 1 回だけ流す (408 用)。
fn slow_body(delay: Duration, body: &'static str) -> Body {
    let stream = tokio_stream::iter(vec![body.as_bytes().to_vec()]).then(move |chunk| async move {
        tokio::time::sleep(delay).await;
        Ok::<_, std::io::Error>(chunk)
    });
    Body::from_stream(stream)
}

// ---------------------------------------------------------------------------
// 1. ステータス集合 (6 つの推論 operation)
// ---------------------------------------------------------------------------

const PINNED: &[(&str, &[u16])] = &[
    (
        "/v1/messages",
        &[200, 400, 401, 404, 405, 413, 429, 500, 503],
    ),
    (
        "/v1/messages/count_tokens",
        &[200, 400, 401, 404, 405, 413, 429, 503],
    ),
    (
        "/v1/chat/completions",
        &[200, 400, 401, 404, 405, 413, 429, 500, 503],
    ),
    (
        "/v1/completions",
        &[200, 400, 401, 404, 405, 413, 429, 500, 503],
    ),
    ("/api/chat", &[200, 400, 401, 404, 405, 413, 429, 503]),
    ("/api/generate", &[200, 400, 401, 404, 405, 413, 429, 503]),
];

#[test]
fn inference_operations_declare_the_pinned_status_set() {
    let spec = parse_paths();
    let mut errs = Vec::new();
    for (path, want) in PINNED {
        let key = op("POST", path);
        let got: BTreeSet<u16> = match spec.get(&key) {
            Some(s) => s.statuses.keys().copied().collect(),
            None => {
                errs.push(format!("仕様に {key:?} が無い"));
                continue;
            }
        };
        let want: BTreeSet<u16> = want.iter().copied().collect();
        if got != want {
            errs.push(format!("{path}: 仕様 {got:?} / 固定表 {want:?}"));
        }
    }
    // 429 の宣言漏れは 2661 で見つけた実ドリフトなので、単体でも表明しておく。
    for (path, _) in inference_ops() {
        let key = op("POST", path);
        let spec_op = spec.get(&key).expect("推論 operation が仕様に無い");
        assert!(
            spec_op.statuses.contains_key(&429),
            "{path}: 429 が仕様に無い (トークンバケットと KV スロット枯渇が返す)"
        );
    }
    assert!(
        errs.is_empty(),
        "ステータス宣言がずれている:\n{}",
        errs.join("\n")
    );
}

/// 429 の宣言はプロトコル別の封筒コンポーネントを指していること。
#[test]
fn rate_limited_status_points_at_the_protocol_envelope() {
    let spec = parse_paths();
    let responses = response_schemas();
    let mut errs = Vec::new();
    for (path, _) in inference_ops() {
        let key = op("POST", path);
        let name = spec
            .get(&key)
            .and_then(|s| s.statuses.get(&429))
            .cloned()
            .unwrap_or_default();
        if name.is_empty() {
            errs.push(format!(
                "{path}: 429 がインライン (コンポーネント参照でない)"
            ));
            continue;
        }
        let want = proto_of(path).schema();
        match responses.get(&name) {
            Some(got) if got == want => {}
            Some(got) => errs.push(format!(
                "{path}: 429 のコンポーネント {name} が {got} を指す (期待 {want})"
            )),
            None => errs.push(format!("{path}: 429 のコンポーネント {name} が未定義")),
        }
    }
    assert!(
        errs.is_empty(),
        "429 の封筒宣言がずれている:\n{}",
        errs.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 2. トークンバケット 429 の実応答
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn token_bucket_429_carries_retry_after_and_protocol_envelope() {
    for proto in [Proto::Anthropic, Proto::OpenAi, Proto::Ollama] {
        assert_schema_contract(proto.schema());
    }
    let router = rate_limited_app();
    let mut errs = Vec::new();
    let mut checked = 0usize;

    for (path, body) in inference_ops() {
        let proto = proto_of(path);
        let label = format!("POST {path} (429)");
        let reply = send(&router, post(path, body)).await;
        if reply.status != StatusCode::TOO_MANY_REQUESTS {
            errs.push(format!(
                "{label}: ステータスが {} (429 でない): {}",
                reply.status.as_u16(),
                reply.text()
            ));
            continue;
        }
        if !reply.content_type().starts_with("application/json") {
            errs.push(format!(
                "{label}: Content-Type が JSON でない: {}",
                reply.content_type()
            ));
            continue;
        }
        match reply.header("retry-after") {
            Some(v) => match v.parse::<u64>() {
                Ok(secs) if (1..=60).contains(&secs) => {}
                _ => errs.push(format!("{label}: Retry-After={v} が 1..=60 でない")),
            },
            None => errs.push(format!("{label}: Retry-After が無い")),
        }
        let value = reply.json(&label);
        errs.extend(check_envelope(&label, proto, &value));
        // 仕様の cross-cutting 節が Retry-After を約束していること。
        checked += 1;
    }

    assert!(checked >= 6, "429 を {checked} 本しか踏めていない");
    assert!(
        errs.is_empty(),
        "429 の実応答が仕様とずれている:\n{}",
        errs.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 3. キュー満杯 503 と drain 503
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_full_503_has_retry_after_and_drain_503_does_not() {
    let spec = parse_paths();
    let queue = queue_full_fixture();

    // キュー満杯: Anthropic と Ollama は 503 + Retry-After: 1。
    for (path, body) in [("/v1/messages", MSG), ("/api/chat", OLLAMA_CHAT)] {
        let key = op("POST", path);
        assert!(
            spec.get(&key)
                .map(|s| s.statuses.contains_key(&503))
                .unwrap_or(false),
            "{path}: 503 が仕様に無い"
        );
        let label = format!("POST {path} (queue full)");
        let reply = send(&queue.app, post(path, body)).await;
        assert_eq!(reply.status.as_u16(), 503, "{label}: {}", reply.text());
        let want = QUEUE_RETRY_AFTER_SECS.to_string();
        assert_eq!(
            reply.header("retry-after").as_deref(),
            Some(want.as_str()),
            "{label}: Retry-After が {want} でない"
        );
        let value = reply.json(&label);
        let errs = check_envelope(&label, proto_of(path), &value);
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }

    // drain: 503 に Retry-After を付けない (仕様の記述どおり)。
    let draining_state = plain_state();
    draining_state.scheduler.lifecycle().begin_drain();
    let draining = app(draining_state);
    for (path, body) in inference_ops() {
        let label = format!("POST {path} (drain)");
        let reply = send(&draining, post(path, body)).await;
        assert_eq!(reply.status.as_u16(), 503, "{label}: {}", reply.text());
        assert!(
            reply.header("retry-after").is_none(),
            "{label}: drain の 503 に Retry-After が付いている"
        );
        let value = reply.json(&label);
        let errs = check_envelope(&label, proto_of(path), &value);
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }
}

// ---------------------------------------------------------------------------
// 4. cache-control: no-store
// ---------------------------------------------------------------------------

/// 仕様の cross-cutting 節が挙げる `cache-control: no-store` のパス。
const NO_STORE_PATHS: &[&str] = &[
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
    "/metrics",
    "/v1/cache/stats",
    "/v1/cache",
];

#[test]
fn cache_control_contract_is_documented_in_the_spec() {
    let info = SPEC
        .split("license:")
        .next()
        .expect("info セクションが読めない")
        .to_string();
    assert!(
        info.contains("cache-control: no-store"),
        "仕様の info に cache-control の cross-cutting 契約が無い"
    );
    for path in NO_STORE_PATHS {
        assert!(
            info.contains(&format!("`{path}`")),
            "仕様の cross-cutting 契約に {path} が挙がっていない"
        );
    }
    assert!(
        info.contains("Retry-After"),
        "仕様の info に Retry-After の cross-cutting 契約が無い"
    );
    assert!(
        info.contains("408") && info.contains("504"),
        "仕様の info に期限層 (408 / 504) の契約が無い"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cache_control_no_store_is_emitted_exactly_on_the_documented_paths() {
    let router = app(plain_state());
    let mut errs = Vec::new();

    for (path, body) in inference_ops() {
        let reply = send(&router, post(path, body)).await;
        assert_eq!(reply.status.as_u16(), 200, "POST {path}: {}", reply.text());
        if reply.header("cache-control").as_deref() != Some("no-store") {
            errs.push(format!(
                "POST {path}: cache-control が no-store でない: {:?}",
                reply.header("cache-control")
            ));
        }
        // 同じパスのエラー応答にも付く (パス単位の規則)。
        let bad = send(&router, post(path, "{not json")).await;
        assert_eq!(
            bad.status.as_u16(),
            400,
            "POST {path} (bad): {}",
            bad.text()
        );
        if bad.header("cache-control").as_deref() != Some("no-store") {
            errs.push(format!(
                "POST {path} (400): cache-control が no-store でない"
            ));
        }
    }

    for uri in ["/metrics", "/v1/cache/stats"] {
        let reply = send(&router, get(uri)).await;
        assert_eq!(reply.status.as_u16(), 200, "GET {uri}: {}", reply.text());
        if reply.header("cache-control").as_deref() != Some("no-store") {
            errs.push(format!("GET {uri}: cache-control が no-store でない"));
        }
    }
    let flush = send(
        &router,
        Request::builder()
            .method("DELETE")
            .uri("/v1/cache")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(
        flush.status.as_u16(),
        200,
        "DELETE /v1/cache: {}",
        flush.text()
    );
    if flush.header("cache-control").as_deref() != Some("no-store") {
        errs.push("DELETE /v1/cache: cache-control が no-store でない".to_string());
    }

    // 仕様が挙げていないルートには付けない (規則の境界を固定する)。
    for uri in [
        "/health",
        "/ready",
        "/v1/models",
        "/v1/models/denno-test",
        "/api/tags",
        "/api/version",
        "/api/ps",
    ] {
        let reply = send(&router, get(uri)).await;
        assert_eq!(reply.status.as_u16(), 200, "GET {uri}: {}", reply.text());
        if reply.header("cache-control").is_some() {
            errs.push(format!("GET {uri}: 仕様に無い cache-control が付いている"));
        }
    }
    let show = send(&router, post("/api/show", r#"{"model":"denno-test"}"#)).await;
    assert_eq!(show.status.as_u16(), 200, "POST /api/show: {}", show.text());
    if show.header("cache-control").is_some() {
        errs.push("POST /api/show: 仕様に無い cache-control が付いている".to_string());
    }

    assert!(
        errs.is_empty(),
        "cache-control が仕様とずれている:\n{}",
        errs.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 5. 期限層 (408 / 504)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deadline_layers_return_protocol_envelopes() {
    let mut errs = Vec::new();

    // 408: ボディが期限までに届かない。
    for (path, body) in inference_ops() {
        let proto = proto_of(path);
        let router = timeouts_app(Some(Duration::from_millis(30)), None, Box::new(DummyModel));
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(slow_body(Duration::from_millis(150), body))
            .unwrap();
        let reply = send(&router, req).await;
        let label = format!("POST {path} (408)");
        if reply.status.as_u16() != 408 {
            errs.push(format!(
                "{label}: ステータスが {}: {}",
                reply.status.as_u16(),
                reply.text()
            ));
            continue;
        }
        if !reply.content_type().starts_with("application/json") {
            errs.push(format!(
                "{label}: Content-Type が JSON でない: {}",
                reply.content_type()
            ));
            continue;
        }
        errs.extend(check_envelope(&label, proto, &reply.json(&label)));
    }

    // 504: ハンドラが期限までに応答しない。
    // `/v1/messages/count_tokens` は engine を呼ばない (prefill しない) ので
    // 期限に掛からない。ここでは engine を待つ 5 本を踏む。
    for (path, body) in inference_ops()
        .into_iter()
        .filter(|(p, _)| *p != "/v1/messages/count_tokens")
    {
        let proto = proto_of(path);
        let router = timeouts_app(
            None,
            Some(Duration::from_millis(40)),
            Box::new(SlowModel {
                delay: Duration::from_millis(150),
            }),
        );
        let reply = send(&router, post(path, body)).await;
        let label = format!("POST {path} (504)");
        if reply.status.as_u16() != 504 {
            errs.push(format!(
                "{label}: ステータスが {}: {}",
                reply.status.as_u16(),
                reply.text()
            ));
            continue;
        }
        if !reply.content_type().starts_with("application/json") {
            errs.push(format!(
                "{label}: Content-Type が JSON でない: {}",
                reply.content_type()
            ));
            continue;
        }
        errs.extend(check_envelope(&label, proto, &reply.json(&label)));
    }

    assert!(
        errs.is_empty(),
        "期限層の封筒が仕様とずれている:\n{}",
        errs.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 6. 仕様の静的な整合 ($ref 解決 / response コンポーネントの実体)
// ---------------------------------------------------------------------------

#[test]
fn every_component_ref_resolves_and_every_response_has_a_body_schema() {
    let schemas = parse_components("schemas");
    let responses = parse_components("responses");
    assert!(schemas.len() >= 30, "schemas のパースが空回りしている");
    assert!(responses.len() >= 15, "responses のパースが空回りしている");

    let mut errs = Vec::new();
    for line in SPEC.lines() {
        let t = line.trim();
        for (kind, defined) in [("schemas", &schemas), ("responses", &responses)] {
            let prefix = format!("$ref: '#/components/{kind}/");
            if let Some(rest) = t.strip_prefix(&prefix) {
                let name = rest.trim_end_matches('\'');
                if !defined.contains_key(name) {
                    errs.push(format!("未定義の参照: {kind}.{name}"));
                }
            }
        }
    }

    for (name, body) in &responses {
        let text = body.join("\n");
        if !text.contains("schema:") {
            errs.push(format!("responses.{name} に schema が無い"));
        }
        if !text.contains("description:") {
            errs.push(format!("responses.{name} に description が無い"));
        }
    }

    // 各 operation は 2xx と 405 を持つ (405 は axum の fallback が返す。
    // WebSocket の `/v1/telemetry/ws` だけは 200 ではなく 101)。
    let spec = parse_paths();
    for key in engine_ops(&spec) {
        let s = &spec[&key];
        if !s
            .statuses
            .keys()
            .any(|c| (200..300).contains(c) || *c == 101)
        {
            errs.push(format!("{} {}: 2xx が仕様に無い", key.0, key.1));
        }
        if !s.statuses.contains_key(&405) {
            errs.push(format!("{} {}: 405 が仕様に無い", key.0, key.1));
        }
    }

    assert!(
        errs.is_empty(),
        "仕様の静的な整合が壊れている:\n{}",
        errs.join("\n")
    );
}
