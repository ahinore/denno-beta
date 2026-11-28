//! task 2431: `docs/openapi.yaml` のコンポーネントスキーマを、denno-server の
//! 実 JSON 応答 (200 / 400 / 401 / 404 / 405 / 413 / 429 / 500 / 503) と
//! 突き合わせる監査。
//!
//! 既存テストとの役割の違い:
//!
//! - `openapi_contract.rs` (task 893/1026) は代表ステータスと Content-Type。
//! - `openapi_routes_1636.rs` (task 1636) は全ルートの「その 1 ステータス」と
//!   `required` の有無。
//! - このファイルは **ステータスごとのスキーマ整合** を主眼にする:
//!   1. 仕様の operation が宣言するステータスの集合を固定表と突き合わせる
//!      (仕様の追随漏れも、実装に無いステータスの記載も落とす)。
//!   2. 固定表の全 (operation, status) を実リクエストで踏み、HTTP ステータス・
//!      Content-Type・参照スキーマの `required` の存在 **と JSON の型** を検証する。
//!   3. 検証対象は Anthropic / OpenAI / Ollama / Ops の全系統と、エラー封筒
//!      (`AnthropicError` / `OpenAIError` / `OllamaError`) の全種。
//!
//! 例外は 2 つだけで、どちらもテスト内で明示する:
//!
//! - `/v1/telemetry/ws` の `101` は実際の WebSocket ハンドシェイクが要るため
//!   このファイルでは踏まない (400 は踏む)。
//! - `500` は故障モデル (`FailingModel`) で踏む。
//!
//! YAML ライブラリは使わない (依存を増やさない)。行ベースのパーサは
//! `openapi_routes_1636.rs` と同じ方針で、このファイル内に独立して閉じている。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::{ChatOutput, Engine, GenParams};
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Limits, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

/// 仕様書 (テストファイルからの相対)。
const SPEC: &str = include_str!("../../../docs/openapi.yaml");

/// ボディ上限テストの上限 (byte)。413 の封筒にこの値が載る。
const BODY_LIMIT: usize = 4096;

type Op = (String, String);

fn op(method: &str, path: &str) -> Op {
    (method.to_string(), path.to_string())
}

// ---------------------------------------------------------------------------
// 仕様書パーサ
// ---------------------------------------------------------------------------

/// 1 ステータス分の応答スキーマ。
#[derive(Debug, Clone)]
enum StatusSchema {
    /// `$ref: '#/components/responses/X'` 経由 (X の schema `$ref` を解決済み)。
    Named(String),
    /// インライン `schema:` ブロック。
    Inline(Node),
    /// 本文スキーマを持たない (text/plain 等)。
    None,
}

#[derive(Debug, Default, Clone)]
struct OpSpec {
    imp: Option<String>,
    statuses: BTreeMap<u16, StatusSchema>,
}

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// `$ref: '#/components/<section>/<Name>'` から `<Name>` を取る。
fn ref_name(line: &str) -> String {
    let v = line
        .split_once("#/components/")
        .expect("$ref の形が想定外")
        .1;
    let v = v.trim_end_matches('\'').trim_end_matches('"').trim();
    v.rsplit('/').next().unwrap().to_string()
}

/// `components:` 直下の section → name → ブロック行 (フルの行)。
fn parse_components(section: &str) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    let mut in_section = false;
    let mut cur: Option<(String, Vec<String>)> = None;

    let flush = |cur: &mut Option<(String, Vec<String>)>,
                 out: &mut BTreeMap<String, Vec<String>>| {
        if let Some((name, body)) = cur.take() {
            out.insert(name, body);
        }
    };

    for line in SPEC.lines() {
        let ind = indent_of(line);
        let t = line.trim();
        if ind == 0 {
            flush(&mut cur, &mut out);
            in_section = false;
            continue;
        }
        if !in_section && ind == 2 && t.strip_suffix(':') == Some(section) {
            in_section = true;
            continue;
        }
        if !in_section {
            continue;
        }
        if ind <= 2 {
            flush(&mut cur, &mut out);
            in_section = false;
            continue;
        }
        if ind == 4 && t.ends_with(':') {
            flush(&mut cur, &mut out);
            cur = Some((t.trim_end_matches(':').to_string(), Vec::new()));
        } else if let Some((_, body)) = cur.as_mut() {
            if !t.is_empty() {
                body.push(line.to_string());
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// `components.responses` の name → schema `$ref` 名。
fn response_schema_refs() -> BTreeMap<String, String> {
    parse_components("responses")
        .into_iter()
        .filter_map(|(name, body)| {
            body.iter().find_map(|l| {
                let t = l.trim();
                (indent_of(l) > 8 && t.starts_with("$ref: '#/components/schemas/"))
                    .then(|| (name.clone(), ref_name(t)))
            })
        })
        .collect()
}

/// `paths:` 配下の operation を読む。ステータスごとのスキーマ (ref / inline) を持つ。
fn parse_paths() -> BTreeMap<Op, OpSpec> {
    let resp_refs = response_schema_refs();
    let lines: Vec<&str> = SPEC.lines().collect();
    let mut out: BTreeMap<Op, OpSpec> = BTreeMap::new();
    let mut in_paths = false;
    let mut cur_path = String::new();
    let mut cur_key: Option<Op> = None;
    let mut cur_status: Option<u16> = None;

    for (idx, line) in lines.iter().enumerate() {
        let line = *line;
        let ind = indent_of(line);
        let t = line.trim();
        if ind == 0 {
            in_paths = t == "paths:";
            cur_key = None;
            cur_status = None;
            continue;
        }
        if !in_paths || t.is_empty() {
            continue;
        }
        if ind == 2 && t.starts_with('/') && t.ends_with(':') {
            cur_path = t.trim_end_matches(':').to_string();
            cur_key = None;
            cur_status = None;
            continue;
        }
        if ind == 4 {
            let name = t.trim_end_matches(':');
            let method = match name {
                "get" => Some("GET"),
                "post" => Some("POST"),
                "delete" => Some("DELETE"),
                "put" => Some("PUT"),
                "patch" => Some("PATCH"),
                _ => None,
            };
            cur_key = method.map(|m| {
                let k = op(m, &cur_path);
                out.entry(k.clone()).or_default();
                k
            });
            cur_status = None;
            continue;
        }
        let Some(key) = cur_key.as_ref() else {
            continue;
        };
        if ind == 6 {
            if let Some(rest) = t.strip_prefix("x-denno-impl:") {
                out.get_mut(key).unwrap().imp = Some(rest.trim().to_string());
            }
            continue;
        }
        if ind == 8 && t.ends_with(':') && !t.starts_with('$') {
            let raw = t.trim_end_matches(':').trim_matches('\'');
            if let Ok(code) = raw.parse::<u16>() {
                cur_status = Some(code);
                out.get_mut(key)
                    .unwrap()
                    .statuses
                    .entry(code)
                    .or_insert(StatusSchema::None);
            }
            continue;
        }
        let Some(code) = cur_status else { continue };
        // ステータス直下の `$ref` (components/responses への参照)。
        if ind == 10 && t.starts_with("$ref: '#/components/responses/") {
            let name = ref_name(t);
            let schema = resp_refs
                .get(&name)
                .map(|s| StatusSchema::Named(s.clone()))
                .unwrap_or(StatusSchema::None);
            out.get_mut(key).unwrap().statuses.insert(code, schema);
            continue;
        }
        // インライン `schema:` ブロック (そのステータス直下の最初のものだけ採る)。
        if ind == 14 && t == "schema:" {
            let mut body = Vec::new();
            for l in lines.iter().skip(idx + 1) {
                if indent_of(l) <= 14 {
                    break;
                }
                body.push((*l).to_string());
            }
            let already = matches!(
                out.get(key).unwrap().statuses.get(&code),
                Some(StatusSchema::Inline(_)) | Some(StatusSchema::Named(_))
            );
            if !already {
                out.get_mut(key)
                    .unwrap()
                    .statuses
                    .insert(code, StatusSchema::Inline(parse_node(&body, 16)));
            }
        }
    }
    out
}

/// スキーマの構文ノード (required / 型 / 入れ子)。
#[derive(Debug, Default, Clone)]
struct Node {
    /// 許容する JSON 型 (`type:` の値)。空 = 型検査しない。
    types: Vec<String>,
    /// `$ref` の解決先スキーマ名。
    ref_name: Option<String>,
    required: Vec<String>,
    props: BTreeMap<String, Node>,
    item: Option<Box<Node>>,
    /// `oneOf` / `anyOf` / `allOf` を含む = 型検査しない (組合せは対象外)。
    opaque: bool,
}

fn clean_scalar(s: &str) -> String {
    s.trim().trim_matches('\'').trim_matches('"').to_string()
}

fn parse_type_list(rest: &str) -> Vec<String> {
    let rest = rest.trim();
    if let Some(inner) = rest.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        inner
            .split(',')
            .map(clean_scalar)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        vec![clean_scalar(rest)]
    }
}

/// `lines` の直接子 (字下げ `base`) を読む。
fn parse_node(lines: &[String], base: usize) -> Node {
    let mut n = Node::default();
    let mut i = 0;
    while i < lines.len() {
        let line = &lines[i];
        let ind = indent_of(line);
        let t = line.trim();
        if ind != base || t.is_empty() {
            i += 1;
            continue;
        }
        if let Some(rest) = t.strip_prefix("type:") {
            n.types = parse_type_list(rest);
        } else if let Some(rest) = t.strip_prefix("$ref:") {
            n.ref_name = Some(ref_name(rest));
        } else if t.starts_with("oneOf:") || t.starts_with("anyOf:") || t.starts_with("allOf:") {
            n.opaque = true;
        } else if let Some(rest) = t.strip_prefix("required:") {
            let rest = rest.trim();
            if rest.starts_with('[') {
                n.required = parse_type_list(rest);
            } else {
                let mut j = i + 1;
                while j < lines.len() {
                    let l = &lines[j];
                    if indent_of(l) <= base {
                        break;
                    }
                    if let Some(x) = l.trim().strip_prefix("- ") {
                        n.required.push(clean_scalar(x));
                    }
                    j += 1;
                }
            }
        } else if t == "properties:" {
            let mut j = i + 1;
            while j < lines.len() {
                let l = &lines[j];
                let li = indent_of(l);
                let lt = l.trim();
                if li <= base {
                    break;
                }
                if li == base + 2 && lt.ends_with(':') && !lt.starts_with('-') {
                    let name = lt.trim_end_matches(':').to_string();
                    let mut body = Vec::new();
                    let mut k = j + 1;
                    while k < lines.len() {
                        if indent_of(&lines[k]) <= base + 2 {
                            break;
                        }
                        body.push(lines[k].clone());
                        k += 1;
                    }
                    n.props.insert(name, parse_node(&body, base + 4));
                    j = k;
                } else {
                    j += 1;
                }
            }
            i = j;
            continue;
        } else if t == "items:" {
            let mut body = Vec::new();
            let mut j = i + 1;
            while j < lines.len() {
                if indent_of(&lines[j]) <= base {
                    break;
                }
                body.push(lines[j].clone());
                j += 1;
            }
            n.item = Some(Box::new(parse_node(&body, base + 2)));
            i = j;
            continue;
        }
        i += 1;
    }
    n
}

/// `components.schemas` の name → ノード。
fn schemas() -> BTreeMap<String, Node> {
    parse_components("schemas")
        .into_iter()
        .map(|(name, body)| (name, parse_node(&body, 6)))
        .collect()
}

fn json_type_matches(value: &Value, allowed: &[String]) -> bool {
    allowed.iter().any(|t| match t.as_str() {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => true,
    })
}

fn value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// `required` の存在と `type` の一致を再帰的に検証する。
fn check_value(
    path: &str,
    node: &Node,
    value: &Value,
    schemas: &BTreeMap<String, Node>,
    errs: &mut Vec<String>,
) {
    let mut node = node.clone();
    if let Some(name) = node.ref_name.clone() {
        if let Some(target) = schemas.get(&name) {
            node = target.clone();
        }
    }
    if !node.opaque && !node.types.is_empty() && !json_type_matches(value, &node.types) {
        errs.push(format!(
            "{path}: 型が {:?} でない (実際 {})",
            node.types,
            value_kind(value)
        ));
        return;
    }
    if let Some(obj) = value.as_object() {
        for req in &node.required {
            if !obj.contains_key(req) {
                errs.push(format!(
                    "{path}: 必須キー {req} が無い (あるのは {:?})",
                    obj.keys().collect::<Vec<_>>()
                ));
            }
        }
        for (name, sub) in &node.props {
            if let Some(v) = obj.get(name) {
                check_value(&format!("{path}.{name}"), sub, v, schemas, errs);
            }
        }
    }
    if let (Some(item), Some(arr)) = (&node.item, value.as_array()) {
        for (idx, v) in arr.iter().enumerate() {
            check_value(&format!("{path}[{idx}]"), item, v, schemas, errs);
        }
    }
}

// ---------------------------------------------------------------------------
// 固定表: 仕様が宣言すべきステータス
// ---------------------------------------------------------------------------

/// (method, path, 期待ステータス集合)。仕様と実装の両方向ドリフトを落とす。
const PINNED: &[(&str, &str, &[u16])] = &[
    ("GET", "/health", &[200, 405]),
    ("GET", "/ready", &[200, 405, 503]),
    ("GET", "/metrics", &[200, 405]),
    ("GET", "/v1/models", &[200, 401, 405]),
    ("GET", "/v1/models/{id}", &[200, 401, 404, 405]),
    (
        "POST",
        "/v1/messages",
        &[200, 400, 401, 404, 405, 413, 429, 500, 503],
    ),
    (
        "POST",
        "/v1/messages/count_tokens",
        &[200, 400, 401, 404, 405, 413, 429, 503],
    ),
    (
        "POST",
        "/v1/chat/completions",
        &[200, 400, 401, 404, 405, 413, 429, 500, 503],
    ),
    (
        "POST",
        "/v1/completions",
        &[200, 400, 401, 404, 405, 413, 429, 500, 503],
    ),
    ("GET", "/v1/cache/stats", &[200, 401, 405]),
    ("DELETE", "/v1/cache", &[200, 401, 405]),
    ("GET", "/api/tags", &[200, 401, 405]),
    ("GET", "/api/version", &[200, 401, 405]),
    (
        "POST",
        "/api/chat",
        &[200, 400, 401, 404, 405, 413, 429, 503],
    ),
    (
        "POST",
        "/api/generate",
        &[200, 400, 401, 404, 405, 413, 429, 503],
    ),
    ("POST", "/api/show", &[200, 400, 401, 404, 405, 413]),
    ("GET", "/api/ps", &[200, 401, 405]),
    ("GET", "/v1/telemetry/ws", &[101, 400, 405]),
];

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// 1 forward ごとに少し眠り、EOS を出さない (キューを埋めたまま保つ) モデル。
struct SlowModel;

impl Model for SlowModel {
    fn context(&self) -> usize {
        4096
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        std::thread::sleep(Duration::from_millis(5));
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; denno_engine::testutil::DUMMY_VOCAB];
        logits[(last + 1) % denno_engine::testutil::DUMMY_VOCAB] = 5.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

/// 常に失敗するモデル (500 の駆動用)。
struct FailingModel;

impl Model for FailingModel {
    fn context(&self) -> usize {
        4096
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, _tokens: &[u32], _cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("injected engine failure (task 2431)")
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

fn state_with(model: Box<dyn Model>, api_key: Option<&str>, limits: Limits) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), 1, limits);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-3B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn plain_state() -> Arc<AppState> {
    state_with(Box::new(DummyModel), None, Limits::default())
}

fn auth_state() -> Arc<AppState> {
    state_with(
        Box::new(DummyModel),
        Some("test-key-2431"),
        Limits::default(),
    )
}

fn failing_state() -> Arc<AppState> {
    state_with(Box::new(FailingModel), None, Limits::default())
}

/// ボディ上限を明示したルータ (env 非依存)。
fn body_limit_app(state: Arc<AppState>) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

/// トークンバケットを空にしたルータ。バケットは 1 トークンだけ持ち、構築時に
/// 1 回消費して空にする (推論パスならどのパスでも同じバケット)。429 は
/// `Retry-After` 付きで、封筒はプロトコル別。
fn rate_limited_app() -> Router {
    let limiter =
        RateLimiter::from_config(denno_server::ratelimit::RateLimitConfig::new(1, Some(1)));
    // 空にする。1 回目は通るので、その 1 トークンをここで使い切る。
    assert!(matches!(
        limiter.check("/v1/messages"),
        denno_server::ratelimit::Decision::Allow
    ));
    denno_server::router_with_body_limit(plain_state(), CorsConfig::default(), limiter, BODY_LIMIT)
}

/// キューを決定的に満杯にする (in_flight 1 + pending 1)。
struct QueueFixture {
    app: Router,
    _state: Arc<AppState>,
    /// 受信側を落とすと worker が打ち切るので保持し続ける。
    _guards: Vec<tokio::sync::oneshot::Receiver<anyhow::Result<ChatOutput>>>,
}

fn queue_full_fixture() -> QueueFixture {
    let limits = Limits {
        // シナリオ列は 5 秒を超えることがある (負荷で伸びる)。フィクスチャの
        // 実行が期限切れで終わるとキューが空になり、429 期待が 200 に化ける。
        // キューが埋まったままになるよう期限を十分長く取る (テスト終了時に
        // 受信側の drop で打ち切られる)。
        request: Duration::from_secs(120),
        ..Limits::default()
    };
    let state = state_with(Box::new(SlowModel), None, limits);
    let app = denno_server::router(state.clone());

    // 進行中スロットを **全部** 埋め、さらに 1 本を待ち行列へ積む。
    // 「進行中 1 + 待ち 1」だけでは、ワーカーが 2 本目を pull して
    // pending が 0 になりキューに空きができる (観測時だけ満杯に見える競合)。
    // ワーカーは空きスロットがある限り pull するので、全スロットを塞げば
    // 待ち行列は埋まったままになる。
    let active = Scheduler::max_active_sessions();
    let mut guards = Vec::new();
    for i in 0..active {
        guards.push(
            state
                .scheduler
                .submit_completion("t0".to_string(), GenParams::default())
                .expect("進行中スロットを埋める要求は受付できる"),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while state.scheduler.in_flight() < i + 1 {
            assert!(Instant::now() < deadline, "in_flight が {} にならない", i + 1);
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    guards.push(
        state
            .scheduler
            .submit_completion("t0".to_string(), GenParams::default())
            .expect("待ち行列に積む要求は受付できる"),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while state.scheduler.pending() < 1 {
        assert!(Instant::now() < deadline, "pending が 1 にならない");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        state.scheduler.in_flight(),
        active,
        "進行中スロットが埋まっていない"
    );
    assert_eq!(state.scheduler.pending(), 1, "キューが埋まっていない");
    QueueFixture {
        app,
        _state: state,
        _guards: guards,
    }
}

// ---------------------------------------------------------------------------
// リクエスト
// ---------------------------------------------------------------------------

const MSG: &str = r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.0,"stream":false}"#;
const MSG_BAD_MODEL: &str = r#"{"model":"nope","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0.0,"stream":false}"#;
const COUNT: &str = r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}]}"#;
const COUNT_BAD_MODEL: &str = r#"{"model":"nope","messages":[{"role":"user","content":"hi"}]}"#;
const COMPLETION: &str =
    r#"{"model":"denno-test","prompt":"hi","max_tokens":2,"temperature":0.0,"stream":false}"#;
const COMPLETION_BAD_MODEL: &str =
    r#"{"model":"nope","prompt":"hi","max_tokens":2,"temperature":0.0,"stream":false}"#;
const SHOW: &str = r#"{"model":"denno-test"}"#;
const SHOW_BAD_MODEL: &str = r#"{"model":"nope"}"#;
const OLLAMA_CHAT: &str = r#"{"model":"denno-test","stream":false,"messages":[{"role":"user","content":"hi"}],"options":{"num_predict":2,"temperature":0.0}}"#;
const OLLAMA_CHAT_BAD_MODEL: &str = r#"{"model":"nope","stream":false,"messages":[{"role":"user","content":"hi"}],"options":{"num_predict":2,"temperature":0.0}}"#;
const OLLAMA_GEN: &str = r#"{"model":"denno-test","stream":false,"prompt":"hi","options":{"num_predict":2,"temperature":0.0}}"#;
const OLLAMA_GEN_BAD_MODEL: &str = r#"{"model":"nope","stream":false,"prompt":"hi","options":{"num_predict":2,"temperature":0.0}}"#;
const MALFORMED: &str = "{not json";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fixture {
    Plain,
    Auth,
    BodyLimit,
    Draining,
    QueueFull,
    Failing,
    /// トークンバケットを空にしたルータ (429 + `Retry-After`)。
    RateLimited,
}

struct Scenario {
    fixture: Fixture,
    /// 仕様上のメソッド (405 では送るメソッドと異なる)。
    doc_method: &'static str,
    /// 実際に送るメソッド。
    method: &'static str,
    path: &'static str,
    uri: &'static str,
    body: Option<&'static str>,
    /// ボディを上限超過まで膨らませる (Content-Length も実長で送る)。
    oversized: bool,
    expect: u16,
}

impl Scenario {
    fn op(&self) -> Op {
        op(self.doc_method, self.path)
    }
}

fn scenario(
    fixture: Fixture,
    method: &'static str,
    path: &'static str,
    uri: &'static str,
    body: Option<&'static str>,
    expect: u16,
) -> Scenario {
    Scenario {
        fixture,
        doc_method: method,
        method,
        path,
        uri,
        body,
        oversized: false,
        expect,
    }
}

/// 既知ルートへ未対応メソッドを送るシナリオ (405)。
fn wrong_method(doc_method: &'static str, path: &'static str, uri: &'static str) -> Scenario {
    let sent = if doc_method == "GET" { "POST" } else { "GET" };
    scenario(Fixture::Plain, sent, path, uri, None, 405).with_doc_method(doc_method)
}

impl Scenario {
    fn with_doc_method(mut self, doc_method: &'static str) -> Scenario {
        self.doc_method = doc_method;
        self
    }
}

fn oversized(mut s: Scenario) -> Scenario {
    s.oversized = true;
    s
}

fn scenarios() -> Vec<Scenario> {
    let mut v = Vec::new();
    let plain = Fixture::Plain;

    // ---- 200: 成功応答 ----
    v.push(scenario(plain, "GET", "/health", "/health", None, 200));
    v.push(scenario(plain, "GET", "/ready", "/ready", None, 200));
    // /metrics は text/plain (本文スキーマ無し)。
    v.push(scenario(plain, "GET", "/metrics", "/metrics", None, 200));
    v.push(scenario(
        plain,
        "GET",
        "/v1/models",
        "/v1/models",
        None,
        200,
    ));
    v.push(scenario(
        plain,
        "GET",
        "/v1/models/{id}",
        "/v1/models/denno-test",
        None,
        200,
    ));
    v.push(scenario(
        plain,
        "GET",
        "/v1/cache/stats",
        "/v1/cache/stats",
        None,
        200,
    ));
    v.push(scenario(
        plain,
        "DELETE",
        "/v1/cache",
        "/v1/cache",
        None,
        200,
    ));
    v.push(scenario(plain, "GET", "/api/tags", "/api/tags", None, 200));
    v.push(scenario(
        plain,
        "GET",
        "/api/version",
        "/api/version",
        None,
        200,
    ));
    v.push(scenario(plain, "GET", "/api/ps", "/api/ps", None, 200));
    v.push(scenario(
        plain,
        "POST",
        "/api/show",
        "/api/show",
        Some(SHOW),
        200,
    ));
    v.push(scenario(
        plain,
        "POST",
        "/v1/messages",
        "/v1/messages",
        Some(MSG),
        200,
    ));
    v.push(scenario(
        plain,
        "POST",
        "/v1/messages/count_tokens",
        "/v1/messages/count_tokens",
        Some(COUNT),
        200,
    ));
    v.push(scenario(
        plain,
        "POST",
        "/v1/chat/completions",
        "/v1/chat/completions",
        Some(MSG),
        200,
    ));
    v.push(scenario(
        plain,
        "POST",
        "/v1/completions",
        "/v1/completions",
        Some(COMPLETION),
        200,
    ));
    v.push(scenario(
        plain,
        "POST",
        "/api/chat",
        "/api/chat",
        Some(OLLAMA_CHAT),
        200,
    ));
    v.push(scenario(
        plain,
        "POST",
        "/api/generate",
        "/api/generate",
        Some(OLLAMA_GEN),
        200,
    ));

    // ---- 400: 構文エラー ----
    for (path, uri) in [
        ("/v1/messages", "/v1/messages"),
        ("/v1/messages/count_tokens", "/v1/messages/count_tokens"),
        ("/v1/chat/completions", "/v1/chat/completions"),
        ("/v1/completions", "/v1/completions"),
        ("/api/chat", "/api/chat"),
        ("/api/generate", "/api/generate"),
        ("/api/show", "/api/show"),
    ] {
        v.push(scenario(plain, "POST", path, uri, Some(MALFORMED), 400));
    }

    // ---- 404: 未知モデル ----
    v.push(scenario(
        plain,
        "GET",
        "/v1/models/{id}",
        "/v1/models/nope",
        None,
        404,
    ));
    for (path, uri, body) in [
        ("/v1/messages", "/v1/messages", MSG_BAD_MODEL),
        (
            "/v1/messages/count_tokens",
            "/v1/messages/count_tokens",
            COUNT_BAD_MODEL,
        ),
        (
            "/v1/chat/completions",
            "/v1/chat/completions",
            MSG_BAD_MODEL,
        ),
        ("/v1/completions", "/v1/completions", COMPLETION_BAD_MODEL),
        ("/api/chat", "/api/chat", OLLAMA_CHAT_BAD_MODEL),
        ("/api/generate", "/api/generate", OLLAMA_GEN_BAD_MODEL),
        ("/api/show", "/api/show", SHOW_BAD_MODEL),
    ] {
        v.push(scenario(plain, "POST", path, uri, Some(body), 404));
    }

    // ---- 405: 既知ルートへの未対応メソッド ----
    for (doc_method, path, uri) in [
        ("GET", "/health", "/health"),
        ("GET", "/ready", "/ready"),
        ("GET", "/metrics", "/metrics"),
        ("GET", "/v1/models", "/v1/models"),
        ("GET", "/v1/models/{id}", "/v1/models/denno-test"),
        ("POST", "/v1/messages", "/v1/messages"),
        (
            "POST",
            "/v1/messages/count_tokens",
            "/v1/messages/count_tokens",
        ),
        ("POST", "/v1/chat/completions", "/v1/chat/completions"),
        ("POST", "/v1/completions", "/v1/completions"),
        ("GET", "/v1/cache/stats", "/v1/cache/stats"),
        ("DELETE", "/v1/cache", "/v1/cache"),
        ("GET", "/api/tags", "/api/tags"),
        ("GET", "/api/version", "/api/version"),
        ("POST", "/api/chat", "/api/chat"),
        ("POST", "/api/generate", "/api/generate"),
        ("POST", "/api/show", "/api/show"),
        ("GET", "/api/ps", "/api/ps"),
        ("GET", "/v1/telemetry/ws", "/v1/telemetry/ws"),
    ] {
        v.push(wrong_method(doc_method, path, uri));
    }

    // ---- 401: 認証必須ルート ----
    for (method, path, uri, body) in [
        ("GET", "/v1/models", "/v1/models", None),
        ("GET", "/v1/models/{id}", "/v1/models/denno-test", None),
        ("POST", "/v1/messages", "/v1/messages", Some(MSG)),
        (
            "POST",
            "/v1/messages/count_tokens",
            "/v1/messages/count_tokens",
            Some(COUNT),
        ),
        (
            "POST",
            "/v1/chat/completions",
            "/v1/chat/completions",
            Some(MSG),
        ),
        (
            "POST",
            "/v1/completions",
            "/v1/completions",
            Some(COMPLETION),
        ),
        ("GET", "/v1/cache/stats", "/v1/cache/stats", None),
        ("DELETE", "/v1/cache", "/v1/cache", None),
        ("GET", "/api/tags", "/api/tags", None),
        ("GET", "/api/version", "/api/version", None),
        ("POST", "/api/chat", "/api/chat", Some(OLLAMA_CHAT)),
        ("POST", "/api/generate", "/api/generate", Some(OLLAMA_GEN)),
        ("POST", "/api/show", "/api/show", Some(SHOW)),
        ("GET", "/api/ps", "/api/ps", None),
    ] {
        v.push(scenario(Fixture::Auth, method, path, uri, body, 401));
    }

    // ---- 413: ボディ上限超過 (requestBody を持つ operation) ----
    for (path, uri, body) in [
        ("/v1/messages", "/v1/messages", MSG),
        (
            "/v1/messages/count_tokens",
            "/v1/messages/count_tokens",
            COUNT,
        ),
        ("/v1/chat/completions", "/v1/chat/completions", MSG),
        ("/v1/completions", "/v1/completions", COMPLETION),
        ("/api/chat", "/api/chat", OLLAMA_CHAT),
        ("/api/generate", "/api/generate", OLLAMA_GEN),
        ("/api/show", "/api/show", SHOW),
    ] {
        v.push(oversized(scenario(
            Fixture::BodyLimit,
            "POST",
            path,
            uri,
            Some(body),
            413,
        )));
    }

    // ---- 429 / 503: キュー満杯 ----
    v.push(scenario(
        Fixture::QueueFull,
        "POST",
        "/v1/chat/completions",
        "/v1/chat/completions",
        Some(MSG),
        429,
    ));
    v.push(scenario(
        Fixture::QueueFull,
        "POST",
        "/v1/completions",
        "/v1/completions",
        Some(COMPLETION),
        429,
    ));
    // ---- 429: トークンバケット拒否 (Anthropic / Ollama も 429 を返す) ----
    for (path, body) in [
        ("/v1/messages", MSG),
        ("/v1/messages/count_tokens", COUNT),
        ("/api/chat", OLLAMA_CHAT),
        ("/api/generate", OLLAMA_GEN),
    ] {
        v.push(scenario(
            Fixture::RateLimited,
            "POST",
            path,
            path,
            Some(body),
            429,
        ));
    }
    for (path, uri, body) in [
        ("/v1/messages", "/v1/messages", MSG),
        ("/api/chat", "/api/chat", OLLAMA_CHAT),
        ("/api/generate", "/api/generate", OLLAMA_GEN),
    ] {
        v.push(scenario(
            Fixture::QueueFull,
            "POST",
            path,
            uri,
            Some(body),
            503,
        ));
    }

    // ---- 500: エンジン故障 ----
    for (path, uri, body) in [
        ("/v1/messages", "/v1/messages", MSG),
        ("/v1/chat/completions", "/v1/chat/completions", MSG),
        ("/v1/completions", "/v1/completions", COMPLETION),
    ] {
        v.push(scenario(
            Fixture::Failing,
            "POST",
            path,
            uri,
            Some(body),
            500,
        ));
    }

    // ---- 503: drain 中 ----
    v.push(scenario(
        Fixture::Draining,
        "GET",
        "/ready",
        "/ready",
        None,
        503,
    ));
    for (path, uri, body) in [
        ("/v1/messages", "/v1/messages", MSG),
        (
            "/v1/messages/count_tokens",
            "/v1/messages/count_tokens",
            COUNT,
        ),
        ("/v1/chat/completions", "/v1/chat/completions", MSG),
        ("/v1/completions", "/v1/completions", COMPLETION),
        ("/api/chat", "/api/chat", OLLAMA_CHAT),
        ("/api/generate", "/api/generate", OLLAMA_GEN),
    ] {
        v.push(scenario(
            Fixture::Draining,
            "POST",
            path,
            uri,
            Some(body),
            503,
        ));
    }

    // ---- 400: /v1/telemetry/ws (upgrade ヘッダ無し) ----
    v.push(scenario(
        plain,
        "GET",
        "/v1/telemetry/ws",
        "/v1/telemetry/ws",
        None,
        400,
    ));

    v
}

// ---------------------------------------------------------------------------
// 送信
// ---------------------------------------------------------------------------

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn content_type(&self) -> String {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase()
    }

    fn json(&self, label: &str) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("{label}: 本文が JSON でない ({e}): {}", self.text()))
    }
}

fn pad_to_oversize(base: &str) -> Vec<u8> {
    let mut s = base.trim_end().to_string();
    assert!(s.ends_with('}'), "base JSON が }} で終わっていない: {s}");
    s.pop();
    let pad = "a".repeat(BODY_LIMIT * 2);
    s.push_str(&format!(",\"zz_pad_2431\":\"{pad}\"}}"));
    let bytes = s.into_bytes();
    assert!(
        bytes.len() > BODY_LIMIT,
        "上限を超えていない: {}",
        bytes.len()
    );
    bytes
}

async fn send(app: &Router, sc: &Scenario) -> Reply {
    let payload = sc.body.map(|b| {
        if sc.oversized {
            pad_to_oversize(b)
        } else {
            b.as_bytes().to_vec()
        }
    });
    let mut req = Request::builder().method(sc.method).uri(sc.uri);
    if let Some(bytes) = &payload {
        req = req
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, bytes.len());
    }
    let req = req.body(Body::from(payload.unwrap_or_default())).unwrap();
    let resp = app.clone().oneshot(req).await.expect("ルータが応答しない");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

// ---------------------------------------------------------------------------
// 監査
// ---------------------------------------------------------------------------

fn pinned_map() -> BTreeMap<Op, BTreeSet<u16>> {
    PINNED
        .iter()
        .map(|(m, p, set)| (op(m, p), set.iter().copied().collect()))
        .collect()
}

/// 1. 仕様が宣言するステータス集合が固定表と一致する (両方向ドリフト検出)。
#[test]
fn documented_status_matrix_matches_pinned_table() {
    let spec = parse_paths();
    let pinned = pinned_map();

    let engine_ops: BTreeSet<Op> = spec
        .iter()
        .filter(|(_, s)| s.imp.as_deref() == Some("engine"))
        .map(|(k, _)| k.clone())
        .collect();
    let pinned_ops: BTreeSet<Op> = pinned.keys().cloned().collect();
    assert_eq!(
        engine_ops, pinned_ops,
        "engine operation の集合が固定表とずれている"
    );

    let mut errs = Vec::new();
    for (key, want) in &pinned {
        let got: BTreeSet<u16> = spec
            .get(key)
            .unwrap_or_else(|| panic!("仕様に {key:?} が無い"))
            .statuses
            .keys()
            .copied()
            .collect();
        if &got != want {
            errs.push(format!(
                "{} {}: 仕様 {:?} / 固定表 {:?}",
                key.0, key.1, got, want
            ));
        }
    }
    assert!(
        errs.is_empty(),
        "ステータスの宣言が固定表とずれている:\n{}",
        errs.join("\n")
    );
}

/// 2. 固定表の全 (operation, status) が実リクエストで踏まれている。
///    例外は WebSocket の 101 (実ハンドシェイクが要る) だけ。
#[test]
fn every_documented_status_except_ws_101_is_driven() {
    let driven: BTreeSet<(Op, u16)> = scenarios().iter().map(|s| (s.op(), s.expect)).collect();
    let mut want: BTreeSet<(Op, u16)> = BTreeSet::new();
    for (key, set) in pinned_map() {
        for code in set {
            if key == op("GET", "/v1/telemetry/ws") && code == 101 {
                continue;
            }
            want.insert((key.clone(), code));
        }
    }
    let missing: Vec<_> = want.difference(&driven).cloned().collect();
    let extra: Vec<_> = driven.difference(&want).cloned().collect();
    assert!(
        missing.is_empty(),
        "固定表にあるのに踏んでいない (operation, status): {missing:?}"
    );
    assert!(
        extra.is_empty(),
        "固定表に無いのに踏んでいる (operation, status): {extra:?}"
    );
}

/// 3. 全シナリオの実応答が、仕様のスキーマ (`required` + JSON 型) を満たす。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_responses_match_documented_schema() {
    let spec = parse_paths();
    let schema_map = schemas();

    let plain = denno_server::router(plain_state());
    let auth = denno_server::router(auth_state());
    let body_limit = body_limit_app(plain_state());
    let draining_state = plain_state();
    draining_state.scheduler.lifecycle().begin_drain();
    let draining = denno_server::router(draining_state);
    let failing = denno_server::router(failing_state());
    let queue = queue_full_fixture();

    let mut checked = 0usize;
    let mut errors: Vec<String> = Vec::new();

    for sc in scenarios() {
        // レート制限フィクスチャはシナリオ毎に作り直す (バケットは 1 token/60s で
        // 補充されるので、共有すると長時間のテストで 429 が 200 に化ける)。
        let fresh;
        let app = match sc.fixture {
            Fixture::Plain => &plain,
            Fixture::Auth => &auth,
            Fixture::BodyLimit => &body_limit,
            Fixture::Draining => &draining,
            Fixture::QueueFull => &queue.app,
            Fixture::Failing => &failing,
            Fixture::RateLimited => {
                fresh = rate_limited_app();
                &fresh
            }
        };
        let label = format!("{} {} ({})", sc.method, sc.path, sc.expect);
        let reply = send(app, &sc).await;
        assert_eq!(
            reply.status.as_u16(),
            sc.expect,
            "{label}: ステータスが違う: {}",
            reply.text()
        );

        let op_spec = spec
            .get(&sc.op())
            .unwrap_or_else(|| panic!("仕様に {} {} が無い", sc.method, sc.path));
        // 本文が text/plain の 2 経路 (Prometheus / ws の upgrade 拒否) は
        // スキーマではなく Content-Type だけを固定する。
        if (sc.op() == op("GET", "/metrics") && sc.expect == 200)
            || (sc.op() == op("GET", "/v1/telemetry/ws") && sc.expect == 400)
        {
            assert!(
                reply.content_type().starts_with("text/plain"),
                "{label}: text/plain でない: {}",
                reply.content_type()
            );
            continue;
        }
        let Some(doc) = op_spec.statuses.get(&sc.expect) else {
            errors.push(format!("{label}: 仕様にこのステータスの記載が無い"));
            continue;
        };
        let node = match doc {
            StatusSchema::None => {
                // 本文スキーマ無し: Content-Type が JSON でないことだけ確かめる。
                if reply.content_type().starts_with("application/json") {
                    errors.push(format!(
                        "{label}: 仕様は本文スキーマ無しだが JSON を返した ({})",
                        reply.content_type()
                    ));
                }
                continue;
            }
            StatusSchema::Named(name) => schema_map
                .get(name)
                .unwrap_or_else(|| panic!("スキーマ {name} が見つからない"))
                .clone(),
            StatusSchema::Inline(n) => n.clone(),
        };
        if !reply.content_type().starts_with("application/json") {
            errors.push(format!(
                "{label}: Content-Type が JSON でない: {}",
                reply.content_type()
            ));
            continue;
        }
        let value = reply.json(&label);
        let mut errs = Vec::new();
        check_value(&label, &node, &value, &schema_map, &mut errs);
        errors.extend(errs);
        checked += 1;
    }

    assert!(
        errors.is_empty(),
        "仕様のスキーマと実応答がずれている ({} 件):\n{}",
        errors.len(),
        errors.join("\n")
    );
    assert!(
        checked >= 40,
        "スキーマ検証が {checked} 件しか走っていない (監査の空回り)"
    );
}

/// 4. 過負荷応答 (429 / 503 queue full) だけが `Retry-After` を持ち、
///    drain の 503 は持たない (仕様の記述どおり)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn retry_after_presence_matches_spec_description() {
    let queue = queue_full_fixture();
    let drain_state = plain_state();
    drain_state.scheduler.lifecycle().begin_drain();
    let draining = denno_server::router(drain_state);

    // キュー満杯: 429 / 503 とも Retry-After 付き。
    for sc in scenarios()
        .into_iter()
        .filter(|s| s.fixture == Fixture::QueueFull && (s.expect == 429 || s.expect == 503))
    {
        let reply = send(&queue.app, &sc).await;
        assert_eq!(reply.status.as_u16(), sc.expect, "{}", reply.text());
        assert!(
            reply.headers.contains_key(header::RETRY_AFTER),
            "{} {}: キュー満杯の {} に Retry-After が無い",
            sc.method,
            sc.path,
            sc.expect
        );
    }

    // トークンバケット拒否: 429 に Retry-After が付く。
    for sc in scenarios()
        .into_iter()
        .filter(|s| s.fixture == Fixture::RateLimited && s.expect == 429)
    {
        // バケットは 1 token/60s で補充されるので、シナリオ毎に作り直す。
        let rate_limited = rate_limited_app();
        let reply = send(&rate_limited, &sc).await;
        assert_eq!(reply.status.as_u16(), sc.expect, "{}", reply.text());
        assert!(
            reply.headers.contains_key(header::RETRY_AFTER),
            "{} {}: レート制限の 429 に Retry-After が無い",
            sc.method,
            sc.path
        );
    }

    // drain: 503 に Retry-After を付けない。
    for sc in scenarios()
        .into_iter()
        .filter(|s| s.fixture == Fixture::Draining && s.expect == 503 && s.path != "/ready")
    {
        let reply = send(&draining, &sc).await;
        assert_eq!(reply.status.as_u16(), sc.expect, "{}", reply.text());
        assert!(
            !reply.headers.contains_key(header::RETRY_AFTER),
            "{} {}: drain の 503 に Retry-After が付いている",
            sc.method,
            sc.path
        );
    }
}

/// 5. WebSocket の 400 は text/plain (仕様どおり) で、JSON 封筒ではない。
#[tokio::test]
async fn telemetry_ws_rejection_is_plain_text() {
    let app = denno_server::router(plain_state());
    let sc = scenario(
        Fixture::Plain,
        "GET",
        "/v1/telemetry/ws",
        "/v1/telemetry/ws",
        None,
        400,
    );
    let reply = send(&app, &sc).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
    assert!(
        reply.content_type().starts_with("text/plain"),
        "ws の 400 が text/plain でない: {}",
        reply.content_type()
    );
}
