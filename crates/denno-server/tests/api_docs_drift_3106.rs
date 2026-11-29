//! task 3106: `docs/api.md` のルート一覧と実装 / OpenAPI のドリフト監査。
//!
//! 既存の `openapi_contract.rs` は `docs/openapi.yaml` とルータを突き合わせるが、
//! 散文の一次資料 `docs/api.md` は検査していなかった。このファイルは
//!
//! 1. `crates/denno-server` のルータに登録された全 (method, path) と
//!    `docs/api.md` のルート一覧表が一致すること
//! 2. その集合が `docs/openapi.yaml` の `x-denno-impl: engine` と一致すること
//! 3. 表に書いた代表ステータスが実応答と一致し、OpenAPI にも載っていること
//! 4. 代表的な応答がドキュメントどおりの JSON 形であること
//!
//! を検査する。YAML ライブラリは足さない (行ベースのパーサをこのファイル内に閉じる)。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const DOCS: &str = include_str!("../../../docs/api.md");
const SPEC: &str = include_str!("../../../docs/openapi.yaml");
const ROUTER_SRC: &str = include_str!("../src/lib.rs");
const OLLAMA_SRC: &str = include_str!("../src/ollama.rs");

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Op {
    method: String,
    path: String,
}

impl Op {
    fn new(method: &str, path: &str) -> Self {
        Self { method: method.to_string(), path: path.to_string() }
    }
}

// ---------------------------------------------------------------------------
// ルータのソースから (method, path) を集める
// ---------------------------------------------------------------------------

/// axum の `:id` を OpenAPI / docs の `{id}` に直す。
fn normalize_params(path: &str) -> String {
    path.split('/')
        .map(|seg| match seg.strip_prefix(':') {
            Some(name) => format!("{{{name}}}"),
            None => seg.to_string(),
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn parse_str_consts(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in src.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix("const ") else { continue };
        let Some((name, tail)) = rest.split_once(": &str = \"") else { continue };
        let Some(end) = tail.find('"') else { continue };
        out.push((name.trim().to_string(), tail[..end].to_string()));
    }
    out
}

fn parse_route_lines(src: &str, consts: &[(String, String)]) -> Vec<Op> {
    let mut out = Vec::new();
    for line in src.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix(".route(") else { continue };
        let (raw_path, tail) = if let Some(after_quote) = rest.strip_prefix('"') {
            let Some(end) = after_quote.find('"') else { continue };
            (after_quote[..end].to_string(), &after_quote[end + 1..])
        } else {
            let Some(comma) = rest.find(',') else { continue };
            let name = rest[..comma].trim();
            let Some((_, value)) = consts.iter().find(|(n, _)| n == name) else {
                panic!("パス定数 {name} の定義が見つからない");
            };
            (value.clone(), &rest[comma..])
        };
        let method = if tail.contains("get(") {
            "GET"
        } else if tail.contains("post(") {
            "POST"
        } else if tail.contains("delete(") {
            "DELETE"
        } else if tail.contains("put(") {
            "PUT"
        } else {
            panic!("未知のメソッド種別: {t}")
        };
        out.push(Op::new(method, &normalize_params(&raw_path)));
    }
    out
}

fn router_routes() -> Vec<Op> {
    let consts = parse_str_consts(ROUTER_SRC);
    let mut out = parse_route_lines(ROUTER_SRC, &consts);
    for line in ROUTER_SRC.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix(".merge(") else { continue };
        assert!(
            rest.starts_with("cache_admin_router()") || rest.starts_with("ollama::admin_router()"),
            "未知のサブルータ: {t} (このテストの router_routes に追加する)"
        );
    }
    out.extend(parse_route_lines(OLLAMA_SRC, &[]));
    out.sort();
    out.dedup();
    assert!(out.len() >= 18, "ルートを {} 本しか読めていない (パーサの不具合)", out.len());
    out
}

// ---------------------------------------------------------------------------
// docs/api.md のルート一覧表
// ---------------------------------------------------------------------------

/// ルート一覧表の 1 行。`代表ステータス` は実応答と突き合わせる値。
fn parse_docs_route_table(text: &str) -> Vec<(Op, u16)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if !t.starts_with('|') {
            continue;
        }
        let cols: Vec<&str> = t.trim_matches('|').split('|').map(str::trim).collect();
        if cols.len() < 3 {
            continue;
        }
        let method = cols[0];
        if !matches!(method, "GET" | "POST" | "DELETE" | "PUT" | "PATCH") {
            continue;
        }
        let path = cols[1].trim_matches('`').trim();
        if !path.starts_with('/') {
            continue;
        }
        let status = cols[2]
            .trim_matches('`')
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or_else(|| panic!("ルート一覧のステータスが数値でない: {t}"));
        out.push((Op::new(method, path), status));
    }
    out
}

/// ルート一覧表の認証列。`true` = 認証不要 (`security: []`)。
fn parse_docs_route_auth(text: &str) -> BTreeMap<Op, bool> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let t = line.trim();
        if !t.starts_with('|') {
            continue;
        }
        let cols: Vec<&str> = t.trim_matches('|').split('|').map(str::trim).collect();
        if cols.len() < 4 {
            continue;
        }
        if !matches!(cols[0], "GET" | "POST" | "DELETE" | "PUT" | "PATCH") {
            continue;
        }
        let path = cols[1].trim_matches('`').trim();
        if !path.starts_with('/') {
            continue;
        }
        let no_auth = match cols[3] {
            "不要" => true,
            "必要" => false,
            other => panic!("ルート一覧の認証列が未知: {other} ({t})"),
        };
        out.insert(Op::new(cols[0], path), no_auth);
    }
    out
}

/// 集合と重複のずれを人間向けの文字列で返す (空 = 一致)。
fn route_table_drift(router: &[Op], rows: &[(Op, u16)]) -> Vec<String> {
    let mut problems = Vec::new();
    let router_set: BTreeSet<&Op> = router.iter().collect();
    let mut seen: BTreeMap<&Op, usize> = BTreeMap::new();
    for (op, _) in rows {
        *seen.entry(op).or_default() += 1;
    }
    for (op, n) in &seen {
        if *n > 1 {
            problems.push(format!("重複した行: {} {} ({} 行)", op.method, op.path, n));
        }
        if !router_set.contains(op) {
            problems.push(format!("docs にだけある: {} {}", op.method, op.path));
        }
    }
    let docs_set: BTreeSet<&Op> = seen.keys().copied().collect();
    for op in router {
        if !docs_set.contains(op) {
            problems.push(format!("ルータにだけある: {} {}", op.method, op.path));
        }
    }
    problems
}

// ---------------------------------------------------------------------------
// docs/openapi.yaml (engine operation のみ)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct SpecOp {
    imp: Option<String>,
    no_auth: bool,
    statuses: BTreeSet<u16>,
}

fn parse_openapi() -> BTreeMap<Op, SpecOp> {
    let mut out: BTreeMap<Op, SpecOp> = BTreeMap::new();
    let mut in_paths = false;
    let mut cur_path: Option<String> = None;
    let mut cur_op: Option<Op> = None;

    for line in SPEC.lines() {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let ind = line.len() - t.len();
        if ind == 0 {
            in_paths = t == "paths:";
            cur_path = None;
            cur_op = None;
            continue;
        }
        if !in_paths {
            continue;
        }
        if ind == 2 && t.starts_with('/') && t.ends_with(':') {
            cur_path = Some(t.trim_end_matches(':').to_string());
            cur_op = None;
        } else if ind == 4 {
            let name = t.trim_end_matches(':');
            if matches!(name, "get" | "post" | "delete" | "put" | "patch") {
                let path = cur_path.clone().expect("method の前に path が無い");
                let op = Op::new(&name.to_uppercase(), &path);
                out.entry(op.clone()).or_default();
                cur_op = Some(op);
            }
        } else if ind == 6 && t.starts_with("x-denno-impl:") {
            if let Some(op) = &cur_op {
                out.get_mut(op).unwrap().imp =
                    Some(t.trim_start_matches("x-denno-impl:").trim().to_string());
            }
        } else if ind == 6 && t == "security: []" {
            if let Some(op) = &cur_op {
                out.get_mut(op).unwrap().no_auth = true;
            }
        } else if ind == 8 && t.starts_with('\'') && t.ends_with(':') {
            if let Some(op) = &cur_op {
                let code = t
                    .trim_end_matches(':')
                    .trim_matches('\'')
                    .parse::<u16>()
                    .unwrap_or_else(|_| panic!("OpenAPI の status が数値でない: {t}"));
                out.get_mut(op).unwrap().statuses.insert(code);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// フィクスチャ
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = "qwen-test-dir".to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-3B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

/// 各ルートに投げる最小の正しいリクエスト。パスパラメータだけ具体値にする。
fn probe_for(op: &Op) -> (&'static str, Option<&'static str>) {
    match (op.method.as_str(), op.path.as_str()) {
        ("GET", "/health") => ("/health", None),
        ("GET", "/ready") => ("/ready", None),
        ("GET", "/metrics") => ("/metrics", None),
        ("GET", "/v1/models") => ("/v1/models", None),
        ("GET", "/v1/models/{id}") => ("/v1/models/denno-test", None),
        ("GET", "/v1/cache/stats") => ("/v1/cache/stats", None),
        ("DELETE", "/v1/cache") => ("/v1/cache", None),
        ("POST", "/v1/messages") => (
            "/v1/messages",
            Some(r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0.0}"#),
        ),
        ("POST", "/v1/messages/count_tokens") => (
            "/v1/messages/count_tokens",
            Some(r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}]}"#),
        ),
        ("POST", "/v1/chat/completions") => (
            "/v1/chat/completions",
            Some(r#"{"model":"denno-test","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0.0,"stream":false}"#),
        ),
        ("POST", "/v1/completions") => (
            "/v1/completions",
            Some(r#"{"model":"denno-test","prompt":"hi","max_tokens":1,"temperature":0.0,"stream":false}"#),
        ),
        ("GET", "/api/tags") => ("/api/tags", None),
        ("GET", "/api/version") => ("/api/version", None),
        ("POST", "/api/chat") => (
            "/api/chat",
            Some(r#"{"model":"denno-test","stream":false,"messages":[{"role":"user","content":"hi"}],"options":{"num_predict":1,"temperature":0.0}}"#),
        ),
        ("POST", "/api/generate") => (
            "/api/generate",
            Some(r#"{"model":"denno-test","stream":false,"prompt":"hi","options":{"num_predict":1,"temperature":0.0}}"#),
        ),
        ("POST", "/api/show") => ("/api/show", Some(r#"{"model":"denno-test"}"#)),
        ("GET", "/api/ps") => ("/api/ps", None),
        ("GET", "/v1/telemetry/ws") => ("/v1/telemetry/ws", None),
        other => panic!("probe が未定義のルート: {other:?}"),
    }
}

fn keys(v: &Value) -> Vec<&str> {
    v.as_object()
        .unwrap_or_else(|| panic!("JSON オブジェクトでない: {v}"))
        .keys()
        .map(String::as_str)
        .collect()
}

fn assert_has_keys(label: &str, v: &Value, expected: &[&str]) {
    let k = keys(v);
    for e in expected {
        assert!(k.contains(e), "{label}: キー {e} が無い (あるのは {k:?})");
    }
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

#[test]
fn docs_route_table_matches_router() {
    let router = router_routes();
    let rows = parse_docs_route_table(DOCS);
    assert!(!rows.is_empty(), "docs/api.md のルート一覧表を 1 行も読めない");
    let drift = route_table_drift(&router, &rows);
    assert!(
        drift.is_empty(),
        "docs/api.md のルート一覧が実装とずれている:\n{}",
        drift.join("\n")
    );
}

#[test]
fn openapi_engine_routes_match_router_and_docs() {
    let router = router_routes();
    let rows = parse_docs_route_table(DOCS);
    let docs: BTreeMap<Op, u16> = rows.into_iter().collect();
    let spec = parse_openapi();
    let engine: BTreeSet<Op> = spec
        .iter()
        .filter(|(_, s)| s.imp.as_deref() == Some("engine"))
        .map(|(o, _)| o.clone())
        .collect();
    assert_eq!(
        engine,
        router.iter().cloned().collect::<BTreeSet<_>>(),
        "OpenAPI の engine operation とルータのルートが一致しない"
    );
    for (op, status) in &docs {
        let s = spec
            .get(op)
            .unwrap_or_else(|| panic!("OpenAPI に {} {} が無い", op.method, op.path));
        assert!(
            s.statuses.contains(status),
            "OpenAPI の {} {} に代表ステータス {status} が無い (あるのは {:?})",
            op.method,
            op.path,
            s.statuses
        );
    }
}

#[test]
fn docs_auth_column_matches_openapi_security() {
    let spec = parse_openapi();
    let auth = parse_docs_route_auth(DOCS);
    assert_eq!(auth.len(), router_routes().len(), "認証列の行数がルート数と違う");
    for (op, no_auth) in &auth {
        let s = spec
            .get(op)
            .unwrap_or_else(|| panic!("OpenAPI に {} {} が無い", op.method, op.path));
        assert_eq!(
            s.no_auth, *no_auth,
            "{} {} の認証: docs は {}、OpenAPI は {}",
            op.method,
            op.path,
            if *no_auth { "不要" } else { "必要" },
            if s.no_auth { "不要 (security: [])" } else { "必要 (global security)" }
        );
    }
    // 認証不要はプローブ 3 本 + テレメトリ WS だけ。増減は仕様変更なので明示する。
    let free: BTreeSet<&str> = auth
        .iter()
        .filter(|(_, no_auth)| **no_auth)
        .map(|(op, _)| op.path.as_str())
        .collect();
    assert_eq!(
        free,
        BTreeSet::from(["/health", "/ready", "/metrics", "/v1/telemetry/ws"]),
        "認証不要の経路集合が変わった"
    );
}

#[tokio::test]
async fn documented_statuses_and_shapes_match_live_responses() {
    let app = app();
    let rows = parse_docs_route_table(DOCS);
    assert!(!rows.is_empty(), "ルート一覧表が空");

    for (op, expected) in &rows {
        let (uri, body) = probe_for(op);
        let mut req = Request::builder().method(op.method.as_str()).uri(uri);
        let body = match body {
            None => Body::empty(),
            Some(b) => {
                req = req.header("content-type", "application/json");
                Body::from(b)
            }
        };
        let resp = app
            .clone()
            .oneshot(req.body(body).unwrap())
            .await
            .unwrap();
        let status = resp.status().as_u16();
        assert_eq!(
            status, *expected,
            "{} {} が {status} を返した (docs の代表ステータスは {expected})",
            op.method, op.path
        );

        let ct = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let label = format!("{} {}", op.method, op.path);

        if op.path == "/metrics" {
            assert!(ct.starts_with("text/plain"), "{label}: content-type = {ct}");
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.contains("denno_server_ready"), "{label}: Prometheus 本文に denno_server_ready が無い");
            continue;
        }
        if op.path == "/v1/telemetry/ws" {
            assert!(ct.starts_with("text/plain"), "{label}: content-type = {ct}");
            continue;
        }

        let v: Value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{label}: JSON でない ({e}): {}", String::from_utf8_lossy(&bytes)));
        match (op.method.as_str(), op.path.as_str()) {
            ("GET", "/health") => assert_eq!(v["status"], "ok", "{label}: {v}"),
            ("GET", "/ready") => assert_has_keys(
                &label,
                &v,
                &[
                    "status", "ready", "draining", "model_loaded", "worker_alive", "model",
                    "context_length", "pending", "in_flight", "aborts", "limits",
                ],
            ),
            ("GET", "/v1/models") => {
                assert_eq!(v["object"], "list", "{label}: {v}");
                assert_has_keys(&label, &v, &["data", "has_more"]);
                assert_has_keys(&label, &v["data"][0], &["id", "object", "created", "owned_by"]);
            }
            ("GET", "/v1/models/{id}") => {
                assert_has_keys(&label, &v, &["id", "object", "created", "owned_by"]);
            }
            ("GET", "/v1/cache/stats") => assert_has_keys(
                &label,
                &v,
                &[
                    "slots_used",
                    "slots_capacity",
                    "hits",
                    "misses",
                    "hit_rate",
                    "total_reused_tokens",
                    "kv_slots",
                    "kv_slots_busy",
                ],
            ),
            ("DELETE", "/v1/cache") => {
                assert_has_keys(&label, &v, &["flushed", "slots_used", "slots_capacity"])
            }
            ("POST", "/v1/messages") => {
                assert_has_keys(&label, &v, &["id", "type", "role", "model", "content", "usage"]);
                assert_has_keys(&label, &v["usage"], &["input_tokens", "output_tokens"]);
            }
            ("POST", "/v1/messages/count_tokens") => {
                assert!(v["input_tokens"].is_u64(), "{label}: {v}")
            }
            ("POST", "/v1/chat/completions") => {
                assert_eq!(v["object"], "chat.completion", "{label}: {v}");
                assert_has_keys(&label, &v, &["choices", "usage"]);
                assert_has_keys(&label, &v["choices"][0], &["index", "message", "finish_reason"]);
            }
            ("POST", "/v1/completions") => {
                assert_eq!(v["object"], "text_completion", "{label}: {v}");
                assert_has_keys(&label, &v, &["choices", "usage"]);
                assert_has_keys(&label, &v["choices"][0], &["text", "index", "finish_reason"]);
            }
            ("GET", "/api/tags") => {
                assert_has_keys(&label, &v, &["models"]);
                assert_has_keys(&label, &v["models"][0], &["name", "model", "digest", "details"]);
            }
            ("GET", "/api/version") => assert!(v["version"].is_string(), "{label}: {v}"),
            ("POST", "/api/chat") => {
                assert_has_keys(&label, &v, &["model", "message", "done"]);
                assert_has_keys(&label, &v["message"], &["role", "content"]);
                assert_eq!(v["done"], true, "{label}: {v}");
            }
            ("POST", "/api/generate") => {
                assert_has_keys(&label, &v, &["model", "response", "done"]);
                assert_eq!(v["done"], true, "{label}: {v}");
            }
            ("POST", "/api/show") => assert_has_keys(
                &label,
                &v,
                &["license", "modelfile", "parameters", "template", "details", "model_info"],
            ),
            ("GET", "/api/ps") => {
                assert_has_keys(&label, &v, &["models"]);
                assert_has_keys(&label, &v["models"][0], &["name", "model", "size", "expires_at"]);
            }
            other => panic!("shape 検査が未定義のルート: {other:?}"),
        }
    }
    let _ = StatusCode::OK;
}

#[test]
fn route_table_drift_detector_catches_missing_extra_and_wrong_method() {
    let router = vec![
        Op::new("GET", "/health"),
        Op::new("POST", "/v1/messages"),
    ];
    let complete = "\
| メソッド | パス | 代表ステータス |\n\
| --- | --- | --- |\n\
| GET | `/health` | 200 |\n\
| POST | `/v1/messages` | 200 |\n";
    let rows = parse_docs_route_table(complete);
    assert_eq!(rows.len(), 2);
    assert!(route_table_drift(&router, &rows).is_empty());

    // 1 本欠けると落ちる。
    let missing = complete.replace("| POST | `/v1/messages` | 200 |\n", "");
    let drift = route_table_drift(&router, &parse_docs_route_table(&missing));
    assert!(drift.iter().any(|d| d.contains("ルータにだけある")), "{drift:?}");

    // 余分な行も落ちる。
    let extra = format!("{complete}| GET | `/ready` | 200 |\n");
    let drift = route_table_drift(&router, &parse_docs_route_table(&extra));
    assert!(drift.iter().any(|d| d.contains("docs にだけある")), "{drift:?}");

    // メソッド違いは「別物」として両方向に出る。
    let wrong = complete.replace("| POST | `/v1/messages` | 200 |", "| PUT | `/v1/messages` | 200 |");
    let drift = route_table_drift(&router, &parse_docs_route_table(&wrong));
    assert!(
        drift.iter().any(|d| d.contains("ルータにだけある: POST /v1/messages")),
        "{drift:?}"
    );
    assert!(
        drift.iter().any(|d| d.contains("docs にだけある: PUT /v1/messages")),
        "{drift:?}"
    );
}
