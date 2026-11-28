//! task 2931: Ollama メタ系ルート (`/api/version` / `/api/tags` / `/api/ps`) と
//! ルート (`/`) の liveness 規約、405 / 未知 `/api/*` の封筒、推論中の
//! 照会並行性を 1 枚で固定する。
//!
//! ここで固定する契約:
//!
//! | 対象 | 契約 |
//! |---|---|
//! | `GET /api/version` | 200 / `{"version": <OLLAMA_VERSION>}` の 1 キー |
//! | `GET /api/tags` | 200 / `models[1]` の完全なキー集合 |
//! | `GET /api/ps` | 200 / `models[1]` の完全なキー集合 (`expires_at` 含む) |
//! | `HEAD` 既知 GET ルート | GET と同じ status / content-type、本文は空 |
//! | `GET /` / `HEAD /` | 404 `unknown_route` (Ollama の "Ollama is running" は
//!   実装しない。denno のルート規約は fallback の 404 封筒) |
//! | 405 | OpenAI 封筒 (`code = method_not_allowed`)。Ollama 経路でも層が外側 |
//! | 未知 `/api/*` | 404 `unknown_route`。本文にホストパスを出さない |
//! | 推論中の `/api/ps` / `/api/tags` | engine lock を取らず即応。常駐モデルを返す |
//!
//! 決定論: モデル名 / digest / details は繰り返し呼びでも不変。時刻系
//! (`modified_at` / `expires_at`) だけが単調に動くので、形と区間で固定する。
//!
//! CPU のみ。数値経路 / CUDA には触れない。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const OLLAMA_VERSION: &str = "0.1.0-denno";
const KEEP_FOREVER_SECS: u64 = 100 * 365 * 24 * 60 * 60;

// ---------------------------------------------------------------------------
// fixture

fn build_state(model: Box<dyn Model>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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

/// 通常のルータ (推論は即座に終わるダミー)。
fn app() -> Router {
    denno_server::router(build_state(Box::new(denno_engine::testutil::DummyModel)))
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

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], "").await
}

// ---------------------------------------------------------------------------
// 時刻ヘルパ (実装側と同じ RFC3339 秒精度)

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Unix 秒 → `YYYY-MM-DDTHH:MM:SSZ`。テスト側で独立に実装して境界を作る。
fn rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let (h, mi, s) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

fn assert_rfc3339_shape(s: &str, what: &str) {
    let b = s.as_bytes();
    assert_eq!(b.len(), 20, "{what}: 長さが 20 でない: {s:?}");
    assert_eq!(b[4], b'-', "{what}: {s:?}");
    assert_eq!(b[7], b'-', "{what}: {s:?}");
    assert_eq!(b[10], b'T', "{what}: {s:?}");
    assert_eq!(b[13], b':', "{what}: {s:?}");
    assert_eq!(b[16], b':', "{what}: {s:?}");
    assert_eq!(b[19], b'Z', "{what}: {s:?}");
    for i in [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18] {
        assert!(b[i].is_ascii_digit(), "{what}: 数字でない: {s:?}");
    }
}

// ---------------------------------------------------------------------------
// スキーマ検証

const DETAILS_KEYS: &[&str] = &[
    "parent_model",
    "format",
    "family",
    "families",
    "parameter_size",
    "quantization_level",
];

fn assert_details(d: &Value, what: &str) -> String {
    let obj = d
        .as_object()
        .unwrap_or_else(|| panic!("{what}: details が object でない: {d}"));
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let mut want = DETAILS_KEYS.to_vec();
    want.sort_unstable();
    assert_eq!(keys, want, "{what}: details のキー集合");
    assert_eq!(obj["parent_model"], "", "{what}: parent_model");
    assert_eq!(obj["format"], "gguf", "{what}: format");
    assert_eq!(obj["family"], "denno", "{what}: family");
    assert_eq!(obj["families"], json!(["denno"]), "{what}: families");
    assert_eq!(obj["parameter_size"], "", "{what}: parameter_size");
    let quant = obj["quantization_level"]
        .as_str()
        .unwrap_or_else(|| panic!("{what}: quantization_level が文字列でない"));
    assert!(!quant.is_empty(), "{what}: quantization_level が空");
    quant.to_string()
}

fn assert_digest(s: &Value, what: &str) -> String {
    let d = s
        .as_str()
        .unwrap_or_else(|| panic!("{what}: digest が文字列でない: {s}"));
    assert_eq!(d.len(), 64, "{what}: digest の長さ");
    assert!(
        d.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "{what}: digest が 64 hex でない: {d:?}"
    );
    d.to_string()
}

fn assert_common_headers(r: &Resp, what: &str) {
    assert_eq!(
        r.header("x-content-type-options").as_deref(),
        Some("nosniff"),
        "{what}: nosniff"
    );
    assert!(
        r.header("x-request-id").is_some_and(|v| !v.is_empty()),
        "{what}: x-request-id が無い"
    );
}

/// tags / ps の 1 モデルを表す object を返す。
fn single_model(r: &Resp, what: &str) -> Value {
    let v = r.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{what}: 本文が object でない: {v}"));
    assert_eq!(obj.len(), 1, "{what}: トップレベルが models 1 キーでない: {v}");
    let models = obj
        .get("models")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{what}: models が配列でない: {v}"));
    assert_eq!(models.len(), 1, "{what}: 常駐モデルは 1 本: {v}");
    models[0].clone()
}

fn keys_of(v: &Value) -> Vec<String> {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("object でない: {v}"));
    let mut k: Vec<String> = obj.keys().cloned().collect();
    k.sort_unstable();
    k
}

// ---------------------------------------------------------------------------
// 1. /api/version

#[tokio::test]
async fn version_is_exact_schema_and_deterministic() {
    let a = app();
    let mut bodies = Vec::new();
    for round in 0..3 {
        let r = get(&a, "/api/version").await;
        assert_eq!(r.status, StatusCode::OK, "round {round}: {:?}", r.body);
        assert_eq!(
            r.content_type(),
            "application/json; charset=utf-8",
            "round {round}: content-type"
        );
        assert_common_headers(&r, &format!("version round {round}"));
        // 推論ルートではないので no-store を強制しない (付いていても契約違反には
        // しないが、現状は付かない)。
        assert_ne!(
            r.header("cache-control").as_deref(),
            Some("no-store"),
            "round {round}: /api/version は推論ルートではない"
        );
        let v = r.json();
        assert_eq!(
            keys_of(&v),
            vec!["version".to_string()],
            "round {round}: キー集合"
        );
        assert_eq!(v["version"], OLLAMA_VERSION, "round {round}: version 値");
        assert_eq!(r.body.lines().count(), 1, "round {round}: 本文が 1 行でない");
        bodies.push(r.body.clone());
    }
    assert_eq!(bodies[0], bodies[1], "version が 2 回目で変わった");
    assert_eq!(bodies[1], bodies[2], "version が 3 回目で変わった");
}

// ---------------------------------------------------------------------------
// 2. /api/tags

#[tokio::test]
async fn tags_is_exact_schema_and_deterministic_except_timestamp() {
    let a = app();
    let before = now_secs();
    let r = get(&a, "/api/tags").await;
    let after = now_secs();
    assert_eq!(r.status, StatusCode::OK, "{:?}", r.body);
    assert_eq!(
        r.content_type(),
        "application/json; charset=utf-8",
        "content-type"
    );
    assert_common_headers(&r, "tags");

    let m = single_model(&r, "tags");
    assert_eq!(
        keys_of(&m),
        vec![
            "details".to_string(),
            "digest".to_string(),
            "model".to_string(),
            "modified_at".to_string(),
            "name".to_string(),
            "size".to_string(),
        ],
        "tags: モデルのキー集合"
    );
    assert_eq!(m["name"], MODEL, "tags: name");
    assert_eq!(m["model"], MODEL, "tags: model");
    assert_eq!(m["size"], 0, "tags: size は重みバイト数未公開なので 0");
    let digest = assert_digest(&m["digest"], "tags");
    let quant = assert_details(&m["details"], "tags");

    let modified = m["modified_at"]
        .as_str()
        .unwrap_or_else(|| panic!("tags: modified_at が文字列でない: {m}"));
    assert_rfc3339_shape(modified, "tags modified_at");
    assert!(
        modified >= rfc3339(before).as_str() && modified <= rfc3339(after).as_str(),
        "tags: modified_at {modified:?} が区間 [{}, {}] の外",
        rfc3339(before),
        rfc3339(after)
    );

    // 2 回目: 時刻以外は完全一致。
    let r2 = get(&a, "/api/tags").await;
    let m2 = single_model(&r2, "tags 2nd");
    assert_eq!(m2["name"], m["name"], "tags: 2 回目で name が変化");
    assert_eq!(m2["model"], m["model"], "tags: 2 回目で model が変化");
    assert_eq!(m2["size"], m["size"], "tags: 2 回目で size が変化");
    assert_eq!(m2["digest"], m["digest"], "tags: 2 回目で digest が変化");
    assert_eq!(m2["details"], m["details"], "tags: 2 回目で details が変化");
    assert_eq!(
        assert_digest(&m2["digest"], "tags 2nd"),
        digest,
        "tags: digest の決定性"
    );
    assert_eq!(
        assert_details(&m2["details"], "tags 2nd"),
        quant,
        "tags: quantization_level の決定性"
    );
}

// ---------------------------------------------------------------------------
// 3. /api/ps

#[tokio::test]
async fn ps_is_exact_schema_and_reports_residency() {
    let a = app();
    let before = now_secs();
    let r = get(&a, "/api/ps").await;
    let after = now_secs();
    assert_eq!(r.status, StatusCode::OK, "{:?}", r.body);
    assert_eq!(
        r.content_type(),
        "application/json; charset=utf-8",
        "content-type"
    );
    assert_common_headers(&r, "ps");

    let m = single_model(&r, "ps");
    assert_eq!(
        keys_of(&m),
        vec![
            "details".to_string(),
            "digest".to_string(),
            "expires_at".to_string(),
            "model".to_string(),
            "name".to_string(),
            "size".to_string(),
            "size_vram".to_string(),
        ],
        "ps: モデルのキー集合"
    );
    assert_eq!(m["name"], MODEL, "ps: name");
    assert_eq!(m["model"], MODEL, "ps: model");
    assert_eq!(m["size"], 0, "ps: size は未公開なので 0");
    assert_eq!(m["size_vram"], 0, "ps: size_vram は未公開なので 0");
    assert_digest(&m["digest"], "ps");
    assert_details(&m["details"], "ps");

    let expires = m["expires_at"]
        .as_str()
        .unwrap_or_else(|| panic!("ps: expires_at が文字列でない: {m}"));
    assert_rfc3339_shape(expires, "ps expires_at");
    let lo = rfc3339(before.saturating_add(KEEP_FOREVER_SECS));
    let hi = rfc3339(after.saturating_add(KEEP_FOREVER_SECS));
    assert!(
        expires >= lo.as_str() && expires <= hi.as_str(),
        "ps: expires_at {expires:?} が区間 [{lo}, {hi}] の外 (100 年後の無期限表現)"
    );

    // 常駐は process 寿命なので、2 回目も同じ 1 本を返す。
    let r2 = get(&a, "/api/ps").await;
    let m2 = single_model(&r2, "ps 2nd");
    assert_eq!(m2["name"], MODEL, "ps: 2 回目でモデルが消えた");
    assert_eq!(m2["digest"], m["digest"], "ps: 2 回目で digest が変化");
    assert_eq!(m2["details"], m["details"], "ps: 2 回目で details が変化");
}

#[tokio::test]
async fn tags_and_ps_agree_on_model_identity() {
    let a = app();
    let t = single_model(&get(&a, "/api/tags").await, "tags");
    let p = single_model(&get(&a, "/api/ps").await, "ps");
    assert_eq!(t["name"], p["name"], "tags/ps で name が違う");
    assert_eq!(t["model"], p["model"], "tags/ps で model が違う");
    assert_eq!(t["digest"], p["digest"], "tags/ps で digest が違う");
    assert_eq!(t["details"], p["details"], "tags/ps で details が違う");
}

// ---------------------------------------------------------------------------
// 4. HEAD / GET の liveness 規約

#[tokio::test]
async fn head_mirrors_get_for_meta_routes() {
    let a = app();
    for uri in ["/api/version", "/api/tags", "/api/ps"] {
        let g = get(&a, uri).await;
        let h = send(&a, "HEAD", uri, &[], "").await;
        assert_eq!(h.status, g.status, "HEAD {uri}: status");
        assert_eq!(h.content_type(), g.content_type(), "HEAD {uri}: content-type");
        assert!(
            h.body.is_empty(),
            "HEAD {uri} に本文がある: {:?}",
            h.body
        );
        assert_common_headers(&h, &format!("HEAD {uri}"));
        // GET は本文あり。
        assert!(!g.body.is_empty(), "GET {uri} の本文が空");
    }
}

#[tokio::test]
async fn root_follows_fallback_404_not_ollama_liveness() {
    let a = app();
    // denno は Ollama の `GET /` ("Ollama is running") を実装しない。
    // ルート未登録なので fallback の 404 unknown_route に落ちる。
    //
    // HEAD は fallback ハンドラを通るため、サービス層では GET と同じ本文を
    // 返す (実 HTTP では hyper が HEAD の本文を送らない)。ここでは
    // 「サービス層で GET と同一の封筒」を契約として固定する。
    let g = send(&a, "GET", "/", &[], "").await;
    assert_eq!(
        g.status,
        StatusCode::NOT_FOUND,
        "GET /: 期待は fallback 404 / body = {:?}",
        g.body
    );
    assert_eq!(
        g.content_type(),
        "application/json",
        "GET /: エラー封筒の content-type"
    );
    assert_common_headers(&g, "GET /");
    let v = g.json();
    assert_eq!(v["error"]["code"], "unknown_route", "GET /: code");
    assert_eq!(v["error"]["type"], "invalid_request_error", "GET /: type");
    assert_eq!(v["error"]["param"], Value::Null, "GET /: param");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("GET /"), "GET /: message: {msg:?}");
    // Ollama の liveness 文字列を反射しない。
    assert!(
        !msg.contains("Ollama is running"),
        "GET /: Ollama liveness 文字列が漏れた: {msg:?}"
    );

    let h = send(&a, "HEAD", "/", &[], "").await;
    assert_eq!(h.status, g.status, "HEAD /: status は GET と同じ");
    assert_eq!(h.content_type(), g.content_type(), "HEAD /: content-type");
    assert_common_headers(&h, "HEAD /");
    let hv = h.json();
    assert_eq!(hv["error"]["code"], "unknown_route", "HEAD /: code");
    assert_eq!(hv["error"]["type"], "invalid_request_error", "HEAD /: type");
    assert_eq!(hv["error"]["param"], Value::Null, "HEAD /: param");
    assert_eq!(
        hv["error"]["message"], "Unknown route: HEAD /",
        "HEAD /: message (method だけが GET と違う)"
    );
    assert_no_host_paths(&h.body, "HEAD /");
}

// ---------------------------------------------------------------------------
// 5. 405

fn assert_openai_error(r: &Resp, status: StatusCode, code: &str, what: &str) -> Value {
    assert_eq!(r.status, status, "{what}: status / body = {:?}", r.body);
    assert_eq!(r.content_type(), "application/json", "{what}: content-type");
    assert_common_headers(r, what);
    let v = r.json();
    let err = v
        .get("error")
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{what}: error が object でない: {v}"));
    let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["code", "message", "param", "type"], "{what}: 封筒のキー");
    assert_eq!(err["code"], code, "{what}: code");
    assert_eq!(err["type"], "invalid_request_error", "{what}: type");
    assert_eq!(err["param"], Value::Null, "{what}: param");
    let msg = err["message"]
        .as_str()
        .unwrap_or_else(|| panic!("{what}: message が文字列でない"));
    assert!(!msg.is_empty() && !msg.contains('\n'), "{what}: message: {msg:?}");
    v
}

#[tokio::test]
async fn method_not_allowed_on_meta_routes_is_clean_405() {
    let a = app();
    let cases = [
        ("POST", "/api/version"),
        ("DELETE", "/api/version"),
        ("POST", "/api/tags"),
        ("PUT", "/api/tags"),
        ("POST", "/api/ps"),
        ("DELETE", "/api/ps"),
        ("GET", "/api/show"),
    ];
    for (method, path) in cases {
        let r = send(&a, method, path, &[], "{}").await;
        let v = assert_openai_error(
            &r,
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            &format!("{method} {path}"),
        );
        let msg = v["error"]["message"].as_str().unwrap();
        assert_eq!(
            msg,
            format!("Method {method} not allowed for {path}"),
            "{method} {path}: message"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 未知 /api/*

/// ホストのパス片が本文へ漏れていないこと。
fn assert_no_host_paths(body: &str, what: &str) {
    for needle in [
        "/work/",
        "/home/",
        "/tmp/",
        "/models",
        "denno-dev2",
        "target-dev",
        "C:\\",
        ".rs:",
        "panicked at",
    ] {
        assert!(
            !body.contains(needle),
            "{what}: ホスト由来の文字列 {needle:?} が漏れた: {body:?}"
        );
    }
}

#[tokio::test]
async fn unknown_api_routes_are_404_without_host_paths() {
    let a = app();
    let paths = [
        "/api/nope",
        "/api/tags/extra",
        "/api/version/extra",
        "/api/ps/extra",
        "/api//tags",
        "/api/tags/",
        "/api/..%2Fsecret",
        "/api/%2Fetc%2Fpasswd",
    ];
    for path in paths {
        for method in ["GET", "POST", "DELETE"] {
            let r = send(&a, method, path, &[], "").await;
            let what = format!("{method} {path}");
            // 末尾スラッシュだけの既知パスは 404 (405 ではない)。
            let v = assert_openai_error(&r, StatusCode::NOT_FOUND, "unknown_route", &what);
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains(method), "{what}: message に method が無い: {msg:?}");
            assert_no_host_paths(&r.body, &what);
        }
    }
}

#[tokio::test]
async fn unknown_api_query_is_not_echoed() {
    let a = app();
    let r = get(&a, "/api/ghost?token=sk-2931-canary-9c4e7a1b2d3f&x=/work/denno-dev2").await;
    let v = assert_openai_error(&r, StatusCode::NOT_FOUND, "unknown_route", "query canary");
    let msg = v["error"]["message"].as_str().unwrap();
    assert_eq!(msg, "Unknown route: GET /api/ghost", "クエリが反射した: {msg:?}");
    assert!(!r.body.contains("sk-2931"), "資格情報形カナリアが反射");
    assert_no_host_paths(&r.body, "query canary");
}

// ---------------------------------------------------------------------------
// 7. 推論中の照会並行性

/// `forward` をゲートが開くまでブロックする (推論を確定的に「実行中」にする)。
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ps_and_tags_stay_responsive_and_accurate_during_inference() {
    let gate = Arc::new(Gate::default());
    let state = build_state(Box::new(GateModel { gate: gate.clone() }));
    let probe = state.clone();
    let a = denno_server::router(state);

    // 推論を 1 本走らせ、ワーカーが forward に入るまで待つ。
    let chat_app = a.clone();
    let chat = tokio::spawn(async move {
        send(
            &chat_app,
            "POST",
            "/api/chat",
            &[("content-type", "application/json")],
            &json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
                "options": {"temperature": 0},
            })
            .to_string(),
        )
        .await
    });

    let mut waited = 0;
    while gate.entered() == 0 {
        assert!(waited < 500, "推論が forward に入らない (5 秒)");
        tokio::time::sleep(Duration::from_millis(10)).await;
        waited += 1;
    }

    // 実行中に /api/ps と /api/tags を交互に叩く。engine lock を取っていれば
    // ここで 2 秒の期限に掛かって落ちる (実装が不変情報だけを読む証拠)。
    let mut digests = Vec::new();
    let mut quant = None;
    for round in 0..16 {
        // この時点で推論はワーカー上で実行中 (in_flight >= 1)。
        assert!(
            probe.scheduler.in_flight() >= 1,
            "round {round}: 照会中に in_flight が 0 (推論が実行中でない)"
        );
        for uri in ["/api/ps", "/api/tags"] {
            let what = format!("inference 中の {uri} round {round}");
            let r = tokio::time::timeout(Duration::from_secs(2), get(&a, uri))
                .await
                .unwrap_or_else(|_| panic!("{what}: 2 秒以内に応答しない (lock 待ち?)"));
            assert_eq!(r.status, StatusCode::OK, "{what}: {:?}", r.body);
            assert_eq!(
                r.content_type(),
                "application/json; charset=utf-8",
                "{what}: content-type"
            );
            let m = single_model(&r, &what);
            assert_eq!(m["name"], MODEL, "{what}: 常駐モデル名");
            assert_eq!(m["model"], MODEL, "{what}: model");
            let d = assert_digest(&m["digest"], &what);
            let q = assert_details(&m["details"], &what);
            if let Some(prev) = &quant {
                assert_eq!(&q, prev, "{what}: quantization_level が実行中に変化");
            }
            quant = Some(q);
            digests.push(d);
            if uri == "/api/ps" {
                assert_rfc3339_shape(
                    m["expires_at"].as_str().expect("ps expires_at"),
                    &what,
                );
                assert_eq!(m["size"], 0, "{what}: size");
                assert_eq!(m["size_vram"], 0, "{what}: size_vram");
            } else {
                assert_eq!(m["size"], 0, "{what}: size");
            }
        }
    }
    assert!(
        digests.windows(2).all(|w| w[0] == w[1]),
        "推論中に digest がぶれた: {digests:?}"
    );

    // ゲートを開いて推論を完了させ、その後も同じ状態を報告する。
    gate.release();
    let chat = tokio::time::timeout(Duration::from_secs(10), chat)
        .await
        .expect("推論が 10 秒以内に終わらない")
        .expect("推論タスクが panic");
    assert_eq!(chat.status, StatusCode::OK, "chat: {:?}", chat.body);
    let v = chat.json();
    assert_eq!(v["done"], true, "chat: done");
    assert_eq!(v["model"], MODEL, "chat: model");

    let after = single_model(&get(&a, "/api/ps").await, "完了後の ps");
    assert_eq!(after["name"], MODEL, "完了後に常駐モデルが消えた");
    assert_eq!(
        assert_digest(&after["digest"], "完了後の ps"),
        digests[0],
        "完了後に digest が変化"
    );
}
