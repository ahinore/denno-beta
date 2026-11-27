//! task 2091: Ollama 照会系 (`/api/tags` / `/api/show` / `/api/ps` /
//! `/api/version`) のメタデータ契約と、`/api/chat` / `/api/generate` の
//! NDJSON フレーミングの監査。
//!
//! 既存の `ollama_meta_1511` (正常系の形) / `ollama_show_ps_996` /
//! `ollama_show_ps_edge_1269` (show/ps の境界) / `ollama_ndjson_audit_1841`
//! (`options` 境界とフレーミング) とは重ならない角度で、**ワイヤ契約を
//! エンドポイント横断で 1 枚に固定する**:
//!
//! - メタデータ 4 経路の応答は `application/json`、封筒は成功時トップレベル
//!   1 キー (`models` / `version`) だけ。要素のキー集合は固定 (増減は破壊変更)。
//! - `details` は 3 経路 (tags / show / ps) で完全一致し、`digest` も一致。
//!   `model_info` の数値は起動時の `EngineInfo` と一致する。
//! - モデル名の誤りは経路ごとに正しい封筒: 未指定 / 空 / 空白 / 型違い /
//!   壊れた JSON は 400、未知名 (タグ付き含む) は 404。どちらも
//!   `{"error": "<string>"}` の 1 キーだけで、本文は JSON。
//! - `tags` / `ps` / `version` はモデル名を受け取らない (`?model=` や本体を
//!   無視して常に 200)。
//! - NDJSON: 生バイトが UTF-8 で、改行は `\n` のみ (`\r` 無し)、空行なし、
//!   各行が単体 JSON、`done: true` は最終行の 1 回だけ。フレームのキー集合は
//!   chat / generate で固定。`created_at` は全フレームで同一。
//! - 最終行の数値は非負整数で、`load_duration` / `prompt_eval_duration` は 0、
//!   `eval_duration == total_duration`、カウンタは非ストリームと一致。
//! - 生成途中の engine エラーは `{"error": ...}` 1 行で閉じ、`done: true` を
//!   出さない (成功時だけ done で終わる)。
//!
//! dummy モデル + dummy / tool トークナイザで決定的。sleep 無し。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_tokenizer, tool_tokenizer, DummyModel, ScriptModel, DUMMY_CONTEXT, DUMMY_EOS,
    DUMMY_VOCAB, TOOL_VOCAB,
};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state_with_key(engine: Engine, api_key: Option<&str>) -> Arc<AppState> {
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_of(engine: Engine) -> (Router, Arc<AppState>) {
    let state = state_with_key(engine, None);
    (denno_server::router(state.clone()), state)
}

fn app_with_key(engine: Engine, key: &str) -> Router {
    denno_server::router(state_with_key(engine, Some(key)))
}

fn dummy_engine() -> Engine {
    Engine::from_parts(
        Box::new(DummyModel),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    )
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn script_engine(script: &[&str]) -> Engine {
    let ids: Vec<u32> = script.iter().map(|p| tid(p)).collect();
    Engine::from_parts(
        Box::new(ScriptModel::new(ids, tid("t1"))),
        tool_tokenizer().unwrap(),
        MODEL,
        None,
    )
}

/// 3 回目の forward で失敗するモデル。生成途中のエラー経路を作る。
struct FailAfter {
    calls: usize,
    fail_at: usize,
}

impl Model for FailAfter {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.calls += 1;
        if self.calls >= self.fail_at {
            anyhow::bail!("synthetic engine failure");
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[1] = 5.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

fn failing_engine(fail_at: usize) -> Engine {
    Engine::from_parts(
        Box::new(FailAfter { calls: 0, fail_at }),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    )
}

// ---------------------------------------------------------------------------
// 送信ヘルパ
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    bytes: Vec<u8>,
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

    fn header_count(&self, name: &str) -> usize {
        self.headers.get_all(name).iter().count()
    }

    /// Ollama 封筒 `{"error": "<string>"}` を検査してメッセージを返す。
    fn error_message(&self) -> String {
        assert!(
            self.content_type().starts_with("application/json"),
            "エラー応答が JSON でない: {}",
            self.content_type()
        );
        let v = self.json();
        let obj = v
            .as_object()
            .unwrap_or_else(|| panic!("エラー本文が object でない: {v}"));
        assert_eq!(obj.len(), 1, "error 以外のキーが混ざっている: {v}");
        let msg = v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error が文字列でない: {v}"));
        assert!(!msg.is_empty(), "error が空: {v}");
        msg.to_string()
    }
}

async fn send(app: &Router, method: &str, uri: &str, extra: &[(&str, &str)], body: &str) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    for (k, v) in extra {
        builder = builder.header(*k, *v);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    let body = String::from_utf8_lossy(&bytes).to_string();
    Resp {
        status,
        headers,
        bytes,
        body,
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], "").await
}

async fn post_json(app: &Router, uri: &str, body: &str) -> Resp {
    send(
        app,
        "POST",
        uri,
        &[(header::CONTENT_TYPE.as_str(), "application/json")],
        body,
    )
    .await
}

fn sorted_keys(v: &Value) -> Vec<String> {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("オブジェクトでない: {v}"));
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    keys.sort_unstable();
    keys
}

/// キー集合を昇順で比較する。
fn assert_keys(v: &Value, expected: &[&str], what: &str) {
    let mut expected: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
    expected.sort_unstable();
    assert_eq!(sorted_keys(v), expected, "{what}: {v}");
}

fn assert_json_ok(r: &Resp, what: &str) {
    assert_eq!(r.status, StatusCode::OK, "{what}: {}", r.body);
    assert!(
        r.content_type().starts_with("application/json"),
        "{what}: content-type = {}",
        r.content_type()
    );
    assert!(r.headers.get("server").is_none(), "{what}: server ヘッダ");
    assert!(
        r.headers.get("x-powered-by").is_none(),
        "{what}: x-powered-by ヘッダ"
    );
    assert_eq!(
        r.header_count("x-request-id"),
        1,
        "{what}: x-request-id の数"
    );
}

fn assert_rfc3339_utc_secs(s: &str, what: &str) {
    let b = s.as_bytes();
    assert_eq!(s.len(), 20, "{what} の長さが違う: {s}");
    for (i, c) in [
        (4, b'-'),
        (7, b'-'),
        (10, b'T'),
        (13, b':'),
        (16, b':'),
        (19, b'Z'),
    ] {
        assert_eq!(b[i], c, "{what} の形が違う: {s}");
    }
    assert!(
        s.chars().all(|c| c.is_ascii_digit() || "-:TZ".contains(c)),
        "{what} に非 ASCII 文字: {s}"
    );
}

/// セマンティックバージョン (`X.Y.Z` + 任意の prerelease / build)。
fn assert_semverish(s: &str, what: &str) {
    let core = s.split(['-', '+']).next().unwrap_or("");
    let parts: Vec<&str> = core.split('.').collect();
    assert_eq!(parts.len(), 3, "{what} が X.Y.Z でない: {s}");
    for p in parts {
        assert!(
            !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()),
            "{what} の数値部分が不正: {s}"
        );
    }
}

// ---------------------------------------------------------------------------
// NDJSON の厳密分解
// ---------------------------------------------------------------------------

fn ndjson_strict(r: &Resp) -> Vec<Value> {
    let raw =
        std::str::from_utf8(&r.bytes).unwrap_or_else(|e| panic!("応答バイトが不正な UTF-8: {e}"));
    assert!(raw.ends_with('\n'), "末尾が改行でない: {raw:?}");
    assert!(!raw.ends_with("\n\n"), "末尾に空行がある: {raw:?}");
    assert!(!raw.contains('\r'), "CR が混ざっている: {raw:?}");
    assert_eq!(
        raw.matches('\n').count(),
        raw.lines().count(),
        "空行が混ざっている: {raw:?}"
    );
    raw.lines()
        .map(|l| {
            assert!(!l.is_empty(), "空行がある: {raw:?}");
            assert!(l.starts_with('{'), "行が JSON object で始まらない: {l:?}");
            assert!(l.ends_with('}'), "行が JSON object で終わらない: {l:?}");
            let v: Value = serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"));
            assert!(v.is_object(), "行が object でない: {l:?}");
            v
        })
        .collect()
}

fn text_of(uri: &str, v: &Value) -> String {
    let t = if uri == "/api/chat" {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    };
    t.unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}"))
        .to_string()
}

fn body_for(uri: &str, stream: Option<bool>) -> Value {
    let mut v = if uri == "/api/chat" {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "options": {"temperature": 0},
        })
    } else {
        json!({
            "model": MODEL,
            "prompt": "hello",
            "options": {"temperature": 0},
        })
    };
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

const URIS: [&str; 2] = ["/api/chat", "/api/generate"];

// ---------------------------------------------------------------------------
// 1. メタデータ 4 経路のワイヤ契約
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metadata_endpoints_have_the_standard_shapes() {
    let (app, state) = app_of(dummy_engine());

    // /api/tags
    let tags = get(&app, "/api/tags").await;
    assert_json_ok(&tags, "tags");
    let tv = tags.json();
    assert_keys(&tv, &["models"], "tags のトップレベル");
    let models = tv["models"].as_array().expect("models が配列でない");
    assert_eq!(models.len(), 1, "{tv}");
    let tm = &models[0];
    assert_keys(
        tm,
        &["details", "digest", "model", "modified_at", "name", "size"],
        "tags 要素のキー集合",
    );
    assert_eq!(tm["name"], MODEL);
    assert_eq!(tm["model"], MODEL);
    assert_eq!(tm["size"], 0);
    assert_rfc3339_utc_secs(tm["modified_at"].as_str().unwrap(), "tags.modified_at");

    // /api/show
    let show = post_json(&app, "/api/show", &json!({"model": MODEL}).to_string()).await;
    assert_json_ok(&show, "show");
    let sv = show.json();
    assert_keys(
        &sv,
        &[
            "capabilities",
            "details",
            "license",
            "model_info",
            "modified_at",
            "modelfile",
            "parameters",
            "template",
        ],
        "show のトップレベル",
    );
    assert_eq!(sv["license"], "");
    assert_eq!(sv["parameters"], "");
    assert_eq!(sv["template"], "");
    assert_eq!(sv["capabilities"], json!(["completion"]));
    assert!(
        sv["modelfile"].as_str().unwrap().contains(MODEL),
        "modelfile にモデル名が無い: {sv}"
    );
    assert_rfc3339_utc_secs(sv["modified_at"].as_str().unwrap(), "show.modified_at");
    let mi = sv["model_info"]
        .as_object()
        .expect("model_info が object でない");
    assert_eq!(mi["general.architecture"], json!("denno"));
    assert_eq!(mi["general.name"], json!(MODEL));
    assert_eq!(mi["denno.context_length"], json!(state.info.context));
    assert_eq!(mi["denno.block_count"], json!(state.info.layers));
    assert_eq!(mi["denno.kv_slot_count"], json!(state.info.slots));
    assert_eq!(mi["denno.quantization"], json!(state.info.quant));

    // /api/ps
    let ps = get(&app, "/api/ps").await;
    assert_json_ok(&ps, "ps");
    let pv = ps.json();
    assert_keys(&pv, &["models"], "ps のトップレベル");
    let pm = &pv["models"].as_array().unwrap()[0];
    assert_keys(
        pm,
        &[
            "details",
            "digest",
            "expires_at",
            "model",
            "name",
            "size",
            "size_vram",
        ],
        "ps 要素のキー集合",
    );
    assert_eq!(pm["name"], MODEL);
    assert_eq!(pm["model"], MODEL);
    assert_eq!(pm["size"], 0);
    assert_eq!(pm["size_vram"], 0);
    let expires = pm["expires_at"].as_str().unwrap();
    assert_rfc3339_utc_secs(expires, "ps.expires_at");
    assert!(
        expires > tm["modified_at"].as_str().unwrap(),
        "expires_at が過去: {pm}"
    );

    // /api/version
    let ver = get(&app, "/api/version").await;
    assert_json_ok(&ver, "version");
    let vv = ver.json();
    assert_keys(&vv, &["version"], "version のトップレベル");
    assert_semverish(vv["version"].as_str().unwrap(), "version");
    // 2 回呼んでも同じ (プロセス定数)。
    let ver2 = get(&app, "/api/version").await.json();
    assert_eq!(ver2, vv, "version が毎回変わる");
}

#[tokio::test]
async fn details_and_digest_are_identical_across_tags_show_ps() {
    let (app, state) = app_of(dummy_engine());

    let tags = get(&app, "/api/tags").await.json()["models"][0].clone();
    let show = post_json(&app, "/api/show", &json!({"model": MODEL}).to_string())
        .await
        .json();
    let ps = get(&app, "/api/ps").await.json()["models"][0].clone();

    assert_eq!(
        tags["details"], show["details"],
        "tags と show の details が違う"
    );
    assert_eq!(
        tags["details"], ps["details"],
        "tags と ps の details が違う"
    );
    // show は Ollama と同じく digest を持たない。
    assert!(
        show.get("digest").is_none(),
        "show に digest がある: {show}"
    );
    assert_eq!(tags["digest"], ps["digest"], "tags と ps の digest が違う");

    let details = tags["details"]
        .as_object()
        .expect("details が object でない");
    assert_keys(
        &tags["details"],
        &[
            "families",
            "family",
            "format",
            "parameter_size",
            "parent_model",
            "quantization_level",
        ],
        "details のキー集合",
    );
    assert_eq!(details["parent_model"], json!(""));
    assert_eq!(details["format"], json!("gguf"));
    assert_eq!(details["family"], json!("denno"));
    assert_eq!(details["families"], json!(["denno"]));
    assert_eq!(details["parameter_size"], json!(""));
    // 量子化ラベルは起動時の EngineInfo と一致する。
    assert_eq!(details["quantization_level"], json!(state.info.quant));

    let digest = tags["digest"].as_str().unwrap();
    assert_eq!(digest.len(), 64, "digest = {digest}");
    assert!(
        digest.chars().all(|c| c.is_ascii_hexdigit()),
        "digest が hex でない: {digest}"
    );
}

#[tokio::test]
async fn metadata_endpoints_ignore_model_selection_and_bodies() {
    let (app, _) = app_of(dummy_engine());

    // 照会系はモデル名を受け取らない: クエリや本体があっても常に 200。
    for uri in ["/api/tags", "/api/version", "/api/ps"] {
        for q in ["", "?model=no-such-model", "?name=no-such-model", "?model="] {
            let r = get(&app, &format!("{uri}{q}")).await;
            assert_eq!(r.status, StatusCode::OK, "{uri}{q}: {}", r.body);
        }
        let r = send(
            &app,
            "GET",
            uri,
            &[(header::CONTENT_TYPE.as_str(), "application/json")],
            r#"{"model":"no-such-model"}"#,
        )
        .await;
        assert_eq!(r.status, StatusCode::OK, "{uri} + 本体: {}", r.body);
    }
}

// ---------------------------------------------------------------------------
// 2. モデル名の誤りとエラー封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn show_missing_or_malformed_model_is_400_with_single_key_envelope() {
    let (app, _) = app_of(dummy_engine());
    let bodies = [
        "",
        "{}",
        "null",
        "[]",
        "\"x\"",
        "42",
        "{",
        r#"{"model":null}"#,
        r#"{"model":""}"#,
        r#"{"model":"   "}"#,
        r#"{"name":null}"#,
        r#"{"name":""}"#,
        r#"{"model":123}"#,
        r#"{"model":["denno-test"]}"#,
        r#"{"model":{"name":"denno-test"}}"#,
        r#"{"model":true}"#,
    ];
    for b in bodies {
        let r = post_json(&app, "/api/show", b).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "body={b:?}: {}", r.body);
        let msg = r.error_message();
        assert!(!msg.is_empty(), "body={b:?}: error が空");
    }
    // 失敗の後でも照会系は通る (状態が壊れていない)。
    let r = get(&app, "/api/tags").await;
    assert_json_ok(&r, "tags after errors");
}

#[tokio::test]
async fn show_unknown_model_is_404_with_single_key_envelope() {
    let (app, _) = app_of(dummy_engine());
    for b in [
        json!({"model": "no-such-model"}),
        json!({"model": "denno-test:latest"}),
        json!({"name": "no-such-model"}),
        json!({"model": "DENNO-TEST"}),
    ] {
        let r = post_json(&app, "/api/show", &b.to_string()).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{b}: {}", r.body);
        let msg = r.error_message();
        assert!(msg.contains("not found"), "{b}: {msg}");
        let asked = b["model"].as_str().or(b["name"].as_str()).unwrap();
        assert!(
            msg.contains(asked),
            "{b}: メッセージにモデル名が無い: {msg}"
        );
    }
}

#[tokio::test]
async fn show_trims_whitespace_and_prefers_model_over_name() {
    let (app, _) = app_of(dummy_engine());

    for b in [
        json!({"model": "  denno-test  "}),
        json!({"name": "\tdenno-test\n"}),
        json!({"model": " denno-test ", "name": "no-such-model"}),
        json!({"model": "denno-test", "name": "no-such-model"}),
    ] {
        let r = post_json(&app, "/api/show", &b.to_string()).await;
        assert_json_ok(&r, &format!("show {b}"));
        let v = r.json();
        assert_eq!(v["model_info"]["general.name"], json!(MODEL), "{b}: {v}");
    }
}

// ---------------------------------------------------------------------------
// 3. 認証 (4 経路とも同じ封筒)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_metadata_route_is_behind_auth_with_the_same_envelope() {
    let calls: [(&str, &str); 4] = [
        ("GET", "/api/tags"),
        ("GET", "/api/version"),
        ("GET", "/api/ps"),
        ("POST", "/api/show"),
    ];
    let show_body = json!({"model": MODEL}).to_string();

    for (method, uri) in calls {
        let app = app_with_key(dummy_engine(), "secret");
        let body = if uri == "/api/show" {
            show_body.as_str()
        } else {
            ""
        };
        let r = send(&app, method, uri, &[], body).await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{uri}: {}", r.body);
        let msg = r.error_message();
        assert!(!msg.is_empty(), "{uri}: error が空");

        // 誤キーも同じ。
        let r = send(
            &app,
            method,
            uri,
            &[(header::AUTHORIZATION.as_str(), "Bearer wrong")],
            body,
        )
        .await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{uri}: {}", r.body);
        let _ = r.error_message();

        // 正しいキー (両形式) は通る。
        let r = send(
            &app,
            method,
            uri,
            &[(header::AUTHORIZATION.as_str(), "Bearer secret")],
            body,
        )
        .await;
        assert_json_ok(&r, &format!("{uri} bearer"));
        let r = send(&app, method, uri, &[("x-api-key", "secret")], body).await;
        assert_json_ok(&r, &format!("{uri} x-api-key"));
    }
}

// ---------------------------------------------------------------------------
// 4. NDJSON フレーミング (バイトレベル)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ndjson_frames_are_single_objects_with_one_final_done() {
    for uri in URIS {
        let (app, _) = app_of(script_engine(&["t1", "t2", "t3", "eos"]));
        let r = post_json(&app, uri, &body_for(uri, None).to_string()).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        assert_eq!(
            r.content_type(),
            "application/x-ndjson",
            "{uri}: Content-Type = {}",
            r.content_type()
        );

        let lines = ndjson_strict(&r);
        assert!(lines.len() >= 2, "{uri}: フレーム数: {:?}", r.body);
        let (last, head) = lines.split_last().unwrap();
        assert_eq!(last["done"], json!(true), "{uri} 最終行: {last}");
        assert!(
            head.iter().all(|l| l["done"] == json!(false)),
            "{uri}: done=true が最終行以外にある: {:?}",
            r.body
        );
        assert_eq!(
            lines.iter().filter(|l| l["done"] == json!(true)).count(),
            1,
            "{uri}: done=true が 1 回でない"
        );

        // created_at は全フレームで同一 (1 応答 1 時刻)。
        let created = lines[0]["created_at"].as_str().unwrap().to_string();
        assert_rfc3339_utc_secs(&created, "created_at");
        for l in &lines {
            assert_eq!(l["model"], json!(MODEL), "{uri}: model: {l}");
            assert_eq!(l["created_at"], json!(created), "{uri}: created_at: {l}");
        }

        // 本文フレームのキー集合は固定 (timing を混ぜない)。
        for l in head {
            if uri == "/api/chat" {
                assert_keys(
                    l,
                    &["created_at", "done", "message", "model"],
                    "chat 途中フレーム",
                );
                assert_eq!(l["message"]["role"], json!("assistant"), "{uri}: {l}");
            } else {
                assert_keys(
                    l,
                    &["created_at", "done", "model", "response"],
                    "generate 途中フレーム",
                );
            }
            assert!(
                l.get("done_reason").is_none(),
                "{uri}: 途中に done_reason: {l}"
            );
        }

        // 最終行は本文が空で、全 timing / カウンタを持つ。
        assert_eq!(text_of(uri, last), "", "{uri} 最終行: {last}");
        let mut keys: Vec<String> = sorted_keys(last);
        let body_key = if uri == "/api/chat" {
            "message"
        } else {
            "response"
        };
        keys.retain(|k| k != body_key);
        assert_eq!(
            keys,
            vec![
                "created_at",
                "done",
                "done_reason",
                "eval_count",
                "eval_duration",
                "load_duration",
                "model",
                "prompt_eval_count",
                "prompt_eval_duration",
                "total_duration"
            ],
            "{uri} 最終行のキー集合: {last}"
        );
        for k in [
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
        ] {
            assert!(last[k].is_u64(), "{uri}: {k} が非負整数でない: {last}");
        }
        assert_eq!(last["load_duration"], json!(0), "{uri}: {last}");
        assert_eq!(last["prompt_eval_duration"], json!(0), "{uri}: {last}");
        assert_eq!(
            last["eval_duration"], last["total_duration"],
            "{uri}: eval_duration != total_duration: {last}"
        );
        assert!(last["eval_count"].as_u64().unwrap() > 0, "{uri}: {last}");
        let reason = last["done_reason"].as_str().unwrap();
        assert!(reason == "stop" || reason == "length", "{uri}: {reason}");
    }
}

#[tokio::test]
async fn stream_true_and_default_have_the_same_framing() {
    for uri in URIS {
        let mut frames = Vec::new();
        for stream in [None, Some(true)] {
            let (app, _) = app_of(script_engine(&["t1", "t2", "eos"]));
            let r = post_json(&app, uri, &body_for(uri, stream).to_string()).await;
            assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
            let lines = ndjson_strict(&r);
            let (last, head) = lines.split_last().unwrap();
            let text: String = head.iter().map(|l| text_of(uri, l)).collect();
            frames.push((
                text,
                last["eval_count"].clone(),
                last["prompt_eval_count"].clone(),
                last["done_reason"].clone(),
                head.len(),
            ));
        }
        assert_eq!(frames[0], frames[1], "{uri}: 既定と stream:true が違う");
    }
}

#[tokio::test]
async fn streamed_text_and_counters_match_the_non_stream_response() {
    for uri in URIS {
        let (app, _) = app_of(script_engine(&["t1", "t2", "t3", "eos"]));
        let r = post_json(&app, uri, &body_for(uri, None).to_string()).await;
        let lines = ndjson_strict(&r);
        let (last, head) = lines.split_last().unwrap();
        let streamed: String = head.iter().map(|l| text_of(uri, l)).collect();
        assert!(!streamed.is_empty(), "{uri}: ストリーム本文が空");

        let (app, _) = app_of(script_engine(&["t1", "t2", "t3", "eos"]));
        let r2 = post_json(&app, uri, &body_for(uri, Some(false)).to_string()).await;
        assert_eq!(r2.status, StatusCode::OK, "{uri}: {}", r2.body);
        assert!(
            r2.content_type().starts_with("application/json"),
            "{uri}: 非ストリームが JSON でない: {}",
            r2.content_type()
        );
        // 非ストリーム本文は 1 個の JSON object で、末尾に改行を足さない。
        assert!(
            !r2.body.ends_with('\n'),
            "{uri}: 非ストリームに末尾改行: {:?}",
            r2.body
        );
        let v2 = r2.json();
        assert_eq!(v2["done"], json!(true), "{uri}: {v2}");
        assert_eq!(text_of(uri, &v2), streamed, "{uri}: 連結本文が違う");
        assert_eq!(v2["eval_count"], last["eval_count"], "{uri}: eval_count");
        assert_eq!(
            v2["prompt_eval_count"], last["prompt_eval_count"],
            "{uri}: prompt_eval_count"
        );
        assert_eq!(v2["done_reason"], last["done_reason"], "{uri}: done_reason");
        assert_eq!(v2["load_duration"], json!(0), "{uri}: {v2}");
        assert_eq!(v2["prompt_eval_duration"], json!(0), "{uri}: {v2}");
        assert_eq!(
            v2["eval_duration"], v2["total_duration"],
            "{uri}: eval_duration != total_duration: {v2}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 生成途中のエラーは 1 行の封筒で閉じ、done を出さない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn mid_stream_engine_error_closes_with_one_error_line_and_no_done() {
    for uri in URIS {
        let (app, _) = app_of(failing_engine(3));
        let r = post_json(&app, uri, &body_for(uri, None).to_string()).await;
        // ヘッダは送信済みなので 200 のまま、本文でエラーを伝える。
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        assert_eq!(r.content_type(), "application/x-ndjson", "{uri}");

        let lines = ndjson_strict(&r);
        let (last, head) = lines.split_last().unwrap();
        // 途中まで本文が出ている (少なくとも 1 フレーム)。
        assert!(!head.is_empty(), "{uri}: 本文フレームが無い: {:?}", r.body);
        assert!(
            head.iter().all(|l| l["done"] == json!(false)),
            "{uri}: 途中フレーム: {:?}",
            r.body
        );
        // 最終行は error 封筒 1 キーだけで、done / timing を持たない。
        assert_keys(last, &["error"], "{uri} 最終行");
        assert!(last["error"].as_str().is_some(), "{uri}: {last}");
        assert!(last.get("done").is_none(), "{uri}: error 行に done: {last}");
        assert_eq!(
            lines.iter().filter(|l| l["done"] == json!(true)).count(),
            0,
            "{uri}: エラーなのに done=true がある"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. ストリーミング要求の検証エラーは NDJSON ではなく JSON 封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn streaming_validation_errors_stay_plain_json() {
    for uri in URIS {
        let (app, _) = app_of(script_engine(&["t1", "eos"]));
        let mut body = body_for(uri, Some(true));
        body["model"] = json!("no-such-model");
        let r = post_json(&app, uri, &body.to_string()).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{uri}: {}", r.body);
        assert!(
            r.content_type().starts_with("application/json"),
            "{uri}: {}",
            r.content_type()
        );
        let msg = r.error_message();
        assert!(msg.contains("not found"), "{uri}: {msg}");
        assert_eq!(r.body.lines().count(), 1, "{uri}: 本文が 1 行でない");
    }
}
