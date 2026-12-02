//! task 3969: 補助 (非生成) エンドポイントの契約を 1 か所で固定する。
//!
//! `router()` が登録する「生成しない」経路をすべて棚卸しし、それぞれについて
//! - 正常系: 200 + JSON Content-Type + 必須トップレベルフィールド / 型
//! - 入力の端: 空プロンプト / 未知モデル / 不正 JSON / 過大ペイロード /
//!   Unicode・絵文字で 200 か 4xx (ネイティブの封筒)、500 / panic にはならない
//! - `count_tokens` は engine の tokenizer 数と完全一致
//! を検証する。dummy モデル + `tower::oneshot` の in-process で、実モデル・
//! ループバック・GPU を一切使わない。
//!
//! 対象の経路 (棚卸し結果):
//!   GET    /health                       liveness (認証不要)
//!   GET    /ready                        readiness (認証不要)
//!   GET    /metrics                      Prometheus text (認証不要)
//!   GET    /v1/models                    一覧
//!   GET    /v1/models/:id                詳細 (canonical 名 / 別名)
//!   GET    /v1/cache/stats               prefix cache 統計
//!   DELETE /v1/cache                     prefix cache 破棄
//!   POST   /v1/messages/count_tokens     Anthropic トークン数
//!   GET    /api/tags                     Ollama モデル一覧
//!   GET    /api/version                  Ollama バージョン
//!   POST   /api/show                     Ollama モデル詳細
//!   GET    /api/ps                       Ollama 常駐一覧
//! 加えて fallback が受ける未実装経路 (`/v1/embeddings` / `/v1/responses` の
//! 501) と、未知の補助経路 (404) / 未対応メソッド (405) の封筒も固定する。
#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::{ChatMessage, Engine};
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router_with_body_limit(
        state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
    )
}

fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

fn auth_app(key: &str) -> Router {
    denno_server::router_with_body_limit(
        state(Some(key)),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
    )
}

struct Reply {
    status: StatusCode,
    content_type: String,
    body: Vec<u8>,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("JSON でない ({}): {:?} ({e})", self.status, self.text()))
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// 応答が JSON で、かつ Content-Type が application/json であること。
    fn assert_json(&self, label: &str) -> Value {
        assert!(
            self.content_type
                .to_ascii_lowercase()
                .starts_with("application/json"),
            "{label}: Content-Type が JSON でない: {:?}",
            self.content_type
        );
        self.json()
    }

    /// 4xx のネイティブ封筒に message 文字列が入っていること。
    fn assert_error_envelope(&self, label: &str, key_path: &[&str]) -> Value {
        let v = self.assert_json(label);
        let mut cur = &v;
        for k in key_path {
            cur = cur.get(*k).unwrap_or_else(|| {
                panic!("{label}: 封筒に {k:?} が無い: {v}");
            });
        }
        assert!(
            cur.as_str().map(|s| !s.is_empty()).unwrap_or(false),
            "{label}: message が空 / 文字列でない: {v}"
        );
        v
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        content_type,
        body,
    }
}

async fn get(app: &Router, uri: &str) -> Reply {
    send(
        app,
        Request::builder()
            .method("GET")
            .uri(uri)
            .body(Body::empty())
            .unwrap(),
    )
    .await
}

async fn delete(app: &Router, uri: &str) -> Reply {
    send(
        app,
        Request::builder()
            .method("DELETE")
            .uri(uri)
            .body(Body::empty())
            .unwrap(),
    )
    .await
}

async fn post_raw(app: &Router, uri: &str, body: &[u8]) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_vec()))
        .unwrap();
    send(app, req).await
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> Reply {
    post_raw(app, uri, body.to_string().as_bytes()).await
}

fn assert_ok_json(r: &Reply, label: &str) -> Value {
    assert_eq!(r.status, StatusCode::OK, "{label}: body = {}", r.text());
    r.assert_json(label)
}

fn assert_not_5xx(r: &Reply, label: &str) {
    assert!(
        r.status.as_u16() < 500,
        "{label}: 500 以上を返した: {} {}",
        r.status,
        r.text()
    );
}

// ---------------------------------------------------------------------------
// 1. /health /ready /metrics (認証不要の運用経路)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_contract() {
    let app = app();
    let r = get(&app, "/health").await;
    let v = assert_ok_json(&r, "GET /health");
    // 本文はちょうど {"status":"ok"} (プローブが読む形)。
    let obj = v.as_object().expect("object でない");
    assert_eq!(obj.len(), 1, "余計なキー: {v}");
    assert_eq!(v["status"], "ok");
}

#[tokio::test]
async fn ready_contract() {
    let app = app();
    let r = get(&app, "/ready").await;
    let v = assert_ok_json(&r, "GET /ready");
    assert_eq!(v["status"], "ready");
    assert_eq!(v["ready"], true);
    assert_eq!(v["draining"], false);
    assert_eq!(v["model_loaded"], true);
    assert_eq!(v["worker_alive"], true);
    assert_eq!(v["model"], "denno-test");
    assert!(v["context_length"].as_u64().unwrap_or(0) > 0, "v = {v}");
    assert!(v["pending"].is_u64(), "v = {v}");
    assert!(v["in_flight"].is_u64(), "v = {v}");
    assert!(v["aborts"].is_object(), "v = {v}");
    assert!(v["limits"].is_object(), "v = {v}");
}

#[tokio::test]
async fn metrics_contract() {
    let app = app();
    let r = get(&app, "/metrics").await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.text());
    assert!(
        r.content_type.starts_with("text/plain"),
        "Content-Type = {:?}",
        r.content_type
    );
    let text = r.text();
    // Prometheus のテキスト形式: HELP/TYPE 行と denno_ 系メトリクス。
    assert!(
        text.contains("# TYPE denno_model_info gauge"),
        "text = {text}"
    );
    assert!(
        text.contains("denno_model_info{model=\"denno-test\"} 1"),
        "text = {text}"
    );
    assert!(
        text.contains("# TYPE denno_server_ready gauge"),
        "text = {text}"
    );
}

#[tokio::test]
async fn probes_and_metrics_do_not_require_auth() {
    let app = auth_app("secret");
    for uri in ["/health", "/ready", "/metrics"] {
        let r = get(&app, uri).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "{uri} が認証を要求した: {}",
            r.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 2. /v1/models と /v1/models/:id
// ---------------------------------------------------------------------------

#[tokio::test]
async fn models_list_contract() {
    let app = app();
    let r = get(&app, "/v1/models").await;
    let v = assert_ok_json(&r, "GET /v1/models");
    assert_eq!(v["object"], "list");
    assert!(v["has_more"].is_boolean(), "v = {v}");
    let data = v["data"].as_array().expect("data が配列でない");
    assert_eq!(data.len(), 1, "v = {v}");
    let m = &data[0];
    assert_eq!(m["id"], "denno-test");
    assert_eq!(m["object"], "model");
    assert_eq!(m["owned_by"], "denno");
    assert!(m["context_length"].as_u64().unwrap_or(0) > 0, "m = {m}");
    assert!(
        m["capabilities"]["count_tokens"].as_bool().unwrap_or(false),
        "m = {m}"
    );
    assert!(
        m["capabilities"]["ollama"].as_bool().unwrap_or(false),
        "m = {m}"
    );
}

#[tokio::test]
async fn models_detail_contract() {
    let app = app();
    let r = get(&app, "/v1/models/denno-test").await;
    let v = assert_ok_json(&r, "GET /v1/models/denno-test");
    assert_eq!(v["id"], "denno-test");
    assert_eq!(v["object"], "model");
    assert!(v["capabilities"].is_object(), "v = {v}");

    // 未知モデルは OpenAI 形式の 404。
    let r = get(&app, "/v1/models/nope").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "body = {}", r.text());
    let v = r.assert_json("unknown model");
    assert_eq!(v["error"]["type"], "invalid_request_error", "v = {v}");
    assert!(v["error"]["message"].is_string(), "v = {v}");

    // 不正 UTF-8 のパーセント表記も JSON の 400 (text/plain にしない)。
    let r = get(&app, "/v1/models/%FF").await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    r.assert_error_envelope("invalid utf-8 id", &["error", "message"]);
}

// ---------------------------------------------------------------------------
// 3. /v1/cache/stats と DELETE /v1/cache
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cache_admin_contract() {
    let app = app();
    let r = get(&app, "/v1/cache/stats").await;
    let v = assert_ok_json(&r, "GET /v1/cache/stats");
    for key in [
        "slots_used",
        "slots_capacity",
        "hits",
        "misses",
        "total_reused_tokens",
        "kv_slots",
        "kv_slots_busy",
    ] {
        assert!(v[key].is_u64(), "{key} が非負整数でない: {v}");
    }
    assert!(
        v["hit_rate"].is_f64() || v["hit_rate"].is_u64(),
        "hit_rate: {v}"
    );

    let r = delete(&app, "/v1/cache").await;
    let v = assert_ok_json(&r, "DELETE /v1/cache");
    for key in ["flushed", "slots_used", "slots_capacity"] {
        assert!(v[key].is_u64(), "{key} が非負整数でない: {v}");
    }
    // 破棄後の stats は 0 件 (空のストアを 0 予算化して戻すだけ)。
    let r = get(&app, "/v1/cache/stats").await;
    let v = assert_ok_json(&r, "GET /v1/cache/stats (after flush)");
    assert_eq!(v["slots_used"], 0, "v = {v}");
}

// ---------------------------------------------------------------------------
// 4. Ollama 照会系 (/api/tags, /api/version, /api/show, /api/ps)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_tags_and_version_contract() {
    let app = app();
    let r = get(&app, "/api/tags").await;
    let v = assert_ok_json(&r, "GET /api/tags");
    let models = v["models"].as_array().expect("models が配列でない");
    assert_eq!(models.len(), 1, "v = {v}");
    let m = &models[0];
    assert_eq!(m["name"], "denno-test");
    assert_eq!(m["model"], "denno-test");
    assert!(m["modified_at"].is_string(), "m = {m}");
    assert!(m["size"].is_u64(), "m = {m}");
    assert!(m["digest"].is_string(), "m = {m}");
    assert!(m["details"].is_object(), "m = {m}");

    let r = get(&app, "/api/version").await;
    let v = assert_ok_json(&r, "GET /api/version");
    assert!(
        v["version"]
            .as_str()
            .map(|s| !s.is_empty())
            .unwrap_or(false),
        "v = {v}"
    );
}

#[tokio::test]
async fn ollama_show_contract() {
    let app = app();
    let r = post_json(&app, "/api/show", &json!({"model": "denno-test"})).await;
    let v = assert_ok_json(&r, "POST /api/show");
    for key in [
        "license",
        "modelfile",
        "parameters",
        "template",
        "details",
        "model_info",
        "capabilities",
    ] {
        assert!(v.get(key).is_some(), "{key} が無い: {v}");
    }
    assert!(v["details"].is_object(), "v = {v}");
    assert!(v["model_info"].is_object(), "v = {v}");
    assert!(v["capabilities"].is_array(), "v = {v}");
    // 旧クライアントの `name` でも同じ本文。
    let r = post_json(&app, "/api/show", &json!({"name": "denno-test"})).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.text());

    // 空ボディ / model 欠落は 400、未知モデルは 404。すべて {"error": "..."}。
    for (label, body) in [
        ("空ボディ", b"".to_vec()),
        ("model 欠落", br#"{}"#.to_vec()),
        ("空文字 model", br#"{"model":""}"#.to_vec()),
    ] {
        let r = post_raw(&app, "/api/show", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text());
        r.assert_error_envelope(label, &["error"]);
    }
    let r = post_json(&app, "/api/show", &json!({"model": "no-such-model"})).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "body = {}", r.text());
    r.assert_error_envelope("未知モデル", &["error"]);
    // トップレベル配列は Ollama (Go) と同じく 400。
    let r = post_raw(&app, "/api/show", br#"["denno-test"]"#).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    r.assert_error_envelope("配列ボディ", &["error"]);
    // 不正 JSON も 400 の {"error": ...}。
    let r = post_raw(&app, "/api/show", b"{not json").await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    r.assert_error_envelope("不正 JSON", &["error"]);
}

#[tokio::test]
async fn ollama_ps_contract() {
    let app = app();
    let r = get(&app, "/api/ps").await;
    let v = assert_ok_json(&r, "GET /api/ps");
    let models = v["models"].as_array().expect("models が配列でない");
    assert_eq!(models.len(), 1, "v = {v}");
    let m = &models[0];
    assert_eq!(m["name"], "denno-test");
    assert_eq!(m["model"], "denno-test");
    assert!(m["size"].is_u64(), "m = {m}");
    assert!(m["size_vram"].is_u64(), "m = {m}");
    assert!(m["digest"].is_string(), "m = {m}");
    assert!(m["expires_at"].is_string(), "m = {m}");
}

// ---------------------------------------------------------------------------
// 5. POST /v1/messages/count_tokens
// ---------------------------------------------------------------------------

fn count_body(messages: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": messages,
        "thinking": "off",
    })
}

async fn count_tokens(r: &Reply) -> u64 {
    assert_eq!(r.status, StatusCode::OK, "count_tokens body = {}", r.text());
    let v = r.assert_json("count_tokens");
    let obj = v.as_object().expect("object でない");
    assert_eq!(obj.len(), 1, "余計なキー: {v}");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が非負整数でない: {v}"))
}

#[tokio::test]
async fn count_tokens_matches_engine_tokenizer() {
    // 同じ state から router を組む (engine と HTTP が同じ tokenizer を見る)。
    let state = state(None);
    let app = denno_server::router_with_body_limit(
        state.clone(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        16 * 1024 * 1024,
    );

    // engine の tokenizer で直接数えた値と HTTP の応答を突き合わせる。
    // thinking=off / tools 無し / system 無し なので正規化は恒等。
    let engine_count = {
        let g = state.engine.lock().unwrap();
        g.count_prompt_tokens(
            None,
            &[ChatMessage {
                role: "user".to_string(),
                content: "t0 t1 t2".to_string(),
            }],
            None,
            Some(false),
        )
        .unwrap()
    };
    let r = post_json(
        &app,
        "/v1/messages/count_tokens",
        &count_body(json!([{"role": "user", "content": "t0 t1 t2"}])),
    )
    .await;
    let n = count_tokens(&r).await;
    assert_eq!(n as usize, engine_count, "engine tokenizer と一致しない");

    // system 付きも engine 側の数え方と一致する。
    let engine_count = {
        let g = state.engine.lock().unwrap();
        g.count_prompt_tokens(
            Some("t1 t2"),
            &[ChatMessage {
                role: "user".to_string(),
                content: "t0".to_string(),
            }],
            None,
            Some(false),
        )
        .unwrap()
    };
    let mut body = count_body(json!([{"role": "user", "content": "t0"}]));
    body["system"] = json!("t1 t2");
    let r = post_json(&app, "/v1/messages/count_tokens", &body).await;
    let n = count_tokens(&r).await;
    assert_eq!(
        n as usize, engine_count,
        "system 付きで engine と一致しない"
    );
}

#[tokio::test]
async fn count_tokens_edge_inputs() {
    let app = app();

    // 空文字 / Unicode / 絵文字は 200 (数えられる入力)。
    for content in ["", "日本語 の テキスト", "🙂🚀 emoji と t0"] {
        let r = post_json(
            &app,
            "/v1/messages/count_tokens",
            &count_body(json!([{"role": "user", "content": content}])),
        )
        .await;
        count_tokens(&r).await;
    }

    // messages 空 / 欠落 / 未知モデル / 不正 JSON は 4xx の Anthropic 封筒。
    let r = post_json(&app, "/v1/messages/count_tokens", &count_body(json!([]))).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    let v = r.assert_json("messages 空");
    assert_eq!(v["type"], "error");
    assert!(v["error"]["type"].is_string(), "v = {v}");
    assert!(v["error"]["message"].is_string(), "v = {v}");

    let mut body = count_body(json!([{"role": "user", "content": "t0"}]));
    body["model"] = json!("no-such-model");
    let r = post_json(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "body = {}", r.text());
    let v = r.assert_json("未知モデル");
    assert_eq!(v["type"], "error");
    assert!(v["error"]["message"].is_string(), "v = {v}");

    let r = post_raw(&app, "/v1/messages/count_tokens", b"{not json").await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.text());
    let v = r.assert_json("不正 JSON");
    assert_eq!(v["type"], "error");
    assert!(v["error"]["message"].is_string(), "v = {v}");
}

#[tokio::test]
async fn count_tokens_oversized_body_is_413() {
    let app = app_with_body_limit(512);
    // 上限を明確に超える本文 (1 MiB の文字列)。
    let mut body = count_body(json!([{"role": "user", "content": "t0"}]));
    body["messages"][0]["content"] = json!("t0".repeat(1024 * 1024 / 2));
    let r = post_raw(
        &app,
        "/v1/messages/count_tokens",
        body.to_string().as_bytes(),
    )
    .await;
    assert_eq!(
        r.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "body = {}",
        r.text()
    );
    // /v1/messages/* は Anthropic 封筒。
    let v = r.assert_json("413");
    assert_eq!(v["type"], "error");
    assert!(v["error"]["message"].is_string(), "v = {v}");
}

// ---------------------------------------------------------------------------
// 6. 未実装 / 未知 / 未対応メソッドの封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unimplemented_openai_aux_routes_return_501() {
    let app = app();
    for uri in ["/v1/embeddings", "/v1/embeddings/", "/v1/responses"] {
        let r = post_json(&app, uri, &json!({"model": "denno-test"})).await;
        assert_eq!(r.status, StatusCode::NOT_IMPLEMENTED, "{uri}: {}", r.text());
        let v = r.assert_json(uri);
        assert_eq!(v["error"]["type"], "api_error", "{uri}: {v}");
        assert_eq!(v["error"]["code"], "not_implemented", "{uri}: {v}");
        assert!(v["error"]["message"].is_string(), "{uri}: {v}");
    }
}

#[tokio::test]
async fn unknown_and_wrong_method_aux_routes_use_json_envelopes() {
    let app = app();

    // 未知の補助経路は OpenAI 形式の 404。
    for uri in ["/v1/audio/transcriptions", "/v1/tokenize", "/api/embed"] {
        let r = get(&app, uri).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{uri}: {}", r.text());
        let v = r.assert_json(uri);
        assert!(v["error"]["message"].is_string(), "{uri}: {v}");
        assert!(v["error"]["type"].is_string(), "{uri}: {v}");
    }

    // 補助経路への未対応メソッドは 405 + JSON 封筒。
    for (method, uri) in [
        ("GET", "/v1/messages/count_tokens"),
        ("POST", "/v1/cache/stats"),
        ("POST", "/api/version"),
        ("DELETE", "/api/tags"),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        let r = send(&app, req).await;
        assert_eq!(
            r.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {uri}: {}",
            r.text()
        );
        let v = r.assert_json(&format!("{method} {uri}"));
        assert!(v["error"]["message"].is_string(), "{v}");
    }
}

// ---------------------------------------------------------------------------
// 7. 認証: 補助経路のうち保護されるもの / されないもの
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_is_enforced_on_protected_aux_routes() {
    let app = auth_app("secret");

    let protected: Vec<(&str, &str)> = vec![
        ("GET", "/v1/models"),
        ("GET", "/v1/models/denno-test"),
        ("GET", "/v1/cache/stats"),
        ("DELETE", "/v1/cache"),
        ("GET", "/api/tags"),
        ("GET", "/api/version"),
        ("GET", "/api/ps"),
    ];
    for (method, uri) in protected {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        let r = send(&app, req).await;
        assert_eq!(
            r.status,
            StatusCode::UNAUTHORIZED,
            "{method} {uri}: {}",
            r.text()
        );
        let v = r.assert_json(uri);
        // 封筒は経路のプロトコルに従う: Ollama は {"error": "..."}、
        // Anthropic / OpenAI は {"error": {"message": ...}}。
        let msg_ok = v["error"]
            .as_str()
            .map(|s| !s.is_empty())
            .unwrap_or_else(|| {
                v["error"]["message"]
                    .as_str()
                    .map(|s| !s.is_empty())
                    .unwrap_or(false)
            });
        assert!(msg_ok, "{uri}: エラー本文が空: {v}");
    }

    // POST の補助経路も 401。
    for (uri, body) in [
        (
            "/v1/messages/count_tokens",
            count_body(json!([{"role": "user", "content": "t0"}])),
        ),
        ("/api/show", json!({"model": "denno-test"})),
    ] {
        let r = post_json(&app, uri, &body).await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{uri}: {}", r.text());
        r.assert_json(uri);
    }

    // 正しいトークンなら通る (x-api-key / Bearer の両方)。
    let req = Request::builder()
        .method("GET")
        .uri("/api/tags")
        .header("x-api-key", "secret")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&app, req).await.status, StatusCode::OK);
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("authorization", "Bearer secret")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&app, req).await.status, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 8. どの補助経路も 500 / panic に落ちない (端入力の掃引)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn aux_routes_never_500_on_hostile_inputs() {
    let app = app();

    let bodies: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\"str\"".to_vec(),
        b"{}".to_vec(),
        b"{not json".to_vec(),
        b"{\"model\":123}".to_vec(),
        b"{\"model\":\"\\u0000bad\"}".to_vec(),
        json!({"model": "🙂", "messages": [{"role": "user", "content": "🚀"}]})
            .to_string()
            .into_bytes(),
        vec![b'x'; 100_000],
    ];

    for uri in ["/v1/messages/count_tokens", "/api/show"] {
        for (i, body) in bodies.iter().enumerate() {
            let r = post_raw(&app, uri, body).await;
            assert_not_5xx(&r, &format!("POST {uri} case {i}"));
        }
    }

    // GET 系も未知のクエリ・パスで 500 にしない。
    for uri in [
        "/health?probe=1",
        "/ready?x=%FF",
        "/v1/models?limit=abc",
        "/v1/cache/stats?all=1",
        "/api/tags?x=1",
        "/api/version?x=1",
        "/api/ps?x=1",
    ] {
        let r = get(&app, uri).await;
        assert_not_5xx(&r, uri);
    }
}
