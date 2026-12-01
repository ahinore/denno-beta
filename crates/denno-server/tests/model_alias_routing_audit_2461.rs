//! task 2461: モデル名・別名解決の横断監査。
//!
//! `/v1/models` が公表する別名 (canonical 名 / `model_id` / その最終セグメント /
//! `model_dir` / `DENNO_MODEL_ALIASES`) が、生成・照会の各プロトコルで同じように
//! 解決されるかを固定する。
//!
//! 対象:
//! - `GET /v1/models` (一覧と `aliases`)
//! - `GET /v1/models/:id`
//! - `POST /v1/messages`
//! - `POST /v1/chat/completions`
//! - `POST /api/chat`
//! - `POST /api/show`
//!
//! 監査で見つけた不一致と、その扱い:
//! - Ollama 経路 (`/api/chat` / `/api/show`) の照合は canonical 名だけを見ており、
//!   `/v1/models` が `aliases` として公表している別名を 404 にしていた。
//!   同じ 1 プロセス 1 モデルなので `openai::model_matches` に揃えた
//!   (`src/ollama.rs::check_model`)。これで 5 経路とも別名を受ける。
//! - 空モデルの扱いはプロトコルで異なる (意図的な差として固定):
//!   OpenAI (`/v1/chat/completions`) と Ollama (`/api/chat`) は空 = 既定モデル、
//!   Anthropic (`/v1/messages`) は 404 (`model:  not found`)、
//!   `/api/show` は 400 (`model: required`)。Anthropic の `model` は必須で、
//!   Ollama の show も必須という各仕様に合わせている。
//! - パーセントデコードは URL パスにだけ効く。JSON ボディの `model` は
//!   文字列そのままなので `%2F` は `/` にならない (パス経由だけが 200)。
//! - 前後の空白は task 3004 で全経路 trim に統一した (`model_matches` が
//!   照合前に trim する)。それまでは `/api/show` だけが trim していた。
//!
//! `DENNO_MODEL_ALIASES` はプロセス全体に効くため、環境変数を触るテストは
//! このファイル内で [`ENV_LOCK`] を取って直列化し、終了時に必ず消す。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";

/// 環境変数を触るテストを 1 本ずつに絞るためのロック。
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct Resp {
    status: StatusCode,
    content_type: Option<String>,
    body: Value,
}

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let mut info = EngineInfo::from_engine(&engine.lock().unwrap());
    info.model_dir = MODEL_DIR.to_string();
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: MODEL_ID.to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

async fn send(app: &Router, method: &str, uri: &str, body: String) -> Resp {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp {
        status,
        content_type,
        body,
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, String::new()).await
}

async fn post(app: &Router, uri: &str, body: Value) -> Resp {
    send(app, "POST", uri, body.to_string()).await
}

fn aliases_of(body: &Value) -> Vec<String> {
    body["aliases"]
        .as_array()
        .expect("aliases が配列でない")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

/// 内部情報 (ソースパス・panic 文言) を本文に漏らしていないこと。
fn assert_no_internal_leak(resp: &Resp) {
    let text = resp.body.to_string();
    for leak in [".rs:", "panicked", "src/"] {
        assert!(!text.contains(leak), "内部情報が漏れている: {text}");
    }
}

/// Anthropic 形式の 404 封筒 (`{"type":"error","error":{"type","message"}}`)。
fn assert_anthropic_not_found(resp: &Resp, requested: &str) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.body);
    assert!(
        resp.content_type
            .as_deref()
            .unwrap_or("")
            .starts_with("application/json"),
        "content-type = {:?}",
        resp.content_type
    );
    assert_eq!(resp.body["type"], "error", "body = {}", resp.body);
    let err = &resp.body["error"];
    assert_eq!(err["type"], "not_found_error", "error = {err}");
    let msg = err["message"].as_str().unwrap_or("");
    assert!(msg.contains(requested), "message = {msg}");
    assert!(msg.contains("not found"), "message = {msg}");
    // Anthropic 封筒は type / message の 2 フィールドだけ。
    let mut keys: Vec<&str> = err
        .as_object()
        .expect("error がオブジェクトでない")
        .keys()
        .map(|k| k.as_str())
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["message", "type"], "error = {err}");
    assert_no_internal_leak(resp);
}

/// OpenAI 形式の 404 封筒 (`{"error":{message,type,param,code}}`)。
fn assert_openai_not_found(resp: &Resp, requested: &str) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.body);
    assert!(
        resp.content_type
            .as_deref()
            .unwrap_or("")
            .starts_with("application/json"),
        "content-type = {:?}",
        resp.content_type
    );
    let err = &resp.body["error"];
    let mut keys: Vec<&str> = err
        .as_object()
        .expect("error がオブジェクトでない")
        .keys()
        .map(|k| k.as_str())
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["code", "message", "param", "type"], "error = {err}");
    assert_eq!(err["type"], "invalid_request_error", "error = {err}");
    assert_eq!(err["code"], Value::Null, "error = {err}");
    assert_eq!(err["param"], Value::Null, "error = {err}");
    let msg = err["message"].as_str().unwrap_or("");
    assert!(msg.contains(requested), "message = {msg}");
    assert_no_internal_leak(resp);
}

/// Ollama 形式の 404 封筒 (`{"error":"model '...' not found, try pulling it first"}`)。
fn assert_ollama_not_found(resp: &Resp, requested: &str) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.body);
    assert!(
        resp.content_type
            .as_deref()
            .unwrap_or("")
            .starts_with("application/json"),
        "content-type = {:?}",
        resp.content_type
    );
    let keys: Vec<&str> = resp
        .body
        .as_object()
        .expect("本文がオブジェクトでない")
        .keys()
        .map(|k| k.as_str())
        .collect();
    assert_eq!(keys, ["error"], "body = {}", resp.body);
    let msg = resp.body["error"].as_str().unwrap_or("");
    assert!(msg.contains(requested), "message = {msg}");
    assert!(msg.contains("not found"), "message = {msg}");
    assert!(msg.contains("try pulling it first"), "message = {msg}");
    assert_no_internal_leak(resp);
}

// ---------------------------------------------------------------------------
// 別名の公表と解決 (canonical + model_id + 最終セグメント + model_dir)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn catalog_publishes_aliases_and_each_one_resolves_by_id() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 環境変数は明示的に消す (テストプロセスの外から残っていても揺れないように)。
    std::env::remove_var("DENNO_MODEL_ALIASES");
    let app = app();

    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.body);
    assert_eq!(list.body["object"], "list");
    assert_eq!(list.body["has_more"], false);
    let entry = &list.body["data"][0];
    assert_eq!(entry["id"], CANONICAL, "entry = {entry}");
    // 既定別名の順序: model_id → 最終セグメント → model_dir。canonical は含めない。
    assert_eq!(
        aliases_of(entry),
        [
            MODEL_ID.to_string(),
            MODEL_TAIL.to_string(),
            MODEL_DIR.to_string()
        ],
        "entry = {entry}"
    );

    // canonical と全別名が `/v1/models/:id` で同じ本文に解決する。
    for (uri, label) in [
        (format!("/v1/models/{CANONICAL}"), CANONICAL),
        // `/` を含む別名はパーセントエンコードして 1 セグメントで渡す。
        (
            "/v1/models/Qwen%2FQwen2.5-0.5B-Instruct".to_string(),
            MODEL_ID,
        ),
        (format!("/v1/models/{MODEL_TAIL}"), MODEL_TAIL),
        (format!("/v1/models/{MODEL_DIR}"), MODEL_DIR),
    ] {
        let resp = get(&app, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}: body = {}", resp.body);
        assert_eq!(resp.body["id"], CANONICAL, "{label}: body = {}", resp.body);
        assert_eq!(resp.body["model_id"], MODEL_ID, "{label}");
    }
}

#[tokio::test]
async fn chat_completions_accepts_canonical_and_every_alias() {
    let app = app();
    for name in [CANONICAL, MODEL_ID, MODEL_TAIL, MODEL_DIR] {
        let resp = post(
            &app,
            "/v1/chat/completions",
            json!({
                "model": name,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": false,
            }),
        )
        .await;
        assert_eq!(resp.status, StatusCode::OK, "{name}: body = {}", resp.body);
        assert_eq!(resp.body["object"], "chat.completion", "{name}");
        assert_eq!(
            resp.body["model"], CANONICAL,
            "{name}: body = {}",
            resp.body
        );
        assert!(
            resp.body["choices"]
                .as_array()
                .is_some_and(|a| !a.is_empty()),
            "{name}: body = {}",
            resp.body
        );
    }
}

#[tokio::test]
async fn messages_accepts_canonical_and_every_alias() {
    let app = app();
    for name in [CANONICAL, MODEL_ID, MODEL_TAIL, MODEL_DIR] {
        let resp = post(
            &app,
            "/v1/messages",
            json!({
                "model": name,
                "max_tokens": 8,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(resp.status, StatusCode::OK, "{name}: body = {}", resp.body);
        assert_eq!(resp.body["type"], "message", "{name}: body = {}", resp.body);
        assert_eq!(
            resp.body["model"], CANONICAL,
            "{name}: body = {}",
            resp.body
        );
    }
}

#[tokio::test]
async fn ollama_chat_and_show_accept_canonical_and_every_alias() {
    let app = app();
    for name in [CANONICAL, MODEL_ID, MODEL_TAIL, MODEL_DIR] {
        let chat = post(
            &app,
            "/api/chat",
            json!({
                "model": name,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            }),
        )
        .await;
        assert_eq!(chat.status, StatusCode::OK, "{name}: body = {}", chat.body);
        assert_eq!(
            chat.body["model"], CANONICAL,
            "{name}: body = {}",
            chat.body
        );
        assert_eq!(chat.body["done"], true, "{name}: body = {}", chat.body);
        assert_eq!(chat.body["message"]["role"], "assistant", "{name}");

        let show = post(&app, "/api/show", json!({"model": name})).await;
        assert_eq!(show.status, StatusCode::OK, "{name}: body = {}", show.body);
        assert_eq!(
            show.body["model_info"]["general.name"], CANONICAL,
            "{name}: body = {}",
            show.body
        );
    }
}

// ---------------------------------------------------------------------------
// 未知モデル: 全経路で 404、封筒だけがプロトコルごとに違う
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_model_is_404_on_every_protocol_with_its_own_envelope() {
    let app = app();
    const UNKNOWN: &str = "nope-not-a-model";

    let by_id = get(&app, &format!("/v1/models/{UNKNOWN}")).await;
    assert_openai_not_found(&by_id, UNKNOWN);

    let chat = post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": UNKNOWN,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }),
    )
    .await;
    assert_openai_not_found(&chat, UNKNOWN);

    let msg = post(
        &app,
        "/v1/messages",
        json!({
            "model": UNKNOWN,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_anthropic_not_found(&msg, UNKNOWN);

    let o_chat = post(
        &app,
        "/api/chat",
        json!({
            "model": UNKNOWN,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
        }),
    )
    .await;
    assert_ollama_not_found(&o_chat, UNKNOWN);

    let show = post(&app, "/api/show", json!({"model": UNKNOWN})).await;
    assert_ollama_not_found(&show, UNKNOWN);
}

// ---------------------------------------------------------------------------
// 大文字小文字: 全経路でバイト一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn name_matching_is_case_sensitive_on_every_protocol() {
    let app = app();
    // canonical を大文字化 / model_id のセグメントだけ小文字化 / model_dir を大文字化。
    // `/` を含む名前はパスでは `%2F` にエンコードする (生の `/` は別ルート)。
    for (bad, path_seg) in [
        ("DENNO-TEST", "DENNO-TEST"),
        ("Qwen/qwen2.5-0.5B-Instruct", "Qwen%2Fqwen2.5-0.5B-Instruct"),
        ("QWEN-TEST-DIR", "QWEN-TEST-DIR"),
    ] {
        let by_id = get(&app, &format!("/v1/models/{path_seg}")).await;
        assert_openai_not_found(&by_id, bad);

        let chat = post(
            &app,
            "/v1/chat/completions",
            json!({
                "model": bad,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
            }),
        )
        .await;
        assert_openai_not_found(&chat, bad);

        let msg = post(
            &app,
            "/v1/messages",
            json!({
                "model": bad,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_anthropic_not_found(&msg, bad);

        let o_chat = post(
            &app,
            "/api/chat",
            json!({
                "model": bad,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            }),
        )
        .await;
        assert_ollama_not_found(&o_chat, bad);

        let show = post(&app, "/api/show", json!({"model": bad})).await;
        assert_ollama_not_found(&show, bad);
    }
}

// ---------------------------------------------------------------------------
// パーセントエンコードはパスだけ / ボディは文字列そのまま
// ---------------------------------------------------------------------------

#[tokio::test]
async fn percent_encoding_applies_to_path_not_json_body() {
    let app = app();
    // パス: `%2F` は復号されて `/` になり、model_id に一致する。
    let path = get(&app, "/v1/models/Qwen%2FQwen2.5-0.5B-Instruct").await;
    assert_eq!(path.status, StatusCode::OK, "body = {}", path.body);
    assert_eq!(path.body["id"], CANONICAL);

    // ボディ: 同じ綴りは復号されないので未知モデル。
    let encoded = post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "Qwen%2FQwen2.5-0.5B-Instruct",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }),
    )
    .await;
    assert_openai_not_found(&encoded, "Qwen%2FQwen2.5-0.5B-Instruct");

    let show = post(
        &app,
        "/api/show",
        json!({"model": "Qwen%2FQwen2.5-0.5B-Instruct"}),
    )
    .await;
    assert_ollama_not_found(&show, "Qwen%2FQwen2.5-0.5B-Instruct");

    // ボディは生の `/` をそのまま渡すのが正しい (エンコード不要)。
    let raw = post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }),
    )
    .await;
    assert_eq!(raw.status, StatusCode::OK, "body = {}", raw.body);
}

// ---------------------------------------------------------------------------
// 空モデルと空白の扱い (プロトコルごとの意図的な差)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_model_defaults_on_openai_and_ollama_chat_only() {
    let app = app();

    // OpenAI chat: 空は「未指定」= 既定モデル。
    let chat = post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }),
    )
    .await;
    assert_eq!(chat.status, StatusCode::OK, "body = {}", chat.body);
    assert_eq!(chat.body["model"], CANONICAL);

    // Ollama chat: 空は既定モデル。
    let o_chat = post(
        &app,
        "/api/chat",
        json!({
            "model": "",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
        }),
    )
    .await;
    assert_eq!(o_chat.status, StatusCode::OK, "body = {}", o_chat.body);
    assert_eq!(o_chat.body["model"], CANONICAL);

    // Anthropic: `model` は必須なので空は 404 (400 ではない)。
    let msg = post(
        &app,
        "/v1/messages",
        json!({
            "model": "",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(msg.status, StatusCode::NOT_FOUND, "body = {}", msg.body);
    assert_eq!(msg.body["error"]["type"], "not_found_error");
    assert!(msg.body["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("not found"));

    // Ollama show: 未指定は 400 (`model: required`)。
    let show = send(&app, "POST", "/api/show", String::new()).await;
    assert_eq!(show.status, StatusCode::BAD_REQUEST, "body = {}", show.body);
    assert_eq!(show.body["error"], "model: required");
}

#[tokio::test]
async fn surrounding_space_is_trimmed_on_every_protocol() {
    let app = app();

    // /api/show は前後の空白を落として照合する。
    let show = post(&app, "/api/show", json!({"model": " denno-test "})).await;
    assert_eq!(show.status, StatusCode::OK, "body = {}", show.body);
    assert_eq!(show.body["model_info"]["general.name"], CANONICAL);

    // task 3004: `/v1/models/:id` も同じ規則で trim する (`%20` は空白に復号)。
    let by_id = get(&app, "/v1/models/%20denno-test%20").await;
    assert_eq!(by_id.status, StatusCode::OK, "body = {}", by_id.body);
    assert_eq!(by_id.body["id"], CANONICAL);

    // 名前の途中の空白は区別したまま (trim は前後だけ)。
    let inner = get(&app, "/v1/models/denno%20-test").await;
    assert_openai_not_found(&inner, "denno -test");
}

// ---------------------------------------------------------------------------
// DENNO_MODEL_ALIASES は全経路に効く
// ---------------------------------------------------------------------------

#[tokio::test]
async fn env_aliases_resolve_on_every_protocol() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // target 無し / canonical 向け / 他モデル向け (無視される) を混ぜる。
    std::env::set_var(
        "DENNO_MODEL_ALIASES",
        "swift,fast=denno-test,ghost=other-model",
    );
    let app = app();

    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.body);
    let aliases = aliases_of(&list.body["data"][0]);
    assert!(
        aliases.contains(&"swift".to_string()),
        "aliases = {aliases:?}"
    );
    assert!(
        aliases.contains(&"fast".to_string()),
        "aliases = {aliases:?}"
    );
    // 他モデル向けの別名は公表しない。
    assert!(
        !aliases.contains(&"ghost".to_string()),
        "aliases = {aliases:?}"
    );

    // 環境変数の別名は 5 経路すべてで同じモデルに解決する。
    let by_id = get(&app, "/v1/models/swift").await;
    assert_eq!(by_id.status, StatusCode::OK, "body = {}", by_id.body);
    assert_eq!(by_id.body["id"], CANONICAL);

    let chat = post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }),
    )
    .await;
    assert_eq!(chat.status, StatusCode::OK, "body = {}", chat.body);
    assert_eq!(chat.body["model"], CANONICAL);

    let msg = post(
        &app,
        "/v1/messages",
        json!({
            "model": "swift",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(msg.status, StatusCode::OK, "body = {}", msg.body);
    assert_eq!(msg.body["model"], CANONICAL);

    let o_chat = post(
        &app,
        "/api/chat",
        json!({
            "model": "swift",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
        }),
    )
    .await;
    assert_eq!(o_chat.status, StatusCode::OK, "body = {}", o_chat.body);
    assert_eq!(o_chat.body["model"], CANONICAL);

    let show = post(&app, "/api/show", json!({"model": "fast"})).await;
    assert_eq!(show.status, StatusCode::OK, "body = {}", show.body);
    assert_eq!(show.body["model_info"]["general.name"], CANONICAL);

    // 公表していない `ghost` は全経路で 404。
    let ghost = post(&app, "/api/show", json!({"model": "ghost"})).await;
    assert_ollama_not_found(&ghost, "ghost");

    std::env::remove_var("DENNO_MODEL_ALIASES");
}
