//! task 3004: モデル名の正規化と別名衝突の境界テスト。
//!
//! 対象は OpenAI (`/v1/models/:id`, `/v1/chat/completions`)、Anthropic
//! (`/v1/messages`)、Ollama (`/api/chat`, `/api/show`)。1 プロセス 1 モデルなので
//! 「一致する / しない」はバイト一致 (前後の空白だけは task 3004 で trim に統一)
//! と決め、応答の `model` は常に canonical 名を返す契約を固定する。
//!
//! 見つけて直した不具合:
//! - 前後の空白を trim していたのは `/api/show` だけだった。`model_matches` が
//!   照合前に trim するようにして全経路を揃えた。
//! - 404 本文が要求されたモデル名をそのまま反射していた。10 KiB の名前は
//!   応答を肥大させ、制御文字はログ行を壊す。`sanitize_model_label` で
//!   資格情報を伏せ、制御文字を可視化し、[`denno_server::MAX_MODEL_LABEL_CHARS`]
//!   文字で切るようにした。
//!
//! `DENNO_MODEL_ALIASES` はプロセス全体に効くため、触るテストは [`ENV_LOCK`] で
//! 直列化し、終了時に必ず消す。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, MAX_MODEL_LABEL_CHARS};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct Resp {
    status: StatusCode,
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
    assert!(
        resp.headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .starts_with("application/json"),
        "JSON 以外の content-type: {:?}",
        resp.headers().get(header::CONTENT_TYPE)
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp { status, body }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, String::new()).await
}

async fn post(app: &Router, uri: &str, body: Value) -> Resp {
    send(app, "POST", uri, body.to_string()).await
}

async fn openai_chat(app: &Router, model: &str) -> Resp {
    post(
        app,
        "/v1/chat/completions",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stream": false,
        }),
    )
    .await
}

async fn anthropic_messages(app: &Router, model: &str) -> Resp {
    post(
        app,
        "/v1/messages",
        json!({
            "model": model,
            "max_tokens": 8,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await
}

async fn ollama_chat(app: &Router, model: &str) -> Resp {
    post(
        app,
        "/api/chat",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
        }),
    )
    .await
}

/// 404 本文からプロトコル別のメッセージ文字列を取り出す。
fn error_message(route: &str, body: &Value) -> String {
    match route {
        "openai" | "anthropic" => body["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("{route}: message が無い: {body}"))
            .to_string(),
        "ollama" => body["error"]
            .as_str()
            .unwrap_or_else(|| panic!("{route}: error が文字列でない: {body}"))
            .to_string(),
        other => panic!("未知の route: {other}"),
    }
}

/// 未知モデルは全経路 404 で、封筒の形はプロトコルごとのまま。
fn assert_not_found(route: &str, resp: &Resp) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "{route}: body = {}", resp.body);
    match route {
        "openai" => {
            assert_eq!(resp.body["error"]["type"], "invalid_request_error");
            assert_eq!(resp.body["error"]["code"], Value::Null);
            assert_eq!(resp.body["error"]["param"], Value::Null);
        }
        "anthropic" => {
            assert_eq!(resp.body["type"], "error");
            assert_eq!(resp.body["error"]["type"], "not_found_error");
            let mut keys: Vec<&str> = resp.body["error"]
                .as_object()
                .expect("error がオブジェクトでない")
                .keys()
                .map(|k| k.as_str())
                .collect();
            keys.sort_unstable();
            assert_eq!(keys, ["message", "type"], "anthropic: {}", resp.body);
        }
        "ollama" => {
            let keys: Vec<&str> = resp
                .body
                .as_object()
                .expect("本文がオブジェクトでない")
                .keys()
                .map(|k| k.as_str())
                .collect();
            assert_eq!(keys, ["error"], "ollama: {}", resp.body);
        }
        other => panic!("未知の route: {other}"),
    }
}

// ---------------------------------------------------------------------------
// 1. canonical 名の完全一致 (バイト一致)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn exact_model_id_matching_is_byte_exact_on_every_protocol() {
    let app = app();

    // 完全一致は全経路 200。
    assert_eq!(
        get(&app, &format!("/v1/models/{CANONICAL}")).await.status,
        StatusCode::OK
    );
    assert_eq!(openai_chat(&app, CANONICAL).await.status, StatusCode::OK);
    assert_eq!(anthropic_messages(&app, CANONICAL).await.status, StatusCode::OK);
    assert_eq!(ollama_chat(&app, CANONICAL).await.status, StatusCode::OK);
    assert_eq!(
        post(&app, "/api/show", json!({"model": CANONICAL})).await.status,
        StatusCode::OK
    );

    // 前方一致・後方一致・大文字小文字・途中の空白は一致しない。
    // パスは URI なので空白を `%20` にエンコードした綴りで渡す。
    for (bad, path_seg) in [
        ("denno", "denno"),
        ("denno-test-2", "denno-test-2"),
        ("DENNO-TEST", "DENNO-TEST"),
        ("Denno-Test", "Denno-Test"),
        ("denno test", "denno%20test"),
    ] {
        let by_id = get(&app, &format!("/v1/models/{path_seg}")).await;
        assert_not_found("openai", &by_id);

        let chat = openai_chat(&app, bad).await;
        assert_not_found("openai", &chat);
        assert!(error_message("openai", &chat.body).contains("not found"));

        let msg = anthropic_messages(&app, bad).await;
        assert_not_found("anthropic", &msg);
        assert!(error_message("anthropic", &msg.body).contains("not found"));

        let o_chat = ollama_chat(&app, bad).await;
        assert_not_found("ollama", &o_chat);
        assert!(error_message("ollama", &o_chat.body).contains("try pulling it first"));

        let show = post(&app, "/api/show", json!({"model": bad})).await;
        assert_not_found("ollama", &show);
    }

    // ゼロ幅スペースは trim では落ちない (本文経路で確認)。
    let zwsp = "denno-test\u{200b}";
    for resp in [
        openai_chat(&app, zwsp).await,
        anthropic_messages(&app, zwsp).await,
        ollama_chat(&app, zwsp).await,
    ] {
        assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.body);
    }
}

// ---------------------------------------------------------------------------
// 2. 設定された別名の解決
// ---------------------------------------------------------------------------

#[tokio::test]
async fn configured_aliases_resolve_on_every_protocol() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var(
        "DENNO_MODEL_ALIASES",
        " swift , fast=denno-test , ghost=other-model",
    );
    let app = app();

    for alias in ["swift", "fast"] {
        let by_id = get(&app, &format!("/v1/models/{alias}")).await;
        assert_eq!(by_id.status, StatusCode::OK, "{alias}: {}", by_id.body);
        assert_eq!(by_id.body["id"], CANONICAL, "{alias}");

        assert_eq!(openai_chat(&app, alias).await.status, StatusCode::OK, "{alias}");
        assert_eq!(
            anthropic_messages(&app, alias).await.status,
            StatusCode::OK,
            "{alias}"
        );
        assert_eq!(ollama_chat(&app, alias).await.status, StatusCode::OK, "{alias}");
        assert_eq!(
            post(&app, "/api/show", json!({"model": alias})).await.status,
            StatusCode::OK,
            "{alias}"
        );
    }

    // 他モデル向け (`target` 不一致) の別名は公表も解決もしない。
    let ghost = ollama_chat(&app, "ghost").await;
    assert_not_found("ollama", &ghost);
    let ghost_show = post(&app, "/api/show", json!({"model": "ghost"})).await;
    assert_not_found("ollama", &ghost_show);
    let list = get(&app, "/v1/models").await;
    let aliases: Vec<&str> = list.body["data"][0]["aliases"]
        .as_array()
        .expect("aliases が配列でない")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(!aliases.contains(&"ghost"), "aliases = {aliases:?}");

    std::env::remove_var("DENNO_MODEL_ALIASES");
}

// ---------------------------------------------------------------------------
// 3. 別名の衝突: canonical / 重複 / 既定別名との衝突
// ---------------------------------------------------------------------------

#[tokio::test]
async fn alias_collisions_are_deduplicated_and_canonical_is_excluded() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // canonical そのもの、重複、既定別名 (model_id / model_dir) との衝突を混ぜる。
    std::env::set_var(
        "DENNO_MODEL_ALIASES",
        "denno-test,Qwen/Qwen2.5-0.5B-Instruct,swift,swift,qwen-test-dir",
    );
    let app = app();

    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.body);
    let aliases: Vec<String> = list.body["data"][0]["aliases"]
        .as_array()
        .expect("aliases が配列でない")
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();

    // canonical は別名に含めない。
    assert!(
        !aliases.iter().any(|a| a == CANONICAL),
        "aliases = {aliases:?}"
    );
    // 同じ綴りは 1 回だけ (順序は model_id → 最終セグメント → model_dir → env)。
    assert_eq!(
        aliases,
        [
            MODEL_ID.to_string(),
            MODEL_TAIL.to_string(),
            MODEL_DIR.to_string(),
            "swift".to_string(),
        ],
        "aliases = {aliases:?}"
    );
    assert_eq!(aliases.iter().filter(|a| *a == "swift").count(), 1);

    // 衝突していても解決は canonical に集約される。
    for name in [CANONICAL, MODEL_ID, MODEL_TAIL, MODEL_DIR, "swift"] {
        let chat = openai_chat(&app, name).await;
        assert_eq!(chat.status, StatusCode::OK, "{name}: {}", chat.body);
        assert_eq!(chat.body["model"], CANONICAL, "{name}: {}", chat.body);
    }

    std::env::remove_var("DENNO_MODEL_ALIASES");
}

// ---------------------------------------------------------------------------
// 4. 前後の空白 (task 3004 で全経路 trim に統一)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn surrounding_whitespace_is_trimmed_on_every_protocol() {
    let app = app();
    let padded = "  denno-test  ";
    let tabbed = "\tdenno-test\n";

    for name in [padded, tabbed] {
        assert_eq!(openai_chat(&app, name).await.status, StatusCode::OK, "{name:?}");
        assert_eq!(
            anthropic_messages(&app, name).await.status,
            StatusCode::OK,
            "{name:?}"
        );
        assert_eq!(ollama_chat(&app, name).await.status, StatusCode::OK, "{name:?}");
        assert_eq!(
            post(&app, "/api/show", json!({"model": name})).await.status,
            StatusCode::OK,
            "{name:?}"
        );
    }

    // パスも同じ規則 (`%20` / `%09` は復号されて前後の空白になる)。
    let by_id = get(&app, "/v1/models/%20denno-test%20").await;
    assert_eq!(by_id.status, StatusCode::OK, "body = {}", by_id.body);
    assert_eq!(by_id.body["id"], CANONICAL);

    // 空白だけのモデルは「未指定」: OpenAI / Ollama chat は既定モデル、
    // Anthropic は `model` 必須なので 404、`/api/show` は 400。
    let blank = "   ";
    assert_eq!(openai_chat(&app, blank).await.status, StatusCode::OK);
    assert_eq!(ollama_chat(&app, blank).await.status, StatusCode::OK);
    let msg = anthropic_messages(&app, blank).await;
    assert_eq!(msg.status, StatusCode::NOT_FOUND, "body = {}", msg.body);
    let show = post(&app, "/api/show", json!({"model": blank})).await;
    assert_eq!(show.status, StatusCode::BAD_REQUEST, "body = {}", show.body);
    assert_eq!(show.body["error"], "model: required");
}

// ---------------------------------------------------------------------------
// 5. 空の `model: ""` はプロトコル契約どおり
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_model_follows_each_protocol_contract() {
    let app = app();

    // OpenAI chat / completions: 空 = 既定モデル。
    let chat = openai_chat(&app, "").await;
    assert_eq!(chat.status, StatusCode::OK, "body = {}", chat.body);
    assert_eq!(chat.body["model"], CANONICAL);
    let completion = post(&app, "/v1/completions", json!({"model": "", "prompt": "hi", "max_tokens": 8})).await;
    assert_eq!(completion.status, StatusCode::OK, "body = {}", completion.body);
    assert_eq!(completion.body["model"], CANONICAL);

    // Ollama chat: 空 = 既定モデル。
    let o_chat = ollama_chat(&app, "").await;
    assert_eq!(o_chat.status, StatusCode::OK, "body = {}", o_chat.body);
    assert_eq!(o_chat.body["model"], CANONICAL);

    // Anthropic: `model` は必須なので 404 (400 ではない)。
    let msg = anthropic_messages(&app, "").await;
    assert_not_found("anthropic", &msg);
    assert!(error_message("anthropic", &msg.body).contains("not found"));

    // `/api/show`: 未指定は 400 `model: required` (入力は反射しない)。
    let show = send(&app, "POST", "/api/show", String::new()).await;
    assert_eq!(show.status, StatusCode::BAD_REQUEST, "body = {}", show.body);
    assert_eq!(show.body["error"], "model: required");
}

// ---------------------------------------------------------------------------
// 6. 10 KiB のモデル名は本文で切り詰める
// ---------------------------------------------------------------------------

#[tokio::test]
async fn huge_model_name_is_truncated_in_error_bodies() {
    let app = app();
    let huge = "m".repeat(10 * 1024);
    assert_eq!(huge.len(), 10240);

    let by_id = get(&app, &format!("/v1/models/{huge}")).await;
    assert_not_found("openai", &by_id);
    let chat = openai_chat(&app, &huge).await;
    assert_not_found("openai", &chat);
    let msg = anthropic_messages(&app, &huge).await;
    assert_not_found("anthropic", &msg);
    let o_chat = ollama_chat(&app, &huge).await;
    assert_not_found("ollama", &o_chat);
    let show = post(&app, "/api/show", json!({"model": huge})).await;
    assert_not_found("ollama", &show);

    for (route, resp) in [
        ("openai", &by_id),
        ("openai", &chat),
        ("anthropic", &msg),
        ("ollama", &o_chat),
        ("ollama", &show),
    ] {
        let text = error_message(route, &resp.body);
        assert!(
            text.len() < 200,
            "{route}: エラー本文が長すぎる ({} bytes): {text}",
            text.len()
        );
        assert!(text.contains("..."), "{route}: 省略記号が無い: {text}");
        assert!(
            !text.contains(&huge),
            "{route}: 10 KiB の名前をそのまま反射している"
        );
    }

    // 切り詰め幅は公開定数どおり (名前部分は MAX + "...")。
    let label = denno_server::sanitize_model_label(&huge);
    assert_eq!(label.chars().count(), MAX_MODEL_LABEL_CHARS + 3);
    assert!(label.ends_with("..."));
}

// ---------------------------------------------------------------------------
// 7. 制御文字と資格情報は本文で無害化する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn control_chars_and_credentials_are_sanitized_in_errors() {
    let app = app();
    let evil = "evil\nname\twith\u{7}bell\u{0}nul";

    for (route, resp) in [
        ("openai", openai_chat(&app, evil).await),
        ("anthropic", anthropic_messages(&app, evil).await),
        ("ollama", ollama_chat(&app, evil).await),
        ("ollama", post(&app, "/api/show", json!({"model": evil})).await),
    ] {
        assert_not_found(route, &resp);
        let text = error_message(route, &resp.body);
        // 生の制御文字が 1 つも残らない。
        assert!(
            !text.chars().any(|c| c.is_control()),
            "{route}: 生の制御文字が残る: {text:?}"
        );
        assert!(text.contains("\\n"), "{route}: {text}");
        assert!(text.contains("\\t"), "{route}: {text}");
        assert!(text.contains("\\u{7}"), "{route}: {text}");
        assert!(text.contains("\\u{0}"), "{route}: {text}");
    }

    // 資格情報の形をした名前は伏せる (通常の識別子は変えない)。
    let secret = "sk-1234567890abcdefghij";
    let chat = openai_chat(&app, secret).await;
    assert_not_found("openai", &chat);
    let text = error_message("openai", &chat.body);
    assert!(text.contains("<redacted>"), "{text}");
    assert!(!text.contains("1234567890"), "{text}");

    assert_eq!(denno_server::sanitize_model_label(CANONICAL), CANONICAL);
    assert_eq!(denno_server::sanitize_model_label("a b"), "a b");
}

// ---------------------------------------------------------------------------
// 8. 応答の `model` は常に canonical (別名・空白付きでも)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn response_model_field_is_canonical_on_every_protocol() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("DENNO_MODEL_ALIASES", "swift");
    let app = app();

    for requested in [CANONICAL, MODEL_ID, MODEL_DIR, "  swift  "] {
        let chat = openai_chat(&app, requested).await;
        assert_eq!(chat.status, StatusCode::OK, "{requested}: {}", chat.body);
        assert_eq!(chat.body["object"], "chat.completion");
        assert_eq!(chat.body["model"], CANONICAL, "{requested}: {}", chat.body);

        let msg = anthropic_messages(&app, requested).await;
        assert_eq!(msg.status, StatusCode::OK, "{requested}: {}", msg.body);
        assert_eq!(msg.body["type"], "message");
        assert_eq!(msg.body["model"], CANONICAL, "{requested}: {}", msg.body);

        let o_chat = ollama_chat(&app, requested).await;
        assert_eq!(o_chat.status, StatusCode::OK, "{requested}: {}", o_chat.body);
        assert_eq!(o_chat.body["model"], CANONICAL, "{requested}: {}", o_chat.body);

        let show = post(&app, "/api/show", json!({"model": requested})).await;
        assert_eq!(show.status, StatusCode::OK, "{requested}: {}", show.body);
        assert_eq!(
            show.body["model_info"]["general.name"], CANONICAL,
            "{requested}: {}",
            show.body
        );
    }

    std::env::remove_var("DENNO_MODEL_ALIASES");
}
