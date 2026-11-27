//! task 2354: 400 の JSON 型エラーで受け取った値を反射しない契約
//! (task 1816 の `json_body_error_message`) を、全 POST 互換端点で横断確認する。
//!
//! 対象: `/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`,
//! `/v1/completions`, `/api/chat`, `/api/generate`, `/api/show`。
//!
//! 各端点に **異なる** カナリア秘密文字列を含む型違いボディを送り、
//!
//! - 400 が返る
//! - プロトコル別のエラー封筒 (Anthropic / OpenAI / Ollama) が妥当
//! - 応答本文・応答ヘッダのどこにもカナリアが現れない
//! - 伏せ字 `<redacted>` と `invalid request body` が本文に残る
//!
//! を確認する。CPU のみ・決定論的 (ダミーモデルで完走する設定だけを使う)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture

fn build_state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router(build_state())
}

// ---------------------------------------------------------------------------
// request / response helpers

fn post_raw(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

/// 応答ヘッダの名前・値すべてを 1 本の文字列へ (カナリア探索用)。
fn headers_text(headers: &HeaderMap) -> String {
    let mut out = String::new();
    for (name, value) in headers.iter() {
        out.push_str(name.as_str());
        out.push_str(": ");
        out.push_str(value.to_str().unwrap_or(""));
        out.push('\n');
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

/// 400 + 妥当な封筒 + カナリア非露出 + 伏せ字残存を 1 か所で検証する。
async fn assert_redacted(uri: &str, body: &str, canary: &str, proto: Proto) {
    let (status, headers, bytes) = send(&app(), post_raw(uri, body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: status");

    let text = String::from_utf8_lossy(&bytes).to_string();
    let hdrs = headers_text(&headers);

    // カナリアは本文にもヘッダにも一切現れない。
    assert!(!text.contains(canary), "{uri}: 400 本文が値を反射: {text}");
    assert!(!hdrs.contains(canary), "{uri}: ヘッダが値を反射: {hdrs}");

    // 伏せ字と、クライアントが直せる情報 (種類) は残る。
    assert!(text.contains("<redacted>"), "{uri}: 伏せ字が無い: {text}");
    assert!(
        text.contains("invalid request body"),
        "{uri}: 文言が変わった: {text}"
    );

    let v: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("{uri}: 本文が JSON でない ({e}): {text}"));

    match proto {
        Proto::Anthropic => {
            assert_eq!(v["type"], "error", "{uri}: 外枠: {v}");
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "{uri}: error.type: {v}"
            );
            let msg = v["error"]["message"].as_str().expect("message は文字列");
            assert!(!msg.is_empty(), "{uri}: message が空: {v}");
        }
        Proto::OpenAi => {
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "{uri}: error.type: {v}"
            );
            let msg = v["error"]["message"].as_str().expect("message は文字列");
            assert!(!msg.is_empty(), "{uri}: message が空: {v}");
            assert!(
                v["error"].get("param").is_some(),
                "{uri}: param キーが無い: {v}"
            );
            assert!(
                v["error"].get("code").is_some(),
                "{uri}: code キーが無い: {v}"
            );
        }
        Proto::Ollama => {
            let msg = v["error"]
                .as_str()
                .unwrap_or_else(|| panic!("{uri}: Ollama 封筒でない: {v}"));
            assert!(!msg.is_empty(), "{uri}: error が空: {v}");
        }
    }
}

// ---------------------------------------------------------------------------
// 端点ごとのケース (カナリアは端点間で重複させない)

#[tokio::test]
async fn messages_redacts_type_error_value() {
    let canary = "sk-CANARY-2354-MSG";
    let body = serde_json::json!({
        "model": "denno-test",
        "messages": [],
        "max_tokens": canary,
    })
    .to_string();
    assert_redacted("/v1/messages", &body, canary, Proto::Anthropic).await;
}

#[tokio::test]
async fn count_tokens_redacts_type_error_value() {
    let canary = "sk-CANARY-2354-COUNT";
    let body = serde_json::json!({
        "model": "denno-test",
        "messages": [],
        "max_tokens": canary,
    })
    .to_string();
    assert_redacted("/v1/messages/count_tokens", &body, canary, Proto::Anthropic).await;
}

#[tokio::test]
async fn chat_completions_redacts_type_error_value() {
    let canary = "sk-CANARY-2354-CHAT";
    let body = serde_json::json!({
        "model": "denno-test",
        "messages": [],
        "temperature": canary,
    })
    .to_string();
    assert_redacted("/v1/chat/completions", &body, canary, Proto::OpenAi).await;
}

#[tokio::test]
async fn completions_redacts_type_error_value() {
    let canary = "sk-CANARY-2354-CMPL";
    let body = serde_json::json!({
        "model": "denno-test",
        "prompt": "hi",
        "max_tokens": canary,
    })
    .to_string();
    assert_redacted("/v1/completions", &body, canary, Proto::OpenAi).await;
}

#[tokio::test]
async fn ollama_chat_redacts_type_error_value() {
    let canary = "sk-CANARY-2354-OCHAT";
    let body = serde_json::json!({
        "model": "denno-test",
        "messages": canary,
    })
    .to_string();
    assert_redacted("/api/chat", &body, canary, Proto::Ollama).await;
}

#[tokio::test]
async fn ollama_generate_redacts_type_error_value() {
    let canary = "sk-CANARY-2354-OGEN";
    let body = serde_json::json!({
        "model": "denno-test",
        "prompt": "hi",
        "stream": canary,
    })
    .to_string();
    assert_redacted("/api/generate", &body, canary, Proto::Ollama).await;
}

#[tokio::test]
async fn ollama_show_redacts_type_error_value() {
    // `/api/show` の DTO は文字列フィールドしか持たないため、トップレベルを
    // JSON 文字列にすると `expected struct ShowRequest` の型エラーになる。
    let canary = "sk-CANARY-2354-SHOW";
    let body = format!("\"{canary}\"");
    assert_redacted("/api/show", &body, canary, Proto::Ollama).await;
}
