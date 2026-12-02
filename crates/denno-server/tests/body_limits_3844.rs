//! task 3844: 巨大・深すぎる・異常な配列長のリクエストボディは
//! クラッシュせずに 4xx (413 / 400) を返す。
//!
//! 対象は全 API 形式:
//! - Anthropic `/v1/messages` (と `/v1/messages/count_tokens`)
//! - OpenAI `/v1/chat/completions` / `/v1/completions`
//! - Ollama `/api/chat` / `/api/generate`
//!
//! 検証する性質:
//! - 本文サイズ上限の直前 / 直後 (413、API 形式ごとの JSON 封筒)
//! - 10k 段の入れ子 JSON (400、スタックオーバーフローしない)
//! - 100k 件の `messages` / 10k 件の `stop` / 10k 件の `tools` (400)
//! - 50 MB の文字列フィールド (413)
//! - 宣言だけ巨大な `Content-Length` (413、宣言長の分を確保しない)
//! - 小分けで遅いボディの送信中も、同時の通常リクエストは成功する
#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{
    resolve_max_request_items, AppState, CorsConfig, EngineInfo, RequestLimits, Scheduler,
    DEFAULT_MAX_REQUEST_ITEMS, MAX_REQUEST_ITEMS_LIMIT,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;

fn state() -> Arc<AppState> {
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

fn app_with(max_body_bytes: usize, max_items: usize) -> Router {
    denno_server::router_with_limits(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
        RequestLimits { max_items },
    )
}

fn app_default() -> Router {
    app_with(16 * 1024 * 1024, DEFAULT_MAX_REQUEST_ITEMS)
}

fn post(uri: &str, body: Vec<u8>, content_length: Option<u64>) -> Request<Body> {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(n) = content_length {
        b = b.header(header::CONTENT_LENGTH, n);
    }
    b.body(Body::from(body)).unwrap()
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, String, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, String::from_utf8_lossy(&bytes).to_string())
}

/// API 形式ごとのエラー本文から `message` 相当を取り出す。
fn error_message(uri: &str, text: &str) -> String {
    let v: Value =
        serde_json::from_str(text).unwrap_or_else(|_| panic!("{uri}: JSON でない: {text}"));
    if uri.starts_with("/api/") {
        assert!(v["error"].is_string(), "{uri}: Ollama 封筒でない: {v}");
        v["error"].as_str().unwrap_or("").to_string()
    } else if uri.starts_with("/v1/messages") {
        assert_eq!(v["type"], "error", "{uri}: Anthropic 封筒でない: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{uri}: {v}");
        v["error"]["message"].as_str().unwrap_or("").to_string()
    } else {
        assert!(v["error"].is_object(), "{uri}: OpenAI 封筒でない: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{uri}: {v}");
        v["error"]["message"].as_str().unwrap_or("").to_string()
    }
}

const ROUTES: [&str; 5] = [
    "/v1/messages",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
];

/// 通常の (上限内) 本文。
fn normal_body(uri: &str, pad_bytes: usize) -> Vec<u8> {
    let pad = "a".repeat(pad_bytes);
    let v = match uri {
        "/v1/messages" => json!({
            "model": "denno-test",
            "max_tokens": 8,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"pad": pad},
        }),
        "/v1/chat/completions" => json!({
            "model": "denno-test",
            "max_tokens": 8,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"pad": pad},
        }),
        "/v1/completions" => json!({
            "model": "denno-test",
            "max_tokens": 8,
            "temperature": 0.0,
            "prompt": "hi",
            "metadata": {"pad": pad},
        }),
        "/api/chat" => json!({
            "model": "denno-test",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"num_predict": 8},
            "metadata": {"pad": pad},
        }),
        "/api/generate" => json!({
            "model": "denno-test",
            "stream": false,
            "prompt": "hi",
            "options": {"num_predict": 8},
            "metadata": {"pad": pad},
        }),
        other => panic!("unknown route {other}"),
    };
    serde_json::to_vec(&v).unwrap()
}

fn assert_ok(uri: &str, status: StatusCode, text: &str) {
    assert_eq!(status, StatusCode::OK, "{uri}: {text}");
}

// ---------------------------------------------------------------------------
// 本文サイズ: 上限の直前 / 直後
// ---------------------------------------------------------------------------

#[tokio::test]
async fn body_size_boundary_per_route() {
    let limit = 4096usize;
    let app = app_with(limit, DEFAULT_MAX_REQUEST_ITEMS);
    for uri in ROUTES {
        // 上限内 (余裕を持たせる)
        let body = normal_body(uri, 256);
        assert!(body.len() < limit, "{uri}: test body too large");
        let (status, _ct, text) = send(&app, post(uri, body, None)).await;
        assert_ok(uri, status, &text);

        // 上限直前 (ちょうど = 許可、+1 byte = 413)。pad は 1 文字 1 byte。
        let base = normal_body(uri, 0).len();
        let mut pad = limit.saturating_sub(base);
        let mut body = normal_body(uri, pad);
        while body.len() > limit {
            pad = pad.saturating_sub(body.len() - limit);
            body = normal_body(uri, pad);
        }
        while body.len() + 1 <= limit {
            pad += 1;
            body = normal_body(uri, pad);
        }
        assert!(
            body.len() <= limit && body.len() + 1 > limit,
            "{uri}: boundary body {} vs {limit}",
            body.len()
        );
        let (status, _ct, text) = send(&app, post(uri, body.clone(), None)).await;
        assert_ne!(
            status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{uri}: 上限内が 413: {text}"
        );

        let mut over = body;
        over.push(b' ');
        let n = over.len();
        let (status, ct, text) = send(&app, post(uri, over, Some(n as u64))).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{uri}: {text}");
        assert!(
            ct.to_ascii_lowercase().starts_with("application/json"),
            "{uri}: ct={ct}"
        );
        let msg = error_message(uri, &text);
        assert!(msg.contains(&limit.to_string()), "{uri}: {msg}");
    }
}

#[tokio::test]
async fn oversized_string_field_is_413_on_all_routes() {
    let app = app_default();
    // 50 MB の 1 文字列フィールド。16 MiB の本文上限で止まる。
    let huge = "x".repeat(50 * 1024 * 1024);
    for uri in ROUTES {
        let body = match uri {
            "/v1/messages" => json!({
                "model": "denno-test", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
                "system": huge,
            }),
            "/v1/chat/completions" => json!({
                "model": "denno-test", "max_tokens": 8,
                "messages": [{"role": "user", "content": huge}],
            }),
            "/v1/completions" => json!({
                "model": "denno-test", "max_tokens": 8, "prompt": huge,
            }),
            "/api/chat" => json!({
                "model": "denno-test", "stream": false,
                "messages": [{"role": "user", "content": huge}],
            }),
            "/api/generate" => json!({
                "model": "denno-test", "stream": false, "prompt": huge,
            }),
            other => panic!("unknown route {other}"),
        };
        let bytes = serde_json::to_vec(&body).unwrap();
        let n = bytes.len();
        assert!(n > 16 * 1024 * 1024);
        let (status, ct, text) = send(&app, post(uri, bytes, Some(n as u64))).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{uri}: {text}");
        assert!(
            ct.to_ascii_lowercase().starts_with("application/json"),
            "{uri}: ct={ct}"
        );
        let _ = error_message(uri, &text);
    }
}

/// `Content-Length` だけ巨大で実体は小さい。宣言長の分を確保しないこと
/// (確保していたらこのテストはメモリ不足で落ちる) を、即時の 413 で確かめる。
#[tokio::test]
async fn huge_declared_content_length_is_413_without_allocation() {
    let app = app_default();
    for uri in ROUTES {
        let body = normal_body(uri, 16);
        let (status, _ct, text) = send(&app, post(uri, body, Some(10 * 1024 * 1024 * 1024))).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{uri}: {text}");
    }
}

// ---------------------------------------------------------------------------
// 入れ子 10k 段
// ---------------------------------------------------------------------------

fn deep_value(depth: usize) -> String {
    format!("{}0{}", "[".repeat(depth), "]".repeat(depth))
}

#[tokio::test]
async fn deeply_nested_json_is_400_on_all_routes() {
    let app = app_default();
    let deep = deep_value(10_000);
    for uri in ROUTES {
        let body = match uri {
            // `system` は Value として受ける。
            "/v1/messages" => format!(
                r#"{{"model":"denno-test","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}],"system":{deep}}}"#
            ),
            // `tool_choice` は Value。
            "/v1/chat/completions" => format!(
                r#"{{"model":"denno-test","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}],"tool_choice":{deep}}}"#
            ),
            // `prompt` は Value (配列として解釈する前に構文解析で落ちる)。
            "/v1/completions" => {
                format!(r#"{{"model":"denno-test","max_tokens":8,"prompt":{deep}}}"#)
            }
            // `format` は Value。
            "/api/chat" => format!(
                r#"{{"model":"denno-test","stream":false,"messages":[{{"role":"user","content":"hi"}}],"format":{deep}}}"#
            ),
            "/api/generate" => {
                format!(r#"{{"model":"denno-test","stream":false,"prompt":"hi","format":{deep}}}"#)
            }
            other => panic!("unknown route {other}"),
        };
        let (status, ct, text) = send(&app, post(uri, body.into_bytes(), None)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {text}");
        assert!(
            ct.to_ascii_lowercase().starts_with("application/json"),
            "{uri}: ct={ct}"
        );
        let msg = error_message(uri, &text);
        assert!(!msg.is_empty(), "{uri}: 空のメッセージ");
    }
}

// ---------------------------------------------------------------------------
// 異常な配列長
// ---------------------------------------------------------------------------

fn repeated_messages(n: usize) -> String {
    let one = r#"{"role":"user","content":"x"}"#;
    let mut s = String::with_capacity(n * (one.len() + 1));
    for i in 0..n {
        if i > 0 {
            s.push(',');
        }
        s.push_str(one);
    }
    s
}

fn repeated_strings(n: usize) -> String {
    let one = r#""s""#;
    let mut s = String::with_capacity(n * (one.len() + 1));
    for i in 0..n {
        if i > 0 {
            s.push(',');
        }
        s.push_str(one);
    }
    s
}

fn repeated_anthropic_tools(n: usize) -> String {
    let one = r#"{"name":"t","input_schema":{"type":"object"}}"#;
    let mut s = String::with_capacity(n * (one.len() + 1));
    for i in 0..n {
        if i > 0 {
            s.push(',');
        }
        s.push_str(one);
    }
    s
}

fn repeated_openai_tools(n: usize) -> String {
    let one = r#"{"type":"function","function":{"name":"f"}}"#;
    let mut s = String::with_capacity(n * (one.len() + 1));
    for i in 0..n {
        if i > 0 {
            s.push(',');
        }
        s.push_str(one);
    }
    s
}

#[tokio::test]
async fn hundred_thousand_messages_is_400_on_message_routes() {
    let app = app_default();
    let msgs = repeated_messages(100_000);
    for uri in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        let body = match uri {
            "/v1/messages" => {
                format!(r#"{{"model":"denno-test","max_tokens":8,"messages":[{msgs}]}}"#)
            }
            "/v1/chat/completions" => {
                format!(r#"{{"model":"denno-test","max_tokens":8,"messages":[{msgs}]}}"#)
            }
            "/api/chat" => {
                format!(r#"{{"model":"denno-test","stream":false,"messages":[{msgs}]}}"#)
            }
            other => panic!("unknown route {other}"),
        };
        let (status, ct, text) = send(&app, post(uri, body.into_bytes(), None)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {text}");
        assert!(
            ct.to_ascii_lowercase().starts_with("application/json"),
            "{uri}: ct={ct}"
        );
        let msg = error_message(uri, &text);
        assert!(msg.contains("messages"), "{uri}: {msg}");
        assert!(
            msg.contains(&DEFAULT_MAX_REQUEST_ITEMS.to_string()),
            "{uri}: {msg}"
        );
    }
}

#[tokio::test]
async fn ten_thousand_stop_strings_is_400_on_all_routes() {
    let app = app_default();
    let stop = repeated_strings(10_000);
    for uri in ROUTES {
        let body = match uri {
            "/v1/messages" => format!(
                r#"{{"model":"denno-test","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}],"stop_sequences":[{stop}]}}"#
            ),
            "/v1/chat/completions" | "/v1/completions" => {
                let prompt = if uri == "/v1/completions" {
                    r#""prompt":"hi","#.to_string()
                } else {
                    r#""messages":[{"role":"user","content":"hi"}],"#.to_string()
                };
                format!(r#"{{"model":"denno-test","max_tokens":8,{prompt}"stop":[{stop}]}}"#)
            }
            "/api/chat" | "/api/generate" => {
                let head = if uri == "/api/chat" {
                    r#""messages":[{"role":"user","content":"hi"}],"#.to_string()
                } else {
                    r#""prompt":"hi","#.to_string()
                };
                format!(
                    r#"{{"model":"denno-test","stream":false,{head}"options":{{"stop":[{stop}]}}}}"#
                )
            }
            other => panic!("unknown route {other}"),
        };
        let (status, ct, text) = send(&app, post(uri, body.into_bytes(), None)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {text}");
        assert!(
            ct.to_ascii_lowercase().starts_with("application/json"),
            "{uri}: {ct}"
        );
        let msg = error_message(uri, &text);
        assert!(msg.contains("stop"), "{uri}: {msg}");
    }
}

#[tokio::test]
async fn ten_thousand_tools_is_400_on_tool_routes() {
    let app = app_default();
    let anthropic_tools = repeated_anthropic_tools(10_000);
    let openai_tools = repeated_openai_tools(10_000);
    let bodies = [
        (
            "/v1/messages",
            format!(
                r#"{{"model":"denno-test","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}],"tools":[{anthropic_tools}]}}"#
            ),
        ),
        (
            "/v1/chat/completions",
            format!(
                r#"{{"model":"denno-test","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}],"tools":[{openai_tools}]}}"#
            ),
        ),
        (
            "/api/chat",
            format!(
                r#"{{"model":"denno-test","stream":false,"messages":[{{"role":"user","content":"hi"}}],"tools":[{openai_tools}]}}"#
            ),
        ),
    ];
    for (uri, body) in bodies {
        let (status, ct, text) = send(&app, post(uri, body.into_bytes(), None)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {text}");
        assert!(
            ct.to_ascii_lowercase().starts_with("application/json"),
            "{uri}: ct={ct}"
        );
        let msg = error_message(uri, &text);
        assert!(msg.contains("tools"), "{uri}: {msg}");
    }
}

// ---------------------------------------------------------------------------
// 遅いボディ / 同時リクエスト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn slow_body_does_not_block_other_requests() {
    let app = app_default();
    let body = normal_body("/v1/messages", 0);
    let chunks: Vec<Bytes> = body.chunks(16).map(Bytes::copy_from_slice).collect();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    tokio::spawn(async move {
        for c in chunks {
            if tx.send(Ok(c)).await.is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    });
    let slow_req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap();
    let slow_app = app.clone();
    let slow = tokio::spawn(async move { send(&slow_app, slow_req).await });

    // 遅いボディの送信中に通常リクエストを投げる。
    let normal = send(
        &app,
        post("/v1/messages", normal_body("/v1/messages", 0), None),
    )
    .await;
    assert_ok("/v1/messages (concurrent)", normal.0, &normal.2);

    let (status, _ct, text) = tokio::time::timeout(Duration::from_secs(10), slow)
        .await
        .expect("slow body request hung")
        .unwrap();
    assert_ok("/v1/messages (slow body)", status, &text);
}

#[tokio::test]
async fn normal_request_succeeds_while_oversized_request_is_rejected() {
    let app = app_default();
    let msgs = repeated_messages(100_000);
    let huge = format!(r#"{{"model":"denno-test","max_tokens":8,"messages":[{msgs}]}}"#);
    let huge_app = app.clone();
    let huge_task = tokio::spawn(async move {
        send(&huge_app, post("/v1/messages", huge.into_bytes(), None)).await
    });
    let normal = send(
        &app,
        post("/v1/messages", normal_body("/v1/messages", 0), None),
    )
    .await;
    assert_ok("/v1/messages (concurrent)", normal.0, &normal.2);
    let (status, _ct, _text) = huge_task.await.unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------
// 解決規則 (CLI > env > 既定)
// ---------------------------------------------------------------------------

#[test]
fn resolve_max_request_items_precedence() {
    assert_eq!(resolve_max_request_items(Some(7)), 7);
    assert_eq!(resolve_max_request_items(Some(0)), 1, "0 は 1 に丸める");
    assert_eq!(
        resolve_max_request_items(Some(MAX_REQUEST_ITEMS_LIMIT + 1)),
        MAX_REQUEST_ITEMS_LIMIT
    );
    assert_eq!(
        denno_server::RequestLimits::default().max_items,
        DEFAULT_MAX_REQUEST_ITEMS
    );
}
