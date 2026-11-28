//! task 2921: Anthropic / OpenAI の「非対応 content block」拒否の監査。
//!
//! 監査対象:
//!
//! 1. Anthropic `/v1/messages` (+ `/v1/messages/count_tokens`) に
//!    `image` / `document` / `audio` / 未知 `type` / 空 `content: []` /
//!    深く入れ子にした不正 block を入れたとき、必ず
//!    `400 {"type":"error","error":{"type":"invalid_request_error",...}}` を
//!    返し、panic / 500 を起こさないこと。
//! 2. OpenAI `/v1/chat/completions` の content parts:
//!    - 既定 (従来契約): `image_url` / `input_audio` / 空 parts 配列は
//!      **無視して 200** (`docs/api.md` と `openai_messages_edge_1614.rs` /
//!      `openai_chat_roles_edge_2459.rs` が固定する既存契約)。
//!    - `DENNO_OPENAI_STRICT_CONTENT=1` (P2921 で追加した opt-in ゲート):
//!      テキスト化できない part と空 parts 配列を **400** で拒否し、
//!      Anthropic 経路と同じ「黙って内容を落とさない」方針になる。
//!    - 未知 role は常に 400 (`error.param = messages[i].role`)。
//! 3. どのエラー経路も、block ペイロードに埋め込んだ資格情報 canary
//!    (`redact_credential_tokens` が伏せる綴り) を `error.message` へ
//!    反射しないこと。反射していた OpenAI の 2 経路 (未知 role /
//!    `tool_calls[].type`) は P2921 で修正した。
//!
//! fixture は既存の OpenAI / Anthropic テストと同じ (dummy モデル +
//! dummy トークナイザ、GPU 不要・sleep 無し・ネットワーク不要)。
//! env を切り替えるテストは `ENV_LOCK` で直列化する。

use std::ffi::OsString;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const CHAT: &str = "/v1/chat/completions";

/// P2921 の strict content ゲート (openai.rs の `STRICT_CONTENT_ENV` と同値)。
const STRICT_ENV: &str = "DENNO_OPENAI_STRICT_CONTENT";

/// `redact_credential_tokens` が伏せる綴り (数字を含み 10 文字以上)。
const SECRET: &str = "sk-canary2921-9f8e7d6c5b4a4321";

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

async fn post_full(app: &Router, uri: &str, body: Value) -> (StatusCode, HeaderMap, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, v)
}

/// どの経路でも「panic / 500 になっていない」ことを最初に確認する。
fn assert_not_5xx(status: StatusCode, v: &Value) {
    assert!(
        !status.is_server_error(),
        "500 系になった (panic / 内部エラーの疑い): {status} body = {v}"
    );
    assert_ne!(status, StatusCode::OK, "拒否されるべき入力が 200 で通った: {v}");
}

/// Anthropic の 400 封筒を厳密に検証し `error.message` を返す。
fn assert_anthropic_400(status: StatusCode, headers: &HeaderMap, v: &Value) -> String {
    assert_not_5xx(status, v);
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    let ct = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "エラー封筒が JSON でない (content-type = {ct:?}): body = {v}"
    );
    let top = v.as_object().unwrap_or_else(|| panic!("body が object でない: {v}"));
    let mut keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["error", "type"], "封筒のトップレベルが余計: {v}");
    assert_eq!(v["type"], "error", "body = {v}");
    let err = v["error"].as_object().unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut ekeys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    ekeys.sort_unstable();
    assert_eq!(ekeys, vec!["message", "type"], "error のキーが余計: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default().to_string();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace", "AAAA", SECRET] {
        assert!(!msg.contains(bad), "error.message に {bad:?} が漏れている: {msg}");
    }
    msg
}

/// OpenAI の 400 封筒 (`{"error":{"message","type","param","code"}}`) を検証する。
fn assert_openai_400(status: StatusCode, headers: &HeaderMap, v: &Value, param: Option<&str>) -> String {
    assert_not_5xx(status, v);
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    let ct = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "エラー封筒が JSON でない (content-type = {ct:?}): body = {v}"
    );
    let top = v.as_object().unwrap_or_else(|| panic!("body が object でない: {v}"));
    let keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    assert_eq!(keys, vec!["error"], "OpenAI 封筒のトップレベルが余計: {v}");
    let err = v["error"].as_object().unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut ekeys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    ekeys.sort_unstable();
    assert_eq!(
        ekeys,
        vec!["code", "message", "param", "type"],
        "error のキーが違う: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert!(v["error"]["code"].is_null(), "code は null のはず: {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default().to_string();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace", SECRET] {
        assert!(!msg.contains(bad), "error.message に {bad:?} が漏れている: {msg}");
    }
    if let Some(p) = param {
        assert_eq!(v["error"]["param"], p, "error.param が違う: {v}");
    }
    msg
}

fn anthropic_body(content: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

/// Anthropic の両端点が同じ 400 を返すことを確認する。
async fn assert_both_anthropic_400(app: &Router, body: Value) -> String {
    let (s1, h1, v1) = post_full(app, MESSAGES, body.clone()).await;
    let m1 = assert_anthropic_400(s1, &h1, &v1);
    let (s2, h2, v2) = post_full(app, COUNT, body).await;
    let m2 = assert_anthropic_400(s2, &h2, &v2);
    assert_eq!(m1, m2, "両端点で error.message が違う");
    m1
}

fn openai_body(messages: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": messages,
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn user_content(content: Value) -> Value {
    json!([{"role": "user", "content": content}])
}

fn prompt_tokens(v: &Value) -> u64 {
    v["usage"]["prompt_tokens"].as_u64().unwrap_or(0)
}

fn completion_text(v: &Value) -> String {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// env ゲート (テスト内だけで切り替え、終了時に元へ戻す)
// ---------------------------------------------------------------------------

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct StrictEnv {
    prev: Option<OsString>,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl StrictEnv {
    fn on() -> Self {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os(STRICT_ENV);
        std::env::set_var(STRICT_ENV, "1");
        Self { prev, _guard: guard }
    }

    fn off() -> Self {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os(STRICT_ENV);
        std::env::remove_var(STRICT_ENV);
        Self { prev, _guard: guard }
    }
}

impl Drop for StrictEnv {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(STRICT_ENV, v),
            None => std::env::remove_var(STRICT_ENV),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Anthropic: 非対応 block / 空配列 / 深い入れ子
// ---------------------------------------------------------------------------

fn media_block(ty: &str) -> Value {
    json!({
        "type": ty,
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    })
}

#[tokio::test]
async fn anthropic_multimodal_and_unknown_blocks_are_structured_400() {
    let app = test_app();
    for ty in ["image", "document", "audio", "video", "mystery_block"] {
        // text block と混在させても拒否される (静かに落とさない)。
        let body = anthropic_body(json!([
            {"type": "text", "text": "look at this"},
            media_block(ty),
        ]));
        let msg = assert_both_anthropic_400(&app, body).await;
        assert!(
            msg.contains("unsupported content block type"),
            "message が想定外: {msg}"
        );
        assert!(msg.contains(ty), "message に type 名が無い: {msg}");
    }
}

#[tokio::test]
async fn anthropic_empty_content_array_is_400() {
    let app = test_app();
    let msg = assert_both_anthropic_400(&app, anthropic_body(json!([]))).await;
    assert!(
        msg.contains("at least one content block"),
        "message が想定外: {msg}"
    );
}

#[tokio::test]
async fn anthropic_deeply_nested_invalid_blocks_are_400_without_panic() {
    let app = test_app();
    let cases = [
        // 配列を block として入れる (入れ子)
        json!([[[{"type": "text", "text": "deep"}]]]),
        // type 自体が object / 配列 / 数値
        json!([{"type": {"nested": "text"}}]),
        json!([{"type": ["text"]}]),
        json!([{"type": 7}]),
        // type 無しの object
        json!([{"text": "no type"}]),
        // 入れ子配列の中に canary を埋める
        json!([[{"nested": SECRET}]]),
    ];
    for content in cases {
        let msg = assert_both_anthropic_400(&app, anthropic_body(content.clone())).await;
        assert!(
            msg.contains("unsupported content block type"),
            "content = {content} の message が想定外: {msg}"
        );
    }
}

#[tokio::test]
async fn anthropic_canary_in_block_payload_is_redacted() {
    let app = test_app();

    // 未知 type に canary
    let body = anthropic_body(json!([{"type": SECRET}]));
    let msg = assert_both_anthropic_400(&app, body).await;
    assert!(msg.contains("<redacted>"), "伏せ字が無い: {msg}");

    // image block の data に canary (message に反射しない)
    let body = anthropic_body(json!([{
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": SECRET},
    }]));
    assert_both_anthropic_400(&app, body).await;

    // tool_use.id の重複 canary
    let body = json!({
        "model": "denno-test",
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": "w?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": SECRET, "name": "get_weather", "input": {}},
                {"type": "tool_use", "id": SECRET, "name": "get_weather", "input": {}},
            ]},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let msg = assert_both_anthropic_400(&app, body).await;
    assert!(msg.contains("<redacted>"), "重複 id が伏せられていない: {msg}");

    // 未知の tool_use_id 参照 canary
    let body = json!({
        "model": "denno-test",
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": "w?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_ok", "name": "get_weather", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": SECRET, "content": "x"},
            ]},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let msg = assert_both_anthropic_400(&app, body).await;
    assert!(msg.contains("<redacted>"), "未知 id が伏せられていない: {msg}");
}

#[tokio::test]
async fn anthropic_text_only_content_is_still_accepted() {
    let app = test_app();
    let body = json!({
        "model": "denno-test",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "hello "},
                {"type": "text", "text": "world"},
            ]},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    });
    let (s, _, v) = post_full(&app, COUNT, body).await;
    assert_eq!(s, StatusCode::OK, "text block が拒否された: {v}");
    assert!(v["input_tokens"].as_u64().unwrap_or(0) > 0, "input_tokens = {v}");
}

// ---------------------------------------------------------------------------
// 2. OpenAI: content parts
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_invalid_role_strings_are_clean_400() {
    let app = test_app();
    for role in ["", "SYSTEM", "robot", "user ", "sk-canary2921-9f8e7d6c5b4a4321"] {
        let body = openai_body(json!([
            {"role": "user", "content": "t0"},
            {"role": role, "content": "t1"},
        ]));
        let (s, h, v) = post_full(&app, CHAT, body).await;
        let msg = assert_openai_400(s, &h, &v, Some("messages[1].role"));
        assert!(msg.contains("unsupported role"), "message が想定外: {msg}");
        if role.contains("sk-") {
            assert!(msg.contains("<redacted>"), "role canary が伏せられていない: {msg}");
        }
    }
}

#[tokio::test]
async fn openai_strict_mode_rejects_multimodal_and_empty_parts() {
    let _env = StrictEnv::on();
    let app = test_app();
    let cases = [
        (
            "image_url",
            json!([{"type": "text", "text": "t0"}, {
                "type": "image_url",
                "image_url": {"url": format!("data:image/png;base64,{SECRET}")},
            }]),
        ),
        (
            "input_audio",
            json!([{"type": "text", "text": "t0"}, {
                "type": "input_audio",
                "input_audio": {"data": SECRET, "format": "wav"},
            }]),
        ),
        ("未知 type", json!([{"type": "mystery_part", "text": "x"}])),
        ("type 無し", json!([{"text": "x"}])),
        ("非 object 要素", json!([["nested"], 7, null])),
        ("空 parts", json!([])),
        ("text が非文字列", json!([{"type": "text", "text": 7}])),
    ];
    for (label, content) in cases {
        let body = openai_body(user_content(content.clone()));
        let (s, h, v) = post_full(&app, CHAT, body).await;
        let msg = assert_openai_400(s, &h, &v, None);
        let param = v["error"]["param"].as_str().unwrap_or_default();
        assert!(
            param.starts_with("messages[0].content"),
            "{label}: error.param が想定外: {param}"
        );
        assert!(
            msg.contains("content"),
            "{label}: message が想定外: {msg}"
        );
    }
}

#[tokio::test]
async fn openai_default_mode_ignores_non_text_parts() {
    let _env = StrictEnv::off();
    let app = test_app();

    let parts = json!([
        {"type": "text", "text": "t0"},
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{SECRET}")}},
        {"type": "input_audio", "input_audio": {"data": SECRET, "format": "wav"}},
        {"type": "text", "text": " t1"},
    ]);
    let (s, _, v) = post_full(&app, CHAT, openai_body(user_content(parts))).await;
    assert_eq!(s, StatusCode::OK, "既定契約 (非テキスト part は無視) が壊れた: {v}");
    assert!(!v.to_string().contains(SECRET), "canary が応答へ漏れた: {v}");

    // テキストだけの同じプロンプトと一致する。
    let (s2, _, plain) = post_full(&app, CHAT, openai_body(user_content(json!("t0 t1")))).await;
    assert_eq!(s2, StatusCode::OK, "body = {plain}");
    assert_eq!(prompt_tokens(&v), prompt_tokens(&plain));
    assert_eq!(completion_text(&v), completion_text(&plain));

    // 空 parts 配列も既定では空 content として受理される (docs/api.md)。
    let (s3, _, empty) = post_full(&app, CHAT, openai_body(user_content(json!([])))).await;
    assert_eq!(s3, StatusCode::OK, "空 parts が拒否された: {empty}");
}

#[tokio::test]
async fn openai_deeply_nested_content_does_not_panic() {
    let _env = StrictEnv::off();
    let app = test_app();

    // 既定モード: 入れ子配列は無視され 200。
    let (s, _, v) = post_full(
        &app,
        CHAT,
        openai_body(user_content(json!([[["deep"]], {"nested": SECRET}]))),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "入れ子 content で 500 になった: {v}");
    assert!(!v.to_string().contains(SECRET), "canary が応答へ漏れた: {v}");

    // serde の再帰上限を超える深さは 400 (panic / stack overflow にしない)。
    let mut deep = json!({"type": "text", "text": "x"});
    for _ in 0..200 {
        deep = json!([deep]);
    }
    let body = openai_body(user_content(deep));
    let (s, h, v) = post_full(&app, CHAT, body).await;
    assert_not_5xx(s, &v);
    assert_eq!(s, StatusCode::BAD_REQUEST, "深すぎる content が 400 でない: {v}");
    assert_openai_400(s, &h, &v, None);
}

#[tokio::test]
async fn openai_tool_calls_type_canary_is_redacted() {
    let app = test_app();
    let body = openai_body(json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_1",
            "type": SECRET,
            "function": {"name": "f", "arguments": "{}"},
        }]},
    ]));
    let (s, h, v) = post_full(&app, CHAT, body).await;
    let msg = assert_openai_400(s, &h, &v, Some("messages[1].tool_calls[0]"));
    assert!(msg.contains("<redacted>"), "tool_calls[].type canary が伏せられていない: {msg}");
}
