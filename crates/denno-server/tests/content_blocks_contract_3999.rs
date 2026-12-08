//! task 3999: 構造化 content block / system block / 非対応 media part の契約。
//!
//! 対象:
//!
//! - OpenAI `POST /v1/chat/completions` の `messages[].content` (文字列 /
//!   text part 配列 / image_url・未知 part / 空 part 配列)
//! - Anthropic `POST /v1/messages` (+ `/v1/messages/count_tokens`) の
//!   トップレベル `system` と `messages[].content` (文字列 / text block 配列 /
//!   tool_use・tool_result 混在 / 未知 block / 不正 image block /
//!   ネストした tool_result content 配列)
//! - 空文字列・Unicode・深い繰り返し block で panic / 500 を起こさないこと
//!
//! 固定する挙動 (既存実装の契約をワイヤで再確認する):
//!
//! 1. OpenAI 既定モードは text / input_text part だけを区切り無しで連結し、
//!    image_url・未知 type・非オブジェクト要素は無視して 200。
//!    空 part 配列は空テキストとして 200 (`docs/api.md` の従来契約)。
//! 2. `DENNO_OPENAI_STRICT_CONTENT=1` では同じ入力が
//!    `400 invalid_request_error` (`error.param` 付き) になる。
//! 3. Anthropic の `system` は文字列 / text block 配列を受け、text block は
//!    区切り無しで連結される。空配列は空 system、非 text block・非オブジェクト
//!    block・空 text block は 400 (`invalid_request_error` 封筒)。
//! 4. Anthropic `messages[].content` は文字列 / text block 配列 / text +
//!    tool_use + tool_result 混在を受け、未知 block・image 等の media block は
//!    400。空 block 配列は 400、text の空文字列は受理。
//! 5. どの拒否も各 API のネイティブ封筒
//!    (Anthropic: `{"type":"error","error":{"type","message"}}` /
//!     OpenAI: `{"error":{"message","type","param","code"}}`) で返り、
//!    500 / panic / 資格情報の反射は無い。
//!
//! fixture は既存テストと同じ (dummy モデル + dummy トークナイザ、GPU 不要・
//! sleep 無し・ネットワーク不要)。数値経路には触れない。
//! env を切り替えるテストは `ENV_LOCK` で直列化する
//! (`--test-threads=1` 前提のコマンドでも安全側に倒す)。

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

/// P2921 の strict content ゲート (`openai.rs` の `STRICT_CONTENT_ENV` と同値)。
const STRICT_ENV: &str = "DENNO_OPENAI_STRICT_CONTENT";

/// env を切り替えるテストの直列化 (Drop で必ず復元する)。
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    old: Option<OsString>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl EnvGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::env::var_os(key);
        std::env::set_var(key, val);
        Self {
            key,
            old,
            _lock: lock,
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match self.old.take() {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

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

fn assert_not_5xx(status: StatusCode, v: &Value) {
    assert!(
        !status.is_server_error(),
        "500 系になった (panic / 内部エラーの疑い): {status} body = {v}"
    );
}

fn content_type(headers: &HeaderMap) -> String {
    headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default()
        .to_string()
}

/// Anthropic ネイティブ 400 封筒を厳密に検証し `error.message` を返す。
fn assert_anthropic_400(status: StatusCode, headers: &HeaderMap, v: &Value) -> String {
    assert_not_5xx(status, v);
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    assert!(
        content_type(headers).starts_with("application/json"),
        "エラー封筒が JSON でない: body = {v}"
    );
    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("body が object でない: {v}"));
    let mut keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["error", "type"], "封筒のトップレベルが余計: {v}");
    assert_eq!(v["type"], "error", "body = {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut ekeys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    ekeys.sort_unstable();
    assert_eq!(ekeys, vec!["message", "type"], "error のキーが余計: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace"] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    msg
}

/// OpenAI ネイティブ 400 封筒を厳密に検証し (`error.param`, message) を返す。
fn assert_openai_400(status: StatusCode, headers: &HeaderMap, v: &Value) -> (String, String) {
    assert_not_5xx(status, v);
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    assert!(
        content_type(headers).starts_with("application/json"),
        "エラー封筒が JSON でない: body = {v}"
    );
    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("body が object でない: {v}"));
    assert_eq!(top.keys().count(), 1, "封筒のトップレベルが余計: {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut ekeys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    ekeys.sort_unstable();
    assert_eq!(
        ekeys,
        vec!["code", "message", "param", "type"],
        "error のキーが余計: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["code"], Value::Null, "body = {v}");
    let msg = v["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace"] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    let param = v["error"]["param"].as_str().unwrap_or_default().to_string();
    (param, msg)
}

/// Anthropic 両端点 (`/v1/messages` と `/v1/messages/count_tokens`) が同じ 400 を
/// 返すことを確認し `error.message` を返す。
async fn assert_both_anthropic_400(app: &Router, body: Value, needles: &[&str]) -> String {
    let (s1, h1, v1) = post_full(app, MESSAGES, body.clone()).await;
    let msg1 = assert_anthropic_400(s1, &h1, &v1);
    let (s2, h2, v2) = post_full(app, COUNT, body).await;
    let msg2 = assert_anthropic_400(s2, &h2, &v2);
    assert_eq!(msg1, msg2, "両端点で error.message が違う");
    for needle in needles {
        assert!(
            msg1.contains(needle),
            "message に {needle:?} が無い: {msg1}"
        );
    }
    msg1
}

async fn count_tokens_ok(app: &Router, body: Value) -> u64 {
    let (status, _, v) = post_full(app, COUNT, body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "受理されるべき入力が拒否された: {v}"
    );
    let n = v["input_tokens"].as_u64().unwrap_or(0);
    assert!(n > 0, "input_tokens が 0: {v}");
    n
}

// ---------------------------------------------------------------------------
// OpenAI fixture
// ---------------------------------------------------------------------------

fn oa_body(messages: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": messages,
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn oa_user(content: Value) -> Value {
    json!({"role": "user", "content": content})
}

async fn oa_ok(app: &Router, messages: Value) -> Value {
    let (status, headers, v) = post_full(app, CHAT, oa_body(messages)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "受理されるべき入力が拒否された ({}): {v}",
        content_type(&headers)
    );
    v
}

fn prompt_tokens(v: &Value) -> u64 {
    v["usage"]["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.prompt_tokens missing: {v}"))
}

fn completion_text(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("choices[0].message.content missing: {v}"))
}

fn assert_same_prompt(a: &Value, b: &Value, label: &str) {
    assert_eq!(
        prompt_tokens(a),
        prompt_tokens(b),
        "{label}: prompt_tokens が違う"
    );
    assert_eq!(
        completion_text(a),
        completion_text(b),
        "{label}: 出力が違う"
    );
    assert_eq!(a["usage"], b["usage"], "{label}: usage が違う");
}

// ---------------------------------------------------------------------------
// Anthropic fixture
// ---------------------------------------------------------------------------

fn anth_body(system: Value, messages: Value) -> Value {
    json!({
        "model": "denno-test",
        "system": system,
        "messages": messages,
        "max_tokens": 32,
        "temperature": 0.0,
    })
}

fn user(content: Value) -> Value {
    json!({"role": "user", "content": content})
}

fn assistant(content: Value) -> Value {
    json!({"role": "assistant", "content": content})
}

fn tool_use_block(id: &str, name: &str, input: Value) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": input})
}

fn tool_result_block(tool_use_id: &str, content: Value) -> Value {
    json!({"type": "tool_result", "tool_use_id": tool_use_id, "content": content})
}

/// `tool_use_to_xml` と同一形式 (モデルが見る `<tool_call>` XML)。
fn xml_call(name: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("<tool_call>\n<function={name}>\n");
    for (k, v) in params {
        s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    s.push_str("</function>\n</tool_call>");
    s
}

// ===========================================================================
// OpenAI content parts
// ===========================================================================

#[tokio::test]
async fn openai_multiple_text_parts_concatenate_in_order() {
    let app = test_app();
    let parts = oa_ok(
        &app,
        json!([oa_user(json!([
            {"type": "text", "text": "aa"},
            {"type": "text", "text": "bb"},
            {"type": "input_text", "text": "cc"},
        ]))]),
    )
    .await;
    let plain = oa_ok(&app, json!([oa_user(json!("aabbcc"))])).await;
    assert_same_prompt(&parts, &plain, "text parts の連結");
}

#[tokio::test]
async fn openai_empty_text_part_is_transparent() {
    let app = test_app();
    let parts = oa_ok(
        &app,
        json!([oa_user(json!([
            {"type": "text", "text": ""},
            {"type": "text", "text": "hi"},
            {"type": "text", "text": ""},
        ]))]),
    )
    .await;
    let plain = oa_ok(&app, json!([oa_user(json!("hi"))])).await;
    assert_same_prompt(&parts, &plain, "空 text part");
}

#[tokio::test]
async fn openai_image_and_unknown_parts_are_ignored_by_default() {
    // 既定モードの文書化された挙動: text 以外は黙って無視して 200。
    // task 5104: `DENNO_OPENAI_STRICT_CONTENT` はプロセス共有の env なので、
    // 既定モードを前提とするこのテストも `ENV_LOCK` を取る。取らないと
    // `openai_strict_mode_rejects_non_text_and_empty_parts` が並列実行中に
    // env=1 を立てている窓で 400 になり得る (負荷時にだけ出る flake)。
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let app = test_app();
    let parts = oa_ok(
        &app,
        json!([oa_user(json!([
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
            {"type": "unknown_future_part", "payload": {"a": 1}},
            {"type": "text", "text": "!"},
            {"no_type_field": true},
            42,
        ]))]),
    )
    .await;
    let plain = oa_ok(&app, json!([oa_user(json!("hi!"))])).await;
    assert_same_prompt(&parts, &plain, "非 text part の無視");
}

#[tokio::test]
async fn openai_empty_content_array_is_empty_text() {
    // task 5104: 既定モード (strict off) を前提とするため `ENV_LOCK` を取る。
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let app = test_app();
    let empty_parts = oa_ok(&app, json!([oa_user(json!([]))])).await;
    let empty_string = oa_ok(&app, json!([oa_user(json!(""))])).await;
    assert_same_prompt(&empty_parts, &empty_string, "空 parts 配列");
}

#[tokio::test]
async fn openai_strict_mode_rejects_non_text_and_empty_parts() {
    let app = test_app();
    let _guard = EnvGuard::set(STRICT_ENV, "1");

    // 空 parts 配列 -> 400 (param = messages[0].content)
    let (s, h, v) = post_full(&app, CHAT, oa_body(json!([oa_user(json!([]))]))).await;
    let (param, msg) = assert_openai_400(s, &h, &v);
    assert_eq!(param, "messages[0].content", "body = {v}");
    assert!(msg.contains("at least one content part"), "message: {msg}");

    // image_url -> 400 (param = messages[0].content[1])
    let (s, h, v) = post_full(
        &app,
        CHAT,
        oa_body(json!([oa_user(json!([
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}},
        ]))])),
    )
    .await;
    let (param, msg) = assert_openai_400(s, &h, &v);
    assert_eq!(param, "messages[0].content[1]", "body = {v}");
    assert!(msg.contains("unsupported content part"), "message: {msg}");

    // 未知 type -> 400
    let (s, h, v) = post_full(
        &app,
        CHAT,
        oa_body(json!([oa_user(
            json!([{"type": "video_url", "video_url": {}}])
        )])),
    )
    .await;
    let (param, msg) = assert_openai_400(s, &h, &v);
    assert_eq!(param, "messages[0].content[0]", "body = {v}");
    assert!(msg.contains("unsupported content part"), "message: {msg}");

    // 非オブジェクト要素 -> 400
    let (s, h, v) = post_full(&app, CHAT, oa_body(json!([oa_user(json!([42]))]))).await;
    let (param, msg) = assert_openai_400(s, &h, &v);
    assert_eq!(param, "messages[0].content[0]", "body = {v}");
    assert!(msg.contains("objects or strings"), "message: {msg}");

    // text part の text 欠落 -> 400
    let (s, h, v) = post_full(
        &app,
        CHAT,
        oa_body(json!([oa_user(json!([{"type": "text"}]))])),
    )
    .await;
    let (param, _msg) = assert_openai_400(s, &h, &v);
    assert_eq!(param, "messages[0].content[0]", "body = {v}");
}

#[tokio::test]
async fn openai_deeply_repeated_empty_parts_do_not_panic() {
    let app = test_app();
    let mut parts = Vec::with_capacity(2000);
    for _ in 0..1999 {
        parts.push(json!({"type": "text", "text": ""}));
    }
    parts.push(json!({"type": "text", "text": "hi"}));
    let repeated = oa_ok(&app, json!([oa_user(Value::Array(parts))])).await;
    let plain = oa_ok(&app, json!([oa_user(json!("hi"))])).await;
    assert_same_prompt(&repeated, &plain, "2000 個の空 text part");
}

// ===========================================================================
// Anthropic system
// ===========================================================================

#[tokio::test]
async fn anthropic_system_string_and_text_block_array_are_equivalent() {
    let app = test_app();
    let as_string = anth_body(json!("alpha beta"), json!([user(json!("q"))]));
    let as_blocks = anth_body(
        json!([
            {"type": "text", "text": "alpha "},
            {"type": "text", "text": "beta"},
        ]),
        json!([user(json!("q"))]),
    );
    assert_eq!(
        count_tokens_ok(&app, as_string).await,
        count_tokens_ok(&app, as_blocks).await,
        "system の text block 連結が文字列と一致しない"
    );
}

#[tokio::test]
async fn anthropic_system_empty_array_is_empty_system() {
    let app = test_app();
    let empty_array = anth_body(json!([]), json!([user(json!("q"))]));
    let empty_string = anth_body(json!(""), json!([user(json!("q"))]));
    assert_eq!(
        count_tokens_ok(&app, empty_array).await,
        count_tokens_ok(&app, empty_string).await,
        "空 system 配列が空文字 system と一致しない"
    );
}

#[tokio::test]
async fn anthropic_system_non_text_block_is_400() {
    let app = test_app();
    let body = anth_body(
        json!([
            {"type": "text", "text": "ok"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
        ]),
        json!([user(json!("q"))]),
    );
    assert_both_anthropic_400(&app, body, &["system[1].type", "unsupported"]).await;
}

#[tokio::test]
async fn anthropic_system_non_object_and_empty_text_are_400() {
    let app = test_app();
    assert_both_anthropic_400(
        &app,
        anth_body(json!(["bare string"]), json!([user(json!("q"))])),
        &["system[0]", "must be an object"],
    )
    .await;
    assert_both_anthropic_400(
        &app,
        anth_body(
            json!([{"type": "text", "text": "   "}]),
            json!([user(json!("q"))]),
        ),
        &["system[0].text", "non-empty"],
    )
    .await;
    assert_both_anthropic_400(
        &app,
        anth_body(json!([{"type": "text"}]), json!([user(json!("q"))])),
        &["system[0].text", "must be a string"],
    )
    .await;
    assert_both_anthropic_400(
        &app,
        anth_body(
            json!({"type": "text", "text": "x"}),
            json!([user(json!("q"))]),
        ),
        &["system must be a string or an array"],
    )
    .await;
}

// ===========================================================================
// Anthropic messages[].content
// ===========================================================================

#[tokio::test]
async fn anthropic_message_string_and_text_blocks_are_equivalent() {
    let app = test_app();
    let as_string = anth_body(json!("s"), json!([user(json!("aaabbb"))]));
    let as_blocks = anth_body(
        json!("s"),
        json!([user(json!([
            {"type": "text", "text": "aaa"},
            {"type": "text", "text": "bbb"},
        ]))]),
    );
    assert_eq!(
        count_tokens_ok(&app, as_string).await,
        count_tokens_ok(&app, as_blocks).await,
        "message の text block 連結が文字列と一致しない"
    );
}

#[tokio::test]
async fn anthropic_mixed_text_tool_use_tool_result_blocks_are_accepted() {
    let app = test_app();
    let xml = xml_call("get_weather", &[("city", "Tokyo")]);
    let blocks = anth_body(
        json!("s"),
        json!([
            user(json!("weather?")),
            assistant(json!([
                {"type": "text", "text": "checking"},
                tool_use_block("toolu_3999", "get_weather", json!({"city": "Tokyo"})),
            ])),
            user(json!([tool_result_block("toolu_3999", json!("sunny"))])),
        ]),
    );
    let strings = anth_body(
        json!("s"),
        json!([
            user(json!("weather?")),
            assistant(json!(format!("checking\n\n{xml}"))),
            user(json!("<tool_response>\nsunny\n</tool_response>")),
        ]),
    );
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, strings).await,
        "混在 block の正規化が等価な文字列形式と一致しない"
    );
}

#[tokio::test]
async fn anthropic_unknown_block_type_is_400() {
    let app = test_app();
    assert_both_anthropic_400(
        &app,
        anth_body(
            json!("s"),
            json!([user(json!([{"type": "thinking", "thinking": "hmm"}]))]),
        ),
        &["unsupported content block type", "thinking"],
    )
    .await;
    assert_both_anthropic_400(
        &app,
        anth_body(
            json!("s"),
            json!([user(
                json!([{"type": "text", "text": "ok"}, {"type": "video", "video": {}}])
            )]),
        ),
        &["unsupported content block type", "video"],
    )
    .await;
}

#[tokio::test]
async fn anthropic_malformed_image_block_is_400() {
    let app = test_app();
    // 正しい形の image block でも非対応なので 400。
    assert_both_anthropic_400(
        &app,
        anth_body(
            json!("s"),
            json!([user(json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]))]),
        ),
        &["unsupported content block type", "image"],
    )
    .await;
    // source 欠落など形が壊れていても 500 ではなく 400。
    assert_both_anthropic_400(
        &app,
        anth_body(json!("s"), json!([user(json!([{"type": "image"}]))])),
        &["unsupported content block type"],
    )
    .await;
    // document / audio も同じ。
    for ty in ["document", "audio"] {
        assert_both_anthropic_400(
            &app,
            anth_body(json!("s"), json!([user(json!([{"type": ty}]))])),
            &["unsupported content block type"],
        )
        .await;
    }
}

#[tokio::test]
async fn anthropic_nested_tool_result_content_array_is_400() {
    let app = test_app();
    let body = anth_body(
        json!("s"),
        json!([
            user(json!("q")),
            assistant(json!([tool_use_block("toolu_3999", "f", json!({}))])),
            user(json!([tool_result_block(
                "toolu_3999",
                json!([[{"type": "text", "text": "nested"}]]),
            )])),
        ]),
    );
    assert_both_anthropic_400(&app, body, &["unsupported tool_result content block type"]).await;
}

#[tokio::test]
async fn anthropic_empty_message_array_and_empty_text_block_pin() {
    let app = test_app();
    // 空 block 配列は 400。
    assert_both_anthropic_400(
        &app,
        anth_body(json!("s"), json!([user(json!([]))])),
        &["at least one content block"],
    )
    .await;
    // 空文字列の text block 自体は受理 (プロンプトから静かに落ちない)。
    let blocks = anth_body(
        json!("s"),
        json!([user(
            json!([{"type": "text", "text": ""}, {"type": "text", "text": "q"}])
        )]),
    );
    let plain = anth_body(json!("s"), json!([user(json!("q"))]));
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, plain).await,
        "空 text block の扱いが変わった"
    );
}

#[tokio::test]
async fn anthropic_unicode_and_empty_string_blocks_zero_panic() {
    let app = test_app();
    let text = "日本語テキスト🎉 مرحبا e\u{0301}";
    let blocks = anth_body(
        json!("s"),
        json!([user(json!([
            {"type": "text", "text": "日本語"},
            {"type": "text", "text": ""},
            {"type": "text", "text": "🎉 مرحبا"},
            {"type": "text", "text": " e\u{0301}"},
        ]))]),
    );
    let plain = anth_body(json!("s"), json!([user(json!(text))]));
    assert_eq!(
        count_tokens_ok(&app, blocks.clone()).await,
        count_tokens_ok(&app, plain).await,
        "Unicode text block の連結が文字列と一致しない"
    );
    // 生成経路でも 200 (panic / 500 が無い)。
    let (status, _, v) = post_full(&app, MESSAGES, blocks).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "Unicode block が生成で拒否された: {v}"
    );
}

#[tokio::test]
async fn anthropic_deeply_repeated_blocks_zero_panic() {
    let app = test_app();
    let mut blocks = Vec::with_capacity(2000);
    for _ in 0..1999 {
        blocks.push(json!({"type": "text", "text": ""}));
    }
    blocks.push(json!({"type": "text", "text": "q"}));
    let repeated = anth_body(json!("s"), json!([user(Value::Array(blocks))]));
    let plain = anth_body(json!("s"), json!([user(json!("q"))]));
    assert_eq!(
        count_tokens_ok(&app, repeated).await,
        count_tokens_ok(&app, plain).await,
        "2000 個の空 text block の連結が変わった"
    );

    // 末尾に未知 block を混ぜても 400 (500 ではない)。
    let mut bad = Vec::with_capacity(2000);
    for _ in 0..1999 {
        bad.push(json!({"type": "text", "text": ""}));
    }
    bad.push(json!({"type": "unknown_tail"}));
    assert_both_anthropic_400(
        &app,
        anth_body(json!("s"), json!([user(Value::Array(bad))])),
        &["unsupported content block type"],
    )
    .await;
}

#[tokio::test]
async fn anthropic_unknown_role_and_content_scalar_are_400() {
    let app = test_app();
    assert_both_anthropic_400(
        &app,
        anth_body(json!("s"), json!([{"role": "system", "content": "x"}])),
        &["messages[].role"],
    )
    .await;
    assert_both_anthropic_400(
        &app,
        anth_body(json!("s"), json!([user(json!(42))])),
        &["must be a string or an array of content blocks"],
    )
    .await;
}
