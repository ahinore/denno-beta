//! Task 3301: Anthropic `/v1/messages` の thinking 設定フィールドと、
//! 会話履歴中の assistant thinking block の監査。
//!
//! 監査対象 (docs/api.md §thinking 制御 の契約を実 API で確認する):
//!
//! 1. 設定フィールドの受理:
//!    - 未指定 = `brief` (system 冒頭へ短答誘導文を注入) で、`"brief"` と同一。
//!    - `"off"` / `"brief"` / `"full"` の文字列形式。
//!    - `{"type":"enabled"}` / `{"type":"disabled"}` のマップ形式はどちらも
//!      `off` 扱い (思考無効・誘導文なし)。
//!    - `budget_tokens` は境界値 (0 / 負 / 巨大 / 小数 / 文字列 / null / 型違い)
//!      を含めて一切読まない (決定的に `off` と同一)。未知のフィールドも無視。
//!    - 未知の `type`・文字列/オブジェクト以外は 400 invalid_request_error。
//!    - 設定は生成上限を変えない (`budget_tokens` で `max_tokens` が増えない)。
//! 2. 会話履歴中の assistant `thinking` / `redacted_thinking` block は
//!    **400** (`unsupported content block type`)。text 専用モデルでは解釈できず、
//!    task 3026 で確立した契約を維持していること。user メッセージ内でも同じ。
//!    400 の `error.message` に block の `data` / `signature` を反射しない。
//! 3. バリデーション順序: メッセージ検証が thinking 設定の検証より先。
//! 4. 資格情報 canary: thinking 設定の不正値が `error.message` に生で反射しない
//!    (文字列 / マップの type / 配列内の入れ子のいずれでも)。
//!
//! fixture は既存 Anthropic テストと同じ (dummy モデル + dummy トークナイザ)。
//! GPU・ネットワーク・sleep 不要、決定論的。src の数値経路には触れない。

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

/// 資格情報の形をした canary (`redact_credential_tokens` が伏せる綴り)。
/// 実在の鍵ではない (英数字と数字を含むだけのダミー)。
const SECRET: &str = "sk-think...3301";
/// `redact_credential_tokens` の置換結果。
const REDACTED: &str = "<redacted>";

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

async fn post_text(app: &Router, uri: &str, body: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

/// Anthropic の 400 封筒を厳密に検証し、`error.message` を返す。
fn assert_anthropic_400(status: StatusCode, headers: &HeaderMap, v: &Value) -> String {
    assert!(
        !status.is_server_error(),
        "500 系になった (panic / 内部エラーの疑い): {status} body = {v}"
    );
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    let ct = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "エラー封筒が JSON でない (content-type = {ct:?}): body = {v}"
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
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace", SECRET] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    msg
}

/// 両端点が同じ 400 を返すことを確認し、`error.message` を返す。
async fn assert_both_400(app: &Router, body: Value, must_contain: &[&str]) -> String {
    let (s1, h1, v1) = post_full(app, MESSAGES, body.clone()).await;
    let msg1 = assert_anthropic_400(s1, &h1, &v1);
    let (s2, h2, v2) = post_full(app, COUNT, body).await;
    let msg2 = assert_anthropic_400(s2, &h2, &v2);
    assert_eq!(msg1, msg2, "両端点で error.message が違う");
    for needle in must_contain {
        assert!(
            msg1.contains(needle),
            "message に {needle:?} が無い: {msg1}"
        );
    }
    msg1
}

/// count_tokens で受理され、input_tokens を返す。
async fn count_ok(app: &Router, body: Value) -> u64 {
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

/// `/v1/messages` の非ストリーミング生成が 200 で完了することを確認する。
async fn messages_ok(app: &Router, body: Value) -> Value {
    let (status, _, v) = post_full(app, MESSAGES, body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "受理されるべき入力が拒否された: {v}"
    );
    assert_eq!(v["type"], "message", "body = {v}");
    assert_eq!(v["role"], "assistant", "body = {v}");
    assert!(v["content"].is_array(), "content が配列でない: {v}");
    v
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn with_thinking(thinking: Value) -> Value {
    let mut b = base_body();
    b["thinking"] = thinking;
    b
}

fn body_with(messages: Value) -> Value {
    let mut b = base_body();
    b["messages"] = messages;
    b
}

fn user(content: impl Into<Value>) -> Value {
    json!({"role": "user", "content": content.into()})
}

fn assistant(content: impl Into<Value>) -> Value {
    json!({"role": "assistant", "content": content.into()})
}

// ---------------------------------------------------------------------------
// 1. 設定フィールドの受理 (未指定 / 文字列 / マップ)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unspecified_thinking_is_brief() {
    let app = test_app();
    let absent = count_ok(&app, base_body()).await;
    let brief = count_ok(&app, with_thinking(json!("brief"))).await;
    assert_eq!(
        absent, brief,
        "未指定は brief と同一のプロンプトでなければならない"
    );
    // 生成も同一 (決定論)
    let a = messages_ok(&app, base_body()).await;
    let b = messages_ok(&app, with_thinking(json!("brief"))).await;
    assert_eq!(a["content"], b["content"], "未指定と brief の出力が違う");
}

#[tokio::test]
async fn brief_injects_instruction_but_off_and_full_do_not() {
    let app = test_app();
    let off = count_ok(&app, with_thinking(json!("off"))).await;
    let brief = count_ok(&app, with_thinking(json!("brief"))).await;
    let full = count_ok(&app, with_thinking(json!("full"))).await;
    assert!(
        brief > off,
        "brief は短答誘導文を注入するので off よりトークンが多い: off={off}, brief={brief}"
    );
    assert!(
        brief > full,
        "full は注入なしなので brief より少ない: full={full}, brief={brief}"
    );
    // off と full はどちらも注入なし。enable_thinking の差だけで、
    // トークン数は同じであること (テンプレート変数は数え方を変えない)。
    assert_eq!(
        off, full,
        "off と full のトークン数が違う: off={off}, full={full}"
    );
}

#[tokio::test]
async fn enabled_and_disabled_maps_are_off() {
    let app = test_app();
    let off = count_ok(&app, with_thinking(json!("off"))).await;
    for m in [
        json!({"type": "enabled"}),
        json!({"type": "disabled"}),
        json!({"type": "enabled", "budget_tokens": 1024}),
        json!({"type": "disabled", "budget_tokens": 1024}),
    ] {
        let n = count_ok(&app, with_thinking(m.clone())).await;
        assert_eq!(n, off, "{m} は off と同一でなければならない: {n} != {off}");
    }
    // 生成経路も 200 で完了する
    messages_ok(
        &app,
        with_thinking(json!({"type": "enabled", "budget_tokens": 2048})),
    )
    .await;
}

#[tokio::test]
async fn budget_tokens_edges_are_ignored_and_equal_off() {
    let app = test_app();
    let off = count_ok(&app, with_thinking(json!("off"))).await;
    let variants = [
        json!({"type": "enabled", "budget_tokens": 0}),
        json!({"type": "enabled", "budget_tokens": 1}),
        json!({"type": "enabled", "budget_tokens": 1023}),
        json!({"type": "enabled", "budget_tokens": 1024}),
        json!({"type": "enabled", "budget_tokens": -1}),
        json!({"type": "enabled", "budget_tokens": -1024}),
        json!({"type": "enabled", "budget_tokens": 9223372036854775807i64}),
        json!({"type": "enabled", "budget_tokens": 1.5}),
        json!({"type": "enabled", "budget_tokens": "1024"}),
        json!({"type": "enabled", "budget_tokens": null}),
        json!({"type": "enabled", "budget_tokens": true}),
        json!({"type": "enabled", "budget_tokens": {}}),
        json!({"type": "enabled", "budget_tokens": []}),
        json!({"type": "enabled", "budget_tokens": [1, 2, 3]}),
    ];
    for m in variants {
        let n = count_ok(&app, with_thinking(m.clone())).await;
        assert_eq!(
            n, off,
            "budget_tokens の境界値が off と違う: {m} -> {n} != {off}"
        );
    }
}

#[tokio::test]
async fn unknown_fields_inside_thinking_map_are_ignored() {
    let app = test_app();
    let off = count_ok(&app, with_thinking(json!("off"))).await;
    let m = json!({
        "type": "enabled",
        "budget_tokens": 1024,
        "signature": "opaque-signature",
        "thinking": "old text",
        "extra": {"nested": [1, 2, 3]},
        "unknown": null,
    });
    assert_eq!(count_ok(&app, with_thinking(m)).await, off);
}

#[tokio::test]
async fn thinking_null_is_treated_as_unspecified() {
    let app = test_app();
    // JSON の null は「未指定」と同じ brief 扱い (現行パーサの挙動)。
    let brief = count_ok(&app, with_thinking(json!("brief"))).await;
    let null = count_ok(&app, with_thinking(Value::Null)).await;
    assert_eq!(null, brief, "thinking=null は brief と同一であること");
}

#[tokio::test]
async fn unknown_top_level_fields_do_not_break_thinking() {
    let app = test_app();
    let mut b = with_thinking(json!({"type": "enabled", "budget_tokens": 64}));
    b["unknown_top_level"] = json!({"a": 1});
    b["anthropic_beta"] = json!(["interleaved-thinking-2025-05-14"]);
    messages_ok(&app, b).await;
}

// ---------------------------------------------------------------------------
// 2. 不正な設定は 400 (両端点で同一メッセージ)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_thinking_type_is_400_on_both_endpoints() {
    let app = test_app();
    let bad = [
        json!("on"),
        json!("Enabled"),
        json!("enabled"),
        json!(""),
        json!(" "),
        json!("true"),
        json!("off "),
        json!(5),
        json!(true),
        json!([]),
        json!([1]),
        json!({}),
        json!({"type": "auto"}),
        json!({"type": ""}),
        json!({"type": null}),
        json!({"type": 5}),
        json!({"type": ["enabled"]}),
        json!({"budget_tokens": 1024}),
    ];
    for t in bad {
        let msg = assert_both_400(&app, with_thinking(t.clone()), &["thinking"]).await;
        // 封筒は Anthropic 形式のまま (param キーを持たない)
        assert!(
            msg.contains("thinking"),
            "thinking 由来のエラーと分からない: {t} -> {msg}"
        );
    }
}

#[tokio::test]
async fn thinking_errors_distinguish_string_and_map_forms() {
    let app = test_app();
    let msg = assert_both_400(&app, with_thinking(json!("bogus")), &["off/brief/full"]).await;
    assert!(msg.contains("unsupported value"), "message = {msg}");
    let msg = assert_both_400(
        &app,
        with_thinking(json!({"type": "bogus"})),
        &["enabled/disabled"],
    )
    .await;
    assert!(msg.contains("thinking.type"), "message = {msg}");
    let msg = assert_both_400(&app, with_thinking(json!(42)), &["string"]).await;
    assert!(msg.contains("off/brief/full"), "message = {msg}");
}

// ---------------------------------------------------------------------------
// 3. 設定は生成上限・停止理由を変えない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn budget_tokens_does_not_raise_max_tokens() {
    let app = test_app();
    let mut b = base_body();
    b["max_tokens"] = json!(1);
    b["thinking"] = json!({"type": "enabled", "budget_tokens": 8000});
    let v = messages_ok(&app, b).await;
    assert_eq!(
        v["stop_reason"], "max_tokens",
        "max_tokens=1 で打ち切られていない (budget_tokens が上限を上げた疑い): {v}"
    );
    assert_eq!(
        v["usage"]["output_tokens"].as_u64().unwrap_or(0),
        1,
        "output_tokens が max_tokens を超えた: {v}"
    );
}

#[tokio::test]
async fn thinking_config_is_accepted_with_stream_true() {
    let app = test_app();
    let mut b = with_thinking(json!({"type": "enabled", "budget_tokens": 2048}));
    b["stream"] = json!(true);
    let (status, body) = post_text(&app, MESSAGES, b).await;
    assert_eq!(status, StatusCode::OK, "SSE が拒否された: {body}");
    assert!(
        body.contains("event: message_start"),
        "SSE に message_start が無い: {body}"
    );
    assert!(
        body.contains("event: message_stop"),
        "SSE に message_stop が無い: {body}"
    );
    // denno は thinking block を応答に出さない (text 専用)
    assert!(
        !body.contains("\"type\":\"thinking\"") && !body.contains("\"type\": \"thinking\""),
        "応答に thinking block が出た: {body}"
    );
    assert!(
        !body.contains("\"type\":\"redacted_thinking\""),
        "応答に redacted_thinking block が出た: {body}"
    );
}

// ---------------------------------------------------------------------------
// 4. 会話履歴中の assistant thinking block (text 専用モデルでは 400)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn assistant_thinking_block_is_400_on_both_endpoints() {
    let app = test_app();
    let msgs = json!([
        user("t0"),
        assistant(json!([
            {"type": "thinking", "thinking": "let me think", "signature": "sig-abc"},
            {"type": "text", "text": "answer"}
        ])),
        user("t1"),
    ]);
    let msg = assert_both_400(&app, body_with(msgs), &["unsupported content block type"]).await;
    assert!(
        msg.contains("thinking"),
        "block type が message に無い: {msg}"
    );
}

#[tokio::test]
async fn redacted_thinking_block_is_400_and_payload_not_echoed() {
    let app = test_app();
    let msgs = json!([
        user("t0"),
        assistant(json!([{"type": "redacted_thinking", "data": SECRET}])),
        user("t1"),
    ]);
    let msg = assert_both_400(&app, body_with(msgs), &["unsupported content block type"]).await;
    assert!(
        msg.contains("redacted_thinking"),
        "block type が message に無い: {msg}"
    );
    assert!(
        !msg.contains(SECRET),
        "redacted_thinking の data が漏れた: {msg}"
    );
    assert!(!msg.contains("data"), "data フィールド名が漏れた: {msg}");
}

#[tokio::test]
async fn thinking_block_in_user_message_is_also_400() {
    let app = test_app();
    let msgs = json!([user(json!([
        {"type": "text", "text": "t0"},
        {"type": "thinking", "thinking": "hmm"}
    ])),]);
    assert_both_400(&app, body_with(msgs), &["unsupported content block type"]).await;
}

#[tokio::test]
async fn thinking_block_after_text_and_tool_use_is_400() {
    let app = test_app();
    // text → tool_use → thinking の順でも block 単位で拒否される
    let msgs = json!([
        user("t0"),
        assistant(json!([
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Tokyo"}},
            {"type": "thinking", "thinking": "hmm"}
        ])),
    ]);
    let msg = assert_both_400(&app, body_with(msgs), &["unsupported content block type"]).await;
    assert!(msg.contains("thinking"), "message = {msg}");
}

#[tokio::test]
async fn minimal_thinking_block_and_non_string_type_are_400() {
    let app = test_app();
    // payload 無し (type だけ) でも同じ 400
    let msgs = json!([
        user("t0"),
        assistant(json!([{"type": "thinking"}])),
        user("t1")
    ]);
    assert_both_400(&app, body_with(msgs), &["unsupported content block type"]).await;
    // type が非文字列なら block 種別は解決できず None として 400
    let msgs = json!([user("t0"), assistant(json!([{"type": 7}])), user("t1")]);
    let msg = assert_both_400(&app, body_with(msgs), &["unsupported content block type"]).await;
    assert!(!msg.contains("panicked"), "message = {msg}");
}

#[tokio::test]
async fn valid_thinking_config_does_not_allow_history_thinking_blocks() {
    let app = test_app();
    // thinking 設定が有効でも履歴の thinking block は受理しない
    // (denno は thinking block を生成しないため、履歴に現れるのは
    //  他実装の会話を持ち込んだ場合だけ。text 専用モデルでは解釈できない)。
    for cfg in [
        json!("full"),
        json!({"type": "enabled", "budget_tokens": 2048}),
    ] {
        let mut b = body_with(json!([
            user("t0"),
            assistant(json!([{"type": "thinking", "thinking": "x"}])),
            user("t1"),
        ]));
        b["thinking"] = cfg.clone();
        assert_both_400(&app, b, &["unsupported content block type"]).await;
    }
}

#[tokio::test]
async fn message_validation_precedes_thinking_config_validation() {
    let app = test_app();
    // 両方不正なときはメッセージ検証のエラーが先 (prepare_chat の順序)
    let mut b = body_with(json!([
        user("t0"),
        assistant(json!([{"type": "thinking", "thinking": "x"}])),
    ]));
    b["thinking"] = json!("bogus");
    let msg = assert_both_400(&app, b, &["unsupported content block type"]).await;
    assert!(
        !msg.contains("off/brief/full"),
        "thinking 設定のエラーが先に出た: {msg}"
    );
}

// ---------------------------------------------------------------------------
// 5. 資格情報 canary を error.message へ反射しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn thinking_string_error_does_not_reflect_credentials() {
    let app = test_app();
    let msg = assert_both_400(&app, with_thinking(json!(SECRET)), &["thinking"]).await;
    assert!(msg.contains(REDACTED), "canary が伏せられていない: {msg}");
}

#[tokio::test]
async fn thinking_map_type_error_does_not_reflect_credentials() {
    let app = test_app();
    let msg = assert_both_400(
        &app,
        with_thinking(json!({"type": SECRET})),
        &["thinking.type"],
    )
    .await;
    assert!(msg.contains(REDACTED), "canary が伏せられていない: {msg}");
}

#[tokio::test]
async fn thinking_nested_value_error_does_not_reflect_credentials() {
    let app = test_app();
    // 配列 / オブジェクトの入れ子に canary を置いても反射しない
    let msg = assert_both_400(&app, with_thinking(json!([SECRET])), &["thinking"]).await;
    assert!(
        msg.contains(REDACTED),
        "配列内の canary が伏せられていない: {msg}"
    );
    // オブジェクト形式は type を読むだけで、値そのものを反射しない
    // (type が無い / 非文字列なら "None" になる)。canary が漏れないことを確認。
    let msg = assert_both_400(
        &app,
        with_thinking(json!({"nested": {"token": SECRET}})),
        &["thinking.type"],
    )
    .await;
    assert!(
        !msg.contains(SECRET),
        "オブジェクト内の canary が漏れた: {msg}"
    );
}
