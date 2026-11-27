//! Task 2454: Anthropic `/v1/messages` の role 交互性・空 messages・system 形式の
//! 境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_params_edge_1539.rs`: system 文字列 / text block 配列の同一性、
//!   stop_sequences、metadata、thinking の受理境界
//! - `anthropic_blocks_edge_1264.rs`: system ブロックの**検証** (入れ子・空 text・
//!   非対応 type) と `cache_control` 無視
//! - `anthropic_count_tokens_audit_2231.rs`: 不正ボディの `/v1/messages` と
//!   `count_tokens` の**本文一致** (代表例のみ)
//! - 本ファイル: **会話列の形**に限定する
//!   - `messages` 空 / 欠落 / null / 非配列 → 400 (両端点で同一本文)
//!   - 未知 role (`system` / `tool` / 空文字 / 大文字小文字 / 前後空白) → 400
//!   - 連続する user / user、assistant / assistant、assistant 先頭を**拒否しない**
//!     (role 交互の強制はしない) ことと、1 メッセージあたりのトークン増分
//!   - `system` の文字列と text block 配列が同じ実効プロンプトになること
//!     (空文字列 / 空配列 / null / 複数ブロック / `cache_control` 付き)
//!   - 空白のみの system は**文字列なら受理**され、text block なら 400 という
//!     非対称 (`system_to_text` の仕様)
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。プロンプト末尾は
//! fallback テンプレートの `assistant:` ([UNK] = 20) なので、生成は常に
//! `t5 t6 t7 t8 t9 t10 t11` + EOS (7 トークン) になる。GPU 不要・`src/` 変更なし。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";

/// greedy 時の全文 (EOS の直前まで)
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";

fn app() -> Router {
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

async fn post_raw(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, Value) {
    let (status, text) = post_raw(app, uri, &body.to_string()).await;
    let v = serde_json::from_str(&text).unwrap_or_else(|_| panic!("JSON でない: {text}"));
    (status, v)
}

/// 生成の基本ボディ (EOS まで 7 トークン)。
fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

/// `messages` だけ差し替えたボディ。
fn body_with(messages: Value) -> Value {
    let mut body = base_body();
    body["messages"] = messages;
    body
}

async fn nonstream(app: &Router, body: &Value) -> Value {
    let mut body = body.clone();
    body["stream"] = json!(false);
    let (status, v) = post_json(app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    v
}

async fn count_tokens(app: &Router, body: &Value) -> u64 {
    let mut body = body.clone();
    body.as_object_mut().unwrap().remove("stream");
    let (status, v) = post_json(app, COUNT_TOKENS, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {v}"))
}

fn text_of(v: &Value) -> String {
    v["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content が配列でない: {v}"))
        .iter()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect()
}

/// 200 応答が Anthropic の message 封筒として妥当であること。
fn assert_message(v: &Value) {
    assert_eq!(v["type"], "message", "body = {v}");
    assert!(v["content"].is_array(), "content が配列でない: {v}");
    assert!(v["usage"]["input_tokens"].is_u64(), "body = {v}");
    assert!(v["usage"]["output_tokens"].is_u64(), "body = {v}");
}

/// 400 封筒を検証し、`error.message` を返す。
fn assert_error_envelope(status: StatusCode, v: &Value) -> String {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_eq!(v["type"], "error", "body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    assert!(
        v.get("content").is_none(),
        "400 なのに message 本文が返った: {v}"
    );
    msg.to_string()
}

/// 400 を両端点で受け、本文が完全一致することを確認する。
async fn assert_error_on_both(app: &Router, body: &Value, needle: &str) -> String {
    let (s_msg, v_msg) = post_json(app, MESSAGES, body).await;
    let msg = assert_error_envelope(s_msg, &v_msg);
    assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
    let (s_cnt, v_cnt) = post_json(app, COUNT_TOKENS, body).await;
    assert_error_envelope(s_cnt, &v_cnt);
    assert_eq!(v_cnt, v_msg, "端点で 400 本文が違う");
    msg
}

/// 決定論的に greedy と同じ列になることを確認する (usage と count_tokens の一致込み)。
async fn assert_greedy(app: &Router, body: &Value, label: &str) {
    let v = nonstream(app, body).await;
    assert_message(&v);
    assert_eq!(v["stop_reason"], "end_turn", "{label}: v = {v}");
    assert_eq!(v["usage"]["output_tokens"], 8, "{label}: v = {v}");
    assert_eq!(text_of(&v), GREEDY, "{label}: v = {v}");
    let n = count_tokens(app, body).await;
    assert_eq!(
        v["usage"]["input_tokens"], n,
        "{label}: usage と count_tokens が不一致"
    );
}

/// 2 つのボディが同じ実効プロンプト・同じ生成結果になることを確認する。
async fn assert_same_prompt(app: &Router, a: &Value, b: &Value, label: &str) {
    let va = nonstream(app, a).await;
    let vb = nonstream(app, b).await;
    assert_message(&va);
    assert_message(&vb);
    assert_eq!(
        va["usage"]["input_tokens"], vb["usage"]["input_tokens"],
        "{label}: input_tokens が違う"
    );
    assert_eq!(va["stop_reason"], vb["stop_reason"], "{label}: stop_reason");
    assert_eq!(text_of(&va), text_of(&vb), "{label}: 生成結果が違う");
    assert_eq!(
        count_tokens(app, a).await,
        count_tokens(app, b).await,
        "{label}: count_tokens が違う"
    );
}

// ---------------------------------------------------------------------------
// messages が空 / 欠落 / null / 非配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_messages_is_400_on_both_endpoints() {
    let app = app();
    let body = body_with(json!([]));
    let msg = assert_error_on_both(&app, &body, "at least one message is required").await;
    assert!(msg.contains("messages"), "message = {msg}");

    // 空配列は「会話無し」として明示的に拒否される (生成には流れない)。
    let (status, v) = post_json(&app, MESSAGES, &body).await;
    assert_error_envelope(status, &v);
}

#[tokio::test]
async fn missing_or_non_array_messages_is_400_json_body_error() {
    let app = app();

    // フィールド欠落。
    let mut missing = base_body();
    missing.as_object_mut().unwrap().remove("messages");
    assert_error_on_both(&app, &missing, "invalid request body").await;

    // null / オブジェクト / 文字列 / 数値 / 配列内 null。
    for bad in [
        Value::Null,
        json!({}),
        json!({"role": "user", "content": "t0"}),
        json!("t0"),
        json!(1),
        json!([null]),
        json!([{"role": "user"}]),
    ] {
        let body = body_with(bad.clone());
        let msg = assert_error_on_both(&app, &body, "invalid request body").await;
        assert!(!msg.is_empty(), "bad = {bad}");
    }
}

// ---------------------------------------------------------------------------
// 未知 role
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_roles_are_400_on_both_endpoints() {
    let app = app();
    // Anthropic 経路は user / assistant の完全一致のみを受理する
    // (`system` ロールや大文字小文字・前後空白はすべて 400)。
    for role in [
        "system",
        "tool",
        "developer",
        "",
        "USER",
        "User",
        "Assistant",
        " user",
        "assistant ",
    ] {
        let body = body_with(json!([{"role": role, "content": "t0"}]));
        let msg = assert_error_on_both(&app, &body, "messages[].role").await;
        assert!(
            msg.contains("must be \"user\" or \"assistant\""),
            "role = {role:?}: message = {msg}"
        );
        assert!(
            msg.contains(&format!("got {role:?}")),
            "role = {role:?} が文言に無い: {msg}"
        );
    }
}

#[tokio::test]
async fn missing_or_non_string_role_is_400_json_body_error() {
    let app = app();
    for messages in [
        json!([{"content": "t0"}]),
        json!([{"role": 42, "content": "t0"}]),
        json!([{"role": null, "content": "t0"}]),
        json!([{"role": ["user"], "content": "t0"}]),
        json!([{"role": {"name": "user"}, "content": "t0"}]),
    ] {
        let body = body_with(messages);
        assert_error_on_both(&app, &body, "invalid request body").await;
    }
}

#[tokio::test]
async fn unknown_role_is_reported_before_content_validation() {
    let app = app();
    // role 検証は content の変換より先。空 content 配列でも role の 400 が勝つ。
    let body = body_with(json!([{"role": "system", "content": []}]));
    let msg = assert_error_on_both(&app, &body, "messages[].role").await;
    assert!(
        !msg.contains("at least one content block"),
        "content のエラーが先に出た: {msg}"
    );

    // 2 件目が不正 role でもリクエスト全体が 400 になる。
    let body = body_with(json!([
        {"role": "user", "content": "t0"},
        {"role": "system", "content": "t1"},
    ]));
    let msg = assert_error_on_both(&app, &body, "messages[].role").await;
    assert!(msg.contains("got \"system\""), "message = {msg}");
}

// ---------------------------------------------------------------------------
// 連続する同一 role / assistant 先頭 (交互性は強制しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn consecutive_same_role_turns_are_accepted() {
    let app = app();
    let cases = [
        (
            "user,user",
            json!([
                {"role": "user", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "assistant,assistant",
            json!([
                {"role": "assistant", "content": "t0"},
                {"role": "assistant", "content": "t1"},
            ]),
        ),
        (
            "assistant first",
            json!([
                {"role": "assistant", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "assistant only",
            json!([{"role": "assistant", "content": "t0"}]),
        ),
        (
            "user,assistant,user",
            json!([
                {"role": "user", "content": "t0"},
                {"role": "assistant", "content": "t1"},
                {"role": "user", "content": "t2"},
            ]),
        ),
        (
            "user x3",
            json!([
                {"role": "user", "content": "t0"},
                {"role": "user", "content": "t1"},
                {"role": "user", "content": "t2"},
            ]),
        ),
    ];
    for (label, messages) in cases {
        assert_greedy(&app, &body_with(messages), label).await;
    }
}

#[tokio::test]
async fn each_additional_message_adds_three_prompt_tokens() {
    let app = app();
    // 空白 pre-tokenizer は語と句読点を分けるため、fallback テンプレートの
    // `user: t1\n\n` は "user" / ":" / "t1" の 3 トークンになる。role 名
    // (user / assistant) はどちらも同じ 3 トークンで、content は t0 / t1 が
    // 各 1 トークンなので、メッセージ 1 件あたり +3 トークン。
    let base = count_tokens(&app, &body_with(json!([{"role": "user", "content": "t0"}]))).await;

    let two_user = count_tokens(
        &app,
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "user", "content": "t1"},
        ])),
    )
    .await;
    assert_eq!(two_user, base + 3, "user,user");

    let two_mixed = count_tokens(
        &app,
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "assistant", "content": "t1"},
        ])),
    )
    .await;
    assert_eq!(two_mixed, base + 3, "user,assistant");

    let assistant_only = count_tokens(
        &app,
        &body_with(json!([{"role": "assistant", "content": "t0"}])),
    )
    .await;
    assert_eq!(assistant_only, base, "assistant 先頭でも同じ形");

    let three = count_tokens(
        &app,
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "user", "content": "t1"},
            {"role": "user", "content": "t2"},
        ])),
    )
    .await;
    assert_eq!(three, base + 6, "user x3");

    // content が 2 トークンなら +1 (role マーカー分のみ増える)。
    let wide = count_tokens(
        &app,
        &body_with(json!([{"role": "user", "content": "t0 t1"}])),
    )
    .await;
    assert_eq!(wide, base + 1, "content 2 トークン");
}

// ---------------------------------------------------------------------------
// system: 文字列と text block 配列の同一性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn string_and_single_block_system_are_equivalent() {
    let app = app();
    for text in ["t1 t2", "hello world", "You are a test.", "a"] {
        let mut as_string = base_body();
        as_string["system"] = json!(text);
        let mut as_blocks = base_body();
        as_blocks["system"] = json!([{"type": "text", "text": text}]);
        assert_same_prompt(
            &app,
            &as_string,
            &as_blocks,
            &format!("system={text:?} の文字列/単一ブロック"),
        )
        .await;
    }
}

#[tokio::test]
async fn multi_block_system_equals_concatenated_string() {
    let app = app();
    let cases = [
        (
            "t1 t2",
            json!([{"type": "text", "text": "t1 "}, {"type": "text", "text": "t2"}]),
        ),
        (
            "You are a test.",
            json!([
                {"type": "text", "text": "You are "},
                {"type": "text", "text": "a test."},
            ]),
        ),
        (
            "a b c",
            json!([
                {"type": "text", "text": "a "},
                {"type": "text", "text": "b "},
                {"type": "text", "text": "c"},
            ]),
        ),
    ];
    for (plain, blocks) in cases {
        let mut as_string = base_body();
        as_string["system"] = json!(plain);
        let mut as_blocks = base_body();
        as_blocks["system"] = blocks;
        assert_same_prompt(
            &app,
            &as_string,
            &as_blocks,
            &format!("複数ブロックの連結 = {plain:?}"),
        )
        .await;
    }
}

#[tokio::test]
async fn cache_control_on_system_blocks_is_ignored() {
    let app = app();
    let mut plain = base_body();
    plain["system"] = json!([{"type": "text", "text": "t1 "}, {"type": "text", "text": "t2"}]);
    let mut decorated = base_body();
    decorated["system"] = json!([
        {"type": "text", "text": "t1 ", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "t2", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
    ]);
    assert_same_prompt(&app, &plain, &decorated, "cache_control 付きブロック").await;
}

#[tokio::test]
async fn empty_system_forms_match_omitted_system() {
    let app = app();
    let omitted = base_body();

    let mut empty_string = base_body();
    empty_string["system"] = json!("");

    let mut empty_array = base_body();
    empty_array["system"] = json!([]);

    // `Option<serde_json::Value>` は JSON null を None として受けるため、
    // `system: null` も未指定と同じ実効プロンプトになる。
    let mut null_system = base_body();
    null_system["system"] = Value::Null;

    assert_same_prompt(&app, &omitted, &empty_string, "system=\"\"").await;
    assert_same_prompt(&app, &omitted, &empty_array, "system=[]").await;
    assert_same_prompt(&app, &omitted, &null_system, "system=null").await;
    assert_same_prompt(&app, &empty_string, &empty_array, "\"\" vs []").await;
}

#[tokio::test]
async fn whitespace_only_system_string_is_accepted_but_block_is_400() {
    let app = app();
    // 文字列 system は空白のみでも受理され (brief 誘導文 + 元の空白)、
    // text block は `text.trim().is_empty()` で 400 になる非対称。
    for ws in [" ", "\n", "\t  "] {
        let mut as_string = base_body();
        as_string["system"] = json!(ws);
        assert_greedy(&app, &as_string, &format!("system={ws:?} 文字列")).await;

        let mut as_blocks = base_body();
        as_blocks["system"] = json!([{"type": "text", "text": ws}]);
        let msg = assert_error_on_both(&app, &as_blocks, "text blocks must be non-empty").await;
        assert!(msg.contains("system[0].text"), "message = {msg}");
    }
}

// ---------------------------------------------------------------------------
// system: 型違い / 非 text ブロック
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_text_system_forms_are_400_on_both_endpoints() {
    let app = app();
    for bad in [
        json!(42),
        json!(true),
        json!({}),
        json!([42]),
        json!([{"type": "text"}]),
        json!([{"type": "text", "text": 42}]),
        json!([{"type": "image", "source": {"type": "base64", "data": "AA=="}}]),
        json!([{"type": "text", "text": "t1"}, {"type": "image"}]),
    ] {
        let mut body = base_body();
        body["system"] = bad.clone();
        assert_error_on_both(&app, &body, "system").await;
    }
}

// ---------------------------------------------------------------------------
// 400 の後も通常リクエストが通る (スロット残留なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn requests_after_role_and_system_errors_are_processed_normally() {
    let app = app();
    let bad_bodies = [
        body_with(json!([])),
        body_with(json!([{"role": "tool", "content": "t0"}])),
        body_with(json!([{"role": "user", "content": "t0"}, {"role": "system", "content": "t1"}])),
    ];
    for body in bad_bodies {
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
    }

    let mut bad_system = base_body();
    bad_system["system"] = json!([{"type": "text", "text": " "}]);
    let (status, v) = post_json(&app, MESSAGES, &bad_system).await;
    assert_error_envelope(status, &v);

    assert_greedy(&app, &base_body(), "after 400").await;
}
