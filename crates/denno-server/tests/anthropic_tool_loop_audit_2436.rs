//! Task 2436: denno-server Anthropic マルチターン tool_use/tool_result
//! **ターンループ契約**の監査。
//!
//! 対象は `/v1/messages` と `/v1/messages/count_tokens` が共有する
//! `prepare_chat` → `InMessage::to_text` の正規化。ここでは「ループ」
//! (assistant の tool_use → user の tool_result → 次の assistant の tool_use …)
//! を組んだときに、履歴テキストが公式テンプレートと同じ形になることと、
//! ループを壊す入力が 400 の Anthropic 封筒になることを固定する。
//!
//! 検証する契約:
//!
//! - 3 ラウンドのループが、同じ内容を明示テキストで書いた履歴と
//!   **同じプロンプト**になる (`count_tokens` が期待描画のトークン数と一致)
//! - 同期 / SSE で本文・`stop_reason`・usage が一致し、`count_tokens` が
//!   `/v1/messages` の `usage.input_tokens` と一致する
//! - `is_error` は省略可能な boolean で、値は履歴テキストに織り込まれない
//!   (true / false / 省略で同じプロンプト)。型違いは 400
//! - 空の tool_result (`content` 省略 / null / "" / [] / 空 text block) は
//!   受理され、`<tool_response>` の空本文として同じプロンプトになる
//! - 1 つの user メッセージに複数の tool_result を置いたとき、**ブロックの
//!   出現順**がそのまま `<tool_response>` の順になる (id 順に並べ替えない)
//! - user ターンの text と tool_result の混在、assistant ターンの text と
//!   tool_use の混在が、明示テキストと同じ連結規則 (`\n` / `\n\n`) になる
//! - ループを壊す入力は 400: 後方の tool_use を先に参照する tool_result、
//!   ラウンドをまたぐ tool_use.id の重複、未知の tool_use_id、後半ラウンドの
//!   `is_error` 非 bool、空の content 配列、role と block の不整合
//! - `stream: true` でもループ不正は SSE を開かず 400 の JSON 封筒
//!
//! fixture は `tests/anthropic_tool_result_1324.rs` と同一系統
//! (ダミーモデル + ダミートークナイザ)。GPU 不要・sleep 無し・ネットワーク
//! 不要。`src/` の数値経路には触れない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, long_context_engine};
use denno_engine::ChatMessage;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const SYSTEM: &str = "You are a test.";

fn test_app() -> Router {
    let engine = long_context_engine("denno-test", None).unwrap();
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

async fn post_raw(app: &Router, uri: &str, body: &Value) -> (StatusCode, HeaderMap, String) {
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
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, HeaderMap, Value) {
    let (status, headers, text) = post_raw(app, uri, body).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, headers, v)
}

fn with_stream(mut body: Value, on: bool) -> Value {
    body["stream"] = json!(on);
    body
}

/// 同期応答 (200 を前提)。
async fn nonstream(app: &Router, body: Value) -> Value {
    let (status, _, v) = post_json(app, MESSAGES, &with_stream(body, false)).await;
    assert_eq!(status, StatusCode::OK, "同期応答が 200 でない: {v}");
    v
}

/// SSE 応答 (200 を前提)。`ping` 以外の `data:` イベントを返す。
async fn sse_events(app: &Router, body: Value) -> Vec<Value> {
    let (status, headers, text) = post_raw(app, MESSAGES, &with_stream(body, true)).await;
    let ct = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert_eq!(status, StatusCode::OK, "SSE 応答が 200 でない: {text}");
    assert!(
        ct.starts_with("text/event-stream"),
        "content-type が SSE でない: {ct:?}"
    );
    let mut events = Vec::new();
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] != "ping" {
                events.push(v);
            }
        }
    }
    events
}

fn find<'a>(events: &'a [Value], ty: &str) -> &'a Value {
    events
        .iter()
        .find(|e| e["type"] == ty)
        .unwrap_or_else(|| panic!("{ty} イベントが無い: {events:?}"))
}

fn sse_text(events: &[Value]) -> String {
    let mut out = String::new();
    for e in events {
        if e["type"] == "content_block_delta" && e["delta"]["type"] == "text_delta" {
            out.push_str(e["delta"]["text"].as_str().unwrap_or_default());
        }
    }
    out
}

fn sse_usage(events: &[Value]) -> Value {
    let mut merged = find(events, "message_start")["message"]["usage"].clone();
    if let Some(obj) = find(events, "message_delta")["usage"].as_object() {
        for (k, v) in obj {
            merged[k] = v.clone();
        }
    }
    merged
}

fn text_of(v: &Value) -> &str {
    v["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("content[0].text が文字列でない: {v}"))
}

fn input_tokens_of(v: &Value) -> u64 {
    v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.input_tokens が無い: {v}"))
}

/// Anthropic の 400 封筒を厳密に検証し、`error.message` を返す。
fn assert_clean_error(
    status: StatusCode,
    headers: &HeaderMap,
    v: &Value,
    must_contain: &[&str],
) -> String {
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
    let mut top_keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    top_keys.sort_unstable();
    assert_eq!(top_keys, vec!["error", "type"], "封筒に余計なキー: {v}");

    assert_eq!(v["type"], "error", "body = {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut err_keys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    err_keys.sort_unstable();
    assert_eq!(err_keys, vec!["message", "type"], "error のキーが余計: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");

    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace"] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    for needle in must_contain {
        assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
    }
    msg.to_string()
}

/// 両端点が同じ 400 封筒を返すことを確認する。
async fn assert_both_400(app: &Router, body: Value, must_contain: &[&str]) {
    let (s1, h1, v1) = post_json(app, MESSAGES, &body).await;
    let msg1 = assert_clean_error(s1, &h1, &v1, must_contain);
    let (s2, h2, v2) = post_json(app, COUNT, &body).await;
    let msg2 = assert_clean_error(s2, &h2, &v2, must_contain);
    assert_eq!(msg1, msg2, "両端点で error.message が違う");
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "system": SYSTEM,
        "max_tokens": 8,
        "temperature": 0.0,
        // brief (既定) は system 冒頭へ誘導文を注入するので、期待描画を
        // 固定するため off にする (fallback テンプレートは thinking を見ない)。
        "thinking": "off",
    })
}

fn tool_defs() -> Value {
    json!([{
        "name": "get_weather",
        "description": "weather lookup",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }])
}

fn body_with(messages: Value) -> Value {
    let mut body = base_body();
    body["tools"] = tool_defs();
    body["messages"] = messages;
    body
}

fn user(content: Value) -> Value {
    json!({"role": "user", "content": content})
}

fn assistant(content: Value) -> Value {
    json!({"role": "assistant", "content": content})
}

fn tool_use(id: &str, name: &str, city: &str) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": {"city": city}})
}

fn tool_result(id: &str, content: Value) -> Value {
    json!({"type": "tool_result", "tool_use_id": id, "content": content})
}

fn tool_result_err(id: &str, content: Value, is_error: bool) -> Value {
    json!({
        "type": "tool_result",
        "tool_use_id": id,
        "content": content,
        "is_error": is_error,
    })
}

/// `src/lib.rs::tool_use_to_xml` の契約 (パラメータ 1 個)。
fn xml(name: &str, param: &str, value: &str) -> String {
    format!(
        "<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>"
    )
}

/// `src/lib.rs` の tool_result 織り込み形。
fn resp(body: &str) -> String {
    format!("<tool_response>\n{body}\n</tool_response>")
}

/// 明示テキスト履歴から、サーバーと同じ描画 (fallback テンプレート) と
/// トークナイズを通したトークン数。`count_tokens` の期待値。
fn expected_tokens(messages: &[(&str, String)]) -> usize {
    let tok = dummy_tokenizer().unwrap();
    let msgs: Vec<ChatMessage> = messages
        .iter()
        .map(|(role, content)| ChatMessage {
            role: (*role).to_string(),
            content: content.clone(),
        })
        .collect();
    let prompt = tok
        .apply_chat_template(Some(SYSTEM), &msgs, None, Some(false))
        .unwrap();
    tok.encode(&prompt).unwrap().len()
}

async fn count_tokens(app: &Router, body: &Value) -> u64 {
    let (status, _, v) = post_json(app, COUNT, body).await;
    assert_eq!(status, StatusCode::OK, "count_tokens が 200 でない: {v}");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が無い: {v}"))
}

// ---------------------------------------------------------------------------
// A. ループ全体の正規化 (明示テキストとの一致)
// ---------------------------------------------------------------------------

/// 3 ラウンド (assistant tool_use → user tool_result) のループ。
fn three_rounds() -> Value {
    json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
        user(json!([tool_result("toolu_1", json!("sunny 25C"))])),
        assistant(json!([tool_use("toolu_2", "get_weather", "Osaka")])),
        user(json!([tool_result("toolu_2", json!("rain 18C"))])),
        assistant(json!([tool_use("toolu_3", "get_weather", "Kyoto")])),
        user(json!([tool_result("toolu_3", json!("cloudy 20C"))])),
    ])
}

fn three_rounds_explicit() -> Vec<(&'static str, String)> {
    vec![
        ("user", "weather?".to_string()),
        ("assistant", xml("get_weather", "city", "Tokyo")),
        ("user", resp("sunny 25C")),
        ("assistant", xml("get_weather", "city", "Osaka")),
        ("user", resp("rain 18C")),
        ("assistant", xml("get_weather", "city", "Kyoto")),
        ("user", resp("cloudy 20C")),
    ]
}

#[tokio::test]
async fn three_round_loop_matches_explicit_text_prompt() {
    let app = test_app();
    let body = body_with(three_rounds());
    let want = expected_tokens(&three_rounds_explicit()) as u64;

    assert_eq!(
        count_tokens(&app, &body).await,
        want,
        "3 ラウンドのループが明示テキストと同じプロンプトになっていない"
    );
    let ns = nonstream(&app, body.clone()).await;
    assert_eq!(
        input_tokens_of(&ns),
        want,
        "usage.input_tokens が期待描画と違う"
    );
    assert_eq!(
        count_tokens(&app, &body).await,
        input_tokens_of(&ns),
        "count_tokens と /v1/messages の usage が違う"
    );

    // 負の対照: tool_result を `<tool_response>` で包まない履歴とは
    // トークン数が違う (上の一致が空振りでないことの確認)。
    let mut unwrapped = three_rounds_explicit();
    unwrapped[2].1 = "sunny 25C".to_string();
    assert_ne!(
        expected_tokens(&unwrapped) as u64,
        want,
        "包みの有無でトークン数が変わらない = 比較が鈍すぎる"
    );
}

#[tokio::test]
async fn three_round_loop_stream_matches_sync() {
    let app = test_app();
    let body = body_with(three_rounds());

    let ns = nonstream(&app, body.clone()).await;
    let ev = sse_events(&app, body).await;

    assert_eq!(sse_text(&ev), text_of(&ns), "SSE と同期で本文が違う");
    assert_eq!(
        find(&ev, "message_delta")["delta"]["stop_reason"],
        ns["stop_reason"],
        "stop_reason が違う"
    );
    // usage の cache 内訳は直前リクエストの prefix cache 状態で変わるため、
    // ループ契約として比べるのは input/output のトークン数だけにする。
    let su = sse_usage(&ev);
    let nu = &ns["usage"];
    assert_eq!(
        su["input_tokens"], nu["input_tokens"],
        "input_tokens が違う"
    );
    assert_eq!(
        su["output_tokens"], nu["output_tokens"],
        "output_tokens が違う"
    );
}

#[tokio::test]
async fn eight_round_loop_accumulates_ids_and_counts_match() {
    let app = test_app();
    let mut messages = vec![user(json!("weather?"))];
    let mut expected: Vec<(&'static str, String)> = vec![("user", "weather?".to_string())];
    for i in 0..8u32 {
        let id = format!("toolu_{i}");
        let city = format!("C{i}");
        messages.push(assistant(json!([tool_use(&id, "get_weather", &city)])));
        messages.push(user(json!([tool_result(&id, json!(format!("r{i}")))])));
        expected.push(("assistant", xml("get_weather", "city", &city)));
        expected.push(("user", resp(&format!("r{i}"))));
    }
    let body = body_with(json!(messages));
    let want = expected_tokens(&expected) as u64;
    assert_eq!(count_tokens(&app, &body).await, want);
    let ns = nonstream(&app, body).await;
    assert_eq!(input_tokens_of(&ns), want);
}

// ---------------------------------------------------------------------------
// B. is_error
// ---------------------------------------------------------------------------

#[tokio::test]
async fn is_error_does_not_change_prompt_across_rounds() {
    let app = test_app();
    let want = expected_tokens(&three_rounds_explicit()) as u64;

    // 1 ラウンド目をエラー、2 ラウンド目を成功にした「失敗→再試行」ループ。
    let messages = json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
        user(json!([tool_result_err(
            "toolu_1",
            json!("sunny 25C"),
            true
        )])),
        assistant(json!([tool_use("toolu_2", "get_weather", "Osaka")])),
        user(json!([tool_result_err(
            "toolu_2",
            json!("rain 18C"),
            false
        )])),
        assistant(json!([tool_use("toolu_3", "get_weather", "Kyoto")])),
        user(json!([tool_result("toolu_3", json!("cloudy 20C"))])),
    ]);
    let body = body_with(messages);
    assert_eq!(
        count_tokens(&app, &body).await,
        want,
        "is_error が履歴テキストへ織り込まれている"
    );
    assert_eq!(input_tokens_of(&nonstream(&app, body).await), want);
}

#[tokio::test]
async fn is_error_non_bool_in_later_round_is_400() {
    let app = test_app();
    for bad in [json!("true"), json!(1), json!([true]), json!({"v": true})] {
        let mut result = tool_result("toolu_2", json!("rain"));
        result["is_error"] = bad.clone();
        let body = body_with(json!([
            user(json!("weather?")),
            assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
            user(json!([tool_result("toolu_1", json!("sunny"))])),
            assistant(json!([tool_use("toolu_2", "get_weather", "Osaka")])),
            user(json!([result])),
        ]));
        assert_both_400(&app, body, &["tool_result.is_error must be a boolean"]).await;
    }
}

// ---------------------------------------------------------------------------
// C. 空の tool_result
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_tool_result_forms_share_one_prompt() {
    let app = test_app();
    let want = expected_tokens(&[
        ("user", "weather?".to_string()),
        ("assistant", xml("get_weather", "city", "Tokyo")),
        ("user", resp("")),
    ]) as u64;

    let mut forms: Vec<Value> = vec![
        json!({"type": "tool_result", "tool_use_id": "toolu_1"}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": null}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": ""}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": []}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1",
               "content": [{"type": "text", "text": ""}]}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1",
               "content": [{"type": "text"}]}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1",
               "content": [{"type": "text", "text": null}]}),
        json!({"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true}),
    ];
    // 複数 text block の空連結も同じ本文になる
    forms.push(json!({"type": "tool_result", "tool_use_id": "toolu_1",
                      "content": [{"type": "text", "text": ""},
                                  {"type": "text", "text": ""}]}));

    for form in forms {
        let body = body_with(json!([
            user(json!("weather?")),
            assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
            user(json!([form.clone()])),
        ]));
        assert_eq!(
            count_tokens(&app, &body).await,
            want,
            "空 tool_result の本文が揃っていない: {form}"
        );
        let ns = nonstream(&app, body).await;
        assert_eq!(input_tokens_of(&ns), want, "usage が揃っていない: {form}");
    }
}

// ---------------------------------------------------------------------------
// D. 複数 tool_result と混在ブロックの順序
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multiple_tool_results_keep_block_order() {
    let app = test_app();
    // assistant は A → B の順、user は B → A の順に返す。
    // サーバーは id 順に並べ替えず、ブロックの出現順を保つ。
    let body = body_with(json!([
        user(json!("two cities")),
        assistant(json!([
            tool_use("toolu_a", "get_weather", "Tokyo"),
            tool_use("toolu_b", "get_weather", "Osaka"),
        ])),
        user(json!([
            tool_result("toolu_b", json!("bravo")),
            tool_result("toolu_a", json!("alpha")),
        ])),
    ]));
    let want = expected_tokens(&[
        ("user", "two cities".to_string()),
        (
            "assistant",
            format!(
                "{}\n\n{}",
                xml("get_weather", "city", "Tokyo"),
                xml("get_weather", "city", "Osaka")
            ),
        ),
        ("user", format!("{}\n{}", resp("bravo"), resp("alpha"))),
    ]) as u64;
    assert_eq!(count_tokens(&app, &body).await, want);
    assert_eq!(input_tokens_of(&nonstream(&app, body).await), want);
}

#[tokio::test]
async fn text_and_tool_result_blocks_follow_block_order() {
    let app = test_app();
    let base = vec![
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
    ];
    let cases: Vec<(Value, String)> = vec![
        (
            json!([{"type": "text", "text": "note"},
                   tool_result("toolu_1", json!("sunny"))]),
            format!("note\n{}", resp("sunny")),
        ),
        (
            json!([tool_result("toolu_1", json!("sunny")),
                   {"type": "text", "text": "note"}]),
            format!("{}\nnote", resp("sunny")),
        ),
    ];
    for (blocks, user_text) in cases {
        let mut messages = base.clone();
        messages.push(user(blocks.clone()));
        let body = body_with(json!(messages));
        let want = expected_tokens(&[
            ("user", "weather?".to_string()),
            ("assistant", xml("get_weather", "city", "Tokyo")),
            ("user", user_text),
        ]) as u64;
        assert_eq!(
            count_tokens(&app, &body).await,
            want,
            "text と tool_result の連結順が違う: {blocks}"
        );
    }
}

#[tokio::test]
async fn assistant_text_and_tool_use_join_with_blank_line() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([
            {"type": "text", "text": "checking"},
            tool_use("toolu_1", "get_weather", "Tokyo"),
        ])),
        user(json!([tool_result("toolu_1", json!("sunny"))])),
    ]));
    let want = expected_tokens(&[
        ("user", "weather?".to_string()),
        (
            "assistant",
            format!("checking\n\n{}", xml("get_weather", "city", "Tokyo")),
        ),
        ("user", resp("sunny")),
    ]) as u64;
    assert_eq!(count_tokens(&app, &body).await, want);
}

#[tokio::test]
async fn consecutive_user_turns_are_accepted_without_reordering() {
    // denno は user/assistant の厳密な交互を強制しない (tool_result の後に
    // 同じ user ターンが続いても、出現順のまま 1 メッセージとして扱う)。
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
        user(json!([tool_result("toolu_1", json!("sunny"))])),
        user(json!("thanks")),
    ]));
    let want = expected_tokens(&[
        ("user", "weather?".to_string()),
        ("assistant", xml("get_weather", "city", "Tokyo")),
        ("user", resp("sunny")),
        ("user", "thanks".to_string()),
    ]) as u64;
    assert_eq!(count_tokens(&app, &body).await, want);
    assert_eq!(input_tokens_of(&nonstream(&app, body).await), want);
}

// ---------------------------------------------------------------------------
// E. ループを壊す入力は 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_result_before_its_tool_use_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        user(json!([tool_result("toolu_1", json!("sunny"))])),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
    ]));
    assert_both_400(
        &app,
        body,
        &["does not match any tool_use block in a previous assistant message"],
    )
    .await;
}

#[tokio::test]
async fn tool_result_referencing_a_later_round_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
        user(json!([
            tool_result("toolu_1", json!("sunny")),
            tool_result("toolu_2", json!("rain"))
        ])),
        assistant(json!([tool_use("toolu_2", "get_weather", "Osaka")])),
        user(json!([tool_result("toolu_2", json!("rain"))])),
    ]));
    assert_both_400(
        &app,
        body,
        &["does not match any tool_use block in a previous assistant message"],
    )
    .await;
}

#[tokio::test]
async fn duplicate_tool_use_id_across_rounds_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_dup", "get_weather", "Tokyo")])),
        user(json!([tool_result("toolu_dup", json!("sunny"))])),
        assistant(json!([tool_use("toolu_dup", "get_weather", "Osaka")])),
    ]));
    assert_both_400(&app, body, &["duplicate id", "toolu_dup"]).await;
}

#[tokio::test]
async fn unknown_tool_result_id_in_later_round_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
        user(json!([tool_result("toolu_1", json!("sunny"))])),
        assistant(json!([tool_use("toolu_2", "get_weather", "Osaka")])),
        user(json!([tool_result("toolu_9", json!("rain"))])),
    ]));
    assert_both_400(
        &app,
        body,
        &["does not match any tool_use block in a previous assistant message"],
    )
    .await;
}

#[tokio::test]
async fn role_block_mismatch_breaks_the_loop_with_400() {
    let app = test_app();
    // user ターンの tool_use
    let body = body_with(json!([user(json!([tool_use(
        "toolu_1",
        "get_weather",
        "Tokyo"
    )])),]));
    assert_both_400(&app, body, &["tool_use block is only allowed in assistant"]).await;

    // assistant ターンの tool_result
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_result("toolu_1", json!("sunny"))])),
    ]));
    assert_both_400(&app, body, &["tool_result block is only allowed in user"]).await;
}

#[tokio::test]
async fn empty_content_array_in_later_user_turn_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_use("toolu_1", "get_weather", "Tokyo")])),
        user(json!([tool_result("toolu_1", json!("sunny"))])),
        user(json!([])),
    ]));
    assert_both_400(&app, body, &["at least one content block"]).await;
}

#[tokio::test]
async fn invalid_loop_with_stream_true_is_a_400_json_envelope() {
    let app = test_app();
    let body = with_stream(
        body_with(json!([
            user(json!("weather?")),
            user(json!([tool_result("toolu_404", json!("sunny"))])),
        ])),
        true,
    );
    let (status, headers, text) = post_raw(&app, MESSAGES, &body).await;
    assert!(
        !text.contains("event:"),
        "400 なのに SSE を開いている: {text}"
    );
    let v: Value = serde_json::from_str(&text).expect("400 が JSON 封筒でない");
    assert_clean_error(
        status,
        &headers,
        &v,
        &["does not match any tool_use block in a previous assistant message"],
    );
}
