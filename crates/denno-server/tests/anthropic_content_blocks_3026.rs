//! task 3026: Anthropic `/v1/messages` の content block 配列
//! (text / tool_use / tool_result / thinking 混在) の順序と検証の監査。
//!
//! 監査対象:
//!
//! 1. 順序: 複数ブロックを混在させたとき、`to_text` の連結順が配列順のまま
//!    保たれ、等価な単一文字列の content と同一プロンプト (同一 token 数) に
//!    なること。text の連結に区切りが入らないこと、text→tool_use は空行区切り、
//!    tool_use→text は区切り無し、複数 tool_result は改行 1 個で連結されること。
//! 2. 空配列: `messages[].content: []` は 400、`tool_result.content: []` は
//!    空本文として 200。
//! 3. 未知 block type: `thinking` / `redacted_thinking` / `image` / 未知 type は
//!    400 (`unsupported content block type`)。
//! 4. 必須フィールド欠落: text block の `text`、tool_use の `id` / `name`、
//!    tool_result の `tool_use_id` が欠落 / 型違いなら 400。
//! 5. 重複 `tool_use_id`: 同一メッセージ内 / 異なる assistant メッセージ間で 400。
//! 6. 前方参照: tool_result が *後続* の assistant tool_use を参照しても 400
//!    (直前までの assistant メッセージのみ有効)。
//! 7. role 制約: tool_use は assistant のみ、tool_result は user のみ。
//! 8. 資格情報 canary が block type として入っても error.message へ反射しない。
//!
//! fixture は既存の Anthropic テストと同じ (dummy モデル + dummy トークナイザ、
//! GPU 不要・sleep 無し・ネットワーク不要)。`src/` の数値経路には触れない。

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

/// `redact_credential_tokens` が伏せる資格情報の形 (sk- prefix + 10 文字以上 + 数字)。
const SECRET: &str = "sk-live0123456789abcdef";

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
    let msg = v["error"]["message"].as_str().unwrap_or_default().to_string();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace", "AAAA", SECRET] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    msg
}

/// 両端点 (`/v1/messages` と `/v1/messages/count_tokens`) が同じ 400 を返すことを
/// 確認し、`error.message` を返す。
async fn assert_both_400(app: &Router, body: Value, must_contain: &[&str]) -> String {
    let (s1, h1, v1) = post_full(app, MESSAGES, body.clone()).await;
    let msg1 = assert_anthropic_400(s1, &h1, &v1);
    let (s2, h2, v2) = post_full(app, COUNT, body).await;
    let msg2 = assert_anthropic_400(s2, &h2, &v2);
    assert_eq!(msg1, msg2, "両端点で error.message が違う");
    for needle in must_contain {
        assert!(msg1.contains(needle), "message に {needle:?} が無い: {msg1}");
    }
    msg1
}

/// count_tokens で受理され、input_tokens を返す (200 を検証)。
async fn count_tokens_ok(app: &Router, body: Value) -> u64 {
    let (status, _, v) = post_full(app, COUNT, body).await;
    assert_eq!(status, StatusCode::OK, "受理されるべき入力が拒否された: {v}");
    let n = v["input_tokens"].as_u64().unwrap_or(0);
    assert!(n > 0, "input_tokens が 0: {v}");
    n
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 32,
        "temperature": 0.0,
    })
}

fn body_with(messages: Value) -> Value {
    let mut b = base_body();
    b["messages"] = messages;
    b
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

// ---------------------------------------------------------------------------
// 1. 順序の保持 (等価な単一文字列の content と同じプロンプトになること)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn mixed_blocks_roundtrip_matches_equivalent_string_form() {
    // text + tool_use + tool_result を正しい順序で並べた block 形式と、
    // その連結結果をそのまま文字列で書いた形式が同一プロンプトになること。
    let app = test_app();
    let xml = xml_call("get_weather", &[("city", "Tokyo")]);
    let blocks = body_with(json!([
        user(json!("weather?")),
        assistant(json!([
            {"type": "text", "text": "checking"},
            tool_use_block("toolu_1", "get_weather", json!({"city": "Tokyo"})),
        ])),
        user(json!([tool_result_block("toolu_1", json!("sunny 25C"))])),
    ]));
    let strings = body_with(json!([
        user(json!("weather?")),
        assistant(json!(format!("checking\n\n{xml}"))),
        user(json!("<tool_response>\nsunny 25C\n</tool_response>")),
    ]));
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, strings).await,
        "block 形式の連結結果が等価な文字列形式と一致しない (順序/区切りが違う)"
    );
}

#[tokio::test]
async fn tool_use_then_text_keeps_order_without_separator() {
    // tool_use → text は区切りを挟まず `</tool_call>` の直後に text が続く。
    let app = test_app();
    let xml = xml_call("f", &[]);
    let blocks = body_with(json!([
        user(json!("q")),
        assistant(json!([
            tool_use_block("toolu_1", "f", json!({})),
            {"type": "text", "text": "last"},
        ])),
    ]));
    let strings = body_with(json!([
        user(json!("q")),
        assistant(json!(format!("{xml}last"))),
    ]));
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, strings).await,
        "tool_use → text の区切りが実装契約と違う"
    );
}

#[tokio::test]
async fn text_blocks_concatenate_without_separator() {
    // 複数の text block は区切り無しで連結される (従来経路と同じ文字列)。
    let app = test_app();
    let blocks = body_with(json!([user(json!([
        {"type": "text", "text": "aaa"},
        {"type": "text", "text": "bbb"},
        {"type": "text", "text": "ccc"},
    ]))]));
    let strings = body_with(json!([user(json!("aaabbbccc"))]));
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, strings).await,
        "text block の連結に余計な区切りが入っている"
    );
}

#[tokio::test]
async fn multiple_tool_results_keep_source_order() {
    // tool_result は id 順ではなく配列順で、改行 1 個で連結される。
    let app = test_app();
    let blocks = body_with(json!([
        user(json!("two")),
        assistant(json!([
            tool_use_block("toolu_1", "f", json!({})),
            tool_use_block("toolu_2", "g", json!({})),
        ])),
        user(json!([
            tool_result_block("toolu_2", json!("second")),
            tool_result_block("toolu_1", json!("first")),
        ])),
    ]));
    let strings = body_with(json!([
        user(json!("two")),
        assistant(json!(format!(
            "{}\n\n{}",
            xml_call("f", &[]),
            xml_call("g", &[])
        ))),
        user(json!(
            "<tool_response>\nsecond\n</tool_response>\n<tool_response>\nfirst\n</tool_response>"
        )),
    ]));
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, strings).await,
        "tool_result が配列順に保たれていない / 区切りが違う"
    );
}

// ---------------------------------------------------------------------------
// 2. 空配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_message_content_array_is_400() {
    let app = test_app();
    assert_both_400(
        &app,
        body_with(json!([user(json!([]))])),
        &["at least one content block"],
    )
    .await;
}

#[tokio::test]
async fn empty_assistant_content_array_is_400() {
    let app = test_app();
    assert_both_400(
        &app,
        body_with(json!([user(json!("q")), assistant(json!([]))])),
        &["at least one content block"],
    )
    .await;
}

#[tokio::test]
async fn empty_tool_result_content_array_is_accepted() {
    // Anthropic は空 tool_result を空応答として扱う。denno は 400 にせず
    // `<tool_response>` の空本文として受理する (従来挙動の固定)。
    let app = test_app();
    let body = body_with(json!([
        user(json!("weather?")),
        assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
        user(json!([tool_result_block("toolu_1", json!([]))])),
    ]));
    count_tokens_ok(&app, body).await;
}

// ---------------------------------------------------------------------------
// 3. 未知 block type (thinking を含む)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn thinking_blocks_are_rejected_as_unsupported() {
    // thinking / redacted_thinking はテキスト専用モデルでは解釈できないため 400。
    let app = test_app();
    for block in [
        json!({"type": "thinking", "thinking": "hmm", "signature": "sig"}),
        json!({"type": "redacted_thinking", "data": "AAAA"}),
    ] {
        let ty = block["type"].as_str().unwrap().to_string();
        let body = body_with(json!([user(json!([
            {"type": "text", "text": "look"},
            block,
        ]))]));
        let msg = assert_both_400(&app, body, &["unsupported content block type", &ty]).await;
        assert!(!msg.contains("AAAA"), "redacted_thinking の data が漏れた: {msg}");
    }
}

#[tokio::test]
async fn unknown_block_type_is_400() {
    let app = test_app();
    let body = body_with(json!([user(json!([
        {"type": "text", "text": "x"},
        {"type": "mystery_block", "foo": 1},
    ]))]));
    assert_both_400(
        &app,
        body,
        &["unsupported content block type", "mystery_block"],
    )
    .await;
}

#[tokio::test]
async fn non_object_block_is_400() {
    let app = test_app();
    for block in [json!("plain"), json!(7), json!([1, 2]), json!(null), json!(true)] {
        let body = body_with(json!([user(json!([block]))]));
        assert_both_400(&app, body, &["unsupported content block type"]).await;
    }
}

// ---------------------------------------------------------------------------
// 4. 必須フィールドの欠落 / 型違い
// ---------------------------------------------------------------------------

#[tokio::test]
async fn text_block_missing_or_non_string_text_is_400() {
    let app = test_app();
    // 欠落 / null は「text フィールドが無い」、型違いは「文字列でない」。
    for block in [json!({"type": "text"}), json!({"type": "text", "text": null})] {
        let body = body_with(json!([user(json!([block]))]));
        assert_both_400(
            &app,
            body,
            &["text blocks require a string \"text\" field"],
        )
        .await;
    }
    for block in [
        json!({"type": "text", "text": 5}),
        json!({"type": "text", "text": {"x": 1}}),
        json!({"type": "text", "text": ["x"]}),
        json!({"type": "text", "text": true}),
    ] {
        let body = body_with(json!([user(json!([block]))]));
        assert_both_400(&app, body, &["messages[].content[].text: must be a string"]).await;
    }
}

#[tokio::test]
async fn text_block_empty_string_is_accepted() {
    // 空文字列は受理する (内容が空でも 400 にはしない)。
    let app = test_app();
    let body = body_with(json!([user(json!([{"type": "text", "text": ""}]))]));
    count_tokens_ok(&app, body).await;
}

#[tokio::test]
async fn tool_use_missing_id_or_name_is_400() {
    let app = test_app();
    for block in [
        json!({"type": "tool_use", "name": "f", "input": {}}),
        json!({"type": "tool_use", "id": "", "name": "f", "input": {}}),
        json!({"type": "tool_use", "id": null, "name": "f", "input": {}}),
        json!({"type": "tool_use", "id": 7, "name": "f", "input": {}}),
    ] {
        let body = body_with(json!([user(json!("q")), assistant(json!([block]))]));
        assert_both_400(&app, body, &["tool_use.id must be a non-empty string"]).await;
    }
    for block in [
        json!({"type": "tool_use", "id": "toolu_1", "input": {}}),
        json!({"type": "tool_use", "id": "toolu_1", "name": "", "input": {}}),
        json!({"type": "tool_use", "id": "toolu_1", "name": null, "input": {}}),
        json!({"type": "tool_use", "id": "toolu_1", "name": 3, "input": {}}),
    ] {
        let body = body_with(json!([user(json!("q")), assistant(json!([block]))]));
        assert_both_400(&app, body, &["tool_use.name must be a non-empty string"]).await;
    }
}

#[tokio::test]
async fn tool_result_missing_tool_use_id_is_400() {
    let app = test_app();
    for block in [
        json!({"type": "tool_result", "content": "x"}),
        json!({"type": "tool_result", "tool_use_id": "", "content": "x"}),
        json!({"type": "tool_result", "tool_use_id": null, "content": "x"}),
        json!({"type": "tool_result", "tool_use_id": 7, "content": "x"}),
    ] {
        let body = body_with(json!([
            user(json!("q")),
            assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
            user(json!([block])),
        ]));
        assert_both_400(
            &app,
            body,
            &["tool_result.tool_use_id must be a non-empty string"],
        )
        .await;
    }
}

#[tokio::test]
async fn tool_use_input_omitted_defaults_to_empty_object() {
    // `input` 省略は引数なしツールとして `{}` を許容する (従来挙動)。
    let app = test_app();
    let body = body_with(json!([
        user(json!("q")),
        assistant(json!([{"type": "tool_use", "id": "toolu_1", "name": "f"}])),
    ]));
    let blocks = count_tokens_ok(&app, body).await;
    // `input: {}` を明示した形と同じプロンプトになる。
    let explicit = body_with(json!([
        user(json!("q")),
        assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
    ]));
    assert_eq!(
        blocks,
        count_tokens_ok(&app, explicit).await,
        "input 省略が空オブジェクトと同じ扱いになっていない"
    );
}

#[tokio::test]
async fn tool_result_with_omitted_content_is_accepted_as_empty() {
    // `content` 省略は空本文の `<tool_response>` として受理する (従来挙動)。
    let app = test_app();
    let body = body_with(json!([
        user(json!("q")),
        assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
        user(json!([{"type": "tool_result", "tool_use_id": "toolu_1"}])),
    ]));
    count_tokens_ok(&app, body).await;
}

#[tokio::test]
async fn tool_result_then_text_keeps_order_without_separator() {
    // tool_result → text は区切りを挟まず、`</tool_response>` の直後に text が続く。
    let app = test_app();
    let blocks = body_with(json!([
        user(json!("q")),
        assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
        user(json!([
            tool_result_block("toolu_1", json!("x")),
            {"type": "text", "text": "after"},
        ])),
    ]));
    let strings = body_with(json!([
        user(json!("q")),
        assistant(json!(xml_call("f", &[]))),
        user(json!("<tool_response>\nx\n</tool_response>after")),
    ]));
    assert_eq!(
        count_tokens_ok(&app, blocks).await,
        count_tokens_ok(&app, strings).await,
        "tool_result → text の区切りが実装契約と違う"
    );
}

#[tokio::test]
async fn tool_result_array_with_non_object_item_is_400_without_panic() {
    let app = test_app();
    for item in [json!(null), json!(7), json!("plain"), json!([1])] {
        let body = body_with(json!([
            user(json!("q")),
            assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
            user(json!([tool_result_block("toolu_1", json!([item]))])),
        ]));
        assert_both_400(
            &app,
            body,
            &["unsupported tool_result content block type"],
        )
        .await;
    }
}

// ---------------------------------------------------------------------------
// 5. 重複 tool_use_id
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_tool_use_id_in_same_message_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("two")),
        assistant(json!([
            tool_use_block("toolu_dup", "f", json!({"a": 1})),
            tool_use_block("toolu_dup", "f", json!({"a": 2})),
        ])),
    ]));
    assert_both_400(&app, body, &["duplicate id", "toolu_dup"]).await;
}

#[tokio::test]
async fn duplicate_tool_use_id_across_messages_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("first")),
        assistant(json!([tool_use_block("toolu_dup", "f", json!({}))])),
        user(json!([tool_result_block("toolu_dup", json!("ok"))])),
        assistant(json!([tool_use_block("toolu_dup", "f", json!({}))])),
    ]));
    assert_both_400(&app, body, &["duplicate id", "toolu_dup"]).await;
}

#[tokio::test]
async fn distinct_tool_use_ids_in_sequence_are_accepted() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("q")),
        assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
        user(json!([tool_result_block("toolu_1", json!("ok"))])),
        assistant(json!([tool_use_block("toolu_2", "f", json!({}))])),
        user(json!([tool_result_block("toolu_2", json!("ok2"))])),
    ]));
    count_tokens_ok(&app, body).await;
}

// ---------------------------------------------------------------------------
// 6. 前方参照 (tool_result → 後続 assistant の tool_use)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn forward_tool_result_reference_is_400() {
    // tool_result が *後続* の assistant tool_use を参照しても、
    // 「直前までの assistant メッセージ」に無いので 400。
    let app = test_app();
    let body = body_with(json!([
        user(json!([tool_result_block("toolu_later", json!("x"))])),
        assistant(json!([tool_use_block("toolu_later", "f", json!({}))])),
    ]));
    assert_both_400(
        &app,
        body,
        &["does not match any tool_use block in a previous assistant message"],
    )
    .await;
}

// ---------------------------------------------------------------------------
// 7. role 制約
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_use_in_user_message_is_400() {
    let app = test_app();
    let body = body_with(json!([user(json!([tool_use_block("toolu_1", "f", json!({}))]))]));
    assert_both_400(
        &app,
        body,
        &["tool_use block is only allowed in assistant messages"],
    )
    .await;
}

#[tokio::test]
async fn tool_result_in_assistant_message_is_400() {
    let app = test_app();
    let body = body_with(json!([
        user(json!("q")),
        assistant(json!([tool_use_block("toolu_1", "f", json!({}))])),
        assistant(json!([tool_result_block("toolu_1", json!("x"))])),
    ]));
    assert_both_400(
        &app,
        body,
        &["tool_result block is only allowed in user messages"],
    )
    .await;
}

// ---------------------------------------------------------------------------
// 8. cache_control は無視され、内容に影響しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cache_control_on_text_block_is_ignored() {
    let app = test_app();
    let plain = body_with(json!([user(json!([{"type": "text", "text": "hello"}]))]));
    let cached = body_with(json!([user(json!([
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}},
    ]))]));
    assert_eq!(
        count_tokens_ok(&app, plain).await,
        count_tokens_ok(&app, cached).await,
        "cache_control が content の扱いを変えている"
    );
}

// ---------------------------------------------------------------------------
// 9. 資格情報 canary が block type として入っても反射しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn credential_shaped_block_type_is_redacted() {
    let app = test_app();
    let body = body_with(json!([user(json!([{"type": SECRET}]))]));
    let msg = assert_both_400(&app, body, &["unsupported content block type"]).await;
    assert!(msg.contains("<redacted>"), "type が伏されていない: {msg}");
}
