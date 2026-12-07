//! task 4894: 敵対的 CPU 監査 — denno-server の JSON schema / tool_choice /
//! structured output / multimodal block を 3 API (OpenAI / Anthropic / Ollama)
//! 横断で固定する。
//!
//! 対象は **リクエストのパース・検証・エラー封筒** だけ。モデル / GPU /
//! ネットワークは使わない (`dummy_engine` の決定的 greedy のみ)。
//!
//! 固定する契約 (現実装):
//! 1. tool 定義: 空/空白 name・非 object の input_schema・未知 tool_choice・
//!    tools 無しの tool_choice は各 API 形式の 400。Anthropic は重複名も 400、
//!    OpenAI は重複名を受理する既存契約。Ollama は形が不正な要素を読み飛ばす。
//! 2. tool 結果: Anthropic は未知 tool_use_id・非 text content を 400、
//!    OpenAI は tool_call_id を受理して履歴に使わない (未知 id でも 200)、
//!    Ollama は role="tool" を 400。
//! 3. structured output: 不正な response_format / json_schema は 400。
//!    schema の深さ上限・バイト上限・$ref は 400。Ollama `format` は
//!    オブジェクトを schema として受理し、不正型は無視する。
//! 4. multimodal: Anthropic は空配列・未知 block・text 欠落を 400。
//!    OpenAI / Ollama は既定で text 以外を無視して 200 (文書化された契約)。
//! 5. サンプリング境界: OpenAI は範囲外/非有限を 400、Anthropic は
//!    文書化どおり範囲外の有限値・f32 溢れを受理、Ollama は非有限だけ 400。
//! 6. どの経路も **5xx / panic を出さない**。深い JSON は serde_json の
//!    再帰上限で 400 封筒になる。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::dummy_engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const OA_CHAT: &str = "/v1/chat/completions";
const OA_COMPL: &str = "/v1/completions";
const AN_MSG: &str = "/v1/messages";
const OL_CHAT: &str = "/api/chat";
const OL_GEN: &str = "/api/generate";

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn app() -> Router {
    let engine = dummy_engine(MODEL, None).unwrap();
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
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
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post(app: &Router, uri: &str, body: &Value) -> (StatusCode, Value, String) {
    let (status, text) = post_raw(app, uri, &body.to_string()).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v, text)
}

/// どの API でも「4xx かつ JSON 封筒」であることを確かめる。
fn assert_4xx_envelope(status: StatusCode, v: &Value, text: &str, uri: &str) {
    assert!(
        status.is_client_error(),
        "{uri}: 4xx を期待したが {status}: {text}"
    );
    assert!(
        v.is_object(),
        "{uri}: 4xx が JSON オブジェクトでない: {text}"
    );
    let ok = match uri {
        OA_CHAT | OA_COMPL => v["error"]["message"].is_string() && v["error"]["type"].is_string(),
        AN_MSG => v["type"] == "error" && v["error"]["type"].is_string(),
        _ => v["error"].is_string(),
    };
    assert!(ok, "{uri}: {status} の封筒が想定形でない: {text}");
}

fn assert_oa_400(v: &Value, text: &str, param: Option<&str>) {
    assert_eq!(v["error"]["type"], "invalid_request_error", "body: {text}");
    assert!(v["error"]["message"].is_string(), "body: {text}");
    if let Some(p) = param {
        assert_eq!(v["error"]["param"], p, "body: {text}");
    }
}

fn assert_an_400(v: &Value, text: &str) {
    assert_eq!(v["type"], "error", "body: {text}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body: {text}");
    assert!(v["error"]["message"].is_string(), "body: {text}");
}

// ---------------------------------------------------------------------------
// リクエストビルダ
// ---------------------------------------------------------------------------

fn oa_body(messages: Value) -> Value {
    json!({"model": MODEL, "messages": messages, "max_tokens": 4, "temperature": 0.0})
}

fn an_body(messages: Value) -> Value {
    json!({"model": MODEL, "max_tokens": 4, "messages": messages})
}

fn ol_body(messages: Value) -> Value {
    json!({"model": MODEL, "messages": messages, "stream": false})
}

fn simple(role: &str, content: Value) -> Value {
    json!({"role": role, "content": content})
}

fn oa_tools(names: &[&str]) -> Value {
    Value::Array(
        names
            .iter()
            .map(|n| {
                json!({
                    "type": "function",
                    "function": {
                        "name": n,
                        "description": "d",
                        "parameters": {"type": "object", "properties": {}}
                    }
                })
            })
            .collect(),
    )
}

fn an_tools(names: &[&str]) -> Value {
    Value::Array(
        names
            .iter()
            .map(|n| json!({"name": n, "input_schema": {"type": "object"}}))
            .collect(),
    )
}

fn deep_object_schema(levels: usize) -> Value {
    // levels 回 `properties.a` で包んだ object schema
    let mut s = json!({"type": "string"});
    for _ in 0..levels {
        s = json!({
            "type": "object",
            "properties": {"a": s},
            "required": ["a"],
            "additionalProperties": false
        });
    }
    s
}

// ===========================================================================
// 1. tool 定義 / tool_choice
// ===========================================================================

#[tokio::test]
async fn anthropic_tool_choice_edges_are_400() {
    let app = app();

    // 未知ツール名
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = an_tools(&["f"]);
    b["tool_choice"] = json!({"type": "tool", "name": "nope"});
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_4xx_envelope(st, &v, &t, AN_MSG);
    assert_an_400(&v, &t);

    // "any" + 空 tools
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([]);
    b["tool_choice"] = json!("any");
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // 重複名
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([
        {"name": "dup", "input_schema": {"type": "object"}},
        {"name": "dup", "input_schema": {"type": "object"}}
    ]);
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // 空白のみ name
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"name": "  ", "input_schema": {"type": "object"}}]);
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // input_schema 非 object
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"name": "f", "input_schema": "nope"}]);
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // 未知の tool_choice.type
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = an_tools(&["f"]);
    b["tool_choice"] = json!({"type": "bogus"});
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);
}

#[tokio::test]
async fn openai_tool_choice_edges_are_400_except_duplicates() {
    let app = app();

    // 未知ツール名 (function 形式)
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = oa_tools(&["f"]);
    b["tool_choice"] = json!({"type": "function", "function": {"name": "nope"}});
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_4xx_envelope(st, &v, &t, OA_CHAT);
    assert_oa_400(&v, &t, Some("tool_choice"));

    // "required" + 空 tools
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([]);
    b["tool_choice"] = json!("required");
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("tool_choice"));

    // 空白のみ function.name
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"type": "function", "function": {"name": "  "}}]);
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("tools[0].function.name"));

    // parameters 非 object
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"type": "function",
                         "function": {"name": "f", "parameters": "nope"}}]);
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("tools[0].function.parameters"));

    // 未知 type
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"type": "retrieval", "function": {"name": "f"}}]);
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("tools[0].type"));

    // 重複名は OpenAI 経路の既存契約 (受理)
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = oa_tools(&["dup", "dup"]);
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "重複名: {t}");
    assert!(v["choices"].is_array(), "{t}");
}

#[tokio::test]
async fn anthropic_tool_choice_errors_redact_credential_shaped_values() {
    let app = app();
    let secret = "sk-live-4894-secret";

    // 文字列 form の未知値
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = an_tools(&["f"]);
    b["tool_choice"] = json!(secret);
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert!(!t.contains(secret), "tool_choice の値が本文へ漏れた: {t}");
    assert!(t.contains("<redacted>"), "伏せ字が無い: {t}");
    assert_an_400(&v, &t);

    // object form の未知 type
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = an_tools(&["f"]);
    b["tool_choice"] = json!({"type": secret});
    let (st, _v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert!(
        !t.contains(secret),
        "tool_choice.type の値が本文へ漏れた: {t}"
    );

    // 未知ツール名
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = an_tools(&["f"]);
    b["tool_choice"] = json!({"type": "tool", "name": secret});
    let (st, _v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert!(!t.contains(secret), "未知ツール名が本文へ漏れた: {t}");
    assert!(t.contains("is not defined in tools"), "{t}");

    // input_schema 非 object のエラーに載るツール名
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"name": secret, "input_schema": "nope"}]);
    let (st, _v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert!(!t.contains(secret), "tools[].name が本文へ漏れた: {t}");
    assert!(t.contains("input_schema must be an object"), "{t}");
}

#[tokio::test]
async fn ollama_tool_definitions_are_normalized_not_5xx() {
    let app = app();
    // 形が不正な要素は読み飛ばされ、空 tools として 200 になる既存契約。
    for tools in [
        json!([]),
        json!("nope"),
        json!([{}]),
        json!([5]),
        json!([{"type": "function", "function": {"name": "  "}}]),
        json!([{"type": "function", "function": {"name": "f", "parameters": "x"}}]),
    ] {
        let mut b = ol_body(json!([simple("user", json!("hi"))]));
        b["tools"] = tools.clone();
        let (st, v, t) = post(&app, OL_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "tools={tools}: {t}");
        assert!(v["message"].is_object(), "tools={tools}: {t}");
    }

    // 正常な定義 + 重複名 (Ollama は重複を拒否しない)
    let mut b = ol_body(json!([simple("user", json!("hi"))]));
    b["tools"] = oa_tools(&["dup", "dup"]);
    let (st, _v, t) = post(&app, OL_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");
}

#[tokio::test]
async fn invalid_schema_semantics_and_huge_schemas_do_not_500() {
    let app = app();

    // 構文上は object だが JSON Schema として不正な parameters。
    // サーバーはツールスキーマの意味検証はしない (プロンプトへ素通し) 契約。
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"type": "function",
                         "function": {"name": "f", "parameters": {"type": 123}}}]);
    let (st, _v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");

    // 巨大 parameter schema (64 KiB) は本文上限 (16 MiB) 内なので受理される。
    // 5xx / panic を出さないことだけを固定する。
    let big_enum: Vec<Value> = (0..4096).map(|i| json!(format!("v{i}"))).collect();
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["tools"] = json!([{"type": "function", "function": {
        "name": "f",
        "parameters": {"type": "object", "properties": {"x": {"enum": big_enum}}}
    }}]);
    let (st, _v, t) = post(&app, OA_CHAT, &b).await;
    assert!(
        st == StatusCode::OK || st == StatusCode::BAD_REQUEST,
        "{st}: {t}"
    );
}

// ===========================================================================
// 2. tool 結果 / 履歴の role
// ===========================================================================

#[tokio::test]
async fn anthropic_tool_result_edges_are_400() {
    let app = app();

    // 未知 tool_use_id
    let b = an_body(json!([
        simple("user", json!("hi")),
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "nope",
                                      "content": "x"}]}
    ]));
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // tool_result content が非 text block
    let b = an_body(json!([
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1",
                                           "name": "f", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": [{"type": "image", "source": {}}]}]}
    ]));
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // tool_result の content が数値
    let b = an_body(json!([
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1",
                                           "name": "f", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": 5}]}
    ]));
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // tool_use を user メッセージに置く
    let b = an_body(json!([
        {"role": "user", "content": [{"type": "tool_use", "id": "t1",
                                      "name": "f", "input": {}}]}
    ]));
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);
}

#[tokio::test]
async fn openai_tool_result_ids_are_accepted_and_ignored() {
    let app = app();
    // 未知 / 欠落 / 非文字列の tool_call_id は履歴テキストへ影響しない契約。
    for id in [json!("call_unknown"), Value::Null] {
        let b = oa_body(json!([
            simple("user", json!("hi")),
            {"role": "tool", "tool_call_id": id, "content": "result"}
        ]));
        let (st, v, t) = post(&app, OA_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "id={id}: {t}");
        assert!(v["choices"].is_array(), "{t}");
    }

    // 非文字列 content (object / number) は文字列化されて受理される。
    for content in [json!({"a": 1}), json!(5)] {
        let b = oa_body(json!([
            simple("user", json!("hi")),
            {"role": "tool", "tool_call_id": "c", "content": content}
        ]));
        let (st, _v, t) = post(&app, OA_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "content={content}: {t}");
    }

    // tool 結果だけ (user/assistant 無し) は tool → user に写されて 200。
    // (テンプレートは role の並びを強制しない既存契約)
    let b = oa_body(json!([{"role": "tool", "tool_call_id": "c", "content": "x"}]));
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");
    assert!(v["choices"].is_array(), "{t}");
}

#[tokio::test]
async fn ollama_tool_role_is_400() {
    let app = app();
    let b = ol_body(json!([
        simple("user", json!("hi")),
        {"role": "tool", "content": "x"}
    ]));
    let (st, v, t) = post(&app, OL_CHAT, &b).await;
    assert_4xx_envelope(st, &v, &t, OL_CHAT);
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
}

// ===========================================================================
// 3. structured output
// ===========================================================================

#[tokio::test]
async fn openai_response_format_edges_are_400() {
    let app = app();
    let cases: Vec<(&str, Value)> = vec![
        ("string", json!("text")),
        ("number", json!(1)),
        ("array", json!([])),
        ("missing type", json!({})),
        ("unknown type", json!({"type": "yaml"})),
        ("json_schema missing", json!({"type": "json_schema"})),
        (
            "json_schema null",
            json!({"type": "json_schema", "json_schema": null}),
        ),
        (
            "name missing",
            json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}),
        ),
        (
            "name blank",
            json!({"type": "json_schema",
                              "json_schema": {"name": "  ", "schema": {"type": "string"}}}),
        ),
        (
            "name non-string",
            json!({"type": "json_schema",
                                   "json_schema": {"name": 5, "schema": {"type": "string"}}}),
        ),
        (
            "schema missing",
            json!({"type": "json_schema", "json_schema": {"name": "n"}}),
        ),
        (
            "schema non-object",
            json!({"type": "json_schema",
                                     "json_schema": {"name": "n", "schema": "x"}}),
        ),
        (
            "strict non-bool",
            json!({"type": "json_schema",
                                   "json_schema": {"name": "n", "schema": {"type": "string"},
                                                   "strict": "yes"}}),
        ),
        (
            "$ref",
            json!({"type": "json_schema",
                        "json_schema": {"name": "n", "schema": {"$ref": "#/x"}}}),
        ),
        (
            "too deep",
            json!({"type": "json_schema",
                            "json_schema": {"name": "n", "schema": deep_object_schema(18)}}),
        ),
        (
            "strict keyword",
            json!({"type": "json_schema",
                                  "json_schema": {"name": "n", "strict": true,
                                                  "schema": {"oneOf": [{"type": "string"}]}}}),
        ),
    ];
    for (label, rf) in cases {
        let mut b = oa_body(json!([simple("user", json!("hi"))]));
        b["response_format"] = rf;
        let (st, v, t) = post(&app, OA_CHAT, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{label}: {t}");
        assert_4xx_envelope(st, &v, &t, OA_CHAT);
        assert_oa_400(&v, &t, None);
    }

    // schema バイト上限超 (16 KiB)
    let long = "x".repeat(17 * 1024);
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["response_format"] = json!({"type": "json_schema",
        "json_schema": {"name": "n", "schema": {"type": "string", "description": long}}});
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("response_format.json_schema"));
}

#[tokio::test]
async fn openai_response_format_accepts_valid_and_deep_json_is_400() {
    let app = app();

    // 正しい json_schema (strict は最小 schema で。dummy_engine の文脈長 64 に収める)
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["response_format"] = json!({"type": "json_schema", "json_schema": {
        "name": "out",
        "schema": {"type": "string"}
    }});
    let (st, _v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");

    // 128 段超の JSON は serde_json の再帰上限で 400 (5xx ではない)
    let deep = format!("{}0{}", "[".repeat(200), "]".repeat(200));
    let raw = format!(
        r#"{{"model":"{MODEL}","max_tokens":4,"messages":[{{"role":"user","content":"hi"}}],"response_format":{{"type":"json_schema","json_schema":{{"name":"n","schema":{deep}}}}}}}"#
    );
    let (st, text) = post_raw(&app, OA_CHAT, &raw).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_4xx_envelope(st, &v, &text, OA_CHAT);
}

#[tokio::test]
async fn ollama_format_edges_do_not_500() {
    let app = app();

    // "json" とオブジェクト schema は受理
    for fmt in [json!("json"), json!({"type": "object", "properties": {}})] {
        let mut b = ol_body(json!([simple("user", json!("hi"))]));
        b["format"] = fmt.clone();
        let (st, _v, t) = post(&app, OL_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "format={fmt}: {t}");
    }

    // 不正型は無視される (400 にしない) 既存契約
    for fmt in [json!(5), json!("yaml"), json!([1, 2]), Value::Null] {
        let mut b = ol_body(json!([simple("user", json!("hi"))]));
        b["format"] = fmt.clone();
        let (st, _v, t) = post(&app, OL_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "format={fmt}: {t}");
    }

    // 深すぎる JSON はパース段階で 400 封筒
    let deep = format!("{}0{}", "[".repeat(200), "]".repeat(200));
    let raw = format!(
        r#"{{"model":"{MODEL}","stream":false,"messages":[{{"role":"user","content":"hi"}}],"format":{deep}}}"#
    );
    let (st, text) = post_raw(&app, OL_CHAT, &raw).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_4xx_envelope(st, &v, &text, OL_CHAT);
}

#[tokio::test]
async fn nul_control_chars_and_lone_surrogates() {
    let app = app();

    // NUL / 制御文字は受理され、5xx を出さない (OpenAI / Anthropic / Ollama)。
    let weird = "a\u{0}b\u{1}\u{7f}c";
    for (uri, body) in [
        (OA_CHAT, oa_body(json!([simple("user", json!(weird))]))),
        (AN_MSG, an_body(json!([simple("user", json!(weird))]))),
        (OL_CHAT, ol_body(json!([simple("user", json!(weird))]))),
        (
            OL_GEN,
            json!({"model": MODEL, "prompt": weird, "stream": false}),
        ),
    ] {
        let (st, _v, t) = post(&app, uri, &body).await;
        assert_eq!(st, StatusCode::OK, "{uri}: {t}");
    }

    // lone surrogate は JSON パースエラー → 各 API の 400 封筒。
    let raw_oa = format!(
        r#"{{"model":"{MODEL}","max_tokens":4,"messages":[{{"role":"user","content":"\ud800"}}]}}"#
    );
    let (st, text) = post_raw(&app, OA_CHAT, &raw_oa).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_4xx_envelope(st, &v, &text, OA_CHAT);

    let raw_an = format!(
        r#"{{"model":"{MODEL}","max_tokens":4,"messages":[{{"role":"user","content":"\ud800"}}]}}"#
    );
    let (st, text) = post_raw(&app, AN_MSG, &raw_an).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_4xx_envelope(st, &v, &text, AN_MSG);

    let raw_ol = format!(
        r#"{{"model":"{MODEL}","stream":false,"messages":[{{"role":"user","content":"\ud800"}}]}}"#
    );
    let (st, text) = post_raw(&app, OL_CHAT, &raw_ol).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_4xx_envelope(st, &v, &text, OL_CHAT);
}

// ===========================================================================
// 4. multimodal / content blocks
// ===========================================================================

#[tokio::test]
async fn anthropic_content_block_edges_are_400() {
    let app = app();

    let cases: Vec<(&str, Value)> = vec![
        ("empty array", json!([])),
        (
            "unknown block",
            json!([{"type": "image", "source": {"type": "base64", "data": "AAAA"}}]),
        ),
        ("text missing", json!([{"type": "text"}])),
        ("text non-string", json!([{"type": "text", "text": 5}])),
        (
            "mixed text+image",
            json!([{"type": "text", "text": "hi"},
                                     {"type": "image", "source": {"data": "AAAA"}}]),
        ),
        ("block non-object", json!(["hi"])),
    ];
    for (label, content) in cases {
        let b = an_body(json!([simple("user", content)]));
        let (st, v, t) = post(&app, AN_MSG, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{label}: {t}");
        assert_4xx_envelope(st, &v, &t, AN_MSG);
        assert_an_400(&v, &t);
    }
}

#[tokio::test]
async fn openai_and_ollama_multimodal_blocks_are_ignored_by_default() {
    let app = app();

    // OpenAI 既定モード: text 以外の part と空配列は無視 (文書化された契約)。
    for content in [
        json!([]),
        json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]),
        json!([{"type": "text", "text": "hi"},
               {"type": "input_audio", "input_audio": {"data": "AAAA"}}]),
        json!([{"type": "unknown", "x": 1}]),
    ] {
        let b = oa_body(json!([simple("user", content.clone())]));
        let (st, _v, t) = post(&app, OA_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "content={content}: {t}");
    }

    // Ollama: text part 以外は無視。
    for content in [
        json!([]),
        json!([{"type": "text", "text": "hi"}]),
        json!([{"type": "image", "data": "AAAA"}]),
    ] {
        let b = ol_body(json!([simple("user", content.clone())]));
        let (st, _v, t) = post(&app, OL_CHAT, &b).await;
        assert_eq!(st, StatusCode::OK, "content={content}: {t}");
    }
}

// ===========================================================================
// 5. サンプリング / stop 境界 (3 API)
// ===========================================================================

#[tokio::test]
async fn openai_sampling_bounds_are_400() {
    let app = app();
    let cases: Vec<(&str, &str, Value, &str)> = vec![
        ("temperature inf", "temperature", json!(1e40), "temperature"),
        (
            "temperature negative",
            "temperature",
            json!(-1),
            "temperature",
        ),
        ("temperature high", "temperature", json!(3), "temperature"),
        ("top_p zero", "top_p", json!(0), "top_p"),
        ("top_p high", "top_p", json!(1.5), "top_p"),
        ("top_p inf", "top_p", json!(1e40), "top_p"),
        ("n 2", "n", json!(2), "n"),
        ("n 0", "n", json!(0), "n"),
        (
            "top_logprobs range",
            "top_logprobs",
            json!(21),
            "top_logprobs",
        ),
        (
            "top_logprobs without logprobs",
            "top_logprobs",
            json!(2),
            "top_logprobs",
        ),
    ];
    for (label, field, value, param) in cases {
        let mut b = oa_body(json!([simple("user", json!("hi"))]));
        b[field] = value;
        let (st, v, t) = post(&app, OA_CHAT, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{label}: {t}");
        assert_oa_400(&v, &t, Some(param));
    }

    // 巨大 stop 配列は 400、空文字 stop は無視して 200。
    let huge: Vec<Value> = (0..4097).map(|i| json!(format!("s{i}"))).collect();
    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["stop"] = Value::Array(huge);
    let (st, v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("stop"));

    let mut b = oa_body(json!([simple("user", json!("hi"))]));
    b["stop"] = json!(["", "x", ""]);
    let (st, _v, t) = post(&app, OA_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");
}

#[tokio::test]
async fn anthropic_sampling_bounds_match_documented_contract() {
    let app = app();

    // 非有限の反復ペナルティは 400。
    for (field, value) in [
        ("repetition_penalty", json!(1e40)),
        ("frequency_penalty", json!(1e40)),
        ("presence_penalty", json!(1e40)),
    ] {
        let mut b = an_body(json!([simple("user", json!("hi"))]));
        b[field] = value;
        let (st, v, t) = post(&app, AN_MSG, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{field}: {t}");
        assert_an_400(&v, &t);
    }

    // no_repeat_ngram_size の境界 (1 以下 / 上限超は 400)。
    for n in [json!(0), json!(1), json!(1025)] {
        let mut b = an_body(json!([simple("user", json!("hi"))]));
        b["no_repeat_ngram_size"] = n.clone();
        let (st, v, t) = post(&app, AN_MSG, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "n={n}: {t}");
        assert_an_400(&v, &t);
    }

    // 負の top_k は型エラーで 400。
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["top_k"] = json!(-1);
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    // 巨大 stop_sequences は 400、空文字は無視して 200。
    let huge: Vec<Value> = (0..4097).map(|i| json!(format!("s{i}"))).collect();
    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["stop_sequences"] = Value::Array(huge);
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_an_400(&v, &t);

    let mut b = an_body(json!([simple("user", json!("hi"))]));
    b["stop_sequences"] = json!(["", "x", ""]);
    let (st, _v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");

    // 文書化された契約: 範囲外の有限 temperature / f32 溢れは受理 (max_tokens=0)。
    let b = json!({
        "model": MODEL, "max_tokens": 0, "temperature": 1e39,
        "messages": [simple("user", json!("hi"))]
    });
    let (st, v, t) = post(&app, AN_MSG, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");
    assert_eq!(v["type"], "message", "{t}");
}

#[tokio::test]
async fn ollama_sampling_bounds_are_400() {
    let app = app();

    for (field, value) in [("temperature", json!(1e40)), ("top_p", json!(1e40))] {
        let mut b = ol_body(json!([simple("user", json!("hi"))]));
        b["options"] = json!({field: value});
        let (st, v, t) = post(&app, OL_CHAT, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{field}: {t}");
        assert_4xx_envelope(st, &v, &t, OL_CHAT);
    }

    // stop の非文字列要素は 400。
    let mut b = ol_body(json!([simple("user", json!("hi"))]));
    b["options"] = json!({"stop": ["x", 5]});
    let (st, v, t) = post(&app, OL_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_4xx_envelope(st, &v, &t, OL_CHAT);

    // 巨大 stop 配列は 400。
    let huge: Vec<Value> = (0..4097).map(|i| json!(format!("s{i}"))).collect();
    let mut b = ol_body(json!([simple("user", json!("hi"))]));
    b["options"] = json!({"stop": huge});
    let (st, v, t) = post(&app, OL_CHAT, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_4xx_envelope(st, &v, &t, OL_CHAT);

    // 範囲外の有限値は Ollama の意味論どおり受理。
    let mut b = ol_body(json!([simple("user", json!("hi"))]));
    b["options"] = json!({"temperature": 1e9, "top_p": 1e9, "num_predict": 4});
    let (st, _v, t) = post(&app, OL_CHAT, &b).await;
    assert_eq!(st, StatusCode::OK, "{t}");
}

// ===========================================================================
// 7. 敵対的 payload 行列: どの経路も 5xx / panic を出さない
// ===========================================================================

#[tokio::test]
async fn adversarial_payload_matrix_never_5xx() {
    let app = app();

    let oa_cases: Vec<(&str, Value)> = vec![
        ("messages null elem", oa_body(json!([null]))),
        ("messages number elem", oa_body(json!([5]))),
        ("role number", oa_body(json!([{"role": 5, "content": "x"}]))),
        (
            "content part null",
            oa_body(json!([simple("user", json!([null]))])),
        ),
        (
            "text part null",
            oa_body(json!([simple(
                "user",
                json!([{"type": "text", "text": null}])
            )])),
        ),
        (
            "text part missing",
            oa_body(json!([simple("user", json!([{"type": "text"}]))])),
        ),
        (
            "tool_calls null elem",
            oa_body(json!([
                simple("user", json!("q")),
                {"role": "assistant", "tool_calls": [null]}
            ])),
        ),
        (
            "tool_calls function null",
            oa_body(json!([
                simple("user", json!("q")),
                {"role": "assistant", "tool_calls": [{"function": null}]}
            ])),
        ),
        (
            "arguments invalid json",
            oa_body(json!([
                simple("user", json!("q")),
                {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{"}}]}
            ])),
        ),
        (
            "arguments deep json",
            oa_body(json!([
                simple("user", json!("q")),
                {"role": "assistant", "tool_calls": [{"function": {
                    "name": "f", "arguments": format!("{}0{}", "[".repeat(200), "]".repeat(200))
                }}]}
            ])),
        ),
        (
            "tools null elem",
            oa_body(json!([simple("user", json!("q"))])),
        ),
        ("parameters array", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["tools"] = json!([{"type": "function", "function": {"name": "f", "parameters": []}}]);
            b
        }),
        ("tool_choice array", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["tools"] = oa_tools(&["f"]);
            b["tool_choice"] = json!([]);
            b
        }),
        ("tool_choice function null", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["tools"] = oa_tools(&["f"]);
            b["tool_choice"] = json!({"type": "function", "function": null});
            b
        }),
        ("schema property number", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["response_format"] = json!({"type": "json_schema", "json_schema": {
                "name": "n", "schema": {"type": "object", "properties": {"a": 5}}
            }});
            b
        }),
        ("schema items number", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["response_format"] = json!({"type": "json_schema", "json_schema": {
                "name": "n", "schema": {"items": 5}
            }});
            b
        }),
        ("schema addl number", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["response_format"] = json!({"type": "json_schema", "json_schema": {
                "name": "n", "schema": {"additionalProperties": 5}
            }});
            b
        }),
        ("stop object", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["stop"] = json!({});
            b
        }),
        ("stop null elem", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["stop"] = json!([null]);
            b
        }),
        ("stream_options bad", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["stream_options"] = json!({"include_usage": null});
            b
        }),
        ("temperature string", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["temperature"] = json!("x");
            b
        }),
        ("logprobs number", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["logprobs"] = json!(1);
            b
        }),
        ("top_logprobs float", {
            let mut b = oa_body(json!([simple("user", json!("q"))]));
            b["top_logprobs"] = json!(1.5);
            b
        }),
    ];
    for (label, body) in oa_cases {
        let (st, _v, t) = post(&app, OA_CHAT, &body).await;
        assert!(!st.is_server_error(), "OpenAI {label}: {st}: {t}");
    }

    let an_cases: Vec<(&str, Value)> = vec![
        ("messages null elem", an_body(json!([null]))),
        ("role number", an_body(json!([{"role": 5, "content": "x"}]))),
        (
            "content number",
            an_body(json!([{"role": "user", "content": 5}])),
        ),
        (
            "block null",
            an_body(json!([simple("user", json!([null]))])),
        ),
        (
            "block type number",
            an_body(json!([simple("user", json!([{"type": 5}]))])),
        ),
        (
            "text null",
            an_body(json!([simple(
                "user",
                json!([{"type": "text", "text": null}])
            )])),
        ),
        (
            "tool_use id number",
            an_body(json!([
                {"role": "assistant", "content": [{"type": "tool_use", "id": 5, "name": "f"}]}
            ])),
        ),
        (
            "tool_use name number",
            an_body(json!([
                {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": 5}]}
            ])),
        ),
        (
            "tool_result id number",
            an_body(json!([
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": 5}]}
            ])),
        ),
        (
            "tool_result content null elem",
            an_body(json!([
                {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "f"}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a",
                                              "content": [null]}]}
            ])),
        ),
        ("system number", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["system"] = json!(5);
            b
        }),
        ("system null elem", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["system"] = json!([null]);
            b
        }),
        ("tools null elem", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["tools"] = json!([null]);
            b
        }),
        ("tools name number", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["tools"] = json!([{"name": 5, "input_schema": {}}]);
            b
        }),
        ("tool_choice name number", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["tools"] = an_tools(&["f"]);
            b["tool_choice"] = json!({"type": "tool", "name": 5});
            b
        }),
        ("thinking number", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["thinking"] = json!(5);
            b
        }),
        ("thinking array", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["thinking"] = json!([1, {"a": 2}]);
            b
        }),
        ("thinking type number", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["thinking"] = json!({"type": 5});
            b
        }),
        ("stop_sequences null elem", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["stop_sequences"] = json!([null]);
            b
        }),
        ("max_tokens negative", {
            let mut b = an_body(json!([simple("user", json!("q"))]));
            b["max_tokens"] = json!(-1);
            b
        }),
    ];
    for (label, body) in an_cases {
        let (st, _v, t) = post(&app, AN_MSG, &body).await;
        assert!(!st.is_server_error(), "Anthropic {label}: {st}: {t}");
    }

    let ol_cases: Vec<(&str, Value)> = vec![
        ("messages null elem", ol_body(json!([null]))),
        ("role number", ol_body(json!([{"role": 5, "content": "x"}]))),
        (
            "content number",
            ol_body(json!([{"role": "user", "content": 5}])),
        ),
        (
            "block null",
            ol_body(json!([simple("user", json!([null]))])),
        ),
        (
            "text null",
            ol_body(json!([simple(
                "user",
                json!([{"type": "text", "text": null}])
            )])),
        ),
        ("options number", {
            let mut b = ol_body(json!([simple("user", json!("q"))]));
            b["options"] = json!(5);
            b
        }),
        ("temperature string", {
            let mut b = ol_body(json!([simple("user", json!("q"))]));
            b["options"] = json!({"temperature": "x"});
            b
        }),
        ("stop null elem", {
            let mut b = ol_body(json!([simple("user", json!("q"))]));
            b["options"] = json!({"stop": [null]});
            b
        }),
        ("tools null elem", {
            let mut b = ol_body(json!([simple("user", json!("q"))]));
            b["tools"] = json!([null]);
            b
        }),
        ("format weird object", {
            let mut b = ol_body(json!([simple("user", json!("q"))]));
            b["format"] = json!({"type": 5, "properties": 5});
            b
        }),
        ("think number", {
            let mut b = ol_body(json!([simple("user", json!("q"))]));
            b["think"] = json!(5);
            b
        }),
    ];
    for (label, body) in ol_cases {
        let (st, _v, t) = post(&app, OL_CHAT, &body).await;
        assert!(!st.is_server_error(), "Ollama chat {label}: {st}: {t}");
    }

    let ol_gen_cases: Vec<(&str, Value)> = vec![
        (
            "prompt number",
            json!({"model": MODEL, "prompt": 5, "stream": false}),
        ),
        (
            "prompt null",
            json!({"model": MODEL, "prompt": null, "stream": false}),
        ),
        (
            "prompt array",
            json!({"model": MODEL, "prompt": [], "stream": false}),
        ),
        (
            "suffix number",
            json!({"model": MODEL, "prompt": "q", "suffix": 5, "stream": false}),
        ),
        (
            "template number",
            json!({"model": MODEL, "prompt": "q", "template": 5, "stream": false}),
        ),
        (
            "context strings",
            json!({"model": MODEL, "prompt": "q", "context": ["x"], "stream": false}),
        ),
        (
            "raw number",
            json!({"model": MODEL, "prompt": "q", "raw": 5, "stream": false}),
        ),
        (
            "format weird",
            json!({"model": MODEL, "prompt": "q", "format": {"a": 5}, "stream": false}),
        ),
    ];
    for (label, body) in ol_gen_cases {
        let (st, _v, t) = post(&app, OL_GEN, &body).await;
        assert!(!st.is_server_error(), "Ollama generate {label}: {st}: {t}");
    }
}

#[tokio::test]
async fn completions_edges_are_400_or_clean() {
    let app = app();

    let base = json!({"model": MODEL, "prompt": "hi", "max_tokens": 4});

    // 空 prompt / 複数 prompt / token-id 配列は 400。
    for prompt in [json!(""), json!(["a", "b"]), json!([1, 2]), json!(5)] {
        let mut b = base.clone();
        b["prompt"] = prompt.clone();
        let (st, v, t) = post(&app, OA_COMPL, &b).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "prompt={prompt}: {t}");
        assert_4xx_envelope(st, &v, &t, OA_COMPL);
    }

    // 非有限 temperature / 範囲外 top_p / 範囲外 logprobs。
    let mut b = base.clone();
    b["temperature"] = json!(1e40);
    let (st, v, t) = post(&app, OA_COMPL, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("temperature"));

    let mut b = base.clone();
    b["logprobs"] = json!(6);
    let (st, v, t) = post(&app, OA_COMPL, &b).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{t}");
    assert_oa_400(&v, &t, Some("logprobs"));

    // 正常系は 200。
    let (st, v, t) = post(&app, OA_COMPL, &base).await;
    assert_eq!(st, StatusCode::OK, "{t}");
    assert!(v["choices"].is_array(), "{t}");
}
