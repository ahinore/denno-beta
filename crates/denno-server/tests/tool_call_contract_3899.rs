//! task 3899: OpenAI `/v1/chat/completions` と Anthropic `/v1/messages` の
//! tool calling 契約 (schema / tool_choice / tool_calls・tool_use 履歴 /
//! tool_result) を 1 ファイルで固定する。
//!
//! 対象:
//! 1. 妥当な tool schema × tool_choice の全変種 (auto / none / required(any) /
//!    名前指定) が両 API で 200 になる
//! 2. 不正な tool 定義 (空名・非 object schema・不正 type・重複名) が
//!    各 API のネイティブ 4xx 封筒で返る
//! 3. 未定義の tool_choice 参照は 4xx
//! 4. assistant 履歴の壊れた tool 引数 (不正 JSON・非 object・非文字列) は 4xx
//! 5. 複数ターンの tool_calls/tool_use + tool/tool_result 履歴 (空文字・
//!    ネスト JSON・Unicode・tool_call_id 欠落/未知) が panic せず扱われる
//! 6. 巨大な tool 引数でも panic / 500 にならない
//! 7. tool_call を出すスクリプトで stream / 非 stream の呼び出しが一致する
//!
//! CPU のみ: `ScriptModel` + tool トークナイザ、`tower::oneshot` (ソケット無し)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn app_with(script: Vec<u32>) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tool_tokenizer().unwrap(),
        MODEL,
        None,
    );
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

/// 完全な tool_call block 1 個 (`city=Tokyo`) + eos。
fn block_script(name: &str) -> Vec<u32> {
    [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        name,
        ">",
        "Ċ",
        "<parameter=",
        "city",
        ">",
        "Ċ",
        "Tokyo",
        "Ċ",
        "</parameter>",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

fn plain_script() -> Vec<u32> {
    ["Checking.", "eos"].iter().map(|p| tid(p)).collect()
}

fn app() -> Router {
    app_with(plain_script())
}

async fn post(app: &Router, uri: &str, body: &Value) -> (StatusCode, String) {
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
    let (status, text) = post(app, uri, body).await;
    let v = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{uri} 応答が JSON でない ({e}): {text:?}"));
    (status, v)
}

// ---------------------------------------------------------------------------
// request fixtures
// ---------------------------------------------------------------------------

fn oa_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }])
}

fn anth_tools() -> Value {
    json!([{
        "name": "get_weather",
        "description": "Get current weather",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }])
}

fn oa_body(messages: Value) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": messages,
    })
}

fn anth_body(messages: Value) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": messages,
    })
}

fn user_msg(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

// ---------------------------------------------------------------------------
// error-envelope assertions
// ---------------------------------------------------------------------------

/// OpenAI 4xx 封筒: `{"error": {message, type, param, code}}`。
fn assert_oa_error(status: StatusCode, v: &Value, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{case}: {v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{case}: message が空: {v}"
    );
    assert!(
        v["error"].get("param").is_some(),
        "{case}: param キーが無い: {v}"
    );
    assert!(
        v["error"].get("code").is_some(),
        "{case}: code キーが無い: {v}"
    );
}

/// Anthropic 4xx 封筒: `{"type":"error","error":{type,message}}`。
fn assert_anth_error(status: StatusCode, v: &Value, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(v["type"], "error", "{case}: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{case}: {v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{case}: message が空: {v}"
    );
    assert!(
        v["error"].get("param").is_none(),
        "{case}: Anthropic 封筒に param が載った: {v}"
    );
}

// ---------------------------------------------------------------------------
// 1. 妥当な tool_choice 変種は両 API で 200
// ---------------------------------------------------------------------------

#[tokio::test]
async fn valid_tool_choice_variants_are_accepted() {
    let oa_choices = vec![
        ("文字列 auto", json!("auto")),
        ("文字列 none", json!("none")),
        ("文字列 required", json!("required")),
        ("object auto", json!({"type": "auto"})),
        ("object none", json!({"type": "none"})),
        ("object required", json!({"type": "required"})),
        (
            "object function 指定",
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ),
        ("未指定", Value::Null),
    ];
    for (label, choice) in oa_choices {
        let mut body = oa_body(json!([user_msg("t0")]));
        body["tools"] = oa_tools();
        if !choice.is_null() {
            body["tool_choice"] = choice;
        }
        let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
        assert_eq!(status, StatusCode::OK, "OpenAI {label}: {v}");
        assert!(
            v["choices"][0]["message"].is_object(),
            "OpenAI {label}: message が無い: {v}"
        );
    }

    let anth_choices = vec![
        ("文字列 auto", json!("auto")),
        ("文字列 none", json!("none")),
        ("文字列 any", json!("any")),
        ("object auto", json!({"type": "auto"})),
        ("object none", json!({"type": "none"})),
        ("object any", json!({"type": "any"})),
        (
            "object tool 指定",
            json!({"type": "tool", "name": "get_weather"}),
        ),
        ("未指定", Value::Null),
    ];
    for (label, choice) in anth_choices {
        let mut body = anth_body(json!([user_msg("t0")]));
        body["tools"] = anth_tools();
        if !choice.is_null() {
            body["tool_choice"] = choice;
        }
        let (status, v) = post_json(&app(), "/v1/messages", &body).await;
        assert_eq!(status, StatusCode::OK, "Anthropic {label}: {v}");
        assert!(
            v["content"].is_array(),
            "Anthropic {label}: content が無い: {v}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 不正な tool 定義はネイティブ 4xx
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_tool_definitions_are_rejected_openai() {
    let cases: Vec<(&str, Value)> = vec![
        (
            "空名",
            json!([{"type": "function", "function": {"name": ""}}]),
        ),
        (
            "空白名",
            json!([{"type": "function", "function": {"name": "   "}}]),
        ),
        (
            "非 object parameters (文字列)",
            json!([{"type": "function", "function": {"name": "x", "parameters": "nope"}}]),
        ),
        (
            "非 object parameters (配列)",
            json!([{"type": "function", "function": {"name": "x", "parameters": [1, 2]}}]),
        ),
        (
            "不正 type",
            json!([{"type": "bogus", "function": {"name": "x"}}]),
        ),
        ("空 object", json!([{}])),
        ("tool が文字列", json!(["not a tool"])),
    ];
    for (case, tools) in cases {
        let mut body = oa_body(json!([user_msg("t0")]));
        body["tools"] = tools;
        let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
        assert_oa_error(status, &v, &format!("OpenAI {case}"));
    }
}

#[tokio::test]
async fn invalid_tool_definitions_are_rejected_anthropic() {
    let cases: Vec<(&str, Value)> = vec![
        (
            "空名",
            json!([{"name": "", "input_schema": {"type": "object"}}]),
        ),
        (
            "空白名",
            json!([{"name": "   ", "input_schema": {"type": "object"}}]),
        ),
        (
            "非 object schema (文字列)",
            json!([{"name": "x", "input_schema": "nope"}]),
        ),
        (
            "非 object schema (配列)",
            json!([{"name": "x", "input_schema": []}]),
        ),
        ("schema 欠落", json!([{"name": "x"}])),
        ("tool が文字列", json!(["not a tool"])),
        (
            "重複名",
            json!([
                {"name": "x", "input_schema": {"type": "object"}},
                {"name": "x", "input_schema": {"type": "object"}}
            ]),
        ),
    ];
    for (case, tools) in cases {
        let mut body = anth_body(json!([user_msg("t0")]));
        body["tools"] = tools;
        let (status, v) = post_json(&app(), "/v1/messages", &body).await;
        assert_anth_error(status, &v, &format!("Anthropic {case}"));
    }
}

// ---------------------------------------------------------------------------
// 3. 未定義の tool_choice 参照は 4xx
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_named_tool_choice_is_rejected() {
    let mut body = oa_body(json!([user_msg("t0")]));
    body["tools"] = oa_tools();
    body["tool_choice"] = json!({"type": "function", "function": {"name": "nope"}});
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_oa_error(status, &v, "OpenAI 未定義 tool_choice");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("not defined")),
        "OpenAI: 未定義名のメッセージが違う: {v}"
    );

    let mut body = anth_body(json!([user_msg("t0")]));
    body["tools"] = anth_tools();
    body["tool_choice"] = json!({"type": "tool", "name": "nope"});
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic 未定義 tool_choice");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("not defined")),
        "Anthropic: 未定義名のメッセージが違う: {v}"
    );
}

// ---------------------------------------------------------------------------
// 4. assistant 履歴の壊れた tool 引数は 4xx
// ---------------------------------------------------------------------------

fn oa_assistant_call(name: &str, arguments: Value) -> Value {
    json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": name, "arguments": arguments}
        }]
    })
}

#[tokio::test]
async fn malformed_assistant_tool_arguments_rejected_openai() {
    let cases: Vec<(&str, Value)> = vec![
        ("不正 JSON 文字列", json!("{not json")),
        ("JSON だが object でない", json!("[1, 2]")),
        ("数値", json!(123)),
        ("配列", json!([1, 2])),
    ];
    for (case, args) in cases {
        let body = oa_body(json!([
            user_msg("t0"),
            oa_assistant_call("get_weather", args)
        ]));
        let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
        assert_oa_error(status, &v, &format!("OpenAI 履歴引数 {case}"));
    }

    // 空名・不正 type も 400。
    let body = oa_body(json!([user_msg("t0"), oa_assistant_call("", json!("{}"))]));
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_oa_error(status, &v, "OpenAI 履歴 空名");

    let body = oa_body(json!([user_msg("t0"), {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "bogus", "function": {"name": "get_weather", "arguments": "{}"}}]
    }]));
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_oa_error(status, &v, "OpenAI 履歴 不正 type");
}

#[tokio::test]
async fn malformed_assistant_tool_use_rejected_anthropic() {
    let cases: Vec<(&str, Value)> = vec![
        (
            "input が文字列",
            json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": "nope"}),
        ),
        (
            "input が null",
            json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": null}),
        ),
        (
            "input が配列",
            json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": [1]}),
        ),
        (
            "name 空",
            json!({"type": "tool_use", "id": "toolu_1", "name": "", "input": {}}),
        ),
        (
            "id 空",
            json!({"type": "tool_use", "id": "", "name": "get_weather", "input": {}}),
        ),
    ];
    for (case, block) in cases {
        let body = anth_body(json!([
            user_msg("t0"),
            {"role": "assistant", "content": [block]}
        ]));
        let (status, v) = post_json(&app(), "/v1/messages", &body).await;
        assert_anth_error(status, &v, &format!("Anthropic 履歴 {case}"));
    }
}

// ---------------------------------------------------------------------------
// 5. 複数ターンの tool 履歴は panic せず扱われる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multiturn_tool_history_roundtrips_openai() {
    // 空文字引数・ネスト JSON・Unicode を 1 会話に並べる。
    let body = oa_body(json!([
        user_msg("weather?"),
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": ""}
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"東京\",\"meta\":{\"nested\":[1,2,{\"k\":true}]}}"
                    }
                }
            ]
        },
        {"role": "tool", "tool_call_id": "call_a", "content": ""},
        {"role": "tool", "tool_call_id": "call_b", "content": "{\"ok\":true,\"温度\":21}"},
        // tool_call_id 欠落 (受理して無視)
        {"role": "tool", "content": "missing id"},
        // 未知の tool_call_id (受理して無視)
        {"role": "tool", "tool_call_id": "call_unknown", "content": "unknown id"},
        user_msg("thanks"),
    ]));
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_eq!(status, StatusCode::OK, "OpenAI multiturn: {v}");
    assert!(
        v["choices"][0]["message"]["content"].is_string(),
        "OpenAI multiturn: content が文字列でない: {v}"
    );
}

#[tokio::test]
async fn multiturn_tool_history_roundtrips_anthropic() {
    let body = anth_body(json!([
        user_msg("weather?"),
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {}},
                {
                    "type": "tool_use",
                    "id": "toolu_b",
                    "name": "get_weather",
                    "input": {"city": "東京", "meta": {"nested": [1, 2, {"k": true}]}}
                }
            ]
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_a", "content": ""},
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_b",
                    "content": [{"type": "text", "text": "{\"ok\":true,\"温度\":21}"}]
                }
            ]
        },
        user_msg("thanks"),
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "Anthropic multiturn: {v}");
    assert!(
        v["content"].is_array(),
        "Anthropic multiturn: content が配列でない: {v}"
    );
}

#[tokio::test]
async fn unknown_or_missing_tool_result_id_rejected_anthropic() {
    // tool_use_id 欠落
    let body = anth_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {}}]
        },
        {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_result id 欠落");

    // 未知の tool_use_id
    let body = anth_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {}}]
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_zzz", "content": "x"}]
        }
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_result id 未知");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("does not match")),
        "Anthropic: 未知 id のメッセージが違う: {v}"
    );
}

// ---------------------------------------------------------------------------
// 6. 巨大な tool 引数でも panic / 500 にならない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_tool_arguments_do_not_panic() {
    // 約 300 KiB のネスト JSON を assistant 履歴の引数に載せる。
    let blob = "x".repeat(300 * 1024);
    let big = json!({"city": "Tokyo", "blob": blob});
    let body = oa_body(json!([
        user_msg("t0"),
        oa_assistant_call("get_weather", json!(big.to_string()))
    ]));
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_eq!(status, StatusCode::OK, "OpenAI oversized: {v}");

    let body = anth_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": big}]
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_a", "content": "ok"}]}
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "Anthropic oversized: {v}");
}

// ---------------------------------------------------------------------------
// 7. stream / 非 stream の tool_call パリティ
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq)]
struct Calls {
    text: String,
    calls: Vec<(String, Value)>,
    reason: String,
}

fn anth_nonstream_calls(v: &Value) -> Calls {
    let mut out = Calls {
        reason: v["stop_reason"].as_str().unwrap_or_default().to_string(),
        ..Default::default()
    };
    for b in v["content"].as_array().expect("content array") {
        match b["type"].as_str().unwrap_or_default() {
            "text" => out.text.push_str(b["text"].as_str().unwrap_or_default()),
            "tool_use" => {
                assert!(b["input"].is_object(), "tool_use.input 非 object: {b}");
                out.calls.push((
                    b["name"].as_str().expect("name").to_string(),
                    b["input"].clone(),
                ));
            }
            other => panic!("unexpected block {other:?}: {b}"),
        }
    }
    out
}

fn anth_stream_calls(text: &str) -> Calls {
    let mut out = Calls::default();
    let mut blocks: Vec<Option<(String, String)>> = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if line.starts_with(':') {
            continue;
        }
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data JSON");
            let name = pending.take().expect("data without event");
            assert_eq!(
                name,
                v["type"].as_str().unwrap_or_default(),
                "event != type: {data}"
            );
            match name.as_str() {
                "content_block_start" => {
                    let idx = v["index"].as_u64().expect("index") as usize;
                    while blocks.len() <= idx {
                        blocks.push(None);
                    }
                    if v["content_block"]["type"] == "tool_use" {
                        blocks[idx] = Some((
                            v["content_block"]["name"]
                                .as_str()
                                .expect("name")
                                .to_string(),
                            String::new(),
                        ));
                    }
                }
                "content_block_delta" => {
                    let idx = v["index"].as_u64().expect("index") as usize;
                    let d = &v["delta"];
                    match d["type"].as_str().unwrap_or_default() {
                        "text_delta" => out.text.push_str(d["text"].as_str().unwrap_or("")),
                        "input_json_delta" => {
                            blocks[idx]
                                .as_mut()
                                .expect("delta on non-tool block")
                                .1
                                .push_str(d["partial_json"].as_str().unwrap_or(""));
                        }
                        other => panic!("unexpected delta {other:?}: {d}"),
                    }
                }
                "message_delta" => {
                    out.reason = v["delta"]["stop_reason"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                }
                "message_start" | "content_block_stop" | "message_stop" | "ping" => {}
                other => panic!("unexpected event {other:?}"),
            }
        } else {
            assert!(line.trim().is_empty(), "unparseable SSE line: {line:?}");
        }
    }
    for (name, partial) in blocks.into_iter().flatten() {
        let input: Value = serde_json::from_str(&partial).expect("assembled tool JSON");
        out.calls.push((name, input));
    }
    out
}

fn oa_nonstream_calls(v: &Value) -> Calls {
    let ch = &v["choices"][0];
    let msg = &ch["message"];
    let mut out = Calls {
        text: msg["content"].as_str().unwrap_or_default().to_string(),
        reason: ch["finish_reason"].as_str().unwrap_or_default().to_string(),
        ..Default::default()
    };
    if let Some(arr) = msg.get("tool_calls").and_then(|a| a.as_array()) {
        for c in arr {
            assert_eq!(c["type"], "function", "tool call type: {c}");
            let name = c["function"]["name"].as_str().expect("name").to_string();
            let args = c["function"]["arguments"]
                .as_str()
                .expect("arguments must be a JSON string");
            let input: Value = serde_json::from_str(args).expect("arguments JSON");
            assert!(input.is_object(), "arguments 非 object: {args}");
            out.calls.push((name, input));
        }
    }
    out
}

fn oa_stream_calls(text: &str) -> Calls {
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "missing [DONE]: {text}"
    );
    let mut out = Calls::default();
    let mut args: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            assert!(
                line.is_empty() || line.starts_with(':'),
                "unparseable SSE line: {line:?}"
            );
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(data).expect("chunk JSON");
        let choices = v["choices"].as_array().expect("choices array");
        if choices.is_empty() {
            continue;
        }
        let ch = &choices[0];
        if let Some(t) = ch["delta"]["content"].as_str() {
            out.text.push_str(t);
        }
        if let Some(tcs) = ch["delta"]["tool_calls"].as_array() {
            for tc in tcs {
                let idx = tc["index"].as_u64().expect("index") as usize;
                while args.len() <= idx {
                    args.push((String::new(), String::new()));
                }
                if let Some(name) = tc["function"]["name"].as_str() {
                    args[idx].0 = name.to_string();
                }
                if let Some(a) = tc["function"]["arguments"].as_str() {
                    args[idx].1.push_str(a);
                }
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            out.reason = f.to_string();
        }
    }
    for (name, a) in args {
        let input: Value = serde_json::from_str(&a).expect("assembled arguments JSON");
        out.calls.push((name, input));
    }
    out
}

#[tokio::test]
async fn stream_and_nonstream_tool_calls_agree() {
    // OpenAI
    let mut body = oa_body(json!([user_msg("t0")]));
    body["tools"] = oa_tools();
    body["stream"] = json!(false);
    let (s_ns, v_ns) = post_json(
        &app_with(block_script("get_weather")),
        "/v1/chat/completions",
        &body,
    )
    .await;
    assert_eq!(s_ns, StatusCode::OK, "OpenAI ns: {v_ns}");
    let ns = oa_nonstream_calls(&v_ns);

    body["stream"] = json!(true);
    let (s_st, text_st) = post(
        &app_with(block_script("get_weather")),
        "/v1/chat/completions",
        &body,
    )
    .await;
    assert_eq!(s_st, StatusCode::OK, "OpenAI stream: {text_st}");
    let st = oa_stream_calls(&text_st);
    assert_eq!(ns.calls, st.calls, "OpenAI stream/ns の tool_calls 不一致");
    assert_eq!(ns.reason, st.reason, "OpenAI finish_reason 不一致");
    assert_eq!(ns.calls.len(), 1, "OpenAI: {ns:?}");
    assert_eq!(ns.calls[0].0, "get_weather");

    // Anthropic
    let mut body = anth_body(json!([user_msg("t0")]));
    body["tools"] = anth_tools();
    body["stream"] = json!(false);
    let (s_ns, v_ns) = post_json(
        &app_with(block_script("get_weather")),
        "/v1/messages",
        &body,
    )
    .await;
    assert_eq!(s_ns, StatusCode::OK, "Anthropic ns: {v_ns}");
    let ns = anth_nonstream_calls(&v_ns);

    body["stream"] = json!(true);
    let (s_st, text_st) = post(
        &app_with(block_script("get_weather")),
        "/v1/messages",
        &body,
    )
    .await;
    assert_eq!(s_st, StatusCode::OK, "Anthropic stream: {text_st}");
    let st = anth_stream_calls(&text_st);
    assert_eq!(ns.calls, st.calls, "Anthropic stream/ns の tool_use 不一致");
    assert_eq!(ns.reason, st.reason, "Anthropic stop_reason 不一致");
    assert_eq!(ns.calls.len(), 1, "Anthropic: {ns:?}");
    assert_eq!(ns.calls[0].0, "get_weather");
}

// ---------------------------------------------------------------------------
// 8. API ごとの tool_choice 語彙は混ざらない (native 4xx)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cross_api_tool_choice_vocabulary_is_not_shared() {
    // OpenAI は "any" を解釈しない (required のみ)。
    let mut body = oa_body(json!([user_msg("t0")]));
    body["tools"] = oa_tools();
    body["tool_choice"] = json!("any");
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_oa_error(status, &v, "OpenAI tool_choice=any");

    // Anthropic は "required" を解釈しない (any のみ)。
    let mut body = anth_body(json!([user_msg("t0")]));
    body["tools"] = anth_tools();
    body["tool_choice"] = json!("required");
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_choice=required");

    // Anthropic は OpenAI の {"type":"function"} 形を受けない。
    let mut body = anth_body(json!([user_msg("t0")]));
    body["tools"] = anth_tools();
    body["tool_choice"] = json!({"type": "function", "function": {"name": "get_weather"}});
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_choice type=function");
}

// ---------------------------------------------------------------------------
// 9. ボディ形状の不正も native 封筒 (serde 400 に落ちない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn body_shape_errors_use_native_envelopes() {
    // OpenAI: tools が配列でない / tool_calls が配列でない
    let mut body = oa_body(json!([user_msg("t0")]));
    body["tools"] = json!({"name": "x"});
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_oa_error(status, &v, "OpenAI tools 非配列");

    let body = oa_body(json!([user_msg("t0"), {
        "role": "assistant",
        "content": "",
        "tool_calls": {"not": "an array"}
    }]));
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_oa_error(status, &v, "OpenAI tool_calls 非配列");

    // Anthropic: tools が配列でない / tool_use の id が非文字列
    let mut body = anth_body(json!([user_msg("t0")]));
    body["tools"] = json!({"name": "x"});
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tools 非配列");

    let body = anth_body(json!([user_msg("t0"), {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": 5, "name": "get_weather", "input": {}}]
    }]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_use id 非文字列");
}

// ---------------------------------------------------------------------------
// 10. Anthropic tool_result のブロック不正 / tool_use id 重複は 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_tool_result_and_id_errors_are_400() {
    // content 配列に text 以外のブロック
    let body = anth_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {}}]
        },
        {
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_a",
                "content": [{"type": "image", "source": {}}]
            }]
        }
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_result image block");

    // is_error が非 boolean
    let body = anth_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {}}]
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_a", "is_error": "yes", "content": "x"}]
        }
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_result is_error 非 bool");

    // 同一 assistant 内の tool_use id 重複
    let body = anth_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_dup", "name": "get_weather", "input": {}},
                {"type": "tool_use", "id": "toolu_dup", "name": "get_weather", "input": {}}
            ]
        }
    ]));
    let (status, v) = post_json(&app(), "/v1/messages", &body).await;
    assert_anth_error(status, &v, "Anthropic tool_use id 重複");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("duplicate")),
        "Anthropic: 重複 id のメッセージが違う: {v}"
    );
}

// ---------------------------------------------------------------------------
// 11. OpenAI の重複 tool_call id は受理 (id は履歴テキストに使わない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_duplicate_tool_call_ids_are_accepted() {
    let body = oa_body(json!([
        user_msg("t0"),
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "dup", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
                {"id": "dup", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ]
        },
        {"role": "tool", "tool_call_id": "dup", "content": "ok"},
        user_msg("thanks")
    ]));
    let (status, v) = post_json(&app(), "/v1/chat/completions", &body).await;
    assert_eq!(status, StatusCode::OK, "OpenAI duplicate ids: {v}");
}
