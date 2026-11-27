//! task 2334: OpenAI `tool_choice` の境界 (空/重複/未知の名前、function 欠落、
//! 非 object な parameters) を固定する。
//!
//! `openai_tool_choice_1736.rs` が「全モードの形と 400 の骨格」を押さえている
//! ので、こちらは名前と tools 定義の異常系に絞る。固定する内容:
//!
//! 1. `"none"` / `"auto"` / `"required"` は最小構成の tools でも受理される
//! 2. `{"type":"function",...}` で `function` 欠落 / `name` 欠落 / `name: null` /
//!    `name: 数値` は 400 `param: "tool_choice"`
//! 3. `function.name` が空文字は 400、空白のみは「未定義」として 400
//! 4. tools に無い名前は 400
//! 5. tools 定義側の重複名は受理され、名前指定・required も動く
//!    (重複はプロンプトにも 2 回載る)
//! 6. tools 定義側の空名 (欠落 / "" / 空白のみ) は 400
//!    `param: "tools[0].function.name"`
//! 7. `parameters` が object 以外は 400 `param: "tools[i].function.parameters"`。
//!    未指定 / `null` は空 object schema として受理
//! 8. 400 の優先順位は「tools 定義 → tool_choice 構文 → 名前存在」
//! 9. 上記 400 は `stream: true` でも同じ JSON (SSE にはならない)
//!
//! `denno-engine` の tool 用ダミー (`ScriptModel` + ByteLevel トークナイザ) を使う。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// スクリプト / アプリ構築
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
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

/// tool_call を出さない素の本文。
fn plain_script() -> Vec<u32> {
    ["Checking.", "eos"].iter().map(|p| tid(p)).collect()
}

fn state_app(engine: Engine) -> Router {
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

fn script_app(script: Vec<u32>) -> Router {
    script_app_with(tool_tokenizer().unwrap(), script)
}

fn script_app_with(tok: DennoTokenizer, script: Vec<u32>) -> Router {
    let model = ScriptModel::new(script, tid("t1"));
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    state_app(engine)
}

/// `tools[]` を chat template に描く最小トークナイザ (名前 1 件 = 1 トークン)。
fn tools_aware_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for (piece, id) in TOOL_VOCAB {
        vocab.insert((*piece).to_string(), json!(id));
    }
    vocab.insert("[UNK]".to_string(), json!(33));
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
    });
    let template = "{%- for t in tools %}t0 {{ t.function.name }} {% endfor %}t1";
    DennoTokenizer::from_json_str(&tok_json.to_string(), Some(template.to_string()))
        .expect("tools-aware testutil tokenizer")
}

// ---------------------------------------------------------------------------
// HTTP 補助
// ---------------------------------------------------------------------------

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn post_sse(app: &Router, body: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

// ---------------------------------------------------------------------------
// リクエスト / 応答の形
// ---------------------------------------------------------------------------

/// 最小構成: 1 件の function 定義。
fn single_tool(name: &str) -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }])
}

/// 同じ名前を 2 回並べた tools 定義。
fn duplicate_tools(name: &str) -> Value {
    json!([
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object", "properties": {}}}
        },
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object", "properties": {}}}
        }
    ])
}

fn chat_body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 48,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

/// 非ストリーム応答から (finish_reason, content, calls[(name, arguments)])。
fn non_stream_shape(v: &Value) -> (String, String, Vec<(String, String)>) {
    let choice = &v["choices"][0];
    let finish = choice["finish_reason"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let msg = &choice["message"];
    let content = msg["content"].as_str().unwrap_or_default().to_string();
    let calls = msg["tool_calls"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| {
                    (
                        c["function"]["name"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                        c["function"]["arguments"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    (finish, content, calls)
}

/// SSE 応答から同じ 3 つ組を組み立てる。
fn stream_shape(text: &str) -> (String, String, Vec<(String, String)>) {
    let mut content = String::new();
    let mut names: std::collections::BTreeMap<u64, String> = Default::default();
    let mut args: std::collections::BTreeMap<u64, String> = Default::default();
    let mut finish = String::new();
    for c in &sse_chunks(text) {
        for ch in c["choices"].as_array().cloned().unwrap_or_default() {
            if let Some(t) = ch["delta"]["content"].as_str() {
                content.push_str(t);
            }
            if let Some(tcs) = ch["delta"]["tool_calls"].as_array() {
                for tc in tcs {
                    let idx = tc["index"].as_u64().expect("index が無い");
                    if let Some(n) = tc["function"]["name"].as_str() {
                        names.insert(idx, n.to_string());
                    }
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        args.entry(idx).or_default().push_str(a);
                    }
                }
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = f.to_string();
            }
        }
    }
    let calls = names
        .into_iter()
        .map(|(i, n)| (n, args.remove(&i).unwrap_or_default()))
        .collect();
    (finish, content, calls)
}

/// 400 の共通検査。
fn assert_400_param(status: StatusCode, v: &Value, param: &str, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(
        v["error"]["type"], "invalid_request_error",
        "{case}: body = {v}"
    );
    assert_eq!(v["error"]["param"], param, "{case}: body = {v}");
    assert_eq!(v["error"]["code"], Value::Null, "{case}: body = {v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{case}: message が空: {v}"
    );
}

fn assert_tool_choice_400(status: StatusCode, v: &Value, case: &str) {
    assert_400_param(status, v, "tool_choice", case);
}

// ---------------------------------------------------------------------------
// 1. 文字列 3 モードは最小構成の tools でも受理される
// ---------------------------------------------------------------------------

#[tokio::test]
async fn string_modes_accept_minimal_single_tool() {
    for (mode, expect_finish) in [
        ("none", "stop"),
        ("auto", "tool_calls"),
        ("required", "tool_calls"),
    ] {
        let mut body = chat_body(false, Some(single_tool("get_weather")));
        body["tool_choice"] = json!(mode);
        let app = script_app(block_script("get_weather"));
        let (status, v) = post(&app, body).await;
        assert_eq!(status, StatusCode::OK, "mode={mode}: body = {v}");
        let (finish, _, calls) = non_stream_shape(&v);
        assert_eq!(finish, expect_finish, "mode={mode}: body = {v}");
        if mode == "none" {
            assert!(
                calls.is_empty(),
                "mode=none で tool_calls が出た: {calls:?}"
            );
        } else {
            assert_eq!(calls.len(), 1, "mode={mode}: {calls:?}");
            assert_eq!(calls[0].0, "get_weather");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. function オブジェクトの欠落フィールドは 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn function_object_missing_fields_are_400() {
    let cases: Vec<(&str, Value)> = vec![
        ("function 欠落", json!({"type": "function"})),
        (
            "function=null",
            json!({"type": "function", "function": Value::Null}),
        ),
        ("function={}", json!({"type": "function", "function": {}})),
        (
            "name 欠落",
            json!({"type": "function", "function": {"description": "x"}}),
        ),
        (
            "name=null",
            json!({"type": "function", "function": {"name": Value::Null}}),
        ),
        (
            "name=数値",
            json!({"type": "function", "function": {"name": 7}}),
        ),
        (
            "name=配列",
            json!({"type": "function", "function": {"name": ["get_weather"]}}),
        ),
    ];
    for (case, choice) in cases {
        let mut body = chat_body(false, Some(single_tool("get_weather")));
        body["tool_choice"] = choice;
        let app = script_app(plain_script());
        let (status, v) = post(&app, body).await;
        assert_tool_choice_400(status, &v, case);
    }
}

// ---------------------------------------------------------------------------
// 3. 空文字 / 空白のみの function.name
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_function_name_is_400_and_blank_is_undefined() {
    // 空文字は構文段で弾く。
    let mut body = chat_body(false, Some(single_tool("get_weather")));
    body["tool_choice"] = json!({"type": "function", "function": {"name": ""}});
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_tool_choice_400(status, &v, "空名");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("non-empty")),
        "body = {v}"
    );

    // 空白のみは構文は通るが「定義に無い」段で弾く。
    for (case, name) in [
        ("空白のみ", "   "),
        ("前後空白付きの既存名", " get_weather"),
    ] {
        let mut body = chat_body(false, Some(single_tool("get_weather")));
        body["tool_choice"] = json!({"type": "function", "function": {"name": name}});
        let app = script_app(plain_script());
        let (status, v) = post(&app, body).await;
        assert_tool_choice_400(status, &v, case);
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("is not defined in tools")),
            "{case}: body = {v}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. tools に無い名前は 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_function_name_is_400() {
    for (case, name) in [
        ("未定義名", "nope"),
        ("大小文字違い", "Get_Weather"),
        ("別ツール名", "run_tool"),
    ] {
        let mut body = chat_body(false, Some(single_tool("get_weather")));
        body["tool_choice"] = json!({"type": "function", "function": {"name": name}});
        let app = script_app(plain_script());
        let (status, v) = post(&app, body).await;
        assert_tool_choice_400(status, &v, case);
    }
}

// ---------------------------------------------------------------------------
// 5. tools 定義の重複名は受理される
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_tool_names_are_accepted_in_every_mode() {
    for (mode, choice) in [
        ("auto", json!("auto")),
        ("required", json!("required")),
        (
            "名前指定",
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ),
    ] {
        let mut body = chat_body(false, Some(duplicate_tools("get_weather")));
        body["tool_choice"] = choice;
        let app = script_app(block_script("get_weather"));
        let (status, v) = post(&app, body).await;
        assert_eq!(status, StatusCode::OK, "mode={mode}: body = {v}");
        let (finish, _, calls) = non_stream_shape(&v);
        assert_eq!(finish, "tool_calls", "mode={mode}: body = {v}");
        assert_eq!(calls.len(), 1, "mode={mode}: {calls:?}");
        assert_eq!(calls[0].0, "get_weather");
    }

    // none は重複していても tools をプロンプトから外す。
    let mut body = chat_body(false, Some(duplicate_tools("get_weather")));
    body["tool_choice"] = json!("none");
    let app = script_app(block_script("get_weather"));
    let (status, v) = post(&app, body).await;
    assert_eq!(status, StatusCode::OK, "none: body = {v}");
    let (finish, content, calls) = non_stream_shape(&v);
    assert_eq!(finish, "stop", "none: body = {v}");
    assert!(calls.is_empty(), "none: {calls:?}");
    assert!(content.contains("<tool_call>"));
}

#[tokio::test]
async fn duplicate_tool_names_reach_prompt_twice() {
    let prompt_tokens = |tools: Option<Value>| {
        let body = chat_body(false, tools);
        let app = script_app_with(tools_aware_tokenizer(), plain_script());
        async move {
            let (status, v) = post(&app, body).await;
            assert_eq!(status, StatusCode::OK, "body = {v}");
            v["usage"]["prompt_tokens"].as_u64().unwrap()
        }
    };

    let none = prompt_tokens(None).await;
    let single = prompt_tokens(Some(single_tool("get_weather"))).await;
    let duplicate = prompt_tokens(Some(duplicate_tools("get_weather"))).await;
    assert!(
        single > none,
        "1 件がプロンプトに届いていない ({single} vs {none})"
    );
    assert_eq!(
        duplicate - none,
        2 * (single - none),
        "重複定義が 2 回プロンプトへ載っていない (none={none}, single={single}, dup={duplicate})"
    );
}

// ---------------------------------------------------------------------------
// 6. tools 定義側の空名は 400 (param は tools[0].function.name)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn blank_tool_names_in_definitions_are_400() {
    let cases: Vec<(&str, Value)> = vec![
        (
            "name 空文字",
            json!({"type": "function", "function": {"name": ""}}),
        ),
        (
            "name 空白のみ",
            json!({"type": "function", "function": {"name": "  "}}),
        ),
        ("name 欠落", json!({"type": "function", "function": {}})),
        ("function 欠落", json!({"type": "function"})),
    ];
    for (case, tool) in cases {
        let mut body = chat_body(false, Some(json!([tool])));
        body["tool_choice"] = json!("auto");
        let app = script_app(plain_script());
        let (status, v) = post(&app, body).await;
        assert_400_param(
            status,
            &v,
            "tools[0].function.name",
            &format!("{case} + auto"),
        );
    }
}

// ---------------------------------------------------------------------------
// 7. parameters が object 以外は 400 / null と未指定は受理
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_object_parameters_are_400() {
    for (case, params) in [
        ("文字列", json!("not-an-object")),
        ("数値", json!(5)),
        ("配列", json!([])),
        ("真偽値", json!(true)),
    ] {
        let tools = json!([{
            "type": "function",
            "function": {"name": "get_weather", "parameters": params}
        }]);
        let mut body = chat_body(false, Some(tools));
        body["tool_choice"] = json!("auto");
        let app = script_app(plain_script());
        let (status, v) = post(&app, body).await;
        assert_400_param(
            status,
            &v,
            "tools[0].function.parameters",
            &format!("{case} parameters"),
        );
    }
}

#[tokio::test]
async fn null_or_missing_parameters_are_accepted_as_empty_schema() {
    for (case, function) in [
        ("parameters 未指定", json!({"name": "get_weather"})),
        (
            "parameters=null",
            json!({"name": "get_weather", "parameters": Value::Null}),
        ),
        (
            "parameters={}",
            json!({"name": "get_weather", "parameters": {}}),
        ),
    ] {
        let tools = json!([{"type": "function", "function": function}]);
        let mut body = chat_body(false, Some(tools));
        body["tool_choice"] = json!("auto");
        let app = script_app(block_script("get_weather"));
        let (status, v) = post(&app, body).await;
        assert_eq!(status, StatusCode::OK, "{case}: body = {v}");
        assert_eq!(non_stream_shape(&v).0, "tool_calls", "{case}: body = {v}");
    }
}

#[tokio::test]
async fn tool_choice_function_parameters_are_ignored() {
    // tool_choice 側の function は name しか読まない。parameters が object で
    // なくても 400 にはせず、名前の存在だけで判定する。
    let mut body = chat_body(false, Some(single_tool("get_weather")));
    body["tool_choice"] = json!({
        "type": "function",
        "function": {"name": "get_weather", "parameters": "not-an-object"}
    });
    let app = script_app(block_script("get_weather"));
    let (status, v) = post(&app, body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    assert_eq!(non_stream_shape(&v).0, "tool_calls");
}

// ---------------------------------------------------------------------------
// 8. 400 の優先順位: tools 定義 → tool_choice 構文 → 名前存在
// ---------------------------------------------------------------------------

#[tokio::test]
async fn validation_order_definitions_before_tool_choice() {
    // (a) parameters 不正 + tool_choice の名前未定義 → parameters が先。
    let tools = json!([{
        "type": "function",
        "function": {"name": "get_weather", "parameters": "oops"}
    }]);
    let mut body = chat_body(false, Some(tools));
    body["tool_choice"] = json!({"type": "function", "function": {"name": "nope"}});
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_400_param(
        status,
        &v,
        "tools[0].function.parameters",
        "parameters 不正 + 未定義名",
    );

    // (b) tools の空名 + tool_choice の不正値 → tools が先。
    let tools = json!([{"type": "function", "function": {"name": " "}}]);
    let mut body = chat_body(false, Some(tools));
    body["tool_choice"] = json!("bogus");
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_400_param(status, &v, "tools[0].function.name", "空名 + 不正値");

    // (c) tools が空なら、tool_choice の値の妥当性より「tools が無い」が先。
    let mut body = chat_body(false, None);
    body["tool_choice"] = json!({"type": "function", "function": {"name": ""}});
    let app = script_app(plain_script());
    let (status, v) = post(&app, body).await;
    assert_tool_choice_400(status, &v, "tools 無し + 空名");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("only allowed when tools are provided")),
        "body = {v}"
    );
}

// ---------------------------------------------------------------------------
// 9. 異常系は stream: true でも同じ JSON 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_cases_return_json_400_on_stream_too() {
    let cases: Vec<(&str, Value, Value, &str)> = vec![
        (
            "空名",
            single_tool("get_weather"),
            json!({"type": "function", "function": {"name": ""}}),
            "tool_choice",
        ),
        (
            "未定義名",
            single_tool("get_weather"),
            json!({"type": "function", "function": {"name": "nope"}}),
            "tool_choice",
        ),
        (
            "name 欠落",
            single_tool("get_weather"),
            json!({"type": "function", "function": {}}),
            "tool_choice",
        ),
        (
            "parameters 不正",
            json!([{
                "type": "function",
                "function": {"name": "get_weather", "parameters": 5}
            }]),
            json!("auto"),
            "tools[0].function.parameters",
        ),
        (
            "tools 側の空名",
            json!([{"type": "function", "function": {"name": ""}}]),
            json!("required"),
            "tools[0].function.name",
        ),
    ];
    for (case, tools, choice, param) in cases {
        let mut body = chat_body(false, Some(tools));
        body["tool_choice"] = choice;
        let app = script_app(plain_script());
        let (status, v) = post(&app, body.clone()).await;
        assert_400_param(status, &v, param, &format!("{case} (non-stream)"));

        body["stream"] = json!(true);
        let app = script_app(plain_script());
        let (status, text) = post_sse(&app, body).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{case}: stream の 400 が JSON ではない: {text}"
        );
        let sv: Value = serde_json::from_str(&text)
            .unwrap_or_else(|_| panic!("{case}: stream の 400 が JSON ではない: {text}"));
        assert_eq!(sv, v, "{case}: stream と非 stream でエラー本文が違う");
        assert_eq!(sv["error"]["param"], param, "{case}: {sv}");
    }
}

// ---------------------------------------------------------------------------
// 10. 重複名 + 名前指定は stream / 非 stream で一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_names_named_choice_agrees_on_both_paths() {
    let mut body = chat_body(false, Some(duplicate_tools("get_weather")));
    body["tool_choice"] = json!({"type": "function", "function": {"name": "get_weather"}});

    let app = script_app(block_script("run_tool"));
    let (status, v) = post(&app, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "non-stream: {v}");
    let ns = non_stream_shape(&v);

    let mut sbody = body;
    sbody["stream"] = json!(true);
    let app = script_app(block_script("run_tool"));
    let (status, text) = post_sse(&app, sbody).await;
    assert_eq!(status, StatusCode::OK, "stream: {text}");
    let st = stream_shape(&text);

    assert_eq!(ns.0, "tool_calls");
    assert_eq!(ns.0, st.0);
    assert_eq!(ns.1, st.1);
    assert_eq!(ns.2.len(), 1);
    assert_eq!(ns.2, st.2);
    assert_eq!(ns.2[0].0, "get_weather", "重複名の拘束が効いていない");
}
