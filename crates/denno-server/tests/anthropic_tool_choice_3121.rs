//! task 3121: Anthropic `/v1/messages` の `tool_choice` × 空/欠落 tools ×
//! 不正 `input_schema` × `disable_parallel_tool_use` の監査。
//!
//! 対象 (すべて `/v1/messages` と `/v1/messages/count_tokens` の両端点、
//! および stream / 非 stream のパリティ):
//!
//! 1. tools 欠落 / `null` / `[]` × tool_choice の全形 (文字列 auto/any/none、
//!    オブジェクト auto/any/none、`{"type":"tool","name":X}`) は 400。
//!    tool_choice 未指定 / `null` は tools が空でも通常生成 (200 end_turn)
//! 2. tools が空なら tool_choice の構文より「tools が無い」が先に効く
//! 3. `input_schema` が object 以外 (`string` / 数値 / 真偽値 / `null` / 配列)
//!    は 400 `invalid_request_error`。tool_choice のどの形でも同じ
//! 4. `input_schema` 欠落 / `tools` が配列以外 / `tools[].name` 欠落は
//!    ボディのデシリアライズ段で 400 (Anthropic 封筒)
//! 5. `input_schema: {}` は受理される (中身は検証しない)
//! 6. `disable_parallel_tool_use` (真偽値) は無視され、無指定と応答が同一
//! 7. `disable_parallel_tool_use` の非真偽値・トップレベル配置も無視される
//!    (400 にしない。現行の寛容な契約を固定)
//! 8. `disable_parallel_tool_use` は tools 空の 400 も不正 schema の 400 も
//!    迂回しない
//! 9. 検証順は決定的: tool_choice 構文 → tools 定義 (schema) → 名前存在
//! 10. 同一リクエストの再送は決定的 (id を除いて同一)
//!
//! fixture は `tests/anthropic_tool_choice_1741.rs` と同一 (ScriptModel +
//! tool 語彙)。ScriptModel は 1 セッション専用なので比較の各辺で app を作り直す。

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
// app / HTTP 補助
// ---------------------------------------------------------------------------

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn app_from_engine(engine: Engine) -> Router {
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

/// ScriptModel + 標準 tool トークナイザ。`fallback` はマスク時の第 2 候補。
fn script_app(script: Vec<u32>, fallback: u32) -> Router {
    script_app_with(tool_tokenizer().unwrap(), script, fallback)
}

fn script_app_with(tok: DennoTokenizer, script: Vec<u32>, fallback: u32) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, fallback)),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

async fn post_raw(app: &Router, path: &str, body: &Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post_json(app: &Router, path: &str, body: &Value) -> (StatusCode, Value) {
    let (status, text) = post_raw(app, path, body).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v)
}

fn sse_events(text: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] != "ping" {
                out.push(v);
            }
        }
    }
    out
}

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

async fn stream(app: &Router, mut body: Value) -> Vec<Value> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    sse_events(&text)
}

// ---------------------------------------------------------------------------
// 応答の形
// ---------------------------------------------------------------------------

/// `id` (message / tool_use) は毎回変わるので落とす。
fn normalized(v: &Value) -> Value {
    let mut v = v.clone();
    if let Some(o) = v.as_object_mut() {
        o.remove("id");
    }
    if let Some(blocks) = v["content"].as_array_mut() {
        for b in blocks {
            if let Some(o) = b.as_object_mut() {
                o.remove("id");
            }
        }
    }
    v
}

/// 非ストリーム応答 → (stop_reason, 本文, [(name, input)])。
fn ns_shape(v: &Value) -> (String, String, Vec<(String, Value)>) {
    let stop = v["stop_reason"].as_str().unwrap_or_default().to_string();
    let mut text = String::new();
    let mut calls = Vec::new();
    for b in v["content"].as_array().cloned().unwrap_or_default() {
        match b["type"].as_str() {
            Some("text") => text.push_str(b["text"].as_str().unwrap_or_default()),
            Some("tool_use") => calls.push((
                b["name"].as_str().unwrap_or_default().to_string(),
                b["input"].clone(),
            )),
            _ => {}
        }
    }
    (stop, text, calls)
}

/// SSE イベント列 → 同じ 3 つ組。
fn st_shape(events: &[Value]) -> (String, String, Vec<(String, Value)>) {
    let mut text = String::new();
    let mut names: Vec<(u64, String)> = Vec::new();
    let mut partials: Vec<(u64, String)> = Vec::new();
    let mut stop = String::new();
    for e in events {
        match e["type"].as_str() {
            Some("content_block_start") => {
                if e["content_block"]["type"] == "tool_use" {
                    let i = e["index"].as_u64().expect("index が無い");
                    names.push((
                        i,
                        e["content_block"]["name"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                    ));
                }
            }
            Some("content_block_delta") => {
                if e["delta"]["type"] == "text_delta" {
                    text.push_str(e["delta"]["text"].as_str().unwrap_or_default());
                }
                if e["delta"]["type"] == "input_json_delta" {
                    let i = e["index"].as_u64().expect("index が無い");
                    let p = e["delta"]["partial_json"].as_str().unwrap_or_default();
                    match partials.iter_mut().find(|(k, _)| *k == i) {
                        Some((_, s)) => s.push_str(p),
                        None => partials.push((i, p.to_string())),
                    }
                }
            }
            Some("message_delta") => {
                if let Some(s) = e["delta"]["stop_reason"].as_str() {
                    stop = s.to_string();
                }
            }
            _ => {}
        }
    }
    names.sort();
    let calls = names
        .into_iter()
        .map(|(i, n)| {
            let input = partials
                .iter()
                .find(|(k, _)| *k == i)
                .and_then(|(_, p)| serde_json::from_str(p).ok())
                .unwrap_or(Value::Null);
            (n, input)
        })
        .collect();
    (stop, text, calls)
}

/// Anthropic の 400 封筒の共通検査 (`param` キーは載らない)。
fn assert_invalid_request(status: StatusCode, v: &Value, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(v["type"], "error", "{case}: body = {v}");
    assert_eq!(
        v["error"]["type"], "invalid_request_error",
        "{case}: body = {v}"
    );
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

fn message_contains(v: &Value, needle: &str) -> bool {
    v["error"]["message"]
        .as_str()
        .is_some_and(|m| m.contains(needle))
}

/// 400 を `/v1/messages` / `count_tokens` / stream の 3 経路で突き合わせる。
async fn assert_400_everywhere(body: &Value, needle: &str, case: &str) {
    let app = script_app(plain_script(), tid("t0"));
    let (s_msg, v_msg) = post_json(&app, "/v1/messages", body).await;
    assert_invalid_request(s_msg, &v_msg, case);
    assert!(
        message_contains(&v_msg, needle),
        "{case}: message に {needle:?} が無い: {v_msg}"
    );

    let (s_cnt, v_cnt) = post_json(&app, "/v1/messages/count_tokens", body).await;
    assert_eq!(s_cnt, s_msg, "{case}: 端点で status が違う");
    assert_eq!(v_cnt, v_msg, "{case}: 端点で本文が違う");

    let mut sbody = body.clone();
    sbody["stream"] = json!(true);
    let (s_st, text) = post_raw(&app, "/v1/messages", &sbody).await;
    assert_eq!(s_st, StatusCode::BAD_REQUEST, "{case}: stream = {text}");
    let v_st: Value = serde_json::from_str(&text)
        .unwrap_or_else(|_| panic!("{case}: stream の 400 が JSON ではない: {text}"));
    assert_eq!(v_st, v_msg, "{case}: stream と非 stream で本文が違う");
}

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn tools_json() -> Value {
    json!([
        {
            "name": "get_weather",
            "description": "Get current weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        },
        {
            "name": "run_tool",
            "description": "Run a tool",
            "input_schema": {"type": "object", "properties": {}}
        }
    ])
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn body_with_tools(choice: Option<Value>) -> Value {
    let mut body = base_body();
    body["tools"] = tools_json();
    if let Some(c) = choice {
        body["tool_choice"] = c;
    }
    body
}

/// 完全な tool_call block 1 個 + eos。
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

/// tools の 3 形 (欠落 / null / 空配列)。
fn empty_tools_shapes() -> Vec<(&'static str, Option<Value>)> {
    vec![
        ("tools 欠落", None),
        ("tools=null", Some(Value::Null)),
        ("tools=[]", Some(json!([]))),
    ]
}

fn with_tools_shape(body: &mut Value, tools: &Option<Value>) {
    match tools {
        None => {}
        Some(t) => body["tools"] = t.clone(),
    }
}

// ---------------------------------------------------------------------------
// 1. tool_choice の全形 × 空/欠落 tools は 400、未指定/null は 200
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_choice_form_with_empty_tools_is_400() {
    let choices: Vec<(&str, Value)> = vec![
        ("文字列 auto", json!("auto")),
        ("文字列 any", json!("any")),
        ("文字列 none", json!("none")),
        ("object auto", json!({"type": "auto"})),
        ("object any", json!({"type": "any"})),
        ("object none", json!({"type": "none"})),
        (
            "object tool (既存名)",
            json!({"type": "tool", "name": "get_weather"}),
        ),
        (
            "object tool (未定義名)",
            json!({"type": "tool", "name": "nope"}),
        ),
    ];
    for (tname, tools) in empty_tools_shapes() {
        for (cname, choice) in &choices {
            let mut body = base_body();
            with_tools_shape(&mut body, &tools);
            body["tool_choice"] = choice.clone();
            let case = format!("{tname} + {cname}");
            // 空 tools の判定は tool_choice の構文検証より先。
            assert_400_everywhere(&body, "only allowed when tools are provided", &case).await;
        }
    }
}

#[tokio::test]
async fn omitted_or_null_choice_with_empty_tools_generates_normally() {
    for (tname, tools) in empty_tools_shapes() {
        for (label, choice) in [("未指定", None), ("null", Some(Value::Null))] {
            let mut body = base_body();
            with_tools_shape(&mut body, &tools);
            if let Some(c) = choice {
                body["tool_choice"] = c;
            }
            let case = format!("{tname} + tool_choice {label}");
            // tools が空でも、モデルが tool_call を書いたら生テキストのまま
            // (tools_active=false で抽出しない)。
            let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
            let (stop, text, calls) = ns_shape(&v);
            assert_eq!(stop, "end_turn", "{case}: {v}");
            assert!(calls.is_empty(), "{case}: {calls:?}");
            assert!(
                text.contains("<tool_call>") && text.contains("</tool_call>"),
                "{case}: 生 block が本文に残っていない: {text:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 空 tools は tool_choice の構文より先 (不正値でも「tools が無い」)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_tools_check_precedes_choice_syntax() {
    for (tname, tools) in empty_tools_shapes() {
        for (cname, choice) in [
            ("不正文字列", json!("bogus")),
            ("空 object", json!({})),
            ("type 数値", json!({"type": 5})),
            ("tool で name 無し", json!({"type": "tool"})),
            ("tool で name 空", json!({"type": "tool", "name": ""})),
        ] {
            let mut body = base_body();
            with_tools_shape(&mut body, &tools);
            body["tool_choice"] = choice;
            assert_400_everywhere(
                &body,
                "only allowed when tools are provided",
                &format!("{tname} + {cname}"),
            )
            .await;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. input_schema が object 以外は 400 (tool_choice の全形で同じ)
// ---------------------------------------------------------------------------

fn tool_with_schema(schema: Value) -> Value {
    json!([{
        "name": "get_weather",
        "description": "Get current weather",
        "input_schema": schema
    }])
}

#[tokio::test]
async fn non_object_input_schema_is_400_for_every_choice() {
    let bad_schemas: Vec<(&str, Value)> = vec![
        ("文字列", json!("not an object")),
        ("数値", json!(5)),
        ("負数", json!(-1)),
        ("真偽値", json!(true)),
        ("null", Value::Null),
        ("配列", json!([{"type": "object"}])),
    ];
    let choices: Vec<(&str, Option<Value>)> = vec![
        ("未指定", None),
        ("auto", Some(json!({"type": "auto"}))),
        ("any", Some(json!({"type": "any"}))),
        ("none", Some(json!({"type": "none"}))),
        (
            "tool 指定",
            Some(json!({"type": "tool", "name": "get_weather"})),
        ),
    ];
    for (sname, schema) in &bad_schemas {
        for (cname, choice) in &choices {
            let mut body = base_body();
            body["tools"] = tool_with_schema(schema.clone());
            if let Some(c) = choice {
                body["tool_choice"] = c.clone();
            }
            let case = format!("input_schema {sname} + tool_choice {cname}");
            assert_400_everywhere(&body, "input_schema must be an object", &case).await;
        }
    }
}

#[tokio::test]
async fn invalid_schema_beats_named_tool_lookup() {
    // schema 検証は名前の存在検証より先 (指定名が既存でも 400 は schema)。
    let mut body = base_body();
    body["tools"] = json!([{
        "name": "get_weather",
        "input_schema": "nope"
    }]);
    body["tool_choice"] = json!({"type": "tool", "name": "get_weather"});
    assert_400_everywhere(&body, "input_schema must be an object", "schema vs named").await;

    // 未定義名でも同じ (schema が先)。
    let mut body = base_body();
    body["tools"] = json!([{
        "name": "get_weather",
        "input_schema": "nope"
    }]);
    body["tool_choice"] = json!({"type": "tool", "name": "missing"});
    assert_400_everywhere(
        &body,
        "input_schema must be an object",
        "schema vs missing name",
    )
    .await;
}

// ---------------------------------------------------------------------------
// 4. デシリアライズ段の 400 (input_schema 欠落・tools 非配列・name 欠落)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_tool_entries_are_400_at_body_parse() {
    let cases: Vec<(&str, Value)> = vec![
        ("input_schema 欠落", json!([{"name": "get_weather"}])),
        (
            "name 欠落",
            json!([{"input_schema": {"type": "object"}}]),
        ),
        (
            "name が数値",
            json!([{"name": 7, "input_schema": {"type": "object"}}]),
        ),
        ("tools が object", json!({"name": "get_weather"})),
        ("tools が文字列", json!("get_weather")),
    ];
    for (cname, tools) in &cases {
        for choice in [None, Some(json!({"type": "auto"}))] {
            let mut body = base_body();
            body["tools"] = tools.clone();
            if let Some(c) = choice.clone() {
                body["tool_choice"] = c;
            }
            let case = format!("{cname} + choice {choice:?}");
            let app = script_app(plain_script(), tid("t0"));
            let (s_msg, v_msg) = post_json(&app, "/v1/messages", &body).await;
            assert_invalid_request(s_msg, &v_msg, &case);
            assert!(
                message_contains(&v_msg, "invalid request body"),
                "{case}: body = {v_msg}"
            );
            let (s_cnt, v_cnt) = post_json(&app, "/v1/messages/count_tokens", &body).await;
            assert_eq!(s_cnt, s_msg, "{case}: 端点で status が違う");
            assert_eq!(v_cnt, v_msg, "{case}: 端点で本文が違う");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. input_schema: {} は受理 (中身は検証しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_object_schema_is_accepted() {
    let mut body = base_body();
    body["tools"] = tool_with_schema(json!({}));

    // auto: tool_use を抽出する。
    let mut auto = body.clone();
    auto["tool_choice"] = json!({"type": "auto"});
    let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), auto).await;
    assert_eq!(v["stop_reason"], "tool_use", "auto: {v}");
    assert_eq!(ns_shape(&v).2.len(), 1, "auto: {v}");

    // none: tools を隠して生テキスト。
    let mut none = body.clone();
    none["tool_choice"] = json!({"type": "none"});
    let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), none).await;
    assert_eq!(v["stop_reason"], "end_turn", "none: {v}");
    assert!(ns_shape(&v).2.is_empty(), "none: {v}");

    // count_tokens も 200 (検証を通る)。
    let app = script_app(plain_script(), tid("t0"));
    let (s, v) = post_json(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert!(v["input_tokens"].as_u64().is_some(), "body = {v}");
}

#[tokio::test]
async fn extra_tool_fields_are_tolerated() {
    // Anthropic クライアント (Claude Code 等) は tools[] に `type` や
    // `cache_control` を載せる。ToolDef は未知フィールドを拒否しないので
    // 受理され、ツール定義の検証結果は素の定義と同一になる。
    let mut with_extra = base_body();
    with_extra["tools"] = json!([{
        "name": "get_weather",
        "type": "custom",
        "description": "Get current weather",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        "cache_control": {"type": "ephemeral"}
    }]);
    with_extra["tool_choice"] = json!({"type": "auto"});

    let a = nonstream(
        &script_app(block_script("get_weather"), tid("t0")),
        body_with_tools(Some(json!({"type": "auto"}))),
    )
    .await;
    let b = nonstream(&script_app(block_script("get_weather"), tid("t0")), with_extra).await;
    assert_eq!(normalized(&a), normalized(&b), "未知の tools[] フィールドで応答が変わった");
    assert_eq!(ns_shape(&b).2[0].0, "get_weather");
}

// ---------------------------------------------------------------------------
// 6. disable_parallel_tool_use (真偽値) は無視される
// ---------------------------------------------------------------------------
#[tokio::test]
async fn boolean_disable_parallel_tool_use_is_ignored() {
    let pairs: Vec<(&str, Value, Value)> = vec![
        (
            "auto",
            json!({"type": "auto"}),
            json!({"type": "auto", "disable_parallel_tool_use": true}),
        ),
        (
            "auto false",
            json!({"type": "auto"}),
            json!({"type": "auto", "disable_parallel_tool_use": false}),
        ),
        (
            "any",
            json!({"type": "any"}),
            json!({"type": "any", "disable_parallel_tool_use": true}),
        ),
        (
            "none",
            json!({"type": "none"}),
            json!({"type": "none", "disable_parallel_tool_use": true}),
        ),
        (
            "tool 指定",
            json!({"type": "tool", "name": "get_weather"}),
            json!({"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}),
        ),
    ];
    for (case, plain, extra) in pairs {
        let a = nonstream(
            &script_app(block_script("get_weather"), tid("t0")),
            body_with_tools(Some(plain)),
        )
        .await;
        let b = nonstream(
            &script_app(block_script("get_weather"), tid("t0")),
            body_with_tools(Some(extra.clone())),
        )
        .await;
        assert_eq!(
            normalized(&a),
            normalized(&b),
            "{case}: disable_parallel_tool_use で応答が変わった"
        );
    }
}

#[tokio::test]
async fn boolean_disable_parallel_matches_on_both_transports() {
    for (case, choice) in [
        ("auto", json!({"type": "auto", "disable_parallel_tool_use": true})),
        ("any", json!({"type": "any", "disable_parallel_tool_use": true})),
        ("none", json!({"type": "none", "disable_parallel_tool_use": true})),
        (
            "tool 指定",
            json!({"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}),
        ),
    ] {
        let body = body_with_tools(Some(choice));
        let ns = ns_shape(&nonstream(&script_app(block_script("get_weather"), tid("t0")), body.clone()).await);
        let st = st_shape(&stream(&script_app(block_script("get_weather"), tid("t0")), body).await);
        assert_eq!(ns, st, "{case}: stream / 非 stream で形が違う");
    }
}

// ---------------------------------------------------------------------------
// 7. 非真偽値・トップレベル配置の disable_parallel_tool_use も無視
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_boolean_disable_parallel_tool_use_is_ignored() {
    for (label, val) in [
        ("文字列 yes", json!("yes")),
        ("数値 1", json!(1)),
        ("null", Value::Null),
        ("object", json!({"enabled": true})),
        ("配列", json!([true])),
    ] {
        let mut body = body_with_tools(Some(json!({"type": "auto"})));
        body["tool_choice"]["disable_parallel_tool_use"] = val;
        let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
        assert_eq!(v["stop_reason"], "tool_use", "{label}: {v}");
        assert_eq!(ns_shape(&v).2.len(), 1, "{label}: {v}");
    }
}

#[tokio::test]
async fn top_level_disable_parallel_tool_use_is_ignored() {
    // Anthropic の disable_parallel_tool_use は tool_choice 内が正だが、
    // トップレベルに置かれても未知フィールドとして無視される (400 にしない)。
    let base = body_with_tools(Some(json!({"type": "auto"})));
    let mut with_top = base.clone();
    with_top["disable_parallel_tool_use"] = json!(true);

    let a = nonstream(&script_app(block_script("get_weather"), tid("t0")), base).await;
    let b = nonstream(&script_app(block_script("get_weather"), tid("t0")), with_top).await;
    assert_eq!(normalized(&a), normalized(&b), "トップレベル配置で応答が変わった");
}

// ---------------------------------------------------------------------------
// 8. disable_parallel_tool_use は既存の 400 を迂回しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn disable_parallel_does_not_bypass_empty_tools() {
    for (tname, tools) in empty_tools_shapes() {
        for (cname, choice) in [
            ("auto", json!({"type": "auto", "disable_parallel_tool_use": true})),
            ("any", json!({"type": "any", "disable_parallel_tool_use": true})),
            ("none", json!({"type": "none", "disable_parallel_tool_use": true})),
            (
                "tool",
                json!({"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}),
            ),
        ] {
            let mut body = base_body();
            with_tools_shape(&mut body, &tools);
            body["tool_choice"] = choice;
            assert_400_everywhere(
                &body,
                "only allowed when tools are provided",
                &format!("{tname} + {cname} + disable_parallel"),
            )
            .await;
        }
    }
}

#[tokio::test]
async fn disable_parallel_does_not_mask_invalid_schema() {
    let mut body = base_body();
    body["tools"] = tool_with_schema(json!("nope"));
    body["tool_choice"] = json!({"type": "auto", "disable_parallel_tool_use": true});
    assert_400_everywhere(
        &body,
        "input_schema must be an object",
        "disable_parallel + bad schema",
    )
    .await;
}

// ---------------------------------------------------------------------------
// 9. 検証順: tool_choice 構文 → tools 定義 → 名前存在
// ---------------------------------------------------------------------------

#[tokio::test]
async fn validation_order_is_deterministic() {
    // (a) tool_choice 構文が tools 定義より先。
    let mut body = base_body();
    body["tools"] = tool_with_schema(json!("nope"));
    body["tool_choice"] = json!("bogus");
    assert_400_everywhere(&body, "unsupported value", "syntax before schema").await;

    // (b) schema が名前存在より先。
    let mut body = base_body();
    body["tools"] = tool_with_schema(json!("nope"));
    body["tool_choice"] = json!({"type": "tool", "name": "missing"});
    assert_400_everywhere(&body, "input_schema must be an object", "schema before name").await;

    // (c) name 空は schema より先 (validate_tools のループ内順)。
    let mut body = base_body();
    body["tools"] = json!([{"name": "", "input_schema": "nope"}]);
    body["tool_choice"] = json!({"type": "auto"});
    assert_400_everywhere(&body, "tools[].name", "empty name before schema").await;

    // (d) 名前存在は最後。
    let mut body = body_with_tools(Some(json!({"type": "tool", "name": "missing"})));
    body["tools"] = tools_json();
    assert_400_everywhere(&body, "is not defined in tools", "name lookup last").await;

    // (e) 重複名は schema の後 (validate_anthropic_tools が後段)。
    let mut body = base_body();
    body["tools"] = json!([
        {"name": "get_weather", "input_schema": "nope"},
        {"name": "get_weather", "input_schema": {"type": "object"}}
    ]);
    body["tool_choice"] = json!({"type": "auto"});
    assert_400_everywhere(&body, "input_schema must be an object", "schema before duplicate").await;

    // (f) 両方正常なら重複名が効く。
    let mut body = base_body();
    body["tools"] = json!([
        {"name": "get_weather", "input_schema": {"type": "object"}},
        {"name": "get_weather", "input_schema": {"type": "object"}}
    ]);
    body["tool_choice"] = json!({"type": "auto"});
    assert_400_everywhere(&body, "duplicate tool name", "duplicate name").await;
}

// ---------------------------------------------------------------------------
// 10. 再送の決定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn repeated_requests_are_deterministic() {
    let bodies: Vec<(&str, Value)> = vec![
        (
            "tools=[] + choice 未指定",
            {
                let mut b = base_body();
                b["tools"] = json!([]);
                b
            },
        ),
        (
            "disable_parallel true",
            body_with_tools(Some(
                json!({"type": "auto", "disable_parallel_tool_use": true}),
            )),
        ),
        (
            "input_schema {}",
            {
                let mut b = base_body();
                b["tools"] = tool_with_schema(json!({}));
                b["tool_choice"] = json!({"type": "none"});
                b
            },
        ),
    ];
    for (case, body) in bodies {
        let a = nonstream(&script_app(block_script("get_weather"), tid("t0")), body.clone()).await;
        let b = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
        assert_eq!(normalized(&a), normalized(&b), "{case}: 再送で応答が変わった");
    }
}
