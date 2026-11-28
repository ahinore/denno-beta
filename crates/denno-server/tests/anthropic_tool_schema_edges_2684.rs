//! task 2684: Anthropic `/v1/messages` の tool 定義 (JSON Schema) と
//! malformed `tools` ペイロード、マルチターン `tool_use` / `tool_result` の
//! エッジ契約。
//!
//! 固定する契約:
//!
//! 1. ネストした JSON Schema (`properties` / `required` / `enum` / `anyOf`) を
//!    持つ tool 定義は受理され、tools がプロンプトへ載る (`usage.input_tokens`
//!    が tools 無しより増える)。`/v1/messages/count_tokens` は同じ値を返す。
//! 2. `tools: []` は tools 無しと同じ (200)。ただし `tool_choice` を伴うと
//!    既存契約どおり 400。
//! 3. `tool_choice` の `auto` / `any` / `{"type":"tool","name":...}` は
//!    `<tool_call>` を出すスクリプトで `stop_reason: "tool_use"` になり、
//!    `none` は tools を隠して抽出しない (生テキスト + `end_turn`)。
//!    未定義ツール名の `tool` は 400。
//! 4. malformed `tools` (name 欠落・空・非文字列、input_schema 欠落・非 object、
//!    description 非文字列、tools 非配列、null 要素) はすべて 4xx の
//!    Anthropic 封筒 (トップレベルは `type`/`error` のみ、panic なし)。
//! 5. 重複した tool 名は 400 (`tools[].name: duplicate tool name ...`)。
//!    `/v1/messages` と `/v1/messages/count_tokens` で同じ本文。
//! 6. `tools[].description` は 16 KiB まで。ちょうど上限は 200、1 byte 超過は
//!    400 (`too large`)。
//! 7. マルチターン `tool_use` + `tool_result` は明示テキスト履歴と同じ
//!    プロンプト (input_tokens) と出力になり、block の並び順を保つ。
//!    `is_error` true/false、content の文字列 / text block 配列は等価。
//! 8. 未知 / 前方参照の `tool_use_id` は 400 (`does not match`)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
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

fn script_app_with(tok: DennoTokenizer, script: Vec<u32>, fallback: u32) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, fallback)),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

/// ScriptModel + 標準 tool トークナイザ。
fn script_app(script: Vec<u32>, fallback: u32) -> Router {
    script_app_with(tool_tokenizer().unwrap(), script, fallback)
}

/// `tools[]` を chat template に描く最小トークナイザ (tools 1 件 = 1 トークン)。
/// 標準 `tool_tokenizer()` のテンプレートは tools を無視するため、
/// tools がプロンプトへ載ったかを `usage.input_tokens` で観測できない。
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

const WIDE_CONTEXT: usize = 512;

/// 長いプロンプト用の決定的モデル (dummy の文脈長 64 では tool_use 2 個を
/// 含む履歴が入らないため、比較テストだけ文脈長を広げる)。
struct WideModel;

impl denno_engine::model::Model for WideModel {
    fn context(&self) -> usize {
        WIDE_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[denno_engine::testutil::DUMMY_EOS]
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut denno_engine::kv_cache::KvCache,
    ) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; denno_engine::testutil::DUMMY_VOCAB];
        logits[(last + 1) % denno_engine::testutil::DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % denno_engine::testutil::DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> denno_engine::kv_cache::KvCache {
        denno_engine::kv_cache::KvCache::new(1, 4, WIDE_CONTEXT)
    }
}

fn wide_app() -> Router {
    let engine = Engine::from_parts(
        Box::new(WideModel),
        denno_engine::testutil::dummy_tokenizer().unwrap(),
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

async fn post_full(app: &Router, path: &str, body: &Value) -> (StatusCode, HeaderMap, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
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

/// 非ストリーミング応答を要求し、200 を確認して JSON を返す。
async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, "/v1/messages", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

fn input_tokens(v: &Value) -> u64 {
    v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.input_tokens が無い: {v}"))
}

fn text_of(v: &Value) -> &str {
    v["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("content[0].text が文字列ではない: {v}"))
}

fn tool_use_blocks(v: &Value) -> Vec<Value> {
    v["content"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|b| b["type"] == "tool_use")
        .collect()
}

/// Anthropic の 400 封筒を厳密に検証し、`error.message` を返す。
fn assert_clean_error(
    status: StatusCode,
    headers: &HeaderMap,
    v: &Value,
    must_contain: &[&str],
) -> String {
    assert!(
        status.is_client_error() && status != StatusCode::NOT_FOUND,
        "4xx (404 以外) でない: status = {status}, body = {v}"
    );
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
    assert_eq!(top_keys, vec!["error", "type"], "封筒のトップレベルが余計: {v}");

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
    for needle in must_contain {
        assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
    }
    msg.to_string()
}

/// `/v1/messages` と `/v1/messages/count_tokens` の両方で 400 封筒と
/// 同じ本文を確認する。
async fn assert_both_400(app: &Router, body: &Value, needles: &[&str]) {
    let (s1, h1, v1) = post_full(app, "/v1/messages", body).await;
    let m1 = assert_clean_error(s1, &h1, &v1, needles);
    let (s2, h2, v2) = post_full(app, "/v1/messages/count_tokens", body).await;
    let m2 = assert_clean_error(s2, &h2, &v2, needles);
    assert_eq!(s1, s2, "両端点で status が違う: {v1} / {v2}");
    assert_eq!(m1, m2, "両端点で message が違う: {v1} / {v2}");
}

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

/// 完全な tool_call block 1 個 + eos (`</tool_call>` 付き = 抽出対象)。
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

/// ネストした JSON Schema を持つ tool 定義 (enum / anyOf / required / 入れ子)。
fn nested_tools() -> Value {
    json!([
        {
            "name": "get_weather",
            "description": "Get current weather",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "enum": ["Tokyo", "Osaka"]},
                    "unit": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "options": {
                        "type": "object",
                        "properties": {"days": {"type": "integer", "minimum": 1}},
                        "required": ["days"]
                    }
                },
                "required": ["city"],
                "additionalProperties": false
            }
        },
        {
            "name": "run_tool",
            "description": "Run a tool",
            "input_schema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "anyOf": [{"enum": ["fast"]}, {"enum": ["slow"]}]}
                }
            }
        }
    ])
}

fn body_with_tools(tools: Value, choice: Option<Value>) -> Value {
    let mut body = base_body();
    body["tools"] = tools;
    if let Some(c) = choice {
        body["tool_choice"] = c;
    }
    body
}

fn expected_xml(name: &str, param: &str, value: &str) -> String {
    format!(
        "<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>"
    )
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

fn tool_result_block(id: &str, content: Value) -> Value {
    json!({"type": "tool_result", "tool_use_id": id, "content": content})
}

fn history_body(messages: Value) -> Value {
    let mut body = base_body();
    body["messages"] = messages;
    body
}

// ---------------------------------------------------------------------------
// 1. ネスト JSON Schema は受理され、プロンプトへ載る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn nested_schema_tools_are_accepted_and_reach_prompt() {
    let prompt_tokens = |body: Value| async move {
        let app = script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0"));
        nonstream(&app, body).await
    };

    let no_tools = prompt_tokens(base_body()).await;
    let with_tools = prompt_tokens(body_with_tools(nested_tools(), None)).await;

    assert_eq!(with_tools["type"], "message", "{with_tools}");
    assert_eq!(with_tools["stop_reason"], "end_turn", "{with_tools}");
    assert!(tool_use_blocks(&with_tools).is_empty(), "{with_tools}");
    assert!(
        input_tokens(&with_tools) > input_tokens(&no_tools),
        "tools がプロンプトへ載っていない (tools={}, no_tools={})",
        input_tokens(&with_tools),
        input_tokens(&no_tools)
    );

    // count_tokens は同じ値を返す (同じ prepare_chat を通る)。
    let body = body_with_tools(nested_tools(), None);
    let app = script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0"));
    let (status, text) = post_raw(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    let counted: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        counted["input_tokens"].as_u64(),
        Some(input_tokens(&with_tools)),
        "count_tokens と usage.input_tokens が違う: {counted} / {with_tools}"
    );
}

// ---------------------------------------------------------------------------
// 2. tools: [] は単独なら有効、tool_choice を伴うと 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_tools_is_valid_alone_but_rejected_with_tool_choice() {
    let prompt_tokens = |body: Value| async move {
        let app = script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0"));
        nonstream(&app, body).await
    };

    let no_tools = prompt_tokens(base_body()).await;
    let empty = prompt_tokens(body_with_tools(json!([]), None)).await;
    assert_eq!(empty["stop_reason"], "end_turn", "{empty}");
    assert_eq!(
        input_tokens(&empty),
        input_tokens(&no_tools),
        "tools: [] が tools 無しと同じプロンプトになっていない"
    );

    for choice in [
        json!("auto"),
        json!("none"),
        json!({"type": "tool", "name": "get_weather"}),
    ] {
        let body = body_with_tools(json!([]), Some(choice.clone()));
        let app = script_app(plain_script(), tid("t0"));
        assert_both_400(&app, &body, &["tool_choice is only allowed when tools are provided"])
            .await;
    }
}

// ---------------------------------------------------------------------------
// 3. tool_choice の各モード
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_choice_auto_any_tool_force_tool_use_and_none_hides() {
    for (case, choice) in [
        ("auto", json!("auto")),
        ("any", json!("any")),
        ("tool", json!({"type": "tool", "name": "get_weather"})),
    ] {
        let body = body_with_tools(nested_tools(), Some(choice));
        let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
        assert_eq!(v["stop_reason"], "tool_use", "{case}: {v}");
        let blocks = tool_use_blocks(&v);
        assert_eq!(blocks.len(), 1, "{case}: {v}");
        assert_eq!(blocks[0]["name"], "get_weather", "{case}: {v}");
        assert_eq!(blocks[0]["input"], json!({"city": "Tokyo"}), "{case}: {v}");
    }

    // none は tools を隠し、抽出もしない。
    let body = body_with_tools(nested_tools(), Some(json!("none")));
    let v = nonstream(&script_app(block_script("get_weather"), tid("t0")), body).await;
    assert_eq!(v["stop_reason"], "end_turn", "{v}");
    assert!(tool_use_blocks(&v).is_empty(), "none で tool_use が出た: {v}");

    // 未定義ツール名の tool は 400。
    let body = body_with_tools(
        nested_tools(),
        Some(json!({"type": "tool", "name": "missing_tool"})),
    );
    assert_both_400(&script_app(plain_script(), tid("t0")), &body, &["not defined"]).await;
}

// ---------------------------------------------------------------------------
// 4. malformed tools はすべて clean 4xx
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_tools_payloads_are_clean_4xx() {
    let cases: Vec<(&str, Value, &str)> = vec![
        ("tools が object", json!({"get_weather": {}}), "invalid request body"),
        ("tools が文字列", json!("nope"), "invalid request body"),
        ("tools の要素が null", json!([null]), "invalid request body"),
        ("name 欠落", json!([{"input_schema": {"type": "object"}}]), "name"),
        ("name が数値", json!([{"name": 1, "input_schema": {}}]), "invalid request body"),
        ("name が空", json!([{"name": "", "input_schema": {}}]), "non-empty"),
        ("name が空白のみ", json!([{"name": "   ", "input_schema": {}}]), "non-empty"),
        ("input_schema 欠落", json!([{"name": "get_weather"}]), "input_schema"),
        ("input_schema が文字列", json!([{"name": "get_weather", "input_schema": "x"}]), "input_schema"),
        ("input_schema が null", json!([{"name": "get_weather", "input_schema": null}]), "input_schema"),
        ("input_schema が配列", json!([{"name": "get_weather", "input_schema": []}]), "input_schema"),
        ("description が数値", json!([{"name": "get_weather", "description": 1, "input_schema": {}}]), "invalid request body"),
    ];

    for (case, tools, needle) in cases {
        let body = body_with_tools(tools, None);
        let (status, headers, v) = post_full(&script_app(plain_script(), tid("t0")), "/v1/messages", &body).await;
        let msg = assert_clean_error(status, &headers, &v, &[needle]);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
        assert!(!msg.is_empty(), "{case}");
    }
}

// ---------------------------------------------------------------------------
// 5. 重複した tool 名は 400 (両端点)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_tool_names_are_400_on_both_endpoints() {
    let dup = json!([
        {
            "name": "get_weather",
            "description": "first",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        },
        {
            "name": "get_weather",
            "description": "second",
            "input_schema": {"type": "object", "properties": {}}
        }
    ]);
    let body = body_with_tools(dup, None);
    assert_both_400(
        &script_app(plain_script(), tid("t0")),
        &body,
        &["duplicate", "get_weather"],
    )
    .await;

    // 大文字小文字違いは別名として受理される (過剰拒否しない)。
    let case_variant = json!([
        {"name": "get_weather", "input_schema": {}},
        {"name": "Get_Weather", "input_schema": {}}
    ]);
    let body = body_with_tools(case_variant, None);
    let v = nonstream(&script_app(plain_script(), tid("t0")), body).await;
    assert_eq!(v["stop_reason"], "end_turn", "{v}");
}

// ---------------------------------------------------------------------------
// 6. description の上限境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_tool_description_boundary() {
    let max = denno_server::MAX_TOOL_DESCRIPTION_BYTES;
    let at_limit = json!([{
        "name": "get_weather",
        "description": "x".repeat(max),
        "input_schema": {"type": "object", "properties": {}}
    }]);
    let v = nonstream(
        &script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0")),
        body_with_tools(at_limit, None),
    )
    .await;
    assert_eq!(v["stop_reason"], "end_turn", "上限ちょうどが拒否された");

    let over = json!([{
        "name": "get_weather",
        "description": "x".repeat(max + 1),
        "input_schema": {"type": "object", "properties": {}}
    }]);
    let body = body_with_tools(over, None);
    assert_both_400(
        &script_app_with(tools_aware_tokenizer(), plain_script(), tid("t0")),
        &body,
        &["too large", "description"],
    )
    .await;
}

// ---------------------------------------------------------------------------
// 7. マルチターン履歴は明示テキストと同じプロンプト・出力になる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multi_turn_history_matches_explicit_text() {
    let implicit = history_body(json!([
        user(json!("weather in tokyo?")),
        assistant(json!([
            {"type": "text", "text": "Let me check."},
            tool_use_block("toolu_1", "get_weather", json!({"city": "Tokyo"}))
        ])),
        user(json!([tool_result_block("toolu_1", json!("sunny 25C"))])),
        user(json!("thanks")),
    ]));
    let explicit = history_body(json!([
        user(json!("weather in tokyo?")),
        assistant(json!(format!(
            "Let me check.\n\n{}",
            expected_xml("get_weather", "city", "Tokyo")
        ))),
        user(json!("<tool_response>\nsunny 25C\n</tool_response>")),
        user(json!("thanks")),
    ]));

    let a = nonstream(&wide_app(), implicit).await;
    let b = nonstream(&wide_app(), explicit).await;
    assert_eq!(
        input_tokens(&a),
        input_tokens(&b),
        "tool 履歴が明示テキストと同じプロンプトになっていない"
    );
    assert_eq!(text_of(&a), text_of(&b));
}

#[tokio::test]
async fn multiple_tool_results_keep_source_order() {
    let implicit = history_body(json!([
        user(json!("weather?")),
        assistant(json!([
            tool_use_block("toolu_1", "get_weather", json!({"city": "Tokyo"})),
            tool_use_block("toolu_2", "run_tool", json!({"city": "Osaka"}))
        ])),
        // 結果は id 昇順ではなく、書いた順 (2 → 1) のまま履歴へ載る。
        user(json!([
            tool_result_block("toolu_2", json!("second")),
            tool_result_block("toolu_1", json!("first"))
        ])),
        user(json!("thanks")),
    ]));
    let explicit = history_body(json!([
        user(json!("weather?")),
        assistant(json!(format!(
            "{}\n\n{}",
            expected_xml("get_weather", "city", "Tokyo"),
            expected_xml("run_tool", "city", "Osaka")
        ))),
        user(json!(
            "<tool_response>\nsecond\n</tool_response>\n<tool_response>\nfirst\n</tool_response>"
        )),
        user(json!("thanks")),
    ]));

    let a = nonstream(&wide_app(), implicit).await;
    let b = nonstream(&wide_app(), explicit).await;
    assert_eq!(input_tokens(&a), input_tokens(&b), "結果の並び順が保たれていない");
    assert_eq!(text_of(&a), text_of(&b));
}

// ---------------------------------------------------------------------------
// 8. is_error / content の形はプロンプトに影響しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn is_error_and_content_forms_are_equivalent() {
    let history = |result: Value| {
        history_body(json!([
            user(json!("weather in tokyo?")),
            assistant(json!([tool_use_block(
                "toolu_1",
                "get_weather",
                json!({"city": "Tokyo"})
            )])),
            user(json!([result])),
            user(json!("thanks")),
        ]))
    };

    let baseline = nonstream(&wide_app(), history(tool_result_block("toolu_1", json!("sunny 25C")))).await;

    for flag in [true, false] {
        let mut block = tool_result_block("toolu_1", json!("sunny 25C"));
        block["is_error"] = json!(flag);
        let v = nonstream(&wide_app(), history(block)).await;
        assert_eq!(
            input_tokens(&v),
            input_tokens(&baseline),
            "is_error = {flag} がプロンプトへ影響している"
        );
        assert_eq!(text_of(&v), text_of(&baseline));
    }

    // text block 配列は連結されて文字列と同じになる。
    let array_form = tool_result_block(
        "toolu_1",
        json!([
            {"type": "text", "text": "sunny "},
            {"type": "text", "text": "25C"}
        ]),
    );
    let v = nonstream(&wide_app(), history(array_form)).await;
    assert_eq!(input_tokens(&v), input_tokens(&baseline), "配列 content が文字列と違う");
    assert_eq!(text_of(&v), text_of(&baseline));

    // 空配列 / null は空文字 content と同じ。
    let empty = nonstream(&wide_app(), history(tool_result_block("toolu_1", json!([])))).await;
    let null = nonstream(&wide_app(), history(tool_result_block("toolu_1", Value::Null))).await;
    let empty_str = nonstream(&wide_app(), history(tool_result_block("toolu_1", json!("")))).await;
    assert_eq!(input_tokens(&empty), input_tokens(&empty_str));
    assert_eq!(input_tokens(&null), input_tokens(&empty_str));
    assert_eq!(text_of(&empty), text_of(&empty_str));
    assert_eq!(text_of(&null), text_of(&empty_str));

    // is_error の型違いは 400。
    let mut bad = tool_result_block("toolu_1", json!("sunny"));
    bad["is_error"] = json!("yes");
    assert_both_400(
        &wide_app(),
        &history(bad),
        &["tool_result.is_error must be a boolean"],
    )
    .await;
}

// ---------------------------------------------------------------------------
// 9. 未知 / 前方参照の tool_use_id は 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_tool_use_id_is_400_on_both_endpoints() {
    // 未知 id。
    let body = history_body(json!([
        user(json!("weather?")),
        assistant(json!([tool_use_block(
            "toolu_1",
            "get_weather",
            json!({"city": "Tokyo"})
        )])),
        user(json!([tool_result_block("toolu_missing", json!("sunny"))])),
    ]));
    assert_both_400(&wide_app(), &body, &["does not match"]).await;

    // 前方参照 (tool_result が tool_use より先) も未知扱い。
    let body = history_body(json!([
        user(json!([tool_result_block("toolu_1", json!("sunny"))])),
        assistant(json!([tool_use_block(
            "toolu_1",
            "get_weather",
            json!({"city": "Tokyo"})
        )])),
        user(json!("thanks")),
    ]));
    assert_both_400(&wide_app(), &body, &["does not match"]).await;

    // tool_use_id が空文字も 400。
    let body = history_body(json!([
        user(json!([tool_result_block("", json!("sunny"))])),
    ]));
    assert_both_400(&wide_app(), &body, &["non-empty"]).await;
}
