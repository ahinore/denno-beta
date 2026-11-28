//! task 2446: Ollama `/api/chat` の tool-calling と `options` の互換監査。
//!
//! 対象: `crates/denno-server/src/ollama.rs` の `ollama_tool_defs` /
//! `tool_calls_json` / `build_params` / `NdjsonStream`。
//!
//! 固定する契約:
//!
//! - `tools` は OpenAI 形式 (`{"type":"function","function":{...}}`) と
//!   `function` を直接持つ形 (`{"name":...,"parameters":...}`) を同じに扱う。
//! - `parameters` 省略 / `parameters` が object でない定義も引数なしで受理する。
//! - 形の不正な要素だけを読み飛ばし、同じ配列の有効な定義は効かせる。
//! - `tools` が空配列 / 配列でない / null のときは抽出しない (従来どおり本文に残る)。
//! - `options` (num_predict / temperature / top_p / stop と、未知キーの seed /
//!   top_k / repeat_penalty) は tool-calling を妨げない。
//! - `stream: true` と `false` で本文・tool_calls・eval_count・prompt_eval_count・
//!   done_reason が一致する。`stream` 省略時は Ollama 仕様どおり NDJSON。
//! - `num_predict` が block の閉じタグより手前で切れた場合は、未完結 block を
//!   本文として残し `tool_calls` を出さない (stream でも同じ)。
//! - `options` の検証は tools の有無に関係なく生成前に走り、400 は Ollama 封筒。
//!
//! dummy モデル + script モデルで決定的。GPU / 実モデルは使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

/// `TOOL_VOCAB` の piece → id。
fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 完全な tool_call block を吐くスクリプト (名前 + `city=Tokyo`)。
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

/// スクリプト再生モデルで app を作る。ScriptModel は単一セッション専用なので
/// リクエストごとに新しい app を作る。
fn script_app(script: Vec<u32>) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t1"))),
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

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない ({e}): {:?}", self.body))
    }
}

async fn post_uri(app: &Router, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri("/api/chat")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

fn chat_body() -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": false,
        // greedy: script モデルの出力を決定的にする。
        "options": {"temperature": 0},
    })
}

/// OpenAI 形式の tools 定義。
fn openai_tools() -> Value {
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

/// `function` を直接持つ (Ollama の一部クライアントが送る) tools 定義。
fn bare_tools() -> Value {
    json!([{
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }])
}

fn ndjson(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {l:?}"))
        })
        .collect()
}

/// 非ストリーム応答の本文・tool_calls・eval 系。
#[derive(Debug, PartialEq)]
struct ChatSummary {
    content: String,
    tool_calls: Value,
    eval_count: u64,
    prompt_eval_count: u64,
    done_reason: String,
}

fn chat_summary(v: &Value) -> ChatSummary {
    ChatSummary {
        content: v["message"]["content"]
            .as_str()
            .unwrap_or_else(|| panic!("message.content が文字列でない: {v}"))
            .to_string(),
        tool_calls: v["message"]["tool_calls"].clone(),
        eval_count: v["eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("eval_count 無し: {v}")),
        prompt_eval_count: v["prompt_eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("prompt_eval_count 無し: {v}")),
        done_reason: v["done_reason"]
            .as_str()
            .unwrap_or_else(|| panic!("done_reason 無し: {v}"))
            .to_string(),
    }
}

fn ok_json(r: Resp) -> Value {
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    r.json()
}

fn assert_error_400(r: &Resp, needle: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "400 が JSON でない: content-type = {}",
        r.content_type
    );
    let v = r.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("error 本文が object でない: {v}"));
    assert_eq!(obj.len(), 1, "error 以外のキーが混ざる: {v}");
    let msg = v["error"]
        .as_str()
        .unwrap_or_else(|| panic!("error が文字列でない: {v}"));
    assert!(msg.contains(needle), "error に {needle:?} が無い: {msg}");
}

// ---------------------------------------------------------------------------
// tools 定義の形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_and_bare_function_forms_are_equivalent() {
    let mut body = chat_body();
    body["tools"] = openai_tools();
    let openai = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    let mut body = chat_body();
    body["tools"] = bare_tools();
    let bare = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    assert_eq!(
        chat_summary(&openai),
        chat_summary(&bare),
        "2 形式で結果が違う"
    );
    assert_eq!(openai["message"]["content"], "Checking.");
    assert_eq!(
        openai["message"]["tool_calls"],
        json!([{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}])
    );
}

#[tokio::test]
async fn tool_without_parameters_is_accepted_with_empty_schema() {
    // parameters 省略 (または object でない) は引数なし定義として正規化される。
    for def in [
        json!({"name": "get_weather"}),
        json!({"function": {"name": "get_weather", "parameters": "nope"}}),
    ] {
        let mut body = chat_body();
        body["tools"] = json!([def.clone()]);
        let v = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);
        assert_eq!(v["done"], true, "def = {def}: {v}");
        assert_eq!(
            v["message"]["tool_calls"][0]["function"]["name"], "get_weather",
            "def = {def}: {v}"
        );
        assert_eq!(v["message"]["content"], "Checking.", "def = {def}: {v}");
    }
}

#[tokio::test]
async fn malformed_entries_are_skipped_but_valid_ones_still_apply() {
    let mut body = chat_body();
    // 不正: 数値 / function が空 / name が空文字 / 配列でない要素の中身。
    // 有効: 3 番目の bare 形式。
    body["tools"] = json!([
        5,
        {"function": {}},
        {"name": "get_weather"},
        {"function": {"name": ""}},
        "s"
    ]);
    let v = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);
    assert_eq!(v["message"]["content"], "Checking.", "v = {v}");
    assert_eq!(
        v["message"]["tool_calls"],
        json!([{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]),
        "v = {v}"
    );
}

#[tokio::test]
async fn empty_or_non_array_tools_disable_extraction() {
    for tools in [json!([]), json!("nope"), Value::Null, json!([{}])] {
        let mut body = chat_body();
        body["tools"] = tools.clone();
        let v = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);
        let content = v["message"]["content"].as_str().unwrap_or_default();
        assert!(
            content.contains("<tool_call>") && content.contains("</tool_call>"),
            "tools = {tools} で block が本文に残らない: {v}"
        );
        assert!(
            v["message"]["tool_calls"].is_null(),
            "tools = {tools} で tool_calls が出た: {v}"
        );
    }
}

// ---------------------------------------------------------------------------
// tools + options
// ---------------------------------------------------------------------------

#[tokio::test]
async fn options_do_not_disturb_tool_call_extraction() {
    let mut body = chat_body();
    body["tools"] = openai_tools();
    body["options"] = json!({"temperature": 0});
    let base = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    // 既知 4 キー + 未知キー 3 キーの同時指定。
    let mut body = chat_body();
    body["tools"] = openai_tools();
    body["options"] = json!({
        "temperature": 0,
        "top_p": 1.0,
        "num_predict": 64,
        "stop": ["<<<never-appears>>>"],
        "seed": 42,
        "top_k": 40,
        "repeat_penalty": 1.1,
    });
    let with_opts = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    assert_eq!(
        chat_summary(&with_opts),
        chat_summary(&base),
        "options が tool-calling の結果を変えた"
    );
}

#[tokio::test]
async fn unknown_options_alone_are_accepted_with_tools() {
    let mut body = chat_body();
    body["tools"] = openai_tools();
    body["options"] = json!({"temperature": 0});
    let base = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    for extra in [
        json!({"seed": 1}),
        json!({"seed": "abc"}),
        json!({"top_k": 0}),
        json!({"top_k": 999}),
        json!({"repeat_penalty": 1.2}),
        json!({"repeat_penalty": "x"}),
    ] {
        let mut opts = json!({"temperature": 0});
        if let (Some(dst), Some(src)) = (opts.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        let mut body = chat_body();
        body["tools"] = openai_tools();
        body["options"] = opts.clone();
        let v = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);
        assert_eq!(
            chat_summary(&v),
            chat_summary(&base),
            "options = {opts} が出力を変えた"
        );
    }
}

#[tokio::test]
async fn num_predict_truncating_before_block_close_keeps_partial_text() {
    // block の閉じタグより手前で切れたら、未完結 block は本文に残り tool_calls は出ない。
    let mut body = chat_body();
    body["tools"] = openai_tools();
    body["options"] = json!({"temperature": 0, "num_predict": 4});
    let v = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    assert_eq!(v["eval_count"], 4, "v = {v}");
    assert_eq!(v["done_reason"], "length", "v = {v}");
    assert!(v["message"]["tool_calls"].is_null(), "v = {v}");
    let content = v["message"]["content"].as_str().unwrap_or_default();
    assert!(
        content.contains("<tool_call>") && !content.contains("</tool_call>"),
        "未完結 block の扱いが変わった: {content:?}"
    );

    // stream でも同じ本文・eval_count になる。
    let mut body = chat_body();
    body["stream"] = json!(true);
    body["tools"] = openai_tools();
    body["options"] = json!({"temperature": 0, "num_predict": 4});
    let r = post_uri(&script_app(block_script("get_weather")), &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let lines = ndjson(&r.body);
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true, "lines = {lines:?}");
    assert_eq!(last["eval_count"], 4, "lines = {lines:?}");
    assert_eq!(last["done_reason"], "length", "lines = {lines:?}");
    let streamed: String = lines
        .iter()
        .filter(|l| l["done"] == false)
        .map(|l| l["message"]["content"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(streamed, content, "stream と非 stream で本文が違う");
}

// ---------------------------------------------------------------------------
// streaming / 非 streaming の一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_and_nonstream_parity_with_tools() {
    let mut body = chat_body();
    body["tools"] = openai_tools();
    body["options"] = json!({"temperature": 0});
    let nonstream = ok_json(post_uri(&script_app(block_script("get_weather")), &body).await);

    let mut body = chat_body();
    body["stream"] = json!(true);
    body["tools"] = openai_tools();
    body["options"] = json!({"temperature": 0});
    let r = post_uri(&script_app(block_script("get_weather")), &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/x-ndjson"),
        "content-type = {}",
        r.content_type
    );
    let lines = ndjson(&r.body);
    assert!(!lines.is_empty(), "NDJSON が空");

    let mut tool_lines = Vec::new();
    for l in &lines {
        let c = l["message"]["content"].as_str().unwrap_or_default();
        assert!(
            !c.contains("<tool_call>") && !c.contains("</tool_call>"),
            "block 断片が chunk に漏れた: {l}"
        );
        if l["message"]["tool_calls"].is_array() {
            tool_lines.push(l.clone());
        }
    }
    assert_eq!(tool_lines.len(), 1, "tool_calls 行が 1 本でない: {lines:?}");
    let tool_line = &tool_lines[0];
    assert_eq!(tool_line["done"], false, "tool 行が done=true: {tool_line}");
    assert_eq!(
        tool_line["message"]["content"], nonstream["message"]["content"],
        "stream と非 stream で本文が違う"
    );
    assert_eq!(
        tool_line["message"]["tool_calls"], nonstream["message"]["tool_calls"],
        "stream と非 stream で tool_calls が違う"
    );

    let last = lines.last().unwrap();
    assert_eq!(last["done"], true, "最終行が done=true でない: {last}");
    for key in ["eval_count", "prompt_eval_count", "done_reason"] {
        assert_eq!(
            last[key], nonstream[key],
            "{key} が stream と非 stream で違う"
        );
    }
}

#[tokio::test]
async fn omitted_stream_defaults_to_ndjson_with_tools() {
    let mut body = chat_body();
    body.as_object_mut().unwrap().remove("stream");
    body["tools"] = openai_tools();
    let r = post_uri(&script_app(block_script("get_weather")), &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/x-ndjson"),
        "stream 省略時に NDJSON でない: {}",
        r.content_type
    );
    let lines = ndjson(&r.body);
    assert_eq!(lines.last().unwrap()["done"], true, "lines = {lines:?}");
    assert!(
        lines.iter().any(|l| l["message"]["tool_calls"].is_array()),
        "stream 省略で tool_calls が出ない: {lines:?}"
    );
}

// ---------------------------------------------------------------------------
// options の検証は tools の有無に関係なく先行する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_options_are_400_before_tool_processing() {
    // 非有限 temperature / 不正な stop は tools 付きでも生成前に 400。
    for (opts, needle) in [
        (json!({"temperature": 1e40}), "temperature"),
        (json!({"top_p": 1e40}), "top_p"),
        (json!({"stop": 5}), "options.stop"),
        (json!({"stop": ["a", 1]}), "options.stop"),
    ] {
        for stream in [false, true] {
            let mut body = chat_body();
            body["stream"] = json!(stream);
            body["tools"] = openai_tools();
            body["options"] = opts.clone();
            let r = post_uri(&script_app(block_script("get_weather")), &body).await;
            assert_error_400(&r, needle);
        }
    }
}
