//! Task 3824: tool call output is well formed in every API style, even when the
//! model output is not.
//!
//! The formatter is shared (`extract_tool_calls` / `parse_tool_call_inner` in
//! `lib.rs`, `StreamAssembler` in `stream_asm.rs`, then the per-style writers in
//! `lib.rs` (Anthropic), `openai.rs` and `ollama.rs`). This file drives the same
//! scripted model text through every style, streamed and non-streamed, and pins:
//!
//! - every response body / SSE frame / NDJSON line parses as JSON,
//! - the documented tool-call fields are present with the documented types,
//! - the documented finish / stop / done reason is returned,
//! - stream and non-stream agree on text, calls and reason.
//!
//! Rows (scripted model text):
//! 1. complete call, 2. two calls, 3. truncated mid-arguments (max_tokens),
//! 4. truncated by a stop string, 5. invalid JSON arguments,
//! 6. unknown tool name, 7. tool-call text when no tools were offered.
//!
//! CPU only: dummy `ScriptModel` + tool tokenizer, no model files, loopback
//! `tower::ServiceExt::oneshot` (no sockets).

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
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

fn ids(pieces: &[&str]) -> Vec<u32> {
    pieces.iter().map(|p| tid(p)).collect()
}

/// App whose model replays `script` one token per forward. `extra` extends the
/// tokenizer vocab (used for the JSON-form block, which is not in TOOL_VOCAB).
fn script_app(script: Vec<u32>, extra: &[&str]) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tool_tokenizer_with(extra).unwrap(),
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

// ---------------------------------------------------------------------------
// request bodies / tool definitions per style
// ---------------------------------------------------------------------------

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

#[derive(Clone, Copy)]
struct Case<'a> {
    /// Max tokens for every style (Ollama `options.num_predict`).
    max_tokens: usize,
    /// Stop sequences for every style.
    stop: &'a [&'a str],
    /// Offer the `get_weather` tool.
    tools: bool,
}

fn anth_body(case: Case<'_>, stream: bool) -> Value {
    let mut b = json!({
        "model": MODEL,
        "max_tokens": case.max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
    });
    if case.tools {
        b["tools"] = anth_tools();
    }
    if !case.stop.is_empty() {
        b["stop_sequences"] = json!(case.stop);
    }
    b
}

fn oa_body(case: Case<'_>, stream: bool) -> Value {
    let mut b = json!({
        "model": MODEL,
        "max_tokens": case.max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
    });
    if case.tools {
        b["tools"] = oa_tools();
    }
    if !case.stop.is_empty() {
        b["stop"] = json!(case.stop);
    }
    b
}

fn ol_body(case: Case<'_>, stream: bool) -> Value {
    let mut b = json!({
        "model": MODEL,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
        "options": {"temperature": 0, "num_predict": case.max_tokens},
    });
    if case.tools {
        b["tools"] = oa_tools();
    }
    if !case.stop.is_empty() {
        b["options"]["stop"] = json!(case.stop);
    }
    b
}

// ---------------------------------------------------------------------------
// Anthropic (/v1/messages)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq)]
struct Calls {
    text: String,
    /// (name, input object)
    calls: Vec<(String, Value)>,
    reason: String,
    stop_sequence: Option<String>,
}

fn anth_parse_nonstream(v: &Value) -> Calls {
    let content = v["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content is not an array: {v}"));
    let mut out = Calls {
        reason: v["stop_reason"].as_str().unwrap_or_default().to_string(),
        stop_sequence: v["stop_sequence"].as_str().map(str::to_string),
        ..Default::default()
    };
    for b in content {
        match b["type"].as_str().unwrap_or_default() {
            "text" => out.text.push_str(
                b["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("text block: {b}")),
            ),
            "tool_use" => {
                let id = b["id"]
                    .as_str()
                    .unwrap_or_else(|| panic!("tool_use id: {b}"));
                assert_tool_id(id);
                let name = b["name"]
                    .as_str()
                    .unwrap_or_else(|| panic!("tool_use name: {b}"))
                    .to_string();
                assert!(
                    b["input"].is_object(),
                    "tool_use.input is not a JSON object: {b}"
                );
                out.calls.push((name, b["input"].clone()));
            }
            other => panic!("unexpected content block type {other:?}: {b}"),
        }
    }
    out
}

fn assert_tool_id(id: &str) {
    let hex = id
        .strip_prefix("toolu_")
        .unwrap_or_else(|| panic!("tool_use id does not start with toolu_: {id}"));
    assert_eq!(hex.len(), 24, "tool_use id hex length: {id}");
    assert!(
        hex.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "tool_use id is not lowercase hex: {id}"
    );
}

fn anth_parse_stream(text: &str) -> Calls {
    let mut out = Calls::default();
    let mut pending: Option<String> = None;
    // index -> (name, partial_json)
    let mut blocks: Vec<Option<(String, String)>> = Vec::new();
    let mut started_tools = 0usize;
    for line in text.lines() {
        if line.starts_with(':') {
            continue;
        }
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("SSE data is not JSON ({e}): {data:?}"));
            assert!(v.is_object(), "SSE data is not an object: {data:?}");
            let name = pending
                .take()
                .unwrap_or_else(|| panic!("data line without event line: {data:?}"));
            assert_eq!(
                name,
                v["type"].as_str().unwrap_or_default(),
                "event name != data.type: {data}"
            );
            match name.as_str() {
                "content_block_start" => {
                    let idx = v["index"].as_u64().expect("start.index") as usize;
                    while blocks.len() <= idx {
                        blocks.push(None);
                    }
                    if v["content_block"]["type"] == "tool_use" {
                        let id = v["content_block"]["id"].as_str().expect("tool id");
                        assert_tool_id(id);
                        let n = v["content_block"]["name"]
                            .as_str()
                            .expect("tool name")
                            .to_string();
                        blocks[idx] = Some((n, String::new()));
                        started_tools += 1;
                    }
                }
                "content_block_delta" => {
                    let idx = v["index"].as_u64().expect("delta.index") as usize;
                    let d = &v["delta"];
                    match d["type"].as_str().unwrap_or_default() {
                        "text_delta" => out.text.push_str(d["text"].as_str().unwrap_or("")),
                        "input_json_delta" => {
                            let slot =
                                blocks
                                    .get_mut(idx)
                                    .and_then(|b| b.as_mut())
                                    .unwrap_or_else(|| {
                                        panic!("input_json_delta on non-tool block {idx}")
                                    });
                            slot.1.push_str(d["partial_json"].as_str().unwrap_or(""));
                        }
                        other => panic!("unexpected delta type {other:?}: {d}"),
                    }
                }
                "message_delta" => {
                    out.reason = v["delta"]["stop_reason"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    out.stop_sequence = v["delta"]["stop_sequence"].as_str().map(str::to_string);
                }
                "message_start" | "content_block_stop" | "message_stop" | "ping" => {}
                other => panic!("unexpected SSE event {other:?}"),
            }
        } else if line.trim().is_empty() {
            // frame separator
        } else {
            panic!("unparseable SSE line: {line:?}");
        }
    }
    assert!(pending.is_none(), "event line without data: {pending:?}");
    for slot in blocks.into_iter().flatten() {
        let (name, partial) = slot;
        let input: Value = serde_json::from_str(&partial)
            .unwrap_or_else(|e| panic!("tool {name} arguments are not JSON ({e}): {partial:?}"));
        assert!(
            input.is_object(),
            "tool {name} input is not an object: {input}"
        );
        out.calls.push((name, input));
    }
    assert_eq!(
        started_tools,
        out.calls.len(),
        "tool block start count != assembled calls"
    );
    out
}

async fn anth(case: Case<'_>, script: Vec<u32>, extra: &[&str]) -> (Calls, Calls) {
    let app = script_app(script.clone(), extra);
    let (status, body) = post(&app, "/v1/messages", &anth_body(case, false)).await;
    assert_eq!(status, StatusCode::OK, "anthropic non-stream: {body}");
    let ns = anth_parse_nonstream(
        &serde_json::from_str(&body).unwrap_or_else(|e| panic!("body is not JSON ({e}): {body}")),
    );

    let app = script_app(script, extra);
    let (status, body) = post(&app, "/v1/messages", &anth_body(case, true)).await;
    assert_eq!(status, StatusCode::OK, "anthropic stream: {body}");
    let st = anth_parse_stream(&body);
    (ns, st)
}

// ---------------------------------------------------------------------------
// OpenAI (/v1/chat/completions)
// ---------------------------------------------------------------------------

fn oa_parse_nonstream(v: &Value) -> Calls {
    let ch = &v["choices"][0];
    let msg = &ch["message"];
    let mut out = Calls {
        text: msg["content"].as_str().unwrap_or_default().to_string(),
        reason: ch["finish_reason"]
            .as_str()
            .unwrap_or_else(|| panic!("finish_reason is not a string: {ch}"))
            .to_string(),
        ..Default::default()
    };
    if let Some(arr) = msg.get("tool_calls") {
        for c in arr
            .as_array()
            .unwrap_or_else(|| panic!("tool_calls is not an array: {msg}"))
        {
            assert_eq!(c["type"], "function", "tool call type: {c}");
            let name = c["function"]["name"]
                .as_str()
                .unwrap_or_else(|| panic!("tool call name: {c}"))
                .to_string();
            let args = c["function"]["arguments"]
                .as_str()
                .unwrap_or_else(|| panic!("arguments is not a JSON string: {c}"));
            let input: Value = serde_json::from_str(args)
                .unwrap_or_else(|e| panic!("arguments are not JSON ({e}): {args:?}"));
            assert!(input.is_object(), "arguments are not an object: {args:?}");
            out.calls.push((name, input));
        }
    }
    out
}

fn oa_parse_stream(text: &str) -> Calls {
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "missing [DONE]: {text}"
    );
    let mut out = Calls::default();
    let mut args: Vec<(String, String)> = Vec::new();
    let mut finish_seen = 0usize;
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
        let v: Value = serde_json::from_str(data)
            .unwrap_or_else(|e| panic!("chunk is not JSON ({e}): {data:?}"));
        assert_eq!(v["object"], "chat.completion.chunk", "chunk object: {v}");
        let choices = v["choices"].as_array().expect("choices array");
        if choices.is_empty() {
            continue;
        }
        let ch = &choices[0];
        assert_eq!(ch["index"], 0, "choice index: {ch}");
        if let Some(t) = ch["delta"]["content"].as_str() {
            out.text.push_str(t);
        }
        if let Some(tcs) = ch["delta"]["tool_calls"].as_array() {
            for tc in tcs {
                let idx = tc["index"].as_u64().expect("tool index") as usize;
                while args.len() <= idx {
                    args.push((String::new(), String::new()));
                }
                if let Some(name) = tc["function"]["name"].as_str() {
                    assert_eq!(args[idx].0, "", "duplicate start for index {idx}: {tc}");
                    args[idx].0 = name.to_string();
                }
                let a = tc["function"]["arguments"]
                    .as_str()
                    .unwrap_or_else(|| panic!("arguments chunk is not a string: {tc}"));
                args[idx].1.push_str(a);
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            finish_seen += 1;
            out.reason = f.to_string();
        }
    }
    assert_eq!(finish_seen, 1, "finish_reason chunk count: {finish_seen}");
    for (name, a) in args {
        assert!(!name.is_empty(), "tool call without a start chunk");
        let input: Value = serde_json::from_str(&a)
            .unwrap_or_else(|e| panic!("assembled arguments are not JSON ({e}): {a:?}"));
        assert!(
            input.is_object(),
            "assembled arguments are not an object: {a}"
        );
        out.calls.push((name, input));
    }
    out
}

async fn oa(case: Case<'_>, script: Vec<u32>, extra: &[&str]) -> (Calls, Calls) {
    let app = script_app(script.clone(), extra);
    let (status, body) = post(&app, "/v1/chat/completions", &oa_body(case, false)).await;
    assert_eq!(status, StatusCode::OK, "openai non-stream: {body}");
    let ns = oa_parse_nonstream(
        &serde_json::from_str(&body).unwrap_or_else(|e| panic!("body is not JSON ({e}): {body}")),
    );

    let app = script_app(script, extra);
    let (status, body) = post(&app, "/v1/chat/completions", &oa_body(case, true)).await;
    assert_eq!(status, StatusCode::OK, "openai stream: {body}");
    let st = oa_parse_stream(&body);
    (ns, st)
}

// ---------------------------------------------------------------------------
// Ollama (/api/chat)
// ---------------------------------------------------------------------------

fn ol_parse_nonstream(v: &Value) -> Calls {
    let msg = &v["message"];
    let mut out = Calls {
        text: msg["content"].as_str().unwrap_or_default().to_string(),
        reason: v["done_reason"]
            .as_str()
            .unwrap_or_else(|| panic!("done_reason is not a string: {v}"))
            .to_string(),
        ..Default::default()
    };
    if let Some(arr) = msg.get("tool_calls") {
        for c in arr
            .as_array()
            .unwrap_or_else(|| panic!("tool_calls is not an array: {msg}"))
        {
            let name = c["function"]["name"]
                .as_str()
                .unwrap_or_else(|| panic!("tool call name: {c}"))
                .to_string();
            let input = c["function"]["arguments"].clone();
            assert!(input.is_object(), "Ollama arguments must be an object: {c}");
            out.calls.push((name, input));
        }
    }
    out
}

fn ol_parse_stream(text: &str) -> Calls {
    let mut out = Calls::default();
    let mut done_lines = 0usize;
    let mut lines = 0usize;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        lines += 1;
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("NDJSON line is not JSON ({e}): {line:?}"));
        assert!(v.is_object(), "NDJSON line is not an object: {line:?}");
        if let Some(msg) = v.get("message") {
            out.text.push_str(msg["content"].as_str().unwrap_or(""));
            if let Some(arr) = msg.get("tool_calls").and_then(|a| a.as_array()) {
                for c in arr {
                    let name = c["function"]["name"]
                        .as_str()
                        .unwrap_or_else(|| panic!("tool call name: {c}"))
                        .to_string();
                    let input = c["function"]["arguments"].clone();
                    assert!(input.is_object(), "Ollama arguments must be an object: {c}");
                    out.calls.push((name, input));
                }
            }
        }
        if v["done"] == true {
            done_lines += 1;
            out.reason = v["done_reason"]
                .as_str()
                .unwrap_or_else(|| panic!("done_reason is not a string: {v}"))
                .to_string();
        } else {
            assert_eq!(v["done"], false, "done is not a boolean: {v}");
        }
    }
    assert!(lines > 0, "empty NDJSON body");
    assert_eq!(done_lines, 1, "done:true line count: {done_lines}");
    out
}

async fn ol(case: Case<'_>, script: Vec<u32>, extra: &[&str]) -> (Calls, Calls) {
    let app = script_app(script.clone(), extra);
    let (status, body) = post(&app, "/api/chat", &ol_body(case, false)).await;
    assert_eq!(status, StatusCode::OK, "ollama non-stream: {body}");
    let ns = ol_parse_nonstream(
        &serde_json::from_str(&body).unwrap_or_else(|e| panic!("body is not JSON ({e}): {body}")),
    );

    let app = script_app(script, extra);
    let (status, body) = post(&app, "/api/chat", &ol_body(case, true)).await;
    assert_eq!(status, StatusCode::OK, "ollama stream: {body}");
    let st = ol_parse_stream(&body);
    (ns, st)
}

// ---------------------------------------------------------------------------
// scripts
// ---------------------------------------------------------------------------

/// `<tool_call>\n<function=name>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>`
fn block_pieces<'a>(name: &'a str) -> Vec<&'a str> {
    vec![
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
    ]
}

fn complete(name: &str) -> Vec<u32> {
    let mut p = vec!["Checking."];
    p.extend(block_pieces(name));
    p.push("eos");
    ids(&p)
}

fn two_calls() -> Vec<u32> {
    let mut p = vec!["Checking."];
    p.extend(block_pieces("get_weather"));
    p.extend(block_pieces("get_weather"));
    p.push("eos");
    ids(&p)
}

/// JSON-form block whose `arguments` is a string, not a JSON object.
const INVALID_JSON_INNER: &str = r#"{"name":"get_weather","arguments":"{not json"}"#;
/// JSON-form block with a valid object `arguments`.
const VALID_JSON_INNER: &str = r#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#;

/// `tool_tokenizer_with` assigns ids from 40 for the extra pieces, in order.
fn ids_with_extra(pieces: &[&str], extra: &[&str]) -> Vec<u32> {
    pieces
        .iter()
        .map(|piece| match extra.iter().position(|e| e == piece) {
            Some(i) => 40 + i as u32,
            None => tid(piece),
        })
        .collect()
}

fn invalid_json() -> (Vec<u32>, Vec<&'static str>) {
    let p = vec![
        "Checking.",
        "<tool_call>",
        "Ċ",
        INVALID_JSON_INNER,
        "Ċ",
        "</tool_call>",
        "eos",
    ];
    (
        ids_with_extra(&p, &[INVALID_JSON_INNER]),
        vec![INVALID_JSON_INNER],
    )
}

fn valid_json() -> (Vec<u32>, Vec<&'static str>) {
    let p = vec![
        "Checking.",
        "<tool_call>",
        "Ċ",
        VALID_JSON_INNER,
        "Ċ",
        "</tool_call>",
        "eos",
    ];
    (
        ids_with_extra(&p, &[VALID_JSON_INNER]),
        vec![VALID_JSON_INNER],
    )
}

// ---------------------------------------------------------------------------
// shared assertions
// ---------------------------------------------------------------------------

/// Stream and non-stream must agree on text, calls and the reason (the reason
/// is already mapped per style by the parsers).
fn assert_parity(style: &str, ns: &Calls, st: &Calls) {
    assert_eq!(ns.text, st.text, "{style}: stream / non-stream text differ");
    assert_eq!(
        ns.calls, st.calls,
        "{style}: stream / non-stream calls differ"
    );
    assert_eq!(
        ns.reason, st.reason,
        "{style}: stream / non-stream reason differ"
    );
    assert_eq!(
        ns.stop_sequence, st.stop_sequence,
        "{style}: stream / non-stream stop_sequence differ"
    );
}

fn assert_calls(c: &Calls, expected: &[(&str, Value)], style: &str) {
    let got: Vec<(String, Value)> = c
        .calls
        .iter()
        .map(|(n, i)| (n.clone(), i.clone()))
        .collect();
    let want: Vec<(String, Value)> = expected
        .iter()
        .map(|(n, i)| (n.to_string(), i.clone()))
        .collect();
    assert_eq!(got, want, "{style}: calls");
}

// ---------------------------------------------------------------------------
// rows
// ---------------------------------------------------------------------------

#[tokio::test]
async fn complete_call_is_well_formed_in_every_style() {
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: true,
    };
    let script = complete("get_weather");
    let city = json!({"city": "Tokyo"});

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert_eq!(ns.text, "Checking.", "anthropic text: {ns:?}");
    assert_calls(&ns, &[("get_weather", city.clone())], "anthropic");
    assert_eq!(ns.reason, "tool_use", "anthropic stop_reason: {ns:?}");
    assert_eq!(ns.stop_sequence, None, "anthropic stop_sequence: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert_eq!(ns.text, "Checking.", "openai content: {ns:?}");
    assert_calls(&ns, &[("get_weather", city.clone())], "openai");
    assert_eq!(ns.reason, "tool_calls", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert_eq!(ns.text, "Checking.", "ollama content: {ns:?}");
    assert_calls(&ns, &[("get_weather", city.clone())], "ollama");
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn two_calls_are_well_formed_and_ordered_in_every_style() {
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: true,
    };
    let script = two_calls();
    let city = json!({"city": "Tokyo"});
    let expected = [("get_weather", city.clone()), ("get_weather", city.clone())];

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert_eq!(ns.text, "Checking.", "anthropic text: {ns:?}");
    assert_calls(&ns, &expected, "anthropic");
    assert_eq!(ns.reason, "tool_use", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert_calls(&ns, &expected, "openai");
    assert_eq!(ns.reason, "tool_calls", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert_calls(&ns, &expected, "ollama");
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn truncation_mid_arguments_keeps_text_and_reports_the_cut_in_every_style() {
    let case = Case {
        max_tokens: 8,
        stop: &[],
        tools: true,
    };
    let script = complete("get_weather");

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert!(ns.calls.is_empty(), "anthropic invented a call: {ns:?}");
    assert!(
        ns.text.contains("<tool_call>") && ns.text.ends_with("<parameter="),
        "anthropic partial text: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "max_tokens", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert!(ns.calls.is_empty(), "openai invented a call: {ns:?}");
    assert_eq!(ns.reason, "length", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert!(ns.calls.is_empty(), "ollama invented a call: {ns:?}");
    assert_eq!(ns.reason, "length", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn stop_string_inside_arguments_keeps_text_and_reports_the_stop_in_every_style() {
    let case = Case {
        max_tokens: 64,
        stop: &["Tokyo"],
        tools: true,
    };
    let script = complete("get_weather");

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert!(ns.calls.is_empty(), "anthropic invented a call: {ns:?}");
    assert!(
        ns.text.contains("<tool_call>"),
        "anthropic partial text: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "stop_sequence", "anthropic stop_reason: {ns:?}");
    assert_eq!(
        ns.stop_sequence.as_deref(),
        Some("Tokyo"),
        "anthropic stop_sequence: {ns:?}"
    );

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert!(ns.calls.is_empty(), "openai invented a call: {ns:?}");
    assert_eq!(ns.reason, "stop", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert!(ns.calls.is_empty(), "ollama invented a call: {ns:?}");
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn invalid_json_arguments_degrade_to_text_in_every_style() {
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: true,
    };
    let (script, extra) = invalid_json();

    let (ns, st) = anth(case, script.clone(), &extra).await;
    assert_parity("anthropic", &ns, &st);
    assert!(
        ns.calls.is_empty(),
        "anthropic accepted invalid JSON: {ns:?}"
    );
    assert!(
        ns.text.contains(INVALID_JSON_INNER),
        "anthropic raw block missing: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "end_turn", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &extra).await;
    assert_parity("openai", &ns, &st);
    assert!(ns.calls.is_empty(), "openai accepted invalid JSON: {ns:?}");
    assert!(
        ns.text.contains(INVALID_JSON_INNER),
        "openai raw block missing: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "stop", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &extra).await;
    assert_parity("ollama", &ns, &st);
    assert!(ns.calls.is_empty(), "ollama accepted invalid JSON: {ns:?}");
    assert!(
        ns.text.contains(INVALID_JSON_INNER),
        "ollama raw block missing: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn unknown_tool_name_is_passed_through_in_every_style() {
    // `run_tool` is not in the offered tools. All styles pass the model output
    // through (name validation is the client's job) and stay well formed.
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: true,
    };
    let script = complete("run_tool");
    let city = json!({"city": "Tokyo"});

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert_calls(&ns, &[("run_tool", city.clone())], "anthropic");
    assert_eq!(ns.reason, "tool_use", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert_calls(&ns, &[("run_tool", city.clone())], "openai");
    assert_eq!(ns.reason, "tool_calls", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert_calls(&ns, &[("run_tool", city.clone())], "ollama");
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn tool_call_text_without_offered_tools_stays_text_in_every_style() {
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: false,
    };
    let script = complete("get_weather");

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert!(ns.calls.is_empty(), "anthropic extracted a call: {ns:?}");
    assert!(
        ns.text.contains("<tool_call>"),
        "anthropic dropped the raw block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "end_turn", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert!(ns.calls.is_empty(), "openai extracted a call: {ns:?}");
    assert!(
        ns.text.contains("<tool_call>"),
        "openai dropped the raw block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "stop", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert!(ns.calls.is_empty(), "ollama extracted a call: {ns:?}");
    assert!(
        ns.text.contains("<tool_call>"),
        "ollama dropped the raw block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn json_form_complete_call_is_well_formed_in_every_style() {
    // The documented JSON form (`{"name":..., "arguments":{...}}`) must be
    // extracted by the same shared parser in every style.
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: true,
    };
    let (script, extra) = valid_json();
    let city = json!({"city": "Tokyo"});

    let (ns, st) = anth(case, script.clone(), &extra).await;
    assert_parity("anthropic", &ns, &st);
    assert_eq!(ns.text, "Checking.", "anthropic text: {ns:?}");
    assert_calls(&ns, &[("get_weather", city.clone())], "anthropic");
    assert_eq!(ns.reason, "tool_use", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &extra).await;
    assert_parity("openai", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "openai");
    assert_eq!(ns.reason, "tool_calls", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &extra).await;
    assert_parity("ollama", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "ollama");
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn valid_then_malformed_block_keeps_the_call_and_the_text_in_every_style() {
    // First block is complete, the second has an empty function name: the
    // valid call survives and the malformed block stays as text.
    let case = Case {
        max_tokens: 64,
        stop: &[],
        tools: true,
    };
    let mut p = vec!["Checking."];
    p.extend(block_pieces("get_weather"));
    p.extend([
        "<tool_call>",
        "Ċ",
        "<function=",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
    ]);
    p.push("eos");
    let script = ids(&p);
    let city = json!({"city": "Tokyo"});

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "anthropic");
    assert!(
        ns.text.contains("<function=>"),
        "anthropic dropped the malformed block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "tool_use", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "openai");
    assert!(
        ns.text.contains("<function=>"),
        "openai dropped the malformed block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "tool_calls", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "ollama");
    assert!(
        ns.text.contains("<function=>"),
        "ollama dropped the malformed block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "stop", "ollama done_reason: {ns:?}");
}

#[tokio::test]
async fn complete_block_then_truncated_second_block_keeps_the_first_call_in_every_style() {
    // The first block closes, the second is cut by max_tokens: one call plus
    // the partial second block as text, and the reason is per style (the call
    // wins for Anthropic/OpenAI, Ollama reports the engine cut).
    let case = Case {
        max_tokens: 21,
        stop: &[],
        tools: true,
    };
    let mut p = vec!["Checking."];
    p.extend(block_pieces("get_weather"));
    p.extend(["<tool_call>", "Ċ", "<function="]);
    let script = ids(&p);
    let city = json!({"city": "Tokyo"});

    let (ns, st) = anth(case, script.clone(), &[]).await;
    assert_parity("anthropic", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "anthropic");
    assert!(
        ns.text.contains("<tool_call>") && ns.text.contains("<function="),
        "anthropic partial second block: {:?}",
        ns.text
    );
    assert_eq!(ns.reason, "tool_use", "anthropic stop_reason: {ns:?}");

    let (ns, st) = oa(case, script.clone(), &[]).await;
    assert_parity("openai", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "openai");
    assert_eq!(ns.reason, "tool_calls", "openai finish_reason: {ns:?}");

    let (ns, st) = ol(case, script, &[]).await;
    assert_parity("ollama", &ns, &st);
    assert_calls(&ns, &[("get_weather", city.clone())], "ollama");
    assert_eq!(ns.reason, "length", "ollama done_reason: {ns:?}");
}

// ---------------------------------------------------------------------------
// Styles without a tool formatter (legacy completions, Ollama generate): a
// tool-call-shaped model output must stay plain text, not become a broken call.
// ---------------------------------------------------------------------------

async fn legacy_completions(script: Vec<u32>) -> (String, String, String, String) {
    let app = script_app(script.clone(), &[]);
    let body = json!({
        "model": MODEL,
        "prompt": "hello",
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": false,
    });
    let (status, body) = post(&app, "/v1/completions", &body).await;
    assert_eq!(status, StatusCode::OK, "completions non-stream: {body}");
    let v: Value =
        serde_json::from_str(&body).unwrap_or_else(|e| panic!("body is not JSON ({e}): {body}"));
    let ch = &v["choices"][0];
    let ns_text = ch["text"].as_str().expect("text").to_string();
    let ns_finish = ch["finish_reason"]
        .as_str()
        .expect("finish_reason")
        .to_string();
    assert!(
        ch["message"].is_null(),
        "legacy completion grew a message: {ch}"
    );

    let app = script_app(script, &[]);
    let body = json!({
        "model": MODEL,
        "prompt": "hello",
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": true,
    });
    let (status, body) = post(&app, "/v1/completions", &body).await;
    assert_eq!(status, StatusCode::OK, "completions stream: {body}");
    let mut st_text = String::new();
    let mut st_finish = String::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            assert!(
                line.is_empty() || line.starts_with(':'),
                "SSE line: {line:?}"
            );
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let v: Value =
            serde_json::from_str(data).unwrap_or_else(|e| panic!("chunk not JSON ({e}): {data:?}"));
        assert_eq!(v["object"], "text_completion", "chunk object: {v}");
        let ch = &v["choices"][0];
        if let Some(t) = ch["text"].as_str() {
            st_text.push_str(t);
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            st_finish = f.to_string();
        }
    }
    (ns_text, ns_finish, st_text, st_finish)
}

async fn ollama_generate(script: Vec<u32>) -> (String, String, String, String) {
    let app = script_app(script.clone(), &[]);
    let body = json!({
        "model": MODEL,
        "prompt": "hello",
        "stream": false,
        "options": {"temperature": 0, "num_predict": 64},
    });
    let (status, body) = post(&app, "/api/generate", &body).await;
    assert_eq!(status, StatusCode::OK, "generate non-stream: {body}");
    let v: Value =
        serde_json::from_str(&body).unwrap_or_else(|e| panic!("body is not JSON ({e}): {body}"));
    let ns_text = v["response"].as_str().expect("response").to_string();
    let ns_reason = v["done_reason"].as_str().expect("done_reason").to_string();
    assert!(v["message"].is_null(), "generate grew a message: {v}");

    let app = script_app(script, &[]);
    let body = json!({
        "model": MODEL,
        "prompt": "hello",
        "stream": true,
        "options": {"temperature": 0, "num_predict": 64},
    });
    let (status, body) = post(&app, "/api/generate", &body).await;
    assert_eq!(status, StatusCode::OK, "generate stream: {body}");
    let mut st_text = String::new();
    let mut st_reason = String::new();
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("NDJSON not JSON ({e}): {line:?}"));
        if let Some(t) = v["response"].as_str() {
            st_text.push_str(t);
        }
        if v["done"] == true {
            st_reason = v["done_reason"].as_str().expect("done_reason").to_string();
        }
    }
    (ns_text, ns_reason, st_text, st_reason)
}

#[tokio::test]
async fn legacy_completions_keeps_tool_text_as_text() {
    let (ns_text, ns_finish, st_text, st_finish) =
        legacy_completions(complete("get_weather")).await;
    assert_eq!(ns_text, st_text, "text differs stream / non-stream");
    assert!(
        ns_text.contains("<tool_call>"),
        "legacy completions dropped the raw block: {ns_text:?}"
    );
    assert_eq!(ns_finish, "stop", "finish_reason: {ns_finish}");
    assert_eq!(st_finish, ns_finish, "finish differs stream / non-stream");
}

#[tokio::test]
async fn ollama_generate_keeps_tool_text_as_text() {
    let (ns_text, ns_reason, st_text, st_reason) = ollama_generate(complete("get_weather")).await;
    assert_eq!(ns_text, st_text, "text differs stream / non-stream");
    assert!(
        ns_text.contains("<tool_call>"),
        "ollama generate dropped the raw block: {ns_text:?}"
    );
    assert_eq!(ns_reason, "stop", "done_reason: {ns_reason}");
    assert_eq!(
        st_reason, ns_reason,
        "done_reason differs stream / non-stream"
    );
}
