//! Task 3919: 5 つのストリーミング経路の SSE / NDJSON フレーミング・順序・
//! Content-Type と「ストリーム連結本文 = 非ストリーム本文」のパリティを固定する。
//!
//! 対象 (すべて `stream: true`):
//! - OpenAI `/v1/chat/completions` (SSE, `object = chat.completion.chunk`)
//! - OpenAI `/v1/completions` (SSE, `object = text_completion`)
//! - Anthropic `/v1/messages` (SSE, `event:` + `data.type` の 1 対 1)
//! - Ollama `/api/chat` (NDJSON, `message.content`)
//! - Ollama `/api/generate` (NDJSON, `response`)
//!
//! 固定する契約:
//! 1. Content-Type: OpenAI/Anthropic は `text/event-stream`、
//!    Ollama は `application/x-ndjson`。
//! 2. SSE は `\n\n` 区切り (CR を含まない)、各 `data:` 行は単体で妥当な JSON。
//!    NDJSON は 1 行 1 JSON・空行なし・最終行も改行で終わる。
//! 3. OpenAI: `data: [DONE]` はちょうど 1 回で最終フレーム。全 chunk で
//!    `id` / `model` / `object` が一貫し、終端 chunk の `finish_reason` は非空。
//! 4. Anthropic: `message_start` -> `content_block_start` -> `content_block_delta`*
//!    -> `content_block_stop` -> `message_delta` -> `message_stop` の順で、
//!    `event:` 行と `data.type` が一致する。
//! 5. Ollama: 中間行はすべて `done: false`、`done: true` は最終行だけ。
//! 6. 各経路のストリーム本文連結が非ストリーム本文とバイト一致し、
//!    マルチバイト (日本語 / 4 バイト絵文字) が欠けない。
//!
//! 方式は既存テストと同じ (ScriptModel + tool トークナイザ + `tower::oneshot`)。
//! GPU 不要・決定論的で、ループバックや実モデルを使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";
const ANTHROPIC: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";
const OLLAMA_GEN: &str = "/api/generate";

/// TOOL_VOCAB に足すマルチバイト語彙 (id は 40 から順に割り当たる)。
const EXTRA_VOCAB: &[&str] = &["😀", "🎉", "日本語"];

/// 生成スクリプト。日本語 + 改行 (`Ċ`) + 4 バイト絵文字を含む。
const SCRIPT: &[&str] = &["天", "気", "Ċ", "天気", "日本語", "😀", "🎉", "eos"];

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// `tool_tokenizer_with(EXTRA_VOCAB)` が割り当てる id (40 から重複なしで連番)。
fn extra_id(piece: &str) -> u32 {
    let idx = EXTRA_VOCAB
        .iter()
        .position(|p| *p == piece)
        .unwrap_or_else(|| panic!("extra vocab missing: {piece}"));
    40 + idx as u32
}

fn id_of(piece: &str) -> u32 {
    if let Some((_, id)) = TOOL_VOCAB.iter().find(|(p, _)| *p == piece) {
        *id
    } else {
        extra_id(piece)
    }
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
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

/// ScriptModel は forward 回数で位置を進めるので、リクエストごとに新しい Engine を作る。
fn script_app() -> Router {
    let script: Vec<u32> = SCRIPT.iter().map(|p| id_of(p)).collect();
    let tok = tool_tokenizer_with(EXTRA_VOCAB).unwrap();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tok,
        MODEL,
        None,
    );
    app_from_engine(engine)
}

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes).expect("応答が妥当な UTF-8 でない")
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Resp {
        status,
        ctype,
        bytes,
    }
}

/// 経路ごとのリクエスト本文。
fn body_for(uri: &str, stream: bool) -> Value {
    match uri {
        OA_CHAT => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": stream,
        }),
        OA_CMPL => json!({
            "model": MODEL,
            "prompt": "t0",
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": stream,
        }),
        ANTHROPIC => json!({
            "model": MODEL,
            "max_tokens": 32,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "t0"}],
            "stream": stream,
        }),
        OLLAMA_CHAT => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "options": {"temperature": 0.0, "num_predict": 32},
            "stream": stream,
        }),
        OLLAMA_GEN => json!({
            "model": MODEL,
            "prompt": "t0",
            "options": {"temperature": 0.0, "num_predict": 32},
            "stream": stream,
        }),
        other => panic!("unknown uri: {other}"),
    }
}

/// 非ストリーム本文の抽出。
fn nonstream_text(uri: &str, v: &Value) -> String {
    let s = match uri {
        OA_CHAT => v["choices"][0]["message"]["content"].as_str(),
        OA_CMPL => v["choices"][0]["text"].as_str(),
        ANTHROPIC => {
            let blocks = v["content"]
                .as_array()
                .unwrap_or_else(|| panic!("{uri}: content が配列でない: {v}"));
            let joined: String = blocks
                .iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .collect();
            return joined;
        }
        OLLAMA_CHAT => v["message"]["content"].as_str(),
        OLLAMA_GEN => v["response"].as_str(),
        other => panic!("unknown uri: {other}"),
    };
    s.unwrap_or_else(|| panic!("{uri}: 本文が文字列でない: {v}"))
        .to_string()
}

/// マルチバイトが欠けずに復元されていること。
fn assert_multibyte(text: &str, what: &str) {
    for needle in ["天気", "日本語", "😀", "🎉"] {
        assert!(
            text.contains(needle),
            "{what}: マルチバイト {needle:?} が欠けている: {text:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// SSE パーサ (厳密)
// ---------------------------------------------------------------------------

/// OpenAI 形式の SSE を `data:` ペイロード列として返す。
///
/// - フレーム区切りは空行 (`\n\n`)。CR は許可しない。
/// - keep-alive コメント (`: ping`) はフレームではないので読み飛ばす。
/// - `event:` / `id:` / `retry:` 行は出してはいけない。
fn openai_frames(resp: &Resp, what: &str) -> Vec<String> {
    let text = resp.text();
    assert!(
        !text.contains('\r'),
        "{what}: SSE に CR が含まれる (フレーミング違反)"
    );
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() {
            continue;
        }
        if frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(lines.len(), 1, "{what}: data フレームが複数行: {frame:?}");
        let line = lines[0];
        for bad in ["event:", "id:", "retry:"] {
            assert!(
                !line.starts_with(bad),
                "{what}: OpenAI SSE に {bad} 行がある: {line:?}"
            );
        }
        let data = line
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data: で始まらない SSE 行: {line:?}"));
        assert!(!data.is_empty(), "{what}: 空の data 行");
        out.push(data.to_string());
    }
    out
}

/// `[DONE]` より前の chunk を JSON にした列と、`[DONE]` を検証する。
fn chunks_before_done(frames: &[String], what: &str) -> Vec<Value> {
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{what}: 最終フレームが [DONE] でない: {frames:?}"
    );
    assert_eq!(
        frames.iter().filter(|f| *f == "[DONE]").count(),
        1,
        "{what}: [DONE] がちょうど 1 回でない"
    );
    frames[..frames.len() - 1]
        .iter()
        .map(|f| {
            serde_json::from_str(f)
                .unwrap_or_else(|e| panic!("{what}: data が JSON でない ({e}): {f:?}"))
        })
        .collect()
}

/// Anthropic SSE を (event 名, data JSON) の列として返す。
fn anthropic_frames(resp: &Resp, what: &str) -> Vec<(String, Value)> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE に CR が含まれる");
    assert!(text.ends_with("\n\n"), "{what}: SSE が空行で終わっていない");
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() {
            continue;
        }
        if frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        if lines.len() == 1 && lines[0] == "data: ping" {
            continue;
        }
        assert_eq!(
            lines.len(),
            2,
            "{what}: Anthropic フレームが event+data の 2 行でない: {frame:?}"
        );
        let ty = lines[0]
            .strip_prefix("event: ")
            .unwrap_or_else(|| panic!("{what}: event 行でない: {frame:?}"))
            .to_string();
        let data_line = lines[1]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data 行でない: {frame:?}"));
        let data: Value = serde_json::from_str(data_line)
            .unwrap_or_else(|e| panic!("{what}: data が JSON でない ({e}): {frame:?}"));
        assert_eq!(
            data["type"].as_str(),
            Some(ty.as_str()),
            "{what}: event 行と data.type が不一致: {frame:?}"
        );
        out.push((ty, data));
    }
    out
}

/// NDJSON を行ごとに厳密に検査して返す。
fn ndjson_lines(resp: &Resp, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: NDJSON に CR が含まれる");
    assert!(
        text.ends_with('\n'),
        "{what}: NDJSON が改行で終わっていない"
    );
    assert!(!text.ends_with("\n\n"), "{what}: 末尾に空行がある");
    assert_eq!(
        text.matches('\n').count(),
        text.lines().count(),
        "{what}: 空行が混ざっている: {text:?}"
    );
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            assert!(!line.is_empty(), "{what}: 空の NDJSON 行 (index {i})");
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("{what}: NDJSON 行 {i} が JSON でない ({e}): {line:?}"))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. OpenAI /v1/chat/completions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_stream_framing_and_parity() {
    let app = script_app();
    let r = post(&app, OA_CHAT, &body_for(OA_CHAT, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "Content-Type が SSE でない: {}",
        r.ctype
    );

    let frames = openai_frames(&r, OA_CHAT);
    let chunks = chunks_before_done(&frames, OA_CHAT);
    assert!(!chunks.is_empty(), "{OA_CHAT}: chunk が無い");

    let first = &chunks[0];
    let mut joined = String::new();
    for c in &chunks {
        assert_eq!(
            c["object"], "chat.completion.chunk",
            "{OA_CHAT}: object: {c}"
        );
        assert_eq!(c["id"], first["id"], "{OA_CHAT}: id が揺れている: {c}");
        assert_eq!(c["model"], MODEL, "{OA_CHAT}: model: {c}");
        assert!(
            !c["id"].as_str().unwrap_or("").is_empty(),
            "{OA_CHAT}: 空 id"
        );
        if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
            joined.push_str(t);
        }
    }

    // 終端 chunk の finish_reason は非空。
    let last = chunks.last().unwrap();
    let reason = last["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("{OA_CHAT}: 終端 finish_reason が文字列でない: {last}"));
    assert!(
        !reason.is_empty(),
        "{OA_CHAT}: 終端 finish_reason が空: {last}"
    );

    let ns_app = script_app();
    let ns = post(&ns_app, OA_CHAT, &body_for(OA_CHAT, false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    let ns_v: Value = serde_json::from_slice(&ns.bytes).unwrap();
    let ns_text = nonstream_text(OA_CHAT, &ns_v);
    assert_multibyte(&ns_text, OA_CHAT);
    assert_eq!(
        joined.as_bytes(),
        ns_text.as_bytes(),
        "{OA_CHAT}: ストリーム連結が非ストリームと違う: {joined:?} / {ns_text:?}"
    );
}

// ---------------------------------------------------------------------------
// 2. OpenAI /v1/completions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_completions_stream_framing_and_parity() {
    let app = script_app();
    let r = post(&app, OA_CMPL, &body_for(OA_CMPL, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "Content-Type が SSE でない: {}",
        r.ctype
    );

    let frames = openai_frames(&r, OA_CMPL);
    let chunks = chunks_before_done(&frames, OA_CMPL);
    assert!(!chunks.is_empty(), "{OA_CMPL}: chunk が無い");

    let first = &chunks[0];
    let mut joined = String::new();
    for c in &chunks {
        assert_eq!(c["object"], "text_completion", "{OA_CMPL}: object: {c}");
        assert_eq!(c["id"], first["id"], "{OA_CMPL}: id が揺れている: {c}");
        assert_eq!(c["model"], MODEL, "{OA_CMPL}: model: {c}");
        joined.push_str(
            c["choices"][0]["text"]
                .as_str()
                .unwrap_or_else(|| panic!("{OA_CMPL}: choices[0].text が文字列でない: {c}")),
        );
    }

    let last = chunks.last().unwrap();
    let reason = last["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("{OA_CMPL}: 終端 finish_reason が文字列でない: {last}"));
    assert!(
        !reason.is_empty(),
        "{OA_CMPL}: 終端 finish_reason が空: {last}"
    );

    let ns_app = script_app();
    let ns = post(&ns_app, OA_CMPL, &body_for(OA_CMPL, false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    let ns_v: Value = serde_json::from_slice(&ns.bytes).unwrap();
    let ns_text = nonstream_text(OA_CMPL, &ns_v);
    assert_multibyte(&ns_text, OA_CMPL);
    assert_eq!(
        joined.as_bytes(),
        ns_text.as_bytes(),
        "{OA_CMPL}: ストリーム連結が非ストリームと違う: {joined:?} / {ns_text:?}"
    );
}

// ---------------------------------------------------------------------------
// 3. Anthropic /v1/messages
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_stream_sequence_and_parity() {
    let app = script_app();
    let r = post(&app, ANTHROPIC, &body_for(ANTHROPIC, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "Content-Type が SSE でない: {}",
        r.ctype
    );

    let frames = anthropic_frames(&r, ANTHROPIC);
    // ping は順序契約の対象外。
    let body: Vec<&(String, Value)> = frames.iter().filter(|(t, _)| t != "ping").collect();
    let types: Vec<&str> = body.iter().map(|(t, _)| t.as_str()).collect();

    assert_eq!(
        types.first(),
        Some(&"message_start"),
        "{ANTHROPIC}: 先頭: {types:?}"
    );
    assert_eq!(
        types.last(),
        Some(&"message_stop"),
        "{ANTHROPIC}: 末尾: {types:?}"
    );
    assert!(
        types.contains(&"content_block_start"),
        "{ANTHROPIC}: content_block_start が無い: {types:?}"
    );
    assert!(
        types.contains(&"content_block_stop"),
        "{ANTHROPIC}: content_block_stop が無い: {types:?}"
    );
    assert!(
        types.contains(&"message_delta"),
        "{ANTHROPIC}: message_delta が無い: {types:?}"
    );

    // message_start -> content_block_start -> delta* -> stop -> message_delta -> message_stop
    let start = types
        .iter()
        .position(|t| *t == "content_block_start")
        .unwrap();
    let stop = types
        .iter()
        .rposition(|t| *t == "content_block_stop")
        .unwrap();
    let mdelta = types.iter().position(|t| *t == "message_delta").unwrap();
    let mstop = types.iter().position(|t| *t == "message_stop").unwrap();
    assert!(
        start < stop,
        "{ANTHROPIC}: block start が stop より後: {types:?}"
    );
    assert!(
        stop < mdelta,
        "{ANTHROPIC}: content_block_stop が message_delta より後: {types:?}"
    );
    assert!(
        mdelta < mstop,
        "{ANTHROPIC}: message_delta が message_stop より後: {types:?}"
    );
    for t in &types[start + 1..stop] {
        assert_eq!(
            *t, "content_block_delta",
            "{ANTHROPIC}: block 内の順序: {types:?}"
        );
    }
    assert_eq!(
        types.iter().filter(|t| **t == "message_start").count(),
        1,
        "{ANTHROPIC}: message_start は 1 回: {types:?}"
    );
    assert_eq!(
        types.iter().filter(|t| **t == "message_stop").count(),
        1,
        "{ANTHROPIC}: message_stop は 1 回: {types:?}"
    );

    // ストリーム本文 (text_delta 連結)。
    let mut joined = String::new();
    for (ty, ev) in &body {
        if *ty == "content_block_delta" {
            if ev["delta"]["type"] == "text_delta" {
                joined.push_str(
                    ev["delta"]["text"]
                        .as_str()
                        .unwrap_or_else(|| panic!("{ANTHROPIC}: text_delta に text が無い: {ev}")),
                );
            }
        }
    }

    let ns_app = script_app();
    let ns = post(&ns_app, ANTHROPIC, &body_for(ANTHROPIC, false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    let ns_v: Value = serde_json::from_slice(&ns.bytes).unwrap();
    let ns_text = nonstream_text(ANTHROPIC, &ns_v);
    assert_multibyte(&ns_text, ANTHROPIC);
    assert_eq!(
        joined.as_bytes(),
        ns_text.as_bytes(),
        "{ANTHROPIC}: ストリーム連結が非ストリームと違う: {joined:?} / {ns_text:?}"
    );
}

// ---------------------------------------------------------------------------
// 4. Ollama /api/chat
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_chat_ndjson_framing_and_parity() {
    let app = script_app();
    let r = post(&app, OLLAMA_CHAT, &body_for(OLLAMA_CHAT, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("application/x-ndjson"),
        "Content-Type が NDJSON でない: {}",
        r.ctype
    );

    let lines = ndjson_lines(&r, OLLAMA_CHAT);
    assert!(!lines.is_empty(), "{OLLAMA_CHAT}: 行が無い");
    let (last, head) = lines.split_last().unwrap();
    assert_eq!(last["done"], json!(true), "{OLLAMA_CHAT}: 最終行: {last}");
    assert_eq!(
        lines.iter().filter(|l| l["done"] == json!(true)).count(),
        1,
        "{OLLAMA_CHAT}: done:true は最終行だけ: {lines:?}"
    );
    let mut joined = String::new();
    for l in head {
        assert_eq!(l["done"], json!(false), "{OLLAMA_CHAT}: 中間行: {l}");
        joined.push_str(
            l["message"]["content"]
                .as_str()
                .unwrap_or_else(|| panic!("{OLLAMA_CHAT}: message.content が文字列でない: {l}")),
        );
    }
    // 最終行の本文は空。
    assert_eq!(
        last["message"]["content"].as_str(),
        Some(""),
        "{OLLAMA_CHAT}: 最終行に本文が残っている: {last}"
    );

    let ns_app = script_app();
    let ns = post(&ns_app, OLLAMA_CHAT, &body_for(OLLAMA_CHAT, false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    let ns_v: Value = serde_json::from_slice(&ns.bytes).unwrap();
    let ns_text = nonstream_text(OLLAMA_CHAT, &ns_v);
    assert_multibyte(&ns_text, OLLAMA_CHAT);
    assert_eq!(
        joined.as_bytes(),
        ns_text.as_bytes(),
        "{OLLAMA_CHAT}: ストリーム連結が非ストリームと違う: {joined:?} / {ns_text:?}"
    );
}

// ---------------------------------------------------------------------------
// 5. Ollama /api/generate
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_generate_ndjson_framing_and_parity() {
    let app = script_app();
    let r = post(&app, OLLAMA_GEN, &body_for(OLLAMA_GEN, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("application/x-ndjson"),
        "Content-Type が NDJSON でない: {}",
        r.ctype
    );

    let lines = ndjson_lines(&r, OLLAMA_GEN);
    assert!(!lines.is_empty(), "{OLLAMA_GEN}: 行が無い");
    let (last, head) = lines.split_last().unwrap();
    assert_eq!(last["done"], json!(true), "{OLLAMA_GEN}: 最終行: {last}");
    assert_eq!(
        lines.iter().filter(|l| l["done"] == json!(true)).count(),
        1,
        "{OLLAMA_GEN}: done:true は最終行だけ: {lines:?}"
    );
    let mut joined = String::new();
    for l in head {
        assert_eq!(l["done"], json!(false), "{OLLAMA_GEN}: 中間行: {l}");
        joined.push_str(
            l["response"]
                .as_str()
                .unwrap_or_else(|| panic!("{OLLAMA_GEN}: response が文字列でない: {l}")),
        );
    }
    assert_eq!(
        last["response"].as_str(),
        Some(""),
        "{OLLAMA_GEN}: 最終行に本文が残っている: {last}"
    );

    let ns_app = script_app();
    let ns = post(&ns_app, OLLAMA_GEN, &body_for(OLLAMA_GEN, false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    let ns_v: Value = serde_json::from_slice(&ns.bytes).unwrap();
    let ns_text = nonstream_text(OLLAMA_GEN, &ns_v);
    assert_multibyte(&ns_text, OLLAMA_GEN);
    assert_eq!(
        joined.as_bytes(),
        ns_text.as_bytes(),
        "{OLLAMA_GEN}: ストリーム連結が非ストリームと違う: {joined:?} / {ns_text:?}"
    );
}

// ---------------------------------------------------------------------------
// 6. 全経路の連結本文が一致する (同一スクリプト・greedy)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn all_routes_stream_text_parity() {
    async fn stream_text(uri: &str) -> String {
        let app = script_app();
        let r = post(&app, uri, &body_for(uri, true)).await;
        assert_eq!(r.status, StatusCode::OK, "[{uri}] {}", r.text());
        match uri {
            OA_CHAT => {
                let chunks = chunks_before_done(&openai_frames(&r, uri), uri);
                chunks
                    .iter()
                    .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
                    .collect()
            }
            OA_CMPL => {
                let chunks = chunks_before_done(&openai_frames(&r, uri), uri);
                chunks
                    .iter()
                    .filter_map(|c| c["choices"][0]["text"].as_str())
                    .collect()
            }
            ANTHROPIC => {
                let frames = anthropic_frames(&r, uri);
                frames
                    .iter()
                    .filter(|(t, ev)| {
                        t == "content_block_delta" && ev["delta"]["type"] == "text_delta"
                    })
                    .filter_map(|(_, ev)| ev["delta"]["text"].as_str())
                    .collect()
            }
            OLLAMA_CHAT => {
                let lines = ndjson_lines(&r, uri);
                let (_, head) = lines.split_last().unwrap();
                head.iter()
                    .filter_map(|l| l["message"]["content"].as_str())
                    .collect()
            }
            OLLAMA_GEN => {
                let lines = ndjson_lines(&r, uri);
                let (_, head) = lines.split_last().unwrap();
                head.iter().filter_map(|l| l["response"].as_str()).collect()
            }
            other => panic!("unknown uri: {other}"),
        }
    }

    let reference = stream_text(OA_CHAT).await;
    assert_multibyte(&reference, "all-routes reference");
    for uri in [OA_CMPL, ANTHROPIC, OLLAMA_CHAT, OLLAMA_GEN] {
        let got = stream_text(uri).await;
        assert_eq!(
            got.as_bytes(),
            reference.as_bytes(),
            "[{uri}] 連結本文が {OA_CHAT} と違う: {got:?} / {reference:?}"
        );
    }
}
