//! task 4099: HTTP ストリーミングの SSE / NDJSON フレーミング契約。
//!
//! 対象 (すべて `stream: true`):
//! - OpenAI `/v1/chat/completions` (SSE, `object = chat.completion.chunk`)
//! - OpenAI `/v1/completions` (SSE, `object = text_completion`)
//! - Anthropic `/v1/messages` (SSE, `event:` 行 + `data.type` の 1 対 1)
//! - Ollama `/api/chat` (NDJSON, `message.content`)
//! - Ollama `/api/generate` (NDJSON, `response`)
//!
//! 固定する契約:
//! 1. OpenAI SSE: `[DONE]` より前の全 `data:` 行が単体で妥当な JSON で、
//!    `object` / `id` / `model` / `choices[0].delta` が揃う。最終 chunk は
//!    非 null の `finish_reason` を持ち、その直後の `data: [DONE]` が最終フレーム。
//! 2. Anthropic SSE: `message_start` -> `content_block_start` ->
//!    `content_block_delta`* -> `content_block_stop` -> `message_delta` ->
//!    `message_stop` の順序で、全 payload が JSON。`event:` 行と `data.type` は一致。
//! 3. Ollama NDJSON: 1 行 1 JSON・改行終端。中間行は `done: false`、最終行だけ
//!    `done: true` で timing / count フィールドが非負整数。
//! 4. 特殊文字 (`\n` / `\r\n` / `data: [DONE]` / 引用符 / バックスラッシュ /
//!    マルチバイト UTF-8・CJK・絵文字) を含むトークンでもフレーミングは壊れず、
//!    連結本文が期待値と一致する。
//! 5. 生成途中で応答ボディを drop しても panic せず、スロット / キュー会計が
//!    解放され、後続リクエストが正常に完了する。
//!
//! GPU・実モデル・外部ネットワーク不要 (ScriptModel / ダミーモデル + tower oneshot)。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_tokenizer, tool_tokenizer_with, ScriptModel, DUMMY_VOCAB, TOOL_VOCAB,
};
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

/// 特殊文字テスト用の追加語彙 (id は 40 から連番)。
const SPECIAL_EXTRA: &[&str] = &[
    "line1",
    "line2",
    "čĊ",
    "\"",
    "\\",
    "data: [DONE]",
    "😀",
    "日本語",
];

/// 特殊文字スクリプト。`čĊ` は byte-level で `\r\n`、`Ċ` は `\n` に復号される。
const SPECIAL_SCRIPT: &[&str] = &[
    "line1",
    "Ċ",
    "line2",
    "čĊ",
    "\"",
    "\\",
    "data: [DONE]",
    "日本語",
    "😀",
    "eos",
];

/// 上記スクリプトの復号結果。
const SPECIAL_EXPECTED: &str = "line1\nline2\r\n\"\\data: [DONE]日本語😀";

fn id_of(piece: &str) -> u32 {
    if let Some((_, id)) = TOOL_VOCAB.iter().find(|(p, _)| *p == piece) {
        return *id;
    }
    SPECIAL_EXTRA
        .iter()
        .position(|p| *p == piece)
        .map(|i| 40 + i as u32)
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
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

/// ScriptModel は forward 回数で位置を進めるので、リクエストごとに新しい Engine を作る。
fn script_app(pieces: &[&str]) -> Router {
    let mut pieces: Vec<&str> = pieces.to_vec();
    if pieces.last().copied() != Some("eos") {
        pieces.push("eos");
    }
    let script: Vec<u32> = pieces.iter().map(|p| id_of(p)).collect();
    let tok = tool_tokenizer_with(SPECIAL_EXTRA).unwrap();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, id_of("t0"))),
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

// ---------------------------------------------------------------------------
// パーサ (厳密)
// ---------------------------------------------------------------------------

/// OpenAI 形式の SSE を `data:` ペイロード列として返す。
/// フレーム区切りは空行のみ。コメント行 (`: ping`) はフレームではない。
fn openai_frames(resp: &Resp, what: &str) -> Vec<String> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE に CR が含まれる");
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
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

/// `[DONE]` がちょうど 1 回・最終フレームであることを検証し、それ以前の JSON を返す。
fn chunks_before_done(frames: &[String], what: &str) -> Vec<Value> {
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{what}: 最終フレームが [DONE] でない: {frames:?}"
    );
    assert_eq!(
        frames.iter().filter(|f| *f == "[DONE]").count(),
        1,
        "{what}: [DONE] がちょうど 1 回でない: {frames:?}"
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
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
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

fn as_u64(v: &Value, field: &str, what: &str) -> u64 {
    v[field]
        .as_u64()
        .unwrap_or_else(|| panic!("{what}: {field} が非負整数でない: {v}"))
}

// ---------------------------------------------------------------------------
// 1. OpenAI chat SSE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_sse_framing_contract() {
    let app = script_app(&["天", "気"]);
    let r = post(&app, OA_CHAT, &body_for(OA_CHAT, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "Content-Type が SSE でない: {}",
        r.ctype
    );

    let frames = openai_frames(&r, OA_CHAT);
    let chunks = chunks_before_done(&frames, OA_CHAT);
    assert!(
        chunks.len() >= 3,
        "{OA_CHAT}: chunk が少なすぎる: {chunks:?}"
    );

    let first = &chunks[0];
    let id = first["id"].as_str().unwrap_or("");
    assert!(!id.is_empty(), "{OA_CHAT}: id が空: {first}");
    assert_eq!(
        first["choices"][0]["delta"]["role"], "assistant",
        "{OA_CHAT}: 先頭 chunk に role が無い: {first}"
    );

    let mut joined = String::new();
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(
            c["object"], "chat.completion.chunk",
            "{OA_CHAT}: object が違う (chunk {i}): {c}"
        );
        assert_eq!(c["id"], id, "{OA_CHAT}: id が揺れている (chunk {i}): {c}");
        assert_eq!(
            c["model"], MODEL,
            "{OA_CHAT}: model が違う (chunk {i}): {c}"
        );
        let choices = c["choices"]
            .as_array()
            .unwrap_or_else(|| panic!("{OA_CHAT}: choices が配列でない: {c}"));
        assert_eq!(choices.len(), 1, "{OA_CHAT}: choices 長が 1 でない: {c}");
        let delta = &choices[0]["delta"];
        assert!(
            delta.is_object(),
            "{OA_CHAT}: choices[0].delta が無い (chunk {i}): {c}"
        );
        let last = i + 1 == chunks.len();
        if last {
            assert_eq!(
                delta.as_object().map(|o| o.len()),
                Some(0),
                "{OA_CHAT}: 最終 chunk の delta が空でない: {c}"
            );
            assert!(
                choices[0]["finish_reason"].is_string(),
                "{OA_CHAT}: 最終 chunk の finish_reason が非 null でない: {c}"
            );
        } else {
            assert!(
                choices[0]["finish_reason"].is_null(),
                "{OA_CHAT}: 中間 chunk の finish_reason が null でない: {c}"
            );
            if let Some(t) = delta["content"].as_str() {
                joined.push_str(t);
            }
        }
    }
    assert_eq!(joined, "天気", "{OA_CHAT}: 連結本文が一致しない");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "stop",
        "{OA_CHAT}: 終端 finish_reason が stop でない"
    );
}

#[tokio::test]
async fn openai_chat_usage_chunk_contract() {
    let app = script_app(&["天", "気"]);
    let mut body = body_for(OA_CHAT, true);
    body["stream_options"] = json!({"include_usage": true});
    let r = post(&app, OA_CHAT, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let usage_at = chunks
        .iter()
        .position(|c| c["choices"].as_array().is_some_and(|a| a.is_empty()))
        .unwrap_or_else(|| panic!("{OA_CHAT}: usage chunk (choices = []) が無い"));
    assert_eq!(
        chunks
            .iter()
            .filter(|c| c["choices"].as_array().is_some_and(|a| a.is_empty()))
            .count(),
        1,
        "{OA_CHAT}: usage chunk が複数ある"
    );
    let usage = &chunks[usage_at]["usage"];
    let prompt = as_u64(usage, "prompt_tokens", OA_CHAT);
    let completion = as_u64(usage, "completion_tokens", OA_CHAT);
    let total = as_u64(usage, "total_tokens", OA_CHAT);
    assert_eq!(
        total,
        prompt + completion,
        "{OA_CHAT}: total_tokens が合計でない"
    );
    assert!(
        usage_at + 1 == chunks.len(),
        "{OA_CHAT}: usage chunk が最終 chunk でない"
    );
    for (i, c) in chunks.iter().enumerate() {
        if i != usage_at {
            assert!(
                c["usage"].is_null(),
                "{OA_CHAT}: 中間 chunk の usage が null でない: {c}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. OpenAI completions SSE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_completions_sse_framing_contract() {
    let app = script_app(&["天", "気"]);
    let r = post(&app, OA_CMPL, &body_for(OA_CMPL, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "Content-Type が SSE でない: {}",
        r.ctype
    );

    let chunks = chunks_before_done(&openai_frames(&r, OA_CMPL), OA_CMPL);
    assert!(
        chunks.len() >= 3,
        "{OA_CMPL}: chunk が少なすぎる: {chunks:?}"
    );
    let id = chunks[0]["id"].as_str().unwrap_or("").to_string();
    assert!(!id.is_empty(), "{OA_CMPL}: id が空");

    let mut joined = String::new();
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "text_completion", "{OA_CMPL}: object: {c}");
        assert_eq!(c["id"], id, "{OA_CMPL}: id が揺れている: {c}");
        assert_eq!(c["model"], MODEL, "{OA_CMPL}: model: {c}");
        let choice = &c["choices"][0];
        assert!(
            choice["text"].is_string(),
            "{OA_CMPL}: choices[0].text が無い: {c}"
        );
        let last = i + 1 == chunks.len();
        if last {
            assert_eq!(
                choice["text"], "",
                "{OA_CMPL}: 最終 chunk に本文がある: {c}"
            );
            assert!(
                choice["finish_reason"].is_string(),
                "{OA_CMPL}: finish_reason が無い: {c}"
            );
        } else {
            assert!(
                choice["finish_reason"].is_null(),
                "{OA_CMPL}: 中間 finish_reason: {c}"
            );
            joined.push_str(choice["text"].as_str().unwrap());
        }
    }
    assert_eq!(joined, "天気", "{OA_CMPL}: 連結本文が一致しない");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );
}

// ---------------------------------------------------------------------------
// 3. Anthropic SSE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_sse_event_sequence_contract() {
    let app = script_app(&["天", "気"]);
    let r = post(&app, ANTHROPIC, &body_for(ANTHROPIC, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "Content-Type が SSE でない: {}",
        r.ctype
    );

    let frames = anthropic_frames(&r, ANTHROPIC);
    // 枠組みの ping は順序検査から除く (payload は上で JSON 検査済み)。
    let seq: Vec<&str> = frames
        .iter()
        .map(|(t, _)| t.as_str())
        .filter(|t| *t != "ping")
        .collect();

    assert_eq!(
        seq.first(),
        Some(&"message_start"),
        "先頭が message_start でない: {seq:?}"
    );
    assert_eq!(
        seq.last(),
        Some(&"message_stop"),
        "末尾が message_stop でない: {seq:?}"
    );
    let first_delta = seq
        .iter()
        .position(|t| *t == "content_block_delta")
        .unwrap_or_else(|| panic!("content_block_delta が無い: {seq:?}"));
    let stop = seq
        .iter()
        .position(|t| *t == "content_block_stop")
        .unwrap_or_else(|| panic!("content_block_stop が無い: {seq:?}"));
    let msg_delta = seq
        .iter()
        .position(|t| *t == "message_delta")
        .unwrap_or_else(|| panic!("message_delta が無い: {seq:?}"));
    assert_eq!(
        seq[1], "content_block_start",
        "2 番目が content_block_start でない: {seq:?}"
    );
    assert!(
        first_delta > 1,
        "delta が content_block_start より前: {seq:?}"
    );
    assert!(first_delta < stop, "delta が stop より後: {seq:?}");
    assert_eq!(
        seq[stop + 1],
        "message_delta",
        "stop の次が message_delta でない: {seq:?}"
    );
    assert_eq!(
        msg_delta + 1,
        seq.len() - 1,
        "message_delta の次が message_stop でない: {seq:?}"
    );
    assert!(
        seq[first_delta..stop]
            .iter()
            .all(|t| *t == "content_block_delta"),
        "content_block_delta の区間に別イベントが混ざる: {seq:?}"
    );

    let start = &frames.iter().find(|(t, _)| t == "message_start").unwrap().1;
    assert!(
        start["message"]["id"]
            .as_str()
            .is_some_and(|s| s.starts_with("msg_")),
        "message_start.message.id が msg_ で始まらない: {start}"
    );
    assert_eq!(start["message"]["model"], MODEL);
    as_u64(&start["message"]["usage"], "input_tokens", ANTHROPIC);

    let mut text = String::new();
    for (ty, data) in &frames {
        match ty.as_str() {
            "content_block_start" => {
                assert_eq!(data["index"], 0, "content_block_start.index: {data}");
                assert_eq!(data["content_block"]["type"], "text");
            }
            "content_block_delta" => {
                assert_eq!(data["index"], 0, "content_block_delta.index: {data}");
                assert_eq!(data["delta"]["type"], "text_delta");
                text.push_str(
                    data["delta"]["text"]
                        .as_str()
                        .unwrap_or_else(|| panic!("text_delta.text が文字列でない: {data}")),
                );
            }
            "content_block_stop" => {
                assert_eq!(data["index"], 0, "content_block_stop.index: {data}")
            }
            "message_delta" => {
                assert!(
                    data["delta"]["stop_reason"].is_string(),
                    "message_delta.stop_reason: {data}"
                );
                as_u64(&data["usage"], "output_tokens", ANTHROPIC);
            }
            _ => {}
        }
    }
    assert_eq!(text, "天気", "{ANTHROPIC}: text_delta 連結が一致しない");
}

// ---------------------------------------------------------------------------
// 4. Ollama NDJSON
// ---------------------------------------------------------------------------

async fn ollama_contract(uri: &str, content_of: impl Fn(&Value) -> Option<String>) {
    let app = script_app(&["天", "気"]);
    let r = post(&app, uri, &body_for(uri, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("application/x-ndjson"),
        "{uri}: Content-Type が NDJSON でない: {}",
        r.ctype
    );

    let lines = ndjson_lines(&r, uri);
    assert!(lines.len() >= 2, "{uri}: 行が少なすぎる: {lines:?}");
    let last = lines.len() - 1;
    let mut text = String::new();
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(
            line["model"], MODEL,
            "{uri}: model が違う (line {i}): {line}"
        );
        if i == last {
            assert_eq!(
                line["done"], true,
                "{uri}: 最終行が done: true でない: {line}"
            );
            for field in [
                "total_duration",
                "load_duration",
                "prompt_eval_count",
                "prompt_eval_duration",
                "eval_count",
                "eval_duration",
            ] {
                as_u64(line, field, uri);
            }
            assert!(
                line["done_reason"].is_string(),
                "{uri}: 最終行の done_reason が文字列でない: {line}"
            );
        } else {
            assert_eq!(
                line["done"], false,
                "{uri}: 中間行が done: false でない: {line}"
            );
            let piece = content_of(line)
                .unwrap_or_else(|| panic!("{uri}: 中間行に本文が無い (line {i}): {line}"));
            text.push_str(&piece);
        }
    }
    assert_eq!(text, "天気", "{uri}: 連結本文が一致しない");
}

#[tokio::test]
async fn ollama_chat_ndjson_framing_contract() {
    ollama_contract(OLLAMA_CHAT, |v| {
        v["message"]["content"].as_str().map(str::to_string)
    })
    .await;
}

#[tokio::test]
async fn ollama_generate_ndjson_framing_contract() {
    ollama_contract(OLLAMA_GEN, |v| v["response"].as_str().map(str::to_string)).await;
}

// ---------------------------------------------------------------------------
// 5. 特殊文字
// ---------------------------------------------------------------------------

/// 5 経路すべてで特殊文字トークンがフレーミングを壊さず、連結本文が一致する。
#[tokio::test]
async fn special_characters_never_break_framing() {
    // OpenAI chat
    let app = script_app(SPECIAL_SCRIPT);
    let r = post(&app, OA_CHAT, &body_for(OA_CHAT, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let joined: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        joined, SPECIAL_EXPECTED,
        "{OA_CHAT}: 特殊文字の復号が一致しない"
    );

    // OpenAI completions
    let app = script_app(SPECIAL_SCRIPT);
    let r = post(&app, OA_CMPL, &body_for(OA_CMPL, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let chunks = chunks_before_done(&openai_frames(&r, OA_CMPL), OA_CMPL);
    let joined: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(
        joined, SPECIAL_EXPECTED,
        "{OA_CMPL}: 特殊文字の復号が一致しない"
    );

    // Anthropic
    let app = script_app(SPECIAL_SCRIPT);
    let r = post(&app, ANTHROPIC, &body_for(ANTHROPIC, true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, ANTHROPIC);
    let joined: String = frames
        .iter()
        .filter(|(t, _)| t == "content_block_delta")
        .filter_map(|(_, d)| d["delta"]["text"].as_str())
        .collect();
    assert_eq!(
        joined, SPECIAL_EXPECTED,
        "{ANTHROPIC}: 特殊文字の復号が一致しない"
    );

    // Ollama chat / generate
    for (uri, content_of) in [
        (
            OLLAMA_CHAT,
            (|v: &Value| v["message"]["content"].as_str().map(str::to_string))
                as fn(&Value) -> Option<String>,
        ),
        (OLLAMA_GEN, |v: &Value| {
            v["response"].as_str().map(str::to_string)
        }),
    ] {
        let app = script_app(SPECIAL_SCRIPT);
        let r = post(&app, uri, &body_for(uri, true)).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.text());
        let lines = ndjson_lines(&r, uri);
        let joined: String = lines
            .iter()
            .take(lines.len() - 1)
            .filter_map(&content_of)
            .collect();
        assert_eq!(
            joined, SPECIAL_EXPECTED,
            "{uri}: 特殊文字の復号が一致しない"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 早期クライアント切断
// ---------------------------------------------------------------------------

/// EOS を出さず forward ごとに sleep するモデル (生成を途中で止めるため)。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

fn slow_state(delay_ms: u64) -> Arc<AppState> {
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(delay_ms),
        ctx: 256,
    });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn slot_busy(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

fn slot_reserved(state: &AppState) -> usize {
    state.engine.lock().unwrap().slot_reserved_total()
}

async fn wait_clean(state: &AppState, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let clean = state.scheduler.in_flight() == 0
            && state.scheduler.pending() == 0
            && slot_busy(state) == 0
            && slot_reserved(state) == 0;
        if clean {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{what}: 10 秒以内に idle へ戻らない"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn early_client_disconnect_cleans_up_without_panic() {
    let state = slow_state(10);
    let app = denno_server::router(state.clone());

    // 長い生成 (256 token x 10ms) を開始し、最初のフレームを読んだ直後に drop。
    let mut body = body_for(ANTHROPIC, true);
    body["max_tokens"] = json!(256);
    let req = Request::builder()
        .method("POST")
        .uri(ANTHROPIC)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let mut stream_body = resp.into_body();
    let frame = tokio::time::timeout(Duration::from_secs(5), stream_body.frame())
        .await
        .expect("最初のフレームが 5 秒以内に届かない")
        .expect("応答ボディが空")
        .expect("応答ボディの読み取りに失敗");
    let first = frame.into_data().expect("最初のフレームが data でない");
    assert!(!first.is_empty(), "最初のフレームが空");
    drop(stream_body);

    wait_clean(&state, "disconnect").await;

    let stats = state.scheduler.stats();
    assert!(
        stats.aborted_disconnected >= 1,
        "切断が aborted_disconnected に数えられていない: {stats:?}"
    );

    // 後続の非ストリームリクエストが正常に完了する (ワーカーが詰まらない)。
    let mut follow = body_for(ANTHROPIC, false);
    follow["max_tokens"] = json!(4);
    let r = post(&app, ANTHROPIC, &follow).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "後続リクエストが失敗: {}",
        r.text()
    );
    let v: Value = serde_json::from_slice(&r.bytes).expect("後続応答が JSON でない");
    assert_eq!(v["type"], "message", "後続応答が message でない: {v}");
    wait_clean(&state, "follow-up").await;
}

/// OpenAI SSE 経路でも応答ボディ drop で同様に後始末される。
#[tokio::test]
async fn early_client_disconnect_openai_stream_cleans_up() {
    let state = slow_state(10);
    let app = denno_server::router(state.clone());

    let mut body = body_for(OA_CHAT, true);
    body["max_tokens"] = json!(256);
    let req = Request::builder()
        .method("POST")
        .uri(OA_CHAT)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let mut stream_body = resp.into_body();
    tokio::time::timeout(Duration::from_secs(5), stream_body.frame())
        .await
        .expect("最初のフレームが 5 秒以内に届かない")
        .expect("応答ボディが空")
        .expect("応答ボディの読み取りに失敗");
    drop(stream_body);

    wait_clean(&state, "openai disconnect").await;
    assert!(state.scheduler.stats().aborted_disconnected >= 1);
}
