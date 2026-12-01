//! Task 3339: stop パラメータ境界の 3 プロトコル横断監査。
//!
//! 対象:
//! - OpenAI `/v1/chat/completions` の `stop` (文字列 or 文字列配列)
//! - Anthropic `/v1/messages` の `stop_sequences`
//! - Ollama `/api/chat` と `/api/generate` の `options.stop`
//!
//! 既存ファイルとの役割分担:
//! - `openai_params_edge_1534.rs` / `openai_stop_seq_edge_2464.rs`:
//!   OpenAI 単独の空系・4 件超・長い停止語・UTF-8
//! - `anthropic_stop_seq_edge_2439.rs`: Anthropic 単独の空系・重複・UTF-8
//! - `ollama_options_edges_3044.rs`: Ollama の型不正と `format` 併用
//! - 本ファイル: 同じ境界入力 (空配列 / 空文字列 / 重複 / 4 件超 /
//!   非常に長い停止語 / 特殊トークン文字列) を **3 プロトコルで突き合わせ**、
//!   打ち切り位置・終了理由・本文の扱いが一致することを固定する。
//!
//! 固定する契約 (現実装):
//! - 空配列 / 空文字列 / 空文字列だけの配列は「停止なし」。
//! - 重複した停止語は結果 (本文・終了理由・トークン数) を変えない。
//! - 4 件を超える停止語も全件有効で、最も早い一致で打ち切る
//!   (Anthropic 仕様の 4 件上限は適用しない = 現行の寛容な受理を維持)。
//! - 非常に長い停止語 (1 MiB) は受理され、一致しなければ本文を変えない。
//!   出力の短い接頭辞とだけ共有する長い停止語は holdback が EOS で解放され、
//!   本文を欠落させない。
//! - 特殊トークン文字列 (`<|endoftext|>` など) を停止語に指定すると、その
//!   文字列の直前で打ち切り、本文にも SSE にも停止語を漏らさない。
//! - 型の扱いはプロトコル間で非対称: OpenAI は配列内の非文字列を黙って捨て、
//!   Anthropic / Ollama は 400 で拒否する (既存テストが固定する現行挙動)。
//!
//! CPU-only・決定論的 (greedy)。fixture は dummy モデル / ScriptModel +
//! tool トークナイザで、`src/` は変更しない。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_engine, tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const OPENAI: &str = "/v1/chat/completions";
const ANTHROPIC: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";
const OLLAMA_GEN: &str = "/api/generate";
const MODEL: &str = "denno-test";

/// dummy モデルの greedy 全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";
/// `stop` に `t7` を指定したときの本文 ("t7" 直前の空白まで)。
const CUT_AT_T7: &str = "t5 t6 ";
/// 未完成バイト列の置換文字。本文・SSE に混入してはいけない。
const REPLACEMENT: char = '\u{FFFD}';

// ---------------------------------------------------------------------------
// 共通 harness
// ---------------------------------------------------------------------------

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

fn dummy_app() -> Router {
    app_from_engine(dummy_engine(MODEL, None).unwrap())
}

/// 固定トークン列を生成する ScriptModel + tool トークナイザ。
/// TOOL_VOCAB に無い piece は 40 番から決定的に採番する (testutil と同じ規則)。
fn script_app(pieces: &[&str]) -> Router {
    let mut map: HashMap<&str, u32> = TOOL_VOCAB.iter().map(|(s, id)| (*s, *id)).collect();
    let mut extra: Vec<&str> = Vec::new();
    let mut next = 40u32;
    for p in pieces {
        if !map.contains_key(p) {
            map.insert(p, next);
            next += 1;
            if !extra.contains(p) {
                extra.push(p);
            }
        }
    }
    let tok = tool_tokenizer_with(&extra).unwrap();
    let script: Vec<u32> = pieces
        .iter()
        .map(|p| *map.get(p).unwrap_or_else(|| panic!("vocab missing: {p}")))
        .collect();
    let mut model = ScriptModel::new(script, 12); // fallback = eos
    model.vocab = 64;
    let engine = Engine::from_parts(Box::new(model), tok, MODEL, None);
    app_from_engine(engine)
}

async fn send(app: &Router, uri: &str, body: &Value) -> (StatusCode, String, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, String::from_utf8_lossy(&bytes).into_owned())
}

fn assert_no_replacement(s: &str) {
    assert!(!s.contains(REPLACEMENT), "U+FFFD が混入した: {s:?}");
}

// ---------------------------------------------------------------------------
// OpenAI helpers
// ---------------------------------------------------------------------------

fn oa_body() -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 32,
        "temperature": 0.0,
    })
}

async fn oa_nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, _ct, text) = send(app, OPENAI, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

async fn oa_stream(app: &Router, mut body: Value) -> Vec<Value> {
    body["stream"] = json!(true);
    let (status, ct, text) = send(app, OPENAI, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert_eq!(ct, "text/event-stream", "body = {text}");
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "DONE が無い: {text}"
    );
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn oa_content(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("content が文字列でない: {v}"))
}

fn oa_finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("finish_reason が文字列でない: {v}"))
}

fn oa_stream_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn oa_stream_finish(chunks: &[Value]) -> &str {
    let f: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
        .collect();
    assert_eq!(f.len(), 1, "finish_reason はちょうど 1 回: {f:?}");
    f[0]
}

/// OpenAI の非ストリーミングと SSE の本文・終了理由が一致すること。
fn oa_assert_parity(ns: &Value, chunks: &[Value]) {
    assert_eq!(oa_stream_finish(chunks), oa_finish(ns), "ns = {ns}");
    assert_eq!(oa_stream_content(chunks), oa_content(ns), "ns = {ns}");
    assert_no_replacement(oa_content(ns));
    assert_no_replacement(&oa_stream_content(chunks));
}

/// OpenAI で `stop` を差し替えた要求を両モードで走らせ、本文と終了理由を返す。
async fn oa_run(app: &Router, stop: Value) -> (String, String, String, String) {
    let mut body = oa_body();
    body["stop"] = stop;
    let ns = oa_nonstream(app, body.clone()).await;
    let chunks = oa_stream(app, body).await;
    oa_assert_parity(&ns, &chunks);
    (
        oa_content(&ns).to_string(),
        oa_finish(&ns).to_string(),
        oa_stream_content(&chunks),
        oa_stream_finish(&chunks).to_string(),
    )
}

// ---------------------------------------------------------------------------
// Anthropic helpers
// ---------------------------------------------------------------------------

fn an_body() -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

async fn an_nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, _ct, text) = send(app, ANTHROPIC, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

async fn an_stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, _ct, text) = send(app, ANTHROPIC, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(!text.contains("event: error"), "error イベント: {text}");
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending.take().expect("data 行に対応する event 行が無い");
            out.push((name, v));
        }
    }
    out
}

fn an_text(v: &Value) -> String {
    v["content"]
        .as_array()
        .expect("content が配列でない")
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().expect("text が文字列でない"))
        .collect()
}

fn an_delta(frames: &[(String, Value)]) -> &Value {
    let d: Vec<&Value> = frames
        .iter()
        .filter(|(t, _)| t == "message_delta")
        .map(|(_, e)| e)
        .collect();
    assert_eq!(d.len(), 1, "message_delta はちょうど 1 回");
    d[0]
}

fn an_stream_text(frames: &[(String, Value)]) -> String {
    frames
        .iter()
        .filter(|(t, e)| t == "content_block_delta" && e["delta"]["type"] == "text_delta")
        .map(|(_, e)| e["delta"]["text"].as_str().unwrap())
        .collect()
}

/// Anthropic の非ストリーミングと SSE の本文・終了理由・停止語が一致すること。
fn an_assert_parity(ns: &Value, frames: &[(String, Value)]) {
    let delta = an_delta(frames);
    assert_eq!(
        delta["delta"]["stop_reason"], ns["stop_reason"],
        "ns = {ns}"
    );
    assert_eq!(
        delta["delta"]["stop_sequence"], ns["stop_sequence"],
        "ns = {ns}"
    );
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "ns = {ns}"
    );
    // task 3764: tools 非公開のストリームは trim しない (非ストリーミングと完全一致)。
    assert_eq!(an_stream_text(frames), an_text(ns), "ns = {ns}");
    assert_no_replacement(&an_text(ns));
}

/// Anthropic で `stop_sequences` を差し替えた要求を両モードで走らせ、
/// (本文, stop_reason, stop_sequence, SSE 本文) を返す。
async fn an_run(app: &Router, stops: Value) -> (String, String, Value, String) {
    let mut body = an_body();
    body["stop_sequences"] = stops;
    let ns = an_nonstream(app, body.clone()).await;
    let frames = an_stream(app, body).await;
    an_assert_parity(&ns, &frames);
    (
        an_text(&ns),
        ns["stop_reason"].as_str().unwrap().to_string(),
        ns["stop_sequence"].clone(),
        an_stream_text(&frames),
    )
}

// ---------------------------------------------------------------------------
// Ollama helpers
// ---------------------------------------------------------------------------

fn ol_body(uri: &str) -> Value {
    if uri == OLLAMA_CHAT {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "options": {"temperature": 0},
        })
    } else {
        json!({
            "model": MODEL,
            "prompt": "hello",
            "options": {"temperature": 0},
        })
    }
}

fn ol_text(uri: &str, v: &Value) -> String {
    let s = if uri == OLLAMA_CHAT {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    };
    s.unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}"))
        .to_string()
}

async fn ol_nonstream(app: &Router, uri: &str, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, _ct, text) = send(app, uri, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

/// NDJSON を最終行 (done: true) まで読み、本文を連結して返す。
async fn ol_stream(app: &Router, uri: &str, mut body: Value) -> (String, String) {
    body["stream"] = json!(true);
    let (status, _ct, text) = send(app, uri, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    let mut out = String::new();
    let mut done_reason = None;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).expect("NDJSON 行が JSON ではない");
        if v["done"] == true {
            done_reason = v["done_reason"].as_str().map(str::to_string);
        } else {
            out.push_str(&ol_text(uri, &v));
        }
    }
    (out, done_reason.expect("done: true の行が無い"))
}

/// Ollama で `options.stop` を差し替えた要求を両モードで走らせ、
/// (本文, done_reason, SSE 本文) を返す。
async fn ol_run(app: &Router, uri: &str, stop: Value) -> (String, String, String) {
    let mut body = ol_body(uri);
    body["options"]["stop"] = stop;
    let ns = ol_nonstream(app, uri, body.clone()).await;
    let (st, sr) = ol_stream(app, uri, body).await;
    assert_eq!(sr, ns["done_reason"].as_str().unwrap(), "ns = {ns}");
    assert_eq!(st, ol_text(uri, &ns), "ns = {ns}");
    assert_no_replacement(&st);
    (
        ol_text(uri, &ns),
        ns["done_reason"].as_str().unwrap().to_string(),
        st,
    )
}

// ---------------------------------------------------------------------------
// 空配列 / 空文字列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_stop_forms_mean_no_stop_on_all_protocols() {
    // OpenAI: "", [], [""], ["", ""] は未指定と同じ。
    for stop in [json!(""), json!([]), json!([""]), json!(["", ""])] {
        let (text, finish, st, sf) = oa_run(&dummy_app(), stop.clone()).await;
        assert_eq!(text, GREEDY, "OpenAI stop = {stop}");
        assert_eq!(finish, "stop", "OpenAI stop = {stop}");
        assert_eq!(st, GREEDY, "OpenAI SSE stop = {stop}");
        assert_eq!(sf, "stop", "OpenAI SSE stop = {stop}");
    }

    // Anthropic: [] と [""] は end_turn で全文。
    for stops in [json!([]), json!([""]), json!(["", ""])] {
        let (text, reason, seq, st) = an_run(&dummy_app(), stops.clone()).await;
        assert_eq!(text, GREEDY, "Anthropic stop_sequences = {stops}");
        assert_eq!(reason, "end_turn", "Anthropic stop_sequences = {stops}");
        assert_eq!(seq, Value::Null, "Anthropic stop_sequences = {stops}");
        assert_eq!(st, GREEDY, "Anthropic SSE stop_sequences = {stops}");
    }

    // Ollama: "", [], [""] は未指定と同じ (chat / generate 両方)。
    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        for stop in [json!(""), json!([]), json!([""])] {
            let (text, reason, st) = ol_run(&dummy_app(), uri, stop.clone()).await;
            assert_eq!(text, GREEDY, "{uri} stop = {stop}");
            assert_eq!(reason, "stop", "{uri} stop = {stop}");
            assert_eq!(st, GREEDY, "{uri} SSE stop = {stop}");
        }
    }
}

// ---------------------------------------------------------------------------
// 重複
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_stops_do_not_change_the_cut_on_all_protocols() {
    // OpenAI: ["t7"] と ["t7", "t7", "t7"] は同一。
    let (single_text, single_finish, ..) = oa_run(&dummy_app(), json!(["t7"])).await;
    let (dup_text, dup_finish, dup_st, dup_sf) =
        oa_run(&dummy_app(), json!(["t7", "t7", "t7"])).await;
    assert_eq!(dup_text, single_text, "OpenAI");
    assert_eq!(dup_finish, single_finish, "OpenAI");
    assert_eq!(dup_text, CUT_AT_T7, "OpenAI");
    assert_eq!(dup_st, dup_text, "OpenAI SSE");
    assert_eq!(dup_sf, dup_finish, "OpenAI SSE");

    // Anthropic: 重複しても stop_sequence は 1 個だけ echo される。
    let (single_text, ..) = an_run(&dummy_app(), json!(["t7"])).await;
    let (dup_text, reason, seq, st) = an_run(&dummy_app(), json!(["", "t7", "t7", ""])).await;
    assert_eq!(dup_text, single_text, "Anthropic");
    assert_eq!(dup_text, CUT_AT_T7, "Anthropic");
    assert_eq!(reason, "stop_sequence", "Anthropic");
    assert_eq!(seq, json!("t7"), "Anthropic");
    // task 3764: tools 非公開のストリームは trim しない (非ストリーミングと完全一致)。
    assert_eq!(st, dup_text, "Anthropic SSE");

    // Ollama: 重複しても本文と done_reason は変わらない。
    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let (single_text, single_reason, _) = ol_run(&dummy_app(), uri, json!(["t7"])).await;
        let (dup_text, dup_reason, st) = ol_run(&dummy_app(), uri, json!(["t7", "t7", "t7"])).await;
        assert_eq!(dup_text, single_text, "{uri}");
        assert_eq!(dup_reason, single_reason, "{uri}");
        assert_eq!(dup_text, CUT_AT_T7, "{uri}");
        assert_eq!(st, dup_text, "{uri} SSE");
    }
}

// ---------------------------------------------------------------------------
// 4 件超
// ---------------------------------------------------------------------------

#[tokio::test]
async fn more_than_four_stops_are_all_honored_on_all_protocols() {
    // 5 件目 (index 4) だけが本文に一致する。5 件目が捨てられていれば切れない。
    let five = json!(["zz0", "zz1", "zz2", "zz3", "t7"]);

    let (text, finish, st, _) = oa_run(&dummy_app(), five.clone()).await;
    assert_eq!(text, CUT_AT_T7, "OpenAI 5 件目が効いていない");
    assert_eq!(finish, "stop", "OpenAI");
    assert_eq!(st, text, "OpenAI SSE");

    // Anthropic 仕様は 4 件上限だが、現実装は寛容に全件受理する (監査結果)。
    let (text, reason, seq, st) = an_run(&dummy_app(), five.clone()).await;
    assert_eq!(text, CUT_AT_T7, "Anthropic 5 件目が効いていない");
    assert_eq!(reason, "stop_sequence", "Anthropic");
    assert_eq!(seq, json!("t7"), "Anthropic");
    assert_eq!(st, text, "Anthropic SSE");

    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let (text, reason, st) = ol_run(&dummy_app(), uri, five.clone()).await;
        assert_eq!(text, CUT_AT_T7, "{uri} 5 件目が効いていない");
        assert_eq!(reason, "stop", "{uri}");
        assert_eq!(st, text, "{uri} SSE");
    }
}

#[tokio::test]
async fn more_than_four_stops_use_the_earliest_match_on_all_protocols() {
    // t6 (5 件目) と t9 (2 件目) が一致する。位置の早い t6 で切れる。
    let five = json!(["zz", "t9", "zz2", "zz3", "t6"]);

    let (text, finish, _, _) = oa_run(&dummy_app(), five.clone()).await;
    assert_eq!(text, "t5 ", "OpenAI: {text:?}");
    assert_eq!(finish, "stop", "OpenAI");

    let (text, reason, seq, _) = an_run(&dummy_app(), five.clone()).await;
    assert_eq!(text, "t5 ", "Anthropic: {text:?}");
    assert_eq!(reason, "stop_sequence", "Anthropic");
    assert_eq!(seq, json!("t6"), "Anthropic");

    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let (text, reason, _) = ol_run(&dummy_app(), uri, five.clone()).await;
        assert_eq!(text, "t5 ", "{uri}: {text:?}");
        assert_eq!(reason, "stop", "{uri}");
    }
}

// ---------------------------------------------------------------------------
// 非常に長い停止語
// ---------------------------------------------------------------------------

#[tokio::test]
async fn very_long_stop_is_accepted_and_never_matches_on_all_protocols() {
    // 1 MiB の停止語。本文と一致しないので全文が出る。
    let long = "q".repeat(1024 * 1024);

    let (text, finish, st, _) = oa_run(&dummy_app(), json!(long.clone())).await;
    assert_eq!(text, GREEDY, "OpenAI");
    assert_eq!(finish, "stop", "OpenAI");
    assert_eq!(st, GREEDY, "OpenAI SSE");

    let (text, reason, seq, st) = an_run(&dummy_app(), json!([long.clone()])).await;
    assert_eq!(text, GREEDY, "Anthropic");
    assert_eq!(reason, "end_turn", "Anthropic");
    assert_eq!(seq, Value::Null, "Anthropic");
    assert_eq!(st, GREEDY, "Anthropic SSE");

    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let (text, reason, st) = ol_run(&dummy_app(), uri, json!(long.clone())).await;
        assert_eq!(text, GREEDY, "{uri}");
        assert_eq!(reason, "stop", "{uri}");
        assert_eq!(st, GREEDY, "{uri} SSE");
    }
}

#[tokio::test]
async fn long_stop_sharing_a_short_output_prefix_releases_the_holdback() {
    // "t7" は長い停止語の真の接頭辞なので一時的に holdback されるが、
    // 次の文字で分岐して解放される。本文は欠落せず、U+FFFD も出ない。
    let long = format!("t7{}", "q".repeat(64 * 1024));

    let (text, finish, st, _) = oa_run(&dummy_app(), json!(long.clone())).await;
    assert_eq!(text, GREEDY, "OpenAI: {text:?}");
    assert_eq!(finish, "stop", "OpenAI");
    assert_eq!(st, GREEDY, "OpenAI SSE");

    let (text, reason, _, st) = an_run(&dummy_app(), json!([long])).await;
    assert_eq!(text, GREEDY, "Anthropic: {text:?}");
    assert_eq!(reason, "end_turn", "Anthropic");
    assert_eq!(st, GREEDY, "Anthropic SSE");
}

// ---------------------------------------------------------------------------
// 特殊トークン文字列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn special_token_stop_cuts_before_the_marker_on_all_protocols() {
    // <|endoftext|> は engine 内蔵マーカーではないので、クライアント停止語として
    // 一致しなければ素通りしてしまう。指定時は直前で切れることを固定する。
    let marker = "<|endoftext|>";
    let build = || script_app(&["A", "B", marker, "C", "eos"]);

    let mut body = oa_body();
    body["stop"] = json!(marker);
    let ns = oa_nonstream(&build(), body.clone()).await;
    assert_eq!(oa_content(&ns), "AB", "OpenAI: {ns}");
    assert_eq!(oa_finish(&ns), "stop", "OpenAI");
    assert!(!oa_content(&ns).contains(marker), "停止語が本文に残った");
    let chunks = oa_stream(&build(), body).await;
    oa_assert_parity(&ns, &chunks);
    assert_eq!(oa_stream_content(&chunks), "AB", "OpenAI SSE");

    let mut body = an_body();
    body["stop_sequences"] = json!([marker]);
    let ns = an_nonstream(&build(), body.clone()).await;
    assert_eq!(an_text(&ns), "AB", "Anthropic: {ns}");
    assert_eq!(ns["stop_reason"], "stop_sequence", "Anthropic: {ns}");
    assert_eq!(ns["stop_sequence"], marker, "Anthropic: {ns}");
    let frames = an_stream(&build(), body).await;
    an_assert_parity(&ns, &frames);
    assert_eq!(an_stream_text(&frames), "AB", "Anthropic SSE");

    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let mut body = ol_body(uri);
        body["options"]["stop"] = json!(marker);
        let ns = ol_nonstream(&build(), uri, body.clone()).await;
        assert_eq!(ol_text(uri, &ns), "AB", "{uri}: {ns}");
        assert_eq!(ns["done_reason"], "stop", "{uri}: {ns}");
        let (st, sr) = ol_stream(&build(), uri, body).await;
        assert_eq!(st, "AB", "{uri} SSE");
        assert_eq!(sr, "stop", "{uri} SSE");
    }
}

#[tokio::test]
async fn special_token_stop_split_across_tokens_is_held_back() {
    // 特殊トークン文字列が 2 トークンに分かれても、真の接頭辞は holdback され、
    // 完成時に直前で切れる (停止語の断片を漏らさない)。
    let pieces = ["A", "<|endo", "ftext|>", "C", "eos"];

    let mut body = oa_body();
    body["stop"] = json!("<|endoftext|>");
    let ns = oa_nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(oa_content(&ns), "A", "OpenAI: {ns}");
    assert_eq!(oa_finish(&ns), "stop", "OpenAI");
    let chunks = oa_stream(&script_app(&pieces), body).await;
    oa_assert_parity(&ns, &chunks);
    assert_eq!(oa_stream_content(&chunks), "A", "OpenAI SSE");

    let mut body = an_body();
    body["stop_sequences"] = json!(["<|endoftext|>"]);
    let ns = an_nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(an_text(&ns), "A", "Anthropic: {ns}");
    assert_eq!(ns["stop_reason"], "stop_sequence", "Anthropic: {ns}");
    assert_eq!(ns["stop_sequence"], "<|endoftext|>", "Anthropic: {ns}");
    let frames = an_stream(&script_app(&pieces), body).await;
    an_assert_parity(&ns, &frames);
    assert_eq!(an_stream_text(&frames), "A", "Anthropic SSE");
}

#[tokio::test]
async fn builtin_special_marker_stop_is_unchanged_by_a_client_stop() {
    // <|im_end|> は engine 内蔵の停止マーカー。クライアント停止語に同じ文字列を
    // 足しても打ち切り位置は変わらず、stop_sequence も 1 個だけ。
    let build = || script_app(&["AB", "<|im_end|>", "C", "eos"]);

    let baseline = an_nonstream(&build(), an_body()).await;
    assert_eq!(an_text(&baseline), "AB", "baseline: {baseline}");
    assert_eq!(baseline["stop_reason"], "stop_sequence");

    let mut body = an_body();
    body["stop_sequences"] = json!(["<|im_end|>"]);
    let ns = an_nonstream(&build(), body.clone()).await;
    assert_eq!(an_text(&ns), "AB", "with client stop: {ns}");
    assert_eq!(ns["stop_reason"], baseline["stop_reason"]);
    assert_eq!(ns["stop_sequence"], baseline["stop_sequence"]);
    assert_eq!(
        ns["usage"]["output_tokens"],
        baseline["usage"]["output_tokens"]
    );
    let frames = an_stream(&build(), body).await;
    an_assert_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 型の非対称性 (監査結果)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_string_stop_elements_are_dropped_by_openai_but_rejected_elsewhere() {
    // OpenAI: 配列内の非文字列は黙って捨てられ、文字列だけが効く。
    let mut body = oa_body();
    body["stop"] = json!(["t7", 5, null, true, {"a": 1}]);
    let ns = oa_nonstream(&dummy_app(), body).await;
    assert_eq!(oa_content(&ns), CUT_AT_T7, "OpenAI: {ns}");
    assert_eq!(oa_finish(&ns), "stop", "OpenAI");

    // Anthropic: 配列内の非文字列は 400 (invalid_request_error)。
    let mut body = an_body();
    body["stop_sequences"] = json!(["t7", 5]);
    let (status, _ct, text) = send(&dummy_app(), ANTHROPIC, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "Anthropic: {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        v["error"]["type"], "invalid_request_error",
        "Anthropic: {v}"
    );

    // Anthropic: 配列でない stop_sequences (文字列) も 400。
    let mut body = an_body();
    body["stop_sequences"] = json!("t7");
    let (status, _ct, text) = send(&dummy_app(), ANTHROPIC, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "Anthropic: {text}");

    // Anthropic は null も 400 (省略のみ「停止なし」)。OpenAI / Ollama は null を
    // 未指定と同じに扱うため、ここでも非対称。
    let mut body = an_body();
    body["stop_sequences"] = Value::Null;
    let (status, _ct, text) = send(&dummy_app(), ANTHROPIC, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "Anthropic null: {text}");

    let (text, finish, _, _) = oa_run(&dummy_app(), Value::Null).await;
    assert_eq!(text, GREEDY, "OpenAI null");
    assert_eq!(finish, "stop", "OpenAI null");

    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let (text, reason, _) = ol_run(&dummy_app(), uri, Value::Null).await;
        assert_eq!(text, GREEDY, "{uri} null");
        assert_eq!(reason, "stop", "{uri} null");
    }

    // Ollama: 配列内の非文字列 / 非文字列スカラーは 400。
    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        for bad in [json!(["t7", 5]), json!(42), json!(true), json!({"a": 1})] {
            let mut body = ol_body(uri);
            body["options"]["stop"] = bad.clone();
            let (status, _ct, text) = send(&dummy_app(), uri, &body).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{uri} stop = {bad}: {text}"
            );
            let v: Value = serde_json::from_str(&text).unwrap();
            assert!(
                v["error"].as_str().unwrap_or("").contains("stop"),
                "{uri} stop = {bad}: {v}"
            );
        }
    }
}
