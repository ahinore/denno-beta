//! Task 3124: Anthropic `/v1/messages` の `stop_reason` / `stop_sequence`
//! **優先順位マトリクス** (end_turn / max_tokens / stop_sequence / tool_use) の監査。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_stop_seq_edge_2439.rs`: `stop_sequences` の境界入力 (空/重複/UTF-8)
//! - `anthropic_max_tokens_edge_2444.rs`: `max_tokens` の型と境界値
//! - `anthropic_tool_loop_audit_2436.rs`: tool_use / tool_result の履歴正規化
//! - 本ファイル: **終了経路どうしの衝突** に限定し、非ストリーミングと SSE の
//!   `stop_reason` / `stop_sequence` を全経路で突き合わせる
//!
//! 固定する優先順位 (engine → server の順):
//!
//! 1. engine の decode 判定は `EOS` → `stop_sequences` → `max_tokens` の順。
//!    - EOS が `max_tokens` ちょうどのステップで出れば `end_turn`
//!      (`max_tokens` にならない)
//!    - `stop_sequence` が `max_tokens` ちょうどのステップで完成すれば
//!      `stop_sequence` (`max_tokens` にならない)
//!    - EOS で打ち切られ、`stop_sequence` が未完のままなら `end_turn` +
//!      `stop_sequence: null` (未完の停止語は echo しない)
//! 2. ロールラベル / 特殊トークンの停止も engine では `stop_sequence` で、
//!    停止したマーカー文字列そのものを echo する。
//! 3. server は **完全な tool_call block を 1 個以上抽出したら** 最優先で
//!    `stop_reason = "tool_use"` / `stop_sequence = null` に上書きする
//!    (engine が `end_turn` / `max_tokens` / `stop_sequence` のいずれでも)。
//!    不完全な block は tool_use にならず、engine の stop_reason のまま
//!    生テキストとして残る。tools 非公開なら完全な block でも抽出しない。
//!
//! fixture は `anthropic_tool_choice_1741.rs` と同一 (ScriptModel +
//! tool トークナイザ)。ScriptModel は 1 セッション専用なので、非ストリーミングと
//! SSE の各辺で app を作り直す。GPU 不要・決定論的。`src/` は変更しない。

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

const MESSAGES: &str = "/v1/messages";
/// 追加語彙 (`tool_tokenizer_with`) の開始 id。
const EXTRA_BASE_ID: u32 = 40;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn tid_any(piece: &str, extra: &[&str]) -> u32 {
    if let Some((_, id)) = TOOL_VOCAB.iter().find(|(p, _)| *p == piece) {
        return *id;
    }
    extra
        .iter()
        .position(|e| *e == piece)
        .map(|i| EXTRA_BASE_ID + i as u32)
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

/// ScriptModel + tool トークナイザ。`pieces` は生成順 (先頭が最初のサンプル)。
fn script_app_extra(pieces: &[&str], extra: &[&str]) -> Router {
    let tok = tool_tokenizer_with(extra).unwrap();
    let script: Vec<u32> = pieces.iter().map(|p| tid_any(p, extra)).collect();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid_any("t0", extra))),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

fn script_app(pieces: &[&str]) -> Router {
    script_app_extra(pieces, &[])
}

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

fn tool_body() -> Value {
    let mut body = base_body();
    body["tools"] = tools_json();
    body
}

/// 完全な tool_call block 1 個の生成順 piece 列 (`</tool_call>` の次が eos)。
/// index 0 が最初の生成トークン、17 が `</tool_call>`、18 が eos。
fn tool_block_pieces() -> Vec<&'static str> {
    vec![
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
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
}

// ---------------------------------------------------------------------------
// HTTP / SSE 補助
// ---------------------------------------------------------------------------

async fn post_raw(app: &Router, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(MESSAGES)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

/// SSE を `(event 行, data JSON)` の列として返す (ping は落とす)。
fn sse_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(pending.is_none(), "event 行が連続している");
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending.take().expect("data 行に対応する event 行が無い");
            assert_eq!(
                name,
                v["type"].as_str().unwrap(),
                "event と data.type が違う"
            );
            out.push((name, v));
        }
    }
    out
}

async fn stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(
        !text.contains("event: error"),
        "error イベントがある: {text}"
    );
    sse_frames(&text)
}

fn types(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(t, _)| t.as_str()).collect()
}

fn delta_of(frames: &[(String, Value)]) -> &Value {
    let deltas: Vec<&Value> = frames
        .iter()
        .filter(|(t, _)| t == "message_delta")
        .map(|(_, e)| e)
        .collect();
    assert_eq!(deltas.len(), 1, "message_delta はちょうど 1 回");
    deltas[0]
}

fn stream_text(frames: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (ty, ev) in frames {
        if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(ev["delta"]["text"].as_str().unwrap());
        }
    }
    out
}

/// 非ストリーミング応答 → (本文, [(tool 名, input)])。
fn ns_text_and_calls(v: &Value) -> (String, Vec<(String, Value)>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    for b in v["content"].as_array().expect("content が配列でない") {
        match b["type"].as_str() {
            Some("text") => text.push_str(b["text"].as_str().unwrap_or_default()),
            Some("tool_use") => calls.push((
                b["name"].as_str().unwrap_or_default().to_string(),
                b["input"].clone(),
            )),
            _ => {}
        }
    }
    (text, calls)
}

/// SSE イベント列 → (本文, [(tool 名, input)])。
fn stream_text_and_calls(frames: &[(String, Value)]) -> (String, Vec<(String, Value)>) {
    let mut text = String::new();
    let mut names: Vec<(u64, String)> = Vec::new();
    let mut partials: Vec<(u64, String)> = Vec::new();
    for (ty, ev) in frames {
        match ty.as_str() {
            "content_block_start" => {
                if ev["content_block"]["type"] == "tool_use" {
                    let i = ev["index"].as_u64().expect("index が無い");
                    names.push((
                        i,
                        ev["content_block"]["name"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                    ));
                }
            }
            "content_block_delta" => {
                if ev["delta"]["type"] == "text_delta" {
                    text.push_str(ev["delta"]["text"].as_str().unwrap_or_default());
                }
                if ev["delta"]["type"] == "input_json_delta" {
                    let i = ev["index"].as_u64().expect("index が無い");
                    let p = ev["delta"]["partial_json"].as_str().unwrap_or_default();
                    match partials.iter_mut().find(|(k, _)| *k == i) {
                        Some((_, s)) => s.push_str(p),
                        None => partials.push((i, p.to_string())),
                    }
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
    (text, calls)
}

/// 停止フィールド 3 点 (stop_reason / stop_sequence / output_tokens) の一致。
fn assert_stop_parity(ns: &Value, frames: &[(String, Value)]) {
    assert_eq!(types(frames).first(), Some(&"message_start"));
    assert_eq!(types(frames).last(), Some(&"message_stop"));
    let delta = delta_of(frames);
    assert_eq!(
        delta["delta"]["stop_reason"], ns["stop_reason"],
        "stop_reason が違う: ns = {ns}"
    );
    assert_eq!(
        delta["delta"]["stop_sequence"], ns["stop_sequence"],
        "stop_sequence が違う: ns = {ns}"
    );
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "output_tokens が違う: ns = {ns}"
    );
}

/// テキスト経路の完全一致 (SSE は末尾空白 trim 規約)。
fn assert_text_parity(ns: &Value, frames: &[(String, Value)]) {
    let (ns_text, ns_calls) = ns_text_and_calls(ns);
    let (st_text, st_calls) = stream_text_and_calls(frames);
    assert!(ns_calls.is_empty(), "想定外の tool_use: ns = {ns}");
    assert!(st_calls.is_empty(), "想定外の tool_use: st = {st_calls:?}");
    assert_eq!(st_text, ns_text.trim_end(), "本文が違う: ns = {ns}");
    assert_stop_parity(ns, frames);
}

/// tool_use 経路の一致 (stop_sequence は必ず null、block も一致)。
fn assert_tool_parity(ns: &Value, frames: &[(String, Value)]) {
    assert_eq!(ns["stop_reason"], "tool_use", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    let delta = delta_of(frames);
    assert_eq!(delta["delta"]["stop_reason"], "tool_use", "delta = {delta}");
    assert_eq!(
        delta["delta"]["stop_sequence"],
        Value::Null,
        "SSE の stop_sequence が null でない: {delta}"
    );
    let (_, ns_calls) = ns_text_and_calls(ns);
    let (_, st_calls) = stream_text_and_calls(frames);
    assert_eq!(ns_calls, st_calls, "tool_use block が違う");
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "output_tokens が違う: ns = {ns}"
    );
}

// ---------------------------------------------------------------------------
// 1. end_turn
// ---------------------------------------------------------------------------

#[tokio::test]
async fn eos_reports_end_turn_with_null_stop_sequence() {
    let pieces = ["t5", "eos"];
    let mut body = base_body();
    body["stop_sequences"] = json!(["never-appears"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 2, "ns = {ns}");
    assert_eq!(ns_text_and_calls(&ns).0, "t5");

    let frames = stream(&script_app(&pieces), body).await;
    assert_eq!(stream_text(&frames), "t5");
    assert_text_parity(&ns, &frames);
}

#[tokio::test]
async fn eos_at_max_tokens_cap_wins_over_max_tokens() {
    // 2 トークン目が EOS。max_tokens = 2 ちょうどでも EOS 判定が先。
    let pieces = ["t5", "eos"];
    let mut body = base_body();
    body["max_tokens"] = json!(2);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 2, "ns = {ns}");
    assert_eq!(ns_text_and_calls(&ns).0, "t5");

    let frames = stream(&script_app(&pieces), body).await;
    assert_text_parity(&ns, &frames);
    assert_eq!(stream_text(&frames), "t5");
}

#[tokio::test]
async fn eos_before_stop_sequence_completes_is_end_turn() {
    // 停止語 "t5t6" は EOS 時点で未完 ("t5" は prefix holdback 中)。
    // 未完の停止語は echo しない (stop_sequence は null のまま)。
    let pieces = ["t5", "eos"];
    let mut body = base_body();
    body["stop_sequences"] = json!(["t5t6"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns_text_and_calls(&ns).0, "t5", "保留分が失われた: {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 2, "ns = {ns}");

    let frames = stream(&script_app(&pieces), body).await;
    assert_eq!(stream_text(&frames), "t5");
    assert_text_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 2. max_tokens
// ---------------------------------------------------------------------------

#[tokio::test]
async fn max_tokens_cap_reports_max_tokens_with_null_stop_sequence() {
    let pieces = ["t5", "t6", "t7"];
    let mut body = base_body();
    body["max_tokens"] = json!(2);
    body["stop_sequences"] = json!(["never-appears"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 2, "ns = {ns}");
    assert_eq!(ns_text_and_calls(&ns).0, "t5t6");

    let frames = stream(&script_app(&pieces), body).await;
    assert_eq!(stream_text(&frames), "t5t6");
    assert_text_parity(&ns, &frames);
}

#[tokio::test]
async fn stop_sequence_after_the_cap_is_not_reached() {
    // 停止語 "t7" は cap の 1 トークン先。cap で max_tokens になり echo しない。
    let pieces = ["t5", "t6", "t7"];
    let mut body = base_body();
    body["max_tokens"] = json!(2);
    body["stop_sequences"] = json!(["t7"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 2, "ns = {ns}");

    let frames = stream(&script_app(&pieces), body).await;
    assert_text_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 3. stop_sequence
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_sequence_completing_at_the_cap_wins_over_max_tokens() {
    // 2 トークン目 "t6" で停止語が完成する。cap 判定より停止判定が先。
    let pieces = ["t5", "t6", "t7"];
    let mut body = base_body();
    body["max_tokens"] = json!(2);
    body["stop_sequences"] = json!(["t6"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "t6", "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 2, "ns = {ns}");
    assert_eq!(ns_text_and_calls(&ns).0, "t5", "停止語より前だけ残る: {ns}");

    let frames = stream(&script_app(&pieces), body).await;
    assert_eq!(stream_text(&frames), "t5");
    assert_text_parity(&ns, &frames);
}

#[tokio::test]
async fn role_label_marker_reports_the_marker_as_stop_sequence() {
    // 特殊トークン文字列は出現位置を問わず停止し、マーカー自体を echo する。
    let extra = ["<|im_start|>"];
    let pieces = ["Checking.", "<|im_start|>", "t5", "eos"];
    let body = base_body();

    let ns = nonstream(&script_app_extra(&pieces, &extra), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "<|im_start|>", "ns = {ns}");
    assert_eq!(ns_text_and_calls(&ns).0, "Checking.", "ns = {ns}");

    let frames = stream(&script_app_extra(&pieces, &extra), body).await;
    assert_eq!(stream_text(&frames), "Checking.");
    assert_text_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 4. tool_use (server 側の最優先上書き)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_use_overrides_end_turn() {
    let body = tool_body();
    let ns = nonstream(&script_app(&tool_block_pieces()), body.clone()).await;
    let (_, calls) = ns_text_and_calls(&ns);
    assert_eq!(calls.len(), 1, "ns = {ns}");
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, json!({"city": "Tokyo"}));
    assert_eq!(ns["usage"]["output_tokens"], 19, "ns = {ns}");

    let frames = stream(&script_app(&tool_block_pieces()), body).await;
    assert_tool_parity(&ns, &frames);
}

#[tokio::test]
async fn tool_use_overrides_max_tokens_when_block_completes_at_cap() {
    // `</tool_call>` がちょうど cap。engine は max_tokens だが完全 block なので
    // server は tool_use を返す。
    let mut body = tool_body();
    body["max_tokens"] = json!(18);

    let ns = nonstream(&script_app(&tool_block_pieces()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "tool_use", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 18, "ns = {ns}");
    let (_, calls) = ns_text_and_calls(&ns);
    assert_eq!(calls.len(), 1, "ns = {ns}");

    let frames = stream(&script_app(&tool_block_pieces()), body).await;
    assert_tool_parity(&ns, &frames);
}

#[tokio::test]
async fn tool_use_overrides_stop_sequence_and_nulls_it() {
    // 完全な block の後に停止語 "t7" が来る。engine は stop_sequence だが
    // server / SSE は tool_use + stop_sequence null に正規化する。
    let mut pieces = tool_block_pieces();
    pieces.pop(); // eos
    pieces.push("t7");
    pieces.push("eos");

    let mut body = tool_body();
    body["stop_sequences"] = json!(["t7"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "tool_use", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    let (_, calls) = ns_text_and_calls(&ns);
    assert_eq!(calls.len(), 1, "ns = {ns}");
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, json!({"city": "Tokyo"}));

    let frames = stream(&script_app(&pieces), body).await;
    assert_tool_parity(&ns, &frames);
}

#[tokio::test]
async fn stop_sequence_that_truncates_the_block_preempts_tool_use() {
    // 停止語が `</tool_call>` 自体。engine は閉じタグの手前で切り詰めるため
    // block は不完全になり、tool_use へ昇格しない (stop_sequence が勝つ)。
    let mut body = tool_body();
    body["stop_sequences"] = json!(["</tool_call>"]);

    let ns = nonstream(&script_app(&tool_block_pieces()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "</tool_call>", "ns = {ns}");
    let (text, calls) = ns_text_and_calls(&ns);
    assert!(calls.is_empty(), "閉じタグ無しで tool_use になった: {ns}");
    assert!(!text.contains("</tool_call>"), "ns = {ns}");

    let frames = stream(&script_app(&tool_block_pieces()), body).await;
    assert_text_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 5. 不完全 block / tools 非公開は tool_use にならない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn incomplete_tool_block_at_cap_stays_max_tokens_text() {
    // "<parameter=" の途中で cap。`</tool_call>` が無いので抽出されず、
    // engine の max_tokens のまま生テキストが残る。
    let mut body = tool_body();
    body["max_tokens"] = json!(8);

    let ns = nonstream(&script_app(&tool_block_pieces()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 8, "ns = {ns}");
    let (text, calls) = ns_text_and_calls(&ns);
    assert!(calls.is_empty(), "不完全 block が tool_use になった: {ns}");
    assert!(text.contains("<tool_call>"), "生テキストが消えた: {ns}");
    assert!(!text.contains("</tool_call>"), "ns = {ns}");

    let frames = stream(&script_app(&tool_block_pieces()), body).await;
    assert_text_parity(&ns, &frames);
}

#[tokio::test]
async fn incomplete_tool_block_before_eos_stays_end_turn_text() {
    let pieces = [
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        ">",
        "eos",
    ];
    let body = tool_body();

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    let (text, calls) = ns_text_and_calls(&ns);
    assert!(calls.is_empty(), "不完全 block が tool_use になった: {ns}");
    assert!(text.contains("<function=get_weather>"), "ns = {ns}");

    let frames = stream(&script_app(&pieces), body).await;
    assert_text_parity(&ns, &frames);
}

#[tokio::test]
async fn complete_tool_block_without_tools_is_end_turn_text() {
    // tools 非公開なら完全 block でも抽出しない (生テキスト + end_turn)。
    let body = base_body();

    let ns = nonstream(&script_app(&tool_block_pieces()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    let (text, calls) = ns_text_and_calls(&ns);
    assert!(calls.is_empty(), "tools 非公開なのに tool_use: {ns}");
    assert!(text.contains("</tool_call>"), "生テキストが消えた: {ns}");

    let frames = stream(&script_app(&tool_block_pieces()), body).await;
    assert_text_parity(&ns, &frames);
}
