//! Task 2974: Anthropic `/v1/messages` のストリーミング **usage** と
//! **stop_sequence** のパリティを固定するテスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_usage_stream_2329.rs`: 3 シナリオの usage 一致と SSE 列契約
//! - `anthropic_stop_seq_edge_2439.rs`: `stop_sequences` の境界入力
//! - `anthropic_parity_976.rs`: stop_reason / stop_sequence の全体パリティ
//! - 本ファイル: 次の 3 点だけを明示的に固定する
//!   1. `message_start` が `usage.input_tokens > 0` と **リクエストごとに一意な
//!      `msg_...` id** を載せること
//!   2. `message_delta.usage.output_tokens` が非ストリーミングの
//!      `usage.output_tokens` と一致し、`message_stop` が常に最終イベントで
//!      あること (EOS / max_tokens / stop_sequence の 3 経路)
//!   3. `stop_sequences` ヒット時に stream / 非 stream の両方で
//!      `stop_reason == "stop_sequence"` かつ `stop_sequence == <一致した語>` に
//!      なり、一致した語の本文が漏れないこと
//!
//! fixture は他テストと同一 (dummy_engine / ScriptModel + tool トークナイザ)。
//! greedy 固定で GPU 不要・決定論的。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_engine, tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
/// dummy モデルの greedy 全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";
/// EOS を含む生成トークン数 (end_turn)。
const GREEDY_OUTPUT_TOKENS: u64 = 8;
/// `stop_sequences: ["t7"]` の生成トークン数。
const STOP_SEQ_OUTPUT_TOKENS: u64 = 3;
/// `max_tokens: 1` の生成トークン数。
const MAX_ONE_OUTPUT_TOKENS: u64 = 1;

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

fn dummy_app() -> Router {
    app_from_engine(dummy_engine("denno-test", None).unwrap())
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// ScriptModel + tool トークナイザ。piece は連結されて本文になる。
fn script_app(pieces: &[&str]) -> Router {
    let script: Vec<u32> = pieces.iter().map(|p| tid(p)).collect();
    let tok = tool_tokenizer_with(&[]).unwrap();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

async fn post_raw(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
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

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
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
            assert_eq!(name, v["type"].as_str().unwrap(), "event と data.type が違う");
            out.push((name, v));
        }
    }
    out
}

async fn stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(!text.contains("event: error"), "error イベントがある: {text}");
    sse_frames(&text)
}

fn types(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(t, _)| t.as_str()).collect()
}

fn find<'a>(frames: &'a [(String, Value)], ty: &str) -> &'a Value {
    frames
        .iter()
        .find(|(t, _)| t == ty)
        .map(|(_, e)| e)
        .unwrap_or_else(|| panic!("{ty} イベントが無い: {frames:?}"))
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

fn text_of(v: &Value) -> String {
    v["content"]
        .as_array()
        .expect("content が配列でない")
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().expect("text が文字列でない"))
        .collect()
}

/// `message_stop` がちょうど 1 回で、必ず最終イベントであること。
fn assert_message_stop_is_final(frames: &[(String, Value)]) {
    let ty = types(frames);
    assert!(!ty.is_empty(), "イベントが空");
    assert_eq!(ty.last(), Some(&"message_stop"), "最終が message_stop でない: {ty:?}");
    assert_eq!(
        ty.iter().filter(|t| **t == "message_stop").count(),
        1,
        "message_stop が 1 回でない: {ty:?}"
    );
    // message_stop の直前は message_delta (usage / stop_reason を運ぶ)。
    assert_eq!(
        ty.get(ty.len().saturating_sub(2)),
        Some(&"message_delta"),
        "message_stop の直前が message_delta でない: {ty:?}"
    );
}

// ---------------------------------------------------------------------------
// 1. message_start の input_tokens と一意な msg_ id
// ---------------------------------------------------------------------------

#[tokio::test]
async fn message_start_has_positive_input_tokens_and_unique_msg_id() {
    let app = dummy_app();
    let body = base_body();

    let frames_a = stream(&app, body.clone()).await;
    let frames_b = stream(&app, body.clone()).await;
    let start_a = &find(&frames_a, "message_start")["message"];
    let start_b = &find(&frames_b, "message_start")["message"];

    // id は `msg_` + 24 桁の小文字 hex。
    let id_a = start_a["id"].as_str().expect("id が文字列でない");
    let id_b = start_b["id"].as_str().expect("id が文字列でない");
    for id in [id_a, id_b] {
        let hex = id.strip_prefix("msg_").unwrap_or_else(|| panic!("msg_ 接頭辞が無い: {id}"));
        assert_eq!(hex.len(), 24, "id の桁数が違う: {id}");
        assert!(
            hex.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "id が小文字 hex でない: {id}"
        );
    }
    assert_ne!(id_a, id_b, "リクエスト間で msg id が重複した: {id_a}");

    // message の基本形。
    assert_eq!(start_a["type"], "message");
    assert_eq!(start_a["role"], "assistant");
    assert_eq!(start_a["content"], json!([]));
    assert_eq!(start_a["stop_reason"], Value::Null);
    assert_eq!(start_a["stop_sequence"], Value::Null);

    // usage: input > 0、output は 0、cache 内訳の和が input。
    let usage = &start_a["usage"];
    let input = usage["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {usage}"));
    assert!(input > 0, "input_tokens が 0: {usage}");
    assert_eq!(usage["output_tokens"], 0, "start の output_tokens は 0: {usage}");
    let read = usage["cache_read_input_tokens"].as_u64().unwrap();
    let creation = usage["cache_creation_input_tokens"].as_u64().unwrap();
    assert_eq!(read + creation, input, "input の分解が不正: {usage}");

    // 非ストリーミングの input_tokens と一致する。
    let ns = nonstream(&app, body).await;
    assert_eq!(ns["usage"]["input_tokens"], usage["input_tokens"], "ns = {ns}");
}

#[tokio::test]
async fn message_start_id_is_unique_across_stream_and_nonstream() {
    let app = dummy_app();
    let body = base_body();

    let frames = stream(&app, body.clone()).await;
    let ns = nonstream(&app, body).await;

    let stream_id = find(&frames, "message_start")["message"]["id"]
        .as_str()
        .expect("stream id が文字列でない");
    let ns_id = ns["id"].as_str().expect("ns id が文字列でない");
    assert!(stream_id.starts_with("msg_"), "stream id = {stream_id}");
    assert!(ns_id.starts_with("msg_"), "ns id = {ns_id}");
    assert_ne!(stream_id, ns_id, "stream と非 stream で id が重複した");
}

// ---------------------------------------------------------------------------
// 2. message_delta の output_tokens と message_stop の位置
// ---------------------------------------------------------------------------

/// (説明, body 変更, 期待 output_tokens)。
type Scenario = (&'static str, fn(&mut Value), u64);

#[tokio::test]
async fn message_delta_output_tokens_matches_nonstream_in_all_stop_paths() {
    // (説明, body 変更, 期待 output_tokens)
    let scenarios: [Scenario; 3] = [
        ("eos", |_b| {}, GREEDY_OUTPUT_TOKENS),
        ("max_tokens", |b| b["max_tokens"] = json!(1), MAX_ONE_OUTPUT_TOKENS),
        (
            "stop_sequence",
            |b| b["stop_sequences"] = json!(["t7"]),
            STOP_SEQ_OUTPUT_TOKENS,
        ),
    ];

    for (label, tweak, expected) in scenarios {
        let app = dummy_app();
        let mut body = base_body();
        tweak(&mut body);

        let ns = nonstream(&app, body.clone()).await;
        let frames = stream(&app, body).await;

        assert_message_stop_is_final(&frames);
        assert_eq!(
            ns["usage"]["output_tokens"], expected,
            "[{label}] 非 stream の output_tokens が想定と違う: {ns}"
        );

        let delta = find(&frames, "message_delta");
        assert_eq!(
            delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
            "[{label}] delta.usage.output_tokens が非 stream と違う: {delta} / {ns}"
        );
        // message_delta.usage は output_tokens のみ。
        let delta_usage = delta["usage"].as_object().unwrap();
        assert_eq!(delta_usage.len(), 1, "[{label}] delta usage = {delta}");
        assert_eq!(
            find(&frames, "message_start")["message"]["usage"]["input_tokens"],
            ns["usage"]["input_tokens"],
            "[{label}] start.input_tokens が非 stream と違う"
        );
    }
}

#[tokio::test]
async fn message_stop_is_final_for_multibyte_stop_and_empty_sequences() {
    // マルチバイト停止語ヒット経路でも message_stop は最終。
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気"]);
    let frames = stream(&script_app(&["Checking.", "天", "気", "eos"]), body).await;
    assert_message_stop_is_final(&frames);
    assert_eq!(find(&frames, "message_delta")["delta"]["stop_reason"], "stop_sequence");

    // 空文字列だけの stop_sequences は無視され、end_turn で最終も不変。
    let mut body = base_body();
    body["stop_sequences"] = json!(["", ""]);
    let frames = stream(&dummy_app(), body).await;
    assert_message_stop_is_final(&frames);
    assert_eq!(find(&frames, "message_delta")["delta"]["stop_reason"], "end_turn");
    assert_eq!(find(&frames, "message_delta")["delta"]["stop_sequence"], Value::Null);
}

// ---------------------------------------------------------------------------
// 3. stop_sequences の stop_reason / stop_sequence と本文漏れ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_sequence_hit_reports_same_reason_and_text_in_both_modes() {
    let app = dummy_app();
    let mut body = base_body();
    body["stop_sequences"] = json!(["t7"]);

    let ns = nonstream(&app, body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "t7", "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], STOP_SEQ_OUTPUT_TOKENS);

    let frames = stream(&app, body).await;
    let delta = find(&frames, "message_delta");
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence", "delta = {delta}");
    assert_eq!(delta["delta"]["stop_sequence"], "t7", "delta = {delta}");
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "output_tokens が違う"
    );

    // 一致した停止語は本文に残らない (stream / 非 stream 両方)。
    let ns_text = text_of(&ns);
    let st_text = stream_text(&frames);
    // task 3764: tools 非公開のストリームは trim しない (停止語直前の空白も本文)。
    assert_eq!(st_text, ns_text, "本文が違う: ns = {ns}");
    for text in [&ns_text, &st_text] {
        assert!(!text.contains("t7"), "停止語が本文に漏れた: {text:?}");
    }
}

#[tokio::test]
async fn multibyte_stop_sequence_is_echoed_exactly_without_leak() {
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気"]);

    let ns = nonstream(&script_app(&["Checking.", "天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "天気", "ns = {ns}");
    assert_eq!(text_of(&ns), "Checking.");

    let frames = stream(&script_app(&["Checking.", "天", "気", "eos"]), body).await;
    let delta = find(&frames, "message_delta");
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], "天気");
    assert_eq!(delta["usage"]["output_tokens"], ns["usage"]["output_tokens"]);
    assert_eq!(stream_text(&frames), "Checking.");
    assert!(
        !stream_text(&frames).contains("天気"),
        "停止語が stream 本文に漏れた: {:?}",
        stream_text(&frames)
    );
    assert!(!text_of(&ns).contains("天気"), "停止語が ns 本文に漏れた");
}

#[tokio::test]
async fn unset_stop_sequence_keeps_reason_end_turn_and_null_text() {
    // stop_sequences を指定しても一致しなければ end_turn / null で、
    // stream と非 stream が一致する。
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気温"]);

    let ns = nonstream(&script_app(&["天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");

    let frames = stream(&script_app(&["天", "気", "eos"]), body).await;
    let delta = find(&frames, "message_delta");
    assert_eq!(delta["delta"]["stop_reason"], "end_turn");
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
    assert_eq!(delta["usage"]["output_tokens"], ns["usage"]["output_tokens"]);
    assert_eq!(stream_text(&frames), "天気");
    assert_eq!(text_of(&ns), "天気");
}

#[tokio::test]
async fn greedy_text_is_untouched_when_no_stop_sequence_hits() {
    let app = dummy_app();
    let ns = nonstream(&app, base_body()).await;
    assert_eq!(text_of(&ns), GREEDY, "ns = {ns}");

    let frames = stream(&app, base_body()).await;
    assert_eq!(stream_text(&frames), GREEDY);
    assert_message_stop_is_final(&frames);
    assert_eq!(
        find(&frames, "message_delta")["usage"]["output_tokens"],
        ns["usage"]["output_tokens"]
    );
}
