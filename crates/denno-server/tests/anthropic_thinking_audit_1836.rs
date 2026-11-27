//! Task 1836: Anthropic `/v1/messages` の thinking block / stop_sequences /
//! usage 会計の監査テスト。
//!
//! 監査対象:
//! - thinking 設定 (`{"type":"enabled"}` / `"off"` / `"full"`) を付けても、
//!   応答の content block は text / tool_use だけで **thinking block を出さない**
//!   こと (denno の thinking は prompt 制御のみ)。出る block は
//!   `content_block_start` → `content_block_delta`* → `content_block_stop` の
//!   順で完結し、text block が tool_use block より前にあること。
//! - `stop_sequences` の境界入力: 空配列 / 空文字列 / マルチバイト UTF-8 /
//!   複数一致 (最も早い出現・同位置はリクエスト順)。
//! - 非ストリーミングと SSE の usage が一致し、全フィールドが非負であること。
//!   SSE は `message_start` (input/cache) + `message_delta` (output) の合成で見る。
//!
//! fixture は既存 Anthropic テストと同一 (dummy モデル / ScriptModel +
//! tool トークナイザ)。GPU 不要・決定論的。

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
/// dummy モデルの greedy 全文 (EOS 直前まで)
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";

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

/// ScriptModel + tool トークナイザ (マルチバイト語彙つき) の app。
fn script_app(script: Vec<u32>) -> Router {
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

fn tools_json() -> Value {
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

/// 完全な tool_call block (Checking. + get_weather) + EOS。
fn tool_script() -> Vec<u32> {
    [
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
        "Tokyo",
        "</parameter>",
        "Ċ",
        "</function>",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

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
            assert!(pending.is_none(), "event 行が連続: pending = {pending:?}");
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending.take().expect("data 行に対応する event 行が無い");
            assert_eq!(name, v["type"].as_str().unwrap(), "event/data 不一致: {data}");
            out.push((name, v));
        }
    }
    out
}

async fn stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(!text.contains("event: error"), "error イベント: {text}");
    sse_frames(&text)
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

fn find<'a>(frames: &'a [(String, Value)], ty: &str) -> &'a Value {
    frames
        .iter()
        .find(|(t, _)| t == ty)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("{ty} が無い: {frames:?}"))
}

/// message_start の usage に message_delta の usage (output) を重ねる。
fn merged_usage(frames: &[(String, Value)]) -> Value {
    let mut merged = find(frames, "message_start")["message"]["usage"].clone();
    for (k, v) in find(frames, "message_delta")["usage"]
        .as_object()
        .expect("message_delta.usage が object でない")
    {
        merged[k] = v.clone();
    }
    merged
}

/// 各 block の start < delta < stop の順序と、start index の単調増加を見る。
/// 戻り値は出現順の `(index, type)`。
fn assert_block_order(frames: &[(String, Value)]) -> Vec<(u64, String)> {
    let mut blocks: Vec<(u64, String, usize, usize, Option<usize>)> = Vec::new();
    let mut next_expected = 0u64;
    for (pos, (ty, ev)) in frames.iter().enumerate() {
        match ty.as_str() {
            "content_block_start" => {
                let idx = ev["index"].as_u64().expect("start.index が数値でない");
                assert_eq!(idx, next_expected, "block index が単調増加でない: {ev}");
                next_expected += 1;
                let bty = ev["content_block"]["type"]
                    .as_str()
                    .expect("content_block.type が無い")
                    .to_string();
                blocks.push((idx, bty, pos, pos, None));
            }
            "content_block_delta" => {
                let idx = ev["index"].as_u64().expect("delta.index が数値でない");
                let b = blocks
                    .iter_mut()
                    .find(|b| b.0 == idx)
                    .unwrap_or_else(|| panic!("open 中でない index の delta: {ev}"));
                b.3 = pos;
            }
            "content_block_stop" => {
                let idx = ev["index"].as_u64().expect("stop.index が数値でない");
                let b = blocks
                    .iter_mut()
                    .find(|b| b.0 == idx)
                    .unwrap_or_else(|| panic!("open 中でない index の stop: {ev}"));
                assert!(b.4.is_none(), "同じ block が二重に stop: {ev}");
                b.4 = Some(pos);
            }
            _ => {}
        }
    }
    for (idx, bty, start, last_delta, stop) in &blocks {
        let stop = stop.unwrap_or_else(|| panic!("block {idx} ({bty}) が stop されていない"));
        assert!(*start < *last_delta, "block {idx} ({bty}) の delta が start より前");
        assert!(*last_delta < stop, "block {idx} ({bty}) の stop が delta より前");
    }
    blocks.into_iter().map(|(i, t, _, _, _)| (i, t)).collect()
}

fn assert_usage_nonneg(usage: &Value) {
    for k in [
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    ] {
        let n = usage[k]
            .as_u64()
            .unwrap_or_else(|| panic!("usage.{k} が非負整数でない: {usage}"));
        assert!(n < i64::MAX as u64, "usage.{k} が過大: {usage}");
    }
    assert_eq!(
        usage["cache_read_input_tokens"].as_u64().unwrap()
            + usage["cache_creation_input_tokens"].as_u64().unwrap(),
        usage["input_tokens"].as_u64().unwrap(),
        "input が read + creation に分解されていない: {usage}"
    );
}

/// 非ストリーミングと SSE の usage が完全一致し、全フィールド非負。
fn assert_usage_parity(ns: &Value, frames: &[(String, Value)]) -> Value {
    let merged = merged_usage(frames);
    assert_eq!(ns["usage"], merged, "stream と非 stream の usage が違う");
    assert_usage_nonneg(&merged);
    merged
}

// ---------------------------------------------------------------------------
// thinking 設定: thinking block は出さず、block 順序は text -> tool_use
// ---------------------------------------------------------------------------

#[tokio::test]
async fn thinking_enabled_emits_no_thinking_block_and_text_precedes_tool() {
    for thinking in [
        json!({"type": "enabled", "budget_tokens": 2048}),
        json!("off"),
        json!("full"),
    ] {
        let mut body = base_body();
        body["max_tokens"] = json!(64);
        body["tools"] = tools_json();
        body["thinking"] = thinking.clone();
        let frames = stream(&script_app(tool_script()), body).await;

        let blocks = assert_block_order(&frames);
        assert_eq!(
            blocks,
            vec![(0u64, "text".to_string()), (1u64, "tool_use".to_string())],
            "thinking={thinking}: block 列 = {blocks:?}"
        );
        // thinking block は 1 つも出ない (denno の thinking は prompt 制御のみ)。
        assert!(
            frames.iter().all(|(_, e)| e["content_block"]["type"] != "thinking"),
            "thinking={thinking}: thinking block が出た: {frames:?}"
        );
        assert_eq!(stream_text(&frames), "Checking.", "thinking={thinking}");

        // message_delta は tool_use / stop_sequence null。
        let delta = find(&frames, "message_delta");
        assert_eq!(delta["delta"]["stop_reason"], "tool_use", "thinking={thinking}");
        assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
    }
}

#[tokio::test]
async fn thinking_enabled_text_stream_matches_off() {
    // thinking の有無で生成テキストと block 構成が変わらない (prompt 制御のみ)。
    let mut off = base_body();
    off["thinking"] = json!("off");
    let off_frames = stream(&dummy_app(), off).await;

    let mut enabled = base_body();
    enabled["thinking"] = json!({"type": "enabled", "budget_tokens": 8000});
    let enabled_frames = stream(&dummy_app(), enabled).await;

    assert_eq!(assert_block_order(&off_frames), vec![(0u64, "text".to_string())]);
    assert_eq!(assert_block_order(&enabled_frames), vec![(0u64, "text".to_string())]);
    assert_eq!(stream_text(&off_frames), GREEDY);
    assert_eq!(stream_text(&enabled_frames), GREEDY);
    assert_eq!(find(&off_frames, "message_delta")["delta"], find(&enabled_frames, "message_delta")["delta"]);
}

// ---------------------------------------------------------------------------
// stop_sequences: 空配列 / 空文字列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_stop_sequences_do_not_stop() {
    let baseline = nonstream(&dummy_app(), base_body()).await;
    assert_eq!(baseline["stop_reason"], "end_turn");
    assert_eq!(baseline["stop_sequence"], Value::Null);

    for stops in [json!([]), json!([""]), json!(["", ""]), json!(["", "never"])] {
        let mut body = base_body();
        body["stop_sequences"] = stops.clone();

        let ns = nonstream(&dummy_app(), body.clone()).await;
        assert_eq!(ns["stop_reason"], "end_turn", "stops = {stops}: {ns}");
        assert_eq!(ns["stop_sequence"], Value::Null, "stops = {stops}");
        assert_eq!(ns["content"][0]["text"], GREEDY, "stops = {stops}");
        assert_eq!(ns["usage"], baseline["usage"], "stops = {stops}");

        let frames = stream(&dummy_app(), body).await;
        assert_eq!(find(&frames, "message_delta")["delta"]["stop_reason"], "end_turn");
        assert_eq!(find(&frames, "message_delta")["delta"]["stop_sequence"], Value::Null);
        assert_eq!(stream_text(&frames), GREEDY, "stops = {stops}");
        assert_usage_parity(&ns, &frames);
    }
}

// ---------------------------------------------------------------------------
// stop_sequences: マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multibyte_stop_sequence_truncates_on_char_boundary() {
    // 天 (3 B) + 気 (3 B) + EOS。stop は 2 文字目。
    let script = vec![tid("天"), tid("気"), tid("eos")];
    let mut body = base_body();
    body["stop_sequences"] = json!(["気"]);

    let ns = nonstream(&script_app(script.clone()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "気");
    assert_eq!(ns["content"][0]["text"], "天");
    assert_eq!(ns["usage"]["output_tokens"], 2);

    let frames = stream(&script_app(script), body).await;
    let delta = find(&frames, "message_delta");
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], "気");
    assert_eq!(stream_text(&frames), "天");
    assert_usage_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// stop_sequences: 複数一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multiple_stop_sequences_use_earliest_match() {
    for stops in [json!(["t10", "t7"]), json!(["t7", "t10"])] {
        let mut body = base_body();
        body["stop_sequences"] = stops.clone();
        let ns = nonstream(&dummy_app(), body.clone()).await;
        assert_eq!(ns["stop_reason"], "stop_sequence", "stops = {stops}");
        assert_eq!(ns["stop_sequence"], "t7", "stops = {stops}");
        assert_eq!(ns["content"][0]["text"], "t5 t6 ", "stops = {stops}");

        let frames = stream(&dummy_app(), body).await;
        assert_eq!(find(&frames, "message_delta")["delta"]["stop_sequence"], "t7");
        assert_usage_parity(&ns, &frames);
    }
}

#[tokio::test]
async fn duplicate_stop_entries_are_harmless() {
    // 同じ停止語の重複は 1 回の一致として扱われ、報告値も変わらない。
    let mut body = base_body();
    body["stop_sequences"] = json!(["t7", "t7", "t7"]);
    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence");
    assert_eq!(ns["stop_sequence"], "t7");

    let frames = stream(&dummy_app(), body).await;
    assert_eq!(find(&frames, "message_delta")["delta"]["stop_sequence"], "t7");
    assert_usage_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// stop_sequence のテキスト切り詰め: 非ストリーミングとの関係
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_sequence_stream_text_equals_nonstream_trimmed() {
    // SSE の text block は tool 抽出と同じ trim 規約 (末尾空白を保持しない) を
    // 通るため、停止語直前の本文は非ストリーミングの trim_end と一致する。
    // 停止語そのものはどちらの経路でも本文に残らない。
    for stops in [json!(["t7"]), json!(["t9 t10"]), json!(["t11"])] {
        let mut body = base_body();
        body["stop_sequences"] = stops.clone();

        let ns = nonstream(&dummy_app(), body.clone()).await;
        let frames = stream(&dummy_app(), body).await;

        assert_eq!(ns["stop_reason"], "stop_sequence", "stops = {stops}");
        let ns_text = ns["content"][0]["text"].as_str().unwrap();
        assert_eq!(
            stream_text(&frames),
            ns_text.trim_end(),
            "stops = {stops}: stream と非 stream (trim_end) の本文が違う"
        );
        assert!(
            !stream_text(&frames).contains(ns["stop_sequence"].as_str().unwrap()),
            "stops = {stops}: 本文に停止語が残った"
        );
        assert_usage_parity(&ns, &frames);
    }
}

#[tokio::test]
async fn multibyte_stop_sequence_spanning_tokens_holds_back_cleanly() {
    // "天気" を 2 トークンに分割しても、1 トークン目の "天" は prefix として
    // hold され、SSE に部分的な文字列が漏れない。
    let script = vec![tid("天"), tid("気"), tid("eos")];
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気"]);

    let ns = nonstream(&script_app(script.clone()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence");
    assert_eq!(ns["stop_sequence"], "天気");
    assert_eq!(ns["content"][0]["text"], "");
    assert_eq!(ns["usage"]["output_tokens"], 2);

    let frames = stream(&script_app(script), body).await;
    assert_eq!(stream_text(&frames), "");
    assert_usage_parity(&ns, &frames);
}

#[tokio::test]
async fn multibyte_stop_prefix_that_never_completes_is_flushed() {
    // "天" は "天気" の prefix だが、次が EOS で完成しない。hold した分は
    // finish で本文へ戻り、stop_reason は end_turn のまま。
    let script = vec![tid("天"), tid("eos")];
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気"]);

    let ns = nonstream(&script_app(script.clone()), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null);
    assert_eq!(ns["content"][0]["text"], "天");

    let frames = stream(&script_app(script), body).await;
    assert_eq!(stream_text(&frames), "天");
    assert_eq!(find(&frames, "message_delta")["delta"]["stop_reason"], "end_turn");
    assert_usage_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// usage: 全 stop_reason で非負・stream/非 stream 一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_is_nonnegative_and_consistent_across_stop_reasons() {
    // end_turn / max_tokens (0/1/7) / stop_sequence / tool_use。
    let mut cases: Vec<(String, Value)> = Vec::new();
    for (label, max_tokens, stops, tools) in [
        ("end_turn", 32, json!(null), false),
        ("max_tokens_0", 0, json!(null), false),
        ("max_tokens_1", 1, json!(null), false),
        ("max_tokens_7", 7, json!(null), false),
        ("stop_sequence", 32, json!(["t7"]), false),
        ("tool_use", 64, json!(null), true),
    ] {
        let mut body = base_body();
        body["max_tokens"] = json!(max_tokens);
        if !stops.is_null() {
            body["stop_sequences"] = stops.clone();
        }
        if tools {
            body["tools"] = tools_json();
        }
        cases.push((label.to_string(), body));
    }

    for (label, body) in cases {
        let tools = body.get("tools").is_some();
        let mk = || if tools { script_app(tool_script()) } else { dummy_app() };
        let ns = nonstream(&mk(), body.clone()).await;
        let frames = stream(&mk(), body).await;
        let merged = assert_usage_parity(&ns, &frames);

        // output_tokens は SSE の message_delta と一致し、生成 0 なら 0。
        assert_eq!(
            merged["output_tokens"],
            find(&frames, "message_delta")["usage"]["output_tokens"],
            "{label}"
        );
        if label == "max_tokens_0" {
            assert_eq!(merged["output_tokens"], 0, "{label}");
        }
        // stop_reason も一致する。
        assert_eq!(
            find(&frames, "message_delta")["delta"]["stop_reason"],
            ns["stop_reason"],
            "{label}"
        );
    }
}
