//! Task 2786: Anthropic `/v1/messages` の `thinking` パラメータ
//! (`budget_tokens` の境界)・SSE の content block 順序・`stop_reason`
//! パリティの監査テスト。
//!
//! 監査対象 (既存仕様 docs/api.md §thinking 制御 の再確認):
//! - `{"type":"enabled","budget_tokens":N}` と `{"type":"disabled"}` は
//!   どちらも `off` 扱いで、`budget_tokens` は読まない (決定的)。
//!   `0` / 負 / `max_tokens` 以上 / 欠落 / 巨大値のいずれでも 200 で、
//!   panic も 500 も起きない。生成上限は `max_tokens` だけで決まる。
//! - 未知の `type`・非マップ・非文字列は 400 (両端点で同一)。
//! - SSE は `message_start` → (`content_block_start` → `content_block_delta`*
//!   → `content_block_stop`)+ → `message_delta` → `message_stop` の順で、
//!   block index は 0 から単調増加、二重 stop なし。
//! - `stop_reason` (`end_turn` / `max_tokens` / `stop_sequence` / `tool_use`)
//!   が非ストリーミングと SSE の `message_delta` で一致し、`stop_sequence` は
//!   `stop_sequence` のときだけ非 null。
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
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";
/// dummy モデルの greedy 全文 (EOS 直前まで、7 トークン)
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

/// ScriptModel + tool トークナイザの app。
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

async fn post_raw(app: &Router, path: &str, body: &str) -> (StatusCode, String) {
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
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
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

fn count_of(frames: &[(String, Value)], ty: &str) -> usize {
    frames.iter().filter(|(t, _)| t == ty).count()
}

/// (block index, block type, 開始位置, 停止位置, delta 数)。
type Block = (u64, String, usize, Option<usize>, Option<usize>);

/// (label, max_tokens, stop_sequences, tools, script, 期待 stop_reason)。
type StopCase<'a> = (&'a str, usize, Value, bool, Option<Vec<u32>>, &'a str);

/// SSE 全体の骨格と block の入れ子を検査する。
/// 戻り値は出現順の `(index, block type)`。
///
/// - `message_start` が先頭、`message_stop` が末尾、`message_delta` はちょうど 1 個。
/// - content block イベントは `message_start` と `message_delta` の間だけ。
/// - 各 block は start → delta* → stop の順で、stop は 1 回だけ。
/// - index は 0 から始まり 1 ずつ増える。
fn assert_sse_skeleton(frames: &[(String, Value)]) -> Vec<(u64, String)> {
    assert!(!frames.is_empty(), "SSE が空");
    assert_eq!(frames[0].0, "message_start", "先頭が message_start でない: {:?}", frames[0]);
    assert_eq!(
        frames.last().unwrap().0,
        "message_stop",
        "末尾が message_stop でない: {:?}",
        frames.last()
    );
    assert_eq!(count_of(frames, "message_start"), 1, "message_start が複数");
    assert_eq!(count_of(frames, "message_delta"), 1, "message_delta が 1 個でない");
    assert_eq!(count_of(frames, "message_stop"), 1, "message_stop が複数");
    // message_start の content は空・stop_reason は null。
    let start = find(frames, "message_start");
    assert_eq!(start["message"]["content"], json!([]), "message_start.content が空でない");
    assert_eq!(start["message"]["stop_reason"], Value::Null);
    assert_eq!(start["message"]["stop_sequence"], Value::Null);

    let pos_delta = frames
        .iter()
        .position(|(t, _)| t == "message_delta")
        .unwrap();
    let mut blocks: Vec<Block> = Vec::new();
    let mut next_expected = 0u64;
    for (pos, (ty, ev)) in frames.iter().enumerate() {
        match ty.as_str() {
            "content_block_start" => {
                assert!(pos < pos_delta, "message_delta の後に content_block_start: {ev}");
                let idx = ev["index"].as_u64().expect("start.index が数値でない");
                assert_eq!(idx, next_expected, "block index が単調増加でない: {ev}");
                next_expected += 1;
                let bty = ev["content_block"]["type"]
                    .as_str()
                    .expect("content_block.type が無い")
                    .to_string();
                blocks.push((idx, bty, pos, None, None));
            }
            "content_block_delta" => {
                assert!(pos < pos_delta, "message_delta の後に content_block_delta: {ev}");
                let idx = ev["index"].as_u64().expect("delta.index が数値でない");
                let b = blocks
                    .iter_mut()
                    .find(|b| b.0 == idx)
                    .unwrap_or_else(|| panic!("open 中でない index の delta: {ev}"));
                assert!(b.4.is_none(), "stop 済み block への delta: {ev}");
                b.3 = Some(pos);
            }
            "content_block_stop" => {
                assert!(pos < pos_delta, "message_delta の後に content_block_stop: {ev}");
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
        assert!(*start < stop, "block {idx} ({bty}) の stop が start より前");
        if let Some(d) = last_delta {
            assert!(*start < *d, "block {idx} ({bty}) の delta が start より前");
            assert!(*d < stop, "block {idx} ({bty}) の stop が delta より前");
        }
    }
    blocks.into_iter().map(|(i, t, _, _, _)| (i, t)).collect()
}

/// 非ストリーミングと SSE の stop_reason / stop_sequence が一致すること。
fn assert_stop_parity(ns: &Value, frames: &[(String, Value)]) -> (String, Value) {
    let d = find(frames, "message_delta");
    assert_eq!(
        d["delta"]["stop_reason"], ns["stop_reason"],
        "stop_reason が stream と非 stream で違う: ns = {ns}, delta = {d}"
    );
    assert_eq!(
        d["delta"]["stop_sequence"], ns["stop_sequence"],
        "stop_sequence が stream と非 stream で違う: ns = {ns}, delta = {d}"
    );
    let reason = ns["stop_reason"].as_str().unwrap().to_string();
    // stop_sequence 以外では null (Anthropic 契約)。
    if reason != "stop_sequence" {
        assert_eq!(
            ns["stop_sequence"],
            Value::Null,
            "stop_reason = {reason} なのに stop_sequence が非 null: {ns}"
        );
    }
    (reason, ns["stop_sequence"].clone())
}

// ---------------------------------------------------------------------------
// thinking.budget_tokens: 境界値はすべて受理され、off と同一 (決定的)
// ---------------------------------------------------------------------------

/// `budget_tokens` の境界値。0 / 負 / max_tokens 以上 / 欠落 / 巨大値。
fn budget_variants(max_tokens: i64) -> Vec<Value> {
    vec![
        json!({"type": "enabled"}),
        json!({"type": "enabled", "budget_tokens": 0}),
        json!({"type": "enabled", "budget_tokens": -1}),
        json!({"type": "enabled", "budget_tokens": -1024}),
        json!({"type": "enabled", "budget_tokens": 1}),
        json!({"type": "enabled", "budget_tokens": max_tokens}),
        json!({"type": "enabled", "budget_tokens": max_tokens + 1}),
        json!({"type": "enabled", "budget_tokens": 1_000_000}),
        json!({"type": "enabled", "budget_tokens": 1024, "display": "summarized"}),
        // budget_tokens は「読まない」ので、型が数値でなくても無視される
        // (docs/api.md: 他フィールドは無視・決定的)。200 のまま off と同一。
        json!({"type": "enabled", "budget_tokens": "2048"}),
        json!({"type": "enabled", "budget_tokens": null}),
        json!({"type": "disabled"}),
        json!({"type": "disabled", "budget_tokens": 0}),
        json!({"type": "disabled", "budget_tokens": -5}),
    ]
}

#[tokio::test]
async fn thinking_budget_boundaries_are_off_and_never_500() {
    // max_tokens 未満・ちょうど・超過の 3 通りで、生成結果は "off" と同一。
    for max_tokens in [0i64, 32, 64] {
        let mut off = base_body();
        off["max_tokens"] = json!(max_tokens);
        off["thinking"] = json!("off");
        let off_ns = nonstream(&dummy_app(), off.clone()).await;

        for thinking in budget_variants(max_tokens) {
            let mut body = base_body();
            body["max_tokens"] = json!(max_tokens);
            body["thinking"] = thinking.clone();

            // 非ストリーミング: 200 で off と同一 (本文 / stop_reason / usage)。
            let ns = nonstream(&dummy_app(), body.clone()).await;
            assert_eq!(
                ns["content"], off_ns["content"],
                "max_tokens = {max_tokens}, thinking = {thinking}"
            );
            assert_eq!(
                ns["stop_reason"], off_ns["stop_reason"],
                "max_tokens = {max_tokens}, thinking = {thinking}"
            );
            assert_eq!(
                ns["stop_sequence"], off_ns["stop_sequence"],
                "max_tokens = {max_tokens}, thinking = {thinking}"
            );
            assert_eq!(
                ns["usage"], off_ns["usage"],
                "max_tokens = {max_tokens}, thinking = {thinking}"
            );

            // SSE: 200 で骨格が正しく、本文と stop_reason が非 stream と一致。
            let frames = stream(&dummy_app(), body.clone()).await;
            assert_sse_skeleton(&frames);
            assert_eq!(
                stream_text(&frames),
                off_ns["content"][0]["text"].as_str().unwrap().trim_end(),
                "max_tokens = {max_tokens}, thinking = {thinking}"
            );
            let (reason, _) = assert_stop_parity(&ns, &frames);
            assert_eq!(
                reason, off_ns["stop_reason"].as_str().unwrap(),
                "max_tokens = {max_tokens}, thinking = {thinking}"
            );

            // count_tokens も同じ受理 (budget は数えない)。
            let (status, text) = post_raw(&dummy_app(), COUNT_TOKENS, &body.to_string()).await;
            assert_eq!(status, StatusCode::OK, "count_tokens: {text}");
            let counted: Value = serde_json::from_str(&text).unwrap();
            assert!(counted["input_tokens"].as_u64().unwrap() > 0, "{counted}");
        }
    }
}

#[tokio::test]
async fn thinking_budget_does_not_raise_max_tokens() {
    // budget_tokens が max_tokens を超えても生成上限は max_tokens のまま。
    for max_tokens in [1usize, 3, 7] {
        let mut body = base_body();
        body["max_tokens"] = json!(max_tokens);
        body["thinking"] = json!({"type": "enabled", "budget_tokens": 8000});
        let ns = nonstream(&dummy_app(), body.clone()).await;
        let out_tokens = ns["usage"]["output_tokens"].as_u64().unwrap();
        assert!(
            out_tokens <= max_tokens as u64,
            "max_tokens = {max_tokens}: output_tokens = {out_tokens}"
        );
        assert_eq!(
            ns["stop_reason"], "max_tokens",
            "max_tokens = {max_tokens}: {ns}"
        );

        let frames = stream(&dummy_app(), body).await;
        assert_sse_skeleton(&frames);
        let (reason, seq) = assert_stop_parity(&ns, &frames);
        assert_eq!(reason, "max_tokens");
        assert_eq!(seq, Value::Null);
        assert_eq!(
            find(&frames, "message_delta")["usage"]["output_tokens"], ns["usage"]["output_tokens"],
            "max_tokens = {max_tokens}"
        );
    }
}

#[tokio::test]
async fn thinking_invalid_type_is_400_on_both_endpoints() {
    // budget_tokens は無視するが、type が無い/未知/非文字列は従来どおり 400。
    let bad = [
        json!({}),
        json!({"budget_tokens": 1024}),
        json!({"type": "auto"}),
        json!({"type": 5}),
        json!({"type": null}),
        json!(5),
        json!(true),
        json!([]),
        json!("on"),
    ];
    for thinking in bad {
        let mut body = base_body();
        body["thinking"] = thinking.clone();
        for path in [MESSAGES, COUNT_TOKENS] {
            let (status, text) = post_raw(&dummy_app(), path, &body.to_string()).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{path}, thinking = {thinking}: {text}"
            );
            let v: Value = serde_json::from_str(&text).expect("400 が JSON でない");
            assert_eq!(v["type"], "error", "{path}, thinking = {thinking}");
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "{path}, thinking = {thinking}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// SSE: thinking enabled でも block は text (と tool_use) だけ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn thinking_enabled_sse_block_order_text_then_tool_use() {
    for thinking in [
        json!({"type": "enabled", "budget_tokens": 0}),
        json!({"type": "enabled", "budget_tokens": 2048}),
        json!({"type": "enabled", "budget_tokens": 64}),
        json!({"type": "disabled"}),
    ] {
        let mut body = base_body();
        body["max_tokens"] = json!(64);
        body["tools"] = tools_json();
        body["thinking"] = thinking.clone();

        let ns = nonstream(&script_app(tool_script()), body.clone()).await;
        let frames = stream(&script_app(tool_script()), body).await;

        let blocks = assert_sse_skeleton(&frames);
        assert_eq!(
            blocks,
            vec![(0u64, "text".to_string()), (1u64, "tool_use".to_string())],
            "thinking = {thinking}: block 列 = {blocks:?}"
        );
        // thinking block は 1 つも出ない (denno の thinking は prompt 制御のみ)。
        assert!(
            frames.iter().all(|(_, e)| e["content_block"]["type"] != "thinking"),
            "thinking = {thinking}: thinking block が出た: {frames:?}"
        );
        assert_eq!(stream_text(&frames), "Checking.", "thinking = {thinking}");
        // tool_use の delta は input_json_delta で、input は object。
        let tool_start = frames
            .iter()
            .find(|(t, e)| {
                t == "content_block_start" && e["content_block"]["type"] == "tool_use"
            })
            .expect("tool_use block が無い");
        assert_eq!(tool_start.1["content_block"]["name"], "get_weather");
        assert!(tool_start.1["content_block"]["id"].as_str().unwrap().starts_with("toolu_"));
        assert!(tool_start.1["content_block"]["input"].is_object());
        let tool_delta = frames
            .iter()
            .find(|(t, e)| t == "content_block_delta" && e["index"] == 1)
            .expect("tool_use の delta が無い");
        assert_eq!(tool_delta.1["delta"]["type"], "input_json_delta");

        let (reason, seq) = assert_stop_parity(&ns, &frames);
        assert_eq!(reason, "tool_use", "thinking = {thinking}");
        assert_eq!(seq, Value::Null, "thinking = {thinking}");
        // 非ストリーミング側も text + tool_use の 2 block。
        assert_eq!(ns["content"][0]["type"], "text");
        assert_eq!(ns["content"][1]["type"], "tool_use");
        assert_eq!(ns["content"][1]["name"], "get_weather");
    }
}

#[tokio::test]
async fn thinking_enabled_sse_text_only_matches_off() {
    let mut off = base_body();
    off["thinking"] = json!("off");
    let off_ns = nonstream(&dummy_app(), off.clone()).await;
    let off_frames = stream(&dummy_app(), off).await;

    let mut enabled = base_body();
    enabled["thinking"] = json!({"type": "enabled", "budget_tokens": 8000});
    let en_ns = nonstream(&dummy_app(), enabled.clone()).await;
    let en_frames = stream(&dummy_app(), enabled).await;

    assert_eq!(assert_sse_skeleton(&off_frames), vec![(0u64, "text".to_string())]);
    assert_eq!(assert_sse_skeleton(&en_frames), vec![(0u64, "text".to_string())]);
    assert_eq!(stream_text(&off_frames), GREEDY);
    assert_eq!(stream_text(&en_frames), GREEDY);
    assert_eq!(en_ns["content"], off_ns["content"]);
    assert_eq!(
        find(&en_frames, "message_delta")["delta"],
        find(&off_frames, "message_delta")["delta"]
    );
    assert_stop_parity(&en_ns, &en_frames);
    assert_stop_parity(&off_ns, &off_frames);
}

// ---------------------------------------------------------------------------
// stop_reason の 4 値パリティ (thinking 有効のまま)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_reason_parity_end_turn_max_tokens_stop_sequence_tool_use() {
    // (label, max_tokens, stop_sequences, tools, script, 期待 stop_reason)
    let cases: Vec<StopCase> = vec![
        ("end_turn", 32, json!(null), false, None, "end_turn"),
        ("max_tokens_0", 0, json!(null), false, None, "max_tokens"),
        ("max_tokens_1", 1, json!(null), false, None, "max_tokens"),
        ("max_tokens_3", 3, json!(null), false, None, "max_tokens"),
        ("stop_sequence", 32, json!(["t7"]), false, None, "stop_sequence"),
        ("stop_sequence_multibyte", 32, json!(["気"]), false, Some(vec![tid("天"), tid("気"), tid("eos")]), "stop_sequence"),
        ("tool_use", 64, json!(null), true, Some(tool_script()), "tool_use"),
    ];

    for (label, max_tokens, stops, tools, script, expected) in cases {
        let mut body = base_body();
        body["max_tokens"] = json!(max_tokens);
        body["thinking"] = json!({"type": "enabled", "budget_tokens": max_tokens});
        if !stops.is_null() {
            body["stop_sequences"] = stops.clone();
        }
        if tools {
            body["tools"] = tools_json();
        }
        let mk = || match &script {
            Some(s) => script_app(s.clone()),
            None => dummy_app(),
        };

        let ns = nonstream(&mk(), body.clone()).await;
        let frames = stream(&mk(), body).await;

        assert_sse_skeleton(&frames);
        let (reason, seq) = assert_stop_parity(&ns, &frames);
        assert_eq!(reason, expected, "{label}: ns = {ns}");
        if expected == "stop_sequence" {
            assert!(seq.is_string(), "{label}: stop_sequence が文字列でない: {ns}");
        } else {
            assert_eq!(seq, Value::Null, "{label}: {ns}");
        }
        // message_stop の後には何も無い (骨格検査済み) / message_delta の usage は
        // message_start の input と合わせて非負。
        let d = find(&frames, "message_delta");
        assert!(d["usage"]["output_tokens"].as_u64().is_some(), "{label}");
        assert!(
            find(&frames, "message_start")["message"]["usage"]["input_tokens"]
                .as_u64()
                .is_some(),
            "{label}"
        );
    }
}
