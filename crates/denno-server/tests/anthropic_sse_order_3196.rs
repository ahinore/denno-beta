//! Task 3196: Anthropic `/v1/messages` SSE の**フレーム順序・ping 位置・
//! content-block index・最終 stop** の監査テスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_sse_edge_1619.rs`: テキスト / tool_use の基本列と usage 分割
//! - `anthropic_stream_err_audit_2616.rs`: エラー終端 (event: error) の監査
//! - 本ファイル: 生の SSE テキスト (コメント行を含む) を読み、
//!   - `event:` 行と `data.type` の 1 対 1 対応 (ping を含めて落とさない)
//!   - `ping` がちょうど 1 回、`message_start` の後・最初の delta の前
//!   - content block の open は同時に 1 個まで、index は 0 から連番、
//!     開いた block はすべて 1 回だけ stop される
//!   - 最後の `content_block_stop` の直後が `message_delta`、
//!     その直後が `message_stop` (最終 stop の位置契約)
//!   - `message_delta` / `message_stop` に index や content_block が混ざらない
//!
//! fixture は他の Anthropic テストと同一 (dummy / ScriptModel + tool トークナイザ)。
//! 生成は greedy 固定で GPU 不要・決定論的。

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
    }, {
        "name": "run_tool",
        "description": "Run a tool",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }])
}

/// text なし・tool_call 1 個 + EOS。
fn tool_only_script() -> Vec<u32> {
    ids(&[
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
    ])
}

/// 1 個の tool_call block のトークン列 (name だけ差し替え)。
fn block_pieces(name: &str) -> Vec<&str> {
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
        "Tokyo",
        "</parameter>",
        "Ċ",
        "</function>",
        "</tool_call>",
    ]
}

/// text → tool → text → tool + EOS (block index 0..3 の連番監査用)。
fn alternating_script() -> Vec<u32> {
    let mut pieces = vec!["Checking.", "Ċ"];
    pieces.extend(block_pieces("get_weather"));
    pieces.extend(["Checking.", "Ċ"]);
    pieces.extend(block_pieces("run_tool"));
    pieces.push("eos");
    ids(&pieces)
}

/// 先頭テキスト + tool_call 1 個 + 後続テキスト + EOS。
fn text_tool_text_script() -> Vec<u32> {
    ids(&[
        "Checking.",
        "Ċ",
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
        "Checking.",
        "eos",
    ])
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

/// 生 SSE を `(event 行, data JSON)` の列として返す。
///
/// - コメント行 (`: ping` などの keep-alive) はフレームではないので読み飛ばす。
/// - `data:` 行には必ず直前の `event:` 行が 1 対 1 で対応することを要求する
///   (ping も落とさずに残す)。
/// - `data` は JSON object で `type` が文字列であること。
fn sse_frames_all(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    let mut data_seen = 0usize;
    for line in text.lines() {
        if line.starts_with(':') {
            // keep-alive コメント。event/data の途中に挟まってはいけない。
            assert!(
                pending.is_none(),
                "コメント行が event/data の間に入った: pending = {pending:?}"
            );
            continue;
        }
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(
                pending.is_none(),
                "event 行が連続している: pending = {pending:?}"
            );
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            data_seen += 1;
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            assert!(v.is_object(), "data が object でない: {data}");
            assert!(v["type"].is_string(), "data.type が文字列でない: {data}");
            let name = pending.take().expect("data 行に対応する event 行が無い");
            assert_eq!(
                name,
                v["type"].as_str().unwrap(),
                "event 行と data.type が不一致: {data}"
            );
            out.push((name, v));
        } else if line.trim().is_empty() {
            // フレーム区切り
        } else {
            panic!("解釈できない SSE 行: {line:?}");
        }
    }
    assert!(
        pending.is_none(),
        "event 行だけのフレームが残った: {pending:?}"
    );
    assert_eq!(data_seen, out.len(), "data 行の取りこぼしがある");
    out
}

async fn stream_all(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(
        !text.contains("event: error"),
        "error イベントがある: {text}"
    );
    assert!(
        text.ends_with("\n\n"),
        "SSE が空行で終わっていない: {text:?}"
    );
    sse_frames_all(&text)
}

fn types(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(t, _)| t.as_str()).collect()
}

/// 全テスト共通のフレーム契約。
///
/// 戻り値: (ping を除いた列, message_start.message, message_delta)
fn assert_frame_contract(frames: &[(String, Value)]) -> (Vec<(String, Value)>, Value, Value) {
    // 既知のイベント種別だけが流れる (typo・余計な独自イベントを検出)
    for (ty, _) in frames {
        assert!(
            matches!(
                ty.as_str(),
                "message_start"
                    | "content_block_start"
                    | "content_block_delta"
                    | "content_block_stop"
                    | "message_delta"
                    | "message_stop"
                    | "ping"
            ),
            "未知のイベント種別: {ty}"
        );
    }

    // ping はちょうど 1 回、message_start の後・最初の content delta の前。
    let pings: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|(_, (t, _))| t == "ping")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(pings.len(), 1, "ping の回数: {pings:?}");
    let ping_at = pings[0];
    let start_at = frames
        .iter()
        .position(|(t, _)| t == "message_start")
        .expect("message_start が無い");
    assert_eq!(
        start_at,
        0,
        "先頭が message_start でない: {:?}",
        types(frames)
    );
    assert!(
        start_at < ping_at,
        "ping が message_start より前: {ping_at}"
    );
    let first_delta = frames
        .iter()
        .position(|(t, e)| t == "content_block_delta" && e["delta"]["type"] == "text_delta");
    if let Some(d) = first_delta {
        assert!(
            ping_at < d,
            "ping が最初の text_delta より後: ping={ping_at} delta={d}"
        );
    }
    // ping は素の `{"type":"ping"}` で、index / content_block / usage を持たない。
    let ping = &frames[ping_at].1;
    assert_eq!(
        ping.as_object().map(|o| o.len()),
        Some(1),
        "ping に余計なフィールドがある: {ping}"
    );

    // 本体列 (ping を除く)
    let body: Vec<(String, Value)> = frames
        .iter()
        .filter(|(t, _)| t != "ping")
        .cloned()
        .collect();
    let ty = types(&body);

    assert_eq!(ty[0], "message_start", "先頭: {ty:?}");
    assert_eq!(
        *ty.last().unwrap(),
        "message_stop",
        "末尾が message_stop でない: {ty:?}"
    );
    for one in ["message_start", "message_delta", "message_stop"] {
        assert_eq!(
            ty.iter().filter(|t| **t == one).count(),
            1,
            "{one} はちょうど 1 回: {ty:?}"
        );
    }
    assert!(!ty.contains(&"error"), "error イベントがある: {ty:?}");

    // 最終 stop: 最後の content_block_stop の直後が message_delta、
    // その直後が message_stop。
    let n = body.len();
    assert_eq!(ty[n - 1], "message_stop", "末尾: {ty:?}");
    assert_eq!(
        ty[n - 2],
        "message_delta",
        "message_stop の直前が message_delta でない: {ty:?}"
    );
    if n >= 3 {
        assert_eq!(
            ty[n - 3],
            "content_block_stop",
            "message_delta の直前が content_block_stop でない: {ty:?}"
        );
    }
    assert!(
        !ty[..n - 2]
            .iter()
            .any(|t| *t == "message_delta" || *t == "message_stop"),
        "message_delta / message_stop が途中にある: {ty:?}"
    );

    // message_delta に index / content_block が混ざらない。
    let delta = body[n - 2].1.clone();
    assert!(
        delta.get("index").is_none(),
        "message_delta に index: {delta}"
    );
    assert!(
        delta.get("content_block").is_none(),
        "message_delta に content_block: {delta}"
    );
    assert!(
        delta["delta"]["stop_reason"].is_string(),
        "stop_reason が無い: {delta}"
    );
    assert!(
        delta["usage"]["output_tokens"].is_u64(),
        "usage が無い: {delta}"
    );

    // message_stop は type だけ。
    let stop = &body[n - 1].1;
    assert_eq!(
        stop.as_object().map(|o| o.len()),
        Some(1),
        "message_stop に余計なフィールド: {stop}"
    );

    let message = body[0]
        .1
        .get("message")
        .expect("message_start.message が無い")
        .clone();
    (body, message, delta.clone())
}

/// content block の index / 同時 open 数 / stop 対応を検証し、
/// (index, 種別) を開いた順に返す。
fn assert_block_contract(body: &[(String, Value)]) -> Vec<(u64, String)> {
    let mut next_expected: u64 = 0;
    let mut open: Option<(u64, String)> = None;
    let mut blocks: Vec<(u64, String)> = Vec::new();
    for (ty, ev) in body {
        match ty.as_str() {
            "content_block_start" => {
                assert!(
                    open.is_none(),
                    "前の block が open のまま start が来た: open = {open:?} ev = {ev}"
                );
                let idx = ev["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("start.index が数値でない: {ev}"));
                assert_eq!(
                    idx, next_expected,
                    "block index が 0 からの連番でない: {idx} (期待 {next_expected})"
                );
                next_expected += 1;
                let btype = ev["content_block"]["type"]
                    .as_str()
                    .unwrap_or_else(|| panic!("content_block.type が無い: {ev}"))
                    .to_string();
                assert!(
                    btype == "text" || btype == "tool_use",
                    "未知の block 種別: {btype}"
                );
                if btype == "text" {
                    assert_eq!(
                        ev["content_block"]["text"], "",
                        "text block の初期 text: {ev}"
                    );
                } else {
                    assert!(
                        ev["content_block"]["id"]
                            .as_str()
                            .is_some_and(|s| s.starts_with("toolu_")),
                        "tool_use id が不正: {ev}"
                    );
                    assert!(
                        ev["content_block"]["name"].is_string(),
                        "tool_use name: {ev}"
                    );
                    assert!(
                        ev["content_block"]["input"].is_object(),
                        "tool_use input: {ev}"
                    );
                }
                open = Some((idx, btype.clone()));
                blocks.push((idx, btype));
            }
            "content_block_delta" => {
                let idx = ev["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("delta.index が数値でない: {ev}"));
                let (open_idx, btype) = open
                    .as_ref()
                    .unwrap_or_else(|| panic!("open 中でない delta: {ev}"));
                assert_eq!(
                    idx, *open_idx,
                    "open 中の block と違う index の delta: {ev}"
                );
                let expected = if btype == "tool_use" {
                    "input_json_delta"
                } else {
                    "text_delta"
                };
                assert_eq!(ev["delta"]["type"], expected, "delta 種別: {ev}");
                if btype == "text" {
                    let t = ev["delta"]["text"].as_str().expect("text_delta.text");
                    assert!(!t.is_empty(), "空の text_delta: {ev}");
                } else {
                    assert!(
                        ev["delta"]["partial_json"].is_string(),
                        "partial_json が文字列でない: {ev}"
                    );
                }
            }
            "content_block_stop" => {
                let idx = ev["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("stop.index が数値でない: {ev}"));
                let (open_idx, _) = open
                    .as_ref()
                    .unwrap_or_else(|| panic!("open 中でない stop: {ev}"));
                assert_eq!(idx, *open_idx, "open 中の block と違う index の stop: {ev}");
                open = None;
            }
            _ => {}
        }
    }
    assert!(open.is_none(), "stop されていない block が残った: {open:?}");
    blocks
}

fn stream_text(body: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (ty, ev) in body {
        if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(ev["delta"]["text"].as_str().unwrap());
        }
    }
    out
}

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

// ---------------------------------------------------------------------------
// テキストのみ: ping 位置・block index・最終 stop
// ---------------------------------------------------------------------------

#[tokio::test]
async fn text_stream_ping_order_index_and_final_stop() {
    let frames = stream_all(&dummy_app(), base_body()).await;
    let (body, message, delta) = assert_frame_contract(&frames);
    let ty = types(&body);

    // message_start, cbs(0), delta*, stop(0), message_delta, message_stop
    assert_eq!(
        ty[1], "content_block_start",
        "2 番目が content_block_start でない: {ty:?}"
    );
    assert_eq!(
        assert_block_contract(&body),
        vec![(0u64, "text".to_string())],
        "block 列: {ty:?}"
    );
    assert!(
        ty[2..ty.len() - 3]
            .iter()
            .all(|t| *t == "content_block_delta"),
        "block 区間に delta 以外がある: {ty:?}"
    );

    assert_eq!(message["content"], json!([]));
    assert_eq!(message["stop_reason"], Value::Null);
    assert_eq!(delta["delta"]["stop_reason"], "end_turn");
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
    assert_eq!(stream_text(&body), "t5 t6 t7 t8 t9 t10 t11");
    assert_eq!(delta["usage"]["output_tokens"], 8);
}

// ---------------------------------------------------------------------------
// tool_use: index 連番・後続テキストの新 block・最終 stop
// ---------------------------------------------------------------------------

#[tokio::test]
async fn text_tool_text_stream_indices_and_final_stop() {
    let mut body = base_body();
    body["max_tokens"] = json!(64);
    body["tools"] = tools_json();

    let frames = stream_all(&script_app(text_tool_text_script()), body.clone()).await;
    let (body_frames, _message, delta) = assert_frame_contract(&frames);

    // 先頭 text(0) → tool_use(1) → 後続 text(2) の 3 block。
    assert_eq!(
        assert_block_contract(&body_frames),
        vec![
            (0u64, "text".to_string()),
            (1u64, "tool_use".to_string()),
            (2u64, "text".to_string()),
        ],
        "block 列: {:?}",
        types(&body_frames)
    );

    // 先頭 text は tool block の直前で閉じ、後続 text は tool block の後で
    // 新しい index で開かれる (同じ index を再利用しない)。
    let stops: Vec<u64> = body_frames
        .iter()
        .filter(|(t, _)| t == "content_block_stop")
        .map(|(_, e)| e["index"].as_u64().unwrap())
        .collect();
    assert_eq!(stops, vec![0, 1, 2], "stop 順: {stops:?}");

    let text_idx: Vec<u64> = body_frames
        .iter()
        .filter(|(t, e)| t == "content_block_delta" && e["delta"]["type"] == "text_delta")
        .map(|(_, e)| e["index"].as_u64().unwrap())
        .collect();
    assert!(
        text_idx.iter().all(|i| *i == 0 || *i == 2),
        "text_delta が tool block の index を指した: {text_idx:?}"
    );
    assert!(
        text_idx.contains(&2),
        "tool block 後の text_delta が index 2 でない: {text_idx:?}"
    );

    // block 直前の改行は hold され、block 後のテキストの先頭に付く
    // (非ストリーミング `extract_tool_calls` の残テキストと同じ)。
    assert_eq!(stream_text(&body_frames), "Checking.\nChecking.");
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);

    // 非ストリーミングと本文 / stop_reason が一致する。
    let ns = nonstream(&script_app(text_tool_text_script()), body).await;
    let ns_text: String = ns["content"]
        .as_array()
        .expect("content が配列でない")
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().unwrap())
        .collect();
    assert_eq!(
        ns_text,
        stream_text(&body_frames),
        "stream と非 stream の本文が違う"
    );
    assert_eq!(ns["stop_reason"], "tool_use");
}

#[tokio::test]
async fn alternating_text_and_tool_blocks_keep_indices_contiguous() {
    let mut body = base_body();
    body["max_tokens"] = json!(96);
    body["tools"] = tools_json();

    let frames = stream_all(&script_app(alternating_script()), body).await;
    let (body_frames, _message, delta) = assert_frame_contract(&frames);

    assert_eq!(
        assert_block_contract(&body_frames),
        vec![
            (0u64, "text".to_string()),
            (1u64, "tool_use".to_string()),
            (2u64, "text".to_string()),
            (3u64, "tool_use".to_string()),
        ],
        "block 列: {:?}",
        types(&body_frames)
    );
    let stops: Vec<u64> = body_frames
        .iter()
        .filter(|(t, _)| t == "content_block_stop")
        .map(|(_, e)| e["index"].as_u64().unwrap())
        .collect();
    assert_eq!(stops, vec![0, 1, 2, 3], "stop 順: {stops:?}");

    let names: Vec<&str> = body_frames
        .iter()
        .filter(|(t, e)| t == "content_block_start" && e["content_block"]["type"] == "tool_use")
        .map(|(_, e)| e["content_block"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["get_weather", "run_tool"]);
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
}

#[tokio::test]
async fn tool_only_stream_closes_empty_text_block_before_tool_block() {
    let mut body = base_body();
    body["max_tokens"] = json!(64);
    body["tools"] = tools_json();

    let frames = stream_all(&script_app(tool_only_script()), body).await;
    let (body_frames, _message, delta) = assert_frame_contract(&frames);
    let ty = types(&body_frames);

    // admit が開けた text block 0 は delta 無しで閉じられ、
    // tool_use block 1 が start → delta → stop を即時完結する。
    assert_eq!(
        assert_block_contract(&body_frames),
        vec![(0u64, "text".to_string()), (1u64, "tool_use".to_string()),],
        "block 列: {ty:?}"
    );
    assert_eq!(
        &ty[..4],
        [
            "message_start",
            "content_block_start", // text(0)
            "content_block_stop",  // 空の text(0)
            "content_block_start", // tool_use(1)
        ],
        "先頭の列: {ty:?}"
    );
    assert_eq!(stream_text(&body_frames), "");
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["usage"]["output_tokens"], 15); // block 14 + EOS
}

// ---------------------------------------------------------------------------
// 0 トークン / max_tokens 打ち切りでも最終 stop の位置は不変
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_token_stream_keeps_ping_and_final_stop() {
    let mut body = base_body();
    body["max_tokens"] = json!(0);

    let frames = stream_all(&dummy_app(), body).await;
    let (body_frames, _message, delta) = assert_frame_contract(&frames);
    assert_eq!(
        types(&body_frames),
        vec![
            "message_start",
            "content_block_start",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ],
        "0 トークン時の列"
    );
    assert_eq!(
        assert_block_contract(&body_frames),
        vec![(0u64, "text".to_string())]
    );
    assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta["usage"]["output_tokens"], 0);
}

#[tokio::test]
async fn whitespace_only_stream_emits_delta_and_still_stops_block() {
    // 空白トークンだけを出して EOS: 非ストリーミング (tools 非公開) は trim せず
    // 本文 "\n" を返すため、ストリームも同じ 1 個の text_delta を出す。
    // block 0 は start → delta → stop で閉じ、最終 stop の位置は不変。
    let frames = stream_all(&script_app(ids(&["Ċ", "eos"])), base_body()).await;
    let (body_frames, _message, delta) = assert_frame_contract(&frames);
    let ty = types(&body_frames);
    assert_eq!(
        ty,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ],
        "空白のみの列: {ty:?}"
    );
    assert_eq!(stream_text(&body_frames), "\n", "空白が欠落した");
    assert_eq!(
        assert_block_contract(&body_frames),
        vec![(0u64, "text".to_string())]
    );
    assert_eq!(delta["delta"]["stop_reason"], "end_turn");
}

#[tokio::test]
async fn max_tokens_truncated_tool_block_is_text_and_final_stop_holds() {
    // block を閉じる前に打ち切る: tool_use 化されず、テキストとして残る。
    // それでも block 0 は stop され、message_delta → message_stop で終わる。
    let mut body = base_body();
    body["max_tokens"] = json!(6); // "<tool_call>" 直後で打ち切り
    body["tools"] = tools_json();

    let frames = stream_all(&script_app(tool_only_script()), body).await;
    let (body_frames, _message, delta) = assert_frame_contract(&frames);
    assert_eq!(
        assert_block_contract(&body_frames),
        vec![(0u64, "text".to_string())],
        "未完了 block が tool_use 化された: {:?}",
        types(&body_frames)
    );
    assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
}
