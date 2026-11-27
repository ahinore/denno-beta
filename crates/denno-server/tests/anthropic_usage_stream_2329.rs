//! Task 2329: Anthropic `/v1/messages` の **usage 一致** と **SSE 列契約** の横断テスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_usage_edge_1169.rs`: stop_reason 別 usage の具体値
//! - `anthropic_sse_edge_1619.rs`: SSE フレーム列と block index の契約
//! - 本ファイル: 3 シナリオ (max_tokens=1 / stop_sequence ヒット / EOS 停止) に
//!   ついて、**非ストリーミング応答と SSE の usage が完全に一致すること**、
//!   および **各シナリオのイベント順序と全 `data:` 行の JSON 妥当性** を
//!   1 テスト内で突き合わせる (2 ファイルの補完)。
//!
//! fixture (dummy_engine / dummy トークナイザ) の決定性:
//! - プロンプト `t0` + 既定 system は 11 トークン
//! - greedy は `t5 t6 t7 t8 t9 t10 t11` の 7 トークン + EOS = output 8 (end_turn)
//! - `stop_sequences: ["t7"]` は `t5 t6 t7` の 3 トークンで停止 (output 3)
//! - `max_tokens: 1` は `t5` の 1 トークンで停止 (output 1)
//!
//! 生成は greedy 固定で GPU 不要・環境差なし。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::dummy_engine;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";

/// プロンプト `t0` + 既定 system の input_tokens。
const INPUT_TOKENS: u64 = 11;
/// greedy 全文 (EOS の直前まで)。
const GREEDY_TEXT: &str = "t5 t6 t7 t8 t9 t10 t11";
/// EOS を含む生成トークン数 (end_turn)。
const EOS_OUTPUT_TOKENS: u64 = 8;
/// `max_tokens: 1` の生成トークン数。
const MAX_ONE_OUTPUT_TOKENS: u64 = 1;
/// `stop_sequences: ["t7"]` の生成トークン数 (終端トークンを含む)。
const STOP_SEQ_OUTPUT_TOKENS: u64 = 3;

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
    serde_json::from_str(&text).expect("非ストリーミング応答が JSON でない")
}

async fn count_tokens(app: &Router, mut body: Value) -> u64 {
    body.as_object_mut().unwrap().remove("stream");
    let (status, text) = post_raw(app, "/v1/messages/count_tokens", &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    let v: Value = serde_json::from_str(&text).expect("count_tokens 応答が JSON でない");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {v}"))
}

/// SSE を `(event 行, data JSON)` の列として返す。
///
/// - すべての `data:` 行を厳密に JSON としてパースする (ping も含む)。
/// - 各 `data:` 行には直前の `event:` 行が対になることを要求する。
/// - `event:` 名と `data.type` の一致を要求する。
/// - keep-alive の ping は結果列からは落とす。
fn sse_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(
                pending.is_none(),
                "event 行が連続している: pending = {pending:?}"
            );
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("data 行が JSON でない ({e}): {data}"));
            assert!(v["type"].is_string(), "data.type が文字列でない: {data}");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending
                .take()
                .unwrap_or_else(|| panic!("data 行に対応する event 行が無い: {data}"));
            assert_eq!(
                name,
                v["type"].as_str().unwrap(),
                "event 行と data.type が不一致: {data}"
            );
            out.push((name, v));
        }
    }
    out
}

async fn stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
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

/// 厳密なイベント順序を検証する:
/// `message_start` -> `content_block_start` -> `content_block_delta`* ->
/// `content_block_stop` -> `message_delta` -> `message_stop`。
///
/// 構造イベントは各 1 回、block index は 0 固定、delta は index 0 のみ。
fn assert_strict_order(frames: &[(String, Value)]) {
    let ty = types(frames);
    assert!(!ty.is_empty(), "イベントが空");
    assert_eq!(ty[0], "message_start", "先頭が違う: {ty:?}");
    assert_eq!(ty[1], "content_block_start", "2 番目が違う: {ty:?}");
    let n = ty.len();
    assert!(n >= 5, "イベントが少なすぎる: {ty:?}");
    assert_eq!(
        &ty[n - 3..],
        ["content_block_stop", "message_delta", "message_stop"],
        "末尾の順序が違う: {ty:?}"
    );
    assert!(
        ty[2..n - 3].iter().all(|t| *t == "content_block_delta"),
        "block 区間に delta 以外がある: {ty:?}"
    );
    for one in [
        "message_start",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ] {
        assert_eq!(
            ty.iter().filter(|t| **t == one).count(),
            1,
            "{one} はちょうど 1 回: {ty:?}"
        );
    }
    assert!(!ty.contains(&"error"), "error イベントがある: {ty:?}");

    // block index は 0 のみ。
    assert_eq!(find(frames, "content_block_start")["index"], 0);
    assert_eq!(find(frames, "content_block_stop")["index"], 0);
    for (ty, ev) in frames {
        if ty == "content_block_delta" {
            assert_eq!(ev["index"], 0, "delta.index が 0 でない: {ev}");
            assert_eq!(ev["delta"]["type"], "text_delta", "delta 種別: {ev}");
        }
    }
}

/// message_start の usage は input/cache のみ (output=0)、message_delta は
/// output のみ。マージした usage が非ストリーミングと完全一致することを見る。
fn assert_usage_consistent(frames: &[(String, Value)], ns: &Value, output: u64) {
    let start_usage = &find(frames, "message_start")["message"]["usage"];
    let delta = find(frames, "message_delta");

    // message_start: input/cache を載せ、output は 0 固定。
    assert_eq!(
        start_usage["input_tokens"], INPUT_TOKENS,
        "start = {start_usage}"
    );
    assert_eq!(start_usage["output_tokens"], 0, "start = {start_usage}");
    let read = start_usage["cache_read_input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("cache_read が数値でない: {start_usage}"));
    let creation = start_usage["cache_creation_input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("cache_creation が数値でない: {start_usage}"));
    assert_eq!(
        read + creation,
        INPUT_TOKENS,
        "input の分解が不正: {start_usage}"
    );

    // message_delta: usage は output のみ。
    let delta_usage = delta["usage"]
        .as_object()
        .unwrap_or_else(|| panic!("message_delta.usage が object でない: {delta}"));
    assert_eq!(delta_usage.len(), 1, "delta usage は output のみ: {delta}");
    assert_eq!(delta_usage["output_tokens"], output, "delta = {delta}");

    // 非ストリーミング usage と input/output がキー単位で一致。
    // (cache の read/creation 内訳は同一 app への先行リクエストで温まるため
    //  値そのものは比較せず、input = read + creation の不変条件のみを見る)
    let ns_usage = &ns["usage"];
    assert_eq!(ns_usage["input_tokens"], INPUT_TOKENS, "ns = {ns}");
    assert_eq!(ns_usage["output_tokens"], output, "ns = {ns}");
    assert_eq!(
        ns_usage["cache_read_input_tokens"].as_u64().unwrap()
            + ns_usage["cache_creation_input_tokens"].as_u64().unwrap(),
        INPUT_TOKENS,
        "ns の input の分解が不正: {ns}"
    );

    // マージした usage (start を delta で上書き) も input/output が一致。
    let mut merged = start_usage.clone();
    for (k, v) in delta_usage {
        merged[k] = v.clone();
    }
    for key in ["input_tokens", "output_tokens"] {
        assert_eq!(
            merged[key], ns_usage[key],
            "{key} が stream と非 stream で違う: merged = {merged}, ns = {ns_usage}"
        );
    }
}

// ---------------------------------------------------------------------------
// シナリオ 1: max_tokens=1
// ---------------------------------------------------------------------------

#[tokio::test]
async fn max_tokens_one_usage_matches_between_stream_and_nonstream() {
    let app = dummy_app();
    let mut body = base_body();
    body["max_tokens"] = json!(1);

    let ns = nonstream(&app, body.clone()).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null);
    assert_eq!(ns["content"][0]["text"], "t5");

    let frames = stream(&app, body).await;
    assert_strict_order(&frames);
    assert_usage_consistent(&frames, &ns, MAX_ONE_OUTPUT_TOKENS);

    let delta = find(&frames, "message_delta");
    assert_eq!(
        delta["delta"]["stop_reason"], "max_tokens",
        "delta = {delta}"
    );
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
    assert_eq!(stream_text(&frames), "t5");

    // max_tokens は input_tokens を変えない。
    assert_eq!(count_tokens(&app, base_body()).await, INPUT_TOKENS);
}

// ---------------------------------------------------------------------------
// シナリオ 2: stop_sequence ヒット
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_sequence_hit_usage_matches_between_stream_and_nonstream() {
    let app = dummy_app();
    let mut body = base_body();
    body["stop_sequences"] = json!(["t7"]);

    let ns = nonstream(&app, body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "t7");
    // 終端トークン t7 は output_tokens に計上されるが本文には含まれない。
    assert_eq!(ns["content"][0]["text"], "t5 t6 ");

    let frames = stream(&app, body.clone()).await;
    assert_strict_order(&frames);
    assert_usage_consistent(&frames, &ns, STOP_SEQ_OUTPUT_TOKENS);

    let delta = find(&frames, "message_delta");
    assert_eq!(
        delta["delta"]["stop_reason"], "stop_sequence",
        "delta = {delta}"
    );
    assert_eq!(delta["delta"]["stop_sequence"], "t7");
    let text = stream_text(&frames);
    assert!(!text.contains("t7"), "stop sequence が本文に残った: {text}");

    // stop_sequences は input_tokens を変えない。
    assert_eq!(count_tokens(&app, body).await, INPUT_TOKENS);
}

// ---------------------------------------------------------------------------
// シナリオ 3: EOS による end_turn
// ---------------------------------------------------------------------------

#[tokio::test]
async fn eos_stop_usage_matches_between_stream_and_nonstream() {
    let app = dummy_app();
    let body = base_body();

    let ns = nonstream(&app, body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null);
    assert_eq!(ns["content"][0]["text"], GREEDY_TEXT);

    let frames = stream(&app, body.clone()).await;
    assert_strict_order(&frames);
    assert_usage_consistent(&frames, &ns, EOS_OUTPUT_TOKENS);

    let delta = find(&frames, "message_delta");
    assert_eq!(delta["delta"]["stop_reason"], "end_turn", "delta = {delta}");
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
    assert_eq!(stream_text(&frames), GREEDY_TEXT);
    // 7 text トークン + EOS を output 8 として計上する。
    let delta_count = types(&frames)
        .iter()
        .filter(|t| **t == "content_block_delta")
        .count();
    assert_eq!(delta_count, 7, "text delta 数が違う: {frames:?}");

    assert_eq!(count_tokens(&app, body).await, INPUT_TOKENS);
}

// ---------------------------------------------------------------------------
// 横断: 3 シナリオで input_tokens は不変、output_tokens だけが変わる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn input_tokens_is_invariant_across_scenarios() {
    let app = dummy_app();

    let mut max_one = base_body();
    max_one["max_tokens"] = json!(1);
    let mut stop_seq = base_body();
    stop_seq["stop_sequences"] = json!(["t7"]);
    let eos = base_body();

    let ns_one = nonstream(&app, max_one.clone()).await;
    let ns_stop = nonstream(&app, stop_seq.clone()).await;
    let ns_eos = nonstream(&app, eos.clone()).await;

    for ns in [&ns_one, &ns_stop, &ns_eos] {
        assert_eq!(ns["usage"]["input_tokens"], INPUT_TOKENS, "ns = {ns}");
        assert_eq!(
            ns["usage"]["cache_read_input_tokens"].as_u64().unwrap()
                + ns["usage"]["cache_creation_input_tokens"].as_u64().unwrap(),
            INPUT_TOKENS,
            "input の分解が不正: {ns}"
        );
    }

    // output_tokens は stop_reason に応じて 1 / 3 / 8 と変化する。
    assert_eq!(ns_one["usage"]["output_tokens"], MAX_ONE_OUTPUT_TOKENS);
    assert_eq!(ns_stop["usage"]["output_tokens"], STOP_SEQ_OUTPUT_TOKENS);
    assert_eq!(ns_eos["usage"]["output_tokens"], EOS_OUTPUT_TOKENS);

    // SSE 側も同じ output_tokens を報告する。
    for (body, expected) in [
        (max_one, MAX_ONE_OUTPUT_TOKENS),
        (stop_seq, STOP_SEQ_OUTPUT_TOKENS),
        (eos, EOS_OUTPUT_TOKENS),
    ] {
        let frames = stream(&app, body).await;
        assert_strict_order(&frames);
        assert_eq!(
            find(&frames, "message_delta")["usage"]["output_tokens"],
            expected,
            "frames = {frames:?}"
        );
        assert_eq!(
            find(&frames, "message_start")["message"]["usage"]["input_tokens"],
            INPUT_TOKENS
        );
    }
}
