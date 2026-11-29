//! Task 3141: OpenAI `stream_options.include_usage` と Anthropic
//! `message_delta` usage の **終端種別パリティ** 監査。
//!
//! 対象の 3 終端:
//! - 正常停止 (EOS)      OpenAI `finish_reason = "stop"` / Anthropic `end_turn`
//! - 長さ上限 (max_tokens) OpenAI `"length"` / Anthropic `max_tokens`
//! - stop 列一致          OpenAI `"stop"` / Anthropic `stop_sequence` + `stop_sequence`
//!
//! 固定する契約:
//! 1. OpenAI SSE (`include_usage: true`) の usage chunk は **ちょうど 1 個**で
//!    `choices: []`、`data: [DONE]` の直前。他の chunk は `"usage": null`。
//! 2. その usage は同じ本文の非ストリーミング `usage` と完全一致し、
//!    `total_tokens = prompt_tokens + completion_tokens`。
//! 3. `include_usage: false` / 未指定は usage キー自体を出さず、chunk 本数も
//!    3 終端すべてで未指定と同一。
//! 4. Anthropic `message_start.usage` は input/cache のみ (output = 0)、
//!    `message_delta.usage` は `output_tokens` ただ 1 キー。両者をマージした
//!    usage は非ストリーミング `usage` と input/output が一致する。
//! 5. **プロトコル横断**: 同じ会話・同じ生成なら OpenAI の
//!    `prompt_tokens`/`completion_tokens` と Anthropic の
//!    `input_tokens`/`output_tokens` が終端種別ごとに一致する。
//! 6. 旧 `/v1/completions` の `include_usage` も 3 終端で同じ契約。
//!
//! 方式は既存の usage テスト (tests/openai_stream_usage_1501.rs /
//! tests/anthropic_usage_stream_2329.rs) と同じ — ダミートークナイザ +
//! 決定的モデルで HTTP ワイヤを見る。sleep も壁時計も使わない。
//! `src/` は変更しない (test-only スコープ)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::dummy_engine;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";
const MESSAGES: &str = "/v1/messages";

/// 生成の決定的な事実 (dummy モデル greedy、prompt は `t0`)。
/// EOS を含む output_tokens は 8 / 1 / 3 で、本文は EOS と stop 列を除く。
const EOS_TEXT: &str = "t5 t6 t7 t8 t9 t10 t11";
const EOS_OUTPUT: u64 = 8;
const LENGTH_TEXT: &str = "t5";
const LENGTH_OUTPUT: u64 = 1;
const STOP_SEQ_TEXT: &str = "t5 t6 ";
const STOP_SEQ_OUTPUT: u64 = 3;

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

struct Resp {
    status: StatusCode,
    ctype: String,
    text: String,
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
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
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        ctype,
        text: String::from_utf8(bytes.to_vec()).unwrap(),
    }
}

/// `data: ...` 行の JSON を到着順に ([DONE] は除く)。
fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

/// Anthropic SSE を `(event 名, data JSON)` の列にする。ping は落とす。
fn sse_events(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("data 行が JSON でない ({e}): {data}"));
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending
                .take()
                .unwrap_or_else(|| panic!("data 行に対応する event 行が無い: {data}"));
            assert_eq!(name, v["type"].as_str().unwrap(), "event と data.type が不一致");
            out.push((name, v));
        }
    }
    out
}

fn usage_of(v: &Value) -> (u64, u64, u64) {
    let u = &v["usage"];
    assert!(u.is_object(), "usage が object でない: {v}");
    let p = u["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("prompt_tokens が整数でない: {u}"));
    let c = u["completion_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("completion_tokens が整数でない: {u}"));
    let t = u["total_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("total_tokens が整数でない: {u}"));
    assert_eq!(t, p + c, "total != prompt + completion: {u}");
    (p, c, t)
}

/// OpenAI ストリームの usage chunk 契約を検証して (p, c, t) を返す。
fn openai_usage_chunk(chunks: &[Value], text: &str) -> (u64, u64, u64) {
    assert!(chunks.len() >= 2, "chunk が少なすぎる: {chunks:?}");
    let n = chunks.iter().filter(|c| c["usage"].is_object()).count();
    assert_eq!(n, 1, "usage chunk が {n} 個ある: {chunks:?}");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]), "usage chunk の choices が空でない: {last}");
    for c in &chunks[..chunks.len() - 1] {
        assert_eq!(
            c.get("usage"),
            Some(&Value::Null),
            "非最終 chunk の usage が明示 null でない: {c}"
        );
    }
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "終端が [DONE] でない:\n{text}"
    );
    // usage chunk は全 chunk と同じ id / created / model を共有する。
    assert_eq!(last["id"], chunks[0]["id"]);
    assert_eq!(last["created"], chunks[0]["created"]);
    assert_eq!(last["model"], chunks[0]["model"]);
    usage_of(last)
}

fn last_choice_chunk(chunks: &[Value]) -> &Value {
    chunks[..chunks.len() - 1]
        .iter()
        .rev()
        .find(|c| !c["choices"].as_array().map(|a| a.is_empty()).unwrap_or(true))
        .expect("choices 付き chunk が無い")
}

fn assert_sse(resp: &Resp) {
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text);
    assert!(
        resp.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        resp.ctype
    );
}

/// 終端種別。同じ会話・同じ生成を 3 通りに終わらせる。
#[derive(Clone, Copy, Debug)]
enum StopMode {
    /// EOS による正常停止
    Normal,
    /// max_tokens による打ち切り
    Length,
    /// stop 列 (`t7`) による打ち切り
    StopSequence,
}

const MODES: [StopMode; 3] = [StopMode::Normal, StopMode::Length, StopMode::StopSequence];

impl StopMode {
    /// (本文, EOS/stop 込み output_tokens)
    fn expected_text_output(self) -> (&'static str, u64) {
        match self {
            StopMode::Normal => (EOS_TEXT, EOS_OUTPUT),
            StopMode::Length => (LENGTH_TEXT, LENGTH_OUTPUT),
            StopMode::StopSequence => (STOP_SEQ_TEXT, STOP_SEQ_OUTPUT),
        }
    }

    fn openai_finish(self) -> &'static str {
        match self {
            StopMode::Length => "length",
            _ => "stop",
        }
    }

    fn anthropic_stop(self) -> (&'static str, Option<&'static str>) {
        match self {
            StopMode::Normal => ("end_turn", None),
            StopMode::Length => ("max_tokens", None),
            StopMode::StopSequence => ("stop_sequence", Some("t7")),
        }
    }

    /// OpenAI 系 (`stop`) を課す。
    fn apply(self, body: &mut Value) {
        match self {
            StopMode::Normal => {
                body["max_tokens"] = json!(32);
            }
            StopMode::Length => {
                body["max_tokens"] = json!(1);
            }
            StopMode::StopSequence => {
                body["max_tokens"] = json!(32);
                body["stop"] = json!(["t7"]);
            }
        }
    }

    /// Anthropic 系 (`stop_sequences`) を課す。
    fn apply_anthropic(self, body: &mut Value) {
        match self {
            StopMode::StopSequence => {
                body["max_tokens"] = json!(32);
                body["stop_sequences"] = json!(["t7"]);
            }
            other => other.apply(body),
        }
    }
}

fn chat_body(mode: StopMode, stream: bool, include_usage: Option<bool>) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "stream": stream,
    });
    mode.apply(&mut b);
    if let Some(inc) = include_usage {
        b["stream_options"] = json!({"include_usage": inc});
    }
    b
}

fn messages_body(mode: StopMode, stream: bool) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "stream": stream,
    });
    mode.apply_anthropic(&mut b);
    b
}

fn completion_body(mode: StopMode, stream: bool, include_usage: Option<bool>) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "prompt": "t0",
        "temperature": 0.0,
        "stream": stream,
    });
    mode.apply(&mut b);
    if let Some(inc) = include_usage {
        b["stream_options"] = json!({"include_usage": inc});
    }
    b
}

// ---------------------------------------------------------------------------
// 1. OpenAI chat: 3 終端で stream usage == 非ストリーム usage
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_usage_parity_across_three_stop_modes() {
    let app = dummy_app();
    for mode in MODES {
        let (want_text, want_output) = mode.expected_text_output();

        // 非ストリーミングを基準にする。
        let ns = post(&app, CHAT, &chat_body(mode, false, None)).await;
        assert_eq!(ns.status, StatusCode::OK, "{mode:?}: {}", ns.text);
        let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
        assert_eq!(ns_v["object"], "chat.completion", "{mode:?}");
        let ns_usage = usage_of(&ns_v);
        assert_eq!(
            ns_v["choices"][0]["message"]["content"], want_text,
            "{mode:?}: 非ストリーム本文が想定と違う"
        );
        assert_eq!(
            ns_v["choices"][0]["finish_reason"],
            mode.openai_finish(),
            "{mode:?}: 非ストリーム finish_reason"
        );
        assert_eq!(ns_usage.1, want_output, "{mode:?}: completion_tokens");
        assert!(ns_usage.0 > 0, "{mode:?}: prompt_tokens が 0");

        // include_usage = true のストリーム。
        let st = post(&app, CHAT, &chat_body(mode, true, Some(true))).await;
        assert_sse(&st);
        let chunks = sse_chunks(&st.text);
        let st_usage = openai_usage_chunk(&chunks, &st.text);
        assert_eq!(
            st_usage, ns_usage,
            "{mode:?}: stream と非ストリームの usage が違う"
        );
        assert_eq!(st_usage.1, want_output, "{mode:?}: stream completion_tokens");

        // finish_reason chunk は usage chunk より前の最後の choices chunk。
        assert_eq!(
            last_choice_chunk(&chunks)["choices"][0]["finish_reason"],
            mode.openai_finish(),
            "{mode:?}: stream finish_reason"
        );

        // 送出テキストの連結が非ストリーム本文の prefix (エンジンは stop と
        // 同一ステップの本文を送らないことがある) で、stop 列は本文に残らない。
        let mut sent = String::new();
        for c in &chunks {
            if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
                sent.push_str(t);
            }
        }
        assert!(
            want_text.starts_with(&sent),
            "{mode:?}: SSE 本文が非ストリーム本文の prefix でない: {sent:?} vs {want_text:?}"
        );
        if let (StopMode::StopSequence, _) = (mode, ()) {
            assert!(!sent.contains("t7"), "{mode:?}: stop 列が SSE 本文に残った: {sent:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. OpenAI chat: include_usage=false / 未指定は usage を出さない (3 終端)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_without_include_usage_emits_no_usage_in_all_modes() {
    let app = dummy_app();
    for mode in MODES {
        let mut counts = Vec::new();
        for inc in [None, Some(false)] {
            let r = post(&app, CHAT, &chat_body(mode, true, inc)).await;
            assert_sse(&r);
            assert!(
                !r.text.contains("\"usage\""),
                "{mode:?} include_usage={inc:?} で usage が出ている:\n{}",
                r.text
            );
            let chunks = sse_chunks(&r.text);
            assert!(chunks.len() >= 2, "{mode:?}: chunk が少なすぎる");
            assert!(
                chunks.iter().all(|c| c.get("usage").is_none()),
                "{mode:?}: usage キーがある"
            );
            counts.push(chunks.len());
        }
        assert_eq!(
            counts[0], counts[1],
            "{mode:?}: false と未指定で chunk 本数が違う"
        );
        // 同じ終端なので usage 有り版と chunk 本数は usage chunk 1 個だけ違う。
        let with = sse_chunks(&post(&app, CHAT, &chat_body(mode, true, Some(true))).await.text);
        assert_eq!(
            with.len(),
            counts[0] + 1,
            "{mode:?}: include_usage で増える chunk が 1 個でない"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Anthropic: message_start / message_delta usage が 3 終端で整合する
// ---------------------------------------------------------------------------

/// `message_start` と `message_delta` の usage を検証し (input, output) を返す。
fn anthropic_usage(frames: &[(String, Value)]) -> (u64, u64) {
    let start = frames
        .iter()
        .find(|(t, _)| t == "message_start")
        .map(|(_, v)| v)
        .expect("message_start が無い");
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .map(|(_, v)| v)
        .expect("message_delta が無い");
    assert_eq!(
        frames.iter().filter(|(t, _)| t == "message_delta").count(),
        1,
        "message_delta が 1 回でない"
    );
    assert_eq!(
        frames.last().map(|(t, _)| t.as_str()),
        Some("message_stop"),
        "最後が message_stop でない"
    );

    let su = &start["message"]["usage"];
    let input = su["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が整数でない: {su}"));
    assert_eq!(su["output_tokens"], 0, "message_start の output が 0 でない: {su}");
    let read = su["cache_read_input_tokens"].as_u64().unwrap();
    let created = su["cache_creation_input_tokens"].as_u64().unwrap();
    assert_eq!(read + created, input, "input の分解が不正: {su}");

    let du = delta["usage"]
        .as_object()
        .unwrap_or_else(|| panic!("message_delta.usage が object でない: {delta}"));
    assert_eq!(
        du.len(),
        1,
        "message_delta.usage は output_tokens のみ: {delta}"
    );
    let output = du["output_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("output_tokens が整数でない: {delta}"));
    (input, output)
}

#[tokio::test]
async fn anthropic_message_delta_usage_across_three_stop_modes() {
    let app = dummy_app();
    for mode in MODES {
        let (want_text, want_output) = mode.expected_text_output();
        let (want_stop, want_seq) = mode.anthropic_stop();

        let ns = post(&app, MESSAGES, &messages_body(mode, false)).await;
        assert_eq!(ns.status, StatusCode::OK, "{mode:?}: {}", ns.text);
        let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
        assert_eq!(ns_v["stop_reason"], want_stop, "{mode:?}: 非ストリーム stop_reason");
        assert_eq!(
            ns_v["stop_sequence"],
            want_seq.map_or(Value::Null, |s| json!(s)),
            "{mode:?}: 非ストリーム stop_sequence"
        );
        assert_eq!(ns_v["content"][0]["text"], want_text, "{mode:?}: 非ストリーム本文");
        let ns_input = ns_v["usage"]["input_tokens"].as_u64().unwrap();
        let ns_output = ns_v["usage"]["output_tokens"].as_u64().unwrap();
        assert_eq!(ns_output, want_output, "{mode:?}: 非ストリーム output_tokens");

        let st = post(&app, MESSAGES, &messages_body(mode, true)).await;
        assert_sse(&st);
        let frames = sse_events(&st.text);
        let (input, output) = anthropic_usage(&frames);
        assert_eq!(input, ns_input, "{mode:?}: input_tokens が stream と非 stream で違う");
        assert_eq!(output, ns_output, "{mode:?}: output_tokens が stream と非 stream で違う");

        let delta = frames
            .iter()
            .find(|(t, _)| t == "message_delta")
            .map(|(_, v)| v)
            .unwrap();
        assert_eq!(delta["delta"]["stop_reason"], want_stop, "{mode:?}: message_delta stop_reason");
        assert_eq!(
            delta["delta"]["stop_sequence"],
            want_seq.map_or(Value::Null, |s| json!(s)),
            "{mode:?}: message_delta stop_sequence"
        );
        // stop 列は本文に残らない。SSE 本文はエンジンの holdback により
        // 非ストリーム本文の **prefix** になり得る (既知の契約:
        // tests/openai_stop_seq_edge_2464.rs と同じ。停止語の直前の空白が
        // 送出済みでないケースがある)。
        let mut sent = String::new();
        for (t, ev) in &frames {
            if t == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
                sent.push_str(ev["delta"]["text"].as_str().unwrap());
            }
        }
        assert!(
            want_text.starts_with(&sent),
            "{mode:?}: SSE 本文が非ストリーム本文の prefix でない: {sent:?} vs {want_text:?}"
        );
        assert!(
            want_seq.is_none() || !sent.contains(want_seq.unwrap()),
            "{mode:?}: stop 列が SSE 本文に残った: {sent:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. プロトコル横断: prompt/completion トークン数が一致する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cross_protocol_token_counts_match_in_all_modes() {
    let app = dummy_app();
    for mode in MODES {
        let oa = post(&app, CHAT, &chat_body(mode, true, Some(true))).await;
        assert_sse(&oa);
        let oa_usage = openai_usage_chunk(&sse_chunks(&oa.text), &oa.text);

        let an = post(&app, MESSAGES, &messages_body(mode, true)).await;
        assert_sse(&an);
        let (an_in, an_out) = anthropic_usage(&sse_events(&an.text));

        assert_eq!(
            oa_usage.0, an_in,
            "{mode:?}: prompt_tokens (OpenAI) != input_tokens (Anthropic)"
        );
        assert_eq!(
            oa_usage.1, an_out,
            "{mode:?}: completion_tokens (OpenAI) != output_tokens (Anthropic)"
        );

        // 非ストリーム側でも同じ一致。
        let oa_ns = post(&app, CHAT, &chat_body(mode, false, None)).await;
        let oa_ns: Value = serde_json::from_str(&oa_ns.text).unwrap();
        let an_ns = post(&app, MESSAGES, &messages_body(mode, false)).await;
        let an_ns: Value = serde_json::from_str(&an_ns.text).unwrap();
        assert_eq!(oa_ns["usage"]["prompt_tokens"], an_ns["usage"]["input_tokens"], "{mode:?}");
        assert_eq!(
            oa_ns["usage"]["completion_tokens"],
            an_ns["usage"]["output_tokens"],
            "{mode:?}"
        );
        assert_eq!(
            oa_ns["choices"][0]["finish_reason"].as_str(),
            Some(mode.openai_finish()),
            "{mode:?}: OpenAI 非ストリーム finish_reason"
        );
        assert_eq!(
            an_ns["stop_reason"],
            mode.anthropic_stop().0,
            "{mode:?}: Anthropic 非ストリーム stop_reason"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 旧 /v1/completions: include_usage が 3 終端で同じ契約
// ---------------------------------------------------------------------------
#[tokio::test]
async fn legacy_completions_usage_parity_across_three_stop_modes() {
    let app = dummy_app();
    for mode in MODES {
        let ns = post(&app, COMPLETIONS, &completion_body(mode, false, None)).await;
        assert_eq!(ns.status, StatusCode::OK, "{mode:?}: {}", ns.text);
        let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
        assert_eq!(ns_v["object"], "text_completion");
        let ns_usage = usage_of(&ns_v);
        assert!(ns_usage.1 > 0, "{mode:?}: completion_tokens が 0");
        assert_eq!(
            ns_v["choices"][0]["finish_reason"],
            mode.openai_finish(),
            "{mode:?}: 非ストリーム finish_reason"
        );

        let st = post(&app, COMPLETIONS, &completion_body(mode, true, Some(true))).await;
        assert_sse(&st);
        let chunks = sse_chunks(&st.text);
        for c in &chunks {
            assert_eq!(c["object"], "text_completion", "{mode:?}: object が違う");
        }
        assert_eq!(
            openai_usage_chunk(&chunks, &st.text),
            ns_usage,
            "{mode:?}: legacy stream と非ストリームの usage が違う"
        );
        assert_eq!(
            last_choice_chunk(&chunks)["choices"][0]["finish_reason"],
            mode.openai_finish(),
            "{mode:?}: legacy stream finish_reason"
        );

        // include_usage=false は usage キーを出さない。
        let off = post(&app, COMPLETIONS, &completion_body(mode, true, Some(false))).await;
        assert_sse(&off);
        assert!(
            !off.text.contains("\"usage\""),
            "{mode:?}: include_usage=false で usage が出ている"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 境界: stop 列が最初の生成トークンで一致する (本文は空)
// ---------------------------------------------------------------------------

/// 生成 1 トークン目 (`t5`) が stop 列に一致する境界。本文は空で
/// output_tokens は 1。usage chunk / message_delta は通常どおり 1 回出る。
#[tokio::test]
async fn first_token_stop_usage_matches_between_protocols() {
    let app = dummy_app();

    // OpenAI: 非ストリームとストリームで usage が一致する。
    let mut oa = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": 32,
        "stop": ["t5"],
    });
    let ns = post(&app, CHAT, &oa).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text);
    let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
    assert_eq!(ns_v["choices"][0]["message"]["content"], "");
    assert_eq!(ns_v["choices"][0]["finish_reason"], "stop");
    let ns_usage = usage_of(&ns_v);
    assert_eq!(ns_usage.1, 1, "stop に一致した 1 トークンだけ計上する");

    oa["stream"] = json!(true);
    oa["stream_options"] = json!({"include_usage": true});
    let st = post(&app, CHAT, &oa).await;
    assert_sse(&st);
    let chunks = sse_chunks(&st.text);
    assert_eq!(openai_usage_chunk(&chunks, &st.text), ns_usage);
    let sent: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(sent, "", "本文は空のはず: {sent:?}");

    // Anthropic: 同じ境界で input/output が一致する。
    let an = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": 32,
        "stop_sequences": ["t5"],
    });
    let ns = post(&app, MESSAGES, &an).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text);
    let ns_v: Value = serde_json::from_str(&ns.text).unwrap();
    assert_eq!(ns_v["stop_reason"], "stop_sequence");
    assert_eq!(ns_v["stop_sequence"], "t5");
    assert_eq!(ns_v["usage"]["output_tokens"], 1);

    let mut an = an;
    an["stream"] = json!(true);
    let st = post(&app, MESSAGES, &an).await;
    assert_sse(&st);
    let frames = sse_events(&st.text);
    let (input, output) = anthropic_usage(&frames);
    assert_eq!(input, ns_usage.0, "prompt_tokens != input_tokens");
    assert_eq!(output, ns_usage.1, "completion_tokens != output_tokens");
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], "t5");
}

