//! task 4154: OpenAI `/v1/chat/completions` / Anthropic `/v1/messages` /
//! Ollama `/api/chat` の usage 会計と終端理由マッピングのパリティ契約。
//!
//! 対象実装:
//! - `crates/denno-server/src/openai.rs` (`usage_json` / `finish_reason` /
//!   `with_usage_slot` / `de_opt_seed` / `response_format_hint`)
//! - `crates/denno-server/src/lib.rs` (`message_json` / Anthropic SSE)
//! - `crates/denno-server/src/ollama.rs` (`done_reason` / `final_line`)
//!
//! 固定する契約 (3 API x stream/非 stream):
//!
//! 1. usage 不変条件: OpenAI は `prompt_tokens > 0`, `completion_tokens >= 0`,
//!    `total_tokens == prompt_tokens + completion_tokens`。Anthropic は
//!    `input_tokens`/`output_tokens`、Ollama は `prompt_eval_count`/`eval_count`
//!    が同じ会話で OpenAI の prompt/completion と一致する。
//! 2. 終端理由パリティ:
//!    - 正常 EOS: OpenAI `stop` / Anthropic `end_turn` / Ollama `stop`
//!    - max_tokens: OpenAI `length` / Anthropic `max_tokens` / Ollama `length`
//!    - stop 列一致: OpenAI `stop` / Anthropic `stop_sequence` (+ stop_sequence)
//!      / Ollama `stop`
//! 3. OpenAI `stream_options.include_usage`: `true` は usage chunk をちょうど 1
//!    個 (`choices: []`、`[DONE]` 直前、他の chunk は `usage: null`) 出し、
//!    `false` と未指定は usage キーを出さず chunk 本数も等しい。
//! 4. `seed` の境界値 (`0`, `-1`, `i64::MAX`, u64 範囲外, 文字列) と
//!    `response_format` (`text` / `json_object` / 未知 type / 壊れた object) は
//!    決定的で panic せず、200 か 400 のどちらかに収まる。
//!
//! 方式は既存の usage テスト (tests/usage_counts_3829.rs /
//! tests/stream_usage_parity_3141.rs) と同じ — 決定的 `ScriptModel` +
//! dummy tokenizer で HTTP ワイヤを見る。sleep・壁時計・GPU を使わない。
//! 各リクエストは新しい Engine で実行し、スクリプト位置を共有しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, ScriptModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";

// ---------------------------------------------------------------------------
// ハーネス
// ---------------------------------------------------------------------------

fn app_with_engine(engine: Engine) -> Router {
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

/// `t5..t11` を出して EOS (12) で止まるスクリプト。各リクエストで新規 Engine。
fn script_app(script: &[u32]) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script.to_vec(), 0)),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
    app_with_engine(engine)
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

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data is not JSON"))
        .collect()
}

fn sse_events(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("data line is not JSON ({e}): {data}"));
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending
                .take()
                .unwrap_or_else(|| panic!("data line without event line: {data}"));
            assert_eq!(
                name,
                v["type"].as_str().unwrap(),
                "event/data.type mismatch"
            );
            out.push((name, v));
        }
    }
    out
}

fn ndjson_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("NDJSON line is not JSON"))
        .collect()
}

// ---------------------------------------------------------------------------
// 終端モード
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Mode {
    /// EOS による正常停止。7 トークン本文 + EOS を計上して 8。
    Eos,
    /// max_tokens = 2 による打ち切り。2 トークン。
    Length,
    /// stop 列 `t7` による打ち切り。停止トークンを含めて 3 トークン。
    StopSeq,
}

const MODES: [Mode; 3] = [Mode::Eos, Mode::Length, Mode::StopSeq];

impl Mode {
    fn script(self) -> Vec<u32> {
        vec![5, 6, 7, 8, 9, 10, 11, 12]
    }

    fn max_tokens(self) -> u64 {
        match self {
            Mode::Eos => 32,
            Mode::Length => 2,
            Mode::StopSeq => 32,
        }
    }

    fn stop(self) -> Option<&'static str> {
        match self {
            Mode::StopSeq => Some("t7"),
            _ => None,
        }
    }

    /// 生成トークン数 (EOS / stop トークンをちょうど 1 回含む)。
    fn generated(self) -> u64 {
        match self {
            Mode::Eos => 8,
            Mode::Length => 2,
            Mode::StopSeq => 3,
        }
    }

    fn emitted_text(self) -> &'static str {
        match self {
            Mode::Eos => "t5 t6 t7 t8 t9 t10 t11",
            Mode::Length => "t5 t6",
            // stop 列 `t7` の直前の区切り空白は送出済み。
            Mode::StopSeq => "t5 t6 ",
        }
    }

    fn openai_finish(self) -> &'static str {
        match self {
            Mode::Length => "length",
            _ => "stop",
        }
    }

    fn anthropic_stop(self) -> (&'static str, Option<&'static str>) {
        match self {
            Mode::Eos => ("end_turn", None),
            Mode::Length => ("max_tokens", None),
            Mode::StopSeq => ("stop_sequence", Some("t7")),
        }
    }

    fn ollama_done(self) -> &'static str {
        match self {
            Mode::Length => "length",
            _ => "stop",
        }
    }
}

// ---------------------------------------------------------------------------
// リクエスト生成
// ---------------------------------------------------------------------------

fn openai_body(mode: Mode, stream: bool, include_usage: Option<bool>) -> Value {
    let mut b = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": mode.max_tokens(),
        "stream": stream,
    });
    if let Some(stop) = mode.stop() {
        b["stop"] = json!([stop]);
    }
    if let Some(inc) = include_usage {
        b["stream_options"] = json!({"include_usage": inc});
    }
    b
}

fn anthropic_body(mode: Mode, stream: bool) -> Value {
    let mut b = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": mode.max_tokens(),
        "stream": stream,
    });
    if let Some(stop) = mode.stop() {
        b["stop_sequences"] = json!([stop]);
    }
    b
}

fn ollama_body(mode: Mode, stream: bool) -> Value {
    let mut opts = json!({"temperature": 0.0, "num_predict": mode.max_tokens()});
    if let Some(stop) = mode.stop() {
        opts["stop"] = json!([stop]);
    }
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "stream": stream,
        "options": opts,
    })
}

// ---------------------------------------------------------------------------
// 応答の正規化
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Usage {
    prompt: u64,
    completion: u64,
    total: Option<u64>,
}

impl Usage {
    fn check(&self, label: &str) {
        assert!(self.prompt > 0, "{label}: prompt tokens is zero");
        if let Some(t) = self.total {
            assert_eq!(
                t,
                self.prompt + self.completion,
                "{label}: total != prompt + completion ({self:?})"
            );
        }
    }
}

struct Report {
    usage: Usage,
    reason: String,
    stop_sequence: Option<String>,
    text: String,
}

fn u64_of(v: &Value, key: &str, label: &str) -> u64 {
    v[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{label}: {key} is not an integer: {v}"))
}

fn openai_usage(v: &Value, label: &str) -> Usage {
    let u = &v["usage"];
    assert!(u.is_object(), "{label}: usage is not an object: {v}");
    Usage {
        prompt: u64_of(u, "prompt_tokens", label),
        completion: u64_of(u, "completion_tokens", label),
        total: Some(u64_of(u, "total_tokens", label)),
    }
}

async fn run_openai(mode: Mode, stream: bool, include_usage: Option<bool>) -> Report {
    let app = script_app(&mode.script());
    let r = post(&app, CHAT, &openai_body(mode, stream, include_usage)).await;
    let label = format!("openai {mode:?} stream={stream}");
    assert_eq!(r.status, StatusCode::OK, "{label}: {}", r.text);

    if !stream {
        let v: Value = serde_json::from_str(&r.text).unwrap();
        let text = v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        return Report {
            usage: openai_usage(&v, &label),
            reason: v["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            stop_sequence: None,
            text,
        };
    }

    assert!(
        r.ctype.starts_with("text/event-stream"),
        "{label}: content-type = {}",
        r.ctype
    );
    let chunks = sse_chunks(&r.text);
    assert!(!chunks.is_empty(), "{label}: no chunks: {}", r.text);
    let usage_chunk = chunks
        .iter()
        .find(|c| c["usage"].is_object())
        .unwrap_or_else(|| panic!("{label}: no usage chunk: {}", r.text));
    let mut text = String::new();
    for c in &chunks {
        if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
            text.push_str(t);
        }
    }
    let reason = chunks
        .iter()
        .rev()
        .find_map(|c| c["choices"][0]["finish_reason"].as_str())
        .unwrap_or("")
        .to_string();
    Report {
        usage: openai_usage(usage_chunk, &label),
        reason,
        stop_sequence: None,
        text,
    }
}

async fn run_anthropic(mode: Mode, stream: bool) -> Report {
    let app = script_app(&mode.script());
    let r = post(&app, MESSAGES, &anthropic_body(mode, stream)).await;
    let label = format!("anthropic {mode:?} stream={stream}");
    assert_eq!(r.status, StatusCode::OK, "{label}: {}", r.text);

    if !stream {
        let v: Value = serde_json::from_str(&r.text).unwrap();
        let u = &v["usage"];
        return Report {
            usage: Usage {
                prompt: u64_of(u, "input_tokens", &label),
                completion: u64_of(u, "output_tokens", &label),
                total: None,
            },
            reason: v["stop_reason"].as_str().unwrap_or("").to_string(),
            stop_sequence: v["stop_sequence"].as_str().map(str::to_string),
            text: v["content"][0]["text"].as_str().unwrap_or("").to_string(),
        };
    }

    assert!(
        r.ctype.starts_with("text/event-stream"),
        "{label}: content-type = {}",
        r.ctype
    );
    let frames = sse_events(&r.text);
    let start = frames
        .iter()
        .find(|(t, _)| t == "message_start")
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("{label}: no message_start: {}", r.text));
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("{label}: no message_delta: {}", r.text));
    let su = &start["message"]["usage"];
    assert_eq!(
        su["output_tokens"], 0,
        "{label}: message_start output != 0: {start}"
    );
    let prompt = u64_of(su, "input_tokens", &label);
    let completion = u64_of(&delta["usage"], "output_tokens", &label);
    let mut text = String::new();
    for (t, ev) in &frames {
        if t == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            text.push_str(ev["delta"]["text"].as_str().unwrap_or(""));
        }
    }
    Report {
        usage: Usage {
            prompt,
            completion,
            total: None,
        },
        reason: delta["delta"]["stop_reason"]
            .as_str()
            .unwrap_or("")
            .to_string(),
        stop_sequence: delta["delta"]["stop_sequence"].as_str().map(str::to_string),
        text,
    }
}

async fn run_ollama(mode: Mode, stream: bool) -> Report {
    let app = script_app(&mode.script());
    let r = post(&app, OLLAMA_CHAT, &ollama_body(mode, stream)).await;
    let label = format!("ollama {mode:?} stream={stream}");
    assert_eq!(r.status, StatusCode::OK, "{label}: {}", r.text);

    if !stream {
        let v: Value = serde_json::from_str(&r.text).unwrap();
        assert_eq!(v["done"], true, "{label}: not done: {v}");
        return Report {
            usage: Usage {
                prompt: u64_of(&v, "prompt_eval_count", &label),
                completion: u64_of(&v, "eval_count", &label),
                total: None,
            },
            reason: v["done_reason"].as_str().unwrap_or("").to_string(),
            stop_sequence: None,
            text: v["message"]["content"].as_str().unwrap_or("").to_string(),
        };
    }

    assert!(
        r.ctype.starts_with("application/x-ndjson"),
        "{label}: content-type = {}",
        r.ctype
    );
    let lines = ndjson_lines(&r.text);
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true, "{label}: last line not done: {last}");
    let mut text = String::new();
    for l in &lines[..lines.len() - 1] {
        assert_eq!(l["done"], false, "{label}: early done line: {l}");
        text.push_str(l["message"]["content"].as_str().unwrap_or(""));
    }
    Report {
        usage: Usage {
            prompt: u64_of(last, "prompt_eval_count", &label),
            completion: u64_of(last, "eval_count", &label),
            total: None,
        },
        reason: last["done_reason"].as_str().unwrap_or("").to_string(),
        stop_sequence: None,
        text,
    }
}

// ---------------------------------------------------------------------------
// 1. usage 不変条件 (3 API x stream/非 stream) と API 間一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_invariants_hold_across_three_apis_stream_and_nonstream() {
    for mode in MODES {
        let oa_ns = run_openai(mode, false, None).await;
        let oa_st = run_openai(mode, true, Some(true)).await;
        let an_ns = run_anthropic(mode, false).await;
        let an_st = run_anthropic(mode, true).await;
        let ol_ns = run_ollama(mode, false).await;
        let ol_st = run_ollama(mode, true).await;

        for (label, rep) in [
            ("openai ns", &oa_ns),
            ("openai st", &oa_st),
            ("anthropic ns", &an_ns),
            ("anthropic st", &an_st),
            ("ollama ns", &ol_ns),
            ("ollama st", &ol_st),
        ] {
            rep.usage.check(&format!("{mode:?} {label}"));
            assert_eq!(
                rep.usage.completion,
                mode.generated(),
                "{mode:?} {label}: completion != generated tokens"
            );
        }

        // 同一会話・同一生成で prompt/completion が 3 API で一致する。
        let want_prompt = oa_ns.usage.prompt;
        let want_completion = mode.generated();
        for (label, rep) in [
            ("anthropic ns", &an_ns),
            ("ollama ns", &ol_ns),
            ("openai st", &oa_st),
            ("anthropic st", &an_st),
            ("ollama st", &ol_st),
        ] {
            assert_eq!(
                rep.usage.prompt, want_prompt,
                "{mode:?} {label}: prompt != openai prompt"
            );
            assert_eq!(
                rep.usage.completion, want_completion,
                "{mode:?} {label}: completion != generated"
            );
        }

        // ストリームと非ストリームの usage は同一。
        assert_eq!(
            oa_ns.usage, oa_st.usage,
            "{mode:?}: openai stream usage differs"
        );
        assert_eq!(
            an_ns.usage, an_st.usage,
            "{mode:?}: anthropic stream usage differs"
        );
        assert_eq!(
            ol_ns.usage, ol_st.usage,
            "{mode:?}: ollama stream usage differs"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. finish_reason / stop_reason / done_reason パリティ (stream/非 stream)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn finish_reason_parity_across_three_apis_stream_and_nonstream() {
    for mode in MODES {
        let (want_an, want_seq) = mode.anthropic_stop();

        for stream in [false, true] {
            let oa = run_openai(mode, stream, if stream { Some(true) } else { None }).await;
            let an = run_anthropic(mode, stream).await;
            let ol = run_ollama(mode, stream).await;

            assert_eq!(
                oa.reason,
                mode.openai_finish(),
                "{mode:?} stream={stream}: openai finish_reason"
            );
            assert_eq!(
                an.reason, want_an,
                "{mode:?} stream={stream}: anthropic stop_reason"
            );
            assert_eq!(
                an.stop_sequence.as_deref(),
                want_seq,
                "{mode:?} stream={stream}: anthropic stop_sequence"
            );
            assert_eq!(
                ol.reason,
                mode.ollama_done(),
                "{mode:?} stream={stream}: ollama done_reason"
            );

            // OpenAI / Ollama の "stop" と Anthropic の "end_turn"/"stop_sequence"
            // は同じ終端事象を表す。
            if mode.openai_finish() == "stop" {
                assert!(
                    matches!(an.reason.as_str(), "end_turn" | "stop_sequence"),
                    "{mode:?} stream={stream}: anthropic reason {} is not a stop variant",
                    an.reason
                );
            }

            // 本文は 3 API で同一 (stop 列は送出されない)。
            assert_eq!(
                oa.text,
                mode.emitted_text(),
                "{mode:?} stream={stream}: openai text"
            );
            assert_eq!(
                an.text,
                mode.emitted_text(),
                "{mode:?} stream={stream}: anthropic text"
            );
            assert_eq!(
                ol.text,
                mode.emitted_text(),
                "{mode:?} stream={stream}: ollama text"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. OpenAI stream_options.include_usage true/false/未指定
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_include_usage_true_false_omitted_contract() {
    for mode in MODES {
        let label = format!("{mode:?}");

        // true: usage chunk はちょうど 1 個、choices は空、[DONE] 直前、
        // 他の chunk は usage: null。
        let app = script_app(&mode.script());
        let on = post(&app, CHAT, &openai_body(mode, true, Some(true))).await;
        assert_eq!(on.status, StatusCode::OK, "{label}: {}", on.text);
        let chunks = sse_chunks(&on.text);
        let usage_chunks: Vec<&Value> = chunks.iter().filter(|c| c["usage"].is_object()).collect();
        assert_eq!(
            usage_chunks.len(),
            1,
            "{label}: usage chunk count: {}",
            on.text
        );
        let last = chunks.last().unwrap();
        assert!(
            last["usage"].is_object(),
            "{label}: last chunk is not usage"
        );
        assert_eq!(
            last["choices"],
            json!([]),
            "{label}: usage chunk choices not empty"
        );
        for c in &chunks[..chunks.len() - 1] {
            assert_eq!(
                c.get("usage"),
                Some(&Value::Null),
                "{label}: non-final chunk usage is not null: {c}"
            );
        }
        assert!(
            on.text.trim_end().ends_with("data: [DONE]"),
            "{label}: stream does not end with [DONE]"
        );
        // true の usage は同じ本文の非ストリーム usage と一致する。
        let ns = run_openai(mode, false, None).await;
        assert_eq!(
            openai_usage(usage_chunks[0], &label),
            ns.usage,
            "{label}: include_usage usage != non-stream usage"
        );

        // false / 未指定: usage キー自体を出さず、chunk 本数も等しい。
        let mut counts = Vec::new();
        for inc in [Some(false), None] {
            let app = script_app(&mode.script());
            let off = post(&app, CHAT, &openai_body(mode, true, inc)).await;
            assert_eq!(
                off.status,
                StatusCode::OK,
                "{label} inc={inc:?}: {}",
                off.text
            );
            assert!(
                !off.text.contains("\"usage\""),
                "{label} inc={inc:?}: usage key emitted:\n{}",
                off.text
            );
            let off_chunks = sse_chunks(&off.text);
            assert!(off_chunks.len() >= 2, "{label} inc={inc:?}: too few chunks");
            assert!(
                off_chunks.iter().all(|c| c.get("usage").is_none()),
                "{label} inc={inc:?}: usage key present"
            );
            counts.push(off_chunks.len());
        }
        assert_eq!(
            counts[0], counts[1],
            "{label}: false and omitted differ in chunk count"
        );
        // true は usage chunk 1 個ぶんだけ多い。
        assert_eq!(
            chunks.len(),
            counts[0] + 1,
            "{label}: include_usage=true adds more than one chunk"
        );
    }
}

// ---------------------------------------------------------------------------
// 4a. seed 境界値
// ---------------------------------------------------------------------------

fn chat_seed_body(seed: Value) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "seed": seed,
    })
}

#[tokio::test]
async fn seed_boundaries_are_panic_free_and_deterministic() {
    // 有効な i64 境界はすべて 200 で決定的。
    for seed in [json!(0), json!(-1), json!(i64::MAX), json!(i64::MIN)] {
        let app = script_app(&[5, 6, 7, 8, 9, 10, 11, 12]);
        let a = post(&app, CHAT, &chat_seed_body(seed.clone())).await;
        assert_eq!(a.status, StatusCode::OK, "seed={seed}: {}", a.text);
        let av: Value = serde_json::from_str(&a.text).unwrap();
        let text_a = av["choices"][0]["message"]["content"].as_str().unwrap();

        // 同一 seed を別 Engine でもう一度: 本文が一致する (決定的)。
        let app2 = script_app(&[5, 6, 7, 8, 9, 10, 11, 12]);
        let b = post(&app2, CHAT, &chat_seed_body(seed.clone())).await;
        assert_eq!(b.status, StatusCode::OK, "seed={seed}: {}", b.text);
        let bv: Value = serde_json::from_str(&b.text).unwrap();
        assert_eq!(
            text_a, bv["choices"][0]["message"]["content"],
            "seed={seed}: same seed produced different text"
        );
        // usage 不変条件も保たれる。
        openai_usage(&av, &format!("seed={seed}")).check(&format!("seed={seed}"));
    }

    // u64::MAX (i64 範囲外) と文字列は param 付き 400、panic/500 は無い。
    for (label, seed) in [
        ("u64 overflow", json!(u64::MAX)),
        ("string", json!("7")),
        ("float", json!(7.5)),
        ("bool", json!(true)),
        ("array", json!([7])),
        ("object", json!({"v": 7})),
    ] {
        let app = script_app(&[5, 6, 7, 8, 9, 10, 11, 12]);
        let r = post(&app, CHAT, &chat_seed_body(seed.clone())).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text);
        let v: Value = serde_json::from_str(&r.text).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
        assert_eq!(v["error"]["param"], "seed", "{label}: {v}");
        assert!(v["choices"].is_null(), "{label}: 400 leaked choices: {v}");
    }
}

// ---------------------------------------------------------------------------
// 4b. response_format 境界
// ---------------------------------------------------------------------------

fn chat_format_body(fmt: Value) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "response_format": fmt,
    })
}

fn assert_error_envelope(v: &Value, label: &str) {
    let err = v
        .get("error")
        .unwrap_or_else(|| panic!("{label}: no error: {v}"));
    assert!(err.is_object(), "{label}: error is not an object: {v}");
    assert_eq!(err["type"], "invalid_request_error", "{label}: {v}");
    assert!(err["code"].is_null(), "{label}: code not null: {v}");
    let param = err["param"].as_str().unwrap_or_default();
    assert!(!param.is_empty(), "{label}: empty param: {v}");
    let msg = err["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "{label}: empty message: {v}");
    for leak in ["panicked", "unwrap()", "src/", "backtrace"] {
        assert!(
            !msg.contains(leak),
            "{label}: internal leak in message: {msg}"
        );
    }
}

#[tokio::test]
async fn response_format_variants_are_panic_free() {
    // 受理される形は 200 で決定的。
    for (label, fmt) in [
        ("text", json!({"type": "text"})),
        ("json_object", json!({"type": "json_object"})),
        ("null", Value::Null),
    ] {
        let app = script_app(&[5, 6, 7, 8, 9, 10, 11, 12]);
        let a = post(&app, CHAT, &chat_format_body(fmt.clone())).await;
        assert_eq!(a.status, StatusCode::OK, "{label}: {}", a.text);
        let av: Value = serde_json::from_str(&a.text).unwrap();
        let text_a = av["choices"][0]["message"]["content"].as_str().unwrap();

        let app2 = script_app(&[5, 6, 7, 8, 9, 10, 11, 12]);
        let b = post(&app2, CHAT, &chat_format_body(fmt.clone())).await;
        assert_eq!(b.status, StatusCode::OK, "{label}: {}", b.text);
        let bv: Value = serde_json::from_str(&b.text).unwrap();
        assert_eq!(
            text_a, bv["choices"][0]["message"]["content"],
            "{label}: non-deterministic text"
        );
        openai_usage(&av, label).check(label);
    }

    // 未知 type / 壊れた object / 非オブジェクトは param 付き 400。
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "unknown type",
            json!({"type": "yaml"}),
            "response_format.type",
        ),
        ("empty object", json!({}), "response_format.type"),
        ("type is number", json!({"type": 7}), "response_format.type"),
        (
            "type is null",
            json!({"type": null}),
            "response_format.type",
        ),
        ("string form", json!("json_object"), "response_format.type"),
        (
            "array form",
            json!([{"type": "json_object"}]),
            "response_format.type",
        ),
        (
            "json_schema missing body",
            json!({"type": "json_schema"}),
            "response_format.json_schema",
        ),
    ];
    for (label, fmt, want_param) in cases {
        let app = script_app(&[5, 6, 7, 8, 9, 10, 11, 12]);
        let r = post(&app, CHAT, &chat_format_body(fmt)).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text);
        let v: Value = serde_json::from_str(&r.text).unwrap();
        assert_error_envelope(&v, label);
        assert_eq!(v["error"]["param"], want_param, "{label}: {v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("response_format"),
            "{label}: message: {v}"
        );
    }
}
