//! Task 3829: token usage counts agree across API styles, stream and non-stream.
//!
//! The response formatters live in `crates/denno-server`
//! (`openai.rs` for `/v1/chat/completions` and `/v1/completions`, `lib.rs`
//! `message_json` for `/v1/messages`, `ollama.rs` for `/api/chat` and
//! `/api/generate`). `denno serve` is `denno_server::run`, so it uses exactly
//! these paths; `serve-flash` is a separate decoder and is out of scope.
//!
//! This file drives a **scripted token source** (`ScriptModel`: one fixed token
//! per forward) through every style and stream mode and pins:
//!
//! 1. `prompt + completion = total` wherever the style has `total_tokens`
//!    (OpenAI). Anthropic/Ollama have no total field.
//! 2. `completion_tokens` equals the number of tokens the model actually
//!    generated. The stop token / EOS is counted once and never appears in the
//!    emitted text (no double counting).
//! 3. Cached/reused prompt tokens never exceed prompt tokens and decompose the
//!    prompt (`cache_read + cache_creation = input`, Anthropic convention).
//! 4. The final streamed usage equals the non-stream usage for the same
//!    request (same script, fresh engine).
//! 5. The same conversation reports the same prompt/completion counts in every
//!    chat style; the same raw prompt reports the same counts in the two raw
//!    styles.
//!
//! Three terminal modes: normal EOS, `max_tokens`, client stop string. A
//! fourth test covers a client that drops the stream mid-generation (the
//! canceled run must not be counted as completed and a later request on the
//! same engine must still report consistent usage).
//!
//! CPU only: dummy tokenizer + `ScriptModel`, loopback `tower::oneshot`, no
//! sockets, no model files.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_engine, dummy_tokenizer, ScriptModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";
const MESSAGES: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";
const OLLAMA_GENERATE: &str = "/api/generate";

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn app_with(engine: Engine) -> (Router, Arc<AppState>) {
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(std::sync::Mutex::new(engine));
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
    (denno_server::router(state.clone()), state)
}

/// Fresh engine whose model replays `script` one token per forward.
fn script_app(script: Vec<u32>) -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, 0)),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
    app_with(engine).0
}

/// Fresh engine with the deterministic dummy model (stateless, cache friendly).
fn dummy_app() -> (Router, Arc<AppState>) {
    app_with(dummy_engine(MODEL, None).unwrap())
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

/// Normalized usage counts. Fields a style does not have are `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Counts {
    prompt: u64,
    completion: u64,
    total: Option<u64>,
    cache_read: Option<u64>,
    cache_creation: Option<u64>,
}

impl Counts {
    /// Invariants that hold for every style.
    fn check(&self, label: &str) {
        if let Some(t) = self.total {
            assert_eq!(
                t,
                self.prompt + self.completion,
                "{label}: total != prompt + completion ({self:?})"
            );
        }
        if let (Some(read), Some(created)) = (self.cache_read, self.cache_creation) {
            assert!(
                read <= self.prompt,
                "{label}: cached prompt tokens ({read}) exceed prompt tokens ({})",
                self.prompt
            );
            assert_eq!(
                read + created,
                self.prompt,
                "{label}: cache_read + cache_creation != prompt ({self:?})"
            );
        }
    }
}

fn openai_counts(v: &Value, label: &str) -> Counts {
    let u = &v["usage"];
    assert!(u.is_object(), "{label}: usage is not an object: {v}");
    let n = |k: &str| {
        u[k].as_u64()
            .unwrap_or_else(|| panic!("{label}: usage.{k} is not an integer: {u}"))
    };
    Counts {
        prompt: n("prompt_tokens"),
        completion: n("completion_tokens"),
        total: Some(n("total_tokens")),
        cache_read: None,
        cache_creation: None,
    }
}

fn anthropic_counts(v: &Value, label: &str) -> Counts {
    let u = &v["usage"];
    assert!(u.is_object(), "{label}: usage is not an object: {v}");
    let n = |k: &str| {
        u[k].as_u64()
            .unwrap_or_else(|| panic!("{label}: usage.{k} is not an integer: {u}"))
    };
    Counts {
        prompt: n("input_tokens"),
        completion: n("output_tokens"),
        total: None,
        cache_read: Some(n("cache_read_input_tokens")),
        cache_creation: Some(n("cache_creation_input_tokens")),
    }
}

fn ollama_counts(v: &Value, label: &str) -> Counts {
    let n = |k: &str| {
        v[k].as_u64()
            .unwrap_or_else(|| panic!("{label}: {k} is not an integer: {v}"))
    };
    Counts {
        prompt: n("prompt_eval_count"),
        completion: n("eval_count"),
        total: None,
        cache_read: None,
        cache_creation: None,
    }
}

fn ndjson_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("NDJSON line is not JSON"))
        .collect()
}

// ---------------------------------------------------------------------------
// scripted generation
// ---------------------------------------------------------------------------

/// Tokens the scripted model generates, by terminal mode.
///
/// `ScriptModel` emits `script[0]`, `script[1]`, ... one per decode step. The
/// dummy tokenizer (WordLevel) decodes `[t5,t6,...]` to `"t5 t6 ..."`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// EOS after seven text tokens. Completion counts the EOS token too.
    Eos,
    /// `max_tokens = 2`.
    MaxTokens,
    /// Client stop string `t7`: the stop token is generated (counted once) but
    /// not emitted.
    StopString,
    /// `max_tokens = 0`: prefill only, nothing generated.
    Zero,
    /// The stop string is the very first generated token.
    StopFirst,
    /// A two-token stop string (`t6 t7`): both tokens are counted once.
    MultiStop,
}

const MODES: [Mode; 3] = [Mode::Eos, Mode::MaxTokens, Mode::StopString];
const EDGE_MODES: [Mode; 3] = [Mode::Zero, Mode::StopFirst, Mode::MultiStop];

impl Mode {
    fn script(self) -> Vec<u32> {
        // t5..t11 then EOS (12). Long enough for every mode.
        vec![5, 6, 7, 8, 9, 10, 11, 12]
    }

    fn max_tokens(self) -> u64 {
        match self {
            Mode::Eos => 32,
            Mode::MaxTokens => 2,
            Mode::StopString => 32,
            Mode::Zero => 0,
            Mode::StopFirst | Mode::MultiStop => 32,
        }
    }

    fn stop(self) -> &'static [&'static str] {
        match self {
            Mode::StopString => &["t7"],
            Mode::StopFirst => &["t5"],
            Mode::MultiStop => &["t6 t7"],
            _ => &[],
        }
    }

    /// Text actually emitted on the wire.
    fn emitted_text(self) -> &'static str {
        match self {
            Mode::Eos => "t5 t6 t7 t8 t9 t10 t11",
            Mode::MaxTokens => "t5 t6",
            // The stop string `t7` is cut; the separator before it was already
            // sent, so the text ends with a space.
            Mode::StopString => "t5 t6 ",
            Mode::Zero | Mode::StopFirst => "",
            // `t6` is held back as a prefix of the two-token stop string, so
            // only `t5 ` is emitted.
            Mode::MultiStop => "t5 ",
        }
    }

    /// Tokens generated (EOS / stop token included exactly once).
    fn generated(self) -> u64 {
        match self {
            Mode::Eos => 8,
            Mode::MaxTokens => 2,
            Mode::StopString => 3,
            Mode::Zero => 0,
            Mode::StopFirst => 1,
            Mode::MultiStop => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    OpenAiChat,
    OpenAiCompletions,
    Anthropic,
    OllamaChat,
    OllamaGenerate,
}

const STYLES: [Style; 5] = [
    Style::OpenAiChat,
    Style::OpenAiCompletions,
    Style::Anthropic,
    Style::OllamaChat,
    Style::OllamaGenerate,
];

impl Style {
    fn label(self) -> &'static str {
        match self {
            Style::OpenAiChat => "openai-chat",
            Style::OpenAiCompletions => "openai-completions",
            Style::Anthropic => "anthropic",
            Style::OllamaChat => "ollama-chat",
            Style::OllamaGenerate => "ollama-generate",
        }
    }

    /// Chat styles share a conversation; the two raw styles share a raw prompt.
    fn is_chat(self) -> bool {
        matches!(
            self,
            Style::OpenAiChat | Style::Anthropic | Style::OllamaChat
        )
    }

    fn is_raw(self) -> bool {
        matches!(self, Style::OpenAiCompletions | Style::OllamaGenerate)
    }

    fn body(self, mode: Mode, stream: bool) -> Value {
        let max = mode.max_tokens();
        match self {
            Style::OpenAiChat => {
                let mut b = json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "t0"}],
                    "temperature": 0.0,
                    "max_tokens": max,
                    "stream": stream,
                });
                if !mode.stop().is_empty() {
                    b["stop"] = json!(mode.stop());
                }
                if stream {
                    b["stream_options"] = json!({"include_usage": true});
                }
                b
            }
            Style::OpenAiCompletions => {
                let mut b = json!({
                    "model": MODEL,
                    "prompt": "t0",
                    "temperature": 0.0,
                    "max_tokens": max,
                    "stream": stream,
                });
                if !mode.stop().is_empty() {
                    b["stop"] = json!(mode.stop());
                }
                if stream {
                    b["stream_options"] = json!({"include_usage": true});
                }
                b
            }
            Style::Anthropic => {
                let mut b = json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "t0"}],
                    "temperature": 0.0,
                    "max_tokens": max,
                    "stream": stream,
                });
                if !mode.stop().is_empty() {
                    b["stop_sequences"] = json!(mode.stop());
                }
                b
            }
            Style::OllamaChat => {
                let mut opts = json!({"temperature": 0.0, "num_predict": max});
                if !mode.stop().is_empty() {
                    opts["stop"] = json!(mode.stop());
                }
                json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "t0"}],
                    "stream": stream,
                    "options": opts,
                })
            }
            Style::OllamaGenerate => {
                let mut opts = json!({"temperature": 0.0, "num_predict": max});
                if !mode.stop().is_empty() {
                    opts["stop"] = json!(mode.stop());
                }
                json!({
                    "model": MODEL,
                    "prompt": "t0",
                    "raw": true,
                    "stream": stream,
                    "options": opts,
                })
            }
        }
    }

    fn uri(self) -> &'static str {
        match self {
            Style::OpenAiChat => CHAT,
            Style::OpenAiCompletions => COMPLETIONS,
            Style::Anthropic => MESSAGES,
            Style::OllamaChat => OLLAMA_CHAT,
            Style::OllamaGenerate => OLLAMA_GENERATE,
        }
    }
}

/// Run one request on a fresh engine and return `(counts, emitted text)`.
async fn run_one(style: Style, mode: Mode, stream: bool) -> (Counts, String) {
    let app = script_app(mode.script());
    let body = style.body(mode, stream);
    let r = post(&app, style.uri(), &body).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "{} {mode:?} stream={stream}: {}",
        style.label(),
        r.text
    );
    let label = format!("{} {mode:?} stream={stream}", style.label());

    match (style, stream) {
        (Style::OpenAiChat, false) => {
            let v: Value = serde_json::from_str(&r.text).unwrap();
            let text = v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            (openai_counts(&v, &label), text)
        }
        (Style::OpenAiChat, true) => {
            assert!(
                r.ctype.starts_with("text/event-stream"),
                "{label}: {}",
                r.text
            );
            let chunks = sse_chunks(&r.text);
            let usage = chunks
                .iter()
                .find(|c| c["usage"].is_object())
                .unwrap_or_else(|| panic!("{label}: no usage chunk: {}", r.text));
            let mut text = String::new();
            for c in &chunks {
                if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(t);
                }
            }
            (openai_counts(usage, &label), text)
        }
        (Style::OpenAiCompletions, false) => {
            let v: Value = serde_json::from_str(&r.text).unwrap();
            let text = v["choices"][0]["text"].as_str().unwrap_or("").to_string();
            (openai_counts(&v, &label), text)
        }
        (Style::OpenAiCompletions, true) => {
            assert!(
                r.ctype.starts_with("text/event-stream"),
                "{label}: {}",
                r.text
            );
            let chunks = sse_chunks(&r.text);
            let usage = chunks
                .iter()
                .find(|c| c["usage"].is_object())
                .unwrap_or_else(|| panic!("{label}: no usage chunk: {}", r.text));
            let mut text = String::new();
            for c in &chunks {
                if let Some(t) = c["choices"][0]["text"].as_str() {
                    text.push_str(t);
                }
            }
            (openai_counts(usage, &label), text)
        }
        (Style::Anthropic, false) => {
            let v: Value = serde_json::from_str(&r.text).unwrap();
            let text = v["content"][0]["text"].as_str().unwrap_or("").to_string();
            (anthropic_counts(&v, &label), text)
        }
        (Style::Anthropic, true) => {
            assert!(
                r.ctype.starts_with("text/event-stream"),
                "{label}: {}",
                r.text
            );
            let frames = sse_events(&r.text);
            let start = frames
                .iter()
                .find(|(t, _)| t == "message_start")
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("{label}: no message_start"));
            let delta = frames
                .iter()
                .find(|(t, _)| t == "message_delta")
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("{label}: no message_delta"));
            let su = &start["message"]["usage"];
            assert_eq!(su["output_tokens"], 0, "{label}: message_start output != 0");
            let mut counts = anthropic_counts(&start["message"], &label);
            counts.completion = delta["usage"]["output_tokens"]
                .as_u64()
                .unwrap_or_else(|| panic!("{label}: message_delta output is not int: {delta}"));
            let mut text = String::new();
            for (t, ev) in &frames {
                if t == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
                    text.push_str(ev["delta"]["text"].as_str().unwrap_or(""));
                }
            }
            (counts, text)
        }
        (Style::OllamaChat, false) => {
            let v: Value = serde_json::from_str(&r.text).unwrap();
            assert_eq!(v["done"], true, "{label}: non-stream not done: {v}");
            let text = v["message"]["content"].as_str().unwrap_or("").to_string();
            (ollama_counts(&v, &label), text)
        }
        (Style::OllamaChat, true) => {
            assert!(
                r.ctype.starts_with("application/x-ndjson"),
                "{label}: {}",
                r.text
            );
            let lines = ndjson_lines(&r.text);
            let last = lines.last().unwrap();
            assert_eq!(last["done"], true, "{label}: last line not done: {last}");
            let mut text = String::new();
            for l in &lines[..lines.len() - 1] {
                assert_eq!(l["done"], false, "{label}: early done line: {l}");
                text.push_str(l["message"]["content"].as_str().unwrap_or(""));
            }
            (ollama_counts(last, &label), text)
        }
        (Style::OllamaGenerate, false) => {
            let v: Value = serde_json::from_str(&r.text).unwrap();
            assert_eq!(v["done"], true, "{label}: non-stream not done: {v}");
            let text = v["response"].as_str().unwrap_or("").to_string();
            (ollama_counts(&v, &label), text)
        }
        (Style::OllamaGenerate, true) => {
            assert!(
                r.ctype.starts_with("application/x-ndjson"),
                "{label}: {}",
                r.text
            );
            let lines = ndjson_lines(&r.text);
            let last = lines.last().unwrap();
            assert_eq!(last["done"], true, "{label}: last line not done: {last}");
            let mut text = String::new();
            for l in &lines[..lines.len() - 1] {
                assert_eq!(l["done"], false, "{label}: early done line: {l}");
                text.push_str(l["response"].as_str().unwrap_or(""));
            }
            (ollama_counts(last, &label), text)
        }
    }
}

// ---------------------------------------------------------------------------
// 1. every style / stream / terminal mode: counts are correct and consistent
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_counts_are_correct_in_every_style_and_mode() {
    for mode in MODES {
        for style in STYLES {
            let (ns, ns_text) = run_one(style, mode, false).await;
            let (st, st_text) = run_one(style, mode, true).await;
            let label = format!("{} {mode:?}", style.label());

            ns.check(&label);
            st.check(&label);

            // The completion count is the number of tokens the model generated
            // (EOS / stop token included once).
            assert_eq!(
                ns.completion,
                mode.generated(),
                "{label}: non-stream completion != generated tokens"
            );
            assert_eq!(
                st.completion,
                mode.generated(),
                "{label}: stream completion != generated tokens"
            );

            // Stop text / EOS is not emitted, so it is not counted twice.
            assert_eq!(ns_text, mode.emitted_text(), "{label}: non-stream text");
            assert_eq!(st_text, mode.emitted_text(), "{label}: stream text");

            // Final streamed usage equals non-stream usage.
            assert_eq!(ns, st, "{label}: stream usage != non-stream usage");
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. edge terminal cases: max_tokens=0, stop at first token, multi-token stop
// ---------------------------------------------------------------------------

#[tokio::test]
async fn edge_terminal_cases_keep_counts_consistent() {
    for mode in EDGE_MODES {
        for style in STYLES {
            // Ollama treats `num_predict: 0` as "unspecified", so the zero-token
            // case cannot be expressed there. That is an intentional Ollama API
            // difference, not a usage mismatch.
            if mode == Mode::Zero && matches!(style, Style::OllamaChat | Style::OllamaGenerate) {
                continue;
            }
            let (ns, ns_text) = run_one(style, mode, false).await;
            let (st, st_text) = run_one(style, mode, true).await;
            let label = format!("{} {mode:?}", style.label());

            ns.check(&label);
            st.check(&label);
            assert_eq!(ns.completion, mode.generated(), "{label}: non-stream");
            assert_eq!(st.completion, mode.generated(), "{label}: stream");
            assert_eq!(ns_text, mode.emitted_text(), "{label}: non-stream text");
            assert_eq!(st_text, mode.emitted_text(), "{label}: stream text");
            assert_eq!(ns, st, "{label}: stream usage != non-stream usage");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. cross-style parity for the same request
// ---------------------------------------------------------------------------

#[tokio::test]
async fn same_request_reports_the_same_counts_in_every_style() {
    for mode in MODES {
        let mut chat: Vec<(Style, Counts)> = Vec::new();
        let mut raw: Vec<(Style, Counts)> = Vec::new();
        let mut all_completion: Vec<(Style, u64)> = Vec::new();
        for style in STYLES {
            let (ns, _) = run_one(style, mode, false).await;
            if style.is_chat() {
                chat.push((style, ns));
            }
            if style.is_raw() {
                raw.push((style, ns));
            }
            all_completion.push((style, ns.completion));
        }

        // Completion is the same generated token count everywhere.
        let want = mode.generated();
        for (style, c) in &all_completion {
            assert_eq!(
                *c,
                want,
                "{mode:?}: {} completion differs from {want}",
                style.label()
            );
        }

        // Chat styles build the same prompt from the same conversation.
        let (first_style, first) = &chat[0];
        for (style, c) in &chat[1..] {
            assert_eq!(
                c.prompt,
                first.prompt,
                "{mode:?}: {} prompt {} != {} prompt {}",
                style.label(),
                c.prompt,
                first_style.label(),
                first.prompt
            );
        }

        // Raw styles build the same prompt from the same raw text.
        let (first_style, first) = &raw[0];
        for (style, c) in &raw[1..] {
            assert_eq!(
                c.prompt,
                first.prompt,
                "{mode:?}: {} prompt {} != {} prompt {}",
                style.label(),
                c.prompt,
                first_style.label(),
                first.prompt
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. cached prefix: cached tokens never exceed the prompt, and stream agrees
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cached_prefix_counts_are_bounded_and_stream_matches_non_stream() {
    let (app, _state) = dummy_app();

    // Cold request: no prefix reuse.
    let cold = post(
        &app,
        MESSAGES,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "temperature": 0.0,
            "max_tokens": 32,
        }),
    )
    .await;
    assert_eq!(cold.status, StatusCode::OK, "{}", cold.text);
    let cold_v: Value = serde_json::from_str(&cold.text).unwrap();
    let cold_counts = anthropic_counts(&cold_v, "cold");
    cold_counts.check("cold");
    assert_eq!(
        cold_counts.cache_read,
        Some(0),
        "cold request reused a prefix"
    );

    // Warm stream request: prefix reuse reported in message_start.
    let warm_stream = post(
        &app,
        MESSAGES,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": true,
        }),
    )
    .await;
    assert_eq!(warm_stream.status, StatusCode::OK, "{}", warm_stream.text);
    let frames = sse_events(&warm_stream.text);
    let start = frames
        .iter()
        .find(|(t, _)| t == "message_start")
        .map(|(_, v)| v)
        .unwrap();
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .map(|(_, v)| v)
        .unwrap();
    let mut stream_counts = anthropic_counts(&start["message"], "warm stream");
    stream_counts.completion = delta["usage"]["output_tokens"].as_u64().unwrap();
    stream_counts.check("warm stream");
    let read = stream_counts.cache_read.unwrap();
    assert!(
        read > 0,
        "warm stream did not reuse a prefix: {stream_counts:?}"
    );
    assert!(read <= stream_counts.prompt, "cached > prompt");

    // Warm non-stream request: same prompt, same reuse decomposition.
    let warm_ns = post(
        &app,
        MESSAGES,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "temperature": 0.0,
            "max_tokens": 32,
        }),
    )
    .await;
    assert_eq!(warm_ns.status, StatusCode::OK, "{}", warm_ns.text);
    let warm_ns_v: Value = serde_json::from_str(&warm_ns.text).unwrap();
    let ns_counts = anthropic_counts(&warm_ns_v, "warm non-stream");
    ns_counts.check("warm non-stream");

    assert_eq!(
        ns_counts.prompt, stream_counts.prompt,
        "warm stream/non-stream prompt differs"
    );
    assert_eq!(
        ns_counts.cache_read, stream_counts.cache_read,
        "warm stream/non-stream cache_read differs"
    );
    assert_eq!(
        ns_counts.cache_creation, stream_counts.cache_creation,
        "warm stream/non-stream cache_creation differs"
    );

    // OpenAI has no cached counter, but its prompt must still equal the
    // Anthropic total prompt for the same conversation.
    let oa = post(
        &app,
        CHAT,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "temperature": 0.0,
            "max_tokens": 32,
        }),
    )
    .await;
    assert_eq!(oa.status, StatusCode::OK, "{}", oa.text);
    let oa_v: Value = serde_json::from_str(&oa.text).unwrap();
    let oa_counts = openai_counts(&oa_v, "openai warm");
    oa_counts.check("openai warm");
    assert_eq!(
        oa_counts.prompt, ns_counts.prompt,
        "OpenAI prompt_tokens != Anthropic input_tokens for the same conversation"
    );
}

// ---------------------------------------------------------------------------
// 4. client cancel: the run is not counted as completed, later usage is sane
// ---------------------------------------------------------------------------

#[tokio::test]
async fn client_cancel_does_not_report_bogus_usage() {
    // Long script with no EOS so the stream cannot finish before we drop it.
    let script: Vec<u32> = (0..300).map(|i| 5 + (i % 7) as u32).collect();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, 0)),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
    let (app, state) = app_with(engine);

    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "t0"}],
                "temperature": 0.0,
                "max_tokens": 300,
                "stream": true,
                "stream_options": {"include_usage": true},
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Drop the body without reading it: the client is gone.
    drop(resp);

    // The scheduler must abort the run and release its slot.
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            break;
        }
        if Instant::now() >= deadline {
            panic!(
                "canceled run not reclaimed: in_flight={} pending={}",
                state.scheduler.in_flight(),
                state.scheduler.pending()
            );
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let stats = state.scheduler.stats();
    assert!(
        stats.aborted_disconnected >= 1,
        "canceled run not counted as disconnected: {stats:?}"
    );

    // A later request on the same engine still reports consistent usage.
    let after = post(
        &app,
        CHAT,
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "temperature": 0.0,
            "max_tokens": 3,
        }),
    )
    .await;
    assert_eq!(after.status, StatusCode::OK, "{}", after.text);
    let v: Value = serde_json::from_str(&after.text).unwrap();
    let counts = openai_counts(&v, "after cancel");
    counts.check("after cancel");
    assert_eq!(
        counts.completion, 3,
        "after cancel completion != max_tokens"
    );
    assert!(counts.prompt > 0, "after cancel prompt is zero");
}
