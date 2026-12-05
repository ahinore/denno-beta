//! task 4299: chat template / system prompt / multimodal rejection / usage
//! accounting audit across the three wire protocols.
//!
//! Scope (all real loopback through `denno_server::router`, no sockets):
//!
//! - OpenAI `/v1/chat/completions` and `/v1/completions`
//! - Anthropic `/v1/messages`
//! - Ollama `/api/chat` and `/api/generate`
//!
//! What is pinned here:
//!
//! 1. Request normalization: multiple system messages (OpenAI
//!    `system`+`developer`, Anthropic `system` block array, Ollama `system`
//!    role), empty assistant/user content, alternating *and* consecutive
//!    same-role messages, and content arrays (`[{type:"text",text:...}]`) vs a
//!    plain string all reach the engine without a 5xx / panic and keep the
//!    token accounting consistent.
//! 2. Unsupported content blocks:
//!    - Anthropic rejects `image` (base64 source), unknown `type` and a
//!      `system` role inside `messages[]` with a clean
//!      `400 {"type":"error","error":{"type":"invalid_request_error",...}}`.
//!    - OpenAI default contract silently drops non-text parts (200, documented
//!      in `docs/api.md` / `openai_messages_edge_1614.rs`); the opt-in
//!      `DENNO_OPENAI_STRICT_CONTENT=1` gate rejects them with the OpenAI
//!      `400 {"error":{...}}` envelope.
//!    - Ollama accepts-and-ignores `images` / image parts (200, documented in
//!      `ollama_chat_multiturn_3126.rs`) and rejects an unknown role with the
//!      Ollama `400 {"error": "..."}` envelope.
//!    None of these paths may return 5xx or panic.
//! 3. `usage` accounting: `prompt_tokens`/`completion_tokens`/`total_tokens`
//!    (OpenAI), `input_tokens`/`output_tokens` (Anthropic),
//!    `prompt_eval_count`/`eval_count` (Ollama) are non-zero for a non-empty
//!    prompt, `total == prompt + completion` where the field exists, and the
//!    streamed usage equals the non-stream usage for the same request.
//!
//! Determinism: a scripted model (`ScriptModel`, one fixed token per forward)
//! makes the generated-token count exact (`[5,6,7,EOS]` -> 4). CPU only, dummy
//! tokenizer, fresh engine per request so the script never drifts.

use std::ffi::OsString;
use std::sync::{Arc, Mutex};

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

/// Strict content gate (same value as `openai::STRICT_CONTENT_ENV`).
const STRICT_ENV: &str = "DENNO_OPENAI_STRICT_CONTENT";

/// `[5,6,7,12]`: three text tokens then EOS. Generated count is 4 (EOS once).
const SCRIPT: [u32; 4] = [5, 6, 7, 12];
const GENERATED: u64 = 4;

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn app_with(engine: Engine) -> Router {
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

fn script_app() -> Router {
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(SCRIPT.to_vec(), 0)),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    );
    app_with(engine)
}

fn dummy_app() -> Router {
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

fn json_body(r: &Resp, label: &str) -> Value {
    serde_json::from_str(&r.text)
        .unwrap_or_else(|e| panic!("{label}: body is not JSON ({e}): {}", r.text))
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
// usage extraction / invariants
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Counts {
    prompt: u64,
    completion: u64,
    total: Option<u64>,
}

impl Counts {
    fn check(&self, label: &str) {
        assert!(
            self.prompt > 0,
            "{label}: prompt tokens are zero for a non-empty prompt ({self:?})"
        );
        assert!(
            self.completion > 0,
            "{label}: completion tokens are zero for a non-empty script ({self:?})"
        );
        if let Some(t) = self.total {
            assert_eq!(
                t,
                self.prompt + self.completion,
                "{label}: total != prompt + completion ({self:?})"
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
    }
}

// ---------------------------------------------------------------------------
// env gate for the OpenAI strict-content opt-in
// ---------------------------------------------------------------------------

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct StrictEnv {
    prev: Option<OsString>,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl StrictEnv {
    fn on() -> Self {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os(STRICT_ENV);
        std::env::set_var(STRICT_ENV, "1");
        Self {
            prev,
            _guard: guard,
        }
    }
}

impl Drop for StrictEnv {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(STRICT_ENV, v),
            None => std::env::remove_var(STRICT_ENV),
        }
    }
}

// ---------------------------------------------------------------------------
// error-envelope checks
// ---------------------------------------------------------------------------

fn assert_no_5xx(r: &Resp, label: &str) {
    assert!(
        !r.status.is_server_error(),
        "{label}: 5xx (panic / internal error): {} {}",
        r.status,
        r.text
    );
}

fn assert_anthropic_400(r: &Resp, label: &str) {
    assert_no_5xx(r, label);
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text);
    assert!(
        r.ctype.starts_with("application/json"),
        "{label}: error is not JSON (content-type={}): {}",
        r.ctype,
        r.text
    );
    let v = json_body(r, label);
    assert_eq!(v["type"], "error", "{label}: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
    assert!(
        !v["error"]["message"].as_str().unwrap_or("").is_empty(),
        "{label}: empty error.message: {v}"
    );
}

fn assert_openai_400(r: &Resp, label: &str) {
    assert_no_5xx(r, label);
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text);
    assert!(
        r.ctype.starts_with("application/json"),
        "{label}: error is not JSON (content-type={}): {}",
        r.ctype,
        r.text
    );
    let v = json_body(r, label);
    assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
    assert!(
        !v["error"]["message"].as_str().unwrap_or("").is_empty(),
        "{label}: empty error.message: {v}"
    );
}

fn assert_ollama_400(r: &Resp, label: &str) {
    assert_no_5xx(r, label);
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text);
    assert!(
        r.ctype.starts_with("application/json"),
        "{label}: error is not JSON (content-type={}): {}",
        r.ctype,
        r.text
    );
    let v = json_body(r, label);
    assert!(
        !v["error"].as_str().unwrap_or("").is_empty(),
        "{label}: Ollama error envelope must be {{\"error\": \"...\"}}: {v}"
    );
}

// ---------------------------------------------------------------------------
// request builders
// ---------------------------------------------------------------------------

fn oa_chat(messages: Value, stream: bool) -> Value {
    let mut b = json!({
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 32,
        "stream": stream,
    });
    if stream {
        b["stream_options"] = json!({"include_usage": true});
    }
    b
}

fn anth(messages: Value, system: Option<Value>, stream: bool) -> Value {
    let mut b = json!({
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 32,
        "stream": stream,
    });
    if let Some(s) = system {
        b["system"] = s;
    }
    b
}

fn ollama_chat(messages: Value, stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": 0.0, "num_predict": 32},
    })
}

fn ollama_generate(prompt: &str, stream: bool) -> Value {
    json!({
        "model": MODEL,
        "prompt": prompt,
        "raw": true,
        "stream": stream,
        "options": {"temperature": 0.0, "num_predict": 32},
    })
}

// ---------------------------------------------------------------------------
// 1. OpenAI: multiple system messages + usage
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_multiple_system_messages_merge_and_count() {
    let app = script_app();
    let msgs = json!([
        {"role": "system", "content": "t0 t1"},
        {"role": "developer", "content": "t2 t3"},
        {"role": "user", "content": "t4 t5"},
    ]);
    let r = post(&app, CHAT, &oa_chat(msgs, false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let v = json_body(&r, "openai multi-system");
    let c = openai_counts(&v, "openai multi-system");
    c.check("openai multi-system");
    assert_eq!(c.completion, GENERATED, "generated token count drifted");

    // The two system messages merge; the same tokens in one system message
    // must produce the same prompt accounting.
    let app2 = script_app();
    let single = json!([
        {"role": "system", "content": "t0 t1\nt2 t3"},
        {"role": "user", "content": "t4 t5"},
    ]);
    let r2 = post(&app2, CHAT, &oa_chat(single, false)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let c2 = openai_counts(
        &json_body(&r2, "openai single-system"),
        "openai single-system",
    );
    assert_eq!(
        c.prompt, c2.prompt,
        "multiple system messages change prompt token accounting"
    );
}

// ---------------------------------------------------------------------------
// 2. OpenAI: empty assistant / user content accepted
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_empty_assistant_and_user_content_accepted() {
    let app = script_app();
    let msgs = json!([
        {"role": "system", "content": "t0"},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "t1 t2"},
    ]);
    let r = post(&app, CHAT, &oa_chat(msgs, false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let c = openai_counts(
        &json_body(&r, "openai empty content"),
        "openai empty content",
    );
    c.check("openai empty content");
    assert_eq!(c.completion, GENERATED);
}

// ---------------------------------------------------------------------------
// 3. OpenAI: consecutive same-role messages accepted
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_consecutive_same_role_accepted() {
    let app = script_app();
    let msgs = json!([
        {"role": "user", "content": "t0"},
        {"role": "user", "content": "t1"},
        {"role": "assistant", "content": "t2"},
        {"role": "assistant", "content": "t3"},
        {"role": "user", "content": "t4"},
    ]);
    let r = post(&app, CHAT, &oa_chat(msgs, false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let c = openai_counts(&json_body(&r, "openai consecutive"), "openai consecutive");
    c.check("openai consecutive");
}

// ---------------------------------------------------------------------------
// 4. OpenAI: content parts array == plain string
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_content_parts_equal_plain_string() {
    let parts_app = script_app();
    let parts = json!([
        {"role": "user", "content": [
            {"type": "text", "text": "t0 t1 "},
            {"type": "input_text", "text": "t2"}
        ]},
    ]);
    let r1 = post(&parts_app, CHAT, &oa_chat(parts, false)).await;
    assert_eq!(r1.status, StatusCode::OK, "{}", r1.text);
    let c1 = openai_counts(&json_body(&r1, "openai parts"), "openai parts");

    let plain_app = script_app();
    let plain = json!([{"role": "user", "content": "t0 t1 t2"}]);
    let r2 = post(&plain_app, CHAT, &oa_chat(plain, false)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let c2 = openai_counts(&json_body(&r2, "openai plain"), "openai plain");

    c1.check("openai parts");
    assert_eq!(
        c1, c2,
        "content parts array and plain string must account identically"
    );
}

// ---------------------------------------------------------------------------
// 5. Anthropic: multiple system blocks + content array
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_multiple_system_blocks_and_content_array() {
    let app = script_app();
    let system = json!([
        {"type": "text", "text": "t0 t1"},
        {"type": "text", "text": "t2 t3"},
    ]);
    let msgs = json!([
        {"role": "user", "content": [{"type": "text", "text": "t4 t5"}]},
    ]);
    let r = post(&app, MESSAGES, &anth(msgs, Some(system), false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let c = anthropic_counts(
        &json_body(&r, "anthropic multi-system"),
        "anthropic multi-system",
    );
    c.check("anthropic multi-system");
    assert_eq!(c.completion, GENERATED);
}

// ---------------------------------------------------------------------------
// 6. Anthropic: empty text block / empty assistant content
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_empty_content_edges_accepted() {
    // Empty string assistant content is legal (only the empty *array* is 400).
    let app = script_app();
    let msgs = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "t1"}]},
    ]);
    let r = post(&app, MESSAGES, &anth(msgs, None, false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let c = anthropic_counts(&json_body(&r, "anthropic empty"), "anthropic empty");
    c.check("anthropic empty");
}

// ---------------------------------------------------------------------------
// 7. Anthropic: consecutive same-role messages accepted
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_consecutive_same_role_accepted() {
    let app = script_app();
    let msgs = json!([
        {"role": "user", "content": "t0"},
        {"role": "user", "content": "t1"},
        {"role": "assistant", "content": "t2"},
        {"role": "assistant", "content": "t3"},
        {"role": "user", "content": "t4"},
    ]);
    let r = post(&app, MESSAGES, &anth(msgs, None, false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let c = anthropic_counts(
        &json_body(&r, "anthropic consecutive"),
        "anthropic consecutive",
    );
    c.check("anthropic consecutive");
}

// ---------------------------------------------------------------------------
// 8. Anthropic: content array == plain string
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_content_array_equals_string() {
    let arr_app = script_app();
    let arr = json!([{"role": "user", "content": [{"type": "text", "text": "t0 t1 t2"}]}]);
    let r1 = post(&arr_app, MESSAGES, &anth(arr, None, false)).await;
    assert_eq!(r1.status, StatusCode::OK, "{}", r1.text);
    let c1 = anthropic_counts(&json_body(&r1, "anthropic array"), "anthropic array");

    let str_app = script_app();
    let s = json!([{"role": "user", "content": "t0 t1 t2"}]);
    let r2 = post(&str_app, MESSAGES, &anth(s, None, false)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let c2 = anthropic_counts(&json_body(&r2, "anthropic string"), "anthropic string");

    c1.check("anthropic array");
    assert_eq!(
        c1, c2,
        "content block array and plain string must account identically"
    );
}

// ---------------------------------------------------------------------------
// 9. Anthropic: unsupported content blocks -> clean 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_rejects_unsupported_content_blocks() {
    let app = dummy_app();
    let cases = [
        (
            "image/base64",
            json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]),
        ),
        (
            "image/url",
            json!([{"type": "image", "source": {"type": "url", "url": "https://example.invalid/x.png"}}]),
        ),
        (
            "unknown-type",
            json!([{"type": "not_a_real_block", "text": "t0"}]),
        ),
        (
            "audio",
            json!([{"type": "audio", "source": {"type": "base64", "data": "AAAA"}}]),
        ),
    ];
    for (name, content) in cases {
        let msgs = json!([{"role": "user", "content": content}]);
        let r = post(&app, MESSAGES, &anth(msgs, None, false)).await;
        assert_anthropic_400(&r, &format!("anthropic {name}"));
        assert!(
            !r.text.contains("AAAA"),
            "anthropic {name}: binary payload leaked into error body: {}",
            r.text
        );
    }
}

#[tokio::test]
async fn anthropic_rejects_system_role_in_messages() {
    let app = dummy_app();
    let msgs = json!([
        {"role": "system", "content": "t0"},
        {"role": "user", "content": "t1"},
    ]);
    let r = post(&app, MESSAGES, &anth(msgs, None, false)).await;
    assert_anthropic_400(&r, "anthropic system role in messages");
}

// ---------------------------------------------------------------------------
// 9b. Malformed / non-object content shapes never 5xx (no panic)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_content_shapes_never_5xx() {
    let app = dummy_app();
    let shapes = [
        json!(123),
        json!(true),
        json!({"unexpected": "object"}),
        json!(null),
        json!([null, "raw", 7]),
    ];
    for shape in shapes {
        let oa = json!([{"role": "user", "content": shape}]);
        let r = post(&app, CHAT, &oa_chat(oa, false)).await;
        assert_no_5xx(&r, &format!("openai malformed content {shape}"));

        let an = json!([{"role": "user", "content": shape}]);
        let r = post(&app, MESSAGES, &anth(an, None, false)).await;
        assert_no_5xx(&r, &format!("anthropic malformed content {shape}"));

        let ol = json!([{"role": "user", "content": shape}]);
        let r = post(&app, OLLAMA_CHAT, &ollama_chat(ol, false)).await;
        assert_no_5xx(&r, &format!("ollama malformed content {shape}"));
    }
}

// ---------------------------------------------------------------------------
// 10. OpenAI default: non-text parts silently dropped, no panic
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_default_ignores_unsupported_parts() {
    let app = script_app();
    let msgs = json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        {"type": "not_a_real_part"},
        {"type": "text", "text": "t0 t1"},
    ]}]);
    let r = post(&app, CHAT, &oa_chat(msgs, false)).await;
    assert_no_5xx(&r, "openai default unsupported parts");
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let c = openai_counts(
        &json_body(&r, "openai default unsupported"),
        "openai default unsupported",
    );
    c.check("openai default unsupported");

    // Only the text part contributes; the same request with just the text part
    // must have identical accounting (the other parts are dropped, not counted).
    let app2 = script_app();
    let only_text = json!([{"role": "user", "content": [{"type": "text", "text": "t0 t1"}]}]);
    let r2 = post(&app2, CHAT, &oa_chat(only_text, false)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let c2 = openai_counts(&json_body(&r2, "openai only text"), "openai only text");
    assert_eq!(
        c, c2,
        "dropped non-text parts must not change prompt accounting"
    );
}

// ---------------------------------------------------------------------------
// 11. OpenAI strict opt-in: unsupported parts -> clean 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_strict_rejects_unsupported_parts() {
    let _env = StrictEnv::on();
    let app = dummy_app();
    let cases = [
        (
            "image_url",
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]),
        ),
        (
            "input_audio",
            json!([{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA"}}]}]),
        ),
        (
            "unknown",
            json!([{"role": "user", "content": [{"type": "not_a_real_part"}]}]),
        ),
        ("empty-array", json!([{"role": "user", "content": []}])),
    ];
    for (name, msgs) in cases {
        let r = post(&app, CHAT, &oa_chat(msgs, false)).await;
        assert_openai_400(&r, &format!("openai strict {name}"));
        assert!(
            !r.text.contains("AAAA"),
            "openai strict {name}: payload leaked into error body: {}",
            r.text
        );
    }
}

// ---------------------------------------------------------------------------
// 12. Ollama: image parts accepted-and-ignored, unknown role -> 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_image_parts_ignored_and_unknown_role_rejected() {
    let app = script_app();
    let msgs = json!([
        {"role": "system", "content": "t0"},
        {"role": "user", "content": [
            {"type": "text", "text": "t1 t2"},
            {"type": "image", "image": "aGVsbG8="},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ], "images": ["aGVsbG8="]},
    ]);
    let r = post(&app, OLLAMA_CHAT, &ollama_chat(msgs, false)).await;
    assert_no_5xx(&r, "ollama image parts");
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let v = json_body(&r, "ollama image parts");
    assert_eq!(v["done"], true, "{}", r.text);
    let c = ollama_counts(&v, "ollama image parts");
    c.check("ollama image parts");
    assert_eq!(c.completion, GENERATED);

    // Unknown role is a clean Ollama 400.
    let bad = json!([{"role": "narrator", "content": "t0"}]);
    let r2 = post(&app, OLLAMA_CHAT, &ollama_chat(bad, false)).await;
    assert_ollama_400(&r2, "ollama unknown role");
}

// ---------------------------------------------------------------------------
// 13. Stream == non-stream usage parity across all five endpoints
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_usage_stream_parity() {
    let msgs = || {
        json!([
            {"role": "system", "content": "t0"},
            {"role": "user", "content": [{"type": "text", "text": "t1 t2"}]},
        ])
    };
    let ns_app = script_app();
    let r = post(&ns_app, CHAT, &oa_chat(msgs(), false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let ns = openai_counts(&json_body(&r, "openai chat ns"), "openai chat ns");

    let st_app = script_app();
    let r2 = post(&st_app, CHAT, &oa_chat(msgs(), true)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let chunks = sse_chunks(&r2.text);
    let usage = chunks
        .iter()
        .find(|c| c["usage"].is_object())
        .unwrap_or_else(|| panic!("openai chat stream: no usage chunk: {}", r2.text));
    let st = openai_counts(usage, "openai chat stream");

    ns.check("openai chat ns");
    assert_eq!(ns, st, "openai chat: stream usage != non-stream usage");
}

#[tokio::test]
async fn openai_completions_usage_stream_parity() {
    let body = |stream: bool| {
        let mut b = json!({
            "model": MODEL,
            "prompt": "t0 t1 t2",
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": stream,
        });
        if stream {
            b["stream_options"] = json!({"include_usage": true});
        }
        b
    };
    let ns_app = script_app();
    let r = post(&ns_app, COMPLETIONS, &body(false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let ns = openai_counts(
        &json_body(&r, "openai completions ns"),
        "openai completions ns",
    );

    let st_app = script_app();
    let r2 = post(&st_app, COMPLETIONS, &body(true)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let chunks = sse_chunks(&r2.text);
    let usage = chunks
        .iter()
        .find(|c| c["usage"].is_object())
        .unwrap_or_else(|| panic!("openai completions stream: no usage chunk: {}", r2.text));
    let st = openai_counts(usage, "openai completions stream");

    ns.check("openai completions ns");
    assert_eq!(
        ns, st,
        "openai completions: stream usage != non-stream usage"
    );
}

#[tokio::test]
async fn anthropic_usage_stream_parity() {
    let msgs = || {
        json!([
            {"role": "user", "content": "t0"},
            {"role": "assistant", "content": "t1"},
            {"role": "user", "content": "t2 t3"},
        ])
    };
    let ns_app = script_app();
    let r = post(&ns_app, MESSAGES, &anth(msgs(), Some(json!("t4")), false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let ns = anthropic_counts(&json_body(&r, "anthropic ns"), "anthropic ns");

    let st_app = script_app();
    let r2 = post(&st_app, MESSAGES, &anth(msgs(), Some(json!("t4")), true)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    assert!(
        r2.ctype.starts_with("text/event-stream"),
        "anthropic stream content-type: {}",
        r2.ctype
    );
    let frames = sse_events(&r2.text);
    let start = frames
        .iter()
        .find(|(t, _)| t == "message_start")
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("anthropic stream: no message_start: {}", r2.text));
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("anthropic stream: no message_delta: {}", r2.text));
    assert_eq!(start["message"]["usage"]["output_tokens"], 0);
    let mut st = anthropic_counts(&start["message"], "anthropic stream");
    st.completion = delta["usage"]["output_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("anthropic stream: message_delta output_tokens: {delta}"));

    ns.check("anthropic ns");
    assert_eq!(ns, st, "anthropic: stream usage != non-stream usage");
}

#[tokio::test]
async fn ollama_chat_usage_stream_parity() {
    let msgs = || {
        json!([
            {"role": "system", "content": "t0"},
            {"role": "user", "content": "t1 t2"},
        ])
    };
    let ns_app = script_app();
    let r = post(&ns_app, OLLAMA_CHAT, &ollama_chat(msgs(), false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let ns = ollama_counts(&json_body(&r, "ollama chat ns"), "ollama chat ns");

    let st_app = script_app();
    let r2 = post(&st_app, OLLAMA_CHAT, &ollama_chat(msgs(), true)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    assert!(
        r2.ctype.starts_with("application/x-ndjson"),
        "ollama stream content-type: {}",
        r2.ctype
    );
    let lines = ndjson_lines(&r2.text);
    let last = lines.last().expect("ollama chat stream: no lines");
    assert_eq!(last["done"], true, "ollama chat stream last line: {last}");
    let st = ollama_counts(last, "ollama chat stream");

    ns.check("ollama chat ns");
    assert_eq!(ns, st, "ollama chat: stream usage != non-stream usage");
}

#[tokio::test]
async fn ollama_generate_usage_stream_parity() {
    let ns_app = script_app();
    let r = post(
        &ns_app,
        OLLAMA_GENERATE,
        &ollama_generate("t0 t1 t2", false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let ns = ollama_counts(&json_body(&r, "ollama gen ns"), "ollama gen ns");

    let st_app = script_app();
    let r2 = post(&st_app, OLLAMA_GENERATE, &ollama_generate("t0 t1 t2", true)).await;
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text);
    let lines = ndjson_lines(&r2.text);
    let last = lines.last().expect("ollama generate stream: no lines");
    assert_eq!(
        last["done"], true,
        "ollama generate stream last line: {last}"
    );
    let st = ollama_counts(last, "ollama gen stream");

    ns.check("ollama gen ns");
    assert_eq!(ns, st, "ollama generate: stream usage != non-stream usage");
}

// ---------------------------------------------------------------------------
// 14. total == prompt + completion for every non-stream endpoint
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_total_invariant_all_styles() {
    // OpenAI chat / completions expose total_tokens.
    let a = script_app();
    let r = post(
        &a,
        CHAT,
        &oa_chat(json!([{"role": "user", "content": "t0 t1"}]), false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    openai_counts(&json_body(&r, "chat"), "chat").check("chat");

    let b = script_app();
    let r = post(
        &b,
        COMPLETIONS,
        &json!({
            "model": MODEL, "prompt": "t0 t1", "temperature": 0.0, "max_tokens": 32
        }),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    openai_counts(&json_body(&r, "completions"), "completions").check("completions");

    // Anthropic / Ollama have no total field, but both counts must be non-zero.
    let c = script_app();
    let r = post(
        &c,
        MESSAGES,
        &anth(json!([{"role": "user", "content": "t0 t1"}]), None, false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    anthropic_counts(&json_body(&r, "messages"), "messages").check("messages");

    let d = script_app();
    let r = post(
        &d,
        OLLAMA_CHAT,
        &ollama_chat(json!([{"role": "user", "content": "t0 t1"}]), false),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    ollama_counts(&json_body(&r, "ollama chat"), "ollama chat").check("ollama chat");

    let e = script_app();
    let r = post(&e, OLLAMA_GENERATE, &ollama_generate("t0 t1", false)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    ollama_counts(&json_body(&r, "ollama gen"), "ollama gen").check("ollama gen");
}
