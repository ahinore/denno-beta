//! task 3336: 巨大メッセージ履歴 (500 ターン) / 巨大 system プロンプトの
//! シリアライズ・コンテキスト上限・メモリ境界の監査。
//!
//! 対象 (生成を受ける 3 プロトコル):
//!
//! - Anthropic: `POST /v1/messages`
//! - OpenAI:    `POST /v1/chat/completions`
//! - Ollama:    `POST /api/chat`
//!
//! 固定する外部契約:
//!
//! 1. ボディ上限 (16 MiB) 内に収まる 500 ターン履歴は、パースが有界時間で
//!    終わる。ダミーモデルのコンテキスト長 (64) を超えるので、
//!    プロトコル別の封筒を持つ 400 で「コンテキスト超過」として返る。
//! 2. ボディ上限内の巨大 system プロンプト (数十万文字) も同じく有界時間で
//!    400 (コンテキスト超過) になり、入力値を反射しない。
//! 3. 500 ターン履歴がコンテキストに収まるモデル (長文脈ダミー) では
//!    200 で受理され、プロンプトの全ターンがトークン計数に載る。
//! 4. serde_json の再帰上限 (128) 直下の深さの content を 500 ターン分
//!    並べてもスタックオーバーフローせず、封筒の壊れない 400/200 になる。
//!
//! どのケースでも panic / スタックオーバーフロー / 内部情報の漏洩は無い。
//! GPU / ネットワーク不要 (決定的ダミーモデル + ダミートークナイザのみ)。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, long_context_engine, DummyModel, LONG_CONTEXT};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// 500 ターン履歴のターン数。
const TURNS: usize = 500;
/// 明示するボディ上限 (バイト)。本番既定と同じ 16 MiB。
const BODY_LIMIT: usize = 16 * 1024 * 1024;
/// 500 ターン履歴 (パース + コンテキスト判定) の応答時間上限。
const LATENCY_HISTORY: Duration = Duration::from_secs(2);
/// 巨大 system プロンプト (数十万文字のトークン化を含む) の応答時間上限。
const LATENCY_SYSTEM: Duration = Duration::from_secs(5);
/// 長文脈モデルでの 500 ターン受理 (prefill を含む) の応答時間上限。
const LATENCY_ACCEPT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------
// プロトコル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

const PROTOCOLS: [Proto; 3] = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

impl Proto {
    fn uri(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    /// 1 ターン分のメッセージ。
    fn turn(self, i: usize, content: Value) -> Value {
        let role = if i.is_multiple_of(2) { "user" } else { "assistant" };
        json!({ "role": role, "content": content })
    }

    /// 500 ターン履歴 + 最小パラメータの本文。
    fn history_body(self, turns: usize) -> Value {
        let messages: Vec<Value> = (0..turns).map(|i| self.turn(i, json!("t0"))).collect();
        match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "messages": messages,
            }),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "messages": messages,
            }),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": false,
                "messages": messages,
                "options": { "temperature": 0.0, "num_predict": 1 },
            }),
        }
    }

    /// 巨大 system プロンプト + 1 メッセージの本文。OpenAI / Ollama は
    /// `system` フィールドが無いので role=system のメッセージとして載せる。
    fn huge_system_body(self, system: &str) -> Value {
        match self {
            Proto::Anthropic => json!({
                "model": "denno-test",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "system": system,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "t0"},
                ],
            }),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": false,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "t0"},
                ],
                "options": { "temperature": 0.0, "num_predict": 1 },
            }),
        }
    }

    /// エラー本文からメッセージ文字列を取り出す (形が違えば panic)。
    fn error_message(self, reply: &Reply, label: &str) -> String {
        let v = reply
            .json()
            .unwrap_or_else(|| panic!("{label}: エラー本文が JSON でない: {}", reply.text()));
        match self {
            Proto::Anthropic => {
                assert_eq!(v["type"], "error", "{label}: {v}");
                assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
                let mut keys: Vec<&str> = v
                    .as_object()
                    .unwrap_or_else(|| panic!("{label}: {v}"))
                    .keys()
                    .map(String::as_str)
                    .collect();
                keys.sort_unstable();
                assert_eq!(keys, ["error", "type"], "{label}: 封筒のキー: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::OpenAi => {
                let err = v
                    .get("error")
                    .and_then(Value::as_object)
                    .unwrap_or_else(|| panic!("{label}: error が object でない: {v}"));
                let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
                keys.sort_unstable();
                assert_eq!(
                    keys,
                    ["code", "message", "param", "type"],
                    "{label}: error のキー: {v}"
                );
                assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::Ollama => {
                let mut keys: Vec<&str> = v
                    .as_object()
                    .unwrap_or_else(|| panic!("{label}: {v}"))
                    .keys()
                    .map(String::as_str)
                    .collect();
                keys.sort_unstable();
                assert_eq!(keys, ["error"], "{label}: 封筒のキー: {v}");
                v["error"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: error が文字列でない: {v}"))
                    .to_string()
            }
        }
    }

    /// コンテキスト超過 400 の共通検証。
    fn assert_context_overflow(self, reply: &Reply, label: &str, context: usize) {
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
        assert!(
            reply.content_type().starts_with("application/json"),
            "{label}: content-type: {}",
            reply.content_type()
        );
        let msg = self.error_message(reply, label);
        assert!(
            msg.contains("invalid_request_error"),
            "{label}: invalid_request_error でない: {msg}"
        );
        assert!(
            msg.contains(&context.to_string()),
            "{label}: メッセージにコンテキスト長 {context} が無い: {msg}"
        );
        assert!(
            msg.contains("tokens"),
            "{label}: メッセージにトークン数が無い: {msg}"
        );
        // 入力値の反射・内部情報の漏洩が無いこと。
        for leak in ["panicked", "unwrap()", "stack overflow", "src/"] {
            assert!(!msg.contains(leak), "{label}: 内部情報が漏れている: {msg}");
        }
    }
}

// ---------------------------------------------------------------------------
// App / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state_with(engine: Engine) -> Arc<AppState> {
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn dummy_state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    state_with(Engine::from_parts(
        Box::new(DummyModel),
        tok,
        "denno-test",
        None,
    ))
}

fn long_state() -> Arc<AppState> {
    state_with(long_context_engine("denno-test", None).unwrap())
}

fn app(state: Arc<AppState>) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    fn content_type(&self) -> &str {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }
}

/// POST して応答時間も測る。上限超過は panic させる (有界時間の検査)。
async fn post(app: &Router, proto: Proto, body: Vec<u8>, label: &str, limit: Duration) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(proto.uri())
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let started = Instant::now();
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .unwrap_or_else(|e| panic!("{label}: ハンドラが応答しなかった: {e}"));
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    let elapsed = started.elapsed();
    assert!(
        elapsed < limit,
        "{label}: 応答に {elapsed:?} かかった (上限 {limit:?})"
    );
    Reply {
        status,
        headers,
        body,
    }
}

fn to_bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap()
}

fn assert_within_body_limit(bytes: &[u8], label: &str) {
    assert!(
        bytes.len() < BODY_LIMIT,
        "{label}: 本文 {} バイトが上限 {BODY_LIMIT} を超えている",
        bytes.len()
    );
}

// ---------------------------------------------------------------------------
// 1. 500 ターン履歴 (ボディ上限内) → コンテキスト超過の 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn five_hundred_turn_history_is_clean_context_overflow_400() {
    let app = app(dummy_state());
    for proto in PROTOCOLS {
        let bytes = to_bytes(&proto.history_body(TURNS));
        assert_within_body_limit(&bytes, &format!("{proto:?} 500-turn"));
        let reply = post(
            &app,
            proto,
            bytes,
            &format!("{proto:?} 500-turn"),
            LATENCY_HISTORY,
        )
        .await;
        // ダミーモデルのコンテキスト長は 64。500 ターンは必ず超える。
        proto.assert_context_overflow(&reply, &format!("{proto:?} 500-turn"), 64);
    }
}

/// 履歴の長さを増やしてもパースは有界 (panic もスタック消費もしない)。
/// 500 ターンと 5_000 ターンの両方が 400 で、応答時間が上限内であること。
#[tokio::test]
async fn history_length_growth_stays_within_latency_budget() {
    let app = app(dummy_state());
    for proto in PROTOCOLS {
        for turns in [TURNS, 5_000] {
            let bytes = to_bytes(&proto.history_body(turns));
            assert_within_body_limit(&bytes, &format!("{proto:?} {turns}-turn"));
            let label = format!("{proto:?} {turns}-turn");
            let reply = post(&app, proto, bytes, &label, LATENCY_HISTORY).await;
            if turns > denno_server::DEFAULT_MAX_REQUEST_ITEMS {
                // task 3844: 配列上限 (4096) を超える履歴は 400 (invalid_request_error)。
                assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{label}: {}", reply.text());
                let msg = proto.error_message(&reply, &label);
                assert!(msg.contains("too many items"), "{label}: {msg}");
            } else {
                proto.assert_context_overflow(&reply, &label, 64);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 巨大 system プロンプト (ボディ上限内) → コンテキスト超過の 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn huge_system_prompt_is_clean_context_overflow_400() {
    let app = app(dummy_state());
    // 64_000 トークン分 ("t0 " を 64_000 回 = 約 192 KiB)。ボディ上限内。
    let system = "t0 ".repeat(64_000);
    assert!(system.len() > 128 * 1024, "system プロンプトが小さすぎる");
    for proto in PROTOCOLS {
        let bytes = to_bytes(&proto.huge_system_body(&system));
        assert_within_body_limit(&bytes, &format!("{proto:?} huge-system"));
        let reply = post(
            &app,
            proto,
            bytes,
            &format!("{proto:?} huge-system"),
            LATENCY_SYSTEM,
        )
        .await;
        proto.assert_context_overflow(&reply, &format!("{proto:?} huge-system"), 64);
        // 入力 (system プロンプト) を応答に反射しない。
        let text = reply.text();
        assert!(
            !text.contains("t0 t0 t0 t0"),
            "{proto:?}: 入力が応答に反射している"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 500 ターン履歴がコンテキストに収まるモデル → 200 で受理
// ---------------------------------------------------------------------------

#[tokio::test]
async fn five_hundred_turn_history_is_accepted_in_long_context() {
    let app = app(long_state());
    for proto in PROTOCOLS {
        let bytes = to_bytes(&proto.history_body(TURNS));
        assert_within_body_limit(&bytes, &format!("{proto:?} long 500-turn"));
        let reply = post(
            &app,
            proto,
            bytes,
            &format!("{proto:?} long 500-turn"),
            LATENCY_ACCEPT,
        )
        .await;
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "{proto:?}: 500 ターンが受理されない: {}",
            reply.text()
        );
        let v = reply
            .json()
            .unwrap_or_else(|| panic!("{proto:?}: 200 の本文が JSON でない: {}", reply.text()));
        // 全ターンがトークン計数に載っていること (fallback テンプレートで
        // 1 ターンあたり 3 トークン前後。500 ターンで最低 500 トークン)。
        let input_tokens = match proto {
            Proto::Anthropic => v["usage"]["input_tokens"].as_u64(),
            Proto::OpenAi => v["usage"]["prompt_tokens"].as_u64(),
            Proto::Ollama => v["prompt_eval_count"].as_u64(),
        }
        .unwrap_or_else(|| panic!("{proto:?}: 入力トークン数が無い: {v}"));
        assert!(
            input_tokens >= TURNS as u64,
            "{proto:?}: 入力トークン {input_tokens} が 500 ターン分に満たない: {v}"
        );
        assert!(
            input_tokens <= LONG_CONTEXT as u64,
            "{proto:?}: 入力トークン {input_tokens} がコンテキスト長を超えている"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. serde_json 再帰上限直下の content を 500 ターン並べても落ちない
// ---------------------------------------------------------------------------

/// `[[[... "t0" ...]]]` の `depth` 段。
fn nested_array(depth: usize) -> String {
    let mut s = String::with_capacity(depth * 2 + 4);
    for _ in 0..depth {
        s.push('[');
    }
    s.push_str("\"t0\"");
    for _ in 0..depth {
        s.push(']');
    }
    s
}

#[tokio::test]
async fn deeply_nested_content_across_500_turns_does_not_overflow_stack() {
    let app = app(dummy_state());
    // serde_json の再帰上限は 128。その直下 (127) を 500 ターン分並べる。
    let nested = nested_array(127);
    for proto in PROTOCOLS {
        let messages: Vec<String> = (0..TURNS)
            .map(|i| {
                // 生 JSON を文字列として content に入れる (型付き Value の
                // 再帰をテスト側で踏まないため、本文は手で組む)。
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                format!("{{\"role\":\"{role}\",\"content\":{nested}}}")
            })
            .collect();
        let body = match proto {
            Proto::Anthropic | Proto::OpenAi => format!(
                "{{\"model\":\"denno-test\",\"max_tokens\":1,\"temperature\":0.0,\
                 \"stream\":false,\"messages\":[{}]}}",
                messages.join(",")
            ),
            Proto::Ollama => format!(
                "{{\"model\":\"denno-test\",\"stream\":false,\"messages\":[{}],\
                 \"options\":{{\"temperature\":0.0,\"num_predict\":1}}}}",
                messages.join(",")
            ),
        }
        .into_bytes();
        assert_within_body_limit(&body, &format!("{proto:?} nested-500"));
        let reply = post(
            &app,
            proto,
            body,
            &format!("{proto:?} nested-500"),
            LATENCY_HISTORY,
        )
        .await;
        // content の型 (配列) が意味検証で弾かれても、コンテキスト超過でも、
        // 400 の封筒が壊れず JSON として読めること (スタックオーバーフローや
        // panic は post 内の oneshot が戻らないことで検出される)。
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{proto:?}: 深い content が 400 でない: {}",
            reply.text()
        );
        let msg = proto.error_message(&reply, &format!("{proto:?} nested-500"));
        assert!(!msg.is_empty(), "{proto:?}: message が空");
        for leak in ["panicked", "unwrap()", "stack overflow", "src/"] {
            assert!(
                !msg.contains(leak),
                "{proto:?}: 内部情報が漏れている: {msg}"
            );
        }
    }
}
