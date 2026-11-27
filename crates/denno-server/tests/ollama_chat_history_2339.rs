//! task 2339: Ollama `/api/chat` のマルチターン role 交互・空 messages・
//! `content` 欠落・不正 role・stream 既定値の契約テスト。
//!
//! `tests/ollama_chat_edge_1329.rs` の補完。1329 が扱ったのは
//! 履歴のプロンプト反映・keep_alive・options・NDJSON フレーミング・
//! 404/400 封筒の基本形。ここで追加で固定するのは:
//!
//! - system / user / assistant の交互履歴 (3 ターン) が stream=false と
//!   stream=true で同じ本文・同じ eval 系カウントになること。履歴が深いほど
//!   `prompt_eval_count` が単調増加すること。
//! - `messages: []` が 400 で Ollama 封筒 `{"error": "..."}` を返すこと
//!   (stream 指定の有無に関わらず JSON で、NDJSON にならない)。
//! - `content` 欠落 / `null` / 空文字 / 空配列が「空テキスト」として受理され、
//!   400 にならないこと (`OllamaMessage::content` は `#[serde(default)]`)。
//! - 未知 role (`""` / `"Tool"` / `"USER"` / 前後空白付き) が 400 になり、
//!   エラー文言が `messages[<index>].role` を含むこと。
//! - `stream` 省略時と `null` が Ollama 既定の true (= NDJSON) になること。
//! - エラー封筒が単一キー `error` の文字列だけを持ち、末尾改行の無い
//!   1 個の JSON オブジェクトであること (NDJSON ではない)。
//!
//! 参照実装: `crates/denno-server/src/ollama.rs`
//! (`ChatRequest` / `OllamaMessage` / `split_chat_messages` / `chat`)。
//! 実装は変更せず、現行の契約だけを検査する。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const TEST_CONTEXT: usize = 512;

/// 決定的ダミーモデル (peak = 直前トークン + 1、EOS の位置だけ避ける)。
struct SeqModel;

impl Model for SeqModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let peak = (last + 1) % DUMMY_VOCAB;
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(SeqModel), tok, MODEL, None);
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

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }

    fn error_message(&self) -> String {
        self.json()["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error キーが文字列でない: {:?}", self.body))
            .to_string()
    }

    /// エラー封筒の形を検証する: 単一キー `error` (文字列) だけの JSON。
    fn assert_error_envelope(&self, label: &str) {
        assert!(
            self.content_type.starts_with("application/json"),
            "{label} content-type = {}",
            self.content_type
        );
        assert!(
            !self.body.ends_with('\n'),
            "{label} 封筒に末尾改行がある: {:?}",
            self.body
        );
        let v = self.json();
        let obj = v
            .as_object()
            .unwrap_or_else(|| panic!("{label} 封筒がオブジェクトでない: {v}"));
        assert_eq!(obj.len(), 1, "{label} 封筒に余計なキー: {v}");
        assert!(
            v["error"].as_str().map(|s| !s.is_empty()).unwrap_or(false),
            "{label} error が非空文字列でない: {v}"
        );
    }
}

async fn post_bytes(app: &Router, uri: &str, body: &str) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    post_bytes(app, uri, &body.to_string()).await
}

/// 1 行 1 JSON を検証して分解する。空行・末尾改行の欠落はフレーミング破れ。
fn ndjson_strict(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(body.ends_with('\n'), "末尾が改行でない: {body:?}");
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "空行が混ざっている: {body:?}"
    );
    body.lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

/// ストリーム応答の中間行の content を連結する。
fn streamed_text(lines: &[Value]) -> String {
    let mut joined = String::new();
    for (i, l) in lines.iter().take(lines.len().saturating_sub(1)).enumerate() {
        assert_eq!(l["done"], false, "line {i} が done:true: {l}");
        joined.push_str(
            l["message"]["content"]
                .as_str()
                .expect("content が文字列でない"),
        );
    }
    joined
}

fn chat_body(messages: Value, stream: Option<bool>) -> Value {
    let mut v = json!({
        "model": MODEL,
        "messages": messages,
        "options": {"temperature": 0, "num_predict": 6},
    });
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

// ---------------------------------------------------------------------------
// 1. マルチターン role 交互 (system / user / assistant)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_alternating_roles_stream_and_non_stream_agree() {
    let app = test_app();

    let messages = json!([
        {"role": "system", "content": "You are a test."},
        {"role": "user", "content": "t1"},
        {"role": "assistant", "content": "t2"},
        {"role": "user", "content": "t3"},
        {"role": "assistant", "content": "t4"},
        {"role": "user", "content": "t5"},
    ]);

    let non = post(&app, "/api/chat", &chat_body(messages.clone(), Some(false))).await;
    assert_eq!(non.status, StatusCode::OK, "body = {}", non.body);
    assert!(
        non.content_type.starts_with("application/json"),
        "content-type = {}",
        non.content_type
    );
    let non = non.json();
    assert_eq!(non["done"], true, "body = {non}");
    assert_eq!(non["message"]["role"], "assistant");
    let want = non["message"]["content"].as_str().unwrap().to_string();
    assert!(!want.is_empty(), "content が空: {non}");

    let r = post(&app, "/api/chat", &chat_body(messages, Some(true))).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/x-ndjson"),
        "content-type = {}",
        r.content_type
    );
    let lines = ndjson_strict(&r.body);
    assert!(lines.len() >= 2, "行が少なすぎる: {lines:?}");
    assert_eq!(
        streamed_text(&lines),
        want,
        "role 交互履歴で stream と非 stream の本文が違う"
    );

    let last = lines.last().unwrap();
    assert_eq!(last["done"], true, "最終行 = {last}");
    assert_eq!(last["prompt_eval_count"], non["prompt_eval_count"]);
    assert_eq!(last["eval_count"], non["eval_count"]);
    assert_eq!(last["done_reason"], non["done_reason"]);
}

#[tokio::test]
async fn chat_prompt_eval_count_grows_with_history_depth() {
    let app = test_app();

    // (ラベル, messages)。深い履歴ほどプロンプトが長くなる。
    let histories: Vec<(&str, Value)> = vec![
        ("1 turn", json!([{"role": "user", "content": "t1"}])),
        (
            "2 turns",
            json!([
                {"role": "user", "content": "t1"},
                {"role": "assistant", "content": "t2"},
                {"role": "user", "content": "t3"},
            ]),
        ),
        (
            "3 turns + system",
            json!([
                {"role": "system", "content": "You are a test."},
                {"role": "user", "content": "t1"},
                {"role": "assistant", "content": "t2"},
                {"role": "user", "content": "t3"},
                {"role": "assistant", "content": "t4"},
                {"role": "user", "content": "t5"},
            ]),
        ),
    ];

    let mut prev = 0u64;
    for (label, messages) in histories {
        let r = post(&app, "/api/chat", &chat_body(messages, Some(false))).await;
        assert_eq!(r.status, StatusCode::OK, "{label}: {}", r.body);
        let v = r.json();
        let n = v["prompt_eval_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("{label}: prompt_eval_count が無い: {v}"));
        assert!(
            n > prev,
            "{label}: 履歴がプロンプトに反映されていない (prev={prev} now={n})"
        );
        prev = n;
    }
}

// ---------------------------------------------------------------------------
// 2. 空 messages 配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_empty_messages_array_is_400_json_envelope() {
    let app = test_app();

    // stream の指定 (false / true / 省略) に関わらず本文検証が先に走り、
    // NDJSON ではなく JSON のエラー封筒になる。
    for (label, body) in [
        ("stream=false", chat_body(json!([]), Some(false))),
        ("stream=true", chat_body(json!([]), Some(true))),
        ("stream omitted", chat_body(json!([]), None)),
    ] {
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.body);
        r.assert_error_envelope(label);
        let msg = r.error_message();
        assert!(msg.contains("messages"), "{label} の文言: {msg}");
        assert!(!msg.contains('\n'), "{label} の文言に改行: {msg:?}");
    }
}

#[tokio::test]
async fn chat_missing_messages_field_is_400_json_envelope() {
    let app = test_app();

    for (label, body, needle) in [
        (
            "no messages key",
            json!({"model": MODEL, "stream": true}),
            "messages",
        ),
        (
            "messages null",
            json!({"model": MODEL, "messages": null}),
            "invalid type",
        ),
        (
            "messages string",
            json!({"model": MODEL, "messages": "oops"}),
            "invalid type",
        ),
    ] {
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.body);
        r.assert_error_envelope(label);
        assert!(
            r.error_message().contains(needle),
            "{label}: 文言に {needle:?} が無い: {}",
            r.error_message()
        );
    }
}

// ---------------------------------------------------------------------------
// 3. content 欠落 / null / 空
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_missing_or_null_content_is_treated_as_empty_text() {
    let app = test_app();

    // `content` は `#[serde(default)] Option<Value>`。欠落・null・空文字・
    // 空配列はすべて空テキストとして受理される (400 にしない)。
    let cases: Vec<(&str, Value)> = vec![
        ("content missing", json!([{"role": "user"}])),
        ("content null", json!([{"role": "user", "content": null}])),
        (
            "content empty string",
            json!([{"role": "user", "content": ""}]),
        ),
        (
            "content empty array",
            json!([{"role": "user", "content": []}]),
        ),
        (
            "system/assistant without content",
            json!([
                {"role": "system"},
                {"role": "user", "content": "t1"},
                {"role": "assistant"},
                {"role": "user"},
            ]),
        ),
    ];

    for (label, messages) in cases {
        for stream in [false, true] {
            let r = post(
                &app,
                "/api/chat",
                &chat_body(messages.clone(), Some(stream)),
            )
            .await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{label} stream = {stream}: {}",
                r.body
            );
            if stream {
                let lines = ndjson_strict(&r.body);
                assert_eq!(
                    lines.last().unwrap()["done"],
                    true,
                    "{label} stream = {stream}: {lines:?}"
                );
            } else {
                let v = r.json();
                assert_eq!(v["done"], true, "{label}: {v}");
                assert_eq!(v["message"]["role"], "assistant", "{label}: {v}");
                assert!(
                    !v["message"]["content"].as_str().unwrap().is_empty(),
                    "{label}: content が空: {v}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 不正 role
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_invalid_roles_are_400_with_index_in_message() {
    let app = test_app();

    let cases: Vec<(&str, &str)> = vec![
        ("empty role", ""),
        ("capitalized Tool", "Tool"),
        ("uppercase USER", "USER"),
        ("trailing space", "user "),
        ("tool role", "tool"),
        ("function role", "function"),
    ];

    for (label, role) in cases {
        // 単独メッセージ (index 0) と、2 番目 (index 1) の両方で index が
        // 文言に出ることを確認する。
        for (idx, messages) in [
            (0usize, json!([{"role": role, "content": "x"}])),
            (
                1usize,
                json!([
                    {"role": "user", "content": "t1"},
                    {"role": role, "content": "x"},
                ]),
            ),
        ] {
            for stream in [false, true] {
                let body = chat_body(messages.clone(), Some(stream));
                let r = post(&app, "/api/chat", &body).await;
                assert_eq!(
                    r.status,
                    StatusCode::BAD_REQUEST,
                    "{label} role = {role:?} index = {idx} stream = {stream}: {}",
                    r.body
                );
                r.assert_error_envelope(&format!("{label} index = {idx}"));
                let msg = r.error_message();
                assert!(
                    msg.contains(&format!("messages[{idx}].role")),
                    "role = {role:?} index = {idx} の文言に位置が無い: {msg}"
                );
                assert!(
                    msg.contains("system, user or assistant"),
                    "role = {role:?} index = {idx} の文言: {msg}"
                );
            }
        }
    }
}

#[tokio::test]
async fn chat_missing_role_field_is_400_json_envelope() {
    let app = test_app();

    let r = post(
        &app,
        "/api/chat",
        &json!({"model": MODEL, "messages": [{"content": "x"}]}),
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.body);
    r.assert_error_envelope("missing role");
    assert!(
        r.error_message().contains("role"),
        "文言: {}",
        r.error_message()
    );
}

// ---------------------------------------------------------------------------
// 5. stream 既定値 (省略 / null は true = NDJSON)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_stream_defaults_to_ndjson_when_omitted_or_null() {
    let app = test_app();
    let messages = json!([
        {"role": "system", "content": "You are a test."},
        {"role": "user", "content": "t1"},
        {"role": "assistant", "content": "t2"},
        {"role": "user", "content": "t3"},
    ]);

    let non = post(&app, "/api/chat", &chat_body(messages.clone(), Some(false))).await;
    assert_eq!(non.status, StatusCode::OK, "body = {}", non.body);
    let non = non.json();

    // 省略時。
    let omitted = post(&app, "/api/chat", &chat_body(messages.clone(), None)).await;
    assert_eq!(omitted.status, StatusCode::OK, "body = {}", omitted.body);
    assert!(
        omitted.content_type.starts_with("application/x-ndjson"),
        "stream 省略の content-type = {}",
        omitted.content_type
    );
    let lines = ndjson_strict(&omitted.body);
    assert_eq!(
        streamed_text(&lines),
        non["message"]["content"].as_str().unwrap()
    );

    // 明示 null も Option<bool> = None = 既定 true。
    let mut null_body = chat_body(messages, None);
    null_body["stream"] = Value::Null;
    let nulled = post(&app, "/api/chat", &null_body).await;
    assert_eq!(nulled.status, StatusCode::OK, "body = {}", nulled.body);
    assert!(
        nulled.content_type.starts_with("application/x-ndjson"),
        "stream=null の content-type = {}",
        nulled.content_type
    );
    let lines = ndjson_strict(&nulled.body);
    assert_eq!(
        streamed_text(&lines),
        non["message"]["content"].as_str().unwrap()
    );
}

// ---------------------------------------------------------------------------
// 6. 404 (未知モデル) も同じ封筒・ストリーム指定より本文検証が先
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_unknown_model_is_404_json_envelope_even_for_stream() {
    let app = test_app();

    for stream in [false, true] {
        let mut body = chat_body(
            json!([
                {"role": "user", "content": "t1"},
                {"role": "assistant", "content": "t2"},
                {"role": "user", "content": "t3"},
            ]),
            Some(stream),
        );
        body["model"] = json!("nope:latest");
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(
            r.status,
            StatusCode::NOT_FOUND,
            "stream = {stream}: {}",
            r.body
        );
        r.assert_error_envelope(&format!("stream = {stream}"));
        assert!(
            r.error_message().contains("nope:latest"),
            "stream = {stream} の文言: {}",
            r.error_message()
        );
    }
}
