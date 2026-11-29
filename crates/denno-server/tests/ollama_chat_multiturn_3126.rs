//! task 3126: Ollama `/api/chat` の監査テスト。
//!
//! 対象は `crates/denno-server/src/ollama.rs` の `ChatRequest` /
//! `split_chat_messages` / `content_to_text` / `done_reason` / `done_fields`。
//! HTTP ワイヤレベル (axum Router + tower oneshot) で、現行実装の契約を固定する。
//! **実装は変更しない** (監査のみ)。
//!
//! 固定する契約:
//!
//! - 空の `messages` 配列 / `messages` 欠落 / null / 非配列は 400
//!   `{"error": "..."}`。system だけの履歴 (user/assistant 無し) も 400。
//! - 未知ロール (`tool` / `function` / `developer` / 空 / 大小文字違い) は
//!   400 で、本文に `messages[<i>].role` と実際のロール名が入る。stream 要求でも
//!   本文検証が先に走る (NDJSON ではなく JSON エラー封筒)。
//! - メッセージ側の `images` / マルチモーダル content part は serde の未知キー /
//!   未知 part として**受理して無視**する (200)。task 1071 の契約
//!   (`tests/ollama_compat_1071.rs`) を維持する。画像データはプロンプトに
//!   載らず、パニックもしない。画像だけのメッセージも 200。
//!   「unsupported images を 400 にする」経路は現行実装には存在しない
//!   (監査結果。REPORT に明記)。
//! - `keep_alive` は文字列 / 整数 / 負値 / 浮動小数 / null / object / 配列 /
//!   bool のどの形でも 200 で、生成結果 (本文・eval_count・done_reason) を
//!   変えない (受理して無視)。
//! - `done_reason` は engine の stop_reason を `max_tokens -> "length"` /
//!   それ以外 -> `"stop"` に写す。chat の stream / non-stream と
//!   `/api/generate` で一致し、`length` と `stop` 以外を出さない。
//!   NDJSON の中間行には `done_reason` が無く、最終行だけに載る。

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

/// 決定的ダミーモデル (peak = 直前トークン + 1、id 11 の次が EOS 12)。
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
    Resp { status, content_type, body: String::from_utf8_lossy(&bytes).to_string() }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    post_bytes(app, uri, &body.to_string()).await
}

/// 1 行 1 JSON を検証して分解する (空行・末尾改行欠落はフレーミング破れ)。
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

/// 中間行の content を連結する (最終行は delta ではない)。
fn join_deltas(lines: &[Value]) -> String {
    let mut out = String::new();
    for l in &lines[..lines.len() - 1] {
        out.push_str(l["message"]["content"].as_str().unwrap_or_default());
    }
    out
}

/// 最小の正しい chat 本文 (stream 指定可)。
fn chat_body(stream: Option<bool>) -> Value {
    let mut v = json!({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "options": {"temperature": 0, "num_predict": 6},
    });
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

fn gen_body(stream: Option<bool>) -> Value {
    let mut v = json!({
        "model": MODEL,
        "prompt": "hello",
        "system": "You are a test.",
        "options": {"temperature": 0, "num_predict": 6},
    });
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

/// 400 応答の共通検査: ステータス / JSON content-type / Ollama エラー封筒。
fn assert_400(r: &Resp, label: &str) -> String {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{label}: content-type = {}",
        r.content_type
    );
    r.error_message()
}

// ---------------------------------------------------------------------------
// 1. 空 messages / 欠落 / 型違い
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_messages_array_is_400_for_both_stream_modes() {
    let app = test_app();
    for stream in [Some(false), Some(true), None] {
        let mut body = chat_body(stream);
        body["messages"] = json!([]);
        let r = post(&app, "/api/chat", &body).await;
        let msg = assert_400(&r, &format!("stream = {stream:?}"));
        assert!(
            msg.contains("at least one message"),
            "stream = {stream:?}: error = {msg:?}"
        );
    }
}

#[tokio::test]
async fn missing_or_non_array_messages_is_400() {
    let app = test_app();

    // 欠落
    let r = post(&app, "/api/chat", &json!({"model": MODEL})).await;
    let msg = assert_400(&r, "missing");
    assert!(msg.contains("messages"), "missing: error = {msg:?}");

    // null / オブジェクト / 文字列 / 数値
    for bad in [json!(null), json!({}), json!("hello"), json!(42)] {
        let mut body = chat_body(Some(false));
        body["messages"] = bad.clone();
        let r = post(&app, "/api/chat", &body).await;
        assert_400(&r, &format!("messages = {bad}"));
    }
}

#[tokio::test]
async fn message_entries_that_are_not_objects_are_400() {
    let app = test_app();
    for bad in [json!("hi"), json!(42), json!(null), json!(true)] {
        let mut body = chat_body(Some(false));
        body["messages"] = json!([bad.clone()]);
        let r = post(&app, "/api/chat", &body).await;
        assert_400(&r, &format!("entry = {bad}"));
    }
}

#[tokio::test]
async fn positional_array_message_is_accepted_by_serde() {
    // 監査結果: `OllamaMessage` は derive(Deserialize) の既定の struct なので、
    // JSON 配列を位置引数として受ける (`[role, content]`)。Ollama 本体 (Go の
    // struct unmarshal) は配列を拒否する差分だが、パニックはせず、
    // 未知ロールなら従来どおり 400 になる。
    let app = test_app();

    let mut body = chat_body(Some(false));
    body["messages"] = json!([["user", "hello"]]);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "positional: {}", r.body);
    assert_eq!(r.json()["done"], true, "{}", r.body);

    // 配列形式でも未知ロールは 400。
    let mut body = chat_body(Some(false));
    body["messages"] = json!([["tool", "x"]]);
    let r = post(&app, "/api/chat", &body).await;
    let msg = assert_400(&r, "positional unknown role");
    assert!(msg.contains("unsupported role"), "error = {msg:?}");

    // 空配列は role 欠落として 400。
    let mut body = chat_body(Some(false));
    body["messages"] = json!([[]]);
    let r = post(&app, "/api/chat", &body).await;
    assert_400(&r, "empty positional");
}

#[tokio::test]
async fn system_only_history_is_400() {
    let app = test_app();
    for stream in [false, true] {
        let mut body = chat_body(Some(stream));
        body["messages"] = json!([
            {"role": "system", "content": "a"},
            {"role": "system", "content": "b"},
        ]);
        let r = post(&app, "/api/chat", &body).await;
        let msg = assert_400(&r, &format!("system-only stream = {stream}"));
        assert!(
            msg.contains("at least one user or assistant message"),
            "stream = {stream}: error = {msg:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 未知ロール
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_roles_are_400_with_index_and_name() {
    let app = test_app();

    // (ロール, 履歴内の位置)
    let cases = [
        ("tool", 1usize),
        ("function", 1),
        ("developer", 0),
        ("", 1),
        ("System", 0), // 大小文字は区別される
        ("USER", 1),
        ("assistant ", 1), // 末尾空白も別ロール
    ];
    for (role, idx) in cases {
        let mut msgs = vec![
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "hello"}),
        ];
        msgs[idx] = json!({"role": role, "content": "x"});
        let mut body = chat_body(Some(false));
        body["messages"] = Value::Array(msgs);
        let r = post(&app, "/api/chat", &body).await;
        let msg = assert_400(&r, &format!("role = {role:?}"));
        assert!(
            msg.contains(&format!("messages[{idx}].role")),
            "role = {role:?}: 位置が本文に無い: {msg:?}"
        );
        assert!(
            msg.contains("unsupported role"),
            "role = {role:?}: error = {msg:?}"
        );
    }
}

#[tokio::test]
async fn unknown_role_is_rejected_before_streaming() {
    // stream=true でも本文検証が先に走り、NDJSON ではなく JSON エラー封筒。
    let app = test_app();
    let mut body = chat_body(Some(true));
    body["messages"] = json!([{"role": "tool", "content": "x"}]);
    let r = post(&app, "/api/chat", &body).await;
    let msg = assert_400(&r, "stream=true unknown role");
    assert!(msg.contains("unsupported role"), "error = {msg:?}");
    // 本文が単体 JSON (NDJSON の複数行ではない)。
    assert_eq!(r.body.lines().count(), 1, "NDJSON が漏れた: {:?}", r.body);
}

#[tokio::test]
async fn non_string_or_missing_role_is_400() {
    let app = test_app();
    for bad in [json!(42), json!(null), json!(true)] {
        let mut body = chat_body(Some(false));
        body["messages"] = json!([{"role": bad, "content": "x"}]);
        let r = post(&app, "/api/chat", &body).await;
        assert_400(&r, &format!("role = {bad}"));
    }
    // role 欠落
    let mut body = chat_body(Some(false));
    body["messages"] = json!([{"content": "x"}]);
    let r = post(&app, "/api/chat", &body).await;
    assert_400(&r, "role missing");
}

#[tokio::test]
async fn valid_roles_are_accepted() {
    let app = test_app();
    let mut body = chat_body(Some(false));
    body["messages"] = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "again"},
    ]);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["done"], true, "{v}");
    assert_eq!(v["message"]["role"], "assistant");
}

// ---------------------------------------------------------------------------
// 3. images / マルチモーダル (受理して無視。パニックしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn message_images_are_accepted_and_ignored() {
    // task 1071 の契約: メッセージ側の未知キー `images` は 400 にしない。
    // 画像データはプロンプトに載らない (prompt_eval_count が同一)。
    let app = test_app();

    let base = {
        let mut b = chat_body(Some(false));
        b["messages"] = json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]);
        b
    };
    let base_r = post(&app, "/api/chat", &base).await;
    assert_eq!(base_r.status, StatusCode::OK, "base: {}", base_r.body);
    let base = base_r.json();
    let base_prompt = base["prompt_eval_count"].as_u64().unwrap();
    let base_text = base["message"]["content"].as_str().unwrap().to_string();

    let mut with_img = chat_body(Some(false));
    with_img["messages"] = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello",
         "images": ["aGVsbG8=", "d29ybGQ="]},
    ]);
    let r = post(&app, "/api/chat", &with_img).await;
    assert_eq!(r.status, StatusCode::OK, "images: {}", r.body);
    let v = r.json();
    assert_eq!(v["done"], true, "{v}");
    assert_eq!(
        v["prompt_eval_count"].as_u64().unwrap(),
        base_prompt,
        "画像がプロンプトに載っている: {v}"
    );
    assert_eq!(v["message"]["content"].as_str().unwrap(), base_text, "{v}");
}

#[tokio::test]
async fn malformed_images_field_forms_do_not_panic() {
    // `images` は `OllamaMessage` の未知キーなので、どんな型でも serde が捨てる。
    let app = test_app();
    for images in [
        json!("aGVsbG8="),
        json!(42),
        json!(true),
        json!(null),
        json!({"data": "aGVsbG8="}),
        json!([{"data": "x"}, 42, null]),
        json!([["nested"]]),
    ] {
        let mut body = chat_body(Some(false));
        body["messages"] = json!([
            {"role": "user", "content": "hello", "images": images.clone()},
        ]);
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::OK, "images = {images}: {}", r.body);
        let v = r.json();
        assert_eq!(v["done"], true, "images = {images}: {v}");
    }
}

#[tokio::test]
async fn content_image_parts_are_dropped_and_do_not_change_prompt() {
    let app = test_app();

    let text_only = {
        let mut b = chat_body(Some(false));
        b["messages"] = json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]);
        b
    };
    let base_r = post(&app, "/api/chat", &text_only).await;
    assert_eq!(base_r.status, StatusCode::OK, "base: {}", base_r.body);
    let base = base_r.json();
    let base_prompt = base["prompt_eval_count"].as_u64().unwrap();

    let with_image = {
        let mut b = chat_body(Some(false));
        b["messages"] = json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": [
                {"type": "text", "text": "hello"},
                {"type": "image", "image": "aGVsbG8="},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]},
        ]);
        b
    };
    let r = post(&app, "/api/chat", &with_image).await;
    assert_eq!(r.status, StatusCode::OK, "image parts: {}", r.body);
    let v = r.json();
    assert_eq!(
        v["prompt_eval_count"].as_u64().unwrap(),
        base_prompt,
        "画像 part がテキストに混入している: {v}"
    );
}

#[tokio::test]
async fn image_only_message_does_not_panic() {
    let app = test_app();
    let mut body = chat_body(Some(false));
    body["messages"] = json!([
        {"role": "user", "content": [
            {"type": "image", "image": "aGVsbG8="},
        ]},
    ]);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "image-only: {}", r.body);
    let v = r.json();
    assert_eq!(v["done"], true, "{v}");
    assert_eq!(v["message"]["role"], "assistant");
}

#[tokio::test]
async fn unknown_multimodal_part_types_and_content_forms_do_not_panic() {
    let app = test_app();

    // 未知 part 型 (audio / video / 数値 / null / 入れ子配列 / text 欠落)
    let mut body = chat_body(Some(false));
    body["messages"] = json!([
        {"role": "user", "content": [
            {"type": "audio", "audio": "AAAA"},
            {"type": "video", "video": "AAAA"},
            {"type": "text", "text": "hello"},
            {"type": "text"},          // text 欠落 → 空
            42, null, ["nested"],      // 非 part
            {"no_type": true},
        ]},
    ]);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "unknown parts: {}", r.body);
    assert_eq!(r.json()["done"], true, "{}", r.body);

    // content 自体が非文字列 / 非配列 (数値・bool・object) でも 500 にしない。
    for content in [json!(42), json!(true), json!({"k": "v"})] {
        let mut body = chat_body(Some(false));
        body["messages"] = json!([{"role": "user", "content": content.clone()}]);
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::OK, "content = {content}: {}", r.body);
        assert_eq!(r.json()["done"], true, "content = {content}: {}", r.body);
    }

    // content 欠落 / null も空テキストとして通る。
    for content in [Value::Null] {
        let mut body = chat_body(Some(false));
        body["messages"] = json!([{"role": "user", "content": content}]);
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::OK, "content = null: {}", r.body);
    }
    let mut body = chat_body(Some(false));
    body["messages"] = json!([{"role": "user"}]);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "content missing: {}", r.body);
}

// ---------------------------------------------------------------------------
// 4. keep_alive の形 (受理して無視、結果を変えない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn keep_alive_all_forms_are_accepted_and_have_no_effect() {
    let app = test_app();

    let base_body = chat_body(Some(false));
    let base_r = post(&app, "/api/chat", &base_body).await;
    assert_eq!(base_r.status, StatusCode::OK, "base: {}", base_r.body);
    let base = base_r.json();
    let base_text = base["message"]["content"].as_str().unwrap().to_string();
    let base_eval = base["eval_count"].as_u64().unwrap();
    let base_reason = base["done_reason"].as_str().unwrap().to_string();

    let forms: Vec<(&str, Value)> = vec![
        ("string 5m", json!("5m")),
        ("string 0", json!("0")),
        ("string empty", json!("")),
        ("int 0", json!(0)),
        ("int 300", json!(300)),
        ("int -1", json!(-1)),
        ("float", json!(1.5)),
        ("null", Value::Null),
        ("object", json!({"unused": true})),
        ("array", json!([1, 2, 3])),
        ("bool", json!(true)),
    ];

    for (label, ka) in forms {
        for stream in [false, true] {
            let mut body = chat_body(Some(stream));
            body["keep_alive"] = ka.clone();
            let r = post(&app, "/api/chat", &body).await;
            assert_eq!(r.status, StatusCode::OK, "keep_alive {label} stream={stream}: {}", r.body);

            let (v, text) = if stream {
                let lines = ndjson_strict(&r.body);
                (lines.last().unwrap().clone(), join_deltas(&lines))
            } else {
                let v = r.json();
                let t = v["message"]["content"].as_str().unwrap().to_string();
                (v, t)
            };
            assert_eq!(v["done"], true, "keep_alive {label} stream={stream}: {v}");
            assert_eq!(
                v["done_reason"].as_str().unwrap(),
                base_reason,
                "keep_alive {label} stream={stream}: done_reason が変わった: {v}"
            );
            assert_eq!(
                v["eval_count"].as_u64().unwrap(),
                base_eval,
                "keep_alive {label} stream={stream}: eval_count が変わった: {v}"
            );
            assert_eq!(text, base_text, "keep_alive {label} stream={stream}: 本文が変わった");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. done_reason の写像と chat/generate の一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_done_reason_is_length_when_num_predict_is_hit() {
    let app = test_app();
    for n in [1u64, 3, 6] {
        for stream in [false, true] {
            let mut body = chat_body(Some(stream));
            body["options"]["num_predict"] = json!(n);
            let r = post(&app, "/api/chat", &body).await;
            assert_eq!(r.status, StatusCode::OK, "n = {n} stream = {stream}: {}", r.body);

            let v = if stream {
                ndjson_strict(&r.body).last().unwrap().clone()
            } else {
                r.json()
            };
            assert_eq!(v["done"], true, "n = {n} stream = {stream}: {v}");
            assert_eq!(v["eval_count"], n, "n = {n} stream = {stream}: {v}");
            assert_eq!(v["done_reason"], "length", "n = {n} stream = {stream}: {v}");
        }
    }
}

#[tokio::test]
async fn chat_done_reason_is_stop_on_eos() {
    let app = test_app();
    for stream in [false, true] {
        let mut body = chat_body(Some(stream));
        body["options"]["num_predict"] = json!(64);
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::OK, "stream = {stream}: {}", r.body);

        let (v, text) = if stream {
            let lines = ndjson_strict(&r.body);
            (lines.last().unwrap().clone(), join_deltas(&lines))
        } else {
            let v = r.json();
            let t = v["message"]["content"].as_str().unwrap().to_string();
            (v, t)
        };
        assert_eq!(v["done_reason"], "stop", "stream = {stream}: {v}");
        assert!(
            v["eval_count"].as_u64().unwrap() <= 16,
            "EOS 前に生成しすぎ: stream = {stream}: {v}"
        );
        assert!(!text.is_empty(), "stream = {stream} 本文が空: {v}");
    }
}

#[tokio::test]
async fn chat_done_reason_is_stop_on_stop_sequence() {
    let app = test_app();

    // 停止列なしで全文を取り、最後の語を停止列にする。
    let mut full_body = chat_body(Some(false));
    full_body["options"]["num_predict"] = json!(64);
    let full = post(&app, "/api/chat", &full_body).await;
    assert_eq!(full.status, StatusCode::OK, "full: {}", full.body);
    let full_text = full.json()["message"]["content"].as_str().unwrap().to_string();
    let last_word = full_text
        .split_whitespace()
        .last()
        .expect("生成本文が空")
        .to_string();

    let mut body = chat_body(Some(true));
    body["options"]["num_predict"] = json!(64);
    body["options"]["stop"] = json!([last_word.clone()]);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "stop: {}", r.body);
    let lines = ndjson_strict(&r.body);
    let last = lines.last().unwrap();
    assert_eq!(last["done_reason"], "stop", "stop sequence: {last}");
    assert!(
        !join_deltas(&lines).contains(&last_word),
        "停止列 {last_word:?} が本文に残る: {:?}",
        join_deltas(&lines)
    );
}

#[tokio::test]
async fn done_reason_matches_between_chat_and_generate() {
    let app = test_app();
    for n in [1u64, 6, 64] {
        let mut chat = chat_body(Some(false));
        chat["options"]["num_predict"] = json!(n);
        let c = post(&app, "/api/chat", &chat).await;
        assert_eq!(c.status, StatusCode::OK, "chat n = {n}: {}", c.body);

        let mut gen = gen_body(Some(false));
        gen["options"]["num_predict"] = json!(n);
        let g = post(&app, "/api/generate", &gen).await;
        assert_eq!(g.status, StatusCode::OK, "generate n = {n}: {}", g.body);

        assert_eq!(
            c.json()["done_reason"],
            g.json()["done_reason"],
            "n = {n}: chat と generate で done_reason が違う"
        );
    }
}

#[tokio::test]
async fn done_reason_only_appears_on_final_ndjson_line() {
    let app = test_app();
    let mut body = chat_body(Some(true));
    body["options"]["num_predict"] = json!(6);
    let r = post(&app, "/api/chat", &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let lines = ndjson_strict(&r.body);
    assert!(lines.len() >= 2, "行が少なすぎる: {lines:?}");
    for (i, l) in lines.iter().take(lines.len() - 1).enumerate() {
        assert_eq!(l["done"], false, "line {i} が done:true: {l}");
        assert!(
            l.get("done_reason").is_none(),
            "中間行に done_reason が載っている: line {i}: {l}"
        );
    }
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true, "最終行 = {last}");
    assert_eq!(last["done_reason"], "length", "最終行 = {last}");
}

#[tokio::test]
async fn done_reason_values_are_limited_to_length_or_stop() {
    let app = test_app();
    for n in [1u64, 4, 64] {
        let mut body = chat_body(Some(false));
        body["options"]["num_predict"] = json!(n);
        let r = post(&app, "/api/chat", &body).await;
        assert_eq!(r.status, StatusCode::OK, "n = {n}: {}", r.body);
        let reason = r.json()["done_reason"].as_str().unwrap().to_string();
        assert!(
            reason == "length" || reason == "stop",
            "n = {n}: 想定外の done_reason {reason:?}"
        );
    }
}
