//! task 3021: `response_format` (OpenAI 互換) の再監査。
//!
//! 対象は `POST /v1/chat/completions` の `response_format`:
//! `text` / `json_object` / `json_schema` / 未指定 / `null` / 未知 type /
//! 壊れた `json_schema` / サイズ超過スキーマ / 深すぎるスキーマ /
//! strict モードの制約違反。狙いは 2 つ:
//!
//! 1. 受理される形は 200、不正な形は **OpenAI 形式の 400 エンベロープ**
//!    (`message` / `type` / `param` / `code`) で返ることを固定する。
//! 2. **panic / 500 / 内部情報の漏れが無い** ことを固定する
//!    (どの形でも 200 か 400 のどちらかで、5xx を返さない)。
//!
//! ダミーモデル (tests/openai_response_format_1616.rs と同方式) を使い、
//! ネットワーク / sleep は使わない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::json_schema::{MAX_SCHEMA_BYTES, MAX_SCHEMA_DEPTH};
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;

/// 決定的ダミーモデル。peak = 直前トークン + 1。
/// 最初の forward で受け取ったプロンプトのトークン列を記録する。
struct CaptureModel {
    seen: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl Model for CaptureModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        {
            let mut seen = self.seen.lock().unwrap();
            if seen.is_empty() {
                seen.push(tokens.to_vec());
            }
        }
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

fn app_with_capture() -> (Router, Arc<Mutex<Vec<Vec<u32>>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(
        Box::new(CaptureModel { seen: seen.clone() }),
        tok,
        "denno-test",
        None,
    );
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
    (denno_server::router(state), seen)
}

fn chat_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn body_with_format(stream: bool, fmt: Value) -> Value {
    let mut b = chat_body(stream);
    b["response_format"] = fmt;
    b
}

async fn post_raw(app: &Router, body: &str) -> (StatusCode, Option<String>, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|v| v.to_str().unwrap_or_default().to_string());
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let (status, _, text) = post_raw(app, &body.to_string()).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v)
}

/// エラーの共通形。`error` は message / type / param / code の 4 キーだけ。
fn assert_error_envelope(v: &Value, label: &str) {
    let err = v
        .get("error")
        .unwrap_or_else(|| panic!("{label}: error が無い: {v}"));
    let obj = err
        .as_object()
        .unwrap_or_else(|| panic!("{label}: error が object でない: {v}"));
    let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "{label}: error のキー集合: {v}"
    );
    assert_eq!(err["type"], "invalid_request_error", "{label}: {v}");
    assert!(err["code"].is_null(), "{label}: code は null: {v}");
    assert!(
        err["param"].as_str().map(|p| !p.is_empty()).unwrap_or(false),
        "{label}: param が空: {v}"
    );
    let msg = err["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "{label}: message が空: {v}");
    for leak in ["panicked", "unwrap()", "src/", "backtrace"] {
        assert!(!msg.contains(leak), "{label}: message に内部情報: {msg}");
    }
}

fn object_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["answer", "confidence"],
        "additionalProperties": false,
    })
}

fn sdk_json_schema_format(schema: Value) -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "structured_answer",
            "description": "answer with confidence",
            "strict": true,
            "schema": schema,
        },
    })
}

// ---------------------------------------------------------------------------
// 受理される形 (200)
// ---------------------------------------------------------------------------

/// text / json_object / json_schema はすべて 200。
/// 未指定 / null / `{"type":"text"}` は同じプロンプトになる。
#[tokio::test]
async fn accepted_formats_are_200_and_text_is_prompt_identical() {
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for fmt in [None, Some(Value::Null), Some(json!({"type": "text"}))] {
        let (app, seen) = app_with_capture();
        let body = match &fmt {
            None => chat_body(false),
            Some(f) => body_with_format(false, f.clone()),
        };
        let (status, v) = post(&app, body).await;
        assert_eq!(status, StatusCode::OK, "fmt={fmt:?}: {v}");
        assert_eq!(v["object"], "chat.completion", "fmt={fmt:?}");
        prompts.push(seen.lock().unwrap()[0].clone());
    }
    assert_eq!(prompts[0], prompts[1], "null がプロンプトを変えている");
    assert_eq!(prompts[0], prompts[2], "text がプロンプトを変えている");

    for fmt in [
        json!({"type": "json_object"}),
        sdk_json_schema_format(object_schema()),
    ] {
        let (app, seen) = app_with_capture();
        let (status, v) = post(&app, body_with_format(false, fmt.clone())).await;
        assert_eq!(status, StatusCode::OK, "fmt={fmt}: {v}");
        assert_eq!(v["object"], "chat.completion", "fmt={fmt}");
        assert!(
            seen.lock().unwrap()[0].len() > prompts[0].len(),
            "hint がプロンプトへ入っていない: {fmt}"
        );
    }
}

/// 真偽値スキーマ (`true` / `false`) は受理される。
#[tokio::test]
async fn boolean_schemas_are_accepted() {
    let app = app_with_capture().0;
    for b in [true, false] {
        let schema = Value::Bool(b);
        let (status, v) = post(&app, body_with_format(false, sdk_json_schema_format(schema))).await;
        assert_eq!(status, StatusCode::OK, "schema={b}: {v}");
    }
}

/// 16 KiB 以内の大きめスキーマは受理される (上限の手前で落ちない)。
#[tokio::test]
async fn large_but_under_limit_schema_is_accepted() {
    let app = app_with_capture().0;
    // 余裕を見て上限の 3/4 程度に収める。
    let desc = "x".repeat(MAX_SCHEMA_BYTES / 4 * 3);
    let schema = json!({"type": "string", "description": desc});
    let (status, v) = post(&app, body_with_format(false, sdk_json_schema_format(schema))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
}

/// 同じスキーマはキー順が違っても同じプロンプトになる (hint の決定性)。
#[tokio::test]
async fn schema_key_order_does_not_change_prompt() {
    let a = json!({"type": "object", "properties": {"z": {"type": "string"}},
                   "required": ["z"], "additionalProperties": false});
    let b = json!({"additionalProperties": false, "required": ["z"],
                   "properties": {"z": {"type": "string"}}, "type": "object"});
    let (app_a, seen_a) = app_with_capture();
    let (s, _) = post(&app_a, body_with_format(false, sdk_json_schema_format(a))).await;
    assert_eq!(s, StatusCode::OK);
    let (app_b, seen_b) = app_with_capture();
    let (s, _) = post(&app_b, body_with_format(false, sdk_json_schema_format(b))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        seen_a.lock().unwrap()[0],
        seen_b.lock().unwrap()[0],
        "キー順でプロンプトが変わっている"
    );
}

// ---------------------------------------------------------------------------
// 400 になる形 (OpenAI エンベロープ)
// ---------------------------------------------------------------------------

/// 未知 type / type の型違い / type 欠落 / 非オブジェクトは
/// `param = "response_format.type"` の 400。`null` だけは 200。
#[tokio::test]
async fn malformed_response_format_type_is_clean_400() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value)> = vec![
        ("未知の type", json!({"type": "yaml"})),
        ("大文字の type", json!({"type": "JSON_OBJECT"})),
        ("空文字の type", json!({"type": ""})),
        ("type が null", json!({"type": null})),
        ("type が数値", json!({"type": 7})),
        ("type が bool", json!({"type": true})),
        ("type 欠落", json!({})),
        ("文字列", json!("json_object")),
        ("配列", json!([{"type": "json_object"}])),
        ("数値", json!(3)),
        ("bool", json!(true)),
    ];
    for (label, fmt) in cases {
        let (status, v) = post(&app, body_with_format(false, fmt.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {v}");
        assert_error_envelope(&v, label);
        assert_eq!(
            v["error"]["param"], "response_format.type",
            "{label}: param: {v}"
        );
        assert!(
            v["error"]["message"].as_str().unwrap().starts_with("response_format"),
            "{label}: message: {v}"
        );
    }
    // null は未指定扱い (400 ではない)
    let (status, v) = post(&app, body_with_format(false, Value::Null)).await;
    assert_eq!(status, StatusCode::OK, "null: {v}");
}

/// `json_schema` 側の形の不正は `param = "response_format.json_schema"` の 400。
#[tokio::test]
async fn malformed_json_schema_shape_is_clean_400() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value)> = vec![
        ("json_schema 欠落", json!({"type": "json_schema"})),
        ("json_schema が null", json!({"type": "json_schema", "json_schema": null})),
        ("json_schema が文字列", json!({"type": "json_schema", "json_schema": "nope"})),
        ("json_schema が配列", json!({"type": "json_schema", "json_schema": []})),
        (
            "name 欠落",
            json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}),
        ),
        (
            "name が空",
            json!({"type": "json_schema",
                   "json_schema": {"name": "  ", "schema": {"type": "string"}}}),
        ),
        (
            "schema 欠落",
            json!({"type": "json_schema", "json_schema": {"name": "n"}}),
        ),
        (
            "schema が数値",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": 1}}),
        ),
        (
            "schema が配列",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "schema": [{"type": "string"}]}}),
        ),
        (
            "strict が文字列",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "strict": "yes",
                                   "schema": {"type": "string"}}}),
        ),
        (
            "description が数値",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "description": 1,
                                   "schema": {"type": "string"}}}),
        ),
        (
            "strict: true で $ref",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "strict": true,
                                   "schema": {"$ref": "#/$defs/x"}}}),
        ),
        (
            "strict: true で oneOf",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "strict": true,
                                   "schema": {"oneOf": [{"type": "string"}]}}}),
        ),
        (
            "strict: true で additionalProperties 未指定",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "strict": true,
                                   "schema": {"type": "object",
                                              "properties": {"a": {"type": "string"}},
                                              "required": ["a"]}}}),
        ),
        (
            "strict: true で required 欠け",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "strict": true,
                                   "schema": {"type": "object",
                                              "properties": {"a": {"type": "string"}},
                                              "required": [],
                                              "additionalProperties": false}}}),
        ),
        (
            "未知の type 値 (schema 内)",
            json!({"type": "json_schema",
                   "json_schema": {"name": "n", "schema": {"type": "tuple"}}}),
        ),
    ];
    for (label, fmt) in cases {
        let (status, v) = post(&app, body_with_format(false, fmt.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {v}");
        assert_error_envelope(&v, label);
        let param = v["error"]["param"].as_str().unwrap_or_default();
        assert!(
            param.starts_with("response_format.json_schema"),
            "{label}: param = {param}"
        );
    }
}

/// サイズ上限は「ちょうど 16 KiB は受理、1 バイト超は 400」。
#[tokio::test]
async fn schema_size_boundary_is_exact() {
    let app = app_with_capture().0;
    let base = json!({"type": "string", "description": ""});
    let base_len = serde_json::to_string(&base).unwrap().len();
    let fill = MAX_SCHEMA_BYTES - base_len;
    let at = json!({"type": "string", "description": "x".repeat(fill)});
    assert_eq!(
        serde_json::to_string(&at).unwrap().len(),
        MAX_SCHEMA_BYTES,
        "テスト前提: ちょうど上限に揃えられていない"
    );
    let (status, v) = post(&app, body_with_format(false, sdk_json_schema_format(at))).await;
    assert_eq!(status, StatusCode::OK, "上限ちょうどは受理: {v}");

    let over = json!({"type": "string", "description": "x".repeat(fill + 1)});
    assert_eq!(
        serde_json::to_string(&over).unwrap().len(),
        MAX_SCHEMA_BYTES + 1
    );
    let (status, v) = post(&app, body_with_format(false, sdk_json_schema_format(over))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "1 バイト超は 400: {v}");
    assert_eq!(v["error"]["param"], "response_format.json_schema", "{v}");
}

/// ネスト上限は「深さ 16 は受理、17 は 400」。
#[tokio::test]
async fn schema_depth_boundary_is_exact() {
    fn nested(n: usize) -> Value {
        let mut s = json!({"type": "string"});
        for _ in 0..n {
            s = json!({"type": "array", "items": s});
        }
        s
    }
    let app = app_with_capture().0;
    let (status, v) = post(
        &app,
        body_with_format(false, sdk_json_schema_format(nested(MAX_SCHEMA_DEPTH))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "深さ {MAX_SCHEMA_DEPTH} は受理: {v}");
    let (status, v) = post(
        &app,
        body_with_format(false, sdk_json_schema_format(nested(MAX_SCHEMA_DEPTH + 1))),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "深さ {} は 400: {v}",
        MAX_SCHEMA_DEPTH + 1
    );
}

/// 16 KiB を超えるスキーマは `param = "response_format.json_schema"` の 400。
#[tokio::test]
async fn oversized_schema_is_clean_400() {
    let app = app_with_capture().0;
    let desc = "x".repeat(MAX_SCHEMA_BYTES + 1024);
    let schema = json!({"type": "string", "description": desc});
    let (status, v) = post(&app, body_with_format(false, sdk_json_schema_format(schema))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_error_envelope(&v, "oversized");
    assert_eq!(v["error"]["param"], "response_format.json_schema", "{v}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("too large"), "{msg}");
}

/// ネストが 16 段を超えるスキーマは 400。
#[tokio::test]
async fn too_deep_schema_is_clean_400() {
    let app = app_with_capture().0;
    let mut schema = json!({"type": "string"});
    for _ in 0..(MAX_SCHEMA_DEPTH + 1) {
        schema = json!({"type": "array", "items": schema});
    }
    let (status, v) = post(&app, body_with_format(false, sdk_json_schema_format(schema))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_error_envelope(&v, "too deep");
    assert_eq!(v["error"]["param"], "response_format.json_schema", "{v}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("nested too deeply"), "{msg}");
}

/// stream: true でも response_format の検証は先に走り、
/// SSE ではなく JSON の 400 を返す ([DONE] を流さない)。
#[tokio::test]
async fn invalid_format_on_stream_returns_plain_json_400() {
    let app = app_with_capture().0;
    let big = json!({"type": "string", "description": "x".repeat(MAX_SCHEMA_BYTES + 1024)});
    for (label, fmt) in [
        ("未知の type", json!({"type": "yaml"})),
        ("非オブジェクト", json!("json_object")),
        (
            "壊れた json_schema",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": 1}}),
        ),
        ("サイズ超過", sdk_json_schema_format(big)),
    ] {
        let body = body_with_format(true, fmt).to_string();
        let (status, ct, text) = post_raw(&app, &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {text}");
        let ct = ct.unwrap_or_default();
        assert!(
            ct.starts_with("application/json"),
            "{label}: SSE ヘッダが付いている: content-type = {ct}"
        );
        assert!(!text.contains("data: [DONE]"), "{label}: SSE 本文: {text}");
        let v: Value = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("{label}: JSON でない: {e}: {text}"));
        assert_error_envelope(&v, label);
    }
}

/// どの形でも 5xx / panic にならない (200 か 400 のどちらか)。
#[tokio::test]
async fn never_returns_5xx_for_any_response_format_shape() {
    let app = app_with_capture().0;
    let shapes: Vec<Value> = vec![
        Value::Null,
        json!(true),
        json!(false),
        json!(0),
        json!(""),
        json!([]),
        json!({}),
        json!({"type": "text", "extra": {"deep": [1, 2, 3]}}),
        json!({"type": "json_object"}),
        json!({"type": "json_schema"}),
        json!({"type": "json_schema", "json_schema": {"name": "n"}}),
        json!({"type": "json_schema", "json_schema": {"name": "n", "schema": true}}),
        json!({"type": "json_schema", "json_schema": {"name": "n", "schema": false}}),
        json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "null"}}}),
        json!({"type": "json_schema",
               "json_schema": {"name": "n", "schema": {"type": "object",
                                                       "properties": {}, "additionalProperties": false}}}),
        json!({"type": ["text", "json_object"]}),
    ];
    for fmt in shapes {
        let (status, text) = {
            let (s, _, t) = post_raw(&app, &body_with_format(false, fmt.clone()).to_string()).await;
            (s, t)
        };
        assert!(
            status == StatusCode::OK || status == StatusCode::BAD_REQUEST,
            "fmt={fmt}: status={status}: {text}"
        );
        if status == StatusCode::BAD_REQUEST {
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_error_envelope(&v, &format!("fmt={fmt}"));
        }
    }
}
