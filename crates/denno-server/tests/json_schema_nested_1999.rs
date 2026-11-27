//! Task 1999: `response_format` の入れ子型とエラー境界。
//!
//! `json_schema_edge_999.rs` (エッジ全般) と `openai_response_format_1616.rs`
//! (受理/拒否の監査) を補い、次の 5 群だけを固定する:
//!
//! 1. 深い object / array のネストが深さ上限ちょうどまで受理され、+1 で
//!    パス付きのエラーになること。
//! 2. enum (文字列/整数/真偽値/null) と boolean / number / null 型が
//!    スキーマ本文のまま指示へ載ること。
//! 3. array の `items` (boolean サブスキーマ / null / tuple) の境界。
//! 4. `name` / `schema` 欠落と `response_format.type` 不正が
//!    OpenAI 形式の 400 になること。
//! 5. 同じ入れ子スキーマで非ストリームと SSE のプロンプト・本文が一致すること。
//!
//! 生成は denno-engine の決定的ダミーモデル + ダミートークナイザのみを使う
//! (モデル DL / GPU / ネットワーク不要)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::json_schema::{JsonSchemaSpec, MAX_SCHEMA_DEPTH};
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 4096;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// 決定的ダミーモデル。peak = 直前トークン + 1。
/// 最初の forward で受け取ったプロンプトのトークン列を 1 回だけ記録する。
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

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn sse_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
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

fn schema_body(stream: bool, strict: bool, name: &str, schema: Value) -> Value {
    body_with_format(
        stream,
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "strict": strict,
                "schema": schema,
            },
        }),
    )
}

fn spec(schema: Value, strict: bool) -> JsonSchemaSpec {
    JsonSchemaSpec {
        name: "nested_1999".to_string(),
        description: None,
        schema,
        strict,
    }
}

/// 深さ `levels` の配列スキーマ。最深の葉 (string) は深さ `levels`。
fn nested_arrays(levels: usize) -> Value {
    let mut s = json!({"type": "string"});
    for _ in 0..levels {
        s = json!({"type": "array", "items": s});
    }
    s
}

/// strict でも通る深さ `levels` の object 連鎖。
/// 各段は `additionalProperties: false` と `required: ["n"]` を満たす。
fn nested_objects(levels: usize) -> Value {
    let mut s = json!({"type": "string"});
    for _ in 0..levels {
        s = json!({
            "type": "object",
            "properties": {"n": s},
            "required": ["n"],
            "additionalProperties": false,
        });
    }
    s
}

/// エラーエンベロープの共通形 (`error` は 4 キーだけ)。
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
        err["param"]
            .as_str()
            .map(|p| !p.is_empty())
            .unwrap_or(false),
        "{label}: param が空: {v}"
    );
    let msg = err["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "{label}: message が空: {v}");
    for leak in ["panicked", "unwrap()", "src/"] {
        assert!(!msg.contains(leak), "{label}: message に内部情報: {msg}");
    }
}

// ---------------------------------------------------------------------------
// 1. 深いネストの境界
// ---------------------------------------------------------------------------

/// object 連鎖は深さ上限ちょうどで受理され、+1 でパス付きのエラー。
/// strict でも各段の required / additionalProperties を満たせば通る。
#[test]
fn nested_object_chain_hits_depth_limit_exactly() {
    let ok = nested_objects(MAX_SCHEMA_DEPTH);
    for strict in [true, false] {
        spec(ok.clone(), strict)
            .validate()
            .unwrap_or_else(|e| panic!("strict={strict} で深さ上限は受理されるべき: {e}"));
    }

    let h = spec(ok, true).hint();
    assert_eq!(
        h.matches("\"additionalProperties\":false").count(),
        MAX_SCHEMA_DEPTH,
        "各段の additionalProperties が指示から落ちている: {h}"
    );

    let too_deep = nested_objects(MAX_SCHEMA_DEPTH + 1);
    let e = spec(too_deep, false).validate().unwrap_err();
    assert!(e.contains("nested too deeply"), "{e}");
    assert!(e.contains("$.properties.n"), "パスが無い: {e}");

    // strict でも同じ位置で止まる。
    let e = spec(nested_objects(MAX_SCHEMA_DEPTH + 1), true)
        .validate()
        .unwrap_err();
    assert!(e.contains("nested too deeply"), "{e}");
}

/// 配列の items 連鎖でも上限は同じ (object と混在しても段数を数える)。
#[test]
fn mixed_object_array_nesting_counts_total_depth() {
    // object 連鎖の最深部を配列で包む: 葉の深さは MAX + 1。
    let mut s = json!({"type": "string"});
    for _ in 0..MAX_SCHEMA_DEPTH {
        s = json!({
            "type": "object",
            "properties": {"n": s},
            "required": ["n"],
            "additionalProperties": false,
        });
    }
    let e = spec(json!({"type": "array", "items": s}), false)
        .validate()
        .unwrap_err();
    assert!(e.contains("nested too deeply"), "{e}");
    assert!(e.contains("$.items.properties.n"), "{e}");
}

// ---------------------------------------------------------------------------
// 2. enum とスカラー型
// ---------------------------------------------------------------------------

/// enum の値は順序も型もそのまま指示へ載る。boolean / number / null 型も
/// 単独スキーマとして両モードで受理される。
#[test]
fn enum_values_and_scalar_types_are_preserved() {
    let schema = json!({
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["alpha", "beta", "gamma"]},
            "level": {"type": "integer", "enum": [1, 2, 3]},
            "flag": {"type": "boolean", "enum": [true, false]},
            "nothing": {"type": "null", "enum": [null]},
            "ratio": {"type": "number"},
        },
        "required": ["kind", "level", "flag", "nothing", "ratio"],
        "additionalProperties": false,
    });
    for strict in [true, false] {
        spec(schema.clone(), strict)
            .validate()
            .unwrap_or_else(|e| panic!("strict={strict}: {e}"));
    }

    let h = spec(schema, true).hint();
    for needle in [
        "\"enum\":[\"alpha\",\"beta\",\"gamma\"]",
        "\"enum\":[1,2,3]",
        "\"enum\":[true,false]",
        "\"enum\":[null]",
        "\"type\":\"boolean\"",
        "\"type\":\"number\"",
        "\"type\":\"null\"",
    ] {
        assert!(h.contains(needle), "hint に {needle} が無い: {h}");
    }

    // 各スカラー型は単独スキーマとして両モードで受理。
    for ty in ["string", "number", "integer", "boolean", "null"] {
        for strict in [true, false] {
            spec(json!({"type": ty}), strict)
                .validate()
                .unwrap_or_else(|e| panic!("type={ty} strict={strict}: {e}"));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. array の items 境界
// ---------------------------------------------------------------------------

/// `items` の boolean サブスキーマと null (未指定扱い) は受理。
/// tuple 形式 (配列) は 400 相当、深い配列は上限で止まる。
#[test]
fn array_items_boolean_null_and_tuple_boundaries() {
    for strict in [true, false] {
        for items in [json!(true), json!(false)] {
            spec(json!({"type": "array", "items": items}), strict)
                .validate()
                .unwrap_or_else(|e| panic!("strict={strict}: {e}"));
        }
        // items: null は「items 無し」と同じ。
        spec(json!({"type": "array", "items": null}), strict)
            .validate()
            .unwrap_or_else(|e| panic!("items:null strict={strict}: {e}"));
        // 深さ上限ちょうど / +1。
        spec(nested_arrays(MAX_SCHEMA_DEPTH), strict)
            .validate()
            .unwrap_or_else(|e| panic!("strict={strict} 深さ上限: {e}"));
        let e = spec(nested_arrays(MAX_SCHEMA_DEPTH + 1), strict)
            .validate()
            .unwrap_err();
        assert!(e.contains("nested too deeply"), "{e}");
    }

    // tuple 形式は配列として解釈しない。
    let e = spec(
        json!({"type": "array", "items": [{"type": "string"}]}),
        false,
    )
    .validate()
    .unwrap_err();
    assert!(e.contains("tuple form is not supported"), "{e}");
    assert!(e.contains("$.items"), "{e}");

    // 配列 + enum の入れ子は指示にそのまま載る。
    let s = json!({
        "type": "array",
        "items": {"type": "string", "enum": ["x", "y", "z"]},
        "minItems": 1,
        "maxItems": 3,
    });
    let h = spec(s, false).hint();
    assert!(h.contains("\"enum\":[\"x\",\"y\",\"z\"]"), "{h}");
    assert!(h.contains("\"minItems\":1"), "{h}");
    assert!(h.contains("\"maxItems\":3"), "{h}");
}

// ---------------------------------------------------------------------------
// 4. name / schema 欠落と type 不正 (ルータ経由 400)
// ---------------------------------------------------------------------------

/// `json_schema` 直下の必須フィールド欠落は
/// `param = response_format.json_schema` の 400。
#[tokio::test]
async fn missing_name_and_schema_fields_are_400() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "json_schema 欠落",
            json!({"type": "json_schema"}),
            "json_schema",
        ),
        (
            "json_schema が null",
            json!({"type": "json_schema", "json_schema": null}),
            "must be a JSON object",
        ),
        (
            "name 欠落",
            json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}),
            "name",
        ),
        (
            "name が数値",
            json!({"type": "json_schema", "json_schema": {"name": 7, "schema": {"type": "string"}}}),
            "name",
        ),
        (
            "name が空",
            json!({"type": "json_schema", "json_schema": {"name": "", "schema": {"type": "string"}}}),
            "non-empty",
        ),
        (
            "name が空白のみ",
            json!({"type": "json_schema", "json_schema": {"name": " \t ", "schema": {"type": "string"}}}),
            "non-empty",
        ),
        (
            "schema 欠落",
            json!({"type": "json_schema", "json_schema": {"name": "n"}}),
            "schema is required",
        ),
        (
            "schema が null",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": null}}),
            "must be a JSON object or a boolean",
        ),
        (
            "schema が配列",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": []}}),
            "must be a JSON object or a boolean",
        ),
        (
            "schema が数値",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": 3}}),
            "must be a JSON object or a boolean",
        ),
        (
            "schema が文字列",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": "nope"}}),
            "must be a JSON object or a boolean",
        ),
    ];

    for (label, fmt, needle) in cases {
        let (status, v) = post(&app, body_with_format(false, fmt)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {v}");
        assert_error_envelope(&v, label);
        let param = v["error"]["param"].as_str().unwrap_or_default();
        assert!(
            param.starts_with("response_format.json_schema"),
            "{label}: param = {param}"
        );
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(msg.contains(needle), "{label}: message = {msg}");
    }
}

/// `response_format.type` の未知値・型違い・欠落は
/// `param = response_format.type` の 400。`null` だけは未指定扱いで 200。
#[tokio::test]
async fn invalid_response_format_type_variants_are_400() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value)> = vec![
        ("未知 type yaml", json!({"type": "yaml"})),
        ("未知 type json", json!({"type": "json"})),
        ("大文字 JSON_SCHEMA", json!({"type": "JSON_SCHEMA"})),
        ("ハイフン json-schema", json!({"type": "json-schema"})),
        ("空文字", json!({"type": ""})),
        ("type 欠落", json!({})),
        ("type が null", json!({"type": null})),
        ("type が数値", json!({"type": 7})),
        ("type が bool", json!({"type": true})),
        ("type が配列", json!({"type": ["json_object"]})),
        ("type が object", json!({"type": {"name": "json_object"}})),
        ("response_format が文字列", json!("json_object")),
        ("response_format が配列", json!([{"type": "json_object"}])),
        ("response_format が数値", json!(3)),
        ("response_format が bool", json!(true)),
    ];

    for (label, fmt) in cases {
        let (status, v) = post(&app, body_with_format(false, fmt)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {v}");
        assert_error_envelope(&v, label);
        assert_eq!(v["error"]["param"], "response_format.type", "{label}: {v}");
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            msg.starts_with("response_format"),
            "{label}: message = {msg}"
        );
    }

    // null は未指定と同じ (400 にしない)。
    let (status, v) = post(&app, body_with_format(false, Value::Null)).await;
    assert_eq!(status, StatusCode::OK, "null: {v}");
}

/// 深すぎる入れ子はルータでも 400。stream: true でも SSE ではなく
/// JSON の 400 を返し、[DONE] を流さない。
#[tokio::test]
async fn too_deep_nested_schema_is_clean_400_both_routes() {
    let app = app_with_capture().0;
    let deep = nested_objects(MAX_SCHEMA_DEPTH + 2);

    let (status, v) = post(&app, schema_body(false, false, "deep", deep.clone())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_error_envelope(&v, "non-stream deep");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("nested too deeply"), "message = {msg}");
    assert!(msg.contains("$.properties.n"), "message = {msg}");

    let body = schema_body(true, false, "deep", deep).to_string();
    let (status, ct, text) = post_raw(&app, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "stream: {text}");
    assert!(
        ct.unwrap_or_default().starts_with("application/json"),
        "SSE ヘッダが付いている: {text}"
    );
    assert!(!text.contains("data: [DONE]"), "SSE 本文: {text}");
    let v: Value = serde_json::from_str(&text).expect("JSON でない");
    assert_error_envelope(&v, "stream deep");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("nested too deeply"),
        "{v}"
    );
}

// ---------------------------------------------------------------------------
// 5. 非ストリームと SSE の一致
// ---------------------------------------------------------------------------

/// 同じ入れ子スキーマなら、非ストリームと SSE で
/// モデルが受け取るプロンプトと生成本文が一致する。
#[tokio::test]
async fn streaming_matches_non_streaming_for_nested_schema() {
    let schema = json!({
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "degraded", "failed"]},
            "metrics": {
                "type": "object",
                "properties": {
                    "ratio": {"type": "number"},
                    "active": {"type": "boolean"},
                    "note": {"type": "null"},
                },
                "required": ["ratio", "active", "note"],
                "additionalProperties": false,
            },
            "codes": {"type": "array", "items": {"type": "integer"}, "maxItems": 4},
        },
        "required": ["status", "metrics", "codes"],
        "additionalProperties": false,
    });

    let (app, seen) = app_with_capture();
    let (status, v) = post(&app, schema_body(false, true, "nested", schema.clone())).await;
    assert_eq!(status, StatusCode::OK, "non-stream: {v}");
    let prompt = seen.lock().unwrap()[0].clone();
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .expect("content が文字列でない")
        .to_string();
    assert!(!content.is_empty(), "content が空: {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");

    let (app_s, seen_s) = app_with_capture();
    let body = schema_body(true, true, "nested", schema).to_string();
    let (status, ct, text) = post_raw(&app_s, &body).await;
    assert_eq!(status, StatusCode::OK, "stream: {text}");
    assert!(
        ct.unwrap_or_default().starts_with("text/event-stream"),
        "content-type が SSE でない: {text}"
    );
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "終端が [DONE] でない"
    );
    let prompt_s = seen_s.lock().unwrap()[0].clone();
    assert_eq!(prompt_s, prompt, "プロンプトが経路で揺れた");

    let chunks = sse_chunks(&text);
    assert!(!chunks.is_empty(), "chunk が無い");
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk", "{c}");
    }
    let streamed = sse_content(&chunks);
    assert!(!streamed.is_empty(), "delta が空: {chunks:?}");
    assert_eq!(streamed, content, "SSE の本文が非ストリームと違う");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop", "{last}");
}

/// `json_object` でも SSE と非ストリームのプロンプト・本文が一致する。
#[tokio::test]
async fn streaming_matches_non_streaming_for_json_object() {
    let fmt = json!({"type": "json_object"});

    let (app, seen) = app_with_capture();
    let (status, v) = post(&app, body_with_format(false, fmt.clone())).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let prompt = seen.lock().unwrap()[0].clone();
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    let (app_s, seen_s) = app_with_capture();
    let (status, _, text) = post_raw(&app_s, &body_with_format(true, fmt).to_string()).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        seen_s.lock().unwrap()[0],
        prompt,
        "プロンプトが経路で揺れた"
    );
    assert_eq!(sse_content(&sse_chunks(&text)), content);
}
