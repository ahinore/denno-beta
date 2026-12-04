//! task 4229: structured output (`response_format` / Ollama `format`) の
//! 深さ・参照・巨大入力・未対応キーワード境界。
//!
//! 既存の `openai_response_format_3021.rs` / `json_schema_nested_1999.rs` は
//! 受理形と 400 の基本を固定済み。ここでは境界だけを追加で固定する:
//!
//! 1. OpenAI `response_format` の `text` / `json_object` / `json_schema`
//!    (strict / 非 strict) と、`name` / `schema` 欠落・未知 type・
//!    null / 非オブジェクト payload の 400。
//! 2. 深さ 64 / 128 のスキーマ、循環 `$ref`、巨大 property 数、
//!    空 `required` / `enum`、未対応キーワード。**panic / stack overflow /
//!    5xx を出さない**こと。
//! 3. 受理される `json_object` / `json_schema` が stream / 非 stream の
//!    両方で内部エラー痕跡を漏らさず返ること。
//! 4. Ollama `format` の `"json"` / オブジェクトスキーマ / 不正値 / 深い・
//!    巨大なスキーマ。
//!
//! ダミーモデル + ダミートークナイザのみ (モデル DL / GPU / ネットワーク無し)。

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

async fn post_uri(app: &Router, uri: &str, body: &str) -> (StatusCode, Option<String>, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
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

async fn post_oa(app: &Router, body: &Value) -> (StatusCode, Value, String) {
    let (status, _, text) = post_uri(app, "/v1/chat/completions", &body.to_string()).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v, text)
}

async fn post_ollama(app: &Router, uri: &str, body: &Value) -> (StatusCode, Value, String) {
    let (status, _, text) = post_uri(app, uri, &body.to_string()).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v, text)
}

// ---------------------------------------------------------------------------
// body builders
// ---------------------------------------------------------------------------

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

fn ollama_chat_body(stream: bool, format: Option<Value>) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
    });
    if let Some(f) = format {
        b["format"] = f;
    }
    b
}

fn ollama_generate_body(stream: bool, format: Option<Value>) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "prompt": "hello",
        "stream": stream,
    });
    if let Some(f) = format {
        b["format"] = f;
    }
    b
}

/// `levels` 段の配列スキーマ (最深の葉は string)。
fn nested_arrays(levels: usize) -> Value {
    let mut s = json!({"type": "string"});
    for _ in 0..levels {
        s = json!({"type": "array", "items": s});
    }
    s
}

// ---------------------------------------------------------------------------
// assertions
// ---------------------------------------------------------------------------

const LEAK_NEEDLES: &[&str] = &["panicked", "unwrap()", "src/", "backtrace"];

fn assert_no_leak(text: &str, label: &str) {
    for needle in LEAK_NEEDLES {
        assert!(
            !text.contains(needle),
            "{label}: 内部情報 {needle:?} が漏れている: {text}"
        );
    }
}

/// OpenAI 形式の 400 エンベロープ。
///
/// `param` はスキーマ検証エラーでは非空文字列、JSON パース段で落ちた場合は
/// null になる (どちらも契約)。それ以外の形は 400 として不正。
fn assert_oa_error(v: &Value, label: &str) {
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
    if let Some(p) = err["param"].as_str() {
        assert!(!p.is_empty(), "{label}: param が空: {v}");
    } else {
        assert!(err["param"].is_null(), "{label}: param の型: {v}");
    }
    let msg = err["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "{label}: message が空: {v}");
    assert_no_leak(msg, label);
}

/// Ollama のエラー本文 `{"error": "..."}`。
fn assert_ollama_error(v: &Value, label: &str) {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{label}: 本文が object でない: {v}"));
    assert_eq!(obj.len(), 1, "{label}: キーが error だけではない: {v}");
    let msg = obj["error"]
        .as_str()
        .unwrap_or_else(|| panic!("{label}: error が文字列でない: {v}"));
    assert!(!msg.is_empty(), "{label}: error が空: {v}");
    assert_no_leak(msg, label);
}

fn first_prompt(seen: &Arc<Mutex<Vec<Vec<u32>>>>) -> Vec<u32> {
    seen.lock()
        .unwrap()
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("モデルが一度も呼ばれていない"))
}

// ---------------------------------------------------------------------------
// 1. OpenAI response_format の受理形 (stream / 非 stream)
// ---------------------------------------------------------------------------

/// `json_object` と `json_schema` (strict / 非 strict) は両モードで 200 を返し、
/// 本文に内部エラー痕跡を残さない。
#[tokio::test]
async fn openai_valid_formats_work_in_both_modes_without_leaks() {
    let object_schema = json!({
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["answer", "confidence"],
        "additionalProperties": false,
    });

    for stream in [false, true] {
        for (label, body) in [
            (
                "json_object",
                body_with_format(stream, json!({"type": "json_object"})),
            ),
            (
                "json_schema strict",
                schema_body(stream, true, "answer", object_schema.clone()),
            ),
            (
                "json_schema non-strict",
                schema_body(stream, false, "answer", object_schema.clone()),
            ),
        ] {
            let (app, _) = app_with_capture();
            let (status, v, raw) = post_oa(&app, &body).await;
            assert_eq!(status, StatusCode::OK, "{label} stream={stream}: {raw}");
            assert_no_leak(&raw, &format!("{label} stream={stream}"));
            if stream {
                assert!(
                    raw.contains("data: [DONE]"),
                    "{label} stream: SSE が [DONE] で終わらない: {raw}"
                );
            } else {
                assert_eq!(v["object"], "chat.completion", "{label}: {raw}");
                assert!(v.get("error").is_none(), "{label}: {raw}");
            }
        }
    }
}

/// `text` / `null` / 未指定はプロンプト不変。
#[tokio::test]
async fn openai_text_null_and_missing_formats_are_prompt_identical() {
    let mut prompts = Vec::new();
    for fmt in [None, Some(Value::Null), Some(json!({"type": "text"}))] {
        let (app, seen) = app_with_capture();
        let body = match fmt {
            None => chat_body(false),
            Some(ref f) => body_with_format(false, f.clone()),
        };
        let (status, v, raw) = post_oa(&app, &body).await;
        assert_eq!(status, StatusCode::OK, "fmt={fmt:?}: {raw}");
        assert_eq!(v["object"], "chat.completion", "fmt={fmt:?}: {raw}");
        prompts.push(first_prompt(&seen));
    }
    assert_eq!(prompts[0], prompts[1], "null がプロンプトを変えている");
    assert_eq!(prompts[0], prompts[2], "text がプロンプトを変えている");
}

// ---------------------------------------------------------------------------
// 2. OpenAI response_format の 400 境界
// ---------------------------------------------------------------------------

/// `name` / `schema` 欠落と payload の形の不正は OpenAI 形式の 400。
#[tokio::test]
async fn openai_missing_fields_and_bad_payloads_are_clean_400() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "name 欠落",
            json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}),
            "response_format.json_schema",
        ),
        (
            "name が数値",
            json!({"type": "json_schema",
                   "json_schema": {"name": 7, "schema": {"type": "string"}}}),
            "response_format.json_schema",
        ),
        (
            "name が空白",
            json!({"type": "json_schema",
                   "json_schema": {"name": "   ", "schema": {"type": "string"}}}),
            "response_format.json_schema",
        ),
        (
            "schema 欠落",
            json!({"type": "json_schema", "json_schema": {"name": "n"}}),
            "response_format.json_schema",
        ),
        (
            "schema が null",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": null}}),
            "response_format.json_schema",
        ),
        (
            "schema が配列",
            json!({"type": "json_schema", "json_schema": {"name": "n", "schema": []}}),
            "response_format.json_schema",
        ),
        (
            "json_schema が null",
            json!({"type": "json_schema", "json_schema": null}),
            "response_format.json_schema",
        ),
        (
            "json_schema が文字列",
            json!({"type": "json_schema", "json_schema": "nope"}),
            "response_format.json_schema",
        ),
        ("未知 type", json!({"type": "yaml"}), "response_format.type"),
        ("type 欠落", json!({}), "response_format.type"),
        (
            "type が null",
            json!({"type": null}),
            "response_format.type",
        ),
        (
            "payload が文字列",
            json!("json_object"),
            "response_format.type",
        ),
        (
            "payload が配列",
            json!([{"type": "json_object"}]),
            "response_format.type",
        ),
        ("payload が数値", json!(3), "response_format.type"),
        ("payload が bool", json!(true), "response_format.type"),
    ];

    for (label, fmt, param_prefix) in cases {
        let (status, v, raw) = post_oa(&app, &body_with_format(false, fmt)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {raw}");
        assert_oa_error(&v, label);
        let param = v["error"]["param"].as_str().unwrap_or_default();
        assert!(
            param.starts_with(param_prefix),
            "{label}: param = {param:?} (期待 prefix {param_prefix})"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 深いネスト (64 / 128)
// ---------------------------------------------------------------------------

/// 深さ 64 / 128 のスキーマは、検証段でも JSON パース段でも 400 で止まり、
/// panic / stack overflow / 5xx を出さない。深さ上限ちょうど (16) は 200。
#[tokio::test]
async fn openai_depth_64_and_128_are_bounded_400() {
    let app = app_with_capture().0;

    // 上限ちょうどは受理。
    let (status, _, raw) = post_oa(
        &app,
        &schema_body(false, false, "ok", nested_arrays(MAX_SCHEMA_DEPTH)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "深さ上限: {raw}");

    for depth in [64usize, 128usize] {
        for strict in [false, true] {
            let (status, v, raw) = post_oa(
                &app,
                &schema_body(false, strict, "deep", nested_arrays(depth)),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "深さ {depth} strict={strict}: 400 でない: {raw}"
            );
            assert_oa_error(&v, &format!("深さ {depth} strict={strict}"));
            let msg = v["error"]["message"].as_str().unwrap_or_default();
            if msg.contains("nested too deeply") {
                // 検証段で落ちた場合はパス付きの param が付く。
                assert_eq!(
                    v["error"]["param"], "response_format.json_schema",
                    "深さ {depth}: {raw}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 循環 $ref / 未対応キーワード
// ---------------------------------------------------------------------------

/// `$ref` は strict に関係なく 400 (`$ref` を解決しないので意味が変わる)。
/// 自己参照・相互参照・`$defs` 内チェーンも同じ。
#[tokio::test]
async fn openai_circular_and_chained_refs_are_rejected() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value)> = vec![
        ("自己参照 $ref", json!({"$ref": "#"})),
        (
            "自己参照 $ref (properties 内)",
            json!({"type": "object",
                   "properties": {"node": {"$ref": "#/$defs/node"}},
                   "required": ["node"], "additionalProperties": false}),
        ),
        (
            "$defs 内の相互参照",
            json!({"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},
                   "type": "object", "properties": {"x": {"$ref": "#/$defs/a"}},
                   "required": ["x"], "additionalProperties": false}),
        ),
        (
            "items 内 $ref",
            json!({"type": "array", "items": {"$ref": "#/definitions/n"}}),
        ),
    ];

    for (label, schema) in cases {
        for strict in [false, true] {
            let (status, v, raw) =
                post_oa(&app, &schema_body(false, strict, "ref", schema.clone())).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{label} strict={strict}: {raw}"
            );
            assert_oa_error(&v, &format!("{label} strict={strict}"));
            assert_eq!(
                v["error"]["param"], "response_format.json_schema",
                "{label}: {raw}"
            );
            let msg = v["error"]["message"].as_str().unwrap_or_default();
            if strict {
                // strict では $defs 自体が先に非対応キーワードとして弾かれる。
                assert!(
                    msg.contains("$ref") || msg.contains("$defs") || msg.contains("definitions"),
                    "{label}: message = {msg}"
                );
            } else {
                assert!(msg.contains("$ref"), "{label}: message = {msg}");
            }
        }
    }
}

/// strict で未対応のキーワードは 400、非 strict では受理して無視する。
#[tokio::test]
async fn openai_unsupported_keywords_strict_rejects_non_strict_accepts() {
    let app = app_with_capture().0;
    let keywords: &[(&str, Value)] = &[
        ("oneOf", json!([{"type": "string"}])),
        ("anyOf", json!([{"type": "string"}])),
        ("allOf", json!([{"type": "string"}])),
        ("not", json!({"type": "string"})),
        ("if", json!({"type": "string"})),
        ("then", json!({"type": "string"})),
        ("else", json!({"type": "string"})),
        ("patternProperties", json!({"^x": {"type": "string"}})),
        ("$defs", json!({"a": {"type": "string"}})),
        ("definitions", json!({"a": {"type": "string"}})),
        ("prefixItems", json!([{"type": "string"}])),
        ("unevaluatedProperties", json!(false)),
        ("unevaluatedItems", json!(false)),
        ("dependentSchemas", json!({"a": {"type": "string"}})),
    ];

    for (kw, value) in keywords {
        let mut schema = json!({"type": "string"});
        schema[*kw] = value.clone();

        // 非 strict は受理 (検査しない)。
        let (status, _, raw) =
            post_oa(&app, &schema_body(false, false, "kw", schema.clone())).await;
        assert_eq!(status, StatusCode::OK, "非 strict {kw}: {raw}");

        // strict は 400 でキーワード名を返す。
        let (status, v, raw) = post_oa(&app, &schema_body(false, true, "kw", schema)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "strict {kw}: {raw}");
        assert_oa_error(&v, &format!("strict {kw}"));
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(msg.contains(kw), "strict {kw}: message = {msg}");
    }
}

// ---------------------------------------------------------------------------
// 5. 巨大 property 数 / 空 required / 空 enum
// ---------------------------------------------------------------------------

/// 上限内の巨大 property 数は受理され、上限超は 400 (panic しない)。
#[tokio::test]
async fn openai_huge_property_counts_are_bounded() {
    let app = app_with_capture().0;

    let props = 256usize;
    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();
    for i in 0..props {
        let name = format!("p{i:04}");
        properties.insert(name.clone(), json!({"type": "string"}));
        required.push(Value::String(name));
    }
    let schema = json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    });
    let rendered_len = serde_json::to_string(&schema).unwrap().len();
    assert!(
        rendered_len < MAX_SCHEMA_BYTES,
        "テスト前提: {props} property が上限を超えている ({rendered_len} bytes)"
    );

    for strict in [false, true] {
        let (status, _, raw) =
            post_oa(&app, &schema_body(false, strict, "huge", schema.clone())).await;
        assert_eq!(status, StatusCode::OK, "strict={strict}: {raw}");
        assert_no_leak(&raw, "huge properties");
    }

    // 上限超: 400 で止まり、サイズの理由を返す。
    let mut over = serde_json::Map::new();
    for i in 0..4000usize {
        over.insert(format!("k{i:05}"), json!({"type": "string"}));
    }
    let over_schema = json!({"type": "object", "properties": over});
    let (status, v, raw) = post_oa(&app, &schema_body(false, false, "huge", over_schema)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "上限超: {raw}");
    assert_oa_error(&v, "上限超");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("too large"), "上限超: message = {msg}");
}

/// 空 `required` / 空 `enum` は型として妥当なので受理される。
#[tokio::test]
async fn openai_empty_required_and_enum_are_accepted() {
    let app = app_with_capture().0;
    let schemas = [
        json!({"type": "object", "properties": {}, "required": [],
               "additionalProperties": false}),
        json!({"type": "string", "enum": []}),
        json!({"type": "array", "items": {"type": "string", "enum": []},
               "minItems": 0, "maxItems": 0}),
    ];
    for (i, schema) in schemas.into_iter().enumerate() {
        for strict in [false, true] {
            let (status, _, raw) =
                post_oa(&app, &schema_body(false, strict, "empty", schema.clone())).await;
            assert_eq!(status, StatusCode::OK, "case {i} strict={strict}: {raw}");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Ollama format
// ---------------------------------------------------------------------------

/// `format: "json"` は /api/chat と /api/generate の両方で 200、
/// プロンプトに JSON 指示が足される (baseline より長い)。
#[tokio::test]
async fn ollama_format_json_accepted_and_adds_hint() {
    for (uri, body_of) in [
        (
            "/api/chat",
            ollama_chat_body as fn(bool, Option<Value>) -> Value,
        ),
        ("/api/generate", ollama_generate_body),
    ] {
        let (app, seen_base) = app_with_capture();
        let (status, _, raw) = post_uri(&app, uri, &body_of(false, None).to_string()).await;
        assert_eq!(status, StatusCode::OK, "{uri} baseline: {raw}");
        let baseline = first_prompt(&seen_base);

        let (app, seen) = app_with_capture();
        let (status, _, raw) =
            post_uri(&app, uri, &body_of(false, Some(json!("json"))).to_string()).await;
        assert_eq!(status, StatusCode::OK, "{uri} format=json: {raw}");
        let with_hint = first_prompt(&seen);
        assert!(
            with_hint.len() > baseline.len(),
            "{uri}: format=json がプロンプトを変えていない ({} vs {})",
            with_hint.len(),
            baseline.len()
        );
    }
}

/// オブジェクトスキーマは受理され、プロンプトへ埋め込まれる。
#[tokio::test]
async fn ollama_format_object_schema_accepted() {
    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": false,
    });
    for (uri, body_of) in [
        (
            "/api/chat",
            ollama_chat_body as fn(bool, Option<Value>) -> Value,
        ),
        ("/api/generate", ollama_generate_body),
    ] {
        let (app, seen_base) = app_with_capture();
        let (status, _, raw) = post_uri(&app, uri, &body_of(false, None).to_string()).await;
        assert_eq!(status, StatusCode::OK, "{uri} baseline: {raw}");
        let baseline = first_prompt(&seen_base);

        let (app, seen) = app_with_capture();
        let (status, v, raw) = post_ollama(&app, uri, &body_of(false, Some(schema.clone()))).await;
        assert_eq!(status, StatusCode::OK, "{uri} schema: {raw}");
        assert_eq!(v["done"], true, "{uri}: {raw}");
        let with_schema = first_prompt(&seen);
        assert!(
            with_schema.len() > baseline.len(),
            "{uri}: スキーマがプロンプトへ入っていない"
        );
    }
}

/// 不正な `format` 値 (未知の文字列・数値・null・配列・bool) は 400 にせず、
/// プロンプトも変えない。
#[tokio::test]
async fn ollama_invalid_format_values_are_ignored() {
    let (app, seen_base) = app_with_capture();
    let (status, _, raw) = post_uri(
        &app,
        "/api/chat",
        &ollama_chat_body(false, None).to_string(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "baseline: {raw}");
    let baseline = first_prompt(&seen_base);

    for fmt in [json!("xml"), json!(7), json!(null), json!([]), json!(true)] {
        let (app, seen) = app_with_capture();
        let (status, v, raw) = post_ollama(
            &app,
            "/api/chat",
            &ollama_chat_body(false, Some(fmt.clone())),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "format={fmt}: {raw}");
        assert_eq!(v["done"], true, "format={fmt}: {raw}");
        assert_eq!(
            first_prompt(&seen),
            baseline,
            "format={fmt} がプロンプトを変えている"
        );
    }
}

/// 深い / 巨大な `format` スキーマでも panic / 5xx を出さない。
/// - 深さ 64: 受理して埋め込む (200)。
/// - 深さ 128: JSON パース段の 400 か、受理のどちらか。5xx は不可。
/// - 32 KiB 超: 無視して baseline と同じプロンプト (200)。
#[tokio::test]
async fn ollama_deep_and_huge_format_schemas_are_bounded() {
    // 深さ 64
    let (app, seen_base) = app_with_capture();
    let (status, _, raw) = post_uri(
        &app,
        "/api/chat",
        &ollama_chat_body(false, None).to_string(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "baseline: {raw}");
    let baseline = first_prompt(&seen_base);

    let (app, seen) = app_with_capture();
    let (status, v, raw) = post_ollama(
        &app,
        "/api/chat",
        &ollama_chat_body(false, Some(nested_arrays(64))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "深さ 64: {raw}");
    assert_eq!(v["done"], true, "深さ 64: {raw}");
    assert!(
        first_prompt(&seen).len() > baseline.len(),
        "深さ 64 のスキーマがプロンプトへ入っていない"
    );

    // 深さ 128
    let (app, _) = app_with_capture();
    let (status, _, raw) = post_uri(
        &app,
        "/api/chat",
        &ollama_chat_body(false, Some(nested_arrays(128))).to_string(),
    )
    .await;
    assert!(
        status == StatusCode::OK || status == StatusCode::BAD_REQUEST,
        "深さ 128: 5xx / 想定外 status {status}: {raw}"
    );
    if status == StatusCode::BAD_REQUEST {
        let v: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
        assert_ollama_error(&v, "深さ 128");
    }

    // 32 KiB 超は無視 (プロンプト不変)
    let huge = json!({
        "type": "string",
        "description": "x".repeat(40 * 1024),
    });
    let (app, seen) = app_with_capture();
    let (status, v, raw) =
        post_ollama(&app, "/api/chat", &ollama_chat_body(false, Some(huge))).await;
    assert_eq!(status, StatusCode::OK, "巨大スキーマ: {raw}");
    assert_eq!(v["done"], true, "巨大スキーマ: {raw}");
    assert_eq!(
        first_prompt(&seen),
        baseline,
        "32 KiB 超のスキーマがプロンプトへ入っている"
    );
}

/// ストリームでも `format: "json"` は NDJSON を正常に閉じる。
#[tokio::test]
async fn ollama_format_json_streaming_closes_cleanly() {
    let (app, _) = app_with_capture();
    let (status, ct, raw) = post_uri(
        &app,
        "/api/chat",
        &ollama_chat_body(true, Some(json!("json"))).to_string(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "stream: {raw}");
    assert_eq!(
        ct.as_deref(),
        Some("application/x-ndjson"),
        "stream: content-type = {ct:?}"
    );
    let lines: Vec<Value> = raw
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).expect("NDJSON 行が JSON でない"))
        .collect();
    assert!(!lines.is_empty(), "stream: 行が無い: {raw}");
    assert_eq!(lines.last().unwrap()["done"], true, "stream: 最終行: {raw}");
    assert_no_leak(&raw, "ollama stream");
}
