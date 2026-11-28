//! Task 2524: JSON Schema の全プリミティブ型・required・additionalProperties と
//! 不正スキーマの 400 を固定する。
//!
//! `json_schema_edge_999.rs` / `json_schema_nested_1999.rs` /
//! `json_schema_audit_2096.rs` と重ならない角度だけを置く:
//!
//! 1. 7 種のプリミティブ型 (string / number / integer / boolean / null /
//!    array / object) をルート・プロパティ・items の各位置で受理し、
//!    スキーマ本文が指示 (hint) にそのまま載ること。
//! 2. `additionalProperties` の全形 (未指定 / null / true / false / スキーマ
//!    object / 不正型) と、strict 時の「properties を持つ object は false 必須」
//!    の境界。
//! 3. `required` の解釈 (配列以外は無視、未知キーは許容、strict では全列挙)。
//! 4. 不正スキーマ (未対応 type 名・型違い・$ref・strict 非対応キーワード・
//!    サイズ超過) がルータ経由で OpenAI 形式の 400 になること。
//!
//! 生成は denno-engine の決定的ダミーモデル + ダミートークナイザのみを使う
//! (モデル DL / GPU / ネットワーク不要)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::json_schema::{JsonSchemaSpec, MAX_SCHEMA_BYTES};
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// 決定的ダミーモデル。peak = 直前トークン + 1。
struct CaptureModel {
    seen: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl Model for CaptureModel {
    fn context(&self) -> usize {
        4096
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
        KvCache::new(1, 4, 4096)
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

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

fn chat_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn schema_body(strict: bool, schema: Value) -> Value {
    let mut b = chat_body();
    b["response_format"] = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "types_edge",
            "strict": strict,
            "schema": schema,
        },
    });
    b
}

fn spec(schema: Value, strict: bool) -> JsonSchemaSpec {
    JsonSchemaSpec {
        name: "types_edge".to_string(),
        description: None,
        schema,
        strict,
    }
}

/// 7 種のプリミティブ型名。
const PRIMITIVES: [&str; 7] = [
    "string", "number", "integer", "boolean", "null", "array", "object",
];

// ---------------------------------------------------------------------------
// 1. プリミティブ型の受理と hint への反映
// ---------------------------------------------------------------------------

/// 各プリミティブ型をルートスキーマとして単独で受理し、hint に型名が載る。
#[test]
fn each_primitive_type_is_accepted_as_root_schema() {
    for ty in PRIMITIVES {
        let s = json!({ "type": ty });
        for strict in [true, false] {
            spec(s.clone(), strict)
                .validate()
                .unwrap_or_else(|e| panic!("type={ty} strict={strict} で受理されるべき: {e}"));
        }
        let h = spec(s, false).hint();
        let needle = format!("\"type\":\"{ty}\"");
        assert!(
            h.contains(&needle),
            "type={ty} の hint に {needle} が無い: {h}"
        );
    }
}

/// 7 種すべてをプロパティに持つ object が strict / 非 strict で受理され、
/// hint に各型と required の全キーが載る。
#[test]
fn object_with_all_primitive_properties_accepted_in_both_modes() {
    let schema = json!({
        "type": "object",
        "properties": {
            "s": {"type": "string"},
            "n": {"type": "number"},
            "i": {"type": "integer"},
            "b": {"type": "boolean"},
            "z": {"type": "null"},
            "a": {"type": "array", "items": {"type": "string"}},
            "o": {
                "type": "object",
                "properties": {"k": {"type": "string"}},
                "required": ["k"],
                "additionalProperties": false,
            },
        },
        "required": ["s", "n", "i", "b", "z", "a", "o"],
        "additionalProperties": false,
    });

    for strict in [true, false] {
        spec(schema.clone(), strict)
            .validate()
            .unwrap_or_else(|e| panic!("strict={strict} で受理されるべき: {e}"));
    }

    let h = spec(schema, true).hint();
    for ty in PRIMITIVES {
        let needle = format!("\"type\":\"{ty}\"");
        assert!(h.contains(&needle), "hint に {needle} が無い: {h}");
    }
    assert!(
        h.contains("\"required\":[\"s\",\"n\",\"i\",\"b\",\"z\",\"a\",\"o\"]"),
        "required が hint に載っていない: {h}"
    );
}

/// 各プリミティブ型を items に置いた array スキーマが受理される
/// (プリミティブ判定がネスト位置でも効く)。
#[test]
fn each_primitive_type_is_accepted_as_array_items() {
    for ty in PRIMITIVES {
        let s = json!({"type": "array", "items": {"type": ty}, "minItems": 0, "maxItems": 8});
        for strict in [true, false] {
            spec(s.clone(), strict)
                .validate()
                .unwrap_or_else(|e| panic!("items type={ty} strict={strict}: {e}"));
        }
        // 二次元 (array of array of primitive)
        let nested = json!({"type": "array", "items": {"type": "array", "items": {"type": ty}}});
        spec(nested, false)
            .validate()
            .unwrap_or_else(|e| panic!("nested items type={ty}: {e}"));
    }
}

/// `type` を省略 / null にしたノードは型検査を素通しする (JSON Schema では
/// 「任意の型」)。既存挙動の固定。
#[test]
fn missing_or_null_type_is_unconstrained() {
    for s in [
        json!({"description": "no type"}),
        json!({"type": null}),
        json!({"properties": {"a": {"type": "string"}}}),
    ] {
        for strict in [true, false] {
            spec(s.clone(), strict)
                .validate()
                .unwrap_or_else(|e| panic!("{s} strict={strict}: {e}"));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. additionalProperties の全形
// ---------------------------------------------------------------------------

/// `additionalProperties` の各形 (未指定 / null / true / false / スキーマ
/// object) を両モードで受理する。スキーマ object の中身も検査される。
#[test]
fn additional_properties_shapes_accepted() {
    let forms = [
        json!(true),
        json!(false),
        json!(null),
        json!({"type": "string"}),
        json!({"type": "integer", "minimum": 0}),
        json!(true), // 真偽値スキーマは葉
    ];
    for ap in forms {
        let s = json!({"type": "object", "additionalProperties": ap});
        for strict in [true, false] {
            spec(s.clone(), strict)
                .validate()
                .unwrap_or_else(|e| panic!("additionalProperties={ap} strict={strict}: {e}"));
        }
    }

    // 未指定
    for strict in [true, false] {
        spec(json!({"type": "object"}), strict).validate().unwrap();
    }
}

/// strict では properties を持つ object に `additionalProperties: false` が
/// 必須。true / スキーマ / 未指定はすべてパス付きのエラーになる。
#[test]
fn strict_requires_additional_properties_false_with_properties() {
    for ap in [json!(true), json!({"type": "string"}), Value::Null] {
        let s = json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": ap,
        });
        // 非 strict は受理 (制約はモデル任せ)
        spec(s.clone(), false)
            .validate()
            .unwrap_or_else(|e| panic!("non-strict は受理されるべき: {e}"));
        let e = spec(s, true).validate().unwrap_err();
        assert!(
            e.contains("$.additionalProperties") || e.contains("additionalProperties"),
            "{e}"
        );
        assert!(e.contains("strict"), "{e}");
    }
}

/// `additionalProperties` にオブジェクト / 真偽値以外を置くとパス付きで拒否。
#[test]
fn additional_properties_invalid_types_rejected() {
    for bad in [
        json!([]),
        json!("no"),
        json!(0),
        json!([{"type": "string"}]),
    ] {
        let s = json!({
            "type": "object",
            "properties": {},
            "additionalProperties": bad,
        });
        let e = spec(s.clone(), false).validate().unwrap_err();
        assert!(e.contains("$.additionalProperties"), "{bad}: {e}");
        assert!(
            e.contains("must be a JSON object or a boolean"),
            "{bad}: {e}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. required の解釈
// ---------------------------------------------------------------------------

/// `required` は非 strict では列挙内容を検査しない (サブセット・未知キー・
/// 非文字列要素・配列以外のすべてを素通しする)。strict では properties を
/// 持つ object について全キー列挙を要求する。
#[test]
fn required_semantics_non_strict_passes_through() {
    let cases = [
        json!({"type": "object", "properties": {"a": {"type": "string"}},
               "required": ["a"]}),
        // サブセット (b が required に無い) — 非 strict は通る
        json!({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
               "required": ["a"]}),
        // 未知キーの列挙 — 通る
        json!({"type": "object", "properties": {"a": {"type": "string"}},
               "required": ["a", "ghost"]}),
        // 非文字列要素 — 通る (strict の全列挙判定では無視される)
        json!({"type": "object", "properties": {"a": {"type": "string"}},
               "required": ["a", 7, null]}),
        // 配列以外 — 通る
        json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": "a"}),
        json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": 1}),
    ];
    for s in cases {
        spec(s.clone(), false)
            .validate()
            .unwrap_or_else(|e| panic!("{s} は非 strict で通るべき: {e}"));
    }
}

/// strict の required 検査は「properties の全キーが required に載っているか」
/// だけを見る。required が配列でない場合は空列挙として扱われ、欠落キー名が
/// エラーに載る。
#[test]
fn required_strict_checks_full_coverage() {
    // 全列挙なら通る
    spec(
        json!({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
               "required": ["b", "a"], "additionalProperties": false}),
        true,
    )
    .validate()
    .unwrap();

    // 欠落はキー名とパス付き
    let e = spec(
        json!({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
               "required": ["a"], "additionalProperties": false}),
        true,
    )
    .validate()
    .unwrap_err();
    assert!(e.contains("$.properties") || e.contains("$"), "{e}");
    assert!(e.contains("\"b\""), "{e}");

    // required が配列以外 → 空列挙 → 全キー欠落
    let e = spec(
        json!({"type": "object", "properties": {"a": {"type": "string"}},
               "required": "a", "additionalProperties": false}),
        true,
    )
    .validate()
    .unwrap_err();
    assert!(e.contains("\"a\""), "{e}");

    // properties が空なら required 不在でも通る
    spec(
        json!({"type": "object", "properties": {}, "additionalProperties": false}),
        true,
    )
    .validate()
    .unwrap();
}

// ---------------------------------------------------------------------------
// 4. 不正スキーマ → ルータ経由の 400
// ---------------------------------------------------------------------------

/// 未対応の type 名 / 型違いは 400 invalid_request_error で、
/// param が response_format.json_schema、message にパスが載る。
#[tokio::test]
async fn invalid_type_keyword_schemas_are_400_via_router() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value)> = vec![
        ("未知 type 名", json!({"type": "float"})),
        ("大文字 type", json!({"type": "String"})),
        ("空 type", json!({"type": ""})),
        ("type が数値", json!({"type": 1})),
        ("type が配列", json!({"type": ["string", "null"]})),
        ("type が bool", json!({"type": true})),
        (
            "ネスト内の未知 type",
            json!({"type": "object", "properties": {"a": {"type": "tuple"}},
                   "required": ["a"], "additionalProperties": false}),
        ),
        (
            "items の未知 type",
            json!({"type": "array", "items": {"type": "map"}}),
        ),
    ];
    for (label, schema) in cases {
        let (status, v) = post(&app, schema_body(false, schema.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
        assert_eq!(
            v["error"]["param"], "response_format.json_schema",
            "{label}: {v}"
        );
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(!msg.is_empty(), "{label}: message が空");
        assert!(
            msg.contains("unsupported type") || msg.contains("must be a string"),
            "{label}: message = {msg}"
        );
    }
}

/// properties / items / additionalProperties の型違いと $ref は 400。
#[tokio::test]
async fn invalid_structural_schemas_are_400_via_router() {
    let app = app_with_capture().0;
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "properties が配列",
            json!({"type": "object", "properties": []}),
            "properties",
        ),
        (
            "properties が文字列",
            json!({"properties": "x"}),
            "properties",
        ),
        (
            "items が tuple",
            json!({"type": "array", "items": [{"type": "string"}]}),
            "items",
        ),
        (
            "additionalProperties が配列",
            json!({"type": "object", "additionalProperties": []}),
            "additionalProperties",
        ),
        ("root の $ref", json!({"$ref": "#/$defs/x"}), "$ref"),
        (
            "properties 子の $ref",
            json!({"type": "object", "properties": {"a": {"$ref": "#"}},
                   "required": ["a"], "additionalProperties": false}),
            "$ref",
        ),
    ];
    for (label, schema, needle) in cases {
        let (status, v) = post(&app, schema_body(false, schema)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {v}");
        assert_eq!(
            v["error"]["param"], "response_format.json_schema",
            "{label}: {v}"
        );
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(msg.contains(needle), "{label}: message = {msg}");
    }
}

/// strict で非対応キーワードは 400、非 strict では受理される (無視される)。
#[tokio::test]
async fn strict_unsupported_keyword_is_400_but_lenient_accepts() {
    let app = app_with_capture().0;
    let schema = json!({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": false,
        "oneOf": [{"required": ["a"]}],
    });
    let (status, v) = post(&app, schema_body(false, schema.clone())).await;
    assert_eq!(status, StatusCode::OK, "非 strict は受理: {v}");

    let (status, v) = post(&app, schema_body(true, schema)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["param"], "response_format.json_schema");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("oneOf"), "message = {msg}");
    assert!(msg.contains("strict"), "message = {msg}");
}

/// サイズ上限を超えるスキーマは 400 で、メッセージに上限値が載る。
#[tokio::test]
async fn oversized_schema_is_400_via_router() {
    let app = app_with_capture().0;
    let long = "x".repeat(MAX_SCHEMA_BYTES);
    let schema = json!({"type": "string", "description": long});
    let (status, v) = post(&app, schema_body(false, schema)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["param"], "response_format.json_schema");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("too large"), "message = {msg}");
    assert!(
        msg.contains(&MAX_SCHEMA_BYTES.to_string()),
        "message = {msg}"
    );
}

/// 正常なプリミティブスキーマはルータ経由で 200 になり、hint がプロンプトへ
/// 入る (スキーマが捨てられていない証拠)。
#[tokio::test]
async fn valid_primitive_schemas_are_200_and_reach_prompt() {
    let plain = {
        let (app, seen) = app_with_capture();
        let (status, _) = post(&app, chat_body()).await;
        assert_eq!(status, StatusCode::OK);
        let prompt = seen.lock().unwrap()[0].clone();
        prompt
    };

    for ty in PRIMITIVES {
        let (app, seen) = app_with_capture();
        let (status, v) = post(&app, schema_body(true, json!({"type": ty}))).await;
        assert_eq!(status, StatusCode::OK, "type={ty}: {v}");
        let prompt = seen.lock().unwrap()[0].clone();
        assert!(
            prompt.len() > plain.len(),
            "type={ty}: スキーマ指示がプロンプトに入っていない"
        );
    }
}
