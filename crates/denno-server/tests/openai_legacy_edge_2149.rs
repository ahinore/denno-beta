//! P2149: OpenAI 旧 Completions (`POST /v1/completions`) の境界・エラー系テスト。
//!
//! `openai_completions.rs` の正常系を補完し、次を固定する:
//!
//! - `prompt` の空文字 / null / 空配列 / 1 要素配列の非文字列
//! - `max_tokens` の 0 / 1 / 負値 / 過大値 (clamp) と `max_completion_tokens` の別名
//! - `stop` の文字列 / 配列 / 空文字 / 空配列 / 非文字列要素の扱い
//! - `n` は 1 のみ、`echo` と `max_tokens: 0` の組み合わせ
//! - 未知フィールド `suffix` は無視される (serde 既定)
//! - エラー封筒 (`{"error": {message, type, param, code}}`) の形と HTTP 状態の対応
//!
//! 方式は `openai_completions.rs` と同じ (ダミートークナイザ + 決定的ダミーモデル)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;

/// 決定的ダミーモデル。peak = 直前トークン + 1 (t11 の次は EOS)。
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

fn test_state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(SeqModel), tok, "denno-test", None);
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

fn test_app() -> Router {
    denno_server::router(test_state())
}

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn post_raw(app: &Router, raw: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(raw.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

fn completion_body(prompt: Value) -> Value {
    json!({
        "model": "denno-test",
        "prompt": prompt,
        "max_tokens": 4,
        "temperature": 0.0,
    })
}

/// 生成テキストの語列 (デトークナイザの空白の付け方に依存しない比較用)。
fn words(v: &Value) -> Vec<String> {
    v["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// エラー封筒の形を検証し、`error` を返す。
/// `{"error": {message, type, param, code}}` 以外のトップレベルキーを持たない。
fn assert_error_envelope(status: StatusCode, v: &Value, want_status: StatusCode) -> Value {
    assert_eq!(status, want_status, "body = {v}");
    let obj = v.as_object().expect("エラー本文が JSON object ではない");
    assert_eq!(obj.len(), 1, "トップレベルに余計なキーがある: {v}");
    let err = v["error"].as_object().expect("error が object ではない");
    let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "error のキー集合が違う: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    assert_eq!(v["error"]["code"], Value::Null, "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .map(|m| !m.is_empty())
            .unwrap_or(false),
        "message が空 / 文字列でない: {v}"
    );
    v["error"].clone()
}

// ---------------------------------------------------------------------------

/// prompt の空文字 / null / 空配列 / 非文字列要素はすべて 400 で param が分かる。
#[tokio::test]
async fn prompt_empty_null_and_array_edges() {
    let app = test_app();

    // 空文字
    let (s, v) = post(&app, completion_body(json!(""))).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "prompt");
    assert!(err["message"].as_str().unwrap().contains("non-empty"));

    // null
    let (s, v) = post(&app, completion_body(Value::Null)).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "prompt");
    assert!(err["message"].as_str().unwrap().contains("got null"));

    // 空配列 (batch 0 本)
    let (s, v) = post(&app, completion_body(json!([]))).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "prompt");
    assert!(err["message"].as_str().unwrap().contains("batch of 0"));

    // 1 要素配列だが中身が null
    let (s, v) = post(&app, completion_body(json!([null]))).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "prompt[0]");
    assert!(err["message"].as_str().unwrap().contains("got null"));

    // 1 要素配列だが中身が空文字
    let (s, v) = post(&app, completion_body(json!([""]))).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "prompt");
    assert!(err["message"].as_str().unwrap().contains("non-empty"));

    // オブジェクトも文字列ではない
    let (s, v) = post(&app, completion_body(json!({"text": "t0"}))).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "prompt");
    assert!(err["message"].as_str().unwrap().contains("got object"));
}

/// max_tokens 0 は prefill のみ (空本文・length・completion_tokens 0)。
#[tokio::test]
async fn max_tokens_zero_is_empty_but_valid() {
    let app = test_app();
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(0);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], "");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["prompt_tokens"], 3);
    assert_eq!(v["usage"]["completion_tokens"], 0);
    assert_eq!(v["usage"]["total_tokens"], 3);
}

/// max_tokens 1 はちょうど 1 トークンで打ち切る。
#[tokio::test]
async fn max_tokens_one_generates_single_token() {
    let app = test_app();
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(1);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(words(&v), ["t3"]);
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 1);
}

/// 負の max_tokens / max_completion_tokens は param 付き 400 (panic しない)。
#[tokio::test]
async fn max_tokens_negative_is_rejected() {
    let app = test_app();

    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(-1);
    let (s, v) = post(&app, b).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "max_tokens");
    assert!(err["message"].as_str().unwrap().contains("-1 must be >= 0"));

    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = Value::Null;
    b["max_completion_tokens"] = json!(-5);
    let (s, v) = post(&app, b).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "max_completion_tokens");
    assert!(err["message"].as_str().unwrap().contains("-5 must be >= 0"));

    // max_tokens と max_completion_tokens が両方負なら max_tokens を先に報告する。
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(-2);
    b["max_completion_tokens"] = json!(-3);
    let (s, v) = post(&app, b).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], "max_tokens");
}

/// 過大な max_tokens は 400 にせず clamp され、EOS まで生成して正常終了する。
#[tokio::test]
async fn max_tokens_excessive_is_clamped_not_rejected() {
    let app = test_app();
    for field in ["max_tokens", "max_completion_tokens"] {
        let mut b = completion_body(json!("t0 t1 t2"));
        if field == "max_completion_tokens" {
            b["max_tokens"] = Value::Null;
        }
        b[field] = json!(5_000_000);
        let (s, v) = post(&app, b).await;
        assert_eq!(s, StatusCode::OK, "{field}: body = {v}");
        // ダミーモデルは t12 が EOS なので t3..t11 の 9 トークンで止まる
        // (usage の completion_tokens は EOS も数えるため 10)。
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{field}: {v}");
        assert_eq!(
            words(&v),
            ["t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11"],
            "{field}: {v}"
        );
        assert_eq!(v["usage"]["completion_tokens"], 10, "{field}: {v}");
        assert!(
            v["usage"]["completion_tokens"].as_u64().unwrap() <= 4096,
            "{field}: clamp されていない: {v}"
        );
    }
}

/// max_completion_tokens は max_tokens の別名 (max_tokens 優先)。
#[tokio::test]
async fn max_completion_tokens_alias_and_precedence() {
    let app = test_app();

    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = Value::Null;
    b["max_completion_tokens"] = json!(2);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(words(&v), ["t3", "t4"]);
    assert_eq!(v["usage"]["completion_tokens"], 2);

    // 両方指定なら max_tokens が勝つ。
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(1);
    b["max_completion_tokens"] = json!(9);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(words(&v), ["t3"]);
    assert_eq!(v["usage"]["completion_tokens"], 1);
}

/// stop の文字列 / 配列 / 空文字 / 空配列の扱い。
#[tokio::test]
async fn stop_string_and_array_edges() {
    let app = test_app();

    // 基準: stop 無しなら t3..t6 (max_tokens 4)。
    let (s, base) = post(&app, completion_body(json!("t0 t1 t2"))).await;
    assert_eq!(s, StatusCode::OK, "body = {base}");
    let base_text = base["choices"][0]["text"].as_str().unwrap().to_string();
    assert_eq!(words(&base), ["t3", "t4", "t5", "t6"]);

    // 最初の生成トークンで止める (文字列指定) → 本文は実質空。
    let mut b = completion_body(json!("t0 t1 t2"));
    b["stop"] = json!("t3");
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(
        !v["choices"][0]["text"].as_str().unwrap().contains("t3"),
        "stop 語が残っている: {v}"
    );

    // 配列指定も同じ位置で止まる。
    let mut b = completion_body(json!("t0 t1 t2"));
    b["stop"] = json!(["t4"]);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let text = v["choices"][0]["text"].as_str().unwrap();
    assert!(!text.contains("t4"), "stop 語が残っている: {text:?}");
    assert!(text.contains("t3"), "stop 前の t3 が消えている: {text:?}");

    // 空文字の stop は「無し」として無視される (全量生成)。
    for stop in [json!(""), json!([]), json!(["", ""])] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["stop"] = stop.clone();
        let (s, v) = post(&app, b).await;
        assert_eq!(s, StatusCode::OK, "stop={stop}: body = {v}");
        assert_eq!(
            v["choices"][0]["text"], base_text,
            "stop={stop} が無視されていない: {v}"
        );
        assert_eq!(
            v["choices"][0]["finish_reason"], "length",
            "stop={stop}: {v}"
        );
    }
}

/// stop 配列は複数語のいずれかで止まり、非文字列要素は捨てられる。
#[tokio::test]
async fn stop_array_multiple_and_non_string_elements() {
    let app = test_app();

    let mut b = completion_body(json!("t0 t1 t2"));
    b["stop"] = json!(["t6", "t5"]);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let text = v["choices"][0]["text"].as_str().unwrap();
    assert!(
        !text.contains("t5"),
        "先に現れる stop 語で止まっていない: {text:?}"
    );
    assert!(!text.contains("t6"), "stop 語が残っている: {text:?}");

    // 数値などは filter_map で捨てられ、残った文字列だけで判定する。
    let mut b = completion_body(json!("t0 t1 t2"));
    b["stop"] = json!([7, "t6", null]);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let text = v["choices"][0]["text"].as_str().unwrap();
    assert!(!text.contains("t6"), "stop 語が残っている: {text:?}");
}

/// n は 1 のみ対応 (0 / 2 / 負値は param 付き 400、null は未指定)。
#[tokio::test]
async fn n_only_one_is_supported() {
    let app = test_app();

    let mut b = completion_body(json!("t0 t1 t2"));
    b["n"] = json!(1);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"].as_array().unwrap().len(), 1);

    let mut b = completion_body(json!("t0 t1 t2"));
    b["n"] = Value::Null;
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "n=null: body = {v}");

    for n in [0i64, 2, -1] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["n"] = json!(n);
        let (s, v) = post(&app, b).await;
        let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
        assert_eq!(err["param"], "n", "n={n}: {v}");
        assert!(
            err["message"].as_str().unwrap().contains("only n=1"),
            "n={n}: {v}"
        );
    }
}

/// echo: 未指定 / false は前置しない。true + max_tokens 0 はプロンプトのみ。
#[tokio::test]
async fn echo_false_and_zero_token_edges() {
    let app = test_app();
    let (_, base) = post(&app, completion_body(json!("t0 t1 t2"))).await;
    let base_text = base["choices"][0]["text"].as_str().unwrap().to_string();

    for echo in [Value::Null, json!(false)] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["echo"] = echo.clone();
        let (s, v) = post(&app, b).await;
        assert_eq!(s, StatusCode::OK, "echo={echo}: body = {v}");
        assert_eq!(
            v["choices"][0]["text"], base_text,
            "echo={echo} で前置された: {v}"
        );
    }

    // echo + max_tokens 0 → プロンプトだけ、生成 0 トークン、length。
    let mut b = completion_body(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    b["max_tokens"] = json!(0);
    let (s, v) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["text"], "t0 t1 t2");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 0);
}

/// 未知フィールド suffix は serde 既定で無視され、応答に影響しない。
#[tokio::test]
async fn suffix_is_ignored() {
    let app = test_app();
    let (_, base) = post(&app, completion_body(json!("t0 t1 t2"))).await;
    let base_text = base["choices"][0]["text"].as_str().unwrap().to_string();

    for suffix in [json!("XYZ"), json!({"insert": "XYZ"}), Value::Null] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["suffix"] = suffix.clone();
        let (s, v) = post(&app, b).await;
        assert_eq!(s, StatusCode::OK, "suffix={suffix}: body = {v}");
        assert_eq!(
            v["choices"][0]["text"], base_text,
            "suffix={suffix} が出力へ混入した: {v}"
        );
        assert!(
            !v["choices"][0]["text"].as_str().unwrap().contains("XYZ"),
            "suffix={suffix} が出力へ混入した: {v}"
        );
        // 未知フィールドは応答にも現れない。
        assert!(v.get("suffix").is_none(), "suffix={suffix}: {v}");
    }
}

/// エラー封筒は 400 / 404 とも同じ形 (type/param/code) で返る。
#[tokio::test]
async fn error_envelope_parity_across_statuses() {
    let app = test_app();

    // 400: 空プロンプト
    let (s, v) = post(&app, completion_body(json!(""))).await;
    assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);

    // 404: 未知モデル
    let mut b = completion_body(json!("t0 t1 t2"));
    b["model"] = json!("nope");
    let (s, v) = post(&app, b).await;
    let err = assert_error_envelope(s, &v, StatusCode::NOT_FOUND);
    assert_eq!(err["param"], Value::Null);
    assert!(err["message"].as_str().unwrap().contains("nope"));

    // 400: 壊れた JSON (param は特定できないので null)
    let (s, v) = post_raw(&app, "{\"prompt\": ").await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], Value::Null);
    assert!(
        err["message"]
            .as_str()
            .unwrap()
            .starts_with("invalid request body:"),
        "{v}"
    );

    // 400: stop の型不正 (object) も同じ封筒
    let mut b = completion_body(json!("t0 t1 t2"));
    b["stop"] = json!({"bad": true});
    let (s, v) = post(&app, b).await;
    let err = assert_error_envelope(s, &v, StatusCode::BAD_REQUEST);
    assert_eq!(err["param"], Value::Null);
    assert!(err["message"].as_str().unwrap().contains("stop"));

    // 成功応答は error キーを持たず、旧 Completions のトップレベル形を保つ。
    let (s, v) = post(&app, completion_body(json!("t0 t1 t2"))).await;
    assert_eq!(s, StatusCode::OK);
    assert!(v.get("error").is_none(), "{v}");
    for key in ["id", "object", "created", "model", "choices", "usage"] {
        assert!(v.get(key).is_some(), "成功応答に {key} が無い: {v}");
    }
}
