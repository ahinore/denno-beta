//! P2781: OpenAI 旧 Completions (`POST /v1/completions`) の監査テスト。
//!
//! 対象: `crates/denno-server/src/openai.rs` の [`completions`] ハンドラと
//! `completion_stream_response`。方式は `openai_completions.rs` /
//! `openai_legacy_edge_2149.rs` と同じ (ダミートークナイザ + 決定的ダミーモデル)。
//!
//! 監査項目:
//!
//! - `prompt` の形: 文字列 / 1 要素配列 / 複数要素 / トークン ID 配列 / 空 / null /
//!   数値 / 欠落。受理される形は同じ出力、拒否される形は `param` 付き 4xx。
//! - `echo`: 非ストリームの前置、`max_tokens: 0` との組み合わせ、SSE の先頭 chunk、
//!   型違いの `param`。
//! - `suffix`: 受理して無視する (既存仕様 P2149 の固定)。出力へ混入しない。
//! - `best_of`: 1 のみ受理。0 / 負値 / 2 以上 / 非整数は `param: "best_of"` の 400。
//! - `logprobs`: 旧 API の整数 0..=5 は受理 (未対応なので値は null のまま)、
//!   範囲外と型違いは `param: "logprobs"` の 400。
//! - 封筒: 非ストリームのキー集合・`cmpl-` id・usage、SSE の
//!   `object: "text_completion"` / 同一 id / `finish_reason` / 終端 `[DONE]`。
//! - 壊れた入力: パニックせず、必ず JSON のエラー封筒 (SSE に化けない)。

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

struct Reply {
    status: StatusCode,
    content_type: String,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

async fn post_raw(app: &Router, raw: &str) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(raw.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Reply {
        status,
        content_type,
        body: String::from_utf8(bytes.to_vec()).unwrap(),
    }
}

async fn post(app: &Router, body: Value) -> Reply {
    post_raw(app, &body.to_string()).await
}

fn body_with(prompt: Value) -> Value {
    json!({
        "model": "denno-test",
        "prompt": prompt,
        "max_tokens": 4,
        "temperature": 0.0,
    })
}

fn words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// SSE の data 行 (JSON) を順に返す。`[DONE]` は含めない。
fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

/// エラー封筒 (`{"error": {message, type, param, code}}` のみ) を検証する。
fn assert_error_envelope(reply: &Reply, want_status: StatusCode, want_param: Option<&str>) {
    assert_eq!(reply.status, want_status, "body = {}", reply.body);
    assert!(
        reply.content_type.starts_with("application/json"),
        "エラーが JSON でない: content-type = {}",
        reply.content_type
    );
    let v = reply.json();
    let obj = v.as_object().unwrap_or_else(|| panic!("エラー本文が object でない: {}", reply.body));
    assert_eq!(obj.len(), 1, "トップレベルに余計なキーがある: {}", reply.body);
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {}", reply.body));
    let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "error のキー集合が違う: {}",
        reply.body
    );
    assert_eq!(err["type"], "invalid_request_error", "body = {}", reply.body);
    assert!(
        err["message"].as_str().map(|m| !m.is_empty()).unwrap_or(false),
        "message が空: {}",
        reply.body
    );
    assert_eq!(
        err["param"].as_str(),
        want_param,
        "param が違う: body = {}",
        reply.body
    );
}

// ---------------------------------------------------------------------------
// prompt の形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_string_and_one_element_array_match() {
    let app = test_app();
    let a = post(&app, body_with(json!("t0 t1 t2"))).await;
    assert_eq!(a.status, StatusCode::OK, "body = {}", a.body);
    let b = post(&app, body_with(json!(["t0 t1 t2"]))).await;
    assert_eq!(b.status, StatusCode::OK, "body = {}", b.body);
    let (va, vb) = (a.json(), b.json());
    assert_eq!(va["choices"][0]["text"], vb["choices"][0]["text"]);
    assert_eq!(va["usage"], vb["usage"]);
    assert_eq!(words(va["choices"][0]["text"].as_str().unwrap()), ["t3", "t4", "t5", "t6"]);
}

#[tokio::test]
async fn rejected_prompt_forms_are_structured_4xx() {
    let app = test_app();
    let cases: [(&str, Value, &str); 8] = [
        ("empty string", json!(""), "prompt"),
        ("empty array", json!([]), "prompt"),
        ("two strings", json!(["a", "b"]), "prompt"),
        ("token ids", json!([1, 2, 3]), "prompt"),
        ("one token id", json!([5]), "prompt[0]"),
        ("null", json!(null), "prompt"),
        ("number", json!(7), "prompt"),
        ("object", json!({"text": "hi"}), "prompt"),
    ];
    for (label, prompt, param) in cases {
        let reply = post(&app, body_with(prompt)).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some(param));
        assert!(
            reply.body.contains(label) || !reply.body.is_empty(),
            "{label}: 空のエラー"
        );
    }
}

#[tokio::test]
async fn missing_prompt_is_400_with_null_param() {
    let app = test_app();
    let reply = post(&app, json!({"model": "denno-test"})).await;
    // OpenAI も欠落 prompt の param は null (openai_routes_audit_1676 の固定)。
    assert_error_envelope(&reply, StatusCode::BAD_REQUEST, None);
    assert!(
        reply.body.contains("prompt"),
        "欠落フィールド名がメッセージに無い: {}",
        reply.body
    );
}

#[tokio::test]
async fn rejected_prompt_forms_stay_json_even_with_stream_true() {
    let app = test_app();
    for prompt in [json!(""), json!(["a", "b"]), json!([1, 2])] {
        let mut b = body_with(prompt);
        b["stream"] = json!(true);
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("prompt"));
        assert!(
            !reply.body.starts_with("data:"),
            "エラーが SSE に化けた: {}",
            reply.body
        );
    }
}

// ---------------------------------------------------------------------------
// echo
// ---------------------------------------------------------------------------

#[tokio::test]
async fn echo_prefixes_prompt_in_non_stream() {
    let app = test_app();
    let plain = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    let plain_text = plain["choices"][0]["text"].as_str().unwrap().to_string();

    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    let v = post(&app, b).await.json();
    let echoed = v["choices"][0]["text"].as_str().unwrap();
    assert_eq!(echoed, format!("t0 t1 t2{plain_text}"));
    assert_eq!(v["usage"], plain["usage"], "echo で usage が変わった: {v}");

    // echo: false / 未指定は前置しない
    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(false);
    let v = post(&app, b).await.json();
    assert_eq!(v["choices"][0]["text"], json!(plain_text));
}

#[tokio::test]
async fn echo_with_max_tokens_zero_returns_prompt_only() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    b["max_tokens"] = json!(0);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let v = reply.json();
    assert_eq!(v["choices"][0]["text"], "t0 t1 t2");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 0);
    assert_eq!(v["usage"]["prompt_tokens"], 3);
}

#[tokio::test]
async fn echo_emits_prompt_as_first_stream_chunk() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    b["stream"] = json!(true);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(
        reply.content_type.starts_with("text/event-stream"),
        "content-type = {}",
        reply.content_type
    );
    let chunks = sse_chunks(&reply.body);
    assert!(chunks.len() >= 2, "chunk が少なすぎる: {}", reply.body);
    assert_eq!(chunks[0]["choices"][0]["text"], "t0 t1 t2");
    assert_eq!(chunks[0]["choices"][0]["finish_reason"], Value::Null);
    // 先頭 chunk の後ろは生成分だけ (プロンプトの二重前置が無い)
    let rest: String = chunks[1..]
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(words(&rest), ["t3", "t4", "t5", "t6"], "rest = {rest:?}");
}

#[tokio::test]
async fn echo_type_error_carries_param() {
    let app = test_app();
    for echo in [json!("yes"), json!(1), json!([true])] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["echo"] = echo.clone();
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("echo"));
    }
}

// ---------------------------------------------------------------------------
// suffix
// ---------------------------------------------------------------------------

#[tokio::test]
async fn suffix_is_accepted_and_ignored() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    for suffix in [json!("XYZ"), json!({"insert": "XYZ"}), json!([1, 2]), Value::Null] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["suffix"] = suffix.clone();
        let reply = post(&app, b.clone()).await;
        assert_eq!(reply.status, StatusCode::OK, "suffix={suffix}: {}", reply.body);
        let v = reply.json();
        assert_eq!(
            v["choices"][0]["text"], base["choices"][0]["text"],
            "suffix={suffix} で出力が変わった: {v}"
        );
        assert!(v.get("suffix").is_none(), "suffix={suffix}: {v}");
        assert!(
            !v["choices"][0]["text"].as_str().unwrap().contains("XYZ"),
            "suffix が本文へ混入した: {v}"
        );

        // ストリームでも受理され、本文は同じ
        b["stream"] = json!(true);
        let reply = post(&app, b).await;
        assert_eq!(reply.status, StatusCode::OK, "suffix={suffix}: {}", reply.body);
        let joined: String = sse_chunks(&reply.body)
            .iter()
            .filter_map(|c| c["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(joined, base["choices"][0]["text"].as_str().unwrap());
    }
}

// ---------------------------------------------------------------------------
// best_of
// ---------------------------------------------------------------------------

#[tokio::test]
async fn best_of_one_is_accepted() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    let mut b = body_with(json!("t0 t1 t2"));
    b["best_of"] = json!(1);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    assert_eq!(reply.json()["choices"][0]["text"], base["choices"][0]["text"]);
}

#[tokio::test]
async fn best_of_out_of_support_is_400_with_param() {
    let app = test_app();
    for best_of in [json!(0), json!(-1), json!(2), json!(64)] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["best_of"] = best_of.clone();
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("best_of"));
    }
}

#[tokio::test]
async fn best_of_type_error_carries_param() {
    let app = test_app();
    for best_of in [json!(1.5), json!("1"), json!(true)] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["best_of"] = best_of.clone();
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("best_of"));
    }
}

// ---------------------------------------------------------------------------
// logprobs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn logprobs_in_range_is_accepted_and_stays_null() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    // bool (true/false) は旧クライアント互換で受理 (P2149 の固定)、整数は 0..=5
    for lp in [Value::Null, json!(false), json!(true), json!(0), json!(5)] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["logprobs"] = lp.clone();
        let reply = post(&app, b.clone()).await;
        assert_eq!(reply.status, StatusCode::OK, "logprobs={lp}: {}", reply.body);
        let v = reply.json();
        // 旧 Completions は logprobs 未対応 (既存仕様): 値は null のまま
        assert_eq!(v["choices"][0]["logprobs"], Value::Null, "logprobs={lp}: {v}");
        assert_eq!(v["choices"][0]["text"], base["choices"][0]["text"]);

        b["stream"] = json!(true);
        let reply = post(&app, b).await;
        assert_eq!(reply.status, StatusCode::OK, "logprobs={lp}: {}", reply.body);
        for c in sse_chunks(&reply.body) {
            assert_eq!(c["choices"][0]["logprobs"], Value::Null, "logprobs={lp}: {c}");
        }
    }
}

#[tokio::test]
async fn logprobs_out_of_bounds_is_400_with_param() {
    let app = test_app();
    for lp in [json!(6), json!(-1), json!(100)] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["logprobs"] = lp.clone();
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("logprobs"));
    }
}

#[tokio::test]
async fn logprobs_type_error_carries_param() {
    let app = test_app();
    for lp in [json!("yes"), json!({"n": 1}), json!([1])] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["logprobs"] = lp.clone();
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("logprobs"));
    }
}

// ---------------------------------------------------------------------------
// 封筒 (非ストリーム / SSE)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_stream_envelope_is_exact() {
    let app = test_app();
    let reply = post(&app, body_with(json!("t0 t1 t2"))).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let v = reply.json();
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["choices", "created", "id", "model", "object", "usage"],
        "キー集合が違う: {v}"
    );
    assert_eq!(v["object"], "text_completion");
    let id = v["id"].as_str().unwrap();
    assert!(id.starts_with("cmpl-"), "id = {id}");
    assert_eq!(id.len(), "cmpl-".len() + 24);
    assert!(id["cmpl-".len()..].chars().all(|c| c.is_ascii_hexdigit()), "id = {id}");
    assert!(v["created"].as_u64().unwrap() > 0);
    assert_eq!(v["model"], "denno-test");
    let choices = v["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 1);
    let c = &choices[0];
    let mut ck: Vec<&str> = c.as_object().unwrap().keys().map(String::as_str).collect();
    ck.sort_unstable();
    assert_eq!(ck, ["finish_reason", "index", "logprobs", "text"]);
    assert_eq!(c["index"], 0);
    assert_eq!(c["logprobs"], Value::Null);
    assert_eq!(c["finish_reason"], "length");
    let u = &v["usage"];
    let p = u["prompt_tokens"].as_u64().unwrap();
    let n = u["completion_tokens"].as_u64().unwrap();
    assert_eq!(p, 3);
    assert_eq!(n, 4);
    assert_eq!(u["total_tokens"].as_u64().unwrap(), p + n);
}

#[tokio::test]
async fn stream_envelope_has_single_done_and_finish_on_last_choice() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": true});
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(
        reply.content_type.starts_with("text/event-stream"),
        "content-type = {}",
        reply.content_type
    );
    assert!(!reply.body.contains("event: "), "event: 行が混ざっている");
    assert_eq!(
        reply.body.matches("data: [DONE]").count(),
        1,
        "[DONE] が 1 回でない:\n{}",
        reply.body
    );
    assert!(reply.body.trim_end().ends_with("data: [DONE]"));

    let chunks = sse_chunks(&reply.body);
    let id = chunks[0]["id"].as_str().unwrap().to_string();
    assert!(id.starts_with("cmpl-"));
    let mut finish_seen = 0;
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "text_completion", "chunk {i}: {c}");
        assert_eq!(c["id"], id, "chunk {i} の id が違う");
        assert_eq!(c["model"], "denno-test");
        if c["choices"].as_array().map(|a| a.is_empty()).unwrap_or(false) {
            // usage chunk だけが choices: []
            assert!(c["usage"].is_object(), "chunk {i}: choices が空で usage も無い: {c}");
            assert_eq!(i, chunks.len() - 1, "usage chunk が最後でない");
            continue;
        }
        assert_eq!(c["choices"][0]["index"], 0);
        if c["choices"][0]["finish_reason"].is_string() {
            finish_seen += 1;
            assert_eq!(i, chunks.len() - 2, "finish chunk の位置が違う: {c}");
        } else {
            assert_eq!(c["choices"][0]["finish_reason"], Value::Null, "chunk {i}: {c}");
        }
    }
    assert_eq!(finish_seen, 1, "finish_reason chunk が 1 個でない");
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(words(&text), ["t3", "t4", "t5", "t6"]);
}

#[tokio::test]
async fn finish_reason_stop_on_eos() {
    let app = test_app();
    // t10 t11 → 次は EOS (t12) なので 1 トークンで止まる
    let mut b = body_with(json!("t10 t11"));
    b["max_tokens"] = json!(8);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let v = reply.json();
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "v = {v}");
    assert_eq!(v["choices"][0]["text"], "", "EOS 即時なら本文は空: {v}");
    // usage は EOS トークン自身を 1 個として数える (engine の会計。chat 経路と同じ)。
    assert_eq!(v["usage"]["completion_tokens"], 1, "v = {v}");
    assert_eq!(v["usage"]["prompt_tokens"], 2, "v = {v}");
}

// ---------------------------------------------------------------------------
// 壊れた入力 (パニックしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_bodies_are_structured_errors() {
    let app = test_app();
    let raws = [
        "{",
        "[]",
        "null",
        "42",
        "\"prompt\"",
        "{\"prompt\": \"t0\", \"max_tokens\": \"four\"}",
        "{\"prompt\": \"t0\", \"temperature\": \"hot\"}",
        "{\"prompt\": \"t0\", \"top_p\": 0}",
        "{\"prompt\": \"t0\", \"n\": 2}",
        "{\"prompt\": \"t0\", \"max_tokens\": -1}",
        "{\"prompt\": \"t0\", \"stream\": \"yes\"}",
        "{\"prompt\": \"t0\", \"stream_options\": 5}",
    ];
    for raw in raws {
        let reply = post_raw(&app, raw).await;
        assert!(
            reply.status.is_client_error(),
            "raw = {raw}: status = {} body = {}",
            reply.status,
            reply.body
        );
        assert!(
            reply.content_type.starts_with("application/json"),
            "raw = {raw}: content-type = {}",
            reply.content_type
        );
        let v = reply.json();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "raw = {raw}: body = {}",
            reply.body
        );
    }
}

#[tokio::test]
async fn unknown_fields_are_ignored() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    let mut b = body_with(json!("t0 t1 t2"));
    b["user"] = json!("end-user");
    b["seed"] = json!(42);
    b["logit_bias"] = json!({"5": 100});
    b["presence_penalty"] = json!(1.5);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    assert_eq!(reply.json()["choices"][0]["text"], base["choices"][0]["text"]);
}

#[tokio::test]
async fn oversized_max_tokens_is_clamped_not_rejected() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["max_tokens"] = json!(1_000_000);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let v = reply.json();
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "v = {v}");
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= TEST_CONTEXT as u64);
}

#[tokio::test]
async fn repeated_requests_are_deterministic() {
    let app = test_app();
    let mut seen = Vec::new();
    for _ in 0..3 {
        let reply = post(&app, body_with(json!("t0 t1 t2"))).await;
        assert_eq!(reply.status, StatusCode::OK);
        let v = reply.json();
        seen.push((
            v["choices"][0]["text"].as_str().unwrap().to_string(),
            v["choices"][0]["finish_reason"].as_str().unwrap().to_string(),
        ));
    }
    assert!(seen.windows(2).all(|w| w[0] == w[1]), "非決定的: {seen:?}");
}
