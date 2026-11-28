//! task 3016: OpenAI 旧 Completions (`POST /v1/completions`) の境界監査。
//!
//! 対象: `crates/denno-server/src/openai.rs` の [`completions`] と
//! `completion_stream_response`。方式は `openai_legacy_completions_audit_2781.rs`
//! と同じ (ダミートークナイザ + 決定的ダミーモデル)。
//!
//! 監査項目 (2781 と重ならない深さで固定する):
//!
//! - `prompt`: 文字列 / 1 要素配列の同一性、配列要素の型違いと空文字の
//!   `error.param` (`prompt[0]`)、複数要素と空配列 (`prompt`)、スカラー型違い、
//!   欠落、空白のみ (0 トークン) の扱い。
//! - `echo`: 非ストリームの前置 (文字列 / 配列)、false / 未指定、SSE 先頭 chunk と
//!   `include_usage` の `usage: null`、`max_tokens: 0` との組み合わせ、型違い。
//! - `suffix`: 全型で受理して無視する (出力・usage・封筒に現れない。echo とも独立)。
//! - `logprobs`: 旧 API の整数 0..=5 と bool/null を受理し、値は null のまま。
//!   範囲外・非整数・型違いは `param: "logprobs"` の 400。
//! - `max_tokens: 0` / `max_completion_tokens: 0`: 空本文 + `length` +
//!   completion_tokens 0。ストリームでは最終 chunk だけ。負値はストリーム指定でも
//!   SSE ではなく JSON 400。
//! - エラー封筒: `/v1/chat/completions` と共通パラメータで status / type / param /
//!   キー集合が一致する。壊れた JSON も両経路で同じ形。
//! - 決定性: 同一リクエストの反復で text / usage / finish_reason が不変。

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

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(SeqModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    denno_server::router(Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    }))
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

    fn is_sse(&self) -> bool {
        self.content_type.starts_with("text/event-stream") || self.body.starts_with("data:")
    }
}

async fn post_raw(app: &Router, uri: &str, raw: &str) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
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
    post_raw(app, "/v1/completions", &body.to_string()).await
}

async fn post_chat(app: &Router, body: Value) -> Reply {
    post_raw(app, "/v1/chat/completions", &body.to_string()).await
}

fn body_with(prompt: Value) -> Value {
    json!({
        "model": "denno-test",
        "prompt": prompt,
        "max_tokens": 4,
        "temperature": 0.0,
    })
}

fn chat_body_with(extra: Value) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 4,
        "temperature": 0.0,
    });
    if let (Some(dst), Some(src)) = (b.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    b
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

fn sse_text(text: &str) -> String {
    sse_chunks(text)
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect()
}

/// `{"error": {message, type, param, code}}` のみの封筒を検証し、error を返す。
fn assert_error_envelope(reply: &Reply, want_status: StatusCode, want_param: Option<&str>) -> Value {
    assert_eq!(reply.status, want_status, "body = {}", reply.body);
    assert!(
        reply.content_type.starts_with("application/json"),
        "エラーが JSON でない: content-type = {}",
        reply.content_type
    );
    assert!(!reply.is_sse(), "エラーが SSE に化けた: {}", reply.body);
    let v = reply.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("エラー本文が object でない: {}", reply.body));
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
    assert_eq!(err["code"], Value::Null, "body = {}", reply.body);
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
    v
}

// ---------------------------------------------------------------------------
// prompt: 文字列 / 配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_string_and_single_element_array_are_identical() {
    let app = test_app();
    let a = post(&app, body_with(json!("t0 t1 t2"))).await;
    let b = post(&app, body_with(json!(["t0 t1 t2"]))).await;
    assert_eq!(a.status, StatusCode::OK, "body = {}", a.body);
    assert_eq!(b.status, StatusCode::OK, "body = {}", b.body);
    let (va, vb) = (a.json(), b.json());
    assert_eq!(va["choices"][0]["text"], vb["choices"][0]["text"]);
    assert_eq!(va["choices"][0]["finish_reason"], vb["choices"][0]["finish_reason"]);
    assert_eq!(va["usage"], vb["usage"]);
    assert_eq!(va["usage"]["prompt_tokens"], 3);
    assert_eq!(words(va["choices"][0]["text"].as_str().unwrap()), ["t3", "t4", "t5", "t6"]);

    // ストリームでも同じ本文になる (配列の 1 要素は文字列へ正規化される)
    let mut sa = body_with(json!("t0 t1 t2"));
    sa["stream"] = json!(true);
    let mut sb = body_with(json!(["t0 t1 t2"]));
    sb["stream"] = json!(true);
    let (ra, rb) = (post(&app, sa).await, post(&app, sb).await);
    assert_eq!(ra.status, StatusCode::OK, "body = {}", ra.body);
    assert_eq!(rb.status, StatusCode::OK, "body = {}", rb.body);
    assert_eq!(sse_text(&ra.body), sse_text(&rb.body));
    assert_eq!(words(&sse_text(&ra.body)), ["t3", "t4", "t5", "t6"]);
}

#[tokio::test]
async fn prompt_array_element_errors_point_at_index() {
    let app = test_app();
    // 要素の型違いは prompt[0] を指す (どの要素か分かるようにする)。
    let cases: [(&str, Value); 5] = [
        ("one token id", json!([5])),
        ("null element", json!([null])),
        ("bool element", json!([true])),
        ("object element", json!([{"text": "hi"}])),
        ("nested array element", json!([["t0"]])),
    ];
    for (label, prompt) in cases {
        let reply = post(&app, body_with(prompt)).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("prompt[0]"));
        assert!(!reply.body.is_empty(), "{label}: 空のエラー");
    }
}

#[tokio::test]
async fn prompt_single_element_empty_string_keeps_pinned_prompt_param() {
    // 1 要素配列の空文字は、既存仕様 (openai_legacy_edge_2149) で param = "prompt"。
    // 要素の型違い (prompt[0]) と揃っていないが、既存クライアント向けの固定なので
    // ここでは現状を固定する (変更するなら 2149 と同時に扱う)。
    let app = test_app();
    let reply = post(&app, body_with(json!([""]))).await;
    let v = assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("prompt"));
    assert!(
        v["error"]["message"].as_str().unwrap().contains("non-empty"),
        "message = {}",
        v["error"]["message"]
    );
}

#[tokio::test]
async fn prompt_array_length_errors_point_at_prompt() {
    let app = test_app();
    for prompt in [json!([]), json!(["t0", "t1"]), json!(["t0", 1]), json!([1, 2, 3])] {
        let reply = post(&app, body_with(prompt.clone())).await;
        let v = assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("prompt"));
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("prompt"), "prompt={prompt}: message = {msg}");
        assert!(
            msg.contains("batch") || msg.contains("expected a string"),
            "prompt={prompt}: message = {msg}"
        );
    }
}

#[tokio::test]
async fn prompt_scalar_type_errors_are_structured() {
    let app = test_app();
    for prompt in [Value::Null, json!(7), json!(true), json!({"text": "hi"})] {
        let reply = post(&app, body_with(prompt.clone())).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("prompt"));
        assert!(
            reply.body.contains("prompt"),
            "prompt={prompt}: フィールド名が無い: {}",
            reply.body
        );
    }
}

#[tokio::test]
async fn empty_prompt_is_rejected_before_streaming() {
    let app = test_app();
    for prompt in [json!(""), json!([""])] {
        let mut b = body_with(prompt.clone());
        b["stream"] = json!(true);
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("prompt"));
        assert!(
            !reply.body.starts_with("data:"),
            "prompt={prompt}: エラーが SSE に化けた: {}",
            reply.body
        );
    }
}

#[tokio::test]
async fn whitespace_only_prompt_is_accepted_with_zero_prompt_tokens() {
    // 空文字は 400 だが、空白のみは「非空の文字列」なので受理される。
    // Whitespace pre-tokenizer では 0 トークンになり、prompt_tokens = 0 で生成する
    // (engine は空プロンプトを 0 トークンとして扱える)。決定的であることだけ固定する。
    let app = test_app();
    let a = post(&app, body_with(json!(" "))).await;
    let b = post(&app, body_with(json!(" "))).await;
    assert_eq!(a.status, StatusCode::OK, "body = {}", a.body);
    assert_eq!(b.status, StatusCode::OK, "body = {}", b.body);
    let (va, vb) = (a.json(), b.json());
    assert_eq!(va["usage"]["prompt_tokens"], 0);
    assert_eq!(va["usage"]["completion_tokens"], 4);
    assert_eq!(va["choices"][0]["finish_reason"], "length");
    assert_eq!(va["choices"][0]["text"], vb["choices"][0]["text"]);
}

#[tokio::test]
async fn missing_prompt_is_400_json_with_null_param() {
    let app = test_app();
    let reply = post(&app, json!({"model": "denno-test", "max_tokens": 4})).await;
    let v = assert_error_envelope(&reply, StatusCode::BAD_REQUEST, None);
    assert!(
        v["error"]["message"].as_str().unwrap().contains("prompt"),
        "欠落フィールド名がメッセージに無い: {}",
        reply.body
    );
}

// ---------------------------------------------------------------------------
// echo
// ---------------------------------------------------------------------------

#[tokio::test]
async fn echo_prefixes_exact_prompt_for_string_and_array() {
    let app = test_app();
    let plain = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    let plain_text = plain["choices"][0]["text"].as_str().unwrap().to_string();

    for prompt in [json!("t0 t1 t2"), json!(["t0 t1 t2"])] {
        let mut b = body_with(prompt.clone());
        b["echo"] = json!(true);
        let reply = post(&app, b).await;
        assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
        let v = reply.json();
        assert_eq!(
            v["choices"][0]["text"],
            format!("t0 t1 t2{plain_text}"),
            "prompt={prompt}: echo が前置されていない: {v}"
        );
        assert_eq!(v["usage"], plain["usage"], "prompt={prompt}: echo で usage が変わった");
        assert_eq!(v["choices"][0]["finish_reason"], "length");
    }
}

#[tokio::test]
async fn echo_false_or_absent_does_not_prefix() {
    let app = test_app();
    let plain = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    let plain_text = plain["choices"][0]["text"].as_str().unwrap().to_string();
    for echo in [None, Some(json!(false)), Some(Value::Null)] {
        let mut b = body_with(json!("t0 t1 t2"));
        if let Some(e) = echo.clone() {
            b["echo"] = e;
        }
        let v = post(&app, b).await.json();
        assert_eq!(v["choices"][0]["text"], plain_text, "echo={echo:?}");
    }
}

#[tokio::test]
async fn echo_stream_first_chunk_with_usage_slot() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": true});
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.content_type.starts_with("text/event-stream"), "content-type = {}", reply.content_type);
    let chunks = sse_chunks(&reply.body);
    // echo chunk + 4 delta chunk + 最終 finish chunk + usage chunk
    assert_eq!(chunks[0]["choices"][0]["text"], "t0 t1 t2");
    assert_eq!(chunks[0]["choices"][0]["finish_reason"], Value::Null);
    assert_eq!(chunks[0]["usage"], Value::Null, "include_usage で usage: null が無い: {}", chunks[0]);
    // 先頭 chunk の後ろにプロンプトは再登場しない
    let rest: String = chunks[1..]
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(words(&rest), ["t3", "t4", "t5", "t6"], "rest = {rest:?}");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]), "usage chunk が最後でない: {last}");
    assert_eq!(last["usage"]["prompt_tokens"], 3);
    assert_eq!(last["usage"]["completion_tokens"], 4);
    // [DONE] はちょうど 1 回
    assert_eq!(reply.body.matches("data: [DONE]").count(), 1, "body = {}", reply.body);
}

#[tokio::test]
async fn echo_stream_with_max_tokens_zero_is_prompt_then_finish() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    b["max_tokens"] = json!(0);
    b["stream"] = json!(true);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let chunks = sse_chunks(&reply.body);
    assert_eq!(chunks.len(), 2, "chunks = {chunks:?}");
    assert_eq!(chunks[0]["choices"][0]["text"], "t0 t1 t2");
    assert_eq!(chunks[0]["choices"][0]["finish_reason"], Value::Null);
    assert_eq!(chunks[1]["choices"][0]["text"], "");
    assert_eq!(chunks[1]["choices"][0]["finish_reason"], "length");
    assert_eq!(reply.body.matches("data: [DONE]").count(), 1);
}

#[tokio::test]
async fn echo_type_error_carries_param() {
    let app = test_app();
    for echo in [json!("yes"), json!(1), json!([true]), json!({"v": true}), json!(1.5)] {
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
async fn suffix_is_accepted_and_ignored_for_every_type() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    let base_text = base["choices"][0]["text"].as_str().unwrap().to_string();

    for suffix in [
        json!("XYZ"),
        json!(123),
        json!({"insert": "XYZ"}),
        json!([1, 2]),
        json!(true),
        Value::Null,
    ] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["suffix"] = suffix.clone();
        let reply = post(&app, b.clone()).await;
        assert_eq!(reply.status, StatusCode::OK, "suffix={suffix}: {}", reply.body);
        let v = reply.json();
        assert_eq!(v["choices"][0]["text"], base_text, "suffix={suffix} で出力が変わった");
        assert_eq!(v["usage"], base["usage"], "suffix={suffix} で usage が変わった");
        assert!(v.get("suffix").is_none(), "suffix={suffix}: 応答に現れた: {v}");
        assert!(
            !v["choices"][0]["text"].as_str().unwrap().contains("XYZ"),
            "suffix={suffix} が本文へ混入した: {v}"
        );

        // ストリームでも同じ本文
        b["stream"] = json!(true);
        let reply = post(&app, b).await;
        assert_eq!(reply.status, StatusCode::OK, "suffix={suffix}: {}", reply.body);
        assert_eq!(sse_text(&reply.body), base_text, "suffix={suffix} (stream)");
    }
}

#[tokio::test]
async fn suffix_does_not_interact_with_echo() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["echo"] = json!(true);
    let echoed = post(&app, b.clone()).await.json();
    let echoed_text = echoed["choices"][0]["text"].as_str().unwrap().to_string();

    b["suffix"] = json!("XYZ");
    let v = post(&app, b).await.json();
    assert_eq!(v["choices"][0]["text"], echoed_text, "suffix で echo 出力が変わった: {v}");
    assert!(!v["choices"][0]["text"].as_str().unwrap().contains("XYZ"));
}

// ---------------------------------------------------------------------------
// logprobs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn logprobs_in_range_is_accepted_and_stays_null() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1 t2"))).await.json();
    for lp in [Value::Null, json!(false), json!(true), json!(0), json!(1), json!(5)] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["logprobs"] = lp.clone();
        let reply = post(&app, b.clone()).await;
        assert_eq!(reply.status, StatusCode::OK, "logprobs={lp}: {}", reply.body);
        let v = reply.json();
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
async fn logprobs_out_of_range_or_wrong_type_is_400_with_param() {
    let app = test_app();
    for lp in [
        json!(6),
        json!(-1),
        json!(100),
        json!(1.5),
        json!("yes"),
        json!({"n": 1}),
        json!([1]),
    ] {
        let mut b = body_with(json!("t0 t1 t2"));
        b["logprobs"] = lp.clone();
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some("logprobs"));
        assert!(
            reply.body.contains("logprobs"),
            "logprobs={lp}: フィールド名が無い: {}",
            reply.body
        );
    }
}

// ---------------------------------------------------------------------------
// max_tokens: 0 / max_completion_tokens: 0
// ---------------------------------------------------------------------------

#[tokio::test]
async fn max_tokens_zero_returns_empty_text_and_length() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["max_tokens"] = json!(0);
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let v = reply.json();
    assert_eq!(v["choices"][0]["text"], "");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["prompt_tokens"], 3);
    assert_eq!(v["usage"]["completion_tokens"], 0);
    assert_eq!(v["usage"]["total_tokens"], 3);
    assert_eq!(v["choices"][0]["logprobs"], Value::Null);
}

#[tokio::test]
async fn max_tokens_zero_stream_has_only_finish_and_usage_chunks() {
    let app = test_app();
    let mut b = body_with(json!("t0 t1 t2"));
    b["max_tokens"] = json!(0);
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": true});
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let chunks = sse_chunks(&reply.body);
    assert_eq!(chunks.len(), 2, "chunks = {chunks:?}");
    assert_eq!(chunks[0]["choices"][0]["text"], "");
    assert_eq!(chunks[0]["choices"][0]["finish_reason"], "length");
    assert_eq!(chunks[0]["usage"], Value::Null);
    assert_eq!(chunks[1]["choices"], json!([]));
    assert_eq!(chunks[1]["usage"]["prompt_tokens"], 3);
    assert_eq!(chunks[1]["usage"]["completion_tokens"], 0);
    assert_eq!(reply.body.matches("data: [DONE]").count(), 1);
}

#[tokio::test]
async fn max_completion_tokens_zero_alias_and_precedence() {
    let app = test_app();
    // 別名のみ 0 → 空本文 + length
    let mut b = body_with(json!("t0 t1"));
    b.as_object_mut().unwrap().remove("max_tokens");
    b["max_completion_tokens"] = json!(0);
    let v = post(&app, b).await.json();
    assert_eq!(v["choices"][0]["text"], "");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 0);

    // max_tokens が優先: 0 が勝ち、max_completion_tokens=5 は無視される
    let mut b = body_with(json!("t0 t1"));
    b["max_tokens"] = json!(0);
    b["max_completion_tokens"] = json!(5);
    let v = post(&app, b).await.json();
    assert_eq!(v["choices"][0]["text"], "");
    assert_eq!(v["usage"]["completion_tokens"], 0);

    // 逆: max_tokens=2 が勝ち、max_completion_tokens=0 は無視される
    let mut b = body_with(json!("t0 t1"));
    b["max_tokens"] = json!(2);
    b["max_completion_tokens"] = json!(0);
    let v = post(&app, b).await.json();
    assert_eq!(words(v["choices"][0]["text"].as_str().unwrap()), ["t2", "t3"]);
    assert_eq!(v["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn negative_max_tokens_is_json_400_even_with_stream() {
    let app = test_app();
    for (field, value) in [("max_tokens", -1), ("max_completion_tokens", -7)] {
        let mut b = body_with(json!("t0 t1"));
        b[field] = json!(value);
        b["stream"] = json!(true);
        let reply = post(&app, b).await;
        assert_error_envelope(&reply, StatusCode::BAD_REQUEST, Some(field));
        assert!(!reply.body.starts_with("data:"), "SSE に化けた: {}", reply.body);
    }
}

// ---------------------------------------------------------------------------
// エラー封筒の chat との一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_envelope_matches_chat_for_shared_params() {
    let app = test_app();
    let cases: [(&str, Value); 6] = [
        ("temperature", json!(-1)),
        ("temperature", json!(3)),
        ("top_p", json!(2)),
        ("top_p", json!(0)),
        ("n", json!(2)),
        ("max_tokens", json!(-3)),
    ];
    for (field, value) in cases {
        let mut cb = body_with(json!("t0 t1"));
        cb[field] = value.clone();
        let mut chb = chat_body_with(json!({}));
        chb[field] = value.clone();
        let c = post(&app, cb).await;
        let h = post_chat(&app, chb).await;
        assert_error_envelope(&c, StatusCode::BAD_REQUEST, Some(field));
        assert_error_envelope(&h, StatusCode::BAD_REQUEST, Some(field));
        let (cv, hv) = (c.json(), h.json());
        assert_eq!(cv["error"]["type"], hv["error"]["type"], "{field}={value}: type が違う");
        assert_eq!(cv["error"]["param"], hv["error"]["param"], "{field}={value}: param が違う");
        assert_eq!(cv["error"]["code"], hv["error"]["code"]);
    }

    // stream_options の型違いも同じ param になる
    let mut cb = body_with(json!("t0 t1"));
    cb["stream_options"] = json!({"include_usage": "yes"});
    let mut chb = chat_body_with(json!({}));
    chb["stream_options"] = json!({"include_usage": "yes"});
    let (c, h) = (post(&app, cb).await, post_chat(&app, chb).await);
    assert_error_envelope(&c, StatusCode::BAD_REQUEST, Some("stream_options.include_usage"));
    assert_error_envelope(&h, StatusCode::BAD_REQUEST, Some("stream_options.include_usage"));
}

#[tokio::test]
async fn model_not_found_envelope_matches_chat() {
    let app = test_app();
    let mut cb = body_with(json!("t0"));
    cb["model"] = json!("no-such-model");
    let mut chb = chat_body_with(json!({}));
    chb["model"] = json!("no-such-model");
    let (c, h) = (post(&app, cb).await, post_chat(&app, chb).await);
    let cv = assert_error_envelope(&c, StatusCode::NOT_FOUND, None);
    let hv = assert_error_envelope(&h, StatusCode::NOT_FOUND, None);
    assert_eq!(cv["error"]["type"], hv["error"]["type"]);
    assert!(
        cv["error"]["message"].as_str().unwrap().contains("not found"),
        "message = {}",
        cv["error"]["message"]
    );
    assert!(!c.body.contains("no-such-model\""), "封筒以外にモデル名が漏れた: {}", c.body);
}

#[tokio::test]
async fn malformed_json_is_same_envelope_on_both_endpoints() {
    let app = test_app();
    for raw in ["{", "not json", "{\"model\":\"denno-test\",\"prompt\":", "null"] {
        let c = post_raw(&app, "/v1/completions", raw).await;
        let h = post_raw(&app, "/v1/chat/completions", raw).await;
        assert_error_envelope(&c, StatusCode::BAD_REQUEST, None);
        assert_error_envelope(&h, StatusCode::BAD_REQUEST, None);
        assert_eq!(
            c.json()["error"]["type"],
            h.json()["error"]["type"],
            "raw={raw}: type が違う"
        );
    }
}

// ---------------------------------------------------------------------------
// seed (task 3016: 旧経路でも受理・検証し、サンプラへ渡す)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn seed_type_error_is_400_with_param_and_matches_chat() {
    let app = test_app();
    for seed in [json!("x"), json!(1.5), json!(true), json!([1]), json!({"v": 1})] {
        let mut cb = body_with(json!("t0 t1"));
        cb["seed"] = seed.clone();
        let mut chb = chat_body_with(json!({}));
        chb["seed"] = seed.clone();
        let c = post(&app, cb).await;
        let h = post_chat(&app, chb).await;
        assert_error_envelope(&c, StatusCode::BAD_REQUEST, Some("seed"));
        assert_error_envelope(&h, StatusCode::BAD_REQUEST, Some("seed"));
        assert_eq!(c.json()["error"]["type"], h.json()["error"]["type"], "seed={seed}");
    }
}

#[tokio::test]
async fn seed_is_accepted_and_honoured_in_both_modes() {
    let app = test_app();
    let mut texts = Vec::new();
    for seed in 1..=8 {
        let mut b = body_with(json!("t0 t1"));
        b["max_tokens"] = json!(8);
        b["temperature"] = json!(1.0);
        b["seed"] = json!(seed);
        let reply = post(&app, b.clone()).await;
        assert_eq!(reply.status, StatusCode::OK, "seed={seed}: {}", reply.body);
        let v = reply.json();
        let text = v["choices"][0]["text"].as_str().unwrap().to_string();
        // 同じ seed は同じ本文 (決定性)
        let again = post(&app, b).await.json();
        assert_eq!(again["choices"][0]["text"], text, "seed={seed} で再現しない");
        texts.push(text);
    }
    texts.sort();
    texts.dedup();
    assert!(
        texts.len() > 1,
        "seed がサンプラへ渡っていない (8 seed で本文が同一)"
    );

    // ストリームでも受理され、非ストリームと同じ本文になる
    let mut b = body_with(json!("t0 t1"));
    b["max_tokens"] = json!(8);
    b["temperature"] = json!(1.0);
    b["seed"] = json!(3);
    let plain = post(&app, b.clone()).await.json();
    b["stream"] = json!(true);
    let streamed = post(&app, b).await;
    assert_eq!(streamed.status, StatusCode::OK, "body = {}", streamed.body);
    assert_eq!(sse_text(&streamed.body), plain["choices"][0]["text"].as_str().unwrap());
}

// ---------------------------------------------------------------------------
// 未知フィールドと決定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_fields_are_ignored_without_changing_output() {
    let app = test_app();
    let base = post(&app, body_with(json!("t0 t1"))).await.json();
    let mut b = body_with(json!("t0 t1"));
    b["suffix"] = json!("XYZ");
    b["user"] = json!("u-1");
    b["foo"] = json!({"bar": [1, 2, 3]});
    let reply = post(&app, b).await;
    assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
    let v = reply.json();
    assert_eq!(v["choices"][0]["text"], base["choices"][0]["text"]);
    assert_eq!(v["usage"], base["usage"]);
    assert!(v.get("foo").is_none() && v.get("user").is_none());
}

#[tokio::test]
async fn repeated_requests_are_deterministic() {
    let app = test_app();
    let mut prev: Option<(String, Value, Value)> = None;
    for _ in 0..3 {
        let reply = post(&app, body_with(json!("t0 t1"))).await;
        assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
        let v = reply.json();
        let got = (
            v["choices"][0]["text"].as_str().unwrap().to_string(),
            v["usage"].clone(),
            v["choices"][0]["finish_reason"].clone(),
        );
        if let Some(p) = &prev {
            assert_eq!(p, &got, "同一リクエストで結果が変わった: {v}");
        }
        prev = Some(got);
        // id は毎回新しい (cmpl- + 24hex)
        let id = v["id"].as_str().unwrap();
        assert!(id.starts_with("cmpl-") && id.len() == 29, "id = {id}");
    }
}
