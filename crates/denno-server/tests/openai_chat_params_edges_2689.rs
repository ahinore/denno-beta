//! task 2689: OpenAI `/v1/chat/completions` の `response_format` /
//! `logprobs` + `top_logprobs` / `stop` / `seed` / `max_tokens` /
//! `max_completion_tokens` / `n` / `stream_options.include_usage` の
//! 組み合わせエッジ契約。
//!
//! 既存ファイルとの役割分担 (重複を避けつつ、本ファイルは「行列」で固定する):
//! - `openai_response_format_1616.rs` / `json_schema_*`: 単体の受理・拒否形
//! - `openai_logprobs_981.rs` / `openai_logprobs_seed_1259.rs`: logprob の解析値
//! - `openai_stop_seq_edge_2464.rs`: stop の打ち切り位置
//! - `openai_stream_opts_edge_2474.rs`: include_usage のワイヤ形
//! - 本ファイル: 上記パラメータの**取り得る値の全行列**を 1 か所で固定し、
//!   ストリーム指定時でも検証エラーが SSE ではなく JSON 400 になること、
//!   `include_usage` の最終 chunk 契約を再確認する。
//!
//! 固定する契約:
//!
//! 1. `response_format` の `text` / `json_object` / `json_schema`
//!    (strict true/false) は 200。`json_object` / `json_schema` は system に
//!    指示を足すため `usage.prompt_tokens` が `text` より増える。不正 / 未知の
//!    `type` は `error.param` 付きの OpenAI 封筒 400。
//! 2. `logprobs: true` の `top_logprobs` は 0 / 1 / 5 / 20 が受理され、
//!    各 entry の `top_logprobs` 件数は `min(n, 語彙長)`。21 / 負値は 400。
//!    `logprobs: false` または未指定で `top_logprobs` を付けると 400
//!    (`requires logprobs=true`)。
//! 3. `stop` は文字列 = 1 要素配列、空配列 = 未指定、4 件配列は全件有効、
//!    4 件超も既存契約どおり全件有効 (拒否しない)。
//!    `seed` は同じ値で決定的、`max_tokens` と `max_completion_tokens` は
//!    `max_tokens` 優先、`n=1` のみ受理 (`n>1` / 0 / 負値は 400)。
//! 4. `stream_options: {"include_usage": true}` の SSE は、
//!    finish_reason chunk の直後に `choices: []` + `usage` の chunk が 1 個、
//!    その他の chunk は `"usage": null`、最後が `data: [DONE]`。
//!
//! ダミーモデル + ダミートークナイザで決定論的。sleep は使わない。
//! `src/` は変更しない (test-only スコープ)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_engine, dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB,
};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const WIDE_CONTEXT: usize = 512;
/// dummy モデルの greedy 全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";

// ---------------------------------------------------------------------------
// app / HTTP 補助
// ---------------------------------------------------------------------------

fn app_from_engine(engine: Engine) -> Router {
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
    denno_server::router(state)
}

/// greedy で `t5..t11` → EOS 停止する標準 fixture。
fn dummy_app() -> Router {
    app_from_engine(dummy_engine("denno-test", None).unwrap())
}

/// EOS を避けて `max_tokens` ちょうどまで生成する決定的モデル
/// (openai_logprobs_981.rs と同型)。`finish_reason = "length"`。
struct SeqModel;

impl Model for SeqModel {
    fn context(&self) -> usize {
        WIDE_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let mut peak = (last + 1) % DUMMY_VOCAB;
        if peak == DUMMY_EOS as usize {
            peak += 1;
        }
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, WIDE_CONTEXT)
    }
}

fn seq_app() -> Router {
    app_from_engine(Engine::from_parts(
        Box::new(SeqModel),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    ))
}

/// 文脈長 512 の greedy モデル (長い `response_format` hint を収める)。
struct WideModel;

impl Model for WideModel {
    fn context(&self) -> usize {
        WIDE_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, WIDE_CONTEXT)
    }
}

fn wide_app() -> Router {
    app_from_engine(Engine::from_parts(
        Box::new(WideModel),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    ))
}

struct Resp {
    status: StatusCode,
    content_type: String,
    text: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.text).unwrap_or(Value::Null)
    }
}

async fn post(app: &Router, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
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
    Resp {
        status,
        content_type,
        text: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

async fn ok_json(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let r = post(app, &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.text);
    let v = r.json();
    assert_eq!(v["object"], "chat.completion", "body = {v}");
    assert_eq!(v["choices"].as_array().map(|a| a.len()), Some(1), "body = {v}");
    v
}

fn ns_content(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("choices[0].message.content が文字列でない: {v}"))
}

fn ns_finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("finish_reason が文字列でない: {v}"))
}

fn prompt_tokens(v: &Value) -> u64 {
    v["usage"]["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.prompt_tokens が無い: {v}"))
}

fn completion_tokens(v: &Value) -> u64 {
    v["usage"]["completion_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.completion_tokens が無い: {v}"))
}

/// OpenAI の 400 封筒を厳密に検証する。`param` は期待値。
fn assert_oa_error(r: &Resp, param: &str, needles: &[&str]) -> String {
    assert_eq!(
        r.status,
        StatusCode::BAD_REQUEST,
        "400 でない: status = {}, body = {}",
        r.status,
        r.text
    );
    assert!(
        r.content_type.starts_with("application/json"),
        "エラーが JSON でない (content-type = {:?}): {}",
        r.content_type,
        r.text
    );
    assert!(
        !r.text.starts_with("data:"),
        "検証エラーで SSE が始まった: {}",
        r.text
    );
    let v = r.json();
    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("body が object でない: {v}"));
    assert_eq!(top.keys().collect::<Vec<_>>(), vec!["error"], "封筒: {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut keys: Vec<&str> = err.keys().map(|k| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec!["code", "message", "param", "type"],
        "error のキー集合: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["code"], Value::Null, "body = {v}");
    assert_eq!(v["error"]["param"], param, "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "message が空: {v}");
    for leak in ["panicked", "unwrap()", "src/"] {
        assert!(!msg.contains(leak), "内部情報が漏れた: {msg}");
    }
    for needle in needles {
        assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
    }
    msg.to_string()
}

// ---------------------------------------------------------------------------
// SSE 補助
// ---------------------------------------------------------------------------

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

async fn ok_sse(app: &Router, mut body: Value) -> (String, Vec<Value>) {
    body["stream"] = json!(true);
    let r = post(app, &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.text);
    assert_eq!(r.content_type, "text/event-stream", "body = {}", r.text);
    assert!(
        r.text.trim_end().ends_with("data: [DONE]"),
        "[DONE] で終わらない: {}",
        r.text
    );
    let chunks = sse_chunks(&r.text);
    assert!(!chunks.is_empty(), "chunk が無い");
    (r.text, chunks)
}

fn stream_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

// ---------------------------------------------------------------------------
// 1. response_format の行列
// ---------------------------------------------------------------------------

fn short_schema() -> Value {
    json!({"type": "object", "properties": {"answer": {"type": "string"}},
           "required": ["answer"], "additionalProperties": false})
}

fn json_schema_format(strict: bool) -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "edge_out",
            "description": "deterministic test schema",
            "strict": strict,
            "schema": short_schema(),
        },
    })
}

#[tokio::test]
async fn response_format_text_is_identical_to_omitted_and_null() {
    let omitted = ok_json(&wide_app(), base_body()).await;
    let mut with_null = base_body();
    with_null["response_format"] = Value::Null;
    let null = ok_json(&wide_app(), with_null).await;
    let mut with_text = base_body();
    with_text["response_format"] = json!({"type": "text"});
    let text = ok_json(&wide_app(), with_text).await;

    assert_eq!(ns_content(&null), ns_content(&omitted));
    assert_eq!(ns_content(&text), ns_content(&omitted));
    assert_eq!(prompt_tokens(&null), prompt_tokens(&omitted));
    assert_eq!(prompt_tokens(&text), prompt_tokens(&omitted));
    assert_eq!(null["usage"], omitted["usage"]);
    assert_eq!(text["usage"], omitted["usage"]);
}

#[tokio::test]
async fn response_format_hints_reach_the_prompt_and_keep_output() {
    let text = ok_json(&wide_app(), {
        let mut b = base_body();
        b["response_format"] = json!({"type": "text"});
        b
    })
    .await;
    let obj = ok_json(&wide_app(), {
        let mut b = base_body();
        b["response_format"] = json!({"type": "json_object"});
        b
    })
    .await;
    let strict = ok_json(&wide_app(), {
        let mut b = base_body();
        b["response_format"] = json_schema_format(true);
        b
    })
    .await;
    let loose = ok_json(&wide_app(), {
        let mut b = base_body();
        b["response_format"] = json_schema_format(false);
        b
    })
    .await;

    // 生成は greedy で同一 (指示はプロンプトだけを変える)。
    assert_eq!(ns_content(&obj), ns_content(&text));
    assert_eq!(ns_content(&strict), ns_content(&text));
    assert_eq!(ns_content(&loose), ns_content(&text));
    // hint は system に足されるので prompt_tokens が増える。
    assert!(
        prompt_tokens(&obj) > prompt_tokens(&text),
        "json_object の hint がプロンプトへ載っていない: {} <= {}",
        prompt_tokens(&obj),
        prompt_tokens(&text)
    );
    assert!(
        prompt_tokens(&strict) > prompt_tokens(&text),
        "json_schema hint がプロンプトへ載っていない"
    );
    // strict の有無で schema は同じ (mode 表記だけ違う) ため差は小さいが、
    // どちらも schema 本文を含む。
    assert!(prompt_tokens(&loose) > prompt_tokens(&text));
}

#[tokio::test]
async fn invalid_response_formats_are_structured_400() {
    let cases: Vec<(&str, Value, &str, &str)> = vec![
        ("未知 type", json!({"type": "yaml"}), "response_format.type", "unsupported value"),
        ("type 欠落", json!({"name": "x"}), "response_format.type", "requires a string"),
        ("文字列", json!("text"), "response_format.type", "requires a string"),
        ("配列", json!([]), "response_format.type", "requires a string"),
        ("数値", json!(42), "response_format.type", "requires a string"),
        ("null 以外の bool", json!(true), "response_format.type", "requires a string"),
        (
            "json_schema 欠落",
            json!({"type": "json_schema"}),
            "response_format.json_schema",
            "is required",
        ),
        (
            "json_schema が文字列",
            json!({"type": "json_schema", "json_schema": "nope"}),
            "response_format.json_schema",
            "must be a JSON object",
        ),
        (
            "name 欠落",
            json!({"type": "json_schema", "json_schema": {"schema": {"type": "string"}}}),
            "response_format.json_schema",
            "name",
        ),
        (
            "schema 欠落",
            json!({"type": "json_schema", "json_schema": {"name": "n"}}),
            "response_format.json_schema",
            "schema is required",
        ),
        (
            "strict が bool でない",
            json!({"type": "json_schema", "json_schema": {
                "name": "n", "strict": "yes", "schema": {"type": "string"}
            }}),
            "response_format.json_schema",
            "boolean",
        ),
    ];

    for (label, fmt, param, needle) in cases {
        let mut body = base_body();
        body["response_format"] = fmt.clone();
        let r = post(&wide_app(), &body).await;
        assert_oa_error(&r, param, &[needle]);

        // stream: true でも JSON 400 のまま (SSE を開かない)。
        let mut stream_body = body.clone();
        stream_body["stream"] = json!(true);
        let rs = post(&wide_app(), &stream_body).await;
        assert_oa_error(&rs, param, &[needle]);
        assert_eq!(rs.text, r.text, "{label}: stream と非 stream で本文が違う");
    }
}

#[tokio::test]
async fn json_schema_strict_rejects_incomplete_object_schema() {
    // strict: true は additionalProperties: false と全 property の required を要求。
    let bad = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "bad",
            "strict": true,
            "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
        },
    });
    let mut body = base_body();
    body["response_format"] = bad.clone();
    assert_oa_error(
        &post(&wide_app(), &body).await,
        "response_format.json_schema",
        &["additionalProperties"],
    );

    // 同じ schema でも strict: false なら受理される。
    let mut loose = bad;
    loose["json_schema"]["strict"] = json!(false);
    let mut body = base_body();
    body["response_format"] = loose;
    let v = ok_json(&wide_app(), body).await;
    assert_eq!(ns_content(&v), GREEDY);
}

// ---------------------------------------------------------------------------
// 2. logprobs + top_logprobs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn top_logprobs_bounds_0_1_5_20_are_accepted() {
    for n in [0i64, 1, 5, 20] {
        let mut body = base_body();
        body["max_tokens"] = json!(3);
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(n);
        let v = ok_json(&seq_app(), body).await;
        assert_eq!(ns_finish(&v), "length", "top_logprobs={n}: {v}");
        let content = v["choices"][0]["logprobs"]["content"]
            .as_array()
            .unwrap_or_else(|| panic!("top_logprobs={n}: content が配列でない: {v}"));
        assert_eq!(
            content.len(),
            completion_tokens(&v) as usize,
            "top_logprobs={n}: entry 数 != 生成数: {v}"
        );
        let want = (n as usize).min(DUMMY_VOCAB);
        for e in content {
            let top = e["top_logprobs"].as_array().unwrap();
            assert_eq!(top.len(), want, "top_logprobs={n}: 件数: {e}");
            if want > 0 {
                assert_eq!(top[0]["token"], e["token"], "top_logprobs={n}: 先頭: {e}");
            }
        }
    }
}

#[tokio::test]
async fn top_logprobs_out_of_range_is_400_even_with_stream() {
    for n in [21i64, -1, -100] {
        let mut body = base_body();
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(n);
        assert_oa_error(
            &post(&seq_app(), &body).await,
            "top_logprobs",
            &["out of range"],
        );

        body["stream"] = json!(true);
        assert_oa_error(
            &post(&seq_app(), &body).await,
            "top_logprobs",
            &["out of range"],
        );
    }
}

#[tokio::test]
async fn top_logprobs_without_logprobs_true_is_400() {
    // logprobs 未指定 / false のどちらでも、top_logprobs 単独は 400。
    for logprobs in [None, Some(false)] {
        for n in [0i64, 1, 5, 20] {
            let mut body = base_body();
            if let Some(b) = logprobs {
                body["logprobs"] = json!(b);
            }
            body["top_logprobs"] = json!(n);
            assert_oa_error(
                &post(&seq_app(), &body).await,
                "top_logprobs",
                &["requires logprobs=true"],
            );
        }
    }
}

#[tokio::test]
async fn logprobs_false_and_omitted_emit_null_logprobs_and_same_output() {
    let baseline = ok_json(&seq_app(), {
        let mut b = base_body();
        b["max_tokens"] = json!(3);
        b
    })
    .await;
    for logprobs in [Value::Null, json!(false)] {
        let mut body = base_body();
        body["max_tokens"] = json!(3);
        body["logprobs"] = logprobs.clone();
        let v = ok_json(&seq_app(), body).await;
        assert_eq!(v["choices"][0]["logprobs"], Value::Null, "logprobs={logprobs}: {v}");
        assert_eq!(ns_content(&v), ns_content(&baseline));
        assert_eq!(v["usage"], baseline["usage"]);
    }
}

#[tokio::test]
async fn streaming_logprobs_and_include_usage_final_chunk() {
    let mut body = base_body();
    body["max_tokens"] = json!(3);
    body["logprobs"] = json!(true);
    body["top_logprobs"] = json!(2);
    body["stream_options"] = json!({"include_usage": true});
    let (_, chunks) = ok_sse(&seq_app(), body).await;

    let lp_chunks: Vec<&Value> = chunks
        .iter()
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .collect();
    assert_eq!(lp_chunks.len(), 3, "logprobs chunk 数 != 生成数: {chunks:?}");
    for c in lp_chunks {
        let content = c["choices"][0]["logprobs"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1, "1 chunk = 1 token: {c}");
        assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 2);
    }

    let last = chunks.last().expect("chunk が無い");
    assert_eq!(last["choices"], json!([]), "usage chunk の choices: {last}");
    assert_eq!(
        last["usage"]["total_tokens"].as_u64(),
        Some(last["usage"]["prompt_tokens"].as_u64().unwrap()
            + last["usage"]["completion_tokens"].as_u64().unwrap()),
        "usage の合計が違う: {last}"
    );
}

// ---------------------------------------------------------------------------
// 3. stop / seed / max_tokens / n
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_string_equals_single_element_array() {
    let mut as_string = base_body();
    as_string["stop"] = json!("t8");
    let mut as_array = base_body();
    as_array["stop"] = json!(["t8"]);

    let s = ok_json(&dummy_app(), as_string).await;
    let a = ok_json(&dummy_app(), as_array).await;
    assert_eq!(ns_content(&s), "t5 t6 t7 ", "stop string: {s}");
    assert_eq!(ns_finish(&s), "stop");
    assert_eq!(ns_content(&s), ns_content(&a));
    assert_eq!(ns_finish(&a), ns_finish(&s));
    assert_eq!(s["usage"], a["usage"]);
}

#[tokio::test]
async fn stop_empty_array_equals_omitted() {
    let omitted = ok_json(&dummy_app(), base_body()).await;
    let mut body = base_body();
    body["stop"] = json!([]);
    let empty = ok_json(&dummy_app(), body).await;
    assert_eq!(ns_content(&empty), GREEDY);
    assert_eq!(ns_content(&empty), ns_content(&omitted));
    assert_eq!(empty["usage"], omitted["usage"]);
}

#[tokio::test]
async fn stop_four_items_are_all_honored() {
    let mut body = base_body();
    body["stop"] = json!(["zz0", "zz1", "t8", "zz3"]);
    let v = ok_json(&dummy_app(), body).await;
    assert_eq!(ns_finish(&v), "stop");
    assert_eq!(ns_content(&v), "t5 t6 t7 ", "4 件目までの一致で切る: {v}");
}

#[tokio::test]
async fn stop_more_than_four_items_is_accepted_and_fully_honored() {
    // OpenAI 仕様の上限 4 件を超えても、既存契約どおり拒否せず全件有効。
    let mut body = base_body();
    body["stop"] = json!(["zz0", "zz1", "zz2", "zz3", "t6"]);
    let v = ok_json(&dummy_app(), body).await;
    assert_eq!(ns_finish(&v), "stop", "{v}");
    assert_eq!(ns_content(&v), "t5 ", "5 件目が効いていない: {v}");
}

#[tokio::test]
async fn seed_is_deterministic_and_must_be_integer() {
    let mut body = base_body();
    body["seed"] = json!(42);
    let a = ok_json(&dummy_app(), body.clone()).await;
    let b = ok_json(&dummy_app(), body.clone()).await;
    assert_eq!(ns_content(&a), ns_content(&b), "同じ seed で出力が違う");
    assert_eq!(a["usage"], b["usage"]);
    assert_eq!(a["system_fingerprint"], b["system_fingerprint"]);
    assert_eq!(ns_content(&a), GREEDY);

    // 負値も i64 として受理される (OpenAI と同じ「任意の整数」)。
    let mut neg = base_body();
    neg["seed"] = json!(-1);
    assert_eq!(ok_json(&dummy_app(), neg).await["object"], "chat.completion");

    // 型違いは param 付き 400。
    for bad in [json!("42"), json!(1.5), json!(true), json!([1])] {
        let mut b = base_body();
        b["seed"] = bad.clone();
        assert_oa_error(&post(&dummy_app(), &b).await, "seed", &["must be an integer"]);
    }
}

#[tokio::test]
async fn max_tokens_and_max_completion_tokens_precedence_and_bounds() {
    // max_tokens だけで生成長が決まる。
    let mut only_max = base_body();
    only_max["max_tokens"] = json!(3);
    let v = ok_json(&seq_app(), only_max).await;
    assert_eq!(completion_tokens(&v), 3, "{v}");

    // max_completion_tokens だけでも同じ。
    let mut only_mct = base_body();
    only_mct["max_tokens"] = Value::Null;
    only_mct["max_completion_tokens"] = json!(3);
    let v = ok_json(&seq_app(), only_mct).await;
    assert_eq!(completion_tokens(&v), 3, "{v}");

    // 両方指定時は max_tokens が優先 (5 > 2)。
    let mut both = base_body();
    both["max_tokens"] = json!(5);
    both["max_completion_tokens"] = json!(2);
    let v = ok_json(&seq_app(), both).await;
    assert_eq!(completion_tokens(&v), 5, "max_tokens 優先でない: {v}");

    // 負値はそれぞれの param 名で 400。
    let mut neg_max = base_body();
    neg_max["max_tokens"] = json!(-1);
    assert_oa_error(&post(&seq_app(), &neg_max).await, "max_tokens", &["must be >= 0"]);

    let mut neg_mct = base_body();
    neg_mct["max_completion_tokens"] = json!(-1);
    assert_oa_error(
        &post(&seq_app(), &neg_mct).await,
        "max_completion_tokens",
        &["must be >= 0"],
    );
}

#[tokio::test]
async fn n_one_is_accepted_and_n_above_one_is_400() {
    let mut body = base_body();
    body["n"] = json!(1);
    let v = ok_json(&dummy_app(), body).await;
    assert_eq!(v["choices"].as_array().unwrap().len(), 1);

    for bad in [2i64, 0, -1] {
        let mut b = base_body();
        b["n"] = json!(bad);
        assert_oa_error(&post(&dummy_app(), &b).await, "n", &["only n=1 is supported"]);
    }
}

// ---------------------------------------------------------------------------
// 4. stream_options.include_usage の最終 chunk 契約
// ---------------------------------------------------------------------------

#[tokio::test]
async fn include_usage_true_emits_single_trailing_usage_chunk() {
    let mut body = base_body();
    body["stream_options"] = json!({"include_usage": true});
    let (text, chunks) = ok_sse(&dummy_app(), body).await;

    // 生ワイヤ: data 行だけ、[DONE] は 1 回だけ末尾。
    for line in text.lines().filter(|l| !l.is_empty()) {
        assert!(line.starts_with("data: "), "data 以外の行: {line:?}");
    }
    assert_eq!(text.matches("[DONE]").count(), 1, "DONE が複数: {text}");

    assert!(chunks.len() >= 3, "chunk が少なすぎる: {chunks:?}");
    let (last, rest) = chunks.split_last().unwrap();
    // 最終 chunk = usage chunk (choices 空)。
    assert_eq!(last["object"], "chat.completion.chunk");
    assert_eq!(last["choices"], json!([]), "usage chunk: {last}");
    let usage = last["usage"].as_object().expect("usage が object でない");
    let mut ukeys: Vec<&str> = usage.keys().map(|k| k.as_str()).collect();
    ukeys.sort_unstable();
    assert_eq!(ukeys, vec!["completion_tokens", "prompt_tokens", "total_tokens"]);
    let p = usage["prompt_tokens"].as_u64().unwrap();
    let c = usage["completion_tokens"].as_u64().unwrap();
    assert_eq!(usage["total_tokens"].as_u64(), Some(p + c), "{last}");
    assert!(p > 0 && c > 0, "usage が 0: {last}");

    // 直前 chunk が finish_reason、それ以外は usage: null。
    let finish = rest.last().expect("finish chunk が無い");
    assert_eq!(finish["choices"][0]["finish_reason"], "stop", "{finish}");
    assert_eq!(finish["usage"], Value::Null, "{finish}");
    for c in rest {
        assert_eq!(c["choices"].as_array().map(|a| a.len()), Some(1), "{c}");
        assert_eq!(c["usage"], Value::Null, "usage slot が無い/非 null: {c}");
    }
    // usage が非 null なのは最終 chunk だけ。
    let non_null = chunks.iter().filter(|c| !c["usage"].is_null()).count();
    assert_eq!(non_null, 1, "usage 非 null の chunk が 1 個でない: {chunks:?}");
    assert_eq!(stream_content(&chunks), GREEDY);
}

#[tokio::test]
async fn include_usage_false_and_omitted_emit_no_usage_field() {
    let mut omitted_body = base_body();
    omitted_body["stream_options"] = Value::Null;
    let (_, omitted) = ok_sse(&dummy_app(), omitted_body).await;

    let mut false_body = base_body();
    false_body["stream_options"] = json!({"include_usage": false});
    let (_, off) = ok_sse(&dummy_app(), false_body).await;

    for chunks in [&omitted, &off] {
        for c in chunks.iter() {
            assert!(
                c.get("usage").is_none(),
                "usage フィールドが出た: {c}"
            );
        }
    }
    assert_eq!(omitted.len(), off.len());
    assert_eq!(stream_content(&omitted), stream_content(&off));
}

#[tokio::test]
async fn include_usage_on_non_stream_is_ignored() {
    let mut body = base_body();
    body["stream"] = json!(false);
    body["stream_options"] = json!({"include_usage": true});
    let v = ok_json(&dummy_app(), body).await;
    let usage = v["usage"].as_object().expect("usage が object でない");
    assert!(usage.contains_key("total_tokens"), "{v}");
}

#[tokio::test]
async fn invalid_stream_options_are_400_before_sse() {
    for (label, opts, param, needle) in [
        (
            "include_usage 非 bool",
            json!({"include_usage": "yes"}),
            "stream_options.include_usage",
            "must be a boolean",
        ),
        (
            "stream_options 非 object",
            json!(5),
            "stream_options",
            "must be an object",
        ),
        (
            "stream_options 配列",
            json!([]),
            "stream_options",
            "must be an object",
        ),
    ] {
        let mut body = base_body();
        body["stream"] = json!(true);
        body["stream_options"] = opts.clone();
        let r = post(&dummy_app(), &body).await;
        assert_oa_error(&r, param, &[needle]);
        assert!(!r.text.contains(label), "label が本文に混入: {label}");
    }
}
