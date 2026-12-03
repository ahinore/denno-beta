//! task 4054: `/v1/completions` (OpenAI 旧 Completions) と `/api/generate`
//! (Ollama) の raw/legacy オプション契約テスト。
//!
//! 既存の P837 / P2149 / P2781 / P3016 / task 1624 / task 3201 のテストと
//! 同じ決定的ダミーモデル (peak = 直前トークン + 1、id 12 = EOS) を使い、
//! HTTP ワイヤ (axum Router + tower oneshot) で次を固定する:
//!
//! `/v1/completions`
//! - string prompt / 空 prompt / 1 要素配列 / batch / 非文字列
//! - `echo` true/false/型違い
//! - `suffix` (受理して無視、出力へ混入しない)
//! - `max_tokens` 0 / 負値 / 巨大値 / 非整数
//! - `temperature` / `top_p` の非有限 (1e40)・負値・範囲外
//! - `stop` の文字列 / 配列 / 非文字列混在
//! - 未知フィールドの許容
//! - 壊れた JSON -> 400 の OpenAI 封筒 (panic なし、内部パス漏れなし)
//!
//! `/api/generate`
//! - `raw` true/false の経路差
//! - `keep_alive` の文字列 (`"5m"` / `"0"` / `"-1m"`) と数値 (`0` / `-1` / `300`)
//! - `options` の境界値 (`num_predict` 0/負/正、`temperature`/`top_p` 非有限、
//!   `stop` 文字列/配列、`null` options)
//! - 欠落 / 空の `prompt`、空 / 未知の `model`
//! - `stream: false` (単一 JSON) と `stream: true` (NDJSON) のフレーミング一致
//! - 壊れた本文・型違い -> 4xx の `{"error": ...}` (panic なし)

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

/// 決定的ダミーモデル。peak = 直前トークン + 1、EOS は id 12。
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
}

async fn post_raw(app: &Router, uri: &str, body: &str) -> Resp {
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
    post_raw(app, uri, &body.to_string()).await
}

fn completion_body(prompt: Value) -> Value {
    json!({
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": false,
    })
}

fn generate_body(prompt: Value) -> Value {
    json!({
        "model": MODEL,
        "prompt": prompt,
        "stream": false,
        "raw": true,
        "options": {"num_predict": 4, "temperature": 0.0},
    })
}

/// OpenAI 形式のエラー封筒を検査する。
fn assert_oa_error(r: &Resp, status: StatusCode, param: &str) {
    assert_eq!(r.status, status, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["param"], param, "body = {v}");
    assert!(v["error"]["message"].as_str().is_some(), "body = {v}");
    assert_no_leak(&r.body);
}

/// Ollama 形式のエラー本文を検査する。
fn assert_ollama_error(r: &Resp, status: StatusCode) {
    assert_eq!(r.status, status, "body = {}", r.body);
    let v = r.json();
    assert!(v["error"].is_string(), "error が文字列でない: {v}");
    assert_no_leak(&r.body);
}

/// 内部パス・panic 文字列が応答へ漏れていないこと。
fn assert_no_leak(body: &str) {
    for needle in ["home/", "panicked", "crates/", ".rs:", "RUST_BACKTRACE"] {
        assert!(
            !body.contains(needle),
            "内部情報が漏れている ({needle}): {body}"
        );
    }
}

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

fn ndjson_text(lines: &[Value]) -> String {
    lines
        .iter()
        .map(|l| l["response"].as_str().unwrap_or_default())
        .collect()
}

// ===========================================================================
// /v1/completions
// ===========================================================================

#[tokio::test]
async fn completions_string_prompt_and_empty_prompt() {
    let app = test_app();

    let r = post(&app, "/v1/completions", &completion_body(json!("t0 t1 t2"))).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["object"], "text_completion");
    assert_eq!(
        v["choices"][0]["text"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["t3", "t4", "t5", "t6"]
    );

    // 空文字は生成不能 -> 400 (param = prompt)
    let mut b = completion_body(json!(""));
    b["prompt"] = json!("");
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "prompt",
    );

    // 1 要素配列の空文字も同じ
    let mut b = completion_body(json!([""]));
    b["prompt"] = json!([""]);
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "prompt",
    );
}

#[tokio::test]
async fn completions_prompt_array_forms_and_types() {
    let app = test_app();

    // 1 要素の文字列配列は文字列と同じ結果
    let base = post(&app, "/v1/completions", &completion_body(json!("t0 t1 t2"))).await;
    let arr = post(
        &app,
        "/v1/completions",
        &completion_body(json!(["t0 t1 t2"])),
    )
    .await;
    assert_eq!(arr.status, StatusCode::OK, "body = {}", arr.body);
    assert_eq!(
        arr.json()["choices"][0]["text"],
        base.json()["choices"][0]["text"]
    );

    // batch (2 要素) と空配列は 400 (param = prompt)
    assert_oa_error(
        &post(&app, "/v1/completions", &completion_body(json!(["a", "b"]))).await,
        StatusCode::BAD_REQUEST,
        "prompt",
    );
    assert_oa_error(
        &post(&app, "/v1/completions", &completion_body(json!([]))).await,
        StatusCode::BAD_REQUEST,
        "prompt",
    );

    // トークン ID 配列 / 数値 / null は 400
    for bad in [json!([1, 2, 3]), json!(123), Value::Null, json!({"a": 1})] {
        assert_oa_error(
            &post(&app, "/v1/completions", &completion_body(bad.clone())).await,
            StatusCode::BAD_REQUEST,
            "prompt",
        );
    }
}

#[tokio::test]
async fn completions_echo_true_false_and_type() {
    let app = test_app();
    let prompt = "t0 t1 t2";

    let plain = post(&app, "/v1/completions", &completion_body(json!(prompt))).await;
    let plain_text = plain.json()["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();

    let mut b = completion_body(json!(prompt));
    b["echo"] = json!(true);
    let echoed = post(&app, "/v1/completions", &b).await;
    assert_eq!(echoed.status, StatusCode::OK, "body = {}", echoed.body);
    let text = echoed.json()["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(text.starts_with(prompt), "echo 前置が無い: {text:?}");
    assert_eq!(&text[prompt.len()..], plain_text);

    let mut b = completion_body(json!(prompt));
    b["echo"] = json!(false);
    let not_echoed = post(&app, "/v1/completions", &b).await;
    assert_eq!(
        not_echoed.json()["choices"][0]["text"].as_str().unwrap(),
        plain_text
    );

    // echo の型違いは param = echo の 400
    let mut b = completion_body(json!(prompt));
    b["echo"] = json!("yes");
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "echo",
    );
}

#[tokio::test]
async fn completions_suffix_is_accepted_and_ignored() {
    let app = test_app();
    let base = post(&app, "/v1/completions", &completion_body(json!("t0 t1 t2"))).await;
    let base_text = base.json()["choices"][0]["text"].clone();
    let base_usage = base.json()["usage"].clone();

    for suffix in [
        json!("XYZ"),
        json!({"insert": "XYZ"}),
        json!([1, 2]),
        Value::Null,
    ] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["suffix"] = suffix.clone();
        let r = post(&app, "/v1/completions", &b).await;
        assert_eq!(r.status, StatusCode::OK, "suffix={suffix}: {}", r.body);
        let v = r.json();
        assert_eq!(
            v["choices"][0]["text"], base_text,
            "suffix={suffix} で出力が変わった"
        );
        assert_eq!(
            v["usage"], base_usage,
            "suffix={suffix} で usage が変わった"
        );
        assert!(v.get("suffix").is_none(), "応答に suffix が現れた: {v}");
        assert!(!r.body.contains("XYZ"), "suffix が本文へ混入した: {v}");
    }
}

#[tokio::test]
async fn completions_max_tokens_zero_negative_huge_and_float() {
    let app = test_app();

    // 0 -> 空本文 + length
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(0);
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["choices"][0]["text"], "");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 0);

    // 負値 -> 400 (param = max_tokens)
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(-1);
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "max_tokens",
    );

    // 巨大値は clamp されて panic しない (EOS まで = t3..t11)
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(i64::MAX);
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        v["choices"][0]["text"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11"],
        "v = {v}"
    );

    // 小数・文字列・bool は 400 (param = max_tokens)
    for bad in [json!(4.5), json!("4"), json!(true)] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["max_tokens"] = bad.clone();
        assert_oa_error(
            &post(&app, "/v1/completions", &b).await,
            StatusCode::BAD_REQUEST,
            "max_tokens",
        );
    }

    // i64 を超える数値 (1e40) も 400 (param = max_tokens)
    let mut b = completion_body(json!("t0 t1 t2"));
    b["max_tokens"] = json!(1e40);
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "max_tokens",
    );
}

#[tokio::test]
async fn completions_temperature_and_top_p_validation() {
    let app = test_app();

    // temperature: 1e40 は f32 で inf -> 400
    let mut b = completion_body(json!("t0 t1 t2"));
    b["temperature"] = json!(1e40);
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "temperature",
    );

    // 負値 / 上限超 -> 400
    for bad in [json!(-0.1), json!(2.5)] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["temperature"] = bad.clone();
        assert_oa_error(
            &post(&app, "/v1/completions", &b).await,
            StatusCode::BAD_REQUEST,
            "temperature",
        );
    }

    // top_p: 0 / 1 超 / 負値 / inf -> 400
    for bad in [json!(0), json!(1.5), json!(-0.5), json!(1e40)] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["top_p"] = bad.clone();
        assert_oa_error(
            &post(&app, "/v1/completions", &b).await,
            StatusCode::BAD_REQUEST,
            "top_p",
        );
    }

    // 境界値 (1.0) は通り、0.0 は (0, 1] の外なので 400
    let mut b = completion_body(json!("t0 t1 t2"));
    b["top_p"] = json!(1.0);
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::OK, "top_p=1.0: {}", r.body);
}

#[tokio::test]
async fn completions_stop_string_and_array_forms() {
    let app = test_app();
    let base = post(&app, "/v1/completions", &completion_body(json!("t0 t1 t2"))).await;
    let base_text = base.json()["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let last = base_text.split_whitespace().last().unwrap().to_string();

    for stop in [json!(last.clone()), json!([last.clone()])] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["stop"] = stop.clone();
        let r = post(&app, "/v1/completions", &b).await;
        assert_eq!(r.status, StatusCode::OK, "stop={stop}: {}", r.body);
        let text = r.json()["choices"][0]["text"].as_str().unwrap().to_string();
        assert!(
            !text.contains(&last),
            "stop={stop} が効いていない: {text:?}"
        );
    }

    // 配列内の非文字列要素は従来どおり無視する (P2149 の固定)
    let mut b = completion_body(json!("t0 t1 t2"));
    b["stop"] = json!([7, null, true, {"x": 1}, last.clone()]);
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let text = r.json()["choices"][0]["text"].as_str().unwrap().to_string();
    assert!(
        !text.contains(&last),
        "文字列 stop が効いていない: {text:?}"
    );

    // stop が数値 / object の単体 -> 400 (param 無し)
    for bad in [json!(7), json!({"a": 1})] {
        let mut b = completion_body(json!("t0 t1 t2"));
        b["stop"] = bad.clone();
        let r = post(&app, "/v1/completions", &b).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "stop={bad}: {}", r.body);
        assert_eq!(r.json()["error"]["type"], "invalid_request_error");
        assert_no_leak(&r.body);
    }
}

#[tokio::test]
async fn completions_unknown_fields_are_tolerated() {
    let app = test_app();
    let mut b = completion_body(json!("t0 t1 t2"));
    b["best_of"] = json!(1);
    b["logprobs"] = json!(2);
    b["n"] = json!(1);
    b["seed"] = json!(42);
    b["user"] = json!("u-1");
    b["presence_penalty"] = json!(0.0);
    b["future_option"] = json!({"nested": [1, 2, 3]});
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert_eq!(
        r.json()["choices"][0]["text"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["t3", "t4", "t5", "t6"]
    );

    // best_of != 1 と n != 1 は 400 (param 付き)
    let mut b = completion_body(json!("t0 t1 t2"));
    b["best_of"] = json!(2);
    assert_oa_error(
        &post(&app, "/v1/completions", &b).await,
        StatusCode::BAD_REQUEST,
        "best_of",
    );

    let mut b = completion_body(json!("t0 t1 t2"));
    b["n"] = json!(0);
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "body = {}", r.body);
    assert_eq!(r.json()["error"]["param"], "n");
}

#[tokio::test]
async fn completions_invalid_json_returns_clean_400() {
    let app = test_app();
    for body in ["{", "not json", "{\"prompt\": }", "[]"] {
        let r = post_raw(&app, "/v1/completions", body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body={body:?}: {}",
            r.body
        );
        let v = r.json();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "body={body:?}: {v}"
        );
        assert!(v["error"]["message"].as_str().is_some());
        assert_no_leak(&r.body);
    }
}

#[tokio::test]
async fn completions_stream_framing_with_echo() {
    let app = test_app();
    let mut b = completion_body(json!("t0 t1 t2"));
    b["stream"] = json!(true);
    b["echo"] = json!(true);
    let r = post(&app, "/v1/completions", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("text/event-stream"),
        "content-type = {}",
        r.content_type
    );
    assert!(
        r.body.trim_end().ends_with("data: [DONE]"),
        "body = {:?}",
        r.body
    );

    let chunks: Vec<Value> = r
        .body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect();
    assert!(!chunks.is_empty(), "chunk が無い");
    assert_eq!(chunks[0]["object"], "text_completion");
    assert_eq!(chunks[0]["choices"][0]["text"], "t0 t1 t2");
    let text: String = chunks
        .iter()
        .map(|c| c["choices"][0]["text"].as_str().unwrap_or_default())
        .collect();
    assert!(text.starts_with("t0 t1 t2"), "echo 前置が無い: {text:?}");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
}

// ===========================================================================
// /api/generate
// ===========================================================================

#[tokio::test]
async fn generate_raw_true_and_false_paths() {
    let app = test_app();

    // raw: true は chat template を通さない (t0 t1 t2 -> t3 t4 t5 t6)
    let r = post(&app, "/api/generate", &generate_body(json!("t0 t1 t2"))).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["done"], true);
    assert_eq!(v["done_reason"], "length");
    assert_eq!(
        v["response"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["t3", "t4", "t5", "t6"]
    );
    assert_eq!(v["model"], MODEL);

    // raw: false は chat template 経由でも 200 で完結する (panic しない)
    let mut b = generate_body(json!("t0 t1 t2"));
    b["raw"] = json!(false);
    let r = post(&app, "/api/generate", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    let v = r.json();
    assert_eq!(v["done"], true);
    assert!(v["response"].as_str().is_some());

    // raw の型違いは 400
    let mut b = generate_body(json!("t0 t1 t2"));
    b["raw"] = json!("true");
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );
}

#[tokio::test]
async fn generate_keep_alive_string_and_numeric_forms() {
    let app = test_app();
    let base = post(&app, "/api/generate", &generate_body(json!("t0 t1 t2"))).await;
    let base_resp = base.json()["response"].clone();

    let cases = [
        json!("5m"),
        json!("0"),
        json!("-1m"),
        json!(0),
        json!(-1),
        json!(300),
        Value::Null,
        json!({"minutes": 5}),
    ];
    for ka in cases {
        let mut b = generate_body(json!("t0 t1 t2"));
        b["keep_alive"] = ka.clone();
        let r = post(&app, "/api/generate", &b).await;
        assert_eq!(r.status, StatusCode::OK, "keep_alive={ka}: {}", r.body);
        assert_eq!(
            r.json()["response"],
            base_resp,
            "keep_alive={ka} が生成結果を変えた"
        );
    }
}

#[tokio::test]
async fn generate_options_edge_values() {
    let app = test_app();

    // num_predict: 正値はそのまま上限
    let mut b = generate_body(json!("t0 t1 t2"));
    b["options"] = json!({"num_predict": 2, "temperature": 0.0});
    let r = post(&app, "/api/generate", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert_eq!(
        r.json()["response"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .collect::<Vec<_>>(),
        ["t3", "t4"]
    );

    // num_predict 0 / 負値は「未指定」= 既定 (EOS まで t3..t11)
    for np in [json!(0), json!(-1), json!(-2)] {
        let mut b = generate_body(json!("t0 t1 t2"));
        b["options"] = json!({"num_predict": np.clone(), "temperature": 0.0});
        let r = post(&app, "/api/generate", &b).await;
        assert_eq!(r.status, StatusCode::OK, "num_predict={np}: {}", r.body);
        let v = r.json();
        assert_eq!(v["done_reason"], "stop", "num_predict={np}: {v}");
        assert_eq!(
            v["response"].as_str().unwrap().split_whitespace().count(),
            9,
            "v = {v}"
        );
    }

    // temperature / top_p の非有限は 400
    let mut b = generate_body(json!("t0 t1 t2"));
    b["options"] = json!({"temperature": 1e40});
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    let mut b = generate_body(json!("t0 t1 t2"));
    b["options"] = json!({"top_p": 1e40});
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    // options: null は未指定として通る
    let mut b = generate_body(json!("t0 t1 t2"));
    b["options"] = Value::Null;
    let r = post(&app, "/api/generate", &b).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);

    // stop の文字列 / 配列は同じ結果
    for stop in [json!("t5"), json!(["t5"])] {
        let mut b = generate_body(json!("t0 t1 t2"));
        b["options"] = json!({"num_predict": 4, "temperature": 0.0, "stop": stop.clone()});
        let r = post(&app, "/api/generate", &b).await;
        assert_eq!(r.status, StatusCode::OK, "stop={stop}: {}", r.body);
        let v = r.json();
        assert_eq!(
            v["response"]
                .as_str()
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>(),
            ["t3", "t4"],
            "stop={stop}: {v}"
        );
        assert_eq!(v["done_reason"], "stop");
    }

    // stop 配列の非文字列要素は 400
    let mut b = generate_body(json!("t0 t1 t2"));
    b["options"] = json!({"stop": ["t5", 7]});
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );
}

#[tokio::test]
async fn generate_missing_or_empty_prompt_and_model() {
    let app = test_app();

    // prompt 欠落 / 空文字 / 非文字列 -> 400
    let mut b = json!({"model": MODEL, "stream": false});
    b["prompt"] = Value::Null;
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    let mut b = generate_body(json!(""));
    b["prompt"] = json!("");
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    let mut b = generate_body(json!(123));
    b["prompt"] = json!(123);
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    // model 欠落 / 空文字は既定モデルとして 200 (null は型違いで 400)
    let mut b = generate_body(json!("t0 t1 t2"));
    b.as_object_mut().unwrap().remove("model");
    let r = post(&app, "/api/generate", &b).await;
    assert_eq!(r.status, StatusCode::OK, "model 欠落: {}", r.body);

    let mut b = generate_body(json!("t0 t1 t2"));
    b["model"] = json!("");
    let r = post(&app, "/api/generate", &b).await;
    assert_eq!(r.status, StatusCode::OK, "model=\"\": {}", r.body);

    let mut b = generate_body(json!("t0 t1 t2"));
    b["model"] = Value::Null;
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    // 未知モデルは 404
    let mut b = generate_body(json!("t0 t1 t2"));
    b["model"] = json!("no-such-model");
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::NOT_FOUND,
    );
}

#[tokio::test]
async fn generate_stream_false_and_true_agree() {
    let app = test_app();

    let mut non_stream = generate_body(json!("t0 t1 t2"));
    non_stream["stream"] = json!(false);
    let ns = post(&app, "/api/generate", &non_stream).await;
    assert_eq!(ns.status, StatusCode::OK, "body = {}", ns.body);
    assert!(
        ns.content_type.starts_with("application/json"),
        "content-type = {}",
        ns.content_type
    );
    let ns_v = ns.json();
    assert_eq!(ns_v["done"], true);
    assert_eq!(ns_v["done_reason"], "length");
    let ns_text = ns_v["response"].as_str().unwrap().to_string();

    let mut stream = generate_body(json!("t0 t1 t2"));
    stream["stream"] = json!(true);
    let st = post(&app, "/api/generate", &stream).await;
    assert_eq!(st.status, StatusCode::OK, "body = {}", st.body);
    assert!(
        st.content_type.starts_with("application/x-ndjson"),
        "content-type = {}",
        st.content_type
    );
    let lines = ndjson_strict(&st.body);
    assert!(!lines.is_empty(), "NDJSON 行が無い");
    assert_eq!(
        lines.last().unwrap()["done"],
        true,
        "最終行が done でない: {lines:?}"
    );
    for l in &lines[..lines.len() - 1] {
        assert_eq!(l["done"], false, "途中行が done: {l}");
    }
    assert_eq!(
        ndjson_text(&lines),
        ns_text,
        "stream と non-stream の本文が違う"
    );
    assert_eq!(lines.last().unwrap()["done_reason"], "length");
}

#[tokio::test]
async fn generate_malformed_payloads_return_clean_4xx() {
    let app = test_app();
    for body in ["{", "not json", "[]", "\"str\"", "{\"prompt\": }"] {
        let r = post_raw(&app, "/api/generate", body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body={body:?}: {}",
            r.body
        );
        let v = r.json();
        assert!(v["error"].is_string(), "body={body:?}: {v}");
        assert_no_leak(&r.body);
    }

    // options が配列 / stream が文字列 / num_predict が小数 -> 400
    for (key, val) in [
        ("options", json!([])),
        ("stream", json!("yes")),
        ("options", json!({"num_predict": 2.5})),
    ] {
        let mut b = generate_body(json!("t0 t1 t2"));
        b[key] = val.clone();
        assert_ollama_error(
            &post(&app, "/api/generate", &b).await,
            StatusCode::BAD_REQUEST,
        );
    }

    // suffix / template の型違いは 400 (task 3201)
    let mut b = generate_body(json!("t0 t1 t2"));
    b["suffix"] = json!(1);
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );

    let mut b = generate_body(json!("t0 t1 t2"));
    b["template"] = json!([]);
    assert_ollama_error(
        &post(&app, "/api/generate", &b).await,
        StatusCode::BAD_REQUEST,
    );
}
