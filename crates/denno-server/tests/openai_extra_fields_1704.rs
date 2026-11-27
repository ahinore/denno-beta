//! task 1704: OpenAI `/v1/chat/completions` / `/v1/completions` の
//! 任意フィールド (`user` / `presence_penalty` / `frequency_penalty` /
//! `logit_bias` / `logprobs` / `top_logprobs` / `parallel_tool_calls` /
//! 未知の将来フィールド) の受理境界テスト。
//!
//! `src/openai.rs` の DTO は `deny_unknown_fields` を使わないため、
//! 宣言していないフィールドは **型を問わず** 受理して無視する。ここでは
//! その挙動をストリーム / 非ストリームの両経路で固定する:
//!
//! - `user`: 文字列・空文字・長大文字列・`null`・非文字列 (数値/object/配列) を
//!   受理し、本文・usage・logprobs は未指定時と同一
//! - `presence_penalty` / `frequency_penalty`: 範囲内 (-2.0..=2.0) も範囲外
//!   (5.0 / -3.0) も受理する。サーバーは `GenParams` に `None` を渡すので
//!   出力は変わらない (未実装であることをテストで明示する)
//! - `logit_bias`: 空 / 語彙内 / 語彙外 / 巨大マップ / 型違いを受理して無視
//! - `parallel_tool_calls`: `tools` の有無に関わらず受理して無視
//!   (`false` でも tool 組立は無効化されない)
//! - `logprobs` / `top_logprobs`: 追加フィールドと併用しても従来どおり動き、
//!   不正値は追加フィールドの有無に関係なく `error.param` 付き 400
//! - 未知の将来フィールド: トップレベル / ネスト / 配列 / `null` を受理し、
//!   応答へ漏れない (応答キー集合が従来と同一)
//! - `/v1/completions`: 同じ任意フィールドを受理して無視し、`logprobs` も
//!   未対応のまま (`choices[].logprobs = null`、SSE は logprobs chunk 無し)
//!
//! ダミーモデルは greedy で `t5 t6 t7 t8 t9 t10 t11` を生成する
//! (語彙 16、EOS = 12)。temperature 0 なので全リクエストで同じ列になる。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const CMPL: &str = "/v1/completions";

/// greedy 時の全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";
/// `/v1/completions` は chat template を通さないので 1 トークンずれる。
const GREEDY_CMPL: &str = "t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11";

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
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

async fn post(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

fn chat_body(extra: Value) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": 32,
    });
    merge(&mut b, extra);
    b
}

fn cmpl_body(extra: Value) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "prompt": "t0",
        "temperature": 0.0,
        "max_tokens": 32,
    });
    merge(&mut b, extra);
    b
}

fn merge(base: &mut Value, extra: Value) {
    for (k, v) in extra.as_object().expect("extra が object でない") {
        base[k] = v.clone();
    }
}

fn chat_text(v: &Value) -> &str {
    v["choices"][0]["message"]["content"].as_str().unwrap_or("")
}

fn cmpl_text(v: &Value) -> &str {
    v["choices"][0]["text"].as_str().unwrap_or("")
}

fn finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"].as_str().unwrap_or("")
}

/// SSE 本文から `data: ...` 行の JSON を取り出す (`[DONE]` は除外)。
fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

async fn post_sse(app: &Router, uri: &str, body: Value) -> Vec<Value> {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get("content-type").and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    sse_chunks(&String::from_utf8(bytes.to_vec()).unwrap())
}

/// `choices[0].delta.content` を連結する (chat / completions の chunk 共通)。
fn sse_text(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| {
            let ch = c["choices"].get(0)?;
            ch["delta"]["content"]
                .as_str()
                .or_else(|| ch["text"].as_str())
        })
        .collect()
}

fn sse_finish(chunks: &[Value]) -> String {
    chunks
        .iter()
        .find_map(|c| c["choices"][0]["finish_reason"].as_str())
        .unwrap_or("")
        .to_string()
}

fn assert_invalid(status: StatusCode, v: &Value, param: Option<&str>) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["param"].as_str(), param, "body = {v}");
}

/// 非ストリーム応答のうち、任意フィールドで変わってはいけない部分。
fn stable_parts(v: &Value) -> Value {
    json!({
        "text": chat_text(v),
        "finish": finish(v),
        "usage": v["usage"],
        "logprobs": v["choices"][0]["logprobs"],
    })
}

// ---------------------------------------------------------------------------
// user
// ---------------------------------------------------------------------------

#[tokio::test]
async fn user_is_accepted_and_does_not_change_output() {
    let app = app();
    let (s0, base) = post(&app, CHAT, chat_body(json!({}))).await;
    assert_eq!(s0, StatusCode::OK);
    assert_eq!(chat_text(&base), GREEDY);

    let long = "u".repeat(1024);
    let variants = [
        json!("end-user-42"),
        json!(""),
        json!(long),
        Value::Null,
        json!(42),
        json!({"id": "x"}),
        json!(["a", "b"]),
        json!(true),
    ];
    for user in variants {
        let (s, v) = post(&app, CHAT, chat_body(json!({"user": user}))).await;
        assert_eq!(s, StatusCode::OK, "user = {user}: {v}");
        assert_eq!(stable_parts(&v), stable_parts(&base), "user = {user}");
    }
}

#[tokio::test]
async fn user_is_accepted_on_stream_route() {
    let app = app();
    let base = post_sse(&app, CHAT, chat_body(json!({"stream": true}))).await;
    let with_user = post_sse(
        &app,
        CHAT,
        chat_body(json!({"stream": true, "user": "end-user-42"})),
    )
    .await;
    assert_eq!(sse_text(&with_user), sse_text(&base));
    assert_eq!(sse_text(&with_user), GREEDY);
    assert_eq!(sse_finish(&with_user), "stop");
    assert_eq!(sse_finish(&with_user), sse_finish(&base));
    // 先頭 chunk の role も従来どおり
    assert_eq!(with_user[0]["choices"][0]["delta"]["role"], "assistant");
}

// ---------------------------------------------------------------------------
// presence_penalty / frequency_penalty
// ---------------------------------------------------------------------------

#[tokio::test]
async fn penalties_are_accepted_but_not_applied() {
    let app = app();
    let (s0, base) = post(&app, CHAT, chat_body(json!({}))).await;
    assert_eq!(s0, StatusCode::OK);

    // 仕様上の範囲 (-2.0..=2.0) と範囲外の両方を受ける。値は GenParams へ
    // 渡らない (src は None 固定) ので出力は変わらない。
    let values = [
        json!(-2.0),
        json!(0.0),
        json!(2.0),
        json!(5.0),
        json!(-3.0),
        json!(0),
        json!("high"),
        json!(null),
        json!(true),
    ];
    for p in values {
        for field in ["presence_penalty", "frequency_penalty"] {
            let mut extra = json!({});
            extra[field] = p.clone();
            let (s, v) = post(&app, CHAT, chat_body(extra)).await;
            assert_eq!(s, StatusCode::OK, "{field} = {p}: {v}");
            assert_eq!(stable_parts(&v), stable_parts(&base), "{field} = {p}");
        }
    }
}

#[tokio::test]
async fn penalties_are_accepted_on_stream_route_and_do_not_alter_chunks() {
    let app = app();
    let base = post_sse(&app, CHAT, chat_body(json!({"stream": true}))).await;
    let with_pen = post_sse(
        &app,
        CHAT,
        chat_body(json!({
            "stream": true,
            "presence_penalty": 2.0,
            "frequency_penalty": -2.0,
        })),
    )
    .await;
    assert_eq!(sse_text(&with_pen), sse_text(&base));
    assert_eq!(sse_text(&with_pen), GREEDY);
    assert_eq!(sse_finish(&with_pen), "stop");
}

#[tokio::test]
async fn penalties_do_not_bypass_known_parameter_validation() {
    let app = app();
    // 未知フィールドは素通しでも、既知パラメータの検証は従来どおり走る。
    let (s, v) = post(
        &app,
        CHAT,
        chat_body(json!({"presence_penalty": 99.0, "temperature": 3.0})),
    )
    .await;
    assert_invalid(s, &v, Some("temperature"));

    let (s, v) = post(
        &app,
        CMPL,
        cmpl_body(json!({"frequency_penalty": -99.0, "top_p": 0.0})),
    )
    .await;
    assert_invalid(s, &v, Some("top_p"));
}

// ---------------------------------------------------------------------------
// logit_bias
// ---------------------------------------------------------------------------

#[tokio::test]
async fn logit_bias_is_accepted_and_ignored() {
    let app = app();
    let (s0, base) = post(&app, CHAT, chat_body(json!({}))).await;
    assert_eq!(s0, StatusCode::OK);

    let mut big = serde_json::Map::new();
    for i in 0..100 {
        big.insert(format!("{i}"), json!(100.0));
    }
    let variants = [
        json!({}),
        json!({"5": 100}),
        json!({"0": -100}),
        json!({"16": 5, "999999": -5}),
        Value::Object(big),
        json!({"token": 1}),
        json!("nope"),
        json!([1, 2]),
        Value::Null,
    ];
    for bias in variants {
        let (s, v) = post(&app, CHAT, chat_body(json!({"logit_bias": bias}))).await;
        assert_eq!(s, StatusCode::OK, "logit_bias = {bias}: {v}");
        assert_eq!(stable_parts(&v), stable_parts(&base), "logit_bias = {bias}");
    }
}

#[tokio::test]
async fn logit_bias_is_accepted_on_stream_route() {
    let app = app();
    let base = post_sse(&app, CHAT, chat_body(json!({"stream": true}))).await;
    let with_bias = post_sse(
        &app,
        CHAT,
        chat_body(json!({"stream": true, "logit_bias": {"5": 100}})),
    )
    .await;
    assert_eq!(sse_text(&with_bias), sse_text(&base));
    assert_eq!(sse_text(&with_bias), GREEDY);
}

// ---------------------------------------------------------------------------
// parallel_tool_calls
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parallel_tool_calls_is_accepted_and_ignored_without_tools() {
    let app = app();
    let (s0, base) = post(&app, CHAT, chat_body(json!({}))).await;
    assert_eq!(s0, StatusCode::OK);
    for flag in [json!(true), json!(false), json!(1), Value::Null] {
        let (s, v) = post(&app, CHAT, chat_body(json!({"parallel_tool_calls": flag}))).await;
        assert_eq!(s, StatusCode::OK, "parallel_tool_calls = {flag}: {v}");
        assert_eq!(stable_parts(&v), stable_parts(&base), "flag = {flag}");
    }
}

#[tokio::test]
async fn parallel_tool_calls_false_does_not_disable_tool_assembly() {
    let app = app();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "look up a value",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }]);

    // tools 有効時は本文から <tool_call> を探す経路に入る。ダミーモデルは
    // タグを出さないので本文は素のまま。parallel_tool_calls=false でも
    // この経路は変わらない (現状は受理して無視する)。
    let (s0, base) = post(&app, CHAT, chat_body(json!({"tools": tools}))).await;
    assert_eq!(s0, StatusCode::OK);
    assert_eq!(chat_text(&base), GREEDY);

    for flag in [json!(false), json!(true)] {
        let (s, v) = post(
            &app,
            CHAT,
            chat_body(json!({"tools": tools, "parallel_tool_calls": flag})),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "flag = {flag}: {v}");
        assert_eq!(stable_parts(&v), stable_parts(&base), "flag = {flag}");
    }

    // SSE も同じ (tool 組立は parallel_tool_calls を見ない)
    let s_base = post_sse(&app, CHAT, chat_body(json!({"stream": true, "tools": tools}))).await;
    let s_false = post_sse(
        &app,
        CHAT,
        chat_body(json!({"stream": true, "tools": tools, "parallel_tool_calls": false})),
    )
    .await;
    assert_eq!(sse_text(&s_false), sse_text(&s_base));
    assert_eq!(sse_text(&s_false), GREEDY);
    assert_eq!(sse_finish(&s_false), "stop");
}

// ---------------------------------------------------------------------------
// logprobs / top_logprobs + 追加フィールド
// ---------------------------------------------------------------------------

/// 追加フィールドを全部載せた「ノイズ」リクエスト。
fn extra_noise() -> Value {
    json!({
        "user": "end-user-42",
        "presence_penalty": 2.0,
        "frequency_penalty": -2.0,
        "logit_bias": {"5": 100, "0": -100},
        "parallel_tool_calls": false,
    })
}

#[tokio::test]
async fn logprobs_match_with_and_without_extra_fields() {
    let app = app();
    let (s0, base) = post(
        &app,
        CHAT,
        chat_body(json!({"logprobs": true, "top_logprobs": 3})),
    )
    .await;
    assert_eq!(s0, StatusCode::OK);
    let lp = &base["choices"][0]["logprobs"];
    assert!(lp.is_object(), "logprobs が object でない: {base}");
    assert_eq!(lp["content"].as_array().map(|a| a.len()), Some(7));
    for e in lp["content"].as_array().unwrap() {
        assert_eq!(e["top_logprobs"].as_array().map(|a| a.len()), Some(3));
    }

    let mut extra = extra_noise();
    extra["logprobs"] = json!(true);
    extra["top_logprobs"] = json!(3);
    let (s, v) = post(&app, CHAT, chat_body(extra)).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["logprobs"], base["choices"][0]["logprobs"]);
    assert_eq!(chat_text(&v), GREEDY);
}

#[tokio::test]
async fn stream_logprobs_match_with_and_without_extra_fields() {
    let app = app();
    let base = post_sse(
        &app,
        CHAT,
        chat_body(json!({"stream": true, "logprobs": true, "top_logprobs": 2})),
    )
    .await;
    let base_lp: Vec<Value> = base
        .iter()
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .map(|c| c["choices"][0]["logprobs"]["content"][0].clone())
        .collect();
    assert_eq!(base_lp.len(), 7, "logprobs chunk 数 != 生成トークン数");

    let mut extra = extra_noise();
    extra["stream"] = json!(true);
    extra["logprobs"] = json!(true);
    extra["top_logprobs"] = json!(2);
    let chunks = post_sse(&app, CHAT, chat_body(extra)).await;
    let lp: Vec<Value> = chunks
        .iter()
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .map(|c| c["choices"][0]["logprobs"]["content"][0].clone())
        .collect();
    assert_eq!(lp, base_lp, "追加フィールドで logprobs が変わる");
    assert_eq!(sse_text(&chunks), GREEDY);
    // logprobs chunk の delta は空のまま
    for c in chunks.iter().filter(|c| c["choices"][0]["logprobs"].is_object()) {
        assert_eq!(c["choices"][0]["delta"], json!({}), "delta が空でない: {c}");
    }
}

#[tokio::test]
async fn invalid_logprobs_still_rejected_with_extra_fields_present() {
    let app = app();

    let mut extra = extra_noise();
    extra["logprobs"] = json!(true);
    extra["top_logprobs"] = json!(21);
    let (s, v) = post(&app, CHAT, chat_body(extra)).await;
    assert_invalid(s, &v, Some("top_logprobs"));

    let mut extra = extra_noise();
    extra["top_logprobs"] = json!(2);
    let (s, v) = post(&app, CHAT, chat_body(extra)).await;
    assert_invalid(s, &v, Some("top_logprobs"));

    let mut extra = extra_noise();
    extra["logprobs"] = json!("true");
    let (s, v) = post(&app, CHAT, chat_body(extra)).await;
    assert_invalid(s, &v, Some("logprobs"));

    // stream 指定でも検証は生成前に走り、JSON の 400 (SSE を開かない)。
    let mut extra = extra_noise();
    extra["stream"] = json!(true);
    extra["logprobs"] = json!(true);
    extra["top_logprobs"] = json!(-1);
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from(chat_body(extra).to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        resp.headers().get("content-type").and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(!text.contains("data:"), "400 が SSE 形式になっている: {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_invalid(StatusCode::BAD_REQUEST, &v, Some("top_logprobs"));
}

// ---------------------------------------------------------------------------
// 未知の将来フィールド
// ---------------------------------------------------------------------------

fn future_fields() -> Value {
    json!({
        "reasoning_effort": "high",
        "store": true,
        "metadata": {"trace": "abc", "nested": {"deep": [1, 2, {"x": null}]}},
        "modalities": ["text"],
        "audio": {"format": "wav", "voice": "alloy"},
        "web_search_options": {"search_context_size": "low"},
        "future_field_v99": {"anything": [null, 1.5, "s", false]},
        "prompt_cache_key": "abc123",
        "service_tier": "auto",
    })
}

#[tokio::test]
async fn unknown_future_fields_are_ignored_non_stream() {
    let app = app();
    let (s0, base) = post(&app, CHAT, chat_body(json!({}))).await;
    assert_eq!(s0, StatusCode::OK);

    let (s, v) = post(&app, CHAT, chat_body(future_fields())).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(stable_parts(&v), stable_parts(&base));

    // 応答キー集合は従来と同一 (未知フィールドが漏れない)。
    let mut keys: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
    keys.sort();
    assert_eq!(
        keys,
        vec![
            "choices",
            "created",
            "id",
            "model",
            "object",
            "system_fingerprint",
            "usage"
        ]
    );
    let serialized = v.to_string();
    for needle in ["reasoning_effort", "future_field_v99", "prompt_cache_key", "service_tier"] {
        assert!(
            !serialized.contains(needle),
            "未知フィールド {needle} が応答へ漏れている: {serialized}"
        );
    }
}

#[tokio::test]
async fn unknown_future_fields_are_ignored_stream() {
    let app = app();
    let base = post_sse(&app, CHAT, chat_body(json!({"stream": true}))).await;

    let mut extra = future_fields();
    extra["stream"] = json!(true);
    let chunks = post_sse(&app, CHAT, chat_body(extra)).await;
    assert_eq!(sse_text(&chunks), sse_text(&base));
    assert_eq!(sse_text(&chunks), GREEDY);
    assert_eq!(sse_finish(&chunks), sse_finish(&base));
    assert_eq!(chunks.len(), base.len(), "chunk 数が変わる");
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk", "object: {c}");
    }
}

#[tokio::test]
async fn unknown_fields_do_not_override_known_ones() {
    let app = app();
    // 未知フィールドが混ざっても、既知フィールドの値だけが効く
    // (max_tokens は付けず max_completion_tokens を単独で使う)。
    let body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_completion_tokens": 3,
    });
    let (s, v) = post(&app, CHAT, body).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(chat_text(&v), "t5 t6 t7");
    assert_eq!(finish(&v), "length");
}

// ---------------------------------------------------------------------------
// /v1/completions: 同じ任意フィールド
// ---------------------------------------------------------------------------

#[tokio::test]
async fn completions_accepts_extra_fields_and_ignores_them() {
    let app = app();
    let (s0, base) = post(&app, CMPL, cmpl_body(json!({}))).await;
    assert_eq!(s0, StatusCode::OK);
    assert_eq!(cmpl_text(&base), GREEDY_CMPL);

    let mut extra = future_fields();
    for (k, v) in extra_noise().as_object().unwrap() {
        extra[k] = v.clone();
    }
    let (s, v) = post(&app, CMPL, cmpl_body(extra)).await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(cmpl_text(&v), cmpl_text(&base));
    assert_eq!(finish(&v), finish(&base));
    assert_eq!(v["usage"], base["usage"]);
}

#[tokio::test]
async fn completions_logprobs_is_unimplemented_and_ignored() {
    let app = app();
    // `/v1/completions` の DTO に logprobs は無い → 未知フィールドとして無視され、
    // 応答の choices[].logprobs は常に null。
    let (s, v) = post(
        &app,
        CMPL,
        cmpl_body(json!({"logprobs": true, "top_logprobs": 5})),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body = {v}");
    assert_eq!(v["choices"][0]["logprobs"], Value::Null);
    assert_eq!(cmpl_text(&v), GREEDY_CMPL);

    // SSE でも logprobs chunk は流れない (全 chunk で null)。
    let chunks = post_sse(
        &app,
        CMPL,
        cmpl_body(json!({"stream": true, "logprobs": true, "top_logprobs": 5})),
    )
    .await;
    for c in &chunks {
        if let Some(ch) = c["choices"].get(0) {
            assert_eq!(ch["logprobs"], Value::Null, "logprobs chunk が出ている: {c}");
        }
    }
    assert_eq!(sse_text(&chunks), GREEDY_CMPL);
}

#[tokio::test]
async fn completions_stream_accepts_extra_fields() {
    let app = app();
    let base = post_sse(&app, CMPL, cmpl_body(json!({"stream": true}))).await;

    let mut extra = extra_noise();
    extra["stream"] = json!(true);
    let chunks = post_sse(&app, CMPL, cmpl_body(extra)).await;
    assert_eq!(sse_text(&chunks), sse_text(&base));
    assert_eq!(sse_text(&chunks), GREEDY_CMPL);
    assert_eq!(sse_finish(&chunks), sse_finish(&base));
    for c in &chunks {
        assert_eq!(c["object"], "text_completion", "object: {c}");
    }
}
