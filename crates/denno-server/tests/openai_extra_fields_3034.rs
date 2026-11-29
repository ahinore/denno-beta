//! task 3034: OpenAI `/v1/chat/completions` の `n` / `logprobs` /
//! `top_logprobs` / `user` / `logit_bias` / 未知フィールドの境界監査。
//!
//! 既存テストとの役割分担:
//! - `openai_params_966.rs` / `openai_params_edge_1534.rs` /
//!   `openai_params_bounds_2259.rs`: `n` の受理値と範囲 (1 のみ)
//! - `openai_logprobs.rs` / `openai_logprobs_981.rs` /
//!   `openai_logprobs_audit_2396.rs`: logprobs の内容・丸め
//! - `openai_extra_fields_1704.rs`: `user` / `logit_bias` の受理と無視
//!
//! ここでは「組み合わせ」と「順序・封筒・非漏洩」を固定する:
//!
//! - `n > 1` は stream 指定でも SSE に化けず、`error.param = "n"` の 400。
//!   他の不正パラメータと同居しても `n` が最初に報告される (検証順序固定)。
//! - `n = 1` / 未指定 / `null` は本文・usage・logprobs が同一。SSE の chunk は
//!   `index: 0` のみで、`n` の指定で chunk 列が変わらない。
//! - `n` の型違い (文字列 / 真偽値 / 小数 / object / 配列) は body パース段階の
//!   400 (`param = null`)。既存 2259 の固定を再確認し、5xx にならないことを足す。
//! - `logprobs` / `top_logprobs` は `n = 1` と併用でき、`content[]` の件数は
//!   `usage.completion_tokens` と一致する。`logprobs: false` / 未指定 / `null` は
//!   `choices[].logprobs = null`。`top_logprobs` 単独は 400。
//! - `user` / `logit_bias` は型を問わず受理して無視し、出力・usage・logprobs を
//!   変えない。`user` の値は応答本文にもエラー本文にも現れない。
//! - 未知フィールド (トップレベル / `messages[]` 内 / 大文字小文字違い) は
//!   受理して無視し、応答のキー集合を変えない。
//! - どの組み合わせでも 500 にならない (panic / unwrap 無しの確認)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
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

async fn post_raw(app: &Router, raw: &str) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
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

async fn post(app: &Router, body: &Value) -> Reply {
    post_raw(app, &body.to_string()).await
}

/// `extra` を base へ上書きマージする。
fn chat_body(extra: Value) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "temperature": 0.0,
        "max_tokens": 32,
    });
    if let (Some(dst), Some(src)) = (b.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    b
}

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn sse_text(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// 成功応答のうち、追加フィールドで変わってはいけない部分。
fn stable_parts(v: &Value) -> Value {
    json!({
        "text": v["choices"][0]["message"]["content"],
        "finish": v["choices"][0]["finish_reason"],
        "logprobs": v["choices"][0]["logprobs"],
        "usage": v["usage"],
    })
}

/// `{error: {message, type, param, code}}` だけの封筒を検証する。
fn assert_error_envelope(reply: &Reply, want_param: Option<&str>) -> Value {
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "body = {}", reply.body);
    assert!(
        reply.content_type.starts_with("application/json"),
        "エラーが JSON でない: content-type = {}, body = {}",
        reply.content_type,
        reply.body
    );
    assert!(!reply.is_sse(), "エラーが SSE に化けた: {}", reply.body);
    let v = reply.json();
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("エラー本文が object でない: {}", reply.body));
    assert_eq!(obj.len(), 1, "トップレベルに余計なキー: {}", reply.body);
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {}", reply.body));
    let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["code", "message", "param", "type"], "body = {}", reply.body);
    assert_eq!(err["type"], "invalid_request_error", "body = {}", reply.body);
    assert_eq!(err["code"], Value::Null, "body = {}", reply.body);
    assert_eq!(
        err["param"].as_str(),
        want_param,
        "param が違う: body = {}",
        reply.body
    );
    assert!(
        err["message"].as_str().map(|m| !m.is_empty()).unwrap_or(false),
        "message が空: {}",
        reply.body
    );
    v
}

// ---------------------------------------------------------------------------
// n > 1
// ---------------------------------------------------------------------------

#[tokio::test]
async fn n_greater_than_one_is_json_400_even_with_stream() {
    let app = app();
    for n in [json!(0), json!(2), json!(3), json!(-1), json!(100)] {
        for stream in [false, true] {
            let mut body = chat_body(json!({"n": n}));
            if stream {
                body["stream"] = json!(true);
                body["stream_options"] = json!({"include_usage": true});
            }
            let reply = post(&app, &body).await;
            let v = assert_error_envelope(&reply, Some("n"));
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("only n=1"), "n={n}: message = {msg}");
            assert!(msg.contains(&n.to_string()), "n={n}: message = {msg}");
            assert!(
                !reply.body.contains("data:"),
                "n={n} stream={stream}: SSE が混ざった: {}",
                reply.body
            );
        }
    }
}

#[tokio::test]
async fn n_is_validated_before_other_parameters() {
    let app = app();
    // 他の不正パラメータと同居しても、報告される param は常に n (順序固定)。
    let cases = [
        json!({"n": 2, "temperature": 3.0}),
        json!({"n": 2, "top_p": 0.0}),
        json!({"n": 2, "max_tokens": -1}),
        json!({"n": 2, "logprobs": true, "top_logprobs": 21}),
        json!({"n": 2, "top_logprobs": 3}),
        json!({"n": 2, "stream": true, "temperature": 3.0}),
    ];
    for extra in cases {
        let body = chat_body(extra.clone());
        let first = post(&app, &body).await;
        let second = post(&app, &body).await;
        assert_error_envelope(&first, Some("n"));
        // 同一入力の反復で本文が完全一致する (決定的)。
        assert_eq!(first.body, second.body, "extra = {extra}: 応答が非決定的");
    }
}

#[tokio::test]
async fn n_one_absent_and_null_are_equivalent() {
    let app = app();
    let base = post(&app, &chat_body(json!({}))).await;
    assert_eq!(base.status, StatusCode::OK, "body = {}", base.body);
    let base_v = base.json();
    let base_stable = stable_parts(&base_v);
    let base_text = base_v["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(base_text.split_whitespace().count(), 7, "text = {base_text:?}");
    // usage は終端 EOS も 1 トークンとして数える (engine の output_tokens =
    // generated.len())。本文は EOS を含まないので 7 語 + EOS = 8。
    assert_eq!(base_v["usage"]["completion_tokens"], 8);
    assert_eq!(base_v["choices"].as_array().map(|a| a.len()), Some(1));

    for n in [json!(1), Value::Null] {
        let reply = post(&app, &chat_body(json!({"n": n}))).await;
        assert_eq!(reply.status, StatusCode::OK, "n={n}: {}", reply.body);
        assert_eq!(stable_parts(&reply.json()), base_stable, "n={n} で出力が変わった");
    }

    // logprobs と併用しても n=1 は同じ logprobs を返す。
    let lp_base = post(&app, &chat_body(json!({"logprobs": true, "top_logprobs": 3}))).await;
    let lp_n1 = post(
        &app,
        &chat_body(json!({"n": 1, "logprobs": true, "top_logprobs": 3})),
    )
    .await;
    assert_eq!(lp_base.status, StatusCode::OK, "{}", lp_base.body);
    assert_eq!(lp_n1.status, StatusCode::OK, "{}", lp_n1.body);
    assert_eq!(
        lp_n1.json()["choices"][0]["logprobs"],
        lp_base.json()["choices"][0]["logprobs"]
    );
}

#[tokio::test]
async fn n_one_stream_has_only_choice_index_zero() {
    let app = app();
    let base = post(&app, &chat_body(json!({"stream": true}))).await;
    let with_n = post(&app, &chat_body(json!({"n": 1, "stream": true}))).await;
    for reply in [&base, &with_n] {
        assert_eq!(reply.status, StatusCode::OK, "body = {}", reply.body);
        assert!(
            reply.content_type.starts_with("text/event-stream"),
            "content-type = {}",
            reply.content_type
        );
        let chunks = sse_chunks(&reply.body);
        assert!(!chunks.is_empty());
        for c in &chunks {
            assert_eq!(c["object"], "chat.completion.chunk");
            for ch in c["choices"].as_array().unwrap() {
                assert_eq!(ch["index"], 0, "index 0 以外の choice: {c}");
            }
        }
        assert_eq!(reply.body.matches("data: [DONE]").count(), 1);
    }
    assert_eq!(sse_text(&sse_chunks(&base.body)), sse_text(&sse_chunks(&with_n.body)));
    assert_eq!(sse_text(&sse_chunks(&with_n.body)), "t5 t6 t7 t8 t9 t10 t11");
}

#[tokio::test]
async fn n_type_errors_are_400_body_parse_without_500() {
    let app = app();
    // 既存 2259 と同じく body パース段階 (param = null)。ここでは 5xx に
    // ならないことと封筒の形を固定する。
    let cases = [
        json!("2"),
        json!(true),
        json!(1.5),
        json!(1.0),
        json!({"value": 2}),
        json!([2]),
    ];
    for n in cases {
        let reply = post(&app, &chat_body(json!({"n": n}))).await;
        let v = assert_error_envelope(&reply, None);
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "n={n}: {}",
            reply.body
        );
        assert!(!reply.body.contains("n: only"), "n={n} は値検証まで到達した: {}", reply.body);
    }
}

// ---------------------------------------------------------------------------
// logprobs / top_logprobs
// ---------------------------------------------------------------------------

/// `choices[0].logprobs` の形を検証し、content[] のトークン (bytes 由来) を返す。
fn check_logprob_shape(v: &Value, top_n: usize) -> Vec<String> {
    let lp = &v["choices"][0]["logprobs"];
    let content = lp["content"].as_array().expect("content が配列でない");
    assert_eq!(lp["refusal"], Value::Null);
    let mut tokens = Vec::new();
    for e in content {
        let mut keys: Vec<&str> = e.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["bytes", "logprob", "token", "top_logprobs"], "entry = {e}");
        assert!(e["logprob"].as_f64().unwrap().is_finite(), "entry = {e}");
        let bytes: Vec<u8> = e["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_u64().unwrap() as u8)
            .collect();
        let decoded = String::from_utf8(bytes).expect("bytes が UTF-8 でない");
        assert_eq!(e["token"], decoded, "token と bytes が不一致: {e}");
        let top = e["top_logprobs"].as_array().expect("top_logprobs が配列でない");
        assert_eq!(top.len(), top_n, "top_logprobs の件数: {e}");
        let mut prev = f64::INFINITY;
        for t in top {
            let l = t["logprob"].as_f64().unwrap();
            assert!(l.is_finite(), "top entry = {t}");
            assert!(l <= prev + 1e-9, "降順でない: {top:?}");
            prev = l;
        }
        assert_eq!(top[0]["token"], e["token"], "greedy の先頭が選択トークンでない: {e}");
        tokens.push(decoded);
    }
    tokens
}

#[tokio::test]
async fn logprobs_content_covers_emitted_tokens_and_has_fixed_shape() {
    let app = app();
    // EOS で止まる場合 (max_tokens に余裕): usage は終端 EOS を含むが、
    // content[] はサンプル済みの本文トークンだけ (EOS を含まない)。
    let eos_stop = post(&app, &chat_body(json!({"logprobs": true, "top_logprobs": 3}))).await;
    assert_eq!(eos_stop.status, StatusCode::OK, "body = {}", eos_stop.body);
    let v = eos_stop.json();
    let tokens = check_logprob_shape(&v, 3);
    let completion = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(tokens.len() as u64 + 1, completion, "EOS 分だけ usage が多い");
    let text = v["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(tokens.join(" "), text, "logprobs のトークン列が本文と一致しない");

    // max_tokens で切れる場合: EOS を生成しないので content 件数 = completion_tokens。
    let len_stop = post(
        &app,
        &chat_body(json!({"logprobs": true, "top_logprobs": 3, "max_tokens": 3})),
    )
    .await;
    assert_eq!(len_stop.status, StatusCode::OK, "body = {}", len_stop.body);
    let v = len_stop.json();
    let tokens = check_logprob_shape(&v, 3);
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert_eq!(tokens.len(), 3);
    assert_eq!(
        v["choices"][0]["finish_reason"], "length",
        "max_tokens で切れていない: {v}"
    );
    assert_eq!(tokens.join(" "), v["choices"][0]["message"]["content"]);
}

#[tokio::test]
async fn logprobs_false_absent_and_null_give_null() {
    let app = app();
    for extra in [
        json!({}),
        json!({"logprobs": false}),
        json!({"logprobs": Value::Null}),
    ] {
        let reply = post(&app, &chat_body(extra.clone())).await;
        assert_eq!(reply.status, StatusCode::OK, "extra={extra}: {}", reply.body);
        assert_eq!(
            reply.json()["choices"][0]["logprobs"],
            Value::Null,
            "extra={extra}"
        );
    }
}

#[tokio::test]
async fn top_logprobs_requires_logprobs_and_stays_in_range() {
    let app = app();
    // 単独指定 / logprobs=false との併用は 400 (param = top_logprobs)。
    for extra in [
        json!({"top_logprobs": 3}),
        json!({"logprobs": false, "top_logprobs": 0}),
        json!({"logprobs": true, "top_logprobs": 21}),
        json!({"logprobs": true, "top_logprobs": -1}),
    ] {
        let reply = post(&app, &chat_body(extra.clone())).await;
        assert_error_envelope(&reply, Some("top_logprobs"));
    }

    // 0 と 20 は受理。件数は語彙長 (ダミーは 16) で頭打ちになる。
    for n in [0, 1, 20] {
        let reply = post(
            &app,
            &chat_body(json!({"logprobs": true, "top_logprobs": n})),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "top_logprobs={n}: {}", reply.body);
        let v = reply.json();
        let want = n.min(16);
        for e in v["choices"][0]["logprobs"]["content"].as_array().unwrap() {
            let len = e["top_logprobs"].as_array().unwrap().len();
            assert_eq!(len, want, "top_logprobs={n} の件数が違う: {e}");
        }
    }
}

#[tokio::test]
async fn logprobs_type_errors_carry_param() {
    let app = app();
    for logprobs in [json!("true"), json!(1), json!([true]), json!({"on": true})] {
        let reply = post(&app, &chat_body(json!({"logprobs": logprobs}))).await;
        assert_error_envelope(&reply, Some("logprobs"));
    }
    for top in [json!("3"), json!(true), json!(3.5), json!([3])] {
        let reply = post(
            &app,
            &chat_body(json!({"logprobs": true, "top_logprobs": top})),
        )
        .await;
        assert_error_envelope(&reply, Some("top_logprobs"));
    }
}

// ---------------------------------------------------------------------------
// user / logit_bias と n の組み合わせ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn user_and_logit_bias_do_not_affect_output_or_n_validation() {
    let app = app();
    let base = post(&app, &chat_body(json!({"logprobs": true, "top_logprobs": 2}))).await;
    assert_eq!(base.status, StatusCode::OK, "{}", base.body);
    let base_v = base.json();

    let noise = json!({
        "user": "end-user-42",
        "logit_bias": {"5": 100, "0": -100},
        "presence_penalty": 1.5,
        "frequency_penalty": -1.5,
        "parallel_tool_calls": false,
    });
    let mut with_noise = noise.clone();
    with_noise["logprobs"] = json!(true);
    with_noise["top_logprobs"] = json!(2);
    let reply = post(&app, &chat_body(with_noise)).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(stable_parts(&reply.json()), stable_parts(&base_v));

    // ノイズがあっても n=2 は param=n で拒否される。
    let mut bad = noise.clone();
    bad["n"] = json!(2);
    let reply = post(&app, &chat_body(bad)).await;
    let v = assert_error_envelope(&reply, Some("n"));
    assert!(v["error"]["message"].as_str().unwrap().contains("only n=1"));
}

#[tokio::test]
async fn user_value_is_never_echoed_in_success_or_error() {
    let app = app();
    let marker = "trace-me-42-do-not-echo";

    let ok = post(&app, &chat_body(json!({"user": marker}))).await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.body);
    assert!(!ok.body.contains(marker), "user が成功応答に漏れた: {}", ok.body);

    let err = post(&app, &chat_body(json!({"user": marker, "n": 2}))).await;
    assert_error_envelope(&err, Some("n"));
    assert!(!err.body.contains(marker), "user がエラー応答に漏れた: {}", err.body);
}

#[tokio::test]
async fn logit_bias_accepts_large_and_odd_maps_without_effect() {
    let app = app();
    let base = post(&app, &chat_body(json!({}))).await;
    assert_eq!(base.status, StatusCode::OK, "{}", base.body);
    let base_stable = stable_parts(&base.json());

    let mut big = serde_json::Map::new();
    for i in 0..1000 {
        big.insert(format!("{i}"), json!(if i % 2 == 0 { 1e308 } else { -1e308 }));
    }
    let variants = [
        Value::Object(big),
        json!({"5": 100.5}),
        json!({"not-a-token": "x"}),
        json!({"": 1}),
        json!({"5": {"nested": [1, 2, 3]}}),
        json!([]),
        json!("bias"),
        json!(0),
        json!(false),
        Value::Null,
    ];
    for bias in variants {
        let reply = post(&app, &chat_body(json!({"logit_bias": bias}))).await;
        assert_eq!(reply.status, StatusCode::OK, "logit_bias={bias}: {}", reply.body);
        assert_eq!(stable_parts(&reply.json()), base_stable, "logit_bias={bias}");
    }
}

// ---------------------------------------------------------------------------
// 未知フィールド
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_fields_are_ignored_and_do_not_change_response_shape() {
    let app = app();
    let base = post(&app, &chat_body(json!({}))).await;
    assert_eq!(base.status, StatusCode::OK, "{}", base.body);
    let base_v = base.json();
    let mut base_keys: Vec<&str> = base_v.as_object().unwrap().keys().map(String::as_str).collect();
    base_keys.sort_unstable();
    assert_eq!(
        base_keys,
        ["choices", "created", "id", "model", "object", "system_fingerprint", "usage"]
    );

    let extra = json!({
        "future_field": {"a": [1, 2, 3]},
        "N": 2,
        "n_": 2,
        "temperature_extra": "hot",
        "metadata": null,
        "service_tier": "auto",
    });
    let reply = post(&app, &chat_body(extra.clone())).await;
    assert_eq!(reply.status, StatusCode::OK, "extra={extra}: {}", reply.body);
    let v = reply.json();
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, base_keys, "未知フィールドで応答キーが変わった");
    assert_eq!(stable_parts(&v), stable_parts(&base_v));
    for name in ["future_field", "metadata", "service_tier", "temperature_extra"] {
        assert!(v.get(name).is_none(), "未知フィールド {name} が応答へ漏れた");
    }

    // messages[] 内の未知フィールドも無視される。
    let nested = json!({
        "model": "denno-test",
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [{
            "role": "user",
            "content": "t0",
            "name": "alice",
            "x_meta": {"trace": true},
            "audio": null,
        }],
    });
    let reply = post(&app, &nested).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(stable_parts(&reply.json()), stable_parts(&base_v));
}

#[tokio::test]
async fn duplicate_and_out_of_range_n_literals_are_400_json() {
    let app = app();
    let raws = [
        // 重複キー (serde の duplicate field)。
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"n":1,"n":2}"#,
        // i64 を超える整数。
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"n":9223372036854775808}"#,
        // JSON として壊れた本文。
        r#"{"model":"denno-test","messages":[{"role":"user","content":"t0"}],"n":"#,
    ];
    for raw in raws {
        let reply = post_raw(&app, raw).await;
        let v = assert_error_envelope(&reply, None);
        assert_eq!(v["error"]["type"], "invalid_request_error", "raw={raw}");
    }
}

// ---------------------------------------------------------------------------
// 型混在でも 5xx にしない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn odd_field_types_never_produce_5xx() {
    let app = app();
    let odd = [
        Value::Null,
        json!("x"),
        json!(true),
        json!(1.5),
        json!([]),
        json!({}),
        json!([1, {"a": 2}]),
    ];
    for field in ["n", "logprobs", "top_logprobs", "user", "logit_bias"] {
        for value in &odd {
            let mut extra = serde_json::Map::new();
            extra.insert(field.to_string(), value.clone());
            let reply = post(&app, &chat_body(Value::Object(extra))).await;
            assert!(
                reply.status == StatusCode::OK || reply.status == StatusCode::BAD_REQUEST,
                "{field}={value}: status = {} body = {}",
                reply.status,
                reply.body
            );
            if reply.status == StatusCode::BAD_REQUEST {
                assert!(!reply.is_sse(), "{field}={value}: 400 が SSE に化けた");
                assert!(
                    reply.content_type.starts_with("application/json"),
                    "{field}={value}: content-type = {}",
                    reply.content_type
                );
                let v = reply.json();
                assert_eq!(v["error"]["type"], "invalid_request_error", "{}", reply.body);
                assert!(v["error"]["message"].as_str().is_some(), "{}", reply.body);
            } else {
                assert!(
                    reply.content_type.starts_with("application/json"),
                    "{field}={value}: content-type = {}",
                    reply.content_type
                );
            }
        }
    }
}
