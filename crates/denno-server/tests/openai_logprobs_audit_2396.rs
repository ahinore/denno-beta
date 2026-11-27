//! P2396: `logprobs` / `top_logprobs` の監査テスト (境界・非有限・UTF-8・
//! ストリーム / 非ストリーム一致)。
//!
//! openai_logprobs.rs (P869) / openai_logprobs_981.rs (P981) の続きとして、
//! ワイヤに出る値そのものを検証する:
//!
//! - `top_logprobs` の範囲 (0..=20) と負値 / 21 以上 / i64 極値の 400
//! - `top_logprobs` を `logprobs: true` 無しで送った場合の 400 (未指定 /
//!   false / null、ストリーム指定でも JSON の 400)
//! - モデルの logits に NaN / +Inf / -Inf が混ざっても、JSON の logprob が
//!   必ず有限の数値になる (null / 文字列にならない)
//! - `bytes` が token の UTF-8 バイト列と一致する (マルチバイト語彙)
//! - ストリームと非ストリームの logprobs が値まで一致する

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

// ---------------------------------------------------------------------------
// モデル / トークナイザ
// ---------------------------------------------------------------------------

/// 決定的モデル: peak = 直前トークン + 1、EOS の位置だけ避ける。
/// logits は [5.0 (peak), 1.0 (peak+1), 0.0 ...]。
struct SeqModel {
    vocab: usize,
    eos: u32,
}

impl Model for SeqModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        std::slice::from_ref(&self.eos)
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; self.vocab];
        let mut peak = (last + 1) % self.vocab;
        if peak == self.eos as usize {
            peak += 1;
        }
        logits[peak] = 5.0;
        logits[(peak + 1) % self.vocab] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

/// logits に非有限値 (NaN / +Inf / -Inf) を混ぜるモデル。
/// greedy は +Inf を必ず選ぶので生成列は決定的。
struct NonFiniteModel {
    vocab: usize,
    eos: u32,
}

impl Model for NonFiniteModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        std::slice::from_ref(&self.eos)
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; self.vocab];
        let nan_idx = (last + 1) % self.vocab;
        let inf_idx = (last + 2) % self.vocab;
        let ninf_idx = (last + 3) % self.vocab;
        logits[nan_idx] = f32::NAN;
        // EOS を +Inf にしない (生成が即終了して検証できないため)
        let inf_idx = if inf_idx == self.eos as usize {
            (inf_idx + 1) % self.vocab
        } else {
            inf_idx
        };
        logits[inf_idx] = f32::INFINITY;
        if ninf_idx != self.eos as usize {
            logits[ninf_idx] = f32::NEG_INFINITY;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

/// マルチバイト語彙のトークナイザ ("é" / "日本" / "🙂")。
const UTF8_TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "a": 0, "é": 1, "日本": 2, "🙂": 3, "ab": 4, "z": 5, "eos": 6, "[UNK]": 20
    },
    "unk_token": "[UNK]"
  }
}"#;

const UTF8_VOCAB: usize = 21;
const UTF8_EOS: u32 = 6;

fn app_with(model: Box<dyn Model>, tok: denno_engine::tokenizer::DennoTokenizer) -> Router {
    let engine = Engine::from_parts(model, tok, "denno-test", None);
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

fn test_app() -> Router {
    app_with(
        Box::new(SeqModel {
            vocab: DUMMY_VOCAB,
            eos: DUMMY_EOS,
        }),
        dummy_tokenizer().unwrap(),
    )
}

fn non_finite_app() -> Router {
    app_with(
        Box::new(NonFiniteModel {
            vocab: DUMMY_VOCAB,
            eos: DUMMY_EOS,
        }),
        dummy_tokenizer().unwrap(),
    )
}

fn utf8_app() -> Router {
    let tok = denno_engine::tokenizer::DennoTokenizer::from_json_str(UTF8_TOKENIZER_JSON, None)
        .expect("UTF-8 語彙の tokenizer JSON");
    app_with(
        Box::new(SeqModel {
            vocab: UTF8_VOCAB,
            eos: UTF8_EOS,
        }),
        tok,
    )
}

// ---------------------------------------------------------------------------
// リクエストヘルパ
// ---------------------------------------------------------------------------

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

async fn post_sse(app: &Router, body: Value) -> (String, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (ctype, String::from_utf8(bytes.to_vec()).unwrap())
}

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn chat_body(max_tokens: usize) -> Value {
    json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    })
}

fn bytes_of(v: &Value) -> Vec<u8> {
    v.as_array()
        .unwrap_or_else(|| panic!("bytes が配列でない: {v}"))
        .iter()
        .map(|b| b.as_u64().expect("byte が数値でない") as u8)
        .collect()
}

/// logprob が JSON の数値で、有限かつ 0 以下であることを確認する。
fn assert_finite_logprob(v: &Value, ctx: &str) -> f64 {
    let l = match v {
        Value::Number(n) => n
            .as_f64()
            .unwrap_or_else(|| panic!("{ctx}: 数値でない {v}")),
        other => panic!("{ctx}: logprob が数値でない (null / 文字列?): {other}"),
    };
    assert!(l.is_finite(), "{ctx}: logprob が非有限: {l}");
    assert!(l <= 0.0, "{ctx}: logprob が正: {l}");
    l
}

/// `choices[0].logprobs` を丸ごと検査する。
fn audit_logprobs_block(lp: &Value, want_tokens: usize, top_n: usize) {
    assert!(lp.is_object(), "logprobs が object でない: {lp}");
    assert_eq!(lp["refusal"], Value::Null, "refusal が null でない: {lp}");
    let content = lp["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content が配列でない: {lp}"));
    assert_eq!(content.len(), want_tokens, "content 数が生成数と違う: {lp}");
    for (i, e) in content.iter().enumerate() {
        let token = e["token"]
            .as_str()
            .unwrap_or_else(|| panic!("content[{i}].token が文字列でない: {e}"));
        assert_eq!(
            bytes_of(&e["bytes"]),
            token.as_bytes(),
            "content[{i}].bytes != token の UTF-8: {e}"
        );
        let l = assert_finite_logprob(&e["logprob"], &format!("content[{i}].logprob"));
        let top = e["top_logprobs"]
            .as_array()
            .unwrap_or_else(|| panic!("content[{i}].top_logprobs が配列でない: {e}"));
        assert_eq!(top.len(), top_n, "content[{i}].top_logprobs の件数: {e}");
        let mut prev = f64::INFINITY;
        for (j, t) in top.iter().enumerate() {
            let tt = t["token"]
                .as_str()
                .unwrap_or_else(|| panic!("content[{i}].top[{j}].token が文字列でない: {t}"));
            assert_eq!(
                bytes_of(&t["bytes"]),
                tt.as_bytes(),
                "content[{i}].top[{j}].bytes != token の UTF-8: {t}"
            );
            let tl = assert_finite_logprob(&t["logprob"], &format!("content[{i}].top[{j}]"));
            assert!(
                tl <= prev + 1e-9,
                "content[{i}].top_logprobs が降順でない: {top:?}"
            );
            prev = tl;
        }
        if let Some(first) = top.first() {
            let tl = first["logprob"].as_f64().unwrap();
            assert!(
                (tl - l).abs() < 1e-6,
                "content[{i}].top[0].logprob {tl} != logprob {l}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 境界
// ---------------------------------------------------------------------------

/// top_logprobs の境界: 0 と 20 は通り、負値 / 21 以上 / i64 極値は 400。
#[tokio::test]
async fn top_logprobs_bounds_matrix() {
    let app = test_app();

    for n in [0i64, 1, 20] {
        let mut body = chat_body(3);
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(n);
        let (status, v) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "top_logprobs={n}: {v}");
        let want = (n as usize).min(DUMMY_VOCAB);
        audit_logprobs_block(&v["choices"][0]["logprobs"], 3, want);
    }

    for n in [-1i64, -20, 21, 100, i64::MIN, i64::MAX] {
        let mut body = chat_body(3);
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(n);
        let (status, v) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "top_logprobs={n}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["param"], "top_logprobs", "{v}");
        assert_eq!(v["error"]["code"], Value::Null, "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("top_logprobs"),
            "message にフィールド名が無い: {v}"
        );
        assert!(v["choices"].is_null(), "400 に choices が混ざる: {v}");
    }
}

/// `top_logprobs` 単独 (logprobs 未指定 / false / null) は 400。
/// ストリーム指定でも生成前に JSON の 400 を返す。
#[tokio::test]
async fn top_logprobs_requires_logprobs_true() {
    let app = test_app();

    let variants: Vec<(&str, Value)> = vec![
        ("未指定", Value::Null),
        ("false", json!(false)),
        ("null", Value::Null),
    ];
    for (label, lp) in variants {
        let mut body = chat_body(2);
        if !lp.is_null() || label == "null" {
            body["logprobs"] = lp.clone();
        }
        body["top_logprobs"] = json!(5);
        let (status, v) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "logprobs {label}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["param"], "top_logprobs", "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("requires logprobs=true"),
            "message: {v}"
        );
    }

    // stream=true でも SSE を開かず JSON の 400
    let mut body = chat_body(2);
    body["stream"] = json!(true);
    body["top_logprobs"] = json!(5);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        ctype.starts_with("application/json"),
        "content-type = {ctype}"
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(!text.contains("data:"), "400 が SSE 形式: {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["param"], "top_logprobs");
}

// ---------------------------------------------------------------------------
// 非有限 logits
// ---------------------------------------------------------------------------

/// logits に NaN / ±Inf が混ざっても、JSON の logprob は有限の数値。
/// ストリームと非ストリームで同じ値になる。
#[tokio::test]
async fn non_finite_logits_yield_finite_json_logprobs() {
    let app = non_finite_app();

    let mut body = chat_body(4);
    body["logprobs"] = json!(true);
    body["top_logprobs"] = json!(4);
    let (status, v) = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    let completion = v["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(completion, 4, "dummy は max_tokens まで生成する: {v}");
    audit_logprobs_block(&v["choices"][0]["logprobs"], 4, 4);

    // ストリーム: 各 chunk の値も有限で、非ストリームと一致する
    let mut sbody = chat_body(4);
    sbody["stream"] = json!(true);
    sbody["logprobs"] = json!(true);
    sbody["top_logprobs"] = json!(4);
    let (ctype, text) = post_sse(&app, sbody).await;
    assert!(
        ctype.starts_with("text/event-stream"),
        "content-type = {ctype}"
    );
    let chunks = sse_chunks(&text);
    let streamed: Vec<Value> = chunks
        .iter()
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .map(|c| c["choices"][0]["logprobs"]["content"][0].clone())
        .collect();
    assert_eq!(streamed.len(), 4, "logprobs chunk 数 != 生成数");
    for (i, e) in streamed.iter().enumerate() {
        assert_finite_logprob(&e["logprob"], &format!("stream content[{i}].logprob"));
        for (j, t) in e["top_logprobs"].as_array().unwrap().iter().enumerate() {
            assert_finite_logprob(
                &t["logprob"],
                &format!("stream content[{i}].top[{j}].logprob"),
            );
        }
    }
    let plain = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(plain, &streamed, "stream と非ストリームで値が違う");
}

// ---------------------------------------------------------------------------
// UTF-8 バイト列
// ---------------------------------------------------------------------------

/// マルチバイト語彙で `bytes` が token の UTF-8 と一致し、
/// ストリームでも同じバイト列になる。
#[tokio::test]
async fn utf8_token_bytes_roundtrip_and_stream_parity() {
    let app = utf8_app();

    let mut body = chat_body(5);
    body["logprobs"] = json!(true);
    body["top_logprobs"] = json!(3);
    let (status, v) = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    audit_logprobs_block(&v["choices"][0]["logprobs"], 5, 3);

    let content = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    let tokens: Vec<&str> = content
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(
        tokens,
        vec!["a", "é", "日本", "🙂", "ab"],
        "生成列: {tokens:?}"
    );
    let nihon = content
        .iter()
        .find(|e| e["token"] == "日本")
        .expect("日本 のエントリが無い");
    assert_eq!(
        bytes_of(&nihon["bytes"]),
        "日本".as_bytes(),
        "マルチバイト token の bytes"
    );
    let emoji = content
        .iter()
        .find(|e| e["token"] == "🙂")
        .expect("🙂 のエントリが無い");
    assert_eq!(bytes_of(&emoji["bytes"]), "🙂".as_bytes());

    // ストリーム一致 (値まで同一)
    let mut sbody = chat_body(5);
    sbody["stream"] = json!(true);
    sbody["logprobs"] = json!(true);
    sbody["top_logprobs"] = json!(3);
    let (_, text) = post_sse(&app, sbody).await;
    let chunks = sse_chunks(&text);
    let streamed: Vec<Value> = chunks
        .iter()
        .filter(|c| c["choices"][0]["logprobs"].is_object())
        .map(|c| c["choices"][0]["logprobs"]["content"][0].clone())
        .collect();
    assert_eq!(streamed.len(), 5, "logprobs chunk 数 != 生成数");
    assert_eq!(
        content, &streamed,
        "stream と非ストリームで logprobs が違う"
    );
}

/// logprobs 無効時の応答は従来どおり (logprobs: null、top_logprobs も無い)。
#[tokio::test]
async fn disabled_logprobs_is_null_and_stream_has_no_logprob_chunks() {
    let app = test_app();
    let (status, v) = post(&app, "/v1/chat/completions", chat_body(4)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["choices"][0]["logprobs"], Value::Null);

    let mut body = chat_body(4);
    body["stream"] = json!(true);
    let (_, text) = post_sse(&app, body).await;
    for c in sse_chunks(&text) {
        if let Some(ch) = c["choices"].get(0) {
            assert_eq!(ch["logprobs"], Value::Null, "logprobs 無効なのに載る: {c}");
        }
    }
}
