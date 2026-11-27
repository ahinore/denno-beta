//! Task 2469: OpenAI `/v1/chat/completions` の seed 決定性と
//! `system_fingerprint` 一貫性の追加テスト (CPU-only / ワイヤレベル)。
//!
//! 既存ファイルとの役割分担:
//! - `openai_seed_986.rs`: `system_fingerprint` の形・構成依存性、
//!   seed の型検証、seed 有無での本文一致の基本
//! - `openai_logprobs_seed_1259.rs`: logprobs 境界と seed 併用時の同時実行一致
//! - 本ファイル: **同一 seed の繰り返し** に対する
//!   content / usage / finish_reason の一致と、**stream と non-stream の
//!   突き合わせ** に限定する
//!   - 同一 seed を N 回投げると本文・usage 3 フィールド・finish_reason が
//!     完全に一致する (temperature > 0 でも決定的)
//!   - 同一 seed で stream と non-stream の content / usage / finish_reason /
//!     system_fingerprint が一致し、SSE の content chunk 数が
//!     usage.completion_tokens と一致する
//!   - `finish_reason = "length"` (max_tokens 打ち切り) と `"stop"`
//!     (EOS) の両方で同じ契約が成り立つ
//!   - seed が違えば本文は変わるが usage の形と fingerprint は変わらない
//!   - seed が null / 未指定でも temperature 0 では決定論的
//!   - 同一 seed の同時実行でも content / usage / finish_reason が一致する
//!
//! ダミーモデルは P986 と同じ一様モデル (0..=11 が同値、EOS / 未定義語は
//! -1e30 → EOS を引かないので必ず max_tokens で `"length"` 停止) と、
//! denno-engine の `dummy_engine` (greedy で t5..t11 → EOS の `"stop"` 停止)
//! を使う。`src/` は変更しない (test-only スコープ)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_engine, dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const TEST_CONTEXT: usize = 512;

/// P986 と同じ一様モデル (0..=11 が同値、EOS / 未定義語は -1e30)。
/// seed 付きサンプリングで EOS を引かず、必ず max_tokens で打ち切られる。
struct UniformModel;

impl Model for UniformModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![-1e30f32; DUMMY_VOCAB];
        for l in logits.iter_mut().take(12) {
            *l = 0.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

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

/// greedy で t5..t11 → EOS 停止するダミー (finish_reason = "stop")。
fn stop_app() -> Router {
    app_from_engine(dummy_engine("denno-test", None).unwrap())
}

/// EOS を引かない一様モデル (finish_reason = "length")。
fn length_app() -> Router {
    let engine = Engine::from_parts(
        Box::new(UniformModel),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

/// SSE 応答の (content-type, 本文)。ステータスは 200 前提。
async fn post_sse(app: &Router, body: Value) -> (String, String) {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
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

/// SSE 本文から `data: ...` 行の JSON を取り出す ([DONE] は除く)。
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

fn content_of(v: &Value) -> String {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("content が文字列でない: {v}"))
        .to_string()
}

fn finish_of(v: &Value) -> String {
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("finish_reason が文字列でない: {v}"))
        .to_string()
}

/// `fp_` + 16 hex を検証して返す。
fn fingerprint_of(v: &Value) -> String {
    let fp = v["system_fingerprint"]
        .as_str()
        .unwrap_or_else(|| panic!("system_fingerprint が無い / 文字列でない: {v}"));
    assert!(fp.starts_with("fp_"), "system_fingerprint の形: {fp}");
    assert_eq!(fp.len(), 19, "fp_ + 16hex でない: {fp}");
    assert!(
        fp[3..].bytes().all(|b| b.is_ascii_hexdigit()),
        "16 桁 hex でない: {fp}"
    );
    fp.to_string()
}

/// usage の 3 フィールドを取り出し、整合 (total = prompt + completion) を検証する。
fn usage_of(v: &Value) -> Value {
    let u = v["usage"]
        .as_object()
        .unwrap_or_else(|| panic!("usage が無い: {v}"));
    let p = u
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("usage.prompt_tokens が無い: {v}"));
    let c = u
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("usage.completion_tokens が無い: {v}"));
    let t = u
        .get("total_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("usage.total_tokens が無い: {v}"));
    assert!(p > 0, "prompt_tokens が 0: {v}");
    assert_eq!(t, p + c, "total_tokens != prompt + completion: {v}");
    json!({
        "prompt_tokens": p,
        "completion_tokens": c,
        "total_tokens": t,
    })
}

/// SSE から (content, finish_reason, usage, fingerprint, content chunk 数) を集計。
struct StreamSummary {
    content: String,
    finish_reason: String,
    usage: Value,
    fingerprint: String,
    content_chunks: usize,
}

fn summarize_stream(text: &str) -> StreamSummary {
    let chunks = sse_chunks(text);
    assert!(!chunks.is_empty(), "chunk が無い: {text}");

    let fingerprint = fingerprint_of(&chunks[0]);
    let mut content = String::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Value> = None;
    let mut content_chunks = 0usize;

    for c in &chunks {
        assert_eq!(
            fingerprint_of(c),
            fingerprint,
            "chunk 間で system_fingerprint が違う: {c}"
        );
        if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
            if !t.is_empty() {
                content.push_str(t);
                content_chunks += 1;
            }
        }
        if let Some(f) = c["choices"][0]["finish_reason"].as_str() {
            assert!(
                finish_reason.is_none(),
                "finish_reason が複数 chunk に載った: {text}"
            );
            finish_reason = Some(f.to_string());
        }
        if c["choices"]
            .as_array()
            .map(|a| a.is_empty())
            .unwrap_or(false)
        {
            assert!(c["usage"].is_object(), "usage chunk に usage が無い: {c}");
            assert!(usage.is_none(), "usage chunk が複数ある: {text}");
            usage = Some(usage_of(c));
        }
    }
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "終端が [DONE] でない"
    );

    StreamSummary {
        content,
        finish_reason: finish_reason.expect("finish_reason chunk が無い"),
        usage: usage.expect("usage chunk が無い (stream_options.include_usage が必要)"),
        fingerprint,
        content_chunks,
    }
}

/// stream + include_usage のリクエスト本文。
fn stream_body(mut body: Value) -> Value {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    body
}

// ---------------------------------------------------------------------------

/// 同一 seed の繰り返し: content / usage / finish_reason / fingerprint が一致。
#[tokio::test]
async fn repeated_identical_seed_non_stream_is_stable() {
    let app = length_app();
    let max_tokens = 8usize;

    for seed in [
        json!(0),
        json!(1),
        json!(-5),
        json!(4242),
        json!(i64::MAX / 2),
    ] {
        let mut body = chat_body(max_tokens);
        body["temperature"] = json!(0.9);
        body["seed"] = seed.clone();

        let (s0, base) = post(&app, body.clone()).await;
        assert_eq!(s0, StatusCode::OK, "seed={seed}: {base}");
        assert_eq!(finish_of(&base), "length", "seed={seed}: {base}");
        let want_content = content_of(&base);
        let want_usage = usage_of(&base);
        let want_fp = fingerprint_of(&base);
        assert_eq!(
            want_usage["completion_tokens"].as_u64(),
            Some(max_tokens as u64),
            "seed={seed}: completion_tokens が max_tokens でない: {base}"
        );

        for round in 1..4 {
            let (s, v) = post(&app, body.clone()).await;
            assert_eq!(s, StatusCode::OK, "seed={seed} round={round}: {v}");
            assert_eq!(
                content_of(&v),
                want_content,
                "seed={seed} round={round}: 本文が変わった"
            );
            assert_eq!(
                usage_of(&v),
                want_usage,
                "seed={seed} round={round}: usage が変わった"
            );
            assert_eq!(
                finish_of(&v),
                "length",
                "seed={seed} round={round}: finish_reason が変わった: {v}"
            );
            assert_eq!(
                fingerprint_of(&v),
                want_fp,
                "seed={seed} round={round}: fingerprint が変わった"
            );
        }
    }
}

/// 同一 seed: stream と non-stream の content / usage / finish_reason が一致。
#[tokio::test]
async fn stream_and_non_stream_agree_for_same_seed() {
    let app = length_app();
    let max_tokens = 6usize;

    for seed in [json!(7), json!(0), json!(-123), json!(999_999)] {
        let mut body = chat_body(max_tokens);
        body["temperature"] = json!(0.85);
        body["seed"] = seed.clone();

        let (s, plain) = post(&app, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "seed={seed}: {plain}");

        let (ctype, text) = post_sse(&app, stream_body(body)).await;
        assert!(
            ctype.starts_with("text/event-stream"),
            "seed={seed}: content-type = {ctype}"
        );
        let st = summarize_stream(&text);

        assert_eq!(
            st.content,
            content_of(&plain),
            "seed={seed}: stream と非 stream の本文が違う"
        );
        assert_eq!(
            st.finish_reason,
            finish_of(&plain),
            "seed={seed}: finish_reason が違う"
        );
        assert_eq!(st.usage, usage_of(&plain), "seed={seed}: usage が違う");
        assert_eq!(
            st.fingerprint,
            fingerprint_of(&plain),
            "seed={seed}: fingerprint が違う"
        );
        assert_eq!(
            st.content_chunks as u64,
            st.usage["completion_tokens"].as_u64().unwrap(),
            "seed={seed}: content chunk 数 != completion_tokens: {text}"
        );
        assert_eq!(
            st.content_chunks, max_tokens,
            "seed={seed}: content chunk 数 != max_tokens: {text}"
        );
    }
}

/// `finish_reason = "stop"` (EOS) でも同じ契約が成り立つ。
#[tokio::test]
async fn stop_finish_reason_is_deterministic_across_modes() {
    let app = stop_app();
    let max_tokens = 16usize;

    let mut body = chat_body(max_tokens);
    body["seed"] = json!(2024);

    let (s0, a) = post(&app, body.clone()).await;
    assert_eq!(s0, StatusCode::OK, "body = {a}");
    assert_eq!(finish_of(&a), "stop", "EOS で止まっていない: {a}");
    let want_content = content_of(&a);
    let want_usage = usage_of(&a);
    let want_fp = fingerprint_of(&a);
    let gen = want_usage["completion_tokens"].as_u64().unwrap();
    assert!(gen < max_tokens as u64, "EOS 前に打ち切られている: {a}");
    // 既存契約 (P2149): usage.completion_tokens は EOS も 1 トークンとして数える
    // ため、本文トークン数より 1 多い。
    let content_tokens = want_content.split(' ').filter(|w| !w.is_empty()).count() as u64;
    assert_eq!(
        gen,
        content_tokens + 1,
        "EOS 込みの completion_tokens でない: {a}"
    );

    for round in 1..4 {
        let (s, v) = post(&app, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "round={round}: {v}");
        assert_eq!(
            content_of(&v),
            want_content,
            "round={round}: 本文が変わった"
        );
        assert_eq!(usage_of(&v), want_usage, "round={round}: usage が変わった");
        assert_eq!(finish_of(&v), "stop", "round={round}: finish_reason: {v}");
    }

    let (_, text) = post_sse(&app, stream_body(body)).await;
    let st = summarize_stream(&text);
    assert_eq!(st.content, want_content, "stream と非 stream の本文が違う");
    assert_eq!(st.finish_reason, "stop", "stream の finish_reason: {text}");
    assert_eq!(st.usage, want_usage, "stream の usage が違う: {text}");
    assert_eq!(st.fingerprint, want_fp, "stream の fingerprint が違う");
    assert_eq!(
        st.content_chunks as u64, content_tokens,
        "content chunk 数 != 本文トークン数: {text}"
    );
    assert_eq!(
        st.content_chunks as u64 + 1,
        gen,
        "content chunk 数 + EOS != completion_tokens: {text}"
    );
}

/// seed が違えば本文は変わるが、usage の形と fingerprint は変わらない。
#[tokio::test]
async fn different_seed_changes_content_not_usage_shape() {
    let app = length_app();
    let max_tokens = 12usize;

    let mut seen = std::collections::HashSet::new();
    let mut want_usage: Option<Value> = None;
    let mut want_fp: Option<String> = None;

    for seed in [json!(11), json!(12), json!(13)] {
        let mut body = chat_body(max_tokens);
        body["temperature"] = json!(0.9);
        body["seed"] = seed.clone();
        let (s, v) = post(&app, body).await;
        assert_eq!(s, StatusCode::OK, "seed={seed}: {v}");
        assert_eq!(finish_of(&v), "length", "seed={seed}: {v}");

        let u = usage_of(&v);
        assert_eq!(
            u["completion_tokens"].as_u64(),
            Some(max_tokens as u64),
            "seed={seed}: completion_tokens: {v}"
        );
        let fp = fingerprint_of(&v);
        match (&want_usage, &want_fp) {
            (Some(wu), Some(wf)) => {
                assert_eq!(&u, wu, "seed={seed}: usage が seed で変わった");
                assert_eq!(&fp, wf, "seed={seed}: fingerprint が seed で変わった");
            }
            _ => {
                want_usage = Some(u);
                want_fp = Some(fp);
            }
        }
        // 12 候補 x 12 トークンで衝突する確率は無視できる
        assert!(
            seen.insert(content_of(&v)),
            "seed={seed}: 別 seed なのに本文が一致した"
        );
    }
    assert_eq!(seen.len(), 3, "3 seed で本文が重複した");
}

/// seed が null / 未指定でも temperature 0 では決定論的。
#[tokio::test]
async fn absent_or_null_seed_is_deterministic_at_temperature_zero() {
    let app = stop_app();

    let mut null_body = chat_body(4);
    null_body["seed"] = Value::Null;
    let absent_body = chat_body(4);

    let (s, a) = post(&app, null_body.clone()).await;
    assert_eq!(s, StatusCode::OK, "seed=null: {a}");
    let (s, b) = post(&app, absent_body.clone()).await;
    assert_eq!(s, StatusCode::OK, "seed 未指定: {b}");

    assert_eq!(content_of(&a), content_of(&b), "null と未指定で本文が違う");
    assert_eq!(usage_of(&a), usage_of(&b), "null と未指定で usage が違う");
    assert_eq!(
        finish_of(&a),
        finish_of(&b),
        "null と未指定で finish_reason が違う"
    );

    // 同条件の再送でも同じ (乱数・時刻に依存しない)
    let (_, c) = post(&app, null_body).await;
    assert_eq!(content_of(&c), content_of(&a), "再送で本文が変わった");
    assert_eq!(usage_of(&c), usage_of(&a), "再送で usage が変わった");
    assert_eq!(
        finish_of(&c),
        finish_of(&a),
        "再送で finish_reason が変わった"
    );
}

/// 同一 seed の同時実行でも content / usage / finish_reason が一致する。
#[tokio::test]
async fn concurrent_same_seed_requests_are_identical() {
    let app = length_app();
    let max_tokens = 6usize;

    let mut handles = Vec::new();
    for _ in 0..5 {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            let mut body = chat_body(max_tokens);
            body["temperature"] = json!(0.9);
            body["seed"] = json!(314_159);
            post(&app, body).await
        }));
    }

    let mut want: Option<(String, Value, String, String)> = None;
    for h in handles {
        let (s, v) = h.await.expect("同時リクエストの task が panic");
        assert_eq!(s, StatusCode::OK, "同時リクエストが失敗: {v}");
        let got = (
            content_of(&v),
            usage_of(&v),
            finish_of(&v),
            fingerprint_of(&v),
        );
        match &want {
            Some((wc, wu, wf, wp)) => {
                assert_eq!(&got.0, wc, "同一 seed で本文が違う: {v}");
                assert_eq!(&got.1, wu, "同一 seed で usage が違う: {v}");
                assert_eq!(&got.2, wf, "同一 seed で finish_reason が違う: {v}");
                assert_eq!(&got.3, wp, "同一 seed で fingerprint が違う: {v}");
            }
            None => want = Some(got),
        }
    }
}
