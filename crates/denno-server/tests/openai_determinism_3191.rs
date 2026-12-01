//! Task 3191: OpenAI `/v1/chat/completions` の決定性監査
//! (temperature=0 / 明示 seed / 同一リクエストの同時実行 / stream と non-stream の一致)。
//!
//! 既存ファイルとの役割分担:
//! - `openai_seed_986.rs`: `system_fingerprint` の形と構成依存性、seed の型検証
//! - `openai_seed_determ_edge_2469.rs`: 同一 seed の繰り返し・stream 突き合わせ
//!   (主に temperature > 0)
//! - 本ファイル: **temperature = 0 (greedy) を軸** に、
//!   - 同一リクエストの繰り返しが content / usage / finish_reason /
//!     system_fingerprint まで完全一致する (cold と prefix-cache ヒットの両方)
//!   - temperature = 0 では seed の有無・値が出力に影響しない (greedy が先)
//!   - `-0.0` / 整数 `0` / `0.0` が同じ経路に入る
//!   - temperature = 0 では top_p も出力に影響しない (検証は独立に効く)
//!   - 明示 seed の極値 (0 / 負 / i64::MIN / i64::MAX) が繰り返しで安定し、
//!     別 seed は別出力になる (seed=0 が「未指定」に化けていないこと)
//!   - stream と non-stream の content / usage / finish_reason 一致
//!   - 同一リクエストの同時実行 (stream 混在) が全て同じ本文になる
//!   - logprobs 付きでも temperature = 0 の繰り返しが一致する
//!     を検証する。`src/` は変更しない (test-only スコープ)。
//!
//! ダミーモデルは 2 種:
//! - `dummy_engine`: greedy で t5..t11 → EOS の `finish_reason = "stop"`
//! - 一様モデル (0..=11 が同値、EOS / 未定義語は -1e30): EOS を引かず
//!   `finish_reason = "length"`。temperature > 0 では seed で本文が変わる。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::engine::PrefixHit;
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

/// 12 候補の一様分布モデル (EOS / 未定義語は -1e30)。
/// temperature = 0 では添字 0 が常に選ばれ、temperature > 0 では seed で変わる。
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

fn app_and_engine(engine: Engine) -> (Router, Arc<Mutex<Engine>>) {
    app_and_engine_with_queue(engine, 8)
}

/// 待ち行列上限を明示してルータを組む。
fn app_and_engine_with_queue(
    engine: Engine,
    max_queue: usize,
) -> (Router, Arc<Mutex<Engine>>) {
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    let state = Arc::new(AppState {
        engine: engine.clone(),
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    (denno_server::router(state), engine)
}

fn app_from_engine(engine: Engine) -> Router {
    app_and_engine(engine).0
}

/// 待ち行列上限を明示したルータ (同時実行テスト用)。
fn app_with_queue(engine: Engine, max_queue: usize) -> Router {
    app_and_engine_with_queue(engine, max_queue).0
}

/// greedy で EOS 停止するダミー (`finish_reason = "stop"`)。
fn stop_app() -> Router {
    app_from_engine(dummy_engine("denno-test", None).unwrap())
}

/// EOS を引かない一様モデル (`finish_reason = "length"`)。
fn length_app() -> Router {
    length_app_with_queue(8)
}

/// `length_app` の待ち行列上限を明示する版。
///
/// 同時実行テストは「そのテストが流す本数」より大きい queue を渡す
/// (既定の 8 では 12 本同時で 429 になる。レート制限は仕様なので
/// テスト側で上限を上げる)。
fn length_app_with_queue(max_queue: usize) -> Router {
    let engine = Engine::from_parts(
        Box::new(UniformModel),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
    app_with_queue(engine, max_queue)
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

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn chat_body(max_tokens: usize) -> Value {
    chat_body_with_user("hello", max_tokens)
}

fn chat_body_with_user(user: &str, max_tokens: usize) -> Value {
    json!({
        "model": "denno-test",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": user},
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

/// usage の 3 フィールドを取り出し、total = prompt + completion を検証する。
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

/// 応答の決定論キー (本文 / usage / finish_reason / fingerprint)。
fn determinism_key(v: &Value) -> (String, Value, String, String) {
    (content_of(v), usage_of(v), finish_of(v), fingerprint_of(v))
}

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

fn stream_body(mut body: Value) -> Value {
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    body
}

// ---------------------------------------------------------------------------
// temperature = 0: 繰り返しの完全一致

/// 同一リクエストの繰り返しが content / usage / finish_reason / fingerprint
/// まで一致する (stop / length の両方)。2 回目以降は prefix cache を
/// 実際に経由したことを `last_prefix_hit` で確認する (分岐が発火した証拠)。
#[tokio::test]
async fn temperature_zero_repeats_are_bit_identical() {
    for (label, engine, want_finish) in [
        ("stop", dummy_engine("denno-test", None).unwrap(), "stop"),
        (
            "length",
            Engine::from_parts(
                Box::new(UniformModel),
                dummy_tokenizer().unwrap(),
                "denno-test",
                None,
            ),
            "length",
        ),
    ] {
        let (app, engine) = app_and_engine(engine);
        let max_tokens = 8usize;
        let body = chat_body(max_tokens);

        let (s0, base) = post(&app, body.clone()).await;
        assert_eq!(s0, StatusCode::OK, "{label}: {base}");
        assert_eq!(finish_of(&base), want_finish, "{label}: {base}");
        // 初回は cold (prefix cache に何も無い)。
        assert_eq!(
            engine.lock().unwrap().last_prefix_hit(),
            PrefixHit::None,
            "{label}: 初回が cold でない"
        );
        let want = determinism_key(&base);

        // 2 回目以降は prefix cache ヒット経路 (KV 再利用) を通る。
        for round in 1..6 {
            let (s, v) = post(&app, body.clone()).await;
            assert_eq!(s, StatusCode::OK, "{label} round={round}: {v}");
            assert_eq!(
                determinism_key(&v),
                want,
                "{label} round={round}: 同一リクエストで出力が変わった"
            );
            let hit = engine.lock().unwrap().last_prefix_hit();
            assert_ne!(
                hit,
                PrefixHit::None,
                "{label} round={round}: prefix cache を経由していない (テストが弱い)"
            );
        }

        // 別 AppState (= 別エンジンインスタンス) でも同じ本文 (乱数・時刻に
        // 依存しない)。fingerprint も構成由来なので一致する。
        let fresh = match label {
            "stop" => stop_app(),
            _ => length_app(),
        };
        let (s, v) = post(&fresh, body).await;
        assert_eq!(s, StatusCode::OK, "{label} fresh: {v}");
        assert_eq!(
            determinism_key(&v),
            want,
            "{label}: 新しいエンジンで出力が変わった"
        );
    }
}

/// temperature = 0 では seed の有無・値が出力に影響しない (greedy が先に効く)。
#[tokio::test]
async fn temperature_zero_ignores_seed() {
    for (label, app) in [("stop", stop_app()), ("length", length_app())] {
        let max_tokens = 8usize;
        let base_body = chat_body(max_tokens);
        let (s0, base) = post(&app, base_body.clone()).await;
        assert_eq!(s0, StatusCode::OK, "{label}: {base}");
        let want = determinism_key(&base);

        for seed in [
            Value::Null,
            json!(0),
            json!(1),
            json!(-1),
            json!(i64::MIN),
            json!(i64::MAX),
            json!(42_424_242),
        ] {
            let mut body = chat_body(max_tokens);
            body["seed"] = seed.clone();
            let (s, v) = post(&app, body).await;
            assert_eq!(s, StatusCode::OK, "{label} seed={seed}: {v}");
            assert_eq!(
                determinism_key(&v),
                want,
                "{label} seed={seed}: temperature=0 なのに seed で出力が変わった"
            );
        }
    }
}

/// `-0.0` / 整数 `0` / `0.0` は同じ greedy 経路に入る。
#[tokio::test]
async fn temperature_zero_representations_are_equivalent() {
    let app = stop_app();
    let max_tokens = 6usize;

    let (s, base) = post(&app, chat_body(max_tokens)).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let want = determinism_key(&base);

    for temp in [json!(-0.0), json!(0), json!(0.000_000_1)] {
        let mut body = chat_body(max_tokens);
        body["temperature"] = temp.clone();
        let (s, v) = post(&app, body).await;
        assert_eq!(s, StatusCode::OK, "temperature={temp}: {v}");
        assert_eq!(
            content_of(&v),
            want.0,
            "temperature={temp}: 本文が temperature=0.0 と違う"
        );
    }

    // 0 より大きい値は greedy から外れるので、同一 seed でも本文が変わり得る
    // (ここでは「変わること」ではなく「壊れないこと」だけを見る)。
    let mut body = chat_body(max_tokens);
    body["temperature"] = json!(0.9);
    body["seed"] = json!(1);
    let (s, v) = post(&app, body).await;
    assert_eq!(s, StatusCode::OK, "temperature=0.9: {v}");
    assert_eq!(finish_of(&v), "stop", "temperature=0.9: {v}");
}

/// temperature = 0 では top_p が出力に影響しない (greedy が top_p より先)。
/// 範囲外の top_p は temperature = 0 でも 400 で弾かれる (検証は独立)。
#[tokio::test]
async fn temperature_zero_ignores_top_p_but_still_validates_it() {
    let app = length_app();
    let max_tokens = 8usize;

    let (s, base) = post(&app, chat_body(max_tokens)).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let want = determinism_key(&base);

    for top_p in [json!(0.001), json!(0.5), json!(1.0)] {
        let mut body = chat_body(max_tokens);
        body["top_p"] = top_p.clone();
        let (s, v) = post(&app, body).await;
        assert_eq!(s, StatusCode::OK, "top_p={top_p}: {v}");
        assert_eq!(
            determinism_key(&v),
            want,
            "top_p={top_p}: temperature=0 なのに top_p で出力が変わった"
        );
    }

    for bad in [json!(0.0), json!(-0.1), json!(1.5)] {
        let mut body = chat_body(2);
        body["top_p"] = bad.clone();
        let (s, v) = post(&app, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "top_p={bad}: {v}");
        assert_eq!(v["error"]["param"], "top_p", "top_p={bad}: {v}");
    }
}

// ---------------------------------------------------------------------------
// 明示 seed

/// seed の極値が繰り返しで安定し、seed = 0 が「未指定」に化けていない。
#[tokio::test]
async fn explicit_seed_extremes_are_stable_and_seed_zero_is_a_real_seed() {
    let app = length_app();
    let max_tokens = 12usize;

    let mut contents = Vec::new();
    for seed in [json!(0), json!(1), json!(2)] {
        let mut body = chat_body(max_tokens);
        body["temperature"] = json!(0.9);
        body["seed"] = seed.clone();

        let (s0, base) = post(&app, body.clone()).await;
        assert_eq!(s0, StatusCode::OK, "seed={seed}: {base}");
        assert_eq!(finish_of(&base), "length", "seed={seed}: {base}");
        let want = determinism_key(&base);
        assert_eq!(
            want.1["completion_tokens"].as_u64(),
            Some(max_tokens as u64),
            "seed={seed}: completion_tokens: {base}"
        );

        for round in 1..4 {
            let (s, v) = post(&app, body.clone()).await;
            assert_eq!(s, StatusCode::OK, "seed={seed} round={round}: {v}");
            assert_eq!(
                determinism_key(&v),
                want,
                "seed={seed} round={round}: 出力が変わった"
            );
        }
        contents.push(want.0);
    }
    // 12 候補 x 12 トークンで 3 seed が一致する確率は無視できる。
    assert_eq!(
        contents
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3,
        "seed 0/1/2 で本文が重複した (seed=0 が未指定として扱われている可能性)"
    );

    // 負値・極値もクラッシュせず、繰り返しで同じ本文になる。
    for seed in [json!(-1), json!(i64::MIN), json!(i64::MAX)] {
        let mut body = chat_body(max_tokens);
        body["temperature"] = json!(0.9);
        body["seed"] = seed.clone();
        let (s, a) = post(&app, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "seed={seed}: {a}");
        let (_, b) = post(&app, body).await;
        assert_eq!(
            content_of(&b),
            content_of(&a),
            "seed={seed}: 再送で本文が違う"
        );
        assert_eq!(
            usage_of(&b),
            usage_of(&a),
            "seed={seed}: 再送で usage が違う"
        );
    }
}

// ---------------------------------------------------------------------------
// stream と non-stream

/// temperature = 0 で stream と non-stream の content / usage / finish_reason /
/// fingerprint が一致し、content chunk 数が completion_tokens と整合する。
#[tokio::test]
async fn stream_and_non_stream_agree_at_temperature_zero() {
    for (label, app, want_finish) in [
        ("stop", stop_app(), "stop"),
        ("length", length_app(), "length"),
    ] {
        let max_tokens = 8usize;
        let body = chat_body(max_tokens);

        let (s, plain) = post(&app, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "{label}: {plain}");
        assert_eq!(finish_of(&plain), want_finish, "{label}: {plain}");

        let (ctype, text) = post_sse(&app, stream_body(body)).await;
        assert!(
            ctype.starts_with("text/event-stream"),
            "{label}: content-type = {ctype}"
        );
        let st = summarize_stream(&text);

        assert_eq!(
            st.content,
            content_of(&plain),
            "{label}: stream と非 stream の本文が違う"
        );
        assert_eq!(
            st.finish_reason,
            finish_of(&plain),
            "{label}: finish_reason が違う"
        );
        assert_eq!(st.usage, usage_of(&plain), "{label}: usage が違う");
        assert_eq!(
            st.fingerprint,
            fingerprint_of(&plain),
            "{label}: fingerprint が違う"
        );

        let completion = st.usage["completion_tokens"].as_u64().unwrap();
        if want_finish == "length" {
            assert_eq!(
                st.content_chunks as u64, completion,
                "{label}: content chunk 数 != completion_tokens: {text}"
            );
            assert_eq!(
                st.content_chunks, max_tokens,
                "{label}: content chunk 数 != max_tokens: {text}"
            );
        } else {
            // EOS は usage に 1 トークンとして数えられるが chunk には載らない。
            assert_eq!(
                st.content_chunks as u64 + 1,
                completion,
                "{label}: content chunk 数 + EOS != completion_tokens: {text}"
            );
        }
    }
}

/// 同一リクエストの同時実行 (stream 混在) が全て同じ本文・usage になる。
#[tokio::test]
async fn concurrent_identical_requests_at_temperature_zero_agree() {
    let app = length_app();
    let max_tokens = 6usize;

    let mut handles = Vec::new();
    for i in 0..8 {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            let body = chat_body(max_tokens);
            if i % 2 == 0 {
                let (s, v) = post(&app, body).await;
                assert_eq!(s, StatusCode::OK, "同時リクエスト: {v}");
                (content_of(&v), usage_of(&v), finish_of(&v))
            } else {
                let (_, text) = post_sse(&app, stream_body(body)).await;
                let st = summarize_stream(&text);
                (st.content, st.usage, st.finish_reason)
            }
        }));
    }

    let mut want: Option<(String, Value, String)> = None;
    for h in handles {
        let got = h.await.expect("同時リクエストの task が panic");
        match &want {
            Some(w) => assert_eq!(&got, w, "同時実行で出力が違った: {got:?}"),
            None => want = Some(got),
        }
    }
    assert_eq!(
        want.as_ref().unwrap().1["completion_tokens"].as_u64(),
        Some(max_tokens as u64),
        "completion_tokens が max_tokens でない"
    );
}

// ---------------------------------------------------------------------------
// logprobs

/// logprobs 付きでも temperature = 0 の繰り返しが一致する。
#[tokio::test]
async fn logprobs_are_stable_across_repeats_at_temperature_zero() {
    let app = length_app();
    let max_tokens = 6usize;

    let mut body = chat_body(max_tokens);
    body["logprobs"] = json!(true);
    body["top_logprobs"] = json!(3);

    let (s0, base) = post(&app, body.clone()).await;
    assert_eq!(s0, StatusCode::OK, "{base}");
    let lp = base["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap_or_else(|| panic!("logprobs.content が配列でない: {base}"));
    assert_eq!(
        lp.len(),
        max_tokens,
        "logprobs.content の要素数が max_tokens でない: {base}"
    );
    let want_content = content_of(&base);
    let want_lp = base["choices"][0]["logprobs"].clone();

    for round in 1..4 {
        let (s, v) = post(&app, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "round={round}: {v}");
        assert_eq!(
            content_of(&v),
            want_content,
            "round={round}: 本文が変わった"
        );
        assert_eq!(
            v["choices"][0]["logprobs"], want_lp,
            "round={round}: logprobs が変わった"
        );
    }
}

// ---------------------------------------------------------------------------
// 他のプロンプトを挟んでも / 同時実行でも単独実行と一致する

/// 別プロンプト B を挟んで同じプロンプト A を再送しても A の出力が変わらない
/// (prefix cache のエントリ復元 / live 再利用 / ロールバック経路の決定性)。
#[tokio::test]
async fn interleaved_prompts_do_not_change_repeated_output() {
    let app = length_app();
    let max_tokens = 8usize;

    let a = chat_body_with_user("alpha prompt", max_tokens);
    let b = chat_body_with_user("a much longer beta prompt for cache eviction", max_tokens);

    let (s, a1) = post(&app, a.clone()).await;
    assert_eq!(s, StatusCode::OK, "{a1}");
    let want_a = determinism_key(&a1);

    // B を挟む (スロットの KV と prefix cache を A 以外の内容で埋める)
    let (s, b1) = post(&app, b.clone()).await;
    assert_eq!(s, StatusCode::OK, "{b1}");
    let want_b = determinism_key(&b1);

    let (s, a2) = post(&app, a.clone()).await;
    assert_eq!(s, StatusCode::OK, "{a2}");
    assert_eq!(
        determinism_key(&a2),
        want_a,
        "別プロンプトを挟むと A の出力が変わった"
    );

    let (s, b2) = post(&app, b).await;
    assert_eq!(s, StatusCode::OK, "{b2}");
    assert_eq!(
        determinism_key(&b2),
        want_b,
        "別プロンプトを挟むと B の出力が変わった"
    );

    let (s, a3) = post(&app, a).await;
    assert_eq!(s, StatusCode::OK, "{a3}");
    assert_eq!(determinism_key(&a3), want_a, "A の 3 回目が変わった");
}

/// 条件の違うリクエストを同時に流しても、各リクエストの出力は
/// 単独実行の出力と一致する (同時実行が互いを汚さない)。
#[tokio::test]
async fn concurrent_mixed_requests_match_solo_baselines() {
    // 12 本を同時に流すので、待ち行列上限をその本数より大きくする
    // (既定 8 だと 429 server busy になる。上限自体はレート制限の仕様)。
    let app = length_app_with_queue(64);
    let max_tokens = 8usize;

    let mut bodies = Vec::new();
    let mut seeded = chat_body(max_tokens);
    seeded["temperature"] = json!(0.9);
    seeded["seed"] = json!(101);
    bodies.push(seeded);
    let mut seeded2 = chat_body(max_tokens);
    seeded2["temperature"] = json!(0.9);
    seeded2["seed"] = json!(202);
    bodies.push(seeded2);
    bodies.push(chat_body(max_tokens));
    bodies.push(chat_body_with_user("a different prompt", max_tokens));

    // 単独実行の基準
    let mut want = Vec::new();
    for body in &bodies {
        let (s, v) = post(&app, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "solo: {v}");
        want.push(determinism_key(&v));
    }

    // 各条件を 3 回ずつ、12 本を同時に流す
    let mut handles = Vec::new();
    for i in 0..12 {
        let app = app.clone();
        let body = bodies[i % bodies.len()].clone();
        let idx = i % bodies.len();
        handles.push(tokio::spawn(async move {
            let (s, v) = post(&app, body).await;
            assert_eq!(s, StatusCode::OK, "同時リクエスト: {v}");
            (idx, determinism_key(&v))
        }));
    }

    for h in handles {
        let (idx, got) = h.await.expect("同時リクエストの task が panic");
        assert_eq!(
            got, want[idx],
            "同時実行でリクエスト {idx} の出力が単独実行と違った"
        );
    }
}
