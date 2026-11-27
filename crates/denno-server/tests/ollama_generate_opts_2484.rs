//! task 2484: Ollama `/api/generate` の `prompt` / `system` / `raw` /
//! `stream` / `options` 境界 / 壊れた JSON の 400 伏字を固定する契約テスト。
//!
//! `tests/ollama_generate_edge_1624.rs` と同じ決定的ダミーモデル
//! (直前トークン + 1 が greedy のピーク、id 11 の次は EOS 12) と
//! ダミートークナイザを使い、axum Router + tower oneshot の HTTP
//! ワイヤレベルで検査する。実装 (`crates/denno-server/src/`) は変更しない。
//!
//! 検査する契約:
//!
//! - `system` は non-raw のプロンプトに載り、`raw: true` では無視される。
//!   `raw` 経路は chat template を通さないため `prompt_eval_count` が
//!   non-raw より小さい。
//! - `stream: true/false` で本文・`eval_count`・`prompt_eval_count`・
//!   `done_reason` が一致する。
//! - `options` の境界: `num_predict` の正値はそのまま上限、0 と負値は
//!   未指定扱い (EOS まで)、巨大値はクランプされ 400 にしない。
//!   `temperature` / `top_p` の範囲外は拒否せず、非有限 (inf) だけ 400。
//!   非整数 `num_predict` / i64 超過は 400。`options: null` と `{}` は未指定。
//! - 壊れた JSON の 400 は `{"error": ...}` 1 キーで、`serde_json` が
//!   引用するクライアント入力の値は `<redacted>` に伏せられる
//!   (資格情報らしき文字列が本文に残らない)。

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

/// 決定的ダミーモデル (peak = 直前トークン + 1、11 の次は EOS 12)。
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

    /// Ollama 封筒 `{"error": "<string>"}` を検査してメッセージを返す。
    fn error_message(&self) -> String {
        let v = self.json();
        let obj = v
            .as_object()
            .unwrap_or_else(|| panic!("error 本文が object でない: {v}"));
        assert_eq!(obj.len(), 1, "error 以外のキーが混ざっている: {v}");
        v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error が文字列でない: {v}"))
            .to_string()
    }
}

async fn post_bytes(app: &Router, body: &str) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri("/api/generate")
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

async fn post(app: &Router, body: &Value) -> Resp {
    post_bytes(app, &body.to_string()).await
}

/// 非ストリームの本文を 1 個の JSON として返す。
fn non_stream(r: &Resp) -> Value {
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "content-type = {}",
        r.content_type
    );
    assert_eq!(r.body.lines().count(), 1, "非ストリーム本文 = {:?}", r.body);
    r.json()
}

/// ストリーム本文を NDJSON として分解し、最終行を返す。
fn stream_last(r: &Resp) -> Value {
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert!(
        r.content_type.starts_with("application/x-ndjson"),
        "content-type = {}",
        r.content_type
    );
    assert!(r.body.ends_with('\n'), "末尾が改行でない: {:?}", r.body);
    assert_eq!(
        r.body.matches('\n').count(),
        r.body.lines().count(),
        "空行が混ざっている: {:?}",
        r.body
    );
    let lines: Vec<Value> = r
        .body
        .lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect();
    let last = lines.last().expect("NDJSON が空").clone();
    assert_eq!(last["done"], true, "最終行 = {last}");
    last
}

fn gen(prompt: &str, stream: bool) -> Value {
    json!({
        "model": MODEL,
        "prompt": prompt,
        "stream": stream,
        "options": {"temperature": 0, "num_predict": 4},
    })
}

// ---------------------------------------------------------------------------
// 1. prompt / system / raw と stream の一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_system_raw_matrix_matches_across_stream() {
    let app = test_app();

    // non-raw: system あり / なし。system は chat template に載るので伸びる。
    let mut plain = gen("hello", false);
    plain["options"]["num_predict"] = json!(8);
    let plain_non = non_stream(&post(&app, &plain).await);
    let plain_prompt = plain_non["prompt_eval_count"].as_u64().unwrap();
    assert!(plain_prompt > 0, "prompt_eval_count が 0: {plain_non}");
    assert!(
        !plain_non["response"].as_str().unwrap().is_empty(),
        "{plain_non}"
    );

    let mut with_sys = plain.clone();
    with_sys["system"] = json!("You are a concise test assistant.");
    let sys_non = non_stream(&post(&app, &with_sys).await);
    assert!(
        sys_non["prompt_eval_count"].as_u64().unwrap() > plain_prompt,
        "system がプロンプトに載っていない: {} <= {plain_prompt}",
        sys_non["prompt_eval_count"]
    );

    // raw: system は無視され、chat template も通らないので non-raw より短い。
    let raw_plain = json!({
        "model": MODEL,
        "prompt": "t0 t1 t2",
        "raw": true,
        "stream": false,
        "options": {"temperature": 0, "num_predict": 8},
    });
    let raw_non = non_stream(&post(&app, &raw_plain).await);
    let raw_prompt = raw_non["prompt_eval_count"].as_u64().unwrap();
    assert!(raw_prompt > 0, "raw prompt_eval_count が 0: {raw_non}");
    assert!(
        raw_prompt < plain_prompt,
        "raw が chat template を通っている疑い: raw={raw_prompt} non-raw={plain_prompt}"
    );

    let mut raw_sys = raw_plain.clone();
    raw_sys["system"] = json!("You are a concise test assistant.");
    let raw_sys_non = non_stream(&post(&app, &raw_sys).await);
    assert_eq!(
        raw_sys_non["prompt_eval_count"], raw_non["prompt_eval_count"],
        "raw 経路が system を載せた"
    );
    assert_eq!(
        raw_sys_non["response"], raw_non["response"],
        "raw 経路の本文が変わった"
    );

    // 各ケースで stream: true の最終行が非ストリームと一致する。
    for (label, mut body, want) in [
        ("non-raw", plain.clone(), plain_non.clone()),
        ("non-raw + system", with_sys.clone(), sys_non.clone()),
        ("raw", raw_plain.clone(), raw_non.clone()),
        ("raw + system", raw_sys.clone(), raw_sys_non.clone()),
    ] {
        body["stream"] = json!(true);
        let last = stream_last(&post(&app, &body).await);
        for key in ["eval_count", "prompt_eval_count", "done_reason"] {
            assert_eq!(
                last[key], want[key],
                "{label} stream の {key} が非ストリームと違う"
            );
        }
        assert_eq!(last["model"], MODEL, "{label}");
        assert_eq!(last["response"], "", "{label} 最終行の response: {last}");
    }

    // prompt は空文字 / null なら 400 (raw 経路も同じ)。
    for prompt in [json!(""), Value::Null] {
        for raw in [false, true] {
            let mut body = gen("hello", false);
            body["prompt"] = prompt.clone();
            body["raw"] = json!(raw);
            let r = post(&app, &body).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "prompt = {prompt} raw = {raw}: {}",
                r.body
            );
            assert!(
                r.error_message().contains("prompt"),
                "prompt = {prompt} raw = {raw}: {}",
                r.error_message()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. options の境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn options_num_predict_bounds() {
    let app = test_app();

    // 正値はそのまま上限になり done_reason は length。ダミーモデルは 8 トークン
    // 前後で EOS へ着くため、EOS より手前の値だけを検査する。
    for n in [1u64, 2, 3, 4, 5] {
        for stream in [false, true] {
            let mut body = gen("hello", stream);
            body["options"]["num_predict"] = json!(n);
            let r = post(&app, &body).await;
            let v = if stream {
                stream_last(&r)
            } else {
                non_stream(&r)
            };
            assert_eq!(
                v["eval_count"], n,
                "num_predict = {n} stream = {stream}: {v}"
            );
            assert_eq!(
                v["done_reason"], "length",
                "num_predict = {n} stream = {stream}: {v}"
            );
        }
    }

    // 0 と負値 (-1 = 無制限 / -2 = context 埋め) は未指定扱い。greedy を保つため
    // temperature 0 を併記し、num_predict 未指定と同じ結果になることを見る。
    let mut unspecified = gen("hello", false);
    unspecified["options"] = json!({"temperature": 0});
    let baseline = non_stream(&post(&app, &unspecified).await);
    assert_eq!(baseline["done_reason"], "stop", "{baseline}");

    for n in [0i64, -1, -2, -4096] {
        let mut body = gen("hello", false);
        body["options"] = json!({"temperature": 0, "num_predict": n});
        let v = non_stream(&post(&app, &body).await);
        assert_eq!(v["done_reason"], "stop", "num_predict = {n}: {v}");
        assert_eq!(
            v["eval_count"], baseline["eval_count"],
            "num_predict = {n}: {v}"
        );
        assert_eq!(
            v["response"], baseline["response"],
            "num_predict = {n}: {v}"
        );
    }

    // 巨大値はクランプされ 400 にならない (EOS で止まる)。
    for n in [4097u64, 100_000, u32::MAX as u64] {
        let mut body = gen("hello", true);
        body["options"]["num_predict"] = json!(n);
        let v = stream_last(&post(&app, &body).await);
        assert_eq!(v["done"], true, "num_predict = {n}: {v}");
        assert!(
            v["eval_count"].as_u64().unwrap() <= 16,
            "num_predict = {n} で EOS 前に生成しすぎ: {v}"
        );
    }

    // 非整数 / i64 超過は 400。
    for bad in [
        json!(1.5),
        json!("many"),
        json!([1]),
        json!(true),
        json!(1e30),
    ] {
        let mut body = gen("hello", false);
        body["options"]["num_predict"] = bad.clone();
        let r = post(&app, &body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "num_predict = {bad}: {}",
            r.body
        );
        assert!(!r.error_message().is_empty(), "num_predict = {bad}");
    }
}

#[tokio::test]
async fn options_sampling_bounds_are_accepted_except_non_finite() {
    let app = test_app();

    // temperature / top_p は範囲を拒否しない (Ollama の意味論を保つ)。
    for (key, value) in [
        ("temperature", json!(-1)),
        ("temperature", json!(0)),
        ("temperature", json!(2.5)),
        ("temperature", json!(1_000_000)),
        ("top_p", json!(-1)),
        ("top_p", json!(0)),
        ("top_p", json!(1)),
        ("top_p", json!(1.5)),
        ("top_p", json!(1_000_000)),
    ] {
        for stream in [false, true] {
            let mut body = gen("hello", stream);
            body["options"][key] = value.clone();
            let r = post(&app, &body).await;
            let v = if stream {
                stream_last(&r)
            } else {
                non_stream(&r)
            };
            assert_eq!(v["done"], true, "{key} = {value} stream = {stream}: {v}");
            assert!(
                v["eval_count"].as_u64().unwrap() > 0,
                "{key} = {value} stream = {stream}: {v}"
            );
        }
    }

    // 非有限 (JSON の 1e40 は f32 で inf) だけ 400。
    for key in ["temperature", "top_p"] {
        for bad in [json!(1e40), json!(-1e40)] {
            let mut body = gen("hello", false);
            body["options"][key] = bad.clone();
            let r = post(&app, &body).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{key} = {bad}: {}",
                r.body
            );
            assert!(!r.error_message().is_empty(), "{key} = {bad}");
        }
    }

    // options の省略 / null / {} は未指定として受理し、配列・文字列・数値は 400。
    // 未指定の temperature は既定サンプリングで非決定的なため、本文は比べない。
    for options in [Value::Null, json!({}), json!({"seed": 7, "num_ctx": 64})] {
        let mut body = gen("hello", false);
        body["options"] = options.clone();
        let v = non_stream(&post(&app, &body).await);
        assert_eq!(v["done"], true, "options = {options}: {v}");
        assert!(
            !v["response"].as_str().unwrap().is_empty(),
            "options = {options}: {v}"
        );
    }
    let mut body = gen("hello", false);
    body.as_object_mut().unwrap().remove("options");
    let v = non_stream(&post(&app, &body).await);
    assert_eq!(v["done"], true, "options 省略: {v}");

    for bad in [json!([]), json!("temperature"), json!(1), json!(true)] {
        let mut body = gen("hello", false);
        body["options"] = bad.clone();
        let r = post(&app, &body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "options = {bad}: {}",
            r.body
        );
        assert!(!r.error_message().is_empty(), "options = {bad}");
    }
}

// ---------------------------------------------------------------------------
// 3. 壊れた JSON の 400 と伏字
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_json_400_redacts_quoted_values() {
    let app = test_app();

    const SECRET: &str = "sk-live0123456789abcdef";

    // 型違いで serde_json が値を引用する経路。資格情報らしき文字列が
    // 応答本文に残ってはいけない。
    let bodies = [
        format!("{{\"prompt\": \"hi\", \"options\": {{\"num_predict\": \"{SECRET}\"}}}}"),
        format!("{{\"prompt\": \"hi\", \"stream\": \"{SECRET}\"}}"),
        format!("{{\"prompt\": \"hi\", \"raw\": \"{SECRET}\"}}"),
    ];
    for body in &bodies {
        let r = post_bytes(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert!(
            r.content_type.starts_with("application/json"),
            "body = {body:?} content-type = {}",
            r.content_type
        );
        let msg = r.error_message();
        assert!(!msg.contains(SECRET), "資格情報が応答に漏れている: {msg}");
        assert!(
            !r.body.contains(SECRET),
            "資格情報が本文に漏れている: {}",
            r.body
        );
        assert!(
            msg.contains("<redacted>"),
            "引用値が伏字になっていない: {msg}"
        );
        assert!(
            msg.starts_with("invalid request body:"),
            "封筒の文言が変わった: {msg}"
        );
    }

    // 資格情報でない引用値も同様に伏せる。
    let r = post_bytes(&app, "{\"prompt\": \"hi\", \"raw\": \"yes\"}").await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.body);
    let msg = r.error_message();
    assert!(msg.contains("boolean"), "期待型が消えた: {msg}");
    assert!(msg.contains("<redacted>"), "引用値が伏字でない: {msg}");
    assert!(!msg.contains("\"yes\""), "引用値が残っている: {msg}");

    // 構文エラーは行・列を残し、閉じない引用符でも 400 封筒を保つ。
    for body in ["{\"prompt\": ", "{\"prompt\": \"hi\",}", "not json"] {
        let r = post_bytes(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert!(!r.error_message().is_empty(), "body = {body:?}");
        assert_eq!(
            r.json().as_object().map(|o| o.len()),
            Some(1),
            "body = {body:?} 封筒に余計なキー"
        );
    }
}
