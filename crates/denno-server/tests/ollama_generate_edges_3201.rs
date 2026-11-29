//! task 3201: Ollama `/api/generate` の `context` / `template` / `system` /
//! `suffix` と `stream: true|false` の監査 (型検証・無視の契約・NDJSON 最終行の
//! フィールド集合・ストリームの閉じ方)。
//!
//! `tests/ollama_generate_edge_1624.rs` と同じダミートークナイザ + 決定的
//! ダミーモデル (直前トークン + 1 が greedy のピーク、id 12 が EOS) を使い、
//! HTTP ワイヤレベル (axum Router + tower oneshot) で検査する。
//!
//! 検査する契約:
//!
//! - `context` は Ollama の `[]int` として型検証され、受理したうえで無視される
//!   (prompt_eval_count / 本文 / eval_count を変えない)。配列以外・非整数は 400。
//!   `context` だけ与えて `prompt` が空なら従来どおり 400 (engine はトークン id を
//!   公開しないので継続生成はできない)。
//! - `template` / `suffix` は Ollama の `string` として型検証され、受理したうえで
//!   無視される (chat template は engine 内で固定、FIM は未実装)。非文字列は 400。
//! - `system` は non-raw でプロンプトに載り、`raw: true` では無視される。
//!   stream / 非 stream で本文・トークン数・done_reason が一致する。
//! - NDJSON の最終行のキー集合は非ストリーム応答のキー集合と完全に一致する
//!   (差分は本文だけ)。中間行は `model` / `created_at` / `response` / `done` の 4 つ。
//! - ストリームは最終行 (`done: true`) の直後で終わる: 行数 = eval_count + 1、
//!   最終行より後ろにバイトが無い。
//!
//! 数値は決定的なダミーモデルの値 (フィクスチャ) で、実測値ではない。
//! engine の数値経路は触らない。

use std::collections::BTreeSet;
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

/// 決定的ダミーモデル (peak = 直前トークン + 1)。t11 の次は EOS(12)。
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

    fn error_message(&self) -> String {
        self.json()["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error キーが文字列でない: {:?}", self.body))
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
    Resp { status, content_type, body: String::from_utf8_lossy(&bytes).to_string() }
}

async fn post(app: &Router, body: &Value) -> Resp {
    post_bytes(app, &body.to_string()).await
}

/// NDJSON のフレーミングを厳密に検査して分解する。
fn ndjson_strict(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(body.ends_with('\n'), "末尾が改行でない: {body:?}");
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "空行が混ざっている: {body:?}"
    );
    // 最終行の後ろにバイトが無いこと (行長 + 改行の合計 = 本文長)。
    let framed: usize = body.lines().map(|l| l.len() + 1).sum();
    assert_eq!(framed, body.len(), "最終行の後ろに余分なバイトがある: {body:?}");
    body.lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

/// 非 raw の baseline 本文 (system 無し)。
fn gen_body(stream: Option<bool>) -> Value {
    let mut v = json!({
        "model": MODEL,
        "prompt": "hello",
        "options": {"temperature": 0, "num_predict": 3},
    });
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

/// ストリーム本文から中間行の `response` を連結する。
fn join_deltas(lines: &[Value]) -> String {
    lines
        .iter()
        .take(lines.len() - 1)
        .map(|l| {
            assert_eq!(l["done"], false, "中間行が done:true: {l}");
            l["response"]
                .as_str()
                .unwrap_or_else(|| panic!("response が文字列でない: {l}"))
        })
        .collect()
}

fn keys(v: &Value) -> BTreeSet<String> {
    v.as_object()
        .unwrap_or_else(|| panic!("object でない: {v}"))
        .keys()
        .cloned()
        .collect()
}

fn keyset(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// 400 の Ollama 封筒 (`{"error": "..."}` の 1 キーだけ) を検査する。
fn assert_400(r: &Resp, label: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{label} content-type = {}",
        r.content_type
    );
    let v = r.json();
    assert_eq!(
        v.as_object().map(|o| o.len()),
        Some(1),
        "{label} 封筒に余計なキー: {v}"
    );
    assert!(!r.error_message().is_empty(), "{label}");
}

// ---------------------------------------------------------------------------
// 1. context: []int として型検証し、受理して無視する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn context_arrays_are_accepted_and_ignored() {
    let app = test_app();

    for stream in [false, true] {
        let mut base_body = gen_body(Some(stream));
        base_body["options"]["num_predict"] = json!(3);
        let base = post(&app, &base_body).await;
        assert_eq!(base.status, StatusCode::OK, "base: {}", base.body);
        let (base_final, base_text) = if stream {
            let lines = ndjson_strict(&base.body);
            (lines.last().unwrap().clone(), join_deltas(&lines))
        } else {
            let v = base.json();
            let text = v["response"].as_str().unwrap().to_string();
            (v, text)
        };

        let big: Vec<i64> = (0..4096).collect();
        for (ctx, label) in [
            (json!([1, 2, 3, 4]), "ids"),
            (json!([]), "empty"),
            (json!([0]), "zero"),
            (json!([-1, 2]), "negative"),
            (json!([1, 1, 2]), "duplicates"),
            (Value::Null, "null"),
            (json!(big), "4096 ids"),
        ] {
            let mut body = gen_body(Some(stream));
            body["options"]["num_predict"] = json!(3);
            body["context"] = ctx.clone();
            let r = post(&app, &body).await;
            assert_eq!(r.status, StatusCode::OK, "context = {label} stream = {stream}: {}", r.body);

            let (final_line, text) = if stream {
                let lines = ndjson_strict(&r.body);
                (lines.last().unwrap().clone(), join_deltas(&lines))
            } else {
                let v = r.json();
                let text = v["response"].as_str().unwrap().to_string();
                (v, text)
            };
            assert_eq!(text, base_text, "context = {label} stream = {stream} が本文を変えた");
            assert_eq!(
                final_line["prompt_eval_count"], base_final["prompt_eval_count"],
                "context = {label} stream = {stream} がプロンプトを変えた: {final_line}"
            );
            assert_eq!(
                final_line["eval_count"], base_final["eval_count"],
                "context = {label} stream = {stream}: {final_line}"
            );
            assert_eq!(
                final_line["done_reason"], base_final["done_reason"],
                "context = {label} stream = {stream}: {final_line}"
            );
            // 応答側 context は出さない (トークン id を偽装しない)。
            assert!(
                final_line.get("context").is_none(),
                "context = {label} stream = {stream} の応答に context: {final_line}"
            );
        }
    }
}

#[tokio::test]
async fn context_wrong_types_are_400() {
    let app = test_app();

    for (ctx, label) in [
        (json!("1,2,3"), "string"),
        (json!({"tokens": [1, 2]}), "object"),
        (json!([1, "2"]), "string element"),
        (json!([1.5]), "float element"),
        (json!(true), "bool"),
        (json!(7), "number"),
    ] {
        let mut body = gen_body(Some(false));
        body["context"] = ctx.clone();
        let r = post(&app, &body).await;
        assert_400(&r, &format!("context = {label}"));
        assert!(
            r.error_message().starts_with("invalid request body:"),
            "context = {label}: {}",
            r.error_message()
        );
    }
}

#[tokio::test]
async fn context_without_prompt_is_still_400() {
    let app = test_app();

    // engine はトークン id を公開しないので、context だけでは継続生成できない。
    // (Ollama 本体は context から続けられる。この差は docs/API_COMPAT.md に記載。)
    for body in [
        json!({"model": MODEL, "prompt": "", "context": [1, 2, 3]}),
        json!({"model": MODEL, "context": [1, 2, 3], "stream": false}),
        json!({"model": MODEL, "prompt": Value::Null, "context": [1, 2, 3], "raw": true}),
    ] {
        let r = post(&app, &body).await;
        assert_400(&r, &format!("body = {body}"));
        assert!(
            r.error_message().contains("prompt"),
            "body = {body}: {}",
            r.error_message()
        );
    }

    // prompt があれば context と共存できる。
    let mut body = gen_body(Some(false));
    body["context"] = json!([1, 2, 3]);
    let r = post(&app, &body).await;
    assert_eq!(r.status, StatusCode::OK, "body = {}", r.body);
    assert_eq!(r.json()["done"], true, "{}", r.body);
}

// ---------------------------------------------------------------------------
// 2. template / suffix: string として型検証し、受理して無視する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn template_and_suffix_are_accepted_and_ignored() {
    let app = test_app();

    for stream in [false, true] {
        let mut base_body = gen_body(Some(stream));
        base_body["options"]["num_predict"] = json!(3);
        let base = post(&app, &base_body).await;
        assert_eq!(base.status, StatusCode::OK, "base: {}", base.body);
        let (base_final, base_text) = if stream {
            let lines = ndjson_strict(&base.body);
            (lines.last().unwrap().clone(), join_deltas(&lines))
        } else {
            let v = base.json();
            let text = v["response"].as_str().unwrap().to_string();
            (v, text)
        };

        let long_template = "{{ .System }}\n{{ .Prompt }}".repeat(512);
        for (field, value, label) in [
            ("template", json!("{{ .Prompt }}"), "prompt only"),
            ("template", json!(""), "empty"),
            ("template", json!(long_template.clone()), "16 KiB"),
            ("template", Value::Null, "null"),
            ("suffix", json!("END"), "END"),
            ("suffix", json!(""), "empty"),
            ("suffix", json!("</suffix>\n終わり"), "multibyte"),
            ("suffix", Value::Null, "null"),
        ] {
            let mut body = gen_body(Some(stream));
            body["options"]["num_predict"] = json!(3);
            body[field] = value.clone();
            let r = post(&app, &body).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{field} = {label} stream = {stream}: {}",
                r.body
            );
            let (final_line, text) = if stream {
                let lines = ndjson_strict(&r.body);
                (lines.last().unwrap().clone(), join_deltas(&lines))
            } else {
                let v = r.json();
                let text = v["response"].as_str().unwrap().to_string();
                (v, text)
            };
            assert_eq!(
                text, base_text,
                "{field} = {label} stream = {stream} が本文を変えた (template 上書き / FIM が効いた)"
            );
            assert_eq!(
                final_line["prompt_eval_count"], base_final["prompt_eval_count"],
                "{field} = {label} stream = {stream} がプロンプトを変えた: {final_line}"
            );
            assert_eq!(
                final_line["eval_count"], base_final["eval_count"],
                "{field} = {label} stream = {stream}: {final_line}"
            );
            // template は応答に現れない (echo しない)。
            assert!(
                !r.body.contains(".Prompt"),
                "{field} = {label} stream = {stream} の応答に template が漏れた: {}",
                r.body
            );
        }
    }
}

#[tokio::test]
async fn template_and_suffix_wrong_types_are_400() {
    let app = test_app();

    for (field, value, label) in [
        ("template", json!({"template": "x"}), "object"),
        ("template", json!(42), "number"),
        ("template", json!(["{{ .Prompt }}"]), "array"),
        ("template", json!(true), "bool"),
        ("suffix", json!({"text": "x"}), "object"),
        ("suffix", json!(5), "number"),
        ("suffix", json!(["END"]), "array"),
        ("suffix", json!(false), "bool"),
    ] {
        let mut body = gen_body(Some(false));
        body[field] = value.clone();
        let r = post(&app, &body).await;
        assert_400(&r, &format!("{field} = {label}"));
    }
}

// ---------------------------------------------------------------------------
// 3. system: stream / 非 stream で一致し、raw では無視される
// ---------------------------------------------------------------------------

#[tokio::test]
async fn system_forms_agree_between_stream_and_non_stream() {
    let app = test_app();

    let no_system = post(&app, &gen_body(Some(false))).await;
    assert_eq!(no_system.status, StatusCode::OK, "{}", no_system.body);
    let no_system = no_system.json();
    let base_prompt = no_system["prompt_eval_count"].as_u64().unwrap();

    let long_system = "word ".repeat(100);
    for (system, label) in [
        (Value::Null, "null"),
        (json!(""), "empty"),
        (json!("   "), "whitespace"),
        (json!("You are a test."), "plain"),
        (json!("あなたはテストです。"), "multibyte"),
        (json!(long_system), "100 words"),
    ] {
        let mut non_body = gen_body(Some(false));
        non_body["system"] = system.clone();
        let non = post(&app, &non_body).await;
        assert_eq!(non.status, StatusCode::OK, "system = {label}: {}", non.body);
        let non = non.json();

        let mut stream_body = gen_body(Some(true));
        stream_body["system"] = system.clone();
        let stream = post(&app, &stream_body).await;
        assert_eq!(stream.status, StatusCode::OK, "system = {label}: {}", stream.body);
        let lines = ndjson_strict(&stream.body);
        let last = lines.last().unwrap().clone();
        let text = join_deltas(&lines);

        assert_eq!(text, non["response"], "system = {label}: 本文が stream と違う");
        assert_eq!(
            last["prompt_eval_count"], non["prompt_eval_count"],
            "system = {label}: prompt_eval_count が stream と違う: {last} vs {non}"
        );
        assert_eq!(last["eval_count"], non["eval_count"], "system = {label}: {last} vs {non}");
        assert_eq!(last["done_reason"], non["done_reason"], "system = {label}: {last} vs {non}");

        // 空 system は未指定と同じ。意味のある system はプロンプトを伸ばす。
        let prompt = non["prompt_eval_count"].as_u64().unwrap();
        if label == "empty" || label == "null" {
            assert_eq!(prompt, base_prompt, "system = {label} がプロンプトを変えた");
        }
        if label == "plain" || label == "multibyte" || label == "100 words" {
            assert!(prompt > base_prompt, "system = {label} がプロンプトに載っていない: {prompt}");
        }
    }

    // 型違いは 400 (system は string)。
    for bad in [json!(42), json!(["You are a test."]), json!({"role": "system"})] {
        let mut body = gen_body(Some(false));
        body["system"] = bad.clone();
        let r = post(&app, &body).await;
        assert_400(&r, &format!("system = {bad}"));
    }
}

#[tokio::test]
async fn raw_mode_ignores_system_template_and_suffix() {
    let app = test_app();

    let raw = |extra: Option<(&str, Value)>| {
        let mut v = json!({
            "model": MODEL,
            "prompt": "t0 t1",
            "raw": true,
            "stream": false,
            "options": {"temperature": 0, "num_predict": 3},
        });
        if let Some((k, val)) = extra {
            v[k] = val;
        }
        v
    };

    let base = post(&app, &raw(None)).await;
    assert_eq!(base.status, StatusCode::OK, "{}", base.body);
    let base = base.json();

    for (k, v) in [
        ("system", json!("You are a test.")),
        ("template", json!("{{ .Prompt }}")),
        ("suffix", json!("END")),
        ("context", json!([1, 2, 3])),
    ] {
        for stream in [false, true] {
            let mut body = raw(Some((k, v.clone())));
            body["stream"] = json!(stream);
            let r = post(&app, &body).await;
            assert_eq!(r.status, StatusCode::OK, "{k} stream = {stream}: {}", r.body);
            let (final_line, text) = if stream {
                let lines = ndjson_strict(&r.body);
                let text = join_deltas(&lines);
                (lines.last().unwrap().clone(), text)
            } else {
                let v = r.json();
                let text = v["response"].as_str().unwrap().to_string();
                (v, text)
            };
            assert_eq!(
                final_line["prompt_eval_count"], base["prompt_eval_count"],
                "raw が {k} をプロンプトに載せた"
            );
            assert_eq!(final_line["eval_count"], base["eval_count"], "raw {k}: {final_line}");
            assert_eq!(text, base["response"], "raw {k} が本文を変えた");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. NDJSON 最終行のフィールド集合
// ---------------------------------------------------------------------------

#[tokio::test]
async fn final_chunk_field_set_matches_non_stream() {
    let app = test_app();

    const DONE_FIELDS: [&str; 11] = [
        "model",
        "created_at",
        "response",
        "done",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ];

    for (label, mut body) in [
        ("chat", gen_body(Some(true))),
        (
            "raw",
            json!({
                "model": MODEL,
                "prompt": "t0 t1",
                "raw": true,
                "options": {"temperature": 0, "num_predict": 3},
                "stream": true,
            }),
        ),
    ] {
        body["options"]["num_predict"] = json!(3);
        let stream = post(&app, &body).await;
        assert_eq!(stream.status, StatusCode::OK, "{label}: {}", stream.body);
        let lines = ndjson_strict(&stream.body);
        assert!(lines.len() >= 2, "{label}: 行が少なすぎる: {lines:?}");

        // 中間行は 4 キーだけ (done 系や message を混ぜない)。
        for (i, l) in lines.iter().take(lines.len() - 1).enumerate() {
            assert_eq!(
                keys(l),
                keyset(&["model", "created_at", "response", "done"]),
                "{label} line {i}: {l}"
            );
            assert_eq!(l["model"], MODEL, "{label} line {i}");
            assert!(l["created_at"].is_string(), "{label} line {i}");
            assert!(l["response"].is_string(), "{label} line {i}");
        }

        let last = lines.last().unwrap();
        assert_eq!(keys(last), keyset(&DONE_FIELDS), "{label} 最終行のキー: {last}");
        assert_eq!(last["done"], true, "{label}: {last}");
        assert_eq!(last["response"], "", "{label} 最終行の response: {last}");
        assert_eq!(last["model"], MODEL, "{label}: {last}");
        assert!(last["created_at"].is_string(), "{label}: {last}");
        for k in [
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
        ] {
            assert!(last[k].is_u64(), "{label}: {k} が非負整数でない: {last}");
        }
        assert_eq!(last["load_duration"], 0, "{label}: {last}");
        assert_eq!(last["prompt_eval_duration"], 0, "{label}: {last}");
        assert_eq!(
            last["total_duration"], last["eval_duration"],
            "{label}: eval_duration は総時間の近似: {last}"
        );
        let reason = last["done_reason"].as_str().unwrap();
        assert!(reason == "stop" || reason == "length", "{label}: {last}");
        // 中間行の連結本文の長さは eval_count と独立 (トークン数 ≠ バイト数)。
        assert!(
            last.get("message").is_none(),
            "{label} 最終行に chat の message: {last}"
        );
        assert!(last.get("context").is_none(), "{label} 最終行に context: {last}");

        // 非ストリームは同じ 11 キー (差分は response の中身だけ)。
        let mut non_body = body.clone();
        non_body["stream"] = json!(false);
        let non = post(&app, &non_body).await;
        assert_eq!(non.status, StatusCode::OK, "{label} 非ストリーム: {}", non.body);
        let non = non.json();
        assert_eq!(keys(&non), keyset(&DONE_FIELDS), "{label} 非ストリームのキー: {non}");
        assert_eq!(non["done"], true, "{label}: {non}");
        assert!(non.get("message").is_none(), "{label} 非ストリームに message: {non}");
        assert!(!non["response"].as_str().unwrap().is_empty(), "{label}: {non}");
        assert_eq!(non["eval_count"], last["eval_count"], "{label}: {non} vs {last}");
        assert_eq!(
            non["prompt_eval_count"], last["prompt_eval_count"],
            "{label}: {non} vs {last}"
        );
        assert_eq!(non["done_reason"], last["done_reason"], "{label}: {non} vs {last}");
    }
}

// ---------------------------------------------------------------------------
// 5. ストリームの閉じ方 (最終行の直後で終わる)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_closes_immediately_after_final_line() {
    let app = test_app();

    // num_predict = n なら中間行 n 本 + 最終行 1 本。
    for n in [1u64, 2, 3, 5] {
        let mut body = gen_body(Some(true));
        body["options"]["num_predict"] = json!(n);
        let r = post(&app, &body).await;
        assert_eq!(r.status, StatusCode::OK, "n = {n}: {}", r.body);
        let lines = ndjson_strict(&r.body);
        assert_eq!(lines.len() as u64, n + 1, "n = {n}: 行数が違う: {lines:?}");

        let last = lines.last().unwrap();
        assert_eq!(last["done"], true, "n = {n}: {last}");
        assert_eq!(last["eval_count"], n, "n = {n}: {last}");
        assert_eq!(last["done_reason"], "length", "n = {n}: {last}");
        assert!(!join_deltas(&lines).is_empty(), "n = {n}: 本文が空");
        // done:true は最終行だけ。
        let done_lines = lines.iter().filter(|l| l["done"] == true).count();
        assert_eq!(done_lines, 1, "n = {n}: {lines:?}");
        // 最終行の改行で本文が終わる (ndjson_strict が後続バイト無しを検査)。
        assert!(r.body.ends_with("}\n"), "n = {n}: {:?}", r.body);
    }

    // EOS で止まる場合も、最終行の直後で閉じる。EOS トークンは engine が
    // `output_tokens` (= eval_count) に数えるが delta としては流さないので、
    // eval_count は中間行数より 1 多い (全プロトコル共通の engine の数え方)。
    let mut body = gen_body(Some(true));
    body["options"]["num_predict"] = json!(64);
    let r = post(&app, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    let lines = ndjson_strict(&r.body);
    let last = lines.last().unwrap();
    assert_eq!(last["done_reason"], "stop", "{last}");
    let deltas = (lines.len() - 1) as u64;
    assert_eq!(
        last["eval_count"].as_u64().unwrap(),
        deltas + 1,
        "EOS は eval_count に含まれ delta には出ない: {lines:?}"
    );

    // stream 未指定は Ollama 既定の true。
    let default = post(&app, &gen_body(None)).await;
    assert_eq!(default.status, StatusCode::OK, "{}", default.body);
    assert!(
        default.content_type.starts_with("application/x-ndjson"),
        "既定の content-type = {}",
        default.content_type
    );
    let explicit = post(&app, &gen_body(Some(true))).await;
    let (d_lines, e_lines) = (ndjson_strict(&default.body), ndjson_strict(&explicit.body));
    assert_eq!(d_lines.len(), e_lines.len(), "stream 未指定と true の行数が違う");
    assert_eq!(join_deltas(&d_lines), join_deltas(&e_lines), "stream 未指定と true の本文が違う");
    for k in ["done", "done_reason", "prompt_eval_count", "eval_count", "response"] {
        assert_eq!(
            d_lines.last().unwrap()[k],
            e_lines.last().unwrap()[k],
            "stream 未指定と true の {k} が違う"
        );
    }

    // stream: false は NDJSON ではない (1 オブジェクト、改行 1 個まで)。
    let non = post(&app, &gen_body(Some(false))).await;
    assert_eq!(non.status, StatusCode::OK, "{}", non.body);
    assert!(
        non.content_type.starts_with("application/json"),
        "非ストリームの content-type = {}",
        non.content_type
    );
    assert_eq!(non.body.lines().count(), 1, "非ストリーム本文 = {:?}", non.body);
    assert!(!non.body.ends_with("\n\n"), "非ストリームに余分な改行: {:?}", non.body);
}
