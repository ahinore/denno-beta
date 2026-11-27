//! task 1841: Ollama `/api/chat` / `/api/generate` の NDJSON フレーミング・
//! `options` 境界・keep_alive 監査。
//!
//! 対象実装: `crates/denno-server/src/ollama.rs` の `OllamaOptions` /
//! `build_params` / `normalize_stop` / `NdjsonStream` / `final_line` /
//! `done_fields` / `chat` / `generate`。
//!
//! 固定する契約:
//!
//! - ストリーミング応答は `Content-Type: application/x-ndjson`。全行が単体で
//!   有効な JSON で、各行は `\n` で終端される (空行なし・最終行も改行あり)。
//! - `done: true` は最終行だけ。最終行は `done_reason` と duration / eval 系の
//!   数値フィールドを持つ。最終行の本文 (`message.content` / `response`) は空。
//! - 全行の本文を連結すると非ストリーミング本文と一致し、トークン数
//!   (`prompt_eval_count` / `eval_count`) も一致する。
//! - マルチバイト UTF-8 は分割されずに復元でき、本文中の改行 (`\n`) は
//!   JSON 文字列内のエスケープとして現れ、行数を壊さない。
//! - `options` の境界: `temperature` / `top_p` の非有限は 400、`num_predict` は
//!   正値のみ採用、`stop` は文字列 or 文字列配列のみ、`top_k` / `seed` は
//!   docs/api.md のとおり未知キーとして受理して無視する (400 にしない)。
//! - 壊れた JSON / 型違いは Ollama 封筒 `{"error": "<string>"}` (キーは error のみ)
//!   で返り、panic しない (後続の正常要求も通る)。
//! - `keep_alive` は任意の形 (文字列 / 整数 / null / object / 配列 / bool) を
//!   受理して無視する。
//!
//! dummy モデル + dummy / tool トークナイザで決定的。sleep 無し。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, tool_tokenizer, DummyModel, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

/// TOOL_VOCAB の piece → id。
fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn state_app(engine: Engine) -> Router {
    state_app_with_key(engine, None)
}

fn state_app_with_key(engine: Engine, api_key: Option<&str>) -> Router {
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

/// スクリプト再生モデル (`tool_tokenizer`)。呼び出しごとに新しい Engine を作る
/// (ScriptModel は forward 回数を数えるので、要求間で状態を共有しない)。
fn script_app(script: &[&str]) -> Router {
    let ids: Vec<u32> = script.iter().map(|p| tid(p)).collect();
    let model = ScriptModel::new(ids, tid("t1"));
    state_app(Engine::from_parts(
        Box::new(model),
        tool_tokenizer().unwrap(),
        MODEL,
        None,
    ))
}

/// 通常のダミーモデル (`dummy_tokenizer`)。
fn dummy_app() -> Router {
    state_app(Engine::from_parts(
        Box::new(DummyModel),
        dummy_tokenizer().unwrap(),
        MODEL,
        None,
    ))
}

struct Resp {
    status: StatusCode,
    content_type: String,
    /// 生バイト (UTF-8 妥当性の検査に使う)。
    bytes: Vec<u8>,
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
        let obj = v.as_object().unwrap_or_else(|| panic!("error 本文が object でない: {v}"));
        assert_eq!(obj.len(), 1, "error 以外のキーが混ざっている: {v}");
        v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error が文字列でない: {v}"))
            .to_string()
    }
}

async fn post_bytes(app: &Router, uri: &str, body: &str) -> Resp {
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
    let bytes = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    let body = String::from_utf8_lossy(&bytes).to_string();
    Resp { status, content_type, bytes, body }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    post_bytes(app, uri, &body.to_string()).await
}

/// NDJSON を厳密に分解する。
///
/// - 空でない / 最終行が `\n` で終わる / 空行が無い / 各行が単体 JSON
fn ndjson_strict(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(body.ends_with('\n'), "末尾が改行でない: {body:?}");
    assert!(!body.ends_with("\n\n"), "末尾に空行がある: {body:?}");
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "空行が混ざっている: {body:?}"
    );
    body.lines()
        .map(|l| {
            assert!(!l.is_empty(), "空行がある: {body:?}");
            assert!(l.starts_with('{'), "行が JSON object で始まらない: {l:?}");
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

fn text_of(uri: &str, v: &Value) -> String {
    let t = if uri == "/api/chat" {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    };
    t.unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}")).to_string()
}

fn chat_body(stream: Option<bool>, options: Value) -> Value {
    let mut v = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "options": options,
    });
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

fn generate_body(stream: Option<bool>, options: Value) -> Value {
    let mut v = json!({
        "model": MODEL,
        "prompt": "hello",
        "options": options,
    });
    if let Some(s) = stream {
        v["stream"] = json!(s);
    }
    v
}

fn body_for(uri: &str, stream: Option<bool>, options: Value) -> Value {
    if uri == "/api/chat" {
        chat_body(stream, options)
    } else {
        generate_body(stream, options)
    }
}

const URIS: [&str; 2] = ["/api/chat", "/api/generate"];

fn assert_400(r: &Resp, uri: &str, needles: &[&str]) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{uri} の 400 が JSON でない: {}",
        r.content_type
    );
    let msg = r.error_message();
    for n in needles {
        assert!(msg.contains(n), "{uri} の error に {n:?} が無い: {msg}");
    }
}

/// 400 + Ollama 封筒 (`error` キーだけ) を検査する。メッセージ本文は実装依存
/// (serde の型エラーはフィールド名を含まない) なので、ここでは封筒だけを見る。
fn assert_400_envelope(r: &Resp, uri: &str) {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{uri} の 400 が JSON でない: {}",
        r.content_type
    );
    let msg = r.error_message();
    assert!(!msg.is_empty(), "{uri}: error が空");
}

fn assert_ok_json(r: &Resp, uri: &str) {
    assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{uri} の非ストリーム応答が JSON でない: {}",
        r.content_type
    );
}

// ---------------------------------------------------------------------------
// 1. NDJSON フレーミング
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ndjson_framing_and_done_summary_match_non_stream() {
    for uri in URIS {
        // ストリーム (stream 未指定 = Ollama 既定の true)
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r = post(&app, uri, &body_for(uri, None, json!({"temperature": 0}))).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        assert!(
            r.content_type.starts_with("application/x-ndjson"),
            "{uri} の Content-Type が NDJSON でない: {}",
            r.content_type
        );
        let lines = ndjson_strict(&r.body);
        assert!(lines.len() >= 2, "{uri}: フレーム数が 1 本だけ: {:?}", r.body);

        // done: true は最終行だけ。
        let (last, head) = lines.split_last().unwrap();
        assert_eq!(last["done"], json!(true), "{uri} の最終行: {last}");
        for (i, l) in head.iter().enumerate() {
            assert_eq!(l["done"], json!(false), "{uri} の {i} 行目が done=true: {l}");
        }
        // 最終行の本文は空 (本文は途中のフレームにある)。
        assert_eq!(text_of(uri, last), "", "{uri} の最終行に本文が残っている: {last}");
        // 最終行の必須サマリ。
        let reason = last["done_reason"]
            .as_str()
            .unwrap_or_else(|| panic!("{uri}: done_reason が文字列でない: {last}"));
        assert!(reason == "stop" || reason == "length", "{uri}: done_reason = {reason}");
        for k in [
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
        ] {
            assert!(
                last[k].is_u64(),
                "{uri}: 最終行の {k} が非負整数でない: {last}"
            );
        }
        assert!(last["eval_count"].as_u64().unwrap() > 0, "{uri}: eval_count = 0");
        // 全フレームに model / created_at が入っている。
        for l in &lines {
            assert_eq!(l["model"], json!(MODEL), "{uri}: model 欠落: {l}");
            assert!(l["created_at"].is_string(), "{uri}: created_at 欠落: {l}");
        }

        let streamed: String = head.iter().map(|l| text_of(uri, l)).collect();

        // 非ストリーム (stream: false) と本文・トークン数が一致する。
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r2 = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0}))).await;
        assert_ok_json(&r2, uri);
        let v2 = r2.json();
        assert_eq!(v2["done"], json!(true), "{uri}: {v2}");
        assert_eq!(v2["done_reason"], last["done_reason"], "{uri}: {v2}");
        assert_eq!(text_of(uri, &v2), streamed, "{uri}: 連結本文が非ストリームと違う");
        assert_eq!(
            v2["eval_count"], last["eval_count"],
            "{uri}: eval_count が不一致"
        );
        assert_eq!(
            v2["prompt_eval_count"], last["prompt_eval_count"],
            "{uri}: prompt_eval_count が不一致"
        );
        if uri == "/api/chat" {
            assert_eq!(v2["message"]["role"], json!("assistant"), "{uri}: {v2}");
        }
        assert!(
            !streamed.is_empty(),
            "{uri}: 本文が空 (ダミーモデルは 3 トークン吐くはず)"
        );
    }
}

#[tokio::test]
async fn ndjson_multibyte_utf8_and_embedded_newline_keep_framing() {
    // "天" "気" "Ċ"(=\n) "天気" → 本文 "天気\n天気" (マルチバイト + 実改行)
    let expected = "天気\n天気";
    for uri in URIS {
        let app = script_app(&["天", "気", "Ċ", "天気", "eos"]);
        let r = post(&app, uri, &body_for(uri, Some(true), json!({"temperature": 0}))).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        // 生バイトが UTF-8 として妥当 (チャンク境界で文字が割れていない)。
        let raw = std::str::from_utf8(&r.bytes)
            .unwrap_or_else(|e| panic!("{uri}: 応答バイトが不正な UTF-8: {e}"));

        let lines = ndjson_strict(raw);
        let (last, head) = lines.split_last().unwrap();
        assert_eq!(last["done"], json!(true), "{uri}: {last}");
        let got: String = head.iter().map(|l| text_of(uri, l)).collect();
        assert_eq!(got, expected, "{uri}: マルチバイト本文が壊れた: {got:?}");
        // 実改行は JSON 文字列内のエスケープ (\\n) として出る = 物理行が増えない。
        assert!(
            raw.contains("\\n"),
            "{uri}: 改行がエスケープされていない: {raw:?}"
        );
        // 物理行数 = フレーム数 (本文中の改行で行が割れていない)。
        assert_eq!(
            raw.matches('\n').count(),
            lines.len(),
            "{uri}: 本文中の改行がフレーミングを壊した: {raw:?}"
        );
        // 非ストリームでも同じ本文。
        let app = script_app(&["天", "気", "Ċ", "天気", "eos"]);
        let r2 = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0}))).await;
        assert_ok_json(&r2, uri);
        assert_eq!(text_of(uri, &r2.json()), expected, "{uri}: 非ストリーム本文");
    }
}

#[tokio::test]
async fn non_stream_done_fields_are_present_and_typed() {
    for uri in URIS {
        let app = script_app(&["t1", "t2", "eos"]);
        let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0}))).await;
        assert_ok_json(&r, uri);
        let v = r.json();
        assert_eq!(v["done"], json!(true), "{uri}: {v}");
        assert!(v["done_reason"].is_string(), "{uri}: {v}");
        for k in [
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
        ] {
            assert!(v[k].is_u64(), "{uri}: {k} が非負整数でない: {v}");
        }
        assert_eq!(v["load_duration"], json!(0), "{uri}: {v}");
        assert_eq!(v["prompt_eval_duration"], json!(0), "{uri}: {v}");
        assert!(v["eval_count"].as_u64().unwrap() > 0, "{uri}: {v}");
        assert_eq!(v["model"], json!(MODEL), "{uri}: {v}");
        assert!(v["created_at"].is_string(), "{uri}: {v}");
    }
}

// ---------------------------------------------------------------------------
// 2. options 境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn options_temperature_boundaries() {
    for uri in URIS {
        // 有限値は範囲を問わず受理 (Ollama の意味論: <=0 は greedy)。
        for t in [json!(0), json!(-1), json!(0.5), json!(1), json!(2), json!(1e30)] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": t}))).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} temperature={t}: {}", r.body);
        }
        // 非有限 (1e40 は f32 で inf) と型違いは 400。
        // null は「未指定」= 受理 (Option の null は None)。
        let app = script_app(&["t1", "eos"]);
        let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": null}))).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        // 非有限は自前のメッセージで 400。
        let neg = -1e40f64;
        for bad in [json!(1e40), json!(neg)] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": bad}))).await;
            assert_400(&r, uri, &["temperature"]);
        }
        // 型違いも 400 (メッセージは serde の型エラー)。
        let app = script_app(&["t1", "eos"]);
        let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": "0.5"}))).await;
        assert_400_envelope(&r, uri);
    }
}

#[tokio::test]
async fn options_top_p_boundaries() {
    for uri in URIS {
        for p in [json!(0), json!(0.9), json!(1), json!(1.5)] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"top_p": p}))).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} top_p={p}: {}", r.body);
        }
        let neg = -1e40f64;
        for bad in [json!(1e40), json!(neg)] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"top_p": bad}))).await;
            assert_400(&r, uri, &["top_p"]);
        }
        let app = script_app(&["t1", "eos"]);
        let r = post(&app, uri, &body_for(uri, Some(false), json!({"top_p": "0.9"}))).await;
        assert_400_envelope(&r, uri);
    }
}

#[tokio::test]
async fn options_num_predict_boundaries() {
    for uri in URIS {
        // 1 は厳密に効く (1 トークンで length)。
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0, "num_predict": 1}))).await;
        assert_ok_json(&r, uri);
        let v = r.json();
        assert_eq!(v["eval_count"], json!(1), "{uri}: {v}");
        assert_eq!(v["done_reason"], json!("length"), "{uri}: {v}");

        // 0 / 負値 (-1 = 無制限, -2 = context 埋め) は未指定扱い = EOS まで。
        let app = script_app(&["t1", "t2", "eos"]);
        let base = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0}))).await;
        assert_ok_json(&base, uri);
        let base = base.json();
        for n in [json!(0), json!(-1), json!(-2)] {
            let app = script_app(&["t1", "t2", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0, "num_predict": n}))).await;
            assert_ok_json(&r, uri);
            let v = r.json();
            assert_eq!(v["eval_count"], base["eval_count"], "{uri} num_predict={n}: {v}");
            assert_eq!(v["done_reason"], base["done_reason"], "{uri} num_predict={n}: {v}");
        }

        // 上限超えは clamp されて受理 (400 にしない)。
        for n in [json!(4096), json!(100000), json!(i64::MAX)] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0, "num_predict": n}))).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} num_predict={n}: {}", r.body);
        }

        // 非整数・文字列は 400。
        for bad in [json!(1.5), json!("8"), json!([8])] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"num_predict": bad}))).await;
            assert_400_envelope(&r, uri);
        }
    }
}

#[tokio::test]
async fn options_top_k_and_seed_are_accepted_and_ignored() {
    // docs/api.md: `top_k` / `seed` は未知キーとして無視する (400 にしない)。
    // greedy の基準値と同じ本文・同じ eval_count になることを検査する。
    for uri in URIS {
        let app = script_app(&["t1", "t2", "eos"]);
        let base = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0}))).await;
        assert_ok_json(&base, uri);
        let base = base.json();

        let variants = [
            json!({"temperature": 0, "top_k": 0}),
            json!({"temperature": 0, "top_k": 1}),
            json!({"temperature": 0, "top_k": -1}),
            json!({"temperature": 0, "top_k": 4096}),
            json!({"temperature": 0, "top_k": 1.5}),
            json!({"temperature": 0, "top_k": "5"}),
            json!({"temperature": 0, "seed": 0}),
            json!({"temperature": 0, "seed": 42}),
            json!({"temperature": 0, "seed": -7}),
            json!({"temperature": 0, "seed": i64::MAX}),
            json!({"temperature": 0, "seed": i64::MIN}),
            json!({"temperature": 0, "seed": 1.5}),
            json!({"temperature": 0, "seed": "abc"}),
            json!({"temperature": 0, "seed": {"x": 1}}),
            json!({"temperature": 0, "seed": null, "top_k": null}),
        ];
        for opts in variants {
            let app = script_app(&["t1", "t2", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), opts.clone())).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} {opts}: {}", r.body);
            let v = r.json();
            assert_eq!(text_of(uri, &v), text_of(uri, &base), "{uri} {opts}: 本文が変わった");
            assert_eq!(v["eval_count"], base["eval_count"], "{uri} {opts}: eval_count が変わった");
        }
    }
}

#[tokio::test]
async fn options_stop_boundaries_and_effect() {
    for uri in URIS {
        // 受理される形。
        for stop in [
            json!("STOP"),
            json!(["STOP", "END"]),
            json!([""]),
            json!(""),
            json!([]),
            json!(null),
        ] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"stop": stop}))).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} stop={stop}: {}", r.body);
        }
        // 文字列でも文字列配列でもない形は 400。
        for bad in [json!(5), json!([1]), json!({"a": 1}), json!(true)] {
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body_for(uri, Some(false), json!({"stop": bad}))).await;
            assert_400(&r, uri, &["stop"]);
        }

        // 実際に効く: "Tokyo" "Checking." の続きを "Checking." で止める。
        let app = script_app(&["Tokyo", "Checking.", "eos"]);
        let r = post(
            &app,
            uri,
            &body_for(uri, Some(false), json!({"temperature": 0, "stop": ["Checking."]})),
        )
        .await;
        assert_ok_json(&r, uri);
        let v = r.json();
        assert_eq!(text_of(uri, &v), "Tokyo", "{uri}: stop が効いていない: {v}");
        assert_eq!(v["done_reason"], json!("stop"), "{uri}: {v}");
    }
}

#[tokio::test]
async fn options_container_type_errors_are_400() {
    for uri in URIS {
        for bad in [json!([]), json!("x"), json!(5), json!(true)] {
            let mut body = body_for(uri, Some(false), json!({}));
            body["options"] = bad.clone();
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body).await;
            assert_400_envelope(&r, uri);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 壊れた JSON / 型違い (panic しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_bodies_return_ollama_error_without_panic() {
    let bad_bodies = [
        "", "null", "[]", "{", "{\"messages\":", "{\"messages\":\"nope\"}",
        "{\"messages\":[{}]}", "{\"messages\":[{\"role\":1,\"content\":\"x\"}]}",
        "{\"messages\":[]}", "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
        "{\"messages\":[{\"role\":\"user\"}],\"stream\":\"true\"}",
        "{\"messages\":[{\"role\":\"user\"}],\"model\":123}",
    ];
    for uri in URIS {
        for b in bad_bodies {
            let app = script_app(&["t1", "eos"]);
            let r = post_bytes(&app, uri, b).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{uri} body={b:?}: {}",
                r.body
            );
            assert!(
                r.content_type.starts_with("application/json"),
                "{uri} body={b:?}: Content-Type = {}",
                r.content_type
            );
            let msg = r.error_message();
            assert!(!msg.is_empty(), "{uri} body={b:?}: error が空");
        }
        // 失敗の後でも正常要求が通る (状態が壊れていない)。
        let app = script_app(&["t1", "eos"]);
        let _ = post_bytes(&app, uri, "{\"messages\":[{\"role\":\"tool\"}]}").await;
        let r = post(&app, uri, &body_for(uri, Some(false), json!({"temperature": 0}))).await;
        assert_ok_json(&r, uri);
    }
}

#[tokio::test]
async fn unknown_model_returns_404_error_envelope() {
    for uri in URIS {
        let mut body = body_for(uri, Some(true), json!({"temperature": 0}));
        body["model"] = json!("no-such-model");
        let app = script_app(&["t1", "eos"]);
        let r = post(&app, uri, &body).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{uri}: {}", r.body);
        let msg = r.error_message();
        assert!(msg.contains("no-such-model"), "{uri}: {msg}");
        assert!(msg.contains("not found"), "{uri}: {msg}");
    }
}

#[tokio::test]
async fn streaming_request_validation_errors_are_plain_json() {
    // stream: true でも本文検証は先に走り、NDJSON ではなく JSON の 400 を返す。
    for uri in URIS {
        let mut body = body_for(uri, Some(true), json!({"stop": [1]}));
        body["messages"] = json!([{"role": "user", "content": "x"}]);
        let app = script_app(&["t1", "eos"]);
        let r = post(&app, uri, &body).await;
        assert_400(&r, uri, &["stop"]);
    }
}

// ---------------------------------------------------------------------------
// 4. keep_alive
// ---------------------------------------------------------------------------

#[tokio::test]
async fn keep_alive_accepts_every_shape() {
    for uri in URIS {
        for ka in [
            json!("5m"),
            json!("0"),
            json!(0),
            json!(300),
            json!(-1),
            json!(null),
            json!({"refresh": "5m"}),
            json!([1, 2]),
            json!(true),
        ] {
            let mut body = body_for(uri, Some(false), json!({"temperature": 0}));
            body["keep_alive"] = ka.clone();
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} keep_alive={ka}: {}", r.body);
            // ストリーミングでも受理される。
            let mut body = body_for(uri, Some(true), json!({"temperature": 0}));
            body["keep_alive"] = ka.clone();
            let app = script_app(&["t1", "eos"]);
            let r = post(&app, uri, &body).await;
            assert_eq!(r.status, StatusCode::OK, "{uri} stream keep_alive={ka}: {}", r.body);
            let lines = ndjson_strict(&r.body);
            assert_eq!(lines.last().unwrap()["done"], json!(true), "{uri}: {ka}");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 空出力のフレーミング (本文フレームが無くても最終行だけは出る)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_output_streams_only_final_frame() {
    for uri in URIS {
        // いきなり EOS → 本文フレーム 0 本。
        let app = script_app(&["eos"]);
        let r = post(&app, uri, &body_for(uri, Some(true), json!({"temperature": 0}))).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        let lines = ndjson_strict(&r.body);
        assert_eq!(lines.len(), 1, "{uri}: 本文フレームが出た: {:?}", r.body);
        assert_eq!(lines[0]["done"], json!(true), "{uri}: {}", lines[0]);
        assert_eq!(text_of(uri, &lines[0]), "", "{uri}: {}", lines[0]);
        // 即 EOS の 1 トークンは engine が output_tokens に数える (本文は空)。
        assert!(
            lines[0]["eval_count"].as_u64().unwrap() <= 1,
            "{uri}: {}",
            lines[0]
        );
    }
}

// ---------------------------------------------------------------------------
// 6. ダミーモデル (chat template 経由) でも同じフレーミング不変条件
// ---------------------------------------------------------------------------

#[tokio::test]
async fn dummy_model_stream_framing_invariants() {
    for uri in URIS {
        let app = dummy_app();
        let r = post(&app, uri, &body_for(uri, Some(true), json!({"temperature": 0, "num_predict": 4}))).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        assert!(r.content_type.starts_with("application/x-ndjson"), "{uri}");
        let lines = ndjson_strict(&r.body);
        let (last, head) = lines.split_last().unwrap();
        assert_eq!(last["done"], json!(true), "{uri}: {last}");
        assert!(head.iter().all(|l| l["done"] == json!(false)), "{uri}");
        assert!(last["eval_count"].as_u64().unwrap() <= 4, "{uri}: {last}");
        let joined: String = head.iter().map(|l| text_of(uri, l)).collect();
        assert!(!joined.is_empty(), "{uri}: 本文が空");
    }
}

// ---------------------------------------------------------------------------
// 7. /api/generate raw 経路のフレーミング (chat template を通さない別経路)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn generate_raw_mode_has_same_framing_contract() {
    // raw: true のストリーミング。
    let app = script_app(&["t1", "t2", "eos"]);
    let mut body = generate_body(Some(true), json!({"temperature": 0}));
    body["raw"] = json!(true);
    let r = post(&app, "/api/generate", &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert!(r.content_type.starts_with("application/x-ndjson"), "{}", r.content_type);
    let lines = ndjson_strict(&r.body);
    let (last, head) = lines.split_last().unwrap();
    assert_eq!(last["done"], json!(true), "{last}");
    assert!(head.iter().all(|l| l["done"] == json!(false)), "{:?}", r.body);
    assert_eq!(last["response"], json!(""), "{last}");
    assert!(last["done_reason"].is_string(), "{last}");
    for k in ["total_duration", "eval_count", "prompt_eval_count", "eval_duration"] {
        assert!(last[k].is_u64(), "{k}: {last}");
    }
    let streamed: String = head.iter().map(|l| text_of("/api/generate", l)).collect();
    assert!(!streamed.is_empty(), "raw ストリーム本文が空");

    // raw: true の非ストリーミングは同じ本文 + done サマリ。
    let app = script_app(&["t1", "t2", "eos"]);
    let mut body = generate_body(Some(false), json!({"temperature": 0}));
    body["raw"] = json!(true);
    let r2 = post(&app, "/api/generate", &body).await;
    assert_ok_json(&r2, "/api/generate");
    let v2 = r2.json();
    assert_eq!(v2["done"], json!(true), "{v2}");
    assert_eq!(text_of("/api/generate", &v2), streamed, "raw: 本文が不一致");
    assert_eq!(v2["eval_count"], last["eval_count"], "raw: eval_count が不一致");
}

// ---------------------------------------------------------------------------
// 8. 認証 (Ollama 封筒) — キー未提示は 401、提示時はストリームも通る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_errors_use_ollama_envelope_and_key_unlocks_stream() {
    for uri in URIS {
        let engine = || {
            Engine::from_parts(
                Box::new(ScriptModel::new(vec![tid("t1"), tid("eos")], tid("t1"))),
                tool_tokenizer().unwrap(),
                MODEL,
                None,
            )
        };
        // キー無し → 401 + {"error": "..."}。
        let app = state_app_with_key(engine(), Some("secret"));
        let r = post(&app, uri, &body_for(uri, Some(true), json!({"temperature": 0}))).await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{uri}: {}", r.body);
        assert!(r.content_type.starts_with("application/json"), "{uri}: {}", r.content_type);
        assert!(!r.error_message().is_empty(), "{uri}: error が空");

        // 誤ったキー → 401。
        let app = state_app_with_key(engine(), Some("secret"));
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::AUTHORIZATION, "Bearer wrong")
            .body(Body::from(body_for(uri, Some(true), json!({"temperature": 0})).to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{uri}");

        // 正しいキー → NDJSON が最後まで流れる。
        let app = state_app_with_key(engine(), Some("secret"));
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::AUTHORIZATION, "Bearer secret")
            .body(Body::from(body_for(uri, Some(true), json!({"temperature": 0})).to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{uri}");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8_lossy(&bytes).to_string();
        let lines = ndjson_strict(&text);
        assert_eq!(lines.last().unwrap()["done"], json!(true), "{uri}: {text}");
    }
}
