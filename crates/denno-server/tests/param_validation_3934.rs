//! task 3934: 生成パラメータの検証・優先順位契約を 5 経路で固定する。
//!
//! 対象経路:
//! - OpenAI: `/v1/chat/completions`, `/v1/completions`
//! - Anthropic: `/v1/messages`
//! - Ollama: `/api/chat`, `/api/generate`
//!
//! このファイルは「今の実装がどう振る舞うか」を経路ごとに 1 か所へ集約し、
//! 範囲外・型違い・競合フィールド・空/異常メッセージが
//! **panic も 500 も起こさず**、決定的な 4xx か文書化された受理 (200) に
//! なることを固定する。各セルで HTTP ステータス・プロトコル固有の
//! エラー封筒・`error.param` (OpenAI のみ)・主要な文言を検証する。
//!
//! 既存テストとの役割分担 (重複する契約はここでは再掲しない):
//! - 経路横断の engine 設定パリティ: `sampling_param_parity_3739.rs`
//! - Anthropic の f32 溢れ受理 (1e39) の詳細: `anthropic_temp_topp_edge_2449.rs`
//! - OpenAI の seed 決定性: `openai_seed_986.rs` / `openai_seed_determ_edge_2469.rs`
//! - 旧 completions の範囲: `openai_completions_edges_3016.rs`
//!
//! 意図的に経路差を残している点 (このテストで「そうなっている」を固定する):
//! - `max_tokens` / `max_completion_tokens` は **`max_tokens` 優先**。
//!   両方指定時は `max_completion_tokens` を無視する (OpenAI / Anthropic)。
//! - Anthropic は `temperature` / `top_p` の範囲検証をしない (負値・>1・
//!   f32 溢れも 200)。Ollama は有限性だけ検証し範囲は拒否しない。
//!   OpenAI だけが `temperature` 0..=2 / `top_p` (0,1] を 400 で弾く。
//! - `top_k` / `min_p` / `repeat_penalty` は OpenAI に無く、Ollama の
//!   `options` でも未知キーとして無視される (docs/api.md の Ollama 節)。
//!   Anthropic だけが `top_k` を型検証し、`repetition_penalty` の有限性を見る。
//! - Ollama の `num_predict <= 0` は「未指定」= 既定 1024 (0 トークン生成ではない)。
//! - OpenAI の `stop` 配列は非文字列要素を黙って落とす。Ollama の
//!   `options.stop` 配列は非文字列要素を 400 にする (実装差を固定)。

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

const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";
const ANTH: &str = "/v1/messages";
const OL_CHAT: &str = "/api/chat";
const OL_GEN: &str = "/api/generate";

const MODEL: &str = "denno-test";

/// 実モデルを積まないダミー engine で router を組む。
fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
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
    let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

/// OpenAI 形式の 400 封筒を検証し、`error.param` を返す。
fn assert_oa_error(
    status: StatusCode,
    v: &Value,
    expected_param: Option<&str>,
    msg: &str,
) -> String {
    assert_eq!(status, StatusCode::BAD_REQUEST, "v = {v}");
    let err = &v["error"];
    assert!(err.is_object(), "OpenAI 封筒でない: {v}");
    assert_eq!(err["type"], "invalid_request_error", "v = {v}");
    assert!(err["code"].is_null(), "code は null 固定: {v}");
    assert_eq!(
        err["param"].as_str(),
        expected_param,
        "error.param 不一致: {v}"
    );
    let m = err["message"]
        .as_str()
        .unwrap_or_else(|| panic!("message が文字列でない: {v}"));
    assert!(m.contains(msg), "message {m:?} に {msg:?} が無い");
    m.to_string()
}

/// Anthropic 形式の 400 封筒 (`{"type":"error","error":{type,message}}`)。
fn assert_anth_error(status: StatusCode, v: &Value, msg: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "v = {v}");
    assert_eq!(v["type"], "error", "v = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "v = {v}");
    let m = v["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("message が文字列でない: {v}"));
    assert!(m.contains(msg), "message {m:?} に {msg:?} が無い");
}

/// Ollama 形式の 400 封筒 (`{"error":"..."}` のみ)。
fn assert_ollama_error(status: StatusCode, v: &Value, msg: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "v = {v}");
    let m = v["error"]
        .as_str()
        .unwrap_or_else(|| panic!("Ollama 封筒でない: {v}"));
    assert!(m.contains(msg), "message {m:?} に {msg:?} が無い");
}

// ---------------------------------------------------------------------------
// リクエスト本文ビルダ
// ---------------------------------------------------------------------------

fn oa_chat(extra: Value) -> Value {
    let mut b = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "t0"}],
    });
    merge(&mut b, extra);
    b
}

fn oa_cmpl(extra: Value) -> Value {
    let mut b = json!({"model": MODEL, "prompt": "t0"});
    merge(&mut b, extra);
    b
}

fn anth(extra: Value) -> Value {
    let mut b = json!({
        "model": MODEL,
        "max_tokens": 5,
        "messages": [{"role": "user", "content": "t0"}],
    });
    merge(&mut b, extra);
    b
}

fn ol_chat(extra: Value) -> Value {
    let mut b = json!({
        "model": MODEL,
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
    });
    merge(&mut b, extra);
    b
}

fn ol_gen(extra: Value) -> Value {
    let mut b = json!({"model": MODEL, "prompt": "t0", "stream": false});
    merge(&mut b, extra);
    b
}

fn merge(base: &mut Value, extra: Value) {
    if let (Some(b), Value::Object(e)) = (base.as_object_mut(), extra) {
        for (k, v) in e {
            b.insert(k, v);
        }
    }
}

// ---------------------------------------------------------------------------
// OpenAI /v1/chat/completions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_max_tokens_validation() {
    let app = app();

    // 0 は「prefill のみ」= 明示指定として尊重し、0 トークンで length 停止。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"max_tokens": 0}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "v = {v}");
    assert_eq!(v["usage"]["completion_tokens"], 0, "v = {v}");

    // 負値は param 付き 400。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"max_tokens": -1}))).await;
    assert_oa_error(st, &v, Some("max_tokens"), "must be >= 0");

    // u32::MAX はクランプ (4096) され 200。オーバーフローで 500 にしない。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"max_tokens": u32::MAX}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert!(v["choices"][0]["message"]["content"].is_string(), "v = {v}");

    // 型違い / i64 範囲外も param 付き 400。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"max_tokens": 1.5}))).await;
    assert_oa_error(st, &v, Some("max_tokens"), "expected i64");
    let (st, v) = post(
        &app,
        OA_CHAT,
        oa_chat(json!({"max_tokens": 18446744073709551615u64})),
    )
    .await;
    assert_oa_error(st, &v, Some("max_tokens"), "expected i64");

    // max_completion_tokens 単独の負値。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"max_completion_tokens": -1}))).await;
    assert_oa_error(st, &v, Some("max_completion_tokens"), "must be >= 0");
}

#[tokio::test]
async fn openai_chat_max_tokens_precedence() {
    let app = app();
    // max_tokens=0 が勝つ → 出力 0。max_completion_tokens=5 は無視される。
    let (st, v) = post(
        &app,
        OA_CHAT,
        oa_chat(json!({"max_tokens": 0, "max_completion_tokens": 5})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(
        v["usage"]["completion_tokens"], 0,
        "max_tokens 優先でない: {v}"
    );
    assert_eq!(v["choices"][0]["finish_reason"], "length", "v = {v}");

    // 逆順 (JSON の並び) でも max_tokens 優先。
    let (st, v) = post(
        &app,
        OA_CHAT,
        oa_chat(json!({"max_completion_tokens": 5, "max_tokens": 0})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["usage"]["completion_tokens"], 0, "v = {v}");
}

#[tokio::test]
async fn openai_chat_sampling_validation() {
    let app = app();

    // temperature: 0..=2 の境界は 200、外は param 付き 400。
    for t in [0.0, 2.0] {
        let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"temperature": t}))).await;
        assert_eq!(st, StatusCode::OK, "temperature={t}: {v}");
    }
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"temperature": -1.0}))).await;
    assert_oa_error(st, &v, Some("temperature"), "out of range");
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"temperature": 2.5}))).await;
    assert_oa_error(st, &v, Some("temperature"), "out of range");
    // 1e40 は f32 で inf。非有限は 400。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"temperature": 1e40}))).await;
    assert_oa_error(st, &v, Some("temperature"), "finite");

    // top_p: (0, 1] の境界は 200。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"top_p": 1.0}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"top_p": 0.0}))).await;
    assert_oa_error(st, &v, Some("top_p"), "out of range");
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"top_p": 1.5}))).await;
    assert_oa_error(st, &v, Some("top_p"), "out of range");
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"top_p": 1e40}))).await;
    assert_oa_error(st, &v, Some("top_p"), "finite");

    // OpenAI に無いフィールドは未知キーとして無視され 200。
    let (st, v) = post(
        &app,
        OA_CHAT,
        oa_chat(json!({"top_k": -1, "min_p": -1.0, "repeat_penalty": 1e40})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "未知フィールドを拒否している: {v}");
}

#[tokio::test]
async fn openai_chat_messages_shapes() {
    let app = app();

    // 空リストは 400。
    let (st, v) = post(&app, OA_CHAT, json!({"model": MODEL, "messages": []})).await;
    assert_oa_error(st, &v, Some("messages"), "at least one message");

    // 未知 role は 400 (param は要素パス)。
    let (st, v) = post(
        &app,
        OA_CHAT,
        json!({"model": MODEL, "messages": [{"role": "wizard", "content": "t0"}]}),
    )
    .await;
    assert_oa_error(st, &v, Some("messages[0].role"), "unsupported role");

    // system だけ (user/assistant 無し) は 400。
    let (st, v) = post(
        &app,
        OA_CHAT,
        json!({"model": MODEL, "messages": [{"role": "system", "content": "s"}]}),
    )
    .await;
    assert_oa_error(st, &v, Some("messages"), "at least one user or assistant");

    // 空 content 文字列 / null / 空配列は 200 (空発話として生成)。
    for content in [json!(""), Value::Null, json!([])] {
        let (st, v) = post(
            &app,
            OA_CHAT,
            json!({"model": MODEL, "messages": [{"role": "user", "content": content}]}),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "content={content}: {v}");
    }
}

#[tokio::test]
async fn openai_chat_stop_shapes() {
    let app = app();

    // 単一文字列 / 配列 / 空文字 / 空配列はすべて 200。
    for stop in [json!("t1"), json!(["t1", "t2"]), json!(""), json!([])] {
        let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"stop": stop}))).await;
        assert_eq!(st, StatusCode::OK, "stop={stop}: {v}");
    }

    // 非文字列 (スカラー) は 400。param は付けない (本文デコード失敗)。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"stop": 123}))).await;
    assert_oa_error(st, &v, None, "stop must be a string or an array of strings");

    // 配列内の非文字列は黙って落とす (既存契約)。残った "t1" で 200。
    let (st, v) = post(&app, OA_CHAT, oa_chat(json!({"stop": [1, "t1"]}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
}

// ---------------------------------------------------------------------------
// OpenAI /v1/completions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_completions_validation() {
    let app = app();

    let (st, v) = post(&app, OA_CMPL, oa_cmpl(json!({"max_tokens": 0}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "v = {v}");
    assert_eq!(v["usage"]["completion_tokens"], 0, "v = {v}");

    let (st, v) = post(&app, OA_CMPL, oa_cmpl(json!({"max_tokens": -1}))).await;
    assert_oa_error(st, &v, Some("max_tokens"), "must be >= 0");

    let (st, v) = post(&app, OA_CMPL, oa_cmpl(json!({"max_tokens": u32::MAX}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");

    // max_tokens 優先。
    let (st, v) = post(
        &app,
        OA_CMPL,
        oa_cmpl(json!({"max_tokens": 0, "max_completion_tokens": 5})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["usage"]["completion_tokens"], 0, "v = {v}");

    // chat と同じ sampling 検証。
    let (st, v) = post(&app, OA_CMPL, oa_cmpl(json!({"temperature": 1e40}))).await;
    assert_oa_error(st, &v, Some("temperature"), "finite");
    let (st, v) = post(&app, OA_CMPL, oa_cmpl(json!({"top_p": 0.0}))).await;
    assert_oa_error(st, &v, Some("top_p"), "out of range");

    // 空 prompt は 400。
    let (st, v) = post(&app, OA_CMPL, json!({"model": MODEL, "prompt": ""})).await;
    assert_oa_error(st, &v, Some("prompt"), "non-empty");
}

// ---------------------------------------------------------------------------
// Anthropic /v1/messages
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_max_tokens_validation() {
    let app = app();

    let (st, v) = post(&app, ANTH, anth(json!({"max_tokens": 0}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["stop_reason"], "max_tokens", "v = {v}");
    assert_eq!(v["usage"]["output_tokens"], 0, "v = {v}");

    let (st, v) = post(&app, ANTH, anth(json!({"max_tokens": u32::MAX}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert!(v["content"][0]["text"].is_string(), "v = {v}");

    // 負値は本文デコードで 400 (Anthropic 封筒、param フィールドは持たない)。
    let (st, v) = post(&app, ANTH, anth(json!({"max_tokens": -1}))).await;
    assert_anth_error(st, &v, "max_tokens");
    assert!(
        v["error"].get("param").is_none(),
        "Anthropic 封筒に param は無い: {v}"
    );

    let (st, v) = post(&app, ANTH, anth(json!({"max_completion_tokens": -2}))).await;
    assert_anth_error(st, &v, "max_completion_tokens");

    // max_tokens 優先 (max_tokens=0 が勝ち出力 0)。
    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"max_tokens": 0, "max_completion_tokens": 9})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["usage"]["output_tokens"], 0, "v = {v}");
    assert_eq!(v["stop_reason"], "max_tokens", "v = {v}");
}

#[tokio::test]
async fn anthropic_sampling_validation() {
    let app = app();

    // Anthropic は範囲検証をしない: 負値・>1・f32 溢れ (1e40 → inf) も 200。
    for t in [-1.0, 1.5, 3.5e38, 1e40] {
        let (st, v) = post(&app, ANTH, anth(json!({"temperature": t}))).await;
        assert_eq!(st, StatusCode::OK, "temperature={t}: {v}");
    }
    for p in [-1.0, 1.5, 1e40] {
        let (st, v) = post(&app, ANTH, anth(json!({"top_p": p}))).await;
        assert_eq!(st, StatusCode::OK, "top_p={p}: {v}");
    }

    // top_k は usize 型。負値はデコードで 400、u32::MAX は 200。
    let (st, v) = post(&app, ANTH, anth(json!({"top_k": -1}))).await;
    assert_anth_error(st, &v, "expected usize");
    let (st, v) = post(&app, ANTH, anth(json!({"top_k": u32::MAX}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");

    // repetition_penalty は有限値のみ。負値は 200、inf は 400。
    let (st, v) = post(&app, ANTH, anth(json!({"repetition_penalty": -1.0}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    let (st, v) = post(&app, ANTH, anth(json!({"repetition_penalty": 1e40}))).await;
    assert_anth_error(st, &v, "finite");

    // min_p は未知フィールドとして無視され 200。
    let (st, v) = post(&app, ANTH, anth(json!({"min_p": -1.0}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
}

#[tokio::test]
async fn anthropic_messages_shapes() {
    let app = app();

    let (st, v) = post(
        &app,
        ANTH,
        json!({"model": MODEL, "max_tokens": 5, "messages": []}),
    )
    .await;
    assert_anth_error(st, &v, "at least one message");

    let (st, v) = post(
        &app,
        ANTH,
        json!({"model": MODEL, "max_tokens": 5, "messages": [{"role": "wizard", "content": "t0"}]}),
    )
    .await;
    assert_anth_error(st, &v, "must be \"user\" or \"assistant\"");

    // content: 空文字列は 200、空配列は 400、数値は 400、text block は 200。
    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"messages": [{"role": "user", "content": ""}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");

    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"messages": [{"role": "user", "content": []}]})),
    )
    .await;
    assert_anth_error(st, &v, "at least one content block");

    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"messages": [{"role": "user", "content": 123}]})),
    )
    .await;
    assert_anth_error(st, &v, "must be a string or an array");

    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "t0"}]}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");

    // system: 文字列 / text block 配列 / 空配列は 200。空 text block は 400。
    let (st, v) = post(&app, ANTH, anth(json!({"system": "s"}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"system": [{"type": "text", "text": "s"}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    let (st, v) = post(&app, ANTH, anth(json!({"system": []}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    let (st, v) = post(
        &app,
        ANTH,
        anth(json!({"system": [{"type": "text", "text": ""}]})),
    )
    .await;
    assert_anth_error(st, &v, "non-empty");
}

#[tokio::test]
async fn anthropic_stop_shapes() {
    let app = app();

    // 配列 (通常) / 空配列 / 空文字要素入りは 200。
    for stop in [json!(["t1"]), json!([]), json!(["", "t1"])] {
        let (st, v) = post(&app, ANTH, anth(json!({"stop_sequences": stop}))).await;
        assert_eq!(st, StatusCode::OK, "stop_sequences={stop}: {v}");
    }

    // 単一文字列は配列専用フィールドなので 400。
    let (st, v) = post(&app, ANTH, anth(json!({"stop_sequences": "t1"}))).await;
    assert_anth_error(st, &v, "expected a sequence");
}

// ---------------------------------------------------------------------------
// Ollama /api/chat
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_chat_num_predict_validation() {
    let app = app();

    // num_predict <= 0 は「未指定」= 既定 1024。0 トークン生成にはならない。
    for n in [json!(0), json!(-1)] {
        let (st, v) = post(
            &app,
            OL_CHAT,
            ol_chat(json!({"options": {"num_predict": n}})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "num_predict={n}: {v}");
        assert!(
            v["eval_count"].as_u64().unwrap_or(0) > 0,
            "既定が適用されていない: {v}"
        );
        assert_eq!(v["done"], true, "v = {v}");
    }

    // 正値はそのまま上限 (num_predict=1 → 1 トークンで length)。
    let (st, v) = post(
        &app,
        OL_CHAT,
        ol_chat(json!({"options": {"num_predict": 1}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["eval_count"], 1, "v = {v}");
    assert_eq!(v["done_reason"], "length", "v = {v}");

    // u32::MAX はクランプされ 200 (オーバーフローで 500 にしない)。
    let (st, v) = post(
        &app,
        OL_CHAT,
        ol_chat(json!({"options": {"num_predict": u32::MAX}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");

    // 小数 / u64 範囲外は 400。
    let (st, v) = post(
        &app,
        OL_CHAT,
        ol_chat(json!({"options": {"num_predict": 1.5}})),
    )
    .await;
    assert_ollama_error(st, &v, "expected i64");
    let (st, v) = post(
        &app,
        OL_CHAT,
        ol_chat(json!({"options": {"num_predict": 18446744073709551615u64}})),
    )
    .await;
    assert_ollama_error(st, &v, "expected i64");
}

#[tokio::test]
async fn ollama_chat_sampling_validation() {
    let app = app();

    // 範囲は拒否しない (Ollama の意味論)。有限性だけ検証する。
    for t in [-1.0, 2.5] {
        let (st, v) = post(
            &app,
            OL_CHAT,
            ol_chat(json!({"options": {"temperature": t}})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "temperature={t}: {v}");
    }
    for p in [-1.0, 1.5] {
        let (st, v) = post(&app, OL_CHAT, ol_chat(json!({"options": {"top_p": p}}))).await;
        assert_eq!(st, StatusCode::OK, "top_p={p}: {v}");
    }

    // 非有限 (1e40 → inf) は 400。
    let (st, v) = post(
        &app,
        OL_CHAT,
        ol_chat(json!({"options": {"temperature": 1e40}})),
    )
    .await;
    assert_ollama_error(st, &v, "finite");
    let (st, v) = post(&app, OL_CHAT, ol_chat(json!({"options": {"top_p": 1e40}}))).await;
    assert_ollama_error(st, &v, "finite");

    // top_k / min_p / repeat_penalty / seed は未知オプションとして無視され 200。
    let (st, v) = post(
        &app,
        OL_CHAT,
        ol_chat(
            json!({"options": {"top_k": -1, "min_p": -1.0, "repeat_penalty": 1e40, "seed": -1}}),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "未知オプションを拒否している: {v}");
}

#[tokio::test]
async fn ollama_chat_messages_shapes() {
    let app = app();

    let (st, v) = post(
        &app,
        OL_CHAT,
        json!({"model": MODEL, "stream": false, "messages": []}),
    )
    .await;
    assert_ollama_error(st, &v, "at least one message");

    let (st, v) = post(
        &app,
        OL_CHAT,
        json!({"model": MODEL, "stream": false, "messages": [{"role": "system", "content": "s"}]}),
    )
    .await;
    assert_ollama_error(st, &v, "at least one user or assistant");

    let (st, v) = post(
        &app,
        OL_CHAT,
        json!({"model": MODEL, "stream": false, "messages": [{"role": "wizard", "content": "t0"}]}),
    )
    .await;
    assert_ollama_error(st, &v, "unsupported role");

    // 空文字 / null / 数値 content は 200 (数値は文字列化される)。
    for content in [json!(""), Value::Null, json!(123)] {
        let (st, v) = post(
            &app,
            OL_CHAT,
            json!({"model": MODEL, "stream": false, "messages": [{"role": "user", "content": content}]}),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "content={content}: {v}");
    }
}

#[tokio::test]
async fn ollama_chat_stop_shapes() {
    let app = app();

    // 単一文字列 / 配列 / 空文字 / 空配列は 200。
    for stop in [json!("t1"), json!(["t1", "t2"]), json!(""), json!([])] {
        let (st, v) = post(&app, OL_CHAT, ol_chat(json!({"options": {"stop": stop}}))).await;
        assert_eq!(st, StatusCode::OK, "stop={stop}: {v}");
    }

    // 非文字列スカラー / 配列内の非文字列は 400 (OpenAI の「黙って落とす」と違う)。
    let (st, v) = post(&app, OL_CHAT, ol_chat(json!({"options": {"stop": 123}}))).await;
    assert_ollama_error(st, &v, "expected a string or an array of strings");
    let (st, v) = post(&app, OL_CHAT, ol_chat(json!({"options": {"stop": [1]}}))).await;
    assert_ollama_error(st, &v, "array elements must be strings");
}

// ---------------------------------------------------------------------------
// Ollama /api/generate
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_generate_validation() {
    let app = app();

    // num_predict <= 0 は既定 (0 トークン生成ではない)。
    for n in [json!(0), json!(-1)] {
        let (st, v) = post(&app, OL_GEN, ol_gen(json!({"options": {"num_predict": n}}))).await;
        assert_eq!(st, StatusCode::OK, "num_predict={n}: {v}");
        assert!(
            v["eval_count"].as_u64().unwrap_or(0) > 0,
            "既定が適用されていない: {v}"
        );
    }

    // 正値は上限。
    let (st, v) = post(&app, OL_GEN, ol_gen(json!({"options": {"num_predict": 1}}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    assert_eq!(v["eval_count"], 1, "v = {v}");
    assert_eq!(v["done_reason"], "length", "v = {v}");

    let (st, v) = post(
        &app,
        OL_GEN,
        ol_gen(json!({"options": {"num_predict": u32::MAX}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");

    // 非有限 temperature は 400。
    let (st, v) = post(
        &app,
        OL_GEN,
        ol_gen(json!({"options": {"temperature": 1e40}})),
    )
    .await;
    assert_ollama_error(st, &v, "finite");

    // 空 / 欠落 prompt は 400。
    let (st, v) = post(
        &app,
        OL_GEN,
        json!({"model": MODEL, "prompt": "", "stream": false}),
    )
    .await;
    assert_ollama_error(st, &v, "prompt");
    let (st, v) = post(&app, OL_GEN, json!({"model": MODEL, "stream": false})).await;
    assert_ollama_error(st, &v, "prompt");

    // stop の単一文字列 / 配列は 200。
    let (st, v) = post(&app, OL_GEN, ol_gen(json!({"options": {"stop": "t1"}}))).await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
    let (st, v) = post(
        &app,
        OL_GEN,
        ol_gen(json!({"options": {"stop": ["", "t1"]}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "v = {v}");
}
