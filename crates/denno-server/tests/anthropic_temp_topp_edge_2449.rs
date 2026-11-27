//! Task 2449: Anthropic `/v1/messages` の `temperature` / `top_p` / `top_k`
//! 境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_params_edge_1539.rs`: system / stop_sequences / metadata など
//!   受理側の**意味**の境界
//! - `anthropic_max_tokens_edge_2444.rs`: `max_tokens` の型と境界値
//! - `openai_params_edge_1164.rs` / `openai_params_bounds_2259.rs`:
//!   OpenAI 経路の `temperature` / `top_p` 検証 (範囲外は 400)
//! - 本ファイル: Anthropic 経路の **サンプリング 3 パラメータ**に限定する
//!   - `temperature` の 0.0 / -0.0 / 負値 / 1.0 / 1 超 / 巨大有限値 / f32 溢れ
//!   - `top_p` の 0.0 / -0.0 / 負値 / 1.0 / 1 超 / 巨大有限値 / f32 溢れ
//!   - `top_k` の 0 / 1 / 語彙長 / 巨大値 / 負値 / 非整数
//!   - `null` (未指定扱い) と型違い (400 封筒)
//!   - JSON として不正な非有限リテラル (`NaN` / `Infinity` / `-Infinity` /
//!     `1e400`) が 400 封筒になり、入力値が文言へ反射されないこと
//!
//! 前提 (src の実装): Anthropic 経路は OpenAI 経路と違い `temperature` /
//! `top_p` / `top_k` の**範囲検証をしない** (docs/api.md の「範囲外も拒否せず
//! clean に処理する」作法)。したがって範囲外の有限値は 200 で受理され、
//! サンプラの意味論へ落ちる:
//! - `temperature <= 0.0` (NaN を除く) は greedy
//! - `top_p <= 0.0` は累積確率の先頭で打ち切られ argmax に縮退
//! - `top_k = 0` は `k.max(1)` で 1 に丸められ argmax に縮退
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。プロンプト `t0` +
//! 既定 system (brief 誘導文) は 11 トークン、greedy 生成は
//! `t5 t6 t7 t8 t9 t10 t11` の 7 トークン + EOS。GPU 不要・`src/` 変更なし。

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

const MESSAGES: &str = "/v1/messages";
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";

/// greedy 時の全文 (EOS の直前まで)
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";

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

async fn post_raw(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, Value) {
    let (status, text) = post_raw(app, uri, &body.to_string()).await;
    let v = serde_json::from_str(&text).unwrap_or_else(|_| panic!("JSON でない: {text}"));
    (status, v)
}

/// 生成の基本ボディ (EOS まで 7 トークン)。`temperature` は呼び側が上書きする。
fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

async fn nonstream(app: &Router, body: &Value) -> Value {
    let mut body = body.clone();
    body["stream"] = json!(false);
    let (status, v) = post_json(app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    v
}

fn text_of(v: &Value) -> String {
    v["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content が配列でない: {v}"))
        .iter()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect()
}

/// 200 応答が Anthropic の message 封筒として妥当であること。
fn assert_message(v: &Value) {
    assert_eq!(v["type"], "message", "body = {v}");
    assert!(v["content"].is_array(), "content が配列でない: {v}");
    assert!(v["usage"]["input_tokens"].is_u64(), "body = {v}");
    assert!(v["usage"]["output_tokens"].is_u64(), "body = {v}");
}

fn assert_error_envelope(status: StatusCode, v: &Value) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_eq!(v["type"], "error", "body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    assert!(
        v.get("content").is_none(),
        "400 なのに message 本文が返った: {v}"
    );
}

/// 決定論的に greedy と同じ列になることを確認する
/// (`temperature <= 0` / `top_p <= 0` / `top_k <= 1` の縮退)。
async fn assert_greedy(app: &Router, body: &Value, label: &str) {
    let v = nonstream(app, body).await;
    assert_message(&v);
    assert_eq!(v["stop_reason"], "end_turn", "{label}: v = {v}");
    assert_eq!(v["usage"]["output_tokens"], 8, "{label}: v = {v}");
    assert_eq!(text_of(&v), GREEDY, "{label}: v = {v}");
}

// ---------------------------------------------------------------------------
// temperature: 0.0 / -0.0 / 負値
// ---------------------------------------------------------------------------

#[tokio::test]
async fn temperature_zero_and_negative_are_greedy() {
    let app = app();
    for t in [0.0f64, -0.0, -0.5, -1.0, -1e9] {
        let mut body = base_body();
        body["temperature"] = json!(t);
        assert_greedy(&app, &body, &format!("temperature={t}")).await;
    }
}

// ---------------------------------------------------------------------------
// temperature: 1.0 / 1 超 (Anthropic 仕様の上限 1.0 を超えても 200)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn temperature_one_and_above_are_accepted() {
    let app = app();
    // top_k=1 を併用すると、temperature の値に関わらず argmax で決定論になる。
    for t in [1.0f64, 1.5, 2.0, 1e9, 1e38] {
        let mut body = base_body();
        body["temperature"] = json!(t);
        body["top_k"] = json!(1);
        assert_greedy(&app, &body, &format!("temperature={t}, top_k=1")).await;
    }
}

/// `1e39` は JSON としては valid な有限 f64 だが、`f32` へ落とすと +inf になる。
/// Anthropic 経路は範囲検証をしないので 200 で受理される (max_tokens=0 なので
/// サンプリングは走らず、受理だけを観測する)。
#[tokio::test]
async fn temperature_f32_overflow_is_accepted() {
    let app = app();
    let body = json!({
        "model": "denno-test",
        "max_tokens": 0,
        "temperature": 1e39,
        "messages": [{"role": "user", "content": "t0"}],
    });
    let v = nonstream(&app, &body).await;
    assert_message(&v);
    assert_eq!(v["stop_reason"], "max_tokens", "v = {v}");
    assert_eq!(v["usage"]["output_tokens"], 0, "v = {v}");

    // count_tokens も同じ DTO を共有するので受理される。
    let (status, ct) = post_json(&app, COUNT_TOKENS, &body).await;
    assert_eq!(status, StatusCode::OK, "ct = {ct}");
    assert!(ct["input_tokens"].is_u64(), "ct = {ct}");
}

// ---------------------------------------------------------------------------
// top_p: 0.0 / -0.0 / 負値 → argmax に縮退
// ---------------------------------------------------------------------------

#[tokio::test]
async fn top_p_zero_and_negative_collapse_to_argmax() {
    let app = app();
    for p in [0.0f64, -0.0, -0.5, -1.0, -1e9] {
        let mut body = base_body();
        body["temperature"] = json!(1.0);
        body["top_p"] = json!(p);
        assert_greedy(&app, &body, &format!("top_p={p}")).await;
    }
}

// ---------------------------------------------------------------------------
// top_p: 1.0 / 1 超 / 巨大有限値 / f32 溢れ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn top_p_one_and_above_are_accepted() {
    let app = app();
    // top_k=1 を併用して決定論にする。top_p 自体は 200 で受理される。
    for p in [1.0f64, 1.5, 2.0, 1e9, 1e38, 1e39] {
        let mut body = base_body();
        body["temperature"] = json!(1.0);
        body["top_p"] = json!(p);
        body["top_k"] = json!(1);
        assert_greedy(&app, &body, &format!("top_p={p}, top_k=1")).await;
    }
}

// ---------------------------------------------------------------------------
// top_k: 0 / 1 / 語彙長 / 巨大値
// ---------------------------------------------------------------------------

#[tokio::test]
async fn top_k_zero_is_rounded_up_to_one() {
    let app = app();
    // src の `k.max(1)` により 0 は 1 と同じ (argmax)。
    for k in [0u64, 1] {
        let mut body = base_body();
        body["temperature"] = json!(1.0);
        body["top_k"] = json!(k);
        assert_greedy(&app, &body, &format!("top_k={k}")).await;
    }
}

#[tokio::test]
async fn top_k_at_and_above_vocab_size_is_accepted() {
    let app = app();
    // 語彙長 (16) / それ以上 / usize 上限。top_p=0.0 を併用して argmax に固定する。
    for k in [16u64, 1_000, u64::MAX] {
        let mut body = base_body();
        body["temperature"] = json!(1.0);
        body["top_k"] = json!(k);
        body["top_p"] = json!(0.0);
        assert_greedy(&app, &body, &format!("top_k={k}, top_p=0")).await;
    }
}

// ---------------------------------------------------------------------------
// null は未指定扱い
// ---------------------------------------------------------------------------

#[tokio::test]
async fn null_sampling_params_are_treated_as_unspecified() {
    let app = app();
    // temperature=null → sampler 既定 1.0、top_k=1 で決定論、top_p=null は無効。
    let mut body = base_body();
    body["temperature"] = Value::Null;
    body["top_p"] = Value::Null;
    body["top_k"] = json!(1);
    assert_greedy(&app, &body, "null temperature/top_p").await;

    let mut body = base_body();
    body["temperature"] = json!(1.0);
    body["top_p"] = json!(0.0);
    body["top_k"] = Value::Null;
    assert_greedy(&app, &body, "null top_k").await;
}

// ---------------------------------------------------------------------------
// 型違い → 400 封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn temperature_wrong_types_are_400() {
    let app = app();
    for bad in [
        json!("0.5"),
        json!(true),
        json!([0.5]),
        json!({"value": 0.5}),
    ] {
        let mut body = base_body();
        body["temperature"] = bad.clone();
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
        assert_eq!(v["error"]["type"], "invalid_request_error", "bad = {bad}");
    }
}

#[tokio::test]
async fn top_p_wrong_types_are_400() {
    let app = app();
    for bad in [json!("0.9"), json!(false), json!([0.9]), json!({"p": 0.9})] {
        let mut body = base_body();
        body["top_p"] = bad.clone();
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
        assert_eq!(v["error"]["type"], "invalid_request_error", "bad = {bad}");
    }
}

#[tokio::test]
async fn top_k_wrong_types_are_400() {
    let app = app();
    // 2^64 は usize に収まらない (serde は f64 として保持する)。
    let over_usize: Value = serde_json::from_str("18446744073709551616").unwrap();
    for bad in [
        json!(-1),
        json!(-100),
        json!(1.5),
        json!("2"),
        json!(true),
        json!([1]),
        json!({"k": 2}),
        over_usize,
    ] {
        let mut body = base_body();
        body["top_k"] = bad.clone();
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
        assert_eq!(v["error"]["type"], "invalid_request_error", "bad = {bad}");
    }
}

// ---------------------------------------------------------------------------
// JSON として不正な非有限リテラル / 範囲外の数値 → 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_finite_json_literals_are_400() {
    let app = app();
    // 生の `NaN` / `Infinity` / `-Infinity` は JSON 仕様外なので body ごと拒否。
    for raw in [
        r#""temperature":NaN"#,
        r#""temperature":Infinity"#,
        r#""temperature":-Infinity"#,
        r#""top_p":NaN"#,
        r#""top_p":Infinity"#,
        r#""top_k":NaN"#,
        // 1e400 は f64 でも表現できず serde が body を拒否する。
        r#""temperature":1e400"#,
        r#""top_p":-1e400"#,
    ] {
        let body = format!(
            r#"{{"model":"denno-test","max_tokens":1,"messages":[{{"role":"user","content":"t0"}}],{raw}}}"#
        );
        let (status, text) = post_raw(&app, MESSAGES, &body).await;
        let v: Value =
            serde_json::from_str(&text).unwrap_or_else(|_| panic!("JSON でない: {text}"));
        assert_error_envelope(status, &v);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("invalid request body"),
            "raw = {raw}: v = {v}"
        );
        // count_tokens も同じパーサで 400。
        let (status, ct) = post_raw(&app, COUNT_TOKENS, &body).await;
        let ct: Value = serde_json::from_str(&ct).unwrap_or_else(|_| panic!("JSON でない: {ct}"));
        assert_error_envelope(status, &ct);
    }
}

/// 資格情報の形をした文字列は型エラー文言へ反射しない (task 1816 の redaction)。
#[tokio::test]
async fn type_error_does_not_reflect_credential_shaped_value() {
    let app = app();
    let sentinel = "sk-ant-APIKEY1234567890";
    let mut body = base_body();
    body["temperature"] = json!(sentinel);
    let (status, v) = post_json(&app, MESSAGES, &body).await;
    assert_error_envelope(status, &v);
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.contains(sentinel), "入力値が反射された: {v}");
    assert!(msg.contains("<redacted>"), "伏せ字になっていない: {v}");
}

// ---------------------------------------------------------------------------
// 400 の後も通常リクエストが通る (スロット残留なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn requests_after_400_are_processed_normally() {
    let app = app();
    for (param, bad) in [
        ("temperature", json!("hot")),
        ("top_p", json!([1])),
        ("top_k", json!(-1)),
    ] {
        let mut body = base_body();
        body[param] = bad;
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
    }

    let mut ok = base_body();
    ok["temperature"] = json!(0.0);
    assert_greedy(&app, &ok, "after 400").await;
}
