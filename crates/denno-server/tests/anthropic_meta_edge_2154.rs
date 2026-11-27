//! task 2154: Anthropic `/v1/messages` の system / metadata / ヘッダ境界。
//!
//! `anthropic_headers_1709.rs` がヘッダ**単体**の契約 (echo しない・認証・
//! content-type) を固定しているのに対し、本ファイルは
//! 「system プロンプトの表現差が同じプロンプトになること」と
//! 「metadata / 未知フィールドが結果に影響しないこと」、
//! 「`stop_sequences` の停止結果が system 表現に依らないこと」を固定する。
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。プロンプト `t0` の
//! greedy 生成は `t5 t6 t7 t8 t9 t10 t11`。GPU 不要・決定論的。
//!
//! 役割分担 (重複しない範囲だけを足す):
//! - `anthropic_blocks_edge_1264.rs`: system ブロックの**検証** (400 系)
//! - `anthropic_params_edge_1539.rs`: stop_sequence の**一致位置**と
//!   metadata / 未知フィールドの受理
//! - `anthropic_headers_1709.rs`: ヘッダ**単体**の契約
//! - 本ファイル: 表現差の**等価性** (string vs blocks / 空 system の畳み込み)、
//!   count_tokens 側のヘッダ無視、metadata の非エコー、
//!   `stop_sequences` の型エラー封筒

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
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

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn post(uri: &str, body: &Value, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn post_raw(uri: &str, body: &str, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

fn json_body(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("本文が JSON ではない: {e}: {text}"))
}

/// 生成本文 (content の text を連結したもの)
fn text_of(v: &Value) -> String {
    v["content"]
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .collect::<String>()
        })
        .unwrap_or_default()
}

/// リクエスト本文の骨格 (system は呼び出し側で差し替える)。
fn base_body(system: Value) -> Value {
    let mut v = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 16,
        "temperature": 0.0,
    });
    if !system.is_null() {
        v["system"] = system;
    }
    v
}

async fn nonstream(app: &Router, body: &Value) -> Value {
    let (s, _, text) = send(app, post(MESSAGES, body, &[])).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    json_body(&text)
}

/// count_tokens の input_tokens。
async fn count(app: &Router, body: &Value) -> u64 {
    let (s, _, text) = send(app, post(COUNT_TOKENS, body, &[])).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    let v = json_body(&text);
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {text}"))
}

fn assert_error_envelope(status: StatusCode, text: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    let v = json_body(text);
    assert_eq!(v["type"], "error", "{text}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{text}");
    assert!(
        v["error"]["message"].is_string(),
        "message が文字列でない: {text}"
    );
}

// ---------------------------------------------------------------------------
// system: string と text block 配列の等価性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn system_string_and_single_block_are_equivalent() {
    let app = app();
    let as_string = base_body(json!("t0 t1"));
    let as_block = base_body(json!([{"type": "text", "text": "t0 t1"}]));

    assert_eq!(count(&app, &as_string).await, count(&app, &as_block).await);

    let a = nonstream(&app, &as_string).await;
    let b = nonstream(&app, &as_block).await;
    assert_eq!(a["usage"]["input_tokens"], b["usage"]["input_tokens"]);
    assert_eq!(text_of(&a), GREEDY);
    assert_eq!(text_of(&a), text_of(&b));
    assert_eq!(a["stop_reason"], b["stop_reason"]);
}

#[tokio::test]
async fn system_blocks_concatenate_without_separator() {
    let app = app();
    // 2 ブロックは区切り無しで連結される ("t0t1" は 1 トークンの未知語)。
    let two_blocks = base_body(json!([
        {"type": "text", "text": "t0"},
        {"type": "text", "text": "t1"},
    ]));
    let joined = base_body(json!("t0t1"));
    let spaced = base_body(json!("t0 t1"));

    let n_blocks = count(&app, &two_blocks).await;
    assert_eq!(
        n_blocks,
        count(&app, &joined).await,
        "ブロック連結に区切り文字が入っている"
    );
    assert_ne!(
        n_blocks,
        count(&app, &spaced).await,
        "区切りの有無がトークン数に現れない (テスト前提が崩れた)"
    );

    let v = nonstream(&app, &two_blocks).await;
    assert_eq!(text_of(&v), GREEDY);
    assert_eq!(v["usage"]["input_tokens"].as_u64(), Some(n_blocks));
}

#[tokio::test]
async fn empty_system_forms_collapse_to_brief_instruction() {
    let app = app();
    let omitted = base_body(Value::Null);
    let empty_string = base_body(json!(""));
    let empty_array = base_body(json!([]));

    let baseline = count(&app, &omitted).await;
    assert_eq!(count(&app, &empty_string).await, baseline);
    assert_eq!(count(&app, &empty_array).await, baseline);

    let base_msg = nonstream(&app, &omitted).await;
    for (label, body) in [
        ("empty string", &empty_string),
        ("empty array", &empty_array),
    ] {
        let v = nonstream(&app, body).await;
        assert_eq!(
            v["usage"]["input_tokens"], base_msg["usage"]["input_tokens"],
            "system={label}"
        );
        assert_eq!(text_of(&v), GREEDY, "system={label}");
        assert_eq!(v["stop_reason"], "end_turn", "system={label}");
    }
}

#[tokio::test]
async fn whitespace_string_system_is_kept_but_whitespace_block_is_400() {
    let app = app();
    // 文字列 "   " は空ではないので受理され、brief 誘導文 + 空白が実効 system になる。
    // 空白はトークナイザ (Whitespace pre-tokenizer) で落ちるため input_tokens は
    // 未指定時と同じ 11 になる。差が出るのはブロック配列側の検証だけ。
    let spaced = base_body(json!("   "));
    let v = nonstream(&app, &spaced).await;
    assert_eq!(text_of(&v), GREEDY);
    assert_eq!(
        count(&app, &spaced).await,
        count(&app, &base_body(Value::Null)).await
    );

    // ブロック配列側は空白のみの text を 400 で拒否する (非対称は既存契約)。
    let block = base_body(json!([{"type": "text", "text": "   "}]));
    let (s, _, text) = send(&app, post(MESSAGES, &block, &[])).await;
    assert_error_envelope(s, &text);
    assert!(
        text.contains("system[0].text"),
        "エラーが位置を指していない: {text}"
    );
    let (s, _, text) = send(&app, post(COUNT_TOKENS, &block, &[])).await;
    assert_error_envelope(s, &text);
}

// ---------------------------------------------------------------------------
// anthropic-version / anthropic-beta: count_tokens とエラー経路
// ---------------------------------------------------------------------------

#[tokio::test]
async fn version_and_beta_headers_do_not_affect_count_tokens() {
    let app = app();
    let body = base_body(json!([{"type": "text", "text": "t0 t1"}]));
    let baseline = count(&app, &body).await;

    let long = "v".repeat(512);
    let cases: &[&[(&str, &str)]] = &[
        &[("anthropic-version", "2023-06-01")],
        &[("anthropic-version", " 2023-06-01")],
        &[("anthropic-version", "2023-06-01 ")],
        &[("anthropic-version", "")],
        &[("anthropic-version", long.as_str())],
        &[("anthropic-beta", "prompt-caching-2024-07-31")],
        &[("anthropic-beta", "a-2099,b-2099,c-2099")],
        &[
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "unknown-2099"),
        ],
        &[
            ("anthropic-version", "2023-06-01"),
            ("anthropic-version", "1999-01-01"),
        ],
    ];
    for headers in cases {
        let (s, h, text) = send(&app, post(COUNT_TOKENS, &body, headers)).await;
        assert_eq!(s, StatusCode::OK, "{headers:?}: {text}");
        let v = json_body(&text);
        assert_eq!(v["input_tokens"].as_u64(), Some(baseline), "{headers:?}");
        assert_eq!(
            hdr(&h, "content-type").as_deref(),
            Some("application/json; charset=utf-8"),
            "{headers:?}"
        );
        assert_eq!(
            hdr(&h, "cache-control").as_deref(),
            Some("no-store"),
            "{headers:?}"
        );
        assert!(
            hdr(&h, "x-request-id").is_some(),
            "{headers:?}: x-request-id が無い"
        );
        assert!(
            hdr(&h, "anthropic-version").is_none() && hdr(&h, "anthropic-beta").is_none(),
            "{headers:?}: ヘッダをエコーしている"
        );
    }
}

#[tokio::test]
async fn version_and_beta_headers_are_ignored_on_invalid_system_errors() {
    let app = app();
    let bad = base_body(json!([{"type": "image"}]));
    let headers = [
        ("anthropic-version", "2023-06-01"),
        ("anthropic-beta", "unknown-2099"),
    ];
    let (s, h, text) = send(&app, post(MESSAGES, &bad, &headers)).await;
    assert_error_envelope(s, &text);
    assert_eq!(hdr(&h, "content-type").as_deref(), Some("application/json"));
    assert_eq!(hdr(&h, "cache-control").as_deref(), Some("no-store"));
    assert_eq!(
        hdr(&h, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
    assert!(hdr(&h, "anthropic-version").is_none());
    assert!(hdr(&h, "anthropic-beta").is_none());
    assert!(!text.contains("2023-06-01"), "ヘッダ値が本文へ漏れている");
}

// ---------------------------------------------------------------------------
// metadata.user_id
// ---------------------------------------------------------------------------

#[tokio::test]
async fn metadata_user_id_is_accepted_ignored_and_not_echoed() {
    let app = app();
    let base = base_body(json!("t0 t1"));
    let baseline_msg = nonstream(&app, &base).await;
    let baseline_count = count(&app, &base).await;

    let mut with_meta = base.clone();
    with_meta["metadata"] = json!({"user_id": "user-2154"});

    assert_eq!(count(&app, &with_meta).await, baseline_count);
    let v = nonstream(&app, &with_meta).await;
    assert_eq!(
        v["usage"]["input_tokens"],
        baseline_msg["usage"]["input_tokens"]
    );
    assert_eq!(text_of(&v), text_of(&baseline_msg));
    assert_eq!(v["stop_reason"], baseline_msg["stop_reason"]);
    assert!(v.get("metadata").is_none(), "metadata をエコーしている");
    assert!(
        !v.to_string().contains("user-2154"),
        "user_id が応答本文へ漏れている"
    );

    // count_tokens も同じく受理して値を変えない。
    let (s, h, text) = send(&app, post(COUNT_TOKENS, &with_meta, &[])).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    assert_eq!(
        json_body(&text)["input_tokens"].as_u64(),
        Some(baseline_count)
    );
    assert!(hdr(&h, "metadata").is_none());
}

#[tokio::test]
async fn metadata_odd_shapes_are_ignored_with_header_edges() {
    let app = app();
    let base = base_body(json!("t0"));
    let baseline_count = count(&app, &base).await;
    let baseline_msg = nonstream(&app, &base).await;
    let long_id = "u".repeat(512);

    let shapes = [
        json!({"user_id": ""}),
        json!({"user_id": 12345}),
        json!({"user_id": {"nested": true}}),
        json!({"user_id": long_id}),
        json!({"user_id": null, "extra": [1, 2, 3]}),
        json!({}),
        json!([]),
        json!("just-a-string"),
        json!(42),
        Value::Null,
    ];
    let headers = [
        ("anthropic-version", " 2023-06-01"),
        ("anthropic-beta", "a-2099,b-2099"),
        ("x-request-id", "meta-2154"),
    ];
    for meta in shapes {
        let mut body = base.clone();
        body["metadata"] = meta.clone();
        let (s, h, text) = send(&app, post(MESSAGES, &body, &headers)).await;
        assert_eq!(s, StatusCode::OK, "meta={meta}: {text}");
        let v = json_body(&text);
        assert_eq!(
            v["usage"]["input_tokens"], baseline_msg["usage"]["input_tokens"],
            "meta={meta}"
        );
        assert_eq!(text_of(&v), GREEDY, "meta={meta}");
        assert_eq!(hdr(&h, "x-request-id").as_deref(), Some("meta-2154"));
        assert_eq!(count(&app, &body).await, baseline_count, "meta={meta}");
    }
}

// ---------------------------------------------------------------------------
// stop_sequences: system 表現に依らない停止と型エラー
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_sequences_parity_across_system_forms() {
    let app = app();
    let mut as_string = base_body(json!("t0 t1"));
    as_string["stop_sequences"] = json!(["t8"]);
    let mut as_blocks = base_body(json!([
        {"type": "text", "text": "t0"},
        {"type": "text", "text": "t1"},
    ]));
    as_blocks["stop_sequences"] = json!(["t8"]);

    let a = nonstream(&app, &as_string).await;
    let b = nonstream(&app, &as_blocks).await;
    assert_eq!(a["stop_reason"], "stop_sequence", "a = {a}");
    assert_eq!(b["stop_reason"], "stop_sequence", "b = {b}");
    assert_eq!(a["stop_sequence"], "t8");
    assert_eq!(b["stop_sequence"], "t8");
    assert_eq!(text_of(&a), text_of(&b));
    assert!(!text_of(&a).contains("t8"), "停止語が本文に残っている");
    assert!(text_of(&a).starts_with("t5 t6 t7"));
    assert!(
        a.get("stop_sequences").is_none(),
        "リクエストの stop_sequences を応答へエコーしている"
    );
}

#[tokio::test]
async fn duplicate_stop_sequences_are_harmless() {
    let app = app();
    let mut single = base_body(json!("t0"));
    single["stop_sequences"] = json!(["t8"]);
    let mut duplicated = base_body(json!("t0"));
    duplicated["stop_sequences"] = json!(["", "t8", "t8", ""]);

    let a = nonstream(&app, &single).await;
    let b = nonstream(&app, &duplicated).await;
    assert_eq!(b["stop_reason"], "stop_sequence", "b = {b}");
    assert_eq!(b["stop_sequence"], "t8");
    assert_eq!(text_of(&b), text_of(&a));
    assert_eq!(b["usage"]["input_tokens"], a["usage"]["input_tokens"]);
}

#[tokio::test]
async fn stop_sequences_wrong_types_are_400() {
    let app = app();
    let cases = [
        json!("t8"),
        json!([1, 2]),
        json!([null]),
        json!({"t8": true}),
        Value::Null,
    ];
    for stop in cases {
        let mut body = base_body(json!("t0"));
        body["stop_sequences"] = stop.clone();
        let (s, _, text) = send(&app, post(MESSAGES, &body, &[])).await;
        assert_error_envelope(s, &text);
        let (s, _, text) = send(&app, post(COUNT_TOKENS, &body, &[])).await;
        assert_error_envelope(s, &text);
    }

    // 壊れた JSON 自体も同じ封筒 (パース失敗が 500 にならない)。
    let (s, _, text) = send(&app, post_raw(MESSAGES, "{\"stop_sequences\":", &[])).await;
    assert_error_envelope(s, &text);
}
