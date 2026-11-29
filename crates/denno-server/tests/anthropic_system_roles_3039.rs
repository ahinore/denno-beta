//! Task 3039: Anthropic `/v1/messages` の system 表現 (文字列 / content block
//! 配列)・`metadata` オブジェクト・`top_k` 境界・不正/空 role 列の**組み合わせ**
//! を監査する。
//!
//! 既存ファイルとの役割分担 (単項目は既存に任せ、本ファイルは相互作用だけを見る):
//! - `anthropic_role_order_edge_2454.rs`: role 列の形 (空 / 未知 role / 連続同一 role)
//!   と system 文字列/配列の等価性を**単独**で固定
//! - `anthropic_meta_edge_2154.rs`: `metadata` と未知フィールドの非エコー、
//!   `stop_sequences` の system 表現非依存
//! - `anthropic_temp_topp_edge_2449.rs`: `top_k` の 0 / 語彙長 / 巨大値 / 型違い
//! - 本ファイル: 上記を**同時に**与えたときに
//!   - system 文字列と block 配列が同じ実効プロンプト・同じ生成・同じ
//!     `count_tokens` になること (metadata / top_k / 複数ターン併用時)
//!   - `top_k` の境界 (0 / 1 / 語彙長 / 巨大値 / 型違い) が system 表現に依らず
//!     一貫し、型違いは**両端点で同一の 400 封筒**になること
//!   - 不正 role / 空 messages と system 不正の**検証順序** (role → content →
//!     system) と、両端点で 400 本文が完全一致すること
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。プロンプト末尾は
//! fallback テンプレートの `assistant:` ([UNK] = 20) なので、生成は常に
//! `t5 t6 t7 t8 t9 t10 t11` + EOS (7 トークン)。GPU 不要・`src/` 変更なし。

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

/// 生成の基本ボディ。`messages` は既定で 1 ターン。
fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

/// 複数ターンの会話 (user / assistant / user)。role 交互性は問わない。
fn multi_turn() -> Value {
    json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": "t1"},
        {"role": "user", "content": "t2"},
    ])
}

fn body_with(messages: Value) -> Value {
    let mut body = base_body();
    body["messages"] = messages;
    body
}

async fn nonstream(app: &Router, body: &Value) -> Value {
    let mut body = body.clone();
    body["stream"] = json!(false);
    let (status, v) = post_json(app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    v
}

async fn count_tokens(app: &Router, body: &Value) -> u64 {
    let mut body = body.clone();
    body.as_object_mut().unwrap().remove("stream");
    let (status, v) = post_json(app, COUNT_TOKENS, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {v}"))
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

fn assert_message(v: &Value) {
    assert_eq!(v["type"], "message", "body = {v}");
    assert!(v["content"].is_array(), "content が配列でない: {v}");
    assert!(v["usage"]["input_tokens"].is_u64(), "body = {v}");
    assert!(v["usage"]["output_tokens"].is_u64(), "body = {v}");
}

/// 400 封筒を検証し `error.message` を返す。
fn assert_error_envelope(status: StatusCode, v: &Value) -> String {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_eq!(v["type"], "error", "body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    assert!(
        v.get("content").is_none(),
        "400 なのに message 本文が返った: {v}"
    );
    msg.to_string()
}

/// 両端点で同じ 400 本文になることを確認し、`error.message` を返す。
async fn assert_error_on_both(app: &Router, body: &Value, needle: &str) -> String {
    let (s_msg, v_msg) = post_json(app, MESSAGES, body).await;
    let msg = assert_error_envelope(s_msg, &v_msg);
    assert!(msg.contains(needle), "message に {needle:?} が無い: {msg}");
    let (s_cnt, v_cnt) = post_json(app, COUNT_TOKENS, body).await;
    assert_error_envelope(s_cnt, &v_cnt);
    assert_eq!(v_cnt, v_msg, "端点で 400 本文が違う");
    msg
}

/// 2 つのボディが同じ実効プロンプト・同じ生成になることを確認する。
async fn assert_same_prompt(app: &Router, a: &Value, b: &Value, label: &str) {
    let va = nonstream(app, a).await;
    let vb = nonstream(app, b).await;
    assert_message(&va);
    assert_message(&vb);
    assert_eq!(
        va["usage"]["input_tokens"], vb["usage"]["input_tokens"],
        "{label}: input_tokens が違う"
    );
    assert_eq!(
        va["usage"]["output_tokens"], vb["usage"]["output_tokens"],
        "{label}: output_tokens が違う"
    );
    assert_eq!(va["stop_reason"], vb["stop_reason"], "{label}: stop_reason");
    assert_eq!(text_of(&va), text_of(&vb), "{label}: 生成結果が違う");
    assert_eq!(
        count_tokens(app, a).await,
        count_tokens(app, b).await,
        "{label}: count_tokens が違う"
    );
}

/// 文字列 system と block 配列 system の組 (ブロックは区切り無しで連結される)。
fn system_pairs() -> Vec<(String, Value, Value)> {
    vec![
        (
            "single".to_string(),
            json!("t1 t2"),
            json!([{"type": "text", "text": "t1 t2"}]),
        ),
        (
            "two blocks".to_string(),
            json!("t1 t2"),
            json!([
                {"type": "text", "text": "t1 "},
                {"type": "text", "text": "t2"},
            ]),
        ),
        (
            "cache_control".to_string(),
            json!("abc"),
            json!([{"type": "text", "text": "abc", "cache_control": {"type": "ephemeral"}}]),
        ),
        ("empty".to_string(), json!(""), json!([])),
    ]
}

// ---------------------------------------------------------------------------
// system 表現 × metadata × top_k × 複数ターンの同時指定
// ---------------------------------------------------------------------------

#[tokio::test]
async fn system_forms_equivalent_with_metadata_and_top_k() {
    let app = app();
    for (label, as_string, as_blocks) in system_pairs() {
        let mut a = body_with(multi_turn());
        a["system"] = as_string;
        a["metadata"] = json!({"user_id": "user-3039"});
        a["top_k"] = json!(1);
        a["temperature"] = json!(1.0);

        let mut b = body_with(multi_turn());
        b["system"] = as_blocks;
        b["metadata"] = json!({"user_id": "user-3039"});
        b["top_k"] = json!(1);
        b["temperature"] = json!(1.0);

        assert_same_prompt(&app, &a, &b, &format!("{label}: system + metadata + top_k")).await;

        // metadata は応答へエコーされない。
        let v = nonstream(&app, &a).await;
        assert!(
            v.get("metadata").is_none(),
            "{label}: metadata をエコーしている"
        );
        assert!(
            !v.to_string().contains("user-3039"),
            "{label}: user_id が応答へ漏れている"
        );
        assert_eq!(text_of(&v), GREEDY, "{label}: top_k=1 は argmax で決定論");
    }
}

#[tokio::test]
async fn metadata_shapes_do_not_change_system_equivalence() {
    let app = app();
    let shapes = [
        json!({"user_id": ""}),
        json!({"user_id": 12345}),
        json!({"user_id": {"nested": [true, null]}}),
        json!({"user_id": null, "extra": [1, 2, 3]}),
        json!({}),
        json!([]),
        json!("just-a-string"),
        json!(42),
        Value::Null,
    ];
    for (i, meta) in shapes.iter().enumerate() {
        let mut a = base_body();
        a["system"] = json!("t1 t2");
        a["metadata"] = meta.clone();
        let mut b = base_body();
        b["system"] = json!([{"type": "text", "text": "t1 "}, {"type": "text", "text": "t2"}]);
        b["metadata"] = meta.clone();
        assert_same_prompt(&app, &a, &b, &format!("metadata[{i}]={meta}")).await;
    }
}

// ---------------------------------------------------------------------------
// top_k 境界 × system 表現
// ---------------------------------------------------------------------------

#[tokio::test]
async fn top_k_zero_and_one_are_deterministic_across_system_forms() {
    let app = app();
    for k in [0u64, 1] {
        for (label, as_string, as_blocks) in system_pairs() {
            let mut a = base_body();
            a["system"] = as_string;
            a["temperature"] = json!(1.0);
            a["top_k"] = json!(k);
            let mut b = base_body();
            b["system"] = as_blocks;
            b["temperature"] = json!(1.0);
            b["top_k"] = json!(k);
            assert_same_prompt(&app, &a, &b, &format!("top_k={k}, system={label}")).await;
            let v = nonstream(&app, &a).await;
            assert_eq!(text_of(&v), GREEDY, "top_k={k}, system={label}");
            assert_eq!(v["usage"]["output_tokens"], 8, "top_k={k}, system={label}");
        }
    }
}

#[tokio::test]
async fn top_k_at_and_beyond_vocab_is_deterministic_with_top_p_zero() {
    let app = app();
    // top_p=0.0 は累積確率の先頭で打ち切り argmax に縮退するため、top_k が
    // 語彙長以上でも決定論になる。system 文字列/配列で結果が変わらないこと。
    for k in [16u64, 1_000, u64::MAX] {
        let mut a = base_body();
        a["system"] = json!("t1 t2");
        a["temperature"] = json!(1.0);
        a["top_k"] = json!(k);
        a["top_p"] = json!(0.0);
        let mut b = base_body();
        b["system"] = json!([{"type": "text", "text": "t1 t2"}]);
        b["temperature"] = json!(1.0);
        b["top_k"] = json!(k);
        b["top_p"] = json!(0.0);
        assert_same_prompt(&app, &a, &b, &format!("top_k={k}, top_p=0")).await;
        let v = nonstream(&app, &a).await;
        assert_eq!(text_of(&v), GREEDY, "top_k={k}, top_p=0");
    }
}

#[tokio::test]
async fn top_k_null_is_unspecified_and_string_system_still_greedy() {
    let app = app();
    // temperature=0.0 なら top_k=null (未指定) でも greedy。system 表現に依らない。
    let mut a = base_body();
    a["system"] = json!("t1 t2");
    a["top_k"] = Value::Null;
    let mut b = base_body();
    b["system"] = json!([{"type": "text", "text": "t1 "}, {"type": "text", "text": "t2"}]);
    b["top_k"] = Value::Null;
    assert_same_prompt(&app, &a, &b, "top_k=null").await;
    let v = nonstream(&app, &a).await;
    assert_eq!(text_of(&v), GREEDY);
}

#[tokio::test]
async fn top_k_wrong_types_are_400_identically_on_both_endpoints() {
    let app = app();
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
        body["system"] = json!("t1 t2");
        body["top_k"] = bad.clone();
        let msg = assert_error_on_both(&app, &body, "invalid request body").await;
        // 400 本文は serde の診断 (型/位置) で、入力値の生テキストをそのまま
        // 反射しない (数値は型名としてのみ現れる)。
        assert!(!msg.is_empty(), "bad = {bad}");
    }
}

// ---------------------------------------------------------------------------
// 不正/空 role 列 × system の検証順序
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_and_unknown_roles_are_rejected_with_system_present() {
    let app = app();
    for role in [
        "",
        " ",
        "\t",
        "system",
        "tool",
        "USER",
        "Assistant",
        "user\n",
    ] {
        let mut body = body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": role, "content": "t1"},
        ]));
        body["system"] = json!("t1 t2");
        let msg = assert_error_on_both(&app, &body, "messages[].role").await;
        assert!(
            msg.contains("must be \"user\" or \"assistant\""),
            "role = {role:?}: message = {msg}"
        );
        assert!(
            msg.contains(&format!("got {role:?}")),
            "role = {role:?} が文言に無い: {msg}"
        );
        assert!(
            !msg.contains("system[") && !msg.contains("system must be"),
            "role = {role:?}: system のエラーが先に出た: {msg}"
        );
    }
}

#[tokio::test]
async fn role_error_wins_over_invalid_system() {
    let app = app();
    // prepare_chat は role 検証 → content 変換 → system_to_text の順。
    // 不正 role と不正 system を同時に与えると role の 400 が勝つ。
    let mut body = body_with(json!([{"role": "tool", "content": "t0"}]));
    body["system"] = json!([{"type": "image"}]);
    let msg = assert_error_on_both(&app, &body, "messages[].role").await;
    assert!(!msg.contains("system["), "system のエラーが先に出た: {msg}");

    // content 不正と system 不正では content が勝つ (role は正しい)。
    let mut body = body_with(json!([{"role": "user", "content": []}]));
    body["system"] = json!([{"type": "image"}]);
    let msg = assert_error_on_both(&app, &body, "messages[].content").await;
    assert!(!msg.contains("system["), "system のエラーが先に出た: {msg}");

    // role 不正は content 不正より先 (空 content 配列でも role の 400)。
    let mut body = body_with(json!([{"role": "system", "content": []}]));
    body["system"] = json!("t1");
    let msg = assert_error_on_both(&app, &body, "messages[].role").await;
    assert!(
        !msg.contains("at least one content block"),
        "content のエラーが先に出た: {msg}"
    );
}

#[tokio::test]
async fn empty_or_missing_messages_win_over_system_and_top_k() {
    let app = app();
    let mut empty = body_with(json!([]));
    empty["system"] = json!([{"type": "image"}]);
    empty["top_k"] = json!(0);
    assert_error_on_both(&app, &empty, "at least one message is required").await;

    let mut missing = base_body();
    missing.as_object_mut().unwrap().remove("messages");
    missing["system"] = json!("t1");
    missing["top_k"] = json!(1);
    assert_error_on_both(&app, &missing, "invalid request body").await;

    // top_k の型不正は serde 段階なので role / system より先 (body 全体の 400)。
    let mut bad_k = body_with(json!([{"role": "tool", "content": "t0"}]));
    bad_k["system"] = json!([{"type": "image"}]);
    bad_k["top_k"] = json!(-1);
    assert_error_on_both(&app, &bad_k, "invalid request body").await;
}

// ---------------------------------------------------------------------------
// 有効な role 列 × system 表現: 生成が一致する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn valid_role_sequences_generate_identically_across_system_forms() {
    let app = app();
    let sequences = [
        ("user only", json!([{"role": "user", "content": "t0"}])),
        (
            "user,user",
            json!([
                {"role": "user", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "assistant first",
            json!([
                {"role": "assistant", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "assistant,assistant",
            json!([
                {"role": "assistant", "content": "t0"},
                {"role": "assistant", "content": "t1"},
            ]),
        ),
    ];
    for (label, messages) in sequences {
        for (sys_label, as_string, as_blocks) in system_pairs() {
            let mut a = body_with(messages.clone());
            a["system"] = as_string;
            let mut b = body_with(messages.clone());
            b["system"] = as_blocks;
            assert_same_prompt(&app, &a, &b, &format!("{label} / system={sys_label}")).await;
        }
    }
}

// ---------------------------------------------------------------------------
// 400 の後も通常リクエストが通る (スロット残留なし)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn requests_after_combined_errors_are_processed_normally() {
    let app = app();
    let bad_bodies = [
        body_with(json!([{"role": "tool", "content": "t0"}])),
        body_with(json!([])),
        {
            let mut b = base_body();
            b["top_k"] = json!(-1);
            b
        },
        {
            let mut b = base_body();
            b["system"] = json!([{"type": "image"}]);
            b
        },
    ];
    for body in bad_bodies {
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
    }

    let mut ok = base_body();
    ok["system"] = json!([{"type": "text", "text": "t1 t2"}]);
    ok["metadata"] = json!({"user_id": "after-3039"});
    let v = nonstream(&app, &ok).await;
    assert_eq!(text_of(&v), GREEDY, "after 400: v = {v}");
}
