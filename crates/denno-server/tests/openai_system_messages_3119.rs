//! Task 3119: OpenAI `/v1/chat/completions` の system / developer メッセージ
//! 配置・複数 system の連結・空 content・content parts 配列の監査テスト。
//!
//! 既存ファイルとの役割分担:
//! - `openai_messages_edge_1614.rs`: `messages` 配列の基本形 (system 連結、
//!   parts の無視規則、null/空文字) を広く固定
//! - `openai_chat_roles_edge_2459.rs`: role 受理マトリクスと 400 封筒の厳格さ
//! - 本ファイル: **system / developer の配置と連結の同一性**に限定する
//!   - 複数の system / developer が配列順に 1 本の system へ連結されること
//!   - 会話の途中 (user / assistant の後ろ) に置いた system / developer も
//!     system プロンプトへ畳まれ、出現順が保たれること
//!   - null / 空文字 / 空 parts / 非テキスト parts のみ の system が
//!     system プロンプトを変えない (空行を足さない) こと
//!   - system の content parts 配列が文字列と同じテキストへ連結されること
//!   - system / developer だけの配列 (空 content でも) が 400 になること
//!   - user / assistant の空 content が相互に同一の実効プロンプトになること
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。プロンプト末尾は
//! fallback テンプレートの `assistant:` なので、user 発話で終わる会話の生成は
//! 常に `t5 t6 t7 t8 t9 t10 t11` (7 トークン) + EOS になる。GPU 不要・
//! `src/` の数値経路は変更しない。
//!
//! 注: テスト用 tokenizer は空白 pre-tokenizer のため、空 system が生む余分な
//! 改行は `prompt_tokens` に現れない。空行の混入そのものは
//! `src/openai.rs` の単体テスト `system_merge_tests_3119` が直接固定する。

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

const CHAT: &str = "/v1/chat/completions";

/// greedy 時の全文 (EOS の直前まで)。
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

async fn post_raw(app: &Router, body: &Value) -> (StatusCode, String, String) {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post(app: &Router, body: &Value) -> (StatusCode, Value) {
    let (status, _ct, text) = post_raw(app, body).await;
    let v = serde_json::from_str(&text).unwrap_or_else(|_| panic!("JSON でない: {text}"));
    (status, v)
}

/// 基本ボディ。`messages` だけ差し替えて使う。
fn body_with(messages: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": messages,
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn prompt_tokens(v: &Value) -> u64 {
    v["usage"]["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.prompt_tokens が無い: {v}"))
}

fn content_of(v: &Value) -> String {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("choices[0].message.content が文字列でない: {v}"))
        .to_string()
}

/// 200 応答が `chat.completion` の封筒として妥当であること。
fn assert_completion(v: &Value) {
    assert_eq!(v["object"], "chat.completion", "body = {v}");
    assert!(
        v["id"]
            .as_str()
            .unwrap_or_default()
            .starts_with("chatcmpl-"),
        "id = {}",
        v["id"]
    );
    assert_eq!(v["model"], "denno-test");
    assert_eq!(v["choices"][0]["index"], 0);
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    let p = prompt_tokens(v);
    let c = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(v["usage"]["total_tokens"].as_u64().unwrap(), p + c);
}

async fn ok(app: &Router, body: &Value, label: &str) -> Value {
    let (status, v) = post(app, body).await;
    assert_eq!(status, StatusCode::OK, "{label}: body = {v}");
    assert_completion(&v);
    v
}

/// 2 つのボディが同じ実効プロンプト・同じ生成結果になることを確認する。
async fn assert_same_prompt(app: &Router, a: &Value, b: &Value, label: &str) {
    let va = ok(app, a, label).await;
    let vb = ok(app, b, label).await;
    assert_eq!(
        prompt_tokens(&va),
        prompt_tokens(&vb),
        "{label}: prompt_tokens が違う ({va} / {vb})"
    );
    assert_eq!(content_of(&va), content_of(&vb), "{label}: 生成結果が違う");
    assert_eq!(va["usage"], vb["usage"], "{label}: usage が違う");
    assert_eq!(content_of(&va), GREEDY, "{label}: greedy 出力が違う");
}

// ---------------------------------------------------------------------------
// 複数 system / developer の連結
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multiple_system_and_developer_messages_join_in_order() {
    let app = app();

    // system / developer を交互に 5 本。改行で連結した単一 system と同一。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "system", "content": "t1"},
            {"role": "developer", "content": "t2"},
            {"role": "system", "content": "t3"},
            {"role": "developer", "content": "t4"},
            {"role": "system", "content": "t5"},
            {"role": "user", "content": "t0"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1\nt2\nt3\nt4\nt5"},
            {"role": "user", "content": "t0"},
        ])),
        "system 5 本の連結",
    )
    .await;

    // 順序の厳密な検証は token 数では観測できない (同じ語の並べ替えは
    // prompt_tokens が一致する) ため、`src/openai.rs` の単体テスト
    // `multiple_system_and_developer_messages_join_in_order` が
    // `Some("a\nb\nc")` を直接固定する。ここでは両方が 200 で同じ長さの
    // プロンプトになることだけ確認する。
    let forward = ok(
        &app,
        &body_with(json!([
            {"role": "system", "content": "t1"},
            {"role": "developer", "content": "t2"},
            {"role": "user", "content": "t0"},
        ])),
        "system,developer,user",
    )
    .await;
    let reversed = ok(
        &app,
        &body_with(json!([
            {"role": "developer", "content": "t2"},
            {"role": "system", "content": "t1"},
            {"role": "user", "content": "t0"},
        ])),
        "developer,system,user",
    )
    .await;
    assert_eq!(
        prompt_tokens(&forward),
        prompt_tokens(&reversed),
        "同じ語の並べ替えで prompt_tokens が変わった: {forward} / {reversed}"
    );
}

#[tokio::test]
async fn multiple_system_messages_with_parts_merge_like_one_string() {
    let app = app();
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "system", "content": [
                {"type": "text", "text": "t1 "},
                {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                {"type": "input_text", "text": "t2"},
            ]},
            {"role": "developer", "content": [{"type": "text", "text": " t3"}]},
            {"role": "user", "content": "t0"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1 t2\n t3"},
            {"role": "user", "content": "t0"},
        ])),
        "parts を含む system 連結",
    )
    .await;
}

// ---------------------------------------------------------------------------
// 会話途中の system / developer
// ---------------------------------------------------------------------------

#[tokio::test]
async fn mid_conversation_system_messages_are_hoisted_in_occurrence_order() {
    let app = app();

    // user の後ろ、assistant の後ろに置いた system / developer も system へ畳まれる。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "system", "content": "t1"},
            {"role": "assistant", "content": "t2"},
            {"role": "developer", "content": "t3"},
            {"role": "user", "content": "t4"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1\nt3"},
            {"role": "user", "content": "t0"},
            {"role": "assistant", "content": "t2"},
            {"role": "user", "content": "t4"},
        ])),
        "会話途中の system / developer",
    )
    .await;

    // system を先頭へ移しても同じ (位置に依存しない)。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "system", "content": "t1"},
            {"role": "user", "content": "t0"},
            {"role": "system", "content": "t3"},
            {"role": "user", "content": "t2"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1\nt3"},
            {"role": "user", "content": "t0"},
            {"role": "user", "content": "t2"},
        ])),
        "先頭と途中の system",
    )
    .await;
}

// ---------------------------------------------------------------------------
// null / 空 content
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_system_content_forms_do_not_change_the_prompt() {
    let app = app();
    let baseline = body_with(json!([
        {"role": "system", "content": "t1"},
        {"role": "user", "content": "t0"},
    ]));
    let empty_forms = [
        ("null", Value::Null),
        ("空文字", json!("")),
        ("空配列", json!([])),
        (
            "非テキスト part のみ",
            json!([{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]),
        ),
        (
            "text 以外の混合",
            json!([
                {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                {"type": "audio", "audio": {"data": "x"}},
            ]),
        ),
    ];

    for role in ["system", "developer"] {
        // 単独の空 system は「system 省略」と同じ。
        let omitted = body_with(json!([{"role": "user", "content": "t0"}]));
        for (label, content) in &empty_forms {
            let body = body_with(json!([
                {"role": role, "content": content},
                {"role": "user", "content": "t0"},
            ]));
            assert_same_prompt(
                &app,
                &omitted,
                &body,
                &format!("{role} のみ content={label}"),
            )
            .await;
        }

        // 非空 system の前後に挟んでも、非空 system 1 本と同じ実効プロンプト。
        for (label, content) in &empty_forms {
            let body = body_with(json!([
                {"role": role, "content": content},
                {"role": "system", "content": "t1"},
                {"role": role, "content": content},
                {"role": "user", "content": "t0"},
            ]));
            assert_same_prompt(
                &app,
                &baseline,
                &body,
                &format!("{role} が空 content ({label}) を挟む"),
            )
            .await;
        }
    }
}

#[tokio::test]
async fn empty_user_and_assistant_content_forms_match_each_other() {
    let app = app();
    let empty_forms = [
        ("null", Value::Null),
        ("空文字", json!("")),
        ("空配列", json!([])),
        (
            "非テキスト part のみ",
            json!([{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]),
        ),
    ];

    for role in ["user", "assistant"] {
        let baseline = body_with(json!([{"role": role, "content": Value::Null}]));
        for (label, content) in &empty_forms {
            let body = body_with(json!([{"role": role, "content": content}]));
            assert_same_prompt(&app, &baseline, &body, &format!("{role} content={label}")).await;
        }
    }
}

// ---------------------------------------------------------------------------
// content parts 配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn system_content_parts_concatenate_text_in_order() {
    let app = app();

    // text / input_text / 生文字列は順に連結し、非テキスト part と
    // text が文字列でない part は無視する。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "system", "content": [
                {"type": "text", "text": "t1 "},
                {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                {"type": "input_text", "text": "t2"},
                {"type": "text", "text": 7},
                " t3",
            ]},
            {"role": "user", "content": "t0"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1 t2 t3"},
            {"role": "user", "content": "t0"},
        ])),
        "system の text parts",
    )
    .await;

    // 巨大な非テキスト payload は実効プロンプトへ影響しない。
    let long_url = format!("data:image/png;base64,{}", "A".repeat(4096));
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "system", "content": [
                {"type": "text", "text": "t1"},
                {"type": "image_url", "image_url": {"url": long_url}},
            ]},
            {"role": "user", "content": "t0"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1"},
            {"role": "user", "content": "t0"},
        ])),
        "巨大な image_url を含む system parts",
    )
    .await;
}

// ---------------------------------------------------------------------------
// system / developer だけの配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn system_only_messages_are_400_even_with_empty_content() {
    let app = app();
    let cases = [
        ("system 1 本", json!([{"role": "system", "content": "t1"}])),
        (
            "system + developer",
            json!([
                {"role": "system", "content": "t1"},
                {"role": "developer", "content": "t2"},
            ]),
        ),
        (
            "空 content の system のみ",
            json!([{"role": "system", "content": Value::Null}]),
        ),
        (
            "空 content の system + 非空 developer",
            json!([
                {"role": "system", "content": ""},
                {"role": "developer", "content": "t2"},
            ]),
        ),
        (
            "parts の system のみ",
            json!([
                {"role": "system", "content": [{"type": "text", "text": "t1"}]},
            ]),
        ),
    ];

    for (label, messages) in cases {
        let (status, ct, text) = post_raw(&app, &body_with(messages)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{label}: {text}");
        assert!(
            ct.starts_with("application/json"),
            "{label}: content-type = {ct:?}"
        );
        let v: Value = serde_json::from_str(&text)
            .unwrap_or_else(|_| panic!("{label}: 400 本文が JSON でない: {text}"));
        assert_eq!(
            v["error"]["param"], "messages",
            "{label}: param が違う: {v}"
        );
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("at least one user or assistant"),
            "{label}: message が違う: {v}"
        );
        for absent in ["choices", "object", "usage"] {
            assert!(v.get(absent).is_none(), "{label}: {absent} が混ざった: {v}");
        }
    }
}
