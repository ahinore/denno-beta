//! Task 2459: OpenAI `/v1/chat/completions` の System / Developer / User /
//! Assistant role 境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `openai_messages_edge_1614.rs`: `messages` 配列の形 (system 連結、parts の
//!   無視規則、null/空文字、未知 role の index、tool/function 別名) を広く固定
//! - `openai_chat.rs`: 非ストリーム / SSE の応答形と `/v1/messages` との一致
//! - 本ファイル: **role の受理マトリクスと 400 封筒の厳格さ**に限定する
//!   - system / developer / user / assistant の全組み合わせが 200 になり、
//!     応答が `chat.completion` の封筒として妥当であること
//!   - system / developer の**位置**が結果に影響しない (user の後ろでも
//!     system プロンプトへ畳まれる) こと
//!   - assistant 先頭・assistant 単独・連続同一 role を拒否しないこと
//!   - role の大文字小文字・前後空白・未知値を index 付き 400 にすること
//!   - role が非文字列 / 欠落のときは本文デコード 400 (`param` なし) にすること
//!   - 空 / null / parts 配列の content が role ごとに同じ実効プロンプトに
//!     なること (system は省略と同一、user / assistant は相互に同一)
//!   - 400 封筒が `{"error": {message, type, param, code}}` の 4 キーだけで
//!     あること (`choices` / `object` / `usage` を混ぜない)
//!
//! fixture は `dummy_engine` (greedy, 語彙 16, EOS = 12)。プロンプト末尾は
//! fallback テンプレートの `assistant:` なので、user 発話で終わる会話の生成は
//! 常に `t5 t6 t7 t8 t9 t10 t11` (7 トークン) + EOS になる。GPU 不要・
//! `src/` 変更なし。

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

/// 生の本文と content-type を返す (400 封筒のヘッダ検証用)。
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
    assert!(
        v["created"].as_u64().unwrap_or(0) > 0,
        "created = {}",
        v["created"]
    );
    assert_eq!(v["model"], "denno-test");
    assert!(v["system_fingerprint"].is_string(), "body = {v}");
    assert_eq!(v["choices"][0]["index"], 0);
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    let fr = v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_default();
    assert!(fr == "stop" || fr == "length", "finish_reason = {fr}");
    let p = prompt_tokens(v);
    let c = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(v["usage"]["total_tokens"].as_u64().unwrap(), p + c);
}

/// 400 封筒を厳格に検証する (`error` の 4 キーだけ、code は null)。
fn assert_strict_error(status: StatusCode, ct: &str, v: &Value) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert!(
        ct.starts_with("application/json"),
        "content-type = {ct:?} (body = {v})"
    );
    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("本文が object でない: {v}"));
    assert_eq!(top.len(), 1, "トップレベルに余分なキー: {v}");
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut keys: Vec<&str> = err.keys().map(|k| k.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "error のキー: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert!(
        !v["error"]["message"].as_str().unwrap_or_default().is_empty(),
        "body = {v}"
    );
    assert!(v["error"]["code"].is_null(), "code が null でない: {v}");
    for absent in ["choices", "object", "usage", "id"] {
        assert!(v.get(absent).is_none(), "{absent} が 400 に混ざった: {v}");
    }
}

/// 2 つのボディが同じ実効プロンプト・同じ生成結果になることを確認する。
async fn assert_same_prompt(app: &Router, a: &Value, b: &Value, label: &str) {
    let (sa, va) = post(app, a).await;
    assert_eq!(sa, StatusCode::OK, "{label}: body = {va}");
    let (sb, vb) = post(app, b).await;
    assert_eq!(sb, StatusCode::OK, "{label}: body = {vb}");
    assert_completion(&va);
    assert_completion(&vb);
    assert_eq!(
        prompt_tokens(&va),
        prompt_tokens(&vb),
        "{label}: prompt_tokens が違う ({va} / {vb})"
    );
    assert_eq!(content_of(&va), content_of(&vb), "{label}: 生成結果が違う");
    assert_eq!(va["usage"], vb["usage"], "{label}: usage が違う");
}

/// 200 を確認し、封筒の妥当性だけ検証して返す。
async fn ok(app: &Router, body: &Value, label: &str) -> Value {
    let (status, v) = post(app, body).await;
    assert_eq!(status, StatusCode::OK, "{label}: body = {v}");
    assert_completion(&v);
    v
}

/// 400 を厳格検証し、`error.param` を返す。
async fn bad(app: &Router, body: &Value, label: &str) -> Value {
    let (status, ct, text) = post_raw(app, body).await;
    let v: Value = serde_json::from_str(&text)
        .unwrap_or_else(|_| panic!("{label}: 400 本文が JSON でない: {text}"));
    assert_strict_error(status, &ct, &v);
    v
}

// ---------------------------------------------------------------------------
// role マトリクス (system / developer / user / assistant)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn all_standard_roles_are_accepted_in_one_conversation() {
    let app = app();
    let v = ok(
        &app,
        &body_with(json!([
            {"role": "system", "content": "be terse"},
            {"role": "developer", "content": "no prose"},
            {"role": "user", "content": "t0"},
            {"role": "assistant", "content": "t1"},
            {"role": "user", "content": "t2"},
        ])),
        "system+developer+user+assistant+user",
    )
    .await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "body = {v}");
    assert_eq!(content_of(&v), GREEDY, "body = {v}");
}

#[tokio::test]
async fn each_standard_role_alone_is_accepted() {
    let app = app();
    for (label, messages) in [
        ("user only", json!([{"role": "user", "content": "t0"}])),
        (
            "system + user",
            json!([
                {"role": "system", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "developer + user",
            json!([
                {"role": "developer", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "assistant only",
            json!([{"role": "assistant", "content": "t0"}]),
        ),
        (
            "assistant first",
            json!([
                {"role": "assistant", "content": "t0"},
                {"role": "user", "content": "t1"},
            ]),
        ),
        (
            "user + assistant",
            json!([
                {"role": "user", "content": "t0"},
                {"role": "assistant", "content": "t1"},
            ]),
        ),
    ] {
        ok(&app, &body_with(messages), label).await;
    }
}

#[tokio::test]
async fn consecutive_same_roles_are_accepted() {
    let app = app();
    for (label, messages) in [
        (
            "user,user",
            json!([
                {"role": "user", "content": "t0"},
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
        (
            "system,system,user",
            json!([
                {"role": "system", "content": "t0"},
                {"role": "system", "content": "t1"},
                {"role": "user", "content": "t2"},
            ]),
        ),
    ] {
        ok(&app, &body_with(messages), label).await;
    }
}

#[tokio::test]
async fn system_and_developer_position_does_not_change_the_prompt() {
    let app = app();
    // user の後ろに置いた system も system プロンプトへ畳まれる (会話順に残らない)。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "system", "content": "t1"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1"},
            {"role": "user", "content": "t0"},
        ])),
        "system が user の後ろ",
    )
    .await;

    // 途中に挟まった system / developer は出現順に連結される。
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
        "system が会話の途中",
    )
    .await;
}

// ---------------------------------------------------------------------------
// 未知 role / 非文字列 role
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_roles_are_400_with_the_actual_index() {
    let app = app();
    for role in [
        "wizard",
        "System",
        "SYSTEM",
        "User",
        "USER",
        "Assistant",
        "assistant ",
        " assistant",
        "",
        "developer ",
        "tools",
    ] {
        let v = bad(
            &app,
            &body_with(json!([{"role": role, "content": "t0"}])),
            &format!("role = {role:?}"),
        )
        .await;
        assert_eq!(
            v["error"]["param"], "messages[0].role",
            "role = {role:?}: {v}"
        );
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("unsupported role"), "role = {role:?}: {msg}");
        assert!(
            msg.contains("system, developer, user, assistant, tool or function"),
            "role = {role:?}: {msg}"
        );
    }

    // index は元の配列位置 (system を挟んでもずれない)。
    let v = bad(
        &app,
        &body_with(json!([
            {"role": "system", "content": "t0"},
            {"role": "user", "content": "t1"},
            {"role": "critic", "content": "t2"},
        ])),
        "2 件目の後ろの未知 role",
    )
    .await;
    assert_eq!(v["error"]["param"], "messages[2].role", "body = {v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("critic"));
}

#[tokio::test]
async fn non_string_or_missing_role_is_a_body_error_without_param() {
    let app = app();
    for (label, messages) in [
        ("role 欠落", json!([{"content": "t0"}])),
        ("role 数値", json!([{"role": 42, "content": "t0"}])),
        ("role null", json!([{"role": null, "content": "t0"}])),
        ("role 配列", json!([{"role": ["user"], "content": "t0"}])),
        (
            "role object",
            json!([{"role": {"name": "user"}, "content": "t0"}]),
        ),
    ] {
        let v = bad(&app, &body_with(messages), label).await;
        assert!(
            v["error"]["param"].is_null(),
            "{label}: param が付いた: {v}"
        );
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.starts_with("invalid request body"), "{label}: {msg}");
    }
}

#[tokio::test]
async fn messages_shape_errors_are_400_with_messages_param_or_body_error() {
    let app = app();

    // 空配列。
    let v = bad(&app, &body_with(json!([])), "messages 空").await;
    assert_eq!(v["error"]["param"], "messages", "body = {v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("at least one message"),
        "body = {v}"
    );

    // system / developer だけ (会話本体が無い)。
    for (label, messages) in [
        ("system only", json!([{"role": "system", "content": "t0"}])),
        (
            "developer only",
            json!([{"role": "developer", "content": "t0"}]),
        ),
        (
            "system + developer",
            json!([
                {"role": "system", "content": "t0"},
                {"role": "developer", "content": "t1"},
            ]),
        ),
    ] {
        let v = bad(&app, &body_with(messages), label).await;
        assert_eq!(v["error"]["param"], "messages", "{label}: {v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("at least one user or assistant"),
            "{label}: {v}"
        );
    }

    // 欠落 / null / 非配列 / 要素が object でない → 本文デコード 400 (param なし)。
    let mut missing = body_with(json!([]));
    missing.as_object_mut().unwrap().remove("messages");
    for (label, body) in [
        ("messages 欠落", missing),
        ("messages null", body_with(Value::Null)),
        ("messages object", body_with(json!({}))),
        ("messages 文字列", body_with(json!("t0"))),
        ("messages 数値", body_with(json!(1))),
        ("messages 内 null", body_with(json!([null]))),
        ("messages 内 文字列", body_with(json!(["user"]))),
    ] {
        let v = bad(&app, &body, label).await;
        assert!(v["error"]["param"].is_null(), "{label}: {v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("invalid request body"),
            "{label}: {v}"
        );
    }
}

// ---------------------------------------------------------------------------
// content: 空 / null / parts 配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_null_and_empty_parts_content_match_for_every_role() {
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

    // system / developer: 省略した system と同じ実効プロンプト。
    let omitted = body_with(json!([{"role": "user", "content": "t0"}]));
    for role in ["system", "developer"] {
        for (label, content) in &empty_forms {
            let body = body_with(json!([
                {"role": role, "content": content},
                {"role": "user", "content": "t0"},
            ]));
            assert_same_prompt(&app, &omitted, &body, &format!("{role} content={label}")).await;
        }
    }

    // user / assistant: 空形式どうしが一致する。
    let user_null = body_with(json!([{"role": "user", "content": Value::Null}]));
    for (label, content) in &empty_forms {
        let body = body_with(json!([{"role": "user", "content": content}]));
        assert_same_prompt(&app, &user_null, &body, &format!("user content={label}")).await;
    }
    let assistant_null = body_with(json!([{"role": "assistant", "content": Value::Null}]));
    for (label, content) in &empty_forms {
        let body = body_with(json!([{"role": "assistant", "content": content}]));
        assert_same_prompt(
            &app,
            &assistant_null,
            &body,
            &format!("assistant content={label}"),
        )
        .await;
    }
}

#[tokio::test]
async fn array_content_parts_concatenate_text_for_every_role() {
    let app = app();

    // system: 複数 text part は連結される。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "system", "content": [
                {"type": "text", "text": "t1 "},
                {"type": "text", "text": "t2"},
            ]},
            {"role": "user", "content": "t0"},
        ])),
        &body_with(json!([
            {"role": "system", "content": "t1 t2"},
            {"role": "user", "content": "t0"},
        ])),
        "system の parts",
    )
    .await;

    // user: text / input_text / 生文字列の要素を順に連結し、他は無視する。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "user", "content": [
                {"type": "text", "text": "t0"},
                {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                {"type": "input_text", "text": " t1"},
                {"type": "text", "text": 7},
                " t2",
            ]},
        ])),
        &body_with(json!([{"role": "user", "content": "t0 t1 t2"}])),
        "user の parts",
    )
    .await;

    // assistant: parts も文字列と同じに扱う。
    assert_same_prompt(
        &app,
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "t1"},
                {"type": "text", "text": " t2"},
            ]},
            {"role": "user", "content": "t3"},
        ])),
        &body_with(json!([
            {"role": "user", "content": "t0"},
            {"role": "assistant", "content": "t1 t2"},
            {"role": "user", "content": "t3"},
        ])),
        "assistant の parts",
    )
    .await;
}

#[tokio::test]
async fn scalar_content_is_stringified() {
    let app = app();
    // content_to_text は文字列 / 配列以外を JSON の文字列表現にする。
    for (label, scalar, text) in [
        ("数値", json!(42), "42"),
        ("真偽値", json!(true), "true"),
        ("object", json!({"a": 1}), "{\"a\":1}"),
    ] {
        assert_same_prompt(
            &app,
            &body_with(json!([{"role": "user", "content": scalar}])),
            &body_with(json!([{"role": "user", "content": text}])),
            label,
        )
        .await;
    }
}

// ---------------------------------------------------------------------------
// 400 封筒の厳格さ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_envelopes_are_strict_openai_shape() {
    let app = app();
    // 代表的な 400 をすべて同じ検証器に通す (assert_strict_error は bad() 内)。
    let cases = [
        ("messages 空", body_with(json!([]))),
        (
            "system のみ",
            body_with(json!([{"role": "system", "content": "t0"}])),
        ),
        (
            "未知 role",
            body_with(json!([{"role": "wizard", "content": "t0"}])),
        ),
        (
            "role 非文字列",
            body_with(json!([{"role": 42, "content": "t0"}])),
        ),
        ("messages 欠落", {
            let mut b = body_with(json!([]));
            b.as_object_mut().unwrap().remove("messages");
            b
        }),
    ];
    for (label, body) in cases {
        bad(&app, &body, label).await;
    }

    // 壊れた JSON も同じ 4 キー封筒。
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from("{\"messages\": "))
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
    let v: Value = serde_json::from_slice(&bytes).expect("400 本文が JSON でない");
    assert_strict_error(status, &ct, &v);
    assert!(v["error"]["param"].is_null(), "body = {v}");
}

#[tokio::test]
async fn success_envelope_has_no_error_key() {
    let app = app();
    let v = ok(
        &app,
        &body_with(json!([{"role": "user", "content": "t0"}])),
        "user only",
    )
    .await;
    assert!(v.get("error").is_none(), "200 に error が混ざった: {v}");
    assert!(v["choices"].is_array(), "body = {v}");
}
