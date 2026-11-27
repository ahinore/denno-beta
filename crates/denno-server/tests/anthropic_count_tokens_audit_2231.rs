//! Task 2231: `/v1/messages/count_tokens` の入力検証パリティ / 認証 /
//! 不正入力の監査。
//!
//! 監査項目:
//! 1. text / system / tools / tool_use / tool_result を一貫して数え、
//!    同じ本文の `/v1/messages` の `usage.input_tokens` と一致する。
//! 2. 不正・空の本文は Anthropic 封筒の 400 (未知モデルは 404) で、
//!    ボディ由来の引用値は `<redacted>` に伏せられる (秘密を反射しない)。
//! 3. 認証は本文のパースより先に効く (未認証 + 壊れた本文でも 401)。
//! 4. 生成中 (推論キューが塞がっている) でも 200 を返し、
//!    スケジューラ / KV スロットを 1 つも消費しない。
//! 5. drain 中は `/v1/messages` と同じ 503 overloaded_error
//!    (docs/api.md の契約)。
//!
//! fixture は `tests/count_tokens_edge_1506.rs` と同じ (dummy モデル +
//! tools を描画する最小テンプレート)。GPU 不要・実モデル不要。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{DummyModel, KvSensitiveModel, TOKENIZER_JSON};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Limits, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// tools の name / description と messages を素直に並べる最小テンプレート。
/// Whitespace 前処理の WordLevel 語彙なので、区切りは空白で入れる。
const TEMPLATE: &str = "{% for m in messages %}{{ m.role }} {{ m.content }} \
{% endfor %}{% if tools %}{% for t in tools %}{{ t.function.name }} \
{{ t.function.description }} {% endfor %}{% endif %}assistant";

fn test_tokenizer() -> DennoTokenizer {
    DennoTokenizer::from_json_str(TOKENIZER_JSON, Some(TEMPLATE.to_string())).unwrap()
}

fn app_with(
    api_key: Option<&str>,
    model: Box<dyn denno_engine::model::Model>,
    max_queue: usize,
) -> (Router, Arc<AppState>) {
    let engine = Engine::from_parts(model, test_tokenizer(), "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), max_queue, Limits::default());
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    let app = denno_server::router(state.clone());
    (app, state)
}

fn test_app() -> (Router, Arc<AppState>) {
    app_with(None, Box::new(DummyModel), 8)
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

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, String) {
    post_raw(app, uri, &body.to_string()).await
}

async fn post_with_key(
    app: &Router,
    uri: &str,
    body: &str,
    header: (&str, &str),
) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .header(header.0, header.1)
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// count_tokens の `{"input_tokens": N}` を読む。
async fn count_tokens(app: &Router, body: &Value) -> u64 {
    let (status, text) = post_json(app, "/v1/messages/count_tokens", body).await;
    assert_eq!(status, StatusCode::OK, "count_tokens body = {text}");
    let v: Value = serde_json::from_str(&text).expect("count_tokens が JSON でない");
    v["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("input_tokens が数値でない: {v}"))
}

/// `/v1/messages` の `usage.input_tokens` を読む。
async fn usage_input_tokens(app: &Router, body: &Value) -> u64 {
    let (status, text) = post_json(app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "messages body = {text}");
    let v: Value = serde_json::from_str(&text).expect("/v1/messages が JSON でない");
    v["usage"]["input_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.input_tokens が数値でない: {v}"))
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn tool_defs() -> Value {
    json!([
        {
            "name": "t3",
            "description": "t4",
            "input_schema": {"type": "object", "properties": {}}
        }
    ])
}

// ---------------------------------------------------------------------------
// 1. text / system / tools / tool_use / tool_result の一貫性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn counts_every_block_kind_and_matches_generation_usage() {
    let (app, _state) = test_app();

    // text のみ
    let text_only = base_body();
    let n_text = count_tokens(&app, &text_only).await;
    assert!(n_text > 0, "text だけで 0 トークン: {n_text}");

    // system を足すと増える
    let mut with_system = text_only.clone();
    with_system["system"] = json!("t1 t2");
    let n_system = count_tokens(&app, &with_system).await;
    assert!(
        n_system > n_text,
        "system が数えられていない (text={n_text}, system={n_system})"
    );

    // tools を足すと増える
    let mut with_tools = with_system.clone();
    with_tools["tools"] = tool_defs();
    let n_tools = count_tokens(&app, &with_tools).await;
    assert!(
        n_tools > n_system,
        "tools 宣言が数えられていない (system={n_system}, tools={n_tools})"
    );

    // tool_use / tool_result 履歴
    let mut history = with_tools.clone();
    history["messages"] = json!([
        {"role": "user", "content": "t0"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "t2 "},
            {"type": "tool_use", "id": "call-1", "name": "t3", "input": {"x": "t4"}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call-1", "content": "t5"}
        ]}
    ]);
    let n_history = count_tokens(&app, &history).await;

    // tool_result の本文が長くなれば増える (内容が prompt に入っている証拠)
    let mut longer = history.clone();
    longer["messages"][2]["content"][0]["content"] = json!("t5 t6 t7 t8");
    let n_longer = count_tokens(&app, &longer).await;
    assert!(
        n_longer > n_history,
        "tool_result の本文が数えられていない (short={n_history}, long={n_longer})"
    );

    // すべて /v1/messages の usage.input_tokens と一致する
    for (label, body, want) in [
        ("text", &text_only, n_text),
        ("system", &with_system, n_system),
        ("tools", &with_tools, n_tools),
        ("tool_use/tool_result", &history, n_history),
        ("tool_result long", &longer, n_longer),
    ] {
        let got = usage_input_tokens(&app, body).await;
        assert_eq!(
            got, want,
            "{label}: count_tokens({want}) と usage.input_tokens({got}) が不一致"
        );
    }
}

#[tokio::test]
async fn count_tokens_consumes_no_engine_slots_or_queue() {
    let (app, state) = test_app();
    let body = base_body();

    let a = count_tokens(&app, &body).await;
    let b = count_tokens(&app, &body).await;
    assert_eq!(a, b, "同じ本文で count が変わった");

    assert_eq!(
        state.scheduler.in_flight(),
        0,
        "count_tokens がスケジューラにジョブを積んでいる"
    );
    let g = state.engine.lock().unwrap();
    assert_eq!(
        g.slot_busy_count(),
        0,
        "count_tokens が KV スロットを掴んでいる"
    );
    assert_eq!(
        g.slot_reserved_total(),
        0,
        "count_tokens が KV 予約を取っている"
    );
}

// ---------------------------------------------------------------------------
// 2. 不正・空の本文: 封筒と伏せ字
// ---------------------------------------------------------------------------

/// 400 / 404 の本文が Anthropic 封筒で、`/v1/messages` と完全一致することを
/// 確かめる。`secret` を渡したら本文に現れてはならない。
async fn assert_error_parity(app: &Router, label: &str, raw: &str, secret: Option<&str>) {
    let (s_msg, b_msg) = post_raw(app, "/v1/messages", raw).await;
    let (s_cnt, b_cnt) = post_raw(app, "/v1/messages/count_tokens", raw).await;
    assert_eq!(
        s_cnt, s_msg,
        "{label}: status 不一致 (messages={s_msg}, count_tokens={s_cnt})"
    );
    assert!(
        s_cnt == StatusCode::BAD_REQUEST || s_cnt == StatusCode::NOT_FOUND,
        "{label}: 想定外 status {s_cnt} body={b_cnt}"
    );
    let v: Value = serde_json::from_str(&b_cnt)
        .unwrap_or_else(|_| panic!("{label}: count_tokens のエラーが JSON でない: {b_cnt}"));
    assert_eq!(v["type"], "error", "{label}: Anthropic 封筒でない: {b_cnt}");
    assert!(
        v["error"]["type"].is_string(),
        "{label}: error.type が無い: {b_cnt}"
    );
    assert!(
        v["error"]["message"].is_string(),
        "{label}: error.message が無い: {b_cnt}"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&b_msg).unwrap(),
        v,
        "{label}: /v1/messages とエラー本文が不一致"
    );
    if let Some(secret) = secret {
        assert!(
            !b_cnt.contains(secret),
            "{label}: 400 本文が送信値を反射した: {b_cnt}"
        );
    }
}

#[tokio::test]
async fn invalid_bodies_are_anthropic_400_envelopes() {
    let (app, _state) = test_app();

    let mut empty_messages = base_body();
    empty_messages["messages"] = json!([]);

    let mut bad_role = base_body();
    bad_role["messages"] = json!([{"role": "system", "content": "t0"}]);

    let mut choice_without_tools = base_body();
    choice_without_tools["tool_choice"] = json!("any");

    let mut undefined_tool = base_body();
    undefined_tool["tools"] = tool_defs();
    undefined_tool["tool_choice"] = json!({"type": "tool", "name": "t9"});

    let mut bad_schema = base_body();
    bad_schema["tools"] = json!([{"name": "t3", "input_schema": ["not", "an", "object"]}]);

    let mut bad_system = base_body();
    bad_system["system"] = json!(42);

    let mut bad_thinking = base_body();
    bad_thinking["thinking"] = json!({"type": "mystery"});

    let mut unknown_model = base_body();
    unknown_model["model"] = json!("no-such-model-2231");

    let cases: Vec<(&str, Value)> = vec![
        ("messages 空", empty_messages),
        ("role 不正", bad_role),
        ("tool_choice に tools 無し", choice_without_tools),
        ("未定義ツール名", undefined_tool),
        ("input_schema 非 object", bad_schema),
        ("system が数値", bad_system),
        ("thinking 不正", bad_thinking),
        ("未知モデル (404)", unknown_model),
    ];
    for (label, body) in cases {
        assert_error_parity(&app, label, &body.to_string(), None).await;
    }

    // 空ボディと壊れた JSON。
    for raw in ["", "{\"messages\": ", "not json"] {
        assert_error_parity(&app, "壊れた JSON", raw, None).await;
    }
}

#[tokio::test]
async fn invalid_body_quoted_values_are_redacted() {
    let (app, _state) = test_app();

    // 型エラーを起こす値 (serde が引用する) に秘密を入れる。
    let secret = "sk-leaked-2231-secret";
    // パース段階で落ちる本文 (serde の引用値が伏せられる)。
    let parse_errors = [
        json!({
            "model": "denno-test",
            "messages": secret,
            "max_tokens": 5,
        })
        .to_string(),
        json!({
            "model": "denno-test",
            "messages": [{"role": "user", "content": "t0"}],
            "max_tokens": secret,
        })
        .to_string(),
    ];
    for raw in &parse_errors {
        let (status, text) = post_raw(&app, "/v1/messages/count_tokens", raw).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body = {text}");
        assert!(
            !text.contains(secret),
            "400 本文がボディの値を反射した: {text}"
        );
        assert!(
            text.contains("<redacted>"),
            "引用値が伏せられていない: {text}"
        );
        // /v1/messages と同文 (同じ redaction 経路)。
        let (s_msg, b_msg) = post_raw(&app, "/v1/messages", raw).await;
        assert_eq!(s_msg, status);
        assert_eq!(
            serde_json::from_str::<Value>(&b_msg).unwrap(),
            serde_json::from_str::<Value>(&text).unwrap()
        );
    }

    // 意味検証で落ちる本文: 固定文言で、値は反射しない
    // (引用値が無いので `<redacted>` は付かない)。
    let semantic = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "system": {"text": secret},
    })
    .to_string();
    let (status, text) = post_raw(&app, "/v1/messages/count_tokens", &semantic).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {text}");
    assert!(
        !text.contains(secret),
        "400 本文がボディの値を反射した: {text}"
    );
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    let (s_msg, b_msg) = post_raw(&app, "/v1/messages", &semantic).await;
    assert_eq!(s_msg, status);
    assert_eq!(serde_json::from_str::<Value>(&b_msg).unwrap(), v);
}

// ---------------------------------------------------------------------------
// 3. 認証
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_is_enforced_before_body_parsing() {
    let key = "k2231-secret";
    let (app, state) = app_with(Some(key), Box::new(DummyModel), 8);
    let body = base_body().to_string();
    let broken = "{\"messages\": ";

    // ヘッダ無し → 401、キーの値も送信内容も本文に出ない。
    let (s, text) = post_raw(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "body = {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "authentication_error");
    assert!(!text.contains(key), "401 本文に設定キーが漏れた: {text}");

    // 誤ったキー → 401。
    let (s, text) = post_with_key(
        &app,
        "/v1/messages/count_tokens",
        &body,
        ("x-api-key", "wrong-2231"),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "body = {text}");
    assert!(!text.contains("wrong-2231"), "送信キーが漏れた: {text}");

    // 未認証なら壊れた本文でも 401 (パースより認証が先)。
    let (s, text) = post_raw(&app, "/v1/messages/count_tokens", broken).await;
    assert_eq!(
        s,
        StatusCode::UNAUTHORIZED,
        "認証よりパースが先に走った: {text}"
    );

    // 正しいキー: x-api-key / Bearer のどちらでも 200、壊れた本文は 400。
    let (s, text) =
        post_with_key(&app, "/v1/messages/count_tokens", &body, ("x-api-key", key)).await;
    assert_eq!(s, StatusCode::OK, "body = {text}");
    let n = serde_json::from_str::<Value>(&text).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(n > 0);

    let bearer = format!("Bearer {key}");
    let (s, text) = post_with_key(
        &app,
        "/v1/messages/count_tokens",
        &body,
        ("authorization", &bearer),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body = {text}");

    let (s, _) = post_with_key(
        &app,
        "/v1/messages/count_tokens",
        broken,
        ("x-api-key", key),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // 認証・認可の判定だけでスロット / キューは動かない。
    assert_eq!(state.scheduler.in_flight(), 0);
    let g = state.engine.lock().unwrap();
    assert_eq!(g.slot_busy_count(), 0);
    assert_eq!(g.slot_reserved_total(), 0);
}

// ---------------------------------------------------------------------------
// 4. 生成中 (推論キューが塞がっている) でも成功する
// ---------------------------------------------------------------------------

#[tokio::test]
async fn succeeds_while_generation_is_in_flight() {
    // 1 forward あたり 15 ms 眠るモデルで生成を長引かせ、エンジンロックが
    // 生成に握られている間に count_tokens を叩く。
    let model = Box::new(KvSensitiveModel {
        delay: Duration::from_millis(15),
    });
    let (app, state) = app_with(None, model, 8);

    let mut body = base_body();
    body["max_tokens"] = json!(64);
    let idle_count = count_tokens(&app, &body).await;

    let gen_app = app.clone();
    let gen_body = body.clone();
    let gen = tokio::spawn(async move { post_json(&gen_app, "/v1/messages", &gen_body).await });

    // 生成がワーカーに取り込まれる (in_flight = 1) まで待つ。
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if state.scheduler.in_flight() >= 1 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "生成が in_flight にならない"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let in_flight_before = state.scheduler.in_flight();

    // 生成中でも count_tokens は 200 で同じ値を返す (ロックを待って通る)。
    let during = count_tokens(&app, &body).await;
    assert_eq!(
        during, idle_count,
        "生成中に count が変わった (idle={idle_count}, busy={during})"
    );
    assert!(
        state.scheduler.in_flight() <= in_flight_before,
        "count_tokens が in_flight を増やした ({} -> {})",
        in_flight_before,
        state.scheduler.in_flight()
    );

    let (s, text) = gen.await.unwrap();
    assert_eq!(s, StatusCode::OK, "生成が失敗した: {text}");

    // 生成後もスロットは解放済み (count_tokens が余計に掴んでいない)。
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let idle = {
            let g = state.engine.lock().unwrap();
            state.scheduler.in_flight() == 0
                && g.slot_busy_count() == 0
                && g.slot_reserved_total() == 0
        };
        if idle {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "生成後にスロットが解放されない"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

// ---------------------------------------------------------------------------
// 5. drain 中は /v1/messages と同じ 503 (docs/api.md の契約)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn draining_rejects_with_same_overloaded_envelope() {
    let (app, state) = test_app();
    state.scheduler.lifecycle().begin_drain();

    let body = base_body();
    let (s_msg, b_msg) = post_json(&app, "/v1/messages", &body).await;
    let (s_cnt, b_cnt) = post_json(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(s_msg, StatusCode::SERVICE_UNAVAILABLE, "body = {b_msg}");
    assert_eq!(
        s_cnt, s_msg,
        "drain 中の count_tokens が 503 でない (body = {b_cnt})"
    );
    let v_msg: Value = serde_json::from_str(&b_msg).unwrap();
    let v_cnt: Value = serde_json::from_str(&b_cnt).unwrap();
    assert_eq!(v_msg["error"]["type"], "overloaded_error");
    assert_eq!(
        v_msg, v_cnt,
        "drain 中の 503 本文が不一致 (messages={b_msg}, count_tokens={b_cnt})"
    );

    // 拒否された要求はスケジューラ / KV を動かさない。
    assert_eq!(state.scheduler.in_flight(), 0);
    let g = state.engine.lock().unwrap();
    assert_eq!(g.slot_busy_count(), 0);
    assert_eq!(g.slot_reserved_total(), 0);
}
