//! Task 2441: denno-server OpenAI 互換 `POST /v1/chat/completions` の
//! **マルチターン tool ループ契約**の監査。
//!
//! 対象は `src/openai.rs` の `split_messages` / `tool_call_to_xml` /
//! `content_to_text`。ここでは「ループ」(assistant の `tool_calls` →
//! `role="tool"` の結果 → 次の assistant の `tool_calls` …) を組んだときに、
//! 履歴が `<tool_call>` / `<tool_response>` の明示テキストと同じプロンプトに
//! なることと、壊れた `tool_calls` が 400 の OpenAI 封筒になることを固定する。
//!
//! 検証する契約:
//!
//! - 6 ラウンドのループ (`content: null` の assistant + `role="tool"`) が
//!   明示テキスト履歴と同じプロンプト・同じ本文になる。同期 / SSE で一致
//! - `content` が null / 欠落 / `""` / `[]` の assistant ターンは同じ空本文に
//!   なり、`tool_calls` が無ければ空の assistant 発話として受理される
//! - assistant の本文と複数 `tool_calls` は `\n\n` で連結され、配列順が保たれる
//! - `tool_call_id` はループをまたいで一致・不一致・重複・欠落でも
//!   プロンプトを変えない (受理のみ)
//! - `tool_calls` が `null` / `[]` / 欠落なら `tool_calls` 無しと同じ
//! - 壊れた `tool_calls` は 400 の OpenAI 封筒 (`error.type =
//!   invalid_request_error`、キーは message/type/param/code のみ) になり、
//!   実装が param を付ける場合は `messages[i].tool_calls[j]`
//! - `stream: true` でも壊れた `tool_calls` は SSE を開かず 400 の JSON
//!
//! fixture は `tests/openai_tool_result_1056.rs` と同一方式
//! (ダミーモデル + ダミートークナイザ)。GPU 不要・sleep 無し・ネットワーク
//! 不要。`src/` は変更しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;
const CHAT: &str = "/v1/chat/completions";

/// 決定的ダミーモデル (直前トークン + 1 をピークにする)。EOS の位置だけ避ける。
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
    let engine = Engine::from_parts(Box::new(SeqModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    denno_server::router(Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    }))
}

async fn post_raw(app: &Router, body: &Value) -> (StatusCode, HeaderMap, String) {
    let req = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

async fn post(app: &Router, body: &Value) -> (StatusCode, Value) {
    let (status, _, text) = post_raw(app, body).await;
    let v = serde_json::from_str(&text).unwrap_or(Value::Null);
    (status, v)
}

/// `messages` だけを差し替えた既定リクエスト。
fn body_with(messages: Value) -> Value {
    json!({
        "model": "denno-test",
        "messages": messages,
        "max_tokens": 8,
        "temperature": 0.0,
    })
}

fn stream_body_with(messages: Value) -> Value {
    let mut b = body_with(messages);
    b["stream"] = json!(true);
    b["stream_options"] = json!({"include_usage": true});
    b
}

/// 同期応答 (200 を前提)。
async fn completion(app: &Router, body: Value) -> Value {
    let (status, v) = post(app, &body).await;
    assert_eq!(status, StatusCode::OK, "同期応答が 200 でない: {v}");
    v
}

/// SSE 本文から `data:` 行の JSON を取り出す (`[DONE]` は除く)。
fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn sse_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn sse_finish(chunks: &[Value]) -> Value {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
        .find(|r| !r.is_empty() && *r != "null")
        .map(|r| json!(r))
        .unwrap_or(Value::Null)
}

fn sse_prompt_tokens(chunks: &[Value]) -> u64 {
    let usage = chunks
        .iter()
        .find(|c| {
            c["choices"]
                .as_array()
                .map(|a| a.is_empty())
                .unwrap_or(false)
        })
        .unwrap_or_else(|| panic!("usage chunk が無い: {chunks:?}"));
    usage["usage"]["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.prompt_tokens が無い: {usage}"))
}

fn prompt_tokens(v: &Value) -> u64 {
    v["usage"]["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("usage.prompt_tokens が無い: {v}"))
}

fn content_of(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("message.content が文字列ではない: {v}"))
}

/// `{role, content}` の素朴なメッセージ列。
fn simple(role: &str, content: Value) -> Value {
    json!({"role": role, "content": content})
}

/// assistant `tool_calls` 1 個分の履歴形 (content は null)。
fn assistant_tool_call(id: &str, name: &str, args: Value) -> Value {
    json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": id,
            "type": "function",
            "function": {"name": name, "arguments": args},
        }],
    })
}

/// `tool` メッセージの履歴形。
fn tool_msg(id: Value, content: Value) -> Value {
    json!({"role": "tool", "tool_call_id": id, "content": content})
}

/// `tool_use_to_xml` と同じ形 (パラメータ 1 個)。
fn xml(name: &str, param: &str, value: &str) -> String {
    format!("<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>")
}

/// `<tool_response>` 包み。
fn wrapped(body: &str) -> String {
    format!("<tool_response>\n{body}\n</tool_response>")
}

/// OpenAI の 400 封筒を検証し、`error.message` を返す。
fn assert_oa_error(status: StatusCode, headers: &HeaderMap, v: &Value) -> String {
    assert_eq!(status, StatusCode::BAD_REQUEST, "400 でない: body = {v}");
    let ct = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "エラー封筒が JSON でない (content-type = {ct:?}): body = {v}"
    );

    let top = v
        .as_object()
        .unwrap_or_else(|| panic!("body が object でない: {v}"));
    let mut top_keys: Vec<&str> = top.keys().map(|s| s.as_str()).collect();
    top_keys.sort_unstable();
    assert_eq!(top_keys, vec!["error"], "封筒に余計なキー: {v}");

    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error が object でない: {v}"));
    let mut err_keys: Vec<&str> = err.keys().map(|s| s.as_str()).collect();
    err_keys.sort_unstable();
    assert_eq!(
        err_keys,
        vec!["code", "message", "param", "type"],
        "error のキーが余計: {v}"
    );
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    assert_eq!(v["error"]["code"], Value::Null, "body = {v}");

    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace"] {
        assert!(
            !msg.contains(bad),
            "error.message に {bad:?} が漏れている: {msg}"
        );
    }
    msg.to_string()
}

/// 壊れた `tool_calls` が両経路 (同期 / stream) で 400 の JSON 封筒になる。
async fn assert_bad_tool_calls(app: &Router, messages: Value, want_param: Option<&str>) -> String {
    let (status, headers, _) = post_raw(app, &body_with(messages.clone())).await;
    let (_, v) = post(app, &body_with(messages.clone())).await;
    let msg = assert_oa_error(status, &headers, &v);
    if let Some(p) = want_param {
        assert_eq!(v["error"]["param"], json!(p), "param が違う: {v}");
    }

    // stream でも SSE を開かずに同じ封筒。
    let (s2, h2, text2) = post_raw(app, &stream_body_with(messages)).await;
    let v2: Value = serde_json::from_str(&text2).unwrap_or(Value::Null);
    let ct2 = h2
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    assert!(
        !ct2.starts_with("text/event-stream"),
        "壊れた tool_calls で SSE が開いた: {ct2:?}"
    );
    assert_eq!(s2, StatusCode::BAD_REQUEST, "stream 側が 400 でない: {v2}");
    assert_eq!(v2["error"]["type"], "invalid_request_error", "body = {v2}");
    msg
}

// ---------------------------------------------------------------------------
// A. ループ全体の正規化 (明示テキストとの一致)
// ---------------------------------------------------------------------------

/// 6 ラウンド (assistant tool_calls → role=tool) のループ。id は全て一意。
fn six_rounds() -> (Value, Value) {
    let mut implicit = vec![simple("user", json!("weather loop?"))];
    let mut explicit = vec![simple("user", json!("weather loop?"))];
    for i in 0..6u32 {
        let id = format!("call_{i}");
        let city = format!("C{i}");
        let result = format!("r{i}");
        implicit.push(assistant_tool_call(
            &id,
            "get_weather",
            json!(format!("{{\"city\":\"{city}\"}}")),
        ));
        implicit.push(tool_msg(json!(id), json!(result)));
        explicit.push(simple(
            "assistant",
            json!(xml("get_weather", "city", &city)),
        ));
        explicit.push(simple("user", json!(wrapped(&result))));
    }
    (json!(implicit), json!(explicit))
}

#[tokio::test]
async fn six_round_loop_matches_explicit_text_and_stream() {
    let app = test_app();
    let (implicit, explicit) = six_rounds();

    let a = completion(&app, body_with(implicit.clone())).await;
    let b = completion(&app, body_with(explicit.clone())).await;

    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "6 ラウンドのループが明示テキストと同じプロンプトになっていない"
    );
    assert_eq!(content_of(&a), content_of(&b), "本文が明示テキストと違う");

    // 負の対照: 1 つの結果を包まない履歴とはトークン数が違う
    // (上の一致が空振りでないことの確認)。
    let mut unwrapped = explicit;
    unwrapped[2] = simple("user", json!("r0"));
    let c = completion(&app, body_with(unwrapped)).await;
    assert_ne!(
        prompt_tokens(&c),
        prompt_tokens(&b),
        "包みの有無でトークン数が変わらない = 比較が鈍すぎる"
    );

    // SSE と同期で本文・finish_reason・usage が一致する。
    let (status, _, text) = post_raw(&app, &stream_body_with(implicit)).await;
    assert_eq!(status, StatusCode::OK, "SSE が 200 でない: {text}");
    let chunks = sse_chunks(&text);
    assert_eq!(
        sse_content(&chunks),
        content_of(&a),
        "SSE と同期で本文が違う"
    );
    assert_eq!(
        sse_finish(&chunks),
        a["choices"][0]["finish_reason"],
        "finish_reason が違う"
    );
    assert_eq!(
        sse_prompt_tokens(&chunks),
        prompt_tokens(&a),
        "prompt_tokens が違う"
    );
}

#[tokio::test]
async fn empty_assistant_content_forms_share_one_prompt() {
    let app = test_app();
    // assistant の content が空になる形 (null / 欠落 / "" / []) は同じ。
    let forms = [
        json!({"role": "assistant", "content": null}),
        json!({"role": "assistant"}),
        json!({"role": "assistant", "content": ""}),
        json!({"role": "assistant", "content": []}),
        json!({"role": "assistant", "content": null, "tool_calls": []}),
        json!({"role": "assistant", "content": null, "tool_calls": null}),
    ];
    let reference = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            simple("assistant", json!("")),
            simple("user", json!("again")),
        ])),
    )
    .await;
    let want = prompt_tokens(&reference);
    for form in forms {
        let v = completion(
            &app,
            body_with(json!([
                simple("user", json!("q")),
                form,
                simple("user", json!("again"))
            ])),
        )
        .await;
        assert_eq!(
            prompt_tokens(&v),
            want,
            "空 assistant の形でプロンプトが変わった: {v}"
        );
    }
}

#[tokio::test]
async fn assistant_text_and_multiple_tool_calls_join_in_array_order() {
    let app = test_app();
    let implicit = json!([
        simple("user", json!("weather?")),
        {
            "role": "assistant",
            "content": "let me check",
            "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}},
                {"id": "c2", "type": "function",
                 "function": {"name": "get_time", "arguments": "{\"zone\":\"JST\"}"}},
            ],
        },
        tool_msg(json!("c1"), json!("sunny")),
        tool_msg(json!("c2"), json!("12:00")),
    ]);
    let joined = format!(
        "let me check\n\n{}\n\n{}",
        xml("get_weather", "city", "Tokyo"),
        xml("get_time", "zone", "JST")
    );
    let explicit = json!([
        simple("user", json!("weather?")),
        simple("assistant", json!(joined)),
        simple("user", json!(wrapped("sunny"))),
        simple("user", json!(wrapped("12:00"))),
    ]);
    let a = completion(&app, body_with(implicit)).await;
    let b = completion(&app, body_with(explicit)).await;
    assert_eq!(prompt_tokens(&a), prompt_tokens(&b), "連結順が違う");
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn tool_call_ids_do_not_affect_the_loop_prompt() {
    let app = test_app();
    let (implicit, _) = six_rounds();
    let base = completion(&app, body_with(implicit.clone())).await;
    let want = prompt_tokens(&base);

    // 全 id を未知の値へ差し替え、1 つは欠落、1 つは重複、1 つは null。
    let mut msgs = implicit.as_array().unwrap().clone();
    let mut seen = 0usize;
    for m in msgs.iter_mut() {
        if m["role"] == "tool" {
            seen += 1;
            match seen {
                1 => {
                    m.as_object_mut().unwrap().remove("tool_call_id");
                }
                2 => m["tool_call_id"] = json!("call_unknown"),
                3 => m["tool_call_id"] = Value::Null,
                4 => m["tool_call_id"] = json!("call_1"),
                _ => {}
            }
        }
        if m["role"] == "assistant" {
            for c in m["tool_calls"].as_array_mut().unwrap() {
                c["id"] = json!("call_unknown");
            }
        }
    }
    let v = completion(&app, body_with(json!(msgs))).await;
    assert_eq!(
        prompt_tokens(&v),
        want,
        "tool_call_id がループの履歴テキストへ影響している"
    );
    assert_eq!(content_of(&v), content_of(&base));
}

// ---------------------------------------------------------------------------
// B. 壊れた tool_calls の 400
// ---------------------------------------------------------------------------

/// 妥当な 2 メッセージの後ろに壊れた assistant を足す。
fn with_bad_assistant(tool_calls: Value) -> Value {
    json!([
        simple("user", json!("weather?")),
        assistant_tool_call("c0", "get_weather", json!("{\"city\":\"Tokyo\"}")),
        {"role": "tool", "tool_call_id": "c0", "content": "sunny"},
        {"role": "assistant", "content": null, "tool_calls": tool_calls},
    ])
}

#[tokio::test]
async fn tool_calls_non_array_is_400_envelope() {
    let app = test_app();
    for bad in [json!({}), json!("x"), json!(5), json!(true)] {
        let msg = assert_bad_tool_calls(&app, with_bad_assistant(bad.clone()), None).await;
        assert!(
            msg.starts_with("invalid request body:"),
            "serde の 400 メッセージ形が違う: {msg}"
        );
    }
}

#[tokio::test]
async fn tool_call_entries_must_be_objects() {
    let app = test_app();
    for bad in [json!([null]), json!(["x"]), json!([5]), json!([[]])] {
        assert_bad_tool_calls(&app, with_bad_assistant(bad), None).await;
    }
}

#[tokio::test]
async fn missing_or_null_function_is_400() {
    let app = test_app();
    for bad in [
        json!([{"id": "c1", "type": "function"}]),
        json!([{"id": "c1", "type": "function", "function": null}]),
        json!([{"id": "c1", "type": "function", "function": "x"}]),
        json!([{"id": "c1", "type": "function", "function": {}}]),
    ] {
        assert_bad_tool_calls(&app, with_bad_assistant(bad), None).await;
    }
}

#[tokio::test]
async fn function_name_must_be_a_non_empty_string() {
    let app = test_app();
    // serde 段 (欠落 / null / 数値)
    for bad in [
        json!([{"type": "function", "function": {"arguments": "{}"}}]),
        json!([{"type": "function", "function": {"name": null, "arguments": "{}"}}]),
        json!([{"type": "function", "function": {"name": 7, "arguments": "{}"}}]),
    ] {
        assert_bad_tool_calls(&app, with_bad_assistant(bad), None).await;
    }
    // 明示検証段 (空 / 空白) は param が付く。
    for name in ["", "   "] {
        let bad = json!([{"type": "function", "function": {"name": name, "arguments": "{}"}}]);
        let msg = assert_bad_tool_calls(
            &app,
            with_bad_assistant(bad),
            Some("messages[3].tool_calls[0]"),
        )
        .await;
        assert!(
            msg.contains("must be a non-empty string"),
            "message が違う: {msg}"
        );
    }
}

#[tokio::test]
async fn non_object_arguments_are_400_with_param() {
    let app = test_app();
    // 生の JSON 値 (数値 / bool / 配列) と、JSON 文字列としての非オブジェクト。
    for args in [
        json!(5),
        json!(true),
        json!([1, 2]),
        json!("null"),
        json!("[]"),
        json!("\"x\""),
        json!("3"),
    ] {
        let bad = json!([{"type": "function",
                          "function": {"name": "get_weather", "arguments": args}}]);
        let msg = assert_bad_tool_calls(
            &app,
            with_bad_assistant(bad),
            Some("messages[3].tool_calls[0]"),
        )
        .await;
        assert!(
            msg.contains("must be a JSON object string"),
            "message が違う: {msg}"
        );
    }
}

#[tokio::test]
async fn malformed_arguments_json_is_400_with_param() {
    let app = test_app();
    for args in ["{\"city\":", "not json", "{\"a\":1,}"] {
        let bad = json!([{"type": "function",
                          "function": {"name": "get_weather", "arguments": args}}]);
        let msg = assert_bad_tool_calls(
            &app,
            with_bad_assistant(bad),
            Some("messages[3].tool_calls[0]"),
        )
        .await;
        assert!(msg.contains("is not valid JSON"), "message が違う: {msg}");
    }
}

#[tokio::test]
async fn unsupported_tool_call_type_is_400_with_param() {
    let app = test_app();
    for kind in [
        json!("code_interpreter"),
        json!("retrieval"),
        json!("function_call"),
    ] {
        let bad = json!([{"type": kind,
                          "function": {"name": "get_weather", "arguments": "{}"}}]);
        let msg = assert_bad_tool_calls(
            &app,
            with_bad_assistant(bad),
            Some("messages[3].tool_calls[0]"),
        )
        .await;
        assert!(msg.contains("unsupported value"), "message が違う: {msg}");
    }
    // type が null なら「未指定」と同じ (受理され、プロンプトも変わらない)。
    let null_type = json!([
        simple("user", json!("q")),
        {"role": "assistant", "content": null, "tool_calls": [
            {"type": null, "function": {"name": "get_weather", "arguments": "{}"}},
        ]},
        tool_msg(json!("c1"), json!("sunny")),
    ]);
    let absent_type = json!([
        simple("user", json!("q")),
        {"role": "assistant", "content": null, "tool_calls": [
            {"function": {"name": "get_weather", "arguments": "{}"}},
        ]},
        tool_msg(json!("c1"), json!("sunny")),
    ]);
    let (s1, a) = post(&app, &body_with(null_type)).await;
    let (s2, b) = post(&app, &body_with(absent_type)).await;
    assert_eq!(s1, StatusCode::OK, "type=null が受理されない: {a}");
    assert_eq!(s2, StatusCode::OK, "type 欠落が受理されない: {b}");
    assert_eq!(prompt_tokens(&a), prompt_tokens(&b), "type=null が別扱い");

    // type が文字列でも null でもない場合は serde の 400 (param 無し)。
    for kind in [json!(1), json!(["function"])] {
        let bad = json!([{"type": kind,
                          "function": {"name": "get_weather", "arguments": "{}"}}]);
        assert_bad_tool_calls(&app, with_bad_assistant(bad), None).await;
    }
}

#[tokio::test]
async fn non_string_tool_call_id_is_400() {
    let app = test_app();
    for id in [json!(7), json!({}), json!([1]), json!(true)] {
        let bad = json!([{"id": id, "type": "function",
                          "function": {"name": "get_weather", "arguments": "{}"}}]);
        assert_bad_tool_calls(&app, with_bad_assistant(bad), None).await;
    }
}

#[tokio::test]
async fn error_param_reports_the_offending_index() {
    let app = test_app();
    // 3 メッセージ目 (index 2) の 2 個目 (index 1) が壊れている。
    let messages = json!([
        simple("user", json!("weather?")),
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}},
            {"id": "c2", "type": "function",
             "function": {"name": "get_weather", "arguments": "not json"}},
        ]},
        tool_msg(json!("c1"), json!("sunny")),
        tool_msg(json!("c2"), json!("rain")),
    ]);
    let msg = assert_bad_tool_calls(&app, messages, Some("messages[1].tool_calls[1]")).await;
    assert!(msg.contains("is not valid JSON"), "message が違う: {msg}");
}

#[tokio::test]
async fn empty_tool_calls_array_equals_absent() {
    let app = test_app();
    let reference = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            simple("assistant", json!("")),
            simple("user", json!("again")),
        ])),
    )
    .await;
    for tc in [json!([]), json!(null)] {
        let v = completion(
            &app,
            body_with(json!([
                simple("user", json!("q")),
                {"role": "assistant", "content": null, "tool_calls": tc},
                simple("user", json!("again")),
            ])),
        )
        .await;
        assert_eq!(
            prompt_tokens(&v),
            prompt_tokens(&reference),
            "空の tool_calls がプロンプトを変えた: {v}"
        );
    }
}

#[tokio::test]
async fn tool_message_with_stray_tool_calls_ignores_them() {
    let app = test_app();
    // role="tool" の分岐は tool_calls を読まない (受理のみ)。
    let plain = json!([
        simple("user", json!("q")),
        assistant_tool_call("c1", "get_weather", json!("{\"city\":\"Tokyo\"}")),
        tool_msg(json!("c1"), json!("sunny")),
    ]);
    let mut stray = plain.clone();
    stray[2]["tool_calls"] = json!([{
        "id": "c9", "type": "function",
        "function": {"name": "get_time", "arguments": "{\"zone\":\"JST\"}"},
    }]);
    let a = completion(&app, body_with(plain)).await;
    let b = completion(&app, body_with(stray)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "tool メッセージの tool_calls が履歴テキストへ漏れている"
    );
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn tool_result_before_its_tool_call_is_accepted_as_user_text() {
    let app = test_app();
    // OpenAI 経路は参照の前後関係を検証しない (Anthropic 経路と違う点)。
    // 結果は「その位置の user 発話」として履歴に残るだけ。
    let implicit = json!([
        simple("user", json!("q")),
        tool_msg(json!("c1"), json!("sunny")),
        assistant_tool_call("c1", "get_weather", json!("{\"city\":\"Tokyo\"}")),
    ]);
    let explicit = json!([
        simple("user", json!("q")),
        simple("user", json!(wrapped("sunny"))),
        simple("assistant", json!(xml("get_weather", "city", "Tokyo"))),
    ]);
    let a = completion(&app, body_with(implicit)).await;
    let b = completion(&app, body_with(explicit)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "順序が入れ替わった tool 結果の写しが明示テキストと違う"
    );
}
