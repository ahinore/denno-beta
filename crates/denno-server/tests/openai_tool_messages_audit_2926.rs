//! task 2926: denno-server OpenAI 互換 `POST /v1/chat/completions` の
//! **マルチターン tool メッセージ**と **`tool_choice`** の監査。
//!
//! 対象は `src/openai.rs` の `split_messages` / `content_to_text` /
//! `tool_call_to_xml` / `oa_tool_choice_value`。固定する契約:
//!
//! A. assistant の `tool_calls` + `role="tool"` の応答
//!    1. 妥当な 2 ラウンドのループが明示テキスト履歴と同じプロンプトになる
//!    2. `tool_call_id` の欠落 / null / 未知 id は履歴テキストを変えない
//!    3. `content` の null / 欠落 / `""` / `[]` は同じ空の `<tool_response>`
//!    4. `arguments` の `""` / 欠落 / null / `{}` / オブジェクト直書きは同じ
//!    5. 壊れた `arguments` (不正 JSON / 非オブジェクト) は
//!       `messages[i].tool_calls[j]` の param 付き 400 封筒 (stream でも同じ)
//!    6. `function` 欠落 / `function.name` 空 / 非対応 `type` / 非文字列 `id` も
//!       400 封筒で、panic も 500 も出さない
//!       B. `tool_choice`
//!    1. `none` は tools をプロンプトから外し抽出もしない
//!    2. `auto` / `required` / 名前指定は受理され、名前指定は他の名前を伏せる
//!    3. 未定義名・不正値・tools 無しは `param: "tool_choice"` の 400
//!    4. stream でも同じ JSON 400 (SSE を開かない)
//!       C. 奇妙な payload の表で 5xx / panic が出ないこと
//!
//! fixture は `tests/openai_tool_loop_audit_2441.rs` と同一方式
//! (ダミーモデル + ダミートークナイザ / `ScriptModel`)。GPU 不要・sleep 無し。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, tool_tokenizer, ScriptModel, DUMMY_EOS, DUMMY_VOCAB, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;
const CHAT: &str = "/v1/chat/completions";

// ---------------------------------------------------------------------------
// アプリ構築
// ---------------------------------------------------------------------------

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

fn state_app(engine: Engine) -> Router {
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

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(SeqModel), tok, "denno-test", None);
    state_app(engine)
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 完全な tool_call block 1 個 (`city=Tokyo`) + eos。
fn block_script(name: &str) -> Vec<u32> {
    [
        "Checking.",
        "<tool_call>",
        "\u{010a}",
        "<function=",
        name,
        ">",
        "\u{010a}",
        "<parameter=",
        "city",
        ">",
        "\u{010a}",
        "Tokyo",
        "\u{010a}",
        "</parameter>",
        "\u{010a}",
        "</function>",
        "\u{010a}",
        "</tool_call>",
        "eos",
    ]
    .iter()
    .map(|p| tid(p))
    .collect()
}

/// tool_call を出さない素の本文。
fn plain_script() -> Vec<u32> {
    ["Checking.", "eos"].iter().map(|p| tid(p)).collect()
}

fn script_app(script: Vec<u32>) -> Router {
    script_app_with(tool_tokenizer().unwrap(), script)
}

fn script_app_with(tok: DennoTokenizer, script: Vec<u32>) -> Router {
    let model = ScriptModel::new(script, tid("t1"));
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    state_app(engine)
}

/// `tools[]` の名前が 1 件 = 1 トークンになるテンプレートを被せる。
fn tools_aware_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for (piece, id) in TOOL_VOCAB {
        vocab.insert((*piece).to_string(), json!(id));
    }
    vocab.insert("[UNK]".to_string(), json!(33));
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
    });
    let template = "{%- for t in tools %}t0 {{ t.function.name }} {% endfor %}t1";
    DennoTokenizer::from_json_str(&tok_json.to_string(), Some(template.to_string()))
        .expect("tools-aware testutil tokenizer")
}

// ---------------------------------------------------------------------------
// HTTP 補助
// ---------------------------------------------------------------------------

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

async fn post_sse(app: &Router, body: &Value) -> (StatusCode, String) {
    let (status, _, text) = post_raw(app, body).await;
    (status, text)
}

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

async fn completion(app: &Router, body: Value) -> Value {
    let (status, v) = post(app, &body).await;
    assert_eq!(status, StatusCode::OK, "同期応答が 200 でない: {v}");
    v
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

fn simple(role: &str, content: Value) -> Value {
    json!({"role": role, "content": content})
}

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

fn tool_msg(id: Value, content: Value) -> Value {
    json!({"role": "tool", "tool_call_id": id, "content": content})
}

/// `tool_use_to_xml` と同じ形 (パラメータ 1 個)。
fn xml(name: &str, param: &str, value: &str) -> String {
    format!("<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>")
}

fn wrapped(body: &str) -> String {
    format!("<tool_response>\n{body}\n</tool_response>")
}

/// 400 の OpenAI 封筒を検証し、`error.message` を返す。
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
        assert!(!msg.contains(bad), "error.message に {bad:?} が漏れている: {msg}");
    }
    msg.to_string()
}

/// 壊れた tool_calls が両経路で 400 の JSON 封筒になる。
async fn assert_bad_tool_calls(app: &Router, messages: Value, want_param: Option<&str>) -> String {
    let (status, headers, _) = post_raw(app, &body_with(messages.clone())).await;
    let (_, v) = post(app, &body_with(messages.clone())).await;
    let msg = assert_oa_error(status, &headers, &v);
    if let Some(p) = want_param {
        assert_eq!(v["error"]["param"], json!(p), "param が違う: {v}");
    }
    let (s2, _, text2) = post_raw(app, &stream_body_with(messages)).await;
    assert_eq!(s2, StatusCode::BAD_REQUEST, "stream 側が 400 でない: {text2}");
    let v2: Value = serde_json::from_str(&text2).unwrap_or(Value::Null);
    assert_eq!(v2["error"]["type"], "invalid_request_error", "stream body = {v2}");
    msg
}

/// 妥当な 2 ラウンドのループ (implicit / 明示テキスト)。
fn two_rounds() -> (Value, Value) {
    let implicit = json!([
        simple("user", json!("weather loop?")),
        assistant_tool_call("call_a", "get_weather", json!("{\"city\":\"Tokyo\"}")),
        tool_msg(json!("call_a"), json!("sunny")),
        assistant_tool_call("call_b", "get_time", json!("{\"zone\":\"JST\"}")),
        tool_msg(json!("call_b"), json!("12:00")),
    ]);
    let explicit = json!([
        simple("user", json!("weather loop?")),
        simple("assistant", json!(xml("get_weather", "city", "Tokyo"))),
        simple("user", json!(wrapped("sunny"))),
        simple("assistant", json!(xml("get_time", "zone", "JST"))),
        simple("user", json!(wrapped("12:00"))),
    ]);
    (implicit, explicit)
}

// ===========================================================================
// A. マルチターンの tool メッセージ
// ===========================================================================

#[tokio::test]
async fn valid_two_round_loop_matches_explicit_text() {
    let app = test_app();
    let (implicit, explicit) = two_rounds();
    let a = completion(&app, body_with(implicit)).await;
    let b = completion(&app, body_with(explicit)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "2 ラウンドのループが明示テキストと同じプロンプトになっていない"
    );
    assert_eq!(content_of(&a), content_of(&b), "本文が明示テキストと違う");
}

#[tokio::test]
async fn tool_call_id_missing_null_or_unknown_does_not_change_prompt() {
    let app = test_app();
    let (implicit, _) = two_rounds();
    let base = completion(&app, body_with(implicit.clone())).await;
    let want = prompt_tokens(&base);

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
                _ => {}
            }
        }
    }
    let v = completion(&app, body_with(json!(msgs))).await;
    assert_eq!(
        prompt_tokens(&v),
        want,
        "tool_call_id の欠落/未知が履歴テキストへ影響している"
    );
    assert_eq!(content_of(&v), content_of(&base));
}

#[tokio::test]
async fn tool_content_null_forms_share_one_prompt() {
    let app = test_app();
    // 空の tool 応答になる形はすべて同じ `<tool_response>` 包みになる。
    let reference = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            assistant_tool_call("c1", "get_weather", json!("{\"city\":\"Tokyo\"}")),
            tool_msg(json!("c1"), json!("")),
        ])),
    )
    .await;
    let want = prompt_tokens(&reference);

    let forms = vec![
        json!({"role": "tool", "tool_call_id": "c1", "content": null}),
        json!({"role": "tool", "tool_call_id": "c1"}),
        json!({"role": "tool", "tool_call_id": "c1", "content": ""}),
        json!({"role": "tool", "tool_call_id": "c1", "content": []}),
    ];
    for form in forms {
        let v = completion(
            &app,
            body_with(json!([
                simple("user", json!("q")),
                assistant_tool_call("c1", "get_weather", json!("{\"city\":\"Tokyo\"}")),
                form,
            ])),
        )
        .await;
        assert_eq!(
            prompt_tokens(&v),
            want,
            "空 tool content の形でプロンプトが変わった: {v}"
        );
    }
}

#[tokio::test]
async fn tool_content_text_parts_are_flattened_like_string() {
    let app = test_app();
    let as_string = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            assistant_tool_call("c1", "get_weather", json!("{\"city\":\"Tokyo\"}")),
            tool_msg(json!("c1"), json!("sunny")),
        ])),
    )
    .await;
    let as_parts = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            assistant_tool_call("c1", "get_weather", json!("{\"city\":\"Tokyo\"}")),
            tool_msg(
                json!("c1"),
                json!([{"type": "text", "text": "sun"}, {"type": "text", "text": "ny"}]),
            ),
        ])),
    )
    .await;
    assert_eq!(
        prompt_tokens(&as_string),
        prompt_tokens(&as_parts),
        "text part の連結が文字列 content と違う"
    );
    assert_eq!(content_of(&as_string), content_of(&as_parts));
}

#[tokio::test]
async fn empty_and_object_arguments_are_equivalent() {
    let app = test_app();
    // 引数が空になる形 ("" / 欠落 / null / {} / オブジェクト直書き) は同じ。
    let forms = vec![
        json!([{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": ""}}]),
        json!([{"id": "c1", "type": "function", "function": {"name": "noop"}}]),
        json!([{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": null}}]),
        json!([{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}]),
        json!([{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": {}}}]),
    ];
    let mut want: Option<(u64, String)> = None;
    for tc in forms {
        let v = completion(
            &app,
            body_with(json!([
                simple("user", json!("q")),
                {"role": "assistant", "content": null, "tool_calls": tc},
                tool_msg(json!("c1"), json!("ok")),
            ])),
        )
        .await;
        let got = (prompt_tokens(&v), content_of(&v).to_string());
        match &want {
            None => want = Some(got),
            Some(w) => assert_eq!(&got, w, "空引数の形でプロンプトが変わった: {v}"),
        }
    }
}

#[tokio::test]
async fn malformed_arguments_json_is_400_with_param_on_both_paths() {
    let app = test_app();
    for args in ["{\"city\":", "not json", "{\"a\":1,}"] {
        let bad = json!([{"type": "function",
                          "function": {"name": "get_weather", "arguments": args}}]);
        let messages = json!([
            simple("user", json!("weather?")),
            assistant_tool_call("c0", "get_weather", json!("{\"city\":\"Tokyo\"}")),
            tool_msg(json!("c0"), json!("sunny")),
            {"role": "assistant", "content": null, "tool_calls": bad},
        ]);
        let msg = assert_bad_tool_calls(
            &app,
            messages,
            Some("messages[3].tool_calls[0]"),
        )
        .await;
        assert!(msg.contains("is not valid JSON"), "message が違う: {msg}");
    }
}

#[tokio::test]
async fn non_object_arguments_is_400_with_param() {
    let app = test_app();
    for args in [json!(5), json!(true), json!([1, 2]), json!("null"), json!("[]"), json!("\"x\"")] {
        let bad = json!([{"type": "function",
                          "function": {"name": "get_weather", "arguments": args}}]);
        let messages = json!([
            simple("user", json!("weather?")),
            {"role": "assistant", "content": null, "tool_calls": bad},
        ]);
        let msg = assert_bad_tool_calls(&app, messages, Some("messages[1].tool_calls[0]")).await;
        assert!(msg.contains("must be a JSON object string"), "message が違う: {msg}");
    }
}

#[tokio::test]
async fn malformed_tool_call_shapes_are_400_envelope() {
    let app = test_app();
    // function 欠落 / function 非オブジェクト / name 空 / 非対応 type。
    let cases: Vec<Value> = vec![
        json!([{"id": "c1", "type": "function"}]),
        json!([{"id": "c1", "type": "function", "function": "x"}]),
        json!([{"id": "c1", "type": "function", "function": {"arguments": "{}"}}]),
        json!([{"id": "c1", "type": "retrieval",
                "function": {"name": "get_weather", "arguments": "{}"}}]),
    ];
    for tc in cases {
        let messages = json!([
            simple("user", json!("q")),
            {"role": "assistant", "content": null, "tool_calls": tc},
        ]);
        assert_bad_tool_calls(&app, messages, None).await;
    }
    // name が空 / 空白のみは param 付きの 400。
    for name in ["", "   "] {
        let messages = json!([
            simple("user", json!("q")),
            {"role": "assistant", "content": null, "tool_calls": [
                {"type": "function", "function": {"name": name, "arguments": "{}"}},
            ]},
        ]);
        let msg = assert_bad_tool_calls(&app, messages, Some("messages[1].tool_calls[0]")).await;
        assert!(msg.contains("must be a non-empty string"), "message が違う: {msg}");
    }
}

#[tokio::test]
async fn non_string_tool_call_id_is_400_envelope() {
    let app = test_app();
    for id in [json!(7), json!({}), json!([1]), json!(true)] {
        let messages = json!([
            simple("user", json!("q")),
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": id, "type": "function",
                 "function": {"name": "get_weather", "arguments": "{}"}},
            ]},
        ]);
        assert_bad_tool_calls(&app, messages, None).await;
    }
}

#[tokio::test]
async fn tool_calls_non_array_is_400_envelope() {
    let app = test_app();
    for bad in [json!({}), json!("x"), json!(5), json!(true)] {
        let messages = json!([
            simple("user", json!("q")),
            {"role": "assistant", "content": null, "tool_calls": bad},
        ]);
        assert_bad_tool_calls(&app, messages, None).await;
    }
}

// ===========================================================================
// B. tool_choice
// ===========================================================================

fn tools_json() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_tool",
                "description": "Run a tool",
                "parameters": {"type": "object", "properties": {}}
            }
        }
    ])
}

fn chat_body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 48,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

fn non_stream_shape(v: &Value) -> (String, String, Vec<(String, String)>) {
    let choice = &v["choices"][0];
    let finish = choice["finish_reason"].as_str().unwrap_or_default().to_string();
    let msg = &choice["message"];
    let content = msg["content"].as_str().unwrap_or_default().to_string();
    let calls = msg["tool_calls"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| {
                    (
                        c["function"]["name"].as_str().unwrap_or_default().to_string(),
                        c["function"]["arguments"].as_str().unwrap_or_default().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    (finish, content, calls)
}

fn assert_tool_choice_400(status: StatusCode, v: &Value, case: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{case}: body = {v}");
    assert_eq!(v["error"]["param"], "tool_choice", "{case}: body = {v}");
    assert_eq!(v["error"]["code"], Value::Null, "{case}: body = {v}");
    assert!(
        v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{case}: message が空: {v}"
    );
}

#[tokio::test]
async fn tool_choice_none_hides_tools_and_skips_extraction() {
    let prompt_tokens = |tools: Option<Value>, choice: Option<Value>| {
        let mut body = chat_body(false, tools);
        if let Some(c) = choice {
            body["tool_choice"] = c;
        }
        let app = script_app_with(tools_aware_tokenizer(), block_script("get_weather"));
        async move {
            let (status, v) = post(&app, &body).await;
            assert_eq!(status, StatusCode::OK, "body = {v}");
            (v["usage"]["prompt_tokens"].as_u64().unwrap(), v)
        }
    };
    let (no_tools, _) = prompt_tokens(None, None).await;
    let (auto, v_auto) = prompt_tokens(Some(tools_json()), Some(json!("auto"))).await;
    let (none, v_none) = prompt_tokens(Some(tools_json()), Some(json!("none"))).await;

    assert!(auto > no_tools, "tools がプロンプトへ届いていない (auto={auto}, none={none})");
    assert_eq!(none, no_tools, "tool_choice=none が tools を外していない");

    let (finish, content, calls) = non_stream_shape(&v_none);
    assert_eq!(finish, "stop", "none なのに finish_reason が tool_calls");
    assert!(calls.is_empty(), "none なのに tool_calls が出た: {calls:?}");
    assert!(
        content.contains("<tool_call>") && content.contains("</tool_call>"),
        "none で生の block が本文に残っていない: {content:?}"
    );
    assert_eq!(non_stream_shape(&v_auto).0, "tool_calls");
    assert_eq!(non_stream_shape(&v_auto).2.len(), 1);
}

#[tokio::test]
async fn tool_choice_required_is_accepted_and_constrains() {
    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!("required");
    let app = script_app(block_script("get_weather"));
    let (status, v) = post(&app, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    let (finish, _, calls) = non_stream_shape(&v);
    assert_eq!(finish, "tool_calls", "required が拘束していない: {v}");
    assert_eq!(calls.len(), 1);
}

#[tokio::test]
async fn tool_choice_named_function_is_accepted_and_masks_others() {
    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!({"type": "function", "function": {"name": "get_weather"}});
    // モデルは run_tool を書こうとするが、名前指定が get_weather へ差し替える。
    let app = script_app(block_script("run_tool"));
    let (status, v) = post(&app, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    let (finish, _, calls) = non_stream_shape(&v);
    assert_eq!(finish, "tool_calls", "v = {v}");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "get_weather", "名前が伏せられていない: {calls:?}");
}

#[tokio::test]
async fn tool_choice_unknown_name_is_400_with_param() {
    for name in ["nope", " get_weather", "   ", "Get_Weather"] {
        let mut body = chat_body(false, Some(tools_json()));
        body["tool_choice"] = json!({"type": "function", "function": {"name": name}});
        let app = script_app(plain_script());
        let (status, v) = post(&app, &body).await;
        assert_tool_choice_400(status, &v, name);
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("is not defined in tools")),
            "name={name:?}: body = {v}"
        );
    }
}

#[tokio::test]
async fn tool_choice_invalid_values_are_400_envelope() {
    let cases: Vec<(&str, Value)> = vec![
        ("未知の文字列", json!("sometimes")),
        ("空文字列", json!("")),
        ("大文字", json!("AUTO")),
        ("数値", json!(1)),
        ("真偽値", json!(true)),
        ("配列", json!(["auto"])),
        ("type 無しの空 object", json!({})),
        ("type が数値", json!({"type": 5})),
        ("type が未知", json!({"type": "bogus"})),
        ("type=function で function 無し", json!({"type": "function"})),
        ("type=function で name が空", json!({"type": "function", "function": {"name": ""}})),
        ("type=function で name が null", json!({"type": "function", "function": {"name": null}})),
    ];
    for (case, choice) in cases {
        let mut body = chat_body(false, Some(tools_json()));
        body["tool_choice"] = choice;
        let app = script_app(plain_script());
        let (status, v) = post(&app, &body).await;
        assert_tool_choice_400(status, &v, case);
    }
}

#[tokio::test]
async fn tool_choice_without_tools_is_400() {
    for (tname, tools) in [
        ("tools 未指定", None),
        ("tools=null", Some(Value::Null)),
        ("tools=[]", Some(json!([]))),
    ] {
        for (cname, choice) in [
            ("auto", json!("auto")),
            ("none", json!("none")),
            ("required", json!("required")),
            (
                "名前指定",
                json!({"type": "function", "function": {"name": "get_weather"}}),
            ),
        ] {
            let mut body = chat_body(false, tools.clone());
            body["tool_choice"] = choice;
            let app = script_app(plain_script());
            let (status, v) = post(&app, &body).await;
            assert_tool_choice_400(status, &v, &format!("{tname} + {cname}"));
            assert!(
                v["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("only allowed when tools are provided")),
                "{tname}+{cname}: body = {v}"
            );
        }
    }
}

#[tokio::test]
async fn tool_choice_error_messages_do_not_echo_credentials() {
    // P2921 と同じ canary 規約: クライアント入力を反射する error.message は
    // 資格情報の形を伏せる。tool_choice の名前 / 不正値は `{:?}` で反射される。
    const CANARY: &str = "sk-LEAK2926SECRET";
    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!({"type": "function", "function": {"name": CANARY}});
    let app = script_app(plain_script());
    let (status, v) = post(&app, &body).await;
    assert_tool_choice_400(status, &v, "canary name");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.contains(CANARY), "error.message に資格情報が漏れた: {msg}");

    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!(CANARY);
    let app = script_app(plain_script());
    let (status, v) = post(&app, &body).await;
    assert_tool_choice_400(status, &v, "canary value");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.contains(CANARY), "error.message に資格情報が漏れた: {msg}");

    let mut body = chat_body(false, Some(tools_json()));
    body["tool_choice"] = json!({"type": CANARY});
    let app = script_app(plain_script());
    let (status, v) = post(&app, &body).await;
    assert_tool_choice_400(status, &v, "canary type");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.contains(CANARY), "error.message に資格情報が漏れた: {msg}");
}

#[tokio::test]
async fn tool_choice_errors_are_identical_on_stream() {
    // 検証は生成前なので stream:true でも SSE ではなく同じ JSON 400。
    for choice in [json!("bogus"), json!({"type": "bogus"})] {
        let mut body = chat_body(false, Some(tools_json()));
        body["tool_choice"] = choice.clone();
        let app = script_app(plain_script());
        let (status, v) = post(&app, &body).await;
        assert_tool_choice_400(status, &v, "non-stream");

        let mut sbody = chat_body(true, Some(tools_json()));
        sbody["tool_choice"] = choice;
        let app = script_app(plain_script());
        let (s2, text) = post_sse(&app, &sbody).await;
        assert_eq!(s2, StatusCode::BAD_REQUEST, "stream text = {text}");
        assert!(
            !text.starts_with("data:"),
            "stream 側で SSE が開いた: {text}"
        );
        let sv: Value = serde_json::from_str(&text)
            .unwrap_or_else(|_| panic!("stream の 400 が JSON ではない: {text}"));
        assert_eq!(sv, v, "stream と非 stream でエラー本文が違う");
    }
}

// ===========================================================================
// C. 奇妙な payload で 5xx / panic を出さない
// ===========================================================================

#[tokio::test]
async fn odd_tool_payloads_never_500() {
    let app = test_app();
    let odd: Vec<Value> = vec![
        json!([{"role": "tool", "content": "x"}]),
        json!([{"role": "tool", "tool_call_id": null, "content": null}]),
        json!([{"role": "tool", "tool_call_id": "", "content": 5}]),
        json!([{"role": "tool", "content": {"a": 1}}]),
        json!([{"role": "assistant", "content": 5, "tool_calls": []}]),
        json!([{"role": "assistant", "content": {"x": 1}}]),
        json!([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\":1}"}}]}]),
        json!([{"role": "assistant", "tool_calls": [{"type": null, "function": {"name": "f", "arguments": "{}"}}]}]),
        json!([{"role": "assistant", "content": [{"type": "text", "text": "hi"}], "tool_calls": null}]),
        json!([{"role": "tool", "tool_call_id": 1, "content": "x"}]),
        json!([]),
        json!([{"role": "user"}]),
    ];
    for messages in odd {
        let (status, _, text) = post_raw(&app, &body_with(messages.clone())).await;
        assert!(
            status == StatusCode::OK || status == StatusCode::BAD_REQUEST,
            "5xx が出た ({status}): messages = {messages}, body = {text}"
        );
        if status == StatusCode::BAD_REQUEST {
            let v: Value = serde_json::from_str(&text)
                .unwrap_or_else(|_| panic!("400 が JSON でない: {text}"));
            assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
        }
    }
}
