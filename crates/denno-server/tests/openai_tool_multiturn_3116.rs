//! task 3116: `POST /v1/chat/completions` の **マルチターン tool 履歴**と
//! **ストリーミング `delta.tool_calls` の引数組立**の監査。
//!
//! 対象は `src/openai.rs` の `split_messages` / `tool_call_to_xml` /
//! `completion_message` / `OaToolDeltaTranslator` と `src/stream_asm.rs`。
//! 既存の P2441 / P2926 / P1831 が固定していない角度だけを足す:
//!
//! A. `tool_call_id` の対応
//!    1. 1 つの assistant 内で id が重複しても履歴テキストは変わらない
//!    2. assistant をまたいで id が重複しても履歴テキストは変わらない
//!    3. id が食い違っても結果は **メッセージ順** に並ぶ (id で対応付けない)
//!    4. どの assistant も参照しない孤児の tool 結果も user 発話として通る
//!    5. `tool_call_id` の値は成功応答にも 400 封筒にも反射しない
//!
//! B. `arguments` の JSON
//!    6. 空文字 / 空白のみ / 欠落 / null / `{}` / 空白付き `{ }` / 空 object は
//!       すべて同じ履歴になる
//!    7. object 直書きと等価な JSON 文字列は同じ履歴になる
//!    8. 非 object の JSON 文字列 (配列・数値・文字列・null・true) は
//!       `messages[i].tool_calls[j]` の param 付き 400
//!
//! C. 応答側の id とストリーミング組立
//!    9. 同一の tool call が 2 回出ても id は必ず異なる (非ストリーム)
//!   10. 同名 2 call の引数が index ごとに混ざらない (stream / 非 stream 一致)
//!   11. 複数行の引数値が `delta.function.arguments` の連結で復元できる
//!   12. ストリームでも同一 call 2 回に別 id が付く
//!
//! D. 堅牢性
//!   13. assistant 以外の role に付いた `tool_calls` は無視される
//!   14. 重複 id の履歴は stream でも非 stream と同じプロンプトになる
//!   15. tool 周りの奇妙な payload は 200 か 400 に落ち、5xx / panic を出さない
//!
//! fixture は `tests/openai_tool_messages_audit_2926.rs` /
//! `tests/openai_tool_stream_audit_1831.rs` と同一方式 (ダミーモデル)。
//! GPU 不要・sleep 無し。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, tool_tokenizer, ScriptModel, DUMMY_EOS, DUMMY_VOCAB, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const TEST_CONTEXT: usize = 512;
const CHAT: &str = "/v1/chat/completions";

// ---------------------------------------------------------------------------
// ハーネス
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

/// 履歴テキストの比較用 (tool を出さないモデル)。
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

fn pieces(list: &[&str]) -> Vec<u32> {
    list.iter().map(|p| tid(p)).collect()
}

/// `city=Tokyo` の完全な block。
fn block_tokyo() -> Vec<u32> {
    pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        ">",
        "Ċ",
        "<parameter=",
        "city",
        ">",
        "Ċ",
        "Tokyo",
        "Ċ",
        "</parameter>",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
    ])
}

/// 引数なしの完全な block。
fn block_no_params() -> Vec<u32> {
    pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        "run_tool",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
    ])
}

/// 引数値が複数行 (`Tokyo\ncity`) になる block。
fn block_multiline() -> Vec<u32> {
    pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        ">",
        "Ċ",
        "<parameter=",
        "city",
        ">",
        "Ċ",
        "Tokyo",
        "Ċ",
        "city",
        "Ċ",
        "</parameter>",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
    ])
}

/// 複数 block を `Ċ` 区切りで連結し、最後に eos。
fn script_of(blocks: &[Vec<u32>]) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        if i > 0 {
            out.push(tid("Ċ"));
        }
        out.extend(b.iter().copied());
    }
    out.push(tid("eos"));
    out
}

fn script_app(script: Vec<u32>) -> Router {
    let model = ScriptModel::new(script, tid("t1"));
    let engine = Engine::from_parts(Box::new(model), tool_tokenizer().unwrap(), "denno-test", None);
    state_app(engine)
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

fn call(id: &str, name: &str, args: Value) -> Value {
    json!({
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    })
}

fn assistant_tool_calls(id_args: &[(&str, &str, Value)]) -> Value {
    let calls: Vec<Value> = id_args.iter().map(|(id, name, a)| call(id, name, a.clone())).collect();
    json!({"role": "assistant", "content": null, "tool_calls": calls})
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
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
    for bad in ["panicked", "RUST_BACKTRACE", "backtrace"] {
        assert!(!msg.contains(bad), "error.message に {bad:?} が漏れている: {msg}");
    }
    msg.to_string()
}

// ---------------------------------------------------------------------------
// ストリーム組立
// ---------------------------------------------------------------------------

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

/// `call_` + 24 桁の小文字 hex か。
fn is_call_id(s: &str) -> bool {
    s.strip_prefix("call_")
        .map(|h| {
            h.len() == 24 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .unwrap_or(false)
}

#[derive(Debug, Default)]
struct Streamed {
    content: String,
    /// index → (id, name, arguments の連結)
    calls: BTreeMap<u64, (String, String, String)>,
    order: Vec<u64>,
    finish: String,
}

/// `delta.tool_calls` の増分を index ごとに連結しつつ、OpenAI 仕様の形を検証する。
fn assemble_stream(text: &str) -> Streamed {
    let mut out = Streamed::default();
    let mut started: Vec<u64> = Vec::new();
    let mut finish_chunks = 0usize;
    for (n, c) in sse_chunks(text).iter().enumerate() {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk {n}: {c}");
        let choices = c["choices"].as_array().expect("choices が配列でない");
        if choices.is_empty() {
            continue; // usage chunk
        }
        let ch = &choices[0];
        assert_eq!(ch["index"], 0, "chunk {n}: choice index が 0 でない");
        let delta = &ch["delta"];
        if let Some(t) = delta["content"].as_str() {
            out.content.push_str(t);
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            assert_eq!(tcs.len(), 1, "chunk {n}: tool_calls が 1 要素でない: {c}");
            let tc = &tcs[0];
            let index = tc["index"].as_u64().expect("tool_call に index が無い");
            match tc["function"]["name"].as_str() {
                Some(name) => {
                    assert!(!started.contains(&index), "index {index} の start が重複: {c}");
                    started.push(index);
                    let id = tc["id"].as_str().expect("start chunk に id が無い");
                    assert!(is_call_id(id), "id の形が OpenAI 互換でない: {id}");
                    assert_eq!(tc["type"], "function", "start chunk の type: {c}");
                    assert_eq!(
                        tc["function"]["arguments"], "",
                        "start chunk の arguments は空文字のはず: {c}"
                    );
                    out.calls
                        .insert(index, (id.to_string(), name.to_string(), String::new()));
                    out.order.push(index);
                }
                None => {
                    assert!(tc.get("id").is_none(), "id が引数 chunk で再送されている: {c}");
                    assert!(tc.get("type").is_none(), "type が引数 chunk で再送されている: {c}");
                    assert!(
                        started.contains(&index),
                        "start していない index {index} に引数が来た: {c}"
                    );
                    let args = tc["function"]["arguments"]
                        .as_str()
                        .expect("引数 chunk に arguments が無い");
                    out.calls
                        .get_mut(&index)
                        .expect("start 済み index の引数が引けない")
                        .2
                        .push_str(args);
                }
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            finish_chunks += 1;
            out.finish = f.to_string();
        }
    }
    assert_eq!(finish_chunks, 1, "finish_reason chunk が 1 個でない: {text}");
    out
}

/// 非ストリーム応答の (finish_reason, content, calls[(name, arguments)])。
fn non_stream_shape(v: &Value) -> (String, String, Vec<(String, String)>) {
    let choice = &v["choices"][0];
    let finish = choice["finish_reason"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let msg = &choice["message"];
    let content = msg["content"].as_str().unwrap_or_default().to_string();
    let calls = msg["tool_calls"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|c| {
                    assert_eq!(c["type"], "function", "非ストリーム tool_call の type: {c}");
                    let id = c["id"].as_str().expect("非ストリーム tool_call に id が無い");
                    assert!(is_call_id(id), "id の形が OpenAI 互換でない: {id}");
                    (
                        c["function"]["name"].as_str().unwrap_or_default().to_string(),
                        c["function"]["arguments"]
                            .as_str()
                            .expect("非ストリーム arguments が文字列でない")
                            .to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    (finish, content, calls)
}

fn tools_json() -> Value {
    json!([{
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
    }, {
        "type": "function",
        "function": {"name": "run_tool", "description": "Run the tool"}
    }])
}

fn tool_body(messages: Value, stream: bool) -> Value {
    let mut b = json!({
        "model": "denno-test",
        "messages": messages,
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": stream,
        "tools": tools_json(),
    });
    if stream {
        b["stream_options"] = json!({"include_usage": true});
    }
    b
}

// ===========================================================================
// A. tool_call_id の対応
// ===========================================================================

#[tokio::test]
async fn duplicate_id_within_one_assistant_message_keeps_prompt() {
    let app = test_app();
    let distinct = json!([
        simple("user", json!("two calls")),
        assistant_tool_calls(&[
            ("call_a", "get_weather", json!("{\"city\":\"Tokyo\"}")),
            ("call_b", "run_tool", json!("{}")),
        ]),
        tool_msg(json!("call_a"), json!("sunny")),
        tool_msg(json!("call_b"), json!("done")),
    ]);
    let mut dup = distinct.clone();
    for c in dup[1]["tool_calls"].as_array_mut().unwrap() {
        c["id"] = json!("call_same");
    }
    for i in [2usize, 3] {
        dup[i]["tool_call_id"] = json!("call_same");
    }

    let a = completion(&app, body_with(distinct)).await;
    let b = completion(&app, body_with(dup)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "1 メッセージ内の id 重複が履歴テキストを変えた"
    );
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn duplicate_id_across_rounds_keeps_prompt() {
    let app = test_app();
    let unique = json!([
        simple("user", json!("loop")),
        assistant_tool_calls(&[("call_1", "get_weather", json!("{\"city\":\"Tokyo\"}"))]),
        tool_msg(json!("call_1"), json!("sunny")),
        assistant_tool_calls(&[("call_2", "run_tool", json!("{}"))]),
        tool_msg(json!("call_2"), json!("done")),
    ]);
    let mut reused = unique.clone();
    for i in [1usize, 3] {
        reused[i]["tool_calls"][0]["id"] = json!("call_1");
    }
    reused[4]["tool_call_id"] = json!("call_1");

    let a = completion(&app, body_with(unique)).await;
    let b = completion(&app, body_with(reused)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "ラウンドをまたぐ id 重複が履歴テキストを変えた"
    );
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn mismatched_tool_ids_keep_positional_pairing() {
    let app = test_app();
    // 結果の id が互い違いでも、履歴は **メッセージ順** に並ぶ (id で対応しない)。
    let implicit = json!([
        simple("user", json!("two calls")),
        assistant_tool_calls(&[
            ("call_a", "get_weather", json!("{\"city\":\"Tokyo\"}")),
            ("call_b", "run_tool", json!("{}")),
        ]),
        tool_msg(json!("call_b"), json!("second-first")),
        tool_msg(json!("call_a"), json!("first-second")),
    ]);
    let explicit = json!([
        simple("user", json!("two calls")),
        simple(
            "assistant",
            json!(format!(
                "{}\n\n<tool_call>\n<function=run_tool>\n</function>\n</tool_call>",
                xml("get_weather", "city", "Tokyo")
            )),
        ),
        simple("user", json!(wrapped("second-first"))),
        simple("user", json!(wrapped("first-second"))),
    ]);
    let a = completion(&app, body_with(implicit)).await;
    let b = completion(&app, body_with(explicit)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "id の食い違いで結果の並びが変わった (id 対応付けが入っている)"
    );
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn orphan_tool_result_without_any_tool_call_is_user_text() {
    let app = test_app();
    let implicit = json!([
        simple("user", json!("q")),
        tool_msg(json!("call_orphan"), json!("sunny")),
        simple("user", json!("next")),
    ]);
    let explicit = json!([
        simple("user", json!("q")),
        simple("user", json!(wrapped("sunny"))),
        simple("user", json!("next")),
    ]);
    let a = completion(&app, body_with(implicit)).await;
    let b = completion(&app, body_with(explicit)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "孤児の tool 結果が user 発話として並んでいない"
    );
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn tool_call_id_is_not_reflected_in_success_or_error_body() {
    let app = test_app();
    let canary = "sk-live-canary3116toolcallid";
    // 成功経路
    let ok = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            assistant_tool_calls(&[(canary, "get_weather", json!("{\"city\":\"Tokyo\"}"))]),
            tool_msg(json!(canary), json!("sunny")),
        ])),
    )
    .await;
    assert!(
        !ok.to_string().contains(canary),
        "成功応答に tool_call_id が反射している: {ok}"
    );
    // 400 経路 (arguments が壊れている)
    let (status, headers, text) = post_raw(
        &app,
        &body_with(json!([
            simple("user", json!("q")),
            assistant_tool_calls(&[(canary, "get_weather", json!("{broken"))]),
            tool_msg(json!(canary), json!("x")),
        ])),
    )
    .await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    assert_oa_error(status, &headers, &v);
    assert!(
        !text.contains(canary),
        "400 封筒に tool_call_id が反射している: {text}"
    );
}

// ===========================================================================
// B. arguments の JSON
// ===========================================================================

#[tokio::test]
async fn empty_and_whitespace_arguments_forms_share_one_prompt() {
    let app = test_app();
    let forms = [
        json!(""),
        json!(" "),
        json!("\n\t "),
        json!(null),
        json!({}),
        json!("{}"),
        json!("  { }  "),
    ];
    let mut want: Option<u64> = None;
    let mut want_content: Option<String> = None;
    for args in forms {
        let v = completion(
            &app,
            body_with(json!([
                simple("user", json!("q")),
                assistant_tool_calls(&[("call_a", "get_weather", args)]),
                tool_msg(json!("call_a"), json!("sunny")),
            ])),
        )
        .await;
        let n = prompt_tokens(&v);
        match want {
            None => {
                want = Some(n);
                want_content = Some(content_of(&v).to_string());
            }
            Some(w) => {
                assert_eq!(n, w, "空/空白 arguments の形でプロンプトが違う: {v}");
                assert_eq!(Some(content_of(&v).to_string()), want_content);
            }
        }
    }
    // 欠落 (キー自体が無い) も同じ
    let mut m = assistant_tool_calls(&[("call_a", "get_weather", json!("{}"))]);
    m["tool_calls"][0]["function"]
        .as_object_mut()
        .unwrap()
        .remove("arguments");
    let v = completion(
        &app,
        body_with(json!([
            simple("user", json!("q")),
            m,
            tool_msg(json!("call_a"), json!("sunny")),
        ])),
    )
    .await;
    assert_eq!(prompt_tokens(&v), want.unwrap(), "arguments 欠落でプロンプトが違う");
}

#[tokio::test]
async fn object_and_equivalent_json_string_arguments_share_one_prompt() {
    let app = test_app();
    let forms = [
        json!({"city": "Tokyo"}),
        json!("{\"city\":\"Tokyo\"}"),
        json!(" {\"city\" : \"Tokyo\"} "),
    ];
    let mut want: Option<u64> = None;
    for args in forms {
        let v = completion(
            &app,
            body_with(json!([
                simple("user", json!("q")),
                assistant_tool_calls(&[("call_a", "get_weather", args)]),
                tool_msg(json!("call_a"), json!("sunny")),
            ])),
        )
        .await;
        match want {
            None => want = Some(prompt_tokens(&v)),
            Some(w) => assert_eq!(prompt_tokens(&v), w, "object / 文字列で履歴が違う: {v}"),
        }
    }
}

#[tokio::test]
async fn scalar_and_array_argument_strings_are_400_with_param() {
    let app = test_app();
    for bad in [
        json!("[]"),
        json!("[1,2]"),
        json!("1"),
        json!("true"),
        json!("null"),
        json!("\"x\""),
    ] {
        let messages = json!([
            simple("user", json!("q")),
            assistant_tool_calls(&[("call_a", "get_weather", bad.clone())]),
        ]);
        let (status, headers, text) = post_raw(&app, &body_with(messages.clone())).await;
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        assert_oa_error(status, &headers, &v);
        assert_eq!(
            v["error"]["param"], "messages[1].tool_calls[0]",
            "param が違う ({bad}): {v}"
        );
        // stream 側も SSE を開かずに同じ 400
        let (s2, _, t2) = post_raw(&app, &stream_body_with(messages)).await;
        assert_eq!(s2, StatusCode::BAD_REQUEST, "stream が 400 でない ({bad}): {t2}");
        let v2: Value = serde_json::from_str(&t2).unwrap_or(Value::Null);
        assert_eq!(v2["error"]["type"], "invalid_request_error", "stream body: {v2}");
    }
}

// ===========================================================================
// C. 応答側の id とストリーミング組立
// ===========================================================================

#[tokio::test]
async fn duplicate_identical_tool_calls_get_distinct_ids_non_stream() {
    let app = script_app(script_of(&[block_tokyo(), block_tokyo()]));
    let (status, v) = post(
        &app,
        &tool_body(json!([simple("user", json!("twice"))]), false),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let (finish, content, calls) = non_stream_shape(&v);
    assert_eq!(finish, "tool_calls");
    assert_eq!(content, "", "tool call のみの応答に本文が混ざった: {v}");
    assert_eq!(calls.len(), 2, "同一 call 2 回が 2 件になっていない: {v}");
    assert_eq!(calls[0], calls[1], "同一 call の引数が違う: {v}");
    let ids: Vec<&str> = v["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    assert_ne!(ids[0], ids[1], "同一内容の call に同じ id が付いた: {v}");
}

#[tokio::test]
async fn stream_two_same_name_calls_keep_arguments_per_index() {
    let script = script_of(&[block_tokyo(), block_no_params()]);
    // 非ストリーム
    let app = script_app(script.clone());
    let (status, v) = post(&app, &tool_body(json!([simple("user", json!("two"))]), false)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let (finish, ns_content, ns_calls) = non_stream_shape(&v);
    assert_eq!(finish, "tool_calls");
    assert_eq!(ns_calls.len(), 2, "{v}");
    assert_eq!(ns_calls[0].0, "get_weather");
    assert_eq!(ns_calls[1].0, "run_tool");

    // ストリーム
    let app = script_app(script);
    let (status, text) = post_sse(&app, &tool_body(json!([simple("user", json!("two"))]), true)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let st = assemble_stream(&text);
    assert_eq!(st.finish, "tool_calls", "{text}");
    assert_eq!(st.order, vec![0, 1], "index が送出順でない: {text}");
    assert_eq!(st.content, ns_content, "本文が stream / 非 stream で違う");
    assert_eq!(st.calls[&0].1, "get_weather");
    assert_eq!(st.calls[&1].1, "run_tool");
    let a0: Value = serde_json::from_str(&st.calls[&0].2).expect("index 0 の引数が JSON でない");
    let a1: Value = serde_json::from_str(&st.calls[&1].2).expect("index 1 の引数が JSON でない");
    assert_eq!(a0, json!({"city": "Tokyo"}), "index 0 の引数: {text}");
    assert_eq!(a1, json!({}), "index 1 の引数: {text}");
    assert_ne!(st.calls[&0].0, st.calls[&1].0, "同名 2 call の id が同じ: {text}");
    assert_eq!(
        vec![
            (st.calls[&0].1.clone(), st.calls[&0].2.clone()),
            (st.calls[&1].1.clone(), st.calls[&1].2.clone()),
        ],
        ns_calls,
        "stream の連結結果が非 stream と違う"
    );
}

#[tokio::test]
async fn stream_multiline_argument_round_trips() {
    let script = script_of(&[block_multiline()]);
    let app = script_app(script.clone());
    let (status, v) = post(&app, &tool_body(json!([simple("user", json!("ml"))]), false)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let (_, _, ns_calls) = non_stream_shape(&v);
    let ns_args: Value = serde_json::from_str(&ns_calls[0].1).expect("非 stream 引数が JSON でない");
    assert_eq!(
        ns_args,
        json!({"city": "Tokyo\ncity"}),
        "複数行の引数値が非 stream で復元できていない: {v}"
    );

    let app = script_app(script);
    let (status, text) = post_sse(&app, &tool_body(json!([simple("user", json!("ml"))]), true)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let st = assemble_stream(&text);
    let joined = st.calls[&0].2.clone();
    let parsed: Value = serde_json::from_str(&joined).expect("連結した引数が JSON でない");
    assert_eq!(parsed, ns_args, "stream の連結結果が非 stream と違う: {text}");
    // 連結結果は 1 つの JSON として閉じている (チャンク境界で切れていない)
    assert!(joined.starts_with('{') && joined.ends_with('}'), "{joined}");
}

#[tokio::test]
async fn stream_duplicate_identical_calls_get_distinct_ids() {
    let app = script_app(script_of(&[block_tokyo(), block_tokyo()]));
    let (status, text) = post_sse(&app, &tool_body(json!([simple("user", json!("twice"))]), true)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let st = assemble_stream(&text);
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(st.order, vec![0, 1], "{text}");
    assert_ne!(st.calls[&0].0, st.calls[&1].0, "同一 call 2 回に同じ id: {text}");
    assert_eq!(st.calls[&0].2, st.calls[&1].2, "同一 call の引数が違う: {text}");
    let parsed: Value = serde_json::from_str(&st.calls[&0].2).unwrap();
    assert_eq!(parsed, json!({"city": "Tokyo"}));
}

// ===========================================================================
// D. 堅牢性
// ===========================================================================

#[tokio::test]
async fn tool_calls_on_non_assistant_roles_are_ignored() {
    let app = test_app();
    let plain = json!([
        simple("user", json!("q")),
        tool_msg(json!("c1"), json!("sunny")),
    ]);
    let mut with_calls = plain.clone();
    with_calls[0]["tool_calls"] = json!([call("c9", "get_weather", json!("{\"city\":\"Tokyo\"}"))]);
    with_calls[1]["tool_calls"] = json!([call("c8", "run_tool", json!("{}"))]);

    let a = completion(&app, body_with(plain)).await;
    let b = completion(&app, body_with(with_calls)).await;
    assert_eq!(
        prompt_tokens(&a),
        prompt_tokens(&b),
        "assistant 以外の tool_calls が履歴へ漏れている"
    );
    assert_eq!(content_of(&a), content_of(&b));
}

#[tokio::test]
async fn stream_history_with_duplicate_ids_matches_non_stream() {
    let messages = json!([
        simple("user", json!("loop")),
        assistant_tool_calls(&[("call_same", "get_weather", json!("{\"city\":\"Tokyo\"}"))]),
        tool_msg(json!("call_same"), json!("sunny")),
        assistant_tool_calls(&[("call_same", "run_tool", json!("{}"))]),
        tool_msg(json!("call_other"), json!("done")),
    ]);
    let app = test_app();
    let ns = completion(&app, body_with(messages.clone())).await;
    let (status, text) = post_sse(&app, &stream_body_with(messages)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let st = assemble_stream(&text);
    assert_eq!(
        st.content,
        content_of(&ns),
        "重複 id 履歴で stream / 非 stream の本文が違う"
    );
    assert_eq!(st.finish, "stop", "tool を出さないモデルの finish: {text}");
}

#[tokio::test]
async fn weird_tool_payloads_are_200_or_400_never_5xx() {
    let app = test_app();
    let cases: Vec<(&str, Value)> = vec![
        ("tool_calls null", json!([simple("user", json!("q")), {"role": "assistant", "content": null, "tool_calls": null}])),
        ("tool_calls empty", json!([simple("user", json!("q")), {"role": "assistant", "content": null, "tool_calls": []}])),
        ("tool_calls object", json!([simple("user", json!("q")), {"role": "assistant", "content": null, "tool_calls": {}}])),
        ("tool_calls string", json!([simple("user", json!("q")), {"role": "assistant", "content": null, "tool_calls": "x"}])),
        ("id object", json!([simple("user", json!("q")), {"role": "assistant", "content": null, "tool_calls": [{"id": {"a": 1}, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]}])),
        ("function missing", json!([simple("user", json!("q")), {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function"}]}])),
        ("arguments number", json!([simple("user", json!("q")), assistant_tool_calls(&[("c", "get_weather", json!(5))])])),
        ("name blank", json!([simple("user", json!("q")), assistant_tool_calls(&[("c", "  ", json!("{}"))])])),
        ("tool content object", json!([simple("user", json!("q")), {"role": "tool", "tool_call_id": "c", "content": {"a": 1}}])),
        ("tool id array", json!([simple("user", json!("q")), {"role": "tool", "tool_call_id": [1, 2], "content": "x"}])),
        ("tool role only", json!([simple("user", json!("q")), {"role": "tool"}])),
        ("nested object args", json!([simple("user", json!("q")), assistant_tool_calls(&[("c", "get_weather", json!({"city": "Tokyo", "n": {"x": [1, 2]}}))]), tool_msg(json!("c"), json!("ok"))])),
        ("long tool_call_id", json!([simple("user", json!("q")), {"role": "tool", "tool_call_id": "z".repeat(4096), "content": "x"}])),
    ];
    for (label, messages) in cases {
        let (status, headers, text) = post_raw(&app, &body_with(messages)).await;
        assert!(
            status == StatusCode::OK || status == StatusCode::BAD_REQUEST,
            "{label}: 5xx が返った ({status}): {text}"
        );
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if status == StatusCode::BAD_REQUEST {
            assert_oa_error(status, &headers, &v);
        } else {
            assert!(
                v["choices"].as_array().map(|a| !a.is_empty()).unwrap_or(false),
                "{label}: 200 なのに choices が無い: {v}"
            );
        }
        assert!(!text.contains("panicked"), "{label}: panic 文言: {text}");
    }
}
