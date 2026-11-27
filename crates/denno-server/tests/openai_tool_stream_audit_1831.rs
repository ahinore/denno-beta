//! P1831: OpenAI 互換 `POST /v1/chat/completions` の tool call 送出の監査。
//!
//! 監査対象 (`src/openai.rs` の `stream_response` / `completion_message` と
//! `src/stream_asm.rs` の `StreamAssembler`):
//!
//! - ストリームの `choices[0].delta.tool_calls` 増分が、非ストリームの
//!   `message.tool_calls` と同じ (id 形式 / type / function.name /
//!   function.arguments の連結結果) に組み上がること
//! - index が送出順 (0 始まり) で、id / type は start chunk にだけ載ること
//! - 壊れた / 未完結の tool_call block は panic せず、既存契約どおり
//!   「block 全体を本文テキストとして残す」に縮退すること (両経路で同一)
//! - `max_tokens` 打ち切り時の finish_reason
//!
//! `denno-engine` の tool 用ダミー (ByteLevel デコーダ + `ScriptModel`) で、
//! モデルが実際に `<tool_call>` block を吐く状況を HTTP ワイヤで見る。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// ハーネス
// ---------------------------------------------------------------------------

/// TOOL_VOCAB の piece → id。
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

/// 完全な tool_call block 1 個 (`city=Tokyo`) + eos。
fn block_script(name: &str) -> Vec<u32> {
    pieces(&[
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        name,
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
        "eos",
    ])
}

/// 複数 block を連結したスクリプト (最後の eos 1 個だけ)。
fn multi_block_script(names: &[&str]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let mut s = block_script(n);
        if i + 1 != names.len() {
            s.pop(); // 末尾 eos を外して次へ
        }
        out.extend(s);
    }
    out
}

fn script_app(script: Vec<u32>) -> Router {
    let model = ScriptModel::new(script, tid("t1"));
    let engine = Engine::from_parts(Box::new(model), tool_tokenizer().unwrap(), "denno-test", None);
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

async fn post(app: &Router, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn post_sse(app: &Router, body: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

/// SSE 本文の `data:` 行を JSON chunk 列にする (`[DONE]` は捨てる)。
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

fn body_with(stream: bool, max_tokens: u64, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    body
}

/// ストリームを組み上げた結果。
#[derive(Debug, Default)]
struct Assembled {
    content: String,
    /// index → (id, name, arguments の連結)
    calls: BTreeMap<u64, (String, String, String)>,
    finish: String,
    /// start chunk の出現順 index
    order: Vec<u64>,
    /// tool_calls を含む chunk 数
    tool_chunks: usize,
    /// finish_reason が非 null の chunk 数
    finish_chunks: usize,
}

/// ストリームの chunk 列を厳密に検証しながら 1 つの応答へ組み上げる。
///
/// 検証する不変条件:
/// - `object` は全 chunk で `chat.completion.chunk`、`index` は 0 のみ
/// - 最初の chunk は `delta.role = "assistant"`
/// - start chunk は index / id / type / function.name / function.arguments "" を
///   すべて持つ。id は `call_` + 24hex
/// - 引数 chunk は index と function.arguments だけを持ち、id / type を再送しない
/// - 同じ index の start が 2 回出ない
fn assemble(text: &str) -> Assembled {
    let chunks = sse_chunks(text);
    assert!(!chunks.is_empty(), "chunk が 1 個も無い: {text}");
    let mut a = Assembled::default();
    let mut started: Vec<u64> = Vec::new();
    let mut role_seen = false;
    for (n, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk {n}: {c}");
        assert!(
            c["id"].as_str().map(|s| s.starts_with("chatcmpl-")).unwrap_or(false),
            "chunk {n}: {c}"
        );
        let choices = c["choices"].as_array().expect("choices が配列でない");
        // usage chunk だけ choices が空 (OpenAI 仕様)
        if choices.is_empty() {
            continue;
        }
        assert_eq!(choices.len(), 1, "chunk {n}: choices 長が 1 でない");
        let ch = &choices[0];
        assert_eq!(ch["index"], 0, "chunk {n}: choice index が 0 でない");
        let delta = &ch["delta"];
        if n == 0 {
            assert_eq!(delta["role"], "assistant", "先頭 chunk に role が無い: {c}");
            role_seen = true;
        }
        if let Some(t) = delta["content"].as_str() {
            a.content.push_str(t);
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            a.tool_chunks += 1;
            assert_eq!(tcs.len(), 1, "chunk {n}: tool_calls が 1 要素でない: {c}");
            let tc = &tcs[0];
            let index = tc["index"].as_u64().expect("tool_call に index が無い");
            match tc["function"]["name"].as_str() {
                Some(name) => {
                    // start chunk
                    assert!(!started.contains(&index), "index {index} の start が重複: {c}");
                    started.push(index);
                    let id = tc["id"].as_str().expect("start chunk に id が無い");
                    assert!(is_call_id(id), "id の形が OpenAI 互換でない: {id}");
                    assert_eq!(tc["type"], "function", "start chunk の type: {c}");
                    assert_eq!(
                        tc["function"]["arguments"], "",
                        "start chunk の arguments は空文字のはず: {c}"
                    );
                    a.calls.insert(
                        index,
                        (id.to_string(), name.to_string(), String::new()),
                    );
                    a.order.push(index);
                }
                None => {
                    // 引数 chunk
                    assert!(
                        tc.get("id").is_none(),
                        "id が引数 chunk で再送されている: {c}"
                    );
                    assert!(
                        tc.get("type").is_none(),
                        "type が引数 chunk で再送されている: {c}"
                    );
                    assert!(
                        started.contains(&index),
                        "start していない index {index} に引数が来た: {c}"
                    );
                    let args = tc["function"]["arguments"]
                        .as_str()
                        .expect("引数 chunk に arguments が無い");
                    let slot = a
                        .calls
                        .get_mut(&index)
                        .expect("start 済み index の引数が引けない");
                    slot.2.push_str(args);
                }
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            a.finish_chunks += 1;
            a.finish = f.to_string();
        }
    }
    assert!(role_seen, "role chunk が無い: {text}");
    assert_eq!(a.finish_chunks, 1, "finish_reason chunk が 1 個でない: {text}");
    a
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
                    assert!(
                        c.get("index").is_none(),
                        "非ストリーム tool_call に index が載っている: {c}"
                    );
                    let id = c["id"]
                        .as_str()
                        .expect("非ストリーム tool_call に id が無い");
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

/// 同じスクリプトを stream / 非 stream の両方で流し、組み上げ結果を返す。
async fn both(
    script: Vec<u32>,
    body: Value,
) -> ((String, String, Vec<(String, String)>), Assembled) {
    let app = script_app(script.clone());
    let (status, v) = post(&app, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "非ストリームが OK でない: {v}");
    let ns = non_stream_shape(&v);

    let app = script_app(script);
    let mut sse_body = body;
    sse_body["stream"] = json!(true);
    let (status, text) = post_sse(&app, sse_body).await;
    assert_eq!(status, StatusCode::OK, "ストリームが OK でない: {text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "末尾が [DONE] でない: {text}");
    let st = assemble(&text);
    (ns, st)
}

/// ストリーム組み上げ結果の tool_calls を (name, arguments) 列にする。
fn stream_calls(a: &Assembled) -> Vec<(String, String)> {
    a.calls
        .values()
        .map(|(_, n, args)| (n.clone(), args.clone()))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. 増分の組み上げ = 非ストリームの応答
// ---------------------------------------------------------------------------

#[tokio::test]
async fn streamed_deltas_assemble_to_the_non_stream_tool_call() {
    let (ns, st) = both(
        block_script("get_weather"),
        body_with(false, 64, Some(tools_json())),
    )
    .await;

    assert_eq!(st.finish, "tool_calls", "finish_reason: {:?}", st.finish);
    assert_eq!(ns.0, "tool_calls", "非ストリーム finish_reason: {ns:?}");
    assert_eq!(st.order, vec![0], "index が 0 始まりでない: {:?}", st.order);
    assert_eq!(st.calls.len(), 1, "組み上げた call 数: {:?}", st.calls);

    // name / arguments の連結結果が非ストリームと一致する
    assert_eq!(stream_calls(&st), ns.2, "stream / 非 stream の call が違う");
    let args = &st.calls[&0].2;
    assert_eq!(
        serde_json::from_str::<Value>(args).expect("連結した arguments が JSON でない"),
        json!({"city": "Tokyo"}),
        "arguments = {args:?}"
    );
    // 本文 (block の前のテキスト) も一致する
    assert_eq!(st.content, ns.1, "本文が stream / 非 stream で違う");
    assert_eq!(st.content, "Checking.", "本文: {:?}", st.content);
}

#[tokio::test]
async fn streamed_start_chunk_carries_the_full_openai_shape() {
    let app = script_app(block_script("get_weather"));
    let (status, text) = post_sse(&app, body_with(true, 64, Some(tools_json()))).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let chunks = sse_chunks(&text);
    // role chunk → tool start → arguments → finish_reason
    let start = chunks
        .iter()
        .find(|c| c["choices"][0]["delta"]["tool_calls"].is_array())
        .expect("tool_calls chunk が無い");
    let tc = &start["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(tc["index"], 0);
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    assert_eq!(tc["function"]["arguments"], "");
    assert!(is_call_id(tc["id"].as_str().unwrap()));
    // 最終 chunk は delta が空で finish_reason を持つ
    let last = chunks.last().expect("chunk が無い");
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
}

// ---------------------------------------------------------------------------
// 2. 複数 block: index の連番と引数の独立
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multi_block_indices_are_sequential_and_arguments_stay_per_index() {
    let script = multi_block_script(&["get_weather", "run_tool", "get_weather"]);
    let (ns, st) = both(script, body_with(false, 64, Some(tools_json()))).await;

    assert_eq!(st.order, vec![0, 1, 2], "index が送出順でない: {:?}", st.order);
    assert_eq!(ns.0, "tool_calls");
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(ns.2.len(), 3);
    assert_eq!(stream_calls(&st), ns.2, "stream / 非 stream の call が違う");

    let mut ids: Vec<&String> = st.calls.values().map(|(id, _, _)| id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 3, "id が重複: {:?}", st.calls);
    for (idx, (_, name, args)) in &st.calls {
        assert_eq!(name, if *idx == 1 { "run_tool" } else { "get_weather" });
        assert_eq!(
            serde_json::from_str::<Value>(args).expect("arguments が JSON でない"),
            json!({"city": "Tokyo"}),
            "index = {idx}"
        );
    }
    assert_eq!(st.content, "Checking.Checking.Checking.", "本文: {:?}", st.content);
    assert_eq!(st.content, ns.1);
}

// ---------------------------------------------------------------------------
// 3. 引数なしの呼び出しは `{}`
// ---------------------------------------------------------------------------

#[tokio::test]
async fn call_without_parameters_assembles_to_empty_object() {
    let script = pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        "run_tool",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]);
    let (ns, st) = both(script, body_with(false, 64, Some(tools_json()))).await;

    assert_eq!(ns.0, "tool_calls");
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(ns.2, vec![("run_tool".to_string(), "{}".to_string())]);
    assert_eq!(stream_calls(&st), ns.2);
    assert_eq!(st.calls[&0].2, "{}", "引数なしは {{}} のはず");
    // 本文が空のときは非ストリームで content: null (OpenAI 仕様)
    assert_eq!(ns.1, "", "本文: {:?}", ns.1);
    assert_eq!(st.content, "");
}

// ---------------------------------------------------------------------------
// 4. 壊れた block は panic せず本文テキストへ縮退する (両経路で同一)
// ---------------------------------------------------------------------------

/// `tools` 有効のまま、パース不能な block を吐かせて縮退を確かめる。
async fn assert_degrades_to_text(script: Vec<u32>, label: &str) {
    let (ns, st) = both(script, body_with(false, 64, Some(tools_json()))).await;
    assert!(ns.2.is_empty(), "{label}: 非ストリームで tool_calls が出た: {ns:?}");
    assert!(
        st.calls.is_empty(),
        "{label}: ストリームで tool_calls が出た: {:?}",
        st.calls
    );
    assert_eq!(ns.0, "stop", "{label}: 非ストリーム finish_reason: {ns:?}");
    assert_eq!(st.finish, "stop", "{label}: finish_reason: {:?}", st.finish);
    assert!(
        ns.1.contains("<tool_call>"),
        "{label}: 生 block が本文に残っていない: {:?}",
        ns.1
    );
    assert_eq!(st.content, ns.1, "{label}: 本文が stream / 非 stream で違う");
}

#[tokio::test]
async fn malformed_block_with_empty_function_name_degrades_to_text() {
    let script = pieces(&[
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]);
    assert_degrades_to_text(script, "name 空").await;
}

#[tokio::test]
async fn malformed_block_with_empty_parameter_key_degrades_to_text() {
    let script = pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        ">",
        "Ċ",
        "<parameter=",
        ">",
        "Ċ",
        "Tokyo",
        "Ċ",
        "</parameter>",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]);
    assert_degrades_to_text(script, "parameter key 空").await;
}

#[tokio::test]
async fn block_with_unclosed_parameter_degrades_to_text() {
    let script = pieces(&[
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
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]);
    assert_degrades_to_text(script, "parameter 未閉じ").await;
}

#[tokio::test]
async fn block_without_function_wrapper_degrades_to_text() {
    // `<function=...>` が無い (ただのテキスト) → パース不能
    let script = pieces(&[
        "<tool_call>",
        "Ċ",
        "Tokyo",
        "Ċ",
        "</tool_call>",
        "eos",
    ]);
    assert_degrades_to_text(script, "function wrapper 無し").await;
}

#[tokio::test]
async fn unclosed_block_at_eos_stays_text() {
    // `</tool_call>` が来ないまま EOS → block とみなさず本文として残す
    let script = pieces(&[
        "Checking.",
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        ">",
        "Ċ",
        "</function>",
        "eos",
    ]);
    let (ns, st) = both(script, body_with(false, 64, Some(tools_json()))).await;
    assert!(ns.2.is_empty(), "非ストリームで tool_calls が出た: {ns:?}");
    assert!(st.calls.is_empty(), "ストリームで tool_calls が出た: {:?}", st.calls);
    assert_eq!(ns.0, "stop");
    assert_eq!(st.finish, "stop");
    assert!(ns.1.starts_with("Checking."), "本文: {:?}", ns.1);
    assert!(ns.1.contains("<tool_call>"), "本文: {:?}", ns.1);
    assert_eq!(st.content, ns.1, "本文が stream / 非 stream で違う");
}

// ---------------------------------------------------------------------------
// 5. 1 個目が正しく 2 個目が壊れている場合
// ---------------------------------------------------------------------------

#[tokio::test]
async fn valid_then_malformed_keeps_the_valid_call_and_the_broken_text() {
    let mut script = block_script("get_weather");
    script.pop(); // eos
    script.extend(pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]));
    let (ns, st) = both(script, body_with(false, 64, Some(tools_json()))).await;

    assert_eq!(ns.0, "tool_calls", "非ストリーム finish_reason: {ns:?}");
    assert_eq!(st.finish, "tool_calls", "finish_reason: {:?}", st.finish);
    assert_eq!(ns.2.len(), 1, "非ストリーム calls: {ns:?}");
    assert_eq!(st.order, vec![0], "index: {:?}", st.order);
    assert_eq!(stream_calls(&st), ns.2, "stream / 非 stream の call が違う");
    // 壊れた 2 個目は本文に残る (両経路で同じ)
    assert!(
        ns.1.contains("<function=>"),
        "壊れた block が本文に残っていない: {:?}",
        ns.1
    );
    assert_eq!(st.content, ns.1, "本文が stream / 非 stream で違う");
}

// ---------------------------------------------------------------------------
// 6. max_tokens 打ち切り
// ---------------------------------------------------------------------------

#[tokio::test]
async fn truncation_inside_a_block_yields_length_and_no_tool_calls() {
    // block_script は 19 token (本文 1 + block 17 + eos 1)。8 で切ると
    // `<parameter=` の途中で終わる。
    let (ns, st) = both(block_script("get_weather"), body_with(false, 8, Some(tools_json()))).await;

    assert_eq!(ns.0, "length", "非ストリーム finish_reason: {ns:?}");
    assert_eq!(st.finish, "length", "finish_reason: {:?}", st.finish);
    assert!(ns.2.is_empty(), "未完結 block が tool_calls になった: {ns:?}");
    assert!(st.calls.is_empty(), "未完結 block が tool_calls になった: {:?}", st.calls);
    // 未完結 block は本文として流れる (両経路で同一)
    assert!(
        ns.1.contains("<tool_call>") && ns.1.ends_with("<parameter="),
        "本文: {:?}",
        ns.1
    );
    assert_eq!(st.content, ns.1, "本文が stream / 非 stream で違う");
}

#[tokio::test]
async fn truncation_after_a_complete_block_reports_the_same_finish_reason_on_both_paths() {
    // block が閉じた直後 (eos の手前) で max_tokens に当たる。
    // 監査メモ: 両経路とも「tool_calls があるなら finish_reason は tool_calls」を
    // 優先する (P797 の規則。`/v1/messages` の stop_reason = "tool_use" と同じ扱い)。
    // OpenAI 本来の "length" はここでは失われる — 既知の差として固定する。
    let (ns, st) = both(
        block_script("get_weather"),
        body_with(false, 18, Some(tools_json())),
    )
    .await;

    assert_eq!(ns.2.len(), 1, "非ストリーム calls: {ns:?}");
    assert_eq!(st.calls.len(), 1, "ストリーム calls: {:?}", st.calls);
    assert_eq!(stream_calls(&st), ns.2, "stream / 非 stream の call が違う");
    assert_eq!(ns.0, st.finish, "finish_reason が経路で違う: {ns:?} / {:?}", st.finish);
    assert_eq!(ns.0, "tool_calls", "監査時点の規則: {ns:?}");
}

// ---------------------------------------------------------------------------
// 7. tool_choice: none は生テキスト (block を解釈しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_choice_none_streams_the_raw_block_as_text() {
    let mut body = body_with(false, 64, Some(tools_json()));
    body["tool_choice"] = json!("none");
    let (ns, st) = both(block_script("get_weather"), body).await;

    assert!(ns.2.is_empty(), "none なのに tool_calls: {ns:?}");
    assert!(st.calls.is_empty(), "none なのに tool_calls: {:?}", st.calls);
    assert_eq!(ns.0, "stop");
    assert_eq!(st.finish, "stop");
    assert!(ns.1.contains("<tool_call>"), "本文: {:?}", ns.1);
    assert_eq!(st.content, ns.1, "本文が stream / 非 stream で違う");
}

// ---------------------------------------------------------------------------
// 8. 宣言していないツール名はそのまま通す (サーバー側で検証しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn undeclared_tool_name_is_passed_through_on_both_paths() {
    // 宣言していない名前 (run_tool は tools に無い) でも 400 にせず、モデルの
    // 出力をそのまま返す (OpenAI と同じ。名前の妥当性はクライアントの責務)。
    let only_weather = json!([tools_json()[0].clone()]);
    let (ns, st) = both(block_script("run_tool"), body_with(false, 64, Some(only_weather))).await;

    assert_eq!(ns.0, "tool_calls");
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(ns.2.len(), 1, "非ストリーム calls: {ns:?}");
    assert_eq!(ns.2[0].0, "run_tool", "名前が書き換えられた: {ns:?}");
    assert_eq!(stream_calls(&st), ns.2, "stream / 非 stream の call が違う");
}

// ---------------------------------------------------------------------------
// 9. stream_options.include_usage と tool_calls の共存
// ---------------------------------------------------------------------------
#[tokio::test]
async fn include_usage_keeps_tool_calls_and_appends_the_usage_chunk() {
    let mut body = body_with(true, 64, Some(tools_json()));
    body["stream_options"] = json!({"include_usage": true});
    let app = script_app(block_script("get_weather"));
    let (status, text) = post_sse(&app, body).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let chunks = sse_chunks(&text);
    // 全 chunk に usage キー (最後だけ実値、それ以外は null)
    for (n, c) in chunks.iter().enumerate() {
        assert!(c.get("usage").is_some(), "chunk {n} に usage が無い: {c}");
        if n + 1 != chunks.len() {
            assert_eq!(c["usage"], Value::Null, "chunk {n} の usage が null でない: {c}");
        }
    }
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]), "usage chunk の choices が空でない: {last}");
    assert!(
        last["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "usage が埋まっていない: {last}"
    );
    assert!(last["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0, "{last}");

    // tool_calls の組み上げは include_usage の有無に影響されない
    let st = assemble(&text);
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(st.order, vec![0]);
    assert_eq!(
        serde_json::from_str::<Value>(&st.calls[&0].2).expect("arguments が JSON でない"),
        json!({"city": "Tokyo"})
    );
}

// ---------------------------------------------------------------------------
// 10. block の後ろに本文が続く場合の本文パリティ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn text_after_a_block_matches_non_stream_content() {
    let mut script = block_script("get_weather");
    script.pop(); // eos
    script.extend(pieces(&["Checking.", "eos"]));
    let (ns, st) = both(script, body_with(false, 64, Some(tools_json()))).await;

    assert_eq!(ns.0, "tool_calls");
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(stream_calls(&st), ns.2, "stream / 非 stream の call が違う");
    assert_eq!(st.content, ns.1, "本文が stream / 非 stream で違う");
    assert_eq!(st.content, "Checking.Checking.", "本文: {:?}", st.content);
}

// ---------------------------------------------------------------------------
// 11. モデル由来の名前でも SSE の枠組みを壊さない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn model_controlled_name_with_newline_keeps_sse_framing_intact() {
    // `<function=...>` の名前はモデル出力そのまま (trim のみ)。名前に改行が
    // 入っても JSON エスケープされ、`data:` 行が分割されないこと。
    let script = pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        "get_weather",
        "Ċ",
        "run_tool",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
        "eos",
    ]);
    let app = script_app(script);
    let (status, text) = post_sse(&app, body_with(true, 64, Some(tools_json()))).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    // data 行が chunk 数 + [DONE] と一致する = 改行で行が割れていない
    let data_lines = text.lines().filter(|l| l.starts_with("data: ")).count();
    let chunks = sse_chunks(&text);
    assert_eq!(
        data_lines,
        chunks.len() + 1,
        "data 行数が chunk 数 + 1 でない (SSE が分割された): {text}"
    );

    let st = assemble(&text);
    assert_eq!(st.finish, "tool_calls");
    assert_eq!(
        st.calls[&0].1, "get_weather\nrun_tool",
        "名前がそのまま通っていない: {:?}",
        st.calls
    );

    // 非ストリームも同じ名前を返す (パニックしない)
    let app = script_app(block_script("get_weather"));
    let (status, v) = post(&app, body_with(false, 64, Some(tools_json()))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
}
