//! P3291: OpenAI 互換 `POST /v1/chat/completions` のストリーミング SSE
//! における複数 tool call 送出の監査。
//!
//! 監査対象 (`src/openai.rs` の `stream_response` / `OaToolDeltaTranslator` と
//! `src/stream_asm.rs` の `StreamAssembler`):
//!
//! - `delta.tool_calls[].index` が 0 始まりで単調増加し、start が重複しないこと
//! - `id` / `type` は各 call の start chunk にだけ載り、引数 chunk では再送しないこと
//! - 引数 chunk を index ごとに連結した文字列が妥当な JSON になり、非ストリームの
//!   `message.tool_calls[].function.arguments` と一致すること
//! - 最終 chunk の `finish_reason` が `tool_calls` で、finish chunk がちょうど 1 個であること
//!
//! `denno-engine` の tool 用ダミー (ByteLevel デコーダ + `ScriptModel`) で、モデルが
//! 実際に `<tool_call>` block を吐く状況を HTTP ワイヤで見る。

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

/// 1 個の tool_call block (`<function=name>` に `params` の parameter を並べる)。
/// `params` は (key, value) の列。value は生トークン列で渡す。
fn block_with(name: &str, params: &[(&str, &str)]) -> Vec<u32> {
    let mut script = pieces(&["<tool_call>", "Ċ", "<function=", name, ">", "Ċ"]);
    for (k, v) in params {
        script.extend(pieces(&["<parameter=", k, ">", "Ċ", v, "Ċ", "</parameter>", "Ċ"]));
    }
    script.extend(pieces(&["</function>", "Ċ", "</tool_call>"]));
    script
}

/// 複数 block を連結したスクリプト (最後に eos 1 個)。
fn join_blocks(blocks: Vec<Vec<u32>>) -> Vec<u32> {
    let mut out = Vec::new();
    for b in blocks {
        out.extend(b);
    }
    out.push(tid("eos"));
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
        .map(|h| h.len() == 24 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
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
                "properties": {"city": {"type": "string"}, "天気": {"type": "string"}},
                "required": ["city"]
            }
        }
    }, {
        "type": "function",
        "function": {"name": "run_tool", "description": "Run the tool"}
    }])
}

fn body(stream: bool, tools: Option<Value>) -> Value {
    let mut body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 128,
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
    /// index → (id, name, arguments の連結)
    calls: BTreeMap<u64, (String, String, String)>,
    /// start chunk の index 出現順
    order: Vec<u64>,
    /// 引数 chunk の (index, partial_json) を到着順に
    arg_chunks: Vec<(u64, String)>,
    /// start chunk 数
    starts: usize,
    /// id を載せた chunk 数
    id_chunks: usize,
    finish: String,
    finish_chunks: usize,
    /// finish chunk が現れた chunk 番号
    finish_at: Option<usize>,
    /// 最後の tool_calls chunk が現れた chunk 番号
    last_tool_at: Option<usize>,
}

/// ストリーム chunk 列を厳密に検証しながら 1 応答へ組み上げる。
///
/// 検証する不変条件 (監査の核):
/// - start chunk は index / id / type / function.name / arguments "" を全部持つ
/// - 引数 chunk は index と function.arguments だけを持ち、id / type を再送しない
/// - start していない index に引数が来ない / 同じ index の start が 2 回出ない
fn assemble(text: &str) -> Assembled {
    let chunks = sse_chunks(text);
    assert!(!chunks.is_empty(), "chunk が 1 個も無い: {text}");
    let mut a = Assembled::default();
    let mut started: Vec<u64> = Vec::new();
    for (n, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk {n}: {c}");
        let choices = c["choices"].as_array().expect("choices が配列でない");
        if choices.is_empty() {
            continue; // usage chunk
        }
        assert_eq!(choices.len(), 1, "chunk {n}: choices 長が 1 でない");
        let ch = &choices[0];
        assert_eq!(ch["index"], 0, "chunk {n}: choice index が 0 でない");
        let delta = &ch["delta"];
        if let Some(tcs) = delta["tool_calls"].as_array() {
            a.last_tool_at = Some(n);
            assert_eq!(tcs.len(), 1, "chunk {n}: tool_calls が 1 要素でない: {c}");
            let tc = &tcs[0];
            let index = tc["index"].as_u64().expect("tool_call に index が無い");
            if tc["function"]["name"].is_string() {
                // start chunk
                assert!(!started.contains(&index), "index {index} の start が重複: {c}");
                started.push(index);
                a.starts += 1;
                let id = tc["id"].as_str().expect("start chunk に id が無い");
                assert!(is_call_id(id), "id の形が OpenAI 互換でない: {id}");
                a.id_chunks += 1;
                assert_eq!(tc["type"], "function", "start chunk の type: {c}");
                assert_eq!(
                    tc["function"]["arguments"], "",
                    "start chunk の arguments は空文字のはず: {c}"
                );
                a.calls.insert(
                    index,
                    (id.to_string(), tc["function"]["name"].as_str().unwrap().to_string(), String::new()),
                );
                a.order.push(index);
            } else {
                // 引数 chunk
                assert!(tc.get("id").is_none(), "id が引数 chunk で再送されている: {c}");
                assert!(tc.get("type").is_none(), "type が引数 chunk で再送されている: {c}");
                assert!(
                    started.contains(&index),
                    "start していない index {index} に引数が来た: {c}"
                );
                let args = tc["function"]["arguments"]
                    .as_str()
                    .expect("引数 chunk に arguments が無い");
                a.arg_chunks.push((index, args.to_string()));
                a.calls
                    .get_mut(&index)
                    .expect("start 済み index の引数が引けない")
                    .2
                    .push_str(args);
            }
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            a.finish_chunks += 1;
            a.finish = f.to_string();
            a.finish_at = Some(n);
        }
    }
    a
}

/// 非ストリーム応答の (finish_reason, calls[(name, arguments)])。
fn non_stream_calls(v: &Value) -> (String, Vec<(String, String)>) {
    let choice = &v["choices"][0];
    let finish = choice["finish_reason"].as_str().unwrap_or_default().to_string();
    let calls = choice["message"]["tool_calls"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|c| {
                    assert_eq!(c["type"], "function", "非ストリーム tool_call の type: {c}");
                    assert!(c.get("index").is_none(), "非ストリームに index が載っている: {c}");
                    (
                        c["function"]["name"].as_str().unwrap_or_default().to_string(),
                        c["function"]["arguments"].as_str().expect("arguments が文字列でない").to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    (finish, calls)
}

/// 同じスクリプトを stream / 非 stream で流し、(非 stream calls, stream 組み上げ) を返す。
async fn run_both(script: Vec<u32>) -> (Vec<(String, String)>, Assembled) {
    let app = script_app(script.clone());
    let (status, v) = post(&app, body(false, Some(tools_json()))).await;
    assert_eq!(status, StatusCode::OK, "非ストリームが OK でない: {v}");
    let (_, ns_calls) = non_stream_calls(&v);

    let app = script_app(script);
    let (status, text) = post_sse(&app, body(true, Some(tools_json()))).await;
    assert_eq!(status, StatusCode::OK, "ストリームが OK でない: {text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "末尾が [DONE] でない");
    (ns_calls, assemble(&text))
}

/// ストリーム組み上げの (name, arguments) を index 順に。
fn stream_calls(a: &Assembled) -> Vec<(String, String)> {
    a.calls.values().map(|(_, n, args)| (n.clone(), args.clone())).collect()
}

// ---------------------------------------------------------------------------
// 1. index は 0 始まりで単調増加し、start が重複しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multi_tool_indices_are_monotonic_zero_based() {
    let script = join_blocks(vec![
        block_with("get_weather", &[("city", "Tokyo")]),
        block_with("run_tool", &[]),
        block_with("get_weather", &[("city", "Tokyo")]),
    ]);
    let (ns, st) = run_both(script).await;

    assert_eq!(st.order, vec![0, 1, 2], "start index が 0 始まりの連番でない: {:?}", st.order);
    assert_eq!(st.starts, 3, "start chunk 数: {}", st.starts);
    assert_eq!(st.calls.len(), 3, "組み上げた call 数: {:?}", st.calls);
    assert_eq!(st.finish, "tool_calls", "finish_reason: {:?}", st.finish);
    assert_eq!(ns.len(), 3, "非ストリーム calls: {ns:?}");
    assert_eq!(stream_calls(&st), ns, "stream / 非 stream の call が違う");

    // 引数 chunk の index は必ず start 済みで、出現順も単調 (後戻りしない)
    let mut prev = 0u64;
    for (i, (idx, _)) in st.arg_chunks.iter().enumerate() {
        assert!(*idx <= 2, "index 範囲外: {idx}");
        if i > 0 {
            assert!(*idx >= prev, "引数 chunk の index が後戻り: {:?}", st.arg_chunks);
        }
        prev = *idx;
    }
}

// ---------------------------------------------------------------------------
// 2. id / type は start chunk にだけ載る
// ---------------------------------------------------------------------------

#[tokio::test]
async fn id_and_type_appear_only_on_the_start_chunk() {
    let script = join_blocks(vec![
        block_with("get_weather", &[("city", "Tokyo")]),
        block_with("run_tool", &[]),
    ]);
    let (_, st) = run_both(script).await;

    // id を載せた chunk 数 = start chunk 数 = call 数
    assert_eq!(st.id_chunks, st.starts, "id を載せた chunk 数が start 数と違う");
    assert_eq!(st.starts, 2, "start 数: {}", st.starts);
    // 引数 chunk は全件 id / type を持たない (assemble 内で個別 assert 済み)
    assert!(!st.arg_chunks.is_empty(), "引数 chunk が 1 個も無い");
    // id は全 call で一意
    let mut ids: Vec<&String> = st.calls.values().map(|(id, _, _)| id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), st.calls.len(), "id が重複: {:?}", st.calls);
}

// ---------------------------------------------------------------------------
// 3. 連結した引数が妥当な JSON (複数 parameter + 非 ASCII キー)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn concatenated_arguments_are_valid_json_multiparam() {
    let script = join_blocks(vec![block_with(
        "get_weather",
        &[("city", "Tokyo"), ("天気", "Tokyo")],
    )]);
    let (ns, st) = run_both(script).await;

    assert_eq!(st.calls.len(), 1, "call 数: {:?}", st.calls);
    assert_eq!(st.order, vec![0], "index: {:?}", st.order);
    let args = &st.calls[&0].2;
    let parsed: Value =
        serde_json::from_str(args).unwrap_or_else(|e| panic!("連結 arguments が JSON でない: {e} / {args:?}"));
    assert_eq!(
        parsed,
        json!({"city": "Tokyo", "天気": "Tokyo"}),
        "引数オブジェクト: {parsed:?}"
    );
    // 非ストリームの arguments と文字列一致 (連結結果が経路で違わない)
    assert_eq!(ns.len(), 1);
    assert_eq!(ns[0].1, *args, "stream / 非 stream の arguments が違う");
    assert_eq!(st.finish, "tool_calls");
}

// ---------------------------------------------------------------------------
// 4. finish_reason は tool_calls で、finish chunk はちょうど 1 個・最後
// ---------------------------------------------------------------------------

#[tokio::test]
async fn finish_reason_is_tool_calls_after_all_tool_chunks() {
    let script = join_blocks(vec![
        block_with("get_weather", &[("city", "Tokyo")]),
        block_with("run_tool", &[]),
    ]);
    let (ns, st) = run_both(script).await;

    assert_eq!(st.finish, "tool_calls", "finish_reason: {:?}", st.finish);
    assert_eq!(ns.len(), 2, "非ストリーム calls: {ns:?}");
    assert_eq!(st.finish_chunks, 1, "finish chunk が 1 個でない");
    let finish_at = st.finish_at.expect("finish chunk が無い");
    let last_tool = st.last_tool_at.expect("tool_calls chunk が無い");
    assert!(finish_at > last_tool, "finish chunk が tool_calls chunk より前: {finish_at} <= {last_tool}");
}

// ---------------------------------------------------------------------------
// 5. block 間に本文が挟まっても tool index は連続 (text は index を消費しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn text_between_blocks_does_not_consume_tool_index() {
    let mut script = block_with("get_weather", &[("city", "Tokyo")]);
    script.extend(pieces(&["Checking."]));
    script.extend(block_with("run_tool", &[]));
    script.push(tid("eos"));
    let (ns, st) = run_both(script).await;

    assert_eq!(st.order, vec![0, 1], "text が tool index を消費した: {:?}", st.order);
    assert_eq!(st.calls.len(), 2, "call 数: {:?}", st.calls);
    assert_eq!(stream_calls(&st), ns, "stream / 非 stream の call が違う");
    assert_eq!(st.finish, "tool_calls");
}

// ---------------------------------------------------------------------------
// 6. 引数なしの call が先でも index は飛ばさず、arguments は "{}" で妥当
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_and_nonempty_calls_keep_sequential_indices() {
    let script = join_blocks(vec![
        block_with("run_tool", &[]),
        block_with("get_weather", &[("city", "Tokyo")]),
    ]);
    let (ns, st) = run_both(script).await;

    assert_eq!(st.order, vec![0, 1], "index: {:?}", st.order);
    assert_eq!(st.calls[&0].1, "run_tool");
    assert_eq!(st.calls[&0].2, "{}", "引数なしは {{}} のはず");
    let parsed: Value = serde_json::from_str(&st.calls[&1].2).expect("arguments が JSON でない");
    assert_eq!(parsed, json!({"city": "Tokyo"}));
    assert_eq!(stream_calls(&st), ns, "stream / 非 stream の call が違う");
    assert_eq!(st.finish, "tool_calls");
}

// ---------------------------------------------------------------------------
// 7. 間に壊れた block (本文へ縮退) が挟まっても index は飛ばない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_block_between_calls_does_not_leave_an_index_gap() {
    let mut script = block_with("get_weather", &[("city", "Tokyo")]);
    // 名前が空の壊れた block → 本文へ縮退する (tool call にならない)
    script.extend(pieces(&[
        "<tool_call>",
        "Ċ",
        "<function=",
        ">",
        "Ċ",
        "</function>",
        "Ċ",
        "</tool_call>",
    ]));
    script.extend(block_with("run_tool", &[]));
    script.push(tid("eos"));
    let (ns, st) = run_both(script).await;

    assert_eq!(st.order, vec![0, 1], "壊れた block が index を飛ばした: {:?}", st.order);
    assert_eq!(st.calls.len(), 2, "call 数: {:?}", st.calls);
    assert_eq!(stream_calls(&st), ns, "stream / 非 stream の call が違う");
    assert_eq!(ns.len(), 2, "非ストリーム calls: {ns:?}");
    assert_eq!(st.finish, "tool_calls");
}
