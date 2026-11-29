//! Task 3304: Anthropic `/v1/messages` の**複数 tool_use block 並列 emission** の
//! 監査テスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_sse_edge_1619.rs`: tool block の基本列と 2 block の index 連番
//! - `anthropic_sse_order_3196.rs`: フレーム順序・ping 位置・最終 stop の位置契約
//! - 本ファイル: 1 応答に複数の tool_use block が並ぶときの
//!   - `toolu_` id が **block ごとに一意**で `toolu_` + 24 hex の形を守る
//!   - `input` が常に **JSON object** (引数なし block は `{}`)
//!   - SSE の `content_block_start` / `input_json_delta` / `content_block_stop` の
//!     `index` が block ごとに一致し、0 から連番
//!   - `input_json_delta.partial_json` の連結が同期応答の `input` と一致する
//!     (= 断片の連結で妥当な JSON object になる)
//!   - id がリクエスト間で使い回されない (fresh な乱数経路)
//!
//! fixture は他の Anthropic tool テストと同一 (dummy / ScriptModel + tool
//! トークナイザ)。greedy 固定で GPU 不要・決定論的 (id だけが乱数)。

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";

fn app_from_engine(engine: Engine) -> Router {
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

/// ScriptModel (one-hot スクリプト) を積んだアプリ。1 リクエストずつ実行する。
fn script_app(script: Vec<u32>) -> Router {
    let tok = tool_tokenizer_with(&[]).unwrap();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn ids(pieces: &[&str]) -> Vec<u32> {
    pieces.iter().map(|p| tid(p)).collect()
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 128,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

/// 2 ツール定義。input_schema はどちらも `city` 必須にして、
/// 引数なし block (`input: {}`) を出してもサーバーが弾かないことを確認できる形。
fn tools_json() -> Value {
    json!([
        {
            "name": "get_weather",
            "description": "Get current weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        },
        {
            "name": "run_tool",
            "description": "Run a tool",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    ])
}

/// 1 個の tool_call block の piece 列。`value` が None なら引数なし (`input: {}`)。
fn block_pieces<'a>(name: &'a str, value: Option<&'a str>) -> Vec<&'a str> {
    let mut v = vec!["<tool_call>", "Ċ", "<function=", name, ">", "Ċ"];
    if let Some(val) = value {
        v.extend(["<parameter=", "city", ">", val, "</parameter>", "Ċ"]);
    }
    v.extend(["</function>", "</tool_call>"]);
    v
}

/// 連続する 2 block (間にテキスト無し) + EOS。
fn two_tool_script() -> Vec<u32> {
    let mut pieces = block_pieces("get_weather", Some("Tokyo"));
    pieces.extend(block_pieces("run_tool", Some("天気")));
    pieces.push("eos");
    ids(&pieces)
}

/// 連続する 3 block (3 個目は引数なし) + EOS。
fn three_tool_script() -> Vec<u32> {
    let mut pieces = block_pieces("get_weather", Some("Tokyo"));
    pieces.extend(block_pieces("run_tool", Some("天気")));
    pieces.extend(block_pieces("get_weather", None));
    pieces.push("eos");
    ids(&pieces)
}

/// 先頭テキスト + 連続 2 block + EOS。
fn text_then_two_tool_script() -> Vec<u32> {
    let mut pieces = vec!["Checking.", "Ċ"];
    pieces.extend(block_pieces("get_weather", Some("Tokyo")));
    pieces.extend(block_pieces("run_tool", Some("天気")));
    pieces.push("eos");
    ids(&pieces)
}

async fn post_raw(app: &Router, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(MESSAGES)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "同期応答が 200 でない: {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

/// 生 SSE を `(event, data)` 列に分解する。コメント行は読み飛ばし、
/// `event:` と `data:` の 1 対 1 対応と `data.type` 一致を要求する。
fn sse_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if line.starts_with(':') {
            continue;
        }
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(pending.is_none(), "event 行が連続している: {pending:?}");
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            assert!(v.is_object(), "data が object でない: {data}");
            let name = pending.take().expect("data 行に対応する event 行が無い");
            assert_eq!(
                name,
                v["type"].as_str().unwrap_or_default(),
                "event 行と data.type が不一致: {data}"
            );
            out.push((name, v));
        } else if line.trim().is_empty() {
            // フレーム区切り
        } else {
            panic!("解釈できない SSE 行: {line:?}");
        }
    }
    assert!(
        pending.is_none(),
        "event 行だけのフレームが残った: {pending:?}"
    );
    out
}

async fn stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "SSE 応答が 200 でない: {text}");
    assert!(
        !text.contains("event: error"),
        "error イベントがある: {text}"
    );
    assert!(
        text.ends_with("\n\n"),
        "SSE が空行で終わっていない: {text:?}"
    );
    sse_frames(&text)
}

/// `toolu_` + 24 桁の小文字 hex だけを許可する。
fn assert_tool_id(id: &str) {
    let hex = id
        .strip_prefix("toolu_")
        .unwrap_or_else(|| panic!("tool_use id が toolu_ で始まらない: {id}"));
    assert_eq!(hex.len(), 24, "tool_use id の hex 長が 24 でない: {id}");
    assert!(
        hex.chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
        "tool_use id に hex 以外がある: {id}"
    );
}

/// 同期応答から tool_use block を (id, name, input) で取り出す。
/// content は tool_use だけで構成される (先頭の空 text block は出ない) ことを要求する。
fn sync_tool_blocks(v: &Value) -> Vec<(String, String, Value)> {
    let content = v["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content が配列でない: {v}"));
    let mut out = Vec::new();
    for b in content {
        assert_eq!(b["type"], "tool_use", "tool のみの応答に text block: {b}");
        let id = b["id"].as_str().unwrap_or_default().to_string();
        assert_tool_id(&id);
        let name = b["name"]
            .as_str()
            .unwrap_or_else(|| panic!("tool_use.name が無い: {b}"))
            .to_string();
        assert!(
            b["input"].is_object(),
            "tool_use.input が JSON object でない: {b}"
        );
        out.push((id, name, b["input"].clone()));
    }
    out
}

/// SSE から復元した tool_use block。
#[derive(Debug)]
struct StreamToolBlock {
    index: u64,
    id: String,
    name: String,
    input_at_start: Value,
    delta_indices: Vec<u64>,
    partial_json: String,
    stop_index: Option<u64>,
}

/// SSE フレーム列から tool_use block を開いた順に復元し、
/// start / delta / stop の index 一致と block の同時 open が 1 個までである
/// ことを検証する。
fn stream_tool_blocks(frames: &[(String, Value)]) -> Vec<StreamToolBlock> {
    let mut blocks: Vec<StreamToolBlock> = Vec::new();
    let mut open: Option<usize> = None;
    for (ty, ev) in frames {
        match ty.as_str() {
            "content_block_start" => {
                assert!(open.is_none(), "block が open のまま start が来た: {ev}");
                if ev["content_block"]["type"] != "tool_use" {
                    continue;
                }
                let index = ev["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("start.index が数値でない: {ev}"));
                let id = ev["content_block"]["id"]
                    .as_str()
                    .unwrap_or_else(|| panic!("tool_use.id が無い: {ev}"))
                    .to_string();
                assert_tool_id(&id);
                let name = ev["content_block"]["name"]
                    .as_str()
                    .unwrap_or_else(|| panic!("tool_use.name が無い: {ev}"))
                    .to_string();
                let input_at_start = ev["content_block"]["input"].clone();
                blocks.push(StreamToolBlock {
                    index,
                    id,
                    name,
                    input_at_start,
                    delta_indices: Vec::new(),
                    partial_json: String::new(),
                    stop_index: None,
                });
                open = Some(blocks.len() - 1);
            }
            "content_block_delta" => {
                let idx = ev["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("delta.index が数値でない: {ev}"));
                if let Some(bi) = open {
                    assert_eq!(
                        idx, blocks[bi].index,
                        "open 中の block と違う index の delta: {ev}"
                    );
                    assert_eq!(
                        ev["delta"]["type"], "input_json_delta",
                        "tool_use block の delta 種別が input_json_delta でない: {ev}"
                    );
                    blocks[bi].delta_indices.push(idx);
                    blocks[bi]
                        .partial_json
                        .push_str(ev["delta"]["partial_json"].as_str().unwrap_or_default());
                }
            }
            "content_block_stop" => {
                let idx = ev["index"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("stop.index が数値でない: {ev}"));
                if let Some(bi) = open {
                    assert_eq!(
                        idx, blocks[bi].index,
                        "open 中の block と違う index の stop: {ev}"
                    );
                    blocks[bi].stop_index = Some(idx);
                    open = None;
                }
            }
            _ => {}
        }
    }
    assert!(open.is_none(), "stop されていない tool_use block が残った");
    blocks
}

/// partial_json の連結を JSON object として復元する。
fn reassembled_input(b: &StreamToolBlock) -> Value {
    assert!(
        !b.delta_indices.is_empty(),
        "input_json_delta が 1 個も無い: {b:?}"
    );
    let v: Value = serde_json::from_str(&b.partial_json).unwrap_or_else(|e| {
        panic!(
            "partial_json の連結が JSON でない ({e}): {:?}",
            b.partial_json
        )
    });
    assert!(
        v.is_object(),
        "partial_json の連結が JSON object でない: {v}"
    );
    v
}

/// ping を除いた本体列の骨格 (先頭 message_start / 末尾 message_stop) を検証する。
fn body_frames(frames: &[(String, Value)]) -> Vec<(String, Value)> {
    let body: Vec<(String, Value)> = frames
        .iter()
        .filter(|(t, _)| t != "ping")
        .cloned()
        .collect();
    assert_eq!(
        body.first().map(|(t, _)| t.as_str()),
        Some("message_start"),
        "先頭が message_start でない"
    );
    assert_eq!(
        body.last().map(|(t, _)| t.as_str()),
        Some("message_stop"),
        "末尾が message_stop でない"
    );
    body
}

// ---------------------------------------------------------------------------
// A. 同期応答: 複数 tool_use block の id 一意性と input の形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn nonstream_two_tool_blocks_have_distinct_ids_and_object_inputs() {
    let mut body = base_body();
    body["tools"] = tools_json();

    let ns = nonstream(&script_app(two_tool_script()), body).await;
    assert_eq!(ns["type"], "message");
    assert_eq!(ns["role"], "assistant");
    assert_eq!(ns["stop_reason"], "tool_use");
    assert_eq!(ns["stop_sequence"], Value::Null);

    let blocks = sync_tool_blocks(&ns);
    assert_eq!(blocks.len(), 2, "tool_use block 数: {blocks:?}");
    assert_eq!(blocks[0].1, "get_weather");
    assert_eq!(blocks[1].1, "run_tool");
    assert_eq!(blocks[0].2, json!({"city": "Tokyo"}));
    assert_eq!(blocks[1].2, json!({"city": "天気"}));

    // id は block ごとに異なり、どちらも toolu_ + 24 hex。
    assert_ne!(blocks[0].0, blocks[1].0, "2 block の id が同じ: {blocks:?}");
    assert_eq!(
        blocks
            .iter()
            .map(|b| b.0.clone())
            .collect::<HashSet<_>>()
            .len(),
        2,
        "id が一意でない: {blocks:?}"
    );
}

#[tokio::test]
async fn nonstream_three_tool_blocks_include_empty_object_input() {
    let mut body = base_body();
    body["tools"] = tools_json();

    let ns = nonstream(&script_app(three_tool_script()), body).await;
    assert_eq!(ns["stop_reason"], "tool_use");

    let blocks = sync_tool_blocks(&ns);
    assert_eq!(blocks.len(), 3, "tool_use block 数: {blocks:?}");
    assert_eq!(
        blocks.iter().map(|b| b.1.as_str()).collect::<Vec<_>>(),
        ["get_weather", "run_tool", "get_weather"],
        "block の並び順"
    );
    assert_eq!(blocks[0].2, json!({"city": "Tokyo"}));
    assert_eq!(blocks[1].2, json!({"city": "天気"}));
    // 引数なし block は `null` でも省略でもなく空 object。
    assert_eq!(blocks[2].2, json!({}));
    assert!(
        blocks[2].2.as_object().map(|o| o.is_empty()) == Some(true),
        "引数なし block の input が空 object でない: {}",
        blocks[2].2
    );

    let unique: HashSet<&String> = blocks.iter().map(|b| &b.0).collect();
    assert_eq!(unique.len(), 3, "3 block の id が一意でない: {blocks:?}");
}

// ---------------------------------------------------------------------------
// B. SSE: index 対応・partial_json の連結・同期との一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_two_tool_blocks_match_indices_ids_and_sync_inputs() {
    let mut body = base_body();
    body["tools"] = tools_json();

    let ns = nonstream(&script_app(two_tool_script()), body.clone()).await;
    let sync = sync_tool_blocks(&ns);

    let frames = stream(&script_app(two_tool_script()), body).await;
    let body_ev = body_frames(&frames);

    // 先頭の空 text block 0 は最初の tool block の前に閉じられる。
    assert_eq!(body_ev[1].0, "content_block_start");
    assert_eq!(body_ev[1].1["content_block"]["type"], "text");
    assert_eq!(body_ev[1].1["content_block"]["text"], "");
    assert_eq!(body_ev[2].0, "content_block_stop");
    assert_eq!(body_ev[2].1["index"], 0);

    let blocks = stream_tool_blocks(&body_ev);
    assert_eq!(blocks.len(), 2, "SSE の tool_use block 数: {blocks:?}");

    // index は 0 の text block の続きから連番。
    assert_eq!(
        blocks.iter().map(|b| b.index).collect::<Vec<_>>(),
        vec![1, 2],
        "tool_use block の index が連番でない: {blocks:?}"
    );
    for b in &blocks {
        assert_eq!(
            b.stop_index,
            Some(b.index),
            "start/stop の index が一致しない: {b:?}"
        );
        assert!(
            b.delta_indices.iter().all(|i| *i == b.index),
            "delta の index が start と一致しない: {b:?}"
        );
        // content_block_start 時点の input は空 object (Anthropic の規約)。
        assert_eq!(
            b.input_at_start,
            json!({}),
            "start 時点の input が空 object でない: {b:?}"
        );
    }

    // 同期応答と name / input / 並び順が一致する。
    for (s, st) in sync.iter().zip(blocks.iter()) {
        assert_eq!(s.1, st.name, "name が同期と違う");
        assert_eq!(
            s.2,
            reassembled_input(st),
            "partial_json の連結が同期 input と違う (block {})",
            st.index
        );
    }

    // id は SSE 内でも一意で、同期応答の id とも重複しない (fresh)。
    let mut seen: HashSet<String> = HashSet::new();
    for b in &blocks {
        assert!(seen.insert(b.id.clone()), "SSE 内で id が重複: {b:?}");
    }
    for s in &sync {
        assert!(
            seen.insert(s.0.clone()),
            "同期と SSE で id が重複した (使い回し): {s:?}"
        );
    }

    // 最終 stop_reason は tool_use、stop_sequence は null。
    let delta = body_ev
        .iter()
        .find(|(t, _)| t == "message_delta")
        .map(|(_, e)| e.clone())
        .expect("message_delta が無い");
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["delta"]["stop_sequence"], Value::Null);
}

#[tokio::test]
async fn stream_three_tool_blocks_indices_are_contiguous_and_inputs_valid() {
    let mut body = base_body();
    body["tools"] = tools_json();

    let frames = stream(&script_app(three_tool_script()), body).await;
    let body_ev = body_frames(&frames);
    let blocks = stream_tool_blocks(&body_ev);

    assert_eq!(blocks.len(), 3, "tool_use block 数: {blocks:?}");
    assert_eq!(
        blocks.iter().map(|b| b.index).collect::<Vec<_>>(),
        vec![1, 2, 3],
        "3 block の index が連番でない: {blocks:?}"
    );
    for b in &blocks {
        assert_eq!(b.stop_index, Some(b.index));
        assert!(b.delta_indices.iter().all(|i| *i == b.index));
    }

    let inputs: Vec<Value> = blocks.iter().map(reassembled_input).collect();
    assert_eq!(inputs[0], json!({"city": "Tokyo"}));
    assert_eq!(inputs[1], json!({"city": "天気"}));
    assert_eq!(
        inputs[2],
        json!({}),
        "引数なし block の連結が空 object でない"
    );

    let unique: HashSet<&String> = blocks.iter().map(|b| &b.id).collect();
    assert_eq!(unique.len(), 3, "3 block の id が一意でない: {blocks:?}");
}

// ---------------------------------------------------------------------------
// C. 先頭テキスト + 連続 2 tool block: text と tool の index が混ざらない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stream_text_then_two_tool_blocks_keep_distinct_indices() {
    let mut body = base_body();
    body["tools"] = tools_json();

    let frames = stream(&script_app(text_then_two_tool_script()), body).await;
    let body_ev = body_frames(&frames);
    let blocks = stream_tool_blocks(&body_ev);

    // text block 0 に本文が流れ、tool block は 1, 2。
    let text_deltas: Vec<u64> = body_ev
        .iter()
        .filter(|(t, e)| t == "content_block_delta" && e["delta"]["type"] == "text_delta")
        .map(|(_, e)| e["index"].as_u64().unwrap())
        .collect();
    assert!(!text_deltas.is_empty(), "text_delta が無い");
    assert!(
        text_deltas.iter().all(|i| *i == 0),
        "text_delta が text block 以外の index を指した: {text_deltas:?}"
    );
    assert_eq!(
        blocks.iter().map(|b| b.index).collect::<Vec<_>>(),
        vec![1, 2],
        "text 後の tool block index: {blocks:?}"
    );

    // text の直後に tool block が続き、間に別の text block を挟まない。
    let starts: Vec<(u64, String)> = body_ev
        .iter()
        .filter(|(t, _)| t == "content_block_start")
        .map(|(_, e)| {
            (
                e["index"].as_u64().unwrap(),
                e["content_block"]["type"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(
        starts,
        vec![
            (0u64, "text".to_string()),
            (1u64, "tool_use".to_string()),
            (2u64, "tool_use".to_string()),
        ],
        "block の開く順: {starts:?}"
    );

    // 各 tool block の input は妥当な JSON object。
    assert_eq!(reassembled_input(&blocks[0]), json!({"city": "Tokyo"}));
    assert_eq!(reassembled_input(&blocks[1]), json!({"city": "天気"}));
}

// ---------------------------------------------------------------------------
// D. id はリクエスト間で使い回されない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_ids_are_fresh_across_requests() {
    let mut body = base_body();
    body["tools"] = tools_json();

    let mut all: HashSet<String> = HashSet::new();
    let mut total = 0usize;

    // 同期 2 回
    for _ in 0..2 {
        let ns = nonstream(&script_app(two_tool_script()), body.clone()).await;
        for (id, _, _) in sync_tool_blocks(&ns) {
            total += 1;
            assert!(all.insert(id.clone()), "同期リクエスト間で id が重複: {id}");
        }
    }
    // SSE 2 回
    for _ in 0..2 {
        let frames = stream(&script_app(two_tool_script()), body.clone()).await;
        for b in stream_tool_blocks(&body_frames(&frames)) {
            total += 1;
            assert!(
                all.insert(b.id.clone()),
                "SSE リクエスト間で id が重複: {}",
                b.id
            );
        }
    }

    assert_eq!(total, 8, "観測した tool_use block 数: {total}");
    assert_eq!(all.len(), total, "id がリクエスト間で使い回されている");
}
