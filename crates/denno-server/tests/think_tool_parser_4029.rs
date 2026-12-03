//! Task 4029: think タグ / tool_call ブロックの境界不変量を固定する。
//!
//! モデル出力は ` think...</think>` の reasoning ブロックと
//! `<tool_call>...</tool_call>` のブロックを含みうる。本ツリーで
//! **構文として解釈されるのは `<tool_call>` のみ** (`extract_tool_calls` と
//! `StreamAssembler`) で、think タグは加工されずテキストとして保存される。
//! したがって本ファイルは次の 2 種類の不変量を固定する:
//!
//! 1. think タグはテキストとして **1 文字も欠落・重複せず**、任意のチャンク
//!    分割 (1 バイトずつ / マルチバイト途中 / 任意境界) で非ストリーミングと
//!    ストリーミングが一致すること。空・未閉・孤立 close・入れ子・CJK を含む。
//! 2. `<tool_call>` ブロックは分割到着でも 1 回だけ tool_use 化され、
//!    `input_json_delta` が常に妥当な JSON であること。不正/切詰め JSON、
//!    未閉タグ、入れ子タグは panic せずテキストとして残ること。
//!
//! fixture は既存の `stream_asm_edge_1004.rs` と同じ (ScriptModel +
//! ByteLevel トークナイザ)。GPU・ネットワーク・sleep・乱数なしで決定的。
//! engine の数値経路と既定値には触れない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const EOS_ID: u32 = 12;
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

// ---------------------------------------------------------------------------
// バイトレベル語彙 (任意のバイト境界で分割できるトークナイザ)
// ---------------------------------------------------------------------------

/// GPT-2 byte-level 写像: 1 バイト -> トークン文字列を構成する 1 文字。
fn bl_char(b: u8) -> char {
    match b {
        0..=32 => char::from_u32(256 + b as u32).unwrap(),
        127..=160 => char::from_u32(289 + (b as u32 - 127)).unwrap(),
        173 => char::from_u32(323).unwrap(),
        _ => char::from_u32(b as u32).unwrap(),
    }
}

/// 生バイト列 -> トークン文字列 (語彙キー)。
fn piece(bs: &[u8]) -> String {
    bs.iter().map(|&b| bl_char(b)).collect()
}

/// 語彙 (トークン文字列, id) と script (id 列) を組み立てる。
fn build_vocab(pieces: &[Vec<u8>]) -> (Vec<(String, u32)>, Vec<u32>) {
    let mut vocab: Vec<(String, u32)> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut next = 0u32;
    for p in pieces {
        let key = piece(p);
        let id = match vocab.iter().find(|(t, _)| *t == key) {
            Some((_, id)) => *id,
            None => {
                if next == EOS_ID {
                    next += 1;
                }
                vocab.push((key, next));
                next += 1;
                next - 1
            }
        };
        ids.push(id);
    }
    vocab.push(("eos".to_string(), EOS_ID));
    (vocab, ids)
}

/// テスト用トークナイザ (`decoder: ByteLevel`)。
fn tokenizer(vocab: &[(String, u32)]) -> DennoTokenizer {
    let mut map = serde_json::Map::new();
    let mut max_id = 0;
    for (t, id) in vocab {
        map.insert(t.clone(), json!(id));
        max_id = max_id.max(*id);
    }
    if !map.contains_key("[UNK]") {
        map.insert("[UNK]".to_string(), json!(max_id + 1));
    }
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {"type": "WordLevel", "vocab": map, "unk_token": "[UNK]"}
    })
    .to_string();
    DennoTokenizer::from_json_str(&tok_json, None).unwrap()
}

/// `ScriptModel` を包み、コンテキスト長だけ 512 に広げたモデル。
struct BigContextScript(ScriptModel);

impl Model for BigContextScript {
    fn context(&self) -> usize {
        512
    }

    fn eos_ids(&self) -> &[u32] {
        self.0.eos_ids()
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.0.forward(tokens, cache)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 512)
    }
}

fn app(script: Vec<u32>, vocab: &[(String, u32)]) -> Router {
    let mut inner = ScriptModel::new(script, 0);
    inner.vocab = vocab
        .iter()
        .map(|(_, id)| *id as usize + 1)
        .max()
        .unwrap_or(16);
    let model = BigContextScript(inner);
    let tok = tokenizer(vocab);
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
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

// ---------------------------------------------------------------------------
// HTTP / SSE ヘルパ
// ---------------------------------------------------------------------------

async fn post_stream(app: &Router, body: Value) -> String {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "stream リクエストが失敗");
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(ct.starts_with("text/event-stream"), "content-type = {ct}");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).expect("SSE 本文が UTF-8 でない")
}

async fn post_message(app: &Router, body: Value) -> Value {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "非ストリームが失敗");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).expect("応答が JSON でない")
}

/// 生成要求。tools を宣言する (= 非ストリームも extract_tool_calls を通る)。
fn request_body(max_tokens: usize, stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [
            {"name": "get_weather", "description": "Get current weather",
             "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
            {"name": "run_tool", "description": "Run a tool",
             "input_schema": {"type": "object", "properties": {}}},
            {"name": "f_tool", "description": "Fuzz tool",
             "input_schema": {"type": "object", "properties": {}}}
        ],
    })
}

fn sse_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| serde_json::from_str::<Value>(d).expect("SSE data 行が JSON でない"))
        .collect()
}

fn text_deltas(events: &[Value]) -> String {
    let mut out = String::new();
    for ev in events {
        if ev["type"] == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(
                ev["delta"]["text"]
                    .as_str()
                    .expect("text_delta に text が無い"),
            );
        }
    }
    out
}

/// tool_use block を出現順に (name, input) で返す。
fn tool_uses(events: &[Value]) -> Vec<(String, Value)> {
    let mut current: Option<String> = None;
    let mut out = Vec::new();
    for ev in events {
        match ev["type"].as_str().unwrap_or_default() {
            "content_block_start" => {
                current = if ev["content_block"]["type"] == "tool_use" {
                    Some(ev["content_block"]["name"].as_str().unwrap().to_string())
                } else {
                    None
                };
            }
            "content_block_delta" if ev["delta"]["type"] == "input_json_delta" => {
                let parsed: Value =
                    serde_json::from_str(ev["delta"]["partial_json"].as_str().unwrap())
                        .expect("partial_json が JSON でない");
                out.push((
                    current.clone().expect("tool_use 外の input_json_delta"),
                    parsed,
                ));
            }
            "content_block_stop" => current = None,
            _ => {}
        }
    }
    out
}

fn stop_reason(events: &[Value]) -> String {
    events
        .iter()
        .find(|e| e["type"] == "message_delta")
        .expect("message_delta が無い")["delta"]["stop_reason"]
        .as_str()
        .expect("stop_reason が文字列でない")
        .to_string()
}

/// 全ケース共通のイベント列不変量。
fn assert_invariants(events: &[Value], body: &str) {
    assert_eq!(events.first().unwrap()["type"], "message_start");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    let count = |ty: &str| events.iter().filter(|e| e["type"] == ty).count();
    assert_eq!(count("message_start"), 1);
    assert_eq!(count("message_stop"), 1);
    assert_eq!(count("message_delta"), 1);

    let mut open: Vec<u64> = Vec::new();
    let mut starts: Vec<u64> = Vec::new();
    let mut tool_blocks = 0usize;
    for ev in events {
        match ev["type"].as_str().unwrap() {
            "content_block_start" => {
                let idx = ev["index"].as_u64().expect("start に index が無い");
                starts.push(idx);
                open.push(idx);
                if ev["content_block"]["type"] == "tool_use" {
                    tool_blocks += 1;
                    assert!(ev["content_block"]["id"]
                        .as_str()
                        .unwrap()
                        .starts_with("toolu_"));
                }
            }
            "content_block_delta" => {
                let idx = ev["index"].as_u64().unwrap();
                assert!(open.contains(&idx), "closed block {idx} への delta: {ev}");
                if ev["delta"]["type"] == "input_json_delta" {
                    assert!(serde_json::from_str::<Value>(
                        ev["delta"]["partial_json"].as_str().unwrap()
                    )
                    .is_ok());
                }
            }
            "content_block_stop" => {
                let idx = ev["index"].as_u64().unwrap();
                let pos = open
                    .iter()
                    .position(|&i| i == idx)
                    .unwrap_or_else(|| panic!("未 open の block {idx} を stop: {ev}"));
                open.remove(pos);
            }
            _ => {}
        }
    }
    assert!(open.is_empty(), "stop されていない block: {open:?}");
    let mut sorted = starts.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted, starts, "start index が昇順でない: {starts:?}");
    assert_eq!(starts.first().copied(), Some(0), "先頭 block は index 0");
    if tool_blocks > 0 {
        assert_eq!(stop_reason(events), "tool_use");
    } else {
        assert_ne!(stop_reason(events), "tool_use");
    }
    assert!(!body.contains('\u{FFFD}'), "SSE 本文に U+FFFD が混入");
}

// ---------------------------------------------------------------------------
// script / 分割ヘルパ
// ---------------------------------------------------------------------------

fn app_of(pieces: &[Vec<u8>]) -> Router {
    let (vocab, mut script) = build_vocab(pieces);
    script.push(EOS_ID);
    app(script, &vocab)
}

fn chars_of(s: &str) -> Vec<Vec<u8>> {
    s.chars().map(|c| c.to_string().into_bytes()).collect()
}

fn bytes_of(s: &str) -> Vec<Vec<u8>> {
    s.as_bytes().iter().map(|b| vec![*b]).collect()
}

/// 任意のバイト長で切る (文字境界に丸める)。`n = 1` は 1 バイトずつ。
fn chunks_of(s: &str, n: usize) -> Vec<Vec<u8>> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let mut end = (pos + n).min(bytes.len());
        while end < bytes.len() && !s.is_char_boundary(end) {
            end += 1;
        }
        out.push(bytes[pos..end].to_vec());
        pos = end;
    }
    out
}

/// ストリーミング経路: (連結テキスト, tool calls)。
async fn stream_run(pieces: &[Vec<u8>], max_tokens: usize) -> (String, Vec<(String, Value)>) {
    let app = app_of(pieces);
    let body = post_stream(&app, request_body(max_tokens, true)).await;
    let events = sse_events(&body);
    assert_invariants(&events, &body);
    (text_deltas(&events), tool_uses(&events))
}

/// 非ストリーミング経路: (テキスト, tool calls)。
///
/// ストリーミングと同一のトークン列 (同一 script) を使い、プロトコル経路だけを
/// 変えて比較する。
async fn batch_run(pieces: &[Vec<u8>], max_tokens: usize) -> (String, Vec<(String, Value)>) {
    let app = app_of(pieces);
    let resp = post_message(&app, request_body(max_tokens, false)).await;
    let content = resp["content"].as_array().expect("content が配列でない");
    let mut text = String::new();
    let mut calls = Vec::new();
    for block in content {
        match block["type"].as_str().unwrap_or_default() {
            "text" => text.push_str(block["text"].as_str().unwrap_or_default()),
            "tool_use" => calls.push((
                block["name"].as_str().unwrap().to_string(),
                block["input"].clone(),
            )),
            other => panic!("未知の content block: {other}"),
        }
    }
    (text, calls)
}

/// ストリーミングと非ストリーミングのパリティ (テキスト・呼び出し列・JSON フレーム)。
async fn assert_parity(full: &str, pieces: &[Vec<u8>], max_tokens: usize) {
    let (stream_text, stream_calls) = stream_run(pieces, max_tokens).await;
    let (batch_text, batch_calls) = batch_run(pieces, max_tokens).await;
    assert_eq!(stream_text, batch_text, "テキストが不一致: {full:?}");
    assert_eq!(stream_calls, batch_calls, "tool call が不一致: {full:?}");
    // 非ストリーミングの抽出器 (同一実装) とも一致する
    let (expect_text, expect_calls) = denno_server::extract_tool_calls(full);
    assert_eq!(
        batch_text, expect_text,
        "extract のテキストと不一致: {full:?}"
    );
    assert_eq!(batch_calls.len(), expect_calls.len(), "{full:?}");
    for (i, c) in expect_calls.iter().enumerate() {
        assert_eq!(batch_calls[i].0, c.name, "{full:?}");
        assert_eq!(batch_calls[i].1, c.input, "{full:?}");
    }
}

// ---------------------------------------------------------------------------
// 1. think タグ (テキストとして 1 文字も失わない)
// ---------------------------------------------------------------------------

/// `<think>...</think>` を 1 バイトずつ・マルチバイト途中・任意境界で分割しても
/// タグと中身がそのまま再構成される。
#[tokio::test]
async fn think_block_survives_one_byte_and_chunk_splits() {
    let full = "前置き<think>\n思考: 日本語テキスト\n</think>回答です。";
    for pieces in [bytes_of(full), chunks_of(full, 3), chars_of(full)] {
        let (text, calls) = stream_run(&pieces, 256).await;
        assert!(calls.is_empty());
        assert_eq!(text, full);
    }
    assert_parity(full, &bytes_of(full), 256).await;
    assert_parity(full, &chunks_of(full, 2), 256).await;
}

/// 空の think ブロック (open と close が隣接) でも欠落しない。
#[tokio::test]
async fn empty_think_block_is_preserved() {
    let full = "A<think></think>B";
    for pieces in [bytes_of(full), chars_of(full)] {
        let (text, calls) = stream_run(&pieces, 64).await;
        assert!(calls.is_empty());
        assert_eq!(text, full);
    }
    assert_parity(full, &bytes_of(full), 64).await;
}

/// 未閉の `<think>` が EOF (max_tokens) に達してもテキストとして最後まで出る。
#[tokio::test]
async fn unclosed_think_at_eof_is_flushed() {
    let full = "A<think>途中で終わる思考";
    let pieces = bytes_of(full);
    let n = pieces.len();
    let (text, calls) = stream_run(&pieces, n).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(full, &pieces, n).await;
}

/// 開きタグの無い孤立した `</think>` はそのまま本文として残る。
#[tokio::test]
async fn literal_close_tag_without_open_is_text() {
    let full = "A</think>B";
    let (text, calls) = stream_run(&bytes_of(full), 64).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(full, &chars_of(full), 64).await;
}

/// 入れ子の think タグも加工されず全て残る。
#[tokio::test]
async fn nested_think_tags_are_text() {
    let full = "A<think>外<think>内</think>外2</think>B";
    let (text, calls) = stream_run(&bytes_of(full), 96).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(full, &chunks_of(full, 5), 96).await;
}

/// CJK / 絵文字 / 結合文字を含む think と回答のパリティ。
#[tokio::test]
async fn cjk_unicode_inside_think_and_answer() {
    let full = "开始<think>思考：日本語のテキストと絵文字🙂</think>回答：終わり";
    for pieces in [bytes_of(full), chunks_of(full, 4)] {
        let (text, calls) = stream_run(&pieces, 256).await;
        assert!(calls.is_empty());
        assert_eq!(text, full);
        assert_eq!(text.chars().count(), full.chars().count());
    }
    assert_parity(full, &bytes_of(full), 256).await;
}

// ---------------------------------------------------------------------------
// 2. `<tool_call>` ブロックの境界
// ---------------------------------------------------------------------------

fn block(name: &str, key: &str, value: &str) -> String {
    format!(
        "{OPEN}\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n{CLOSE}"
    )
}

/// 妥当な JSON tool call を 1 文字ずつ流しても 1 回だけ tool_use になり、
/// input_json_delta が妥当な JSON、前後の本文は欠落しない。
#[tokio::test]
async fn valid_json_tool_call_char_by_char() {
    let block = format!(
        "{OPEN}{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"東京\"}}}}{CLOSE}"
    );
    let full = format!("呼び出し前\n{block}\n呼び出し後");
    let (text, calls) = stream_run(&chars_of(&full), 256).await;
    assert_eq!(text, "呼び出し前\n\n呼び出し後");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, json!({"city": "東京"}));
    assert_parity(&full, &bytes_of(&full), 256).await;
}

/// 連続する 2 つの tool call が順序どおり 2 回の tool_use になる。
#[tokio::test]
async fn multiple_sequential_tool_calls() {
    let full = format!(
        "A\n{}\nB\n{}\nC",
        block("get_weather", "city", "京都"),
        block("run_tool", "k", "v")
    );
    let (text, calls) = stream_run(&chars_of(&full), 512).await;
    assert_eq!(text, "A\n\nB\n\nC");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, json!({"city": "京都"}));
    assert_eq!(calls[1].0, "run_tool");
    assert_eq!(calls[1].1, json!({"k": "v"}));
    assert_parity(&full, &bytes_of(&full), 512).await;
}

/// tool_call タグ内の不正 JSON は panic せず、ブロック全体がテキストとして残る。
#[tokio::test]
async fn malformed_json_inside_tool_call_becomes_text() {
    let full = format!("A{OPEN}{{\"name\": \"x\", \"arguments\": {{\"k\": }}}}{CLOSE}B");
    let (text, calls) = stream_run(&chars_of(&full), 256).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(&full, &bytes_of(&full), 256).await;
}

/// 切詰め JSON (閉じ括弧が来る前に CLOSE) もテキストとして残る。
#[tokio::test]
async fn truncated_json_inside_tool_call_becomes_text() {
    let full =
        format!("A{OPEN}{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"東{CLOSE}B");
    let (text, calls) = stream_run(&bytes_of(&full), 256).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(&full, &bytes_of(&full), 256).await;
}

/// CLOSE の無い `<tool_call>` が EOF に達しても panic せずテキストで flush。
#[tokio::test]
async fn unclosed_tool_call_at_eof_is_text() {
    let full = format!("A{OPEN}\n<function=f_tool>\n<parameter=k>\nv");
    let pieces = bytes_of(&full);
    let n = pieces.len();
    let (text, calls) = stream_run(&pieces, n).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(&full, &pieces, n).await;
}

/// 入れ子の `<tool_call>` は外側ブロックのパースが失敗し、テキストとして残る。
#[tokio::test]
async fn nested_tool_call_tags_become_text() {
    let full = format!("A{OPEN}x{OPEN}y{CLOSE}z{CLOSE}B");
    let (text, calls) = stream_run(&chars_of(&full), 256).await;
    assert!(calls.is_empty());
    assert_eq!(text, full);
    assert_parity(&full, &bytes_of(&full), 256).await;
}

/// OPEN/CLOSE を全バイト境界で 2 分割しても、マーカー片が text に漏れず
/// 1 回だけ tool_use になる。
#[tokio::test]
async fn markers_split_at_every_boundary() {
    let full = format!("x{}y", block("f_tool", "k", "v"));
    let bytes = full.as_bytes();
    let (expect_text, expect_calls) = denno_server::extract_tool_calls(&full);
    assert_eq!(expect_calls.len(), 1);
    for split in 1..bytes.len() {
        let pieces = vec![bytes[..split].to_vec(), bytes[split..].to_vec()];
        let (text, calls) = stream_run(&pieces, 128).await;
        assert_eq!(text, expect_text, "split = {split}");
        assert_eq!(calls.len(), 1, "split = {split}");
        assert_eq!(calls[0].0, "f_tool", "split = {split}");
        assert_eq!(calls[0].1, json!({"k": "v"}), "split = {split}");
    }
}

/// think / tool タグを混ぜた決定的な擬似ランダム入力を、擬似ランダム分割で
/// 流しても panic せず、非ストリーミング (抽出器) とテキスト・呼び出し列が
/// 完全一致すること (ゼロ欠落・ゼロ重複)。
#[tokio::test]
async fn fuzz_think_tool_chunkings_match_batch() {
    let alphabet: Vec<&[u8]> = vec![
        b"a",
        b"b",
        b" ",
        b"\n",
        b"<",
        b">",
        b"think>",
        b"</think>",
        OPEN.as_bytes(),
        CLOSE.as_bytes(),
        b"<function=",
        b"</function>",
        b"<parameter=",
        b"</parameter>",
        b"f_tool",
        b"k",
        b"v",
        "天".as_bytes(),
        "日本語".as_bytes(),
    ];

    // 決定的 LCG (外部 crate に依存しない)
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };

    for case in 0..60 {
        let len = 5 + next() % 16;
        let pieces: Vec<Vec<u8>> = (0..len)
            .map(|_| alphabet[next() % alphabet.len()].to_vec())
            .collect();
        let full = String::from_utf8(pieces.iter().flatten().copied().collect())
            .expect("fuzz 入力が不正な UTF-8");
        // eos に届かせない (EOF 経路も混ぜる)
        let max_tokens = pieces.len();
        let (stream_text, stream_calls) = stream_run(&pieces, max_tokens).await;
        let (batch_text, batch_calls) = batch_run(&pieces, max_tokens).await;
        assert_eq!(stream_text, batch_text, "case = {case}, full = {full:?}");
        assert_eq!(stream_calls, batch_calls, "case = {case}, full = {full:?}");
    }
}

// ---------------------------------------------------------------------------
// 3. 抽出器 (バッチ経路) の直接不変量
// ---------------------------------------------------------------------------

/// think タグは抽出器を通してもバイト単位で不変。
#[test]
fn extract_preserves_think_tags_verbatim() {
    for full in [
        "<think></think>",
        "<think>a</think>b",
        "a<think>b",
        "a</think>b",
        "<think><think>x</think></think>",
        "<think>日本語🙂</think>回答",
    ] {
        let (text, calls) = denno_server::extract_tool_calls(full);
        assert!(calls.is_empty(), "{full:?}");
        assert_eq!(text, full, "{full:?}");
    }
}

/// think ブロック内の `<tool_call>` は現在の契約どおり tool call として抽出される
/// (think はテキスト層で解釈しない)。この挙動を回帰として固定する。
#[test]
fn tool_call_inside_think_is_extracted_per_current_contract() {
    let inner = format!("{OPEN}{{\"name\": \"f_tool\", \"arguments\": {{}}}}{CLOSE}");
    let full = format!("<think>{inner}</think>");
    let (text, calls) = denno_server::extract_tool_calls(&full);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "f_tool");
    assert_eq!(text, "<think></think>");
}
