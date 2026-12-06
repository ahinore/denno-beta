//! task 4699: CPU 監査 — ストリーミングの delta 送出 / マルチバイト UTF-8 の
//! 分断 / stop-sequence holdback の解放 / 終端イベントのパリティ。
//!
//! 対象実装:
//! - `crates/denno-engine/src/engine.rs`: `emit_delta_and_check_stop` /
//!   `flush_stream` / `find_stream_stop` / `client_stop_prefix_holdback`
//! - `crates/denno-server/src/{lib,openai,ollama}.rs` と `scheduler.rs` /
//!   `stream_asm.rs`: SSE / NDJSON の終端イベント
//!
//! 固定する契約:
//! 1. マルチバイト文字 (2/3/4 バイト) が 2〜4 個の連続トークンに分断されても、
//!    SSE/NDJSON の連結本文は非ストリーミング本文と **バイト一致** し、
//!    余計な U+FFFD も欠落バイトも出ない。
//! 2. 停止語がトークン境界をまたぐ / 停止語が別の停止語の接頭辞 /
//!    トークン 1 個目で停止 (送出 0 文字) / `max_tokens`・EOS 時点で
//!    「停止語の真の接頭辞」が holdback 中、のいずれでも
//!    (a) 停止位置より手前の本文は欠落せず、
//!    (b) 終端イベントの前に holdback 分が必ず解放される。
//! 3. 空生成 (`max_tokens == 0` / 即 EOS) でも終端は well-formed:
//!    OpenAI `data: [DONE]`、Anthropic `message_stop`、Ollama `done: true`。
//!    `finish_reason` / `stop_reason` / `done_reason` は実際の打ち切り理由と一致。
//!
//! CPU-only・外部モデル不要・決定論的 (greedy)。`src/` は変更しない。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";
const OLLAMA_GENERATE: &str = "/api/generate";
/// 未完成バイト列の置換文字。本文・SSE・NDJSON のどこにも出てはいけない。
const REPLACEMENT: char = '\u{FFFD}';

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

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

async fn post_raw(app: &Router, uri: &str, body: &Value) -> (StatusCode, String) {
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

fn assert_no_replacement(s: &str) {
    assert!(!s.contains(REPLACEMENT), "U+FFFD が混入した: {s:?}");
}

// ---------- OpenAI /v1/chat/completions ----------

fn oa_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 32,
        "temperature": 0.0,
    })
}

async fn oa_nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, CHAT, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

/// SSE の data 行を JSON にした列と、`[DONE]` の有無を返す。
fn oa_frames(text: &str) -> (Vec<Value>, bool) {
    let mut frames = Vec::new();
    let mut done = false;
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            assert!(!done, "[DONE] が 2 回ある");
            done = true;
            continue;
        }
        assert!(!done, "[DONE] の後に data 行がある: {data}");
        frames.push(serde_json::from_str(data).expect("SSE data が JSON ではない"));
    }
    (frames, done)
}

async fn oa_stream(app: &Router, mut body: Value) -> (Vec<Value>, String) {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, CHAT, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    let (frames, done) = oa_frames(&text);
    assert!(done, "[DONE] が無い: {text}");
    (frames, text)
}

fn oa_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn oa_finish(chunks: &[Value]) -> &str {
    let finishes: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
        .collect();
    assert_eq!(
        finishes.len(),
        1,
        "finish_reason はちょうど 1 回: {finishes:?}"
    );
    finishes[0]
}

fn oa_ns_content(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("content が文字列でない: {v}"))
}

fn oa_ns_finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("finish_reason が文字列でない: {v}"))
}

// ---------- Anthropic /v1/messages ----------

fn anth_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

async fn anth_nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

/// SSE を `(event 名, data JSON)` の列として返す (ping / コメント行は落とす)。
fn anth_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            if data.trim() == "ping" {
                pending = None;
                continue;
            }
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending
                .take()
                .unwrap_or_else(|| v["type"].as_str().unwrap().to_string());
            assert_eq!(
                name,
                v["type"].as_str().unwrap(),
                "event と data.type が違う"
            );
            out.push((name, v));
        }
    }
    out
}

async fn anth_stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(
        !text.contains("event: error"),
        "error イベントがある: {text}"
    );
    anth_frames(&text)
}

fn anth_types(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(t, _)| t.as_str()).collect()
}

fn anth_text(frames: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (ty, ev) in frames {
        if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(ev["delta"]["text"].as_str().unwrap());
        }
    }
    out
}

fn anth_delta(frames: &[(String, Value)]) -> &Value {
    let deltas: Vec<&Value> = frames
        .iter()
        .filter(|(t, _)| t == "message_delta")
        .map(|(_, e)| e)
        .collect();
    assert_eq!(deltas.len(), 1, "message_delta はちょうど 1 回");
    deltas[0]
}

fn anth_ns_text(v: &Value) -> String {
    v["content"]
        .as_array()
        .unwrap_or_else(|| panic!("content が配列でない: {v}"))
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().unwrap_or_default())
        .collect()
}

/// 終端 3 点 (message_stop が最終で 1 回 / 直前が message_delta /
/// content_block_stop が存在) を検証する。
fn assert_anth_terminal(frames: &[(String, Value)]) {
    let ty = anth_types(frames);
    assert_eq!(
        ty.last(),
        Some(&"message_stop"),
        "最終が message_stop でない: {ty:?}"
    );
    assert_eq!(
        ty.iter().filter(|t| **t == "message_stop").count(),
        1,
        "message_stop が 1 回でない: {ty:?}"
    );
    let n = ty.len();
    assert!(
        n >= 2 && ty[n - 2] == "message_delta",
        "message_stop の直前が message_delta でない: {ty:?}"
    );
    assert!(
        ty.iter().any(|t| *t == "content_block_stop"),
        "content_block_stop が無い: {ty:?}"
    );
}

// ---------- Ollama /api/chat, /api/generate ----------

fn ollama_chat_body() -> Value {
    json!({
        "model": "denno-test",
        "stream": false,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"temperature": 0.0},
    })
}

fn ollama_generate_body() -> Value {
    json!({
        "model": "denno-test",
        "stream": false,
        "prompt": "t0",
        "options": {"temperature": 0.0},
    })
}

fn ndjson_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("NDJSON 行が JSON ではない"))
        .collect()
}

async fn ollama_nonstream(app: &Router, uri: &str, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, uri, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

async fn ollama_stream(app: &Router, uri: &str, mut body: Value) -> (Vec<Value>, String) {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, uri, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    (ndjson_lines(&text), text)
}

/// `done: true` の行が最終で 1 回だけであることを検証し、その行を返す。
fn ollama_final(lines: &[Value]) -> &Value {
    let dones: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l["done"] == json!(true))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(dones.len(), 1, "done: true が 1 回でない: {lines:?}");
    assert_eq!(
        dones[0],
        lines.len() - 1,
        "done: true が最終行でない: {lines:?}"
    );
    &lines[dones[0]]
}

fn ollama_stream_content(lines: &[Value], uri: &str) -> String {
    let key = if uri == OLLAMA_CHAT {
        "message"
    } else {
        "response"
    };
    let mut out = String::new();
    for l in lines.iter().filter(|l| l["done"] == json!(false)) {
        out.push_str(
            l[key]["content"]
                .as_str()
                .or_else(|| l[key].as_str())
                .unwrap_or(""),
        );
    }
    out
}

fn ollama_ns_content(v: &Value, uri: &str) -> String {
    let key = if uri == OLLAMA_CHAT {
        "message"
    } else {
        "response"
    };
    v[key]["content"]
        .as_str()
        .or_else(|| v[key].as_str())
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// fixture: 1 トークン = 1 バイト (byte-level) でマルチバイト文字を分断する
// ---------------------------------------------------------------------------

/// GPT-2 byte_encoder の参照実装 (テスト側で独立に構成する)。
fn byte_level_escape(bytes: &[u8]) -> String {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let mut map = [0u32; 256];
    for b in 0..256u32 {
        if is_bs(b) {
            map[b as usize] = b;
        }
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        if !is_bs(b) {
            map[b as usize] = 256 + n;
            n += 1;
        }
    }
    bytes
        .iter()
        .map(|&b| char::from_u32(map[b as usize]).unwrap())
        .collect()
}

/// 各トークンが `tokens[i]` の生バイト列を表す ByteLevel トークナイザを作る。
/// プロンプト用に `t0`..`t11` と `eos` (id 12) を含める。
fn byte_tokenizer(tokens: &[&[u8]]) -> (DennoTokenizer, Vec<u32>) {
    let mut vocab: Vec<(String, u32)> = Vec::new();
    for i in 0..12u32 {
        vocab.push((format!("t{i}"), i));
    }
    vocab.push(("eos".to_string(), 12));
    vocab.push(("[UNK]".to_string(), 13));
    let mut assigned: HashMap<String, u32> = HashMap::new();
    let mut next = 40u32;
    let mut ids = Vec::with_capacity(tokens.len());
    for t in tokens {
        let esc = byte_level_escape(t);
        let id = *assigned.entry(esc.clone()).or_insert_with(|| {
            let id = next;
            next += 1;
            vocab.push((esc, id));
            id
        });
        ids.push(id);
    }
    let mut vmap = serde_json::Map::new();
    for (t, id) in &vocab {
        vmap.insert(t.clone(), json!(*id));
    }
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "WordLevel",
            "vocab": serde_json::Value::Object(vmap),
            "unk_token": "[UNK]",
        },
    })
    .to_string();
    let tok = DennoTokenizer::from_json_str(&tok_json, None).expect("byte tokenizer");
    (tok, ids)
}

/// 生成スクリプトの末尾に EOS (id 12) を足して Engine を作る。
fn byte_engine(tokens: &[&[u8]]) -> Engine {
    let (tok, mut ids) = byte_tokenizer(tokens);
    ids.push(12); // eos
    let mut model = ScriptModel::new(ids, 12);
    model.vocab = 64;
    Engine::from_parts(Box::new(model), tok, "denno-test", None)
}

/// 1 リクエストずつ非ストリーミングとストリーミングを走らせる (Engine は毎回新規)。
async fn oa_both(build: impl Fn() -> Engine, body: Value) -> (Value, Vec<Value>) {
    let ns = oa_nonstream(&app_from_engine(build()), body.clone()).await;
    let (chunks, _) = oa_stream(&app_from_engine(build()), body).await;
    (ns, chunks)
}

async fn anth_both(build: impl Fn() -> Engine, body: Value) -> (Value, Vec<(String, Value)>) {
    let ns = anth_nonstream(&app_from_engine(build()), body.clone()).await;
    let frames = anth_stream(&app_from_engine(build()), body).await;
    (ns, frames)
}

// ---------------------------------------------------------------------------
// 1. マルチバイト UTF-8 の分断 (2 / 3 / 4 バイト)
// ---------------------------------------------------------------------------

/// "é" = C3 A9 (2 バイト)
const E_ACUTE: [&[u8]; 2] = [&[0xC3], &[0xA9]];
/// "天" = E5 A4 A9 (3 バイト)
const TEN: [&[u8]; 3] = [&[0xE5], &[0xA4], &[0xA9]];
/// "気" = E6 B0 97 (3 バイト)
const KI: [&[u8]; 3] = [&[0xE6], &[0xB0], &[0x97]];
/// "😀" = F0 9F 98 80 (4 バイト)
const EMOJI: [&[u8]; 4] = [&[0xF0], &[0x9F], &[0x98], &[0x80]];

#[tokio::test]
async fn two_byte_char_split_across_two_tokens_is_byte_exact() {
    let (ns, chunks) = oa_both(|| byte_engine(&E_ACUTE), oa_body()).await;
    assert_eq!(oa_ns_content(&ns), "é", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "stop", "ns = {ns}"); // EOS 終端
    assert_eq!(oa_content(&chunks), "é", "stream の連結が違う");
    assert_eq!(oa_finish(&chunks), "stop");
    assert_no_replacement(oa_ns_content(&ns));
    assert_no_replacement(&oa_content(&chunks));
}

#[tokio::test]
async fn three_byte_char_split_across_three_tokens_is_byte_exact() {
    let mut toks: Vec<&'static [u8]> = Vec::new();
    toks.extend(TEN.iter().copied());
    toks.extend(KI.iter().copied());
    let (ns, chunks) = oa_both(move || byte_engine(&toks), oa_body()).await;
    assert_eq!(oa_ns_content(&ns), "天気", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "天気");
    assert_eq!(oa_finish(&chunks), oa_ns_finish(&ns));
    assert_no_replacement(&oa_content(&chunks));
}

#[tokio::test]
async fn four_byte_emoji_split_across_four_tokens_is_byte_exact() {
    let (ns, chunks) = oa_both(|| byte_engine(&EMOJI), oa_body()).await;
    assert_eq!(oa_ns_content(&ns), "😀", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "😀", "stream の連結が違う");
    assert_eq!(oa_finish(&chunks), oa_ns_finish(&ns));
    assert_no_replacement(oa_ns_content(&ns));
    assert_no_replacement(&oa_content(&chunks));
}

#[tokio::test]
async fn token_that_finishes_one_char_and_starts_the_next_is_byte_exact() {
    // トークン 2 が "😀" の後半 2 バイト + "天" の 1 バイト目を同時に含む。
    // 末尾が未完成 UTF-8 のためこのトークンは丸ごと保留され、完成した
    // ステップでまとめて送出される (欠落も U+FFFD も無いこと)。
    let toks: Vec<&'static [u8]> = vec![&[0xF0, 0x9F], &[0x98, 0x80, 0xE5], &[0xA4, 0xA9]];
    let (ns, chunks) = oa_both(move || byte_engine(&toks), oa_body()).await;
    assert_eq!(oa_ns_content(&ns), "😀天", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "😀天", "stream の連結が違う");
    assert_eq!(oa_finish(&chunks), oa_ns_finish(&ns));
    assert_no_replacement(&oa_content(&chunks));
}

#[tokio::test]
async fn multibyte_split_parity_anthropic_and_ollama() {
    // 同じバイト分割を Anthropic と Ollama (chat / generate) でも観測する。
    let ns = anth_nonstream(&app_from_engine(byte_engine(&EMOJI)), anth_body()).await;
    assert_eq!(anth_ns_text(&ns), "😀", "ns = {ns}");
    let frames = anth_stream(&app_from_engine(byte_engine(&EMOJI)), anth_body()).await;
    assert_anth_terminal(&frames);
    assert_eq!(anth_text(&frames), "😀", "SSE の連結が違う");
    assert_eq!(
        anth_delta(&frames)["delta"]["stop_reason"],
        json!("end_turn")
    );
    assert_no_replacement(&anth_text(&frames));

    for uri in [OLLAMA_CHAT, OLLAMA_GENERATE] {
        let body = if uri == OLLAMA_CHAT {
            ollama_chat_body()
        } else {
            ollama_generate_body()
        };
        let ns = ollama_nonstream(&app_from_engine(byte_engine(&EMOJI)), uri, body.clone()).await;
        assert_eq!(ollama_ns_content(&ns, uri), "😀", "ns = {ns}");
        let (lines, raw) = ollama_stream(&app_from_engine(byte_engine(&EMOJI)), uri, body).await;
        let final_line = ollama_final(&lines);
        assert_eq!(final_line["done_reason"], json!("stop"));
        assert_eq!(
            ollama_stream_content(&lines, uri),
            "😀",
            "NDJSON の連結が違う: {raw}"
        );
        assert_no_replacement(&raw);
    }
}

// ---------------------------------------------------------------------------
// 2. stop sequence の holdback / 解放
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_split_across_tokens_cuts_without_leaking_the_stop() {
    // 停止語 "bc" が 2 トークンにまたがる。テキスト "xabc" では位置 2 で
    // 一致するので本文は "xa" で切れる (停止語の手前まで欠落なく届く)。
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b", b"c"];
    let mut body = oa_body();
    body["stop"] = json!("bc");
    let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
    assert_eq!(oa_ns_content(&ns), "xa", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "stop");
    assert_eq!(oa_content(&chunks), "xa", "停止語が漏れた / 本文が欠落");
    assert_eq!(oa_finish(&chunks), "stop");
}

#[tokio::test]
async fn stop_that_is_a_prefix_of_another_stop_cuts_at_the_shorter() {
    // "ab" は "abc" の接頭辞。テキスト "xabc" では "ab" が位置 1 で先に完成する。
    // 停止語の並び順に依存せず、同じ位置で切れること。
    for stops in [json!(["ab", "abc"]), json!(["abc", "ab"])] {
        let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b", b"c"];
        let mut body = oa_body();
        body["stop"] = stops.clone();
        let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
        assert_eq!(oa_ns_content(&ns), "x", "stops = {stops}, ns = {ns}");
        assert_eq!(oa_ns_finish(&ns), "stop", "stops = {stops}");
        assert_eq!(
            oa_content(&chunks),
            "x",
            "stops = {stops}: stream の連結が違う"
        );
        assert_eq!(oa_finish(&chunks), "stop", "stops = {stops}");
    }
}

#[tokio::test]
async fn stop_matching_the_first_token_emits_zero_chars_and_well_formed_terminal_openai() {
    let mut body = oa_body();
    body["stop"] = json!("A");
    let (ns, chunks) = oa_both(|| byte_engine(&[b"A"]), body).await;
    assert_eq!(oa_ns_content(&ns), "", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "", "送出 0 文字のはずが本文が出た");
    assert_eq!(oa_finish(&chunks), "stop", "finish_reason が stop でない");
    // 最初の chunk (role) + 最終 chunk (finish) のみ = delta 本文は空。
    assert!(
        chunks.iter().all(|c| c["choices"][0]["delta"]["content"]
            .as_str()
            .unwrap_or("")
            .is_empty()),
        "空でない delta がある: {chunks:?}"
    );
}

#[tokio::test]
async fn stop_matching_the_first_token_emits_zero_chars_and_well_formed_terminal_anthropic() {
    let mut body = anth_body();
    body["stop_sequences"] = json!(["A"]);
    let (ns, frames) = anth_both(|| byte_engine(&[b"A"]), body).await;
    assert_eq!(anth_ns_text(&ns), "", "ns = {ns}");
    assert_eq!(ns["stop_reason"], json!("stop_sequence"), "ns = {ns}");
    assert_eq!(ns["stop_sequence"], json!("A"), "ns = {ns}");
    assert_anth_terminal(&frames);
    assert_eq!(anth_text(&frames), "", "送出 0 文字のはずが本文が出た");
    assert_eq!(
        anth_delta(&frames)["delta"]["stop_reason"],
        json!("stop_sequence")
    );
    assert_eq!(anth_delta(&frames)["delta"]["stop_sequence"], json!("A"));
}

#[tokio::test]
async fn stop_matching_the_first_token_emits_zero_chars_and_well_formed_terminal_ollama() {
    for uri in [OLLAMA_CHAT, OLLAMA_GENERATE] {
        let mut body = if uri == OLLAMA_CHAT {
            ollama_chat_body()
        } else {
            ollama_generate_body()
        };
        body["options"]["stop"] = json!(["A"]);
        let ns = ollama_nonstream(&app_from_engine(byte_engine(&[b"A"])), uri, body.clone()).await;
        assert_eq!(ollama_ns_content(&ns, uri), "", "ns = {ns}");
        let (lines, raw) = ollama_stream(&app_from_engine(byte_engine(&[b"A"])), uri, body).await;
        let final_line = ollama_final(&lines);
        assert_eq!(
            final_line["done_reason"],
            json!("stop"),
            "final = {final_line}"
        );
        assert_eq!(ollama_stream_content(&lines, uri), "", "本文が出た: {raw}");
    }
}

#[tokio::test]
async fn partial_stop_prefix_is_flushed_at_max_tokens() {
    // 停止語 "abc" の真の接頭辞 "ab" を holdback 中に max_tokens。
    // 未完成の接頭辞は本文として解放される (欠落させない)。
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b"];
    let mut body = oa_body();
    body["stop"] = json!("abc");
    body["max_tokens"] = json!(3);
    let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
    assert_eq!(
        oa_ns_content(&ns),
        "xab",
        "holdback が解放されていない: ns = {ns}"
    );
    assert_eq!(oa_ns_finish(&ns), "length", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "xab", "stream の連結が違う");
    assert_eq!(oa_finish(&chunks), "length");
}

#[tokio::test]
async fn partial_stop_prefix_is_flushed_at_eos() {
    // 同じ分割で EOS。終端 (EOS) 前に holdback が解放される。
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b"];
    let mut body = oa_body();
    body["stop"] = json!("abc");
    let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
    assert_eq!(
        oa_ns_content(&ns),
        "xab",
        "holdback が解放されていない: ns = {ns}"
    );
    assert_eq!(oa_ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "xab", "stream の連結が違う");
    assert_eq!(oa_finish(&chunks), "stop");
}

#[tokio::test]
async fn partial_multibyte_stop_prefix_is_flushed_at_eos_without_replacement() {
    // 停止語 "天気" に対し "天" (完成) + "気" の 1 バイト目だけを生成して EOS。
    // 未完成バイトは落とし、holdback 中の "天" は解放する (U+FFFD を出さない)。
    let toks: Vec<&'static [u8]> = vec![b"x", TEN[0], TEN[1], TEN[2], &[0xE6]];
    let mut body = oa_body();
    body["stop"] = json!("天気");
    let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
    assert_eq!(oa_ns_content(&ns), "x天", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "x天", "stream の連結が違う");
    assert_no_replacement(oa_ns_content(&ns));
    assert_no_replacement(&oa_content(&chunks));
}

#[tokio::test]
async fn partial_stop_prefix_at_eos_is_flushed_before_message_stop() {
    // Anthropic: 停止語 "abc" の接頭辞 "ab" を holdback 中に EOS。
    // message_stop の前に本文 "xab" が届き、stop_reason は end_turn。
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b"];
    let mut body = anth_body();
    body["stop_sequences"] = json!(["abc"]);
    let (ns, frames) = anth_both(move || byte_engine(&toks), body).await;
    assert_eq!(anth_ns_text(&ns), "xab", "ns = {ns}");
    assert_eq!(ns["stop_reason"], json!("end_turn"), "ns = {ns}");
    assert_anth_terminal(&frames);
    assert_eq!(
        anth_text(&frames),
        "xab",
        "message_stop 前に holdback が解放されていない"
    );
}

#[tokio::test]
async fn partial_stop_prefix_at_max_tokens_is_flushed_before_done_ollama() {
    // Ollama: 停止語 "abc" の接頭辞 "ab" を holdback 中に num_predict 上限。
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b"];
    let mut body = ollama_chat_body();
    body["options"]["stop"] = json!(["abc"]);
    body["options"]["num_predict"] = json!(3);
    let ns = ollama_nonstream(
        &app_from_engine(byte_engine(&toks)),
        OLLAMA_CHAT,
        body.clone(),
    )
    .await;
    assert_eq!(ollama_ns_content(&ns, OLLAMA_CHAT), "xab", "ns = {ns}");
    let (lines, raw) = ollama_stream(&app_from_engine(byte_engine(&toks)), OLLAMA_CHAT, body).await;
    let final_line = ollama_final(&lines);
    assert_eq!(
        final_line["done_reason"],
        json!("length"),
        "final = {final_line}"
    );
    assert_eq!(
        ollama_stream_content(&lines, OLLAMA_CHAT),
        "xab",
        "done: true 前に holdback が解放されていない: {raw}"
    );
}

#[tokio::test]
async fn stop_that_completes_on_the_last_allowed_token_wins_over_max_tokens() {
    // max_tokens = 4 で停止語 "bc" がちょうど完成する → stop が勝ち length にしない。
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b", b"c"];
    let mut body = oa_body();
    body["stop"] = json!("bc");
    body["max_tokens"] = json!(4);
    let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
    assert_eq!(oa_ns_content(&ns), "xa", "ns = {ns}");
    assert_eq!(
        oa_ns_finish(&ns),
        "stop",
        "max_tokens が stop に勝った: ns = {ns}"
    );
    assert_eq!(oa_content(&chunks), "xa", "stream の連結が違う");
    assert_eq!(
        oa_finish(&chunks),
        "stop",
        "finish_reason が length になった"
    );
}

/// 停止語の「早い出現」と「後から完成する長い停止語」の競合。
///
/// 停止語 `["abcd", "bc"]` とテキスト "xabcd" では、テキスト全体を一度に見れば
/// "abcd"(位置 1) が "bc"(位置 2) より早い。しかし engine は **1 トークンずつ
/// 増分判定**するため "xabc" の時点で "bc" が完成して打ち切られ、"d" は
/// 生成されない。非ストリーミングも同じループ (`emit_delta_and_check_stop`) を
/// 通るので、**両者の本文・finish_reason・output_tokens は一致**する
/// (ストリーミングだけが短くなる、ということはない)。
#[tokio::test]
async fn incremental_stop_detection_makes_stream_and_nonstream_identical() {
    let toks: Vec<&'static [u8]> = vec![b"x", b"a", b"b", b"c", b"d"];
    let mut body = oa_body();
    body["stop"] = json!(["abcd", "bc"]);
    let (ns, chunks) = oa_both(move || byte_engine(&toks), body).await;
    assert_eq!(oa_ns_content(&ns), "xa", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "xa", "stream の連結が違う");
    assert_eq!(oa_finish(&chunks), "stop", "finish_reason が違う");
    // "d" は生成されない (停止が先) — 非ストリーミングとトークン数も一致する。
    assert_eq!(ns["usage"]["completion_tokens"], json!(4), "ns = {ns}");
}

// ---------------------------------------------------------------------------
// 3. 空生成の終端イベント
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_completion_max_tokens_zero_openai() {
    let mut body = oa_body();
    body["max_tokens"] = json!(0);
    let ns = oa_nonstream(&app_from_engine(byte_engine(&EMOJI)), body.clone()).await;
    assert_eq!(oa_ns_content(&ns), "", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "length", "ns = {ns}");
    let (chunks, raw) = oa_stream(&app_from_engine(byte_engine(&EMOJI)), body).await;
    assert_eq!(oa_content(&chunks), "", "本文が出た: {raw}");
    assert_eq!(
        oa_finish(&chunks),
        "length",
        "finish_reason が length でない: {raw}"
    );
    // 最初の chunk (role) と最終 chunk のみ。
    assert_eq!(chunks.len(), 2, "chunk 数が想定外: {chunks:?}");
}

#[tokio::test]
async fn empty_completion_max_tokens_zero_anthropic() {
    let mut body = anth_body();
    body["max_tokens"] = json!(0);
    let ns = anth_nonstream(&app_from_engine(byte_engine(&EMOJI)), body.clone()).await;
    assert_eq!(anth_ns_text(&ns), "", "ns = {ns}");
    assert_eq!(ns["stop_reason"], json!("max_tokens"), "ns = {ns}");
    let frames = anth_stream(&app_from_engine(byte_engine(&EMOJI)), body).await;
    assert_anth_terminal(&frames);
    assert_eq!(anth_text(&frames), "", "本文が出た");
    assert_eq!(
        anth_delta(&frames)["delta"]["stop_reason"],
        json!("max_tokens")
    );
    assert_eq!(anth_delta(&frames)["delta"]["stop_sequence"], Value::Null);
}

#[tokio::test]
async fn empty_completion_immediate_eos_ollama_chat_and_generate() {
    // EOS だけを生成するスクリプト (本文 0 文字)。
    for uri in [OLLAMA_CHAT, OLLAMA_GENERATE] {
        let body = if uri == OLLAMA_CHAT {
            ollama_chat_body()
        } else {
            ollama_generate_body()
        };
        let ns = ollama_nonstream(&app_from_engine(byte_engine(&[])), uri, body.clone()).await;
        assert_eq!(ollama_ns_content(&ns, uri), "", "ns = {ns}");
        assert_eq!(ns["done"], json!(true), "ns = {ns}");
        let (lines, raw) = ollama_stream(&app_from_engine(byte_engine(&[])), uri, body).await;
        let final_line = ollama_final(&lines);
        assert_eq!(ollama_stream_content(&lines, uri), "", "本文が出た: {raw}");
        assert_eq!(
            final_line["done_reason"],
            json!("stop"),
            "final = {final_line}"
        );
        // ストリームと非ストリームで eval_count / prompt_eval_count が一致する。
        assert_eq!(
            final_line["eval_count"], ns["eval_count"],
            "eval_count が違う: {raw}"
        );
        assert_eq!(
            final_line["prompt_eval_count"], ns["prompt_eval_count"],
            "prompt_eval_count が違う: {raw}"
        );
    }
}

#[tokio::test]
async fn empty_completion_immediate_eos_openai_and_anthropic_terminal() {
    // EOS 即終端 (max_tokens 指定あり) でも終端イベントは well-formed。
    let (ns, chunks) = oa_both(|| byte_engine(&[]), oa_body()).await;
    assert_eq!(oa_ns_content(&ns), "", "ns = {ns}");
    assert_eq!(oa_ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(oa_content(&chunks), "", "本文が出た");
    assert_eq!(oa_finish(&chunks), "stop");

    let (ns, frames) = anth_both(|| byte_engine(&[]), anth_body()).await;
    assert_eq!(anth_ns_text(&ns), "", "ns = {ns}");
    assert_eq!(ns["stop_reason"], json!("end_turn"), "ns = {ns}");
    assert_anth_terminal(&frames);
    assert_eq!(anth_text(&frames), "", "本文が出た");
    assert_eq!(
        anth_delta(&frames)["delta"]["stop_reason"],
        json!("end_turn")
    );
}
