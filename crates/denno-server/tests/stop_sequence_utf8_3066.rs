//! Task 3066: denno-server の stop_sequence 監査 (マルチバイト UTF-8 の分断 /
//! 重複・共有接頭辞 / max_tokens との衝突)。
//!
//! 対象は engine の差分ストリーミング (`emit_delta_and_check_stop` /
//! `flush_stream`) を HTTP 経由で観測できる契約:
//!
//! - 1 文字の UTF-8 (3/4 バイト) がトークン境界で分断されても、本文にも
//!   SSE にも U+FFFD を出さない (完成した文字までだけを送出する)
//! - 停止語が複数トークンにまたがるとき、真の接頭辞は holdback され、完成した
//!   ステップで打ち切られる (SSE と非ストリーミングで本文が一致する)
//! - 停止語同士が接頭辞を共有する / 一方が他方の部分文字列のとき、テキスト上の
//!   最も早い出現で打ち切る
//! - max_tokens が停止語の途中・マルチバイト文字の途中に来たとき、
//!   (a) 停止語が完成していれば stop が勝ち、(b) 未完成なら max_tokens
//!   (`length`) で終わり、未完成バイトを U+FFFD として漏らさない
//!
//! CPU-only・外部モデルファイル不要・決定論的 (greedy)。`src/` の数値経路は
//! 変更しない。fixture は他テストと同じ `ScriptModel` + テスト用トークナイザ。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
/// 未完成バイト列の置換文字。本文にも SSE にも現れてはいけない。
const REPLACEMENT: char = '\u{FFFD}';

// ---------------------------------------------------------------------------
// 共通 harness (openai_stop_seq_edge_2464.rs と同形)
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

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 32,
        "temperature": 0.0,
    })
}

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

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, _ct, text) = post_raw(app, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

fn sse_chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

async fn stream(app: &Router, mut body: Value) -> Vec<Value> {
    body["stream"] = json!(true);
    let (status, ct, text) = post_raw(app, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert_eq!(ct, "text/event-stream", "body = {text}");
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "DONE が無い: {text}"
    );
    sse_chunks(&text)
}

fn ns_content(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("content が文字列でない: {v}"))
}

fn ns_finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("finish_reason が文字列でない: {v}"))
}

fn stream_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn stream_finish(chunks: &[Value]) -> &str {
    let finishes: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
        .collect();
    assert_eq!(finishes.len(), 1, "finish_reason はちょうど 1 回: {finishes:?}");
    finishes[0]
}

fn assert_no_replacement(s: &str) {
    assert!(!s.contains(REPLACEMENT), "U+FFFD が混入した: {s:?}");
}

/// 非ストリーミングと SSE の本文・finish_reason が完全一致することを検証する。
fn assert_exact_parity(ns: &Value, chunks: &[Value]) {
    assert_eq!(stream_finish(chunks), ns_finish(ns), "finish_reason が違う: ns = {ns}");
    assert_eq!(stream_content(chunks), ns_content(ns), "本文が違う: ns = {ns}");
    assert_no_replacement(ns_content(ns));
    assert_no_replacement(&stream_content(chunks));
}

// ---------------------------------------------------------------------------
// byte-level トークナイザ (1 トークン = 1 バイト) でマルチバイト文字を分断する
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
/// id は 40 から (重複バイト列は同一 id に畳む)。プロンプト用に `t0`..`t11` と
/// `eos` (id 12) を含める。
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
/// `max_tokens` で先に止まるテストでは EOS は到達しない。
fn byte_engine(tokens: &[&[u8]]) -> Engine {
    let (tok, mut ids) = byte_tokenizer(tokens);
    ids.push(12); // eos
    let mut model = ScriptModel::new(ids, 12);
    model.vocab = 64;
    Engine::from_parts(Box::new(model), tok, "denno-test", None)
}

/// `tool_tokenizer_with` に追加語彙を足したトークナイザで生成スクリプトを組む。
/// 追加語彙の id は 40 から (testutil の採番規則と同じ)。
fn piece_engine(pieces: &[&str]) -> Engine {
    use denno_engine::testutil::TOOL_VOCAB;
    let tok = tool_tokenizer_with(pieces).expect("tool tokenizer");
    let mut map: HashMap<&str, u32> = TOOL_VOCAB.iter().map(|(s, id)| (*s, *id)).collect();
    let mut next = 40u32;
    for p in pieces {
        if !map.contains_key(p) {
            map.insert(p, next);
            next += 1;
        }
    }
    let ids: Vec<u32> = pieces
        .iter()
        .map(|p| *map.get(p).unwrap_or_else(|| panic!("vocab missing: {p}")))
        .collect();
    let mut model = ScriptModel::new(ids, 12);
    model.vocab = 64;
    Engine::from_parts(Box::new(model), tok, "denno-test", None)
}

/// 1 リクエストずつ両モードを走らせる。`build` は毎回新しい Engine を作る。
async fn both(build: impl Fn() -> Engine, body: Value) -> (Value, Vec<Value>) {
    let ns = nonstream(&app_from_engine(build()), body.clone()).await;
    let chunks = stream(&app_from_engine(build()), body).await;
    (ns, chunks)
}

// ---------------------------------------------------------------------------
// マルチバイト UTF-8 の分断 (1 トークン = 1 バイト)
// ---------------------------------------------------------------------------

// "天" = E5 A4 A9, "気" = E6 B0 97
const TEN: [&[u8]; 3] = [&[0xE5], &[0xA4], &[0xA9]];
const KI: [&[u8]; 3] = [&[0xE6], &[0xB0], &[0x97]];

fn ten_ki() -> Vec<&'static [u8]> {
    let mut v: Vec<&'static [u8]> = Vec::new();
    v.extend(TEN.iter().copied());
    v.extend(KI.iter().copied());
    v
}

#[tokio::test]
async fn multibyte_char_split_across_tokens_never_leaks_replacement() {
    // 停止語なし。生成は 1 バイトずつ "天気" を組み立てる。全モードで U+FFFD 禁止。
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), base_body()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}"); // EOS 終端
    assert_eq!(ns_content(&ns), "天気", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "天気");
}

#[tokio::test]
async fn multibyte_stop_split_across_tokens_holds_back_then_cuts() {
    // 停止語 "天気"。接頭辞 "天" は holdback され、完成時に打ち切られる。
    let mut body = base_body();
    body["stop"] = json!("天気");
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "");
}

#[tokio::test]
async fn multibyte_stop_after_ascii_flushes_the_prefix_before_holdback() {
    // "A" は送出され、"天気" は完成時に打ち切られる。
    let mut toks: Vec<&'static [u8]> = vec![b"A"];
    toks.extend(ten_ki());
    let mut body = base_body();
    body["stop"] = json!("天気");
    let (ns, chunks) = both(move || byte_engine(&toks), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "A", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "A");
}

#[tokio::test]
async fn multibyte_stop_that_never_completes_is_flushed_without_replacement() {
    // "天" だけ生成して EOS。holdback 分は EOS flush で解放される (U+FFFD なし)。
    let mut body = base_body();
    body["stop"] = json!("天気");
    let (ns, chunks) = both(|| byte_engine(&TEN), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "天", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "天");
}

// ---------------------------------------------------------------------------
// max_tokens との衝突
// ---------------------------------------------------------------------------

#[tokio::test]
async fn max_tokens_inside_a_multibyte_char_drops_the_partial_char() {
    // 2 バイト目で max_tokens。未完成文字は本文に出さない (U+FFFD を漏らさない)。
    let mut body = base_body();
    body["max_tokens"] = json!(2);
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), body).await;
    assert_eq!(ns_finish(&ns), "length", "ns = {ns}");
    assert_eq!(ns_content(&ns), "", "未完成文字が本文に漏れた: {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "");
}

#[tokio::test]
async fn max_tokens_right_after_a_complete_multibyte_char_keeps_it() {
    // 3 バイト = "天" ちょうどで max_tokens。完成文字は残す。
    let mut body = base_body();
    body["max_tokens"] = json!(3);
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), body).await;
    assert_eq!(ns_finish(&ns), "length", "ns = {ns}");
    assert_eq!(ns_content(&ns), "天", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "天");
}

#[tokio::test]
async fn eos_after_incomplete_multibyte_does_not_leak_replacement() {
    // "A" + "天" の 1 バイト目で EOS。EOS flush で未完成バイトを漏らさない。
    let toks: Vec<&'static [u8]> = vec![b"A", &[0xE5]];
    let (ns, chunks) = both(move || byte_engine(&toks), base_body()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "A", "未完成バイトが漏れた: {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "A");
}

#[tokio::test]
async fn max_tokens_releases_a_held_back_stop_prefix() {
    // 停止語 "天気" の接頭辞 "天" を holdback 中に max_tokens。holdback は解放される。
    let mut body = base_body();
    body["max_tokens"] = json!(3);
    body["stop"] = json!("天気");
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), body).await;
    assert_eq!(ns_finish(&ns), "length", "ns = {ns}");
    assert_eq!(ns_content(&ns), "天", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "天");
}

#[tokio::test]
async fn stop_that_completes_on_the_last_allowed_token_wins_over_max_tokens() {
    // max_tokens = 6 で "天気" がちょうど完成し、停止語も完成する → stop が勝つ。
    let mut body = base_body();
    body["max_tokens"] = json!(6);
    body["stop"] = json!("天気");
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
}

// ---------------------------------------------------------------------------
// 重複・共有接頭辞の停止語
// ---------------------------------------------------------------------------

#[tokio::test]
async fn overlapping_stops_use_the_earliest_occurrence() {
    // "xabc" に対し "abc"(位置 1) と "bc"(位置 2)。早い "abc" で切れて本文 "x"。
    let mut body = base_body();
    body["stop"] = json!(["bc", "abc"]);
    let (ns, chunks) = both(|| piece_engine(&["x", "a", "b", "c", "eos"]), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "x", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "x");
}

#[tokio::test]
async fn stop_that_is_a_prefix_of_another_matches_immediately() {
    // "ab" は "abc" の接頭辞。テキスト "abc" では "ab" が位置 0 で即一致。
    let mut body = base_body();
    body["stop"] = json!(["ab", "abc"]);
    let (ns, chunks) = both(|| piece_engine(&["a", "b", "c", "eos"]), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
}

#[tokio::test]
async fn shorter_stop_completing_earlier_beats_a_longer_pending_prefix() {
    // "bc" は "abcd" の部分列。テキスト "xabc" では "bc"(位置 2) だけが完成。
    let mut body = base_body();
    body["stop"] = json!(["abcd", "bc"]);
    let (ns, chunks) = both(|| piece_engine(&["x", "a", "b", "c", "eos"]), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "xa", "ns = {ns}");
    // 同一ステップで切れるため SSE は非ストリーミング本文の真の prefix。
    assert_eq!(stream_finish(&chunks), ns_finish(&ns));
    assert!(ns_content(&ns).starts_with(&stream_content(&chunks)));
    assert_no_replacement(ns_content(&ns));
    assert_no_replacement(&stream_content(&chunks));
}

#[tokio::test]
async fn multibyte_stop_sharing_prefix_with_a_shorter_stop() {
    // "天" は "天気" の接頭辞。完成した "天" で即座に切れる。
    let mut body = base_body();
    body["stop"] = json!(["天気", "天"]);
    let (ns, chunks) = both(|| byte_engine(&ten_ki()), body).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "", "ns = {ns}");
    assert_exact_parity(&ns, &chunks);
}

#[tokio::test]
async fn duplicate_stops_are_idempotent() {
    // 同じ停止語を重複指定しても結果は変わらない。
    let mut once = base_body();
    once["stop"] = json!(["天気"]);
    let (ns_once, _) = both(|| byte_engine(&ten_ki()), once).await;

    let mut twice = base_body();
    twice["stop"] = json!(["天気", "天気", "天気"]);
    let (ns_twice, chunks_twice) = both(|| byte_engine(&ten_ki()), twice).await;

    assert_eq!(ns_content(&ns_twice), ns_content(&ns_once), "ns = {ns_twice}");
    assert_eq!(ns_finish(&ns_twice), ns_finish(&ns_once));
    assert_exact_parity(&ns_twice, &chunks_twice);
}
