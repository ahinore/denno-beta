//! task 2236: 3 プロトコル (Anthropic SSE / OpenAI SSE / Ollama NDJSON) の
//! マルチバイト UTF-8 分割・フレーミング・keep-alive 順序の監査テスト。
//!
//! 監査対象 (ワイヤ上のバイト列をそのまま見る):
//!
//! - 2/3/4 バイト UTF-8 文字を **トークン境界で分割**した生成列
//!   (`é` = C3 A9 / `天` = E5 A4 A9 / `😀` = F0 9F 98 80) を流し、
//!   どの delta も文字境界で切られ、U+FFFD (EF BF BD) が一度も出ないこと。
//! - SSE は `event:` + `data:` の 2 行 + 空行で 1 フレーム、data は単体で
//!   妥当な JSON。NDJSON は 1 行 1 JSON で、行内に生の改行が無いこと。
//! - 本文に埋め込んだ改行 (`\n`) / 引用符 (`"`) / バックスラッシュ (`\`) が
//!   JSON エスケープされ、パース後の文字列が非ストリーム応答と完全一致すること。
//! - keep-alive (axum の `: ping` コメント行、Anthropic の `event: ping` データ
//!   フレーム) がフレームの途中に割り込まず、イベント順序を壊さないこと。
//!   2.5 秒の prefill 遅延を入れて keep-alive を実際に発火させる。
//!
//! 方式は既存の統合テスト (`anthropic_sse_edge_1619.rs` /
//! `openai_stream_audit_2086.rs`) と同じ。ScriptModel + ByteLevel トークナイザで
//! GPU 不要・決定論的。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result as AnyResult;
use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, DUMMY_EOS, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// 生成される本文の期待値 (2/3/4 バイト文字 + 改行 + 引用符 + バックスラッシュ)。
const EXPECTED: &str = "Checking.é天😀\n\"Tokyo\"\\";

/// U+FFFD の UTF-8 表現 (これが 1 バイトでも出たら置換が起きている)。
const FFFD: &[u8] = &[0xEF, 0xBF, 0xBD];

/// GPT-2 ByteLevel の byte → unicode 写像 (tokenizers の ByteLevel と同一)。
///
/// 直接対応しないバイト (制御文字・0x7F..=0xA0 等) は 256+n の文字へ移す。
/// この文字を語彙に入れると、ByteLevel デコーダが逆写像して元の 1 バイトを返す。
fn byte_to_unicode_table() -> [char; 256] {
    fn direct(b: u8) -> bool {
        matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
    }
    let mut table = ['\0'; 256];
    for b in 0..=255u8 {
        if direct(b) {
            table[b as usize] = b as char;
        }
    }
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !direct(b) {
            table[b as usize] = char::from_u32(256 + n).expect("byte_to_unicode");
            n += 1;
        }
    }
    table
}

/// 分割用の語彙 (id は 40 から連番) と、それを足したトークナイザを返す。
fn split_tokenizer() -> (denno_engine::tokenizer::DennoTokenizer, Vec<u32>) {
    let table = byte_to_unicode_table();
    let piece = |b: u8| table[b as usize].to_string();
    // é (2 byte) / 天 (3 byte、0xA9 は é と共有) / 😀 (4 byte) の部分バイトと、
    // 本文に埋め込む引用符・バックスラッシュ。
    let extras: Vec<String> = vec![
        piece(0xC3),
        piece(0xA9),
        piece(0xE5),
        piece(0xA4),
        piece(0xF0),
        piece(0x9F),
        piece(0x98),
        piece(0x80),
        "\"".to_string(),
        "\\".to_string(),
    ];
    let refs: Vec<&str> = extras.iter().map(String::as_str).collect();
    let tok = tool_tokenizer_with(&refs).expect("分割語彙のトークナイザ");
    // extras の id は 40 から順に振られる。
    let ids: Vec<u32> = (0..extras.len() as u32).map(|i| 40 + i).collect();
    (tok, ids)
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 2/3/4 バイト文字を部分バイトのトークン列で組み立てた生成スクリプト。
///
/// `Checking.` [é を 2 分割] [天 を 3 分割] [😀 を 4 分割] 改行 `"Tokyo"` `\` EOS
fn split_script() -> Vec<u32> {
    let (_, ids) = split_tokenizer();
    let c3 = ids[0];
    let a9 = ids[1];
    let e5 = ids[2];
    let a4 = ids[3];
    let f0 = ids[4];
    let b9f = ids[5];
    let b98 = ids[6];
    let b80 = ids[7];
    let quote = ids[8];
    let backslash = ids[9];
    vec![
        tid("Checking."),
        c3,
        a9, // é
        e5,
        a4,
        a9, // 天
        f0,
        b9f,
        b98,
        b80, // 😀
        tid("Ċ"),
        quote,
        tid("Tokyo"),
        quote,
        backslash,
        tid("eos"),
    ]
}

/// 前提の実証: この語彙は 2/3/4 バイト文字を **本当にトークン境界で分割**している。
///
/// 部分バイトの単体 decode は文字にならず、トークン単位で連結すると U+FFFD が出る
/// (= 素朴な実装なら壊れる入力)。全体をまとめて decode すれば期待値になる。
#[test]
fn tokenizer_pieces_really_split_multibyte_sequences() {
    let (tok, ids) = split_tokenizer();
    let (c3, a9, e5, a4, f0, b9f, b98, b80) = (
        ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7],
    );

    // 2 バイト (é = C3 A9): 1 個目だけでは é にならない。
    let one = tok.decode(&[c3]).expect("decode 1 token");
    assert_ne!(one, "é", "C3 単体が既に é に化けている");
    assert_eq!(tok.decode(&[c3, a9]).expect("decode 2 tokens"), "é");

    // 3 バイト (天 = E5 A4 A9): 2 個では完成しない。
    assert_ne!(tok.decode(&[e5, a4]).expect("decode 2 of 3"), "天");
    assert_eq!(tok.decode(&[e5, a4, a9]).expect("decode 3 tokens"), "天");

    // 4 バイト (😀 = F0 9F 98 80): 3 個では完成しない。
    assert_ne!(tok.decode(&[f0, b9f, b98]).expect("decode 3 of 4"), "😀");
    assert_eq!(
        tok.decode(&[f0, b9f, b98, b80]).expect("decode 4 tokens"),
        "😀"
    );

    // 生成列 (EOS を除く) を一括 decode すると期待値。
    let script = split_script();
    let body = &script[..script.len() - 1];
    assert_eq!(tok.decode(body).expect("decode script"), EXPECTED);

    // トークン単位で lossy に連結すると U+FFFD が出る = 分割された入力である証拠。
    let naive: String = body
        .iter()
        .map(|t| tok.decode(&[*t]).expect("decode 1 token"))
        .collect();
    assert!(
        naive.contains('\u{FFFD}'),
        "トークン単位の連結に U+FFFD が無い = 文字が分割されていない: {naive:?}"
    );
}

fn app_with_model(model: Box<dyn Model>, tok: denno_engine::tokenizer::DennoTokenizer) -> Router {
    let engine = Engine::from_parts(model, tok, "denno-test", None);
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

fn script_app(script: Vec<u32>) -> Router {
    let (tok, _) = split_tokenizer();
    let mut model = ScriptModel::new(script, tid("t0"));
    model.vocab = 64; // extras の id (40..=49) + UNK を収める
    app_with_model(Box::new(model), tok)
}

/// prefill (最初の forward) だけ遅延するモデル。keep-alive を発火させる。
struct PrefillDelayModel {
    script: Vec<u32>,
    delay: Duration,
    calls: usize,
}

impl Model for PrefillDelayModel {
    fn context(&self) -> usize {
        512
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> AnyResult<Vec<f32>> {
        if self.calls == 0 && !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; 64];
        if let Some(t) = self.script.get(idx) {
            logits[*t as usize] = 5.0;
        }
        logits[0] = logits[0].max(1.0);
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 512)
    }
}

fn delayed_app(script: Vec<u32>, delay: Duration) -> Router {
    let (tok, _) = split_tokenizer();
    app_with_model(
        Box::new(PrefillDelayModel {
            script,
            delay,
            calls: 0,
        }),
        tok,
    )
}

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    /// ワイヤのバイト列がそのまま妥当な UTF-8 であること (lossy 変換しない)。
    fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes).expect("応答バイト列が妥当な UTF-8 ではない")
    }
}

async fn call(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Resp {
        status,
        ctype,
        bytes,
    }
}

// ---------------------------------------------------------------------------
// 共通の監査
// ---------------------------------------------------------------------------

/// 生バイト列に U+FFFD が含まれないこと。
fn assert_no_replacement(resp: &Resp, what: &str) {
    assert!(
        !resp.bytes.windows(FFFD.len()).any(|w| w == FFFD),
        "{what}: 応答に U+FFFD (EF BF BD) が含まれる"
    );
    assert!(
        !resp.text().contains('\u{FFFD}'),
        "{what}: 応答テキストに U+FFFD が含まれる"
    );
}

/// SSE の 1 フレーム。
#[derive(Debug)]
enum SseFrame {
    /// keep-alive コメント行 (`: ping`)。
    Comment(String),
    /// `event: <name>` + `data: <json>` のデータフレーム。
    Event { data: Value },
    /// `data:` 1 行だけのフレーム (OpenAI)。
    Data(Value),
    /// OpenAI の終端センチネル `data: [DONE]`。
    Done,
}

/// SSE をフレームへ分解し、フレーミング契約を検証する。
///
/// - 区切りは空行 (`\n\n`)。CR は使わない。
/// - データフレームの `data:` は 1 行だけ (= JSON に生の改行が無い)。
/// - `event:` があるフレームは `event:` → `data:` の順で 2 行ちょうど。
fn sse_frames(text: &str, what: &str) -> Vec<SseFrame> {
    assert!(
        !text.contains('\r'),
        "{what}: SSE に CR が含まれる (LF のみのはず)"
    );
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {:?}",
        &text[text.len().saturating_sub(40)..]
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        if lines[0].starts_with(':') {
            assert_eq!(
                lines.len(),
                1,
                "{what}: コメントフレームが複数行: {frame:?}"
            );
            out.push(SseFrame::Comment(lines[0].to_string()));
            continue;
        }
        match lines[0].strip_prefix("event: ") {
            Some(ev) => {
                assert_eq!(
                    lines.len(),
                    2,
                    "{what}: event フレームの行数が 2 でない: {frame:?}"
                );
                let data_line = lines[1]
                    .strip_prefix("data: ")
                    .unwrap_or_else(|| panic!("{what}: event の次が data: でない: {frame:?}"));
                assert!(
                    !data_line.contains('\n'),
                    "{what}: data 行に生の改行: {frame:?}"
                );
                let data: Value = serde_json::from_str(data_line)
                    .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
                assert_eq!(
                    data["type"].as_str(),
                    Some(ev),
                    "{what}: event 行と data.type が不一致: {frame:?}"
                );
                out.push(SseFrame::Event { data });
            }
            None => {
                assert_eq!(
                    lines.len(),
                    1,
                    "{what}: data フレームの行数が 1 でない: {frame:?}"
                );
                let data_line = lines[0]
                    .strip_prefix("data: ")
                    .unwrap_or_else(|| panic!("{what}: data: で始まらない行: {frame:?}"));
                if data_line == "[DONE]" {
                    out.push(SseFrame::Done);
                    continue;
                }
                let data: Value = serde_json::from_str(data_line)
                    .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
                out.push(SseFrame::Data(data));
            }
        }
    }
    out
}

/// SSE の data フレーム (keep-alive コメントを除く) を到着順に返す。
fn sse_payloads(frames: &[SseFrame]) -> Vec<&Value> {
    frames
        .iter()
        .filter_map(|f| match f {
            SseFrame::Event { data } => Some(data),
            SseFrame::Data(d) => Some(d),
            SseFrame::Comment(_) | SseFrame::Done => None,
        })
        .collect()
}

/// keep-alive コメントの数と、その位置がデータフレームの間だけであることを見る。
fn assert_comments_only_between_frames(frames: &[SseFrame], what: &str) -> usize {
    let mut seen_payload = false;
    let mut n = 0usize;
    for (i, f) in frames.iter().enumerate() {
        match f {
            SseFrame::Comment(c) => {
                n += 1;
                assert!(
                    seen_payload,
                    "{what}: 先頭データフレームより前に keep-alive がある (index {i})"
                );
                assert!(
                    !c.trim_start_matches(':').trim().is_empty(),
                    "{what}: 空のコメントフレーム"
                );
            }
            _ => seen_payload = true,
        }
    }
    n
}

// ---------------------------------------------------------------------------
// Anthropic SSE
// ---------------------------------------------------------------------------

fn anthropic_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn anthropic_nonstream_text(resp: &Resp) -> String {
    let v: Value = serde_json::from_str(resp.text()).expect("非ストリーム JSON");
    let content = v["content"].as_array().expect("content 配列");
    content
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().unwrap_or_default())
        .collect()
}

fn anthropic_stream_text(frames: &[SseFrame]) -> String {
    let mut text = String::new();
    for v in sse_payloads(frames) {
        if v["type"] == "content_block_delta" {
            assert_eq!(
                v["delta"]["type"], "text_delta",
                "テキスト以外の delta が混ざった: {v}"
            );
            text.push_str(
                v["delta"]["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("text_delta に text が無い: {v}")),
            );
        }
    }
    text
}

#[tokio::test]
async fn anthropic_sse_multibyte_split_framing_and_parity() {
    // 非ストリーム (別 app。ScriptModel は単一セッション専用のため作り直す)
    let ns_app = script_app(split_script());
    let ns = call(&ns_app, "/v1/messages", &anthropic_body(false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    assert_no_replacement(&ns, "anthropic non-stream");
    let ns_text = anthropic_nonstream_text(&ns);
    assert_eq!(ns_text, EXPECTED, "非ストリーム本文が期待値と違う");

    // ストリーム
    let app = script_app(split_script());
    let r = call(&app, "/v1/messages", &anthropic_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        r.ctype
    );
    assert_no_replacement(&r, "anthropic stream");
    let frames = sse_frames(r.text(), "anthropic");
    let text = anthropic_stream_text(&frames);
    assert_eq!(text, EXPECTED, "ストリーム本文が期待値と違う");
    assert_eq!(text, ns_text, "stream と non-stream の本文が違う");

    // イベント順序: message_start → content_block_start → delta* →
    // content_block_stop → message_delta → message_stop。ping は許容。
    let payloads = sse_payloads(&frames);
    let types: Vec<&str> = payloads
        .iter()
        .map(|v| v["type"].as_str().expect("type 文字列"))
        .collect();
    assert_eq!(types.first().copied(), Some("message_start"), "{types:?}");
    assert_eq!(types.last().copied(), Some("message_stop"), "{types:?}");
    let non_ping: Vec<&str> = types.iter().copied().filter(|t| *t != "ping").collect();
    assert_eq!(
        non_ping.first().copied(),
        Some("message_start"),
        "{non_ping:?}"
    );
    assert_eq!(
        non_ping.last().copied(),
        Some("message_stop"),
        "{non_ping:?}"
    );
    let start = non_ping
        .iter()
        .position(|t| *t == "content_block_start")
        .unwrap();
    let stop = non_ping
        .iter()
        .position(|t| *t == "content_block_stop")
        .unwrap();
    let mdelta = non_ping.iter().position(|t| *t == "message_delta").unwrap();
    let mstop = non_ping.iter().position(|t| *t == "message_stop").unwrap();
    assert!(
        start < stop && stop < mdelta && mdelta < mstop,
        "{non_ping:?}"
    );

    // スケジューラの ping データフレームは JSON オブジェクトで 1 回。
    let pings = payloads.iter().filter(|v| v["type"] == "ping").count();
    assert_eq!(
        pings, 1,
        "Anthropic の ping データフレームが 1 回でない: {types:?}"
    );
    // 高速生成では axum の keep-alive コメントは出ない (出てもフレーム境界のみ)。
    assert_comments_only_between_frames(&frames, "anthropic");
}

// ---------------------------------------------------------------------------
// OpenAI SSE
// ---------------------------------------------------------------------------

fn openai_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

fn openai_nonstream_text(resp: &Resp) -> String {
    let v: Value = serde_json::from_str(resp.text()).expect("非ストリーム JSON");
    v["choices"][0]["message"]["content"]
        .as_str()
        .expect("choices[0].message.content")
        .to_string()
}

#[tokio::test]
async fn openai_sse_multibyte_split_framing_and_parity() {
    let ns_app = script_app(split_script());
    let ns = call(&ns_app, "/v1/chat/completions", &openai_body(false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    assert_no_replacement(&ns, "openai non-stream");
    let ns_text = openai_nonstream_text(&ns);
    assert_eq!(ns_text, EXPECTED, "非ストリーム本文が期待値と違う");

    let app = script_app(split_script());
    let r = call(&app, "/v1/chat/completions", &openai_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type が SSE でない: {}",
        r.ctype
    );
    assert_no_replacement(&r, "openai stream");
    let frames = sse_frames(r.text(), "openai");

    // 終端は data: [DONE] 1 回だけ。
    let mut text = String::new();
    let mut done = 0usize;
    let mut finish = 0usize;
    let mut last_data: Option<&Value> = None;
    for f in &frames {
        match f {
            SseFrame::Comment(_) => continue,
            SseFrame::Event { .. } => panic!("OpenAI SSE に event: 行が混ざった: {f:?}"),
            SseFrame::Done => {
                done += 1;
                assert!(
                    last_data.is_some(),
                    "[DONE] が最初のデータフレーム (本文が無い)"
                );
                continue;
            }
            SseFrame::Data(v) => {
                assert!(done == 0, "[DONE] の後にデータフレーム");
                last_data = Some(v);
                if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(t);
                }
                if v["choices"][0]["finish_reason"].is_string() {
                    finish += 1;
                }
            }
        }
    }
    assert_eq!(done, 1, "[DONE] が 1 回でない: {done}");
    assert_eq!(finish, 1, "finish_reason 非 null が 1 個でない: {finish}");
    assert_eq!(text, EXPECTED, "ストリーム本文が期待値と違う");
    assert_eq!(text, ns_text, "stream と non-stream の本文が違う");

    // [DONE] は必ず最後のデータフレーム。
    assert!(
        matches!(frames.last(), Some(SseFrame::Done)),
        "最後のフレームが [DONE] でない: {:?}",
        frames.last()
    );
    assert_comments_only_between_frames(&frames, "openai");
}

// ---------------------------------------------------------------------------
// Ollama NDJSON
// ---------------------------------------------------------------------------

fn ollama_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"temperature": 0.0, "num_predict": 64},
    })
}

#[tokio::test]
async fn ollama_ndjson_multibyte_split_framing_and_parity() {
    let ns_app = script_app(split_script());
    let ns = call(&ns_app, "/api/chat", &ollama_body(false)).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    assert_no_replacement(&ns, "ollama non-stream");
    let ns_json: Value = serde_json::from_str(ns.text()).expect("非ストリーム JSON");
    let ns_text = ns_json["message"]["content"]
        .as_str()
        .expect("message.content")
        .to_string();
    assert_eq!(ns_text, EXPECTED, "非ストリーム本文が期待値と違う");
    assert_eq!(ns_json["done"], true);

    let app = script_app(split_script());
    let r = call(&app, "/api/chat", &ollama_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("application/x-ndjson"),
        "content-type が NDJSON でない: {}",
        r.ctype
    );
    assert_no_replacement(&r, "ollama stream");
    let text = r.text();
    assert!(
        text.ends_with('\n'),
        "NDJSON が改行で終わっていない: {:?}",
        &text[text.len().saturating_sub(40)..]
    );
    assert!(!text.contains('\r'), "NDJSON に CR が含まれる");

    let mut body = String::new();
    let mut done = 0usize;
    let mut done_at = None;
    for (i, line) in text.lines().enumerate() {
        assert!(!line.is_empty(), "空の NDJSON 行 (index {i})");
        // 1 行 1 JSON。パースに失敗する行 = フレームが分割されている。
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("NDJSON 行 {i} が JSON でない ({e}): {line:?}"));
        assert_eq!(v["model"], "denno-test", "行 {i}: model が違う");
        if v["done"] == true {
            done += 1;
            done_at = Some(i);
            assert_eq!(
                v["message"]["content"], "",
                "最終行の content が空でない: {v}"
            );
            continue;
        }
        assert!(
            done == 0,
            "done: true の後にデータ行がある (index {i}): {line}"
        );
        assert_eq!(v["done"], false, "行 {i}: done が false でない");
        body.push_str(
            v["message"]["content"]
                .as_str()
                .unwrap_or_else(|| panic!("行 {i}: message.content が文字列でない")),
        );
    }
    assert_eq!(done, 1, "done: true が 1 回でない: {done}");
    assert_eq!(
        done_at,
        Some(text.lines().count() - 1),
        "done: true が最終行でない"
    );
    assert_eq!(body, EXPECTED, "ストリーム本文が期待値と違う");
    assert_eq!(body, ns_text, "stream と non-stream の本文が違う");
}

// ---------------------------------------------------------------------------
// keep-alive とフラッシュ順序 (prefill 2.5 秒遅延でコメント ping を発火)
// ---------------------------------------------------------------------------

/// prefill 遅延中に keep-alive が入っても、イベント列とフレーム境界が壊れず、
/// 本文が期待値のままであることを見る (Anthropic)。
#[tokio::test]
async fn anthropic_keepalive_interleaves_only_between_frames() {
    let app = delayed_app(split_script(), Duration::from_millis(2500));
    let r = call(&app, "/v1/messages", &anthropic_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_replacement(&r, "anthropic keep-alive");
    let frames = sse_frames(r.text(), "anthropic keep-alive");
    let comments = assert_comments_only_between_frames(&frames, "anthropic keep-alive");
    assert!(
        comments >= 1,
        "keep-alive コメントが発火していない (2.5 秒の prefill 遅延で 1 回は出るはず)"
    );
    let text = anthropic_stream_text(&frames);
    assert_eq!(text, EXPECTED, "keep-alive 混在時に本文が変わった");
    let payloads = sse_payloads(&frames);
    let types: Vec<&str> = payloads
        .iter()
        .map(|v| v["type"].as_str().expect("type 文字列"))
        .collect();
    assert_eq!(types.first().copied(), Some("message_start"), "{types:?}");
    assert_eq!(types.last().copied(), Some("message_stop"), "{types:?}");
}

/// OpenAI でも同じ (keep-alive は `: ping` コメント行で、data フレームを割らない)。
#[tokio::test]
async fn openai_keepalive_interleaves_only_between_frames() {
    let app = delayed_app(split_script(), Duration::from_millis(2500));
    let r = call(&app, "/v1/chat/completions", &openai_body(true)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_replacement(&r, "openai keep-alive");
    let frames = sse_frames(r.text(), "openai keep-alive");
    let comments = assert_comments_only_between_frames(&frames, "openai keep-alive");
    assert!(
        comments >= 1,
        "keep-alive コメントが発火していない (2.5 秒の prefill 遅延で 1 回は出るはず)"
    );
    let mut text = String::new();
    for v in sse_payloads(&frames) {
        if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
            text.push_str(t);
        }
    }
    assert_eq!(text, EXPECTED, "keep-alive 混在時に本文が変わった");
    assert!(
        matches!(frames.last(), Some(SseFrame::Done)),
        "最後のフレームが [DONE] でない: {:?}",
        frames.last()
    );
}
