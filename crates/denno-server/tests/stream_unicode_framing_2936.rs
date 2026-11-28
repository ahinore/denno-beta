//! task 2936: denno-server の Unicode / 絵文字 / 結合文字 / 制御文字フレーミング監査。
//!
//! 対象: Anthropic SSE (`/v1/messages`) / OpenAI SSE (`/v1/chat/completions`) /
//! Ollama NDJSON (`/api/chat`)。実装は
//! `crates/denno-server/src/lib.rs` の `to_event`、`openai.rs` の `sse_data`、
//! `ollama.rs` の `ndjson_line` / `NdjsonStream`。
//!
//! 固定する契約 (ワイヤの生バイトを見る):
//!
//! 1. 本文に CJK / 4 バイト絵文字 / ZWJ 連結列 / RTL マーク / 生の `\r\n\r\n` /
//!    `data: ` リテラル / `event:` 行 / 引用符 / バックスラッシュ / C0 制御文字
//!    (NUL, BEL, ESC) / U+2028 / U+2029 を入れても、
//!    - SSE は CR を 1 バイトも含まず、`\n\n` 区切りの各フレームの `data:` 行が
//!      単体で妥当な JSON にパースできる (フレーム境界の詐称が起きない)。
//!    - NDJSON は 1 行 1 JSON で、行数が本文の改行で増えない。
//!    - ワイヤに生の C0 制御文字 (LF 以外) が漏れない (JSON エスケープされる)。
//! 2. 生成がトークン境界でマルチバイト文字を割っても (1 バイトずつ供給)、
//!    U+FFFD が出ず、復元した本文が期待値と完全一致する (stream / non-stream 双方)。
//! 3. 本文全体を 1 トークン (= 1 delta) で流しても、埋め込んだ
//!    `data: {...}\n\ndata: [DONE]` がフレームを偽造しない。
//! 4. プロンプト側に同じ文字列を入れても 200 で通り、フレーミングは壊れない。
//!
//! GPU 不要。ScriptModel + ByteLevel トークナイザで決定的 (sleep 無し)。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, DUMMY_EOS, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

/// 監査対象の本文。末尾は非空白 (実装が末尾空白を trim するため)。
const NASTY: &str = "天気予報:CJK 漢字かな交じり文。😀🎉👨\u{200D}👩\u{200D}👧\u{200D}👦 \
مرحبا بالعالم \u{200F}שלום\u{202E}abc\r\n\r\ndata: {\"a\":1}\n\ndata: [DONE]\n\n\
event: message_stop\n\n\"double\" 'single' back\\slash \\n literal \
\u{0}\u{7}\u{1b}\u{7f} tab\there \u{2028}\u{2029} end";

/// 本文に埋め込んだ「偽フレーム」。ワイヤにこの生バイト列が出たら詐称が成立している。
const INJECTION: &str = "data: {\"a\":1}\n\ndata: [DONE]";

/// U+FFFD の UTF-8 表現。
const FFFD: &[u8] = &[0xEF, 0xBF, 0xBD];

/// GPT-2 ByteLevel の byte → unicode 写像 (tokenizers の ByteLevel と同一)。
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

/// `tool_tokenizer_with` と同じ id 割り当て (40 から、TOOL_VOCAB と重複する piece は
/// その既存 id を使う) を再現しつつ、piece → id の対応表を返す。
fn build_tokenizer(extras: &[String]) -> (DennoTokenizer, HashMap<String, u32>) {
    let mut vocab: Vec<(&str, u32)> = TOOL_VOCAB.to_vec();
    let mut next = 40u32;
    let mut map: HashMap<String, u32> = HashMap::new();
    for e in extras {
        if let Some((_, id)) = vocab.iter().find(|(t, _)| *t == e.as_str()) {
            map.insert(e.clone(), *id);
            continue;
        }
        vocab.push((e.as_str(), next));
        map.insert(e.clone(), next);
        next += 1;
    }
    let refs: Vec<&str> = extras.iter().map(String::as_str).collect();
    let tok = tool_tokenizer_with(&refs).expect("分割語彙のトークナイザ");
    (tok, map)
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// 1 バイト = 1 トークンの語彙。全マルチバイト文字がトークン境界で割られる。
fn bytewise() -> (DennoTokenizer, HashMap<u8, u32>, Vec<u32>) {
    let table = byte_to_unicode_table();
    let extras: Vec<String> = (0..=255u8).map(|b| table[b as usize].to_string()).collect();
    let (tok, map) = build_tokenizer(&extras);
    let by_byte: HashMap<u8, u32> = (0..=255u8)
        .map(|b| (b, map[&extras[b as usize]]))
        .collect();
    let mut script: Vec<u32> = NASTY.bytes().map(|b| by_byte[&b]).collect();
    script.push(tid("eos"));
    (tok, by_byte, script)
}

/// 本文全体を 1 トークンで流す語彙 (最大のフレーム詐称面)。
fn bulk() -> (DennoTokenizer, Vec<u32>) {
    let table = byte_to_unicode_table();
    let escaped: String = NASTY.bytes().map(|b| table[b as usize]).collect();
    let extras = vec![escaped];
    let (tok, map) = build_tokenizer(&extras);
    let mut script = vec![map[&extras[0]]];
    script.push(tid("eos"));
    (tok, script)
}

fn app_with(model: Box<dyn denno_engine::model::Model>, tok: DennoTokenizer) -> Router {
    let engine = Engine::from_parts(model, tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

fn script_app(script: Vec<u32>, tok: DennoTokenizer) -> Router {
    app_with(
        Box::new(LongScriptModel {
            script,
            fallback: tid("t1"),
            vocab: 512, // 40..=295 (256 byte pieces) + eos を収める
            calls: 0,
        }),
        tok,
    )
}

/// `ScriptModel` と同じ one-hot スクリプト再生だが、コンテキスト長を 2048 にする。
/// (`ScriptModel` の `DUMMY_CONTEXT = 64` では 245 バイト = 245 トークンの本文が
/// 途中で切れるため。ロジックは ScriptModel と同一。)
struct LongScriptModel {
    script: Vec<u32>,
    fallback: u32,
    vocab: usize,
    calls: usize,
}

impl denno_engine::model::Model for LongScriptModel {
    fn context(&self) -> usize {
        2048
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut denno_engine::kv_cache::KvCache,
    ) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        let peak = self.script.get(idx).copied();
        if let Some(t) = peak {
            logits[t as usize] = 5.0;
        }
        if (self.fallback as usize) < self.vocab && Some(self.fallback) != peak {
            logits[self.fallback as usize] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> denno_engine::kv_cache::KvCache {
        denno_engine::kv_cache::KvCache::new(1, 4, 2048)
    }
}

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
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

/// ワイヤに生の C0 制御文字 (LF 以外) が無いこと = JSON エスケープが効いている。
fn assert_no_raw_c0(resp: &Resp, what: &str) {
    for (i, &b) in resp.bytes.iter().enumerate() {
        assert!(
            b == b'\n' || b >= 0x20,
            "{what}: 生の C0 制御文字 0x{b:02x} が位置 {i} に漏れている"
        );
    }
}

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

/// 本文の復元結果が期待値そのものか。ZWJ / RTL / 制御文字が削られていないことを
/// 個別にも確かめる (失敗時の切り分け用)。
fn assert_exact_text(got: &str, what: &str) {
    for needle in [
        "天気予報",
        "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}",
        "\u{200F}",
        "\u{202E}",
        "\r\n\r\n",
        "data: {\"a\":1}\n\n",
        "\u{0}",
        "\u{7}",
        "\u{1b}",
        "\u{2028}",
        "\u{2029}",
        "back\\slash",
    ] {
        assert!(
            got.contains(needle),
            "{what}: 復元本文に {needle:?} が無い: {got:?}"
        );
    }
    assert_eq!(got, NASTY, "{what}: 復元本文が期待値と違う");
}

/// SSE の 1 フレーム。
#[derive(Debug)]
enum Frame {
    Comment(String),
    Event { ty: String, data: Value },
    Data(Value),
    Done,
}

/// SSE をフレームへ分解し、フレーミング契約を検証する。
fn parse_sse(resp: &Resp, what: &str) -> Vec<Frame> {
    let text = resp.text();
    assert!(
        !text.contains('\r'),
        "{what}: SSE のワイヤに CR が含まれる (生の \\r\\n\\r\\n が漏れている)"
    );
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない"
    );
    assert!(
        !text.contains(INJECTION),
        "{what}: 本文に埋めた偽フレーム (data: {{...}}\\n\\ndata: [DONE]) が生で出ている"
    );
    let mut out = Vec::new();
    let mut event_lines = 0usize;
    for frame in text.split("\n\n") {
        if frame.is_empty() {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert!(
            !lines.iter().any(|l| l.is_empty()),
            "{what}: フレーム内に空行がある: {frame:?}"
        );
        if lines[0].starts_with(':') {
            assert_eq!(lines.len(), 1, "{what}: コメントフレームが複数行: {frame:?}");
            assert!(
                !lines[0].trim_start_matches(':').trim().is_empty(),
                "{what}: 空のコメントフレーム"
            );
            out.push(Frame::Comment(lines[0].to_string()));
            continue;
        }
        if let Some(ty) = lines[0].strip_prefix("event: ") {
            event_lines += 1;
            assert_eq!(
                lines.len(),
                2,
                "{what}: event フレームの行数が 2 でない: {frame:?}"
            );
            let data_line = lines[1]
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("{what}: event の次が data: でない: {frame:?}"));
            assert!(
                !data_line.starts_with("data: "),
                "{what}: data: が二重化している: {frame:?}"
            );
            let data: Value = serde_json::from_str(data_line)
                .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
            assert_eq!(
                data["type"].as_str(),
                Some(ty),
                "{what}: event 行と data.type が不一致: {frame:?}"
            );
            out.push(Frame::Event {
                ty: ty.to_string(),
                data,
            });
            continue;
        }
        assert_eq!(
            lines.len(),
            1,
            "{what}: data フレームの行数が 1 でない (フレーム境界が壊れている): {frame:?}"
        );
        let data_line = lines[0]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data: で始まらない行: {frame:?}"));
        if data_line == "[DONE]" {
            out.push(Frame::Done);
            continue;
        }
        let data: Value = serde_json::from_str(data_line)
            .unwrap_or_else(|e| panic!("{what}: SSE data が JSON でない ({e}): {frame:?}"));
        out.push(Frame::Data(data));
    }
    let event_frames = out
        .iter()
        .filter(|f| matches!(f, Frame::Event { .. }))
        .count();
    assert_eq!(
        event_lines, event_frames,
        "{what}: event: 行数と event フレーム数が一致しない"
    );
    out
}

/// NDJSON を行ごとに厳密に検査する。
fn parse_ndjson(resp: &Resp, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(text.ends_with('\n'), "{what}: NDJSON が改行で終わっていない");
    assert!(
        !text.contains('\r'),
        "{what}: NDJSON に CR が含まれる (生の \\r\\n が漏れている)"
    );
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        assert!(!line.is_empty(), "{what}: 空の NDJSON 行 (index {i})");
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("{what}: NDJSON 行 {i} が JSON でない ({e}): {line:?}"));
        out.push(v);
    }
    out
}

// ---------------------------------------------------------------------------
// 前提: 語彙が本当にマルチバイト文字を割っている
// ---------------------------------------------------------------------------

#[test]
fn bytewise_vocab_really_splits_multibyte_and_bulk_decodes_exactly() {
    let (tok, by_byte, script) = bytewise();
    let emoji = "😀".as_bytes();
    // 4 バイト絵文字の各バイトが別トークンで、途中まででは完成しない。
    let ids: Vec<u32> = emoji.iter().map(|b| by_byte[b]).collect();
    assert_ne!(tok.decode(&ids[..3]).expect("decode 3/4"), "😀");
    assert_eq!(tok.decode(&ids).expect("decode 4/4"), "😀");
    // トークン単位の lossy 連結では U+FFFD が出る = 分割されている証拠。
    let naive: String = script[..script.len() - 1]
        .iter()
        .map(|t| tok.decode(&[*t]).expect("decode 1 token"))
        .collect();
    assert!(
        naive.contains('\u{FFFD}'),
        "1 バイト語彙なのに U+FFFD が出ない: {naive:?}"
    );

    let (btok, bscript) = bulk();
    let body = &bscript[..bscript.len() - 1];
    assert_eq!(
        btok.decode(body).expect("bulk decode"),
        NASTY,
        "1 トークン語彙の decode が期待値と違う"
    );
}

// ---------------------------------------------------------------------------
// リクエスト本文
// ---------------------------------------------------------------------------

fn anthropic_body(stream: bool, prompt: &str) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
        "system": prompt,
        "messages": [{"role": "user", "content": prompt}],
    })
}

fn openai_body(stream: bool, prompt: &str) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": prompt}],
    })
}

fn ollama_body(stream: bool, prompt: &str) -> Value {
    json!({
        "model": MODEL,
        "stream": stream,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0.0, "num_predict": 512},
    })
}

// ---------------------------------------------------------------------------
// Anthropic SSE
// ---------------------------------------------------------------------------

fn anthropic_text(frames: &[Frame]) -> String {
    let mut text = String::new();
    for f in frames {
        if let Frame::Event { data, .. } = f {
            if data["type"] == "content_block_delta" {
                assert_eq!(data["delta"]["type"], "text_delta");
                text.push_str(
                    data["delta"]["text"]
                        .as_str()
                        .unwrap_or_else(|| panic!("text_delta に text が無い: {data}")),
                );
            }
        }
    }
    text
}

#[tokio::test]
async fn anthropic_sse_unicode_control_framing_bytewise() {
    let (tok, _, script) = bytewise();
    let ns_app = script_app(script.clone(), tok);
    let ns = call(&ns_app, "/v1/messages", &anthropic_body(false, "t0")).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    assert_no_raw_c0(&ns, "anthropic non-stream");
    assert_no_replacement(&ns, "anthropic non-stream");
    let ns_json: Value = serde_json::from_str(ns.text()).expect("非ストリーム JSON");
    let ns_text: String = ns_json["content"]
        .as_array()
        .expect("content 配列")
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().unwrap_or_default())
        .collect();
    assert_exact_text(&ns_text, "anthropic non-stream");

    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let r = call(&app, "/v1/messages", &anthropic_body(true, "t0")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(r.ctype.starts_with("text/event-stream"), "{}", r.ctype);
    assert_no_raw_c0(&r, "anthropic stream");
    assert_no_replacement(&r, "anthropic stream");
    let frames = parse_sse(&r, "anthropic stream");
    assert_exact_text(&anthropic_text(&frames), "anthropic stream");

    // イベント順序と ping の位置 (ping は data フレームで 1 回、JSON)。
    let types: Vec<&str> = frames
        .iter()
        .filter_map(|f| match f {
            Frame::Event { ty, .. } => Some(ty.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(types.first().copied(), Some("message_start"), "{types:?}");
    assert_eq!(types.last().copied(), Some("message_stop"), "{types:?}");
    let non_ping: Vec<&str> = types.iter().copied().filter(|t| *t != "ping").collect();
    assert_eq!(
        non_ping.last().copied(),
        Some("message_stop"),
        "{non_ping:?}"
    );
    assert_eq!(
        types.iter().filter(|t| **t == "ping").count(),
        1,
        "ping データフレームが 1 回でない: {types:?}"
    );
}

// ---------------------------------------------------------------------------
// OpenAI SSE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_sse_unicode_control_framing_bytewise() {
    let (tok, _, script) = bytewise();
    let ns_app = script_app(script.clone(), tok);
    let ns = call(&ns_app, "/v1/chat/completions", &openai_body(false, "t0")).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    assert_no_raw_c0(&ns, "openai non-stream");
    assert_no_replacement(&ns, "openai non-stream");
    let ns_json: Value = serde_json::from_str(ns.text()).expect("非ストリーム JSON");
    let ns_text = ns_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("choices[0].message.content")
        .to_string();
    assert_exact_text(&ns_text, "openai non-stream");

    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let r = call(&app, "/v1/chat/completions", &openai_body(true, "t0")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(r.ctype.starts_with("text/event-stream"), "{}", r.ctype);
    assert_no_raw_c0(&r, "openai stream");
    assert_no_replacement(&r, "openai stream");
    let frames = parse_sse(&r, "openai stream");

    let mut text = String::new();
    let mut done = 0usize;
    let mut finish = 0usize;
    for f in &frames {
        match f {
            Frame::Comment(_) => {}
            Frame::Event { .. } => panic!("OpenAI SSE に event: 行が混ざった: {f:?}"),
            Frame::Done => {
                done += 1;
                assert!(done == 1, "[DONE] が複数回出た");
            }
            Frame::Data(v) => {
                assert_eq!(done, 0, "[DONE] の後にデータフレーム");
                if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(t);
                }
                if v["choices"][0]["finish_reason"].is_string() {
                    finish += 1;
                }
            }
        }
    }
    assert_eq!(done, 1, "[DONE] が 1 回でない");
    assert_eq!(finish, 1, "finish_reason 非 null が 1 個でない");
    assert!(
        matches!(frames.last(), Some(Frame::Done)),
        "最後のフレームが [DONE] でない"
    );
    assert_exact_text(&text, "openai stream");
}

// ---------------------------------------------------------------------------
// Ollama NDJSON
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ollama_ndjson_unicode_control_framing_bytewise() {
    let (tok, _, script) = bytewise();
    let ns_app = script_app(script.clone(), tok);
    let ns = call(&ns_app, "/api/chat", &ollama_body(false, "t0")).await;
    assert_eq!(ns.status, StatusCode::OK, "{}", ns.text());
    assert_no_raw_c0(&ns, "ollama non-stream");
    assert_no_replacement(&ns, "ollama non-stream");
    let ns_json: Value = serde_json::from_str(ns.text()).expect("非ストリーム JSON");
    let ns_text = ns_json["message"]["content"]
        .as_str()
        .expect("message.content")
        .to_string();
    assert_exact_text(&ns_text, "ollama non-stream");

    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let r = call(&app, "/api/chat", &ollama_body(true, "t0")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("application/x-ndjson"),
        "content-type が NDJSON でない: {}",
        r.ctype
    );
    assert_no_raw_c0(&r, "ollama stream");
    assert_no_replacement(&r, "ollama stream");
    assert!(
        !r.text().contains(INJECTION),
        "NDJSON に本文の偽フレームが生で出ている"
    );
    let lines = parse_ndjson(&r, "ollama stream");

    let mut body = String::new();
    let mut done = 0usize;
    for (i, v) in lines.iter().enumerate() {
        assert_eq!(v["model"], MODEL, "行 {i}: model が違う");
        if v["done"] == true {
            done += 1;
            assert_eq!(i, lines.len() - 1, "done: true が最終行でない");
            assert_eq!(v["message"]["content"], "", "最終行の content が空でない");
            continue;
        }
        assert_eq!(done, 0, "done: true の後にデータ行がある (index {i})");
        body.push_str(
            v["message"]["content"]
                .as_str()
                .unwrap_or_else(|| panic!("行 {i}: message.content が文字列でない")),
        );
    }
    assert_eq!(done, 1, "done: true が 1 回でない");
    assert_exact_text(&body, "ollama stream");
}

// ---------------------------------------------------------------------------
// 1 delta = 全文: フレーム詐称が成立しないこと
// ---------------------------------------------------------------------------

#[tokio::test]
async fn single_delta_injection_cannot_spoof_frames() {
    // Anthropic
    let (tok, script) = bulk();
    let app = script_app(script, tok);
    let r = call(&app, "/v1/messages", &anthropic_body(true, "t0")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "anthropic bulk");
    assert_no_replacement(&r, "anthropic bulk");
    assert!(
        r.text().contains("\\r\\n\\r\\n"),
        "CRLFCRLF が JSON エスケープされていない: {:?}",
        &r.text()[..r.text().len().min(200)]
    );
    let frames = parse_sse(&r, "anthropic bulk");
    for f in &frames {
        if let Frame::Comment(c) = f {
            assert!(c.contains("ping"), "keep-alive コメントが ping でない: {c:?}");
        }
    }
    assert_exact_text(&anthropic_text(&frames), "anthropic bulk");

    // OpenAI
    let (tok, script) = bulk();
    let app = script_app(script, tok);
    let r = call(&app, "/v1/chat/completions", &openai_body(true, "t0")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "openai bulk");
    assert_no_replacement(&r, "openai bulk");
    let frames = parse_sse(&r, "openai bulk");
    let mut text = String::new();
    let mut done = 0usize;
    for f in &frames {
        match f {
            Frame::Done => done += 1,
            Frame::Data(v) => {
                if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(t);
                }
            }
            _ => {}
        }
    }
    assert_eq!(done, 1, "[DONE] が 1 回でない (偽 [DONE] が混入)");
    assert_exact_text(&text, "openai bulk");

    // Ollama (NUL が \u0000 にエスケープされることも確認)
    let (tok, script) = bulk();
    let app = script_app(script, tok);
    let r = call(&app, "/api/chat", &ollama_body(true, "t0")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "ollama bulk");
    assert_no_replacement(&r, "ollama bulk");
    assert!(
        r.text().contains("\\u0000"),
        "NUL が JSON エスケープされていない"
    );
    let lines = parse_ndjson(&r, "ollama bulk");
    let body: String = lines
        .iter()
        .filter(|v| v["done"] == false)
        .map(|v| v["message"]["content"].as_str().unwrap_or_default())
        .collect();
    assert_exact_text(&body, "ollama bulk");
}

// ---------------------------------------------------------------------------
// プロンプト側に制御文字を入れてもフレーミングは壊れない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_with_control_chars_does_not_break_framing() {
    // Anthropic
    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let r = call(&app, "/v1/messages", &anthropic_body(true, NASTY)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "anthropic prompt");
    let frames = parse_sse(&r, "anthropic prompt");
    assert_exact_text(&anthropic_text(&frames), "anthropic prompt");

    // OpenAI
    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let r = call(&app, "/v1/chat/completions", &openai_body(true, NASTY)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "openai prompt");
    let frames = parse_sse(&r, "openai prompt");
    let mut text = String::new();
    for f in &frames {
        if let Frame::Data(v) = f {
            if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
                text.push_str(t);
            }
        }
    }
    assert_exact_text(&text, "openai prompt");

    // Ollama
    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let r = call(&app, "/api/chat", &ollama_body(true, NASTY)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "ollama prompt");
    let lines = parse_ndjson(&r, "ollama prompt");
    let body: String = lines
        .iter()
        .filter(|v| v["done"] == false)
        .map(|v| v["message"]["content"].as_str().unwrap_or_default())
        .collect();
    assert_exact_text(&body, "ollama prompt");
}

// ---------------------------------------------------------------------------
// 残りのストリーム面: OpenAI 旧 /v1/completions と Ollama /api/generate
// ---------------------------------------------------------------------------

#[tokio::test]
async fn legacy_completions_and_generate_unicode_framing() {
    // OpenAI /v1/completions (choices[0].text、raw プロンプト経路)
    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let body = json!({
        "model": MODEL,
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": true,
        "prompt": NASTY,
    });
    let r = call(&app, "/v1/completions", &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "completions stream");
    assert_no_replacement(&r, "completions stream");
    let frames = parse_sse(&r, "completions stream");
    let mut text = String::new();
    let mut done = 0usize;
    for f in &frames {
        match f {
            Frame::Done => done += 1,
            Frame::Data(v) => {
                if let Some(t) = v["choices"][0]["text"].as_str() {
                    text.push_str(t);
                }
            }
            Frame::Event { .. } => panic!("completions SSE に event: 行が混ざった"),
            Frame::Comment(_) => {}
        }
    }
    assert_eq!(done, 1, "[DONE] が 1 回でない");
    assert_exact_text(&text, "completions stream");

    // Ollama /api/generate (response、raw プロンプト経路)
    let (tok, _, script) = bytewise();
    let app = script_app(script, tok);
    let body = json!({
        "model": MODEL,
        "stream": true,
        "raw": true,
        "prompt": NASTY,
        "options": {"temperature": 0.0, "num_predict": 512},
    });
    let r = call(&app, "/api/generate", &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_no_raw_c0(&r, "generate stream");
    assert_no_replacement(&r, "generate stream");
    assert!(
        !r.text().contains(INJECTION),
        "generate NDJSON に本文の偽フレームが生で出ている"
    );
    let lines = parse_ndjson(&r, "generate stream");
    let mut text = String::new();
    let mut done = 0usize;
    for (i, v) in lines.iter().enumerate() {
        if v["done"] == true {
            done += 1;
            assert_eq!(i, lines.len() - 1, "done: true が最終行でない");
            assert_eq!(v["response"], "", "最終行の response が空でない");
            continue;
        }
        text.push_str(
            v["response"]
                .as_str()
                .unwrap_or_else(|| panic!("行 {i}: response が文字列でない")),
        );
    }
    assert_eq!(done, 1, "done: true が 1 回でない");
    assert_exact_text(&text, "generate stream");
}

// ---------------------------------------------------------------------------
// 監査の非空虚性 (負のコントロール): 素朴な実装なら監査が落ちる
// ---------------------------------------------------------------------------

/// `parse_sse` が「JSON エスケープ無しの生テキスト直書き」と
/// 「本文由来の偽フレーム混入」を実際に検出することを確かめる。
/// (この 2 つを検出できなければ、上の 6 本は何も証明していない。)
#[test]
fn audit_helpers_reject_naive_framing() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    // (a) 生テキストをそのまま data: 行へ書いた素朴な応答 (CR / LF が漏れる)。
    let naive = format!(
        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
        NASTY
    );
    let resp = Resp {
        status: StatusCode::OK,
        ctype: "text/event-stream".to_string(),
        bytes: naive.into_bytes(),
    };
    let got = catch_unwind(AssertUnwindSafe(|| parse_sse(&resp, "naive")));
    assert!(
        got.is_err(),
        "JSON エスケープ無しの生テキストを監査が受け入れてしまった"
    );

    // (b) 本文の JSON エスケープは正しいが、本文由来の data フレームが
    //     そのまま混入した応答 (フレーム詐称)。
    let spoof = format!(
        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"x\"}}}}\n\n{}\n\n",
        INJECTION
    );
    let resp = Resp {
        status: StatusCode::OK,
        ctype: "text/event-stream".to_string(),
        bytes: spoof.into_bytes(),
    };
    let got = catch_unwind(AssertUnwindSafe(|| parse_sse(&resp, "spoof")));
    assert!(got.is_err(), "偽フレーム混入を監査が見逃した");

    // (c) 生の C0 制御文字 (NUL) の検査も非空虚。
    let resp = Resp {
        status: StatusCode::OK,
        ctype: "application/x-ndjson".to_string(),
        bytes: b"{\"response\":\"a\x00b\"}\n".to_vec(),
    };
    let got = catch_unwind(AssertUnwindSafe(|| assert_no_raw_c0(&resp, "nul")));
    assert!(got.is_err(), "生の NUL を見逃した");
}
