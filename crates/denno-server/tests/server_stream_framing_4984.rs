//! task 4984: denno-server の OpenAI / Anthropic / Ollama ストリーミング
//! (SSE / NDJSON) の敵対的 CPU 監査 — フレーミング・UTF-8 分割・usage 会計・
//! finish_reason / stop_reason / done_reason の不変条件。
//!
//! 対象 (すべて `tower::oneshot`、GPU 不使用・決定論):
//! - OpenAI `/v1/chat/completions`, `/v1/completions` (SSE)
//! - Anthropic `/v1/messages` (SSE)
//! - Ollama `/api/chat`, `/api/generate` (NDJSON)
//!
//! 固定する契約:
//! 1. トークンに `\n` / `\r` / `\r\n` / NUL / 制御バイト / `data: [DONE]` /
//!    4 バイト絵文字が入っても、SSE は `data:` 行を分割・注入せず、NDJSON は
//!    1 行 1 JSON を保つ。復元した本文は期待値と完全一致する。
//! 2. 終端フレームは必ず 1 回だけ: OpenAI は最終フレームが `[DONE]`、
//!    Anthropic は `message_stop`、Ollama は `done: true` が最終行。
//! 3. 巨大な単一 delta (200KB) でもフレーミングと JSON が壊れない。
//! 4. ゼロトークン生成 (`max_tokens=0` / 即 EOS)、stop 列ヒット、max-token
//!    打ち切り、tool-call 終了で `finish_reason` / `stop_reason` / `done_reason`
//!    が正しい値になり、終端フレームが必ず出る。
//! 5. usage 会計は単調で `total = prompt + completion`。OpenAI の
//!    `completion_tokens` と Ollama の `eval_count` はストリームで実際に
//!    送出した非空 delta 数と一致する。
//! 6. 生成途中のエンジンエラーは、panic も無言の切断もなく、各プロトコルの
//!    エラーフレームで終わる (OpenAI: error chunk + `[DONE]`、Anthropic:
//!    `event: error` が最終、Ollama: `{"error": ...}` が最終行)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const EOS_ID: u32 = 12;
const CONTEXT: usize = 40_000;
const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";
const ANTHROPIC: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";
const OLLAMA_GEN: &str = "/api/generate";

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

fn vocab_len_of(vocab: &[(String, u32)]) -> usize {
    vocab
        .iter()
        .map(|(_, id)| *id as usize + 2)
        .max()
        .unwrap_or(16)
        .max(EOS_ID as usize + 1)
}

/// script の id 列を 1 forward ごとに 1 個ずつ出力するモデル。
struct ResetScript {
    script: Vec<u32>,
    vocab: usize,
    calls: usize,
}

impl Model for ResetScript {
    fn context(&self) -> usize {
        CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&t) = self.script.get(idx) {
            logits[t as usize] = 5.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

/// 一定トークンを出し続け、`fail_at` 回目の forward (1 起点) で失敗するモデル。
struct FailingModel {
    token: u32,
    vocab: usize,
    fail_at: usize,
    calls: usize,
}

impl Model for FailingModel {
    fn context(&self) -> usize {
        CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let n = self.calls + 1;
        self.calls += 1;
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        if n >= self.fail_at {
            return Err(anyhow::anyhow!(
                "synthetic mid-stream engine failure (task 4984)"
            ));
        }
        let mut logits = vec![0.0f32; self.vocab];
        logits[self.token as usize] = 5.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

fn router_from_model(model: Box<dyn Model>, tok: DennoTokenizer) -> Router {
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

fn router_with_script(script: Vec<u32>, vocab: &[(String, u32)]) -> Router {
    let model = ResetScript {
        script,
        vocab: vocab_len_of(vocab),
        calls: 0,
    };
    router_from_model(Box::new(model), tokenizer(vocab))
}

/// 生の文字列片 (制御バイトを含んでよい) から script を組み、EOS を末尾に足す。
fn app_of(parts: &[&str]) -> Router {
    let bytes: Vec<Vec<u8>> = parts.iter().map(|s| s.as_bytes().to_vec()).collect();
    let (vocab, mut script) = build_vocab(&bytes);
    script.push(EOS_ID);
    router_with_script(script, &vocab)
}

/// EOS だけを出力する (ゼロトークン / 即 stop) Router。
fn zero_token_app() -> Router {
    let (vocab, _) = build_vocab(&[]);
    router_with_script(vec![EOS_ID], &vocab)
}

/// 1 トークンだけ巨大な文字列 (n バイトの 'A') を出して終わる Router。
fn huge_app(n: usize) -> Router {
    let blob = "A".repeat(n);
    let (vocab, mut script) = build_vocab(&[blob.into_bytes()]);
    script.push(EOS_ID);
    router_with_script(script, &vocab)
}

/// 3 トークン出した後に forward が失敗する Router。
fn failing_app() -> Router {
    let (vocab, script) = build_vocab(&[b"x".to_vec()]);
    let model = FailingModel {
        token: script[0],
        vocab: vocab_len_of(&vocab),
        fail_at: 4,
        calls: 0,
    };
    router_from_model(Box::new(model), tokenizer(&vocab))
}

// ---------------------------------------------------------------------------
// HTTP / パーサ
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes).expect("応答が妥当な UTF-8 でない")
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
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

fn openai_body(uri: &str, max_tokens: i64) -> Value {
    match uri {
        OA_CHAT => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": true,
        }),
        OA_CMPL => json!({
            "model": MODEL,
            "prompt": "t0",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": true,
        }),
        other => panic!("unknown uri: {other}"),
    }
}

fn anthropic_body(max_tokens: i64) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
        "stream": true,
    })
}

fn ollama_body(uri: &str, num_predict: i64) -> Value {
    match uri {
        OLLAMA_CHAT => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "options": {"temperature": 0.0, "num_predict": num_predict},
            "stream": true,
        }),
        OLLAMA_GEN => json!({
            "model": MODEL,
            "prompt": "t0",
            "options": {"temperature": 0.0, "num_predict": num_predict},
            "stream": true,
        }),
        other => panic!("unknown uri: {other}"),
    }
}

/// OpenAI SSE を `data:` ペイロード列として返す (厳密)。
fn openai_frames(resp: &Resp, what: &str) -> Vec<String> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE に生 CR が含まれる");
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(lines.len(), 1, "{what}: data フレームが複数行: {frame:?}");
        let line = lines[0];
        for bad in ["event:", "id:", "retry:"] {
            assert!(!line.starts_with(bad), "{what}: 偽の {bad} 行: {line:?}");
        }
        let data = line
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data: で始まらない行: {line:?}"));
        assert!(!data.is_empty(), "{what}: 空の data 行");
        out.push(data.to_string());
    }
    out
}

fn chunks_before_done(frames: &[String], what: &str) -> Vec<Value> {
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{what}: 最終フレームが [DONE] でない: {frames:?}"
    );
    assert_eq!(
        frames.iter().filter(|f| *f == "[DONE]").count(),
        1,
        "{what}: [DONE] がちょうど 1 回でない"
    );
    frames[..frames.len() - 1]
        .iter()
        .map(|f| {
            serde_json::from_str(f)
                .unwrap_or_else(|e| panic!("{what}: data が JSON でない ({e}): {f:?}"))
        })
        .collect()
}

fn anthropic_frames(resp: &Resp, what: &str) -> Vec<(String, Value)> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE に生 CR が含まれる");
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(
            lines.len(),
            2,
            "{what}: event+data の 2 行でない: {frame:?}"
        );
        let ty = lines[0]
            .strip_prefix("event: ")
            .unwrap_or_else(|| panic!("{what}: event 行でない: {frame:?}"))
            .to_string();
        let data_line = lines[1]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data 行でない: {frame:?}"));
        let data: Value = serde_json::from_str(data_line)
            .unwrap_or_else(|e| panic!("{what}: data が JSON でない ({e}): {frame:?}"));
        assert_eq!(
            data["type"].as_str(),
            Some(ty.as_str()),
            "{what}: event 行と data.type が不一致: {frame:?}"
        );
        out.push((ty, data));
    }
    out
}

fn ndjson_lines(resp: &Resp, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: NDJSON に生 CR が含まれる");
    assert!(
        text.ends_with('\n'),
        "{what}: NDJSON が改行で終わっていない"
    );
    assert!(!text.ends_with("\n\n"), "{what}: 末尾に空行がある");
    assert_eq!(
        text.matches('\n').count(),
        text.lines().count(),
        "{what}: 空行が混ざっている: {text:?}"
    );
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            assert!(!line.is_empty(), "{what}: 空の NDJSON 行 (index {i})");
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("{what}: NDJSON 行 {i} が JSON でない ({e}): {line:?}"))
        })
        .collect()
}

fn as_u64(v: &Value, field: &str, what: &str) -> u64 {
    v[field]
        .as_u64()
        .unwrap_or_else(|| panic!("{what}: {field} が非負整数でない: {v}"))
}

// ---------------------------------------------------------------------------
// 1. 敵対的トークン (CR/LF/NUL/ESC/data: [DONE]/絵文字) のフレーミング
// ---------------------------------------------------------------------------

/// 生バイト片: "line1" CR LF CRLF NUL ESC "data: [DONE]" 😀
const ADVERSARIAL_PARTS: &[&str] = &[
    "line1",
    "\r",
    "\n",
    "\r\n",
    "\0",
    "\u{1b}",
    "data: [DONE]",
    "😀",
];
const ADVERSARIAL_EXPECTED: &str = "line1\r\n\r\n\0\u{1b}data: [DONE]😀";

#[tokio::test]
async fn openai_chat_adversarial_framing_and_terminator() {
    let app = app_of(ADVERSARIAL_PARTS);
    let r = post(&app, OA_CHAT, &openai_body(OA_CHAT, 32)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "ctype = {}",
        r.ctype
    );

    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let mut joined = String::new();
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk {i}: {c}");
        if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
            joined.push_str(t);
        }
    }
    assert_eq!(
        joined, ADVERSARIAL_EXPECTED,
        "{OA_CHAT}: 復元本文が一致しない"
    );
    let last = chunks.last().unwrap();
    assert!(
        last["choices"][0]["finish_reason"].is_string(),
        "{OA_CHAT}: 最終 finish_reason: {last}"
    );
}

#[tokio::test]
async fn openai_completions_adversarial_framing_and_terminator() {
    let app = app_of(ADVERSARIAL_PARTS);
    let r = post(&app, OA_CMPL, &openai_body(OA_CMPL, 32)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let chunks = chunks_before_done(&openai_frames(&r, OA_CMPL), OA_CMPL);
    let mut joined = String::new();
    for c in &chunks {
        assert_eq!(c["object"], "text_completion", "{OA_CMPL}: {c}");
        joined.push_str(c["choices"][0]["text"].as_str().unwrap_or(""));
    }
    assert_eq!(
        joined, ADVERSARIAL_EXPECTED,
        "{OA_CMPL}: 復元本文が一致しない"
    );
}

#[tokio::test]
async fn anthropic_adversarial_framing_and_terminator() {
    let app = app_of(ADVERSARIAL_PARTS);
    let r = post(&app, ANTHROPIC, &anthropic_body(32)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let frames = anthropic_frames(&r, ANTHROPIC);
    assert_eq!(
        frames.last().map(|(t, _)| t.as_str()),
        Some("message_stop"),
        "{ANTHROPIC}: 最終が message_stop でない"
    );
    assert_eq!(
        frames.iter().filter(|(t, _)| t == "message_stop").count(),
        1,
        "{ANTHROPIC}: message_stop がちょうど 1 回でない"
    );
    let mut joined = String::new();
    for (ty, v) in &frames {
        if ty == "content_block_delta" {
            joined.push_str(v["delta"]["text"].as_str().unwrap_or(""));
        }
    }
    assert_eq!(
        joined, ADVERSARIAL_EXPECTED,
        "{ANTHROPIC}: 復元本文が一致しない"
    );
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .expect("message_delta が無い");
    assert_eq!(delta.1["delta"]["stop_reason"], "end_turn");
}

#[tokio::test]
async fn ollama_chat_and_generate_adversarial_ndjson() {
    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let app = app_of(ADVERSARIAL_PARTS);
        let r = post(&app, uri, &ollama_body(uri, 32)).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.text());

        let lines = ndjson_lines(&r, uri);
        assert!(lines.len() >= 2, "{uri}: 行が少なすぎる");
        let last = lines.last().unwrap();
        assert_eq!(
            last["done"], true,
            "{uri}: 最終行が done:true でない: {last}"
        );
        assert_eq!(
            lines.iter().filter(|l| l["done"] == true).count(),
            1,
            "{uri}: done:true がちょうど 1 回でない"
        );

        let mut joined = String::new();
        for l in &lines[..lines.len() - 1] {
            assert_eq!(l["done"], false, "{uri}: 中間行が done:false でない: {l}");
            let t = if uri == OLLAMA_CHAT {
                l["message"]["content"].as_str().unwrap_or("")
            } else {
                l["response"].as_str().unwrap_or("")
            };
            joined.push_str(t);
        }
        assert_eq!(joined, ADVERSARIAL_EXPECTED, "{uri}: 復元本文が一致しない");
    }
}

// ---------------------------------------------------------------------------
// 2. マルチバイト UTF-8 を 1 バイトずつ分割した delta 列
// ---------------------------------------------------------------------------

/// 文字列を 1 バイトずつ別トークンにして流す Router。
fn byte_split_app(s: &str) -> Router {
    let parts: Vec<Vec<u8>> = s.as_bytes().iter().map(|b| vec![*b]).collect();
    let (vocab, mut script) = build_vocab(&parts);
    script.push(EOS_ID);
    router_with_script(script, &vocab)
}

#[tokio::test]
async fn utf8_split_across_deltas_round_trips_all_protocols() {
    // 2/3/4 バイト文字 + 改行 + 引用符。トークン境界は全バイト境界。
    const TEXT: &str = "é天😀\n\"x\"";
    const FFFD: &[u8] = &[0xEF, 0xBF, 0xBD];

    // OpenAI chat
    let app = byte_split_app(TEXT);
    let r = post(&app, OA_CHAT, &openai_body(OA_CHAT, 64)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        !r.bytes.windows(3).any(|w| w == FFFD),
        "{OA_CHAT}: U+FFFD が出た"
    );
    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let joined: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(joined, TEXT, "{OA_CHAT}: 分割復元が一致しない");

    // Anthropic
    let app = byte_split_app(TEXT);
    let r = post(&app, ANTHROPIC, &anthropic_body(64)).await;
    assert!(
        !r.bytes.windows(3).any(|w| w == FFFD),
        "{ANTHROPIC}: U+FFFD が出た"
    );
    let frames = anthropic_frames(&r, ANTHROPIC);
    let joined: String = frames
        .iter()
        .filter(|(t, _)| t == "content_block_delta")
        .map(|(_, v)| v["delta"]["text"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(joined, TEXT, "{ANTHROPIC}: 分割復元が一致しない");

    // Ollama generate
    let app = byte_split_app(TEXT);
    let r = post(&app, OLLAMA_GEN, &ollama_body(OLLAMA_GEN, 64)).await;
    assert!(
        !r.bytes.windows(3).any(|w| w == FFFD),
        "{OLLAMA_GEN}: U+FFFD が出た"
    );
    let lines = ndjson_lines(&r, OLLAMA_GEN);
    let joined: String = lines[..lines.len() - 1]
        .iter()
        .map(|l| l["response"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(joined, TEXT, "{OLLAMA_GEN}: 分割復元が一致しない");
}

// ---------------------------------------------------------------------------
// 3. 巨大な単一 delta
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_huge_single_chunk_stays_framed() {
    const N: usize = 200_000;
    let app = huge_app(N);
    let r = post(&app, OA_CHAT, &openai_body(OA_CHAT, 8)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content.len(), N, "{OA_CHAT}: 巨大 delta の長さが違う");
    assert!(
        content.bytes().all(|b| b == b'A'),
        "{OA_CHAT}: 内容が壊れている"
    );
}

// ---------------------------------------------------------------------------
// 3. ゼロトークン / 打ち切り / stop 列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_token_openai_reports_length_and_done() {
    for uri in [OA_CHAT, OA_CMPL] {
        let app = zero_token_app();
        let r = post(&app, uri, &openai_body(uri, 0)).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.text());
        let chunks = chunks_before_done(&openai_frames(&r, uri), uri);
        let last = chunks.last().unwrap();
        assert_eq!(
            last["choices"][0]["finish_reason"], "length",
            "{uri}: max_tokens=0 の finish_reason: {last}"
        );
    }
}

#[tokio::test]
async fn zero_token_anthropic_and_ollama_terminate() {
    let app = zero_token_app();
    let r = post(&app, ANTHROPIC, &anthropic_body(0)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, ANTHROPIC);
    assert_eq!(frames.last().unwrap().0, "message_stop");
    let delta = frames.iter().find(|(t, _)| t == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "max_tokens");

    // Ollama: `num_predict <= 0` は未指定扱いなので、ゼロ出力は「即 EOS」で作る。
    // EOS 自体は生成トークンとして数えられる (本文は空のまま) ため、本文の空と
    // 終端フレームだけを契約として固定する。
    let app = zero_token_app();
    let r = post(&app, OLLAMA_CHAT, &ollama_body(OLLAMA_CHAT, 32)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let lines = ndjson_lines(&r, OLLAMA_CHAT);
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["done_reason"], "stop");
    let joined: String = lines[..lines.len() - 1]
        .iter()
        .map(|l| l["message"]["content"].as_str().unwrap_or(""))
        .collect();
    assert!(
        joined.is_empty(),
        "{OLLAMA_CHAT}: 即 EOS なのに本文がある: {joined:?}"
    );
}

#[tokio::test]
async fn max_token_truncation_maps_per_protocol() {
    let app = app_of(&["a", "b", "c", "d"]);
    let r = post(&app, OA_CHAT, &openai_body(OA_CHAT, 1)).await;
    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length",
        "{OA_CHAT}: 打ち切りが length でない"
    );

    let app = app_of(&["a", "b", "c", "d"]);
    let r = post(&app, ANTHROPIC, &anthropic_body(1)).await;
    let frames = anthropic_frames(&r, ANTHROPIC);
    let delta = frames.iter().find(|(t, _)| t == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "max_tokens");
    assert_eq!(frames.last().unwrap().0, "message_stop");

    let app = app_of(&["a", "b", "c", "d"]);
    let r = post(&app, OLLAMA_GEN, &ollama_body(OLLAMA_GEN, 1)).await;
    let lines = ndjson_lines(&r, OLLAMA_GEN);
    let last = lines.last().unwrap();
    assert_eq!(last["done_reason"], "length", "{OLLAMA_GEN}: {last}");
    assert_eq!(as_u64(last, "eval_count", OLLAMA_GEN), 1);
}

#[tokio::test]
async fn stop_sequence_hit_reports_stop_reason() {
    // Anthropic は stop_reason=stop_sequence + stop_sequence 文字列を返す。
    let app = app_of(&["a", "STOP", "b"]);
    let mut body = anthropic_body(16);
    body["stop_sequences"] = json!(["STOP"]);
    let r = post(&app, ANTHROPIC, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, ANTHROPIC);
    let delta = frames.iter().find(|(t, _)| t == "message_delta").unwrap();
    assert_eq!(
        delta.1["delta"]["stop_reason"], "stop_sequence",
        "{ANTHROPIC}: {delta:?}"
    );
    assert_eq!(delta.1["delta"]["stop_sequence"], "STOP");
    assert_eq!(frames.last().unwrap().0, "message_stop");

    // OpenAI は stop_sequence を "stop" に畳む。
    let app = app_of(&["a", "STOP", "b"]);
    let mut body = openai_body(OA_CHAT, 16);
    body["stop"] = json!(["STOP"]);
    let r = post(&app, OA_CHAT, &body).await;
    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "stop",
        "{OA_CHAT}: {chunks:?}"
    );
}

// ---------------------------------------------------------------------------
// 4. tool-call 終了
// ---------------------------------------------------------------------------

const TOOL_TEXT: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>";

fn tool_body(uri: &str) -> Value {
    match uri {
        OA_CHAT => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": true,
            "tools": [{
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
            }]
        }),
        ANTHROPIC => json!({
            "model": MODEL,
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": true,
            "messages": [{"role": "user", "content": "t0"}],
            "tools": [{
                "name": "get_weather",
                "description": "Get current weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }]
        }),
        OLLAMA_CHAT => json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "t0"}],
            "options": {"temperature": 0.0, "num_predict": 64},
            "stream": true,
            "tools": [{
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
            }]
        }),
        other => panic!("unknown uri: {other}"),
    }
}

fn tool_app() -> Router {
    app_of(&[TOOL_TEXT])
}

#[tokio::test]
async fn tool_call_finish_reason_invariants() {
    // OpenAI: finish_reason = tool_calls
    let app = tool_app();
    let r = post(&app, OA_CHAT, &tool_body(OA_CHAT)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let last = chunks.last().unwrap();
    assert_eq!(
        last["choices"][0]["finish_reason"], "tool_calls",
        "{OA_CHAT}: tool 終了の finish_reason: {last}"
    );
    let has_call = chunks
        .iter()
        .any(|c| c["choices"][0]["delta"]["tool_calls"].is_array());
    assert!(has_call, "{OA_CHAT}: tool_calls delta が無い");

    // Anthropic: stop_reason = tool_use, stop_sequence = null
    let app = tool_app();
    let r = post(&app, ANTHROPIC, &tool_body(ANTHROPIC)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, ANTHROPIC);
    let delta = frames.iter().find(|(t, _)| t == "message_delta").unwrap();
    assert_eq!(
        delta.1["delta"]["stop_reason"], "tool_use",
        "{ANTHROPIC}: {delta:?}"
    );
    assert!(
        delta.1["delta"]["stop_sequence"].is_null(),
        "{ANTHROPIC}: stop_sequence: {delta:?}"
    );
    assert_eq!(frames.last().unwrap().0, "message_stop");

    // Ollama: message.tool_calls が載り、done:true で終わる
    let app = tool_app();
    let r = post(&app, OLLAMA_CHAT, &tool_body(OLLAMA_CHAT)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let lines = ndjson_lines(&r, OLLAMA_CHAT);
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["done_reason"], "stop");
    let has_call = lines.iter().any(|l| l["message"]["tool_calls"].is_array());
    assert!(has_call, "{OLLAMA_CHAT}: tool_calls が無い");
}

// ---------------------------------------------------------------------------
// 5. usage / トークン会計
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_usage_counters_match_stream() {
    let app = app_of(&["a", "b", "c", "d", "e"]);
    let mut body = openai_body(OA_CHAT, 32);
    body["stream_options"] = json!({"include_usage": true});
    let r = post(&app, OA_CHAT, &body).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let chunks = chunks_before_done(&openai_frames(&r, OA_CHAT), OA_CHAT);
    let usage_at = chunks
        .iter()
        .position(|c| c["choices"].as_array().is_some_and(|a| a.is_empty()))
        .expect("usage chunk が無い");
    assert_eq!(
        chunks
            .iter()
            .filter(|c| c["choices"].as_array().is_some_and(|a| a.is_empty()))
            .count(),
        1,
        "{OA_CHAT}: usage chunk が複数ある"
    );
    assert_eq!(
        usage_at + 1,
        chunks.len(),
        "{OA_CHAT}: usage chunk が最終でない"
    );

    let usage = &chunks[usage_at]["usage"];
    let prompt = as_u64(usage, "prompt_tokens", OA_CHAT);
    let completion = as_u64(usage, "completion_tokens", OA_CHAT);
    let total = as_u64(usage, "total_tokens", OA_CHAT);
    assert_eq!(
        total,
        prompt + completion,
        "{OA_CHAT}: total != prompt + completion"
    );

    // 送出した非空 content delta は生成トークン数 (EOS を含む) を超えない。
    let deltas = chunks[..usage_at]
        .iter()
        .filter(|c| {
            c["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        })
        .count() as u64;
    assert!(
        completion >= deltas,
        "{OA_CHAT}: completion_tokens({completion}) < 非空 delta 数({deltas})"
    );

    // 同じスクリプトの非ストリーミング応答と usage が一致する (会計パリティ)。
    let app = app_of(&["a", "b", "c", "d", "e"]);
    let mut plain = openai_body(OA_CHAT, 32);
    plain["stream"] = json!(false);
    let r = post(&app, OA_CHAT, &plain).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let body: Value = serde_json::from_str(r.text()).expect("非ストリーム応答が JSON でない");
    let plain_usage = &body["usage"];
    assert_eq!(
        as_u64(plain_usage, "prompt_tokens", OA_CHAT),
        prompt,
        "{OA_CHAT}: prompt_tokens が非ストリームと不一致"
    );
    assert_eq!(
        as_u64(plain_usage, "completion_tokens", OA_CHAT),
        completion,
        "{OA_CHAT}: completion_tokens が非ストリームと不一致"
    );

    // usage 以外の全 chunk は usage: null (OpenAI 仕様)
    for (i, c) in chunks.iter().enumerate() {
        if i != usage_at {
            assert!(
                c["usage"].is_null(),
                "{OA_CHAT}: chunk {i} の usage が null でない"
            );
        }
    }
}

#[tokio::test]
async fn ollama_eval_count_matches_stream() {
    let app = app_of(&["a", "b", "c", "d", "e"]);
    let r = post(&app, OLLAMA_GEN, &ollama_body(OLLAMA_GEN, 32)).await;
    let lines = ndjson_lines(&r, OLLAMA_GEN);
    let last = lines.last().unwrap();
    let non_done = lines.iter().filter(|l| l["done"] == false).count() as u64;
    let eval_count = as_u64(last, "eval_count", OLLAMA_GEN);
    assert!(
        eval_count >= non_done,
        "{OLLAMA_GEN}: eval_count({eval_count}) < done:false 行数({non_done})"
    );
    let prompt_eval = as_u64(last, "prompt_eval_count", OLLAMA_GEN);
    assert!(prompt_eval > 0);

    // 同じスクリプトの非ストリーミング応答とトークン数が一致する (会計パリティ)。
    let app = app_of(&["a", "b", "c", "d", "e"]);
    let mut plain = ollama_body(OLLAMA_GEN, 32);
    plain["stream"] = json!(false);
    let r = post(&app, OLLAMA_GEN, &plain).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let body: Value = serde_json::from_str(r.text()).expect("非ストリーム応答が JSON でない");
    assert_eq!(
        as_u64(&body, "eval_count", OLLAMA_GEN),
        eval_count,
        "{OLLAMA_GEN}: eval_count が非ストリームと不一致"
    );
    assert_eq!(
        as_u64(&body, "prompt_eval_count", OLLAMA_GEN),
        prompt_eval,
        "{OLLAMA_GEN}: prompt_eval_count が非ストリームと不一致"
    );
}

// ---------------------------------------------------------------------------
// 6. 生成途中のエンジンエラー
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_mid_stream_error_terminates_with_error_and_done() {
    for uri in [OA_CHAT, OA_CMPL] {
        let app = failing_app();
        let r = post(&app, uri, &openai_body(uri, 32)).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "{uri}: ヘッダは 200 のはず: {}",
            r.text()
        );
        let frames = openai_frames(&r, uri);
        // 終端は [DONE] ちょうど 1 回
        assert_eq!(
            frames.last().map(String::as_str),
            Some("[DONE]"),
            "{uri}: {frames:?}"
        );
        assert_eq!(frames.iter().filter(|f| *f == "[DONE]").count(), 1, "{uri}");

        let chunks = chunks_before_done(&frames, uri);
        let err = chunks
            .last()
            .and_then(|c| c["error"]["message"].as_str())
            .unwrap_or_else(|| panic!("{uri}: 最終 chunk が error でない: {chunks:?}"));
        assert!(
            err.contains("synthetic mid-stream engine failure"),
            "{uri}: err = {err}"
        );
        // エラー時は finish_reason を持つ「正常終了」chunk を出さない
        assert!(
            !chunks
                .iter()
                .any(|c| c["choices"][0]["finish_reason"].is_string()),
            "{uri}: エラー後に finish_reason chunk がある: {chunks:?}"
        );
    }
}

#[tokio::test]
async fn anthropic_mid_stream_error_ends_with_error_event() {
    let app = failing_app();
    let r = post(&app, ANTHROPIC, &anthropic_body(32)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let frames = anthropic_frames(&r, ANTHROPIC);
    let (ty, v) = frames.last().expect("フレームが無い");
    assert_eq!(
        ty, "error",
        "{ANTHROPIC}: 最終フレームが error でない: {frames:?}"
    );
    assert_eq!(v["error"]["type"], "api_error");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("synthetic mid-stream engine failure")),
        "{ANTHROPIC}: {v}"
    );
    assert!(
        !frames.iter().any(|(t, _)| t == "message_stop"),
        "{ANTHROPIC}: エラー後に message_stop がある"
    );
}

#[tokio::test]
async fn ollama_mid_stream_error_ends_with_error_line() {
    for uri in [OLLAMA_CHAT, OLLAMA_GEN] {
        let app = failing_app();
        let r = post(&app, uri, &ollama_body(uri, 32)).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.text());
        let lines = ndjson_lines(&r, uri);
        let last = lines.last().unwrap();
        let msg = last["error"]
            .as_str()
            .unwrap_or_else(|| panic!("{uri}: 最終行が error でない: {last}"));
        assert!(
            msg.contains("synthetic mid-stream engine failure"),
            "{uri}: {msg}"
        );
        assert!(
            !lines.iter().any(|l| l["done"] == true),
            "{uri}: エラー後に done:true 行がある"
        );
    }
}
