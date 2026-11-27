//! Task 1804: SSE ストリーミングの**フレーミング**とマルチバイト UTF-8 の境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `stream_asm_edge_1004.rs`: アセンブラの意味論 (tool block の分割・マーカー漏れ)
//! - `anthropic_sse_edge_1619.rs`: Anthropic イベント列の順序と index 契約
//! - 本ファイル: **ワイヤ上のフレーム形状そのもの**
//!   - `data: ` / `event: ` の接頭辞 (コロンの後に半角スペース 1 個) と空行区切り
//!   - 各 data フレームが単体で妥当な JSON であること
//!   - 終端センチネル (OpenAI は `data: [DONE]`、Anthropic は `message_stop`)
//!   - `content-type: text/event-stream` の完全一致
//!   - 3 バイト日本語 / 4 バイト絵文字を**1 バイト 1 トークン**で分断しても
//!     U+FFFD や生の制御文字が漏れないこと
//!   - 空生成 (max_tokens 0) / 即 EOS でも開閉フレームが揃うこと
//!
//! 生成は決定的な `ScriptModel` + バイトレベル語彙で行う (GPU・ネットワーク不要)。
//! バイト語彙の作り方は `stream_asm_edge_1004.rs` と同じ GPT-2 byte-level 写像。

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
const TEST_CONTEXT: usize = 512;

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
///
/// - id は出現順に 0 から採番する (12 = EOS は予約)。
/// - 同じバイト列の piece は同一トークンに集約する。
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

/// `ScriptModel` を包み、コンテキスト長だけ広げたモデル。
///
/// `ScriptModel::context()` は 64 固定で、engine は `max_tokens` を
/// `context - prompt_len` に clamp する。1 バイト 1 トークンのテストでは
/// 64 では足りないため同じ生成規則のまま 512 に広げる。
struct BigContextScript(ScriptModel);

impl Model for BigContextScript {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        self.0.eos_ids()
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.0.forward(tokens, cache)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

fn app(pieces: &[Vec<u8>]) -> Router {
    let (vocab, ids) = build_vocab(pieces);
    let mut script = ids;
    script.push(EOS_ID);
    let mut inner = ScriptModel::new(script, 0);
    inner.vocab = vocab
        .iter()
        .map(|(_, id)| *id as usize + 1)
        .max()
        .unwrap_or(16);
    let model = BigContextScript(inner);
    let tok = tokenizer(&vocab);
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

/// 文字列を 1 バイト 1 トークンに分割する (UTF-8 文字の途中で切れる)。
fn bytes_of(text: &str) -> Vec<Vec<u8>> {
    text.as_bytes().iter().map(|b| vec![*b]).collect()
}

// ---------------------------------------------------------------------------
// HTTP / SSE ヘルパ
// ---------------------------------------------------------------------------

struct SseResponse {
    content_type: String,
    body: String,
}

async fn post_stream(app: &Router, uri: &str, body: Value) -> SseResponse {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "stream リクエストが失敗: {uri}"
    );
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8(bytes.to_vec()).expect("SSE 本文が UTF-8 でない");
    SseResponse { content_type, body }
}

fn request_body(max_tokens: usize) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "messages": [{"role": "user", "content": "hello"}],
    })
}

/// SSE 本文を空行区切りのフレームに分ける。
///
/// - 本文は必ず `\n\n` で終わる (最終フレームの終端)
/// - CR は使わない (`\r\n` でない)
/// - 空フレーム (`\n\n\n`) を作らない
fn frames(body: &str) -> Vec<&str> {
    let inner = body
        .strip_suffix("\n\n")
        .unwrap_or_else(|| panic!("SSE 本文が空行で終わらない: {body:?}"));
    assert!(!inner.contains('\r'), "CR が混入している: {body:?}");
    let fr: Vec<&str> = inner.split("\n\n").collect();
    assert!(
        fr.iter().all(|f| !f.is_empty()),
        "空フレームがある (空行が連続): {body:?}"
    );
    fr
}

/// `prefix: ` 形式の行から値を取り出す (コロンの後に半角スペース 1 個を要求)。
fn field<'a>(line: &'a str, prefix: &str, ctx: &str) -> &'a str {
    let rest = line
        .strip_prefix(prefix)
        .unwrap_or_else(|| panic!("{ctx}: {prefix:?} 行でない: {line:?}"));
    assert!(
        !rest.starts_with(' '),
        "{ctx}: {prefix:?} の後に余分な空白: {line:?}"
    );
    rest
}

/// OpenAI SSE を data フレーム列として返す。`data: [DONE]` は終端で 1 回だけ。
fn openai_frames(body: &str) -> Vec<Value> {
    assert!(
        !body.contains("event: "),
        "OpenAI SSE に event 行がある: {body:?}"
    );
    let fr = frames(body);
    let (last, rest) = fr.split_last().expect("フレームが空");
    assert_eq!(*last, "data: [DONE]", "終端センチネルが違う: {last:?}");
    assert_eq!(
        body.matches("data: [DONE]").count(),
        1,
        "[DONE] が 1 回でない: {body:?}"
    );
    rest.iter()
        .map(|f| {
            assert!(!f.contains('\n'), "OpenAI フレームが複数行: {f:?}");
            let data = field(f, "data: ", "openai");
            serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("data が JSON でない: {data:?} ({e})"))
        })
        .collect()
}

/// Anthropic SSE を `(event 名, data JSON)` の列として返す。
///
/// 各フレームはちょうど `event: <type>` 行 + `data: <json>` 行の 2 行で、
/// data.type と event 名が一致することを要求する。
fn anthropic_frames(body: &str) -> Vec<(String, Value)> {
    assert!(
        !body.contains("data: [DONE]"),
        "Anthropic SSE に OpenAI の終端センチネルがある: {body:?}"
    );
    frames(body)
        .iter()
        .map(|f| {
            let mut lines = f.lines();
            let ev_line = lines.next().expect("フレームが空");
            let data_line = lines.next().expect("data 行が無い");
            assert!(lines.next().is_none(), "フレームが 3 行以上: {f:?}");
            let ev = field(ev_line, "event: ", "anthropic");
            let data = field(data_line, "data: ", "anthropic");
            let v: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("data が JSON でない: {data:?} ({e})"));
            assert_eq!(v["type"], ev, "event 行と data.type が不一致: {f:?}");
            (ev.to_string(), v)
        })
        .collect()
}

/// OpenAI chunk 列の `choices[0].delta.content` を連結する。
fn openai_content(frames: &[Value]) -> String {
    let mut out = String::new();
    for f in frames {
        if let Some(c) = f["choices"][0]["delta"]["content"].as_str() {
            out.push_str(c);
        }
    }
    out
}

/// Anthropic の text_delta を連結する。
fn anthropic_text(frames: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (ty, ev) in frames {
        if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(ev["delta"]["text"].as_str().unwrap());
        }
    }
    out
}

/// 生の制御文字 (U+0000..U+001F) が `\n` 以外に現れないことを確認する。
/// JSON 文字列内の改行・タブ・引用符・バックスラッシュは必ずエスケープされる。
fn assert_no_raw_control_chars(body: &str) {
    for b in body.bytes() {
        assert!(
            b == b'\n' || b >= 0x20,
            "生の制御文字 0x{b:02x} が漏れている: {body:?}"
        );
    }
    assert!(!body.contains('\u{FFFD}'), "U+FFFD が混入: {body:?}");
}

// ---------------------------------------------------------------------------
// OpenAI: フレーミング
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_framing_is_data_only_with_done_sentinel() {
    let resp = post_stream(
        &app(&bytes_of("abc")),
        "/v1/chat/completions",
        request_body(16),
    )
    .await;
    assert_eq!(
        resp.content_type, "text/event-stream",
        "content-type = {:?}",
        resp.content_type
    );
    let chunks = openai_frames(&resp.body);
    assert!(chunks.len() >= 3, "chunk が少なすぎる: {:?}", resp.body);

    // 全 chunk が同じ会話に属する。
    let id = chunks[0]["id"].as_str().expect("id が無い").to_string();
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk = {c}");
        assert_eq!(c["id"], id, "id が途中で変わった: {c}");
        assert_eq!(c["model"], "denno-test", "chunk = {c}");
    }
    // 先頭は role のみ、本文は空。
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "");
    // 末尾は finish_reason 付きの空 delta。
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop", "last = {last}");
    assert_eq!(openai_content(&chunks), "abc");
}

#[tokio::test]
async fn openai_each_data_frame_is_individually_valid_json() {
    let text = "一意な日本語テキスト";
    let resp = post_stream(
        &app(&bytes_of(text)),
        "/v1/chat/completions",
        request_body(64),
    )
    .await;
    // 各フレームを 1 個ずつ独立にパースできる (フレーム境界 = JSON 境界)。
    for f in frames(&resp.body) {
        if f == "data: [DONE]" {
            continue;
        }
        let data = field(f, "data: ", "openai");
        let v: Value = serde_json::from_str(data).expect("フレーム単体で JSON でない");
        assert!(v.is_object(), "JSON が object でない: {data}");
    }
    assert_no_raw_control_chars(&resp.body);
}

// ---------------------------------------------------------------------------
// OpenAI: マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_japanese_split_per_byte_is_lossless() {
    let text = "日本語テスト";
    let resp = post_stream(
        &app(&bytes_of(text)),
        "/v1/chat/completions",
        request_body(64),
    )
    .await;
    let chunks = openai_frames(&resp.body);
    assert_eq!(openai_content(&chunks), text, "body = {:?}", resp.body);
    // 生の UTF-8 バイト列がワイヤ上にそのまま載る (JSON は非 ASCII を素通しする)。
    assert!(
        resp.body.contains('日') && resp.body.contains('語'),
        "日本語が生バイトで載っていない"
    );
    assert_no_raw_control_chars(&resp.body);
}

#[tokio::test]
async fn openai_four_byte_emoji_split_per_byte_is_lossless() {
    let text = "絵😀🚀文";
    let resp = post_stream(
        &app(&bytes_of(text)),
        "/v1/chat/completions",
        request_body(64),
    )
    .await;
    let chunks = openai_frames(&resp.body);
    assert_eq!(openai_content(&chunks), text, "body = {:?}", resp.body);
    assert!(resp.body.contains("😀"), "4 バイト絵文字が失われた");
    assert_no_raw_control_chars(&resp.body);
}

#[tokio::test]
async fn openai_control_chars_are_json_escaped() {
    let text = "q\"w\\e\nr\ts";
    let resp = post_stream(
        &app(&bytes_of(text)),
        "/v1/chat/completions",
        request_body(64),
    )
    .await;
    assert_no_raw_control_chars(&resp.body);
    let chunks = openai_frames(&resp.body);
    assert_eq!(openai_content(&chunks), text, "body = {:?}", resp.body);
    // 生の data 行には JSON エスケープ列が現れる。
    assert!(resp.body.contains("\\\""), "引用符がエスケープされていない");
    assert!(
        resp.body.contains("\\\\"),
        "バックスラッシュがエスケープされていない"
    );
    assert!(resp.body.contains("\\n"), "改行がエスケープされていない");
    assert!(resp.body.contains("\\t"), "タブがエスケープされていない");
}

// ---------------------------------------------------------------------------
// OpenAI: 空生成 / 即 EOS
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_empty_completion_keeps_lifecycle_frames() {
    // max_tokens 0 (何も生成しない) と即 EOS の両方で開閉フレームが揃う。
    for (max_tokens, want_reason) in [(0usize, "length"), (16, "stop")] {
        let resp = post_stream(&app(&[]), "/v1/chat/completions", request_body(max_tokens)).await;
        let chunks = openai_frames(&resp.body);
        assert!(
            chunks.len() >= 2,
            "max_tokens = {max_tokens}: {:?}",
            resp.body
        );
        assert_eq!(
            chunks[0]["choices"][0]["delta"]["role"], "assistant",
            "開きフレームが無い: {:?}",
            resp.body
        );
        let last = chunks.last().unwrap();
        assert_eq!(
            last["choices"][0]["finish_reason"], want_reason,
            "閉じフレームが無い: {last}"
        );
        assert_eq!(openai_content(&chunks), "", "本文が空でない");
        assert!(resp.body.ends_with("data: [DONE]\n\n"));
    }
}

// ---------------------------------------------------------------------------
// Anthropic: フレーミング
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_framing_is_event_data_pairs_ending_with_message_stop() {
    let resp = post_stream(&app(&bytes_of("abc")), "/v1/messages", request_body(16)).await;
    assert_eq!(
        resp.content_type, "text/event-stream",
        "content-type = {:?}",
        resp.content_type
    );
    let evs = anthropic_frames(&resp.body);
    let names: Vec<&str> = evs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names[0], "message_start", "names = {names:?}");
    assert_eq!(*names.last().unwrap(), "message_stop", "names = {names:?}");
    for want in [
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ] {
        assert!(names.contains(&want), "{want} が無い: {names:?}");
    }
    assert_eq!(anthropic_text(&evs), "abc");
    // message_stop の data は型だけを持つ最小イベント。
    let (_, stop) = evs.last().unwrap();
    assert_eq!(stop, &json!({"type": "message_stop"}));
}

#[tokio::test]
async fn anthropic_each_frame_has_exactly_event_then_data_line() {
    let text = "一意な日本語テキスト";
    let resp = post_stream(&app(&bytes_of(text)), "/v1/messages", request_body(64)).await;
    // anthropic_frames が「2 行ちょうど」「event 名 = data.type」を検証する。
    let evs = anthropic_frames(&resp.body);
    assert!(evs.len() >= 5, "イベントが少なすぎる: {:?}", resp.body);
    for (ty, ev) in &evs {
        assert_eq!(ev["type"], ty.as_str(), "type 不一致: {ev}");
    }
    assert_no_raw_control_chars(&resp.body);
}

// ---------------------------------------------------------------------------
// Anthropic: マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_japanese_split_per_byte_is_lossless() {
    let text = "日本語テスト";
    let resp = post_stream(&app(&bytes_of(text)), "/v1/messages", request_body(64)).await;
    let evs = anthropic_frames(&resp.body);
    assert_eq!(anthropic_text(&evs), text, "body = {:?}", resp.body);
    assert!(
        resp.body.contains('日') && resp.body.contains('語'),
        "日本語が生バイトで載っていない"
    );
    assert_no_raw_control_chars(&resp.body);
}

#[tokio::test]
async fn anthropic_four_byte_emoji_split_per_byte_is_lossless() {
    let text = "絵😀🚀文";
    let resp = post_stream(&app(&bytes_of(text)), "/v1/messages", request_body(64)).await;
    let evs = anthropic_frames(&resp.body);
    assert_eq!(anthropic_text(&evs), text, "body = {:?}", resp.body);
    assert!(resp.body.contains("🚀"), "4 バイト絵文字が失われた");
    assert_no_raw_control_chars(&resp.body);
}

#[tokio::test]
async fn anthropic_control_chars_are_json_escaped() {
    let text = "q\"w\\e\nr\ts";
    let resp = post_stream(&app(&bytes_of(text)), "/v1/messages", request_body(64)).await;
    assert_no_raw_control_chars(&resp.body);
    let evs = anthropic_frames(&resp.body);
    assert_eq!(anthropic_text(&evs), text, "body = {:?}", resp.body);
    assert!(resp.body.contains("\\\""), "引用符がエスケープされていない");
    assert!(
        resp.body.contains("\\\\"),
        "バックスラッシュがエスケープされていない"
    );
    assert!(resp.body.contains("\\n"), "改行がエスケープされていない");
    assert!(resp.body.contains("\\t"), "タブがエスケープされていない");
}

// ---------------------------------------------------------------------------
// Anthropic: 空生成 / 即 EOS
// ---------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_empty_completion_keeps_lifecycle_frames() {
    let mut body = request_body(0);
    let resp = post_stream(&app(&[]), "/v1/messages", body.clone()).await;
    let evs = anthropic_frames(&resp.body);
    let names: Vec<&str> = evs.iter().map(|(n, _)| n.as_str()).collect();
    // 開閉フレームは必ず揃う。生成 0 でも content_block_start/stop は出る。
    // (message_start の直後に keep-alive 用の ping が 1 回入る)
    assert_eq!(
        names,
        vec![
            "message_start",
            "content_block_start",
            "ping",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ],
        "max_tokens 0 のイベント列: {names:?}"
    );
    assert_eq!(anthropic_text(&evs), "");
    let delta = evs.iter().find(|(n, _)| n == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta.1["usage"]["output_tokens"], 0);

    // 即 EOS (max_tokens は十分) でも同じ骨格で stop_reason = end_turn。
    body["max_tokens"] = json!(16);
    let resp = post_stream(&app(&[]), "/v1/messages", body).await;
    let evs = anthropic_frames(&resp.body);
    let names: Vec<&str> = evs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"), "names = {names:?}");
    assert_eq!(names.last(), Some(&"message_stop"), "names = {names:?}");
    for want in ["content_block_start", "content_block_stop", "message_delta"] {
        assert!(names.contains(&want), "{want} が無い: {names:?}");
    }
    assert_eq!(anthropic_text(&evs), "");
    let delta = evs.iter().find(|(n, _)| n == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "end_turn");
}
