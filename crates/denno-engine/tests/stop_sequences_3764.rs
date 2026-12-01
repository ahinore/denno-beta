//! Task 3764: stop 文字列がトークン境界をまたぐ場合の API スタイル横断の固定。
//!
//! stop 文字列は「テキスト上の最も早い出現」で打ち切り、停止語そのものを本文へ
//! 出さない。この契約は streaming / non-streaming のどちらでも、また stop を
//! 受け付ける全 API スタイルで同じでなければならない。
//!
//! 対象は 5 経路:
//! - `/v1/chat/completions` (openai chat)
//! - `/v1/completions`      (openai legacy completions, raw continuation)
//! - `/v1/messages`         (anthropic)
//! - `/api/chat`            (ollama chat)
//! - `/api/generate`        (ollama generate)
//!
//! 各ケースで、全スタイル × 両モードの「本文 / finish reason / 送出 delta の
//! 連結」を突き合わせる。finish reason は API ごとに語彙が違うので、意味クラス
//! (`EndTurn` / `StopSequence` / `MaxTokens`) に正規化して比較し、生の値も
//! スタイルごとの期待値で固定する:
//! - OpenAI / Ollama は `end_turn` と `stop_sequence` をどちらも `stop` にする
//!   (停止語自体は応答に含まれないので区別しない)。
//! - Anthropic だけが `stop_reason = "stop_sequence"` と `stop_sequence`
//!   フィールドで区別する。
//!
//! 末尾に、同じ契約をランダムなトークン分割 (マルチバイト文字をバイト境界で
//! 分断する分割を含む) で叩く決定論的なプロパティテストを置く。
//!
//! CPU のみ・モデルファイル不要 (`ScriptModel` + テスト用トークナイザ)。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// スタイル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Style {
    OpenAiChat,
    OpenAiCompl,
    Anthropic,
    OllamaChat,
    OllamaGen,
}

const STYLES: [Style; 5] = [
    Style::OpenAiChat,
    Style::OpenAiCompl,
    Style::Anthropic,
    Style::OllamaChat,
    Style::OllamaGen,
];

impl Style {
    fn uri(self) -> &'static str {
        match self {
            Style::OpenAiChat => "/v1/chat/completions",
            Style::OpenAiCompl => "/v1/completions",
            Style::Anthropic => "/v1/messages",
            Style::OllamaChat => "/api/chat",
            Style::OllamaGen => "/api/generate",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Style::OpenAiChat => "openai_chat",
            Style::OpenAiCompl => "openai_completions",
            Style::Anthropic => "anthropic",
            Style::OllamaChat => "ollama_chat",
            Style::OllamaGen => "ollama_generate",
        }
    }
}

// ---------------------------------------------------------------------------
// ケース
// ---------------------------------------------------------------------------

/// 生成スクリプト。`Pieces` は文字列トークン、`Bytes` は 1 トークン = 生バイト列
/// (マルチバイト文字をトークン境界で分断するため)。
enum Script {
    Pieces(Vec<&'static str>),
    Bytes(Vec<Vec<u8>>),
}

#[derive(Clone)]
enum Expect {
    EndTurn,
    Stop(String),
    MaxTokens,
}

fn stop(s: &str) -> Expect {
    Expect::Stop(s.to_string())
}

struct Case {
    name: &'static str,
    script: Script,
    stops: Vec<&'static str>,
    max_tokens: usize,
    text: &'static str,
    expect: Expect,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "stop_inside_one_token",
            script: Script::Pieces(vec!["HiSTOPthere", "eos"]),
            stops: vec!["STOP"],
            max_tokens: 16,
            text: "Hi",
            expect: stop("STOP"),
        },
        Case {
            name: "stop_split_over_two_tokens",
            script: Script::Pieces(vec!["Hi", "ST", "OP", "there", "eos"]),
            stops: vec!["STOP"],
            max_tokens: 16,
            text: "Hi",
            expect: stop("STOP"),
        },
        Case {
            name: "stop_split_over_three_tokens",
            script: Script::Pieces(vec!["Hi", "S", "TO", "P", "there", "eos"]),
            stops: vec!["STOP"],
            max_tokens: 16,
            text: "Hi",
            expect: stop("STOP"),
        },
        Case {
            name: "stop_at_first_token",
            script: Script::Pieces(vec!["STOP", "there", "eos"]),
            stops: vec!["STOP"],
            max_tokens: 16,
            text: "",
            expect: stop("STOP"),
        },
        Case {
            name: "stop_is_prefix_of_later_match",
            script: Script::Pieces(vec!["x", "a", "b", "a", "b", "eos"]),
            stops: vec!["ab"],
            max_tokens: 16,
            text: "x",
            expect: stop("ab"),
        },
        Case {
            name: "shorter_stop_shares_start_with_longer",
            // "ab" は "abcd" の接頭辞。同じ開始位置なら短い方 (リスト先頭) で止まる。
            script: Script::Pieces(vec!["x", "ab", "cd", "eos"]),
            stops: vec!["ab", "abcd"],
            max_tokens: 16,
            text: "x",
            expect: stop("ab"),
        },
        Case {
            name: "overlapping_stop_strings",
            script: Script::Pieces(vec!["x", "abc", "d", "eos"]),
            stops: vec!["bc", "abc"],
            max_tokens: 16,
            text: "x",
            expect: stop("abc"),
        },
        Case {
            name: "empty_stop_list",
            script: Script::Pieces(vec!["Hello", "eos"]),
            stops: vec![],
            max_tokens: 16,
            text: "Hello",
            expect: Expect::EndTurn,
        },
        Case {
            name: "multibyte_stop_split_across_byte_boundary",
            // "天気" = E5 A4 A9 E6 B0 97 を 1 バイトずつ出す。
            script: Script::Bytes(vec![
                b"Hi".to_vec(),
                vec![0xE5],
                vec![0xA4],
                vec![0xA9],
                vec![0xE6],
                vec![0xB0],
                vec![0x97],
            ]),
            stops: vec!["天気"],
            max_tokens: 16,
            text: "Hi",
            expect: stop("天気"),
        },
        Case {
            name: "multibyte_stop_completes_at_flush",
            // "天" + 次文字の先頭 1 バイトを 1 トークンで出し、直後に EOS。
            // 末尾が未完成 UTF-8 なので emit では保留され、flush で停止判定される。
            script: Script::Bytes(vec![b"Hi".to_vec(), vec![0xE5, 0xA4, 0xA9, 0xE5]]),
            stops: vec!["天"],
            max_tokens: 16,
            text: "Hi",
            expect: stop("天"),
        },
        Case {
            name: "stop_never_reached_max_tokens",
            script: Script::Pieces(vec!["E", "N", "D", "eos"]),
            stops: vec!["END"],
            max_tokens: 2,
            text: "EN",
            expect: Expect::MaxTokens,
        },
        Case {
            name: "held_prefix_flushed_when_not_a_stop",
            script: Script::Pieces(vec!["E", "N", "X", "eos"]),
            stops: vec!["END"],
            max_tokens: 16,
            text: "ENX",
            expect: Expect::EndTurn,
        },
        Case {
            name: "text_before_stop_ends_with_space",
            // 停止語の直前が空白。API スタイル間で末尾空白の扱いが割れないこと。
            script: Script::Pieces(vec!["Hi", " ", "END", "x", "eos"]),
            stops: vec!["END"],
            max_tokens: 16,
            text: "Hi ",
            expect: stop("END"),
        },
        Case {
            name: "text_before_stop_starts_with_space",
            // 生成本文の先頭が空白。Anthropic のストリームだけが trim しないこと。
            script: Script::Pieces(vec![" ", "Hi", "END", "eos"]),
            stops: vec!["END"],
            max_tokens: 16,
            text: " Hi",
            expect: stop("END"),
        },
    ]
}

// ---------------------------------------------------------------------------
// Engine 構築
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

fn byte_tokenizer(tokens: &[Vec<u8>]) -> (DennoTokenizer, Vec<u32>) {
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

fn piece_engine(pieces: &[&'static str]) -> Engine {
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

fn engine_for(script: &Script) -> Engine {
    match script {
        Script::Pieces(pieces) => piece_engine(pieces),
        Script::Bytes(tokens) => {
            let (tok, mut ids) = byte_tokenizer(tokens);
            ids.push(12); // eos
            let mut model = ScriptModel::new(ids, 12);
            model.vocab = 64;
            Engine::from_parts(Box::new(model), tok, "denno-test", None)
        }
    }
}

fn app_for(script: &Script) -> Router {
    let engine = engine_for(script);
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
// リクエスト / 応答
// ---------------------------------------------------------------------------

fn body_for(style: Style, stops: &[String], max_tokens: usize, stream: bool) -> Value {
    match style {
        Style::OpenAiChat => json!({
            "model": "denno-test",
            "messages": [{"role": "user", "content": "t0"}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stop": stops,
            "stream": stream,
        }),
        Style::OpenAiCompl => json!({
            "model": "denno-test",
            "prompt": "t0",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stop": stops,
            "stream": stream,
        }),
        Style::Anthropic => json!({
            "model": "denno-test",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "t0"}],
            "stop_sequences": stops,
            "stream": stream,
        }),
        Style::OllamaChat => json!({
            "model": "denno-test",
            "messages": [{"role": "user", "content": "t0"}],
            "stream": stream,
            "options": {"temperature": 0.0, "num_predict": max_tokens, "stop": stops},
        }),
        Style::OllamaGen => json!({
            "model": "denno-test",
            "prompt": "t0",
            "stream": stream,
            "options": {"temperature": 0.0, "num_predict": max_tokens, "stop": stops},
        }),
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> String {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    assert_eq!(status, StatusCode::OK, "{}: body = {text}", uri);
    text
}

/// 1 スタイル・1 モードの観測結果。
struct Got {
    text: String,
    /// API ごとの生の finish reason 文字列。
    raw_reason: String,
    /// Anthropic だけが持つ `stop_sequence` (他は常に None)。
    stop_seq: Option<String>,
}

fn data_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data が JSON ではない"))
        .collect()
}

fn anthropic_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending.take().unwrap_or_else(|| v["type"].as_str().unwrap().into());
            out.push((name, v));
        }
    }
    out
}

fn str_of(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_string()
}

async fn run(style: Style, script: &Script, stops: &[String], max_tokens: usize, stream: bool) -> Got {
    let app = app_for(script);
    let body = body_for(style, stops, max_tokens, stream);
    let raw = post(&app, style.uri(), &body).await;
    match style {
        Style::OpenAiChat | Style::OpenAiCompl => {
            if stream {
                let mut text = String::new();
                let mut reason = String::new();
                for v in data_lines(&raw) {
                    let choice = &v["choices"][0];
                    if style == Style::OpenAiChat {
                        text.push_str(choice["delta"]["content"].as_str().unwrap_or(""));
                    } else {
                        text.push_str(choice["text"].as_str().unwrap_or(""));
                    }
                    if let Some(r) = choice["finish_reason"].as_str() {
                        reason = r.to_string();
                    }
                }
                Got { text, raw_reason: reason, stop_seq: None }
            } else {
                let v: Value = serde_json::from_str(&raw).expect("JSON 応答でない");
                let choice = &v["choices"][0];
                let text = if style == Style::OpenAiChat {
                    str_of(&choice["message"]["content"])
                } else {
                    str_of(&choice["text"])
                };
                Got { text, raw_reason: str_of(&choice["finish_reason"]), stop_seq: None }
            }
        }
        Style::Anthropic => {
            if stream {
                let mut text = String::new();
                let (mut reason, mut seq) = (String::new(), None);
                for (ty, ev) in anthropic_frames(&raw) {
                    if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
                        text.push_str(ev["delta"]["text"].as_str().unwrap_or(""));
                    } else if ty == "message_delta" {
                        reason = str_of(&ev["delta"]["stop_reason"]);
                        seq = ev["delta"]["stop_sequence"].as_str().map(str::to_string);
                    }
                }
                Got { text, raw_reason: reason, stop_seq: seq }
            } else {
                let v: Value = serde_json::from_str(&raw).expect("JSON 応答でない");
                let text: String = v["content"]
                    .as_array()
                    .expect("content が配列でない")
                    .iter()
                    .filter(|b| b["type"] == "text")
                    .map(|b| b["text"].as_str().unwrap_or(""))
                    .collect();
                Got {
                    text,
                    raw_reason: str_of(&v["stop_reason"]),
                    stop_seq: v["stop_sequence"].as_str().map(str::to_string),
                }
            }
        }
        Style::OllamaChat | Style::OllamaGen => {
            if stream {
                let mut text = String::new();
                let mut reason = String::new();
                for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                    let v: Value = serde_json::from_str(line).expect("NDJSON が JSON ではない");
                    if v["done"].as_bool().unwrap_or(false) {
                        reason = str_of(&v["done_reason"]);
                    } else if style == Style::OllamaChat {
                        text.push_str(v["message"]["content"].as_str().unwrap_or(""));
                    } else {
                        text.push_str(v["response"].as_str().unwrap_or(""));
                    }
                }
                Got { text, raw_reason: reason, stop_seq: None }
            } else {
                let v: Value = serde_json::from_str(&raw).expect("JSON 応答でない");
                let text = if style == Style::OllamaChat {
                    str_of(&v["message"]["content"])
                } else {
                    str_of(&v["response"])
                };
                Got { text, raw_reason: str_of(&v["done_reason"]), stop_seq: None }
            }
        }
    }
}

fn expected_reason(style: Style, expect: &Expect) -> &'static str {
    match (style, expect) {
        (Style::Anthropic, Expect::EndTurn) => "end_turn",
        (Style::Anthropic, Expect::Stop(_)) => "stop_sequence",
        (Style::Anthropic, Expect::MaxTokens) => "max_tokens",
        (_, Expect::MaxTokens) => "length",
        // OpenAI / Ollama は end_turn と stop_sequence を区別しない。
        (_, Expect::EndTurn) | (_, Expect::Stop(_)) => "stop",
    }
}

/// 全スタイル × 両モードを突き合わせる。
async fn check_case(
    name: &str,
    script: &Script,
    stops: &[String],
    max_tokens: usize,
    text: &str,
    expect: Expect,
) {
    let mut texts: Vec<(Style, String)> = Vec::new();
    for style in STYLES {
        let ns = run(style, script, stops, max_tokens, false).await;
        let st = run(style, script, stops, max_tokens, true).await;

        // 1) 同一スタイル内で streaming / non-streaming が一致する。
        assert_eq!(
            st.text, ns.text,
            "{name} [{}]: stream と非 stream の本文が違う (stream={:?} ns={:?})",
            style.name(),
            st.text,
            ns.text
        );
        assert_eq!(
            st.raw_reason, ns.raw_reason,
            "{name} [{}]: stream と非 stream の finish reason が違う",
            style.name()
        );
        assert_eq!(
            st.stop_seq, ns.stop_seq,
            "{name} [{}]: stream と非 stream の stop_sequence が違う",
            style.name()
        );

        // 2) 期待本文 (停止語が漏れていない)。
        assert_eq!(
            ns.text, text,
            "{name} [{}]: 本文が期待と違う (停止語が漏れた可能性)",
            style.name()
        );

        // 3) finish reason。
        assert_eq!(
            ns.raw_reason,
            expected_reason(style, &expect),
            "{name} [{}]: finish reason",
            style.name()
        );

        // 4) Anthropic の stop_sequence フィールド。他の API は表現しない。
        match (style, &expect) {
            (Style::Anthropic, Expect::Stop(seq)) => assert_eq!(
                ns.stop_seq.as_deref(),
                Some(seq.as_str()),
                "{name} [anthropic]: stop_sequence フィールド"
            ),
            (Style::Anthropic, _) => assert_eq!(
                ns.stop_seq, None,
                "{name} [anthropic]: stop_sequence は null のはず"
            ),
            (_, _) => assert_eq!(ns.stop_seq, None, "{name} [{}]: stop_sequence", style.name()),
        }

        texts.push((style, ns.text));
    }

    // 5) 全スタイルで本文が同一。
    let base = &texts[0];
    for (style, t) in &texts[1..] {
        assert_eq!(
            t, &base.1,
            "{name}: {} と {} の本文が違う",
            base.0.name(),
            style.name()
        );
    }
}

async fn check(case: &Case) {
    let stops: Vec<String> = case.stops.iter().map(|s| s.to_string()).collect();
    check_case(case.name, &case.script, &stops, case.max_tokens, case.text, case.expect.clone()).await;
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_inside_one_token() {
    check(&cases()[0]).await;
}

#[tokio::test]
async fn stop_split_over_two_tokens() {
    check(&cases()[1]).await;
}

#[tokio::test]
async fn stop_split_over_three_tokens() {
    check(&cases()[2]).await;
}

#[tokio::test]
async fn stop_at_first_token() {
    check(&cases()[3]).await;
}

#[tokio::test]
async fn stop_is_prefix_of_later_match() {
    check(&cases()[4]).await;
}

#[tokio::test]
async fn shorter_stop_shares_start_with_longer() {
    check(&cases()[5]).await;
}

#[tokio::test]
async fn overlapping_stop_strings() {
    check(&cases()[6]).await;
}

#[tokio::test]
async fn empty_stop_list() {
    check(&cases()[7]).await;
}

#[tokio::test]
async fn multibyte_stop_split_across_byte_boundary() {
    check(&cases()[8]).await;
}

#[tokio::test]
async fn multibyte_stop_completes_at_flush() {
    check(&cases()[9]).await;
}

#[tokio::test]
async fn stop_never_reached_max_tokens() {
    check(&cases()[10]).await;
}

#[tokio::test]
async fn held_prefix_flushed_when_not_a_stop() {
    check(&cases()[11]).await;
}

#[tokio::test]
async fn text_before_stop_ends_with_space() {
    check(&cases()[12]).await;
}

#[tokio::test]
async fn text_before_stop_starts_with_space() {
    check(&cases()[13]).await;
}

// ---------------------------------------------------------------------------
// 決定論的なプロパティテスト (ランダムなバイト分割)
// ---------------------------------------------------------------------------

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

/// 生成テキストをランダムなバイト長でトークンに分け、ランダムな stop 集合で
/// 全スタイル × 両モードを回す。マルチバイト文字がトークン境界で分断される
/// 分割も含む。停止位置・停止語・本文は全スタイルで一致しなければならない。
#[tokio::test]
async fn randomized_byte_split_parity() {
    let chars = ['A', 'B', 'C', '天', '気', 'é', 'x'];
    let stop_pool = [
        "A", "B", "AB", "BC", "ABC", "天", "天気", "気", "é", "x", "B天", "天B",
    ];
    let mut state = 999u64;
    let mut checked = 0;
    for _ in 0..120 {
        let nchars = 1 + (lcg(&mut state) % 6) as usize;
        let text: String = (0..nchars)
            .map(|_| chars[(lcg(&mut state) % chars.len() as u64) as usize])
            .collect();
        let bytes = text.as_bytes();
        let mut tokens: Vec<Vec<u8>> = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let len = 1 + (lcg(&mut state) % 4) as usize;
            let end = (i + len).min(bytes.len());
            tokens.push(bytes[i..end].to_vec());
            i = end;
        }
        let ns = (lcg(&mut state) % 3) as usize;
        let stops: Vec<String> = (0..ns)
            .map(|_| stop_pool[(lcg(&mut state) % stop_pool.len() as u64) as usize].to_string())
            .collect();
        let max_tokens = tokens.len() + 1;

        // 期待値: 全文で最も早い stop 出現。同位置で別 stop が競合するケースは
        // どちらを報告するかが仕様外なのでスキップする。
        let mut best: Option<(usize, &str)> = None;
        let mut tie = false;
        for s in stops.iter().filter(|s| !s.is_empty()) {
            if let Some(pos) = text.find(s.as_str()) {
                match best {
                    Some((bi, _)) if bi < pos => {}
                    Some((bi, bs)) if bi == pos => {
                        if bs != s.as_str() {
                            tie = true;
                        }
                    }
                    _ => {
                        best = Some((pos, s.as_str()));
                        tie = false;
                    }
                }
            }
        }
        if tie {
            continue;
        }
        let (expect_text, expect) = match best {
            Some((pos, s)) => (text[..pos].to_string(), Expect::Stop(s.to_string())),
            None => (text.clone(), Expect::EndTurn),
        };
        let name = format!("random[{text:?} {:?} {:?}]", tokens, stops);
        check_case(
            &name,
            &Script::Bytes(tokens),
            &stops,
            max_tokens,
            &expect_text,
            expect,
        )
        .await;
        checked += 1;
    }
    assert!(checked >= 100, "検証ケースが少なすぎる: {checked}");
}
