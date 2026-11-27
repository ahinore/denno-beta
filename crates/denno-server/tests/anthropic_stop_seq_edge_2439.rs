//! Task 2439: Anthropic `/v1/messages` の `stop_sequences` 境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_params_edge_1539.rs`: 停止位置と `stop_reason` の切り替わり
//! - `anthropic_meta_edge_2154.rs`: system 表現に依らない停止 / 型エラー
//! - `anthropic_thinking_audit_1836.rs`: thinking 設定と stop_sequences の関係
//! - `anthropic_sse_edge_1619.rs`: SSE イベント列の契約
//! - 本ファイル: `stop_sequences` の**境界入力**に限定する
//!   - 空文字列エントリだけのリスト / 空エントリと実停止語の混在
//!   - 重複エントリ (ASCII / マルチバイト) が停止結果・イベント列・
//!     `output_tokens` を変えないこと
//!   - マルチバイト UTF-8 の停止語 (トークン境界をまたぐ / 1 トークン内 /
//!     本文末尾 / 複数出現) と char 境界での切り詰め
//!   - 最も早い**バイト位置**の一致が優先され、真の prefix 関係にある停止語は
//!     先に一致した短い方で止まること
//!   - すべてのケースで SSE と非ストリーミングの本文 / `stop_reason` /
//!     `stop_sequence` / `output_tokens` が一致すること
//!
//! 例外: 停止語が**同一トークン内**で一致し、そのトークンに停止語より前の本文が
//! 含まれる場合、SSE はその前置き本文を送出しない (既知の差異)。このケースだけ
//! 「SSE 本文は非ストリーミング本文の真の prefix」として固定する。
//! `src/` は変更しない (test-only スコープ)。
//!
//! fixture は他の Anthropic テストと同一 (dummy モデル / ScriptModel +
//! tool トークナイザ)。greedy 固定で GPU 不要・決定論的。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_engine, tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
/// dummy モデルの greedy 全文 (EOS の直前まで)
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";
/// dummy モデルの生成トークン数 (7 トークン + EOS)
const GREEDY_OUTPUT_TOKENS: u64 = 8;
/// 未完成バイト列の置換文字。本文に混入してはいけない。
const REPLACEMENT: char = '\u{FFFD}';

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

fn dummy_app() -> Router {
    app_from_engine(dummy_engine("denno-test", None).unwrap())
}

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// ScriptModel + tool トークナイザ (ByteLevel decoder)。piece は連結されて
/// 本文になる (空白は入らない)。"天" / "気" / "天気" が利用できる。
fn script_app(pieces: &[&str]) -> Router {
    let script: Vec<u32> = pieces.iter().map(|p| tid(p)).collect();
    let tok = tool_tokenizer_with(&[]).unwrap();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tok,
        "denno-test",
        None,
    );
    app_from_engine(engine)
}

fn base_body() -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "t0"}],
    })
}

async fn post_raw(app: &Router, uri: &str, body: &str) -> (StatusCode, String) {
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

async fn nonstream(app: &Router, mut body: Value) -> Value {
    body["stream"] = json!(false);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    serde_json::from_str(&text).expect("JSON 応答でない")
}

/// SSE を `(event 行, data JSON)` の列として返す (ping は落とす)。
fn sse_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(pending.is_none(), "event 行が連続している");
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data).expect("SSE data が JSON ではない");
            if v["type"] == "ping" {
                pending = None;
                continue;
            }
            let name = pending.take().expect("data 行に対応する event 行が無い");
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

async fn stream(app: &Router, mut body: Value) -> Vec<(String, Value)> {
    body["stream"] = json!(true);
    let (status, text) = post_raw(app, MESSAGES, &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "body = {text}");
    assert!(
        !text.contains("event: error"),
        "error イベントがある: {text}"
    );
    sse_frames(&text)
}

fn types(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(t, _)| t.as_str()).collect()
}

fn delta_of(frames: &[(String, Value)]) -> &Value {
    let deltas: Vec<&Value> = frames
        .iter()
        .filter(|(t, _)| t == "message_delta")
        .map(|(_, e)| e)
        .collect();
    assert_eq!(deltas.len(), 1, "message_delta はちょうど 1 回");
    deltas[0]
}

fn stream_text(frames: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (ty, ev) in frames {
        if ty == "content_block_delta" && ev["delta"]["type"] == "text_delta" {
            out.push_str(ev["delta"]["text"].as_str().unwrap());
        }
    }
    out
}

fn text_of(v: &Value) -> String {
    v["content"]
        .as_array()
        .expect("content が配列でない")
        .iter()
        .filter(|b| b["type"] == "text")
        .map(|b| b["text"].as_str().expect("text が文字列でない"))
        .collect()
}

/// 非ストリーミングと SSE の 4 点 (本文 / stop_reason / stop_sequence /
/// output_tokens) が一致することを検証する。
///
/// SSE の text block は末尾空白を trim する規約なので、比較は `trim_end`。
fn assert_parity(ns: &Value, frames: &[(String, Value)]) {
    let ty = types(frames);
    assert_eq!(
        ty.first(),
        Some(&"message_start"),
        "先頭が message_start でない"
    );
    assert_eq!(
        ty.last(),
        Some(&"message_stop"),
        "末尾が message_stop でない"
    );

    let delta = delta_of(frames);
    assert_eq!(
        delta["delta"]["stop_reason"], ns["stop_reason"],
        "stop_reason が違う: ns = {ns}"
    );
    assert_eq!(
        delta["delta"]["stop_sequence"], ns["stop_sequence"],
        "stop_sequence が違う: ns = {ns}"
    );
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "output_tokens が違う: ns = {ns}"
    );

    let ns_text = text_of(ns);
    let st = stream_text(frames);
    assert_eq!(st, ns_text.trim_end(), "本文が違う: ns = {ns}");
    assert!(
        !st.contains(REPLACEMENT),
        "本文に U+FFFD が混入した: {st:?}"
    );
}

/// 停止語の一致が**同一トークン内**にある場合の比較。
///
/// エンジンは停止を検出したステップで `text[..at]` まで切り詰めて `sent_len` を
/// 進めるため、そのトークンに含まれる「停止語より前の本文」は SSE へ送出されない。
/// 非ストリーミングは `out.text` をそのまま返すので、このケースだけ SSE 本文が
/// 非ストリーミング本文の**真の prefix** になる (停止語 / stop_reason /
/// output_tokens は一致する)。
fn assert_prefix_parity(ns: &Value, frames: &[(String, Value)]) {
    let delta = delta_of(frames);
    assert_eq!(delta["delta"]["stop_reason"], ns["stop_reason"]);
    assert_eq!(delta["delta"]["stop_sequence"], ns["stop_sequence"]);
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "output_tokens が違う: ns = {ns}"
    );

    let ns_text = text_of(ns);
    let st = stream_text(frames);
    assert!(
        ns_text.starts_with(&st),
        "SSE 本文が非ストリーミング本文の prefix でない: {st:?} / {ns_text:?}"
    );
    assert!(!st.contains(REPLACEMENT));
    assert!(!ns_text.contains(REPLACEMENT));
}

// ---------------------------------------------------------------------------
// 空文字列エントリ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_entries_only_are_ignored_in_both_modes() {
    let mut body = base_body();
    body["stop_sequences"] = json!(["", "", ""]);

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null, "ns = {ns}");
    assert_eq!(text_of(&ns), GREEDY);
    assert_eq!(ns["usage"]["output_tokens"], GREEDY_OUTPUT_TOKENS);

    let frames = stream(&dummy_app(), body).await;
    assert_eq!(
        types(&frames)
            .iter()
            .filter(|t| **t == "content_block_stop")
            .count(),
        1,
        "block は 1 個だけ"
    );
    assert_parity(&ns, &frames);
    assert_eq!(stream_text(&frames), GREEDY);
}

#[tokio::test]
async fn empty_entries_do_not_delay_streaming() {
    // 空エントリは holdback の対象外なので、delta 数と本文は
    // stop_sequences 無しの場合と完全に同じ。
    let baseline = stream(&dummy_app(), base_body()).await;
    let mut body = base_body();
    body["stop_sequences"] = json!(["", ""]);
    let with_empty = stream(&dummy_app(), body).await;

    let deltas = |f: &[(String, Value)]| {
        types(f)
            .iter()
            .filter(|t| **t == "content_block_delta")
            .count()
    };
    assert_eq!(deltas(&with_empty), deltas(&baseline), "delta 数が変わった");
    assert_eq!(stream_text(&with_empty), stream_text(&baseline));
    assert_eq!(stream_text(&with_empty), GREEDY);
}

#[tokio::test]
async fn empty_entry_next_to_real_stop_uses_the_real_one() {
    // 空文字列は「位置 0 の空一致」として扱われず、実停止語だけが効く。
    let mut body = base_body();
    body["stop_sequences"] = json!(["", "天", ""]);

    let ns = nonstream(&script_app(&["天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "天", "空文字列を echo している: {ns}");
    assert_eq!(text_of(&ns), "");
    assert_eq!(ns["usage"]["output_tokens"], 1);

    let frames = stream(&script_app(&["天", "気", "eos"]), body).await;
    assert_eq!(stream_text(&frames), "");
    assert_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 重複エントリ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_entries_do_not_add_stop_events_or_tokens() {
    let single = {
        let mut body = base_body();
        body["stop_sequences"] = json!(["t7"]);
        nonstream(&dummy_app(), body).await
    };

    let mut body = base_body();
    body["stop_sequences"] = json!(["", "t7", "t7", ""]);
    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "t7");
    assert_eq!(text_of(&ns), text_of(&single));
    assert_eq!(
        ns["usage"]["output_tokens"],
        single["usage"]["output_tokens"]
    );
    assert_eq!(ns["usage"]["output_tokens"], 3);

    let frames = stream(&dummy_app(), body).await;
    let stops = types(&frames)
        .iter()
        .filter(|t| **t == "content_block_stop")
        .count();
    assert_eq!(stops, 1, "停止語の重複で block stop が増えた");
    assert_parity(&ns, &frames);
    assert_eq!(stream_text(&frames), "t5 t6");
}

#[tokio::test]
async fn duplicate_multibyte_entries_keep_echo_and_output_tokens() {
    let single = {
        let mut body = base_body();
        body["stop_sequences"] = json!(["天気"]);
        nonstream(&script_app(&["Checking.", "天", "気", "eos"]), body).await
    };

    let mut body = base_body();
    body["stop_sequences"] = json!(["天気", "天気", "天気"]);
    let ns = nonstream(&script_app(&["Checking.", "天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "天気");
    assert_eq!(text_of(&ns), "Checking.");
    assert_eq!(text_of(&ns), text_of(&single));
    assert_eq!(ns["usage"]["output_tokens"], 3);

    let frames = stream(&script_app(&["Checking.", "天", "気", "eos"]), body).await;
    assert_parity(&ns, &frames);
    assert_eq!(stream_text(&frames), "Checking.");
}

// ---------------------------------------------------------------------------
// マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multibyte_stop_inside_a_single_token_truncates_on_char_boundary() {
    // "天気" は 1 トークン。停止語 "気" はそのトークン内 (バイト 3) で一致する。
    // 非ストリーミングは char 境界で切った "天" を返す。
    let mut body = base_body();
    body["stop_sequences"] = json!(["気"]);

    let ns = nonstream(&script_app(&["天気", "eos"]), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "気");
    assert_eq!(text_of(&ns), "天");
    assert_eq!(text_of(&ns).len(), "天".len(), "char 境界で切れていない");
    assert_eq!(ns["usage"]["output_tokens"], 1);

    // SSE は同一ステップ内の「停止語より前の本文」を送出しない (prefix 契約)。
    let frames = stream(&script_app(&["天気", "eos"]), body).await;
    assert_eq!(stream_text(&frames), "");
    assert_prefix_parity(&ns, &frames);
}

#[tokio::test]
async fn multibyte_stop_at_end_of_text_keeps_the_prefix() {
    // "気" が本文の末尾で一致する。直前までの "Checking.天" が本文に残る。
    let mut body = base_body();
    body["stop_sequences"] = json!(["気"]);

    let ns = nonstream(&script_app(&["Checking.", "天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "気");
    assert_eq!(text_of(&ns), "Checking.天");
    assert_eq!(ns["usage"]["output_tokens"], 3);

    let frames = stream(&script_app(&["Checking.", "天", "気", "eos"]), body).await;
    assert_eq!(stream_text(&frames), "Checking.天");
    assert_parity(&ns, &frames);
}

#[tokio::test]
async fn multibyte_multi_hit_stops_at_the_first_occurrence() {
    // 本文 "Checking.天気天気" に "天気" が 2 回出る。1 回目で打ち切る。
    let pieces = ["Checking.", "天", "気", "天", "気", "eos"];
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "天気");
    assert_eq!(text_of(&ns), "Checking.");
    assert_eq!(
        ns["usage"]["output_tokens"], 3,
        "2 回目の一致まで進んでいる"
    );

    let frames = stream(&script_app(&pieces), body).await;
    assert_eq!(stream_text(&frames), "Checking.");
    assert_parity(&ns, &frames);
}

#[tokio::test]
async fn multibyte_multi_hit_uses_the_earliest_byte_offset() {
    // 本文 "天気天気"。停止語 "気天" は 2 回目側 (バイト 3) でのみ一致する。
    let pieces = ["天", "気", "天", "気", "eos"];

    let mut body = base_body();
    body["stop_sequences"] = json!(["気天"]);
    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "stop_sequence", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], "気天");
    assert_eq!(text_of(&ns), "天");
    assert_eq!(ns["usage"]["output_tokens"], 3);
    let frames = stream(&script_app(&pieces), body).await;
    assert_parity(&ns, &frames);

    // 同じ本文で "天気" なら位置 0 で一致し、本文は空になる。
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気"]);
    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_sequence"], "天気");
    assert_eq!(text_of(&ns), "");
    assert_eq!(ns["usage"]["output_tokens"], 2);
    let frames = stream(&script_app(&pieces), body).await;
    assert_parity(&ns, &frames);
}

#[tokio::test]
async fn multibyte_stop_that_never_completes_is_flushed_without_replacement_char() {
    // "天" → "天気" と holdback され続けるが、"天気温" は完成せず EOS。
    // 保留分は finish で本文へ戻り、end_turn のまま。
    let pieces = ["天", "気", "eos"];
    let mut body = base_body();
    body["stop_sequences"] = json!(["天気温"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns["stop_reason"], "end_turn", "ns = {ns}");
    assert_eq!(ns["stop_sequence"], Value::Null);
    assert_eq!(text_of(&ns), "天気");
    assert_eq!(ns["usage"]["output_tokens"], 3);

    let frames = stream(&script_app(&pieces), body).await;
    assert_eq!(stream_text(&frames), "天気");
    assert_parity(&ns, &frames);
}

// ---------------------------------------------------------------------------
// 最も早い一致 / 同位置の優先順
// ---------------------------------------------------------------------------

#[tokio::test]
async fn earliest_match_beats_a_longer_later_match() {
    // "t9 t10" は長いが "t7" より後ろ。指定順を入れ替えても "t7" で止まる。
    for stops in [json!(["t9 t10", "t7"]), json!(["t7", "t9 t10"])] {
        let mut body = base_body();
        body["stop_sequences"] = stops.clone();
        let ns = nonstream(&dummy_app(), body.clone()).await;
        assert_eq!(ns["stop_reason"], "stop_sequence", "stops = {stops}");
        assert_eq!(ns["stop_sequence"], "t7", "stops = {stops}");
        assert_eq!(text_of(&ns), "t5 t6 ", "stops = {stops}");
        assert_eq!(ns["usage"]["output_tokens"], 3, "stops = {stops}");

        let frames = stream(&dummy_app(), body).await;
        assert_parity(&ns, &frames);
        assert_eq!(stream_text(&frames), "t5 t6");
    }
}

#[tokio::test]
async fn multibyte_earliest_match_beats_ascii_later() {
    // 本文 "天気t7"。マルチバイト "天気" (バイト 0) が ASCII "t7" (バイト 6) に勝つ。
    let pieces = ["天", "気", "t7", "eos"];
    for stops in [json!(["t7", "天気"]), json!(["天気", "t7"])] {
        let mut body = base_body();
        body["stop_sequences"] = stops.clone();
        let ns = nonstream(&script_app(&pieces), body.clone()).await;
        assert_eq!(ns["stop_reason"], "stop_sequence", "stops = {stops}");
        assert_eq!(ns["stop_sequence"], "天気", "stops = {stops}");
        assert_eq!(text_of(&ns), "", "stops = {stops}");
        assert_eq!(ns["usage"]["output_tokens"], 2, "stops = {stops}");

        let frames = stream(&script_app(&pieces), body).await;
        assert_parity(&ns, &frames);
    }
}

#[tokio::test]
async fn shorter_prefix_stop_wins_by_arriving_first() {
    // "天" は "天気" の真の prefix。位置 0 の同点ではなく、1 トークン目で
    // 先に一致するため、指定順・長さに関係なく "天" で止まる。
    let pieces = ["天", "気", "eos"];

    for stops in [json!(["天気", "天"]), json!(["天", "天気"])] {
        let mut body = base_body();
        body["stop_sequences"] = stops.clone();
        let ns = nonstream(&script_app(&pieces), body.clone()).await;
        assert_eq!(ns["stop_reason"], "stop_sequence", "stops = {stops}");
        assert_eq!(ns["stop_sequence"], "天", "stops = {stops}");
        assert_eq!(text_of(&ns), "", "stops = {stops}");
        assert_eq!(ns["usage"]["output_tokens"], 1, "stops = {stops}");

        let frames = stream(&script_app(&pieces), body).await;
        assert_parity(&ns, &frames);
    }
}
