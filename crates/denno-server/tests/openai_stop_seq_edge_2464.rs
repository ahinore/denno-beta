//! Task 2464: OpenAI `/v1/chat/completions` の `stop` 境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `openai_params_edge_1534.rs`: `stop` の文字列 / 1 要素配列の一致、
//!   空系の受理、巨大リスト・巨大語の受理、非文字列スカラの 400 を広く固定
//! - `openai_params_bounds_2259.rs`: temperature / top_p などの数値境界
//! - `openai_chat.rs`: `chat.completion` / `chat.completion.chunk` の封筒形
//! - 本ファイル: `stop` の**境界入力と 2 モードの一致**に限定する
//!   - `stop` 文字列が 1 要素配列と同一の打ち切り結果になること
//!   - 空配列 / 空文字列 / 未指定が「停止なし」として同一結果になること
//!   - 4 件を超える `stop` 配列でも全件が有効で、最も早い一致で打ち切ること
//!   - マルチバイト UTF-8 の停止語 (1 トークン内 / トークン境界 /
//!     トークンまたぎ / 複数出現) が char 境界で切り詰められること
//!   - すべてのケースでストリーミングと非ストリーミングの `finish_reason`
//!     が一致し、SSE 本文が非ストリーミング本文の prefix であること
//!
//! SSE の既知の差異: 停止語が**同一ステップ内**で一致した場合、エンジンは
//! そのステップで送出予定だった「停止語より前の本文」を送らないため、SSE
//! 本文は非ストリーミング本文の**真の prefix** になる (停止語自体は両モード
//! とも本文に残らない)。本ファイルはこの契約を `assert_prefix_parity` で
//! 固定し、停止語が前ステップまでに送出済みの場合は `assert_exact_parity`
//! で完全一致を要求する。
//!
//! fixture は他テストと同一 (dummy モデル / ScriptModel + tool トークナイザ)。
//! greedy 固定で GPU 不要・決定論的。`src/` は変更しない (test-only スコープ)。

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

const CHAT: &str = "/v1/chat/completions";

/// dummy モデルの greedy 全文 (EOS の直前まで)。
const GREEDY: &str = "t5 t6 t7 t8 t9 t10 t11";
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
/// 本文になる (空白は入らない)。"天" / "気" / "天気" / "Checking." が使える。
///
/// ScriptModel は単一セッション専用なので、リクエストごとに app を作る。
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

/// SSE の `data:` 行を JSON の列として返す (`[DONE]` と keep-alive は落とす)。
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
    assert!(!text.contains("\"error\""), "error が混入した: {text}");
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "DONE が無い: {text}"
    );
    sse_chunks(&text)
}

fn ns_content(v: &Value) -> &str {
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("choices[0].message.content が文字列でない: {v}"))
}

fn ns_finish(v: &Value) -> &str {
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_else(|| panic!("finish_reason が文字列でない: {v}"))
}

/// SSE chunk の本文を連結する。
fn stream_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// SSE の最後の finish_reason (null 以外) を返す。
fn stream_finish(chunks: &[Value]) -> &str {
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

/// `chat.completion.chunk` 封筒の妥当性。
fn assert_chunk_envelope(chunks: &[Value]) {
    assert!(!chunks.is_empty(), "chunk が無い");
    for c in chunks {
        assert_eq!(c["object"], "chat.completion.chunk", "chunk = {c}");
        assert!(
            c["id"]
                .as_str()
                .unwrap_or_default()
                .starts_with("chatcmpl-"),
            "id = {}",
            c["id"]
        );
        assert_eq!(c["model"], "denno-test");
        assert!(c["created"].as_u64().unwrap_or(0) > 0, "chunk = {c}");
        assert!(c["system_fingerprint"].is_string(), "chunk = {c}");
        assert_eq!(c["choices"][0]["index"], 0, "chunk = {c}");
    }
    assert_eq!(
        chunks[0]["choices"][0]["delta"]["role"], "assistant",
        "先頭 chunk に role が無い"
    );
    assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "");
}

fn assert_no_replacement(s: &str) {
    assert!(!s.contains(REPLACEMENT), "U+FFFD が混入した: {s:?}");
}

/// 非ストリーミングと SSE の `finish_reason` が一致し、SSE 本文が
/// 非ストリーミング本文の**真の prefix** であることを検証する。
fn assert_prefix_parity(ns: &Value, chunks: &[Value]) {
    assert_chunk_envelope(chunks);
    assert_eq!(
        stream_finish(chunks),
        ns_finish(ns),
        "finish_reason が違う: ns = {ns}"
    );
    let ns_text = ns_content(ns);
    let st = stream_content(chunks);
    assert!(
        ns_text.starts_with(&st),
        "SSE 本文が非ストリーミング本文の prefix でない: {st:?} / {ns_text:?}"
    );
    assert_no_replacement(&st);
    assert_no_replacement(ns_text);
}

/// `finish_reason` と本文が両モードで完全一致することを検証する。
fn assert_exact_parity(ns: &Value, chunks: &[Value]) {
    assert_chunk_envelope(chunks);
    assert_eq!(
        stream_finish(chunks),
        ns_finish(ns),
        "finish_reason が違う: ns = {ns}"
    );
    assert_eq!(
        stream_content(chunks),
        ns_content(ns),
        "本文が違う: ns = {ns}"
    );
    assert_no_replacement(ns_content(ns));
}

// ---------------------------------------------------------------------------
// stop: 文字列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_string_truncates_and_keeps_finish_reason_parity() {
    let mut body = base_body();
    body["stop"] = json!("t8");

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "t5 t6 t7 ", "ns = {ns}");
    assert_no_replacement(ns_content(&ns));

    let chunks = stream(&dummy_app(), body).await;
    // 停止語 "t8" は直前の空白と同一トークンで届くため、SSE は "t5 t6 t7" まで。
    assert_prefix_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "t5 t6 t7");
}

#[tokio::test]
async fn stop_string_matching_at_the_very_start_yields_empty_text() {
    let mut body = base_body();
    body["stop"] = json!("t5");

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "", "ns = {ns}");

    let chunks = stream(&dummy_app(), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "");
}

#[tokio::test]
async fn stop_string_without_a_match_generates_the_full_sequence() {
    let mut body = base_body();
    body["stop"] = json!("never-there");

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_content(&ns), GREEDY, "ns = {ns}");
    // EOS による自然終端も OpenAI では "stop"。
    assert_eq!(ns_finish(&ns), "stop");

    let chunks = stream(&dummy_app(), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), GREEDY);
}

#[tokio::test]
async fn stop_string_and_single_element_array_are_identical_in_both_modes() {
    let mut as_string = base_body();
    as_string["stop"] = json!("t9");
    let mut as_array = base_body();
    as_array["stop"] = json!(["t9"]);

    let ns_str = nonstream(&dummy_app(), as_string.clone()).await;
    let ns_arr = nonstream(&dummy_app(), as_array.clone()).await;
    assert_eq!(ns_content(&ns_str), "t5 t6 t7 t8 ", "ns = {ns_str}");
    assert_eq!(ns_content(&ns_str), ns_content(&ns_arr));
    assert_eq!(ns_finish(&ns_str), ns_finish(&ns_arr));
    assert_eq!(ns_str["usage"], ns_arr["usage"]);

    let chunks_str = stream(&dummy_app(), as_string).await;
    let chunks_arr = stream(&dummy_app(), as_array).await;
    assert_prefix_parity(&ns_str, &chunks_str);
    assert_prefix_parity(&ns_arr, &chunks_arr);
    assert_eq!(stream_content(&chunks_str), stream_content(&chunks_arr));
    assert_eq!(stream_finish(&chunks_str), stream_finish(&chunks_arr));
}

// ---------------------------------------------------------------------------
// stop: 空配列 / 空文字列 / 未指定
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_array_stop_behaves_like_omitted_stop() {
    let omitted = nonstream(&dummy_app(), base_body()).await;

    let mut body = base_body();
    body["stop"] = json!([]);
    let ns = nonstream(&dummy_app(), body.clone()).await;

    assert_eq!(ns_content(&ns), GREEDY, "ns = {ns}");
    assert_eq!(ns_finish(&ns), "stop");
    assert_eq!(ns_content(&ns), ns_content(&omitted));
    assert_eq!(ns["usage"], omitted["usage"], "usage が違う: {ns}");

    let chunks = stream(&dummy_app(), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), GREEDY);
}

#[tokio::test]
async fn empty_string_stop_behaves_like_omitted_stop() {
    let omitted = nonstream(&dummy_app(), base_body()).await;

    let mut body = base_body();
    body["stop"] = json!("");
    let ns = nonstream(&dummy_app(), body.clone()).await;

    assert_eq!(ns_content(&ns), GREEDY, "ns = {ns}");
    assert_eq!(ns_content(&ns), ns_content(&omitted));
    assert_eq!(ns["usage"], omitted["usage"], "usage が違う: {ns}");

    let chunks = stream(&dummy_app(), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), GREEDY);
}

#[tokio::test]
async fn empty_entries_around_a_real_stop_do_not_change_the_cut() {
    let mut single = base_body();
    single["stop"] = json!(["t7"]);
    let reference = nonstream(&dummy_app(), single).await;

    let mut body = base_body();
    body["stop"] = json!(["", "t7", ""]);
    let ns = nonstream(&dummy_app(), body.clone()).await;

    assert_eq!(ns_content(&ns), ns_content(&reference), "ns = {ns}");
    assert_eq!(ns_finish(&ns), "stop");
    assert_eq!(ns["usage"], reference["usage"]);

    let chunks = stream(&dummy_app(), body).await;
    assert_prefix_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "t5 t6");
}

// ---------------------------------------------------------------------------
// stop: 4 件超の配列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_list_beyond_four_entries_is_fully_honored() {
    // 5 件目以降も捨てられない (OpenAI 仕様の上限 4 件を超えても受理する)。
    let mut body = base_body();
    body["stop"] = json!(["zz0", "zz1", "zz2", "zz3", "t7"]);

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "t5 t6 ", "5 件目が効いていない: {ns}");

    let chunks = stream(&dummy_app(), body).await;
    assert_prefix_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "t5 t6");
}

#[tokio::test]
async fn stop_list_beyond_four_entries_uses_the_earliest_match() {
    // 6 件中 t9 (2 件目) と t6 (5 件目) が一致する。早い t6 で止まる。
    for stop in [
        json!(["zz", "t9", "zz2", "zz3", "t6", "zz5"]),
        json!(["zz", "zz1", "zz2", "zz3", "t6", "t9"]),
    ] {
        let mut body = base_body();
        body["stop"] = stop.clone();
        let ns = nonstream(&dummy_app(), body.clone()).await;
        assert_eq!(ns_finish(&ns), "stop", "stop = {stop}: {ns}");
        assert_eq!(ns_content(&ns), "t5 ", "stop = {stop}: {ns}");

        let chunks = stream(&dummy_app(), body).await;
        assert_prefix_parity(&ns, &chunks);
        assert_eq!(stream_content(&chunks), "t5", "stop = {stop}");
    }
}

#[tokio::test]
async fn stop_list_beyond_four_entries_without_a_match_changes_nothing() {
    let mut body = base_body();
    body["stop"] = json!(["a", "b", "c", "d", "e", "f", "g"]);

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_content(&ns), GREEDY, "ns = {ns}");
    assert_eq!(ns_finish(&ns), "stop");

    let chunks = stream(&dummy_app(), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), GREEDY);
}

// ---------------------------------------------------------------------------
// stop: マルチバイト UTF-8
// ---------------------------------------------------------------------------

#[tokio::test]
async fn utf8_stop_inside_a_single_token_truncates_on_char_boundary() {
    // "天気" は 1 トークン。停止語 "気" はそのトークン内 (バイト 3) で一致する。
    let mut body = base_body();
    body["stop"] = json!("気");

    let ns = nonstream(&script_app(&["天気", "eos"]), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "天", "ns = {ns}");
    assert_eq!(
        ns_content(&ns).len(),
        "天".len(),
        "char 境界で切れていない: {ns}"
    );

    // 同一トークン内の打ち切りなので SSE は停止語より前の本文を送らない。
    let chunks = stream(&script_app(&["天気", "eos"]), body).await;
    assert_prefix_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "");
}

#[tokio::test]
async fn utf8_stop_at_a_token_boundary_keeps_the_flushed_prefix() {
    // "気" は独立トークン。直前の "Checking.天" は送出済み。
    let mut body = base_body();
    body["stop"] = json!(["気"]);

    let ns = nonstream(&script_app(&["Checking.", "天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "Checking.天", "ns = {ns}");

    let chunks = stream(&script_app(&["Checking.", "天", "気", "eos"]), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "Checking.天");
}

#[tokio::test]
async fn utf8_stop_spanning_two_tokens_holds_back_the_prefix() {
    // "天" は "天気" の真の prefix なので holdback され、完成時に打ち切る。
    let mut body = base_body();
    body["stop"] = json!("天気");

    let ns = nonstream(&script_app(&["Checking.", "天", "気", "eos"]), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "Checking.", "ns = {ns}");

    let chunks = stream(&script_app(&["Checking.", "天", "気", "eos"]), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "Checking.");
}

#[tokio::test]
async fn utf8_stop_with_multiple_hits_stops_at_the_first_occurrence() {
    // 本文 "Checking.天気天気"。停止語 "天気" は 1 回目で止まる。
    let pieces = ["Checking.", "天", "気", "天", "気", "eos"];
    let mut body = base_body();
    body["stop"] = json!(["天気"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "Checking.", "ns = {ns}");

    let chunks = stream(&script_app(&pieces), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "Checking.");
}

#[tokio::test]
async fn utf8_stop_that_never_completes_is_flushed_without_replacement_char() {
    // "天" → "天気" は holdback されるが "天気温" は完成せず EOS。
    let pieces = ["天", "気", "eos"];
    let mut body = base_body();
    body["stop"] = json!(["天気温"]);

    let ns = nonstream(&script_app(&pieces), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "天気", "ns = {ns}");

    let chunks = stream(&script_app(&pieces), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "天気");
    assert_no_replacement(&stream_content(&chunks));
}

// ---------------------------------------------------------------------------
// finish_reason の一致 (stop 以外の終端)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn finish_reason_length_has_parity_without_a_stop_match() {
    let mut body = base_body();
    body["max_tokens"] = json!(3);
    body["stop"] = json!(["never-there"]);

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_finish(&ns), "length", "ns = {ns}");
    assert_eq!(ns_content(&ns), "t5 t6 t7", "ns = {ns}");

    let chunks = stream(&dummy_app(), body).await;
    assert_exact_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "t5 t6 t7");
    assert_eq!(stream_finish(&chunks), "length");
}

#[tokio::test]
async fn stop_match_wins_over_max_tokens_when_it_comes_first() {
    // 停止語は 2 トークン目で一致し、max_tokens = 3 より先に終わる。
    let mut body = base_body();
    body["max_tokens"] = json!(3);
    body["stop"] = json!("t6");

    let ns = nonstream(&dummy_app(), body.clone()).await;
    assert_eq!(ns_finish(&ns), "stop", "ns = {ns}");
    assert_eq!(ns_content(&ns), "t5 ", "ns = {ns}");

    let chunks = stream(&dummy_app(), body).await;
    assert_prefix_parity(&ns, &chunks);
    assert_eq!(stream_content(&chunks), "t5");
    assert_eq!(stream_finish(&chunks), "stop");
}
