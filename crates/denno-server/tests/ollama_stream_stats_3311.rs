//! task 3311: Ollama `/api/chat` / `/api/generate` の NDJSON ストリームが
//! `num_predict` (max_tokens) または `options.stop` で **単語の途中** で
//! 打ち切られたときの最終行 (stats) の一貫性を監査する。
//!
//! 対象実装: `crates/denno-server/src/ollama.rs` の `NdjsonStream` /
//! `final_line` / `done_fields` / `chat` / `generate`。打ち切りの実体は
//! `crates/denno-engine/src/engine.rs` の `emit_delta_and_check_stop` /
//! `flush_stream`。
//!
//! 固定する契約:
//!
//! - `num_predict = n` は n トークン生成した時点で止まり、本文は **n トークン
//!   ぶんの piece を連結したもの** (= 語の途中で切れ得る)。`eval_count == n`、
//!   `done_reason == "length"`。
//! - `options.stop` がトークン境界をまたいで語の途中に一致したら、本文は停止列の
//!   手前で切れる (語の途中)。`eval_count` は停止列を完成させたトークンも含む
//!   (= 生成済みトークン数)。`done_reason == "stop"`。
//! - 停止列の **真の prefix** を holdback したまま `num_predict` に到達しても、
//!   保留分は最終フラッシュで失われない (取消時に本文が欠けない)。
//! - すべての最終行で `eval_count` / `prompt_eval_count` / `total_duration` /
//!   `eval_duration` / `load_duration` / `prompt_eval_duration` は非負整数。
//!   `load_duration == prompt_eval_duration == 0`、`eval_duration == total_duration`。
//! - `done: true` は **最終行だけ**。中間行は `done: false`。
//! - stream と非 stream は本文・`eval_count`・`prompt_eval_count`・`done_reason`
//!   が一致する。
//!
//! ダミー ScriptModel + ByteLevel トークナイザで決定的。sleep 無し。GPU 不要。
//! ScriptModel は forward 回数でスクリプトを進めるため、**要求ごとに新しい
//! Engine を作る** (要求間で状態を共有しない)。

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";

// ---------------------------------------------------------------------------
// 決定的フィクスチャ
// ---------------------------------------------------------------------------

/// 追加語彙 (id は 40 から順に採番される)。これらは **語の断片** で、
/// ByteLevel decoder が連結すると 1 語 ("HelloWorld!") になる。
const EXTRA: &[&str] = &["Hel", "lo", "Wor", "ld", "!"];

/// `tool_tokenizer_with` と同じ規則で piece → id を引く。
fn tid(piece: &str) -> u32 {
    if let Some((_, id)) = TOOL_VOCAB.iter().find(|(p, _)| *p == piece) {
        return *id;
    }
    let mut next = 40u32;
    for &e in EXTRA {
        if TOOL_VOCAB.iter().any(|(p, _)| *p == e) {
            continue;
        }
        if e == piece {
            return next;
        }
        next += 1;
    }
    panic!("vocab missing: {piece}");
}

/// スクリプト再生モデル + 断片語彙トークナイザの Router (要求ごとに新規)。
fn script_app(script: &[&str]) -> Router {
    let ids: Vec<u32> = script.iter().map(|p| tid(p)).collect();
    let model = ScriptModel::new(ids, tid("t0")); // fallback = t0 (greedy では使われない)
    let tok = tool_tokenizer_with(EXTRA).unwrap();
    let engine = Engine::from_parts(Box::new(model), tok, MODEL, None);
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

// ---------------------------------------------------------------------------
// HTTP / NDJSON ヘルパ
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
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
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

/// `/api/generate` を **新しい Engine** で 1 回叩く。
async fn gen_once(script: &[&str], body: &Value) -> Resp {
    let app = script_app(script);
    post(&app, "/api/generate", body).await
}

/// `/api/chat` を **新しい Engine** で 1 回叩く。
async fn chat_once(script: &[&str], body: &Value) -> Resp {
    let app = script_app(script);
    post(&app, "/api/chat", body).await
}

/// NDJSON を厳密に検査して分解する (空行なし・末尾改行・後続バイト無し)。
fn ndjson_strict(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(body.ends_with('\n'), "末尾が改行でない: {body:?}");
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "空行が混ざっている: {body:?}"
    );
    let framed: usize = body.lines().map(|l| l.len() + 1).sum();
    assert_eq!(framed, body.len(), "最終行の後ろに余分なバイト: {body:?}");
    body.lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

/// `done: true` が最終行だけにあり、1 回しか現れないことを検査する。
fn assert_done_only_last(lines: &[Value]) {
    assert!(!lines.is_empty(), "行が空");
    for (i, l) in lines.iter().enumerate().take(lines.len() - 1) {
        assert_eq!(l["done"], false, "中間行 {i} が done:true: {l}");
    }
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true, "最終行が done:true でない: {last}");
    let done_count = lines.iter().filter(|l| l["done"] == true).count();
    assert_eq!(done_count, 1, "done:true が複数行にある: {lines:?}");
}

/// 最終行の stats が非負整数であることを検査する。
fn assert_stats_non_negative(last: &Value, label: &str) {
    for k in [
        "eval_count",
        "prompt_eval_count",
        "total_duration",
        "eval_duration",
        "load_duration",
        "prompt_eval_duration",
    ] {
        assert!(last[k].is_u64(), "{label}: {k} が非負整数でない: {last}");
    }
    assert_eq!(last["load_duration"], 0, "{label}: load_duration: {last}");
    assert_eq!(
        last["prompt_eval_duration"], 0,
        "{label}: prompt_eval_duration: {last}"
    );
    assert_eq!(
        last["eval_duration"], last["total_duration"],
        "{label}: eval_duration は総時間の近似: {last}"
    );
}

/// `/api/generate` のストリーム本文を連結する (最終行は本文を持たない)。
fn gen_stream_text(lines: &[Value]) -> String {
    lines
        .iter()
        .take(lines.len() - 1)
        .map(|l| l["response"].as_str().unwrap().to_string())
        .collect()
}

/// `/api/chat` のストリーム本文を連結する。
fn chat_stream_text(lines: &[Value]) -> String {
    lines
        .iter()
        .take(lines.len() - 1)
        .map(|l| l["message"]["content"].as_str().unwrap().to_string())
        .collect()
}

fn gen_body(num_predict: Option<i64>, stop: Option<Value>, stream: bool) -> Value {
    let mut opts = json!({"temperature": 0});
    if let Some(n) = num_predict {
        opts["num_predict"] = json!(n);
    }
    if let Some(s) = stop {
        opts["stop"] = s;
    }
    json!({
        "model": MODEL,
        "prompt": "hi",
        "stream": stream,
        "options": opts,
    })
}

fn chat_body(num_predict: Option<i64>, stop: Option<Value>, stream: bool) -> Value {
    let mut opts = json!({"temperature": 0});
    if let Some(n) = num_predict {
        opts["num_predict"] = json!(n);
    }
    if let Some(s) = stop {
        opts["stop"] = s;
    }
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
        "options": opts,
    })
}

// ---------------------------------------------------------------------------
// 1. max_tokens が語の途中で打ち切る: /api/generate
// ---------------------------------------------------------------------------

#[tokio::test]
async fn generate_max_tokens_truncates_mid_word_and_stats_consistent() {
    // "Hel" "lo" "Wor" "ld" "!" を生成する。num_predict = n で n トークン後に止まる。
    let script = ["Hel", "lo", "Wor", "ld", "!"];
    // n トークンぶんの piece 連結 (= 語の途中で切れる)。
    let expected_prefix = ["", "Hel", "Hello", "HelloWor", "HelloWorld"];

    for n in 1u64..=4 {
        let stream = gen_once(&script, &gen_body(Some(n as i64), None, true)).await;
        assert_eq!(stream.status, StatusCode::OK, "n = {n}: {}", stream.body);
        assert!(
            stream.content_type.starts_with("application/x-ndjson"),
            "n = {n} content-type = {}",
            stream.content_type
        );
        let lines = ndjson_strict(&stream.body);
        assert_done_only_last(&lines);

        let text = gen_stream_text(&lines);
        assert_eq!(text, expected_prefix[n as usize], "n = {n}: 本文が語の途中の想定と違う");
        // 語 "HelloWorld!" の真の prefix で、まだ完成していない。
        assert!("HelloWorld!".starts_with(&text), "n = {n}: prefix でない: {text:?}");
        assert_ne!(text, "HelloWorld!", "n = {n}: 完成してしまった");
        // 最終行の response は空。
        assert_eq!(lines.last().unwrap()["response"], "", "n = {n}");

        let last = lines.last().unwrap();
        assert_stats_non_negative(last, &format!("generate n = {n}"));
        assert_eq!(last["eval_count"], json!(n), "n = {n}: eval_count: {last}");
        assert_eq!(last["done_reason"], "length", "n = {n}: {last}");
        assert!(
            (last["prompt_eval_count"].as_u64().unwrap()) >= 1,
            "n = {n}: prompt_eval_count: {last}"
        );

        // 非ストリームと一致する。
        let non = gen_once(&script, &gen_body(Some(n as i64), None, false)).await;
        assert_eq!(non.status, StatusCode::OK, "n = {n} 非ストリーム: {}", non.body);
        let non = non.json();
        assert_eq!(non["response"], text, "n = {n}: stream と非 stream の本文が違う");
        assert_eq!(non["eval_count"], last["eval_count"], "n = {n}: eval_count 不一致");
        assert_eq!(
            non["prompt_eval_count"], last["prompt_eval_count"],
            "n = {n}: prompt_eval_count 不一致"
        );
        assert_eq!(non["done_reason"], last["done_reason"], "n = {n}: done_reason 不一致");
        assert_stats_non_negative(&non, &format!("generate non-stream n = {n}"));
    }
}

// ---------------------------------------------------------------------------
// 2. stop が語の途中に一致する: /api/generate
// ---------------------------------------------------------------------------

#[tokio::test]
async fn generate_stop_sequence_truncates_mid_word() {
    let script = ["Hel", "lo", "Wor", "ld", "!"];

    // "loWo" は "lo"+"Wor" をまたぐ → 生成テキスト "HelloWor" の index 3 で一致。
    // 打ち切り後の本文は "Hel" (語 "HelloWorld!" の途中)。
    // eval_count は停止列を完成させた "Wor" まで含む = 3。
    for (stop, expected_text, expected_eval) in [
        (json!("loWo"), "Hel", 3u64),
        (json!(["loWo"]), "Hel", 3u64),
        // "Wor" は 3 トークン目で一致 → 本文 "Hello"。
        (json!("Wor"), "Hello", 3u64),
    ] {
        let stream = gen_once(&script, &gen_body(Some(64), Some(stop.clone()), true)).await;
        assert_eq!(stream.status, StatusCode::OK, "stop = {stop}: {}", stream.body);
        let lines = ndjson_strict(&stream.body);
        assert_done_only_last(&lines);

        let text = gen_stream_text(&lines);
        assert_eq!(text, expected_text, "stop = {stop}: 打ち切り本文");
        assert!(
            "HelloWorld!".starts_with(&text) && text != "HelloWorld!",
            "stop = {stop}: 語の途中で切れていない: {text:?}"
        );

        let last = lines.last().unwrap();
        assert_stats_non_negative(last, &format!("stop = {stop}"));
        assert_eq!(last["eval_count"], json!(expected_eval), "stop = {stop}: {last}");
        assert_eq!(last["done_reason"], "stop", "stop = {stop}: {last}");
        // eval_count は本文のバイト数でも中間行数でもない (停止列を完成させた
        // トークンを含む) ことを明示する。
        assert!(
            (lines.len() as u64 - 1) <= expected_eval,
            "stop = {stop}: 中間行数 {} > eval_count {expected_eval}",
            lines.len() - 1
        );

        let non = gen_once(&script, &gen_body(Some(64), Some(stop.clone()), false)).await;
        assert_eq!(non.status, StatusCode::OK, "stop = {stop} 非ストリーム: {}", non.body);
        let non = non.json();
        assert_eq!(non["response"], text, "stop = {stop}: stream/非 stream 本文不一致");
        assert_eq!(non["eval_count"], last["eval_count"], "stop = {stop}: eval_count 不一致");
        assert_eq!(
            non["prompt_eval_count"], last["prompt_eval_count"],
            "stop = {stop}: prompt_eval_count 不一致"
        );
        assert_eq!(non["done_reason"], last["done_reason"], "stop = {stop}: done_reason 不一致");
    }
}

// ---------------------------------------------------------------------------
// 3. 停止列 prefix の holdback 中に max_tokens で取消しても本文が欠けない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn generate_holdback_prefix_flushed_at_max_tokens() {
    // stop "loXYZ" は永遠に完成しない。生成 "Hel","lo" の間、末尾 "l"/"lo" は
    // 停止列の真の prefix として holdback される。num_predict = 2 で打ち切っても
    // 保留分は最終フラッシュで送出され、本文は "Hello" で欠けない。
    let script = ["Hel", "lo"];

    let stream = gen_once(&script, &gen_body(Some(2), Some(json!("loXYZ")), true)).await;
    assert_eq!(stream.status, StatusCode::OK, "{}", stream.body);
    let lines = ndjson_strict(&stream.body);
    assert_done_only_last(&lines);

    let text = gen_stream_text(&lines);
    assert_eq!(text, "Hello", "holdback 分が取消時に失われた: {text:?}");
    let last = lines.last().unwrap();
    assert_stats_non_negative(last, "holdback max_tokens");
    assert_eq!(last["eval_count"], json!(2), "{last}");
    assert_eq!(last["done_reason"], "length", "{last}");

    let non = gen_once(&script, &gen_body(Some(2), Some(json!("loXYZ")), false)).await;
    let non = non.json();
    assert_eq!(non["response"], text, "stream/非 stream 本文不一致");
    assert_eq!(non["eval_count"], last["eval_count"], "{non} vs {last}");
}

// ---------------------------------------------------------------------------
// 4. /api/chat でも同じ契約 (max_tokens と stop)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_stream_stats_consistent_on_mid_word_stop() {
    let script = ["Hel", "lo", "Wor", "ld", "!"];

    // (label, num_predict, stop, expected_text, expected_eval, expected_reason)
    let cases = [
        ("max_tokens=1", Some(1i64), None, "Hel", 1u64, "length"),
        ("max_tokens=3", Some(3), None, "HelloWor", 3, "length"),
        ("stop loWo", Some(64), Some(json!("loWo")), "Hel", 3, "stop"),
        ("stop Wor", Some(64), Some(json!("Wor")), "Hello", 3, "stop"),
    ];

    for (label, np, stop, expected_text, expected_eval, expected_reason) in cases {
        let stream = chat_once(&script, &chat_body(np, stop.clone(), true)).await;
        assert_eq!(stream.status, StatusCode::OK, "{label}: {}", stream.body);
        let lines = ndjson_strict(&stream.body);
        assert_done_only_last(&lines);

        // chat の中間行は message.content、最終行は message.content ""。
        for (i, l) in lines.iter().enumerate().take(lines.len() - 1) {
            assert!(
                l["message"]["content"].is_string(),
                "{label}: 中間行 {i} に message.content が無い: {l}"
            );
        }
        let text = chat_stream_text(&lines);
        assert_eq!(text, expected_text, "{label}: 本文");

        let last = lines.last().unwrap();
        assert_stats_non_negative(last, label);
        assert_eq!(last["eval_count"], json!(expected_eval), "{label}: {last}");
        assert_eq!(last["done_reason"], expected_reason, "{label}: {last}");
        assert_eq!(last["message"]["content"], "", "{label}: 最終行本文: {last}");

        // 非ストリーム chat と一致する。
        let non = chat_once(&script, &chat_body(np, stop.clone(), false)).await;
        assert_eq!(non.status, StatusCode::OK, "{label} 非ストリーム: {}", non.body);
        let non = non.json();
        assert_eq!(non["message"]["content"], text, "{label}: stream/非 stream 本文");
        assert_eq!(non["eval_count"], last["eval_count"], "{label}: eval_count");
        assert_eq!(
            non["prompt_eval_count"], last["prompt_eval_count"],
            "{label}: prompt_eval_count"
        );
        assert_eq!(non["done_reason"], last["done_reason"], "{label}: done_reason");
    }
}

// ---------------------------------------------------------------------------
// 5. マルチバイト語の途中で止めても本文が壊れない (天 + 気 = 天気)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multibyte_word_stop_is_utf8_safe() {
    // "天"+"気" で "天気"。stop "気" は 2 トークン目で一致し、本文は "天"。
    let script = ["天", "気"];
    let stream = gen_once(&script, &gen_body(Some(64), Some(json!("気")), true)).await;
    assert_eq!(stream.status, StatusCode::OK, "{}", stream.body);
    let lines = ndjson_strict(&stream.body);
    assert_done_only_last(&lines);
    let text = gen_stream_text(&lines);
    assert_eq!(text, "天", "マルチバイト語の途中打ち切り: {text:?}");
    let last = lines.last().unwrap();
    assert_stats_non_negative(last, "multibyte stop");
    assert_eq!(last["eval_count"], json!(2), "{last}");
    assert_eq!(last["done_reason"], "stop", "{last}");
}

// ---------------------------------------------------------------------------
// 6. 最終行のキー集合は常に同じ (打ち切り理由に依存しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn final_line_keyset_stable_across_stop_causes() {
    let script = ["Hel", "lo", "Wor", "ld", "!"];
    const GEN_DONE_FIELDS: [&str; 11] = [
        "model",
        "created_at",
        "response",
        "done",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ];
    let keys = |v: &Value| -> BTreeSet<String> {
        v.as_object().unwrap().keys().cloned().collect()
    };
    let expected: BTreeSet<String> = GEN_DONE_FIELDS.iter().map(|s| s.to_string()).collect();

    for (label, body) in [
        ("length", gen_body(Some(2), None, true)),
        ("stop", gen_body(Some(64), Some(json!("loWo")), true)),
    ] {
        let r = gen_once(&script, &body).await;
        assert_eq!(r.status, StatusCode::OK, "{label}: {}", r.body);
        let lines = ndjson_strict(&r.body);
        assert_eq!(keys(lines.last().unwrap()), expected, "{label}: 最終行キー");
    }

    // chat の最終行は message (content "") + 同じ stats キー。
    const CHAT_DONE_FIELDS: [&str; 11] = [
        "model",
        "created_at",
        "message",
        "done",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ];
    let chat_expected: BTreeSet<String> = CHAT_DONE_FIELDS.iter().map(|s| s.to_string()).collect();
    for (label, body) in [
        ("chat length", chat_body(Some(2), None, true)),
        ("chat stop", chat_body(Some(64), Some(json!("loWo")), true)),
    ] {
        let r = chat_once(&script, &body).await;
        assert_eq!(r.status, StatusCode::OK, "{label}: {}", r.body);
        let lines = ndjson_strict(&r.body);
        assert_eq!(keys(lines.last().unwrap()), chat_expected, "{label}: 最終行キー");
    }
}
