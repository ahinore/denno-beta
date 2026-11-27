//! task 2489: Ollama `/api/chat` / `/api/generate` ストリーミングの
//! NDJSON 行フレーミング・空チャンク・最終 `done: true` カウンタ・EOF を固定する。
//!
//! 対象実装: `crates/denno-server/src/ollama.rs` の `NdjsonStream` /
//! `ndjson_line` / `chunk_line` / `final_line` / `done_fields`。
//!
//! 検査する契約:
//!
//! - 応答は `application/x-ndjson`。各フレームは単体で有効な JSON object の
//!   1 行で、行末は `\n`。空行・`\r`・最終行の後のゴミを含まない
//!   (本文末尾はちょうど 1 個の `\n`)。
//! - フレーム数は「本文を持つトークン数 + 1 (最終行)」に厳密に一致する。
//!   空文字の delta はフレームにならない (空チャンクを出さない)。
//! - 中間フレームはすべて `done: false` で、本文 (`message.content` /
//!   `response`) が非空。`done: true` は最終行だけで、最終行の本文は空。
//! - 最終行の `done_reason` は自然停止で `stop`、`num_predict` 到達で
//!   `length`。`eval_count` は生成トークン数 (EOS を含む) で、stop では
//!   中間フレーム数 + 1、`prompt_eval_count` は
//!   非ストリームと一致する。
//! - 即 EOS (本文 0 トークン) でも最終行 1 本だけを返し、空の中間フレームを
//!   出さない。
//!
//! 決定的ダミーモデル (`tool_tokenizer`) を使い、sleep 無し・ネットワーク無し。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{tool_tokenizer, ScriptModel, TOOL_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const URIS: [&str; 2] = ["/api/chat", "/api/generate"];

/// TOOL_VOCAB の piece → id。
fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

/// スクリプト再生モデル (`tool_tokenizer`) の Router。呼び出しごとに新しい
/// Engine を作る (`ScriptModel` は forward 回数を数えるため状態を共有しない)。
fn script_app(script: &[&str]) -> Router {
    let ids: Vec<u32> = script.iter().map(|p| tid(p)).collect();
    let model = ScriptModel::new(ids, tid("t1"));
    let engine = Engine::from_parts(Box::new(model), tool_tokenizer().unwrap(), MODEL, None);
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

struct Resp {
    status: StatusCode,
    content_type: String,
    bytes: Vec<u8>,
    body: String,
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
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    let body = String::from_utf8_lossy(&bytes).to_string();
    Resp {
        status,
        content_type,
        bytes,
        body,
    }
}

fn body_for(uri: &str, options: Value) -> Value {
    if uri == "/api/chat" {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
            "options": options,
        })
    } else {
        json!({
            "model": MODEL,
            "prompt": "hello",
            "stream": true,
            "options": options,
        })
    }
}

fn text_of<'a>(uri: &str, v: &'a Value) -> &'a str {
    let t = if uri == "/api/chat" {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    };
    t.unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}"))
}

/// NDJSON を厳密に検査して行ごとの JSON を返す。
///
/// 生バイトが UTF-8 妥当 / `\r` 無し / 末尾はちょうど 1 個の `\n` /
/// 空行・末尾のゴミ無し / 各行が単体で JSON object。
fn ndjson_strict(r: &Resp, uri: &str) -> Vec<Value> {
    assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/x-ndjson"),
        "{uri} の Content-Type が NDJSON でない: {}",
        r.content_type
    );
    let raw = std::str::from_utf8(&r.bytes)
        .unwrap_or_else(|e| panic!("{uri}: 応答バイトが不正な UTF-8: {e}"));
    assert!(!raw.is_empty(), "{uri}: 本文が空");
    assert!(!raw.contains('\r'), "{uri}: CR が混ざっている: {raw:?}");
    assert!(raw.ends_with('\n'), "{uri}: 末尾が改行でない: {raw:?}");
    assert!(!raw.ends_with("\n\n"), "{uri}: 末尾に空行がある: {raw:?}");
    // 末尾の改行より後ろに 1 バイトも無い (trailing garbage 無し)。
    assert_eq!(raw.as_bytes().last(), Some(&b'\n'), "{uri}: 末尾バイト");
    assert_eq!(
        raw.matches('\n').count(),
        raw.lines().count(),
        "{uri}: 空行が混ざっている: {raw:?}"
    );
    let lines: Vec<Value> = raw
        .lines()
        .map(|l| {
            assert!(!l.is_empty(), "{uri}: 空行: {raw:?}");
            assert!(l.starts_with('{'), "{uri}: 行が JSON object でない: {l:?}");
            assert!(
                l.ends_with('}'),
                "{uri}: 行が JSON object で終わらない: {l:?}"
            );
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("{uri}: NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect();
    // 行のバイト長 + 改行 の合計が本文長と一致する (行間にゴミが無い)。
    let expected_len: usize = raw.lines().map(|l| l.len() + 1).sum();
    assert_eq!(expected_len, raw.len(), "{uri}: 行の外にバイトがある");
    lines
}

// ---------------------------------------------------------------------------
// 1. 1 行 1 JSON のフレーミングとフレーム数
// ---------------------------------------------------------------------------

#[tokio::test]
async fn frames_are_one_json_per_line_and_exactly_one_done() {
    for uri in URIS {
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r = post(&app, uri, &body_for(uri, json!({"temperature": 0}))).await;
        let lines = ndjson_strict(&r, uri);

        // 3 トークン + 最終行 = 4 フレーム。空チャンクは出ない。
        assert_eq!(lines.len(), 4, "{uri}: フレーム数が想定外: {:?}", r.body);

        let (last, head) = lines.split_last().unwrap();
        assert_eq!(
            last["done"],
            json!(true),
            "{uri}: 最終行が done=true でない: {last}"
        );
        assert_eq!(head.len(), 3, "{uri}: 中間フレーム数");
        for (i, l) in head.iter().enumerate() {
            assert_eq!(
                l["done"],
                json!(false),
                "{uri}: {i} 行目が done=false でない: {l}"
            );
            assert!(
                !text_of(uri, l).is_empty(),
                "{uri}: {i} 行目が空チャンク: {l}"
            );
            assert_eq!(l["model"], json!(MODEL), "{uri}: model 欠落: {l}");
            assert!(l["created_at"].is_string(), "{uri}: created_at 欠落: {l}");
        }
        // 最終行の本文は空で、本文はすべて中間フレームにある。
        assert_eq!(text_of(uri, last), "", "{uri}: 最終行に本文: {last}");
        let text: String = head.iter().map(|l| text_of(uri, l)).collect();
        assert_eq!(text, "t1t2t3", "{uri}: 連結本文が想定外: {text:?}");

        // done=true は 1 回だけ。
        assert_eq!(
            lines.iter().filter(|l| l["done"] == json!(true)).count(),
            1,
            "{uri}: done=true が複数: {:?}",
            r.body
        );
    }
}

#[tokio::test]
async fn single_token_stream_has_one_chunk_then_done() {
    for uri in URIS {
        let app = script_app(&["t1", "eos"]);
        let r = post(&app, uri, &body_for(uri, json!({"temperature": 0}))).await;
        let lines = ndjson_strict(&r, uri);
        assert_eq!(lines.len(), 2, "{uri}: {:?}", r.body);
        assert_eq!(lines[0]["done"], json!(false), "{uri}: {}", lines[0]);
        assert_eq!(text_of(uri, &lines[0]), "t1", "{uri}: {}", lines[0]);
        assert_eq!(lines[1]["done"], json!(true), "{uri}: {}", lines[1]);
        assert_eq!(lines[1]["eval_count"], json!(2), "{uri}: {}", lines[1]);
    }
}

// ---------------------------------------------------------------------------
// 2. 空ストリーム (即 EOS) は最終行だけ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn immediate_eos_emits_only_done_frame() {
    for uri in URIS {
        let app = script_app(&["eos"]);
        let r = post(&app, uri, &body_for(uri, json!({"temperature": 0}))).await;
        let lines = ndjson_strict(&r, uri);
        assert_eq!(
            lines.len(),
            1,
            "{uri}: 空の中間フレームが出た: {:?}",
            r.body
        );
        let last = &lines[0];
        assert_eq!(last["done"], json!(true), "{uri}: {last}");
        assert_eq!(text_of(uri, last), "", "{uri}: {last}");
        // 即 EOS でも生成トークン 1 (EOS) を数える。中間フレームは 0 本。
        assert_eq!(last["eval_count"], json!(1), "{uri}: {last}");
        assert!(
            last["prompt_eval_count"].as_u64().unwrap() > 0,
            "{uri}: {last}"
        );
        assert_eq!(last["done_reason"], json!("stop"), "{uri}: {last}");
    }
}

// ---------------------------------------------------------------------------
// 3. 最終行の done_reason とカウンタ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn done_reason_stop_and_length_with_matching_counters() {
    for uri in URIS {
        // 自然停止 (EOS) → stop。eval_count は EOS を含むので中間フレーム数 + 1。
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r = post(&app, uri, &body_for(uri, json!({"temperature": 0}))).await;
        let lines = ndjson_strict(&r, uri);
        let (last, head) = lines.split_last().unwrap();
        assert_eq!(last["done_reason"], json!("stop"), "{uri}: {last}");
        assert_eq!(
            last["eval_count"],
            json!(head.len() as u64 + 1),
            "{uri}: eval_count と中間フレーム数 + EOS が不一致: {last}"
        );
        let prompt_count = last["prompt_eval_count"].as_u64().unwrap();
        assert!(prompt_count > 0, "{uri}: prompt_eval_count = 0: {last}");

        // num_predict = 1 → length、中間フレームは 1 本だけ。
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r = post(
            &app,
            uri,
            &body_for(uri, json!({"temperature": 0, "num_predict": 1})),
        )
        .await;
        let lines = ndjson_strict(&r, uri);
        let (last, head) = lines.split_last().unwrap();
        assert_eq!(lines.len(), 2, "{uri}: {:?}", r.body);
        assert_eq!(head.len(), 1, "{uri}: {:?}", r.body);
        assert_eq!(last["done_reason"], json!("length"), "{uri}: {last}");
        assert_eq!(last["eval_count"], json!(1), "{uri}: {last}");
        assert_eq!(
            last["prompt_eval_count"],
            json!(prompt_count),
            "{uri}: 同じ prompt で prompt_eval_count が違う: {last}"
        );

        // 最終行の後ろにフレームが続かない (EOF でちょうど終わる)。
        assert!(r.body.ends_with('\n'), "{uri}: {:?}", r.body);
    }
}

// ---------------------------------------------------------------------------
// 4. ストリームと非ストリームの一致 (行フレーミングが本文を壊さない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn streamed_lines_match_non_stream_body_and_counters() {
    for uri in URIS {
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r = post(&app, uri, &body_for(uri, json!({"temperature": 0}))).await;
        let lines = ndjson_strict(&r, uri);
        let (last, head) = lines.split_last().unwrap();
        let streamed: String = head.iter().map(|l| text_of(uri, l)).collect();

        let mut non_body = body_for(uri, json!({"temperature": 0}));
        non_body["stream"] = json!(false);
        let app = script_app(&["t1", "t2", "t3", "eos"]);
        let r2 = post(&app, uri, &non_body).await;
        assert_eq!(r2.status, StatusCode::OK, "{uri}: {}", r2.body);
        assert!(
            r2.content_type.starts_with("application/json"),
            "{uri}: {}",
            r2.content_type
        );
        assert_eq!(
            r2.body.lines().count(),
            1,
            "{uri}: 非ストリーム本文: {:?}",
            r2.body
        );
        let v2: Value = serde_json::from_str(&r2.body)
            .unwrap_or_else(|e| panic!("{uri}: 非ストリーム本文が JSON ではない ({e})"));
        assert_eq!(v2["done"], json!(true), "{uri}: {v2}");
        assert_eq!(
            text_of(uri, &v2),
            streamed,
            "{uri}: 連結本文が非ストリームと違う"
        );
        assert_eq!(
            v2["eval_count"], last["eval_count"],
            "{uri}: eval_count 不一致"
        );
        assert_eq!(
            v2["prompt_eval_count"], last["prompt_eval_count"],
            "{uri}: prompt_eval_count 不一致"
        );
        assert_eq!(
            v2["done_reason"], last["done_reason"],
            "{uri}: done_reason 不一致"
        );
    }
}
