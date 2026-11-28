//! Task 2979: Ollama `/api/chat` (`message.content`) と `/api/generate`
//! (`response`) の **NDJSON 連結 = 非ストリーム本文** パリティを固定するテスト。
//!
//! 既存ファイルとの役割分担:
//! - `ollama_ndjson_audit_1841.rs`: NDJSON フレーミング全般と `options` 境界
//! - `ollama_api.rs`: ワイヤ形・切断・`/v1/messages` との本文一致
//! - 本ファイル: 次の 2 点だけを経路横断で明示的に固定する
//!   1. ストリーム各行の本文を連結した結果が、同じリクエストの非ストリーム本文と
//!      **バイト単位で一致** すること (EOS / num_predict / stop / マルチバイト /
//!      空生成 / raw generate の各経路)
//!   2. 中間行はすべて `done: false` で、`done: true` は最終行だけ。最終行の
//!      `done_reason` / `eval_count` / `prompt_eval_count` が非ストリームと一致し、
//!      最終行の本文は空であること
//!
//! fixture は他テストと同一 (ScriptModel + tool トークナイザ)。greedy 固定で
//! GPU 不要・決定論的。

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
const CHAT: &str = "/api/chat";
const GENERATE: &str = "/api/generate";

fn tid(piece: &str) -> u32 {
    TOOL_VOCAB
        .iter()
        .find(|(p, _)| *p == piece)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("vocab missing: {piece}"))
}

fn app_from_engine(engine: Engine) -> Router {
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

/// ScriptModel は forward 回数で位置を進めるため、リクエストごとに新しい
/// Engine を作る (ストリームと非ストリームで状態を共有しない)。
fn script_app(pieces: &[&str]) -> Router {
    let script: Vec<u32> = pieces.iter().map(|p| tid(p)).collect();
    let engine = Engine::from_parts(
        Box::new(ScriptModel::new(script, tid("t0"))),
        tool_tokenizer().unwrap(),
        MODEL,
        None,
    );
    app_from_engine(engine)
}

struct Resp {
    status: StatusCode,
    content_type: String,
    body: String,
}

async fn post_bytes(app: &Router, uri: &str, body: &str) -> Resp {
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

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    post_bytes(app, uri, &body.to_string()).await
}

/// NDJSON を厳密に分解する (空行なし・最終行も改行で終わる・各行が単体 JSON)。
fn ndjson_strict(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(body.ends_with('\n'), "末尾が改行でない: {body:?}");
    assert!(!body.ends_with("\n\n"), "末尾に空行がある: {body:?}");
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "空行が混ざっている: {body:?}"
    );
    body.lines()
        .map(|l| {
            assert!(!l.is_empty(), "空行がある: {body:?}");
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

/// 経路ごとの本文キー (`message.content` / `response`)。
fn content_of(uri: &str, v: &Value) -> String {
    let t = if uri == CHAT {
        v["message"]["content"].as_str()
    } else {
        v["response"].as_str()
    };
    t.unwrap_or_else(|| panic!("{uri} の本文が文字列でない: {v}"))
        .to_string()
}

fn body_for(uri: &str, stream: bool, options: &Value) -> Value {
    let mut v = if uri == CHAT {
        json!({
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "You are a test."},
                {"role": "user", "content": "hello"},
            ],
            "options": options,
        })
    } else {
        json!({
            "model": MODEL,
            "system": "You are a test.",
            "prompt": "hello",
            "options": options,
        })
    };
    v["stream"] = json!(stream);
    v
}

/// 1 シナリオのパリティを両経路で検査する。
///
/// `expect_reason` は Ollama の `done_reason` (`stop` / `length`)。
async fn assert_parity(
    uri: &str,
    label: &str,
    pieces: &[&str],
    options: Value,
    expect_reason: &str,
) {
    // 非ストリーム。
    let app = script_app(pieces);
    let ns_resp = post(&app, uri, &body_for(uri, false, &options)).await;
    assert_eq!(
        ns_resp.status,
        StatusCode::OK,
        "[{uri} {label}] 非ストリーム: {}",
        ns_resp.body
    );
    assert!(
        ns_resp.content_type.starts_with("application/json"),
        "[{uri} {label}] 非ストリームの Content-Type: {}",
        ns_resp.content_type
    );
    let ns: Value = serde_json::from_str(&ns_resp.body)
        .unwrap_or_else(|e| panic!("[{uri} {label}] 非ストリームが JSON でない ({e})"));
    assert_eq!(ns["done"], json!(true), "[{uri} {label}] ns = {ns}");
    assert_eq!(
        ns["done_reason"],
        json!(expect_reason),
        "[{uri} {label}] 非ストリーム done_reason が想定と違う: {ns}"
    );
    let ns_text = content_of(uri, &ns);

    // ストリーム。
    let app = script_app(pieces);
    let st_resp = post(&app, uri, &body_for(uri, true, &options)).await;
    assert_eq!(
        st_resp.status,
        StatusCode::OK,
        "[{uri} {label}] ストリーム: {}",
        st_resp.body
    );
    assert!(
        st_resp.content_type.starts_with("application/x-ndjson"),
        "[{uri} {label}] ストリームの Content-Type: {}",
        st_resp.content_type
    );
    let lines = ndjson_strict(&st_resp.body);
    assert!(
        !lines.is_empty(),
        "[{uri} {label}] ストリームに行が無い: {:?}",
        st_resp.body
    );

    // done: true は最終行だけ。中間行は done: false で、最終行専用フィールドを持たない。
    let (last, head) = lines.split_last().unwrap();
    assert_eq!(last["done"], json!(true), "[{uri} {label}] 最終行: {last}");
    assert_eq!(
        lines.iter().filter(|l| l["done"] == json!(true)).count(),
        1,
        "[{uri} {label}] done:true 行が 1 本でない: {lines:?}"
    );
    for (i, l) in head.iter().enumerate() {
        assert_eq!(
            l["done"],
            json!(false),
            "[{uri} {label}] {i} 行目が done=false でない: {l}"
        );
        for k in ["done_reason", "eval_count", "prompt_eval_count"] {
            assert!(
                l.get(k).is_none(),
                "[{uri} {label}] 中間行 {i} に {k} が入っている: {l}"
            );
        }
    }

    // 最終行の本文は空で、本文は中間行にだけ載る。
    assert_eq!(
        content_of(uri, last),
        "",
        "[{uri} {label}] 最終行に本文が残っている: {last}"
    );

    // 連結本文 = 非ストリーム本文 (バイト単位)。
    let joined: String = head.iter().map(|l| content_of(uri, l)).collect();
    assert_eq!(
        joined.as_bytes(),
        ns_text.as_bytes(),
        "[{uri} {label}] 連結本文が非ストリームと違う: joined = {joined:?} / ns = {ns_text:?}"
    );

    // 終端サマリが非ストリームと一致する。
    assert_eq!(
        last["done_reason"], ns["done_reason"],
        "[{uri} {label}] done_reason が不一致: {last} / {ns}"
    );
    assert_eq!(
        last["eval_count"], ns["eval_count"],
        "[{uri} {label}] eval_count が不一致: {last} / {ns}"
    );
    assert_eq!(
        last["prompt_eval_count"], ns["prompt_eval_count"],
        "[{uri} {label}] prompt_eval_count が不一致: {last} / {ns}"
    );
    // 数値であること (比較だけだと両方 null でも通るため)。
    assert!(
        last["eval_count"].is_u64(),
        "[{uri} {label}] eval_count = {last}"
    );
    assert!(
        last["prompt_eval_count"].is_u64(),
        "[{uri} {label}] prompt_eval_count = {last}"
    );

    // モデル名と created_at は全行で同じ (フレーミングの一貫性)。
    for l in &lines {
        assert_eq!(l["model"], json!(MODEL), "[{uri} {label}] model: {l}");
        assert_eq!(
            l["created_at"], lines[0]["created_at"],
            "[{uri} {label}] created_at が行ごとに違う: {l}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. /api/chat: 連結本文と終端サマリのパリティ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_ndjson_concatenation_equals_non_stream_in_all_paths() {
    // (label, script, options, expected done_reason)
    let cases: [(&str, &[&str], Value, &str); 5] = [
        (
            "eos",
            &["t1", "t2", "t3", "eos"],
            json!({"temperature": 0}),
            "stop",
        ),
        (
            "multibyte-newline",
            &["天", "気", "Ċ", "天気", "eos"],
            json!({"temperature": 0}),
            "stop",
        ),
        (
            "num_predict",
            &["t1", "t2", "t3", "eos"],
            json!({"temperature": 0, "num_predict": 1}),
            "length",
        ),
        (
            "stop-sequence",
            &["t5", "t6", "t7", "t8", "eos"],
            json!({"temperature": 0, "stop": ["t7"]}),
            "stop",
        ),
        ("empty", &["eos"], json!({"temperature": 0}), "stop"),
    ];

    for (label, pieces, options, reason) in cases {
        assert_parity(CHAT, label, pieces, options, reason).await;
    }
}

#[tokio::test]
async fn chat_empty_generation_stream_is_only_the_final_line() {
    // EOS 即出 = 本文が空。中間行が無くても連結は空で、終端行だけが返る。
    let app = script_app(&["eos"]);
    let r = post(
        &app,
        CHAT,
        &body_for(CHAT, true, &json!({"temperature": 0})),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    let lines = ndjson_strict(&r.body);
    assert_eq!(lines.len(), 1, "空生成で中間行が出た: {lines:?}");
    assert_eq!(lines[0]["done"], json!(true), "{lines:?}");
    assert_eq!(content_of(CHAT, &lines[0]), "");

    // 非ストリームも本文は空で、EOS を含む eval_count が一致する。
    let app = script_app(&["eos"]);
    let ns_resp = post(
        &app,
        CHAT,
        &body_for(CHAT, false, &json!({"temperature": 0})),
    )
    .await;
    assert_eq!(ns_resp.status, StatusCode::OK, "{}", ns_resp.body);
    let ns: Value = serde_json::from_str(&ns_resp.body).unwrap();
    assert_eq!(content_of(CHAT, &ns), "");
    assert_eq!(lines[0]["eval_count"], ns["eval_count"], "{lines:?} / {ns}");
    assert_eq!(lines[0]["prompt_eval_count"], ns["prompt_eval_count"]);
}

// ---------------------------------------------------------------------------
// 2. /api/generate: 連結本文と終端サマリのパリティ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn generate_ndjson_concatenation_equals_non_stream_in_all_paths() {
    let cases: [(&str, &[&str], Value, &str); 4] = [
        (
            "eos",
            &["t1", "t2", "t3", "eos"],
            json!({"temperature": 0}),
            "stop",
        ),
        (
            "multibyte-newline",
            &["天", "気", "Ċ", "天気", "eos"],
            json!({"temperature": 0}),
            "stop",
        ),
        (
            "num_predict",
            &["t1", "t2", "t3", "eos"],
            json!({"temperature": 0, "num_predict": 2}),
            "length",
        ),
        (
            "stop-sequence",
            &["t5", "t6", "t7", "t8", "eos"],
            json!({"temperature": 0, "stop": ["t7"]}),
            "stop",
        ),
    ];

    for (label, pieces, options, reason) in cases {
        assert_parity(GENERATE, label, pieces, options, reason).await;
    }
}

#[tokio::test]
async fn generate_raw_ndjson_concatenation_equals_non_stream() {
    // raw: true は chat template を通さない別経路。本文とカウントの一致を固定する。
    let options = json!({"temperature": 0});
    let mut ns_body = body_for(GENERATE, false, &options);
    ns_body["raw"] = json!(true);
    ns_body["prompt"] = json!("t0 t1");

    let app = script_app(&["t1", "t2", "t3", "eos"]);
    let ns_resp = post(&app, GENERATE, &ns_body).await;
    assert_eq!(ns_resp.status, StatusCode::OK, "{}", ns_resp.body);
    let ns: Value = serde_json::from_str(&ns_resp.body).unwrap();

    let mut st_body = ns_body.clone();
    st_body["stream"] = json!(true);
    let app = script_app(&["t1", "t2", "t3", "eos"]);
    let st_resp = post(&app, GENERATE, &st_body).await;
    assert_eq!(st_resp.status, StatusCode::OK, "{}", st_resp.body);
    let lines = ndjson_strict(&st_resp.body);
    let (last, head) = lines.split_last().unwrap();

    let joined: String = head.iter().map(|l| content_of(GENERATE, l)).collect();
    assert_eq!(joined.as_bytes(), content_of(GENERATE, &ns).as_bytes());
    assert_eq!(last["done_reason"], ns["done_reason"]);
    assert_eq!(last["eval_count"], ns["eval_count"]);
    assert_eq!(last["prompt_eval_count"], ns["prompt_eval_count"]);
    for l in head {
        assert_eq!(l["done"], json!(false), "{l}");
    }
    assert_eq!(last["done"], json!(true), "{last}");
}
