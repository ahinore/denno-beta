//! task 1899: 3 プロトコル同時混在の分離 (isolation) ストレステスト。
//!
//! 1 つのサーバー (1 つの Scheduler / 1 つの KV) に対し、OpenAI
//! `/v1/chat/completions`、Anthropic `/v1/messages`、Ollama `/api/chat` を
//! **同時に** 投げる (各プロトコルともストリーミング / 非ストリーミング)。
//! さらに壊れた JSON の 400 リクエストを同じバッチに混ぜ、次を固定する:
//!
//! - 有効リクエストはすべて 200 で、各プロトコルのフレーミングが正しい
//!   (Anthropic SSE のイベント順 / OpenAI SSE の `[DONE]` / Ollama の NDJSON
//!   / 各 JSON 本文の形)。
//! - 応答本文が **自分のリクエスト** のものと一致する (相互汚染ゼロ)。
//!   リクエストごとに `max_tokens` を変え、決定的ダミーモデルの生成列
//!   `t5 t6 t7 ...` がその本数ちょうどで返ることを要求する。
//!   `x-request-id` と生成 ID がリクエスト間で衝突しないことも確認する。
//! - 400 リクエストはプロトコル別のエラー封筒で 400 を返し、有効リクエストを
//!   止めない (同じバッチの有効リクエストがすべて完走する)。
//! - 完了後、スケジューラの in_flight / pending、`/metrics` のゲージ、
//!   `/v1/cache/stats` の busy スロットがすべて厳密に 0 に戻る。
//!
//! モデル / トークナイザは既存の統合テストと同じ決定論ダミー (CPU のみ)。
//! 固定 sleep での待ち合わせはせず、状態は期限付きポーリングで観測する。

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CONTEXT: usize = 512;
/// 待ち合わせの上限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(5);
/// 有効リクエストの反復回数 (6 種別 × 3 = 18 本)。
const REPEATS: usize = 3;
/// 400 リクエストの反復回数 (3 種別 × 2 = 6 本)。合計 24 本を一斉に投げる。
const BAD_REPEATS: usize = 2;

// ---------------------------------------------------------------------------
// 決定的モデル (小さな遅延で並行性を確実にする)
// ---------------------------------------------------------------------------

struct DelayModel {
    delay: Duration,
}

impl Model for DelayModel {
    fn context(&self) -> usize {
        CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let peak = (last + 1) % DUMMY_VOCAB;
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, CONTEXT)
    }
}

/// 24 本を同時に受けるため待ち行列を十分広く取る。
fn state_with(model: Box<dyn Model>, max_queue: usize) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

// ---------------------------------------------------------------------------
// リクエスト定義
// ---------------------------------------------------------------------------

/// 有効な 6 種別 (3 プロトコル × stream / 非 stream)。
const VALID_KINDS: [&str; 6] = [
    "openai_chat_json",
    "openai_chat_sse",
    "anthropic_json",
    "anthropic_sse",
    "ollama_chat_json",
    "ollama_chat_stream",
];

/// 壊れた JSON を投げる 3 種別。
const INVALID_KINDS: [&str; 3] = ["openai_bad", "anthropic_bad", "ollama_bad"];

/// 決定的ダミーモデルが `max_tokens = n` で返す生成列 (`t5` から連番 n 個)。
/// n <= 6 に限る (EOS 到達前で打ち切るので usage が本数と一致する)。
fn expected_text(n: usize) -> String {
    assert!((1..=6).contains(&n), "expected_text の n が範囲外: {n}");
    (0..n)
        .map(|k| format!("t{}", 5 + k))
        .collect::<Vec<_>>()
        .join(" ")
}

fn anthropic_body(max_tokens: usize, stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn openai_chat_body(max_tokens: usize, stream: bool) -> Value {
    let mut v = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    });
    if stream {
        // 最終 usage chunk も自分のリクエストの本数であることを確認できる。
        v["stream_options"] = json!({"include_usage": true});
    }
    v
}

fn ollama_chat_body(max_tokens: usize, stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "options": {"temperature": 0.0, "num_predict": max_tokens},
        "stream": stream,
    })
}

fn valid_spec(kind: &str, max_tokens: usize) -> (Method, &'static str, Value) {
    match kind {
        "openai_chat_json" => (
            Method::POST,
            "/v1/chat/completions",
            openai_chat_body(max_tokens, false),
        ),
        "openai_chat_sse" => (
            Method::POST,
            "/v1/chat/completions",
            openai_chat_body(max_tokens, true),
        ),
        "anthropic_json" => (
            Method::POST,
            "/v1/messages",
            anthropic_body(max_tokens, false),
        ),
        "anthropic_sse" => (
            Method::POST,
            "/v1/messages",
            anthropic_body(max_tokens, true),
        ),
        "ollama_chat_json" => (
            Method::POST,
            "/api/chat",
            ollama_chat_body(max_tokens, false),
        ),
        "ollama_chat_stream" => (
            Method::POST,
            "/api/chat",
            ollama_chat_body(max_tokens, true),
        ),
        other => panic!("未知の kind: {other}"),
    }
}

fn invalid_spec(kind: &str) -> (Method, &'static str) {
    match kind {
        "openai_bad" => (Method::POST, "/v1/chat/completions"),
        "anthropic_bad" => (Method::POST, "/v1/messages"),
        "ollama_bad" => (Method::POST, "/api/chat"),
        other => panic!("未知の kind: {other}"),
    }
}

// ---------------------------------------------------------------------------
// 1 応答
// ---------------------------------------------------------------------------

struct Resp {
    kind: &'static str,
    status: StatusCode,
    rid: Option<String>,
    content_type: String,
    body: String,
}

fn header_str(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string()
}

async fn send(
    app: &Router,
    kind: &'static str,
    method: Method,
    uri: &'static str,
    body: String,
) -> Resp {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let content_type = header_str(&headers, "content-type");
    let rid = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    // ストリーミング応答も最後まで読む (= 完走を待つ)。
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        kind,
        status,
        rid,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

// ---------------------------------------------------------------------------
// フレーミング検証
// ---------------------------------------------------------------------------

fn json_of(r: &Resp) -> Value {
    serde_json::from_str(&r.body)
        .unwrap_or_else(|e| panic!("[{}] 本文が JSON ではない ({e}): {:?}", r.kind, r.body))
}

fn sse_data_jsons(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| {
            serde_json::from_str(d)
                .unwrap_or_else(|e| panic!("SSE data が JSON ではない ({e}): {d:?}"))
        })
        .collect()
}

fn ndjson_lines(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON 本文が空");
    assert!(
        body.ends_with('\n'),
        "NDJSON が改行で終わっていない: {body:?}"
    );
    assert_eq!(
        body.matches('\n').count(),
        body.lines().count(),
        "NDJSON に空行が混ざる (フレーミング破れ): {body:?}"
    );
    body.lines()
        .map(|l| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("NDJSON 行が JSON ではない ({e}): {l:?}"))
        })
        .collect()
}

/// 有効応答を検証し、組み立てた本文テキストを返す。
fn validate_valid(r: &Resp, max_tokens: usize) -> String {
    let want = expected_text(max_tokens);
    assert_eq!(
        r.status,
        StatusCode::OK,
        "[{}] status={} body={}",
        r.kind,
        r.status,
        r.body
    );
    assert!(
        r.rid.as_deref().map(|s| !s.is_empty()).unwrap_or(false),
        "[{}] x-request-id が無い",
        r.kind
    );

    // 他プロトコルの封筒が混ざっていない (フレーミング分離)。
    match r.kind {
        "anthropic_json" | "anthropic_sse" => {
            assert!(
                !r.body.contains("chat.completion"),
                "[{}] OpenAI 断片が混入: {}",
                r.kind,
                r.body
            );
            assert!(
                !r.body.contains("\"done\":true"),
                "[{}] Ollama 断片が混入: {}",
                r.kind,
                r.body
            );
        }
        "openai_chat_json" | "openai_chat_sse" => {
            assert!(
                !r.body.contains("message_start"),
                "[{}] Anthropic 断片が混入: {}",
                r.kind,
                r.body
            );
            assert!(
                !r.body.contains("\"done\":true"),
                "[{}] Ollama 断片が混入: {}",
                r.kind,
                r.body
            );
        }
        "ollama_chat_json" | "ollama_chat_stream" => {
            assert!(
                !r.body.contains("chat.completion"),
                "[{}] OpenAI 断片が混入: {}",
                r.kind,
                r.body
            );
            assert!(
                !r.body.contains("message_start"),
                "[{}] Anthropic 断片が混入: {}",
                r.kind,
                r.body
            );
        }
        other => panic!("未知の kind: {other}"),
    }

    let text = match r.kind {
        "anthropic_json" => {
            assert!(
                r.content_type.starts_with("application/json"),
                "[{}] ct={}",
                r.kind,
                r.content_type
            );
            let v = json_of(r);
            assert_eq!(v["type"], "message", "[{}] body={v}", r.kind);
            assert!(
                v["id"].as_str().unwrap_or("").starts_with("msg_"),
                "[{}] id={v}",
                r.kind
            );
            assert!(v["content"].is_array(), "[{}] content={v}", r.kind);
            assert_eq!(
                v["usage"]["output_tokens"].as_u64(),
                Some(max_tokens as u64),
                "[{}] usage={v}",
                r.kind
            );
            v["content"][0]["text"].as_str().unwrap_or("").to_string()
        }
        "anthropic_sse" => {
            assert!(
                r.content_type.starts_with("text/event-stream"),
                "[{}] ct={}",
                r.kind,
                r.content_type
            );
            let events: Vec<&str> = r
                .body
                .lines()
                .filter_map(|l| l.strip_prefix("event: "))
                .collect();
            assert!(
                !events.is_empty(),
                "[{}] SSE イベントが無い: {}",
                r.kind,
                r.body
            );
            assert_eq!(
                events.first().copied(),
                Some("message_start"),
                "[{}] 先頭イベント: {events:?}",
                r.kind
            );
            assert_eq!(
                events.last().copied(),
                Some("message_stop"),
                "[{}] 末尾イベント: {events:?}",
                r.kind
            );
            assert!(
                events.contains(&"content_block_delta"),
                "[{}] delta が無い: {events:?}",
                r.kind
            );
            let data = sse_data_jsons(&r.body);
            let delta = data
                .iter()
                .find(|e| e["type"] == "message_delta")
                .unwrap_or_else(|| panic!("[{}] message_delta が無い", r.kind));
            assert_eq!(
                delta["usage"]["output_tokens"].as_u64(),
                Some(max_tokens as u64),
                "[{}] message_delta={delta}",
                r.kind
            );
            data.iter()
                .filter_map(|e| {
                    if e["type"] == "content_block_delta" {
                        e["delta"]["text"].as_str()
                    } else {
                        None
                    }
                })
                .collect()
        }
        "openai_chat_json" => {
            assert!(
                r.content_type.starts_with("application/json"),
                "[{}] ct={}",
                r.kind,
                r.content_type
            );
            let v = json_of(r);
            assert_eq!(v["object"], "chat.completion", "[{}] body={v}", r.kind);
            assert!(
                v["id"].as_str().unwrap_or("").starts_with("chatcmpl"),
                "[{}] id={v}",
                r.kind
            );
            assert_eq!(
                v["usage"]["completion_tokens"].as_u64(),
                Some(max_tokens as u64),
                "[{}] usage={v}",
                r.kind
            );
            v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string()
        }
        "openai_chat_sse" => {
            assert!(
                r.content_type.starts_with("text/event-stream"),
                "[{}] ct={}",
                r.kind,
                r.content_type
            );
            assert!(
                r.body.trim_end().ends_with("data: [DONE]"),
                "[{}] 終端が [DONE] でない: {}",
                r.kind,
                r.body
            );
            let chunks = sse_data_jsons(&r.body);
            assert!(chunks.len() >= 2, "[{}] chunk が少なすぎる", r.kind);
            for c in &chunks {
                let obj = c["object"].as_str().unwrap_or("");
                assert!(
                    obj == "chat.completion.chunk" || obj.is_empty(),
                    "[{}] chunk={c}",
                    r.kind
                );
            }
            let usage = chunks
                .iter()
                .find_map(|c| c["usage"].as_object())
                .unwrap_or_else(|| panic!("[{}] usage chunk が無い", r.kind));
            assert_eq!(
                usage["completion_tokens"].as_u64(),
                Some(max_tokens as u64),
                "[{}] usage={usage:?}",
                r.kind
            );
            chunks
                .iter()
                .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
                .collect()
        }
        "ollama_chat_json" => {
            assert!(
                r.content_type.starts_with("application/json"),
                "[{}] ct={}",
                r.kind,
                r.content_type
            );
            let v = json_of(r);
            assert_eq!(v["done"], true, "[{}] body={v}", r.kind);
            assert_eq!(v["message"]["role"], "assistant", "[{}] body={v}", r.kind);
            assert_eq!(
                v["eval_count"].as_u64(),
                Some(max_tokens as u64),
                "[{}] body={v}",
                r.kind
            );
            v["message"]["content"].as_str().unwrap_or("").to_string()
        }
        "ollama_chat_stream" => {
            assert!(
                r.content_type.starts_with("application/x-ndjson"),
                "[{}] ct={}",
                r.kind,
                r.content_type
            );
            let lines = ndjson_lines(&r.body);
            assert!(lines.len() >= 2, "[{}] 行が少なすぎる", r.kind);
            for l in &lines[..lines.len() - 1] {
                assert_eq!(l["done"], false, "[{}] 途中行が done:true: {l}", r.kind);
                assert_eq!(
                    l["message"]["role"], "assistant",
                    "[{}] 途中行: {l}",
                    r.kind
                );
            }
            let last = lines.last().unwrap();
            assert_eq!(
                last["done"], true,
                "[{}] 最終行が done:true でない: {last}",
                r.kind
            );
            assert_eq!(
                last["eval_count"].as_u64(),
                Some(max_tokens as u64),
                "[{}] 最終行: {last}",
                r.kind
            );
            lines[..lines.len() - 1]
                .iter()
                .filter_map(|l| l["message"]["content"].as_str())
                .collect()
        }
        other => panic!("未知の kind: {other}"),
    };

    assert_eq!(
        text.trim_end(),
        want,
        "[{}] 応答本文が自分のリクエストと一致しない (汚染)",
        r.kind
    );
    text
}

/// 400 応答をプロトコル別の封筒で検証する。
fn validate_invalid(r: &Resp) {
    assert_eq!(
        r.status,
        StatusCode::BAD_REQUEST,
        "[{}] status={} body={}",
        r.kind,
        r.status,
        r.body
    );
    assert!(
        r.rid.as_deref().map(|s| !s.is_empty()).unwrap_or(false),
        "[{}] 400 に x-request-id が無い",
        r.kind
    );
    match r.kind {
        "openai_bad" => {
            let v = json_of(r);
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "[{}] body={v}",
                r.kind
            );
            assert!(v["error"]["message"].is_string(), "[{}] body={v}", r.kind);
        }
        "anthropic_bad" => {
            let v = json_of(r);
            assert_eq!(v["type"], "error", "[{}] body={v}", r.kind);
            assert_eq!(
                v["error"]["type"], "invalid_request_error",
                "[{}] body={v}",
                r.kind
            );
            assert!(v["error"]["message"].is_string(), "[{}] body={v}", r.kind);
        }
        "ollama_bad" => {
            let v = json_of(r);
            assert!(
                v["error"].is_string(),
                "[{}] 封筒が Ollama 形式でない: {v}",
                r.kind
            );
        }
        other => panic!("未知の kind: {other}"),
    }
}

// ---------------------------------------------------------------------------
// 観測ヘルパ
// ---------------------------------------------------------------------------

fn gauge(text: &str, name: &str) -> u64 {
    let prefix = format!("{name} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{name} が /metrics に無い"))
}

async fn get_json(app: &Router, uri: &str) -> Value {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{uri}");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

async fn get_text(app: &Router, uri: &str) -> String {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{uri}");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

// ---------------------------------------------------------------------------
// 本体
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mixed_protocol_isolation_is_clean() {
    let state = state_with(
        Box::new(DelayModel {
            delay: Duration::from_millis(1),
        }),
        128,
    );
    let app = denno_server::router(state.clone());

    // 同時性の観測 (2 本以上が本当に同時進行していることを確かめる)。
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let monitor = {
        let state = state.clone();
        let max_in_flight = max_in_flight.clone();
        let stop = stop.clone();
        tokio::spawn(async move {
            while !stop.load(Ordering::SeqCst) {
                max_in_flight.fetch_max(state.scheduler.in_flight(), Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
    };

    // 有効 18 本 + 400 6 本 = 24 本を一斉に投げる。
    // max_tokens は 3..=6 を回して、応答本文の本数でリクエスト同一性を判定する。
    let mut plan: Vec<(&'static str, Option<usize>)> = Vec::new();
    for rep in 0..REPEATS {
        for (i, kind) in VALID_KINDS.iter().enumerate() {
            plan.push((kind, Some(3 + (i + rep) % 4)));
        }
        if rep < BAD_REPEATS {
            for kind in INVALID_KINDS {
                plan.push((kind, None));
            }
        }
    }
    assert_eq!(plan.len(), 24, "同時リクエスト数が 24 でない");

    let mut handles = Vec::with_capacity(plan.len());
    for (kind, max_tokens) in plan {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            match max_tokens {
                Some(n) => {
                    let (method, uri, body) = valid_spec(kind, n);
                    let r = send(&app, kind, method, uri, body.to_string()).await;
                    (r, Some(n))
                }
                None => {
                    let (method, uri) = invalid_spec(kind);
                    // 壊れた JSON (パース不能)。
                    let r = send(&app, kind, method, uri, "{\"messages\": ".to_string()).await;
                    (r, None)
                }
            }
        }));
    }

    let mut responses: Vec<(Resp, Option<usize>)> = Vec::with_capacity(handles.len());
    for (i, h) in handles.into_iter().enumerate() {
        let r = tokio::time::timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("リクエスト {i} が {WAIT:?} 以内に完了しない"))
            .unwrap();
        match r.1 {
            Some(n) => {
                validate_valid(&r.0, n);
            }
            None => validate_invalid(&r.0),
        }
        responses.push(r);
    }
    stop.store(true, Ordering::SeqCst);
    let _ = monitor.await;

    assert_eq!(responses.len(), 24);
    assert_eq!(
        responses.iter().filter(|(_, n)| n.is_some()).count(),
        18,
        "有効リクエスト数が 18 でない (400 が有効リクエストを止めた?)"
    );
    assert_eq!(
        responses.iter().filter(|(_, n)| n.is_none()).count(),
        6,
        "400 リクエスト数が 6 でない"
    );

    // 全応答の x-request-id がリクエスト間で衝突しない。
    let rids: Vec<String> = responses
        .iter()
        .map(|(r, _)| r.rid.clone().expect("x-request-id"))
        .collect();
    for id in &rids {
        assert!(id.starts_with("req-"), "生成 ID の形ではない: {id}");
    }
    let unique_rids: HashSet<&String> = rids.iter().collect();
    assert_eq!(
        unique_rids.len(),
        rids.len(),
        "x-request-id が衝突した: {} / {}",
        unique_rids.len(),
        rids.len()
    );

    // 生成 ID (msg_ / chatcmpl) もリクエスト間で衝突しない。
    // (ストリーミング本文は JSON ではないので、非ストリーミングの本文だけ読む)
    let mut body_ids: Vec<String> = Vec::new();
    for (r, n) in &responses {
        if n.is_none() {
            continue;
        }
        if matches!(r.kind, "anthropic_json" | "openai_chat_json") {
            let v = json_of(r);
            if let Some(id) = v["id"].as_str() {
                body_ids.push(id.to_string());
            }
        }
    }
    let unique_body_ids: HashSet<&String> = body_ids.iter().collect();
    assert_eq!(
        unique_body_ids.len(),
        body_ids.len(),
        "生成 ID が衝突した: {} / {}",
        unique_body_ids.len(),
        body_ids.len()
    );

    // 実際に並行していた (単なる直列実行では混在負荷を検証できない)。
    let peak = max_in_flight.load(Ordering::SeqCst);
    assert!(
        peak >= 2,
        "2 本以上が同時進行していない: max in_flight = {peak}"
    );

    // 完了後、厳密に idle へ戻る (期限付きポーリング)。
    let deadline = Instant::now() + WAIT;
    loop {
        if state.scheduler.pending() == 0 && state.scheduler.in_flight() == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "idle に戻らない: pending={} in_flight={}",
            state.scheduler.pending(),
            state.scheduler.in_flight()
        );
        tokio::time::sleep(POLL).await;
    }

    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が 0 でない");
    assert_eq!(state.scheduler.pending(), 0, "pending が 0 でない");

    // /metrics のゲージも 0。完了カウンタは進んでいる。
    let metrics = get_text(&app, "/metrics").await;
    assert_eq!(
        gauge(&metrics, "denno_requests_in_flight"),
        0,
        "metrics in_flight"
    );
    assert_eq!(
        gauge(&metrics, "denno_requests_queued"),
        0,
        "metrics queued"
    );
    assert!(
        gauge(&metrics, "denno_requests_completed_total") > 0,
        "完了カウンタが進んでいない (生成経路を通っていない)"
    );

    // busy スロットも 0 (400 はスロットを取らない)。
    let stats = get_json(&app, "/v1/cache/stats").await;
    assert!(
        stats["kv_slots"].as_u64().unwrap_or(0) > 0,
        "kv_slots={stats}"
    );
    assert_eq!(
        stats["kv_slots_busy"].as_u64(),
        Some(0),
        "busy スロットが残っている: {stats}"
    );

    // /ready の自己申告も idle。
    let ready = get_json(&app, "/ready").await;
    assert_eq!(ready["status"], "ready", "ready={ready}");
    assert_eq!(ready["pending"], 0, "ready={ready}");
    assert_eq!(ready["in_flight"], 0, "ready={ready}");
}
