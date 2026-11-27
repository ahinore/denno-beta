//! task 2349: プロトコル混在 + 運用エンドポイント同時実行の分離 (isolation) テスト。
//!
//! `mixed_proto_stress_1899.rs` が 3 プロトコル (Anthropic / OpenAI / Ollama) の
//! 同時混在と 400 混入を固定するのに対し、ここでは **運用エンドポイント**
//! (`/health` / `/ready` / `/metrics`) を同じバッチに交互に混ぜる。
//! 1 つのサーバー (1 Scheduler / 1 KV) に対し、次を一斉に投げる:
//!
//! - 6 種の有効な生成リクエスト (3 プロトコル x stream / 非 stream)
//! - 3 種の運用プローブ (`/health` / `/ready` / `/metrics`)
//!
//! 固定する性質:
//!
//! - 生成応答は自分のプロトコルの封筒・content-type・キャッシュヘッダを保ち、
//!   本文が自分のリクエストの生成列 (`t5 t6 ...`) と一致する (相互汚染ゼロ)。
//! - 運用応答は運用エンドポイントの封筒のまま (JSON / Prometheus text) で、
//!   生成リクエストの本文や SSE / NDJSON 断片が混ざらない。
//! - 全応答が `x-request-id` と `x-content-type-options: nosniff` を持ち、
//!   `x-request-id` はリクエスト間で衝突しない。
//! - 生成が in-flight の間もプローブは即座に 200 を返し、プローブ自体は
//!   スロット / 実行枠を消費しない (in_flight が増えない)。
//! - 完了後、Scheduler の in_flight / pending、`/metrics` のゲージ、
//!   `/v1/cache/stats` の busy スロットがすべて厳密に 0 に戻る (リーク無し)。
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

/// 有効な生成リクエスト 6 種 (3 プロトコル x stream / 非 stream)。
const PROTO_KINDS: [&str; 6] = [
    "openai_chat_json",
    "openai_chat_sse",
    "anthropic_json",
    "anthropic_sse",
    "ollama_chat_json",
    "ollama_chat_stream",
];

/// 運用プローブ 3 種。
const OPS_KINDS: [&str; 3] = ["health", "ready", "metrics"];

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

fn ops_uri(kind: &str) -> &'static str {
    match kind {
        "health" => "/health",
        "ready" => "/ready",
        "metrics" => "/metrics",
        other => panic!("未知の ops kind: {other}"),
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
    cache_control: String,
    nosniff: String,
    accel_buffering: String,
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
    let mut builder = Request::builder().method(method).uri(uri);
    if !body.is_empty() {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(Body::from(body)).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let content_type = header_str(&headers, "content-type");
    let cache_control = header_str(&headers, "cache-control");
    let nosniff = header_str(&headers, "x-content-type-options");
    let accel_buffering = header_str(&headers, "x-accel-buffering");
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
        cache_control,
        nosniff,
        accel_buffering,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

// ---------------------------------------------------------------------------
// フレーミング / ヘッダ検証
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

fn is_sse(kind: &str) -> bool {
    matches!(kind, "anthropic_sse" | "openai_chat_sse")
}

fn is_proto(kind: &str) -> bool {
    PROTO_KINDS.contains(&kind)
}

/// 全応答に共通のヘッダ衛生 + リクエスト ID。
fn validate_common_headers(r: &Resp) {
    assert_eq!(r.status, StatusCode::OK, "[{}] status={}", r.kind, r.status);
    assert_eq!(
        r.nosniff, "nosniff",
        "[{}] x-content-type-options が無い/違う",
        r.kind
    );
    let rid = r
        .rid
        .as_deref()
        .unwrap_or_else(|| panic!("[{}] x-request-id が無い", r.kind));
    assert!(
        rid.starts_with("req-") && !rid.is_empty(),
        "[{}] x-request-id の形が違う: {rid}",
        r.kind
    );
}

/// プロトコル / 運用で「自分の応答種別」のヘッダだけを持つことを固定する。
fn validate_headers(r: &Resp) {
    validate_common_headers(r);
    if is_proto(r.kind) {
        assert_eq!(
            r.cache_control, "no-store",
            "[{}] 推論応答に cache-control: no-store が無い",
            r.kind
        );
        if is_sse(r.kind) {
            assert_eq!(
                r.content_type, "text/event-stream",
                "[{}] content-type が SSE でない",
                r.kind
            );
            assert_eq!(
                r.accel_buffering, "no",
                "[{}] SSE に x-accel-buffering: no が無い",
                r.kind
            );
        } else {
            assert!(
                r.accel_buffering.is_empty(),
                "[{}] 非 SSE に x-accel-buffering が付いている: {:?}",
                r.kind,
                r.accel_buffering
            );
        }
    } else {
        // 運用プローブは生成応答のヘッダを引き継がない。
        assert!(
            r.accel_buffering.is_empty(),
            "[{}] 運用応答に x-accel-buffering が付いている",
            r.kind
        );
        match r.kind {
            "metrics" => {
                assert_eq!(
                    r.cache_control, "no-store",
                    "[/metrics] cache-control: no-store が無い"
                );
                assert_eq!(
                    r.content_type, "text/plain; version=0.0.4; charset=utf-8",
                    "[/metrics] content-type が Prometheus text でない"
                );
            }
            "health" | "ready" => {
                assert!(
                    r.cache_control.is_empty(),
                    "[{}] 運用 JSON に cache-control が付いている: {:?}",
                    r.kind,
                    r.cache_control
                );
                assert_eq!(
                    r.content_type, "application/json; charset=utf-8",
                    "[{}] content-type が JSON + charset でない",
                    r.kind
                );
            }
            other => panic!("未知の kind: {other}"),
        }
    }
}

/// 有効な生成応答を検証する。
fn validate_proto(r: &Resp, max_tokens: usize) {
    validate_headers(r);
    let want = expected_text(max_tokens);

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
            let events: Vec<&str> = r
                .body
                .lines()
                .filter_map(|l| l.strip_prefix("event: "))
                .collect();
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
}

/// 運用プローブ応答を検証する。`in_flight` / `pending` は観測値を返す。
fn validate_ops(r: &Resp) -> (u64, u64) {
    validate_headers(r);
    match r.kind {
        "health" => {
            let v = json_of(r);
            assert_eq!(v["status"], "ok", "[/health] body={v}");
            assert_eq!(
                v.as_object().map(|o| o.len()),
                Some(1),
                "[/health] 余計なフィールドが混ざる: {v}"
            );
            (0, 0)
        }
        "ready" => {
            let v = json_of(r);
            assert_eq!(v["status"], "ready", "[/ready] body={v}");
            assert_eq!(v["ready"], true, "[/ready] body={v}");
            assert_eq!(v["draining"], false, "[/ready] body={v}");
            assert_eq!(v["model"], "denno-test", "[/ready] body={v}");
            let in_flight = v["in_flight"]
                .as_u64()
                .unwrap_or_else(|| panic!("[/ready] in_flight が数値でない: {v}"));
            let pending = v["pending"]
                .as_u64()
                .unwrap_or_else(|| panic!("[/ready] pending が数値でない: {v}"));
            (in_flight, pending)
        }
        "metrics" => {
            assert!(
                !r.body.contains("chat.completion"),
                "[/metrics] OpenAI 断片が混入"
            );
            assert!(
                !r.body.contains("message_start"),
                "[/metrics] Anthropic 断片が混入"
            );
            assert!(
                r.body.contains("denno_model_info{model=\"denno-test\"} 1"),
                "[/metrics] model_info が無い: {}",
                r.body
            );
            (
                gauge(&r.body, "denno_requests_in_flight"),
                gauge(&r.body, "denno_requests_queued"),
            )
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

async fn get_json(app: &Router, uri: &str) -> Value {
    let body = get_text(app, uri).await;
    serde_json::from_str(&body).unwrap_or_else(|e| panic!("{uri} が JSON ではない ({e}): {body:?}"))
}

/// 完了後、全スロット / 実行枠が idle に戻ることを期限付きで確認する。
async fn assert_fully_idle(state: &Arc<AppState>, app: &Router, completed_at_least: u64) {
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

    let metrics = get_text(app, "/metrics").await;
    assert_eq!(
        gauge(&metrics, "denno_requests_in_flight"),
        0,
        "metrics in_flight が 0 でない"
    );
    assert_eq!(
        gauge(&metrics, "denno_requests_queued"),
        0,
        "metrics queued が 0 でない"
    );
    assert!(
        gauge(&metrics, "denno_requests_completed_total") >= completed_at_least,
        "完了カウンタが {completed_at_least} 未満 (生成経路を通っていない)"
    );

    // busy スロットも 0 (運用プローブはスロットを取らない)。
    let stats = get_json(app, "/v1/cache/stats").await;
    assert!(
        stats["kv_slots"].as_u64().unwrap_or(0) > 0,
        "kv_slots={stats}"
    );
    assert_eq!(
        stats["kv_slots_busy"].as_u64(),
        Some(0),
        "busy スロットが残っている: {stats}"
    );

    let ready = get_json(app, "/ready").await;
    assert_eq!(ready["status"], "ready", "ready={ready}");
    assert_eq!(ready["pending"], 0, "ready={ready}");
    assert_eq!(ready["in_flight"], 0, "ready={ready}");
}

// ---------------------------------------------------------------------------
// 本体
// ---------------------------------------------------------------------------

/// 生成 18 本 + 運用プローブ 9 本を一斉に投げ、封筒 / ヘッダ / 本文の分離を固定する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mixed_protocols_and_ops_keep_envelopes() {
    let state = state_with(
        Box::new(DelayModel {
            delay: Duration::from_millis(1),
        }),
        128,
    );
    let app = denno_server::router(state.clone());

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

    // 3 反復 x (生成 6 + 運用 3) = 27 本を交互に並べて一斉投入する。
    enum Job {
        Proto(&'static str, usize),
        Ops(&'static str),
    }
    let mut plan: Vec<Job> = Vec::new();
    for rep in 0..3usize {
        for (i, kind) in PROTO_KINDS.iter().enumerate() {
            plan.push(Job::Proto(kind, 2 + (i + rep) % 4));
        }
        for kind in OPS_KINDS {
            plan.push(Job::Ops(kind));
        }
    }
    assert_eq!(plan.len(), 27, "同時リクエスト数が 27 でない");

    let mut handles = Vec::with_capacity(plan.len());
    for job in plan {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            match job {
                Job::Proto(kind, n) => {
                    let (method, uri, body) = valid_spec(kind, n);
                    let r = send(&app, kind, method, uri, body.to_string()).await;
                    (r, Some(n))
                }
                Job::Ops(kind) => {
                    let r = send(&app, kind, Method::GET, ops_uri(kind), String::new()).await;
                    (r, None)
                }
            }
        }));
    }

    let mut proto_count = 0usize;
    let mut ops_count = 0usize;
    let mut rids: Vec<String> = Vec::new();
    let mut proto_body_ids: Vec<String> = Vec::new();
    for (i, h) in handles.into_iter().enumerate() {
        let (r, n) = tokio::time::timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("リクエスト {i} が {WAIT:?} 以内に完了しない"))
            .unwrap();
        match n {
            Some(n) => {
                validate_proto(&r, n);
                proto_count += 1;
                if matches!(r.kind, "anthropic_json" | "openai_chat_json") {
                    let v = json_of(&r);
                    if let Some(id) = v["id"].as_str() {
                        proto_body_ids.push(id.to_string());
                    }
                }
            }
            None => {
                let (in_flight, _pending) = validate_ops(&r);
                // 生成中でもプローブは自分の値を返す (数値であることだけ固定)。
                let _ = in_flight;
                ops_count += 1;
            }
        }
        rids.push(r.rid.clone().expect("x-request-id"));
    }
    stop.store(true, Ordering::SeqCst);
    let _ = monitor.await;

    assert_eq!(proto_count, 18, "生成リクエスト数が 18 でない");
    assert_eq!(ops_count, 9, "運用プローブ数が 9 でない");

    // 全 27 応答の x-request-id がリクエスト間で衝突しない。
    let unique_rids: HashSet<&String> = rids.iter().collect();
    assert_eq!(
        unique_rids.len(),
        rids.len(),
        "x-request-id が衝突した: {} / {}",
        unique_rids.len(),
        rids.len()
    );

    // 生成 ID (msg_ / chatcmpl) もリクエスト間で衝突しない。
    let unique_body_ids: HashSet<&String> = proto_body_ids.iter().collect();
    assert_eq!(
        unique_body_ids.len(),
        proto_body_ids.len(),
        "生成 ID が衝突した: {} / {}",
        unique_body_ids.len(),
        proto_body_ids.len()
    );

    // 実際に並行していた (単なる直列実行では混在負荷を検証できない)。
    let peak = max_in_flight.load(Ordering::SeqCst);
    assert!(
        peak >= 2,
        "2 本以上が同時進行していない: max in_flight = {peak}"
    );

    assert_fully_idle(&state, &app, 18).await;
}

/// 生成が in-flight の間に運用プローブを打ち、プローブが実行枠を消費せず
/// 生成を妨げないことを固定する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ops_probes_during_inflight_generation_do_not_consume_slots() {
    let state = state_with(
        Box::new(DelayModel {
            delay: Duration::from_millis(20),
        }),
        8,
    );
    let app = denno_server::router(state.clone());

    // 1 本だけ長めの生成を走らせる。
    let gen = {
        let app = app.clone();
        tokio::spawn(async move {
            let (method, uri, body) = valid_spec("anthropic_json", 6);
            send(&app, "anthropic_json", method, uri, body.to_string()).await
        })
    };

    // 実行枠に入るまで期限付きで待つ (固定 sleep は使わない)。
    let deadline = Instant::now() + WAIT;
    while state.scheduler.in_flight() == 0 {
        assert!(Instant::now() < deadline, "生成が in-flight にならない");
        tokio::time::sleep(POLL).await;
    }

    // 生成中の 3 プローブ。すべて即 200 で、実行枠は 1 のまま (増えない)。
    for kind in OPS_KINDS {
        let r = send(&app, kind, Method::GET, ops_uri(kind), String::new()).await;
        let (in_flight, pending) = validate_ops(&r);
        match kind {
            "ready" => {
                assert_eq!(in_flight, 1, "[/ready] 生成中の in_flight が 1 でない");
                assert_eq!(pending, 0, "[/ready] 生成中の pending が 0 でない");
            }
            "metrics" => {
                assert_eq!(
                    in_flight, 1,
                    "[/metrics] プローブが実行枠を消費した (in_flight が 1 でない)"
                );
                assert_eq!(pending, 0, "[/metrics] 生成中の queued が 0 でない");
            }
            _ => {}
        }
        assert_eq!(
            state.scheduler.in_flight(),
            1,
            "プローブ後に実行枠が増減した: in_flight={}",
            state.scheduler.in_flight()
        );
    }

    let r = tokio::time::timeout(WAIT, gen)
        .await
        .expect("生成が WAIT 以内に完了しない")
        .unwrap();
    validate_proto(&r, 6);

    assert_fully_idle(&state, &app, 1).await;
}
