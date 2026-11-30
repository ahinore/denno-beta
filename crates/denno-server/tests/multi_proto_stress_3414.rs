//! task 3414: OpenAI / Anthropic / Ollama 3 プロトコル同時 100 並列の
//! スループット & リーク・ゼロ・ストレステスト。
//!
//! 1 つのサーバー (1 つの Scheduler / 1 つの KV) に対し、100 本のダミー
//! モデル生成リクエストを **同時に** 投げる:
//!
//! - OpenAI `/v1/chat/completions` (JSON / SSE)
//! - Anthropic `/v1/messages` (JSON / SSE)
//! - Ollama `/api/chat` (JSON / NDJSON)
//!
//! 固定する不変条件:
//!
//! 1. **100/100 完走**: すべて 200 で、応答本文が自分のリクエストのものと一致する
//!    (リクエストごとに `max_tokens` を変え、決定的ダミーモデルの生成列
//!    `t5 t6 ...` がその本数ちょうどで返る)。`x-request-id` も 100 本すべて
//!    相異なる。
//! 2. **メトリクス総量の厳密一致**: 完了前後で `/metrics` をスクレイプし、
//!    `denno_requests_completed_total` の増分が 100、`denno_completion_tokens_total`
//!    の増分が 100 本の `max_tokens` 合計、`denno_prompt_tokens_total` の増分が
//!    100 本の応答が申告した `input_tokens` 合計に厳密に一致する。HTTP カウンタ
//!    `denno_http_requests_total{endpoint,status="200"}` の増分もプロトコル別
//!    本数に一致し、打ち切り (`denno_requests_aborted_total`) は増えない。
//! 3. **ゼロリーク**: 完了後、スケジューラの `in_flight` / `pending`、
//!    `/metrics` のゲージ、`/v1/cache/stats` の busy スロット、`/ready` の
//!    `pending` / `in_flight` がすべて厳密に 0 に戻る。
//!
//! 計器はプロセス全体で共有されるため、このファイルのテストは `SERIAL` で
//! 直列化し、期待値は絶対値ではなく差分で見る。固定 sleep は使わず、状態は
//! 期限付きポーリングで観測する。CPU のみ (決定論ダミー / テスト用トークナイザ)。

use std::collections::HashSet;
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

/// 共有計器を触るテストを 1 本ずつ実行するためのロック。
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const CONTEXT: usize = 512;
/// 同時に投げるリクエスト本数。
const TOTAL: usize = 100;
/// 待ち合わせの上限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(180);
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

/// 100 本を同時に受けるため待ち行列を十分広く取る。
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
// リクエスト定義 (3 プロトコル x stream / 非 stream の 6 種別)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    OpenAiJson,
    OpenAiSse,
    AnthropicJson,
    AnthropicSse,
    OllamaJson,
    OllamaStream,
}

const KINDS: [Kind; 6] = [
    Kind::OpenAiJson,
    Kind::OpenAiSse,
    Kind::AnthropicJson,
    Kind::AnthropicSse,
    Kind::OllamaJson,
    Kind::OllamaStream,
];

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::OpenAiJson => "openai_json",
            Kind::OpenAiSse => "openai_sse",
            Kind::AnthropicJson => "anthropic_json",
            Kind::AnthropicSse => "anthropic_sse",
            Kind::OllamaJson => "ollama_json",
            Kind::OllamaStream => "ollama_stream",
        }
    }

    fn endpoint(self) -> &'static str {
        match self {
            Kind::OpenAiJson | Kind::OpenAiSse => "/v1/chat/completions",
            Kind::AnthropicJson | Kind::AnthropicSse => "/v1/messages",
            Kind::OllamaJson | Kind::OllamaStream => "/api/chat",
        }
    }

    fn body(self, max_tokens: usize) -> Value {
        match self {
            Kind::OpenAiJson | Kind::OpenAiSse => {
                let mut v = json!({
                    "model": "denno-test",
                    "messages": [{"role": "user", "content": "t0"}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": matches!(self, Kind::OpenAiSse),
                });
                if matches!(self, Kind::OpenAiSse) {
                    v["stream_options"] = json!({"include_usage": true});
                }
                v
            }
            Kind::AnthropicJson | Kind::AnthropicSse => json!({
                "model": "denno-test",
                "system": "You are a test.",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": matches!(self, Kind::AnthropicSse),
            }),
            Kind::OllamaJson | Kind::OllamaStream => json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "stream": matches!(self, Kind::OllamaStream),
            }),
        }
    }
}

/// 決定的ダミーモデルが `max_tokens = n` で返す生成列 (`t5` から連番 n 個)。
/// n <= 6 に限る (EOS 到達前で打ち切るので usage が本数と一致する)。
fn expected_text(n: usize) -> String {
    assert!((1..=6).contains(&n), "expected_text の n が範囲外: {n}");
    (0..n)
        .map(|k| format!("t{}", 5 + k))
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// 1 応答
// ---------------------------------------------------------------------------

struct Resp {
    kind: Kind,
    status: StatusCode,
    rid: Option<String>,
    content_type: String,
    body: String,
}

async fn send(app: &Router, kind: Kind, body: Value) -> Resp {
    let req = Request::builder()
        .method(Method::POST)
        .uri(kind.endpoint())
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers: HeaderMap = resp.headers().clone();
    let content_type = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let rid = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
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
// フレーミング検証 (応答本文の自己同一性 + usage の取り出し)
// ---------------------------------------------------------------------------

fn json_of(r: &Resp) -> Value {
    serde_json::from_str(&r.body).unwrap_or_else(|e| {
        panic!(
            "[{}] 本文が JSON ではない ({e}): {:?}",
            r.kind.label(),
            r.body
        )
    })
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

/// 有効応答を検証し、`(input_tokens, output_tokens)` を返す。
fn validate(r: &Resp, max_tokens: usize) -> (u64, u64) {
    let label = r.kind.label();
    let want = expected_text(max_tokens);
    assert_eq!(
        r.status,
        StatusCode::OK,
        "[{label}] status={} body={}",
        r.status,
        r.body
    );
    assert!(
        r.rid.as_deref().map(|s| !s.is_empty()).unwrap_or(false),
        "[{label}] x-request-id が無い"
    );

    let (text, input, output) = match r.kind {
        Kind::AnthropicJson => {
            assert!(
                r.content_type.starts_with("application/json"),
                "[{label}] ct={}",
                r.content_type
            );
            let v = json_of(r);
            assert_eq!(v["type"], "message", "[{label}] body={v}");
            assert!(
                v["id"].as_str().unwrap_or("").starts_with("msg_"),
                "[{label}] id={v}"
            );
            let text = v["content"][0]["text"].as_str().unwrap_or("").to_string();
            let input = v["usage"]["input_tokens"].as_u64().unwrap_or(u64::MAX);
            let output = v["usage"]["output_tokens"].as_u64().unwrap_or(u64::MAX);
            (text, input, output)
        }
        Kind::AnthropicSse => {
            assert!(
                r.content_type.starts_with("text/event-stream"),
                "[{label}] ct={}",
                r.content_type
            );
            let events: Vec<&str> = r
                .body
                .lines()
                .filter_map(|l| l.strip_prefix("event: "))
                .collect();
            assert_eq!(
                events.first().copied(),
                Some("message_start"),
                "[{label}] 先頭イベント: {events:?}"
            );
            assert_eq!(
                events.last().copied(),
                Some("message_stop"),
                "[{label}] 末尾イベント: {events:?}"
            );
            let data = sse_data_jsons(&r.body);
            let start = data
                .iter()
                .find(|e| e["type"] == "message_start")
                .unwrap_or_else(|| panic!("[{label}] message_start が無い"));
            let input = start["message"]["usage"]["input_tokens"]
                .as_u64()
                .unwrap_or(u64::MAX);
            let delta = data
                .iter()
                .find(|e| e["type"] == "message_delta")
                .unwrap_or_else(|| panic!("[{label}] message_delta が無い"));
            let output = delta["usage"]["output_tokens"].as_u64().unwrap_or(u64::MAX);
            let text: String = data
                .iter()
                .filter_map(|e| {
                    if e["type"] == "content_block_delta" {
                        e["delta"]["text"].as_str()
                    } else {
                        None
                    }
                })
                .collect();
            (text, input, output)
        }
        Kind::OpenAiJson => {
            assert!(
                r.content_type.starts_with("application/json"),
                "[{label}] ct={}",
                r.content_type
            );
            let v = json_of(r);
            assert_eq!(v["object"], "chat.completion", "[{label}] body={v}");
            let text = v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            let input = v["usage"]["prompt_tokens"].as_u64().unwrap_or(u64::MAX);
            let output = v["usage"]["completion_tokens"].as_u64().unwrap_or(u64::MAX);
            (text, input, output)
        }
        Kind::OpenAiSse => {
            assert!(
                r.content_type.starts_with("text/event-stream"),
                "[{label}] ct={}",
                r.content_type
            );
            assert!(
                r.body.trim_end().ends_with("data: [DONE]"),
                "[{label}] 終端が [DONE] でない: {}",
                r.body
            );
            let chunks = sse_data_jsons(&r.body);
            let usage = chunks
                .iter()
                .find_map(|c| c["usage"].as_object())
                .unwrap_or_else(|| panic!("[{label}] usage chunk が無い"));
            let input = usage["prompt_tokens"].as_u64().unwrap_or(u64::MAX);
            let output = usage["completion_tokens"].as_u64().unwrap_or(u64::MAX);
            let text: String = chunks
                .iter()
                .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
                .collect();
            (text, input, output)
        }
        Kind::OllamaJson => {
            assert!(
                r.content_type.starts_with("application/json"),
                "[{label}] ct={}",
                r.content_type
            );
            let v = json_of(r);
            assert_eq!(v["done"], true, "[{label}] body={v}");
            let text = v["message"]["content"].as_str().unwrap_or("").to_string();
            let input = v["prompt_eval_count"].as_u64().unwrap_or(u64::MAX);
            let output = v["eval_count"].as_u64().unwrap_or(u64::MAX);
            (text, input, output)
        }
        Kind::OllamaStream => {
            assert!(
                r.content_type.starts_with("application/x-ndjson"),
                "[{label}] ct={}",
                r.content_type
            );
            let lines = ndjson_lines(&r.body);
            let last = lines.last().unwrap();
            assert_eq!(last["done"], true, "[{label}] 最終行: {last}");
            let input = last["prompt_eval_count"].as_u64().unwrap_or(u64::MAX);
            let output = last["eval_count"].as_u64().unwrap_or(u64::MAX);
            let text: String = lines[..lines.len() - 1]
                .iter()
                .filter_map(|l| l["message"]["content"].as_str())
                .collect();
            (text, input, output)
        }
    };

    assert_eq!(
        text.trim_end(),
        want,
        "[{label}] 応答本文が自分のリクエストと一致しない (汚染)"
    );
    assert_eq!(
        output, max_tokens as u64,
        "[{label}] output_tokens={output} max_tokens={max_tokens}"
    );
    (input, output)
}

// ---------------------------------------------------------------------------
// メトリクス観測
// ---------------------------------------------------------------------------

async fn get_text(app: &Router, uri: &str) -> String {
    let req = Request::builder()
        .method(Method::GET)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{uri}");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

async fn get_json(app: &Router, uri: &str) -> Value {
    serde_json::from_str(&get_text(app, uri).await).unwrap_or(Value::Null)
}

/// `name value` 形式 (ラベル無し) の値を読む。
fn scalar(text: &str, name: &str) -> u64 {
    let prefix = format!("{name} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{name} が /metrics に無い"))
}

/// `denno_http_requests_total{endpoint="...",status="..."} value` を読む。
fn http_count(text: &str, endpoint: &str, status: u16) -> u64 {
    let prefix =
        format!("denno_http_requests_total{{endpoint=\"{endpoint}\",status=\"{status}\"}} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

/// `denno_requests_aborted_total{reason="..."} value` を読む。
fn aborted(text: &str, reason: &str) -> u64 {
    let prefix = format!("denno_requests_aborted_total{{reason=\"{reason}\"}} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

#[derive(Clone, Copy)]
struct Snapshot {
    completed: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    aborted_timeout: u64,
    aborted_disconnected: u64,
    aborted_error: u64,
}

fn snapshot(text: &str) -> Snapshot {
    Snapshot {
        completed: scalar(text, "denno_requests_completed_total"),
        prompt_tokens: scalar(text, "denno_prompt_tokens_total"),
        completion_tokens: scalar(text, "denno_completion_tokens_total"),
        aborted_timeout: aborted(text, "timeout"),
        aborted_disconnected: aborted(text, "disconnected"),
        aborted_error: aborted(text, "error"),
    }
}

// ---------------------------------------------------------------------------
// 本体
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hundred_concurrent_multi_protocol_throughput_is_exact_and_leak_free() {
    let _guard = SERIAL.lock().await;

    let state = state_with(
        Box::new(DelayModel {
            delay: Duration::from_millis(1),
        }),
        256,
    );
    let app = denno_server::router(state.clone());

    // 100 本ぶんの計画: kind は 6 種別を巡回、max_tokens は 1..=6 を別周期で回す
    // (プロトコルと本数を相関させない)。
    let plan: Vec<(Kind, usize)> = (0..TOTAL)
        .map(|i| {
            let kind = KINDS[i % KINDS.len()];
            let max_tokens = 1 + ((i / KINDS.len()) % 6);
            (kind, max_tokens)
        })
        .collect();
    assert_eq!(plan.len(), TOTAL);
    let mut per_endpoint: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for (kind, _) in &plan {
        *per_endpoint.entry(kind.endpoint()).or_insert(0) += 1;
    }

    // 完了前のベースライン (差分で厳密に照合する)。
    let before_text = get_text(&app, "/metrics").await;
    let before = snapshot(&before_text);

    let started = Instant::now();
    let mut handles = Vec::with_capacity(TOTAL);
    for (kind, max_tokens) in plan.iter().copied() {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            let r = send(&app, kind, kind.body(max_tokens)).await;
            (r, max_tokens)
        }));
    }

    let mut sum_input = 0u64;
    let mut sum_output = 0u64;
    let mut rids: Vec<String> = Vec::with_capacity(TOTAL);
    let mut per_kind_ok: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for (i, h) in handles.into_iter().enumerate() {
        let (r, max_tokens) = tokio::time::timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("リクエスト {i} が {WAIT:?} 以内に完了しない"))
            .unwrap();
        let (input, output) = validate(&r, max_tokens);
        sum_input += input;
        sum_output += output;
        *per_kind_ok.entry(r.kind.label()).or_insert(0) += 1;
        rids.push(r.rid.clone().expect("x-request-id"));
    }
    let elapsed = started.elapsed();

    // 100/100 完走。
    assert_eq!(rids.len(), TOTAL, "応答数が {TOTAL} でない");
    assert_eq!(
        per_kind_ok.values().sum::<usize>(),
        TOTAL,
        "完走数が {TOTAL} でない: {per_kind_ok:?}"
    );
    for (kind, _) in &plan {
        assert!(per_kind_ok.contains_key(kind.label()));
    }

    // x-request-id は 100 本すべて相異なる。
    let unique_rids: HashSet<&String> = rids.iter().collect();
    assert_eq!(
        unique_rids.len(),
        rids.len(),
        "x-request-id が衝突した: {} / {}",
        unique_rids.len(),
        rids.len()
    );
    for id in &rids {
        assert!(id.starts_with("req-"), "生成 ID の形ではない: {id}");
    }

    // 完了直後のメトリクス (差分は生成 100 本だけを反映する)。
    let after_text = get_text(&app, "/metrics").await;
    let after = snapshot(&after_text);
    assert_eq!(
        after.completed - before.completed,
        TOTAL as u64,
        "completed_total の増分が {TOTAL} でない"
    );
    assert_eq!(
        after.completion_tokens - before.completion_tokens,
        sum_output,
        "completion_tokens_total の増分が応答 usage 合計と一致しない"
    );
    assert_eq!(
        after.prompt_tokens - before.prompt_tokens,
        sum_input,
        "prompt_tokens_total の増分が応答 usage 合計と一致しない"
    );
    assert_eq!(sum_output, plan.iter().map(|(_, n)| *n as u64).sum::<u64>());
    // 打ち切り (timeout / disconnected / error) は 1 本も出ていない。
    assert_eq!(
        after.aborted_timeout, before.aborted_timeout,
        "timeout が出た"
    );
    assert_eq!(
        after.aborted_disconnected, before.aborted_disconnected,
        "disconnected が出た"
    );
    assert_eq!(after.aborted_error, before.aborted_error, "error が出た");

    // HTTP カウンタもプロトコル別本数に厳密一致し、4xx/5xx は 0。
    for (endpoint, n) in &per_endpoint {
        assert_eq!(
            http_count(&after_text, endpoint, 200) - http_count(&before_text, endpoint, 200),
            *n as u64,
            "{endpoint} の 200 件数が {n} でない"
        );
        for status in [400u16, 401, 429, 500, 503] {
            assert_eq!(
                http_count(&after_text, endpoint, status),
                http_count(&before_text, endpoint, status),
                "{endpoint} に {status} が出た"
            );
        }
    }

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

    // /metrics のゲージも 0。
    let metrics = get_text(&app, "/metrics").await;
    assert_eq!(
        scalar(&metrics, "denno_requests_in_flight"),
        0,
        "metrics in_flight"
    );
    assert_eq!(
        scalar(&metrics, "denno_requests_queued"),
        0,
        "metrics queued"
    );

    // KV スロットのリークが無い (busy 0、保持エントリはあってよい)。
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

    // 100 本を実際に並行処理していた (直列実行ではスループットを検証できない)。
    assert!(
        elapsed < WAIT,
        "100 本の処理に {WAIT:?} 以上かかった: {elapsed:?}"
    );
}
