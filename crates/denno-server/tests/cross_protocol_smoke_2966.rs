//! Task 2966: OpenAI / Anthropic / Ollama の**経路横断**スモークテスト。
//!
//! 同一の `DummyModel` (同一 seed) から、3 プロトコルの chat 経路
//! (非ストリーム + ストリーム) が **同じトークン列** を生成することを固定する。
//! 3 経路はどれも同じ Scheduler / chat template を通るため、プロンプトが同じなら
//! greedy (temperature 0) の生成は一致しなければならない。
//!
//! 検査項目:
//! - 6 応答 (3 プロトコル x 非ストリーム/ストリーム) の本文がバイト単位で一致
//! - 生成トークン数 (completion / output / eval_count) が一致
//! - 終端理由が各プロトコルの対応語 (stop / end_turn / stop) で一致
//! - ストリームは本文断片の連結が非ストリーム本文と一致
//!
//! DummyModel は「直前トークン + 1」を greedy で返す決定論モデル。GPU 不要・
//! 固定 sleep 無し。エンジンはリクエストごとに作り直す (prefix cache を共有しない)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::dummy_engine;
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
/// 同一 seed を 6 応答すべてに使う。
const SEED: u64 = 2966;
/// EOS まで届く長さ (DummyModel は t5..t11 -> EOS と進む)。
const MAX_TOKENS: u64 = 16;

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

/// 毎回新しいエンジンを同一 seed で作る (生成状態を共有しない)。
fn seeded_app() -> Router {
    app_from_engine(dummy_engine(MODEL, Some(SEED)).unwrap())
}

struct Resp {
    status: StatusCode,
    content_type: String,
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
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

// ---------------------------------------------------------------------------
// プロトコル別リクエスト
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    OpenAi,
    Anthropic,
    Ollama,
}

impl Proto {
    fn uri(self) -> &'static str {
        match self {
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Anthropic => "/v1/messages",
            Proto::Ollama => "/api/chat",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Proto::OpenAi => "openai",
            Proto::Anthropic => "anthropic",
            Proto::Ollama => "ollama",
        }
    }

    /// 全経路で同じ「user: t0 / assistant:」プロンプトになる body。
    fn body(self, stream: bool) -> Value {
        match self {
            Proto::OpenAi => {
                let mut v = json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "t0"}],
                    "max_tokens": MAX_TOKENS,
                    "temperature": 0.0,
                    "stream": stream,
                });
                if stream {
                    // 終端 usage を載せてもらう (非ストリームと同条件で比較するため)。
                    v["stream_options"] = json!({"include_usage": true});
                }
                v
            }
            Proto::Anthropic => json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "stream": stream,
            }),
            Proto::Ollama => json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": MAX_TOKENS},
                "stream": stream,
            }),
        }
    }
}

/// SSE の `data:` 行を JSON にしたもの ([DONE] は捨てる)。
fn sse_jsons(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("SSE data が JSON でない ({e}): {d:?}")))
        .collect()
}

fn ndjson_jsons(body: &str) -> Vec<Value> {
    assert!(!body.is_empty(), "NDJSON が空");
    assert!(body.ends_with('\n'), "NDJSON が改行で終わらない: {body:?}");
    body.lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("NDJSON 行が JSON でない ({e}): {l:?}")))
        .collect()
}

/// 生成本文 (非ストリーム)。
fn text_nonstream(p: Proto, v: &Value) -> String {
    let s = match p {
        Proto::OpenAi => v["choices"][0]["message"]["content"].as_str(),
        Proto::Anthropic => v["content"][0]["text"].as_str(),
        Proto::Ollama => v["message"]["content"].as_str(),
    };
    s.unwrap_or_else(|| panic!("[{}] 本文が文字列でない: {v}", p.name()))
        .to_string()
}

/// 生成本文 (ストリーム断片の連結)。
fn text_stream(p: Proto, events: &[Value]) -> String {
    let mut out = String::new();
    for e in events {
        match p {
            Proto::OpenAi => {
                if let Some(s) = e["choices"][0]["delta"]["content"].as_str() {
                    out.push_str(s);
                }
            }
            Proto::Anthropic => {
                if e["type"] == "content_block_delta" && e["delta"]["type"] == "text_delta" {
                    out.push_str(e["delta"]["text"].as_str().unwrap());
                }
            }
            Proto::Ollama => {
                if let Some(s) = e["message"]["content"].as_str() {
                    out.push_str(s);
                }
            }
        }
    }
    out
}

/// 生成トークン数。
fn completion_tokens_nonstream(p: Proto, v: &Value) -> u64 {
    match p {
        Proto::OpenAi => v["usage"]["completion_tokens"].as_u64(),
        Proto::Anthropic => v["usage"]["output_tokens"].as_u64(),
        Proto::Ollama => v["eval_count"].as_u64(),
    }
    .unwrap_or_else(|| panic!("[{}] 生成トークン数が無い: {v}", p.name()))
}

fn completion_tokens_stream(p: Proto, events: &[Value]) -> u64 {
    match p {
        Proto::OpenAi => events
            .iter()
            .find_map(|e| e["usage"]["completion_tokens"].as_u64()),
        Proto::Anthropic => events
            .iter()
            .find_map(|e| e["usage"]["output_tokens"].as_u64()),
        Proto::Ollama => events.last().and_then(|e| e["eval_count"].as_u64()),
    }
    .unwrap_or_else(|| panic!("[{}] ストリームに生成トークン数が無い: {events:?}", p.name()))
}

/// 終端理由 (各プロトコルの語彙で)。
fn stop_reason_nonstream(p: Proto, v: &Value) -> String {
    let s = match p {
        Proto::OpenAi => v["choices"][0]["finish_reason"].as_str(),
        Proto::Anthropic => v["stop_reason"].as_str(),
        Proto::Ollama => v["done_reason"].as_str(),
    };
    s.unwrap_or_else(|| panic!("[{}] 終端理由が無い: {v}", p.name()))
        .to_string()
}

fn stop_reason_stream(p: Proto, events: &[Value]) -> String {
    let s = match p {
        Proto::OpenAi => events.iter().find_map(|e| e["choices"][0]["finish_reason"].as_str()),
        Proto::Anthropic => events
            .iter()
            .find(|e| e["type"] == "message_delta")
            .and_then(|e| e["delta"]["stop_reason"].as_str()),
        Proto::Ollama => events.last().and_then(|e| e["done_reason"].as_str()),
    };
    s.unwrap_or_else(|| panic!("[{}] ストリームに終端理由が無い: {events:?}", p.name()))
        .to_string()
}

/// プロトコルごとの終端理由の期待語 (意味が同じことを示す)。
fn expected_stop_reason(p: Proto) -> &'static str {
    match p {
        Proto::OpenAi => "stop",
        Proto::Anthropic => "end_turn",
        Proto::Ollama => "stop",
    }
}

// ---------------------------------------------------------------------------
// 本体
// ---------------------------------------------------------------------------

#[tokio::test]
async fn three_protocols_generate_identical_tokens_nonstream() {
    let mut texts = Vec::new();
    let mut tokens = Vec::new();
    for p in [Proto::OpenAi, Proto::Anthropic, Proto::Ollama] {
        let r = post(&seeded_app(), p.uri(), &p.body(false)).await;
        assert_eq!(r.status, StatusCode::OK, "[{}] {}", p.name(), r.body);
        assert!(
            r.content_type.starts_with("application/json"),
            "[{}] ct={}",
            p.name(),
            r.content_type
        );
        let v: Value = serde_json::from_str(&r.body)
            .unwrap_or_else(|e| panic!("[{}] JSON でない ({e}): {}", p.name(), r.body));
        let text = text_nonstream(p, &v);
        assert!(!text.is_empty(), "[{}] 生成が空: {v}", p.name());
        assert_eq!(
            stop_reason_nonstream(p, &v),
            expected_stop_reason(p),
            "[{}] 終端理由: {v}",
            p.name()
        );
        texts.push((p, text));
        tokens.push((p, completion_tokens_nonstream(p, &v)));
    }

    let (base_proto, base_text) = &texts[0];
    for (p, text) in &texts[1..] {
        assert_eq!(
            text.as_bytes(),
            base_text.as_bytes(),
            "[{}] の本文が [{}] と違う: {:?} vs {:?}",
            p.name(),
            base_proto.name(),
            text,
            base_text
        );
    }
    let base_tokens = tokens[0].1;
    for (p, n) in &tokens[1..] {
        assert_eq!(
            *n, base_tokens,
            "[{}] の生成トークン数 {} が [{}] の {} と違う",
            p.name(),
            n,
            tokens[0].0.name(),
            base_tokens
        );
    }
}

#[tokio::test]
async fn three_protocols_generate_identical_tokens_stream() {
    let mut texts = Vec::new();
    let mut tokens = Vec::new();
    for p in [Proto::OpenAi, Proto::Anthropic, Proto::Ollama] {
        let r = post(&seeded_app(), p.uri(), &p.body(true)).await;
        assert_eq!(r.status, StatusCode::OK, "[{}] {}", p.name(), r.body);
        let expected_ct = if p == Proto::Ollama {
            "application/x-ndjson"
        } else {
            "text/event-stream"
        };
        assert!(
            r.content_type.starts_with(expected_ct),
            "[{}] ct={}",
            p.name(),
            r.content_type
        );
        let events = if p == Proto::Ollama {
            ndjson_jsons(&r.body)
        } else {
            sse_jsons(&r.body)
        };
        assert!(!events.is_empty(), "[{}] イベントが無い: {}", p.name(), r.body);
        let text = text_stream(p, &events);
        assert!(!text.is_empty(), "[{}] 生成が空: {:?}", p.name(), events);
        assert_eq!(
            stop_reason_stream(p, &events),
            expected_stop_reason(p),
            "[{}] 終端理由: {events:?}",
            p.name()
        );
        texts.push((p, text));
        tokens.push((p, completion_tokens_stream(p, &events)));
    }

    let (base_proto, base_text) = &texts[0];
    for (p, text) in &texts[1..] {
        assert_eq!(
            text.as_bytes(),
            base_text.as_bytes(),
            "[{}] のストリーム本文が [{}] と違う: {:?} vs {:?}",
            p.name(),
            base_proto.name(),
            text,
            base_text
        );
    }
    let base_tokens = tokens[0].1;
    for (p, n) in &tokens[1..] {
        assert_eq!(
            *n, base_tokens,
            "[{}] のストリーム生成トークン数 {} が [{}] の {} と違う",
            p.name(),
            n,
            tokens[0].0.name(),
            base_tokens
        );
    }
}

/// 各プロトコルで「ストリーム連結 = 非ストリーム本文」「トークン数一致」。
#[tokio::test]
async fn stream_matches_nonstream_within_each_protocol() {
    for p in [Proto::OpenAi, Proto::Anthropic, Proto::Ollama] {
        let ns = post(&seeded_app(), p.uri(), &p.body(false)).await;
        assert_eq!(ns.status, StatusCode::OK, "[{}] {}", p.name(), ns.body);
        let ns: Value = serde_json::from_str(&ns.body).unwrap();

        let st = post(&seeded_app(), p.uri(), &p.body(true)).await;
        assert_eq!(st.status, StatusCode::OK, "[{}] {}", p.name(), st.body);
        let events = if p == Proto::Ollama {
            ndjson_jsons(&st.body)
        } else {
            sse_jsons(&st.body)
        };

        assert_eq!(
            text_stream(p, &events).as_bytes(),
            text_nonstream(p, &ns).as_bytes(),
            "[{}] ストリーム連結が非ストリームと違う",
            p.name()
        );
        assert_eq!(
            completion_tokens_stream(p, &events),
            completion_tokens_nonstream(p, &ns),
            "[{}] 生成トークン数が不一致",
            p.name()
        );
        assert_eq!(
            stop_reason_stream(p, &events),
            stop_reason_nonstream(p, &ns),
            "[{}] 終端理由が不一致",
            p.name()
        );
    }
}

/// 同一 seed の再実行は同じ本文を返す (決定性の証拠)。
#[tokio::test]
async fn same_seed_reproduces_identical_output() {
    let first = post(&seeded_app(), Proto::OpenAi.uri(), &Proto::OpenAi.body(false)).await;
    let second = post(&seeded_app(), Proto::OpenAi.uri(), &Proto::OpenAi.body(false)).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.body);
    assert_eq!(second.status, StatusCode::OK, "{}", second.body);
    let a: Value = serde_json::from_str(&first.body).unwrap();
    let b: Value = serde_json::from_str(&second.body).unwrap();
    assert_eq!(
        text_nonstream(Proto::OpenAi, &a),
        text_nonstream(Proto::OpenAi, &b),
        "同一 seed で本文が変わった"
    );
}
