//! Task 2444: Anthropic `/v1/messages` の `max_tokens` 境界テスト。
//!
//! 既存ファイルとの役割分担:
//! - `max_tokens_default.rs`: 未指定 → 既定 1024 / 明示 0 / 明示尊重の基本形
//! - `anthropic_edge_974.rs`: 壊れた JSON と `1e300` (usize 不能) の 4xx 封筒
//! - `edge_cases_924.rs`: 負値 400・過大値 clamp の横断スモーク
//! - `anthropic_sse_edge_1619.rs`: `max_tokens=0` の SSE 骨格
//! - 本ファイル: `max_tokens` の**型と境界値**に限定する
//!   - 未指定 (フィールド欠落) が既定上限で打ち切られること (非ストリーム / SSE)
//!   - `0` が prefill のみ (output_tokens 0) として尊重されること
//!   - `1` がちょうど 1 トークンで打ち切られること
//!   - `null` が未指定として扱われること (本サーバーの受理仕様)
//!   - 負値 / 文字列 / 真偽値 / 小数 / usize 超過 (2^64) が 400 封筒になり、
//!     入力値がエラー文言へ反射されないこと
//!   - `usize` に収まる巨大値 (u64::MAX) が `MAX_TOKENS_CLAMP` (4096) へ
//!     clamp され、実生成も 4096 トークンで止まること
//!   - 400 の後も後続リクエストが正常に処理されること (スロット残留なし)
//!
//! fixture は `max_tokens_default.rs` と同一方式の `EndlessModel`
//! (EOS を選ばない決定論的ダミー) を使う。max_tokens まで必ず生成が続くため、
//! `usage.output_tokens` で実効上限を直接観測できる。GPU 不要。
//! `src/` は変更しない (test-only スコープ)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{
    resolve_max_tokens, AppState, EngineInfo, Scheduler, DEFAULT_MAX_TOKENS, MAX_TOKENS_CLAMP,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MESSAGES: &str = "/v1/messages";
const COUNT_TOKENS: &str = "/v1/messages/count_tokens";
/// テスト用モデルのコンテキスト長 (clamp 上限 4096 + プロンプトが収まる大きさ)
const TEST_CONTEXT: usize = 8192;

/// EOS を決して出力しない決定論的ダミーモデル (peak = 直前トークン + 1、
/// EOS の位置だけ +1 ずらして回避)。生成は max_tokens まで必ず続く。
struct EndlessModel;

impl Model for EndlessModel {
    fn context(&self) -> usize {
        TEST_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        let peak = (last + 1) % DUMMY_VOCAB;
        let peak = if peak == DUMMY_EOS as usize {
            peak + 1
        } else {
            peak
        };
        logits[peak] = 5.0;
        logits[(peak + 1) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, TEST_CONTEXT)
    }
}

fn test_app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(EndlessModel), tok, "denno-test", None);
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

/// `max_tokens` を持たない基本ボディ (フィールド欠落 = 未指定)。
fn base_body() -> Value {
    json!({
        "model": "denno-test",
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

async fn post_json(app: &Router, uri: &str, body: &Value) -> (StatusCode, Value) {
    let (status, text) = post_raw(app, uri, &body.to_string()).await;
    let v = serde_json::from_str(&text).unwrap_or_else(|_| panic!("JSON でない: {text}"));
    (status, v)
}

async fn nonstream(app: &Router, body: &Value) -> Value {
    let mut body = body.clone();
    body["stream"] = json!(false);
    let (status, v) = post_json(app, MESSAGES, &body).await;
    assert_eq!(status, StatusCode::OK, "body = {v}");
    v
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

async fn stream(app: &Router, body: &Value) -> Vec<(String, Value)> {
    let mut body = body.clone();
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

fn assert_error_envelope(status: StatusCode, v: &Value) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "body = {v}");
    assert_eq!(v["type"], "error", "body = {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "body = {v}");
    let msg = v["error"]["message"].as_str().unwrap_or_default();
    assert!(!msg.is_empty(), "error.message が空: {v}");
}

// ---------------------------------------------------------------------------
// 未指定 (フィールド欠落)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn missing_max_tokens_uses_default_cap_nonstream() {
    let app = test_app();
    let ns = nonstream(&app, &base_body()).await;

    assert_eq!(ns["type"], "message", "ns = {ns}");
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(
        ns["usage"]["output_tokens"], DEFAULT_MAX_TOKENS as u64,
        "未指定が既定上限で打ち切られていない: ns = {ns}"
    );
    assert!(!text_of(&ns).is_empty(), "本文が空: ns = {ns}");
    assert_eq!(
        resolve_max_tokens(None, None),
        DEFAULT_MAX_TOKENS,
        "既定上限の定数が変わった"
    );
}

#[tokio::test]
async fn missing_max_tokens_uses_default_cap_stream() {
    let app = test_app();
    let frames = stream(&app, &base_body()).await;

    let ty = types(&frames);
    assert_eq!(ty.first(), Some(&"message_start"));
    assert_eq!(ty.last(), Some(&"message_stop"));
    let delta = delta_of(&frames);
    assert_eq!(
        delta["delta"]["stop_reason"], "max_tokens",
        "delta = {delta}"
    );
    assert_eq!(
        delta["usage"]["output_tokens"], DEFAULT_MAX_TOKENS as u64,
        "SSE の output_tokens が既定上限でない: {delta}"
    );
    assert!(!stream_text(&frames).is_empty(), "SSE 本文が空");
}

/// `null` は `Option::None` としてデシリアライズされ、未指定と同じ既定上限になる
/// (本サーバーは Anthropic 仕様より緩く受理する)。
#[tokio::test]
async fn null_max_tokens_is_treated_as_unspecified() {
    let mut body = base_body();
    body["max_tokens"] = Value::Null;
    let ns = nonstream(&test_app(), &body).await;

    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(
        ns["usage"]["output_tokens"], DEFAULT_MAX_TOKENS as u64,
        "null が既定上限へ倒れていない: ns = {ns}"
    );
}

// ---------------------------------------------------------------------------
// 0 / 1 トークン
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zero_max_tokens_is_prefill_only() {
    let app = test_app();
    let mut body = base_body();
    body["max_tokens"] = json!(0);

    let ns = nonstream(&app, &body).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 0, "ns = {ns}");
    assert_eq!(text_of(&ns), "", "ns = {ns}");

    let frames = stream(&app, &body).await;
    assert_eq!(
        types(&frames),
        vec![
            "message_start",
            "content_block_start",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(stream_text(&frames), "");
    let delta = delta_of(&frames);
    assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta["usage"]["output_tokens"], 0);
    assert_eq!(
        delta["usage"]["output_tokens"], ns["usage"]["output_tokens"],
        "SSE と非ストリームで output_tokens が違う"
    );
}

#[tokio::test]
async fn one_max_tokens_generates_exactly_one_token() {
    let app = test_app();
    let mut body = base_body();
    body["max_tokens"] = json!(1);

    let ns = nonstream(&app, &body).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 1, "ns = {ns}");
    let ns_text = text_of(&ns);
    assert!(!ns_text.is_empty(), "1 トークンなのに本文が空: ns = {ns}");

    let frames = stream(&app, &body).await;
    let delta = delta_of(&frames);
    assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta["usage"]["output_tokens"], 1, "delta = {delta}");
    assert_eq!(
        stream_text(&frames),
        ns_text.trim_end(),
        "SSE と非ストリームの本文が違う"
    );
}

// ---------------------------------------------------------------------------
// 型エラー / usize 超過 → 400
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_max_tokens_values_are_400_envelopes() {
    let app = test_app();
    // 文字列ケースは「反射しない」ことも見るための番兵。
    let secret = "sk-2444-secret";
    // serde_json は u64 を超える整数リテラルを f64 として保持する。
    // (arbitrary_precision 無効時) よって 2^64 は「usize に収まらない数」として
    // 400 になることを確認する。
    let over_usize: Value = serde_json::from_str("18446744073709551616").unwrap();
    let cases = [
        ("negative", json!(-1)),
        ("negative string", json!("-1")),
        ("string number", json!("32")),
        ("bool", json!(true)),
        ("float", json!(1.5)),
        ("2^64 (usize 超過)", over_usize),
        ("secret string", json!(secret)),
    ];

    for (label, value) in cases {
        let mut body = base_body();
        body["max_tokens"] = value;
        let (status, v) = post_json(&app, MESSAGES, &body).await;
        assert_error_envelope(status, &v);
        assert!(
            v.get("content").is_none(),
            "{label}: 400 なのに message 本文が返った: {v}"
        );
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            !msg.contains(secret),
            "{label}: 入力値がエラー文言へ反射された: {v}"
        );
        assert!(
            !msg.contains("18446744073709551616"),
            "{label}: 生の数値がエラー文言へ反射された: {v}"
        );
    }

    // count_tokens も同じ DTO を共有するので同じ 400 封筒になる。
    let mut body = base_body();
    body["max_tokens"] = json!(-1);
    let (status, v) = post_json(&app, COUNT_TOKENS, &body).await;
    assert_error_envelope(status, &v);

    // 400 の後に通常リクエストが通る (壊れた要求がスロットを残さない)。
    let mut ok = base_body();
    ok["max_tokens"] = json!(1);
    let ns = nonstream(&app, &ok).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(ns["usage"]["output_tokens"], 1, "ns = {ns}");
}

// ---------------------------------------------------------------------------
// 巨大値の clamp
// ---------------------------------------------------------------------------

#[tokio::test]
async fn huge_max_tokens_is_clamped_to_max_clamp() {
    let app = test_app();
    let mut body = base_body();
    // usize に収まる最大値。resolve の段で 4096 に clamp される。
    body["max_tokens"] = json!(u64::MAX);

    let ns = nonstream(&app, &body).await;
    assert_eq!(ns["stop_reason"], "max_tokens", "ns = {ns}");
    assert_eq!(
        ns["usage"]["output_tokens"], MAX_TOKENS_CLAMP as u64,
        "巨大値が clamp されていない: ns = {ns}"
    );
    assert_eq!(
        resolve_max_tokens(Some(u64::MAX as usize), None),
        MAX_TOKENS_CLAMP,
        "clamp 定数が変わった"
    );

    // 非ストリームと同じ上限が SSE の message_delta にも出る。
    let frames = stream(&app, &body).await;
    let delta = delta_of(&frames);
    assert_eq!(
        delta["usage"]["output_tokens"], MAX_TOKENS_CLAMP as u64,
        "SSE の output_tokens が clamp されていない: {delta}"
    );
    assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
}
