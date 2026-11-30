//! task 3211: OpenAI / Anthropic / Ollama の JSON 数値フィールドの
//! 極値・型違い (1e308 / -1e308 / 1e400 / u64::MAX+1 / 負整数 / 整数スロットへの
//! 小数) を監査し、外部契約 (200 / 400 とエラー封筒) を固定する。
//!
//! 前提 (実測で確認した現行挙動):
//!
//! 1. 整数スロット (`max_tokens` / `max_completion_tokens` / `top_k` /
//!    `num_predict` / `n` / `top_logprobs`) は Rust の型で受けるため、
//!    小数 (`1e308`, `1.5`, `1.0`) は serde が
//!    `invalid type: floating point ...` で 400、負値の usize は
//!    `invalid value: integer -1, expected usize` で 400、
//!    型上限 (`i64` / `usize`) を 1 超える値は
//!    `invalid value: integer ...` (i64) / `invalid type: floating point ...`
//!    (>u64 は serde が f64 として読む) で 400。桁あふれは起きない。
//! 2. 型上限ちょうど (`usize::MAX` / `i64::MAX` / `i64::MIN`) は受理され、
//!    `resolve_max_tokens` の clamp (4096) や「負値 = 未指定」の既存意味論に
//!    従って 200。パニック / ラップアラウンドは無い。
//! 3. 浮動小数スロット (`temperature` / `top_p`) の f64 溢れ `1e400` は
//!    serde が本文段階で `number out of range` として 400。
//! 4. f32 溢れ (`1e308` -> +inf / `-1e308` -> -inf) の扱いは経路で非対称:
//!    - OpenAI: `must be a finite number` で 400 (P966 の検証)
//!    - Ollama: `must be a finite number` で 400 (task 1626 の検証)
//!    - Anthropic: 検証せず 200 (範囲・有限性を素通しする仕様。task 2449 /
//!      docs/api.md の「範囲外も拒否せず」に一致)。ここでは**仕様どおり 200**
//!      を固定し、非対称そのものを回帰対象にする。
//!
//! 生成は denno-engine の決定的ダミーモデルだけを使う (GPU / ネットワーク不要)。
//! 400 応答はプロトコルごとの封筒形・`application/json`・内部情報の非漏洩を
//! 検証する。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const BODY_LIMIT: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// プロトコル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

impl Proto {
    /// 整数スロット (`max_tokens` / `num_predict`) を持つ主経路。
    fn uri(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    /// 400 応答の封筒を検証し、メッセージ文字列を返す。
    fn assert_error(self, reply: &Reply, label: &str) -> String {
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
        assert!(
            reply.content_type().starts_with("application/json"),
            "{label}: content-type: {}",
            reply.content_type()
        );
        let v = reply
            .json()
            .unwrap_or_else(|| panic!("{label}: エラー本文が JSON でない: {}", reply.text()));
        let msg = match self {
            Proto::Anthropic => {
                assert_eq!(v["type"], "error", "{label}: {v}");
                assert_eq!(
                    v["error"]["type"], "invalid_request_error",
                    "{label}: {v}"
                );
                let mut keys: Vec<&str> = v
                    .as_object()
                    .unwrap_or_else(|| panic!("{label}: {v}"))
                    .keys()
                    .map(String::as_str)
                    .collect();
                keys.sort_unstable();
                assert_eq!(keys, ["error", "type"], "{label}: 封筒のキー: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::OpenAi => {
                let err = v
                    .get("error")
                    .and_then(Value::as_object)
                    .unwrap_or_else(|| panic!("{label}: error が object でない: {v}"));
                let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
                keys.sort_unstable();
                assert_eq!(
                    keys,
                    ["code", "message", "param", "type"],
                    "{label}: error のキー: {v}"
                );
                assert_eq!(
                    v["error"]["type"], "invalid_request_error",
                    "{label}: {v}"
                );
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::Ollama => {
                let mut keys: Vec<&str> = v
                    .as_object()
                    .unwrap_or_else(|| panic!("{label}: {v}"))
                    .keys()
                    .map(String::as_str)
                    .collect();
                keys.sort_unstable();
                assert_eq!(keys, ["error"], "{label}: 封筒のキー: {v}");
                v["error"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: error が文字列でない: {v}"))
                    .to_string()
            }
        };
        assert!(!msg.is_empty(), "{label}: message が空");
        for leak in ["panicked", "unwrap()", "stack overflow", "src/", "overflowed"] {
            assert!(!msg.contains(leak), "{label}: 内部情報が漏れている: {msg}");
        }
        msg
    }

    /// 200 応答の最低限の検証。
    fn assert_ok(self, reply: &Reply, label: &str) {
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
        assert!(
            reply.content_type().starts_with("application/json"),
            "{label}: content-type: {}",
            reply.content_type()
        );
    }
}

// ---------------------------------------------------------------------------
// App / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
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
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    fn content_type(&self) -> &str {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }
}

async fn post(app: &Router, uri: &str, body: String, label: &str) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap_or_else(|e| panic!("{label}: リクエスト構築に失敗: {e}"));
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .unwrap_or_else(|e| panic!("{label}: ハンドラが応答しなかった: {e}"));
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

// ---------------------------------------------------------------------------
// 本文ビルダ (生の数値リテラルをそのまま埋め込む。Value 経由だと
// 1e400 / u64::MAX+1 を表現できないため)
// ---------------------------------------------------------------------------

/// Anthropic `/v1/messages` の本文。`fields` は `,"key":value` の並び。
/// `max_tokens` は呼び側が必ず含める (この経路では実質必須)。
fn anth(fields: &str) -> String {
    format!(
        r#"{{"model":"denno-test","messages":[{{"role":"user","content":"t0"}}]{fields}}}"#
    )
}

/// OpenAI `/v1/chat/completions` の本文。
fn oai(fields: &str) -> String {
    format!(
        r#"{{"model":"denno-test","messages":[{{"role":"user","content":"t0"}}]{fields}}}"#
    )
}

/// Ollama `/api/chat` の本文。`options` を `fields` に含める。
fn oll(fields: &str) -> String {
    format!(
        r#"{{"model":"denno-test","stream":false,"messages":[{{"role":"user","content":"t0"}}]{fields}}}"#
    )
}

// ---------------------------------------------------------------------------
// 1. 整数スロットへの小数 / 負値 / 型上限超え
// ---------------------------------------------------------------------------

#[tokio::test]
async fn integer_slots_reject_floats_and_out_of_range_values() {
    let app = app();

    // (proto, ラベル, 本文, 期待するメッセージ断片)
    let cases: Vec<(Proto, &str, String, &str)> = vec![
        // --- Anthropic: max_tokens / max_completion_tokens / top_k は usize ---
        (
            Proto::Anthropic,
            "max_tokens 1e308",
            anth(r#","max_tokens":1e308"#),
            "floating point",
        ),
        (
            Proto::Anthropic,
            "max_tokens 1.5",
            anth(r#","max_tokens":1.5"#),
            "floating point",
        ),
        (
            Proto::Anthropic,
            "max_tokens 1.0",
            anth(r#","max_tokens":1.0"#),
            "floating point",
        ),
        (
            Proto::Anthropic,
            "max_tokens -1",
            anth(r#","max_tokens":-1"#),
            "invalid value: integer `-1`",
        ),
        (
            Proto::Anthropic,
            "max_tokens u64::MAX+1",
            anth(r#","max_tokens":18446744073709551616"#),
            "expected usize",
        ),
        (
            Proto::Anthropic,
            "max_completion_tokens 1e308",
            anth(r#","max_completion_tokens":1e308"#),
            "floating point",
        ),
        (
            Proto::Anthropic,
            "top_k 1e308",
            anth(r#","max_tokens":1,"top_k":1e308"#),
            "floating point",
        ),
        (
            Proto::Anthropic,
            "top_k -1",
            anth(r#","max_tokens":1,"top_k":-1"#),
            "invalid value: integer `-1`",
        ),
        // --- OpenAI: max_tokens / max_completion_tokens / n は i64 ---
        // task 3296: max_tokens / max_completion_tokens は param を付けるため
        // deserializer で受ける。文言は serde の "floating point" ではなく
        // "invalid value: <値>, expected i64" になる。
        (
            Proto::OpenAi,
            "max_tokens 1e308",
            oai(r#","max_tokens":1e308"#),
            "expected i64",
        ),
        (
            Proto::OpenAi,
            "max_tokens 1.5",
            oai(r#","max_tokens":1.5"#),
            "expected i64",
        ),
        (
            Proto::OpenAi,
            "max_tokens -1 (負値は param 付き 400)",
            oai(r#","max_tokens":-1"#),
            "must be >= 0",
        ),
        (
            Proto::OpenAi,
            "max_tokens i64::MAX+1",
            oai(r#","max_tokens":9223372036854775808"#),
            "expected i64",
        ),
        (
            Proto::OpenAi,
            "max_completion_tokens 1e308",
            oai(r#","max_completion_tokens":1e308"#),
            "expected i64",
        ),
        (
            Proto::OpenAi,
            "n 1e308",
            oai(r#","max_tokens":1,"n":1e308"#),
            "floating point",
        ),
        // --- Ollama: num_predict は i64 ---
        (
            Proto::Ollama,
            "num_predict 1e308",
            oll(r#","options":{"num_predict":1e308}"#),
            "floating point",
        ),
        (
            Proto::Ollama,
            "num_predict 1.0",
            oll(r#","options":{"num_predict":1.0}"#),
            "floating point",
        ),
        (
            Proto::Ollama,
            "num_predict i64::MAX+1",
            oll(r#","options":{"num_predict":9223372036854775808}"#),
            "invalid value: integer",
        ),
        (
            Proto::Ollama,
            "num_predict i64::MIN-1",
            oll(r#","options":{"num_predict":-9223372036854775809}"#),
            "floating point",
        ),
    ];

    for (proto, label, body, want) in cases {
        let label = format!("{proto:?} {label}");
        let reply = post(&app, proto.uri(), body, &label).await;
        let msg = proto.assert_error(&reply, &label);
        assert!(
            msg.contains(want),
            "{label}: 期待した理由 `{want}` を含まない: {msg}"
        );
        // 本文デコード段の失敗は接頭辞が付く (意味検証の 400 とは別)。
        assert!(
            msg.starts_with("invalid request body") || msg.contains("must be >= 0"),
            "{label}: 想定外のメッセージ形: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 型上限ちょうど / 負値の「未指定」意味論は 200 (桁あふれしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn boundary_integers_are_clamped_not_overflowed() {
    let app = app();

    // Anthropic: usize::MAX は clamp (4096) されて 200。
    let label = "Anthropic max_tokens usize::MAX";
    let reply = post(
        &app,
        Proto::Anthropic.uri(),
        anth(r#","max_tokens":18446744073709551615"#),
        label,
    )
    .await;
    Proto::Anthropic.assert_ok(&reply, label);

    // OpenAI: i64::MAX は clamp されて 200。負値は check_max_tokens が 400 にする
    // ので、ここでは「上限ちょうど」だけを 200 として固定する。
    let label = "OpenAI max_tokens i64::MAX";
    let reply = post(
        &app,
        Proto::OpenAi.uri(),
        oai(r#","max_tokens":9223372036854775807"#),
        label,
    )
    .await;
    Proto::OpenAi.assert_ok(&reply, label);

    // OpenAI seed は i64 全域 (負値・i64::MAX) を受理する (P986: 型だけ厳格)。
    for (label, v) in [
        ("OpenAI seed -1", "-1"),
        ("OpenAI seed i64::MAX", "9223372036854775807"),
        ("OpenAI seed i64::MIN", "-9223372036854775808"),
    ] {
        let reply = post(
            &app,
            Proto::OpenAi.uri(),
            oai(&format!(r#","max_tokens":1,"seed":{v}"#)),
            label,
        )
        .await;
        Proto::OpenAi.assert_ok(&reply, label);
    }

    // Ollama num_predict の負値 (-1 / i64::MIN) は「未指定」として 200。
    for (label, v) in [
        ("Ollama num_predict -1", "-1"),
        ("Ollama num_predict i64::MIN", "-9223372036854775808"),
    ] {
        let reply = post(
            &app,
            Proto::Ollama.uri(),
            oll(&format!(r#","options":{{"num_predict":{v}}}"#)),
            label,
        )
        .await;
        Proto::Ollama.assert_ok(&reply, label);
    }
}

// ---------------------------------------------------------------------------
// 3. 浮動小数スロット: f64 溢れは全経路 400、f32 溢れは経路で非対称
// ---------------------------------------------------------------------------

#[tokio::test]
async fn float_slots_f64_overflow_is_400_everywhere() {
    let app = app();

    // 1e400 は f64 でも表現できず、serde が本文段階で弾く。
    let cases: Vec<(Proto, String)> = vec![
        (
            Proto::Anthropic,
            anth(r#","max_tokens":1,"temperature":1e400"#),
        ),
        (
            Proto::Anthropic,
            anth(r#","max_tokens":1,"top_p":1e400"#),
        ),
        (Proto::OpenAi, oai(r#","max_tokens":1,"temperature":1e400"#)),
        (Proto::OpenAi, oai(r#","max_tokens":1,"top_p":1e400"#)),
        (
            Proto::Ollama,
            oll(r#","options":{"temperature":1e400}"#),
        ),
        (Proto::Ollama, oll(r#","options":{"top_p":1e400}"#)),
    ];
    for (proto, body) in cases {
        let label = format!("{proto:?} 1e400");
        let reply = post(&app, proto.uri(), body, &label).await;
        let msg = proto.assert_error(&reply, &label);
        assert!(
            msg.contains("number out of range"),
            "{label}: f64 溢れの理由でない: {msg}"
        );
    }
}

#[tokio::test]
async fn f32_overflow_is_rejected_by_openai_and_ollama() {
    let app = app();

    // 1e308 / -1e308 は有限な f64 だが f32 へ落とすと ±inf。
    // OpenAI と Ollama は非有限を明示的に 400 にする。
    let cases: Vec<(Proto, String)> = vec![
        (Proto::OpenAi, oai(r#","max_tokens":1,"temperature":1e308"#)),
        (Proto::OpenAi, oai(r#","max_tokens":1,"temperature":-1e308"#)),
        (Proto::OpenAi, oai(r#","max_tokens":1,"top_p":1e308"#)),
        (Proto::OpenAi, oai(r#","max_tokens":1,"top_p":-1e308"#)),
        (Proto::Ollama, oll(r#","options":{"temperature":1e308}"#)),
        (Proto::Ollama, oll(r#","options":{"temperature":-1e308}"#)),
        (Proto::Ollama, oll(r#","options":{"top_p":1e308}"#)),
    ];
    for (proto, body) in cases {
        let label = format!("{proto:?} f32-overflow");
        let reply = post(&app, proto.uri(), body, &label).await;
        let msg = proto.assert_error(&reply, &label);
        assert!(
            msg.contains("must be a finite number"),
            "{label}: 非有限の検証でない: {msg}"
        );
    }
}

#[tokio::test]
async fn anthropic_passes_f32_overflow_through_by_design() {
    let app = app();

    // Anthropic 経路は temperature / top_p の範囲・有限性を検証しない仕様
    // (task 2449 / docs/api.md)。f32 溢れ (inf) でも 200 で素通しする。
    // この非対称を回帰対象として固定する (仕様変更するならこのテストを直す)。
    let cases: Vec<String> = vec![
        anth(r#","max_tokens":1,"temperature":1e308"#),
        anth(r#","max_tokens":1,"temperature":-1e308"#),
        anth(r#","max_tokens":1,"temperature":1e39"#),
        anth(r#","max_tokens":1,"top_p":1e308"#),
        anth(r#","max_tokens":1,"top_p":-1e308"#),
        anth(r#","max_tokens":1,"top_p":1e39"#),
    ];
    for (i, body) in cases.into_iter().enumerate() {
        let label = format!("Anthropic f32-overflow #{i}");
        let reply = post(&app, Proto::Anthropic.uri(), body, &label).await;
        Proto::Anthropic.assert_ok(&reply, &label);
    }
}

// ---------------------------------------------------------------------------
// 4. seed / top_logprobs の型 (整数専用 deserializer)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn seed_and_top_logprobs_reject_non_integers() {
    let app = app();

    for (label, field) in [
        ("seed 1e308", r#","max_tokens":1,"seed":1e308"#),
        ("seed 1.5", r#","max_tokens":1,"seed":1.5"#),
        (
            "seed i64::MAX+1",
            r#","max_tokens":1,"seed":9223372036854775808"#,
        ),
    ] {
        let reply = post(&app, Proto::OpenAi.uri(), oai(field), label).await;
        let msg = Proto::OpenAi.assert_error(&reply, label);
        assert!(
            msg.contains("seed must be an integer"),
            "{label}: seed の型エラーの形でない: {msg}"
        );
    }

    // top_logprobs は整数専用 deserializer (P966 系)。小数は 400。
    let label = "top_logprobs 1.5";
    let reply = post(
        &app,
        Proto::OpenAi.uri(),
        oai(r#","max_tokens":1,"logprobs":true,"top_logprobs":1.5"#),
        label,
    )
    .await;
    let msg = Proto::OpenAi.assert_error(&reply, label);
    assert!(
        msg.contains("top_logprobs must be an integer"),
        "{label}: top_logprobs の型エラーの形でない: {msg}"
    );
}
