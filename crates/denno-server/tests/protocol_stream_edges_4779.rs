//! task 4779: denno-server の OpenAI / Anthropic / Ollama リクエスト解析と
//! SSE / NDJSON ストリーム境界の CPU 監査。
//!
//! 対象 (すべて in-process `tower::oneshot` + 決定的ダミーモデル):
//! - `/v1/chat/completions`, `/v1/completions` (OpenAI)
//! - `/v1/messages` (Anthropic)
//! - `/api/chat`, `/api/generate` (Ollama)
//!
//! 固定する外部契約 (現実装):
//! 1. 壊れた JSON / 空ボディ / 重複キー / 後続ゴミ / 深いネストは 400 で、
//!    経路ごとのネイティブ JSON 封筒を返す (500 / panic / ハングなし)。
//!    `Content-Type` は検査されない (妥当な JSON は `text/plain` でも 200)。
//! 2. 極値: OpenAI の `max_tokens` 0 は空本文 + `length`、負値 / u64 域は
//!    400。Anthropic の `max_tokens` 0 は空本文、u64::MAX は clamp され 200。
//!    Ollama の `num_predict <= 0` は未指定扱い。`temperature` の範囲は
//!    経路ごとの既存契約 (OpenAI は 400、Ollama は有限値のみ、Anthropic は
//!    範囲を見ない)。JSON で表現不能な NaN / 1e400 は 400。
//! 3. `stop` / `messages` / `content` / `tools` / `tool_choice` の境界は
//!    既存の param 付き 400 と経路差 (OpenAI は非文字列 stop を捨てる、
//!    Ollama は 400、Anthropic は serde 400) を保つ。
//! 4. OpenAI SSE は全 `data:` 行が単体 JSON、最終フレームは 1 回だけの
//!    `[DONE]`、その直前の chunk に非 null `finish_reason`。Anthropic SSE は
//!    `event:` 行と `data.type` が一致し `message_stop` で終わる。Ollama
//!    NDJSON は 1 行 1 JSON で `done: true` は最終行のみ。
//! 5. JSON 文字列内の引用符 / バックスラッシュ / 改行 / NUL / CJK / 絵文字は
//!    SSE フレームを壊さず、復元すると元の文字列と一致する。
//! 6. ストリーム途中で応答ボディを drop しても panic せず、スロット /
//!    キュー会計が解放され、後続リクエストが完了する。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_engine, dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const OA_CHAT: &str = "/v1/chat/completions";
const OA_CMPL: &str = "/v1/completions";
const ANTHROPIC: &str = "/v1/messages";
const OLLAMA_CHAT: &str = "/api/chat";
const OLLAMA_GEN: &str = "/api/generate";

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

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

fn dummy_app() -> Router {
    app_from_engine(dummy_engine(MODEL, None).unwrap())
}

struct Resp {
    status: StatusCode,
    ctype: String,
    bytes: Vec<u8>,
}

impl Resp {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes).expect("応答が妥当な UTF-8 でない")
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.bytes)
            .unwrap_or_else(|e| panic!("応答が JSON でない ({e}): {:?}", self.text()))
    }
}

async fn send(app: &Router, uri: &str, body: &str, ctype: Option<&str>) -> Resp {
    let mut builder = Request::builder().method("POST").uri(uri);
    if let Some(ct) = ctype {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let ctype = resp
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
    Resp {
        status,
        ctype,
        bytes,
    }
}

async fn post(app: &Router, uri: &str, body: &Value) -> Resp {
    send(app, uri, &body.to_string(), Some("application/json")).await
}

async fn post_raw(app: &Router, uri: &str, body: &str) -> Resp {
    send(app, uri, body, Some("application/json")).await
}

/// 5 経路の最小の妥当な本文 (`stream: false`)。要素は (uri, 本文)。
fn valid_bodies() -> Vec<(&'static str, Value)> {
    vec![
        (
            OA_CHAT,
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false,
            }),
        ),
        (
            OA_CMPL,
            json!({
                "model": MODEL,
                "prompt": "t0",
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false,
            }),
        ),
        (
            ANTHROPIC,
            json!({
                "model": MODEL,
                "max_tokens": 4,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "t0"}],
                "stream": false,
            }),
        ),
        (
            OLLAMA_CHAT,
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": 4},
                "stream": false,
            }),
        ),
        (
            OLLAMA_GEN,
            json!({
                "model": MODEL,
                "prompt": "t0",
                "options": {"temperature": 0.0, "num_predict": 4},
                "stream": false,
            }),
        ),
    ]
}

/// 経路ごとのネイティブ 4xx 封筒を検証する。
fn assert_error_envelope(uri: &str, resp: &Resp) {
    assert!(
        resp.status.is_client_error(),
        "{uri}: 4xx を期待したが {}: {}",
        resp.status,
        resp.text()
    );
    assert!(
        resp.ctype.starts_with("application/json"),
        "{uri}: content-type が JSON でない: {}",
        resp.ctype
    );
    let v = resp.json();
    match uri {
        OA_CHAT | OA_CMPL => {
            assert_eq!(v["error"]["type"], "invalid_request_error", "{uri}: {v}");
            assert!(
                v["error"]["message"].is_string(),
                "{uri}: error.message が無い: {v}"
            );
        }
        ANTHROPIC => {
            assert_eq!(v["type"], "error", "{uri}: {v}");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{uri}: {v}");
            assert!(
                v["error"]["message"].is_string(),
                "{uri}: error.message が無い: {v}"
            );
        }
        OLLAMA_CHAT | OLLAMA_GEN => {
            assert!(v["error"].is_string(), "{uri}: error が文字列でない: {v}");
        }
        other => panic!("unknown uri: {other}"),
    }
}

fn assert_param(v: &Value, param: &str, what: &str) {
    assert_eq!(v["error"]["param"], param, "{what}: {v}");
}

// ---------------------------------------------------------------------------
// 1. パース / トランスポート境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_bodies_are_native_400_without_5xx() {
    let cases: &[(&str, String)] = &[
        ("truncated", "{\"model\":".to_string()),
        ("not json", "not json".to_string()),
        (
            "duplicate key",
            "{\"model\":\"denno-test\",\"model\":\"denno-test\"}".to_string(),
        ),
        (
            "trailing garbage",
            "{\"model\":\"denno-test\"} trailing".to_string(),
        ),
        ("null body", "null".to_string()),
        ("array body", "[]".to_string()),
    ];
    for (uri, _) in valid_bodies() {
        for (label, body) in cases {
            let r = post_raw(&dummy_app(), uri, body).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{uri} / {label}: status {} body={}",
                r.status,
                r.text()
            );
            assert_error_envelope(uri, &r);
            // エラー本文にホストのパスや資格情報の形が漏れない。
            for leak in ["/home/", "crates/denno-server", "/work/"] {
                assert!(
                    !r.text().contains(leak),
                    "{uri} / {label}: エラーにパスが漏れた: {}",
                    r.text()
                );
            }
        }
    }
}

#[tokio::test]
async fn error_envelopes_redact_credential_shaped_values() {
    // 未知 role の値をそのまま反射しない (canary)。
    let mut b = valid_bodies()[0].1.clone();
    b["messages"] = json!([{"role": "sk-canary-0123456789", "content": "x"}]);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert!(
        !r.text().contains("sk-canary-0123456789"),
        "資格情報が反射された: {}",
        r.text()
    );
    assert!(r.text().contains("<redacted>"), "{}", r.text());
}

#[tokio::test]
async fn empty_and_whitespace_bodies_are_400() {
    for (uri, _) in valid_bodies() {
        for body in ["", "   ", "\n\t "] {
            let r = post_raw(&dummy_app(), uri, body).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{uri}: body={body:?} -> {}",
                r.text()
            );
            assert_error_envelope(uri, &r);
        }
    }
}

#[tokio::test]
async fn content_type_is_not_checked_but_body_is() {
    for (uri, body) in valid_bodies() {
        // 妥当な JSON なら Content-Type が text/plain / 未指定でも受理。
        for ctype in [Some("text/plain"), None] {
            let r = send(&dummy_app(), uri, &body.to_string(), ctype).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{uri}: content-type={ctype:?} -> {}",
                r.text()
            );
        }
        // 壊れた JSON は Content-Type が正しくても 400。
        let r = send(&dummy_app(), uri, "{\"model\":", Some("application/json")).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.text());
        assert_error_envelope(uri, &r);
    }
}

#[tokio::test]
async fn deeply_nested_unknown_field_is_skipped_but_typed_field_is_400() {
    let nested = |depth: usize| -> String {
        let mut s = String::new();
        for _ in 0..depth {
            s.push('[');
        }
        s.push('0');
        for _ in 0..depth {
            s.push(']');
        }
        s
    };

    for (uri, mut body) in valid_bodies() {
        // 未知フィールドの深いネストは反復スキップで受理される。
        let text = body.to_string();
        let injected = format!(
            "{},\"unknown_nested\":{}",
            text.trim_end_matches('}'),
            nested(300)
        );
        let r = post_raw(&dummy_app(), uri, &format!("{injected}}}")).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "{uri}: 未知フィールドの深いネストが 400 になった: {}",
            r.text()
        );

        // 型付き Value フィールドの深いネストは serde の再帰上限で 400。
        // 対象キーを取り除いてから差し替える (重複キー 400 と混同しない)。
        let (key, injected_field) = match uri {
            OA_CHAT => (
                "messages",
                format!("[{{\"role\":\"user\",\"content\":{}}}]", nested(300)),
            ),
            OA_CMPL => ("prompt", nested(300)),
            ANTHROPIC => (
                "messages",
                format!("[{{\"role\":\"user\",\"content\":{}}}]", nested(300)),
            ),
            OLLAMA_CHAT => (
                "messages",
                format!("[{{\"role\":\"user\",\"content\":{}}}]", nested(300)),
            ),
            OLLAMA_GEN => ("prompt", nested(300)),
            other => panic!("unknown uri: {other}"),
        };
        body.as_object_mut().unwrap().remove(key);
        let text = body.to_string();
        let injected = format!("{},\"{key}\":{injected_field}", text.trim_end_matches('}'));
        let r = post_raw(&dummy_app(), uri, &format!("{injected}}}")).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.text());
        assert_error_envelope(uri, &r);
    }
}

// ---------------------------------------------------------------------------
// 2. 極値フィールド
// ---------------------------------------------------------------------------

#[tokio::test]
async fn max_tokens_extremes_follow_each_protocol() {
    // OpenAI chat: 0 = 空本文 + length、負値 / i64 範囲外は 400。
    let mut b = valid_bodies()[0].1.clone();
    b["max_tokens"] = json!(0);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let v = r.json();
    assert_eq!(v["choices"][0]["message"]["content"], "", "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
    assert_eq!(v["usage"]["completion_tokens"], 0, "{v}");

    for bad in [json!(-1), json!(u64::MAX)] {
        let mut b = valid_bodies()[0].1.clone();
        b["max_tokens"] = bad.clone();
        let r = post(&dummy_app(), OA_CHAT, &b).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "max_tokens={bad}: {}",
            r.text()
        );
        assert_param(&r.json(), "max_tokens", "chat max_tokens");
    }
    // i64::MAX は受理され 4096 へ clamp される (EOS で通常停止)。
    let mut b = valid_bodies()[0].1.clone();
    b["max_tokens"] = json!(i64::MAX);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "i64::MAX: {}", r.text());

    // Anthropic: 0 = 空本文、u64::MAX は clamp され 200、負値は 400。
    let mut b = valid_bodies()[2].1.clone();
    b["max_tokens"] = json!(0);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let v = r.json();
    assert_eq!(v["content"][0]["text"], "", "{v}");
    assert_eq!(v["stop_reason"], "max_tokens", "{v}");
    assert_eq!(v["usage"]["output_tokens"], 0, "{v}");

    let mut b = valid_bodies()[2].1.clone();
    b["max_tokens"] = json!(u64::MAX);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::OK, "u64::MAX: {}", r.text());
    assert_eq!(r.json()["type"], "message");

    let mut b = valid_bodies()[2].1.clone();
    b["max_tokens"] = json!(-1);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);

    // Ollama: num_predict 0 / -1 は未指定扱い (既定で生成)、u64 域は 400。
    for n in [json!(0), json!(-1)] {
        let mut b = valid_bodies()[3].1.clone();
        b["options"]["num_predict"] = n.clone();
        let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
        assert_eq!(r.status, StatusCode::OK, "num_predict={n}: {}", r.text());
        let v = r.json();
        assert!(
            v["message"]["content"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "num_predict={n}: 本文が空: {v}"
        );
    }
    let mut b = valid_bodies()[3].1.clone();
    b["options"]["num_predict"] = json!(u64::MAX);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(OLLAMA_CHAT, &r);
}

#[tokio::test]
async fn temperature_extremes_follow_each_protocol() {
    // OpenAI: 負値・f32 inf は 400。
    for bad in [json!(-1.0), json!(1e40)] {
        let mut b = valid_bodies()[0].1.clone();
        b["temperature"] = bad.clone();
        let r = post(&dummy_app(), OA_CHAT, &b).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "openai temperature={bad}: {}",
            r.text()
        );
        assert_error_envelope(OA_CHAT, &r);
    }
    // JSON の f64 範囲外リテラル (1e400) もパース段階で 400。
    let b = valid_bodies()[0]
        .1
        .to_string()
        .replace("\"temperature\":0.0", "\"temperature\":1e400");
    let r = post_raw(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "1e400: {}", r.text());
    assert_error_envelope(OA_CHAT, &r);
    // OpenAI の上限 2.0 超も 400。
    let mut b = valid_bodies()[0].1.clone();
    b["temperature"] = json!(2.5);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_param(&r.json(), "temperature", "openai 2.5");

    // Ollama: -1 は greedy として受理、inf は 400。
    let mut b = valid_bodies()[3].1.clone();
    b["options"]["temperature"] = json!(-1.0);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    let mut b = valid_bodies()[3].1.clone();
    b["options"]["temperature"] = json!(1e40);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(OLLAMA_CHAT, &r);

    // Anthropic は範囲を見ない既存契約 (-1 / inf とも 200)。JSON 範囲外のみ 400。
    for v in [json!(-1.0), json!(1e40)] {
        let mut b = valid_bodies()[2].1.clone();
        b["temperature"] = v.clone();
        let r = post(&dummy_app(), ANTHROPIC, &b).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "anthropic temperature={v}: {}",
            r.text()
        );
    }
    let b = valid_bodies()[2]
        .1
        .to_string()
        .replace("\"temperature\":0.0", "\"temperature\":1e400");
    let r = post_raw(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);
}

#[tokio::test]
async fn stop_sequence_edges_follow_each_protocol() {
    let huge: Vec<String> = (0..5000).map(|i| format!("s{i}")).collect();

    // OpenAI: 上限超過は param=stop の 400、空文字は無視、非文字列は捨てる。
    let mut b = valid_bodies()[0].1.clone();
    b["stop"] = json!(huge);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_param(&r.json(), "stop", "openai huge stop");

    let mut b = valid_bodies()[0].1.clone();
    b["stop"] = json!(["", "", 5, null, true]);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    // Anthropic: stop_sequences は文字列配列のみ。上限超過 / 型違いは 400。
    let mut b = valid_bodies()[2].1.clone();
    b["stop_sequences"] = json!(huge);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);
    let mut b = valid_bodies()[2].1.clone();
    b["stop_sequences"] = json!(["t7", 5]);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());

    // Ollama: 上限超過 / 非文字列要素は 400、空文字だけなら 200。
    let mut b = valid_bodies()[3].1.clone();
    b["options"]["stop"] = json!(huge);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(OLLAMA_CHAT, &r);
    let mut b = valid_bodies()[3].1.clone();
    b["options"]["stop"] = json!(["t7", 5]);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    let mut b = valid_bodies()[3].1.clone();
    b["options"]["stop"] = json!(["", ""]);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
}

#[tokio::test]
async fn messages_and_content_edges_follow_each_protocol() {
    // messages = [] は全 chat 経路で 400。
    for uri in [OA_CHAT, ANTHROPIC, OLLAMA_CHAT] {
        let mut b = valid_bodies()
            .into_iter()
            .find(|(u, _)| *u == uri)
            .unwrap()
            .1;
        b["messages"] = json!([]);
        let r = post(&dummy_app(), uri, &b).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.text());
        assert_error_envelope(uri, &r);
    }

    // 未知 role は 400 (OpenAI は param 付き)。
    let mut b = valid_bodies()[0].1.clone();
    b["messages"] = json!([{"role": "robot", "content": "x"}]);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_param(&r.json(), "messages[0].role", "openai unknown role");
    for uri in [ANTHROPIC, OLLAMA_CHAT] {
        let mut b = valid_bodies()
            .into_iter()
            .find(|(u, _)| *u == uri)
            .unwrap()
            .1;
        b["messages"] = json!([{"role": "robot", "content": "x"}]);
        let r = post(&dummy_app(), uri, &b).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.text());
        assert_error_envelope(uri, &r);
    }

    // role 欠落は serde 400。
    for uri in [OA_CHAT, ANTHROPIC, OLLAMA_CHAT] {
        let mut b = valid_bodies()
            .into_iter()
            .find(|(u, _)| *u == uri)
            .unwrap()
            .1;
        b["messages"] = json!([{"content": "x"}]);
        let r = post(&dummy_app(), uri, &b).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.text());
        assert_error_envelope(uri, &r);
    }

    // null content: OpenAI / Ollama は受理、Anthropic は 400 (既存契約)。
    for uri in [OA_CHAT, OLLAMA_CHAT] {
        let mut b = valid_bodies()
            .into_iter()
            .find(|(u, _)| *u == uri)
            .unwrap()
            .1;
        b["messages"] = json!([{"role": "user", "content": null}]);
        let r = post(&dummy_app(), uri, &b).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.text());
    }
    let mut b = valid_bodies()[2].1.clone();
    b["messages"] = json!([{"role": "user", "content": null}]);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);

    // content 欠落: OpenAI / Ollama は空文字として受理、Anthropic は 400。
    for uri in [OA_CHAT, OLLAMA_CHAT] {
        let mut b = valid_bodies()
            .into_iter()
            .find(|(u, _)| *u == uri)
            .unwrap()
            .1;
        b["messages"] = json!([{"role": "user"}]);
        let r = post(&dummy_app(), uri, &b).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.text());
    }
    let mut b = valid_bodies()[2].1.clone();
    b["messages"] = json!([{"role": "user"}]);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
}

#[tokio::test]
async fn tool_definition_and_choice_edges() {
    // OpenAI: 空 tools 配列は 200。不正な parameters / 未知 type / 非 object は 400。
    let mut b = valid_bodies()[0].1.clone();
    b["tools"] = json!([]);
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());

    let cases: &[(Value, &str)] = &[
        (
            json!([{"type": "function", "function": {"name": "f", "parameters": "nope"}}]),
            "tools[0].function.parameters",
        ),
        (
            json!([{"type": "weird", "function": {"name": "f"}}]),
            "tools[0].type",
        ),
        (json!([42]), "tools[0]"),
        (
            json!([{"type": "function", "function": {"name": "   "}}]),
            "tools[0].function.name",
        ),
    ];
    for (tools, param) in cases {
        let mut b = valid_bodies()[0].1.clone();
        b["tools"] = tools.clone();
        let r = post(&dummy_app(), OA_CHAT, &b).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "tools={tools}: {}",
            r.text()
        );
        assert_param(&r.json(), param, "openai tools");
    }

    // tool_choice: tools 無し / 未定義名 / 不正形は 400。
    let mut b = valid_bodies()[0].1.clone();
    b["tool_choice"] = json!("auto");
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_param(&r.json(), "tool_choice", "openai choice without tools");

    let mut b = valid_bodies()[0].1.clone();
    b["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
    b["tool_choice"] = json!({"type": "function", "function": {"name": "missing"}});
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_param(&r.json(), "tool_choice", "openai undefined choice");

    let mut b = valid_bodies()[0].1.clone();
    b["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
    b["tool_choice"] = json!({"type": "function"});
    let r = post(&dummy_app(), OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_param(&r.json(), "tool_choice", "openai malformed choice");

    // Anthropic: input_schema 欠落 / 重複名 / 未知 tool_choice type は 400。
    let mut b = valid_bodies()[2].1.clone();
    b["tools"] = json!([{"name": "f"}]);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);

    let mut b = valid_bodies()[2].1.clone();
    b["tools"] = json!([
        {"name": "f", "input_schema": {"type": "object"}},
        {"name": "f", "input_schema": {"type": "object"}}
    ]);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);

    let mut b = valid_bodies()[2].1.clone();
    b["tools"] = json!([{"name": "f", "input_schema": {"type": "object"}}]);
    b["tool_choice"] = json!({"type": "bogus"});
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
    assert_error_envelope(ANTHROPIC, &r);

    // Ollama: 形の不正な tools 要素は読み飛ばされ 200。
    let mut b = valid_bodies()[3].1.clone();
    b["tools"] = json!([
        {"function": {"name": ""}},
        {"function": {"name": "f", "parameters": "nope"}},
        42,
        "nope"
    ]);
    let r = post(&dummy_app(), OLLAMA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
}

// ---------------------------------------------------------------------------
// 3. SSE / NDJSON フレーミング
// ---------------------------------------------------------------------------

/// OpenAI SSE を `data:` ペイロード列にする。コメント行は無視。
fn openai_frames(resp: &Resp, what: &str) -> Vec<String> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE に CR がある");
    assert!(
        text.ends_with("\n\n"),
        "{what}: SSE が空行で終わっていない: {text:?}"
    );
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(lines.len(), 1, "{what}: data フレームが複数行: {frame:?}");
        let data = lines[0]
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("{what}: data: で始まらない: {frame:?}"));
        out.push(data.to_string());
    }
    out
}

fn openai_json_chunks(resp: &Resp, what: &str) -> (Vec<Value>, Vec<String>) {
    let frames = openai_frames(resp, what);
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{what}: 最終フレームが [DONE] でない: {frames:?}"
    );
    assert_eq!(
        frames.iter().filter(|f| *f == "[DONE]").count(),
        1,
        "{what}: [DONE] がちょうど 1 回でない: {frames:?}"
    );
    let mut chunks = Vec::new();
    for f in &frames[..frames.len() - 1] {
        chunks.push(
            serde_json::from_str(f)
                .unwrap_or_else(|e| panic!("{what}: data が JSON でない ({e}): {f:?}")),
        );
    }
    (chunks, frames)
}

fn anthropic_frames(resp: &Resp, what: &str) -> Vec<(String, Value)> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: SSE に CR がある");
    assert!(text.ends_with("\n\n"), "{what}: SSE が空行で終わっていない");
    let mut out = Vec::new();
    for frame in text.split("\n\n") {
        if frame.is_empty() || frame.starts_with(':') {
            continue;
        }
        let lines: Vec<&str> = frame.split('\n').collect();
        assert_eq!(
            lines.len(),
            2,
            "{what}: event+data の 2 行でない: {frame:?}"
        );
        let ty = lines[0]
            .strip_prefix("event: ")
            .unwrap_or_else(|| panic!("{what}: event 行でない: {frame:?}"));
        let data: Value = serde_json::from_str(
            lines[1]
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("{what}: data 行でない: {frame:?}")),
        )
        .unwrap_or_else(|e| panic!("{what}: data が JSON でない ({e}): {frame:?}"));
        assert_eq!(data["type"], ty, "{what}: event と data.type が不一致");
        out.push((ty.to_string(), data));
    }
    out
}

fn ndjson_lines(resp: &Resp, what: &str) -> Vec<Value> {
    let text = resp.text();
    assert!(!text.contains('\r'), "{what}: NDJSON に CR がある");
    assert!(text.ends_with('\n'), "{what}: 改行で終わっていない");
    assert!(!text.ends_with("\n\n"), "{what}: 末尾に空行がある");
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            assert!(!line.is_empty(), "{what}: 空行 (index {i})");
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("{what}: 行 {i} が JSON でない ({e}): {line:?}"))
        })
        .collect()
}

#[tokio::test]
async fn openai_chat_sse_framing_matches_non_stream() {
    let mut b = valid_bodies()[0].1.clone();
    b["stream"] = json!(true);
    b["max_tokens"] = json!(16);
    let app = dummy_app();
    let r = post(&app, OA_CHAT, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type: {}",
        r.ctype
    );

    let (chunks, _) = openai_json_chunks(&r, OA_CHAT);
    assert!(!chunks.is_empty(), "chunk が空");
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk", "{c}");
        assert_eq!(c["model"], MODEL, "{c}");
        assert!(c["id"].is_string(), "{c}");
    }
    let finish = chunks
        .iter()
        .find_map(|c| c["choices"][0]["finish_reason"].as_str())
        .expect("finish_reason が無い");
    assert!(finish == "stop" || finish == "length", "{finish}");

    let streamed: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();

    let mut nb = b.clone();
    nb["stream"] = json!(false);
    let nr = post(&dummy_app(), OA_CHAT, &nb).await;
    assert_eq!(nr.status, StatusCode::OK, "{}", nr.text());
    let nv = nr.json();
    assert_eq!(
        streamed,
        nv["choices"][0]["message"]["content"].as_str().unwrap(),
        "stream と非 stream の本文が一致しない"
    );
}

#[tokio::test]
async fn openai_completions_sse_framing_and_echo_escaping() {
    // 引用符 / バックスラッシュ / 改行 / NUL / CJK / 絵文字を含むプロンプト。
    let prompt = "q\"b\\s\nn\u{0}z 日本語😀 t0";
    let mut b = valid_bodies()[1].1.clone();
    b["prompt"] = json!(prompt);
    b["echo"] = json!(true);
    b["stream"] = json!(true);
    b["max_tokens"] = json!(8);

    let r = post(&dummy_app(), OA_CMPL, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    // 生の NUL / CR が SSE 本文へ漏れていない。
    assert!(!r.bytes.contains(&0), "SSE に生の NUL バイトが漏れた");
    assert!(!r.text().contains('\r'), "SSE に CR が漏れた");

    let (chunks, frames) = openai_json_chunks(&r, OA_CMPL);
    assert!(frames.len() >= 2, "frames={frames:?}");
    for c in &chunks {
        assert_eq!(c["object"], "text_completion", "{c}");
    }
    let echoed = chunks[0]["choices"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("echo chunk が無い: {chunks:?}"));
    assert_eq!(echoed, prompt, "echo chunk の復元が一致しない");
    // 最終 chunk は空 text + 非 null finish_reason。
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["text"], "", "{last}");
    assert!(last["choices"][0]["finish_reason"].is_string(), "{last}");

    // 非ストリーム echo も同じ文字列を返す。
    let mut nb = b.clone();
    nb["stream"] = json!(false);
    let nr = post(&dummy_app(), OA_CMPL, &nb).await;
    assert_eq!(nr.status, StatusCode::OK, "{}", nr.text());
    let nv = nr.json();
    let text = nv["choices"][0]["text"].as_str().unwrap();
    assert!(
        text.starts_with(prompt),
        "非 stream echo が一致しない: {text:?}"
    );
}

#[tokio::test]
async fn anthropic_sse_event_sequence_is_well_formed() {
    let mut b = valid_bodies()[2].1.clone();
    b["stream"] = json!(true);
    b["max_tokens"] = json!(16);
    let r = post(&dummy_app(), ANTHROPIC, &b).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(
        r.ctype.starts_with("text/event-stream"),
        "content-type: {}",
        r.ctype
    );

    let frames = anthropic_frames(&r, ANTHROPIC);
    let names: Vec<&str> = frames.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(names.first().copied(), Some("message_start"), "{names:?}");
    assert_eq!(names.last().copied(), Some("message_stop"), "{names:?}");
    assert!(
        names.contains(&"content_block_start") && names.contains(&"content_block_stop"),
        "{names:?}"
    );
    assert!(
        names.iter().filter(|n| **n == "message_stop").count() == 1,
        "{names:?}"
    );
    // message_delta の stop_reason は非 null。
    let delta = frames
        .iter()
        .find(|(t, _)| t == "message_delta")
        .expect("message_delta が無い");
    assert!(
        delta.1["delta"]["stop_reason"].is_string(),
        "message_delta: {}",
        delta.1
    );
}

#[tokio::test]
async fn ollama_ndjson_chat_and_generate_are_well_formed() {
    for (uri, content_key) in [(OLLAMA_CHAT, "message"), (OLLAMA_GEN, "response")] {
        let mut b = valid_bodies()
            .into_iter()
            .find(|(u, _)| *u == uri)
            .unwrap()
            .1;
        b["stream"] = json!(true);
        b["options"]["num_predict"] = json!(8);
        let r = post(&dummy_app(), uri, &b).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.text());
        assert!(
            r.ctype.starts_with("application/x-ndjson"),
            "{uri}: content-type: {}",
            r.ctype
        );
        let lines = ndjson_lines(&r, uri);
        assert!(lines.len() >= 2, "{uri}: lines={lines:?}");
        for (i, line) in lines.iter().enumerate() {
            let last = i == lines.len() - 1;
            assert_eq!(line["done"], last, "{uri}: line {i}: {line}");
            assert_eq!(line["model"], MODEL, "{uri}: {line}");
            if last {
                assert!(line["done_reason"].is_string(), "{uri}: {line}");
                for k in ["total_duration", "prompt_eval_count", "eval_count"] {
                    assert!(line[k].is_u64(), "{uri}: {k}: {line}");
                }
            } else {
                assert!(
                    line[content_key]["content"].is_string() || line[content_key].is_string(),
                    "{uri}: line {i}: {line}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. クライアント切断
// ---------------------------------------------------------------------------

/// EOS を出さず forward ごとに sleep するモデル。
struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

fn slow_state(delay_ms: u64) -> Arc<AppState> {
    let model = Box::new(SlowNoEosModel {
        delay: Duration::from_millis(delay_ms),
        ctx: 256,
    });
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

async fn wait_clean(state: &AppState, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let clean = state.scheduler.in_flight() == 0
            && state.scheduler.pending() == 0
            && state.engine.lock().unwrap().slot_busy_count() == 0
            && state.engine.lock().unwrap().slot_reserved_total() == 0;
        if clean {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{what}: 10 秒以内に idle へ戻らない"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn drop_mid_stream(uri: &str, body: &Value) -> Arc<AppState> {
    let state = slow_state(10);
    let app = denno_server::router(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{uri}: 開始できない");
    let mut stream_body = resp.into_body();
    let frame = tokio::time::timeout(Duration::from_secs(5), stream_body.frame())
        .await
        .unwrap_or_else(|_| panic!("{uri}: 最初のフレームが届かない"))
        .expect("応答ボディが空")
        .expect("応答ボディの読み取りに失敗");
    assert!(!frame.into_data().expect("data フレームでない").is_empty());
    drop(stream_body);

    wait_clean(&state, uri).await;
    assert!(
        state.scheduler.stats().aborted_disconnected >= 1,
        "{uri}: 切断が aborted_disconnected に数えられていない"
    );

    // 後続の非ストリームリクエストが完了する (ワーカーが詰まらない)。
    let mut follow = valid_bodies()
        .into_iter()
        .find(|(u, _)| *u == uri)
        .unwrap()
        .1;
    follow["stream"] = json!(false);
    follow["max_tokens"] = json!(4);
    if uri == OLLAMA_CHAT {
        follow["options"]["num_predict"] = json!(4);
    }
    let r = post(&app, uri, &follow).await;
    assert_eq!(r.status, StatusCode::OK, "{uri}: 後続が失敗: {}", r.text());
    wait_clean(&state, uri).await;
    state
}

#[tokio::test]
async fn client_drop_mid_stream_releases_slots_openai_and_ollama() {
    for (uri, mut b) in [
        (OA_CHAT, valid_bodies()[0].1.clone()),
        (OLLAMA_CHAT, valid_bodies()[3].1.clone()),
    ] {
        b["stream"] = json!(true);
        b["max_tokens"] = json!(256);
        if uri == OLLAMA_CHAT {
            b["options"]["num_predict"] = json!(256);
        }
        drop_mid_stream(uri, &b).await;
    }
}
