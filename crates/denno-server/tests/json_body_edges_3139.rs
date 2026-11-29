//! task 3139: JSON POST 本文の境界入力 (不正 UTF-8 / BOM 前置 / 末尾ゴミ /
//! null ルート) を全 JSON 経路で固定する。
//!
//! 対象は denno-server の JSON 本文を受ける全ハンドラ:
//!
//! - Anthropic: `POST /v1/messages`, `POST /v1/messages/count_tokens`
//! - OpenAI:    `POST /v1/chat/completions`, `POST /v1/completions`
//! - Ollama:    `POST /api/chat`, `POST /api/generate`, `POST /api/show`
//!
//! 期待する外部契約:
//!
//! 1. 先頭の UTF-8 BOM (EF BB BF) は JSON として受理しない (400)。
//!    `serde_json::from_slice` は BOM を空白として扱わないため、どの経路も
//!    「expected value」の本文デコードエラーになる。
//! 2. 文字列 / キー中の生の不正 UTF-8 バイト列は 400。
//! 3. 妥当な JSON の後ろに空白以外のバイト列 (garbage / 追加 `}` / NUL /
//!    2 つ目の JSON / BOM) を置くと 400 (`trailing characters`)。
//!    末尾の ASCII 空白 (space / tab / CR / LF) だけは受理される (対照)。
//! 4. ルートが `null` の本文は 400 (`invalid type: null`)。
//! 5. 空ボディは `/api/show` だけが「モデル未指定」の 400 として明示的に
//!    扱い、それ以外は本文デコードの 400。
//!
//! 生成は denno-engine の決定的ダミーモデルだけを使う (GPU / ネットワーク不要)。
//! 各 400 応答はプロトコルごとの封筒形・`application/json`・内部情報の
//! 非漏洩・入力バイトの非反射も検証する。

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
// プロトコルと経路
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

/// JSON 本文を受ける全エンドポイント。
#[derive(Clone, Copy, Debug)]
struct Endpoint {
    uri: &'static str,
    proto: Proto,
    /// 最小の妥当な本文 (ASCII のみ)。
    valid: &'static str,
    /// 空ボディを「モデル未指定」として明示的に扱う経路か。
    empty_body_allowed: bool,
}

const ENDPOINTS: [Endpoint; 7] = [
    Endpoint {
        uri: "/v1/messages",
        proto: Proto::Anthropic,
        valid: r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"t0"}]}"#,
        empty_body_allowed: false,
    },
    Endpoint {
        uri: "/v1/messages/count_tokens",
        proto: Proto::Anthropic,
        valid: r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"t0"}]}"#,
        empty_body_allowed: false,
    },
    Endpoint {
        uri: "/v1/chat/completions",
        proto: Proto::OpenAi,
        valid: r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"t0"}]}"#,
        empty_body_allowed: false,
    },
    Endpoint {
        uri: "/v1/completions",
        proto: Proto::OpenAi,
        valid: r#"{"model":"denno-test","prompt":"t0","max_tokens":1,"temperature":0.0,"stream":false}"#,
        empty_body_allowed: false,
    },
    Endpoint {
        uri: "/api/chat",
        proto: Proto::Ollama,
        valid: r#"{"model":"denno-test","stream":false,"messages":[{"role":"user","content":"t0"}],"options":{"temperature":0.0,"num_predict":1}}"#,
        empty_body_allowed: false,
    },
    Endpoint {
        uri: "/api/generate",
        proto: Proto::Ollama,
        valid: r#"{"model":"denno-test","prompt":"t0","stream":false,"options":{"temperature":0.0,"num_predict":1}}"#,
        empty_body_allowed: false,
    },
    Endpoint {
        uri: "/api/show",
        proto: Proto::Ollama,
        valid: r#"{"model":"denno-test"}"#,
        empty_body_allowed: true,
    },
];

impl Proto {
    /// 400 応答からメッセージ文字列を取り出し、封筒の形も検証する。
    fn assert_body_error(self, reply: &Reply, label: &str) -> String {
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
                assert!(v["error"]["code"].is_null(), "{label}: code: {v}");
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
        for leak in ["panicked", "unwrap()", "stack overflow", "src/"] {
            assert!(!msg.contains(leak), "{label}: 内部情報が漏れている: {msg}");
        }
        // BOM は絶対に応答へ反射しない。
        assert!(!msg.contains('\u{feff}'), "{label}: BOM が反射している: {msg}");
        // 制御文字 (NUL 等) をそのまま返さない。
        assert!(
            !msg.chars().any(|c| c.is_control() && c != '\t'),
            "{label}: 制御文字が漏れている: {msg:?}"
        );
        msg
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

async fn post(app: &Router, uri: &str, body: Vec<u8>, label: &str) -> Reply {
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

fn assert_ok(reply: &Reply, label: &str) {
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

/// `valid` の `marker` を生バイト列 `raw` に置き換えた本文。
fn with_raw_bytes(endpoint: Endpoint, marker: &[u8], raw: &[u8]) -> Vec<u8> {
    let valid = endpoint.valid.as_bytes();
    let pos = valid
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap_or_else(|| panic!("{}: marker が見つからない", endpoint.uri));
    let mut out = Vec::with_capacity(valid.len() + raw.len());
    out.extend_from_slice(&valid[..pos]);
    out.extend_from_slice(raw);
    out.extend_from_slice(&valid[pos + marker.len()..]);
    out
}

// ---------------------------------------------------------------------------
// 1. UTF-8 BOM 前置
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bom_prefixed_body_is_rejected_on_every_json_endpoint() {
    let app = app();

    for endpoint in ENDPOINTS {
        let label = format!("{} bom+valid", endpoint.uri);
        let mut body = Vec::with_capacity(endpoint.valid.len() + 3);
        body.extend_from_slice(&[0xef, 0xbb, 0xbf]);
        body.extend_from_slice(endpoint.valid.as_bytes());
        let reply = post(&app, endpoint.uri, body, &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
        assert!(
            msg.contains("expected value"),
            "{label}: BOM を JSON 値として解釈しようとした: {msg}"
        );

        // BOM 単体も 400 (空白として無視されない)。
        let label = format!("{} bom-only", endpoint.uri);
        let reply = post(&app, endpoint.uri, vec![0xef, 0xbb, 0xbf], &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 生の不正 UTF-8 バイト列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_utf8_bytes_are_rejected_on_every_json_endpoint() {
    let app = app();

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("raw-0xff", vec![0xff, 0xfe]),
        ("raw-truncated-3byte", vec![0xe3, 0x81]),
        ("raw-overlong", vec![0xc0, 0xaf]),
        ("raw-encoded-surrogate", vec![0xed, 0xa0, 0x80]),
        ("raw-4byte-out-of-range", vec![0xf4, 0x90, 0x80, 0x80]),
    ];

    for endpoint in ENDPOINTS {
        // 文字列値の中の不正 UTF-8 (model は全経路に存在する)。
        for (name, raw) in &cases {
            let label = format!("{} {name}", endpoint.uri);
            let body = with_raw_bytes(endpoint, b"denno-test", raw);
            let reply = post(&app, endpoint.uri, body, &label).await;
            let msg = endpoint.proto.assert_body_error(&reply, &label);
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
        }

        // キー側の不正 UTF-8。
        let label = format!("{} raw-key", endpoint.uri);
        let mut body = endpoint.valid.as_bytes().to_vec();
        let close = body.pop().expect("妥当な本文は object");
        assert_eq!(close, b'}', "{label}: 本文が object でない");
        body.extend_from_slice(b",\"\xff\":1}");
        let reply = post(&app, endpoint.uri, body, &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 妥当な JSON の後ろの非空白バイト列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn trailing_non_whitespace_after_valid_json_is_rejected() {
    let app = app();

    for endpoint in ENDPOINTS {
        let valid = endpoint.valid.as_bytes();

        // 対照: 末尾の ASCII 空白だけは JSON 文法上許される。
        for ws in [&b" "[..], b"\t", b"\r\n", b"\n\n  "] {
            let label = format!(
                "{} trailing-ws {:?}",
                endpoint.uri,
                String::from_utf8_lossy(ws)
            );
            let mut body = valid.to_vec();
            body.extend_from_slice(ws);
            let reply = post(&app, endpoint.uri, body, &label).await;
            assert_ok(&reply, &label);
        }

        let mut garbage = valid.to_vec();
        garbage.extend_from_slice(b"garbage");

        let mut extra_brace = valid.to_vec();
        extra_brace.push(b'}');

        let mut nul = valid.to_vec();
        nul.push(0);

        let mut second_doc = valid.to_vec();
        second_doc.extend_from_slice(valid);

        let mut bom_suffix = valid.to_vec();
        bom_suffix.extend_from_slice(&[0xef, 0xbb, 0xbf]);

        let mut comma = valid.to_vec();
        comma.push(b',');

        let trailing: Vec<(&str, Vec<u8>)> = vec![
            ("trailing-garbage", garbage),
            ("trailing-extra-brace", extra_brace),
            ("trailing-nul", nul),
            ("trailing-second-document", second_doc),
            ("trailing-bom", bom_suffix),
            ("trailing-comma", comma),
        ];

        for (name, body) in trailing {
            let label = format!("{} {name}", endpoint.uri);
            let reply = post(&app, endpoint.uri, body, &label).await;
            let msg = endpoint.proto.assert_body_error(&reply, &label);
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
            assert!(
                msg.contains("trailing characters"),
                "{label}: 末尾ゴミの理由でない: {msg}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. null ルート / 空白のみ / 空ボディ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn null_root_is_rejected_on_every_json_endpoint() {
    let app = app();

    for endpoint in ENDPOINTS {
        let label = format!("{} null-root", endpoint.uri);
        let reply = post(&app, endpoint.uri, b"null".to_vec(), &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
        assert!(
            msg.contains("invalid type: null"),
            "{label}: null の型エラーの形でない: {msg}"
        );

        // 空白のみは EOF (値が無い) の 400。
        let label = format!("{} whitespace-only", endpoint.uri);
        let reply = post(&app, endpoint.uri, b"  \r\n\t ".to_vec(), &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
        assert!(
            msg.contains("EOF"),
            "{label}: 空白のみが EOF になっていない: {msg}"
        );
    }
}

#[tokio::test]
async fn empty_body_policy_is_explicit_per_endpoint() {
    let app = app();

    for endpoint in ENDPOINTS {
        let label = format!("{} empty-body", endpoint.uri);
        let reply = post(&app, endpoint.uri, Vec::new(), &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        if endpoint.empty_body_allowed {
            // `/api/show` は空ボディを既定の ShowRequest として扱い、
            // 「model: required」で 400 にする (本文デコードエラーではない)。
            assert_eq!(
                msg, "model: required",
                "{label}: 空ボディの明示的なエラーでない: {msg}"
            );
        } else {
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
            assert!(
                msg.contains("EOF"),
                "{label}: 空ボディが EOF になっていない: {msg}"
            );
        }
    }
}
