//! task 4059: 主要 5 推論経路のリクエスト本文パース境界を固定する。
//!
//! 対象 (POST):
//!
//! - `/v1/messages` (Anthropic)
//! - `/v1/chat/completions` (OpenAI)
//! - `/v1/completions` (OpenAI 旧)
//! - `/api/chat` (Ollama)
//! - `/api/generate` (Ollama)
//!
//! 固定する外部契約 (実装は 5 経路とも `Bytes` 抽出 + `serde_json::from_slice`):
//!
//! 1. `Content-Type: application/json; charset=utf-8` と大文字変種
//!    (`APPLICATION/JSON; CHARSET=UTF-8`) はどちらも受理される
//!    (Content-Type は検査されない。`content_type_matrix_3316` と同じ契約)。
//! 2. 先頭の UTF-8 BOM (EF BB BF) は JSON 値として解釈されず 400
//!    (`json_body_edges_3139` が固定した既存契約を 5 経路で再確認する)。
//! 3. 妥当なサロゲートペア (`\uD83D\uDE00`) は受理され、孤立サロゲート
//!    (`\uD800`) は 400。どちらも 500 / panic にならない。
//! 4. 文字列中の生の不正 UTF-8 (FF FE) は 400。
//! 5. 妥当な JSON object の後ろの非空白バイト列は 400 (`trailing characters`)。
//! 6. 重複キーは 400 (`duplicate field`)。深いネスト (深さ 128 超) は
//!    型付き `Value` フィールドなら serde の再帰上限で 400
//!    (`recursion limit exceeded` / 型違い)。未知フィールドの深いネストは
//!    反復スキップで受理 (200) され、どちらも 500 / スタックオーバーフローに
//!    ならない (`json_adversarial_parse_2999` と同じ境界契約)。
//! 7. 空ボディ / 空白のみボディは 400 (`EOF`)。
//!
//! 生成は denno-engine の決定的ダミーモデルだけを使う (GPU / モデル不要)。
//! すべて in-process の tower `oneshot` で、実ソケットも開かない。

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

/// 通常ボディは十分通り、深いネストのケースも 413 にしない上限。
const BODY_LIMIT: usize = 256 * 1024;

const CT_UTF8: &str = "application/json; charset=utf-8";
const CT_UTF8_UPPER: &str = "APPLICATION/JSON; CHARSET=UTF-8";

// ---------------------------------------------------------------------------
// 経路と API スタイル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

#[derive(Clone, Copy, Debug)]
struct Endpoint {
    uri: &'static str,
    proto: Proto,
    /// 最小の妥当な本文 (ASCII のみ、`stream: false`)。
    valid: &'static str,
}

const ENDPOINTS: [Endpoint; 5] = [
    Endpoint {
        uri: "/v1/messages",
        proto: Proto::Anthropic,
        valid: r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"t0"}]}"#,
    },
    Endpoint {
        uri: "/v1/chat/completions",
        proto: Proto::OpenAi,
        valid: r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"stream":false,"messages":[{"role":"user","content":"t0"}]}"#,
    },
    Endpoint {
        uri: "/v1/completions",
        proto: Proto::OpenAi,
        valid: r#"{"model":"denno-test","prompt":"t0","max_tokens":1,"temperature":0.0,"stream":false}"#,
    },
    Endpoint {
        uri: "/api/chat",
        proto: Proto::Ollama,
        valid: r#"{"model":"denno-test","stream":false,"messages":[{"role":"user","content":"t0"}],"options":{"temperature":0.0,"num_predict":1}}"#,
    },
    Endpoint {
        uri: "/api/generate",
        proto: Proto::Ollama,
        valid: r#"{"model":"denno-test","prompt":"t0","stream":false,"options":{"temperature":0.0,"num_predict":1}}"#,
    },
];

impl Proto {
    /// 400 応答の封筒を検証し、メッセージ文字列を返す。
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
                assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::OpenAi => {
                assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
                v["error"]["message"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: message が文字列でない: {v}"))
                    .to_string()
            }
            Proto::Ollama => {
                let obj = v.as_object().unwrap_or_else(|| panic!("{label}: {v}"));
                assert_eq!(
                    obj.keys().map(String::as_str).collect::<Vec<_>>(),
                    ["error"],
                    "{label}: 封筒のキー: {v}"
                );
                v["error"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{label}: error が文字列でない: {v}"))
                    .to_string()
            }
        };
        assert!(!msg.is_empty(), "{label}: message が空");
        for leak in ["panicked", "stack overflow", "src/", "unwrap()"] {
            assert!(!msg.contains(leak), "{label}: 内部情報が漏れている: {msg}");
        }
        // BOM を応答へ反射しない。
        assert!(
            !msg.contains('\u{feff}'),
            "{label}: BOM が反射している: {msg}"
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

async fn post_with_ct(app: &Router, uri: &str, ct: &str, body: Vec<u8>, label: &str) -> Reply {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, ct)
        .body(Body::from(body))
        .unwrap_or_else(|e| panic!("{label}: リクエスト構築に失敗: {e}"));
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .unwrap_or_else(|e| panic!("{label}: ハンドラが応答しなかった: {e}"));
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

async fn post(app: &Router, uri: &str, body: Vec<u8>, label: &str) -> Reply {
    post_with_ct(app, uri, CT_UTF8, body, label).await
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
    assert!(
        reply.json().is_some(),
        "{label}: 成功応答が JSON でない: {}",
        reply.text()
    );
}

/// `valid` の `marker` を `raw` に置き換えた本文。
fn with_bytes(endpoint: Endpoint, marker: &[u8], raw: &[u8]) -> Vec<u8> {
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
// 1. charset 付き Content-Type (小文字 / 大文字)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn charset_utf8_content_types_are_accepted_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        for ct in [CT_UTF8, CT_UTF8_UPPER] {
            let label = format!("{} ct={ct}", endpoint.uri);
            let reply = post_with_ct(
                &app,
                endpoint.uri,
                ct,
                endpoint.valid.as_bytes().to_vec(),
                &label,
            )
            .await;
            assert_ok(&reply, &label);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. UTF-8 BOM 前置 (既存契約: 受理しない = 400)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bom_prefixed_body_is_clean_400_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        for ct in [CT_UTF8, CT_UTF8_UPPER] {
            let label = format!("{} bom ct={ct}", endpoint.uri);
            let mut body = Vec::with_capacity(endpoint.valid.len() + 3);
            body.extend_from_slice(&[0xef, 0xbb, 0xbf]);
            body.extend_from_slice(endpoint.valid.as_bytes());
            let reply = post_with_ct(&app, endpoint.uri, ct, body, &label).await;
            let msg = endpoint.proto.assert_body_error(&reply, &label);
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
            assert!(
                msg.contains("expected value"),
                "{label}: BOM を JSON 値として解釈しようとした: {msg}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. サロゲートペア / 孤立サロゲート
// ---------------------------------------------------------------------------

#[tokio::test]
async fn valid_surrogate_pair_is_accepted_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        let label = format!("{} surrogate-pair", endpoint.uri);
        // JSON のエスケープとして書く (生の 4 バイト UTF-8 ではない)。
        let body = with_bytes(endpoint, b"t0", br"\uD83D\uDE00");
        let reply = post(&app, endpoint.uri, body, &label).await;
        assert_ok(&reply, &label);
    }
}

#[tokio::test]
async fn lone_surrogate_is_clean_400_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        for escape in [&br"\uD800"[..], br"\uDC00"] {
            let label = format!(
                "{} lone-surrogate {}",
                endpoint.uri,
                String::from_utf8_lossy(escape)
            );
            let body = with_bytes(endpoint, b"t0", escape);
            let reply = post(&app, endpoint.uri, body, &label).await;
            let msg = endpoint.proto.assert_body_error(&reply, &label);
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 生の不正 UTF-8 バイト列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_raw_utf8_is_clean_400_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        for ct in [CT_UTF8, CT_UTF8_UPPER] {
            let label = format!("{} raw-ff-fe ct={ct}", endpoint.uri);
            let body = with_bytes(endpoint, b"t0", &[0xff, 0xfe]);
            let reply = post_with_ct(&app, endpoint.uri, ct, body, &label).await;
            let msg = endpoint.proto.assert_body_error(&reply, &label);
            assert!(
                msg.starts_with("invalid request body"),
                "{label}: 本文デコード失敗の形でない: {msg}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 妥当な JSON の後ろの非空白バイト列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn trailing_garbage_after_json_is_clean_400_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        let mut body = endpoint.valid.as_bytes().to_vec();
        body.extend_from_slice(b"garbage");
        let label = format!("{} trailing-garbage", endpoint.uri);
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

// ---------------------------------------------------------------------------
// 6. 重複キー / 深いネスト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_keys_are_clean_400_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        // 既知フィールド `stream` の重複は serde の `duplicate field` で 400。
        let body = with_bytes(
            endpoint,
            b"\"stream\":false",
            b"\"stream\":false,\"stream\":false",
        );
        let label = format!("{} duplicate-stream-key", endpoint.uri);
        let reply = post(&app, endpoint.uri, body, &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
        assert!(
            msg.contains("duplicate field"),
            "{label}: 重複キーの理由でない: {msg}"
        );

        // `model` の重複 (同じ値) も同じく 400。経路選択より前に弾かれる。
        let body = with_bytes(
            endpoint,
            b"\"model\":\"denno-test\"",
            b"\"model\":\"denno-test\",\"model\":\"denno-test\"",
        );
        let label = format!("{} duplicate-model-key", endpoint.uri);
        let reply = post(&app, endpoint.uri, body, &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.contains("duplicate field"),
            "{label}: 重複キーの理由でない: {msg}"
        );
    }
}

/// `[[[...0...]]]` の `depth` 段。
fn nested_array(depth: usize) -> String {
    let mut s = String::with_capacity(depth * 2 + 1);
    for _ in 0..depth {
        s.push('[');
    }
    s.push('0');
    for _ in 0..depth {
        s.push(']');
    }
    s
}

/// 妥当な本文に未知フィールド `zz_deep_4059` として `nested` を足す。
fn with_unknown_field(endpoint: Endpoint, nested: &str) -> Vec<u8> {
    let valid = endpoint.valid.as_bytes();
    let close = *valid.last().expect("妥当な本文は object");
    assert_eq!(close, b'}', "{}: 本文が object でない", endpoint.uri);
    let mut body = Vec::with_capacity(valid.len() + nested.len() + 20);
    body.extend_from_slice(&valid[..valid.len() - 1]);
    body.extend_from_slice(b",\"zz_deep_4059\":");
    body.extend_from_slice(nested.as_bytes());
    body.push(b'}');
    body
}

#[tokio::test]
async fn deeply_nested_json_is_bounded_on_all_five_routes() {
    let app = app();

    // (a) 型付きフィールド (`content` / `prompt`) に深さ 200 の配列:
    //     serde の再帰上限 (128) で 400。`/api/generate` の `prompt` だけは
    //     String なので型違いの 400 になる。どちらも 500 / panic にしない。
    let nested = nested_array(200);
    for endpoint in ENDPOINTS {
        // 文字列値 `"t0"` ごと配列へ差し替える (引用符を残さない)。
        let body = with_bytes(endpoint, b"\"t0\"", nested.as_bytes());
        let label = format!("{} deep-content", endpoint.uri);
        let reply = post(&app, endpoint.uri, body, &label).await;
        let msg = endpoint.proto.assert_body_error(&reply, &label);
        assert!(
            msg.starts_with("invalid request body"),
            "{label}: 本文デコード失敗の形でない: {msg}"
        );
        assert!(
            msg.contains("recursion limit exceeded") || msg.contains("invalid type"),
            "{label}: 再帰上限 / 型違いの理由でない: {msg}"
        );
    }

    // (b) 未知フィールドの深いネストは serde_json の反復スキップで受理され、
    //     スタックを消費しない (200)。task 2999 と同じ境界契約。
    for endpoint in ENDPOINTS {
        let body = with_unknown_field(endpoint, &nested);
        let label = format!("{} deep-unknown-field", endpoint.uri);
        let reply = post(&app, endpoint.uri, body, &label).await;
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "{label}: status {} body={}",
            reply.status,
            reply.text()
        );
        assert!(
            reply.json().is_some(),
            "{label}: 成功応答が JSON でない: {}",
            reply.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 7. 空ボディ / 空白のみボディ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_and_whitespace_only_bodies_are_clean_400_on_all_five_routes() {
    let app = app();

    for endpoint in ENDPOINTS {
        for (name, body) in [
            ("empty", Vec::new()),
            ("whitespace-only", b"  \r\n\t ".to_vec()),
        ] {
            let label = format!("{} {name}", endpoint.uri);
            let reply = post(&app, endpoint.uri, body, &label).await;
            let msg = endpoint.proto.assert_body_error(&reply, &label);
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
