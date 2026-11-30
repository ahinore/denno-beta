//! task 3316: JSON POST 経路の `Content-Type` 行列監査。
//!
//! 対象は JSON ボディを受ける全 POST 経路:
//!
//! - Anthropic: `/v1/messages`, `/v1/messages/count_tokens`
//! - OpenAI:    `/v1/chat/completions`, `/v1/completions`
//! - Ollama:    `/api/chat`, `/api/generate`
//!
//! 各経路 × 次の 15 種の `Content-Type` を突き合わせる:
//!
//! | 分類 | 値 |
//! |---|---|
//! | 基準 | `application/json` |
//! | charset | `application/json; charset=utf-8` / `charset=UTF-8` / `charset="utf-8"` |
//! | 大文字 | `APPLICATION/JSON` / `Application/Json; Charset=UTF-8` |
//! | 追加パラメータ | `...; charset=utf-8; profile="urn:test"; q=1` |
//! | boundary | `application/json; boundary=--denno3316` / `multipart/form-data; boundary=...` |
//! | 別 media type | `text/plain` / `text/plain; charset=utf-8` / `application/x-www-form-urlencoded` / `application/xml` |
//! | ヘッダ無し | (ヘッダを付けない) |
//! | 空ヘッダ | `Content-Type:` (空値) |
//! | 前後空白 | ` application/json ; charset=utf-8 ` |
//!
//! 現行実装の契約 (task 3069 が 415 を出さないことを固定済み) を、経路 × 値の
//! 全セルに広げて固定する:
//!
//! 1. ハンドラはボディを `Bytes` で受け、`Content-Type` を一切検査しない。
//!    したがって **どの値でも** 構文的に正しい JSON は 200 になる (415 は出ない)。
//! 2. `Content-Type` は応答に影響しない。同じ経路なら応答のキー集合
//!    (count_tokens は本文そのもの) が全値で一致する。
//! 3. 構文不正な JSON は、`Content-Type` に依らず **400** (415 ではない)。
//!    封筒も全値で同一。
//! 4. ボディ上限超過は `Content-Type` に依らず **413**。
//! 5. 応答の `Content-Type` に要求側の値は反映されない (常に JSON)。
//!
//! `src/` は変更しない。時刻・乱数・環境変数に依存しない (応答 id / 時刻は
//! 比較対象から外す)。GPU 不要・実モデル不要。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// ボディ上限 (通常ボディは通り、413 のパディングだけ超える)。
const BODY_LIMIT: usize = 4096;

const CANONICAL: &str = "denno-test";

// ---------------------------------------------------------------------------
// 経路 (行列の行)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endpoint {
    AnthropicMessages,
    AnthropicCountTokens,
    OpenAiChat,
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

const ENDPOINTS: [Endpoint; 6] = [
    Endpoint::AnthropicMessages,
    Endpoint::AnthropicCountTokens,
    Endpoint::OpenAiChat,
    Endpoint::OpenAiCompletions,
    Endpoint::OllamaChat,
    Endpoint::OllamaGenerate,
];

impl Endpoint {
    fn uri(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "/v1/messages",
            Endpoint::AnthropicCountTokens => "/v1/messages/count_tokens",
            Endpoint::OpenAiChat => "/v1/chat/completions",
            Endpoint::OpenAiCompletions => "/v1/completions",
            Endpoint::OllamaChat => "/api/chat",
            Endpoint::OllamaGenerate => "/api/generate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Endpoint::AnthropicMessages => "anthropic/messages",
            Endpoint::AnthropicCountTokens => "anthropic/count_tokens",
            Endpoint::OpenAiChat => "openai/chat",
            Endpoint::OpenAiCompletions => "openai/completions",
            Endpoint::OllamaChat => "ollama/chat",
            Endpoint::OllamaGenerate => "ollama/generate",
        }
    }

    /// ダミーモデルで完走する最小の有効ボディ。
    fn valid_body(self) -> Value {
        match self {
            Endpoint::AnthropicMessages | Endpoint::AnthropicCountTokens => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Endpoint::OpenAiChat => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Endpoint::OpenAiCompletions => json!({
                "model": CANONICAL,
                "prompt": "t0",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
            }),
            Endpoint::OllamaChat => json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0},
            }),
            Endpoint::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": "t0",
                "stream": false,
                "options": {"temperature": 0.0},
            }),
        }
    }

    fn valid_bytes(self) -> Vec<u8> {
        serde_json::to_vec(&self.valid_body()).unwrap()
    }

    /// ボディ上限を超える、構文としては有効なボディ。
    fn oversized_bytes(self) -> Vec<u8> {
        let mut body = self.valid_body();
        body["zz_pad_3316"] = json!("a".repeat(BODY_LIMIT * 2));
        let bytes = serde_json::to_vec(&body).unwrap();
        assert!(
            bytes.len() > BODY_LIMIT,
            "{}: 413 用ボディが上限以下",
            self.label()
        );
        bytes
    }
}

// ---------------------------------------------------------------------------
// Content-Type (行列の列)
// ---------------------------------------------------------------------------

struct ContentType {
    label: &'static str,
    /// `None` はヘッダを付けない。`Some("")` は空値。
    value: Option<&'static str>,
}

const CONTENT_TYPES: [ContentType; 15] = [
    ContentType {
        label: "json",
        value: Some("application/json"),
    },
    ContentType {
        label: "json+charset-utf8",
        value: Some("application/json; charset=utf-8"),
    },
    ContentType {
        label: "json+charset-UTF8",
        value: Some("application/json; charset=UTF-8"),
    },
    ContentType {
        label: "json+charset-quoted",
        value: Some("application/json; charset=\"utf-8\""),
    },
    ContentType {
        label: "json+extra-params",
        value: Some("application/json; charset=utf-8; profile=\"urn:test\"; q=1"),
    },
    ContentType {
        label: "json+boundary",
        value: Some("application/json; boundary=--denno3316"),
    },
    ContentType {
        label: "multipart+boundary",
        value: Some("multipart/form-data; boundary=--denno3316"),
    },
    ContentType {
        label: "upper-media",
        value: Some("APPLICATION/JSON"),
    },
    ContentType {
        label: "mixed-case",
        value: Some("Application/Json; Charset=UTF-8"),
    },
    ContentType {
        label: "text-plain",
        value: Some("text/plain"),
    },
    ContentType {
        label: "text-plain+charset",
        value: Some("text/plain; charset=utf-8"),
    },
    ContentType {
        label: "form-urlencoded",
        value: Some("application/x-www-form-urlencoded"),
    },
    ContentType {
        label: "xml",
        value: Some("application/xml"),
    },
    ContentType {
        label: "missing",
        value: None,
    },
    ContentType {
        label: "empty",
        value: Some(""),
    },
];

/// 追加で 1 本だけ試す前後空白付きの値 (空白は HTTP 的には合法)。
const PADDED: ContentType = ContentType {
    label: "padded",
    value: Some(" application/json ; charset=utf-8 "),
};

// ---------------------------------------------------------------------------
// fixture / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router_with_body_limit(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
    )
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    text: String,
    json: Value,
}

fn content_type(headers: &HeaderMap) -> String {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string()
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Reply {
        status,
        headers,
        text,
        json,
    }
}

fn post(uri: &str, body: Vec<u8>, ct: &ContentType) -> Request<Body> {
    let mut b = Request::builder().method("POST").uri(uri);
    if let Some(v) = ct.value {
        b = b.header(header::CONTENT_TYPE, v);
    }
    b.body(Body::from(body)).unwrap()
}

/// 応答 JSON のトップレベルキー (ソート済み)。id / 時刻などの値は見ない。
fn key_set(v: &Value) -> Vec<String> {
    let mut keys: Vec<String> = v
        .as_object()
        .unwrap_or_else(|| panic!("応答がオブジェクトでない: {v}"))
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

// ---------------------------------------------------------------------------
// 1. 全経路 × 全 Content-Type: 正しい JSON は 200
// ---------------------------------------------------------------------------

#[tokio::test]
async fn valid_json_is_accepted_with_every_content_type() {
    let app = app();
    for ep in ENDPOINTS {
        for ct in CONTENT_TYPES.iter().chain(std::iter::once(&PADDED)) {
            let r = send(&app, post(ep.uri(), ep.valid_bytes(), ct)).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{} (Content-Type {} {:?}): 415/4xx にせず受理すべき: {}",
                ep.label(),
                ct.label,
                ct.value,
                r.text
            );
            assert_ne!(
                r.status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{}",
                ep.label()
            );
            assert!(
                r.json.is_object(),
                "{} (Content-Type {:?}): 応答が JSON オブジェクトでない: {}",
                ep.label(),
                ct.value,
                r.text
            );
            assert!(
                r.json.get("error").is_none(),
                "{} (Content-Type {:?}): 成功応答に error: {}",
                ep.label(),
                ct.value,
                r.text
            );
            assert!(
                content_type(&r.headers).starts_with("application/json"),
                "{} (Content-Type {:?}): 応答 Content-Type が JSON でない: {:?}",
                ep.label(),
                ct.value,
                content_type(&r.headers)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Content-Type は応答に影響しない (キー集合が全値で一致)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn response_shape_is_content_type_invariant() {
    let app = app();
    for ep in ENDPOINTS {
        let mut baseline: Option<(String, Vec<String>)> = None;
        for ct in CONTENT_TYPES.iter().chain(std::iter::once(&PADDED)) {
            let r = send(&app, post(ep.uri(), ep.valid_bytes(), ct)).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{} ({:?}): {}",
                ep.label(),
                ct.value,
                r.text
            );
            let keys = key_set(&r.json);
            match &baseline {
                None => baseline = Some((format!("{:?}", ct.value), keys)),
                Some((first_label, first_keys)) => assert_eq!(
                    first_keys,
                    &keys,
                    "{}: 応答キー集合が Content-Type {first_label} と {:?} で違う",
                    ep.label(),
                    ct.value
                ),
            }
        }
    }
}

/// count_tokens の応答は完全に決定的 (`{"input_tokens": N}`)。
/// 全 Content-Type で本文がバイト一致することを確かめる。
#[tokio::test]
async fn count_tokens_body_is_byte_identical_across_content_types() {
    let app = app();
    let ep = Endpoint::AnthropicCountTokens;
    let mut baseline: Option<(String, String)> = None;
    for ct in CONTENT_TYPES.iter().chain(std::iter::once(&PADDED)) {
        let r = send(&app, post(ep.uri(), ep.valid_bytes(), ct)).await;
        assert_eq!(r.status, StatusCode::OK, "{:?}: {}", ct.value, r.text);
        assert_eq!(
            r.json.as_object().map(|o| o.len()),
            Some(1),
            "{:?}: count_tokens の応答は 1 キー: {}",
            ct.value,
            r.text
        );
        assert!(
            r.json["input_tokens"].is_u64(),
            "{:?}: input_tokens が数値でない: {}",
            ct.value,
            r.text
        );
        match &baseline {
            None => baseline = Some((format!("{:?}", ct.value), r.text.clone())),
            Some((first_label, first_text)) => assert_eq!(
                first_text, &r.text,
                "count_tokens の本文が Content-Type {first_label} と {:?} で違う",
                ct.value
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 構文不正な JSON は Content-Type に依らず 400 (415 ではない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_json_is_400_for_every_content_type() {
    let app = app();
    for ep in ENDPOINTS {
        let mut baseline: Option<(String, String)> = None;
        for ct in CONTENT_TYPES.iter().chain(std::iter::once(&PADDED)) {
            let r = send(&app, post(ep.uri(), b"{not json".to_vec(), ct)).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{} (Content-Type {:?}): 壊れた JSON は 400: {}",
                ep.label(),
                ct.value,
                r.text
            );
            assert_ne!(
                r.status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{}",
                ep.label()
            );
            assert!(
                r.json.get("error").is_some(),
                "{} (Content-Type {:?}): 400 に error が無い: {}",
                ep.label(),
                ct.value,
                r.text
            );
            // エラー封筒の Content-Type は charset 無しの application/json (既存契約)。
            assert_eq!(
                content_type(&r.headers),
                "application/json",
                "{} (Content-Type {:?}): エラー封筒の Content-Type",
                ep.label(),
                ct.value
            );
            match &baseline {
                None => baseline = Some((format!("{:?}", ct.value), r.text.clone())),
                Some((first_label, first_text)) => assert_eq!(
                    first_text,
                    &r.text,
                    "{}: 400 の本文が Content-Type {first_label} と {:?} で違う",
                    ep.label(),
                    ct.value
                ),
            }
        }
    }
}

/// 空ボディも同様に 400 (ヘッダの有無は問わない)。
#[tokio::test]
async fn empty_body_is_400_for_every_content_type() {
    let app = app();
    for ep in ENDPOINTS {
        for ct in CONTENT_TYPES.iter() {
            let r = send(&app, post(ep.uri(), Vec::new(), ct)).await;
            assert_eq!(
                r.status,
                StatusCode::BAD_REQUEST,
                "{} (Content-Type {:?}): 空ボディは 400: {}",
                ep.label(),
                ct.value,
                r.text
            );
            assert!(
                r.json.get("error").is_some(),
                "{} (Content-Type {:?}): error 封筒でない: {}",
                ep.label(),
                ct.value,
                r.text
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. ボディ上限超過は Content-Type に依らず 413
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_body_is_413_for_every_content_type() {
    let app = app();
    for ep in ENDPOINTS {
        for ct in CONTENT_TYPES.iter() {
            let r = send(&app, post(ep.uri(), ep.oversized_bytes(), ct)).await;
            assert_eq!(
                r.status,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{} (Content-Type {:?}): 413 でない: {}",
                ep.label(),
                ct.value,
                r.text
            );
            assert_eq!(
                content_type(&r.headers),
                "application/json",
                "{} (Content-Type {:?}): 413 の Content-Type",
                ep.label(),
                ct.value
            );
            assert!(
                r.json.get("error").is_some(),
                "{} (Content-Type {:?}): 413 が JSON 封筒でない: {}",
                ep.label(),
                ct.value,
                r.text
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. ヘッダ欠落 / 空ヘッダの個別固定 (回帰の切り分け用)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn missing_and_empty_header_are_not_special() {
    let app = app();
    for ep in ENDPOINTS {
        for ct in [
            ContentType {
                label: "missing",
                value: None,
            },
            ContentType {
                label: "empty",
                value: Some(""),
            },
        ] {
            let ok = send(&app, post(ep.uri(), ep.valid_bytes(), &ct)).await;
            assert_eq!(
                ok.status,
                StatusCode::OK,
                "{} ({:?}): ヘッダ欠落/空でも正しい JSON は 200: {}",
                ep.label(),
                ct.value,
                ok.text
            );
            let bad = send(&app, post(ep.uri(), b"[]".to_vec(), &ct)).await;
            assert_eq!(
                bad.status,
                StatusCode::BAD_REQUEST,
                "{} ({:?}): 型違い JSON は 400: {}",
                ep.label(),
                ct.value,
                bad.text
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5b. 宣言 charset は無視される (ボディは常に UTF-8 として読む)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn declared_charset_is_ignored_and_body_is_read_as_utf8() {
    let app = app();
    // UTF-8 のマルチバイトを、latin1 宣言で送っても通る (宣言を信じない)。
    let latin1 = ContentType {
        label: "charset-latin1",
        value: Some("application/json; charset=iso-8859-1"),
    };
    for ep in ENDPOINTS {
        let mut body = ep.valid_body();
        let key = match ep {
            Endpoint::OpenAiCompletions | Endpoint::OllamaGenerate => "prompt",
            _ => "messages",
        };
        if key == "prompt" {
            body["prompt"] = json!("こんにちは世界");
        } else {
            body["messages"] = json!([{"role": "user", "content": "こんにちは世界"}]);
        }
        let bytes = serde_json::to_vec(&body).unwrap();
        let r = send(&app, post(ep.uri(), bytes, &latin1)).await;
        assert_eq!(
            r.status,
            StatusCode::OK,
            "{} ({}): 宣言 charset を理由に拒否すべきでない: {}",
            ep.label(),
            latin1.label,
            r.text
        );

        // 不正な UTF-8 バイト列は 400 (415 ではなく、charset 宣言にも依らない)。
        let r = send(&app, post(ep.uri(), vec![b'{', 0xFF, 0xFE, b'}'], &latin1)).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "{} ({}): 不正 UTF-8 は 400: {}",
            ep.label(),
            latin1.label,
            r.text
        );
        assert_ne!(
            r.status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{}",
            ep.label()
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 要求の Content-Type は応答へ反映されない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn request_content_type_is_never_echoed_in_response() {
    let app = app();
    for ep in ENDPOINTS {
        for ct in CONTENT_TYPES.iter() {
            let r = send(&app, post(ep.uri(), ep.valid_bytes(), ct)).await;
            let out = content_type(&r.headers).to_ascii_lowercase();
            for forbidden in ["text/plain", "multipart", "urlencoded", "xml"] {
                assert!(
                    !out.contains(forbidden),
                    "{} (Content-Type {:?}): 応答に要求値が漏れた: {:?}",
                    ep.label(),
                    ct.value,
                    out
                );
            }
        }
    }
}
