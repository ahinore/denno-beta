//! task 3069: denno-server のエラー封筒パリティ行列 (4xx / 5xx 全コード)。
//!
//! OpenAI (`/v1/chat/completions`) / Anthropic (`/v1/messages`) / Ollama
//! (`/api/chat`) の 3 経路について、次の 9 系統のエラー状態を 1 つの行列で
//! 突き合わせる:
//!
//! 400 (JSON 構文) / 401 (認証) / 404 (未知ルート) / 404 (model 不一致) /
//! 405 (メソッド不許可) / 413 (ボディ上限) / 415 (未対応 media type) /
//! 429 (レート制限) / 501 (未実装経路) / 503 (drain 中)
//!
//! 各セルで次を固定する:
//!
//! - HTTP ステータス
//! - `Content-Type` (エラー封筒は charset 無しの `application/json`)
//! - `Retry-After` (429 だけが正整数を持つ)
//! - 封筒の形:
//!   - 400 / 401 / 404(model) / 429 / 503 は **プロトコル固有**
//!     (Anthropic = `{"type":"error","error":{...}}`、
//!      OpenAI = `{"error":{message,type,param,code}}`、
//!      Ollama = `{"error":"..."}`)
//!   - 404(未知ルート) / 405 / 501 は **ルータ共通の fallback** なので
//!     経路のプロトコルに依らず常に OpenAI 形 (`unknown_route` /
//!     `method_not_allowed` / `not_implemented`)
//!   - 413 は **共通ミドルウェア** なので経路に依らず Anthropic 形
//!     (`{"type":"error","error":{type,message}}`、既存の 946/1334/2249 契約)
//!
//! 415 について: 現行実装はハンドラで `Content-Type` を検査せず、ボディは
//! 常に JSON として読む (`Bytes` 抽出器)。したがって **415 は発生せず**、
//! `text/plain` でも構文が正しければ 200 になる。この「415 を出さない」契約を
//! 明示的に固定する (勝手に 415 を足すと既存クライアントを壊すため)。
//!
//! `src/` は変更しない。時間・乱数・環境変数に依存しない (レート制限は
//! バースト 1 の決定的な設定、drain はライフサイクルを直接遷移させる)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

/// ボディ上限 (400/401 などの小さなボディは通り、413 のパディングだけ超える)。
const BODY_LIMIT: usize = 4096;

/// 認証テスト用キー (本文に漏れないことの目印も兼ねる)。
const API_KEY: &str = "secret-3069-never-reflect";

const CANONICAL: &str = "denno-test";

// ---------------------------------------------------------------------------
// プロトコル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

const PROTOCOLS: [Proto; 3] = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

impl Proto {
    fn uri(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    /// 既知ルート配下の未知パス (ルータ fallback の 404 を踏む)。
    fn unknown_path(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages/no-such-op-3069",
            Proto::OpenAi => "/v1/chat/completions/no-such-op-3069",
            Proto::Ollama => "/api/chat/no-such-op-3069",
        }
    }

    /// 各経路の最小の有効リクエスト (ダミーモデルで完走する)。
    fn valid_body(self) -> Value {
        match self {
            Proto::Anthropic | Proto::OpenAi => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Proto::Ollama => json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0},
            }),
        }
    }

    /// ボディ上限を超える、構文としては有効なリクエスト。
    fn oversized_body(self) -> Vec<u8> {
        let pad = "a".repeat(BODY_LIMIT * 2);
        let mut body = self.valid_body();
        body["zz_pad_3069"] = json!(pad);
        let bytes = serde_json::to_vec(&body).unwrap();
        assert!(bytes.len() > BODY_LIMIT);
        bytes
    }
}

// ---------------------------------------------------------------------------
// エラーコード (行列の行)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    BadRequest,
    Unauthorized,
    NotFoundRoute,
    NotFoundModel,
    MethodNotAllowed,
    PayloadTooLarge,
    UnsupportedMediaType,
    TooManyRequests,
    NotImplemented,
    ServiceUnavailable,
}

const CODES: [Code; 10] = [
    Code::BadRequest,
    Code::Unauthorized,
    Code::NotFoundRoute,
    Code::NotFoundModel,
    Code::MethodNotAllowed,
    Code::PayloadTooLarge,
    Code::UnsupportedMediaType,
    Code::TooManyRequests,
    Code::NotImplemented,
    Code::ServiceUnavailable,
];

impl Code {
    fn label(self) -> &'static str {
        match self {
            Code::BadRequest => "400",
            Code::Unauthorized => "401",
            Code::NotFoundRoute => "404-route",
            Code::NotFoundModel => "404-model",
            Code::MethodNotAllowed => "405",
            Code::PayloadTooLarge => "413",
            Code::UnsupportedMediaType => "415",
            Code::TooManyRequests => "429",
            Code::NotImplemented => "501",
            Code::ServiceUnavailable => "503",
        }
    }
}

/// 封筒の形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Anthropic: `{"type":"error","error":{type,message}}`。
    Anthropic,
    /// OpenAI: `{"error":{message,type,param,code}}`。
    OpenAi,
    /// Ollama: `{"error":"..."}`。
    Ollama,
    /// 共通ミドルウェアの 413: 経路に依らず Anthropic 形。
    SharedAnthropic,
    /// 415 は発生しない (200 の通常応答)。
    Success,
}

struct Expect {
    status: StatusCode,
    shape: Shape,
    /// Anthropic / OpenAI の `error.type`。Ollama / Success では未使用。
    kind: &'static str,
    /// OpenAI の `error.code` / Anthropic 429 の `error.code`。
    code: Option<&'static str>,
}

fn expectation(code: Code, proto: Proto) -> Expect {
    let native = match proto {
        Proto::Anthropic => Shape::Anthropic,
        Proto::OpenAi => Shape::OpenAi,
        Proto::Ollama => Shape::Ollama,
    };
    let overloaded_kind = match proto {
        Proto::Anthropic => "overloaded_error",
        Proto::OpenAi => "server_error",
        Proto::Ollama => "",
    };
    match code {
        Code::BadRequest => Expect {
            status: StatusCode::BAD_REQUEST,
            shape: native,
            kind: "invalid_request_error",
            code: None,
        },
        Code::Unauthorized => Expect {
            status: StatusCode::UNAUTHORIZED,
            shape: native,
            kind: "authentication_error",
            code: None,
        },
        // ルータ fallback の 404: 経路のプロトコルに依らず OpenAI 形。
        Code::NotFoundRoute => Expect {
            status: StatusCode::NOT_FOUND,
            shape: Shape::OpenAi,
            kind: "invalid_request_error",
            code: Some("unknown_route"),
        },
        // ハンドラの model 不一致 404: プロトコル固有。
        Code::NotFoundModel => Expect {
            status: StatusCode::NOT_FOUND,
            shape: native,
            kind: match proto {
                Proto::Anthropic => "not_found_error",
                Proto::OpenAi => "invalid_request_error",
                Proto::Ollama => "",
            },
            code: None,
        },
        // ルータ fallback の 405: 経路のプロトコルに依らず OpenAI 形。
        Code::MethodNotAllowed => Expect {
            status: StatusCode::METHOD_NOT_ALLOWED,
            shape: Shape::OpenAi,
            kind: "invalid_request_error",
            code: Some("method_not_allowed"),
        },
        // 共通ミドルウェアの 413: 経路に依らず Anthropic 形。
        Code::PayloadTooLarge => Expect {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            shape: Shape::SharedAnthropic,
            kind: "invalid_request_error",
            code: None,
        },
        // 415 は実装しない (Content-Type を検査しない)。
        Code::UnsupportedMediaType => Expect {
            status: StatusCode::OK,
            shape: Shape::Success,
            kind: "",
            code: None,
        },
        Code::TooManyRequests => Expect {
            status: StatusCode::TOO_MANY_REQUESTS,
            shape: native,
            kind: "rate_limit_error",
            code: Some("rate_limit_exceeded"),
        },
        // 501 は fallback が受けるので OpenAI 形。
        Code::NotImplemented => Expect {
            status: StatusCode::NOT_IMPLEMENTED,
            shape: Shape::OpenAi,
            kind: "api_error",
            code: Some("not_implemented"),
        },
        Code::ServiceUnavailable => Expect {
            status: StatusCode::SERVICE_UNAVAILABLE,
            shape: native,
            kind: overloaded_kind,
            code: None,
        },
    }
}

// ---------------------------------------------------------------------------
// fixture / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn router(state: Arc<AppState>, limiter: RateLimiter) -> Router {
    denno_server::router_with_body_limit(
        state,
        CorsConfig::default(),
        limiter,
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
        .to_ascii_lowercase()
}

fn retry_after(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Reply { status, headers, text, json }
}

fn post(uri: &str, body: Vec<u8>, content_type: Option<&str>) -> Request<Body> {
    let mut b = Request::builder().method("POST").uri(uri);
    if let Some(ct) = content_type {
        b = b.header(header::CONTENT_TYPE, ct);
    }
    b.body(Body::from(body)).unwrap()
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn json_body(proto: Proto) -> Vec<u8> {
    serde_json::to_vec(&proto.valid_body()).unwrap()
}

/// 1 セル (コード × プロトコル) を実際に叩いて応答を返す。
async fn run(proto: Proto, code: Code) -> Reply {
    let api_key = if code == Code::Unauthorized { Some(API_KEY) } else { None };
    let state = state(api_key);
    let limiter = if code == Code::TooManyRequests {
        // バースト 1: 1 本目が通り、2 本目は必ず 429。
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1)))
    } else {
        RateLimiter::disabled()
    };
    let app = router(state.clone(), limiter);
    if code == Code::ServiceUnavailable {
        state.scheduler.lifecycle().begin_drain();
    }

    match code {
        Code::BadRequest => {
            send(&app, post(proto.uri(), b"{not json".to_vec(), Some("application/json"))).await
        }
        Code::Unauthorized => {
            send(&app, post(proto.uri(), json_body(proto), Some("application/json"))).await
        }
        Code::NotFoundRoute => send(&app, get(proto.unknown_path())).await,
        Code::NotFoundModel => {
            let mut body = proto.valid_body();
            body["model"] = json!("no-such-model-3069");
            let bytes = serde_json::to_vec(&body).unwrap();
            send(&app, post(proto.uri(), bytes, Some("application/json"))).await
        }
        Code::MethodNotAllowed => send(&app, get(proto.uri())).await,
        Code::PayloadTooLarge => {
            send(&app, post(proto.uri(), proto.oversized_body(), Some("application/json"))).await
        }
        Code::UnsupportedMediaType => {
            send(&app, post(proto.uri(), json_body(proto), Some("text/plain"))).await
        }
        Code::TooManyRequests => {
            let (s, _, _) = {
                let r = send(&app, post(proto.uri(), json_body(proto), Some("application/json"))).await;
                (r.status, r.headers, r.text)
            };
            assert_eq!(s, StatusCode::OK, "{proto:?}: 429 の準備リクエストが 200 でない");
            send(&app, post(proto.uri(), json_body(proto), Some("application/json"))).await
        }
        Code::NotImplemented => {
            // 501 は OpenAI 互換の未実装パスだけ (経路に依らず同じ fallback)。
            send(&app, post("/v1/embeddings", b"{}".to_vec(), Some("application/json"))).await
        }
        Code::ServiceUnavailable => {
            send(&app, post(proto.uri(), json_body(proto), Some("application/json"))).await
        }
    }
}

// ---------------------------------------------------------------------------
// 封筒の検査
// ---------------------------------------------------------------------------

fn assert_shape(v: &Value, shape: Shape, kind: &str, code: Option<&str>, label: &str) {
    match shape {
        Shape::Anthropic => {
            assert_eq!(v["type"], "error", "{label}: 外枠 type が error でない: {v}");
            let err = v["error"]
                .as_object()
                .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
            assert_eq!(v["error"]["type"], kind, "{label}: {v}");
            assert!(
                v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
                "{label}: message が空: {v}"
            );
            match code {
                // 429 は既存契約 (ratelimit_931) で code / param を持つ。
                Some(c) => {
                    assert_eq!(err.len(), 4, "{label}: 429 のキー数: {v}");
                    assert_eq!(v["error"]["code"], c, "{label}: {v}");
                    assert!(v["error"]["param"].is_null(), "{label}: {v}");
                }
                None => {
                    assert_eq!(err.len(), 2, "{label}: type/message 以外がある: {v}");
                    assert!(err.get("code").is_none(), "{label}: {v}");
                    assert!(err.get("param").is_none(), "{label}: {v}");
                }
            }
        }
        Shape::OpenAi => {
            assert!(v.get("type").is_none(), "{label}: top-level type: {v}");
            assert_eq!(
                v.as_object().map(|o| o.len()),
                Some(1),
                "{label}: 封筒は error 1 キー: {v}"
            );
            let err = v["error"]
                .as_object()
                .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
            assert_eq!(err.len(), 4, "{label}: キー集合が違う: {v}");
            assert_eq!(v["error"]["type"], kind, "{label}: {v}");
            assert!(
                v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
                "{label}: message が空: {v}"
            );
            assert!(err.get("param").is_some(), "{label}: param キーが無い: {v}");
            assert!(v["error"]["param"].is_null(), "{label}: {v}");
            assert!(err.get("code").is_some(), "{label}: code キーが無い: {v}");
            match code {
                Some(c) => assert_eq!(v["error"]["code"], c, "{label}: {v}"),
                None => assert!(v["error"]["code"].is_null(), "{label}: {v}"),
            }
        }
        Shape::Ollama => {
            assert_eq!(
                v.as_object().map(|o| o.len()),
                Some(1),
                "{label}: 封筒は error 1 キー: {v}"
            );
            assert!(
                v["error"].as_str().is_some_and(|m| !m.is_empty()),
                "{label}: error が非空文字列でない: {v}"
            );
        }
        Shape::SharedAnthropic => {
            assert_eq!(v["type"], "error", "{label}: {v}");
            let err = v["error"]
                .as_object()
                .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
            assert_eq!(err.len(), 2, "{label}: 413 のキー集合: {v}");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{label}: {v}");
            assert!(
                v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
                "{label}: message が空: {v}"
            );
        }
        Shape::Success => unreachable!("Success は assert_shape で扱わない"),
    }
}

fn assert_cell(proto: Proto, code: Code, r: &Reply) {
    let e = expectation(code, proto);
    let label = format!("{}/{:?}", code.label(), proto);

    assert_eq!(r.status, e.status, "{label}: ステータス: {}", r.text);

    let ct = content_type(&r.headers);
    assert!(
        ct.starts_with("application/json"),
        "{label}: Content-Type が JSON でない: {ct:?}"
    );
    if e.shape != Shape::Success {
        // エラー封筒は charset を付けない (既存の完全一致契約)。
        assert_eq!(ct, "application/json", "{label}: charset が付いた: {ct:?}");
    }

    // Retry-After は 429 だけが持つ。
    let ra = retry_after(&r.headers);
    if code == Code::TooManyRequests {
        let v = ra.unwrap_or_else(|| panic!("{label}: 429 に Retry-After が無い"));
        let secs: u64 = v
            .parse()
            .unwrap_or_else(|_| panic!("{label}: Retry-After が整数でない: {v:?}"));
        assert!(secs >= 1, "{label}: Retry-After が 0: {v:?}");
    } else {
        assert!(ra.is_none(), "{label}: 不要な Retry-After: {ra:?}");
    }

    // 401 はキーを本文に反射しない。
    if code == Code::Unauthorized {
        assert!(!r.text.contains(API_KEY), "{label}: API キーが漏れた: {}", r.text);
    }

    if code == Code::UnsupportedMediaType {
        // 415 は出さない。text/plain でも JSON として受理して 200。
        assert_ne!(
            r.status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{label}: 415 を返している: {}",
            r.text
        );
        assert!(
            r.json.get("error").is_none(),
            "{label}: 成功応答に error キー: {}",
            r.text
        );
        return;
    }

    assert_shape(&r.json, e.shape, e.kind, e.code, &label);
}

// ---------------------------------------------------------------------------
// 1. 行列本体
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_envelope_matrix_covers_all_codes_and_protocols() {
    for code in CODES {
        for proto in PROTOCOLS {
            let r = run(proto, code).await;
            assert_cell(proto, code, &r);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 413 は経路をまたいで本文が一致する (共通ミドルウェアの証拠)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn payload_413_envelope_is_identical_across_protocols() {
    let mut bodies: Vec<(Proto, String)> = Vec::new();
    for proto in PROTOCOLS {
        let r = run(proto, Code::PayloadTooLarge).await;
        assert_cell(proto, Code::PayloadTooLarge, &r);
        assert!(
            r.text.contains(&BODY_LIMIT.to_string()),
            "{proto:?}: 413 の message に実効上限が無い: {}",
            r.text
        );
        bodies.push((proto, r.text));
    }
    let (first_proto, first) = &bodies[0];
    for (proto, text) in &bodies[1..] {
        assert_eq!(
            first, text,
            "413 の本文が {first_proto:?} と {proto:?} で一致しない"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. ルータ fallback (404 未知ルート / 405 / 501) は全経路で OpenAI 形
// ---------------------------------------------------------------------------

#[tokio::test]
async fn router_fallback_envelopes_are_openai_shaped_on_all_protocols() {
    // (code, 経路に依らない type / code)
    let cases = [
        (Code::NotFoundRoute, "invalid_request_error", "unknown_route"),
        (Code::MethodNotAllowed, "invalid_request_error", "method_not_allowed"),
        (Code::NotImplemented, "api_error", "not_implemented"),
    ];
    for (code, kind, err_code) in cases {
        let mut key_sets: Vec<(Proto, Vec<String>)> = Vec::new();
        for proto in PROTOCOLS {
            let r = run(proto, code).await;
            assert_cell(proto, code, &r);
            // 経路が違っても type / code / キー集合は同じ (fallback が共通)。
            assert_eq!(r.json["error"]["type"], kind, "{code:?}/{proto:?}: {}", r.text);
            assert_eq!(r.json["error"]["code"], err_code, "{code:?}/{proto:?}: {}", r.text);
            let mut keys: Vec<String> = r.json["error"]
                .as_object()
                .expect("error がオブジェクトでない")
                .keys()
                .cloned()
                .collect();
            keys.sort();
            key_sets.push((proto, keys));
        }
        let (first_proto, first) = &key_sets[0];
        for (proto, keys) in &key_sets[1..] {
            assert_eq!(
                first, keys,
                "{code:?}: error のキー集合が {first_proto:?} と {proto:?} で違う"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 415 は出さない (Content-Type を検査しない) ことを明示的に固定
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unsupported_media_type_415_is_never_emitted() {
    for proto in PROTOCOLS {
        // text/plain / 無指定 / application/xml のいずれでも、正しい JSON は 200。
        for ct in [Some("text/plain"), None, Some("application/xml")] {
            let app = router(state(None), RateLimiter::disabled());
            let r = send(&app, post(proto.uri(), json_body(proto), ct)).await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{proto:?} (Content-Type {ct:?}): 415 を出さず受理すべき: {}",
                r.text
            );
            assert!(
                content_type(&r.headers).starts_with("application/json"),
                "{proto:?}: 応答が JSON でない: {}",
                r.text
            );
        }

        // Content-Type が違っても、壊れた JSON は 400 (415 ではなく)。
        let app = router(state(None), RateLimiter::disabled());
        let r = send(&app, post(proto.uri(), b"{not json".to_vec(), Some("text/plain"))).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "{proto:?}: 壊れた JSON は 400 (415 ではない): {}",
            r.text
        );
        assert_ne!(r.status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{proto:?}");
    }
}

// ---------------------------------------------------------------------------
// 5. /ready の 503 は「状態ドキュメント」でエラー封筒ではない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn readiness_503_is_a_status_document_not_an_error_envelope() {
    let state = state(None);
    let app = router(state.clone(), RateLimiter::disabled());
    state.scheduler.lifecycle().begin_drain();

    let r = send(&app, get("/ready")).await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "{}", r.text);
    assert!(
        content_type(&r.headers).starts_with("application/json"),
        "{}",
        r.text
    );
    // エラー封筒ではなく readiness の状態そのもの。
    assert!(r.json.get("error").is_none(), "{}", r.text);
    assert_eq!(r.json["status"], "draining", "{}", r.text);
    assert_eq!(r.json["ready"], false, "{}", r.text);
    assert_eq!(r.json["draining"], true, "{}", r.text);
}

// ---------------------------------------------------------------------------
// 6. レート制限は POST 推論経路だけ。GET は 429 にならない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn rate_limit_429_does_not_apply_to_non_inference_routes() {
    let limiter = RateLimiter::from_config(RateLimitConfig::new(1, Some(1)));
    let app = router(state(None), limiter);

    // GET /v1/models はバケットを消費しないので、何度でも 200。
    for _ in 0..3 {
        let r = send(&app, get("/v1/models")).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    }
    // 推論 POST は 1 本目が通り、2 本目が 429。
    let r = send(&app, post("/v1/chat/completions", json_body(Proto::OpenAi), Some("application/json"))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text);
    let r = send(&app, post("/v1/chat/completions", json_body(Proto::OpenAi), Some("application/json"))).await;
    assert_eq!(r.status, StatusCode::TOO_MANY_REQUESTS, "{}", r.text);
    assert_cell(Proto::OpenAi, Code::TooManyRequests, &r);
}
