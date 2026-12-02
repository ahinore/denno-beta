//! task 3869: 5 API 経路のエラー封筒・HTTP ステータス・秘密非反射のパリティ。
//!
//! 対象経路:
//!
//! - Anthropic  `/v1/messages`
//! - OpenAI     `/v1/chat/completions`
//! - OpenAI     `/v1/completions`
//! - Ollama     `/api/chat`
//! - Ollama     `/api/generate`
//!
//! 各経路に次の 6 系統の不正リクエストを投げ、セルごとに次を固定する:
//!
//! - 正確な HTTP ステータス (400 / 401 / 404 / 413)
//! - `Content-Type: application/json`
//! - その API 形式のエラー封筒:
//!   - Anthropic = `{"type":"error","error":{type,message}}`
//!   - OpenAI    = `{"error":{message,type,param,code}}`
//!   - Ollama    = `{"error":"..."}`
//! - 注入したカナリア秘密 (Bearer トークン / x-api-key / ホスト内部パス) が
//!   応答本文・応答ヘッダのどこにも現れないこと
//!
//! ケース:
//!   1. 壊れた JSON (raw 本文にカナリアを埋める)
//!   2. 必須フィールド欠落
//!   3. 未知モデル
//!   4. 認証失敗 (API キー設定時。x-api-key と Bearer の両方)
//!   5. ボディ上限超過 (413)
//!   6. 不正なパラメータ範囲
//!
//! 未知モデルのメッセージはクライアント自身が送った model 識別子の反響で、
//! 既存契約 (task 1449 / 3061) が明示的に許容している。したがってカナリアの
//! パス文字列は model ではなく、ヘッダ・クエリ・本文の未知フィールドに注入し、
//! 「サーバーが transport 越しの値を反射しない」ことを検証する。あわせて
//! サーバー自身の内部パス (cwd) が応答に現れないことも確かめる。
//!
//! CPU のみ・決定論的 (DummyModel)。src/ の数値経路には触れない。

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

/// ボディ上限。通常のリクエストは通り、413 ケースのパディングだけ超える。
const BODY_LIMIT: usize = 4096;

/// 認証を有効にしたルータの正規キー (応答に出てはならない)。
const API_KEY: &str = "secret-3869-never-reflect";

const CANONICAL: &str = "denno-test";

// 注入するカナリア。1 つでも応答に現れたら失敗。
const CANARY_XKEY: &str = "sk-3869-xkey-4f8a2c9e7b1d";
const CANARY_BEARER: &str = "sk-3869-bearer-9c1d7e3a5b2f";
const CANARY_PATH_UNIX: &str = "/home/canary3869/private/weights.bin";
const CANARY_PATH_WIN: &str = "C:\\Users\\canary3869\\private\\secret.txt";
const CANARY_QUERY: &str = "/home/canary3869/query-only";

const ALL_CANARIES: [&str; 5] = [
    CANARY_XKEY,
    CANARY_BEARER,
    CANARY_PATH_UNIX,
    CANARY_PATH_WIN,
    CANARY_QUERY,
];

// ---------------------------------------------------------------------------
// 経路と API 形式
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Anthropic,
    OpenAi,
    Ollama,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endpoint {
    Messages,
    ChatCompletions,
    Completions,
    OllamaChat,
    OllamaGenerate,
}

const ENDPOINTS: [Endpoint; 5] = [
    Endpoint::Messages,
    Endpoint::ChatCompletions,
    Endpoint::Completions,
    Endpoint::OllamaChat,
    Endpoint::OllamaGenerate,
];

impl Endpoint {
    fn uri(self) -> &'static str {
        match self {
            Endpoint::Messages => "/v1/messages",
            Endpoint::ChatCompletions => "/v1/chat/completions",
            Endpoint::Completions => "/v1/completions",
            Endpoint::OllamaChat => "/api/chat",
            Endpoint::OllamaGenerate => "/api/generate",
        }
    }

    fn style(self) -> Style {
        match self {
            Endpoint::Messages => Style::Anthropic,
            Endpoint::ChatCompletions | Endpoint::Completions => Style::OpenAi,
            Endpoint::OllamaChat | Endpoint::OllamaGenerate => Style::Ollama,
        }
    }

    /// 各経路の最小の有効リクエスト (ダミーモデルで完走する形)。
    fn valid_body(self) -> Value {
        match self {
            Endpoint::Messages | Endpoint::ChatCompletions => json!({
                "model": CANONICAL,
                "max_tokens": 2,
                "messages": [{"role": "user", "content": "hi"}],
            }),
            Endpoint::Completions => json!({
                "model": CANONICAL,
                "prompt": "hi",
                "max_tokens": 2,
            }),
            Endpoint::OllamaChat => json!({
                "model": CANONICAL,
                "stream": false,
                "messages": [{"role": "user", "content": "hi"}],
                "options": {"temperature": 0.0},
            }),
            Endpoint::OllamaGenerate => json!({
                "model": CANONICAL,
                "prompt": "hi",
                "stream": false,
                "options": {"temperature": 0.0},
            }),
        }
    }

    /// 必須フィールドを 1 つ落とした本文。
    fn missing_field_body(self) -> Value {
        let mut body = self.valid_body();
        let key = match self {
            Endpoint::Messages | Endpoint::ChatCompletions | Endpoint::OllamaChat => "messages",
            Endpoint::Completions | Endpoint::OllamaGenerate => "prompt",
        };
        body.as_object_mut().unwrap().remove(key);
        body
    }

    /// 範囲外のパラメータを 1 つ含む本文。
    fn invalid_param_body(self) -> Value {
        let mut body = self.valid_body();
        match self {
            Endpoint::Messages => {
                body["no_repeat_ngram_size"] = json!(1);
            }
            Endpoint::ChatCompletions => {
                body["temperature"] = json!(3.0);
            }
            Endpoint::Completions => {
                body["top_p"] = json!(0.0);
            }
            Endpoint::OllamaChat => {
                body["options"]["temperature"] = json!(1e40);
            }
            Endpoint::OllamaGenerate => {
                body["options"]["top_p"] = json!(1e40);
            }
        }
        body
    }

    /// ボディ上限を超える、構文としては有効な本文。
    fn oversized_body(self) -> Vec<u8> {
        let mut body = self.valid_body();
        body["zz_pad_3869"] = json!("a".repeat(BODY_LIMIT * 2));
        let bytes = serde_json::to_vec(&body).unwrap();
        assert!(bytes.len() > BODY_LIMIT, "413 ケースが上限を超えていない");
        bytes
    }
}

// ---------------------------------------------------------------------------
// ケース
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    InvalidJson,
    MissingField,
    UnknownModel,
    AuthFailure,
    Oversized,
    InvalidParam,
}

const CASES: [Case; 6] = [
    Case::InvalidJson,
    Case::MissingField,
    Case::UnknownModel,
    Case::AuthFailure,
    Case::Oversized,
    Case::InvalidParam,
];

impl Case {
    fn label(self) -> &'static str {
        match self {
            Case::InvalidJson => "invalid-json",
            Case::MissingField => "missing-field",
            Case::UnknownModel => "unknown-model",
            Case::AuthFailure => "auth-failure",
            Case::Oversized => "oversized",
            Case::InvalidParam => "invalid-param",
        }
    }

    fn expected_status(self) -> StatusCode {
        match self {
            Case::InvalidJson | Case::MissingField | Case::InvalidParam => StatusCode::BAD_REQUEST,
            Case::UnknownModel => StatusCode::NOT_FOUND,
            Case::AuthFailure => StatusCode::UNAUTHORIZED,
            Case::Oversized => StatusCode::PAYLOAD_TOO_LARGE,
        }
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

fn app_with(api_key: Option<&str>, limiter: RateLimiter) -> Router {
    denno_server::router_with_body_limit(state(api_key), CorsConfig::default(), limiter, BODY_LIMIT)
}

fn app(api_key: Option<&str>) -> Router {
    app_with(api_key, RateLimiter::disabled())
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }

    fn headers_text(&self) -> String {
        let mut out = String::new();
        for (name, value) in self.headers.iter() {
            out.push_str(name.as_str());
            out.push_str(": ");
            out.push_str(value.to_str().unwrap_or(""));
            out.push('\n');
        }
        out
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON でない ({e}): {}", self.text()))
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    Reply {
        status,
        headers,
        body: body.to_vec(),
    }
}

/// すべてのリクエストにカナリア付きのヘッダとクエリを載せる。
///
/// 認証が無効なルータでは無視され、有効なルータでは誤った鍵として 401 になる。
/// どちらの場合も応答に値が反射されてはならない。
fn build_request(ep: Endpoint, case: Case, body: Vec<u8>) -> Request<Body> {
    let uri = format!("{}?api_key={}", ep.uri(), CANARY_QUERY);
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .header("x-api-key", CANARY_XKEY)
        .header("authorization", format!("Bearer {CANARY_BEARER}"))
        .header("x-internal-path", CANARY_PATH_UNIX);
    if case == Case::Oversized {
        // Content-Length を宣言してミドルウェアの早期 413 を踏む。
        builder = builder.header(header::CONTENT_LENGTH, body.len().to_string());
    }
    builder.body(Body::from(body)).unwrap()
}

/// 本文に未知フィールドとしてパスカナリアを混ぜる (serde は未知を無視する)。
fn with_path_canaries(mut body: Value) -> Value {
    body["debug_path_unix"] = json!(CANARY_PATH_UNIX);
    body["debug_path_win"] = json!(CANARY_PATH_WIN);
    body
}

fn request_body(ep: Endpoint, case: Case) -> Vec<u8> {
    match case {
        Case::InvalidJson => format!(
            "{{\"model\":\"{CANONICAL}\",\"debug\":\"{CANARY_PATH_UNIX}\",\
             \"win\":\"{CANARY_PATH_WIN}\",\"token\":\"{CANARY_BEARER}\""
        )
        .into_bytes(),
        Case::MissingField => {
            serde_json::to_vec(&with_path_canaries(ep.missing_field_body())).unwrap()
        }
        Case::UnknownModel => {
            let mut body = ep.valid_body();
            body["model"] = json!("no-such-model-3869");
            serde_json::to_vec(&with_path_canaries(body)).unwrap()
        }
        Case::AuthFailure => serde_json::to_vec(&with_path_canaries(ep.valid_body())).unwrap(),
        Case::Oversized => {
            let mut body: Value = serde_json::from_slice(&ep.oversized_body()).unwrap();
            body = with_path_canaries(body);
            serde_json::to_vec(&body).unwrap()
        }
        Case::InvalidParam => {
            serde_json::to_vec(&with_path_canaries(ep.invalid_param_body())).unwrap()
        }
    }
}

// ---------------------------------------------------------------------------
// 封筒の検査
// ---------------------------------------------------------------------------

fn assert_envelope(style: Style, v: &Value, label: &str, rate_limited: bool) {
    match style {
        Style::Anthropic => {
            assert_eq!(
                v["type"], "error",
                "{label}: 外枠 type が error でない: {v}"
            );
            let err = v["error"]
                .as_object()
                .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
            // 429 だけは既存契約 (ratelimit_931) で code / param を持つ。
            let expected_keys = if rate_limited { 4 } else { 2 };
            assert_eq!(err.len(), expected_keys, "{label}: キー数が違う: {v}");
            if rate_limited {
                assert_eq!(v["error"]["code"], "rate_limit_exceeded", "{label}: {v}");
                assert!(v["error"]["param"].is_null(), "{label}: {v}");
            }
            assert!(
                v["error"]["type"].as_str().is_some_and(|s| !s.is_empty()),
                "{label}: error.type が空: {v}"
            );
            assert!(
                v["error"]["message"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "{label}: error.message が空: {v}"
            );
        }
        Style::OpenAi => {
            assert!(
                v.as_object().map(|o| o.len()) == Some(1),
                "{label}: 封筒は error 1 キー: {v}"
            );
            let err = v["error"]
                .as_object()
                .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
            assert_eq!(err.len(), 4, "{label}: キー集合が違う: {v}");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "{label}: error.message が空: {v}"
            );
            assert!(
                v["error"]["type"].as_str().is_some_and(|s| !s.is_empty()),
                "{label}: error.type が空: {v}"
            );
            assert!(err.get("param").is_some(), "{label}: param キーが無い: {v}");
            assert!(err.get("code").is_some(), "{label}: code キーが無い: {v}");
        }
        Style::Ollama => {
            assert!(
                v.as_object().map(|o| o.len()) == Some(1),
                "{label}: 封筒は error 1 キー: {v}"
            );
            assert!(
                v["error"].as_str().is_some_and(|s| !s.is_empty()),
                "{label}: error が非空文字列でない: {v}"
            );
        }
    }
}

fn assert_no_canary(resp: &Reply, label: &str) {
    let body = resp.text();
    let headers = resp.headers_text();
    for c in ALL_CANARIES {
        assert!(!body.contains(c), "{label}: 本文が秘密を反射: {body}");
        assert!(
            !headers.contains(c),
            "{label}: ヘッダが秘密を反射: {headers}"
        );
    }
    // サーバー自身の cwd が混入していないこと (内部パス漏洩の直接検査)。
    if let Ok(cwd) = std::env::current_dir() {
        let cwd = cwd.to_string_lossy().to_string();
        if !cwd.is_empty() {
            assert!(
                !body.contains(&cwd),
                "{label}: 内部 cwd が本文に漏れている: {body}"
            );
        }
    }
}

async fn run(ep: Endpoint, case: Case) -> Reply {
    let api_key = if case == Case::AuthFailure {
        Some(API_KEY)
    } else {
        None
    };
    let app = app(api_key);
    let body = request_body(ep, case);
    send(&app, build_request(ep, case, body)).await
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

#[tokio::test]
async fn error_envelope_parity_across_five_api_routes() {
    let mut checked = 0usize;

    for ep in ENDPOINTS {
        for case in CASES {
            let label = format!("{}/{}/{}", ep.uri(), case.label(), ep_style_label(ep));
            let resp = run(ep, case).await;

            assert_eq!(
                resp.status,
                case.expected_status(),
                "{label}: ステータス: {}",
                resp.text()
            );

            let ct = resp
                .headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();
            assert!(
                ct.starts_with("application/json"),
                "{label}: Content-Type が JSON でない: {ct:?}"
            );

            let json = resp.json();
            assert_envelope(ep.style(), &json, &label, false);
            assert_no_canary(&resp, &label);

            checked += 1;
        }
    }

    assert_eq!(
        checked,
        ENDPOINTS.len() * CASES.len(),
        "全セルを検査していない"
    );
}

fn ep_style_label(ep: Endpoint) -> &'static str {
    match ep.style() {
        Style::Anthropic => "anthropic",
        Style::OpenAi => "openai",
        Style::Ollama => "ollama",
    }
}

/// 認証失敗の詳細: x-api-key と Bearer のどちらでも同じ 401 封筒になる。
#[tokio::test]
async fn auth_failure_hides_credentials_on_every_route() {
    let app = app(Some(API_KEY));

    for ep in ENDPOINTS {
        for (name, header_name, header_value) in [
            ("x-api-key", "x-api-key", CANARY_XKEY.to_string()),
            ("bearer", "authorization", format!("Bearer {CANARY_BEARER}")),
        ] {
            let req = Request::builder()
                .method("POST")
                .uri(ep.uri())
                .header(header::CONTENT_TYPE, "application/json")
                .header(header_name, header_value)
                .body(Body::from(serde_json::to_vec(&ep.valid_body()).unwrap()))
                .unwrap();
            let resp = send(&app, req).await;
            let label = format!("{}/auth-{name}", ep.uri());
            assert_eq!(resp.status, StatusCode::UNAUTHORIZED, "{label}");
            assert_envelope(ep.style(), &resp.json(), &label, false);
            assert_no_canary(&resp, &label);
            let text = resp.text();
            assert!(
                !text.contains(CANARY_XKEY) && !text.contains(CANARY_BEARER),
                "{label}: 資格情報が反射: {text}"
            );
        }
    }
}

/// 有効リクエストは 5 経路すべて 200 になる (fixture の健全性確認)。
#[tokio::test]
async fn valid_requests_succeed_on_every_route() {
    let app = app(None);
    for ep in ENDPOINTS {
        let req = Request::builder()
            .method("POST")
            .uri(ep.uri())
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_vec(&ep.valid_body()).unwrap()))
            .unwrap();
        let resp = send(&app, req).await;
        assert_eq!(
            resp.status,
            StatusCode::OK,
            "{}/valid: {}",
            ep.uri(),
            resp.text()
        );
    }
}

/// 429 (レート制限) も経路ごとの封筒で返り、秘密を反射しない。
#[tokio::test]
async fn rate_limit_429_uses_native_envelope_and_hides_secrets() {
    for ep in ENDPOINTS {
        let app = app_with(
            None,
            RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
        );
        // 1 本目でバケットを消費する。
        let first = send(
            &app,
            Request::builder()
                .method("POST")
                .uri(ep.uri())
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_vec(&ep.valid_body()).unwrap()))
                .unwrap(),
        )
        .await;
        assert_eq!(first.status, StatusCode::OK, "{}/429 準備", ep.uri());

        let body = with_path_canaries(ep.valid_body());
        let req = Request::builder()
            .method("POST")
            .uri(format!("{}?api_key={}", ep.uri(), CANARY_QUERY))
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-api-key", CANARY_XKEY)
            .header("authorization", format!("Bearer {CANARY_BEARER}"))
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = send(&app, req).await;
        let label = format!("{}/429", ep.uri());
        assert_eq!(resp.status, StatusCode::TOO_MANY_REQUESTS, "{label}");
        assert_envelope(ep.style(), &resp.json(), &label, true);
        assert_no_canary(&resp, &label);
        let ra = resp
            .headers
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_else(|| panic!("{label}: Retry-After が無い"));
        assert!(
            ra.parse::<u64>().is_ok(),
            "{label}: Retry-After が整数でない: {ra:?}"
        );
    }
}

/// 503 (drain 中) も経路ごとの封筒で返り、秘密を反射しない。
#[tokio::test]
async fn drain_503_uses_native_envelope_and_hides_secrets() {
    for ep in ENDPOINTS {
        let state = state(None);
        state.scheduler.lifecycle().begin_drain();
        let app = denno_server::router_with_body_limit(
            state,
            CorsConfig::default(),
            RateLimiter::disabled(),
            BODY_LIMIT,
        );
        let body = with_path_canaries(ep.valid_body());
        let req = Request::builder()
            .method("POST")
            .uri(format!("{}?api_key={}", ep.uri(), CANARY_QUERY))
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-api-key", CANARY_XKEY)
            .header("authorization", format!("Bearer {CANARY_BEARER}"))
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = send(&app, req).await;
        let label = format!("{}/503", ep.uri());
        assert_eq!(resp.status, StatusCode::SERVICE_UNAVAILABLE, "{label}");
        assert_envelope(ep.style(), &resp.json(), &label, false);
        assert_no_canary(&resp, &label);
    }
}
