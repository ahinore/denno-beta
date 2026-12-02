//! task 2249: ボディ上限 (413) の「上限ちょうど / 上限 + 1 / Content-Length
//! 無し」を Anthropic / OpenAI / Ollama の POST 経路すべてで突き合わせ、
//! 413 の JSON 封筒とセキュリティヘッダが経路に依らず同一であることを固定する。
//!
//! `body_limit_edge_1154.rs` が境界の受理・拒否そのものを固定しているのに対し、
//! ここでは **封筒の中身 (byte 一致)・キー集合・ヘッダ** を経路横断で比較する:
//!
//! - ボディ長 == 上限は受理 (200)、上限 + 1 は 413
//! - `Content-Length` 付き (早期判定) と無し (`DefaultBodyLimit` が読み込み中に
//!   打ち切る経路) の 413 本文が byte 一致する
//! - 413 本文は **同じ API 形式の中** で byte 一致する (Anthropic / OpenAI /
//!   Ollama で封筒の形は異なる。task 3844 で形式別になった)
//! - 413 にも `x-content-type-options: nosniff` / `cache-control: no-store` /
//!   `content-type: application/json` (charset 無し) が付く
//! - 許可オリジンの `Origin` 付き要求では 413 にも CORS ヘッダが付く
//!   (ボディ上限層が CORS 層の内側にあることの固定)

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

fn state() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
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

fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state(),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

/// 対象の POST 経路。Anthropic 2 / OpenAI 2 / Ollama 2。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Messages,
    CountTokens,
    ChatCompletions,
    Completions,
    OllamaChat,
    OllamaGenerate,
}

const ROUTES: [Route; 6] = [
    Route::Messages,
    Route::CountTokens,
    Route::ChatCompletions,
    Route::Completions,
    Route::OllamaChat,
    Route::OllamaGenerate,
];

impl Route {
    fn uri(self) -> &'static str {
        match self {
            Route::Messages => "/v1/messages",
            Route::CountTokens => "/v1/messages/count_tokens",
            Route::ChatCompletions => "/v1/chat/completions",
            Route::Completions => "/v1/completions",
            Route::OllamaChat => "/api/chat",
            Route::OllamaGenerate => "/api/generate",
        }
    }

    /// 各経路の最小の有効リクエスト。`pad` は未知フィールドで埋める
    /// (serde は未知フィールドを無視するのでデシリアライズには影響しない)。
    fn body_json(self, pad: usize) -> Value {
        let padding = "a".repeat(pad);
        match self {
            Route::Messages | Route::CountTokens => json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "zz_pad_2249": padding,
            }),
            Route::ChatCompletions => json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "zz_pad_2249": padding,
            }),
            Route::Completions => json!({
                "model": "denno-test",
                "prompt": "t0",
                "max_tokens": 4,
                "temperature": 0.0,
                "zz_pad_2249": padding,
            }),
            Route::OllamaChat => json!({
                "model": "denno-test",
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0},
                "zz_pad_2249": padding,
            }),
            Route::OllamaGenerate => json!({
                "model": "denno-test",
                "stream": false,
                "prompt": "t0",
                "options": {"temperature": 0.0},
                "zz_pad_2249": padding,
            }),
        }
    }

    fn body_with_pad(self, pad: usize) -> Vec<u8> {
        serde_json::to_vec(&self.body_json(pad)).unwrap()
    }

    /// シリアライズ長がちょうど `target` byte になるボディ。
    fn exact_body(self, target: usize) -> Vec<u8> {
        let mut pad = target;
        loop {
            let body = self.body_with_pad(pad);
            match body.len().cmp(&target) {
                std::cmp::Ordering::Equal => return body,
                std::cmp::Ordering::Less => pad += target - body.len(),
                std::cmp::Ordering::Greater => pad -= body.len() - target,
            }
        }
    }
}

fn post(
    uri: &str,
    body: Vec<u8>,
    content_length: Option<usize>,
    origin: Option<&str>,
) -> Request<Body> {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(n) = content_length {
        b = b.header(header::CONTENT_LENGTH, n);
    }
    if let Some(o) = origin {
        b = b.header(header::ORIGIN, o);
    }
    b.body(Body::from(body)).unwrap()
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

    fn content_type(&self) -> &str {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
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

fn assert_json_413(reply: &Reply, limit: usize, route: &str) {
    assert_eq!(
        reply.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "{route}: body = {}",
        reply.text()
    );
    assert_eq!(
        reply.content_type(),
        "application/json",
        "{route}: 413 の content-type は charset 無しの application/json: {}",
        reply.text()
    );
    let v: Value = serde_json::from_slice(&reply.body)
        .unwrap_or_else(|e| panic!("{route}: 413 のボディが JSON でない ({e})"));
    // task 3844: 封筒は呼ばれた API 形式に一致する。
    let msg = if route.starts_with("/api/") {
        let top: Vec<&str> = v
            .as_object()
            .unwrap_or_else(|| panic!("{route}: 413 がオブジェクトでない: {v}"))
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(top, ["error"], "{route}: Ollama 封筒のキー集合が違う: {v}");
        v["error"]
            .as_str()
            .unwrap_or_else(|| panic!("{route}: error が文字列でない: {v}"))
            .to_string()
    } else if route.starts_with("/v1/messages") {
        let top: Vec<&str> = v
            .as_object()
            .unwrap_or_else(|| panic!("{route}: 413 がオブジェクトでない: {v}"))
            .keys()
            .map(String::as_str)
            .collect();
        let mut top_sorted = top.clone();
        top_sorted.sort_unstable();
        assert_eq!(
            top_sorted,
            ["error", "type"],
            "{route}: Anthropic 封筒のキー集合が違う: {v}"
        );
        assert_eq!(v["type"], "error", "{route}: 封筒の形が違う: {v}");
        let err = v["error"]
            .as_object()
            .unwrap_or_else(|| panic!("{route}: error がオブジェクトでない: {v}"));
        let mut err_keys: Vec<&str> = err.keys().map(String::as_str).collect();
        err_keys.sort_unstable();
        assert_eq!(
            err_keys,
            ["message", "type"],
            "{route}: Anthropic error のキー集合が違う: {v}"
        );
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "{route}: error.type が違う: {v}"
        );
        v["error"]["message"].as_str().unwrap_or("").to_string()
    } else {
        let top: Vec<&str> = v
            .as_object()
            .unwrap_or_else(|| panic!("{route}: 413 がオブジェクトでない: {v}"))
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(top, ["error"], "{route}: OpenAI 封筒のキー集合が違う: {v}");
        let err = v["error"]
            .as_object()
            .unwrap_or_else(|| panic!("{route}: error がオブジェクトでない: {v}"));
        let mut err_keys: Vec<&str> = err.keys().map(String::as_str).collect();
        err_keys.sort_unstable();
        assert_eq!(
            err_keys,
            ["code", "message", "param", "type"],
            "{route}: OpenAI error のキー集合が違う: {v}"
        );
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "{route}: error.type が違う: {v}"
        );
        assert!(v["error"]["code"].is_null(), "{route}: code が null でない: {v}");
        assert!(v["error"]["param"].is_null(), "{route}: param が null でない: {v}");
        v["error"]["message"].as_str().unwrap_or("").to_string()
    };
    assert!(
        msg.contains(&limit.to_string()),
        "{route}: メッセージに実効上限 ({limit}) が無い: {msg}"
    );
}

/// 413 応答のヘッダ衛生 (全応答に付く層)。
fn assert_security_headers(reply: &Reply, route: &str) {
    let nosniff = reply
        .headers
        .get("x-content-type-options")
        .and_then(|v| v.to_str().ok());
    assert_eq!(nosniff, Some("nosniff"), "{route}: nosniff が無い");
    let cache = reply
        .headers
        .get(header::CACHE_CONTROL)
        .and_then(|v| v.to_str().ok());
    assert_eq!(
        cache,
        Some("no-store"),
        "{route}: 推論経路の 413 は no-store"
    );
}

// ---------------------------------------------------------------------------
// 上限ちょうど / 上限 + 1
// ---------------------------------------------------------------------------

#[tokio::test]
async fn exact_cap_is_accepted_and_cap_plus_one_is_413_on_all_protocols() {
    let limit = 4096;
    let app = app_with_body_limit(limit);
    for route in ROUTES {
        let body = route.exact_body(limit);
        assert_eq!(body.len(), limit, "{route:?}");

        // ちょうど上限: Content-Length 付き / 無しの両方で受理。
        for cl in [Some(limit), None] {
            let reply = send(&app, post(route.uri(), body.clone(), cl, None)).await;
            assert_eq!(
                reply.status,
                StatusCode::OK,
                "{route:?} (CL {cl:?}): ちょうど上限は受理: {}",
                reply.text()
            );
        }

        // 上限 + 1: Content-Length 付き / 無しの両方で 413。
        let mut over = body;
        over.push(b' ');
        for cl in [Some(limit + 1), None] {
            let reply = send(&app, post(route.uri(), over.clone(), cl, None)).await;
            assert_json_413(&reply, limit, route.uri());
        }
    }
}

// ---------------------------------------------------------------------------
// 封筒の経路横断一致
// ---------------------------------------------------------------------------

/// task 3844: 413 の本文は **同じ API 形式の中** で byte 一致し、早期判定
/// (Content-Length) と読み込み中打ち切り (Content-Length 無し) でも一致する。
/// 形式をまたぐと封筒の形が変わる (Anthropic / OpenAI / Ollama)。
#[tokio::test]
async fn payload_413_body_is_byte_identical_within_each_protocol() {
    let limit = 8192;
    let app = app_with_body_limit(limit);

    fn proto(uri: &str) -> &'static str {
        if uri.starts_with("/api/") {
            "ollama"
        } else if uri.starts_with("/v1/messages") {
            "anthropic"
        } else {
            "openai"
        }
    }

    let mut early: Vec<(&'static str, Vec<u8>)> = Vec::new();
    for route in ROUTES {
        let mut over = route.exact_body(limit);
        over.push(b' ');
        let reply = send(&app, post(route.uri(), over, Some(limit + 1), None)).await;
        assert_json_413(&reply, limit, route.uri());
        early.push((route.uri(), reply.body));
    }
    for (uri, body) in &early {
        let (first_uri, first_body) = early
            .iter()
            .find(|(u, _)| proto(u) == proto(uri))
            .expect("same-protocol reference");
        assert_eq!(
            body,
            first_body,
            "{uri}: 413 本文が同じ形式の {first_uri} と byte 一致しない: {}",
            String::from_utf8_lossy(body)
        );
    }

    // 経路ごとに大きく異なるボディ (チャンク読み込み中の打ち切り) でも、
    // 同じ経路の早期判定と同じ本文。
    for route in ROUTES {
        let big = route.body_with_pad(256 * 1024);
        assert!(big.len() > limit, "{route:?}");
        let reply = send(&app, post(route.uri(), big, None, None)).await;
        assert_json_413(&reply, limit, route.uri());
        let (_, expected) = early
            .iter()
            .find(|(u, _)| *u == route.uri())
            .expect("route reference");
        assert_eq!(
            &reply.body,
            expected,
            "{route:?}: Content-Length 無しの 413 本文が早期判定と一致しない: {}",
            reply.text()
        );
    }
}

/// Content-Length だけが上限を超える (実ボディは小さい) 場合も、
/// 読み込み前に同じ封筒で 413 になる。
#[tokio::test]
async fn declared_length_over_cap_is_413_with_same_envelope() {
    let limit = 4096;
    let app = app_with_body_limit(limit);

    let mut reference: std::collections::BTreeMap<&'static str, Vec<u8>> =
        std::collections::BTreeMap::new();
    for route in ROUTES {
        let small = route.body_with_pad(0);
        assert!(small.len() < limit, "{route:?}");
        let reply = send(&app, post(route.uri(), small, Some(limit + 1), None)).await;
        assert_json_413(&reply, limit, route.uri());
        let proto = if route.uri().starts_with("/api/") {
            "ollama"
        } else if route.uri().starts_with("/v1/messages") {
            "anthropic"
        } else {
            "openai"
        };
        match reference.get(proto) {
            None => {
                reference.insert(proto, reply.body);
            }
            Some(expected) => assert_eq!(
                &reply.body,
                expected,
                "{route:?}: 宣言長超過の 413 本文が同じ形式の他経路と違う: {}",
                reply.text()
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// 413 のヘッダ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn payload_413_carries_security_headers_on_all_protocols() {
    let limit = 4096;
    let app = app_with_body_limit(limit);
    for route in ROUTES {
        let mut over = route.exact_body(limit);
        over.push(b' ');
        let reply = send(&app, post(route.uri(), over, Some(limit + 1), None)).await;
        assert_json_413(&reply, limit, route.uri());
        assert_security_headers(&reply, route.uri());
    }
}

/// 許可オリジン (ループバック) の 413 にも CORS ヘッダが付く。
/// ボディ上限層が CORS 層の内側にあることの固定。
#[tokio::test]
async fn payload_413_keeps_cors_headers_for_allowed_origin() {
    let limit = 4096;
    let app = app_with_body_limit(limit);
    let origin = "http://localhost:5173";
    for route in ROUTES {
        let mut over = route.exact_body(limit);
        over.push(b' ');
        let reply = send(&app, post(route.uri(), over, Some(limit + 1), Some(origin))).await;
        assert_json_413(&reply, limit, route.uri());
        assert_security_headers(&reply, route.uri());
        assert_eq!(
            reply
                .headers
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some(origin),
            "{route:?}: 413 に Allow-Origin が無い"
        );
        assert_eq!(
            reply
                .headers
                .get(header::VARY)
                .and_then(|v| v.to_str().ok()),
            Some("Origin"),
            "{route:?}: 413 に Vary: Origin が無い"
        );
    }
}
