//! task 2509: ボディ上限の境界・空ボディ・不正 UTF-8 を Anthropic /
//! OpenAI / Ollama の 3 プロトコル横断で固定する。
//!
//! `body_limit_edge_1154.rs` / `body_limit_proto_edge_2249.rs` が上限ちょうど /
//! 上限 + 1 の受理・拒否と 413 封筒を扱っているのに対し、ここでは
//! **チャンク (Content-Length 無し) 経路** と **デコード失敗 (400)** を足し、
//! 3 プロトコルで応答ヘッダが揃うことを確かめる:
//!
//! - ボディ長 == 上限 は 200 (Content-Length 付き / 無しの両方)
//! - ボディ長 == 上限 + 1 は 413 (Content-Length 付き / 無しの両方)
//! - 空ボディは 413 ではなく 400 (JSON デコード失敗)
//! - 不正 UTF-8 byte 列も 413 ではなく 400
//! - 400 / 413 の応答ヘッダは 3 プロトコルで同一
//!   (`content-type: application/json` (charset 無し) /
//!   `x-content-type-options: nosniff` / `cache-control: no-store`)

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

/// 対象の 3 プロトコル (Anthropic / OpenAI / Ollama)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Messages,
    ChatCompletions,
    OllamaChat,
}

const ROUTES: [Route; 3] = [Route::Messages, Route::ChatCompletions, Route::OllamaChat];

impl Route {
    fn uri(self) -> &'static str {
        match self {
            Route::Messages => "/v1/messages",
            Route::ChatCompletions => "/v1/chat/completions",
            Route::OllamaChat => "/api/chat",
        }
    }

    /// 各経路の最小の有効リクエスト。`pad` は未知フィールドで埋める
    /// (serde は未知フィールドを無視するのでデシリアライズには影響しない)。
    fn body_json(self, pad: usize) -> Value {
        let padding = "a".repeat(pad);
        match self {
            Route::Messages | Route::ChatCompletions => json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "zz_pad_2509": padding,
            }),
            Route::OllamaChat => json!({
                "model": "denno-test",
                "stream": false,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0},
                "zz_pad_2509": padding,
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

fn post(uri: &str, body: Vec<u8>, content_length: Option<usize>) -> Request<Body> {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(n) = content_length {
        b = b.header(header::CONTENT_LENGTH, n);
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

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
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

/// 400 / 413 に共通で付くヘッダ。3 プロトコルで揃っていることを確かめる。
fn header_fingerprint(reply: &Reply) -> Vec<(&'static str, Option<String>)> {
    vec![
        (
            "content-type",
            reply.header("content-type").map(str::to_string),
        ),
        (
            "x-content-type-options",
            reply.header("x-content-type-options").map(str::to_string),
        ),
        (
            "cache-control",
            reply.header("cache-control").map(str::to_string),
        ),
    ]
}

fn assert_error_headers(reply: &Reply, route: &str) {
    assert_eq!(
        reply.header("content-type"),
        Some("application/json"),
        "{route}: エラー応答の content-type は charset 無しの application/json: {}",
        reply.text()
    );
    assert_eq!(
        reply.header("x-content-type-options"),
        Some("nosniff"),
        "{route}: nosniff が無い"
    );
    assert_eq!(
        reply.header("cache-control"),
        Some("no-store"),
        "{route}: 推論経路のエラーは no-store"
    );
}

// ---------------------------------------------------------------------------
// 境界: 上限ちょうど 200 / 上限 + 1 413 (Content-Length 有無の両方)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn exact_limit_ok_and_plus_one_413_on_all_protocols() {
    let limit = 4096;
    let app = app_with_body_limit(limit);
    for route in ROUTES {
        let body = route.exact_body(limit);
        assert_eq!(body.len(), limit, "{route:?}");

        // Content-Length 付き / 無し (チャンク) の両方で受理。
        for cl in [Some(limit), None] {
            let reply = send(&app, post(route.uri(), body.clone(), cl)).await;
            assert_eq!(
                reply.status,
                StatusCode::OK,
                "{route:?} (CL {cl:?}): ちょうど上限は受理される: {}",
                reply.text()
            );
        }

        // 1 byte 超過は Content-Length 付き / 無しの両方で 413。
        let mut over = body;
        over.push(b' ');
        assert_eq!(over.len(), limit + 1, "{route:?}");
        for cl in [Some(limit + 1), None] {
            let reply = send(&app, post(route.uri(), over.clone(), cl)).await;
            assert_eq!(
                reply.status,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{route:?} (CL {cl:?}): 上限 + 1 は 413: {}",
                reply.text()
            );
            assert_error_headers(&reply, route.uri());
            let v: Value = serde_json::from_slice(&reply.body)
                .unwrap_or_else(|e| panic!("{route:?}: 413 のボディが JSON でない ({e})"));
            // task 3844: 封筒は呼ばれた API 形式に一致する。
            let msg = if route.uri().starts_with("/api/") {
                assert!(v["error"].is_string(), "{route:?}: Ollama 封筒でない: {v}");
                v["error"].as_str().unwrap_or("").to_string()
            } else {
                assert_eq!(
                    v["error"]["type"], "invalid_request_error",
                    "{route:?}: error.type が違う: {v}"
                );
                v["error"]["message"].as_str().unwrap_or("").to_string()
            };
            assert!(
                msg.contains(&limit.to_string()),
                "{route:?}: メッセージに上限 ({limit}) が無い: {v}"
            );
        }
    }
}

/// チャンク経路 (Content-Length 無し) の大きなボディも同じ 413 ヘッダ。
#[tokio::test]
async fn chunked_oversized_body_is_413_with_same_headers() {
    let limit = 8192;
    let app = app_with_body_limit(limit);
    for route in ROUTES {
        let body = route.body_with_pad(256 * 1024);
        assert!(body.len() > limit, "{route:?}");
        let reply = send(&app, post(route.uri(), body, None)).await;
        assert_eq!(
            reply.status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{route:?}: チャンク経路の超過は 413: {}",
            reply.text()
        );
        assert_error_headers(&reply, route.uri());
    }
}

// ---------------------------------------------------------------------------
// 空ボディは 400 (413 ではない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_body_is_400_on_all_protocols() {
    let limit = 4096;
    let app = app_with_body_limit(limit);
    for route in ROUTES {
        for cl in [Some(0), None] {
            let reply = send(&app, post(route.uri(), Vec::new(), cl)).await;
            assert_eq!(
                reply.status,
                StatusCode::BAD_REQUEST,
                "{route:?} (CL {cl:?}): 空ボディは 400: {}",
                reply.text()
            );
            assert_error_headers(&reply, route.uri());
        }
    }
}

// ---------------------------------------------------------------------------
// 不正 UTF-8 も 400 (413 ではない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invalid_utf8_body_is_400_on_all_protocols() {
    let limit = 4096;
    let app = app_with_body_limit(limit);
    // 単独で現れない継続 byte と 0xFF は UTF-8 として不正。
    let bad = vec![0x7b, 0xff, 0xfe, 0x80, 0x7d];
    assert!(std::str::from_utf8(&bad).is_err());
    assert!(bad.len() < limit);
    for route in ROUTES {
        let reply = send(&app, post(route.uri(), bad.clone(), Some(bad.len()))).await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{route:?}: 不正 UTF-8 は 400: {}",
            reply.text()
        );
        assert_error_headers(&reply, route.uri());
    }
}

// ---------------------------------------------------------------------------
// ヘッダのプロトコル横断一致
// ---------------------------------------------------------------------------

/// (プロトコル名, 送ったフィールドの (名前, 値) 列)。
type Fingerprint = Option<(&'static str, Vec<(&'static str, Option<String>)>)>;

#[tokio::test]
async fn error_headers_are_identical_across_protocols() {
    let limit = 4096;
    let app = app_with_body_limit(limit);

    let mut over_fp: Fingerprint = None;
    let mut empty_fp: Fingerprint = None;
    let mut bad_fp: Fingerprint = None;

    for route in ROUTES {
        let mut over = route.exact_body(limit);
        over.push(b' ');
        let reply = send(&app, post(route.uri(), over, Some(limit + 1))).await;
        assert_eq!(reply.status, StatusCode::PAYLOAD_TOO_LARGE, "{route:?}");
        let fp = header_fingerprint(&reply);
        match &over_fp {
            None => over_fp = Some((route.uri(), fp)),
            Some((first, expected)) => assert_eq!(
                &fp,
                expected,
                "{}: 413 ヘッダが {first} と違う",
                route.uri()
            ),
        }

        let reply = send(&app, post(route.uri(), Vec::new(), Some(0))).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{route:?}");
        let fp = header_fingerprint(&reply);
        match &empty_fp {
            None => empty_fp = Some((route.uri(), fp)),
            Some((first, expected)) => assert_eq!(
                &fp,
                expected,
                "{}: 空ボディ 400 ヘッダが {first} と違う",
                route.uri()
            ),
        }

        let bad = vec![0x80, 0x81, 0x82];
        let reply = send(&app, post(route.uri(), bad.clone(), Some(bad.len()))).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{route:?}");
        let fp = header_fingerprint(&reply);
        match &bad_fp {
            None => bad_fp = Some((route.uri(), fp)),
            Some((first, expected)) => assert_eq!(
                &fp,
                expected,
                "{}: 不正 UTF-8 400 ヘッダが {first} と違う",
                route.uri()
            ),
        }
    }

    // 400 と 413 もヘッダは同一 (ステータスだけが違う)。
    let over_fp = over_fp.expect("413 の指紋が無い").1;
    let empty_fp = empty_fp.expect("空ボディ 400 の指紋が無い").1;
    let bad_fp = bad_fp.expect("不正 UTF-8 400 の指紋が無い").1;
    assert_eq!(over_fp, empty_fp, "413 と空ボディ 400 のヘッダが違う");
    assert_eq!(
        empty_fp, bad_fp,
        "空ボディ 400 と不正 UTF-8 400 のヘッダが違う"
    );
}
