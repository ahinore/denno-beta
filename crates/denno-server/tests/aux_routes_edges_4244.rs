//! task 4244: `denno-server` の補助 (非チャット) 経路の端入力とステータス契約。
//!
//! 対象は「生成しない」経路すべて:
//!   OpenAI:    GET /v1/models, GET /v1/models/:id,
//!              GET /v1/cache/stats, DELETE /v1/cache,
//!              POST /v1/embeddings (501), POST /v1/responses (501)
//!   Anthropic: POST /v1/messages/count_tokens
//!   Ollama:    GET /api/tags, GET /api/version, POST /api/show, GET /api/ps,
//!              POST /api/embed (未実装 = 404)
//!
//! 固定する内容:
//!   - 未知モデル ID / パーセントエンコード・トラバーサル風 ID は 4xx (500 にしない)
//!   - 空 / null / 過大ペイロードは 400 / 413 (500 にしない)
//!   - 未対応メソッドは 405、不正 JSON は 400
//!   - エラー封筒はプロトコルごとに一貫した形
//!     (OpenAI = {"error":{message,type,param,code}} / Anthropic = {"type":"error","error":{...}}
//!      / Ollama = {"error":"..."}、404・405 は既存契約どおり OpenAI 形)
//!   - 内部ファイルシステムパス・スタックトレース・panic 文言を反射しない
//!
//! dummy モデル + `tower::oneshot` の in-process。実モデル・ループバック・GPU を
//! 一切使わない (CPU-only)。
#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    app_with_body_limit(16 * 1024 * 1024)
}

fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

struct Reply {
    status: StatusCode,
    content_type: String,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("JSON でない ({}): {:?} ({e})", self.status, self.text()))
    }

    fn assert_json(&self, label: &str) -> Value {
        assert!(
            self.content_type
                .to_ascii_lowercase()
                .starts_with("application/json"),
            "{label}: Content-Type が JSON でない: {:?}",
            self.content_type
        );
        self.json()
    }

    /// 想定外の 5xx / panic / 内部パス / スタックトレースを反射していないこと。
    ///
    /// 501 Not Implemented は「未実装経路」の設計された応答なので許容する
    /// (500 / 502 / 503 / 504 などは失敗)。
    fn assert_clean(&self, label: &str) {
        let code = self.status.as_u16();
        assert!(
            code < 500 || code == 501,
            "{label}: 想定外の 5xx を返した: {} {}",
            self.status,
            self.text()
        );
        let body = self.text();
        let lower = body.to_ascii_lowercase();
        for canary in [
            "panicked",
            "rust_backtrace",
            "stack backtrace",
            "backtrace:",
            "thread '",
            "/work/",
            "denno-dev5",
            ".rs:",
            "src/",
            "c:\\",
            "no such file or directory",
        ] {
            assert!(
                !lower.contains(canary),
                "{label}: 内部情報らしき文字列 {canary:?} を反射している: {body}"
            );
        }
    }
}

async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    Reply {
        status,
        content_type,
        body,
    }
}

async fn request(app: &Router, method: &str, uri: &str) -> Reply {
    send(
        app,
        Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap(),
    )
    .await
}

async fn get(app: &Router, uri: &str) -> Reply {
    request(app, "GET", uri).await
}

async fn post_raw(app: &Router, uri: &str, body: &[u8]) -> Reply {
    send(
        app,
        Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_vec()))
            .unwrap(),
    )
    .await
}

async fn post_json(app: &Router, uri: &str, body: &Value) -> Reply {
    post_raw(app, uri, body.to_string().as_bytes()).await
}

// ---------------------------------------------------------------------------
// 封筒の形 (プロトコル別)
// ---------------------------------------------------------------------------

/// OpenAI 4 キー封筒。404 / 405 もこの形 (既存契約 `error_404_405_matrix_2519`)。
fn assert_openai_envelope(r: &Reply, label: &str) -> Value {
    let v = r.assert_json(label);
    let err = v["error"]
        .as_object()
        .unwrap_or_else(|| panic!("{label}: error がオブジェクトでない: {v}"));
    for key in ["message", "type", "param", "code"] {
        assert!(err.contains_key(key), "{label}: {key} が無い: {v}");
    }
    assert!(
        err["message"]
            .as_str()
            .map(|s| !s.is_empty())
            .unwrap_or(false),
        "{label}: message が空 / 文字列でない: {v}"
    );
    v
}

/// Anthropic 封筒: {"type":"error","error":{"type":...,"message":...}}。
fn assert_anthropic_envelope(r: &Reply, label: &str) -> Value {
    let v = r.assert_json(label);
    assert_eq!(v["type"], "error", "{label}: type: {v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .map(|s| !s.is_empty())
            .unwrap_or(false),
        "{label}: message が空 / 文字列でない: {v}"
    );
    assert!(v["error"]["type"].is_string(), "{label}: error.type: {v}");
    v
}

/// Ollama 封筒: {"error":"..."}。
fn assert_ollama_envelope(r: &Reply, label: &str) -> Value {
    let v = r.assert_json(label);
    assert!(
        v["error"].as_str().map(|s| !s.is_empty()).unwrap_or(false),
        "{label}: error が空 / 文字列でない: {v}"
    );
    v
}

// ---------------------------------------------------------------------------
// 1. 未知モデル ID
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_model_ids_are_404_with_protocol_envelopes() {
    let app = app();

    // OpenAI: /v1/models/:id
    for id in ["nope", "denno-test-2", "Qwen/Unknown"] {
        let r = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{id}: {}", r.text());
        let v = assert_openai_envelope(&r, id);
        assert_eq!(v["error"]["type"], "invalid_request_error", "{id}: {v}");
        r.assert_clean(id);
    }

    // Anthropic: count_tokens
    let body = json!({
        "model": "no-such-model",
        "messages": [{"role": "user", "content": "t0"}],
    });
    let r = post_json(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!(
        r.status,
        StatusCode::NOT_FOUND,
        "count_tokens: {}",
        r.text()
    );
    assert_anthropic_envelope(&r, "count_tokens unknown model");
    r.assert_clean("count_tokens unknown model");

    // Ollama: /api/show
    for body in [
        json!({"model": "no-such-model"}),
        json!({"name": "no-such-model"}),
    ] {
        let r = post_json(&app, "/api/show", &body).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{body}: {}", r.text());
        assert_ollama_envelope(&r, "show unknown model");
        r.assert_clean("show unknown model");
    }
}

#[tokio::test]
async fn known_model_aliases_still_resolve() {
    let app = app();
    // canonical 名。
    let r = get(&app, "/v1/models/denno-test").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_eq!(r.json()["id"], "denno-test");

    // 登録別名 (`model_id`) をパーセントエンコードしたスラッシュで渡しても 200。
    let r = get(&app, "/v1/models/Qwen%2FQwen2.5-0.5B-Instruct").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert_eq!(r.json()["id"], "denno-test");
}

// ---------------------------------------------------------------------------
// 2. パーセントエンコード / トラバーサル風 ID
// ---------------------------------------------------------------------------

#[tokio::test]
async fn traversal_like_model_ids_never_500_or_leak() {
    let app = app();

    // エンコードされた `..` / `/` / NUL を含む ID。どれも 404 (既知モデルに化けない)。
    let ids = [
        "..%2F..%2Fetc%2Fpasswd",
        "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        "..%5C..%5Cwindows%5Cwin.ini",
        "%2Fetc%2Fpasswd",
        "%00",
        "a%00b",
        ".%2E",
        "%2E%2E",
        "%7B%22x%22%3A1%7D",
    ];
    for id in ids {
        let r = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{id}: {}", r.text());
        assert_openai_envelope(&r, id);
        r.assert_clean(id);
        // 既知モデルに化けて本文を返していないこと。
        assert_ne!(r.status, StatusCode::OK, "{id}: 200 になった");
    }

    // 実スラッシュのトラバーサルはルータに一致せず 404 unknown_route。
    for uri in [
        "/v1/models/../../etc/passwd",
        "/v1/models/%2e%2e/%2e%2e/etc/passwd",
        "/api/show/../../etc/passwd",
    ] {
        let r = get(&app, uri).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{uri}: {}", r.text());
        assert_openai_envelope(&r, uri);
        r.assert_clean(uri);
    }

    // 不正 UTF-8 のパーセント表記は 400 の OpenAI 封筒 (text/plain にしない)。
    for id in ["%FF", "%C0%AF", "%80"] {
        let r = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{id}: {}", r.text());
        assert_openai_envelope(&r, id);
        r.assert_clean(id);
    }

    // Ollama: show の model フィールドにトラバーサル風の文字列。
    for model in [
        "../../etc/passwd",
        "..%2F..%2Fetc%2Fpasswd",
        "/etc/passwd",
        "%00",
        "\u{0}",
    ] {
        let r = post_json(&app, "/api/show", &json!({"model": model})).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{model:?}: {}", r.text());
        assert_ollama_envelope(&r, "show traversal");
        r.assert_clean("show traversal");
    }
}

// ---------------------------------------------------------------------------
// 3. 空 / null / 過大ペイロード
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_and_null_payloads_are_400() {
    let app = app();

    // Ollama /api/show: 空ボディ / null / 配列 / 空オブジェクト / 空 model は 400。
    for (label, body) in [
        ("empty", b"".to_vec()),
        ("null", b"null".to_vec()),
        ("array", b"[]".to_vec()),
        ("object-empty", b"{}".to_vec()),
        ("empty-string", br#"{"model":""}"#.to_vec()),
        ("null-model", br#"{"model":null}"#.to_vec()),
        ("whitespace-model", br#"{"model":"   "}"#.to_vec()),
    ] {
        let r = post_raw(&app, "/api/show", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text());
        assert_ollama_envelope(&r, label);
        r.assert_clean(label);
    }

    // Anthropic count_tokens: 空ボディ / null / 空 messages は 400。
    for (label, body) in [
        ("empty", b"".to_vec()),
        ("null", b"null".to_vec()),
        ("no-messages", br#"{"model":"denno-test"}"#.to_vec()),
        (
            "empty-messages",
            br#"{"model":"denno-test","messages":[]}"#.to_vec(),
        ),
    ] {
        let r = post_raw(&app, "/v1/messages/count_tokens", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{label}: {}", r.text());
        assert_anthropic_envelope(&r, label);
        r.assert_clean(label);
    }
}

#[tokio::test]
async fn oversized_payloads_are_413_with_protocol_envelope() {
    let app = app_with_body_limit(1024);

    // 1 MiB の本文。上限 1024 を明確に超える。
    let huge = "x".repeat(1024 * 1024);

    // Ollama: 413 は {"error": "..."}。
    let body = json!({"model": "denno-test", "pad": huge}).to_string();
    let r = post_raw(&app, "/api/show", body.as_bytes()).await;
    assert_eq!(
        r.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "show: {}",
        r.text()
    );
    assert_ollama_envelope(&r, "show oversized");
    r.assert_clean("show oversized");

    // Anthropic: 413 は {"type":"error","error":{...}}。
    let body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": huge}],
    })
    .to_string();
    let r = post_raw(&app, "/v1/messages/count_tokens", body.as_bytes()).await;
    assert_eq!(
        r.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "count_tokens: {}",
        r.text()
    );
    assert_anthropic_envelope(&r, "count_tokens oversized");
    r.assert_clean("count_tokens oversized");
}

#[tokio::test]
async fn oversized_openai_fallback_route_is_413_or_501_never_500() {
    // 未実装経路は本文を読まないので 501 のまま。ボディ上限を早期判定できる
    // よう Content-Length を明示した要求は 413 になる。どちらも 5xx にしない。
    let app = app_with_body_limit(1024);
    let huge = "x".repeat(1024 * 1024);
    let body = json!({"model": "denno-test", "input": huge}).to_string();

    let r = send(
        &app,
        Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, body.len().to_string())
            .body(Body::from(body.clone().into_bytes()))
            .unwrap(),
    )
    .await;
    assert_eq!(
        r.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "embeddings oversized: {}",
        r.text()
    );
    assert_openai_envelope(&r, "embeddings oversized");
    r.assert_clean("embeddings oversized");
}

// ---------------------------------------------------------------------------
// 4. 未対応メソッド (405)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wrong_methods_on_aux_routes_are_405() {
    let app = app();
    let cases: &[(&str, &str)] = &[
        ("GET", "/v1/messages/count_tokens"),
        ("PUT", "/v1/messages/count_tokens"),
        ("POST", "/v1/cache/stats"),
        ("POST", "/v1/models"),
        ("DELETE", "/v1/models"),
        ("DELETE", "/v1/models/denno-test"),
        ("POST", "/api/version"),
        ("POST", "/api/tags"),
        ("DELETE", "/api/tags"),
        ("GET", "/api/show"),
        ("POST", "/api/ps"),
        ("DELETE", "/api/ps"),
    ];
    for (method, uri) in cases {
        let r = request(&app, method, uri).await;
        assert_eq!(
            r.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {uri}: {}",
            r.text()
        );
        // 404 / 405 の封筒は既存契約どおり OpenAI 4 キー形。
        assert_openai_envelope(&r, &format!("{method} {uri}"));
        r.assert_clean(&format!("{method} {uri}"));
    }
}

// ---------------------------------------------------------------------------
// 5. 不正 JSON (400)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_json_is_400_not_500() {
    let app = app();

    for body in [
        b"{not json".to_vec(),
        b"{\"model\":}".to_vec(),
        b"{\"model\":\"unterminated".to_vec(),
        b"\x00\x01\x02".to_vec(),
        b"{\"model\": 1e999}".to_vec(),
    ] {
        // Ollama /api/show
        let r = post_raw(&app, "/api/show", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "show: {}", r.text());
        assert_ollama_envelope(&r, "show malformed");
        r.assert_clean("show malformed");

        // Anthropic count_tokens
        let r = post_raw(&app, "/v1/messages/count_tokens", &body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "count_tokens: {}",
            r.text()
        );
        assert_anthropic_envelope(&r, "count_tokens malformed");
        r.assert_clean("count_tokens malformed");
    }
}

// ---------------------------------------------------------------------------
// 6. 未実装 / 未知の補助経路
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unimplemented_and_unknown_aux_routes_have_json_envelopes() {
    let app = app();

    // 既知だが未実装の OpenAI 経路は 501 (メソッド不問)。
    for method in ["GET", "POST"] {
        for uri in ["/v1/embeddings", "/v1/embeddings/", "/v1/responses"] {
            let r = request(&app, method, uri).await;
            assert_eq!(
                r.status,
                StatusCode::NOT_IMPLEMENTED,
                "{method} {uri}: {}",
                r.text()
            );
            let v = assert_openai_envelope(&r, uri);
            assert_eq!(v["error"]["code"], "not_implemented", "{uri}: {v}");
            r.assert_clean(uri);
        }
    }

    // Ollama の未実装補助経路は未知経路 = 404 (OpenAI 4 キー封筒)。
    for method in ["GET", "POST"] {
        for uri in ["/api/embed", "/api/pull", "/api/push", "/api/create"] {
            let r = request(&app, method, uri).await;
            assert_eq!(
                r.status,
                StatusCode::NOT_FOUND,
                "{method} {uri}: {}",
                r.text()
            );
            assert_openai_envelope(&r, &format!("{method} {uri}"));
            r.assert_clean(&format!("{method} {uri}"));
        }
    }
}

// ---------------------------------------------------------------------------
// 7. 端入力の掃引: どの補助経路も 5xx / panic に落ちない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn aux_routes_never_500_on_hostile_inputs() {
    let app = app();

    let bodies: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\"str\"".to_vec(),
        b"0".to_vec(),
        b"true".to_vec(),
        b"{}".to_vec(),
        b"{not json".to_vec(),
        b"{\"model\":123}".to_vec(),
        b"{\"model\":[\"denno-test\"]}".to_vec(),
        b"{\"model\":{\"x\":1}}".to_vec(),
        b"{\"model\":\"\\u0000bad\"}".to_vec(),
        json!({"model": "🙂", "messages": [{"role": "user", "content": "🚀"}]})
            .to_string()
            .into_bytes(),
        vec![b'x'; 100_000],
    ];

    for uri in ["/api/show", "/v1/messages/count_tokens"] {
        for (i, body) in bodies.iter().enumerate() {
            let r = post_raw(&app, uri, body).await;
            r.assert_clean(&format!("POST {uri} case {i}"));
            // エラー時は必ず JSON 封筒。
            if r.status.is_client_error() {
                assert!(
                    r.content_type
                        .to_ascii_lowercase()
                        .starts_with("application/json"),
                    "POST {uri} case {i}: 4xx が JSON でない: {:?}",
                    r.content_type
                );
            }
        }
    }

    // GET 系: 未知クエリ・不正クエリ・深いパスでも 5xx にしない。
    for uri in [
        "/health?probe=1",
        "/ready?x=%FF",
        "/metrics?all=1",
        "/v1/models?limit=abc",
        "/v1/models/denno-test?x=%FF",
        "/v1/cache/stats?all=1",
        "/api/tags?x=1",
        "/api/version?x=%FF",
        "/api/ps?x=1",
        "/api/ps?",
        "/v1/models/%2e%2e?x=1",
    ] {
        let r = get(&app, uri).await;
        r.assert_clean(uri);
    }
}

// ---------------------------------------------------------------------------
// 8. 資格情報・過大ラベルの反射 (リーク防止)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn credential_tokens_in_aux_errors_are_redacted() {
    let app = app();

    // model ラベルに資格情報形の文字列。404 本文でそのまま反射しないこと。
    let token = "sk-live-1234567890abcdef";
    let r = get(&app, &format!("/v1/models/{token}")).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.text());
    let body = r.text();
    assert!(
        !body.contains(token),
        "model ラベルが資格情報を反射: {body}"
    );
    assert!(body.contains("<redacted>"), "伏せ字が無い: {body}");
    r.assert_clean("credential model label");

    // Ollama show の model フィールド。
    let r = post_json(&app, "/api/show", &json!({"model": token})).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.text());
    let body = r.text();
    assert!(!body.contains(token), "show が資格情報を反射: {body}");
    assert!(body.contains("<redacted>"), "伏せ字が無い: {body}");

    // 未知経路の 404 パスに資格情報。message は path を反射するので伏せる。
    let r = get(&app, &format!("/v1/nope/{token}")).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.text());
    let body = r.text();
    assert!(!body.contains(token), "404 パスが資格情報を反射: {body}");
    assert!(body.contains("<redacted>"), "伏せ字が無い: {body}");
}

#[tokio::test]
async fn oversized_model_labels_are_truncated_not_echoed_in_full() {
    let app = app();
    // URI 長の上限 (http crate) に収まる範囲で、ラベル上限 64 を大きく超える長さ。
    let long_id = "m".repeat(20_000);
    let long_model = "m".repeat(100_000);

    // /v1/models/:id の 404 message は 64 文字 + "..." に切られる。
    let r = get(&app, &format!("/v1/models/{long_id}")).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.status);
    assert!(
        r.body.len() < 4096,
        "404 本文が長大なラベルをそのまま返した: {} bytes",
        r.body.len()
    );
    r.assert_clean("long model id");

    // /api/show の 404 も同様。
    let r = post_json(&app, "/api/show", &json!({"model": long_model})).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.status);
    assert!(
        r.body.len() < 4096,
        "show 本文が長大なラベルをそのまま返した: {} bytes",
        r.body.len()
    );
    r.assert_clean("long show model");
}

#[tokio::test]
async fn deeply_nested_json_is_400_not_500() {
    let app = app();
    // serde_json の再帰上限を超える深い配列。パースエラー = 400 (500/panic にしない)。
    let mut nested = String::new();
    for _ in 0..512 {
        nested.push('[');
    }
    nested.push_str("\"denno-test\"");
    for _ in 0..512 {
        nested.push(']');
    }
    let body = format!("{{\"model\":{nested}}}");

    for uri in ["/api/show", "/v1/messages/count_tokens"] {
        let r = post_raw(&app, uri, body.as_bytes()).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{uri}: {}", r.text());
        r.assert_clean(uri);
    }
}

// ---------------------------------------------------------------------------
// 9. 空パスセグメント / 深いパスでも 500 にしない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn odd_paths_on_aux_surface_never_500() {
    let app = app();
    for uri in [
        "/v1/models/",
        "/v1/models//",
        "/v1//models",
        "/v1/cache/stats/",
        "/v1/cache//stats",
        "/api//tags",
        "/api/version/",
        "/api/show/",
        "/api/ps/",
        "/v1/embeddings//",
        "/v1/embeddings/extra",
    ] {
        let r = get(&app, uri).await;
        r.assert_clean(uri);
        assert!(
            r.status.is_client_error(),
            "{uri}: 4xx でない: {} {}",
            r.status,
            r.text()
        );
    }
}
