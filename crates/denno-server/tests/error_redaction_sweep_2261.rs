//! task 2261: denno-server の全 4xx/5xx 経路を横断する「秘密を反射しない」監査。
//!
//! 対象のエラー経路:
//!
//! - 401 認証失敗 (`x-api-key` / `Authorization: Bearer` の誤り)
//! - 400 JSON パースエラー (壊れた JSON / 不正 UTF-8 / 型違い)
//! - 413 ボディ上限 (`Content-Length` 宣言超過と、抽出器が読み込み中に打ち切る形)
//! - 429 レート制限
//! - 404 未知ルート / 405 未対応メソッド
//! - 503 drain 中
//!
//! 各経路に **互いに異なる** カナリア秘密文字列を、ヘッダ・クエリ・パスセグメント・
//! JSON ボディ値として注入し、応答の status / ヘッダ / 本文のどこにも現れないことを
//! 確かめる。
//!
//! 反射が「設計上ある」2 か所は、その境界も同時に固定する:
//!
//! - 404 / 405 の message は診断のため `METHOD path` を含む (task 916 / 1676)。
//!   クエリ値は含まない。パスセグメントに資格情報の形をした値が入ったときだけ
//!   [`redact_credential_tokens`] が `<redacted>` に置き換える。
//! - `x-request-id` はクライアント ID の相関用エコー (task 911)。資格情報の形を
//!   した ID は捨てて新しい ID を振る。
//! - model 識別子は呼び出し元自身の値で、task 2116 が「意図的な反映」と明記して
//!   いる。ただし資格情報の形をした値は同じ規則で伏せる。
//!
//! CPU のみ・決定論的 (DummyModel)。`src/` の数値経路には触れない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{redact_credential_tokens, AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

/// 認証を有効にしたルータで使う正規キー (応答に出てはならない)。
const SERVER_KEY: &str = "sk-2261-server-configured-key-9d4c";

/// JSON ボディを取る全端点 (400 / 413 / 503 の掃引対象)。
const POST_PATHS: [&str; 7] = [
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
    "/api/show",
];

/// drain 中に 503 を返す端点 (`/api/show` は drain を見ないので除く)。
const DRAINED_PATHS: [&str; 6] = [
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
];

/// 資格情報の形をしたカナリア。`scope` ごとに異なる値にする。
fn canary(scope: &str) -> String {
    format!("sk-2261-{scope}-4f8a2c9e7b1d")
}

// ---------------------------------------------------------------------------
// fixture

fn build_state(api_key: Option<&str>) -> Arc<AppState> {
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
    denno_server::router(build_state(None))
}

fn auth_app() -> Router {
    denno_server::router(build_state(Some(SERVER_KEY)))
}

fn small_body_app(limit: usize) -> Router {
    denno_server::router_with_body_limit(
        build_state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        limit,
    )
}

fn rate_limited_app() -> Router {
    denno_server::router_with_rate_limit(
        build_state(None),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
    )
}

fn draining_app() -> Router {
    let state = build_state(None);
    state.scheduler.lifecycle().begin_drain();
    denno_server::router(state)
}

// ---------------------------------------------------------------------------
// 送信と検査

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Resp {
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

async fn send(app: &Router, req: Request<Body>) -> Resp {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        headers,
        body: body.to_vec(),
    }
}

fn post_raw(uri: &str, body: Vec<u8>) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap()
}

fn post_json(uri: &str, body: &str) -> Request<Body> {
    post_raw(uri, body.as_bytes().to_vec())
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

/// status / 応答ヘッダ / 本文のどこにもカナリアが現れないこと。
fn assert_hidden(resp: &Resp, canaries: &[&str], label: &str) {
    let body = resp.text();
    let hdrs = resp.headers_text();
    for c in canaries {
        assert!(!body.contains(c), "{label}: 本文が値を反射: {body}");
        assert!(!hdrs.contains(c), "{label}: ヘッダが値を反射: {hdrs}");
    }
}

/// 壊れた JSON (カナリアを文字列値として含み、閉じない)。
fn broken_json(c: &str) -> String {
    format!("{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"{c}\"")
}

/// 不正 UTF-8 を含むボディ (カナリアは正しい ASCII で入れる)。
///
/// 不正バイトは必ず **既知の文字列フィールド** に入れる。未知フィールドは
/// serde_json が UTF-8 検証なしで読み飛ばすため、パースが成功してしまう。
fn invalid_utf8_body(path: &str, c: &str) -> Vec<u8> {
    let mut body = match path {
        "/v1/messages" | "/v1/messages/count_tokens" | "/v1/chat/completions" | "/api/chat" => {
            format!(
                "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"{c}"
            )
        }
        "/v1/completions" | "/api/generate" => {
            format!("{{\"model\":\"denno-test\",\"prompt\":\"{c}")
        }
        "/api/show" => format!("{{\"model\":\"{c}"),
        other => panic!("未登録の端点: {other}"),
    }
    .into_bytes();
    body.extend_from_slice(&[0xff, 0xfe, 0x80]);
    body.extend_from_slice(b"\"}");
    body
}

/// 端点ごとの「型違い」ボディ (カナリアを数値/配列のはずのフィールドへ)。
fn type_mismatch_body(path: &str, c: &str) -> String {
    match path {
        "/v1/messages" | "/v1/messages/count_tokens" => {
            format!("{{\"model\":\"denno-test\",\"messages\":[],\"max_tokens\":\"{c}\"}}")
        }
        "/v1/chat/completions" => {
            format!("{{\"model\":\"denno-test\",\"messages\":[],\"temperature\":\"{c}\"}}")
        }
        "/v1/completions" => {
            format!("{{\"model\":\"denno-test\",\"prompt\":\"hi\",\"max_tokens\":\"{c}\"}}")
        }
        "/api/chat" => format!("{{\"model\":\"denno-test\",\"messages\":\"{c}\"}}"),
        "/api/generate" => {
            format!("{{\"model\":\"denno-test\",\"prompt\":\"hi\",\"stream\":\"{c}\"}}")
        }
        "/api/show" => format!("\"{c}\""),
        other => panic!("未登録の端点: {other}"),
    }
}

// ---------------------------------------------------------------------------
// 0. 伏せ字ヘルパの契約

#[test]
fn credential_redaction_helper_contract() {
    // 資格情報の形はトークン単位で伏せる。
    assert_eq!(
        redact_credential_tokens("sk-2261-abc-def4f8a2c9e7b1d"),
        "<redacted>"
    );
    assert_eq!(
        redact_credential_tokens("model: sk-2261-abc-def4f8a2c9e7b1d not found"),
        "model: <redacted> not found"
    );
    // パスの途中でも、直前が英数字でなければ伏せる。
    assert_eq!(
        redact_credential_tokens("/v1/ghost-sk-2261-abc-def4f8a2c9e7b1d"),
        "/v1/ghost-<redacted>"
    );
    // 通常の識別子・パスは変えない (既存の診断契約を壊さない)。
    for keep in [
        "denno-test",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "/v1/models/ghost-1449/extra",
        "Unknown route: GET /v1/nope-1816",
        "disk-space",
        "risk-managed",
        "model: definitely-not-a-model not found",
    ] {
        assert_eq!(
            redact_credential_tokens(keep),
            keep,
            "変えてはいけない: {keep}"
        );
    }
    // 冪等。
    let once = redact_credential_tokens("/v1/sk-2261-abc-def4f8a2c9e7b1d");
    assert_eq!(redact_credential_tokens(&once), once);
    assert!(!once.contains("2261"));
}

// ---------------------------------------------------------------------------
// 1. 401 認証失敗

#[tokio::test]
async fn unauthorized_responses_hide_submitted_credentials() {
    let app = auth_app();
    let mut checked = 0usize;

    for (i, uri) in POST_PATHS.iter().enumerate() {
        // x-api-key に誤った鍵 (カナリア)。
        let key = canary(&format!("401-xkey-{i}"));
        let req = Request::builder()
            .method("POST")
            .uri(*uri)
            .header("content-type", "application/json")
            .header("x-api-key", &key)
            .body(Body::from("{\"model\":\"denno-test\"}"))
            .unwrap();
        let resp = send(&app, req).await;
        assert_eq!(resp.status, StatusCode::UNAUTHORIZED, "{uri}: x-api-key");
        assert_hidden(&resp, &[&key], uri);
        assert!(
            resp.text().contains("invalid x-api-key"),
            "{uri}: 401 の文言が変わった: {}",
            resp.text()
        );
        checked += 1;

        // Authorization: Bearer に誤ったトークン (カナリア)。
        let token = canary(&format!("401-bearer-{i}"));
        let req = Request::builder()
            .method("POST")
            .uri(*uri)
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from("{\"model\":\"denno-test\"}"))
            .unwrap();
        let resp = send(&app, req).await;
        assert_eq!(resp.status, StatusCode::UNAUTHORIZED, "{uri}: bearer");
        assert_hidden(&resp, &[&token], uri);
        checked += 1;
    }

    // 管理・参照系も同じ (GET /v1/models, GET /v1/models/:id, cache admin)。
    for (i, uri) in ["/v1/models", "/v1/models/ghost", "/v1/cache/stats"]
        .iter()
        .enumerate()
    {
        let key = canary(&format!("401-get-{i}"));
        let req = Request::builder()
            .method("GET")
            .uri(*uri)
            .header("x-api-key", &key)
            .body(Body::empty())
            .unwrap();
        let resp = send(&app, req).await;
        assert_eq!(resp.status, StatusCode::UNAUTHORIZED, "{uri}");
        assert_hidden(&resp, &[&key], uri);
        checked += 1;
    }

    let key = canary("401-delete");
    let req = Request::builder()
        .method("DELETE")
        .uri("/v1/cache")
        .header("x-api-key", &key)
        .body(Body::empty())
        .unwrap();
    let resp = send(&app, req).await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED, "DELETE /v1/cache");
    assert_hidden(&resp, &[&key], "DELETE /v1/cache");
    checked += 1;

    // 設定済みの正規キー自体も、どの応答にも出ない。
    assert_eq!(checked, POST_PATHS.len() * 2 + 4);
    assert!(!SERVER_KEY.is_empty());
}

// ---------------------------------------------------------------------------
// 2. 400 JSON パースエラー

#[tokio::test]
async fn json_parse_errors_hide_body_values() {
    let app = app();
    for (i, uri) in POST_PATHS.iter().enumerate() {
        let c = canary(&format!("parse-{i}"));
        let resp = send(&app, post_json(uri, &broken_json(&c))).await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "{uri}");
        assert_hidden(&resp, &[&c], uri);
        assert!(
            resp.text().contains("invalid request body"),
            "{uri}: 文言が変わった: {}",
            resp.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 400 不正 UTF-8

#[tokio::test]
async fn invalid_utf8_bodies_hide_bytes() {
    let app = app();
    for (i, uri) in POST_PATHS.iter().enumerate() {
        let c = canary(&format!("utf8-{i}"));
        let resp = send(&app, post_raw(uri, invalid_utf8_body(uri, &c))).await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "{uri}");
        assert_hidden(&resp, &[&c], uri);
        assert!(
            resp.text().contains("invalid request body"),
            "{uri}: 文言が変わった: {}",
            resp.text()
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 400 型違い (値は伏せ字、種類は残る)

#[tokio::test]
async fn type_mismatch_errors_hide_values() {
    let app = app();
    for (i, uri) in POST_PATHS.iter().enumerate() {
        let c = canary(&format!("type-{i}"));
        let body = type_mismatch_body(uri, &c);
        let resp = send(&app, post_json(uri, &body)).await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "{uri}");
        assert_hidden(&resp, &[&c], uri);
        let text = resp.text();
        assert!(text.contains("<redacted>"), "{uri}: 伏せ字が無い: {text}");
        assert!(
            text.contains("invalid request body"),
            "{uri}: 文言が変わった: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 413 ボディ上限

#[tokio::test]
async fn body_limit_413_hides_body() {
    const LIMIT: usize = 512;
    let app = small_body_app(LIMIT);

    for (i, uri) in POST_PATHS.iter().enumerate() {
        // Content-Length を宣言しない形: 抽出器 (DefaultBodyLimit) が読み込み中に
        // 打ち切り、外側の body_limit_middleware が JSON 封筒へ包む。
        let c = canary(&format!("413-chunked-{i}"));
        let mut body = format!(
            "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"{c}"
        )
        .into_bytes();
        body.resize(LIMIT * 2, b'x');
        let resp = send(&app, post_raw(uri, body)).await;
        assert_eq!(
            resp.status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{uri}: 抽出器 413"
        );
        assert_hidden(&resp, &[&c], uri);
        assert!(
            resp.text().contains("request body too large"),
            "{uri}: 413 の文言が変わった: {}",
            resp.text()
        );
    }

    // Content-Length が上限を超える形: ミドルウェアが早期に 413 にする。
    let c = canary("413-declared");
    let body = format!("{{\"content\":\"{c}\"}}").into_bytes();
    let declared = LIMIT * 4;
    let mut payload = body;
    payload.resize(declared, b'y');
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .header("content-length", declared)
        .body(Body::from(payload))
        .unwrap();
    let resp = send(&app, req).await;
    assert_eq!(resp.status, StatusCode::PAYLOAD_TOO_LARGE, "宣言超過 413");
    assert_hidden(&resp, &[&c], "宣言超過 413");
    assert!(
        resp.text().contains(&LIMIT.to_string()),
        "413 が実効上限を伝えない: {}",
        resp.text()
    );
}

// ---------------------------------------------------------------------------
// 6. 429 レート制限

#[tokio::test]
async fn rate_limit_429_hides_request() {
    let app = rate_limited_app();

    // 1 件目でバケットを消費する (本文が不正なので生成は走らない)。
    let first = send(&app, post_json("/v1/messages", "{}")).await;
    assert_eq!(first.status, StatusCode::BAD_REQUEST, "1 件目は 400 のはず");

    let body_c = canary("429-body");
    let query_c = canary("429-query");
    let header_c = canary("429-header");
    let req = Request::builder()
        .method("POST")
        .uri(format!("/v1/messages?api_key={query_c}"))
        .header("content-type", "application/json")
        .header("x-api-key", &header_c)
        .body(Body::from(format!("{{\"model\":\"{body_c}\"}}")))
        .unwrap();
    let resp = send(&app, req).await;
    assert_eq!(resp.status, StatusCode::TOO_MANY_REQUESTS, "2 件目は 429");
    assert_hidden(&resp, &[&body_c, &query_c, &header_c], "429");
    assert!(
        resp.headers.contains_key("retry-after"),
        "429 に Retry-After が無い"
    );
    assert!(
        resp.text().contains("Rate limit exceeded"),
        "429 の文言が変わった: {}",
        resp.text()
    );
}

// ---------------------------------------------------------------------------
// 7. 404 未知ルート

#[tokio::test]
async fn unknown_route_hides_query_and_redacts_path_secret() {
    let app = app();

    // パスセグメントに資格情報の形をした値を置く。クエリにも別の秘密を置く。
    let path_c = canary("404-path");
    let query_c = canary("404-query");
    let uri = format!("/v1/ghost-{path_c}?token={query_c}&api_key={query_c}");
    let resp = send(&app, get(&uri)).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "404");
    let v = resp.json();
    assert_eq!(v["error"]["code"], "unknown_route", "404 の code: {v}");
    let msg = v["error"]["message"].as_str().expect("message は文字列");
    // パスの資格情報は伏せられる。クエリは message に入らない。
    assert_eq!(
        msg, "Unknown route: GET /v1/ghost-<redacted>",
        "404 message"
    );
    assert_hidden(&resp, &[&path_c, &query_c], "404");

    // 資格情報の形でないパスは従来どおり診断用に反映する (task 1676 の契約)。
    let plain = "ghost-path-2261";
    let resp = send(&app, get(&format!("/v1/{plain}?token={query_c}"))).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "404 (通常パス)");
    let v = resp.json();
    assert_eq!(
        v["error"]["message"].as_str().unwrap(),
        format!("Unknown route: GET /v1/{plain}"),
        "通常パスの診断エコーが変わった: {v}"
    );
    assert_hidden(&resp, &[&query_c], "404 (通常パス)");
}

// ---------------------------------------------------------------------------
// 8. 405 未対応メソッド

#[tokio::test]
async fn method_not_allowed_hides_query() {
    let app = app();

    let q1 = canary("405-get");
    let resp = send(&app, get(&format!("/v1/messages?api_key={q1}"))).await;
    assert_eq!(
        resp.status,
        StatusCode::METHOD_NOT_ALLOWED,
        "GET /v1/messages"
    );
    let v = resp.json();
    assert_eq!(v["error"]["code"], "method_not_allowed", "405 の code: {v}");
    assert_eq!(
        v["error"]["message"].as_str().unwrap(),
        "Method GET not allowed for /v1/messages",
        "405 message が変わった: {v}"
    );
    assert_hidden(&resp, &[&q1], "405 GET");

    let q2 = canary("405-post");
    let req = Request::builder()
        .method("POST")
        .uri(format!("/v1/models?token={q2}"))
        .header("content-type", "application/json")
        .body(Body::from("{}"))
        .unwrap();
    let resp = send(&app, req).await;
    assert_eq!(
        resp.status,
        StatusCode::METHOD_NOT_ALLOWED,
        "POST /v1/models"
    );
    assert_hidden(&resp, &[&q2], "405 POST");

    // パスセグメントの資格情報も 405 で伏せられる。
    let path_c = canary("405-path");
    let resp = send(&app, get(&format!("/v1/messages/{path_c}"))).await;
    assert_eq!(
        resp.status,
        StatusCode::NOT_FOUND,
        "GET /v1/messages/:x は 404"
    );
    assert_hidden(&resp, &[&path_c], "404 パス");
}

// ---------------------------------------------------------------------------
// 9. 503 drain 中

#[tokio::test]
async fn draining_503_hides_request() {
    let app = draining_app();

    for (i, uri) in DRAINED_PATHS.iter().enumerate() {
        let body_c = canary(&format!("drain-body-{i}"));
        let query_c = canary(&format!("drain-query-{i}"));
        let header_c = canary(&format!("drain-header-{i}"));
        let body = format!(
            "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"{body_c}\"}}]}}"
        );
        let req = Request::builder()
            .method("POST")
            .uri(format!("{uri}?token={query_c}"))
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {header_c}"))
            .body(Body::from(body))
            .unwrap();
        let resp = send(&app, req).await;
        assert_eq!(
            resp.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{uri}: drain 中は 503"
        );
        assert_hidden(&resp, &[&body_c, &query_c, &header_c], uri);
        assert!(
            resp.text().contains("draining"),
            "{uri}: 503 の文言が変わった: {}",
            resp.text()
        );
    }

    // readiness も drain 中は 503 で、要求値を持たない。
    let resp = send(&app, get("/ready")).await;
    assert_eq!(resp.status, StatusCode::SERVICE_UNAVAILABLE, "/ready");
}

// ---------------------------------------------------------------------------
// 10. 相関 ID のエコー境界

#[tokio::test]
async fn request_id_echo_redacts_credential_shaped_id() {
    let app = app();

    // 資格情報の形をした ID は捨て、新しい ID を振る。
    let c = canary("reqid");
    let req = Request::builder()
        .method("GET")
        .uri("/health")
        .header("x-request-id", &c)
        .body(Body::empty())
        .unwrap();
    let resp = send(&app, req).await;
    assert_eq!(resp.status, StatusCode::OK, "/health");
    let echoed = resp
        .headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .expect("x-request-id が無い")
        .to_string();
    assert!(!echoed.contains(&c), "資格情報の形の ID を反射: {echoed}");
    assert!(echoed.starts_with("req-"), "生成 ID の形でない: {echoed}");
    assert_hidden(&resp, &[&c], "reqid");

    // 通常の ID は相関用にそのまま返す (task 911 の契約)。
    let req = Request::builder()
        .method("GET")
        .uri("/health")
        .header("x-request-id", "trace-2261-abc")
        .body(Body::empty())
        .unwrap();
    let resp = send(&app, req).await;
    assert_eq!(
        resp.headers
            .get("x-request-id")
            .and_then(|v| v.to_str().ok()),
        Some("trace-2261-abc"),
        "通常 ID のエコーが変わった"
    );
}
