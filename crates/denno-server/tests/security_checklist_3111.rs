//! task 3111: denno-server のセキュリティ・チェックリスト回帰スイート。
//!
//! 4 本の柱を 1 ファイルに集約し、`src/` の数値経路に触れずに CPU だけで回す。
//!
//! 1. 秘密を漏らさない (ログ / ヘッダ / エラー)
//!    - アクセスログは、パスセグメント・クエリ値・ヘッダ値に紛れ込んだ
//!      資格情報の形をしたトークンを出さない (task 3111 でパスと非機密名の
//!      クエリ値の伏せ漏れを修正)。
//!    - `x-request-id` の相関エコーは資格情報の形をした ID を返さない。
//!    - 401 / 400 / 404 / 405 / 413 の本文・ヘッダは送信値を反射しない。
//! 2. ヘッダ衛生
//!    - 全応答に `x-content-type-options: nosniff`。
//!    - 推論系 / `/metrics` / cache admin は `cache-control: no-store`。
//!    - 2xx の JSON / text は `charset=utf-8`、エラー封筒は裸の
//!      `application/json`。
//!    - サーバ識別・内部情報を漏らすヘッダ (`server` / `x-powered-by` 等) を
//!      付けない。
//! 3. 敵対的入力で有界
//!    - ボディ上限 (宣言 / chunked) は 413 の小さい JSON 封筒。
//!    - 巨大な `x-request-id` / クエリ / 深いネストでも panic せず、
//!      応答本文は上限内。
//! 4. panic しない
//!    - 上記すべてで 500 + 内部情報 (`panicked` / `src/` 等) を返さない。
//!
//! 決定論的 (DummyModel)。GPU / ネットワーク / 実時間に依存しない。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{
    is_inference_path, redact_path_and_query, sanitize_request_id, sanitize_request_id_bytes,
    AppState, CorsConfig, EngineInfo, Scheduler, MAX_REQUEST_ID_LEN,
};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture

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
    denno_server::router(state(None))
}

fn auth_app(key: &str) -> Router {
    denno_server::router(state(Some(key)))
}

fn small_body_app(limit: usize) -> Router {
    denno_server::router_with_body_limit(
        state(None),
        CorsConfig::default(),
        RateLimiter::disabled(),
        limit,
    )
}

fn rate_limited_app() -> Router {
    denno_server::router_with_rate_limit(
        state(None),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(1, Some(1))),
    )
}

// ---------------------------------------------------------------------------
// HTTP helpers

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn hdr(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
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
}

async fn send(app: &Router, req: Request<Body>) -> Resp {
    let resp = app.clone().oneshot(req).await.expect("handler responded");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    Resp {
        status,
        headers,
        body,
    }
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn post_json(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// 本文・ヘッダのどこにもカナリアが無いこと。
fn assert_hidden(r: &Resp, canaries: &[&str], label: &str) {
    let body = r.text();
    let hdrs = r.headers_text();
    for c in canaries {
        assert!(!body.contains(c), "{label}: 本文が値を反射: {body}");
        assert!(!hdrs.contains(c), "{label}: ヘッダが値を反射: {hdrs}");
    }
}

/// 500 + 内部情報を返していないこと (panic の漏洩検出)。
fn assert_not_internal_error(r: &Resp, label: &str) {
    assert_ne!(r.status, StatusCode::INTERNAL_SERVER_ERROR, "{label}: 500 が返った");
    let text = r.text();
    for leak in ["panicked", "unwrap()", "stack overflow", "src/"] {
        assert!(!text.contains(leak), "{label}: 内部情報が漏れた: {text}");
    }
}

// ---------------------------------------------------------------------------
// 0. ヘルパ契約 (純関数)

#[test]
fn credential_redaction_covers_path_and_non_sensitive_query_values() {
    let _gate = log_gate();
    // パスセグメントの資格情報。
    let p = "/v1/models/sk-3111path4f8a2c9e7b1d";
    let out = redact_path_and_query(p);
    assert!(!out.contains("3111path"), "パスセグメントが伏せられていない: {out}");
    assert!(out.contains("<redacted>"), "伏せ字が無い: {out}");

    // 非機密名 (model) のクエリ値でも、資格情報の形なら伏せる。
    let q = "/v1/messages?model=ghp_3111query4f8a2c9e7b1d&limit=3";
    let out = redact_path_and_query(q);
    assert!(!out.contains("3111query"), "クエリ値が伏せられていない: {out}");
    assert!(out.contains("limit=3"), "非機密パラメータが消えた: {out}");

    // 既存契約: 秘匿名は名前を残して REDACTED、通常のパスは不変。
    assert_eq!(
        redact_path_and_query("/v1/x?api_key=abc123&mode=fast"),
        "/v1/x?api_key=REDACTED&mode=fast"
    );
    for keep in ["/v1/messages", "/v1/models?limit=10", "/health", "/metrics"] {
        assert_eq!(redact_path_and_query(keep), keep, "非機密パスが変わった: {keep}");
    }
    // 冪等。
    let once = redact_path_and_query("/v1/models/sk-3111path4f8a2c9e7b1d?x=1");
    assert_eq!(redact_path_and_query(&once), once);
}

#[test]
fn request_id_sanitizer_is_bounded_and_drops_credentials() {
    let _gate = log_gate();
    // 制御文字・空白・非 ASCII・引用符は捨てる。
    assert_eq!(sanitize_request_id("req-\tabc"), Some("req-abc".to_string()));
    assert_eq!(sanitize_request_id("req-日本語"), Some("req-".to_string()));
    assert_eq!(sanitize_request_id("   \t\n"), None);
    assert_eq!(sanitize_request_id("\"\""), None);
    // 資格情報の形は相関エコーにも載せない。
    assert_eq!(sanitize_request_id("sk-3111rid4f8a2c9e7b1d"), None);
    // 長さは MAX_REQUEST_ID_LEN で切る。
    let long = "a".repeat(MAX_REQUEST_ID_LEN * 4);
    let got = sanitize_request_id_bytes(long.as_bytes()).unwrap();
    assert_eq!(got.len(), MAX_REQUEST_ID_LEN);
}

// ---------------------------------------------------------------------------
// 1. ログに秘密を載せない

/// アクセスログ (text / JSON) のどちらでも秘密が現れない。並列実行で
/// アクセスログの形式 (プロセス static) と捕獲バッファを奪い合わないよう、
/// このファイルのテストは全部このロックで直列化する。
static LOG_GATE: Mutex<()> = Mutex::new(());

fn log_gate() -> MutexGuard<'static, ()> {
    let g = LOG_GATE.lock().unwrap_or_else(|e| e.into_inner());
    // ロックを取った最初の 1 回で subscriber を入れる。tracing の callsite は
    // 最初に踏んだときの subscriber で有効/無効が固定されるので、リクエストを
    // 投げた後で入れるとログが 1 行も出ない (並列実行で実際に空になった)。
    let _ = capture();
    g
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Capture {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
    fn clear(&self) {
        self.0.lock().unwrap().clear();
    }
}

/// このバイナリ専用のグローバル subscriber。ログは同期で [`Capture`] へ書かれる。
static CAPTURE: OnceLock<Capture> = OnceLock::new();

fn capture() -> &'static Capture {
    CAPTURE.get_or_init(|| {
        let cap = Capture::default();
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(cap.clone())
            .with_max_level(tracing::Level::INFO)
            .init();
        cap
    })
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
    type Writer = Capture;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

const PATH_SECRET: &str = "sk-3111path4f8a2c9e7b1d";
const QUERY_SECRET: &str = "ghp_3111query4f8a2c9e7b1d";
const KEY_SECRET: &str = "tok-3111apikey9f8e7d";
const HDR_AUTH: &str = "Bearer sk-3111auth4f8a2c9e7b1d";
const HDR_KEY: &str = "sk-3111hdrkey4f8a2c9e7b1d";

#[test]
fn access_log_never_carries_credentials_from_path_query_or_headers() {
    let _gate = log_gate();
    denno_server::set_access_log_json(false);

    let cap = capture();
    cap.clear();

    let uri = format!("/v1/models/{PATH_SECRET}?model={QUERY_SECRET}&api_key={KEY_SECRET}&limit=3");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let req = Request::builder()
            .method("GET")
            .uri(uri)
            .header("authorization", HDR_AUTH)
            .header("x-api-key", HDR_KEY)
            .body(Body::empty())
            .unwrap();
        let resp = app().oneshot(req).await.unwrap();
        let _ = resp.into_body().collect().await.unwrap().to_bytes();
    });
    denno_server::set_access_log_json(false);

    let log = cap.text();
    assert!(!log.is_empty(), "アクセスログが空");
    for leaked in [PATH_SECRET, QUERY_SECRET, KEY_SECRET, HDR_AUTH, HDR_KEY] {
        assert!(!log.contains(leaked), "秘密 {leaked} がログに漏れた:\n{log}");
    }
    // 伏せ字と非機密の形は残る (診断性を壊さない)。
    assert!(log.contains("<redacted>"), "パス/クエリの伏せ字が無い:\n{log}");
    assert!(log.contains("api_key=REDACTED"), "秘匿名が REDACTED でない:\n{log}");
    assert!(log.contains("limit=3"), "非機密パラメータが消えた:\n{log}");
}

#[test]
fn json_access_log_line_redacts_path_credentials() {
    let _gate = log_gate();
    // access_log_line は redact_path_and_query を通すので、JSON でも同じ。
    let line = denno_server::access_log_line(
        "GET",
        &format!("/v1/models/{PATH_SECRET}?model={QUERY_SECRET}"),
        404,
        1.0,
        "req-3111-json",
    );
    assert!(!line.contains(PATH_SECRET), "JSON ログにパス資格情報: {line}");
    assert!(!line.contains(QUERY_SECRET), "JSON ログにクエリ資格情報: {line}");
    let v: Value = serde_json::from_str(&line).expect("JSON として読めない");
    assert!(v["path"].as_str().unwrap().contains("<redacted>"));
}

// ---------------------------------------------------------------------------
// 2. ヘッダ衛生

fn assert_nosniff(r: &Resp, label: &str) {
    assert_eq!(
        r.hdr("x-content-type-options").as_deref(),
        Some("nosniff"),
        "{label}: x-content-type-options"
    );
}

fn assert_no_identifying_headers(r: &Resp, label: &str) {
    for name in [
        "server",
        "x-powered-by",
        "x-aspnet-version",
        "x-runtime",
        "x-generator",
    ] {
        assert!(r.hdr(name).is_none(), "{label}: {name} を付けている");
    }
}

#[tokio::test]
async fn header_hygiene_is_uniform_across_route_classes() {
    let _gate = log_gate();
    let a = app();
    let limit = 512;
    let small = small_body_app(limit);
    let auth = auth_app("sk-3111server-key-9f8e7d");
    let rl = rate_limited_app();

    let valid = r#"{"model":"denno-test","max_tokens":1,"temperature":0.0,"messages":[{"role":"user","content":"hi"}]}"#;
    let stream = r#"{"model":"denno-test","max_tokens":1,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;

    // (label, 期待 status, 期待 cache-control, 期待 content-type の判定, Resp)
    let mut samples: Vec<(&str, StatusCode, Option<&str>, &str, Resp)> = Vec::new();

    samples.push((
        "GET /health",
        StatusCode::OK,
        None,
        "json-charset",
        send(&a, get("/health")).await,
    ));
    samples.push((
        "GET /metrics",
        StatusCode::OK,
        Some("no-store"),
        "metrics",
        send(&a, get("/metrics")).await,
    ));
    samples.push((
        "GET /v1/models",
        StatusCode::OK,
        None,
        "json-charset",
        send(&a, get("/v1/models")).await,
    ));
    samples.push((
        "POST /v1/messages",
        StatusCode::OK,
        Some("no-store"),
        "json-charset",
        send(&a, post_json("/v1/messages", valid)).await,
    ));
    samples.push((
        "POST /v1/messages stream",
        StatusCode::OK,
        Some("no-store"),
        "sse",
        send(&a, post_json("/v1/messages", stream)).await,
    ));
    samples.push((
        "GET /no-such-3111",
        StatusCode::NOT_FOUND,
        None,
        "bare-json",
        send(&a, get("/no-such-3111")).await,
    ));
    samples.push((
        "DELETE /v1/models",
        StatusCode::METHOD_NOT_ALLOWED,
        None,
        "bare-json",
        send(
            &a,
            Request::builder()
                .method("DELETE")
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await,
    ));
    samples.push((
        "POST /v1/messages 413",
        StatusCode::PAYLOAD_TOO_LARGE,
        Some("no-store"),
        "bare-json",
        send(
            &small,
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(vec![b'x'; limit * 2]))
                .unwrap(),
        )
        .await,
    ));
    samples.push((
        "POST /v1/messages 401",
        StatusCode::UNAUTHORIZED,
        Some("no-store"),
        "bare-json",
        send(
            &auth,
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-api-key", "wrong")
                .body(Body::from(valid))
                .unwrap(),
        )
        .await,
    ));

    // 429 はバケットを 1 回消費してから。
    let _ = send(&rl, post_json("/v1/messages", "{}")).await;
    samples.push((
        "POST /v1/messages 429",
        StatusCode::TOO_MANY_REQUESTS,
        Some("no-store"),
        "bare-json",
        send(&rl, post_json("/v1/messages", valid)).await,
    ));

    for (label, want_status, want_cc, ct_kind, r) in samples {
        assert_eq!(r.status, want_status, "{label}: status / {}", r.text());
        assert_nosniff(&r, label);
        assert_no_identifying_headers(&r, label);
        assert_eq!(
            r.hdr("cache-control").as_deref(),
            want_cc,
            "{label}: cache-control"
        );
        let ct = r.hdr("content-type").unwrap_or_default();
        match ct_kind {
            "json-charset" => assert!(
                ct.starts_with("application/json") && ct.contains("charset=utf-8"),
                "{label}: content-type = {ct}"
            ),
            "metrics" => assert!(
                ct.starts_with("text/plain") && ct.contains("charset=utf-8"),
                "{label}: content-type = {ct}"
            ),
            "sse" => {
                assert_eq!(ct, "text/event-stream", "{label}: content-type");
                assert_eq!(r.hdr("x-accel-buffering").as_deref(), Some("no"));
            }
            "bare-json" => assert_eq!(ct, "application/json", "{label}: content-type"),
            other => panic!("未知の content-type 種別: {other}"),
        }
        // 応答本文は常に有界。
        assert!(
            r.body.len() < 64 * 1024,
            "{label}: 応答本文が大きすぎる ({} bytes)",
            r.body.len()
        );
    }
}

/// 推論パスの定義が変わっていないこと (ヘッダ衛生の前提)。
#[test]
fn inference_path_classification_is_stable() {
    let _gate = log_gate();
    for p in [
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/chat/completions",
        "/v1/completions",
        "/api/chat",
        "/api/generate",
    ] {
        assert!(is_inference_path(p), "{p} が推論扱いでない");
    }
    for p in ["/health", "/ready", "/metrics", "/v1/models", "/v1/models/x"] {
        assert!(!is_inference_path(p), "{p} を推論扱いにしてはいけない");
    }
}

// ---------------------------------------------------------------------------
// 3. エラーが秘密を反射しない

#[tokio::test]
async fn error_classes_never_reflect_secrets() {
    let _gate = log_gate();
    // 401: 送った鍵は本文にもヘッダにも出ない。
    let auth = auth_app("sk-3111server-key-9f8e7d");
    let wrong = "sk-3111wrongkey4f8a2c9e7b1d";
    let r = send(
        &auth,
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .header("x-api-key", wrong)
            .body(Body::from("{\"model\":\"denno-test\"}"))
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);
    assert_hidden(&r, &[wrong], "401");
    assert!(r.text().contains("invalid x-api-key"), "{}", r.text());

    // 400: 型違いで引用される値を伏せる。
    let body_secret = "sk-3111body4f8a2c9e7b1d";
    let body = format!(
        "{{\"model\":\"denno-test\",\"messages\":[],\"max_tokens\":\"{body_secret}\"}}"
    );
    let r = send(&app(), post_json("/v1/messages", &body)).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert_hidden(&r, &[body_secret], "400");
    assert!(r.text().contains("<redacted>"), "{}", r.text());

    // 404: パスの資格情報は診断メッセージでも伏せる。クエリは載せない。
    let path_secret = "sk-3111notfound4f8a2c9e7b1d";
    let query_secret = "sk-3111querynf4f8a2c9e7b1d";
    let r = send(
        &app(),
        get(&format!("/v1/ghost/{path_secret}?token={query_secret}")),
    )
    .await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_hidden(&r, &[path_secret, query_secret], "404");
    assert!(r.text().contains("<redacted>"), "404 本文: {}", r.text());

    // 405: 資格情報の形をしたパスでも同様。
    let method_secret = "sk-3111method4f8a2c9e7b1d";
    let r = send(
        &app(),
        Request::builder()
            .method("PATCH")
            .uri(format!("/v1/models/{method_secret}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_hidden(&r, &[method_secret], "405");

    // 413: 宣言超過でも本文の値を反射しない。
    let big_secret = "sk-3111toolarge4f8a2c9e7b1d";
    let limit = 512usize;
    let small = small_body_app(limit);
    let mut payload = format!("{{\"model\":\"{big_secret}\"}}").into_bytes();
    payload.resize(limit * 4, b'y');
    let r = send(
        &small,
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .header("content-length", payload.len())
            .body(Body::from(payload))
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_hidden(&r, &[big_secret], "413");
    assert!(
        r.text().contains(&limit.to_string()),
        "413 が上限を伝えない: {}",
        r.text()
    );
}

// ---------------------------------------------------------------------------
// 4. 有界 + panic しない

#[tokio::test]
async fn adversarial_inputs_stay_bounded_and_never_panic() {
    let _gate = log_gate();
    let limit = 1024usize;
    let small = small_body_app(limit);

    // (a) 宣言 Content-Length 超過 → 413 の小さい JSON。
    let mut declared = vec![b'z'; limit * 8];
    declared[0] = b'{';
    let r = send(
        &small,
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .header("content-length", declared.len())
            .body(Body::from(declared))
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_not_internal_error(&r, "declared 413");
    assert!(r.body.len() < 4096, "413 本文が大きい: {} bytes", r.body.len());

    // (b) Content-Length 無しの巨大ボディ → 413。
    let r = send(
        &small,
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(vec![b'q'; limit * 8]))
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_not_internal_error(&r, "chunked 413");

    // (c) 巨大な x-request-id: 応答ヘッダは MAX_REQUEST_ID_LEN 以下。
    let huge_id = "a".repeat(64 * 1024);
    let r = send(
        &app(),
        Request::builder()
            .method("GET")
            .uri("/health")
            .header("x-request-id", huge_id)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    let echoed = r.hdr("x-request-id").expect("x-request-id が無い");
    assert!(
        echoed.len() <= MAX_REQUEST_ID_LEN,
        "x-request-id が {} bytes に膨らんだ",
        echoed.len()
    );
    assert_not_internal_error(&r, "huge request id");

    // (d) 巨大クエリ: 応答は有界、panic しない。
    let huge_query = format!("/health?x={}", "b".repeat(32 * 1024));
    let r = send(&app(), get(&huge_query)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.text());
    assert!(r.body.len() < 64 * 1024, "クエリで応答が膨らんだ");

    // (e) 深いネストは 400 (スタックオーバーフローしない)。
    let depth = 200;
    let mut nested = String::new();
    for _ in 0..depth {
        nested.push_str("{\"a\":");
    }
    nested.push('0');
    for _ in 0..depth {
        nested.push('}');
    }
    let deep = format!(
        "{{\"model\":\"denno-test\",\"messages\":[{{\"role\":\"user\",\"content\":{nested}}}]}}"
    );
    let r = send(&app(), post_json("/v1/messages", &deep)).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "深いネストが 400 でない");
    assert_not_internal_error(&r, "deep nesting");
    assert!(r.body.len() < 64 * 1024);

    // (f) 大量の未知フィールド (反復スキップ) でも panic せず有界。
    let mut wide = String::from("{\"model\":\"denno-test\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]");
    for i in 0..2000 {
        wide.push_str(&format!(",\"k{i}\":{i}"));
    }
    wide.push('}');
    let r = send(&app(), post_json("/v1/messages", &wide)).await;
    assert_not_internal_error(&r, "wide body");
    assert!(r.body.len() < 64 * 1024);
}
