//! task 2344: `x-request-id` の無害化・引き継ぎを 3 プロトコル + 運用
//! エンドポイント横断で固定する。
//!
//! `reqid_envelope_audit_1816.rs` / `reqid_hygiene_1609.rs` は
//! 「全ステータスで 1 個だけ返る」「無効値は生成 ID」を既に固定している。
//! このファイルはそこを補い、同じ入力に対する結果が
//! Anthropic (`/v1/messages`)・OpenAI (`/v1/chat/completions`)・
//! Ollama (`/api/chat`)・`/health`・`/ready`・`/metrics`・404/405 で
//! 一致すること、そしてアクセスログの `request_id` が応答ヘッダと
//! 常に相関することを確かめる。
//!
//! 対象は `src/lib.rs` の `sanitize_request_id_bytes` / `log_requests`。
//! `src/` は変更しない。CPU のみ・決定論的 (ダミーモデル)。

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{
    sanitize_request_id, sanitize_request_id_bytes, AppState, CorsConfig, EngineInfo, Scheduler,
    MAX_REQUEST_ID_LEN,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// fixture

fn build_state(ready: bool) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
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

/// レート制限を無効にした決定的なルーター。
fn app() -> Router {
    denno_server::router_with_rate_limit(
        build_state(true),
        CorsConfig::default(),
        RateLimiter::disabled(),
    )
}

fn app_not_ready() -> Router {
    denno_server::router_with_rate_limit(
        build_state(false),
        CorsConfig::default(),
        RateLimiter::disabled(),
    )
}

// ---------------------------------------------------------------------------
// リクエスト組み立て

fn anthropic_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
        "temperature": 0.0,
    })
}

fn openai_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
        "temperature": 0.0,
    })
}

fn ollama_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": false,
        "options": {"temperature": 0, "num_predict": 4},
    })
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn get_rid(uri: &str, rid: HeaderValue) -> Request<Body> {
    let mut req = get(uri);
    req.headers_mut().insert("x-request-id", rid);
    req
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn post_json_rid(uri: &str, body: &Value, rid: HeaderValue) -> Request<Body> {
    let mut req = post_json(uri, body);
    req.headers_mut().insert("x-request-id", rid);
    req
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

// ---------------------------------------------------------------------------
// ヘッダ検査ヘルパ

fn all<'a>(headers: &'a HeaderMap, name: &str) -> Vec<&'a str> {
    headers
        .get_all(name)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect()
}

fn one<'a>(headers: &'a HeaderMap, name: &str, label: &str) -> &'a str {
    let vals = all(headers, name);
    assert_eq!(
        vals.len(),
        1,
        "{label}: {name} が {} 個ある: {vals:?}",
        vals.len()
    );
    vals[0]
}

fn assert_generated_rid(id: &str, label: &str) {
    assert!(id.starts_with("req-"), "{label}: 生成 ID でない: {id:?}");
    assert_eq!(id.len(), 24, "{label}: 生成 ID の長さ: {id:?}");
    assert!(
        id["req-".len()..].chars().all(|c| c.is_ascii_hexdigit()),
        "{label}: 生成 ID が hex でない: {id:?}"
    );
}

fn assert_safe_rid(id: &str, label: &str) {
    assert!(!id.is_empty(), "{label}: x-request-id が空");
    assert!(
        id.len() <= MAX_REQUEST_ID_LEN,
        "{label}: {} byte (上限 {MAX_REQUEST_ID_LEN})",
        id.len()
    );
    assert!(
        id.bytes().all(|b| (0x21..=0x7e).contains(&b)),
        "{label}: 可視 ASCII 以外が混じる: {id:?}"
    );
    assert!(
        !id.contains('\r') && !id.contains('\n') && !id.contains('"') && !id.contains('\\'),
        "{label}: 危険な文字: {id:?}"
    );
}

/// 全応答に共通のヘッダ衛生 (`x-request-id` は 1 個・安全)。
fn assert_single_safe_rid(headers: &HeaderMap, label: &str) {
    for name in ["x-request-id", "x-content-type-options", "content-type"] {
        let n = headers.get_all(name).iter().count();
        assert_eq!(n, 1, "{label}: {name} が {n} 個");
    }
    assert_eq!(
        one(headers, "x-content-type-options", label),
        "nosniff",
        "{label}: x-content-type-options"
    );
    assert_safe_rid(one(headers, "x-request-id", label), label);
}

// ---------------------------------------------------------------------------
// 1. 無害化の純関数: このファイルで使う代表入力の期待値を固定する

#[test]
fn sanitizer_expectations_for_matrix_inputs() {
    // 128 byte ちょうどは残り、129 byte は 128 で切れる。
    let exact = "z".repeat(MAX_REQUEST_ID_LEN);
    assert_eq!(sanitize_request_id(&exact).as_deref(), Some(exact.as_str()));
    let over = "z".repeat(MAX_REQUEST_ID_LEN + 1);
    assert_eq!(
        sanitize_request_id(&over),
        Some("z".repeat(MAX_REQUEST_ID_LEN))
    );

    // 非 ASCII (日本語 UTF-8) と obs-text だけなら None。
    assert_eq!(sanitize_request_id("日本語"), None);
    assert_eq!(sanitize_request_id_bytes(&[0xff, 0xfe, 0x80]), None);

    // 制御文字 (0x00-0x1F, 0x7F) は落ちる。
    for b in 0x00u8..=0x1fu8 {
        assert_eq!(
            sanitize_request_id_bytes(&[b'a', b, b'b']).as_deref(),
            Some("ab"),
            "制御文字 0x{b:02x}"
        );
    }
    assert_eq!(
        sanitize_request_id_bytes(&[b'a', 0x7f, b'b']).as_deref(),
        Some("ab"),
        "DEL"
    );

    // CRLF 注入は改行だけ落ちる (ヘッダ注入にならない)。
    assert_eq!(
        sanitize_request_id("abc\r\nX-Injected: yes").as_deref(),
        Some("abcX-Injected:yes")
    );

    // 可視文字が混在すれば無害化して引き継ぐ。
    assert_eq!(
        sanitize_request_id_bytes(b"req-\xff\xfeABC\tdef\"ghi\\jkl").as_deref(),
        Some("req-ABCdefghijkl")
    );

    // 空・空白のみ・引用符のみは None。
    assert_eq!(sanitize_request_id(""), None);
    assert_eq!(sanitize_request_id(" \t "), None);
    assert_eq!(sanitize_request_id("\"\"\"\"\\"), None);
}

// ---------------------------------------------------------------------------
// 2. 128 byte 超は 3 プロトコル + 運用 + 404/405 で同じくクランプされる

#[tokio::test]
async fn oversized_request_id_is_clamped_on_every_protocol_and_route() {
    let big = HeaderValue::from_str(&"z".repeat(MAX_REQUEST_ID_LEN + 100)).unwrap();
    let expected = "z".repeat(MAX_REQUEST_ID_LEN);
    let app = app();
    let not_ready = app_not_ready();

    let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
        (
            "anthropic",
            app.clone(),
            post_json_rid("/v1/messages", &anthropic_body(), big.clone()),
            StatusCode::OK,
        ),
        (
            "openai",
            app.clone(),
            post_json_rid("/v1/chat/completions", &openai_body(), big.clone()),
            StatusCode::OK,
        ),
        (
            "ollama",
            app.clone(),
            post_json_rid("/api/chat", &ollama_body(), big.clone()),
            StatusCode::OK,
        ),
        (
            "health",
            app.clone(),
            get_rid("/health", big.clone()),
            StatusCode::OK,
        ),
        (
            "ready",
            app.clone(),
            get_rid("/ready", big.clone()),
            StatusCode::OK,
        ),
        (
            "metrics",
            app.clone(),
            get_rid("/metrics", big.clone()),
            StatusCode::OK,
        ),
        (
            "ready-503",
            not_ready,
            get_rid("/ready", big.clone()),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            "404-v1",
            app.clone(),
            get_rid("/v1/nope-2344", big.clone()),
            StatusCode::NOT_FOUND,
        ),
        (
            "404-api",
            app.clone(),
            get_rid("/api/nope-2344", big.clone()),
            StatusCode::NOT_FOUND,
        ),
        (
            "405-anthropic",
            app.clone(),
            get_rid("/v1/messages", big.clone()),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            "405-openai",
            app.clone(),
            get_rid("/v1/chat/completions", big.clone()),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            "405-ollama",
            app.clone(),
            get_rid("/api/chat", big.clone()),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
    ];

    for (label, router, req, want) in cases {
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        assert_single_safe_rid(&headers, label);
        assert_eq!(
            one(&headers, "x-request-id", label),
            expected,
            "{label}: 過大 ID のクランプ結果が経路で違う"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 非 ASCII / obs-text / 制御文字 / 空 は全経路で生成 ID に切り替わる

#[tokio::test]
async fn invalid_request_ids_fall_back_to_generated_on_every_protocol() {
    let app = app();
    let not_ready = app_not_ready();

    let invalid: Vec<(&str, HeaderValue)> = vec![
        ("empty", HeaderValue::from_static("")),
        ("spaces", HeaderValue::from_static("   \t ")),
        ("tab", HeaderValue::from_static("\t\t")),
        (
            "obs-text",
            HeaderValue::from_bytes(&[0xff, 0xfe, 0x80]).unwrap(),
        ),
        (
            "japanese",
            HeaderValue::from_bytes("日本語".as_bytes()).unwrap(),
        ),
        ("quotes", HeaderValue::from_str(&"\"".repeat(8)).unwrap()),
    ];

    for (vlabel, value) in invalid {
        let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
            (
                "anthropic",
                app.clone(),
                post_json_rid("/v1/messages", &anthropic_body(), value.clone()),
                StatusCode::OK,
            ),
            (
                "openai",
                app.clone(),
                post_json_rid("/v1/chat/completions", &openai_body(), value.clone()),
                StatusCode::OK,
            ),
            (
                "ollama",
                app.clone(),
                post_json_rid("/api/chat", &ollama_body(), value.clone()),
                StatusCode::OK,
            ),
            (
                "health",
                app.clone(),
                get_rid("/health", value.clone()),
                StatusCode::OK,
            ),
            (
                "ready",
                app.clone(),
                get_rid("/ready", value.clone()),
                StatusCode::OK,
            ),
            (
                "metrics",
                app.clone(),
                get_rid("/metrics", value.clone()),
                StatusCode::OK,
            ),
            (
                "ready-503",
                not_ready.clone(),
                get_rid("/ready", value.clone()),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                "404",
                app.clone(),
                get_rid("/v1/nope-2344", value.clone()),
                StatusCode::NOT_FOUND,
            ),
            (
                "405",
                app.clone(),
                get_rid("/v1/messages", value.clone()),
                StatusCode::METHOD_NOT_ALLOWED,
            ),
        ];

        for (label, router, req, want) in cases {
            let full = format!("{label}/{vlabel}");
            let (status, headers, _) = send(&router, req).await;
            assert_eq!(status, want, "{full}: ステータス");
            assert_single_safe_rid(&headers, &full);
            assert_generated_rid(one(&headers, "x-request-id", &full), &full);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 無害化できる混在値は経路によらず同じ引き継ぎ値になる

#[tokio::test]
async fn salvageable_request_id_is_sanitized_identically_on_every_protocol() {
    let app = app();
    let not_ready = app_not_ready();
    let raw = HeaderValue::from_bytes(b"req-\xff\xfeABC\tdef\"ghi\\jkl").unwrap();
    let expected = "req-ABCdefghijkl";

    let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
        (
            "anthropic",
            app.clone(),
            post_json_rid("/v1/messages", &anthropic_body(), raw.clone()),
            StatusCode::OK,
        ),
        (
            "openai",
            app.clone(),
            post_json_rid("/v1/chat/completions", &openai_body(), raw.clone()),
            StatusCode::OK,
        ),
        (
            "ollama",
            app.clone(),
            post_json_rid("/api/chat", &ollama_body(), raw.clone()),
            StatusCode::OK,
        ),
        (
            "health",
            app.clone(),
            get_rid("/health", raw.clone()),
            StatusCode::OK,
        ),
        (
            "ready",
            app.clone(),
            get_rid("/ready", raw.clone()),
            StatusCode::OK,
        ),
        (
            "metrics",
            app.clone(),
            get_rid("/metrics", raw.clone()),
            StatusCode::OK,
        ),
        (
            "ready-503",
            not_ready,
            get_rid("/ready", raw.clone()),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            "404",
            app.clone(),
            get_rid("/v1/nope-2344", raw.clone()),
            StatusCode::NOT_FOUND,
        ),
        (
            "405",
            app.clone(),
            get_rid("/v1/chat/completions", raw.clone()),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
    ];

    for (label, router, req, want) in cases {
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        assert_single_safe_rid(&headers, label);
        assert_eq!(
            one(&headers, "x-request-id", label),
            expected,
            "{label}: 無害化結果が経路で違う"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 重複ヘッダは全経路で「先頭だけ」を採用し、応答は 1 個

#[tokio::test]
async fn duplicate_request_id_headers_are_first_wins_on_every_protocol() {
    let app = app();
    let not_ready = app_not_ready();

    let cases: Vec<(&str, Router, Request<Body>, StatusCode)> = vec![
        (
            "anthropic",
            app.clone(),
            post_json("/v1/messages", &anthropic_body()),
            StatusCode::OK,
        ),
        (
            "openai",
            app.clone(),
            post_json("/v1/chat/completions", &openai_body()),
            StatusCode::OK,
        ),
        (
            "ollama",
            app.clone(),
            post_json("/api/chat", &ollama_body()),
            StatusCode::OK,
        ),
        ("health", app.clone(), get("/health"), StatusCode::OK),
        ("ready", app.clone(), get("/ready"), StatusCode::OK),
        ("metrics", app.clone(), get("/metrics"), StatusCode::OK),
        (
            "ready-503",
            not_ready,
            get("/ready"),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            "404",
            app.clone(),
            get("/v1/nope-2344"),
            StatusCode::NOT_FOUND,
        ),
        (
            "405",
            app.clone(),
            get("/v1/messages"),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
    ];

    for (label, router, mut req, want) in cases {
        req.headers_mut()
            .append("x-request-id", HeaderValue::from_static("first-2344"));
        req.headers_mut()
            .append("x-request-id", HeaderValue::from_static("second-2344"));
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        assert_single_safe_rid(&headers, label);
        assert_eq!(
            all(&headers, "x-request-id"),
            vec!["first-2344"],
            "{label}: 重複ヘッダは先頭だけを返す"
        );
    }

    // 先頭が無効 (空白のみ) なら 2 個目を採用せず生成 ID を振る。
    for (label, router, req, want) in [
        (
            "dup-empty-first-health",
            app.clone(),
            get("/health"),
            StatusCode::OK,
        ),
        (
            "dup-empty-first-404",
            app.clone(),
            get("/v1/nope-2344"),
            StatusCode::NOT_FOUND,
        ),
    ] {
        let mut req = req;
        req.headers_mut()
            .append("x-request-id", HeaderValue::from_static("   "));
        req.headers_mut()
            .append("x-request-id", HeaderValue::from_static("second-2344"));
        let (status, headers, _) = send(&router, req).await;
        assert_eq!(status, want, "{label}: ステータス");
        let id = one(&headers, "x-request-id", label);
        assert_generated_rid(id, label);
        assert_ne!(id, "second-2344", "{label}: 2 個目を採用した");
    }
}

// ---------------------------------------------------------------------------
// 6. アクセスログの request_id は全プロトコルで応答ヘッダと一致する

/// アクセスログの JSON ゲートはプロセス全体の static。このファイル内で
/// 切り替えるテストは 1 本だけだが、将来の追加に備えてロックを取る。
static JSON_GATE: Mutex<()> = Mutex::new(());

fn json_gate() -> MutexGuard<'static, ()> {
    JSON_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// 全テストスレッド共通のログバッファ。`set_default` (スレッドローカル) では
/// 他テストが先に踏んだ callsite の interest が `never` のまま残り取りこぼす
/// ため、購読者はプロセスに 1 回だけグローバル登録する。
static LOG_BUF: Mutex<Vec<u8>> = Mutex::new(Vec::new());

struct GlobalWriter;

impl Write for GlobalWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        LOG_BUF.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn install_global_subscriber() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(|| GlobalWriter)
            .finish();
        // 失敗してもこのファイル以外に購読者はいないので実質起きない。
        let _ = tracing::subscriber::set_global_default(subscriber);
    });
}

struct Logged {
    status: StatusCode,
    header_id: Option<String>,
    log: String,
}

/// 1 リクエストを JSON アクセスログモードで通してログを捕捉する。
/// 並列実行中の他テストの行が混ざり得るので、呼び側は `request_id` で絞る。
fn send_logged(router: &Router, req: Request<Body>) -> Logged {
    install_global_subscriber();
    let _gate = json_gate();
    LOG_BUF.lock().unwrap().clear();
    denno_server::set_access_log_json(true);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (status, header_id) = rt.block_on(async {
        let resp = router.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let header_id = resp
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        let _ = resp.into_body().collect().await;
        (status, header_id)
    });
    denno_server::set_access_log_json(false);
    let log = String::from_utf8_lossy(&LOG_BUF.lock().unwrap()).to_string();

    Logged {
        status,
        header_id,
        log,
    }
}

fn json_lines(log: &str) -> Vec<Value> {
    log.lines()
        .filter_map(|line| {
            let start = line.find('{')?;
            let end = line.rfind('}')?;
            let v: Value = serde_json::from_str(&line[start..=end]).ok()?;
            v.get("ts_ms")?;
            Some(v)
        })
        .collect()
}

#[test]
fn access_log_request_id_matches_response_header_on_every_protocol() {
    let app = app();

    // (label, method, path, request, 期待 status)
    let cases: Vec<(&str, &str, &str, Request<Body>, StatusCode)> = vec![
        (
            "anthropic",
            "POST",
            "/v1/messages",
            post_json_rid(
                "/v1/messages",
                &anthropic_body(),
                HeaderValue::from_bytes(b"trace-\xff\xfe2344").unwrap(),
            ),
            StatusCode::OK,
        ),
        (
            "openai",
            "POST",
            "/v1/chat/completions",
            post_json_rid(
                "/v1/chat/completions",
                &openai_body(),
                HeaderValue::from_str(&"y".repeat(MAX_REQUEST_ID_LEN + 8)).unwrap(),
            ),
            StatusCode::OK,
        ),
        (
            "ollama",
            "POST",
            "/api/chat",
            post_json_rid("/api/chat", &ollama_body(), HeaderValue::from_static("   ")),
            StatusCode::OK,
        ),
        (
            "health",
            "GET",
            "/health",
            get_rid("/health", HeaderValue::from_static("")),
            StatusCode::OK,
        ),
        (
            "ready",
            "GET",
            "/ready",
            get_rid("/ready", HeaderValue::from_bytes(&[0x80, 0x81]).unwrap()),
            StatusCode::OK,
        ),
        (
            "metrics",
            "GET",
            "/metrics",
            get_rid("/metrics", HeaderValue::from_static("metrics-2344")),
            StatusCode::OK,
        ),
        (
            "404",
            "GET",
            "/v1/nope-2344",
            get_rid("/v1/nope-2344", HeaderValue::from_static("notfound-2344")),
            StatusCode::NOT_FOUND,
        ),
        (
            "405",
            "GET",
            "/api/chat",
            get_rid("/api/chat", HeaderValue::from_static("badmethod-2344")),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
    ];

    for (label, method, path, req, want) in cases {
        let out = send_logged(&app, req);
        assert_eq!(out.status, want, "{label}: ステータス");
        let header = out
            .header_id
            .as_deref()
            .unwrap_or_else(|| panic!("{label}: x-request-id が無い"));

        // 並列実行中の他テストの行が混ざり得るので、この応答の ID で絞る。
        let lines: Vec<Value> = json_lines(&out.log)
            .into_iter()
            .filter(|v| v["request_id"].as_str() == Some(header))
            .collect();
        assert_eq!(
            lines.len(),
            1,
            "{label}: 相関する JSON 行が 1 本でない:\n{}",
            out.log
        );
        let line = &lines[0];
        assert_eq!(line["method"], method, "{label}: method: {line}");
        assert_eq!(line["path"], path, "{label}: path: {line}");
        assert_eq!(line["status"], want.as_u16(), "{label}: status: {line}");
        assert_eq!(
            line["request_id"].as_str(),
            Some(header),
            "{label}: ログと応答ヘッダの request_id が相関しない:\n{}",
            out.log
        );
        assert!(
            !out.log.contains(&format!("rid={header}")),
            "{label}: JSON モードでテキスト行が出た:\n{}",
            out.log
        );
    }
}
