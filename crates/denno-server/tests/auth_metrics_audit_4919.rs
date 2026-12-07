//! task 4919: `denno-server` の認証 / CORS / ボディ上限 / `/metrics` の
//! 敵対的 CPU 監査 (in-process、dummy モデル、GPU 不使用)。
//!
//! 既存の `auth_security_edges_4184` / `aux_metrics_security_4739` が表記ゆれ・
//! 重複ヘッダ・CORS の基本契約を固定済み。本ファイルはそこから一段深い境界を
//! 追加で固定する:
//!
//! 1. 認証ヘッダ衛生: 欠落 / 空トークン / 壊れた Bearer 接頭辞 / 大小文字 /
//!    余分な空白 / 制御文字 (タブ) / 64 KB の過大ヘッダ。拒否は経路の
//!    プロトコル封筒で 401 になり、**送られたトークンを本文にもヘッダにも
//!    反射しない**。同じ入力の 2 回送信で本文が決定的。
//! 2. CORS / メソッド強制: プリフライトは認証不要で 204、広告メソッドに
//!    PUT/DELETE/PATCH を含めない。実リクエストの PUT/DELETE/PATCH は
//!    GET 専用 / POST 専用ルートで 405 + `Allow`。過大ヘッダでも壊れない。
//!    想定外の `Content-Encoding` は fail-closed (2xx にしない)。
//! 3. ボディ上限: Content-Length 宣言超過 / chunked 超過のどちらも 413 の
//!    プロトコル封筒 (平文 413 を漏らさない)。
//! 4. `/metrics`: ラベル値 (モデル名) の `"` `\` 改行 CR タブを Prometheus
//!    text format 0.0.4 どおりに逃がし、行指向パーサで全行が壊れない。
//!    メトリクス名 / ラベル名 / ラベル値の厳格な構文検査、全サンプル値が
//!    有限数 (NaN/Inf の裸トークン無し)、TYPE/HELP の整合、counter の単調性。

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::RateLimiter;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const KEY: &str = "key-4919-audit-secret";
const OTHER: &str = "key-4919-other-secret";

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn state(model: &str, api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: model.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app(model: &str, api_key: Option<&str>) -> Router {
    denno_server::router(state(model, api_key))
}

fn app_with_cors(api_key: Option<&str>, cors: CorsConfig) -> Router {
    denno_server::router_with_cors(state("denno-test", api_key), cors)
}

fn app_with_body_limit(api_key: Option<&str>, limit: usize) -> Router {
    denno_server::router_with_body_limit(
        state("denno-test", api_key),
        CorsConfig::default(),
        RateLimiter::disabled(),
        limit,
    )
}

// ---------------------------------------------------------------------------
// in-process クライアント
// ---------------------------------------------------------------------------

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("応答が JSON でない ({e}): {:?}", self.text()))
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

async fn request_with(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, HeaderValue)],
) -> Reply {
    let mut b = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        b = b.header(*name, value.clone());
    }
    send(app, b.body(Body::empty()).unwrap()).await
}

async fn post_json_with(
    app: &Router,
    uri: &str,
    headers: &[(&str, HeaderValue)],
    body: Body,
) -> Reply {
    let mut b = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        b = b.header(*name, value.clone());
    }
    send(app, b.body(body).unwrap()).await
}

// ---------------------------------------------------------------------------
// 封筒 / 漏洩の検証
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Envelope {
    Anthropic,
    OpenAi,
    Ollama,
}

const AUTH_MESSAGE: &str = "invalid x-api-key";

fn assert_401(env: Envelope, r: &Reply, label: &str) {
    assert_eq!(
        r.status,
        StatusCode::UNAUTHORIZED,
        "{label}: 401 でない: {}",
        r.text()
    );
    let v = r.json();
    match env {
        Envelope::Anthropic => {
            assert_eq!(v["type"], "error", "{label}: anthropic 外枠: {v}");
            assert_eq!(
                v["error"]["type"], "authentication_error",
                "{label}: anthropic 種別: {v}"
            );
            assert_eq!(v["error"]["message"], AUTH_MESSAGE, "{label}: {v}");
        }
        Envelope::OpenAi => {
            assert_eq!(
                v["error"]["type"], "authentication_error",
                "{label}: openai 種別: {v}"
            );
            assert_eq!(v["error"]["message"], AUTH_MESSAGE, "{label}: {v}");
        }
        Envelope::Ollama => {
            assert_eq!(v["error"], AUTH_MESSAGE, "{label}: ollama: {v}");
        }
    }
}

/// 本文 / ヘッダ名 / ヘッダ値のどこにも `secret` が現れないこと。
fn assert_not_echoed(r: &Reply, label: &str, secret: &str) {
    let body = r.text();
    assert!(
        !body.contains(secret),
        "{label}: 本文にトークンを反射している: {body}"
    );
    for (name, value) in r.headers.iter() {
        assert!(
            !name.as_str().contains(secret),
            "{label}: ヘッダ名にトークン: {name}"
        );
        let value = String::from_utf8_lossy(value.as_bytes());
        assert!(
            !value.contains(secret),
            "{label}: ヘッダ {} にトークン: {value}",
            name
        );
    }
}

// ---------------------------------------------------------------------------
// 1. 認証ヘッダ衛生
// ---------------------------------------------------------------------------

/// 3 プロトコルの代表保護経路。拒否は各プロトコルの封筒で 401。
const PROTECTED: &[(&str, &str, Envelope)] = &[
    ("GET", "/v1/models", Envelope::Anthropic),
    ("GET", "/v1/cache/stats", Envelope::Anthropic),
    ("POST", "/v1/messages", Envelope::Anthropic),
    ("POST", "/v1/chat/completions", Envelope::OpenAi),
    ("POST", "/api/chat", Envelope::Ollama),
];

#[tokio::test]
async fn malformed_authorization_is_rejected_with_protocol_envelopes() {
    let app = app("denno-test", Some(KEY));

    // 受理される表記ゆれ (スキーム大小文字 + 余分な空白)。
    let accepted = [
        format!("Bearer {KEY}"),
        format!("bearer {KEY}"),
        format!("BEARER {KEY}"),
        format!("bEaReR {KEY}"),
        format!("Bearer  {KEY}"),
        format!("Bearer   {KEY}"),
        format!("Bearer {KEY}   "),
        format!("Bearer  {KEY}  "),
    ];

    // 拒否される入力。トークン本体は KEY と別にして反射検査に使う。
    let bad_token = "bad-4919-token";
    let rejected = [
        "Bearer".to_string(),
        "Bearer ".to_string(),
        "Bearer    ".to_string(),
        "Bearer\t".to_string(),
        format!("Bearer\t{bad_token}"),
        format!("Bear er {bad_token}"),
        format!("Basic {bad_token}"),
        format!("Token {bad_token}"),
        format!("Bearer,{bad_token}"),
        format!("Bearer {bad_token} extra"),
        format!(" {bad_token}"),
        format!("Bearer {bad_token}"),
    ];

    // 受理: GET 経路で 401 にならない。
    for value in &accepted {
        let hv = HeaderValue::from_str(value).unwrap();
        for (method, path, _) in PROTECTED {
            if *method != "GET" {
                continue;
            }
            let r = request_with(&app, method, path, &[("authorization", hv.clone())]).await;
            assert_ne!(
                r.status,
                StatusCode::UNAUTHORIZED,
                "受理されるはずの {value:?} が {method} {path} で 401: {}",
                r.text()
            );
        }
    }

    // 拒否: 全経路で 401、プロトコル封筒、トークン非反射、決定的。
    for value in &rejected {
        let hv = HeaderValue::from_str(value).unwrap();
        for (method, path, env) in PROTECTED {
            let body = if *method == "POST" { "{}" } else { "" };
            let mut b = Request::builder()
                .method(*method)
                .uri(*path)
                .header("authorization", hv.clone());
            if *method != "GET" {
                b = b.header("content-type", "application/json");
            }
            let first = send(&app, b.body(Body::from(body)).unwrap()).await;
            assert_401(*env, &first, &format!("{value:?} {method} {path}"));
            assert_not_echoed(&first, &format!("{value:?} {method} {path}"), bad_token);

            let mut b = Request::builder()
                .method(*method)
                .uri(*path)
                .header("authorization", hv.clone());
            if *method != "GET" {
                b = b.header("content-type", "application/json");
            }
            let second = send(&app, b.body(Body::from(body)).unwrap()).await;
            assert_eq!(
                first.body, second.body,
                "{value:?} {method} {path}: 401 本文が決定的でない"
            );
        }
    }
}

#[tokio::test]
async fn empty_and_missing_credentials_are_rejected() {
    let app = app("denno-test", Some(KEY));

    // 資格情報なし。
    for (method, path, env) in PROTECTED {
        let body = if *method == "POST" { "{}" } else { "" };
        let mut b = Request::builder().method(*method).uri(*path);
        if *method != "GET" {
            b = b.header("content-type", "application/json");
        }
        let r = send(&app, b.body(Body::from(body)).unwrap()).await;
        assert_401(*env, &r, &format!("missing {method} {path}"));
    }

    // 空 x-api-key / 空 Authorization。
    for (name, value) in [
        ("x-api-key", HeaderValue::from_static("")),
        ("x-api-key", HeaderValue::from_static("   ")),
        ("authorization", HeaderValue::from_static("")),
        ("authorization", HeaderValue::from_static("Bearer ")),
    ] {
        let r = request_with(&app, "GET", "/v1/models", &[(name, value)]).await;
        assert_401(Envelope::Anthropic, &r, &format!("empty {name}"));
    }
}

#[tokio::test]
async fn oversized_and_control_char_tokens_are_fail_closed() {
    let app = app("denno-test", Some(KEY));

    // 64 KB の Authorization ヘッダ: 受理されず、反射もされない。
    let huge = format!("Bearer {}{}", "a".repeat(64 * 1024), KEY);
    let huge_hv = HeaderValue::from_str(&huge).expect("64KB header value");
    let r = request_with(&app, "GET", "/v1/models", &[("authorization", huge_hv)]).await;
    assert_401(Envelope::Anthropic, &r, "64KB authorization");
    assert_not_echoed(&r, "64KB authorization", &"a".repeat(64));

    // 64 KB の x-api-key。
    let huge_key = HeaderValue::from_str(&"b".repeat(64 * 1024)).expect("64KB api key");
    let r = request_with(&app, "GET", "/v1/models", &[("x-api-key", huge_key)]).await;
    assert_401(Envelope::Anthropic, &r, "64KB x-api-key");

    // 制御文字 (タブ) を含むトークンは 401。HTTP ヘッダ層は HTAB を運べる。
    let tab_bearer = HeaderValue::from_bytes(format!("Bearer a\tb{KEY}").as_bytes())
        .expect("tab を含むヘッダ値");
    let r = request_with(&app, "GET", "/v1/models", &[("authorization", tab_bearer)]).await;
    assert_401(Envelope::Anthropic, &r, "tab bearer");

    let tab_key = HeaderValue::from_bytes(b"a\tb").expect("tab を含むヘッダ値");
    let r = request_with(&app, "GET", "/v1/models", &[("x-api-key", tab_key)]).await;
    assert_401(Envelope::Anthropic, &r, "tab x-api-key");

    // CR / LF は HTTP ヘッダ値として不正で、構築時点で拒否される
    // (サーバまで届かない = 行注入は構造的に不可能)。
    for bad in ["Bearer a\rb", "Bearer a\nb", "Bearer a\r\nb", "Bearer \0x"] {
        assert!(
            HeaderValue::from_str(bad).is_err(),
            "CR/LF/NUL を含むヘッダ値が構築できてしまった: {bad:?}"
        );
    }
}

#[tokio::test]
async fn wrong_tokens_are_rejected_without_echo_on_all_protocols() {
    let app = app("denno-test", Some(KEY));

    for (method, path, env) in PROTECTED {
        let body = if *method == "POST" { "{}" } else { "" };
        for (label, headers) in [
            (
                "wrong bearer",
                vec![(
                    "authorization",
                    HeaderValue::from_str(&format!("Bearer {OTHER}")).unwrap(),
                )],
            ),
            (
                "wrong x-api-key",
                vec![("x-api-key", HeaderValue::from_static(OTHER))],
            ),
            (
                "near miss prefix",
                vec![(
                    "x-api-key",
                    HeaderValue::from_str(&format!("{KEY}x")).unwrap(),
                )],
            ),
        ] {
            let mut b = Request::builder().method(*method).uri(*path);
            if *method != "GET" {
                b = b.header("content-type", "application/json");
            }
            for (name, value) in &headers {
                b = b.header(*name, value.clone());
            }
            let r = send(&app, b.body(Body::from(body)).unwrap()).await;
            assert_401(*env, &r, &format!("{label} {method} {path}"));
            assert_not_echoed(&r, &format!("{label} {method} {path}"), OTHER);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. CORS / メソッド強制
// ---------------------------------------------------------------------------

const ORIGIN: &str = "http://localhost:5173";

fn preflight(path: &str, origin: &str, method: &str) -> Request<Body> {
    Request::builder()
        .method("OPTIONS")
        .uri(path)
        .header("origin", origin)
        .header("access-control-request-method", method)
        .header("access-control-request-headers", "x-api-key, authorization")
        .body(Body::empty())
        .unwrap()
}

#[tokio::test]
async fn preflight_never_advertises_write_methods_outside_the_allowlist() {
    for api_key in [Some(KEY), None] {
        let app = app_with_cors(api_key, CorsConfig::default());
        for path in ["/v1/models", "/v1/messages", "/metrics", "/health"] {
            for requested in ["PUT", "DELETE", "PATCH"] {
                let r = send(&app, preflight(path, ORIGIN, requested)).await;
                assert_eq!(
                    r.status,
                    StatusCode::NO_CONTENT,
                    "preflight {requested} {path}: {}",
                    r.text()
                );
                assert_eq!(
                    r.header("access-control-allow-origin"),
                    Some(ORIGIN),
                    "preflight {requested} {path}: ACAO"
                );
                let methods = r.header("access-control-allow-methods").unwrap_or_default();
                for bad in ["PUT", "DELETE", "PATCH"] {
                    assert!(
                        !methods.contains(bad),
                        "preflight {requested} {path}: 広告メソッドに {bad} が入った: {methods}"
                    );
                }
                assert!(
                    methods.contains("GET")
                        && methods.contains("POST")
                        && methods.contains("OPTIONS"),
                    "preflight {requested} {path}: 広告メソッド = {methods}"
                );
            }
        }
    }
}

#[tokio::test]
async fn disallowed_methods_on_get_and_post_routes_return_405_with_allow() {
    let app = app("denno-test", Some(KEY));

    // GET 専用ルート: PUT/DELETE/PATCH は 405 + Allow: GET,HEAD。
    for path in ["/health", "/metrics", "/v1/models"] {
        for method in ["PUT", "DELETE", "PATCH"] {
            let r = request_with(
                &app,
                method,
                path,
                &[("x-api-key", HeaderValue::from_static(KEY))],
            )
            .await;
            assert_eq!(
                r.status,
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {path}: {}",
                r.text()
            );
            let allow = r.header("allow").unwrap_or_default();
            assert!(
                allow.contains("GET") && allow.contains("HEAD"),
                "{method} {path}: Allow = {allow:?}"
            );
            let v = r.json();
            assert_eq!(
                v["error"]["code"], "method_not_allowed",
                "{method} {path}: {v}"
            );
        }
    }

    // POST 専用ルート: GET/PUT/DELETE/PATCH は 405 + Allow に POST。
    for path in ["/v1/messages", "/v1/chat/completions", "/api/chat"] {
        for method in ["GET", "PUT", "DELETE", "PATCH"] {
            let r = request_with(
                &app,
                method,
                path,
                &[("x-api-key", HeaderValue::from_static(KEY))],
            )
            .await;
            assert_eq!(
                r.status,
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {path}: {}",
                r.text()
            );
            let allow = r.header("allow").unwrap_or_default();
            assert!(
                allow.contains("POST"),
                "{method} {path}: Allow に POST が無い: {allow:?}"
            );
            let v = r.json();
            assert_eq!(
                v["error"]["code"], "method_not_allowed",
                "{method} {path}: {v}"
            );
        }
    }
}

#[tokio::test]
async fn oversized_preflight_headers_do_not_break_cors() {
    let app = app_with_cors(Some(KEY), CorsConfig::default());
    let big = "h".repeat(64 * 1024);
    let r = send(
        &app,
        Request::builder()
            .method("OPTIONS")
            .uri("/v1/messages")
            .header("origin", ORIGIN)
            .header("access-control-request-method", "POST")
            .header("access-control-request-headers", &big)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::NO_CONTENT, "{}", r.text());
    assert_eq!(r.header("access-control-allow-origin"), Some(ORIGIN));
    // 要求ヘッダはそのまま echo される (値は既に妥当なヘッダ)。
    assert_eq!(r.header("access-control-allow-headers"), Some(big.as_str()));
}

#[tokio::test]
async fn unexpected_content_encoding_is_fail_closed() {
    let app = app("denno-test", Some(KEY));
    let auth = ("x-api-key", HeaderValue::from_static(KEY));

    // gzip を名乗るが実体は平文 JSON。サーバは伸張しないので JSON 解析に
    // 失敗し 4xx になる (2xx で受理しない)。
    for body in [b"{}".as_slice(), b"\x1f\x8b\x08not-really-gzip".as_slice()] {
        let r = post_json_with(
            &app,
            "/v1/messages",
            &[
                auth.clone(),
                ("content-encoding", HeaderValue::from_static("gzip")),
            ],
            Body::from(body.to_vec()),
        )
        .await;
        assert!(
            r.status.is_client_error(),
            "content-encoding: gzip が 2xx/5xx になった: {} {}",
            r.status,
            r.text()
        );
    }

    // 未知の Content-Encoding も同様に fail-closed。
    let r = post_json_with(
        &app,
        "/v1/messages",
        &[
            auth,
            ("content-encoding", HeaderValue::from_static("br, zstd")),
        ],
        Body::from(b"{}".to_vec()),
    )
    .await;
    assert!(
        r.status.is_client_error(),
        "未知の content-encoding が 2xx/5xx: {} {}",
        r.status,
        r.text()
    );
}

// ---------------------------------------------------------------------------
// 3. ボディ上限
// ---------------------------------------------------------------------------

#[tokio::test]
async fn body_limit_rejects_declared_and_chunked_oversize() {
    let limit = 512usize;
    let app = app_with_body_limit(Some(KEY), limit);
    let auth = ("x-api-key", HeaderValue::from_static(KEY));
    let big = vec![b'x'; limit * 4];

    // Content-Length 宣言超過: ミドルウェアが早期に 413。
    let r = post_json_with(
        &app,
        "/v1/messages",
        &[
            auth.clone(),
            (
                "content-length",
                HeaderValue::from_str(&big.len().to_string()).unwrap(),
            ),
        ],
        Body::from(big.clone()),
    )
    .await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE, "{}", r.text());
    let v = r.json();
    assert_eq!(v["type"], "error", "413 が Anthropic 封筒でない: {v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");

    // Content-Length を持たない (chunked 相当) 超過: 抽出器の 413 を封筒へ包む。
    let r = post_json_with(&app, "/v1/messages", &[auth], Body::from(big)).await;
    assert_eq!(
        r.status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "chunked: {}",
        r.text()
    );
    let v = r.json();
    assert_eq!(
        v["type"], "error",
        "chunked 413 が Anthropic 封筒でない: {v}"
    );
}

// ---------------------------------------------------------------------------
// 4. /metrics の厳格な Prometheus text format 検査
// ---------------------------------------------------------------------------

/// ラベル値の構文検査。`key="escaped"` の並びだけを許す。
fn parse_labels(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < bytes.len() {
        // ラベル名
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == '_') {
            i += 1;
        }
        assert!(i > start, "ラベル名が空: {s:?}");
        let name: String = bytes[start..i].iter().collect();
        assert!(
            name.chars().next().unwrap().is_ascii_alphabetic() || name.starts_with('_'),
            "ラベル名の先頭が不正: {name:?}"
        );
        assert_eq!(
            bytes.get(i),
            Some(&'='),
            "ラベル {name:?} の後に = が無い: {s:?}"
        );
        i += 1;
        assert_eq!(
            bytes.get(i),
            Some(&'"'),
            "ラベル {name:?} の値が \" で始まらない: {s:?}"
        );
        i += 1;
        let mut value = String::new();
        loop {
            match bytes.get(i) {
                None => panic!("ラベル {name:?} の値が閉じていない: {s:?}"),
                Some('"') => {
                    i += 1;
                    break;
                }
                Some('\\') => {
                    i += 1;
                    match bytes.get(i) {
                        Some('\\') => value.push('\\'),
                        Some('"') => value.push('"'),
                        Some('n') => value.push('\n'),
                        other => panic!("不正なエスケープ {other:?}: {s:?}"),
                    }
                    i += 1;
                }
                Some(c) => {
                    value.push(*c);
                    i += 1;
                }
            }
        }
        out.push((name, value));
        if bytes.get(i) == Some(&',') {
            i += 1;
            continue;
        }
        assert_eq!(i, bytes.len(), "ラベル列の末尾が不正: {s:?}");
    }
    out
}

/// 1 サンプル行を `(name, labels, value)` に割る。行は制御文字を含まない。
fn parse_sample(line: &str) -> (String, Vec<(String, String)>, f64) {
    // ラベル値に空白が入り得るので、最後の空白で値と本体を割る。
    let (head, raw) = line
        .rsplit_once(' ')
        .unwrap_or_else(|| panic!("サンプル行に区切りが無い: {line:?}"));
    assert!(
        head.chars().all(|c| c >= ' ' && c != '\u{7f}'),
        "サンプル行に制御文字が残っている: {line:?}"
    );
    assert!(!raw.is_empty(), "値が空: {line:?}");
    assert!(
        !raw.eq_ignore_ascii_case("nan")
            && !raw.eq_ignore_ascii_case("inf")
            && !raw.eq_ignore_ascii_case("+inf")
            && !raw.eq_ignore_ascii_case("-inf"),
        "裸の NaN/Inf トークン: {line:?}"
    );
    let value: f64 = raw
        .parse()
        .unwrap_or_else(|e| panic!("値が数値でない: {line:?} ({e})"));
    assert!(value.is_finite(), "値が有限数でない: {line:?}");

    let (name, labels) = match head.split_once('{') {
        Some((n, rest)) => {
            let inner = rest
                .strip_suffix('}')
                .unwrap_or_else(|| panic!("ラベルの閉じ }} が無い: {line:?}"));
            (n.to_string(), parse_labels(inner))
        }
        None => (head.to_string(), Vec::new()),
    };
    // メトリクス名: [a-zA-Z_:][a-zA-Z0-9_:]*
    let mut chars = name.chars();
    let first = chars
        .next()
        .unwrap_or_else(|| panic!("空のメトリクス名: {line:?}"));
    assert!(
        first.is_ascii_alphabetic() || first == '_' || first == ':',
        "メトリクス名の先頭が不正: {name:?}"
    );
    assert!(
        chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':'),
        "メトリクス名に不正文字: {name:?}"
    );
    (name, labels, value)
}

struct Scrape {
    types: BTreeMap<String, String>,
    samples: Vec<(String, Vec<(String, String)>, f64)>,
    raw: String,
}

fn scrape(text: &str) -> Scrape {
    let mut types = BTreeMap::new();
    let mut helps = BTreeMap::new();
    let mut samples = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, ty) = rest
                .split_once(' ')
                .unwrap_or_else(|| panic!("# TYPE が不完全: {line:?}"));
            assert!(
                matches!(
                    ty,
                    "counter" | "gauge" | "histogram" | "summary" | "untyped"
                ),
                "未知の TYPE: {line:?}"
            );
            assert!(
                types.insert(name.to_string(), ty.to_string()).is_none(),
                "# TYPE が重複: {name}"
            );
            continue;
        }
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let name = rest.split_once(' ').map(|(n, _)| n).unwrap_or(rest);
            helps.insert(name.to_string(), ());
            continue;
        }
        assert!(!line.starts_with('#'), "未知のコメント行: {line:?}");
        samples.push(parse_sample(line));
    }

    // 全サンプルの family に TYPE と HELP があること。
    for (name, _, _) in &samples {
        let family = if let Some(base) = name
            .strip_suffix("_bucket")
            .or_else(|| name.strip_suffix("_sum"))
            .or_else(|| name.strip_suffix("_count"))
        {
            if types.contains_key(base) {
                base
            } else {
                name.as_str()
            }
        } else {
            name.as_str()
        };
        assert!(
            types.contains_key(family),
            "TYPE の無いメトリクス: {name} (family {family})"
        );
        assert!(helps.contains_key(family), "HELP の無いメトリクス: {name}");
    }

    Scrape {
        types,
        samples,
        raw: text.to_string(),
    }
}

#[tokio::test]
async fn metrics_are_strict_prometheus_text_format() {
    // ラベル値に Prometheus で特別扱いされる文字を全部入れる。
    let model = "m\"b\\c\nd\te\rf\u{1}{}";
    let app = app(model, None);

    let r = request(&app, "GET", "/metrics").await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(
        r.header("content-type")
            .is_some_and(|v| v.starts_with("text/plain") && v.contains("version=0.0.4")),
        "content-type: {:?}",
        r.header("content-type")
    );

    let s = scrape(&r.text());

    // モデル名ラベルの完全一致 (改行は \n、CR/タブ/制御文字は空白)。
    let expected = r#"denno_model_info{model="m\"b\\c\nd e f {}"} 1"#;
    assert!(
        s.raw.lines().any(|l| l == expected),
        "model ラベルのエスケープが仕様どおりでない。期待: {expected:?}\n--- 実際 ---\n{}",
        s.raw
    );

    // 生の改行・CR がラベル内に漏れていない (行数が増えていない)。
    assert!(
        !s.raw.contains("m\"b\\c\nd"),
        "model ラベルに生の改行が残っている"
    );

    // 重複サンプル (同じ name + 同じラベル列) が無いこと。
    let mut seen: BTreeMap<String, ()> = BTreeMap::new();
    for (name, labels, _) in &s.samples {
        let key = format!("{name}{labels:?}");
        assert!(
            seen.insert(key.clone(), ()).is_none(),
            "重複サンプル: {key}"
        );
    }

    // counter は _total で終わる (本サーバの命名規約)。
    for (name, ty) in &s.types {
        if ty == "counter" {
            assert!(
                name.ends_with("_total"),
                "counter が _total で終わらない: {name}"
            );
        }
    }

    // ヒストグラム: バケットは累積単調、+Inf は _count と一致、_sum は有限。
    for base in ["denno_ttft_seconds", "denno_tpot_seconds"] {
        assert_eq!(s.types.get(base).map(String::as_str), Some("histogram"));
        let mut cum = Vec::new();
        let mut count = None;
        let mut inf = None;
        let mut sum = None;
        for (name, labels, value) in &s.samples {
            if name == &format!("{base}_count") {
                count = Some(*value);
            } else if name == &format!("{base}_sum") {
                sum = Some(*value);
            } else if name == &format!("{base}_bucket") {
                let le = labels
                    .iter()
                    .find(|(k, _)| k == "le")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| panic!("{base}_bucket に le ラベルが無い"));
                if le == "+Inf" {
                    inf = Some(*value);
                } else {
                    cum.push(*value);
                }
            }
        }
        assert!(
            sum.is_some_and(f64::is_finite),
            "{base}: _sum が無い/非有限"
        );
        assert!(
            cum.windows(2).all(|w| w[0] <= w[1]),
            "{base}: バケットが累積でない: {cum:?}"
        );
        assert_eq!(count, inf, "{base}: +Inf と _count が不一致");
    }

    // 2 回目スクレイプで counter は単調、値は有限のまま。
    let r2 = request(&app, "GET", "/metrics").await;
    assert_eq!(r2.status, StatusCode::OK);
    let s2 = scrape(&r2.text());
    let map1: BTreeMap<&str, f64> = s
        .samples
        .iter()
        .filter(|(n, _, _)| s.types.get(n).map(String::as_str) == Some("counter"))
        .map(|(n, _, v)| (n.as_str(), *v))
        .collect();
    let map2: BTreeMap<&str, f64> = s2
        .samples
        .iter()
        .filter(|(n, _, _)| s2.types.get(n).map(String::as_str) == Some("counter"))
        .map(|(n, _, v)| (n.as_str(), *v))
        .collect();
    for (name, v1) in &map1 {
        let v2 = map2.get(name).copied().unwrap_or(0.0);
        assert!(v2 >= *v1, "counter が単調でない: {name} {v1} -> {v2}");
    }
}

/// 非有限 / 負 / 巨大のサンプルを直接与えても、`/metrics` は有限数だけを出す。
///
/// `metrics::record_completion` は公開 API (スケジューラの `finish_run` と同じ
/// 経路)。NaN / ±Inf / 負値 / u64 上限を流し込み、text exposition に
/// `NaN` / `Inf` の裸トークンや非有限値が漏れないことを固定する。
#[tokio::test]
async fn metrics_extreme_observations_never_emit_nan_or_inf() {
    use denno_server::metrics::{record_completion, CompletionSample};

    record_completion(&CompletionSample {
        input_tokens: u64::MAX,
        output_tokens: 0,
        cached_tokens: u64::MAX,
        ttft_secs: Some(f64::INFINITY),
        tpot_secs: Some(f64::NAN),
    });
    record_completion(&CompletionSample {
        input_tokens: 0,
        output_tokens: 1,
        cached_tokens: 0,
        ttft_secs: Some(-1.0),
        tpot_secs: Some(f64::NEG_INFINITY),
    });

    let app = app("denno-test", None);
    let r = request(&app, "GET", "/metrics").await;
    assert_eq!(r.status, StatusCode::OK);
    // parse_sample が「値は数値かつ有限」「裸の NaN/Inf トークンが無い」を検査する。
    let s = scrape(&r.text());

    // 比率は定義上 [0, 1]。
    for (name, _, v) in &s.samples {
        if name == "denno_kv_reuse_ratio" || name == "denno_prefix_cache_hit_rate" {
            assert!((0.0..=1.0).contains(v), "{name} が [0,1] の外: {v}");
        }
    }

    // ヒストグラムの +Inf バケットと _count は一致し、_sum は有限。
    for base in ["denno_ttft_seconds", "denno_tpot_seconds"] {
        let mut total = None;
        let mut inf = None;
        let mut sum = None;
        for (name, labels, v) in &s.samples {
            if name == &format!("{base}_count") {
                total = Some(*v);
            } else if name == &format!("{base}_sum") {
                sum = Some(*v);
            } else if name == &format!("{base}_bucket")
                && labels.iter().any(|(k, val)| k == "le" && val == "+Inf")
            {
                inf = Some(*v);
            }
        }
        assert!(sum.is_some_and(f64::is_finite), "{base}: _sum が非有限");
        assert_eq!(total, inf, "{base}: +Inf と _count が不一致");
        assert!(
            total.unwrap_or(0.0) > 0.0,
            "{base}: 極端サンプルが count に計上されていない"
        );
    }
}

#[tokio::test]
async fn metrics_model_label_with_pathological_names_stays_one_line() {
    for model in [
        "",
        "plain",
        "\"",
        "\\",
        "\n",
        "\r\n",
        "a\\\"b",
        "\u{1}\u{2}\u{1f}\u{7f}",
        "line1\nline2\nline3",
    ] {
        let app = app(model, None);
        let r = request(&app, "GET", "/metrics").await;
        assert_eq!(r.status, StatusCode::OK, "model = {model:?}");
        let s = scrape(&r.text());
        // ちょうど 1 本の denno_model_info 行。
        let n = s
            .samples
            .iter()
            .filter(|(name, _, _)| name == "denno_model_info")
            .count();
        assert_eq!(n, 1, "model = {model:?}: denno_model_info 行数 = {n}");
        // 生の CR がどこにも残っていない。
        assert!(
            !s.raw.contains('\r'),
            "model = {model:?}: 生の CR が残っている"
        );
    }
}
