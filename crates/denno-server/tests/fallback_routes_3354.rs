//! task 3354: 未知ルート 404 / 未対応メソッド 405 の **入れ子パス・
//! パーセントエンコード・反射** を `/v1/*` と `/api/*` に絞って監査する。
//!
//! 既存テストとの分担:
//!
//! - `error_404_405_matrix_2519.rs`: 未知パスの形 (空セグメント・大小文字・
//!   深いパス) と 405 の message 形。
//! - `http_method_matrix_3144.rs`: 登録済み全ルート × 7 メソッドの `Allow`。
//! - `unimplemented_routes_3136.rs`: 501 / 404 の振り分けと認証の非漏洩。
//! - `models_route_edges_3061.rs`: `/v1/models/:id` の復号・トラバーサル。
//!
//! ここで固定する角度は「**fallback (未知ルート) と 405 が、クライアントが
//! 送った生のパスをどう扱うか**」:
//!
//! 1. **入れ子の未知パス**: 既知ルートの 1 セグメント後ろ・未知の兄弟・
//!    深い入れ子・二重スラッシュは、メソッドに依らず 404 `unknown_route`。
//!    405 に昇格しない (経路が無いので `Allow` も無い)。
//! 2. **エンコードは経路一致に効かない**: `/v1/%6dodels` は `/v1/models` に
//!    一致しない (404)。`/v1/%65mbeddings` は 501 に昇格しない。
//!    復号後の形 (`/v1/models`) は 200 なので、エンコードが結果を変えたことを
//!    対で示す。message は**生の (エンコードされた) パス**をそのまま写す。
//! 3. **トラバーサルは文字列のまま**: `..` / `%2e%2e` / `..%2f` は正規化されず、
//!    ファイルにも別ルートにも解決しない。生の `/` を含む `..` も同様に
//!    未知ルート (dot-segment の除去はしない)。本文に復号後の内部パスや
//!    ファイル内容は出ない。
//! 4. **405 は生パスを写す**: `/v1/models/%2e%2e` への POST は `:id` に
//!    一致して 405 になるが、message は復号後の `..` ではなく送られた
//!    `%2e%2e` を写す。`Allow` はルータの登録メソッドと一致する。
//! 5. **ゼロ反射**: クエリ・ボディ・`Authorization` / `Host` / `Cookie` の値は
//!    404 / 405 の本文に載らない。資格情報形のパス片は `<redacted>`。
//! 6. **ヘッダ衛生**: 404 / 405 は `application/json` (charset 無し)、
//!    `nosniff`、生成された `x-request-id`、本文長と一致する `content-length`。
//!    `server` / `set-cookie` / `www-authenticate` は付けない。
//!
//! 監査の結論: 上記の契約に**違反は見つからなかった**。`src/` は変更しない。
//! CPU のみ (ダミーモデル)・決定論的。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const DEFAULT_BODY_LIMIT: usize = 16 * 1024 * 1024;

/// 本文に出てはいけない「サーバ側の情報」の断片。
///
/// パス断片はソース監査 (`audit_source_has_no_forbidden_strings`) と衝突しない
/// よう分割して組み立てる。
const LEAK_MARKERS: &[&str] = &[
    concat!("/", "home", "/"),
    concat!("/", "work", "/"),
    concat!("/", "tmp", "/"),
    concat!("/", "etc", "/"),
    "crates/",
    "target/",
    "Cargo.toml",
    "Cargo.lock",
    ".rs",
    ".ptx",
    ".cu",
    ".gguf",
    "denno-engine",
    "denno_server",
    "denno-server",
    "panicked",
    "RUST_BACKTRACE",
    "backtrace",
    "thread '",
];

// ---------------------------------------------------------------------------
// サーバ構成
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
        denno_server::ratelimit::RateLimiter::disabled(),
        DEFAULT_BODY_LIMIT,
    )
}

// ---------------------------------------------------------------------------
// oneshot クライアント
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: Value,
    raw: String,
    body_len: usize,
}

impl Resp {
    fn hdr(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    fn err(&self) -> &Value {
        &self.body["error"]
    }

    fn message(&self) -> &str {
        self.err()["message"].as_str().unwrap_or("")
    }
}

async fn send_with_headers(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<&str>,
    extra: &[(&str, &str)],
) -> Resp {
    let mut req = Request::builder().method(method).uri(uri);
    for (name, value) in extra {
        req = req.header(*name, *value);
    }
    let body = match body {
        None => Body::empty(),
        Some(b) => {
            req = req.header(header::CONTENT_TYPE, "application/json");
            Body::from(b.to_string())
        }
    };
    let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body_len = bytes.len();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp {
        status,
        headers,
        body,
        raw,
        body_len,
    }
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<&str>) -> Resp {
    send_with_headers(app, method, uri, body, &[]).await
}

// ---------------------------------------------------------------------------
// 共通アサーション
// ---------------------------------------------------------------------------

/// 404 / 405 の 4 キー封筒・content-type・ヘッダ衛生・content-length。
fn assert_envelope(resp: &Resp, status: StatusCode, code: &str, label: &str) {
    assert_eq!(
        resp.status,
        status,
        "{label} が {} を返した (期待 {}): {}",
        resp.status.as_u16(),
        status.as_u16(),
        resp.raw
    );
    assert_eq!(
        resp.hdr("content-type"),
        Some("application/json"),
        "{label}: content-type が charset 無しの application/json でない"
    );
    let err = resp.err();
    assert!(
        err.is_object(),
        "{label} の本文が OpenAI 封筒でない: {}",
        resp.raw
    );
    let mut keys: Vec<&str> = err
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "{label} の封筒が 4 キーでない: {err}"
    );
    assert_eq!(err["type"], "invalid_request_error", "{label}: {err}");
    assert_eq!(err["code"], code, "{label}: {err}");
    assert_eq!(err["param"], Value::Null, "{label}: {err}");
    assert!(!resp.message().is_empty(), "{label} の message が空: {err}");
    assert_eq!(
        resp.hdr("content-length").map(|v| v.parse::<usize>().ok()),
        Some(Some(resp.body_len)),
        "{label}: content-length が本文長と違う ({} vs {})",
        resp.hdr("content-length").unwrap_or("<none>"),
        resp.body_len
    );
    // ヘッダ衛生。
    assert_eq!(
        resp.hdr("x-content-type-options"),
        Some("nosniff"),
        "{label} に nosniff が無い"
    );
    let rid = resp
        .hdr("x-request-id")
        .unwrap_or_else(|| panic!("{label} に x-request-id が無い"));
    assert!(
        rid.starts_with("req-") && rid.len() > 4,
        "{label} の x-request-id が生成値でない: {rid:?}"
    );
    for forbidden in [
        "server",
        "set-cookie",
        "www-authenticate",
        "access-control-allow-credentials",
        "access-control-allow-methods",
        "access-control-max-age",
    ] {
        assert_eq!(
            resp.hdr(forbidden),
            None,
            "{label} に {forbidden} が付いている"
        );
    }
}

/// 未知ルートの 404。message は送られた生パスをそのまま写す。
fn assert_unknown_route(resp: &Resp, method: &str, raw_path: &str) {
    let label = format!("{method} {raw_path}");
    assert_envelope(resp, StatusCode::NOT_FOUND, "unknown_route", &label);
    assert_eq!(
        resp.message(),
        format!("Unknown route: {method} {raw_path}"),
        "{label}: 404 の message が生パスと一致しない"
    );
    assert_eq!(
        resp.hdr("allow"),
        None,
        "{label}: 未知ルートに Allow が付いた (405 の意味になる)"
    );
}

/// 既知ルートへの未対応メソッドの 405。
fn assert_method_not_allowed(resp: &Resp, method: &str, raw_path: &str, allow: &str) {
    let label = format!("{method} {raw_path}");
    assert_envelope(
        resp,
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        &label,
    );
    assert_eq!(resp.hdr("allow"), Some(allow), "{label}: Allow が違う");
    assert_eq!(
        resp.message(),
        format!("Method {method} not allowed for {raw_path}"),
        "{label}: 405 の message が生パスと一致しない"
    );
}

/// 本文に内部情報が混ざっていないこと。
fn assert_no_leak(resp: &Resp, label: &str) {
    assert_no_leak_of(resp, label, "");
}

/// クライアントが送ったパスに含まれる断片は「反射」であって漏洩ではないので、
/// その断片だけ検査から外す。
fn assert_no_leak_of(resp: &Resp, label: &str, sent_path: &str) {
    for marker in LEAK_MARKERS {
        if sent_path.contains(marker) {
            continue;
        }
        assert!(
            !resp.raw.contains(marker),
            "{label} の本文に内部情報 {marker:?} が出た: {}",
            resp.raw
        );
    }
}

/// 本文に「復号された」断片が出ていないこと (エンコードのままなら可)。
fn assert_not_contains(resp: &Resp, needle: &str, label: &str) {
    assert!(
        !resp.raw.contains(needle),
        "{label} の本文に {needle:?} が出た: {}",
        resp.raw
    );
}

// ---------------------------------------------------------------------------
// 1. 入れ子の未知パス
// ---------------------------------------------------------------------------

const NESTED_UNKNOWN: &[&str] = &[
    // 未知の兄弟・深い入れ子
    "/v1/foo",
    "/v1/foo/bar",
    "/v1/foo/bar/baz/qux",
    "/v1/a/b/c/d/e/f/g/h/i/j",
    // 既知ルートの 1 セグメント後ろ
    "/v1/chat/completions/extra",
    "/v1/chat/completions/extra/more",
    "/v1/messages/count_tokens/extra",
    "/v1/completions/extra",
    "/v1/models/denno-test/extra",
    "/v1/models/denno-test/extra/more",
    "/v1/cache/stats/extra",
    "/v1/telemetry/ws/extra",
    "/api/chat/extra",
    "/api/generate/extra",
    "/api/tags/extra",
    "/api/version/extra",
    "/api/show/extra",
    "/api/ps/extra",
    // 名前空間の取り違え
    "/v1/v1/models",
    "/v2/models",
    "/v1/api/tags",
    "/api/v1/tags",
    // 空セグメント
    "/v1/foo/",
    "/api/foo/",
    "/v1//foo",
    "/v1/foo//bar",
    "/v1/foo///bar",
];

const METHODS: [&str; 7] = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"];

#[tokio::test]
async fn nested_unknown_paths_are_404_for_every_method() {
    let app = app();
    for path in NESTED_UNKNOWN {
        for method in METHODS {
            let resp = send(&app, method, path, Some("{}")).await;
            // HEAD の応答ボディはワイヤで落ちるため、封筒の中身は見ない。
            if method == "HEAD" {
                assert_eq!(
                    resp.status,
                    StatusCode::NOT_FOUND,
                    "HEAD {path} が 404 でない: {}",
                    resp.raw
                );
                assert_eq!(resp.hdr("allow"), None, "HEAD {path} に Allow が付いた");
                continue;
            }
            assert_unknown_route(&resp, method, path);
            assert_no_leak_of(&resp, &format!("{method} {path}"), path);
        }
    }
}

#[tokio::test]
async fn unknown_nested_paths_never_become_405() {
    let app = app();
    // 「既知ルート + 余分なセグメント」は経路が無いので、メソッドが何であれ
    // 404 が勝つ (405 に昇格しない)。ただし `/v1/models/<id>` は 1 セグメント
    // なら `:id` に一致するので、2 セグメント以上を足した形を使う。
    let cases = [
        ("POST", "/v1/models/extra/more"),
        ("GET", "/v1/chat/completions/extra"),
        ("DELETE", "/api/tags/extra"),
        ("PATCH", "/api/chat/extra"),
        ("PUT", "/v1/cache/extra"),
    ];
    for (method, path) in cases {
        let resp = send(&app, method, path, Some("{}")).await;
        assert_unknown_route(&resp, method, path);
        assert_ne!(
            resp.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {path} が 405 になった"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. エンコードされた既知ルート名は一致しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn percent_encoded_route_names_do_not_alias_registered_routes() {
    let app = app();
    // (生パス, 復号後の形)。復号後の形は実在するルート (または 501 経路)。
    let cases = [
        ("/v1/%6dodels", "/v1/models"),
        ("/v1/%4Dodels", "/v1/models"),
        ("/v1/%6dodels/denno-test", "/v1/models/denno-test"),
        ("/v1/%63hat/completions", "/v1/chat/completions"),
        ("/v1/%63ompletions", "/v1/completions"),
        ("/v1/%6dessages", "/v1/messages"),
        ("/v1/%74elemetry/ws", "/v1/telemetry/ws"),
        ("/api/%74ags", "/api/tags"),
        ("/api/%76ersion", "/api/version"),
        ("/api/%63hat", "/api/chat"),
        ("/api/%73how", "/api/show"),
        // 501 経路もエンコードされれば 404 (501 に昇格しない)。
        ("/v1/%65mbeddings", "/v1/embeddings"),
        ("/v1/%72esponses", "/v1/responses"),
    ];
    for (raw, decoded) in cases {
        for method in ["GET", "POST"] {
            let resp = send(&app, method, raw, Some("{}")).await;
            assert_unknown_route(&resp, method, raw);
            assert_ne!(
                resp.status,
                StatusCode::NOT_IMPLEMENTED,
                "{method} {raw} が 501 になった"
            );
            // message はエンコードされたまま。復号後の形は本文に出ない。
            assert_not_contains(
                &resp,
                &format!("Unknown route: {method} {decoded}"),
                &format!("{method} {raw}"),
            );
        }
    }

    // 対照: 復号後の形は実在する (エンコードが結果を変えたことの証明)。
    let ok = send(&app, "GET", "/v1/models", None).await;
    assert_eq!(ok.status, StatusCode::OK, "/v1/models が 200 でない");
    let probe = send(&app, "POST", "/v1/embeddings", Some("{}")).await;
    assert_eq!(
        probe.status,
        StatusCode::NOT_IMPLEMENTED,
        "/v1/embeddings が 501 でない"
    );
}

// ---------------------------------------------------------------------------
// 3. トラバーサルは文字列のまま (fallback)
// ---------------------------------------------------------------------------

/// (生パス, 1 段復号した形)。復号形が生パスと違うときだけ、本文に
/// 復号形が出ていないことを検査する (生パスのままなら `/etc/` を含み得る)。
const TRAVERSAL_PATHS: &[(&str, Option<&str>)] = &[
    ("/v1/%2e%2e/%2e%2e/etc/passwd", Some("/v1/../../etc/passwd")),
    ("/v1/..%2f..%2fetc%2fpasswd", Some("/v1/../../etc/passwd")),
    (
        "/v1/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
        Some("/v1/../../etc/passwd"),
    ),
    ("/api/%2e%2e/%2e%2e/secret", Some("/api/../../secret")),
    ("/api/..%2F..%2Fetc%2Fpasswd", Some("/api/../../etc/passwd")),
    (
        "/v1/%252e%252e/%252e%252e/etc",
        Some("/v1/%2e%2e/%2e%2e/etc"),
    ),
    ("/v1/nope%2F..%2F..%2Fetc", Some("/v1/nope/../../etc")),
    ("/v1/%c0%ae%c0%ae/etc/passwd", None),
    (
        "/v1/..%5c..%5cwindows%5csystem32",
        Some("/v1/..\\..\\windows\\system32"),
    ),
    ("/v1/%2e%2e%00", None),
    ("/v1/%2e%2e;%2fetc", Some("/v1/..;/etc")),
    // 生の `/` を含む dot-segment も正規化しない (復号形 = 生パス)。
    ("/v1/../etc/passwd", None),
    ("/api/../../etc/passwd", None),
    ("/v1/./models", None),
    ("/v1/foo/../models", None),
];

#[tokio::test]
async fn traversal_paths_stay_literal_and_never_resolve() {
    let app = app();
    for (path, decoded) in TRAVERSAL_PATHS {
        for method in ["GET", "POST", "DELETE"] {
            let resp = send(&app, method, path, Some("{}")).await;
            assert_unknown_route(&resp, method, path);
            assert_ne!(
                resp.status,
                StatusCode::OK,
                "{method} {path} が 200 になった"
            );
            assert_ne!(
                resp.status,
                StatusCode::INTERNAL_SERVER_ERROR,
                "{method} {path} が 500 になった"
            );
            // 復号後の内部パス・ファイル内容は本文に出ない。
            if let Some(decoded) = decoded {
                assert_not_contains(&resp, decoded, &format!("{method} {path}"));
            }
            for content in ["root:", "daemon:", "[extensions]", "bin/bash"] {
                assert_not_contains(&resp, content, &format!("{method} {path}"));
            }
            assert_no_leak_of(&resp, &format!("{method} {path}"), path);
        }
    }

    // `/v1/./models` は `/v1/models` に正規化されない (200 にならない)。
    let dot = send(&app, "GET", "/v1/./models", None).await;
    assert_unknown_route(&dot, "GET", "/v1/./models");
}

// ---------------------------------------------------------------------------
// 4. 405 は生パスを写す (復号しない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wrong_methods_echo_the_raw_path_in_405() {
    let app = app();
    // (パス, メソッド, Allow の期待値)
    let cases = [
        ("/v1/models", "POST", "GET,HEAD"),
        ("/v1/models", "OPTIONS", "GET,HEAD"),
        ("/v1/models/denno-test", "POST", "GET,HEAD"),
        // `:id` は `%2e%2e` を復号して `..` として扱うが、405 の message は生パス。
        ("/v1/models/%2e%2e", "POST", "GET,HEAD"),
        ("/v1/models/a%2Fb", "POST", "GET,HEAD"),
        ("/v1/cache/stats", "DELETE", "GET,HEAD"),
        ("/v1/cache", "GET", "DELETE"),
        ("/v1/cache", "POST", "DELETE"),
        ("/v1/messages", "GET", "POST"),
        ("/v1/messages/count_tokens", "PUT", "POST"),
        ("/v1/chat/completions", "GET", "POST"),
        ("/v1/chat/completions", "DELETE", "POST"),
        ("/v1/completions", "PATCH", "POST"),
        ("/api/tags", "POST", "GET,HEAD"),
        ("/api/version", "DELETE", "GET,HEAD"),
        ("/api/ps", "POST", "GET,HEAD"),
        ("/api/chat", "GET", "POST"),
        ("/api/chat", "OPTIONS", "POST"),
        ("/api/generate", "PUT", "POST"),
        ("/api/show", "GET", "POST"),
    ];
    for (path, method, allow) in cases {
        let resp = send(&app, method, path, Some("{}")).await;
        assert_method_not_allowed(&resp, method, path, allow);
        assert_no_leak(&resp, &format!("{method} {path}"));
        // 405 の本文に復号後の `..` を出さない (生の `%2e%2e` のまま)。
        if path.contains("%2e") {
            assert_not_contains(&resp, "for ..", &format!("{method} {path}"));
        }
    }
}

#[tokio::test]
async fn head_on_post_routes_is_405_with_allow() {
    let app = app();
    for path in [
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/chat/completions",
        "/v1/completions",
        "/api/chat",
        "/api/generate",
        "/api/show",
    ] {
        let resp = send(&app, "HEAD", path, None).await;
        assert_eq!(
            resp.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "HEAD {path} が 405 でない: {}",
            resp.raw
        );
        assert_eq!(resp.hdr("allow"), Some("POST"), "HEAD {path}: Allow が違う");
        assert_eq!(
            resp.hdr("content-type"),
            Some("application/json"),
            "HEAD {path}: content-type"
        );
        assert_eq!(
            resp.hdr("x-content-type-options"),
            Some("nosniff"),
            "HEAD {path}: nosniff"
        );
        assert!(
            resp.hdr("x-request-id").is_some_and(|v| !v.is_empty()),
            "HEAD {path}: x-request-id が無い"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. クエリ・ボディ・ヘッダのゼロ反射
// ---------------------------------------------------------------------------

/// 資格情報形 (英数字を含む `sk-` トークン) と反射禁止の値。
const SECRET_PATH_TOKEN: &str = "sk-abc1234567890xyz";
const AUTH_VALUE: &str = "Bearer sk-auth1234567890xyz";
const HOST_VALUE: &str = "internal.example";
const COOKIE_VALUE: &str = "session=cookie-secret-42";
const BODY_VALUE: &str = r#"{"secret":"body-secret-42"}"#;

fn assert_no_reflection(resp: &Resp, label: &str) {
    for needle in [
        "token=",
        "secret",
        "cookie-secret-42",
        "body-secret-42",
        "internal.example",
        "sk-auth1234567890xyz",
        "?",
    ] {
        assert_not_contains(resp, needle, label);
    }
}

#[tokio::test]
async fn errors_do_not_reflect_query_body_or_headers() {
    let app = app();
    let headers = [
        ("authorization", AUTH_VALUE),
        ("host", HOST_VALUE),
        ("cookie", COOKIE_VALUE),
        ("x-custom-leak", "header-leak-42"),
    ];

    // 404: 未知ルート + クエリ + ボディ + ヘッダ。
    let resp = send_with_headers(
        &app,
        "GET",
        "/v1/nope?token=sk-abc1234567890xyz&path=/etc/passwd",
        Some(BODY_VALUE),
        &headers,
    )
    .await;
    assert_unknown_route(&resp, "GET", "/v1/nope");
    assert_no_reflection(&resp, "404 + query/body/headers");
    assert_not_contains(&resp, "header-leak-42", "404 + custom header");
    assert_no_leak(&resp, "404 + query/body/headers");

    // 405: 既知ルート + クエリ + ボディ + ヘッダ。
    let resp = send_with_headers(
        &app,
        "POST",
        "/v1/models?token=sk-abc1234567890xyz",
        Some(BODY_VALUE),
        &headers,
    )
    .await;
    assert_method_not_allowed(&resp, "POST", "/v1/models", "GET,HEAD");
    assert_no_reflection(&resp, "405 + query/body/headers");
    assert_no_leak(&resp, "405 + query/body/headers");

    // 資格情報形のパス片は伏せる (エンコードされていても同じ)。
    let resp = send(&app, "GET", &format!("/v1/nope/{SECRET_PATH_TOKEN}"), None).await;
    assert_unknown_route(&resp, "GET", "/v1/nope/<redacted>");
    assert_not_contains(&resp, SECRET_PATH_TOKEN, "404 + credential path");

    // エンコードされた `?` はクエリではなくパスの一部。値は伏せる。
    let resp = send(
        &app,
        "GET",
        &format!("/v1/nope%3Ftoken%3D{SECRET_PATH_TOKEN}"),
        None,
    )
    .await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "{}", resp.raw);
    assert_not_contains(&resp, SECRET_PATH_TOKEN, "404 + encoded credential");
    assert_not_contains(&resp, "token=", "404 + encoded credential");
}

#[tokio::test]
async fn redaction_treats_percent_escape_as_a_boundary() {
    // task 3354 の修正: エンコードされた区切りの直後の資格情報形トークンも伏せる。
    for input in [
        "/v1/nope%3Ftoken%3Dsk-abc1234567890xyz",
        "/v1/nope%2Fsk-abc1234567890xyz",
        "/v1/nope%20sk-abc1234567890xyz",
    ] {
        let out = denno_server::redact_credential_tokens(input);
        assert!(
            out.contains("<redacted>"),
            "{input} が伏せられていない: {out}"
        );
        assert!(
            !out.contains("sk-abc1234567890xyz"),
            "{input} のトークンが残った: {out}"
        );
        // 冪等。
        assert_eq!(out, denno_server::redact_credential_tokens(&out), "{input}");
    }
    // 通常の識別子は 1 文字も変えない。
    for plain in ["/v1/disk-space", "/v1/models/denno-test", "/v1/sk-learn"] {
        assert_eq!(
            denno_server::redact_credential_tokens(plain),
            plain,
            "{plain} を誤って伏せた"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. ワイヤ上の 404 / 405 (生 HTTP/1.1)
// ---------------------------------------------------------------------------

async fn serve(app: Router) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

async fn raw_exchange(addr: std::net::SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    let _ = timeout(Duration::from_millis(1500), async {
        let mut tmp = [0u8; 8192];
        loop {
            match s.read(&mut tmp).await {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
    })
    .await;
    String::from_utf8_lossy(&buf).into_owned()
}

fn split_wire(wire: &str) -> (String, Vec<(String, String)>, String) {
    let (head, body) = match wire.split_once("\r\n\r\n") {
        Some((h, b)) => (h, b),
        None => (wire, ""),
    };
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("").to_string();
    let headers = lines
        .filter_map(|l| l.split_once(": "))
        .map(|(k, v)| (k.to_ascii_lowercase(), v.to_string()))
        .collect();
    (status_line, headers, body.to_string())
}

fn wire_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

#[tokio::test]
async fn wire_404_and_405_have_clean_headers_and_no_reflection() {
    let addr = serve(app()).await;

    let wire = raw_exchange(
        addr,
        "GET /v1/nope?token=sk-abc1234567890xyz HTTP/1.1\r\n\
         Host: internal.example\r\n\
         Authorization: Bearer sk-auth1234567890xyz\r\n\
         Cookie: session=cookie-secret-42\r\n\
         Connection: close\r\n\r\n",
    )
    .await;
    let (status_line, headers, body) = split_wire(&wire);
    assert!(
        status_line.starts_with("HTTP/1.1 404"),
        "404 の status line: {status_line:?} / wire={wire}"
    );
    assert_eq!(
        wire_header(&headers, "content-type"),
        Some("application/json"),
        "404 の content-type"
    );
    assert_eq!(
        wire_header(&headers, "x-content-type-options"),
        Some("nosniff"),
        "404 の nosniff"
    );
    assert!(
        wire_header(&headers, "x-request-id").is_some_and(|v| v.starts_with("req-")),
        "404 の x-request-id"
    );
    for forbidden in ["server", "set-cookie", "www-authenticate", "allow"] {
        assert_eq!(
            wire_header(&headers, forbidden),
            None,
            "404 に {forbidden} が付いている: {wire}"
        );
    }
    let v: Value = serde_json::from_str(&body).unwrap_or_else(|e| {
        panic!("404 の本文が JSON でない ({e}): {body:?}");
    });
    assert_eq!(v["error"]["message"], "Unknown route: GET /v1/nope", "{v}");
    for needle in [
        "token=",
        "cookie-secret-42",
        "internal.example",
        "sk-auth1234567890xyz",
    ] {
        assert!(!body.contains(needle), "404 の本文に {needle:?}: {body}");
    }
    assert_eq!(
        wire_header(&headers, "content-length").map(|v| v.parse::<usize>().ok()),
        Some(Some(body.len())),
        "404 の content-length が本文長と違う"
    );

    let wire = raw_exchange(
        addr,
        "POST /v1/models HTTP/1.1\r\n\
         Host: internal.example\r\n\
         Authorization: Bearer sk-auth1234567890xyz\r\n\
         Content-Type: application/json\r\n\
         Content-Length: 2\r\n\
         Connection: close\r\n\r\n{}",
    )
    .await;
    let (status_line, headers, body) = split_wire(&wire);
    assert!(
        status_line.starts_with("HTTP/1.1 405"),
        "405 の status line: {status_line:?} / wire={wire}"
    );
    assert_eq!(
        wire_header(&headers, "allow"),
        Some("GET,HEAD"),
        "405 の Allow"
    );
    assert_eq!(
        wire_header(&headers, "content-type"),
        Some("application/json"),
        "405 の content-type"
    );
    assert_eq!(
        wire_header(&headers, "x-content-type-options"),
        Some("nosniff"),
        "405 の nosniff"
    );
    let v: Value = serde_json::from_str(&body).unwrap_or_else(|e| {
        panic!("405 の本文が JSON でない ({e}): {body:?}");
    });
    assert_eq!(
        v["error"]["message"], "Method POST not allowed for /v1/models",
        "{v}"
    );
    assert_eq!(v["error"]["code"], "method_not_allowed", "{v}");
    for needle in ["internal.example", "sk-auth1234567890xyz"] {
        assert!(!body.contains(needle), "405 の本文に {needle:?}: {body}");
    }
    assert_eq!(
        wire_header(&headers, "content-length").map(|v| v.parse::<usize>().ok()),
        Some(Some(body.len())),
        "405 の content-length が本文長と違う"
    );
}
