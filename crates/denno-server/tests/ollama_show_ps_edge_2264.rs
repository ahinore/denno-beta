//! task 2264: Ollama 照会系メタデータ (`/api/tags` / `/api/ps` /
//! `/api/version` / `/api/show`) の契約エッジテスト。
//!
//! `ollama_show_ps_edge_1269.rs` が `/api/show` / `/api/ps` の入力境界を、
//! `ollama_routes_edge_1714.rs` が 405 封筒と認証を、`ollama_meta_1511.rs` が
//! スキーマを見る。こちらは重ならない角度だけを固定する:
//!
//! - **ヘッダ衛生の全ステータス横断**: 200 / 400 / 404 / 401 / 405 のどれでも
//!   `x-content-type-options: nosniff` と `x-request-id` (1 本) が付き、
//!   `cache-control` は付かない (メタデータ経路は推論でもキャッシュ管理でも
//!   ないので `no-store` の対象外)。`content-type` は 2xx だけ
//!   `application/json; charset=utf-8`、エラーは charset 無し。
//! - **`/api/show` の型境界**: `model` / `name` が文字列以外なら 400。
//!   メッセージは `invalid request body` で始まり、入力値は引用符ごと伏せられる。
//! - **未知フィールドと重複キー**: 未知キーは無視、重複 `model` は後勝ち。
//! - **GET メタデータのクエリ / ボディ無視**: クエリも要求ボディも出力に影響しない。
//! - **パスの厳密一致**: 末尾スラッシュや大小違いは 405 ではなく 404。
//!
//! 期待値は `src/ollama.rs` と `src/lib.rs` の `header_hygiene` /
//! `method_not_allowed` の現実装を読んで固定したもので、実装は変更しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const KEY: &str = "edge-key-2264";

fn state_with_key(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_with_key(key: Option<&str>) -> Router {
    denno_server::router(state_with_key(key))
}

fn app() -> Router {
    app_with_key(None)
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
    body_len: usize,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }

    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    }

    fn header_count(&self, name: &str) -> usize {
        self.headers.get_all(name).iter().count()
    }

    fn error_message(&self) -> String {
        self.json()["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error キーが文字列でない: {:?}", self.body))
            .to_string()
    }
}

async fn send(app: &Router, method: &str, uri: &str, extra: &[(&str, &str)], body: &str) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in extra {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body_len = bytes.len();
    Resp {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
        body_len,
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], "").await
}

async fn post_show(app: &Router, body: &str) -> Resp {
    send(
        app,
        "POST",
        "/api/show",
        &[(header::CONTENT_TYPE.as_str(), "application/json")],
        body,
    )
    .await
}

fn sorted_keys(v: &Value) -> Vec<String> {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("オブジェクトでない: {v}"));
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    keys.sort_unstable();
    keys
}

/// 全ステータス共通のヘッダ契約。
///
/// - `x-content-type-options: nosniff` が常に 1 本。
/// - `x-request-id` が常に 1 本 (`log_requests` 層)。
/// - `cache-control` が無い (メタデータ経路は `no-store` の対象外)。
/// - `www-authenticate` を出さない (資格情報の方式を漏らさない)。
/// - `content-length` があれば本文バイト数と一致する。
fn assert_common_headers(r: &Resp, what: &str) {
    assert_eq!(
        r.header("x-content-type-options").as_deref(),
        Some("nosniff"),
        "{what}: nosniff"
    );
    assert_eq!(
        r.header_count("x-content-type-options"),
        1,
        "{what}: nosniff の本数"
    );
    assert_eq!(
        r.header_count("x-request-id"),
        1,
        "{what}: x-request-id の本数"
    );
    assert!(
        r.header("x-request-id").is_some_and(|v| !v.is_empty()),
        "{what}: x-request-id が空"
    );
    assert!(
        r.header("cache-control").is_none(),
        "{what}: cache-control が付いている"
    );
    assert!(
        r.header("www-authenticate").is_none(),
        "{what}: www-authenticate が付いている"
    );
    if let Some(len) = r.header("content-length") {
        assert_eq!(
            len.parse::<usize>()
                .unwrap_or_else(|_| panic!("{what}: content-length = {len}")),
            r.body_len,
            "{what}: content-length と本文長が違う"
        );
    }
}

/// 成功応答 (2xx) のヘッダ + 本文整形。
fn assert_success(r: &Resp, what: &str) {
    assert_eq!(
        r.header("content-type").as_deref(),
        Some("application/json; charset=utf-8"),
        "{what}"
    );
    assert_common_headers(r, what);
    assert_eq!(
        r.body.lines().count(),
        1,
        "{what}: 本文が 1 行でない: {:?}",
        r.body
    );
    assert!(!r.body.ends_with('\n'), "{what}: 末尾に改行がある");
}

/// エラー応答のヘッダ + Ollama 封筒 (`{"error": "..."}` のみ)。
fn assert_ollama_error(r: &Resp, what: &str) {
    assert_eq!(
        r.header("content-type").as_deref(),
        Some("application/json"),
        "{what}"
    );
    assert_common_headers(r, what);
    assert_eq!(
        sorted_keys(&r.json()),
        vec!["error".to_string()],
        "{what}: {}",
        r.body
    );
    assert!(!r.error_message().is_empty(), "{what}: error が空");
}

// ---------------------------------------------------------------------------
// ヘッダ衛生: 200 / 400 / 404 / 401 / 405 の横断
// ---------------------------------------------------------------------------

#[tokio::test]
async fn success_paths_carry_the_same_header_hygiene() {
    let app = app();

    let tags = get(&app, "/api/tags").await;
    assert_eq!(tags.status, StatusCode::OK, "{}", tags.body);
    assert_success(&tags, "GET /api/tags");

    let ps = get(&app, "/api/ps").await;
    assert_eq!(ps.status, StatusCode::OK, "{}", ps.body);
    assert_success(&ps, "GET /api/ps");

    let version = get(&app, "/api/version").await;
    assert_eq!(version.status, StatusCode::OK, "{}", version.body);
    assert_success(&version, "GET /api/version");

    let show = post_show(&app, &json!({ "model": MODEL }).to_string()).await;
    assert_eq!(show.status, StatusCode::OK, "{}", show.body);
    assert_success(&show, "POST /api/show");
}

#[tokio::test]
async fn error_paths_keep_nosniff_and_drop_charset_and_no_store() {
    let app = app();

    // 400: 空ボディ / JSON でない / 型違い。
    for body in ["", "{not json", r#"{"model":42}"#] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert_ollama_error(&r, &format!("show 400 body={body:?}"));
    }

    // 404: 未知モデル。
    let r = post_show(&app, &json!({ "model": "nope" }).to_string()).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.body);
    assert_ollama_error(&r, "show 404");

    // 405: メソッド不整合は OpenAI 封筒だが、ヘッダ衛生は同じ。
    let r = send(&app, "POST", "/api/tags", &[], "").await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED, "{}", r.body);
    assert_eq!(
        r.header("content-type").as_deref(),
        Some("application/json"),
        "405"
    );
    assert_common_headers(&r, "405 POST /api/tags");
}

#[tokio::test]
async fn unauthorized_metadata_responses_keep_the_same_hygiene() {
    let app = app_with_key(Some(KEY));
    let body = json!({ "model": MODEL }).to_string();

    let cases: &[(&str, &str, &str)] = &[
        ("GET", "/api/tags", ""),
        ("GET", "/api/ps", ""),
        ("GET", "/api/version", ""),
        ("POST", "/api/show", &body),
    ];
    for (method, uri, payload) in cases {
        let r = send(
            &app,
            method,
            uri,
            &[(header::CONTENT_TYPE.as_str(), "application/json")],
            payload,
        )
        .await;
        assert_eq!(
            r.status,
            StatusCode::UNAUTHORIZED,
            "{method} {uri}: {}",
            r.body
        );
        assert_ollama_error(&r, &format!("{method} {uri} 401"));
        assert!(!r.body.contains(KEY), "{method} {uri}: キーが本文に漏れる");
    }
}

// ---------------------------------------------------------------------------
// /api/show: 型境界とメッセージの伏せ字
// ---------------------------------------------------------------------------

#[tokio::test]
async fn show_non_string_model_or_name_is_400_with_redacted_message() {
    let app = app();

    for body in [
        r#"{"model":42}"#,
        r#"{"model":true}"#,
        r#"{"model":{}}"#,
        r#"{"model":["denno-test"]}"#,
        // model は有効でも name の型が違えばデシリアライズで 400。
        r#"{"model":"denno-test","name":7}"#,
    ] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert_ollama_error(&r, &format!("show 400 body={body:?}"));
        let msg = r.error_message();
        assert!(
            msg.starts_with("invalid request body"),
            "body = {body:?} の文言: {msg}"
        );
        // 入力値は引用符ごと伏せる (どの値を送ったかを応答で確認できない)。
        assert!(
            !msg.contains("denno-test"),
            "body = {body:?} が値を echo する: {msg}"
        );
    }
}

#[tokio::test]
async fn show_ignores_unknown_fields_and_rejects_duplicate_model() {
    let app = app();

    // 未知フィールド (`verbose` / `options` / `keep_alive`) は無視して 200。
    let r = post_show(
        &app,
        r#"{"model":"denno-test","verbose":true,"options":{"num_ctx":2048},"keep_alive":"5m"}"#,
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_success(&r, "show unknown fields");
    assert_eq!(r.json()["model_info"]["general.name"], MODEL);

    // 重複キーは serde の derive が拒否する (`duplicate field`)。どちらの順でも
    // 400 で、先頭 / 末尾の値に依存せず本文も値は伏せる。
    for body in [
        r#"{"model":"nope","model":"denno-test"}"#,
        r#"{"model":"denno-test","model":"nope"}"#,
        r#"{"name":"denno-test","name":"nope"}"#,
    ] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert_ollama_error(&r, &format!("show duplicate body={body:?}"));
        let msg = r.error_message();
        assert!(
            msg.contains("duplicate field"),
            "body = {body:?} の文言: {msg}"
        );
        assert!(
            !msg.contains("denno-test"),
            "body = {body:?} が値を echo する: {msg}"
        );
    }
}

// ---------------------------------------------------------------------------
// GET メタデータ: クエリとボディの無視
// ---------------------------------------------------------------------------

#[tokio::test]
async fn get_metadata_routes_ignore_query_and_request_body() {
    let app = app();

    let tags = get(&app, "/api/tags").await;
    assert_eq!(tags.status, StatusCode::OK);
    for uri in ["/api/tags?client=open-webui&x=1", "/api/tags?"] {
        let r = get(&app, uri).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}: {}", r.body);
        assert_eq!(r.json(), tags.json(), "{uri}: クエリで本文が変わる");
    }

    // 要求ボディは抽出しないので、GET にボディが付いても無視される。
    let r = send(&app, "GET", "/api/tags", &[], r#"{"model":"nope"}"#).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_eq!(r.json(), tags.json(), "GET /api/tags がボディで変わる");

    let ps = get(&app, "/api/ps").await;
    assert_eq!(ps.status, StatusCode::OK);
    let ps_q = get(&app, "/api/ps?stream=false").await;
    assert_eq!(ps_q.status, StatusCode::OK, "{}", ps_q.body);
    assert_eq!(ps_q.json(), ps.json(), "/api/ps がクエリで変わる");

    let version = get(&app, "/api/version").await;
    let version_q = get(&app, "/api/version?ts=1").await;
    assert_eq!(version_q.status, StatusCode::OK, "{}", version_q.body);
    assert_eq!(
        version_q.json(),
        version.json(),
        "/api/version がクエリで変わる"
    );
}

// ---------------------------------------------------------------------------
// パスの厳密一致
// ---------------------------------------------------------------------------

#[tokio::test]
async fn trailing_slash_and_case_variants_are_404_not_405() {
    let app = app();

    for uri in [
        "/api/tags/",
        "/api/ps/",
        "/api/version/",
        "/api/show/",
        "/api/Tags",
        "/api/tags//",
    ] {
        let method = if uri.starts_with("/api/show") {
            "POST"
        } else {
            "GET"
        };
        let r = send(
            &app,
            method,
            uri,
            &[(header::CONTENT_TYPE.as_str(), "application/json")],
            "{}",
        )
        .await;
        assert_eq!(
            r.status,
            StatusCode::NOT_FOUND,
            "{method} {uri}: {}",
            r.body
        );
        // 未知経路の封筒は OpenAI 形式 (`error.message` 等の 4 キー)。
        let v = r.json();
        assert_eq!(
            sorted_keys(&v),
            vec!["error".to_string()],
            "{method} {uri}: {v}"
        );
        let err = v["error"]
            .as_object()
            .unwrap_or_else(|| panic!("{uri}: error が object でない"));
        let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec!["code", "message", "param", "type"],
            "{method} {uri}: {v}"
        );
        assert_common_headers(&r, &format!("{method} {uri} 404"));
    }
}
