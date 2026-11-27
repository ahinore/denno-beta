//! task 1676: OpenAI の旧経路 (`/v1/completions` / `/v1/audio/*` /
//! `/v1/images/*` / `/v1/files`) のエラー封筒・ステータス・ヘッダ・仕様の監査。
//!
//! 対象と期待 (実装を読んで確定した現在の契約):
//!
//! | 経路 | 実装 | ステータス | 本文 |
//! |---|---|---|---|
//! | `POST /v1/completions` | あり (`openai::completions`) | 200 / 400 / 401 / 404 / 429 / 500 | OpenAI 封筒 |
//! | 他メソッド `/v1/completions` | ルータは POST のみ | 405 `method_not_allowed` | OpenAI 封筒 |
//! | `/v1/completions/` | 未登録 (完全一致のみ) | 404 `unknown_route` | OpenAI 封筒 |
//! | `/v1/audio/*` `/v1/images/*` `/v1/files` | 無し | 404 `unknown_route` | OpenAI 封筒 |
//! | `/v1/embeddings` `/v1/responses` | 無し (probe 経路) | 501 `not_implemented` | OpenAI 封筒 |
//!
//! 501 の一覧 ([`UNIMPLEMENTED_OPENAI_PATHS`]) は task 1051 が定めた
//! 「クライアントが起動時に probe する 2 経路」だけに限定されている。
//! audio / images / files はここに載せない (載せると 404 が 501 に変わる)。
//! この監査はその分類を固定し、**どちらに倒すかを変えるときは両方のテストを
//! 更新する** ことを強制する (表とテストがずれたら落ちる)。
//!
//! 固定するもの:
//!
//! - すべてのエラー応答が `{"error":{"message","type","param","code"}}` の
//!   4 キーだけを持つ (余計なキーを足さない、`param`/`code` のキーは常に存在)
//! - `/v1/completions` の 405 は 501 でも 404 でもない (経路は在る)
//! - 未対応経路の 404 message は `Unknown route: METHOD path` で、クエリ値を
//!   反響しない
//! - 404 / 405 / 501 のすべてに `nosniff` と `x-request-id` が付く
//!   (`/v1/completions` は推論経路なので `cache-control: no-store` も)
//! - CORS: 許可オリジンにだけ `Allow-Origin`、拒否オリジンには付けない
//! - `docs/openapi.yaml` は `/v1/completions` を post 1 本として持ち、
//!   audio / images / files と 501 の 2 経路は `paths:` に無い
//! - 仕様の `OpenAIError` スキーマは `message`/`type` を必須にし、
//!   `param`/`code` を null 許容で持つ (= 実装の封筒が仕様に収まる)

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, UNIMPLEMENTED_OPENAI_PATHS};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";

/// 実装済みの旧 Completions 経路。
const COMPLETIONS: &str = "/v1/completions";

/// 実装の無い OpenAI 旧経路。404 のまま (501 にしない)。
const UNSUPPORTED: [&str; 9] = [
    "/v1/audio/speech",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/variations",
    "/v1/files",
    "/v1/files/file-abc",
    "/v1/files/file-abc/content",
];

/// 501 を返す probe 経路 (task 1051 の一覧と一致することを下で確かめる)。
const PROBES: [&str; 2] = ["/v1/embeddings", "/v1/responses"];

/// ループバック既定 CORS が許可するオリジン。
const ALLOWED_ORIGIN: &str = "http://[::1]:5173";
/// ループバックでも明示許可でもないオリジン。
const DENIED_ORIGIN: &str = "http://127.0.0.2:8080";

const ROUTER_SRC: &str = include_str!("../src/lib.rs");
const SPEC: &str = include_str!("../../../docs/openapi.yaml");

fn app_with_key(api_key: Option<&str>) -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

fn app() -> Router {
    app_with_key(None)
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: Value,
    raw: String,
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
    let raw = String::from_utf8_lossy(&bytes).to_string();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    Resp { status, headers, body, raw }
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<&str>) -> Resp {
    send_with_headers(app, method, uri, body, &[]).await
}

/// エラー封筒の形。`type` / `code` は期待値 (`code` は null 可)。
fn assert_envelope(resp: &Resp, status: StatusCode, label: &str, kind: &str, code: Option<&str>) {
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
        "{label}: エラー封筒に charset が付くか content-type が違う"
    );
    let err = resp.err();
    assert!(err.is_object(), "{label} の本文が封筒でない: {}", resp.raw);
    // 4 キーだけ (順序に依らず集合で見る)。
    let mut keys: Vec<&str> = err.as_object().unwrap().keys().map(|s| s.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["code", "message", "param", "type"],
        "{label} の封筒のキーが OpenAI の 4 キーでない: {err}"
    );
    assert_eq!(err["type"], kind, "{label}: {err}");
    match code {
        Some(c) => assert_eq!(err["code"], c, "{label}: {err}"),
        None => assert_eq!(err["code"], Value::Null, "{label}: {err}"),
    }
    assert_eq!(err["param"], Value::Null, "{label}: {err}");
    assert!(
        !resp.message().is_empty(),
        "{label} の message が空: {err}"
    );
}

fn assert_hygiene(resp: &Resp, label: &str) {
    assert_eq!(
        resp.hdr("x-content-type-options"),
        Some("nosniff"),
        "{label} に nosniff が無い"
    );
    let rid = resp
        .hdr("x-request-id")
        .unwrap_or_else(|| panic!("{label} に x-request-id が無い"));
    assert!(!rid.is_empty(), "{label} の x-request-id が空");
}

// ---------------------------------------------------------------------------
// /v1/completions (実装済みの旧経路)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn completions_success_carries_security_headers() {
    let app = app();
    let resp = send(
        &app,
        "POST",
        COMPLETIONS,
        Some(r#"{"model":"denno-test","prompt":"hello","max_tokens":2}"#),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.raw);
    assert_eq!(resp.body["object"], "text_completion", "{}", resp.raw);
    assert!(resp.body["choices"].is_array(), "{}", resp.raw);
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert!(
            resp.body["usage"][key].is_u64(),
            "usage.{key} が整数でない: {}",
            resp.raw
        );
    }
    // 2xx の JSON は charset 補完の対象 (エラー封筒とは別扱い)。
    assert_eq!(
        resp.hdr("content-type"),
        Some("application/json; charset=utf-8"),
        "2xx の content-type"
    );
    assert_hygiene(&resp, COMPLETIONS);
    // 推論経路なのでキャッシュ禁止。
    assert_eq!(
        resp.hdr("cache-control"),
        Some("no-store"),
        "{COMPLETIONS} に no-store が無い"
    );
}

#[tokio::test]
async fn completions_wrong_method_is_405_not_404_or_501() {
    let app = app();
    for method in ["GET", "PUT", "DELETE", "PATCH"] {
        let resp = send(&app, method, COMPLETIONS, None).await;
        assert_envelope(
            &resp,
            StatusCode::METHOD_NOT_ALLOWED,
            &format!("{method} {COMPLETIONS}"),
            "invalid_request_error",
            Some("method_not_allowed"),
        );
        assert_eq!(
            resp.message(),
            format!("Method {method} not allowed for {COMPLETIONS}"),
            "{method} {COMPLETIONS} の message"
        );
        // 経路は在るので、未実装 (501) や未知 (404) と混同しない。
        assert_ne!(resp.status, StatusCode::NOT_IMPLEMENTED);
        assert_ne!(resp.status, StatusCode::NOT_FOUND);
        assert_hygiene(&resp, &format!("{method} {COMPLETIONS}"));
        // 405 には Allow が付く (クライアントが正しいメソッドを選べる)。
        assert_eq!(
            resp.hdr("allow"),
            Some("POST"),
            "{method} {COMPLETIONS} の Allow ヘッダ"
        );
        // 405 にも推論経路の no-store が掛かる。
        assert_eq!(resp.hdr("cache-control"), Some("no-store"), "{method}");
    }
}

#[tokio::test]
async fn completions_body_and_model_errors_use_the_openai_envelope() {
    let app = app();

    // 壊れた JSON: 400 / code は null (OpenAI の param 付きエラーと同じ形)。
    let resp = send(&app, "POST", COMPLETIONS, Some("{\"prompt\":")).await;
    assert_envelope(
        &resp,
        StatusCode::BAD_REQUEST,
        "malformed body",
        "invalid_request_error",
        None,
    );
    assert!(
        resp.message().starts_with("invalid request body"),
        "400 の message 形が変わった: {}",
        resp.message()
    );

    // prompt 欠落も 400。
    let resp = send(&app, "POST", COMPLETIONS, Some(r#"{"model":"denno-test"}"#)).await;
    assert_envelope(&resp, StatusCode::BAD_REQUEST, "missing prompt", "invalid_request_error", None);

    // 未知モデル: 404 / type は invalid_request_error / code は null。
    let resp = send(
        &app,
        "POST",
        COMPLETIONS,
        Some(r#"{"model":"no-such-model","prompt":"hello"}"#),
    )
    .await;
    assert_envelope(
        &resp,
        StatusCode::NOT_FOUND,
        "unknown model",
        "invalid_request_error",
        None,
    );
    assert_eq!(
        resp.message(),
        "model: no-such-model not found",
        "404 の message 形が変わった"
    );
}

#[tokio::test]
async fn completions_auth_error_is_401_authentication_error() {
    let app = app_with_key(Some("secret-key"));

    let missing = send(
        &app,
        "POST",
        COMPLETIONS,
        Some(r#"{"model":"denno-test","prompt":"hello","max_tokens":1}"#),
    )
    .await;
    assert_envelope(
        &missing,
        StatusCode::UNAUTHORIZED,
        "completions without key",
        "authentication_error",
        None,
    );

    let wrong = send_with_headers(
        &app,
        "POST",
        COMPLETIONS,
        Some(r#"{"model":"denno-test","prompt":"hello","max_tokens":1}"#),
        &[("authorization", "Bearer wrong-key")],
    )
    .await;
    assert_eq!(wrong.status, StatusCode::UNAUTHORIZED, "{}", wrong.raw);

    // 正しい鍵なら通る (このテストが空振りしていないことの確認)。
    let ok = send_with_headers(
        &app,
        "POST",
        COMPLETIONS,
        Some(r#"{"model":"denno-test","prompt":"hello","max_tokens":1}"#),
        &[("authorization", "Bearer secret-key")],
    )
    .await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.raw);
}

#[tokio::test]
async fn completions_stream_gets_sse_headers_and_no_compression_hint() {
    let app = app();
    let resp = send(
        &app,
        "POST",
        COMPLETIONS,
        Some(r#"{"model":"denno-test","prompt":"hello","max_tokens":2,"stream":true}"#),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.raw);
    assert_eq!(
        resp.hdr("content-type"),
        Some("text/event-stream"),
        "SSE の content-type が変わった"
    );
    assert_eq!(resp.hdr("cache-control"), Some("no-store"), "SSE に no-store が無い");
    assert_eq!(
        resp.hdr("x-accel-buffering"),
        Some("no"),
        "SSE に x-accel-buffering: no が無い"
    );
    assert_hygiene(&resp, "completions stream");
    assert!(
        resp.raw.trim_end().ends_with("[DONE]"),
        "SSE が [DONE] で終わらない: {:?}",
        resp.raw
    );
}

#[tokio::test]
async fn completions_trailing_slash_is_not_registered() {
    // ルータは完全一致で登録しているので `/v1/completions/` は 404
    // (501 の probe 経路だけが末尾スラッシュ 1 個を同一視する)。
    let app = app();
    let resp = send(&app, "POST", "/v1/completions/", Some("{}")).await;
    assert_envelope(
        &resp,
        StatusCode::NOT_FOUND,
        "POST /v1/completions/",
        "invalid_request_error",
        Some("unknown_route"),
    );
    assert_eq!(
        resp.message(),
        "Unknown route: POST /v1/completions/",
        "末尾スラッシュの message"
    );
}

// ---------------------------------------------------------------------------
// 未対応の旧経路 (audio / images / files)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unsupported_legacy_routes_are_404_unknown_route() {
    let app = app();
    for path in UNSUPPORTED {
        for method in ["GET", "POST", "PUT", "DELETE"] {
            let resp = send(&app, method, path, Some("{}")).await;
            assert_envelope(
                &resp,
                StatusCode::NOT_FOUND,
                &format!("{method} {path}"),
                "invalid_request_error",
                Some("unknown_route"),
            );
            assert_eq!(
                resp.message(),
                format!("Unknown route: {method} {path}"),
                "{method} {path} の message 形が変わった"
            );
            assert_ne!(resp.status, StatusCode::NOT_IMPLEMENTED, "{method} {path}");
            assert_ne!(resp.status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
            assert_hygiene(&resp, &format!("{method} {path}"));
        }
    }
}

#[tokio::test]
async fn unsupported_legacy_routes_stay_out_of_the_501_table() {
    // 501 (not_implemented) は「起動時 probe される 2 経路」だけに限定する。
    // ここを広げると 404 が 501 に変わるので、変更はこのテストの更新とセット。
    for path in UNSUPPORTED {
        assert!(
            denno_server::unimplemented_openai_hint(path).is_none(),
            "{path} が 501 の一覧に入った (404 から 501 へ変わる)"
        );
        assert!(
            denno_server::unimplemented_openai_hint(&format!("{path}/")).is_none(),
            "{path}/ が 501 の一覧に入った"
        );
    }
    let listed: Vec<&str> = UNIMPLEMENTED_OPENAI_PATHS.iter().map(|(p, _)| *p).collect();
    assert_eq!(
        listed, PROBES,
        "501 の一覧が監査の想定 (embeddings / responses) とずれた"
    );
}

#[tokio::test]
async fn probe_paths_are_501_with_the_same_envelope_shape() {
    // 対照: 501 も同じ 4 キーで、type だけ api_error になる。
    let app = app();
    for path in PROBES {
        let resp = send(&app, "POST", path, Some("{}")).await;
        assert_envelope(
            &resp,
            StatusCode::NOT_IMPLEMENTED,
            path,
            "api_error",
            Some("not_implemented"),
        );
        assert_hygiene(&resp, path);
        assert!(
            resp.message().contains("/v1/chat/completions"),
            "{path} の message に代替経路が無い: {}",
            resp.message()
        );
    }
}

#[tokio::test]
async fn unsupported_legacy_routes_get_cors_headers_only_for_allowed_origins() {
    let app = app();
    let path = "/v1/audio/speech";

    let allowed = send_with_headers(&app, "POST", path, Some("{}"), &[("origin", ALLOWED_ORIGIN)]).await;
    assert_eq!(allowed.status, StatusCode::NOT_FOUND, "{}", allowed.raw);
    assert_eq!(
        allowed.hdr("access-control-allow-origin"),
        Some(ALLOWED_ORIGIN),
        "404 に CORS が掛かっていない"
    );
    assert_eq!(allowed.hdr("vary"), Some("Origin"), "Vary: Origin が無い");

    let denied = send_with_headers(&app, "POST", path, Some("{}"), &[("origin", DENIED_ORIGIN)]).await;
    assert_eq!(denied.status, StatusCode::NOT_FOUND, "{}", denied.raw);
    assert_eq!(
        denied.hdr("access-control-allow-origin"),
        None,
        "拒否オリジンに Allow-Origin を返した"
    );
}

#[tokio::test]
async fn unsupported_route_message_does_not_echo_query_values() {
    let app = app();
    let secret = "SUPER_SECRET_FILENAME";
    let resp = send(
        &app,
        "GET",
        &format!("/v1/files?token={secret}&path=/etc/passwd"),
        None,
    )
    .await;
    assert_envelope(
        &resp,
        StatusCode::NOT_FOUND,
        "GET /v1/files with query",
        "invalid_request_error",
        Some("unknown_route"),
    );
    assert_eq!(
        resp.message(),
        "Unknown route: GET /v1/files",
        "404 の message にクエリが混ざった"
    );
    assert!(
        !resp.raw.contains(secret) && !resp.raw.contains("/etc/passwd"),
        "404 の本文がクエリ値を反響している: {}",
        resp.raw
    );
}

// ---------------------------------------------------------------------------
// 仕様との突き合わせ
// ---------------------------------------------------------------------------

/// `paths:` 直下の 1 経路ぶんのテキストを切り出す
/// (`openapi_contract.rs` と同じく YAML ライブラリは使わない)。
fn spec_section(path: &str) -> Option<&'static str> {
    let marker = format!("\n  {path}:\n");
    let start = SPEC.find(&marker)?;
    // 経路の見出しごと切り出す (本文との突き合わせで `\n    post:` を数える)。
    let tail = &SPEC[start..];
    let mut end = tail.len();
    let mut offset = marker.len();
    for line in tail[marker.len()..].split_inclusive('\n') {
        if line.starts_with("  /") || line.starts_with("components:") {
            end = offset;
            break;
        }
        offset += line.len();
    }
    Some(&tail[..end])
}

fn spec_has_path(path: &str) -> bool {
    SPEC.contains(&format!("\n  {path}:"))
}

#[test]
fn completions_is_documented_as_a_single_post_operation() {
    let section = spec_section(COMPLETIONS)
        .unwrap_or_else(|| panic!("docs/openapi.yaml に {COMPLETIONS} が無い"));
    assert!(section.contains("\n    post:\n"), "{COMPLETIONS} が post でない");
    for method in ["get:", "put:", "delete:", "patch:"] {
        assert!(
            !section.contains(&format!("\n    {method}")),
            "{COMPLETIONS} に {method} が生えた (ルータは POST のみ)"
        );
    }
    assert!(
        section.contains("operationId: createCompletion"),
        "{COMPLETIONS} の operationId が変わった"
    );
    assert!(
        section.contains("x-denno-impl: engine"),
        "{COMPLETIONS} の x-denno-impl が engine でない"
    );
    assert!(
        section.contains("$ref: '#/components/schemas/CompletionRequest'"),
        "{COMPLETIONS} の requestBody が CompletionRequest でない"
    );
    // ルータ側も同じ経路を 1 回だけ登録している。
    assert_eq!(
        ROUTER_SRC.matches(&format!(".route(\"{COMPLETIONS}\"")).count(),
        1,
        "{COMPLETIONS} の .route が 1 本でない"
    );
}

#[test]
fn completions_documents_the_same_error_statuses_we_return() {
    let section = spec_section(COMPLETIONS).unwrap();
    for status in ["'400'", "'401'", "'404'", "'429'", "'500'"] {
        assert!(
            section.contains(&format!("\n        {status}:")),
            "{COMPLETIONS} の仕様に {status} が無い (実装は返しうる)"
        );
    }
    for response in [
        "OpenAIBadRequest",
        "OpenAIUnauthorized",
        "OpenAINotFound",
        "OpenAIRateLimited",
        "OpenAIServerError",
    ] {
        assert!(
            section.contains(&format!("responses/{response}'")),
            "{COMPLETIONS} の {response} 参照が消えた"
        );
    }
}

#[test]
fn unsupported_legacy_paths_are_absent_from_router_and_spec() {
    for path in UNSUPPORTED.iter().chain(PROBES.iter()) {
        assert!(
            !ROUTER_SRC.contains(&format!(".route(\"{path}\"")),
            "{path} をルータに登録している (この監査の前提が変わった)"
        );
        assert!(
            !spec_has_path(path),
            "docs/openapi.yaml に {path} が載っている (仕様とルータの 1:1 が崩れる)"
        );
    }
    // ワイルドカード扱いの 3 系統は仕様に一切現れない。
    for prefix in ["/v1/audio", "/v1/images", "/v1/files"] {
        assert!(
            !SPEC.contains(&format!("\n  {prefix}")),
            "docs/openapi.yaml に {prefix} 系の経路が載っている"
        );
    }
}

#[test]
fn spec_error_schema_accepts_the_4_key_envelope() {
    let marker = "\n    OpenAIError:\n";
    let start = SPEC
        .find(marker)
        .unwrap_or_else(|| panic!("docs/openapi.yaml に OpenAIError が無い"));
    let rest = &SPEC[start + marker.len()..];
    // 次のスキーマ (4 スペース字下げのキー) までを切り出す。
    let mut end = rest.len();
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if !line.starts_with(' ') || line.trim().is_empty() {
            end = offset;
            break;
        }
        if line.len() - line.trim_start().len() == 4 && line.trim_end().ends_with(':') {
            end = offset;
            break;
        }
        offset += line.len();
    }
    let section = &rest[..end];

    assert!(
        section.contains("required: [message, type]"),
        "OpenAIError の必須キーが変わった: {section}"
    );
    for key in ["param", "code"] {
        let line = format!("            {key}:\n              type: [string, 'null']");
        assert!(
            section.contains(&line),
            "OpenAIError の {key} が null 許容でない: {section}"
        );
    }
    assert!(
        section.contains("type: object"),
        "OpenAIError が object でない"
    );

    // 実装が返す 4 キー ⊆ 仕様の properties、仕様の required ⊆ 実装のキー。
    let app_keys = ["message", "type", "param", "code"];
    for key in app_keys {
        assert!(
            section.contains(&format!("            {key}:\n")),
            "OpenAIError に {key} が無い (実装は常に返す)"
        );
    }
    for required in ["message", "type"] {
        assert!(
            app_keys.contains(&required),
            "仕様の必須キー {required} を実装が返していない"
        );
    }
}

// ---------------------------------------------------------------------------
// 監査の前提の記録
// ---------------------------------------------------------------------------
//
// このファイルに LAN IP / メールアドレス / ホスト名 / 絶対パス / デバッグ出力を
// 書かないことは、テストではなく commit 前の grep で確かめる (テスト自身が
// 禁止文字列を持つと自己矛盾になるため)。
