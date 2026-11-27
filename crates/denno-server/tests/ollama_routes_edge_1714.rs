//! task 1714: Ollama 補助エンドポイント (`GET /api/tags` / `POST /api/show` /
//! `GET /api/version` / `GET /api/ps`) と、未知 `/api/*` 経路の境界テスト。
//!
//! 既存の `ollama_meta_1511` / `ollama_show_ps_edge_1269` が「正常系 + スキーマ」
//! を見るのに対し、ここでは **ルータ層の振る舞い** を固定する:
//!
//! - 4 経路が実際に登録されていること (`/api/ps` はサブルータ経由)。
//! - JSON のワイヤ整形: 成功応答は `application/json; charset=utf-8`、エラー封筒は
//!   `application/json` (charset 無し)、本文は 1 行のコンパクト JSON。
//! - `HEAD` は GET ルートにフォールバックし、本文だけが空になる。
//! - 未知 `/api/*` はプロトコルに関係なく **OpenAI 形式** の 404
//!   (`code = "unknown_route"`) を返す (`route_not_found` はパスを見ない)。
//!   末尾スラッシュは別経路 (リダイレクトしない)。クエリは本文へ反映しない。
//! - 既知ルートへの未対応メソッドは 405 (`code = "method_not_allowed"`)、
//!   これも OpenAI 形式。`OPTIONS` はプリフライト (ACRM 有り) だけ 204。
//! - 認証はルーティングの **後**: 未知経路 404 / メソッド 405 / プリフライト 204 は
//!   資格情報なしでも返る。ハンドラに入った 4 経路だけが 401 (Ollama 封筒)。
//!
//! 全て同期のルータ呼び出しだけで、生成も sleep も使わない (決定論的)。

use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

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
const KEY: &str = "secret-key";

fn state_with(api_key: Option<&str>, model: &str) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, model, None);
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

fn app_with_key(api_key: Option<&str>) -> Router {
    denno_server::router(state_with(api_key, MODEL))
}

fn app() -> Router {
    app_with_key(None)
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }

    fn content_type(&self) -> String {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    }

    fn header_count(&self, name: &str) -> usize {
        self.headers.get_all(name).iter().count()
    }
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    extra: &[(&str, &str)],
    body: &str,
) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    for (k, v) in extra {
        builder = builder.header(*k, *v);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp { status, headers, body: String::from_utf8_lossy(&bytes).to_string() }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], "").await
}

async fn post_json(app: &Router, uri: &str, body: &str) -> Resp {
    send(app, "POST", uri, &[(header::CONTENT_TYPE.as_str(), "application/json")], body).await
}

fn sorted_keys(v: &Value) -> Vec<String> {
    let obj = v.as_object().unwrap_or_else(|| panic!("オブジェクトでない: {v}"));
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    keys.sort_unstable();
    keys
}

/// 成功応答の JSON 整形 (`application/json; charset=utf-8`、1 行、compact)。
fn assert_success_json(r: &Resp, what: &str) {
    assert_eq!(
        r.content_type(),
        "application/json; charset=utf-8",
        "{what}: content-type"
    );
    assert_eq!(r.body.lines().count(), 1, "{what}: 本文が 1 行でない: {:?}", r.body);
    assert!(!r.body.ends_with('\n'), "{what}: 末尾に改行がある");
    assert!(r.body.starts_with('{'), "{what}: 本文がオブジェクトでない: {:?}", r.body);
    assert_eq!(
        r.headers.get("x-content-type-options").and_then(|v| v.to_str().ok()),
        Some("nosniff"),
        "{what}: nosniff が無い"
    );
}

/// エラー封筒の整形 (`application/json`、charset 無し、1 行)。
fn assert_error_json(r: &Resp, what: &str) {
    assert_eq!(r.content_type(), "application/json", "{what}: content-type");
    assert_eq!(r.body.lines().count(), 1, "{what}: 本文が 1 行でない: {:?}", r.body);
    assert!(!r.body.ends_with('\n'), "{what}: 末尾に改行がある");
    assert_eq!(r.header_count("x-request-id"), 1, "{what}: x-request-id の数");
}

/// OpenAI 形式のエラー封筒 (`message` / `type` / `param` / `code` の 4 キー)。
fn assert_openai_envelope(r: &Resp, code: &str, what: &str) {
    assert_error_json(r, what);
    let v = r.json();
    assert_eq!(sorted_keys(&v), vec!["error".to_string()], "{what}: {v}");
    let err = v["error"].as_object().unwrap_or_else(|| panic!("{what}: error が object でない"));
    let mut keys: Vec<&str> = err.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["code", "message", "param", "type"], "{what}: {v}");
    assert_eq!(err["code"], code, "{what}: {v}");
    assert_eq!(err["param"], Value::Null, "{what}: {v}");
    assert!(err["type"].is_string(), "{what}: {v}");
    assert!(!err["message"].as_str().unwrap_or_default().is_empty(), "{what}: {v}");
}

fn assert_ollama_error_envelope(r: &Resp, what: &str) {
    assert_error_json(r, what);
    let v = r.json();
    assert_eq!(sorted_keys(&v), vec!["error".to_string()], "{what}: {v}");
    assert!(v["error"].as_str().is_some_and(|s| !s.is_empty()), "{what}: {v}");
}

fn assert_rfc3339_utc_secs(s: &str, what: &str) {
    let b = s.as_bytes();
    assert_eq!(s.len(), 20, "{what} の長さが違う: {s}");
    for (i, c) in [(4, b'-'), (7, b'-'), (10, b'T'), (13, b':'), (16, b':'), (19, b'Z')] {
        assert_eq!(b[i], c, "{what} の形が違う: {s}");
    }
}

/// `YYYY-MM-DDTHH:MM:SSZ` を Unix 秒へ (テスト内の小さな変換)。
fn unix_from_rfc3339(s: &str) -> i64 {
    let num = |a: usize, b: usize| -> i64 { s[a..b].parse().unwrap_or_else(|_| panic!("{s}")) };
    let (y, m, d) = (num(0, 4), num(5, 7), num(8, 10));
    let (h, mi, sec) = (num(11, 13), num(14, 16), num(17, 19));
    // Howard Hinnant の days_from_civil
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 86_400 + h * 3600 + mi * 60 + sec
}

fn now_unix() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// /api/version: JSON 整形と安定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn version_is_compact_single_line_and_stable() {
    let app = app();
    let r = get(&app, "/api/version").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_success_json(&r, "version");

    // キーは `version` だけ。値は文字列で、コンパクト JSON の整形を固定する
    // (区切りに空白を入れない・末尾改行なし)。
    let v = r.json();
    assert_eq!(sorted_keys(&v), vec!["version".to_string()], "{v}");
    let ver = v["version"].as_str().expect("version が文字列でない");
    assert!(ver.chars().next().is_some_and(|c| c.is_ascii_digit()), "version = {ver}");
    assert!(
        ver.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+')),
        "version に想定外の文字: {ver}"
    );
    assert_eq!(r.body, format!(r#"{{"version":"{ver}"}}"#), "compact 整形でない: {:?}", r.body);

    // 呼ぶたびに変わらない (機能ゲートに使われるため)。
    let again = get(&app, "/api/version").await;
    assert_eq!(again.body, r.body);

    // クエリは無視される。
    let with_query = get(&app, "/api/version?client=open-webui").await;
    assert_eq!(with_query.status, StatusCode::OK, "{}", with_query.body);
    assert_eq!(with_query.body, r.body);

    // メタデータ経路は推論ではないので `cache-control: no-store` を付けない。
    assert!(
        r.headers.get(header::CACHE_CONTROL).is_none(),
        "version に cache-control が付いている"
    );
}

#[tokio::test]
async fn head_falls_back_to_get_and_strips_only_the_body() {
    let app = app();

    for uri in ["/api/version", "/api/tags", "/api/ps"] {
        let r = send(&app, "HEAD", uri, &[], "").await;
        assert_eq!(r.status, StatusCode::OK, "HEAD {uri}: {}", r.body);
        assert!(r.body.is_empty(), "HEAD {uri} に本文がある: {:?}", r.body);
        assert_eq!(r.content_type(), "application/json; charset=utf-8", "HEAD {uri}");
    }

    // POST 専用の `/api/show` は HEAD では 405 (GET にフォールバックしない)。
    let r = send(&app, "HEAD", "/api/show", &[], "").await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED, "{}", r.body);
}

// ---------------------------------------------------------------------------
// /api/tags: スキーマと決定論
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tags_schema_types_and_modified_at_freshness() {
    let app = app();
    let r = get(&app, "/api/tags").await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_success_json(&r, "tags");

    let v = r.json();
    assert_eq!(sorted_keys(&v), vec!["models".to_string()], "{v}");
    let models = v["models"].as_array().expect("models が配列でない");
    assert_eq!(models.len(), 1, "常駐モデルは 1 本: {v}");

    let m = &models[0];
    let mut keys: Vec<&str> = m.as_object().expect("models[0] が object でない").keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["details", "digest", "model", "modified_at", "name", "size"], "{m}");

    assert_eq!(m["name"], MODEL);
    assert_eq!(m["model"], MODEL);
    assert_eq!(m["size"], 0, "size は engine 非公開なので 0: {m}");
    assert!(m["size"].is_u64(), "size が非負整数でない: {m}");

    let digest = m["digest"].as_str().expect("digest が文字列でない");
    assert_eq!(digest.len(), 64, "digest = {digest}");
    assert!(digest.chars().all(|c| c.is_ascii_hexdigit()), "digest が hex でない: {digest}");

    // modified_at は「今」に近い RFC3339 (UTC・秒精度)。時計のずれだけを許容する。
    let modified = m["modified_at"].as_str().expect("modified_at が文字列でない");
    assert_rfc3339_utc_secs(modified, "modified_at");
    let skew = (now_unix() - unix_from_rfc3339(modified)).abs();
    assert!(skew <= 600, "modified_at が現在時刻から {skew}s ずれている: {modified}");

    // details は 6 キー固定。
    let d = m["details"].as_object().expect("details が object でない");
    let mut dkeys: Vec<&str> = d.keys().map(String::as_str).collect();
    dkeys.sort_unstable();
    assert_eq!(
        dkeys,
        vec![
            "families",
            "family",
            "format",
            "parameter_size",
            "parent_model",
            "quantization_level"
        ],
        "{m}"
    );
    assert_eq!(d["families"], json!(["denno"]));
    assert_eq!(d["format"], "gguf");
}

#[tokio::test]
async fn tags_digest_is_deterministic_and_model_specific() {
    let app = app();
    let first = get(&app, "/api/tags").await.json()["models"][0]["digest"].clone();
    let second = get(&app, "/api/tags").await.json()["models"][0]["digest"].clone();
    assert_eq!(first, second, "digest が呼ぶたびに変わる");

    // モデル名が違えば digest も違う (表示用の識別子として機能する)。
    let other = denno_server::router(state_with(None, "another-model"));
    let other_digest = get(&other, "/api/tags").await.json()["models"][0]["digest"].clone();
    assert_ne!(first, other_digest, "別モデルで digest が同じ");
    assert_eq!(
        other_digest.as_str().map(str::len),
        Some(64),
        "digest = {other_digest}"
    );
}

// ---------------------------------------------------------------------------
// /api/show と /api/ps が登録されていること (details は tags と同一)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn show_and_ps_are_registered_and_share_tags_details() {
    let app = app();
    let tags = get(&app, "/api/tags").await.json();
    let tags_details = tags["models"][0]["details"].clone();

    let show = post_json(&app, "/api/show", &json!({ "model": MODEL }).to_string()).await;
    assert_eq!(show.status, StatusCode::OK, "{}", show.body);
    assert_success_json(&show, "show");
    let sv = show.json();
    for key in ["license", "parameters", "template", "details", "model_info", "capabilities"] {
        assert!(sv.get(key).is_some(), "/api/show に {key} が無い: {sv}");
    }
    assert_eq!(sv["details"], tags_details, "show と tags の details が違う");

    let ps = get(&app, "/api/ps").await;
    assert_eq!(ps.status, StatusCode::OK, "{}", ps.body);
    assert_success_json(&ps, "ps");
    let pv = ps.json();
    let pm = &pv["models"][0];
    assert_eq!(pm["details"], tags_details, "ps と tags の details が違う");
    assert!(pm.get("modified_at").is_none(), "ps に modified_at がある: {pm}");
    let expires = pm["expires_at"].as_str().expect("expires_at が文字列でない");
    assert_rfc3339_utc_secs(expires, "expires_at");
    assert!(expires > "2100", "expires_at が無期限側でない: {expires}");
}

// ---------------------------------------------------------------------------
// 未知 /api/* : 404 unknown_route (OpenAI 封筒) — プロトコル非依存
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_api_routes_are_404_unknown_route_openai_envelope() {
    let app = app();

    let cases: &[(&str, &str)] = &[
        ("GET", "/api"),
        ("GET", "/api/"),
        ("GET", "/api/nope"),
        ("POST", "/api/nope"),
        ("DELETE", "/api/nope"),
        ("GET", "/api/tags/"),
        ("GET", "/api/version/"),
        ("POST", "/api/chat/"),
        ("POST", "/api/generate/"),
        ("GET", "/api/show/"),
        ("GET", "/api/ps/"),
    ];
    for (method, path) in cases {
        let r = send(&app, method, path, &[], "").await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "{method} {path}: {}", r.body);
        assert_openai_envelope(&r, "unknown_route", &format!("{method} {path}"));
        let msg = r.json()["error"]["message"].as_str().unwrap_or_default().to_string();
        assert!(msg.contains(&format!("{method} {path}")), "message = {msg}");
    }

    // クエリは本文の path に含めない (fallback は uri().path() を見る)。
    let r = get(&app, "/api/nope?api_key=leak").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    let msg = r.json()["error"]["message"].as_str().unwrap_or_default().to_string();
    assert!(msg.contains("/api/nope"), "message = {msg}");
    assert!(!msg.contains("api_key"), "クエリが本文へ漏れる: {msg}");

    // 同じ 404 封筒が他プロトコルの未知経路でも使われる (parity)。
    let v1 = get(&app, "/v1/nope").await;
    assert_eq!(v1.status, StatusCode::NOT_FOUND);
    assert_openai_envelope(&v1, "unknown_route", "/v1/nope");
    let mut a = sorted_keys(&r.json()["error"]);
    let mut b = sorted_keys(&v1.json()["error"]);
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b, "/api と /v1 の未知経路で封筒のキー集合が違う");
}

// ---------------------------------------------------------------------------
// メソッド不整合 : 405 method_not_allowed (OpenAI 封筒)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn method_mismatches_are_405_method_not_allowed() {
    let app = app();

    let cases: &[(&str, &str)] = &[
        ("POST", "/api/tags"),
        ("DELETE", "/api/tags"),
        ("PUT", "/api/tags"),
        ("POST", "/api/version"),
        ("DELETE", "/api/version"),
        ("GET", "/api/show"),
        ("PUT", "/api/show"),
        ("POST", "/api/ps"),
        ("DELETE", "/api/ps"),
        // ACRM 無しの OPTIONS はプリフライトではないのでルータへ落ちる。
        ("OPTIONS", "/api/tags"),
        ("OPTIONS", "/api/version"),
    ];
    for (method, path) in cases {
        let r = send(&app, method, path, &[], "").await;
        assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}: {}", r.body);
        assert_openai_envelope(&r, "method_not_allowed", &format!("{method} {path}"));
        let msg = r.json()["error"]["message"].as_str().unwrap_or_default().to_string();
        assert!(msg.contains(path), "message = {msg}");
    }

    // 405 の封筒も他プロトコルと同一 (parity)。
    let v1 = send(&app, "POST", "/v1/models", &[], "").await;
    assert_eq!(v1.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_openai_envelope(&v1, "method_not_allowed", "POST /v1/models");
}

// ---------------------------------------------------------------------------
// 認証: ハンドラ内の 4 経路だけ 401 (Ollama 封筒)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_failures_use_ollama_envelope_on_all_four_routes() {
    let app = app_with_key(Some(KEY));
    let show_body = json!({ "model": MODEL }).to_string();

    let requests: &[(&str, &str, &str)] = &[
        ("GET", "/api/tags", ""),
        ("GET", "/api/version", ""),
        ("POST", "/api/show", &show_body),
        ("GET", "/api/ps", ""),
    ];
    for (method, path, body) in requests {
        let r = send(&app, method, path, &[(header::CONTENT_TYPE.as_str(), "application/json")], body).await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{method} {path}: {}", r.body);
        assert_ollama_error_envelope(&r, &format!("{method} {path}"));
        // 資格情報の形式を漏らさない。
        assert!(
            r.headers.get(header::WWW_AUTHENTICATE).is_none(),
            "{method} {path}: WWW-Authenticate を出している"
        );
        assert!(!r.body.contains(KEY), "{method} {path}: キーが本文に漏れる");
    }

    // 誤った Bearer は拒否。
    let r = send(&app, "GET", "/api/version", &[(header::AUTHORIZATION.as_str(), "Bearer wrong")], "").await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{}", r.body);

    // 正しい資格情報は x-api-key / Bearer のどちらでも通る (4 経路すべて)。
    for (method, path, body) in requests {
        for (name, value) in [
            ("x-api-key", KEY.to_string()),
            (header::AUTHORIZATION.as_str(), format!("Bearer {KEY}")),
        ] {
            let extra = [(header::CONTENT_TYPE.as_str(), "application/json"), (name, value.as_str())];
            let r = send(&app, method, path, &extra, body).await;
            assert_eq!(r.status, StatusCode::OK, "{method} {path} / {name}: {}", r.body);
        }
    }
}

// ---------------------------------------------------------------------------
// ルーティングは認証より先
// ---------------------------------------------------------------------------

#[tokio::test]
async fn routing_decisions_precede_auth() {
    let app = app_with_key(Some(KEY));

    // 未知経路は資格情報なしでも 404 (401 にしない)。
    let r = get(&app, "/api/nope").await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.body);
    assert_openai_envelope(&r, "unknown_route", "GET /api/nope");

    // メソッド不整合も資格情報なしで 405。
    let r = send(&app, "POST", "/api/tags", &[], "").await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED, "{}", r.body);

    // プリフライトは CORS 層で完結し、認証を要求しない。
    let r = send(
        &app,
        "OPTIONS",
        "/api/tags",
        &[
            (header::ORIGIN.as_str(), "http://localhost:3000"),
            (header::ACCESS_CONTROL_REQUEST_METHOD.as_str(), "GET"),
        ],
        "",
    )
    .await;
    assert_eq!(r.status, StatusCode::NO_CONTENT, "{}", r.body);
    assert!(r.body.is_empty(), "プリフライトに本文がある: {:?}", r.body);
    assert_eq!(
        r.headers.get(header::ACCESS_CONTROL_ALLOW_ORIGIN).and_then(|v| v.to_str().ok()),
        Some("http://localhost:3000")
    );

    // ハンドラに入れば認証が先: 壊れたボディでも 400 ではなく 401。
    let r = post_json(&app, "/api/show", "{not json").await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{}", r.body);
    assert_ollama_error_envelope(&r, "show 401 before 400");

    // 未知の /api 経路も 401 ではなく 404 (fallback は check_auth を通らない)。
    let r = post_json(&app, "/api/show/", &json!({ "model": MODEL }).to_string()).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.body);
}
