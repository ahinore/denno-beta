//! task 3306: Anthropic 専用ヘッダ (`anthropic-version` / `anthropic-beta` /
//! `x-api-key`) の監査。
//!
//! 対象は `/v1/messages` と `/v1/messages/count_tokens` のヘッダ境界だけで、
//! 生成内容そのものは検証しない (dummy モデル + dummy トークナイザ。
//! GPU 不要・決定論的)。
//!
//! 1709 が「素通しでエコーしない」基本契約を固定したので、ここでは監査で
//! 見落としやすい境界を厚くする:
//! - `anthropic-version` 未指定 / 空白のみ / 前後空白 / カンマ区切り /
//!   長大値 / 重複 / ヘッダ名の大小文字違い。
//! - `anthropic-beta` の長大値 (8 KiB / 32 KiB のトークン列)、重複、
//!   ヘッダ名の大小文字違い。
//! - `x-api-key` のヘッダ名大小文字、値の前後空白、空値、重複 (先頭採用)、
//!   値の大小文字の区別、非 UTF-8 バイト。
//! - 応答への反射が無いこと (ヘッダ / 本文の両方)、成功と 400 / 401 / 404 /
//!   405 の全クラス。
//! - CORS プリフライトは要求ヘッダ **名** をそのまま返す現行契約
//!   (値は返さない)。
//!
//! 固定する現行契約 (変更するならこのファイルと 1709 を同時に直す):
//! - `anthropic-version` と `anthropic-beta` は受け取るが検証も反映もしない。
//!   値が何であっても本文・SSE・トークン数は変わらず、応答にエコーしない。
//! - `x-api-key` は認証有効時だけ評価する。値は前後空白を落としてから
//!   大文字小文字を区別して比較し、重複時は **先頭の値だけ** を見る。
//!   成功・失敗とも応答に値を出さない。
//! - 応答ヘッダに `anthropic-version` / `anthropic-beta` / `x-api-key` は
//!   現れない (どのステータスでも)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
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
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app(api_key: Option<&str>) -> Router {
    denno_server::router(state(api_key))
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

/// 任意ヘッダ (重複可) 付きの POST。ヘッダは順序どおりに積む。
fn post(uri: &str, body: &str, headers: &[(&str, &str)]) -> Request<Body> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn post_json(uri: &str, body: &Value, headers: &[(&str, &str)]) -> Request<Body> {
    post(uri, &body.to_string(), headers)
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

fn json_body(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("本文が JSON ではない: {e}: {text}"))
}

/// 生成本文のうち、リクエストごとに変わる値を落とした比較用の形。
fn stable(body: &Value) -> Value {
    json!({
        "content": body["content"],
        "model": body["model"],
        "role": body["role"],
        "stop_reason": body["stop_reason"],
        "type": body["type"],
        "input_tokens": body["usage"]["input_tokens"],
        "output_tokens": body["usage"]["output_tokens"],
    })
}

fn messages_body(stream: bool) -> Value {
    json!({
        "model": "denno-test",
        "system": "You are a test.",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": stream,
    })
}

fn count_tokens_body() -> Value {
    json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "hello"}],
    })
}

/// 応答の全ヘッダ (名前 + 値) を 1 本の文字列にまとめる。反射の検査用。
fn headers_blob(headers: &HeaderMap) -> String {
    let mut s = String::new();
    for (name, value) in headers.iter() {
        s.push_str(name.as_str());
        s.push_str(": ");
        s.push_str(&String::from_utf8_lossy(value.as_bytes()));
        s.push('\n');
    }
    s
}

/// 応答ヘッダにも本文にも `needle` が現れないこと。
fn assert_not_reflected(headers: &HeaderMap, body: &str, needle: &str, label: &str) {
    assert!(
        !headers_blob(headers).contains(needle),
        "{label}: 応答ヘッダに {needle:?} が反射した: {}",
        headers_blob(headers)
    );
    assert!(
        !body.contains(needle),
        "{label}: 応答本文に {needle:?} が反射した: {body}"
    );
}

/// 応答に Anthropic 入力ヘッダをエコーしていないこと (全ステータス共通)。
fn assert_no_anthropic_header_echo(headers: &HeaderMap, label: &str) {
    for name in ["anthropic-version", "anthropic-beta", "x-api-key"] {
        assert!(
            headers.get(name).is_none(),
            "{label}: 応答に {name} ヘッダが出ている"
        );
    }
}

// ---------------------------------------------------------------------------
// anthropic-version: 未指定 / 変則値 / 大小文字

#[tokio::test]
async fn missing_anthropic_version_is_accepted_on_both_endpoints() {
    let app = app(None);

    let (s, h, body) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_no_anthropic_header_echo(&h, "messages: version 未指定");

    let (s, h, body) = send(
        &app,
        post_json("/v1/messages/count_tokens", &count_tokens_body(), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_no_anthropic_header_echo(&h, "count_tokens: version 未指定");
    assert!(json_body(&body)["input_tokens"].is_number(), "{body}");
}

#[tokio::test]
async fn unusual_anthropic_version_values_are_ignored() {
    let app = app(None);
    let (s, _, base) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let baseline = stable(&json_body(&base));
    let (s, _, ct_base) = send(
        &app,
        post_json("/v1/messages/count_tokens", &count_tokens_body(), &[]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{ct_base}");
    let ct_baseline = json_body(&ct_base)["input_tokens"].clone();

    let long = "9".repeat(2048);
    let variants: &[&str] = &[
        "",                      // 空
        "   ",                   // 空白のみ
        " 2023-06-01 ",          // 前後空白
        "2023-06-01,2024-01-01", // カンマ区切り
        "not-a-date",            // 形式外
        "v0",                    // 極端に短い
        long.as_str(),           // 長大
    ];
    for v in variants {
        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[("anthropic-version", v)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "version={v:?}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "version={v:?}: 生成本文が変わった (ヘッダを解釈している)"
        );
        assert_no_anthropic_header_echo(&h, &format!("version={v:?}"));

        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages/count_tokens",
                &count_tokens_body(),
                &[("anthropic-version", v)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "count_tokens version={v:?}: {body}");
        assert_eq!(
            json_body(&body)["input_tokens"],
            ct_baseline,
            "count_tokens version={v:?}: トークン数が変わった"
        );
        assert_no_anthropic_header_echo(&h, &format!("count_tokens version={v:?}"));
    }
}

#[tokio::test]
async fn anthropic_header_names_are_case_insensitive() {
    let app = app(None);
    let (s, _, base) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let baseline = stable(&json_body(&base));

    // HTTP のヘッダ名は大小文字を区別しない。hyper / axum は小文字へ正規化
    // するので、変則ケースでも同じ経路 (素通し) になる。
    for name in [
        "Anthropic-Version",
        "ANTHROPIC-VERSION",
        "anthropic-VERSION",
    ] {
        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[(name, "2023-06-01")],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "{name}: 本文が変わった"
        );
        assert_no_anthropic_header_echo(&h, name);
    }
    for name in ["Anthropic-Beta", "ANTHROPIC-BETA"] {
        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[(name, "prompt-caching-2024-07-31")],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "{name}: 本文が変わった"
        );
        assert_no_anthropic_header_echo(&h, name);
    }
}

// ---------------------------------------------------------------------------
// anthropic-beta: 長大値 / 重複

#[tokio::test]
async fn long_anthropic_beta_values_are_ignored() {
    let app = app(None);
    let (s, _, base) = send(&app, post_json("/v1/messages", &messages_body(false), &[])).await;
    assert_eq!(s, StatusCode::OK, "{base}");
    let baseline = stable(&json_body(&base));

    // 1 トークン 8 KiB。
    let single = format!("beta-{}", "a".repeat(8 * 1024));
    // 128 トークンのカンマ区切り (32 KiB 級)。
    let many = (0..128)
        .map(|i| format!("beta-token-{i}-{}", "b".repeat(200)))
        .collect::<Vec<_>>()
        .join(", ");

    for (label, v) in [("single-8k", single.as_str()), ("list-32k", many.as_str())] {
        let (s, h, body) = send(
            &app,
            post_json(
                "/v1/messages",
                &messages_body(false),
                &[("anthropic-beta", v)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{label}: {body}");
        assert_eq!(
            stable(&json_body(&body)),
            baseline,
            "{label}: 生成本文が変わった (beta を解釈している)"
        );
        assert_no_anthropic_header_echo(&h, label);
        // 長い値の先頭 32 文字が応答のどこにも出ないこと。
        assert_not_reflected(&h, &body, &v[..32], label);
    }
}

#[tokio::test]
async fn duplicate_anthropic_beta_headers_are_ignored() {
    let app = app(None);
    let (s, h, body) = send(
        &app,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[
                ("anthropic-beta", "prompt-caching-2024-07-31"),
                ("anthropic-beta", "unknown-beta-token-2099"),
                ("anthropic-beta", "messages-2023-12-15"),
            ],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_no_anthropic_header_echo(&h, "beta 3 本");
    assert!(
        h.get_all("anthropic-beta").iter().next().is_none(),
        "応答に beta が 1 本でも出ている"
    );

    // 重複 version も同じ (競合値でも 200)。
    let (s, _, body) = send(
        &app,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[
                ("anthropic-version", "2023-06-01"),
                ("anthropic-version", "1999-01-01"),
            ],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
}

// ---------------------------------------------------------------------------
// x-api-key

#[tokio::test]
async fn x_api_key_header_name_is_case_insensitive() {
    const KEY: &str = "sk-test-3306";
    let app = app(Some(KEY));
    for name in ["x-api-key", "X-Api-Key", "X-API-KEY"] {
        let (s, _, text) = send(
            &app,
            post_json("/v1/messages", &messages_body(false), &[(name, KEY)]),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name}: {text}");
    }
    // count_tokens も同じ。
    for name in ["X-Api-Key", "X-API-KEY"] {
        let (s, _, text) = send(
            &app,
            post_json(
                "/v1/messages/count_tokens",
                &count_tokens_body(),
                &[(name, KEY)],
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name} count_tokens: {text}");
    }
}

#[tokio::test]
async fn x_api_key_value_is_trimmed_and_case_sensitive() {
    const KEY: &str = "sk-test-3306";
    let app = app(Some(KEY));
    let body = messages_body(false);

    // 前後空白は落としてから比較する (現行契約)。
    for v in [format!(" {KEY}"), format!("{KEY} "), format!("  {KEY}  ")] {
        let (s, _, text) = send(&app, post_json("/v1/messages", &body, &[("x-api-key", &v)])).await;
        assert_eq!(s, StatusCode::OK, "v={v:?}: {text}");
    }

    // 値の大小文字は区別する。
    let upper = KEY.to_ascii_uppercase();
    let (s, _, text) = send(
        &app,
        post_json("/v1/messages", &body, &[("x-api-key", &upper)]),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "v={upper:?}: {text}");

    // 空 / 空白のみは 401。
    for v in ["", "   "] {
        let (s, _, text) = send(&app, post_json("/v1/messages", &body, &[("x-api-key", v)])).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "v={v:?}: {text}");
    }
}

#[tokio::test]
async fn duplicate_x_api_key_headers_use_the_first_value() {
    const KEY: &str = "sk-test-3306";
    let app = app(Some(KEY));
    let body = messages_body(false);

    // 先頭が正しい -> 通る (2 本目は見ない)。
    let (s, _, text) = send(
        &app,
        post_json(
            "/v1/messages",
            &body,
            &[("x-api-key", KEY), ("x-api-key", "sk-wrong")],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{text}");

    // 先頭が誤り -> 401 (2 本目が正しくても通さない)。先頭採用は決定的。
    let (s, _, text) = send(
        &app,
        post_json(
            "/v1/messages",
            &body,
            &[("x-api-key", "sk-wrong"), ("x-api-key", KEY)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{text}");
}

// ---------------------------------------------------------------------------
// 非 UTF-8 バイト

#[tokio::test]
async fn non_utf8_header_values_do_not_break_or_leak() {
    let open = app(None);
    let authed = app(Some("sk-test-3306"));

    // 非 UTF-8 の anthropic-beta は読まれないので 200 のまま。
    let mut req = post_json("/v1/messages", &messages_body(false), &[]);
    req.headers_mut().append(
        "anthropic-beta",
        HeaderValue::from_bytes(b"beta-\xff\xfe-3306").unwrap(),
    );
    let (s, h, body) = send(&open, req).await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_no_anthropic_header_echo(&h, "非 UTF-8 beta");

    // 非 UTF-8 の x-api-key は `to_str` に失敗して「無い」扱い -> 401。
    let mut req = post_json("/v1/messages", &messages_body(false), &[]);
    req.headers_mut().append(
        "x-api-key",
        HeaderValue::from_bytes(b"sk-\xff\xfe").unwrap(),
    );
    let (s, h, body) = send(&authed, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{body}");
    assert_eq!(json_body(&body)["error"]["type"], "authentication_error");
    assert_no_anthropic_header_echo(&h, "非 UTF-8 x-api-key");
    assert!(
        !headers_blob(&h).contains("sk-"),
        "キー片が応答ヘッダに漏れた"
    );
}

// ---------------------------------------------------------------------------
// 反射の不在 (成功 + 全エラークラス)

#[tokio::test]
async fn request_header_values_are_not_reflected_on_any_status() {
    const MARK: &str = "marker-3306-zzq";
    let open = app(None);
    let authed = app(Some("sk-test-3306"));
    let headers = [
        ("anthropic-version", MARK),
        ("anthropic-beta", MARK),
        ("x-request-id", "rid-3306"),
    ];

    // 200
    let (s, h, body) = send(
        &open,
        post_json("/v1/messages", &messages_body(false), &headers),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_not_reflected(&h, &body, MARK, "200");
    assert_no_anthropic_header_echo(&h, "200");

    // 200 SSE
    let (s, h, body) = send(
        &open,
        post_json("/v1/messages", &messages_body(true), &headers),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_not_reflected(&h, &body, MARK, "200 SSE");

    // 400 (壊れた JSON)
    let (s, h, body) = send(&open, post("/v1/messages", "{not json", &headers)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
    assert_not_reflected(&h, &body, MARK, "400");
    assert_no_anthropic_header_echo(&h, "400");

    // 401 (認証有効でキー無し。マーカーは version / beta にだけ載せる)
    let (s, h, body) = send(
        &authed,
        post_json("/v1/messages", &messages_body(false), &headers),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{body}");
    assert_not_reflected(&h, &body, MARK, "401");
    assert_no_anthropic_header_echo(&h, "401");

    // 404 (未知モデル)
    let mut unknown = messages_body(false);
    unknown["model"] = json!("no-such-model-3306");
    let (s, h, body) = send(&open, post_json("/v1/messages", &unknown, &headers)).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{body}");
    assert_not_reflected(&h, &body, MARK, "404 model");

    // 405 (GET)
    let mut req = get("/v1/messages");
    for (k, v) in headers {
        req.headers_mut().append(k, v.parse().unwrap());
    }
    let (s, h, body) = send(&open, req).await;
    assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{body}");
    assert_not_reflected(&h, &body, MARK, "405");
}

#[tokio::test]
async fn wrong_api_key_is_not_echoed_in_body_or_headers() {
    const WRONG: &str = "sk-wrong-marker-3306";
    let authed = app(Some("sk-test-3306"));

    let (s, h, body) = send(
        &authed,
        post_json(
            "/v1/messages",
            &messages_body(false),
            &[("x-api-key", WRONG)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{body}");
    assert_not_reflected(&h, &body, WRONG, "401 wrong key");
    assert_eq!(
        json_body(&body)["error"]["message"],
        "invalid x-api-key",
        "エラーメッセージは固定文言のはず: {body}"
    );

    // count_tokens も同じ。
    let (s, h, body) = send(
        &authed,
        post_json(
            "/v1/messages/count_tokens",
            &count_tokens_body(),
            &[("x-api-key", WRONG)],
        ),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "{body}");
    assert_not_reflected(&h, &body, WRONG, "count_tokens 401 wrong key");
}

// ---------------------------------------------------------------------------
// CORS プリフライト: ヘッダ名は返すが値は返さない

#[tokio::test]
async fn cors_preflight_reflects_requested_header_names_but_not_values() {
    let app = app(None);
    let mut req = Request::builder()
        .method("OPTIONS")
        .uri("/v1/messages")
        .header("origin", "http://127.0.0.1:5173")
        .header("access-control-request-method", "POST")
        .header(
            "access-control-request-headers",
            "anthropic-version, anthropic-beta, x-api-key",
        )
        .body(Body::empty())
        .unwrap();
    // 値は送らない (プリフライトには値が無い) が、念のため別ヘッダで
    // マーカーを載せても応答に出ないことを確認する。
    req.headers_mut().append(
        "anthropic-beta",
        HeaderValue::from_static("marker-3306-cors"),
    );

    let (s, h, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::NO_CONTENT, "{body}");
    assert_eq!(
        hdr(&h, "access-control-allow-origin").as_deref(),
        Some("http://127.0.0.1:5173")
    );
    let allow = hdr(&h, "access-control-allow-headers").unwrap_or_default();
    // 現行契約: 要求されたヘッダ名をそのまま返す (ブラウザが実際に送る名前)。
    assert!(allow.contains("anthropic-version"), "{allow}");
    assert!(allow.contains("anthropic-beta"), "{allow}");
    // 値は返さない。
    assert!(!allow.contains("marker-3306-cors"), "{allow}");
    assert_not_reflected(&h, &body, "marker-3306-cors", "preflight");

    // 通常応答には access-control-allow-headers を付けない。
    let mut req = post_json("/v1/messages", &messages_body(false), &[]);
    req.headers_mut()
        .append("origin", HeaderValue::from_static("http://127.0.0.1:5173"));
    let (s, h, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert!(
        h.get("access-control-allow-headers").is_none(),
        "通常応答に allow-headers が付いている"
    );
}
