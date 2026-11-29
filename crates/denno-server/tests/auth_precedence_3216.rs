//! task 3216: 資格情報ヘッダの優先順位 (`Authorization` vs `x-api-key`) と
//! 重複ヘッダの監査。
//!
//! 既存の `auth_edges_3054` / `auth_matrix_edges_2719` / `auth_multi_key_edge_2504`
//! は 1 本のヘッダを主に見ている。ここでは **両方を同時に送ったとき** と
//! **同じ名前のヘッダを複数送ったとき** に何が起きるかを固定する。
//!
//! 監査結果 (実装 `check_auth` の挙動):
//!
//! - 優先順位は無い。両ヘッダは OR で、どちらか 1 つが設定キーに一致すれば
//!   受理する。片方が不正・別スキーム・空でも、もう片方が正しければ通る。
//! - 空 / 空白のみ / 非 UTF-8 / 非 Bearer の値は「候補なし」として捨てられ、
//!   相手側の判定を妨げない。
//! - 同じ名前のヘッダが複数ある場合、実装は `HeaderMap::get` で **最初の 1 個**
//!   だけを見る。2 個目以降は黙って無視され、400 などの「重複拒否」はしない。
//!   先頭が不正で 2 個目が正しい場合は 401 (fail-closed)。逆に先頭が正しければ
//!   2 個目が何であっても受理する。バイパスは無い。
//! - `x-api-key` は Bearer 形式を剥がさず、`Authorization` は生のキーを受け
//!   付けない (スキーム必須)。カンマ連結も分割しない。
//!
//! `src/` は変更しない。GPU・ネットワーク・環境変数・実時間に依存しない。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const MODELS: &str = "/v1/models";
const KEY: &str = "prec-3216-good";
const OTHER_KEY: &str = "prec-3216-other";
const BAD: &str = "prec-3216-wrong";

/// 保護ルート全件 (task 3054 と同じ一覧。`/api/show` `/api/ps` は fallback)。
const ROUTES: &[(&str, &str, &str)] = &[
    ("GET", "/v1/models", ""),
    ("GET", "/v1/models/denno-test", ""),
    ("POST", "/v1/messages", "{}"),
    ("POST", "/v1/messages/count_tokens", "{}"),
    ("POST", "/v1/chat/completions", "{}"),
    ("POST", "/v1/completions", "{}"),
    ("GET", "/api/tags", ""),
    ("GET", "/api/version", ""),
    ("POST", "/api/chat", "{}"),
    ("POST", "/api/generate", "{}"),
    ("POST", "/api/show", "{}"),
    ("GET", "/api/ps", ""),
    ("GET", "/v1/cache/stats", ""),
    ("DELETE", "/v1/cache", ""),
];

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn app(api_key: Option<&str>) -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    denno_server::router(Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    }))
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

// ---------------------------------------------------------------------------
// リクエスト組み立て
// ---------------------------------------------------------------------------

fn request(method: &str, path: &str, body: &str) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(path);
    if method == "POST" {
        builder = builder.header("content-type", "application/json");
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

/// 値を `append` するので、同じ名前を繰り返し呼ぶと重複ヘッダになる。
fn append_header(mut req: Request<Body>, name: &'static str, value: &str) -> Request<Body> {
    req.headers_mut()
        .append(name, HeaderValue::from_str(value).unwrap());
    req
}

fn append_header_bytes(mut req: Request<Body>, name: &'static str, value: &[u8]) -> Request<Body> {
    req.headers_mut()
        .append(name, HeaderValue::from_bytes(value).unwrap());
    req
}

/// 両ヘッダを 1 回ずつ載せたリクエスト。
fn pair(
    method: &str,
    path: &str,
    body: &str,
    x_api_key: Option<&str>,
    authorization: Option<&str>,
) -> Request<Body> {
    let mut req = request(method, path, body);
    if let Some(v) = x_api_key {
        req = append_header(req, "x-api-key", v);
    }
    if let Some(v) = authorization {
        req = append_header(req, "authorization", v);
    }
    req
}

fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or(Value::Null)
}

/// 認証を通過したか (401 でないこと)。通過後は本文の検証で 4xx になり得る。
fn passed(status: StatusCode) -> bool {
    status != StatusCode::UNAUTHORIZED
}

// ---------------------------------------------------------------------------
// 1. 両方一致 / 片方だけ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn both_headers_matching_are_accepted_on_every_protected_route() {
    let app = app(Some(KEY));

    for (method, path, body) in ROUTES {
        for (label, req) in [
            ("x-api-key only", pair(method, path, body, Some(KEY), None)),
            (
                "authorization only",
                pair(method, path, body, None, Some(&bearer(KEY))),
            ),
            (
                "both matching",
                pair(method, path, body, Some(KEY), Some(&bearer(KEY))),
            ),
        ] {
            let (s, _, resp) = send(&app, req).await;
            assert!(
                passed(s),
                "{method} {path} ({label}) が正しい資格情報で 401 になった: {s} {resp}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 競合 (優先順位が無いこと)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn conflicting_headers_are_ored_without_precedence_on_every_route() {
    let app = app(Some(KEY));

    for (method, path, body) in ROUTES {
        let cases = [
            (
                "x-api-key good + authorization bad",
                pair(method, path, body, Some(KEY), Some(&bearer(BAD))),
            ),
            (
                "x-api-key bad + authorization good",
                pair(method, path, body, Some(BAD), Some(&bearer(KEY))),
            ),
        ];
        for (label, req) in cases {
            let (s, _, resp) = send(&app, req).await;
            assert!(
                passed(s),
                "{method} {path} ({label}) で一致する側が無視された: {s} {resp}"
            );
        }

        // 両方不正なら必ず 401。
        let req = pair(
            method,
            path,
            body,
            Some(BAD),
            Some(&bearer("also-wrong-3216")),
        );
        let (s, _, _) = send(&app, req).await;
        assert_eq!(
            s,
            StatusCode::UNAUTHORIZED,
            "{method} {path} 両方不正が通った"
        );
    }
}

#[tokio::test]
async fn either_configured_key_may_arrive_through_either_header() {
    let app = app(Some(&format!("{KEY},{OTHER_KEY}")));

    // 別々の設定キーを 2 本のヘッダで送っても、それぞれ一致すれば通る。
    let (s, _, body) = send(
        &app,
        pair("GET", MODELS, "", Some(KEY), Some(&bearer(OTHER_KEY))),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body = {body}");

    let (s, _, body) = send(
        &app,
        pair("GET", MODELS, "", Some(OTHER_KEY), Some(&bearer(KEY))),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body = {body}");

    // どちらも設定に無い 2 本は 401。
    let (s, _, _) = send(&app, pair("GET", MODELS, "", Some(BAD), Some(&bearer(BAD)))).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// 3. 片方が空・壊れていても相手を妨げない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_or_malformed_peer_header_does_not_block_a_valid_credential() {
    let app = app(Some(KEY));

    // x-api-key 側が空 / 空白 / 非 UTF-8 でも、Authorization が正しければ通る。
    for (label, x) in [
        ("empty", Some("")),
        ("blank", Some("   ")),
        ("tab", Some("\t")),
    ] {
        let (s, _, body) = send(&app, pair("GET", MODELS, "", x, Some(&bearer(KEY)))).await;
        assert_eq!(s, StatusCode::OK, "x-api-key {label}: {body}");
    }
    let req = append_header_bytes(
        pair("GET", MODELS, "", None, Some(&bearer(KEY))),
        "x-api-key",
        &[0x80, 0xff],
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "x-api-key 非 UTF-8: {body}");

    // Authorization 側が空 / 空白 / Bearer 空 / 別スキーム / スキーム無し /
    // 非 UTF-8 でも、x-api-key が正しければ通る。
    for (label, auth) in [
        ("empty", String::new()),
        ("blank", "   ".to_string()),
        ("bearer-empty", "Bearer ".to_string()),
        ("bearer-blank", "Bearer    ".to_string()),
        ("basic", format!("Basic {KEY}")),
        ("raw-key", KEY.to_string()),
        ("token", format!("Token {KEY}")),
        ("bearer-no-sep", "Bearer".to_string()),
    ] {
        let (s, _, body) = send(&app, pair("GET", MODELS, "", Some(KEY), Some(&auth))).await;
        assert_eq!(s, StatusCode::OK, "authorization {label}: {body}");
    }
    let req = append_header_bytes(
        pair("GET", MODELS, "", Some(KEY), None),
        "authorization",
        &[0x80, 0xff],
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "authorization 非 UTF-8: {body}");
}

#[tokio::test]
async fn both_headers_empty_or_malformed_is_unauthorized() {
    let app = app(Some(KEY));

    for (label, x, auth) in [
        ("empty pair", Some(""), Some(String::new())),
        ("blank pair", Some("  "), Some("   ".to_string())),
        ("bearer empty", None, Some("Bearer ".to_string())),
        ("basic only", None, Some(format!("Basic {KEY}"))),
        ("raw only", None, Some(KEY.to_string())),
        ("wrong both", Some(BAD), Some(bearer(BAD))),
    ] {
        let (s, _, body) = send(&app, pair("GET", MODELS, "", x, auth.as_deref())).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{label}: {body}");
    }
}

// ---------------------------------------------------------------------------
// 4. 重複ヘッダ: 先頭だけを見る (fail-closed、400 で拒否はしない)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_header_uses_the_first_occurrence_only() {
    let app = app(Some(KEY));

    // x-api-key: 先頭が不正なら 2 個目が正しくても 401 (fail-closed)。
    let req = append_header(
        append_header(request("GET", MODELS, ""), "x-api-key", BAD),
        "x-api-key",
        KEY,
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "x-api-key 先頭不正: {body}");

    // 先頭が正しければ 2 個目が不正でも受理。
    let req = append_header(
        append_header(request("GET", MODELS, ""), "x-api-key", KEY),
        "x-api-key",
        BAD,
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "x-api-key 先頭正: {body}");

    // authorization も同じ規則。
    let req = append_header(
        append_header(request("GET", MODELS, ""), "authorization", &bearer(BAD)),
        "authorization",
        &bearer(KEY),
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(
        s,
        StatusCode::UNAUTHORIZED,
        "authorization 先頭不正: {body}"
    );

    let req = append_header(
        append_header(request("GET", MODELS, ""), "authorization", &bearer(KEY)),
        "authorization",
        &bearer(BAD),
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "authorization 先頭正: {body}");

    // 2 個とも正しければ当然通る。
    let req = append_header(
        append_header(request("GET", MODELS, ""), "x-api-key", KEY),
        "x-api-key",
        KEY,
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "x-api-key 重複 2 個とも正: {body}");
}

#[tokio::test]
async fn duplicate_header_name_casing_does_not_create_a_second_slot() {
    let app = app(Some(KEY));

    // ヘッダ名の大小は同一視されるので、`X-Api-Key` + `x-api-key` も重複扱い。
    let req = append_header(
        append_header(request("GET", MODELS, ""), "X-Api-Key", BAD),
        "x-api-key",
        KEY,
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "大小混在の重複: {body}");

    let req = append_header(
        append_header(request("GET", MODELS, ""), "Authorization", &bearer(BAD)),
        "authorization",
        &bearer(KEY),
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(
        s,
        StatusCode::UNAUTHORIZED,
        "Authorization 大小混在の重複: {body}"
    );
}

#[tokio::test]
async fn three_duplicates_ignore_everything_after_the_first() {
    let app = app(Some(KEY));

    // 3 個目に正しい値があっても、先頭 2 個が不正なら 401。
    let mut req = request("GET", MODELS, "");
    for v in [BAD, "second-wrong-3216", KEY] {
        req = append_header(req, "x-api-key", v);
    }
    assert_eq!(req.headers().get_all("x-api-key").iter().count(), 3);
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "3 重複の 3 個目: {body}");

    // 先頭が正しければ 2・3 個目は不正でも受理。
    let mut req = request("GET", MODELS, "");
    for v in [KEY, BAD, "third-wrong-3216"] {
        req = append_header(req, "x-api-key", v);
    }
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "3 重複の先頭正: {body}");
}

#[tokio::test]
async fn duplicate_headers_are_not_rejected_with_a_client_error() {
    let app = app(Some(KEY));

    // 監査結果の固定: 重複は 400/422 等で「拒否」されず、認証判定だけが起きる。
    // (受理 = 200、不一致 = 401 のどちらか)。
    let duplicates: Vec<(&str, Request<Body>)> = vec![
        (
            "x-api-key 重複 (不正, 正)",
            append_header(
                append_header(request("GET", MODELS, ""), "x-api-key", BAD),
                "x-api-key",
                KEY,
            ),
        ),
        (
            "x-api-key 重複 (正, 不正)",
            append_header(
                append_header(request("GET", MODELS, ""), "x-api-key", KEY),
                "x-api-key",
                BAD,
            ),
        ),
        (
            "authorization 重複 (不正, 正)",
            append_header(
                append_header(request("GET", MODELS, ""), "authorization", &bearer(BAD)),
                "authorization",
                &bearer(KEY),
            ),
        ),
        (
            "両ヘッダ重複",
            append_header(
                append_header(
                    append_header(
                        append_header(request("GET", MODELS, ""), "x-api-key", BAD),
                        "x-api-key",
                        KEY,
                    ),
                    "authorization",
                    &bearer(BAD),
                ),
                "authorization",
                &bearer(KEY),
            ),
        ),
    ];
    for (label, req) in duplicates {
        let (s, _, body) = send(&app, req).await;
        assert!(
            s == StatusCode::OK || s == StatusCode::UNAUTHORIZED,
            "{label} が想定外の {s} で返った (重複を 4xx で拒否している?): {body}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 重複ヘッダでも 2 種類のヘッダ間の OR は保たれる
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicates_of_one_header_still_leave_the_other_header_effective() {
    let app = app(Some(KEY));

    // x-api-key が重複で全滅でも、Authorization が正しければ通る。
    let req = append_header(
        append_header(
            append_header(request("GET", MODELS, ""), "x-api-key", BAD),
            "x-api-key",
            "another-wrong-3216",
        ),
        "authorization",
        &bearer(KEY),
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(
        s,
        StatusCode::OK,
        "重複 x-api-key + 正 Authorization: {body}"
    );

    // 逆も同じ。
    let req = append_header(
        append_header(
            append_header(request("GET", MODELS, ""), "authorization", &bearer(BAD)),
            "authorization",
            &bearer("another-wrong-3216"),
        ),
        "x-api-key",
        KEY,
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(
        s,
        StatusCode::OK,
        "重複 Authorization + 正 x-api-key: {body}"
    );

    // 両方の重複が全滅なら 401。
    let req = append_header(
        append_header(
            append_header(
                append_header(request("GET", MODELS, ""), "x-api-key", BAD),
                "x-api-key",
                "x2-wrong-3216",
            ),
            "authorization",
            &bearer(BAD),
        ),
        "authorization",
        &bearer("a2-wrong-3216"),
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// 6. 形式の取り違え (x-api-key に Bearer / Authorization に生キー)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn header_formats_are_not_interchangeable() {
    let app = app(Some(KEY));

    // x-api-key は Bearer を剥がさない。
    let (s, _, body) = send(&app, pair("GET", MODELS, "", Some(&bearer(KEY)), None)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "x-api-key に Bearer: {body}");

    // Authorization はスキーム無しの生キーを受け付けない。
    let (s, _, body) = send(&app, pair("GET", MODELS, "", None, Some(KEY))).await;
    assert_eq!(
        s,
        StatusCode::UNAUTHORIZED,
        "Authorization に生キー: {body}"
    );

    // カンマ連結は分割しない (2 つの値として解釈されない)。
    let joined = format!("{BAD}, {KEY}");
    let (s, _, body) = send(&app, pair("GET", MODELS, "", Some(&joined), None)).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "x-api-key カンマ連結: {body}");

    let joined_auth = format!("Bearer {BAD}, {KEY}");
    let (s, _, body) = send(&app, pair("GET", MODELS, "", None, Some(&joined_auth))).await;
    assert_eq!(
        s,
        StatusCode::UNAUTHORIZED,
        "Authorization カンマ連結: {body}"
    );
}

// ---------------------------------------------------------------------------
// 7. 401 の非反射と形の安定 (競合・重複経路)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unauthorized_body_is_stable_and_never_reflects_conflicting_values() {
    let app = app(Some(&format!("{KEY},{OTHER_KEY}")));

    let (s0, _, base) = send(&app, request("GET", MODELS, "")).await;
    assert_eq!(s0, StatusCode::UNAUTHORIZED);
    assert_eq!(json_of(&base)["error"]["type"], "authentication_error");

    let cases: Vec<(&str, Request<Body>)> = vec![
        (
            "両方不正",
            pair("GET", MODELS, "", Some(BAD), Some(&bearer(BAD))),
        ),
        (
            "x-api-key 重複全滅",
            append_header(
                append_header(request("GET", MODELS, ""), "x-api-key", BAD),
                "x-api-key",
                KEY,
            ),
        ),
        (
            "authorization 形式違い",
            pair("GET", MODELS, "", Some(BAD), Some(&format!("Basic {KEY}"))),
        ),
        (
            "x-api-key に Bearer",
            pair("GET", MODELS, "", Some(&bearer(KEY)), Some(&bearer(BAD))),
        ),
    ];

    for (label, req) in cases {
        let (s, headers, body) = send(&app, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{label}");
        assert_eq!(body, base, "{label}: 401 本文が経路で変わった");
        for secret in [KEY, OTHER_KEY, BAD, "also-wrong-3216", "another-wrong-3216"] {
            assert!(
                !body.contains(secret),
                "{label}: 本文に {secret:?} が漏れた: {body}"
            );
            for (name, value) in headers.iter() {
                let hv = value.to_str().unwrap_or("");
                assert!(
                    !hv.contains(secret),
                    "{label}: ヘッダ {name} に {secret:?} が漏れた: {hv}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. 認証なし設定では両ヘッダは無視される
// ---------------------------------------------------------------------------

#[tokio::test]
async fn open_mode_ignores_both_headers_including_duplicates() {
    let app = app(None);

    let (s, _, body) = send(&app, request("GET", MODELS, "")).await;
    assert_eq!(s, StatusCode::OK, "body = {body}");

    for (label, req) in [
        (
            "両方不正",
            pair("GET", MODELS, "", Some(BAD), Some(&bearer(BAD))),
        ),
        (
            "重複",
            append_header(
                append_header(request("GET", MODELS, ""), "x-api-key", BAD),
                "x-api-key",
                KEY,
            ),
        ),
    ] {
        let (s, _, body) = send(&app, req).await;
        assert_eq!(s, StatusCode::OK, "open mode {label}: {body}");
    }
}
