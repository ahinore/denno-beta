//! task 2244: 認証ヘッダの字句・重複・非 ASCII 境界テスト
//! (`auth_edge_1529.rs` の追加網)。
//!
//! `check_auth` / `bearer_credential` の契約を、既存テストが薄い 4 軸で固定する:
//!
//! - スキーム名とヘッダ名の ASCII 大小: `Authorization` / `AUTHORIZATION`、
//!   `X-Api-Key` はいずれも同じヘッダとして扱われ、スキーム名は大小を無視する。
//! - 重複ヘッダ: `HeaderMap::get` は **最初の値** だけを見る。2 本目が正しくても
//!   1 本目が不一致なら 401。他方のヘッダが一致すれば OR で通る。
//! - 非 ASCII / 空白パディング: キーはバイト列比較 (NFC/NFD は畳まない)。
//!   `str::trim` は Unicode 空白 (NBSP / 全角空白) も落とすが、Bearer の
//!   区切りは ASCII 空白 1 個に限る。
//! - 空キー: 複数キー設定内の空エントリは候補にならず、空トークンとも一致しない。
//! - 401 は送信トークン (非 ASCII・空白付き・重複値を含む) を本文にもヘッダにも
//!   反映しない。
//!
//! `src/` は変更しない。実時間・スレッド競合・環境変数に依存しないので決定的。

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

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// `api_key` は本番と同じ「カンマ区切りの 1 本」(None = 認証なし)。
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

fn json_of(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or(Value::Null)
}

// ---------------------------------------------------------------------------
// リクエスト組み立て
// ---------------------------------------------------------------------------

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn get_with(uri: &str, name: &'static str, value: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .header(name, value)
        .body(Body::empty())
        .unwrap()
}

/// 非 ASCII を含み得るヘッダ値は `HeaderValue::from_bytes` で入れる。
fn get_with_bytes(uri: &str, name: &'static str, value: &[u8]) -> Request<Body> {
    let mut req = get(uri);
    req.headers_mut()
        .insert(name, HeaderValue::from_bytes(value).unwrap());
    req
}

/// 同じ名前のヘッダを 2 本持つリクエスト (`HeaderMap::get` は先頭だけ見る)。
fn get_with_duplicate(uri: &str, name: &'static str, first: &[u8], second: &[u8]) -> Request<Body> {
    let mut req = get(uri);
    req.headers_mut()
        .append(name, HeaderValue::from_bytes(first).unwrap());
    req.headers_mut()
        .append(name, HeaderValue::from_bytes(second).unwrap());
    req
}

fn get_x_key(uri: &str, key: &str) -> Request<Body> {
    get_with(uri, "x-api-key", key)
}

fn get_bearer(uri: &str, value: &str) -> Request<Body> {
    get_with(uri, "authorization", value)
}

// ---------------------------------------------------------------------------
// スキーム名・ヘッダ名の ASCII 大小
// ---------------------------------------------------------------------------

#[tokio::test]
async fn scheme_and_header_names_are_ascii_case_insensitive() {
    let key = "case-key-2244";
    let app = app(Some(key));

    // ヘッダ名は大小を問わない (HTTP の規約どおり)。
    for name in [
        "authorization",
        "Authorization",
        "AUTHORIZATION",
        "AuThOrIzAtIoN",
    ] {
        let req = get_with(MODELS, name, &format!("Bearer {key}"));
        let (s, _, body) = send(&app, req).await;
        assert_eq!(s, StatusCode::OK, "header = {name:?} body = {body}");
    }
    for name in ["x-api-key", "X-Api-Key", "X-API-KEY"] {
        let req = get_with(MODELS, name, key);
        let (s, _, body) = send(&app, req).await;
        assert_eq!(s, StatusCode::OK, "header = {name:?} body = {body}");
    }

    // スキーム名は ASCII 大小のみ畳む。非 ASCII の見た目類似は別物。
    for scheme in ["Bearer", "bearer", "BEARER", "BeArEr", "bEaReR"] {
        let (s, _, body) = send(&app, get_bearer(MODELS, &format!("{scheme} {key}"))).await;
        assert_eq!(s, StatusCode::OK, "scheme = {scheme:?} body = {body}");
    }
    for scheme in ["Bearér", "Веарер", "Bearer\u{0301}"] {
        let (s, _, _) = send(&app, get_bearer(MODELS, &format!("{scheme} {key}"))).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "scheme = {scheme:?}");
    }
}

// ---------------------------------------------------------------------------
// 重複ヘッダ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn duplicate_authorization_headers_use_the_first_value_only() {
    let app = app(Some("dup-auth-2244"));

    // 1 本目 = 正、2 本目 = 誤 → 通る。
    let req = get_with_duplicate(
        MODELS,
        "authorization",
        b"Bearer dup-auth-2244",
        b"Bearer wrong-2244",
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "先頭が正");

    // 1 本目 = 誤、2 本目 = 正 → 401 (先頭だけ見る)。
    let req = get_with_duplicate(
        MODELS,
        "authorization",
        b"Bearer wrong-2244",
        b"Bearer dup-auth-2244",
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "2 本目は無視される: {body}");

    // ヘッダ名の大小違いでも同じヘッダとして重複する。
    let mut req = get(MODELS);
    req.headers_mut().append(
        "Authorization",
        HeaderValue::from_static("Bearer wrong-2244"),
    );
    req.headers_mut().append(
        "authorization",
        HeaderValue::from_static("Bearer dup-auth-2244"),
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "大小違いも同一ヘッダ");
}

#[tokio::test]
async fn duplicate_x_api_key_headers_use_the_first_value_only() {
    let app = app(Some("dup-key-2244"));

    let req = get_with_duplicate(MODELS, "x-api-key", b"dup-key-2244", b"wrong-2244");
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "先頭が正");

    let req = get_with_duplicate(MODELS, "x-api-key", b"wrong-2244", b"dup-key-2244");
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "2 本目は無視される: {body}");
}

#[tokio::test]
async fn duplicate_headers_still_combine_with_the_other_header_by_or() {
    let app = app(Some("or-key-2244"));

    // 重複 Authorization の先頭は誤でも、x-api-key が一致すれば通る。
    let mut req = get_with_duplicate(
        MODELS,
        "authorization",
        b"Bearer wrong-2244",
        b"Bearer or-key-2244",
    );
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("or-key-2244"));
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "x-api-key 側で通す");

    // 重複 x-api-key の先頭は誤でも、Bearer が一致すれば通る。
    let mut req = get_with_duplicate(MODELS, "x-api-key", b"wrong-2244", b"or-key-2244");
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_static("Bearer or-key-2244"),
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "Bearer 側で通す");

    // 先頭 2 本が両方誤なら 401 (2 本目以降は決して見ない)。
    let mut req = get_with_duplicate(MODELS, "x-api-key", b"wrong-2244", b"also-wrong-2244");
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_static("Bearer wrong-2244"),
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// 非 ASCII トークン
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_ascii_header_values_are_treated_as_absent() {
    // `HeaderValue::to_str` は可視 ASCII 以外を拒否するため、非 ASCII の
    // 資格情報は trim 以前に「候補なし」になる。設定キー側が非 ASCII でも
    // ヘッダからは一致させられない (バイト比較まで到達しない)。
    let key = "鍵-2244-café";
    let app = app(Some(key));

    let req = get_with_bytes(MODELS, "x-api-key", key.as_bytes());
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "非 ASCII x-api-key: {body}");

    let bearer = format!("Bearer {key}");
    let req = get_with_bytes(MODELS, "authorization", bearer.as_bytes());
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "非 ASCII bearer");

    // NFD / ASCII 近似 / 大小違いも同様に通らない。
    for bad in [
        "鍵-2244-cafe\u{0301}",
        "鍵-2244",
        "鍵-2245-café",
        "かぎ-2244-café",
        "鍵-2244-CAFÉ",
        "key-2244-cafe",
    ] {
        let req = get_with_bytes(MODELS, "x-api-key", bad.as_bytes());
        let (s, _, _) = send(&app, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bad = {bad:?}");
    }

    // 非 ASCII 値は「ヘッダなし」と同じ扱い。もう一方の ASCII ヘッダが
    // 一致すれば OR で通る。
    let ascii_app = self::app(Some("ascii-2244"));
    let mut req = get(MODELS);
    req.headers_mut().insert(
        "x-api-key",
        HeaderValue::from_bytes("鍵-2244".as_bytes()).unwrap(),
    );
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_static("Bearer ascii-2244"),
    );
    let (s, _, _) = send(&ascii_app, req).await;
    assert_eq!(s, StatusCode::OK, "非 ASCII x-api-key + 正 bearer");
}

// ---------------------------------------------------------------------------
// 空白パディング
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ascii_whitespace_padding_is_trimmed_but_unicode_whitespace_is_rejected() {
    let key = "pad-key-2244";
    let app = app(Some(key));

    // ASCII の OWS (空白 / タブ) は trim されて一致する。
    let ascii_padded = [
        format!(" {key}"),
        format!("{key} "),
        format!("  {key}  "),
        format!("\t {key} \t"),
    ];
    for value in &ascii_padded {
        let req = get_with_bytes(MODELS, "x-api-key", value.as_bytes());
        let (s, _, body) = send(&app, req).await;
        assert_eq!(s, StatusCode::OK, "x-api-key = {value:?} body = {body}");

        let bearer = format!("Bearer {value}");
        let req = get_with_bytes(MODELS, "authorization", bearer.as_bytes());
        let (s, _, body) = send(&app, req).await;
        assert_eq!(s, StatusCode::OK, "bearer = {value:?} body = {body}");
    }

    // Unicode 空白 (NBSP / 全角空白 / LINE SEPARATOR) は `to_str` の
    // 可視 ASCII 判定で落ちるので、trim 以前に候補にならない。
    for value in [
        format!("\u{00A0}{key}\u{00A0}"),
        format!("\u{3000}{key}\u{3000}"),
        format!("\u{2028}{key}\u{2029}"),
        "\u{00A0}".to_string(),
        "\u{3000}".to_string(),
    ] {
        let req = get_with_bytes(MODELS, "x-api-key", value.as_bytes());
        let (s, _, _) = send(&app, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "x-api-key = {value:?}");

        let bearer = format!("Bearer {value}");
        let req = get_with_bytes(MODELS, "authorization", bearer.as_bytes());
        let (s, _, _) = send(&app, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bearer = {value:?}");
    }

    // 非 ASCII の片方が無効でも、他方の ASCII 正キーで通る。
    let mut req = get(MODELS);
    req.headers_mut().insert(
        "x-api-key",
        HeaderValue::from_bytes(format!("\u{00A0}{key}").as_bytes()).unwrap(),
    );
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_static("Bearer pad-key-2244"),
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "NBSP 付き x-api-key + 正 bearer");
}

#[tokio::test]
async fn bearer_separator_must_be_ascii_space() {
    let key = "sep-key-2244";
    let app = app(Some(key));

    // ASCII 空白 1 個以上は区切りとして有効。資格情報側の OWS は trim される。
    for value in [
        format!("Bearer {key}"),
        format!("Bearer  {key}"),
        format!("Bearer   {key}  "),
        format!("Bearer \t{key}\t"),
    ] {
        let (s, _, body) = send(&app, get_bearer(MODELS, &value)).await;
        assert_eq!(s, StatusCode::OK, "value = {value:?} body = {body}");
    }

    // 区切りが ASCII 空白でないものは資格情報を取り出せない。
    for value in [
        format!("Bearer\u{00A0}{key}"),
        format!("Bearer\u{3000}{key}"),
        format!("Bearer\t{key}"),
    ] {
        let req = get_with_bytes(MODELS, "authorization", value.as_bytes());
        let (s, _, _) = send(&app, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "value = {value:?}");
    }
}

// ---------------------------------------------------------------------------
// 空キー
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_entries_in_a_key_list_are_skipped() {
    // 空エントリは候補にならないが、同じリストの実キーは生きている。
    let app = app(Some("first-2244,,second-2244, ,third-2244"));

    for key in ["first-2244", "second-2244", "third-2244"] {
        let (s, _, body) = send(&app, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "key = {key} body = {body}");
    }

    // 空トークンは空エントリとも一致しない (長さ 0 同士でも「設定キーなし」)。
    for value in ["", " ", "\t", ","] {
        let (s, _, _) = send(&app, get_x_key(MODELS, value)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "value = {value:?}");
        let (s, _, _) = send(&app, get_bearer(MODELS, &format!("Bearer {value}"))).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bearer value = {value:?}");
    }
}

#[tokio::test]
async fn all_empty_key_lists_deny_every_request() {
    // 空エントリだけの設定はキー 0 本 = 全拒否 (開放にはならない)。
    for cfg in ["", ",", ",,", " , ,", "\t,\u{3000}"] {
        let app = app(Some(cfg));
        for (label, value) in [
            ("none", None),
            ("empty", Some("")),
            ("blank", Some("   ")),
            ("token", Some("anything-2244")),
        ] {
            let req = match value {
                None => get(MODELS),
                Some(v) => get_x_key(MODELS, v),
            };
            let (s, _, body) = send(&app, req).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "cfg = {cfg:?} {label} body = {body}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 非 UTF-8 ヘッダ値
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_utf8_header_values_are_ignored_without_panicking() {
    let key = "utf8-key-2244";
    let app = app(Some(key));

    // 非 UTF-8 の x-api-key は候補なし。Bearer 側で通る。
    let mut req = get(MODELS);
    req.headers_mut().insert(
        "x-api-key",
        HeaderValue::from_bytes(b"\xff\xfe-2244").unwrap(),
    );
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_static("Bearer utf8-key-2244"),
    );
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK);

    // 非 UTF-8 の Authorization は候補なし。x-api-key 側で通る。
    let mut req = get(MODELS);
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_bytes(b"Bearer \xff\xfe-2244").unwrap(),
    );
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("utf8-key-2244"));
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK);

    // 非 UTF-8 だけなら 401。
    let mut req = get(MODELS);
    req.headers_mut().insert(
        "authorization",
        HeaderValue::from_bytes(b"Bearer \xff\xfe").unwrap(),
    );
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "body = {body}");

    // 重複の先頭が非 UTF-8 でも、2 本目は読まれない (401)。
    let mut req = get(MODELS);
    req.headers_mut()
        .append("x-api-key", HeaderValue::from_bytes(b"\xff").unwrap());
    req.headers_mut()
        .append("x-api-key", HeaderValue::from_static("utf8-key-2244"));
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// 401 がトークンを反映しないこと
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unauthorized_never_echoes_submitted_tokens() {
    let configured = "secret-2244";
    let app = app(Some(configured));

    let submitted: [&[u8]; 6] = [
        b"guess-2244",
        "鍵-2244".as_bytes(),
        "\u{3000}pad-2244\u{3000}".as_bytes(),
        b"\xff\xfe",
        b"Bearer wrong-2244",
        b"Bearer ",
    ];

    for value in submitted {
        let (s, headers, body) = send(&app, get_with_bytes(MODELS, "x-api-key", value)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "value = {value:?}");

        let v = json_of(&body);
        assert_eq!(v["type"], "error", "body = {body}");
        assert_eq!(v["error"]["type"], "authentication_error", "body = {body}");
        assert_eq!(v["error"]["message"], "invalid x-api-key", "body = {body}");

        // 本文には設定キーも送信トークンも現れない。
        assert!(!body.contains(configured), "設定キーが漏れた: {body}");
        let token = String::from_utf8_lossy(value).to_string();
        let visible = token.trim();
        if !visible.is_empty() {
            assert!(!body.contains(visible), "送信トークンが漏れた: {body}");
        }
        for (name, hv) in headers.iter() {
            let text = String::from_utf8_lossy(hv.as_bytes()).to_string();
            assert!(
                !text.contains(configured),
                "ヘッダ {name} に設定キー: {text}"
            );
            if !visible.is_empty() {
                assert!(
                    !text.contains(visible),
                    "ヘッダ {name} に送信トークン: {text}"
                );
            }
        }
    }

    // 重複ヘッダでも 2 本目の値は応答に出ない。
    let req = get_with_duplicate(MODELS, "x-api-key", b"first-2244", b"second-2244");
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(!body.contains("first-2244"), "body = {body}");
    assert!(!body.contains("second-2244"), "body = {body}");
}
