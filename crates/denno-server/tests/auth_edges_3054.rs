//! task 3054: API キー認証の境界監査 (`Authorization: Bearer` / `x-api-key`)。
//!
//! 既存の `auth_edge_1529` / `auth_scheme_edge_2244` / `auth_matrix_edges_2719` /
//! `auth_multi_key_edge_2504` が単一キー・複数キー・字句を個別に固定している。
//! ここでは task 3054 の監査観点を **1 ファイルで横断的に** 固定する:
//!
//! - Bearer スキーム名の ASCII 大小 (全 64 通り) と非 Bearer / 非 ASCII の拒否。
//! - 資格情報の前後 OWS は落ち、内部バイトは有意 (空白・大小を畳まない)。
//! - 複数キー allowlist: どの位置のキーでも受理し、接頭辞・延長・大小違いは拒否。
//! - 空キー拒否: 空エントリは候補にならず、空トークンは決して一致しない。
//!   空だけの設定は「開放」ではなく全拒否。
//! - `constant_time_eq` はバイト単位の完全一致だけを真にする (長さ・接頭辞・
//!   埋め込み NUL・高位バイトを含む)。タイミングそのものは決定論的に測れない
//!   ため、性質 (早期一致の有無で結果が変わらないこと) を検証する。
//! - 401 は送信トークン / 設定キーを本文にもヘッダにも反射しない。本文は
//!   推測の形 (欠落 / 空 / 短い / 長い) に依存しない。
//! - 保護ルート全件が資格情報なしで 401、公開ルート (`/health` `/metrics`
//!   `/ready`) は 401 にならない。
//!
//! `src/` は変更しない。実時間・スレッド競合・環境変数に依存しない。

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

/// 401 本文に絶対に現れてはいけない目印。設定キーの 1 つとしても使う。
const CANARY: &str = "canary-3054-never-reflect";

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

fn get_with_bytes(uri: &str, name: &'static str, value: &[u8]) -> Request<Body> {
    let mut req = get(uri);
    req.headers_mut()
        .insert(name, HeaderValue::from_bytes(value).unwrap());
    req
}

fn get_x_key(uri: &str, key: &str) -> Request<Body> {
    get_with(uri, "x-api-key", key)
}

fn get_bearer(uri: &str, value: &str) -> Request<Body> {
    get_with(uri, "authorization", value)
}

/// `method` / `path` / ボディを持つ保護ルートのリクエスト (資格情報なし)。
fn protected_request(method: &str, path: &str, body: &'static str) -> Request<Body> {
    let mut builder = Request::builder().method(method).uri(path);
    if method == "POST" {
        builder = builder.header("content-type", "application/json");
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

// ---------------------------------------------------------------------------
// Bearer スキーム名
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bearer_scheme_ascii_case_combinations_are_all_accepted() {
    let key = "scheme-3054";
    let app = app(Some(key));

    // "bearer" の各文字を大文字 / 小文字にした全 64 通り。
    for mask in 0u32..64 {
        let scheme: String = "bearer"
            .chars()
            .enumerate()
            .map(|(i, c)| {
                if mask & (1 << i) != 0 {
                    c.to_ascii_uppercase()
                } else {
                    c
                }
            })
            .collect();
        let (s, _, body) = send(&app, get_bearer(MODELS, &format!("{scheme} {key}"))).await;
        assert_eq!(s, StatusCode::OK, "scheme = {scheme:?} body = {body}");
    }
}

#[tokio::test]
async fn non_bearer_and_non_ascii_schemes_are_rejected() {
    let key = "scheme-reject-3054";
    let app = app(Some(key));

    // 別スキーム・空スキーム・スキーム無しは拒否。
    for value in [
        format!("Basic {key}"),
        format!("Token {key}"),
        format!("Bearer2 {key}"),
        format!("{key}"),
        key.to_string(),
    ] {
        let (s, _, _) = send(&app, get_bearer(MODELS, &value)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "value = {value:?}");
    }

    // 非 ASCII の見た目類似はスキームとして畳まない。
    // (`HeaderValue::to_str` が可視 ASCII 以外を拒否するため候補にならない)
    for scheme in ["Bearér", "Веарер", "Bearer\u{0301}"] {
        let value = format!("{scheme} {key}");
        let (s, _, _) = send(&app, get_with_bytes(MODELS, "authorization", value.as_bytes())).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "scheme = {scheme:?}");
    }
}

// ---------------------------------------------------------------------------
// 資格情報の空白
// ---------------------------------------------------------------------------

#[tokio::test]
async fn credential_ows_is_trimmed_but_inner_bytes_are_significant() {
    let key = "space-3054-key";
    let app = app(Some(key));

    // 前後の ASCII OWS (空白 / タブ) は落ちる。
    for sent in [
        format!(" {key}"),
        format!("{key} "),
        format!("  {key}  "),
        format!("\t {key} \t"),
    ] {
        let (s, _, body) = send(&app, get_x_key(MODELS, &sent)).await;
        assert_eq!(s, StatusCode::OK, "x-api-key = {sent:?} body = {body}");

        let (s, _, body) = send(&app, get_bearer(MODELS, &format!("Bearer {sent}"))).await;
        assert_eq!(s, StatusCode::OK, "bearer = {sent:?} body = {body}");
    }

    // 内部の空白はキーの一部。挿入・分割・置換は一致しない。
    for sent in [
        "space 3054-key".to_string(),
        "space-3054 key".to_string(),
        " space - 3054-key ".to_string(),
        "space--3054-key".to_string(),
    ] {
        let (s, _, _) = send(&app, get_x_key(MODELS, &sent)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "sent = {sent:?}");
    }

    // Bearer の区切りは ASCII 空白 1 個以上。タブ区切りは資格情報を取り出せない。
    for value in [
        format!("Bearer\t{key}"),
        format!("Bearer\u{00A0}{key}"),
        format!("Bearer\u{3000}{key}"),
    ] {
        let (s, _, _) = send(&app, get_with_bytes(MODELS, "authorization", value.as_bytes())).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "value = {value:?}");
    }
}

// ---------------------------------------------------------------------------
// 複数キー allowlist
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multi_key_allowlist_accepts_every_position_and_rejects_near_misses() {
    let keys = ["key-a-3054", "key-b-3054", "key-c-3054", CANARY, "key-e-3054"];
    let cfg = keys.join(",");
    let app = app(Some(&cfg));

    for key in keys {
        let (s, _, body) = send(&app, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "x-api-key = {key} body = {body}");
        let (s, _, body) = send(&app, get_bearer(MODELS, &format!("Bearer {key}"))).await;
        assert_eq!(s, StatusCode::OK, "Bearer = {key} body = {body}");
    }

    // 接頭辞・延長・1 バイト違い・大小違いはすべて拒否。
    for bad in [
        "key-a-305",
        "key-a-30540",
        "key-a-3055",
        "KEY-A-3054",
        "key-b-3054x",
        "key-d-3054",
    ] {
        let (s, _, _) = send(&app, get_x_key(MODELS, bad)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bad = {bad:?}");
    }
}

#[tokio::test]
async fn empty_and_blank_entries_never_authenticate() {
    // 空エントリを含んでも実キーは生きている。
    let app = app(Some("first-3054,,second-3054, ,third-3054"));

    for key in ["first-3054", "second-3054", "third-3054"] {
        let (s, _, body) = send(&app, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "key = {key} body = {body}");
    }

    // 空トークンは空エントリとも一致しない。
    for value in ["", " ", "\t", ","] {
        let (s, _, _) = send(&app, get_x_key(MODELS, value)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "x-api-key = {value:?}");
        let (s, _, _) = send(&app, get_bearer(MODELS, &format!("Bearer {value}"))).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bearer = {value:?}");
    }
}

#[tokio::test]
async fn all_empty_key_config_denies_every_request() {
    // 空だけの設定は「キー 0 本」= 全拒否 (開放にはならない)。
    for cfg in ["", ",", ",,", " , ,", "\t,\u{3000}"] {
        let app = app(Some(cfg));
        for (label, req) in [
            ("none", get(MODELS)),
            ("empty", get_x_key(MODELS, "")),
            ("blank", get_x_key(MODELS, "   ")),
            ("token", get_x_key(MODELS, "anything-3054")),
            ("bearer-empty", get_bearer(MODELS, "Bearer ")),
        ] {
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
// 定数時間比較の性質
// ---------------------------------------------------------------------------

#[test]
fn constant_time_eq_is_bytewise_and_length_safe() {
    use denno_server::constant_time_eq;

    // 同一バイト列だけが真。
    assert!(constant_time_eq(b"", b""));
    assert!(constant_time_eq(b"secret-3054", b"secret-3054"));
    assert!(constant_time_eq("鍵-3054".as_bytes(), "鍵-3054".as_bytes()));

    // 長さ違い (接頭辞 / 延長) は必ず偽。
    assert!(!constant_time_eq(b"secret-3054", b"secret-305"));
    assert!(!constant_time_eq(b"secret-305", b"secret-3054"));
    assert!(!constant_time_eq(b"", b"x"));
    assert!(!constant_time_eq(b"x", b""));
    assert!(!constant_time_eq(b"a", b"a\0"));
    assert!(!constant_time_eq(b"a\0", b"a"));

    // 埋め込み NUL / 高位バイトも 1 バイト単位で比較する。
    assert!(constant_time_eq(b"ab\0cd", b"ab\0cd"));
    assert!(!constant_time_eq(b"ab\0cd", b"ab\0ce"));
    assert!(constant_time_eq(&[0xff, 0x80, 0x00], &[0xff, 0x80, 0x00]));
    assert!(!constant_time_eq(&[0xff, 0x80, 0x00], &[0xff, 0x80, 0x01]));
}

#[test]
fn constant_time_eq_rejects_a_mutation_at_every_position() {
    use denno_server::constant_time_eq;

    // どの位置で一致が途切れても結果は同じ「偽」。位置によって結果が
    // 変わらない (早期一致の有無で判定が揺れない) ことを全位置で確認する。
    let secret = b"constant-time-secret-3054";
    assert!(constant_time_eq(secret, secret));
    for i in 0..secret.len() {
        let mut mutated = secret.to_vec();
        mutated[i] ^= 0x01;
        assert!(
            !constant_time_eq(&mutated, secret),
            "position = {i} の 1 ビット反転を許した"
        );
        assert!(
            !constant_time_eq(secret, &mutated),
            "position = {i} の 1 ビット反転 (逆順) を許した"
        );
    }
}

#[tokio::test]
async fn matching_key_position_does_not_change_the_outcome() {
    // 設定内のどの位置で一致しても受理され、どの位置の 1 バイト違いも拒否される
    // (比較が設定順の早期打ち切りに依存しないことの観測可能な側面)。
    let keys = ["pos-a-3054", "pos-b-3054", "pos-c-3054", "pos-d-3054"];
    let app = app(Some(&keys.join(",")));

    for key in keys {
        let (s, _, _) = send(&app, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "key = {key}");
    }
    for key in keys {
        let bad = format!("{key}x");
        let (s, _, _) = send(&app, get_x_key(MODELS, &bad)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bad = {bad}");
    }
}

// ---------------------------------------------------------------------------
// ヘッダの OR / 重複
// ---------------------------------------------------------------------------

#[tokio::test]
async fn the_two_credential_headers_are_ored() {
    let key = "or-3054";
    let app = app(Some(key));

    // 片方が誤でも他方が正なら通る。
    let mut req = get(MODELS);
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("wrong-3054"));
    req.headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer or-3054"));
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "x-api-key 誤 + Bearer 正: {body}");

    let mut req = get(MODELS);
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("or-3054"));
    req.headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer wrong-3054"));
    let (s, _, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::OK, "x-api-key 正 + Bearer 誤: {body}");

    // 両方誤なら 401。
    let mut req = get(MODELS);
    req.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("wrong-3054"));
    req.headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer also-wrong-3054"));
    let (s, _, _) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// 401 の非反射・形の安定
// ---------------------------------------------------------------------------

fn assert_no_reflection(label: &str, headers: &HeaderMap, body: &str, secrets: &[&str]) {
    for secret in secrets {
        // 空文字列・空白のみはどの本文にも含まれるので反射判定に使わない。
        if secret.trim().is_empty() {
            continue;
        }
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

#[tokio::test]
async fn unauthorized_body_is_identical_across_guess_shapes_and_never_echoes() {
    let configured = ["cfg-a-3054", "cfg-b-3054", CANARY, "cfg-d-3054"];
    let app = app(Some(&configured.join(",")));

    let (s0, _, base) = send(&app, get(MODELS)).await;
    assert_eq!(s0, StatusCode::UNAUTHORIZED);

    let long = "z".repeat(4096);
    let shapes: Vec<(&str, Option<&str>)> = vec![
        ("missing", None),
        ("empty", Some("")),
        ("blank", Some(" ")),
        ("short", Some("shrt3054")),
        ("prefix", Some("cfg-a-305")),
        ("extension", Some("cfg-a-30540")),
        ("near", Some("cfg-c-3054")),
        ("long", Some(long.as_str())),
    ];
    for (label, value) in shapes {
        let (s, headers, body) = match value {
            None => send(&app, get(MODELS)).await,
            Some(v) => send(&app, get_x_key(MODELS, v)).await,
        };
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{label}");
        assert_eq!(body, base, "{label}: 401 本文が形で変わった");

        let mut secrets: Vec<&str> = configured.to_vec();
        if let Some(v) = value {
            secrets.push(v);
        }
        assert_no_reflection(label, &headers, &body, &secrets);
    }
}

#[tokio::test]
async fn unauthorized_envelope_is_anthropic_and_does_not_echo() {
    let app = app(Some("envelope-3054"));
    let (s, headers, body) = send(&app, get_x_key(MODELS, "wrong-3054")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);

    let v = json_of(&body);
    assert_eq!(v["type"], "error", "body = {body}");
    assert_eq!(v["error"]["type"], "authentication_error", "body = {body}");
    assert_eq!(v["error"]["message"], "invalid x-api-key", "body = {body}");
    assert_no_reflection("envelope", &headers, &body, &["envelope-3054", "wrong-3054"]);
}

// ---------------------------------------------------------------------------
// 保護ルート全件 / 公開ルート
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_protected_route_rejects_missing_credentials() {
    let app = app(Some("route-3054"));

    let routes: &[(&str, &str, &str)] = &[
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

    for (method, path, body) in routes {
        let (s, _, resp) = send(&app, protected_request(method, path, body)).await;
        assert_eq!(
            s,
            StatusCode::UNAUTHORIZED,
            "{method} {path} が資格情報なしで保護されていない: {resp}"
        );
    }
}

#[tokio::test]
async fn public_routes_are_not_gated_by_auth() {
    let app = app(Some("public-3054"));

    let (s, _, body) = send(&app, get("/health")).await;
    assert_eq!(s, StatusCode::OK, "/health body = {body}");

    let (s, _, body) = send(&app, get("/metrics")).await;
    assert_eq!(s, StatusCode::OK, "/metrics body = {body}");

    // readiness は状態依存 (200/503) だが、認証で 401 にはしない。
    let (s, _, _) = send(&app, get("/ready")).await;
    assert_ne!(s, StatusCode::UNAUTHORIZED, "/ready が認証で塞がれた");
}

// ---------------------------------------------------------------------------
// キー一覧の正規化 (設定経路)
// ---------------------------------------------------------------------------

#[test]
fn parse_and_resolve_api_keys_normalize_lists() {
    use denno_server::{parse_api_keys, resolve_api_keys};

    // 前後空白を落とし、空要素と重複を除く (順序は保つ)。
    assert_eq!(
        parse_api_keys("  a-3054 , , b-3054 ,a-3054,\t"),
        vec!["a-3054".to_string(), "b-3054".to_string()]
    );
    assert!(parse_api_keys("").is_empty());
    assert!(parse_api_keys(" , ,\t").is_empty());

    // 複数出所は初出順で連結し、重複を落とす。全空なら None (= 認証なし)。
    assert_eq!(
        resolve_api_keys(&[Some("old-3054"), Some("new-3054,old-3054")]).as_deref(),
        Some("old-3054,new-3054")
    );
    assert_eq!(resolve_api_keys(&[]), None);
    assert_eq!(resolve_api_keys(&[None, Some(""), Some(" ,\t,")]), None);
}
