//! task 2116: denno-server の横断セキュリティ監査 (認証 / ヘッダ注入 / エラー秘匿)。
//!
//! プロトコル横断 (Anthropic / OpenAI / Ollama / 管理 / 運用) で次を固定する:
//!
//! 1. 認証の一貫性
//!    - `api_key` 設定時、**全保護エンドポイント**が資格情報の欠落 / 空 / 空白のみ /
//!      誤スキーム / 誤キーで 401 を返す。
//!    - `x-api-key` と `Authorization: Bearer` のどちらでも通る (OR)。
//!    - `api_key` 未設定 (None) は従来どおり開放 (401 を返さない)。
//!    - 401 の本文メッセージは全経路で `invalid x-api-key` に揃う。外枠の JSON 形は
//!      各ハンドラのプロトコル流儀 (Anthropic / OpenAI / Ollama) を保つ。
//!    - `/health` / `/metrics` / `/ready` (運用) は認証不要で素通しする。
//! 2. ヘッダ注入
//!    - HTTP のフィールド値に CR / LF / NUL / C0 制御 / DEL は載せられない
//!      (`HeaderValue` が拒否する = トランスポート層で弾かれる)。
//!    - `x-request-id` は `sanitize_request_id*` が印字可能 ASCII 以外 (制御・空白・
//!      非 ASCII / obs-text) を捨て、長さを `MAX_REQUEST_ID_LEN` で切る。応答ヘッダは
//!      無害化後の値だけを返し、生の obs-text を反映しない。
//! 3. エラー秘匿 (反映禁止)
//!    - 4xx/5xx の本文・応答ヘッダに、設定キー / 送信トークン / 送信 JSON の値
//!      (serde の型エラーが引用する値) を反映しない。
//!    - 唯一の意図的な反映は **model 識別子** (OpenAI / Ollama の仕様契約。
//!      複数の既存テストが固定している)。これは秘密ではなく呼び出し元自身の値で、
//!      認証情報とは別物。テストでその境界を明示する。
//!
//! `src/` は変更しない。実時間・スレッド競合・環境変数に依存しないので決定的。
//! タイミング攻撃の実測はしない (`constant_time_eq` の性質だけを検証する)。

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

/// このテストが設定する API キー (応答に決して現れてはならない)。
const KEY: &str = "secret-2116-crossproto";

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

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

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

/// 応答ヘッダの全値に `secrets` が現れないことを確かめる。
fn assert_headers_hide(headers: &HeaderMap, secrets: &[&str], label: &str) {
    for (name, value) in headers.iter() {
        let v = String::from_utf8_lossy(value.as_bytes());
        for s in secrets {
            assert!(
                !v.contains(s),
                "{label}: 応答ヘッダ {name} が秘匿値を反映した: {v:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// リクエスト組み立て
// ---------------------------------------------------------------------------

fn req(method: &str, uri: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn req_body(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// 資格情報ヘッダを 1 本だけ付けたリクエスト。
fn req_auth(method: &str, uri: &str, name: &'static str, value: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header(name, value)
        .body(Body::empty())
        .unwrap()
}

fn req_body_auth(uri: &str, body: &str, name: &'static str, value: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .header(name, value)
        .body(Body::from(body.to_string()))
        .unwrap()
}

// ---------------------------------------------------------------------------
// エンドポイント表
// ---------------------------------------------------------------------------

/// 保護された GET エンドポイント (正しい鍵で 200 になるもの)。
const PROTECTED_GET: &[&str] = &[
    "/v1/models",            // OpenAI 一覧 (Anthropic 封筒の 401)
    "/v1/models/denno-test", // OpenAI 個別
    "/v1/cache/stats",       // 管理 (Anthropic 封筒)
    "/api/tags",             // Ollama
    "/api/version",          // Ollama
    "/api/ps",               // Ollama
];

/// 保護された POST エンドポイント。空ボディでも認証が先に走るので 401 判定に使える。
const PROTECTED_POST: &[&str] = &[
    "/v1/messages",              // Anthropic
    "/v1/messages/count_tokens", // Anthropic
    "/v1/chat/completions",      // OpenAI
    "/v1/completions",           // OpenAI
    "/api/chat",                 // Ollama
    "/api/generate",             // Ollama
    "/api/show",                 // Ollama
];

/// 保護された DELETE エンドポイント。
const PROTECTED_DELETE: &[&str] = &["/v1/cache"];

// ---------------------------------------------------------------------------
// 1. 認証の一貫性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_protected_get_enforces_auth() {
    let app = app(Some(KEY));

    for uri in PROTECTED_GET {
        // 資格情報なしは 401。
        let (s, _, body) = send(&app, req("GET", uri)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}: 鍵なしが通った: {body}");

        // 正しい x-api-key / Bearer は 200。
        let (s, _, body) = send(&app, req_auth("GET", uri, "x-api-key", KEY)).await;
        assert_eq!(s, StatusCode::OK, "{uri}: x-api-key で通らない: {body}");
        let bearer = format!("Bearer {KEY}");
        let (s, _, body) = send(&app, req_auth("GET", uri, "authorization", &bearer)).await;
        assert_eq!(s, StatusCode::OK, "{uri}: Bearer で通らない: {body}");
    }
}

#[tokio::test]
async fn every_protected_post_enforces_auth() {
    let app = app(Some(KEY));

    for uri in PROTECTED_POST {
        let (s, _, body) = send(&app, req_body(uri, "{}")).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{uri}: 鍵なしが通った: {body}");

        // 正しい鍵なら認証は通過する (ボディが空なので 400 系でよい。401 は不可)。
        let (s, _, body) = send(&app, req_body_auth(uri, "{}", "x-api-key", KEY)).await;
        assert_ne!(
            s,
            StatusCode::UNAUTHORIZED,
            "{uri}: x-api-key が弾かれた: {body}"
        );
        let bearer = format!("Bearer {KEY}");
        let (s, _, body) = send(&app, req_body_auth(uri, "{}", "authorization", &bearer)).await;
        assert_ne!(
            s,
            StatusCode::UNAUTHORIZED,
            "{uri}: Bearer が弾かれた: {body}"
        );
    }
}

#[tokio::test]
async fn protected_delete_enforces_auth() {
    let app = app(Some(KEY));

    for uri in PROTECTED_DELETE {
        let (s, _, body) = send(&app, req("DELETE", uri)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "DELETE {uri}: 鍵なし: {body}");

        let (s, _, body) = send(&app, req_auth("DELETE", uri, "x-api-key", KEY)).await;
        assert_eq!(s, StatusCode::OK, "DELETE {uri}: x-api-key: {body}");
    }
}

#[tokio::test]
async fn credential_variants_are_rejected_on_every_protocol() {
    // 各プロトコルの代表経路 (GET/POST 混在) で同じ拒否規則が効くこと。
    let cases: &[(&str, &str, &str)] = &[
        ("GET", "/v1/models", "x-api-key"),
        ("GET", "/v1/models/denno-test", "x-api-key"),
        ("GET", "/v1/cache/stats", "x-api-key"),
        ("GET", "/api/tags", "x-api-key"),
        ("POST", "/v1/messages", "x-api-key"),
        ("POST", "/v1/chat/completions", "x-api-key"),
        ("POST", "/api/chat", "x-api-key"),
    ];
    let app = app(Some(KEY));

    for (method, uri, header) in cases {
        // 空 / 空白のみ / 誤キー。
        for bad in [
            "",
            "   ",
            "\t",
            "wrong-2116",
            "secret-2116",
            "secret-2116-crossprot",
        ] {
            let r = req_auth(method, uri, header, bad);
            let (s, _, body) = send(&app, r).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{method} {uri}: 値 {bad:?}: {body}"
            );
        }

        // 誤スキーム (Bearer 以外は資格情報にならない)。
        for bad in [
            format!("Basic {KEY}"),
            format!("Token {KEY}"),
            format!("ApiKey {KEY}"),
            KEY.to_string(), // スキームなし
        ] {
            let r = req_auth(method, uri, "authorization", &bad);
            let (s, _, body) = send(&app, r).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{method} {uri}: {bad:?}: {body}"
            );
        }
    }
}

#[tokio::test]
async fn no_key_configured_leaves_everything_open() {
    // `api_key = None` は従来どおり開放 (401 を返さない)。
    let app = app(None);

    for uri in PROTECTED_GET {
        let (s, _, body) = send(&app, req("GET", uri)).await;
        assert_eq!(s, StatusCode::OK, "{uri}: 鍵なし設定で 200 でない: {body}");
    }
    for uri in PROTECTED_POST {
        let (s, _, body) = send(&app, req_body(uri, "{}")).await;
        assert_ne!(
            s,
            StatusCode::UNAUTHORIZED,
            "{uri}: 鍵なし設定で 401: {body}"
        );
    }
    let (s, _, body) = send(&app, req("DELETE", "/v1/cache")).await;
    assert_eq!(s, StatusCode::OK, "DELETE /v1/cache: 鍵なし設定: {body}");
}

#[tokio::test]
async fn unauthorized_bodies_share_the_same_message_across_protocols() {
    let app = app(Some(KEY));

    // Anthropic 封筒 (`/v1/messages`, `/v1/models`, 管理) と
    // OpenAI 封筒 (`/v1/models/:id`, chat/completions) と Ollama 封筒 (`/api/*`) の
    // どれも、メッセージ文字列は `invalid x-api-key` で揃う。
    let endpoints: &[(&str, &str, &str)] = &[
        ("GET", "/v1/models", "anthropic"),
        ("POST", "/v1/messages", "anthropic"),
        ("GET", "/v1/cache/stats", "anthropic"),
        ("GET", "/v1/models/denno-test", "openai"),
        ("POST", "/v1/chat/completions", "openai"),
        ("GET", "/api/tags", "ollama"),
        ("POST", "/api/chat", "ollama"),
    ];

    for (method, uri, proto) in endpoints {
        let r = if *method == "POST" {
            req_body(uri, "{}")
        } else {
            req(method, uri)
        };
        let (s, _, body) = send(&app, r).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{method} {uri}: {body}");
        let v = json_of(&body);
        match *proto {
            "anthropic" => {
                assert_eq!(v["type"], "error", "{uri}: 外枠: {v}");
                assert_eq!(
                    v["error"]["type"], "authentication_error",
                    "{uri}: error.type: {v}"
                );
                assert_eq!(
                    v["error"]["message"], "invalid x-api-key",
                    "{uri}: error.message: {v}"
                );
            }
            "openai" => {
                assert_eq!(
                    v["error"]["message"], "invalid x-api-key",
                    "{uri}: error.message: {v}"
                );
                assert_eq!(
                    v["error"]["type"], "authentication_error",
                    "{uri}: error.type: {v}"
                );
                assert!(v["error"]["param"].is_null(), "{uri}: param: {v}");
                assert!(v["error"]["code"].is_null(), "{uri}: code: {v}");
            }
            "ollama" => {
                assert_eq!(v["error"], "invalid x-api-key", "{uri}: error: {v}");
            }
            _ => unreachable!(),
        }
    }
}

#[tokio::test]
async fn ops_endpoints_stay_open_and_never_leak_the_key() {
    // 運用 (/health /metrics /ready) は認証不要。鍵を設定しても 401 にしない。
    let app = app(Some(KEY));

    for uri in ["/health", "/metrics"] {
        let (s, headers, body) = send(&app, req("GET", uri)).await;
        assert_eq!(
            s,
            StatusCode::OK,
            "{uri}: 運用エンドポイントが 200 でない: {body}"
        );
        assert!(!body.contains(KEY), "{uri}: 本文に鍵が漏れた: {body}");
        assert_headers_hide(&headers, &[KEY], uri);
    }

    // /ready は 200 か 503 (未準備)。401 にはならない。
    let (s, headers, body) = send(&app, req("GET", "/ready")).await;
    assert!(
        s == StatusCode::OK || s == StatusCode::SERVICE_UNAVAILABLE,
        "/ready: 想定外のステータス {s}: {body}"
    );
    assert!(!body.contains(KEY), "/ready: 本文に鍵が漏れた: {body}");
    assert_headers_hide(&headers, &[KEY], "/ready");
}

// ---------------------------------------------------------------------------
// 2. ヘッダ注入 (CRLF / 制御文字)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn header_values_reject_crlf_and_control_bytes() {
    // HTTP のフィールド値に CR / LF / NUL / C0 制御 / DEL は載せられない。
    // (`HeaderValue` の構築自体が失敗する = トランスポート層で弾かれる。)
    let bad: &[&[u8]] = &[
        b"a\rb", b"a\nb", b"a\r\nb", b"a\x00b", b"a\x01b", b"a\x1fb", b"a\x7fb",
    ];
    for value in bad {
        assert!(
            HeaderValue::from_bytes(value).is_err(),
            "制御文字を含むヘッダ値が受理された: {value:?}"
        );
    }
    // 参考: タブと obs-text (0x80-0xFF) は値として合法 (だから無害化が要る)。
    assert!(HeaderValue::from_bytes(b"a\tb").is_ok());
    assert!(HeaderValue::from_bytes(b"a\xffb").is_ok());
}

#[tokio::test]
async fn request_id_is_sanitized_against_injection() {
    // 生の obs-text を含む x-request-id を送っても、応答は無害化後の値だけを返す。
    let app = app(None);
    let mut r = req("GET", "/v1/models");
    r.headers_mut().insert(
        "x-request-id",
        HeaderValue::from_bytes(b"abc\xff\xfedge").unwrap(),
    );
    let (s, headers, _) = send(&app, r).await;
    assert_eq!(s, StatusCode::OK);
    let rid = hdr(&headers, "x-request-id").expect("x-request-id が無い");
    assert_eq!(rid, "abcdge", "obs-text が除去されていない: {rid:?}");
    assert!(
        rid.bytes().all(|b| (0x21..=0x7e).contains(&b)),
        "応答 x-request-id に印字可能 ASCII 以外が残った: {rid:?}"
    );
    assert!(headers.get("x-injected").is_none(), "ヘッダ注入が成立した");

    // 制御文字は `HeaderValue` に入らない (前テスト)。空白入りは無害化で落ちる。
    let mut r = req("GET", "/v1/models");
    r.headers_mut()
        .insert("x-request-id", HeaderValue::from_static("a b\tc"));
    let (_, headers, _) = send(&app, r).await;
    assert_eq!(hdr(&headers, "x-request-id").as_deref(), Some("abc"));

    // 全て無効なら新しい ID を振る (空文字を返さない)。
    let mut r = req("GET", "/v1/models");
    r.headers_mut().insert(
        "x-request-id",
        HeaderValue::from_bytes(b"\xff\xfe").unwrap(),
    );
    let (_, headers, _) = send(&app, r).await;
    let rid = hdr(&headers, "x-request-id").expect("x-request-id が無い");
    assert!(rid.starts_with("req-"), "生成 ID の形でない: {rid:?}");
}

#[test]
fn sanitize_request_id_strips_controls_and_caps_length() {
    use denno_server::{sanitize_request_id, sanitize_request_id_bytes, MAX_REQUEST_ID_LEN};

    assert_eq!(sanitize_request_id("abc-123"), Some("abc-123".to_string()));
    // 空白・タブ・CR/LF は捨てる。
    assert_eq!(sanitize_request_id("a b\tc\r\nd"), Some("abcd".to_string()));
    // 引用符とバックスラッシュは落とす。
    assert_eq!(sanitize_request_id("a\"b\\c"), Some("abc".to_string()));
    // 非 ASCII は捨てる。残る ASCII が無ければ None。
    assert_eq!(sanitize_request_id("鍵2116"), Some("2116".to_string()));
    assert_eq!(sanitize_request_id("鍵"), None);
    assert_eq!(sanitize_request_id("a鍵b"), Some("ab".to_string()));
    assert_eq!(sanitize_request_id(""), None);
    assert_eq!(sanitize_request_id("\u{0000}\u{001f}\u{007f}"), None);

    // byte 版は obs-text を捨てる。
    assert_eq!(
        sanitize_request_id_bytes(b"x\x80\xffy"),
        Some("xy".to_string())
    );

    // 長さ上限で切る。
    let long = "a".repeat(MAX_REQUEST_ID_LEN + 32);
    let out = sanitize_request_id(&long).unwrap();
    assert_eq!(out.len(), MAX_REQUEST_ID_LEN);
}

// ---------------------------------------------------------------------------
// 3. 定数時間比較の性質 (タイミングは測らない)
// ---------------------------------------------------------------------------

#[test]
fn constant_time_eq_has_correct_equality_semantics() {
    use denno_server::constant_time_eq;

    assert!(constant_time_eq(b"", b""));
    assert!(constant_time_eq(b"abc", b"abc"));
    assert!(!constant_time_eq(b"abc", b"abd"));
    assert!(!constant_time_eq(b"abc", b"ab"));
    assert!(!constant_time_eq(b"ab", b"abc"));
    assert!(!constant_time_eq(b"", b"a"));
    assert!(!constant_time_eq(b"a", b""));
    // 接頭辞・延長・同長別値は一致しない。
    assert!(!constant_time_eq(b"secret", b"secret-longer"));
    assert!(!constant_time_eq(b"secret-longer", b"secret"));
    assert!(!constant_time_eq(b"secret-2116", b"secret-2117"));
    // 非 ASCII のバイト列もバイト比較 (正規化しない)。
    assert!(constant_time_eq("鍵".as_bytes(), "鍵".as_bytes()));
    assert!(!constant_time_eq("鍵".as_bytes(), "かぎ".as_bytes()));
}

// ---------------------------------------------------------------------------
// 4. エラー秘匿 (反映禁止)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unauthorized_responses_never_echo_submitted_or_configured_secrets() {
    let app = app(Some(KEY));
    let guess = "sk-guess-2116-should-not-leak";

    let cases: &[(&str, &str, &str, &str)] = &[
        ("GET", "/v1/models", "x-api-key", guess),
        ("GET", "/v1/models/denno-test", "x-api-key", guess),
        ("GET", "/v1/cache/stats", "x-api-key", guess),
        ("GET", "/api/tags", "x-api-key", guess),
        ("GET", "/api/version", "x-api-key", guess),
        ("POST", "/v1/messages", "x-api-key", guess),
        ("POST", "/v1/chat/completions", "x-api-key", guess),
        ("POST", "/api/chat", "x-api-key", guess),
        ("POST", "/api/show", "x-api-key", guess),
    ];

    for (method, uri, header, bad) in cases {
        let r = if *method == "POST" {
            req_body_auth(uri, "{}", header, bad)
        } else {
            req_auth(method, uri, header, bad)
        };
        let (s, headers, body) = send(&app, r).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{method} {uri}: {body}");
        assert!(
            !body.contains(KEY),
            "{method} {uri}: 本文に設定キーが漏れた: {body}"
        );
        assert!(
            !body.contains(guess),
            "{method} {uri}: 本文に送信トークンが漏れた: {body}"
        );
        assert_headers_hide(&headers, &[KEY, guess], &format!("{method} {uri}"));
    }

    // Bearer 側で送ったトークンも同様に漏れない。
    let bearer = format!("Bearer {guess}");
    let (s, headers, body) = send(
        &app,
        req_auth("GET", "/v1/models", "authorization", &bearer),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(
        !body.contains(guess),
        "Bearer トークンが本文に漏れた: {body}"
    );
    assert_headers_hide(&headers, &[KEY, guess], "Bearer 401");
}

#[tokio::test]
async fn json_parse_errors_redact_quoted_values_across_protocols() {
    // serde の型エラーは受け取った値を引用する。資格情報がボディに紛れても
    // 4xx 本文に反映しない (`json_body_error_message` の引用値伏せ)。
    let secret = "sk-leak-2116-in-json";
    let app = app(None); // 認証より先にパースエラーを踏ませるため開放で使う。

    // 各プロトコルで `messages` を文字列にして型エラーを起こす。
    let cases: &[&str] = &["/v1/messages", "/v1/chat/completions", "/api/chat"];
    for uri in cases {
        let body = json!({
            "model": "denno-test",
            "max_tokens": 5,
            "messages": secret,
        })
        .to_string();
        let (s, headers, resp) = send(&app, req_body(uri, &body)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{uri}: {resp}");
        assert!(
            !resp.contains(secret),
            "{uri}: 型エラー本文が送信値を反映した: {resp}"
        );
        assert!(
            resp.contains("<redacted>"),
            "{uri}: 引用値が伏せられていない: {resp}"
        );
        assert_headers_hide(&headers, &[secret], uri);
    }
}

#[tokio::test]
async fn model_identifier_is_the_only_reflected_client_value() {
    // OpenAI / Ollama は未知名の model を 404/400 本文に反映する (仕様契約。
    // 複数の既存テストが固定)。これは秘密ではなく呼び出し元自身の識別子で、
    // 認証情報とは別物。境界を明示するため、反映されるのは model だけで、
    // 設定キーや他の送信秘密は現れないことを確かめる。
    let app = app(Some(KEY));
    let unknown = "no-such-model-2116";

    // OpenAI: POST /v1/chat/completions
    let body = json!({
        "model": unknown,
        "messages": [{"role": "user", "content": "hi"}],
    })
    .to_string();
    let (s, headers, resp) = send(
        &app,
        req_body_auth("/v1/chat/completions", &body, "x-api-key", KEY),
    )
    .await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{resp}");
    assert!(
        resp.contains(unknown),
        "model 識別子が反映されていない (契約変更): {resp}"
    );
    assert!(!resp.contains(KEY), "設定キーが漏れた: {resp}");
    assert_headers_hide(&headers, &[KEY], "openai model 404");

    // Ollama: POST /api/chat
    let body = json!({
        "model": unknown,
        "messages": [{"role": "user", "content": "hi"}],
    })
    .to_string();
    let (s, _, resp) = send(&app, req_body_auth("/api/chat", &body, "x-api-key", KEY)).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{resp}");
    assert!(
        resp.contains(unknown),
        "model 識別子が反映されていない: {resp}"
    );
    assert!(!resp.contains(KEY), "設定キーが漏れた: {resp}");
}
