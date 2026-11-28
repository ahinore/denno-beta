//! task 2504: 複数 API キー構成の回転 (ローテーション) 順序と
//! 401 非反射の境界テスト。
//!
//! `auth_edge_1529.rs` が単一キー / 複数キーの受理規則を固定しているのに対し、
//! ここでは **キーの回転運用** と **401 本文への非反射** に絞る:
//!
//! - 設定順に依存せず、どの位置のキーでも受理される (先頭・中間・末尾)。
//! - 重複エントリ・空エントリ・前後空白を含む設定でも受理集合は同じ。
//! - `resolve_api_keys` は複数出所を「初出順」で連結し、重複を落とす。
//!   回転時に旧キーと新キーを並べても、旧キーだけに戻すと新キーは通らない。
//! - 誤キーは Anthropic / OpenAI / Ollama の全プロトコルで 401。
//! - 401 本文とヘッダには、設定キー・送信キー・カナリア文字列のいずれも
//!   現れない。本文は推測の形 (欠落 / 短い / 長い / 接頭辞) に依存しない。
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
const CANARY: &str = "canary-2504-never-reflect";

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

fn get_x_key(uri: &str, key: &str) -> Request<Body> {
    get_with(uri, "x-api-key", key)
}

fn get_bearer(uri: &str, value: &str) -> Request<Body> {
    get_with(uri, "authorization", value)
}

fn post_json_x_key(uri: &str, key: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .header("x-api-key", key)
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// 3 プロトコルを横断する保護エンドポイント。
struct Endpoint {
    label: &'static str,
    method: &'static str,
    path: &'static str,
    body: &'static str,
}

const ENDPOINTS: &[Endpoint] = &[
    Endpoint {
        label: "anthropic GET /v1/models",
        method: "GET",
        path: MODELS,
        body: "",
    },
    Endpoint {
        label: "anthropic POST /v1/messages",
        method: "POST",
        path: "/v1/messages",
        body: "{}",
    },
    Endpoint {
        label: "openai POST /v1/chat/completions",
        method: "POST",
        path: "/v1/chat/completions",
        body: "{}",
    },
    Endpoint {
        label: "openai POST /v1/completions",
        method: "POST",
        path: "/v1/completions",
        body: "{}",
    },
    Endpoint {
        label: "ollama GET /api/tags",
        method: "GET",
        path: "/api/tags",
        body: "",
    },
    Endpoint {
        label: "ollama GET /api/version",
        method: "GET",
        path: "/api/version",
        body: "",
    },
    Endpoint {
        label: "ollama POST /api/chat",
        method: "POST",
        path: "/api/chat",
        body: "{}",
    },
    Endpoint {
        label: "ollama POST /api/generate",
        method: "POST",
        path: "/api/generate",
        body: "{}",
    },
];

/// 資格情報なし (`key = None`) または `x-api-key` 付きのリクエスト。
fn endpoint_request(ep: &Endpoint, key: Option<&str>) -> Request<Body> {
    let mut builder = Request::builder().method(ep.method).uri(ep.path);
    if ep.method == "POST" {
        builder = builder.header("content-type", "application/json");
    }
    if let Some(k) = key {
        builder = builder.header("x-api-key", k);
    }
    builder.body(Body::from(ep.body.to_string())).unwrap()
}

// ---------------------------------------------------------------------------
// 設定順に依存しない受理
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_configured_key_is_accepted_in_any_position() {
    let keys = [
        "key-first-2504",
        "key-mid-2504",
        "key-last-2504",
        CANARY,
        "key-fifth-2504",
    ];
    let cfg = keys.join(",");
    let app = app(Some(&cfg));

    // 位置 (先頭・中間・末尾・カナリア) に関係なく、全キーが両ヘッダで通る。
    for key in keys {
        let (s, _, body) = send(&app, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "x-api-key = {key} body = {body}");
        let (s, _, body) = send(&app, get_bearer(MODELS, &format!("Bearer {key}"))).await;
        assert_eq!(s, StatusCode::OK, "Bearer = {key} body = {body}");
    }
}

#[tokio::test]
async fn configuration_order_does_not_change_the_accepted_set() {
    let a = "order-a-2504";
    let b = "order-b-2504";
    let c = "order-c-2504";

    // 同じ集合を並べ替えた設定は、同じ受理集合を持つ。
    for cfg in [
        format!("{a},{b},{c}"),
        format!("{c},{b},{a}"),
        format!("{b},{c},{a}"),
    ] {
        let app = app(Some(&cfg));
        for key in [a, b, c] {
            let (s, _, body) = send(&app, get_x_key(MODELS, key)).await;
            assert_eq!(s, StatusCode::OK, "cfg = {cfg} key = {key} body = {body}");
        }
        for bad in ["order-d-2504", "order-a-250", "order-a-25040"] {
            let (s, _, _) = send(&app, get_x_key(MODELS, bad)).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "cfg = {cfg} bad = {bad}");
        }
    }
}

#[tokio::test]
async fn duplicates_and_case_variants_do_not_change_the_set() {
    // 重複・空エントリを含んでも受理集合は同じ。キーの大小は畳まない。
    let app = app(Some("dup-2504,,dup-2504, ,DUP-2504,dup-2504 ,"));

    let (s, _, _) = send(&app, get_x_key(MODELS, "dup-2504")).await;
    assert_eq!(s, StatusCode::OK);
    let (s, _, _) = send(&app, get_x_key(MODELS, "DUP-2504")).await;
    assert_eq!(s, StatusCode::OK, "大小違いは別キーとして設定済み");

    for bad in ["dup-250", "dup-25040", "Dup-2504", "dup-2505"] {
        let (s, _, _) = send(&app, get_x_key(MODELS, bad)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bad = {bad:?}");
    }
}

#[tokio::test]
async fn empty_and_whitespace_entries_are_ignored_not_promoted() {
    // 空エントリは「キー 0 本」を意味しない。実キーは生きている。
    let app = app(Some("  ,\t, live-2504 ,,  ,\t "));

    let (s, _, _) = send(&app, get_x_key(MODELS, "live-2504")).await;
    assert_eq!(s, StatusCode::OK);
    for bad in ["", " ", "\t", ",", "live-2504,live-2504"] {
        let (s, _, _) = send(&app, get_x_key(MODELS, bad)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bad = {bad:?}");
    }
}

#[tokio::test]
async fn whitespace_is_trimmed_on_both_sides_but_not_inside_a_key() {
    // 設定側と送信側の前後 OWS は落ちる。内部空白はキーの一部。
    let app = app(Some("  ws-a-2504 ,\tws-b-2504\t, ws-c-2504  "));

    for key in ["ws-a-2504", "ws-b-2504", "ws-c-2504"] {
        let (s, _, body) = send(&app, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "key = {key} body = {body}");
    }
    for sent in [" ws-a-2504", "ws-b-2504\t", "  ws-c-2504  "] {
        let (s, _, _) = send(&app, get_x_key(MODELS, sent)).await;
        assert_eq!(s, StatusCode::OK, "sent = {sent:?}");
    }
    for bad in ["ws-a 2504", "ws-a-2504 ,ws-b-2504", "ws-a-2504,ws-b-2504"] {
        let (s, _, _) = send(&app, get_x_key(MODELS, bad)).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "bad = {bad:?}");
    }
}

// ---------------------------------------------------------------------------
// 回転 (ローテーション) と resolve_api_keys の順序
// ---------------------------------------------------------------------------

#[test]
fn resolve_api_keys_merges_sources_in_first_seen_order_and_dedupes() {
    use denno_server::resolve_api_keys;

    // 旧キー → 新キーの順に足すと、初出順のまま 1 本にまとまる。
    let merged = resolve_api_keys(&[Some("old-2504"), Some("new-2504,old-2504")]);
    assert_eq!(merged.as_deref(), Some("old-2504,new-2504"));

    // 逆順 (新キーを先に足す) でも、同じ集合なら受理結果は変わらない。
    let merged = resolve_api_keys(&[Some("new-2504"), Some("old-2504")]);
    assert_eq!(merged.as_deref(), Some("new-2504,old-2504"));

    // 前後空白・空エントリは正規化され、重複は落ちる。
    let merged = resolve_api_keys(&[Some("  a-2504 , , b-2504 "), Some("b-2504\t,c-2504")]);
    assert_eq!(merged.as_deref(), Some("a-2504,b-2504,c-2504"));

    // 全出所が空なら None (= 認証なし)。空文字 1 本でも None。
    assert_eq!(resolve_api_keys(&[]), None);
    assert_eq!(resolve_api_keys(&[None, Some(""), Some(" ,\t,")]), None);
}

#[tokio::test]
async fn rotation_keeps_old_and_new_valid_until_old_is_removed() {
    // 回転中: 旧キーと新キーの両方が有効。
    let rotating = app(Some("old-rotate-2504,new-rotate-2504"));
    for key in ["old-rotate-2504", "new-rotate-2504"] {
        let (s, _, body) = send(&rotating, get_x_key(MODELS, key)).await;
        assert_eq!(s, StatusCode::OK, "回転中 key = {key} body = {body}");
    }

    // 回転完了: 新キーのみ。旧キーは 401 になる。
    let rotated = app(Some("new-rotate-2504"));
    let (s, _, _) = send(&rotated, get_x_key(MODELS, "new-rotate-2504")).await;
    assert_eq!(s, StatusCode::OK);
    let (s, _, body) = send(&rotated, get_x_key(MODELS, "old-rotate-2504")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "旧キーは失効 body = {body}");
    let (s, _, _) = send(&rotated, get_bearer(MODELS, "Bearer old-rotate-2504")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED, "旧キー Bearer も失効");
}

// ---------------------------------------------------------------------------
// 誤キーは全プロトコルで 401
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wrong_keys_are_rejected_across_protocols() {
    let app = app(Some("multi-a-2504,multi-b-2504"));
    let bad_keys = [
        "multi-c-2504",
        "multi-a-250",
        "multi-a-25040",
        "MULTI-A-2504",
    ];

    for ep in ENDPOINTS {
        for bad in bad_keys {
            let (s, _, body) = send(&app, endpoint_request(ep, Some(bad))).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} bad x-api-key = {bad:?} body = {body}",
                ep.label
            );
        }
    }

    // 資格情報なしも全プロトコルで 401。
    for ep in ENDPOINTS {
        let (s, _, body) = send(&app, endpoint_request(ep, None)).await;
        assert_eq!(
            s,
            StatusCode::UNAUTHORIZED,
            "{} 欠落 body = {body}",
            ep.label
        );
    }
}

// ---------------------------------------------------------------------------
// 401 の非反射
// ---------------------------------------------------------------------------

fn assert_no_reflection(label: &str, headers: &HeaderMap, body: &str, secrets: &[&str]) {
    for secret in secrets {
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
async fn unauthorized_body_never_reflects_configured_or_provided_keys() {
    let configured = ["cfg-alpha-2504", "cfg-beta-2504", CANARY, "cfg-delta-2504"];
    let app = app(Some(&configured.join(",")));

    // 推測キーは設定キーの接頭辞・延長・同長別値・カナリア風を含む
    // (設定済みのキーそのものは正規の資格情報なので推測に使わない)。
    let guesses = [
        "cfg-alpha-250",
        "cfg-alpha-25040",
        "cfg-alphi-2504",
        "guess-2504",
        "canary-2504-never-reflec",
        "canary-2504-never-reflect-x",
    ];

    for ep in ENDPOINTS {
        for guess in guesses {
            let (s, headers, body) = send(&app, endpoint_request(ep, Some(guess))).await;
            assert_eq!(
                s,
                StatusCode::UNAUTHORIZED,
                "{} guess = {guess:?}",
                ep.label
            );
            let mut secrets: Vec<&str> = configured.to_vec();
            secrets.push(guess);
            assert_no_reflection(ep.label, &headers, &body, &secrets);
        }
    }
}

#[tokio::test]
async fn unauthorized_envelopes_have_the_expected_shape_per_protocol() {
    let app = app(Some("shape-2504"));

    // Anthropic: error.type = authentication_error。
    let (s, _, body) = send(&app, get_x_key(MODELS, "nope-2504")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let v = json_of(&body);
    assert_eq!(v["type"], "error", "body = {body}");
    assert_eq!(v["error"]["type"], "authentication_error", "body = {body}");
    assert_eq!(v["error"]["message"], "invalid x-api-key", "body = {body}");

    // OpenAI: error.type = authentication_error, message は同じ汎用文。
    let (s, _, body) = send(
        &app,
        post_json_x_key("/v1/chat/completions", "nope-2504", "{}"),
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let v = json_of(&body);
    assert_eq!(v["error"]["type"], "authentication_error", "body = {body}");
    assert_eq!(v["error"]["message"], "invalid x-api-key", "body = {body}");

    // Ollama: {"error": "..."} の文字列。
    let (s, _, body) = send(&app, get_x_key("/api/tags", "nope-2504")).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let v = json_of(&body);
    assert_eq!(v["error"], "invalid x-api-key", "body = {body}");
}

#[tokio::test]
async fn unauthorized_body_is_stable_across_guess_shapes() {
    let app = app(Some("stable-a-2504,stable-b-2504"));

    let (s0, _, base) = send(&app, get(MODELS)).await;
    assert_eq!(s0, StatusCode::UNAUTHORIZED);

    // 欠落 / 空 / 短い / 長い / 接頭辞 / 別キー で本文が変わらない。
    let long = "z".repeat(4096);
    let variants: Vec<Option<&str>> = vec![
        None,
        Some(""),
        Some(" "),
        Some("s"),
        Some("stable-a-2504x"),
        Some("stable-a-250"),
        Some("stable-c-2504"),
        Some(long.as_str()),
    ];
    for variant in variants {
        let (s, _, body) = match variant {
            None => send(&app, get(MODELS)).await,
            Some(v) => send(&app, get_x_key(MODELS, v)).await,
        };
        assert_eq!(s, StatusCode::UNAUTHORIZED, "variant = {variant:?}");
        assert_eq!(body, base, "variant = {variant:?} で本文が変わった");
    }
}

#[tokio::test]
async fn non_utf8_guess_is_rejected_without_echo() {
    let app = app(Some("binary-2504"));

    // 非 UTF-8 の資格情報は候補にならず 401。panic せず、生バイトも反射しない。
    let mut req = Request::builder()
        .method("GET")
        .uri(MODELS)
        .body(Body::empty())
        .unwrap();
    req.headers_mut().insert(
        "x-api-key",
        HeaderValue::from_bytes(b"\xff\xfe\xfd").unwrap(),
    );
    let (s, headers, body) = send(&app, req).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(!body.contains("binary-2504"));
    assert_no_reflection("non-utf8", &headers, &body, &["binary-2504"]);
}
