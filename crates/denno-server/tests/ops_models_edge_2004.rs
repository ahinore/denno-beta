//! task 2004: denno-server の運用プローブとモデルカタログの経路横断テスト。
//!
//! `models_edge_1449.rs` (カタログの JSON スキーマ) と
//! `health_ready_edge_1544.rs` (ready の状態遷移) の間を埋める:
//!
//! 1. 運用プローブ `/health` / `/ready` の本文キー集合・content-type・
//!    セキュリティヘッダを GET / HEAD / POST で固定する。プローブは認証を
//!    要求しない (API キー設定時もトークン無しで 200)。
//! 2. `/healthz` / `/readyz` は **denno-view のルート** であり、denno-server
//!    には登録されていない。ここではルータの fallback 404 (`unknown_route`)
//!    になることを固定する。登録ルートの 405 とは封筒の `code` で区別できる。
//! 3. `/v1/models` / `/v1/models/:id` の別名解決を、URL エンコードの
//!    有無 (`%2F` / `%2f`) と、デコード後に一致しない ID (`%20` / `%E3%81%82`
//!    / `%zz` / `%00` / `.` / `..`) で固定する。`%zz` は不正なエスケープでは
//!    なく文字列 `%zz` として届く (axum の Path デコード仕様)。
//! 4. 空セグメント・複数セグメントはハンドラに届かずルータ fallback 404。
//!    これはハンドラ由来の「未知モデル 404」(`code=null`) と区別できる。
//! 5. 全応答に `nosniff` と `x-request-id`、制御プレーンなので
//!    `cache-control` は付けない。2xx の JSON だけ `charset=utf-8`。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";
const SECRET: &str = "secret-key";
const QUEUE: usize = 8;

/// `/ready` のトップレベルキー集合 (200 と 503 で同じ形)。
const READY_KEYS: &[&str] = &[
    "aborts",
    "context_length",
    "draining",
    "in_flight",
    "limits",
    "model",
    "model_loaded",
    "pending",
    "ready",
    "status",
    "worker_alive",
];

const ABORT_KEYS: &[&str] = &["completed", "disconnected", "error", "timeout"];
const LIMIT_KEYS: &[&str] = &["max_queue_depth", "request_timeout_secs"];

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// `ready = false` は起動途中 (`Scheduler::spawn_not_ready`)。`/ready` が
/// 503 `"loading"` を返す状態を、sleep を使わず決定的に作る。
fn app_with(api_key: Option<&str>, ready: bool) -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let mut info = EngineInfo::from_engine(&engine);
    info.model_dir = MODEL_DIR.to_string();
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), QUEUE)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), QUEUE)
    };
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: MODEL_ID.to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

fn app() -> Router {
    app_with(None, true)
}

// ---------------------------------------------------------------------------
// リクエスト / 応答
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    raw: Vec<u8>,
    /// JSON として読めたときだけ Some。HEAD の空ボディは None。
    body: Option<Value>,
}

impl Resp {
    fn ct(&self) -> String {
        self.hdr("content-type").unwrap_or_default()
    }

    fn hdr(&self, name: &str) -> Option<String> {
        hdr(&self.headers, name)
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.raw).into_owned()
    }
}

fn hdr(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let req = builder.body(Body::from(payload)).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let raw = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    let body = serde_json::from_slice(&raw).ok();
    Resp {
        status,
        headers,
        raw,
        body,
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], None).await
}

fn sorted_keys(v: &Value) -> Vec<String> {
    let mut keys: Vec<String> = v
        .as_object()
        .unwrap_or_else(|| panic!("オブジェクトでない: {v}"))
        .keys()
        .map(|k| k.to_string())
        .collect();
    keys.sort_unstable();
    keys
}

fn sorted_list(keys: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = keys.iter().map(|s| s.to_string()).collect();
    out.sort_unstable();
    out
}

fn json_body(resp: &Resp) -> &Value {
    resp.body
        .as_ref()
        .unwrap_or_else(|| panic!("JSON ボディが無い: {:?}", resp.text()))
}

/// 全応答に付くヘッダ衛生。制御プレーンなので `cache-control` は付けない。
fn assert_hygiene(resp: &Resp, what: &str) {
    assert_eq!(
        resp.hdr("x-content-type-options").as_deref(),
        Some("nosniff"),
        "{what}: x-content-type-options"
    );
    let rid = resp.hdr("x-request-id").unwrap_or_default();
    assert!(!rid.is_empty(), "{what}: x-request-id が無い");
    assert!(
        rid.bytes().all(|b| b.is_ascii_graphic()),
        "{what}: x-request-id が印字可能 ASCII でない: {rid:?}"
    );
    assert_eq!(
        resp.hdr("cache-control"),
        None,
        "{what}: cache-control が付いた"
    );
}

/// OpenAI 形式の 4 フィールド封筒。
fn assert_openai_error(
    resp: &Resp,
    status: StatusCode,
    code: Option<&str>,
    message: &str,
    what: &str,
) {
    assert_eq!(resp.status, status, "{what}: body = {}", resp.text());
    let err = &json_body(resp)["error"];
    let mut expected = vec![
        "code".to_string(),
        "message".to_string(),
        "param".to_string(),
        "type".to_string(),
    ];
    expected.sort_unstable();
    assert_eq!(sorted_keys(err), expected, "{what}: error = {err}");
    assert_eq!(
        err["type"], "invalid_request_error",
        "{what}: error = {err}"
    );
    match code {
        Some(c) => assert_eq!(err["code"], c, "{what}: error = {err}"),
        None => assert_eq!(err["code"], Value::Null, "{what}: error = {err}"),
    }
    assert_eq!(err["param"], Value::Null, "{what}: error = {err}");
    assert_eq!(err["message"], message, "{what}: error = {err}");
    // エラーは charset 無しの application/json。
    assert_eq!(resp.ct(), "application/json", "{what}: content-type");
    assert_hygiene(resp, what);
}

fn assert_405(resp: &Resp, method: &str, path: &str) {
    assert_openai_error(
        resp,
        StatusCode::METHOD_NOT_ALLOWED,
        Some("method_not_allowed"),
        &format!("Method {method} not allowed for {path}"),
        &format!("405 {method} {path}"),
    );
}

fn assert_router_404(resp: &Resp, method: &str, path: &str) {
    assert_openai_error(
        resp,
        StatusCode::NOT_FOUND,
        Some("unknown_route"),
        &format!("Unknown route: {method} {path}"),
        &format!("router 404 {method} {path}"),
    );
}

/// ハンドラ由来の未知モデル 404 (`code=null`、デコード後の ID が載る)。
fn assert_unknown_model(resp: &Resp, id: &str) {
    assert_openai_error(
        resp,
        StatusCode::NOT_FOUND,
        None,
        &format!("model: {id} not found"),
        &format!("unknown model {id:?}"),
    );
    let msg = json_body(resp)["error"]["message"].as_str().unwrap_or("");
    for leak in [".rs:", "panicked", "src/", "target/"] {
        assert!(!msg.contains(leak), "message に内部情報: {msg}");
    }
}

// ---------------------------------------------------------------------------
// 1. 運用プローブのスキーマとヘッダ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn health_and_ready_schema_and_headers() {
    let app = app();

    let resp = get(&app, "/health").await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());
    assert_eq!(resp.ct(), "application/json; charset=utf-8");
    assert_eq!(json_body(&resp), &json!({"status": "ok"}));
    assert_eq!(json_body(&resp).as_object().map(|m| m.len()), Some(1));
    assert_eq!(resp.hdr("retry-after"), None, "/health: retry-after");
    assert_hygiene(&resp, "/health");

    let resp = get(&app, "/ready").await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());
    assert_eq!(resp.ct(), "application/json; charset=utf-8");
    let body = json_body(&resp);
    assert_eq!(sorted_keys(body), sorted_list(READY_KEYS), "body = {body}");
    assert_eq!(body["status"], "ready", "body = {body}");
    assert_eq!(body["ready"], true, "body = {body}");
    assert_eq!(body["draining"], false, "body = {body}");
    assert_eq!(body["model_loaded"], true, "body = {body}");
    assert_eq!(body["worker_alive"], true, "body = {body}");
    assert_eq!(body["model"], CANONICAL, "body = {body}");
    assert!(
        body["context_length"].as_u64().unwrap_or(0) > 0,
        "body = {body}"
    );
    assert_eq!(body["pending"], 0, "body = {body}");
    assert_eq!(body["in_flight"], 0, "body = {body}");
    assert_eq!(
        sorted_keys(&body["aborts"]),
        sorted_list(ABORT_KEYS),
        "body = {body}"
    );
    for key in ABORT_KEYS {
        assert_eq!(body["aborts"][key], 0, "aborts.{key}: {body}");
    }
    assert_eq!(
        sorted_keys(&body["limits"]),
        sorted_list(LIMIT_KEYS),
        "body = {body}"
    );
    assert_eq!(body["limits"]["max_queue_depth"], QUEUE, "body = {body}");
    assert!(
        body["limits"]["request_timeout_secs"].is_u64(),
        "body = {body}"
    );
    assert_eq!(resp.hdr("retry-after"), None, "/ready: retry-after");
    assert_hygiene(&resp, "/ready");
}

#[tokio::test]
async fn ops_probes_do_not_require_api_key() {
    let app = app_with(Some(SECRET), true);
    for uri in ["/health", "/ready"] {
        for headers in [
            &[][..],
            &[("x-api-key", "wrong-key")][..],
            &[("authorization", "Bearer wrong-key")][..],
        ] {
            let resp = send(&app, "GET", uri, headers, None).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "uri = {uri}, headers = {headers:?}, body = {}",
                resp.text()
            );
        }
    }
}

#[tokio::test]
async fn ops_head_and_method_matrix() {
    let app = app();
    for uri in ["/health", "/ready"] {
        let get_resp = get(&app, uri).await;
        let head = send(&app, "HEAD", uri, &[], None).await;
        assert_eq!(head.status, get_resp.status, "HEAD {uri}: status");
        assert!(head.raw.is_empty(), "HEAD {uri} に本文: {}", head.text());
        assert_eq!(head.ct(), get_resp.ct(), "HEAD {uri}: content-type");
        assert_hygiene(&head, &format!("HEAD {uri}"));

        for method in ["POST", "PUT", "PATCH", "DELETE"] {
            let resp = send(&app, method, uri, &[], Some(json!({}))).await;
            assert_405(&resp, method, uri);
        }
        // プリフライトでない OPTIONS はルート未対応 → 405。
        let resp = send(&app, "OPTIONS", uri, &[], None).await;
        assert_405(&resp, "OPTIONS", uri);

        // `Access-Control-Request-Method` 付きは CORS 層が先に 204。
        let resp = send(
            &app,
            "OPTIONS",
            uri,
            &[
                ("origin", "http://localhost:3000"),
                ("access-control-request-method", "GET"),
            ],
            None,
        )
        .await;
        assert_eq!(resp.status, StatusCode::NO_CONTENT, "preflight {uri}");
        assert!(resp.raw.is_empty(), "preflight {uri} に本文");
        assert_eq!(resp.ct(), "", "preflight {uri}: content-type");
        assert_eq!(
            resp.hdr("x-content-type-options").as_deref(),
            Some("nosniff"),
            "preflight {uri}"
        );
        assert_eq!(
            resp.hdr("cache-control"),
            None,
            "preflight {uri}: cache-control"
        );
    }
}

#[tokio::test]
async fn ready_loading_is_503_with_same_schema() {
    let app = app_with(None, false);

    let resp = get(&app, "/ready").await;
    assert_eq!(
        resp.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "body = {}",
        resp.text()
    );
    // 失敗応答には charset を付けない (成功時だけ補う既存規則)。
    assert_eq!(resp.ct(), "application/json", "/ready 503: content-type");
    let body = json_body(&resp);
    assert_eq!(sorted_keys(body), sorted_list(READY_KEYS), "body = {body}");
    assert_eq!(body["status"], "loading", "body = {body}");
    assert_eq!(body["ready"], false, "body = {body}");
    assert_eq!(body["draining"], false, "body = {body}");
    assert_eq!(body["model_loaded"], false, "body = {body}");
    assert_eq!(body["worker_alive"], true, "body = {body}");
    assert_eq!(body["pending"], 0, "body = {body}");
    assert_eq!(body["in_flight"], 0, "body = {body}");
    assert_eq!(body["limits"]["max_queue_depth"], QUEUE, "body = {body}");
    assert_eq!(resp.hdr("retry-after"), None, "/ready 503: retry-after");
    assert_hygiene(&resp, "/ready 503");

    // HEAD は本文だけ落ちる (status / content-type は GET と同じ)。
    let head = send(&app, "HEAD", "/ready", &[], None).await;
    assert_eq!(head.status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(head.raw.is_empty(), "HEAD /ready に本文");
    assert_eq!(head.ct(), "application/json");
    assert_hygiene(&head, "HEAD /ready 503");

    // liveness は起動途中でも 200。
    let resp = get(&app, "/health").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(json_body(&resp), &json!({"status": "ok"}));

    // 経路とメソッドの判定は状態より前。503 状態でも POST は 405。
    let resp = send(&app, "POST", "/ready", &[], Some(json!({}))).await;
    assert_405(&resp, "POST", "/ready");
}

// ---------------------------------------------------------------------------
// 2. /healthz /readyz は denno-view のルート (denno-server では fallback 404)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn healthz_and_readyz_are_not_denno_server_routes() {
    let app = app();
    for path in ["/healthz", "/readyz"] {
        let resp = get(&app, path).await;
        assert_router_404(&resp, "GET", path);
    }

    // fallback はメソッド非依存なので、POST でも 405 ではなく 404。
    let resp = send(&app, "POST", "/healthz", &[], Some(json!({}))).await;
    assert_router_404(&resp, "POST", "/healthz");

    // fallback は HEAD でも本文を残す (登録ルートの HEAD と違う)。
    let resp = send(&app, "HEAD", "/readyz", &[], None).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.text());
    assert!(!resp.raw.is_empty(), "HEAD fallback 404 の本文が空");
    assert_router_404(&resp, "HEAD", "/readyz");

    // 認証を有効にしても fallback が先 (401 ではなく 404)。
    let app = app_with(Some(SECRET), true);
    let resp = get(&app, "/healthz").await;
    assert_router_404(&resp, "GET", "/healthz");
}

// ---------------------------------------------------------------------------
// 3. 別名解決と URL エンコード
// ---------------------------------------------------------------------------

#[tokio::test]
async fn model_aliases_resolve_with_and_without_percent_encoding() {
    let app = app();
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let list_body = json_body(&list);
    assert_eq!(
        sorted_keys(list_body),
        sorted_list(&["data", "has_more", "object"]),
        "body = {list_body}"
    );
    let entry = list_body["data"][0].clone();

    let aliases: Vec<&str> = entry["aliases"]
        .as_array()
        .expect("aliases が配列でない")
        .iter()
        .map(|v| v.as_str().expect("aliases の要素が文字列でない"))
        .collect();
    assert_eq!(
        aliases,
        [MODEL_ID, MODEL_TAIL, MODEL_DIR],
        "aliases = {aliases:?}"
    );
    assert!(!aliases.contains(&CANONICAL), "canonical が別名に混ざった");

    for id in [
        CANONICAL,
        "Qwen%2FQwen2.5-0.5B-Instruct",
        // 16 進の大文字小文字はどちらも同じ 1 バイトにデコードされる。
        "Qwen%2fQwen2.5-0.5B-Instruct",
        MODEL_TAIL,
        MODEL_DIR,
    ] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(
            resp.status,
            StatusCode::OK,
            "id = {id}, body = {}",
            resp.text()
        );
        assert_eq!(resp.ct(), "application/json; charset=utf-8", "id = {id}");
        assert_eq!(*json_body(&resp), entry, "id = {id}: 一覧 data[0] と不一致");
        assert_hygiene(&resp, &format!("by_id {id}"));
    }

    // クエリ文字列は ID の解決に影響しない。
    let resp = get(&app, &format!("/v1/models/{CANONICAL}?x=1")).await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());
    assert_eq!(*json_body(&resp), entry);

    // 生の `/` は 2 セグメントになり、`:id` ではなくルータ fallback。
    let path = format!("/v1/models/{MODEL_ID}");
    let resp = get(&app, &path).await;
    assert_router_404(&resp, "GET", &path);
}

#[tokio::test]
async fn unknown_encoded_ids_are_decoded_into_the_404_message() {
    let app = app();
    for (raw, decoded) in [
        ("%20", " "),
        // path の `+` は空白ではなく文字 `+` のまま。
        ("a+b", "a+b"),
        ("%E3%81%82", "あ"),
        // 不正なエスケープは 400 ではなく文字列 `%zz` として届く。
        ("%zz", "%zz"),
        (".", "."),
        ("..", ".."),
        // task 3004: NUL は本文では可視表現 `\u{0}` に置き換わる。
        ("denno-test%00", "denno-test\\u{0}"),
    ] {
        let resp = get(&app, &format!("/v1/models/{raw}")).await;
        assert_unknown_model(&resp, decoded);
    }
}

// ---------------------------------------------------------------------------
// 4. 空セグメント / 複数セグメントはルータ fallback
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_and_multi_segment_model_paths_are_router_fallback() {
    // 認証を有効にしても経路判定が先 (401 ではなく 404)。
    let app = app_with(Some(SECRET), true);
    for path in [
        "/v1/models/",
        "/v1/models//",
        "/v1/models/denno-test/extra",
        "/v1/models/ghost-2004/extra",
    ] {
        let resp = get(&app, path).await;
        assert_router_404(&resp, "GET", path);
    }

    // HEAD でも fallback は本文を返し、message に実メソッドが載る。
    let resp = send(&app, "HEAD", "/v1/models/denno-test/extra", &[], None).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.text());
    assert_router_404(&resp, "HEAD", "/v1/models/denno-test/extra");
}

// ---------------------------------------------------------------------------
// 5. /v1/models のメソッド境界
// ---------------------------------------------------------------------------

#[tokio::test]
async fn models_method_matrix_and_preflight() {
    let app = app();
    for path in ["/v1/models", &*format!("/v1/models/{CANONICAL}")] {
        let get_resp = get(&app, path).await;
        assert_eq!(get_resp.status, StatusCode::OK, "GET {path}");

        let head = send(&app, "HEAD", path, &[], None).await;
        assert_eq!(head.status, StatusCode::OK, "HEAD {path}");
        assert!(head.raw.is_empty(), "HEAD {path} に本文: {}", head.text());
        assert_eq!(head.ct(), "application/json; charset=utf-8", "HEAD {path}");
        assert_hygiene(&head, &format!("HEAD {path}"));

        for method in ["POST", "PUT", "PATCH", "DELETE"] {
            let resp = send(&app, method, path, &[], Some(json!({}))).await;
            assert_405(&resp, method, path);
        }
        let resp = send(&app, "OPTIONS", path, &[], None).await;
        assert_405(&resp, "OPTIONS", path);

        let resp = send(
            &app,
            "OPTIONS",
            path,
            &[
                ("origin", "http://localhost:3000"),
                ("access-control-request-method", "GET"),
            ],
            None,
        )
        .await;
        assert_eq!(resp.status, StatusCode::NO_CONTENT, "preflight {path}");
        assert!(resp.raw.is_empty(), "preflight {path} に本文");
    }

    // 登録済みルートの HEAD は本文だけ落ちる。未知モデルの 404 も同じで、
    // ヘッダ (content-type / 封筒) は GET と一致するが本文は読めない。
    let head = send(&app, "HEAD", "/v1/models/ghost-2004", &[], None).await;
    assert_eq!(head.status, StatusCode::NOT_FOUND);
    assert!(
        head.raw.is_empty(),
        "HEAD 未知モデルに本文: {}",
        head.text()
    );
    assert_eq!(head.ct(), "application/json");
    assert_hygiene(&head, "HEAD unknown model");
}
