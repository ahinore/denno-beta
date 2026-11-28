//! task 2739: OpenAI `/v1/models` / `/v1/models/:id` の契約を 1 ファイルで固定する。
//!
//! 1. 一覧の封筒は `{"object":"list","data":[...],"has_more":false}` ちょうどで、
//!    各要素は `id` / `object:"model"` / `owned_by` / `created` を持ち、
//!    `Content-Type: application/json`。同じプロセス内で並び順と本文は再現する。
//! 2. 単体取得は canonical / 既定別名 / URL エンコード済み id で一覧の
//!    `data[0]` と完全一致し、未知 id・`..` を含むパストラバーサル風の id は
//!    panic せず OpenAI 形式の 404 JSON を返す。
//! 3. `POST` / `PUT` / `DELETE` は両ルートで 405 の OpenAI 封筒
//!    (`code=method_not_allowed`) を返す。
//!
//! 環境変数 (`DENNO_MODEL_ALIASES` / `DENNO_MODEL_CREATED`) はプロセス全体に
//! 効くため触らない。既定の別名だけを使う (task 2479 と同じ方針)。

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

const CANONICAL: &str = "denno-test-2739";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir-2739";

/// 2020-01-01T00:00:00Z。これより小さい `created` は実時刻でない。
const EPOCH_2020: u64 = 1_577_836_800;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let mut info = EngineInfo::from_engine(&engine);
    info.model_dir = MODEL_DIR.to_string();
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: CANONICAL.to_string(),
        model_id: MODEL_ID.to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

// ---------------------------------------------------------------------------
// リクエスト / 応答
// ---------------------------------------------------------------------------

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    raw: Vec<u8>,
    body: Option<Value>,
}

impl Resp {
    fn ct(&self) -> String {
        self.hdr("content-type").unwrap_or_default()
    }

    fn hdr(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.raw).into_owned()
    }

    fn json(&self) -> &Value {
        self.body
            .as_ref()
            .unwrap_or_else(|| panic!("JSON ボディが無い: {:?}", self.text()))
    }
}

async fn send(app: &Router, method: &str, uri: &str, body: Option<Value>) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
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
    send(app, "GET", uri, None).await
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

fn error_keys() -> Vec<String> {
    let mut keys = vec![
        "code".to_string(),
        "message".to_string(),
        "param".to_string(),
        "type".to_string(),
    ];
    keys.sort_unstable();
    keys
}

// ---------------------------------------------------------------------------
// 1. 一覧の封筒・並び順・Content-Type
// ---------------------------------------------------------------------------

#[tokio::test]
async fn list_envelope_is_exact_and_json() {
    let resp = get(&app(), "/v1/models").await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());
    // lib.rs のヘッダ衛生: 2xx の JSON には charset=utf-8 を補う (既存契約)。
    assert_eq!(
        resp.ct(),
        "application/json; charset=utf-8",
        "一覧の Content-Type: {:?}",
        resp.ct()
    );

    let body = resp.json();
    assert_eq!(
        sorted_keys(body),
        vec![
            "data".to_string(),
            "has_more".to_string(),
            "object".to_string()
        ],
        "一覧のトップレベルキーが契約と違う: {body}"
    );
    assert_eq!(body["object"], "list", "body = {body}");
    assert_eq!(body["has_more"], false, "body = {body}");

    let data = body["data"].as_array().expect("data が配列でない");
    assert_eq!(data.len(), 1, "data = {data:?}");
}

#[tokio::test]
async fn list_entry_has_required_openai_fields() {
    let resp = get(&app(), "/v1/models").await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());
    let entry = &resp.json()["data"][0];

    // 必須 4 フィールドと型。
    assert_eq!(entry["id"], CANONICAL, "entry = {entry}");
    assert_eq!(entry["object"], "model", "entry = {entry}");
    assert_eq!(entry["owned_by"], "denno", "entry = {entry}");

    let created = entry["created"]
        .as_u64()
        .unwrap_or_else(|| panic!("created が u64 でない: {entry}"));
    assert!(created > EPOCH_2020, "created が実時刻でない: {created}");

    // 型取り違え (id が null 等) を許さない。
    assert!(
        entry["id"].as_str().map(|s| !s.is_empty()).unwrap_or(false),
        "id が空でない文字列でない: {entry}"
    );
    assert!(
        entry["owned_by"].is_string(),
        "owned_by が文字列でない: {entry}"
    );
}

#[tokio::test]
async fn list_ordering_and_body_are_deterministic() {
    let app = app();
    let first = get(&app, "/v1/models").await;
    assert_eq!(first.status, StatusCode::OK, "body = {}", first.text());
    let second = get(&app, "/v1/models").await;
    assert_eq!(second.status, StatusCode::OK, "body = {}", second.text());

    // 同一プロセス内では本文 (並び順・created 含む) がバイト単位で再現する。
    assert_eq!(
        first.raw,
        second.raw,
        "再取得で一覧の本文が変わった:\n1回目 = {}\n2回目 = {}",
        first.text(),
        second.text()
    );

    let ids: Vec<String> = first.json()["data"]
        .as_array()
        .expect("data が配列でない")
        .iter()
        .map(|e| e["id"].as_str().unwrap_or_default().to_string())
        .collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted, "data の id 順が決定的でない: {ids:?}");
    assert_eq!(ids, vec![CANONICAL.to_string()], "ids = {ids:?}");
}

// ---------------------------------------------------------------------------
// 2. 単体取得: canonical / 別名 / URL エンコード / 404
// ---------------------------------------------------------------------------

async fn list_entry(app: &Router) -> Value {
    let resp = get(app, "/v1/models").await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());
    resp.json()["data"][0].clone()
}

#[tokio::test]
async fn detail_matches_list_entry_for_every_alias() {
    let app = app();
    let entry = list_entry(&app).await;

    // model_id はスラッシュを含むので 1 セグメントに encode する。
    let encoded_id = MODEL_ID.replace('/', "%2F");
    // ハイフン・ピリオドを encode しても同じ別名に解決する。
    let encoded_tail = MODEL_TAIL.replace('.', "%2E").replace('-', "%2D");

    for id in [
        CANONICAL.to_string(),
        encoded_id.clone(),
        MODEL_TAIL.to_string(),
        encoded_tail,
        MODEL_DIR.to_string(),
    ] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(
            resp.status,
            StatusCode::OK,
            "id = {id}, body = {}",
            resp.text()
        );
        assert_eq!(
            resp.ct(),
            "application/json; charset=utf-8",
            "id = {id}: Content-Type = {:?}",
            resp.ct()
        );
        assert_eq!(resp.json()["id"], CANONICAL, "id = {id}: {}", resp.text());
        assert_eq!(resp.json()["object"], "model", "id = {id}");
        assert_eq!(
            *resp.json(),
            entry,
            "id = {id}: 単体と一覧 data[0] が不一致"
        );
    }
}

fn assert_clean_json_404(resp: &Resp, ctx: &str) {
    assert_eq!(
        resp.status,
        StatusCode::NOT_FOUND,
        "{ctx}: body = {}",
        resp.text()
    );
    assert_eq!(
        resp.ct(),
        "application/json",
        "{ctx}: Content-Type = {:?}",
        resp.ct()
    );
    let err = &resp.json()["error"];
    assert_eq!(sorted_keys(err), error_keys(), "{ctx}: error = {err}");
    assert_eq!(err["type"], "invalid_request_error", "{ctx}: error = {err}");
    // ハンドラ 404 (`code: null`) かルータ 404 (`unknown_route`) のどちらか。
    let code_ok = err["code"].is_null() || err["code"] == "unknown_route";
    assert!(code_ok, "{ctx}: 想定外の code: {err}");
    assert_eq!(err["param"], Value::Null, "{ctx}: error = {err}");

    // 内部パス・panic 文言を漏らさない。要求された id 自体の反響
    // (`model: ../../etc/passwd not found`) は仕様どおりなので許容する。
    let msg = err["message"].as_str().unwrap_or("");
    assert!(!msg.is_empty(), "{ctx}: message が空");
    assert!(!msg.contains('\n'), "{ctx}: message に改行: {msg}");
    for leak in [
        ".rs:",
        "src/",
        "target/",
        "panicked",
        "root:x:",
        "No such file",
    ] {
        assert!(!msg.contains(leak), "{ctx}: message に内部情報: {msg}");
    }
    // 封筒は OpenAI 形式の 2 種類のどちらかで、内部事情の文言は出さない。
    let prefix_ok = msg.starts_with("model: ") || msg.starts_with("Unknown route: ");
    assert!(prefix_ok, "{ctx}: message の形が想定外: {msg}");
}

#[tokio::test]
async fn unknown_and_traversal_ids_are_clean_404() {
    let app = app();
    let cases = [
        "ghost-2739",
        "denno-test", // 既知 canonical の別名ではない (接頭辞一致)
        "..",
        "%2E%2E",
        "../",
        "..%2F..%2Fetc%2Fpasswd",
        "%2E%2E%2Fsecret",
        "%2Fetc%2Fpasswd",
    ];
    for id in cases {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_clean_json_404(&resp, &format!("id = {id:?}"));
    }
}

#[tokio::test]
async fn traversal_with_extra_segments_is_clean_404() {
    let app = app();
    for uri in [
        "/v1/models/../v1/models",
        "/v1/models/..%2F..%2F..%2Fetc%2Fpasswd",
        "/v1/models/../../health",
    ] {
        let resp = get(&app, uri).await;
        assert_clean_json_404(&resp, uri);
    }
}

// ---------------------------------------------------------------------------
// 3. 非 GET メソッドは 405 (panic しない)
// ---------------------------------------------------------------------------

fn assert_405(resp: &Resp, method: &str, path: &str) {
    assert_eq!(
        resp.status,
        StatusCode::METHOD_NOT_ALLOWED,
        "{method} {path}: body = {}",
        resp.text()
    );
    assert_eq!(
        resp.ct(),
        "application/json",
        "{method} {path}: Content-Type = {:?}",
        resp.ct()
    );
    let err = &resp.json()["error"];
    assert_eq!(sorted_keys(err), error_keys(), "{method} {path}: {err}");
    assert_eq!(
        err["type"], "invalid_request_error",
        "{method} {path}: {err}"
    );
    assert_eq!(err["code"], "method_not_allowed", "{method} {path}: {err}");
    assert_eq!(err["param"], Value::Null, "{method} {path}: {err}");
    assert_eq!(
        err["message"],
        format!("Method {method} not allowed for {path}"),
        "{method} {path}: {err}"
    );
}

#[tokio::test]
async fn non_get_methods_are_405_on_list_and_detail() {
    let app = app();
    let paths = [
        "/v1/models".to_string(),
        format!("/v1/models/{CANONICAL}"),
        "/v1/models/ghost-2739".to_string(),
    ];
    for path in &paths {
        for method in ["POST", "PUT", "DELETE"] {
            let body = (method == "POST").then(|| json!({"model": CANONICAL}));
            let resp = send(&app, method, path, body).await;
            assert_405(&resp, method, path);
        }
    }
}

#[tokio::test]
async fn method_405_is_stable_under_repetition() {
    let app = app();
    // 同じ 405 を繰り返しても本文が変わらない (状態を持ち越さない)。
    let first = send(&app, "PUT", "/v1/models", Some(json!({}))).await;
    assert_405(&first, "PUT", "/v1/models");
    let second = send(&app, "PUT", "/v1/models", Some(json!({}))).await;
    assert_405(&second, "PUT", "/v1/models");
    assert_eq!(first.raw, second.raw, "405 本文が再現しない");
}
