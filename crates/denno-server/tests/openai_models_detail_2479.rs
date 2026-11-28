//! task 2479: `/v1/models` と `/v1/models/{id}` の OpenAI 互換スキーマと
//! メソッド境界を **ワイヤ上の値** で固定する。
//!
//! 1. 一覧の `object` は `"list"`、各要素の `object` は `"model"`、
//!    `owned_by` は `"denno"`、`created` は実時刻の epoch 秒で、
//!    同一プロセス内では再取得しても変わらない。
//! 2. 別名 (canonical / model_id / 最終セグメント / model_dir) で単体取得
//!    でき、本文は一覧の `data[0]` と完全一致する。大文字小文字・前後空白は
//!    別名として扱わない。
//! 3. 未知 id の 404 は 4 フィールド封筒 (`code`/`param` は null)。
//!    スラッシュを encode しない 2 セグメント経路はルータ由来の
//!    `unknown_route` 404 になり、ハンドラ 404 と区別できる。
//! 4. HEAD は GET と同じ status / content-type で本文だけ空。POST / DELETE は
//!    経路に関係なく 405 封筒 (`code=method_not_allowed`)。
//!
//! 環境変数 (`DENNO_MODEL_ALIASES` / `DENNO_MODEL_CREATED`) はプロセス全体に
//! 効くため触らない。既定の別名だけを使う。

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

/// 2020-01-01T00:00:00Z。これより小さい `created` は実時刻でない。
const EPOCH_2020: u64 = 1_577_836_800;

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

fn app_with_key(api_key: Option<&str>) -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, CANONICAL, None);
    let mut info = EngineInfo::from_engine(&engine);
    info.model_dir = MODEL_DIR.to_string();
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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
    app_with_key(None)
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
// 1. object / owned_by / created
// ---------------------------------------------------------------------------

#[tokio::test]
async fn list_object_is_list_and_entry_object_is_model() {
    let resp = get(&app(), "/v1/models").await;
    assert_eq!(resp.status, StatusCode::OK, "body = {}", resp.text());

    let body = resp.json();
    assert_eq!(body["object"], "list", "body = {body}");

    let data = body["data"].as_array().expect("data が配列でない");
    assert_eq!(data.len(), 1, "data = {data:?}");
    assert_eq!(data[0]["object"], "model", "data[0] = {}", data[0]);
    assert_eq!(data[0]["type"], "model", "data[0] = {}", data[0]);
}

#[tokio::test]
async fn owned_by_is_denno_on_list_and_detail() {
    let app = app();
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let entry = &list.json()["data"][0];
    assert_eq!(entry["owned_by"], "denno", "entry = {entry}");

    let one = get(&app, &format!("/v1/models/{CANONICAL}")).await;
    assert_eq!(one.status, StatusCode::OK, "body = {}", one.text());
    assert_eq!(one.json()["owned_by"], "denno", "body = {}", one.text());
    assert_eq!(one.json()["owned_by"], entry["owned_by"]);
}

#[tokio::test]
async fn created_is_epoch_seconds_and_stable_across_requests() {
    let app = app();
    let first = get(&app, "/v1/models").await;
    assert_eq!(first.status, StatusCode::OK, "body = {}", first.text());
    let created = first.json()["data"][0]["created"]
        .as_u64()
        .unwrap_or_else(|| panic!("created が u64 でない: {}", first.text()));
    assert!(created > EPOCH_2020, "created が実時刻でない: {created}");

    // 一覧の再取得と単体取得で同じ値 (プロセス内で 1 回だけ解決される)。
    let second = get(&app, "/v1/models").await;
    assert_eq!(second.status, StatusCode::OK, "body = {}", second.text());
    assert_eq!(
        second.json()["data"][0]["created"],
        json!(created),
        "再取得で created が変わった"
    );

    let one = get(&app, &format!("/v1/models/{CANONICAL}")).await;
    assert_eq!(one.status, StatusCode::OK, "body = {}", one.text());
    assert_eq!(
        one.json()["created"],
        json!(created),
        "単体と一覧で created が違う"
    );
}

// ---------------------------------------------------------------------------
// 2. 別名解決
// ---------------------------------------------------------------------------

#[tokio::test]
async fn every_default_alias_resolves_to_the_same_model_object() {
    let app = app();
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let entry = list.json()["data"][0].clone();

    // model_id はスラッシュを含むので 1 セグメントに encode する。
    let encoded_id = MODEL_ID.replace('/', "%2F");
    for id in [CANONICAL, encoded_id.as_str(), MODEL_TAIL, MODEL_DIR] {
        let one = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(
            one.status,
            StatusCode::OK,
            "id = {id}, body = {}",
            one.text()
        );
        assert_eq!(
            one.json()["id"],
            CANONICAL,
            "id = {id}: body = {}",
            one.text()
        );
        assert_eq!(one.json()["object"], "model", "id = {id}");
        assert_eq!(*one.json(), entry, "id = {id}: 単体と一覧 data[0] が不一致");
    }
}

#[tokio::test]
async fn alias_lookup_is_case_sensitive_and_trims_surrounding_space() {
    let app = app();
    // 大文字小文字はバイト一致 (task 2461 の規則を維持)。
    for id in ["DENNO-TEST", "Denno-Test"] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(
            resp.status,
            StatusCode::NOT_FOUND,
            "id = {id:?}, body = {}",
            resp.text()
        );
        assert_eq!(resp.json()["error"]["type"], "invalid_request_error");
    }
    // task 3004: 前後の空白は照合前に落とす (`%20` は空白に復号される)。
    for id in ["%20denno-test", "denno-test%20"] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(
            resp.status,
            StatusCode::OK,
            "id = {id:?}, body = {}",
            resp.text()
        );
        assert_eq!(resp.json()["id"], CANONICAL, "id = {id:?}");
    }
}

#[tokio::test]
async fn unencoded_slash_in_model_id_is_a_router_404_not_a_model_404() {
    let app = app();
    let resp = get(&app, &format!("/v1/models/{MODEL_ID}")).await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.text());
    let err = &resp.json()["error"];
    assert_eq!(err["code"], "unknown_route", "error = {err}");
    assert_eq!(
        err["message"],
        format!("Unknown route: GET /v1/models/{MODEL_ID}"),
        "error = {err}"
    );
}

// ---------------------------------------------------------------------------
// 3. 404 封筒
// ---------------------------------------------------------------------------

fn assert_model_404(resp: &Resp, id: &str) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.text());
    let err = &resp.json()["error"];
    assert_eq!(sorted_keys(err), error_keys(), "error = {err}");
    assert_eq!(err["type"], "invalid_request_error", "error = {err}");
    assert_eq!(err["code"], Value::Null, "error = {err}");
    assert_eq!(err["param"], Value::Null, "error = {err}");
    assert_eq!(
        err["message"],
        format!("model: {id} not found"),
        "error = {err}"
    );

    // 内部パス・panic 文言を漏らさない。
    let msg = err["message"].as_str().unwrap_or("");
    for leak in [".rs:", "src/", "target/", "panicked"] {
        assert!(!msg.contains(leak), "message に内部情報: {msg}");
    }
    assert_eq!(resp.ct(), "application/json", "404 に charset が付いた");
}

#[tokio::test]
async fn unknown_model_404_envelope_is_exact() {
    let app = app();
    for id in ["ghost-2479", "qwen2.5-0.5b-instruct", "0"] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_model_404(&resp, id);
    }
}

// ---------------------------------------------------------------------------
// 4. HEAD / POST / DELETE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn head_on_get_routes_matches_get_without_body() {
    let app = app();
    for uri in [
        "/v1/models".to_string(),
        format!("/v1/models/{CANONICAL}"),
        "/v1/models/ghost-2479".to_string(),
    ] {
        let head = send(&app, "HEAD", &uri, &[], None).await;
        let got = get(&app, &uri).await;
        assert_eq!(
            head.status, got.status,
            "HEAD と GET の status が違う: {uri}"
        );
        assert!(head.raw.is_empty(), "HEAD にボディが付いた: {uri}");
        assert_eq!(head.ct(), got.ct(), "content-type が違う: {uri}");
        assert_eq!(
            head.hdr("x-content-type-options"),
            Some("nosniff".to_string()),
            "uri = {uri}"
        );
        assert!(
            head.hdr("x-request-id").is_some(),
            "uri = {uri}: x-request-id が無い"
        );
    }
}

fn assert_405(resp: &Resp, method: &str, path: &str) {
    assert_eq!(
        resp.status,
        StatusCode::METHOD_NOT_ALLOWED,
        "body = {}",
        resp.text()
    );
    let err = &resp.json()["error"];
    assert_eq!(sorted_keys(err), error_keys(), "error = {err}");
    assert_eq!(err["type"], "invalid_request_error", "error = {err}");
    assert_eq!(err["code"], "method_not_allowed", "error = {err}");
    assert_eq!(err["param"], Value::Null, "error = {err}");
    assert_eq!(
        err["message"],
        format!("Method {method} not allowed for {path}"),
        "error = {err}"
    );
}

#[tokio::test]
async fn post_and_delete_are_405_on_both_routes() {
    let app = app();
    for path in ["/v1/models".to_string(), format!("/v1/models/{CANONICAL}")] {
        // DELETE は本文なし、POST は JSON 本文付きでも同じ 405 封筒。
        let del = send(&app, "DELETE", &path, &[], None).await;
        assert_405(&del, "DELETE", &path);

        let post = send(&app, "POST", &path, &[], Some(json!({"model": CANONICAL}))).await;
        assert_405(&post, "POST", &path);
    }
}

#[tokio::test]
async fn method_405_precedes_auth_and_ignores_query() {
    let app = app_with_key(Some("secret-key"));
    // 鍵が無くてもメソッド判定が先。クエリは message の path に混ざらない。
    let resp = send(&app, "DELETE", "/v1/models?x=1", &[], None).await;
    assert_405(&resp, "DELETE", "/v1/models");

    // 未知 id でも経路が存在するので 405 (404 ではない)。
    let resp = send(&app, "POST", "/v1/models/ghost-2479", &[], Some(json!({}))).await;
    assert_405(&resp, "POST", "/v1/models/ghost-2479");
}
