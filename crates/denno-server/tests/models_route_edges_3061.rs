//! task 3061: `/v1/models` と `/v1/models/:id` のパーセントエンコード・
//! トラバーサル・404 封筒・別名重複・順序決定性の監査。
//!
//! 既存テストとの分担:
//!
//! - `models_edge_1449.rs`: カタログの JSON スキーマ / 認証 / 405。
//! - `models_alias_edge_1214.rs`: `%2F` の大小文字・別名の重複排除。
//! - `ops_models_edge_2004.rs`: `%20` / `%zz` / `%00` / `.` / `..` の代表例。
//! - `model_alias_routing_audit_2461.rs`: 全プロトコル横断の名前解決。
//!
//! ここでは次の 5 点を、実際の経路 (router + 抽出器 + ミドルウェア) 越しに
//! 固定する:
//!
//! 1. パーセントエンコード: `%2F` と `%2E` を混ぜた完全な model_id が
//!    1 セグメントとして解決する。前後をエンコードした `/` はセグメントの
//!    中身のまま (ルート分割されない)。`+` は空白ではなく文字。
//! 2. トラバーサル: `..` / `%2e%2e` / `..%2F..%2Fetc%2Fpasswd` /
//!    バックスラッシュ / `file://` 風の ID は、ファイルを読まずに
//!    ハンドラの 404 封筒へ入り、復号後の文字列をメッセージに載せる。
//!    不正な UTF-8 (`%FF` / `%C0%AF` / サロゲート) は 400 だが、
//!    本文は text/plain ではなく JSON の 4 フィールド封筒 (task 3061 で修正)。
//! 3. 404 封筒: キー集合・値・content-type・衛生ヘッダを exact に固定し、
//!    資格情報形の ID は `<redacted>` になる。ハンドラ 404 (`code=null`) と
//!    ルータ fallback 404 (`code="unknown_route"`) を区別する。
//! 4. 別名の重複: canonical と衝突する既定別名は落ち、model_id の末尾と
//!    model_dir が同じでも 1 回だけ。env 別名は trim して重複排除するが
//!    大文字小文字は畳まない。別名は `data[]` を増やさない。
//! 5. 順序: 別名は「既定 (model_id, 末尾, model_dir) → env の出現順」で
//!    決定的 (ソートはしない)。同じプロセス内の一覧応答はバイト一致する。
//!
//! `DENNO_MODEL_ALIASES` はプロセス全体に効くため、このファイルのテストは
//! すべて [`TEST_LOCK`] で直列化する ([`EnvGuard`] の Drop で必ず消す)。
//! 環境変数を触らないテストも、隣が env を立てている間に `app()` を組むと
//! 別名が混ざるので同じロックを取る (既定の `--test-threads` でも決定的)。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const CANONICAL: &str = "denno-test";
const MODEL_ID: &str = "Qwen/Qwen2.5-0.5B-Instruct";
const MODEL_TAIL: &str = "Qwen2.5-0.5B-Instruct";
const MODEL_DIR: &str = "qwen-test-dir";

/// このファイルのテストを 1 本ずつに絞るためのロック
/// (`DENNO_MODEL_ALIASES` はプロセス全体の static なので、env を触らない
/// テストも含めて直列化する)。
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// テスト本体の間ずっと保持するロック。
fn test_lock() -> MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// `DENNO_MODEL_ALIASES` を設定し、Drop で必ず消すガード。
struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
}

impl EnvGuard {
    fn set(raw: &str) -> Self {
        let lock = test_lock();
        std::env::set_var("DENNO_MODEL_ALIASES", raw);
        Self { _lock: lock }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        std::env::remove_var("DENNO_MODEL_ALIASES");
    }
}

// ---------------------------------------------------------------------------
// fixture
// ---------------------------------------------------------------------------

/// 既定の canonical / model_id / model_dir でルータを組む。
fn app() -> Router {
    app_with(CANONICAL, MODEL_ID, MODEL_DIR)
}

fn app_with(model_name: &str, model_id: &str, model_dir: &str) -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, model_name, None);
    let mut info = EngineInfo::from_engine(&engine);
    info.model_dir = model_dir.to_string();
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: model_name.to_string(),
        model_id: model_id.to_string(),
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
    /// JSON として読めたときだけ Some。非 JSON の拒否本文を検出するため Option。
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
            .unwrap_or_else(|| panic!("JSON ボディが無い: status={} body={}", self.status, self.text()))
    }
}

async fn get(app: &Router, uri: &str) -> Resp {
    let req = Request::builder().method("GET").uri(uri).body(Body::empty()).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let raw = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    let body = serde_json::from_slice(&raw).ok();
    Resp { status, headers, raw, body }
}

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
    assert_eq!(resp.hdr("cache-control"), None, "{what}: cache-control が付いた");
}

/// OpenAI 形式の 4 フィールド封筒 (ハンドラ由来 404)。
fn assert_handler_404(resp: &Resp, expected_message: &str) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.text());
    assert_eq!(resp.ct(), "application/json", "content-type = {}", resp.ct());
    let err = &resp.json()["error"];
    let mut keys: Vec<&str> = err
        .as_object()
        .unwrap_or_else(|| panic!("error がオブジェクトでない: {err}"))
        .keys()
        .map(|k| k.as_str())
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["code", "message", "param", "type"], "error = {err}");
    assert_eq!(err["type"], "invalid_request_error", "error = {err}");
    assert_eq!(err["code"], Value::Null, "error = {err}");
    assert_eq!(err["param"], Value::Null, "error = {err}");
    assert_eq!(err["message"], expected_message, "error = {err}");
    let msg = err["message"].as_str().unwrap_or("");
    for leak in [".rs:", "panicked", "src/", "target/"] {
        assert!(!msg.contains(leak), "message に内部情報: {msg}");
    }
}

fn assert_router_404(resp: &Resp, path: &str) {
    assert_eq!(resp.status, StatusCode::NOT_FOUND, "body = {}", resp.text());
    assert_eq!(resp.ct(), "application/json", "content-type = {}", resp.ct());
    let err = &resp.json()["error"];
    assert_eq!(err["code"], "unknown_route", "error = {err}");
    assert_eq!(err["type"], "invalid_request_error", "error = {err}");
    assert_eq!(err["param"], Value::Null, "error = {err}");
    assert_eq!(err["message"], format!("Unknown route: GET {path}"), "error = {err}");
}

fn aliases_of(model: &Value) -> Vec<String> {
    model["aliases"]
        .as_array()
        .unwrap_or_else(|| panic!("aliases が配列でない: {model}"))
        .iter()
        .map(|v| v.as_str().expect("aliases の要素が文字列でない").to_string())
        .collect()
}

// ---------------------------------------------------------------------------
// 1. パーセントエンコード (スラッシュ / ドット)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn encoded_slash_and_dots_resolve_the_full_model_id() {
    let _t = test_lock();
    let app = app();
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let entry = list.json()["data"][0].clone();

    // `%2F` (スラッシュ) + `%2E` (ドット) + `%2D` (ハイフン) を混ぜても、
    // 復号後の 1 セグメントが model_id とバイト一致すれば 200。
    for enc in [
        "Qwen%2FQwen2%2E5%2D0%2E5B%2DInstruct",
        // 16 進の小文字表記も同じバイトに復号される。
        "Qwen%2fQwen2%2e5%2d0%2e5B%2dInstruct",
    ] {
        let resp = get(&app, &format!("/v1/models/{enc}")).await;
        assert_eq!(resp.status, StatusCode::OK, "enc = {enc}, body = {}", resp.text());
        assert_eq!(resp.ct(), "application/json; charset=utf-8", "enc = {enc}");
        assert_eq!(*resp.json(), entry, "enc = {enc}: 一覧 data[0] と不一致");
        assert_hygiene(&resp, &format!("by_id {enc}"));
    }

    // 末尾セグメント (別名) もエンコードしたドットで解決する。
    let tail = get(&app, "/v1/models/Qwen2%2E5-0%2E5B-Instruct").await;
    assert_eq!(tail.status, StatusCode::OK, "body = {}", tail.text());
    assert_eq!(*tail.json(), entry);
}

#[tokio::test]
async fn encoded_leading_and_trailing_slash_stay_inside_the_segment() {
    let _t = test_lock();
    let app = app();
    // `%2F` はセグメント区切りにならない。復号後の前後の `/` は ID の一部で、
    // どの別名とも一致しないのでハンドラの 404 (fallback ではない)。
    for (uri, decoded) in [
        ("/v1/models/%2Fdenno-test", "/denno-test"),
        ("/v1/models/denno-test%2F", "denno-test/"),
        ("/v1/models/%2F%2F", "//"),
    ] {
        let resp = get(&app, uri).await;
        assert_handler_404(&resp, &format!("model: {decoded} not found"));
        assert_hygiene(&resp, uri);
    }
}

#[tokio::test]
async fn plus_in_path_is_a_literal_plus_not_a_space() {
    let _t = test_lock();
    let app = app();
    // 生の `+` も `%2B` も同じ文字 `+`。空白 (`%20`) とは別物。
    for uri in ["/v1/models/a+b", "/v1/models/a%2Bb", "/v1/models/qwen-test-dir+"] {
        let resp = get(&app, uri).await;
        assert_eq!(resp.status, StatusCode::NOT_FOUND, "uri = {uri}");
        assert!(resp.json()["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains('+'), "uri = {uri}: {}", resp.text());
    }
}

// ---------------------------------------------------------------------------
// 2. トラバーサル文字列
// ---------------------------------------------------------------------------

#[tokio::test]
async fn dot_segments_are_ordinary_unknown_ids() {
    let _t = test_lock();
    let app = app();
    for (raw, decoded) in [
        (".", "."),
        ("..", ".."),
        ("...", "..."),
        ("%2e", "."),
        ("%2E%2E", ".."),
        ("%2e%2E", ".."),
        (".%2E", ".."),
        ("....", "...."),
    ] {
        let resp = get(&app, &format!("/v1/models/{raw}")).await;
        assert_handler_404(&resp, &format!("model: {decoded} not found"));
    }
}

#[tokio::test]
async fn traversal_payloads_are_reflected_but_never_read() {
    let _t = test_lock();
    let app = app();
    // 復号後の文字列がそのまま 404 メッセージに載り、ファイルは読まれない。
    // 500 にも 200 にもならないこと、内部パスやファイル内容が漏れないことを固定。
    for (raw, decoded) in [
        ("..%2F..%2Fetc%2Fpasswd", "../../etc/passwd"),
        ("%2e%2e%2f%2e%2e%2fetc%2fpasswd", "../../etc/passwd"),
        ("%2Fetc%2Fpasswd", "/etc/passwd"),
        ("..%5C..%5Cwindows%5Csystem32", "..\\..\\windows\\system32"),
        ("C%3A%5Cwindows%5Cwin.ini", "C:\\windows\\win.ini"),
        ("file%3A%2F%2F%2Fetc%2Fpasswd", "file:///etc/passwd"),
        // 二重エンコードは 1 段だけ復号され、`%2F` という文字列のまま。
        ("..%252Fetc%252Fpasswd", "..%2Fetc%2Fpasswd"),
    ] {
        let resp = get(&app, &format!("/v1/models/{raw}")).await;
        assert_handler_404(&resp, &format!("model: {decoded} not found"));
        let body = resp.text();
        for forbidden in ["root:", "[extensions]", "daemon:", "bin/bash"] {
            assert!(!body.contains(forbidden), "raw = {raw}: ファイル内容らしき文字列: {body}");
        }
        assert_hygiene(&resp, &format!("traversal {raw}"));
    }
}

#[tokio::test]
async fn raw_dotdot_with_real_slashes_is_router_fallback() {
    let _t = test_lock();
    let app = app();
    // 生の `/` はセグメント区切りなので、`..` がハンドラに届かず
    // ルータ fallback (`unknown_route`) になる。エンコード版との差を固定。
    for path in ["/v1/models/../models", "/v1/models/../../etc/passwd", "/v1/models/./denno-test"] {
        let resp = get(&app, path).await;
        assert_router_404(&resp, path);
    }
}

#[tokio::test]
async fn invalid_utf8_percent_escape_is_a_json_400_envelope() {
    let _t = test_lock();
    let app = app();
    // task 3061: 以前は axum の Path 抽出器が `400 text/plain`
    // ("Invalid URL: Invalid UTF-8 in `id`") を返していた。この経路の
    // エラーは 404 と同じ JSON 4 フィールド封筒に揃える。
    for raw in ["%FF", "%C0%AF", "%ED%A0%80", "denno-test%FF", "%80"] {
        let resp = get(&app, &format!("/v1/models/{raw}")).await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "raw = {raw}, body = {}", resp.text());
        assert_eq!(
            resp.ct(),
            "application/json",
            "raw = {raw}: text/plain に戻っている: {}",
            resp.text()
        );
        let err = &resp.json()["error"];
        let mut keys: Vec<&str> = err
            .as_object()
            .unwrap_or_else(|| panic!("error がオブジェクトでない: {err}"))
            .keys()
            .map(|k| k.as_str())
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["code", "message", "param", "type"], "error = {err}");
        assert_eq!(err["type"], "invalid_request_error", "error = {err}");
        assert_eq!(err["code"], Value::Null, "error = {err}");
        assert_eq!(err["param"], Value::Null, "error = {err}");
        assert_eq!(err["message"], "model id is not valid UTF-8", "error = {err}");
        // 拒否本文に axum の内部表現やパスを漏らさない。
        let body = resp.text();
        for leak in ["Invalid URL", "axum", ".rs:", "src/", "panicked"] {
            assert!(!body.contains(leak), "raw = {raw}: 内部情報: {body}");
        }
        assert_hygiene(&resp, &format!("invalid utf8 {raw}"));
    }
}

#[tokio::test]
async fn malformed_percent_escape_stays_literal() {
    let _t = test_lock();
    let app = app();
    // `%zz` や末尾の単独 `%` は不正なエスケープだが、axum は復号せず
    // そのまま文字列として渡す (400 にはならない)。
    for (raw, decoded) in [("%zz", "%zz"), ("100%", "100%"), ("%", "%"), ("%2", "%2")] {
        let resp = get(&app, &format!("/v1/models/{raw}")).await;
        assert_handler_404(&resp, &format!("model: {decoded} not found"));
    }
}

// ---------------------------------------------------------------------------
// 3. 未知モデルの 404 封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_model_envelope_is_exact_and_redacts_credentials() {
    let _t = test_lock();
    let app = app();
    let ghost = get(&app, "/v1/models/ghost-3061").await;
    assert_handler_404(&ghost, "model: ghost-3061 not found");
    assert_hygiene(&ghost, "ghost-3061");

    // 資格情報の形をした ID は本文で伏せる (パーセントエンコード後も同じ)。
    for raw in ["sk-abcdef1234567890", "sk-%61bcdef1234567890", "ghp_abcdef1234567890"] {
        let resp = get(&app, &format!("/v1/models/{raw}")).await;
        assert_handler_404(&resp, "model: <redacted> not found");
        let body = resp.text();
        assert!(!body.contains("abcdef1234567890"), "raw = {raw}: 資格情報が漏れた: {body}");
    }
}

#[tokio::test]
async fn handler_404_and_router_404_are_distinguishable() {
    let _t = test_lock();
    let app = app();
    // 経路が存在する (= `:id` に 1 セグメントで届く) → ハンドラ 404。
    let handler = get(&app, "/v1/models/ghost-3061").await;
    assert_handler_404(&handler, "model: ghost-3061 not found");

    // 空セグメント / 複数セグメントはルータ fallback。
    for path in [
        "/v1/models/",
        "/v1/models//",
        "/v1/models/ghost-3061/extra",
        "/v1/models/a/b/c",
    ] {
        let resp = get(&app, path).await;
        assert_router_404(&resp, path);
        // ルータ 404 はハンドラ 404 と code が違う。
        assert_ne!(resp.json()["error"]["code"], Value::Null, "path = {path}");
    }

    // クエリは ID にもメッセージにも混ざらない。
    let query = get(&app, "/v1/models/ghost-3061?x=%2F..%2F").await;
    assert_handler_404(&query, "model: ghost-3061 not found");
}

// ---------------------------------------------------------------------------
// 4. 別名の重複排除
// ---------------------------------------------------------------------------

#[tokio::test]
async fn default_aliases_equal_to_canonical_are_dropped() {
    let _t = test_lock();
    // model_id と model_dir が canonical と同じなら、別名は空。
    // canonical 名を aliases に重複して出さない。
    let app = app_with(CANONICAL, CANONICAL, CANONICAL);
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let model = &list.json()["data"][0];
    assert_eq!(aliases_of(model), Vec::<String>::new(), "model = {model}");
    assert_eq!(list.json()["data"].as_array().unwrap().len(), 1);

    let by_id = get(&app, &format!("/v1/models/{CANONICAL}")).await;
    assert_eq!(by_id.status, StatusCode::OK, "body = {}", by_id.text());
}

#[tokio::test]
async fn model_id_tail_equal_to_model_dir_appears_once() {
    let _t = test_lock();
    // model_id の末尾セグメントと model_dir が同じ → 別名は 2 件だけ。
    let app = app_with(CANONICAL, "org/qwen-test-dir", MODEL_DIR);
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let model = &list.json()["data"][0];
    assert_eq!(
        aliases_of(model),
        ["org/qwen-test-dir".to_string(), MODEL_DIR.to_string()],
        "model = {model}"
    );
    assert_eq!(list.json()["data"].as_array().unwrap().len(), 1, "別名が data[] を増やした");

    for id in ["org%2Fqwen-test-dir", MODEL_DIR] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(resp.status, StatusCode::OK, "id = {id}, body = {}", resp.text());
        assert_eq!(resp.json()["id"], CANONICAL, "id = {id}");
    }
}

#[tokio::test]
async fn env_aliases_are_trimmed_deduped_and_case_sensitive() {
    let _env = EnvGuard::set(
        "  Qwen/Qwen2.5-0.5B-Instruct  ,qwen-test-dir,dup, dup ,DUP,=x, ,denno-test,org/x",
    );
    let app = app();
    let list = get(&app, "/v1/models").await;
    assert_eq!(list.status, StatusCode::OK, "body = {}", list.text());
    let model = &list.json()["data"][0];

    // 既定 3 件 → env の出現順。`dup` は trim 後に 1 回、`DUP` は別名
    // (大文字小文字は畳まない)、`=x` は別名が空なので無視、canonical も無視。
    assert_eq!(
        aliases_of(model),
        [
            MODEL_ID.to_string(),
            MODEL_TAIL.to_string(),
            MODEL_DIR.to_string(),
            "dup".to_string(),
            "DUP".to_string(),
            "org/x".to_string(),
        ],
        "model = {model}"
    );
    // 一覧に重複が無いこと自体を固定する。
    let aliases = aliases_of(model);
    let mut sorted = aliases.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), aliases.len(), "aliases = {aliases:?}");
    assert_eq!(list.json()["data"].as_array().unwrap().len(), 1);

    for id in ["dup", "DUP", "org%2Fx"] {
        let resp = get(&app, &format!("/v1/models/{id}")).await;
        assert_eq!(resp.status, StatusCode::OK, "id = {id}, body = {}", resp.text());
    }
}

#[tokio::test]
async fn alias_with_plus_percent_and_slash_resolves() {
    let _env = EnvGuard::set("a+b,100%,org/x");
    let app = app();
    for uri in [
        "/v1/models/a+b",
        "/v1/models/a%2Bb",
        // `%` は `%25` でも、不正エスケープとして素通しされた `%` でも同じ別名。
        "/v1/models/100%25",
        "/v1/models/100%",
        "/v1/models/org%2Fx",
    ] {
        let resp = get(&app, uri).await;
        assert_eq!(resp.status, StatusCode::OK, "uri = {uri}, body = {}", resp.text());
        assert_eq!(resp.json()["id"], CANONICAL, "uri = {uri}");
    }
}

// ---------------------------------------------------------------------------
// 5. 順序の決定性
// ---------------------------------------------------------------------------

#[tokio::test]
async fn list_and_by_id_are_byte_deterministic() {
    let _t = test_lock();
    let router = app();
    let first = get(&router, "/v1/models").await;
    assert_eq!(first.status, StatusCode::OK, "body = {}", first.text());

    // 同一プロセス内で 20 回叩いても本文はバイト一致 (created も含む)。
    for n in 0..20 {
        let again = get(&router, "/v1/models").await;
        assert_eq!(again.status, StatusCode::OK);
        assert_eq!(again.raw, first.raw, "n = {n}: 一覧本文が変わった");
    }

    // 別インスタンスでも同じ (プロセス内キャッシュのみに依存する)。
    let other = get(&app(), "/v1/models").await;
    assert_eq!(other.raw, first.raw, "インスタンス間で一覧本文が違う");

    let entry = first.json()["data"][0].clone();
    assert_eq!(first.json()["data"].as_array().unwrap().len(), 1);
    assert_eq!(
        aliases_of(&entry),
        [MODEL_ID.to_string(), MODEL_TAIL.to_string(), MODEL_DIR.to_string()],
        "entry = {entry}"
    );

    // 単体取得はどの綴りでも一覧の要素と完全一致する。
    for id in [
        CANONICAL.to_string(),
        MODEL_ID.replace('/', "%2F"),
        MODEL_TAIL.to_string(),
        MODEL_DIR.to_string(),
    ] {
        let one = get(&router, &format!("/v1/models/{id}")).await;
        assert_eq!(one.status, StatusCode::OK, "id = {id}, body = {}", one.text());
        assert_eq!(*one.json(), entry, "id = {id}: 一覧 data[0] と不一致");
    }
}

#[tokio::test]
async fn env_alias_order_is_insertion_order_not_sorted() {
    let _env = EnvGuard::set("zeta,alpha,mu,alpha");
    let router = app();
    let first = get(&router, "/v1/models").await;
    assert_eq!(first.status, StatusCode::OK, "body = {}", first.text());
    let model = &first.json()["data"][0];

    // ソートはしない。既定 3 件の後ろに env の出現順 (重複は最初の位置で 1 回)。
    assert_eq!(
        aliases_of(model),
        [
            MODEL_ID.to_string(),
            MODEL_TAIL.to_string(),
            MODEL_DIR.to_string(),
            "zeta".to_string(),
            "alpha".to_string(),
            "mu".to_string(),
        ],
        "model = {model}"
    );

    // 同じ env でもう一度作ったインスタンスも同じ順序。
    let second = get(&app(), "/v1/models").await;
    assert_eq!(second.raw, first.raw, "env 別名の順序が安定しない");
}
