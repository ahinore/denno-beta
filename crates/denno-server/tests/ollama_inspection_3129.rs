//! task 3129: Ollama 照会系 (`/api/tags` / `/api/show` / `/api/ps`) の
//! JSON Schema 互換と「モデル不在」404、空 / 未知モデル名、壊れた JSON、
//! 認証 / CORS の監査。
//!
//! 既存テストとの角度の切り分け:
//!
//! - `ollama_meta_1511` / `ollama_meta_audit_2091` はワイヤの形を横断監査済み。
//!   ここでは **キー集合だけでなく各値の型** を固定する (クライアントは
//!   `details` の文字列や `model_info` の数値をそのまま表示するため、型の
//!   取り違えは破壊変更)。
//! - `ollama_show_ps_edge_2264` はヘッダ衛生と型境界。ここでは
//!   **モデル名の正規化 (trim / 大文字小文字 / タグ / 内部空白)** と
//!   **壊れた JSON の本文マトリクス**、**認証方式 × 3 経路**、
//!   **照会 3 経路の CORS** を固定する。
//!
//! 期待値は `src/ollama.rs` の `tags` / `show` / `ps` / `check_model` /
//! `model_details` と `src/lib.rs` の `check_auth` / `cors_middleware` の
//! 現実装を読んで固定した。実装は変更しない。
//!
//! CPU のみ。生成も sleep も使わない (決定論的)。

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const MODEL: &str = "denno-test";
const KEY_A: &str = "inspection-key-a-3129";
const KEY_B: &str = "inspection-key-b-3129";

fn state_with_key(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, MODEL, None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(|s| s.to_string()),
        scheduler,
        model_name: MODEL.to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app_with_key(key: Option<&str>) -> Router {
    denno_server::router(state_with_key(key))
}

fn app() -> Router {
    app_with_key(None)
}

fn app_with_cors(cors: CorsConfig) -> Router {
    denno_server::router_with_cors(state_with_key(None), cors)
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("本文が JSON ではない ({e}): {:?}", self.body))
    }

    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    }

    fn error_message(&self) -> String {
        self.json()["error"]
            .as_str()
            .unwrap_or_else(|| panic!("error キーが文字列でない: {:?}", self.body))
            .to_string()
    }
}

async fn send_bytes(
    app: &Router,
    method: &str,
    uri: &str,
    extra: &[(&str, &str)],
    body: Vec<u8>,
) -> Resp {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in extra {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(Body::from(body)).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Resp {
        status,
        headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

async fn send(app: &Router, method: &str, uri: &str, extra: &[(&str, &str)], body: &str) -> Resp {
    send_bytes(app, method, uri, extra, body.as_bytes().to_vec()).await
}

async fn get(app: &Router, uri: &str) -> Resp {
    send(app, "GET", uri, &[], "").await
}

async fn post_show(app: &Router, body: &str) -> Resp {
    send(
        app,
        "POST",
        "/api/show",
        &[(header::CONTENT_TYPE.as_str(), "application/json")],
        body,
    )
    .await
}

fn keys_of(v: &Value) -> Vec<String> {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("オブジェクトでない: {v}"));
    let mut keys: Vec<String> = obj.keys().cloned().collect();
    keys.sort_unstable();
    keys
}

fn sorted(mut v: Vec<&str>) -> Vec<String> {
    v.sort_unstable();
    v.into_iter().map(str::to_string).collect()
}

/// `YYYY-MM-DDTHH:MM:SSZ` (UTC・秒精度) か。
fn is_rfc3339_secs(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 20 {
        return false;
    }
    let digit = |i: usize| b[i].is_ascii_digit();
    b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[19] == b'Z'
        && (0..4).all(digit)
        && (5..7).all(digit)
        && (8..10).all(digit)
        && (11..13).all(digit)
        && (14..16).all(digit)
        && (17..19).all(digit)
}

/// 64 桁の小文字 hex か (`digest_for` の出力形式)。
fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// `details` ブロックの型契約 (3 経路共通)。
fn assert_details(v: &Value, what: &str) {
    assert_eq!(
        keys_of(v),
        sorted(vec![
            "families",
            "family",
            "format",
            "parameter_size",
            "parent_model",
            "quantization_level",
        ]),
        "{what}: details のキー集合"
    );
    for k in [
        "parent_model",
        "format",
        "family",
        "parameter_size",
        "quantization_level",
    ] {
        assert!(
            v[k].is_string(),
            "{what}: details.{k} が文字列でない: {}",
            v[k]
        );
    }
    let fams = v["families"]
        .as_array()
        .unwrap_or_else(|| panic!("{what}: details.families が配列でない"));
    assert!(
        fams.iter().all(Value::is_string),
        "{what}: details.families に文字列以外がある"
    );
}

// ---------------------------------------------------------------------------
// 1. 3 経路の必須キーと値の型
// ---------------------------------------------------------------------------

#[tokio::test]
async fn inspection_endpoints_expose_required_keys_with_correct_types() {
    let state = state_with_key(None);
    let info = state.info.clone();
    let app = denno_server::router(state);

    // --- GET /api/tags ---
    let tags = get(&app, "/api/tags").await;
    assert_eq!(tags.status, StatusCode::OK, "{}", tags.body);
    let tv = tags.json();
    assert_eq!(keys_of(&tv), vec!["models".to_string()], "tags のトップキー");
    let models = tv["models"].as_array().expect("tags.models が配列でない");
    assert_eq!(models.len(), 1, "常駐モデルは 1 本");
    let m = &models[0];
    assert_eq!(
        keys_of(m),
        sorted(vec![
            "details",
            "digest",
            "model",
            "modified_at",
            "name",
            "size"
        ]),
        "tags.models[0] のキー集合"
    );
    assert_eq!(m["name"], MODEL);
    assert_eq!(m["model"], MODEL, "name と model は同値");
    assert!(m["size"].is_u64(), "size は非負整数: {}", m["size"]);
    let digest = m["digest"].as_str().expect("digest が文字列でない");
    assert!(is_sha256_hex(digest), "digest の形式: {digest}");
    let modified_at = m["modified_at"].as_str().expect("modified_at が文字列でない");
    assert!(is_rfc3339_secs(modified_at), "modified_at: {modified_at}");
    assert_details(&m["details"], "tags");

    // --- GET /api/ps ---
    let ps = get(&app, "/api/ps").await;
    assert_eq!(ps.status, StatusCode::OK, "{}", ps.body);
    let pv = ps.json();
    assert_eq!(keys_of(&pv), vec!["models".to_string()], "ps のトップキー");
    let pmodels = pv["models"].as_array().expect("ps.models が配列でない");
    assert_eq!(pmodels.len(), 1);
    let p = &pmodels[0];
    assert_eq!(
        keys_of(p),
        sorted(vec![
            "details",
            "digest",
            "expires_at",
            "model",
            "name",
            "size",
            "size_vram"
        ]),
        "ps.models[0] のキー集合"
    );
    assert_eq!(p["name"], MODEL);
    assert_eq!(p["model"], MODEL);
    for k in ["size", "size_vram"] {
        assert!(p[k].is_u64(), "ps.{k} は非負整数: {}", p[k]);
    }
    assert!(is_sha256_hex(p["digest"].as_str().unwrap_or_default()));
    let expires_at = p["expires_at"].as_str().expect("expires_at が文字列でない");
    assert!(is_rfc3339_secs(expires_at), "expires_at: {expires_at}");
    assert!(
        expires_at > modified_at,
        "expires_at は modified_at より後: {expires_at} <= {modified_at}"
    );
    assert_details(&p["details"], "ps");

    // --- POST /api/show ---
    let show = post_show(&app, &json!({ "model": MODEL }).to_string()).await;
    assert_eq!(show.status, StatusCode::OK, "{}", show.body);
    let sv = show.json();
    assert_eq!(
        keys_of(&sv),
        sorted(vec![
            "capabilities",
            "details",
            "license",
            "model_info",
            "modelfile",
            "modified_at",
            "parameters",
            "template"
        ]),
        "show のトップキー"
    );
    for k in ["license", "modelfile", "parameters", "template"] {
        assert!(sv[k].is_string(), "show.{k} は文字列: {}", sv[k]);
    }
    assert!(is_rfc3339_secs(
        sv["modified_at"].as_str().expect("show.modified_at")
    ));
    assert_eq!(
        sv["capabilities"],
        json!(["completion"]),
        "capabilities の内容"
    );
    assert_details(&sv["details"], "show");

    let mi = sv["model_info"].as_object().expect("model_info が object でない");
    for (k, expected) in [
        ("denno.context_length", info.context as u64),
        ("denno.block_count", info.layers as u64),
        ("denno.kv_slot_count", info.slots as u64),
    ] {
        assert_eq!(
            mi.get(k).and_then(Value::as_u64),
            Some(expected),
            "model_info.{k} が EngineInfo と違う: {mi:?}"
        );
    }
    assert_eq!(mi.get("general.architecture").and_then(Value::as_str), Some("denno"));
    assert_eq!(mi.get("general.name").and_then(Value::as_str), Some(MODEL));
    assert_eq!(
        mi.get("denno.quantization").and_then(Value::as_str),
        Some(info.quant.as_str()),
        "model_info.denno.quantization"
    );
}

// ---------------------------------------------------------------------------
// 2. 3 経路の details / digest は完全一致し、繰り返し呼びでも不変
// ---------------------------------------------------------------------------

#[tokio::test]
async fn details_and_digest_agree_across_inspection_routes() {
    let app = app();

    let tags = get(&app, "/api/tags").await.json();
    let ps = get(&app, "/api/ps").await.json();
    let show = post_show(&app, &json!({ "model": MODEL }).to_string())
        .await
        .json();

    let t = &tags["models"][0];
    let p = &ps["models"][0];
    assert_eq!(t["details"], p["details"], "tags と ps の details");
    assert_eq!(t["details"], show["details"], "tags と show の details");
    assert_eq!(t["digest"], p["digest"], "tags と ps の digest");

    // 繰り返し呼びでモデル名 / digest / details / model_info は不変。
    for _ in 0..3 {
        let again = get(&app, "/api/tags").await.json();
        let a = &again["models"][0];
        assert_eq!(a["name"], t["name"]);
        assert_eq!(a["digest"], t["digest"]);
        assert_eq!(a["details"], t["details"]);

        let again = post_show(&app, &json!({ "model": MODEL }).to_string())
            .await
            .json();
        assert_eq!(again["details"], show["details"]);
        assert_eq!(again["model_info"], show["model_info"]);
        assert_eq!(again["modelfile"], show["modelfile"]);
    }
}

// ---------------------------------------------------------------------------
// 3. モデル不在は 404、名前の正規化 (trim のみ)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_model_is_404_and_names_are_trimmed_not_folded() {
    let app = app();

    // 未知名は 404。タグ付き / 大文字小文字違い / 内部空白も別名扱いしない。
    for name in [
        "nope",
        "denno-test:latest",
        "DENNO-TEST",
        "Denno-Test",
        "denno test",
        "denno-test-extra",
        "Qwen/Qwen2.5-0.5B-Instruct/",
    ] {
        let r = post_show(&app, &json!({ "model": name }).to_string()).await;
        assert_eq!(r.status, StatusCode::NOT_FOUND, "model = {name:?}: {}", r.body);
        let v = r.json();
        assert_eq!(keys_of(&v), vec!["error".to_string()], "404 の封筒: {v}");
        let msg = r.error_message();
        assert!(msg.contains("not found"), "404 の文言: {msg}");
        assert!(
            msg.contains(name),
            "404 は要求名を含む (デバッグ用): {msg} / {name:?}"
        );
        assert!(
            !msg.contains("/home") && !msg.contains("http"),
            "404 がホスト情報を漏らす: {msg}"
        );
    }

    // 前後の空白だけは trim されて現行モデルに一致する (task 3004)。
    for name in ["denno-test ", " denno-test", "\tdenno-test\n", "  denno-test  "] {
        let r = post_show(&app, &json!({ "model": name }).to_string()).await;
        assert_eq!(r.status, StatusCode::OK, "model = {name:?}: {}", r.body);
        assert_eq!(r.json()["model_info"]["general.name"], MODEL);
    }

    // 古いクライアントの `name` でも同じ照合。
    let r = post_show(&app, &json!({ "name": " nope " }).to_string()).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.body);
}

// ---------------------------------------------------------------------------
// 4. 空 / 未指定モデル名は 400 (`model: required`)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_or_missing_model_name_is_400_required() {
    let app = app();

    for body in [
        "{}",
        r#"{"model":""}"#,
        r#"{"model":"   "}"#,
        r#"{"model":"\t\n"}"#,
        r#"{"name":""}"#,
        r#"{"model":null}"#,
        r#"{"model":null,"name":null}"#,
        // `model` が空文字なら `name` が有効でも `model` が優先されて 400。
        r#"{"model":"","name":"denno-test"}"#,
    ] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert_eq!(
            keys_of(&r.json()),
            vec!["error".to_string()],
            "body = {body:?}"
        );
        assert_eq!(
            r.error_message(),
            "model: required",
            "body = {body:?} の文言"
        );
    }

    // `model` が null なら `name` へフォールバックする。
    let r = post_show(&app, r#"{"model":null,"name":"denno-test"}"#).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);

    // `name` だけでも 200。
    let r = post_show(&app, r#"{"name":"denno-test"}"#).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
}

// ---------------------------------------------------------------------------
// 5. 壊れた JSON ボディは 400 で、値を echo しない
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_json_bodies_are_400_without_value_echo() {
    let app = app();

    for body in [
        "{",
        "not json",
        r#"{"model":"denno-test",}"#,
        r#"{"model":"denno-test" "name":"denno-test"}"#,
        r#"{"model":"denno-test""#,
        "\u{feff}{\"model\":\"denno-test\"}",
    ] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        let msg = r.error_message();
        assert!(
            msg.starts_with("invalid request body"),
            "body = {body:?} の文言: {msg}"
        );
        assert!(
            !msg.contains("denno-test"),
            "body = {body:?} が値を echo する: {msg}"
        );
    }

    // task 3129 で修正した実バグの回帰: serde の struct derive は JSON 配列を
    // positional として受理するため、`["denno-test"]` が 200 になっていた。
    // Ollama (Go) と同じくトップレベルは object 必須 (400)。
    for body in [
        "[]",
        r#"["denno-test"]"#,
        r#"["denno-test","denno-test"]"#,
    ] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert_eq!(
            keys_of(&r.json()),
            vec!["error".to_string()],
            "body = {body:?}"
        );
        assert_eq!(
            r.error_message(),
            "invalid request body: expected a JSON object",
            "body = {body:?}"
        );
    }

    // object 以外の型エラー (null / 数値 / bool / 文字列) は serde の型エラー
    // 経路のまま 400 (値は伏せ字)。挙動を変えないことを固定する。
    for body in ["null", "42", "true", r#""denno-test""#] {
        let r = post_show(&app, body).await;
        assert_eq!(
            r.status,
            StatusCode::BAD_REQUEST,
            "body = {body:?}: {}",
            r.body
        );
        assert!(
            r.error_message().starts_with("invalid request body"),
            "body = {body:?} の文言: {}",
            r.error_message()
        );
    }

    // 非 UTF-8 バイト列も panic せず 400。
    let r = send_bytes(
        &app,
        "POST",
        "/api/show",
        &[(header::CONTENT_TYPE.as_str(), "application/json")],
        vec![b'{', 0xff, 0xfe, b'}'],
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.body);
    assert_eq!(keys_of(&r.json()), vec!["error".to_string()]);

    // content-type が無くてもボディは JSON として読む (Bytes 抽出)。
    let r = send(&app, "POST", "/api/show", &[], &json!({ "model": MODEL }).to_string()).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
}

// ---------------------------------------------------------------------------
// 6. 認証: x-api-key / Bearer の両対応と 401 の封筒
// ---------------------------------------------------------------------------

#[tokio::test]
async fn auth_accepts_both_schemes_on_all_inspection_routes() {
    // カンマ区切りの複数キー (task 951) を 1 本に正規化した状態。
    let app = app_with_key(Some(&format!("{KEY_A},{KEY_B}")));
    let show_body = json!({ "model": MODEL }).to_string();

    let routes: &[(&str, &str, &str)] = &[
        ("GET", "/api/tags", ""),
        ("GET", "/api/ps", ""),
        ("POST", "/api/show", show_body.as_str()),
    ];

    let bearer = format!("Bearer {KEY_B}");
    let padded = format!("  {KEY_A}  ");

    for (method, uri, body) in routes {
        // 正しいキーはどちらの方式でも通る。
        for (name, value) in [
            ("x-api-key", KEY_A),
            ("authorization", bearer.as_str()),
            ("x-api-key", padded.as_str()),
        ] {
            let r = send(
                &app,
                method,
                uri,
                &[(name, value), (header::CONTENT_TYPE.as_str(), "application/json")],
                body,
            )
            .await;
            assert_eq!(
                r.status,
                StatusCode::OK,
                "{method} {uri} {name}={value:?}: {}",
                r.body
            );
        }

        // 欠落 / 不正 / 空 / 別方式は 401。
        for extra in [
            vec![],
            vec![("x-api-key", "wrong-key")],
            vec![("x-api-key", "")],
            vec![("authorization", "Bearer wrong-key")],
            vec![("authorization", KEY_A)],
            vec![("authorization", "Basic aW52YWxpZDppbnZhbGlk")],
        ] {
            let mut headers = extra.clone();
            headers.push((header::CONTENT_TYPE.as_str(), "application/json"));
            let r = send(&app, method, uri, &headers, body).await;
            assert_eq!(
                r.status,
                StatusCode::UNAUTHORIZED,
                "{method} {uri} headers={extra:?}: {}",
                r.body
            );
            assert_eq!(
                keys_of(&r.json()),
                vec!["error".to_string()],
                "{method} {uri}: 401 の封筒"
            );
            assert!(!r.body.contains(KEY_A), "401 がキーを漏らす");
            assert!(!r.body.contains(KEY_B), "401 がキーを漏らす");
            assert!(
                r.header("www-authenticate").is_none(),
                "401 に www-authenticate を付けない"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 7. CORS: 照会 3 経路のプリフライトと通常応答
// ---------------------------------------------------------------------------

const ALLOWED_ORIGIN: &str = "http://127.0.0.1:5173";
const DENIED_ORIGIN: &str = "http://evil.example";

fn cors_cfg() -> CorsConfig {
    CorsConfig {
        allow_any: false,
        origins: vec![ALLOWED_ORIGIN.to_string()],
        allow_loopback: false,
    }
}

#[tokio::test]
async fn cors_preflight_and_echo_cover_inspection_routes() {
    let app = app_with_cors(cors_cfg());

    // プリフライト: 許可オリジンには 204 + ヘッダ、拒否オリジンにはヘッダ無し。
    for (uri, method) in [
        ("/api/tags", "GET"),
        ("/api/ps", "GET"),
        ("/api/show", "POST"),
    ] {
        let r = send(
            &app,
            "OPTIONS",
            uri,
            &[
                (header::ORIGIN.as_str(), ALLOWED_ORIGIN),
                ("access-control-request-method", method),
                ("access-control-request-headers", "content-type,x-api-key"),
            ],
            "",
        )
        .await;
        assert_eq!(r.status, StatusCode::NO_CONTENT, "{uri}: {}", r.body);
        assert_eq!(
            r.header("access-control-allow-origin").as_deref(),
            Some(ALLOWED_ORIGIN),
            "{uri}: allow-origin"
        );
        let methods = r.header("access-control-allow-methods").unwrap_or_default();
        for m in ["GET", "POST", "OPTIONS"] {
            assert!(methods.contains(m), "{uri}: allow-methods = {methods}");
        }
        assert_eq!(
            r.header("access-control-allow-headers").as_deref(),
            Some("content-type,x-api-key"),
            "{uri}: allow-headers は要求を echo"
        );
        assert_eq!(
            r.header("access-control-max-age").as_deref(),
            Some("86400"),
            "{uri}: max-age"
        );
        assert_eq!(r.header("vary").as_deref(), Some("Origin"), "{uri}: vary");

        let denied = send(
            &app,
            "OPTIONS",
            uri,
            &[
                (header::ORIGIN.as_str(), DENIED_ORIGIN),
                ("access-control-request-method", method),
            ],
            "",
        )
        .await;
        assert_eq!(denied.status, StatusCode::NO_CONTENT, "{uri}");
        assert!(
            denied.header("access-control-allow-origin").is_none(),
            "{uri}: 拒否オリジンに allow-origin を出さない"
        );
    }

    // 通常応答: 許可オリジンだけ echo + expose headers。
    let tags = send(
        &app,
        "GET",
        "/api/tags",
        &[(header::ORIGIN.as_str(), ALLOWED_ORIGIN)],
        "",
    )
    .await;
    assert_eq!(tags.status, StatusCode::OK, "{}", tags.body);
    assert_eq!(
        tags.header("access-control-allow-origin").as_deref(),
        Some(ALLOWED_ORIGIN)
    );
    let expose = tags.header("access-control-expose-headers").unwrap_or_default();
    assert!(expose.contains("x-request-id"), "expose = {expose}");
    assert_eq!(tags.header("vary").as_deref(), Some("Origin"));

    let ps = send(
        &app,
        "GET",
        "/api/ps",
        &[(header::ORIGIN.as_str(), DENIED_ORIGIN)],
        "",
    )
    .await;
    assert_eq!(ps.status, StatusCode::OK, "{}", ps.body);
    assert!(ps.header("access-control-allow-origin").is_none());

    // 404 でも CORS 層は外側なので allow-origin が付く。
    let not_found = send(
        &app,
        "POST",
        "/api/show",
        &[
            (header::ORIGIN.as_str(), ALLOWED_ORIGIN),
            (header::CONTENT_TYPE.as_str(), "application/json"),
        ],
        &json!({ "model": "nope" }).to_string(),
    )
    .await;
    assert_eq!(not_found.status, StatusCode::NOT_FOUND, "{}", not_found.body);
    assert_eq!(
        not_found.header("access-control-allow-origin").as_deref(),
        Some(ALLOWED_ORIGIN),
        "404 にも allow-origin"
    );
}
