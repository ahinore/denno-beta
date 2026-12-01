//! task 3321: クエリ文字列の衛生監査 (denno-server)。
//!
//! 目的: 次の 3 点を実際の経路 (router + ミドルウェア + ハンドラ) 越しに固定する。
//!
//! 1. **未知のクエリパラメータは挙動を変えない**。GET / POST の各ルートに
//!    未知パラメータ (`foo=bar` / `utm_*` / 巨大値 / 空 / 重複) を付けても、
//!    状態コード・応答本文 (時刻・乱数 ID などの揮発値除く)・`Allow` ヘッダが
//!    クエリ無しのリクエストと一致する。ハンドラはクエリを一切読まない
//!    (`src/` に `Query` 抽出器も `uri().query()` の利用もログ層以外に無い)。
//! 2. **クエリはログ・エラー・メトリクスへ漏れない**。404 / 405 / 501 / 400 の
//!    封筒はパスのみを載せ、クエリ値は本文にもヘッダにも現れない。アクセスログは
//!    クエリを残すが、秘匿対象の値だけを伏せる。`/metrics` のラベルには
//!    クエリが入らない (基数が増えない)。
//! 3. **秘匿対象のキーは常に伏せる**。`api_key` / `token` / `secret` / `key` /
//!    `password` と、その大文字小文字違い・パーセントエンコード
//!    (`api%5Fkey` / `%74oken`)・配列記法 (`token[]`)・全エンコード
//!    (`token%3D...`) を対象にする。非機密のパラメータは 1 文字も変えない。
//!
//! 監査で見つけた穴と修正 (`src/logging.rs`):
//! - `redact_query` は名前を生の文字列でしか比較しておらず、`api%5Fkey=...`
//!   のように名前をパーセントエンコードすると秘匿をすり抜けて値がログに残った。
//!   `is_sensitive_query_name` が名前を復号してから比較するようにし、配列接尾辞
//!   `[]` も落とすようにした。生の `=` を持たない pair が復号後に
//!   `name=value` になる場合 (`token%3Dsecret`) も伏せる。
//!
//! CPU のみ・決定論的 (DummyModel)。`src/` の数値経路には触れない。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{
    access_log_line, is_sensitive_query_name, redact_path_and_query, redact_query,
    set_access_log_json, AppState, EngineInfo, Scheduler,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

// ---------- fixture ----------

fn state(api_key: Option<&str>) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    Arc::new(AppState {
        engine,
        info,
        api_key: api_key.map(str::to_string),
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

fn app() -> Router {
    denno_server::router(state(None))
}

fn auth_app(key: &str) -> Router {
    denno_server::router(state(Some(key)))
}

struct Resp {
    status: StatusCode,
    headers: HeaderMap,
    body: String,
}

async fn send(app: &Router, req: Request<Body>) -> Resp {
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

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

fn post_json(uri: &str, body: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// 時刻・乱数 ID・実測時間などの「リクエストごとに変わる」キーを落とす。
/// これらを除いた残りが完全一致することを「挙動が変わらない」の証拠にする。
fn strip_volatile(v: &mut Value) {
    const VOLATILE: &[&str] = &[
        "id",
        "created",
        "created_at",
        "modified_at",
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
        "pending",
        "in_flight",
        "aborts",
        "ts_ms",
        "latency_ms",
        "duration_ms",
        "request_id",
    ];
    match v {
        Value::Object(map) => {
            for k in VOLATILE {
                map.remove(*k);
            }
            for (_, child) in map.iter_mut() {
                strip_volatile(child);
            }
        }
        Value::Array(items) => {
            for child in items.iter_mut() {
                strip_volatile(child);
            }
        }
        _ => {}
    }
}

/// クエリを付けたリクエストが、付けないリクエストと同じ応答になることを確かめる。
///
/// アプリは呼び出しごとに作り直す (KV prefix cache の状態を揃える。
/// 2 本目がキャッシュヒットすると `usage.cache_read_input_tokens` だけが
/// 変わり、クエリのせいと誤認するため)。
async fn assert_same_response(
    make_app: impl Fn() -> Router,
    make: impl Fn(&str) -> Request<Body>,
    base_uri: &str,
    noise: &str,
) {
    let base = send(&make_app(), make(base_uri)).await;
    let with = send(&make_app(), make(&format!("{base_uri}?{noise}"))).await;
    assert_eq!(
        base.status, with.status,
        "{base_uri} にクエリ {noise} を付けたら状態コードが変わった"
    );
    // `Allow` などのヘッダもクエリで変わらない。
    for h in [
        "allow",
        "content-type",
        "cache-control",
        "x-content-type-options",
    ] {
        assert_eq!(
            base.headers.get(h),
            with.headers.get(h),
            "{base_uri} のヘッダ {h} がクエリで変わった"
        );
    }
    // クエリの値が応答へ反射していない (エラー封筒を含む)。
    for marker in noise
        .split('&')
        .filter_map(|p| p.split_once('='))
        .map(|(_, v)| v)
    {
        if !marker.is_empty() {
            assert!(
                !with.body.contains(marker),
                "{base_uri} の応答にクエリ値 {marker} が漏れた: {}",
                with.body
            );
        }
    }
    // 本文: 揮発キーを除いて一致。
    if let (Ok(mut a), Ok(mut b)) = (
        serde_json::from_str::<Value>(&base.body),
        serde_json::from_str::<Value>(&with.body),
    ) {
        strip_volatile(&mut a);
        strip_volatile(&mut b);
        assert_eq!(a, b, "{base_uri} の本文がクエリ {noise} で変わった");
    } else {
        assert_eq!(
            base.body, with.body,
            "{base_uri} の本文がクエリ {noise} で変わった"
        );
    }
}

/// 未知パラメータの代表例。値はカナリアにして、反射検査に使う。
const NOISE: &str =
    "noise3321=CANARY_NOISE_3321&utm_source=CANARY_UTM_3321&empty=&dup=CANARY_DUP_A_3321&dup=CANARY_DUP_B_3321";

// ---------- 1. 未知クエリは GET の挙動を変えない ----------

#[tokio::test]
async fn unknown_query_params_do_not_change_get_responses() {
    let _gate = gate();
    for path in [
        "/health",
        "/ready",
        "/v1/models",
        "/v1/models/denno-test",
        "/api/tags",
        "/api/version",
    ] {
        assert_same_response(app, get, path, NOISE).await;
    }
}

// ---------- 2. 未知クエリは POST の挙動を変えない ----------

fn post_bodies() -> Vec<(&'static str, Value)> {
    vec![
        (
            "/v1/messages",
            json!({
                "model": "denno-test",
                "max_tokens": 4,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hello 3321"}]
            }),
        ),
        (
            "/v1/messages/count_tokens",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "hello 3321"}]
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "denno-test",
                "max_tokens": 4,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hello 3321"}]
            }),
        ),
        (
            "/v1/completions",
            json!({
                "model": "denno-test",
                "prompt": "t0 t1 t2",
                "max_tokens": 4,
                "temperature": 0.0
            }),
        ),
        (
            "/api/chat",
            json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "hello 3321"}],
                "stream": false,
                "options": {"temperature": 0, "num_predict": 4}
            }),
        ),
        (
            "/api/generate",
            json!({
                "model": "denno-test",
                "prompt": "hello 3321",
                "stream": false,
                "options": {"temperature": 0, "num_predict": 4}
            }),
        ),
    ]
}

#[tokio::test]
async fn unknown_query_params_do_not_change_post_responses() {
    let _gate = gate();
    for (path, body) in post_bodies() {
        let make = |uri: &str| post_json(uri, &body);
        assert_same_response(app, make, path, NOISE).await;
    }
}

// ---------- 3. クエリの api_key は認証に使われない ----------

const SERVER_KEY: &str = "sk-332...c0de";

#[tokio::test]
async fn api_key_query_never_authenticates() {
    let _gate = gate();
    let app = auth_app(SERVER_KEY);
    // ヘッダ無し・クエリだけ → 401 (クエリは認証情報として読まれない)。
    let r = send(
        &app,
        get(&format!(
            "/v1/models?api_key={SERVER_KEY}&token={SERVER_KEY}"
        )),
    )
    .await;
    assert_eq!(
        r.status,
        StatusCode::UNAUTHORIZED,
        "クエリの api_key で認証できた"
    );
    assert!(
        !r.body.contains(SERVER_KEY),
        "401 本文にキーが漏れた: {}",
        r.body
    );

    let r = send(
        &app,
        post_json(
            &format!("/v1/messages?api_key={SERVER_KEY}"),
            &post_bodies()[0].1,
        ),
    )
    .await;
    assert_eq!(
        r.status,
        StatusCode::UNAUTHORIZED,
        "POST でもクエリ認証が通った"
    );
    assert!(
        !r.body.contains(SERVER_KEY),
        "401 本文にキーが漏れた: {}",
        r.body
    );

    // 対照: 正しいヘッダなら通る (401 の原因がクエリ無視であることの確認)。
    let mut req = get("/v1/models");
    req.headers_mut()
        .insert("x-api-key", SERVER_KEY.parse().unwrap());
    assert_eq!(send(&app, req).await.status, StatusCode::OK);
}

// ---------- 4. 秘匿対象キーの判定 (単体) ----------

#[test]
fn sensitive_name_detection_survives_encoding_and_array_syntax() {
    for name in [
        "api_key",
        "API_KEY",
        "api%5Fkey",
        "api%5fkey",
        "%61pi_key",
        "token",
        "Token",
        "%74oken",
        "secret",
        "key",
        "password",
        "token[]",
        "api_key[]",
        "token%5B%5D",
    ] {
        assert!(is_sensitive_query_name(name), "{name} が秘匿対象でない");
    }
    for name in [
        "",
        "tokens",
        "monkey",
        "keyboard",
        "tokenizer",
        "my_token",
        "secretary",
        "passwords",
        "api_keys",
        " api_key",
        "api_key ",
        "%6donkey",
        "keys",
    ] {
        assert!(
            !is_sensitive_query_name(name),
            "{name} を秘匿対象にしてしまった"
        );
    }
}

#[test]
fn redact_query_hides_values_for_encoded_and_array_forms() {
    let cases = [
        ("api_key=sk-1&limit=2", "api_key=REDACTED&limit=2"),
        ("token=a&token=b", "token=REDACTED&token=REDACTED"),
        ("api%5Fkey=sk-1", "api%5Fkey=REDACTED"),
        ("%74oken=secret-value", "%74oken=REDACTED"),
        ("token[]=a&token[]=b", "token[]=REDACTED&token[]=REDACTED"),
        ("token%3Dsecret", "token=REDACTED"),
        ("key=&password=", "key=REDACTED&password=REDACTED"),
        // 非機密は 1 文字も変えない (エンコードもそのまま)
        ("monkey=1&limit=2", "monkey=1&limit=2"),
        ("%6donkey=1", "%6donkey=1"),
        ("no-equals", "no-equals"),
        ("a=b=c", "a=b=c"),
        ("", ""),
    ];
    for (input, expected) in cases {
        assert_eq!(redact_query(input), expected, "入力 {input:?}");
    }
    // 冪等
    for input in ["api%5Fkey=sk-1", "token%3Dsecret", "token[]=a"] {
        let once = redact_query(input);
        assert_eq!(redact_query(&once), once, "冪等でない: {input:?}");
    }
    // パス側は無加工、クエリだけ伏せる
    assert_eq!(
        redact_path_and_query("/v1/models/denno-test?api%5Fkey=sk-1&mode=fast"),
        "/v1/models/denno-test?api%5Fkey=REDACTED&mode=fast"
    );
}

// ---------- 5. アクセスログ (JSON 行) の秘匿 ----------

#[test]
fn access_log_line_redacts_every_sensitive_query_key() {
    const VALUES: [&str; 7] = [
        "CANARY_APIKEY_3321",
        "CANARY_TOKEN_3321",
        "CANARY_SECRET_3321",
        "CANARY_KEY_3321",
        "CANARY_PASSWORD_3321",
        "CANARY_ENC_APIKEY_3321",
        "CANARY_ENC_TOKEN_3321",
    ];
    let path = format!(
        "/v1/models?api_key={}&token={}&secret={}&key={}&password={}&api%5Fkey={}&%74oken={}&mode=fast",
        VALUES[0], VALUES[1], VALUES[2], VALUES[3], VALUES[4], VALUES[5], VALUES[6]
    );
    let line = access_log_line("GET", &path, 200, 1.0, "req-3321");
    for v in VALUES {
        assert!(
            !line.contains(v),
            "クエリ値 {v} がアクセスログに漏れた: {line}"
        );
    }
    let parsed: Value = serde_json::from_str(&line).unwrap();
    let logged = parsed["path"].as_str().unwrap();
    assert!(logged.contains("api_key=REDACTED"), "{logged}");
    assert!(logged.contains("token=REDACTED"), "{logged}");
    assert!(logged.contains("secret=REDACTED"), "{logged}");
    assert!(logged.contains("key=REDACTED"), "{logged}");
    assert!(logged.contains("password=REDACTED"), "{logged}");
    assert!(logged.contains("api%5Fkey=REDACTED"), "{logged}");
    assert!(logged.contains("%74oken=REDACTED"), "{logged}");
    assert!(
        logged.contains("mode=fast"),
        "非機密パラメータが消えた: {logged}"
    );
}

// ---------- 6. ルータ経由のテキストログ ----------

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Capture {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).to_string()
    }
    fn clear(&self) {
        self.0.lock().unwrap().clear();
    }
}

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
    type Writer = Capture;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

static CAPTURE: OnceLock<Capture> = OnceLock::new();

/// このバイナリ専用のグローバル subscriber。ログは同期で Capture へ書かれる。
fn capture() -> &'static Capture {
    CAPTURE.get_or_init(|| {
        let cap = Capture::default();
        tracing_subscriber::fmt()
            .with_writer(cap.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .init();
        cap
    })
}

/// アクセスログ形式とログの捕獲先はプロセス全体の static。リクエストを投げる
/// テストは全部このロックで直列化する (並列に走ると、あるテストの JSON ログ行が
/// 別のテストの捕獲バッファに混ざり、`path` の照合が別リクエストを拾う)。
///
/// ロックを取るときに必ず [`capture`] を初期化する。tracing の callsite は
/// プロセスで最初に踏んだときの subscriber で有効/無効が固定されるため、
/// 「誰かがリクエストを投げた後で」subscriber を入れるとログが 1 行も出ない。
static TEST_GATE: Mutex<()> = Mutex::new(());

fn gate() -> MutexGuard<'static, ()> {
    let g = TEST_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let _ = capture();
    g
}

#[tokio::test]
async fn router_text_log_redacts_query_secrets_on_success_and_404() {
    let _gate = gate();
    let cap = capture();
    set_access_log_json(false);
    let app = app();

    const API: &str = "CANARY_TXT_APIKEY_3321";
    const TOKEN: &str = "CANARY_TXT_TOKEN_3321";
    const PASS: &str = "CANARY_TXT_PASSWORD_3321";
    const ENC: &str = "CANARY_TXT_ENC_3321";

    cap.clear();
    let uri =
        format!("/v1/models?api_key={API}&token={TOKEN}&password={PASS}&api%5Fkey={ENC}&mode=fast");
    assert_eq!(send(&app, get(&uri)).await.status, StatusCode::OK);
    let log = cap.text();
    for v in [API, TOKEN, PASS, ENC] {
        assert!(!log.contains(v), "テキストログに {v} が漏れた:\n{log}");
    }
    assert!(
        log.contains("api_key=REDACTED"),
        "api_key が伏されていない:\n{log}"
    );
    assert!(
        log.contains("mode=fast"),
        "非機密パラメータが消えた:\n{log}"
    );

    // 404 のアクセスログも同様。エラー封筒の本文にはクエリが載らない。
    cap.clear();
    let ghost = format!("/v1/ghost-3321?token={TOKEN}&api_key={API}");
    let r = send(&app, get(&ghost)).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert!(
        !r.body.contains(TOKEN),
        "404 本文にクエリ値が漏れた: {}",
        r.body
    );
    assert!(
        !r.body.contains(API),
        "404 本文にクエリ値が漏れた: {}",
        r.body
    );
    assert!(
        r.body.contains("/v1/ghost-3321"),
        "404 にパスが無い: {}",
        r.body
    );
    let log = cap.text();
    assert!(
        !log.contains(TOKEN),
        "404 のログに {TOKEN} が漏れた:\n{log}"
    );
    assert!(!log.contains(API), "404 のログに {API} が漏れた:\n{log}");
    assert!(
        log.contains("token=REDACTED"),
        "404 のログで token が伏されていない:\n{log}"
    );
}

// ---------- 7. JSON アクセスログ + メトリクスの基数 ----------

#[tokio::test]
async fn json_log_and_metrics_never_carry_query_values() {
    let _gate = gate();
    let cap = capture();
    set_access_log_json(true);
    let app = app();

    const TOKEN: &str = "CANARY_JSON_TOKEN_3321";
    cap.clear();
    let r = send(&app, get(&format!("/v1/models?token={TOKEN}&x=1"))).await;
    assert_eq!(r.status, StatusCode::OK);

    // JSON ログ行を 1 つ取り出し、path がクエリ込みで秘匿済みであることを見る。
    let log = cap.text();
    let line = log
        .lines()
        .find(|l| l.contains("\"path\""))
        .unwrap_or_else(|| panic!("JSON アクセスログが無い:\n{log}"));
    let start = line.find('{').unwrap();
    let end = line.rfind('}').unwrap();
    let v: Value = serde_json::from_str(&line[start..=end]).expect("JSON 行が壊れている");
    assert_eq!(v["path"], "/v1/models?token=REDACTED&x=1");
    assert!(!log.contains(TOKEN), "JSON ログに {TOKEN} が漏れた:\n{log}");

    // メトリクス: クエリ値もクエリ付きラベルも現れない。
    let m = send(&app, get(&format!("/metrics?token={TOKEN}"))).await;
    assert_eq!(m.status, StatusCode::OK);
    assert!(!m.body.contains(TOKEN), "/metrics にクエリ値が漏れた");
    assert!(
        !m.body.contains("endpoint=\"/v1/models?"),
        "/metrics のラベルにクエリが入った:\n{}",
        m.body
    );
    assert!(
        m.body
            .contains("denno_http_requests_total{endpoint=\"/v1/models\""),
        "/v1/models のカウンタが無い:\n{}",
        m.body
    );

    set_access_log_json(false);
}

// ---------- 8. エラー封筒はクエリを反射しない ----------

#[tokio::test]
async fn error_envelopes_never_echo_query_params() {
    let _gate = gate();
    let app = app();
    const Q: &str = "CANARY_ERR_3321";
    let noise = format!("token={Q}&api_key={Q}&secret={Q}&noise={Q}");

    // 404 (未知ルート) / 501 (未実装の既知経路) / 405 (メソッド違い)
    let cases: Vec<Request<Body>> = vec![
        get(&format!("/v1/ghost-3321?{noise}")),
        get(&format!("/v1/embeddings?{noise}")),
        get(&format!("/v1/messages?{noise}")),
        post_json(&format!("/v1/models?{noise}"), &json!({"unexpected": true})),
    ];
    for req in cases {
        let uri = req.uri().to_string();
        let r = send(&app, req).await;
        assert!(
            r.status == StatusCode::NOT_FOUND
                || r.status == StatusCode::NOT_IMPLEMENTED
                || r.status == StatusCode::METHOD_NOT_ALLOWED,
            "{uri} の想定外の状態: {}",
            r.status
        );
        assert!(
            !r.body.contains(Q),
            "{uri} の本文にクエリ値が漏れた: {}",
            r.body
        );
        for (name, value) in r.headers.iter() {
            assert!(
                !value.to_str().unwrap_or("").contains(Q),
                "{uri} のヘッダ {name} にクエリ値が漏れた"
            );
        }
    }

    // 400 (壊れた JSON) でもクエリは反射しない。
    let r = send(
        &app,
        Request::builder()
            .method("POST")
            .uri(format!("/v1/messages?{noise}"))
            .header("content-type", "application/json")
            .body(Body::from("{not json"))
            .unwrap(),
    )
    .await;
    assert_eq!(
        r.status,
        StatusCode::BAD_REQUEST,
        "壊れた JSON が 400 でない"
    );
    assert!(
        !r.body.contains(Q),
        "400 本文にクエリ値が漏れた: {}",
        r.body
    );
}
