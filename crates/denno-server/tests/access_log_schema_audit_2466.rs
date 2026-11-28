//! task 2466: JSON アクセスログのフィールドスキーマと秘匿ゼロの横断監査。
//!
//! 対象: `crates/denno-server/src/logging.rs` の `access_log_line` と、
//! `crates/denno-server/src/lib.rs` の `log_requests` ミドルウェア (JSON 分岐)。
//!
//! 200 / 400 / 401 / 404 / 405 / 413 / 429 / 503 の全応答について次を固定する:
//!   1. ログは 1 リクエスト = 1 行で、その行から取り出した JSON が妥当
//!      (パースでき、行内に生の改行・制御文字が無い)
//!   2. フィールド集合は `ts_ms` / `method` / `path` / `status` /
//!      `latency_ms` / `duration_ms` / `request_id` の 7 個ちょうど
//!   3. `latency_ms` と `duration_ms` は常に有限・非負・同値
//!   4. クエリの秘密値とヘッダの秘密値はログに一切現れず、`path` は
//!      `REDACTED` に置換されている
//!
//! CPU のみ・固定入力のみ (実時間の計測値は使わない)。

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::ratelimit::{RateLimitConfig, RateLimiter};
use denno_server::{access_log_line, AppState, CorsConfig, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const LOGGING_SRC: &str = include_str!("../src/logging.rs");
const LIB_SRC: &str = include_str!("../src/lib.rs");

/// 7 フィールドの正準集合 (ソート済み)。
const FIELD_SET: [&str; 7] = [
    "duration_ms",
    "latency_ms",
    "method",
    "path",
    "request_id",
    "status",
    "ts_ms",
];

/// ログに決して現れてはいけない秘密値。
const SECRET: &str = "sk-2466-SECRET-value";

/// アクセスログの JSON ゲートはプロセス全体の static。並列実行で
/// 互いに閉じてしまわないよう、切り替えるテストはこのロックを取る。
static JSON_GATE: Mutex<()> = Mutex::new(());

fn json_gate() -> MutexGuard<'static, ()> {
    JSON_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------- テスト用シンク ----------

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Capture {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).to_string()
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

// ---------- アプリ生成 ----------

fn state(api_key: Option<&str>, ready: bool) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = if ready {
        Scheduler::spawn(engine.clone(), 8)
    } else {
        Scheduler::spawn_not_ready(engine.clone(), 8)
    };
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

/// 既定構成 (認証なし・レート制限なし・既定のボディ上限)。
fn app() -> Router {
    denno_server::router(state(None, true))
}

/// ボディ上限を明示した構成。
fn app_with_body_limit(max_body_bytes: usize) -> Router {
    denno_server::router_with_body_limit(
        state(None, true),
        CorsConfig::default(),
        RateLimiter::disabled(),
        max_body_bytes,
    )
}

/// レート制限を明示した構成。
fn app_with_rate_limit(rpm: u32, burst: u32) -> Router {
    denno_server::router_with_rate_limit(
        state(None, true),
        CorsConfig::default(),
        RateLimiter::from_config(RateLimitConfig::new(rpm, Some(burst))),
    )
}

// ---------- 1 リクエストを通してログを取る ----------

struct Logged {
    status: StatusCode,
    log: String,
}

fn send(app: Router, req: Request<Body>) -> Logged {
    let cap = Capture::default();
    let sink = cap.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || sink.clone())
        .finish();

    let _gate = json_gate();
    denno_server::set_access_log_json(true);
    let status = tracing::subscriber::with_default(subscriber, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let resp = app.oneshot(req).await.unwrap();
            let status = resp.status();
            let _ = resp.into_body().collect().await;
            status
        })
    });
    denno_server::set_access_log_json(false);

    Logged {
        status,
        log: cap.text(),
    }
}

// ---------- 行の検証 ----------

/// ログからアクセスログの JSON 行をちょうど 1 本取り出す。
/// 1 行であること・行内に生の制御文字が無いことも同時に検査する。
fn single_json_line(log: &str) -> Value {
    let hits: Vec<&str> = log.lines().filter(|l| l.contains("\"ts_ms\"")).collect();
    assert_eq!(hits.len(), 1, "JSON 行が 1 本でない:\n{log}");
    let line = hits[0];
    let start = line.find('{').expect("JSON の開始が無い");
    let end = line.rfind('}').expect("JSON の終了が無い");
    let body = &line[start..=end];
    assert!(
        body.chars()
            .all(|c| c != '\n' && c != '\r' && (c as u32) >= 0x20),
        "JSON 行に生の制御文字が混ざった: {body:?}"
    );
    assert!(
        line[end + 1..].trim().is_empty(),
        "JSON の後に余計な文字がある: {line:?}"
    );
    serde_json::from_str(body).unwrap_or_else(|e| panic!("JSON として読めない ({e}): {body:?}"))
}

/// 7 フィールドちょうど・有限 latency・指定の method/path/status を検査する。
fn assert_schema(v: &Value, method: &str, path: &str, status: u16) {
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("JSON がオブジェクトでない: {v}"));
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, FIELD_SET, "フィールド集合が変わった: {v}");
    assert_eq!(v["method"], method, "method が一致しない: {v}");
    assert_eq!(v["path"], path, "path が一致しない: {v}");
    assert_eq!(v["status"], status, "status が一致しない: {v}");
    assert!(
        v["ts_ms"].as_u64().expect("ts_ms が u64 でない") > 0,
        "ts_ms が 0: {v}"
    );
    let lat = v["latency_ms"]
        .as_f64()
        .unwrap_or_else(|| panic!("latency_ms が数値でない (null?): {v}"));
    assert!(
        lat.is_finite() && lat >= 0.0,
        "latency_ms が有限・非負でない: {v}"
    );
    let dur = v["duration_ms"]
        .as_f64()
        .unwrap_or_else(|| panic!("duration_ms が数値でない (null?): {v}"));
    assert!(
        dur.is_finite() && dur >= 0.0,
        "duration_ms が有限・非負でない: {v}"
    );
    assert_eq!(lat, dur, "latency_ms と duration_ms がずれた: {v}");
    let rid = v["request_id"]
        .as_str()
        .unwrap_or_else(|| panic!("request_id が無い: {v}"));
    assert!(!rid.is_empty(), "request_id が空: {v}");
}

/// 1 ケースを実行し、スキーマ・1 行性・秘匿をまとめて検査する。
fn audit_case(app: Router, req: Request<Body>, method: &str, path: &str, status: u16) {
    let out = send(app, req);
    assert_eq!(
        out.status.as_u16(),
        status,
        "status が期待と違う:\n{}",
        out.log
    );
    let v = single_json_line(&out.log);
    assert_schema(&v, method, path, status);
    assert!(
        !out.log.contains(SECRET),
        "秘密値がアクセスログに漏れた (status {status}):\n{}",
        out.log
    );
    let logged_path = v["path"].as_str().unwrap();
    if logged_path.contains('?') {
        assert!(
            logged_path.contains("REDACTED"),
            "秘匿対象の値が REDACTED になっていない: {logged_path}"
        );
    }
}

// ---------- リクエスト生成 ----------

fn get_with_secret(uri: &str, rid: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-api-key", SECRET)
        .header("x-request-id", rid)
        .body(Body::empty())
        .unwrap()
}

fn generation_with_secret(rid: &str) -> Request<Body> {
    let body = json!({
        "model": "denno-test",
        "max_tokens": 2,
        "messages": [{"role": "user", "content": "t0"}],
    });
    Request::builder()
        .method("POST")
        .uri(format!("/v1/messages?api_key={SECRET}&limit=2"))
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-api-key", SECRET)
        .header("x-request-id", rid)
        .body(Body::from(body.to_string()))
        .unwrap()
}

// ---------- 1. 単体: 行の形 (8 status) ----------

/// `access_log_line` が 200/400/401/404/405/413/429/503 のいずれでも
/// 1 行 JSON・7 フィールド・有限 latency を満たす。
#[test]
fn unit_line_schema_across_all_statuses() {
    for status in [200u16, 400, 401, 404, 405, 413, 429, 503] {
        let line = access_log_line(
            "POST",
            "/v1/messages?api_key=REDACTED",
            status,
            2.5,
            "req-2466-unit",
        );
        assert!(!line.contains('\n'), "1 行 JSON が複数行になった: {line:?}");
        let v: Value = serde_json::from_str(&line).expect("JSON として読めない");
        assert_schema(&v, "POST", "/v1/messages?api_key=REDACTED", status);
        assert_eq!(v["request_id"], "req-2466-unit");
    }
}

/// 非有限・負の latency は 0.0 に丸められ、`null` にならない (8 status 全部)。
#[test]
fn unit_non_finite_latency_never_becomes_null() {
    for status in [200u16, 400, 401, 404, 405, 413, 429, 503] {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let v: Value = serde_json::from_str(&access_log_line(
                "GET",
                "/health",
                status,
                bad,
                "req-2466-nf",
            ))
            .unwrap();
            for key in ["latency_ms", "duration_ms"] {
                let got = v[key].as_f64().unwrap_or_else(|| {
                    panic!("{key} が null になった (status {status}, 入力 {bad})")
                });
                assert_eq!(got, 0.0, "{key} が 0.0 に丸められていない: {v}");
            }
        }
    }
}

// ---------- 2. ミドルウェア経路: 200 ----------

#[test]
fn status_200_has_full_schema_and_no_secret() {
    let req = get_with_secret("/v1/models?token=abc&limit=2", "req-2466-200");
    // token の値は REDACTED、limit はそのまま。
    audit_case(app(), req, "GET", "/v1/models?token=REDACTED&limit=2", 200);
}

// ---------- 3. 400 ----------

#[test]
fn status_400_has_full_schema_and_no_secret() {
    let req = Request::builder()
        .method("POST")
        .uri(format!("/v1/messages?secret={SECRET}"))
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-request-id", "req-2466-400")
        .body(Body::from("{\"model\": \"denno-test\", \"max_tokens\": "))
        .unwrap();
    audit_case(app(), req, "POST", "/v1/messages?secret=REDACTED", 400);
}

// ---------- 4. 401 ----------

#[test]
fn status_401_has_full_schema_and_no_secret() {
    // api_key を要求するサーバに、秘密入りの不一致キーを送る。
    let req = Request::builder()
        .method("GET")
        .uri(format!("/v1/models?api_key={SECRET}"))
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-api-key", SECRET)
        .header("x-request-id", "req-2466-401")
        .body(Body::empty())
        .unwrap();
    audit_case(
        denno_server::router(state(Some("expected-2466-key"), true)),
        req,
        "GET",
        "/v1/models?api_key=REDACTED",
        401,
    );
}

// ---------- 5. 404 ----------

#[test]
fn status_404_has_full_schema_and_no_secret() {
    let req = get_with_secret("/v1/does-not-exist-2466?key=abc", "req-2466-404");
    audit_case(
        app(),
        req,
        "GET",
        "/v1/does-not-exist-2466?key=REDACTED",
        404,
    );
}

// ---------- 6. 405 ----------

#[test]
fn status_405_has_full_schema_and_no_secret() {
    let req = Request::builder()
        .method("DELETE")
        .uri(format!("/v1/models?apikey={SECRET}"))
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-request-id", "req-2466-405")
        .body(Body::empty())
        .unwrap();
    audit_case(app(), req, "DELETE", "/v1/models?apikey=REDACTED", 405);
}

// ---------- 7. 413 ----------

#[test]
fn status_413_has_full_schema_and_no_secret() {
    let limit = 1024usize;
    let mut body = json!({
        "model": "denno-test",
        "messages": [{"role": "user", "content": "t0"}],
        "max_tokens": 8,
        "metadata": {"pad": "a".repeat(8192)},
    })
    .to_string()
    .into_bytes();
    let n = body.len();
    assert!(n > limit);
    body.push(b' ');
    let req = Request::builder()
        .method("POST")
        .uri(format!("/v1/messages?token={SECRET}"))
        .header("content-type", "application/json")
        .header("content-length", n + 1)
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-request-id", "req-2466-413")
        .body(Body::from(body))
        .unwrap();
    audit_case(
        app_with_body_limit(limit),
        req,
        "POST",
        "/v1/messages?token=REDACTED",
        413,
    );
}

// ---------- 8. 429 ----------

#[test]
fn status_429_has_full_schema_and_no_secret() {
    let app = app_with_rate_limit(1, 1);
    // 1 発目でバケットを使い切る (応答自体は別テストで検証済み)。
    let first = send(app.clone(), generation_with_secret("req-2466-429-a"));
    assert_eq!(
        first.status,
        StatusCode::OK,
        "1 発目が通らない:\n{}",
        first.log
    );
    // 2 発目は 429。ここでスキーマと秘匿を検査する。
    audit_case(
        app,
        generation_with_secret("req-2466-429-b"),
        "POST",
        "/v1/messages?api_key=REDACTED&limit=2",
        429,
    );
}

// ---------- 9. 503 ----------

#[test]
fn status_503_has_full_schema_and_no_secret() {
    let st = state(None, true);
    // P817: drain 中の新規生成要求は 503 overloaded_error。決定的に踏める。
    st.scheduler.lifecycle().begin_drain();
    let app = denno_server::router_with_body_limit(
        st,
        CorsConfig::default(),
        RateLimiter::disabled(),
        denno_server::resolve_max_body_bytes(None),
    );
    audit_case(
        app,
        generation_with_secret("req-2466-503"),
        "POST",
        "/v1/messages?api_key=REDACTED&limit=2",
        503,
    );
}

// ---------- 10. ソース監査 ----------

/// ソース監査で探す文字列。リテラルをそのまま置くとこのテスト自身が
/// 「LAN IP / ホスト名 / デバッグ出力を含むファイル」になるので、断片を
/// 連結して作る (`concat!` はコンパイル時に結合される)。
const DEBUG_AND_ENV_NEEDLES: &[&str] = &[
    concat!("db", "g!"),
    concat!("eprin", "tln!"),
    concat!("prin", "tln!"),
    concat!("prin", "t!"),
    concat!("127", ".0.0.1"),
    concat!("loc", "alhost"),
    concat!("192", ".168."),
    concat!("10", ".0.2."),
    concat!("/ho", "me/"),
    concat!(".lo", "cal"),
];

/// ログ実装と `log_requests` 本体にデバッグ出力・LAN IP・メール・
/// ホスト名・`/home` パスが無いこと。
#[test]
fn source_is_free_of_debug_prints_and_env_identifiers() {
    for &forbidden in DEBUG_AND_ENV_NEEDLES {
        assert!(
            !LOGGING_SRC.contains(forbidden),
            "logging.rs に {forbidden:?} が残っている"
        );
    }
    let at = 0x40u8 as char;
    assert!(
        !LOGGING_SRC.contains(at),
        "logging.rs にメールアドレス風の記述が残っている"
    );

    let start = LIB_SRC
        .find("async fn log_requests(")
        .expect("log_requests が無い");
    let end = LIB_SRC[start..]
        .find("// ---------- task 911")
        .map(|i| start + i)
        .unwrap_or(LIB_SRC.len());
    let body = &LIB_SRC[start..end];
    for &forbidden in DEBUG_AND_ENV_NEEDLES {
        assert!(
            !body.contains(forbidden),
            "log_requests に {forbidden:?} が残っている"
        );
    }
    assert!(
        !body.contains(at),
        "log_requests にメールアドレス風の記述が残っている"
    );

    // JSON 分岐は秘匿済みパスを渡し、生の URI を渡さない。
    assert!(
        body.contains("logging::access_log_line("),
        "log_requests に JSON 分岐が無い"
    );
    assert!(
        !body.contains("logging::access_log_line(&method, &path,"),
        "秘匿前のパスをそのままログへ渡している"
    );
}
