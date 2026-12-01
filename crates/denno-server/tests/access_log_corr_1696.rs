//! task 1696: JSON アクセスログの相関 (request_id) と秘匿の監査。
//!
//! 対象: `crates/denno-server/src/logging.rs` の `access_log_line` と、
//! `lib.rs` の `log_requests` ミドルウェア (JSON 分岐)。
//!
//! 固定する契約:
//!   1. JSON 行は必ず `request_id` / `method` / `path` / `status` /
//!      `latency_ms` / `duration_ms` / `ts_ms` の 7 フィールドちょうどで、
//!      `latency_ms` と `duration_ms` は常に有限の f64 (NaN/inf を渡しても
//!      `null` にならない)
//!   2. ミドルウェア経路で、ログ行の `request_id` は応答ヘッダ
//!      `x-request-id` と一致する (成功・エラー・生成 ID・無害化・切詰めの
//!      全経路)
//!   3. `path` はクエリ込みで、秘匿対象パラメータの値だけが `REDACTED`。
//!      ヘッダ値 (Authorization / x-api-key) は行に載らない
//!   4. JSON モードでは 1 リクエスト = 1 JSON 行 (テキスト行を混ぜない)
//!   5. ソースにデバッグ出力・LAN IP・メール・ホスト名・`/home` パスが無い
//!
//! CPU のみ・決定論的 (固定の入力と固定の期待値だけを使う)。

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::Body;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::Router;
use denno_engine::testutil::{dummy_tokenizer, DummyModel};
use denno_engine::Engine;
use denno_server::{access_log_line, AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

const LOGGING_SRC: &str = include_str!("../src/logging.rs");
const LIB_SRC: &str = include_str!("../src/lib.rs");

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

fn app() -> Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(DummyModel), tok, "denno-test", None);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    let state = Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    });
    denno_server::router(state)
}

// ---------- 1 リクエストを JSON モードで通してログを取る ----------

struct Logged {
    status: StatusCode,
    /// 応答ヘッダ `x-request-id` (無ければ None)
    header_id: Option<String>,
    log: String,
}

fn send(req: Request<Body>) -> Logged {
    let cap = Capture::default();
    let sink = cap.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || sink.clone())
        .finish();

    let _gate = json_gate();
    denno_server::set_access_log_json(true);
    let (status, header_id) = tracing::subscriber::with_default(subscriber, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let resp = app().oneshot(req).await.unwrap();
            let status = resp.status();
            let header_id = resp
                .headers()
                .get("x-request-id")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string());
            let _ = resp.into_body().collect().await;
            (status, header_id)
        })
    });
    denno_server::set_access_log_json(false);

    Logged { status, header_id, log: cap.text() }
}

/// ログから JSON オブジェクトの行だけを取り出す (`ts_ms` を持つ行)。
fn json_lines(log: &str) -> Vec<Value> {
    log.lines()
        .filter_map(|line| {
            let start = line.find('{')?;
            let end = line.rfind('}')?;
            let v: Value = serde_json::from_str(&line[start..=end]).ok()?;
            v.get("ts_ms")?;
            Some(v)
        })
        .collect()
}

/// 7 フィールドちょうど・有限 latency・指定の method/path/status を検査する。
fn assert_correlated_line(v: &Value, method: &str, path: &str, status: u16) -> String {
    let obj = v.as_object().unwrap_or_else(|| panic!("JSON がオブジェクトでない: {v}"));
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["duration_ms", "latency_ms", "method", "path", "request_id", "status", "ts_ms"],
        "JSON アクセスログのフィールド集合が変わった: {v}"
    );
    assert_eq!(v["method"], method, "method が一致しない: {v}");
    assert_eq!(v["path"], path, "path が一致しない: {v}");
    assert_eq!(v["status"], status, "status が一致しない: {v}");
    assert!(v["ts_ms"].as_u64().unwrap() > 0, "ts_ms が 0: {v}");
    let lat = v["latency_ms"]
        .as_f64()
        .unwrap_or_else(|| panic!("latency_ms が数値でない (null?): {v}"));
    assert!(lat.is_finite() && lat >= 0.0, "latency_ms が有限でない: {v}");
    let dur = v["duration_ms"]
        .as_f64()
        .unwrap_or_else(|| panic!("duration_ms が数値でない (null?): {v}"));
    assert!(dur.is_finite() && dur >= 0.0, "duration_ms が有限でない: {v}");
    assert_eq!(lat, dur, "latency_ms と duration_ms がずれた: {v}");
    let rid = v["request_id"].as_str().unwrap_or_else(|| panic!("request_id が無い: {v}"));
    assert!(!rid.is_empty(), "request_id が空: {v}");
    rid.to_string()
}

// ---------- 1. 行の形 (unit) ----------

/// 成功もエラーも、どの status でも 7 フィールドと有限 latency が揃う。
#[test]
fn line_fields_and_finite_latency_across_statuses() {
    for status in [200u16, 201, 204, 400, 401, 403, 404, 405, 413, 429, 500, 502, 503] {
        let line = access_log_line("POST", "/v1/messages", status, 1.5, "req-1696-unit");
        assert!(!line.contains('\n'), "1 行 JSON が複数行になった: {line:?}");
        let v: Value = serde_json::from_str(&line).expect("JSON として読めない");
        let rid = assert_correlated_line(&v, "POST", "/v1/messages", status);
        assert_eq!(rid, "req-1696-unit");
    }
}

/// NaN / ±inf / 負値でも `latency_ms` は `null` にならず有限の 0.0 になる。
/// (serde_json は非有限 f64 を null に落とすので、ここが無いと収集側で
/// 「latency の無い行」になる)
#[test]
fn non_finite_or_negative_latency_is_clamped_to_zero() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.000_001] {
        let line = access_log_line("GET", "/health", 200, bad, "req-1696-nonfinite");
        let v: Value = serde_json::from_str(&line).unwrap();
        for key in ["latency_ms", "duration_ms"] {
            let got = v[key].as_f64().unwrap_or_else(|| panic!("{key} が数値でない (null?): {v}"));
            assert_eq!(got, 0.0, "{key} が 0.0 に丸められていない (入力 {bad}): {v}");
        }
    }
    // 有限値は 1 bit も変わらない
    let v: Value = serde_json::from_str(&access_log_line(
        "GET",
        "/health",
        200,
        12.345_678_9,
        "req-1696-exact",
    ))
    .unwrap();
    assert_eq!(v["latency_ms"].as_f64().unwrap(), 12.345_678_9);
    assert_eq!(v["duration_ms"].as_f64().unwrap(), 12.345_678_9);
}

// ---------- 2. ミドルウェア経路: request_id の相関 ----------

/// クライアント指定の ID は、ログ行と応答ヘッダで同じ値になる。
#[test]
fn client_request_id_correlates_with_response_header() {
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-request-id", "trace-1696-abc")
        .body(Body::empty())
        .unwrap();
    let out = send(req);
    assert_eq!(out.status, StatusCode::OK);
    assert_eq!(out.header_id.as_deref(), Some("trace-1696-abc"));

    let lines = json_lines(&out.log);
    assert_eq!(lines.len(), 1, "JSON 行が 1 本でない:\n{}", out.log);
    let rid = assert_correlated_line(&lines[0], "GET", "/v1/models", 200);
    assert_eq!(rid, "trace-1696-abc", "ログと応答ヘッダの ID が相関しない:\n{}", out.log);
}

/// ヘッダが無いときは生成 ID。ログ行と応答ヘッダが同じ `req-` ID になる。
#[test]
fn generated_request_id_correlates_with_response_header() {
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();
    let out = send(req);
    assert_eq!(out.status, StatusCode::OK);

    let header = out.header_id.as_deref().expect("x-request-id が無い");
    assert!(header.starts_with("req-"), "生成 ID の形が変わった: {header}");
    assert_eq!(header.len(), "req-".len() + 12 + 8, "生成 ID の長さが変わった: {header}");

    let lines = json_lines(&out.log);
    assert_eq!(lines.len(), 1, "JSON 行が 1 本でない:\n{}", out.log);
    let rid = assert_correlated_line(&lines[0], "GET", "/v1/models", 200);
    assert_eq!(rid, header, "ログと応答ヘッダの生成 ID が相関しない:\n{}", out.log);
}

/// 無害化される ID (制御文字・非 ASCII・引用符) でも、ログと応答ヘッダは
/// 無害化後の同じ値になる。
#[test]
fn sanitized_client_id_correlates_with_response_header() {
    let raw: &[u8] = b"abc\xffdef\"ghi\tjkl";
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-request-id", HeaderValue::from_bytes(raw).unwrap())
        .body(Body::empty())
        .unwrap();
    let out = send(req);
    assert_eq!(out.status, StatusCode::OK);
    assert_eq!(out.header_id.as_deref(), Some("abcdefghijkl"));

    let lines = json_lines(&out.log);
    assert_eq!(lines.len(), 1, "JSON 行が 1 本でない:\n{}", out.log);
    let rid = assert_correlated_line(&lines[0], "GET", "/v1/models", 200);
    assert_eq!(rid, "abcdefghijkl", "無害化後の ID が相関しない:\n{}", out.log);
    assert!(!out.log.contains("abc\u{fffd}"), "生の非 ASCII がログに残った:\n{}", out.log);
}

/// 長すぎる ID は 128 byte で切られ、その切った後の値が両方に載る。
#[test]
fn truncated_client_id_correlates_with_response_header() {
    let long = "a".repeat(200);
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-request-id", long.as_str())
        .body(Body::empty())
        .unwrap();
    let out = send(req);
    assert_eq!(out.status, StatusCode::OK);
    let header = out.header_id.as_deref().expect("x-request-id が無い");
    assert_eq!(header.len(), 128, "切詰め長が変わった: {}", header.len());

    let lines = json_lines(&out.log);
    assert_eq!(lines.len(), 1, "JSON 行が 1 本でない:\n{}", out.log);
    let rid = assert_correlated_line(&lines[0], "GET", "/v1/models", 200);
    assert_eq!(rid, header, "切詰め後の ID が相関しない:\n{}", out.log);
}

// ---------- 3. ミドルウェア経路: エラー応答でも同じ契約 ----------

/// 404 / 405 / 400 のエラー経路でも 1 行 JSON が出て、request_id が
/// 応答ヘッダと一致し、latency が有限であること。
#[test]
fn error_paths_emit_full_correlated_line() {
    let cases: Vec<(&str, &str, Request<Body>, StatusCode)> = vec![
        (
            "unknown route",
            "/v1/does-not-exist-1696",
            Request::builder()
                .method("GET")
                .uri("/v1/does-not-exist-1696")
                .header("x-request-id", "err-1696-404")
                .body(Body::empty())
                .unwrap(),
            StatusCode::NOT_FOUND,
        ),
        (
            "method not allowed",
            "/v1/models",
            Request::builder()
                .method("DELETE")
                .uri("/v1/models")
                .header("x-request-id", "err-1696-405")
                .body(Body::empty())
                .unwrap(),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            "malformed json body",
            "/v1/messages",
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-request-id", "err-1696-400")
                .body(Body::from("{\"model\": \"denno-test\", \"max_tokens\": "))
                .unwrap(),
            StatusCode::BAD_REQUEST,
        ),
    ];

    for (what, path, req, expected) in cases {
        let out = send(req);
        assert_eq!(out.status, expected, "{what}: status が変わった");
        let lines = json_lines(&out.log);
        assert_eq!(lines.len(), 1, "{what}: JSON 行が 1 本でない:\n{}", out.log);
        let rid = assert_correlated_line(&lines[0], if what == "method not allowed" { "DELETE" } else if what == "malformed json body" { "POST" } else { "GET" }, path, expected.as_u16());
        assert_eq!(
            Some(rid.as_str()),
            out.header_id.as_deref(),
            "{what}: ログと応答ヘッダの ID が相関しない:\n{}",
            out.log
        );
        assert!(!out.log.contains("rid="), "{what}: JSON モードでテキスト行が出た:\n{}", out.log);
    }
}

// ---------- 4. 秘匿 (クエリとヘッダ) ----------

/// クエリの API キーと Authorization / x-api-key ヘッダの値がログに
/// 一切現れず、path は秘匿済みで残る。request_id の相関は保たれる。
#[test]
fn secret_values_never_appear_and_correlation_survives() {
    const SECRET: &str = "sk-1696-TOPSECRET";
    let uri = format!("/v1/models?api_key={SECRET}&limit=2");
    let req = Request::builder()
        .method("GET")
        .uri(&uri)
        .header("authorization", format!("Bearer {SECRET}"))
        .header("x-api-key", SECRET)
        .header("x-request-id", "sec-1696-corr")
        .body(Body::empty())
        .unwrap();
    let out = send(req);
    assert_eq!(out.status, StatusCode::OK);

    assert!(!out.log.contains(SECRET), "秘密がアクセスログに漏れた:\n{}", out.log);
    let lines = json_lines(&out.log);
    assert_eq!(lines.len(), 1, "JSON 行が 1 本でない:\n{}", out.log);
    let logged_path = "/v1/models?api_key=REDACTED&limit=2".to_string();
    let rid = assert_correlated_line(&lines[0], "GET", &logged_path, 200);
    assert_eq!(rid, "sec-1696-corr");
    assert_eq!(out.header_id.as_deref(), Some("sec-1696-corr"));
    // ヘッダ値は独立フィールドとしても載らない
    let obj = lines[0].as_object().unwrap();
    for k in ["authorization", "x-api-key", "headers", "api_key", "ip", "remote_addr", "user_agent"] {
        assert!(!obj.contains_key(k), "余計なフィールド {k} が載った: {}", lines[0]);
    }
}

// ---------- 5. 1 リクエスト 1 行 ----------

/// JSON モードでは 1 リクエストにつき JSON 行がちょうど 1 本。
/// (テキスト形式の `-> status rid=` 行を混ぜない)
#[test]
fn exactly_one_json_line_per_request() {
    for (uri, method) in [("/v1/models", "GET"), ("/health", "GET"), ("/v1/nope-1696", "GET")] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        let out = send(req);
        let lines = json_lines(&out.log);
        assert_eq!(lines.len(), 1, "{uri}: JSON 行が 1 本でない:\n{}", out.log);
        assert_eq!(out.log.matches("\"ts_ms\":").count(), 1, "{uri}: ts_ms が複数:\n{}", out.log);
        assert!(!out.log.contains("rid="), "{uri}: テキスト行が混ざった:\n{}", out.log);
    }
}

// ---------- 6. ソース監査 (デバッグ出力・環境依存文字列) ----------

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

/// ログ実装とミドルウェアのソースに、デバッグ出力・LAN IP・メール・
/// ホスト名・`/home` パスが無いこと。JSON 分岐が秘匿済みパスと
/// 相関済み request_id を渡していることも固定する。
#[test]
fn source_is_free_of_debug_prints_and_env_identifiers() {
    // logging.rs はログ実装そのもの。全行を対象にする。
    for &forbidden in DEBUG_AND_ENV_NEEDLES {
        assert!(!LOGGING_SRC.contains(forbidden), "logging.rs に {forbidden:?} が残っている");
    }
    // メールアドレス風の記号 (0x40) は実行時に組み立てて探す。
    let at = 0x40u8 as char;
    assert!(!LOGGING_SRC.contains(at), "logging.rs にメールアドレス風の記述が残っている");

    // lib.rs 全体には CORS 許可リストのループバック表記が正当に存在するので、
    // アクセスログを出す `log_requests` 本体だけを対象にする。
    let start = LIB_SRC.find("async fn log_requests(").expect("log_requests が無い");
    let end = LIB_SRC[start..]
        .find("// ---------- task 911")
        .map(|i| start + i)
        .unwrap_or(LIB_SRC.len());
    let body = &LIB_SRC[start..end];
    for &forbidden in DEBUG_AND_ENV_NEEDLES {
        assert!(!body.contains(forbidden), "log_requests に {forbidden:?} が残っている");
    }
    assert!(!body.contains(at), "log_requests にメールアドレス風の記述が残っている");

    // ミドルウェアは秘匿済みパスと相関済み ID を access_log_line へ渡す。
    assert!(
        LIB_SRC.contains("let log_path = logging::redact_path_and_query(&path);"),
        "log_requests がパスを秘匿していない"
    );
    let idx = body.find("logging::access_log_line(").expect("JSON 分岐が無い");
    let call = &body[idx..(idx + 400).min(body.len())];
    for needle in ["&method", "&log_path", "status.as_u16()", "&request_id"] {
        assert!(call.contains(needle), "access_log_line の引数に {needle} が無い: {call}");
    }
    assert!(
        !call.contains("req.uri()"),
        "生の URI をそのままログへ渡している: {call}"
    );
}
