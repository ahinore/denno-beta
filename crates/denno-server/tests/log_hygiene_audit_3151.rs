//! task 3151: denno-server の構造化ログ / tracing フィールド衛生の監査。
//!
//! 目的: 次の 4 種がログへ **そのまま** 出ないことを固定する。
//!
//! 1. `Authorization` / `x-api-key` ヘッダの値 (API キー)
//! 2. クエリ / パスに紛れた資格情報の形のトークン
//! 3. 生のプロンプト本文 (チャット / 補完のリクエストボディ)
//! 4. CRLF などの制御文字によるログ注入 (1 イベントを複数行に割る)
//!
//! 監査で見つけた穴と修正:
//! - JSON 形式のアクセスログ (`access_log_line`) は serde が制御文字を
//!   エスケープするため、制御文字を含む値でも 1 行のまま (生バイトは出ない)。
//! - 一方テキスト形式のアクセスログ (`log_requests`) はパスを素で出していた。
//!   パスに制御文字が入るとログ行が割れ得るため、`logging::sanitize_log_field`
//!   を追加し、テキスト形式のパスと、`chat failed` のエラー詳細 (エンジン原文)
//!   に適用した。通常の識別子は 1 文字も変えない。
//!
//! ログの捕捉はグローバル subscriber 1 個 (このテストバイナリ専用)。scheduler は
//! 別スレッドで動くため thread-local の `with_default` では届かない。

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_EOS};
use denno_engine::Engine;
use denno_server::{
    access_log_line, redact_path_and_query, sanitize_log_field, set_access_log_json, AppState,
    EngineInfo, Scheduler,
};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

// ---------- ログ捕捉 (このバイナリ専用のグローバル subscriber) ----------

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

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
    type Writer = Capture;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

static CAPTURE: OnceLock<Capture> = OnceLock::new();

/// グローバル subscriber を一度だけ立て、その出力先を返す。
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

/// アクセスログ形式 (JSON / text) はプロセス全体の static。切り替えるテストは
/// このロックを取る (並列実行でも互いに干渉しない)。
static FORMAT_GATE: Mutex<()> = Mutex::new(());

fn format_gate() -> MutexGuard<'static, ()> {
    FORMAT_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------- ルータ構築 ----------

fn app_with(model: Box<dyn Model>) -> axum::Router {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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

fn chat_body(content: &str) -> String {
    serde_json::json!({
        "model": "denno-test",
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": content}]
    })
    .to_string()
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(fut)
}

// ---------- 1. sanitize_log_field 単体 ----------

/// CR / LF / TAB / NUL / DEL が可視エスケープになり、生の制御文字は残らない。
#[test]
fn sanitize_log_field_escapes_all_control_chars() {
    let raw = "a\r\nb\tc\u{0}d\u{7f}e";
    let out = sanitize_log_field(raw);
    assert_eq!(out, "a\\r\\nb\\tc\\u{0}d\\u{7f}e", "エスケープ形が違う: {out:?}");
    for bad in ['\r', '\n', '\t', '\u{0}', '\u{7f}'] {
        assert!(!out.contains(bad), "生の制御文字 {bad:?} が残った: {out:?}");
    }
    // 印字可能な文字は 1 文字も変えない
    assert_eq!(
        sanitize_log_field("/v1/messages?limit=3&mode=fast"),
        "/v1/messages?limit=3&mode=fast"
    );
    // 冪等 (2 回かけても結果が変わらない)
    assert_eq!(sanitize_log_field(&out), out);
}

// ---------- 2. JSON アクセスログ行 ----------

/// パス / method / request_id に CRLF を混ぜても、JSON 行には生の制御バイトが
/// 出ない (serde が `\r` / `\n` へエスケープする = 1 行のまま)。往復では元の値に
/// 戻る (既存の `access_log_line` 契約を壊さない)。
#[test]
fn access_log_line_never_emits_raw_crlf() {
    let method = "POST\r\nX-Injected: 1";
    let path = "/v1/messages?note=ok\r\nFAKE-ACCESS-3151";
    let request_id = "req-3151\r\nFAKE-RID";
    let line = access_log_line(method, path, 200, 1.0, request_id);
    // 生の制御バイトが 1 個も無い (改行注入できない)。
    assert!(!line.contains('\n'), "生の LF が残った: {line:?}");
    assert!(!line.contains('\r'), "生の CR が残った: {line:?}");
    for (i, b) in line.bytes().enumerate() {
        assert!(b >= 0x20, "生の制御バイト 0x{b:02x} が offset {i} に残った: {line:?}");
    }
    let v: Value = serde_json::from_str(&line).expect("JSON として読めない");
    // 往復: エスケープは可逆で、値を黙って捨てていない。
    assert_eq!(v["method"], method);
    assert_eq!(v["path"], path);
    assert_eq!(v["request_id"], request_id);
}

/// クエリの秘匿対象値と、パスセグメントに紛れた資格情報トークンを伏せる。
#[test]
fn access_log_line_redacts_secrets_and_credential_tokens() {
    const Q_TOKEN: &str = "SECRETTOKEN3151";
    const PATH_TOKEN: &str = "sk-live-ABCDEFGH1234";
    let path = format!("/v1/models/{PATH_TOKEN}?token={Q_TOKEN}&limit=2");
    let line = access_log_line("GET", &path, 200, 2.0, "req-3151-redact");
    assert!(!line.contains(Q_TOKEN), "クエリの秘匿値が漏れた: {line}");
    assert!(!line.contains(PATH_TOKEN), "資格情報トークンが漏れた: {line}");
    let v: Value = serde_json::from_str(&line).unwrap();
    let logged = v["path"].as_str().unwrap();
    assert!(logged.contains("token=REDACTED"), "token が伏されていない: {logged}");
    assert!(logged.contains("limit=2"), "非機密パラメータが消えた: {logged}");
    // 通常のパスは無加工 (既存契約の回帰)
    assert_eq!(redact_path_and_query("/v1/messages?beta=true"), "/v1/messages?beta=true");
}

// ---------- 3. テキスト形式のミドルウェア経路 ----------

/// 実際のルータ + `log_requests` を通し、ヘッダの API キーがログに出ず、
/// パーセントエンコードされた CRLF が復号・注入されないことを固定する。
#[test]
fn text_access_log_hides_headers_and_does_not_decode_crlf() {
    let _gate = format_gate();
    let cap = capture();
    set_access_log_json(false);

    const HDR_AUTH: &str = "Bearer sk-live-HDRAUTH3151";
    const HDR_KEY: &str = "sk-live-HDRKEY3151";
    const Q_TOKEN: &str = "SECRETQUERY3151";

    // 非機密パラメータにパーセントエンコードした CRLF を入れる。
    let uri = format!("/v1/models?note=%0d%0aFAKE-TEXT-3151&token={Q_TOKEN}");
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .header("authorization", HDR_AUTH)
        .header("x-api-key", HDR_KEY)
        .body(Body::empty())
        .unwrap();

    let status = block_on(app_with(Box::new(denno_engine::testutil::DummyModel)).oneshot(req))
        .unwrap()
        .status();
    assert_eq!(status, StatusCode::OK, "ルータ経由のリクエストが失敗した");

    let log = cap.text();
    for leaked in [HDR_AUTH, HDR_KEY, Q_TOKEN, "sk-live-HDRAUTH3151", "sk-live-HDRKEY3151"] {
        assert!(!log.contains(leaked), "秘密 {leaked} がテキストログに漏れた:\n{log}");
    }
    // パーセントエンコードは復号されない (生の CR を作らない)
    assert!(log.contains("note=%0d%0aFAKE-TEXT-3151"), "エンコード済みパスが変わった:\n{log}");
    assert!(!log.contains('\r'), "テキストログに生の CR が現れた:\n{log}");
}

// ---------- 4. プロンプト本文はログに出ない ----------

const PROMPT_MARKER: &str = "PROMPT_MARKER_3151_ZQX";

/// 成功したチャットのプロンプト本文が、アクセスログ / 起動ログに現れない。
#[test]
fn successful_chat_prompt_body_is_not_logged() {
    let _gate = format_gate();
    let cap = capture();
    set_access_log_json(false);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(chat_body(PROMPT_MARKER)))
        .unwrap();
    let resp = block_on(app_with(Box::new(denno_engine::testutil::DummyModel)).oneshot(req)).unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "ダミーモデルのチャットが失敗した");
    let _ = block_on(resp.into_body().collect()).unwrap();

    let log = cap.text();
    assert!(log.contains("POST /v1/messages"), "アクセスログが出ていない:\n{log}");
    assert!(!log.contains(PROMPT_MARKER), "プロンプト本文がログに漏れた:\n{log}");
}

/// 最初の forward で必ず失敗するモデル。エラー原文に CRLF を混ぜる。
struct FailWithControlModel;

impl Model for FailWithControlModel {
    fn context(&self) -> usize {
        4096
    }
    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        anyhow::bail!("engine boom 3151\r\nFAKE-LOG-ENTRY-3151")
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

/// 失敗経路 (`chat failed`) でもプロンプト本文は出さず、エラー原文の CRLF は
/// エスケープされて 1 行に収まる。
#[test]
fn failed_chat_log_escapes_error_and_hides_prompt() {
    let _gate = format_gate();
    let cap = capture();
    set_access_log_json(false);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(chat_body(PROMPT_MARKER)))
        .unwrap();
    let resp = block_on(app_with(Box::new(FailWithControlModel)).oneshot(req)).unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR, "失敗経路を通っていない");
    let _ = block_on(resp.into_body().collect()).unwrap();

    let log = cap.text();
    assert!(log.contains("chat failed"), "失敗ログが無い:\n{log}");
    // 原文の可視部分は残る
    assert!(log.contains("engine boom 3151"), "エラー原文が消えた:\n{log}");
    // プロンプト本文は出ない
    assert!(!log.contains(PROMPT_MARKER), "失敗ログにプロンプトが漏れた:\n{log}");
    // CRLF はエスケープされ、生の CR は現れない (行注入しない)
    assert!(
        log.contains("engine boom 3151\\r\\nFAKE-LOG-ENTRY-3151"),
        "エラー原文の CRLF がエスケープされていない:\n{log}"
    );
    assert!(!log.contains('\r'), "生の CR が現れた:\n{log}");
}
