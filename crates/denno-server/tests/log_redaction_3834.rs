//! task 3834: 既定ログレベルでのプロンプト / 生成テキスト / 資格情報ヘッダの非漏洩。
//!
//! 固定する契約:
//!   1. 既定のログレベル (info) では、プロンプト本文・生成テキスト・
//!      `Authorization` ヘッダの値がログに出ない (成功・失敗の両経路)
//!   2. 本文がログに載るのは debug レベルを **明示したときだけ**
//!      (`RUST_LOG=debug`。docs/OBSERVABILITY.md と docs/SECURITY.md に記載)
//!   3. ヘッダの値は debug でも決して出ない
//!   4. debug の本文プレビューは制御文字を可視化して 1 行に保つ
//!
//! ログ捕捉はこのテストバイナリ専用のグローバル subscriber 1 個。scheduler は
//! 別スレッドで動くため thread-local の `with_default` では届かない。
//! フィルタは reload で info / debug を切り替える (既定レベルと debug の比較)。

use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::Engine;
use denno_server::{debug_preview, AppState, EngineInfo, Scheduler};
use http_body_util::BodyExt;
use tower::ServiceExt;
use tracing_subscriber::filter::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::reload;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::Registry;

// ---------- ログ捕捉 (このバイナリ専用) ----------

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
static FILTER: OnceLock<reload::Handle<EnvFilter, Registry>> = OnceLock::new();

/// グローバル subscriber を一度だけ立て、捕捉先とフィルタのハンドルを返す。
fn capture() -> (&'static Capture, &'static reload::Handle<EnvFilter, Registry>) {
    CAPTURE.get_or_init(|| {
        let cap = Capture::default();
        let (filter, handle) = reload::Layer::new(EnvFilter::new("info"));
        Registry::default()
            .with(filter)
            .with(
                tracing_subscriber::fmt::layer()
                    .with_writer(cap.clone())
                    .with_ansi(false),
            )
            .init();
        FILTER.set(handle).ok();
        cap
    });
    (CAPTURE.get().unwrap(), FILTER.get().unwrap())
}

/// ログレベル (プロセス全体の subscriber) を切り替えるテストはこのロックを取る。
static GATE: Mutex<()> = Mutex::new(());

fn gate() -> MutexGuard<'static, ()> {
    GATE.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------- マーカー付きの合成モデル / トークナイザ ----------

const PROMPT_MARKER: &str = "PROMPT_MARKER_3834_ZQX";
const OUTPUT_MARKER: &str = "OUTPUT_MARKER_3834_QWE";
const AUTH_MARKER: &str = "Bearer AUTH_MARKER_3834_RTY";

const TOK_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {"PROMPT_MARKER_3834_ZQX": 0, "OUTPUT_MARKER_3834_QWE": 1, "eos": 2, "[UNK]": 3},
    "unk_token": "[UNK]"
  }
}"#;

const OUT_ID: u32 = 1;
const EOS_ID: u32 = 2;

/// 生成テキストが必ず `OUTPUT_MARKER` になるモデル (1 トークン出して EOS)。
struct MarkerModel;

impl Model for MarkerModel {
    fn context(&self) -> usize {
        4096
    }
    fn eos_ids(&self) -> &[u32] {
        &[EOS_ID]
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let mut logits = vec![0.0f32; 4];
        if tokens.last() == Some(&OUT_ID) {
            logits[EOS_ID as usize] = 5.0;
        } else {
            logits[OUT_ID as usize] = 5.0;
        }
        Ok(logits)
    }
    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 4096)
    }
}

fn app() -> axum::Router {
    let tok = DennoTokenizer::from_json_str(TOK_JSON, None).unwrap();
    let engine = Engine::from_parts(Box::new(MarkerModel), tok, "denno-test", None);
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

fn chat_body() -> String {
    serde_json::json!({
        "model": "denno-test",
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": PROMPT_MARKER}]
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

/// マーカー入りのプロンプト + 資格情報ヘッダで 1 リクエスト送る。
fn serve_once() -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .header("authorization", AUTH_MARKER)
        .header("x-api-key", AUTH_MARKER)
        .body(Body::from(chat_body()))
        .unwrap();
    let resp = block_on(app().oneshot(req)).unwrap();
    let status = resp.status();
    let body = block_on(resp.into_body().collect()).unwrap().to_bytes();
    (status, String::from_utf8_lossy(&body).to_string())
}

// ---------- 1. debug_preview 単体 ----------

/// 制御文字は可視エスケープになり、通常の文字は変えない (1 行を保つ)。
#[test]
fn debug_preview_escapes_controls_and_keeps_text() {
    assert_eq!(debug_preview("a\r\nb\tc"), "a\\r\\nb\\tc");
    assert_eq!(debug_preview("plain marker"), "plain marker");
}

/// 長すぎる本文は UTF-8 を壊さずに切る (ログ膨張の防止)。
#[test]
fn debug_preview_truncates_on_char_boundary() {
    let big = "あ".repeat(3000); // 9000 byte > 4096
    let out = debug_preview(&big);
    assert!(out.len() < big.len());
    assert!(out.contains("truncated"), "切った印が無い: {out}");
    // 壊れた UTF-8 が混ざっていない
    assert!(std::str::from_utf8(out.as_bytes()).is_ok());
}

// ---------- 2. 既定レベル (info) では本文もヘッダも出ない ----------

#[test]
fn default_level_never_logs_prompt_output_or_auth_header() {
    let _gate = gate();
    let (cap, filter) = capture();
    filter.reload(EnvFilter::new("info")).unwrap();
    cap.clear();

    let (status, body) = serve_once();
    assert_eq!(status, StatusCode::OK, "合成モデルのチャットが失敗した: {body}");
    // クライアントへの応答には生成テキストが載る (ログとは別経路)
    assert!(body.contains(OUTPUT_MARKER), "応答に生成テキストが無い: {body}");

    let log = cap.text();
    assert!(log.contains("POST /v1/messages"), "アクセスログが出ていない:\n{log}");
    for leaked in [PROMPT_MARKER, OUTPUT_MARKER, "AUTH_MARKER_3834_RTY"] {
        assert!(
            !log.contains(leaked),
            "既定レベルで {leaked} がログに漏れた:\n{log}"
        );
    }
}

// ---------- 3. debug を明示したときだけ本文が出る ----------

#[test]
fn debug_level_logs_prompt_and_output_but_never_auth_header() {
    let _gate = gate();
    let (cap, filter) = capture();
    filter.reload(EnvFilter::new("debug")).unwrap();
    cap.clear();

    let (status, _body) = serve_once();
    assert_eq!(status, StatusCode::OK, "合成モデルのチャットが失敗した");

    let log = cap.text();
    assert!(
        log.contains(PROMPT_MARKER),
        "debug でもプロンプトが出ていない:\n{log}"
    );
    assert!(
        log.contains(OUTPUT_MARKER),
        "debug でも生成テキストが出ていない:\n{log}"
    );
    // ヘッダの値は debug でも出さない
    assert!(
        !log.contains("AUTH_MARKER_3834_RTY"),
        "debug で資格情報ヘッダが漏れた:\n{log}"
    );

    // 後続テストに debug フィルタを残さない
    filter.reload(EnvFilter::new("info")).unwrap();
}
