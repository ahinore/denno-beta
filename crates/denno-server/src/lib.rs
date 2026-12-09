//! Anthropic Messages API 互換 HTTP サーバー。
//! POST /v1/messages (非ストリーミング + SSE)、GET /v1/models、GET /health。

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams, QuantMode, ToolConstraint};
use denno_telemetry::{self as telem, Frame};
use rand::Rng;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::OnceLock;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use tokio_stream::wrappers::ReceiverStream;

mod lifecycle;
mod logging;
/// task 4014: 推論イベントの JSONL トレースライタ (1 行 1 JSON・行混在無し・
/// 資格情報を書かない・失敗しても panic しない)。
pub mod trace;
/// P877: Prometheus `/metrics` (依存クレート無し) の計器。
pub mod metrics;
/// P837: OpenAI Structured Outputs のスキーマ検証 (`response_format: json_schema`)。
pub mod json_schema;
mod openai;

/// task 931: 任意オプトインのレート制限 (env 未設定なら無効)。
pub mod ratelimit;
/// task 971: 起動サマリの整形 (純関数。生の API キーは持たない)。
pub mod startup;
// P841: Ollama 互換 facade (`/api/tags` / `/api/version` / `/api/chat` / `/api/generate`)
mod ollama;
mod scheduler;
mod stream_asm;
pub use lifecycle::{
    drain_step, drain_timeout, resolve_drain_timeout, wait_for_idle, DrainStep, Lifecycle,
    DEFAULT_DRAIN_TIMEOUT_MS, DEFAULT_DRAIN_TIMEOUT_SECS, DRAIN_POLL_MS, DRAIN_TIMEOUT_MS_ENV,
    DRAIN_TIMEOUT_SECS_ENV, MAX_DRAIN_TIMEOUT_SECS,
};
pub use logging::{
    access_log_json, access_log_line, debug_preview, init_serve_logging,
    is_sensitive_query_name, redact_path_and_query, redact_query, sanitize_log_field,
    set_access_log_json,
    NonBlockingStdout,
};
pub use scheduler::{
    chunked_prefill_budget, chunked_prefill_budget_from, AdmitFailure, AdmitKind, Job, Limits,
    RunStatsSnapshot, MAX_ACTIVE_SESSIONS, QUEUE_RETRY_AFTER_SECS, QueueFull, Scheduler,
    CHUNKED_PREFILL_BUDGET_ENV, DEFAULT_CHUNKED_PREFILL_BUDGET,
};
pub use startup::{
    format_startup_summary, summarize_auth, AuthState, CorsSummary, RateLimitSummary,
    StartupSummary,
};

/// task 3186: リクエスト経路で `Mutex` を取る。poison されていても中身を
/// 取り出して続行する。
///
/// エンジン Mutex を握るのはスケジューラのワーカースレッド 1 本と、管理系
/// ハンドラ (`/v1/cache/*`) の `spawn_blocking` だけ。`lock().unwrap()` は
/// **1 回の panic で Mutex が poisoned になった後、以降の全取得を panic に
/// 変える**: ワーカーならスレッドが死んでキューが永久に流れず (全リクエストが
/// 最終的にキュー詰まりで失敗)、ハンドラなら 500 が固定化する。原因の panic は
/// 1 リクエスト分なのに、影響がプロセス寿命まで伸びるのが問題。
///
/// `ratelimit.rs` と同じく `into_inner()` で回復する。panic 時点のエンジン
/// 内部状態は保証されないが、配信を止めるよりは悪くない (回復後も同じ要求で
/// 失敗すれば 500 として返り、サーバは生き続ける)。
pub(crate) fn lock_recover<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// P57: エンジンの **不変情報**。起動時に 1 回だけ読み、以降はハンドラが
/// `engine.lock()` を取らずに応答するために使う。
///
/// 背景 (2026-10-25 本番障害): `/v1/models` は名前と context を読むためだけに
/// エンジン Mutex を取っていた (旧 lib.rs:900)。GPU チェーン失敗 →
/// CPU フォールバックで 1 ステップが数分に伸びた際、ワーカーが Mutex をほぼ連続
/// 保持したため `/v1/models` がロック待ちで **200 すら返せず**、サーバ全体が
/// 無応答に見えた。制御プレーンは生成の直列化に巻き込まない。
#[derive(Debug, Clone)]
pub struct EngineInfo {
    /// コンテキスト長 (トークン)
    pub context: usize,
    /// 量子化モードのラベル (`QuantMode::label`)
    pub quant: String,
    /// KV キャッシュスロット数
    pub slots: usize,
    /// モデルの層数
    pub layers: usize,
    /// P817: `--model-dir` の basename (`/v1/models` の `model_dir`)。
    /// エンジンはディレクトリを知らないので `from_engine` では空、
    /// `run` がロード後に埋める。
    pub model_dir: String,
}

impl EngineInfo {
    /// エンジンから 1 回だけ読む (起動時 / テストの fixture 構築時)。
    pub fn from_engine(e: &Engine) -> Self {
        Self {
            context: e.context(),
            quant: e.quant.label().to_string(),
            slots: e.caches.len(),
            layers: e.caches.first().map(|c| c.n_layers()).unwrap_or(0),
            model_dir: String::new(),
        }
    }
}

/// ルーター全体で共有するサーバー状態 (エンジン・認証・スケジューラ・CORS・
/// ボディ上限)。`Arc` で各ハンドラへ配られる。
pub struct AppState {
    pub engine: Arc<Mutex<Engine>>,
    /// task 951: 受理する API キーの一覧を **カンマ区切りの 1 本** で持つ
    /// (`--api-key` / `--api-keys` / `DENNO_API_KEYS` の和を
    /// [`resolve_api_keys`] が正規化したもの)。None = 認証なし (従来どおり開放)。
    /// 値は決してログ / 応答に出さない。
    pub api_key: Option<String>,
    /// P4: リクエストスケジューラ (有界キュー + 単一ワーカー)
    pub scheduler: Scheduler,
    /// モデル名 (不変)。ハンドラが engine.lock() を取らずに済むようにキャッシュ。
    /// (ワーカーは mutex をステップ間でほぼ連続保持するため、ハンドラが
    ///  generation 中に lock を奪おうとすると starve し得る)
    pub model_name: String,
    /// 実行中のモデル ID (例: Qwen/Qwen2.5-0.5B-Instruct)。テレメトリ ServerInfo 用。
    pub model_id: String,
    /// P57: 生成中でもロックを取らずに応答するための不変情報
    /// ([`EngineInfo`])。ハンドラは **これを読む** (engine.lock() を取らない)。
    pub info: EngineInfo,
    /// s56b: serve 既定の repetition_penalty。リクエストが未指定のときだけ適用する。
    /// 既定 None (= 従来と完全に同一のサンプリング経路) なので、
    /// フラグを付けない起動では出力ビット不変 (アンカー不変)。
    pub default_repetition_penalty: Option<f32>,
    /// s67b: temperature の上限。Some(c) のとき、実効 temperature を c 以下に
    /// クランプする (リクエスト未指定なら sampler 既定の 1.0 を c で頭打ち)。
    /// 既定 None = クランプ無し = 従来とビット同一。
    /// 目的: thinking 有効時にクライアントが機械的に temperature=1 を送る実装
    /// (Hermes 等) に対し、小型モデルの崩壊を運用側で防ぐ。
    pub temperature_cap: Option<f32>,
}

/// task 3739: テスト専用フック。
///
/// 各 API 経路 (`/v1/messages` / `/v1/chat/completions` / `/v1/completions` /
/// `/api/chat` / `/api/generate`) が engine へ渡す直前に組んだ [`GenParams`] を
/// 記録し、統合テストが経路間のマッピング (値・既定・範囲外の扱い) を直接
/// 比較できるようにする。既定ビルドではコンパイルされない
/// (`cfg(any(test, feature = "test-hooks"))`)。記録は上限 [`CAP`] 件で、
/// あふれたら古いものから捨てる (テスト用なので上限で十分)。
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub mod param_capture {
    use super::GenParams;
    use std::sync::Mutex;

    /// 保持する記録の上限。
    pub const CAP: usize = 64;

    static RECORDED: Mutex<Vec<(&'static str, GenParams)>> = Mutex::new(Vec::new());

    /// 1 リクエスト分の engine 向け設定を記録する。
    pub fn record(route: &'static str, params: &GenParams) {
        let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        if v.len() >= CAP {
            v.remove(0);
        }
        v.push((route, params.clone()));
    }

    /// `route` の最新の記録を取り出す (取り出した 1 件は消える)。
    pub fn take_last(route: &str) -> Option<GenParams> {
        let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        let i = v.iter().rposition(|(r, _)| *r == route)?;
        Some(v.remove(i).1)
    }

    /// 記録をすべて捨てる。
    pub fn clear() {
        let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        v.clear();
    }
}

/// task 3759: テスト専用フック。
///
/// 5 API スタイル (`/v1/messages` / `/v1/chat/completions` / `/v1/completions` /
/// `/api/chat` / `/api/generate`) のうち role を表現できる経路について、
/// リクエスト本文を **ハンドラと同じ純関数** で (system, messages) へ写す。
/// 統合テストはこの結果を engine の chat template で描画し、経路間で
/// 同じプロンプトになること / 非対応の形は 4xx のメッセージになることを固定する。
/// 既定ビルドではコンパイルされない。
///
/// `ollama_generate` は system + 単一 user しか表現できないため、比較に使えるのは
/// system+user / 空 system のケースだけ (raw 経路 `/v1/completions` と
/// `/api/generate?raw` は chat template を通らないので対象外)。
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub mod role_probe {
    use super::*;

    /// 1 経路分の role マッピング結果。
    #[derive(Debug, Clone)]
    pub struct Parsed {
        pub system: Option<String>,
        pub messages: Vec<ChatMessage>,
    }

    /// 非対応の形を表す。`status` はハンドラが実際に返す HTTP ステータスで、
    /// これらはすべて 4xx (400 / 404 など) になる。
    #[derive(Debug, Clone)]
    pub struct ProbeError {
        pub status: u16,
        pub message: String,
    }

    impl ProbeError {
        fn bad(message: impl Into<String>) -> Self {
            Self { status: 400, message: message.into() }
        }
    }

    /// テストが回す経路名 (報告用の固定順)。
    pub const STYLES: &[&str] = &["openai", "anthropic", "ollama", "ollama_generate"];

    /// `style` のリクエスト本文を (system, messages) へ写す。
    ///
    /// 成功は `Ok(Parsed)`、非対応の形はハンドラが返すのと同じステータス + 本文を
    /// `Err(ProbeError)` で返す (テストは 4xx と field 名を確認する)。
    pub fn parse(style: &str, body: &serde_json::Value) -> Result<Parsed, ProbeError> {
        match style {
            "openai" => {
                let req: openai::ChatCompletionRequest = serde_json::from_value(body.clone())
                    .map_err(|e| ProbeError::bad(format!("body: {e}")))?;
                let (system, messages) = openai::split_messages(&req.messages).map_err(|e| {
                    ProbeError { status: e.status(), message: e.message().to_string() }
                })?;
                // ハンドラは split 後に「user/assistant が 1 件も無い」を 400 にする。
                if messages.is_empty() {
                    return Err(ProbeError::bad(
                        "messages: at least one user or assistant message is required",
                    ));
                }
                Ok(Parsed { system, messages })
            }
            "anthropic" => {
                let req: MessagesRequest = serde_json::from_value(body.clone())
                    .map_err(|e| ProbeError::bad(format!("body: {e}")))?;
                // ハンドラは map 前に空 messages を 400 にする。
                if req.messages.is_empty() {
                    return Err(ProbeError::bad(
                        "messages: at least one message is required",
                    ));
                }
                let (system, messages) = map_anthropic_messages(&req).map_err(|e| {
                    let (status, _, message) = debug_api_error(e);
                    ProbeError { status, message }
                })?;
                Ok(Parsed { system, messages })
            }
            "ollama" => {
                let req: ollama::ChatRequest = serde_json::from_value(body.clone())
                    .map_err(|e| ProbeError::bad(format!("body: {e}")))?;
                if req.messages.is_empty() {
                    return Err(ProbeError::bad(
                        "messages: at least one message is required",
                    ));
                }
                let (system, messages) = ollama::split_chat_messages(&req.messages).map_err(|e| {
                    ProbeError { status: e.status(), message: e.message().to_string() }
                })?;
                if messages.is_empty() {
                    return Err(ProbeError::bad(
                        "messages: at least one user or assistant message is required",
                    ));
                }
                Ok(Parsed { system, messages })
            }
            "ollama_generate" => {
                let req: ollama::GenerateRequest = serde_json::from_value(body.clone())
                    .map_err(|e| ProbeError::bad(format!("body: {e}")))?;
                let prompt = req.prompt.clone().unwrap_or_default();
                if prompt.is_empty() {
                    return Err(ProbeError::bad("prompt: must be a non-empty string"));
                }
                let system = req.system.clone().filter(|s| !s.is_empty());
                Ok(Parsed {
                    system,
                    messages: vec![ChatMessage { role: "user".to_string(), content: prompt }],
                })
            }
            other => Err(ProbeError::bad(format!("unknown style {other:?}"))),
        }
    }
}

/// serve 設定
pub struct ServeConfig {
    pub model_dir: std::path::PathBuf,
    pub name: String,
    /// モデル ID (pull 元の repo id)。テレメトリで報告する
    pub model_id: String,
    pub host: String,
    pub port: u16,
    /// 単一キー (従来)。task 951: カンマ区切りも受け付ける。
    pub api_key: Option<String>,
    /// task 951: 複数キー (`--api-keys`)。`api_key` と `DENNO_API_KEYS` の
    /// 和が実効キー一覧になる。None = 未指定。
    pub api_keys: Option<String>,
    pub default_seed: Option<u64>,
    /// マルチエントリ prefix cache のトークン上限 (None なら env/デフォルトのまま)
    pub prefix_cache_tokens: Option<usize>,
    /// 重みの量子化モード (P3。デフォルト fp32。int8 は CLI でのみ有効化)
    pub quant: QuantMode,
    /// P4: リクエストキューの上限 (実行中 1 件の他に待ち行列に入れられる数)。
    /// 同時受け付けがこれを超えると 503 (overloaded_error) を返す。
    /// キューに入ったリクエストは実行開始まで待つが、待ちには上限がある
    /// (P57: `scheduler::Limits` — キュー待ち + スロット待ちが 300s を超えたら
    /// 500 で返してスロットを解放する。旧実装は上限が無かった)。
    ///
    /// P873: 実際の値は [`resolve_max_queue_depth`] が決める (`--max-queue-depth`
    /// > `DENNO_MAX_QUEUE_DEPTH` > このフィールド > 既定 32)。
    pub max_queue: usize,
    /// P873: `--max-queue-depth` (未指定 = env / `max_queue` / 既定に従う)。
    pub max_queue_depth: Option<usize>,
    /// P873: `--request-timeout-secs` (None = env / 既定 0 = 無効)。
    pub request_timeout_secs: Option<u64>,
    /// s56b: serve 既定の repetition_penalty (None = リクエスト指定のみ)。
    /// Qwen3.5-9B int8 は長い system + tools の greedy 経路で崩壊するため、
    /// 運用では 1.05 を指定する (実測: 崩壊解消・短答化)。
    pub repetition_penalty: Option<f32>,
    /// s67b: temperature の上限 (None = クランプ無し)。運用では 0.7 程度を指定する。
    pub temperature_cap: Option<f32>,
    /// task 916: CORS の許可オリジン。None = `DENNO_CORS_ORIGIN` → 既定
    /// (ループバックのみ)。`*` またはカンマ区切りのオリジン一覧。
    pub cors_origin: Option<String>,
    /// task 946: HTTP リクエストボディの上限 (MiB)。None = `DENNO_MAX_BODY_MB`
    /// → 既定 16 MiB。超過は 413 + JSON 封筒。
    pub max_body_mb: Option<u64>,
    /// task 3844: `messages` / `tools` / `stop` など配列フィールドの要素数上限。
    /// None = `DENNO_MAX_REQUEST_ITEMS` → 既定 4096。超過は 400 + JSON 封筒。
    pub max_request_items: Option<usize>,
}

// ---------- Anthropic 形式エラー ----------

/// Anthropic 形式のエラー封筒 (`{"type":"error","error":{...}}`) を組み立てる
/// ためのステータス + 種別 + メッセージ (+ 任意の `Retry-After`)。
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
    /// P873: `Retry-After` ヘッダ (秒)。None = 付けない。
    retry_after: Option<u64>,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into(), retry_after: None }
    }
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
    pub fn auth() -> Self {
        Self::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid x-api-key")
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found_error", message)
    }
    /// キュー満杯 (同時受け付け上限超過)。Anthropic 流の overloaded_error。
    pub fn overloaded(message: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", message)
    }
    /// P873: 過負荷 + `Retry-After` (秒)。クライアントに「いつ再試行してよいか」を
    /// 明示する (Anthropic / OpenAI / Ollama のいずれも待ちを推奨する応答で使う)。
    pub fn overloaded_retry_after(message: impl Into<String>, secs: u64) -> Self {
        let mut e = Self::overloaded(message);
        e.retry_after = Some(secs);
        e
    }
    fn api(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", message)
    }
    /// task 1076: 408 Request Timeout — クライアントがリクエスト (ボディ) を
    /// 期限内に送り切らなかった。サーバー側の生成は始まっていない。
    /// `error.type` は Anthropic の文書にある `api_error` を使い、ステータスで
    /// 区別する (OpenAI へは `server_error` に寄る。既存の変換規則のまま)。
    pub fn request_timeout(message: impl Into<String>) -> Self {
        Self::new(StatusCode::REQUEST_TIMEOUT, "api_error", message)
    }
    /// task 1076: 504 Gateway Timeout — エンジン (上流) が期限内に応答を
    /// 返さなかった。`error.type` の扱いは [`ApiError::request_timeout`] と同じ。
    pub fn gateway_timeout(message: impl Into<String>) -> Self {
        Self::new(StatusCode::GATEWAY_TIMEOUT, "api_error", message)
    }
    /// s146 (B8-3 / P4-9): admit 失敗 (KV スロット枯渇など) の分類済みエラー。
    ///
    /// ステータスの選択 (ルート・他のエラー経路は不変):
    /// - `SlotsBusy` → **429 Too Many Requests**。全スロットが実行中リクエストに
    ///   占有されている状態は **一時的な容量不足** で、待てば必ず通る。
    ///   429 は「後で再試行」を意味する標準的な信号 (Retry-After なしでも可)。
    ///   `error.type` は Anthropic 互換の `rate_limit_error` — クライアントの
    ///   再試行判定はこの型で行われる想定。
    /// - `SessionLimit` (防御経路: 同時実行上限) → 503 overloaded_error。
    ///   これは同じファイルのキュー満杯 (`queue_full_error`) と同じ「過負荷」の
    ///   意味論なので、既存の 503 overloaded_error に揃える。
    /// - `Internal` → 500 api_error。再試行で解決しない内部要因。
    fn from_admit_failure(f: &scheduler::AdmitFailure) -> Self {
        use scheduler::AdmitKind;
        match f.kind() {
            AdmitKind::SlotsBusy => Self::new(
                StatusCode::TOO_MANY_REQUESTS,
                AdmitKind::SlotsBusy.error_type(),
                f.client_message(),
            ),
            AdmitKind::SessionLimit => Self::overloaded(f.client_message()),
            AdmitKind::Internal => Self::api(f.client_message()),
        }
    }
    /// スケジューラから返った `anyhow::Error` を HTTP エラーへ変換する。
    /// 分類済みの [`scheduler::AdmitFailure`] は種類で、それ以外は従来どおり
    /// 文字列でステータスを決める (既存挙動を変えない)。
    pub(crate) fn from_anyhow(e: anyhow::Error) -> Self {
        if let Some(f) = e.downcast_ref::<scheduler::AdmitFailure>() {
            return Self::from_admit_failure(f);
        }
        let msg = format!("{e:#}");
        if msg.contains("invalid_request_error") {
            Self::invalid_request(msg)
        } else {
            Self::api(msg)
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "type": "error",
            "error": {"type": self.kind, "message": self.message}
        });
        let mut resp = (self.status, Json(body)).into_response();
        // P873: 過負荷のときは再試行までの待ちをヘッダで示す。
        if let Some(secs) = self.retry_after {
            if let Ok(v) = axum::http::HeaderValue::from_str(&secs.to_string()) {
                resp.headers_mut().insert(axum::http::header::RETRY_AFTER, v);
            }
        }
        resp
    }
}

impl ApiError {
    /// P873: このエラーが要求する `Retry-After` (秒)。HTTP 変換とテストが読む。
    pub fn retry_after(&self) -> Option<u64> {
        self.retry_after
    }
}

/// s146: スケジューラ経由の `anyhow::Error` を HTTP エラーへ変換する
/// (ハンドラが使うのと同じ関数。統合テストから admit 失敗のマッピングを
/// 直接検証できるように公開する)。
pub fn error_from_anyhow(e: anyhow::Error) -> ApiError {
    ApiError::from_anyhow(e)
}

/// s146: `ApiError` の中身 (status, error.type, message) をテスト用に取り出す。
/// サーバー挙動には影響しない (読み取りのみ)。
pub fn debug_api_error(e: ApiError) -> (u16, &'static str, String) {
    (e.status.as_u16(), e.kind, e.message)
}

/// task 1816: ボディ JSON のパースエラーを、クライアント入力の値を反射しない
/// 文言にする。
///
/// `serde_json` は型違いのとき受け取った値をそのまま引用する
/// (`invalid type: string "sk-...", expected i64`)。ボディには資格情報が
/// 紛れ込み得るので、引用された値だけを `<redacted>` に置き換える。
/// エラーの種類・行・列は残す (呼び側の `param` 判定もこの文字列を読む)。
pub fn json_body_error_message(e: &serde_json::Error) -> String {
    format!("invalid request body: {}", redact_quoted_values(&e.to_string()))
}

/// `i` の直前 3 byte がパーセントエンコード (`%XX`) か。
///
/// エンコードされた区切り (`%3D` / `%2F` / `%20` など) の直後にある
/// 資格情報形トークンも区切りの直後として扱うために使う (task 3354)。
fn is_percent_escape_end(bytes: &[u8], i: usize) -> bool {
    i >= 3
        && bytes[i - 3] == b'%'
        && bytes[i - 2].is_ascii_hexdigit()
        && bytes[i - 1].is_ascii_hexdigit()
}

/// 資格情報の形をした部分文字列を `<redacted>` に置き換える。
///
/// エラー応答は診断のためクライアント入力の一部 (パス・model 識別子・
/// 相関 ID) を反映する。そこへ資格情報が紛れ込んだ場合 (URL や model
/// フィールドへの取り違え) だけを伏せる。prefix は実在する資格情報の綴りに
/// 限定してあるので、通常の識別子 (`denno-test` / `Qwen/Qwen2.5-0.5B-Instruct`
/// / `disk-space` など) は 1 文字も変えない。冪等。
pub fn redact_credential_tokens(input: &str) -> String {
    const PREFIXES: &[&str] = &[
        "sk-",
        "sk_",
        "pk-",
        "rk-",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "github_pat_",
        "glpat-",
        "xoxb-",
        "xoxp-",
        "xoxa-",
        "xoxr-",
        "xoxs-",
        "AKIA",
        "ASIA",
        "AIza",
        "ya29.",
        "hvs.",
        "eyJ",
    ];
    fn is_token_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'+' | b'/' | b'=')
    }
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        // 直前が英数字 / `_` なら語の途中 (例: `disk-space` の `sk-`) なので伏せない。
        // ただし直前がパーセントエンコード (`%3D` / `%2F` など) の末尾なら
        // 区切りの直後とみなす (`/v1/nope%3Ftoken%3Dsk-...` の `sk-...`)。
        // エンコードされた区切りを挟むと資格情報が素通りしていた (task 3354)。
        let boundary = i == 0
            || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
            || is_percent_escape_end(bytes, i);
        let mut end = None;
        if boundary {
            for p in PREFIXES {
                if !bytes[i..].starts_with(p.as_bytes()) {
                    continue;
                }
                let mut j = i + p.len();
                while j < bytes.len() && is_token_byte(bytes[j]) {
                    j += 1;
                }
                // 短すぎる語 (`sk-learn` 等) と数字を含まない語は資格情報とみなさない。
                let rest = &input[i + p.len()..j];
                if rest.len() >= 10 && rest.bytes().any(|b| b.is_ascii_digit()) {
                    end = Some(j);
                }
                break;
            }
        }
        if let Some(end) = end {
            out.push_str("<redacted>");
            i = end;
            continue;
        }
        // ループは常に char 境界 (`len_utf8` 分) だけ進めるので `i` は境界。
        let ch = input[i..]
            .chars()
            .next()
            .expect("i は直前まで len_utf8 ずつ進めた char 境界なので必ず 1 文字ある");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// エラー本文に反射するモデル名の最大文字数 (task 3004)。
///
/// 10 KiB の名前をそのまま返すと応答が肥大し、制御文字をそのまま返すと
/// ログ / 端末側で行が壊れる。診断に必要な先頭だけを残す。
pub const MAX_MODEL_LABEL_CHARS: usize = 64;

/// エラー応答へ埋め込むモデル名を安全な形にする (task 3004)。
///
/// - 資格情報の形をした部分は [`redact_credential_tokens`] で伏せる。
/// - 制御文字は `\n` / `\r` / `\t` / `\u{..}` の可視表現へ置き換える。
/// - [`MAX_MODEL_LABEL_CHARS`] 文字を超えた分は `...` に置き換える。
///
/// 冪等ではない (2 回目も同じ結果になるが、`...` 済みの入力を再度切るだけ)。
/// 通常の識別子 (`denno-test` など) は 1 文字も変えない。
pub fn sanitize_model_label(input: &str) -> String {
    let redacted = redact_credential_tokens(input);
    let mut out = String::with_capacity(redacted.len().min(MAX_MODEL_LABEL_CHARS * 2));
    for (n, c) in redacted.chars().enumerate() {
        if n >= MAX_MODEL_LABEL_CHARS {
            out.push_str("...");
            break;
        }
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// JSON 値が文字列なら [`redact_credential_tokens`] を適用した複製を返す。
///
/// エラー応答が content block の `type` などクライアント入力を `{:?}` で
/// 反射する箇所の資格情報漏れを防ぐ (文字列以外はそのまま)。
fn redact_json_value(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::String(s) => serde_json::Value::String(redact_credential_tokens(s)),
        other => other.clone(),
    }
}

/// [`redact_json_value`] の再帰版 (配列 / オブジェクトの入れ子まで伏せる)。
///
/// task 3301: `thinking` の不正値は `{:?}` で `error.message` へ反射される。
/// 値が配列やオブジェクトでも、その中の文字列に資格情報が紛れ込めば漏れるため、
/// 反射前に全文字列へ [`redact_credential_tokens`] を適用する。
fn redact_json_value_deep(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::String(s) => serde_json::Value::String(redact_credential_tokens(s)),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(redact_json_value_deep).collect())
        }
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.iter()
                .map(|(k, val)| (k.clone(), redact_json_value_deep(val)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// 文字列中の `"..."` (バックスラッシュエスケープ込み) の中身を伏せる。
///
/// `serde_json` のメッセージで二重引用符が付くのはクライアント入力の値だけ
/// (フィールド名はバッククォート、期待する型は素の語)。閉じない引用符は
/// 起きないが、その場合は残りをそのまま写す。
fn redact_quoted_values(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    let mut chars = msg.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '"' {
            out.push(c);
            continue;
        }
        let mut inner = String::new();
        let mut closed = false;
        while let Some(d) = chars.next() {
            match d {
                '\\' => {
                    inner.push(d);
                    if let Some(escaped) = chars.next() {
                        inner.push(escaped);
                    }
                }
                '"' => {
                    closed = true;
                    break;
                }
                _ => inner.push(d),
            }
        }
        if closed {
            out.push_str("\"<redacted>\"");
        } else {
            out.push('"');
            out.push_str(&inner);
        }
    }
    out
}

// ---------- task 1076: 共通ミドルウェアのエラー封筒 (プロトコル別) ----------
//
// レート制限 (429) とリクエスト期限 (408 / 504) はハンドラより外側の層で
// 発生するため、`ApiError` (Anthropic 形式) を通らない。ルートを見て
// そのプロトコル固有の封筒で返すのがここの役目。
//
//   Anthropic … {"type":"error","error":{"type","message"}}
//   OpenAI    … {"error":{"message","type","param":null,"code":<code|null>}}
//   Ollama    … {"error":"<message>"}

/// task 1076: エラー封筒のプロトコル。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Anthropic,
    OpenAi,
    Ollama,
}

/// task 1076: パスからプロトコルを決める (`/api/*` = Ollama、
/// `/v1/messages*` = Anthropic、それ以外の `/v1/*` = OpenAI)。
pub fn protocol_for_path(path: &str) -> Protocol {
    let p = path.strip_suffix('/').unwrap_or(path);
    if p == "/api" || p.starts_with("/api/") {
        Protocol::Ollama
    } else if p == "/v1/messages" || p.starts_with("/v1/messages/") {
        Protocol::Anthropic
    } else {
        Protocol::OpenAi
    }
}

/// task 1076: プロトコル別のエラー本文。`code` は OpenAI の `error.code` に載り、
/// Anthropic / Ollama には載らない (None なら OpenAI でも null)。
///
/// ただし Anthropic で `code` が Some のとき (= レート制限 429) は、既存の
/// `/v1/messages` 429 契約 (`ratelimit_931` / `ratelimit_edge_1139` が `code` と
/// `param` を読む) を保つため、その 2 キーだけ `error` に残す。
pub fn protocol_error_body(
    proto: Protocol,
    kind: &str,
    message: &str,
    code: Option<&str>,
) -> serde_json::Value {
    match proto {
        Protocol::Anthropic => {
            let mut err = json!({ "type": kind, "message": message });
            if let Some(c) = code {
                err["code"] = json!(c);
                err["param"] = json!(null);
            }
            json!({ "type": "error", "error": err })
        }
        Protocol::OpenAi => json!({
            "error": {
                "message": message,
                "type": kind,
                "param": null,
                "code": code.map(|c| json!(c)).unwrap_or(serde_json::Value::Null),
            }
        }),
        Protocol::Ollama => json!({ "error": message }),
    }
}

/// task 1076: プロトコル別封筒の HTTP 応答。`retry_after` 秒があれば
/// `Retry-After` ヘッダを付ける。
///
/// `kind` は Anthropic の `error.type` を渡す。OpenAI では既存の変換規則
/// (`openai` モジュールの `From<ApiError>`) と同じく `api_error` / `overloaded_error`
/// → `server_error`、`not_found_error` → `invalid_request_error` に寄せる。
pub fn protocol_error_response(
    proto: Protocol,
    status: StatusCode,
    kind: &str,
    message: &str,
    code: Option<&str>,
    retry_after: Option<u64>,
) -> Response {
    let kind = match (proto, kind) {
        (Protocol::OpenAi, "api_error") => "server_error",
        (Protocol::OpenAi, "overloaded_error") => "server_error",
        (Protocol::OpenAi, "not_found_error") => "invalid_request_error",
        _ => kind,
    };
    let body = protocol_error_body(proto, kind, message, code);
    let mut resp = (status, Json(body)).into_response();
    if let Some(secs) = retry_after {
        if let Ok(v) = axum::http::HeaderValue::from_str(&secs.to_string()) {
            resp.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, v);
        }
    }
    resp
}

// ---------- リクエストDTO ----------

/// chat 用 max_tokens の既定上限 (リクエストで未指定の場合のみ適用する。
/// 明示指定は尊重 — コンテキストへのクランプは engine 側の既存挙動のまま)。
///
/// 値の根拠: engine の `SESSION_RESERVE_TOKENS` (P17e の 1 セッションあたり
/// KV 予約の目安・engine.rs) と同値で、KV 予算設計の前提と整合する。
/// thinking モデルが max_tokens 未指定のまま超長生成し、単一ワーカー構成の
/// サーバーで後続リクエストを長時間列待ちさせる問題 (8095 運用・s38 の切断
/// 検知はクライアント切断時のみ有効) の対策として、未指定リクエストに上限を
/// 保証する。Anthropic API 仕様上 max_tokens は必須だが、本サーバーは学習用
/// ツールのため未指定を 400 にせず既定上限で受理する。
///
/// s53: 4096 → **1024**。8095 運用で未指定リクエストが 4096 まで走り
/// 単一ワーカーを長時間占有するケースが残ったため、既定を 1/4 に下げる。
/// 明示指定は尊重する (clamp 上限 4096 は `MAX_TOKENS_CLAMP` 側で不変)。
pub const DEFAULT_MAX_TOKENS: usize = 1024;

/// P57: 非ストリーミング (`stream: false`) のハンドラが応答を待つ上限。
///
/// 旧実装は `rx.await` を無期限に待っていた。ワーカーが 1 ステップで詰まる
/// (GPU 失敗 → CPU フォールバック等) と、クライアントは 500 も返らず永久に
/// 無応答になった。上限を超えたら 500 (api_error) を返し、受信側を drop する
/// — ワーカーから見るとクライアント切断と同じなので、次のステップ境界で
/// KV スロットが解放される。
///
/// 値の根拠 (推定): 既定 max_tokens = 1024 の 1 リクエストは 27B で数十秒級。
/// スケジューラ側の `Limits::admit` (300s) と `Limits::stall` (900s) より
/// 短くすると「キュー待ちで 500」が先に出てしまうため、stall と同値の 900s に
/// する (無期限より短ければよい、という設計)。
pub const RESPONSE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(900);

// ---------- P873: キュー深度 / リクエスト期限の解決 ----------

/// P873: 待ち行列の上限を上書きする env (`--max-queue-depth` が無いとき)。
pub const MAX_QUEUE_DEPTH_ENV: &str = "DENNO_MAX_QUEUE_DEPTH";
/// P873: リクエストの壁時計上限 (秒) を上書きする env。
pub const REQUEST_TIMEOUT_SECS_ENV: &str = "DENNO_REQUEST_TIMEOUT_SECS";
/// P873: 待ち行列の上限の既定値 (旧 `--max-queue` の既定と同じ = 既存挙動)。
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 32;
/// P873: リクエスト期限の既定値。0 = 無効 (従来と完全に同一の挙動)。
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 0;
/// P873: 待ち行列の上限の上限 (暴走した env / CLI をそのまま確保しない)。
pub const MAX_QUEUE_DEPTH_LIMIT: usize = 65_536;
/// P873: リクエスト期限の上限 (秒)。
pub const MAX_REQUEST_TIMEOUT_SECS: u64 = 86_400;

/// P873: env から非負整数を読む (空白は無視、解析できなければ None)。
fn env_u64(name: &'static str) -> Option<u64> {
    let raw = std::env::var(name).ok();
    denno_telemetry::env_parse::parse_num_opt(name, raw.as_deref())
}

/// P873: 実効の待ち行列上限。優先順は CLI > env > 既存フィールド > 既定。
/// 0 は 1 に切り上げ、[`MAX_QUEUE_DEPTH_LIMIT`] で頭打ち (sync_channel の長さ)。
pub fn resolve_max_queue_depth(cli: Option<usize>, fallback: usize) -> usize {
    let from_env = env_u64(MAX_QUEUE_DEPTH_ENV).map(|v| v.min(MAX_QUEUE_DEPTH_LIMIT as u64) as usize);
    cli.or(from_env).unwrap_or(fallback).clamp(1, MAX_QUEUE_DEPTH_LIMIT)
}

/// P873: 実効のリクエスト期限 (秒)。優先順は CLI > env > 既定 0 (無効)。
pub fn resolve_request_timeout_secs(cli: Option<u64>) -> u64 {
    cli.or_else(|| env_u64(REQUEST_TIMEOUT_SECS_ENV))
        .unwrap_or(DEFAULT_REQUEST_TIMEOUT_SECS)
        .min(MAX_REQUEST_TIMEOUT_SECS)
}

// ---------- task 946: リクエストボディ上限 ----------

/// `DENNO_MAX_BODY_MB` の env 名 (MiB 単位)。
pub const MAX_BODY_MB_ENV: &str = "DENNO_MAX_BODY_MB";

/// ボディ上限の既定値 (MiB)。長いプロンプト (数万トークン + tools) が
/// 収まる一方で、無制限にはしない。
pub const DEFAULT_MAX_BODY_MB: u64 = 16;

/// ボディ上限の絶対上限 (MiB)。
pub const MAX_BODY_MB_LIMIT: u64 = 4096;

/// task 946: 実効のボディ上限 (MiB)。優先順は CLI > env > 既定 16 MiB。
/// 0 は 1 MiB に、[`MAX_BODY_MB_LIMIT`] を超える値はそこに丸める。
pub fn resolve_max_body_mb(cli: Option<u64>) -> u64 {
    cli.or_else(|| env_u64(MAX_BODY_MB_ENV))
        .unwrap_or(DEFAULT_MAX_BODY_MB)
        .clamp(1, MAX_BODY_MB_LIMIT)
}

/// task 946: [`resolve_max_body_mb`] の byte 版 (`DefaultBodyLimit` 用)。
pub fn resolve_max_body_bytes(cli_mb: Option<u64>) -> usize {
    (resolve_max_body_mb(cli_mb) as usize).saturating_mul(1024 * 1024)
}

// ---------- task 3844: リクエスト構造上限 (配列長) ----------

/// 1 リクエスト中の配列要素数 (`messages` / `tools` / `stop`) の上限 env 名。
pub const MAX_REQUEST_ITEMS_ENV: &str = "DENNO_MAX_REQUEST_ITEMS";

/// 配列要素数の既定上限。4096 件は実運用の会話・ツール定義より十分大きく、
/// 100k 件のような異常値を本文サイズ上限 (16 MiB) より手前で弾ける。
pub const DEFAULT_MAX_REQUEST_ITEMS: usize = 4096;

/// 配列要素数の絶対上限 (設定ミスで無制限にしないためのクランプ)。
pub const MAX_REQUEST_ITEMS_LIMIT: usize = 1_000_000;

/// task 3844: 実効の配列要素数上限。優先順は CLI > env > 既定 4096。
/// 0 は 1 に、[`MAX_REQUEST_ITEMS_LIMIT`] を超える値はそこに丸める。
pub fn resolve_max_request_items(cli: Option<usize>) -> usize {
    cli.or_else(|| env_u64(MAX_REQUEST_ITEMS_ENV).map(|n| n as usize))
        .unwrap_or(DEFAULT_MAX_REQUEST_ITEMS)
        .clamp(1, MAX_REQUEST_ITEMS_LIMIT)
}

/// task 3844: リクエストの構造上限。ルーターが `Extension` として各ハンドラへ
/// 渡す。`max_items` は `messages` / `tools` / `stop` など配列フィールドの
/// 要素数上限で、超過は各 API 形式の 400 (`invalid_request_error`) になる。
#[derive(Debug, Clone, Copy)]
pub struct RequestLimits {
    pub max_items: usize,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self { max_items: DEFAULT_MAX_REQUEST_ITEMS }
    }
}

impl RequestLimits {
    /// `field` の要素数 `len` が上限内かを確かめる。超過時は 400 用の説明を返す。
    pub fn check_items(&self, field: &str, len: usize) -> Result<(), String> {
        if len > self.max_items {
            Err(format!(
                "{field}: too many items ({len} > limit {})",
                self.max_items
            ))
        } else {
            Ok(())
        }
    }
}

/// task 3844: `tools` が配列ならその要素数、それ以外 (未指定・オブジェクト) は 0。
/// Ollama の `tools` は型を検証せず受理するため、配列のときだけ数える。
pub fn item_count(v: &Option<serde_json::Value>) -> usize {
    match v {
        Some(serde_json::Value::Array(a)) => a.len(),
        _ => 0,
    }
}

/// task 946: 413 の JSON 封筒 (他のエラーと同じ `{"type":"error", ...}` 形)。
pub fn payload_too_large_response(max_body_bytes: usize) -> Response {
    payload_too_large_response_for("/v1/messages", max_body_bytes)
}

/// task 3844: 呼ばれた API 形式 (Anthropic / OpenAI / Ollama) に合わせた 413。
/// 以前は全経路が Anthropic 形式だったため、OpenAI / Ollama クライアントには
/// 封筒の形が違っていた。
pub fn payload_too_large_response_for(path: &str, max_body_bytes: usize) -> Response {
    protocol_error_response(
        protocol_for_path(path),
        StatusCode::PAYLOAD_TOO_LARGE,
        "invalid_request_error",
        &format!("request body too large: the configured limit is {max_body_bytes} bytes"),
        None,
        None,
    )
}

/// task 946: `Content-Length` が上限を超える要求を早期に 413 にし、
/// 抽出器 (`DefaultBodyLimit`) が出す平文 413 を JSON 封筒へ置き換える。
///
/// `Content-Length` を信じない / 持たない chunked ボディは
/// `DefaultBodyLimit` が読み込み中に打ち切り、その 413 をここで包む。
async fn body_limit_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
    max_body_bytes: usize,
) -> Response {
    let path = req.uri().path().to_string();
    let declared = req
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    if let Some(n) = declared {
        if n > max_body_bytes as u64 {
            return payload_too_large_response_for(&path, max_body_bytes);
        }
    }
    let resp = next.run(req).await;
    if resp.status() == StatusCode::PAYLOAD_TOO_LARGE {
        // ハンドラが自分で JSON の 413 を返した場合はそのまま通す。
        let is_json = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|ct| ct.to_ascii_lowercase().starts_with("application/json"))
            .unwrap_or(false);
        if !is_json {
            return payload_too_large_response_for(&path, max_body_bytes);
        }
    }
    resp
}

/// P873: ハンドラが応答を待つ上限。リクエスト期限が有効ならその少し後まで
/// 待つ (スケジューラが期限で打ち切ってエラーを返すのを、ハンドラ側の
/// タイムアウトが先回りして握り潰さないため)。無効なら従来の
/// [`RESPONSE_WAIT_TIMEOUT`] (挙動不変)。
pub fn response_wait_timeout(limits: Limits) -> std::time::Duration {
    if limits.request.is_zero() {
        RESPONSE_WAIT_TIMEOUT
    } else {
        limits.request + std::time::Duration::from_secs(30)
    }
}

/// P805: `count_tokens` がエンジンロックを待つ上限。生成中 (ワーカーが Mutex を
/// ほぼ連続保持) でも制御プレーンを永久にブロックしないための上限。
pub const COUNT_TOKENS_LOCK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// s53: 明示指定時の上限 (clamp)。既定 (1024) とは独立。
pub const MAX_TOKENS_CLAMP: usize = 4096;

/// chat 経路の実効 max_tokens を決める (未指定 → `DEFAULT_MAX_TOKENS`)。
/// `max_tokens` を優先し、無ければ OpenAI chat completions 互換の別名
/// `max_completion_tokens` を使う。
///
/// s53: 明示指定は `MAX_TOKENS_CLAMP` (4096) で clamp する。未指定時の既定は
/// 1024 (単一ワーカーの長時間占有を防ぐ)。0 は「prefill のみ」の明示指定として
/// 0 のまま尊重する (clamp は上限側のみ)。
pub fn resolve_max_tokens(
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
) -> usize {
    max_tokens
        .or(max_completion_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .min(MAX_TOKENS_CLAMP)
}

/// task 3774: Anthropic の `max_tokens` / `max_completion_tokens` の型違い・
/// 負値を、フィールド名を含む 400 にする。素の `Option<usize>` だと serde の
/// "expected usize" になり、どのフィールドが悪いかクライアントに分からない。
fn de_token_count<'de, D>(d: D, field: &'static str) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error as _;
    match Option::<serde_json::Value>::deserialize(d)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                usize::try_from(u)
                    .map(Some)
                    .map_err(|_| D::Error::custom(format!("{field}: out of range")))
            } else if let Some(i) = n.as_i64() {
                if i < 0 {
                    Err(D::Error::custom(format!(
                        "{field}: invalid value: integer `{i}`, must be >= 0"
                    )))
                } else {
                    Ok(Some(i as usize))
                }
            } else {
                // serde_json は u64 を超える整数リテラルも f64 として渡すため、
                // 「浮動小数点」と「範囲外」を同じ文言で説明する。
                Err(D::Error::custom(format!(
                    "{field}: expected usize (floating point or out-of-range value)"
                )))
            }
        }
        Some(_) => Err(D::Error::custom(format!(
            "{field}: invalid type: <redacted>, expected a non-negative integer"
        ))),
    }
}

fn de_max_tokens<'de, D>(d: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    de_token_count(d, "max_tokens")
}

fn de_max_completion_tokens<'de, D>(d: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    de_token_count(d, "max_completion_tokens")
}

/// `POST /v1/messages` (Anthropic Messages API) のリクエスト本文。
#[derive(Deserialize)]
pub struct MessagesRequest {
    pub model: String,
    /// 生成上限トークン数。未指定 (max_completion_tokens も未指定) の場合は
    /// 既定上限 `DEFAULT_MAX_TOKENS` を適用する。明示指定は尊重される
    /// (コンテキスト超過分のクランプは engine の既存挙動)。
    #[serde(default, deserialize_with = "de_max_tokens")]
    pub max_tokens: Option<usize>,
    /// OpenAI chat completions 互換の別名 (max_tokens 未指定時のみ使用。
    /// 両方指定された場合は max_tokens を優先)。
    #[serde(default, deserialize_with = "de_max_completion_tokens")]
    pub max_completion_tokens: Option<usize>,
    pub messages: Vec<InMessage>,
    pub system: Option<serde_json::Value>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    /// A2.5: 反復ペナルティ (denno 拡張・任意。None = 無効)
    pub repetition_penalty: Option<f32>,
    /// s56 (T2): OpenAI 互換 frequency penalty (denno 拡張・任意。None/0 = 無効)。
    /// 適用順は repetition_penalty の直後・presence の直前 (docs/api.md)。
    pub frequency_penalty: Option<f32>,
    /// s56 (T2): OpenAI 互換 presence penalty (denno 拡張・任意。None/0 = 無効)。
    pub presence_penalty: Option<f32>,
    /// s56 (T2): no_repeat_ngram (denno 拡張・任意。None = 無効)。
    /// 1 以下は 400 (文脈 n-gram が作れないため「無効」と区別できない)。
    pub no_repeat_ngram_size: Option<usize>,
    pub stream: Option<bool>,
    /// tool use: ツール定義 (Anthropic 形式)。空配列は tools 無しと同様に扱う
    #[serde(default)]
    pub tools: Option<Vec<ToolDef>>,
    /// tool use: "auto" | "none" | "any" | {"type": "auto"|"none"|"any"|"tool", "name"?}
    /// 既定は auto。`any`/`tool` (強制) は拘束デコード (第21) が有効:
    /// モデル生成を tool_call block (公式テンプレート形式) へ強制する。
    pub tool_choice: Option<serde_json::Value>,
    /// s47: thinking 制御。既定は "brief" 相当。
    /// s52: 2 形式を受理する (denno 拡張のトップレベル任意フィールド):
    /// - 文字列: "off" | "brief" | "full"
    /// - Anthropic マップ (Hermes 互換): {"type":"enabled", ...} = brief 扱い /
    ///   {"type":"disabled"} = off 扱い (budget_tokens 等は無視・決定的)。
    ///   未知の type は 400。
    ///   未指定のリクエストは brief が適用される (prompt に短答誘導文が注入される
    ///   意図的変更)。未知フィールドを拒否しない現行パーサの挙動は維持。
    pub thinking: Option<serde_json::Value>,
}

/// tool use: ツール定義 1 件 (Anthropic 形式。type フィールドは受け流す)
#[derive(Debug, Clone, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema。必須 (欠落は 400)
    pub input_schema: serde_json::Value,
}

/// tool_choice の正規化結果。Named は指定ツールの存在検証と拘束デコード (第21)
/// の許容名に使い、プロンプト/抽出の挙動は Any (実質 auto) と同一。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Any,
    Named(String),
}

/// tool_choice を正規化する (未指定 = Auto。不正値は 400)
pub fn parse_tool_choice(v: &Option<serde_json::Value>) -> Result<ToolChoice, ApiError> {
    let choice = match v {
        None => ToolChoice::Auto,
        Some(serde_json::Value::String(s)) => parse_tool_choice_str(s)?,
        Some(serde_json::Value::Object(m)) => {
            let ty = m.get("type").and_then(|t| t.as_str()).ok_or_else(|| {
                ApiError::invalid_request("tool_choice: object form requires a string \"type\"")
            })?;
            match ty {
                "auto" | "none" | "any" => parse_tool_choice_str(ty)?,
                "tool" => {
                    let name = m.get("name").and_then(|n| n.as_str()).ok_or_else(|| {
                        ApiError::invalid_request(
                            "tool_choice: {\"type\":\"tool\"} requires a string \"name\"",
                        )
                    })?;
                    if name.is_empty() {
                        return Err(ApiError::invalid_request(
                            "tool_choice: \"name\" must be non-empty",
                        ));
                    }
                    ToolChoice::Named(name.to_string())
                }
                other => {
                    return Err(ApiError::invalid_request(format!(
                        "tool_choice.type: unsupported value {:?} (auto/none/any/tool)",
                        redact_credential_tokens(other)
                    )))
                }
            }
        }
        Some(_) => {
            return Err(ApiError::invalid_request(
                "tool_choice must be a string (auto/none/any) or an object",
            ))
        }
    };
    Ok(choice)
}

fn parse_tool_choice_str(s: &str) -> Result<ToolChoice, ApiError> {
    match s {
        "auto" => Ok(ToolChoice::Auto),
        "none" => Ok(ToolChoice::None),
        "any" => Ok(ToolChoice::Any),
        other => Err(ApiError::invalid_request(format!(
            "tool_choice: unsupported value {:?} (auto/none/any)",
            redact_credential_tokens(other)
        ))),
    }
}

// ---------- s47: thinking 制御 ----------

/// s47: thinking 制御のモード (`thinking` トップレベル任意フィールド)。
///
/// - `Off`: chat template に `enable_thinking=false` を渡す (実モデルでは空の
///   think block が generation prompt に入り、思考せず即答する)
/// - `Brief` (既定): s53c で **Off と同じく思考を無効化**し、system 冒頭に
///   「回答は簡潔に」という短答誘導文を注入する (実測: 思考 ON + 誘導文では
///   9B が "Thinking Process:" のメタ分析を延々と書き回答に到達しなかったため)
/// - `Full`: 従来経路のまま (注入なし・`enable_thinking` 変数も渡さない =
///   prompt はビット同一)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Thinking {
    Off,
    Brief,
    Full,
}

/// thinking=brief のとき system 冒頭へ注入する誘導文 (決定的・固定文字列。
/// 同一入力→同一出力の契約のため、内容はコードに固定する)。
pub const THINKING_BRIEF_INSTRUCTION: &str = "回答は簡潔に、数文でまとめてください。";

/// thinking をパースする (未指定 = Brief。不正値は 400 invalid_request_error —
/// tool_choice のバリデーション慣習と同一)。
///
/// s52: 2 形式を受理する。
/// - 文字列 (s47 からの現行): "off" | "brief" | "full"
/// - Anthropic マップ (Hermes 互換): `{"type":"enabled", ...}` = **off 扱い**
///   (s53c: 実行時は思考無効 + 簡潔指示。`budget_tokens` 等は無視・決定的) /
///   `{"type":"disabled"}` = off 扱い / 未知の type (欠落・非文字列含む) は 400。
///   文字列/オブジェクト以外も 400。
pub fn parse_thinking(v: &Option<serde_json::Value>) -> Result<Thinking, ApiError> {
    match v {
        None => Ok(Thinking::Brief),
        Some(serde_json::Value::String(s)) => match s.as_str() {
            "off" => Ok(Thinking::Off),
            "brief" => Ok(Thinking::Brief),
            "full" => Ok(Thinking::Full),
            other => Err(ApiError::invalid_request(format!(
                // task 3301: 反射する値は資格情報を伏せる
                "thinking: unsupported value {:?} (off/brief/full)",
                redact_credential_tokens(other)
            ))),
        },
        Some(serde_json::Value::Object(m)) => match m.get("type").and_then(|t| t.as_str()) {
            Some("enabled") => Ok(Thinking::Off),
            Some("disabled") => Ok(Thinking::Off),
            other => Err(ApiError::invalid_request(format!(
                // task 3301: 反射する値は資格情報を伏せる
                "thinking.type: unsupported value {:?} (enabled/disabled)",
                other.map(redact_credential_tokens)
            ))),
        },
        Some(other) => Err(ApiError::invalid_request(format!(
            // task 3301: 配列 / オブジェクトの入れ子まで伏せる
            "thinking must be a string (off/brief/full) or an object with a string \"type\" (enabled/disabled), got {:?}",
            redact_json_value_deep(other)
        ))),
    }
}

/// thinking=brief の実効 system を組む (誘導文を system 冒頭へ注入。
/// 既存 system は保持・未指定/空なら誘導文単独の system になる)。
pub fn brief_system(system: Option<String>) -> Option<String> {
    Some(match system {
        Some(s) if !s.is_empty() => format!("{THINKING_BRIEF_INSTRUCTION}\n\n{s}"),
        _ => THINKING_BRIEF_INSTRUCTION.to_string(),
    })
}

/// s67b: 実効 temperature に serve 側の上限を適用する。
/// `cap` が None なら要求値をそのまま返す (従来と完全に同一)。
/// `cap` が Some(c) のときは、未指定 (sampler 既定 1.0) も含めて c で頭打ちにする。
pub(crate) fn apply_temperature_cap(requested: Option<f32>, cap: Option<f32>) -> Option<f32> {
    match cap {
        None => requested,
        Some(c) => Some(requested.unwrap_or(1.0).min(c)),
    }
}

/// s56 (T2): 反復抑止の追加パラメータを検証して正規化する。
///
/// - `frequency_penalty` / `presence_penalty`: OpenAI 互換。有限値のみ受理
///   (NaN/inf は 400)。符号は OpenAI 同様に許す (−2.0..2.0 を推奨するが、
///   範囲外もサーバーは拒否せず素通しする = 既存 temperature と同じ作法)。
///   `0.0` は無効 (no-op) として `None` に正規化する。
/// - `no_repeat_ngram_size`: **1 以下は 400** — `n == 1` は「直前トークン自身を
///   禁止」という別の意味になり、無効 (None) と区別が付かないため明示的に弾く
///   (HF / llama.cpp はいずれも n>=2 を要求する)。上限 `MAX_NGRAM_SIZE` 超も 400
///   (指定ミスを黙って飲まない)。
/// - 未指定はすべて `None` = 適用なし = 既定経路とビット一致。
pub fn parse_anti_repetition(req: &MessagesRequest) -> Result<GenAntiRepetition, ApiError> {
    let fin = |v: Option<f32>, name: &str| -> Result<Option<f32>, ApiError> {
        match v {
            None => Ok(None),
            Some(x) if !x.is_finite() => Err(ApiError::invalid_request(format!(
                "{name} must be a finite number (got {x})"
            ))),
            Some(0.0) => Ok(None),
            Some(x) => Ok(Some(x)),
        }
    };
    if let Some(p) = req.repetition_penalty {
        if !p.is_finite() {
            return Err(ApiError::invalid_request(format!(
                "repetition_penalty must be a finite number (got {p})"
            )));
        }
    }
    let n = match req.no_repeat_ngram_size {
        None => None,
        // 0 は「n-gram が作れない」ので無効扱い (明示的な 0 は許可しない: 1 と同様 400)
        Some(n) if n < 2 => {
            return Err(ApiError::invalid_request(format!(
                "no_repeat_ngram_size must be >= 2 (got {n}); omit the field to disable"
            )))
        }
        Some(n) if n > MAX_NGRAM_SIZE => {
            return Err(ApiError::invalid_request(format!(
                "no_repeat_ngram_size must be <= {MAX_NGRAM_SIZE} (got {n})"
            )))
        }
        Some(n) => Some(n),
    };
    Ok(GenAntiRepetition {
        frequency: fin(req.frequency_penalty, "frequency_penalty")?,
        presence: fin(req.presence_penalty, "presence_penalty")?,
        no_repeat_ngram_size: n,
    })
}

/// no_repeat_ngram_size の上限 (これより長い n は文脈長でも no-op になり、
/// 悪意/事故で巨大な語彙外サイズを渡されるのを防ぐ)。
pub const MAX_NGRAM_SIZE: usize = 1024;

/// `parse_anti_repetition` の出力 (GenParams へ渡す正規化済み値)
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GenAntiRepetition {
    pub frequency: Option<f32>,
    pub presence: Option<f32>,
    pub no_repeat_ngram_size: Option<usize>,
}

/// tools 定義の検証 (name 非空・input_schema は object)。
/// 正常ならテンプレートへ渡す Qwen (HF) 形式の配列を返す。
pub fn validate_tools(tools: &[ToolDef]) -> Result<serde_json::Value, ApiError> {
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        if t.name.trim().is_empty() {
            return Err(ApiError::invalid_request(
                "tools[].name must be a non-empty string",
            ));
        }
        if !t.input_schema.is_object() {
            return Err(ApiError::invalid_request(format!(
                "tools[{}].input_schema must be an object",
                redact_credential_tokens(&t.name)
            )));
        }
        out.push(json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description.clone().unwrap_or_default(),
                "parameters": t.input_schema,
            }
        }));
    }
    Ok(json!(out))
}

/// Anthropic `tools[].description` のバイト上限。巨大 description はプロンプトを
/// 押し出し、リクエストごとに KV/トークン枠を浪費するため 400 で弾く
/// (`json_schema::MAX_SCHEMA_BYTES` と同じ 16 KiB を上限の根拠にする)。
pub const MAX_TOOL_DESCRIPTION_BYTES: usize = 16 * 1024;

/// Anthropic `/v1/messages*` 固有の tools 検証。
///
/// - `tools[].name` は会話内で一意 (Anthropic 実 API と同じ。重複は 400)
/// - `tools[].description` は [`MAX_TOOL_DESCRIPTION_BYTES`] 以下
///
/// `validate_tools` は OpenAI / Ollama 経路と共有のため、重複名の拒否は
/// ここでだけ課す (OpenAI 経路は重複名を受理する既存契約を維持する)。
fn validate_anthropic_tools(tools: &[ToolDef]) -> Result<(), ApiError> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(tools.len());
    for t in tools {
        if !seen.insert(t.name.as_str()) {
            return Err(ApiError::invalid_request(format!(
                "tools[].name: duplicate tool name {:?}",
                redact_credential_tokens(&t.name)
            )));
        }
        if let Some(d) = &t.description {
            if d.len() > MAX_TOOL_DESCRIPTION_BYTES {
                return Err(ApiError::invalid_request(format!(
                    "tools[{}].description is too large ({} bytes; max {})",
                    redact_credential_tokens(&t.name),
                    d.len(),
                    MAX_TOOL_DESCRIPTION_BYTES
                )));
            }
        }
    }
    Ok(())
}

/// Anthropic 形式の入力メッセージ 1 件 (`role` + `content` ブロック)。
#[derive(Deserialize)]
pub struct InMessage {
    pub role: String,
    pub content: serde_json::Value,
}

impl InMessage {
    /// content: 文字列 or content blocks のテキスト化 (tools 対応)。
    /// `tool_use_ids` はここまでの会話で現れた tool_use の id 集合 (重複/未知参照の検証用)。
    ///
    /// - assistant の tool_use block → 公式テンプレートと同一形式の
    ///   `<tool_call>` XML テキストへ変換 (モデル出力と同一形式で履歴に織り込む)
    /// - user の tool_result block → `<tool_response>` で包んで user テキストへ
    ///   (公式テンプレートの multi_step_tool 判定は「trim 後の user content が
    ///   `<tool_response>` で始まり `<\/tool_response>` で終わる」ことなので
    ///   tool_result のみのメッセージはその形になる)
    fn to_text(&self, tool_use_ids: &mut HashSet<String>) -> Result<String, ApiError> {
        match &self.content {
            serde_json::Value::String(s) => Ok(s.clone()),
            serde_json::Value::Array(blocks) => {
                // task 1706: Anthropic は空の content 配列を受理しない
                // (`messages[].content: at least 1 item`)。黙って空文字の
                // user メッセージとして生成へ流さず 400 にする。
                if blocks.is_empty() {
                    return Err(ApiError::invalid_request(
                        "messages[].content: at least one content block is required",
                    ));
                }
                let mut out = String::new();
                for b in blocks {
                    match b.get("type").and_then(|v| v.as_str()) {
                        Some("text") => {
                            // 従来経路: text block は無条件で連結 (tools 無しリクエストで
                            // 結果が変わらないように区切り挿入はしない)
                            // task 2734: `text` は文字列必須。旧実装は欠落 / null /
                            // 非文字列を `unwrap_or_default()` で空文字に潰しており、
                            // 内容がプロンプトから静かに消えていた (system block の
                            // task 991 と同じ理由で 400 にする)。空文字列は受理する。
                            let text = match b.get("text") {
                                Some(serde_json::Value::String(t)) => t.as_str(),
                                None | Some(serde_json::Value::Null) => {
                                    return Err(ApiError::invalid_request(
                                        "messages[].content[].text: text blocks require a string \"text\" field",
                                    ))
                                }
                                Some(_) => {
                                    return Err(ApiError::invalid_request(
                                        "messages[].content[].text: must be a string",
                                    ))
                                }
                            };
                            out.push_str(text);
                        }
                        Some("tool_use") => {
                            if self.role != "assistant" {
                                return Err(ApiError::invalid_request(
                                    "tool_use block is only allowed in assistant messages",
                                ));
                            }
                            let id = b
                                .get("id")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| {
                                    ApiError::invalid_request(
                                        "tool_use.id must be a non-empty string",
                                    )
                                })?;
                            if !tool_use_ids.insert(id.to_string()) {
                                return Err(ApiError::invalid_request(format!(
                                    "tool_use.id: duplicate id {:?}",
                                    redact_credential_tokens(id)
                                )));
                            }
                            let name = b
                                .get("name")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| {
                                    ApiError::invalid_request(
                                        "tool_use.name must be a non-empty string",
                                    )
                                })?;
                            let input = match b.get("input") {
                                // task 1706: `input` 省略は引数なしツールとして
                                // `{}` を許容 (従来挙動)。明示 `null` は object
                                // でないので 400 (Anthropic も同じ)。
                                None => json!({}),
                                Some(v) if v.is_object() => v.clone(),
                                Some(_) => {
                                    return Err(ApiError::invalid_request(
                                        "tool_use.input must be an object",
                                    ))
                                }
                            };
                            if !out.is_empty() {
                                out.push_str("\n\n");
                            }
                            out.push_str(&tool_use_to_xml(name, &input));
                        }
                        Some("tool_result") => {
                            if self.role != "user" {
                                return Err(ApiError::invalid_request(
                                    "tool_result block is only allowed in user messages",
                                ));
                            }
                            let tuid = b
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| {
                                    ApiError::invalid_request(
                                        "tool_result.tool_use_id must be a non-empty string",
                                    )
                                })?;
                            if !tool_use_ids.contains(tuid) {
                                return Err(ApiError::invalid_request(format!(
                                    "tool_result.tool_use_id {:?} does not match any tool_use block in a previous assistant message",
                                    redact_credential_tokens(tuid)
                                )));
                            }
                            // task 1061: Anthropic 仕様で `is_error` は省略可能な
                            // boolean。型違いは実 API と同じく 400。値自体は履歴
                            // テキストへ織り込まない (Qwen3.5 テンプレートの
                            // multi_step_tool 判定は `<tool_response>` 包みだけを見る)。
                            match b.get("is_error") {
                                None | Some(serde_json::Value::Bool(_)) => {}
                                Some(_) => {
                                    return Err(ApiError::invalid_request(
                                        "tool_result.is_error must be a boolean",
                                    ))
                                }
                            }
                            let body = match b.get("content") {
                                None | Some(serde_json::Value::Null) => String::new(),
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(serde_json::Value::Array(items)) => {
                                    let mut s = String::new();
                                    for it in items {
                                        if it.get("type").and_then(|t| t.as_str()) == Some("text")
                                        {
                                            // task 1061: text block の `text` は
                                            // 実 API と同じく文字列のみ受理 (欠落 /
                                            // null は空文字)。型違いは 400。
                                            let text = match it.get("text") {
                                                None | Some(serde_json::Value::Null) => "",
                                                Some(serde_json::Value::String(t)) => {
                                                    t.as_str()
                                                }
                                                Some(_) => {
                                                    return Err(ApiError::invalid_request(
                                                        "tool_result.content[].text must be a string",
                                                    ))
                                                }
                                            };
                                            s.push_str(text);
                                        } else {
                                            return Err(ApiError::invalid_request(format!(
                                                "unsupported tool_result content block type: {:?} (text blocks only)",
                                                it.get("type").map(redact_json_value)
                                            )));
                                        }
                                    }
                                    s
                                }
                                Some(_) => {
                                    return Err(ApiError::invalid_request(
                                        "tool_result.content must be a string or an array of text blocks",
                                    ))
                                }
                            };
                            if !out.is_empty() {
                                out.push('\n');
                            }
                            out.push_str(&format!(
                                "<tool_response>\n{}\n</tool_response>",
                                body
                            ));
                        }
                        other => {
                            return Err(ApiError::invalid_request(format!(
                                "unsupported content block type: {:?} (text/tool_use/tool_result blocks only)",
                                other.map(redact_credential_tokens)
                            )))
                        }
                    }
                }
                Ok(out)
            }
            _ => Err(ApiError::invalid_request(
                "messages[].content must be a string or an array of content blocks",
            )),
        }
    }
}

/// tool_use block を公式テンプレート (Qwen3.5) がモデルに出力させる
/// `<tool_call>` XML 形式へ変換する (履歴織り込み用。モデル自身の出力と同一形式)。
/// 非文字列値は tojson 相当の JSON 直列化、文字列値は raw のまま (公式テンプレート準拠)。
///
/// P797: OpenAI 経路 (openai.rs) の assistant `tool_calls` 履歴もこの形式へ写す
/// (モデルが見る履歴を `/v1/messages` と同一にするため crate 内に公開)。
pub(crate) fn tool_use_to_xml(name: &str, input: &serde_json::Value) -> String {
    let mut s = format!("<tool_call>\n<function={name}>\n");
    if let Some(obj) = input.as_object() {
        for (k, v) in obj {
            s.push_str(&format!("<parameter={k}>\n"));
            match v {
                serde_json::Value::String(raw) => s.push_str(raw),
                other => s.push_str(&other.to_string()),
            }
            s.push_str("\n</parameter>\n");
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// system: 文字列 or `[{type:"text", text: "..."}]`
///
/// task 991: ブロック配列の検証を厳格化する (以前は text 以外のブロックを
/// 黙って読み飛ばし、`text` の欠落や空文字も空文字として通していた)。
/// - ブロックはオブジェクトであること (`system[i]: each block must be an object`)
/// - `type` は **"text" のみ**。`image` / `document` などのマルチモーダル
///   ブロックはテキスト専用モデルでは解釈できないため 400 で明示的に拒否する
///   (黙って落とすとプロンプトから静かに内容が消える)。
/// - `text` は文字列で、かつ非空白であること (空 text ブロックは 400)。
/// - 複数ブロックは出現順に連結する (区切り文字は挟まない。単一ブロックの
///   既存経路と同一のプロンプトになり、`cache_control` は従来どおり無視する)。
/// - 空配列は「system 無し」ではなく空文字列の system として扱う (既存挙動)。
///
/// エラーはすべて `400 invalid_request_error` の Anthropic 封筒になる
/// (`ApiError::invalid_request` は `error.type = "invalid_request_error"`)。
fn system_to_text(v: &Option<serde_json::Value>) -> Result<Option<String>, ApiError> {
    match v {
        None => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s.clone())),
        Some(serde_json::Value::Array(blocks)) => {
            let mut out = String::new();
            for (i, b) in blocks.iter().enumerate() {
                if !b.is_object() {
                    return Err(ApiError::invalid_request(format!(
                        "system[{i}]: each block must be an object"
                    )));
                }
                let ty = b.get("type").and_then(|t| t.as_str()).ok_or_else(|| {
                    ApiError::invalid_request(format!(
                        "system[{i}].type: must be a string (text blocks only)"
                    ))
                })?;
                if ty != "text" {
                    return Err(ApiError::invalid_request(format!(
                        "system[{i}].type: unsupported value {:?} (text blocks only)",
                        redact_credential_tokens(ty)
                    )));
                }
                let text = b.get("text").and_then(|t| t.as_str()).ok_or_else(|| {
                    ApiError::invalid_request(format!(
                        "system[{i}].text: must be a string"
                    ))
                })?;
                if text.trim().is_empty() {
                    return Err(ApiError::invalid_request(format!(
                        "system[{i}].text: text blocks must be non-empty"
                    )));
                }
                out.push_str(text);
            }
            Ok(Some(out))
        }
        Some(_) => Err(ApiError::invalid_request(
            "system must be a string or an array of text blocks",
        )),
    }
}

// ---------- tool use: モデル出力からの tool_call 抽出 ----------

/// 抽出された 1 件の tool call (input は Anthropic の `input` オブジェクト)
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedToolCall {
    pub name: String,
    pub input: serde_json::Value,
}

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// モデル出力テキストから完全な `&lt;tool_call&gt;` block を抽出する。
///
/// 戻り値は (tool_call block を完全に除去+trim した残りテキスト, 抽出された呼び出し列)。
/// - block 単位で独立にパースし、パースに成功した block だけ除去する
///   (失敗 block はテキストとして残す。モデルが形式例を出した場合への防御)
/// - 未完結 (閉じ tag 無し) は block とみなさずテキストとして残す
/// - 対応形式: 公式テンプレートの XML 形式
///   `&lt;tool_call&gt;\n&lt;function=name&gt;\n&lt;parameter=k&gt;\nvalue\n&lt;/parameter&gt;\n&lt;/function&gt;\n&lt;/tool_call&gt;`
///   と JSON 形式 `{"name":..., "arguments":{...}}` ("parameters"/"input" も受ける)
pub fn extract_tool_calls(text: &str) -> (String, Vec<ExtractedToolCall>) {
    let mut calls = Vec::new();
    let mut keep = String::with_capacity(text.len());
    let mut pos = 0usize;
    while let Some(s) = text[pos..].find(TOOL_CALL_OPEN) {
        let s = pos + s;
        keep.push_str(&text[pos..s]);
        let inner_start = s + TOOL_CALL_OPEN.len();
        let Some(e_rel) = text[inner_start..].find(TOOL_CALL_CLOSE) else {
            // 未完結: 残り全体をテキストとして残す
            keep.push_str(&text[s..]);
            pos = text.len();
            break;
        };
        let inner = &text[inner_start..inner_start + e_rel];
        pos = inner_start + e_rel + TOOL_CALL_CLOSE.len();
        match parse_tool_call_inner(inner) {
            Some(c) => calls.push(c),
            None => keep.push_str(&text[s..pos]),
        }
    }
    keep.push_str(&text[pos..]);
    (keep.trim().to_string(), calls)
}

/// tool_call block の中身 (open/close 間) をパースする。失敗は None。
fn parse_tool_call_inner(inner: &str) -> Option<ExtractedToolCall> {
    let inner = inner.trim();
    // 1) XML 形式: <function=NAME> ... </function>
    if let Some(body) = inner.strip_prefix("<function=").and_then(|r| r.strip_suffix("</function>"))
    {
        let gt = body.find('>')?;
        let name = body[..gt].trim();
        if name.is_empty() {
            return None;
        }
        let mut input = serde_json::Map::new();
        let mut rest = &body[gt + 1..];
        while let Some(p) = rest.find("<parameter=") {
            let after = &rest[p + "<parameter=".len()..];
            let gt = after.find('>')?;
            let key = after[..gt].trim();
            if key.is_empty() {
                return None;
            }
            let vstart = gt + 1;
            let vend_rel = after[vstart..].find("</parameter>")?;
            let raw = &after[vstart..vstart + vend_rel];
            rest = &after[vstart + vend_rel + "</parameter>".len()..];
            input.insert(key.to_string(), parse_param_value(raw));
        }
        return Some(ExtractedToolCall {
            name: name.to_string(),
            input: serde_json::Value::Object(input),
        });
    }
    // 2) JSON 形式: {"name": ..., "arguments"|"parameters"|"input": {...}}
    let v: serde_json::Value = serde_json::from_str(inner).ok()?;
    let obj = v.as_object()?;
    let name = obj.get("name")?.as_str()?;
    if name.is_empty() {
        return None;
    }
    let args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .or_else(|| obj.get("input"));
    let input = match args {
        None => serde_json::Map::new(),
        // 非オブジェクト (文字列/配列/null/数値) は形式不一致として None。
        // 以前は `is_object()` 確認後の `unwrap()` で、条件と panic が離れていた。
        Some(a) => a.as_object()?.clone(),
    };
    Some(ExtractedToolCall {
        name: name.to_string(),
        input: serde_json::Value::Object(input),
    })
}

/// `<parameter=k>` の値を復元する。JSON 値 (数値/真偽/null/object/array/引用文字列)
/// としてパースできればその値、できなければ raw 文字列。
/// 公式テンプレートは非文字列値を tojson し文字列値を raw 出力するため、
/// テンプレートに値を渡した際の `tojson | safe` と一致する規則。
fn parse_param_value(raw: &str) -> serde_json::Value {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw.trim()) {
        return v;
    }
    // テンプレートが付与する前後の改行 1 つずつを落として生文字列として返す
    let s = raw.strip_prefix('\n').unwrap_or(raw);
    let s = s.strip_suffix('\n').unwrap_or(s);
    serde_json::Value::String(s.to_string())
}

/// tool_use block の id (`toolu_` + 24hex)。msg id と同一の乱数経路。
pub(crate) fn new_tool_id() -> String {
    let mut rng = rand::thread_rng();
    let id: String = (0..24).map(|_| format!("{:x}", rng.gen::<u8>() % 16)).collect();
    format!("toolu_{id}")
}

// ---------- ルーター ----------

/// 既定の CORS 設定でサーバーの [`Router`] を構築する。
pub fn router(state: Arc<AppState>) -> Router {
    // task 916: 既定は「ループバック (localhost / 127.0.0.1 / [::1]) の任意ポート」
    // だけを許可する。既存のローカルブラウザからのアクセスはそのまま通り、
    // 任意の外部オリジンは開かない。
    router_with_cors(state, CorsConfig::default())
}

/// task 916: CORS 設定を明示してルーターを組む。
///
/// task 931: レート制限は env (`DENNO_RATE_LIMIT_RPM` / `DENNO_RATE_LIMIT_BURST`)
/// から解決する。明示的に差し替えたいときは [`router_with_rate_limit`] を使う。
pub fn router_with_cors(state: Arc<AppState>, cors: CorsConfig) -> Router {
    router_with_rate_limit(state, cors, ratelimit::RateLimiter::from_env())
}

/// task 931: レート制限器を明示してルーターを組む。
///
/// 層の順序は外側から `log_requests` → レート制限 → CORS → ルート。429 も
/// CORS ヘッダと `x-request-id` を伴って返る (プリフライトは CORS 層が先に
/// 204 を返すのでトークンを消費しない)。
pub fn router_with_rate_limit(
    state: Arc<AppState>,
    cors: CorsConfig,
    limiter: ratelimit::RateLimiter,
) -> Router {
    // task 946: ボディ上限は env (`DENNO_MAX_BODY_MB`) → 既定 16 MiB。
    // 明示指定は [`router_with_body_limit`] を使う。
    router_with_body_limit(state, cors, limiter, resolve_max_body_bytes(None))
}

/// task 946: ボディ上限 (byte) を明示してルーターを組む。
///
/// 上限を超えるボディは HTTP 413 を `application/json` の
/// `{"type":"error","error":{...}}` 封筒で返す。
pub fn router_with_body_limit(
    state: Arc<AppState>,
    cors: CorsConfig,
    limiter: ratelimit::RateLimiter,
    max_body_bytes: usize,
) -> Router {
    router_with_request_timeouts(
        state,
        cors,
        limiter,
        max_body_bytes,
        RequestTimeouts::disabled(),
    )
}

/// task 1076: リクエスト期限 (ボディ読み込み / ハンドラ実行) の設定。
///
/// どちらも `None` = 無効 = 従来と完全に同一の挙動。有効にしたときの応答は
/// プロトコル別の封筒 ([`protocol_error_response`]) で返す:
///
/// - [`RequestTimeouts::read_body`] 超過 → **408 Request Timeout**
///   (クライアントがボディを送り切らなかった)
/// - [`RequestTimeouts::handler`] 超過 → **504 Gateway Timeout**
///   (エンジン (上流) が期限内に応答しなかった)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestTimeouts {
    /// ボディ読み込みの上限。
    pub read_body: Option<std::time::Duration>,
    /// ハンドラ (ルート) 実行の上限。
    pub handler: Option<std::time::Duration>,
}

impl RequestTimeouts {
    /// 両方とも無効 (既定)。
    pub const fn disabled() -> Self {
        Self { read_body: None, handler: None }
    }

    /// どちらかが有効か。
    pub fn is_enabled(&self) -> bool {
        self.read_body.is_some() || self.handler.is_some()
    }
}

/// task 1076: リクエスト期限を明示してルーターを組む。
///
/// 期限の層はボディ上限 (`DefaultBodyLimit` / `body_limit_middleware`) と
/// レート制限より内側 (ルート寄り) に置く。したがって 413 / 429 は従来どおり
/// 先に返り、期限の対象になるのは「受け付けたリクエストの読み込みと実行」だけ。
pub fn router_with_request_timeouts(
    state: Arc<AppState>,
    cors: CorsConfig,
    limiter: ratelimit::RateLimiter,
    max_body_bytes: usize,
    timeouts: RequestTimeouts,
) -> Router {
    router_with_request_timeouts_and_limits(
        state,
        cors,
        limiter,
        max_body_bytes,
        timeouts,
        RequestLimits { max_items: resolve_max_request_items(None) },
    )
}

/// task 3844: ボディ上限・期限・構造上限をすべて明示してルーターを組む。
pub fn router_with_limits(
    state: Arc<AppState>,
    cors: CorsConfig,
    limiter: ratelimit::RateLimiter,
    max_body_bytes: usize,
    limits: RequestLimits,
) -> Router {
    router_with_request_timeouts_and_limits(
        state,
        cors,
        limiter,
        max_body_bytes,
        RequestTimeouts::disabled(),
        limits,
    )
}

/// task 3844: [`router_with_request_timeouts`] + 構造上限。既存の呼び出し元は
/// 既定値 (CLI/env 未指定 = 4096) のまま [`router_with_request_timeouts`] を使う。
pub fn router_with_request_timeouts_and_limits(
    state: Arc<AppState>,
    cors: CorsConfig,
    limiter: ratelimit::RateLimiter,
    max_body_bytes: usize,
    timeouts: RequestTimeouts,
    limits: RequestLimits,
) -> Router {
    let cors = Arc::new(cors);
    let limiter = Arc::new(limiter);
    let mut router = Router::new()
        .route("/health", get(health))
        // P877: Prometheus のスクレイプ先 (認証は /health と同じく不要)。
        .route("/metrics", get(metrics_endpoint))
        // P817: readiness。モデルロード済み + ワーカー生存 + drain していない
        // ときだけ 200 (それ以外は 503)。liveness の /health とは別物。
        .route("/ready", get(ready))
        .route("/v1/models", get(models))
        // task 961: `GET /v1/models/:id`。仕様 (`docs/openapi.yaml` の
        // `GET /v1/models/{id}`) と 1:1 なので、他のルートと同じくここで登録する。
        .route("/v1/models/:id", get(openai::model_by_id))
        // task 926: prefix cache の管理 (`/v1/cache/stats` / `DELETE /v1/cache`)。
        // パスは定数 (`CACHE_STATS_PATH` / `CACHE_FLUSH_PATH`)。task 1026 から
        // `tests/openapi_contract.rs` が定数登録も解決して仕様と突き合わせる。
        .merge(cache_admin_router())
        .route("/v1/messages", post(messages))
        // P805: Anthropic 互換のトークン数見積り (prefill しない)
        .route("/v1/messages/count_tokens", post(count_tokens))
        // P793: OpenAI 互換 (同じ Scheduler / chat template / KV prefix cache を通す)
        .route("/v1/chat/completions", post(openai::chat_completions))
        // P837: OpenAI 旧 Completions (chat template を通さない raw prompt)
        .route("/v1/completions", post(openai::completions))
        // P841: Ollama 互換 (NDJSON。同じ Scheduler / chat template / KV を通す)
        .route("/api/tags", get(ollama::tags))
        .route("/api/version", get(ollama::version))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        // task 996: `/api/show` (POST) と `/api/ps` (GET) は ollama.rs の
        // サブルータ側で登録する。task 1026 で `docs/openapi.yaml` にも載せ、
        // `tests/openapi_contract.rs` は ollama.rs の `.route("` 行も読む。
        .merge(ollama::admin_router())
        // P13: 推論テレメトリの WebSocket ストリーム (denno-trace)。
        // Anthropic 互換 API とは別系統で、互換性には影響しない。
        //
        // task 3144: `get()` は HEAD を暗黙に受ける。HEAD の扱いは
        // `telemetry_ws` 側で揃える (抽出器の 405 は Allow を欠くため)。
        .route("/v1/telemetry/ws", get(telemetry_ws))
        // task 916: 未知ルート (404) と未対応メソッド (405) も空ボディではなく
        // OpenAI 形式の JSON 封筒で返す。`.layer()` より前に置くことで、
        // 下の log_requests / CORS の層がこの 2 つにも掛かる。
        .fallback(route_not_found)
        .method_not_allowed_fallback(method_not_allowed);

    // task 3844: 構造上限は最も内側の層で `Extension` として渡す
    // (ハンドラは配列を読む直前に `RequestLimits::check_items` で判定する)。
    router = router.layer(axum::extract::Extension(limits));

    // task 1076: リクエスト期限。層はルートに最も近い位置 (最初の `.layer()`)。
    // 後から足す `.layer()` ほど外側なので、ハンドラ期限 → ボディ期限の順に
    // 足す (ボディ期限がいちばん外 = 408 がボディ読み込みだけを見る)。
    if let Some(limit) = timeouts.handler {
        router = router.layer(axum::middleware::from_fn(move |req, next| async move {
            handler_timeout_middleware(req, next, limit).await
        }));
    }
    if let Some(limit) = timeouts.read_body {
        router = router.layer(axum::middleware::from_fn(move |req, next| async move {
            body_read_timeout_middleware(req, next, limit, max_body_bytes).await
        }));
    }
    router
        // task 946: ボディ上限。`DefaultBodyLimit` は抽出器 (Bytes / Json) に
        // 効き、413 はすぐ外側の `body_limit_middleware` が JSON 封筒へ包む。
        .layer(axum::extract::DefaultBodyLimit::max(max_body_bytes))
        .layer(axum::middleware::from_fn(move |req, next| async move {
            body_limit_middleware(req, next, max_body_bytes).await
        }))
        // task 931: レート制限。CORS 層より内側 (コード上は先) に置くことで、
        // 429 にも Allow-Origin などの CORS ヘッダが付く。
        .layer(axum::middleware::from_fn(move |req, next| {
            let limiter = limiter.clone();
            async move { rate_limit_middleware(limiter, req, next).await }
        }))
        .layer(axum::middleware::from_fn(move |req, next| {
            let cors = cors.clone();
            async move { cors_middleware(cors, req, next).await }
        }))
        .layer(axum::middleware::from_fn(log_requests))
        // task 1036: 最も外側で全応答 (404 / 405 / 413 / 429 / SSE を含む) に
        // ヘッダ衛生 (nosniff / cache-control / x-accel-buffering / charset) を付ける。
        .layer(axum::middleware::from_fn(header_hygiene))
        .with_state(state)
}

/// task 1076: ボディ読み込みの期限。超過は 408 Request Timeout。
///
/// 上限 ([`resolve_max_body_bytes`]) を超えたボディはここで 413 に落とす
/// (抽出器の 413 と同じ封筒なので、有効時も外部契約は変わらない)。
async fn body_read_timeout_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
    limit: std::time::Duration,
    max_body_bytes: usize,
) -> Response {
    let proto = protocol_for_path(req.uri().path());
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    let collected = match tokio::time::timeout(limit, axum::body::to_bytes(body, max_body_bytes))
        .await
    {
        Ok(Ok(bytes)) => bytes,
        // ボディが上限超過 (chunked で Content-Length が無い場合)。
        Ok(Err(_)) => return payload_too_large_response_for(&path, max_body_bytes),
        Err(_) => {
            return protocol_error_response(
                proto,
                StatusCode::REQUEST_TIMEOUT,
                "api_error",
                &format!(
                    "request timeout: the request body was not received within {:.1}s",
                    limit.as_secs_f64()
                ),
                None,
                None,
            )
        }
    };
    let req = axum::extract::Request::from_parts(parts, axum::body::Body::from(collected));
    next.run(req).await
}

/// task 1076: ハンドラ実行の期限。超過は 504 Gateway Timeout。
///
/// 期限を過ぎたらハンドラの future を落とす。ワーカーから見るとクライアント
/// 切断と同じ扱いになり、次のステップ境界で KV スロットが解放される。
async fn handler_timeout_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
    limit: std::time::Duration,
) -> Response {
    let proto = protocol_for_path(req.uri().path());
    match tokio::time::timeout(limit, next.run(req)).await {
        Ok(resp) => resp,
        Err(_) => protocol_error_response(
            proto,
            StatusCode::GATEWAY_TIMEOUT,
            "api_error",
            &format!(
                "gateway timeout: no response from the engine within {:.1}s; \
                 the request was abandoned (retry later)",
                limit.as_secs_f64()
            ),
            None,
            None,
        ),
    }
}

// ---------- task 916: CORS ----------

/// `DENNO_CORS_ORIGIN` の env 名。
pub const CORS_ORIGIN_ENV: &str = "DENNO_CORS_ORIGIN";

/// プリフライトで許可するメソッド。
const CORS_ALLOW_METHODS: &str = "GET, POST, OPTIONS";

/// `Access-Control-Request-Headers` が無いときのプリフライト応答に入れる
/// 許可ヘッダ (denno の API が実際に読むもの)。
const CORS_ALLOW_HEADERS: &str =
    "content-type, x-api-key, authorization, anthropic-version, x-request-id";

/// プリフライト結果のキャッシュ秒数。
const CORS_MAX_AGE_SECS: &str = "86400";

/// 非ストリーミング応答で JS から読ませるヘッダ (task 911 の計測ヘッダ)。
const CORS_EXPOSE_HEADERS: &str = "x-request-id, x-denno-ttft-ms, x-denno-decode-tps";

/// task 916: CORS の解決結果。
///
/// 既定 ([`Default`]) は「ループバックの任意ポートだけ許可」。サーバは
/// 127.0.0.1 で待ち受けるのが既定なので、ローカルブラウザ (denno-view など)
/// からのアクセスはそのままで、外部オリジンへはヘッダを出さない。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorsConfig {
    /// `*`: 任意オリジンを許可する (`Access-Control-Allow-Origin: *`)。
    pub allow_any: bool,
    /// 明示許可するオリジン (小文字・末尾スラッシュ無しに正規化済み)。
    pub origins: Vec<String>,
    /// `http(s)://localhost` / `127.0.0.1` / `[::1]` を任意ポートで許可する。
    pub allow_loopback: bool,
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self { allow_any: false, origins: Vec::new(), allow_loopback: true }
    }
}

impl CorsConfig {
    /// この設定で `origin` を許可するか。
    pub fn allows(&self, origin: &str) -> bool {
        if self.allow_any {
            return true;
        }
        let o = normalize_origin(origin);
        // task 2496: `Origin: null` はサンドボックス iframe / `data:` / `file:`
        // から誰でも名乗れる不透明オリジンなので、明示一覧に `null` が入って
        // いても echo しない (`Access-Control-Allow-Origin: null` は事実上の
        // ワイルドカードになる)。`*` は従来どおり `*` を返し、資格情報を
        // 許可しないので影響しない。
        if o == "null" {
            return false;
        }
        if self.origins.iter().any(|x| x == &o) {
            return true;
        }
        self.allow_loopback && is_loopback_origin(&o)
    }
}

/// オリジン文字列の比較用正規化 (小文字化 + 末尾スラッシュ除去)。
/// `<scheme>://<host>` の scheme / host は ASCII 大文字小文字を区別しない。
fn normalize_origin(origin: &str) -> String {
    origin.trim().trim_end_matches('/').to_ascii_lowercase()
}

/// `scheme://host[:port]` から見てループバックのオリジンか。
/// `http`/`https` 以外の scheme と、ホストがループバック名でないものは false。
fn is_loopback_origin(normalized: &str) -> bool {
    let Some(rest) = normalized
        .strip_prefix("http://")
        .or_else(|| normalized.strip_prefix("https://"))
    else {
        return false;
    };
    if let Some(port) = rest.strip_prefix("[::1]") {
        return port.is_empty() || is_port_suffix(port);
    }
    match rest.rsplit_once(':') {
        Some((host, port)) => matches!(host, "localhost" | "127.0.0.1") && is_valid_port(port),
        None => matches!(rest, "localhost" | "127.0.0.1"),
    }
}

fn is_port_suffix(s: &str) -> bool {
    s.strip_prefix(':').is_some_and(is_valid_port)
}

fn is_valid_port(p: &str) -> bool {
    !p.is_empty() && p.len() <= 5 && p.chars().all(|c| c.is_ascii_digit())
}

/// task 916: CORS 設定を解決する。優先順は CLI (`--cors-origin`) > env。
///
/// - 未指定 / 空: 既定 (ループバックのみ許可)
/// - `*`: 任意オリジン
/// - カンマ区切り: その一覧だけを許可 (ループバック既定は無効化される。
///   明示した一覧にループバックを入れれば従来どおりローカルからも使える)
pub fn resolve_cors_origin(cli: Option<&str>) -> CorsConfig {
    let raw = match cli {
        Some(s) => Some(s.to_string()),
        None => std::env::var(CORS_ORIGIN_ENV).ok(),
    };
    parse_cors_origin(raw.as_deref())
}

/// [`resolve_cors_origin`] の純関数部分 (テスト用)。
pub fn parse_cors_origin(raw: Option<&str>) -> CorsConfig {
    let Some(raw) = raw else { return CorsConfig::default() };
    let raw = raw.trim();
    if raw.is_empty() {
        return CorsConfig::default();
    }
    let mut allow_any = false;
    let mut origins = Vec::new();
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if p == "*" {
            allow_any = true;
        } else {
            origins.push(normalize_origin(p));
        }
    }
    if !allow_any && origins.is_empty() {
        return CorsConfig::default();
    }
    CorsConfig { allow_any, origins, allow_loopback: false }
}

/// task 916: CORS を適用する層。プリフライト (`OPTIONS` +
/// `Access-Control-Request-Method`) は here で完結させ、通常のリクエストは
/// `Access-Control-Allow-Origin` を足してから内側へ渡す。
async fn cors_middleware(
    cfg: Arc<CorsConfig>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    use axum::http::header;
    use axum::http::Method;

    // task 2496: ブラウザは `Origin` を 1 本しか送らない。同名ヘッダが複数ある
    // リクエストは、プロキシやヘッダ密輸で「許可される値」と「許可されない値」
    // を混在させられる (どちらを読むかで判定が変わる) ため、どれも許可判定に
    // 使わない。許可一覧では CORS ヘッダを出さない (`*` は値に依らず `*` を
    // 返し、資格情報を許可しないので曖昧さの影響を受けない)。
    let origin = {
        let mut values = req.headers().get_all(header::ORIGIN).iter();
        match (values.next(), values.next()) {
            (Some(v), None) => v.to_str().ok().map(|s| s.to_string()),
            _ => None,
        }
    };
    let allowed_origin = match &origin {
        Some(o) if cfg.allows(o) => Some(o.clone()),
        _ => None,
    };

    let is_preflight = req.method() == Method::OPTIONS
        && req.headers().contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    if is_preflight {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        if allowed_origin.is_some() || cfg.allow_any {
            let h = resp.headers_mut();
            let value = if cfg.allow_any {
                "*".to_string()
            } else {
                allowed_origin.clone().unwrap_or_default()
            };
            set_cors_header(h, header::ACCESS_CONTROL_ALLOW_ORIGIN, &value);
            set_cors_header(h, header::ACCESS_CONTROL_ALLOW_METHODS, CORS_ALLOW_METHODS);
            let requested = req
                .headers()
                .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
                .and_then(|v| v.to_str().ok())
                .unwrap_or(CORS_ALLOW_HEADERS);
            set_cors_header(h, header::ACCESS_CONTROL_ALLOW_HEADERS, requested);
            set_cors_header(h, header::ACCESS_CONTROL_MAX_AGE, CORS_MAX_AGE_SECS);
            if !cfg.allow_any {
                set_cors_header(h, header::VARY, "Origin");
            }
        }
        return resp;
    }

    let mut resp = next.run(req).await;
    if allowed_origin.is_some() || cfg.allow_any {
        let value = if cfg.allow_any {
            "*".to_string()
        } else {
            allowed_origin.unwrap_or_default()
        };
        let h = resp.headers_mut();
        set_cors_header(h, header::ACCESS_CONTROL_ALLOW_ORIGIN, &value);
        set_cors_header(h, header::ACCESS_CONTROL_EXPOSE_HEADERS, CORS_EXPOSE_HEADERS);
        if !cfg.allow_any {
            set_cors_header(h, header::VARY, "Origin");
        }
    }
    resp
}

fn set_cors_header(
    headers: &mut axum::http::HeaderMap,
    name: axum::http::header::HeaderName,
    value: &str,
) {
    if let Ok(v) = axum::http::HeaderValue::from_str(value) {
        headers.insert(name, v);
    }
}

/// task 1051: OpenAI 互換のパスのうち、denno が実装していないもの。
///
/// クライアント (OpenAI SDK / LangChain / 各種ゲートウェイ) は起動時に
/// `/v1/embeddings` や `/v1/responses` を probe することがある。未知ルートの
/// 404 (`unknown_route`) だと「URL を間違えた」と解釈されるので、ここに載せた
/// パスだけは **501 Not Implemented** の封筒で「経路は正しいが実装が無い」と
/// 明示する。2 番目の要素はクライアント向けの説明 (代替の経路を含む)。
///
/// ルータには `.route(...)` を足さない (fallback で受ける)。理由は
/// `tests/openapi_contract.rs` の `every_router_route_is_documented` が
/// `router()` の `.route("...")` 行と `docs/openapi.yaml` の engine operation を
/// 1:1 で突き合わせており、仕様に無い経路を `.route` すると必ず落ちるため。
/// 実装を足すときは、仕様 (`docs/openapi.yaml`) と一緒に `.route` を登録して
/// ここから外す。
pub const UNIMPLEMENTED_OPENAI_PATHS: &[(&str, &str)] = &[
    (
        "/v1/embeddings",
        "denno serves a generative chat model only and has no embedding model loaded. \
         Use POST /v1/chat/completions or POST /v1/completions instead.",
    ),
    (
        "/v1/responses",
        "denno does not implement the OpenAI Responses API. \
         Use POST /v1/chat/completions (or POST /v1/messages for the Anthropic protocol) instead.",
    ),
];

/// task 1051: 末尾スラッシュだけを落とした比較用のキー。
///
/// `/v1/embeddings/` のような 1 個だけの末尾スラッシュも同じ経路として扱う
/// (`/v1/embeddings//` や中間スラッシュは別物なのでそのまま 404)。
fn unimplemented_key(path: &str) -> &str {
    match path.strip_suffix('/') {
        Some(stripped) if !stripped.is_empty() => stripped,
        _ => path,
    }
}

/// task 1051: 実装していない OpenAI 互換パスなら説明文を返す。
pub fn unimplemented_openai_hint(path: &str) -> Option<&'static str> {
    let key = unimplemented_key(path);
    UNIMPLEMENTED_OPENAI_PATHS
        .iter()
        .find(|(p, _)| *p == key)
        .map(|(_, hint)| *hint)
}

/// task 916: 未知ルートの 404 (OpenAI 形式の JSON 封筒)。
///
/// task 1051: 実装していない既知の OpenAI 経路 (`/v1/embeddings` /
/// `/v1/responses`) だけは 501 の封筒へ振り替える。メソッドは問わない
/// (経路そのものが無いので 405 は立てられない)。
async fn route_not_found(req: axum::extract::Request) -> Response {
    let raw_path = req.uri().path().to_string();
    let method = req.method().clone();
    if let Some(hint) = unimplemented_openai_hint(&raw_path) {
        return openai_error_envelope(
            StatusCode::NOT_IMPLEMENTED,
            "api_error",
            "not_implemented",
            None::<&str>,
            format!(
                "{method} {} is not implemented: {hint}",
                redact_credential_tokens(&raw_path)
            ),
        );
    }
    openai_error_response(
        StatusCode::NOT_FOUND,
        "unknown_route",
        format!(
            "Unknown route: {} {}",
            method,
            redact_credential_tokens(&raw_path)
        ),
    )
}

/// task 916: 既知ルートへの未対応メソッド (405)。
async fn method_not_allowed(req: axum::extract::Request) -> Response {
    method_not_allowed_response(req.method(), req.uri().path())
}

/// task 3144: 405 封筒を method / path から組み立てる。
///
/// `method_not_allowed_fallback` は axum が `Allow` ヘッダを付けるが、
/// ハンドラ側から同じ 405 を返す経路 (WebSocket の HEAD など) では
/// ヘッダが付かないため、呼び出し側で必要なら足す。
fn method_not_allowed_response(method: &axum::http::Method, path: &str) -> Response {
    openai_error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        format!(
            "Method {} not allowed for {}",
            method,
            redact_credential_tokens(path)
        ),
    )
}

// task 3144: `GET /v1/telemetry/ws` の HEAD。`get()` は HEAD を暗黙に受けるが、
// `WebSocketUpgrade` 抽出器が HEAD を 405 で弾くと `method_not_allowed_fallback`
// を通らず `Allow` ヘッダも JSON 封筒も付かない。抽出器の前に HEAD を判定し、
// ルータの他メソッドと同じ 405 (`Allow: GET,HEAD`) に揃える。

/// OpenAI 互換のエラー封筒
/// `{"error":{"message","type","param","code"}}` を組み立てる。
fn openai_error_response(status: StatusCode, code: &str, message: String) -> Response {
    openai_error_envelope(status, "invalid_request_error", code, None::<&str>, message)
}

/// task 1051: `type` と `param` まで指定できる封筒。
///
/// 既存の [`openai_error_response`] は `type = "invalid_request_error"` /
/// `param = null` 固定なので、そのまま委譲する (既存テストの本文形を変えない)。
/// `param` は `None` のとき JSON の `null` を出す (キー自体は常に存在させる)。
fn openai_error_envelope<P: AsRef<str>>(
    status: StatusCode,
    error_type: &str,
    code: &str,
    param: Option<P>,
    message: String,
) -> Response {
    let body = json!({
        "error": {
            "message": message,
            "type": error_type,
            "param": param.map(|p| p.as_ref().to_string()),
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}


// ---------- task 1036: HTTP ヘッダ衛生 ----------

/// task 1036: 推論系のパス (生成内容を含むのでキャッシュ禁止にする)。
///
/// パスは [`router_with_body_limit`] が登録するルートと同じ定数で持つ
/// (クエリは [`is_inference_path`] の呼び出し側で落とす)。
pub const INFERENCE_PATHS: &[&str] = &[
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
];

/// task 1036: 推論系のパスか (完全一致)。
pub fn is_inference_path(path: &str) -> bool {
    INFERENCE_PATHS.contains(&path)
}

/// task 1746: prefix cache 管理のパスか。
///
/// 管理統計と副作用のある flush の応答は、共有キャッシュに残すと
/// 別クライアントへ古い / 他人の状態を見せることになるので `no-store` にする。
/// パスは [`CACHE_STATS_PATH`] / [`CACHE_FLUSH_PATH`] の定数で持つ。
fn is_cache_admin_path(path: &str) -> bool {
    path == CACHE_STATS_PATH || path == CACHE_FLUSH_PATH
}

/// task 1036: 全応答に付けるヘッダ衛生層。
///
/// - `x-content-type-options: nosniff` を全応答に付ける (MIME スニッフィング禁止)。
/// - SSE (`text/event-stream`) は `cache-control: no-store` と
///   `x-accel-buffering: no` (nginx 等のプロキシが chunk を溜めない) を付ける。
///   content-type は `text/event-stream` のまま (SSE は仕様上 UTF-8)。
/// - 推論系の応答と `/metrics`、prefix cache 管理 (`/v1/cache/stats` /
///   `/v1/cache`) は `cache-control: no-store`。
/// - 2xx/3xx の `application/json` / `text/*` は `charset=utf-8` を補う
///   (既に charset があるものは触らない)。
///
/// エラー封筒の `content-type` は既存テストが完全一致で固定しているので
/// そのまま (`application/json`、charset 無し) にする。
async fn header_hygiene(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let path = req.uri().path().to_string();
    let mut resp = next.run(req).await;
    let status = resp.status();
    set_header_str(&mut resp, "x-content-type-options", "nosniff");
    let ct = resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ct.starts_with("text/event-stream") {
        set_header_str(&mut resp, "cache-control", "no-store");
        set_header_str(&mut resp, "x-accel-buffering", "no");
        // content-type は触らない (`text/event-stream` の完全一致を固定する
        // 既存テスト (drain_edge_1274) があるため。SSE は仕様上 UTF-8)。
        return resp;
    }
    if is_inference_path(&path) || path == "/metrics" || is_cache_admin_path(&path) {
        set_header_str(&mut resp, "cache-control", "no-store");
    }
    if status.is_success() && !ct.contains("charset") {
        if ct.starts_with("application/json") {
            set_header_str(&mut resp, "content-type", "application/json; charset=utf-8");
        } else if ct.starts_with("text/") {
            set_header_str(&mut resp, "content-type", &format!("{ct}; charset=utf-8"));
        }
    }
    resp
}

/// task 931: 推論エンドポイントのレート制限層。
///
/// 無効時 (既定) は何もせず素通しする。有効時も /health / /ready / /metrics と
/// 推論以外のパスは消費しない。消費するのは POST だけ (推論ルートは全て POST。
/// OPTIONS のプリフライトや HEAD / GET の 405 でバケットを枯らせない)。
async fn rate_limit_middleware(
    limiter: Arc<ratelimit::RateLimiter>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if limiter.is_enabled() && req.method() == axum::http::Method::POST {
        if let ratelimit::Decision::Deny { retry_after_secs } = limiter.check(req.uri().path()) {
            // task 1011: `/metrics` の拒否カウンタ (Relaxed の原子加算 1 回)。
            metrics::record_rate_limit_rejection();
            // task 1076: 429 もルートのプロトコルに合わせた封筒で返す
            // (Anthropic は `type: error` の外枠、Ollama は `{"error": "..."}`)。
            let secs = retry_after_secs.max(1);
            let message = format!(
                "Rate limit exceeded: retry after {secs}s (see {})",
                ratelimit::RATE_LIMIT_RPM_ENV
            );
            return protocol_error_response(
                protocol_for_path(req.uri().path()),
                StatusCode::TOO_MANY_REQUESTS,
                ratelimit::RATE_LIMIT_ERROR_TYPE,
                &message,
                Some(ratelimit::RATE_LIMIT_ERROR_CODE),
                Some(secs),
            );
        }
    }
    next.run(req).await
}

async fn log_requests(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let started = std::time::Instant::now();
    let method = req.method().as_str().to_string();
    let uri_path = req.uri().path().to_string();
    // task 1101: アクセスログの path はクエリ込みで残す。ただし秘匿対象の
    // パラメータ値 (api_key / token / secret など) は伏せる。ヘッダ値は載せない。
    let path = match req.uri().query() {
        Some(q) => format!("{uri_path}?{q}"),
        None => uri_path.clone(),
    };
    let log_path = logging::redact_path_and_query(&path);
    // task 911: クライアントの `x-request-id` を無害化して引き継ぐ。
    // 無効 (空 / 制御文字だけ / 非 ASCII だけ) なら新しい ID を振る。
    let request_id = req
        .headers()
        .get(REQUEST_ID_HEADER)
        .map(|v| v.as_bytes())
        .and_then(sanitize_request_id_bytes)
        .unwrap_or_else(generate_request_id);
    // P877: ラベルは既知ルート名へ正規化する (未知のパスは `other`)。
    // クエリは含めない (ラベルが無限に増えないようにする)。
    let endpoint = metrics::normalize_endpoint(&uri_path);
    if logging::access_log_json() {
        // JSON 形式は 1 リクエスト 1 行 (応答後にまとめて出す)。
    } else {
        // task 3151: テキスト形式でも制御文字は可視エスケープにして 1 行に保つ
        // (パス/クエリ経由のログ注入を防ぐ)。通常のパスは無加工。
        tracing::info!(
            "{} {} rid={}",
            method,
            logging::sanitize_log_field(&log_path),
            request_id
        );
    }
    let mut resp = next.run(req).await;
    let status = resp.status();
    let elapsed = started.elapsed();
    // P877: HTTP カウンタ (endpoint, status)。
    metrics::record_http(endpoint, status.as_u16());
    // task 911: 全応答 (SSE / NDJSON を含む) にリクエスト ID を付ける。
    set_header_str(&mut resp, "x-request-id", &request_id);
    // task 911: 完了した非ストリーミング JSON 応答にだけ計測ヘッダを足す。
    // (SSE / NDJSON はボディが終わらないので対象外)
    resp = add_timing_headers(resp, elapsed).await;
    if logging::access_log_json() {
        let line = logging::access_log_line(
            &method,
            &log_path,
            status.as_u16(),
            elapsed.as_secs_f64() * 1000.0,
            &request_id,
        );
        tracing::info!(target: "denno_access", "{line}");
    } else {
        tracing::info!("-> {} rid={}", status, request_id);
    }
    resp
}

// ---------- task 911: リクエスト ID と計測ヘッダ ----------

/// `x-request-id` として受理・返却する最大長 (byte。ASCII 前提)。
pub const MAX_REQUEST_ID_LEN: usize = 128;

/// [`add_timing_headers`] が応答ボディを読み込む上限 (byte)。
/// 生成応答は数 KB なので実質的に当たらない。
const TIMING_BODY_LIMIT: usize = 64 * 1024 * 1024;

/// クライアントのリクエスト ID を受け取るヘッダ名。
const REQUEST_ID_HEADER: &str = "x-request-id";

/// 生成 ID の連番 (プロセス内で単調増加)。
static NEXT_REQUEST_SEQ: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// 生成 ID の上位ビット (プロセス起動ごとに変わる 48 bit)。
static REQUEST_ID_BASE: OnceLock<u64> = OnceLock::new();

/// 送信元の `x-request-id` を無害化する。
///
/// ASCII の印字可能文字 (0x21..=0x7E) だけを残し、制御文字・空白・非 ASCII は
/// 捨てる (`\"` と `\\` も落とす)。[`MAX_REQUEST_ID_LEN`] byte で切る。
/// 有効な文字が残らない場合は `None` (呼び側が新しい ID を振る)。
pub fn sanitize_request_id(raw: &str) -> Option<String> {
    sanitize_request_id_bytes(raw.as_bytes())
}

/// [`sanitize_request_id`] の byte 版。ヘッダは非表示 byte (obs-text) を
/// 含み得て `str` にならないので、ミドルウェアはこちらを使う。
pub fn sanitize_request_id_bytes(raw: &[u8]) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(MAX_REQUEST_ID_LEN));
    for &b in raw {
        if out.len() >= MAX_REQUEST_ID_LEN {
            break;
        }
        if (0x21..=0x7e).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        }
    }
    if out.is_empty() {
        None
    } else if redact_credential_tokens(&out) != out {
        // task 2261: 資格情報の形をした ID は相関用エコーにも載せない
        // (応答ヘッダに鍵が戻る経路を塞ぐ)。新しい ID を振る。
        None
    } else {
        Some(out)
    }
}

/// 新しいリクエスト ID を振る (`req-` + base 12 hex + 連番 8 hex)。
///
/// base はプロセス起動時に一度だけ作る (時刻 ^ 乱数の下位 48 bit)。連番は
/// プロセス内で単調増加するので、同じプロセスの ID は衝突せず辞書順も
/// 時刻順になる。
pub fn generate_request_id() -> String {
    let base = *REQUEST_ID_BASE.get_or_init(|| {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        (ns ^ rand::random::<u64>()) & 0x0000_ffff_ffff_ffff
    });
    let seq = NEXT_REQUEST_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as u32;
    format!("req-{base:012x}{seq:08x}")
}

/// 応答ヘッダを 1 個上書きする (値がヘッダとして不正なら何もしない)。
fn set_header_str(resp: &mut Response, name: &'static str, value: &str) {
    if let Ok(v) = axum::http::HeaderValue::from_str(value) {
        resp.headers_mut().insert(axum::http::HeaderName::from_static(name), v);
    }
}

/// JSON 応答から生成トークン数を読む (`usage.output_tokens` (Anthropic) /
/// `usage.completion_tokens` (OpenAI) / `eval_count` (Ollama))。
fn body_output_tokens(v: &serde_json::Value) -> Option<u64> {
    v.get("usage")
        .and_then(|u| u.get("output_tokens").or_else(|| u.get("completion_tokens")))
        .and_then(|n| n.as_u64())
        .or_else(|| v.get("eval_count").and_then(|n| n.as_u64()))
}

/// task 911: 完了した非ストリーミング JSON 応答に計測ヘッダを足す。
///
/// - `x-denno-ttft-ms`: リクエスト受付から応答完成までの壁時計 (ms)。
///   非ストリーミング応答ではボディの最初の byte が生成完了後に出るため、
///   これは HTTP 上の TTFT (= 応答全体の待ち時間) になる。エンジンは
///   サーバ crate へ最初のトークンの時刻を公開していない
///   (`scheduler.rs` の `first_token_at` は非公開・別ファイル) ので、
///   prefill と decode の内訳は測れない。
/// - `x-denno-decode-tps`: `output_tokens / 壁時計` の end-to-end スループット
///   (tokens/s)。prefill を含むので真の decode 速度の下限。Ollama 経路の
///   `eval_duration` 近似と同じ方針。
///
/// JSON でも生成結果でない応答 (usage が無い `/health` 等) には付けない。
/// ボディは読み込んでそのまま返す (内容・順序は変えない)。
async fn add_timing_headers(resp: Response, elapsed: std::time::Duration) -> Response {
    let is_json = resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().starts_with("application/json"))
        .unwrap_or(false);
    if !is_json {
        return resp;
    }
    let (mut parts, body) = resp.into_parts();
    let bytes = match axum::body::to_bytes(body, TIMING_BODY_LIMIT).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("response body could not be buffered for timing headers: {e}"),
            )
                .into_response();
        }
    };
    let out_tokens = serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|v| body_output_tokens(&v));
    if let Some(out_tokens) = out_tokens {
        let secs = elapsed.as_secs_f64();
        let ttft_ms = secs * 1000.0;
        let tps = if secs > 0.0 { out_tokens as f64 / secs } else { 0.0 };
        let mut hdrs = axum::http::HeaderMap::new();
        if let Ok(v) = axum::http::HeaderValue::from_str(&format!("{ttft_ms:.1}")) {
            hdrs.insert(axum::http::HeaderName::from_static("x-denno-ttft-ms"), v);
        }
        if let Ok(v) = axum::http::HeaderValue::from_str(&format!("{tps:.2}")) {
            hdrs.insert(axum::http::HeaderName::from_static("x-denno-decode-tps"), v);
        }
        for (name, value) in hdrs.iter() {
            parts.headers.insert(name.clone(), value.clone());
        }
    }
    Response::from_parts(parts, axum::body::Body::from(bytes))
}

/// P877: Prometheus text exposition format 0.0.4。
///
/// 認証は要求しない (`/health` / `/ready` と同じ。スクレイパは API キーを持たない)。
/// ゲージは既存のスケジューラ状態を読むだけで、ここでは何も変えない。
async fn metrics_endpoint(State(state): State<Arc<AppState>>) -> Response {
    // task 5104: ready / draining は 1 回のスナップショットから導出する。
    // 旧実装は `serves_requests()` と `is_draining()` を別々に読んでいたため、
    // drain 遷移の最中に読みの間でスレッドが止まると `denno_server_ready 1` と
    // `denno_server_draining 1` を同時に含む矛盾した本文を作り得た (task 3709 が
    // `/ready` で直したのと同じ窓)。`ReadyState` から両方を導出すれば
    // 「受付可能」と「drain 中」が同時に真になることはない。
    let (ready, draining) = state.scheduler.lifecycle().metrics_gauges();
    let body = metrics::render(
        &state.model_name,
        state.scheduler.in_flight(),
        state.scheduler.pending(),
        &state.scheduler.stats(),
        ready,
        draining,
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// task 926: prefix cache の管理エンドポイント
//   `GET /v1/cache/stats` — 保持数 / 予算 / ヒット数 / ミス数 / 再利用トークン
//   `DELETE /v1/cache`     — 保持中の prefix エントリを捨てる (in-flight は不可侵)
// ---------------------------------------------------------------------------
//
// prefix cache 本体は engine のマルチエントリ LRU (`denno_engine::prefix_cache`)。
// 推論のホットパスに足すのは Relaxed の原子加算 1 回だけで、ロックは取らない。
// エンジンロックを取るのはこの管理エンドポイント自身だけ (スケジューラのワーカーは
// ステップ単位でロックを離すので、最悪 1 ステップ分だけ待つ)。
// KV / logits / サンプリングの数値経路には一切触れない。

/// `GET /v1/cache/stats` のパス。
///
/// `.route("...")` を直書きせず定数で渡しているのは、パスを 1 か所にまとめる
/// ため。task 1026 から `tests/openapi_contract.rs` の逆方向検査もこの定数を
/// 解決するので、`docs/openapi.yaml` との対応はテストで守られる。
const CACHE_STATS_PATH: &str = "/v1/cache/stats";
/// `DELETE /v1/cache` のパス。
const CACHE_FLUSH_PATH: &str = "/v1/cache";

/// 完了したリクエスト 1 本ぶんの prefix 再利用を数える (task 1011: 計器本体は
/// [`metrics`] に移した。`/metrics` と `/v1/cache/stats` が同じ値を読む)。
///
/// `reused` は KV prefix cache から使い回した先頭トークン数
/// (`ChatOutput::cache_read_input_tokens`)。ホットパスでは Relaxed の
/// 原子加算 1〜2 回だけで、ロックも確保もしない。失敗 / 打ち切りで完走しなかった
/// リクエストは数えない (再利用の実績ではないため)。
pub fn record_prefix_cache_reuse(reused: usize) {
    metrics::record_prefix_cache_reuse(reused);
}

/// 累積カウンタ `(hits, misses, total_reused_tokens)` を読む (状態は変えない)。
pub fn prefix_cache_counters() -> (u64, u64, u64) {
    metrics::prefix_cache_counters()
}

/// `/v1/cache/stats` の本文。
///
/// - `slots_used`: 保持中の prefix エントリ数 (会話スナップショットの本数)
/// - `slots_capacity`: prefix cache の LRU 予算 (トークン)。エントリの KV 重みの
///   合計がこれを超えると古い順に捨てる — 「スロットの容量」は本数ではなく
///   このトークン予算で決まる
/// - `hits` / `misses`: 完了したリクエストのうち prefix を再利用した / しなかった本数
/// - `hit_rate`: `hits / (hits + misses)`。リクエストが 0 なら 0
/// - `total_reused_tokens`: 再利用した先頭トークン数の累計
fn cache_stats_json(entries: usize, budget_tokens: usize) -> serde_json::Value {
    let (hits, misses, reused) = prefix_cache_counters();
    let lookups = hits + misses;
    let hit_rate = if lookups == 0 {
        0.0
    } else {
        hits as f64 / lookups as f64
    };
    json!({
        "slots_used": entries,
        "slots_capacity": budget_tokens,
        "hits": hits,
        "misses": misses,
        "hit_rate": hit_rate,
        "total_reused_tokens": reused,
    })
}

/// task 926: `GET /v1/cache/stats`。
///
/// エンジンロックを取るのはここだけ。`spawn_blocking` で tokio のワーカーを
/// 塞がない (スケジューラが prefill 中の 1 ステップを握っている間は待つ)。
async fn cache_stats(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_auth(&state, &headers)?;
    let engine = state.engine.clone();
    let (entries, budget, kv_slots, kv_busy) = tokio::task::spawn_blocking(move || {
        let g = lock_recover(&engine);
        (
            g.prefix_cache_entries(),
            g.prefix_cache_max_tokens(),
            g.slot_count(),
            g.slot_busy_count(),
        )
    })
    .await
    .map_err(|e| ApiError::api(format!("cache stats task failed: {e}")))?;
    let mut v = cache_stats_json(entries, budget);
    // KV スロット側の占有 (in-flight の本数) も併記する。prefix エントリとは別物。
    v["kv_slots"] = json!(kv_slots);
    v["kv_slots_busy"] = json!(kv_busy);
    Ok(Json(v))
}

/// task 926: `DELETE /v1/cache` — 保持中の prefix エントリを捨てる。
///
/// 触るのはエンジンの prefix cache ストア (会話スナップショット) だけ。走って
/// いるリクエストの KV は各スロットの `caches[slot]` にあり、ここでは触らないので
/// **in-flight の生成は止まらず、出力も変わらない**。次のリクエストは前置きを
/// 使い回さずフル prefill になる。
///
/// 空にするのは既存 API の組み合わせ: 予算 0 で全エントリを LRU eviction させ、
/// 直後に元の予算へ戻す (予算が 0 のときは何もしない)。
async fn cache_flush(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_auth(&state, &headers)?;
    let engine = state.engine.clone();
    let (before, after, budget) = tokio::task::spawn_blocking(move || {
        let mut g = lock_recover(&engine);
        let before = g.prefix_cache_entries();
        let budget = g.prefix_cache_max_tokens();
        if before > 0 && budget > 0 {
            g.set_prefix_cache_max_tokens(0);
            g.set_prefix_cache_max_tokens(budget);
        }
        (before, g.prefix_cache_entries(), budget)
    })
    .await
    .map_err(|e| ApiError::api(format!("cache flush task failed: {e}")))?;
    Ok(Json(json!({
        "flushed": before.saturating_sub(after),
        "slots_used": after,
        "slots_capacity": budget,
    })))
}

/// task 926: prefix cache 管理ルート (パスは定数。上のコメント参照)。
fn cache_admin_router() -> Router<Arc<AppState>> {
    Router::new()
        .route(CACHE_STATS_PATH, get(cache_stats))
        .route(CACHE_FLUSH_PATH, delete(cache_flush))
}

/// task 4069: `HOST:PORT` 文字列を解決して、候補の [`SocketAddr`] を返す。
///
/// 起動経路はモデルのロードより前にこれを呼び、不正なアドレスを早期に
/// (ロードの途中ではなく) 分かりやすいエラーで弾く。ホスト名 (`localhost`
/// など) は複数アドレスへ解決され得るので、全部返して bind 側で順に試す
/// (従来の `ToSocketAddrs` 挙動を保つ)。空文字・ポート範囲外・解決できない
/// ホストはすべて `Err`。panic しない。
pub fn resolve_bind_addrs(addr: &str) -> Result<Vec<SocketAddr>> {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        anyhow::bail!("invalid bind address (empty): expected HOST:PORT such as 127.0.0.1:8080");
    }
    let addrs: Vec<SocketAddr> = trimmed
        .to_socket_addrs()
        .map_err(|e| {
            anyhow::anyhow!(
                "invalid bind address {trimmed:?}: {e} (expected HOST:PORT such as 127.0.0.1:8080)"
            )
        })?
        .collect();
    if addrs.is_empty() {
        anyhow::bail!("invalid bind address {trimmed:?}: resolved to no socket addresses");
    }
    Ok(addrs)
}

/// task 4069: 先頭の候補アドレスだけを返す (検証・表示用)。
pub fn resolve_bind_addr(addr: &str) -> Result<SocketAddr> {
    Ok(resolve_bind_addrs(addr)?[0])
}

/// task 4069: 解決済みアドレスへ listen する。[`resolve_bind_addrs`] と分けて
/// あるので、呼び側は 1 回だけ解決してから bind できる。
///
/// 使用中ポート / 権限不足は、どのアドレスが原因かを含む文言で `Err` にする
/// (OS の生メッセージだけでは運用で原因が分かりにくい)。panic しない。
pub async fn bind_addr(addr: SocketAddr) -> Result<tokio::net::TcpListener> {
    tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::AddrInUse => anyhow::anyhow!(
                "cannot bind {addr}: address already in use \
                 (another process is listening; stop it or choose a free port)"
            ),
            std::io::ErrorKind::PermissionDenied => anyhow::anyhow!(
                "cannot bind {addr}: permission denied \
                 (ports below 1024 require elevated privileges)"
            ),
            _ => anyhow::anyhow!("cannot bind {addr}: {e}"),
        })
}

/// task 4069: 候補アドレスを順に bind し、最初に成功した listener を返す。
/// すべて失敗したら最後のエラーを返す (ホスト名が複数アドレスへ解決される
/// 場合の従来挙動を保つ)。
pub async fn bind_addrs(addrs: Vec<SocketAddr>) -> Result<tokio::net::TcpListener> {
    let mut last_err = None;
    for addr in addrs {
        match bind_addr(addr).await {
            Ok(listener) => return Ok(listener),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("cannot bind: no addresses to try")))
}

/// task 4069: `HOST:PORT` 文字列を解決して listen する。
pub async fn bind_listener(addr: &str) -> Result<tokio::net::TcpListener> {
    bind_addrs(resolve_bind_addrs(addr)?).await
}

/// サーバーを起動し、停止シグナルまで実行する。
pub async fn run(cfg: ServeConfig) -> Result<()> {
    let model_dir = cfg.model_dir.clone();
    let name = cfg.name.clone();
    // task 4069: bind アドレスをモデルのロードより前に検証する。以前は
    // ロードが終わってから `TcpListener::bind` しており、不正な `--host` /
    // 使用中ポートでも数分のロードを待たされたうえで OS の生エラーだけが出た。
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let socks = resolve_bind_addrs(&addr)?;
    let seed = cfg.default_seed;
    let quant = cfg.quant;
    tracing::info!("loading model from {:?} ...", model_dir);
    let mut engine =
        tokio::task::spawn_blocking(move || Engine::load(&model_dir, name, seed, quant))
            .await
            .map_err(|e| anyhow::anyhow!("join error: {e}"))??;
    let ctx = engine.context();
    // CLI 引数での prefix cache 上限指定 (env より優先)
    if let Some(n) = cfg.prefix_cache_tokens {
        engine.set_prefix_cache_max_tokens(n);
    }
    // s56b: serve 既定 repetition_penalty の妥当性検査 (0 以下/非有限は起動時に拒否)。
    if let Some(p) = cfg.repetition_penalty {
        if !p.is_finite() || p <= 0.0 {
            anyhow::bail!("--repetition-penalty must be a finite positive number (got {p})");
        }
        tracing::info!("serve default repetition_penalty = {p}");
    }
    // s67b: temperature 上限の妥当性検査 (負/非有限は起動時に拒否)。
    if let Some(c) = cfg.temperature_cap {
        if !c.is_finite() || c < 0.0 {
            anyhow::bail!("--temperature-cap must be a finite non-negative number (got {c})");
        }
        tracing::info!("serve temperature cap = {c}");
    }
    tracing::info!(
        "model loaded: {} (context = {}, engine = denno)",
        engine.name,
        ctx
    );

    let model_name = engine.name.clone();
    let model_id = cfg.model_id.clone();
    // P57: 不変情報をここで 1 回だけ読む (ハンドラはエンジンロックを取らない)
    let mut info = EngineInfo::from_engine(&engine);
    // P817: `/v1/models` の `model_dir` (運用で「どの重みか」を判別するため)。
    info.model_dir = cfg
        .model_dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    // task 901: `/v1/models` の `created` に重みディレクトリの mtime を使う。
    openai::register_model_dir(&cfg.model_dir);
    let engine = Arc::new(Mutex::new(engine));
    // P873: キュー深度とリクエスト期限を解決する (CLI > env > 既定)。
    let queue_depth = resolve_max_queue_depth(cfg.max_queue_depth, cfg.max_queue);
    let request_timeout_secs = resolve_request_timeout_secs(cfg.request_timeout_secs);
    let limits = Limits {
        request: std::time::Duration::from_secs(request_timeout_secs),
        ..Limits::default()
    };
    // task 951: 認証キーを解決する。実効一覧 = `--api-key` / `--api-keys` /
    // `DENNO_API_KEYS` (いずれもカンマ区切り可) の和。空なら従来どおり開放。
    // ログには **本数だけ** を出し、値は決して出さない (task 971: 起動サマリの
    // `AuthState` が本数だけを持つ)。
    let env_api_keys = std::env::var(API_KEYS_ENV).ok();
    let api_key = resolve_api_keys(&[
        cfg.api_key.as_deref(),
        cfg.api_keys.as_deref(),
        env_api_keys.as_deref(),
    ]);
    let auth_state = summarize_auth(api_key.as_deref());
    let state = Arc::new(AppState {
        engine: engine.clone(),
        api_key,
        scheduler: Scheduler::spawn_with_limits(engine, queue_depth, limits),
        model_name,
        model_id,
        info,
        default_repetition_penalty: cfg.repetition_penalty,
        temperature_cap: cfg.temperature_cap,
    });

    // P13: テレメトリが有効ならハブ → broadcast への転送タスクを起動する。
    // (OFF のままならこのタスクは存在せず、捕捉コストもゼロ)
    if telem::enabled() {
        start_telemetry_relay();
    }

    // task 916: CORS の許可オリジンを解決する (CLI > env > ループバック既定)。
    let cors = resolve_cors_origin(cfg.cors_origin.as_deref());
    // task 946: ボディ上限を解決する (CLI > env > 既定 16 MiB)。
    if cfg.max_body_mb == Some(0) {
        anyhow::bail!("--max-body-mb must be >= 1");
    }
    let max_body_bytes = resolve_max_body_bytes(cfg.max_body_mb);
    // task 3844: 配列要素数の上限を解決する (CLI > env > 既定 4096)。
    if cfg.max_request_items == Some(0) {
        anyhow::bail!("--max-request-items must be >= 1");
    }
    let request_limits = RequestLimits {
        max_items: resolve_max_request_items(cfg.max_request_items),
    };
    let rate_limiter = ratelimit::RateLimiter::from_env();
    let rate_limit_summary = RateLimitSummary::from_config(&rate_limiter.config());
    let cors_summary = CorsSummary::from_config(&cors);
    let app = router_with_limits(
        state.clone(),
        cors,
        rate_limiter,
        max_body_bytes,
        request_limits,
    );
    let listener = bind_addrs(socks).await?;
    tracing::info!("listening on http://{}", addr);
    // task 971: 解決済みの設定を 1 つの起動サマリにまとめて出す。値 (API キー)
    // は AuthState が本数だけを持つので、この行から秘密は出ない。
    tracing::info!(
        "{}",
        format_startup_summary(&StartupSummary {
            host: &cfg.host,
            port: cfg.port,
            model_id: &state.model_id,
            model_name: &state.model_name,
            context_tokens: state.info.context,
            kv_slots: state.info.slots,
            quant: &state.info.quant,
            layers: state.info.layers,
            auth: auth_state,
            metrics_enabled: metrics::enabled(),
            queue_depth,
            request_timeout_secs,
            drain_timeout: lifecycle::drain_timeout(),
            cors: cors_summary,
            max_body_bytes,
            rate_limit: rate_limit_summary,
        })
    );
    // P817: SIGTERM / SIGINT では即死せず drain する。新規要求は 503 にし、
    // 進行中の生成を短い上限 (`DENNO_DRAIN_TIMEOUT_SECS`、旧
    // `DENNO_DRAIN_TIMEOUT_MS`、既定 10 s) まで待ってから axum を止める。
    // expert 使用回数もここで書く。
    axum::serve(listener, app)
        .with_graceful_shutdown(drain_on_signal(state))
        .await?;
    Ok(())
}

/// P817: 停止シグナルを待つ (unix は SIGTERM / SIGINT、それ以外は Ctrl-C)。
#[cfg(unix)]
async fn wait_for_shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = match signal(SignalKind::terminate()) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("SIGTERM ハンドラを仕掛けられない: {e}");
            // 仕掛けられないなら SIGINT だけを待つ
            let _ = tokio::signal::ctrl_c().await;
            return;
        }
    };
    tokio::select! {
        _ = term.recv() => tracing::info!("SIGTERM を受けた"),
        _ = tokio::signal::ctrl_c() => tracing::info!("SIGINT を受けた"),
    }
}

#[cfg(not(unix))]
async fn wait_for_shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("Ctrl-C を受けた");
}

/// P817: graceful drain。シグナルを受けたら
///
/// 1. `Lifecycle::begin_drain` — 以後の生成要求は 503 (ハンドラが弾く)
/// 2. キュー待ち + 進行中が 0 になるのを `drain_timeout()` まで待つ
/// 3. expert 使用回数を書く (`save_now` は未変更なら何もしない)
///
/// をしてから返る。返ると axum の graceful shutdown が走り、受付を止めて
/// 残りの接続が閉じるのを待つ。
async fn drain_on_signal(state: Arc<AppState>) {
    wait_for_shutdown_signal().await;
    state.scheduler.lifecycle().begin_drain();
    let timeout = lifecycle::drain_timeout();
    tracing::info!(
        "drain 開始: 新規リクエストは 503。進行中の生成を最大 {:.1}s 待つ",
        timeout.as_secs_f64()
    );
    // task 4749: 切断済みの待ち行列エントリで drain が止まらないよう、
    // 容量 (生きた待ち) と進行中だけを見る。切断済みの待ちは worker が
    // 後始末するが、drain の完了を待たせない。
    let is_idle = || state.scheduler.drain_idle();
    let idle = lifecycle::wait_for_idle(
        is_idle,
        timeout,
        std::time::Duration::from_millis(lifecycle::DRAIN_POLL_MS),
    )
    .await;
    if idle {
        tracing::info!("drain 完了: 進行中の生成は無い");
    } else {
        tracing::warn!(
            "drain 上限 ({:.1}s) 超過: pending={} in_flight={} のまま停止する",
            timeout.as_secs_f64(),
            state.scheduler.pending(),
            state.scheduler.in_flight()
        );
    }
    // expert 使用回数の flush。ファイル書き込みはブロッキングなので
    // spawn_blocking に逃がす (decode は既に止まっている想定)。
    match tokio::task::spawn_blocking(denno_engine::model::exp_stats::save_now).await {
        Ok(Some(line)) => tracing::info!("{line}"),
        Ok(None) => {}
        Err(e) => tracing::warn!("expert 使用回数の保存に失敗: {e}"),
    }
}

// ---------- ハンドラ ----------

async fn health() -> Json<serde_json::Value> {
    Json(json!({"status": "ok"}))
}

/// P817: readiness プローブ。liveness (/health) との違い:
///
/// - 200: モデルロード済み・ワーカー生存・drain 中でない (受付可能)
/// - 503: 起動途中 / drain 中 / ワーカーが死んだ
///
/// 認証は /health と同じく要求しない (プローブはトークンを持たない)。
/// 本文はオーケストレータ向けに理由と現在の負荷を返す (200 のときも同じ形)。
async fn ready(State(state): State<Arc<AppState>>) -> Response {
    let lc = state.scheduler.lifecycle();
    // task 3709: 3 つの atomic を別々に読むと、drain 遷移の最中に
    // 「status=ready なのに draining=true」という矛盾した本文が作れる。
    // 1 回のスナップショットから全フィールドを導出する。
    let snap = lc.ready_state();
    let ok = snap.serves_requests();
    let status = snap.status();
    // P873: 打ち切り / 完了の計数 (全 API 共通のスケジューラ計数)。
    let st = state.scheduler.stats();
    let body = json!({
        "status": status,
        "ready": ok,
        "draining": snap.draining,
        "model_loaded": snap.model_loaded,
        "worker_alive": snap.worker_alive,
        "model": state.model_name,
        "context_length": state.info.context,
        "pending": state.scheduler.pending(),
        "in_flight": state.scheduler.in_flight(),
        "aborts": {
            "completed": st.completed,
            "timeout": st.aborted_timeout,
            "disconnected": st.aborted_disconnected,
            "error": st.aborted_error,
        },
        "limits": {
            "max_queue_depth": state.scheduler.max_queue(),
            "request_timeout_secs": state.scheduler.limits().request.as_secs(),
        },
    });
    let code = if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (code, Json(body)).into_response()
}

/// P817: drain 中の新規生成要求を 503 (overloaded_error) にする。
/// 停止の途中で来た要求を**受けない**ことが drain の主目的 — 受けると
/// 「待ち行列が増え続けて drain が終わらない」状態になる。
pub(crate) fn reject_if_draining(state: &AppState) -> Result<(), ApiError> {
    if state.scheduler.lifecycle().is_draining() {
        return Err(ApiError::overloaded(
            "server is draining (shutdown signal received); the request was not accepted",
        ));
    }
    Ok(())
}

async fn models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_auth(&state, &headers)?;
    // P57: ここで engine.lock() を取らない (旧実装は名前と context のためだけに
    // 取っており、生成中は 200 すら返せなかった)。値は起動時のキャッシュ。
    // P793/P817/task 901: model object の組立は `openai::model_object` に
    // 集約した (`/v1/models/:id` と同じ本文を使う)。
    Ok(Json(json!({
        "object": "list",
        "data": [openai::model_object(&state)],
        "has_more": false,
    })))
}

/// task 951: 複数 API キーの環境変数名 (カンマ区切り)。
pub const API_KEYS_ENV: &str = "DENNO_API_KEYS";

/// task 951: カンマ区切りのキー一覧を正規化する。
/// 前後の空白を落とし、空要素と重複を除く (順序は保つ)。
pub fn parse_api_keys(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in raw.split(',') {
        let k = part.trim();
        if !k.is_empty() && !out.iter().any(|e| e == k) {
            out.push(k.to_string());
        }
    }
    out
}

/// task 951: 複数の出所 (CLI フラグ / env) のキーを 1 本のカンマ区切りに
/// まとめる。1 つも無ければ None (= 認証なし = 従来どおり開放)。
pub fn resolve_api_keys(sources: &[Option<&str>]) -> Option<String> {
    let mut keys: Vec<String> = Vec::new();
    for raw in sources.iter().flatten() {
        for k in parse_api_keys(raw) {
            if !keys.iter().any(|e| e == &k) {
                keys.push(k);
            }
        }
    }
    if keys.is_empty() {
        None
    } else {
        Some(keys.join(","))
    }
}

/// task 951: バイト列の定数時間比較。
///
/// 長さが違っても `max(len)` 回だけ走査し、途中で早期 return しない
/// (一致した位置・接頭辞の長さをタイミングで漏らさない)。`black_box` で
/// 最適化による畳み込み (早期打ち切りへの書き換え) を防ぐ。
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: u32 = (a.len() ^ b.len()) as u32;
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0) as u32;
        let y = b.get(i).copied().unwrap_or(0) as u32;
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// `Authorization: Bearer <key>` の資格情報部を取り出す (スキーム名の
/// 大文字小文字は無視する)。それ以外のスキームは None。
fn bearer_credential(value: &str) -> Option<&str> {
    let (scheme, rest) = value.split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") {
        Some(rest.trim())
    } else {
        None
    }
}

pub(crate) fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(keys) = &state.api_key else { return Ok(()) };
    // task 951: `x-api-key` と `Authorization: Bearer` のどちらでも通す
    // (両方あるときは、どれか 1 つが一致すれば受理する)。
    let mut provided: [Option<&str>; 2] = [None, None];
    if let Some(v) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        provided[0] = Some(v.trim());
    }
    if let Some(v) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        provided[1] = bearer_credential(v);
    }
    // 全キー × 全候補を走査し、早期 return しない (どのキーで一致したかを
    // タイミングで漏らさない)。個々の比較は定数時間。
    let mut ok = false;
    for key in keys.split(',') {
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        for cand in provided.iter().flatten() {
            ok |= constant_time_eq(cand.as_bytes(), key.as_bytes());
        }
    }
    if ok {
        Ok(())
    } else {
        Err(ApiError::auth())
    }
}

/// P805: `/v1/messages` と `/v1/messages/count_tokens` が共有する
/// リクエスト正規化の結果 (chat template へ渡す形)。
///
/// 両エンドポイントが **同じ関数** を通ることで、`count_tokens` の値が
/// 生成時の `input_tokens` と一致することを構造的に保証する。
pub(crate) struct PreparedChat {
    pub system: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub params: GenParams,
    pub tools_for_prompt: Option<serde_json::Value>,
    pub tool_constraint: Option<ToolConstraint>,
    pub enable_thinking: Option<bool>,
    pub tools_active: bool,
}

/// Anthropic Messages の `messages[]` + トップレベル `system` を chat template へ
/// 渡す (system, messages) へ写す。
///
/// task 3759: `prepare_chat` から切り出した純関数。`role_probe` (test-hooks) が
/// 他経路と同じ比較をするために直接呼ぶ。
fn map_anthropic_messages(
    req: &MessagesRequest,
) -> Result<(Option<String>, Vec<ChatMessage>), ApiError> {
    let mut tool_use_ids = HashSet::new();
    let mut messages = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        if m.role != "user" && m.role != "assistant" {
            // task 5154: OpenAI 経路 (`split_messages`, P2921) と同じく、
            // 反射する role は資格情報形の部分を伏せる。`{:?}` だけでは
            // `sk-live-...` が `error.message` にそのまま載っていた。
            return Err(ApiError::invalid_request(format!(
                "messages[].role: must be \"user\" or \"assistant\", got {:?}",
                redact_credential_tokens(&m.role)
            )));
        }
        messages.push(ChatMessage {
            role: m.role.clone(),
            content: m.to_text(&mut tool_use_ids)?,
        });
    }
    let system = system_to_text(&req.system)?;
    Ok((system, messages))
}

/// Anthropic Messages リクエストを検証し、chat template に渡す形へ正規化する。
/// 不正は 400 (`ApiError::invalid_request`)、未知モデルは 404。
fn prepare_chat(state: &AppState, req: &MessagesRequest) -> Result<PreparedChat, ApiError> {
    // task 901: 登録別名 (canonical 名以外) も同じモデルとして受ける。
    if !openai::model_matches(state, &req.model) {
        return Err(ApiError::not_found(format!(
            "model: {} not found",
            sanitize_model_label(&req.model)
        )));
    }
    if req.messages.is_empty() {
        return Err(ApiError::invalid_request(
            "messages: at least one message is required",
        ));
    }

    // tool use: 定義と tool_choice の検証 (tools 未指定時の tool_choice は 400)
    let tools = match &req.tools {
        None => Vec::new(),
        Some(t) => t.clone(),
    };
    if req.tool_choice.is_some() && tools.is_empty() {
        return Err(ApiError::invalid_request(
            "tool_choice is only allowed when tools are provided",
        ));
    }
    let tool_choice = parse_tool_choice(&req.tool_choice)?;
    let tools_json = validate_tools(&tools)?;
    validate_anthropic_tools(&tools)?;
    if let ToolChoice::Named(n) = &tool_choice {
        if !tools.iter().any(|t| &t.name == n) {
            return Err(ApiError::invalid_request(format!(
                "tool_choice: tool {:?} is not defined in tools",
                redact_credential_tokens(n)
            )));
        }
    }
    // ツールをモデルに見せるか (none = 非公開・抽出もしない。空配列も実質無し)
    let tools_active = !tools.is_empty() && tool_choice != ToolChoice::None;
    let tools_for_prompt = if tools_active { Some(tools_json) } else { None };
    // 第21: tool_choice any/Named の拘束デコード。any = 全定義ツール、
    // Named = 指定ツールのみを許容名として tool_call block までの生成を強制する
    // (auto/none は None = 無マスク経路とビット同一。any/Named 到達時点で
    // tools 非空は検証済み — tools 無し/未定義ツール指定は 400)。
    let tool_constraint = match &tool_choice {
        ToolChoice::Any => Some(ToolConstraint {
            names: tools.iter().map(|t| t.name.clone()).collect(),
        }),
        ToolChoice::Named(n) => Some(ToolConstraint { names: vec![n.clone()] }),
        ToolChoice::Auto | ToolChoice::None => None,
    };

    let (system, messages) = map_anthropic_messages(req)?;
    // s47/s53c: thinking 制御。brief (既定) は system 冒頭に短答誘導文を注入し、
    // 併せて enable_thinking=false で思考を無効化する (実測: 思考 ON では 9B が
    // "Thinking Process:" を延々と書き回答に到達しない)。off も同じく無効化。
    let thinking = parse_thinking(&req.thinking)?;
    let system = match thinking {
        Thinking::Brief => brief_system(system),
        Thinking::Off | Thinking::Full => system,
    };
    let enable_thinking = match thinking {
        Thinking::Off | Thinking::Brief => Some(false),
        Thinking::Full => None,
    };
    // s39: max_tokens / max_completion_tokens の未指定時は既定上限 (DEFAULT_MAX_TOKENS)
    // を適用する。明示指定は尊重。数値経路への影響は無い (設定値の既定適用のみ)。
    // s56: 反復抑止の追加パラメータ検証 (不正値は 400。未指定 = 無効 = ビット不変)
    let anti = parse_anti_repetition(req)?;
    let params = GenParams {
        max_tokens: resolve_max_tokens(req.max_tokens, req.max_completion_tokens),
        temperature: apply_temperature_cap(req.temperature, state.temperature_cap),
        top_p: req.top_p,
        top_k: req.top_k,
        // task 3739: 空文字列は OpenAI (`de_stop`) / Ollama (`normalize_stop`) と
        // 同じく捨てる。engine も空 stop は無視するが、経路ごとに engine へ渡る
        // 設定が食い違わないよう入口で正規化する (生成結果は不変)。
        stop_sequences: req
            .stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect(),
        seed: None,
        repetition_penalty: req.repetition_penalty.or(state.default_repetition_penalty),
        frequency_penalty: anti.frequency,
        presence_penalty: anti.presence,
        no_repeat_ngram_size: anti.no_repeat_ngram_size,
    };

    Ok(PreparedChat {
        system,
        messages,
        params,
        tools_for_prompt,
        tool_constraint,
        enable_thinking,
        tools_active,
    })
}

async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    axum::extract::Extension(limits): axum::extract::Extension<RequestLimits>,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    check_auth(&state, &headers)?;
    // P817: drain 中は新規の生成要求を受けない (503 overloaded_error)。
    reject_if_draining(&state)?;
    // s148 (Task B10・計測のみ): リクエストの壁時計。COVERAGE 行の分母
    // (「帰属 ms / リクエストの壁時計」) になる。
    // s151 (Task B12): このフックは `/v1/messages` の**同期ハンドラ**にあり、
    // ストリーミング (本番の serve 経路はほぼ SSE) はレスポンス本体を返した時点で
    // 戻るため、生成が終わった時点の壁時計になっていなかった (`requests 0`)。
    // 実際の計上は scheduler の Run (prefill 開始 → セッション完了) が
    // `request_begin` / `request_end` で行う — ここでは二重計上しない。
    let resp = messages_inner(state, limits, body).await;
    resp
}

/// s148: [`messages`] の本体 (リクエスト壁時計の計測を外したもの)。
async fn messages_inner(
    state: Arc<AppState>,
    limits: RequestLimits,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    let req: MessagesRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid_request(json_body_error_message(&e)))?;
    // task 3844: 配列長の異常値を、会話の組み立て (O(n)) より前に 400 で弾く。
    limits
        .check_items("messages", req.messages.len())
        .map_err(ApiError::invalid_request)?;
    limits
        .check_items("tools", req.tools.as_ref().map_or(0, |t| t.len()))
        .map_err(ApiError::invalid_request)?;
    limits
        .check_items("stop_sequences", req.stop_sequences.len())
        .map_err(ApiError::invalid_request)?;
    let PreparedChat {
        system,
        messages: chat_messages,
        params,
        tools_for_prompt,
        tool_constraint,
        enable_thinking,
        tools_active,
    } = prepare_chat(&state, &req)?;

    // task 3739: 経路間の engine 向け設定パリティを統合テストで比較するための
    // テスト専用記録 (既定ビルドではコンパイルされない)。
    #[cfg(any(test, feature = "test-hooks"))]
    crate::param_capture::record("/v1/messages", &params);

    if req.stream.unwrap_or(false) {
        // 第27: tools + stream を許可。SSE アセンブラ (stream_asm) が delta ストリームの
        // <tool_call> block を検出し tool_use block (content_block_start /
        // input_json_delta / content_block_stop) として流す
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        state
            .scheduler
            .submit_stream(
                system,
                chat_messages,
                params,
                tools_for_prompt,
                tool_constraint,
                enable_thinking,
                tx,
            )
            .map_err(queue_full_error(&state))?;
        let stream = ReceiverStream::new(rx);
        Ok(Sse::new(stream)
            // prefill 中にイベントが途切れるとクライアント (Hermes 等) がアイドル
            // タイムアウトで接続を切ってしまうため、短い間隔で keep-alive を送る。
            .keep_alive(
                KeepAlive::new()
                    .interval(std::time::Duration::from_secs(2))
                    .text("ping"),
            )
            .into_response())
    } else {
        let rx = state
            .scheduler
            .submit_chat(system, chat_messages, params, tools_for_prompt, tool_constraint, enable_thinking)
            .map_err(queue_full_error(&state))?;
        // P57: 待ちに上限を入れる。旧実装は `rx.await` を無期限に待ったため、
        // ワーカーが 1 ステップで詰まるとクライアントは永久に無応答だった。
        // 期限を超えたら 500 を返し、`rx` を落とす (= ワーカーから見て
        // 「クライアント切断」と同じ扱いになり、次のステップ境界で
        // KV スロットが解放される)。
        // P873: `--request-timeout-secs` が有効ならその少し後まで待つ
        // (スケジューラ側の期限が先に発火して、期限超過を説明するエラーを返す)。
        let wait = response_wait_timeout(state.scheduler.limits());
        let waited = tokio::time::timeout(wait, rx).await;
        let mut output = match waited {
            Ok(Ok(Ok(out))) => out,
            Ok(Ok(Err(e))) => return Err(ApiError::from_anyhow(e)),
            Ok(Err(e)) => {
                return Err(ApiError::api(format!("scheduler dropped: {e}")))
            }
            Err(_) => {
                // task 1076: 応答が返らないのは上流 (エンジン) の期限超過なので
                // 500 ではなく 504 Gateway Timeout。
                return Err(ApiError::gateway_timeout(format!(
                    "timeout: no response from the engine within {:.1}s; \
                     the request was abandoned (retry later)",
                    wait.as_secs_f64()
                )))
            }
        };
        // task 926: prefix cache の利用実績を 1 回だけ数える (非ストリーミング経路)。
        // ストリーミングは message_start (usage) を `to_event` が拾う。
        record_prefix_cache_reuse(output.cache_read_input_tokens);
        // tool use: モデル出力から tool_call block を抽出し content blocks を組む
        let mut calls = Vec::new();
        if tools_active {
            let (clean_text, extracted) = extract_tool_calls(&output.text);
            output.text = clean_text;
            calls = extracted;
        }
        Ok(Json(message_json(&state.model_name, &output, &calls)).into_response())
    }
}

/// P805: `POST /v1/messages/count_tokens`。
///
/// Anthropic 互換の `{"input_tokens": N}` を返す。生成経路と同じ正規化
/// ([`prepare_chat`]) と同じトークナイザを使うが、**prefill も KV も触らない**
/// (`Engine::count_prompt_tokens`)。Claude Code は送信前にこの端点を叩く。
async fn count_tokens(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    axum::extract::Extension(limits): axum::extract::Extension<RequestLimits>,
    body: axum::body::Bytes,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_auth(&state, &headers)?;
    // task 1506: `/v1/messages` と同じ順序で drain を先に見る (auth → drain → parse)。
    // 旧実装は drain 中でも 200 を返し、同じ本文の生成要求が 503 になるのと
    // 挙動が食い違っていた。ここで拒否すれば、drain 中にエンジンロックを
    // COUNT_TOKENS_LOCK_TIMEOUT まで待つ経路にも入らない。
    reject_if_draining(&state)?;
    let req: MessagesRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid_request(json_body_error_message(&e)))?;
    // task 3844: 生成経路と同じ構造上限を数える経路にも掛ける。
    limits
        .check_items("messages", req.messages.len())
        .map_err(ApiError::invalid_request)?;
    limits
        .check_items("tools", req.tools.as_ref().map_or(0, |t| t.len()))
        .map_err(ApiError::invalid_request)?;
    limits
        .check_items("stop_sequences", req.stop_sequences.len())
        .map_err(ApiError::invalid_request)?;
    let prepared = prepare_chat(&state, &req)?;
    let engine = state.engine.clone();
    let n = tokio::task::spawn_blocking(move || -> Result<usize, ApiError> {
        // P57 と同じ理由でハンドラは生成の直列化に巻き込まない。ロックが
        // 取れない間は短い間隔で再試行し、上限を超えたら 503 で返す
        // (無応答にしない)。
        let deadline = std::time::Instant::now() + COUNT_TOKENS_LOCK_TIMEOUT;
        loop {
            match engine.try_lock() {
                Ok(g) => {
                    return g
                        .count_prompt_tokens(
                            prepared.system.as_deref(),
                            &prepared.messages,
                            prepared.tools_for_prompt.as_ref(),
                            prepared.enable_thinking,
                        )
                        .map_err(ApiError::from_anyhow)
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return Err(ApiError::overloaded(format!(
                            "engine is busy; count_tokens gave up after {:.1}s (retry later)",
                            COUNT_TOKENS_LOCK_TIMEOUT.as_secs_f64()
                        )));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    return Err(ApiError::api("engine lock poisoned"))
                }
            }
        }
    })
    .await
    .map_err(|e| ApiError::api(format!("count_tokens task failed: {e}")))??;
    Ok(Json(json!({ "input_tokens": n })))
}

/// キュー満杯時の 503 エラー (Anthropic 流 overloaded_error)
///
/// P873: `Retry-After` を付ける (クライアントが待ち時間を知らずに即再試行して
/// 同じ混雑を繰り返すのを避ける)。ステータスは既存契約の 503 のまま
/// (Anthropic の過負荷は overloaded_error)。
fn queue_full_error(state: &AppState) -> impl Fn(QueueFull) -> ApiError + '_ {
    move |e: QueueFull| {
        ApiError::overloaded_retry_after(
            format!(
                // task 2796: in_flight は実測値を載せる (旧: 常に 1 の固定値で、
                // 飽和時の実態 — 例: スロット 4 本 + キュー満杯 — と食い違った)。
                "server busy: request queue is full (max_queue = {}, in_flight = {}); retry later",
                state.scheduler.max_queue(),
                state.scheduler.in_flight()
            ),
            e.retry_after_secs(),
        )
    }
}

/// 応答 JSON を組む。`calls` が空でなければ content は
/// [text block (非空なら)] + tool_use blocks、stop_reason は "tool_use"。
fn message_json(
    model: &str,
    out: &ChatOutput,
    calls: &[ExtractedToolCall],
) -> serde_json::Value {
    let mut content = Vec::new();
    if !out.text.is_empty() || calls.is_empty() {
        content.push(json!({"type": "text", "text": out.text}));
    }
    for c in calls {
        content.push(json!({
            "type": "tool_use",
            "id": new_tool_id(),
            "name": c.name,
            "input": c.input,
        }));
    }
    let (stop_reason, stop_sequence) = if calls.is_empty() {
        (out.stop_reason.as_str(), out.stop_sequence.clone())
    } else {
        ("tool_use", None)
    };
    json!({
        "id": new_msg_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": out.input_tokens,
            "output_tokens": out.output_tokens,
            // P805: KV prefix 再利用の内訳 (Anthropic 互換)。
            // cache_read = 再利用した先頭トークン数、cache_creation = 新規 prefill 分。
            "cache_read_input_tokens": out.cache_read_input_tokens,
            "cache_creation_input_tokens": out.cache_creation_input_tokens,
        }
    })
}

pub(crate) fn new_msg_id() -> String {
    let mut rng = rand::thread_rng();
    let id: String = (0..24).map(|_| format!("{:x}", rng.gen::<u8>() % 16)).collect();
    format!("msg_{id}")
}

pub(crate) fn to_event(v: &serde_json::Value) -> Event {
    // task 926: SSE の `message_start` は scheduler が prefix 再利用長
    // (`usage.cache_read_input_tokens`) を載せて 1 回だけ流す。ここで数えると
    // ストリーミング経路のヒット/ミスをハンドラ側で二重計上せずに済む
    // (比較 1 回だけで、値には触れない)。
    if v.get("type").and_then(|t| t.as_str()) == Some("message_start") {
        if let Some(reused) = v
            .pointer("/message/usage/cache_read_input_tokens")
            .and_then(|n| n.as_u64())
        {
            record_prefix_cache_reuse(reused as usize);
        }
    }
    // task 976: Anthropic は `stop_reason` が `"tool_use"` のとき `stop_sequence`
    // を null にする (非ストリーミング `message_json` と同一規則)。scheduler の
    // message_delta は engine の `out.stop_sequence` をそのまま載せるため、
    // tool_use 上書き時だけ SSE へ出す直前に正規化してパリティを取る
    // (それ以外の stop_reason では何もしない = 既定経路は不変)。
    let mut normalized: Option<serde_json::Value> = None;
    if v.get("type").and_then(|t| t.as_str()) == Some("message_delta")
        && v.pointer("/delta/stop_reason").and_then(|r| r.as_str()) == Some("tool_use")
        && v.pointer("/delta/stop_sequence")
            .is_some_and(|s| !s.is_null())
    {
        let mut n = v.clone();
        if let Some(d) = n.get_mut("delta").and_then(|d| d.as_object_mut()) {
            d.insert("stop_sequence".to_string(), serde_json::Value::Null);
        }
        normalized = Some(n);
    }
    let v = normalized.as_ref().unwrap_or(v);
    // Anthropic の SSE は各イベントに event: <type> 行が必要
    // (例: event: message_start / data: {...})
    let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("message");
    Event::default().event(ty).data(v.to_string())
}

// ---------- P13: 推論テレメトリ WebSocket (denno-trace) ----------

/// ハブ → broadcast の転送経路 (1 プロセス 1 個)。
/// ハブの単一消費者は下の relay スレッドで、複数の WS クライアントには
/// broadcast で配信する (クライアントが追いつかない場合は Lagged → Gap フレーム)。
static TEL_BCAST: OnceLock<tokio::sync::broadcast::Sender<Frame>> = OnceLock::new();

/// task 1761: WS 購読者数。`denno_telemetry::clients()` は task 155 の規約で
/// 「serve 側が接続/切断のたびに更新する」と決まっているが、この crate の
/// `/v1/telemetry/ws` は一度も更新していなかった (購読者が 0 人でも
/// `has_clients()` が lazy 判定に効かない)。接続で +1、切断で -1 する。
static TEL_SUBSCRIBERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// 購読者の増減を RAII で閉じる (WS タスクは break / return / panic で
/// 複数の出口を持つため Drop で 1 回だけ戻す)。
struct TelemetrySubscriberGuard;

impl TelemetrySubscriberGuard {
    fn enter() -> Self {
        let n = TEL_SUBSCRIBERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        telem::set_clients(n);
        Self
    }
}

impl Drop for TelemetrySubscriberGuard {
    fn drop(&mut self) {
        let prev = TEL_SUBSCRIBERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        telem::set_clients(prev.saturating_sub(1));
    }
}

/// テスト専用: relay スレッドを起動する (本番は `run()` が telemetry 有効時だけ
/// 呼ぶ)。WS ブリッジの購読者会計を、ハブ消費者を立てた状態で検査するため。
#[doc(hidden)]
pub fn start_telemetry_relay_for_tests() {
    start_telemetry_relay();
}

/// ハブの単一消費者スレッドを起動する (telemetry 有効時のみ run() から呼ぶ)。
fn start_telemetry_relay() {
    let (tx, _) = tokio::sync::broadcast::channel::<Frame>(256);
    if TEL_BCAST.set(tx).is_err() {
        return; // 既に起動済み
    }
    // `set` が成功した直後だけここへ来る (既起動なら上で return) ので Some。
    let btx = TEL_BCAST
        .get()
        .expect("TEL_BCAST は set 成功直後のため必ず Some")
        .clone();
    std::thread::Builder::new()
        .name("denno-telemetry".into())
        .spawn(move || {
            let mut last_dropped = telem::dropped();
            loop {
                // ドロップが増えていたら Gap を先に流す (黙って飛ばさない)
                let now_dropped = telem::dropped();
                if now_dropped > last_dropped {
                    let lost = (now_dropped - last_dropped) as u32;
                    last_dropped = now_dropped;
                    let _ = btx.send(Frame::Gap { lost });
                }
                match telem::try_recv_timeout(std::time::Duration::from_millis(50)) {
                    Some(f) => {
                        let _ = btx.send(f);
                    }
                    None => continue,
                }
            }
        })
        .expect("telemetry relay thread の起動に失敗");
}

/// GET /v1/telemetry/ws — 推論テレメトリのバイナリフレームストリーム。
///
/// task 3144: `get()` は HEAD もこのハンドラへ流すが、`WebSocketUpgrade` の
/// 抽出器が HEAD を 405 で弾くと `method_not_allowed_fallback` を通らず、
/// `Allow` ヘッダも JSON 封筒も付かない。抽出の前に HEAD を判定し、ルータの
/// 他メソッドと同じ 405 (`Allow: GET,HEAD`) に揃える。
async fn telemetry_ws(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    use axum::extract::FromRequestParts;

    let (mut parts, _body) = req.into_parts();
    let upgrade = match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
        Ok(upgrade) => upgrade,
        Err(rejection) => {
            if parts.method == axum::http::Method::HEAD {
                let mut resp = method_not_allowed_response(&parts.method, "/v1/telemetry/ws");
                resp.headers_mut().insert(
                    axum::http::header::ALLOW,
                    axum::http::HeaderValue::from_static("GET,HEAD"),
                );
                return resp;
            }
            return rejection.into_response();
        }
    };
    if !telem::enabled() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "telemetry disabled (set DENNO_TELEMETRY=1)",
        )
            .into_response();
    }
    upgrade.on_upgrade(move |socket| telemetry_socket(socket, state))
}

async fn telemetry_socket(mut socket: WebSocket, state: Arc<AppState>) {
    // task 1761: 購読者数を接続中だけ +1 する (関数のどの出口でも Drop で戻る)。
    let _sub = TelemetrySubscriberGuard::enter();
    // 最初に ServerInfo (モデル/モデルID/量子化/スロット数/コンテキスト長/層数)
    // P57: エンジンロックを取らない (生成中でもハンドシェイクが通る)。値は
    // 起動時のキャッシュ (`EngineInfo`) — モデルは実行中に変わらない。
    let (model, model_id, quant, slots, context, layers) = (
        state.model_name.clone(),
        state.model_id.clone(),
        state.info.quant.clone(),
        state.info.slots as u32,
        state.info.context as u32,
        state.info.layers as u32,
    );
    let info = Frame::ServerInfo { model, model_id, quant, slots, context, layers };
    if socket.send(Message::Binary(info.encode())).await.is_err() {
        return;
    }
    let Some(btx) = TEL_BCAST.get() else { return };
    let mut rx = btx.subscribe();
    loop {
        tokio::select! {
            r = rx.recv() => {
                match r {
                    Ok(f) => {
                        if socket.send(Message::Binary(f.encode())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        // クライアントが追いつかなかった分を Gap で明示
                        let gap = Frame::Gap { lost: n as u32 };
                        if socket.send(Message::Binary(gap.encode())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            // クライアント→サーバーのコマンド (focus プロトコルは P15)。今は無視。
            m = socket.recv() => {
                match m {
                    Some(Ok(Message::Binary(_))) | Some(Ok(Message::Text(_))) | Some(Ok(_)) => {}
                    _ => break,
                }
            }
        }
    }
}

// ---------- tool use テスト ----------

#[cfg(test)]
mod tool_tests {
    use super::*;
    use denno_engine::StopReason;

    fn tool_defs() -> Vec<ToolDef> {
        vec![ToolDef {
            name: "get_weather".into(),
            description: Some("Get weather".into()),
            input_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        }]
    }

    fn chat_output(text: impl Into<String>) -> ChatOutput {
        ChatOutput {
            text: text.into(),
            stop_reason: StopReason::EndTurn,
            stop_sequence: None,
            input_tokens: 10,
            output_tokens: 5,
            logprobs: Vec::new(),
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 10,
        }
    }

    // ---- tool_choice パース ----

    #[test]
    fn tool_choice_parse() {
        assert_eq!(parse_tool_choice(&None).unwrap(), ToolChoice::Auto);
        for (v, want) in [
            (json!("auto"), ToolChoice::Auto),
            (json!("none"), ToolChoice::None),
            (json!("any"), ToolChoice::Any),
            (json!({"type": "auto"}), ToolChoice::Auto),
            (json!({"type": "none"}), ToolChoice::None),
            (json!({"type": "any"}), ToolChoice::Any),
            (json!({"type": "tool", "name": "f"}), ToolChoice::Named("f".into())),
        ] {
            assert_eq!(parse_tool_choice(&Some(v)).unwrap(), want);
        }
        assert!(parse_tool_choice(&Some(json!("bogus"))).is_err());
        assert!(parse_tool_choice(&Some(json!(1))).is_err());
        assert!(parse_tool_choice(&Some(json!({"name": "f"}))).is_err());
        assert!(parse_tool_choice(&Some(json!({"type": "tool"}))).is_err());
        assert!(parse_tool_choice(&Some(json!({"type": "tool", "name": ""}))).is_err());
        assert!(parse_tool_choice(&Some(json!({"type": "bogus"}))).is_err());
    }

    // ---- tools 定義の検証 ----

    #[test]
    fn validate_tools_ok_and_err() {
        let v = validate_tools(&tool_defs()).unwrap();
        assert_eq!(
            v,
            json!([{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            }])
        );
        // 空配列 OK
        assert_eq!(validate_tools(&[]).unwrap(), json!([]));
        // name 空
        let bad = vec![ToolDef {
            name: " ".into(),
            description: None,
            input_schema: json!({}),
        }];
        assert!(validate_tools(&bad).is_err());
        // input_schema が object 以外
        let bad = vec![ToolDef {
            name: "f".into(),
            description: None,
            input_schema: json!("not an object"),
        }];
        assert!(validate_tools(&bad).is_err());
    }

    #[test]
    fn validate_anthropic_tools_rejects_duplicates_and_oversized_descriptions() {
        // 単一定義は通る
        assert!(validate_anthropic_tools(&tool_defs()).is_ok());
        // 空配列も通る
        assert!(validate_anthropic_tools(&[]).is_ok());
        // 重複名 (大文字小文字違いは別名)
        let mut dup = tool_defs();
        dup.push(tool_defs().remove(0));
        let e = format!("{:?}", validate_anthropic_tools(&dup).unwrap_err());
        assert!(e.contains("duplicate"), "{e}");
        let mut case = tool_defs();
        case.push(ToolDef {
            name: "Get_Weather".into(),
            description: None,
            input_schema: json!({}),
        });
        assert!(validate_anthropic_tools(&case).is_ok(), "大文字小文字違いは一意");
        // description 上限: ちょうど上限は通り、1 byte 超過は 400
        let at_limit = vec![ToolDef {
            name: "f".into(),
            description: Some("x".repeat(MAX_TOOL_DESCRIPTION_BYTES)),
            input_schema: json!({}),
        }];
        assert!(validate_anthropic_tools(&at_limit).is_ok());
        let over = vec![ToolDef {
            name: "f".into(),
            description: Some("x".repeat(MAX_TOOL_DESCRIPTION_BYTES + 1)),
            input_schema: json!({}),
        }];
        let e = format!("{:?}", validate_anthropic_tools(&over).unwrap_err());
        assert!(e.contains("too large"), "{e}");
    }

    // ---- tool_use (assistant 履歴) → XML 変換 ----

    #[test]
    fn assistant_tool_use_block_becomes_xml() {
        let m = InMessage {
            role: "assistant".into(),
            content: json!([
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "toolu_01", "name": "get_weather",
                 "input": {"city": "Tokyo", "days": 3, "rain": true}}
            ]),
        };
        let mut ids = HashSet::new();
        let text = m.to_text(&mut ids).unwrap();
        assert_eq!(
            text,
            "Let me check.\n\n<tool_call>\n<function=get_weather>\n\
             <parameter=city>\nTokyo\n</parameter>\n\
             <parameter=days>\n3\n</parameter>\n\
             <parameter=rain>\ntrue\n</parameter>\n\
             </function>\n</tool_call>"
        );
        assert!(ids.contains("toolu_01"));
    }

    #[test]
    fn mixed_text_and_tool_blocks_keep_source_order() {
        let m = InMessage {
            role: "assistant".into(),
            content: json!([
                {"type": "text", "text": "first"},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                 "input": {"city": "Tokyo"}},
                {"type": "text", "text": "last"}
            ]),
        };
        let mut ids = HashSet::new();
        let text = m.to_text(&mut ids).unwrap();
        // text → tool_use は空行区切り、tool_use → text は区切り無し
        // (task 1324 の実装済み契約)。順序はそのまま保たれる。
        assert_eq!(
            text,
            format!(
                "first\n\n{}last",
                tool_use_to_xml("get_weather", &json!({"city": "Tokyo"}))
            ),
            "block の並び順が保たれていない"
        );
    }

    #[test]
    fn tool_results_keep_source_order_not_id_order() {
        let a = InMessage {
            role: "assistant".into(),
            content: json!([
                {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}},
                {"type": "tool_use", "id": "toolu_2", "name": "g", "input": {}}
            ]),
        };
        let mut ids = HashSet::new();
        a.to_text(&mut ids).unwrap();
        let u = InMessage {
            role: "user".into(),
            content: json!([
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "second"},
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "first"}
            ]),
        };
        assert_eq!(
            u.to_text(&mut ids).unwrap(),
            "<tool_response>\nsecond\n</tool_response>\n\
             <tool_response>\nfirst\n</tool_response>",
            "tool_result が id 順に並べ替えられた"
        );
    }

    #[test]
    fn assistant_tool_use_validation_errors() {
        let mut ids = HashSet::new();
        // user への tool_use は不可
        let m = InMessage {
            role: "user".into(),
            content: json!([{"type": "tool_use", "id": "x", "name": "f", "input": {}}]),
        };
        assert!(m.to_text(&mut ids).is_err());
        // input が object 以外
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "x", "name": "f", "input": [1]}]),
        };
        assert!(m.to_text(&mut ids).is_err());
        // id 欠落
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "name": "f", "input": {}}]),
        };
        assert!(m.to_text(&mut ids).is_err());
        // 重複 id
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "dup", "name": "f", "input": {}}]),
        };
        assert!(m.to_text(&mut ids).is_ok());
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "dup", "name": "f", "input": {}}]),
        };
        assert!(m.to_text(&mut ids).is_err());
    }

    // ---- tool_result (user 履歴) → tool_response 変換 ----

    #[test]
    fn user_tool_result_block_becomes_tool_response() {
        let mut ids = HashSet::new();
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "toolu_09", "name": "f", "input": {}}]),
        };
        m.to_text(&mut ids).unwrap();

        // 文字列 content
        let m = InMessage {
            role: "user".into(),
            content: json!([
                {"type": "tool_result", "tool_use_id": "toolu_09", "content": "sunny 25C"}
            ]),
        };
        let text = m.to_text(&mut ids).unwrap();
        assert_eq!(text, "<tool_response>\nsunny 25C\n</tool_response>");

        // 配列 content (text blocks)
        let m = InMessage {
            role: "user".into(),
            content: json!([
                {"type": "tool_result", "tool_use_id": "toolu_09",
                 "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
            ]),
        };
        let text = m.to_text(&mut ids).unwrap();
        assert_eq!(text, "<tool_response>\nab\n</tool_response>");

        // text + tool_result の混合
        let m = InMessage {
            role: "user".into(),
            content: json!([
                {"type": "text", "text": "result below"},
                {"type": "tool_result", "tool_use_id": "toolu_09", "content": "x"}
            ]),
        };
        let text = m.to_text(&mut ids).unwrap();
        assert_eq!(text, "result below\n<tool_response>\nx\n</tool_response>");
    }

    #[test]
    fn user_tool_result_validation_errors() {
        let mut ids = HashSet::new();
        // 未知の tool_use_id
        let m = InMessage {
            role: "user".into(),
            content: json!([{"type": "tool_result", "tool_use_id": "nope", "content": "x"}]),
        };
        assert!(m.to_text(&mut ids).is_err());
        // assistant への tool_result は不可
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_result", "tool_use_id": "nope", "content": "x"}]),
        };
        assert!(m.to_text(&mut ids).is_err());
        // content が文字列/配列以外
        let m = InMessage {
            role: "user".into(),
            content: json!([{"type": "tool_result", "tool_use_id": "nope", "content": 3}]),
        };
        assert!(m.to_text(&mut ids).is_err());
    }

    // ---- task 1061: is_error 型検証と text block の型検証 ----

    #[test]
    fn tool_result_is_error_bool_is_accepted_and_not_woven_into_text() {
        let mut ids = HashSet::new();
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "toolu_e", "name": "f", "input": {}}]),
        };
        m.to_text(&mut ids).unwrap();

        let want = "<tool_response>\nboom\n</tool_response>";
        for is_error in [json!(null), json!(false), json!(true)] {
            let mut block = json!({
                "type": "tool_result", "tool_use_id": "toolu_e", "content": "boom"
            });
            if !is_error.is_null() {
                block["is_error"] = is_error.clone();
            }
            let m = InMessage {
                role: "user".into(),
                content: json!([block]),
            };
            assert_eq!(m.to_text(&mut ids).unwrap(), want, "is_error={is_error}");
        }
    }

    #[test]
    fn tool_result_is_error_non_bool_is_rejected() {
        let mut ids = HashSet::new();
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "toolu_e", "name": "f", "input": {}}]),
        };
        m.to_text(&mut ids).unwrap();
        for bad in [json!("true"), json!(1), json!(0.0), json!([]), json!({}), json!(null)] {
            let m = InMessage {
                role: "user".into(),
                content: json!([{
                    "type": "tool_result", "tool_use_id": "toolu_e",
                    "content": "x", "is_error": bad
                }]),
            };
            let err = m.to_text(&mut ids).unwrap_err();
            assert!(
                format!("{err:?}").contains("is_error"),
                "is_error={bad} のエラーが is_error に言及しない: {err:?}"
            );
        }
    }

    #[test]
    fn tool_result_text_block_text_must_be_string() {
        let mut ids = HashSet::new();
        let m = InMessage {
            role: "assistant".into(),
            content: json!([{"type": "tool_use", "id": "toolu_t", "name": "f", "input": {}}]),
        };
        m.to_text(&mut ids).unwrap();
        // 欠落 / null は空文字として受理
        let m = InMessage {
            role: "user".into(),
            content: json!([{
                "type": "tool_result", "tool_use_id": "toolu_t",
                "content": [{"type": "text", "text": "a"}, {"type": "text"}]
            }]),
        };
        assert_eq!(
            m.to_text(&mut ids).unwrap(),
            "<tool_response>\na\n</tool_response>"
        );
        // 型違いは 400
        for bad in [json!(3), json!(true), json!(["x"]), json!({"t": 1})] {
            let m = InMessage {
                role: "user".into(),
                content: json!([{
                    "type": "tool_result", "tool_use_id": "toolu_t",
                    "content": [{"type": "text", "text": bad}]
                }]),
            };
            assert!(m.to_text(&mut ids).is_err(), "text={bad} が受理された");
        }
    }

    // ---- tool_call 抽出 ----

    fn xml_call(name: &str, params: &[(&str, &str)]) -> String {
        let mut s = format!("<tool_call>\n<function={name}>\n");
        for (k, v) in params {
            s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
        }
        s.push_str("</function>\n</tool_call>");
        s
    }

    #[test]
    fn extract_xml_tool_call_with_text() {
        let text = format!(
            "Let me check the weather.\n\n{}\n",
            xml_call("get_weather", &[("city", "Tokyo"), ("days", "3")])
        );
        let (clean, calls) = extract_tool_calls(&text);
        assert_eq!(clean, "Let me check the weather.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].input,
            json!({"city": "Tokyo", "days": 3}) // 文字列は raw・数値は JSON 値
        );
    }

    #[test]
    fn extract_multiple_calls_in_order() {
        let text = format!(
            "{}\nmiddle text\n{}",
            xml_call("f1", &[("a", "1")]),
            xml_call("f2", &[])
        );
        let (clean, calls) = extract_tool_calls(&text);
        assert_eq!(clean, "middle text");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "f1");
        assert_eq!(calls[0].input, json!({"a": 1}));
        assert_eq!(calls[1].name, "f2");
        assert_eq!(calls[1].input, json!({}));
    }

    #[test]
    fn extract_xml_param_value_types() {
        let text = xml_call(
            "f",
            &[
                ("s", "hello world"),              // raw 文字列
                ("n", "42"),                        // 数値
                ("b", "false"),                     // 真偽
                ("arr", "[1, 2]"),                  // 配列
                ("obj", "{\"k\": \"v\"}"),          // object
                ("q", "\"quoted\""),                // 引用文字列
                ("multi", "line1\nline2"),          // 複数行 raw 文字列
            ],
        );
        let (clean, calls) = extract_tool_calls(&text);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].input,
            json!({
                "s": "hello world",
                "n": 42,
                "b": false,
                "arr": [1, 2],
                "obj": {"k": "v"},
                "q": "quoted",
                "multi": "line1\nline2",
            })
        );
    }

    #[test]
    fn extract_json_style_tool_call() {
        let (clean, calls) = extract_tool_calls(
            r#"prefix
<tool_call>
{"name": "get_weather", "arguments": {"city": "Osaka"}}
</tool_call>"#,
        );
        assert_eq!(clean, "prefix");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].input, json!({"city": "Osaka"}));

        // parameters / input キーも受ける・arguments 無しは {}
        for args_key in ["parameters", "input"] {
            let body = format!(
                r#"{{"name": "f", "{args_key}": {{"x": 1}}}}"#
            );
            let text = format!("<tool_call>\n{body}\n</tool_call>");
            let (_, calls) = extract_tool_calls(&text);
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].input, json!({"x": 1}));
        }
        let (_, calls) = extract_tool_calls("<tool_call>\n{\"name\": \"f\"}\n</tool_call>");
        assert_eq!(calls[0].input, json!({}));

        // task 3679: arguments/parameters/input がオブジェクトでない場合は
        // 形式不一致としてテキストに残す (以前は is_object() 確認後の unwrap)。
        for bad in ["\"str\"", "[]", "null", "1"] {
            let text = format!("<tool_call>\n{{\"name\": \"f\", \"arguments\": {bad}}}\n</tool_call>");
            let (clean, calls) = extract_tool_calls(&text);
            assert!(calls.is_empty(), "arguments={bad} が呼び出しになった");
            assert_eq!(clean, text);
        }
    }

    #[test]
    fn incomplete_or_invalid_blocks_stay_in_text() {
        // 未完結 (閉じ tag 無し)
        let (clean, calls) = extract_tool_calls("<tool_call>\n<function=f>\n");
        assert!(calls.is_empty());
        assert_eq!(clean, "<tool_call>\n<function=f>");

        // 閉じているが中身が不正 (name 欠落 JSON)
        let (clean, calls) = extract_tool_calls("<tool_call>\n{\"arguments\": {}}\n</tool_call>");
        assert!(calls.is_empty());
        assert_eq!(clean, "<tool_call>\n{\"arguments\": {}}\n</tool_call>");

        // name が空の XML
        let (clean, calls) = extract_tool_calls("<tool_call>\n<function=>\n</function>\n</tool_call>");
        assert!(calls.is_empty());
        assert_eq!(clean, "<tool_call>\n<function=>\n</function>\n</tool_call>");

        // tool_call tag 無し
        let (clean, calls) = extract_tool_calls("just text");
        assert!(calls.is_empty());
        assert_eq!(clean, "just text");
    }

    #[test]
    fn roundtrip_history_xml_is_extracted() {
        // 履歴織り込み (tool_use_to_xml) で作ったテキストは抽出関数で復元できる
        let xml = tool_use_to_xml(
            "get_weather",
            &json!({"city": "Tokyo", "days": 3, "rain": true}),
        );
        let (clean, calls) = extract_tool_calls(&xml);
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].input, json!({"city": "Tokyo", "days": 3, "rain": true}));
    }

    // ---- 応答 JSON 組み立て ----

    #[test]
    fn message_json_without_calls_is_legacy() {
        let out = chat_output("hello");
        let v = message_json("m", &out, &[]);
        assert_eq!(
            v["content"],
            json!([{"type": "text", "text": "hello"}])
        );
        assert_eq!(v["stop_reason"], "end_turn");
    }

    #[test]
    fn message_json_with_calls_has_tool_use_blocks() {
        let out = chat_output(format!(
            "Checking...\n{}",
            xml_call("get_weather", &[("city", "Tokyo")])
        ));
        let (clean, calls) = extract_tool_calls(&out.text);
        let out = ChatOutput { text: clean, ..out };
        let v = message_json("m", &out, &calls);
        assert_eq!(v["stop_reason"], "tool_use");
        assert_eq!(v["stop_sequence"], serde_json::Value::Null);
        let content = v["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "Checking...");
        assert_eq!(content[1]["type"], "tool_use");
        assert_eq!(content[1]["name"], "get_weather");
        assert_eq!(content[1]["input"], json!({"city": "Tokyo"}));
        let id = content[1]["id"].as_str().unwrap();
        assert!(id.starts_with("toolu_") && id.len() == "toolu_".len() + 24);
    }

    #[test]
    fn message_json_empty_text_with_calls_drops_text_block() {
        // handler は extract_tool_calls の trim 済みテキストを渡すため同じにする
        let (clean, _) = extract_tool_calls("  \n");
        let out = chat_output(clean);
        let v = message_json("m", &out, &[ExtractedToolCall {
            name: "f".into(),
            input: json!({}),
        }]);
        let content = v["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["type"], "tool_use");
    }
}

/// s56 (T2): 反復抑止の追加パラメータ (frequency / presence / no_repeat_ngram)
/// の受理・検証・GenParams への伝播。
#[cfg(test)]
mod anti_repetition_tests {
    use super::*;

    fn req(v: serde_json::Value) -> MessagesRequest {
        let mut base = serde_json::json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        });
        for (k, val) in v.as_object().unwrap() {
            base[k] = val.clone();
        }
        serde_json::from_value(base).expect("リクエストがパースできない")
    }

    /// 未指定 = すべて None (無効)。追加フィールドの既定は挙動不変。
    #[test]
    fn anti_repetition_absent_is_none() {
        let r = req(serde_json::json!({}));
        assert_eq!(r.frequency_penalty, None);
        assert_eq!(r.presence_penalty, None);
        assert_eq!(r.no_repeat_ngram_size, None);
        let a = parse_anti_repetition(&r).unwrap();
        assert_eq!(a, GenAntiRepetition::default());
    }

    /// 指定値がそのまま通る (frequency/presence は負値も許す・n=2 以上)。
    #[test]
    fn anti_repetition_values_are_passed_through() {
        let r = req(serde_json::json!({
            "frequency_penalty": 0.5, "presence_penalty": -0.25, "no_repeat_ngram_size": 4
        }));
        let a = parse_anti_repetition(&r).unwrap();
        assert_eq!(a.frequency, Some(0.5));
        assert_eq!(a.presence, Some(-0.25));
        assert_eq!(a.no_repeat_ngram_size, Some(4));
    }

    /// 0.0 は「無効」= None に正規化される (既定と同じ経路に落ちる)。
    #[test]
    fn anti_repetition_zero_is_normalized_to_none() {
        let r = req(serde_json::json!({"frequency_penalty": 0.0, "presence_penalty": -0.0}));
        let a = parse_anti_repetition(&r).unwrap();
        assert_eq!(a.frequency, None);
        assert_eq!(a.presence, None);
        // 負のゼロも 0 と同じ扱い (符号で分岐しない)
        let r2 = req(serde_json::json!({"frequency_penalty": -0.0}));
        assert_eq!(parse_anti_repetition(&r2).unwrap().frequency, None);
    }

    /// 不正値は 400 (invalid_request_error): n<2 / n>上限 / NaN / inf。
    #[test]
    fn anti_repetition_invalid_values_are_rejected() {
        for v in [
            serde_json::json!({"no_repeat_ngram_size": 0}),
            serde_json::json!({"no_repeat_ngram_size": 1}),
            serde_json::json!({"no_repeat_ngram_size": MAX_NGRAM_SIZE + 1}),
            serde_json::json!({"frequency_penalty": "NaN"}),
            serde_json::json!({"presence_penalty": "inf"}),
            serde_json::json!({"frequency_penalty": 1e40}),
            serde_json::json!({"repetition_penalty": 1e40}),
        ] {
            let r = serde_json::from_value::<MessagesRequest>(serde_json::json!({
                "model": "m", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            }).as_object().map(|o| {
                let mut o = o.clone();
                for (k, val) in v.as_object().unwrap() { o.insert(k.clone(), val.clone()); }
                serde_json::Value::Object(o)
            }).unwrap());
            // パース自体が落ちる場合 (型違い) も不正入力として扱う
            if let Ok(r) = r {
                assert!(parse_anti_repetition(&r).is_err(), "受理してはいけない: {v}");
            }
        }
        // 境界: n = 2 と n = 上限は受理
        for n in [2usize, MAX_NGRAM_SIZE] {
            let r = req(serde_json::json!({"no_repeat_ngram_size": n}));
            assert_eq!(parse_anti_repetition(&r).unwrap().no_repeat_ngram_size, Some(n));
        }
    }

    /// エラーは 400 invalid_request_error (既存の作法と同じ)。
    #[test]
    fn anti_repetition_error_is_400_invalid_request() {
        let r = req(serde_json::json!({"no_repeat_ngram_size": 1}));
        let e = parse_anti_repetition(&r).unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        assert_eq!(e.kind, "invalid_request_error");
        assert!(e.message.contains("no_repeat_ngram_size"), "{}", e.message);
    }

    /// ハンドラが組む GenParams と同じ形で 3 フィールドが伝わること
    /// (engine 側の AntiRepetition に落ちて no-op 判定が変わる)。
    #[test]
    fn anti_repetition_reaches_gen_params() {
        let r = req(serde_json::json!({
            "repetition_penalty": 1.1,
            "frequency_penalty": 0.3,
            "presence_penalty": 0.2,
            "no_repeat_ngram_size": 3,
        }));
        let a = parse_anti_repetition(&r).unwrap();
        let params = GenParams {
            max_tokens: resolve_max_tokens(r.max_tokens, r.max_completion_tokens),
            temperature: r.temperature,
            top_p: r.top_p,
            top_k: r.top_k,
            stop_sequences: r.stop_sequences.clone(),
            seed: None,
            repetition_penalty: r.repetition_penalty,
            frequency_penalty: a.frequency,
            presence_penalty: a.presence,
            no_repeat_ngram_size: a.no_repeat_ngram_size,
        };
        assert_eq!(params.repetition_penalty, Some(1.1));
        assert_eq!(params.frequency_penalty, Some(0.3));
        assert_eq!(params.presence_penalty, Some(0.2));
        assert_eq!(params.no_repeat_ngram_size, Some(3));
        let ar = denno_engine::sampler::AntiRepetition {
            repetition_penalty: params.repetition_penalty,
            frequency_penalty: params.frequency_penalty,
            presence_penalty: params.presence_penalty,
            no_repeat_ngram_size: params.no_repeat_ngram_size,
        };
        assert!(!ar.is_noop(), "指定時は no-op ではない (適用される)");
        // すべて未指定なら no-op (= 既定挙動不変)
        let r0 = req(serde_json::json!({}));
        let a0 = parse_anti_repetition(&r0).unwrap();
        let ar0 = denno_engine::sampler::AntiRepetition {
            repetition_penalty: r0.repetition_penalty,
            frequency_penalty: a0.frequency,
            presence_penalty: a0.presence,
            no_repeat_ngram_size: a0.no_repeat_ngram_size,
        };
        assert!(ar0.is_noop());
    }
}

#[cfg(test)]
mod temperature_cap_tests {
    use super::apply_temperature_cap;

    #[test]
    fn no_cap_is_passthrough() {
        // フラグ未指定なら従来と完全に同一 (None は None のまま = sampler 既定)
        assert_eq!(apply_temperature_cap(None, None), None);
        assert_eq!(apply_temperature_cap(Some(1.0), None), Some(1.0));
        assert_eq!(apply_temperature_cap(Some(0.3), None), Some(0.3));
    }

    #[test]
    fn cap_clamps_requested_temperature() {
        assert_eq!(apply_temperature_cap(Some(1.0), Some(0.7)), Some(0.7));
        assert_eq!(apply_temperature_cap(Some(0.9), Some(0.7)), Some(0.7));
        assert_eq!(apply_temperature_cap(Some(0.3), Some(0.7)), Some(0.3));
    }

    #[test]
    fn cap_applies_to_default_when_omitted() {
        // sampler の既定は 1.0 なので、リクエスト未指定でも cap で頭打ちにする
        assert_eq!(apply_temperature_cap(None, Some(0.7)), Some(0.7));
        assert_eq!(apply_temperature_cap(None, Some(0.0)), Some(0.0));
    }

    #[test]
    fn cap_above_request_does_not_raise_it() {
        assert_eq!(apply_temperature_cap(Some(0.2), Some(2.0)), Some(0.2));
    }
}

/// task 991: `system` のブロック配列の正規化 (連結順・空 text・マルチモーダル拒否)。
#[cfg(test)]
mod system_blocks_991_tests {
    use super::system_to_text;
    use serde_json::json;

    fn err_msg(v: serde_json::Value) -> String {
        match system_to_text(&Some(v)) {
            Ok(ok) => panic!("400 を期待したが通った: {ok:?}"),
            Err(e) => format!("{e:?}"),
        }
    }

    #[test]
    fn string_system_is_passthrough() {
        assert_eq!(
            system_to_text(&Some(json!("You are a test."))).unwrap(),
            Some("You are a test.".to_string())
        );
        assert_eq!(system_to_text(&None).unwrap(), None);
        // 空文字列は従来どおり通す (ブロック配列の空 text だけが 400)
        assert_eq!(system_to_text(&Some(json!(""))).unwrap(), Some(String::new()));
    }

    #[test]
    fn multi_blocks_concatenate_in_order() {
        // 連結順は配列順。区切り文字は挟まない (単一ブロック経路と同じ文字列になる)
        let v = json!([
            {"type": "text", "text": "aaa"},
            {"type": "text", "text": "bbb", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "ccc"},
        ]);
        assert_eq!(system_to_text(&Some(v)).unwrap(), Some("aaabbbccc".to_string()));
    }

    #[test]
    fn single_text_block_matches_string_form() {
        let blk = system_to_text(&Some(json!([{"type": "text", "text": "abc"}]))).unwrap();
        let s = system_to_text(&Some(json!("abc"))).unwrap();
        assert_eq!(blk, s);
    }

    #[test]
    fn empty_system_array_is_empty_string() {
        assert_eq!(
            system_to_text(&Some(json!([]))).unwrap(),
            Some(String::new())
        );
    }

    #[test]
    fn empty_or_whitespace_text_block_is_rejected() {
        for text in ["", " ", "\n\t "] {
            let m = err_msg(json!([{"type": "text", "text": text}]));
            assert!(m.contains("system[0].text"), "message = {m}");
            assert!(m.contains("non-empty"), "message = {m}");
        }
    }

    #[test]
    fn missing_or_non_string_text_is_rejected() {
        let m = err_msg(json!([{"type": "text"}]));
        assert!(m.contains("system[0].text: must be a string"), "message = {m}");
        let m = err_msg(json!([{"type": "text", "text": 5}]));
        assert!(m.contains("system[0].text: must be a string"), "message = {m}");
        let m = err_msg(json!([{"type": "text", "text": null}]));
        assert!(m.contains("system[0].text: must be a string"), "message = {m}");
    }

    #[test]
    fn multimodal_blocks_are_rejected() {
        let image = json!([{
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}
        }]);
        let m = err_msg(image);
        assert!(m.contains("system[0].type"), "message = {m}");
        assert!(m.contains("image"), "message = {m}");

        let doc = json!([{
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": "hi"}
        }]);
        let m = err_msg(doc);
        assert!(m.contains("system[0].type"), "message = {m}");
        assert!(m.contains("document"), "message = {m}");

        // 2 個目が image なら index が 1 になる
        let mixed = json!([
            {"type": "text", "text": "ok"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}},
        ]);
        let m = err_msg(mixed);
        assert!(m.contains("system[1].type"), "message = {m}");
    }

    #[test]
    fn missing_type_and_non_object_blocks_are_rejected() {
        let m = err_msg(json!([{"text": "hi"}]));
        assert!(m.contains("system[0].type"), "message = {m}");
        let m = err_msg(json!([{"type": 3, "text": "hi"}]));
        assert!(m.contains("system[0].type"), "message = {m}");
        let m = err_msg(json!(["hi"]));
        assert!(m.contains("system[0]: each block must be an object"), "message = {m}");
    }

    #[test]
    fn non_string_non_array_system_is_rejected() {
        let m = err_msg(json!(42));
        assert!(m.contains("system must be a string or an array"), "message = {m}");
        let m = err_msg(json!({"type": "text", "text": "hi"}));
        assert!(m.contains("system must be a string or an array"), "message = {m}");
    }
}

// task 3186: リクエスト経路の Mutex 取得が poison で死なないことを固定する。
#[cfg(test)]
mod engine_lock_recover_tests {
    use super::lock_recover;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// 正常時は普通に取れる。
    #[test]
    fn unpoisoned_mutex_locks_normally() {
        let m = Mutex::new(7u32);
        assert_eq!(*lock_recover(&m), 7);
        assert!(!m.is_poisoned());
    }

    /// poison された後でも値を読める (回復経路が実際に走る)。
    ///
    /// `lock().unwrap()` だとここで 2 回目の取得が panic する。回復しないと
    /// ワーカースレッド / ハンドラが同じ panic を繰り返す。
    #[test]
    fn poisoned_mutex_is_recovered() {
        let m = Arc::new(Mutex::new(11u32));
        let m2 = m.clone();
        let poisoned = std::thread::spawn(move || {
            let mut g = m2.lock().unwrap();
            *g = 12;
            panic!("poison on purpose");
        })
        .join();
        assert!(poisoned.is_err(), "意図した panic が伝わっていない");
        assert!(m.is_poisoned(), "Mutex が poisoned になっていない (試験が空振り)");

        // ここが回復経路。旧実装 (`lock().unwrap()`) はこの行で panic する。
        let g = lock_recover(&m);
        assert_eq!(*g, 12, "panic 直前の書き込みが失われている");

        // 回復後もロックは使える (poisoned フラグは残るが取得は成功する)。
        drop(g);
        let hits = AtomicUsize::new(0);
        {
            let g = lock_recover(&m);
            hits.store(*g as usize, Ordering::Relaxed);
        }
        assert_eq!(hits.load(Ordering::Relaxed), 12);
    }
}
