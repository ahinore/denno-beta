//! P793/P797: OpenAI Chat Completions 互換エンドポイント (`POST /v1/chat/completions`)。
//!
//! `/v1/messages` と **同じ** Scheduler・chat template・KV prefix cache・engine を
//! 通す。違うのはワイヤ形式だけ:
//!
//! - リクエスト: OpenAI の `messages` / `stop` / `stream_options` / `tools` /
//!   `tool_choice` / `response_format`
//! - 応答: `chat.completion` (非ストリーム) と `chat.completion.chunk` (SSE)
//!
//! 既存の Anthropic 経路 (`/v1/messages`) には一切触らない。ストリームは
//! scheduler の [`crate::scheduler::RawEvent`] (生 delta) を HTTP 側で
//! chunk へ組み直す。
//!
//! P797 (tool calling): ツール定義は engine の [`crate::ToolDef`] へ、履歴の
//! assistant `tool_calls` / `role="tool"` は `/v1/messages` と同一の
//! `<tool_call>` / `<tool_response>` テキストへ写す。モデル出力からの抽出は
//! 既存の [`crate::extract_tool_calls`]、ストリームの block 境界検出は既存の
//! [`crate::stream_asm::StreamAssembler`] をそのまま使い、そのイベント列を
//! OpenAI の `delta.tool_calls` へ翻訳する (抽出/組立の意味論を二重実装しない)。
//!
//! P837: 追加 2 経路。
//! - `response_format: {"type":"json_schema", ...}` (Structured Outputs):
//!   スキーマを検証し (厳格モードの制約は [`crate::json_schema`])、スキーマ本文を
//!   system へ埋め込む。トークン拘束デコードは行わない (docs/api.md に明記)。
//! - `POST /v1/completions`: chat template を通さない raw prompt の続き生成
//!   (scheduler は [`crate::scheduler::Job::Chat`] / `OpenaiStream` の
//!   `raw_prompt` 経路をそのまま使う)。
//!
//! 対応フィールド (docs/api.md §POST /v1/chat/completions):
//! `model` / `messages` (system・developer・user・assistant (+ `tool_calls`)・
//! tool・function、content は文字列 or text part 配列) / `max_tokens` /
//! `max_completion_tokens` / `temperature` / `top_p` / `stop` (文字列 or 配列) /
//! `stream` / `stream_options.include_usage` / `tools` / `tool_choice` /
//! `response_format` (`text` | `json_object` | `json_schema`)。未知フィールドは無視する
//! (serde 既定)。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Extension, FromRequestParts, Path, State};
use axum::http::request::Parts;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use denno_engine::{ChatMessage, GenParams, TokenLogprob, ToolConstraint};
use rand::Rng;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;

use crate::scheduler::RawEvent;
use crate::stream_asm::StreamAssembler;
use crate::{
    apply_temperature_cap, brief_system, check_auth, debug_api_error, extract_tool_calls,
    parse_tool_choice, resolve_max_tokens, tool_use_to_xml, validate_tools, ApiError, AppState,
    ExtractedToolCall, ToolChoice, ToolDef,
};

// ---------- エラー (OpenAI 形式) ----------

/// OpenAI 互換のエラー本文。`{"error": {"message", "type", "param", "code"}}`。
#[derive(Debug)]
pub struct OaError {
    status: StatusCode,
    kind: &'static str,
    message: String,
    param: Option<String>,
    /// P873: `Retry-After` ヘッダ (秒)。None = 付けない。
    retry_after: Option<u64>,
}

impl OaError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into(), param: None, retry_after: None }
    }
    /// P873: `Retry-After` を付ける (過負荷 / レート制限の応答)。
    fn with_retry_after(mut self, secs: u64) -> Self {
        self.retry_after = Some(secs);
        self
    }
    fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
    fn with_param(mut self, p: impl Into<String>) -> Self {
        self.param = Some(p.into());
        self
    }
    /// task 3759: テスト用フック (`role_probe`) が経路横断でメッセージを
    /// 比較するときに、4xx のメッセージ本文だけを読むためのアクセサ。
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn message(&self) -> &str {
        &self.message
    }
    /// task 3759: `role_probe` がハンドラの返すステータスを再現するためのアクセサ。
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn status(&self) -> u16 {
        self.status.as_u16()
    }
}

impl IntoResponse for OaError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": self.param,
                "code": Value::Null,
            }
        });
        let mut resp = (self.status, Json(body)).into_response();
        // P873: 過負荷 / レート制限では再試行までの待ちをヘッダで示す。
        if let Some(secs) = self.retry_after {
            if let Ok(v) = axum::http::HeaderValue::from_str(&secs.to_string()) {
                resp.headers_mut().insert(axum::http::header::RETRY_AFTER, v);
            }
        }
        resp
    }
}

/// `ApiError` (Anthropic 形式) → OpenAI 形式。中身は [`debug_api_error`] で読む
/// (値は既存の分類のままで、この変換は表示形式だけを変える)。
impl From<ApiError> for OaError {
    fn from(e: ApiError) -> Self {
        let retry_after = e.retry_after();
        let (status, kind, message) = debug_api_error(e);
        // Anthropic の type 名を OpenAI の type 名へ寄せる (未知はそのまま)
        let kind = match kind {
            "not_found_error" => "invalid_request_error",
            "overloaded_error" => "server_error",
            "api_error" => "server_error",
            other => other,
        };
        let mut out = Self::new(
            StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            kind,
            message,
        );
        out.retry_after = retry_after;
        out
    }
}

// ---------- モデルカタログ (task 901) ----------
//
// `/v1/models` の 1 件分のメタデータと、`/v1/models/:id` / 各生成経路の
// 別名解決をここに集約する。別名は「同じ重みを指す別の名前」なので、
// 生成経路では canonical 名と区別しない (応答の `model` は canonical を返す)。

/// 環境変数 `DENNO_MODEL_ALIASES` (カンマ区切り)。各項目は `alias` か
/// `alias=target`。`target` が今のモデル名と一致しない項目は無視する
/// (1 プロセス 1 モデルなので、他モデル向けの別名を受けてしまわないようにする)。
fn env_aliases(canonical: &str) -> Vec<String> {
    match std::env::var("DENNO_MODEL_ALIASES") {
        Ok(raw) => parse_aliases(&raw, canonical),
        Err(_) => Vec::new(),
    }
}

/// [`env_aliases`] の本体 (env を読まないので単体テストできる)。
fn parse_aliases(raw: &str, canonical: &str) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let (alias, target) = match item.split_once('=') {
            Some((a, t)) => (a.trim(), Some(t.trim())),
            None => (item, None),
        };
        if alias.is_empty() {
            continue;
        }
        if let Some(t) = target {
            if !t.is_empty() && t != canonical {
                continue;
            }
        }
        out.push(alias.to_string());
    }
    out
}

/// 既定の別名: `model_id` (pull 元 repo id) とその最終セグメント、
/// `model_dir` の basename。どれも canonical 名と同じなら出さない。
fn default_aliases(state: &AppState) -> Vec<String> {
    let mut out = Vec::new();
    let id = state.model_id.trim();
    if !id.is_empty() {
        out.push(id.to_string());
        if let Some(tail) = id.rsplit('/').next() {
            if !tail.is_empty() && tail != id {
                out.push(tail.to_string());
            }
        }
    }
    let dir = state.info.model_dir.trim();
    if !dir.is_empty() {
        out.push(dir.to_string());
    }
    out
}

/// サービング中のモデルに登録された別名 (canonical 名は含めない、重複無し)。
pub(crate) fn model_aliases(state: &AppState) -> Vec<String> {
    let canonical = state.model_name.as_str();
    let mut out: Vec<String> = Vec::new();
    for a in default_aliases(state).into_iter().chain(env_aliases(canonical)) {
        let a = a.trim().to_string();
        if a.is_empty() || a == canonical || out.contains(&a) {
            continue;
        }
        out.push(a);
    }
    out
}

/// `requested` が今サービングしているモデル (canonical 名 or 登録別名) を
/// 指すか。空文字は「未指定」として呼び出し側が扱う。
///
/// task 3004: 前後の空白は無視する。`/api/show` だけが trim していた
/// (task 2461) のを全経路の共通規則へ揃えた。名前の途中の空白・大文字小文字は
/// 引き続き区別する (バイト一致)。
pub(crate) fn model_matches(state: &AppState, requested: &str) -> bool {
    let requested = requested.trim();
    requested == state.model_name || model_aliases(state).iter().any(|a| a == requested)
}

/// モデルの作成時刻 (epoch 秒) の解決順:
/// 1. `DENNO_MODEL_CREATED` (epoch 秒) — 運用が正確な値を与えたいとき。
/// 2. `register_model_dir` で登録された重みディレクトリの mtime
///    (`serve` 起動時のみ。重みを置いた時刻の近似)。
/// 3. このプロセスが最初にカタログを読んだ時刻。
///
/// 学習日時や repo の公開日時は分からない (`EngineInfo::model_dir` は basename
/// だけ) ので、2 は「重みを配置した時刻」の意味でしかない。
fn model_created() -> u64 {
    static CREATED: OnceLock<u64> = OnceLock::new();
    *CREATED.get_or_init(|| {
        let env = std::env::var("DENNO_MODEL_CREATED")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        created_from(env, MODEL_DIR_PATH.get().map(|p| p.as_path())).unwrap_or_else(now_secs)
    })
}

/// [`model_created`] の優先順位だけを持つ純関数 (env も static も読まない)。
fn created_from(env: Option<u64>, dir: Option<&std::path::Path>) -> Option<u64> {
    if env.is_some() {
        return env;
    }
    let dir = dir?;
    let mtime = std::fs::metadata(dir).ok()?.modified().ok()?;
    Some(mtime.duration_since(UNIX_EPOCH).ok()?.as_secs())
}

/// `serve` 起動時に重みディレクトリを 1 回だけ登録する
/// ([`model_created`] が mtime を読むため)。テストは登録しない。
pub(crate) fn register_model_dir(path: &std::path::Path) {
    let _ = MODEL_DIR_PATH.set(path.to_path_buf());
}

/// [`register_model_dir`] が入れる重みディレクトリ (最初の 1 個だけ)。
static MODEL_DIR_PATH: OnceLock<std::path::PathBuf> = OnceLock::new();

/// `/v1/models` の `data[]` 1 件、および `/v1/models/:id` の本文。
/// Anthropic 側フィールド (`type` / `display_name` / `context_length`) と
/// OpenAI 側 (`object` / `owned_by` / `created`) を併記したまま、
/// `context_window` / `aliases` を足す。
pub(crate) fn model_object(state: &AppState) -> Value {
    let name = &state.model_name;
    json!({
        "id": name,
        "object": "model",
        "type": "model",
        "display_name": name,
        "created": model_created(),
        "owned_by": "denno",
        "context_window": state.info.context,
        "context_length": state.info.context,
        "max_context_length": state.info.context,
        "model_id": state.model_id,
        "model_dir": state.info.model_dir,
        "quant": state.info.quant,
        "slots": state.info.slots,
        "layers": state.info.layers,
        "aliases": model_aliases(state),
        "capabilities": {
            "anthropic": true,
            "openai": true,
            "ollama": true,
            "tools": true,
            "streaming": true,
            "count_tokens": true,
            "telemetry": denno_telemetry::enabled(),
        },
    })
}

/// `GET /v1/models/:id` の `:id` (task 3061)。
///
/// `Path<String>` を直に取ると、`%FF` / `%C0%AF` のような不正な UTF-8 に
/// 復号されるパーセント表記で axum の抽出器が `400 text/plain`
/// (`Invalid URL: Invalid UTF-8 in \`id\``) を返し、この経路の他のエラー
/// (JSON の 4 フィールド封筒) と形が揃わない。抽出失敗を [`OaError`] に
/// 写して、400 も同じ JSON 封筒にする。
pub(crate) struct ModelId(pub String);

#[axum::async_trait]
impl<S> FromRequestParts<S> for ModelId
where
    S: Send + Sync,
{
    type Rejection = OaError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Path::<String>::from_request_parts(parts, state).await {
            Ok(Path(id)) => Ok(ModelId(id)),
            // パラメータ欠落はルート定義上起きない。実質は不正 UTF-8。
            Err(_) => Err(OaError::invalid("model id is not valid UTF-8")),
        }
    }
}

/// `GET /v1/models/:id`。canonical 名または登録別名なら model object を返し、
/// それ以外は OpenAI 形式の 404 を返す。
///
/// task 961: ルート登録は `lib.rs::router()` の `.route("/v1/models/:id", ...)`
/// に集約した (他のルートと同じ形)。`docs/openapi.yaml` の
/// `GET /v1/models/{id}` と 1:1 で対応する。
pub(crate) async fn model_by_id(
    State(state): State<Arc<AppState>>,
    ModelId(id): ModelId,
    headers: HeaderMap,
) -> Result<Json<Value>, OaError> {
    check_auth(&state, &headers).map_err(OaError::from)?;
    if !model_matches(&state, &id) {
        return Err(OaError::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!(
                "model: {} not found",
                crate::sanitize_model_label(&id)
            ),
        ));
    }
    Ok(Json(model_object(&state)))
}

// ---------- リクエスト DTO ----------

/// `stop` は文字列 or 文字列配列 (OpenAI 仕様)。null は「無し」。
fn de_stop<'de, D>(d: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(d)?;
    Ok(match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![s]
            }
        }
        Some(Value::Array(a)) => a
            .into_iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .filter(|s| !s.is_empty())
            .collect(),
        Some(_) => {
            return Err(serde::de::Error::custom(
                "stop must be a string or an array of strings",
            ))
        }
    })
}

/// P981: `logprobs` は bool のみ (null / 未指定は「無し」)。型違いは
/// serde_json の既定メッセージがフィールド名を含まないため、`param` を
/// 付けられるように明示メッセージで弾く ([`oa_body_error`])。
fn de_opt_logprobs<'de, D>(d: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(b)),
        Some(_) => Err(serde::de::Error::custom("logprobs must be a boolean")),
    }
}

/// P981: `top_logprobs` は整数のみ (0..=20 の範囲検証は [`normalize_logprobs`])。
/// 3.0 のような非整数の数値・文字列・bool は 400。
fn de_opt_top_logprobs<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom("top_logprobs must be an integer (0..=20)")),
        Some(_) => Err(serde::de::Error::custom(
            "top_logprobs must be an integer (0..=20)",
        )),
    }
}

/// P3296: `max_tokens` / `max_completion_tokens` の型違い・i64 範囲外に
/// `error.param` を付けるため、メッセージの先頭にフィールド名を置く
/// (負値の 400 と param の有無を揃える)。
fn de_token_count<'de, D>(d: D, name: &str) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(v) => Ok(Some(v)),
            // 小数・i64 範囲外の整数。値は redact_quoted_values の対象外だが
            // 数値なので秘匿対象にならない。
            None => Err(serde::de::Error::custom(format!(
                "{name}: invalid value: {n}, expected i64"
            ))),
        },
        Some(other) => Err(serde::de::Error::custom(format!(
            "{name}: invalid type: {other}, expected i64"
        ))),
    }
}

/// P3296: `max_tokens` (chat / 旧 completions 共通) の型検証。
fn de_opt_max_tokens<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    de_token_count(d, "max_tokens")
}

/// P3296: `max_completion_tokens` の型検証。
fn de_opt_max_completion_tokens<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    de_token_count(d, "max_completion_tokens")
}

/// P986: `seed` は 64bit 整数のみ。文字列・小数・bool・配列は 400 で
/// `error.param = "seed"` を付ける (OpenAI クライアントが直せるように)。
fn de_opt_seed<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom("seed must be an integer")),
        Some(_) => Err(serde::de::Error::custom("seed must be an integer")),
    }
}

/// 履歴の assistant `tool_calls[].function`。
/// `arguments` は OpenAI 仕様では **JSON 文字列**。デンノ拡張として
/// オブジェクト直書きも受ける (どちらも同じ input へ正規化する)。
#[derive(Debug, Deserialize)]
pub struct OaToolCallFunction {
    pub name: String,
    #[serde(default)]
    pub arguments: Option<Value>,
}

/// 履歴の assistant `tool_calls[]` 1 件。
///
/// `id` は OpenAI クライアントが `role="tool"` の `tool_call_id` で参照するが、
/// chat template は id を参照しないため履歴テキストには使わない (受理のみ)。
#[derive(Debug, Deserialize)]
pub struct OaToolCall {
    #[serde(default)]
    #[allow(dead_code)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub function: OaToolCallFunction,
}

#[derive(Debug, Deserialize)]
pub struct OaMessage {
    pub role: String,
    /// 文字列 or content parts 配列 (null 許容)
    #[serde(default)]
    pub content: Option<Value>,
    /// assistant の tool call 履歴 (OpenAI 形式)
    #[serde(default)]
    pub tool_calls: Option<Vec<OaToolCall>>,
    /// role="tool" の応答が指す tool call id (受理するが履歴テキストには使わない)
    #[serde(default)]
    #[allow(dead_code)]
    pub tool_call_id: Option<String>,
}

/// OpenAI の `tools[]` 1 件 (`type="function"` のみ対応)。
///
/// P1016: `function` 自体を省略可能にし、形の不正は [`map_tools`] が
/// `tools[i]...` の param 付き 400 にする (serde の汎用 400 に落とさない)。
#[derive(Debug, Default, Deserialize)]
pub struct OaFunctionDef {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema。未指定は空オブジェクト schema として扱う。
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct OaTool {
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub function: OaFunctionDef,
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// task 1501: `stream_options` の型検証。
///
/// serde の既定メッセージだと `param` が付かず、`seed` / `logprobs` /
/// `top_logprobs` (P966/P981/P986) と扱いが揃わない。JSON を Value で受けて
/// `stream_options` / `stream_options.include_usage` を先頭に持つメッセージを
/// 作り、[`oa_body_error`] が `error.param` を埋められるようにする。
///
/// 受理する形は従来と同じ:
/// - 未指定 / `null` → `None` (未指定扱い)
/// - `{}` → `include_usage: false`
/// - `{"include_usage": bool}` → その値
/// - 未知フィールドは無視 (OpenAI も同じ)
///
/// 拒否する形 (400):
/// - `stream_options` が object でも null でもない (数値・文字列・配列・bool)
/// - `include_usage` が bool でない (`null` を含む)
fn de_stream_options<'de, D>(d: D) -> Result<Option<StreamOptions>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut obj = match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(m)) => m,
        Some(other) => {
            return Err(serde::de::Error::custom(format!(
                "stream_options must be an object (got {})",
                json_type_name(&other)
            )))
        }
    };
    let include_usage = match obj.remove("include_usage") {
        None => false,
        Some(Value::Bool(b)) => b,
        Some(other) => {
            return Err(serde::de::Error::custom(format!(
                "stream_options.include_usage must be a boolean (got {})",
                json_type_name(&other)
            )))
        }
    };
    Ok(Some(StreamOptions { include_usage }))
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<OaMessage>,
    /// 生成上限。負値は 400 (P966: param 名付き invalid_request_error にするため i64 で受ける)
    /// P3296: 型違い / i64 範囲外も `param` 付きの 400 ([`de_opt_max_tokens`])。
    #[serde(default, deserialize_with = "de_opt_max_tokens")]
    pub max_tokens: Option<i64>,
    #[serde(default, deserialize_with = "de_opt_max_completion_tokens")]
    pub max_completion_tokens: Option<i64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// P966: 候補数。OpenAI 既定は 1。このサーバーは 1 のみ対応 (他は 400)。
    pub n: Option<i64>,
    #[serde(default, deserialize_with = "de_stop")]
    pub stop: Vec<String>,
    pub stream: Option<bool>,
    /// task 1501: 型違いは `param` 付きの 400 ([`de_stream_options`])。
    #[serde(default, deserialize_with = "de_stream_options")]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    /// `{"type": "text" | "json_object" | "json_schema"}` (P837 で json_schema を追加)
    pub response_format: Option<Value>,
    /// P869: true で `choices[].logprobs` を埋める (既定 false = 従来と同一)。
    /// P981: 型違いは `param: "logprobs"` 付きの 400 (deserializer で明示メッセージ)。
    #[serde(default, deserialize_with = "de_opt_logprobs")]
    pub logprobs: Option<bool>,
    /// P869: 各トークンで返す top_logprobs の件数 (0..=20)。`logprobs: true` が必須
    /// P981: 型違い / 非整数は `param: "top_logprobs"` 付きの 400。
    #[serde(default, deserialize_with = "de_opt_top_logprobs")]
    pub top_logprobs: Option<i64>,
    /// P869: サンプリング seed (OpenAI 互換)。未指定は engine 既定 (乱数)
    /// P986: 型違いは `param: "seed"` 付きの 400 (deserializer で明示メッセージ)。
    #[serde(default, deserialize_with = "de_opt_seed")]
    pub seed: Option<i64>,
}

/// `response_format` を検証し、モデルへ渡す追加ヒントを返す。
/// `text` は無変換、`json_object` は「JSON オブジェクトだけを返す」指示、
/// `json_schema` (P837) はスキーマ本文を埋め込んだ指示を system へ足す
/// (未指定時はプロンプト不変 = P793 と同一経路)。
fn response_format_hint(v: &Option<Value>) -> Result<Option<String>, OaError> {
    let Some(v) = v else { return Ok(None) };
    let fmt = crate::json_schema::parse_response_format(v).map_err(|msg| {
        let param = if msg.starts_with("response_format.json_schema") {
            "response_format.json_schema"
        } else {
            "response_format.type"
        };
        OaError::invalid(msg).with_param(param)
    })?;
    Ok(match fmt {
        crate::json_schema::ResponseFormat::Text => None,
        crate::json_schema::ResponseFormat::JsonObject => Some(JSON_OBJECT_HINT.to_string()),
        crate::json_schema::ResponseFormat::JsonSchema(spec) => Some(spec.hint()),
    })
}

/// `response_format: {"type":"json_object"}` のときに system へ足す固定文。
const JSON_OBJECT_HINT: &str =
    "Return a single valid JSON object and nothing else (no markdown fences, no prose).";

/// content (文字列 or parts 配列) を 1 本のテキストにする。
/// text 以外の part (image_url 等) は無視する — モデルはテキスト専用。
fn content_to_text(v: &Option<Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(_) => match p.get("type").and_then(|t| t.as_str()) {
                        Some("text") | Some("input_text") => {
                            out.push_str(p.get("text").and_then(|t| t.as_str()).unwrap_or_default());
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

/// P2921: OpenAI content parts の厳格モード (既定 off)。
///
/// 既定では従来どおり text / input_text 以外の part を無視する
/// (`docs/api.md` と `openai_messages_edge_1614.rs` が固定する契約)。
/// `DENNO_OPENAI_STRICT_CONTENT=1` のとき、テキスト化できない part
/// (`image_url` / `input_audio` / 未知 `type` / 非オブジェクト要素) と
/// 空の parts 配列を 400 で拒否する。Anthropic 経路 (task 991 / 1706) と
/// 同じ「プロンプトから静かに内容を落とさない」方針への opt-in。
pub const STRICT_CONTENT_ENV: &str = "DENNO_OPENAI_STRICT_CONTENT";

/// env はリクエストごとに読む (テストが同一プロセスで切り替えるため)。
fn strict_content_enabled() -> bool {
    matches!(
        std::env::var(STRICT_CONTENT_ENV).ok().as_deref(),
        Some("1") | Some("true") | Some("yes")
    )
}

/// 厳格モードでの content parts 検証。`content_to_text` が黙って捨てる形を
/// すべて 400 にする。エラーは `param` 付きの OpenAI 封筒。
fn validate_content_strict(content: &Option<Value>, i: usize) -> Result<(), OaError> {
    let Some(v) = content else { return Ok(()) };
    match v {
        Value::Null | Value::String(_) => Ok(()),
        Value::Array(parts) => {
            if parts.is_empty() {
                return Err(OaError::invalid(
                    "messages[].content: at least one content part is required",
                )
                .with_param(format!("messages[{i}].content")));
            }
            for (j, p) in parts.iter().enumerate() {
                let param = format!("messages[{i}].content[{j}]");
                match p {
                    // 生文字列要素は従来どおりテキストとして連結する。
                    Value::String(_) => {}
                    Value::Object(_) => match p.get("type").and_then(|t| t.as_str()) {
                        Some("text") | Some("input_text") => {
                            if !matches!(p.get("text"), Some(Value::String(_))) {
                                return Err(OaError::invalid(format!(
                                    "{param}.text: text parts require a string \"text\" field"
                                ))
                                .with_param(param));
                            }
                        }
                        Some(other) => {
                            return Err(OaError::invalid(format!(
                                "{param}.type: unsupported content part {:?} \
                                 (text/input_text parts only)",
                                crate::redact_credential_tokens(other)
                            ))
                            .with_param(param))
                        }
                        None => {
                            return Err(OaError::invalid(format!(
                                "{param}.type: content parts require a string \"type\" field"
                            ))
                            .with_param(param))
                        }
                    },
                    _ => {
                        return Err(OaError::invalid(format!(
                            "{param}: content parts must be objects or strings"
                        ))
                        .with_param(param))
                    }
                }
            }
            Ok(())
        }
        _ => Err(OaError::invalid(
            "messages[].content must be a string or an array of content parts",
        )
        .with_param(format!("messages[{i}].content"))),
    }
}

/// assistant の `tool_calls[]` 1 件を `<tool_call>` XML テキストへ写す。
/// (`/v1/messages` の tool_use block と同一形式 — モデルが見る履歴を揃える)
fn tool_call_to_xml(c: &OaToolCall) -> Result<String, OaError> {
    if let Some(kind) = &c.kind {
        if kind != "function" {
            return Err(OaError::invalid(format!(
                "tool_calls[].type: unsupported value {:?} (function)",
                crate::redact_credential_tokens(kind)
            )));
        }
    }
    if c.function.name.trim().is_empty() {
        return Err(OaError::invalid(
            "tool_calls[].function.name must be a non-empty string",
        ));
    }
    let input = match &c.function.arguments {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(v) if v.is_object() => v,
            Ok(_) => {
                return Err(OaError::invalid(
                    "tool_calls[].function.arguments must be a JSON object string",
                ))
            }
            Err(e) => {
                return Err(OaError::invalid(format!(
                    "tool_calls[].function.arguments is not valid JSON: {e}"
                )))
            }
        },
        Some(v) if v.is_object() => v.clone(),
        Some(_) => {
            return Err(OaError::invalid(
                "tool_calls[].function.arguments must be a JSON object string",
            ))
        }
    };
    Ok(tool_use_to_xml(&c.function.name, &input))
}

/// OpenAI のメッセージ列を (system, chat_messages) へ写す。
///
/// - `system` / `developer` → system
/// - assistant の `tool_calls` → 本文の後ろへ `<tool_call>` XML を連結
///   (`/v1/messages` の tool_use block と同じテキスト)
/// - `tool` / `function` (実行結果) → user 発話の `<tool_response>` 包み
///   (`/v1/messages` の tool_result block と同じテキスト)
///
/// task 3759: `role_probe` (test-hooks) が経路横断比較で直接呼ぶため crate 内公開。
pub(crate) fn split_messages(
    msgs: &[OaMessage],
) -> Result<(Option<String>, Vec<ChatMessage>), OaError> {
    let mut system: Vec<String> = Vec::new();
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let mut text = content_to_text(&m.content);
        match m.role.as_str() {
            "system" | "developer" => system.push(text),
            "user" => out.push(ChatMessage { role: "user".to_string(), content: text }),
            "assistant" => {
                for (j, c) in m.tool_calls.as_deref().unwrap_or(&[]).iter().enumerate() {
                    let xml = tool_call_to_xml(c).map_err(|e| {
                        e.with_param(format!("messages[{i}].tool_calls[{j}]"))
                    })?;
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&xml);
                }
                out.push(ChatMessage { role: "assistant".to_string(), content: text });
            }
            "tool" | "function" => {
                // 公式テンプレートの tool 応答形式 (Anthropic 経路の tool_result と同一)。
                // `tool_call_id` は受理するが、テンプレートは id を参照しないため使わない。
                out.push(ChatMessage {
                    role: "user".to_string(),
                    content: format!("<tool_response>\n{text}\n</tool_response>"),
                });
            }
            other => {
                // P2921: role は任意文字列なので、資格情報の形をした値を
                // error.message へ反射しない (canary 漏れの監査で検出)。
                return Err(OaError::invalid(format!(
                    "messages[{i}].role: unsupported role {:?} \
                     (expected system, developer, user, assistant, tool or function)",
                    crate::redact_credential_tokens(other)
                ))
                .with_param(format!("messages[{i}].role")))
            }
        }
    }
    // task 3119: 空の system / developer (content が null・空文字・空 parts・
    // 非テキスト parts のみ) は system プロンプトへ空行を足さない。
    // 従来は空文字列も連結対象だったため、`["", "keep"]` が `"\nkeep"` になり、
    // brief_system の前置きと合わせて余分な改行 (= 実トークン増) が入っていた。
    system.retain(|s| !s.is_empty());
    let system = if system.is_empty() { None } else { Some(system.join("\n")) };
    Ok((system, out))
}

/// OpenAI の `tools[]` を engine の [`ToolDef`] 列へ写す。
fn map_tools(tools: &Option<Vec<Value>>) -> Result<Vec<ToolDef>, OaError> {
    let Some(tools) = tools else { return Ok(Vec::new()) };
    let mut out = Vec::with_capacity(tools.len());
    for (i, raw) in tools.iter().enumerate() {
        // P1016: 要素の形の不正は `tools[i]` の param 付き 400 にする
        // (serde の汎用 body エラーへ落とすと param が付かない)。
        let t: OaTool = serde_json::from_value(raw.clone()).map_err(|e| {
            OaError::invalid(format!("tools[{i}] is not a valid tool definition: {e}"))
                .with_param(format!("tools[{i}]"))
        })?;
        if let Some(kind) = &t.kind {
            if kind != "function" {
                return Err(OaError::invalid(format!(
                    "tools[{i}].type: unsupported value {kind:?} (function)"
                ))
                .with_param(format!("tools[{i}].type")));
            }
        }
        if t.function.name.trim().is_empty() {
            return Err(OaError::invalid(format!(
                "tools[{i}].function.name must be a non-empty string"
            ))
            .with_param(format!("tools[{i}].function.name")));
        }
        let input_schema = match &t.function.parameters {
            None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
            Some(v) if v.is_object() => v.clone(),
            Some(_) => {
                return Err(OaError::invalid(format!(
                    "tools[{i}].function.parameters must be a JSON object"
                ))
                .with_param(format!("tools[{i}].function.parameters")))
            }
        };
        out.push(ToolDef {
            name: t.function.name.clone(),
            description: t.function.description.clone(),
            input_schema,
        });
    }
    Ok(out)
}

/// OpenAI の `tool_choice` を既存の [`parse_tool_choice`] が読む形へ正規化する。
///
/// - `"auto"` / `"none"` → そのまま
/// - `"required"` → `"any"` (拘束デコードを有効にする)
/// - `{"type":"function","function":{"name":..}}` → `{"type":"tool","name":..}`
fn oa_tool_choice_value(v: &Option<Value>) -> Result<Option<Value>, OaError> {
    let Some(v) = v else { return Ok(None) };
    let normalized = match v {
        Value::String(s) => match s.as_str() {
            "auto" => json!("auto"),
            "none" => json!("none"),
            "required" => json!("any"),
            other => {
                return Err(OaError::invalid(format!(
                    "tool_choice: unsupported value {:?} (auto/none/required)",
                    crate::redact_credential_tokens(other)
                ))
                .with_param("tool_choice"))
            }
        },
        Value::Object(m) => {
            let ty = m
                .get("type")
                .and_then(|t| t.as_str())
                .ok_or_else(|| {
                    OaError::invalid("tool_choice: object form requires a string \"type\"")
                        .with_param("tool_choice")
                })?;
            match ty {
                "auto" | "none" => json!(ty),
                "required" | "any" => json!("any"),
                "function" => {
                    let name = m
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .ok_or_else(|| {
                            OaError::invalid(
                                "tool_choice: {\"type\":\"function\"} requires a string function.name",
                            )
                            .with_param("tool_choice")
                        })?;
                    if name.is_empty() {
                        return Err(OaError::invalid(
                            "tool_choice: function.name must be non-empty",
                        )
                        .with_param("tool_choice"));
                    }
                    json!({"type": "tool", "name": name})
                }
                other => {
                    return Err(OaError::invalid(format!(
                        "tool_choice.type: unsupported value {:?} (auto/none/required/function)",
                        crate::redact_credential_tokens(other)
                    ))
                    .with_param("tool_choice"))
                }
            }
        }
        _ => {
            return Err(OaError::invalid(
                "tool_choice must be a string (auto/none/required) or an object",
            )
            .with_param("tool_choice"))
        }
    };
    Ok(Some(normalized))
}

/// engine の stop_reason → OpenAI の finish_reason。
fn finish_reason(engine_reason: &str) -> &'static str {
    match engine_reason {
        "max_tokens" => "length",
        _ => "stop",
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// P986: OpenAI 応答の `system_fingerprint`。
///
/// サーバー構成 (配信モデル名 + 登録モデル ID) から FNV-1a 64bit で決定的に
/// 導く。同一構成なら全リクエスト・全プロセスで同じ値になり、seed /
/// temperature / stream の別には依存しない (OpenAI の意味論に合わせ、
/// 「バックエンド構成が変わったら変わる」識別子として使う)。
fn system_fingerprint(model_name: &str, model_id: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let parts = [model_name, "\0", model_id];
    for part in parts {
        for b in part.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("fp_{h:016x}")
}

fn hex24() -> String {
    let mut rng = rand::thread_rng();
    (0..24).map(|_| format!("{:x}", rng.gen::<u8>() % 16)).collect()
}

/// `chatcmpl-` + 24hex (msg id と同じ乱数経路)。
fn new_chatcmpl_id() -> String {
    format!("chatcmpl-{}", hex24())
}

/// tool call の id (OpenAI の `call_` + 24hex)。
///
/// P1016: 同一応答内で必ず一意になるよう、下位 8 hex にプロセス内で単調増加する
/// カウンタを埋める (上位 16 hex は乱数)。24 hex の形式は OpenAI 互換のまま。
fn new_call_id() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let rnd: u64 = rand::thread_rng().gen();
    format!("call_{rnd:016x}{:08x}", seq as u32)
}

fn usage_json(input_tokens: usize, output_tokens: usize) -> Value {
    json!({
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    })
}

/// task 936: `stream_options.include_usage = true` のとき、usage chunk 以外の
/// 全 chunk に `"usage": null` を載せる (OpenAI の仕様:
/// "All other chunks will also include a usage field, but with a null value")。
/// false / 未指定なら usage フィールド自体を出さない (従来と同一バイト列)。
fn with_usage_slot(mut chunk: Value, include_usage: bool) -> Value {
    if include_usage {
        if let Some(obj) = chunk.as_object_mut() {
            obj.insert("usage".to_string(), Value::Null);
        }
    }
    chunk
}

// ---------- P966: OpenAI サンプリングパラメータの範囲検証 ----------
//
// 範囲外の値は黙って素通しせず、パラメータ名付きの 400 invalid_request_error で
// 返す (chat / completions の両経路で同じ規則)。未指定はすべて従来の既定のまま。

/// `temperature` の上限 (OpenAI 仕様は 0..=2)。
const MAX_TEMPERATURE: f32 = 2.0;

/// `temperature` を検証し、serve 側上限 ([`apply_temperature_cap`]) を適用した
/// 実効値を返す。非有限 (NaN/inf)・負値・上限超は 400。serve 側の cap が設定されて
/// いる場合は、cap で丸めた実効値に対して上限判定する (cap の既存の意味を保つ)。
fn check_temperature(requested: Option<f32>, cap: Option<f32>) -> Result<Option<f32>, OaError> {
    // task 3739: 未指定でも cap を適用する。docs/api.md の `--temperature-cap` は
    // 「temperature 未指定時は sampler 既定の 1.0 をクランプ」と定めており、
    // /v1/messages と Ollama 経路は同じ `apply_temperature_cap` でそうしている。
    // 以前はここで早期 return して cap を落としていた (cap 設定時に OpenAI だけ
    // 既定温度が 1.0 のままになる経路差)。
    let Some(t) = requested else {
        return Ok(apply_temperature_cap(None, cap));
    };
    if !t.is_finite() {
        return Err(OaError::invalid(
            "temperature: must be a finite number (got NaN or infinity)",
        )
        .with_param("temperature"));
    }
    if t < 0.0 {
        return Err(OaError::invalid(format!(
            "temperature: {t} is out of range (0..={MAX_TEMPERATURE})"
        ))
        .with_param("temperature"));
    }
    let eff = apply_temperature_cap(Some(t), cap);
    if let Some(e) = eff {
        if e > MAX_TEMPERATURE {
            return Err(OaError::invalid(format!(
                "temperature: {t} is out of range (0..={MAX_TEMPERATURE})"
            ))
            .with_param("temperature"));
        }
    }
    Ok(eff)
}

/// `top_p` は (0, 1] のみ受理する (OpenAI の nucleus sampling 範囲)。
fn check_top_p(requested: Option<f32>) -> Result<Option<f32>, OaError> {
    let Some(p) = requested else { return Ok(None) };
    if !p.is_finite() {
        return Err(
            OaError::invalid("top_p: must be a finite number (got NaN or infinity)")
                .with_param("top_p"),
        );
    }
    if !(p > 0.0 && p <= 1.0) {
        return Err(OaError::invalid(format!("top_p: {p} is out of range (0, 1]"))
            .with_param("top_p"));
    }
    Ok(Some(p))
}

/// `n` は 1 のみ対応 (複数候補の生成は未実装)。未指定は既定 1。
fn check_n(n: Option<i64>) -> Result<(), OaError> {
    match n {
        None | Some(1) => Ok(()),
        Some(n) => Err(OaError::invalid(format!(
            "n: only n=1 is supported (got {n})"
        ))
        .with_param("n")),
    }
}

/// P2781: 旧 API の `best_of` は 1 のみ対応 (複数候補から最良を選ぶ機能は無い)。
/// 0 / 負値 / 2 以上は 400 (未宣言のまま黙って無視されていた)。
fn check_best_of(best_of: Option<i64>) -> Result<(), OaError> {
    match best_of {
        None | Some(1) => Ok(()),
        Some(v) => Err(OaError::invalid(format!(
            "best_of: only best_of=1 is supported (got {v})"
        ))
        .with_param("best_of")),
    }
}

/// `max_tokens` / `max_completion_tokens` の負値は 400 (param 名付き)。
/// 上限超過は従来どおり [`resolve_max_tokens`] が clamp する。
fn check_max_tokens(
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
) -> Result<(), OaError> {
    for (v, name) in [
        (max_tokens, "max_tokens"),
        (max_completion_tokens, "max_completion_tokens"),
    ] {
        if let Some(v) = v {
            if v < 0 {
                return Err(
                    OaError::invalid(format!("{name}: {v} must be >= 0")).with_param(name)
                );
            }
        }
    }
    Ok(())
}

/// 検証済みの i64 カウントを [`resolve_max_tokens`] の入力 (usize) へ。
fn count_to_usize(v: Option<i64>) -> Option<usize> {
    v.map(|x| x as usize)
}

// ---------- P869: logprobs / seed ----------

/// P981: 本文デコード失敗を OpenAI エラーへ。`logprobs` / `top_logprobs` の
/// 型違いだけはフィールド名が分かるので `param` を持たせる (OpenAI 互換
/// クライアントは `error.param` を見て直す実装がある)。他は従来どおり param 無し。
/// P3296: `max_tokens` / `max_completion_tokens` の型違いも `param` を持つ
/// (負値の 400 と揃える)。
fn oa_body_error(e: serde_json::Error) -> OaError {
    let msg = crate::json_body_error_message(&e);
    let err = OaError::invalid(msg.clone());
    let rest = msg.strip_prefix("invalid request body: ").unwrap_or_default();
    if rest.starts_with("stream_options.include_usage ") {
        // task 1501: include_usage の型違い
        err.with_param("stream_options.include_usage")
    } else if rest.starts_with("stream_options ") {
        // task 1501: stream_options 自体の型違い
        err.with_param("stream_options")
    } else if rest.starts_with("top_logprobs ") {
        err.with_param("top_logprobs")
    } else if rest.starts_with("logprobs ") {
        err.with_param("logprobs")
    } else if rest.starts_with("seed ") {
        // P986: seed の型違い
        err.with_param("seed")
    } else if rest.starts_with("max_completion_tokens: ") {
        // P3296: max_completion_tokens の型違い / i64 範囲外
        err.with_param("max_completion_tokens")
    } else if rest.starts_with("max_tokens: ") {
        // P3296: max_tokens の型違い / i64 範囲外 (負値と同じ param を持つ)
        err.with_param("max_tokens")
    } else if rest.starts_with("best_of ") {
        // P2781: 旧 Completions の best_of の型違い
        err.with_param("best_of")
    } else if rest.starts_with("echo ") {
        // P2781: echo の型違い (chat / completions 共通)
        err.with_param("echo")
    } else {
        err
    }
}

/// `logprobs` / `top_logprobs` を検証し、エンジンへの記録要求
/// (`Some(top_n)`) に正規化する。OpenAI と同じ規則:
/// - `top_logprobs` は 0..=20 (範囲外は 400)
/// - `top_logprobs` は `logprobs: true` が必須 (単独指定は 400)
/// - `logprobs: false` / 未指定なら記録しない (追加コストゼロ)
fn normalize_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
) -> Result<Option<usize>, OaError> {
    let want = logprobs.unwrap_or(false);
    if let Some(n) = top_logprobs {
        if !(0..=20).contains(&n) {
            return Err(OaError::invalid(format!(
                "top_logprobs: {n} is out of range (0..=20)"
            ))
            .with_param("top_logprobs"));
        }
        if !want {
            return Err(OaError::invalid(
                "top_logprobs: requires logprobs=true",
            )
            .with_param("top_logprobs"));
        }
    }
    Ok(if want { Some(top_logprobs.unwrap_or(0) as usize) } else { None })
}

/// P2396: logprob を JSON の数値へ。JSON は NaN / ±Inf を表現できないため
/// (`json!` は null にする)、非有限は有限値へ丸める。+Inf は確率 1 相当
/// (logprob 0)、NaN / -Inf は f32 の最小有限値 (= 「ほぼ 0 の確率」) にする。
fn wire_logprob(v: f32) -> f64 {
    if v.is_finite() {
        v as f64
    } else if v == f32::INFINITY {
        0.0
    } else {
        f32::MIN as f64
    }
}

/// `content[]` 1 件 (`{token, logprob, bytes, top_logprobs}`)。
///
/// P2396: logits 由来の非有限値が混ざっても、ワイヤには有限の数値だけを出す。
/// `top_logprobs` は丸めた後の値で降順に並べ直す (エンジン側の順位は
/// `f32::total_cmp` なので NaN が先頭に来ることがある)。
fn token_logprob_json(t: &TokenLogprob) -> Value {
    let mut top: Vec<_> = t.top.iter().collect();
    top.sort_by(|a, b| wire_logprob(b.logprob).total_cmp(&wire_logprob(a.logprob)));
    json!({
        "token": String::from_utf8_lossy(&t.bytes),
        "logprob": wire_logprob(t.logprob),
        "bytes": t.bytes,
        "top_logprobs": top
            .iter()
            .map(|x| json!({
                "token": String::from_utf8_lossy(&x.bytes),
                "logprob": wire_logprob(x.logprob),
                "bytes": x.bytes,
            }))
            .collect::<Vec<Value>>(),
    })
}

/// `choices[].logprobs` (`{content: [...], refusal: null}`)。
fn choice_logprobs_json(entries: &[TokenLogprob]) -> Value {
    json!({
        "content": entries.iter().map(token_logprob_json).collect::<Vec<Value>>(),
        "refusal": Value::Null,
    })
}

/// 非ストリーム応答の `message`。tool call があれば `tool_calls` を足し、
/// 本文が空なら `content: null` (OpenAI 仕様の tool call 応答と同じ)。
fn completion_message(text: &str, calls: &[ExtractedToolCall]) -> Value {
    let content = if calls.is_empty() || !text.is_empty() {
        Value::String(text.to_string())
    } else {
        Value::Null
    };
    let mut m = json!({"role": "assistant", "content": content});
    if !calls.is_empty() {
        let arr: Vec<Value> = calls
            .iter()
            .map(|c| {
                json!({
                    "id": new_call_id(),
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": serde_json::to_string(&c.input)
                            .unwrap_or_else(|_| "{}".to_string()),
                    },
                })
            })
            .collect();
        m["tool_calls"] = Value::Array(arr);
    }
    m
}

// ---------- ハンドラ ----------

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(limits): Extension<crate::RequestLimits>,
    body: axum::body::Bytes,
) -> Result<Response, OaError> {
    check_auth(&state, &headers).map_err(OaError::from)?;
    // P817: drain 中は新規の生成要求を受けない (/v1/messages と同じ 503)。
    crate::reject_if_draining(&state).map_err(OaError::from)?;
    let req: ChatCompletionRequest = serde_json::from_slice(&body).map_err(oa_body_error)?;
    // task 3844: 配列長の異常値は組み立てより前に 400 (param 付き) で弾く。
    limits
        .check_items("messages", req.messages.len())
        .map_err(|m| OaError::invalid(m).with_param("messages"))?;
    limits
        .check_items("tools", req.tools.as_ref().map_or(0, |t| t.len()))
        .map_err(|m| OaError::invalid(m).with_param("tools"))?;
    limits
        .check_items("stop", req.stop.len())
        .map_err(|m| OaError::invalid(m).with_param("stop"))?;

    // model: /v1/messages と同じ規則 (不一致は 400/404 系。OpenAI は 404 ではなく
    // 400 invalid_request_error を返す実装が多いが、既存の分類を尊重する)
    // task 901: 登録別名 (canonical 名以外) も同じモデルとして受ける。
    if !req.model.trim().is_empty() && !model_matches(&state, &req.model) {
        return Err(OaError::from(ApiError::not_found(format!(
            "model: {} not found",
            crate::sanitize_model_label(&req.model)
        ))));
    }
    if req.messages.is_empty() {
        return Err(OaError::invalid("messages: at least one message is required")
            .with_param("messages"));
    }
    // P966: サンプリング系パラメータの範囲検証 (順序固定 = 決定的な 400)
    check_n(req.n)?;
    check_max_tokens(req.max_tokens, req.max_completion_tokens)?;
    let temperature = check_temperature(req.temperature, state.temperature_cap)?;
    let top_p = check_top_p(req.top_p)?;
    // P2921: opt-in の厳格モードだけ content parts を事前検証する。
    // 既定 off では従来どおり split_messages が text 以外を無視する。
    if strict_content_enabled() {
        for (i, m) in req.messages.iter().enumerate() {
            validate_content_strict(&m.content, i)?;
        }
    }
    let (system, chat_messages) = split_messages(&req.messages)?;
    if chat_messages.is_empty() {
        return Err(
            OaError::invalid("messages: at least one user or assistant message is required")
                .with_param("messages"),
        );
    }
    // P869: logprobs / top_logprobs の検証 (範囲外・単独指定は 400)
    let lp_req = normalize_logprobs(req.logprobs, req.top_logprobs)?;

    // tools / tool_choice: /v1/messages と同じ検証規則を通す
    let tool_defs = map_tools(&req.tools)?;
    if req.tool_choice.is_some() && tool_defs.is_empty() {
        return Err(OaError::invalid("tool_choice is only allowed when tools are provided")
            .with_param("tool_choice"));
    }
    let tool_choice = parse_tool_choice(&oa_tool_choice_value(&req.tool_choice)?)
        .map_err(OaError::from)?;
    let tools_json = validate_tools(&tool_defs).map_err(OaError::from)?;
    if let ToolChoice::Named(n) = &tool_choice {
        if !tool_defs.iter().any(|t| &t.name == n) {
            return Err(OaError::invalid(format!(
                "tool_choice: tool {:?} is not defined in tools",
                crate::redact_credential_tokens(n)
            ))
            .with_param("tool_choice"));
        }
    }
    let tools_active = !tool_defs.is_empty() && tool_choice != ToolChoice::None;
    let tools_for_prompt = if tools_active { Some(tools_json) } else { None };
    let tool_constraint = match &tool_choice {
        ToolChoice::Any => Some(ToolConstraint {
            names: tool_defs.iter().map(|t| t.name.clone()).collect(),
        }),
        ToolChoice::Named(n) => Some(ToolConstraint { names: vec![n.clone()] }),
        ToolChoice::Auto | ToolChoice::None => None,
    };

    // /v1/messages と同じ既定 (thinking = brief) を適用し、同一会話で同一出力にする。
    let mut system = brief_system(system);
    if let Some(hint) = response_format_hint(&req.response_format)? {
        system = Some(match system {
            Some(s) => format!("{s}\n\n{hint}"),
            None => hint.to_string(),
        });
    }
    let enable_thinking = Some(false);
    let params = GenParams {
        max_tokens: resolve_max_tokens(
            count_to_usize(req.max_tokens),
            count_to_usize(req.max_completion_tokens),
        ),
        temperature,
        top_p,
        top_k: None,
        stop_sequences: req.stop.clone(),
        seed: req.seed.map(|s| s as u64),
        repetition_penalty: state.default_repetition_penalty,
        frequency_penalty: None,
        presence_penalty: None,
        no_repeat_ngram_size: None,
    };

    // task 3739: 経路間パリティ比較用のテスト専用記録。
    #[cfg(any(test, feature = "test-hooks"))]
    crate::param_capture::record("/v1/chat/completions", &params);

    if req.stream.unwrap_or(false) {
        stream_response(
            state,
            system,
            chat_messages,
            params,
            req.stream_options,
            tools_for_prompt,
            tool_constraint,
            enable_thinking,
            tools_active,
            lp_req,
        )
        .await
    } else {
        let rx = state
            .scheduler
            .submit_chat_ext(
                system,
                chat_messages,
                params,
                tools_for_prompt,
                tool_constraint,
                enable_thinking,
                lp_req,
            )
            .map_err(|_| queue_full(&state))?;
        let wait = crate::response_wait_timeout(state.scheduler.limits());
        let output = match tokio::time::timeout(wait, rx).await {
            Ok(Ok(Ok(out))) => out,
            Ok(Ok(Err(e))) => return Err(OaError::from(crate::error_from_anyhow(e))),
            Ok(Err(e)) => {
                return Err(OaError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("scheduler dropped: {e}"),
                ))
            }
            Err(_) => {
                return Err(OaError::from(ApiError::gateway_timeout(format!(
                    "timeout: no response from the engine within {:.1}s; \
                     the request was abandoned (retry later)",
                    wait.as_secs_f64()
                ))))
            }
        };
        // tools 有効時だけ抽出する (none / 未指定なら本文は P793 と同一)
        let mut text = output.text;
        let mut calls: Vec<ExtractedToolCall> = Vec::new();
        if tools_active {
            let (clean, extracted) = extract_tool_calls(&text);
            text = clean;
            calls = extracted;
        }
        let finish = if calls.is_empty() {
            finish_reason(output.stop_reason.as_str())
        } else {
            "tool_calls"
        };
        // P869: logprobs 要求時のみ content[] を埋める (非要求は null で従来と同一)。
        // 注: content は生成トークン列 (EOS 除外) に対応し、tool call 抽出で
        // 本文から落ちたトークンも含む。
        let lp_json = match lp_req {
            Some(_) => choice_logprobs_json(&output.logprobs),
            None => Value::Null,
        };
        let created = now_secs();
        // P986: 構成由来の決定的な指紋 (seed / stream に依存しない)。
        let fingerprint = system_fingerprint(&state.model_name, &state.model_id);
        Ok(Json(json!({
            "id": new_chatcmpl_id(),
            "object": "chat.completion",
            "created": created,
            "model": state.model_name,
            "system_fingerprint": fingerprint,
            "choices": [{
                "index": 0,
                "message": completion_message(&text, &calls),
                "logprobs": lp_json,
                "finish_reason": finish,
            }],
            "usage": usage_json(output.input_tokens, output.output_tokens),
        }))
        .into_response())
    }
}

/// P873: キュー満杯 (待ち行列の上限超過)。
///
/// OpenAI のプロトコルでは「一時的な容量不足 = 後で再試行」は **429**
/// (`rate_limit_exceeded`) で、`Retry-After` を添えるのが慣例。Anthropic 経路
/// (`/v1/messages`) は overloaded_error の 503 のまま (プロトコルごとに
/// 適切な形が違うため、ここで分ける)。
fn queue_full(state: &AppState) -> OaError {
    OaError::new(
        StatusCode::TOO_MANY_REQUESTS,
        "rate_limit_exceeded",
        format!(
            // task 2796: in_flight は実測値を載せる (旧: 固定値 1)。
            "server busy: request queue is full (max_queue = {}, in_flight = {}); retry later",
            state.scheduler.max_queue(),
            state.scheduler.in_flight()
        ),
    )
    .with_retry_after(crate::QUEUE_RETRY_AFTER_SECS)
}

/// 1 個の delta chunk を送る。送信失敗 (クライアント切断) は false。
async fn send_delta_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<Event, std::convert::Infallible>>,
    id: &str,
    created: u64,
    model: &str,
    fingerprint: &str,
    delta: Value,
    include_usage: bool,
) -> bool {
    let chunk = with_usage_slot(
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": fingerprint,
            "choices": [{
                "index": 0,
                "delta": delta,
                "logprobs": Value::Null,
                "finish_reason": Value::Null,
            }],
        }),
        include_usage,
    );
    tx.send(Ok(sse_data(&chunk))).await.is_ok()
}

/// P869: 1 トークン分の logprobs を載せた chunk を送る (delta は空)。
/// OpenAI は logprobs を任意の chunk に載せられるので、content と分離して流す。
async fn send_logprob_chunk(
    tx: &tokio::sync::mpsc::Sender<Result<Event, std::convert::Infallible>>,
    id: &str,
    created: u64,
    model: &str,
    fingerprint: &str,
    t: &TokenLogprob,
    include_usage: bool,
) -> bool {
    let chunk = with_usage_slot(
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": fingerprint,
            "choices": [{
                "index": 0,
                "delta": {},
                "logprobs": choice_logprobs_json(std::slice::from_ref(t)),
                "finish_reason": Value::Null,
            }],
        }),
        include_usage,
    );
    tx.send(Ok(sse_data(&chunk))).await.is_ok()
}

/// [`StreamAssembler`] のイベント列を OpenAI の delta へ翻訳する。
///
/// - text_delta → `{"content": ...}`
/// - tool_use start → `{"tool_calls":[{"index":n,"id":..,"type":"function",
///   "function":{"name":..,"arguments":""}}]}`
/// - input_json_delta → `{"tool_calls":[{"index":n,"function":{"arguments":..}}]}`
///
/// tool call の index は送出順 (0 始まり)。id は start の 1 回だけ載せる。
struct OaToolDeltaTranslator {
    /// 送出済み tool call 数 (= 次に割り当てる index)
    emitted: usize,
    /// open 中の tool_use の block index → OpenAI の tool index
    open: Option<usize>,
}

impl OaToolDeltaTranslator {
    fn new() -> Self {
        Self { emitted: 0, open: None }
    }
}

/// task 3839: 応答ボディ (SSE の受信側) が落ちた = クライアント切断を、
/// 次のイベントが届く前でも観測する。
///
/// 旧実装は `raw_rx.recv().await` だけで待っていたため、切断後も **次の
/// イベントが届くまで** (prefill 中や待ち行列中は数十秒) 転送タスクが `raw_rx`
/// を握り続け、スケジューラの `raw.is_closed()` が false のままだった。その間
/// ジョブは生きているとみなされ、切断済みクライアントのために prefill が 1 回
/// 走っていた (`/v1/messages` と Ollama は受信側の drop を直接観測するので
/// prefill 前に打ち切る — この差を無くす)。
///
/// 100ms ごとに `tx.is_closed()` を見るだけ。イベントが流れている間は
/// `recv()` が即座に勝つので通常経路のコストは増えない。
async fn next_event_or_closed(
    raw_rx: &mut tokio::sync::mpsc::Receiver<RawEvent>,
    tx: &tokio::sync::mpsc::Sender<Result<Event, std::convert::Infallible>>,
) -> Option<RawEvent> {
    loop {
        tokio::select! {
            ev = raw_rx.recv() => return ev,
            _ = tokio::time::sleep(std::time::Duration::from_millis(100)) => {
                if tx.is_closed() {
                    return None;
                }
            }
        }
    }
}

/// SSE 応答。scheduler の生イベントを OpenAI chunk へ組み直す。
///
/// `assemble_tools` が true のときだけ [`StreamAssembler`] を通す
/// (`<tool_call>` block の検出と分割到着の境界処理を既存実装へ委ねる)。
#[allow(clippy::too_many_arguments)]
async fn stream_response(
    state: Arc<AppState>,
    system: Option<String>,
    chat_messages: Vec<ChatMessage>,
    params: GenParams,
    stream_options: Option<StreamOptions>,
    tools: Option<Value>,
    constraint: Option<ToolConstraint>,
    enable_thinking: Option<bool>,
    assemble_tools: bool,
    logprobs: Option<usize>,
) -> Result<Response, OaError> {
    let include_usage = stream_options.map(|o| o.include_usage).unwrap_or(false);
    let (raw_tx, mut raw_rx) = tokio::sync::mpsc::channel::<RawEvent>(64);
    state
        .scheduler
        .submit_openai_stream_ext(
            system,
            chat_messages,
            params,
            tools,
            constraint,
            enable_thinking,
            raw_tx,
            logprobs,
        )
        .map_err(|_| queue_full(&state))?;

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, std::convert::Infallible>>(64);
    let id = new_chatcmpl_id();
    let created = now_secs();
    let model = state.model_name.clone();
    // P986: 構成由来の決定的な指紋。全 chunk に同じ値を載せる。
    let fingerprint = system_fingerprint(&state.model_name, &state.model_id);
    tokio::spawn(async move {
        // 最初の chunk: delta.role (OpenAI の慣習どおり content は空文字)
        let first = with_usage_slot(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "system_fingerprint": fingerprint,
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "logprobs": Value::Null,
                    "finish_reason": Value::Null,
                }],
            }),
            include_usage,
        );
        if tx.send(Ok(sse_data(&first))).await.is_err() {
            return; // クライアント切断 → raw_rx を落として生成を打ち切らせる
        }
        let mut reason = "stop";
        let (mut input_tokens, mut output_tokens) = (0usize, 0usize);
        // tools 有効時のみ (P797): block 境界検出は既存アセンブラに任せる
        let mut asm = if assemble_tools { Some(StreamAssembler::new(0)) } else { None };
        let mut tr = OaToolDeltaTranslator::new();
        while let Some(ev) = next_event_or_closed(&mut raw_rx, &tx).await {
            match ev {
                RawEvent::Start { input_tokens: n } => input_tokens = n,
                RawEvent::Delta(text) => {
                    if text.is_empty() {
                        continue;
                    }
                    match asm.as_mut() {
                        None => {
                            if !send_delta_chunk(
                                &tx,
                                &id,
                                created,
                                &model,
                                &fingerprint,
                                json!({"content": text}),
                                include_usage,
                            )
                            .await
                            {
                                return;
                            }
                        }
                        Some(asm) => {
                            asm.push_delta(&text);
                            for e in asm.take_events() {
                                let delta = match e["type"].as_str() {
                                    Some("content_block_start")
                                        if e["content_block"]["type"] == "tool_use" =>
                                    {
                                        let idx = tr.emitted;
                                        tr.emitted += 1;
                                        tr.open = Some(idx);
                                        Some(json!({"tool_calls": [{
                                            "index": idx,
                                            "id": new_call_id(),
                                            "type": "function",
                                            "function": {
                                                "name": e["content_block"]["name"]
                                                    .as_str()
                                                    .unwrap_or_default(),
                                                "arguments": "",
                                            },
                                        }]}))
                                    }
                                    Some("content_block_delta")
                                        if e["delta"]["type"] == "input_json_delta" =>
                                    {
                                        let idx = tr.open.unwrap_or(tr.emitted.saturating_sub(1));
                                        Some(json!({"tool_calls": [{
                                            "index": idx,
                                            "function": {
                                                "arguments": e["delta"]["partial_json"]
                                                    .as_str()
                                                    .unwrap_or_default(),
                                            },
                                        }]}))
                                    }
                                    Some("content_block_delta")
                                        if e["delta"]["type"] == "text_delta" =>
                                    {
                                        let t = e["delta"]["text"].as_str().unwrap_or_default();
                                        if t.is_empty() {
                                            None
                                        } else {
                                            Some(json!({"content": t}))
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(d) = delta {
                                    if !send_delta_chunk(
                                        &tx,
                                        &id,
                                        created,
                                        &model,
                                        &fingerprint,
                                        d,
                                        include_usage,
                                    )
                                    .await
                                    {
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
                RawEvent::Done { input_tokens: i, output_tokens: o, stop_reason, .. } => {
                    input_tokens = i;
                    output_tokens = o;
                    reason = finish_reason(&stop_reason);
                }
                // P869: logprobs (`logprobs=true` のときだけ届く)
                RawEvent::Logprob(t) => {
                    if !send_logprob_chunk(
                        &tx, &id, created, &model, &fingerprint, &t, include_usage,
                    )
                    .await
                    {
                        return;
                    }
                }
                RawEvent::Error(msg) => {
                    // task 3774: リクエスト不正 (プロンプト長超過など) は
                    // 非ストリームの 400 `invalid_request_error` と同じ分類にする。
                    let ty = if msg.contains("invalid_request_error") {
                        "invalid_request_error"
                    } else {
                        "server_error"
                    };
                    let err = json!({
                        "error": {"message": msg, "type": ty, "param": Value::Null, "code": Value::Null}
                    });
                    let _ = tx.send(Ok(sse_data(&err))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
        }
        // 残り (ホールドされていた末尾テキスト / 未完結 block) を流し切る
        if let Some(asm) = asm.as_mut() {
            asm.finish();
            for e in asm.take_events() {
                if e["type"] == "content_block_delta" && e["delta"]["type"] == "text_delta" {
                    let t = e["delta"]["text"].as_str().unwrap_or_default();
                    if !t.is_empty()
                        && !send_delta_chunk(
                            &tx,
                            &id,
                            created,
                            &model,
                            &fingerprint,
                            json!({"content": t}),
                            include_usage,
                        )
                        .await
                    {
                        return;
                    }
                }
            }
            if asm.blocks_emitted() > 0 {
                reason = "tool_calls";
            }
        }
        // 最終 chunk (finish_reason)
        let last = with_usage_slot(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "system_fingerprint": fingerprint,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "logprobs": Value::Null,
                    "finish_reason": reason,
                }],
            }),
            include_usage,
        );
        if tx.send(Ok(sse_data(&last))).await.is_err() {
            return;
        }
        // stream_options.include_usage: choices が空の usage chunk (OpenAI 仕様)
        if include_usage {
            let u = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "system_fingerprint": fingerprint,
                "choices": [],
                "usage": usage_json(input_tokens, output_tokens),
            });
            if tx.send(Ok(sse_data(&u))).await.is_err() {
                return;
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Ok(Sse::new(ReceiverStream::new(rx))
        // OpenAI クライアントは `data: ping` を JSON として解釈しようとするため、
        // SSE のコメント行 (`: ping`) で keep-alive する。
        .keep_alive(
            KeepAlive::new()
                .interval(std::time::Duration::from_secs(2))
                .event(Event::default().comment("ping")),
        )
        .into_response())
}

fn sse_data(v: &Value) -> Event {
    Event::default().data(v.to_string())
}

// ---------- P837: POST /v1/completions (旧 text completions) ----------

/// `POST /v1/completions` のリクエスト (OpenAI 旧 Completions API)。
///
/// chat template を通さず、`prompt` の文字列をそのままトークン化して続きを
/// 生成する (IDE の FIM / インライン補完のように role 包みを望まないクライアント用)。
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: String,
    /// 文字列 or 1 要素の文字列配列。複数プロンプト (batch) とトークン ID 配列は 400。
    pub prompt: Value,
    /// 生成上限。負値は 400 (P966: param 名付き invalid_request_error にするため i64 で受ける)
    /// P3296: 型違い / i64 範囲外も `param` 付きの 400 ([`de_opt_max_tokens`])。
    #[serde(default, deserialize_with = "de_opt_max_tokens")]
    pub max_tokens: Option<i64>,
    #[serde(default, deserialize_with = "de_opt_max_completion_tokens")]
    pub max_completion_tokens: Option<i64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// P966: 候補数。OpenAI 既定は 1。このサーバーは 1 のみ対応 (他は 400)。
    pub n: Option<i64>,
    #[serde(default, deserialize_with = "de_stop")]
    pub stop: Vec<String>,
    pub stream: Option<bool>,
    /// task 1501: 型違いは `param` 付きの 400 ([`de_stream_options`])。
    #[serde(default, deserialize_with = "de_stream_options")]
    pub stream_options: Option<StreamOptions>,
    /// true なら `text` の先頭にプロンプト自身を付ける (OpenAI と同じ)。
    /// P2781: 型違いは `param: "echo"` の 400 ([`de_opt_echo`])。
    #[serde(default, deserialize_with = "de_opt_echo")]
    pub echo: Option<bool>,
    /// P2781: 旧 API の候補数。OpenAI 既定は 1。このサーバーは 1 のみ対応
    /// (`best_of != 1` は 400)。未宣言だと黙って無視され、`best_of: 0` のような
    /// 不正値も 200 で通っていた。型違いは `param: "best_of"` の 400。
    #[serde(default, deserialize_with = "de_opt_best_of")]
    pub best_of: Option<i64>,
    /// P2781: 旧 API の `logprobs` は **整数 0..=5** (chat の bool とは型が違う)。
    /// このサーバーは旧経路で logprobs を返さない (`choices[].logprobs` は null の
    /// まま) が、範囲外・型違いは黙って無視せず 400 にする。bool は従来互換で
    /// 受理して無視する (P2149 / legacy_models_1044 の固定)。
    #[serde(default, deserialize_with = "de_legacy_logprobs")]
    #[allow(dead_code)] // 受理・検証のみ (旧経路は logprobs を返さない)
    pub logprobs: Option<LegacyLogprobs>,
    /// task 3016: 旧 Completions も chat と同じ `seed` を受ける。未宣言だったため
    /// `seed` は黙って無視され、`{"seed": "x"}` のような型違いも 200 で通っていた
    /// (chat は `param: "seed"` の 400)。型違いは [`de_opt_seed`] で弾き、
    /// 値は chat と同じく engine のサンプラへ渡す。
    #[serde(default, deserialize_with = "de_opt_seed")]
    pub seed: Option<i64>,
}

/// P2781: `echo` は bool のみ (null / 未指定は false 扱い)。型違いは
/// `param: "echo"` の 400 になるよう、フィールド名入りのメッセージで弾く
/// ([`oa_body_error`])。
fn de_opt_echo<'de, D>(d: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(b)),
        Some(other) => Err(serde::de::Error::custom(format!(
            "echo must be a boolean (got {})",
            json_type_name(&other)
        ))),
    }
}

/// P2781: `best_of` は整数のみ (1 以外の値は [`check_best_of`] が 400)。
fn de_opt_best_of<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_i64().map(Some).ok_or_else(|| {
            serde::de::Error::custom("best_of must be an integer (got a non-integer number)")
        }),
        Some(other) => Err(serde::de::Error::custom(format!(
            "best_of must be an integer (got {})",
            json_type_name(&other)
        ))),
    }
}

/// P2781: 旧 Completions の `logprobs` (整数 0..=5) の受理結果。
///
/// 値そのものは未使用 (旧経路は logprobs を返さない) が、型と範囲の検証だけは
/// ここで済ませる。`Disabled` は bool (`false` / 従来互換の `true`) と null。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyLogprobs {
    /// bool / null — 従来どおり受理して無視する
    Disabled,
    /// 整数 n (0..=5) — 受理するが、旧経路では値を作らない
    Top(usize),
}

/// P2781: `logprobs` を旧 API の型 (整数 0..=5) で受ける。
/// bool は既存クライアント互換で受理し ([`LegacyLogprobs::Disabled`])、
/// 整数の範囲外・非整数・文字列などは `param: "logprobs"` の 400 になる
/// メッセージで弾く ([`oa_body_error`])。
fn de_legacy_logprobs<'de, D>(d: D) -> Result<Option<LegacyLogprobs>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(d)?;
    Ok(match v {
        None | Some(Value::Null) => None,
        Some(Value::Bool(_)) => Some(LegacyLogprobs::Disabled),
        Some(Value::Number(n)) => {
            let i = n.as_i64().ok_or_else(|| {
                serde::de::Error::custom("logprobs must be an integer in 0..=5")
            })?;
            if !(0..=5).contains(&i) {
                return Err(serde::de::Error::custom(format!(
                    "logprobs must be in 0..=5 (got {i})"
                )));
            }
            Some(LegacyLogprobs::Top(i as usize))
        }
        Some(other) => {
            return Err(serde::de::Error::custom(format!(
                "logprobs must be an integer in 0..=5 (got {})",
                json_type_name(&other)
            )))
        }
    })
}

/// `prompt` を 1 本の文字列へ正規化する。空文字は生成不能なので 400。
fn normalize_prompt(v: &Value) -> Result<String, OaError> {
    let s = match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => {
            if a.len() != 1 {
                return Err(OaError::invalid(format!(
                    "prompt: batch of {} prompts is not supported (send exactly one prompt)",
                    a.len()
                ))
                .with_param("prompt"));
            }
            match &a[0] {
                Value::String(s) => s.clone(),
                other => {
                    return Err(OaError::invalid(format!(
                        "prompt[0]: expected a string, got {}",
                        json_type_name(other)
                    ))
                    .with_param("prompt[0]"))
                }
            }
        }
        other => {
            return Err(OaError::invalid(format!(
                "prompt: expected a string or an array of one string, got {} \
                 (token-id arrays are not supported)",
                json_type_name(other)
            ))
            .with_param("prompt"))
        }
    };
    if s.is_empty() {
        return Err(OaError::invalid("prompt: must be a non-empty string").with_param("prompt"));
    }
    Ok(s)
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// `cmpl-` + 24hex。
fn new_cmpl_id() -> String {
    format!("cmpl-{}", hex24())
}

/// `/v1/completions` の 1 chunk (`object = text_completion`)。
fn completion_chunk(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    finish: Value,
    include_usage: bool,
) -> Value {
    with_usage_slot(
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": text,
                "index": 0,
                "logprobs": Value::Null,
                "finish_reason": finish,
            }],
        }),
        include_usage,
    )
}

pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(limits): Extension<crate::RequestLimits>,
    body: axum::body::Bytes,
) -> Result<Response, OaError> {
    check_auth(&state, &headers).map_err(OaError::from)?;
    crate::reject_if_draining(&state).map_err(OaError::from)?;
    // task 1501: chat 経路と同じ本文エラーマッパを使う (`stream_options` などの
    // 型違いに `error.param` を付ける)。
    let req: CompletionRequest = serde_json::from_slice(&body).map_err(oa_body_error)?;
    // task 3844: `prompt` の配列 (batch) と `stop` の要素数を先に制限する。
    if let Value::Array(a) = &req.prompt {
        limits
            .check_items("prompt", a.len())
            .map_err(|m| OaError::invalid(m).with_param("prompt"))?;
    }
    limits
        .check_items("stop", req.stop.len())
        .map_err(|m| OaError::invalid(m).with_param("stop"))?;

    // task 901: `/v1/chat/completions` と同じく登録別名を受ける。
    if !req.model.trim().is_empty() && !model_matches(&state, &req.model) {
        return Err(OaError::from(ApiError::not_found(format!(
            "model: {} not found",
            crate::sanitize_model_label(&req.model)
        ))));
    }
    let prompt = normalize_prompt(&req.prompt)?;

    // P966: chat 経路と同じサンプリングパラメータ検証 (順序固定)
    check_n(req.n)?;
    // P2781: 旧 API の候補数 (1 のみ対応) と logprobs の範囲は
    // deserializer / ここで 400 にする (以前は未宣言で黙って無視されていた)。
    check_best_of(req.best_of)?;
    check_max_tokens(req.max_tokens, req.max_completion_tokens)?;
    let temperature = check_temperature(req.temperature, state.temperature_cap)?;
    let top_p = check_top_p(req.top_p)?;

    // chat 経路と同じ既定 (max_tokens クランプ・temperature 上限・反復抑止の既定値)
    let params = GenParams {
        max_tokens: resolve_max_tokens(
            count_to_usize(req.max_tokens),
            count_to_usize(req.max_completion_tokens),
        ),
        temperature,
        top_p,
        top_k: None,
        stop_sequences: req.stop.clone(),
        seed: req.seed.map(|s| s as u64),
        repetition_penalty: state.default_repetition_penalty,
        frequency_penalty: None,
        presence_penalty: None,
        no_repeat_ngram_size: None,
    };
    let echo = req.echo.unwrap_or(false);

    // task 3739: 経路間パリティ比較用のテスト専用記録。
    #[cfg(any(test, feature = "test-hooks"))]
    crate::param_capture::record("/v1/completions", &params);

    if req.stream.unwrap_or(false) {
        return completion_stream_response(state, prompt, params, req.stream_options, echo).await;
    }

    let rx = state
        .scheduler
        .submit_completion(prompt.clone(), params)
        .map_err(|_| queue_full(&state))?;
    let wait = crate::response_wait_timeout(state.scheduler.limits());
    let output = match tokio::time::timeout(wait, rx).await {
        Ok(Ok(Ok(out))) => out,
        Ok(Ok(Err(e))) => return Err(OaError::from(crate::error_from_anyhow(e))),
        Ok(Err(e)) => {
            return Err(OaError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("scheduler dropped: {e}"),
            ))
        }
        Err(_) => {
            return Err(OaError::from(ApiError::gateway_timeout(format!(
                "timeout: no response from the engine within {:.1}s; \
                 the request was abandoned (retry later)",
                wait.as_secs_f64()
            ))))
        }
    };
    let mut text = String::new();
    if echo {
        text.push_str(&prompt);
    }
    text.push_str(&output.text);
    let finish = finish_reason(output.stop_reason.as_str());
    Ok(Json(json!({
        "id": new_cmpl_id(),
        "object": "text_completion",
        "created": now_secs(),
        "model": state.model_name,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": Value::Null,
            "finish_reason": finish,
        }],
        "usage": usage_json(output.input_tokens, output.output_tokens),
    }))
    .into_response())
}

/// `/v1/completions` の SSE (`object = text_completion` の chunk + `[DONE]`)。
async fn completion_stream_response(
    state: Arc<AppState>,
    prompt: String,
    params: GenParams,
    stream_options: Option<StreamOptions>,
    echo: bool,
) -> Result<Response, OaError> {
    let include_usage = stream_options.map(|o| o.include_usage).unwrap_or(false);
    let (raw_tx, mut raw_rx) = tokio::sync::mpsc::channel::<RawEvent>(64);
    state
        .scheduler
        .submit_completion_stream(prompt.clone(), params, raw_tx)
        .map_err(|_| queue_full(&state))?;

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, std::convert::Infallible>>(64);
    let id = new_cmpl_id();
    let created = now_secs();
    let model = state.model_name.clone();
    tokio::spawn(async move {
        let send = |v: Value| {
            let tx = tx.clone();
            async move { tx.send(Ok(sse_data(&v))).await.is_ok() }
        };
        // echo: プロンプト自身を最初の chunk として流す (OpenAI と同じ)
        if echo && !prompt.is_empty()
            && !send(completion_chunk(
                &id,
                created,
                &model,
                &prompt,
                Value::Null,
                include_usage,
            ))
            .await
            {
                return;
            }
        let mut reason = "stop";
        let (mut input_tokens, mut output_tokens) = (0usize, 0usize);
        while let Some(ev) = next_event_or_closed(&mut raw_rx, &tx).await {
            match ev {
                RawEvent::Start { input_tokens: n } => input_tokens = n,
                RawEvent::Delta(text) => {
                    if text.is_empty() {
                        continue;
                    }
                    if !send(completion_chunk(
                        &id,
                        created,
                        &model,
                        &text,
                        Value::Null,
                        include_usage,
                    ))
                    .await
                    {
                        return;
                    }
                }
                RawEvent::Done { input_tokens: i, output_tokens: o, stop_reason, .. } => {
                    input_tokens = i;
                    output_tokens = o;
                    reason = finish_reason(&stop_reason);
                }
                // P869: /v1/completions は logprobs を要求しない (常に None)。
                RawEvent::Logprob(_) => {}
                RawEvent::Error(msg) => {
                    // task 3774: リクエスト不正 (プロンプト長超過など) は
                    // 非ストリームの 400 `invalid_request_error` と同じ分類にする。
                    let ty = if msg.contains("invalid_request_error") {
                        "invalid_request_error"
                    } else {
                        "server_error"
                    };
                    let err = json!({
                        "error": {"message": msg, "type": ty, "param": Value::Null, "code": Value::Null}
                    });
                    let _ = tx.send(Ok(sse_data(&err))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
        }
        // 最終 chunk (finish_reason)
        if !send(completion_chunk(
            &id,
            created,
            &model,
            "",
            json!(reason),
            include_usage,
        ))
        .await
        {
            return;
        }
        if include_usage {
            let u = json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [],
                "usage": usage_json(input_tokens, output_tokens),
            });
            if !send(u).await {
                return;
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Ok(Sse::new(ReceiverStream::new(rx))
        .keep_alive(
            KeepAlive::new()
                .interval(std::time::Duration::from_secs(2))
                .event(Event::default().comment("ping")),
        )
        .into_response())
}

// ---------- 単体テスト (task 901 の別名・created 解決) ----------

#[cfg(test)]
mod catalog_tests {
    use super::{created_from, parse_aliases};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parse_aliases_keeps_bare_and_matching_targets() {
        let got = parse_aliases(" swift , fast=denno-test ,,bad=other", "denno-test");
        assert_eq!(got, vec!["swift".to_string(), "fast".to_string()]);
    }

    #[test]
    fn parse_aliases_ignores_empty_items() {
        assert!(parse_aliases("", "denno-test").is_empty());
        assert!(parse_aliases(" , =x , ", "denno-test").is_empty());
    }

    #[test]
    fn created_from_prefers_env_over_dir_mtime() {
        let dir = std::env::temp_dir();
        assert_eq!(created_from(Some(1234), Some(dir.as_path())), Some(1234));
    }

    #[test]
    fn created_from_uses_dir_mtime_without_env() {
        let dir = std::env::temp_dir();
        let got = created_from(None, Some(dir.as_path())).expect("temp_dir の mtime が読めない");
        // temp_dir は 2020 年以降に存在する (mtime が実時刻であることの下限)。
        assert!(got > 1_577_836_800, "mtime = {got}");
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        assert!(got <= now, "mtime が未来: {got} > {now}");
    }

    #[test]
    fn created_from_is_none_without_env_and_dir() {
        assert_eq!(created_from(None, None), None);
        // 存在しないディレクトリも None (呼び出し側が now に落とす)。
        let missing = std::path::Path::new("/nonexistent-denno-model-dir-901");
        assert_eq!(created_from(None, Some(missing)), None);
    }
}

/// task 3119: `split_messages` の system / developer 畳み込みの単体検証。
///
/// 統合テスト (tests/openai_system_messages_3119.rs) は HTTP 経由で同じ性質を
/// 固定するが、テスト用 tokenizer は空白 pre-tokenizer のため改行・空 system が
/// 生む空行を prompt_tokens で観測できない。空 system が system プロンプトへ
/// 空行を混ぜないことは、ここで直接固定する。
#[cfg(test)]
mod system_merge_tests_3119 {
    use super::*;
    use serde_json::json;

    fn split(v: Value) -> (Option<String>, Vec<ChatMessage>) {
        let msgs: Vec<OaMessage> =
            serde_json::from_value(v).unwrap_or_else(|e| panic!("OaMessage へ変換できない: {e}"));
        split_messages(&msgs).unwrap_or_else(|e| panic!("split_messages が失敗: {e:?}"))
    }

    #[test]
    fn multiple_system_and_developer_messages_join_in_order() {
        let (system, chat) = split(json!([
            {"role": "system", "content": "a"},
            {"role": "developer", "content": "b"},
            {"role": "system", "content": "c"},
            {"role": "user", "content": "u"},
        ]));
        assert_eq!(system.as_deref(), Some("a\nb\nc"));
        assert_eq!(chat.len(), 1);
        assert_eq!(chat[0].role, "user");
        assert_eq!(chat[0].content, "u");
    }

    #[test]
    fn empty_system_messages_do_not_add_blank_lines() {
        // 空文字 / null / 空 parts / 非テキスト parts のみ は system へ寄与しない。
        let (system, _) = split(json!([
            {"role": "system", "content": ""},
            {"role": "developer", "content": Value::Null},
            {"role": "system", "content": []},
            {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "system", "content": "keep"},
            {"role": "developer", "content": ""},
            {"role": "user", "content": "u"},
        ]));
        assert_eq!(system.as_deref(), Some("keep"));

        // 空文字だけを挟んでも前後の非空 system は 1 本の改行で連結される。
        let (system, _) = split(json!([
            {"role": "system", "content": "a"},
            {"role": "system", "content": ""},
            {"role": "system", "content": "b"},
            {"role": "user", "content": "u"},
        ]));
        assert_eq!(system.as_deref(), Some("a\nb"));

        // 空 system だけなら system は None (省略時と同じ)。
        let (system, _) = split(json!([
            {"role": "system", "content": ""},
            {"role": "developer", "content": []},
            {"role": "user", "content": "u"},
        ]));
        assert_eq!(system, None);
    }

    #[test]
    fn mid_conversation_system_is_hoisted_but_keeps_its_order() {
        let (system, chat) = split(json!([
            {"role": "user", "content": "u0"},
            {"role": "system", "content": "s1"},
            {"role": "assistant", "content": "a1"},
            {"role": "developer", "content": "s2"},
            {"role": "user", "content": "u2"},
        ]));
        assert_eq!(system.as_deref(), Some("s1\ns2"));
        let roles: Vec<&str> = chat.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "user"]);
        let contents: Vec<&str> = chat.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, ["u0", "a1", "u2"]);
    }

    #[test]
    fn system_content_parts_concatenate_text_like_a_string() {
        let (system, _) = split(json!([
            {"role": "system", "content": [
                {"type": "text", "text": "a "},
                {"type": "image_url", "image_url": {"url": "x"}},
                {"type": "input_text", "text": "b"},
                " c",
                {"type": "text", "text": 7},
            ]},
            {"role": "developer", "content": [{"type": "text", "text": "d"}]},
            {"role": "user", "content": "u"},
        ]));
        assert_eq!(system.as_deref(), Some("a b c\nd"));
    }

    #[test]
    fn empty_user_and_assistant_content_is_preserved_in_the_conversation() {
        let (system, chat) = split(json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": Value::Null},
            {"role": "assistant", "content": []},
        ]));
        assert_eq!(system.as_deref(), Some("s"));
        assert_eq!(chat.len(), 2);
        assert_eq!(
            (chat[0].role.as_str(), chat[0].content.as_str()),
            ("user", "")
        );
        assert_eq!(
            (chat[1].role.as_str(), chat[1].content.as_str()),
            ("assistant", "")
        );
    }
}
