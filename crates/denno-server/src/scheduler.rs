//! P6: 連続バッチングスケジューラ (同時受け付け + prefill/decode インターリーブ)。
//!
//! 設計:
//!
//! - HTTP ハンドラは検証が通ったリクエストを直ちに有界キュー (`sync_channel`)
//!   に入れる (**同時受け付け**)。キューが満杯のとき `QueueFull` を返し、
//!   ハンドラは HTTP 503 (overloaded_error) を返す。
//! - ワーカーは 1 つだけあり、エンジンの Mutex を **1 ステップ単位**で取得して
//!   複数リクエストの生成を進める:
//!   - 各リクエストは [`MAX_ACTIVE_SESSIONS`] 個の KV キャッシュスロットの
//!     いずれかに**完了まで常駐**する (P4 の suspend/restore ローテーション廃止)。
//!   - decode 中の全リクエストは [`Engine::step_chat_batch`] で **1 forward に
//!     まとめて**進める (P6 バッチ並列 decode。線形層で重み読み出しを共有)。
//!   - 新規リクエストの prefill は decode ステップの合間に 1 forward で割り込ませる
//!     (**prefill/decode インターリーブ**。TTFT 改善)。優先度は 実行中 decode > 新規 prefill。
//!   - exactness: `forward_batch` は各セッションの KV/演算列が単独 decode と
//!     ビット一致 (engine 側の契約)。サンプラはセッション毎に独立した RNG を
//!     持つため、バッチの構成は各リクエストの出力に影響しない
//!     (**インターリーブ下でも各リクエストの出力は単独実行と完全一致**)。
//! - 進行中のリクエスト数は [`MAX_ACTIVE_SESSIONS`] (KV キャッシュスロット数) に
//!   制限する。
//! - キューに入ったリクエストは実行開始まで待つが、**待ちには上限がある**
//!   ([`Limits`])。P57: 旧実装は上限が無く、GPU チェーン失敗 → CPU フォールバック
//!   (GPU_BROKEN ラッチ後は毎回) で 1 ステップが数分に伸びた際、後続リクエストが
//!   永久に無応答になった。今は「キュー待ち + スロット待ち」が [`Limits::admit`] を
//!   超えたら 500 (api_error) で返してスロットを解放し、無進捗が [`Limits::stall`]
//!   を超えた Run も同じ経路で打ち切る。SSE イベント送信も [`Limits::send`] で
//!   打ち切る (読み手が止まったクライアントでワーカーがブロックしない)。
//!   生成そのものは 1 GPU なので直列化したままだが、**直列化と無応答は別物**である
//!   (制御プレーン — `/v1/models` 等 — はエンジン Mutex を取らない)。
//!   SSE リクエストは応答ストリームを即座に開始するため、待ち行列中も
//!   keep-alive ping (2秒間隔) が流れ続けて接続が切れない。
//! - s38: クライアント切断の検知。SSE ストリームではクライアントが接続を切ると
//!   hyper が書き込み失敗 (broken pipe / connection reset) を検知して応答ボディを
//!   drop し、events チャネルが閉鎖する。ワーカーはステップ境界ごとに閉鎖を確認し、
//!   該当 Run の生成を打ち切る (KV スロット解放 + ログ 1 行。他 Run への影響無し・
//!   数値経路には触れない)。
//! - s44: 非ストリーム (Job::Chat) も同様に検知する。hyper は応答 future が
//!   pending の間も接続の read 側を監視しており、クライアント切断を検知すると
//!   接続タスクごと handler future をキャンセル (drop) する。handler は
//!   respond (oneshot) の Receiver を保持しているため、キャンセルされると
//!   Sender 側の is_closed() が true になる — これを切断の間接観測に使い、
//!   SSE と同一の打ち切り経路 (sweep) に乗せる。切断が応答書き込みの瞬間まで
//!   検知されなかった場合 (EPIPE) は生成が完走し、hyper がその接続タスクだけを
//!   終了させるため、いずれの経路でもジョブは完走/破棄のどちらかで確実に整理され、
//!   ワーカー・KV・受付ループへの残留影響は無い。
//! - P873: リクエスト単位の壁時計上限 ([`Limits::request`]、既定 0 = 無効)。
//!   0 でないときは受付時刻から `request` を超えた Run をステップ境界で打ち切り、
//!   KV スロットを解放してクライアントへエラーを返す (生成そのものは中断できない —
//!   エンジンロックを握った 1 ステップが返ってきた境界で必ず整理する)。
//!   打ち切り理由は [`RunStats`] に数える (切断 / 期限 / エラー)。
//!
//! - task 1041: 受付公平性の監査 (実装は変えず、不変条件を明文化 + テストで固定)。
//!   受付キューは `mpsc::sync_channel` の FIFO で、worker は空きスロットがある限り
//!   先頭から pull し、pull 順に prefill する — つまり **受付順 = 実行開始順**。
//!   ジョブ種 (`Job::Chat` / `Stream` / `OpenaiStream`) とプロトコル (Anthropic /
//!   OpenAI / Ollama) はキュー上で同格で、経路ごとの優先度は無い。飢餓は
//!   [`Limits::admit`] (受付 → 実行開始の上限) と [`Limits::stall`] (無進捗の上限)
//!   で有界。飽和 (キュー満杯) の応答はハンドラ側のプロトコル別マッピング
//!   (Anthropic 503 `overloaded_error` / OpenAI 429 `rate_limit_exceeded` /
//!   Ollama 503) + `Retry-After` に委ね、スケジューラは [`QueueFull`] だけを返す。
//!   検証は `crates/denno-server/tests/scheduler_fair_1041.rs`。
//!
//!   既知の限界 (挙動は変えていない):
//!   - task 4749 で解消: 待ち行列の各エントリはクライアントの生存プローブ
//!     (`job_client_gone`) を持ち、[`Scheduler::pending`] / 次の `enqueue` が
//!     切断済みエントリの容量を即座に返す (worker の pull を待たない)。`Job`
//!     自体は worker が pull して admit → ステップ境界の abort を通すため、
//!     `SessionAdmit`/`SessionDone` の 1 対 1 は保たれる。
//!   - worker が死んで `try_send` が `Disconnected` を返す場合も [`QueueFull`]
//!     として返す (`submit_*` の戻り値型を広げないため)。ワーカーの死活は
//!     `/ready` (`Lifecycle::worker_alive`) が別途報告する。
//!
//! - task 2401: クライアント切断後始末の横断監査 (実装は変えず、不変条件を
//!   テストで固定)。Anthropic SSE / OpenAI SSE / Ollama NDJSON の応答ストリームを
//!   0 / 1 / 3 chunk 受信時点で drop しても、同時接続下で各 Run は独立に
//!   打ち切られ、`in_flight == 0` / `pending == 0` / `slot_busy_count() == 0` に
//!   戻る。待ち行列の非ストリーム要求の切断も、worker が pull した時点で
//!   `admit_job` の `client_gone` 判定 (または次のステップ境界スイープ) が拾い、
//!   キュー容量と KV スロットを解放する。task 4749 以降は pull を待たず、
//!   `pending()` / `enqueue()` の回収がキュー容量を即座に返す (Job は worker が
//!   admit → abort してテレメトリ対を保つ)。検証は
//!   `crates/denno-server/tests/client_disconnect_audit_2401.rs`。
//!
//! - task 2451: 遅い読み手 (slow consumer) の配信監査 (実装は変えず、不変条件を
//!   テストで固定)。応答イベントのバッファは 3 経路とも有界 (64 本) で、読み手が
//!   完全に止まると worker は容量を超えて積まず [`send_bounded`] /
//!   [`send_raw_bounded`] の期限で諦め、次のステップ境界で [`expired`] が
//!   `aborted_timeout` として打ち切る (KV スロットとキュー許可は解放)。送信期限は
//!   イベント 1 本ごとに評価するので、遅くても前進する読み手は打ち切られない。
//!   検証は `crates/denno-server/tests/sse_backpressure_audit_2451.rs`。
//!
//! - task 3041: 突然の切断 (prefill 途中 / 待ち行列中 / SSE 途中) の回収監査
//!   (実装は変えず、不変条件をテストで固定)。prefill はエンジンロックを握った
//!   1 forward なので、prefill 途中の切断検知はその forward が返るまで遅れる —
//!   返った直後のステップ境界スイープが Run を打ち切り、KV スロットを解放する
//!   (打ち切り後に forward は 1 回も増えない)。待ち行列中 (pull 前) の切断は
//!   pull 時の `admit` の送信失敗で拾い、1 本ずつ `aborted_disconnected` に数える。
//!   `/metrics` の `denno_requests_in_flight` / `denno_requests_queued` は現在値に
//!   一致し、切断後は 0、`completed_total` は切断では増えない。検証は
//!   `crates/denno-server/tests/client_disconnect_reclaim_3041.rs`。
//!
//! - task 3924: 同時実行上限・待ち行列の背圧・許可の非漏洩の監査 (実装は変えず、
//!   不変条件をテストで固定)。飽和 (実行中 [`MAX_ACTIVE_SESSIONS`] + キュー満杯) の
//!   追加要求は、ハンドラのプロトコル別マッピングで Anthropic 503
//!   `overloaded_error` / OpenAI 429 `rate_limit_exceeded` / Ollama 503 の
//!   native 封筒 + `Retry-After: 1` として **待たされずに** 返り、キュー容量も
//!   KV スロットも消費しない。実行中 (ストリーミング / 非ストリーミング) の
//!   future を drop すると、次のステップ境界スイープが Run を打ち切り、
//!   `in_flight` / `pending` / busy スロットはすべて 0 に戻る。32 本の同時
//!   バーストに即時キャンセルを混ぜても許可は漏れず、後続の波は 200 で通る。
//!   検証は `crates/denno-server/tests/concurrency_limits_3924.rs`。
//!
//! - task 4139: 背圧・同時バースト・キャンセル・スロット非漏洩の横断監査 (実装は
//!   変えず、不変条件をテストで固定)。飽和時の追加要求は 3 経路の native 封筒
//!   (503 `overloaded_error` / 429 `rate_limit_exceeded` / 503) + `Retry-After: 1`
//!   で即座に返り、500 にもハングにもならない。待ち行列中 (pull 前) と生成中の
//!   受信側 drop は許可と KV スロットを回収し、後続要求が飢餓しない。正常完了 /
//!   400 / 429・503 拒否 / 途中キャンセルを混ぜた後で `/health` は ok、
//!   `/ready` と `/metrics` の in-flight / queued ゲージは 0 に戻り、`completed`
//!   と `aborted_*` の計数は受付数と厳密に一致する。検証は
//!   `crates/denno-server/tests/scheduler_backpressure_4139.rs`。

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use axum::response::sse::Event;
use denno_engine::{
    prof, ChatMessage, ChatOutput, ChatSession, Engine, GenParams, TokenLogprob, ToolConstraint,
};
use serde_json::json;
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::{new_msg_id, to_event};
use crate::stream_asm::StreamAssembler;

/// ワーカーが同時に進行できるリクエスト数の上限 (= エンジンの KV キャッシュ
/// スロット数と一致させる)。キュー (`max_queue`) とは別の上限。
pub const MAX_ACTIVE_SESSIONS: usize = 4;

/// task 4280: チャンク prefill の 1 step あたりのトークン予算の env 名。
///
/// 未設定の既定は [`DEFAULT_CHUNKED_PREFILL_BUDGET`] (512)。`0` で無効 =
/// 従来どおり prefill を 1 forward で完走する。decode 中のセッションが 1 本も
/// 無いとき (単独リクエスト) は値に関係なく従来経路なので、単独の cold prefill に
/// 追加コストは無い。
pub const CHUNKED_PREFILL_BUDGET_ENV: &str = "DENNO_CHUNKED_PREFILL_BUDGET";

/// task 4280: 既定のトークン予算。`DENNO_PREFILL_BATCH_CHUNK` の既定 (512) と
/// 同じ値にしてある (prefill 側の expert 読み直しの効率がその粒度で最良)。
pub const DEFAULT_CHUNKED_PREFILL_BUDGET: usize = 512;

/// task 4280: 予算の上限 (typo で 1 step が極端に重くならないための防御)。
const CHUNKED_PREFILL_BUDGET_MAX: usize = 65536;

/// task 4280: `DENNO_CHUNKED_PREFILL_BUDGET` の値の解釈 (純関数)。
///
/// - 未設定 / 空 / 数値でない → [`DEFAULT_CHUNKED_PREFILL_BUDGET`]
/// - `0` → 0 (チャンク prefill 無効)
/// - 上限は [`CHUNKED_PREFILL_BUDGET_MAX`]
pub fn chunked_prefill_budget_from(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_CHUNKED_PREFILL_BUDGET)
        .min(CHUNKED_PREFILL_BUDGET_MAX)
}

/// task 4280: 現在の予算 (毎ステップ読む。A/B を同一プロセスで取れるように
/// プロセスキャッシュはしない — getenv 1 回は decode 1 step の 1e-4 程度)。
pub fn chunked_prefill_budget() -> usize {
    chunked_prefill_budget_from(std::env::var(CHUNKED_PREFILL_BUDGET_ENV).ok().as_deref())
}


/// P57: 待ちに上限を入れるための値。**上限が無いと「1 リクエストの失敗」が
/// 「サーバ全体の永久無応答」に化ける** (2026-10-25 本番障害: VRAM 枯渇 →
/// `cuMemAlloc` 失敗 → 残差チェーン失敗 → GPU_BROKEN ラッチ → 以降の prefill は
/// CPU フォールバックで 1 ステップが数分。ワーカーがエンジン Mutex をほぼ連続
/// 保持し、`/v1/models` はロック待ちで 200 すら返せなくなった)。
///
/// 既定値の根拠 (推定を含む):
/// - `admit` 300s: 27B の 65k prefill が 1 本 30〜60s 級なので、4 スロット +
///   キューが埋まっても 300s 以内に必ず順番が回る。超えたら「待たせるより 500」。
/// - `stall` 900s: 正常な 1 ステップ (prefill 1 回 / decode 1 トークン) の
///   最悪値の 10 倍以上。これを超えて進まない Run は異常とみなす。
/// - `send` 30s: SSE の受信バッファ (64 本) が 30s 詰まったクライアントは
///   読み手として死んでいる。旧実装は `blocking_send` で**エンジン Mutex を
///   握ったまま**ここで永久ブロックし得た。
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// 受付 (submit) → prefill 開始 (キュー待ち + スロット待ち) の上限
    pub admit: Duration,
    /// 最後に進んだステップからの無進捗時間の上限
    pub stall: Duration,
    /// SSE イベント 1 本の送信待ちの上限
    pub send: Duration,
    /// P873: リクエストの壁時計 (受付 → 完了) の上限。`Duration::ZERO` = 無効
    /// (既定。従来と完全に同一の挙動)。0 でないときは `admit` / `stall` より
    /// 優先して効く — 待ち行列の中でも生成中でも、受付から `request` を超えた
    /// Run はステップ境界で打ち切る。
    pub request: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            admit: Duration::from_secs(300),
            stall: Duration::from_secs(900),
            send: Duration::from_secs(30),
            request: Duration::ZERO,
        }
    }
}

impl Limits {
    /// P873: キュー待ち (admit) に実効的に効く上限。`request` が有効なら
    /// その方が短いときに採用する (待ち行列の中で request 期限を過ぎたジョブを
    /// 生成開始させない)。
    fn admit_budget(&self) -> Duration {
        if self.request.is_zero() {
            self.admit
        } else {
            self.admit.min(self.request)
        }
    }
}

/// P57: 上限超過をクライアントへ返す 1 行の原因。`ApiError::from_anyhow` は
/// 未知の anyhow を 500 (api_error) にするので、追加の型は要らない。
fn timeout_error(what: &str, limit: Duration) -> anyhow::Error {
    anyhow::anyhow!(
        "timeout: {what} exceeded {:.1}s; the request was abandoned and its KV slot released",
        limit.as_secs_f64()
    )
}

/// スケジューラに積むジョブ。検証済みのパラメータのみが入る。
/// `tools` は chat template の `tools` 変数へ渡す値 (None = tools 無し)。
/// `enable_thinking` (s47) は chat template の `enable_thinking` 変数として渡すか
/// 否か (None = 変数無し = 従来経路と同一。thinking=off のとき Some(false))。
pub enum Job {
    /// 非ストリーミング生成 (結果を oneshot で返す)
    Chat {
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        /// 第21: tool_choice any/Named の拘束デコード (None = 無マスク)
        constraint: Option<ToolConstraint>,
        /// s47: thinking 制御 (off のとき Some(false)・brief/full は None)
        enable_thinking: Option<bool>,
        /// P837: raw prompt (Some なら chat template を通さず、このテキストを
        /// そのままトークン化する = `/v1/completions` 経路)。Some のとき
        /// system / messages / tools / constraint / enable_thinking は未使用。
        raw_prompt: Option<String>,
        respond: oneshot::Sender<Result<ChatOutput>>,
        /// P869: logprobs を記録するときだけ Some(top_n) (None = 既定・追加コストなし)
        logprobs: Option<usize>,
    },
    /// SSE ストリーミング生成 (イベントを events チャネルに流す)
    Stream {
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        /// 第21: tool_choice any/Named の拘束デコード (None = 無マスク)
        constraint: Option<ToolConstraint>,
        /// s47: thinking 制御 (off のとき Some(false)・brief/full は None)
        enable_thinking: Option<bool>,
        events: tokio_mpsc::Sender<Result<Event, Infallible>>,
    },
    /// P793: OpenAI 互換ストリーミング生成。Anthropic SSE ではなく
    /// `RawEvent` (生の text delta と使用量) を流し、HTTP 側 (openai.rs) が
    /// `chat.completion.chunk` へ組み直す。エンジン・セッション・KV 経路は
    /// `Stream` と完全に同一 (アセンブラだけ持たない)。
    OpenaiStream {
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        constraint: Option<ToolConstraint>,
        enable_thinking: Option<bool>,
        /// P837: raw prompt (`/v1/completions` の stream。意味は `Job::Chat` と同じ)
        raw_prompt: Option<String>,
        events: tokio_mpsc::Sender<RawEvent>,
        /// P869: logprobs を記録するときだけ Some(top_n) (None = 既定・追加コストなし)
        logprobs: Option<usize>,
    },
}

/// P793: OpenAI 互換ストリーム用の生イベント。
///
/// `/v1/messages` の SSE イベントとは別系統で、`Run` に `raw` チャネルが
/// 入っているジョブだけがこの型を受信する (それ以外の経路は従来と同一)。
#[derive(Debug, Clone, PartialEq)]
pub enum RawEvent {
    /// prefill 完了 (KV 取得) 時点の入力トークン数
    Start { input_tokens: usize },
    /// detok 済みの text delta (1 トークン分の piece)
    Delta(String),
    /// P869: 生成 1 トークン分の logprobs (`logprobs=true` のときだけ流れる)。
    /// `Delta` とは独立の chunk で、HTTP 側は `choices[0].logprobs.content` に載せる。
    Logprob(TokenLogprob),
    /// 生成終了。stop_reason は engine の表記 (`end_turn` / `max_tokens` / `stop_sequence`)
    Done {
        input_tokens: usize,
        output_tokens: usize,
        stop_reason: String,
        stop_sequence: Option<String>,
    },
    /// 生成失敗 (HTTP 側は OpenAI 形式の error イベントへ変換する)
    Error(String),
}

/// キュー満杯 (同時受け付け上限超過)。ハンドラは 503 を返す。
#[derive(Debug)]
pub struct QueueFull;

/// P873: キュー満杯時にクライアントへ返す `Retry-After` の秒数。
///
/// 根拠 (推定): 1 スロットあたりの生成は最短でも数百 ms なので、1 秒後に
/// 再試行すれば「同じ瞬間に集中した分」は確実にはけた状態になる。値を伸ばすと
/// クライアント側の体感 (と総スループット) を落とすため、短い固定値にする。
pub const QUEUE_RETRY_AFTER_SECS: u64 = 1;

impl QueueFull {
    /// クライアントへ返す `Retry-After` (秒)。
    pub fn retry_after_secs(&self) -> u64 {
        QUEUE_RETRY_AFTER_SECS
    }
}

/// P873: 打ち切り / 完了の計数。atomic 1 回の読み書きだけで、生成経路の
/// 数値・順序には触れない。運用 (`/ready`) が読む。
#[derive(Debug, Default)]
pub struct RunStats {
    completed: AtomicUsize,
    aborted_timeout: AtomicUsize,
    aborted_disconnected: AtomicUsize,
    aborted_error: AtomicUsize,
}

/// `RunStats` のコピー (読み出し用)。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunStatsSnapshot {
    /// 正常完了したリクエスト数
    pub completed: usize,
    /// 期限超過 (admit / stall / request) で打ち切った数
    pub aborted_timeout: usize,
    /// クライアント切断で打ち切った数
    pub aborted_disconnected: usize,
    /// 生成エラーで終わった数
    pub aborted_error: usize,
}

impl RunStats {
    fn snapshot(&self) -> RunStatsSnapshot {
        RunStatsSnapshot {
            completed: self.completed.load(Ordering::Relaxed),
            aborted_timeout: self.aborted_timeout.load(Ordering::Relaxed),
            aborted_disconnected: self.aborted_disconnected.load(Ordering::Relaxed),
            aborted_error: self.aborted_error.load(Ordering::Relaxed),
        }
    }
}

/// ワーカー内での 1 リクエスト分の実行状態。
struct Run {
    /// begin_chat が成功していれば Some。失敗した場合は error に理由が入る。
    sess: Option<ChatSession>,
    error: Option<anyhow::Error>,
    respond: Option<oneshot::Sender<Result<ChatOutput>>>,
    events: Option<tokio_mpsc::Sender<Result<Event, Infallible>>>,
    /// P793: OpenAI 互換ストリームの生イベント送信先 (OpenaiStream のみ Some)。
    /// Anthropic 経路 (`events`) とは排他で、両方 Some にはならない。
    raw: Option<tokio_mpsc::Sender<RawEvent>>,
    /// SSE プリアンブル (message_start 等) を送信済みか
    started: bool,
    /// 第27: streaming tool_use の SSE アセンブラ (Stream ジョブのみ Some)。
    /// decode ステップの間のみ取り出して delta コールバックへ渡す
    /// (ステップ完了後に Run へ戻す。finish_run が残りイベントを出す)
    asm: Option<StreamAssembler>,
    /// s151 (Task B12): リクエストの壁時計の入口票 (計測 OFF は None)。
    /// admit で `prof::request_begin` を打ち、完了 / 切断 / エラーのどれでも
    /// `prof::request_end` を 1 回だけ呼ぶ。生成の終わりはここ (Run の終端) で、
    /// HTTP ハンドラの戻りではない (SSE は即座に戻るため)。
    req_mark: Option<prof::RequestMarker>,
    /// P57: 最後にステップが成功した時刻 (無進捗スイープの入力)。
    /// 起点は受付時刻 (= prefill 待ちも無進捗として数える)。
    last_progress: Instant,
    /// P877: 受付時刻 (TTFT の起点)。`last_progress` と同じ値だが、無進捗の
    /// 判定で書き換わらないよう別に持つ。
    accepted: Instant,
    /// P877: 最初のトークンが用意できた時刻 (= prefill 完了時点)。
    /// TTFT / TPOT の計測にだけ使う (数値経路には触れない)。
    first_token_at: Option<Instant>,
    /// P873: リクエストの壁時計の期限 (`Limits::request` が 0 のときは None)。
    /// 受付時刻 + request。超えたらステップ境界で打ち切る。
    deadline: Option<Instant>,
    /// P57: SSE イベント送信が詰まった (読み手が止まっている) ことを
    /// delta コールバックから Run へ伝えるフラグ。ステップ境界で読む。
    send_dead: Arc<AtomicBool>,
}

impl Run {
    /// s38/s44: クライアント切断検知。切断済みクライアントへの応答チャネルが
    /// 閉鎖すると true になる。
    ///
    /// - SSE (Stream): hyper はクライアント切断 (broken pipe / connection reset) を
    ///   書き込み時に検知し応答ボディを drop する → ReceiverStream の Receiver が
    ///   全て消えて `events.is_closed()` が true になる。
    /// - 非ストリーム (Chat): hyper は応答 future pending 中のクライアント切断
    ///   (read 側の EOF / RST) を検知すると接続タスクごと handler future を
    ///   キャンセルする → handler が保持していた respond の Receiver が drop され
    ///   `respond.is_closed()` が true になる (s38 当時は検知経路が無かったが、
    ///   この観測で SSE と同一の sweep に乗せられる)。
    fn client_gone(&self) -> bool {
        if let Some(events) = &self.events {
            return events.is_closed();
        }
        // P793: OpenAI ストリームも同じ規約 (応答ボディの drop で受信側が消える)
        if let Some(raw) = &self.raw {
            return raw.is_closed();
        }
        if let Some(respond) = &self.respond {
            return respond.is_closed();
        }
        false
    }
}

/// task 4749: 待ち行列に積まれた 1 ジョブ。
///
/// `inner` は worker が pull した時点で `take()` される。`released` は
/// キュー容量 (`queued`) を既に返却したことを示すフラグで、reaper と worker の
/// 二重減算を防ぐ。reaper は容量だけを即座に返し、`Job` は worker が pull する
/// まで残す — これにより「切断済みの待ちがキュー容量を占有し続ける」バグを
/// 直しつつ、`Admit`/`Done` のテレメトリ対 (worker の admit → ステップ境界
/// スイープの abort) を保つ (task 1761 の不変条件)。
struct QueuedJob {
    inner: Mutex<Option<Job>>,
    /// 受付時刻 (admit 期限 / 無進捗の起点)。
    submitted: Instant,
    /// キュー容量 (`queued`) を既に返却したか。
    released: AtomicBool,
}

/// 待ち行列中のジョブのクライアントが既に消えているか (s38/s44 と同じ観測)。
/// 応答チャネルの Receiver が drop されると Sender 側の `is_closed()` が true。
fn job_client_gone(job: &Job) -> bool {
    match job {
        Job::Chat { respond, .. } => respond.is_closed(),
        Job::Stream { events, .. } => events.is_closed(),
        Job::OpenaiStream { events, .. } => events.is_closed(),
    }
}

/// ミューテックスのポイズンを回復して中身を使う (ログ経路と同じ方針)。
fn lock_unpoison<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// 待ち行列エントリからジョブを取り出す (worker が pull した時点で 1 回だけ)。
fn pull_queued_job(entry: &QueuedJob) -> Option<(Instant, Job)> {
    let job = lock_unpoison(&entry.inner).take()?;
    Some((entry.submitted, job))
}

/// リクエストスケジューラ。有界キュー + 単一ワーカースレッド。
pub struct Scheduler {
    tx: mpsc::Sender<Arc<QueuedJob>>,
    /// task 4749: 待ち行列の索引 (切断回収用)。worker が pull したエントリや
    /// reaper が容量を返したエントリはここから外す。
    queued_jobs: Mutex<Vec<Arc<QueuedJob>>>,
    /// 現在進行中 (pull 済み未完了) のジョブ数。観測/テスト用
    in_flight: Arc<AtomicUsize>,
    /// P817: 受付済みでワーカーがまだ pull していないジョブ数。
    /// graceful drain は「キュー + 進行中」が 0 になるのを待つ。
    /// task 4749: これは「未 pull」の数で、切断済みでも worker が pull するまで
    /// 含む (idle 判定が worker の処理を取りこぼさないため)。
    queued: Arc<AtomicUsize>,
    /// task 4749: 待ち行列の **容量** を占めている生きた (未回収) ジョブ数。
    /// 切断済みエントリは reaper がここから即座に外す。`queued` とは別にして
    /// 「容量は pull を待たずに返す」と「idle は worker の処理を待つ」を両立する。
    reserved: Arc<AtomicUsize>,
    /// P817: 運用の状態 (`/ready` / drain)。
    lifecycle: Arc<crate::lifecycle::Lifecycle>,
    /// P873: 完了 / 打ち切りの計数 (`/ready` が読む)。
    stats: Arc<RunStats>,
    max_queue: usize,
    /// 実効の待ち行列容量 (`max_queue.max(1)` — task 2081 の床)。
    queue_cap: usize,
    limits: Limits,
}

/// P817: ワーカースレッドの終了を `Lifecycle` へ伝える RAII ガード。
/// ワーカーは複数の `return` 経路を持つので、Drop で 1 回だけ書く。
struct WorkerExitGuard(Arc<crate::lifecycle::Lifecycle>);

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        self.0.mark_worker_dead();
    }
}

impl Scheduler {
    /// ワーカースレッドを起動する。
    /// `max_queue` は「実行中 (進行中) の他に待ち行列に入れられる数」。
    pub fn spawn(engine: Arc<Mutex<Engine>>, max_queue: usize) -> Self {
        Self::spawn_with_limits(engine, max_queue, Limits::default())
    }

    /// P57: 待ちの上限を指定して起動する (テスト・運用チューニング用)。
    pub fn spawn_with_limits(engine: Arc<Mutex<Engine>>, max_queue: usize, limits: Limits) -> Self {
        Self::spawn_inner(engine, max_queue, limits, true)
    }

    /// P817: モデル未ロードの状態で起動する (テストで `/ready` の 503 を踏むため)。
    /// 通常の起動経路 (`run`) はモデルを読み終えてからワーカーを起動するので
    /// [`Scheduler::spawn`] を使う。
    pub fn spawn_not_ready(engine: Arc<Mutex<Engine>>, max_queue: usize) -> Self {
        Self::spawn_inner(engine, max_queue, Limits::default(), false)
    }

    fn spawn_inner(
        engine: Arc<Mutex<Engine>>,
        max_queue: usize,
        limits: Limits,
        ready: bool,
    ) -> Self {
        // task 4749: 容量は `queued` カウンタで厳密に管理し、チャネル自体は
        // 無界にする。切断済みエントリは reaper が容量を即座に返し (Job は
        // worker が pull して admit/abort しテレメトリ対を保つ)、チャネルに
        // 残るのは小さな `Arc<QueuedJob>` だけ。`max_queue.max(1)` は従来の床。
        let queue_cap = max_queue.max(1);
        let (tx, rx) = mpsc::channel();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(AtomicUsize::new(0));
        let reserved = Arc::new(AtomicUsize::new(0));
        let lifecycle = crate::lifecycle::Lifecycle::new(ready);
        let stats = Arc::new(RunStats::default());
        let worker_in_flight = in_flight.clone();
        let worker_queued = queued.clone();
        let worker_reserved = reserved.clone();
        let worker_lifecycle = lifecycle.clone();
        let worker_stats = stats.clone();
        std::thread::Builder::new()
            .name("denno-scheduler".into())
            .spawn(move || {
                worker(
                    engine,
                    rx,
                    worker_in_flight,
                    worker_queued,
                    worker_reserved,
                    worker_lifecycle,
                    worker_stats,
                    limits,
                )
            })
            .expect("scheduler スレッドの起動に失敗");
        Self {
            tx,
            queued_jobs: Mutex::new(Vec::new()),
            in_flight,
            queued,
            reserved,
            lifecycle,
            stats,
            max_queue,
            queue_cap,
            limits,
        }
    }

    pub fn max_queue(&self) -> usize {
        self.max_queue
    }

    /// P817: `/ready` と停止経路が読む状態。
    pub fn lifecycle(&self) -> &Arc<crate::lifecycle::Lifecycle> {
        &self.lifecycle
    }

    /// P817: 受付済みでまだ実行が始まっていないジョブ数 (未 pull)。
    ///
    /// task 4749: 読む前に切断済みクライアントの **容量** を回収する。ただし
    /// 返す値は「worker がまだ pull していない本数」で、切断済みでも pull まで
    /// 含む — idle 判定 (`pending() == 0 && in_flight() == 0`) が worker の
    /// 後始末 (admit → abort) を取りこぼさないため。
    pub fn pending(&self) -> usize {
        self.reap_disconnected_queued();
        self.queued.load(Ordering::SeqCst)
    }

    /// task 4749: 待ち行列の容量を占めている生きたジョブ数 (切断済みは即座に
    /// 除外)。drain の idle 判定はこちらを使う — 切断済みの待ちで drain が
    /// 止まらないようにする (worker の pull を待たない)。
    pub fn drain_pending(&self) -> usize {
        self.reap_disconnected_queued();
        self.reserved.load(Ordering::SeqCst)
    }

    /// task 4749: drain が完了してよいか。容量 (生きた待ち) と進行中が 0。
    pub fn drain_idle(&self) -> bool {
        self.drain_pending() == 0 && self.in_flight.load(Ordering::SeqCst) == 0
    }

    /// P57: 実際に使われている上限 (観測/テスト用)。
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// 現在進行中のジョブ数 (pull 済み未完了。キュー待ちは含まない)
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    /// P873: 完了 / 打ち切り (切断・期限・エラー) の計数。読み取りのみ。
    pub fn stats(&self) -> RunStatsSnapshot {
        self.stats.snapshot()
    }

    /// s146 (B8-3): テスト用に「同時実行上限」の値を公開する (分類メッセージと
    /// アサートの出所を 1 箇所にするため。値は不変)。
    pub fn max_active_sessions() -> usize {
        MAX_ACTIVE_SESSIONS
    }

    /// 非ストリーミング生成をキューに入れる。満杯なら `QueueFull`。
    pub fn submit_chat(
        &self,
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        constraint: Option<ToolConstraint>,
        enable_thinking: Option<bool>,
    ) -> Result<oneshot::Receiver<Result<ChatOutput>>, QueueFull> {
        self.submit_chat_ext(
            system,
            messages,
            params,
            tools,
            constraint,
            enable_thinking,
            None,
        )
    }

    /// P869: [`Scheduler::submit_chat`] の logprobs 指定版。
    /// `logprobs = Some(top_n)` のときだけ生成トークンの log 確率を
    /// [`ChatOutput::logprobs`] に載せる (None = 従来と完全同一)。
    #[allow(clippy::too_many_arguments)]
    pub fn submit_chat_ext(
        &self,
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        constraint: Option<ToolConstraint>,
        enable_thinking: Option<bool>,
        logprobs: Option<usize>,
    ) -> Result<oneshot::Receiver<Result<ChatOutput>>, QueueFull> {
        let (respond, rx) = oneshot::channel();
        self.enqueue(Job::Chat {
            system,
            messages,
            params,
            tools,
            constraint,
            enable_thinking,
            raw_prompt: None,
            respond,
            logprobs,
        })?;
        Ok(rx)
    }

    /// P837: raw prompt の非ストリーミング生成 (`POST /v1/completions`)。
    /// chat template を通さない以外は [`Scheduler::submit_chat`] と同一経路。
    pub fn submit_completion(
        &self,
        prompt: String,
        params: GenParams,
    ) -> Result<oneshot::Receiver<Result<ChatOutput>>, QueueFull> {
        let (respond, rx) = oneshot::channel();
        self.enqueue(Job::Chat {
            system: None,
            messages: Vec::new(),
            params,
            tools: None,
            constraint: None,
            enable_thinking: None,
            raw_prompt: Some(prompt),
            respond,
            logprobs: None,
        })?;
        Ok(rx)
    }

    /// P817: キューへ積む唯一の経路。`queued` の増減をここに閉じ込める
    /// (drain の待ち判定が取りこぼさないため)。
    ///
    /// task 4749: 受付前に切断済みエントリの容量を回収し、`queued` の CAS 予約で
    /// 容量を判定する (チャネルの容量ではなくカウンタが契約)。予約に失敗した
    /// 要求は `queued` を増やさずに [`QueueFull`] を返すので、拒否が会計や
    /// KV スロットを汚さない。
    fn enqueue(&self, job: Job) -> Result<(), QueueFull> {
        self.reap_disconnected_queued();
        if !self.reserve_queue_slot() {
            return Err(QueueFull);
        }
        let entry = Arc::new(QueuedJob {
            inner: Mutex::new(Some(job)),
            submitted: Instant::now(),
            released: AtomicBool::new(false),
        });
        // `queued` は「未 pull」の数 (reaper は触らない)。容量は `reserved`。
        self.queued.fetch_add(1, Ordering::SeqCst);
        lock_unpoison(&self.queued_jobs).push(entry.clone());
        if self.tx.send(entry.clone()).is_err() {
            // worker が死んでいる (`Disconnected`)。旧実装と同じく QueueFull。
            // 回収と競合した場合に二重減算しないよう `released` で判定する。
            self.queued.fetch_sub(1, Ordering::SeqCst);
            let needs_res = !entry.released.swap(true, Ordering::SeqCst);
            let mut reg = lock_unpoison(&self.queued_jobs);
            reg.retain(|e| !Arc::ptr_eq(e, &entry));
            drop(reg);
            if needs_res {
                self.reserved.fetch_sub(1, Ordering::SeqCst);
            }
            return Err(QueueFull);
        }
        Ok(())
    }

    /// task 4749: `reserved` (容量) の予約 (CAS ループ)。実効容量は `max_queue.max(1)`。
    fn reserve_queue_slot(&self) -> bool {
        let mut cur = self.reserved.load(Ordering::SeqCst);
        loop {
            if cur >= self.queue_cap {
                return false;
            }
            match self.reserved.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(now) => cur = now,
            }
        }
    }

    /// task 4749: 待ち行列中にクライアントが消えたエントリの **容量だけ** を返す。
    ///
    /// worker が pull するまで待たずに `reserved` を減算するので、切断済みの
    /// 待ちが後続要求の 503 や drain の待ちを生まない。`Job` は取り出さず
    /// チャネルに残す — worker が pull して通常どおり admit → ステップ境界の
    /// abort を通るため、`SessionAdmit`/`SessionDone` が 1 対 1 のまま保たれる
    /// (取り出すと admit されず Done も出ず、task 1761 の会計が崩れる)。
    /// `queued` (未 pull 数) は減らさないので、idle 判定は worker の後始末を
    /// 待てる。二重減算はエントリの `released` フラグで防ぐ (worker 側が読む)。
    fn reap_disconnected_queued(&self) {
        let entries: Vec<Arc<QueuedJob>> = {
            let reg = lock_unpoison(&self.queued_jobs);
            if reg.is_empty() {
                return;
            }
            reg.clone()
        };
        let mut stale: Vec<Arc<QueuedJob>> = Vec::new();
        let mut freed = 0usize;
        for entry in entries {
            let slot = lock_unpoison(&entry.inner);
            match slot.as_ref() {
                // worker が pull 済み — 索引から外すだけ (容量は worker が返した)。
                None => {
                    drop(slot);
                    stale.push(entry);
                }
                Some(job) if job_client_gone(job) => {
                    drop(slot);
                    // 容量を 1 度だけ返す。`Job` は worker の admit/abort 用に残す。
                    if !entry.released.swap(true, Ordering::SeqCst) {
                        freed += 1;
                    }
                    stale.push(entry);
                }
                Some(_) => {}
            }
        }
        if stale.is_empty() {
            return;
        }
        if freed > 0 {
            self.reserved.fetch_sub(freed, Ordering::SeqCst);
        }
        let mut reg = lock_unpoison(&self.queued_jobs);
        reg.retain(|e| !stale.iter().any(|s| Arc::ptr_eq(s, e)));
    }

    /// SSE ストリーミング生成をキューに入れる。満杯なら `QueueFull`。
    #[allow(clippy::too_many_arguments)] // 公開 API: 引数の並びを変えない
    pub fn submit_stream(
        &self,
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        constraint: Option<ToolConstraint>,
        enable_thinking: Option<bool>,
        events: tokio_mpsc::Sender<Result<Event, Infallible>>,
    ) -> Result<(), QueueFull> {
        self.enqueue(Job::Stream { system, messages, params, tools, constraint, enable_thinking, events })
    }

    /// P793: OpenAI 互換ストリーミング生成をキューに入れる。
    /// セッション・KV・上限の扱いは [`Scheduler::submit_stream`] と同一で、
    /// 流すイベントだけが `RawEvent` (生 delta) になる。
    #[allow(clippy::too_many_arguments)] // 公開 API: 引数の並びを変えない
    pub fn submit_openai_stream(
        &self,
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        constraint: Option<ToolConstraint>,
        enable_thinking: Option<bool>,
        events: tokio_mpsc::Sender<RawEvent>,
    ) -> Result<(), QueueFull> {
        self.submit_openai_stream_ext(
            system,
            messages,
            params,
            tools,
            constraint,
            enable_thinking,
            events,
            None,
        )
    }

    /// P869: [`Scheduler::submit_openai_stream`] の logprobs 指定版。
    /// `logprobs = Some(top_n)` のときだけ `RawEvent::Logprob` を流す。
    #[allow(clippy::too_many_arguments)]
    pub fn submit_openai_stream_ext(
        &self,
        system: Option<String>,
        messages: Vec<ChatMessage>,
        params: GenParams,
        tools: Option<serde_json::Value>,
        constraint: Option<ToolConstraint>,
        enable_thinking: Option<bool>,
        events: tokio_mpsc::Sender<RawEvent>,
        logprobs: Option<usize>,
    ) -> Result<(), QueueFull> {
        self.enqueue(Job::OpenaiStream {
            system,
            messages,
            params,
            tools,
            constraint,
            enable_thinking,
            raw_prompt: None,
            events,
            logprobs,
        })
    }

    /// P837: raw prompt の OpenAI 互換ストリーミング (`POST /v1/completions`, stream)。
    /// 流すのは `RawEvent` なので、HTTP 側 (openai.rs) が `text_completion`
    /// chunk へ組み直す。
    pub fn submit_completion_stream(
        &self,
        prompt: String,
        params: GenParams,
        events: tokio_mpsc::Sender<RawEvent>,
    ) -> Result<(), QueueFull> {
        self.enqueue(Job::OpenaiStream {
            system: None,
            messages: Vec::new(),
            params,
            tools: None,
            constraint: None,
            enable_thinking: None,
            raw_prompt: Some(prompt),
            events,
            logprobs: None,
        })
    }
}

/// ステップ完了後に asms を Run へ move し戻すため、借用と move の区間を重ねない。
type StepCallback<'a> = Box<dyn FnMut(&str) + 'a>;

/// ワーカーメインループ。エンジン Mutex を 1 ステップ単位で取得し、
/// 複数リクエストを並行して進める (decode は 1 forward にバッチ)。
///
/// P57: エンジン Mutex を握るのは **このスレッドだけ** (HTTP ハンドラは取らない —
/// `AppState` の不変情報は起動時にキャッシュする)。それでも 1 ステップが異常に
/// 長くなることはあり得る (GPU チェーン失敗 → CPU フォールバック) ので、
/// 握る区間そのものは短くできない代わりに **待ち側に上限**を置く ([`Limits`])。
/// ステップ境界で期限切れの Run を打ち切り、スロットとロックを解放する。
fn worker(
    engine: Arc<Mutex<Engine>>,
    rx: mpsc::Receiver<Arc<QueuedJob>>,
    in_flight: Arc<AtomicUsize>,
    queued: Arc<AtomicUsize>,
    reserved: Arc<AtomicUsize>,
    lifecycle: Arc<crate::lifecycle::Lifecycle>,
    stats: Arc<RunStats>,
    limits: Limits,
) {
    // P817: このスレッドが終わったら `Lifecycle` に生存=false を書く
    // (複数の return 経路があるので RAII)。
    let _exit = WorkerExitGuard(lifecycle);
    // 常駐中 (KV スロット占有中) のセッション群
    let mut active: Vec<Run> = Vec::new();

    loop {
        // --- 新規ジョブの pull (空きスロットがある限り同時受け付け) ---
        // s37: active が空のときは try_recv ポーリングではなく recv でブロックする。
        // 旧実装はワーカーループ全体がブロック無しで回る設計で (P17k コメントの
        // 「秒間数十万回」参照)、ジョブが無い間も try_recv + engine Mutex + 空
        // step_chat_batch を全速で回し続け、アイドル中のワーカースレッドが
        // 100% CPU を恒久消費していた (実機 8095 の「denno プロセスの 1 スレッド
        // が 100% CPU で永久スピン」観測のスピン源)。recv はジョブ到着で即座に
        // 起床するため応答性は不変・全 Sender drop で終了する (旧終了条件
        // Disconnected && active.is_empty() と同一)。
        if active.is_empty() {
            match rx.recv() {
                Ok(entry) => {
                    let Some((submitted, job)) = pull_queued_job(&entry) else {
                        // 既に取り出し済み (防御)。次のジョブへ。
                        continue;
                    };
                    // task 4749: `queued` (未 pull) は必ず減らす。容量 (`reserved`)
                    // は reaper が返済済みなら二重減算しない。`Job` は取り出さずに
                    // 残しているので、切断済みでも通常の admit → ステップ境界
                    // スイープで Admit/Done を 1 対 1 にする。
                    let needs_res = !entry.released.swap(true, Ordering::SeqCst);
                    // P817: 加算 (in_flight) を減算 (queued) より先に行い、
                    // drain の待ち判定に 0/0 の窓を作らない。
                    in_flight.fetch_add(1, Ordering::SeqCst);
                    queued.fetch_sub(1, Ordering::SeqCst);
                    if needs_res {
                        reserved.fetch_sub(1, Ordering::SeqCst);
                    }
                    admit_job(&engine, job, submitted, &in_flight, &mut active, &stats, limits)
                }
                Err(_) => return,
            }
        }
        while active.len() < MAX_ACTIVE_SESSIONS {
            match rx.try_recv() {
                Ok(entry) => {
                    let Some((submitted, job)) = pull_queued_job(&entry) else {
                        continue;
                    };
                    // task 4749: `queued` (未 pull) は必ず減らす。容量 (`reserved`)
                    // は reaper が返済済みなら二重減算しない。
                    let needs_res = !entry.released.swap(true, Ordering::SeqCst);
                    in_flight.fetch_add(1, Ordering::SeqCst);
                    queued.fetch_sub(1, Ordering::SeqCst);
                    if needs_res {
                        reserved.fetch_sub(1, Ordering::SeqCst);
                    }
                    admit_job(&engine, job, submitted, &in_flight, &mut active, &stats, limits)
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if active.is_empty() {
                        return;
                    }
                    break;
                }
            }
        }

        // --- s38: 切断スイープ + P57: 上限超過スイープ (各ステップ境界で評価) ---
        // 前ステップ以降にクライアントが切断した Run (SSE 応答ボディの drop →
        // events チャネル閉鎖) を打ち切る。待ち行列 pull 直後〜prefill 前の切断も
        // ここで拾うため、切断済みクライアントの分の無駄な prefill を実行しない。
        // P57: 併せて「進まない Run」(無進捗が上限超過 / SSE 送信が詰まった) も
        // ここで打ち切る — ワーカーが 1 本の Run に引きずられて永久に回り続ける
        // ことを防ぐ (スロットとエンジンロックはこの境界で必ず解放される)。
        let mut i = active.len();
        while i > 0 {
            i -= 1;
            if active[i].client_gone() {
                in_flight.fetch_sub(1, Ordering::SeqCst);
                stats.aborted_disconnected.fetch_add(1, Ordering::Relaxed);
                let run = active.remove(i);
                abort_disconnected(&engine, run);
            } else if let Some(why) = expired(&active[i], limits) {
                in_flight.fetch_sub(1, Ordering::SeqCst);
                stats.aborted_timeout.fetch_add(1, Ordering::Relaxed);
                let mut run = active.remove(i);
                release_run(&engine, &mut run);
                send_error(&mut run, why, limits.send);
            }
        }
        if active.is_empty() {
            continue;
        }

        // --- prefill (優先): 未 prefill のセッションを 1 つ進める ---
        // (prefill はプロンプト全体の 1 forward — バッチ化せず個別実行。
        //  decode の合間に割り込ませることで新規リクエストの TTFT を抑える)
        //
        // task 4280: decode 中のセッションが居るときだけ、prefill を予算付きで
        // 分割する (チャンク prefill)。1 step = 「decode 1 トークン x 本数」+
        // 「残り予算ぶんの prefill」にして、prefill 完走まで decode が待たされる
        // 時間 (= ITL p99) を予算で上限付ける。decode が 1 本も居ない
        // (単独リクエスト) か予算 0 なら従来の 1 forward 経路 (追加コスト 0)。
        let pending = active.iter().position(|r| {
            !r.sess
                .as_ref()
                .expect("active の run は admit 済みなので sess は必ず Some")
                .prefill_done()
        });
        let decoding = active
            .iter()
            .filter(|r| {
                r.sess
                    .as_ref()
                    .expect("active の run は admit 済みなので sess は必ず Some")
                    .prefill_done()
            })
            .count();
        let budget = chunked_prefill_budget();
        let chunked = pending.is_some() && decoding > 0 && budget > 0;
        if let Some(i) = pending {
            if !chunked {
                if let Err(e) = step_prefill(&engine, &mut active[i], 0) {
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    stats.aborted_error.fetch_add(1, Ordering::Relaxed);
                    let mut run = active.remove(i);
                    release_run(&engine, &mut run);
                    send_error(&mut run, e, limits.send);
                }
                continue;
            }
        }

        // --- decode: 全セッションを 1 ステップまとめて進める ---
        // (SSE 送信者は先に clone しておき、セッションの可変借用と分離する。
        //  アセンブラも Run から取り出して delta コールバックへ渡す —
        //  コールバックは Box<dyn FnMut> なので &mut StreamAssembler を直接捕まえる
        //  ためには engine 側の Box<dyn FnMut + '_> 寿命拡張が必要。第27)
        let mut asms: Vec<Option<StreamAssembler>> =
            active.iter_mut().map(|r| r.asm.take()).collect();
        // task 4280: チャンク prefill の途中 (prefill_done == false) のセッションは
        // decode バッチに入れない。入れると prefill 途中の logits でサンプルし、
        // ゴミのトークンを 1 本 forward して KV を汚す (チャンク prefill 以前は
        // prefill が 1 step で必ず終わっていたので起き得なかった)。
        let decode_sel: Vec<bool> = active
            .iter()
            .map(|r| {
                r.sess
                    .as_ref()
                    .expect("active の run は admit 済みなので sess は必ず Some")
                    .prefill_done()
            })
            .collect();
        let n_decode = decode_sel.iter().filter(|b| **b).count();
        // コールバック (asms への &mut 借用を保持する) はこの block 内で drop させる
        // — ステップ完了後に asms を Run へ move し戻す必要があるため、借用と
        // move の区間を重ねない (E0505 対策)
        let send_timeout = limits.send;
        let step = if n_decode == 0 {
            Ok(Vec::new())
        } else {
            let mut boxed_cbs: Vec<StepCallback<'_>> = asms
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| decode_sel[*i])
                .map(|(i, asm)| -> Box<dyn FnMut(&str) + '_> {
                    let run = &active[i];
                    let events = run.events.clone();
                    // P57: 読み手が止まったクライアントで**エンジンロックを握ったまま**
                    // `blocking_send` が永久ブロックしないよう、有界送信にして
                    // 詰まったらフラグを立てる (打ち切りはステップ境界で行う)。
                    let dead = run.send_dead.clone();
                    // P793: OpenAI ストリームは生 delta をそのまま流す (アセンブラ無し)
                    let raw = run.raw.clone();
                    let cb: Box<dyn FnMut(&str) + '_> = match asm {
                        Some(asm) => Box::new(move |delta: &str| {
                            // 第27: block 境界検出付きの SSE 組み立て (tool_use block も流す)
                            asm.push_delta(delta);
                            for ev in asm.take_events() {
                                if let Some(events) = &events {
                                    if !send_bounded(events, to_event(&ev), send_timeout) {
                                        dead.store(true, Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                        }),
                        None => match raw {
                            Some(raw) => Box::new(move |delta: &str| {
                                if !send_raw_bounded(
                                    &raw,
                                    RawEvent::Delta(delta.to_string()),
                                    send_timeout,
                                ) {
                                    dead.store(true, Ordering::Relaxed);
                                }
                            }),
                            None => Box::new(move |_: &str| {
                                // 非ストリーム (Job::Chat) は送信先が無い → no-op
                                let _ = (&events, &dead);
                            }),
                        },
                    };
                    cb
                })
                .collect();
            let mut g = crate::lock_recover(&engine);
            let mut sess_refs: Vec<&mut ChatSession> = active
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| decode_sel[*i])
                .map(|(_, r)| {
                    r.sess
                        .as_mut()
                        .expect("active の run は admit 済みなので sess は必ず Some")
                })
                .collect();
            g.step_chat_batch(&mut sess_refs, &mut boxed_cbs)
        };
        // decode バッチの戻り (decode 列の順) を active の添字へ戻す。
        let mut done_full = vec![false; active.len()];
        match step {
            Ok(done) => {
                let mut k = 0usize;
                for (i, sel) in decode_sel.iter().enumerate() {
                    if *sel {
                        if let Some(&d) = done.get(k) {
                            done_full[i] = d;
                        }
                        k += 1;
                    }
                }
                // アセンブラを Run へ戻す (done 判定の添字は active の並びと一致)
                let now = Instant::now();
                for (run, asm) in active.iter_mut().zip(asms) {
                    run.asm = asm;
                    // P57: ステップが 1 つ進んだ = この Run は生きている
                    run.last_progress = now;
                }
                // 完了/切断したセッションを外して後処理 (後ろから外すことで添字を維持)
                // P869: logprobs は完了処理より先に流す (Done の後に取り残さない)
                for run in active.iter_mut() {
                    flush_raw_logprobs(run, limits.send);
                }
                let mut i = done_full.len();
                while i > 0 {
                    i -= 1;
                    if done_full[i] {
                        in_flight.fetch_sub(1, Ordering::SeqCst);
                        stats.completed.fetch_add(1, Ordering::Relaxed);
                        let mut run = active.remove(i);
                        release_run(&engine, &mut run);
                        finish_run(run, limits.send);
                    } else if active[i].client_gone() {
                        // s38/s44: decode ステップ中にクライアントが切断。
                        // Stream: 書き込み失敗 → 応答ボディ drop → チャネル閉鎖。
                        // Chat: hyper が handler future をキャンセル → respond 閉鎖。
                        // 生成を打ち切って KV スロットを解放する (通常完了と同一の
                        // 除去経路なので他 Run / engine 状態への影響は無い)
                        in_flight.fetch_sub(1, Ordering::SeqCst);
                        stats.aborted_disconnected.fetch_add(1, Ordering::Relaxed);
                        let run = active.remove(i);
                        abort_disconnected(&engine, run);
                    }
                }
                // P17k: 最後のセッションが完了した時点で 1 回だけ出力する。
                // (旧: active が空なら毎 tick 出力 — ワーカーループはブロックなしで
                // 回るためアイドル時に空 PROFILE ブロックを秒間数十万回ログし、
                // /tmp ログが数時間で数百 GB に膨らむ事故の原因だった)
                if done_full.iter().any(|&d| d) && active.is_empty() && prof::enabled() {
                    tracing::info!("{}", prof::summary());
                }
            }
            Err(e) => {
                // バッチ全体が失敗 (detok エラー等。実運用では稀)。
                // 全セッションをエラーで終わらせる。
                let mut runs = std::mem::take(&mut active);
                for run in runs.iter_mut() {
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    stats.aborted_error.fetch_add(1, Ordering::Relaxed);
                    release_run(&engine, run);
                }
                for mut run in runs {
                    let msg = format!("{e:#}");
                    send_error(&mut run, anyhow::anyhow!(msg), limits.send);
                }
            }
        }

        // --- task 4280: チャンク prefill (decode の後) ---
        // 予算は「decode 1 トークン x セッション数」を先に引いた残り。decode を
        // 1 step 進めた後に回すので、decode の ITL は prefill のチャンク長では
        // なく 1 step の decode 分だけになる。decode ブロックが Run を
        // 除去した可能性があるので pending を引き直す。
        if chunked {
            let remaining = budget.saturating_sub(decoding);
            if remaining > 0 {
                let next = active.iter().position(|r| {
                    !r.sess
                        .as_ref()
                        .expect("active の run は admit 済みなので sess は必ず Some")
                        .prefill_done()
                });
                if let Some(i) = next {
                    if let Err(e) = step_prefill(&engine, &mut active[i], remaining) {
                        in_flight.fetch_sub(1, Ordering::SeqCst);
                        stats.aborted_error.fetch_add(1, Ordering::Relaxed);
                        let mut run = active.remove(i);
                        release_run(&engine, &mut run);
                        send_error(&mut run, e, limits.send);
                    }
                }
            }
        }
    }
}

/// task 4280: 未 prefill の Run を最大 `chunk` トークン進める
/// (`chunk == 0` は残り全部 = 従来の 1 forward)。
///
/// 進捗 (`last_progress`) は毎チャンク更新する。TTFT (`first_token_at`) は
/// prefill が**完了した**チャンクでだけ記録する (チャンク途中で記録すると
/// TTFT が prefill の途中経過を指してしまう)。
fn step_prefill(engine: &Arc<Mutex<Engine>>, run: &mut Run, chunk: usize) -> anyhow::Result<()> {
    let mut g = crate::lock_recover(engine);
    let sess = run
        .sess
        .as_mut()
        .expect("active の run は admit 済みなので sess は必ず Some");
    let r = g.step_chat_budget(sess, chunk, &mut |_| {});
    let done = run.sess.as_ref().is_some_and(|s| s.prefill_done());
    drop(g);
    r?;
    let now = Instant::now();
    run.last_progress = now;
    if done && run.first_token_at.is_none() {
        run.first_token_at = Some(now);
    }
    Ok(())
}

/// P57: 打ち切り理由 (上限を超えていなければ None)。
fn expired(run: &Run, limits: Limits) -> Option<anyhow::Error> {
    // P873: リクエストの壁時計上限を最優先で見る (admit / stall より厳しい場合が多い)。
    if let Some(deadline) = run.deadline {
        if Instant::now() >= deadline {
            return Some(timeout_error("request wall clock", limits.request));
        }
    }
    if run.send_dead.load(Ordering::Relaxed) {
        return Some(timeout_error(
            "SSE event send (client stopped reading)",
            limits.send,
        ));
    }
    if run.last_progress.elapsed() >= limits.stall {
        return Some(timeout_error("generation progress", limits.stall));
    }
    None
}

/// セッションをエンジンへ返す (`install_session` 前なら no-op)。
fn release_run(engine: &Arc<Mutex<Engine>>, run: &mut Run) {
    if let Some(sess) = run.sess.as_mut() {
        crate::lock_recover(engine).release_session(sess);
    }
}

/// task 3834: debug 記録用に system + messages を 1 本の文字列へまとめる。
/// (ログには [`crate::logging::debug_preview`] を通してから載せる)
fn prompt_text_for_debug(system: Option<&str>, messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    if let Some(sys) = system {
        out.push_str("system: ");
        out.push_str(sys);
        out.push('\n');
    }
    for m in messages {
        out.push_str(&m.role);
        out.push_str(": ");
        out.push_str(&m.content);
        out.push('\n');
    }
    out
}

/// ジョブから実行状態を作る (begin_chat まで。KV には触れない)。
fn build_run(engine: &Arc<Mutex<Engine>>, job: Job, submitted: Instant, limits: Limits) -> Run {
    let (system, messages, params, tools, constraint, enable_thinking, raw_prompt, respond, events, raw, logprobs) = match job {
        Job::Chat { system, messages, params, tools, constraint, enable_thinking, raw_prompt, respond, logprobs } => {
            (system, messages, params, tools, constraint, enable_thinking, raw_prompt, Some(respond), None, None, logprobs)
        }
        Job::Stream { system, messages, params, tools, constraint, enable_thinking, events } => {
            (system, messages, params, tools, constraint, enable_thinking, None, None, Some(events), None, None)
        }
        Job::OpenaiStream { system, messages, params, tools, constraint, enable_thinking, raw_prompt, events, logprobs } => {
            (system, messages, params, tools, constraint, enable_thinking, raw_prompt, None, None, Some(events), logprobs)
        }
    };
    let (sess, error) = {
        // task 3834: 本文 (プロンプト) は **debug レベルを明示したときだけ** 記録する。
        // 既定の info では `tracing::enabled!` が false になり、文字列も組まない。
        if tracing::enabled!(tracing::Level::DEBUG) {
            let body = match raw_prompt.as_deref() {
                Some(p) => p.to_string(),
                None => prompt_text_for_debug(system.as_deref(), &messages),
            };
            tracing::debug!(
                target: "denno_prompt",
                "prompt: {}",
                crate::logging::debug_preview(&body)
            );
        }
        let g = crate::lock_recover(engine);
        // P837: `raw_prompt` があれば chat template を通さない (completion 経路)
        let built = match raw_prompt.as_deref() {
            Some(p) => g.begin_completion(p, &params),
            None => g.begin_chat_with_tools(
                system.as_deref(),
                &messages,
                &params,
                tools.as_ref(),
                constraint.as_ref(),
                enable_thinking,
            ),
        };
        match built {
            Ok(mut s) => {
                // P869: logprobs 要求時だけセッションに記録を指示する
                if let Some(top) = logprobs {
                    s.enable_logprobs(top);
                }
                (Some(s), None)
            }
            Err(e) => (None, Some(e)),
        }
    };
    // Stream ジョブは SSE アセンブラを持つ (index 0 の text block は admit が開ける)。
    // P793: OpenAI ストリームは生 delta をそのまま流すのでアセンブラを持たない。
    // task 1741: tools がプロンプトに載っていない (`tool_choice: none` / tools 未宣言)
    // ときは block を tool_use 化しない。非ストリーミングの `tools_active` と同じ規則。
    let asm = match (respond.is_some(), events.is_some()) {
        (false, true) => Some(StreamAssembler::with_tool_blocks(0, tools.is_some())),
        _ => None,
    };
    // s151 (B12): リクエストの壁時計はここで開く (セッションの生成区間 = prefill
    // 開始から完了まで)。計測 OFF は None (クロック読みなし)。
    let req_mark = prof::request_begin();
    // P57: 無進捗の起点は「受付時刻」。prefill が始まるまでの待ちもここから測る。
    let last_progress = submitted;
    // P873: リクエストの壁時計上限 (0 = 無効)。受付時刻からの絶対期限にする。
    let deadline = if limits.request.is_zero() {
        None
    } else {
        Some(submitted + limits.request)
    };
    Run {
        sess,
        error,
        respond,
        events,
        raw,
        started: false,
        asm,
        req_mark,
        last_progress,
        accepted: submitted,
        first_token_at: None,
        deadline,
        send_dead: Arc::new(AtomicBool::new(false)),
    }
}

/// 新規ジョブの admit (pull 経路 2 箇所の共通化)。成功なら active へ push する。
/// admit 失敗時は send_error で応答するが、s38: 切断由来 (events チャネル閉鎖 —
/// SSE プリアンブル送信が broken pipe で失敗する等 / s44: respond Receiver drop —
/// 待ち行列中にクライアントが切断した場合) の場合はエラーではなく
/// 打ち切りとして扱う (クライアントは既に居ないため送信先が存在しない)。
///
/// P57: 受付から [`Limits::admit`] を超えて待たされたジョブは、スロットを
/// 取らずに 500 (api_error) で返す。「待たせ続ける」より「期限を切って返す」。
fn admit_job(
    engine: &Arc<Mutex<Engine>>,
    job: Job,
    submitted: Instant,
    in_flight: &AtomicUsize,
    active: &mut Vec<Run>,
    stats: &RunStats,
    limits: Limits,
) {
    // P817: `in_flight` の加算は呼び出し側 (pull 直後) で `queued` の減算より
    // **先** に行う。ここで加算すると「queued も in_flight も 0」に見える窓が
    // でき、drain が進行中のジョブを見落とす。
    let mut run = build_run(engine, job, submitted, limits);
    // P57: キュー待ち + スロット待ちの上限。スロットはまだ取っていないので
    // 解放は不要 (取得済みでも release_run は no-op)。
    // P873: `request` が有効ならその方が短いときに adopt する (期限切れのジョブを
    // 生成開始させない)。
    let budget = limits.admit_budget();
    let waited = submitted.elapsed();
    if waited >= budget {
        in_flight.fetch_sub(1, Ordering::SeqCst);
        stats.aborted_timeout.fetch_add(1, Ordering::Relaxed);
        let why = timeout_error(
            &format!("queue/slot wait ({:.1}s)", waited.as_secs_f64()),
            budget,
        );
        send_error(&mut run, why, limits.send);
        return;
    }
    // s146: このジョブより先に KV を握っているセッション数 (分類の入力)
    let live = active.len();
    if let Err(e) = admit(engine, &mut run, live, limits.send) {
        in_flight.fetch_sub(1, Ordering::SeqCst);
        if run.client_gone() {
            stats.aborted_disconnected.fetch_add(1, Ordering::Relaxed);
            abort_disconnected(engine, run);
        } else {
            stats.aborted_error.fetch_add(1, Ordering::Relaxed);
            // s144 (B8-1): `admit` は install (スロット取得) の **後** にも失敗しうる
            // (SSE プリアンブルの送信失敗など)。旧コードはこの経路で send_error だけを
            // 行い、取得済みスロットの busy フラグを立てたまま返していた。そのため
            // 中断されたリクエストが数回続くと全スロットが busy で残り、健全なサーバでも
            // 以後の全リクエストが "no free KV cache slot" で失敗した
            // (DENNO_BATCH_SLOTS=4 が回避策として効いたのはこれが理由)。
            // `release_session` は slot 未取得なら no-op なので、全経路で呼んでよい。
            release_run(engine, &mut run);
            send_error(&mut run, e, limits.send);
        }
    } else {
        active.push(run);
    }
}

/// s38/s44: クライアント切断による Run 打ち切り。KV スロットを解放し 1 行だけ記録する。
/// 送信は行わない (送信先チャネルは既に閉じている)。engine 側は通常完了と同一の
/// `release_session` を呼ぶ。task 4289: prefill が完了していないセッションは
/// 部分 prefill の KV 行を残さず破棄する (チャンク prefill の途中で切れた KV を
/// 次のセッションが接頭辞として再利用すると行がずれて silent corruption になる)。
/// prefill 完了済み (decode 途中) の KV は従来どおり次の live 再利用に使える。
/// install 前 (admit 失敗・未実施) の場合も `release_session` は slot 無しで no-op。
fn abort_disconnected(engine: &Arc<Mutex<Engine>>, mut run: Run) {
    release_run(engine, &mut run);
    // s151 (B12): 打ち切られたリクエストも壁時計を 1 本だけ閉じる (未計上で
    // `requests` と `wall` がずれると COVERAGE の分母が嘘になる)。
    prof::request_end(run.req_mark.take());
    tracing::info!("client disconnected; generation aborted");
}

/// s146 (B8-3 / P4-9): `install_session` 失敗のクライアント向け分類。
///
/// 旧コードは全失敗を文脈文字列 1 本 ("KVキャッシュスロットの取得に失敗") で
/// 包んでいたため、クライアントは「容量不足 (待てば通る)」と「設定上限」
/// 「内部異常」を区別できなかった。ここでは原因 (エンジン側メッセージ) を
/// 見て 3 種に分ける:
///
/// | 分類 | 条件 | クライアントの取るべき行動 |
/// |---|---|---|
/// | `SlotsBusy` | engine の "no free KV cache slot (N slots)" | 実行中が終わるのを待って再試行 |
/// | `SessionLimit` | 同時実行が MAX_ACTIVE_SESSIONS に達した (防御) | 実行中が終わるのを待って再試行 |
/// | `Internal` | それ以外 (モデル未ロード・予算超過・未知のエラー) | 設定/ログを確認 (再試行で解決しない) |
///
/// 分類は既に Err で返ってきた失敗に対する **読み取りのみ** で、エンジンの
/// 状態・数値経路には触れない。`install_session` は Err 時にスロットを
/// 取得しないため、この時点の slot_busy 計数は「他リクエストが握っている数」
/// と等しい。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitKind {
    /// (a) 全 KV スロットが実行中リクエストに占有されている — 一時的な容量不足
    SlotsBusy,
    /// (b) 同時実行数が [`MAX_ACTIVE_SESSIONS`] に達した
    SessionLimit,
    /// (c) モデル未ロード・KV 予算超過など内部要因
    Internal,
}

impl AdmitKind {
    /// Anthropic Messages API の `error.type` に対応する文字列。
    /// 容量系は 429/503 の rate limit 系、内部は api_error。
    pub fn error_type(self) -> &'static str {
        match self {
            AdmitKind::SlotsBusy | AdmitKind::SessionLimit => "rate_limit_error",
            AdmitKind::Internal => "api_error",
        }
    }
}

/// クライアントに返す分類済みの失敗。`Display` = クライアント向け本文、
/// `source` = エンジン側の元エラー (tracing の原因連鎖で保持する)。
///
/// `anyhow::Error` として `send_error` まで運ばれるが、ハンドラは
/// `ApiError::from_anyhow` で `downcast_ref` して HTTP ステータスと
/// `error.type` を決める — 文字列マッチでステータスを決めない。
#[derive(Debug)]
pub struct AdmitFailure {
    kind: AdmitKind,
    message: String,
    cause: anyhow::Error,
}

impl AdmitFailure {
    fn new(kind: AdmitKind, message: String, cause: anyhow::Error) -> Self {
        Self { kind, message, cause }
    }

    /// 分類する。`install_session` が返したエラー `e` を読み、エンジンの
    /// 計数 (スロット数 / 使用中スロット数) を添えて本文を作る。
    ///
    /// `live` は「このワーカーが今 KV を握っているセッション数」— スケジューラの
    /// `active.len()`。`slot_busy` は install 失敗時点ではまだ立っていないため
    /// (エンジンは Err のときスロットを取らない)、busy 計数だけでは
    /// 同時実行上限の判定ができない。呼び出し側 (worker) は自分の active 長を
    /// 知っているのでそれを渡す。
    pub fn classify(e: anyhow::Error, engine: &Engine, live: usize) -> Self {
        let text = format!("{e:#}");
        let slots = engine.slot_count();
        // 報告用の使用中数: live (ワーカーが把握している常駐数) と
        // エンジンの busy 計数の大きい方 (防御的に両方の観測を反映する)
        let busy = engine.slot_busy_count().max(live).min(slots);
        // engine.rs の枯渇エラーは "no free KV cache slot (N slots)"。
        // 文字列はエンジン側の公開文言 (テスト slot_leak.rs も同じ語で判定)。
        if text.contains("no free KV cache slot") {
            return Self::new(
                AdmitKind::SlotsBusy,
                format!(
                    "capacity: all {slots} KV cache slots are busy ({busy}/{slots} in use); \
                     this request was not started. action: retry after an in-flight \
                     request finishes, or raise the slot count (`{}={}`) and restart",
                    denno_engine::engine::BATCH_SLOTS_ENV,
                    slots
                ),
                e,
            );
        }
        // 防御: ハンドラとワーカーの間で状態がずれた場合 (スロットが空いていても
        // 同時実行上限に達している)。枯渇文言以外の失敗でも、常駐数が上限に
        // 達していればクライアントの取るべき行動は「待って再試行」で同じ。
        if live >= MAX_ACTIVE_SESSIONS {
            return Self::new(
                AdmitKind::SessionLimit,
                format!(
                    "capacity: concurrent request limit reached \
                     (MAX_ACTIVE_SESSIONS = {MAX_ACTIVE_SESSIONS}, {busy}/{slots} slots in use); \
                     this request was not started. action: retry after an in-flight \
                     request finishes, or raise the slot count (`{}={}`) and restart",
                    denno_engine::engine::BATCH_SLOTS_ENV,
                    slots
                ),
                e,
            );
        }
        let cause_text = text;
        Self::new(
            AdmitKind::Internal,
            format!(
                "internal: request could not be admitted (model loaded = true, \
                 {busy}/{slots} KV slots in use); retrying will not help. \
                 action: check the server log and the KV/session settings \
                 (cause: {cause_text})"
            ),
            e,
        )
    }

    pub fn kind(&self) -> AdmitKind {
        self.kind
    }

    /// クライアントに返す 1 行本文。
    pub fn client_message(&self) -> &str {
        &self.message
    }

    /// `anyhow::Error` へ戻す (スケジューラ / ハンドラと同じ運び方をするため)。
    /// downcast で分類 (kind) を取り出せる状態を保つ。
    pub fn into_anyhow(self) -> anyhow::Error {
        anyhow::Error::new(self)
    }

    /// 元のエラー (エンジン側の原因) の全文。ログ用。`send_error` が
    /// `{e:#}` で記録する内容と同じ連鎖を、分類器の単体テストからも読める。
    pub fn cause_chain(&self) -> String {
        format!("{:#}", self.cause)
    }
}

impl std::fmt::Display for AdmitFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AdmitFailure {
    /// 原因 (エンジン側エラー) を **そのまま** 返す。`self.cause.source()` を
    /// 返すと、原因自身が source を持たない場合に連鎖が丸ごと消える
    /// (`{e:#}` にエンジン原文が残らなくなる — s146 で実測)。
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause.as_ref())
    }
}

/// admit 済みの run からセッションを取り出す。
///
/// `build_run` はセッション構築に失敗したとき `sess=None, error=Some` を作り、
/// `admit` は先頭で `error` を返すため、ここへ来る run の `sess` は必ず Some。
/// それでも不変条件が破れた場合にサーバを落とさないよう、panic ではなく
/// 500 相当のエラーにする (task 3679)。
fn admit_session(run: &mut Run) -> Result<&mut ChatSession> {
    run.sess
        .as_mut()
        .ok_or_else(|| anyhow!("内部エラー: admit 対象の run にセッションが無い"))
}

/// セッションを live にする (install) + 初回なら SSE プリアンブルを送る。
///
/// P57: プリアンブル送信は [`send_bounded`] にする。旧実装の `blocking_send` は
/// 読み手が止まったクライアントで**ワーカースレッドを永久にブロック**し得た
/// (この時点でエンジンロックは離しているが、ワーカーが止まればサーバ全体が止まる)。
fn admit(engine: &Arc<Mutex<Engine>>, run: &mut Run, live: usize, send_timeout: Duration) -> Result<()> {
    if let Some(e) = run.error.take() {
        return Err(e);
    }
    {
        let mut g = crate::lock_recover(engine);
        let sess = admit_session(run)?;
        if let Err(e) = g.install_session(sess) {
            // s146 (B8-3): install_session の失敗を **分類してから** 返す。
            // 旧コードはここで `e.context("KVキャッシュスロットの取得に失敗")` を
            // 付けていたため、クライアントが見る先頭文字列が汎用プレフィクスになり、
            // 本来の原因 (engine.rs の "no free KV cache slot (N slots)") が
            // その後ろに埋もれていた。分類は計数用の再計算のみで、エンジンの
            // 状態・数値には一切触れない (install_session は Err 時に slot を取らない)。
            // `live` はこの時点の active 長 (= 今 KV を握っているセッション数)。
            return Err(AdmitFailure::classify(e, &g, live).into());
        }
    }
    if let (Some(events), false) = (run.events.as_ref(), run.started) {
        run.started = true;
        let model = crate::lock_recover(engine).name.clone();
        let sess = run
            .sess
            .as_ref()
            .ok_or_else(|| anyhow!("内部エラー: admit 済みの run にセッションが無い"))?;
        let input_tokens = sess.input_tokens();
        // P805: prefix cache から再利用した長さ (Anthropic 互換 usage)。
        let reused = sess.reused_prefix_tokens();
        let send = |v: serde_json::Value| -> bool {
            send_bounded(events, to_event(&v), send_timeout)
        };
        // 1. message_start
        if !send(json!({
            "type": "message_start",
            "message": {
                "id": new_msg_id(),
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": serde_json::Value::Null,
                "stop_sequence": serde_json::Value::Null,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 0,
                    "cache_read_input_tokens": reused,
                    "cache_creation_input_tokens": input_tokens.saturating_sub(reused),
                },
            }
        })) {
            bail!("sse send failed (client disconnected)");
        }
        // 2. content_block_start
        if !send(json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""}
        })) {
            bail!("sse send failed (client disconnected)");
        }
        // 3. ping
        let _ = send(json!({"type": "ping"}));
    }
    // P793: OpenAI 互換ストリームのプリアンブル (入力トークン数だけ先に渡す)。
    // `events` の側とは排他なので、両方送られることはない。
    if let (Some(raw), false) = (run.raw.as_ref(), run.started) {
        run.started = true;
        let raw = raw.clone();
        let input_tokens = run
            .sess
            .as_ref()
            .ok_or_else(|| anyhow!("内部エラー: admit 済みの run にセッションが無い"))?
            .input_tokens();
        if !send_raw_bounded(&raw, RawEvent::Start { input_tokens }, send_timeout) {
            bail!("sse send failed (client disconnected)");
        }
    }
    Ok(())
}

/// P869: セッションに溜まった logprobs を [`RawEvent::Logprob`] として流す
/// (OpenAI ストリームのみ)。送信に失敗したら `send_dead` を立てる
/// (次のステップ境界で打ち切られる)。
fn flush_raw_logprobs(run: &mut Run, send_timeout: Duration) {
    let Some(raw) = run.raw.clone() else { return };
    let dead = run.send_dead.clone();
    let Some(sess) = run.sess.as_mut() else { return };
    for lp in sess.take_logprobs() {
        if !send_raw_bounded(&raw, RawEvent::Logprob(lp), send_timeout) {
            dead.store(true, Ordering::Relaxed);
            return;
        }
    }
}

/// 完了したセッションの後処理 (respond or SSE 後半イベント)。
fn finish_run(mut run: Run, send_timeout: Duration) {
    // s151 (B12): 生成が終わった点でリクエストの壁時計を閉じる。JSON 応答でも
    // SSE でも同じ 1 本で、Run の終端は全経路でここ (または abort) を通る。
    let mark = run.req_mark.take();
    prof::request_end(mark);
    // P877: 計測用の時刻は destructure 前に取り出す。
    let accepted = run.accepted;
    let first_token_at = run.first_token_at;
    let Run { sess, respond, events, raw, mut asm, .. } = run;
    let Some(sess) = sess else { return };
    let out = sess.into_output();
    // task 3834: 生成テキストも debug を明示したときだけ記録する (既定では出さない)。
    if tracing::enabled!(tracing::Level::DEBUG) {
        tracing::debug!(
            target: "denno_prompt",
            "output: {}",
            crate::logging::debug_preview(&out.text)
        );
    }
    // P877: 完走サンプルを 1 回だけ記録する (全 API・stream/非stream 共通)。
    // TTFT = 受付 → prefill 完了、TPOT = prefill 完了 → 完了 の平均トークン間隔。
    //
    // task 4574: 記録は出力トークン数に依存させない。`max_tokens` が
    // コンテキスト長にクランプされて 0 になった要求 (prefill だけで完走) も
    // 「完了したリクエスト」であり、プロンプトは処理済みである。旧実装は
    // `output_tokens > 0` のときだけ記録していたため、
    // `denno_requests_completed_total` / `denno_prompt_tokens_total` が
    // `/ready` の `aborts.completed` より少なくなり、完了計数がドリフトした。
    // TTFT / TPOT は生成トークンが無い要求では記録しない (観測の意味が無い)。
    let ttft = if out.output_tokens > 0 {
        first_token_at.map(|t| t.saturating_duration_since(accepted).as_secs_f64())
    } else {
        None
    };
    let tpot = first_token_at.map(|t| {
        let decode = Instant::now().saturating_duration_since(t).as_secs_f64();
        decode / out.output_tokens.max(1) as f64
    });
    crate::metrics::record_completion(&crate::metrics::CompletionSample {
        input_tokens: out.input_tokens as u64,
        output_tokens: out.output_tokens as u64,
        cached_tokens: out.cache_read_input_tokens as u64,
        ttft_secs: ttft,
        tpot_secs: if out.output_tokens > 1 { tpot } else { None },
    });
    if let Some(respond) = respond {
        let _ = respond.send(Ok(out));
        return;
    }
    if let Some(events) = events {
        // P57: 読み手が止まったクライアントで永久ブロックしない (有界送信)
        let send = |v: serde_json::Value| -> bool {
            send_bounded(&events, to_event(&v), send_timeout)
        };
        // 4. content_block_stop (アセンブラが残りテキストのフラッシュ + open block の
        //    close を行う。tool block を出した場合 stop_reason は "tool_use")
        let tool_use = asm.as_ref().is_some_and(|a| a.blocks_emitted() > 0);
        if let Some(asm) = asm.as_mut() {
            asm.finish();
            for ev in asm.take_events() {
                if !send(ev) {
                    return;
                }
            }
        }
        // 5. message_delta (tool_use block を出した場合は "tool_use" —
        //    非ストリーミング message_json と同一規則)
        let stop_reason = if tool_use { "tool_use" } else { out.stop_reason.as_str() };
        let _ = send(json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": out.stop_sequence},
            "usage": {"output_tokens": out.output_tokens}
        }));
        // 6. message_stop
        let _ = send(json!({"type": "message_stop"}));
        return;
    }
    // P793: OpenAI 互換ストリームの終端 (使用量 + stop_reason)。
    if let Some(raw) = raw {
        let _ = send_raw_bounded(
            &raw,
            RawEvent::Done {
                input_tokens: out.input_tokens,
                output_tokens: out.output_tokens,
                stop_reason: out.stop_reason.as_str().to_string(),
                stop_sequence: out.stop_sequence.clone(),
            },
            send_timeout,
        );
    }
}

/// セッションをエラーで終わらせる (respond or SSE error イベント)。
///
/// s146 (B8-3): クライアント向け本文 (`{e}`) とログ用の全文 (`{e:#}`) を
/// 分ける。`AdmitFailure` の `Display` は分類済みの 1 行だけを返すため、
/// ログ側は `{e:#}` (cause 連鎖 — エンジン原文 "no free KV cache slot
/// (N slots)" 等) を必ず別途記録し、診断情報を落とさない。
fn send_error(run: &mut Run, e: anyhow::Error, send_timeout: Duration) {
    let detail = format!("{e:#}");
    let client_msg = format!("{e}");
    // task 2616: Anthropic SSE の `error` イベントの `error.type` は、非ストリーム
    // 経路 (`ApiError::from_anyhow` → `AdmitFailure::kind().error_type()`) と
    // 同じ規則で決める。旧実装は常に `api_error` を書いていたため、スロット枯渇
    // (非ストリームでは 429 `rate_limit_error`) でも SSE だけ `api_error` になり、
    // 同じ失敗がプロトコル内で別種別として見えていた。
    // task 3774: エンジンの `invalid_request_error` (プロンプト長超過など) は
    // 非ストリームでは 400 `invalid_request_error` になる。SSE の error イベントも
    // 同じ分類に揃える (旧実装は常に `api_error` で、同じ失敗が別種別に見えた)。
    let kind = if let Some(f) = e.downcast_ref::<AdmitFailure>() {
        f.kind().error_type()
    } else if detail.contains("invalid_request_error") {
        "invalid_request_error"
    } else {
        "api_error"
    };
    // task 3151: エンジン原文に改行が混ざってもログ行を割らない (ログ注入防止)。
    tracing::error!("chat failed: {}", crate::logging::sanitize_log_field(&detail));
    // s151 (B12): 失敗で終わるリクエストも壁時計を 1 本だけ閉じる
    // (`request_end` は `take()` 済みなら no-op。完了経路と二重計上しない)。
    prof::request_end(run.req_mark.take());
    if let Some(respond) = run.respond.take() {
        let _ = respond.send(Err(e));
    } else if let Some(events) = run.events.take() {
        // エラーは error イベントで通知して閉じる (読み手が止まっていれば諦める)
        let _ = send_bounded(
            &events,
            to_event(&json!({
                "type": "error",
                "error": {"type": kind, "message": client_msg}
            })),
            send_timeout,
        );
    } else if let Some(raw) = run.raw.take() {
        // P793: OpenAI 経路は生イベントで同じ通知をする (HTTP 側が error chunk へ)
        let _ = send_raw_bounded(&raw, RawEvent::Error(client_msg), send_timeout);
    }
}

/// P793: [`send_bounded`] の [`RawEvent`] 版 (OpenAI 互換ストリーム)。
/// 意味論は同一 — 詰まった受信バッファには timeout まで 1ms sleep で再試行し、
/// 諦めたら false (= 呼び出し側が Run を打ち切る)。
fn send_raw_bounded(
    events: &tokio_mpsc::Sender<RawEvent>,
    ev: RawEvent,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    let mut pending = ev;
    loop {
        match events.try_send(pending) {
            Ok(()) => return true,
            Err(TrySendError::Closed(_)) => return false,
            Err(TrySendError::Full(back)) => {
                pending = back;
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// P57: 有界の SSE 送信。
///
/// 旧実装は `blocking_send` だった — 受信バッファ (64 本) が詰まったクライアント
/// (読み手が止まっている) では**永久にブロック**し、decode の delta コールバックは
/// エンジン Mutex を握ったまま呼ばれるため、そのままサーバ全体が停止した。
///
/// ここでは `try_send` を `timeout` まで **短い sleep を挟んで** 再試行する
/// (ビジーループにしない・CPU を焼かない)。諦めたら false を返し、呼び出し側が
/// その Run を打ち切る。
fn send_bounded(
    events: &tokio_mpsc::Sender<Result<Event, Infallible>>,
    ev: Event,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    let mut pending = ev;
    loop {
        match events.try_send(Ok(pending)) {
            Ok(()) => return true,
            Err(TrySendError::Closed(_)) => return false,
            Err(TrySendError::Full(back)) => {
                pending = match back {
                    Ok(ev) => ev,
                    Err(_) => return false, // 型上あり得ない (Ok で送っている)
                };
                if Instant::now() >= deadline {
                    return false;
                }
                // 1ms 未満の sleep は OS 依存でスピンに近づくため 1ms 固定。
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

#[cfg(test)]
mod task3679_tests {
    use super::*;

    /// task 3679: `sess=None` の run は admit 前に弾かれている前提だが、
    /// 不変条件が破れたときに panic せずエラーを返すことを固定する。
    fn run_without_session() -> Run {
        Run {
            sess: None,
            error: None,
            respond: None,
            events: None,
            raw: None,
            started: false,
            asm: None,
            req_mark: None,
            last_progress: Instant::now(),
            accepted: Instant::now(),
            first_token_at: None,
            deadline: None,
            send_dead: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn admit_session_reports_error_instead_of_panicking() {
        let mut run = run_without_session();
        let err = admit_session(&mut run)
            .err()
            .expect("sess=None で Ok になった");
        assert!(err.to_string().contains("セッション"), "{err}");
    }
}
