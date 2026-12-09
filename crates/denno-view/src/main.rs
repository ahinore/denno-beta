//! denno-view (P13 骨組み): denno サーバーのテレメトリ WebSocket を受けて、
//! ブラウザの中継 (multiplex) + リプレイ記録 + 簡易ライブダッシュボードを提供する。
//!
//! - 上流: `VIEW_UPSTREAM` (既定 ws://127.0.0.1:8080/v1/telemetry/ws)
//! - 待受: `VIEW_PORT` (既定 8093)。GET / = ダッシュボード、GET /ws = フレーム中継
//! - 記録: `VIEW_RECORD=/path/to/file` でフレームを `[u32 len][bytes]` で追記
//! - 再生: `VIEW_REPLAY=/path/to/file` で記録ファイルを読み込み `GET /replay`
//!   で生フレーム列を配信 (P16 のリプレイスクラバーがブラウザ側で解析・再生)
//! - キャプチャ: `VIEW_CAPTURE=/path/to/file` の連結フレーム列を `GET /capture.bin`
//!   で配信 (3D ビューワの `?replay=1` が fetch する。WS を開かずに実データを描く)
//! - トレース: `VIEW_TRACE_DIR=/path/to/dir` の `*.jsonl` を `GET /traces` で一覧し、
//!   `GET /traces/<name>` で NDJSON のまま配信する (名前は厳格に検証する)
//!
//! P13 の位置づけ: パイプライン全体 (denno 捕捉 → WS → 中継 → ブラウザ) の
//! 疎通確認が目的。WASM ビューアは P14。

use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::routing::get;
use axum::Router;
use denno_telemetry::{self as telem, Frame};
use futures_util::StreamExt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::broadcast;

/// 上流から受信した生フレーム (エンコード済み) をブラウザへ配信するチャネル
type Bcast = Arc<broadcast::Sender<Vec<u8>>>;

/// 最新状態のスナップショット (ServerInfo / KvUsage の生フレーム)。
/// 新規ブラウザ接続時に即時配信する — ページ読み込みが ServerInfo より後でも
/// 層スタック / KV スロットが構築できるようにする (P14.1)。
type Snap = Arc<std::sync::RwLock<Option<Vec<u8>>>>;

/// task 3186: スナップショットの `RwLock` を poison されていても取る。
///
/// 触るのは (a) 上流フレームを書き込む中継タスク `pump_upstream`、(b) 新規
/// ブラウザ接続で最新スナップショットを読む `view_socket` の 2 箇所。どちらかが
/// ロック保持中に panic すると `RwLock` は poisoned になり、以降の `read()` /
/// `write()` は **全部** panic する: 中継タスクは死んでブラウザへフレームが
/// 二度と届かず、`/ws` は接続のたびに落ちる。`into_inner()` で回復して、
/// 一度の panic が中継そのものを止めないようにする。
fn read_recover<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(|e| e.into_inner())
}

fn write_recover<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone)]
struct AppState {
    bcast: Bcast,
    srv: Snap,
    kv: Snap,
    /// チャットプロキシ先 (VIEW_UPSTREAM から導出した http base、例 http://127.0.0.1:8090)
    api: Arc<String>,
    http: reqwest::Client,
    /// 上流の応答を待つ上限 (None = 無期限)。VIEW_API_TIMEOUT_MS で設定する。
    /// 上流が接続だけして黙り込んだときに 504 を返すためのもの (task 2651)。
    api_timeout: Option<std::time::Duration>,
    /// `/api/*` と `/chat` が受け取る要求本文の上限 (バイト)。0 は無制限。
    /// VIEW_PROXY_MAX_BODY で設定する (task 3081)。
    body_limit: usize,
}

static FRAMES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
/// 上流テレメトリ WS に今つながっているか (pump が更新する)。
static UPSTREAM_CONNECTED: AtomicBool = AtomicBool::new(false);
/// 最後にフレームを受け取った時刻 (Unix ms、0 = まだ 1 枚も来ていない)。
static LAST_FRAME_UNIX_MS: AtomicU64 = AtomicU64::new(0);

/// /status が「stale」とみなす無フレーム時間 (ms)。WS が開いたままでも
/// これ以上フレームが来なければ UI は stale として知らせる。
const STALE_AFTER_MS: u64 = 5000;
const STATUS_SCHEMA: u32 = 1;

/// task 2764: `GET /events` (SSE) の keepalive コメント間隔 (ms)。
/// `VIEW_SSE_KEEPALIVE_MS` で上書きできる (テストは短くして決定的に待つ)。
/// 0 / 1 などの極小値は下限 10 ms にクランプし、解析不能 / 負値は既定
/// 15000 ms に戻す (task 3359 で境界を固定)。
const SSE_KEEPALIVE_DEFAULT_MS: u64 = 15_000;
static SSE_KEEPALIVE_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

fn sse_keepalive_interval() -> std::time::Duration {
    let ms = *SSE_KEEPALIVE_MS.get().unwrap_or(&SSE_KEEPALIVE_DEFAULT_MS);
    std::time::Duration::from_millis(ms.max(10))
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// /status の本文。now_ms を引数にして単体テストから決定的に叩ける。
fn status_body(
    connected: bool,
    frames: u64,
    bytes: u64,
    last_frame_ms: Option<u64>,
    now_ms: u64,
) -> serde_json::Value {
    let age = last_frame_ms.map(|t| now_ms.saturating_sub(t));
    let stale = age.map_or(true, |a| a > STALE_AFTER_MS);
    serde_json::json!({
        "schema": STATUS_SCHEMA,
        "service": "denno-view",
        "status": "ok",
        "ok": true,
        "upstream": {
            "connected": connected,
            "last_frame_age_ms": age,
            "stale": stale,
            "stale_after_ms": STALE_AFTER_MS,
        },
        "frames": frames,
        "bytes": bytes,
    })
}

/// GET /status — ビューの健康状態と上流テレメトリの鮮度を JSON で返す。
/// 自分自身が応答できている限り 200 (上流断は upstream.connected=false で表す)。
async fn status_json() -> axum::response::Response {
    let last = LAST_FRAME_UNIX_MS.load(Ordering::Relaxed);
    let body = status_body(
        UPSTREAM_CONNECTED.load(Ordering::Relaxed),
        FRAMES.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        (last != 0).then_some(last),
        now_unix_ms(),
    );
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "application/json; charset=utf-8")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap()
}

/// GET /healthz — ロードバランサ向けの最小ヘルスチェック (上流は見ない)。
async fn healthz() -> axum::response::Response {
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "application/json; charset=utf-8")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(
            r#"{"schema":1,"service":"denno-view","status":"ok","ok":true}"#,
        ))
        .unwrap()
}

/// tokenizer.json (ブラウザ側でのトークン→文字デコード用)。
/// `VIEW_TOKENIZER` でパス指定があった場合のみ読み込む (無ければ 404 → UI は id 表示)。
static TOKENIZER: std::sync::OnceLock<Option<axum::body::Bytes>> = std::sync::OnceLock::new();

/// リプレイ記録ファイル (`[u32 len][bytes]` の連結)。`VIEW_REPLAY` でパスを指定し、
/// リクエスト毎に読み込む (記録を続けながら再生できる。強制終了で末尾が途切れた
/// 記録はブラウザ側パーサが途中まで読む)。
static REPLAY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// キャプチャ配信ファイル (`GET /capture.bin`)。8098 の WS メッセージをそのまま
/// 連結したフレーム列 (`DNTL` magic の連なり)。`VIEW_CAPTURE` でパスを指定し、
/// リクエスト毎に読み込む。実データは環境ごとに用意するもので、リポジトリには
/// 同梱しない (未設定・無い場合は 404 を返すだけ)。
static CAPTURE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// task 4864: `/replay` / `/capture.bin` が配信する記録ファイルの上限 (256 MiB)。
///
/// どちらもリクエスト毎にファイル全体をメモリへ載せる。`VIEW_REPLAY` /
/// `VIEW_CAPTURE` は運用者が設定するものだが、記録先の取り違え・記録の伸び
/// すぎ・FIFO/デバイスの指定で無界に確保しないよう、読む前に必ず検査する。
/// レコード列 (`[u32 len][bytes]`) の長さヘッダはサーバーでは解釈しない
/// (ブラウザへバイト透過) ので、`u32::MAX` のヘッダでサーバーが確保することは
/// 無い — 上限はファイルサイズに対してだけ掛ける。
const RECORD_MAX_FILE: u64 = 256 << 20;

/// task 4864: 記録ファイルを上限つきで読む。返り値は `Err((status, 理由))`。
///
/// - 通常ファイル以外 (FIFO / キャラクタデバイス / ディレクトリ) は 404。
///   `/dev/zero` や FIFO を `fs::read` すると EOF まで伸びてハング / OOM する。
/// - メタデータ上のサイズが上限超なら読まずに 413。読んだ後に伸びていた場合も
///   同じ上限で断る (TOCTOU)。
fn read_record_file(path: &str) -> Result<Vec<u8>, (u16, String)> {
    let too_large = || {
        (
            413u16,
            format!("exceeds {} MiB limit", RECORD_MAX_FILE >> 20),
        )
    };
    let meta = std::fs::metadata(path).map_err(|e| (404u16, format!("read failed: {e}")))?;
    if !meta.is_file() {
        return Err((404, "is not a regular file".to_string()));
    }
    if meta.len() > RECORD_MAX_FILE {
        return Err(too_large());
    }
    let bytes = std::fs::read(path).map_err(|e| (404u16, format!("read failed: {e}")))?;
    if bytes.len() as u64 > RECORD_MAX_FILE {
        return Err(too_large());
    }
    Ok(bytes)
}

async fn replay_bin() -> axum::response::Response {
    // 404 も text/plain + no-store で返す (ブラウザ側は本文をそのまま案内に使う)。
    let not_conf = || {
        axum::response::Response::builder()
            .status(404)
            .header("content-type", "text/plain; charset=utf-8")
            .header("cache-control", "no-store")
            .body(axum::body::Body::from(
                "replay record not configured (set VIEW_REPLAY)",
            ))
            .unwrap()
    };
    let path = REPLAY.get().and_then(|o| o.as_ref());
    let Some(path) = path else { return not_conf() };
    match read_record_file(path) {
        Ok(bytes) => axum::response::Response::builder()
            .status(200)
            .header("content-type", "application/octet-stream")
            // task 5069: 200 の記録本体も生テレメトリなので、`/capture.bin` と
            // 同様に共有キャッシュ / ブラウザに残さない (旧実装は 200 だけ
            // Cache-Control を落としていた)。404 / 413 も no-store。
            .header("cache-control", "no-store")
            .body(axum::body::Body::from(bytes))
            .unwrap(),
        Err((status, msg)) => axum::response::Response::builder()
            .status(status)
            .header("content-type", "text/plain; charset=utf-8")
            .header("cache-control", "no-store")
            .body(axum::body::Body::from(format!("replay record {msg}")))
            .unwrap(),
    }
}

/// キャプチャ応答の実体 (グローバルを見ないので単体で叩ける)。
/// 返り値は (status, content-type, body)。未設定・存在しない場合は 404 で短い
/// テキストを返す (ブラウザ側はこれを「キャプチャ無し」としてデモに落とす)。
fn capture_body(path: Option<&str>) -> (u16, &'static str, Vec<u8>) {
    let Some(path) = path else {
        return (
            404,
            "text/plain; charset=utf-8",
            b"capture not configured (set VIEW_CAPTURE)".to_vec(),
        );
    };
    // task 4864: 通常ファイル以外 / 上限超は読まずに断る (OOM / ハング防止)。
    match read_record_file(path) {
        Ok(bytes) => (200, "application/octet-stream", bytes),
        Err((status, msg)) => (
            status,
            "text/plain; charset=utf-8",
            format!("capture {msg}").into_bytes(),
        ),
    }
}

/// GET /capture.bin — `VIEW_CAPTURE` が指す連結フレーム列をそのまま返す。
/// 3D ビューワの `?replay=1` が fetch する (WS を開かずに実データを流し込む)。
async fn capture_bin() -> axum::response::Response {
    let path = CAPTURE.get().and_then(|o| o.as_deref());
    let (status, ctype, body) = capture_body(path);
    axum::response::Response::builder()
        .status(status)
        .header("content-type", ctype)
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(body))
        .unwrap()
}

/// トレース配信ディレクトリ (`GET /traces`, `GET /traces/<name>`)。
/// `VIEW_TRACE_DIR` で指定したディレクトリ直下の `*.jsonl` だけを配信する。
static TRACE_DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();

/// トレース 1 行の上限 (バイト)。壊れた/悪意ある入力でメモリを食わないための
/// ガード。1 MiB を超える行を含むファイルは配信しない。
const TRACE_MAX_LINE: usize = 1 << 20;

/// トレース 1 ファイルの上限 (バイト)。行長ガードは行ごとにしか効かないので、
/// 小さい行を大量に並べた巨大ファイルは丸ごとメモリに載ってしまう。読み出す前に
/// メタデータのサイズで弾き、読み出し後に伸びていた場合も同じ上限で断る。
const TRACE_MAX_FILE: u64 = 64 << 20;

/// 一覧に載せるトレース数の上限。数十万ファイルのディレクトリでも応答サイズと
/// ソート費用を抑える。名前順に並べた先頭 500 件だけを返すので、同じディレクトリ
/// なら常に同じ 500 件になる (readdir 順に依存しない)。
const TRACE_MAX_ENTRIES: usize = 500;

/// トレース名の上限 (バイト)。
const TRACE_NAME_MAX: usize = 128;

/// 配信してよいトレース名か。`Path<String>` はパーセントデコード済みなので、
/// `%2e%2e%2f` は `../` になってここに来る。許可するのは英数字と `_ - .` だけ
/// なので、`/` `\` NUL `%` 空白、絶対パス、`.`/`..`、ドットファイルはすべて落ちる。
fn valid_trace_name(name: &str) -> bool {
    if name.is_empty() || name.len() > TRACE_NAME_MAX {
        return false;
    }
    if name.starts_with('.') || name.contains("..") {
        return false;
    }
    name.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}

/// JSON エラー本文 (内部パスや OS のエラー文字列は載せない)。
fn trace_error(message: &str, kind: &str) -> Vec<u8> {
    format!("{{\"error\":{{\"message\":\"{message}\",\"type\":\"{kind}\"}}}}").into_bytes()
}

/// `GET /traces` の実体。ディレクトリ未設定は 404、空/不在は空一覧を返す
/// (空ディレクトリは正常系。列挙は `*.jsonl` の通常ファイルだけを名前順に、
/// 最大 [`TRACE_MAX_ENTRIES`] 件まで)。
fn trace_listing(dir: Option<&std::path::Path>) -> (u16, serde_json::Value) {
    let Some(dir) = dir else {
        return (
            404,
            serde_json::json!({
                "error": {
                    "message": "trace directory not configured (set VIEW_TRACE_DIR)",
                    "type": "not_found_error"
                }
            }),
        );
    };
    let mut entries: Vec<(String, u64)> = Vec::new();
    match std::fs::read_dir(dir) {
        Ok(rd) => {
            for ent in rd.flatten() {
                let is_file = ent.file_type().map(|t| t.is_file()).unwrap_or(false);
                if !is_file {
                    continue;
                }
                let name = match ent.file_name().to_str() {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                if !name.ends_with(".jsonl") || !valid_trace_name(&name) {
                    continue;
                }
                let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
                entries.push((name, size));
            }
        }
        Err(_) => {
            return (
                404,
                serde_json::json!({
                    "error": {
                        "message": "trace directory not available",
                        "type": "not_found_error"
                    }
                }),
            )
        }
    }
    entries.sort();
    // 上限を超える分は名前順の後ろを落とす (readdir 順ではなくソート後なので、
    // 同じディレクトリなら返る 500 件は常に同じ)。
    entries.truncate(TRACE_MAX_ENTRIES);
    let traces: Vec<serde_json::Value> = entries
        .iter()
        .map(|(name, size)| serde_json::json!({ "name": name, "size": size }))
        .collect();
    (200, serde_json::json!({ "traces": traces }))
}

/// `GET /traces/<name>` の実体。返り値は (status, content-type, body)。
///
/// 検証の順序: 名前 → 存在 → 実体がディレクトリ直下か → UTF-8 → 行長。
/// 名前は [`valid_trace_name`] で区切り文字を一切許さないうえ、canonicalize で
/// 親が配信ディレクトリと一致することを確かめる (シンボリックリンク経由の脱出も
/// 400 で断る)。壊れた末尾 (改行なし) はそのまま返し、ブラウザ側のパーサに委ねる。
fn trace_read(
    dir: Option<&std::path::Path>,
    name: &str,
) -> (u16, &'static str, Vec<u8>) {
    const JSON: &str = "application/json; charset=utf-8";
    const NDJSON: &str = "application/x-ndjson; charset=utf-8";
    let Some(dir) = dir else {
        return (
            404,
            JSON,
            trace_error(
                "trace directory not configured (set VIEW_TRACE_DIR)",
                "not_found_error",
            ),
        );
    };
    if !valid_trace_name(name) {
        return (400, JSON, trace_error("invalid trace name", "invalid_request_error"));
    }
    // 一覧 (`trace_listing`) が `*.jsonl` だけを出すのに合わせ、読み出しも同じ
    // 拡張子に限定する。非 jsonl は存在を探らせず「無い」として扱う (404)。
    if !name.ends_with(".jsonl") {
        return (404, JSON, trace_error("trace not found", "not_found_error"));
    }
    let Ok(dir_canon) = std::fs::canonicalize(dir) else {
        return (404, JSON, trace_error("trace not found", "not_found_error"));
    };
    let path = dir_canon.join(name);
    let Ok(file_canon) = std::fs::canonicalize(&path) else {
        return (404, JSON, trace_error("trace not found", "not_found_error"));
    };
    if file_canon.parent() != Some(dir_canon.as_path()) {
        return (400, JSON, trace_error("invalid trace name", "invalid_request_error"));
    }
    match std::fs::metadata(&file_canon) {
        Ok(m) if m.is_file() => {
            // 行長ガードは行ごとにしか効かない。小さい行を大量に並べた巨大
            // ファイルを丸ごと読まないよう、読み出す前に全体サイズで断る。
            if m.len() > TRACE_MAX_FILE {
                return (
                    413,
                    JSON,
                    trace_error("trace file exceeds 64 MiB limit", "invalid_request_error"),
                );
            }
        }
        _ => return (404, JSON, trace_error("trace not found", "not_found_error")),
    }
    let bytes = match std::fs::read(&file_canon) {
        Ok(b) => b,
        Err(_) => return (404, JSON, trace_error("trace not found", "not_found_error")),
    };
    // metadata と read の間に伸びた場合も同じ上限で断る。
    if bytes.len() as u64 > TRACE_MAX_FILE {
        return (
            413,
            JSON,
            trace_error("trace file exceeds 64 MiB limit", "invalid_request_error"),
        );
    }
    if std::str::from_utf8(&bytes).is_err() {
        return (
            400,
            JSON,
            trace_error("trace is not valid UTF-8", "invalid_request_error"),
        );
    }
    if bytes.split(|b| *b == b'\n').any(|line| line.len() > TRACE_MAX_LINE) {
        return (
            413,
            JSON,
            trace_error("trace line exceeds 1 MiB limit", "invalid_request_error"),
        );
    }
    (200, NDJSON, bytes)
}

/// GET /traces — 配信ディレクトリの `*.jsonl` 一覧 (名前とサイズ)。
async fn trace_list() -> axum::response::Response {
    let dir = TRACE_DIR.get().and_then(|o| o.as_deref());
    let (status, body) = trace_listing(dir);
    axum::response::Response::builder()
        .status(status)
        .header("content-type", "application/json; charset=utf-8")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap()
}

/// `GET /traces/<name>` — NDJSON トレースをそのまま返す (再生用)。
async fn trace_item(axum::extract::Path(name): axum::extract::Path<String>) -> axum::response::Response {
    let dir = TRACE_DIR.get().and_then(|o| o.as_deref());
    let (status, ctype, body) = trace_read(dir, &name);
    axum::response::Response::builder()
        .status(status)
        .header("content-type", ctype)
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(body))
        .unwrap()
}

async fn tokenizer_json() -> axum::response::Response {
    match TOKENIZER.get().and_then(|o| o.as_ref()) {
        Some(bytes) => axum::response::Response::builder()
            .status(200)
            .header("content-type", "application/json")
            // task 3086: 同梱内容はデプロイで変わるので再検証させる。
            .header("cache-control", "no-cache")
            .body(axum::body::Body::from(bytes.clone()))
            .unwrap(),
        None => axum::response::Response::builder()
            .status(404)
            .header("content-type", "text/plain; charset=utf-8")
            .header("cache-control", "no-store")
            .body(axum::body::Body::from(
                "tokenizer not configured (set VIEW_TOKENIZER)",
            ))
            .unwrap(),
    }
}

/// task 3164: `VIEW_UPSTREAM` の既定値。
const DEFAULT_UPSTREAM: &str = "ws://127.0.0.1:8080/v1/telemetry/ws";

/// task 3164: `VIEW_PORT` の既定値。
const DEFAULT_PORT: u16 = 8093;

/// task 3164: `--help` の本文。引数は環境変数より先に処理する。
const USAGE: &str = "\
denno-view - telemetry relay and live dashboard for denno

Usage:
  denno-view [--help] [--version]

Configuration is read from the environment:
  VIEW_UPSTREAM         upstream telemetry WebSocket (default ws://127.0.0.1:8080/v1/telemetry/ws)
  VIEW_PORT             listen port, 1-65535 (default 8093)
  VIEW_RECORD           append received frames to a file
  VIEW_REPLAY           record file served by GET /replay
  VIEW_CAPTURE          capture file served by GET /capture.bin
  VIEW_TRACE_DIR        directory of *.jsonl traces for GET /traces
  VIEW_TOKENIZER        tokenizer.json path for token text display
  VIEW_SSE_KEEPALIVE_MS SSE keepalive interval in ms (default 15000)
  VIEW_API_TIMEOUT_MS   upstream proxy timeout in ms, 0 = unlimited (default 10000)
  VIEW_PROXY_MAX_BODY   proxy request body limit in bytes, 0 = unlimited (default 8 MiB)
";

/// task 3164: `--help` / `--version` の本文を stdout へ書く。サーバー用の
/// ログは tracing (stderr) に集約し、stdout はこの 2 つの定型出力だけに使う。
fn write_stdout(text: &str) {
    use std::io::Write;
    let mut out = std::io::stdout();
    let _ = out.write_all(text.as_bytes());
    let _ = out.flush();
}

/// task 3164: 引数を検証する。`--help` / `--version` は 0 で、未知の引数は 2 で
/// 終了し、どちらもサーバーを起動しない。引数が無ければ何もしない。
fn handle_cli_args<I: IntoIterator<Item = String>>(args: I) {
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                write_stdout(USAGE);
                std::process::exit(0);
            }
            "-V" | "--version" => {
                write_stdout(&format!("denno-view {}\n", env!("CARGO_PKG_VERSION")));
                std::process::exit(0);
            }
            other => {
                tracing::error!("denno-view: unknown argument: {other}");
                tracing::error!("Try 'denno-view --help' for usage.");
                std::process::exit(2);
            }
        }
    }
}

/// task 3164: `VIEW_PORT` を厳格に読む。未設定は既定 8093。設定されているのに
/// u16 (1-65535) として読めない値は、黙って既定へ戻さず起動を拒否する
/// (旧挙動は typo した `VIEW_PORT` が 8093 を掴んだまま別プロセスと衝突した)。
fn parse_view_port(raw: Option<String>) -> Result<u16, String> {
    match raw {
        None => Ok(DEFAULT_PORT),
        Some(s) => match s.parse::<u16>() {
            Ok(p) if p != 0 => Ok(p),
            _ => Err(format!(
                "invalid VIEW_PORT {s:?} (expected an integer in 1-65535)"
            )),
        },
    }
}

/// task 3164: `VIEW_UPSTREAM` は `ws://` か `wss://` の絶対 URL だけを受け付ける。
/// 不正な値は起動時に拒否する (旧挙動は文字列置換だけで `http://` 等を受け入れ、
/// 中継タスクが永久に再接続を繰り返していた)。
fn validate_upstream(raw: String) -> Result<String, String> {
    let rest = raw
        .strip_prefix("ws://")
        .or_else(|| raw.strip_prefix("wss://"));
    let Some(rest) = rest else {
        return Err(format!(
            "invalid VIEW_UPSTREAM {raw:?} (expected a ws:// or wss:// URL)"
        ));
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = authority.rsplit_once(':').map_or(authority, |(h, _)| h);
    if authority.is_empty()
        || host.is_empty()
        || authority.starts_with(':')
        || rest.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(format!("invalid VIEW_UPSTREAM {raw:?} (missing host)"));
    }
    Ok(raw)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // task 3164: 起動診断は stderr に出す (stdout は --help / --version 専用)。
    // 引数の検証より先に初期化し、致命的な設定エラーも同じ経路で報告する。
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    handle_cli_args(std::env::args().skip(1));

    let upstream = match std::env::var("VIEW_UPSTREAM") {
        Ok(raw) => match validate_upstream(raw) {
            Ok(u) => u,
            Err(msg) => {
                tracing::error!("{msg}");
                std::process::exit(2);
            }
        },
        Err(_) => DEFAULT_UPSTREAM.to_string(),
    };
    let port = match parse_view_port(std::env::var("VIEW_PORT").ok()) {
        Ok(p) => p,
        Err(msg) => {
            tracing::error!("{msg}");
            std::process::exit(2);
        }
    };
    let record = std::env::var("VIEW_RECORD").ok();

    // task 2764: SSE の keepalive 間隔 (ms)。不正値は既定値のまま。
    let sse_keepalive_ms: u64 = std::env::var("VIEW_SSE_KEEPALIVE_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(SSE_KEEPALIVE_DEFAULT_MS);
    let _ = SSE_KEEPALIVE_MS.set(sse_keepalive_ms);

    // tokenizer.json を起動時に一読 (数 MB 程度。無指定/読込失敗時は配信しない)
    let tok_path = std::env::var("VIEW_TOKENIZER").ok();
    let tok_bytes = tok_path.and_then(|p| match std::fs::read(&p) {
        Ok(b) => {
            tracing::info!("tokenizer.json loaded from {} ({} bytes)", p, b.len());
            Some(axum::body::Bytes::from(b))
        }
        Err(e) => {
            tracing::warn!("tokenizer.json read failed ({}): {e} — token text display disabled", p);
            None
        }
    });
    let _ = TOKENIZER.set(tok_bytes);

    // リプレイ記録のパスを保持 (実体はリクエスト毎に読み込む)
    let replay_path = std::env::var("VIEW_REPLAY").ok();
    if let Some(p) = &replay_path {
        tracing::info!("replay record path: {p}");
    }
    let _ = REPLAY.set(replay_path);

    // キャプチャ配信のパスを保持 (実体はリクエスト毎に読み込む)
    let capture_path = std::env::var("VIEW_CAPTURE").ok();
    if let Some(p) = &capture_path {
        tracing::info!("capture file path: {p}");
    }
    let _ = CAPTURE.set(capture_path);

    // トレース配信ディレクトリ (一覧 / 再生)。未設定なら /traces は 404。
    let trace_dir = std::env::var("VIEW_TRACE_DIR")
        .ok()
        .map(std::path::PathBuf::from);
    if let Some(p) = &trace_dir {
        tracing::info!("trace directory: {}", p.display());
    }
    let _ = TRACE_DIR.set(trace_dir);

    let (tx, _) = broadcast::channel::<Vec<u8>>(1024);
    let bcast: Bcast = Arc::new(tx);
    // チャットプロキシ先: ws://host:port/v1/telemetry/ws → http://host:port
    let api = {
        let s = upstream
            .replace("ws://", "http://")
            .replace("wss://", "https://");
        match s.find("/v1/") {
            Some(i) => s[..i].to_string(),
            None => s.trim_end_matches('/').to_string(),
        }
    };
    tracing::info!("chat proxy target: {}/v1/messages", api);
    // task 2651: 上流が黙り込んだときのヘッダ・本文待ち上限。既定 10 秒、
    // VIEW_API_TIMEOUT_MS=0 で無期限 (旧挙動に戻せる)。
    let api_timeout_ms: u64 = std::env::var("VIEW_API_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000);
    let api_timeout =
        (api_timeout_ms > 0).then(|| std::time::Duration::from_millis(api_timeout_ms));
    // task 3081: プロキシ (/api/*, /chat) の要求本文の上限 (バイト)。既定 8 MiB。
    // VIEW_PROXY_MAX_BODY=0 で無制限 (旧挙動に戻せる)。
    let body_limit: usize = std::env::var("VIEW_PROXY_MAX_BODY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(PROXY_BODY_LIMIT_DEFAULT);
    let app = AppState {
        bcast: bcast.clone(),
        srv: Arc::new(std::sync::RwLock::new(None)),
        kv: Arc::new(std::sync::RwLock::new(None)),
        api: Arc::new(api),
        http: proxy_client(),
        api_timeout,
        body_limit,
    };

    // 上流接続 (再試行付き) → broadcast へ流す pump
    {
        let bcast = bcast.clone();
        let upstream = upstream.clone();
        let record = record.clone();
        let srv = app.srv.clone();
        let kv = app.kv.clone();
        tokio::spawn(async move {
            pump_upstream(upstream, bcast, record, srv, kv).await;
        });
    }

    // 受信統計の定期ログ
    tokio::spawn(async move {
        let mut last = 0u64;
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            let f = FRAMES.load(Ordering::Relaxed);
            let b = BYTES.load(Ordering::Relaxed);
            if f != last {
                tracing::info!("frames: {} ({} bytes), rate: {}/s", f, b, (f - last) / 5);
                last = f;
            }
        }
    });

    let app = build_router(app);
    let addr = format!("0.0.0.0:{port}");
    tracing::info!("denno-view listening on http://{} (upstream: {})", addr, upstream);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

/// 全応答に付ける CSP (task 2111 / task 3161)。同梱アセット (`'self'`) だけを
/// 許可し、外部ホスト・ワイルドカード・eval を使わない。
///
/// task 3161: 4 ページのインライン `<script>` は重複を除いて 8 種しかないので、
/// `script-src` から `'unsafe-inline'` を外し、各ブロックの SHA-256 ハッシュで
/// 個別に許可する。ハッシュは開始タグと終了タグの間の生バイト列 (UTF-8) に
/// 対する SHA-256 の base64 で、ブラウザが計算する値と同じ。
/// ページの JS を書き換えたらこの一覧も更新すること
/// (`tests/view_csp_assets_3161.rs` が配信バイト列から再計算して一致を強制する)。
/// 一方 `style-src` はインライン属性 (`style="..."`) を多用しているため
/// `'unsafe-inline'` のまま。属性はハッシュで許可できず `'unsafe-hashes'` が
/// 要るので、ここだけは緩める。
/// fetch / WebSocket は default-src 'self' (同一ホスト・同一ポート) で賄う。
/// 注: 既存の 405 検査が「ヘッダ値にメソッド名 (CONNECT) が反射していないか」を
/// 部分一致で見るため、connect-src は明示しない (default-src で足りる)。
const CSP_POLICY: &str = "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; \
     object-src 'none'; script-src 'self' \
     'sha256-Nhb19X1reCLOO/jEJYHmShGmrjiFimzLznbm6NzYyHY=' \
     'sha256-yfXZ5JFbUKsfFClv9BZxK2Lxh4q19X+nHH1nE1/E22c=' \
     'sha256-Z9jCzNCuwOK7f3Ke6YIGC8Yi9x36E8CArsTJzZX9dUU=' \
     'sha256-fupO30f08BjaQfHk2UTt2wN3GUriJu1qaRV/FecJKeg=' \
     'sha256-lwS2ILbKjyniafdrJkuBGDaADizKDsLbUP7n/Jg/efo=' \
     'sha256-rU/AN4Fb9XkFBhCExGeTkkeMGqt7JjnWM1mhZUNXZJU=' \
     'sha256-Ta8ysFEnq9i7+bYPcCivrhpvcvZNp8wuSwwj1E0hnaE=' \
     'sha256-yWuRUXNdH7KPm77QXSxtplK+NuDRMeuHAZHPfb5H7G8='; \
     style-src 'self' 'unsafe-inline'; \
     img-src 'self' data: blob:; font-src 'self'; form-action 'self'";

/// task 3084: 全応答に付ける Referrer-Policy。参照元 URL (クエリ・パスを含む) を
/// 外部へ一切送らない。ビューは同一オリジンのアセットしか読まないので
/// `no-referrer` で困らない。
const REFERRER_POLICY: &str = "no-referrer";

/// 全応答 (200 / 404 / 405 / 400 / 502 を含む) に共通のセキュリティヘッダを足す。
/// Router の外側に掛けるので、axum が自前で作る 404 / 405 にも付く。
///
/// task 3086: エラー応答 (status >= 400) でハンドラが Cache-Control を明示して
/// いない場合は `no-store` を補う。Cache-Control の無い 404 / 405 はブラウザに
/// ヒューリスティックにキャッシュされ得るため、一度 404 になった資産が後から
/// 追加されても見えないことがある。成功応答のキャッシュ方針は各ハンドラが決める。
async fn security_headers(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let mut res = next.run(req).await;
    if res.status().as_u16() >= 400 && !res.headers().contains_key("cache-control") {
        res.headers_mut().insert(
            "cache-control",
            axum::http::HeaderValue::from_static("no-store"),
        );
    }
    let headers = res.headers_mut();
    headers.insert(
        "content-security-policy",
        axum::http::HeaderValue::from_static(CSP_POLICY),
    );
    headers.insert(
        "x-content-type-options",
        axum::http::HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        "referrer-policy",
        axum::http::HeaderValue::from_static(REFERRER_POLICY),
    );
    res
}

/// ルート一式。テストからも組めるように main の外に出す
/// (Router を作るのに AppState=上流接続は要らない)。
fn build_router(app: AppState) -> Router {
    Router::new()
        .route("/", get(dashboard))
        .route("/status", get(status_json))
        .route("/healthz", get(healthz))
        .route("/2d", get(dashboard2d))
        .route("/3d", get(dashboard3d))
        // task 6001: Brain-Probe 尋問ゲーム (/game) とその純ロジック / 画面足場。
        .route("/game", get(game_page))
        .route("/brain_map.mjs", get(brain_map_mjs))
        // task 6009: 生体軟組織の粘弾性ゆれ (viscoelastic "burun") 物理。
        .route("/brain_physics.mjs", get(brain_physics_mjs))
        // task 6008: 11 個の Sculta 3D パーツと 6 機能領域の対訳ガイド (DOM 非依存)。
        .route("/brain_anatomy_guide.mjs", get(brain_anatomy_guide_mjs))
        .route("/game_engine.mjs", get(game_engine_mjs))
        .route("/game_scene.mjs", get(game_scene_mjs))
        // task 6003: ライブ LLM ブリッジ (shape 検出 / intervene / steer / SSE / WS パルス)。
        .route("/game_live.mjs", get(game_live_mjs))
        // task 6004: EEG / カスタムステージ / 剖検 / ランクと手続き型 SFX。
        .route("/game_progression.mjs", get(game_progression_mjs))
        .route("/game_audio.mjs", get(game_audio_mjs))
        // Sculta 3D 脳モデル (.glb) とゼロ依存バイナリ glTF ローダー。
        .route("/glb_loader.mjs", get(glb_loader_mjs))
        .route("/assets/brain_sculta.glb", get(brain_sculta_glb))
        .route("/frames.mjs", get(frames_mjs))
        .route("/view2d.mjs", get(view2d_mjs))
        .route("/arch2d.mjs", get(arch2d_mjs))
        .route("/nodes2d.mjs", get(nodes2d_mjs))
        .route("/hud2d.mjs", get(hud2d_mjs))
        .route("/dash.mjs", get(dash_mjs))
        .route("/keys3d.mjs", get(keys3d_mjs))
        .route("/vendor/*path", get(vendor))
        .route("/ws", get(view_ws))
        // task 2764: SSE でテレメトリを配信 (WS を使えないクライアント向け)
        .route("/events", get(sse_events))
        .route("/tokenizer.json", get(tokenizer_json))
        .route("/replay", get(replay_bin))
        .route("/capture.bin", get(capture_bin))
        // task 2709: VIEW_TRACE_DIR 配下の NDJSON トレースの一覧と再生
        .route("/traces", get(trace_list))
        .route("/traces/*path", get(trace_item))
        .route("/code/src", get(code_src))
        .route("/chat", get(chat_page).post(chat_proxy))
        .route("/chat.mjs", get(chat_mjs))
        // task 1106: 再接続バックオフと接続状態 (3 画面が共有する純ロジック)
        .route("/reconnect.mjs", get(reconnect_mjs))
        .route("/v1/limits", get(limits_proxy))
        .route("/api/*path", axum::routing::any(api_proxy))
        // task 2111: 全応答 (HTML / JS / 404 / 405 / 502 を含む) に CSP と
        // nosniff を一律で付ける。
        .layer(axum::middleware::from_fn(security_headers))
        .with_state(app)
}

/// `/api/...` の転送先 URL。上流 base の末尾スラッシュと path の先頭スラッシュを
/// 二重にしない。query はそのまま付ける。
fn api_url(base: &str, path: &str, query: Option<&str>) -> String {
    let base = base.trim_end_matches('/');
    let p = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    };
    match query {
        Some(q) if !q.is_empty() => format!("{base}{p}?{q}"),
        _ => format!("{base}{p}"),
    }
}

/// task 3894: パスにドットセグメント (`%2e` を含む) が無いか。
///
/// WHATWG URL (`reqwest::Url`) は `.` / `..` だけでなく `%2e%2e` も
/// ドットセグメントとして畳む。そのため `/api/v1/%2e%2e/secret` を素通しすると
/// 上流へは `/secret` が届き、`/api` のマウント範囲の外へ抜けられる。生の
/// セグメントをパーセントデコードし、`.` / `..` だけの断片 (デコード後に
/// `/` `\` で割ったもの) が現れたら拒否する。`%2F` を含む通常のファイル名
/// (`a%2Fb`) はそのまま通す。
///
/// raw の `\` も URL パーサでは区切りになるので拒否する。
fn path_has_dot_segment(path: &str) -> bool {
    for seg in path.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg.contains('\\') {
            return true;
        }
        let b = seg.as_bytes();
        let mut decoded = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' && i + 2 < b.len() {
                let hi = (b[i + 1] as char).to_digit(16);
                let lo = (b[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    decoded.push((h * 16 + l) as u8);
                    i += 3;
                    continue;
                }
            }
            decoded.push(b[i]);
            i += 1;
        }
        for part in decoded.split(|c| *c == b'/' || *c == b'\\') {
            if part == b"." || part == b".." {
                return true;
            }
        }
    }
    false
}

/// `%xx` の並びが壊れていないか。ブラウザ (や素の HTTP クライアント) は
/// `?x=%zz` のような不正なパーセント列をそのまま送ってくる。上流 URL に
/// 載せると reqwest が組み立てに失敗し、502「upstream unreachable」という
/// 誤った原因で内部 URL まで本文に漏れるので、手前で 400 にする。
fn valid_percent_encoding(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            if i + 2 >= b.len()
                || !b[i + 1].is_ascii_hexdigit()
                || !b[i + 2].is_ascii_hexdigit()
            {
                return false;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    true
}

/// 400 の JSON (上流 URL などの内部情報を含めない)。
fn bad_request(message: &str) -> axum::response::Response {
    axum::response::Response::builder()
        .status(400)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(format!(
            "{{\"error\":{{\"message\":\"{message}\",\"type\":\"invalid_request_error\"}}}}"
        )))
        .unwrap()
}

/// 504 の JSON (task 2651)。上流の宛先・待ち時間などの内部情報を含めない。
fn gateway_timeout() -> axum::response::Response {
    axum::response::Response::builder()
        .status(504)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(
            "{\"error\":{\"message\":\"upstream timeout\",\"type\":\"api_error\"}}",
        ))
        .unwrap()
}

/// 上流プロキシ用の HTTP クライアント (task 2651)。上流のリダイレクトは
/// 追わない — 302 は status だけ中継し、Location は落とす。上流の応答に
/// 従ってプロキシが別ホストへリクエストを出す経路を作らない。
fn proxy_client() -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("build reqwest client")
}

/// task 3081: プロキシが受け取る要求本文の既定上限 (8 MiB)。
/// axum の既定 2 MiB は長いプロンプトを切り、413 も JSON でないため自前に持つ。
const PROXY_BODY_LIMIT_DEFAULT: usize = 8 * 1024 * 1024;

/// task 3081: `/api/*` で上流へ中継してよいメソッド。上流 REST が実際に使う
/// 7 種だけを通す。TRACE / CONNECT や拡張メソッドは手前で 405 に落とし、
/// 中継プロキシを任意メソッドの反射器にしない (メソッド名は大文字小文字を
/// 区別する — RFC 9110 のメソッドは case-sensitive)。
const PROXY_ALLOWED_METHODS: [&str; 7] = [
    "GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS",
];
/// 上の allowlist を `Allow` ヘッダの形にしたもの。
const PROXY_ALLOW: &str = "GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS";

fn api_method_allowed(method: &axum::http::Method) -> bool {
    PROXY_ALLOWED_METHODS.iter().any(|m| method.as_str() == *m)
}

/// task 3081: 上流へ渡す要求ヘッダは allowlist の 1 本だけ。他のヘッダは
/// 転送しない (ブラウザの Cookie / Authorization / ホップ単位ヘッダを
/// 上流へ流さない)。
const FORWARD_REQUEST_HEADERS: [&str; 1] = ["content-type"];

/// task 3081: 中継してはいけないホップ単位ヘッダ (RFC 9110 §7.6.1)。
/// 上流が返しても、こちらが受けても、次のホップへ持ち越さない。
fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-connection"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

/// 405 の JSON ではない空本文応答 (axum 既定の 405 と同じ形)。
fn method_not_allowed(allow: &'static str) -> axum::response::Response {
    axum::response::Response::builder()
        .status(405)
        .header("allow", allow)
        .header("cache-control", "no-store")
        .body(axum::body::Body::empty())
        .unwrap()
}

/// 413 の JSON (上流 URL などの内部情報を含めない)。
fn payload_too_large() -> axum::response::Response {
    axum::response::Response::builder()
        .status(413)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(
            "{\"error\":{\"message\":\"request body too large\",\"type\":\"invalid_request_error\"}}",
        ))
        .unwrap()
}

/// task 3081: 本文を上限つきで読む。`Content-Length` が上限を超えていれば
/// 読まずに 413。宣言より実体が長い場合も `to_bytes` の上限で 413 にする。
async fn read_proxy_body(
    headers: &axum::http::HeaderMap,
    body: axum::body::Body,
    limit: usize,
) -> Result<axum::body::Bytes, axum::response::Response> {
    if limit > 0 {
        if let Some(len) = headers
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            if len > limit as u64 {
                return Err(payload_too_large());
            }
        }
    }
    let cap = if limit == 0 { usize::MAX } else { limit };
    match axum::body::to_bytes(body, cap).await {
        Ok(b) => Ok(b),
        // 上限超過は http_body_util::LengthLimitError が "length limit exceeded"
        // を返す。それ以外はクライアント側の切断などなので 400 にする。
        Err(e) if e.to_string().contains("length limit") => Err(payload_too_large()),
        Err(_) => Err(bad_request("invalid request body")),
    }
}

/// ANY /api/* — 上流 (8098) の REST API をそのまま中継する。
/// `/api/v1/model/shape` → `{api}/v1/model/shape`。GET / POST / DELETE の
/// ステータスと本文を素通しする (ビューワは 404 を見てモックに落ちる)。
async fn api_proxy(
    axum::extract::State(app): axum::extract::State<AppState>,
    method: axum::http::Method,
    uri: axum::extract::OriginalUri,
    headers: axum::http::HeaderMap,
    body: axum::body::Body,
) -> axum::response::Response {
    // task 3081: TRACE / CONNECT / 拡張メソッドは上流へ流さない。
    if !api_method_allowed(&method) {
        return method_not_allowed(PROXY_ALLOW);
    }
    let path = uri.path().strip_prefix("/api").unwrap_or(uri.path());
    // 壊れたパーセント列は上流へ流す前に 400 (内部 URL を本文に漏らさない)。
    if !valid_percent_encoding(path) || !valid_percent_encoding(uri.query().unwrap_or("")) {
        return bad_request("invalid request target");
    }
    // task 3894: `.` / `..` (および `%2e` 形) は URL 正規化で畳まれ、`/api`
    // のマウント範囲の外へ抜ける。上流 URL を組む前に 400 で断る。
    if path_has_dot_segment(path) {
        return bad_request("invalid request target");
    }
    // task 3081: 本文は上限つきで読む (超過は 413、上流へは送らない)。
    let body = match read_proxy_body(&headers, body, app.body_limit).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let url = api_url(&app.api, path, uri.query());
    let rmethod = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut req = app.http.request(rmethod.clone(), &url);
    // task 3081: 転送する要求ヘッダは allowlist だけ。ホップ単位ヘッダは
    // 仮に allowlist に入っても渡さない (多層防御)。
    let mut forwarded_ct = false;
    for name in FORWARD_REQUEST_HEADERS {
        if is_hop_by_hop(name) {
            continue;
        }
        if let Some(v) = headers.get(name).and_then(|v| v.to_str().ok()) {
            req = req.header(name, v);
            forwarded_ct |= name == "content-type";
        }
    }
    if !forwarded_ct && rmethod == reqwest::Method::POST {
        req = req.header("content-type", "application/json");
    }
    if !body.is_empty() {
        req = req.body(body);
    }
    // task 2651: 上流のヘッダと本文を待つ上限。上流が接続だけして黙り込んだ
    // 場合に 504 を返し、ブラウザを無限待ちにしない。VIEW_API_TIMEOUT_MS=0 で
    // 無期限 (旧挙動)。
    let exchange = async {
        let resp = req.send().await?;
        let status = axum::http::StatusCode::from_u16(resp.status().as_u16())
            .unwrap_or(axum::http::StatusCode::BAD_GATEWAY);
        let ctype = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        let bytes = resp.bytes().await?;
        Ok::<_, reqwest::Error>((status, ctype, bytes))
    };
    let outcome = match app.api_timeout {
        Some(limit) => match tokio::time::timeout(limit, exchange).await {
            Ok(r) => r,
            Err(_) => {
                tracing::warn!("api proxy upstream timed out after {:?}", limit);
                return gateway_timeout();
            }
        },
        None => exchange.await,
    };
    let (status, ctype, bytes) = match outcome {
        Ok(v) => v,
        Err(e) => {
            // task 2111: reqwest の Display は宛先 URL (内部ホスト名:ポート) を
            // 含む。ログにだけ残し、クライアントへは宛先を出さない。
            tracing::warn!("api proxy upstream request failed: {e}");
            if e.is_timeout() {
                return gateway_timeout();
            }
            return axum::response::Response::builder()
                .status(502)
                .header("content-type", "application/json")
                .header("cache-control", "no-store")
                .body(axum::body::Body::from(
                    "{\"error\":{\"message\":\"upstream unreachable\",\"type\":\"api_error\"}}",
                ))
                .unwrap();
        }
    };
    axum::response::Response::builder()
        .status(status)
        .header("content-type", ctype)
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(bytes))
        .unwrap()
}

/// 上流 denno サーバーへ接続してフレームを broadcast に流す。
/// 切断されたら 2 秒間隔で再接続する (denno の再起動に追従)。
async fn pump_upstream(
    url: String,
    bcast: Bcast,
    record: Option<String>,
    srv_snap: Snap,
    kv_snap: Snap,
) {
    let mut record_file = record.and_then(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .ok()
            .map(std::io::BufWriter::new)
    });
    // Gap ログの間引き (洪水時にログが爆発しないよう 1 秒に 1 回にまとめる)
    let mut gap_pending: u32 = 0;
    let mut last_gap_log = std::time::Instant::now();
    // task 2421: 壊れた上流フレーム (magic 不一致・未知 kind・切り詰め) は
    // broadcast / 記録へ流さない。1 秒に 1 回へ間引いて件数だけログる
    // (壊れたフレームの洪水でログとブラウザのデコーダを叩かない)。
    let mut bad_pending: u32 = 0;
    let mut last_bad_log = std::time::Instant::now();
    loop {
        tracing::info!("connecting upstream: {} ...", url);
        match tokio_tungstenite::connect_async(&url).await {
            Ok((ws, _)) => {
                tracing::info!("upstream connected");
                UPSTREAM_CONNECTED.store(true, Ordering::Relaxed);
                let (_, mut read) = ws.split();
                while let Some(msg) = read.next().await {
                    match msg {
                        Ok(tokio_tungstenite::tungstenite::Message::Binary(bin)) => {
                            FRAMES.fetch_add(1, Ordering::Relaxed);
                            BYTES.fetch_add(bin.len() as u64, Ordering::Relaxed);
                            LAST_FRAME_UNIX_MS.store(now_unix_ms(), Ordering::Relaxed);
                            // ServerInfo / SessionAdmit / SessionDone / Gap はログにも出す
                            let valid = match Frame::decode(&bin) {
                                Ok(f) => {
                                    match &f {
                                        Frame::ServerInfo { model, quant, slots, context, layers, .. } => {
                                            *write_recover(&srv_snap) = Some(bin.clone());
                                            tracing::info!(
                                                "server: {} (quant={}, slots={}, ctx={}, layers={})",
                                                model, quant, slots, context, layers
                                            );
                                        }
                                        Frame::SessionAdmit { session, slot, prompt_tokens } => {
                                            tracing::info!(
                                                "session {} admit (slot {}, prompt {} tok)",
                                                session, slot, prompt_tokens
                                            );
                                        }
                                        Frame::SessionDone { session, reason, output_tokens } => {
                                            tracing::info!(
                                                "session {} done (reason {}, {} tok)",
                                                session, reason, output_tokens
                                            );
                                        }
                                        Frame::KvUsage { .. } => {
                                            *write_recover(&kv_snap) = Some(bin.clone());
                                        }
                                        Frame::Gap { lost } => {
                                            gap_pending += *lost;
                                            if last_gap_log.elapsed()
                                                >= std::time::Duration::from_secs(1)
                                            {
                                                tracing::warn!(
                                                    "gap: {} frames lost in last {}s",
                                                    gap_pending,
                                                    last_gap_log.elapsed().as_secs().max(1)
                                                );
                                                gap_pending = 0;
                                                last_gap_log = std::time::Instant::now();
                                            }
                                        }
                                        _ => {}
                                    }
                                    true
                                }
                                Err(_) => {
                                    // task 2421: 壊れたフレームは broadcast / 記録へ
                                    // 流さない (ブラウザのデコーダと記録の整合を守る)。
                                    // 洪水時もログは 1 秒 1 回に間引く。
                                    bad_pending += 1;
                                    if last_bad_log.elapsed() >= std::time::Duration::from_secs(1) {
                                        tracing::warn!(
                                            "dropped {} malformed upstream frames in last {}s",
                                            bad_pending,
                                            last_bad_log.elapsed().as_secs().max(1)
                                        );
                                        bad_pending = 0;
                                        last_bad_log = std::time::Instant::now();
                                    }
                                    false
                                }
                            };
                            if !valid {
                                continue;
                            }
                            if let Some(f) = record_file.as_mut() {
                                use std::io::Write;
                                let len = bin.len() as u32;
                                let _ = f.write_all(&len.to_le_bytes());
                                let _ = f.write_all(&bin);
                            }
                            let _ = bcast.send(bin);
                        }
                        Ok(_) => {} // Ping/Pong はライブラリに任せる
                        Err(e) => {
                            tracing::warn!("upstream error: {e}");
                            break;
                        }
                    }
                }
                tracing::warn!("upstream disconnected, retrying in 2s ...");
                UPSTREAM_CONNECTED.store(false, Ordering::Relaxed);
            }
            Err(e) => {
                UPSTREAM_CONNECTED.store(false, Ordering::Relaxed);
                tracing::warn!("connect failed: {e} (retrying in 2s)");
            }
        }
        tokio::time::sleep(upstream_reconnect_delay()).await;
    }
}

/// 上流 WS の再接続バックオフ (既定 2000 ms)。
///
/// task 3579: 再接続の実時間をテストから短くできるようにする
/// (`VIEW_UPSTREAM_RECONNECT_MS`)。既定は従来どおり 2 秒。
fn upstream_reconnect_delay() -> std::time::Duration {
    let ms = std::env::var("VIEW_UPSTREAM_RECONNECT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .unwrap_or(2000);
    std::time::Duration::from_millis(ms)
}

/// POST /chat — ブラウザのチャットを上流 denno の /v1/messages へ中継する。
/// ボディは Anthropic Messages 形式の JSON をそのまま転送し、応答 (JSON/SSE) を
/// ステータス込みで素通しする。テレメトリは通常経路で流れるのでアニメーションが連動する。
async fn chat_proxy(
    axum::extract::State(app): axum::extract::State<AppState>,
    headers: axum::http::HeaderMap,
    body: axum::body::Body,
) -> axum::response::Response {
    // task 3081: 本文は上限つきで読む (超過は 413、上流へは送らない)。
    let body = match read_proxy_body(&headers, body, app.body_limit).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let url = format!("{}/v1/messages", app.api);
    let send = app
        .http
        .post(&url)
        .header("content-type", "application/json")
        .body(body)
        .send();
    // task 2816: 上流が接続だけして黙り込んだとき、応答ヘッダ待ちでブラウザを
    // 無限に待たせない。ここで上限を掛けるのは「送信 + 応答ヘッダ受信」までで、
    // 本文 (SSE) のストリームは対象外 — 長い生成を打ち切らない。
    // VIEW_API_TIMEOUT_MS=0 で無期限 (旧挙動)。
    let sent = match app.api_timeout {
        Some(limit) => match tokio::time::timeout(limit, send).await {
            Ok(r) => r,
            Err(_) => {
                tracing::warn!("chat proxy upstream timed out after {:?}", limit);
                return gateway_timeout();
            }
        },
        None => send.await,
    };
    let resp = match sent {
        Ok(r) => r,
        Err(e) => {
            // task 2111: 宛先 URL はログだけに残し、502 本文には出さない。
            tracing::warn!("chat proxy upstream request failed: {e}");
            if e.is_timeout() {
                return gateway_timeout();
            }
            return axum::response::Response::builder()
                .status(502)
                .header("content-type", "application/json")
                .header("cache-control", "no-store")
                .body(axum::body::Body::from(
                    "{\"error\":{\"message\":\"upstream unreachable\",\"type\":\"api_error\"}}",
                ))
                .unwrap();
        }
    };
    let status = axum::http::StatusCode::from_u16(resp.status().as_u16()).unwrap_or_else(|_| {
        axum::http::StatusCode::INTERNAL_SERVER_ERROR
    });
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    // SSE をそのまま流す (チャンクを待たずにブラウザへ届ける)。
    // 途中で切れたときに備えて、ストリームのエラーは 1 フレームのイベントにして流す。
    let stream = futures_util::StreamExt::map(resp.bytes_stream(), |chunk| match chunk {
        Ok(b) => Ok::<_, std::io::Error>(b),
        Err(e) => {
            // task 2111: 転送エラーの詳細 (宛先を含み得る) はログだけに残す。
            tracing::warn!("chat proxy upstream stream error: {e}");
            Ok(axum::body::Bytes::from(
                "\nevent: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"upstream read error\"}}\n\n",
            ))
        }
    });
    axum::response::Response::builder()
        .status(status)
        .header("content-type", ctype)
        .header("cache-control", "no-cache")
        .header("x-accel-buffering", "no")
        .body(axum::body::Body::from_stream(stream))
        .unwrap()
}

/// task 3086: HTML ページは `no-cache` (毎回再検証) で配る。同梱 .mjs と
/// 同じ方針に揃え、ページだけがヒューリスティックにキャッシュされて
/// 新しい .mjs と世代の食い違う組み合わせになるのを防ぐ。
fn html_page(src: &'static str) -> axum::response::Response {
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/html; charset=utf-8")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(src))
        .unwrap()
}

async fn dashboard() -> axum::response::Response {
    html_page(include_str!("index.html"))
}

/// GET /v1/limits — 上流 serve-flash の生成上限を中継する。
/// 上流に繋がらないときはクライアント側の既定と同じ 4096 を返す。
async fn limits_proxy(
    axum::extract::State(app): axum::extract::State<AppState>,
) -> axum::response::Response {
    let url = format!("{}/v1/limits", app.api);
    let fallback =
        "{\"max_tokens_default\":4096,\"max_tokens_limit\":4096,\"max_context_tokens\":65536}";
    // task 2651: 上流が黙り込んでもフォールバックを返す (UI を無限待ちにしない)。
    let fetch = async {
        match app.http.get(&url).send().await {
            Ok(r) if r.status().is_success() => r.text().await.ok(),
            _ => None,
        }
    };
    let fetched = match app.api_timeout {
        Some(limit) => match tokio::time::timeout(limit, fetch).await {
            Ok(v) => v,
            Err(_) => {
                tracing::warn!("limits proxy upstream timed out after {:?}", limit);
                None
            }
        },
        None => fetch.await,
    };
    let body = fetched.unwrap_or_else(|| fallback.to_string());
    axum::response::Response::builder()
        .status(axum::http::StatusCode::OK)
        .header("content-type", "application/json")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(body))
        .unwrap()
}

/// GET /3d — three.js の 3D ビューア (層の箱 = ニューロン、活性化で発光)。
async fn dashboard3d() -> axum::response::Response {
    html_page(include_str!("index3d.html"))
}

/// GET /2d — 層マップ + チャット + 介入/ステアリング操作の 2D ビューワ。
async fn dashboard2d() -> axum::response::Response {
    html_page(include_str!("index2d.html"))
}

/// GET /game — Brain-Probe 尋問ゲーム (task 6001)。DOM 側の配線は
/// `/game_scene.mjs` が行い、HTML にはインライン script を置かない。
async fn game_page() -> axum::response::Response {
    html_page(include_str!("game.html"))
}

/// GET /brain_map.mjs — 3D 脳マップ・針の交差・介入ペイロード生成 (DOM 非依存)。
async fn brain_map_mjs() -> axum::response::Response {
    js_response(include_str!("brain_map.mjs"))
}

/// GET /brain_physics.mjs — 脳全体の粘弾性ゆれと表面進行波 (task 6009)。
/// DOM / Three.js 非依存の純物理モジュール。`/game` の render loop が読む。
async fn brain_physics_mjs() -> axum::response::Response {
    js_response(include_str!("brain_physics.mjs"))
}

/// GET /brain_anatomy_guide.mjs — 3D 脳の各形状と LLM 機能の対訳ガイド (task 6008)。
/// DOM / Three.js 非依存の純データ + 純関数。`/game` のホバー解説と構造ガイドが読む。
async fn brain_anatomy_guide_mjs() -> axum::response::Response {
    js_response(include_str!("brain_anatomy_guide.mjs"))
}

/// GET /game_engine.mjs — ステージ定義と状態遷移 / Mock Subject (DOM 非依存)。
async fn game_engine_mjs() -> axum::response::Response {
    js_response(include_str!("game_engine.mjs"))
}

/// GET /game_scene.mjs — 3D 脳と針の画面 (task 6002)。
async fn game_scene_mjs() -> axum::response::Response {
    js_response(include_str!("game_scene.mjs"))
}

/// GET /game_live.mjs — ライブ LLM ブリッジ (task 6003)。DOM 非依存。
async fn game_live_mjs() -> axum::response::Response {
    js_response(include_str!("game_live.mjs"))
}

/// GET /game_progression.mjs — EEG / カスタムステージ / 剖検 / ランク (task 6004)。
async fn game_progression_mjs() -> axum::response::Response {
    js_response(include_str!("game_progression.mjs"))
}

/// GET /game_audio.mjs — 手続き型 Web Audio SFX (task 6004)。
async fn game_audio_mjs() -> axum::response::Response {
    js_response(include_str!("game_audio.mjs"))
}

/// GET /glb_loader.mjs — ゼロ依存 glTF 2.0 (.glb) ローダー (Sculta 脳モデル用)。
async fn glb_loader_mjs() -> axum::response::Response {
    js_response(include_str!("glb_loader.mjs"))
}

/// GET /assets/brain_sculta.glb — Sculta でモデリングした解剖学的 3D 脳モデル。
async fn brain_sculta_glb() -> axum::response::Response {
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "model/gltf-binary")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(
            include_bytes!("assets/brain_sculta.glb").as_slice(),
        ))
        .unwrap()
}

/// GET /chat — 最小のチャット画面 (task 889)。プロンプトを投げると
/// 同じ上流へ流れるので /2d の活性化がそのまま動く。純ロジックは chat.mjs。
async fn chat_page() -> axum::response::Response {
    html_page(include_str!("chat.html"))
}

/// GET /chat.mjs — /chat の純ロジック (プリセット・本文・SSE・TTFT/tok/s)。
async fn chat_mjs() -> axum::response::Response {
    js_response(include_str!("chat.mjs"))
}

/// GET /view2d.mjs — /2d が import する純ロジック
/// (レイアウト・色の対応・選択→本文・モック店)。DOM に触らない。
async fn view2d_mjs() -> axum::response::Response {
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/javascript; charset=utf-8")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(
            include_str!("view2d.mjs").as_bytes().to_vec(),
        ))
        .unwrap()
}

fn js_response(src: &'static str) -> axum::response::Response {
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/javascript; charset=utf-8")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(src.as_bytes().to_vec()))
        .unwrap()
}

/// GET /reconnect.mjs — 再接続バックオフと接続状態の純関数 (task 1106)。
/// / と /2d と /3d が同じ待ち時間・同じ文言を使うために共有する。
async fn reconnect_mjs() -> axum::response::Response {
    js_response(include_str!("reconnect.mjs"))
}

/// GET /arch2d.mjs — /2d の構成図 (配置・当たり判定・描画。DOM 非依存)。
async fn arch2d_mjs() -> axum::response::Response {
    js_response(include_str!("arch2d.mjs"))
}

/// GET /nodes2d.mjs — /2d のノードツリーと選択式 (DSL)。DOM 非依存。
async fn nodes2d_mjs() -> axum::response::Response {
    js_response(include_str!("nodes2d.mjs"))
}

/// GET /hud2d.mjs — /2d のライブ性能 HUD とプリセット (task 809)。DOM 非依存。
async fn hud2d_mjs() -> axum::response::Response {
    js_response(include_str!("hud2d.mjs"))
}

/// GET /dash.mjs — / のライブ計器 (decode / prefill / vram) と API 案内
/// (task 813)。DOM 非依存。
async fn dash_mjs() -> axum::response::Response {
    js_response(include_str!("dash.mjs"))
}

/// GET /keys3d.mjs — /3d のカメラブックマークとキーボード凡例 (task 813)。
/// DOM 非依存。
async fn keys3d_mjs() -> axum::response::Response {
    js_response(include_str!("keys3d.mjs"))
}

/// GET /frames.mjs — 3D ビューアが import するフレームデコーダ。
/// 形式の正は `denno-telemetry` の v1 (この JS はその写し。DOM 非依存)。
async fn frames_mjs() -> axum::response::Response {
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/javascript; charset=utf-8")
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(
            include_str!("frames.mjs").as_bytes().to_vec(),
        ))
        .unwrap()
}

/// GET /vendor/*path — three.js 本体と addons (ビルド時に埋め込む)。
/// 開発コンテナは外部ネットワークに出られないため、CDN ではなく同梱する。
async fn vendor(axum::extract::Path(path): axum::extract::Path<String>) -> axum::response::Response {
    let (body, mime): (&'static [u8], &'static str) = match path.as_str() {
        "three.module.js" => (include_bytes!("vendor/three.module.js"), "text/javascript; charset=utf-8"),
        "addons/controls/OrbitControls.js" => (include_bytes!("vendor/addons/controls/OrbitControls.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/EffectComposer.js" => (include_bytes!("vendor/addons/postprocessing/EffectComposer.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/Pass.js" => (include_bytes!("vendor/addons/postprocessing/Pass.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/RenderPass.js" => (include_bytes!("vendor/addons/postprocessing/RenderPass.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/ShaderPass.js" => (include_bytes!("vendor/addons/postprocessing/ShaderPass.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/MaskPass.js" => (include_bytes!("vendor/addons/postprocessing/MaskPass.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/UnrealBloomPass.js" => (include_bytes!("vendor/addons/postprocessing/UnrealBloomPass.js"), "text/javascript; charset=utf-8"),
        "addons/postprocessing/OutputPass.js" => (include_bytes!("vendor/addons/postprocessing/OutputPass.js"), "text/javascript; charset=utf-8"),
        "addons/shaders/CopyShader.js" => (include_bytes!("vendor/addons/shaders/CopyShader.js"), "text/javascript; charset=utf-8"),
        "addons/shaders/LuminosityHighPassShader.js" => (include_bytes!("vendor/addons/shaders/LuminosityHighPassShader.js"), "text/javascript; charset=utf-8"),
        "addons/shaders/OutputShader.js" => (include_bytes!("vendor/addons/shaders/OutputShader.js"), "text/javascript; charset=utf-8"),
        _ => (b"not found", "text/plain; charset=utf-8"),
    };
    let found = body != b"not found";
    let status = if found { 200 } else { 404 };
    // 404 を `public, max-age=3600` で配ると、後から足したアセットがブラウザに
    // 1 時間見えない。200 のときだけキャッシュさせる (task 949)。
    let cache = if found { "public, max-age=3600" } else { "no-store" };
    axum::response::Response::builder()
        .status(status)
        .header("content-type", mime)
        .header("cache-control", cache)
        .body(axum::body::Body::from(body.to_vec()))
        .unwrap()
}

/// 実装ソース 3 ファイル (実コード表示用)。コンパイル時に埋め込むので
/// ブラウザに見えるコードは常にビルドされたバイナリと同じ世代。
async fn code_src() -> axum::response::Response {
    let body = serde_json::json!({
        "scheduler": include_str!("../../denno-server/src/scheduler.rs"),
        "engine": include_str!("../../denno-engine/src/engine.rs"),
        "llama": include_str!("../../denno-engine/src/model/llama.rs"),
    });
    axum::response::Response::builder()
        .status(200)
        .header("content-type", "application/json")
        // task 3086: 埋め込みソースはビルド世代で変わるので再検証させる。
        .header("cache-control", "no-cache")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap()
}

// ---------------------------------------------------------------------------
// task 2764: `GET /events` — テレメトリを SSE (text/event-stream) で配信する
// ---------------------------------------------------------------------------
//
// 設計:
//   - 中継 (broadcast) の購読をレスポンス本文のストリームとして直接 poll する。
//     クライアント毎のタスクも無界キューも作らない。遅い購読者は broadcast の
//     ring (1024 本) から `Lagged(n)` を受け取り、`event: gap` として lost 数を
//     明示する (黙って落とさない)。切断されれば本文ストリームが drop され、
//     購読もその場で解除される (fd / タスクのリーク無し)。
//   - フレームは `event: frame` + `data: {json}` の 1 イベント。data は
//     1 行でなければならないため、生バイト列をエスケープした文字列に入れる。
//     改行 (CR/LF)・制御文字・非 ASCII はすべて `\u00XX` に、`"` と `\` は
//     `\"` / `\\` にする。したがってフレーム内の改行でイベント境界を
//     偽装することはできない。
//   - 無フレーム時は `: keepalive` コメントを一定間隔で流す (プロキシの
//     アイドル切断対策)。

/// SSE の data 行に入れるペイロードのエスケープ。
///
/// 出力は ASCII のみ。`0x20..=0x7e` の印刷可能 ASCII はそのまま、`"` と `\`
/// はバックスラッシュで逃がし、それ以外 (CR/LF/NUL/ESC/0x7f/非 ASCII) は
/// 1 バイトずつ `\u00xx` (小文字 hex) にする。これにより data 行に生の改行や
/// 制御文字が現れず、フレーム境界を spoof できない。
fn sse_escape_payload(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
    }
    out
}

/// 1 フレーム分の SSE data 行の中身 (JSON オブジェクト)。
fn sse_frame_data(seq: u64, kind: u8, bytes: &[u8]) -> String {
    format!(
        r#"{{"seq":{seq},"kind":{kind},"len":{},"payload":"{}"}}"#,
        bytes.len(),
        sse_escape_payload(bytes)
    )
}

/// 切断時に購読を解除するため、ストリームの状態はここに閉じ込める。
struct SseState {
    rx: broadcast::Receiver<Vec<u8>>,
    keepalive: std::time::Duration,
    seq: u64,
    sent_hello: bool,
}

/// `GET /events` — テレメトリフレームの SSE 配信。
async fn sse_events(
    axum::extract::State(app): axum::extract::State<AppState>,
) -> axum::response::Response {
    let state = SseState {
        rx: app.bcast.subscribe(),
        keepalive: sse_keepalive_interval(),
        seq: 0,
        sent_hello: true,
    };
    let stream = futures_util::stream::unfold(state, |mut st| async move {
        if st.sent_hello {
            st.sent_hello = false;
            // SSE の再接続待ち (retry) と接続確認コメントを最初に 1 回だけ送る。
            return Some((
                Ok::<_, std::convert::Infallible>(axum::body::Bytes::from_static(
                    b"retry: 1000\n: connected\n\n",
                )),
                st,
            ));
        }
        match tokio::time::timeout(st.keepalive, st.rx.recv()).await {
            Ok(Ok(bin)) => {
                st.seq += 1;
                let kind = Frame::decode(&bin).map(|f| f.kind()).unwrap_or(0);
                let data = sse_frame_data(st.seq, kind, &bin);
                let event = format!("event: frame\ndata: {data}\n\n");
                Some((Ok(axum::body::Bytes::from(event.into_bytes())), st))
            }
            Ok(Err(broadcast::error::RecvError::Lagged(lost))) => {
                let event = format!("event: gap\ndata: {{\"lost\":{lost}}}\n\n");
                Some((Ok(axum::body::Bytes::from(event.into_bytes())), st))
            }
            // 送信側が全滅した (通常は起きない) — 静かに終了する。
            Ok(Err(broadcast::error::RecvError::Closed)) => None,
            Err(_) => Some((Ok(axum::body::Bytes::from_static(b": keepalive\n\n")), st)),
        }
    });

    axum::response::Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("connection", "keep-alive")
        // nginx 等が SSE をバッファしないようにする (既存の chat 中継と同じ)。
        .header("x-accel-buffering", "no")
        .body(axum::body::Body::from_stream(stream))
        .unwrap()
}

/// task 5159: クライアント→サーバー方向の WS フレーム / メッセージ上限。
///
/// 本サーバーは「ブラウザへの中継」専用で、クライアントから来たメッセージは
/// すべて捨てる ([`view_socket`] の `Some(Ok(_)) => {}`)。中継の健全性テスト
/// (`view_ws_trace_edges_4719`) は 2 MiB の 1 フレームを送っても中継が生き残る
/// ことを要求するので、それを許す 4 MiB を上限にする。tungstenite 既定
/// (frame 16 MiB / message 64 MiB) より十分小さく、悪意あるクライアントが
/// 1 接続でメモリを圧迫するのを抑える。
const WS_MAX_FRAME: usize = 4 * 1024 * 1024;
const WS_MAX_MESSAGE: usize = 4 * 1024 * 1024;

/// task 5159: WebSocket の `Origin` 検証 (CSWSH 対策)。
///
/// 本サーバーは `0.0.0.0` で待ち受けるため、ブラウザで悪意あるページを開くと
/// そのページから `ws://<host>:<port>/ws` へ接続できてしまう (クロスサイト
/// WebSocket ハイジャック)。ブラウザは WS 接続に必ず `Origin` を付けるので、
/// `Origin` が存在する場合は `Host` と同一 authority であることを要求する。
///
/// `Origin` を送らない非ブラウザクライアント (CLI / テスト) は従来どおり許可する
/// — ブラウザは `Origin` を偽装できないため、これで CSWSH は成立しない。
/// スキーム無し / `null` / 空白・制御文字を含む値は拒否する (fail-closed)。
fn ws_origin_allowed(origin: Option<&str>, host: Option<&str>) -> bool {
    let Some(origin) = origin else { return true };
    let Some(host) = host else { return false };
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    let Some(rest) = rest else { return false };
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    authority.eq_ignore_ascii_case(host)
}

/// task 5159: 403 の小さな text/plain 応答 (内部情報を含めない)。
fn forbidden(message: &str) -> axum::response::Response {
    axum::response::Response::builder()
        .status(403)
        .header("content-type", "text/plain; charset=utf-8")
        .header("cache-control", "no-store")
        .body(axum::body::Body::from(message.to_string()))
        .unwrap()
}

/// GET /ws — ブラウザへのフレーム中継 (複数クライアント可)。
async fn view_ws(
    axum::extract::State(app): axum::extract::State<AppState>,
    headers: axum::http::HeaderMap,
    upgrade: WebSocketUpgrade,
) -> axum::response::Response {
    // task 5159: Origin 検査。ヘッダはあるが UTF-8 でない場合も拒否する。
    let origin = match headers.get("origin") {
        None => None,
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => return forbidden("cross-origin websocket rejected"),
        },
    };
    let host = headers.get("host").and_then(|v| v.to_str().ok());
    if !ws_origin_allowed(origin, host) {
        return forbidden("cross-origin websocket rejected");
    }
    upgrade
        .max_frame_size(WS_MAX_FRAME)
        .max_message_size(WS_MAX_MESSAGE)
        .on_upgrade(move |socket| view_socket(socket, app))
}

async fn view_socket(mut socket: WebSocket, app: AppState) {
    // 新規クライアントにまず最新スナップショット (ServerInfo / KvUsage) を配信 —
    // ページ読み込みがフレーム列の途中でも層スタックと KV スロットが構築される
    let srv_bin = read_recover(&app.srv).clone();
    if let Some(bin) = srv_bin {
        if socket.send(Message::Binary(bin)).await.is_err() {
            return;
        }
    }
    let kv_bin = read_recover(&app.kv).clone();
    if let Some(bin) = kv_bin {
        if socket.send(Message::Binary(bin)).await.is_err() {
            return;
        }
    }
    let mut rx = app.bcast.subscribe();
    loop {
        tokio::select! {
            r = rx.recv() => {
                match r {
                    Ok(bin) => {
                        if socket.send(Message::Binary(bin)).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        let gap = Frame::Gap { lost: n as u32 };
                        if socket.send(Message::Binary(gap.encode())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            m = socket.recv() => {
                match m {
                    // クライアント→サーバーのコマンドは P18 (L2 focus) で使用。
                    // 不正なテキスト / バイナリもここでは捨てる (接続は保つ)。
                    Some(Ok(Message::Close(_))) => break,
                    Some(Ok(_)) => {}
                    // プロトコル違反 (不正な UTF-8、未知の opcode、マスク無し等)。
                    // tungstenite は接続を失敗状態にするので、閉じる前に Close
                    // フレーム (1002) を送る。送れなければ黙って切る (ブラウザは
                    // 1006 になるが、他クライアントとサーバーには影響しない)。
                    Some(Err(_)) => {
                        let close = Message::Close(Some(CloseFrame {
                            code: 1002,
                            reason: "protocol error".into(),
                        }));
                        let _ = socket.send(close).await;
                        break;
                    }
                    None => break,
                }
            }
        }
    }
    let _ = telem::dropped(); // 将来の統計表示用 (現状は no-op)
}

#[cfg(test)]
mod tests {
    use super::{
        api_url, build_router, capture_body, sse_escape_payload, sse_frame_data, AppState,
    };
    use axum::body::Bytes;
    use axum::response::Response;
    use axum::Router;
    use std::sync::{Arc, Mutex};
    use tokio::sync::broadcast;

    /// task 3186: poison された `RwLock` でも読める / 書ける (回復経路が走る)。
    #[test]
    fn snapshot_locks_are_recovered_after_poison() {
        let lock = Arc::new(std::sync::RwLock::new(None::<Vec<u8>>));
        let l2 = lock.clone();
        let r = std::thread::spawn(move || {
            let _g = l2.write().unwrap();
            panic!("poison on purpose");
        })
        .join();
        assert!(r.is_err(), "意図した panic が起きていない");
        assert!(lock.is_poisoned(), "RwLock が poisoned になっていない (試験が空振り)");

        // 回復経路 (旧実装の `read().unwrap()` はここで panic する)。
        assert!(super::read_recover(&lock).is_none());
        *super::write_recover(&lock) = Some(vec![1, 2, 3]);
        assert_eq!(super::read_recover(&lock).as_deref(), Some(&[1u8, 2, 3][..]));
    }

    /// task 3159: broadcast の送信側が全滅したとき、SSE ストリームはエラーでは
    /// なく静かに終わる (`RecvError::Closed` → unfold が None → 本文が終端)。
    /// 本物のプロセスでは `AppState` が送信側を寿命いっぱい保持するためこの
    /// 分岐は到達しないが、終了経路としての契約をここで固定する。
    #[tokio::test]
    async fn sse_stream_ends_cleanly_when_broadcast_sender_drops() {
        use futures_util::StreamExt as _;
        let (tx, _rx) = broadcast::channel::<Vec<u8>>(8);
        let app = AppState {
            bcast: Arc::new(tx.clone()),
            srv: Arc::new(std::sync::RwLock::new(None)),
            kv: Arc::new(std::sync::RwLock::new(None)),
            api: Arc::new("http://127.0.0.1:1".to_string()),
            http: super::proxy_client(),
            api_timeout: None,
            body_limit: super::PROXY_BODY_LIMIT_DEFAULT,
        };
        let resp = super::sse_events(axum::extract::State(app.clone())).await;
        assert_eq!(resp.status(), 200);
        let mut stream = resp.into_body().into_data_stream();

        let hello = stream.next().await.expect("hello が無い").expect("hello");
        assert!(
            String::from_utf8_lossy(&hello).contains("retry: 1000"),
            "hello が想定外: {:?}",
            String::from_utf8_lossy(&hello)
        );

        tx.send(vec![1, 2, 3]).expect("send");
        let frame = stream.next().await.expect("frame が無い").expect("frame");
        let text = String::from_utf8_lossy(&frame).into_owned();
        assert!(text.contains("event: frame"), "{text:?}");
        assert!(text.contains("\"seq\":1"), "seq が 1 から始まらない: {text:?}");

        // 送信側を全滅させる。
        drop(tx);
        drop(app);
        let end = tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
            .await
            .expect("送信側 drop 後に stream が終わらない (Closed を処理していない)");
        assert!(
            end.is_none(),
            "stream が None で終わらない (エラーを返した): {end:?}"
        );
    }

    /// Router を組むのに要る最小の AppState (上流へは繋がない)。
    fn test_state(api: &str) -> AppState {
        let (tx, _rx) = broadcast::channel::<Vec<u8>>(8);
        AppState {
            bcast: Arc::new(tx),
            srv: Arc::new(std::sync::RwLock::new(None)),
            kv: Arc::new(std::sync::RwLock::new(None)),
            api: Arc::new(api.trim_end_matches('/').to_string()),
            http: super::proxy_client(),
            api_timeout: None,
            body_limit: super::PROXY_BODY_LIMIT_DEFAULT,
        }
    }

    /// 127.0.0.1 の空きポートで serving し、base URL を返す。
    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[derive(Clone, Default)]
    struct Seen(Arc<Mutex<Vec<String>>>);

    /// 上流の代役。受けた要求を Seen に積み、契約どおりの応答を返す。
    async fn mock_upstream(
        axum::extract::State(seen): axum::extract::State<Seen>,
        method: axum::http::Method,
        uri: axum::http::Uri,
        body: Bytes,
    ) -> Response {
        seen.0.lock().unwrap().push(format!(
            "{method} {} query={} body={}",
            uri.path(),
            uri.query().unwrap_or(""),
            String::from_utf8_lossy(&body)
        ));
        let (status, body) = match (method.as_str(), uri.path()) {
            ("GET", "/v1/model/shape") => (
                404,
                r#"{"error":{"message":"not implemented"}}"#.to_string(),
            ),
            ("GET", "/v1/intervene") => (
                200,
                r#"{"epoch":7,"experts_off":[[3,9]],"blocks_off":[],"streams_off":[]}"#.to_string(),
            ),
            ("POST", "/v1/intervene") => (200, r#"{"epoch":8}"#.to_string()),
            ("DELETE", "/v1/steer/apply") => (204, String::new()),
            _ => (404, r#"{"error":{"message":"no route"}}"#.to_string()),
        };
        Response::builder()
            .status(status)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap()
    }

    /// task 1711: 壊れたパーセント列だけを弾く (正しい %xx と素の文字は通す)。
    /// この関数が false を返すことが /api/* の 400 分岐の発火条件。
    #[test]
    fn valid_percent_encoding_rejects_broken_escapes_only() {
        use super::valid_percent_encoding;
        for ok in [
            "",
            "a=1&b=2",
            "q=%E0%A4%AA",
            "%00%ff",
            "path/with/日本語",
            "x=100%25",
        ] {
            assert!(valid_percent_encoding(ok), "{ok:?} は通すべき");
        }
        for bad in ["x=%zz", "x=%", "x=%2", "%g0", "a=%41&b=%4", "q=%E0%A4%A"] {
            assert!(!valid_percent_encoding(bad), "{bad:?} は弾くべき");
        }
    }

    /// task 3081: `/api/*` のメソッド allowlist とホップ単位ヘッダの判定。
    #[test]
    fn proxy_method_and_hop_by_hop_helpers() {
        use super::{api_method_allowed, is_hop_by_hop};
        use axum::http::Method;
        for m in ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"] {
            assert!(
                api_method_allowed(&Method::from_bytes(m.as_bytes()).unwrap()),
                "{m} は通すべき"
            );
        }
        for m in ["TRACE", "CONNECT", "get", "Post", "FOO", "PROPFIND"] {
            assert!(
                !api_method_allowed(&Method::from_bytes(m.as_bytes()).unwrap()),
                "{m} は弾くべき"
            );
        }
        for h in [
            "connection",
            "Keep-Alive",
            "TE",
            "Transfer-Encoding",
            "Upgrade",
            "Trailer",
            "Proxy-Authenticate",
            "Proxy-Authorization",
            "Proxy-Connection",
        ] {
            assert!(is_hop_by_hop(h), "{h} はホップ単位ヘッダ");
        }
        for h in ["content-type", "content-length", "host", "cookie", "authorization"] {
            assert!(!is_hop_by_hop(h), "{h} はホップ単位ヘッダではない");
        }
    }

    #[test]
    fn api_url_joins_base_path_and_query() {
        assert_eq!(
            api_url("http://127.0.0.1:8098", "/v1/model/shape", None),
            "http://127.0.0.1:8098/v1/model/shape"
        );
        // base の末尾スラッシュ / path の先頭スラッシュは二重にしない
        assert_eq!(
            api_url("http://127.0.0.1:8098/", "v1/intervene", None),
            "http://127.0.0.1:8098/v1/intervene"
        );
        assert_eq!(
            api_url("http://h:1", "/v1/intervene", Some("a=1&b=2")),
            "http://h:1/v1/intervene?a=1&b=2"
        );
        // 空 query は付けない
        assert_eq!(
            api_url("http://h:1", "/v1/steer", Some("")),
            "http://h:1/v1/steer"
        );
    }

    /// GET / POST / DELETE を上流へ送り、status と body を素通しすることを
    /// 実サーバー 2 つ (view と上流の代役) で確かめる。
    #[tokio::test]
    async fn api_proxy_passes_method_status_body_and_query() {
        let seen = Seen::default();
        let upstream = Router::new()
            .fallback(mock_upstream)
            .with_state(seen.clone());
        let up_base = serve(upstream).await;
        let view_base = serve(build_router(test_state(&up_base))).await;
        let c = reqwest::Client::new();

        // GET: 404 と本文をそのまま返す (ビューワはこれでモックに落ちる)
        let r = c
            .get(format!("{view_base}/api/v1/model/shape"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 404);
        assert_eq!(
            r.headers().get("content-type").unwrap().to_str().unwrap(),
            "application/json"
        );
        let j: serde_json::Value = serde_json::from_str(&r.text().await.unwrap()).unwrap();
        assert_eq!(j["error"]["message"], "not implemented");

        // POST: 本文とクエリを渡し、上流の 200 を返す
        let r = c
            .post(format!("{view_base}/api/v1/intervene?x=1"))
            .header("content-type", "application/json")
            .body(r#"{"experts_off":[[3,7]]}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200);
        let j: serde_json::Value = serde_json::from_str(&r.text().await.unwrap()).unwrap();
        assert_eq!(j["epoch"], 8);

        // DELETE: 204 (本文なし) をそのまま
        let r = c
            .delete(format!("{view_base}/api/v1/steer/apply"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 204);
        assert_eq!(r.bytes().await.unwrap().len(), 0);

        // 上流が受けた method / path / query / body
        let got = seen.0.lock().unwrap().clone();
        assert!(
            got.iter().any(|s| s
                == "POST /v1/intervene query=x=1 body={\"experts_off\":[[3,7]]}"),
            "upstream saw: {got:?}"
        );
        assert!(
            got.iter().any(|s| s.starts_with("GET /v1/model/shape")),
            "upstream saw: {got:?}"
        );
        assert!(
            got.iter().any(|s| s.starts_with("DELETE /v1/steer/apply")),
            "upstream saw: {got:?}"
        );
    }

    /// task 889: /chat は画面 (GET) と上流へのプロキシ (POST) の両方を
    /// 同じパスに持つ。GET は chat.mjs を読み、POST は /v1/messages へ
    /// 本文をそのまま送る (system / temperature / max_tokens を含む)。
    #[tokio::test]
    async fn chat_page_and_streaming_proxy() {
        let seen = Seen::default();
        let upstream = Router::new()
            .fallback(mock_upstream)
            .with_state(seen.clone());
        let up_base = serve(upstream).await;
        let base = serve(build_router(test_state(&up_base))).await;
        let c = reqwest::Client::new();

        // GET /chat — 画面。純ロジックを import し、操作の器が揃っている。
        let r = c.get(format!("{base}/chat")).send().await.unwrap();
        assert_eq!(r.status(), 200, "GET /chat");
        assert!(r
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/html"));
        let html = r.text().await.unwrap();
        assert!(html.contains("./chat.mjs"), "/chat が chat.mjs を読んでいない");
        for id in [
            "sys-preset", "sys-text", "temperature", "max-tokens",
            "send", "stop", "badge-ttft", "badge-rate", "log",
            "split-toggle", "open-2d",
        ] {
            assert!(html.contains(&format!("id=\"{id}\"")), "missing #{id}");
        }

        // GET /chat.mjs — 純ロジック
        let r = c.get(format!("{base}/chat.mjs")).send().await.unwrap();
        assert_eq!(r.status(), 200, "GET /chat.mjs");
        assert!(r
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/javascript"));
        let js = r.text().await.unwrap();
        assert!(js.contains("export function buildChatBody"));
        assert!(js.contains("export function createSseParser"));
        assert!(js.contains("export const SYSTEM_PRESETS"));

        // POST /chat — 上流 /v1/messages へ本文ごと転送する。
        let body = r#"{"model":"denno","max_tokens":16,"temperature":0.3,"stream":true,"system":"be brief","messages":[{"role":"user","content":"hi"}]}"#;
        let r = c
            .post(format!("{base}/chat"))
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .unwrap();
        // mock_upstream は未知の経路に 404 を返す — 転送されたことが分かる。
        assert_eq!(r.status(), 404, "POST /chat should reach upstream");
        let got = seen.0.lock().unwrap().clone();
        assert!(
            got.iter().any(|s| s == &format!("POST /v1/messages query= body={body}")),
            "upstream saw: {got:?}"
        );
    }

    /// / と /3d は今までどおり、/2d と /view2d.mjs が増えている。
    #[tokio::test]
    async fn pages_2d_and_3d_are_served() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let c = reqwest::Client::new();

        let r = c.get(format!("{base}/2d")).send().await.unwrap();
        assert_eq!(r.status(), 200);
        assert!(r
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/html"));
        let html = r.text().await.unwrap();
        assert!(html.contains("denno 2D"), "page title missing");
        assert!(html.contains("/view2d.mjs"), "/2d must import the module");
        assert!(html.contains("id=\"map\""), "canvas missing");
        // task 809: ライブ性能の HUD 帯とプリセットの操作
        for id in [
            "hud", "hud-ttft", "hud-rate", "hud-vram", "hud-kv", "hud-mtp",
            "preset-name", "preset-export", "preset-file", "preset-apply",
        ] {
            assert!(html.contains(&format!("id=\"{id}\"")), "missing #{id}");
        }

        let r = c.get(format!("{base}/view2d.mjs")).send().await.unwrap();
        assert_eq!(r.status(), 200);
        assert!(r
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/javascript"));
        let js = r.text().await.unwrap();
        assert!(js.contains("export function layoutFromShape"));
        assert!(js.contains("export function createMockStore"));

        // 構成図とノード選択式のモジュール
        for (p, needle) in [
            ("/arch2d.mjs", "export function archLayout"),
            ("/nodes2d.mjs", "export function runDsl"),
            ("/hud2d.mjs", "export function createHud"),
        ] {
            assert!(html.contains(p), "/2d must import {p}");
            let r = c.get(format!("{base}{p}")).send().await.unwrap();
            assert_eq!(r.status(), 200, "{p}");
            assert!(r
                .headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("text/javascript"));
            assert!(r.text().await.unwrap().contains(needle), "{p}");
        }

        // 既存の 2 ページは壊していない
        for p in ["/", "/3d", "/frames.mjs"] {
            let r = c.get(format!("{base}{p}")).send().await.unwrap();
            assert_eq!(r.status(), 200, "GET {p}");
        }
    }

    /// 上流が落ちていれば 502 の JSON (ページはモックで動き続ける)。
    #[tokio::test]
    async fn api_proxy_502_when_upstream_is_down() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let r = reqwest::Client::new()
            .get(format!("{base}/api/v1/model/shape"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 502);
        let j: serde_json::Value = serde_json::from_str(&r.text().await.unwrap()).unwrap();
        assert!(j["error"]["message"]
            .as_str()
            .unwrap()
            .contains("upstream unreachable"));
    }

    /// task 813: / は dash.mjs、/3d は keys3d.mjs を読み、両モジュールが
    /// text/javascript で配信される。
    #[tokio::test]
    async fn dashboard_and_viewer3d_modules_are_served() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let c = reqwest::Client::new();

        let r = c.get(format!("{base}/")).send().await.unwrap();
        assert_eq!(r.status(), 200);
        let html = r.text().await.unwrap();
        assert!(html.contains("/dash.mjs"), "/ が dash.mjs を読んでいない");
        assert!(html.contains("id=\"rates\""), "スパークラインの器が無い");
        assert!(html.contains("id=\"ep-openai\""), "OpenAI の URL 欄が無い");
        assert!(html.contains("id=\"ep-anthropic\""), "Anthropic の URL 欄が無い");

        let r = c.get(format!("{base}/3d")).send().await.unwrap();
        assert_eq!(r.status(), 200);
        let html3 = r.text().await.unwrap();
        assert!(html3.contains("/keys3d.mjs"), "/3d が keys3d.mjs を読んでいない");
        assert!(html3.contains("id=\"keys-rows\""), "凡例の行が無い");

        for (p, needle) in [
            ("/dash.mjs", "export function createDash("),
            ("/keys3d.mjs", "export function bookmarkForKey("),
        ] {
            let r = c.get(format!("{base}{p}")).send().await.unwrap();
            assert_eq!(r.status(), 200, "GET {p}");
            assert!(
                r.headers()
                    .get("content-type")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with("text/javascript"),
                "{p} の content-type"
            );
            assert!(r.text().await.unwrap().contains(needle), "{p}");
        }
    }

    /// task 1106: /, /2d, /3d は同じ再接続ロジック (/reconnect.mjs) を読み、
    /// オフライン帯の器を持つ。モジュールは 3 画面が使う関数を export する。
    #[tokio::test]
    async fn reconnect_module_is_shared_by_all_three_views() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let c = reqwest::Client::new();

        for path in ["/", "/2d", "/3d"] {
            let r = c.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(r.status(), 200, "GET {path}");
            let html = r.text().await.unwrap();
            assert!(
                html.contains("/reconnect.mjs"),
                "{path} が /reconnect.mjs を読んでいない"
            );
            assert!(
                html.contains("connbanner"),
                "{path} にオフライン帯の器 (connbanner) が無い"
            );
        }

        let r = c.get(format!("{base}/reconnect.mjs")).send().await.unwrap();
        assert_eq!(r.status(), 200, "GET /reconnect.mjs");
        assert!(
            r.headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("text/javascript"),
            "reconnect.mjs の content-type"
        );
        let js = r.text().await.unwrap();
        for needle in [
            "export function backoffDelay",
            "export function connectionStatus",
            "export function createReconnect",
            "export const RECONNECT_DEFAULTS",
        ] {
            assert!(js.contains(needle), "reconnect.mjs に {needle} が無い");
        }
    }

    /// GET /capture.bin の応答実体。ルート登録そのものはテストしない
    /// (Router を作るには AppState/上流接続が要る) が、404 の 2 経路と
    /// 200 のバイト透過 (0x00 を含む) はここで固定する。
    #[test]
    fn capture_body_404_when_unset_or_missing_and_200_bytes_verbatim() {
        // 1) VIEW_CAPTURE 未設定 → 404 + 設定方法を書いた短いテキスト
        let (status, ctype, body) = capture_body(None);
        assert_eq!(status, 404);
        assert!(ctype.starts_with("text/plain"), "unset content-type: {ctype}");
        let text = String::from_utf8_lossy(&body).into_owned();
        assert!(text.contains("VIEW_CAPTURE"), "unset body: {text}");

        // 2) パスはあるがファイルが無い → 404 (ビューワはデモに落ちる)
        let (status, ctype, body) = capture_body(Some("/nonexistent/denno-capture.bin"));
        assert_eq!(status, 404);
        assert!(ctype.starts_with("text/plain"), "missing content-type: {ctype}");
        let text = String::from_utf8_lossy(&body).into_owned();
        assert!(text.contains("capture read failed"), "missing body: {text}");

        // 3) 実ファイル → 200 + application/octet-stream + バイト列そのまま
        //    (magic "DNTL" + version + kind。0x00 が落ちないこと = 文字列化しない)
        let path = std::env::temp_dir().join(format!(
            "denno-capture-test-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let want: Vec<u8> = b"DNTL\x01\x09\x03\x00\x00\xff".to_vec();
        std::fs::write(&path, &want).expect("write temp capture");
        let (status, ctype, body) = capture_body(Some(path.to_str().unwrap()));
        assert_eq!(status, 200);
        assert_eq!(ctype, "application/octet-stream");
        assert_eq!(body, want);
        let _ = std::fs::remove_file(&path);
    }

    // ---- task 2764: SSE フレーミング ----

    /// 改行・制御文字・引用符・バックスラッシュ・非 ASCII がすべて
    /// 1 行の ASCII にエスケープされ、生の CR/LF が残らないこと。
    #[test]
    fn sse_escape_payload_neutralizes_control_and_newlines() {
        let raw: &[u8] = b"a\r\n\r\nevent: injected\ndata: pwned\t\0\x1b\x7f\"\\\xe3\x81\x82";
        let esc = sse_escape_payload(raw);
        assert!(
            esc.bytes().all(|b| (0x20..=0x7e).contains(&b)),
            "エスケープ後は印刷可能 ASCII のみ: {esc:?}"
        );
        assert!(
            !esc.contains('\r') && !esc.contains('\n'),
            "生の改行が残る: {esc:?}"
        );
        assert!(
            esc.contains("\\u000d\\u000a"),
            "CR/LF がエスケープされない: {esc:?}"
        );
        assert!(esc.contains("\\u0000"), "NUL がエスケープされない: {esc:?}");
        assert!(esc.contains("\\u001b"), "ESC がエスケープされない: {esc:?}");
        assert!(esc.contains("\\u007f"), "DEL がエスケープされない: {esc:?}");
        assert!(
            esc.contains("\\u00e3"),
            "非 ASCII バイトがエスケープされない: {esc:?}"
        );
        assert!(
            esc.contains("\\\"") && esc.contains("\\\\"),
            "quote/backslash: {esc:?}"
        );
        // 印刷可能 ASCII はそのまま (エスケープで潰さない)。
        assert!(
            esc.starts_with("a\\u000d\\u000a"),
            "先頭の可視文字: {esc:?}"
        );
    }

    /// data 行は JSON として妥当で、payload に生の改行が無いこと。
    #[test]
    fn sse_frame_data_is_single_line_json() {
        let payload = b"evil\r\n\r\nevent: hijack\ndata: x";
        let data = sse_frame_data(7, 1, payload);
        assert!(
            !data.contains('\r') && !data.contains('\n'),
            "data に生改行: {data:?}"
        );
        let v: serde_json::Value = serde_json::from_str(&data)
            .unwrap_or_else(|e| panic!("data が JSON でない: {e}: {data:?}"));
        assert_eq!(v["seq"], 7);
        assert_eq!(v["kind"], 1);
        assert_eq!(v["len"], payload.len());
        let s = v["payload"].as_str().expect("payload が文字列でない");
        // ワイヤ (data 文字列) 上では制御文字は \u00XX のまま。JSON を
        // デコードすると元の CR/LF に戻るので、ここでは文字列自体を見る。
        assert!(
            s.contains("event: hijack"),
            "payload が元の文字列を含まない: {s:?}"
        );
        assert!(
            data.contains("\\u000d\\u000a"),
            "data に CR/LF のエスケープが無い: {data:?}"
        );
    }

    // ---- task 3111: セキュリティ・チェックリスト (ヘッダ / 非漏洩 / 有界) ----

    /// 本文上限だけ差し替えた AppState (上流へは繋がない)。
    fn test_state_with_body_limit(api: &str, limit: usize) -> AppState {
        let mut s = test_state(api);
        s.body_limit = limit;
        s
    }

    /// 全ルートクラスに同一のセキュリティヘッダが付き、敵対的ターゲットでも
    /// panic せず応答が有界であること。
    #[tokio::test]
    async fn security_headers_are_uniform_and_adversarial_targets_are_bounded() {
        // 上流は閉じたポート (127.0.0.1:1)。502 経路も同時に踏む。
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let c = reqwest::Client::new();

        let long_path = format!("{base}/{}", "a".repeat(4000));
        let long_query = format!("{base}/healthz?x={}", "b".repeat(8000));

        let samples: Vec<(&str, reqwest::Response)> = vec![
            ("GET /", c.get(format!("{base}/")).send().await.unwrap()),
            ("GET /status", c.get(format!("{base}/status")).send().await.unwrap()),
            ("GET /healthz", c.get(format!("{base}/healthz")).send().await.unwrap()),
            (
                "GET /no-such-3111",
                c.get(format!("{base}/no-such-3111")).send().await.unwrap(),
            ),
            (
                "POST / (405)",
                c.post(format!("{base}/")).send().await.unwrap(),
            ),
            (
                "GET /api/v1/x (502)",
                c.get(format!("{base}/api/v1/x")).send().await.unwrap(),
            ),
            (
                "GET /api/%zz (400)",
                c.get(format!("{base}/api/%zz")).send().await.unwrap(),
            ),
            ("GET long path", c.get(&long_path).send().await.unwrap()),
            ("GET long query", c.get(&long_query).send().await.unwrap()),
        ];

        for (label, r) in samples {
            let status = r.status().as_u16();
            assert_ne!(status, 500, "{label}: 500 が返った");
            let headers = r.headers().clone();
            assert_eq!(
                headers.get("content-security-policy").and_then(|v| v.to_str().ok()),
                Some(super::CSP_POLICY),
                "{label}: CSP が既存ポリシーと一致しない"
            );
            assert_eq!(
                headers.get("x-content-type-options").and_then(|v| v.to_str().ok()),
                Some("nosniff"),
                "{label}: nosniff が無い"
            );
            assert_eq!(
                headers.get("referrer-policy").and_then(|v| v.to_str().ok()),
                Some(super::REFERRER_POLICY),
                "{label}: Referrer-Policy が無い"
            );
            for name in ["server", "x-powered-by", "x-aspnet-version", "x-generator"] {
                assert!(headers.get(name).is_none(), "{label}: {name} を付けている");
            }
            let body = r.bytes().await.unwrap();
            // 敵対的ターゲットとエラー応答は小さく有界。正常な HTML ページだけは
            // 同梱資産ぶん大きいので 1 MiB を上限にする。
            let limit = if status >= 400 || label.contains("long") {
                64 * 1024
            } else {
                1024 * 1024
            };
            assert!(
                body.len() < limit,
                "{label}: 応答本文が大きすぎる ({} bytes)",
                body.len()
            );
            let text = String::from_utf8_lossy(&body);
            // 内部情報の漏洩検査はエラー応答だけ (正常な HTML/JS は
            // `src/` などの語を正当に含む)。
            if status >= 400 {
                for leak in ["panicked", "src/", "unwrap()", "RUST_BACKTRACE"] {
                    assert!(!text.contains(leak), "{label}: 内部情報が漏れた: {text}");
                }
            }
        }
    }

    /// 上流に繋がらないときの 502 は宛先 (ホスト・ポート・URL) を漏らさない。
    #[tokio::test]
    async fn upstream_failure_does_not_leak_target() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let c = reqwest::Client::new();

        for (label, r) in [
            (
                "GET /api/v1/x",
                c.get(format!("{base}/api/v1/x")).send().await.unwrap(),
            ),
            (
                "POST /chat",
                c.post(format!("{base}/chat"))
                    .header("content-type", "application/json")
                    .body(r#"{"model":"denno-test","messages":[]}"#)
                    .send()
                    .await
                    .unwrap(),
            ),
        ] {
            assert_eq!(r.status().as_u16(), 502, "{label}: 502 でない");
            let headers = r.headers().clone();
            let body = r.text().await.unwrap();
            for marker in ["127.0.0.1", "localhost", "http://", "https://", "ws://"] {
                assert!(!body.contains(marker), "{label}: 本文に宛先 {marker}: {body}");
                for (k, v) in &headers {
                    assert!(
                        !v.to_str().unwrap_or("").contains(marker),
                        "{label}: ヘッダ {k} に宛先 {marker}"
                    );
                }
            }
            assert!(body.contains("upstream unreachable"), "{label}: 文言: {body}");
        }
    }

    /// プロキシのボディ上限は 413 の小さい JSON で止まり、上流へ流さない。
    #[tokio::test]
    async fn proxy_body_limit_returns_small_413() {
        const LIMIT: usize = 512;
        let base = serve(build_router(test_state_with_body_limit(
            "http://127.0.0.1:1",
            LIMIT,
        )))
        .await;
        let c = reqwest::Client::new();
        let big = "x".repeat(LIMIT * 8);

        for (label, r) in [
            (
                "POST /api/v1/intervene",
                c.post(format!("{base}/api/v1/intervene"))
                    .header("content-type", "application/json")
                    .body(big.clone())
                    .send()
                    .await
                    .unwrap(),
            ),
            (
                "POST /chat",
                c.post(format!("{base}/chat"))
                    .header("content-type", "application/json")
                    .body(big.clone())
                    .send()
                    .await
                    .unwrap(),
            ),
        ] {
            assert_eq!(r.status().as_u16(), 413, "{label}: 413 でない");
            assert_eq!(
                r.headers().get("cache-control").and_then(|v| v.to_str().ok()),
                Some("no-store"),
                "{label}: cache-control"
            );
            let body = r.text().await.unwrap();
            assert!(
                body.len() < 1024,
                "{label}: 413 本文が大きい ({} bytes)",
                body.len()
            );
            assert!(body.contains("request body too large"), "{label}: {body}");
            assert!(!body.contains("127.0.0.1"), "{label}: 宛先を漏らした: {body}");
        }
    }

    /// 中継メソッドの allowlist: 危険メソッドは上流へ流さず 405/404 で拒否。
    #[tokio::test]
    async fn unsafe_proxy_methods_are_rejected() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let c = reqwest::Client::new();
        for m in ["TRACE", "CONNECT"] {
            let method = reqwest::Method::from_bytes(m.as_bytes()).unwrap();
            let r = c
                .request(method, format!("{base}/api/v1/x"))
                .send()
                .await
                .unwrap();
            let status = r.status().as_u16();
            // 上流 (閉じたポート) へ流れれば 502 になる。405 (allowlist 拒否)
            // か 404 (CONNECT の authority-form はルートに一致しない) のどちらかで
            // 止まること。
            assert!(
                status == 405 || status == 404,
                "{m}: 危険メソッドが拒否されていない (status {status})"
            );
            assert_ne!(status, 502, "{m}: 上流へ中継された");
        }
    }

    // ---- task 5159: WebSocket の Origin 検証 (CSWSH) と受信サイズ上限 ----

    /// `Origin` の判定表: 未指定は許可 (非ブラウザ)、同一 authority だけ許可、
    /// 別 authority / `null` / スキーム無し / 空白入りは拒否 (fail-closed)。
    #[test]
    fn ws_origin_allowed_matrix() {
        use super::ws_origin_allowed;
        let host = Some("view.example:8093");
        // 非ブラウザクライアント (Origin 無し) は許可。
        assert!(ws_origin_allowed(None, host));
        // 同一 authority は http / https どちらも許可 (大文字小文字無視)。
        assert!(ws_origin_allowed(Some("http://view.example:8093"), host));
        assert!(ws_origin_allowed(Some("https://view.example:8093"), host));
        assert!(ws_origin_allowed(Some("http://VIEW.EXAMPLE:8093"), host));
        // パス付きでも authority だけで比較する。
        assert!(ws_origin_allowed(Some("http://view.example:8093/app"), host));
        // 別ホスト / 別ポート / null / スキーム無し / 空白入りは拒否。
        assert!(!ws_origin_allowed(Some("http://evil.example:8093"), host));
        assert!(!ws_origin_allowed(Some("http://view.example:9999"), host));
        assert!(!ws_origin_allowed(Some("null"), host));
        assert!(!ws_origin_allowed(Some("view.example:8093"), host));
        assert!(!ws_origin_allowed(Some("http://evil.example\r\nX: y"), host));
        // Origin はあるが Host が無い場合は拒否。
        assert!(!ws_origin_allowed(Some("http://view.example:8093"), None));
    }

    /// 生 TCP で WS ハンドシェイクを送り、応答の 1 行目 (status line) を返す。
    async fn raw_ws_handshake(addr: &str, origin: Option<&str>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let mut req = format!(
            "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\n\
             Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        );
        if let Some(o) = origin {
            req.push_str(&format!("Origin: {o}\r\n"));
        }
        req.push_str("\r\n");
        s.write_all(req.as_bytes()).await.expect("write handshake");
        let mut buf = vec![0u8; 2048];
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            s.read(&mut buf),
        )
        .await
        .expect("handshake response timed out")
        .expect("read handshake response");
        String::from_utf8_lossy(&buf[..n])
            .lines()
            .next()
            .unwrap_or("")
            .to_string()
    }

    /// 別オリジンからの WS アップグレードは 403 で拒否し、同一オリジンと
    /// Origin 無し (非ブラウザ) は 101 で通す。ヘッダは反映しない。
    #[tokio::test]
    async fn ws_upgrade_rejects_cross_origin_but_allows_same_and_absent() {
        let base = serve(build_router(test_state("http://127.0.0.1:1"))).await;
        let addr = base.strip_prefix("http://").unwrap().to_string();

        let cross = raw_ws_handshake(&addr, Some("http://evil.example")).await;
        assert!(
            cross.starts_with("HTTP/1.1 403"),
            "クロスオリジンが拒否されていない: {cross:?}"
        );
        // 拒否応答に Origin を反射していない。
        assert!(!cross.contains("evil.example"), "Origin を反射: {cross:?}");

        let same = raw_ws_handshake(&addr, Some(&format!("http://{addr}"))).await;
        assert!(
            same.starts_with("HTTP/1.1 101"),
            "同一オリジンが拒否された: {same:?}"
        );

        let absent = raw_ws_handshake(&addr, None).await;
        assert!(
            absent.starts_with("HTTP/1.1 101"),
            "Origin 無し (非ブラウザ) が拒否された: {absent:?}"
        );
    }
}
