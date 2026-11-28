//! Task 2616: Anthropic `/v1/messages` SSE の**エラー経路・途中キャンセル・
//! イベント種別のパリティ**監査。
//!
//! 既存ファイルとの役割分担:
//! - `anthropic_sse_edge_1619.rs`: 正常系のイベント列契約 (順序 / index / usage)
//! - `sse_cancel_edge_1604.rs`: 途中切断で Run が打ち切られること (両プロトコル)
//! - 本ファイル: エラーで終わるストリーム
//!   - prefill 失敗 (プリアンブル送信後) と decode 失敗 (delta 送信後) の
//!     どちらも `event: error` で終わり、`message_delta` / `message_stop` /
//!     `content_block_stop` を**出さない**こと (Anthropic の契約では error が
//!     終端で、open block は閉じない)
//!   - その error イベントの枠組み (`event:` 行 == `data.type`、`index` を
//!     持たない、`error.type` / `error.message` が文字列)
//!   - `error.type` が**非ストリーム経路と同じ規則**であること
//!     (スロット枯渇 = `rate_limit_error`。旧実装は SSE だけ `api_error` 固定)
//!   - エラーで終わった Run が KV スロットを漏らさず、後続リクエストが通ること
//!   - 最初の delta 前 (プリアンブル直後) の切断が error イベントを出さずに
//!     打ち切られること (送信先が既に無いので error は書けない)
//!
//! 生成は決定論的な自作モデル (EOS 無し / 指定回数目の forward で失敗) なので
//! GPU・ネットワーク・モデルファイルは不要。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{AppState, EngineInfo, Scheduler};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout, Instant};

const MESSAGES: &str = "/v1/messages";
/// 自作モデルが返す失敗文言 (クライアント本文に載ることを確認する)。
const FAIL_MSG: &str = "synthetic forward failure (task 2616)";

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

/// 1 forward あたり `delay` だけ眠り、EOS を出さないモデル。
/// `fail_at` 回目の forward (1 起点) で `FAIL_MSG` を返す。
struct FailingModel {
    ctx: usize,
    delay: Duration,
    fail_at: usize,
    calls: Arc<AtomicUsize>,
}

impl Model for FailingModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        if n == self.fail_at {
            return Err(anyhow::anyhow!(FAIL_MSG));
        }
        // 需要ベース確保 (書き込み前に容量確保) のダミー側契約
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, self.ctx)
    }
}

// ---------------------------------------------------------------------------
// AppState / HTTP
// ---------------------------------------------------------------------------

fn app_with(engine: Engine, max_queue: usize) -> Arc<AppState> {
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), max_queue);
    Arc::new(AppState {
        engine,
        info,
        api_key: None,
        scheduler,
        model_name: "denno-test".to_string(),
        model_id: "Qwen/Qwen2.5-0.5B-Instruct".to_string(),
        default_repetition_penalty: None,
        temperature_cap: None,
    })
}

/// 失敗モデル入りの AppState。`calls` は forward 回数の観測用。
fn failing_app(
    fail_at: usize,
    delay_ms: u64,
    max_queue: usize,
) -> (Arc<AppState>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let engine = Engine::from_parts(
        Box::new(FailingModel {
            ctx: 1024,
            delay: Duration::from_millis(delay_ms),
            fail_at,
            calls: calls.clone(),
        }),
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    );
    (app_with(engine, max_queue), calls)
}

/// 単一スロット構成を強制する (このテストファイルで 1 回だけ)。
///
/// スロット枯渇 (admit 失敗) を実 HTTP で作るため。`cargo test` は 1 プロセス
/// なので、同じ実行に巻き込まれる他のテストもスロット 1 本のエンジンを見るが、
/// このファイルの assert は「漏れなければ枯渇しない」形なので成立する。
fn force_single_slot() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        std::env::set_var("DENNO_BATCH_SLOTS", "1");
    });
}

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app: Router = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

fn request_json(max_tokens: usize, stream: bool) -> String {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "messages": [{"role": "user", "content": "t0"}]
    })
    .to_string()
}

async fn post_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

/// 応答を最後まで読む (期限付き)。完了しなければ panic。
async fn read_all(s: &mut TcpStream, secs: u64) -> String {
    let mut buf = Vec::new();
    timeout(Duration::from_secs(secs), s.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("応答が {secs}s 以内に閉じない (SSE が終端していない)"))
        .unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}

/// `marker` が現れるまで読む (制限秒数内に現れなければ false)。
async fn read_until(stream: &mut TcpStream, buf: &mut String, marker: &str, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 4096];
    while !buf.contains(marker) {
        let remain = deadline.saturating_duration_since(Instant::now());
        if remain.is_zero() {
            return false;
        }
        match timeout(remain, stream.read(&mut tmp)).await {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => return false,
            Ok(Ok(n)) => buf.push_str(&String::from_utf8_lossy(&tmp[..n])),
        }
    }
    true
}

fn status_of(text: &str) -> u16 {
    text.split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("ステータス行が読めない: {text}"))
}

fn body_of(text: &str) -> &str {
    text.split("\r\n\r\n")
        .nth(1)
        .unwrap_or_else(|| panic!("HTTP ヘッダとボディの区切りが無い: {text}"))
}

// ---------------------------------------------------------------------------
// SSE フレーム解析 (契約: event: 行 == data.type)
// ---------------------------------------------------------------------------

/// SSE を `(event 行, data JSON)` の列として返す。
///
/// - `event:` 行と `data:` 行は 1 対 1 (`event` が連続したら失敗)
/// - keep-alive (`:` で始まるコメント行) は落とす
/// - `ping` は keep-alive 相当なので列から落とす (ただし枠組みは検査する)
fn sse_frames(text: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for line in text.lines() {
        if line.starts_with(':') {
            continue; // axum KeepAlive のコメント行
        }
        if let Some(e) = line.strip_prefix("event: ") {
            assert!(
                pending.is_none(),
                "event 行が連続している: pending = {pending:?}"
            );
            pending = Some(e.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("SSE data が JSON でない ({e}): {data}"));
            let ty = v["type"]
                .as_str()
                .unwrap_or_else(|| panic!("data.type が文字列でない: {data}"));
            let name = pending
                .take()
                .unwrap_or_else(|| panic!("data 行に対応する event 行が無い: {data}"));
            assert_eq!(name, ty, "event 行と data.type が不一致: {data}");
            if ty == "ping" {
                continue;
            }
            out.push((name, v));
        }
    }
    assert!(
        pending.is_none(),
        "data 行の無い event 行が残った: {pending:?}"
    );
    out
}

fn types(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(t, _)| t.as_str()).collect()
}

/// error イベントの枠組みを検証し、`error` オブジェクトを返す。
fn assert_error_frame(ev: &Value) -> &Value {
    assert_eq!(ev["type"], "error", "error イベントの type: {ev}");
    assert!(
        ev.get("index").is_none(),
        "error イベントは index を持たない (block に紐づかない): {ev}"
    );
    let err = ev
        .get("error")
        .and_then(|e| e.as_object())
        .unwrap_or_else(|| panic!("error.error が object でない: {ev}"));
    assert!(
        err["type"].is_string(),
        "error.error.type が文字列でない: {ev}"
    );
    let msg = err["message"]
        .as_str()
        .unwrap_or_else(|| panic!("error.error.message が文字列でない: {ev}"));
    assert!(!msg.trim().is_empty(), "error.error.message が空: {ev}");
    ev.get("error").unwrap()
}

// ---------------------------------------------------------------------------
// 状態待ち
// ---------------------------------------------------------------------------

async fn wait_in_flight(state: &AppState, want: usize, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == want {
            return;
        }
        sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "in_flight が {want} にならない ({secs}s 経過・現在 {})",
        state.scheduler.in_flight()
    );
}

async fn wait_slot_busy(state: &AppState, want: usize, secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        let busy = state.engine.lock().unwrap().slot_busy_count();
        if busy == want {
            return;
        }
        if Instant::now() >= deadline {
            panic!("busy スロットが {want} にならない ({secs}s 経過・現在 {busy})");
        }
        sleep(Duration::from_millis(5)).await;
    }
}

// ---------------------------------------------------------------------------
// 1. prefill 失敗 (プリアンブル送信後 = mid-stream)
// ---------------------------------------------------------------------------

/// 最初の forward (= prefill) が失敗すると、既に送ったプリアンブル
/// (`message_start` / `content_block_start` / `ping`) の後に `error` が来て
/// ストリームが閉じる。`message_delta` / `message_stop` / `content_block_stop`
/// は出さない (Anthropic の契約では error が終端)。
#[tokio::test]
async fn prefill_error_ends_stream_with_error_event() {
    let (state, calls) = failing_app(1, 0, 8);
    let addr = serve(state.clone()).await;
    let aborted_before = state.scheduler.stats().aborted_error;
    let disc_before = state.scheduler.stats().aborted_disconnected;

    let mut s = post_raw(addr, MESSAGES, &request_json(32, true)).await;
    let text = read_all(&mut s, 20).await;
    assert_eq!(status_of(&text), 200, "SSE のエラーは HTTP 200: {text}");

    let frames = sse_frames(body_of(&text));
    let ty = types(&frames);
    assert_eq!(
        ty,
        vec!["message_start", "content_block_start", "error"],
        "prefill 失敗の列: {ty:?}"
    );
    let err = assert_error_frame(&frames[2].1);
    assert_eq!(err["type"], "api_error", "エンジン起因の失敗: {err}");
    assert!(
        err["message"].as_str().unwrap().contains(FAIL_MSG),
        "クライアント本文に原因が無い: {err}"
    );
    // open 中の text block は閉じない (content_block_stop を出さない)
    assert!(
        !ty.contains(&"content_block_stop"),
        "error 経路で block を閉じている: {ty:?}"
    );
    // 生成 0 トークンなので forward は 1 回だけ
    assert_eq!(calls.load(Ordering::SeqCst), 1, "prefill は 1 forward");

    // スロットは解放され、打ち切りは aborted_error に計上される
    wait_in_flight(&state, 0, 10).await;
    wait_slot_busy(&state, 0, 10).await;
    assert!(
        state.scheduler.stats().aborted_error > aborted_before,
        "エラー終了が aborted_error に計上されていない"
    );
    assert_eq!(
        state.scheduler.stats().aborted_disconnected,
        disc_before,
        "クライアントは切断していないのに disconnected に計上された"
    );

    // 後続リクエストは通る (スロット漏れ・エンジン状態の汚染が無い)。
    // 同じ app のモデルは 2 回目以降の forward が成功する。
    let mut s2 = post_raw(addr, MESSAGES, &request_json(4, false)).await;
    let text2 = read_all(&mut s2, 20).await;
    assert_eq!(status_of(&text2), 200, "後続リクエストが失敗: {text2}");
    let v: Value = serde_json::from_str(body_of(&text2)).expect("後続応答が JSON でない");
    assert_eq!(v["type"], "message", "後続応答: {v}");
    assert_eq!(v["usage"]["output_tokens"], 4, "後続応答: {v}");
}

// ---------------------------------------------------------------------------
// 2. decode 失敗 (delta 送信後 = mid-stream)
// ---------------------------------------------------------------------------

/// prefill が成功した後の decode で失敗すると、送信済みの delta の後に
/// `error` が来る。`message_delta` (stop_reason / usage) は来ないので、
/// 途中で失敗したストリームからは stop_reason も output_tokens も読めない
/// — これは意図した契約 (error が終端) であることをここで固定する。
#[tokio::test]
async fn decode_error_ends_stream_with_error_event_after_deltas() {
    // 1 = prefill、2 = 最初の decode、3 = 2 個目の decode で失敗
    let (state, calls) = failing_app(3, 0, 8);
    let addr = serve(state.clone()).await;
    let aborted_before = state.scheduler.stats().aborted_error;

    let mut s = post_raw(addr, MESSAGES, &request_json(32, true)).await;
    let text = read_all(&mut s, 20).await;
    assert_eq!(status_of(&text), 200, "SSE のエラーは HTTP 200: {text}");

    let frames = sse_frames(body_of(&text));
    let ty = types(&frames);
    assert_eq!(ty[0], "message_start", "列: {ty:?}");
    assert_eq!(ty[1], "content_block_start", "列: {ty:?}");
    assert_eq!(*ty.last().unwrap(), "error", "error が終端でない: {ty:?}");
    // prefill が最初のトークンの delta を出し、decode 1 回目の分で 2 個。
    // 3 回目の forward で失敗するので、その前の delta は 2 個で止まる。
    let deltas = ty.iter().filter(|t| **t == "content_block_delta").count();
    assert_eq!(deltas, 2, "失敗前の delta 数: {ty:?}");
    assert!(
        !ty.contains(&"message_delta"),
        "error 経路で message_delta を出している: {ty:?}"
    );
    assert!(
        !ty.contains(&"message_stop"),
        "error 経路で message_stop を出している: {ty:?}"
    );
    assert!(
        !ty.contains(&"content_block_stop"),
        "error 経路で block を閉じている: {ty:?}"
    );

    let err = assert_error_frame(&frames[frames.len() - 1].1);
    assert_eq!(err["type"], "api_error", "エンジン起因の失敗: {err}");
    assert!(
        err["message"].as_str().unwrap().contains(FAIL_MSG),
        "クライアント本文に原因が無い: {err}"
    );

    assert_eq!(calls.load(Ordering::SeqCst), 3, "forward 回数");
    wait_in_flight(&state, 0, 10).await;
    wait_slot_busy(&state, 0, 10).await;
    assert!(
        state.scheduler.stats().aborted_error > aborted_before,
        "エラー終了が aborted_error に計上されていない"
    );
}

// ---------------------------------------------------------------------------
// 3. error.type のパリティ (SSE vs 非ストリーム)
// ---------------------------------------------------------------------------

/// スロット枯渇 (admit 失敗) は、非ストリームでは 429 `rate_limit_error`。
/// SSE でも同じ `error.type` / 同じ本文でなければならない (旧実装は SSE だけ
/// `api_error` 固定だった)。ストリームの HTTP ステータスはプリアンブルを
/// 送ってしまう都合で 200 のままだが、種別はプロトコル内で一致させる。
///
/// 枯渇は「エンジンに直接 install したセッションが唯一のスロットを握る」形で
/// 作る (2 リクエストの競合に頼らない — ワーカーの pull 順で結果が揺れる)。
#[tokio::test]
async fn admit_failure_error_type_matches_nonstream() {
    force_single_slot();
    let (state, _calls) = failing_app(usize::MAX, 0, 8);
    assert_eq!(
        state.engine.lock().unwrap().slot_count(),
        1,
        "DENNO_BATCH_SLOTS=1 が効いていない"
    );
    // 唯一のスロットを直接握る (ワーカーの admit は必ず失敗する)
    let mut held = {
        let mut engine = state.engine.lock().unwrap();
        let mut sess = engine
            .begin_chat(
                None,
                &[ChatMessage {
                    role: "user".into(),
                    content: "t0".into(),
                }],
                &GenParams {
                    max_tokens: 4,
                    temperature: Some(0.0),
                    ..Default::default()
                },
            )
            .expect("begin_chat");
        engine.install_session(&mut sess).expect("install_session");
        sess
    };
    wait_slot_busy(&state, 1, 10).await;
    let addr = serve(state.clone()).await;

    // 1 件目 (stream): admit 失敗 → error イベントで終わる
    let mut s = post_raw(addr, MESSAGES, &request_json(8, true)).await;
    let text = read_all(&mut s, 20).await;
    assert_eq!(status_of(&text), 200, "SSE のエラーは HTTP 200: {text}");
    let frames = sse_frames(body_of(&text));
    let ty = types(&frames);
    assert_eq!(ty, vec!["error"], "admit 失敗の列: {ty:?}");
    let stream_err = assert_error_frame(&frames[0].1).clone();
    assert_eq!(
        stream_err["type"], "rate_limit_error",
        "スロット枯渇の SSE error.type が非ストリームと違う: {stream_err}"
    );
    let stream_msg = stream_err["message"].as_str().unwrap().to_string();
    assert!(
        stream_msg.contains("KV cache slots are busy"),
        "本文に枯渇の条件が無い: {stream_msg}"
    );

    // 2 件目 (非ストリーム): 同じ失敗が 429 + 同じ error.type / 本文になる
    let mut s2 = post_raw(addr, MESSAGES, &request_json(8, false)).await;
    let text2 = read_all(&mut s2, 20).await;
    assert_eq!(status_of(&text2), 429, "非ストリームの枯渇は 429: {text2}");
    let v: Value = serde_json::from_str(body_of(&text2)).expect("ボディが JSON でない");
    assert_eq!(v["type"], "error", "{v}");
    assert_eq!(v["error"]["type"], "rate_limit_error", "{v}");
    assert_eq!(
        v["error"]["message"].as_str().unwrap(),
        stream_msg,
        "同じ失敗なのに SSE と非ストリームで本文が違う"
    );

    // 後片付け: 握っていたスロットを返す
    state.engine.lock().unwrap().release_session(&mut held);
    wait_slot_busy(&state, 0, 10).await;
}

// ---------------------------------------------------------------------------
// 4. 途中キャンセル (最初の delta 前 = プリアンブル直後)
// ---------------------------------------------------------------------------

/// プリアンブルだけ受けて切断した場合、error イベントは書かれず (送信先が
/// 既に無い)、`aborted_disconnected` に計上されてスロットが返る。
/// 後続リクエストは正常な完全ストリームになる (エラー経路の状態が残らない)。
#[tokio::test]
async fn cancel_after_preamble_aborts_without_error_event() {
    // EOS を出さないので、切断しなければ終わらない長さの生成
    let (state, _calls) = failing_app(usize::MAX, 20, 8);
    let addr = serve(state.clone()).await;
    let disc_before = state.scheduler.stats().aborted_disconnected;
    let err_before = state.scheduler.stats().aborted_error;

    let mut s = post_raw(addr, MESSAGES, &request_json(400, true)).await;
    let mut buf = String::new();
    assert!(
        read_until(&mut s, &mut buf, "content_block_start", 10).await,
        "プリアンブルが届かない: {buf}"
    );
    assert!(
        !buf.contains("content_block_delta"),
        "delta まで読んでしまった (最初の delta 前の切断になっていない): {buf}"
    );
    assert_eq!(state.scheduler.in_flight(), 1);
    drop(s); // クライアント切断

    wait_in_flight(&state, 0, 10).await;
    wait_slot_busy(&state, 0, 10).await;
    assert!(
        state.scheduler.stats().aborted_disconnected > disc_before,
        "切断が aborted_disconnected に計上されていない"
    );
    assert_eq!(
        state.scheduler.stats().aborted_error,
        err_before,
        "切断なのに error 終了に計上された"
    );

    // 後続は正常な完全ストリーム (message_stop で終わる)
    let mut s2 = post_raw(addr, MESSAGES, &request_json(2, true)).await;
    let text = read_all(&mut s2, 20).await;
    assert_eq!(status_of(&text), 200, "{text}");
    let ty: Vec<String> = sse_frames(body_of(&text))
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    assert!(
        !ty.iter().any(|t| t == "error"),
        "後続ストリームに error がある: {ty:?}"
    );
    assert_eq!(
        ty.last().map(|s| s.as_str()),
        Some("message_stop"),
        "後続ストリームが正常終端していない: {ty:?}"
    );
}
