//! task 3334: ストリーミング / 非ストリーミング混在 40 本の同時実行で、
//! 半数をランダムな段階で切断したときの `/metrics` 計数・`/ready` の `in_flight`・
//! future の非ハングを監査する。
//!
//! 構成 (決定論):
//!
//! - 1 サーバー (1 Scheduler / 4 KV スロット / max_queue = 64) に 40 本を一斉投入する。
//!   - 20 本は完走させる (3 プロトコル x stream / 非 stream、`max_tokens = 8`)。
//!   - 20 本は切断する (同 6 種、`max_tokens = 400`。切断しなければ数秒かかる長さ)。
//! - 切断段階は固定シードの乱数 (`StdRng::seed_from_u64`) で 3 段階から選ぶ:
//!   - `Early`  : 送信直後 (待ち行列中 / 受付直後) に socket を drop。
//!   - `Mid`    : 最初のイベント (SSE / NDJSON) を 1 本受けてから drop。
//!                 非 stream は応答ヘッダが完了時まで出ないため固定遅延で代替する。
//!   - `Late`   : 3 本目のイベントを受けてから drop (非 stream はより長い遅延)。
//!
//! 固定する不変条件:
//!
//! - 会計が厳密: `completed == 20` / `aborted_disconnected == 20` /
//!   `aborted_timeout == 0` / `aborted_error == 0` (二重計上も取りこぼしも無い)。
//! - `/metrics` の `denno_requests_completed_total` が完走数ぶんだけ増え、
//!   `denno_requests_aborted_total{reason="disconnected"}` が切断数と一致する。
//! - 実行中も `denno_requests_in_flight <= MAX_ACTIVE_SESSIONS` /
//!   `denno_requests_queued <= max_queue` / `/ready` の `in_flight` / `pending` が
//!   同じ上限内で、少なくとも 1 回は生成が実際に並行していた (>= 2)。
//! - 完了後は `in_flight == 0` / `pending == 0` / `denno_requests_*` ゲージ 0 /
//!   `/ready` の `in_flight == 0` / KV スロット busy・reserved 0。
//! - ハングした future が無い: 全クライアントタスクが期限内に join でき、後続の
//!   stream / 非 stream リクエストが通常どおり完走する。
//!
//! モデルは既存の統合テストと同じ決定論ダミー (EOS を出さず `max_tokens` で停止)。
//! 実 TCP (127.0.0.1:0) を使い、切断は socket drop で起こす (hyper の
//! handler キャンセル / 応答ボディ drop を実際に踏む)。

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Scheduler, MAX_ACTIVE_SESSIONS};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout, Instant};
use tower::ServiceExt;

/// 1 応答の上限 (deadlock を失敗として表面化させる)。
const WAIT: Duration = Duration::from_secs(60);
/// 1 forward の遅延。完走 8 トークン ≒ 36ms、切断対象 400 トークン ≒ 1.6s。
const FORWARD_DELAY: Duration = Duration::from_millis(4);
const MAX_QUEUE: usize = 64;
const CONTEXT: usize = 512;
const COMPLETE_MAX_TOKENS: usize = 8;
const CANCEL_MAX_TOKENS: usize = 400;

// ---------------------------------------------------------------------------
// 決定論モデル (EOS を出さない)
// ---------------------------------------------------------------------------

struct SlowNoEosModel {
    delay: Duration,
    ctx: usize,
}

impl Model for SlowNoEosModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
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

fn test_app() -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let model = Box::new(SlowNoEosModel {
        delay: FORWARD_DELAY,
        ctx: CONTEXT,
    });
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), MAX_QUEUE);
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

async fn serve(state: Arc<AppState>) -> std::net::SocketAddr {
    let app: Router = denno_server::router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

// ---------------------------------------------------------------------------
// リクエスト定義 (3 プロトコル x stream / 非 stream)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    AnthropicJson,
    AnthropicSse,
    OpenAiJson,
    OpenAiSse,
    OllamaJson,
    OllamaStream,
}

const ALL_KINDS: [Kind; 6] = [
    Kind::AnthropicJson,
    Kind::AnthropicSse,
    Kind::OpenAiJson,
    Kind::OpenAiSse,
    Kind::OllamaJson,
    Kind::OllamaStream,
];

impl Kind {
    fn is_stream(self) -> bool {
        matches!(
            self,
            Kind::AnthropicSse | Kind::OpenAiSse | Kind::OllamaStream
        )
    }

    fn path(self) -> &'static str {
        match self {
            Kind::AnthropicJson | Kind::AnthropicSse => "/v1/messages",
            Kind::OpenAiJson | Kind::OpenAiSse => "/v1/chat/completions",
            Kind::OllamaJson | Kind::OllamaStream => "/api/chat",
        }
    }

    /// ストリームの「1 本目のイベント」を数えるためのマーカー (イベントごとに 1 回)。
    fn stream_marker(self) -> &'static str {
        match self {
            Kind::AnthropicSse => "event: ",
            Kind::OpenAiSse => "data: ",
            Kind::OllamaStream => "\"done\":false",
            _ => panic!("非 stream に stream_marker は無い"),
        }
    }

    fn body(self, max_tokens: usize) -> String {
        let stream = self.is_stream();
        let v = match self {
            Kind::AnthropicJson | Kind::AnthropicSse => json!({
                "model": "denno-test",
                "system": "You are a test.",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
            }),
            Kind::OpenAiJson | Kind::OpenAiSse => json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
            }),
            Kind::OllamaJson | Kind::OllamaStream => json!({
                "model": "denno-test",
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "stream": stream,
            }),
        };
        v.to_string()
    }
}

// ---------------------------------------------------------------------------
// 生 HTTP クライアント
// ---------------------------------------------------------------------------

async fn post_raw(addr: std::net::SocketAddr, kind: Kind, max_tokens: usize) -> TcpStream {
    let body = kind.body(max_tokens);
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        kind.path(),
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    s
}

/// `needle` が `count` 回現れるまで読む (期限内に現れなければ false)。
async fn read_until_count(
    stream: &mut TcpStream,
    buf: &mut String,
    needle: &str,
    count: usize,
    secs: u64,
) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut tmp = [0u8; 4096];
    while buf.matches(needle).count() < count {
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

/// 応答バッファから本文を取り出す (チャンク転送のヘッダ行はそのまま含む)。
fn body_of(raw: &str) -> &str {
    raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("")
}

/// 完走応答を検証する (ステータス 200 + プロトコル固有の終端)。
fn validate_completed(kind: Kind, raw: &str) {
    assert!(
        raw.starts_with("HTTP/1.1 200"),
        "[{kind:?}] 200 でない: {:?}",
        &raw[..raw.len().min(120)]
    );
    let body = body_of(raw);
    match kind {
        Kind::AnthropicSse => {
            assert!(
                body.contains("event: message_start"),
                "[{kind:?}] message_start が無い"
            );
            assert!(
                body.contains("content_block_delta"),
                "[{kind:?}] delta が無い"
            );
            assert!(
                body.contains("event: message_stop"),
                "[{kind:?}] message_stop が無い"
            );
        }
        Kind::OpenAiSse => {
            assert!(
                body.contains("chat.completion.chunk"),
                "[{kind:?}] chunk が無い"
            );
            assert!(body.contains("data: [DONE]"), "[{kind:?}] [DONE] が無い");
        }
        Kind::OllamaStream => {
            assert!(body.contains("\"done\":false"), "[{kind:?}] 途中行が無い");
            assert!(body.contains("\"done\":true"), "[{kind:?}] 最終行が無い");
        }
        Kind::AnthropicJson => {
            let v: Value =
                serde_json::from_str(body.trim()).expect("Anthropic 本文が JSON ではない");
            assert_eq!(v["type"], "message", "body={v}");
            assert_eq!(
                v["usage"]["output_tokens"].as_u64(),
                Some(COMPLETE_MAX_TOKENS as u64)
            );
        }
        Kind::OpenAiJson => {
            let v: Value = serde_json::from_str(body.trim()).expect("OpenAI 本文が JSON ではない");
            assert_eq!(v["object"], "chat.completion", "body={v}");
            assert_eq!(
                v["usage"]["completion_tokens"].as_u64(),
                Some(COMPLETE_MAX_TOKENS as u64)
            );
        }
        Kind::OllamaJson => {
            let v: Value = serde_json::from_str(body.trim()).expect("Ollama 本文が JSON ではない");
            assert_eq!(v["done"], true, "body={v}");
            assert_eq!(v["eval_count"].as_u64(), Some(COMPLETE_MAX_TOKENS as u64));
        }
    }
}

// ---------------------------------------------------------------------------
// 切断段階
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    /// 送信直後 (待ち行列 / 受付直後) に切断。
    Early,
    /// 最初のイベントを受けてから切断 (非 stream は固定遅延)。
    Mid,
    /// 3 本目のイベントを受けてから切断 (非 stream はより長い遅延)。
    Late,
}

/// 非 stream の Mid / Late の代替遅延。切断対象は 400 トークン ≒ 1.6s なので
/// どちらも生成途中 (完走しない)。
fn nonstream_delay(stage: Stage) -> Duration {
    match stage {
        // 非 stream は応答ヘッダが完了時まで出ないため、受付 (submit) が確実に
        // 済む程度の遅延で代替する。切断対象は 400 トークン ≒ 1.6s なので
        // いずれも生成途中 (完走しない)。
        Stage::Early => Duration::from_millis(200),
        Stage::Mid => Duration::from_millis(300),
        Stage::Late => Duration::from_millis(450),
    }
}

/// 1 本を投入し、指定段階で切断する。
async fn run_cancel(addr: std::net::SocketAddr, kind: Kind, stage: Stage) -> (Kind, Stage) {
    let mut stream = post_raw(addr, kind, CANCEL_MAX_TOKENS).await;
    if kind.is_stream() {
        let mut buf = String::new();
        let want = match stage {
            Stage::Early => 0,
            Stage::Mid => 1,
            Stage::Late => 3,
        };
        if want > 0 {
            let ok = read_until_count(&mut stream, &mut buf, kind.stream_marker(), want, 20).await;
            assert!(
                ok,
                "[{kind:?}/{stage:?}] イベントが {want} 本届かない (切断段階の前提が崩れた): {:?}",
                &buf[..buf.len().min(200)]
            );
        } else {
            // 応答ヘッダ (SSE プリアンブル) まで読む = サーバーがリクエストを
            // 受理して handler が応答を返したことの確認。ここで切れば「待ち行列中 /
            // 生成開始直前」の切断になる。
            let ok = read_until_count(&mut stream, &mut buf, "\r\n\r\n", 1, 20).await;
            assert!(
                ok,
                "[{kind:?}/{stage:?}] 応答ヘッダが届かない (受付前?): {:?}",
                &buf[..buf.len().min(200)]
            );
        }
    } else {
        sleep(nonstream_delay(stage)).await;
    }
    drop(stream); // クライアント切断
    (kind, stage)
}

/// 1 本を投入して完走を待つ。
async fn run_complete(addr: std::net::SocketAddr, kind: Kind) -> Kind {
    let mut stream = post_raw(addr, kind, COMPLETE_MAX_TOKENS).await;
    let mut buf = Vec::new();
    timeout(WAIT, stream.read_to_end(&mut buf))
        .await
        .unwrap_or_else(|_| panic!("[{kind:?}] 完走応答が {WAIT:?} 以内に終わらない (ハング)"))
        .unwrap();
    validate_completed(kind, &String::from_utf8_lossy(&buf));
    kind
}

// ---------------------------------------------------------------------------
// 監視ヘルパ
// ---------------------------------------------------------------------------

fn gauge(text: &str, name: &str) -> u64 {
    let prefix = format!("{name} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{name} が /metrics に無い"))
}

fn labeled(text: &str, name: &str, label: &str) -> u64 {
    let prefix = format!("{name}{{{label}}} ");
    text.lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{name}{{{label}}} が /metrics に無い"))
}

async fn get_text(app: &Router, uri: &str) -> String {
    let req = axum::http::Request::builder()
        .method("GET")
        .uri(uri)
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), axum::http::StatusCode::OK, "{uri}");
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    String::from_utf8_lossy(&bytes).to_string()
}

async fn get_json(app: &Router, uri: &str) -> Value {
    let body = get_text(app, uri).await;
    serde_json::from_str(&body).unwrap_or_else(|e| panic!("{uri} が JSON ではない ({e}): {body:?}"))
}

#[derive(Default)]
struct MonitorResult {
    ready_samples: usize,
    max_in_flight: u64,
    max_pending: u64,
    max_metric_in_flight: u64,
    max_metric_queued: u64,
}

async fn monitor(app: Router, stop: Arc<AtomicUsize>) -> MonitorResult {
    let mut r = MonitorResult::default();
    let mut tick = 0usize;
    while stop.load(Ordering::SeqCst) == 0 {
        let ready = get_json(&app, "/ready").await;
        assert_eq!(ready["status"], "ready", "/ready={ready}");
        assert_eq!(ready["draining"], false, "/ready={ready}");
        let in_flight = ready["in_flight"].as_u64().expect("in_flight が数値でない");
        let pending = ready["pending"].as_u64().expect("pending が数値でない");
        assert!(
            in_flight <= MAX_ACTIVE_SESSIONS as u64,
            "/ready の in_flight が上限超過: {in_flight} > {MAX_ACTIVE_SESSIONS}"
        );
        assert!(
            pending <= MAX_QUEUE as u64,
            "/ready の pending が上限超過: {pending}"
        );
        r.ready_samples += 1;
        r.max_in_flight = r.max_in_flight.max(in_flight);
        r.max_pending = r.max_pending.max(pending);

        if tick % 3 == 0 {
            let m = get_text(&app, "/metrics").await;
            let m_in_flight = gauge(&m, "denno_requests_in_flight");
            let m_queued = gauge(&m, "denno_requests_queued");
            assert!(
                m_in_flight <= MAX_ACTIVE_SESSIONS as u64,
                "/metrics の in_flight が上限超過: {m_in_flight}"
            );
            assert!(
                m_queued <= MAX_QUEUE as u64,
                "/metrics の queued が上限超過: {m_queued}"
            );
            r.max_metric_in_flight = r.max_metric_in_flight.max(m_in_flight);
            r.max_metric_queued = r.max_metric_queued.max(m_queued);
        }
        tick += 1;
        sleep(Duration::from_millis(5)).await;
    }
    r
}

// ---------------------------------------------------------------------------
// 本体
// ---------------------------------------------------------------------------

/// 40 本 (完走 20 + ランダム段階で切断 20) を一斉投入し、計数 / ゲージ /
/// future の非ハングを固定する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_cancel_keeps_metrics_and_ready_consistent() {
    let state = test_app();
    let app = denno_server::router(state.clone());
    let addr = serve(state.clone()).await;

    // 事前スナップショット (プロセス共有カウンタの基準値)。
    let before = get_text(&app, "/metrics").await;
    let completed_before = gauge(&before, "denno_requests_completed_total");

    // 40 本の計画: 完走 20 / 切断 20 を 6 種に巡回で割り当て、固定シードで混ぜる。
    let mut rng = StdRng::seed_from_u64(3334);
    let mut plan: Vec<(Kind, bool)> = Vec::with_capacity(40);
    for i in 0..20usize {
        plan.push((ALL_KINDS[i % ALL_KINDS.len()], false));
        plan.push((ALL_KINDS[(i + 2) % ALL_KINDS.len()], true));
    }
    plan.shuffle(&mut rng);
    // 切断段階は切断対象だけに別の固定シード乱数で割り当てる。
    let mut stage_rng = StdRng::seed_from_u64(3334_0001);
    let stages: Vec<Stage> = plan
        .iter()
        .filter(|(_, cancel)| *cancel)
        .map(|_| match stage_rng.gen_range(0..3u8) {
            0 => Stage::Early,
            1 => Stage::Mid,
            _ => Stage::Late,
        })
        .collect();

    // 監視タスク (実時間で /ready と /metrics を観測する)。
    let stop = Arc::new(AtomicUsize::new(0));
    let mon = {
        let app = app.clone();
        let stop = stop.clone();
        tokio::spawn(monitor(app, stop))
    };

    // 一斉投入。
    let mut complete_tasks = Vec::new();
    let mut cancel_tasks = Vec::new();
    let mut stage_iter = stages.into_iter();
    for (kind, cancel) in plan {
        if cancel {
            let stage = stage_iter.next().expect("切断段階の割り当てが足りない");
            cancel_tasks.push((kind, stage, tokio::spawn(run_cancel(addr, kind, stage))));
        } else {
            complete_tasks.push((kind, tokio::spawn(run_complete(addr, kind))));
        }
    }
    assert_eq!(complete_tasks.len(), 20, "完走本数が 20 でない");
    assert_eq!(cancel_tasks.len(), 20, "切断本数が 20 でない");

    // 全 future が期限内に join する (= ハングした future が無い)。
    let mut stage_hist: BTreeMap<Stage, usize> = BTreeMap::new();
    let mut cancel_kind_hist: BTreeMap<Kind, usize> = BTreeMap::new();
    for (kind, stage, h) in cancel_tasks {
        let (k, s) = timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| {
                panic!("[{kind:?}/{stage:?}] 切断タスクが {WAIT:?} 以内に終わらない")
            })
            .unwrap();
        assert_eq!((k, s), (kind, stage), "切断タスクの戻り値が一致しない");
        *stage_hist.entry(s).or_default() += 1;
        *cancel_kind_hist.entry(k).or_default() += 1;
    }
    for (kind, h) in complete_tasks {
        let k = timeout(WAIT, h)
            .await
            .unwrap_or_else(|_| panic!("[{kind:?}] 完走タスクが {WAIT:?} 以内に終わらない"))
            .unwrap();
        assert_eq!(k, kind);
    }

    // 3 段階すべてを踏み、stream / 非 stream の切断を両方含む。
    assert_eq!(
        stage_hist.len(),
        3,
        "切断段階が 3 種そろっていない: {stage_hist:?}"
    );
    for stage in [Stage::Early, Stage::Mid, Stage::Late] {
        assert!(
            stage_hist.get(&stage).copied().unwrap_or(0) >= 1,
            "段階 {stage:?} の切断が無い: {stage_hist:?}"
        );
    }
    assert!(
        cancel_kind_hist.keys().any(|k| k.is_stream()),
        "stream の切断が無い: {cancel_kind_hist:?}"
    );
    assert!(
        cancel_kind_hist.keys().any(|k| !k.is_stream()),
        "非 stream の切断が無い: {cancel_kind_hist:?}"
    );

    stop.store(1, Ordering::SeqCst);
    let mon = timeout(WAIT, mon)
        .await
        .expect("監視タスクが終わらない")
        .unwrap();

    // 実際に並行していた (単なる直列実行では混在負荷を検証できない)。
    assert!(
        mon.max_in_flight >= 2,
        "2 本以上が同時進行していない: max /ready in_flight = {}",
        mon.max_in_flight
    );
    assert!(
        mon.ready_samples > 0,
        "実行中に /ready を 1 回も観測できていない"
    );
    assert!(
        mon.max_metric_in_flight <= MAX_ACTIVE_SESSIONS as u64,
        "metrics の in_flight が上限超過: {}",
        mon.max_metric_in_flight
    );
    assert!(
        mon.max_metric_queued <= MAX_QUEUE as u64,
        "metrics の queued が上限超過: {}",
        mon.max_metric_queued
    );

    // --- 会計 (Scheduler 統計): 完走 20 / 切断 20 / 期限・エラー 0 ---
    let st = state.scheduler.stats();
    assert_eq!(st.completed, 20, "完走計数が 20 でない: {st:?}");
    assert_eq!(st.aborted_disconnected, 20, "切断計数が 20 でない: {st:?}");
    assert_eq!(st.aborted_timeout, 0, "期限打ち切りが混ざった: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラー打ち切りが混ざった: {st:?}");
    assert_eq!(
        st.completed + st.aborted_disconnected + st.aborted_timeout + st.aborted_error,
        40,
        "終端計数の合計が受付数 40 と一致しない: {st:?}"
    );

    // --- 完了後の /metrics / /ready / KV スロット ---
    let after = get_text(&app, "/metrics").await;
    assert_eq!(
        gauge(&after, "denno_requests_completed_total") - completed_before,
        20,
        "completed_total の増分が 20 でない"
    );
    assert_eq!(
        labeled(
            &after,
            "denno_requests_aborted_total",
            "reason=\"disconnected\""
        ),
        20,
        "aborted{{reason=disconnected}} が 20 でない"
    );
    assert_eq!(
        labeled(&after, "denno_requests_aborted_total", "reason=\"timeout\""),
        0,
        "aborted{{reason=timeout}} が 0 でない"
    );
    assert_eq!(
        labeled(&after, "denno_requests_aborted_total", "reason=\"error\""),
        0,
        "aborted{{reason=error}} が 0 でない"
    );
    assert_eq!(
        gauge(&after, "denno_requests_in_flight"),
        0,
        "in_flight ゲージが 0 でない"
    );
    assert_eq!(
        gauge(&after, "denno_requests_queued"),
        0,
        "queued ゲージが 0 でない"
    );

    assert_eq!(
        state.scheduler.in_flight(),
        0,
        "scheduler in_flight が 0 でない"
    );
    assert_eq!(
        state.scheduler.pending(),
        0,
        "scheduler pending が 0 でない"
    );

    let ready = get_json(&app, "/ready").await;
    assert_eq!(ready["status"], "ready", "ready={ready}");
    assert_eq!(
        ready["in_flight"], 0,
        "ready in_flight が 0 でない: {ready}"
    );
    assert_eq!(ready["pending"], 0, "ready pending が 0 でない: {ready}");

    let stats = get_json(&app, "/v1/cache/stats").await;
    assert_eq!(
        stats["kv_slots_busy"].as_u64(),
        Some(0),
        "busy スロットが残っている: {stats}"
    );
    assert!(
        stats["kv_slots"].as_u64().unwrap_or(0) > 0,
        "kv_slots={stats}"
    );

    // --- ハングした future が無い: 後続の stream / 非 stream が完走する ---
    for kind in [Kind::AnthropicSse, Kind::OpenAiSse, Kind::OllamaStream] {
        let mut s = post_raw(addr, kind, 4).await;
        let mut buf = Vec::new();
        timeout(Duration::from_secs(20), s.read_to_end(&mut buf))
            .await
            .unwrap_or_else(|_| panic!("後続 [{kind:?}] が完了しない (ワーカーが詰まっている)"))
            .unwrap();
        let raw = String::from_utf8_lossy(&buf);
        assert!(
            raw.starts_with("HTTP/1.1 200"),
            "後続 [{kind:?}] が 200 でない"
        );
    }
    for kind in [Kind::AnthropicJson, Kind::OpenAiJson, Kind::OllamaJson] {
        let mut s = post_raw(addr, kind, 4).await;
        let mut buf = Vec::new();
        timeout(Duration::from_secs(20), s.read_to_end(&mut buf))
            .await
            .unwrap_or_else(|_| panic!("後続 [{kind:?}] が完了しない (ワーカーが詰まっている)"))
            .unwrap();
        assert!(
            String::from_utf8_lossy(&buf).starts_with("HTTP/1.1 200"),
            "後続 [{kind:?}] が 200 でない"
        );
    }
    assert_eq!(
        state.scheduler.in_flight(),
        0,
        "後続後に in_flight が残った"
    );
    assert_eq!(state.scheduler.pending(), 0, "後続後に pending が残った");
}
