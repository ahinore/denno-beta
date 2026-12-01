//! Task 2456: キュー待ち期限 (`Limits::admit`)・リクエスト壁時計期限
//! (`Limits::request`) の執行と、期限まわりのエラー封筒 (503 / 504 / 500) の
//! プロトコル別整合を監査する。実装は `src/scheduler.rs` の
//! `admit_job` / `expired` / `send_error` と `src/lib.rs` の
//! `ApiError::from_anyhow` / `response_wait_timeout`、各ハンドラ
//! (`messages` / `openai::chat_completions` / `ollama::chat`)。
//!
//! 監査で固定する契約:
//!
//! 1. **キュー待ち期限はスロットを取らない**: `Limits::admit` を超えて待った
//!    ジョブは `admit()` (KV スロット install) より前に打ち切られ、`in_flight` /
//!    `pending` / `slot_busy_count()` が 0 に戻る。エラー本文は
//!    `queue/slot wait` を含み、計数は `aborted_timeout` にだけ入る。
//! 2. **リクエスト壁時計期限はステップ境界で打ち切る**: `Limits::request` を
//!    超えた生成は KV スロットを解放し、`aborted_timeout` に計上される。
//!    期限無効 (0) は従来どおり完走する (`response_wait_timeout` の分岐も固定)。
//! 3. **封筒はプロトコル別に正しい形**:
//!    - スケジューラ起点の期限 (キュー待ち / 壁時計) → **500**。Anthropic は
//!      `{"type":"error","error":{"type","message"}}`、OpenAI は
//!      `{"error":{message,type,param,code}}` で `type=server_error`、Ollama は
//!      `{"error":"..."}`。503 / 504 ではない (過負荷・上流待ちとは別区分)。
//!    - キュー満杯 (503/429) → Anthropic 503 `overloaded_error` + `Retry-After`、
//!      OpenAI 429 `rate_limit_exceeded` + `Retry-After`、Ollama 503 + `Retry-After`。
//!    - ハンドラ期限 (504) → 3 経路とも 504 + プロトコル別封筒。
//! 4. **ストリーム経路も同じ**: SSE / NDJSON では期限打ち切りが error イベント
//!    (Anthropic `type=error` / OpenAI `server_error` / Ollama `{"error":...}`)
//!    として流れ、スロットは解放される。
//!
//! 決定論性: 待ち時間は「十分に長い」方向へだけ固定 sleep し、状態遷移は
//! `in_flight()` / `pending()` / `stats()` / `slot_busy_count()` を期限付きで
//! ポーリングして観測する。ワーカーを意図的に止めるときはエンジン Mutex を
//! テストが保持する (admit の `build_run` がそこで止まる)。CPU のみ。
#![allow(clippy::await_holding_lock)] // テスト直列化ゲートをテスト全体で保持する (current_thread ランタイム)

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::ratelimit::RateLimiter;
use denno_server::{
    response_wait_timeout, AppState, CorsConfig, EngineInfo, Limits, RequestTimeouts, Scheduler,
    QUEUE_RETRY_AFTER_SECS, RESPONSE_WAIT_TIMEOUT,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const BODY_LIMIT: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// プロトコル
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proto {
    Anthropic,
    OpenAi,
    Ollama,
}

const PROTOCOLS: [Proto; 3] = [Proto::Anthropic, Proto::OpenAi, Proto::Ollama];

impl Proto {
    fn uri(self) -> &'static str {
        match self {
            Proto::Anthropic => "/v1/messages",
            Proto::OpenAi => "/v1/chat/completions",
            Proto::Ollama => "/api/chat",
        }
    }

    /// 各経路の最小の有効リクエスト。
    fn body(self, max_tokens: usize, stream: bool) -> Value {
        match self {
            Proto::Anthropic | Proto::OpenAi => json!({
                "model": "denno-test",
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
            }),
            Proto::Ollama => json!({
                "model": "denno-test",
                "stream": stream,
                "messages": [{"role": "user", "content": "t0"}],
                "options": {"num_predict": max_tokens, "temperature": 0.0},
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// モデル
// ---------------------------------------------------------------------------

/// 1 forward ごとに `delay` だけ眠る決定的モデル。`endless` のときは EOS を
/// 出さない (期限打ち切りまで生成を続けさせる)。
struct StepModel {
    delay: Duration,
    endless: bool,
}

impl Model for StepModel {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        if self.endless {
            &[]
        } else {
            &[DUMMY_EOS]
        }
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
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

// ---------------------------------------------------------------------------
// 状態 / ルータ / HTTP ヘルパ
// ---------------------------------------------------------------------------

fn state_with(model: Box<dyn Model>, max_queue: usize, limits: Limits) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(model, tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), max_queue, limits);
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

/// レート制限・ボディ期限を無効にし、リクエスト期限だけ明示したルータ。
fn app_with(state: Arc<AppState>, timeouts: RequestTimeouts) -> Router {
    denno_server::router_with_request_timeouts(
        state,
        CorsConfig::default(),
        RateLimiter::disabled(),
        BODY_LIMIT,
        timeouts,
    )
}

fn post(proto: Proto, body: Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(proto.uri())
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap()
}

/// リクエストを 1 本送り、応答を最後まで読む (ストリームも閉じるまで読む)。
async fn send(app: &Router, proto: Proto, body: Value) -> (StatusCode, HeaderMap, String) {
    let resp = tokio::time::timeout(
        Duration::from_secs(30),
        app.clone().oneshot(post(proto, body)),
    )
    .await
    .expect("30s 以内に応答ヘッダが返らない (サーバが無応答)")
    .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = tokio::time::timeout(Duration::from_secs(30), resp.into_body().collect())
        .await
        .expect("30s 以内に応答ボディが終わらない (打ち切りが効いていない)")
        .expect("応答ボディの読み取りに失敗")
        .to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn content_type(headers: &HeaderMap) -> String {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn retry_after(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
}

fn wait_until(mut cond: impl FnMut() -> bool, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    cond()
}

fn wait_idle(state: &Arc<AppState>, secs: u64) -> bool {
    wait_until(
        || state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0,
        secs,
    )
}

fn slot_busy(state: &Arc<AppState>) -> usize {
    state.engine.lock().unwrap().slot_busy_count()
}

// ---------------------------------------------------------------------------
// 封筒の検証 (非ストリーム応答)
// ---------------------------------------------------------------------------

/// プロトコル別の封筒の形を検証し、本文メッセージを返す。
/// `expect_type` は Anthropic / OpenAI の `error.type` (Ollama は無視)。
fn assert_envelope(
    label: &str,
    proto: Proto,
    status: StatusCode,
    headers: &HeaderMap,
    text: &str,
    expect_type: &str,
) -> String {
    assert_ne!(
        status,
        StatusCode::OK,
        "{label}/{proto:?}: エラー条件で 200"
    );
    assert!(
        content_type(headers).starts_with("application/json"),
        "{label}/{proto:?}: Content-Type が JSON でない: {:?}",
        content_type(headers)
    );
    let v: Value = serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("{label}/{proto:?}: 本文が JSON でない ({e}): {text}"));
    match proto {
        Proto::Anthropic => {
            assert_eq!(v["type"], "error", "{label}/Anthropic: 外枠が無い: {v}");
            assert_eq!(v["error"]["type"], expect_type, "{label}/Anthropic: {v}");
            let msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(!msg.is_empty(), "{label}/Anthropic: message が空: {v}");
            let keys = v["error"]
                .as_object()
                .expect("error がオブジェクトでない")
                .keys()
                .count();
            assert_eq!(keys, 2, "{label}/Anthropic: キーは type/message だけ: {v}");
            msg.to_string()
        }
        Proto::OpenAi => {
            assert!(
                v.get("type").is_none(),
                "{label}/OpenAI: top-level type を出してはいけない: {v}"
            );
            assert_eq!(v["error"]["type"], expect_type, "{label}/OpenAI: {v}");
            let msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(!msg.is_empty(), "{label}/OpenAI: message が空: {v}");
            assert!(
                v["error"].get("param").is_some(),
                "{label}/OpenAI: param 無し: {v}"
            );
            assert!(v["error"]["param"].is_null(), "{label}/OpenAI: {v}");
            assert!(
                v["error"].get("code").is_some(),
                "{label}/OpenAI: code 無し: {v}"
            );
            assert!(v["error"]["code"].is_null(), "{label}/OpenAI: {v}");
            let keys = v
                .as_object()
                .expect("封筒がオブジェクトでない")
                .keys()
                .count();
            assert_eq!(keys, 1, "{label}/OpenAI: 封筒は error 1 キー: {v}");
            msg.to_string()
        }
        Proto::Ollama => {
            let msg = v["error"].as_str().unwrap_or("");
            assert!(
                !msg.is_empty(),
                "{label}/Ollama: error が非空文字列でない: {v}"
            );
            let keys = v
                .as_object()
                .expect("封筒がオブジェクトでない")
                .keys()
                .count();
            assert_eq!(keys, 1, "{label}/Ollama: 封筒は error 1 キー: {v}");
            msg.to_string()
        }
    }
}

// ---------------------------------------------------------------------------
// 0. response_wait_timeout の分岐 (lib.rs)
// ---------------------------------------------------------------------------

/// ハンドラの待ち上限は、期限無効なら従来値 (900s)、有効なら期限 + 30s。
/// これによりスケジューラ側の期限が先に発火して、期限超過を説明するエラーを
/// 返せる (ハンドラの 504 が先回りして握り潰さない)。
#[test]
fn response_wait_timeout_follows_request_budget() {
    let disabled = Limits::default();
    assert!(disabled.request.is_zero());
    assert_eq!(response_wait_timeout(disabled), RESPONSE_WAIT_TIMEOUT);
    assert_eq!(RESPONSE_WAIT_TIMEOUT, Duration::from_secs(900));

    let enabled = Limits {
        request: Duration::from_millis(250),
        ..Limits::default()
    };
    assert_eq!(
        response_wait_timeout(enabled),
        Duration::from_millis(250) + Duration::from_secs(30)
    );
}

// ---------------------------------------------------------------------------
// 1. キュー待ち期限: スロットを取らず、会計が 0 に戻る (直接スケジューラ)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_wait_timeout_takes_no_slots_and_returns_to_zero() {
    const N: usize = 8;
    let state = state_with(
        Box::new(StepModel {
            delay: Duration::ZERO,
            endless: false,
        }),
        16,
        Limits {
            admit: Duration::from_millis(80),
            ..Limits::default()
        },
    );
    let sched = &state.scheduler;

    // エンジン Mutex を保持してワーカーを admit の build_run で止める。
    let guard = state.engine.lock().unwrap();
    let mut rxs = Vec::new();
    for _ in 0..N {
        let rx = sched
            .submit_chat(
                None,
                vec![ChatMessage {
                    role: "user".into(),
                    content: "t0".into(),
                }],
                GenParams {
                    max_tokens: 2,
                    temperature: Some(0.0),
                    ..Default::default()
                },
                None,
                None,
                None,
            )
            .expect("max_queue=16 で拒否された");
        rxs.push(rx);
    }
    assert!(
        wait_until(|| sched.in_flight() == 1, 5),
        "ワーカーが 1 件目を pull しない (in_flight={})",
        sched.in_flight()
    );
    assert_eq!(sched.in_flight() + sched.pending(), N, "受付が計上されない");

    // admit 予算 (80ms) を確実に超えさせる。
    std::thread::sleep(Duration::from_millis(300));
    drop(guard);

    for (i, rx) in rxs.into_iter().enumerate() {
        let res = tokio::time::timeout(Duration::from_secs(30), rx)
            .await
            .unwrap_or_else(|_| panic!("{i} 件目が 30s 以内に返らない"))
            .unwrap_or_else(|_| panic!("{i} 件目の応答チャネルが落ちた"));
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("{i} 件目 (キュー待ち期限) が成功してしまった"),
        };
        assert!(
            format!("{err:#}").contains("queue/slot wait"),
            "{i} 件目の理由が想定外: {err:#}"
        );
    }

    assert!(wait_idle(&state, 10), "期限波の後に idle に戻らない");
    let st = sched.stats();
    assert_eq!(st.aborted_timeout, N, "期限計数が違う: {st:?}");
    assert_eq!(st.completed, 0, "{st:?}");
    assert_eq!(st.aborted_disconnected, 0, "{st:?}");
    assert_eq!(st.aborted_error, 0, "{st:?}");
    assert_eq!(slot_busy(&state), 0, "期限切れの待ち行列がスロットを取った");

    // 回復: 正常ジョブがスロットを取って完走する。
    let rx = sched
        .submit_chat(
            None,
            vec![ChatMessage {
                role: "user".into(),
                content: "t1".into(),
            }],
            GenParams {
                max_tokens: 2,
                temperature: Some(0.0),
                ..Default::default()
            },
            None,
            None,
            None,
        )
        .expect("回復ジョブが拒否された");
    let out = tokio::time::timeout(Duration::from_secs(20), rx)
        .await
        .expect("回復ジョブが 20s 以内に返らない")
        .expect("回復ジョブの応答チャネルが落ちた")
        .expect("回復ジョブがエラー");
    assert_eq!(out.output_tokens, 2);
    assert!(wait_idle(&state, 10));
    assert_eq!(slot_busy(&state), 0);
}

// ---------------------------------------------------------------------------
// 2. キュー待ち期限 (非ストリーム): 500 のプロトコル別封筒 + スロット解放
// ---------------------------------------------------------------------------

/// ワーカーをエンジン Mutex で止め、キュー待ち期限を超えさせて 3 プロトコルの
/// 封筒を検証する。期限は **500** で返り、503 / 504 ではない (過負荷・上流待ちと
/// の区別)。応答後はスロットが解放され、後続が完走する。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_wait_timeout_nonstream_envelope_is_protocol_native() {
    for proto in PROTOCOLS {
        let state = state_with(
            Box::new(StepModel {
                delay: Duration::ZERO,
                endless: false,
            }),
            8,
            Limits {
                admit: Duration::from_millis(80),
                ..Limits::default()
            },
        );
        let app = app_with(state.clone(), RequestTimeouts::disabled());

        let guard = state.engine.lock().unwrap();
        let app2 = app.clone();
        let handle = tokio::spawn(async move { send(&app2, proto, proto.body(2, false)).await });
        assert!(
            wait_until(|| state.scheduler.in_flight() == 1, 5),
            "{proto:?}: ワーカーがジョブを pull しない"
        );
        std::thread::sleep(Duration::from_millis(300));
        drop(guard);

        let (status, headers, text) = tokio::time::timeout(Duration::from_secs(30), handle)
            .await
            .expect("30s 以内に応答が返らない")
            .expect("HTTP タスクがパニックした");

        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{proto:?}: {text}"
        );
        assert_ne!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{proto:?}: キュー待ちは 503 ではない"
        );
        assert_ne!(
            status,
            StatusCode::GATEWAY_TIMEOUT,
            "{proto:?}: キュー待ちは 504 ではない"
        );
        let expect_type = match proto {
            Proto::Anthropic => "api_error",
            Proto::OpenAi => "server_error",
            Proto::Ollama => "",
        };
        let msg = assert_envelope("queue-wait", proto, status, &headers, &text, expect_type);
        assert!(
            msg.contains("queue/slot wait"),
            "{proto:?}: 理由が無い: {msg}"
        );

        assert!(wait_idle(&state, 10), "{proto:?}: 期限後に idle に戻らない");
        assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが漏れている");
        let st = state.scheduler.stats();
        assert_eq!(st.aborted_timeout, 1, "{proto:?}: {st:?}");
        assert_eq!(st.completed, 0, "{proto:?}: {st:?}");

        // 回復: 同じサーバーで短い要求が完走する。
        let (s, _, t) = send(&app, proto, proto.body(2, false)).await;
        assert_eq!(s, StatusCode::OK, "{proto:?}: 回復要求が失敗: {t}");
        assert!(wait_idle(&state, 10));
        assert_eq!(
            slot_busy(&state),
            0,
            "{proto:?}: 回復後にスロットが漏れている"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. キュー待ち期限 (ストリーム): error イベントのプロトコル別封筒
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_wait_timeout_stream_envelope_is_protocol_native() {
    for proto in PROTOCOLS {
        let state = state_with(
            Box::new(StepModel {
                delay: Duration::ZERO,
                endless: false,
            }),
            8,
            Limits {
                admit: Duration::from_millis(80),
                ..Limits::default()
            },
        );
        let app = app_with(state.clone(), RequestTimeouts::disabled());

        let guard = state.engine.lock().unwrap();
        let app2 = app.clone();
        let handle = tokio::spawn(async move { send(&app2, proto, proto.body(2, true)).await });
        assert!(
            wait_until(|| state.scheduler.in_flight() == 1, 5),
            "{proto:?}: ワーカーがジョブを pull しない"
        );
        std::thread::sleep(Duration::from_millis(300));
        drop(guard);

        let (status, _headers, body) = tokio::time::timeout(Duration::from_secs(30), handle)
            .await
            .expect("30s 以内にストリームが終わらない")
            .expect("HTTP タスクがパニックした");

        assert_eq!(
            status,
            StatusCode::OK,
            "{proto:?}: SSE/NDJSON は 200 で始まる: {body}"
        );
        assert!(
            body.contains("queue/slot wait"),
            "{proto:?}: 期限の理由がストリームに無い: {body}"
        );
        match proto {
            Proto::Anthropic => {
                assert!(body.contains("\"type\":\"error\""), "Anthropic: {body}");
                assert!(body.contains("\"api_error\""), "Anthropic: {body}");
            }
            Proto::OpenAi => {
                assert!(body.contains("\"error\""), "OpenAI: {body}");
                assert!(body.contains("\"server_error\""), "OpenAI: {body}");
            }
            Proto::Ollama => {
                assert!(body.contains("{\"error\":"), "Ollama: {body}");
            }
        }

        assert!(wait_idle(&state, 10), "{proto:?}: 期限後に idle に戻らない");
        assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが漏れている");
        assert_eq!(state.scheduler.stats().aborted_timeout, 1, "{proto:?}");
    }
}

// ---------------------------------------------------------------------------
// 4. リクエスト壁時計期限 (非ストリーム): 500 の封筒 + スロット解放
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_wall_clock_timeout_nonstream_envelope_is_protocol_native() {
    for proto in PROTOCOLS {
        // 1 forward 5ms で 400 トークン → 2s 級。期限 150ms を確実に超える。
        let state = state_with(
            Box::new(StepModel {
                delay: Duration::from_millis(5),
                endless: true,
            }),
            8,
            Limits {
                request: Duration::from_millis(150),
                ..Limits::default()
            },
        );
        let app = app_with(state.clone(), RequestTimeouts::disabled());

        let (status, headers, text) = send(&app, proto, proto.body(400, false)).await;
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{proto:?}: {text}"
        );
        assert_ne!(
            status,
            StatusCode::GATEWAY_TIMEOUT,
            "{proto:?}: スケジューラ期限は 504 ではない"
        );
        let expect_type = match proto {
            Proto::Anthropic => "api_error",
            Proto::OpenAi => "server_error",
            Proto::Ollama => "",
        };
        let msg = assert_envelope("wall-clock", proto, status, &headers, &text, expect_type);
        assert!(
            msg.contains("timeout") && msg.contains("request wall clock"),
            "{proto:?}: 理由が無い: {msg}"
        );

        assert!(wait_idle(&state, 10), "{proto:?}: 期限後に idle に戻らない");
        assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが漏れている");
        let st = state.scheduler.stats();
        assert_eq!(st.aborted_timeout, 1, "{proto:?}: {st:?}");
        assert_eq!(st.completed, 0, "{proto:?}: {st:?}");

        // 期限内に収まる短い要求は通る (スロット解放の確認)。
        let (s, _, t) = send(&app, proto, proto.body(2, false)).await;
        assert_eq!(s, StatusCode::OK, "{proto:?}: 回復要求が失敗: {t}");
        assert!(wait_idle(&state, 10));
        assert_eq!(
            slot_busy(&state),
            0,
            "{proto:?}: 回復後にスロットが漏れている"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. リクエスト壁時計期限 (ストリーム): error イベント + スロット解放
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_wall_clock_timeout_stream_reports_protocol_error() {
    for proto in PROTOCOLS {
        let state = state_with(
            Box::new(StepModel {
                delay: Duration::from_millis(5),
                endless: true,
            }),
            8,
            Limits {
                request: Duration::from_millis(150),
                ..Limits::default()
            },
        );
        let app = app_with(state.clone(), RequestTimeouts::disabled());

        let (status, _headers, body) = send(&app, proto, proto.body(400, true)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{proto:?}: SSE/NDJSON は 200 で始まる"
        );
        assert!(
            body.contains("request wall clock"),
            "{proto:?}: 期限の理由がストリームに無い: {body}"
        );
        match proto {
            Proto::Anthropic => assert!(
                body.contains("\"type\":\"error\"") && body.contains("\"api_error\""),
                "Anthropic: {body}"
            ),
            Proto::OpenAi => assert!(body.contains("\"server_error\""), "OpenAI: {body}"),
            Proto::Ollama => assert!(body.contains("{\"error\":"), "Ollama: {body}"),
        }

        assert!(wait_idle(&state, 10), "{proto:?}: 期限後に idle に戻らない");
        assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが漏れている");
        assert_eq!(state.scheduler.stats().aborted_timeout, 1, "{proto:?}");
    }
}

// ---------------------------------------------------------------------------
// 6. キュー満杯 (503 / 429) の封筒 + Retry-After
// ---------------------------------------------------------------------------

/// `max_queue=1`。ワーカーを Mutex で止めたまま 1 本目を pull させ (in_flight=1)、
/// 2 本目で待ち行列を埋め、3 本目を確実に QueueFull にする (固定 sleep に頼らず
/// 状態をポーリングして順序を作る)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_full_envelope_is_protocol_native() {
    for proto in PROTOCOLS {
        let state = state_with(
            Box::new(StepModel {
                delay: Duration::ZERO,
                endless: false,
            }),
            1,
            Limits::default(),
        );
        let app = app_with(state.clone(), RequestTimeouts::disabled());

        let guard = state.engine.lock().unwrap();

        // 1 本目: ワーカーが pull して build_run で止まる。
        let app1 = app.clone();
        let h1 = tokio::spawn(async move { send(&app1, proto, proto.body(2, false)).await });
        assert!(
            wait_until(|| state.scheduler.in_flight() == 1, 5),
            "{proto:?}: 1 本目が pull されない"
        );
        // 2 本目: 待ち行列 (容量 1) を埋める。
        let app2 = app.clone();
        let h2 = tokio::spawn(async move { send(&app2, proto, proto.body(2, false)).await });
        assert!(
            wait_until(|| state.scheduler.pending() == 1, 5),
            "{proto:?}: 2 本目が待ち行列に入らない (pending={})",
            state.scheduler.pending()
        );

        // 3 本目: 容量超過 → 即座に過負荷応答。
        let (status, headers, text) = send(&app, proto, proto.body(2, false)).await;
        let expect_status = match proto {
            Proto::Anthropic => StatusCode::SERVICE_UNAVAILABLE,
            Proto::OpenAi => StatusCode::TOO_MANY_REQUESTS,
            Proto::Ollama => StatusCode::SERVICE_UNAVAILABLE,
        };
        assert_eq!(status, expect_status, "{proto:?}: {text}");
        assert_eq!(
            retry_after(&headers),
            Some(QUEUE_RETRY_AFTER_SECS),
            "{proto:?}: Retry-After が無い/違う: {text}"
        );
        let expect_type = match proto {
            Proto::Anthropic => "overloaded_error",
            Proto::OpenAi => "rate_limit_exceeded",
            Proto::Ollama => "",
        };
        let msg = assert_envelope("queue-full", proto, status, &headers, &text, expect_type);
        assert!(
            msg.contains("queue is full"),
            "{proto:?}: 理由が無い: {msg}"
        );

        // 保持していた Mutex を解放して、詰まっていた 2 本を完走させる。
        drop(guard);
        let (s1, _, t1) = tokio::time::timeout(Duration::from_secs(30), h1)
            .await
            .expect("1 本目が返らない")
            .expect("1 本目のタスクがパニック");
        let (s2, _, t2) = tokio::time::timeout(Duration::from_secs(30), h2)
            .await
            .expect("2 本目が返らない")
            .expect("2 本目のタスクがパニック");
        assert_eq!(s1, StatusCode::OK, "{proto:?}: 1 本目が失敗: {t1}");
        assert_eq!(s2, StatusCode::OK, "{proto:?}: 2 本目が失敗: {t2}");

        assert!(wait_idle(&state, 10), "{proto:?}: 飽和後に idle に戻らない");
        assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが漏れている");
        let st = state.scheduler.stats();
        assert_eq!(st.completed, 2, "{proto:?}: {st:?}");
        assert_eq!(st.aborted_timeout, 0, "{proto:?}: {st:?}");
    }
}

// ---------------------------------------------------------------------------
// 7. ハンドラ期限 (504) の封筒 + スロット解放
// ---------------------------------------------------------------------------

/// ハンドラ期限 30ms に対し 1 forward 300ms。期限超過は 504 Gateway Timeout で、
/// プロトコル別封筒になる。ミドルウェアが handler future を drop すると、
/// スケジューラは切断として検知してスロットを解放する (漏れない)。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn handler_wait_timeout_504_envelope_is_protocol_native() {
    let timeouts = RequestTimeouts {
        read_body: None,
        handler: Some(Duration::from_millis(30)),
    };
    for proto in PROTOCOLS {
        let state = state_with(
            Box::new(StepModel {
                delay: Duration::from_millis(300),
                endless: false,
            }),
            8,
            Limits::default(),
        );
        let app = app_with(state.clone(), timeouts);

        let (status, headers, text) = send(&app, proto, proto.body(2, false)).await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{proto:?}: {text}");
        let expect_type = match proto {
            Proto::Anthropic => "api_error",
            Proto::OpenAi => "server_error",
            Proto::Ollama => "",
        };
        let msg = assert_envelope("504", proto, status, &headers, &text, expect_type);
        assert!(
            msg.contains("gateway timeout"),
            "{proto:?}: 理由が無い: {msg}"
        );

        // 打ち切られた生成がステップ境界で回収され、スロットが解放される。
        assert!(
            wait_idle(&state, 15),
            "{proto:?}: 504 の後に idle に戻らない (in_flight={}, pending={})",
            state.scheduler.in_flight(),
            state.scheduler.pending()
        );
        assert_eq!(slot_busy(&state), 0, "{proto:?}: スロットが漏れている");
    }
}
