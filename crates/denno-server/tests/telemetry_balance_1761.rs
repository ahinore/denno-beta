//! task 1761: テレメトリの RequestStart/RequestEnd 対応の監査 (決定論・CPU のみ)。
//!
//! denno-server のテレメトリ経路は 2 段ある。
//!
//! 1. エンジンが `SessionAdmit` (= RequestStart) / `SessionDone` (= RequestEnd) を
//!    ハブ (`denno_telemetry::emit`) へ流す。
//! 2. `crates/denno-server/src/lib.rs` の relay スレッドがハブの単一消費者として
//!    broadcast へ移し、`/v1/telemetry/ws` の各ソケットがそれを配る。
//!
//! 2 段目はセッション状態を持たない (フレームを素通しするだけ) ので、対応が
//! 崩れる場所は 1 段目だけ。本ファイルは 4 つの終了経路で「Admit と Done が
//! 過不足なく 1 対 1 になり、active 数 (in_flight / busy スロット / 予約) が
//! 0 に戻る」ことを固定する。
//!
//! - 通常完了 (max_tokens 到達)
//! - クライアント切断 (SSE 応答ボディの drop)
//! - prefill エラー (install 後の forward 失敗)
//! - admit 失敗 (スロット未取得 / begin_chat のエラー)
//!
//! 監査で見つかった不均衡 (修正済み): 旧 `Engine::release_session` は
//! `SessionAdmit` を出していないセッションにも `SessionDone` を出していた。
//! admit 失敗のリクエストが 1 本来るたびに RequestEnd だけが流れ、ビューワの
//! active セッション数が負に振れる。修正は「Admit を出したセッションにだけ
//! Done を出す」— 下の `admit_failure_*` 2 本がこの分岐を踏む (pre-fix では
//! どちらも Done 1 枚を観測して落ちる)。
//!
//! フレームはグローバルな単一ハブから読むため、本ファイルの検査は 1 本の
//! テストにまとめて直列に回す (並列にすると別シナリオのフレームが混ざる)。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{AppState, EngineInfo, Scheduler};
use denno_telemetry::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout, Instant};

/// ダミーモデル。`slot_ctx` は KV スロット 1 本の最大長、`ctx` はモデルの
/// コンテキスト長 (begin_chat の検査に使う)。両者をずらすと「begin_chat は
/// 通るが install_session で落ちる」経路を決定的に作れる。
struct TinyModel {
    ctx: usize,
    slot_ctx: usize,
    delay: Duration,
    /// prefill の forward を必ず失敗させる (prefill エラー経路)。
    fail_forward: bool,
}

impl Model for TinyModel {
    fn context(&self) -> usize {
        self.ctx
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if self.fail_forward {
            anyhow::bail!("injected prefill failure (task 1761 telemetry probe)");
        }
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
        KvCache::new(1, 4, self.slot_ctx)
    }
}

fn test_app(model: TinyModel) -> Arc<AppState> {
    let tok = dummy_tokenizer().unwrap();
    let engine = Engine::from_parts(Box::new(model), tok, "denno-test", None);
    let info = EngineInfo::from_engine(&engine);
    let engine = Arc::new(Mutex::new(engine));
    let scheduler = Scheduler::spawn(engine.clone(), 8);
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

fn user_msg() -> Vec<ChatMessage> {
    vec![ChatMessage { role: "user".into(), content: "t0".into() }]
}

fn params(max_tokens: usize) -> GenParams {
    GenParams { max_tokens, temperature: Some(0.0), ..Default::default() }
}

/// テレメトリのフラグを ON にし、テスト終了時に元へ戻す (panic でも戻る)。
struct TelemetryOn;

impl TelemetryOn {
    fn enable() -> Self {
        denno_telemetry::set_enabled_for_tests(true);
        Self
    }
}

impl Drop for TelemetryOn {
    fn drop(&mut self) {
        denno_telemetry::set_enabled_for_tests(false);
    }
}

/// Admit / Done だけを (session id, 'A' | 'D') に落とす。他のフレーム
/// (Prefill / Token / KvUsage / OpSummary ...) は会計に無関係なので捨てる。
fn pair_event(f: &Frame) -> Option<(u32, char)> {
    match f {
        Frame::SessionAdmit { session, .. } => Some((*session, 'A')),
        Frame::SessionDone { session, .. } => Some((*session, 'D')),
        _ => None,
    }
}

fn drain_now(ev: &mut Vec<(u32, char)>) {
    while let Some(f) = denno_telemetry::try_recv_nowait() {
        if let Some(e) = pair_event(&f) {
            ev.push(e);
        }
    }
}

/// ワーカーが空になるまで待ち、フレームが `quiet` 回連続で途切れるまで拾う。
/// 完了経路は `in_flight -= 1` → `release_session` (Done 送出) の順なので、
/// in_flight == 0 を見ただけでは Done がまだハブに載っていない。無音を
/// 確認してから返す。
async fn settle(state: &AppState, ev: &mut Vec<(u32, char)>) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if state.scheduler.in_flight() == 0 && state.scheduler.pending() == 0 {
            break;
        }
        sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(state.scheduler.in_flight(), 0, "in_flight が 0 に戻らない");
    let mut quiet = 0;
    while quiet < 10 {
        let before = ev.len();
        drain_now(ev);
        if ev.len() == before {
            quiet += 1;
        } else {
            quiet = 0;
        }
        sleep(Duration::from_millis(10)).await;
    }
}

/// スロット会計が 0 に戻っていること (active カウンタの漏れなし)。
fn assert_no_active_leak(state: &AppState, what: &str) {
    let g = state.engine.lock().unwrap();
    assert_eq!(g.slot_busy_count(), 0, "{what}: busy スロットが残っている");
    assert_eq!(g.slot_reserved_total(), 0, "{what}: KV 予約が残っている");
}

/// 1 セッション分の (Admit, Done) が過不足なく 1 対 1 であること。
fn assert_one_pair(ev: &[(u32, char)], what: &str) {
    assert_eq!(ev.len(), 2, "{what}: Admit/Done が 1 対 1 でない: {ev:?}");
    assert_eq!(ev[0].1, 'A', "{what}: 先頭が Admit でない: {ev:?}");
    assert_eq!(ev[1].1, 'D', "{what}: 2 枚目が Done でない: {ev:?}");
    assert_eq!(ev[0].0, ev[1].0, "{what}: Admit と Done の session id が違う");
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

/// 最小の WebSocket ハンドシェイク (RFC 6455 のサンプルキー)。101 を確認して
/// ソケットを返す。
async fn ws_handshake(addr: std::net::SocketAddr) -> TcpStream {
    let mut s = TcpStream::connect(addr).await.unwrap();
    let req = "GET /v1/telemetry/ws HTTP/1.1\r\n\
               Host: localhost\r\n\
               Connection: Upgrade\r\n\
               Upgrade: websocket\r\n\
               Sec-WebSocket-Version: 13\r\n\
               Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    s.write_all(req.as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        timeout(Duration::from_secs(5), s.read_exact(&mut byte))
            .await
            .expect("WS ハンドシェイクの応答が返らない")
            .expect("WS ハンドシェイクの応答読み取りが失敗");
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).to_string();
    assert!(
        head.starts_with("HTTP/1.1 101"),
        "WS アップグレードが 101 でない: {head}"
    );
    s
}

/// サーバ→クライアントのバイナリフレームを 1 枚読む (サーバ側は mask しない)。
async fn read_ws_binary(s: &mut TcpStream) -> Vec<u8> {
    let mut h = [0u8; 2];
    timeout(Duration::from_secs(5), s.read_exact(&mut h))
        .await
        .expect("WS フレームのヘッダが来ない")
        .expect("WS フレームのヘッダ読み取りが失敗");
    assert_eq!(h[0] & 0x0f, 0x2, "バイナリフレームでない (opcode {})", h[0] & 0x0f);
    let len = match h[1] & 0x7f {
        126 => {
            let mut b = [0u8; 2];
            s.read_exact(&mut b).await.unwrap();
            u16::from_be_bytes(b) as usize
        }
        127 => {
            let mut b = [0u8; 8];
            s.read_exact(&mut b).await.unwrap();
            u64::from_be_bytes(b) as usize
        }
        n => n as usize,
    };
    let mut payload = vec![0u8; len];
    timeout(Duration::from_secs(5), s.read_exact(&mut payload))
        .await
        .expect("WS フレームの本体が来ない")
        .expect("WS フレームの本体読み取りが失敗");
    payload
}

/// すべての終了経路で Admit/Done が対応し、active 数が 0 に戻ることを固定する。
#[tokio::test]
async fn admit_done_balanced_across_all_exits() {
    let _on = TelemetryOn::enable();
    let mut all: Vec<(u32, char)> = Vec::new();

    // --- 1. 通常完了 (max_tokens 到達) ---
    {
        let state = test_app(TinyModel {
            ctx: 256,
            slot_ctx: 256,
            delay: Duration::ZERO,
            fail_forward: false,
        });
        let rx = state
            .scheduler
            .submit_chat(None, user_msg(), params(4), None, None, None)
            .expect("submit_chat が QueueFull");
        let out = timeout(Duration::from_secs(30), rx)
            .await
            .expect("通常ジョブが完了しない")
            .expect("応答チャネルが落ちた")
            .expect("通常ジョブがエラー");
        assert_eq!(out.output_tokens, 4);
        let mut ev = Vec::new();
        settle(&state, &mut ev).await;
        assert_one_pair(&ev, "通常完了");
        assert_no_active_leak(&state, "通常完了");
        all.extend(ev);
    }

    // --- 2. クライアント切断 (SSE 応答ボディの drop) ---
    {
        let state = test_app(TinyModel {
            ctx: 256,
            slot_ctx: 256,
            delay: Duration::from_millis(20),
            fail_forward: false,
        });
        let (tx, rx) = tokio::sync::mpsc::channel::<
            Result<axum::response::sse::Event, std::convert::Infallible>,
        >(64);
        state
            .scheduler
            .submit_stream(None, user_msg(), params(400), None, None, None, tx)
            .expect("submit_stream が QueueFull");
        // 応答ボディを読まずに捨てる = クライアント切断 (client_gone() が真)。
        drop(rx);
        let mut ev = Vec::new();
        settle(&state, &mut ev).await;
        assert_one_pair(&ev, "クライアント切断");
        assert_no_active_leak(&state, "クライアント切断");
        all.extend(ev);
    }

    // --- 3. prefill エラー (install 後の forward 失敗) ---
    {
        let state = test_app(TinyModel {
            ctx: 256,
            slot_ctx: 256,
            delay: Duration::ZERO,
            fail_forward: true,
        });
        let rx = state
            .scheduler
            .submit_chat(None, user_msg(), params(8), None, None, None)
            .expect("submit_chat が QueueFull");
        let out = timeout(Duration::from_secs(30), rx)
            .await
            .expect("prefill エラーの応答が返らない")
            .expect("応答チャネルが落ちた");
        assert!(out.is_err(), "forward 失敗がエラーになっていない: {out:?}");
        let mut ev = Vec::new();
        settle(&state, &mut ev).await;
        assert_one_pair(&ev, "prefill エラー");
        assert_no_active_leak(&state, "prefill エラー");
        all.extend(ev);
    }

    // --- 4. admit 失敗 (スロット未取得: install_session で落ちる) ---
    {
        // モデルのコンテキストは 4096 (begin_chat は通る) だが、スロットの
        // 最大長は 256。prompt + max_tokens = 1000+ がスロット上限を超えるので
        // install_session が slot を取る前に Err を返す。
        let state = test_app(TinyModel {
            ctx: 4096,
            slot_ctx: 256,
            delay: Duration::ZERO,
            fail_forward: false,
        });
        let rx = state
            .scheduler
            .submit_chat(None, user_msg(), params(1000), None, None, None)
            .expect("submit_chat が QueueFull");
        let out = timeout(Duration::from_secs(30), rx)
            .await
            .expect("admit 失敗の応答が返らない")
            .expect("応答チャネルが落ちた");
        assert!(out.is_err(), "スロット上限超過がエラーになっていない: {out:?}");
        let mut ev = Vec::new();
        settle(&state, &mut ev).await;
        // Admit を出していないので Done も出してはいけない。
        assert!(ev.is_empty(), "admit 失敗なのにフレームが出た: {ev:?}");
        assert_no_active_leak(&state, "admit 失敗 (スロット)");
    }

    // --- 5. admit 失敗 (begin_chat のエラー: messages が空) ---
    {
        // `max_tokens` はコンテキストに収まる範囲へクランプされるので、長さでは
        // begin_chat を落とせない。テンプレート適用は空 messages を Err にする
        // (tokenizer.rs の `messages が空です`) ので、これが run.error 経路。
        let state = test_app(TinyModel {
            ctx: 256,
            slot_ctx: 256,
            delay: Duration::ZERO,
            fail_forward: false,
        });
        let rx = state
            .scheduler
            .submit_chat(None, Vec::new(), params(8), None, None, None)
            .expect("submit_chat が QueueFull");
        let out = timeout(Duration::from_secs(30), rx)
            .await
            .expect("begin_chat エラーの応答が返らない")
            .expect("応答チャネルが落ちた");
        assert!(out.is_err(), "空 messages がエラーになっていない: {out:?}");
        let mut ev = Vec::new();
        settle(&state, &mut ev).await;
        assert!(ev.is_empty(), "begin_chat エラーなのにフレームが出た: {ev:?}");
        assert_no_active_leak(&state, "admit 失敗 (begin_chat)");
    }

    // --- 全体の不変条件: Done は必ず Admit と同数・同 id ---
    let admits: Vec<u32> = all.iter().filter(|e| e.1 == 'A').map(|e| e.0).collect();
    let dones: Vec<u32> = all.iter().filter(|e| e.1 == 'D').map(|e| e.0).collect();
    assert_eq!(admits.len(), 3, "Admit の枚数が想定と違う: {all:?}");
    assert_eq!(dones, admits, "Admit と Done の session id が対応していない: {all:?}");

    // --- 6. WS ブリッジ: 購読者の会計 (接続で +1、切断で 0 に戻る) ---
    // relay (ハブの単一消費者) を立てるとグローバルのハブを消費してしまうので、
    // フレーム会計が終わったここで起動する。
    denno_server::start_telemetry_relay_for_tests();
    let state = test_app(TinyModel {
        ctx: 256,
        slot_ctx: 256,
        delay: Duration::ZERO,
        fail_forward: false,
    });
    let addr = serve(state.clone()).await;
    let mut ws = ws_handshake(addr).await;
    let payload = read_ws_binary(&mut ws).await;
    match Frame::decode(&payload) {
        Ok(Frame::ServerInfo { slots, .. }) => assert!(slots > 0, "slots が 0"),
        other => panic!("最初のフレームが ServerInfo でない: {other:?}"),
    }
    // 接続中は購読者 1。
    let deadline = Instant::now() + Duration::from_secs(5);
    while denno_telemetry::clients() != 1 && Instant::now() < deadline {
        sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(denno_telemetry::clients(), 1, "WS 接続が購読者数に計上されていない");

    // 切断 → ソケットタスクの guard が戻す。
    drop(ws);
    let deadline = Instant::now() + Duration::from_secs(10);
    while denno_telemetry::clients() != 0 && Instant::now() < deadline {
        sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(denno_telemetry::clients(), 0, "切断後も購読者が残っている");
}
