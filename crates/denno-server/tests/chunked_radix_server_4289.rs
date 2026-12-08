//! task 4289: チャンク prefill (task 4280) のキャンセルとスロット / prefix 状態の
//! サーバ統合契約。
//!
//! radix 索引 (`crates/denno-cli/src/kv_radix.rs`) は CLI の `serve_flash` 専用で
//! サーバのスケジューラからは見えない。サーバ側で同じ役割を果たすのは engine の
//! スロット残留 KV (`cached_prompts`) と `prefix_cache` なので、本ファイルは
//! 「チャンク prefill の途中で切断されたリクエストが、別スロットで decode 中の
//! セッションと共存しても、残留 KV を別プロンプトの接頭辞として再利用しない」
//! ことを HTTP 経由で固定する。
//!
//! 固定する契約:
//!
//! 1. 3 スロットで、完了済みリクエスト A のスロットに、A と共通接頭辞を持つ
//!    リクエスト B がチャンク prefill の途中で切断される。
//! 2. その間、別スロットの D は decode 中 (チャンク prefill の前提)。
//! 3. B の切断後、A の接頭辞を共有する C が 200 を返し、その本文が
//!    「何も流していない新規サーバ」の C と完全一致する (残留 KV の silent
//!    corruption が無い)。スロット / 予約 / in-flight は 0 に戻る。
//!
//! CPU のみ・決定的。時間依存はゲートの待ち合わせだけで、出力比較は文字列一致。
//!
//! task 4394: GitHub の 2-vCPU ランナーで `slot_busy_count() == 1` (D だけが
//! busy) が `0` を観測して落ちた。原因は「D の decode 窓 (DUMMY_CONTEXT=64 で
//! 約 61 トークン * 20ms ≒ 1.2s) が固定で、負荷時に A の受付が遅れると D が
//! 先に完走してしまう」こと。D の decode 予算を広い文脈 (`D_CONTEXT`) で確保し、
//! (a) A を流す前に D が decode に入ったことを `decode_forwards` で明示同期し、
//! (b) 検証が終わったら `slow_decode` を倒して D の残り decode を即座に進める、
//! ことで固定待ちを排除した。安全側の不変条件 (切断で部分 KV を捨てる / 後続の
//! 接頭辞再利用が壊れない) は一切弱めていない。
//!
//! task 5044: それでも 2-vCPU ランナーで `slot_busy_count() == 1` が `0` を
//! 観測して落ちた。4394 の decode 窓 (18s) が有限で、極端に遅い A の受付が窓を
//! 超えると D が先に完走し得たため。本テストの `send` は 60s でタイムアウトする
//! ので、窓を 240s (= `DECODE_SLEEP` × `D_MAX_TOKENS`) に広げれば「A の応答が
//! 返った時点で D はまだ decode 中」がスケジューリングに依らず成立する。加えて
//! busy 観測を短い retry-poll にして一瞬の取りこぼしも吸収する。不変条件は不変。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, LongKvSensitiveModel};
use denno_engine::Engine;
use denno_server::{AppState, EngineInfo, Limits, Scheduler, CHUNKED_PREFILL_BUDGET_ENV};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const WAIT: Duration = Duration::from_secs(60);
const GATE_WAIT: Duration = Duration::from_secs(20);
const SLOTS_ENV: &str = "DENNO_BATCH_SLOTS";

/// task 4394 / 5044: D の decode 窓を広く取るための文脈長。既定の
/// `DUMMY_CONTEXT` (64) だと max_tokens が 60 強に切り詰められ、負荷時に A の
/// 受付が遅れると D が先に完走してしまう。広い文脈で D の decode 予算を確保する。
const D_CONTEXT: usize = 16_384;
/// task 5044: D の生成上限。`DECODE_SLEEP` と掛けて **D の decode 窓 ≒ 240s** を
/// 確保する (20ms × 12000)。このテストが使う `send` 自体が 60s でタイムアウト
/// するので、A (と B) の受付・prefill・切断は最悪でも 60s 未満で必ず決着する。
/// 窓を 60s より十分大きく取ることで「A の応答が返った時点で D はまだ decode 中」
/// がスケジューリングの速さに依らず成立する (2-vCPU ランナーの負荷で D が先に
/// 完走して `slot_busy_count() == 0` を観測する競合を構造的に閉じる)。
/// 検証後は `slow_decode` を倒して残りを即座に進めるので、テスト時間は増えない。
const D_MAX_TOKENS: usize = 12_000;
/// D の decode 1 ステップあたりの sleep。遅い 2-vCPU でも A/B の準備が
/// 確実に割り込めるよう、decode 中はスロットを busy に保つ。
const DECODE_SLEEP: Duration = Duration::from_millis(20);

/// プロセス env を触るのでテストを直列化する (このバイナリには 1 本しかないが、
/// 将来の追加に備えて既存テストと同じ形にしておく)。
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// prefill forward を入口で止めるゲート。`armed` が立ってから `tokens.len() > 1`
/// の forward を 1 回止める。テストが `release` するまで待つ。
#[derive(Default)]
struct Gate {
    armed: AtomicBool,
    entered: AtomicUsize,
    released: AtomicBool,
    pair: Mutex<()>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }
    fn enter_and_wait(&self) {
        if !self.armed.load(Ordering::SeqCst) {
            return;
        }
        self.entered.fetch_add(1, Ordering::SeqCst);
        let deadline = Instant::now() + GATE_WAIT;
        let mut g = self.pair.lock().unwrap();
        while !self.released.load(Ordering::SeqCst) {
            let now = Instant::now();
            if now >= deadline {
                return;
            }
            let (g2, _) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = g2;
        }
    }
    fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

/// `LongKvSensitiveModel` をそのまま使い、decode を遅くして「別スロットが decode
/// 中」の窓を作る。EOS を返さないので生成長は max_tokens で決まる。
///
/// `slow_decode` が真の間は decode 1 トークンごとに `DECODE_SLEEP` だけ待つ。
/// 検証が終わったらテストが偽に倒し、残りの decode を即座に進める (D の完走を
/// 待つ時間を一定に保つ)。`decode_forwards` は decode forward の回数で、
/// 「D が prefill を抜けて decode に入った」ことの明示同期に使う。
struct GateModel {
    inner: LongKvSensitiveModel,
    gate: Arc<Gate>,
    slow_decode: Arc<AtomicBool>,
    decode_forwards: Arc<AtomicUsize>,
}

impl GateModel {
    fn new(
        gate: Arc<Gate>,
        slow_decode: Arc<AtomicBool>,
        decode_forwards: Arc<AtomicUsize>,
        context: usize,
    ) -> Self {
        Self {
            inner: LongKvSensitiveModel::with_context(context),
            gate,
            slow_decode,
            decode_forwards,
        }
    }
}

impl Model for GateModel {
    fn context(&self) -> usize {
        self.inner.context()
    }
    fn eos_ids(&self) -> &[u32] {
        &[]
    }
    fn is_recurrent(&self) -> bool {
        false
    }
    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        if tokens.len() > 1 {
            self.gate.enter_and_wait();
        } else {
            self.decode_forwards.fetch_add(1, Ordering::SeqCst);
            if self.slow_decode.load(Ordering::SeqCst) {
                std::thread::sleep(DECODE_SLEEP);
            }
        }
        self.inner.forward(tokens, cache)
    }
    fn new_cache(&self) -> KvCache {
        self.inner.new_cache()
    }
}

fn state_with(model: Box<dyn Model>) -> Arc<AppState> {
    let engine = Arc::new(Mutex::new(Engine::from_parts(
        model,
        dummy_tokenizer().unwrap(),
        "denno-test",
        None,
    )));
    let info = EngineInfo::from_engine(&engine.lock().unwrap());
    let scheduler = Scheduler::spawn_with_limits(engine.clone(), 8, Limits::default());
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

fn anthropic_body(content: &str, max_tokens: usize) -> Value {
    json!({
        "model": "denno-test",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false,
        "messages": [{"role": "user", "content": content}]
    })
}

async fn send(app: &Router, body: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = tokio::time::timeout(WAIT, app.clone().oneshot(req))
        .await
        .expect("応答ヘッダが返らない")
        .unwrap();
    let status = resp.status();
    let bytes = tokio::time::timeout(WAIT, resp.into_body().collect())
        .await
        .expect("ボディが終わらない")
        .unwrap()
        .to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

fn reply_text(body: &str) -> String {
    let v: Value =
        serde_json::from_str(body).unwrap_or_else(|e| panic!("JSON でない: {e}: {body}"));
    v["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("content[0].text が無い: {body}"))
        .to_string()
}

fn wait_until(mut cond: impl FnMut() -> bool, d: Duration) -> bool {
    let deadline = Instant::now() + d;
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    cond()
}

fn wait_idle(sched: &Scheduler) -> bool {
    wait_until(
        || sched.in_flight() == 0 && sched.pending() == 0,
        Duration::from_secs(30),
    )
}

fn long_prompt(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("t{}", i % 20));
    }
    s
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mid_chunk_disconnect_does_not_corrupt_next_prefix_reuse() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var(CHUNKED_PREFILL_BUDGET_ENV, "4");
    std::env::set_var(SLOTS_ENV, "3");

    // 3 スロットで、完了 A / decode 中 D / 切断 B / 後続 C を同じプロセスで流す。
    let gate = Gate::new();
    let slow_decode = Arc::new(AtomicBool::new(true));
    let d_decodes = Arc::new(AtomicUsize::new(0));
    let state = state_with(Box::new(GateModel::new(
        gate.clone(),
        slow_decode.clone(),
        d_decodes.clone(),
        D_CONTEXT,
    )));
    let app = denno_server::router(state.clone());
    {
        let e = state.engine.lock().unwrap();
        assert_eq!(e.slot_count(), 3, "前提: 3 スロット");
    }

    // A と B は先頭 2 トークンだけ共有して分岐する (B の残り prefill が複数
    // チャンクになる長さ)。C は A の内容をそのまま接頭辞に含む。
    let a_prompt = "t0 t1 t2 t3 t4 t5".to_string();
    let b_prompt = "t0 t1 t7 t8 t9 t10 t11 t12 t13".to_string();
    let c_prompt = "t0 t1 t2 t3 t4 t5 t14".to_string();

    // D: 長い decode を先に走らせる。最初の空きスロット (0) を取る。
    // 文脈長 D_CONTEXT で decode 予算を広く取り、負荷時に A の受付が遅れても
    // D が先に完走しないようにする。
    let d_app = app.clone();
    let d_prompt = long_prompt(3);
    let d = tokio::spawn(async move { send(&d_app, anthropic_body(&d_prompt, D_MAX_TOKENS)).await });
    assert!(
        wait_until(|| state.scheduler.in_flight() >= 1, Duration::from_secs(10)),
        "D が実行を開始しない"
    );
    // D が prefill を抜けて decode に入ったことを明示的に待つ。これで
    // 「A を流す時点で D は decode 中 (= チャンク prefill の前提)」が保証される。
    assert!(
        wait_until(
            || d_decodes.load(Ordering::SeqCst) >= 1,
            Duration::from_secs(20)
        ),
        "D が decode に入らない"
    );

    // A: D が decode 中の間に短く完了させ、空いている slot 1 に A の KV と
    // cached_prompts を残す (slot 0 は D が使用中)。
    let (sa, ba) = send(&app, anthropic_body(&a_prompt, 1)).await;
    assert_eq!(sa, StatusCode::OK, "A が 200 でない: {ba}");
    // D の decode 窓は 240s 確保してあるので、A の応答が返った時点で D は必ず
    // まだ decode 中。busy 計数は A 完了直後の一瞬を取りこぼさないよう
    // 短い retry-poll で確認してから不変条件を assert する。
    assert!(
        wait_until(
            || state.engine.lock().unwrap().slot_busy_count() == 1,
            Duration::from_secs(5)
        ),
        "前提: A 完了時点で D だけが busy でない (D が先に完走した)"
    );
    {
        let e = state.engine.lock().unwrap();
        assert_eq!(e.slot_busy_count(), 1, "前提: D だけが busy");
        assert!(e.slot_kv_len(1) > 0, "前提: A の KV は slot 1 に残る");
    }

    // B: A と共通接頭辞を持つ。空いた slot 1 を live 再利用し、チャンク prefill の
    // 最初の forward でゲートに止まる。
    gate.arm();
    let b_app = app.clone();
    let b = tokio::spawn(async move { send(&b_app, anthropic_body(&b_prompt, 5)).await });
    assert!(
        wait_until(
            || gate.entered.load(Ordering::SeqCst) >= 1,
            Duration::from_secs(20)
        ),
        "B の prefill がゲートに到達しない (チャンク prefill が発火していない?)"
    );
    // クライアント切断相当: future を drop してから forward を返す。
    b.abort();
    let _ = b.await;
    gate.release();

    assert!(
        wait_until(
            || state.scheduler.stats().aborted_disconnected >= 1,
            Duration::from_secs(20)
        ),
        "切断した B が aborted_disconnected に計上されない (stats={:?})",
        state.scheduler.stats()
    );
    // 検証は済んだので D の残り decode を即座に進める (固定の長い待ちを避ける)。
    slow_decode.store(false, Ordering::SeqCst);
    // D は完走する (切断した B の影響を受けない)。
    let (sd, bd) = d.await.expect("D の task が panic");
    assert_eq!(sd, StatusCode::OK, "D が 200 でない: {bd}");
    assert!(
        wait_idle(&state.scheduler),
        "B 切断 / D 完了後に idle に戻らない"
    );
    {
        let e = state.engine.lock().unwrap();
        assert_eq!(e.slot_busy_count(), 0, "スロットが busy のまま");
        assert_eq!(e.slot_reserved_total(), 0, "予約が残っている");
        // B は A のスロット (1) を live 再利用していた。チャンク prefill の途中で
        // 切断された以上、その部分 KV 行は残してはならない (次の接頭辞再利用で
        // 行がずれる)。D が使った slot 0 の KV は完了済みなので残ってよい。
        assert_eq!(
            e.slot_kv_len(1),
            0,
            "切断された B の部分 prefill KV 行がスロットに残っている"
        );
    }

    // C: A の接頭辞を共有する。残留 KV を誤って再利用すると出力が変わる。
    let (sc, bc) = send(&app, anthropic_body(&c_prompt, 5)).await;
    assert_eq!(sc, StatusCode::OK, "C が 200 でない: {bc}");
    let got = reply_text(&bc);

    // 対照: 何も流していない新規サーバで同じ C を実行した本文。
    let fresh = state_with(Box::new(GateModel::new(
        Gate::new(),
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicUsize::new(0)),
        D_CONTEXT,
    )));
    let fresh_app = denno_server::router(fresh.clone());
    let (sf, bf) = send(&fresh_app, anthropic_body(&c_prompt, 5)).await;
    assert_eq!(sf, StatusCode::OK, "対照 C が 200 でない: {bf}");
    let want = reply_text(&bf);
    assert_eq!(
        got, want,
        "切断された B の部分 KV を C が接頭辞として再利用した (silent corruption)"
    );
    assert!(wait_idle(&fresh.scheduler), "対照サーバが idle に戻らない");

    std::env::remove_var(CHUNKED_PREFILL_BUDGET_ENV);
    std::env::remove_var(SLOTS_ENV);
}
