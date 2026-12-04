//! task 4280: チャンク prefill (`DENNO_CHUNKED_PREFILL_BUDGET`) の
//! スケジューラ統合テスト。
//!
//! 固定する契約:
//!
//! 1. **予算の解釈** (`chunked_prefill_budget_from`): 未設定 → 512、`0` → 無効、
//!    非数値 → 512、上限 65536。
//! 2. **ITL 保護**: decode 中のリクエストがあるとき、長い prefill が入ってきても
//!    decode のトークン間隔 (ITL) はチャンク予算で上限付けられる。予算 0 (従来)
//!    では prefill 完走まで decode が止まる — その差を同じ run 内で測って
//!    40% 以上の短縮を確認する。
//! 3. **ビット一致**: 同時 decode の有無・チャンク分割の有無で、後から入った
//!    リクエストの出力テキストは変わらない。
//! 4. **中止**: チャンク prefill の途中で要求 future を drop しても KV スロットと
//!    会計が漏れず、後続リクエストが通る。
//!
//! すべて CPU のみ (ダミーモデル / ダミートークナイザ)。実モデルは使わない。
//! 時間の閾値は sleep 由来の桁差 (10 倍以上) だけを見る。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_tokenizer, DUMMY_VOCAB};
use denno_engine::{ChatMessage, Engine, GenParams};
use denno_server::{
    chunked_prefill_budget_from, AppState, EngineInfo, Limits, Scheduler,
    CHUNKED_PREFILL_BUDGET_ENV, DEFAULT_CHUNKED_PREFILL_BUDGET,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const WAIT: Duration = Duration::from_secs(60);

/// `DENNO_CHUNKED_PREFILL_BUDGET` はプロセス env なので、env を触るテストは
/// 直列化する (同じバイナリのテストは既定で並列に走る)。
static ENV_LOCK: Mutex<()> = Mutex::new(());
const GATE_WAIT: Duration = Duration::from_secs(20);

// ---------------------------------------------------------------------------
// 1. 予算の解釈 (純関数)
// ---------------------------------------------------------------------------

#[test]
fn budget_env_truth_table() {
    assert_eq!(chunked_prefill_budget_from(None), 512);
    assert_eq!(chunked_prefill_budget_from(Some("")), 512);
    assert_eq!(chunked_prefill_budget_from(Some("four")), 512);
    assert_eq!(chunked_prefill_budget_from(Some("2.5")), 512);
    assert_eq!(chunked_prefill_budget_from(Some("0")), 0);
    assert_eq!(chunked_prefill_budget_from(Some(" 64 ")), 64);
    assert_eq!(chunked_prefill_budget_from(Some("2048")), 2048);
    // 上限で丸める (typo で 1 step が極端に重くならない)
    assert_eq!(chunked_prefill_budget_from(Some("999999999")), 65536);
    assert_eq!(DEFAULT_CHUNKED_PREFILL_BUDGET, 512);
    assert_eq!(CHUNKED_PREFILL_BUDGET_ENV, "DENNO_CHUNKED_PREFILL_BUDGET");
}

// ---------------------------------------------------------------------------
// モデル: 1 トークンあたり一定時間かかり、forward を記録する
// ---------------------------------------------------------------------------

/// 1 回の forward の記録。`cache` はスロットの同一性 (セッション識別) に使う。
#[derive(Clone, Copy, Debug)]
struct Rec {
    start: Instant,
    end: Instant,
    len: usize,
    cache: usize,
    last: u32,
}

#[derive(Default)]
struct Recorder {
    recs: Mutex<Vec<Rec>>,
}

impl Recorder {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    fn push(&self, r: Rec) {
        self.recs.lock().unwrap().push(r);
    }
    fn snapshot(&self) -> Vec<Rec> {
        self.recs.lock().unwrap().clone()
    }
}

/// prefill forward を入口で止めるゲート (中止テスト用)。
#[derive(Default)]
struct Gate {
    entered: AtomicUsize,
    released: AtomicUsize,
    pair: Mutex<()>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    fn wait(&self, gen: usize) {
        let deadline = Instant::now() + GATE_WAIT;
        let mut g = self.pair.lock().unwrap();
        while self.released.load(Ordering::SeqCst) < gen {
            let now = Instant::now();
            if now >= deadline {
                return;
            }
            let (g2, _) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = g2;
        }
    }
    fn release(&self, gen: usize) {
        self.released.store(gen, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

/// EOS を出さない決定論的モデル。`per_tok` x トークン数だけ sleep する
/// (実モデルの「prefill はトークン数に比例、decode は 1 トークン分」を模す)。
struct TimedModel {
    per_tok: Duration,
    rec: Arc<Recorder>,
    gate: Option<Arc<Gate>>,
    /// この本数までの prefill forward はゲートで止めない (A の prefill を通す)。
    gate_after: usize,
    /// prefill forward の通し番号。
    prefill_n: AtomicUsize,
}

impl Model for TimedModel {
    fn context(&self) -> usize {
        512
    }

    fn eos_ids(&self) -> &[u32] {
        &[]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let start = Instant::now();
        if tokens.len() > 1 {
            // prefill forward の通し番号 (1 始まり)。ゲートは `gate_after` 本目より
            // 後だけ止める (A の prefill は通し、B のチャンクで止める)。
            let n = self.prefill_n.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(gate) = &self.gate {
                if n > self.gate_after {
                    gate.entered.fetch_add(1, Ordering::SeqCst);
                    gate.wait(1);
                }
            }
        }
        if !self.per_tok.is_zero() {
            std::thread::sleep(self.per_tok * tokens.len() as u32);
        }
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        let end = Instant::now();
        self.rec.push(Rec {
            start,
            end,
            len: tokens.len(),
            cache: cache as *mut KvCache as usize,
            last: tokens.last().copied().unwrap_or(0),
        });
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 512)
    }
}

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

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

/// 応答 JSON から本文テキストだけ取り出す (msg id は毎回変わるので比較しない)。
fn reply_text(body: &str) -> String {
    let v: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("JSON でない: {e}: {body}"));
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

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn user_msg(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// 長いプロンプト (ダミートークナイザは "tN" を 1 トークンにする)。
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

/// プロンプトのトークン数 (テンプレート込み) をエンジンから測る。
fn prompt_tokens(text: &str) -> usize {
    let e = Engine::from_parts(
        Box::new(TimedModel {
            per_tok: Duration::ZERO,
            rec: Recorder::new(),
            gate: None,
            gate_after: 0,
            prefill_n: AtomicUsize::new(0),
        }),
        dummy_tokenizer().unwrap(),
        "len",
        None,
    );
    let s = e.begin_chat(None, &user_msg(text), &params(1)).unwrap();
    s.input_tokens()
}

// ---------------------------------------------------------------------------
// 2 + 3. ITL 保護とビット一致 (予算 0 と 32 を同じプロセスで交互に測る)
// ---------------------------------------------------------------------------

/// `budget` でシナリオを 1 回走らせる:
///   A (短いプロンプト, decode 中) を先に走らせ、A が 2 トークン出した後に
///   B (長いプロンプト) を投入する。返り値は (A の ITL 最大値, B のテキスト)。
async fn run_itl_scenario(budget: usize) -> (Duration, String, Duration) {
    std::env::set_var(CHUNKED_PREFILL_BUDGET_ENV, budget.to_string());
    let rec = Recorder::new();
    let model = Box::new(TimedModel {
        per_tok: Duration::from_millis(1),
        rec: rec.clone(),
        gate: None,
        gate_after: 0,
        prefill_n: AtomicUsize::new(0),
    });
    let state = state_with(model);
    let app = denno_server::router(state.clone());

    // A を先に pull させ、エンジンロックで admit を止めて順序を確定させる。
    let guard = state.engine.lock().unwrap();
    let a_app = app.clone();
    let a = tokio::spawn(async move {
        send(&a_app, anthropic_body(&long_prompt(3), 40)).await
    });
    assert!(
        wait_until(|| state.scheduler.in_flight() == 1, Duration::from_secs(10)),
        "A が pull されない"
    );
    drop(guard);

    // A が decode を 2 トークン進めるまで待つ (prefill 完了後)。
    let a_cache = {
        let mut found = None;
        assert!(
            wait_until(
                || {
                    let recs = rec.snapshot();
                    // 最初の len>1 が A の prefill。その cache が A のスロット。
                    let Some(first) = recs.iter().find(|r| r.len > 1) else {
                        return false;
                    };
                    found = Some(first.cache);
                    let decodes = recs.iter().filter(|r| r.cache == first.cache && r.len == 1).count();
                    decodes >= 2
                },
                Duration::from_secs(20)
            ),
            "A が decode を始めない"
        );
        found.expect("A の prefill 記録が無い")
    };

    // B (長い prefill) を投入。
    let b_text = long_prompt(120);
    let b_tokens = prompt_tokens(&b_text);
    let b_app = app.clone();
    let b = tokio::spawn(async move { send(&b_app, anthropic_body(&b_text, 3)).await });

    let (sa, ta) = a.await.expect("A の task が panic");
    let (sb, tb) = b.await.expect("B の task が panic");
    assert_eq!(sa, StatusCode::OK, "A が 200 でない: {ta}");
    assert_eq!(sb, StatusCode::OK, "B が 200 でない: {tb}");
    let ta_text = reply_text(&ta);
    let tb_text = reply_text(&tb);
    assert!(!ta_text.is_empty(), "A の本文が空");

    let recs = rec.snapshot();
    // B の prefill イベント (A 以外のスロットで len>1)
    let b_pre: Vec<Rec> = recs
        .iter()
        .copied()
        .filter(|r| r.cache != a_cache && r.len > 1)
        .collect();
    assert!(!b_pre.is_empty(), "B の prefill 記録が無い");
    let b_start = b_pre.iter().map(|r| r.start).min().unwrap();
    let b_end = b_pre.iter().map(|r| r.end).max().unwrap();
    let b_total = b_end.saturating_duration_since(b_start);

    // A の decode イベント列 (token が出た時刻 = end)。
    let a_dec: Vec<Rec> = recs
        .iter()
        .copied()
        .filter(|r| r.cache == a_cache && r.len == 1)
        .collect();
    assert!(a_dec.len() >= 3, "A の decode が足りない");
    // B の prefill 区間と重なる ITL (前トークン end → 次トークン end) の最大値。
    let mut max_itl = Duration::ZERO;
    for w in a_dec.windows(2) {
        let (p, q) = (w[0], w[1]);
        if p.end <= b_end && q.end >= b_start {
            let itl = q.end.saturating_duration_since(p.end);
            if itl > max_itl {
                max_itl = itl;
            }
        }
    }
    assert!(
        max_itl > Duration::ZERO,
        "B の prefill と重なる ITL が見つからない (前提が崩れた)"
    );
    // B の prefill のチャンク数 (budget=0 なら 1 回、chunk 分割なら複数)
    assert!(
        b_pre.len() >= 1,
        "prefill 記録が空"
    );
    // 参考: 予算 32 ならチャンクは 32 トークン以下
    if budget > 0 {
        for r in &b_pre {
            assert!(
                r.len <= budget,
                "chunk={} が予算 {budget} を超えた",
                r.len
            );
        }
        assert!(
            b_pre.len() >= 2,
            "長い prefill ({b_tokens} tok) が分割されていない"
        );
    } else {
        assert_eq!(b_pre.len(), 1, "予算 0 では prefill は 1 forward: {:?}", b_pre.iter().map(|r| r.len).collect::<Vec<_>>());
    }
    let _ = b_total;
    (max_itl, tb_text, b_total)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chunked_prefill_cuts_decode_itl_and_keeps_output() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 同一プロセスで 0 → 32 の順に測る (env はステップごとに読まれる)。
    let (itl_off, text_off, total_off) = run_itl_scenario(0).await;
    let (itl_on, text_on, total_on) = run_itl_scenario(32).await;
    std::env::remove_var(CHUNKED_PREFILL_BUDGET_ENV);

    // ビット一致: 後から入ったリクエストの出力は同時 decode / チャンク分割で変わらない。
    assert_eq!(
        text_on, text_off,
        "チャンク prefill で後発リクエストの出力が変わった"
    );

    // ITL: 予算 0 では prefill 完走 (約 {total_off}) の間 decode が止まる。
    // 予算 32 では 1 チャンク (32ms 級) で上限付けられる。
    assert!(
        itl_off >= Duration::from_millis(60),
        "前提: 予算 0 で decode が prefill に止められていない (ITL={itl_off:?}, prefill={total_off:?})"
    );
    assert!(
        itl_on * 100 <= itl_off * 60,
        "ITL p99 の短縮が 40% 未満 (off={itl_off:?} on={itl_on:?})"
    );
    // 予算 32 の 1 step は「decode 1 tok + prefill 31 tok」= 32ms 級。
    assert!(
        itl_on <= Duration::from_millis(200),
        "チャンク prefill の ITL が予算の想定を大きく超える (on={itl_on:?})"
    );
    let _ = total_on;
}

// ---------------------------------------------------------------------------
// 4. チャンク prefill 途中の中止
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn abort_mid_chunk_releases_slot() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var(CHUNKED_PREFILL_BUDGET_ENV, "8");
    let rec = Recorder::new();
    let gate = Gate::new();
    let model = Box::new(TimedModel {
        // decode を 1ms/トークンにして、B を止めている間も A が進む窓を作る。
        per_tok: Duration::from_millis(1),
        rec: rec.clone(),
        gate: Some(gate.clone()),
        // 1 本目 (A の prefill) は通し、2 本目以降 (B のチャンク) で止める。
        gate_after: 1,
        prefill_n: AtomicUsize::new(0),
    });
    let state = state_with(model);
    let app = denno_server::router(state.clone());

    // A: 短いプロンプトで decode 中 (チャンク prefill の前提を作る)
    let guard = state.engine.lock().unwrap();
    let a_app = app.clone();
    let a = tokio::spawn(async move { send(&a_app, anthropic_body(&long_prompt(3), 30)).await });
    assert!(
        wait_until(|| state.scheduler.in_flight() == 1, Duration::from_secs(10)),
        "A が pull されない"
    );
    drop(guard);
    assert!(
        wait_until(
            || {
                let recs = rec.snapshot();
                let a_cache = recs.iter().find(|r| r.len > 1).map(|r| r.cache);
                a_cache.is_some_and(|c| {
                    recs.iter()
                        .filter(|r| r.cache == c && r.len == 1)
                        .count()
                        >= 2
                })
            },
            Duration::from_secs(20)
        ),
        "A が decode を始めない"
    );

    // B: 長いプロンプト。prefill の 1 チャンク目でゲートに止まる。
    let b_app = app.clone();
    let b = tokio::spawn(async move { send(&b_app, anthropic_body(&long_prompt(120), 3)).await });
    assert!(
        wait_until(
            || gate.entered.load(Ordering::SeqCst) >= 1,
            Duration::from_secs(20)
        ),
        "B の prefill がゲートに到達しない"
    );
    // 要求 future を drop (クライアント切断相当) してから forward を返す。
    b.abort();
    let _ = b.await;
    gate.release(1);

    // B は切断として計上され、A は完走する (どちらもスロットを漏らさない)。
    assert!(
        wait_until(
            || state.scheduler.stats().aborted_disconnected >= 1,
            Duration::from_secs(20)
        ),
        "切断した B が aborted_disconnected に計上されない (stats={:?})",
        state.scheduler.stats()
    );
    let (sa, _) = a.await.expect("A の task が panic");
    assert_eq!(sa, StatusCode::OK, "A が 200 でない");
    assert!(
        wait_idle(&state.scheduler),
        "in_flight/pending が 0 に戻らない"
    );
    {
        let e = state.engine.lock().unwrap();
        assert_eq!(
            e.slot_busy_count(),
            0,
            "中止した B (または完走した A) のスロットが busy のまま"
        );
        assert_eq!(e.slot_reserved_total(), 0, "予約が残っている");
    }
    let st = state.scheduler.stats();
    assert_eq!(st.aborted_disconnected, 1, "切断の計数が 1 でない: {st:?}");
    assert_eq!(st.completed, 1, "完了の計数が 1 でない: {st:?}");
    assert_eq!(st.aborted_error, 0, "エラー計上が増えた: {st:?}");

    // 後続リクエストは通る (中止で KV 予算・スロットを食い潰していない)。
    let (sc, tc) = send(&app, anthropic_body(&long_prompt(3), 4)).await;
    assert_eq!(sc, StatusCode::OK, "後続リクエストが失敗: {tc}");
    std::env::remove_var(CHUNKED_PREFILL_BUDGET_ENV);
}
