//! task 5039: CPU 敵対監査 — 投機的デコードの受理境界、MoE top-k ルータの
//! 境界入力、複数スロットの KV / リクエスト会計。
//!
//! 見るのは公開 API だけ (CPU のみ・ネットワーク無し・決定的):
//!
//! 1. `spec_ngram` の 0 長 draft / 語彙外 token / NaN・Inf logits / `min_p` 端。
//!    temperature = 0 の `Sampler` が argmax (同値は小さい index) と一致すること。
//! 2. MoE top-k (`router_audit`) が `k = 0` / `k > n` / `n = 0` / NaN / Inf /
//!    負値 / 同値で panic せず、選択が範囲内・重複なし・昇順であること。
//!    再正規化は和が 0 / 非有限なら一様 1/k に落ちること。
//! 3. スロット会計: step 失敗後に「解放済みなのに常駐」の stale 印が残らず、
//!    再 install が予約なしの Ok を返さないこと。未 install のセッションを
//!    step に渡しても panic せず Err (fail-closed) になること。
//!
//! 監査で見つけた実バグ:
//! - `Engine::step_chat` / `step_chat_batch` が失敗するとエンジン側の
//!   スロットは解放されるのに `ChatSession::slot` / `lease` が残っていた。
//!   再 `install_session` は「常駐済み」として予約なしの Ok を返し、その
//!   スロットが別セッションに再割当てされると同じ KV を 2 セッションが
//!   共有する (batch では `pick_caches` の重複スロットで panic / エイリアス)。
//!   失敗時にセッション側の印も落とし、install はリース ID の一致を確認する
//!   よう修正した。未 install の step は expect ではなく Err を返す。

use std::panic::{catch_unwind, AssertUnwindSafe};

use anyhow::Result;

use denno_engine::engine::{ChatMessage, ChatSession, Engine, GenParams};
use denno_engine::kv_cache::KvCache;
use denno_engine::model::qwen4exp::router_audit;
use denno_engine::model::Model;
use denno_engine::sampler::Sampler;
use denno_engine::spec_ngram::{offer_draft, NgramIndex};
use denno_engine::testutil::{
    dummy_engine, dummy_tokenizer, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB,
};

// ===========================================================================
// 共通
// ===========================================================================

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        seed: Some(5039),
        ..Default::default()
    }
}

fn assert_accounting_zero(e: &Engine, ctx: &str) {
    assert_eq!(e.slot_busy_count(), 0, "{ctx}: busy が残っている");
    assert_eq!(e.slot_reserved_total(), 0, "{ctx}: 予約が残っている");
}

/// 指定した forward 回数目で 1 回だけ失敗するモデル (実機の残差チェーン失敗相当)。
struct FailOnCall {
    fail_at: usize,
    calls: usize,
}

impl Model for FailOnCall {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        self.calls += 1;
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        if self.calls == self.fail_at {
            anyhow::bail!("injected forward failure (p5039 probe)");
        }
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

fn failing_engine(fail_at: usize, tag: &str) -> Engine {
    Engine::from_parts(
        Box::new(FailOnCall { fail_at, calls: 0 }),
        dummy_tokenizer().unwrap(),
        tag,
        None,
    )
}

// ===========================================================================
// 1. spec_ngram: 0 長 draft / 語彙外 / NaN・Inf logits / min_p
// ===========================================================================

#[test]
fn spec_zero_length_draft_and_vocab_mismatch_are_safe() {
    let mut d = NgramIndex::new(4, 100, 8, 4);
    // 継続を 1 つも登録しない辞書: draft は常に空。
    assert!(d.draft(&[], 4).is_empty());
    assert!(d.draft_after(&[], 0, 4).is_empty());
    assert!(offer_draft(&d, &[], 0, 4, &[], 0.5).is_empty());
    assert!(offer_draft(&d, &[], 0, 4, &[f32::NAN; 4], 0.5).is_empty());

    // 語彙外 (u32::MAX) の draft でも offer_draft は添字で落ちない。
    // [1,2,3,9] の継続を [1,2,3,u32::MAX] として登録する。
    d.feed(&[1, 2, 3, 9, 1, 2, 3, u32::MAX]);
    let ctx = [1u32, 2, 3];
    let draft = offer_draft(&d, &ctx, 9, 4, &[0.0f32; 2], 0.0);
    assert!(!draft.is_empty(), "候補は返る (語彙検査は呼び出し側)");
    assert!(
        draft.iter().any(|&t| t == u32::MAX),
        "語彙外 token が候補に含まれる: {draft:?}"
    );

    // NaN / Inf / 空 logits でも panic しない。
    for logits in [
        vec![f32::NAN; 8],
        vec![f32::INFINITY; 8],
        vec![f32::NEG_INFINITY; 8],
        vec![],
    ] {
        let _ = offer_draft(&d, &ctx, 4, 4, &logits, 0.5);
        let _ = offer_draft(&d, &ctx, 4, 4, &logits, f32::NAN);
    }
    // k = 0 は常に空。
    assert!(d.draft(&ctx, 0).is_empty());
    assert!(d.draft_after(&ctx, 4, 0).is_empty());
}

#[test]
fn sampler_temperature_zero_is_argmax_with_lower_index_ties() {
    let cases: Vec<Vec<f32>> = vec![
        vec![0.0, 1.0, 2.0, 3.0],
        vec![3.0, 3.0, 3.0, 3.0],
        vec![f32::NEG_INFINITY, -1.0, f32::NEG_INFINITY, -1.0],
        vec![f32::INFINITY, 0.0, f32::INFINITY],
        vec![f32::MAX, f32::MIN, 0.0],
        vec![-0.0, 0.0, -0.0, 0.0],
        vec![1.0],
    ];
    for logits in cases {
        let mut s = Sampler::new(Some(0.0), None, None, Some(5039));
        let got = s.sample(&logits);
        // 期待値: 最大値の最初の index (NaN 無しなので単純比較でよい)。
        let mut want = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[want] {
                want = i;
            }
        }
        assert_eq!(got, want, "temperature=0 が argmax と違う: {logits:?}");
    }
}

// ===========================================================================
// 2. MoE top-k の境界
// ===========================================================================

fn assert_valid_selection(sel: &[usize], n: usize, k: usize, ctx: &str) {
    assert_eq!(
        sel.len(),
        k.min(n),
        "{ctx}: 選択数が min(k,n) でない: {sel:?}"
    );
    for w in sel.windows(2) {
        assert!(w[0] < w[1], "{ctx}: 昇順でない/重複: {sel:?}");
    }
    assert!(sel.iter().all(|&i| i < n), "{ctx}: 範囲外 index: {sel:?}");
}

#[test]
fn moe_topk_boundaries_never_panic_and_stay_in_range() {
    let inputs: Vec<(&str, Vec<f32>)> = vec![
        ("empty", vec![]),
        ("all zero", vec![0.0; 8]),
        ("negative", vec![-5.0, -1.0, -3.0, -2.0]),
        ("neg zero", vec![-0.0, 0.0, -0.0, 0.0]),
        ("inf", vec![f32::INFINITY, 1.0, f32::NEG_INFINITY, 0.0]),
        ("all inf", vec![f32::INFINITY; 5]),
        ("nan", vec![f32::NAN, 1.0, f32::NAN, 0.0]),
        ("all nan", vec![f32::NAN; 5]),
        ("ties", vec![1.0, 1.0, 1.0, 1.0]),
    ];
    for (name, probs) in &inputs {
        let n = probs.len();
        for k in [0usize, 1, 2, n, n + 3] {
            let a = router_audit::topk(probs, k);
            let b = router_audit::topk_scan(probs, k);
            let c = router_audit::topk_fast(probs, k);
            assert_valid_selection(&a, n, k, &format!("{name}/nth k={k}"));
            assert_valid_selection(&b, n, k, &format!("{name}/scan k={k}"));
            assert_valid_selection(&c, n, k, &format!("{name}/fast k={k}"));
            // 有限値だけは 3 実装の選択が一致する (NaN は走査規則のみ)。
            if !probs.iter().any(|v| v.is_nan()) {
                assert_eq!(a, b, "{name}/nth vs scan k={k}");
                assert_eq!(a, c, "{name}/nth vs fast k={k}");
            }
        }
        // mask: 全許可 / 全無効 / 短すぎる bit 列。
        for mask in [vec![0u64; 8], vec![u64::MAX; 8], vec![0u64; 1], vec![]] {
            for k in [0usize, 1, 4, 16] {
                let sel = router_audit::topk_mask(probs, k, &mask);
                assert_valid_selection(&sel, n, k, &format!("{name}/mask k={k}"));
            }
        }
    }
}

#[test]
fn moe_topk_rows_and_renorm_handle_degenerate_rows() {
    // 行処理: ne=0 / 空バッチ / k=0 / k>ne / NaN 行。
    for ne in [0usize, 1, 4] {
        for k in [0usize, 1, 4, 9] {
            let (sels, w) = router_audit::topk_rows(&[], ne, k, None, false, None);
            assert!(sels.is_empty() && w.is_empty());
        }
    }
    let probs = vec![0.5f32, 0.5, 0.5, 0.5];
    let (sels, w) = router_audit::topk_rows(&probs, 0, 8, None, false, None);
    assert!(sels.is_empty() && w.is_empty(), "ne=0 で選択が出た");

    // 再正規化: 和 0 / NaN / +Inf / 負は一様 1/k、通常は和 1。
    let cases: Vec<(&str, Vec<f32>, Vec<usize>)> = vec![
        ("zero", vec![0.0, 0.0, 0.0], vec![0, 1]),
        ("nan", vec![f32::NAN, 0.5, 0.5], vec![0, 1]),
        ("inf", vec![f32::INFINITY, 1.0, 0.0], vec![0, 1]),
        ("negative", vec![-1.0, -2.0, 0.0], vec![0, 1]),
        ("normal", vec![0.2, 0.3, 0.5], vec![0, 1]),
    ];
    for (name, pr, sel) in cases {
        let mut w = vec![0.0f32; sel.len()];
        let sum = router_audit::renorm(&pr, &sel, &mut w);
        assert!(
            w.iter().all(|v| v.is_finite()),
            "{name}: 重みが非有限: {w:?}"
        );
        if sum.is_finite() && sum > 0.0 {
            let s: f32 = w.iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "{name}: 重みの和 {s}");
        } else {
            let u = 1.0 / sel.len() as f32;
            assert!(
                w.iter().all(|v| (*v - u).abs() < 1e-6),
                "{name}: 一様でない: {w:?}"
            );
        }
    }
    // 空選択は 0 を返し、何も書かない (panic しない)。
    let mut empty: Vec<f32> = Vec::new();
    assert_eq!(router_audit::renorm(&[], &[], &mut empty), 0.0);
}

#[test]
fn moe_ffn_k_above_experts_fails_closed_without_oob() {
    // `moe_ffn` は k の範囲外を assert で弾く (OOB 読み出しに進まない)。
    // catch_unwind で「panic する = 範囲外を受理しない」ことを固定する。
    use denno_engine::model::moe::{moe_ffn, MoeParams};
    let x = vec![0.0f32; 2];
    let p = MoeParams {
        n_embd: 2,
        n_ffn: 1,
        n_expert: 2,
        n_expert_used: 3, // > n_expert
        norm_topk_prob: true,
        gate_inp: &[0.0; 4],
        gate_inp_bias: None,
        gate_exps: &[0.0; 4],
        up_exps: &[0.0; 4],
        down_exps: &[0.0; 4],
        shexp_gate: None,
        shexp_up: None,
        shexp_down: None,
    };
    let mut out = vec![0.0f32; 2];
    let r = catch_unwind(AssertUnwindSafe(|| moe_ffn(&x, &p, &mut out)));
    assert!(r.is_err(), "k > n_expert を受理してしまった");
}

// ===========================================================================
// 3. 複数スロットの会計: 失敗後の stale 常駐
// ===========================================================================

#[test]
fn failed_single_step_does_not_leave_stale_residency() {
    let mut e = failing_engine(1, "p5039-stale-single");
    let n = e.slot_count();
    assert!(n >= 1);

    let mut s0 = e.begin_chat(None, &msgs("t0"), &greedy(2)).expect("begin");
    e.install_session(&mut s0).expect("install s0");
    let err = e
        .step_chat(&mut s0, &mut |_| {})
        .expect_err("注入失敗が伝播しない");
    assert!(format!("{err:#}").contains("injected"));
    assert_accounting_zero(&e, "単発 step 失敗後");

    // 全スロットを別セッションで埋める。s0 の古い slot はここで再割当てされる。
    let mut held: Vec<ChatSession> = Vec::new();
    for k in 0..n {
        let mut s = e
            .begin_chat(None, &msgs(&format!("t{}", k % 16)), &greedy(2))
            .expect("begin");
        e.install_session(&mut s).expect("install");
        held.push(s);
    }
    assert_eq!(e.slot_busy_count(), n);
    let reserved = e.slot_reserved_total();
    assert!(reserved > 0);

    // stale な「常駐」印で Ok を返してはいけない (空きなし = Err)。
    let r = e.install_session(&mut s0);
    assert!(
        r.is_err(),
        "解放済みセッションの再 install が予約なしで Ok を返した (stale 常駐)"
    );
    assert_eq!(
        e.slot_busy_count(),
        n,
        "失敗した再 install が busy を変えた"
    );
    assert_eq!(
        e.slot_reserved_total(),
        reserved,
        "失敗した再 install が予約を変えた"
    );

    for s in held.iter_mut() {
        e.release_session(s);
    }
    assert_accounting_zero(&e, "全解放後");
}

#[test]
fn failed_batch_step_clears_session_residency() {
    let mut e = failing_engine(3, "p5039-stale-batch");
    let mut s0 = e.begin_chat(None, &msgs("t0"), &greedy(4)).expect("begin");
    let mut s1 = e.begin_chat(None, &msgs("t3"), &greedy(4)).expect("begin");
    e.install_session(&mut s0).expect("install s0");
    e.install_session(&mut s1).expect("install s1");
    assert!(!e.step_chat(&mut s0, &mut |_| {}).expect("prefill s0"));
    assert!(!e.step_chat(&mut s1, &mut |_| {}).expect("prefill s1"));

    let mut refs: Vec<&mut ChatSession> = vec![&mut s0, &mut s1];
    let mut cbs: Vec<Box<dyn FnMut(&str)>> = (0..2)
        .map(|_| Box::new(|_: &str| {}) as Box<dyn FnMut(&str)>)
        .collect();
    let err = e
        .step_chat_batch(&mut refs, &mut cbs)
        .expect_err("バッチ失敗が伝播しない");
    assert!(format!("{err:#}").contains("injected"));
    assert_accounting_zero(&e, "バッチ失敗後");

    // 解放せずに同じセッションを再 install してもよいが、必ず「予約あり」で
    // 再取得される (stale 印で素通りしない)。
    match e.install_session(&mut s0) {
        Ok(()) => {
            assert!(
                e.slot_reserved_total() > 0,
                "再 install が予約なしで Ok を返した (stale 常駐)"
            );
            assert_eq!(e.slot_busy_count(), 1);
        }
        Err(err) => {
            assert!(
                format!("{err:#}").contains("no free KV cache slot"),
                "{err:#}"
            );
        }
    }
    e.release_session(&mut s0);
    e.release_session(&mut s1);
    assert_accounting_zero(&e, "後始末後");
}

#[test]
fn uninstalled_session_steps_fail_closed_without_panic() {
    let mut e = dummy_engine("p5039-uninstalled", None).expect("engine");
    let mut s = e.begin_chat(None, &msgs("t0"), &greedy(2)).expect("begin");

    // 単発 step: expect ではなく Err。
    let err = e
        .step_chat(&mut s, &mut |_| {})
        .expect_err("未 install の step が通った");
    assert!(
        format!("{err:#}").contains("not installed"),
        "想定外のエラー: {err:#}"
    );

    // バッチ step: pick_caches / expect ではなく Err (panic しない)。
    let mut refs: Vec<&mut ChatSession> = vec![&mut s];
    let mut cbs: Vec<Box<dyn FnMut(&str)>> = vec![Box::new(|_: &str| {}) as Box<dyn FnMut(&str)>];
    let err = e
        .step_chat_batch(&mut refs, &mut cbs)
        .expect_err("未 install のバッチ step が通った");
    assert!(
        format!("{err:#}").contains("not installed"),
        "想定外のエラー: {err:#}"
    );
    assert_accounting_zero(&e, "未 install step 後");
}
