//! sampler の「複合フィルタ」エッジテスト (task 2124)。
//!
//! `sampler_edge_1434.rs` / `sampler_extreme_edge_1889.rs` を補完し、
//! **公開 API のみ** を CPU 上で決定的に検証する:
//!
//! 1. 反復抑止 (repetition / frequency / presence / no_repeat_ngram) を適用した
//!    logits に対し、temperature + top_k + top_p を **同時に** 掛けたときの
//!    候補集合と seed 決定論。
//! 2. min_p との相互作用。`Sampler` の公開 API に `min_p` 引数は無く、min_p は
//!    `spec_ngram::offer_draft` の draft 受理判定にだけ存在する。したがって
//!    「ペナルティ適用後の logits」を同じように `offer_draft` へ渡し、
//!    ペナルティが min_p の通過/棄却を反転させることを固定する。
//! 3. 全 `-inf` / NaN への縮退からの復帰: ペナルティ適用で全語彙が `-inf` に
//!    なっても、また NaN が混入しても、パニックせず語彙内・seed 決定論を保つ。
//! 4. 語彙長 1 (single-token vocab) が全フィルタ組み合わせで添字 0 を返す。
//! 5. 複合設定での厳密な seed 決定論 (同一 seed 同一列 / 異なる seed で相違)。
//!
//! 語彙長 0 は `Sampler` の契約外なので扱わない。

use denno_engine::sampler::{argmax_first, AntiRepetition, Sampler};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};

/// 再現性テスト用の決定的な logits 生成器 (線形合同法)。
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // [-8, 8) 程度
        ((self.0 >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 8.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn sampler(
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
) -> Sampler {
    Sampler::new(temp, top_k, top_p, seed)
}

fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<usize> {
    (0..n).map(|_| s.sample(logits)).collect()
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "語彙外の添字 {} (vocab {})", t, vocab);
    }
}

/// `logits` を降順 (同値は添字昇順) に並べた上位 `k` 件の添字集合。
fn top_k_set(logits: &[f32], k: usize) -> std::collections::BTreeSet<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .expect("有限 logits のみを渡す")
            .then(a.cmp(&b))
    });
    order.into_iter().take(k.min(logits.len())).collect()
}

/// 反復抑止の全項目を有効にした代表設定。
fn full_anti() -> AntiRepetition {
    AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(0.5),
        presence_penalty: Some(0.25),
        no_repeat_ngram_size: None,
    }
}

// ---------------------------------------------------------------------------
// 1. ペナルティ + temperature + top_k + top_p の同時適用
// ---------------------------------------------------------------------------

#[test]
fn penalties_reorder_candidates_before_top_k_and_top_p() {
    // raw: t0 が最大 (3.0) だが文脈に 3 回出現。frequency/presence/repetition で
    // 上位から転落する。
    let raw = [3.0f32, 2.0, 1.5, 1.0, 0.5, 0.0];
    let ctx = [0u32, 0, 0, 2];
    let mut logits = raw;
    full_anti().apply(&mut logits, &ctx);
    // t0: 3.0/2.0 - (0.5*3 + 0.25) = -0.25
    // t2: 1.5/2.0 - (0.5*1 + 0.25) =  0.0
    assert_eq!(logits[0], -0.25, "t0 の複合ペナルティ値");
    assert_eq!(logits[2], 0.0, "t2 の複合ペナルティ値");
    assert_eq!(logits[1], 2.0, "未出 t1 は不変");
    assert_eq!(logits[3], 1.0, "未出 t3 は不変");

    // top_k=2 の候補は t1(2.0) と t3(1.0)。raw の argmax だった t0 は入らない。
    let allowed = top_k_set(&logits, 2);
    assert_eq!(
        allowed,
        [1usize, 3].into_iter().collect(),
        "ペナルティ後の top-2 が想定と違う"
    );

    // top_p=0.9 / temp=1.0: 2 候補の累積は 0.731 -> 1.0 なので両方が残る。
    let mut s = sampler(Some(1.0), Some(2), Some(0.9), Some(7));
    let seq = draws(&mut s, &logits, 200);
    assert_in_range(&seq, logits.len());
    for &t in &seq {
        assert!(allowed.contains(&t), "top-2 外の {t} が選ばれた");
    }
    let distinct: std::collections::BTreeSet<usize> = seq.iter().copied().collect();
    assert_eq!(
        distinct,
        [1usize, 3].into_iter().collect(),
        "top_p=0.9 で 2 候補が残らない"
    );

    // top_p=0.5 は先頭の累積 0.731 で cutoff するので t1 に固定される。
    let mut narrow = sampler(Some(1.0), Some(2), Some(0.5), Some(7));
    for _ in 0..200 {
        assert_eq!(
            narrow.sample(&logits),
            1,
            "top_k=2 + top_p=0.5 が t1 に絞らない"
        );
    }

    // top_k=1 は top_p に関係なく t1 固定。
    for top_p in [0.0f32, 0.5, 0.9, 1.0] {
        let mut one = sampler(Some(1.0), Some(1), Some(top_p), Some(7));
        for _ in 0..50 {
            assert_eq!(one.sample(&logits), 1, "top_k=1 が t1 を返さない");
        }
    }
}

#[test]
fn temperature_scales_the_penalized_candidates() {
    // ペナルティ後の 2 候補 [2.0, 1.0] を高温で平坦化しても候補集合は変わらない。
    let mut logits = [3.0f32, 2.0, 1.5, 1.0];
    full_anti().apply(&mut logits, &[0u32, 0, 0, 2]);
    let allowed = top_k_set(&logits, 2);
    for temp in [0.5f32, 1.0, 4.0, 100.0] {
        let mut s = sampler(Some(temp), Some(2), Some(1.0), Some(13));
        let seq = draws(&mut s, &logits, 200);
        assert_in_range(&seq, logits.len());
        for &t in &seq {
            assert!(
                allowed.contains(&t),
                "temp={temp}: top-2 外の {t} が選ばれた"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. min_p (spec_ngram::offer_draft) とペナルティの相互作用
// ---------------------------------------------------------------------------

/// draft の先頭が 0 になる辞書。
fn minp_fixture() -> NgramIndex {
    let mut idx = NgramIndex::new(3, 100, 8, 4);
    idx.feed(&[1, 0, 2, 3]);
    idx
}

/// `logits` 上の token `i` の softmax 確率 (テストの参照計算)。
fn softmax_p(logits: &[f32], i: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    (logits[i] - max).exp() / total
}

#[test]
fn frequency_penalty_flips_min_p_admission() {
    let idx = minp_fixture();
    let raw = [1.0f32, 0.0, -1.0, -2.0];
    // 前提: ペナルティ無しなら draft 先頭 0 は min_p 0.2 を通る。
    assert_eq!(offer_draft(&idx, &[], 1, 4, &raw, 0.0), vec![0, 2, 3]);
    let p_raw = softmax_p(&raw, 0);
    assert!(p_raw > 0.2, "前提: raw の p0={p_raw} が 0.2 を超える");

    // frequency=1.0 で t0 は 1.0 - 3回*1.0 = -2.0 まで下がる。
    let mut penalized = raw;
    AntiRepetition {
        frequency_penalty: Some(1.0),
        ..Default::default()
    }
    .apply(&mut penalized, &[0u32, 0, 0]);
    assert_eq!(penalized[0], -2.0, "frequency 3 回の減算値");

    let p_pen = softmax_p(&penalized, 0);
    assert!(
        p_pen < p_raw,
        "ペナルティで draft 先頭の確率が下がっていない: {p_pen} >= {p_raw}"
    );

    // raw とペナルティ後の中間の閾値なら、通過/棄却が反転する。
    let threshold = (p_raw + p_pen) / 2.0;
    assert_eq!(
        offer_draft(&idx, &[], 1, 4, &raw, threshold),
        vec![0, 2, 3],
        "raw は min_p={threshold} を通るはず"
    );
    assert!(
        offer_draft(&idx, &[], 1, 4, &penalized, threshold).is_empty(),
        "ペナルティ後は min_p={threshold} で棄却されるはず"
    );

    // 閾値がペナルティ後の確率より低ければ通り、0 以下なら無効 (素通し)。
    assert_eq!(
        offer_draft(&idx, &[], 1, 4, &penalized, p_pen * 0.99),
        vec![0, 2, 3],
        "p > min_p は通す"
    );
    for min_p in [0.0f32, -1.0, -0.0] {
        assert_eq!(
            offer_draft(&idx, &[], 1, 4, &penalized, min_p),
            vec![0, 2, 3],
            "min_p={min_p} は無効のはず"
        );
    }
}

#[test]
fn penalized_logits_flip_sampler_argmax_and_min_p_together() {
    // raw の argmax は t0。frequency ペナルティで t1 が argmax になり、
    // 同じペナルティ後 logits では draft 先頭 0 が min_p で落ちる。
    let idx = minp_fixture();
    let raw = [1.0f32, 0.0, -1.0, -2.0];
    assert_eq!(argmax_first(&raw), 0, "前提: raw の argmax は t0");

    let mut penalized = raw;
    AntiRepetition {
        frequency_penalty: Some(1.0),
        ..Default::default()
    }
    .apply(&mut penalized, &[0u32, 0, 0]);
    assert_eq!(argmax_first(&penalized), 1, "ペナルティ後の argmax は t1");

    // temperature + top_k + top_p を同時に掛けても t1 に固定される。
    let mut s = sampler(Some(1.0), Some(1), Some(0.9), Some(3));
    for _ in 0..100 {
        assert_eq!(s.sample(&penalized), 1, "ペナルティ後の top-1 が t1 でない");
    }

    // 同じ logits の min_p 判定: draft 先頭 0 は棄却、min_p=0 なら素通し。
    assert!(offer_draft(&idx, &[], 1, 4, &penalized, 0.2).is_empty());
    assert_eq!(offer_draft(&idx, &[], 1, 4, &penalized, 0.0), vec![0, 2, 3]);
}

#[test]
fn min_p_with_all_negative_infinity_does_not_panic() {
    // ペナルティで全語彙が -inf になっても offer_draft は範囲内で完結する
    // (softmax は NaN になるが `p < min_p` が偽なので draft は素通し)。
    let idx = minp_fixture();
    let logits = [f32::NEG_INFINITY; 4];
    assert_eq!(offer_draft(&idx, &[], 1, 4, &logits, 0.5), vec![0, 2, 3]);
    assert_eq!(offer_draft(&idx, &[], 1, 4, &logits, 1.0), vec![0, 2, 3]);
}

// ---------------------------------------------------------------------------
// 3. 全 -inf / NaN への縮退からの復帰
// ---------------------------------------------------------------------------

#[test]
fn all_negative_infinity_survives_penalties_and_all_sampler_modes() {
    let vocab = 6usize;
    let mut logits = vec![f32::NEG_INFINITY; vocab];
    full_anti().apply(&mut logits, &[0u32, 1, 2, 3]);
    assert!(
        logits.iter().all(|x| *x == f32::NEG_INFINITY),
        "全 -inf がペナルティで有限値に変わった"
    );

    for (temp, top_k, top_p) in [
        (0.0f32, None, None),
        (1.0, None, None),
        (1.0, Some(vocab), None),
        (1.0, Some(3), None),
        (1.0, None, Some(0.9f32)),
        (1.0, Some(vocab), Some(0.9)),
    ] {
        let mut a = sampler(Some(temp), top_k, top_p, Some(21));
        let mut b = sampler(Some(temp), top_k, top_p, Some(21));
        let sa = draws(&mut a, &logits, 40);
        let sb = draws(&mut b, &logits, 40);
        assert_eq!(
            sa, sb,
            "全 -inf で seed 決定論が破れた: {temp} {top_k:?} {top_p:?}"
        );
        assert_in_range(&sa, vocab);
    }
}

#[test]
fn no_repeat_ngram_can_mask_entire_vocab_then_sampler_recovers_in_range() {
    // 語彙 2 / 文脈 [1,0,1,1] / n=2: 接頭辞 (1) の続きは 0 と 1 の両方なので
    // no_repeat_ngram が全語彙を -inf にする。
    let mut logits = [1.0f32, 1.0];
    AntiRepetition {
        no_repeat_ngram_size: Some(2),
        ..Default::default()
    }
    .apply(&mut logits, &[1u32, 0, 1, 1]);
    assert_eq!(
        logits,
        [f32::NEG_INFINITY; 2],
        "全語彙が -inf になっていない"
    );

    for (temp, top_k, top_p) in [
        (0.0f32, None, None),
        (1.0, None, None),
        (1.0, Some(2usize), None),
        (1.0, None, Some(0.9f32)),
        (1.0, Some(2), Some(0.9)),
    ] {
        let mut a = sampler(Some(temp), top_k, top_p, Some(77));
        let mut b = sampler(Some(temp), top_k, top_p, Some(77));
        let sa = draws(&mut a, &logits, 32);
        let sb = draws(&mut b, &logits, 32);
        assert_eq!(sa, sb, "全 -inf マスクで決定論が破れた");
        assert_in_range(&sa, 2);
    }
}

#[test]
fn nan_mixed_logits_stay_masked_after_penalties() {
    let raw = [0.0f32, f32::NAN, 1.0, f32::NAN, 2.0, f32::NAN];
    let mut logits = raw;
    full_anti().apply(&mut logits, &[1u32, 3, 5, 0, 0]);
    for i in [1usize, 3, 5] {
        assert!(logits[i].is_nan(), "NaN 位置 {i} がペナルティで変わった");
    }
    assert!(logits[4] > logits[2], "有限値の順序が壊れた");
    assert_eq!(argmax_first(&logits), 4, "NaN を無視した argmax が違う");

    let allowed: std::collections::BTreeSet<usize> = [0usize, 2, 4].into_iter().collect();
    for (temp, top_k, top_p) in [
        (1.0f32, None, None),
        (1.0, Some(6usize), None),
        (1.0, None, Some(0.9f32)),
        (1.0, Some(6), Some(0.9)),
        (0.3, Some(3), Some(0.5)),
    ] {
        let mut s = sampler(Some(temp), top_k, top_p, Some(31));
        let seq = draws(&mut s, &logits, 300);
        assert_in_range(&seq, logits.len());
        for t in seq {
            assert!(allowed.contains(&t), "NaN 添字 {t} が選ばれた");
        }
    }
    // 唯一の有限トークンが残る場合も同じ。
    let mut one = [f32::NAN, -3.0, f32::NAN];
    full_anti().apply(&mut one, &[0u32, 2]);
    let mut g = sampler(Some(0.0), None, None, Some(0));
    assert_eq!(g.sample(&one), 1);
    let mut s = sampler(Some(1.0), Some(3), Some(0.9), Some(1));
    assert!(draws(&mut s, &one, 50).iter().all(|&t| t == 1));
}

#[test]
fn all_nan_after_penalties_is_deterministic_and_in_range() {
    let mut logits = vec![f32::NAN; 5];
    full_anti().apply(&mut logits, &[0u32, 1, 2]);
    assert!(logits.iter().all(|x| x.is_nan()), "全 NaN が崩れた");
    for (temp, top_k, top_p) in [
        (0.0f32, None, None),
        (1.0, None, None),
        (1.0, Some(5usize), None),
        (1.0, None, Some(0.9f32)),
        (1.0, Some(5), Some(0.9)),
    ] {
        let mut a = sampler(Some(temp), top_k, top_p, Some(5));
        let mut b = sampler(Some(temp), top_k, top_p, Some(5));
        let sa = draws(&mut a, &logits, 32);
        let sb = draws(&mut b, &logits, 32);
        assert_eq!(sa, sb, "全 NaN で決定論が破れた");
        assert_in_range(&sa, logits.len());
    }
}

// ---------------------------------------------------------------------------
// 4. 語彙長 1
// ---------------------------------------------------------------------------

#[test]
fn single_token_vocab_always_returns_zero() {
    let ctx = [0u32, 0, 0];
    let anti = AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(1.0),
        presence_penalty: Some(1.0),
        no_repeat_ngram_size: Some(2),
    };
    for raw in [[5.0f32], [f32::NEG_INFINITY], [f32::NAN], [-1e30], [0.0]] {
        let mut logits = raw;
        anti.apply(&mut logits, &ctx);
        for temp in [0.0f32, 1.0, 1e6] {
            for top_k in [None, Some(0usize), Some(1), Some(9)] {
                for top_p in [None, Some(0.0f32), Some(0.5), Some(1.0)] {
                    let mut s = sampler(Some(temp), top_k, top_p, Some(9));
                    for _ in 0..16 {
                        assert_eq!(
                            s.sample(&logits),
                            0,
                            "語彙 1 で 0 以外: raw={raw:?} temp={temp} k={top_k:?} p={top_p:?}"
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 複合設定での厳密な seed 決定論
// ---------------------------------------------------------------------------

#[test]
fn combined_filters_are_strictly_seed_deterministic() {
    let vocab = 257usize;
    let mut gen = Lcg::new(0x2124_abcd);
    let raw = gen.vec(vocab);
    let ctx: Vec<u32> = (0..40u32).map(|i| (i * 7) % vocab as u32).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.1),
        no_repeat_ngram_size: Some(3),
    };
    let mut penalized = raw.clone();
    anti.apply(&mut penalized, &ctx);
    let allowed = top_k_set(&penalized, 24);

    let run = |seed: u64| {
        let mut s = sampler(Some(0.85), Some(24), Some(0.92), Some(seed));
        draws(&mut s, &penalized, 300)
    };
    let a = run(424242);
    let b = run(424242);
    assert_eq!(a, b, "複合フィルタで同一 seed の列が割れた");
    assert_in_range(&a, vocab);
    for &t in &a {
        assert!(allowed.contains(&t), "top-24 外の {t} が選ばれた");
    }
    let distinct: std::collections::BTreeSet<usize> = a.iter().copied().collect();
    assert!(distinct.len() > 1, "複合フィルタで 1 トークンしか出ない");

    // 毎ステップ raw にペナルティを掛け直しても同じ列 (RNG 消費が変わらない)。
    let mut per_step = sampler(Some(0.85), Some(24), Some(0.92), Some(424242));
    let c: Vec<usize> = (0..300)
        .map(|_| {
            let mut l = raw.clone();
            anti.apply(&mut l, &ctx);
            per_step.sample(&l)
        })
        .collect();
    assert_eq!(a, c, "ペナルティ適用の有無で RNG 消費が変わった");

    // seed が違えば列も違う (300 ステップ一致は事実上あり得ない)。
    let d = run(424243);
    assert_ne!(a, d, "seed を変えても同一列 = seed が効いていない");
}
