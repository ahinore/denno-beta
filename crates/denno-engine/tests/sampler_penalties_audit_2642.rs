//! sampler の penalty 相互作用・窓の端・同点タイブレークの監査 (task 2642)。
//!
//! `src/sampler.rs` の公開 API だけで CPU 上で決定的に検証する:
//!
//! 1. 負 logits と repetition_penalty: HF の符号規則 (`logit < 0 → *p`,
//!    それ以外 → `/p`) とビット一致すること、`±0.0` の符号が保たれること、
//!    `±inf` / NaN が NaN を新たに作らないこと。
//! 2. 負 logits と frequency / presence: 単純減算で、負の logit はより負に
//!    なる (符号反転しない)。負の係数は加算方向。有限入力から NaN を作らない。
//! 3. 飽和: `f * count` が f32 の上限を超えると logit は -inf に飽和し、
//!    サンプラはそれを選ばない。全トークンが飽和した場合は greedy が先頭、
//!    plain は範囲内の末尾へフォールバックする (決定論的)。
//! 4. 窓の端: 空文脈 / 語彙外だけの文脈は 4 種すべてビット完全 no-op。
//!    1 トークン文脈はその添字だけを触る。巨大文脈 (20 万トークン) でも
//!    counts と減算は厳密で、文脈の並び順に依存しない。
//!    no_repeat_ngram は巨大文脈でも独立実装と一致し、`n > 文脈長` は no-op。
//! 5. 同点タイブレーク: top-k / top-p 部分集合の**選択**も「値降順 → 添字昇順」。
//!    同値が候補数 k を超える入力で、旧フル安定ソートと同じ「低い添字から」
//!    が選ばれること (P2642 で修正した退行の回帰テスト)。
//! 6. penalty が同点を作ったときの greedy / top-k=1 は最小添字を選ぶ。
//!    文脈の並びを変えても結果はビット同一 (penalty は RNG 不使用)。
//!
//! CPU-only・決定的。乱数は自前の LCG と `StdRng` の固定 seed のみ。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_no_repeat_ngram, apply_repetition_penalty, context_counts,
    AntiRepetition, FreqPresencePenalty, Sampler,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 決定的な logits 生成器 (線形合同法)。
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
        ((self.0 >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 8.0
    }
}

/// 旧実装 (P8 最適化前) の参照実装。同点は安定ソートで添字昇順。
/// 1 サンプルにつき `rng.gen::<f32>()` を 1 回だけ消費するので、
/// 高速パスと系列を直接比較できる。
fn legacy_sample(
    temperature: f32,
    top_k: Option<usize>,
    rng: &mut StdRng,
    logits: &[f32],
) -> usize {
    let mut v: Vec<(f32, usize)> = logits
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, x)| (x / temperature, i))
        .collect();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(k) = top_k {
        v.truncate(k.max(1));
    }
    let max = v[0].0;
    let probs: Vec<f32> = v.iter().map(|(x, _)| (x - max).exp()).collect();
    let total: f32 = probs.iter().sum();
    let mut u = rng.gen::<f32>() * total;
    for (i, pr) in probs.iter().enumerate() {
        u -= pr;
        if u <= 0.0 {
            return v[i].1;
        }
    }
    v[v.len() - 1].1
}

// ---------- 1. 負 logits と repetition_penalty ----------

/// 符号規則: 負は乗算 (より負へ)、正は除算 (より小へ)。HF の
/// `torch.where(score < 0, score * p, score / p)` とビット一致する。
/// 境界 (0.0 / -0.0) は両方 0 のまま、符号ビットも保たれる。
#[test]
fn repetition_penalty_matches_hf_sign_rule_on_negative_logits() {
    let base = [-8.0f32, -2.0, -1e-30, -0.0, 0.0, 1e-30, 2.0, 8.0];
    let ctx: Vec<u32> = (0..base.len() as u32).collect();
    for &penalty in &[0.25f32, 0.5, 1.5, 2.0, 100.0] {
        let mut got = base;
        apply_repetition_penalty(&mut got, &ctx, penalty);
        for (i, &b) in base.iter().enumerate() {
            let want = if b < 0.0 { b * penalty } else { b / penalty };
            assert_eq!(
                got[i].to_bits(),
                want.to_bits(),
                "idx {i} penalty {penalty}: HF 規則と不一致"
            );
        }
        // 負はより負 / 正はより小 (penalty > 1)
        if penalty > 1.0 {
            assert!(got[0] < base[0]);
            assert!(got[1] < base[1]);
            assert!(got[6] < base[6]);
        }
        // 0.0 / -0.0 は符号ビットごと不変
        assert_eq!(got[3].to_bits(), (-0.0f32).to_bits(), "penalty {penalty}");
        assert_eq!(got[4].to_bits(), 0.0f32.to_bits(), "penalty {penalty}");
    }
}

/// 非有限 logits はそのまま保存される (NaN を作らない・消さない)。
#[test]
fn repetition_penalty_preserves_non_finite_logits() {
    let mut l = vec![f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0];
    apply_repetition_penalty(&mut l, &[0, 1, 2], 2.0);
    assert_eq!(l[0], f32::INFINITY);
    assert_eq!(l[1], f32::NEG_INFINITY);
    assert!(l[2].is_nan(), "NaN は NaN のまま");
    assert_eq!(l[3], 1.0, "文脈外は不変");
}

// ---------- 2. 負 logits と frequency / presence ----------

/// 負の logit は単純減算でより負になる (符号反転・NaN なし)。
/// 負の係数は加算方向。0.0 から引くと -0.0 ではなく負の値になる。
#[test]
fn freq_presence_on_negative_logits_subtract_exactly() {
    let base = [-4.0f32, -0.5, -0.0, 0.5, 4.0];
    let counts = [2u32; 5];
    let fp = FreqPresencePenalty {
        frequency: 0.25,
        presence: 0.5,
    };
    let sub = 0.25f32 * 2.0 + 0.5;
    let mut got = base;
    apply_freq_presence_penalty(&mut got, &counts, &fp);
    for (i, &b) in base.iter().enumerate() {
        assert_eq!(got[i].to_bits(), (b - sub).to_bits(), "idx {i}");
        assert!(got[i] <= b, "減算で増えた: idx {i}");
        assert!(!got[i].is_nan(), "有限入力から NaN: idx {i}");
    }
    assert_eq!(got[2], -1.0, "0.0 から引いた結果は -1.0 (-0.0 ではない)");

    // 負の係数は加算方向 (減算の逆)
    let mut up = base;
    apply_freq_presence_penalty(
        &mut up,
        &counts,
        &FreqPresencePenalty {
            frequency: -0.25,
            presence: -0.5,
        },
    );
    for (i, &b) in base.iter().enumerate() {
        assert_eq!(up[i].to_bits(), (b + sub).to_bits(), "idx {i}");
        assert!(up[i] >= b, "負の係数で減った: idx {i}");
    }
}

/// 有限 logits × 有限係数 × 現実的な回数の全格子で NaN を作らない。
/// 同じ入力 2 回でビット同一 (決定論)。
#[test]
fn freq_presence_never_makes_nan_from_finite_inputs() {
    let mags = [-1e30f32, -1.0, -1e-30, -0.0, 0.0, 1e-30, 1.0, 1e30];
    for &f in &[0.05f32, 1.0, 10.0, 1e30] {
        for &p in &[0.0f32, 0.5, 10.0] {
            for count in [0u32, 1, 3, 1000] {
                let counts = vec![count; mags.len()];
                let fp = FreqPresencePenalty {
                    frequency: f,
                    presence: p,
                };
                let mut a = mags.to_vec();
                apply_freq_presence_penalty(&mut a, &counts, &fp);
                let mut b = mags.to_vec();
                apply_freq_presence_penalty(&mut b, &counts, &fp);
                for i in 0..a.len() {
                    assert!(
                        !a[i].is_nan(),
                        "NaN 発生: f={f} p={p} count={count} idx={i}"
                    );
                }
                assert_eq!(bits_of(&a), bits_of(&b), "2 回で不一致");
            }
        }
    }
    // repetition penalty も有限 logits から NaN を作らない
    let ctx: Vec<u32> = (0..mags.len() as u32).collect();
    for &penalty in &[0.25f32, 2.0, 1e30] {
        let mut got = mags.to_vec();
        apply_repetition_penalty(&mut got, &ctx, penalty);
        for (i, x) in got.iter().enumerate() {
            assert!(!x.is_nan(), "repetition penalty {penalty} idx {i} で NaN");
        }
    }
}

// ---------- 3. 飽和 ----------

/// `f * count` が f32 の上限を超えると logit は -inf に飽和し、
/// greedy / plain のどちらもそのトークンを選ばない。
#[test]
fn huge_frequency_saturates_to_neg_inf_and_is_never_sampled() {
    let mut l = vec![0.0f32, 1.0];
    apply_freq_presence_penalty(
        &mut l,
        &[4, 0],
        &FreqPresencePenalty {
            frequency: 1e38,
            presence: 0.0,
        },
    );
    assert_eq!(l[0], f32::NEG_INFINITY, "飽和は -inf (NaN ではない)");
    assert_eq!(l[1], 1.0);

    let mut g = Sampler::new(Some(0.0), None, None, Some(1));
    assert_eq!(g.sample(&l), 1, "greedy が飽和トークンを選んだ");
    let mut p = Sampler::new(Some(1.0), None, None, Some(2));
    for _ in 0..200 {
        assert_eq!(p.sample(&l), 1, "plain が飽和トークンを選んだ");
    }
}

/// 全トークンが飽和 (-inf) した場合のフォールバック。greedy は先頭 (同点の
/// 規則)、plain は softmax が NaN に潰れるため末尾添字へ落ちる (task 942 の
/// 文書化済み挙動)。どちらも範囲内・決定論的であることを固定する。
#[test]
fn all_saturated_logits_fall_back_in_range_deterministically() {
    let mut l = vec![0.0f32; 4];
    apply_freq_presence_penalty(
        &mut l,
        &[4, 4, 4, 4],
        &FreqPresencePenalty {
            frequency: 1e38,
            presence: 0.0,
        },
    );
    assert!(l.iter().all(|x| *x == f32::NEG_INFINITY));

    let mut g = Sampler::new(Some(0.0), None, None, Some(3));
    assert_eq!(g.sample(&l), 0, "greedy の同点は先頭");

    let mut a = Sampler::new(Some(1.0), None, None, Some(3));
    let mut b = Sampler::new(Some(1.0), None, None, Some(3));
    for _ in 0..20 {
        let x = a.sample(&l);
        let y = b.sample(&l);
        assert_eq!(x, y, "全 -inf で非決定");
        assert!(x < l.len(), "範囲外の添字 {x}");
    }
}

/// no_repeat_ngram は最後に -inf を書くので、前段の penalty の結果に関わらず
/// 禁止トークンは -inf になる (マスクが最後である契約)。
#[test]
fn ngram_mask_sanitizes_prior_nan_on_banned_tokens() {
    let ctx = [2u32, 1, 2, 2, 1, 2]; // counts: 1 が 2 回・2 が 4 回
    let fp = FreqPresencePenalty {
        frequency: 2e38,
        presence: 0.0,
    };
    // task 4639: 文脈内トークンは減算が +inf に飽和する (2e38 * 2 は f32 で +inf)。
    // 以前は `inf - inf = NaN` を書いていたが、penalty は logits を NaN にしない
    // 契約にした (入力が +inf なら +inf のまま)。
    let mut probe = vec![f32::INFINITY; 4];
    apply_freq_presence_penalty(&mut probe, &context_counts(&ctx, 4), &fp);
    assert!(
        probe.iter().all(|x| *x == f32::INFINITY),
        "penalty が +inf を NaN にした: {probe:?}"
    );

    // 末尾接頭辞 (2) の続き 1 と 2 が禁止 → 前段の結果を -inf で上書き
    let mut l = vec![f32::INFINITY; 4];
    let anti = AntiRepetition {
        repetition_penalty: None,
        frequency_penalty: Some(2e38),
        presence_penalty: None,
        no_repeat_ngram_size: Some(2),
    };
    anti.apply(&mut l, &ctx);
    assert_eq!(l[1], f32::NEG_INFINITY, "禁止トークンが -inf でない");
    assert_eq!(l[2], f32::NEG_INFINITY, "禁止トークンが -inf でない");
    assert_eq!(l[0], f32::INFINITY, "文脈外は不変");
    assert_eq!(l[3], f32::INFINITY, "文脈外は不変");

    // +inf が残るので支配トークン (最初の +inf) が選ばれる。範囲内・決定論的。
    let mut s = Sampler::new(Some(1.0), Some(3), None, Some(5));
    let mut t = Sampler::new(Some(1.0), Some(3), None, Some(5));
    for _ in 0..50 {
        let i = s.sample(&l);
        assert_eq!(i, t.sample(&l), "非決定");
        assert!(i < l.len());
        assert_ne!(i, 1, "禁止トークンが選ばれた");
        assert_ne!(i, 2, "禁止トークンが選ばれた");
    }
}

// ---------- 4. 窓の端 ----------

/// 空文脈 / 語彙外だけの文脈は 4 種すべてビット完全 no-op。
/// counts も空 (語彙 0) または全 0。
#[test]
fn empty_context_is_bit_identical_noop_for_all_penalties() {
    let base = vec![
        f32::INFINITY,
        -3.5,
        -0.0,
        0.0,
        2.25,
        f32::NEG_INFINITY,
        f32::NAN,
        1e30,
    ];
    let anti = AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(0.5),
        presence_penalty: Some(0.25),
        no_repeat_ngram_size: Some(2),
    };
    assert!(!anti.is_noop(), "前提: 有効な設定");

    let mut got = base.clone();
    anti.apply(&mut got, &[]);
    assert_eq!(bits_of(&got), bits_of(&base), "空文脈でビットが変わった");

    let mut got2 = base.clone();
    anti.apply(&mut got2, &[u32::MAX, base.len() as u32, 1_000_000]);
    assert_eq!(
        bits_of(&got2),
        bits_of(&base),
        "語彙外だけの文脈でビットが変わった"
    );

    let mut x = base.clone();
    apply_repetition_penalty(&mut x, &[], 2.0);
    apply_freq_presence_penalty(
        &mut x,
        &context_counts(&[], base.len()),
        &FreqPresencePenalty {
            frequency: 0.5,
            presence: 0.25,
        },
    );
    apply_no_repeat_ngram(&mut x, &[], 2);
    assert_eq!(bits_of(&x), bits_of(&base), "各関数の直接呼びでも変わった");

    assert_eq!(context_counts(&[], 3), vec![0, 0, 0]);
    assert!(context_counts(&[0, 1, u32::MAX], 0).is_empty());
}

/// 1 トークン文脈はその添字だけを触る (語彙の先頭と末尾)。
#[test]
fn single_token_context_touches_only_that_index() {
    let n = 9usize;
    for &t in &[0usize, n - 1] {
        let base: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 2.0).collect();
        let anti = AntiRepetition {
            repetition_penalty: Some(2.0),
            frequency_penalty: Some(0.25),
            presence_penalty: Some(0.5),
            no_repeat_ngram_size: None,
        };
        let mut got = base.clone();
        anti.apply(&mut got, &[t as u32]);
        for i in 0..n {
            if i == t {
                continue;
            }
            assert_eq!(
                got[i].to_bits(),
                base[i].to_bits(),
                "文脈 {t} で添字 {i} が変わった"
            );
        }
        let b = base[t];
        let rep = if b > 0.0 { b / 2.0 } else { b * 2.0 };
        let want = rep - (0.25f32 * 1.0 + 0.5);
        assert_eq!(got[t].to_bits(), want.to_bits(), "文脈 {t}");
    }
}

/// 巨大文脈 (20 万トークン): counts は厳密、減算は f32 の式どおり、
/// 文脈の並びを逆にしてもビット同一。
#[test]
fn huge_window_counts_are_exact_and_order_independent() {
    let vocab = 257usize;
    let ctx: Vec<u32> = (0..200_000u32).map(|i| i % vocab as u32).collect();
    let counts = context_counts(&ctx, vocab);
    let mut want = vec![0u32; vocab];
    for &t in &ctx {
        want[t as usize] += 1;
    }
    assert_eq!(counts, want, "巨大文脈の counts が独立計算と違う");
    assert_eq!(counts.iter().sum::<u32>(), ctx.len() as u32);

    let base: Vec<f32> = (0..vocab)
        .map(|i| ((i * 13) % 41) as f32 * 0.25 - 5.0)
        .collect();
    let fp = FreqPresencePenalty {
        frequency: 0.1,
        presence: 0.05,
    };
    let mut a = base.clone();
    apply_freq_presence_penalty(&mut a, &counts, &fp);
    for i in 0..vocab {
        let sub = 0.1f32 * counts[i] as f32 + 0.05;
        assert_eq!(a[i].to_bits(), (base[i] - sub).to_bits(), "idx {i}");
        assert!(a[i].is_finite(), "巨大文脈で非有限: idx {i}");
    }

    let mut rev = ctx.clone();
    rev.reverse();
    let mut b = base.clone();
    apply_freq_presence_penalty(&mut b, &context_counts(&rev, vocab), &fp);
    assert_eq!(bits_of(&a), bits_of(&b), "文脈の並び順で結果が変わった");
}

/// 巨大文脈の no_repeat_ngram は独立実装と一致し、`n > 文脈長` は no-op。
#[test]
fn huge_window_ngram_matches_independent_scan() {
    let vocab = 64usize;
    let mut lcg = Lcg::new(0x9e37_79b9_7f4a_7c15);
    let ctx: Vec<u32> = (0..100_000)
        .map(|_| (lcg.next_f32().abs() * 1e6) as u32 % vocab as u32)
        .collect();
    let n = 2usize;
    let base = vec![0.5f32; vocab];
    let mut got = base.clone();
    apply_no_repeat_ngram(&mut got, &ctx, n);

    // 独立実装: 末尾 (n-1) トークンに一致する各位置の続きを -inf にする。
    let prefix = &ctx[ctx.len() - (n - 1)..];
    let mut want = base.clone();
    for i in 0..=ctx.len() - n {
        if &ctx[i..i + n - 1] == prefix {
            want[ctx[i + n - 1] as usize] = f32::NEG_INFINITY;
        }
    }
    assert_eq!(
        bits_of(&got),
        bits_of(&want),
        "巨大文脈の ngram マスクが違う"
    );
    assert!(
        got.iter().any(|x| *x == f32::NEG_INFINITY),
        "前提: 100k 文脈で n=2 なら必ず 1 つ以上は禁止される"
    );

    let mut x = base.clone();
    apply_no_repeat_ngram(&mut x, &ctx, ctx.len() + 1);
    assert_eq!(bits_of(&x), bits_of(&base), "n > 文脈長 が no-op でない");
}

// ---------- 5. 同点タイブレーク (P2642 の修正の回帰) ----------

/// top-k の**選択**も「値降順 → 添字昇順」。全同値なら 0..k が選ばれる。
/// 修正前は全同値 64 語彙 k=4 で {2,3,4,36} が残った (quickselect 任せ)。
#[test]
fn top_k_ties_keep_the_lowest_indices() {
    let logits = vec![1.0f32; 64];
    for &k in &[1usize, 2, 4, 17] {
        let mut s = Sampler::new(Some(1.0), Some(k), None, Some(7));
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..500 {
            seen.insert(s.sample(&logits));
        }
        let want: std::collections::BTreeSet<usize> = (0..k).collect();
        assert_eq!(seen, want, "k={k}: 同値の選択が添字昇順でない");
    }

    // 同値ブロックが k を超える場合: 低い添字から k 個
    let mut logits = vec![0.0f32; 64];
    for i in 10..15 {
        logits[i] = 5.0;
    }
    let mut s = Sampler::new(Some(1.0), Some(3), None, Some(11));
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..500 {
        seen.insert(s.sample(&logits));
    }
    let want: std::collections::BTreeSet<usize> = (10..13).collect();
    assert_eq!(seen, want, "同値ブロックの選択が添字昇順でない");
}

/// 同値が多い入力で top-k 高速パスが旧フル安定ソート参照と系列一致する。
#[test]
fn top_k_matches_legacy_stable_sort_under_heavy_ties() {
    let mut lcg = Lcg::new(0x5eed_1234_9abc_def0);
    // 値域を 5 段階に潰して大量の同値を作る
    let logits: Vec<f32> = (0..300)
        .map(|_| (lcg.next_f32().abs() % 5.0).floor())
        .collect();
    for &k in &[1usize, 2, 3, 7, 17, 300] {
        let mut a = Sampler::new(Some(1.0), Some(k), None, Some(42));
        let mut rng_ref = StdRng::seed_from_u64(42);
        for step in 0..100 {
            let got = a.sample(&logits);
            let want = legacy_sample(1.0, Some(k), &mut rng_ref, &logits);
            assert_eq!(got, want, "k={k} step={step}: 旧安定ソートと不一致");
        }
    }
}

/// top-p の部分集合境界 (2048) が同値ブロックの内側に来ても、
/// 選ばれるのは「低い添字から」だけ。修正前は 2048..2099 の同値要素が
/// 部分集合に混ざり、添字 2028 以降がサンプルされ得た。
#[test]
fn top_p_subset_boundary_ties_keep_the_lowest_indices() {
    let vocab = 3000usize;
    let mut logits = vec![-10.0f32; vocab];
    for i in 0..2100 {
        logits[i] = 5.0;
    }
    let mut s = Sampler::new(Some(1.0), None, Some(0.99), Some(13));
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..20_000 {
        seen.insert(s.sample(&logits));
    }
    // 部分集合 = 同値 2100 個のうち低い 2048 個、cutoff = 2028。
    assert!(
        seen.iter().all(|&i| i < 2028),
        "cutoff より後ろの添字が選ばれた: {:?}",
        seen.iter().filter(|&&i| i >= 2028).collect::<Vec<_>>()
    );
    assert!(seen.contains(&2027), "cutoff 末尾 (2027) が選ばれない");
    assert_eq!(seen.len(), 2028, "選ばれる集合が 0..2028 でない");
}

// ---------- 6. penalty が作る同点と並び順 ----------

/// penalty で logit が同値になったら greedy / top-k=1 は最小添字を選ぶ。
#[test]
fn penalties_that_create_ties_break_to_the_lowest_index() {
    // presence 1.0 で token 1 の 2.0 が 1.0 に落ち、token 0 と同値
    let mut logits = vec![1.0f32, 2.0];
    let anti = AntiRepetition {
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: Some(1.0),
        no_repeat_ngram_size: None,
    };
    anti.apply(&mut logits, &[1]);
    assert_eq!(logits[0], logits[1], "前提: 同値になっている");
    for _ in 0..50 {
        let mut g = Sampler::new(Some(0.0), None, None, Some(9));
        assert_eq!(g.sample(&logits), 0, "greedy が同点で最小添字を選ばない");
        let mut k1 = Sampler::new(Some(1.0), Some(1), None, Some(9));
        assert_eq!(k1.sample(&logits), 0, "top_k=1 が最小添字を選ばない");
    }

    // frequency で同値化 (1.5 - 2*0.25 = 1.0)
    let mut l2 = vec![1.0f32, 1.5];
    apply_freq_presence_penalty(
        &mut l2,
        &[0u32, 2, 0],
        &FreqPresencePenalty {
            frequency: 0.25,
            presence: 0.0,
        },
    );
    assert_eq!(l2[0], l2[1]);
    let mut g = Sampler::new(Some(0.0), None, None, Some(9));
    assert_eq!(g.sample(&l2), 0);
}

/// 文脈の並びを変えても repetition / frequency / presence の適用結果は
/// ビット同一 (ユニーク集合と counts だけに依存・RNG 不使用)。
/// no_repeat_ngram だけは n-gram の**並び**が意味なので順序依存 — その
/// 違いも併せて固定する (順序を無視してはいけない)。
#[test]
fn context_permutation_does_not_change_penalty_result() {
    let base: Vec<f32> = {
        let mut lcg = Lcg::new(0xdead_0000_beef_0001);
        (0..24).map(|_| lcg.next_f32()).collect()
    };
    let ctx = [1u32, 1, 2, 3, 1, 2, 4, 7, 7, 7, 11, 2];
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.4),
        presence_penalty: Some(0.15),
        no_repeat_ngram_size: None,
    };
    let mut first = base.clone();
    anti.apply(&mut first, &ctx);
    let want = bits_of(&first);

    // 決定的な 5 通りの並べ替え
    let perms: [Vec<u32>; 5] = [
        ctx.iter().rev().copied().collect(),
        ctx[6..].iter().chain(ctx[..6].iter()).copied().collect(),
        [11u32, 2, 7, 1, 4, 2, 1, 3, 2, 7, 1, 7].to_vec(),
        ctx[3..].iter().chain(ctx[..3].iter()).copied().collect(),
        {
            let mut v: Vec<u32> = ctx.to_vec();
            v.sort_unstable();
            v
        },
    ];
    for (i, perm) in perms.iter().enumerate() {
        assert_eq!(
            context_counts(perm, base.len()),
            context_counts(&ctx, base.len()),
            "並べ替え {i} で counts が違う"
        );
        let mut got = base.clone();
        anti.apply(&mut got, perm);
        assert_eq!(bits_of(&got), want, "並べ替え {i} でビットが違う");
    }

    // 対照: no_repeat_ngram は並びに依存する。
    // [1,2,1,2] は (1,2) の続き 1 を禁止、反転 [2,1,2,1] は (2,1) の続き 2 を禁止。
    let ngram = AntiRepetition {
        no_repeat_ngram_size: Some(3),
        ..Default::default()
    };
    let mut fwd = base.clone();
    ngram.apply(&mut fwd, &[1u32, 2, 1, 2]);
    let mut rev = base.clone();
    ngram.apply(&mut rev, &[2u32, 1, 2, 1]);
    assert_eq!(fwd[1], f32::NEG_INFINITY, "順方向で 1 が禁止されない");
    assert_eq!(rev[2], f32::NEG_INFINITY, "反転で 2 が禁止されない");
    assert_ne!(
        bits_of(&fwd),
        bits_of(&rev),
        "ngram が並び順を無視している (n-gram は順序依存のはず)"
    );
}

/// penalty の有無で RNG 消費は変わらない (penalty は RNG 不使用)。
/// 同じ seed のサンプラに「penalty 適用済み logits を毎回与える」場合と
/// 「無適用の logits を与える」場合で、penalty を掛けた選択列が一致する。
#[test]
fn penalty_application_does_not_consume_rng() {
    let mut lcg = Lcg::new(0x0bad_c0de_0000_2642);
    let logits: Vec<f32> = (0..200).map(|_| lcg.next_f32()).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(1.2),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.1),
        no_repeat_ngram_size: Some(4),
    };
    let ctx: Vec<u32> = (0..40u32).map(|i| (i * 7) % 200).collect();

    let mut pre = logits.clone();
    anti.apply(&mut pre, &ctx);
    let mut s1 = Sampler::new(Some(1.0), None, None, Some(77));
    let mut s2 = Sampler::new(Some(1.0), None, None, Some(77));
    for step in 0..50 {
        let a = s1.sample(&pre);
        let mut l = logits.clone();
        anti.apply(&mut l, &ctx);
        let b = s2.sample(&l);
        assert_eq!(a, b, "step {step}: penalty 適用が RNG 消費を変えた");
    }
}
