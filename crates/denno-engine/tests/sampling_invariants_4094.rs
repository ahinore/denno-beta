//! サンプリング / logit processor の不変条件を CPU 上で決定的に固定する (task 4094)。
//!
//! 対象は `src/sampler.rs` の公開 API。`min_p` は denno のサンプラには存在せず、
//! 唯一の実装である `src/spec_ngram.rs::offer_draft` の draft 受理判定で境界を
//! 検証する。`logit_bias` は `GenParams` にフィールドが無く、engine 側に
//! processor が存在しない (server は未知フィールドとして受理して無視する。
//! `crates/denno-server/tests/openai_extra_fields_*.rs` で監査済み) ため、
//! engine で検証できるコード経路が無い。ここでは「存在しないこと」を前提に
//! 他の processor との合成だけを固定する。
//!
//! 固定する契約:
//! 1. greedy (temperature == 0.0) は生 logits の厳密な最大値の**最初の添字**を
//!    返し (同点は添字昇順 = `sampler.rs` に明記された規則)、RNG seed に依存しない。
//! 2. 同一の非ゼロ seed + 同一 logits + 同一設定は、penalty 連鎖を挟んでも
//!    同一のトークン列を再現する。
//! 3. `top_k == 1` は greedy とビット一致する。`top_k == 0` は実装どおり
//!    `max(1)` に正規化され 1 候補 (= greedy) になる。`top_k > vocab` /
//!    `usize::MAX` でも panic せず語彙内に収まる。
//! 4. `top_p` = 0.0 / 1e-9 / 0.5 / 1.0 (小語彙と 2048 超の部分集合経路の両方)、
//!    `min_p` = 0.0 / 0.99 / 1.0 が panic せず、返る添字は語彙内。
//! 5. repetition / frequency / presence penalty の無効値 (1.0 / 0.0) は
//!    -0.0 / ±inf / NaN を含む logits でもビット完全 no-op。penalty > 1.0 は
//!    正の有限 logit を厳密に下げ、負の有限 logit を厳密に下げる。語彙外の
//!    履歴 id (u32::MAX を含む) は panic せず logits を汚さない。
//! 6. 病的 logits (全 0 / 全 -1e30 / 全 -inf / 単一 +inf / NaN 混在 / 全 NaN /
//!    1 要素語彙) は panic せず、`token_id < vocab_size` を常に満たす。
//!
//! CPU のみ・乱数はテスト内 LCG と `StdRng` の固定 seed だけを使う。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_repetition_penalty, context_counts, AntiRepetition,
    FreqPresencePenalty, Sampler,
};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};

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

/// 生 logits の argmax (最大値の最初の添字。NaN は無視、同点は先頭)。
fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

fn bits_of(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "語彙外の添字 {t} (vocab {vocab})");
    }
}

/// 決定的な logits 生成器 (線形合同法)。
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// [-scale, scale) の一様値。同点を作るため 1/8 刻みに量子化する。
    fn next_f32(&mut self, scale: f32) -> f32 {
        let q = (self.next_u64() >> 33) % 64; // 0..64
        (q as f32 / 64.0 * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

// ---------------------------------------------------------------------------
// 1. greedy: 厳密な最大値・同点は最小添字・seed 非依存
// ---------------------------------------------------------------------------

#[test]
fn greedy_returns_exact_max_at_lowest_index_regardless_of_seed() {
    let mut lcg = Lcg::new(0x4094_0001);
    for n in [1usize, 2, 3, 8, 17, 64, 257] {
        for trial in 0..8 {
            let mut logits = lcg.vec(n, 4.0);
            // 最大値を 2 箇所に置き、後方の同値を無視して前方が勝つことを見る。
            let best = (trial * 7 + 1) % n;
            let max_v = 3.0f32 + trial as f32 * 0.25;
            logits[best] = max_v;
            if n > 1 {
                let later = (best + 1 + trial) % n;
                if later != best {
                    logits[later] = max_v;
                }
            }
            let want = argmax(&logits);
            assert_eq!(
                logits[want],
                logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            );

            for seed in [None, Some(0), Some(1), Some(42), Some(u64::MAX)] {
                for (top_k, top_p) in [
                    (None, None),
                    (Some(1usize), None),
                    (None, Some(0.0f32)),
                    (Some(4), Some(0.9)),
                ] {
                    let mut s = sampler(Some(0.0), top_k, top_p, seed);
                    for _ in 0..8 {
                        assert_eq!(
                            s.sample(&logits),
                            want,
                            "greedy が厳密最大の最小添字を返さない: n={n} seed={seed:?} \
                             top_k={top_k:?} top_p={top_p:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn greedy_tie_break_is_pinned_to_lowest_index_and_repeatable() {
    // 全要素同値 → 常に 0。末尾だけ最大 → その添字。
    for n in [1usize, 2, 5, 32, 129] {
        let flat = vec![2.5f32; n];
        for seed in [None, Some(3), Some(99)] {
            let mut s = sampler(Some(0.0), None, None, seed);
            assert!(draws(&mut s, &flat, 16).iter().all(|&t| t == 0));
        }
        if n > 1 {
            let mut tail = vec![0.0f32; n];
            tail[n - 1] = 1.0;
            let mut s = sampler(Some(0.0), None, None, Some(5));
            assert!(draws(&mut s, &tail, 16).iter().all(|&t| t == n - 1));
        }
    }
    // -0.0 と +0.0 は同値 (どちらも `> best_v` が偽) → 最初の 0 が勝つ。
    let signed = [-0.0f32, 0.0, -1.0, 0.0];
    let mut s = sampler(Some(0.0), None, None, Some(1));
    assert_eq!(s.sample(&signed), 0);
}

// ---------------------------------------------------------------------------
// 2. 同一 seed の再現性 (penalty 連鎖を含む)
// ---------------------------------------------------------------------------

#[test]
fn same_seed_reproduces_sequence_through_penalty_chain() {
    let logits: Vec<f32> = (0..97)
        .map(|i| ((i * 29) % 53) as f32 * 0.09 - 2.0)
        .collect();
    let context: Vec<u32> = (0..40u32).map(|i| (i * 11) % 97).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.1),
        no_repeat_ngram_size: Some(3),
    };
    let configs: [(f32, Option<usize>, Option<f32>); 5] = [
        (1.0, None, None),
        (0.8, Some(5), None),
        (0.9, None, Some(0.9)),
        (1.0, Some(17), Some(0.95)),
        (1e-7, None, None),
    ];
    for (temp, top_k, top_p) in configs {
        let run = |seed: u64| -> Vec<usize> {
            let mut s = sampler(Some(temp), top_k, top_p, Some(seed));
            let mut seq = Vec::new();
            for _ in 0..120 {
                let mut l = logits.clone();
                anti.apply(&mut l, &context);
                seq.push(s.sample(&l));
            }
            seq
        };
        let a = run(4242);
        let b = run(4242);
        assert_in_range(&a, logits.len());
        assert_eq!(
            a, b,
            "同一 seed + penalty 連鎖で列が一致しない: temp={temp} top_k={top_k:?} top_p={top_p:?}"
        );
    }
}

#[test]
fn greedy_sequence_with_penalty_chain_is_seed_independent() {
    let logits: Vec<f32> = (0..61).map(|i| (i % 7) as f32 * 0.5 - 1.0).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(0.0),
        presence_penalty: Some(0.25),
        no_repeat_ngram_size: None,
    };
    let run = |seed: Option<u64>| -> Vec<usize> {
        let mut s = sampler(Some(0.0), None, None, seed);
        let mut ctx: Vec<u32> = vec![1, 2, 3];
        let mut seq = Vec::new();
        for _ in 0..64 {
            let mut l = logits.clone();
            anti.apply(&mut l, &ctx);
            let t = s.sample(&l);
            ctx.push(t as u32);
            seq.push(t);
        }
        seq
    };
    let base = run(None);
    assert_in_range(&base, logits.len());
    for seed in [Some(0), Some(1), Some(7777), Some(u64::MAX)] {
        assert_eq!(run(seed), base, "greedy が seed で変わった: {seed:?}");
    }
}

// ---------------------------------------------------------------------------
// 3. top_k の境界
// ---------------------------------------------------------------------------

#[test]
fn top_k_one_matches_greedy_on_tied_and_untied_logits() {
    let mut lcg = Lcg::new(0x4094_0003);
    for n in [1usize, 2, 4, 9, 64] {
        for _ in 0..12 {
            let logits = lcg.vec(n, 3.0);
            let mut g = sampler(Some(0.0), None, None, Some(1));
            let mut k1 = sampler(Some(1.0), Some(1), None, Some(1));
            for _ in 0..32 {
                assert_eq!(
                    k1.sample(&logits),
                    g.sample(&logits),
                    "top_k=1 が greedy と一致しない: n={n}"
                );
            }
        }
    }
}

#[test]
fn top_k_zero_is_normalized_to_one_and_oversized_is_safe() {
    let vocab = 9usize;
    let logits = [0.3f32, 4.0, 1.5, -2.0, 3.9, 0.0, 1.0, -0.5, 2.0];
    let want = argmax(&logits);
    // 実装は m = k.max(1).min(n) なので top_k=0 は 1 候補 (= greedy)。
    let mut zero = sampler(Some(1.0), Some(0), None, Some(7));
    let seq = draws(&mut zero, &logits, 128);
    assert_in_range(&seq, vocab);
    assert!(
        seq.iter().all(|&t| t == want),
        "top_k=0 が 1 候補に正規化されていない"
    );
    for top_k in [vocab, vocab + 1, 10_000, usize::MAX] {
        let mut a = sampler(Some(1.0), Some(top_k), None, Some(7));
        let mut b = sampler(Some(1.0), Some(top_k), None, Some(7));
        let sa = draws(&mut a, &logits, 256);
        assert_in_range(&sa, vocab);
        assert_eq!(sa, draws(&mut b, &logits, 256), "top_k={top_k} が非決定");
    }
}

// ---------------------------------------------------------------------------
// 4. top_p / min_p の境界
// ---------------------------------------------------------------------------

#[test]
fn top_p_boundary_values_stay_in_range_on_small_and_large_vocab() {
    let small = [0.3f32, 4.0, 1.5, -2.0, 3.9, 0.0];
    let mut large = vec![-40.0f32; 3000];
    large[111] = 12.0;
    large[2999] = 11.0;
    for (label, logits) in [("small", &small[..]), ("large", &large[..])] {
        let vocab = logits.len();
        let want = argmax(logits);
        for top_p in [0.0f32, 1e-9, 0.5, 1.0] {
            let mut a = sampler(Some(1.0), None, Some(top_p), Some(31));
            let mut b = sampler(Some(1.0), None, Some(top_p), Some(31));
            let sa = draws(&mut a, logits, 200);
            assert_in_range(&sa, vocab);
            assert_eq!(
                sa,
                draws(&mut b, logits, 200),
                "{label}: top_p={top_p} が非決定"
            );
            if top_p < 0.5 {
                assert!(
                    sa.iter().all(|&t| t == want),
                    "{label}: top_p={top_p} が argmax に絞らない"
                );
            }
        }
    }
}

/// min_p は sampler ではなく `offer_draft` の受理判定にだけ存在する。
/// 境界 (0.0 / 0.99 / 1.0) で panic せず、返る draft は
/// 「フィルタ前の draft そのもの」か空のどちらかで、語彙内の id だけを含む。
#[test]
fn min_p_boundaries_on_offer_draft_are_safe_and_subset() {
    let mut idx = NgramIndex::new(3, 100, 8, 4);
    idx.feed(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]);
    let ctx = vec![1u32, 2, 3, 4, 1, 2, 3];
    let vocab = 8usize;
    let flat = vec![0.0f32; vocab];
    let mut peaked = vec![f32::NEG_INFINITY; vocab];
    peaked[1] = 0.0;
    let unfiltered = offer_draft(&idx, &ctx, 4, 4, &flat, 0.0);
    assert_eq!(unfiltered, vec![1, 2, 3], "fixture の draft が想定と違う");
    assert!(unfiltered.iter().all(|&t| (t as usize) < vocab));

    for logits in [&flat, &peaked] {
        for min_p in [0.0f32, 0.99, 1.0, f32::NAN] {
            let got = offer_draft(&idx, &ctx, 4, 4, logits, min_p);
            assert!(
                got.is_empty() || got == unfiltered,
                "min_p={min_p} がフィルタ以外の変換をした: {got:?}"
            );
            assert!(
                got.iter().all(|&t| (t as usize) < vocab),
                "min_p={min_p} が語彙外 id を返した: {got:?}"
            );
            // 決定論: 2 回呼んでも同一。
            assert_eq!(got, offer_draft(&idx, &ctx, 4, 4, logits, min_p));
        }
    }
    // 0.0 は無効 (フィルタしない)。
    assert_eq!(offer_draft(&idx, &ctx, 4, 4, &flat, 0.0), unfiltered);
    // 一様分布の draft[0] 確率 1/8 < 0.99 なので 0.99 / 1.0 は落とす。
    assert!(offer_draft(&idx, &ctx, 4, 4, &flat, 0.99).is_empty());
    assert!(offer_draft(&idx, &ctx, 4, 4, &flat, 1.0).is_empty());
    // 確率 1.0 の候補は min_p=1.0 でも通す (境界は p < min_p)。
    assert_eq!(offer_draft(&idx, &ctx, 4, 4, &peaked, 1.0), unfiltered);

    // draft[0] が語彙外のときはフィルタせず素通しする (実装の仕様。
    // 受理可否は呼び出し側の spec_verify が照合する)。panic しないことだけ固定。
    let short = vec![0.0f32]; // len 1 < draft[0] = 1
    assert_eq!(offer_draft(&idx, &ctx, 4, 4, &short, 1.0), unfiltered);
    assert_eq!(offer_draft(&idx, &ctx, 4, 4, &[], 1.0), unfiltered);
}

// ---------------------------------------------------------------------------
// 5. penalty: 無効値のビット不変・>1.0 の単調性・語彙外履歴
// ---------------------------------------------------------------------------

fn tricky_logits() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -2.0,
        f32::MIN_POSITIVE / 4.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        1e30,
        -1e30,
    ]
}

#[test]
fn neutral_penalty_values_leave_logits_bit_identical() {
    let base = tricky_logits();
    let ctx = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99, u32::MAX];

    let mut x = base.clone();
    apply_repetition_penalty(&mut x, &ctx, 1.0);
    assert_eq!(
        bits_of(&x),
        bits_of(&base),
        "repetition=1.0 がビットを変えた"
    );

    let counts = context_counts(&ctx, base.len());
    let mut y = base.clone();
    apply_freq_presence_penalty(
        &mut y,
        &counts,
        &FreqPresencePenalty {
            frequency: 0.0,
            presence: 0.0,
        },
    );
    assert_eq!(
        bits_of(&y),
        bits_of(&base),
        "frequency/presence=0 がビットを変えた"
    );

    let mut z = base.clone();
    AntiRepetition::default().apply(&mut z, &ctx);
    assert_eq!(
        bits_of(&z),
        bits_of(&base),
        "AntiRepetition 既定がビットを変えた"
    );
}

#[test]
fn repetition_penalty_above_one_strictly_moves_finite_logits() {
    // 正の有限 logit は l/p < l、負の有限 logit は l*p < l (より負)。
    for l in [1e-30f32, 0.5, 1.0, 7.0, 1e30] {
        for p in [1.1f32, 2.0, 1e6] {
            let mut v = [l];
            apply_repetition_penalty(&mut v, &[0], p);
            assert!(v[0].is_finite(), "l={l} p={p} で非有限になった");
            assert!(v[0] < l, "正 logit が下がらない: l={l} p={p} -> {}", v[0]);
            assert_eq!(v[0].to_bits(), (l / p).to_bits(), "正 logit の式が違う");
        }
    }
    for l in [-1e-30f32, -0.5, -1.0, -7.0, -1e30] {
        for p in [1.1f32, 2.0, 1e6] {
            let mut v = [l];
            apply_repetition_penalty(&mut v, &[0], p);
            assert!(v[0].is_finite(), "l={l} p={p} で非有限になった");
            assert!(
                v[0] < l,
                "負 logit がより負にならない: l={l} p={p} -> {}",
                v[0]
            );
            assert_eq!(v[0].to_bits(), (l * p).to_bits(), "負 logit の式が違う");
        }
    }
    // 0.0 / -0.0 は符号を保ったまま 0。
    let mut z = [0.0f32, -0.0];
    apply_repetition_penalty(&mut z, &[0, 1], 2.0);
    assert_eq!(z[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(z[1].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn frequency_and_presence_penalties_subtract_exact_amount() {
    let base = [0.3f32, -1.7, 5.0, 0.0];
    let ctx = [0u32, 0, 0, 1, 3]; // t0: 3 回, t1: 1 回, t3: 1 回
    let counts = context_counts(&ctx, base.len());
    assert_eq!(counts, vec![3, 1, 0, 1]);
    let fp = FreqPresencePenalty {
        frequency: 0.25,
        presence: 0.5,
    };
    let mut got = base;
    apply_freq_presence_penalty(&mut got, &counts, &fp);
    for i in 0..base.len() {
        let expect = if counts[i] == 0 {
            base[i]
        } else {
            base[i] - (0.25f32 * counts[i] as f32 + 0.5f32)
        };
        assert_eq!(
            got[i].to_bits(),
            expect.to_bits(),
            "t{i}: 減算量が式と違う (count={})",
            counts[i]
        );
    }
    // 出現トークンの logit は厳密に下がる (有限入力)。
    for i in [0usize, 1, 3] {
        assert!(got[i] < base[i], "t{i} が下がっていない");
    }
    assert_eq!(got[2], base[2], "未出トークンは不変");
}

#[test]
fn out_of_range_history_ids_never_panic_or_touch_logits() {
    let base = [1.0f32, 2.0, 3.0];
    let ctx = [3u32, 99, u32::MAX, 4_000_000_000];
    let mut x = base;
    apply_repetition_penalty(&mut x, &ctx, 2.0);
    assert_eq!(x, base, "語彙外 id で repetition が logits を触った");
    let counts = context_counts(&ctx, base.len());
    assert_eq!(counts, vec![0, 0, 0]);
    apply_freq_presence_penalty(
        &mut x,
        &counts,
        &FreqPresencePenalty {
            frequency: 1e30,
            presence: 1e30,
        },
    );
    assert_eq!(x, base, "語彙外 id で freq/presence が logits を触った");
    AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(1.0),
        presence_penalty: Some(1.0),
        no_repeat_ngram_size: Some(2),
    }
    .apply(&mut x, &ctx);
    assert_eq!(x, base, "語彙外 id で AntiRepetition が logits を触った");
}

#[test]
fn extreme_penalty_coefficients_do_not_break_sampling() {
    let logits: Vec<f32> = (0..33)
        .map(|i| match i % 5 {
            0 => 0.0,
            1 => 1e30,
            2 => -1e30,
            3 => f32::INFINITY,
            _ => (i as f32) * 0.1 - 1.0,
        })
        .collect();
    let ctx: Vec<u32> = (0..33u32).chain([u32::MAX]).collect();
    for repetition in [1e-30f32, 1.0, 1e30] {
        for (frequency, presence) in [(1e30f32, 0.0f32), (-1e30, 1e30), (0.0, -1e30)] {
            let anti = AntiRepetition {
                repetition_penalty: Some(repetition),
                frequency_penalty: Some(frequency),
                presence_penalty: Some(presence),
                no_repeat_ngram_size: Some(3),
            };
            let mut l = logits.clone();
            anti.apply(&mut l, &ctx);
            for (temp, top_k, top_p) in [
                (0.0f32, None, None),
                (1.0, None, None),
                (1.0, Some(0), None),
                (1.0, Some(1), None),
                (1.0, None, Some(0.0)),
                (1.0, None, Some(0.5)),
                (1.0, None, Some(1.0)),
                (1.0, Some(usize::MAX), Some(0.9)),
            ] {
                let mut a = sampler(Some(temp), top_k, top_p, Some(17));
                let mut b = sampler(Some(temp), top_k, top_p, Some(17));
                let sa = draws(&mut a, &l, 32);
                assert_in_range(&sa, logits.len());
                assert_eq!(
                    sa,
                    draws(&mut b, &l, 32),
                    "極端係数が非決定: rep={repetition} f={frequency} p={presence}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 病的 logits
// ---------------------------------------------------------------------------

fn pathological_cases(vocab: usize) -> Vec<(&'static str, Vec<f32>)> {
    let mut one_inf = vec![0.0f32; vocab];
    one_inf[vocab - 1] = f32::INFINITY;
    let mut nan_mixed = vec![0.5f32; vocab];
    nan_mixed[0] = f32::NAN;
    nan_mixed[vocab / 2] = 1.5;
    if vocab > 2 {
        nan_mixed[vocab - 1] = f32::NEG_INFINITY;
    }
    vec![
        ("all_zero", vec![0.0f32; vocab]),
        ("all_-1e30", vec![-1e30f32; vocab]),
        ("all_-inf", vec![f32::NEG_INFINITY; vocab]),
        ("one_+inf", one_inf),
        ("nan_mixed_finite", nan_mixed),
        ("all_nan", vec![f32::NAN; vocab]),
    ]
}

#[test]
fn pathological_logits_never_panic_and_never_exceed_vocab() {
    let vocab = 40usize;
    let temps = [0.0f32, 1e-7, 1.0, 100.0, f32::INFINITY];
    let top_ks: [Option<usize>; 5] = [None, Some(0), Some(1), Some(vocab), Some(usize::MAX)];
    let top_ps: [Option<f32>; 5] = [None, Some(0.0), Some(1e-9), Some(0.5), Some(1.0)];
    for (name, logits) in pathological_cases(vocab) {
        for &temp in &temps {
            for &top_k in &top_ks {
                for &top_p in &top_ps {
                    let mut a = sampler(Some(temp), top_k, top_p, Some(7));
                    let mut b = sampler(Some(temp), top_k, top_p, Some(7));
                    let sa = draws(&mut a, &logits, 24);
                    assert_in_range(&sa, vocab);
                    assert_eq!(
                        sa,
                        draws(&mut b, &logits, 24),
                        "病的 logits が非決定: case={name} temp={temp} top_k={top_k:?} top_p={top_p:?}"
                    );
                }
            }
        }
        // greedy は全経路で同一 (seed 非依存)。
        let mut g = sampler(Some(0.0), None, None, Some(123));
        let seq = draws(&mut g, &logits, 16);
        assert_in_range(&seq, vocab);
        assert!(seq.iter().all(|&t| t == seq[0]));
    }
}

#[test]
fn pathological_greedy_matches_documented_argmax_rule() {
    // 全 0 / 全 -1e30 / 全 -inf / 全 NaN は 0、単一 +inf はその添字。
    let vocab = 12usize;
    for (name, logits) in pathological_cases(vocab) {
        let want = argmax(&logits);
        let mut g = sampler(Some(0.0), None, None, Some(9));
        assert_eq!(g.sample(&logits), want, "case={name}");
    }
}

#[test]
fn single_token_vocab_always_returns_zero() {
    for logits in [
        vec![0.0f32],
        vec![-1e30f32],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY],
        vec![f32::NAN],
    ] {
        for (temp, top_k, top_p) in [
            (0.0f32, None, None),
            (1.0, None, None),
            (1.0, Some(0), None),
            (1.0, Some(1), None),
            (1.0, Some(usize::MAX), None),
            (1.0, None, Some(0.0)),
            (1.0, None, Some(0.5)),
            (1.0, None, Some(1.0)),
            (1e-7, Some(1), Some(0.9)),
        ] {
            let mut s = sampler(Some(temp), top_k, top_p, Some(3));
            for _ in 0..16 {
                assert_eq!(
                    s.sample(&logits), 0,
                    "1 要素語彙が 0 以外を返した: logits={logits:?} temp={temp} top_k={top_k:?} top_p={top_p:?}"
                );
            }
        }
    }
}
