//! task 4774: adversarial CPU boundary audit of the sampler and the related
//! logits processors (`repetition` / `frequency` / `presence` / `no_repeat_ngram`
//! / `logit_bias`) plus the `min_p` draft gate in `spec_ngram::offer_draft`.
//!
//! Deterministic, CPU-only, no model files. All seeds are fixed and every
//! "random" logits vector is built from a local LCG.
//!
//! Scope notes:
//! - `min_p` is not a `Sampler` parameter in this tree; the only `min_p` code
//!   path is `spec_ngram::offer_draft` (draft acceptance), audited here.
//! - `typical_p` / `mirostat` / `dry` have no engine code path.
//! - Contract under test: malformed parameters or degenerate logits never panic,
//!   never return an out-of-range token id, and never select a NaN entry when a
//!   finite maximum exists.

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_logit_bias, apply_no_repeat_ngram, apply_repetition_penalty,
    argmax_first, context_counts, AntiRepetition, FreqPresencePenalty, Sampler, MAX_BIAS_LOGIT,
};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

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
        assert!(t < vocab, "out-of-vocabulary index {t} (vocab {vocab})");
    }
}

/// Plain comparison-chain argmax: first maximum, NaN ignored (NaN > x is false).
fn naive_argmax(logits: &[f32]) -> usize {
    if logits.is_empty() {
        return 0;
    }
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

/// Deterministic pseudo-random finite logits (LCG, no external deps).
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

    fn next_f32(&mut self) -> f32 {
        // [-8, 8), finite by construction.
        ((self.next_u64() >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 8.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

/// Every `(temperature, top_k, top_p)` combination used by the adversarial
/// sweeps. Kept small so the file stays fast; the individual tests add more.
fn mode_sweep() -> Vec<(Option<f32>, Option<usize>, Option<f32>)> {
    vec![
        (Some(0.0), None, None),             // greedy
        (Some(-1.0), None, None),            // greedy (negative)
        (Some(f32::NAN), None, None),        // greedy (NaN temperature)
        (Some(1.0), None, None),             // plain
        (Some(0.7), Some(3), None),          // top-k
        (Some(0.9), None, Some(0.9)),        // top-p
        (Some(0.8), Some(4), Some(0.95)),    // top-k + top-p
        (Some(1.0), Some(usize::MAX), None), // top-k clamped to vocab
        (Some(1.0), None, Some(f32::NAN)),   // top-p NaN
    ]
}

// ---------------------------------------------------------------------------
// 1. Empty / single-element logits
// ---------------------------------------------------------------------------

#[test]
fn empty_and_single_element_logits_never_panic() {
    for (t, k, p) in mode_sweep() {
        let mut s = sampler(t, k, p, Some(1));
        for _ in 0..4 {
            assert_eq!(s.sample(&[]), 0, "empty logits must return 0");
        }
    }
    // Single element: every value, every mode, always index 0.
    for x in [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ] {
        for (t, k, p) in mode_sweep() {
            let mut s = sampler(t, k, p, Some(7));
            for _ in 0..4 {
                assert_eq!(s.sample(&[x]), 0, "single logit {x} must return 0");
            }
        }
    }
    // Helpers on empty logits: no panic, no change.
    let mut empty: Vec<f32> = Vec::new();
    apply_repetition_penalty(&mut empty, &[0, u32::MAX], 2.0);
    apply_freq_presence_penalty(
        &mut empty,
        &[],
        &FreqPresencePenalty {
            frequency: 1.0,
            presence: 1.0,
        },
    );
    apply_no_repeat_ngram(&mut empty, &[0, 1, 2], 2);
    assert_eq!(
        apply_logit_bias(&mut empty, &[(0, 1.0), (usize::MAX, 1.0)]),
        0
    );
    assert!(empty.is_empty());
    assert_eq!(argmax_first(&[]), 0);
    assert!(context_counts(&[0, u32::MAX], 0).is_empty());
}

// ---------------------------------------------------------------------------
// 2. Degenerate non-finite logits
// ---------------------------------------------------------------------------

#[test]
fn all_nonfinite_logits_are_in_range_and_seeded_deterministic() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_neg_inf", vec![f32::NEG_INFINITY; 8]),
        ("all_pos_inf", vec![f32::INFINITY; 8]),
        ("all_nan", vec![f32::NAN; 8]),
        (
            "mixed",
            vec![
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                5.0,
                f32::NAN,
                -3.0,
                f32::INFINITY,
                0.0,
            ],
        ),
    ];
    for (name, logits) in &cases {
        for (t, k, p) in mode_sweep() {
            let mut a = sampler(t, k, p, Some(13));
            let mut b = sampler(t, k, p, Some(13));
            let sa = draws(&mut a, logits, 32);
            let sb = draws(&mut b, logits, 32);
            assert_eq!(sa, sb, "non-deterministic: {name} t={t:?} k={k:?} p={p:?}");
            assert_in_range(&sa, logits.len());
        }
    }
    // All +inf collapses to the first index in every mode (ties -> lowest id).
    let all_inf = vec![f32::INFINITY; 6];
    for (t, k, p) in mode_sweep() {
        let mut s = sampler(t, k, p, Some(3));
        let seq = draws(&mut s, &all_inf, 8);
        assert!(
            seq.iter().all(|&i| i == 0),
            "all +inf must select index 0: t={t:?} k={k:?} p={p:?} got {seq:?}"
        );
    }
}

#[test]
fn nan_token_is_never_selected_when_a_finite_max_exists() {
    // Strongly peaked finite max (index 5) with NaN / +-inf noise around it.
    let logits = vec![
        f32::NAN,          // 0
        f32::NEG_INFINITY, // 1
        f32::INFINITY,     // 2
        2.0,               // 3
        f32::NAN,          // 4
        200.0,             // 5 dominant finite token
        f32::NEG_INFINITY, // 6
        f32::NAN,          // 7
    ];
    let nan_positions: Vec<usize> = logits
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_nan())
        .map(|(i, _)| i)
        .collect();
    // +inf exists here, so the dominant token is index 2 for every mode.
    for (t, k, p) in mode_sweep() {
        let mut s = sampler(t, k, p, Some(21));
        let seq = draws(&mut s, &logits, 64);
        assert_in_range(&seq, logits.len());
        assert!(
            !seq.iter().any(|i| nan_positions.contains(i)),
            "NaN token selected: t={t:?} k={k:?} p={p:?} seq={seq:?}"
        );
        assert!(
            seq.iter().all(|&i| i == 2),
            "+inf must dominate: t={t:?} k={k:?} p={p:?} seq={seq:?}"
        );
    }
    // Without +inf: NaN must still never win against the finite max.
    let mut finite_peak = vec![f32::NAN, f32::NEG_INFINITY, 0.0, f32::NAN];
    finite_peak[2] = 60.0;
    for (t, k, p) in mode_sweep() {
        if matches!(t, Some(v) if v.is_nan()) || matches!(t, Some(v) if v <= 0.0) {
            continue; // greedy path covered below
        }
        let mut s = sampler(t, k, p, Some(22));
        let seq = draws(&mut s, &finite_peak, 64);
        assert!(
            seq.iter().all(|&i| i == 2),
            "finite max lost to NaN: t={t:?} k={k:?} p={p:?} seq={seq:?}"
        );
    }
    // Greedy on the same vector picks the finite max.
    let mut g = sampler(Some(0.0), None, None, Some(1));
    assert_eq!(g.sample(&finite_peak), 2);
    assert_eq!(argmax_first(&finite_peak), 2);
}

// ---------------------------------------------------------------------------
// 3. Extreme temperature
// ---------------------------------------------------------------------------

#[test]
fn temperature_extremes_stay_bounded_and_deterministic() {
    let logits = [0.5f32, 4.0, -2.0, 1.0, -1e30, 1e30];
    let want = naive_argmax(&logits);
    // Greedy-family temperatures (<= 0 and NaN) must equal the plain argmax.
    for t in [0.0f32, -1.0, f32::NAN, -0.0, f32::NEG_INFINITY] {
        for k in [None, Some(1usize), Some(usize::MAX)] {
            for p in [None, Some(0.5f32)] {
                let mut s = sampler(Some(t), k, p, Some(5));
                for _ in 0..8 {
                    assert_eq!(
                        s.sample(&logits),
                        want,
                        "temperature {t} is not greedy: k={k:?} p={p:?}"
                    );
                }
            }
        }
    }
    // Positive extremes: no panic, in range, seeded deterministic.
    for t in [f32::MIN_POSITIVE, 1e-38f32, f32::MAX, f32::INFINITY] {
        for (k, p) in [
            (None, None),
            (Some(1usize), None),
            (Some(usize::MAX), None),
            (None, Some(0.0f32)),
            (None, Some(1.0f32)),
            (Some(3), Some(0.9f32)),
        ] {
            let mut a = sampler(Some(t), k, p, Some(31));
            let mut b = sampler(Some(t), k, p, Some(31));
            let sa = draws(&mut a, &logits, 32);
            let sb = draws(&mut b, &logits, 32);
            assert_eq!(sa, sb, "temperature {t} not deterministic");
            assert_in_range(&sa, logits.len());
        }
    }
    // Tiny positive temperature concentrates on the raw argmax (1e30 at index 5)
    // even when the scaled values saturate to +inf.
    for k in [None, Some(1usize), Some(6), Some(usize::MAX)] {
        let mut s = sampler(Some(f32::MIN_POSITIVE), k, None, Some(2));
        for _ in 0..16 {
            assert_eq!(
                s.sample(&logits),
                want,
                "tiny temperature lost argmax k={k:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Extreme top_k / top_p
// ---------------------------------------------------------------------------

#[test]
fn top_k_extremes_stay_bounded_and_preserve_argmax() {
    let mut lcg = Lcg::new(0x4774_0001);
    let logits = lcg.vec(257);
    let want = naive_argmax(&logits);
    // k = 0 normalizes to 1; k = 1 is top-1. Both must be the argmax.
    for k in [0usize, 1] {
        for t in [1.0f32, 0.5, 3.0] {
            let mut s = sampler(Some(t), Some(k), None, Some(41));
            for _ in 0..16 {
                assert_eq!(s.sample(&logits), want, "top_k={k} t={t} lost argmax");
            }
        }
    }
    // k = vocab and usize::MAX clamp to the whole vocabulary.
    for k in [logits.len(), usize::MAX] {
        let mut a = sampler(Some(1.0), Some(k), None, Some(41));
        let mut b = sampler(Some(1.0), Some(k), None, Some(41));
        let sa = draws(&mut a, &logits, 64);
        let sb = draws(&mut b, &logits, 64);
        assert_eq!(sa, sb, "top_k={k} not deterministic");
        assert_in_range(&sa, logits.len());
    }
    // Adversarial logits with top_k = vocab / usize::MAX must not panic.
    let nasty = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        0.0,
        f32::NAN,
        -1.0,
        f32::MAX,
        f32::MIN,
    ];
    for k in [0usize, 1, nasty.len(), usize::MAX] {
        let mut s = sampler(Some(1.0), Some(k), None, Some(3));
        let seq = draws(&mut s, &nasty, 32);
        assert_in_range(&seq, nasty.len());
        assert!(!seq.iter().any(|&i| nasty[i].is_nan()));
    }
}

#[test]
fn top_p_extremes_stay_bounded_and_preserve_argmax() {
    let mut lcg = Lcg::new(0x4774_0002);
    let logits = lcg.vec(64);
    let want = naive_argmax(&logits);
    // p <= 0 keeps only the top token (argmax).
    for p in [0.0f32, -0.5, f32::NEG_INFINITY] {
        for t in [1.0f32, 0.5] {
            let mut s = sampler(Some(t), None, Some(p), Some(51));
            for _ in 0..16 {
                assert_eq!(s.sample(&logits), want, "top_p={p} t={t} lost argmax");
            }
        }
    }
    // p = 1.0 / 2.0 / NaN / +inf: no panic, in range, deterministic.
    for p in [1.0f32, 2.0, f32::NAN, f32::INFINITY] {
        let mut a = sampler(Some(1.0), None, Some(p), Some(51));
        let mut b = sampler(Some(1.0), None, Some(p), Some(51));
        let sa = draws(&mut a, &logits, 64);
        let sb = draws(&mut b, &logits, 64);
        assert_eq!(sa, sb, "top_p={p} not deterministic");
        assert_in_range(&sa, logits.len());
        // The argmax must stay in the support.
        assert!(sa.contains(&want), "top_p={p} dropped the argmax");
    }
    // Large vocabulary (> TOP_P_SUBSET) exercises the subset path + fallback.
    let big = Lcg::new(0x4774_0003).vec(5000);
    let big_want = naive_argmax(&big);
    for p in [0.0f32, 0.5, 1.0, -0.5, f32::NAN] {
        let mut a = sampler(Some(1.0), None, Some(p), Some(52));
        let mut b = sampler(Some(1.0), None, Some(p), Some(52));
        let sa = draws(&mut a, &big, 32);
        let sb = draws(&mut b, &big, 32);
        assert_eq!(sa, sb, "top_p={p} big vocab not deterministic");
        assert_in_range(&sa, big.len());
        if p <= 0.0 {
            assert!(
                sa.iter().all(|&i| i == big_want),
                "top_p={p} big lost argmax"
            );
        }
    }
    // Adversarial big vocabulary with NaN / inf entries.
    let mut nasty = Lcg::new(0x4774_0004).vec(3000);
    nasty[0] = f32::NAN;
    nasty[1500] = f32::INFINITY;
    nasty[2999] = f32::NEG_INFINITY;
    for p in [0.0f32, 0.9, 1.0, f32::NAN] {
        let mut s = sampler(Some(1.0), None, Some(p), Some(53));
        let seq = draws(&mut s, &nasty, 16);
        assert_in_range(&seq, nasty.len());
        assert!(!seq.iter().any(|&i| nasty[i].is_nan()));
    }
}

// ---------------------------------------------------------------------------
// 5. min_p via spec_ngram::offer_draft (the only min_p code path)
// ---------------------------------------------------------------------------

fn draft_index() -> NgramIndex {
    let mut idx = NgramIndex::new(3, 128, 8, 4);
    idx.feed(&[1, 2, 3, 4, 1, 2, 3, 4]);
    idx
}

#[test]
fn min_p_boundaries_through_offer_draft() {
    let idx = draft_index();
    // Logits index 4 is the drafted token; give it a mid probability.
    let logits = [0.0f32, 0.0, 0.0, 0.0, 1.0];
    let draft = offer_draft(&idx, &[1, 2], 3, 2, &logits, 0.0);
    assert_eq!(draft, vec![4], "baseline draft must be [4]");

    // min_p <= 0 disables the gate.
    for min_p in [0.0f32, -1.0, f32::NEG_INFINITY] {
        assert_eq!(
            offer_draft(&idx, &[1, 2], 3, 2, &logits, min_p),
            vec![4],
            "min_p={min_p} must not filter"
        );
    }
    // min_p = 1.0 filters a probability < 1.0; min_p = +inf always filters.
    for min_p in [1.0f32, f32::INFINITY] {
        assert!(
            offer_draft(&idx, &[1, 2], 3, 2, &logits, min_p).is_empty(),
            "min_p={min_p} must filter"
        );
    }
    // NaN min_p is a no-op (comparison is false) and must not panic.
    assert_eq!(
        offer_draft(&idx, &[1, 2], 3, 2, &logits, f32::NAN),
        vec![4],
        "NaN min_p must be a no-op"
    );
    // Degenerate logits: no panic, result is a subset of the draft.
    for bad in [
        vec![],
        vec![f32::NAN; 8],
        vec![f32::NEG_INFINITY; 8],
        vec![f32::INFINITY; 8],
    ] {
        for min_p in [0.0f32, 1e-30, 1.0, f32::NAN, f32::INFINITY] {
            let got = offer_draft(&idx, &[1, 2], 3, 2, &bad, min_p);
            assert!(
                got.is_empty() || got == vec![4],
                "bad logits produced {got:?} (min_p={min_p})"
            );
        }
    }
    // Draft token id out of range: gate is skipped without indexing.
    let short = [0.0f32, 0.0, 0.0, 0.0];
    assert_eq!(offer_draft(&idx, &[1, 2], 3, 2, &short, 1.0), vec![4]);
    // Empty draft (no n-gram hit) returns empty regardless of min_p.
    assert!(offer_draft(&idx, &[99], 98, 2, &logits, 1.0).is_empty());
}

// ---------------------------------------------------------------------------
// 6. Penalty edge cases
// ---------------------------------------------------------------------------

#[test]
fn repetition_penalty_extreme_coefficients_and_oob_history() {
    let base: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e30,
        -1e30,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    // Non-positive / non-finite coefficients are exact no-ops.
    for penalty in [
        0.0f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let mut x = base.clone();
        apply_repetition_penalty(&mut x, &[0, 2, 4, 8, 9, 10], penalty);
        assert_eq!(
            bits_of(&x),
            bits_of(&base),
            "penalty={penalty} must be a bit no-op"
        );
    }
    // penalty == 1.0 is an exact no-op even with duplicate / OOB history.
    let mut x = base.clone();
    apply_repetition_penalty(&mut x, &[0, 0, 2, 2, 99, u32::MAX], 1.0);
    assert_eq!(bits_of(&x), bits_of(&base));

    // Out-of-range history ids (vocab, u32::MAX) must be ignored.
    let mut a = base.clone();
    apply_repetition_penalty(&mut a, &[base.len() as u32, u32::MAX], 2.0);
    assert_eq!(bits_of(&a), bits_of(&base));

    // Extreme positive finite coefficient: no NaN introduced on finite inputs,
    // +-inf inputs stay +-inf (never NaN).
    for penalty in [f32::MIN_POSITIVE, 1e-30f32, f32::MAX, 1e30f32] {
        let mut y = base.clone();
        apply_repetition_penalty(&mut y, &(0..base.len() as u32).collect::<Vec<_>>(), penalty);
        assert!(
            y.iter()
                .zip(base.iter())
                .all(|(a, b)| b.is_nan() || !a.is_nan()),
            "penalty={penalty} introduced NaN: {y:?}"
        );
        assert_eq!(y[8], f32::INFINITY);
        assert_eq!(y[9], f32::NEG_INFINITY);
    }

    // Duplicate ids are applied once (set semantics).
    let mut once = vec![4.0f32, 1.0, -2.0];
    apply_repetition_penalty(&mut once, &[0], 2.0);
    let mut dup = vec![4.0f32, 1.0, -2.0];
    apply_repetition_penalty(&mut dup, &[0, 0, 0, 0], 2.0);
    assert_eq!(bits_of(&once), bits_of(&dup));
}

#[test]
fn freq_presence_extremes_and_duplicate_history() {
    let base: Vec<f32> = vec![
        1.0,
        -1.0,
        0.0,
        1e30,
        -1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    // Both zero (including -0.0) is a bit-identical no-op.
    for p in [
        FreqPresencePenalty {
            frequency: 0.0,
            presence: 0.0,
        },
        FreqPresencePenalty {
            frequency: -0.0,
            presence: -0.0,
        },
    ] {
        let counts = context_counts(&[0, 0, 1, 2, 2, 2], base.len());
        let mut x = base.clone();
        apply_freq_presence_penalty(&mut x, &counts, &p);
        assert_eq!(bits_of(&x), bits_of(&base));
    }

    // Non-finite coefficients degrade to 0; if both degrade the call is a no-op.
    for p in [
        FreqPresencePenalty {
            frequency: f32::NAN,
            presence: f32::NAN,
        },
        FreqPresencePenalty {
            frequency: f32::INFINITY,
            presence: f32::NEG_INFINITY,
        },
    ] {
        let counts = context_counts(&[0, 0, 1], base.len());
        let mut x = base.clone();
        apply_freq_presence_penalty(&mut x, &counts, &p);
        assert_eq!(bits_of(&x), bits_of(&base), "non-finite pair not a no-op");
    }

    // Duplicate history entries are counted for frequency, once for presence.
    let ctx = [0u32, 0, 0, 1];
    let counts = context_counts(&ctx, base.len());
    assert_eq!(counts[0], 3);
    assert_eq!(counts[1], 1);
    let mut x = base.clone();
    apply_freq_presence_penalty(
        &mut x,
        &counts,
        &FreqPresencePenalty {
            frequency: 0.5,
            presence: 0.25,
        },
    );
    assert_eq!(x[0], 1.0 - (0.5 * 3.0 + 0.25));
    assert_eq!(x[1], -1.0 - (0.5 + 0.25));

    // Out-of-vocabulary ids are ignored, counts length is clamped to logits.
    let oob_counts = context_counts(&[base.len() as u32, u32::MAX], base.len());
    assert!(oob_counts.iter().all(|&c| c == 0));
    let mut y = base.clone();
    apply_freq_presence_penalty(
        &mut y,
        &[u32::MAX; 2], // shorter than logits
        &FreqPresencePenalty {
            frequency: 1.0,
            presence: 0.0,
        },
    );
    assert!(y[2..]
        .iter()
        .all(|&v| v == base[2] || v.is_nan() == base[2].is_nan()));

    // Extreme finite coefficients must not create NaN. +inf input stays +inf
    // even when the subtraction itself would be inf - inf (task 4639).
    for p in [
        FreqPresencePenalty {
            frequency: f32::MAX,
            presence: 0.0,
        },
        FreqPresencePenalty {
            frequency: -f32::MAX,
            presence: f32::MAX,
        },
        FreqPresencePenalty {
            frequency: -1.0,
            presence: 1e30,
        },
    ] {
        let counts = vec![2u32; base.len()];
        let mut z = base.clone();
        apply_freq_presence_penalty(&mut z, &counts, &p);
        assert!(
            !z.iter().any(|v| v.is_nan()),
            "freq/presence {p:?} introduced NaN: {z:?}"
        );
        assert_eq!(z[5], f32::INFINITY, "+inf input must stay +inf");
        assert_eq!(z[6], f32::NEG_INFINITY, "-inf input must stay -inf");
    }
}

#[test]
fn no_repeat_ngram_extreme_n_and_oob_context() {
    let base = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    // n <= 1 and n > context length are exact no-ops.
    for n in [0usize, 1, base.len() + 1, usize::MAX] {
        let mut x = base.clone();
        apply_no_repeat_ngram(&mut x, &[0, 1, 2, 3], n);
        assert_eq!(bits_of(&x), bits_of(&base), "n={n} must be a no-op");
    }
    // Context ids outside the vocab are ignored (no OOB write).
    let mut x = base.clone();
    apply_no_repeat_ngram(&mut x, &[0, 1, 0, 99, u32::MAX], 2);
    assert_eq!(bits_of(&x), bits_of(&base));
    // A real 2-gram ban only writes -inf to the follow token.
    let mut y = base.clone();
    apply_no_repeat_ngram(&mut y, &[0, 1, 0, 1], 2);
    // Prefix (last n-1 = 1 token) is [1]; it matches at position 1, whose
    // follow token is context[2] = 0, so index 0 becomes -inf.
    assert_eq!(y[0], f32::NEG_INFINITY);
    assert_eq!(y[1], base[1]);
    assert_eq!(y[2], base[2]);
}

// ---------------------------------------------------------------------------
// 7. logit_bias boundaries
// ---------------------------------------------------------------------------

#[test]
fn logit_bias_oob_and_nonfinite_values() {
    let base = vec![1.0f32, -1.0, 0.0, 5.0];
    // Out-of-bounds ids are ignored and not counted as applied.
    let mut x = base.clone();
    let applied = apply_logit_bias(
        &mut x,
        &[
            (base.len(), 100.0),
            (usize::MAX, 100.0),
            (u32::MAX as usize, 100.0),
        ],
    );
    assert_eq!(applied, 0);
    assert_eq!(bits_of(&x), bits_of(&base));

    // NaN / +-inf bias values are ignored.
    let mut y = base.clone();
    let applied = apply_logit_bias(
        &mut y,
        &[(0, f32::NAN), (1, f32::INFINITY), (2, f32::NEG_INFINITY)],
    );
    assert_eq!(applied, 0);
    assert_eq!(bits_of(&y), bits_of(&base));

    // Valid finite bias is applied; duplicates accumulate.
    let mut z = base.clone();
    let applied = apply_logit_bias(&mut z, &[(0, 1.0), (0, 1.0), (3, -2.0)]);
    assert_eq!(applied, 3);
    assert_eq!(z[0], 3.0);
    assert_eq!(z[3], 3.0);

    // Huge finite values clamp to MAX_BIAS_LOGIT and stay finite.
    let mut w = vec![f32::MAX, f32::MIN, 0.0];
    apply_logit_bias(&mut w, &[(0, f32::MAX), (1, f32::MIN), (2, f32::MAX)]);
    assert!(w.iter().all(|v| v.is_finite()));
    assert_eq!(w[0], MAX_BIAS_LOGIT);
    assert_eq!(w[1], -MAX_BIAS_LOGIT);
    assert_eq!(w[2], MAX_BIAS_LOGIT);

    // A NaN input logit + finite bias resolves to 0.0 (no NaN left behind).
    let mut n = vec![f32::NAN, f32::NAN];
    apply_logit_bias(&mut n, &[(0, 1.0), (1, 0.0)]);
    assert_eq!(n[0], 0.0);
    assert_eq!(n[1], 0.0);

    // +inf input logit is clamped back to a finite bound.
    let mut i = vec![f32::INFINITY, f32::NEG_INFINITY];
    apply_logit_bias(&mut i, &[(0, 1.0), (1, -1.0)]);
    assert_eq!(i[0], MAX_BIAS_LOGIT);
    assert_eq!(i[1], -MAX_BIAS_LOGIT);
}

#[test]
fn logit_bias_empty_is_bit_identical_noop() {
    let base: Vec<f32> = vec![0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5];
    let mut x = base.clone();
    assert_eq!(apply_logit_bias(&mut x, &[]), 0);
    assert_eq!(bits_of(&x), bits_of(&base));
}

// ---------------------------------------------------------------------------
// 8. AntiRepetition chain under extreme values
// ---------------------------------------------------------------------------

#[test]
fn anti_repetition_chain_with_extreme_values_is_nan_free_for_finite_inputs() {
    let finite: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 1e30, -1e30, 3.5, -2.5];
    let ctx: Vec<u32> = vec![0, 1, 1, 2, 7, 7, 7, 99, u32::MAX];
    let values = [
        None,
        Some(0.0f32),
        Some(-1.0),
        Some(f32::NAN),
        Some(f32::INFINITY),
        Some(f32::NEG_INFINITY),
        Some(1.0),
        Some(f32::MIN_POSITIVE),
        Some(f32::MAX),
        Some(-f32::MAX),
    ];
    let ngrams = [None, Some(0usize), Some(1), Some(2), Some(usize::MAX)];
    for &rep in &values {
        for &freq in &values {
            for &pres in &values {
                for &n in &ngrams {
                    let anti = AntiRepetition {
                        repetition_penalty: rep,
                        frequency_penalty: freq,
                        presence_penalty: pres,
                        no_repeat_ngram_size: n,
                    };
                    let mut logits = finite.clone();
                    anti.apply(&mut logits, &ctx);
                    assert!(
                        !logits.iter().any(|v| v.is_nan()),
                        "NaN introduced: {anti:?} -> {logits:?}"
                    );
                    // Sampling the mutated logits must stay in range.
                    let mut s = sampler(Some(0.8), Some(4), Some(0.95), Some(61));
                    let seq = draws(&mut s, &logits, 4);
                    assert_in_range(&seq, logits.len());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Determinism and argmax reference
// ---------------------------------------------------------------------------

#[test]
fn seeded_determinism_across_repeated_calls_all_modes() {
    let mut lcg = Lcg::new(0x4774_0005);
    let mut logits = lcg.vec(300);
    logits[10] = f32::NAN;
    logits[11] = f32::INFINITY;
    logits[12] = f32::NEG_INFINITY;
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.1),
        no_repeat_ngram_size: Some(3),
    };
    for (t, k, p) in mode_sweep() {
        let run = |seed: u64| {
            let mut s = sampler(t, k, p, Some(seed));
            let mut out = Vec::new();
            for step in 0..40 {
                let mut l = logits.clone();
                if step % 2 == 0 {
                    anti.apply(&mut l, &[1, 2, 3, 1, 2, 3, 10]);
                }
                out.push(s.sample(&l));
            }
            out
        };
        assert_eq!(
            run(99),
            run(99),
            "not deterministic: t={t:?} k={k:?} p={p:?}"
        );
    }
}

#[test]
fn deterministic_fuzz_over_random_adversarial_vectors() {
    // 200 synthetic vectors mixing finite values, NaN and +-inf, swept over every
    // mode (including the > TOP_P_SUBSET subset path). Must never panic, must
    // stay in range, and identical seeds must produce identical sequences.
    let mut lcg = Lcg::new(0x4774_0007);
    let mut lens: Vec<usize> = (0..40).map(|_| (lcg.next_u64() % 65) as usize).collect();
    lens.extend_from_slice(&[2047, 2048, 2049, 3000]);
    for (case, &n) in lens.iter().enumerate() {
        let mut logits: Vec<f32> = (0..n)
            .map(|_| {
                let r = lcg.next_u64();
                match r % 13 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => f32::MAX,
                    4 => f32::MIN,
                    5 => f32::MIN_POSITIVE,
                    _ => ((r >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 1e6,
                }
            })
            .collect();
        if n > 0 {
            logits[0] = f32::NAN;
            logits[n - 1] = f32::NEG_INFINITY;
        }
        for (t, k, p) in mode_sweep() {
            let mut a = sampler(t, k, p, Some(700 + case as u64));
            let mut b = sampler(t, k, p, Some(700 + case as u64));
            let sa = draws(&mut a, &logits, 6);
            let sb = draws(&mut b, &logits, 6);
            assert_eq!(
                sa, sb,
                "fuzz case {case} n={n}: t={t:?} k={k:?} p={p:?} not deterministic"
            );
            if n == 0 {
                assert!(sa.iter().all(|&i| i == 0));
            } else {
                assert_in_range(&sa, n);
            }
        }
    }
}

#[test]
fn argmax_first_matches_naive_reference_on_adversarial_inputs() {
    let mut lcg = Lcg::new(0x4774_0006);
    let mut cases: Vec<Vec<f32>> = vec![
        vec![],
        vec![f32::NAN],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY],
        vec![f32::NAN; 7],
        vec![f32::NEG_INFINITY; 7],
        vec![f32::INFINITY; 7],
        vec![f32::NAN, f32::NEG_INFINITY],
        vec![f32::NEG_INFINITY, f32::NAN],
        vec![f32::INFINITY, f32::NAN],
        vec![f32::NAN, f32::INFINITY],
        vec![0.0, -0.0, 0.0],
        vec![-0.0, 0.0, -0.0],
        vec![1.0, 2.0, 2.0, 1.0],
    ];
    for n in [1usize, 2, 7, 8, 9, 16, 33] {
        cases.push(lcg.vec(n));
        let mut ties = vec![3.5f32; n];
        if n > 2 {
            ties[0] = f32::NAN;
            ties[n - 1] = f32::NEG_INFINITY;
        }
        cases.push(ties);
    }
    for case in &cases {
        let want = naive_argmax(case);
        for _ in 0..4 {
            assert_eq!(
                argmax_first(case),
                want,
                "argmax_first disagrees with the comparison chain: {case:?}"
            );
        }
    }
}
