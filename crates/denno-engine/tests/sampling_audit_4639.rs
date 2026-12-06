//! task 4639: CPU-only audit of the sampling pipeline
//! (temperature / top_k / top_p / penalties), non-finite logits, and seed
//! determinism.
//!
//! All tests are deterministic, need no model files, and use fixed seeds.
//! Scope notes:
//! - `min_p` is **not** a `Sampler` parameter; the only `min_p` in the engine is
//!   `spec_ngram::offer_draft` (draft acceptance). Its boundaries are audited
//!   here through that function.
//! - `typical_p` / `mirostat` have no engine code path; `logit_bias` lives in
//!   `sampler::apply_logit_bias` and was audited by task 4449.
//!
//! Audited contracts:
//! 1. Greedy (`temperature == 0`, `-0.0`, `NaN`) always returns the lowest token
//!    id among the maxima; low temperature (`1e-7`) converges to the same token.
//! 2. `top_k = 0 / 1 / vocab / usize::MAX` and `top_p <= 0 / == 1 / > 1 / NaN`
//!    never panic, stay in range, and keep the argmax in the support.
//! 3. Penalties: empty history, repeated tokens, out-of-vocabulary ids, negative
//!    logits (divide vs multiply rule), and overflow-sized finite coefficients.
//! 4. Adversarial logits (all `-inf`, one finite, `+inf`, `NaN`, empty) have a
//!    well-defined deterministic fallback with no panic and no NaN selection
//!    when a finite maximum exists.
//! 5. Identical seed + identical logits => bit-identical token sequence, both at
//!    the `Sampler` level and through `Engine::chat`.

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_repetition_penalty, argmax_first, context_counts,
    AntiRepetition, FreqPresencePenalty, Sampler,
};
use denno_engine::spec_ngram::{offer_draft, NgramIndex};
use denno_engine::testutil::dummy_engine;
use denno_engine::{ChatMessage, GenParams};
use std::collections::BTreeSet;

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

/// Top-k support as (value desc, index asc), NaN mapped to the tail like the
/// sampler's total order (`cmp_desc`). `k == 0` means k = 1.
fn top_k_support(logits: &[f32], k: usize) -> BTreeSet<usize> {
    let n = logits.len();
    let m = k.max(1).min(n);
    let mut idx: Vec<usize> = (0..n).collect();
    let key = |i: usize| {
        if logits[i].is_nan() {
            f32::NEG_INFINITY
        } else {
            logits[i]
        }
    };
    idx.sort_by(|&a, &b| {
        key(b)
            .partial_cmp(&key(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.into_iter().take(m).collect()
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
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 6.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

// ---------------------------------------------------------------------------
// 1. Greedy vs low temperature, tie-breaking, seed reproducibility
// ---------------------------------------------------------------------------

#[test]
fn greedy_ties_pick_lowest_token_id() {
    for temp in [0.0f32, -0.0, -1.0, f32::NAN] {
        let mut s = sampler(Some(temp), None, None, Some(1));
        // 3-way tie at the maximum -> index 1 (lowest of {1,3,4}).
        for _ in 0..8 {
            assert_eq!(s.sample(&[0.0, 2.0, 1.0, 2.0, 2.0]), 1, "temp={temp}");
        }
        // All equal -> index 0.
        assert_eq!(s.sample(&[1.5; 6]), 0, "temp={temp}");
        // Ties among negatives: -0.5 is the max at index 2, duplicated at 5.
        assert_eq!(s.sample(&[-1.0, -2.0, -0.5, -0.5]), 2, "temp={temp}");
    }
    // `argmax_first` (ARGMAX_FAST path) must agree with the naive chain.
    for v in [
        vec![1.0f32, 2.0, 2.0],
        vec![f32::NAN, 1.0, f32::NAN],
        vec![f32::NEG_INFINITY, f32::NAN, f32::INFINITY],
        vec![0.0, -0.0, 0.0],
    ] {
        assert_eq!(argmax_first(&v), naive_argmax(&v), "argmax_first on {v:?}");
    }
}

#[test]
fn low_temperature_converges_to_greedy_limit() {
    let logits = [0.0f32, 0.5, -0.5, 0.25];
    let want = naive_argmax(&logits); // 1
                                      // 1e-7 keeps probabilities finite; 1e-30..1e-44 saturate `x / t` to +inf
                                      // (or underflow the others to 0). All must collapse to the raw argmax.
    for t in [1e-7f32, 1e-30, 1e-44, f32::MIN_POSITIVE] {
        for (k, p) in [(None, None), (Some(2), None), (None, Some(0.9))] {
            let mut s = sampler(Some(t), k, p, Some(99));
            let seq = draws(&mut s, &logits, 64);
            assert_in_range(&seq, logits.len());
            assert!(
                seq.iter().all(|&x| x == want),
                "t={t:e} k={k:?} p={p:?}: {seq:?}"
            );
        }
    }
    // Same seed -> same sequence for a genuinely stochastic low temperature.
    let mut a = sampler(Some(1e-3), None, None, Some(7));
    let mut b = sampler(Some(1e-3), None, None, Some(7));
    assert_eq!(draws(&mut a, &logits, 64), draws(&mut b, &logits, 64));
}

// ---------------------------------------------------------------------------
// 2. top_k / top_p boundaries
// ---------------------------------------------------------------------------

#[test]
fn top_k_boundaries_keep_support_and_determinism() {
    let mut lcg = Lcg::new(0x4639_0001);
    let logits = lcg.vec(64);
    for k in [0usize, 1, 2, 17, logits.len(), usize::MAX] {
        let support = top_k_support(&logits, k);
        let mut a = sampler(Some(1.0), Some(k), None, Some(11));
        let mut b = sampler(Some(1.0), Some(k), None, Some(11));
        let sa = draws(&mut a, &logits, 256);
        let sb = draws(&mut b, &logits, 256);
        assert_eq!(sa, sb, "top_k={k} not deterministic");
        assert_in_range(&sa, logits.len());
        for &t in &sa {
            assert!(
                support.contains(&t),
                "top_k={k}: {t} outside support {support:?}"
            );
        }
        // k = 0 and k = 1 collapse to the argmax.
        if k <= 1 {
            let want = naive_argmax(&logits);
            assert!(sa.iter().all(|&t| t == want), "top_k={k} != argmax");
        }
    }
    // Ties at the k boundary keep the lowest ids (P2642 total order).
    let tied = [5.0f32, 5.0, 5.0, 5.0, 1.0, 1.0];
    for k in [1usize, 2, 3, 4] {
        let support = top_k_support(&tied, k);
        let mut s = sampler(Some(1.0), Some(k), None, Some(3));
        let seq = draws(&mut s, &tied, 200);
        let got: BTreeSet<usize> = seq.iter().copied().collect();
        assert_eq!(got, support, "tie-boundary top_k={k}");
    }
}

#[test]
fn top_p_boundaries_keep_argmax_and_determinism() {
    let mut lcg = Lcg::new(0x4639_0002);
    let small = lcg.vec(8);
    let large = lcg.vec(4096); // exercises the TOP_P_SUBSET path and fallback
    for logits in [&small, &large] {
        let want = naive_argmax(logits);
        for p in [
            0.0f32,
            -0.0,
            -1.0,
            1e-6,
            0.9,
            1.0,
            1.5,
            f32::INFINITY,
            f32::NAN,
        ] {
            let mut a = sampler(Some(1.0), None, Some(p), Some(13));
            let mut b = sampler(Some(1.0), None, Some(p), Some(13));
            let sa = draws(&mut a, logits, 128);
            let sb = draws(&mut b, logits, 128);
            assert_eq!(
                sa,
                sb,
                "top_p={p} not deterministic (vocab {})",
                logits.len()
            );
            assert_in_range(&sa, logits.len());
            if p <= 0.0 {
                assert!(
                    sa.iter().all(|&t| t == want),
                    "top_p={p} did not collapse to argmax"
                );
            }
        }
    }
    // top_p and top_k compose: the chosen token stays inside the top-k support.
    let logits = lcg.vec(128);
    let support = top_k_support(&logits, 8);
    let mut s = sampler(Some(1.0), Some(8), Some(0.95), Some(5));
    for t in draws(&mut s, &logits, 256) {
        assert!(support.contains(&t), "top_k+top_p escaped support: {t}");
    }
}

// ---------------------------------------------------------------------------
// 3. min_p boundaries (only implemented in spec_ngram::offer_draft)
// ---------------------------------------------------------------------------

#[test]
fn min_p_boundaries_in_offer_draft() {
    let mut idx = NgramIndex::new(3, 100, 8, 4);
    idx.feed(&[10, 11, 12, 13, 14, 15]);
    let confirmed = [10u32, 11, 12, 13];
    let q0 = 14u32;
    // draft_after([10..14]) -> [15]
    let draft = idx.draft_after(&confirmed, q0, 4);
    assert_eq!(draft, vec![15], "precondition: draft is [15]");

    // logits: token 15 has probability exactly 0.5 under softmax([0, 0]).
    let logits = [0.0f32, 0.0];
    let mut only15 = vec![f32::NEG_INFINITY; 16];
    only15[15] = 0.0;
    // min_p = 0.0 disables the filter regardless of probability.
    assert_eq!(offer_draft(&idx, &confirmed, q0, 4, &logits, 0.0), draft);
    assert_eq!(offer_draft(&idx, &confirmed, q0, 4, &logits, -1.0), draft);
    // p == min_p passes (strict `<`), p < min_p drops.
    assert_eq!(offer_draft(&idx, &confirmed, q0, 4, &only15, 1.0), draft);
    assert_eq!(
        offer_draft(&idx, &confirmed, q0, 4, &only15, 0.999_9),
        draft
    );
    // 16 equal logits -> token 15 has probability exactly 1/16.
    let sixteen = vec![0.0f32; 16];
    assert_eq!(
        offer_draft(&idx, &confirmed, q0, 4, &sixteen, 0.0625),
        draft
    );
    assert_eq!(
        offer_draft(&idx, &confirmed, q0, 4, &sixteen, 0.062_500_1),
        Vec::<u32>::new()
    );
    assert_eq!(
        offer_draft(&idx, &confirmed, q0, 4, &sixteen, 1.0),
        Vec::<u32>::new()
    );
    // NaN min_p is documented pass-through (deterministic, no panic).
    assert_eq!(
        offer_draft(&idx, &confirmed, q0, 4, &logits, f32::NAN),
        draft
    );
    // Adversarial logits must not panic.
    for bad in [vec![f32::NEG_INFINITY; 16], vec![f32::NAN; 16], {
        let mut v = vec![0.0f32; 16];
        v[3] = f32::INFINITY;
        v
    }] {
        let _ = offer_draft(&idx, &confirmed, q0, 4, &bad, 0.25);
    }
}

// ---------------------------------------------------------------------------
// 4. Penalties: history edges, negative logits, overflow coefficients
// ---------------------------------------------------------------------------

#[test]
fn penalties_handle_history_and_sign_edges() {
    // Empty history: bit-exact no-op for every coefficient.
    let base = vec![1.0f32, -2.0, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY];
    for penalty in [0.5f32, 1.0, 2.0, 10.0] {
        let mut x = base.clone();
        apply_repetition_penalty(&mut x, &[], penalty);
        assert_eq!(bits_of(&x), bits_of(&base), "empty history changed bits");
    }
    // Positive logit divides, negative multiplies (HF rule), zero is untouched.
    let mut x = vec![20.0f32, -20.0, 0.0, -0.0];
    apply_repetition_penalty(&mut x, &[0, 1, 2, 3], 10.0);
    assert_eq!(x[0], 2.0);
    assert_eq!(x[1], -200.0);
    assert_eq!(x[2].to_bits(), 0.0f32.to_bits());
    assert_eq!(x[3].to_bits(), (-0.0f32).to_bits());
    // Repeated ids apply once (set semantics); out-of-vocabulary ids are ignored.
    let mut a = vec![4.0f32, 4.0];
    apply_repetition_penalty(&mut a, &[0, 0, 0], 2.0);
    assert_eq!(a, vec![2.0, 4.0]);
    let mut b = vec![1.0f32, 2.0];
    apply_repetition_penalty(&mut b, &[99, u32::MAX, usize::MAX as u32], 5.0);
    assert_eq!(b, vec![1.0, 2.0]);

    // frequency / presence arithmetic with duplicates and negative logits.
    let counts = context_counts(&[0u32, 0, 0, 2, 99], 4);
    assert_eq!(counts, vec![3, 0, 1, 0], "OOV history id counted");
    let mut lg = vec![5.0f32, -1.0, 0.0, 2.0];
    apply_freq_presence_penalty(
        &mut lg,
        &counts,
        &FreqPresencePenalty {
            frequency: 0.5,
            presence: 0.25,
        },
    );
    assert_eq!(lg, vec![5.0 - 1.5 - 0.25, -1.0, 0.0 - 0.5 - 0.25, 2.0]);
    // Zero coefficients are a bit-exact no-op.
    let mut z = vec![f32::NAN, f32::INFINITY, -0.0];
    let before = bits_of(&z);
    apply_freq_presence_penalty(
        &mut z,
        &[3, 3, 3],
        &FreqPresencePenalty {
            frequency: 0.0,
            presence: -0.0,
        },
    );
    assert_eq!(bits_of(&z), before);
    // Default AntiRepetition chain leaves bits untouched.
    let mut w = base.clone();
    AntiRepetition::default().apply(&mut w, &[0, 1, 2, 3, 4, 5]);
    assert_eq!(bits_of(&w), bits_of(&base));
}

#[test]
fn penalty_overflow_never_turns_infinite_logit_into_nan() {
    // Regression for task 4639: a finite-but-huge coefficient overflows `sub`
    // to +inf, and `inf - inf` used to write NaN into a dominant +inf logit
    // (probability 0 afterwards, NaN in logprobs).
    let mut logits = vec![f32::INFINITY, 1.0, f32::NEG_INFINITY];
    apply_freq_presence_penalty(
        &mut logits,
        &[3, 3, 3],
        &FreqPresencePenalty {
            frequency: f32::MAX,
            presence: 0.0,
        },
    );
    assert_eq!(logits[0], f32::INFINITY, "+inf logit must stay +inf");
    assert_eq!(
        logits[1],
        f32::NEG_INFINITY,
        "finite logit saturates to -inf"
    );
    assert_eq!(logits[2], f32::NEG_INFINITY, "-inf stays -inf");

    // Negative extreme coefficient with -inf input: same `inf - inf` shape.
    let mut logits = vec![f32::NEG_INFINITY, 0.0];
    apply_freq_presence_penalty(
        &mut logits,
        &[5, 5],
        &FreqPresencePenalty {
            frequency: -f32::MAX,
            presence: 0.0,
        },
    );
    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert_eq!(logits[1], f32::INFINITY);

    // Presence-only overflow and combined coefficients.
    let mut logits = vec![f32::INFINITY, f32::NEG_INFINITY];
    apply_freq_presence_penalty(
        &mut logits,
        &[1, 1],
        &FreqPresencePenalty {
            frequency: f32::MAX,
            presence: f32::MAX,
        },
    );
    assert_eq!(logits[0], f32::INFINITY);
    assert_eq!(logits[1], f32::NEG_INFINITY);

    // Ordinary finite logits keep the plain f32 subtraction result.
    let mut logits = vec![1.0f32, -1.0];
    apply_freq_presence_penalty(
        &mut logits,
        &[2, 2],
        &FreqPresencePenalty {
            frequency: 0.5,
            presence: 0.25,
        },
    );
    assert_eq!(logits, vec![1.0 - 1.25, -1.0 - 1.25]);
}

// ---------------------------------------------------------------------------
// 5. Adversarial logits
// ---------------------------------------------------------------------------

#[test]
fn adversarial_logits_are_panic_free_and_deterministic() {
    let configs: [(Option<f32>, Option<usize>, Option<f32>); 5] = [
        (Some(0.0), None, None),
        (Some(1.0), None, None),
        (Some(0.7), Some(3), None),
        (Some(0.9), None, Some(0.9)),
        (Some(0.8), Some(4), Some(0.95)),
    ];
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_neg_inf", vec![f32::NEG_INFINITY; 6]),
        ("all_nan", vec![f32::NAN; 6]),
        ("single_finite", {
            let mut v = vec![f32::NEG_INFINITY; 6];
            v[3] = -5.0;
            v
        }),
        ("pos_inf", vec![0.0, f32::INFINITY, 2.0, -1.0]),
        (
            "nan_mix",
            vec![f32::NAN, 1.0, f32::NEG_INFINITY, f32::INFINITY, 0.0],
        ),
    ];
    for (name, logits) in &cases {
        for (t, k, p) in configs {
            let mut a = sampler(t, k, p, Some(17));
            let mut b = sampler(t, k, p, Some(17));
            let sa = draws(&mut a, logits, 24);
            let sb = draws(&mut b, logits, 24);
            assert_eq!(sa, sb, "{name} not deterministic t={t:?} k={k:?} p={p:?}");
            assert_in_range(&sa, logits.len());
            // NaN entries are never selected when a finite maximum exists.
            if logits.iter().any(|x| x.is_finite()) {
                for &tkn in &sa {
                    assert!(!logits[tkn].is_nan(), "{name}: selected NaN token {tkn}");
                }
            }
        }
    }
    // Single finite logit wins under every configuration.
    let mut v = vec![f32::NEG_INFINITY; 6];
    v[3] = -5.0;
    for (t, k, p) in configs {
        let mut s = sampler(t, k, p, Some(5));
        assert!(
            draws(&mut s, &v, 16).iter().all(|&x| x == 3),
            "single finite lost"
        );
    }
}

#[test]
fn empty_logits_return_zero_for_every_config() {
    for (t, k, p) in [
        (Some(0.0f32), None, None),
        (Some(1.0), None, None),
        (Some(1.0), Some(4), None),
        (Some(1.0), None, Some(0.9)),
        (Some(1.0), Some(4), Some(0.9)),
    ] {
        let mut s = sampler(t, k, p, Some(2));
        assert_eq!(s.sample(&[]), 0, "empty logits t={t:?} k={k:?} p={p:?}");
    }
}

// ---------------------------------------------------------------------------
// 6. Seed reproducibility (Sampler + Engine wiring)
// ---------------------------------------------------------------------------

#[test]
fn seed_reproducibility_is_exact() {
    let mut lcg = Lcg::new(0x4639_0003);
    let logits = lcg.vec(257);
    for (t, k, p) in [
        (Some(1.0f32), None, None),
        (Some(0.7), Some(20), None),
        (Some(0.9), None, Some(0.95)),
        (Some(0.8), Some(50), Some(0.9)),
    ] {
        let mut a = sampler(t, k, p, Some(0xDEAD_BEEF));
        let mut b = sampler(t, k, p, Some(0xDEAD_BEEF));
        assert_eq!(
            draws(&mut a, &logits, 128),
            draws(&mut b, &logits, 128),
            "seed not reproducible t={t:?} k={k:?} p={p:?}"
        );
    }

    // Engine wiring: GenParams temperature/top_k/top_p/seed reach the sampler
    // and the same request on two engines is bit-identical.
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "t0".into(),
    }];
    let params = GenParams {
        max_tokens: 24,
        temperature: Some(1.0),
        top_k: Some(8),
        top_p: Some(0.95),
        seed: Some(4242),
        ..Default::default()
    };
    let mut e1 = dummy_engine("audit4639", None).unwrap();
    let mut e2 = dummy_engine("audit4639", None).unwrap();
    let o1 = e1.chat(None, &msgs, &params, |_| {}).unwrap();
    let o2 = e1.chat(None, &msgs, &params, |_| {}).unwrap();
    let o3 = e2.chat(None, &msgs, &params, |_| {}).unwrap();
    assert_eq!(o1.text, o2.text, "same engine, second run differs");
    assert_eq!(o1.text, o3.text, "different engine differs");
}
