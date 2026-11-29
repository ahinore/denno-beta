//! sampler の penalty 窓・no-op・符号・greedy/seed 決定論の監査 (task 3072)。
//!
//! `src/sampler.rs` の公開 API だけで CPU 上で決定的に検証する。denno には
//! llama.cpp の `repeat_last_n` パラメータは存在せず、反復抑止は常に
//! **プロンプト + 生成済みの全文脈**に適用される。そこで本監査では
//! 「窓」を参照実装 (`windowed_repetition`) として外側に置き、
//!
//! 1. `repeat_last_n = 0` (窓なし) はビット完全 no-op、
//!    `= 1` は末尾 1 トークンだけ、
//!    `= huge` (`>= 文脈長`) は全文脈と一致する、という 3 つの端を固定する。
//!    denno の実挙動が「huge の窓」とビット一致することも併せて確認する。
//! 2. `repetition_penalty = 1.0` は他項と組み合わせても完全 no-op
//!    (-0.0 / ±inf / NaN を含む logits でビット一致)。
//! 3. 負 logits の符号規則: HF の `where(score < 0, score * p, score / p)` と
//!    ビット一致し、符号反転・NaN 生成がないこと。
//! 4. greedy (temperature <= 0) は同一入力で常に同一添字・seed 非依存、
//!    seed 付きサンプリングは同一 seed + 同一 logits 列で同一系列。
//!    非有限 logits の greedy は素直な比較鎖 (参照実装) と同じ添字を返す。
//!
//! CPU-only・決定的。乱数はテスト内の LCG と `StdRng` の固定 seed のみ。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_repetition_penalty, context_counts, AntiRepetition,
    FreqPresencePenalty, Sampler,
};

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
        ((self.0 >> 33) as f32 / (u32::MAX >> 1) as f32 - 1.0) * 6.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

/// 素直な比較鎖の argmax (旧実装・参照)。同点は先頭・NaN は無視。
fn naive_argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

/// llama.cpp の `repeat_last_n` 相当の参照実装 (窓の切り出しだけを行う)。
///
/// - `0` は窓なし = 何もしない
/// - `n >= context.len()` は全文脈 (denno の実挙動)
/// - それ以外は末尾 `n` トークン
///
/// 適用そのものは本番の `apply_repetition_penalty` をそのまま使う
/// (切り出しの意味だけをここで固定する)。
fn windowed_repetition(logits: &mut [f32], context: &[u32], penalty: f32, repeat_last_n: usize) {
    if repeat_last_n == 0 {
        return;
    }
    let start = context.len().saturating_sub(repeat_last_n);
    apply_repetition_penalty(logits, &context[start..], penalty);
}

/// 0.0 / -0.0 / 負 / -inf / +inf を含む「厄介な」logits。
fn hostile_logits(n: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| match i % 6 {
            0 => 0.0,
            1 => -0.0,
            2 => -(i as f32) * 0.125,
            3 => f32::MIN_POSITIVE / 4.0,
            4 => i as f32 * 0.37,
            _ => -1e30_f32.recip(),
        })
        .collect();
    if n > 3 {
        v[3] = f32::NEG_INFINITY;
    }
    if n > 4 {
        v[4] = f32::INFINITY;
    }
    if n > 5 {
        v[5] = f32::NAN;
    }
    v
}

// ============================================ 1. repeat_last_n の 3 つの端

/// `repeat_last_n = 0` は窓なし = ビット完全 no-op。本番の空文脈適用と同じ。
#[test]
fn repeat_last_n_zero_window_is_bit_identical_noop() {
    let base = hostile_logits(48);
    let ctx: Vec<u32> = (0..48u32).chain(0..48).collect();

    let mut a = base.clone();
    windowed_repetition(&mut a, &ctx, 2.0, 0);
    assert_eq!(bits_of(&a), bits_of(&base), "repeat_last_n=0 でビットが変わった");

    // denno の窓なし相当 = 空文脈への適用も同じく no-op
    let mut b = base.clone();
    apply_repetition_penalty(&mut b, &[], 2.0);
    assert_eq!(bits_of(&b), bits_of(&base));

    let mut c = base.clone();
    AntiRepetition {
        repetition_penalty: Some(2.0),
        frequency_penalty: Some(0.5),
        presence_penalty: Some(-0.5),
        no_repeat_ngram_size: Some(3),
    }
    .apply(&mut c, &[]);
    assert_eq!(bits_of(&c), bits_of(&base), "空文脈で AntiRepetition が動いた");
}

/// `repeat_last_n = 1` は末尾 1 トークンだけを触る。
#[test]
fn repeat_last_n_one_window_equals_last_token_only() {
    let base = vec![2.0f32, -2.0, 0.5, -0.5, 3.0];
    let ctx = [0u32, 1, 2, 3, 4];

    let mut got = base.clone();
    windowed_repetition(&mut got, &ctx, 2.0, 1);

    let mut want = base.clone();
    apply_repetition_penalty(&mut want, &[4], 2.0);

    assert_eq!(bits_of(&got), bits_of(&want));
    for i in 0..4 {
        assert_eq!(got[i].to_bits(), base[i].to_bits(), "窓外の添字 {i} が動いた");
    }
    assert_eq!(got[4], 1.5, "末尾 (3.0 / 2.0) だけが動くはず");
}

/// `repeat_last_n = huge` (`>= 文脈長` / usize::MAX) は全文脈とビット一致。
/// denno の実挙動 (= 常に全文脈) がこの窓と一致することも固定する。
#[test]
fn repeat_last_n_huge_window_equals_full_context() {
    let base = hostile_logits(64);
    // 重複 + 語彙外 id を混ぜる (重複は 1 回だけ・語彙外は無視)
    let ctx: Vec<u32> = (0..64u32).chain(0..32).chain([64, 1000, u32::MAX]).collect();

    let mut full = base.clone();
    apply_repetition_penalty(&mut full, &ctx, 1.7);

    for n in [ctx.len(), ctx.len() + 1, 1_000_000, usize::MAX] {
        let mut got = base.clone();
        windowed_repetition(&mut got, &ctx, 1.7, n);
        assert_eq!(bits_of(&got), bits_of(&full), "repeat_last_n={n} が全文脈と違う");
    }
}

/// 窓は連続した末尾部分列: `n` を 1 増やすと影響範囲は単調に広がり、
/// 差分はちょうど「新たに窓へ入った 1 トークン」だけ。
#[test]
fn repeat_last_n_window_is_a_contiguous_suffix() {
    let base = vec![1.0f32, -1.0, 2.0, -2.0, 3.0, -3.0];
    let ctx = [0u32, 1, 2, 3, 4, 5];

    let mut prev = base.clone();
    windowed_repetition(&mut prev, &ctx, 2.0, 1);
    for n in 2..=ctx.len() {
        let mut got = base.clone();
        windowed_repetition(&mut got, &ctx, 2.0, n);
        // n-1 の窓と比べて、新しく入った添字 (len - n) だけが変わる
        let new_idx = ctx.len() - n;
        for i in 0..base.len() {
            if i == new_idx {
                assert_ne!(got[i].to_bits(), prev[i].to_bits(), "n={n} で新規添字が動かない");
            } else {
                assert_eq!(got[i].to_bits(), prev[i].to_bits(), "n={n} で既存の窓が動いた");
            }
        }
        prev = got;
    }
    // 窓 = 全文脈 と denno の実挙動が一致
    let mut direct = base.clone();
    apply_repetition_penalty(&mut direct, &ctx, 2.0);
    assert_eq!(bits_of(&prev), bits_of(&direct));
}

// ============================================ 2. penalty = 1.0 の no-op

/// `repetition_penalty = 1.0` は -0.0 / ±inf / NaN を含む logits でも
/// ビット完全 no-op。文脈が巨大・重複・語彙外でも同じ。
#[test]
fn repetition_penalty_one_is_bit_exact_noop_on_hostile_logits() {
    let base = hostile_logits(96);
    let mut ctx: Vec<u32> = (0..96u32).chain(0..96).chain([96, 5000, u32::MAX]).collect();
    // 巨大文脈でも no-op であること
    ctx.extend(std::iter::repeat(0u32).take(10_000));

    for penalty in [1.0f32] {
        let mut x = base.clone();
        apply_repetition_penalty(&mut x, &ctx, penalty);
        assert_eq!(bits_of(&x), bits_of(&base), "penalty=1.0 でビットが変わった");
    }

    // AntiRepetition 経由でも同じ (他項は無効値のみ)
    let mut y = base.clone();
    AntiRepetition {
        repetition_penalty: Some(1.0),
        frequency_penalty: Some(0.0),
        presence_penalty: Some(-0.0),
        no_repeat_ngram_size: Some(1),
    }
    .apply(&mut y, &ctx);
    assert_eq!(bits_of(&y), bits_of(&base));
}

/// `repetition_penalty = 1.0` は他項が有効でも何も寄与しない
/// (Some(1.0) と None の結果がビット一致)。
#[test]
fn repetition_penalty_one_contributes_nothing_with_other_terms_active() {
    let base = hostile_logits(40);
    let ctx: Vec<u32> = (0..40u32).chain(0..20).collect();
    let with_one = AntiRepetition {
        repetition_penalty: Some(1.0),
        frequency_penalty: Some(0.3),
        presence_penalty: Some(-0.2),
        no_repeat_ngram_size: Some(3),
    };
    let with_none = AntiRepetition {
        repetition_penalty: None,
        ..with_one
    };
    let mut a = base.clone();
    let mut b = base.clone();
    with_one.apply(&mut a, &ctx);
    with_none.apply(&mut b, &ctx);
    assert_eq!(bits_of(&a), bits_of(&b), "penalty=1.0 が他項の結果を変えた");
    assert_ne!(bits_of(&a), bits_of(&base), "前提: 他項は実際に効いている");
}

// ============================================ 3. 負 logits の符号規則

/// HF `RepetitionPenaltyLogitsProcessor` の規則
/// `score < 0 ? score * p : score / p` とビット一致する。
/// `-0.0` は `score < 0` が偽なので除算側 (結果は -0.0 のまま)。
#[test]
fn repetition_penalty_sign_rule_matches_hf_on_negative_logits() {
    let base = [-8.0f32, -2.0, -1e-30, -0.0, 0.0, 1e-30, 2.0, 8.0];
    let ctx: Vec<u32> = (0..base.len() as u32).collect();
    for &penalty in &[0.25f32, 0.5, 0.9, 1.5, 2.0, 100.0] {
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
        assert_eq!(got[3].to_bits(), (-0.0f32).to_bits(), "penalty {penalty}: -0.0 の符号");
        assert_eq!(got[4].to_bits(), 0.0f32.to_bits(), "penalty {penalty}: +0.0");
    }
}

/// 負 logits は符号反転せず、penalty > 1 でより負・penalty < 1 で 0 に近づく。
/// 有限入力から NaN / 符号反転を作らない。
#[test]
fn negative_logits_never_flip_sign_or_become_nan() {
    let mut lcg = Lcg::new(0x3072);
    for _ in 0..64 {
        let base: Vec<f32> = (0..32).map(|_| -lcg.next_f32().abs() - 0.001).collect();
        let ctx: Vec<u32> = (0..32u32).collect();
        for &penalty in &[0.5f32, 0.999, 1.001, 2.0, 10.0] {
            let mut got = base.clone();
            apply_repetition_penalty(&mut got, &ctx, penalty);
            for (i, &x) in got.iter().enumerate() {
                assert!(x.is_finite(), "idx {i} penalty {penalty}: 非有限になった");
                assert!(x <= 0.0, "idx {i} penalty {penalty}: 符号が反転した ({x})");
                if penalty > 1.0 {
                    assert!(x <= base[i], "idx {i}: penalty>1 で 0 側へ動いた");
                } else {
                    assert!(x >= base[i], "idx {i}: penalty<1 で負側へ動いた");
                }
            }
        }
    }
}

/// frequency / presence は負 logits でも単純減算 (負の係数は加算方向)。
/// 符号反転・NaN なし。係数 0 の項は触らない。
#[test]
fn freq_presence_on_negative_logits_is_plain_subtraction() {
    let base = [-3.0f32, -0.25, -1e-30, -0.0, 0.0];
    let ctx = [0u32, 0, 1, 1, 1, 3]; // t0:2, t1:3, t3:1
    let counts = context_counts(&ctx, base.len());
    assert_eq!(counts, vec![2, 3, 0, 1, 0]);

    for &(f, p) in &[(0.5f32, 0.25f32), (0.0, 0.25), (0.5, 0.0), (-0.5, -0.25)] {
        let mut got = base;
        apply_freq_presence_penalty(
            &mut got,
            &counts,
            &FreqPresencePenalty { frequency: f, presence: p },
        );
        for (i, &b) in base.iter().enumerate() {
            let mut sub = 0.0f32;
            if f != 0.0 {
                sub += f * counts[i] as f32;
            }
            if p != 0.0 && counts[i] > 0 {
                sub += p;
            }
            let want = if counts[i] == 0 { b } else { b - sub };
            assert_eq!(got[i].to_bits(), want.to_bits(), "idx {i} f={f} p={p}");
            assert!(!got[i].is_nan(), "idx {i} f={f} p={p}: NaN");
        }
    }
}

// ============================================ 4. greedy / seed の決定論

/// greedy は同一入力の繰り返しで常に同一添字 (参照実装と一致)。
#[test]
fn greedy_is_deterministic_across_identical_inputs() {
    let logits: Vec<f32> = (0..257)
        .map(|i| ((i * 37) % 101) as f32 * 0.03 - 1.5)
        .collect();
    let want = naive_argmax(&logits);
    let mut s = Sampler::new(Some(0.0), None, None, None);
    for _ in 0..1000 {
        assert_eq!(s.sample(&logits), want, "greedy が同一入力で揺れた");
    }
}

/// greedy は seed に依存しない (None / 0 / 1 / 42 / u64::MAX で同一系列)。
#[test]
fn greedy_is_independent_of_seed() {
    let mut lcg = Lcg::new(0x942);
    let logits = lcg.vec(64);
    let seq = |seed: Option<u64>| {
        let mut s = Sampler::new(Some(0.0), None, None, seed);
        (0..16).map(|_| s.sample(&logits)).collect::<Vec<_>>()
    };
    let base = seq(None);
    for seed in [0u64, 1, 42, u64::MAX] {
        assert_eq!(seq(Some(seed)), base, "greedy が seed {seed} で変わった");
    }
}

/// 非有限 logits (NaN と -inf の混在) の greedy も参照実装と同じ添字。
/// P3072: 8 本分割の `argmax_first` は「最大が -inf のまま」のとき
/// 最初の -inf を返していたが、旧実装は初期値の添字 0 を返す。
/// NaN が -inf より前に来ると両者が食い違った (回帰テスト)。
#[test]
fn greedy_tie_break_with_non_finite_mixes_matches_naive() {
    let cases: Vec<Vec<f32>> = vec![
        vec![f32::NAN, f32::NEG_INFINITY],
        vec![f32::NAN, f32::NEG_INFINITY, f32::NEG_INFINITY],
        vec![f32::NAN, f32::NAN, f32::NEG_INFINITY, f32::NAN],
        vec![f32::NEG_INFINITY, f32::NAN],
        vec![f32::NEG_INFINITY; 9],
        vec![f32::NAN; 9],
        vec![f32::NAN, f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY, 0.0],
        vec![f32::NAN, f32::NEG_INFINITY, -1.0, f32::NAN],
    ];
    for v in cases {
        let want = naive_argmax(&v);
        assert_eq!(
            denno_engine::sampler::argmax_first(&v),
            want,
            "argmax_first が参照実装と違う: {v:?}"
        );
        let mut s = Sampler::new(Some(0.0), None, None, Some(7));
        assert_eq!(s.sample(&v), want, "greedy が参照実装と違う: {v:?}");
    }
}

/// seed 付きサンプリングは同一 seed + 同一 logits 列で同一系列、
/// 別 seed では (固定データ上で) 系列が変わる。
#[test]
fn seeded_sampling_is_reproducible_across_identical_inputs() {
    let mut lcg = Lcg::new(0x2026);
    let rows: Vec<Vec<f32>> = (0..32).map(|_| lcg.vec(16)).collect();
    let run = |seed: u64| {
        let mut s = Sampler::new(Some(0.9), Some(8), Some(0.95), Some(seed));
        let mut out = Vec::new();
        for _ in 0..8 {
            for row in &rows {
                out.push(s.sample(row));
            }
        }
        out
    };
    let a = run(3072);
    assert_eq!(a, run(3072), "同一 seed で系列が再現しない");
    assert_ne!(a, run(3073), "別 seed で系列が同一 (RNG が効いていない)");
}

/// penalty は RNG を消費しない: 同じ seed のサンプラに
/// 「毎回 penalty を適用した logits」を与えた場合と「適用済み logits」を
/// 与えた場合で系列が一致する。
#[test]
fn penalty_application_does_not_change_rng_stream() {
    let mut lcg = Lcg::new(0x555);
    let base = lcg.vec(64);
    let ctx: Vec<u32> = (0..32u32).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.4),
        presence_penalty: Some(0.2),
        no_repeat_ngram_size: Some(3),
    };
    let mut a = Sampler::new(Some(1.0), None, None, Some(99));
    let mut b = Sampler::new(Some(1.0), None, None, Some(99));
    let mut penalized = base.clone();
    anti.apply(&mut penalized, &ctx);
    for step in 0..64 {
        let mut x = base.clone();
        anti.apply(&mut x, &ctx);
        let ta = a.sample(&x);
        let tb = b.sample(&penalized);
        assert_eq!(ta, tb, "step {step}: penalty が RNG 消費を変えた");
    }
}

/// greedy + penalty の組み合わせは同一入力・同一文脈で毎回同一トークン。
/// 文脈の並びを変えても repetition / frequency / presence の結果は不変。
#[test]
fn greedy_after_penalty_is_deterministic_across_runs() {
    let mut lcg = Lcg::new(0x3072b);
    let base = lcg.vec(48);
    let ctx: Vec<u32> = (0..24u32).chain(0..24).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(1.4),
        frequency_penalty: Some(0.6),
        presence_penalty: Some(0.3),
        no_repeat_ngram_size: None,
    };

    let mut first = None;
    for _ in 0..32 {
        let mut x = base.clone();
        anti.apply(&mut x, &ctx);
        let mut s = Sampler::new(Some(0.0), None, None, None);
        let t = s.sample(&x);
        assert_eq!(*first.get_or_insert(t), t, "greedy+penalty が実行ごとに揺れた");
    }

    // 文脈の順序を逆にしても (repetition/freq/presence のみ) ビット同一
    let mut rev_ctx = ctx.clone();
    rev_ctx.reverse();
    let mut a = base.clone();
    let mut b = base.clone();
    anti.apply(&mut a, &ctx);
    anti.apply(&mut b, &rev_ctx);
    assert_eq!(bits_of(&a), bits_of(&b), "文脈順序で penalty 結果が変わった");
}

// ============================================ 5. 追加の決定論アンカー

/// 固定 seed + 固定 logits 列のトークン列を焼き込む (クロスラン錨)。
/// `StdRng` の実装やサンプリング経路が黙って変われば落ちる。
/// logits は `Lcg::new(0x51).vec(64)`、seed 42 / temperature 1.0 の plain 経路。
/// (同じ構成の golden を tests/sampler_determinism_942.rs も持つ。)
#[test]
fn golden_seeded_sequence_is_stable() {
    const GOLDEN: [usize; 24] = [
        7, 29, 13, 30, 53, 35, 62, 22, 61, 3, 35, 22, 15, 39, 10, 53, 35, 7, 26, 3, 46, 55, 35,
        27,
    ];
    let mut lcg = Lcg::new(0x51);
    let logits = lcg.vec(64);
    let mut s = Sampler::new(Some(1.0), None, None, Some(42));
    let got: Vec<usize> = (0..24).map(|_| s.sample(&logits)).collect();
    assert_eq!(got, GOLDEN, "seed 付き系列が変わった (クロスラン決定論)");
    // 同じ seed の別インスタンスでも同一 (自己整合)
    let mut s2 = Sampler::new(Some(1.0), None, None, Some(42));
    let again: Vec<usize> = (0..24).map(|_| s2.sample(&logits)).collect();
    assert_eq!(got, again);
}
