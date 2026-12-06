//! sampler の数値安定性・境界パラメータ・seed 決定論の監査 (task 4494)。
//!
//! `src/sampler.rs` の **公開 API のみ** を使い、CPU 上で決定的に検証する。
//! 対象は sampling パイプライン (greedy / temperature / top-k / top-p /
//! repetition / frequency / presence / no_repeat_ngram / seeded RNG)。
//!
//! 1. 退化 logits (全 NaN / 全 -Inf / 全 +Inf / 混在 / 全同値 / ±f32::MAX 差):
//!    いかなる設定でも **パニックせず**、返す添字は必ず `0..vocab` の範囲内。
//!    NaN は有限 logits に優先して選ばれない。
//! 2. パラメータ境界: temperature (0 / -0 / -1 / 1e-30 / 1e30 / NaN / Inf)、
//!    top_k (0 / 1 / vocab / usize::MAX)、top_p (0 / 1e-10 / 1 / 1.5 / NaN)、
//!    penalty の極端値 + 語彙外 history id。
//! 3. greedy (temperature <= 0 と NaN) の同点は添字昇順、seed 固定の
//!    確率サンプリングは同一入力で **ビット同一のトークン列**。
//! 4. support-set 不変条件: top_k=K は上位 K の有限 logits の外を選ばない。
//! 5. `is_greedy()` は `sample()` の貪欲判定と一致する (task 4494 で NaN の
//!    食い違いを修正した回帰)。
//!
//! 補足: `Sampler` に `min_p` / `typical_p` / `mirostat` 引数は無い。
//! 唯一の `min_p` は `spec_ngram::offer_draft` の draft 受理判定で、これは
//! sampler パイプラインの外 (task 4294 が監査済み)。したがってここでは
//! 「top_p の下限が argmax を必ず含む」ことで同種の不変条件を固定する。

use denno_engine::sampler::{
    apply_freq_presence_penalty, apply_logit_bias, apply_no_repeat_ngram, apply_repetition_penalty,
    context_counts, AntiRepetition, FreqPresencePenalty, Sampler, MAX_BIAS_LOGIT,
};

fn sampler(
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
) -> Sampler {
    Sampler::new(temp, top_k, top_p, seed)
}

/// 素直な比較鎖の argmax (同点は先頭・NaN は無視)。greedy の参照。
fn raw_argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "語彙外の添字 {t} (vocab {vocab})");
    }
}

fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<usize> {
    (0..n).map(|_| s.sample(logits)).collect()
}

/// 全モード (greedy / plain / top-k 各種 / top-p 各種) の設定を一巡する。
/// `top_k == usize::MAX` と `top_p` は同時に使わない (sampler は top_k 優先)。
fn all_modes() -> Vec<(f32, Option<usize>, Option<f32>)> {
    vec![
        (0.0, None, None),             // greedy
        (1.0, None, None),             // plain
        (1.0, Some(0), None),          // top_k=0 -> m=1
        (1.0, Some(1), None),          // top_k=1
        (1.0, Some(4), None),          // top_k=4
        (1.0, Some(usize::MAX), None), // top_k=usize::MAX -> m=n
        (1.0, None, Some(0.0)),        // top_p=0
        (1.0, None, Some(1e-10)),      // top_p tiny
        (1.0, None, Some(0.9)),        // top_p normal
        (1.0, None, Some(1.0)),        // top_p=1
        (1.0, None, Some(1.5)),        // top_p>1
        (1.0, None, Some(f32::NAN)),   // top_p=NaN
    ]
}

/// 決定的な擬似乱数 logits。
fn pseudo_logits(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / 1024.0) - 4.0
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. 退化 logits: パニックせず範囲内・NaN は選ばれない
// ---------------------------------------------------------------------------

#[test]
fn degenerate_logits_never_panic_or_leave_vocab() {
    let vocab = 16usize;
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_nan", vec![f32::NAN; vocab]),
        ("all_neg_inf", vec![f32::NEG_INFINITY; vocab]),
        ("all_pos_inf", vec![f32::INFINITY; vocab]),
        ("all_equal", vec![0.25f32; vocab]),
        (
            "mixed",
            vec![
                f32::NAN,
                f32::NEG_INFINITY,
                f32::INFINITY,
                5.0,
                f32::NAN,
                -3.0,
                f32::INFINITY,
                0.0,
                f32::NEG_INFINITY,
                f32::NAN,
                1.0,
                -1.0,
                f32::INFINITY,
                2.0,
                f32::NEG_INFINITY,
                f32::NAN,
            ],
        ),
        ("extreme_f32max", {
            let mut v = vec![0.0f32; vocab];
            v[3] = f32::MAX;
            v[9] = -f32::MAX;
            v[5] = f32::MAX;
            v[12] = -f32::MAX;
            v
        }),
    ];

    for (name, logits) in &cases {
        for (t, k, p) in all_modes() {
            let mut s = sampler(Some(t), k, p, Some(0x4494));
            let seq = draws(&mut s, logits, 40);
            assert_in_range(&seq, vocab);
            assert_eq!(
                seq.len(),
                40,
                "case={name} t={t} k={k:?} p={p:?}: サンプル数が崩れた"
            );
        }
    }
}

#[test]
fn all_pos_inf_is_deterministic_argmax_zero() {
    // 全 +inf は支配トークン同値。greedy も確率経路も先頭 (= 添字 0) に落ちる。
    let logits = vec![f32::INFINITY; 8];
    for (t, k, p) in all_modes() {
        let mut s = sampler(Some(t), k, p, Some(7));
        let seq = draws(&mut s, &logits, 20);
        assert_in_range(&seq, 8);
        assert!(
            seq.iter().all(|&x| x == 0),
            "t={t} k={k:?} p={p:?}: 全 +inf が先頭に落ちない (got {:?})",
            seq[0]
        );
    }
}

#[test]
fn pos_inf_dominates_and_nan_is_never_selected() {
    // [NaN, -inf, +inf, 5.0] は +inf (添字 2) が唯一の支配トークン。
    let logits = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 5.0f32];
    for (t, k, p) in all_modes() {
        let mut s = sampler(Some(t), k, p, Some(3));
        let seq = draws(&mut s, &logits, 30);
        assert_in_range(&seq, 4);
        assert!(
            seq.iter().all(|&x| x == 2),
            "t={t} k={k:?} p={p:?}: +inf が選ばれない / NaN が選ばれた (got {:?})",
            seq[0]
        );
        assert!(
            seq.iter().all(|&x| x != 0),
            "t={t} k={k:?} p={p:?}: NaN (添字 0) がサンプルされた"
        );
    }
}

#[test]
fn nan_never_beats_finite_argmax() {
    // 有限の argmax が存在するとき、NaN を混ぜてもその argmax が勝つ (greedy と
    // 温度サンプリングの argmax 集中)。NaN は softmax 確率 0 として扱われる。
    let mut logits = pseudo_logits(64, 0x9e37_79b9_7f4a_7c15);
    let arg = raw_argmax(&logits);
    // 実際の最大より確実に大きい有限値で支配的にする (NaN より大きい)。
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    logits[arg] = mx + 1000.0;
    for i in (0..64).step_by(7) {
        if i != arg {
            logits[i] = f32::NAN;
        }
    }
    for (t, k, p) in [
        (0.0f32, None, None),
        (0.5, None, None),
        (1.0, Some(8), None),
        (1.0, None, Some(0.9)),
    ] {
        let mut s = sampler(Some(t), k, p, Some(11));
        let seq = draws(&mut s, &logits, 50);
        assert_in_range(&seq, 64);
        assert!(
            seq.iter().all(|&x| x == arg),
            "t={t} k={k:?} p={p:?}: 有限 argmax {arg} が勝たない (got {:?})",
            seq[0]
        );
    }
}

#[test]
fn all_neg_inf_and_all_nan_are_deterministic_and_in_range() {
    for logits in [vec![f32::NEG_INFINITY; 12], vec![f32::NAN; 12]] {
        for (t, k, p) in all_modes() {
            let mut a = sampler(Some(t), k, p, Some(21));
            let mut b = sampler(Some(t), k, p, Some(21));
            let sa = draws(&mut a, &logits, 25);
            let sb = draws(&mut b, &logits, 25);
            assert_in_range(&sa, 12);
            assert_eq!(
                sa, sb,
                "t={t} k={k:?} p={p:?}: 退化 logits で同一 seed の列が割れた"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. パラメータ境界
// ---------------------------------------------------------------------------

#[test]
fn temperature_boundaries() {
    let logits = [0.1f32, 4.0, 3.9, -2.0, 1.0];
    let arg = raw_argmax(&logits); // 1
    assert_eq!(arg, 1);

    // temperature <= 0 と NaN は greedy (argmax, 同点は先頭)。
    for t in [0.0f32, -0.0, -1.0, f32::NAN] {
        let mut s = sampler(Some(t), None, None, Some(5));
        let seq = draws(&mut s, &logits, 30);
        assert!(
            seq.iter().all(|&x| x == arg),
            "t={t}: greedy で argmax にならない (got {:?})",
            seq[0]
        );
        // top_k / top_p 併用でも同じ (貪欲判定が先)。
        let mut sk = sampler(Some(t), Some(2), None, Some(5));
        assert!(draws(&mut sk, &logits, 20).iter().all(|&x| x == arg));
        let mut sp = sampler(Some(t), None, Some(0.9), Some(5));
        assert!(draws(&mut sp, &logits, 20).iter().all(|&x| x == arg));
    }

    // 極端な正の温度: パニックせず範囲内・同一 seed で決定的。
    for t in [1e-30f32, 1e30, f32::INFINITY] {
        for (k, p) in [
            (None, None),
            (Some(3usize), None),
            (None, Some(0.9f32)),
            (None, Some(1.0f32)),
        ] {
            let mut a = sampler(Some(t), k, p, Some(9));
            let mut b = sampler(Some(t), k, p, Some(9));
            let sa = draws(&mut a, &logits, 40);
            let sb = draws(&mut b, &logits, 40);
            assert_in_range(&sa, logits.len());
            assert_eq!(sa, sb, "t={t} k={k:?} p={p:?}: 列が割れた");
        }
    }
}

#[test]
fn top_k_boundaries() {
    let n = 40usize;
    let logits = pseudo_logits(n, 0x1234_5678);
    let arg = raw_argmax(&logits);

    // top_k = 0 は m=1 (argmax 固定)。top_k = 1 も同じ。
    for k in [0usize, 1] {
        let mut s = sampler(Some(1.0), Some(k), None, Some(4));
        let seq = draws(&mut s, &logits, 60);
        assert!(
            seq.iter().all(|&x| x == arg),
            "top_k={k}: argmax に固定されない"
        );
    }

    // top_k = vocab / usize::MAX は範囲内・決定的。
    for k in [n, usize::MAX] {
        let mut a = sampler(Some(1.0), Some(k), None, Some(4));
        let mut b = sampler(Some(1.0), Some(k), None, Some(4));
        let sa = draws(&mut a, &logits, 80);
        let sb = draws(&mut b, &logits, 80);
        assert_in_range(&sa, n);
        assert_eq!(sa, sb, "top_k={k}: 列が割れた");
    }
}

#[test]
fn top_p_boundaries() {
    let n = 30usize;
    let logits = pseudo_logits(n, 0xabcd_ef01);
    let arg = raw_argmax(&logits);

    // p が極小 (0.0 / 1e-10) なら cutoff=1 で argmax 固定。
    for p in [0.0f32, 1e-10] {
        let mut s = sampler(Some(1.0), None, Some(p), Some(8));
        let seq = draws(&mut s, &logits, 40);
        assert!(
            seq.iter().all(|&x| x == arg),
            "top_p={p}: argmax に固定されない"
        );
    }

    // p >= 1.0 / NaN はフィルタしない (cutoff=len)。範囲内・決定的。
    for p in [1.0f32, 1.5, f32::NAN] {
        let mut a = sampler(Some(1.0), None, Some(p), Some(8));
        let mut b = sampler(Some(1.0), None, Some(p), Some(8));
        let sa = draws(&mut a, &logits, 80);
        let sb = draws(&mut b, &logits, 80);
        assert_in_range(&sa, n);
        assert_eq!(sa, sb, "top_p={p}: 列が割れた");
    }
}

#[test]
fn extreme_penalties_do_not_panic_or_leave_vocab() {
    let vocab = 24usize;
    let base = pseudo_logits(vocab, 0x4494_0001);

    // 極端な repetition_penalty (正負の logit 双方) + 語彙外 history id。
    for penalty in [1e-30f32, 0.5, 2.0, 1e30, f32::MAX] {
        let mut logits = base.clone();
        apply_repetition_penalty(&mut logits, &[0, 1, 2, 5, 23, u32::MAX, 9999], penalty);
        // 有限入力に対して +inf/-inf が混ざり得るが、sampler は範囲内を返すこと。
        for (t, k, p) in [
            (0.0f32, None, None),
            (1.0, None, None),
            (1.0, Some(5), None),
            (1.0, None, Some(0.9f32)),
        ] {
            let mut s = sampler(Some(t), k, p, Some(2));
            let seq = draws(&mut s, &logits, 25);
            assert_in_range(&seq, vocab);
        }
    }

    // 極端な frequency / presence。語彙外 id は counts に入らない。
    let ctx = [0u32, 0, 1, 23, u32::MAX, 9999, 1, 1];
    let counts = context_counts(&ctx, vocab);
    for (f, pr) in [
        (1e30f32, 0.0f32),
        (0.0, 1e30),
        (1e30, 1e30),
        (-1e30, -1e30),
        (f32::MAX, f32::MAX),
    ] {
        let mut logits = base.clone();
        apply_freq_presence_penalty(
            &mut logits,
            &counts,
            &FreqPresencePenalty {
                frequency: f,
                presence: pr,
            },
        );
        for (t, k, p) in [
            (0.0f32, None, None),
            (1.0, None, None),
            (1.0, Some(3), None),
            (1.0, None, Some(0.95f32)),
        ] {
            let mut s = sampler(Some(t), k, p, Some(6));
            let seq = draws(&mut s, &logits, 20);
            assert_in_range(&seq, vocab);
        }
    }
}

#[test]
fn logit_bias_out_of_vocab_and_nonfinite_are_ignored() {
    // 既存 API の境界も一応固定 (sampler の前段)。範囲外 id・非有限値は無視され、
    // 適用結果は有限クランプに収まる。
    let mut logits = vec![1.0f32, -2.0, 0.0];
    let base = logits.clone();
    let applied = apply_logit_bias(
        &mut logits,
        &[
            (999usize, 5.0),
            (usize::MAX, 1.0),
            (0, f32::NAN),
            (1, f32::INFINITY),
        ],
    );
    assert_eq!(applied, 0, "範囲外/非有限の bias が適用された");
    assert_eq!(logits, base);

    // 有限巨大 bias は MAX_BIAS_LOGIT にクランプされ inf にならない。
    let mut l2 = vec![f32::MAX, -f32::MAX];
    apply_logit_bias(&mut l2, &[(0usize, f32::MAX), (1, -f32::MAX)]);
    for &v in &l2 {
        assert!(v.is_finite(), "bias 適用後に非有限になった: {v}");
        assert!(v.abs() <= MAX_BIAS_LOGIT);
    }
}

// ---------------------------------------------------------------------------
// 3. greedy 同点 / seed 決定論 (ビット同一列)
// ---------------------------------------------------------------------------

#[test]
fn greedy_tie_breaks_to_lowest_index() {
    // 同点は添字昇順 (先頭)。先頭以外の最大値も含めて確認。
    let cases = [
        (vec![2.0f32, 2.0, 1.0], 0usize),
        (vec![1.0f32, 2.0, 2.0], 1),
        (vec![0.5f32; 8], 0),
        (vec![f32::NEG_INFINITY, f32::NEG_INFINITY], 0),
    ];
    for (logits, want) in cases {
        let mut s = sampler(Some(0.0), None, None, Some(1));
        for _ in 0..10 {
            assert_eq!(s.sample(&logits), want, "greedy の同点が先頭でない");
        }
        // NaN temperature も同じ。
        let mut sn = sampler(Some(f32::NAN), None, None, Some(1));
        assert_eq!(
            sn.sample(&logits),
            want,
            "NaN temperature の同点が先頭でない"
        );
    }
}

#[test]
fn greedy_does_not_consume_rng() {
    // greedy は RNG を消費しない: seed が違っても同一列、確率経路へ切り替えても
    // 直前の RNG 状態が汚れていないこと (greedy を挟んでも系列が一致)。
    let logits = pseudo_logits(32, 0x5151);
    let mut a = sampler(Some(0.0), None, None, Some(1));
    let mut b = sampler(Some(0.0), None, None, Some(999));
    let sa = draws(&mut a, &logits, 50);
    let sb = draws(&mut b, &logits, 50);
    assert_eq!(sa, sb, "greedy が seed に依存した (RNG を消費している)");

    // 同じ seed で「greedy を挟んだ」確率サンプラと「挟まない」確率サンプラは
    // 同一列 (greedy が RNG を進めていない)。
    let mut plain = sampler(Some(1.0), None, None, Some(42));
    let mut mixed = sampler(Some(1.0), None, None, Some(42));
    let mut g = sampler(Some(0.0), None, None, Some(42));
    let seq_plain = draws(&mut plain, &logits, 30);
    let seq_mixed: Vec<usize> = (0..30)
        .map(|_| {
            let _ = g.sample(&logits); // greedy を挟む (RNG 非消費)
            mixed.sample(&logits)
        })
        .collect();
    assert_eq!(seq_plain, seq_mixed, "greedy が確率経路の RNG 状態を変えた");
}

#[test]
fn seeded_stochastic_sampling_is_bit_identical_across_runs() {
    let logits: Vec<f32> = pseudo_logits(200, 0xdead_beef);
    let history: Vec<u32> = (0..40u32).map(|i| (i * 7) % 200).collect();
    let anti = AntiRepetition {
        repetition_penalty: Some(1.3),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(0.15),
        no_repeat_ngram_size: Some(4),
    };

    for (t, k, p) in [
        (1.0f32, None, None),
        (0.7, Some(50), None),
        (0.9, None, Some(0.95)),
        (0.8, Some(30), Some(0.9)),
    ] {
        let run = || {
            let mut s = sampler(Some(t), k, p, Some(0x4494_4494));
            let mut out = Vec::new();
            for _ in 0..40 {
                let mut l = logits.clone();
                anti.apply(&mut l, &history);
                out.push(s.sample(&l));
            }
            out
        };
        let a = run();
        let b = run();
        assert_eq!(
            a, b,
            "t={t} k={k:?} p={p:?}: 同一 seed + 同一入力で列が割れた"
        );
        assert_in_range(&a, 200);
    }
}

// ---------------------------------------------------------------------------
// 4. support-set 不変条件
// ---------------------------------------------------------------------------

/// 有限 logits の上位 K (値降順 → 添字昇順) の添字集合。
fn top_k_set(logits: &[f32], k: usize) -> std::collections::BTreeSet<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.into_iter().take(k.max(1).min(logits.len())).collect()
}

#[test]
fn top_k_never_selects_outside_top_k_finite_logits() {
    let n = 64usize;
    // 単調増加 (同点なし) の有限 logits。上位 K = 末尾 K 個。
    let logits: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
    for k in [1usize, 2, 5, 16, 63] {
        let support = top_k_set(&logits, k);
        for t in [1.0f32, 0.5, 2.0] {
            let mut s = sampler(Some(t), Some(k), None, Some(0x1234));
            let seq = draws(&mut s, &logits, 400);
            assert_in_range(&seq, n);
            for &x in &seq {
                assert!(
                    support.contains(&x),
                    "top_k={k} t={t}: 上位 K 外の添字 {x} を選んだ (support={support:?})"
                );
            }
        }
    }
}

#[test]
fn top_k_tie_at_boundary_respects_index_ascending() {
    // 同値が K を跨ぐとき、選ばれる集合は「値降順 → 添字昇順」で一意。
    let logits = [3.0f32, 1.0, 3.0, 2.0, 3.0, 1.0, 2.0];
    for k in [1usize, 2, 3, 4, 7] {
        let support = top_k_set(&logits, k);
        let mut s = sampler(Some(1.2), Some(k), None, Some(9));
        let seq = draws(&mut s, &logits, 300);
        assert_in_range(&seq, logits.len());
        for &x in &seq {
            assert!(
                support.contains(&x),
                "top_k={k}: 同点境界で support 外 {x} (support={support:?})"
            );
        }
    }
    // 全同値 + k=4 は先頭 4 個 {0,1,2,3} に限る。
    let flat = [1.0f32; 32];
    let mut s = sampler(Some(1.0), Some(4), None, Some(3));
    let seq = draws(&mut s, &flat, 300);
    assert!(
        seq.iter().all(|&x| x < 4),
        "全同値 top_k=4 が先頭 4 個に限らない"
    );
}

#[test]
fn top_p_support_always_keeps_argmax() {
    // top_p の下限側は必ず argmax を含む (cutoff >= 1)。p を絞るほど argmax に収束。
    let n = 50usize;
    let logits = pseudo_logits(n, 0x0bad_cafe);
    let arg = raw_argmax(&logits);
    for p in [1e-10f32, 1e-3, 0.05] {
        let mut s = sampler(Some(1.0), None, Some(p), Some(13));
        let seq = draws(&mut s, &logits, 100);
        assert_in_range(&seq, n);
        // 非常に小さい p では argmax のみ。p が小さいほど argmax が支配的。
        if p <= 1e-3 {
            assert!(
                seq.iter().all(|&x| x == arg),
                "top_p={p}: argmax {arg} が support から外れた"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. is_greedy と sample の貪欲判定の一致 (task 4494 回帰)
// ---------------------------------------------------------------------------

#[test]
fn is_greedy_agrees_with_sample_for_all_temperatures() {
    let logits = [0.2f32, 3.0, 2.5, -1.0];
    let arg = raw_argmax(&logits);

    for t in [0.0f32, -0.0, -1.0, f32::NAN] {
        let mut s = sampler(Some(t), None, None, Some(1));
        assert!(s.is_greedy(), "t={t}: is_greedy() が貪欲を返さない");
        assert_eq!(
            s.sample(&logits),
            arg,
            "t={t}: is_greedy() が true なのに sample が argmax でない"
        );
    }
    // 有限の正温度は非貪欲。NaN だけが「貪欲」に倒れる (sample と一致)。
    for t in [1e-30f32, 1.0, 1e30, f32::INFINITY] {
        let s = sampler(Some(t), None, None, Some(1));
        assert!(!s.is_greedy(), "t={t}: is_greedy() が誤って貪欲を返す");
    }
    // 既定 (temperature None -> 1.0) は非貪欲。
    let d = sampler(None, None, None, Some(1));
    assert!(!d.is_greedy());
}

// ---------------------------------------------------------------------------
// 6. no_repeat_ngram / 文脈境界 (sampler 前段) の安全性
// ---------------------------------------------------------------------------

#[test]
fn no_repeat_ngram_extreme_n_and_contexts_are_safe() {
    let base = pseudo_logits(20, 0x7777);
    for n in [0usize, 1, 2, 20, 21, usize::MAX] {
        let mut logits = base.clone();
        apply_no_repeat_ngram(&mut logits, &[1, 2, 3, 1, 2, 3, 1], n);
        for (t, k, p) in [
            (0.0f32, None, None),
            (1.0, None, None),
            (1.0, Some(5), None),
            (1.0, None, Some(0.9f32)),
        ] {
            let mut s = sampler(Some(t), k, p, Some(4));
            let seq = draws(&mut s, &logits, 20);
            assert_in_range(&seq, 20);
        }
    }
    // 空文脈 / 文脈長 < n は no-op。
    let mut x = base.clone();
    apply_no_repeat_ngram(&mut x, &[], 3);
    assert_eq!(x, base);
}
