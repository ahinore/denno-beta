//! sampler の極端入力・ペナルティ・top-k/top-p 境界・seed 決定論のエッジテスト (task 1889)。
//!
//! `src/sampler.rs` の **公開 API のみ** を使い、CPU 上で決定的に検証する:
//!
//! 1. 極端な logits 分布: 1 個だけ有限 / 全同値 / ±1e30 / NaN 混入。
//!    パニックせず、語彙外の添字を返さないことを固定する。
//!    (NaN 混入 + `top_k == 語彙長` は task 942 以前に `sort_by` が
//!     パニックした経路なので回帰として残す)
//! 2. temperature 0 (greedy の同点は添字最小) / 極小 / 極大。
//! 3. top_k = 0 / 1 / 語彙長 + 10、top_p = 0.0 / 1.0 と極小値の境界。
//!    `Sampler` の公開 API に `min_p` 引数は無い (min_p は `spec_ngram` の
//!    draft 受理判定にのみ存在する) ため、ここでは「最小質量で 1 トークンに
//!    絞る」境界として top_p の下限側を検証する。
//! 4. repetition penalty: 既出トークン (正/負 logit) と未出トークンの差、
//!    penalty == 1.0 のビット no-op、語彙外 id の無視。
//! 5. seed 決定論: 同一 seed + 同一入力 → 同一列、異なる seed + 平坦分布 →
//!    異なる列。
//!
//! 語彙長 0 は `Sampler` の契約外なので扱わない。

use denno_engine::sampler::{apply_repetition_penalty, argmax_first, AntiRepetition, Sampler};

fn sampler(
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
) -> Sampler {
    Sampler::new(temp, top_k, top_p, seed)
}

/// `n` 回サンプルした添字列。すべて語彙内であることを呼び出し側で確認する。
fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<usize> {
    (0..n).map(|_| s.sample(logits)).collect()
}

fn assert_in_range(seq: &[usize], vocab: usize) {
    for &t in seq {
        assert!(t < vocab, "語彙外の添字 {} (vocab {})", t, vocab);
    }
}

// ---------------------------------------------------------------------------
// 1. 極端な logits 分布
// ---------------------------------------------------------------------------

#[test]
fn single_finite_token_is_always_selected() {
    let vocab = 8usize;
    let mut logits = vec![f32::NEG_INFINITY; vocab];
    logits[5] = -3.5;
    for (temp, top_k, top_p) in [
        (1.0f32, None, None),
        (0.01, None, None),
        (100.0, None, None),
        (1.0, Some(vocab), None),
        (1.0, Some(3), None),
        (1.0, None, Some(0.9)),
        (1.0, None, Some(1.0)),
    ] {
        let mut s = sampler(Some(temp), top_k, top_p, Some(11));
        let seq = draws(&mut s, &logits, 50);
        assert_in_range(&seq, vocab);
        assert!(
            seq.iter().all(|&t| t == 5),
            "唯一の有限トークンが選ばれない: temp={} top_k={:?} top_p={:?}",
            temp,
            top_k,
            top_p
        );
    }
    // greedy も同じ
    let mut g = sampler(Some(0.0), None, None, Some(1));
    assert_eq!(g.sample(&logits), 5);
}

#[test]
fn all_equal_logits_stay_in_vocab_and_are_seed_deterministic() {
    let vocab = 16usize;
    let logits = vec![0.25f32; vocab];
    let mut a = sampler(Some(1.0), None, None, Some(2024));
    let mut b = sampler(Some(1.0), None, None, Some(2024));
    let sa = draws(&mut a, &logits, 200);
    let sb = draws(&mut b, &logits, 200);
    assert_eq!(sa, sb, "全同値でも同一 seed は同一列");
    assert_in_range(&sa, vocab);
    // 全同値の greedy は添字最小 (同点タイブレーク)
    let mut g = sampler(Some(0.0), None, None, Some(0));
    assert_eq!(g.sample(&logits), 0);
    // 全同値でも分布は平坦なので複数のトークンが出る
    let distinct: std::collections::BTreeSet<_> = sa.iter().collect();
    assert!(
        distinct.len() > 1,
        "平坦分布で 1 トークンしか出ない: {:?}",
        distinct
    );
}

#[test]
fn huge_magnitude_logits_do_not_overflow_into_out_of_vocab() {
    let vocab = 6usize;
    let mut logits = vec![-1e30f32; vocab];
    logits[2] = 1e30;
    for top_k in [None, Some(1usize), Some(vocab), Some(vocab + 10)] {
        for top_p in [None, Some(0.5f32), Some(1.0)] {
            let mut s = sampler(Some(1.0), top_k, top_p, Some(9));
            let seq = draws(&mut s, &logits, 40);
            assert_in_range(&seq, vocab);
            assert!(
                seq.iter().all(|&t| t == 2),
                "+1e30 が支配トークンにならない: top_k={:?} top_p={:?}",
                top_k,
                top_p
            );
        }
    }
    let mut g = sampler(Some(0.0), None, None, Some(0));
    assert_eq!(g.sample(&logits), 2);
    // 全 -1e30 でも範囲内 (同点は先頭)
    let flat = vec![-1e30f32; vocab];
    assert_eq!(g.sample(&flat), 0);
}

#[test]
fn nan_entries_are_never_selected() {
    let vocab = 8usize;
    let mut logits = vec![0.0f32; vocab];
    logits[1] = f32::NAN;
    logits[4] = f32::NAN;
    logits[6] = 3.0;
    let allowed: std::collections::BTreeSet<usize> = [0usize, 2, 3, 5, 6, 7].into_iter().collect();
    // top_k == 語彙長 は task 942 以前に sort_by がパニックした経路
    for (top_k, top_p) in [
        (None, None),
        (Some(vocab), None),
        (Some(1usize), None),
        (Some(vocab + 10), None),
        (None, Some(0.9f32)),
        (None, Some(1.0)),
    ] {
        let mut s = sampler(Some(1.0), top_k, top_p, Some(31));
        let seq = draws(&mut s, &logits, 300);
        assert_in_range(&seq, vocab);
        for t in seq {
            assert!(allowed.contains(&t), "NaN 添字 {} がサンプルされた", t);
        }
    }
    // greedy は NaN を無視して有限最大を選ぶ
    let mut g = sampler(Some(0.0), None, None, Some(0));
    assert_eq!(g.sample(&logits), 6);
    assert_eq!(argmax_first(&logits), 6);
}

#[test]
fn all_nan_logits_stay_in_vocab_without_panic() {
    let vocab = 5usize;
    let logits = vec![f32::NAN; vocab];
    let mut s = sampler(Some(1.0), None, None, Some(7));
    let seq = draws(&mut s, &logits, 20);
    assert_in_range(&seq, vocab);
    let mut g = sampler(Some(0.0), None, None, Some(7));
    assert!(g.sample(&logits) < vocab);
    // 全 NaN + top_k == 語彙長 でもパニックしない
    let mut k = sampler(Some(1.0), Some(vocab), None, Some(7));
    assert_in_range(&draws(&mut k, &logits, 20), vocab);
}

// ---------------------------------------------------------------------------
// 2. temperature
// ---------------------------------------------------------------------------

#[test]
fn temperature_zero_greedy_tie_breaks_to_lowest_index() {
    let mut s = sampler(Some(0.0), None, None, Some(5));
    assert_eq!(s.sample(&[1.0, 2.0, 2.0]), 1);
    assert_eq!(s.sample(&[2.0, 2.0, 1.0]), 0);
    assert_eq!(s.sample(&[-1.0, -1.0, -2.0]), 0);
    // 負 temperature も greedy 経路 (実装は `<= 0.0`)
    let mut neg = sampler(Some(-1.0), None, None, Some(5));
    assert_eq!(neg.sample(&[0.0, 1.0, 3.0]), 2);
}

#[test]
fn tiny_temperature_concentrates_on_argmax() {
    let logits = [0.0f32, 5.0, 4.9, -1.0];
    for temp in [1e-3f32, 1e-6, 1e-30] {
        let mut s = sampler(Some(temp), None, None, Some(3));
        let seq = draws(&mut s, &logits, 50);
        assert_in_range(&seq, logits.len());
        assert!(
            seq.iter().all(|&t| t == 1),
            "temp={} で argmax に集中しない",
            temp
        );
    }
}

#[test]
fn huge_temperature_stays_in_vocab() {
    let logits = [0.0f32, 5.0, 4.9, -1.0];
    for temp in [1e6f32, 1e30] {
        let mut s = sampler(Some(temp), None, None, Some(3));
        let seq = draws(&mut s, &logits, 200);
        assert_in_range(&seq, logits.len());
        // ほぼ一様: 最頻トークンに偏り切らない
        let distinct: std::collections::BTreeSet<_> = seq.iter().collect();
        assert!(distinct.len() > 1, "temp={} で 1 トークンしか出ない", temp);
    }
}

// ---------------------------------------------------------------------------
// 3. top-k / top-p の境界
// ---------------------------------------------------------------------------

#[test]
fn top_k_zero_behaves_as_one_and_picks_argmax() {
    let logits = [0.5f32, 3.0, -2.0, 1.0];
    for top_k in [0usize, 1] {
        let mut s = sampler(Some(1.0), Some(top_k), None, Some(17));
        let seq = draws(&mut s, &logits, 100);
        assert_in_range(&seq, logits.len());
        assert!(
            seq.iter().all(|&t| t == 1),
            "top_k={} が argmax を返さない",
            top_k
        );
    }
}

#[test]
fn top_k_above_vocab_size_is_clamped() {
    let vocab = 5usize;
    let logits = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    let mut s = sampler(Some(1.0), Some(vocab + 10), None, Some(19));
    let seq = draws(&mut s, &logits, 300);
    assert_in_range(&seq, vocab);
    let distinct: std::collections::BTreeSet<_> = seq.iter().collect();
    assert!(distinct.len() > 1, "クランプ後は全語彙が候補になるはず");
    // 唯一最大は支配的 (3.0 との差 1.0 でも出ることはある) — 範囲のみ固定
}

#[test]
fn top_p_zero_collapses_to_single_token() {
    let logits = [0.0f32, 2.0, 1.0, -1.0];
    for top_p in [0.0f32, 1e-6] {
        let mut s = sampler(Some(1.0), None, Some(top_p), Some(23));
        let seq = draws(&mut s, &logits, 100);
        assert_in_range(&seq, logits.len());
        assert!(
            seq.iter().all(|&t| t == 1),
            "top_p={} が先頭トークンに絞らない",
            top_p
        );
    }
}

#[test]
fn top_p_one_keeps_full_support_in_vocab() {
    let logits = [0.0f32, 2.0, 1.0, -1.0];
    let mut s = sampler(Some(1.0), None, Some(1.0), Some(29));
    let seq = draws(&mut s, &logits, 400);
    assert_in_range(&seq, logits.len());
    let distinct: std::collections::BTreeSet<_> = seq.iter().collect();
    assert!(distinct.len() > 1, "top_p=1.0 で全質量が残らない");
}

#[test]
fn top_p_boundary_above_large_subset_path_stays_in_vocab() {
    // 語彙 > TOP_P_SUBSET(2048) の部分集合経路とフォールバック経路の両方
    let vocab = 3000usize;
    let mut logits = vec![-5.0f32; vocab];
    logits[1234] = 10.0;
    logits[2000] = 9.5;
    for top_p in [0.0f32, 0.5, 1.0] {
        let mut s = sampler(Some(1.0), None, Some(top_p), Some(37));
        let seq = draws(&mut s, &logits, 60);
        assert_in_range(&seq, vocab);
        if top_p == 0.0 {
            assert!(
                seq.iter().all(|&t| t == 1234),
                "top_p=0 が最大トークンに絞らない"
            );
        }
    }
    // 裾質量が大きく cutoff が部分集合に届かないケース (フルパスへフォールバック)
    let flat = vec![0.0f32; vocab];
    let mut s = sampler(Some(1.0), None, Some(0.99), Some(41));
    assert_in_range(&draws(&mut s, &flat, 200), vocab);
}

// ---------------------------------------------------------------------------
// 4. repetition penalty
// ---------------------------------------------------------------------------

#[test]
fn repetition_penalty_suppresses_seen_and_keeps_unseen() {
    let mut logits = [2.0f32, 2.0, -1.0, 0.5];
    apply_repetition_penalty(&mut logits, &[0, 0, 2], 2.0);
    // 正 logit は除算、負 logit は乗算、未出は不変
    assert_eq!(logits[0], 1.0);
    assert_eq!(logits[1], 2.0);
    assert_eq!(logits[2], -2.0);
    assert_eq!(logits[3], 0.5);
    // greedy では未出の添字 1 が勝つ (既出 0 は抑えられる)
    let mut g = sampler(Some(0.0), None, None, Some(0));
    assert_eq!(g.sample(&logits), 1);
}

#[test]
fn repetition_penalty_is_bitwise_noop_at_one_and_ignores_oov() {
    let original = [1.5f32, -2.5, 0.0, 7.25];
    let mut a = original;
    apply_repetition_penalty(&mut a, &[0, 1, 2, 3], 1.0);
    assert_eq!(
        a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        original.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "penalty == 1.0 はビット完全 no-op"
    );
    // 語彙外 id は無視される
    let mut b = original;
    apply_repetition_penalty(&mut b, &[4, 99, u32::MAX], 2.0);
    assert_eq!(
        b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        original.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    // 重複は 1 回だけ適用
    let mut c = original;
    apply_repetition_penalty(&mut c, &[0, 0, 0], 2.0);
    assert_eq!(c[0], 1.5 / 2.0);
}

#[test]
fn anti_repetition_with_only_repetition_penalty_matches_public_helper() {
    let base = [2.0f32, 2.0, -1.0, 0.5];
    let mut via_anti = base;
    AntiRepetition {
        repetition_penalty: Some(2.0),
        ..Default::default()
    }
    .apply(&mut via_anti, &[0, 2]);
    let mut via_helper = base;
    apply_repetition_penalty(&mut via_helper, &[0, 2], 2.0);
    assert_eq!(via_anti, via_helper);
    // 全項目無効なら 1 bit も触らない
    let mut untouched = base;
    AntiRepetition::default().apply(&mut untouched, &[0, 1]);
    assert_eq!(
        untouched.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        base.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// 5. seed 決定論
// ---------------------------------------------------------------------------

#[test]
fn same_seed_reproduces_exact_sequence_across_all_modes() {
    let logits = [0.2f32, 1.4, -0.7, 2.2, 0.0, 0.9];
    for (temp, top_k, top_p) in [
        (1.0f32, None, None),
        (0.7, None, None),
        (0.7, Some(3usize), None),
        (0.7, None, Some(0.8f32)),
        (0.0, None, None),
    ] {
        let mut a = sampler(Some(temp), top_k, top_p, Some(12345));
        let mut b = sampler(Some(temp), top_k, top_p, Some(12345));
        let sa = draws(&mut a, &logits, 128);
        let sb = draws(&mut b, &logits, 128);
        assert_eq!(
            sa, sb,
            "同一 seed で列が割れた: temp={} top_k={:?} top_p={:?}",
            temp, top_k, top_p
        );
    }
}

#[test]
fn different_seeds_produce_varied_draws_on_flat_distribution() {
    let logits = [0.0f32; 8];
    let mut sequences = Vec::new();
    for seed in 0..6u64 {
        let mut s = sampler(Some(1.0), None, None, Some(seed));
        let seq = draws(&mut s, &logits, 64);
        assert_in_range(&seq, logits.len());
        let distinct: std::collections::BTreeSet<_> = seq.iter().copied().collect();
        assert!(
            distinct.len() > 1,
            "seed={} で平坦分布から 1 トークンしか出ない",
            seed
        );
        sequences.push(seq);
    }
    let unique: std::collections::BTreeSet<Vec<usize>> = sequences.iter().cloned().collect();
    assert!(
        unique.len() > 1,
        "異なる seed が同一列を返した (RNG が seed を無視している疑い)"
    );
}
