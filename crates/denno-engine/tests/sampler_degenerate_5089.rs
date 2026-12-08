//! task 5089: 退化 logits (全 NaN / 全 -inf) の fail-closed 回帰テスト。
//!
//! 監査で見つけた穴: 全要素が NaN / -inf のとき softmax の総和が NaN のまま
//! 残り、累積走査が一度も成立せず **末尾の添字** が返っていた。P942 の契約
//! 「NaN はサンプルされない」が全 NaN 入力でだけ破れていた。
//!
//! 修正後の契約 (全モード共通):
//! - 有効な質量が無い (全 NaN / 全 -inf) → greedy と同じ先頭添字 0 に倒す
//!   (決定論・範囲内・seed 非依存)。
//! - 有限 logits / 有限最大が存在する混合入力の挙動は不変。
//!
//! CPU のみ・外部モデル無し。

use denno_engine::sampler::{argmax_first, Sampler};

fn sampler(t: Option<f32>, k: Option<usize>, p: Option<f32>, seed: u64) -> Sampler {
    Sampler::new(t, k, p, Some(seed))
}

/// 全モード (greedy / plain / top-k / top-p / top-k+top-p)。
fn modes() -> Vec<(Option<f32>, Option<usize>, Option<f32>)> {
    vec![
        (Some(0.0), None, None),
        (Some(1.0), None, None),
        (Some(0.7), Some(8), None),
        (Some(0.9), None, Some(0.95)),
        (Some(0.8), Some(16), Some(0.9)),
    ]
}

#[test]
fn all_nan_logits_fail_closed_to_index_zero_in_every_mode() {
    for (t, k, p) in modes() {
        for seed in [0u64, 1, 42, u64::MAX] {
            let mut s = sampler(t, k, p, seed);
            let logits = vec![f32::NAN; 9];
            for _ in 0..16 {
                assert_eq!(
                    s.sample(&logits),
                    0,
                    "全 NaN が先頭添字に倒れない: t={t:?} k={k:?} p={p:?} seed={seed}"
                );
            }
        }
    }
}

#[test]
fn all_neg_inf_logits_fail_closed_to_index_zero_in_every_mode() {
    for (t, k, p) in modes() {
        for seed in [0u64, 7, 123] {
            let mut s = sampler(t, k, p, seed);
            let logits = vec![f32::NEG_INFINITY; 11];
            for _ in 0..16 {
                assert_eq!(
                    s.sample(&logits),
                    0,
                    "全 -inf が先頭添字に倒れない: t={t:?} k={k:?} p={p:?} seed={seed}"
                );
            }
        }
    }
}

#[test]
fn degenerate_choice_is_seed_independent_and_matches_greedy() {
    let logits = vec![f32::NAN; 5];
    let greedy = {
        let mut g = sampler(Some(0.0), None, None, 99);
        g.sample(&logits)
    };
    assert_eq!(greedy, 0);
    assert_eq!(argmax_first(&logits), 0, "greedy の argmax は 0");
    for seed in [3u64, 5, 8, 13] {
        let mut s = sampler(Some(1.0), None, None, seed);
        assert_eq!(
            s.sample(&logits),
            greedy,
            "seed={seed} で greedy と食い違う"
        );
    }
}

#[test]
fn top_p_subset_path_with_all_nan_fails_closed() {
    // 語彙 > TOP_P_SUBSET (2048) は部分集合 → 境界でフルパスへ落ちる経路。
    let logits = vec![f32::NAN; 4096];
    for seed in [0u64, 2, 21] {
        let mut s = sampler(Some(1.0), None, Some(1.0), seed);
        for _ in 0..8 {
            assert_eq!(s.sample(&logits), 0, "top-p 部分集合経路が 0 に倒れない");
        }
    }
}

#[test]
fn finite_mixed_nan_still_never_selects_nan() {
    // 有限最大 (index 4) が存在する混合入力は従来どおり最大に収束し NaN を選ばない。
    let logits = vec![f32::NAN, f32::NEG_INFINITY, 0.0, f32::NAN, 200.0, -1.0];
    for (t, k, p) in modes() {
        if matches!(t, Some(v) if !(v > 0.0)) {
            continue; // greedy は下で個別に確認
        }
        let mut s = sampler(t, k, p, 31);
        for _ in 0..32 {
            let i = s.sample(&logits);
            assert_eq!(i, 4, "有限最大が勝たない: t={t:?} k={k:?} p={p:?} got {i}");
        }
    }
    let mut g = sampler(Some(0.0), None, None, 1);
    assert_eq!(g.sample(&logits), 4);
}

#[test]
fn singleton_and_empty_vocab_are_safe_after_fix() {
    for (t, k, p) in modes() {
        let mut s = sampler(t, k, p, 5);
        assert_eq!(s.sample(&[]), 0);
        for x in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.0, -1.0] {
            assert_eq!(s.sample(&[x]), 0, "語彙 1 logit {x} は 0");
        }
    }
}
