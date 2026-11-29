//! Sampler のフィルタ合成 (top-k x top-p) と極端しきい値・フォールバックの監査
//! (task 3077)。
//!
//! `src/sampler.rs` の公開 API だけで CPU 上で決定的に検証する。前提の確認:
//!
//! - `Sampler::new(temperature, top_k, top_p, seed)` に `min_p` / `typical_p` は
//!   **無い**。`min_p` は `spec_ngram::offer_draft` の draft 受理判定にのみ存在し、
//!   `typical_p` は server が JSON として受理するだけで sampler には渡らない
//!   (server 側の `top_k` も常に `None`)。したがって「Sampler のフィルタ合成」で
//!   実際に合成されるのは **top_k -> top_p -> カテゴリカル抽出** の 1 本だけで、
//!   本ファイルはその合成・極端値・フォールバック・正規化・順序を固定する。
//!
//! 監査で確認する不変条件:
//!
//! 1. 極端なしきい値 (top_p = 0 / 負 / 最小正値 / -inf、top_k = 0 / 1) は
//!    **必ず argmax 1 個に絞る**。全トークンを消して panic / NaN / 語彙外添字に
//!    なることはない (cutoff は常に >= 1)。
//! 2. 上側の極端値 (top_p = 1 / >1 / +inf / NaN) は**何も絞らない** (全 support)。
//! 3. top_k は値を降順・同点は添字昇順で切り、その部分集合に top_p がかかる
//!    (合成順序)。top_k = 語彙長 / usize::MAX は語彙長にクランプ。
//! 4. 確率は softmax で正規化され (和 = 1)、添字は値の降順に対応する。
//!    多数ドローで経験頻度が理論確率に一致することで確認する。
//! 5. 語彙 > 2048 の top_p は部分集合経路と、質量不足時のフルパス
//!    (旧実装) フォールバックの両方が語彙内・決定的に動く。
//! 6. 全パターンで同一 seed は同一列 (決定論)。

use denno_engine::sampler::{apply_no_repeat_ngram, Sampler};
use std::collections::BTreeSet;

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

fn distinct(seq: &[usize]) -> BTreeSet<usize> {
    seq.iter().copied().collect()
}

// ---------------------------------------------------------------------------
// 1. 下側の極端しきい値は argmax 1 個に絞る (全消ししない)
// ---------------------------------------------------------------------------

#[test]
fn extreme_low_top_p_collapses_to_argmax_without_panic() {
    let logits = [0.3f32, 4.0, 1.5, -2.0, 3.9];
    // 0 / 負 / 最小正値 / -inf はいずれも「上位 1 個だけ残す」。
    let want = argmax(&logits); // 1
    for top_p in [0.0f32, -0.0, -1.0, f32::MIN_POSITIVE, f32::NEG_INFINITY] {
        let mut s = sampler(Some(1.0), None, Some(top_p), Some(7));
        let seq = draws(&mut s, &logits, 128);
        assert_in_range(&seq, logits.len());
        assert!(
            seq.iter().all(|&t| t == want),
            "top_p={top_p} が argmax ({want}) に絞らない: {:?}",
            distinct(&seq)
        );
    }
}

#[test]
fn top_k_zero_and_one_collapse_to_argmax() {
    let logits = [0.3f32, 4.0, 1.5, -2.0, 3.9];
    let want = argmax(&logits);
    for top_k in [0usize, 1] {
        let mut s = sampler(Some(1.0), Some(top_k), None, Some(7));
        let seq = draws(&mut s, &logits, 128);
        assert_in_range(&seq, logits.len());
        assert!(
            seq.iter().all(|&t| t == want),
            "top_k={top_k} が argmax ({want}) に絞らない: {:?}",
            distinct(&seq)
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 上側の極端値は何も絞らない (全 support が残る)
// ---------------------------------------------------------------------------

#[test]
fn extreme_high_or_nan_top_p_keeps_full_support() {
    let logits = [0.0f32, 2.0, 1.0, -1.0];
    // p >= 1 は質量が足りず絞らない。NaN は `cum >= NaN` が常に偽なので
    // フィルタが一度も発火せず全 support が残る (無効化と同じ)。
    for top_p in [1.0f32, 1.5, 2.0, f32::INFINITY, f32::NAN] {
        let mut s = sampler(Some(1.0), None, Some(top_p), Some(29));
        let seq = draws(&mut s, &logits, 400);
        assert_in_range(&seq, logits.len());
        assert!(
            distinct(&seq).len() > 1,
            "top_p={top_p} で support が 1 個に潰れた: {:?}",
            distinct(&seq)
        );
    }
}

// ---------------------------------------------------------------------------
// 3. top_k -> top_p の合成順序
// ---------------------------------------------------------------------------

#[test]
fn top_k_truncates_then_top_p_narrows_within_the_k_set() {
    // 上位 2 個 (添字 0=5.0, 1=4.0) だけが top_k=2 の候補。
    // softmax は exp(0)=1 と exp(-1)=0.3679、正規化すると 0.7311 / 0.2689。
    let logits = [5.0f32, 4.0, 1.0, 0.0];

    // top_p を付けなければ上位 2 個が両方出る。
    let mut base = sampler(Some(1.0), Some(2), None, Some(3));
    let seq = draws(&mut base, &logits, 2000);
    assert_in_range(&seq, logits.len());
    let d = distinct(&seq);
    assert!(
        d.iter().all(|&t| t == 0 || t == 1),
        "top_k=2 で 3 位以下が出た: {:?}",
        d
    );
    assert!(
        d.contains(&0) && d.contains(&1),
        "上位 2 個が両方出ない: {:?}",
        d
    );

    // top_p=0.73 は先頭の累積 0.7311 で cutoff=1 -> argmax のみ。
    let mut tight = sampler(Some(1.0), Some(2), Some(0.73), Some(3));
    let seq = draws(&mut tight, &logits, 500);
    assert!(
        seq.iter().all(|&t| t == 0),
        "top_p=0.73 が nucleus を 1 個に絞らない: {:?}",
        distinct(&seq)
    );

    // top_p=0.74 は 2 個目まで残す (0.7311 < 0.74 <= 1.0)。
    let mut loose = sampler(Some(1.0), Some(2), Some(0.74), Some(3));
    let seq = draws(&mut loose, &logits, 2000);
    let d = distinct(&seq);
    assert!(
        d.contains(&0) && d.contains(&1),
        "top_p=0.74 で上位 2 個が残らない: {:?}",
        d
    );
}

#[test]
fn top_k_above_vocab_is_clamped_and_still_in_range() {
    let vocab = 5usize;
    let logits = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    for top_k in [vocab, vocab + 10, usize::MAX] {
        let mut s = sampler(Some(1.0), Some(top_k), None, Some(19));
        let seq = draws(&mut s, &logits, 300);
        assert_in_range(&seq, vocab);
        assert!(
            distinct(&seq).len() > 1,
            "top_k={top_k} のクランプ後に support が 1 個: {:?}",
            distinct(&seq)
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 順序: 同点は添字昇順 (値降順)
// ---------------------------------------------------------------------------

#[test]
fn tied_logits_break_by_lowest_index_for_top_k() {
    // 全同値。top_k=3 は添字 {0,1,2} を選ぶ (旧フル安定ソートと一致)。
    let vocab = 6usize;
    let logits = vec![2.5f32; vocab];
    let mut s = sampler(Some(1.0), Some(3), None, Some(11));
    let seq = draws(&mut s, &logits, 1000);
    assert_in_range(&seq, vocab);
    let d = distinct(&seq);
    assert!(
        d.iter().all(|&t| t <= 2),
        "同点で添字昇順に切れていない (3 以上が出た): {:?}",
        d
    );
    assert_eq!(d, [0usize, 1, 2].into_iter().collect::<BTreeSet<_>>());
}

// ---------------------------------------------------------------------------
// 5. 正規化 (和 = 1) と順序: 経験頻度が理論 softmax に一致
// ---------------------------------------------------------------------------

#[test]
fn empirical_frequencies_match_normalized_softmax() {
    // exp([0, ln2, ln3, ln4]) = [1,2,3,4] -> 正規化して [0.1,0.2,0.3,0.4]。
    let logits = [0.0f32, (2.0f32).ln(), (3.0f32).ln(), (4.0f32).ln()];
    let expected = [0.1f64, 0.2, 0.3, 0.4];
    let n = 40_000usize;
    let mut s = sampler(Some(1.0), None, None, Some(2024));
    let seq = draws(&mut s, &logits, n);
    assert_in_range(&seq, logits.len());

    let mut counts = [0usize; 4];
    for &t in &seq {
        counts[t] += 1;
    }
    let mut total = 0.0f64;
    for i in 0..4 {
        let f = counts[i] as f64 / n as f64;
        total += f;
        assert!(
            (f - expected[i]).abs() < 0.02,
            "添字 {i}: 経験頻度 {f:.4} が理論 {:.4} から外れた (counts={counts:?})",
            expected[i]
        );
    }
    // 頻度の和は 1 (すべてのドローがどれかの添字に落ちる = 語彙外なし)。
    assert!((total - 1.0).abs() < 1e-12, "頻度和が 1 でない: {total}");
}

// ---------------------------------------------------------------------------
// 5b. top_p の切り詰め後も確率は再正規化される (nucleus 内で和 = 1)
// ---------------------------------------------------------------------------

#[test]
fn top_p_truncation_renormalizes_nucleus_to_sum_one() {
    // 理論確率 [0.1,0.2,0.3,0.4] (添字 0..3)。値の降順は 3,2,1,0。
    // top_p=0.6 は 0.4 + 0.3 = 0.7 >= 0.6 で添字 {3,2} だけ残す。
    // 切り詰め後は 0.4/0.7 = 0.5714, 0.3/0.7 = 0.4286 に再正規化される。
    let logits = [0.0f32, (2.0f32).ln(), (3.0f32).ln(), (4.0f32).ln()];
    let n = 40_000usize;
    let mut s = sampler(Some(1.0), None, Some(0.6), Some(77));
    let seq = draws(&mut s, &logits, n);
    assert_in_range(&seq, logits.len());
    let d = distinct(&seq);
    assert_eq!(
        d,
        [2usize, 3].into_iter().collect::<BTreeSet<_>>(),
        "top_p=0.6 の nucleus が {{2,3}} でない: {:?}",
        d
    );
    let mut counts = [0usize; 4];
    for &t in &seq {
        counts[t] += 1;
    }
    let f3 = counts[3] as f64 / n as f64;
    let f2 = counts[2] as f64 / n as f64;
    assert!(
        (f3 - 0.4 / 0.7).abs() < 0.02,
        "添字 3 の再正規化頻度: {f3:.4}"
    );
    assert!(
        (f2 - 0.3 / 0.7).abs() < 0.02,
        "添字 2 の再正規化頻度: {f2:.4}"
    );
    assert!(
        (f3 + f2 - 1.0).abs() < 1e-12,
        "nucleus 内の頻度和が 1 でない: {}",
        f3 + f2
    );
}

// ---------------------------------------------------------------------------
// 6. 語彙 > 2048 の top_p: 部分集合経路とフルパスへのフォールバック
// ---------------------------------------------------------------------------

#[test]
fn large_vocab_top_p_subset_path_narrows_to_nucleus() {
    // 1 個だけ支配。top_p=0.5 は部分集合 (上位 2048) 内で cutoff=1 -> 支配トークン。
    let vocab = 3000usize;
    let mut logits = vec![-100.0f32; vocab];
    logits[1500] = 10.0;
    let mut s = sampler(Some(1.0), None, Some(0.5), Some(37));
    let seq = draws(&mut s, &logits, 200);
    assert_in_range(&seq, vocab);
    assert!(
        seq.iter().all(|&t| t == 1500),
        "部分集合経路が支配トークンに絞らない: {:?}",
        distinct(&seq)
    );
}

#[test]
fn large_vocab_flat_top_p_falls_back_to_full_vocab() {
    // 全同値 + top_p≈1。部分集合 2048 個では質量が足りず旧フルパスへ落ちるので、
    // 2048 より後ろの添字も出る (= 部分集合で切られていない証拠)。
    let vocab = 3000usize;
    let logits = vec![0.0f32; vocab];
    let mut s = sampler(Some(1.0), None, Some(0.999999), Some(41));
    let seq = draws(&mut s, &logits, 3000);
    assert_in_range(&seq, vocab);
    assert!(
        seq.iter().any(|&t| t >= 2048),
        "フルパスへフォールバックせず 2048 以降が出ない: max={:?}",
        seq.iter().max()
    );
    // 決定的 (同一 seed で同一列)。
    let mut s2 = sampler(Some(1.0), None, Some(0.999999), Some(41));
    assert_eq!(seq, draws(&mut s2, &logits, 3000));
}

// ---------------------------------------------------------------------------
// 7. 他フィルタ (-inf マスク) との合成でも全消ししない
// ---------------------------------------------------------------------------

#[test]
fn ngram_mask_then_top_p_stays_on_survivors() {
    // no_repeat_ngram で添字 2 の続きを禁止した後、top_p=0 で argmax に絞る。
    // 禁止トークンは選ばれず、残った中で最大のものが選ばれる。
    let base = [1.0f32, 3.0, 5.0, 0.0];
    let mut logits = base;
    // n=2: 文脈末尾 1 個 = [1]。位置 0 の次は 2 なので添字 2 の続きを禁止する。
    let ctx = [1u32, 2, 1];
    apply_no_repeat_ngram(&mut logits, &ctx, 2);
    assert_eq!(
        logits[2],
        f32::NEG_INFINITY,
        "ngram が添字 2 を禁止していない"
    );
    let want = argmax(&logits); // 1 (3.0)

    let mut s = sampler(Some(1.0), None, Some(0.0), Some(5));
    let seq = draws(&mut s, &logits, 200);
    assert_in_range(&seq, logits.len());
    assert!(
        seq.iter().all(|&t| t == want),
        "ngram マスク + top_p=0 が残存 argmax ({want}) に絞らない: {:?}",
        distinct(&seq)
    );
    assert!(!distinct(&seq).contains(&2), "禁止トークンが選ばれた");
}

// ---------------------------------------------------------------------------
// 8. 広い掃引: どの組み合わせでも語彙内・panic なし・決定論
// ---------------------------------------------------------------------------

#[test]
fn filter_combination_sweep_is_in_range_and_deterministic() {
    let logits_sets: [Vec<f32>; 4] = [
        vec![0.5, 3.0, -2.0, 1.0, 3.0],
        vec![0.0; 8],
        vec![1e30, -1e30, 0.0, 5.0, -5.0],
        vec![2.0, 2.0, 2.0, 2.0],
    ];
    let top_ks = [
        None,
        Some(0usize),
        Some(1),
        Some(2),
        Some(5),
        Some(6),
        Some(100),
        Some(usize::MAX),
    ];
    let top_ps = [
        None,
        Some(0.0f32),
        Some(-1.0),
        Some(1e-9),
        Some(0.5),
        Some(0.9),
        Some(1.0),
        Some(2.0),
        Some(f32::INFINITY),
        Some(f32::NAN),
    ];
    for (si, logits) in logits_sets.iter().enumerate() {
        for &top_k in &top_ks {
            for &top_p in &top_ps {
                let mut a = sampler(Some(0.8), top_k, top_p, Some(99));
                let mut b = sampler(Some(0.8), top_k, top_p, Some(99));
                let sa = draws(&mut a, logits, 32);
                let sb = draws(&mut b, logits, 32);
                assert_in_range(&sa, logits.len());
                assert_eq!(sa, sb, "非決定: set={si} top_k={top_k:?} top_p={top_p:?}");
            }
        }
    }
}

#[test]
fn greedy_ignores_filters_and_returns_argmax() {
    // temperature=0 は top_k / top_p より前に確定する (greedy 経路)。
    let logits = [0.3f32, 4.0, 1.5, -2.0];
    let want = argmax(&logits);
    for (top_k, top_p) in [
        (None, None),
        (Some(0usize), Some(0.0f32)),
        (Some(2), Some(0.9)),
        (Some(3), Some(1.0)),
    ] {
        let mut s = sampler(Some(0.0), top_k, top_p, Some(1));
        let seq = draws(&mut s, &logits, 16);
        assert!(
            seq.iter().all(|&t| t == want),
            "greedy が argmax を返さない: top_k={top_k:?} top_p={top_p:?} -> {:?}",
            distinct(&seq)
        );
    }
}
