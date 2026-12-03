//! task 4174: MoE ルータの top-K 選択・重み再正規化・同値タイブレーク・
//! 非有限 logits・端の個数 (`k`) の不変条件。
//!
//! CPU のみ。`denno_engine::model::qwen4exp::router_audit` の公開面だけを通す
//! (GPU / 実モデルの重み / `.cu` / `.ptx` / `.cl` は触らない)。
//!
//! 見るもの:
//! 1. 512 expert の整列・逆順・疑似乱数 logits で、top-K の index が一意・
//!    範囲内・index 昇順で、重みが確率の降順に対応し、和が 1.0 (1e-5)。
//! 2. 全同値 / 重複最大値のタイブレークが繰り返し実行で決定的。
//! 3. `+1e30` / `-1e30` / `f32::MAX` / `f32::MIN` / `NaN` / `+Inf` / `-Inf` の
//!    logits でも重みは有限・非 NaN、index は範囲内、panic しない。
//! 4. `k == 1` / `k == n_experts` / `k > n_experts` / `k == 0` / 空スライスで
//!    panic も OOB もせず、選べる個数に丸める。
//! 5. mask (expert skip) は index 昇順を保ち、全 expert を落とさない。

use denno_engine::model::qwen4exp::router_audit::{
    renorm, sanitize_logits, softmax_rows, topk, topk_fast, topk_mask, topk_rows, topk_scan,
};

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

/// 決定的な合成値 (`[-0.5, 0.5)` 相当、プラットフォーム非依存)。
fn synth(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / 1.0e7 - 0.5
        })
        .collect()
}

/// 選択が「k 個・範囲内・重複なし・index 昇順」であること。
fn check_selection(sel: &[usize], n: usize, k: usize, ctx: &str) {
    assert_eq!(sel.len(), k, "{ctx}: 長さが k でない: {sel:?}");
    let mut seen = vec![false; n];
    for &e in sel {
        assert!(e < n, "{ctx}: index {e} が範囲外 (n={n})");
        assert!(!seen[e], "{ctx}: index {e} が重複: {sel:?}");
        seen[e] = true;
    }
    let mut sorted = sel.to_vec();
    sorted.sort_unstable();
    assert_eq!(sel, &sorted[..], "{ctx}: 出力が index 昇順でない: {sel:?}");
}

/// 重みが有限・非 NaN・非負で、和が 1.0 (1e-5)、`sum > 0` なら `probs[i]/sum`。
fn check_weights(probs: &[f32], sel: &[usize], w: &[f32], sum: f32, ctx: &str) {
    let total: f32 = w.iter().sum();
    assert!(
        (total - 1.0).abs() <= 1e-5,
        "{ctx}: 重みの和が 1 でない: {total}"
    );
    for (j, &x) in w.iter().enumerate() {
        assert!(x.is_finite(), "{ctx}: 重み[{j}] が非有限: {x}");
        assert!(!x.is_nan(), "{ctx}: 重み[{j}] が NaN");
        assert!(x >= -1e-6, "{ctx}: 重み[{j}] が負: {x}");
        if sum.is_finite() && sum > 0.0 {
            let expect = probs[sel[j]] / sum;
            assert!(
                (x - expect).abs() <= 1e-6,
                "{ctx}: 重み[{j}]={x} が probs[{}/sum={expect} と違う",
                sel[j]
            );
        }
    }
}

/// 重みを降順に並べたとき単調非増加であること (= 選択が確率上位 k 個)。
fn check_descending_weights(sel: &[usize], w: &[f32], ctx: &str) {
    let mut pairs: Vec<(f32, usize)> = sel.iter().enumerate().map(|(j, &i)| (w[j], i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    for j in 1..pairs.len() {
        assert!(
            pairs[j - 1].0 >= pairs[j].0,
            "{ctx}: 重みが降順でない: {:?}",
            pairs
        );
    }
}

/// 有限確率で、選んだ集合が「未選択の最大値以上」であること。
fn check_topk_set(probs: &[f32], sel: &[usize], ctx: &str) {
    let mut selected = vec![false; probs.len()];
    for &e in sel {
        selected[e] = true;
    }
    let mut unselected_max = f32::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if !selected[i] {
            unselected_max = unselected_max.max(p);
        }
    }
    if unselected_max == f32::NEG_INFINITY {
        return; // 全 expert を選んだ
    }
    let min_selected = sel.iter().map(|&i| probs[i]).fold(f32::INFINITY, f32::min);
    assert!(
        min_selected >= unselected_max,
        "{ctx}: 選択の最小 {min_selected} が未選択の最大 {unselected_max} 未満"
    );
}

// ---------------------------------------------------------------------------
// 1. 512 expert の整列・逆順・疑似乱数
// ---------------------------------------------------------------------------

#[test]
fn topk_512_sorted_reversed_random_invariants() {
    let n = 512usize;
    let patterns: Vec<(&str, Vec<f32>)> = vec![
        ("ascending", (0..n).map(|i| i as f32 * 0.01).collect()),
        ("reversed", (0..n).map(|i| (n - i) as f32 * 0.01).collect()),
        ("random", synth(n, 0x4174_0001)),
    ];
    for (name, logits) in patterns {
        let mut probs = logits.clone();
        softmax_rows(&mut probs, n, None);
        for &k in &[1usize, 8, 10, 64, 512] {
            let a = topk(&probs, k);
            let b = topk_fast(&probs, k);
            let c = topk_scan(&probs, k);
            check_selection(&a, n, k, &format!("{name}/nth k={k}"));
            check_selection(&b, n, k, &format!("{name}/fast k={k}"));
            check_selection(&c, n, k, &format!("{name}/scan k={k}"));
            assert_eq!(a, c, "{name} k={k}: nth と走査が違う");
            assert_eq!(b, c, "{name} k={k}: 挿入法と走査が違う");

            let mut w = vec![0f32; k];
            let sum = renorm(&probs, &a, &mut w);
            assert!(sum.is_finite() && sum > 0.0, "{name} k={k}: sum={sum}");
            check_weights(&probs, &a, &w, sum, &format!("{name} k={k}"));
            check_descending_weights(&a, &w, &format!("{name} k={k}"));
            check_topk_set(&probs, &a, &format!("{name} k={k}"));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 同値タイブレークの決定性
// ---------------------------------------------------------------------------

#[test]
fn tie_breaking_is_deterministic_across_repeated_runs() {
    let n = 512usize;
    // (a) 全同値: 最小 index から k 個。
    let mut probs = vec![0.0f32; n];
    softmax_rows(&mut probs, n, None);
    for &k in &[1usize, 10, 512] {
        let want: Vec<usize> = (0..k).collect();
        for run in 0..16 {
            assert_eq!(topk(&probs, k), want, "全同値 nth run={run} k={k}");
            assert_eq!(topk_fast(&probs, k), want, "全同値 fast run={run} k={k}");
            assert_eq!(topk_scan(&probs, k), want, "全同値 scan run={run} k={k}");
        }
    }

    // (b) 重複最大値: 最大値の 3 個 (7, 100, 300) が決定的に選ばれる。
    let mut logits = vec![1.0f32; n];
    for &i in &[7usize, 100, 300] {
        logits[i] = 5.0;
    }
    let mut probs = logits;
    softmax_rows(&mut probs, n, None);
    let want = vec![7usize, 100, 300];
    for run in 0..16 {
        assert_eq!(topk(&probs, 3), want, "重複最大 nth run={run}");
        assert_eq!(topk_fast(&probs, 3), want, "重複最大 fast run={run}");
        assert_eq!(topk_scan(&probs, 3), want, "重複最大 scan run={run}");
    }
    let mut w = vec![0f32; 3];
    let sum = renorm(&probs, &want, &mut w);
    check_weights(&probs, &want, &w, sum, "重複最大");
}

// ---------------------------------------------------------------------------
// 3. 極端値・非有限 logits
// ---------------------------------------------------------------------------

#[test]
fn extreme_and_nonfinite_logits_are_finite_and_bounded() {
    let n = 512usize;
    let mut extreme: Vec<f32> = (0..n)
        .map(|i| match i % 6 {
            0 => 1.0e30,
            1 => -1.0e30,
            2 => f32::MAX,
            3 => f32::MIN,
            4 => 0.0,
            _ => 1.0,
        })
        .collect();
    let mut nan_mix = vec![1.0f32; n];
    nan_mix[0] = f32::NAN;
    nan_mix[17] = f32::INFINITY;
    nan_mix[33] = f32::NEG_INFINITY;
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("extreme", std::mem::take(&mut extreme)),
        ("nan_mix", nan_mix),
        ("all_pos_inf", vec![f32::INFINITY; n]),
        ("all_neg_inf", vec![f32::NEG_INFINITY; n]),
        ("all_nan", vec![f32::NAN; n]),
        ("all_max", vec![f32::MAX; n]),
        ("all_min", vec![f32::MIN; n]),
    ];

    for (name, logits) in cases {
        for &k in &[1usize, 8, 512] {
            // 生 logits (sanitize 無し): softmax が壊れても選択・重みは有界。
            let mut probs = logits.clone();
            softmax_rows(&mut probs, n, None);
            let sel = topk(&probs, k);
            check_selection(&sel, n, k, &format!("{name}/raw k={k}"));
            assert_eq!(sel, topk_scan(&probs, k), "{name}/raw k={k}: 実装差");
            let mut w = vec![0f32; k];
            let sum = renorm(&probs, &sel, &mut w);
            check_weights(&probs, &sel, &w, sum, &format!("{name}/raw k={k}"));

            // sanitize 経由: 必ず有限の logits になり、重みも有限。
            let mut sane = logits.clone();
            sanitize_logits(&mut sane);
            assert!(
                sane.iter().all(|v| v.is_finite()),
                "{name}: sanitize 後に非有限が残った"
            );
            softmax_rows(&mut sane, n, None);
            let sel = topk(&sane, k);
            check_selection(&sel, n, k, &format!("{name}/sane k={k}"));
            let mut w = vec![0f32; k];
            let sum = renorm(&sane, &sel, &mut w);
            assert!(sum.is_finite() && sum > 0.0, "{name}/sane k={k}: sum={sum}");
            check_weights(&sane, &sel, &w, sum, &format!("{name}/sane k={k}"));
            check_topk_set(&sane, &sel, &format!("{name}/sane k={k}"));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 端の個数 (k == 0 / 1 / n / > n / 空スライス)
// ---------------------------------------------------------------------------

#[test]
fn edge_counts_are_bounded_without_panic() {
    let n = 512usize;
    let mut probs = synth(n, 0x4174_0002);
    softmax_rows(&mut probs, n, None);

    // k == 1: argmax (同値なし)。
    let sel = topk(&probs, 1);
    check_selection(&sel, n, 1, "k=1");

    // k == n: 全 expert を index 昇順。
    let sel = topk(&probs, n);
    assert_eq!(sel, (0..n).collect::<Vec<_>>(), "k=n は全 index");
    check_selection(&sel, n, n, "k=n");

    // k > n: n 個に丸める (panic しない)。
    for &k in &[n + 1, n + 5, 10_000] {
        let sel = topk(&probs, k);
        check_selection(&sel, n, n, &format!("k={k} clamp nth"));
        let sel = topk_fast(&probs, k);
        check_selection(&sel, n, n, &format!("k={k} clamp fast"));
        let sel = topk_scan(&probs, k);
        check_selection(&sel, n, n, &format!("k={k} clamp scan"));
    }

    // k == 0: 空。
    assert!(topk(&probs, 0).is_empty());
    assert!(topk_fast(&probs, 0).is_empty());
    assert!(topk_scan(&probs, 0).is_empty());
    assert!(topk_mask(&probs, 0, &[0u64; 8]).is_empty());

    // 空スライス: どの k でも空で panic しない。
    for &k in &[0usize, 1, 8, 512] {
        assert!(topk(&[], k).is_empty(), "空 nth k={k}");
        assert!(topk_fast(&[], k).is_empty(), "空 fast k={k}");
        assert!(topk_scan(&[], k).is_empty(), "空 scan k={k}");
        assert!(topk_mask(&[], k, &[0u64; 8]).is_empty(), "空 mask k={k}");
    }

    // バッチ行処理: 空 / k == 0 / k > ne / k == ne。
    let (s, w) = topk_rows(&[], 8, 4, None, false, None);
    assert!(s.is_empty() && w.is_empty(), "空 topk_rows");
    let (s, w) = topk_rows(&probs[..8], 8, 0, None, false, None);
    assert!(s.is_empty() && w.is_empty(), "k=0 topk_rows");
    let (s, _w) = topk_rows(&probs[..8], 8, 20, None, false, None);
    check_selection(&s, 8, 8, "k>ne topk_rows");
    let (s, _w) = topk_rows(&probs[..8], 8, 8, None, true, None);
    check_selection(&s, 8, 8, "k=ne topk_rows");

    // renorm は空選択でも panic しない (和 0、重みは空)。
    let sum = renorm(&probs, &[], &mut []);
    assert_eq!(sum, 0.0);
}

// ---------------------------------------------------------------------------
// 5. mask (expert skip) の順序と「全部落とさない」規則
// ---------------------------------------------------------------------------

#[test]
fn masked_selection_preserves_order_and_never_drops_all() {
    let n = 64usize;
    let mut probs = synth(n, 0x4174_0003);
    softmax_rows(&mut probs, n, None);

    // expert 0, 1, 2, 3 を無効化 (bit 1 = 無効)。残りは十分。
    let mask = [0b1111u64];
    let sel = topk_mask(&probs, 4, &mask);
    check_selection(&sel, n, 4, "masked");
    for &e in &sel {
        assert_eq!(mask[0] & (1u64 << e), 0, "無効 expert {e} が選ばれた");
    }
    let mut w = vec![0f32; 4];
    let sum = renorm(&probs, &sel, &mut w);
    check_weights(&probs, &sel, &w, sum, "masked");
    check_descending_weights(&sel, &w, "masked");

    // 全 expert 無効: 候補が k 未満なので mask 無視の選択へ落ちる
    // (「全部落とす」ことはしない)。結果は通常の top-k と一致。
    let all_masked = [u64::MAX; 1];
    let fallback = topk_mask(&probs, 4, &all_masked);
    check_selection(&fallback, n, 4, "all-masked fallback");
    assert_eq!(fallback, topk(&probs, 4), "全無効は mask 無しへ落ちる");

    // mask が短い (形の取り違え) でも panic せず通常選択へ落ちる。
    let short = [0u64; 1];
    let sel = topk_mask(&probs, 4, &short);
    check_selection(&sel, n, 4, "short mask");
}
