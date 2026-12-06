//! task 4474: MoE ルータの softmax / top-k タイブレーク / 非有限 logits /
//! 容量境界の監査 (CPU のみ・ネットワーク無し・決定論的)。
//!
//! 通す公開面は `denno_engine::model::qwen4exp::router_audit` (選択規則の
//! 本番経路と参照実装) と `denno_engine::model::moe::moe_ffn` (参照 FFN)。
//! GPU / 実モデルの重みには触らない。
//!
//! 見るもの:
//! 1. 全 0 / 全同値 / 狭義降順 / 敵対的な同値パターンで top-k の選択が
//!    「範囲内・重複なし・index 昇順」で決定的であること。
//! 2. `±1e30` / `f32::MAX` / サブノーマル / `NaN` / `±Inf` の logits で
//!    softmax 後の確率と再正規化後の重みが有限・有界で、panic しないこと。
//! 3. `top_k = 0/1/n/n 超`、`n_experts = 0/1/256/512`、空バッチで
//!    選択層が panic せず `min(k, n)` 個を返すこと。
//!
//! 期待値はこのファイル内の独立参照実装 (softmax / 走査 top-k / 再正規化) で
//! 作り、実装の関数を呼んで自分自身と比較しない (決定性の比較だけは
//! 同一実装の繰り返し呼び出し同士で行う)。

use denno_engine::model::moe::{moe_ffn, MoeParams};
use denno_engine::model::qwen4exp::router_audit::{
    renorm, sanitize_logits, softmax_rows, topk, topk_fast, topk_mask, topk_rows, topk_scan,
};

// ---------------------------------------------------------------------------
// 独立参照実装
// ---------------------------------------------------------------------------

/// 仕様の softmax (最大値減算 → exp → 総和で除算)。全要素 `-inf` は一様。
fn softmax_ref(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY && x.iter().all(|v| *v == f32::NEG_INFINITY) {
        return vec![1.0f32 / x.len() as f32; x.len()];
    }
    let mut p: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let mut sum = 0.0f32;
    for v in p.iter() {
        sum += *v;
    }
    if sum > 0.0 {
        for v in p.iter_mut() {
            *v /= sum;
        }
    }
    p
}

/// 走査による top-k (値の降順・同値は小さい index・出力は index 昇順)。
fn topk_ref(probs: &[f32], k: usize) -> Vec<usize> {
    let n = probs.len();
    let kk = k.min(n);
    let mut used = vec![false; n];
    let mut sel = Vec::with_capacity(kk);
    for _ in 0..kk {
        let mut best: Option<usize> = None;
        for i in 0..n {
            if used[i] {
                continue;
            }
            match best {
                None => best = Some(i),
                Some(b) => {
                    if probs[i] > probs[b] {
                        best = Some(i);
                    }
                }
            }
        }
        let b = best.expect("k <= n");
        used[b] = true;
        sel.push(b);
    }
    sel.sort_unstable();
    sel
}

/// 再正規化 (選択 index 昇順の逐次和)。和が非有限 / 0 なら一様 1/k。
fn renorm_ref(pr: &[f32], sel: &[usize]) -> Vec<f32> {
    let mut sum = 0.0f32;
    for &i in sel {
        sum += pr[i];
    }
    if sum.is_finite() && sum > 0.0 {
        sel.iter().map(|&i| pr[i] / sum).collect()
    } else {
        let u = 1.0f32 / sel.len().max(1) as f32;
        vec![u; sel.len()]
    }
}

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

// ---------------------------------------------------------------------------
// 検査ヘルパ
// ---------------------------------------------------------------------------

/// 選択が「k 個・範囲内・重複なし・index 昇順」であること。
fn assert_valid_selection(sel: &[usize], n: usize, k: usize, ctx: &str) {
    assert_eq!(sel.len(), k, "{ctx}: 長さが k でない: {sel:?}");
    let mut seen = vec![false; n];
    for &e in sel {
        assert!(e < n, "{ctx}: index {e} が範囲外 (n={n})");
        assert!(!seen[e], "{ctx}: index {e} が重複: {sel:?}");
        seen[e] = true;
    }
    let mut sorted = sel.to_vec();
    sorted.sort_unstable();
    assert_eq!(sel, &sorted[..], "{ctx}: index 昇順でない: {sel:?}");
}

/// 重みが有限・非負・1 以下で、和が 1 (f32 の丸め内) であること。
fn assert_bounded_weights(w: &[f32], ctx: &str) {
    for (i, v) in w.iter().enumerate() {
        assert!(v.is_finite(), "{ctx}: 重み[{i}] が非有限: {v}");
        assert!(*v >= 0.0, "{ctx}: 重み[{i}] が負: {v}");
        assert!(*v <= 1.0, "{ctx}: 重み[{i}] が 1 超: {v}");
    }
    let total: f32 = w.iter().sum();
    assert!(
        (total - 1.0).abs() <= 4.0 * f32::EPSILON,
        "{ctx}: 重みの和が 1 でない: {total}"
    );
}

/// 4 実装 (nth / 挿入法 / 走査 / mask 無し) が同じ選択を返すこと。
fn assert_all_selectors_agree(probs: &[f32], k: usize, ctx: &str) {
    let n = probs.len();
    let kk = k.min(n);
    let want = topk_ref(probs, kk);
    let a = topk(probs, k);
    let b = topk_fast(probs, k);
    let c = topk_scan(probs, k);
    let bits = 8 * n.div_ceil(64);
    let mask = vec![0u64; bits];
    let d = topk_mask(probs, k, &mask);
    assert_valid_selection(&a, n, kk, &format!("{ctx}/nth"));
    assert_valid_selection(&b, n, kk, &format!("{ctx}/fast"));
    assert_valid_selection(&c, n, kk, &format!("{ctx}/scan"));
    assert_valid_selection(&d, n, kk, &format!("{ctx}/mask"));
    assert_eq!(a, want, "{ctx}: nth が参照と違う");
    assert_eq!(b, want, "{ctx}: 挿入法が参照と違う");
    assert_eq!(c, want, "{ctx}: 走査が参照と違う");
    assert_eq!(d, want, "{ctx}: mask 版が参照と違う");
}

// ---------------------------------------------------------------------------
// 1. 同値タイブレーク / 決定性
// ---------------------------------------------------------------------------

/// 全 0 logits は一様分布になり、どの k でも小さい index から選ばれる。
#[test]
fn all_zero_logits_pick_lowest_indices_deterministically() {
    for &n in &[1usize, 2, 7, 256, 512] {
        let logits = vec![0.0f32; n];
        let probs = softmax_ref(&logits);
        assert!(
            probs
                .iter()
                .all(|v| (*v - 1.0 / n as f32).abs() <= f32::EPSILON),
            "n={n}: 全 0 logits が一様でない"
        );
        for &k in &[1usize, 2, 8, 10, n] {
            if k > n {
                continue;
            }
            let want: Vec<usize> = (0..k).collect();
            assert_all_selectors_agree(&probs, k, &format!("zero n={n} k={k}"));
            assert_eq!(topk(&probs, k), want, "zero n={n} k={k}");
            // 繰り返し呼び出しで選択が動かない (決定性)。
            for _ in 0..3 {
                assert_eq!(topk(&probs, k), want, "zero 反復 n={n} k={k}");
                assert_eq!(topk_fast(&probs, k), want, "zero 反復 fast n={n} k={k}");
            }
        }
    }
}

/// 全同値 logits (`±0.0` / 正負 / 巨大値 / サブノーマル) でも小さい index が勝つ。
#[test]
fn all_equal_logits_tie_break_to_lowest_indices() {
    for &n in &[1usize, 2, 7, 256, 512] {
        for &v in &[
            0.0f32,
            -0.0,
            1.25,
            -3.5,
            1.0e30,
            -1.0e30,
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1), // 最小サブノーマル
        ] {
            let logits = vec![v; n];
            let probs = softmax_ref(&logits);
            for &k in &[1usize, 2, 8, 10, n] {
                if k > n {
                    continue;
                }
                let want: Vec<usize> = (0..k).collect();
                let ctx = format!("equal v={v} n={n} k={k}");
                assert_all_selectors_agree(&probs, k, &ctx);
                assert_eq!(topk(&probs, k), want, "{ctx}");
            }
        }
    }
    // `+0.0` と `-0.0` が混在しても比較では同値 → 小さい index が勝つ。
    let probs = [-0.0f32, 0.0, 0.0, -0.0, 0.0];
    for sel in [
        topk(&probs, 3),
        topk_fast(&probs, 3),
        topk_scan(&probs, 3),
        topk_ref(&probs, 3),
    ] {
        assert_eq!(sel, vec![0, 1, 2]);
    }
}

/// 狭義降順 logits は index 0 から順に選ばれる (softmax の単調性)。
#[test]
fn strictly_descending_logits_select_in_order() {
    for &n in &[1usize, 2, 8, 256, 512] {
        let logits: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
        let probs = softmax_ref(&logits);
        for &k in &[1usize, 2, 8, 10, n] {
            if k > n {
                continue;
            }
            let want: Vec<usize> = (0..k).collect();
            assert_all_selectors_agree(&probs, k, &format!("desc n={n} k={k}"));
            assert_eq!(topk(&probs, k), want, "desc n={n} k={k}");
        }
    }
}

/// 同値の塊が k 番目の境界に来る敵対パターンでも規則が崩れない。
#[test]
fn adversarial_tie_groups_at_selection_boundary() {
    // [5,5,5,5,1] の top-2 は {0,1}。
    let probs = [5.0f32, 5.0, 5.0, 5.0, 1.0];
    for k in 1..=4 {
        assert_all_selectors_agree(&probs, k, &format!("boundary k={k}"));
        assert_eq!(topk(&probs, k), (0..k).collect::<Vec<_>>());
    }
    // [1,2,2,2,2]: 同値の塊は index 1..5、k=3 なら {1,2,3}。
    let probs = [1.0f32, 2.0, 2.0, 2.0, 2.0];
    assert_eq!(topk(&probs, 3), vec![1, 2, 3]);
    assert_eq!(topk(&probs, 4), vec![1, 2, 3, 4]);
    assert_eq!(topk(&probs, 5), vec![0, 1, 2, 3, 4]);

    // 512 expert で 4 値の周期的な同値 (k が塊の途中に落ちる)。
    let n = 512usize;
    let probs: Vec<f32> = (0..n).map(|i| (i % 4) as f32).collect();
    for &k in &[1usize, 2, 3, 8, 10, 64, 511, 512] {
        assert_all_selectors_agree(&probs, k, &format!("periodic k={k}"));
        // 値 3 の index (3,7,11,...) が最上位。
        let mut want: Vec<usize> = (0..n).filter(|i| i % 4 == 3).collect();
        if k <= want.len() {
            want.truncate(k);
            assert_eq!(topk(&probs, k), want, "periodic k={k}");
        }
    }
}

/// mask 付きでも「許可された中で小さい index」が勝ち、無効 expert は選ばれない。
#[test]
fn masked_ties_pick_lowest_allowed_and_skip_disabled() {
    let n = 16usize;
    let probs = vec![0.5f32; n];
    let mask = [0b0001_0011u64]; // expert 0,1,4 を無効
    let sel = topk_mask(&probs, 5, &mask);
    assert_valid_selection(&sel, n, 5, "masked ties");
    assert_eq!(sel, vec![2, 3, 5, 6, 7]);
    for &e in &sel {
        assert_eq!(mask[0] & (1u64 << e), 0, "無効 expert {e} が選ばれた");
    }
    // 残りが k 未満なら mask 無視へ落ちる (panic しない)。
    let almost_all = [!0u64 & !(1u64 << 15)];
    assert_eq!(topk_mask(&probs, 2, &almost_all), vec![0, 1]);
}

// ---------------------------------------------------------------------------
// 2. 極端値 / 非有限 logits の数値安定性
// ---------------------------------------------------------------------------

/// `±1e30` / `f32::MAX` / サブノーマルでも softmax と重みが有限・有界。
#[test]
fn extreme_magnitude_logits_stay_bounded() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all 1e30", vec![1.0e30f32; 8]),
        ("all -1e30", vec![-1.0e30f32; 8]),
        ("all MAX", vec![f32::MAX; 8]),
        ("all MIN", vec![f32::MIN; 8]),
        (
            "mixed huge",
            vec![
                1.0e30,
                -1.0e30,
                0.0,
                f32::MAX,
                f32::MIN,
                3.0,
                f32::from_bits(1),
                -f32::from_bits(1),
            ],
        ),
        ("subnormal", vec![f32::from_bits(1); 8]),
        (
            "subnormal mix",
            vec![
                f32::from_bits(1),
                f32::from_bits(2),
                0.0,
                -0.0,
                1.0e-38,
                -1.0e-38,
                1.0,
                -1.0,
            ],
        ),
    ];
    for (label, logits) in cases {
        let n = logits.len();
        let mut probs = logits.clone();
        softmax_rows(&mut probs, n, None);
        for (i, v) in probs.iter().enumerate() {
            assert!(v.is_finite(), "{label}: probs[{i}] が非有限: {v}");
            assert!((0.0..=1.0).contains(v), "{label}: probs[{i}] が範囲外: {v}");
        }
        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() <= 1.0e-5,
            "{label}: softmax の和が 1 でない: {sum}"
        );
        for &k in &[1usize, 2, n] {
            let sel = topk(&probs, k);
            assert_valid_selection(&sel, n, k, label);
            let mut w = vec![0.0f32; k];
            renorm(&probs, &sel, &mut w);
            assert_bounded_weights(&w, label);
            // 独立参照 (選択 index 昇順の逐次和) とビット一致。
            let want = renorm_ref(&probs, &sel);
            for (i, (g, e)) in w.iter().zip(want.iter()).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "{label}: 重み[{i}] が参照と違う");
            }
        }
    }
    // 確率が f32::MAX で並ぶと和が inf → 一様フォールバック (NaN を出さない)。
    let probs = [f32::MAX; 8];
    let sel = topk(&probs, 8);
    let mut w = vec![0.0f32; 8];
    let sum = renorm(&probs, &sel, &mut w);
    assert!(sum.is_infinite(), "前提: 和が inf になる形");
    assert_bounded_weights(&w, "MAX probs renorm");
    for v in &w {
        assert_eq!(v.to_bits(), 0.125f32.to_bits(), "一様 1/8 でない: {v}");
    }
}

/// `NaN` / `+Inf` / `-Inf` を含む logits で panic せず、重みが有限に収まる。
#[test]
fn nonfinite_logits_never_produce_nan_weights() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        (
            "nan head",
            vec![f32::NAN, 1.0, 0.5, 0.25, 0.0, -1.0, 0.0, 0.5],
        ),
        (
            "nan tail",
            vec![1.0, 0.5, 0.25, 0.0, -1.0, 0.0, 0.5, f32::NAN],
        ),
        (
            "inf mix",
            vec![
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0,
                2.0,
                0.0,
                f32::INFINITY,
                -1.0,
                0.5,
            ],
        ),
        ("all +inf", vec![f32::INFINITY; 8]),
        ("all -inf", vec![f32::NEG_INFINITY; 8]),
        ("all nan", vec![f32::NAN; 8]),
    ];
    for (label, raw) in cases {
        let n = raw.len();
        // (a) 未サニタイズでも選択は panic せず、再正規化は一様へ落ちる。
        let mut probs = raw.clone();
        softmax_rows(&mut probs, n, None);
        for &k in &[1usize, 2, 3, n] {
            let sel = topk(&probs, k);
            assert_valid_selection(&sel, n, k, &format!("{label}/raw"));
            assert_eq!(sel, topk_scan(&probs, k), "{label}: NaN 経路が走査版と違う");
            let mut w = vec![0.0f32; k];
            renorm(&probs, &sel, &mut w);
            assert_bounded_weights(&w, &format!("{label}/raw k={k}"));
        }
        // (b) 本番契約どおり sanitize してから通すと全て有限。
        let mut fixed = raw.clone();
        let changed = sanitize_logits(&mut fixed);
        assert!(
            fixed.iter().all(|v| v.is_finite()),
            "{label}: sanitize 後が非有限"
        );
        assert!(changed > 0, "{label}: 置換数が 0");
        let mut probs = fixed;
        softmax_rows(&mut probs, n, None);
        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() <= 1.0e-5,
            "{label}: sanitize 後の和 {sum}"
        );
        for &k in &[1usize, 2, 3, n] {
            let sel = topk(&probs, k);
            assert_valid_selection(&sel, n, k, &format!("{label}/fixed"));
            let mut w = vec![0.0f32; k];
            renorm(&probs, &sel, &mut w);
            assert_bounded_weights(&w, &format!("{label}/fixed k={k}"));
        }
    }
}

/// `moe_ffn` は非有限 / 極端なルータ logits でも有限の出力を返す (参照 FFN)。
#[test]
fn moe_ffn_nonfinite_and_extreme_logits_are_finite() {
    for (label, logits) in [
        (
            "nonfinite",
            vec![f32::NAN, 0.0, f32::INFINITY, f32::NEG_INFINITY],
        ),
        ("huge", vec![1.0e30, -1.0e30, f32::MAX, f32::MIN]),
        ("equal huge", vec![1.0e30; 4]),
        ("equal zero", vec![0.0f32; 4]),
    ] {
        let out = run_moe_with_logits(&logits, 2, true);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{label}: 出力が非有限: {out:?}"
        );
        // 同一入力の再実行はビット一致 (決定性)。
        let again = run_moe_with_logits(&logits, 2, true);
        for (i, (a, b)) in out.iter().zip(again.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}: out[{i}] が再実行で変化");
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 容量 / 構成の境界
// ---------------------------------------------------------------------------

/// `top_k = 0/1/n/n 超` と `n_experts = 0/1` で選択層が panic しない。
#[test]
fn zero_and_oversized_top_k_are_clamped() {
    // k = 0 は空。
    for probs in [vec![0.5f32, 0.5], synth(16, 0x4474_0001), vec![]] {
        let n = probs.len();
        assert!(topk(&probs, 0).is_empty(), "nth k=0");
        assert!(topk_fast(&probs, 0).is_empty(), "fast k=0");
        assert!(topk_scan(&probs, 0).is_empty(), "scan k=0");
        assert!(topk_mask(&probs, 0, &[0u64; 8]).is_empty(), "mask k=0");
        // k = 1 は argmax (同値は最小 index)。
        if n > 0 {
            let sel = topk(&probs, 1);
            assert_valid_selection(&sel, n, 1, "k=1");
            assert_eq!(sel, topk_ref(&probs, 1));
        }
        // k > n は n 個に丸める (全 expert を 1 回ずつ)。
        let sel = topk(&probs, n + 5);
        assert_valid_selection(&sel, n, n, "k>n");
        assert_eq!(sel, (0..n).collect::<Vec<_>>(), "k>n は全 expert");
    }
    // n_experts = 0: どの入口も空を返し、panic しない。
    assert!(topk(&[], 0).is_empty());
    assert!(topk(&[], 1).is_empty());
    assert!(topk(&[], 8).is_empty());
    assert!(topk_fast(&[], 8).is_empty());
    assert!(topk_scan(&[], 8).is_empty());
    assert!(topk_mask(&[], 8, &[0u64; 1]).is_empty());
    let mut empty_w: Vec<f32> = Vec::new();
    assert_eq!(renorm(&[], &[], &mut empty_w), 0.0);
    assert!(empty_w.is_empty());
    // n_experts = 1: 常に expert 0 だけ。
    for &k in &[1usize, 2, 8] {
        assert_eq!(topk(&[0.75f32], k), vec![0], "n=1 k={k}");
        assert_eq!(topk_fast(&[0.75f32], k), vec![0], "n=1 fast k={k}");
        assert_eq!(topk_scan(&[0.75f32], k), vec![0], "n=1 scan k={k}");
    }
}

/// `n_experts = 0` と空バッチで行処理が panic しない (task 4474 の回帰)。
#[test]
fn zero_experts_and_empty_batch_rows_do_not_panic() {
    // 空スライス: ne が 0 でも 8 でも何もしない。
    for ne in [0usize, 1, 8] {
        for block in [None, Some(1), Some(4)] {
            let mut buf: Vec<f32> = Vec::new();
            softmax_rows(&mut buf, ne, block);
            assert!(buf.is_empty());
        }
    }
    // ne = 0 で非空バッファ: expert が無いので書き換えない (par の 0 チャンク panic 回帰)。
    let mut buf = vec![0.5f32, 0.25, -1.0];
    let before = buf.clone();
    for block in [None, Some(1), Some(4)] {
        softmax_rows(&mut buf, 0, block);
        assert_eq!(
            buf, before,
            "ne=0 でバッファが書き換わった (block={block:?})"
        );
    }
    // 空バッチ (nt = 0) の top-k。
    for ne in [0usize, 1, 8, 512] {
        for &k in &[0usize, 1, 8] {
            for fast in [false, true] {
                for block in [None, Some(2)] {
                    let (sels, w) = topk_rows(&[], ne, k, block, fast, None);
                    assert!(sels.is_empty(), "空バッチ ne={ne} k={k} で選択が出た");
                    assert!(w.is_empty(), "空バッチ ne={ne} k={k} で重みが出た");
                }
            }
        }
    }
    // ne = 0 で非空バッファ: 行が作れないので空。
    let probs = vec![0.5f32; 16];
    let (sels, w) = topk_rows(&probs, 0, 8, None, false, None);
    assert!(sels.is_empty() && w.is_empty(), "ne=0 で選択が出た");
}

/// `n_experts = 256/512` の top-k 行処理が全行で範囲内・重複なし・重み有限。
#[test]
fn large_expert_counts_row_selection_is_valid() {
    for &ne in &[256usize, 512] {
        let nt = 5usize;
        let mut probs = synth(nt * ne, 0x4474_0000 + ne as u64);
        softmax_rows(&mut probs, ne, None);
        for &k in &[1usize, 8, 10, ne] {
            for fast in [false, true] {
                for block in [None, Some(2)] {
                    let (sels, weights) = topk_rows(&probs, ne, k, block, fast, None);
                    assert_eq!(sels.len(), nt * k, "ne={ne} k={k} の選択長");
                    assert_eq!(weights.len(), nt * k, "ne={ne} k={k} の重み長");
                    for t in 0..nt {
                        let row = &probs[t * ne..(t + 1) * ne];
                        let got = &sels[t * k..(t + 1) * k];
                        assert_valid_selection(
                            got,
                            ne,
                            k,
                            &format!("ne={ne} k={k} t={t} fast={fast} block={block:?}"),
                        );
                        assert_eq!(
                            got,
                            &topk_ref(row, k)[..],
                            "ne={ne} k={k} t={t}: 参照と違う"
                        );
                        let mut w = vec![0.0f32; k];
                        renorm(row, got, &mut w);
                        for (j, (a, b)) in
                            weights[t * k..(t + 1) * k].iter().zip(w.iter()).enumerate()
                        {
                            assert_eq!(a.to_bits(), b.to_bits(), "ne={ne} k={k} t={t} w{j}");
                        }
                        assert_bounded_weights(&w, &format!("ne={ne} k={k} t={t}"));
                    }
                }
            }
        }
        // k > ne は ne 個に丸める。
        let (sels, weights) = topk_rows(&probs, ne, ne + 7, None, false, None);
        assert_eq!(sels.len(), nt * ne);
        assert_eq!(weights.len(), nt * ne);
        for t in 0..nt {
            assert_valid_selection(
                &sels[t * ne..(t + 1) * ne],
                ne,
                ne,
                &format!("ne={ne} k>ne t={t}"),
            );
        }
    }
}

/// 行処理の選択・重みは block / fast / 反復でビット一致 (決定性)。
#[test]
fn row_selection_is_bit_deterministic_across_blocks_and_repeats() {
    let (nt, ne, k) = (7usize, 64usize, 8usize);
    let mut probs = synth(nt * ne, 0x4474_0007);
    // 先頭 2 行は同値だらけ、3 行目は全部同じ。
    for i in 0..ne {
        probs[i] = ((i * 37) % 5) as f32;
        probs[ne + i] = 0.25;
        probs[2 * ne + i] = -1.0;
    }
    let mut base: Option<(Vec<usize>, Vec<f32>)> = None;
    for fast in [false, true] {
        for block in [None, Some(1), Some(3), Some(16)] {
            let (s1, w1) = topk_rows(&probs, ne, k, block, fast, None);
            let (s2, w2) = topk_rows(&probs, ne, k, block, fast, None);
            assert_eq!(s1, s2, "選択が反復で変化 (fast={fast} block={block:?})");
            for i in 0..w1.len() {
                assert_eq!(
                    w1[i].to_bits(),
                    w2[i].to_bits(),
                    "重みが反復で変化 (fast={fast} block={block:?})"
                );
            }
            match &base {
                None => base = Some((s1, w1)),
                Some((bs, bw)) => {
                    assert_eq!(&s1, bs, "選択が経路で変化 (fast={fast} block={block:?})");
                    for i in 0..w1.len() {
                        assert_eq!(
                            w1[i].to_bits(),
                            bw[i].to_bits(),
                            "重みが経路で変化 (fast={fast} block={block:?})"
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 参照 FFN harness (moe_ffn の端から端まで)
// ---------------------------------------------------------------------------

/// `n_embd = n_expert = ne`, `n_ffn = 1` の合成 FFN を logits で走らせる。
///
/// - `gate_inp` は全 0 + `gate_inp_bias = logits` → logits がそのまま手で読める
/// - gate / up は `x[0]` を素通し、down は expert e の出力を位置 e に置く
/// よって `out[e] = w_e * gain` (選ばれた expert だけ)。
fn run_moe_with_logits(logits: &[f32], k: usize, norm: bool) -> Vec<f32> {
    let ne = logits.len();
    let mut x = vec![0.0f32; ne];
    x[0] = 1.5;
    let gate_inp = vec![0.0f32; ne * ne];
    let mut gate_exps = vec![0.0f32; ne * ne];
    let mut up_exps = vec![0.0f32; ne * ne];
    let mut down_exps = vec![0.0f32; ne * ne];
    for e in 0..ne {
        gate_exps[e * ne] = 1.0;
        up_exps[e * ne] = 1.0;
        down_exps[e * ne + e] = 1.0;
    }
    let p = MoeParams {
        n_embd: ne,
        n_ffn: 1,
        n_expert: ne,
        n_expert_used: k,
        norm_topk_prob: norm,
        gate_inp: &gate_inp,
        gate_inp_bias: Some(logits),
        gate_exps: &gate_exps,
        up_exps: &up_exps,
        down_exps: &down_exps,
        shexp_gate: None,
        shexp_up: None,
        shexp_down: None,
    };
    let mut out = vec![0.0f32; ne];
    moe_ffn(&x, &p, &mut out);
    out
}

/// `moe_ffn` の境界構成 (`k=1`, `k=n_expert`, `n_expert=1/256/512`) が
/// 有限・決定的に完走する。
#[test]
fn moe_ffn_boundary_configs_complete_deterministically() {
    for &ne in &[1usize, 256, 512] {
        // 全同値 (同値タイブレーク) と降順 (境界 index) の 2 形。
        let equal = vec![0.5f32; ne];
        let desc: Vec<f32> = (0..ne).map(|i| (ne - i) as f32).collect();
        for logits in [&equal, &desc] {
            for &k in &[1usize, 8.min(ne), ne] {
                if k == 0 || k > ne {
                    continue;
                }
                let out = run_moe_with_logits(logits, k, true);
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "ne={ne} k={k}: 出力が非有限"
                );
                let again = run_moe_with_logits(logits, k, true);
                for (i, (a, b)) in out.iter().zip(again.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "ne={ne} k={k}: out[{i}] が再実行で変化"
                    );
                }
            }
        }
    }
}
