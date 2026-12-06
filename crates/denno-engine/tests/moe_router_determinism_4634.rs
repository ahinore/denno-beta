//! task 4634: MoE ルータの同値タイブレーク / 境界パラメータ / 重み再正規化 /
//! expert 束ね (grouping) と、rayon のスレッド分割に対する決定性の監査。
//!
//! CPU のみ・ネットワーク無し・決定論的。通す公開面は
//! `denno_engine::model::qwen4exp::router_audit` (本番の選択規則と参照実装)、
//! `denno_engine::model::moe::moe_ffn` (参照 FFN)、
//! `denno_engine::model::qwen4exp::mt_exp::group_entries` (expert 束ね)、
//! `denno_engine::model::moe_expert::{build_grouped_batch, check_segments}`
//! (scatter-gather の配車) だけ。GPU / 実モデルの重みには触らない。
//!
//! 見るもの:
//! 1. 全同値 / 対の同値 / `-0.0` vs `+0.0` / 境界に同値の塊、で常に小さい expert
//!    index が勝ち、nth 版 / 挿入法 / 走査版 / 行処理が同じ答えを返す (繰り返しも同一)。
//! 2. rayon のスレッド数と行の分割 (`block`) を変えても、選択 index と重みがビット一致。
//! 3. `top_k = 0/1/n/n 超`、`n_experts = 0/1`、`n_tokens = 0`、全 `-Inf` / `NaN` /
//!    `+1e30` の logits で panic / OOB せず、重みが有限・正規化される。
//! 4. `moe_ffn` の重み付き加算が、ルータ層 (softmax → top-k → 再正規化) の重みと
//!    独立に計算した和にビット一致する (単行 vs 独立計算)。
//! 5. `group_entries` / `build_grouped_batch` がトークン枠を落とさず重複させない。

use denno_engine::model::moe::{moe_ffn, MoeParams};
use denno_engine::model::moe_expert::{build_grouped_batch, check_segments};
use denno_engine::model::qwen4exp::mt_exp::group_entries;
use denno_engine::model::qwen4exp::router_audit::{
    renorm, softmax_rows, topk, topk_fast, topk_mask, topk_rows, topk_scan,
};

// ---------------------------------------------------------------------------
// ヘルパ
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
    assert_eq!(sel, &sorted[..], "{ctx}: 出力が index 昇順でない: {sel:?}");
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

/// rayon のプールを指定スレッド数で作って中で実行する。
fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon プールの構築");
    pool.install(f)
}

/// 選択 index 昇順の逐次和 (期待値の独立計算)。
fn manual_sum(pr: &[f32], sel: &[usize]) -> f32 {
    let mut s = 0.0f32;
    for &i in sel {
        s += pr[i];
    }
    s
}

// ---------------------------------------------------------------------------
// 1. 同値タイブレーク
// ---------------------------------------------------------------------------

/// 同値は常に小さい index が勝つ。4 実装が同じ答えを返し、繰り返しても不変。
#[test]
fn ties_break_to_lowest_index_deterministically() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_equal", vec![0.5f32; 8]),
        // 対の同値 (2,2,4,4,...)。top-3 は {0,1,2}。
        ("paired", vec![4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 0.5, 0.5]),
        // -0.0 と +0.0 は比較で等しい (ビットは違う)。
        ("signed_zero", vec![-0.0, 0.0, 0.0, -0.0, -0.0, 0.0]),
        // k 番目の境界に同値の塊: [5,5,5,5,1] の top-2 は {0,1}。
        ("boundary_cluster", vec![5.0, 5.0, 5.0, 5.0, 1.0]),
        // 巨大値の同値。
        ("huge_equal", vec![1.0e30f32; 6]),
    ];
    for (name, probs) in cases {
        let n = probs.len();
        for &k in &[1usize, 2, 3] {
            if k > n {
                continue;
            }
            // 全実装が一致する (1 回目)。
            let nth = topk(&probs, k);
            assert_eq!(nth, topk_fast(&probs, k), "{name}: fast vs nth (k={k})");
            assert_eq!(nth, topk_scan(&probs, k), "{name}: scan vs nth (k={k})");
            assert_valid_selection(&nth, n, k, name);
            // 繰り返しても同じ (決定性)。
            for _ in 0..5 {
                assert_eq!(topk(&probs, k), nth, "{name}: nth が再実行で変化");
                assert_eq!(topk_fast(&probs, k), nth, "{name}: fast が再実行で変化");
                assert_eq!(topk_scan(&probs, k), nth, "{name}: scan が再実行で変化");
            }
        }
    }

    // 全同値ならどの n / k でも小さい index から k 個。
    for &n in &[1usize, 2, 3, 4, 8, 64, 512] {
        for &k in &[1usize, 2, 3, 8, 32] {
            if k > n {
                continue;
            }
            let probs = vec![0.25f32; n];
            let want: Vec<usize> = (0..k).collect();
            assert_eq!(topk(&probs, k), want, "all_equal nth n={n} k={k}");
            assert_eq!(topk_fast(&probs, k), want, "all_equal fast n={n} k={k}");
            assert_eq!(topk_scan(&probs, k), want, "all_equal scan n={n} k={k}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. rayon のスレッド数 / 行分割に対する決定性
// ---------------------------------------------------------------------------

/// 行ごとの選択 + 再正規化は、rayon のスレッド数と行の分割 (`block`) を変えても
/// 選択 index と重みがビット一致する。
#[test]
fn rayon_threads_and_block_split_do_not_change_routing() {
    let (nt, ne) = (37usize, 16usize);
    for &k in &[1usize, 3, 8, 16] {
        // 同値だらけ (softmax 後は完全なタイ) と一様乱数の両方。
        let mut probs = vec![0.0f32; nt * ne];
        for t in 0..nt {
            for e in 0..ne {
                probs[t * ne + e] = if t % 2 == 0 {
                    0.5 // 全同値
                } else {
                    synth(ne, 0x4634_0000 + t as u64)[e]
                };
            }
        }
        let (base_sel, base_w) = topk_rows(&probs, ne, k, None, false, None);

        for threads in [1usize, 2, 3, 4, 8] {
            for block in [None, Some(1usize), Some(3), Some(5), Some(nt), Some(nt + 7)] {
                let (sel, w) = in_pool(threads, || topk_rows(&probs, ne, k, block, false, None));
                assert_eq!(sel, base_sel, "threads={threads} block={block:?} k={k}");
                assert_eq!(sel.len(), nt * k);
                for (i, (a, b)) in w.iter().zip(base_w.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "threads={threads} block={block:?} k={k} 重み {i} がビット不一致"
                    );
                }
                // 繰り返しても同じ。
                let (sel2, w2) = in_pool(threads, || topk_rows(&probs, ne, k, block, false, None));
                assert_eq!(sel2, sel, "threads={threads} block={block:?} 再実行");
                assert_eq!(w2, w, "threads={threads} block={block:?} 重み再実行");
            }
        }
        // 挿入法 (`fast`) でも同じ集合・同じ重み。
        let (fsel, fw) = topk_rows(&probs, ne, k, Some(4), true, None);
        assert_eq!(fsel, base_sel, "fast の選択が nth と違う (k={k})");
        for (i, (a, b)) in fw.iter().zip(base_w.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "fast の重み {i} が nth と違う (k={k})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 境界パラメータ / 非有限 logits
// ---------------------------------------------------------------------------

/// `k = 0 / 1 / n / n 超`、`n_experts = 0 / 1`、`n_tokens = 0` で panic せず
/// `min(k, n)` 個を返す。
#[test]
fn boundary_parameters_clamp_without_panic() {
    // k = 0 は空。
    assert!(topk(&[1.0f32, 2.0, 3.0], 0).is_empty());
    assert!(topk_fast(&[1.0f32, 2.0, 3.0], 0).is_empty());
    assert!(topk_mask(&[1.0f32, 2.0, 3.0], 0, &[0u64]).is_empty());

    // n_experts = 0。
    assert!(topk(&[], 3).is_empty());
    assert!(topk_fast(&[], 3).is_empty());
    assert!(topk_mask(&[], 3, &[]).is_empty());

    for &n in &[1usize, 2, 5, 64] {
        let probs = synth(n, 0x4634_0bad);
        for &k in &[1usize, 2, n, n + 1, n + 7, 1000] {
            let want = k.min(n);
            for sel in [
                topk(&probs, k),
                topk_fast(&probs, k),
                topk_mask(&probs, k, &[0u64]),
            ] {
                assert_valid_selection(&sel, n, want, &format!("n={n} k={k}"));
            }
            // 行処理 (バッチ) も同じ個数に丸める。
            let (sels, weights) = topk_rows(&probs, n, k, None, false, None);
            assert_eq!(sels.len(), want, "topk_rows n={n} k={k}");
            assert_eq!(weights.len(), want, "topk_rows weights n={n} k={k}");
        }
    }

    // n_tokens = 0 (空バッチ) は空を返し、softmax も何もしない。
    let (sels, weights) = topk_rows(&[], 8, 3, None, false, None);
    assert!(sels.is_empty() && weights.is_empty());
    let mut empty: Vec<f32> = Vec::new();
    softmax_rows(&mut empty, 8, None);
    assert!(empty.is_empty());
    softmax_rows(&mut empty, 0, Some(2)); // ne = 0 でも panic しない
}

/// 全 `-Inf` / `NaN` / `+1e30` の logits で panic せず、再正規化後の重みが有限。
#[test]
fn nonfinite_logits_yield_finite_weights() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all_neg_inf", vec![f32::NEG_INFINITY; 8]),
        ("all_nan", vec![f32::NAN; 8]),
        ("all_pos_1e30", vec![1.0e30f32; 8]),
        (
            "mixed",
            vec![
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                1.0e30,
                -1.0e30,
                0.0,
                0.5,
                -0.5,
            ],
        ),
        ("tiny", vec![f32::MIN_POSITIVE; 8]),
    ];
    for (name, logits) in cases {
        let ne = logits.len();
        for &k in &[1usize, 3, ne] {
            let mut probs = logits.clone();
            softmax_rows(&mut probs, ne, None);
            // softmax 後は有限 (NaN 入力は NaN のまま。下の renorm が一様へ落とす)。
            let sel = topk(&probs, k);
            assert_valid_selection(&sel, ne, k, name);
            let mut w = vec![0.0f32; sel.len()];
            let sum = renorm(&probs, &sel, &mut w);
            assert!(
                w.iter().all(|v| v.is_finite()),
                "{name}: 重みが非有限 (k={k}, sum={sum})"
            );
            // 和が有限・正なら重みの和は 1、そうでなければ一様 1/k。
            let ws: f32 = w.iter().sum();
            if sum.is_finite() && sum > 0.0 {
                assert!(
                    (ws - 1.0).abs() <= 4.0 * f32::EPSILON,
                    "{name}: 重みの和 {ws} が 1 でない (k={k})"
                );
            } else {
                let u = 1.0 / sel.len() as f32;
                assert!(
                    w.iter().all(|v| (*v - u).abs() <= f32::EPSILON),
                    "{name}: 一様フォールバックでない (k={k})"
                );
            }
        }
    }
}

/// 再正規化: 選択和が 0 / 非有限のとき一様 1/k へ落ち、NaN を作らない。
#[test]
fn renorm_zero_and_nonfinite_sum_fall_back_uniform() {
    let cases: Vec<(&str, Vec<f32>, Vec<usize>)> = vec![
        ("all_zero", vec![0.0f32; 4], vec![0, 1]),
        ("nan_sel", vec![f32::NAN, 1.0, f32::NAN, 0.0], vec![0, 2]),
        ("inf_sel", vec![f32::INFINITY, 1.0, 0.0, 0.0], vec![0, 1]),
        ("empty_sel", vec![1.0f32; 3], vec![]),
    ];
    for (name, probs, sel) in cases {
        let mut w = vec![7.0f32; sel.len()];
        let sum = renorm(&probs, &sel, &mut w);
        assert!(w.iter().all(|v| v.is_finite()), "{name}: 非有限の重み");
        if !sel.is_empty() {
            let u = 1.0 / sel.len() as f32;
            assert!(w.iter().all(|v| *v == u), "{name}: 一様でない (sum={sum})");
            let total: f32 = w.iter().sum();
            assert!((total - 1.0).abs() <= f32::EPSILON, "{name}: 和 {total}");
        }
    }
    // 正常系: 個々の重みは probs[i]/sum とビット一致。
    let probs = [0.1f32, 0.2, 0.3, 0.4];
    let sel = [0usize, 2, 3];
    let mut w = [0.0f32; 3];
    let sum = renorm(&probs, &sel, &mut w);
    assert_eq!(sum, manual_sum(&probs, &sel));
    for (j, &i) in sel.iter().enumerate() {
        assert_eq!(w[j].to_bits(), (probs[i] / sum).to_bits(), "重み {j}");
    }
}

// ---------------------------------------------------------------------------
// 4. moe_ffn の重み付き加算 (単行) と独立計算のビット一致
// ---------------------------------------------------------------------------

/// `n_embd = n_expert = ne`, `n_ffn = 1` の合成 FFN。expert e の出力は
/// 位置 e に `silu(x0) * x0` だけを置く。よって `out[e] = w_e * gain`。
struct LinearMoe {
    ne: usize,
    gate_inp: Vec<f32>,
    gate_exps: Vec<f32>,
    up_exps: Vec<f32>,
    down_exps: Vec<f32>,
    x: Vec<f32>,
    gain: f32,
}

impl LinearMoe {
    fn new(ne: usize, logits: &[f32]) -> Self {
        assert_eq!(logits.len(), ne);
        let mut x = vec![0.0f32; ne];
        x[0] = 1.5;
        let mut gate_exps = vec![0.0f32; ne * ne];
        let mut up_exps = vec![0.0f32; ne * ne];
        let mut down_exps = vec![0.0f32; ne * ne];
        for e in 0..ne {
            gate_exps[e * ne] = 1.0;
            up_exps[e * ne] = 1.0;
            down_exps[e * ne + e] = 1.0;
        }
        let v = 1.5f32;
        let gain = v / (1.0 + (-v).exp()) * v; // silu(1.5) * up(=1.5)
        Self {
            ne,
            gate_inp: vec![0.0f32; ne * ne],
            gate_exps,
            up_exps,
            down_exps,
            x,
            gain,
        }
    }

    fn params<'a>(&'a self, logits: &'a [f32], k: usize) -> MoeParams<'a> {
        MoeParams {
            n_embd: self.ne,
            n_ffn: 1,
            n_expert: self.ne,
            n_expert_used: k,
            norm_topk_prob: true,
            gate_inp: &self.gate_inp,
            gate_inp_bias: Some(logits),
            gate_exps: &self.gate_exps,
            up_exps: &self.up_exps,
            down_exps: &self.down_exps,
            shexp_gate: None,
            shexp_up: None,
            shexp_down: None,
        }
    }
}

/// `moe_ffn` の出力は、ルータ層 (softmax → top-k → 再正規化) の重みと
/// 独立に計算した `Σ w * h_e` にビット一致する (単行経路の重み付き加算)。
#[test]
fn moe_ffn_combine_matches_independent_router_weights() {
    for &ne in &[1usize, 2, 4, 8] {
        // 同値 / 対の同値 / 乱数 / 巨大値。
        let mut cases: Vec<Vec<f32>> = vec![
            vec![0.5f32; ne],
            (0..ne).map(|i| (i / 2) as f32).collect(),
            synth(ne, 0x4634_c0de),
            vec![1.0e30f32; ne],
        ];
        if ne >= 2 {
            cases.push({
                let mut v = vec![0.0f32; ne];
                v[0] = 5.0;
                v[1] = 5.0;
                v
            });
        }
        for logits in cases {
            for &k in &[1usize, ne] {
                if k == 0 || k > ne {
                    continue;
                }
                let h = LinearMoe::new(ne, &logits);
                let p = h.params(&logits, k);
                let mut out = vec![0.0f32; ne];
                moe_ffn(&h.x, &p, &mut out);

                // 独立計算: ルータ層の重みから期待値を作る。
                let mut probs = logits.clone();
                softmax_rows(&mut probs, ne, None);
                let sel = topk(&probs, k);
                let mut w = vec![0.0f32; sel.len()];
                renorm(&probs, &sel, &mut w);
                let mut want = vec![0.0f32; ne];
                for (t, &e) in sel.iter().enumerate() {
                    want[e] = w[t] * h.gain;
                }

                assert_eq!(out.len(), want.len(), "ne={ne} k={k}: 出力長");
                for i in 0..ne {
                    assert_eq!(
                        out[i].to_bits(),
                        want[i].to_bits(),
                        "ne={ne} k={k}: out[{i}] が独立計算と違う (out={}, want={})",
                        out[i],
                        want[i]
                    );
                }
                // 重みは和 1 (選択数で正規化)。
                let ws: f32 = w.iter().sum();
                assert!(
                    (ws - 1.0).abs() <= 4.0 * f32::EPSILON,
                    "ne={ne} k={k}: 重み和 {ws}"
                );

                // 繰り返してもビット一致 (決定性)。
                let mut out2 = vec![0.0f32; ne];
                moe_ffn(&h.x, &h.params(&logits, k), &mut out2);
                assert_eq!(out, out2, "ne={ne} k={k}: 再実行で変化");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. expert 束ね / scatter-gather のトークン枠の保存
// ---------------------------------------------------------------------------

/// `group_entries` は (token, expert) を落とさず重複させない。expert 昇順・
/// 束の中はトークン昇順。
#[test]
fn group_entries_preserves_every_token_slot() {
    let (nt, ne) = (11usize, 5usize);
    // 各トークンが k=3 個の expert を選ぶ。同値の塊・重複候補も混ぜる。
    let k = 3usize;
    let mut entries: Vec<(usize, usize)> = Vec::new();
    for t in 0..nt {
        let sel = topk(&synth(ne, 0x4634_9000 + t as u64), k);
        for e in sel {
            entries.push((t, e));
        }
    }
    // 同じ (t, e) を 2 回入れても 1 行に畳まれる (重複スロットを作らない)。
    entries.push(entries[0]);

    let groups = group_entries(&entries);
    // 期待: (t, e) の一意集合。
    let mut uniq: Vec<(usize, usize)> = entries.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let total: usize = groups.iter().map(|g| g.rows.len()).sum();
    assert_eq!(total, uniq.len(), "束ねた行数が一意な (t,e) 数と違う");
    // 落ちも重複もない: 全 (t, e) を回収して照合。
    let mut got: Vec<(usize, usize)> = Vec::new();
    for g in &groups {
        for &t in &g.rows {
            got.push((t, g.expert));
        }
    }
    got.sort_unstable();
    assert_eq!(got, uniq, "束ねで (t,e) が落ちた / 重複した");
    // expert 昇順・束の中はトークン昇順・重複なし。
    for w in groups.windows(2) {
        assert!(w[0].expert < w[1].expert, "expert が昇順でない: {groups:?}");
    }
    for g in &groups {
        for w in g.rows.windows(2) {
            assert!(
                w[0] < w[1],
                "束 {} のトークンが昇順でない: {:?}",
                g.expert,
                g.rows
            );
        }
    }
}

/// `build_grouped_batch` は segment を m 降順 (同 m は expert 昇順) に並べ、
/// `xs` にトークンを詰め直す。合計行数・オフセットが連続で、入力が保存される。
#[test]
fn build_grouped_batch_conserves_rows_and_inputs() {
    let (nt, ne, n_in, n_out) = (9usize, 6usize, 4usize, 3usize);
    let xs: Vec<f32> = (0..nt * n_in).map(|i| i as f32 * 0.5 - 1.0).collect();
    let k = 3usize;

    // by_expert を作る (expert 内はトークン昇順)。
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
    let mut expected_rows = 0usize;
    for t in 0..nt {
        let sel = topk(&synth(ne, 0x4634_a000 + t as u64), k);
        for (slot, &e) in sel.iter().enumerate() {
            by_expert[e].push((t, slot));
            expected_rows += 1;
        }
    }

    let gb = build_grouped_batch(&by_expert, &xs, n_in, n_out).expect("build_grouped_batch");
    assert_eq!(gb.m_total, expected_rows, "m_total が (t,e) 数と違う");
    assert_eq!(gb.xs.len(), expected_rows * n_in);

    // segment は m 降順・同 m は expert 昇順。
    for w in gb.segs.windows(2) {
        assert!(
            w[0].m > w[1].m || (w[0].m == w[1].m && w[0].expert < w[1].expert),
            "segment の並びが m 降順 / expert 昇順でない: {:?}",
            gb.segs
        );
    }
    // オフセットは隙間なく連続 (check_segments が検証)。
    let m = check_segments(&gb.segs, n_in, n_out, gb.xs.len(), gb.outs_len(n_out))
        .expect("check_segments");
    assert_eq!(m, expected_rows);

    // xs の各行は、その segment の expert が選んだトークンの入力行と一致する。
    for s in &gb.segs {
        let ei = s.expert as usize;
        let m = s.m as usize;
        let base = s.x_off as usize;
        for (i, &(t, _)) in by_expert[ei].iter().enumerate().take(m) {
            let got = &gb.xs[base + i * n_in..base + (i + 1) * n_in];
            let want = &xs[t * n_in..(t + 1) * n_in];
            assert_eq!(got, want, "expert {ei} の {i} 行目がトークン {t} と違う");
        }
    }
}
