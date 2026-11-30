//! task 3252: MoE の routing / 蓄積経路の監査。
//!
//! 見るもの (CPU のみ・単スレッド・決定論的):
//! 1. **top-k 重みの和が 0** のときの再正規化 (一様フォールバック) と、
//!    その規則が `router_audit::renorm` 1 箇所に閉じていること。
//!    finite な logits では和が 0 にならない (最大確率が必ず正) ので、
//!    和 0 は「介入 (mask) で支配 expert を切って残りが全部アンダーフロー」
//!    の形でだけ作れる。
//! 2. **同値 logits** のタイブレーク (小さい expert index が勝つ) を
//!    moe_ffn の出力 (どの expert がどの重みで足されたか) から読む。
//! 3. **境界 expert index** (0 と n_expert-1) の蓄積。expert ごとに違う
//!    署名を持つ重みを置き、`out[e] = w_e * A` をビット一致で確かめる。
//!    slot 位置を expert index と取り違える実装 (task 922 で直した型) は
//!    ここで落ちる。
//! 4. **expert 重みの index 境界**: `ExpertSlice` の off / len / end が
//!    0 番と最終 expert で連続し、範囲外・0 次元・積の溢れを拒否すること。
//! 5. **重複 expert の蓄積**: 同じ expert を複数トークンが選ぶ形を
//!    `build_grouped_batch` + `grouped_expert_gemm_cpu` に通し、トークンごとの
//!    出力が独立の参照実装 (dequant + f32 逐次内積) とビット一致すること。
//!
//! 期待値はこのファイル内の独立参照実装 (softmax / 走査 top-k / 再正規化 /
//! f32 逐次内積) で作り、実装の関数を呼んで自分自身と比較しない。
//!
//! 数値の扱い: 監査であって最適化ではない。既定経路・ゲート・演算順は変えていない。

use denno_engine::kquant::{dequant_row, GgmlType};
use denno_engine::model::moe::{moe_ffn, MoeParams};
use denno_engine::model::moe_expert::{
    build_grouped_batch, grouped_expert_gemm_cpu, ExpertSlice, Segment,
};
use denno_engine::model::qwen4exp::router_audit::{renorm, topk, topk_fast, topk_mask, topk_rows, topk_scan};

// ---------------------------------------------------------------------------
// 参照実装 (実装の関数を呼ばない)
// ---------------------------------------------------------------------------

/// 仕様の softmax (最大値減算 → exp → 総和で除算)。`tensor::softmax` と同じ式。
fn softmax_ref(x: &[f32]) -> Vec<f32> {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let mut sum = 0.0f32;
    for v in p.iter() {
        sum += *v;
    }
    for v in p.iter_mut() {
        *v /= sum;
    }
    p
}

/// 走査による top-k (値の降順・同値は小さい index・出力は index 昇順)。
fn topk_ref(probs: &[f32], k: usize) -> Vec<usize> {
    let n = probs.len();
    let mut used = vec![false; n];
    let mut sel = Vec::with_capacity(k);
    for _ in 0..k {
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
fn renorm_ref(pr: &[f32], sel: &[usize]) -> (Vec<f32>, f32) {
    let mut sum = 0.0f32;
    for &i in sel {
        sum += pr[i];
    }
    let k = sel.len();
    if sum.is_finite() && sum > 0.0 {
        (sel.iter().map(|&i| pr[i] / sum).collect(), sum)
    } else {
        let u = 1.0f32 / k.max(1) as f32;
        (vec![u; k], sum)
    }
}

fn expect_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: 長さが違う");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what}: [{i}] got {g} ({:#010x}) != want {w} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// 選択結果が「k 個・範囲内・重複なし・index 昇順」であること。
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

// ---------------------------------------------------------------------------
// moe_ffn の観測 harness (n_embd = n_expert = ne, n_ffn = 1)
//
// - gate_inp は全 0 + gate_inp_bias = logits → logits がそのまま手で読める
// - gate / up は x[0] を素通し → act[0] = silu(x0) * x0 = A
// - down_exps[e][j] = (j == e) → h_e[j] = A (j == e), 0.0 (それ以外)
// よって `out[e] = Σ_{e が選ばれた} w_e * A` (昇順の逐次加算)。
// ---------------------------------------------------------------------------

const X0: f32 = 1.5;

fn gain() -> f32 {
    // 実装と同じ式・同じ順序 (silu は in-place で当ててから up を掛ける)。
    let s = X0 / (1.0 + (-X0).exp());
    s * X0
}

struct Harness {
    ne: usize,
    logits: Vec<f32>,
    x: Vec<f32>,
    gate_inp: Vec<f32>,
    gate_exps: Vec<f32>,
    up_exps: Vec<f32>,
    down_exps: Vec<f32>,
}

impl Harness {
    fn new(logits: &[f32]) -> Self {
        let ne = logits.len();
        let mut x = vec![0.0f32; ne];
        x[0] = X0;
        let mut gate_exps = vec![0.0f32; ne * ne];
        let mut up_exps = vec![0.0f32; ne * ne];
        let mut down_exps = vec![0.0f32; ne * ne];
        for e in 0..ne {
            gate_exps[e * ne] = 1.0;
            up_exps[e * ne] = 1.0;
            down_exps[e * ne + e] = 1.0;
        }
        Harness {
            ne,
            logits: logits.to_vec(),
            x,
            gate_inp: vec![0.0f32; ne * ne],
            gate_exps,
            up_exps,
            down_exps,
        }
    }

    /// 2 つの expert を同じ重み行列にする (重複 expert の重み)。
    fn share_weights(&mut self, a: usize, b: usize) {
        let ne = self.ne;
        let (ga, gb) = (a * ne, b * ne);
        for i in 0..ne {
            self.gate_exps[gb + i] = self.gate_exps[ga + i];
            self.up_exps[gb + i] = self.up_exps[ga + i];
            self.down_exps[gb + i] = self.down_exps[ga + i];
        }
    }

    fn run(&self, k: usize, norm: bool) -> Vec<f32> {
        let p = MoeParams {
            n_embd: self.ne,
            n_ffn: 1,
            n_expert: self.ne,
            n_expert_used: k,
            norm_topk_prob: norm,
            gate_inp: &self.gate_inp,
            gate_inp_bias: Some(&self.logits),
            gate_exps: &self.gate_exps,
            up_exps: &self.up_exps,
            down_exps: &self.down_exps,
            shexp_gate: None,
            shexp_up: None,
            shexp_down: None,
        };
        let mut out = vec![0.0f32; self.ne];
        moe_ffn(&self.x, &p, &mut out);
        out
    }

    /// 独立参照: logits → softmax → top-k → 再正規化 → 昇順の逐次蓄積。
    fn expect(&self, k: usize, norm: bool) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
        let probs = softmax_ref(&self.logits);
        let sel = topk_ref(&probs, k);
        let (w, _sum) = if norm {
            renorm_ref(&probs, &sel)
        } else {
            (sel.iter().map(|&i| probs[i]).collect(), 0.0)
        };
        let a = gain();
        let mut out = vec![0.0f32; self.ne];
        for (t, &e) in sel.iter().enumerate() {
            out[e] += w[t] * a;
        }
        (sel, w, out)
    }
}

// ---------------------------------------------------------------------------
// 1. expert 重みの index 境界 (ExpertSlice)
// ---------------------------------------------------------------------------

/// 0 番と最終 expert の範囲が連続し、`end()` がテンソル末尾に一致する。
#[test]
fn expert_slice_covers_zero_and_last_expert_contiguously() {
    let ty = GgmlType::Q8_0;
    let (n_in, n_out, n_expert) = (64usize, 3usize, 5usize);
    let rb = (n_in / ty.blck_size()) * ty.type_size();
    let mut prev_end = 0usize;
    let mut slices = Vec::new();
    for e in 0..n_expert {
        let s = ExpertSlice::new(ty, n_in, n_out, n_expert, e).expect("範囲内");
        assert_eq!(s.off, prev_end, "expert {e}: 直前の expert と隙間がある");
        assert_eq!(s.len, n_out * rb, "expert {e}: len が 1 expert ぶんと違う");
        assert_eq!(s.end(), s.off + s.len);
        prev_end = s.end();
        slices.push(s);
    }
    assert_eq!(slices[0].off, 0, "0 番 expert の off が 0 でない");
    assert_eq!(
        slices[n_expert - 1].end(),
        n_expert * n_out * rb,
        "最終 expert の end がテンソル長と違う"
    );
    // n_expert = 1 では 0 番と最終 expert が同一。
    let only = ExpertSlice::new(ty, n_in, n_out, 1, 0).expect("唯一の expert");
    assert_eq!((only.off, only.len), (0, n_out * rb));
}

/// 範囲外 (n_expert と n_expert+5)・0 次元・ブロック非整合を拒否する。
#[test]
fn expert_slice_rejects_out_of_range_and_bad_geometry() {
    let ty = GgmlType::Q8_0;
    let (n_in, n_out, n_expert) = (64usize, 3usize, 8usize);
    assert!(ExpertSlice::new(ty, n_in, n_out, n_expert, n_expert - 1).is_ok());
    assert!(ExpertSlice::new(ty, n_in, n_out, n_expert, n_expert).is_err());
    assert!(ExpertSlice::new(ty, n_in, n_out, n_expert, n_expert + 5).is_err());
    assert!(ExpertSlice::new(ty, n_in, n_out, n_expert, usize::MAX).is_err());
    assert!(ExpertSlice::new(ty, n_in, n_out, 0, 0).is_err(), "n_expert=0");
    assert!(ExpertSlice::new(ty, n_in, 0, n_expert, 0).is_err(), "n_out=0");
    // Q8_0 のブロックは 32 要素: 33 は割り切れない。
    assert!(ExpertSlice::new(ty, 33, n_out, n_expert, 0).is_err());
}

/// 積の溢れ (len と off+len) を拒否する。
///
/// `end()` は「テンソル長を超えていないか」の検査に使われるので、off+len が
/// usize を溢れて wrap すると境界検査そのものが 0 に化ける。構築時に弾く。
#[test]
fn expert_slice_rejects_offset_overflow() {
    // F32 は 1 要素 1 ブロック (rb = 4)。
    let ty = GgmlType::F32;
    let n_out = 1usize << 61; // len = 2^63
    // e = 0: off = 0, end = 2^63 は usize に収まる。
    assert!(ExpertSlice::new(ty, 1, n_out, 2, 0).is_ok());
    // e = 1: off = 2^63 は収まるが end = 2^64 が溢れる → 拒否。
    assert!(
        ExpertSlice::new(ty, 1, n_out, 2, 1).is_err(),
        "off + len の溢れを許した (end() が wrap して境界検査が壊れる)"
    );
    // len 自体の溢れ (n_out * rb) も従来どおり拒否。
    assert!(ExpertSlice::new(ty, 1, usize::MAX / 2, 1, 0).is_err());
}

// ---------------------------------------------------------------------------
// 2. top-k 重みの和が 0 のときの再正規化
// ---------------------------------------------------------------------------

/// 選択確率が全部 0 なら一様 1/k に落ち、戻り値の和は 0 のまま。
#[test]
fn renorm_zero_sum_falls_back_to_uniform() {
    for &k in &[1usize, 2, 3, 8] {
        let pr = vec![0.0f32; 16];
        let sel: Vec<usize> = (0..k).collect();
        let mut w = vec![0.0f32; k];
        let sum = renorm(&pr, &sel, &mut w);
        assert_eq!(sum.to_bits(), 0.0f32.to_bits(), "k={k}: 和が 0 でない");
        let want = vec![1.0f32 / k as f32; k];
        expect_bits(&w, &want, &format!("zero sum k={k}"));
        // 参照実装と一致。
        let (rw, rsum) = renorm_ref(&pr, &sel);
        expect_bits(&w, &rw, &format!("zero sum ref k={k}"));
        assert_eq!(rsum.to_bits(), sum.to_bits());
    }
    // 選択が空: 何も書かず和 0 を返す (panic しない)。
    let mut w: Vec<f32> = Vec::new();
    let sum = renorm(&[0.5f32, 0.5], &[], &mut w);
    assert_eq!(sum.to_bits(), 0.0f32.to_bits());
    assert!(w.is_empty());
}

/// 非有限の和 (NaN / ±inf) と、負で相殺して 0 になる和も一様へ落ちる。
#[test]
fn renorm_nonfinite_and_negative_sums_fall_back() {
    let cases: Vec<(&str, Vec<f32>, Vec<usize>)> = vec![
        ("nan", vec![f32::NAN, 0.25, 0.25], vec![0, 1]),
        ("inf", vec![f32::INFINITY, 0.25, 0.25], vec![0, 1]),
        ("neginf", vec![f32::NEG_INFINITY, 0.25, 0.25], vec![0, 1]),
        ("mixed", vec![0.5, f32::NAN, f32::INFINITY], vec![0, 1, 2]),
        ("neg cancel", vec![0.75, -0.75, 0.25], vec![0, 1]),
    ];
    for (label, pr, sel) in cases {
        let mut w = vec![0.0f32; sel.len()];
        let sum = renorm(&pr, &sel, &mut w);
        let (rw, rsum) = renorm_ref(&pr, &sel);
        assert_eq!(sum.to_bits(), rsum.to_bits(), "{label}: 和が違う");
        assert!(
            !(sum.is_finite() && sum > 0.0),
            "{label}: 一様に落ちる条件の入力なのに和が正: {sum}"
        );
        expect_bits(&w, &rw, &label);
        let u = 1.0f32 / sel.len() as f32;
        for (i, v) in w.iter().enumerate() {
            assert_eq!(v.to_bits(), u.to_bits(), "{label}: w[{i}] が一様でない");
        }
    }
}

/// 有限・正の和では `w[i] = pr[i] / sum` をビット一致で書き、重みの和は 1。
#[test]
fn renorm_finite_positive_matches_sequential_sum() {
    let sets: Vec<Vec<f32>> = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.25, 0.25, 0.25, 0.25],
        vec![f32::MIN_POSITIVE, 0.0, 0.0, 0.0],
        vec![1.0e-38, 1.0e-38, 1.0e-38, 1.0e-38],
        vec![0.5, 0.25, 0.125, 0.0625],
    ];
    for pr in sets {
        for k in 1..=pr.len() {
            let sel: Vec<usize> = (0..k).collect();
            let mut w = vec![0.0f32; k];
            let sum = renorm(&pr, &sel, &mut w);
            let (rw, rsum) = renorm_ref(&pr, &sel);
            assert_eq!(sum.to_bits(), rsum.to_bits(), "和: pr={pr:?} k={k}");
            expect_bits(&w, &rw, "renorm 重み");
            let mut ws = 0.0f32;
            for v in w.iter() {
                ws += *v;
            }
            assert!(
                (ws - 1.0f32).abs() <= 2.0 * f32::EPSILON,
                "重みの和が 1 から外れた: {ws} (pr={pr:?} k={k})"
            );
        }
    }
}

/// 介入で支配 expert を切ったときの「選択が全部確率 0」= task 217 の形。
///
/// 極端な logits で softmax がアンダーフローすると、無効化されていない
/// 下位 expert の確率は厳密に 0 になる。そこで mask 付き top-k と再正規化を
/// 組み合わせると和 0 → 一様に落ちる (0/0 の NaN を出さない)。
#[test]
fn masked_underflow_selection_renormalizes_uniformly() {
    let logits = [0.0f32, -1.0e4, -1.0e4, -1.0e4];
    let probs = softmax_ref(&logits);
    assert_eq!(probs[0], 1.0, "前提: expert 0 が確率 1");
    assert_eq!(probs[1], 0.0, "前提: 残りは厳密に 0");
    // expert 0 を無効化 (bit 1 = 無効)。残りは {1,2,3} で全部確率 0。
    let mask = [1u64];
    let sel = topk_mask(&probs, 2, &mask);
    assert_eq!(sel, vec![1, 2], "無効 expert を除いた同値選択");
    let mut w = vec![0.0f32; 2];
    let sum = renorm(&probs, &sel, &mut w);
    assert_eq!(sum.to_bits(), 0.0f32.to_bits(), "和は 0");
    for (i, v) in w.iter().enumerate() {
        assert_eq!(v.to_bits(), 0.5f32.to_bits(), "w[{i}] が一様でない: {v}");
    }
    assert!(w.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// 3. moe_ffn: 境界 index / 同値 logits / 重複重み
// ---------------------------------------------------------------------------

/// k=1 で 0 番だけ / 最終 expert だけが選ばれる形。重みは 1.0。
#[test]
fn moe_ffn_single_expert_at_each_boundary() {
    let ne = 6usize;
    // 0 番だけが最大。
    let mut logits = vec![-1000.0f32; ne];
    logits[0] = 1.0;
    let h = Harness::new(&logits);
    let out = h.run(1, true);
    let (sel, w, want) = h.expect(1, true);
    assert_eq!(sel, vec![0]);
    assert_eq!(w[0], 1.0);
    expect_bits(&out, &want, "k=1 expert 0");
    assert_eq!(out[0].to_bits(), gain().to_bits());
    assert!(out[1..].iter().all(|v| v.to_bits() == 0.0f32.to_bits()));

    // 最終 expert だけが最大 (n_expert-1 の境界)。
    let mut logits = vec![-1000.0f32; ne];
    logits[ne - 1] = 1.0;
    let h = Harness::new(&logits);
    let out = h.run(1, true);
    let (sel, _w, want) = h.expect(1, true);
    assert_eq!(sel, vec![ne - 1]);
    expect_bits(&out, &want, "k=1 最終 expert");
    assert_eq!(out[ne - 1].to_bits(), gain().to_bits());
    assert!(out[..ne - 1].iter().all(|v| v.to_bits() == 0.0f32.to_bits()));

    // n_expert = 1 (0 番 == 最終 expert)。
    let h = Harness::new(&[3.0]);
    let out = h.run(1, true);
    assert_eq!(out[0].to_bits(), gain().to_bits(), "n_expert=1 の蓄積");
}

/// top-2 が {0, n_expert-1} のとき、重みが **expert index** に付くこと。
///
/// slot 位置 (0,1) を expert index と取り違える実装では、重みの大きい方が
/// expert 1 に足されるので out[1] が非ゼロになり、この検査が落ちる。
#[test]
fn moe_ffn_weights_bind_to_expert_index_not_slot() {
    let ne = 4usize;
    let logits = [2.0f32, -1000.0, -1000.0, 3.0];
    let h = Harness::new(&logits);
    let out = h.run(2, true);
    let (sel, w, want) = h.expect(2, true);
    assert_eq!(sel, vec![0, ne - 1], "前提: 選ばれるのは両端");
    assert_ne!(w[0].to_bits(), w[1].to_bits(), "前提: 重みが違う");
    expect_bits(&out, &want, "両端 top-2");
    assert_eq!(out[0].to_bits(), (w[0] * gain()).to_bits());
    assert_eq!(out[ne - 1].to_bits(), (w[1] * gain()).to_bits());
    assert_eq!(out[1].to_bits(), 0.0f32.to_bits(), "expert 1 に漏れている");
    assert_eq!(out[2].to_bits(), 0.0f32.to_bits(), "expert 2 に漏れている");
    // 昇順の逐次加算 (0 → 3) と一致する。
    let manual = (w[0] * gain()) + (w[1] * gain());
    assert_eq!(out[0] + out[ne - 1], manual);
}

/// 同値 logits は小さい index から選ばれ、重みは一様 (1/k)。
#[test]
fn moe_ffn_identical_logits_pick_lowest_indices() {
    let ne = 5usize;
    let logits = vec![1.25f32; ne];
    for k in 1..=ne {
        let h = Harness::new(&logits);
        let out = h.run(k, true);
        let (sel, w, want) = h.expect(k, true);
        assert_eq!(sel, (0..k).collect::<Vec<_>>(), "k={k}: 同値の選択");
        // 重みは一様 (1/k) に丸まる (softmax の確率を再正規化するので 1 ulp は動く)。
        let u = 1.0f32 / k as f32;
        let mut ws = 0.0f32;
        for v in &w {
            assert!(
                (v - u).abs() <= 2.0 * f32::EPSILON,
                "k={k}: 一様から外れた {v} (1/k={u})"
            );
            ws += *v;
        }
        assert!((ws - 1.0).abs() <= 2.0 * f32::EPSILON, "k={k}: 和 {ws}");
        expect_bits(&out, &want, &format!("同値 k={k}"));
    }
    // 最終 expert だけが同値の塊の外にある形 (境界を含む同値)。
    let mut logits = vec![0.0f32; ne];
    logits[0] = 2.0;
    logits[ne - 1] = 2.0;
    let h = Harness::new(&logits);
    let out = h.run(1, true);
    let (sel, _w, want) = h.expect(1, true);
    assert_eq!(sel, vec![0], "同値は 0 番が勝つ");
    expect_bits(&out, &want, "境界の同値 k=1");
}

/// 2 つの expert が同じ重み行列でも、それぞれの重みで 2 回足される。
#[test]
fn moe_ffn_duplicate_expert_weights_both_contribute() {
    let ne = 4usize;
    let logits = [1.0f32, -1000.0, -1000.0, 2.0];
    let mut h = Harness::new(&logits);
    h.share_weights(0, ne - 1);
    // 同じ出力位置に足すため、最終 expert の down も 0 番の行へ向ける。
    for i in 0..ne {
        h.down_exps[(ne - 1) * ne + i] = h.down_exps[i];
    }
    let out = h.run(2, true);
    let probs = softmax_ref(&logits);
    let sel = topk_ref(&probs, 2);
    let (w, _) = renorm_ref(&probs, &sel);
    assert_eq!(sel, vec![0, ne - 1]);
    // 0 番の署名 (j=0) に 2 本ぶんが昇順で足される。
    let mut want = vec![0.0f32; ne];
    let a = gain();
    for (t, _) in sel.iter().enumerate() {
        want[0] += w[t] * a;
    }
    expect_bits(&out, &want, "重複重みの 2 回加算");
    assert_ne!(want[0].to_bits(), (w[0] * a).to_bits(), "前提: 1 本ぶんと違う");
}

/// 確率が厳密に 0 の expert は重み 0 で足され、出力を 1 ビットも動かさない。
#[test]
fn moe_ffn_zero_probability_experts_add_exactly_zero() {
    let ne = 4usize;
    let logits = [0.0f32, -1.0e4, -1.0e4, -1.0e4];
    let h = Harness::new(&logits);
    let out = h.run(ne, true);
    let probs = softmax_ref(&logits);
    assert_eq!(probs[0], 1.0);
    for p in &probs[1..] {
        assert_eq!(p.to_bits(), 0.0f32.to_bits(), "前提: アンダーフローで 0");
    }
    let (sel, w, want) = h.expect(ne, true);
    assert_eq!(sel, (0..ne).collect::<Vec<_>>());
    assert_eq!(w[0], 1.0);
    assert!(w[1..].iter().all(|v| *v == 0.0));
    expect_bits(&out, &want, "0 確率 expert を含む k=n");
    assert_eq!(out[0].to_bits(), gain().to_bits());
    assert!(out[1..].iter().all(|v| v.to_bits() == 0.0f32.to_bits()));
    // norm_topk_prob=false でも確率 0 の expert は 0 のまま。
    let out = h.run(ne, false);
    let (_, _, want) = h.expect(ne, false);
    expect_bits(&out, &want, "0 確率 expert (再正規化なし)");
}

/// k = n_expert の全選択で、重みの和が 1・蓄積が昇順の逐次和と一致する。
#[test]
fn moe_ffn_k_equals_n_expert_accumulates_all_in_index_order() {
    let ne = 8usize;
    let logits: Vec<f32> = (0..ne).map(|i| (i as f32) * 0.5 - 1.75).collect();
    let h = Harness::new(&logits);
    let out = h.run(ne, true);
    let (sel, w, want) = h.expect(ne, true);
    assert_eq!(sel, (0..ne).collect::<Vec<_>>());
    let mut ws = 0.0f32;
    for v in &w {
        ws += *v;
    }
    assert!((ws - 1.0).abs() <= 2.0 * f32::EPSILON);
    expect_bits(&out, &want, "k=n 全選択");
}

/// k が範囲外なら panic する (OOB 読み出しに進まない)。
#[test]
#[should_panic(expected = "範囲外")]
fn moe_ffn_rejects_k_zero() {
    let h = Harness::new(&[0.0f32, 1.0, 2.0]);
    let _ = h.run(0, true);
}

#[test]
#[should_panic(expected = "範囲外")]
fn moe_ffn_rejects_k_above_n_expert() {
    let h = Harness::new(&[0.0f32, 1.0, 2.0]);
    let _ = h.run(4, true);
}

// ---------------------------------------------------------------------------
// 4. ルータの選択関数 (公開面) の境界
// ---------------------------------------------------------------------------

/// 3 実装 (nth / 挿入法 / 走査) が、0 と最終 index を含む同値・0 確率の
/// 入力で同じ答えを返し、選択が常に範囲内・重複なし・昇順であること。
#[test]
fn topk_implementations_agree_on_boundary_and_zero_rows() {
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("all zero", vec![0.0f32; 8]),
        ("first only", vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("last only", vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ("ends tie", vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]),
        ("underflow", vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("neginf", vec![0.5, f32::NEG_INFINITY, 0.25, -1.0, 0.0, 0.0, 0.0, 0.75]),
        ("subnormal", vec![
            f32::MIN_POSITIVE / 4.0,
            0.0,
            f32::MIN_POSITIVE / 8.0,
            0.0,
            0.0,
            0.0,
            0.0,
            f32::MIN_POSITIVE / 16.0,
        ]),
    ];
    for (label, probs) in cases {
        let n = probs.len();
        for k in 1..=n {
            let a = topk(&probs, k);
            let b = topk_fast(&probs, k);
            let c = topk_scan(&probs, k);
            assert_valid_selection(&a, n, k, &format!("{label}/nth k={k}"));
            assert_valid_selection(&b, n, k, &format!("{label}/fast k={k}"));
            assert_valid_selection(&c, n, k, &format!("{label}/scan k={k}"));
            assert_eq!(a, c, "{label}: nth と走査が違う (k={k})");
            assert_eq!(b, c, "{label}: 挿入法と走査が違う (k={k})");
            assert_eq!(a, topk_ref(&probs, k), "{label}: 参照と違う (k={k})");
        }
    }
}

/// バッチ経路 (block / fast / mask) が 1 行ずつとビット一致すること。
#[test]
fn topk_rows_batch_matches_per_row_on_degenerate_rows() {
    let ne = 8usize;
    let rows: Vec<Vec<f32>> = vec![
        vec![0.0f32; ne],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let nt = rows.len();
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let mask = [0b1000_0001u64]; // expert 0 と 7 を無効化
    for &k in &[1usize, 2, 4] {
        for &fast in &[false, true] {
            for block in [None, Some(1usize), Some(3)] {
                for m in [None, Some(&mask[..])] {
                    let (sels, w) = topk_rows(&flat, ne, k, block, fast, m);
                    assert_eq!(sels.len(), nt * k);
                    assert_eq!(w.len(), nt * k);
                    for t in 0..nt {
                        let pr = &flat[t * ne..(t + 1) * ne];
                        let want_sel = match m {
                            Some(mm) => topk_mask(pr, k, mm),
                            None => topk_ref(pr, k),
                        };
                        let got = &sels[t * k..(t + 1) * k];
                        assert_eq!(
                            got, &want_sel[..],
                            "row {t} k={k} fast={fast} block={block:?} mask={}",
                            m.is_some()
                        );
                        let (want_w, _) = renorm_ref(pr, &want_sel);
                        expect_bits(
                            &w[t * k..(t + 1) * k],
                            &want_w,
                            &format!("row {t} 重み k={k} block={block:?}"),
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 重複 expert の蓄積 (grouped CPU GEMM)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f32 {
        let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (2.0 * v - 1.0) as f32
    }
}

/// Q8_0 の 1 expert ぶん (n_out 行) を決定的に作る。
fn build_q8_expert(n_in: usize, n_out: usize, rng: &mut Rng) -> Vec<u8> {
    let ty = GgmlType::Q8_0;
    let rb = (n_in / ty.blck_size()) * ty.type_size();
    let mut b = vec![0u8; rb * n_out];
    for row in b.chunks_mut(rb) {
        for blk in row.chunks_mut(ty.type_size()) {
            // d = 2^-7 (有限で穏当なスケール)、残りは int8 の量子値。
            blk[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
            for q in blk[2..].iter_mut() {
                *q = (rng.next_u64() >> 40) as u8;
            }
        }
    }
    b
}

/// 同じ expert を複数トークンが選んでも (重複)、トークンごとの出力が
/// 独立の参照実装とビット一致し、0 番と最終 expert の重みが正しく引かれる。
#[test]
fn grouped_experts_dedup_with_boundary_indices() {
    let ty = GgmlType::Q8_0;
    let (n_in, n_out, n_expert) = (64usize, 3usize, 512usize);
    let nt = 3usize;
    let mut rng = Rng(0x3252_0001);
    let used = [0usize, 7, n_expert - 1];
    let mut experts: Vec<Vec<u8>> = vec![Vec::new(); n_expert];
    for &e in &used {
        experts[e] = build_q8_expert(n_in, n_out, &mut rng);
    }
    let wref: Vec<&[u8]> = experts.iter().map(|v| v.as_slice()).collect();
    let xs: Vec<f32> = (0..nt * n_in).map(|_| rng.unit()).collect();

    // トークン 0 → {0, 511} / トークン 1 → {7, 511} / トークン 2 → {0}
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
    by_expert[0].push((0, 0));
    by_expert[n_expert - 1].push((0, 1));
    by_expert[7].push((1, 0));
    by_expert[n_expert - 1].push((1, 1));
    by_expert[0].push((2, 0));

    let batch = build_grouped_batch(&by_expert, &xs, n_in, n_out).expect("batch");
    assert_eq!(batch.m_total, 5);
    // m の降順・同 m は expert 昇順。
    let got: Vec<(usize, usize)> = batch
        .segs
        .iter()
        .map(|s| (s.expert as usize, s.m as usize))
        .collect();
    assert_eq!(got, vec![(0, 2), (n_expert - 1, 2), (7, 1)]);

    let mut outs = vec![0.0f32; batch.outs_len(n_out)];
    grouped_expert_gemm_cpu(ty, &wref, n_in, n_out, &batch.segs, &batch.xs, &mut outs)
        .expect("gemm");

    // 参照: segment の行 → トークンに戻して、dequant + f32 逐次内積。
    let rb = (n_in / ty.blck_size()) * ty.type_size();
    for s in &batch.segs {
        let ei = s.expert as usize;
        let (m, x0, o0) = (s.m as usize, s.x_off as usize, s.out_off as usize);
        for r in 0..n_out {
            let w = dequant_row(ty, &experts[ei][r * rb..(r + 1) * rb], n_in);
            for t in 0..m {
                let xb = &batch.xs[x0 + t * n_in..x0 + (t + 1) * n_in];
                let mut acc = 0.0f32;
                for i in 0..n_in {
                    acc += w[i] * xb[i];
                }
                let got = outs[o0 + t * n_out + r];
                assert_eq!(
                    got.to_bits(),
                    acc.to_bits(),
                    "expert {ei} row {r} 行 {t}: {got} != {acc}"
                );
            }
        }
    }
    // 重複トークン: トークン 0 と 1 は最終 expert の segment に両方載る。
    let last = batch
        .segs
        .iter()
        .find(|s| s.expert as usize == n_expert - 1)
        .expect("最終 expert の segment");
    assert_eq!(last.m, 2, "重複 expert の segment 行数");
    // トークン 0 の入力は segment の 0 行目、トークン 1 は 1 行目に gather される。
    let x0 = last.x_off as usize;
    expect_bits(
        &batch.xs[x0..x0 + n_in],
        &xs[0..n_in],
        "最終 expert の 1 行目 = トークン 0",
    );
    expect_bits(
        &batch.xs[x0 + n_in..x0 + 2 * n_in],
        &xs[n_in..2 * n_in],
        "最終 expert の 2 行目 = トークン 1",
    );
}

/// segment の expert index が重み表の外・重み長が 1 expert ぶんと違う形は
/// Err で止まる (OOB 読み出しをしない)。
#[test]
fn grouped_experts_reject_out_of_range_weight() {
    let ty = GgmlType::Q8_0;
    let (n_in, n_out) = (64usize, 2usize);
    let mut rng = Rng(0x3252_0002);
    let e0 = build_q8_expert(n_in, n_out, &mut rng);
    let xs = vec![0.5f32; n_in];

    // weights が 1 本しか無いのに segment が expert 3 を指す。
    let segs = vec![Segment {
        expert: 3,
        m: 1,
        x_off: 0,
        out_off: 0,
    }];
    let wref: Vec<&[u8]> = vec![e0.as_slice()];
    let mut outs = vec![0.0f32; n_out];
    assert!(
        grouped_expert_gemm_cpu(ty, &wref, n_in, n_out, &segs, &xs, &mut outs).is_err(),
        "重み表の外の expert を通した"
    );

    // 重み長が 1 expert ぶんと違う。
    let short = vec![0u8; 16];
    let wref: Vec<&[u8]> = vec![short.as_slice()];
    let segs = vec![Segment {
        expert: 0,
        m: 1,
        x_off: 0,
        out_off: 0,
    }];
    assert!(
        grouped_expert_gemm_cpu(ty, &wref, n_in, n_out, &segs, &xs, &mut outs).is_err(),
        "短い重みを通した"
    );

    // u16 の上限 (65535) を expert index に持つ segment も、重み表が短ければ Err。
    let segs = vec![Segment {
        expert: u16::MAX,
        m: 1,
        x_off: 0,
        out_off: 0,
    }];
    let wref: Vec<&[u8]> = vec![e0.as_slice()];
    assert!(grouped_expert_gemm_cpu(ty, &wref, n_in, n_out, &segs, &xs, &mut outs).is_err());
}
