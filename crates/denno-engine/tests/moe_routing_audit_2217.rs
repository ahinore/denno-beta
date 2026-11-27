//! task 2217: MoE ルータの数値安定性監査 (極値 logits の exp 桁あふれ・同値タイブレークの
//! 決定性・再正規化した top-k 重みの和) を、公開 API 越しに固定する。
//!
//! 何を見ているか:
//! - `denno_engine::tensor::softmax` は「最大値減算 → exp → 総和で除算」。logits が
//!   ±1e4 でも `v - max <= 0` なので exp は 1 を超えず、桁あふれ (inf) も NaN も出ない。
//!   この前提を直接叩いて固定する。
//! - `denno_engine::model::moe::moe_ffn` は logits -> softmax -> top-k -> 再正規化 ->
//!   expert FFN をこの順に回す。選択関数 (`select_topk*`) と再正規化
//!   (`router_renorm*`) は `pub(crate)` なので `tests/` からは直接呼べない。
//!   代わりに **expert の出力を観測可能な形に固定** し、出力から「どの expert が
//!   選ばれ、どの重みで足されたか」を読み取る。
//! - 期待値はこのファイル内の独立参照実装 (softmax / 走査 top-k / 再正規化) で作り、
//!   実装の関数を呼んで自分自身と比較しない。
//!
//! 観測の作り方 (n_embd = n_expert = ne, n_ffn = 1):
//! - `gate_inp` は全 0 + `gate_inp_bias = logits` → logits がそのまま手で読める
//!   (0.0 * x の逐次加算は厳密に 0.0、そこに bias を足すだけ)。
//! - expert e の FFN は `gate_exps[e][0] = [1.0, 0, ...]` / `up_exps[e][0] = [1.0, 0, ...]`
//!   / `down_exps[e][j] = (j == e)` なので `h = A * e_e`、`A = silu(x[0]) * x[0]`。
//! - よって `out[e] = weight_e * A` (未選択の expert は厳密に +0.0)。
//!
//! CPU のみ・単スレッド・決定論的。GPU / CUDA / ファイル / 環境変数は触らない。

use denno_engine::model::moe::{moe_ffn, MoeParams};
use denno_engine::tensor::softmax;

// ---------------------------------------------------------------------------
// 参照実装 (実装の関数を呼ばない)
// ---------------------------------------------------------------------------

/// 仕様の計算手順をそのまま f32 で書いた参照 softmax。
fn softmax_ref(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

/// 規則の参照実装: 走査を index 昇順に行い、厳密比較 `>` で更新する
/// (同値は小さい index が勝つ)。返り値は index 昇順。
fn topk_ref(probs: &[f32], k: usize) -> Vec<usize> {
    assert!(k >= 1 && k <= probs.len(), "k の範囲外");
    let mut used = vec![false; probs.len()];
    let mut sel = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<usize> = None;
        for i in 0..probs.len() {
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
        let b = best.expect("k <= n なので候補は残る");
        used[b] = true;
        sel.push(b);
    }
    sel.sort_unstable();
    sel
}

/// 規則の参照実装: 選択 index 昇順に逐次加算した和で割る。
/// 和が非有限 / 0 のときだけ一様 1/k へ落ちる (prefill の再正規化と同じ規則)。
fn renorm_ref(probs: &[f32], sel: &[usize]) -> Vec<f32> {
    let mut sum = 0.0f32;
    for &i in sel {
        sum += probs[i];
    }
    if sum.is_finite() && sum > 0.0 {
        sel.iter().map(|&i| probs[i] / sum).collect()
    } else {
        let u = 1.0f32 / sel.len().max(1) as f32;
        vec![u; sel.len()]
    }
}

/// 1 expert あたりの出力ゲイン `A = silu(2.0) * 2.0`。
/// 実装は `act[0] = 2.0` → `v/(1+exp(-v))` → `act[0] *= 2.0` の順なので同じ順で書く。
fn gain() -> f32 {
    let s = 2.0f32 / (1.0 + (-2.0f32).exp());
    s * 2.0
}

// ---------------------------------------------------------------------------
// 観測用の重み一式
// ---------------------------------------------------------------------------

struct Holder {
    x: Vec<f32>,
    gate_inp: Vec<f32>,
    bias: Vec<f32>,
    gate_exps: Vec<f32>,
    up_exps: Vec<f32>,
    down_exps: Vec<f32>,
}

impl Holder {
    /// `logits` がそのままルータ logits になる最小構成 (n_embd = n_expert = ne, n_ffn = 1)。
    fn new(logits: &[f32]) -> Self {
        let ne = logits.len();
        assert!(ne >= 1, "expert は 1 個以上");
        let mut x = vec![0.0f32; ne];
        x[0] = 2.0; // silu(2) * 2 = A (> 0, 非ゼロ)
        let mut gate_exps = vec![0.0f32; ne * ne];
        let mut up_exps = vec![0.0f32; ne * ne];
        let mut down_exps = vec![0.0f32; ne * ne];
        for e in 0..ne {
            gate_exps[e * ne] = 1.0; // [e][r=0][c=0]
            up_exps[e * ne] = 1.0;
            down_exps[e * ne + e] = 1.0; // h = A * e_e
        }
        Self {
            x,
            gate_inp: vec![0.0f32; ne * ne],
            bias: logits.to_vec(),
            gate_exps,
            up_exps,
            down_exps,
        }
    }

    fn params(&self, k: usize, norm: bool) -> MoeParams<'_> {
        let ne = self.bias.len();
        MoeParams {
            n_embd: ne,
            n_ffn: 1,
            n_expert: ne,
            n_expert_used: k,
            norm_topk_prob: norm,
            gate_inp: &self.gate_inp,
            gate_inp_bias: Some(&self.bias),
            gate_exps: &self.gate_exps,
            up_exps: &self.up_exps,
            down_exps: &self.down_exps,
            shexp_gate: None,
            shexp_up: None,
            shexp_down: None,
        }
    }

    fn run(&self, k: usize, norm: bool) -> Vec<f32> {
        let p = self.params(k, norm);
        let mut out = vec![0.0f32; self.x.len()];
        moe_ffn(&self.x, &p, &mut out);
        out
    }
}

/// ビット一致の比較 (差が出たら位置と bit も出す)。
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

/// 出力から「重みが非ゼロの選択 expert」を index 昇順で読む (未選択は +0.0)。
fn nonzero_indices(out: &[f32]) -> Vec<usize> {
    out.iter()
        .enumerate()
        .filter(|(_, &v)| v != 0.0)
        .map(|(i, _)| i)
        .collect()
}

/// 1 ケースを回して、選択・重み・出力の 3 つを参照と突き合わせる。
fn check_case(label: &str, logits: &[f32], k: usize) -> Vec<f32> {
    let ne = logits.len();
    let h = Holder::new(logits);
    let out = h.run(k, true);

    let mut probs = logits.to_vec();
    softmax_ref(&mut probs);
    let sel = topk_ref(&probs, k);
    assert_eq!(sel.len(), k, "{label}: 選択数");

    // 全出力が有限 (exp の桁あふれ / 0 除算が無い)。
    assert!(
        out.iter().all(|v| v.is_finite()),
        "{label}: 非有限の出力 {out:?}"
    );

    let w = renorm_ref(&probs, &sel);
    // 再正規化した重みの和は 1。丸めの累積だけを許す。
    let ws: f32 = w.iter().sum();
    let tol = 4.0 * k as f32 * f32::EPSILON;
    assert!(
        (ws - 1.0).abs() <= tol,
        "{label}: 重みの和 {ws} が 1 から {tol} 以上外れた"
    );

    let a = gain();
    let mut want = vec![0.0f32; ne];
    for (t, &i) in sel.iter().enumerate() {
        want[i] = w[t] * a;
    }
    expect_bits(&out, &want, label);

    // 決定論: 同じ入力を 3 回回してビット一致 (タイブレークを含む)。
    for r in 0..3 {
        let again = h.run(k, true);
        expect_bits(&again, &out, &format!("{label}/run{r}"));
    }
    out
}

// ---------------------------------------------------------------------------
// softmax の極値 (exp の桁あふれ)
// ---------------------------------------------------------------------------

/// ±1e4 が混在しても softmax は有限で、総和は 1、最大要素は 1 以下。
#[test]
fn softmax_plus_minus_1e4_is_finite_and_normalized() {
    let mut x = vec![1.0e4f32, -1.0e4, 5.0e3, -5.0e3, 0.0, 9.999e3, -9.999e3];
    let mut want = x.clone();
    softmax(&mut x);
    softmax_ref(&mut want);
    expect_bits(&x, &want, "softmax ±1e4");
    assert!(x.iter().all(|v| v.is_finite()), "{x:?}");
    assert!(x.iter().all(|&v| (0.0..=1.0).contains(&v)), "{x:?}");
    let s: f32 = x.iter().sum();
    assert!((s - 1.0).abs() <= 8.0 * f32::EPSILON, "総和 {s}");
}

/// 全要素が同じ極値なら差分 0 → exp(0) = 1 → 厳密に一様 1/n。
#[test]
fn softmax_all_equal_extremes_is_uniform() {
    for &v in &[1.0e4f32, -1.0e4, f32::MAX, -f32::MAX] {
        let mut x = vec![v; 5];
        softmax(&mut x);
        for (i, &p) in x.iter().enumerate() {
            assert_eq!(p.to_bits(), 0.2f32.to_bits(), "v={v} [{i}] = {p}");
        }
    }
}

/// 1 個だけ極端に大きい: その確率は厳密に 1、他は 0 (アンダーフロー)、NaN 無し。
#[test]
fn softmax_dominant_extreme_saturates_to_exact_one() {
    let mut x = vec![1.0e4f32, -1.0e4, 0.0, 3.0e3];
    softmax(&mut x);
    assert_eq!(x[0].to_bits(), 1.0f32.to_bits(), "{x:?}");
    for (i, &p) in x.iter().enumerate().skip(1) {
        assert_eq!(p.to_bits(), 0.0f32.to_bits(), "[{i}] = {p}");
        assert!(p.is_sign_positive(), "[{i}] が -0.0");
    }
    let s: f32 = x.iter().sum();
    assert_eq!(s.to_bits(), 1.0f32.to_bits());
}

/// 1 ULP 差の巨大 logits: 差は 1 に潰れず、順序も保たれる。
#[test]
fn softmax_one_ulp_apart_at_1e4_keeps_order() {
    let a = 1.0e4f32;
    let b = f32::from_bits(a.to_bits() + 1);
    let mut x = vec![a, b, -1.0e4];
    softmax(&mut x);
    assert!(x.iter().all(|v| v.is_finite()), "{x:?}");
    assert!(x[1] > x[0], "1 ULP の差が消えた: {:?}", x);
    assert!(x[0] > x[2]);
}

// ---------------------------------------------------------------------------
// moe_ffn 越しのルーティング (極値 logits)
// ---------------------------------------------------------------------------

/// ±1e4 の logits でも選択・重み・出力が有限で、参照とビット一致。
#[test]
fn moe_extreme_logits_route_and_stay_finite() {
    let logits = [1.0e4f32, -1.0e4, 1.0e4, -1.0e4, 1.0e4];
    let out = check_case("extreme", &logits, 3);
    // softmax = {1/3, 0, 1/3, 0, 1/3} → top-3 = {0, 2, 4}、重みは一様 1/3。
    assert_eq!(nonzero_indices(&out), vec![0, 2, 4]);
    let a = gain();
    for i in [0usize, 2, 4] {
        assert!(
            (out[i] - a / 3.0).abs() <= 4.0 * f32::EPSILON * a,
            "[{i}] {} != {}",
            out[i],
            a / 3.0
        );
    }
}

/// 同値の極値 (全部 1e4) は小さい index から k 個。重みは一様で和 1。
#[test]
fn moe_extreme_ties_take_lowest_indices() {
    let logits = [1.0e4f32; 8];
    let out = check_case("extreme_tie", &logits, 3);
    assert_eq!(nonzero_indices(&out), vec![0, 1, 2], "同値は小さい index");
    let a = gain();
    for &i in &[0usize, 1, 2] {
        assert!(
            (out[i] - a / 3.0).abs() <= 4.0 * f32::EPSILON * a,
            "[{i}] {} != {}",
            out[i],
            a / 3.0
        );
    }
}

/// 巨大な負の logits でも順序 (0 に近い方が勝つ) が保たれ、NaN にならない。
#[test]
fn moe_all_large_negative_logits_keep_ordering() {
    let logits = [-1.0e4f32, -9.999e3, -1.0e4, -2.0e4];
    let out = check_case("large_negative", &logits, 2);
    assert_eq!(nonzero_indices(&out), vec![0, 1]);
    assert!(out[1] > out[0], "順序が壊れた: {:?}", out);
}

/// 再正規化の和が 1 になることを、幅広い logits と k で確認する。
#[test]
fn renorm_weights_sum_to_one_sweep() {
    // 決定的な擬似乱数 (xorshift)。
    let mut seed = 0x2217_0000_0000_0001u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let ne = 64usize;
    for scale in [1.0f32, 30.0, 1.0e3, 1.0e4] {
        for &k in &[1usize, 2, 3, 8, 64] {
            let logits: Vec<f32> = (0..ne)
                .map(|_| ((next() >> 40) as f32 / 1.0e7 - 0.5) * 2.0 * scale)
                .collect();
            let out = check_case(&format!("sweep scale={scale} k={k}"), &logits, k);
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}

/// 非有限 logits (softmax が丸ごと壊れる入力) では再正規化が一様 1/k へ落ちる。
///
/// `prefill::router_renorm_sum` と同じ規則。有限 logits ではこの枝を通らないので
/// 通常経路の数値は 1 ビットも変わらない (上の各テストがビット一致で固定している)。
#[test]
fn all_nan_logits_fall_back_to_uniform_weights() {
    let logits = [f32::NAN; 6];
    let h = Holder::new(&logits);
    let out = h.run(3, true);
    assert!(
        out.iter().all(|v| v.is_finite()),
        "NaN logits で非有限の出力 {out:?}"
    );
    // 走査版 top-k は NaN 同士の比較が常に false なので先頭 k 個を選ぶ。
    assert_eq!(nonzero_indices(&out), vec![0, 1, 2]);
    let a = gain();
    for &i in &[0usize, 1, 2] {
        assert!(
            (out[i] - a / 3.0).abs() <= 4.0 * f32::EPSILON * a,
            "[{i}] {} != {}",
            out[i],
            a / 3.0
        );
    }
    // 決定論。
    let again = h.run(3, true);
    expect_bits(&again, &out, "nan/uniform");
}

/// 再正規化 off では softmax 確率そのもの (極値でも和は 1 以下で有限)。
#[test]
fn no_renorm_with_extreme_logits_stays_finite() {
    let logits = [1.0e4f32, -1.0e4, 1.0e4, -1.0e4];
    let h = Holder::new(&logits);
    let out = h.run(2, false);
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    let mut probs = logits.to_vec();
    softmax_ref(&mut probs);
    let sel = topk_ref(&probs, 2);
    assert_eq!(nonzero_indices(&out), sel);
    let a = gain();
    for (t, &i) in sel.iter().enumerate() {
        let want = probs[i] * a;
        assert_eq!(out[i].to_bits(), want.to_bits(), "[{t}] {i}");
    }
}
