//! task 2842: RMSNorm / Softmax / SiLU / SwiGLU の極値での数値安定性の監査。
//!
//! 方針:
//! - 期待値は f64 の参照実装 (`*_ref`) と突き合わせる。許容は絶対 1e-4 + 相対 1e-5
//!   (AGENTS.md の標準)。極小 (1e-38 級) は絶対側だけで判定する。
//! - 有限値の通常経路は従来と 1 ビットも変えない (分岐は「非有限になった行」だけ)。
//!   このテストはその分岐が実際に発火する入力 (1e18 級の RMSNorm、全 -inf の
//!   softmax) を必ず含める。
//! - NaN / inf が 1 つでも出たら落とす。
//!
//! CPU のみ・環境変数・GPU・ファイルには触らない。

use denno_engine::model::expert_batch::silu_mul;
use denno_engine::model::hyper::silu as hyper_silu;
use denno_engine::tensor::{
    qknorm_rows_inplace, rmsnorm, rmsnorm_into, silu_inplace, softmax,
};

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

const ABS_TOL: f64 = 1e-4;
const REL_TOL: f64 = 1e-5;

fn close(got: f32, want: f64) -> bool {
    let d = (got as f64 - want).abs();
    d <= ABS_TOL + REL_TOL * want.abs()
}

fn assert_close(name: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: 長さ不一致");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{name}[{i}]: 非有限値 {g} (want {w})");
        assert!(
            close(*g, *w),
            "{name}[{i}]: got {g} want {w} (abs {})",
            (*g as f64 - *w).abs()
        );
    }
}

fn assert_finite_sum_one(name: &str, x: &[f32]) {
    let mut sum = 0.0f64;
    for (i, v) in x.iter().enumerate() {
        assert!(v.is_finite(), "{name}[{i}]: 非有限値 {v}");
        assert!(*v >= 0.0, "{name}[{i}]: 負の確率 {v}");
        sum += *v as f64;
    }
    assert!((sum - 1.0).abs() < 1e-5, "{name}: 合計 {sum} が 1 でない");
}

/// f64 の RMSNorm 参照 (2 乗和・rsqrt・乗算すべて f64)。
fn rmsnorm_ref(x: &[f32], w: &[f32], cols: usize, eps: f32) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    for (row_in, row_out) in x.chunks(cols).zip(out.chunks_mut(cols)) {
        let ss: f64 = row_in
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (ss + eps as f64).sqrt();
        for i in 0..cols {
            row_out[i] = row_in[i] as f64 * inv * w[i] as f64;
        }
    }
    out
}

fn silu_ref(x: f32) -> f64 {
    let x = x as f64;
    x / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// 1. Softmax
// ---------------------------------------------------------------------------

#[test]
fn softmax_huge_positive_shift_is_finite_and_normalized() {
    // +1e30 の同値は一様。max-shift 後は 0 で exp(0)=1。
    let mut x = vec![1e30f32, 1e30, 1e30];
    softmax(&mut x);
    assert_finite_sum_one("softmax(+1e30 equal)", &x);
    for (i, v) in x.iter().enumerate() {
        assert_close(&format!("softmax(+1e30)[{i}]"), &[*v], &[1.0 / 3.0]);
    }

    // +1e30 と -1e30 の混合: 大きい方だけが確率を持つ。
    let mut x = vec![1e30f32, -1e30, 1e30];
    softmax(&mut x);
    assert_finite_sum_one("softmax(+/-1e30)", &x);
    assert_close("softmax(+/-1e30)[0]", &[x[0]], &[0.5]);
    assert_eq!(x[1], 0.0);
    assert_close("softmax(+/-1e30)[2]", &[x[2]], &[0.5]);
}

#[test]
fn softmax_huge_negative_shift_is_finite_and_normalized() {
    let mut x = vec![-1e30f32, -1e30, -1e30, -1e30];
    softmax(&mut x);
    assert_finite_sum_one("softmax(-1e30 equal)", &x);
    for v in &x {
        assert!((*v - 0.25).abs() < 1e-6, "一様でない: {v}");
    }
}

#[test]
fn softmax_all_equal_values_is_uniform() {
    let mut x = vec![5.0f32; 7];
    softmax(&mut x);
    assert_finite_sum_one("softmax(equal 5.0)", &x);
    for v in &x {
        assert!((*v - 1.0 / 7.0).abs() < 1e-6);
    }
}

#[test]
fn softmax_single_finite_rest_neg_inf_is_one_hot() {
    // -inf はマスク。max = 2.0、他は exp(-inf)=0。
    let mut x = vec![f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY];
    softmax(&mut x);
    assert_finite_sum_one("softmax(one finite)", &x);
    assert_eq!(x[0], 0.0);
    assert!((x[1] - 1.0).abs() < 1e-6);
    assert_eq!(x[2], 0.0);
}

#[test]
fn softmax_all_neg_inf_does_not_produce_nan() {
    // 旧実装は -inf - (-inf) = NaN で全滅していた。一様分布に倒す。
    let mut x = vec![f32::NEG_INFINITY; 5];
    softmax(&mut x);
    assert_finite_sum_one("softmax(all -inf)", &x);
    for v in &x {
        assert!((*v - 0.2).abs() < 1e-6, "一様でない: {v}");
    }
}

#[test]
fn softmax_length_one_is_one() {
    let mut x = vec![3.0f32];
    softmax(&mut x);
    assert_finite_sum_one("softmax(len 1)", &x);
    assert!((x[0] - 1.0).abs() < 1e-6);

    let mut x = vec![f32::NEG_INFINITY];
    softmax(&mut x);
    assert_finite_sum_one("softmax(len 1, -inf)", &x);
    assert!((x[0] - 1.0).abs() < 1e-6);
}

#[test]
fn softmax_finite_path_matches_f64_reference() {
    // 通常値は f64 参照と一致 (分岐が有限経路の数値を変えないこと)。
    let x0 = [0.5f32, -1.25, 3.0, 0.0, 2.0];
    let mut x = x0.to_vec();
    softmax(&mut x);
    let m = x0.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let denom: f64 = x0.iter().map(|v| ((*v as f64) - m).exp()).sum();
    let want: Vec<f64> = x0.iter().map(|v| ((*v as f64) - m).exp() / denom).collect();
    assert_close("softmax(finite)", &x, &want);
}

// ---------------------------------------------------------------------------
// 2. RMSNorm
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_all_zero_is_zero_and_finite() {
    for eps in [1e-6f32, 1e-3, 1.0] {
        let x = vec![0.0f32; 16];
        let w = vec![1.0f32; 16];
        let out = rmsnorm(&x, &w, 16, eps);
        assert_close(&format!("rmsnorm(zeros, eps={eps})"), &out, &vec![0.0; 16]);
    }
}

#[test]
fn rmsnorm_tiny_subnormals_stay_finite() {
    // 1e-38 は f32 の最小正規値付近 (subnormal)。2 乗は f32 で 0 に潰れるが
    // eps が下限を支配するので参照と一致する。
    let x = vec![1e-38f32, -1e-38, 1e-38, 0.0];
    let w = vec![1.0f32; 4];
    let out = rmsnorm(&x, &w, 4, 1e-6);
    let want = rmsnorm_ref(&x, &w, 4, 1e-6);
    assert_close("rmsnorm(1e-38)", &out, &want);
    for v in &out {
        assert!(v.is_finite(), "非有限: {v}");
    }
}

#[test]
fn rmsnorm_huge_magnitudes_do_not_collapse_to_zero() {
    // |x| = 1e18 は f32 の 2 乗和 (1e36) が inf になる領域。旧実装は
    // inv = 1/sqrt(inf) = 0 で全 0 に潰れていた。f64 フォールバックで ~1 に戻る。
    let x = vec![1e18f32, -1e18, 1e18, -1e18];
    let w = vec![1.0f32; 4];
    let out = rmsnorm(&x, &w, 4, 1e-6);
    let want = rmsnorm_ref(&x, &w, 4, 1e-6);
    // 参照は ±1 相当。潰れ (0) を明示的に否定する。
    for (i, v) in out.iter().enumerate() {
        assert!(v.abs() > 0.5, "rmsnorm(1e18)[{i}] が潰れた: {v}");
    }
    assert_close("rmsnorm(1e18)", &out, &want);
}

#[test]
fn rmsnorm_overflow_row_does_not_poison_finite_rows() {
    // 同じバッチに通常行と溢れ行を混ぜ、行ごとに独立して正しいこと。
    let cols = 4usize;
    let mut x = vec![3.0f32, 4.0, 0.0, 0.0]; // 通常行
    x.extend_from_slice(&[1e18f32, 1e18, -1e18, -1e18]); // 溢れ行
    let w = vec![1.0f32; cols];
    let out = rmsnorm(&x, &w, cols, 1e-6);
    let want = rmsnorm_ref(&x, &w, cols, 1e-6);
    assert_close("rmsnorm(mixed rows)", &out, &want);
    // 通常行は旧来どおり: ss=(9+16)/4=6.25 → inv=1/2.5=0.4、out[1]=4*0.4=1.6。
    assert!((out[1] - 4.0 / (6.25f32).sqrt()).abs() < 1e-5);
}

#[test]
fn rmsnorm_varying_eps_matches_f64_reference() {
    let x = [1.5f32, -0.5, 2.25, 0.125, -3.0, 1.0];
    let w = [1.0f32, 0.5, 2.0, 1.0, 0.25, 1.5];
    for eps in [0.0f32, 1e-8, 1e-6, 1e-3, 1e-1, 1.0] {
        let out = rmsnorm(&x, &w, x.len(), eps);
        let want = rmsnorm_ref(&x, &w, x.len(), eps);
        assert_close(&format!("rmsnorm(eps={eps})"), &out, &want);
    }
}

#[test]
fn rmsnorm_into_matches_rmsnorm_including_overflow() {
    // 書き込み先版が同じ値 (通常行はビット一致、溢れ行は f64 フォールバック一致)。
    for x in [
        vec![3.0f32, 4.0, 1.0, -2.0],
        vec![1e18f32, -1e18, 1e18, 1e18],
        vec![0.0f32, 0.0, 0.0, 0.0],
    ] {
        let w = vec![1.0f32, 0.5, 2.0, 1.5];
        let a = rmsnorm(&x, &w, 4, 1e-6);
        let mut b = vec![f32::NAN; 4];
        rmsnorm_into(&x, &w, 4, 1e-6, &mut b);
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "rmsnorm_into が rmsnorm とビット不一致: x={x:?}"
        );
    }
}

#[test]
fn qknorm_rows_inplace_handles_overflow_per_head() {
    // ヘッド単位の RMSNorm。溢れるヘッドと通常ヘッドが混在しても独立に正しい。
    let (heads, dh, rows) = (2usize, 4usize, 1usize);
    let mut x = vec![1e18f32, -1e18, 1e18, -1e18, 3.0, 4.0, 0.0, 0.0];
    let w = [1.0f32, 1.0, 1.0, 1.0];
    let eps = 1e-6;
    let orig = x.clone();
    qknorm_rows_inplace(&mut x, rows, heads, dh, &w, eps);
    for h in 0..heads {
        let seg = &orig[h * dh..(h + 1) * dh];
        let want = rmsnorm_ref(seg, &w, dh, eps);
        assert_close(&format!("qknorm head {h}"), &x[h * dh..(h + 1) * dh], &want);
    }
    // 溢れヘッドが潰れていないこと。
    assert!(x[0].abs() > 0.5, "qknorm 溢れヘッドが潰れた: {}", x[0]);
}

// ---------------------------------------------------------------------------
// 3. SiLU / SwiGLU
// ---------------------------------------------------------------------------

#[test]
fn silu_boundary_values_match_f64_reference() {
    let vals = [-100.0f32, 0.0, 100.0, -1.0, 1.0];
    let mut x = vals.to_vec();
    silu_inplace(&mut x);
    let want: Vec<f64> = vals.iter().map(|v| silu_ref(*v)).collect();
    assert_close("silu_inplace(boundaries)", &x, &want);
    for v in &x {
        assert!(v.is_finite(), "非有限: {v}");
    }
    // -100 はアンダーフローで -0 になるが、0 との差は許容内。
    assert!(x[0].abs() <= 1e-4);
    assert!((x[2] - 100.0).abs() < 1e-3);
}

#[test]
fn hyper_silu_boundary_values_match_f64_reference() {
    let vals = [-100.0f32, 0.0, 100.0, -1.0, 1.0];
    let got: Vec<f32> = vals.iter().map(|v| hyper_silu(*v)).collect();
    let want: Vec<f64> = vals.iter().map(|v| silu_ref(*v)).collect();
    assert_close("hyper::silu(boundaries)", &got, &want);
    for v in &got {
        assert!(v.is_finite(), "非有限: {v}");
    }
}

#[test]
fn swiglu_silu_mul_boundary_values_match_f64_reference() {
    let g = [-100.0f32, 0.0, 100.0, -100.0, 100.0];
    let u = [1.0f32, 2.0, -3.0, 1e30, 1e30];
    let mut act = vec![f32::NAN; g.len()];
    silu_mul(&g, &u, &mut act);
    let want: Vec<f64> = g
        .iter()
        .zip(u.iter())
        .map(|(gv, uv)| silu_ref(*gv) * (*uv as f64))
        .collect();
    // 1e30 倍は絶対値が大きいので相対側で判定する。
    for (i, (a, w)) in act.iter().zip(want.iter()).enumerate() {
        assert!(a.is_finite(), "silu_mul[{i}]: 非有限 {a}");
        let d = (*a as f64 - w).abs();
        assert!(
            d <= ABS_TOL + REL_TOL * w.abs(),
            "silu_mul[{i}]: got {a} want {w}"
        );
    }
    // -100 * 1e30 は -0 近傍 (silu(-100) ≈ -3.7e-42)。
    assert!(act[3].abs() < 1e-4, "silu(-100)*1e30 が 0 近傍でない: {}", act[3]);
    // +100 * 1e30 は 100 * 1e30 に一致。
    assert!(act[4].is_finite() && act[4] > 0.0);
}
