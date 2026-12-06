//! task 4704: `denno_engine::tensor` の CPU 数学カーネル
//! (rmsnorm / rope / softmax / silu / matvec_bt / matvec_rows_bt / matmul /
//!  matmul_bt / Linear::apply_batch_bt) の数値・形状境界監査。
//!
//! 観点:
//! 1. 非 SIMD 倍数・奇数・素数次元 (1,3,7,15,17,31,33,63,65) で f64 参照と
//!    突き合わせ、SIMD/端数経路が参照から外れないこと。
//! 2. rmsnorm: 全ゼロ (eps=1e-6 / 0.0)、f32 の 2 乗和が +inf に溢れる
//!    巨大振幅 (1e19 × 8)、NaN / Inf 入力で panic しないこと。
//! 3. softmax: 空スライス、全 -inf、単一有限値、+1e30 の巨大正値。
//! 4. rope: pos = 0 / 65536 / 1_000_000、head_dim = 2,4,64,128、partial rotary。
//! 5. apply_batch_bt は各行が matvec_bt とビット一致すること (exactness 契約)。
//!
//! CPU-only・高速・決定論的。
//! `cargo test --release -p denno-engine --test tensor_ops_bounds_4704`。

use denno_engine::tensor::{
    matmul, matmul_bt, matvec_bt, matvec_rows_bt, matvec_rows_bt_into, rmsnorm, rmsnorm_into,
    rope_row, rope_rows, silu_inplace, softmax,
};
use denno_engine::{Linear, QuantMode};

/// 監査対象の非 SIMD 倍数・奇数・素数次元。
const LENS: [usize; 9] = [1, 3, 7, 15, 17, 31, 33, 63, 65];

/// 決定論的な f32 列 (LCG)。値域 [-1, 1)。
fn lcg_f32(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

/// f64 真値との比較 (絶対 1e-4 + 相対 1e-5)。
#[track_caller]
fn assert_close(got: f32, want: f64, ctx: &str) {
    assert!(got.is_finite(), "{ctx}: got が有限でない: {got}");
    let diff = (got as f64 - want).abs();
    let tol = 1e-4 + 1e-5 * want.abs();
    assert!(
        diff <= tol,
        "{ctx}: got={got} want(f64)={want} |diff|={diff} tol={tol}"
    );
}

#[track_caller]
fn assert_bit_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: 長さが違う");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: [{i}] がビット不一致: {a} vs {b}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. 奇数次元の matvec / matmul が f64 参照と一致し、行間ビット一致を保つ
// ---------------------------------------------------------------------------

#[test]
fn matvec_bt_odd_dims_match_f64_reference() {
    for &k in &LENS {
        for &n in &[1usize, 3, 7, 33] {
            let a = lcg_f32(k, 11 + k as u32);
            let b = lcg_f32(n * k, 29 + (k * 7 + n) as u32);
            let got = matvec_bt(&a, &b, k, n);
            assert_eq!(got.len(), n);
            for j in 0..n {
                let want: f64 = (0..k).map(|d| a[d] as f64 * b[j * k + d] as f64).sum();
                assert_close(got[j], want, &format!("matvec_bt k={k} n={n} j={j}"));
            }
        }
    }
}

#[test]
fn matvec_rows_bt_odd_dims_bit_exact_vs_matvec_bt() {
    for &k in &LENS {
        for &n in &[1usize, 3, 7] {
            for &m in &[1usize, 2, 3, 5] {
                let a = lcg_f32(m * k, 101 + (m * 131 + k) as u32);
                let b = lcg_f32(n * k, 211 + (n * 17 + k) as u32);
                let got = matvec_rows_bt(&a, &b, k, n, m);
                assert_eq!(got.len(), m * n);
                // 各行は単独 matvec_bt とビット一致 (exactness 契約)。
                for i in 0..m {
                    let row_a = &a[i * k..(i + 1) * k];
                    let want = matvec_bt(row_a, &b, k, n);
                    assert_bit_eq(
                        &got[i * n..(i + 1) * n],
                        &want,
                        &format!("matvec_rows_bt k={k} n={n} m={m} row={i}"),
                    );
                }
                // into 版も同一出力。
                let mut out = vec![f32::NAN; m * n];
                matvec_rows_bt_into(&a, &b, k, n, m, &mut out);
                assert_bit_eq(&out, &got, &format!("into k={k} n={n} m={m}"));
            }
        }
    }
}

#[test]
fn matmul_and_matmul_bt_odd_dims_match_f64_reference() {
    for &k in &LENS {
        for &(m, n) in &[(1usize, 1usize), (3, 1), (1, 7), (3, 7)] {
            // c[i,j] = sum_d a[i,k] * b[k,n]
            let a = lcg_f32(m * k, 7 + (m * 1000 + k) as u32);
            let b = lcg_f32(k * n, 13 + (k * 1000 + n) as u32);
            let got = matmul(&a, &b, m, k, n);
            assert_eq!(got.len(), m * n);
            for i in 0..m {
                for j in 0..n {
                    let want: f64 = (0..k)
                        .map(|d| a[i * k + d] as f64 * b[d * n + j] as f64)
                        .sum();
                    assert_close(
                        got[i * n + j],
                        want,
                        &format!("matmul m={m} k={k} n={n} ({i},{j})"),
                    );
                }
            }

            // c[i,j] = sum_d a[i,k] * b[j,k]  (b は [n,k])
            let bt = lcg_f32(n * k, 17 + (n * 1000 + k) as u32);
            let got_bt = matmul_bt(&a, &bt, m, k, n);
            assert_eq!(got_bt.len(), m * n);
            for i in 0..m {
                for j in 0..n {
                    let want: f64 = (0..k)
                        .map(|d| a[i * k + d] as f64 * bt[j * k + d] as f64)
                        .sum();
                    assert_close(
                        got_bt[i * n + j],
                        want,
                        &format!("matmul_bt m={m} k={k} n={n} ({i},{j})"),
                    );
                }
            }
        }
    }
}

#[test]
fn matvec_and_matmul_zero_dims_do_not_panic() {
    // 次元 0 は要素なしの正当な形。空 Vec を返し panic しない。
    assert!(matvec_bt(&[], &[], 0, 5).iter().all(|v| *v == 0.0));
    assert!(matmul(&[], &[], 0, 0, 0).is_empty());
    assert!(matmul(&[], &[], 3, 4, 0).is_empty());
    assert!(matmul_bt(&[], &[], 0, 4, 3).is_empty());
    let mut out = vec![9.0f32; 4];
    matvec_rows_bt_into(&[], &[], 0, 4, 1, &mut out);
    assert_eq!(out, vec![0.0; 4]);
}

// ---------------------------------------------------------------------------
// 2. rmsnorm の異常入力
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_zero_vector_is_finite_for_tiny_and_zero_eps() {
    for &eps in &[1e-6f32, 0.0f32] {
        for &cols in &LENS {
            let x = vec![0.0f32; cols];
            let w = vec![1.0f32; cols];
            let out = rmsnorm(&x, &w, cols, eps);
            assert_eq!(out.len(), cols);
            assert!(
                out.iter().all(|v| v.is_finite() && *v == 0.0),
                "rmsnorm 全ゼロ eps={eps} cols={cols} が 0 でない: {out:?}"
            );
        }
    }
}

#[test]
fn rmsnorm_large_magnitude_overflow_falls_back_to_f64() {
    // 1e19 × 8 要素: f32 の 2 乗和は 8e38 > f32::MAX で +inf に溢れる。
    // f64 フォールバック後、正規化結果は各要素 ≈ w (単位 RMS) になる。
    let cols = 8usize;
    let w = vec![1.0f32; cols];
    for &mag in &[1.0e19f32, 3.0e19f32] {
        let x = vec![mag; cols];
        let out = rmsnorm(&x, &w, cols, 0.0);
        let ss64: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / cols as f64;
        let inv = 1.0 / ss64.sqrt();
        for (i, v) in out.iter().enumerate() {
            assert!(v.is_finite(), "mag={mag} [{i}] が非有限: {v}");
            assert_close(
                *v,
                (mag as f64) * inv,
                &format!("rmsnorm large mag={mag} [{i}]"),
            );
        }
        // 単位 RMS 近傍 (≫0) に収まること = 全 0 潰れしていない。
        assert!(
            out.iter().all(|v| v.abs() > 0.5),
            "mag={mag}: 出力が潰れた: {out:?}"
        );
    }

    // 単一要素 1e19 は f32 でも 1e38 (< f32::MAX) で有限 → 通常経路。
    let one = rmsnorm(&[1.0e19f32], &[1.0], 1, 0.0);
    assert_close(one[0], 1.0, "rmsnorm 単一 1e19");
}

#[test]
fn rmsnorm_nan_inf_inputs_do_not_panic() {
    let cols = 4usize;
    let w = vec![1.0f32; cols];

    // NaN 入力: 該当要素は NaN 伝播、panic しない。
    let mut nan_in = vec![1.0f32; cols];
    nan_in[1] = f32::NAN;
    let out = rmsnorm(&nan_in, &w, cols, 1e-6);
    assert_eq!(out.len(), cols);
    assert!(
        out.iter().all(|v| !v.is_infinite()),
        "NaN 入力で inf が出た: {out:?}"
    );
    assert!(out[1].is_nan(), "NaN 入力が NaN 伝播しない: {out:?}");

    // +Inf 入力: inv=0 になり有限要素は 0、inf*0 は NaN。panic/UB は無い。
    let mut inf_in = vec![1.0f32; cols];
    inf_in[0] = f32::INFINITY;
    let out = rmsnorm(&inf_in, &w, cols, 1e-6);
    assert_eq!(out.len(), cols);
    assert!(
        out.iter().all(|v| v.is_finite() || v.is_nan()),
        "Inf 入力で inf が出た: {out:?}"
    );

    // into 版でも同じく panic しない (out 長不一致は assert で弾く契約)。
    let mut buf = vec![0.0f32; cols];
    rmsnorm_into(&nan_in, &w, cols, 1e-6, &mut buf);
    assert_eq!(buf.len(), cols);
}

// ---------------------------------------------------------------------------
// 3. softmax の境界
// ---------------------------------------------------------------------------

#[test]
fn softmax_empty_slice_is_noop() {
    let mut x: Vec<f32> = vec![];
    softmax(&mut x);
    assert!(x.is_empty());
}

#[test]
fn softmax_all_neg_inf_is_uniform() {
    for &n in &LENS {
        let mut x = vec![f32::NEG_INFINITY; n];
        softmax(&mut x);
        let want = 1.0 / n as f32;
        for (i, v) in x.iter().enumerate() {
            assert!(v.is_finite(), "n={n} [{i}] 非有限: {v}");
            assert!(
                (v - want).abs() < 1e-6,
                "n={n} [{i}] 一様でない: {v} != {want}"
            );
        }
        assert!(
            (x.iter().sum::<f32>() - 1.0).abs() < 1e-5,
            "n={n} 合計 != 1"
        );
    }
}

#[test]
fn softmax_single_finite_value_is_one() {
    let mut x = vec![5.0f32];
    softmax(&mut x);
    assert_eq!(x[0], 1.0);
}

#[test]
fn softmax_huge_positive_values_do_not_overflow() {
    // max-shift により +1e30 でも exp が溢れず有限・合計 1。
    let mut x = vec![1.0e30f32, 1.0e30, 0.0];
    softmax(&mut x);
    assert!(x.iter().all(|v| v.is_finite()), "1e30 で非有限: {x:?}");
    assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    // 0.0 は事実上 0 確率、上位 2 つはほぼ等確率。
    assert!(x[2] < 1e-6);
    assert!((x[0] - 0.5).abs() < 1e-5 && (x[1] - 0.5).abs() < 1e-5);

    // 単一の巨大値。
    let mut one = vec![1.0e30f32];
    softmax(&mut one);
    assert_eq!(one[0], 1.0);

    // -inf と有限値の混在: -inf 要素は 0、有限要素は 1。
    let mut mixed = vec![f32::NEG_INFINITY, 0.0];
    softmax(&mut mixed);
    assert_eq!(mixed[0], 0.0);
    assert!((mixed[1] - 1.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// 4. rope の位置・head_dim 境界
// ---------------------------------------------------------------------------

#[test]
fn rope_position_zero_is_identity_all_head_dims() {
    for &dh in &[2usize, 4, 64, 128] {
        for &heads in &[1usize, 2] {
            let width = heads * dh;
            let src = lcg_f32(width, 55 + (dh * 10 + heads) as u32);
            let mut x = src.clone();
            rope_rows(&mut x, 1, heads, dh, 0, 10_000.0);
            for (i, (a, b)) in x.iter().zip(&src).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "dh={dh} heads={heads} pos=0 [{i}] 恒等でない: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn rope_large_positions_preserve_norm_and_finiteness() {
    for &dh in &[2usize, 4, 64, 128] {
        for &pos in &[0usize, 65_536, 1_000_000] {
            let src = lcg_f32(dh, 77 + dh as u32 + pos as u32);
            let mut x = src.clone();
            rope_row(&mut x, 1, dh, pos, 10_000.0);
            assert!(
                x.iter().all(|v| v.is_finite()),
                "dh={dh} pos={pos} 非有限: {x:?}"
            );
            // 回転は直交写像 → ノルム保存 (大きな角度は f32 精度で僅かに緩める)。
            let n0: f32 = src.iter().map(|v| v * v).sum();
            let n1: f32 = x.iter().map(|v| v * v).sum();
            let tol = 1e-3 * n0.max(1.0);
            assert!(
                (n0 - n1).abs() <= tol,
                "dh={dh} pos={pos} ノルム保存でない: {n0} vs {n1}"
            );
        }
    }
}

#[test]
fn rope_partial_rotary_leaves_tail_untouched() {
    // 部分回転: head 幅 dh のうち先頭 n_rot だけを回し、残りはビット不変。
    let dh = 128usize;
    let n_rot = 64usize;
    let src = lcg_f32(dh, 909);
    let mut x = src.clone();
    rope_row(&mut x[..n_rot], 1, n_rot, 123_456, 10_000.0);
    // テールは 1 ビットも変わらない。
    for i in n_rot..dh {
        assert_eq!(x[i].to_bits(), src[i].to_bits(), "テール [{i}] が変化した");
    }
    // 先頭は回転しており、少なくとも一部が入力と異なる (恒等でない)。
    assert!(x[..n_rot]
        .iter()
        .zip(&src[..n_rot])
        .any(|(a, b)| a.to_bits() != b.to_bits()));
    // 部分回転もノルム保存。
    let n0: f32 = src[..n_rot].iter().map(|v| v * v).sum();
    let n1: f32 = x[..n_rot].iter().map(|v| v * v).sum();
    assert!(
        (n0 - n1).abs() <= 1e-3 * n0.max(1.0),
        "部分回転でノルム保存でない: {n0} vs {n1}"
    );
}

#[test]
fn rope_invalid_theta_is_identity_no_nan() {
    // theta <= 0 / NaN は回転せず恒等 (pos*inf=NaN を防ぐ契約)。
    for &theta in &[0.0f32, -1.0f32, f32::NAN] {
        let src = lcg_f32(8, 3);
        let mut x = src.clone();
        rope_row(&mut x, 1, 8, 1_000_000, theta);
        assert_bit_eq(&x, &src, &format!("theta={theta} 恒等"));
    }
}

// ---------------------------------------------------------------------------
// 5. silu の境界
// ---------------------------------------------------------------------------

#[test]
fn silu_extremes_are_finite() {
    let mut x = vec![0.0f32, 1e30, -1e30, 88.0, -88.0];
    silu_inplace(&mut x);
    assert!(x.iter().all(|v| v.is_finite()), "silu で非有限: {x:?}");
    assert_eq!(x[0], 0.0);
    // 大きな正値は恒等に近づき、大きな負値は 0 に近づく。
    assert!((x[1] - 1e30).abs() / 1e30 < 1e-3);
    assert!(x[2].abs() < 1e-3);
}

// ---------------------------------------------------------------------------
// 6. Linear::apply_batch_bt の exactness 契約 (奇数次元)
// ---------------------------------------------------------------------------

#[test]
fn apply_batch_bt_odd_dims_matches_matvec_bt_bit_exact() {
    for &k in &LENS {
        for &n in &[1usize, 3, 7, 33] {
            for &m in &[1usize, 2, 3] {
                let w = lcg_f32(n * k, 321 + (n * 100 + k) as u32);
                let a = lcg_f32(m * k, 401 + (m * 1000 + k) as u32);
                let lin = Linear::new(w.clone(), k, n, QuantMode::Fp32);
                let got = lin.apply_batch_bt(&a, m);
                assert_eq!(got.len(), m * n);
                for i in 0..m {
                    let row = &a[i * k..(i + 1) * k];
                    let want = matvec_bt(row, &w, k, n);
                    assert_bit_eq(
                        &got[i * n..(i + 1) * n],
                        &want,
                        &format!("apply_batch_bt k={k} n={n} m={m} row={i}"),
                    );
                }
            }
        }
    }
}
