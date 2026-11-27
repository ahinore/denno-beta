//! task 1874: `denno_engine::tensor` の形状境界・正規化・softmax・数値安定性テスト。
//!
//! 対象は公開 API の純関数のみ (`softmax` / `rmsnorm` / `rmsnorm_into` /
//! `layernorm` / `silu_inplace` / `gelu_inplace` / `qknorm_rows_inplace` /
//! `add_bias`)。次を縛る:
//! - 境界形状: 長さ 0 / 1 / 奇数 / SIMD 幅の倍数でない長さ (3, 5, 7, 33, 65,
//!   127, 257) で出力長が保たれ、panic しない。
//! - 全ゼロ・定数ベクトル: softmax は一様、rmsnorm は 0 / ±1、layernorm は 0。
//! - 大きな振幅 (±1e4): softmax / rmsnorm / silu / gelu が NaN/Inf を出さない。
//! - 不変量: softmax の総和 1・シフト不変・置換共変・順序保存、rmsnorm の
//!   スケール不変・奇対称・RMS 1、silu の `silu(x) - silu(-x) == x`、
//!   gelu / silu の単調性。
//! - 同一入力の反復呼び出しでビット一致 (決定論)。
//!
//! CPU-only・高速。`cargo test --release -p denno-engine --test tensor_edge_1874`。

use denno_engine::tensor::{
    add_bias, gelu_inplace, layernorm, qknorm_rows_inplace, rmsnorm, rmsnorm_into, silu_inplace,
    softmax,
};

/// 絶対誤差で比較する。
#[track_caller]
fn approx(got: f32, want: f32, tol: f32, what: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got={got}, want={want}, tol={tol}"
    );
}

/// 相対誤差 (絶対下限 1) で比較する。
#[track_caller]
fn approx_rel(got: f32, want: f32, tol: f32, what: &str) {
    let scale = got.abs().max(want.abs()).max(1.0);
    assert!(
        (got - want).abs() <= tol * scale,
        "{what}: got={got}, want={want}, rel_tol={tol}"
    );
}

/// NaN / ±Inf が 1 つも無いことを確認する。
#[track_caller]
fn assert_finite(xs: &[f32], what: &str) {
    for (i, v) in xs.iter().enumerate() {
        assert!(v.is_finite(), "{what}: [{i}] が有限でない: {v}");
    }
}

/// ビット一致 (決定論) を確認する。
#[track_caller]
fn assert_bit_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さが違う");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: [{i}] が不一致: {x} vs {y}"
        );
    }
}

/// 決定論的な擬似乱数列 (外部 crate を使わない)。値域は概ね [-4, 4)。
fn pattern(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / 16_777_216.0; // [0, 1)
            (u - 0.5) * 8.0
        })
        .collect()
}

fn mean(xs: &[f32]) -> f32 {
    xs.iter().sum::<f32>() / xs.len() as f32
}

fn rms(xs: &[f32]) -> f32 {
    (xs.iter().map(|v| v * v).sum::<f32>() / xs.len() as f32).sqrt()
}

/// 形状境界で使う長さ。0 / 1 / 奇数 / SIMD 幅の倍数でない長さを含む。
const BOUNDARY_LENS: [usize; 12] = [0, 1, 2, 3, 5, 7, 16, 33, 64, 65, 127, 257];

// ---------------------------------------------------------------------------
// 形状境界
// ---------------------------------------------------------------------------

#[test]
fn shape_output_lengths_are_preserved() {
    for &n in &BOUNDARY_LENS {
        let x = pattern(n, n as u64 + 1);
        let w = vec![1.0f32; n];

        let mut s = x.clone();
        softmax(&mut s);
        assert_eq!(s.len(), n, "softmax の出力長 n={n}");

        let mut si = x.clone();
        silu_inplace(&mut si);
        assert_eq!(si.len(), n, "silu の出力長 n={n}");
        assert_finite(&si, "silu(境界長)");

        let mut ge = x.clone();
        gelu_inplace(&mut ge);
        assert_eq!(ge.len(), n, "gelu の出力長 n={n}");
        assert_finite(&ge, "gelu(境界長)");

        // cols=0 は chunks(0) が panic するので使わない。n=0 は cols=1 で通す。
        let cols = n.max(1);
        let r = rmsnorm(&x, &w, cols, 1e-6);
        assert_eq!(r.len(), n, "rmsnorm の出力長 n={n}");
        assert_finite(&r, "rmsnorm(境界長)");

        let mut rout = vec![f32::NAN; n];
        rmsnorm_into(&x, &w, cols, 1e-6, &mut rout);
        assert_bit_eq(&r, &rout, "rmsnorm_into と rmsnorm の一致");

        let lw = vec![1.0f32; cols];
        let lb = vec![0.0f32; cols];
        let l = layernorm(&x, &lw, &lb, cols, 1e-6);
        assert_eq!(l.len(), n, "layernorm の出力長 n={n}");
        assert_finite(&l, "layernorm(境界長)");
    }
}

#[test]
fn shape_empty_inputs_do_not_panic() {
    let mut empty: Vec<f32> = Vec::new();
    softmax(&mut empty);
    silu_inplace(&mut empty);
    gelu_inplace(&mut empty);
    assert!(empty.is_empty());

    let w: Vec<f32> = Vec::new();
    assert!(rmsnorm(&empty, &w, 1, 1e-6).is_empty());
    assert!(layernorm(&empty, &w, &w, 1, 1e-6).is_empty());
    add_bias(&mut empty, &w, 1);
    assert!(empty.is_empty());

    let mut q: Vec<f32> = Vec::new();
    qknorm_rows_inplace(&mut q, 0, 4, 8, &vec![1.0f32; 8], 1e-6);
    assert!(q.is_empty());
}

#[test]
fn shape_single_element_closed_forms() {
    let mut s = [3.5f32];
    softmax(&mut s);
    approx(s[0], 1.0, 0.0, "softmax(1 要素) は厳密に 1");

    let mut s = [1e4f32];
    softmax(&mut s);
    approx(s[0], 1.0, 0.0, "softmax(1 要素, 1e4) は厳密に 1");

    // rmsnorm([x], [w]) = sign(x) * w (eps を無視できる範囲)。
    let r = rmsnorm(&[3.0], &[2.0], 1, 1e-12);
    approx(r[0], 2.0, 1e-6, "rmsnorm(1 要素) の閉形式");

    let mut z = [0.0f32];
    silu_inplace(&mut z);
    assert_eq!(z[0].to_bits(), 0.0f32.to_bits(), "silu(0) は 0");
    let mut z = [0.0f32];
    gelu_inplace(&mut z);
    assert_eq!(z[0].to_bits(), 0.0f32.to_bits(), "gelu(0) は 0");

    let mut one = [1.0f32];
    silu_inplace(&mut one);
    approx(
        one[0],
        1.0 / (1.0 + (-1.0f32).exp()),
        1e-7,
        "silu(1) の閉形式",
    );
}

// ---------------------------------------------------------------------------
// softmax: 一様性・総和・不変量・安定性
// ---------------------------------------------------------------------------

#[test]
fn softmax_zero_and_constant_vectors_are_uniform() {
    for &n in &[1usize, 2, 3, 7, 33, 64, 127] {
        for &c in &[0.0f32, 7.5, -3.25, 1e4, -1e4] {
            let mut x = vec![c; n];
            softmax(&mut x);
            assert_finite(&x, "softmax(定数)");
            let sum: f32 = x.iter().sum();
            approx(sum, 1.0, 1e-5, "softmax(定数) の総和");
            for &v in &x {
                approx(v, 1.0 / n as f32, 1e-6, "softmax(定数) の各要素");
            }
        }
    }
}

#[test]
fn softmax_odd_and_non_simd_lengths_sum_to_one() {
    for &n in &[3usize, 5, 7, 33, 65, 127, 257] {
        let mut x = pattern(n, n as u64);
        softmax(&mut x);
        assert_finite(&x, "softmax(境界長)");
        let tol = if n >= 257 { 1e-5 } else { 1e-6 };
        approx(x.iter().sum::<f32>(), 1.0, tol, "softmax の総和");
        assert!(x.iter().all(|&v| v >= 0.0), "softmax が負になった n={n}");
    }
}

#[test]
fn softmax_large_magnitude_is_stable() {
    // ±1e4 の混在。max 減算により exp の引数は 0 以下に収まる。
    let mut x = vec![1e4f32, -1e4, 1e4, 0.0, -1e4, 5e3, -5e3];
    softmax(&mut x);
    assert_finite(&x, "softmax(±1e4)");
    approx(x.iter().sum::<f32>(), 1.0, 1e-6, "softmax(±1e4) の総和");
    // 最大値の位置 (同値 2 個) が最大確率を持ち、最小値はほぼ 0。
    assert_eq!(x[0].to_bits(), x[2].to_bits(), "softmax(±1e4) の同値");
    assert!(x[0] > x[3], "softmax(±1e4) の最大 > 0 入力");
    assert!(x[1] < 1e-6, "softmax(-1e4) はほぼ 0");
    assert!(x[4] < 1e-6, "softmax(-1e4) はほぼ 0");

    // f32 のほぼ上限でも NaN/Inf を出さない。
    let big = f32::MAX / 4.0;
    let mut y = vec![big, -big, big / 2.0, 0.0];
    softmax(&mut y);
    assert_finite(&y, "softmax(巨大値)");
    approx(y.iter().sum::<f32>(), 1.0, 1e-6, "softmax(巨大値) の総和");
}

#[test]
fn softmax_shift_invariance_is_bitwise_for_small_integers() {
    // 小さい整数 + 整数シフトは f32 で厳密なので、シフト不変がビット一致になる。
    let base = [3.0f32, 1.0, 2.0, -1.0, 0.0, 4.0, -2.0];
    let mut a = base.to_vec();
    softmax(&mut a);
    for &c in &[10.0f32, -10.0, 100.0, -100.0] {
        let mut b: Vec<f32> = base.iter().map(|v| v + c).collect();
        softmax(&mut b);
        assert_bit_eq(&a, &b, "softmax の整数シフト不変 (ビット)");
    }
}

#[test]
fn softmax_shift_invariance_holds_for_large_shift() {
    let base = pattern(65, 77);
    let mut a = base.clone();
    softmax(&mut a);
    for &c in &[1000.0f32, -1000.0, 1e4] {
        let mut b: Vec<f32> = base.iter().map(|v| v + c).collect();
        softmax(&mut b);
        assert_finite(&b, "softmax(シフト)");
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            approx(*q, *p, 1e-4, &format!("softmax のシフト不変 [{i}] c={c}"));
        }
    }
}

#[test]
fn softmax_is_permutation_covariant() {
    let n = 33usize;
    let base = pattern(n, 1234);
    let mut y = base.clone();
    softmax(&mut y);

    // 決定的な置換 (添字を 7 倍して mod n)。
    let perm: Vec<usize> = (0..n).map(|i| (i * 7) % n).collect();
    let mut xp: Vec<f32> = perm.iter().map(|&p| base[p]).collect();
    softmax(&mut xp);
    for (i, &p) in perm.iter().enumerate() {
        approx(xp[i], y[p], 1e-6, "softmax の置換共変");
    }
}

#[test]
fn softmax_preserves_order_and_is_monotonic() {
    let mut x = vec![-7.0f32, -3.0, -1.5, 0.0, 0.25, 2.0, 6.0, 11.0];
    let orig = x.clone();
    softmax(&mut x);
    for i in 1..x.len() {
        assert!(
            x[i] >= x[i - 1],
            "softmax が単調でない: {} < {} (入力 {} < {})",
            x[i],
            x[i - 1],
            orig[i],
            orig[i - 1]
        );
        assert!(x[i] > x[i - 1], "softmax が狭義単調でない i={i}");
    }
    // 同値入力は同値出力。
    let mut e = vec![2.0f32, 2.0, 2.0, 5.0];
    softmax(&mut e);
    assert_eq!(e[0].to_bits(), e[1].to_bits());
    assert_eq!(e[1].to_bits(), e[2].to_bits());
    assert!(e[3] > e[0]);
}

#[test]
fn softmax_is_bitwise_deterministic() {
    for &n in &[1usize, 3, 33, 127, 257] {
        let base = pattern(n, 900 + n as u64);
        let mut a = base.clone();
        let mut b = base.clone();
        softmax(&mut a);
        softmax(&mut b);
        assert_bit_eq(&a, &b, "softmax の反復ビット一致");
    }
}

// ---------------------------------------------------------------------------
// rmsnorm
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_all_zero_is_zero() {
    for &n in &[1usize, 3, 33, 257] {
        let x = vec![0.0f32; n];
        let w = vec![1.5f32; n];
        let r = rmsnorm(&x, &w, n, 1e-6);
        assert_finite(&r, "rmsnorm(全ゼロ)");
        for (i, &v) in r.iter().enumerate() {
            assert_eq!(v.to_bits(), 0.0f32.to_bits(), "rmsnorm(全ゼロ) [{i}]");
        }
    }
}

#[test]
fn rmsnorm_constant_vector_maps_to_sign() {
    for &c in &[2.0f32, -2.0, 1e4, -1e4] {
        let n = 7usize;
        let x = vec![c; n];
        let w = vec![1.0f32; n];
        let r = rmsnorm(&x, &w, n, 1e-8);
        assert_finite(&r, "rmsnorm(定数)");
        let want = c.signum();
        for &v in &r {
            approx(v, want, 1e-6, "rmsnorm(定数) の符号");
        }
    }
}

#[test]
fn rmsnorm_with_unit_weight_has_unit_rms() {
    for &n in &[3usize, 5, 7, 33, 65, 127, 257] {
        let x = pattern(n, 31 + n as u64);
        let w = vec![1.0f32; n];
        let r = rmsnorm(&x, &w, n, 1e-8);
        assert_finite(&r, "rmsnorm(RMS)");
        approx(rms(&r), 1.0, 1e-6, "rmsnorm 出力の RMS");
    }
}

#[test]
fn rmsnorm_is_scale_invariant() {
    let n = 65usize;
    let x = pattern(n, 4242);
    let w = pattern(n, 99)
        .iter()
        .map(|v| v.abs() + 0.5)
        .collect::<Vec<_>>();
    let base = rmsnorm(&x, &w, n, 1e-12);
    for &c in &[0.5f32, 2.0, 4.0, 1024.0] {
        let xs: Vec<f32> = x.iter().map(|v| v * c).collect();
        let r = rmsnorm(&xs, &w, n, 1e-12);
        assert_finite(&r, "rmsnorm(スケール)");
        for (i, (a, b)) in base.iter().zip(&r).enumerate() {
            approx_rel(*b, *a, 1e-5, &format!("rmsnorm のスケール不変 [{i}] c={c}"));
        }
    }
}

#[test]
fn rmsnorm_is_odd_symmetric() {
    let n = 33usize;
    let x = pattern(n, 555);
    assert!(x.iter().all(|v| *v != 0.0));
    let w = vec![1.3f32; n];
    let pos = rmsnorm(&x, &w, n, 1e-8);
    let neg_in: Vec<f32> = x.iter().map(|v| -v).collect();
    let neg = rmsnorm(&neg_in, &w, n, 1e-8);
    // 2 乗和が同一 → inv 同一 → 出力は符号だけ反転 (IEEE の符号反転は厳密)。
    for (i, (p, q)) in pos.iter().zip(&neg).enumerate() {
        assert_eq!(
            (-*p).to_bits(),
            q.to_bits(),
            "rmsnorm の奇対称 [{i}]: {p} vs {q}"
        );
    }
}

#[test]
fn rmsnorm_large_magnitude_is_stable() {
    for &n in &[3usize, 33, 257] {
        let mut x = vec![1e4f32; n];
        for (i, v) in x.iter_mut().enumerate() {
            if i % 2 == 1 {
                *v = -1e4;
            }
        }
        let w = vec![1.0f32; n];
        let r = rmsnorm(&x, &w, n, 1e-6);
        assert_finite(&r, "rmsnorm(±1e4)");
        approx(rms(&r), 1.0, 1e-5, "rmsnorm(±1e4) の RMS");
    }
}

#[test]
fn rmsnorm_is_bitwise_deterministic() {
    let n = 127usize;
    let x = pattern(n, 8080);
    let w = pattern(n, 8081);
    let a = rmsnorm(&x, &w, n, 1e-6);
    let b = rmsnorm(&x, &w, n, 1e-6);
    assert_bit_eq(&a, &b, "rmsnorm の反復ビット一致");
}

// ---------------------------------------------------------------------------
// layernorm
// ---------------------------------------------------------------------------

#[test]
fn layernorm_normalizes_mean_and_variance() {
    for &n in &[3usize, 5, 7, 33, 65, 127] {
        let x = pattern(n, 777 + n as u64);
        let w = vec![1.0f32; n];
        let b = vec![0.0f32; n];
        let r = layernorm(&x, &w, &b, n, 1e-8);
        assert_finite(&r, "layernorm");
        approx(mean(&r), 0.0, 1e-4, "layernorm 出力の平均");
        approx(rms(&r), 1.0, 1e-4, "layernorm 出力の分散 (RMS)");
    }
}

#[test]
fn layernorm_constant_vector_is_zero() {
    for &c in &[0.0f32, 3.5, -8.0, 1e4] {
        let n = 7usize;
        let x = vec![c; n];
        let w = vec![2.0f32; n];
        let b = vec![0.5f32; n];
        let r = layernorm(&x, &w, &b, n, 1e-6);
        assert_finite(&r, "layernorm(定数)");
        for (i, &v) in r.iter().enumerate() {
            approx(v, 0.5, 1e-6, &format!("layernorm(定数) [{i}]"));
        }
    }
}

#[test]
fn layernorm_large_magnitude_is_stable() {
    let n = 65usize;
    let x: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 1e4 } else { -1e4 })
        .collect();
    let w = vec![1.0f32; n];
    let b = vec![0.0f32; n];
    let r = layernorm(&x, &w, &b, n, 1e-6);
    assert_finite(&r, "layernorm(±1e4)");
    approx(mean(&r), 0.0, 1e-4, "layernorm(±1e4) の平均");
}

// ---------------------------------------------------------------------------
// silu / gelu
// ---------------------------------------------------------------------------

#[test]
fn silu_identity_symmetry_holds() {
    // silu(x) - silu(-x) = x (数学的恒等式)。
    for &x in &[-10.0f32, -3.0, -1.0, -0.5, 0.5, 1.0, 3.0, 10.0] {
        let mut p = [x];
        silu_inplace(&mut p);
        let mut q = [-x];
        silu_inplace(&mut q);
        approx(p[0] - q[0], x, 1e-4, "silu の奇対称恒等式");
    }
}

#[test]
fn silu_large_magnitude_saturates_finitely() {
    let mut x = [1e4f32, -1e4, 0.0, 1e3, -1e3];
    silu_inplace(&mut x);
    assert_finite(&x, "silu(±1e4)");
    approx(x[0], 1e4, 1.0, "silu(1e4) は x に飽和");
    approx(x[1], 0.0, 1e-6, "silu(-1e4) は 0 に飽和");
    assert_eq!(x[2].to_bits(), 0.0f32.to_bits());
}

#[test]
fn silu_is_monotonic_on_nonnegative_branch() {
    // silu は x≈-1.278 に極小を持つので全域単調ではない。x>=0 では狭義単調増加。
    let mut x = vec![0.0f32, 0.1, 0.5, 1.0, 3.0, 8.0, 20.0];
    silu_inplace(&mut x);
    assert_finite(&x, "silu(単調)");
    for i in 1..x.len() {
        assert!(x[i] > x[i - 1], "silu が狭義単調でない i={i}");
    }
    // 負側は極小値 ≈ -0.2785 で下から 0 に飽和する。
    let mut neg = vec![-20.0f32, -8.0, -3.0, -1.278, -0.1];
    silu_inplace(&mut neg);
    assert_finite(&neg, "silu(負側)");
    for (i, &v) in neg.iter().enumerate() {
        assert!((-0.28..=0.0).contains(&v), "silu の負側が範囲外 [{i}]: {v}");
    }
}

#[test]
fn gelu_large_magnitude_saturates_finitely() {
    let mut x = [1e4f32, -1e4, 0.0, 1e3, -1e3];
    gelu_inplace(&mut x);
    assert_finite(&x, "gelu(±1e4)");
    approx(x[0], 1e4, 1.0, "gelu(1e4) は x に飽和");
    approx(x[1], 0.0, 1e-3, "gelu(-1e4) は 0 に飽和");
    assert_eq!(x[2].to_bits(), 0.0f32.to_bits());
}

#[test]
fn gelu_is_monotonic_on_nonnegative_branch() {
    // tanh 近似 gelu も負側に平坦部を持つので、x>=0 の狭義単調性を見る。
    let mut x = vec![0.0f32, 0.1, 0.5, 1.0, 3.0, 8.0, 20.0];
    gelu_inplace(&mut x);
    assert_finite(&x, "gelu(単調)");
    for i in 1..x.len() {
        assert!(x[i] > x[i - 1], "gelu が狭義単調でない i={i}");
    }
    // 負側は ≈ -0.17 を下限に 0 へ飽和する。
    let mut neg = vec![-20.0f32, -8.0, -3.0, -0.75, -0.1];
    gelu_inplace(&mut neg);
    assert_finite(&neg, "gelu(負側)");
    for (i, &v) in neg.iter().enumerate() {
        assert!((-0.2..=0.0).contains(&v), "gelu の負側が範囲外 [{i}]: {v}");
    }
}

#[test]
fn activation_functions_are_bitwise_deterministic() {
    for &n in &[0usize, 1, 3, 33, 127, 257] {
        let base = pattern(n, 6161 + n as u64);
        let mut a = base.clone();
        let mut b = base.clone();
        silu_inplace(&mut a);
        silu_inplace(&mut b);
        assert_bit_eq(&a, &b, "silu の反復ビット一致");

        let mut a = base.clone();
        let mut b = base.clone();
        gelu_inplace(&mut a);
        gelu_inplace(&mut b);
        assert_bit_eq(&a, &b, "gelu の反復ビット一致");
    }
}

// ---------------------------------------------------------------------------
// qknorm / add_bias の形状境界
// ---------------------------------------------------------------------------

#[test]
fn qknorm_normalizes_each_head_segment() {
    let (rows, heads, dh) = (3usize, 4usize, 5usize);
    let width = heads * dh;
    let x0 = pattern(rows * width, 123);
    let mut x = x0.clone();
    let w = vec![1.0f32; dh];
    qknorm_rows_inplace(&mut x, rows, heads, dh, &w, 1e-8);
    assert_eq!(x.len(), x0.len(), "qknorm の形状維持");
    assert_finite(&x, "qknorm");
    for r in 0..rows {
        for h in 0..heads {
            let seg = &x[r * width + h * dh..][..dh];
            approx(rms(seg), 1.0, 1e-5, "qknorm 各ヘッドの RMS");
        }
    }
}

#[test]
fn add_bias_applies_per_row_and_preserves_shape() {
    let (rows, cols) = (4usize, 5usize);
    let mut x = vec![0.0f32; rows * cols];
    let bias = [1.0f32, -2.0, 3.5, 0.0, -0.25];
    add_bias(&mut x, &bias, cols);
    assert_eq!(x.len(), rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            approx(x[r * cols + c], bias[c], 0.0, "add_bias の行内加算");
        }
    }
}
