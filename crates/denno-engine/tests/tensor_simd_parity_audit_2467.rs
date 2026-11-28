//! task 2467: `denno_engine::tensor` の CPU 数学プリミティブ
//! (Dot / Matvec / RMSNorm / Softmax) を、16 の倍数でない・奇数・素数の
//! 長さで f64 参照と突き合わせる SIMD/スカラー整合性の監査。
//!
//! 対象長: 1, 3, 7, 15, 17, 31, 33, 63, 65, 257, 2560。
//! - `i8_dot` (AVX2 / NEON dotprod / スカラー): 整数なので `i8_dot_scalar` と
//!   ビット一致し、i64 の f64 相当和とも厳密一致する。
//! - `matvec_bt` / `matvec_rows_bt` / `matvec_rows_bt_pair_into`: 各要素の
//!   d 昇順逐次累積という契約を、f64 真値との差 (絶対 1e-4 + 相対 1e-5) と、
//!   スカラー f32 参照との**ビット一致**の両方で縛る。奇数長の端数処理
//!   (SIMD のテール・JB ブロック端数・行レーンの端数) の取りこぼしを検出する。
//! - `rmsnorm` / `rmsnorm_into` / `softmax`: スカラー f32 実装を f64 真値と比較。
//!
//! 決定論・行チャンク不変・par/seq 一致は既存の契約なので、ここでは
//! 「どの長さでも f64 参照から外れない」ことと「SIMD がスカラー f32 と
//! ビット一致する」ことを固定する。
//!
//! CPU-only・高速。`cargo test --release -p denno-engine --test tensor_simd_parity_audit_2467`。

use denno_engine::tensor::{
    i8_dot, i8_dot_scalar, matvec_bt, matvec_rows_bt, matvec_rows_bt_into, rmsnorm, rmsnorm_into,
    softmax,
};

/// 監査対象の長さ。16 の倍数でない端数・素数・1 を含む。
const LENS: [usize; 11] = [1, 3, 7, 15, 17, 31, 33, 63, 65, 257, 2560];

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

/// 決定論的な i8 列 (LCG)。[-128, 127] の全範囲。
fn lcg_i8(len: usize, seed: u32) -> Vec<i8> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) % 256) as i32 as u8 as i8
        })
        .collect()
}

/// f64 真値との比較。標準の許容 (絶対 1e-4 + 相対 1e-5)。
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

/// ビット一致の確認 (決定論・スカラー f32 参照との一致)。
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
// f64 参照実装 (テスト専用・真値)
// ---------------------------------------------------------------------------

fn f64_dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

fn f64_matvec_rows(a: &[f32], b: &[f32], k: usize, n: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for d in 0..k {
                s += a[i * k + d] as f64 * b[j * k + d] as f64;
            }
            out[i * n + j] = s;
        }
    }
    out
}

/// スカラー f32 の d 昇順逐次累積 (契約の基準)。SIMD 版はこれとビット一致する。
#[inline(never)]
fn scalar_matvec_rows(a: &[f32], b: &[f32], k: usize, n: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for d in 0..k {
                s += a[i * k + d] * b[j * k + d];
            }
            out[i * n + j] = s;
        }
    }
    out
}

fn f64_rmsnorm(x: &[f32], w: &[f32], cols: usize, eps: f32) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    for (ri, ro) in x.chunks(cols).zip(out.chunks_mut(cols)) {
        let ss: f64 = ri.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / cols as f64;
        let inv = 1.0 / (ss + eps as f64).sqrt();
        for i in 0..cols {
            ro[i] = ri[i] as f64 * inv * w[i] as f64;
        }
    }
    out
}

fn f64_softmax(x: &[f32]) -> Vec<f64> {
    let max = x
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
    let exps: Vec<f64> = x.iter().map(|&v| ((v as f64) - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

// ---------------------------------------------------------------------------
// Dot (i8): SIMD は整数なので厳密一致
// ---------------------------------------------------------------------------

#[test]
fn i8_dot_simd_matches_scalar_and_f64_at_odd_lengths() {
    for &len in &LENS {
        let a = lcg_i8(len, 0x1234_5678 ^ len as u32);
        let b = lcg_i8(len, 0x9abc_def0 ^ (len as u32).wrapping_mul(31));
        let got = i8_dot(&a, &b);
        let scalar = i8_dot_scalar(&a, &b);
        assert_eq!(got, scalar, "i8_dot len={len}: SIMD とスカラーが不一致");
        // 整数の和は i64 で厳密。f64 真値とも一致する。
        let want: i64 = a.iter().zip(&b).map(|(&x, &y)| x as i64 * y as i64).sum();
        assert_eq!(got as i64, want, "i8_dot len={len}: f64 相当和と不一致");
    }
}

// ---------------------------------------------------------------------------
// Matvec: 単一行 (matvec_bt) を f64 と比較
// ---------------------------------------------------------------------------

#[test]
fn matvec_bt_matches_f64_at_odd_lengths() {
    for &k in &LENS {
        for &n in &[1usize, 3, 7, 17, 65] {
            let a = lcg_f32(k, 0x1111_0001 ^ k as u32);
            let b = lcg_f32(n * k, 0x2222_0002 ^ (k as u32).wrapping_mul(n as u32));
            let got = matvec_bt(&a, &b, k, n);
            let want = f64_matvec_rows(&a, &b, k, n, 1);
            for j in 0..n {
                assert_close(got[j], want[j], &format!("matvec_bt k={k} n={n} j={j}"));
            }
            // 出力先指定版も同一。
            let mut out = vec![0.0f32; n];
            denno_engine::tensor::matvec_bt_into(&a, &b, k, n, &mut out);
            assert_bit_eq(&out, &got, &format!("matvec_bt_into k={k} n={n}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Matvec: 複数行 (SIMD 経路) を f64 と比較 + スカラー f32 とビット一致
// ---------------------------------------------------------------------------

#[test]
fn matvec_rows_bt_simd_matches_f64_and_scalar_at_odd_lengths() {
    // (m, n) の組み合わせで以下を踏む:
    // - m=1 → matvec_bt 委譲、m=3/7 → 4 レーンの端数、m=8/16/32 → レーン倍数
    // - n<64 → small_n 経路、n=64 → vec ブロック境界、n=65/127/129 → 端数スカラー
    let shapes: [(usize, usize); 12] = [
        (1, 1),
        (3, 7),
        (7, 17),
        (8, 63),
        (15, 64),
        (16, 65),
        (17, 127),
        (31, 3),
        (32, 129),
        (33, 1),
        (33, 64),
        (33, 65),
    ];
    for &k in &LENS {
        for &(m, n) in &shapes {
            let a = lcg_f32(m * k, 0x3333_0003 ^ (k as u32).wrapping_mul(m as u32));
            let b = lcg_f32(n * k, 0x4444_0004 ^ (k as u32).wrapping_mul(n as u32));
            let got = matvec_rows_bt(&a, &b, k, n, m);
            // f64 真値との差 (標準許容)。
            let want64 = f64_matvec_rows(&a, &b, k, n, m);
            for idx in 0..m * n {
                assert_close(
                    got[idx],
                    want64[idx],
                    &format!("matvec_rows_bt k={k} m={m} n={n} idx={idx}"),
                );
            }
            // スカラー f32 参照とはビット一致 (SIMD テール/レーン端数の契約)。
            let want_scalar = scalar_matvec_rows(&a, &b, k, n, m);
            assert_bit_eq(
                &got,
                &want_scalar,
                &format!("matvec_rows_bt vs scalar k={k} m={m} n={n}"),
            );
            // 書き込み先指定版も同一。
            let mut out = vec![0.0f32; m * n];
            matvec_rows_bt_into(&a, &b, k, n, m, &mut out);
            assert_bit_eq(
                &out,
                &got,
                &format!("matvec_rows_bt_into k={k} m={m} n={n}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Matvec: pair 経路 (beta/alpha の 1 パス化) を f64 と比較 + 2 回呼びとビット一致
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn matvec_rows_bt_pair_matches_f64_and_two_calls_at_odd_lengths() {
    use denno_engine::tensor::matvec_rows_bt_pair_into;
    // m: 16 レーン (AVX2) / 32 行ブロックの端数を跨ぐ。
    let ms: [usize; 7] = [1, 15, 16, 17, 31, 32, 33];
    // (n1, n2): 4 チャネル群の端数・n1 != n2・JB 境界を跨ぐ。
    let ns: [(usize, usize); 5] = [(1, 1), (3, 5), (4, 4), (48, 48), (63, 65)];
    for &k in &LENS {
        for &m in &ms {
            for &(n1, n2) in &ns {
                let a = lcg_f32(m * k, 0x5555_0005 ^ (k as u32).wrapping_mul(m as u32));
                let b1 = lcg_f32(n1 * k, 0x6666_0006 ^ (k as u32).wrapping_mul(n1 as u32));
                let b2 = lcg_f32(n2 * k, 0x7777_0007 ^ (k as u32).wrapping_mul(n2 as u32));
                let mut o1 = vec![0.0f32; m * n1];
                let mut o2 = vec![0.0f32; m * n2];
                matvec_rows_bt_pair_into(&a, &b1, &b2, k, n1, n2, m, &mut o1, &mut o2);
                let w1 = f64_matvec_rows(&a, &b1, k, n1, m);
                let w2 = f64_matvec_rows(&a, &b2, k, n2, m);
                for idx in 0..m * n1 {
                    assert_close(
                        o1[idx],
                        w1[idx],
                        &format!("pair o1 k={k} m={m} n1={n1} n2={n2} idx={idx}"),
                    );
                }
                for idx in 0..m * n2 {
                    assert_close(
                        o2[idx],
                        w2[idx],
                        &format!("pair o2 k={k} m={m} n1={n1} n2={n2} idx={idx}"),
                    );
                }
                // 2 回の matvec_rows_bt 呼び出しとビット一致する契約。
                let r1 = matvec_rows_bt(&a, &b1, k, n1, m);
                let r2 = matvec_rows_bt(&a, &b2, k, n2, m);
                assert_bit_eq(
                    &o1,
                    &r1,
                    &format!("pair o1 vs two-calls k={k} m={m} n1={n1}"),
                );
                assert_bit_eq(
                    &o2,
                    &r2,
                    &format!("pair o2 vs two-calls k={k} m={m} n2={n2}"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm: f64 真値との比較 + rmsnorm / rmsnorm_into のビット一致
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_matches_f64_at_odd_lengths() {
    const ROWS: usize = 3;
    let eps = 1e-6f32;
    for &cols in &LENS {
        let x = lcg_f32(ROWS * cols, 0x8888_0008 ^ cols as u32);
        let w = lcg_f32(cols, 0x9999_0009 ^ cols as u32);
        let got = rmsnorm(&x, &w, cols, eps);
        let want = f64_rmsnorm(&x, &w, cols, eps);
        for i in 0..x.len() {
            assert_close(got[i], want[i], &format!("rmsnorm cols={cols} i={i}"));
        }
        // 出力先指定版は同一ビット。
        let mut out = vec![0.0f32; x.len()];
        rmsnorm_into(&x, &w, cols, eps, &mut out);
        assert_bit_eq(&out, &got, &format!("rmsnorm_into cols={cols}"));
    }
}

// ---------------------------------------------------------------------------
// Softmax: f64 真値との比較 + 和が 1 + 決定論
// ---------------------------------------------------------------------------

#[test]
fn softmax_matches_f64_at_odd_lengths() {
    for &n in &LENS {
        // [-3, 3) に広げて exp の差が出るようにする。
        let x: Vec<f32> = lcg_f32(n, 0xaaaa_000a ^ n as u32)
            .into_iter()
            .map(|v| v * 3.0)
            .collect();
        let want = f64_softmax(&x);
        let mut got = x.clone();
        softmax(&mut got);
        let mut sum = 0.0f64;
        for i in 0..n {
            assert_close(got[i], want[i], &format!("softmax n={n} i={i}"));
            sum += got[i] as f64;
        }
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "softmax n={n}: 和が 1 でない: {sum}"
        );
        // 決定論 (2 回目も同じ)。
        let mut again = x.clone();
        softmax(&mut again);
        assert_bit_eq(&again, &got, &format!("softmax 決定論 n={n}"));
    }
}

// ---------------------------------------------------------------------------
// 参考: Dot を単独で f64 と比較 (matvec の内側の累積と同じ順序)
// ---------------------------------------------------------------------------

#[test]
fn dot_reference_matches_f64_at_odd_lengths() {
    // matvec の各要素は 1 本のドットなので、ドット単体でも長さごとの
    // f32 累積誤差が標準許容に収まることを固定する。
    for &k in &LENS {
        let a = lcg_f32(k, 0xbbbb_000b ^ k as u32);
        let b = lcg_f32(k, 0xcccc_000c ^ k as u32);
        // スカラー f32 ドット (d 昇順) を手で作る。
        let mut s = 0.0f32;
        for d in 0..k {
            s += a[d] * b[d];
        }
        assert_close(s, f64_dot(&a, &b), &format!("dot k={k}"));
    }
}
