//! Task 4074: CPU 数値ヘルパーの NaN/Inf・極値・空スライス安全性スイープ。
//!
//! 対象 (すべて公開 CPU 経路):
//!   * `denno_engine::tensor::{layernorm, rmsnorm, rmsnorm_into, qknorm_rows_inplace,
//!     softmax, silu_inplace, gelu_inplace, rope_row, rope_rows, quantize_row_i8}`
//!   * `denno_engine::model::expert_batch::silu_mul` (SwiGLU の活性側)
//!   * `denno_engine::quant::{Quant8Linear, Q4Linear}` (量子化 / デ量子化)
//!   * `denno_engine::kquant::{dequant_row, dequant_row_into, dequant_block_into}`
//!   * `denno_telemetry::{f32_to_f16_bits, f16_bits_to_f32}` (f16 変換)
//!
//! 固定する契約:
//!   - 通常の有限入力では数学的不変量 (softmax 合計 1、RMSNorm 単位 RMS、
//!     SiLU(0)=0 と符号単調、量子化誤差 <= scale/2、f16 相対誤差 <= 2^-11)
//!   - 極値 (+/-1e30, +/-f32::MAX/2, 非正規 1e-40) で panic せず、softmax は
//!     max 引き算でオーバーフローしない
//!   - 全ゼロ行は eps > 0 で有限ゼロ (eps == 0 の 0 除算も NaN にしない)
//!   - 空スライス / 単一要素で OOB panic しない
//!   - NaN / +Inf / -Inf は panic せず、伝播または文書化した値に固定する
//!
//! 本スイープで修正した実バグ (REPORT_P4074.md 参照):
//!   1. `layernorm` / `rmsnorm_into` が `cols == 0` で `chunks(0)` panic
//!   2. `layernorm` が分散 0 + eps 0 で `0 * inf = NaN`
//!   3. `rmsnorm_into` / `qknorm_rows_inplace` が全ゼロ + eps 0 で `0 * inf = NaN`
//!   4. `layernorm` が f32 の総和オーバーフローで mean=inf → 全要素 NaN

use denno_engine::kquant::{dequant_block_into, dequant_row, dequant_row_into, GgmlType};
use denno_engine::model::expert_batch::silu_mul;
use denno_engine::quant::{Q4Linear, Quant8Linear, Q4_BLOCK_ELEMS};
use denno_engine::tensor::{
    gelu_inplace, layernorm, qknorm_rows_inplace, quantize_row_i8, rmsnorm, rmsnorm_into, rope_row,
    rope_rows, silu_inplace, softmax,
};
use denno_telemetry::{f16_bits_to_f32, f32_to_f16_bits};

fn assert_close(got: f32, want: f32, tol: f32, what: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got:e} want {want:e} (tol {tol:e})"
    );
}

fn assert_all_finite(xs: &[f32], what: &str) {
    for (i, &v) in xs.iter().enumerate() {
        assert!(v.is_finite(), "{what}: 要素 {i} が非有限 ({v:e})");
    }
}

/// 決定論的な擬似乱数 (xorshift64)。外部 crate を使わない。
fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // [-2, 2) 程度の有限値
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------

#[test]
fn layernorm_reference_invariants() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let w = [1.0f32; 4];
    let b = [0.0f32; 4];
    let eps = 1e-5;
    let out = layernorm(&x, &w, &b, 4, eps);
    let mean = 2.5f32;
    let var = 1.25f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..4 {
        assert_close(out[i], (x[i] - mean) * inv, 1e-6, "layernorm 要素");
    }
    // 行ごとに独立: 2 行目は 1 行目と同じ値なら同じ出力
    let x2 = [x[0], x[1], x[2], x[3], 10.0, 10.0, 10.0, 10.0];
    let out2 = layernorm(&x2, &w, &b, 4, eps);
    assert_eq!(&out2[..4], &out[..]);
    // 定数行は平均を引くと 0 (eps > 0 で有限)
    assert_all_finite(&out2[4..], "layernorm 定数行");
    for &v in &out2[4..] {
        assert_eq!(v, 0.0);
    }
}

#[test]
fn layernorm_zero_extreme_nan_inf() {
    // 全ゼロ + eps > 0 → 有限ゼロ (NaN にしない)
    let z = layernorm(&[0.0f32; 8], &[1.0f32; 8], &[0.0f32; 8], 8, 1e-5);
    assert_all_finite(&z, "layernorm 全ゼロ");
    assert!(z.iter().all(|v| *v == 0.0));

    // 全ゼロ + eps == 0 → 0 除算だが NaN にしない (本タスクで修正)
    let z0 = layernorm(&[0.0f32; 8], &[1.0f32; 8], &[0.0f32; 8], 8, 0.0);
    assert_all_finite(&z0, "layernorm 全ゼロ eps=0");
    assert!(z0.iter().all(|v| *v == 0.0));

    // 極値: 2 乗和が f32 で inf に飽和しても panic せず有限 (inv=0 に落ちる)
    for &m in &[1e30f32, f32::MAX / 2.0, -1e30, -f32::MAX / 2.0] {
        let x = [m, m, m, m];
        let out = layernorm(&x, &[1.0f32; 4], &[0.0f32; 4], 4, 1e-5);
        assert_all_finite(&out, "layernorm 極値");
    }

    // NaN は NaN のまま伝播 (panic しない)
    let out = layernorm(&[f32::NAN, 1.0], &[1.0f32; 2], &[0.0f32; 2], 2, 1e-5);
    assert!(out[0].is_nan() && out[1].is_nan());

    // +/-Inf 入力は NaN に落ちるが panic しない
    let out = layernorm(&[f32::INFINITY, 1.0], &[1.0f32; 2], &[0.0f32; 2], 2, 1e-5);
    assert!(out.iter().all(|v| v.is_nan()));
}

#[test]
fn layernorm_empty_and_single_slice() {
    // 空スライス + cols=0: chunks(0) panic を起こさない (本タスクで修正)
    let out = layernorm(&[], &[], &[], 0, 1e-5);
    assert!(out.is_empty());
    // 空スライス + cols>0 も空を返す
    let out = layernorm(&[], &[], &[], 4, 1e-5);
    assert!(out.is_empty());
    // 単一要素 (cols=1): 平均を引くと 0
    let out = layernorm(&[5.0f32], &[2.0f32], &[3.0f32], 1, 1e-5);
    assert_eq!(out, vec![3.0]);
}

// ---------------------------------------------------------------------------
// RMSNorm / QK-Norm
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_reference_invariants() {
    let x = [3.0f32, 4.0];
    let out = rmsnorm(&x, &[1.0f32, 1.0], 2, 0.0);
    let inv = 1.0 / 12.5f32.sqrt();
    assert_close(out[0], 3.0 * inv, 1e-6, "rmsnorm 要素0");
    assert_close(out[1], 4.0 * inv, 1e-6, "rmsnorm 要素1");
    // 単位重みなら出力 RMS は 1
    let rms = ((out[0] * out[0] + out[1] * out[1]) / 2.0).sqrt();
    assert_close(rms, 1.0, 1e-6, "rmsnorm 単位 RMS");

    // rmsnorm_into は rmsnorm とビット一致
    let mut buf = vec![0.0f32; 2];
    rmsnorm_into(&x, &[1.0f32, 1.0], 2, 0.0, &mut buf);
    assert_eq!(buf, out);
}

#[test]
fn rmsnorm_zero_extreme_nan_inf() {
    let w4 = [1.0f32; 4];

    // 全ゼロ + eps > 0 → 有限ゼロ
    let z = rmsnorm(&[0.0f32; 4], &w4, 4, 1e-6);
    assert_all_finite(&z, "rmsnorm 全ゼロ");
    assert!(z.iter().all(|v| *v == 0.0));

    // 全ゼロ + eps == 0 → 0 除算だが NaN にしない (本タスクで修正)
    let z0 = rmsnorm(&[0.0f32; 4], &w4, 4, 0.0);
    assert_all_finite(&z0, "rmsnorm 全ゼロ eps=0");
    assert!(z0.iter().all(|v| *v == 0.0));

    // 極値: f32 の 2 乗和が inf になっても f64 再計算で 1 に正規化される
    for &m in &[1e30f32, f32::MAX / 2.0] {
        let out = rmsnorm(&[m, m, m, m], &w4, 4, 1e-6);
        assert_all_finite(&out, "rmsnorm 極値");
        for &v in &out {
            assert_close(v, 1.0, 1e-5, "rmsnorm 極値の正規化");
        }
    }
    // 負の極値は符号を保ったまま正規化
    let out = rmsnorm(&[-1e30f32; 4], &w4, 4, 1e-6);
    assert_all_finite(&out, "rmsnorm 負極値");
    assert!(out.iter().all(|v| (*v + 1.0).abs() < 1e-5));

    // 非正規 1e-40: 2 乗和が f32 で 0 にアンダーフローしても有限
    let out = rmsnorm(&[1e-40f32, 1e-40, 1e-40, 1e-40], &w4, 4, 1e-6);
    assert_all_finite(&out, "rmsnorm 非正規");
    assert!(out.iter().all(|v| *v > 0.0));

    // NaN / Inf は panic せず伝播
    let out = rmsnorm(&[f32::NAN, 1.0], &[1.0f32; 2], 2, 1e-6);
    assert!(out.iter().all(|v| v.is_nan()));
    // Inf 要素は NaN、有限要素は inv=0 で 0 に潰れる (panic しない)
    let out = rmsnorm(&[f32::INFINITY, 1.0], &[1.0f32; 2], 2, 1e-6);
    assert!(out[0].is_nan());
    assert_eq!(out[1], 0.0);
}

#[test]
fn rmsnorm_empty_and_single_slice() {
    // 空 + cols=0 の chunks(0) panic を起こさない (本タスクで修正)
    let out = rmsnorm(&[], &[], 0, 1e-6);
    assert!(out.is_empty());
    let mut buf: Vec<f32> = Vec::new();
    rmsnorm_into(&[], &[], 0, 1e-6, &mut buf);
    assert!(buf.is_empty());
    // 空 + cols>0
    let out = rmsnorm(&[], &[], 4, 1e-6);
    assert!(out.is_empty());
    // 単一要素 + eps>0: x * (1/sqrt(x^2 + eps)) * w
    let out = rmsnorm(&[2.0f32], &[3.0f32], 1, 1.0);
    assert_close(out[0], 2.0 * 3.0 / 5.0f32.sqrt(), 1e-6, "rmsnorm 単一");
}

#[test]
fn qknorm_zero_extreme_and_edges() {
    let w = [1.0f32; 4];
    // 全ゼロ + eps > 0 → 有限ゼロ
    let mut x = vec![0.0f32; 16];
    qknorm_rows_inplace(&mut x, 2, 2, 4, &w, 1e-6);
    assert_all_finite(&x, "qknorm 全ゼロ");
    assert!(x.iter().all(|v| *v == 0.0));

    // 全ゼロ + eps == 0 → NaN にしない (本タスクで修正)
    let mut x = vec![0.0f32; 16];
    qknorm_rows_inplace(&mut x, 2, 2, 4, &w, 0.0);
    assert_all_finite(&x, "qknorm 全ゼロ eps=0");
    assert!(x.iter().all(|v| *v == 0.0));

    // 極値は f64 再計算で 1 に正規化
    let mut x = vec![1e30f32; 16];
    qknorm_rows_inplace(&mut x, 2, 2, 4, &w, 1e-6);
    assert_all_finite(&x, "qknorm 極値");
    assert!(x.iter().all(|v| (*v - 1.0).abs() < 1e-5));

    // 行 0 / ヘッド 0 (空) は何もしない
    let mut x: Vec<f32> = Vec::new();
    qknorm_rows_inplace(&mut x, 0, 2, 4, &w, 1e-6);
    assert!(x.is_empty());

    // NaN は伝播し panic しない
    let mut x = vec![f32::NAN; 4];
    qknorm_rows_inplace(&mut x, 1, 1, 4, &w, 1e-6);
    assert!(x.iter().all(|v| v.is_nan()));
}

// ---------------------------------------------------------------------------
// softmax
// ---------------------------------------------------------------------------

#[test]
fn softmax_invariants_and_extremes() {
    let mut x = vec![1.0f32, 2.0, 3.0];
    softmax(&mut x);
    let sum: f32 = x.iter().sum();
    assert_close(sum, 1.0, 1e-5, "softmax 合計");
    assert!(x[2] > x[1] && x[1] > x[0]);

    // 巨大値・極小値でも max 引き算で NaN にしない
    for vals in [
        vec![1e30f32, 1e30 - 1.0, 1e30 - 2.0],
        vec![-1e30f32, -1e30 + 1.0, -1e30 + 2.0],
        vec![f32::MAX / 2.0, f32::MAX / 4.0, 0.0],
        vec![-f32::MAX / 2.0, -f32::MAX / 4.0, 0.0],
        vec![1e-40f32, 1e-40, 1e-40],
    ] {
        let mut y = vals.clone();
        softmax(&mut y);
        assert_all_finite(&y, "softmax 極値");
        assert_close(y.iter().sum::<f32>(), 1.0, 1e-5, "softmax 極値合計");
        // 最大 logit の要素が最大確率
        let argmax = vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let ymax = y.iter().cloned().fold(f32::MIN, f32::max);
        assert!(y[argmax] >= ymax);
    }

    // 単一要素は 1.0
    let mut one = [42.0f32];
    softmax(&mut one);
    assert_eq!(one[0], 1.0);

    // 空スライスは何もしない
    let mut empty: [f32; 0] = [];
    softmax(&mut empty);

    // 全 -inf (全マスク行) は一様分布・合計 1
    let mut all_neg = [f32::NEG_INFINITY; 4];
    softmax(&mut all_neg);
    assert_all_finite(&all_neg, "softmax 全 -inf");
    assert!(all_neg.iter().all(|v| (*v - 0.25).abs() < 1e-7));

    // NaN は NaN として伝播 (panic しない)
    let mut nan = [1.0f32, f32::NAN];
    softmax(&mut nan);
    assert_eq!(nan[0], 1.0);
    assert!(nan[1].is_nan());

    // +inf は現行契約どおり NaN を生む (呼び出し側が事前に f32::MAX へ潰す)
    let mut inf = [0.0f32, f32::INFINITY];
    softmax(&mut inf);
    assert_eq!(inf[0], 0.0);
    assert!(inf[1].is_nan());
}

// ---------------------------------------------------------------------------
// SiLU / GELU / SwiGLU
// ---------------------------------------------------------------------------

#[test]
fn silu_gelu_known_values_and_edges() {
    // SiLU(0) == 0, 符号単調
    let mut x = vec![0.0f32, 1.0, -1.0, 10.0, -10.0];
    silu_inplace(&mut x);
    assert_eq!(x[0], 0.0);
    assert_close(x[1], 1.0 / (1.0 + (-1.0f32).exp()), 1e-6, "silu(1)");
    assert_close(x[2], -1.0 / (1.0 + 1.0f32.exp()), 1e-6, "silu(-1)");
    assert!(x[1] > 0.0 && x[2] < 0.0);
    assert!(x[3] > 0.0 && x[4] < 0.0);

    // 極値: 有限のまま
    let mut x = vec![1e30f32, -1e30, f32::MAX, -f32::MAX];
    silu_inplace(&mut x);
    assert!(x[0].is_finite() && x[0] > 0.0);
    assert_eq!(x[1], 0.0); // -1e30/(1+inf) = -0
    assert!(x[2].is_finite() && x[2] > 0.0);
    assert_eq!(x[3], 0.0);

    // +inf は +inf、-inf は現行どおり NaN (文書化した伝播)
    let mut x = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    silu_inplace(&mut x);
    assert_eq!(x[0], f32::INFINITY);
    assert!(x[1].is_nan());
    assert!(x[2].is_nan());

    // 空 / 単一
    let mut e: [f32; 0] = [];
    silu_inplace(&mut e);
    let mut one = [0.0f32];
    silu_inplace(&mut one);
    assert_eq!(one[0], 0.0);

    // GELU: gelu(0)=0, gelu(1)≈0.8412
    let mut g = vec![0.0f32, 1.0];
    gelu_inplace(&mut g);
    assert_eq!(g[0], 0.0);
    assert_close(g[1], 0.8412, 1e-3, "gelu(1)");

    // GELU 極値: 有限のまま
    let mut g = vec![f32::MAX, -f32::MAX, 1e30, -1e30];
    gelu_inplace(&mut g);
    assert!(g[0].is_finite() && g[0] > 0.0);
    assert_eq!(g[1], 0.0);
    assert!(g[2].is_finite() && g[2] > 0.0);
    assert_eq!(g[3], 0.0);

    // GELU の +inf は +inf、-inf は NaN (文書化した伝播)
    let mut g = [f32::INFINITY, f32::NEG_INFINITY];
    gelu_inplace(&mut g);
    assert_eq!(g[0], f32::INFINITY);
    assert!(g[1].is_nan());

    let mut e: [f32; 0] = [];
    gelu_inplace(&mut e);
}

#[test]
fn swiglu_silu_mul_contract() {
    // silu_mul == silu_inplace の後に u を掛ける (ビット一致)
    let g = pseudo_random(64, 0x4074_0001);
    let u = pseudo_random(64, 0x4074_0002);
    let mut act = vec![0.0f32; 64];
    silu_mul(&g, &u, &mut act);
    let mut want = g.clone();
    silu_inplace(&mut want);
    for i in 0..64 {
        assert_eq!(
            act[i].to_bits(),
            (want[i] * u[i]).to_bits(),
            "silu_mul 要素 {i}"
        );
    }

    // ゼロ入力 → ゼロ出力
    let g = vec![0.0f32; 8];
    let u = vec![1.0f32; 8];
    let mut act = vec![9.0f32; 8];
    silu_mul(&g, &u, &mut act);
    assert!(act.iter().all(|v| *v == 0.0));

    // 極値でも panic しない (積は inf/NaN になり得る)
    let g = [1e30f32, -1e30, f32::MAX];
    let u = [1e30f32, 1e30, 1e30];
    let mut act = [0.0f32; 3];
    silu_mul(&g, &u, &mut act);
    assert!(act[0].is_finite() || act[0].is_infinite());

    // 空スライス
    let mut e: [f32; 0] = [];
    silu_mul(&[], &[], &mut e);
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

#[test]
fn rope_edges_and_extremes() {
    // pos=0 は恒等
    let mut x = [0.5f32, -1.5];
    rope_rows(&mut x, 1, 1, 2, 0, 10000.0);
    assert_eq!(x, [0.5, -1.5]);

    // dh=2, pos=1, theta=10000: [1,0] → [cos1, sin1]
    let mut x = [1.0f32, 0.0];
    rope_row(&mut x, 1, 2, 1, 10000.0);
    assert_close(x[0], 1.0f32.cos(), 1e-6, "rope cos");
    assert_close(x[1], 1.0f32.sin(), 1e-6, "rope sin");

    // ノルム保存
    let src = pseudo_random(8, 0x4074_0003);
    let mut x = src.clone();
    rope_rows(&mut x, 2, 1, 4, 3, 10000.0);
    for r in 0..2 {
        let n0: f32 = src[r * 4..(r + 1) * 4].iter().map(|v| v * v).sum();
        let n1: f32 = x[r * 4..(r + 1) * 4].iter().map(|v| v * v).sum();
        assert_close(n1, n0, 1e-4, "rope ノルム保存");
    }

    // theta <= 0 / NaN は恒等 (周波数底が不正)
    for &theta in &[0.0f32, -1.0, f32::NAN] {
        let mut x = [1.0f32, 2.0];
        rope_row(&mut x, 1, 2, 7, theta);
        assert_eq!(x, [1.0, 2.0]);
    }

    // 極値でも panic せず有限 (回転行列の要素は |c|,|s| <= 1)
    let mut x = [f32::MAX / 2.0, -f32::MAX / 2.0];
    rope_row(&mut x, 1, 2, 1, 10000.0);
    assert_all_finite(&x, "rope 極値");

    // NaN は伝播
    let mut x = [f32::NAN, 1.0];
    rope_row(&mut x, 1, 2, 1, 10000.0);
    assert!(x[0].is_nan() && x[1].is_nan());

    // 空スライス / heads=0 は何もしない
    let mut e: [f32; 0] = [];
    rope_rows(&mut e, 0, 1, 2, 0, 10000.0);
    let mut e: [f32; 0] = [];
    rope_row(&mut e, 0, 2, 0, 10000.0);
}

// ---------------------------------------------------------------------------
// 量子化 / デ量子化
// ---------------------------------------------------------------------------

#[test]
fn quantize_row_i8_contract() {
    // 空: scale 1.0、空ベクトル
    let (q, s) = quantize_row_i8(&[]);
    assert!(q.is_empty());
    assert_eq!(s, 1.0);

    // 全ゼロ: scale 1.0、全 0
    let (q, s) = quantize_row_i8(&[0.0f32; 5]);
    assert_eq!(s, 1.0);
    assert!(q.iter().all(|v| *v == 0));

    // 通常: 誤差 <= scale/2
    let a = pseudo_random(32, 0x4074_0004);
    let (q, s) = quantize_row_i8(&a);
    for i in 0..a.len() {
        let deq = q[i] as f32 * s;
        assert!((a[i] - deq).abs() <= s * 0.5 + 1e-6, "i8 量子化誤差 {i}");
    }

    // 極値: クランプされて 127、dequant は有限
    let (q, s) = quantize_row_i8(&[1e30f32]);
    assert_eq!(q[0], 127);
    assert!(s.is_finite() && (q[0] as f32 * s).is_finite());

    // NaN / Inf は panic せず 0 に落ちる (as i8 の飽和)
    let (q, _) = quantize_row_i8(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    assert!(q.iter().all(|v| *v == 0));

    // 非正規 1e-40 も 0 以外に量子化できる (scale が非正規でも panic しない)
    let (q, s) = quantize_row_i8(&[1e-40f32]);
    assert!(s > 0.0);
    assert_eq!(q[0], 127);
    assert!(q[0] as f32 * s > 0.0);
}

#[test]
fn quant8_linear_contract() {
    // 通常入力: 誤差 <= scale/2、ゼロ行は scale 1.0
    let w = pseudo_random(4 * 3, 0x4074_0005);
    let q = Quant8Linear::quantize(&w, 4, 3);
    let deq = q.dequantize();
    for j in 0..3 {
        let row = &w[j * 4..(j + 1) * 4];
        let maxabs = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = if maxabs > 0.0 { maxabs / 127.0 } else { 1.0 };
        for d in 0..4 {
            assert!(
                (row[d] - deq[j * 4 + d]).abs() <= s * 0.5 + 1e-6,
                "q8 量子化誤差 j={j} d={d}"
            );
        }
    }

    // 全ゼロ
    let z = Quant8Linear::quantize(&[0.0f32; 8], 4, 2);
    assert_eq!(z.dequantize(), vec![0.0f32; 8]);

    // 極値: 有限のまま (f32 の範囲内)
    let e = Quant8Linear::quantize(&[1e30f32, -1e30, 0.0, 0.0], 4, 1);
    assert_all_finite(&e.dequantize(), "q8 極値");

    // NaN 重み: panic せず 0 に落ちる
    let n = Quant8Linear::quantize(&[f32::NAN, 1.0, -1.0, 0.0], 4, 1);
    assert_all_finite(&n.dequantize(), "q8 NaN");

    // 空 (k=0 / n=0)
    let empty = Quant8Linear::quantize(&[], 0, 0);
    assert!(empty.dequantize().is_empty());
    let empty_rows = Quant8Linear::quantize(&[], 0, 3);
    assert!(empty_rows.dequantize().is_empty());
}

#[test]
fn q4_linear_contract() {
    // 通常入力: 誤差はブロック scale (d) の半分 + f16 丸め
    let k = Q4_BLOCK_ELEMS;
    let w = pseudo_random(k * 2, 0x4074_0006);
    let q = Q4Linear::quantize(&w, k, 2);
    let deq = q.dequantize();
    for j in 0..2 {
        let row = &w[j * k..(j + 1) * k];
        for b in 0..(k / Q4_BLOCK_ELEMS) {
            let blk = &row[b * Q4_BLOCK_ELEMS..(b + 1) * Q4_BLOCK_ELEMS];
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 8.0;
            for i in 0..Q4_BLOCK_ELEMS {
                let got = deq[j * k + b * Q4_BLOCK_ELEMS + i];
                // Q4_0 は符号付き最大値を -8 に写す非対称量子化なので、
                // 反対側の端では誤差が最大 |d| まで出る (ggml と同一)。
                assert!(
                    (blk[i] - got).abs() <= d * 1.01 + 1e-6,
                    "q4 量子化誤差 j={j} b={b} i={i}"
                );
            }
        }
    }

    // 全ゼロ
    let z = Q4Linear::quantize(&[0.0f32; Q4_BLOCK_ELEMS], Q4_BLOCK_ELEMS, 1);
    assert!(z.dequantize().iter().all(|v| *v == 0.0));

    // 空 (n=0 / k=0)
    let empty = Q4Linear::zeros(Q4_BLOCK_ELEMS, 0);
    assert!(empty.dequantize().is_empty());
    let empty0 = Q4Linear::quantize(&[], 0, 0);
    assert!(empty0.dequantize().is_empty());

    // f16 スケールに収まる極値 (1000) は有限
    let e = Q4Linear::quantize(&[1000.0f32; Q4_BLOCK_ELEMS], Q4_BLOCK_ELEMS, 1);
    assert_all_finite(&e.dequantize(), "q4 極値 1000");

    // f16 スケールを超える極値は panic しない (inf/NaN になり得る)
    let big = Q4Linear::quantize(&[1e30f32; Q4_BLOCK_ELEMS], Q4_BLOCK_ELEMS, 1);
    let _ = big.dequantize();
}

#[test]
fn kquant_dequant_contract() {
    // 空行は空を返す (n=0)
    for ty in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4K,
    ] {
        let row = dequant_row(ty, &[], 0);
        assert!(row.is_empty(), "dequant_row({}) 空", ty.name());
        let mut out: Vec<f32> = Vec::new();
        dequant_row_into(ty, &[], &mut out);
        assert!(out.is_empty());
    }

    // F16 / Bf16 / F32 の単一要素
    let mut out = [0.0f32; 1];
    dequant_block_into(GgmlType::F16, &0x3c00u16.to_le_bytes(), &mut out);
    assert_eq!(out[0], 1.0);
    dequant_block_into(GgmlType::F16, &0x7c00u16.to_le_bytes(), &mut out);
    assert_eq!(out[0], f32::INFINITY);
    dequant_block_into(GgmlType::F16, &0x7e00u16.to_le_bytes(), &mut out);
    assert!(out[0].is_nan());
    dequant_block_into(GgmlType::Bf16, &0x3f80u16.to_le_bytes(), &mut out);
    assert_eq!(out[0], 1.0);
    dequant_block_into(GgmlType::F32, &1.5f32.to_le_bytes(), &mut out);
    assert_eq!(out[0], 1.5);

    // Q8_0 (32 要素 + f16 scale = 34B) のゼロブロック
    let mut blk = vec![0u8; 34];
    let mut out = vec![0.0f32; 32];
    dequant_block_into(GgmlType::Q8_0, &blk, &mut out);
    assert!(out.iter().all(|v| *v == 0.0));
    // f16 scale = 1.0, quant = 127 → 127.0
    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    blk[2] = 127;
    dequant_block_into(GgmlType::Q8_0, &blk, &mut out);
    assert_eq!(out[0], 127.0);
    assert_eq!(out[1], 0.0);

    // Q8_0 の NaN スケールは panic せず NaN を返す
    blk[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    dequant_block_into(GgmlType::Q8_0, &blk, &mut out);
    assert!(out.iter().all(|v| v.is_nan()));

    // 行 API とブロック API は同じビット列 (NaN は to_bits で比較)
    let row = dequant_row(GgmlType::Q8_0, &blk, 32);
    assert_eq!(row.len(), out.len());
    for i in 0..row.len() {
        assert_eq!(row[i].to_bits(), out[i].to_bits(), "行/ブロック不一致 {i}");
    }

    // 長さ不整合は panic する (release でも検査される契約)
    assert!(std::panic::catch_unwind(|| dequant_row(GgmlType::F32, &[], 1)).is_err());
    assert!(std::panic::catch_unwind(|| {
        dequant_block_into(GgmlType::Q8_0, &[0u8; 33], &mut [0.0f32; 32])
    })
    .is_err());
}

// ---------------------------------------------------------------------------
// f16 / bf16 変換
// ---------------------------------------------------------------------------

#[test]
fn f16_roundtrip_bounds() {
    // 正規域の相対誤差は 2^-11 以下 (RNE の half ulp)
    for &x in &[
        1.0f32,
        -1.0,
        0.5,
        -0.5,
        3.141_592_7,
        -2.718_281_7,
        1e-3,
        -1e-3,
        60000.0,
        -60000.0,
        6.103_515_6e-5, // 最小正規 f16
    ] {
        let h = f32_to_f16_bits(x);
        let back = f16_bits_to_f32(h);
        assert!(back.is_finite(), "f16 往復が非有限: {x:e}");
        let rel = ((back - x) / x).abs();
        assert!(
            rel <= 2f32.powi(-11),
            "f16 相対誤差 {x:e} -> {back:e} (rel {rel:e})"
        );
    }

    // オーバーフロー / アンダーフロー境界
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e30)), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(f32::MAX)), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(-1e30)), f32::NEG_INFINITY);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e-40)), 0.0);
    // 符号付きゼロと NaN
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
}

#[test]
fn bf16_decode_bounds() {
    // bf16 は f32 の上位 16 bit。切り詰めの相対誤差は 2^-7 未満。
    for &x in &[1.0f32, -1.0, 0.5, 3.141_592_7, 1e-3, 6e4, 1e30] {
        let bits = (x.to_bits() >> 16) as u16;
        let row = dequant_row(GgmlType::Bf16, &bits.to_le_bytes(), 1);
        let back = row[0];
        assert!(back.is_finite(), "bf16 切り詰めが非有限: {x:e}");
        let rel = ((back - x) / x).abs();
        assert!(rel < 2f32.powi(-7), "bf16 相対誤差 {x:e} -> {back:e}");
    }
    // NaN / Inf パターン
    let row = dequant_row(GgmlType::Bf16, &0x7f80u16.to_le_bytes(), 1);
    assert_eq!(row[0], f32::INFINITY);
    let row = dequant_row(GgmlType::Bf16, &0x7fc0u16.to_le_bytes(), 1);
    assert!(row[0].is_nan());
    // 空
    assert!(dequant_row(GgmlType::Bf16, &[], 0).is_empty());
}

// ---------------------------------------------------------------------------
// 全ヘルパーの空 / 単一要素をまとめて踏む
// ---------------------------------------------------------------------------

#[test]
fn empty_and_single_element_sweep_no_panic() {
    // 空
    let _ = layernorm(&[], &[], &[], 0, 1e-5);
    let _ = rmsnorm(&[], &[], 0, 1e-5);
    let mut e: [f32; 0] = [];
    softmax(&mut e);
    silu_inplace(&mut e);
    gelu_inplace(&mut e);
    rope_rows(&mut e, 0, 1, 2, 0, 10000.0);
    let (q, _) = quantize_row_i8(&[]);
    assert!(q.is_empty());
    let mut act: [f32; 0] = [];
    silu_mul(&[], &[], &mut act);

    // 単一要素 (意味のある形)
    let _ = layernorm(&[2.0f32], &[1.0f32], &[0.0f32], 1, 1e-5);
    let _ = rmsnorm(&[2.0f32], &[1.0f32], 1, 1e-5);
    let mut s = [3.0f32];
    softmax(&mut s);
    assert_eq!(s[0], 1.0);
    let mut a = [0.0f32];
    silu_inplace(&mut a);
    assert_eq!(a[0], 0.0);
    let mut g = [0.0f32];
    gelu_inplace(&mut g);
    assert_eq!(g[0], 0.0);
    let mut r = [1.0f32, 0.0];
    rope_row(&mut r, 1, 2, 1, 10000.0);
    assert!(r.iter().all(|v| v.is_finite()));
    let (q, _) = quantize_row_i8(&[7.0f32]);
    assert_eq!(q.len(), 1);
}
