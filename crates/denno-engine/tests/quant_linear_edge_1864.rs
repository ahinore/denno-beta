//! P1864: `denno_engine::quant` の `Linear` / `Quant8Linear` / `QuantMode` に
//! 対する公開 API の次元・数値エッジテスト (CPU のみ・合成データのみ)。
//!
//! 固定する既存セマンティクス:
//! - per-output-channel 対称 int8 量子化の丸め誤差は行ごとの `scale / 2` 以内
//! - Q8 matvec / matmul は「アクティベーションの per-token int8 量子化 +
//!   整数ドット + `ascale * scale[j]`」の参照実装とビット一致
//! - f32 `Linear` との差は量子化誤差の解析上限 (`|Δa|*|w| + |a_deq|*|Δw|`) 以内
//! - 全ゼロ重みは scale=1 のフォールバックで厳密に 0 を返す
//! - 定数重み・極端な大きさ・負の入力でも NaN/Inf を出さない
//! - 行チャンク量子化は一括量子化とバイト一致し、`from_colmajor` は転置と一致
//! - `QuantMode` の別名解析・ラベル・既定値、および形状不整合の panic 境界

use denno_engine::quant::{Linear, Quant8Linear, QuantMode};
use denno_engine::tensor::quantize_row_i8;

/// 小さい次元・非 2 冪・ブロック境界 (32 の前後) を含む検査次元。
const DIMS: [usize; 7] = [1, 7, 31, 32, 33, 64, 128];

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 * 2.0 - 1.0
}

fn vec_lcg(len: usize, s: &mut u32) -> Vec<f32> {
    (0..len).map(|_| lcg_f32(s)).collect()
}

fn max_abs(row: &[f32]) -> f32 {
    row.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

#[test]
fn quantize_roundtrip_error_is_within_half_scale_across_dims() {
    let mut seed = 0x1864_0001u32;
    for &k in &DIMS {
        for &n in &[1usize, 3, 5] {
            let w = vec_lcg(k * n, &mut seed);
            let q = Quant8Linear::quantize(&w, k, n);
            assert_eq!((q.k, q.n), (k, n), "k={k} n={n}: 次元が保持されない");
            assert_eq!(q.w.len(), k * n);
            assert_eq!(q.scale.len(), n);
            assert_eq!(q.weight_bytes(), k * n + 4 * n);

            let deq = q.dequantize();
            assert_eq!(deq.len(), k * n);
            assert!(all_finite(&deq), "k={k} n={n}: dequantize に非有限値");

            for j in 0..n {
                let row = &w[j * k..][..k];
                let m = max_abs(row);
                let want_scale = if m > 0.0 { m / 127.0 } else { 1.0 };
                assert!(
                    (q.scale[j] - want_scale).abs() <= want_scale * 1e-6 + f32::MIN_POSITIVE,
                    "k={k} n={n} j={j}: scale {} != {want_scale}",
                    q.scale[j]
                );
                if m > 0.0 {
                    // 行内の最大振幅はちょうど ±127 に写る。
                    let row_max = q.w[j * k..][..k].iter().fold(0i8, |a, v| a.max(v.abs()));
                    assert_eq!(row_max, 127, "k={k} n={n} j={j}: 最大値が 127 でない");
                }
                for d in 0..k {
                    let idx = j * k + d;
                    let err = (w[idx] - deq[idx]).abs();
                    let bound = q.scale[j] * 0.5 + m * 1e-6;
                    assert!(
                        err <= bound,
                        "k={k} n={n} j={j} d={d}: 丸め誤差 {err} > 上限 {bound}"
                    );
                }
            }
        }
    }
}

#[test]
fn q8_matvec_and_matmul_match_reference_across_dims() {
    let mut seed = 0x1864_0002u32;
    for &k in &DIMS {
        let n = 4usize; // 32 の倍数でない n (matmul の端数ブロックも通す)
        let w = vec_lcg(k * n, &mut seed);
        let f32_lin = Linear::new(w.clone(), k, n, QuantMode::Fp32);
        let q8_lin = Linear::new(w.clone(), k, n, QuantMode::Int8);
        assert_eq!(f32_lin.dims(), (k, n));
        assert_eq!(q8_lin.dims(), (k, n));
        let q = q8_lin.quant8().expect("Int8 は Q8 を保持する");
        assert!(f32_lin.quant8().is_none(), "Fp32 は Q8 を持たない");

        for &m in &[1usize, 3] {
            let a = vec_lcg(m * k, &mut seed);
            let got = q8_lin.apply_bt(&a, m);
            let rows = q8_lin.apply_bt_rows(&a, m);
            let reference = f32_lin.apply_bt(&a, m);
            assert_eq!(got.len(), m * n);
            assert_eq!(rows.len(), m * n);
            assert_eq!(reference.len(), m * n);
            assert!(all_finite(&got), "k={k} m={m}: 出力に非有限値");

            for i in 0..m {
                let (aq, ascale) = quantize_row_i8(&a[i * k..][..k]);
                assert_eq!(aq.len(), k);
                for j in 0..n {
                    // 参照実装 (整数ドット + スケール乗算) とビット一致。
                    let dot: i32 = aq
                        .iter()
                        .zip(&q.w[j * k..][..k])
                        .map(|(&x, &y)| x as i32 * y as i32)
                        .sum();
                    let expect = dot as f32 * ascale * q.scale[j];
                    assert_eq!(
                        got[i * n + j].to_bits(),
                        expect.to_bits(),
                        "k={k} m={m} i={i} j={j}: apply_bt が参照実装と不一致"
                    );
                    assert_eq!(
                        rows[i * n + j].to_bits(),
                        expect.to_bits(),
                        "k={k} m={m} i={i} j={j}: apply_bt_rows が参照実装と不一致"
                    );

                    // f32 との差は量子化誤差の解析上限以内。
                    let mut bound = 0.0f32;
                    for d in 0..k {
                        let a_orig = a[i * k + d];
                        let a_deq = aq[d] as f32 * ascale;
                        let w_orig = w[j * k + d];
                        let w_deq = q.w[j * k + d] as f32 * q.scale[j];
                        bound += (a_orig - a_deq).abs() * w_orig.abs()
                            + a_deq.abs() * (w_orig - w_deq).abs();
                    }
                    let ref_v = reference[i * n + j];
                    let slack = bound + 1e-5 * ref_v.abs().max(1.0);
                    assert!(
                        (got[i * n + j] - ref_v).abs() <= slack,
                        "k={k} m={m} i={i} j={j}: f32 との差 {} > 上限 {slack}",
                        (got[i * n + j] - ref_v).abs()
                    );
                }
            }

            // decode (m=1) と prefill (m>1) の先頭行はビット一致する。
            if m > 1 {
                let one = q8_lin.apply_bt(&a[..k], 1);
                for j in 0..n {
                    assert_eq!(got[j].to_bits(), one[j].to_bits(), "k={k} j={j}");
                }
            }
        }
    }
}

#[test]
fn zero_weights_quantize_to_zero_output() {
    let (k, n) = (7usize, 3usize);
    let w = vec![0.0f32; k * n];
    let q = Quant8Linear::quantize(&w, k, n);
    assert!(q.w.iter().all(|&v| v == 0));
    assert!(q.scale.iter().all(|&s| s == 1.0), "全ゼロ行は scale=1");
    assert!(all_finite(&q.dequantize()));
    assert!(q.dequantize().iter().all(|&v| v == 0.0));

    let lin = Linear::new(w, k, n, QuantMode::Int8);
    for &m in &[1usize, 2] {
        let out = lin.apply_bt(&vec![0.25f32; m * k], m);
        assert_eq!(out.len(), m * n);
        assert!(all_finite(&out));
        assert!(out.iter().all(|&v| v == 0.0), "零重みは厳密に零出力");
    }
}

#[test]
fn constant_and_negative_weights_are_finite_and_signed() {
    let (k, n) = (33usize, 2usize);
    for &c in &[0.5f32, -0.75, 2.0e-3, -1.5e2] {
        let w = vec![c; k * n];
        let lin = Linear::new(w, k, n, QuantMode::Int8);
        let a = vec![1.0f32; k];
        let out = lin.apply_bt(&a, 1);
        assert!(all_finite(&out), "c={c}: 非有限値");
        let want = k as f32 * c;
        assert!(
            (out[0] - want).abs() <= want.abs().max(1.0) * 1e-5,
            "c={c}: 定数重みの出力 {} != {want}",
            out[0]
        );
        assert_eq!(out[0].signum(), c.signum(), "c={c}: 符号が反転");
        assert_eq!(out[0].to_bits(), out[1].to_bits(), "c={c}: 行ごとに不一致");

        // 負の入力は正の重みに対して負の出力になる。
        let neg_a = vec![-1.0f32; k];
        let out_neg = lin.apply_bt(&neg_a, 1);
        assert!(all_finite(&out_neg));
        assert_eq!(out_neg[0].signum(), -c.signum(), "c={c}: 負入力の符号");
    }
}

#[test]
fn extreme_magnitudes_stay_finite_and_deterministic() {
    let (k, n) = (31usize, 4usize);
    let rows = [1.0e30f32, -1.0e30, 1.0e-30, -1.0e-30];
    let mut w = Vec::with_capacity(k * n);
    for &r in &rows {
        w.extend(std::iter::repeat(r).take(k));
    }
    let q = Quant8Linear::quantize(&w, k, n);
    assert!(all_finite(&q.dequantize()), "dequantize に非有限値");
    let lin = Linear::new(w, k, n, QuantMode::Int8);
    let a: Vec<f32> = (0..k)
        .map(|d| if d % 2 == 0 { 0.5 } else { -0.25 })
        .collect();
    let out1 = lin.apply_bt(&a, 1);
    let out2 = lin.apply_bt(&a, 1);
    assert!(all_finite(&out1), "極端な重みで非有限値");
    for j in 0..n {
        assert_eq!(out1[j].to_bits(), out2[j].to_bits(), "j={j}: 非決定論");
        assert_eq!(out1[j].signum(), rows[j].signum(), "j={j}: 符号");
    }
    // 極端に小さい行も厳密な零には潰れない (127 段階を保持する)。
    assert_ne!(out1[2], 0.0, "1e-30 行が零に潰れた");
    assert_ne!(out1[3], 0.0, "-1e-30 行が零に潰れた");
}

#[test]
fn row_chunked_quantization_matches_single_shot() {
    let (k, n) = (33usize, 5usize);
    let mut seed = 0x1864_0003u32;
    let w = vec_lcg(k * n, &mut seed);
    let whole = Quant8Linear::quantize(&w, k, n);
    let mut chunked = Quant8Linear::zeros(k, n);
    for r0 in (0..n).step_by(2) {
        let rows = (n - r0).min(2);
        chunked.quantize_rows_into(r0, &w[r0 * k..(r0 + rows) * k]);
    }
    assert_eq!(chunked.w, whole.w, "行チャンクで重みが変わる");
    assert_eq!(chunked.scale, whole.scale, "行チャンクで scale が変わる");

    // 転置入力 (GPT-2 Conv1D 形式) は [n,k] へ転置した構築と一致する。
    let mut seed2 = 0x1864_0004u32;
    let wt = vec_lcg(k * n, &mut seed2);
    let mut w_bt = vec![0f32; k * n];
    for d in 0..k {
        for j in 0..n {
            w_bt[j * k + d] = wt[d * n + j];
        }
    }
    let from_col = Linear::from_colmajor(&wt, k, n, QuantMode::Int8);
    let direct = Linear::new(w_bt, k, n, QuantMode::Int8);
    let a = vec_lcg(k, &mut seed2);
    let got = from_col.apply_bt(&a, 1);
    let want = direct.apply_bt(&a, 1);
    assert_eq!(got.len(), n);
    for j in 0..n {
        assert_eq!(
            got[j].to_bits(),
            want[j].to_bits(),
            "j={j}: 転置構築が不一致"
        );
    }
}

#[test]
fn quant_mode_parse_labels_and_default() {
    for s in ["fp32", "f32", "none"] {
        assert_eq!(QuantMode::parse(s).unwrap(), QuantMode::Fp32, "{s}");
    }
    for s in ["int8", "i8", "q8"] {
        assert_eq!(QuantMode::parse(s).unwrap(), QuantMode::Int8, "{s}");
    }
    for s in ["q4", "q4_0"] {
        assert_eq!(QuantMode::parse(s).unwrap(), QuantMode::Q4_0, "{s}");
    }
    for s in ["", "INT8", "fp16", "q5", " int8"] {
        let err = QuantMode::parse(s).expect_err("未知の値は Err");
        let msg = err.to_string();
        assert!(msg.contains("got:"), "{s}: エラー文に got が無い: {msg}");
    }
    assert_eq!(QuantMode::default(), QuantMode::Fp32);
    assert_eq!(QuantMode::Fp32.label(), "fp32");
    assert_eq!(QuantMode::Int8.label(), "int8");
    assert_eq!(QuantMode::Q4_0.label(), "q4");
    // Copy + Eq: 値として複製しても同一。
    let m = QuantMode::Int8;
    let c = m;
    assert_eq!(m, c);
}

#[test]
fn linear_f32_preserves_shape_and_weight_bytes() {
    let (k, n) = (7usize, 3usize);
    let mut seed = 0x1864_0005u32;
    let w = vec_lcg(k * n, &mut seed);
    let f32_lin = Linear::new(w.clone(), k, n, QuantMode::Fp32);
    assert_eq!(f32_lin.dims(), (k, n));
    assert_eq!(f32_lin.weight_bytes(), k * n * 4);
    match &f32_lin {
        Linear::F32 {
            w: ww,
            k: kk,
            n: nn,
        } => {
            assert_eq!((*kk, *nn), (k, n));
            assert_eq!(ww, &w);
        }
        _ => panic!("Fp32 モードが F32 以外を保持"),
    }
    let q8_lin = Linear::new(w, k, n, QuantMode::Int8);
    assert_eq!(q8_lin.weight_bytes(), k * n + 4 * n);
    assert!(q8_lin.quant8().is_some());
}

#[test]
#[should_panic(expected = "weight size mismatch")]
fn quantize_rejects_wrong_weight_length() {
    let _ = Quant8Linear::quantize(&[0.0f32; 10], 7, 2);
}

#[test]
#[should_panic(expected = "k の倍数でない")]
fn quantize_rows_rejects_non_multiple_length() {
    let mut q = Quant8Linear::zeros(7, 3);
    q.quantize_rows_into(0, &[0.0f32; 8]);
}

#[test]
#[should_panic(expected = "行範囲が n を超過")]
fn quantize_rows_rejects_row_overflow() {
    let mut q = Quant8Linear::zeros(4, 3);
    q.quantize_rows_into(2, &[0.0f32; 8]);
}
