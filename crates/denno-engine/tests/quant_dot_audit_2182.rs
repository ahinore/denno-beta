//! task 2182: `denno_engine::quant` の旧来の量子化形式 (`Quant8Linear` /
//! `Q4Linear` / `Linear`) のブロック整合・端数・空スライス・内積数値の監査。
//!
//! 対象は公開 API のみ (CPU のみ・合成データのみ):
//! - `Q4_BLOCK_ELEMS` / `Q4_BLOCK_BYTES` / `Q4Linear::row_bytes` の整合
//! - `Q4Linear::quantize` / `dequantize` / `dequant_row_into` の誤差上限
//!   (ゼロ・定数・交互符号ブロック)
//! - `Q4Linear::from_gguf_blocks` の fail-closed 境界 (空・非整列・長さ不一致・
//!   checked overflow)
//! - Q4 / Q8 の内積 (`Linear::apply_bt` / `apply_bt_rows` / `apply_batch_bt`) を
//!   独立な f64 参照と突き合わせる。精度は絶対 1e-4 + 相対 1e-5。
//! - 空 (k=0) スライスで panic しないこと
//! - 非整列 k の拒否 (Q4 は 32 の倍数必須) と、Q8 では任意 k が通ること
//! - 同一入力の繰り返し実行がビット一致すること (決定性)

use denno_engine::quant::{
    Linear, Q4Linear, Quant8Linear, QuantMode, Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS,
};
use denno_engine::tensor::quantize_row_i8;

/// f64 参照との比較。精度標準: 絶対 1e-4 + 相対 1e-5。
fn assert_close(got: f32, want: f64, ctx: &str) {
    assert!(got.is_finite(), "{ctx}: 非有限値 {got}");
    let tol = 1e-4 + 1e-5 * want.abs();
    assert!(
        (got as f64 - want).abs() <= tol,
        "{ctx}: got {got} want {want} (|Δ|={} > tol {tol})",
        (got as f64 - want).abs()
    );
}

/// 決定論的な疑似乱数 (LCG)。[-1, 1)。
fn lcg_vec(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 8) & 0xffff) as f32 / 65535.0 * 2.0 - 1.0
        })
        .collect()
}

/// Q4_0 ブロック列を f64 へ展開する (Q4Linear::dequantize と独立な実装)。
fn q4_dequant_f64(blocks: &[u8], k: usize, n: usize) -> Vec<f64> {
    let nb = k / Q4_BLOCK_ELEMS;
    let mut out = vec![0.0f64; k * n];
    for j in 0..n {
        for b in 0..nb {
            let blk = &blocks[(j * nb + b) * Q4_BLOCK_BYTES..][..Q4_BLOCK_BYTES];
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32() as f64;
            for i in 0..16 {
                let byte = blk[2 + i];
                out[j * k + b * 32 + i] = d * (((byte & 0x0f) as i32 - 8) as f64);
                out[j * k + b * 32 + i + 16] = d * (((byte >> 4) as i32 - 8) as f64);
            }
        }
    }
    out
}

/// Q8 の内積を f64 で計算する (アクティベーション量子化は本体と同じ規則)。
fn q8_dot_f64(a: &[f32], w: &[i8], scale: f32) -> f64 {
    let (aq, ascale) = quantize_row_i8(a);
    let dot: f64 = aq.iter().zip(w).map(|(&x, &y)| x as f64 * y as f64).sum();
    dot * ascale as f64 * scale as f64
}

// ---------------------------------------------------------------------------
// ブロック定数と行長
// ---------------------------------------------------------------------------

#[test]
fn q4_block_constants_and_row_bytes_are_consistent() {
    assert_eq!(Q4_BLOCK_ELEMS, 32);
    assert_eq!(Q4_BLOCK_BYTES, 18);
    // 32 要素 = f16 scale 2B + ニブル 16B。
    assert_eq!(Q4Linear::row_bytes(32), 18);
    assert_eq!(Q4Linear::row_bytes(64), 36);
    assert_eq!(Q4Linear::row_bytes(96), 54);
    assert_eq!(Q4Linear::row_bytes(0), 0);
    // 非整列 k は panic せず切り捨て (呼び出し側が 32 倍数を保証する契約)。
    assert_eq!(Q4Linear::row_bytes(31), 0);
    assert_eq!(Q4Linear::row_bytes(63), 18);
    assert_eq!(Q4Linear::row_bytes(65), 36);

    let (k, n) = (96usize, 3usize);
    let w = lcg_vec(k * n, 0x2182_0001);
    let q = Q4Linear::quantize(&w, k, n);
    assert_eq!(q.blocks.len(), n * Q4Linear::row_bytes(k));
    assert_eq!(q.weight_bytes(), n * Q4Linear::row_bytes(k));
    assert!(!q.blocks.is_mapped());
}

// ---------------------------------------------------------------------------
// Q4 量子化誤差 (ゼロ・定数・交互符号)
// ---------------------------------------------------------------------------

#[test]
fn q4_zero_block_dequantizes_to_zero() {
    let k = 64usize;
    let q = Q4Linear::quantize(&vec![0.0f32; k], k, 1);
    let dq = q.dequantize();
    assert_eq!(dq.len(), k);
    assert!(dq.iter().all(|&v| v == 0.0), "全ゼロブロックがゼロでない");
    // -0.0 でも == 0.0 で比較できる (符号は契約に含めない)。
    assert!(dq.iter().all(|v| v.is_finite()));
}

#[test]
fn q4_constant_block_is_exact_within_f16_scale_error() {
    let k = 32usize;
    for &c in &[0.5f32, -0.5, 1.0, -1.0, 0.25, -0.125] {
        let q = Q4Linear::quantize(&vec![c; k], k, 1);
        let dq = q.dequantize();
        let d = half::f16::from_le_bytes([q.blocks[0], q.blocks[1]])
            .to_f32()
            .abs();
        for (i, &v) in dq.iter().enumerate() {
            // 定数ブロックは最大振幅がちょうど -8 に写る。誤差は f16 スケール
            // 丸めのみ (d*0.5 より小さい)。
            let err = (v - c).abs();
            assert!(
                err <= d * 0.5 + c.abs() * 1e-3,
                "c={c} i={i}: err {err} d={d}"
            );
        }
    }
}

#[test]
fn q4_alternating_and_random_blocks_within_half_scale() {
    let k = 128usize;
    // 正側 0.5 / 負側 -0.25 の交互符号 (飽和しない値域) → 誤差は d/2 以内。
    let alt: Vec<f32> = (0..k)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.25 })
        .collect();
    let q = Q4Linear::quantize(&alt, k, 1);
    let dq = q.dequantize();
    for b in 0..(k / Q4_BLOCK_ELEMS) {
        let blk = &q.blocks[b * Q4_BLOCK_BYTES..][..Q4_BLOCK_BYTES];
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32().abs();
        for i in 0..Q4_BLOCK_ELEMS {
            let idx = b * Q4_BLOCK_ELEMS + i;
            let err = (alt[idx] - dq[idx]).abs();
            assert!(
                err <= d * 0.5 + alt[idx].abs() * 1e-3 + 1e-6,
                "alt b={b} i={i}: err {err} > d/2={}",
                d * 0.5
            );
        }
    }

    // 乱数ブロックは反対符号の極値が飽和し得る (ggml Q4_0 と同じ非対称
    // レンジ)。誤差上限は 1 ブロックスケール d。
    let w = lcg_vec(k, 0x2182_0002);
    let q = Q4Linear::quantize(&w, k, 1);
    let dq = q.dequantize();
    for b in 0..(k / Q4_BLOCK_ELEMS) {
        let blk = &q.blocks[b * Q4_BLOCK_BYTES..][..Q4_BLOCK_BYTES];
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32().abs();
        for i in 0..Q4_BLOCK_ELEMS {
            let idx = b * Q4_BLOCK_ELEMS + i;
            let err = (w[idx] - dq[idx]).abs();
            assert!(
                err <= d + w[idx].abs() * 1e-3 + 1e-6,
                "rand b={b} i={i}: err {err} > d={d} w={} dq={}",
                w[idx],
                dq[idx]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Q4 内積の f64 パリティ
// ---------------------------------------------------------------------------

#[test]
fn q4_dot_matches_f64_reference_on_zero_constant_alternating() {
    let (k, n) = (128usize, 3usize);
    let patterns: Vec<(&str, Vec<f32>)> = vec![
        ("zero", vec![0.0; k]),
        ("const", vec![0.5; k]),
        ("negconst", vec![-0.75; k]),
        (
            "alternating",
            (0..k)
                .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
        ),
        ("random", lcg_vec(k, 0x2182_0003)),
    ];
    let w = lcg_vec(k * n, 0x2182_0004);
    let q = Q4Linear::quantize(&w, k, n);
    let dq = q4_dequant_f64(&q.blocks, k, n);
    let lin = Linear::new(w, k, n, QuantMode::Q4_0);
    for (name, a) in &patterns {
        let got = lin.apply_bt(a, 1);
        assert_eq!(got.len(), n);
        for j in 0..n {
            let want: f64 = (0..k).map(|d| a[d] as f64 * dq[j * k + d]).sum();
            assert_close(got[j], want, &format!("q4 {name} j={j}"));
        }
    }
}

#[test]
fn q4_alternating_weights_and_input_dot_is_signed_sum() {
    // w は ±0.5 の交互、a も ±1 の交互 (同符号) → 内積は k*0.5 に近い正値。
    let k = 64usize;
    let w: Vec<f32> = (0..k)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    let a: Vec<f32> = (0..k)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let q = Q4Linear::quantize(&w, k, 1);
    let dq = q4_dequant_f64(&q.blocks, k, 1);
    let want: f64 = (0..k).map(|d| a[d] as f64 * dq[d]).sum();
    let got = Linear::new(w, k, 1, QuantMode::Q4_0).apply_bt(&a, 1);
    assert_close(got[0], want, "q4 alternating signed sum");
    // 反転した入力は符号が反転する。
    let neg_a: Vec<f32> = a.iter().map(|v| -v).collect();
    let got_neg = Linear::new(
        (0..k)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect(),
        k,
        1,
        QuantMode::Q4_0,
    )
    .apply_bt(&neg_a, 1);
    assert_eq!(got_neg[0].signum(), -got[0].signum());
}

#[test]
fn q4_batch_rows_bit_match_single_row() {
    let (k, n, m) = (64usize, 5usize, 3usize);
    let w = lcg_vec(k * n, 0x2182_0005);
    let a = lcg_vec(k * m, 0x2182_0006);
    let lin = Linear::new(w, k, n, QuantMode::Q4_0);
    let batched = lin.apply_bt_rows(&a, m);
    let batch_bt = lin.apply_batch_bt(&a, m);
    assert_eq!(batched.len(), m * n);
    assert_eq!(batch_bt.len(), m * n);
    for i in 0..m {
        let single = lin.apply_bt(&a[i * k..][..k], 1);
        for j in 0..n {
            assert_eq!(
                batched[i * n + j].to_bits(),
                single[j].to_bits(),
                "i={i} j={j}: apply_bt_rows が単行と不一致"
            );
            assert_eq!(
                batch_bt[i * n + j].to_bits(),
                single[j].to_bits(),
                "i={i} j={j}: apply_batch_bt が単行と不一致"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Q4 の整列・fail-closed 境界
// ---------------------------------------------------------------------------

#[test]
fn q4_from_gguf_blocks_fail_closed_on_bad_shapes() {
    let (k, n) = (64usize, 2usize);
    let w = lcg_vec(k * n, 0x2182_0007);
    let q = Q4Linear::quantize(&w, k, n);
    let bytes = q.blocks.as_slice();

    let ok = Q4Linear::from_gguf_blocks(bytes, k, n).expect("正しい形は受理するはず");
    assert_eq!(ok.blocks.as_slice(), bytes);
    assert_eq!(ok.dequantize(), q.dequantize());

    // 長さ不一致は None (fail-closed)。
    assert!(Q4Linear::from_gguf_blocks(&bytes[..bytes.len() - 1], k, n).is_none());
    let mut longer = bytes.to_vec();
    longer.push(0);
    assert!(Q4Linear::from_gguf_blocks(&longer, k, n).is_none());
    // k が 32 の倍数でない / 0。
    assert!(Q4Linear::from_gguf_blocks(bytes, 31, n).is_none());
    assert!(Q4Linear::from_gguf_blocks(bytes, 33, n).is_none());
    assert!(Q4Linear::from_gguf_blocks(&[], 0, 0).is_none());
    // n の乗算が overflow する形も None (panic しない)。
    assert!(Q4Linear::from_gguf_blocks(bytes, 32, usize::MAX).is_none());
    // 空 (n=0) は形として整合するので受理される。
    let empty = Q4Linear::from_gguf_blocks(&[], 32, 0).expect("n=0 は整合");
    assert_eq!(empty.blocks.len(), 0);
}

#[test]
#[should_panic(expected = "multiple of 32")]
fn q4_zeros_rejects_unaligned_k() {
    let _ = Q4Linear::zeros(33, 1);
}

#[test]
#[should_panic(expected = "multiple of 32")]
fn q4_matvec_rejects_unaligned_k() {
    let mut out = vec![0.0f32; 1];
    denno_engine::tensor::matvec_rows_bt_q4_into(&[0.0f32; 33], &[], 33, 1, 1, &mut out);
}

// ---------------------------------------------------------------------------
// Q8 内積の f64 パリティ (任意 k / ゼロ・定数・交互符号)
// ---------------------------------------------------------------------------

#[test]
fn q8_dot_matches_f64_reference_across_dims() {
    for &k in &[1usize, 7, 31, 32, 33, 128] {
        let n = 4usize;
        let w = lcg_vec(k * n, 0x2182_0010 + k as u32);
        let q = Quant8Linear::quantize(&w, k, n);
        let lin = Linear::new(w.clone(), k, n, QuantMode::Int8);
        let patterns: Vec<(&str, Vec<f32>)> = vec![
            ("zero", vec![0.0; k]),
            ("const", vec![0.5; k]),
            ("negconst", vec![-0.25; k]),
            (
                "alternating",
                (0..k)
                    .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                    .collect(),
            ),
            ("random", lcg_vec(k, 0x2182_0020 + k as u32)),
        ];
        for (name, a) in &patterns {
            let got = lin.apply_bt(a, 1);
            for j in 0..n {
                let want = q8_dot_f64(a, &q.w[j * k..][..k], q.scale[j]);
                assert_close(got[j], want, &format!("q8 k={k} {name} j={j}"));
            }
        }
    }
}

#[test]
fn q8_constant_weights_produce_expected_scale() {
    // 定数重み c の行は scale = |c|/127、q は全要素 ±127 に写る。
    let (k, n) = (33usize, 2usize);
    let w = vec![0.5f32; k * n];
    let q = Quant8Linear::quantize(&w, k, n);
    let a = vec![1.0f32; k];
    let lin = Linear::new(w, k, n, QuantMode::Int8);
    let got = lin.apply_bt(&a, 1);
    for j in 0..n {
        let want = q8_dot_f64(&a, &q.w[j * k..][..k], q.scale[j]);
        assert_close(got[j], want, &format!("q8 const j={j}"));
        // 定数重み・定数入力の解析値 (量子化誤差のみ)。
        let analytic = k as f64 * 0.5;
        assert_close(got[j], analytic, &format!("q8 const analytic j={j}"));
    }
}

// ---------------------------------------------------------------------------
// 空 (k=0) スライス
// ---------------------------------------------------------------------------

#[test]
fn empty_k_is_a_noop_for_q8_and_q4() {
    // Q8: 重みゼロ本・k=0 の構築と適用が panic しない。
    let q8 = Quant8Linear::quantize(&[], 0, 4);
    assert_eq!((q8.k, q8.n), (0, 4));
    assert!(q8.dequantize().is_empty());
    let lin8 = Linear::new(vec![], 0, 4, QuantMode::Int8);
    let out8 = lin8.apply_bt(&[], 1);
    assert_eq!(out8.len(), 4);
    assert!(out8.iter().all(|&v| v == 0.0), "k=0 の出力がゼロでない");

    // 行チャンク書き込みも k=0 なら空スライスで no-op。
    let mut chunked = Quant8Linear::zeros(0, 4);
    chunked.quantize_rows_into(0, &[]);
    assert!(chunked.w.is_empty());

    // Q4: k=0 は 32 の倍数 (0) として整合し、構築・展開・適用が panic しない。
    let q4 = Q4Linear::quantize(&[], 0, 4);
    assert_eq!((q4.k, q4.n), (0, 4));
    assert!(q4.blocks.is_empty());
    assert!(q4.dequantize().is_empty());
    let mut out4 = vec![0.0f32; 4];
    denno_engine::tensor::matvec_rows_bt_q4_into(&[], &[], 0, 4, 1, &mut out4);
    assert!(out4.iter().all(|&v| v == 0.0), "k=0 の Q4 出力がゼロでない");

    let mut chunked4 = Q4Linear::zeros(0, 4);
    chunked4.quantize_rows_into(0, &[]);
    assert!(chunked4.blocks.is_empty());
}

// ---------------------------------------------------------------------------
// 決定性
// ---------------------------------------------------------------------------

#[test]
fn repeated_dot_is_bit_identical() {
    let (k, n) = (64usize, 3usize);
    let w = lcg_vec(k * n, 0x2182_0030);
    let a = lcg_vec(k, 0x2182_0031);
    for mode in [QuantMode::Int8, QuantMode::Q4_0] {
        let lin = Linear::new(w.clone(), k, n, mode);
        let first = lin.apply_bt(&a, 1);
        for _ in 0..3 {
            let again = lin.apply_bt(&a, 1);
            for j in 0..n {
                assert_eq!(
                    first[j].to_bits(),
                    again[j].to_bits(),
                    "mode={mode:?} j={j}: 非決定論"
                );
            }
        }
    }
}
