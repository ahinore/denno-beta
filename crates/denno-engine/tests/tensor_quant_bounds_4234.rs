//! Task 4234: GGUF 量子型のブロック境界・行バイト数・切り詰め入力の境界監査。
//!
//! CPU のみ・外部データ無し。対象:
//! - `GgmlType::blck_size` / `type_size` / `kquant::row_bytes_checked`
//! - `kquant::dequant_row{,_checked}` / `dequant_block_into`
//! - `tensor::i8_dot{,_checked}` / `matvec_*_i8*` / `matvec_rows_bt_q4_into`
//! - `model::moe_expert::row_bytes`
//!
//! 不変条件:
//! - 0 要素・ブロック長に載らない端数・`usize::MAX` 近傍は checked 入口で
//!   静かに `None`/`Err` になり、wrap も panic もしない。
//! - 正常なブロック列は参照スカラー実装とビット一致し、有限値だけを返す。
//! - ゼロ長の行 (k=0 / n=0) は panic せずゼロを返す。

use denno_engine::kquant::{
    dequant_block_into, dequant_row, dequant_row_checked, row_bytes_checked, GgmlType,
};
use denno_engine::model::moe_expert;
use denno_engine::quant::Q4Linear;
use denno_engine::tensor::{
    i8_dot, i8_dot_checked, i8_dot_scalar, matmul_bt_i8, matmul_bt_i8_into_checked,
    matvec_bt_i8, matvec_bt_i8_into_checked, matvec_rows_bt_i8, matvec_rows_bt_i8_into_checked,
    matvec_rows_bt_q4_into, matvec_rows_bt_q4_into_checked, quantize_row_i8,
};
use half::f16;

/// タスクで列挙された主要型と、契約として固定する (blck_size, type_size)。
const TYPES: &[(GgmlType, usize, usize)] = &[
    (GgmlType::Q4_0, 32, 18),
    (GgmlType::Q8_0, 32, 34),
    (GgmlType::Q4K, 256, 144),
    (GgmlType::Q5K, 256, 176),
    (GgmlType::Q6K, 256, 210),
    (GgmlType::Q2_0, 64, 18),
    (GgmlType::IQ2S, 256, 82),
    (GgmlType::IQ3Xxs, 256, 98),
    (GgmlType::IQ4Nl, 32, 18),
    (GgmlType::IQ4Xs, 256, 136),
    (GgmlType::F16, 1, 2),
    (GgmlType::Bf16, 1, 2),
    (GgmlType::F32, 1, 4),
];

fn largest_multiple_of(bs: usize) -> usize {
    usize::MAX - (usize::MAX % bs)
}

fn assert_bits_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: 長さ不一致");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: [{i}] ビット不一致 ({g} vs {w})");
    }
}

// ===========================================================================
// 1. ブロックサイズ / 型サイズ / 行バイト数
// ===========================================================================

#[test]
fn block_and_type_size_table_is_pinned() {
    for &(ty, bs, ts) in TYPES {
        assert_eq!(ty.blck_size(), bs, "{:?}: blck_size", ty);
        assert_eq!(ty.type_size(), ts, "{:?}: type_size", ty);
        assert!(bs > 0 && ts > 0);
    }
}

#[test]
fn row_bytes_checked_handles_zero_tail_and_overflow() {
    for &(ty, bs, ts) in TYPES {
        // 0 要素の行は 0 バイト (要素なしは正当な形)。
        assert_eq!(row_bytes_checked(ty, 0), Some(0), "{ty:?}: k=0");
        // ブロック境界ちょうど。
        assert_eq!(row_bytes_checked(ty, bs), Some(ts), "{ty:?}: 1 ブロック");
        assert_eq!(row_bytes_checked(ty, bs * 3), Some(3 * ts), "{ty:?}: 3 ブロック");
        // 端数は None (黙って切り捨てない)。
        if bs > 1 {
            assert_eq!(row_bytes_checked(ty, bs + 1), None, "{ty:?}: 端数");
            assert_eq!(row_bytes_checked(ty, 1), None, "{ty:?}: bs 未満");
        }
        // usize::MAX 近傍: 期待値は checked 演算そのもの。wrap して別の値に
        // ならないこと。ts > bs の型 (Q8_0/F16/F32) は最大ブロック数でも溢れる。
        let huge = largest_multiple_of(bs);
        let want = (huge / bs).checked_mul(ts);
        assert_eq!(row_bytes_checked(ty, huge), want, "{ty:?}: huge");
        if ts > bs {
            assert_eq!(want, None, "{ty:?}: 最大ブロック数 x type_size は溢れるはず");
        } else {
            assert!(want.is_some(), "{ty:?}: 最大ブロック数 x type_size は収まるはず");
        }
    }
}

#[test]
fn moe_expert_row_bytes_rejects_zero_tail_and_overflow() {
    for &(ty, bs, ts) in TYPES {
        assert!(moe_expert::row_bytes(ty, 0).is_err(), "{ty:?}: n_in=0");
        assert_eq!(moe_expert::row_bytes(ty, bs).unwrap(), ts, "{ty:?}: 1 ブロック");
        assert_eq!(
            moe_expert::row_bytes(ty, bs * 5).unwrap(),
            5 * ts,
            "{ty:?}: 5 ブロック"
        );
        if bs > 1 {
            assert!(moe_expert::row_bytes(ty, bs + 1).is_err(), "{ty:?}: 端数");
        }
        let huge = largest_multiple_of(bs);
        match (huge / bs).checked_mul(ts) {
            Some(v) => assert_eq!(moe_expert::row_bytes(ty, huge).unwrap(), v),
            None => assert!(moe_expert::row_bytes(ty, huge).is_err(), "{ty:?}: 溢れ"),
        }
    }
}

// ===========================================================================
// 2. dequant: 切り詰め / 0 要素 / 桁溢れを非 panic で拒否
// ===========================================================================

#[test]
fn dequant_row_checked_rejects_truncated_and_overflow() {
    for &(ty, bs, ts) in TYPES {
        // 0 要素の行は空ブロックで Ok。
        assert_eq!(dequant_row_checked(ty, &[], 0).unwrap(), Vec::<f32>::new());

        // 正常 1 ブロック (全ゼロ) は Ok で bs 要素。
        let zero = vec![0u8; ts];
        let out = dequant_row_checked(ty, &zero, bs).expect("正常ブロックは通る");
        assert_eq!(out.len(), bs);
        assert!(out.iter().all(|v| v.is_finite()), "{ty:?}: 非有限値");

        // 1 バイトでも足りない / 余る入力は Err。
        assert!(dequant_row_checked(ty, &zero[..ts - 1], bs).is_err(), "{ty:?}: 切り詰め");
        let mut extra = zero.clone();
        extra.push(0);
        assert!(dequant_row_checked(ty, &extra, bs).is_err(), "{ty:?}: 余剰");

        // ブロック長に載らない要素数は Err。
        if bs > 1 {
            assert!(dequant_row_checked(ty, &zero, bs + 1).is_err(), "{ty:?}: 端数");
        }

        // usize::MAX 近傍は、たとえブロック境界でもバイト数が溢れて Err。
        let huge = largest_multiple_of(bs);
        assert!(
            dequant_row_checked(ty, &[], huge).is_err(),
            "{ty:?}: 巨大 n が Err にならない"
        );
        assert!(
            dequant_row_checked(ty, &[], usize::MAX).is_err(),
            "{ty:?}: usize::MAX が Err にならない"
        );
    }
}

// ===========================================================================
// 3. 正常ブロックは参照スカラー実装とビット一致
// ===========================================================================

#[test]
fn dequant_scalar_types_match_reference_bits() {
    // F32
    let vals = [1.0f32, -2.5, 3.25, 0.0];
    let mut bytes = Vec::new();
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert_bits_eq(&dequant_row(GgmlType::F32, &bytes, vals.len()), &vals, "F32");

    // F16
    let vals16 = [0.5f32, -1.5, 2.0, -0.25];
    let mut bytes = Vec::new();
    for v in vals16 {
        bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    assert_bits_eq(&dequant_row(GgmlType::F16, &bytes, vals16.len()), &vals16, "F16");

    // BF16 (上位 16bit をそのまま置く)
    let vals_bf = [1.0f32, -2.0, 0.5, 3.0];
    let mut bytes = Vec::new();
    for v in vals_bf {
        let hi = (v.to_bits() >> 16) as u16;
        bytes.extend_from_slice(&hi.to_le_bytes());
    }
    assert_bits_eq(&dequant_row(GgmlType::Bf16, &bytes, vals_bf.len()), &vals_bf, "BF16");
}

#[test]
fn dequant_q4_0_matches_scalar_reference() {
    let d = 0.5f32;
    let qs: [u8; 16] = [
        0x0f, 0x00, 0x88, 0x71, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x20, 0x30,
        0x40, 0x50,
    ];
    let mut block = Vec::with_capacity(18);
    block.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    block.extend_from_slice(&qs);

    let mut want = vec![0f32; 32];
    for j in 0..16 {
        want[j] = ((qs[j] & 0x0f) as i32 - 8) as f32 * d;
        want[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
    }
    let got = dequant_row(GgmlType::Q4_0, &block, 32);
    assert_bits_eq(&got, &want, "Q4_0");
    assert!(got.iter().all(|v| v.is_finite()));
}

#[test]
fn dequant_q8_0_matches_scalar_reference() {
    let d = 0.25f32;
    let mut block = Vec::with_capacity(34);
    block.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    let mut want = vec![0f32; 32];
    for j in 0..32 {
        let q = (j as i32 - 16) as i8;
        block.push(q as u8);
        want[j] = q as f32 * d;
    }
    let got = dequant_row(GgmlType::Q8_0, &block, 32);
    assert_bits_eq(&got, &want, "Q8_0");
    assert!(got.iter().all(|v| v.is_finite()));
}

#[test]
fn dequant_q2_0_matches_scalar_reference() {
    let d = 0.5f32;
    let qs: [u8; 16] = [
        0x00, 0x55, 0xaa, 0xff, 0x1b, 0x2d, 0x3f, 0x40, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc,
        0xde, 0xf0,
    ];
    let mut block = Vec::with_capacity(18);
    block.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    block.extend_from_slice(&qs);

    let mut want = vec![0f32; 64];
    for j in 0..64 {
        let q = ((qs[j / 4] >> ((j % 4) * 2)) & 0x03) as i32;
        want[j] = (q - 1) as f32 * d;
    }
    let got = dequant_row(GgmlType::Q2_0, &block, 64);
    assert_bits_eq(&got, &want, "Q2_0");
    assert!(got.iter().all(|v| v.is_finite()));
}

#[test]
fn dequant_all_types_row_block_consistent_and_finite() {
    for &(ty, bs, ts) in TYPES {
        // 2 ブロック分の全ゼロ列 (スケール 0 → 全要素 0、必ず有限)。
        let n = bs * 2;
        let blocks = vec![0u8; ts * 2];
        let row = dequant_row(ty, &blocks, n);
        assert_eq!(row.len(), n);
        assert!(row.iter().all(|v| v.is_finite()), "{ty:?}: 非有限値");

        // checked 版は同じビット列。
        let checked = dequant_row_checked(ty, &blocks, n).expect("正常列");
        assert_bits_eq(&row, &checked, &format!("{ty:?} checked"));

        // 1 ブロックずつ開いた結果を連結したものと一致する。
        let mut per_block = Vec::with_capacity(n);
        for b in 0..2 {
            let mut out = vec![f32::NAN; bs];
            dequant_block_into(ty, &blocks[b * ts..(b + 1) * ts], &mut out);
            per_block.extend_from_slice(&out);
        }
        assert_bits_eq(&row, &per_block, &format!("{ty:?} block_into"));
    }
}

// ===========================================================================
// 4. dot / matvec: 切り詰め拒否・ゼロ長・正常時の厳密一致
// ===========================================================================

fn lcg_i8(len: usize, seed: u32) -> Vec<i8> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) % 255) as i32 as i8
        })
        .collect()
}

fn lcg_f32(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

#[test]
fn i8_dot_checked_rejects_length_mismatch() {
    assert_eq!(i8_dot_checked(&[], &[]), Some(0));
    assert_eq!(i8_dot_checked(&[1, 2, 3], &[4, 5, 6]), Some(i8_dot_scalar(&[1, 2, 3], &[4, 5, 6])));
    assert_eq!(i8_dot_checked(&[1, 2, 3], &[4, 5]), None);
    assert_eq!(i8_dot_checked(&[], &[1]), None);

    // SIMD 経路とスカラー参照の一致 (通常長)。
    let a = lcg_i8(257, 11);
    let b = lcg_i8(257, 12);
    assert_eq!(i8_dot(&a, &b), i8_dot_scalar(&a, &b));
    assert_eq!(i8_dot_checked(&a, &b), Some(i8_dot_scalar(&a, &b)));
}

#[test]
fn i8_matvec_zero_length_rows_are_safe() {
    // k=0, n=3, m=1 (scale は n 個必要)
    assert_eq!(matvec_bt_i8(&[], &[], &[1.0; 3], 0, 3), vec![0.0; 3]);
    // k=0, n=3, m=4 (以前は par_chunks_exact(0) で panic していた)
    assert_eq!(matvec_rows_bt_i8(&[], &[], &[1.0; 3], 0, 3, 4), vec![0.0; 12]);
    assert_eq!(matmul_bt_i8(&[], &[], &[1.0; 3], 4, 0, 3), vec![0.0; 12]);
    // n=0 は空のまま。
    assert!(matvec_rows_bt_i8(&[], &[], &[], 4, 0, 3).is_empty());
    assert!(matmul_bt_i8(&[], &[], &[], 3, 4, 0).is_empty());

    let mut out = vec![f32::NAN; 12];
    matvec_rows_bt_i8_into_checked(&[], &[], &[1.0; 3], 0, 3, 4, &mut out).unwrap();
    assert_eq!(out, vec![0.0; 12]);
}

#[test]
fn i8_matvec_checked_rejects_truncated_buffers() {
    let (k, n, m) = (8usize, 5usize, 3usize);
    let a = lcg_f32(m * k, 21);
    let q = lcg_i8(k * n, 22);
    let scale = vec![0.01f32; n];
    let mut out = vec![0.0f32; m * n];

    // 正常形は Ok。
    matvec_rows_bt_i8_into_checked(&a, &q, &scale, k, n, m, &mut out).unwrap();
    matmul_bt_i8_into_checked(&a, &q, &scale, m, k, n, &mut out).unwrap();

    // q を 1 要素削る。
    assert!(matvec_rows_bt_i8_into_checked(&a, &q[..q.len() - 1], &scale, k, n, m, &mut out).is_err());
    assert!(matmul_bt_i8_into_checked(&a, &q[..q.len() - 1], &scale, m, k, n, &mut out).is_err());
    // scale を削る。
    assert!(matvec_rows_bt_i8_into_checked(&a, &q, &scale[..n - 1], k, n, m, &mut out).is_err());
    // out を削る。
    let mut small = vec![0.0f32; m * n - 1];
    assert!(matvec_rows_bt_i8_into_checked(&a, &q, &scale, k, n, m, &mut small).is_err());
    // a を削る。
    assert!(matvec_rows_bt_i8_into_checked(&a[..m * k - 1], &q, &scale, k, n, m, &mut out).is_err());

    // 単一 matvec も同様。
    let mut out1 = vec![0.0f32; n];
    matvec_bt_i8_into_checked(&a[..k], &q, &scale, k, n, &mut out1).unwrap();
    assert!(matvec_bt_i8_into_checked(&a[..k], &q[..q.len() - 1], &scale, k, n, &mut out1).is_err());

    // 次元積の桁溢れは Err (確保へ進まない)。
    let mut huge_out = vec![0.0f32; n];
    assert!(matvec_bt_i8_into_checked(&a[..k], &q, &scale, usize::MAX, 2, &mut huge_out).is_err());
    assert!(matmul_bt_i8_into_checked(&a, &q, &scale, 2, usize::MAX, 2, &mut out).is_err());
}

#[test]
fn i8_matvec_matches_scalar_reference_bits() {
    let (k, n, m) = (37usize, 19usize, 4usize);
    let a = lcg_f32(m * k, 31);
    let q = lcg_i8(k * n, 32);
    let scale: Vec<f32> = (0..n).map(|j| 0.001 + 0.002 * j as f32).collect();

    let got = matvec_rows_bt_i8(&a, &q, &scale, k, n, m);
    let got_mm = matmul_bt_i8(&a, &q, &scale, m, k, n);

    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let (aq, ascale) = quantize_row_i8(arow);
        let single = matvec_bt_i8(arow, &q, &scale, k, n);
        for j in 0..n {
            let mut dot = 0i32;
            for d in 0..k {
                dot += aq[d] as i32 * q[j * k + d] as i32;
            }
            let want = dot as f32 * ascale * scale[j];
            assert_eq!(got[i * n + j].to_bits(), want.to_bits(), "rows[{i}][{j}]");
            assert_eq!(got_mm[i * n + j].to_bits(), want.to_bits(), "matmul[{i}][{j}]");
            assert_eq!(single[j].to_bits(), want.to_bits(), "single[{i}][{j}]");
        }
    }
}

// ===========================================================================
// 5. Q4_0 matvec: ゼロ長・切り詰め・参照一致
// ===========================================================================

#[test]
fn q4_matvec_zero_length_and_checked_edges() {
    // n=0 は `par_chunks_exact_mut(0)` を踏まずに返る。
    let mut out0: Vec<f32> = Vec::new();
    matvec_rows_bt_q4_into(&[], &[], 0, 0, 1, &mut out0);
    assert!(out0.is_empty());

    // k=0, n=2, m=1 はゼロ。
    let mut out = vec![f32::NAN; 2];
    matvec_rows_bt_q4_into_checked(&[], &[], 0, 2, 1, &mut out).unwrap();
    assert_eq!(out, vec![0.0; 2]);

    // 端数 k / 切り詰め blocks / 桁溢れ次元は Err。
    assert!(matvec_rows_bt_q4_into_checked(&[], &[], 33, 2, 1, &mut out).is_err());
    let k = 64usize;
    let n = 2usize;
    let rb = Q4Linear::row_bytes(k);
    let blocks = vec![0u8; n * rb];
    let a = vec![0.0f32; k];
    let mut out2 = vec![0.0f32; n];
    matvec_rows_bt_q4_into_checked(&a, &blocks, k, n, 1, &mut out2).unwrap();
    assert_eq!(out2, vec![0.0; n]);
    assert!(
        matvec_rows_bt_q4_into_checked(&a, &blocks[..blocks.len() - 1], k, n, 1, &mut out2)
            .is_err()
    );

    // k = usize::MAX-31 (32 の倍数) + n=4 は行バイト積が溢れて Err。
    let huge_k = usize::MAX - 31;
    assert!(matvec_rows_bt_q4_into_checked(&[], &[], huge_k, 4, 1, &mut out).is_err());
}

#[test]
fn q4_matvec_matches_dequant_reference_bits() {
    let (k, n, m) = (64usize, 3usize, 2usize);
    let w = lcg_f32(k * n, 41);
    let q = Q4Linear::quantize(&w, k, n);
    let blocks: &[u8] = &q.blocks;
    let a = lcg_f32(m * k, 42);

    let mut got = vec![0.0f32; m * n];
    matvec_rows_bt_q4_into(&a, blocks, k, n, m, &mut got);

    // 参照: 行 j を dequant_row で開き、d 昇順に逐次累積する。
    let rb = Q4Linear::row_bytes(k);
    for i in 0..m {
        for j in 0..n {
            let wrow = dequant_row(GgmlType::Q4_0, &blocks[j * rb..(j + 1) * rb], k);
            let mut acc = 0f32;
            for d in 0..k {
                acc += a[i * k + d] * wrow[d];
            }
            assert_eq!(got[i * n + j].to_bits(), acc.to_bits(), "q4[{i}][{j}]");
            assert!(got[i * n + j].is_finite());
        }
    }
}
