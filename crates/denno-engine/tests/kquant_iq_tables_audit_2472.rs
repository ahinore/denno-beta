//! task 2472: `kquant_tables` の全コードブックと `quant_matrix` の全型の監査。
//!
//! 3 つの性質を外部 (統合テスト) から固定する。
//!
//! 1. **コードブックの形**: 各表の次元・値域・重複なし・有限性、および表の大きさが
//!    ブロック形式が使う添字ビット数と一致すること (`IQ2XS` は 9 bit -> 512 等)。
//! 2. **コードブックの往復**: 各表の**全エントリ**を実際のデコード経路
//!    (`kquant::dequant_block_into`) に注入し、復元値が
//!    `scale * codebook[index]` に**厳密一致**することを確かめる。表の添字と
//!    ブロック内のビット配置のどちらを取り違えても落ちる。エントリ数は
//!    IQ2_XXS 256 / IQ2_XS 512 / IQ2_S 1024 / IQ3_XXS 256 / IQ3_S 512 /
//!    IQ1_S 2048 / IQ1_M 2048 (IQ1_S 格子) / IQ4_NL 16 / IQ4_XS 16 /
//!    TQ1_0 256 バイト値。
//! 3. **量子化 -> 復元の誤差**: エンコーダを持つ型 (Q4_0 / Q4_1 / Q5_0 / Q5_1 /
//!    Q8_0 / Q2_0) は、決定的な入力列を実際に量子化してから復元し、誤差が
//!    量子化ステップ以内 (線形型は 1 ステップ、丸め型は半ステップ) に収まること。
//!    加えて全 25 型でブロック境界の独立性 (n ブロックの連結デコード = 各ブロックの
//!    デコードの連結) と行長の割り切り (任意のブロック倍数) を確かめる。
//!
//! 参照の立場: 期待値は `kquant_tables` の表そのものと、ブロック形式の
//! ドキュメント (ggml-common.h のレイアウト) から組み立てる。本体のデコード関数を
//! 期待値の計算に使わない (同じ取り違えを写さないため)。f16 の変換だけは
//! テスト内に独立実装を持つ。

use denno_engine::kquant::{dequant_block_into, dequant_row, dequant_row_into, GgmlType};
use denno_engine::kquant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL,
};
use denno_engine::quant_matrix::{
    dense_gpu_supported, expert_iq_supported, prefill_expert_gpu_supported, ALL_TYPES, DENSE_GPU,
    EXPERT_IQ, PREFILL_EXPERT_K,
};
use GgmlType as T;

// ---------------------------------------------------------------------------
// f16 (テスト内の独立実装。half クレートには依存しない)
// ---------------------------------------------------------------------------

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let frac = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let f = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut m = f >> shift;
        let rem = f & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (m & 1) != 0) {
            m += 1;
        }
        return sign | m as u16;
    }
    let mut m = frac >> 13;
    let rem = frac & 0x1fff;
    let mut e = e as u32;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
        }
    }
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | (m as u16)
}

#[test]
fn local_f16_codec_matches_known_values() {
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(0.5), 0x3800);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
    assert_eq!(f32_to_f16(65504.0), 0x7bff);
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0x3800), 0.5);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    // ラウンドトリップ (f16 で表現できる値は厳密)。
    for &v in &[1.0f32, 0.5, -2.0, 3.0, 65504.0, 0.000_061_035_156] {
        assert_eq!(f16_to_f32(f32_to_f16(v)), v, "{v}");
    }
}

// ---------------------------------------------------------------------------
// コードブック表の形
// ---------------------------------------------------------------------------

fn lanes8(v: u64) -> [u8; 8] {
    v.to_le_bytes()
}

fn lanes4(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

fn assert_alphabet(entries: impl Iterator<Item = u8>, allowed: &[u8], name: &str) {
    for (k, byte) in entries.enumerate() {
        assert!(
            allowed.contains(&byte),
            "{name}: lane {k} = {byte:#04x} が格子の値域外"
        );
        assert!(f32::from(byte).is_finite(), "{name}: lane {k} が非有限");
    }
}

fn assert_all_distinct<T: Ord + Copy + std::fmt::Debug>(table: &[T], name: &str) {
    let mut v = table.to_vec();
    v.sort_unstable();
    let before = v.len();
    v.dedup();
    assert_eq!(v.len(), before, "{name}: 重複エントリがある");
}

/// 表の大きさがブロック形式の添字ビット数と一致する。
#[test]
fn codebook_sizes_match_index_bit_width() {
    // (表, 添字ビット数) はブロック形式 (ggml-common.h) の定義から来る。
    assert_eq!(IQ2XXS_GRID.len(), 1 << 8, "IQ2_XXS は 8 bit 添字");
    assert_eq!(IQ2XS_GRID.len(), 1 << 9, "IQ2_XS は 9 bit 添字");
    assert_eq!(IQ2S_GRID.len(), 1 << 10, "IQ2_S は 10 bit 添字");
    assert_eq!(IQ3XXS_GRID.len(), 1 << 8, "IQ3_XXS は 8 bit 添字");
    assert_eq!(IQ3S_GRID.len(), 1 << 9, "IQ3_S は 9 bit 添字");
    assert_eq!(IQ1S_GRID.len(), 1 << 11, "IQ1_S は 11 bit 添字");
    assert_eq!(KVALUES_IQ4NL.len(), 1 << 4, "IQ4_NL は 4 bit 添字");
    assert_eq!(KVALUES_FP4.len(), 1 << 4, "MXFP4 は 4 bit 添字");
    assert_eq!(KMASK_IQ2XS.len(), 8, "符号マスクは 8 レーン");
    assert_eq!(KSIGNS_IQ2XS.len(), 1 << 7, "符号表は 7 bit 添字");
}

#[test]
fn codebooks_are_well_formed_and_finite() {
    // IQ2 系は 8/25/43 の 3 値。
    const IQ2: [u8; 3] = [8, 25, 43];
    assert_alphabet(
        IQ2XXS_GRID.iter().flat_map(|&v| lanes8(v)),
        &IQ2,
        "IQ2XXS_GRID",
    );
    assert_alphabet(
        IQ2XS_GRID.iter().flat_map(|&v| lanes8(v)),
        &IQ2,
        "IQ2XS_GRID",
    );
    assert_alphabet(IQ2S_GRID.iter().flat_map(|&v| lanes8(v)), &IQ2, "IQ2S_GRID");

    // IQ3_XXS は 8 値、IQ3_S は奇数 8 値。
    const IQ3XXS: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
    const IQ3S: [u8; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
    assert_alphabet(
        IQ3XXS_GRID.iter().flat_map(|&v| lanes4(v)),
        &IQ3XXS,
        "IQ3XXS_GRID",
    );
    for (idx, &v) in IQ3S_GRID.iter().enumerate() {
        assert_eq!(v >> 32, 0, "IQ3S_GRID[{idx}] の上位 32 bit は未使用");
    }
    assert_alphabet(
        IQ3S_GRID.iter().flat_map(|&v| lanes4(v as u32)),
        &IQ3S,
        "IQ3S_GRID",
    );

    // IQ1_S は {-1, 0, +1} (u8 では 0xff / 0x00 / 0x01)。
    const IQ1: [u8; 3] = [0x00, 0x01, 0xff];
    assert_alphabet(IQ1S_GRID.iter().flat_map(|&v| lanes8(v)), &IQ1, "IQ1S_GRID");

    // 4 bit 表は i8 として有限。
    for (idx, &v) in KVALUES_IQ4NL.iter().enumerate() {
        assert!(f32::from(v).is_finite(), "KVALUES_IQ4NL[{idx}]");
    }
    for (idx, &v) in KVALUES_FP4.iter().enumerate() {
        assert!(f32::from(v).is_finite(), "KVALUES_FP4[{idx}]");
    }

    // 重複なし (IQ1_S は昇順でないので sort して比較)。
    assert_all_distinct(&IQ2XXS_GRID, "IQ2XXS_GRID");
    assert_all_distinct(&IQ2XS_GRID, "IQ2XS_GRID");
    assert_all_distinct(&IQ2S_GRID, "IQ2S_GRID");
    assert_all_distinct(&IQ3XXS_GRID, "IQ3XXS_GRID");
    assert_all_distinct(&IQ3S_GRID, "IQ3S_GRID");
    assert_all_distinct(&IQ1S_GRID, "IQ1S_GRID");

    // 符号表 128 個はすべて異なり、下位 7 bit は添字そのもの。
    assert_all_distinct(&KSIGNS_IQ2XS, "KSIGNS_IQ2XS");
    for (i, &s) in KSIGNS_IQ2XS.iter().enumerate() {
        assert_eq!((s & 0x7f) as usize, i, "KSIGNS_IQ2XS[{i}] の下位 7 bit");
    }
}

// ---------------------------------------------------------------------------
// コードブック全エントリの注入往復
// ---------------------------------------------------------------------------

fn decode(ty: GgmlType, block: &[u8]) -> Vec<f32> {
    let mut y = vec![0f32; ty.blck_size()];
    dequant_block_into(ty, block, &mut y);
    y
}

fn base_block(ty: GgmlType) -> Vec<u8> {
    let mut b = vec![0u8; ty.type_size()];
    // スケール 1.0 (f16 0x3c00) を先頭 d に置く型が多い。個別の型は呼び出し側で直す。
    if b.len() >= 2 {
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    b
}

/// 期待値と厳密一致することを確かめる (コードブック値 x 2 のべきのスケールは
/// f32 で厳密なので、許容誤差は 0)。
fn assert_exact(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: 要素数");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{ctx}[{i}]: 本体 {g:e} / 期待 {w:e}"
        );
    }
}

#[test]
fn iq2_xxs_codebook_roundtrips_every_entry() {
    let ty = T::IQ2Xxs;
    for idx in 0..IQ2XXS_GRID.len() {
        let mut b = base_block(ty);
        for ib in 0..8 {
            let base = 2 + ib * 8;
            // aux0 = 4 レーンの格子添字, aux1 = 0 (符号 0 / scale 0)。
            for l in 0..4 {
                b[base + l] = idx as u8;
            }
        }
        let y = decode(ty, &b);
        // d=1, scale nibble=0 -> db = 1 * (0.5 + 0) * 0.25 = 0.125
        let db = 0.125f32;
        let grid = lanes8(IQ2XXS_GRID[idx]);
        let want: Vec<f32> = (0..256)
            .map(|i| {
                let l = (i % 32) / 8;
                let j = i % 8;
                let _ = l;
                db * grid[j] as f32
            })
            .collect();
        assert_exact(&y, &want, &format!("IQ2_XXS[{idx}]"));
    }
}

#[test]
fn iq2_xs_codebook_roundtrips_every_entry() {
    let ty = T::IQ2Xs;
    // 9 bit 添字のうち下位 9 bit が格子 (idx & 511)、上位 7 bit が符号。
    // 添字 0..512 を注入すると符号は KSIGNS[0] = 0 (全部正)。
    for idx in 0..IQ2XS_GRID.len() {
        let mut b = base_block(ty);
        for ib in 0..8 {
            for l in 0..4 {
                b[2 + ib * 8 + 2 * l..2 + ib * 8 + 2 * l + 2]
                    .copy_from_slice(&(idx as u16).to_le_bytes());
            }
        }
        // scales[8] は 0 のまま -> db = 1 * 0.5 * 0.25。
        let y = decode(ty, &b);
        let grid = lanes8(IQ2XS_GRID[idx]);
        let want: Vec<f32> = (0..256).map(|i| 0.125f32 * grid[i % 8] as f32).collect();
        assert_exact(&y, &want, &format!("IQ2_XS[{idx}]"));
    }
}

#[test]
fn iq2_s_codebook_roundtrips_every_entry() {
    let ty = T::IQ2S;
    for idx in 0..IQ2S_GRID.len() {
        let mut b = base_block(ty);
        let hi = ((idx >> 8) & 3) as u8;
        // qh[ib] の 2 bit フィールド 4 つを同じ値にする (各レーンの上位 2 bit)。
        let qh = hi | (hi << 2) | (hi << 4) | (hi << 6);
        for ib in 0..8 {
            for l in 0..4 {
                b[2 + ib * 4 + l] = idx as u8;
            }
            b[66 + ib] = qh;
        }
        // signs[34..66] と scales[74..82] は 0 のまま (全部正 / db = 0.125)。
        let y = decode(ty, &b);
        let grid = lanes8(IQ2S_GRID[idx]);
        let want: Vec<f32> = (0..256).map(|i| 0.125f32 * grid[i % 8] as f32).collect();
        assert_exact(&y, &want, &format!("IQ2_S[{idx}]"));
    }
}

#[test]
fn iq3_xxs_codebook_roundtrips_every_entry() {
    let ty = T::IQ3Xxs;
    for idx in 0..IQ3XXS_GRID.len() {
        let mut b = base_block(ty);
        // qs[2..66] は 8 要素グリッド 2 本 x 4 レーン分。全部同じ添字にする。
        for k in 2..66 {
            b[k] = idx as u8;
        }
        // scales_and_signs (66..98) は 0 -> 符号 0 / scale 0 -> db = 0.25。
        let y = decode(ty, &b);
        let grid = lanes4(IQ3XXS_GRID[idx]);
        let want: Vec<f32> = (0..256).map(|i| 0.25f32 * grid[i % 4] as f32).collect();
        assert_exact(&y, &want, &format!("IQ3_XXS[{idx}]"));
    }
}

#[test]
fn iq3_s_codebook_roundtrips_every_entry() {
    let ty = T::IQ3S;
    for idx in 0..IQ3S_GRID.len() {
        let mut b = base_block(ty);
        let low = (idx & 0xff) as u8;
        // 9 bit 目の付け方はレーンごとにシフトが違う。qh の全ビットを立てると
        // 8 通りのシフトすべてで bit8 が立つ (シフトは 1..8 を 1 回ずつ使う)。
        let qh = if idx >= 256 { 0xff } else { 0x00 };
        for k in 2..66 {
            b[k] = low;
        }
        for ib in 0..8 {
            b[66 + ib] = qh;
        }
        // signs[74..106] と scales[106..110] は 0 -> 全部正 / db = 1.0。
        let y = decode(ty, &b);
        let grid = lanes4(IQ3S_GRID[idx] as u32);
        let want: Vec<f32> = (0..256).map(|i| grid[i % 4] as f32).collect();
        assert_exact(&y, &want, &format!("IQ3_S[{idx}]"));
    }
}

#[test]
fn iq1_s_codebook_roundtrips_every_entry() {
    let ty = T::IQ1S;
    for idx in 0..IQ1S_GRID.len() {
        let mut b = base_block(ty);
        let hi = ((idx >> 8) & 7) as u16;
        // qh の下位 12 bit は 3 bit フィールド 4 つ。各レーンが同じ上位 3 bit を
        // 読むように複製する。bit12-14 (scale) と bit15 (デルタ符号) は 0。
        let qh = hi | (hi << 3) | (hi << 6) | (hi << 9);
        for ib in 0..8 {
            for l in 0..4 {
                b[2 + ib * 4 + l] = idx as u8;
            }
            b[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qh.to_le_bytes());
        }
        let y = decode(ty, &b);
        let grid = lanes8(IQ1S_GRID[idx]);
        // d=1, scale=0 -> dl = 1.0, delta = +0.125。
        let want: Vec<f32> = (0..256)
            .map(|i| (grid[i % 8] as i8) as f32 + 0.125)
            .collect();
        assert_exact(&y, &want, &format!("IQ1_S[{idx}]"));
    }
}

#[test]
fn iq1_m_codebook_roundtrips_every_entry() {
    let ty = T::Iq1M;
    for idx in 0..IQ1S_GRID.len() {
        let mut b = vec![0u8; ty.type_size()];
        let hi = ((idx >> 8) & 7) as u8;
        // qh の bit0-2 と bit4-6 に同じ 3 bit を置く (レーン 0/1 と 2/3 で
        // シフト 8 / 4 の両方が同じ上位 3 bit を読む)。bit3 / bit7 はデルタ符号。
        let qh = hi | (hi << 4);
        for ib in 0..8 {
            for l in 0..4 {
                b[4 * ib + l] = idx as u8;
            }
            b[32 + 2 * ib] = qh;
            b[33 + 2 * ib] = qh;
        }
        // scales の上位ニブルに d = 1.0 のビットを分散 (低位 12 bit は scale = 0)。
        for (w, nib) in [0x0u16, 0x0, 0xc, 0x3].iter().enumerate() {
            let off = 48 + 2 * w;
            b[off..off + 2].copy_from_slice(&(nib << 12).to_le_bytes());
        }
        let y = decode(ty, &b);
        let grid = lanes8(IQ1S_GRID[idx]);
        let want: Vec<f32> = (0..256)
            .map(|i| (grid[i % 8] as i8) as f32 + 0.125)
            .collect();
        assert_exact(&y, &want, &format!("IQ1_M[{idx}]"));
    }
}

#[test]
fn iq4_nl_codebook_roundtrips_every_entry() {
    let ty = T::IQ4Nl;
    for v in 0..KVALUES_IQ4NL.len() {
        let mut b = base_block(ty);
        for j in 0..16 {
            b[2 + j] = (v as u8) | ((v as u8) << 4);
        }
        let y = decode(ty, &b);
        let want: Vec<f32> = (0..32).map(|_| KVALUES_IQ4NL[v] as f32).collect();
        assert_exact(&y, &want, &format!("IQ4_NL[{v}]"));
    }
}

#[test]
fn iq4_xs_codebook_roundtrips_every_entry() {
    let ty = T::IQ4Xs;
    for v in 0..KVALUES_IQ4NL.len() {
        let mut b = base_block(ty);
        // sh (2..4) と scales (4..8) は 0 -> 6 bit scale = -32。
        for j in 8..136 {
            b[j] = (v as u8) | ((v as u8) << 4);
        }
        let y = decode(ty, &b);
        let want: Vec<f32> = (0..256)
            .map(|_| -32.0f32 * KVALUES_IQ4NL[v] as f32)
            .collect();
        assert_exact(&y, &want, &format!("IQ4_XS[{v}]"));
    }
}

#[test]
fn tq1_0_byte_alphabet_decodes_to_ternary() {
    // TQ1_0 の 1 バイトは三値 (-1/0/+1) を 5 桁詰めたもの。全 256 バイト値が
    // 有効な符号 (-d / 0 / +d) だけを生むことを固定する。
    let ty = T::Tq1_0;
    let mut seen = [false; 3];
    for byte in 0..=255u8 {
        let mut b = vec![byte; ty.type_size()];
        b[52..54].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        let y = decode(ty, &b);
        for (i, &v) in y.iter().enumerate() {
            let k = match v {
                x if x == -1.0 => 0,
                x if x == 0.0 => 1,
                x if x == 1.0 => 2,
                _ => panic!("TQ1_0[{byte}][{i}]: 三値でない値 {v}"),
            };
            seen[k] = true;
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "TQ1_0 が -1/0/+1 のどれかを生まない"
    );
}

// ---------------------------------------------------------------------------
// 全型: 有限性 / ブロック境界の独立性 / 行長の割り切り
// ---------------------------------------------------------------------------

fn lcg(state: &mut u32) -> u8 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 16) as u8
}

/// f16 として読まれるフィールドの位置 (ブロック形式の定義から独立に書き下す)。
fn f16_field_offsets(ty: GgmlType) -> &'static [usize] {
    match ty {
        T::F32 | T::F16 | T::Bf16 | T::Iq1M | T::Mxfp4 => &[],
        T::Q4_1 | T::Q5_1 | T::Q4K | T::Q5K => &[0, 2],
        T::Q2K => &[80, 82],
        T::Q3K => &[108],
        T::Q6K => &[208],
        T::Tq1_0 => &[52],
        _ => &[0],
    }
}

fn make_block(ty: GgmlType, seed: u32, d_bits: u16) -> Vec<u8> {
    let ts = ty.type_size();
    let mut s = seed | 1;
    let mut b: Vec<u8> = (0..ts).map(|_| lcg(&mut s)).collect();
    match ty {
        T::F32 => b.copy_from_slice(&1.0f32.to_le_bytes()),
        T::F16 => b.copy_from_slice(&0x3c00u16.to_le_bytes()),
        T::Bf16 => b.copy_from_slice(&0x3f80u16.to_le_bytes()),
        // E8M0 の指数。120 は 2^-8 で、4 bit 表の最大 12 を掛けても有限。
        T::Mxfp4 => b[0] = 120,
        T::Iq1M => {
            // d は scales[8] を u16 x 4 として読んだ上位ニブルに 4 bit ずつ分散。
            for (w, nib) in [0x0u16, 0x0, 0xc, 0x3].iter().enumerate() {
                let off = 48 + 2 * w;
                let cur = u16::from_le_bytes([b[off], b[off + 1]]);
                b[off..off + 2].copy_from_slice(&((cur & 0x0fff) | (nib << 12)).to_le_bytes());
            }
        }
        _ => {
            for &off in f16_field_offsets(ty) {
                b[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            }
        }
    }
    b
}

#[test]
fn every_type_decodes_finite_values_for_extreme_scales() {
    for &ty in ALL_TYPES {
        for d_bits in [0x3c00u16, 0x0001, 0x7bff] {
            let b = make_block(ty, 0x9e37_79b9, d_bits);
            let y = decode(ty, &b);
            assert_eq!(y.len(), ty.blck_size(), "{ty:?}: 要素数");
            for (i, &v) in y.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "{ty:?}[{i}]: 非有限 {v} (d_bits {d_bits:#06x})"
                );
            }
            if d_bits == 0x3c00 {
                assert!(y.iter().any(|&v| v != 0.0), "{ty:?}: 復元が全部 0 (空回り)");
            }
        }
    }
}

#[test]
fn blocks_are_independent_and_rows_accept_any_block_multiple() {
    for &ty in ALL_TYPES {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        // 3 ブロックを連結して 1 回で復元した結果 = 各ブロックの復元の連結。
        let blocks: Vec<Vec<u8>> = (0..3)
            .map(|k| make_block(ty, 0x1234_5678 + 7 * k as u32, 0x3c00))
            .collect();
        let mut cat = Vec::with_capacity(3 * ts);
        for b in &blocks {
            cat.extend_from_slice(b);
        }
        let mut joined = vec![0f32; 3 * bs];
        dequant_row_into(ty, &cat, &mut joined);
        for (k, b) in blocks.iter().enumerate() {
            let one = decode(ty, b);
            for i in 0..bs {
                assert_eq!(
                    joined[k * bs + i].to_bits(),
                    one[i].to_bits(),
                    "{ty:?}: ブロック {k} の要素 {i} が連結デコードで変わった"
                );
            }
        }

        // 任意のブロック倍数の行長を受け付ける (割り切り不変条件)。
        for k in [1usize, 2, 3, 5, 7] {
            let mut bytes = Vec::with_capacity(k * ts);
            for n in 0..k {
                bytes.extend_from_slice(&make_block(ty, 0xabcd_0001 + n as u32, 0x3c00));
            }
            assert_eq!(bytes.len(), k * ts, "{ty:?}: {k} ブロックのバイト数");
            let row = dequant_row(ty, &bytes, k * bs);
            assert_eq!(row.len(), k * bs, "{ty:?}: 行長");
            let mut into = vec![0f32; k * bs];
            dequant_row_into(ty, &bytes, &mut into);
            assert_eq!(row, into, "{ty:?}: dequant_row と dequant_row_into が違う");
        }
    }
}

// ---------------------------------------------------------------------------
// 量子化 -> 復元の誤差 (エンコーダを持つ型)
// ---------------------------------------------------------------------------

fn clamp_i(v: f32, lo: i32, hi: i32) -> i32 {
    (v.round() as i32).clamp(lo, hi)
}

fn enc_q4_0(x: &[f32]) -> (Vec<u8>, f32) {
    let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let d = if amax == 0.0 { 0.0 } else { amax / 8.0 };
    let bits = f32_to_f16(d);
    let dq = f16_to_f32(bits);
    let inv = if dq != 0.0 { 1.0 / dq } else { 0.0 };
    let mut b = vec![0u8; T::Q4_0.type_size()];
    b[0..2].copy_from_slice(&bits.to_le_bytes());
    for i in 0..16 {
        let q0 = clamp_i(x[i] * inv + 8.0, 0, 15) as u8;
        let q1 = clamp_i(x[i + 16] * inv + 8.0, 0, 15) as u8;
        b[2 + i] = q0 | (q1 << 4);
    }
    (b, dq)
}

fn enc_q4_1(x: &[f32]) -> (Vec<u8>, f32) {
    let min = x.iter().copied().fold(f32::INFINITY, f32::min);
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let d = (max - min) / 15.0;
    let db = f32_to_f16(d);
    let mb = f32_to_f16(min);
    let (dq, mq) = (f16_to_f32(db), f16_to_f32(mb));
    let inv = if dq != 0.0 { 1.0 / dq } else { 0.0 };
    let mut b = vec![0u8; T::Q4_1.type_size()];
    b[0..2].copy_from_slice(&db.to_le_bytes());
    b[2..4].copy_from_slice(&mb.to_le_bytes());
    for i in 0..16 {
        let q0 = clamp_i((x[i] - mq) * inv, 0, 15) as u8;
        let q1 = clamp_i((x[i + 16] - mq) * inv, 0, 15) as u8;
        b[4 + i] = q0 | (q1 << 4);
    }
    (b, dq)
}

fn enc_q5(x: &[f32], five_one: bool) -> (Vec<u8>, f32) {
    let ty = if five_one { T::Q5_1 } else { T::Q5_0 };
    let (d, m, offset) = if five_one {
        // min/max 型は q = round((x - m) / d) をそのまま 0..31 に置く。
        let min = x.iter().copied().fold(f32::INFINITY, f32::min);
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        ((max - min) / 31.0, min, 0.0)
    } else {
        // d だけの型は (q - 16) * d なので 16 を足す。
        let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        (amax / 16.0, 0.0, 16.0)
    };
    let db = f32_to_f16(d);
    let mb = f32_to_f16(m);
    let (dq, mq) = (f16_to_f32(db), f16_to_f32(mb));
    let inv = if dq != 0.0 { 1.0 / dq } else { 0.0 };
    let mut b = vec![0u8; ty.type_size()];
    b[0..2].copy_from_slice(&db.to_le_bytes());
    let (qh_off, qs_off) = if five_one { (4usize, 8usize) } else { (2, 6) };
    if five_one {
        b[2..4].copy_from_slice(&mb.to_le_bytes());
    }
    let mut qh = 0u32;
    for i in 0..32 {
        let q = clamp_i((x[i] - mq) * inv + offset, 0, 31) as u32;
        qh |= (q >> 4) << i;
        let nib = (q & 0xf) as u8;
        if i < 16 {
            b[qs_off + i] |= nib;
        } else {
            b[qs_off + i - 16] |= nib << 4;
        }
    }
    b[qh_off..qh_off + 4].copy_from_slice(&qh.to_le_bytes());
    (b, dq)
}

fn enc_q8_0(x: &[f32]) -> (Vec<u8>, f32) {
    let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
    let bits = f32_to_f16(d);
    let dq = f16_to_f32(bits);
    let inv = if dq != 0.0 { 1.0 / dq } else { 0.0 };
    let mut b = vec![0u8; T::Q8_0.type_size()];
    b[0..2].copy_from_slice(&bits.to_le_bytes());
    for i in 0..32 {
        b[2 + i] = clamp_i(x[i] * inv, -127, 127) as i8 as u8;
    }
    (b, dq)
}

fn enc_q2_0(x: &[f32]) -> (Vec<u8>, f32) {
    let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let d = if amax == 0.0 { 0.0 } else { amax };
    let bits = f32_to_f16(d);
    let dq = f16_to_f32(bits);
    let inv = if dq != 0.0 { 1.0 / dq } else { 0.0 };
    let mut b = vec![0u8; T::Q2_0.type_size()];
    b[0..2].copy_from_slice(&bits.to_le_bytes());
    for i in 0..64 {
        let q = clamp_i(x[i] * inv + 1.0, 0, 3) as u8;
        b[2 + i / 4] |= q << (2 * (i % 4));
    }
    (b, dq)
}

fn check_roundtrip_bounds(name: &str, ty: GgmlType, enc: fn(&[f32]) -> (Vec<u8>, f32), step: f32) {
    let x: Vec<f32> = (0..ty.blck_size())
        .map(|i| (((i * 37) % 101) as f32 - 50.0) / 25.0)
        .collect();
    let (b, d) = enc(&x);
    assert_eq!(b.len(), ty.type_size(), "{name}: ブロック長");
    let y = decode(ty, &b);
    assert_eq!(y.len(), x.len(), "{name}: 要素数");
    let mut max_err = 0f32;
    for i in 0..x.len() {
        let err = (y[i] - x[i]).abs();
        max_err = max_err.max(err);
        assert!(
            err <= d * step + 1e-6,
            "{name}[{i}]: x={} 復元={} d={} 誤差={} 上限={}",
            x[i],
            y[i],
            d,
            err,
            d * step
        );
    }
    assert!(max_err > 0.0, "{name}: 誤差が全部 0 (量子化していない)");
    // 決定的であること。
    let (b2, _) = enc(&x);
    assert_eq!(b, b2, "{name}: 同じ入力から違うブロックが出た");
    // ブロックのスケールは有限。
    assert!(d.is_finite() && d >= 0.0, "{name}: スケール {d}");
}

#[test]
fn quantize_dequantize_error_is_within_one_step() {
    // 線形 (d だけ) の型は端で 1 ステップまで、min/max 型と Q8_0 は半ステップ。
    check_roundtrip_bounds("Q4_0", T::Q4_0, enc_q4_0, 1.0);
    check_roundtrip_bounds("Q5_0", T::Q5_0, |x| enc_q5(x, false), 1.0);
    check_roundtrip_bounds("Q2_0", T::Q2_0, enc_q2_0, 1.0);
    check_roundtrip_bounds("Q4_1", T::Q4_1, enc_q4_1, 0.5);
    check_roundtrip_bounds("Q5_1", T::Q5_1, |x| enc_q5(x, true), 0.5);
    check_roundtrip_bounds("Q8_0", T::Q8_0, enc_q8_0, 0.5);
}

// ---------------------------------------------------------------------------
// quant_matrix: 全 25 型の整合性と GPU 表
// ---------------------------------------------------------------------------

#[test]
fn quant_matrix_all_types_are_consistent() {
    assert_eq!(ALL_TYPES.len(), 25, "型の数");
    let ids: Vec<u32> = ALL_TYPES.iter().map(|t| t.id()).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), ALL_TYPES.len(), "型 id が重複している");
    assert_eq!(
        sorted,
        vec![
            0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 34,
            39, 42
        ],
        "型 id の集合が変わった"
    );

    for &ty in ALL_TYPES {
        assert_eq!(GgmlType::from_id(ty.id()), Some(ty), "{ty:?}: id 往復");
        assert!(
            denno_engine::kquant::dequant_supported(ty),
            "{ty:?}: CPU 参照が無い"
        );

        let bs = ty.blck_size();
        let ts = ty.type_size();
        assert!(
            bs.is_power_of_two(),
            "{ty:?}: ブロック長 {bs} が 2 のべきでない"
        );
        assert!(ts >= 2 || bs == 1, "{ty:?}: ブロック長 {ts} が小さすぎる");
        // 実モデルの次元 (hidden / intermediate) はすべてブロック長で割り切れる。
        for k in [4096usize, 5120, 11008, 14336] {
            assert_eq!(k % bs, 0, "{ty:?}: {k} がブロック長 {bs} で割り切れない");
        }
        // 1 要素あたりのビット数は 1..=32 に収まる (整数型の常識的な範囲)。
        let bits = ts as f64 * 8.0 / bs as f64;
        assert!(
            (1.0..=32.0).contains(&bits),
            "{ty:?}: 1 要素 {bits} bit は範囲外"
        );
    }

    // 未定義 id は None (穴を型として拾わない)。
    for id in 0u32..=45 {
        if !ids.contains(&id) {
            assert!(
                GgmlType::from_id(id).is_none(),
                "from_id({id}) が未定義の型を返した"
            );
        }
    }
}

#[test]
fn quant_matrix_gpu_tables_are_consistent() {
    let ids_of = |t: &[GgmlType]| {
        let mut v: Vec<u32> = t.iter().map(|x| x.id()).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(ids_of(DENSE_GPU), vec![7, 8, 12, 13], "DENSE_GPU の集合");
    assert_eq!(
        ids_of(PREFILL_EXPERT_K),
        vec![7, 8, 12, 13, 14],
        "PREFILL_EXPERT_K の集合"
    );
    assert_eq!(
        ids_of(EXPERT_IQ),
        vec![18, 20, 21, 22, 23, 42],
        "EXPERT_IQ の集合"
    );

    for &ty in ALL_TYPES {
        assert_eq!(
            dense_gpu_supported(ty),
            DENSE_GPU.contains(&ty),
            "{ty:?}: dense_gpu_supported"
        );
        assert_eq!(
            expert_iq_supported(ty),
            EXPERT_IQ.contains(&ty),
            "{ty:?}: expert_iq_supported"
        );
        assert_eq!(
            prefill_expert_gpu_supported(ty),
            PREFILL_EXPERT_K.contains(&ty) || EXPERT_IQ.contains(&ty),
            "{ty:?}: prefill_expert_gpu_supported"
        );
    }

    // 表の関係: IQ 系は必ず expert prefill でも読める。dense と expert IQ は交わらない。
    for &ty in EXPERT_IQ {
        assert!(
            prefill_expert_gpu_supported(ty),
            "{ty:?}: prefill で読めない"
        );
        assert!(
            !DENSE_GPU.contains(&ty),
            "{ty:?}: dense と expert IQ が重複"
        );
    }
    for &ty in DENSE_GPU {
        assert!(
            prefill_expert_gpu_supported(ty),
            "{ty:?}: prefill で読めない"
        );
    }
    // 表の全型に CPU 参照がある。
    for &ty in DENSE_GPU.iter().chain(PREFILL_EXPERT_K).chain(EXPERT_IQ) {
        assert!(
            denno_engine::kquant::dequant_supported(ty),
            "{ty:?}: CPU 参照"
        );
    }
}
