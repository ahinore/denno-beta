//! task 1964: `denno_engine::kquant_tables` の LUT 不変条件テスト (CPU のみ)。
//!
//! 表は `ref/ggml/ggml-common.h` から `gen_kquant_tables.py` が生成しており、
//! 値そのものは llama.cpp ggml とのビット一致が契約。ここでは値の並びを
//! そのまま写すのではなく、次元・格子の値域・単調性・一意性・対称性と、
//! 既知の参照値を固定する。表の型や生成元が変わったときに落ちることが目的。
//!
//! 表はすべて整数のコードブックなので NaN/Inf は構造的に出ない。型が浮動
//! 小数へ変わった場合に備え、f32 へ変換しても有限であることを明示的に検査する。

use denno_engine::kquant;
use denno_engine::kquant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL,
};

/// 8 レーン分の格子エントリをバイト列へ展開する (リトルエンディアン)。
fn lanes8(v: u64) -> [u8; 8] {
    v.to_le_bytes()
}

/// 4 レーン分の格子エントリをバイト列へ展開する (リトルエンディアン)。
fn lanes4(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

/// `table` の全バイトが `allowed` のいずれかであることを確認する。
fn assert_alphabet<const N: usize>(table: &[[u8; N]], allowed: &[u8], name: &str) {
    for (idx, entry) in table.iter().enumerate() {
        for (lane, &byte) in entry.iter().enumerate() {
            assert!(
                allowed.contains(&byte),
                "{name}[{idx}] lane {lane} = {byte:#04x} は格子の値域外"
            );
        }
    }
}

/// 狭義単調増加 (重複なし) を確認する。
fn assert_strictly_increasing<T: Ord + Copy + std::fmt::Debug>(table: &[T], name: &str) {
    for w in table.windows(2) {
        assert!(w[0] < w[1], "{name}: {:?} >= {:?}", w[0], w[1]);
    }
}

/// `get` が境界で panic せず、最後の有効添字は `Some`、長さと同じ添字は `None`。
fn assert_get_bounds<T>(table: &[T], name: &str) {
    assert!(table.first().is_some(), "{name}: 空表");
    assert!(
        table.get(table.len() - 1).is_some(),
        "{name}: 末尾が引けない"
    );
    assert!(table.get(table.len()).is_none(), "{name}: 範囲外が Some");
}

#[test]
fn declared_dimensions_match_ggml_layout() {
    assert_eq!(KMASK_IQ2XS.len(), 8, "KMASK_IQ2XS は 8 レーン分");
    assert_eq!(KSIGNS_IQ2XS.len(), 128, "KSIGNS_IQ2XS は 7 bit の符号表");
    assert_eq!(IQ2XXS_GRID.len(), 256, "IQ2_XXS 格子");
    assert_eq!(IQ2XS_GRID.len(), 512, "IQ2_XS 格子");
    assert_eq!(IQ2S_GRID.len(), 1024, "IQ2_S 格子");
    assert_eq!(IQ3XXS_GRID.len(), 256, "IQ3_XXS 格子");
    assert_eq!(IQ3S_GRID.len(), 512, "IQ3_S 格子");
    assert_eq!(IQ1S_GRID.len(), 2048, "IQ1_S 格子");
    assert_eq!(KVALUES_IQ4NL.len(), 16, "IQ4_NL の 4 bit 表");
    assert_eq!(KVALUES_FP4.len(), 16, "FP4/MXFP4 の 4 bit 表");
}

#[test]
fn iq2_grids_use_the_three_value_codebook() {
    // ggml の IQ2 系格子は 8/25/43 の 3 値 (符号は別表) だけを使う。
    const ALLOWED: [u8; 3] = [8, 25, 43];
    let xxs: Vec<[u8; 8]> = IQ2XXS_GRID.iter().copied().map(lanes8).collect();
    let xs: Vec<[u8; 8]> = IQ2XS_GRID.iter().copied().map(lanes8).collect();
    let s: Vec<[u8; 8]> = IQ2S_GRID.iter().copied().map(lanes8).collect();
    assert_alphabet(&xxs, &ALLOWED, "IQ2XXS_GRID");
    assert_alphabet(&xs, &ALLOWED, "IQ2XS_GRID");
    assert_alphabet(&s, &ALLOWED, "IQ2S_GRID");
}

#[test]
fn iq3_grids_use_their_own_codebooks() {
    // IQ3_XXS は 4 bit の 8 値、IQ3_S は 4 bit の 8 値 (奇数) だけを使う。
    const XXS_ALLOWED: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
    const S_ALLOWED: [u8; 8] = [1, 3, 5, 7, 9, 11, 13, 15];

    let xxs: Vec<[u8; 4]> = IQ3XXS_GRID.iter().copied().map(lanes4).collect();
    assert_alphabet(&xxs, &XXS_ALLOWED, "IQ3XXS_GRID");

    // IQ3_S は要素型が u64 だが、格子は低 32 bit の 4 レーンだけを使う
    // (kquant.rs 側も `IQ3S_GRID[i] as u32` で読む)。
    let mut s: Vec<[u8; 4]> = Vec::with_capacity(IQ3S_GRID.len());
    for (idx, &v) in IQ3S_GRID.iter().enumerate() {
        assert_eq!(v >> 32, 0, "IQ3S_GRID[{idx}] の上位 32 bit は未使用");
        s.push(lanes4(v as u32));
    }
    assert_alphabet(&s, &S_ALLOWED, "IQ3S_GRID");
}

#[test]
fn iq1s_grid_uses_signed_ternary_codebook() {
    // IQ1_S は {-1, 0, +1} の 3 値。u64 のバイトでは 0xff / 0x00 / 0x01。
    const ALLOWED: [u8; 3] = [0x00, 0x01, 0xff];
    let grid: Vec<[u8; 8]> = IQ1S_GRID.iter().copied().map(lanes8).collect();
    assert_alphabet(&grid, &ALLOWED, "IQ1S_GRID");
    assert_eq!(0xff, (-1i8) as u8, "-1 の 2 の補数表現");
}

#[test]
fn sorted_grids_are_strictly_increasing_and_unique() {
    // IQ2/IQ3 系はコードブック順 (昇順) に並んでいる。順序が崩れると
    // インデックス参照が壊れるため、狭義単調増加 (= 重複なし) を固定する。
    assert_strictly_increasing(&IQ2XXS_GRID, "IQ2XXS_GRID");
    assert_strictly_increasing(&IQ2XS_GRID, "IQ2XS_GRID");
    assert_strictly_increasing(&IQ2S_GRID, "IQ2S_GRID");
    assert_strictly_increasing(&IQ3XXS_GRID, "IQ3XXS_GRID");
    assert_strictly_increasing(&IQ3S_GRID, "IQ3S_GRID");
}

#[test]
fn iq1s_grid_entries_are_all_distinct() {
    // IQ1_S は符号反転の都合で昇順ではないが、全 2048 エントリは重複しない。
    let mut sorted = IQ1S_GRID.to_vec();
    sorted.sort_unstable();
    let before = sorted.len();
    sorted.dedup();
    assert_eq!(sorted.len(), before, "IQ1S_GRID に重複エントリがある");
}

#[test]
fn known_reference_grid_values_are_exact() {
    // 先頭・中央・末尾の既知値 (ggml-common.h の生成結果)。
    assert_eq!(IQ2XXS_GRID[0], 0x0808_0808_0808_0808);
    assert_eq!(IQ2XXS_GRID[1], 0x0808_0808_0808_082b);
    assert_eq!(IQ2XXS_GRID[128], 0x082b_2b08_0808_2b08);
    assert_eq!(IQ2XXS_GRID[255], 0x2b2b_2b19_0808_1908);

    assert_eq!(IQ2XS_GRID[0], 0x0808_0808_0808_0808);
    assert_eq!(IQ2XS_GRID[256], 0x1908_0808_0808_192b);
    assert_eq!(IQ2XS_GRID[511], 0x2b2b_2b2b_2b2b_2b2b);

    assert_eq!(IQ2S_GRID[0], 0x0808_0808_0808_0808);
    assert_eq!(IQ2S_GRID[512], 0x1908_0819_082b_1919);
    assert_eq!(IQ2S_GRID[1023], 0x2b2b_2b2b_2b2b_2b2b);

    assert_eq!(IQ3XXS_GRID[0], 0x0404_0404);
    assert_eq!(IQ3XXS_GRID[128], 0x141c_3e04);
    assert_eq!(IQ3XXS_GRID[255], 0x3e34_1c04);

    assert_eq!(IQ3S_GRID[0], 0x0101_0101);
    assert_eq!(IQ3S_GRID[256], 0x0509_0507);
    assert_eq!(IQ3S_GRID[511], 0x0f0f_0101);

    assert_eq!(IQ1S_GRID[0], 0xffff_ffff_ffff_ffff);
    assert_eq!(IQ1S_GRID[1024], 0x0000_0000_00ff_0100);
    assert_eq!(IQ1S_GRID[2047], 0x0101_0101_0101_0101);
}

#[test]
fn kmask_is_a_bit_decomposition_of_the_lane_index() {
    // KMASK_IQ2XS[j] はレーン j の符号ビット。1 << j で重複なし、全 OR で 0xff。
    let mut all = 0u8;
    for (j, &mask) in KMASK_IQ2XS.iter().enumerate() {
        assert_eq!(mask, 1u8 << j, "KMASK_IQ2XS[{j}]");
        assert_eq!(all & mask, 0, "KMASK_IQ2XS[{j}] がビット重複");
        all |= mask;
    }
    assert_eq!(all, 0xff, "8 レーン分のビットが揃っていない");

    // 任意の符号バイト b は、立っているビットの mask の OR で復元できる。
    for b in 0u16..=255 {
        let b = b as u8;
        let rebuilt = KMASK_IQ2XS
            .iter()
            .enumerate()
            .filter(|(_, &mask)| b & mask != 0)
            .fold(0u8, |acc, (_, &mask)| acc | mask);
        assert_eq!(rebuilt, b, "符号バイト {b:#04x} の復元");
    }
}

#[test]
fn ksigns_table_encodes_index_and_parity() {
    // KSIGNS_IQ2XS[i] の下位 7 bit は i 自身。上位 bit は i の 1 の個数の
    // 偶奇 (奇数個なら 0x80) を表す。これが符号反転の対称性の実体。
    for (i, &signs) in KSIGNS_IQ2XS.iter().enumerate() {
        assert_eq!((signs & 0x7f) as usize, i, "KSIGNS_IQ2XS[{i}] の下位 7 bit");
        let odd_parity = i.count_ones() % 2 == 1;
        assert_eq!(
            signs & 0x80 != 0,
            odd_parity,
            "KSIGNS_IQ2XS[{i}] の符号 bit"
        );
    }
    // 既知の参照値。
    assert_eq!(KSIGNS_IQ2XS[0], 0);
    assert_eq!(KSIGNS_IQ2XS[1], 129);
    assert_eq!(KSIGNS_IQ2XS[2], 130);
    assert_eq!(KSIGNS_IQ2XS[3], 3);
    assert_eq!(KSIGNS_IQ2XS[127], 255);
}

#[test]
fn iq4nl_codebook_is_exact_and_monotonic() {
    const EXPECTED: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    assert_eq!(KVALUES_IQ4NL, EXPECTED);
    assert_strictly_increasing(&KVALUES_IQ4NL, "KVALUES_IQ4NL");
    assert!(KVALUES_IQ4NL.iter().all(|v| v.is_negative() || *v > 0));
}

#[test]
fn fp4_codebook_is_exact_and_sign_symmetric() {
    const EXPECTED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    assert_eq!(KVALUES_FP4, EXPECTED);

    // FP4/MXFP4 は絶対値が対称な 4 bit 表: 後半 8 個は前半 8 個の符号反転。
    for i in 0..8 {
        assert_eq!(
            KVALUES_FP4[i + 8],
            -KVALUES_FP4[i],
            "KVALUES_FP4[{i}] の符号対称"
        );
    }
    // 絶対値は 0 を除いて狭義単調増加 (0,1,2,3,4,6,8,12)。
    let magnitudes: Vec<i8> = KVALUES_FP4[..8].iter().map(|v| v.abs()).collect();
    assert_eq!(magnitudes, [0, 1, 2, 3, 4, 6, 8, 12]);
    assert_strictly_increasing(&magnitudes[1..], "KVALUES_FP4 の絶対値");
}

#[test]
fn every_codebook_value_is_finite() {
    // 整数表なので構造的に有限。浮動小数の番兵 (NaN/Inf) が混入したら落とす。
    for &v in IQ2XXS_GRID.iter() {
        for b in lanes8(v) {
            assert!(f32::from(b).is_finite());
        }
    }
    for &v in IQ2XS_GRID.iter() {
        for b in lanes8(v) {
            assert!(f32::from(b).is_finite());
        }
    }
    for &v in IQ2S_GRID.iter() {
        for b in lanes8(v) {
            assert!(f32::from(b).is_finite());
        }
    }
    for &v in IQ3XXS_GRID.iter() {
        for b in lanes4(v) {
            assert!(f32::from(b).is_finite());
        }
    }
    for &v in IQ3S_GRID.iter() {
        for b in lanes4(v as u32) {
            assert!(f32::from(b).is_finite());
        }
    }
    for &v in IQ1S_GRID.iter() {
        for b in lanes8(v) {
            assert!(f32::from(b as i8).is_finite());
        }
    }
    for &v in KVALUES_IQ4NL.iter().chain(KVALUES_FP4.iter()) {
        assert!(f32::from(v).is_finite(), "codebook 値 {v} が非有限");
    }
}

#[test]
fn public_accessors_expose_the_same_tables() {
    // kquant の公開アクセサは kquant_tables の実体をそのまま返す。
    assert!(std::ptr::eq(kquant::iq2s_grid(), &IQ2S_GRID));
    assert!(std::ptr::eq(kquant::iq3xxs_grid(), &IQ3XXS_GRID));
    assert!(std::ptr::eq(kquant::ksigns_iq2xs(), &KSIGNS_IQ2XS));
    assert!(std::ptr::eq(kquant::kvalues_iq4nl(), &KVALUES_IQ4NL));
}

#[test]
fn lookups_handle_boundary_indices_without_panic() {
    // 先頭・末尾は引けて、長さと同じ添字は None。範囲外アクセスで panic しない。
    assert_get_bounds(&IQ2XXS_GRID, "IQ2XXS_GRID");
    assert_get_bounds(&IQ2XS_GRID, "IQ2XS_GRID");
    assert_get_bounds(&IQ2S_GRID, "IQ2S_GRID");
    assert_get_bounds(&IQ3XXS_GRID, "IQ3XXS_GRID");
    assert_get_bounds(&IQ3S_GRID, "IQ3S_GRID");
    assert_get_bounds(&IQ1S_GRID, "IQ1S_GRID");
    assert_get_bounds(&KSIGNS_IQ2XS, "KSIGNS_IQ2XS");
    assert_get_bounds(&KVALUES_IQ4NL, "KVALUES_IQ4NL");
    assert_get_bounds(&KVALUES_FP4, "KVALUES_FP4");

    // アクセサ経由の末尾読み出しも境界で panic しない。
    let iq2s = kquant::iq2s_grid();
    assert_eq!(iq2s[0], IQ2S_GRID[0]);
    assert_eq!(iq2s[iq2s.len() - 1], IQ2S_GRID[IQ2S_GRID.len() - 1]);
    assert!(iq2s.get(iq2s.len()).is_none());

    let iq3xxs = kquant::iq3xxs_grid();
    assert_eq!(iq3xxs[0], IQ3XXS_GRID[0]);
    assert_eq!(iq3xxs[iq3xxs.len() - 1], IQ3XXS_GRID[IQ3XXS_GRID.len() - 1]);
    assert!(iq3xxs.get(iq3xxs.len()).is_none());

    let ksigns = kquant::ksigns_iq2xs();
    assert_eq!(ksigns[0], KSIGNS_IQ2XS[0]);
    assert_eq!(
        ksigns[ksigns.len() - 1],
        KSIGNS_IQ2XS[KSIGNS_IQ2XS.len() - 1]
    );
    assert!(ksigns.get(ksigns.len()).is_none());

    let iq4nl = kquant::kvalues_iq4nl();
    assert_eq!(iq4nl[0], KVALUES_IQ4NL[0]);
    assert_eq!(
        iq4nl[iq4nl.len() - 1],
        KVALUES_IQ4NL[KVALUES_IQ4NL.len() - 1]
    );
    assert!(iq4nl.get(iq4nl.len()).is_none());
}
