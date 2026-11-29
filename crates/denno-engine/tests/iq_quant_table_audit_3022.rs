//! task 3022: IQ2/IQ3/IQ4 系 (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S /
//! IQ4_NL / IQ4_XS) の dequant と dot の Lookup-Table 監査 (CPU のみ)。
//!
//! 見るのは 5 つ。
//!
//! 1. **添字の範囲**: ブロックの各バイトが取り得る全値 (u8 は 0..=255、
//!    IQ2_XS の 16bit 添字は 0..=65535) について、格子・符号・スケールの添字式が
//!    表の長さ未満に収まることを、表の実長と突き合わせて確かめる。さらに
//!    「1 バイトだけを全 256 値に振る」全数スイープで dequant が panic しない
//!    こと (= 範囲外参照が無いこと) を実際のデコード経路で確かめる。
//!
//! 2. **エンディアン**: ブロック内のスケール (f16) と 16bit 添字はリトル
//!    エンディアンとして読まれる。バイト列を LE と BE の両方で解釈したときに
//!    デコード結果が LE 側に一致することを固定する。表そのものは整数の静的
//!    配列で、dequant は `to_le_bytes()` で開くのでホストのエンディアンに
//!    依存しない。一方、融合カーネル (`iq3s_subblock_w` 等) は表のエントリを
//!    **ネイティブの整数ロード**で読むので、リトルエンディアンのホストだけが
//!    正しい。この前提を明示的に検査する。
//!
//! 3. **ゼロ / 最大スケール**: d = +0 / -0 で全要素がゼロ、f16 最大 (65504) と
//!    最大のスケール nibble・最大の格子値でも f32 で有限、非正規スケールでも
//!    有限、NaN スケールは全要素 NaN、±inf スケールは全要素 ±inf に収まる。
//!
//! 4. **f64 独立参照との一致**: ブロック形式の定義から要素番号でバイト位置を
//!    引き直して書いた独立な f64 参照 ([`dequant_ref64`]) と `kquant::dequant_row`
//!    を、境界ブロックと乱数ブロックで突き合わせる (絶対 1e-4 + 相対 1e-5)。
//!    さらに d = 1.0 のブロックでは値がすべて f32 で厳密に表せるので、
//!    `to_bits()` の完全一致を要求する。
//!
//! 5. **dot の一致**: `moe_expert::expert_gemv_any` (融合カーネルへ振り分ける
//!    入口) / `expert_gemv_scalar` (dequant + 逐次加算) / f64 真値を比べる。
//!    one-hot の x で融合経路の dequant が `kquant::dequant_row` と `to_bits()`
//!    一致することも全 256 要素で確かめる。どのカーネルが走ったかは
//!    `exp_kprof::ty_kernel` で数え、型ごとに期待する経路の発火を要求する
//!    (緑 = 分岐が発火した、ではない)。GPU カーネルのミラー
//!    (`exp_iq::dequant_mirror` / `dot_mirror`) も同じ参照に突き合わせる。
//!
//! 参照の立場: 表の値は `kquant_tables` の静的配列をそのまま使う (表そのものの
//! 生成は task 2472 の範囲)。索引は本体のループ順を写さず「要素番号 -> バイト
//! 位置」の向きで引き直す。f16 の変換だけテスト内に独立実装を持つ。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・env ゲート・演算順は
//! 変えていない。

use denno_engine::kquant::{dequant_block_into, dequant_row, GgmlType as T};
use denno_engine::kquant_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use denno_engine::model::exp_iq::{dequant_mirror, dot_mirror, mirror_block_size};
use denno_engine::model::exp_kprof;
use denno_engine::model::moe_expert::{
    expert_gemv_any, expert_gemv_scalar, iq3s_fast_enabled, iq4xs_fast_enabled,
    q4k_fused_supported,
};

/// 監査対象の 7 型 (task 3022 の Scope)。
const TARGETS: [T; 7] = [
    T::IQ2Xxs,
    T::IQ2Xs,
    T::IQ2S,
    T::IQ3Xxs,
    T::IQ3S,
    T::IQ4Nl,
    T::IQ4Xs,
];

// ---------------------------------------------------------------------------
// f16 (テスト内の独立実装。half クレートは統合テストの依存に無い)
// ---------------------------------------------------------------------------

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let man = (bits & 0x3ff) as u32;
    let out: u32 = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // 非正規: man * 2^-24 (man <= 1023 なので f32 で丸め無し)
            let v = (man as f32) * (2.0f32).powi(-24);
            (if sign == 1 { -v } else { v }).to_bits()
        }
    } else if exp == 0x1f {
        if man == 0 {
            (sign << 31) | 0x7f80_0000
        } else {
            0x7fc0_0000 | (sign << 31)
        }
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(out)
}

fn f16_at(x: &[u8], off: usize) -> f64 {
    f16_to_f32(u16::from_le_bytes([x[off], x[off + 1]])) as f64
}

#[inline]
fn u16_at(x: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([x[off], x[off + 1]])
}

#[inline]
fn u32_at(x: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([x[off], x[off + 1], x[off + 2], x[off + 3]])
}

/// 符号表 1 バイトの bit `j` が立っていれば -1。
#[inline]
fn sgn(byte: u8, j: usize) -> f64 {
    if byte & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// 独立な f64 参照
// ---------------------------------------------------------------------------

/// 1 ブロックを要素番号から引き直して f64 で復元する。
///
/// 索引は「要素 i がブロックのどのバイトから来るか」で書く。本体 (kquant) は
/// ggml と同じく 32 要素サブブロック単位のループなので、ここで別の向きから
/// 書き直すことで索引の取り違えを写さない。演算の結合順は本体に合わせる
/// (`d * sc * q` は `(d*sc)*q`)。0 * inf の符号や NaN の出方が変わるため。
fn dequant_ref64(ty: T, x: &[u8]) -> Vec<f64> {
    let n = ty.blck_size();
    let mut y = vec![0f64; n];
    let d = f16_at(x, 0);
    match ty {
        // d + qs(u16[32])。8 要素 = 4bit 格子 1 本 + 7bit 符号。
        T::IQ2Xxs => {
            for (i, out) in y.iter_mut().enumerate() {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let aux0 = u32_at(x, 2 + ib * 8);
                let aux1 = u32_at(x, 2 + ib * 8 + 4);
                let db = d * (0.5 + ((aux1 >> 28) & 0xf) as f64) * 0.25;
                let gi = ((aux0 >> (8 * l)) & 0xff) as usize;
                let g = IQ2XXS_GRID[gi].to_le_bytes()[j] as f64;
                let sg = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                *out = db * g * sgn(sg, j);
            }
        }
        // d + qs(u16[32]) + scales[8]。9bit 添字 = 格子 9bit + 符号 7bit。
        T::IQ2Xs => {
            for (i, out) in y.iter_mut().enumerate() {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let idx = u16_at(x, 2 + ib * 8 + 2 * l) as usize;
                let sc = x[66 + ib];
                let nib = if l < 2 { sc & 0x0f } else { sc >> 4 };
                let db = d * (0.5 + nib as f64) * 0.25;
                let g = IQ2XS_GRID[idx & 511].to_le_bytes()[j] as f64;
                let sg = KSIGNS_IQ2XS[idx >> 9];
                *out = db * g * sgn(sg, j);
            }
        }
        // d + qs[64] (前半 32 = データ / 後半 32 = 符号) + qh[8] + scales[8]。
        T::IQ2S => {
            for (i, out) in y.iter_mut().enumerate() {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let idx = (x[2 + ib * 4 + l] as usize)
                    | ((((x[66 + ib] as usize) << (8 - 2 * l)) & 0x300) as usize);
                let sg = x[34 + ib * 4 + l];
                let sc = x[74 + ib];
                let nib = if l < 2 { sc & 0x0f } else { sc >> 4 };
                let db = d * (0.5 + nib as f64) * 0.25;
                let g = IQ2S_GRID[idx].to_le_bytes()[j] as f64;
                *out = db * g * sgn(sg, j);
            }
        }
        // d + qs[64] + scales_and_signs[32]。8 要素 = 4bit 格子 2 本 + 8bit 符号。
        T::IQ3Xxs => {
            for (i, out) in y.iter_mut().enumerate() {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let aux = u32_at(x, 66 + ib * 4);
                let db = d * (0.5 + ((aux >> 28) & 0xf) as f64) * 0.5;
                let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let gi = x[2 + ib * 8 + 2 * l + j / 4] as usize;
                let g = IQ3XXS_GRID[gi].to_le_bytes()[j % 4] as f64;
                *out = db * g * sgn(sg, j);
            }
        }
        // d + qs[64] + qh[8] + signs[32] + scales[4]。9bit 格子 (下位 8bit が qs)。
        T::IQ3S => {
            for (i, out) in y.iter_mut().enumerate() {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let second = j >= 4;
                let qb = x[2 + ib * 8 + 2 * l + second as usize] as usize;
                let sh = if second { 7 - 2 * l } else { 8 - 2 * l };
                let idx = qb | (((x[66 + ib] as usize) << sh) & 256);
                let sc = x[106 + ib / 2];
                let nib = if ib % 2 == 0 { sc & 0x0f } else { sc >> 4 };
                let db = d * (1.0 + 2.0 * nib as f64);
                let g = IQ3S_GRID[idx].to_le_bytes()[j % 4] as f64;
                let sg = x[74 + ib * 4 + l];
                *out = db * g * sgn(sg, j);
            }
        }
        // d + qs[16]。1 バイトに 2 つの 4bit 添字 (下位が前半 16 要素)。
        T::IQ4Nl => {
            for (i, out) in y.iter_mut().enumerate() {
                let byte = x[2 + (i % 16)];
                let nib = if i < 16 { byte & 0x0f } else { byte >> 4 };
                *out = d * KVALUES_IQ4NL[nib as usize] as f64;
            }
        }
        // d + scales_h(u16) + scales_l[4] + qs[128]。6bit スケール - 32。
        T::IQ4Xs => {
            let sh = u16_at(x, 2);
            for (i, out) in y.iter_mut().enumerate() {
                let ib = i / 32;
                let half = (i % 32) / 16;
                let j = i % 16;
                let low = ((x[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as usize;
                let ls = low | ((((sh >> (2 * ib)) & 3) as usize) << 4);
                let dl = d * (ls as i32 - 32) as f64;
                let nib = (x[8 + ib * 16 + j] >> (4 * half)) & 0x0f;
                *out = dl * KVALUES_IQ4NL[nib as usize] as f64;
            }
        }
        _ => panic!("{}: この監査の対象外", ty.name()),
    }
    y
}

/// f64 参照との比較 (NaN / inf は種類と符号を要求)。
fn close(g: f32, w: f64, ctx: &str) {
    if w.is_nan() {
        assert!(g.is_nan(), "{ctx}: 本体 {g:e} が NaN でない (参照 NaN)");
        return;
    }
    if w.is_infinite() {
        assert!(
            g.is_infinite() && g.is_sign_positive() == w.is_sign_positive(),
            "{ctx}: 本体 {g:e} が参照 {w:e} と同じ無限でない"
        );
        return;
    }
    assert!(
        g.is_finite(),
        "{ctx}: 本体 {g:e} が非有限 (参照 {w:e})"
    );
    let abs = (g as f64 - w).abs();
    let rel = if w != 0.0 { abs / w.abs() } else { 0.0 };
    assert!(
        abs <= 1e-4 || rel <= 1e-5,
        "{ctx}: 本体 {g:e} / 参照 {w:e} (絶対 {abs:e} 相対 {rel:e})"
    );
}

/// ±0.0 を同一視したビット一致。
fn bits_eq(a: f32, b: f32) -> bool {
    if a == 0.0 && b == 0.0 {
        true
    } else {
        a.to_bits() == b.to_bits()
    }
}

// ---------------------------------------------------------------------------
// 決定的な擬似乱数
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn u32(&mut self) -> u32 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }
    fn u8(&mut self) -> u8 {
        self.u32() as u8
    }
    fn unit(&mut self) -> f32 {
        (self.u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for v in buf.iter_mut() {
            *v = self.u8();
        }
    }
}

/// 全ブロックの d を 1.0 に固定した乱数ブロック列 (行数 `n_out`)。
fn random_expert(ty: T, n_in: usize, n_out: usize, rng: &mut Rng) -> Vec<u8> {
    let bs = ty.blck_size();
    let ts = ty.type_size();
    assert_eq!(n_in % bs, 0, "{}: n_in がブロック長の倍数でない", ty.name());
    let rb = (n_in / bs) * ts;
    let mut b = vec![0u8; rb * n_out];
    rng.fill(&mut b);
    for r in 0..n_out {
        for blk in 0..n_in / bs {
            let o = r * rb + blk * ts;
            b[o..o + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
    b
}

// ---------------------------------------------------------------------------
// 1. 添字の範囲
// ---------------------------------------------------------------------------

/// 添字式が取り得る最大値が表の長さ未満であること。
///
/// u8 / u16 の欄は全数、ビット欄は境界値 (0 / 全 1 / 最上位バイトの各値) で
/// 評価する。表の実長と比べるので、表を縮める編集もここで落ちる。
#[test]
fn iq_index_expressions_stay_within_table_bounds() {
    // IQ2_XXS: 8bit 格子添字と 7bit 符号添字。
    for b in 0..=255u32 {
        assert!(
            (b as usize) < IQ2XXS_GRID.len(),
            "IQ2_XXS: 格子添字 {b} が {} 以上",
            IQ2XXS_GRID.len()
        );
    }
    for l in 0..4usize {
        for aux1 in [0u32, u32::MAX, 0x0fff_ffff, 0x1000_0000, 0x7000_0000] {
            let si = ((aux1 >> (7 * l)) & 127) as usize;
            assert!(si < KSIGNS_IQ2XS.len(), "IQ2_XXS: 符号添字 {si}");
            let sc = (aux1 >> 28) as usize;
            assert!(sc < 16, "IQ2_XXS: 4bit スケール {sc}");
        }
    }

    // IQ2_XS: 16bit 添字の全数。格子は下位 9bit、符号は上位 7bit。
    for idx in 0..=u16::MAX {
        assert!(((idx as usize) & 511) < IQ2XS_GRID.len(), "IQ2_XS: 格子 {idx}");
        assert!(((idx as usize) >> 9) < KSIGNS_IQ2XS.len(), "IQ2_XS: 符号 {idx}");
    }

    // IQ2_S: 8bit データ + qh の 2bit。全数で最大 1023。
    let mut max_iq2s = 0usize;
    for q in 0..=255usize {
        for hi in 0..=255usize {
            for l in 0..4usize {
                let idx = q | ((hi << (8 - 2 * l)) & 0x300);
                max_iq2s = max_iq2s.max(idx);
            }
        }
    }
    assert_eq!(max_iq2s, IQ2S_GRID.len() - 1, "IQ2_S: 添字の最大値");
    assert!(max_iq2s < IQ2S_GRID.len());

    // IQ3_XXS: 8bit 格子 2 本 + 7bit 符号。
    for b in 0..=255usize {
        assert!(b < IQ3XXS_GRID.len(), "IQ3_XXS: 格子 {b}");
    }
    for l in 0..4usize {
        let si = ((u32::MAX >> (7 * l)) & 127) as usize;
        assert!(si < KSIGNS_IQ2XS.len(), "IQ3_XXS: 符号 {si}");
    }

    // IQ3_S: 8bit データ + qh の 1bit。全数で最大 511。
    let mut max_iq3s = 0usize;
    for q in 0..=255usize {
        for hi in 0..=255usize {
            for l in 0..4usize {
                for second in 0..2usize {
                    let sh = if second == 1 { 7 - 2 * l } else { 8 - 2 * l };
                    max_iq3s = max_iq3s.max(q | ((hi << sh) & 256));
                }
            }
        }
    }
    assert_eq!(max_iq3s, IQ3S_GRID.len() - 1, "IQ3_S: 添字の最大値");
    assert!(max_iq3s < IQ3S_GRID.len());

    // IQ4_NL / IQ4_XS: 4bit / 6bit スケール。
    for b in 0..=255u8 {
        assert!(((b & 0xf) as usize) < KVALUES_IQ4NL.len(), "IQ4_NL: {b}");
        assert!(((b >> 4) as usize) < KVALUES_IQ4NL.len(), "IQ4_NL: {b}");
        let low = (b & 0xf) as usize;
        let ls = low | (3usize << 4);
        assert!(ls < 64, "IQ4_XS: 6bit スケール {ls}");
    }
}

/// 1 バイトだけを全 256 値に振る全数スイープ。範囲外参照があれば dequant が
/// panic する (Rust の境界検査)。d を壊さない欄では出力が有限であることも要求。
#[test]
fn iq_dequant_never_indexes_out_of_bounds_for_any_byte() {
    let mut rng = Rng::new(0x3022_0001);
    let mut checked = 0usize;
    for ty in TARGETS {
        let ts = ty.type_size();
        let bs = ty.blck_size();
        let mut base = vec![0u8; ts];
        rng.fill(&mut base);
        base[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut out = vec![0f32; bs];
        for off in 0..ts {
            let orig = base[off];
            for v in 0..=255u8 {
                base[off] = v;
                dequant_block_into(ty, &base, &mut out);
                if off >= 2 {
                    for (i, &g) in out.iter().enumerate() {
                        assert!(
                            g.is_finite(),
                            "{}: byte[{off}]={v} の要素 {i} が非有限 {g:e}",
                            ty.name()
                        );
                    }
                }
                checked += 1;
            }
            base[off] = orig;
        }
    }
    assert_eq!(checked, (66 + 74 + 82 + 98 + 110 + 18 + 136) * 256);
}

// ---------------------------------------------------------------------------
// 2. エンディアン
// ---------------------------------------------------------------------------

/// ブロック内の f16 スケールと 16bit 添字はリトルエンディアン。
#[test]
fn iq_block_fields_are_little_endian() {
    // d はバイト 0..2。IQ2_XXS で [0x00, 0x3c] = 1.0。BE なら 0x003c = 5.42e-5。
    {
        let ty = T::IQ2Xxs;
        let mut b = vec![0u8; ty.type_size()];
        b[0] = 0x00;
        b[1] = 0x3c;
        let y = dequant_row(ty, &b, 256);
        // qs は全 0 -> aux0 = 0 / aux1 = 0 -> db = 0.5 * 0.25 = 0.125。
        assert_eq!(y[0], 0.125 * IQ2XXS_GRID[0].to_le_bytes()[0] as f32);
        assert_ne!(y[0], 5.42e-5 * 8.0);
    }
    // IQ2_XS の 16bit 添字はバイト 2..4。LE 0x0101 = 257、BE なら 1。
    {
        let ty = T::IQ2Xs;
        let mut b = vec![0u8; ty.type_size()];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2] = 0x01;
        b[3] = 0x01;
        let y = dequant_row(ty, &b, 256);
        let g_le = IQ2XS_GRID[257].to_le_bytes()[0] as f32 * 0.125;
        let g_be = IQ2XS_GRID[1].to_le_bytes()[0] as f32 * 0.125;
        assert_ne!(g_le, g_be, "LE と BE の区別が付く添字を選ぶ");
        assert_eq!(y[0], g_le, "IQ2_XS の 16bit 添字が LE でない");
    }
    // IQ2_S の qh はバイト列のまま (2bit フィールド) なのでエンディアン無し。
    // IQ3_S の qh も同様。IQ4_XS の scales_h は u16 LE。
    {
        let ty = T::IQ4Xs;
        let mut b = vec![0u8; ty.type_size()];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        // scales_h = 0x0001 (LE バイト [1,0]) -> ブロック 0 の上位 2bit = 1。
        b[2] = 0x01;
        b[3] = 0x00;
        // 全 qs を 0 にすると KVALUES_IQ4NL[0] = -127。
        let y = dequant_row(ty, &b, 256);
        // LE: scales_h = 0x0001 -> ブロック 0 の上位 2bit = 1 -> ls = 16 -> -16。
        let ls_le = (1usize << 4) as i32 - 32;
        assert_eq!(y[0], ls_le as f32 * -127.0);
        // BE 読みなら 0x0100 でブロック 0 は 0 -> ls = 0 -> -32。
        assert_ne!(y[0], (-32.0f32) * (-127.0));
    }
}

/// 融合カーネルは表のエントリをネイティブの整数ロードで読む。
/// その前提 (リトルエンディアンのホスト) を明示的に検査する。
#[test]
fn iq_fast_kernel_table_reads_assume_little_endian() {
    assert!(
        cfg!(target_endian = "little"),
        "融合カーネルは表をネイティブ整数で読む (リトルエンディアン専用)"
    );
    // IQ3_S: `IQ3S_GRID[i] as u32` の 4 バイトが LE の先頭 4 バイトと一致する。
    for (i, &v) in IQ3S_GRID.iter().enumerate() {
        let le = v.to_le_bytes();
        assert_eq!(&le[4..], &[0, 0, 0, 0], "IQ3S_GRID[{i}] の上位 32bit");
        assert_eq!(
            v as u32,
            u32::from_le_bytes([le[0], le[1], le[2], le[3]]),
            "IQ3S_GRID[{i}]: ネイティブ u32 読みが LE と違う"
        );
        assert_eq!(
            u32::from_ne_bytes([le[0], le[1], le[2], le[3]]),
            v as u32,
            "IQ3S_GRID[{i}]: NE 読みが LE と違う (BE ホスト)"
        );
    }
    // IQ3_XXS: u32 の 4 バイトがそのまま 4bit 格子 4 個。
    for (i, &v) in IQ3XXS_GRID.iter().enumerate() {
        let le = v.to_le_bytes();
        assert_eq!(
            u32::from_ne_bytes(le),
            v,
            "IQ3XXS_GRID[{i}]: NE 読みが値と違う (BE ホスト)"
        );
        for (k, &byte) in le.iter().enumerate() {
            assert!(
                [4u8, 12, 20, 28, 36, 44, 52, 62].contains(&byte),
                "IQ3XXS_GRID[{i}] の byte {k} = {byte}"
            );
        }
    }
    // IQ2_S / IQ2_XS / IQ2_XXS の 8 バイト格子は 8 / 25 / 43 の 3 値。
    for (name, table) in [
        ("IQ2XXS_GRID", &IQ2XXS_GRID[..]),
        ("IQ2XS_GRID", &IQ2XS_GRID[..]),
        ("IQ2S_GRID", &IQ2S_GRID[..]),
    ] {
        for (i, v) in table.iter().enumerate() {
            for (k, &byte) in v.to_le_bytes().iter().enumerate() {
                assert!(
                    [8u8, 25, 43].contains(&byte),
                    "{name}[{i}] の byte {k} = {byte}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. ゼロ / 最大スケール
// ---------------------------------------------------------------------------

fn set_d(b: &mut [u8], bits: u16) {
    b[0..2].copy_from_slice(&bits.to_le_bytes());
}

/// スケール欄以外を `byte` で埋める (スケール nibble も最大/最小になる)。
fn fill_after_d(b: &mut [u8], byte: u8) {
    for v in b.iter_mut().skip(2) {
        *v = byte;
    }
}

#[test]
fn iq_zero_and_extreme_scales_are_well_behaved() {
    for ty in TARGETS {
        let n = ty.blck_size();

        // d = +0 / -0: 全要素がゼロ (符号は問わない)。
        for d_bits in [0x0000u16, 0x8000] {
            for data in [0x00u8, 0xff] {
                let mut b = vec![0u8; ty.type_size()];
                fill_after_d(&mut b, data);
                set_d(&mut b, d_bits);
                let y = dequant_row(ty, &b, n);
                for (i, &g) in y.iter().enumerate() {
                    assert_eq!(g, 0.0, "{}: d={d_bits:#06x} data={data:#04x} [{i}]", ty.name());
                }
            }
        }

        // f16 最大 (65504) + 最大スケール + 最大データ: 有限 (f32 で溢れない)。
        for data in [0x00u8, 0xff] {
            let mut b = vec![0u8; ty.type_size()];
            fill_after_d(&mut b, data);
            set_d(&mut b, 0x7bff);
            let y = dequant_row(ty, &b, n);
            let want = dequant_ref64(ty, &b);
            for (i, &g) in y.iter().enumerate() {
                assert!(
                    g.is_finite(),
                    "{}: f16 最大 + data={data:#04x} [{i}] が {g:e}",
                    ty.name()
                );
                assert!(g.abs() < 1e9, "{}: [{i}] が大きすぎる {g:e}", ty.name());
                close(g, want[i], &format!("{}: max scale [{i}]", ty.name()));
            }
        }

        // 非正規スケール: 有限で極小。
        {
            let mut b = vec![0u8; ty.type_size()];
            fill_after_d(&mut b, 0xff);
            set_d(&mut b, 0x0001);
            let y = dequant_row(ty, &b, n);
            let want = dequant_ref64(ty, &b);
            for (i, &g) in y.iter().enumerate() {
                assert!(g.is_finite(), "{}: 非正規スケール [{i}] = {g:e}", ty.name());
                assert!(g.abs() < 1e-3, "{}: 非正規スケール [{i}] = {g:e}", ty.name());
                close(g, want[i], &format!("{}: denormal [{i}]", ty.name()));
            }
        }

        // NaN スケール: 全要素 NaN。
        {
            let mut b = vec![0u8; ty.type_size()];
            fill_after_d(&mut b, 0xff);
            set_d(&mut b, 0x7e00);
            let y = dequant_row(ty, &b, n);
            for (i, &g) in y.iter().enumerate() {
                assert!(g.is_nan(), "{}: NaN スケール [{i}] = {g:e}", ty.name());
            }
        }

        // ±inf スケール: 全要素が無限 (格子と符号で ± は付く)。
        for d_bits in [0x7c00u16, 0xfc00] {
            let mut b = vec![0u8; ty.type_size()];
            fill_after_d(&mut b, 0xff);
            set_d(&mut b, d_bits);
            let y = dequant_row(ty, &b, n);
            for (i, &g) in y.iter().enumerate() {
                assert!(
                    g.is_infinite(),
                    "{}: inf スケール {d_bits:#06x} [{i}] = {g:e}",
                    ty.name()
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. f64 参照との一致
// ---------------------------------------------------------------------------

/// 境界ブロック (全ゼロ / 全 0xFF / 交互 / 極値スケール) と乱数ブロックで
/// 独立な f64 参照と突き合わせる。
#[test]
fn iq_dequant_matches_f64_reference_on_boundary_and_random_blocks() {
    let mut rng = Rng::new(0x3022_0002);
    let mut compared = 0usize;
    for ty in TARGETS {
        let n = ty.blck_size();
        let ts = ty.type_size();
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        for data in [0x00u8, 0xff, 0xaa, 0x55] {
            blocks.push(vec![data; ts]);
        }
        for d_bits in [0x3c00u16, 0x7bff, 0x0001, 0x8000, 0x7c00, 0xfc00, 0x7e00] {
            let mut b = vec![0u8; ts];
            rng.fill(&mut b);
            set_d(&mut b, d_bits);
            blocks.push(b);
        }
        for _ in 0..32 {
            let mut b = vec![0u8; ts];
            rng.fill(&mut b);
            set_d(&mut b, 0x3c00);
            blocks.push(b);
        }
        for b in &blocks {
            let got = dequant_row(ty, b, n);
            let want = dequant_ref64(ty, b);
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                close(g, w, &format!("{}[{i}]", ty.name()));
                compared += 1;
            }
        }
    }
    assert_eq!(compared, {
        let per_ty = 4 + 7 + 32;
        TARGETS.iter().map(|t| per_ty * t.blck_size()).sum::<usize>()
    });
}

/// d = 1.0 のブロックは値がすべて f32 で厳密に表せる (格子は整数、スケールは
/// 2 のべき or 小さい整数)。参照の f32 化と `to_bits()` が一致することを要求。
#[test]
fn iq_dequant_is_bit_exact_for_exactly_representable_blocks() {
    let mut rng = Rng::new(0x3022_0003);
    let mut compared = 0usize;
    for ty in TARGETS {
        let n = ty.blck_size();
        let ts = ty.type_size();
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        for data in [0x00u8, 0xff, 0xaa, 0x55, 0x0f, 0xf0] {
            blocks.push(vec![data; ts]);
        }
        for _ in 0..24 {
            let mut b = vec![0u8; ts];
            rng.fill(&mut b);
            blocks.push(b);
        }
        for mut b in blocks {
            set_d(&mut b, 0x3c00);
            let got = dequant_row(ty, &b, n);
            let want = dequant_ref64(ty, &b);
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                let wf = w as f32;
                assert!(
                    (wf as f64) == w,
                    "{}[{i}]: 参照 {w:e} が f32 で厳密でない (テストの前提が崩れた)",
                    ty.name()
                );
                assert!(
                    bits_eq(g, wf),
                    "{}[{i}]: 本体 {:#010x} / 参照 {:#010x} ({g:e} vs {wf:e})",
                    ty.name(),
                    g.to_bits(),
                    wf.to_bits()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 0);
}

/// 内積の f32 累積誤差を許した比較。
///
/// 融合カーネルは 2 本のアキュムレータ + 木の和、スカラーは k 昇順の 1 本で、
/// 累積順が違う。項数 n_in = 512、重みは d=1.0 で最大 43 程度なので、f32 の
/// 丸めだけで 1e-4 前後まで動く (実測: 8.4 に対して絶対 1.0e-4)。ここは
/// 「同じ重み列を読んでいるか」を見る検査なので、f32 の桁落ち分
/// `4 * eps * Σ|w*x|` を上乗せする (AGENTS の 1e-4 + 1e-5 は項数 256 相当の
/// 目安。512 項の f32 和には厳しすぎるため理由を REPORT に書く)。
fn dot_close(got: f64, want: f64, sum_abs: f64, ctx: &str) {
    assert!(got.is_finite(), "{ctx}: 出力が非有限 {got:e}");
    let abs = (got - want).abs();
    let rel = if want != 0.0 { abs / want.abs() } else { 0.0 };
    let noise = 4.0 * f32::EPSILON as f64 * sum_abs;
    assert!(
        abs <= 1e-4 + noise || rel <= 1e-5,
        "{ctx}: {got:e} / f64 {want:e} (絶対 {abs:e} 相対 {rel:e} 許容 {:.3e})",
        1e-4 + noise
    );
}

/// 行デコードはブロック単位で独立 (n ブロックの連結 = 各ブロックの連結)。
#[test]
fn iq_row_decode_is_block_independent() {
    let mut rng = Rng::new(0x3022_0004);
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let nb = 3usize;
        let mut row = vec![0u8; nb * ts];
        rng.fill(&mut row);
        for blk in 0..nb {
            set_d(&mut row[blk * ts..(blk + 1) * ts], 0x3c00);
        }
        let whole = dequant_row(ty, &row, nb * bs);
        for blk in 0..nb {
            let one = dequant_row(ty, &row[blk * ts..(blk + 1) * ts], bs);
            for (i, (&a, &b)) in whole[blk * bs..(blk + 1) * bs]
                .iter()
                .zip(one.iter())
                .enumerate()
            {
                assert!(
                    bits_eq(a, b),
                    "{}: ブロック {blk} 要素 {i}: 連結 {a:e} / 単体 {b:e}",
                    ty.name()
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. dot / カーネル / ミラー
// ---------------------------------------------------------------------------

/// 型ごとに期待するカーネル実行先。環境 (AVX2/FMA の有無と env ゲート) で
/// 分岐するので、実際の公開ゲートから同じ判定を組み立てる。
fn expected_kernels(ty: T) -> &'static [usize] {
    let fused = q4k_fused_supported();
    match ty {
        // IQ2_XXS / IQ2_XS は `iq_kind` に無いのでスカラー経路。
        T::IQ2Xxs | T::IQ2Xs => &[exp_kprof::K_SCALAR],
        T::IQ2S | T::IQ3Xxs if fused => &[exp_kprof::K_IQ_V2, exp_kprof::K_IQ_V3],
        T::IQ4Nl if fused => &[
            exp_kprof::K_IQ4NL_M1,
            exp_kprof::K_IQ_V2,
            exp_kprof::K_IQ_V3,
        ],
        T::IQ3S if fused && iq3s_fast_enabled() => &[exp_kprof::K_IQ3S],
        T::IQ4Xs if fused && iq4xs_fast_enabled() => &[exp_kprof::K_IQ4XS],
        _ => &[exp_kprof::K_SCALAR],
    }
}

/// one-hot の x で `expert_gemv_any` の出力が `dequant_row` と同じビットになる。
///
/// 融合カーネルは重みを「格子 x スケール」で作って FMA するので、x が one-hot
/// なら積は `w * 1.0`、残りは 0 の加算になる。ここが崩れたらカーネルの
/// dequant が変わっている。`#[test]` にしないのは、このファイルで GEMV を
/// 呼ぶテストを 1 本にまとめるため (`exp_kprof::on()` の OnceLock)。
fn one_hot_dot_matches_dequant_bitwise() {
    let n_in = 256usize;
    let n_out = 1usize;
    let mut rng = Rng::new(0x3022_0005);
    let mut compared = 0usize;
    for ty in TARGETS {
        let blocks = random_expert(ty, n_in, n_out, &mut rng);
        let rb = (n_in / ty.blck_size()) * ty.type_size();
        let want = dequant_row(ty, &blocks[..rb], n_in);
        for i in 0..n_in {
            let mut x = vec![0f32; n_in];
            x[i] = 1.0;
            let mut out = vec![0f32; n_out];
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut out)
                .unwrap_or_else(|e| panic!("{}: GEMV が失敗: {e}", ty.name()));
            assert!(
                bits_eq(out[0], want[i]),
                "{}: one-hot {i} で GEMV {:#010x} / dequant {:#010x}",
                ty.name(),
                out[0].to_bits(),
                want[i].to_bits()
            );
            compared += 1;
        }
    }
    assert_eq!(compared, TARGETS.len() * n_in);
}

/// 融合 / スカラー / f64 真値の 3 つを比べ、実際に走ったカーネルを数える。
#[test]
fn iq_gemv_matches_scalar_and_f64_and_fires_expected_kernel() {
    // `exp_kprof::on()` は OnceLock なので、このファイルで最初の GEMV 呼び出し
    // より前に立てる (GEMV を呼ぶテストはこの 1 本だけにしてある)。
    std::env::set_var("DENNO_EXP_KPROF", "1");
    assert!(exp_kprof::on(), "DENNO_EXP_KPROF を立てたのに計測が off");

    one_hot_dot_matches_dequant_bitwise();

    let mat = exp_kprof::OTHER; // 呼び出し側が set_mat しない既定値
    let n_in = 512usize;
    let mut rng = Rng::new(0x3022_0006);
    let mut fired: Vec<(&'static str, &'static str)> = Vec::new();

    for ty in TARGETS {
        for &n_out in &[1usize, 4usize] {
            let blocks = random_expert(ty, n_in, n_out, &mut rng);
            let x: Vec<f32> = (0..n_in).map(|_| rng.unit()).collect();
            let rb = (n_in / ty.blck_size()) * ty.type_size();

            let mut scalar = vec![0f32; n_out];
            expert_gemv_scalar(ty, &blocks, n_in, n_out, &x, &mut scalar)
                .unwrap_or_else(|e| panic!("{}: スカラー GEMV が失敗: {e}", ty.name()));

            let before: Vec<u64> = (0..exp_kprof::NKER)
                .map(|k| exp_kprof::ty_kernel(exp_kprof::PH_DECODE, mat, ty.id(), k))
                .collect();
            let mut fast = vec![0f32; n_out];
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut fast)
                .unwrap_or_else(|e| panic!("{}: GEMV が失敗: {e}", ty.name()));
            let after: Vec<u64> = (0..exp_kprof::NKER)
                .map(|k| exp_kprof::ty_kernel(exp_kprof::PH_DECODE, mat, ty.id(), k))
                .collect();

            let want = expected_kernels(ty);
            let hit: Vec<usize> = (0..exp_kprof::NKER)
                .filter(|k| after[*k] > before[*k])
                .collect();
            assert!(
                hit.iter().any(|k| want.contains(k)),
                "{} (n_out={n_out}): 期待カーネル {want:?} が発火していない (実際 {hit:?})",
                ty.name()
            );
            if want != [exp_kprof::K_SCALAR] {
                assert!(
                    !hit.contains(&exp_kprof::K_SCALAR),
                    "{} (n_out={n_out}): 融合カーネルがあるのにスカラーへ落ちた",
                    ty.name()
                );
                fired.push((ty.name(), "fused"));
            } else {
                fired.push((ty.name(), "scalar"));
            }

            for r in 0..n_out {
                let w = dequant_row(ty, &blocks[r * rb..(r + 1) * rb], n_in);
                let mut acc = 0f64;
                let mut sum_abs = 0f64;
                for k in 0..n_in {
                    let term = w[k] as f64 * x[k] as f64;
                    acc += term;
                    sum_abs += term.abs();
                }
                for (label, v) in [("融合", fast[r] as f64), ("スカラー", scalar[r] as f64)] {
                    dot_close(
                        v,
                        acc,
                        sum_abs,
                        &format!("{} 行 {r} (n_out={n_out}): {label}", ty.name()),
                    );
                }
            }
        }
    }
    assert_eq!(fired.len(), TARGETS.len() * 2);
    let scalar_types = TARGETS
        .iter()
        .filter(|t| expected_kernels(**t) == [exp_kprof::K_SCALAR])
        .count();
    let scalar = fired.iter().filter(|(_, l)| *l == "scalar").count();
    assert_eq!(
        scalar,
        scalar_types * 2,
        "スカラー経路の (型, n_out): {fired:?}"
    );
}

/// GPU カーネルのミラー (`exp_iq`) が同じ dequant / dot になること。
///
/// ミラーはカーネルと同じ索引・同じ累積順を Rust で書き下したもの。GPU 無しでも
/// 「要素 -> バイト」の対応が `kquant` と一致することをここで固定する。
#[test]
fn iq_mirror_matches_dequant_and_dot() {
    let n_in = 512usize;
    let mut rng = Rng::new(0x3022_0007);
    for ty in TARGETS {
        let Some(bs) = mirror_block_size(ty) else {
            continue;
        };
        assert_eq!(bs, ty.blck_size(), "{}: ミラーのブロック長", ty.name());
        let rb = (n_in / bs) * ty.type_size();
        let mut blocks = vec![0u8; rb];
        rng.fill(&mut blocks);
        for blk in 0..n_in / bs {
            let o = blk * ty.type_size();
            blocks[o..o + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let mut mirror = vec![0f32; n_in];
        assert!(
            dequant_mirror(ty, &blocks, n_in, &mut mirror),
            "{}: dequant_mirror が未対応を返した",
            ty.name()
        );
        let want = dequant_row(ty, &blocks, n_in);
        for (i, (&m, &w)) in mirror.iter().zip(want.iter()).enumerate() {
            assert!(
                bits_eq(m, w),
                "{}[{i}]: ミラー {:#010x} / kquant {:#010x}",
                ty.name(),
                m.to_bits(),
                w.to_bits()
            );
        }

        // dot: ミラー (カーネルと同じ木) とスカラー経路 (k 昇順) は累積順が
        // 違うので許容比較。f64 真値も同時に見る。
        let x: Vec<f32> = (0..n_in).map(|_| rng.unit()).collect();
        let got = dot_mirror(ty, &blocks, n_in, &x).expect("dot_mirror");
        let mut scalar = vec![0f32; 1];
        expert_gemv_scalar(ty, &blocks, n_in, 1, &x, &mut scalar).expect("scalar");
        let mut acc = 0f64;
        let mut sum_abs = 0f64;
        for k in 0..n_in {
            let term = want[k] as f64 * x[k] as f64;
            acc += term;
            sum_abs += term.abs();
        }
        for (label, v) in [("ミラー", got as f64), ("スカラー", scalar[0] as f64)] {
            dot_close(v, acc, sum_abs, &format!("{}: {label}", ty.name()));
        }
    }
}
