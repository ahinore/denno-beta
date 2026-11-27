//! task 2177: `kquant` の Dequant / Dot 数値パリティとゼロ・極値ブロックの監査 (CPU のみ)。
//!
//! 対象型は Q4_0 / Q4_K / Q5_K / Q6_K / Q8_0 / IQ2_S / IQ3_S / IQ3_XXS / IQ4_NL /
//! IQ4_XS / MXFP4 の 11 型。見るのは 3 つ。
//!
//! 1. **f64 参照との一致**: ブロック形式の定義から要素番号を引き直して書いた
//!    独立な f64 参照 ([`dequant_ref64`]) と `kquant::dequant_row` を突き合わせる。
//!    クレート内の `kquant::refdev` は `#[cfg(test)]` なので統合テストからは見えず、
//!    ここでは別に書く (同じ取り違えを写さないため、索引は「要素番号 → バイト位置」
//!    の向きで引き直す)。許容は AGENTS.md の方針 (絶対 1e-4 + 相対 1e-5)。
//!    NaN / inf は「参照と同じ種類の非有限」であることを要求し、f32 で溢れる値は
//!    符号付き inf を要求する (MXFP4 の e=0xff がこれ。llama.cpp と同じ挙動)。
//!
//! 2. **ゼロ・極値ブロックの安全性**: 全ゼロ / 全 0xFF / f16 最大 / 負のゼロ /
//!    非正規 / NaN スケール / inf スケール / データ全 0xFF で panic せず、NaN の
//!    伝播が「スケールが NaN なら全要素 NaN」の範囲に収まること。
//!
//! 3. **SIMD / 融合 dot とスカラーの一致**: `moe_expert::expert_gemv_any`
//!    (融合カーネルへ振り分ける入口) と `expert_gemv_scalar` (dequant + 逐次加算)、
//!    および `dequant_row` + f64 内積の 3 つを突き合わせる。どのカーネルが実際に
//!    走ったかは `exp_kprof::ty_kernel` のカウンタで数える (緑 = 分岐が発火した、
//!    ではないので、融合カーネルの発火を明示的に要求する)。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えていない。

use denno_engine::kquant::{
    self, dequant_block_into, dequant_row, dequant_row_into, GgmlType as T,
};
use denno_engine::kquant_tables::{
    IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL,
};
use denno_engine::model::exp_kprof;
use denno_engine::model::moe_expert::{
    expert_gemv_any, expert_gemv_scalar, iq3s_fast_enabled, iq4xs_fast_enabled,
    q4_deterministic_enabled, q4k_fused_supported, q5k_fast_enabled, q6k_fast_enabled,
};

/// 監査対象の 11 型 (task 2177 の Scope にある型)。
const TARGETS: [T; 11] = [
    T::Q4_0,
    T::Q4K,
    T::Q5K,
    T::Q6K,
    T::Q8_0,
    T::IQ2S,
    T::IQ3S,
    T::IQ3Xxs,
    T::IQ4Nl,
    T::IQ4Xs,
    T::Mxfp4,
];

// ---------------------------------------------------------------------------
// 独立な f64 参照
// ---------------------------------------------------------------------------

#[inline]
fn f16_at(x: &[u8], off: usize) -> f64 {
    half_f16_to_f32(u16::from_le_bytes([x[off], x[off + 1]])) as f64
}

/// f16 ビット -> f32。`half` クレートは統合テストの依存に無いので自前で開く
/// (指数 0 の非正規と inf/NaN を含む。値そのものは比較にだけ使う)。
fn half_f16_to_f32(bits: u16) -> f32 {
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
        // 正規: 指数は f32 の exp + (127 - 15)
        ((sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)) as u32
    };
    f32::from_bits(out)
}

#[inline]
fn u16_at(x: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([x[off], x[off + 1]])
}

#[inline]
fn u32_at(x: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([x[off], x[off + 1], x[off + 2], x[off + 3]])
}

/// 符号表 1 バイト -> 要素 j の符号 (ビットが立っていれば負)。
#[inline]
fn sgn(byte: u8, j: usize) -> f64 {
    if byte & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// q4_K / q5_K の 6bit scale / min をビット配置から引き直した版。
fn scale_min_k4(j: usize, sc: &[u8]) -> (f64, f64) {
    if j < 4 {
        ((sc[j] & 63) as f64, (sc[j + 4] & 63) as f64)
    } else {
        // 下位 4bit は sc[j+4] の下 / 上ニブル、上位 2bit は sc[j-4] / sc[j] の上位。
        (
            ((sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4)) as f64,
            ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f64,
        )
    }
}

/// 1 ブロックを f64 で復元する独立参照 (索引は要素番号から引き直す)。
///
/// 演算の結合順は本体に合わせる (`d * sc * q` は `(d*sc)*q`)。0 * inf の符号や
/// NaN の出方が変わるため、ここを崩すと非有限の比較が意味を失う。
fn dequant_ref64(ty: T, x: &[u8]) -> Vec<f64> {
    let n = ty.blck_size();
    let mut y = vec![0f64; n];
    match ty {
        // ---- 32 要素ブロック -------------------------------------------------
        T::Q4_0 => {
            let d = f16_at(x, 0);
            for i in 0..32 {
                let q = if i < 16 {
                    x[2 + i] & 0x0f
                } else {
                    x[2 + i - 16] >> 4
                };
                y[i] = (q as f64 - 8.0) * d;
            }
        }
        T::Q8_0 => {
            let d = f16_at(x, 0);
            for i in 0..32 {
                y[i] = x[2 + i] as i8 as f64 * d;
            }
        }
        T::IQ4Nl => {
            let d = f16_at(x, 0);
            for i in 0..32 {
                let nib = if i < 16 {
                    x[2 + i] & 0x0f
                } else {
                    x[2 + i - 16] >> 4
                };
                y[i] = d * KVALUES_IQ4NL[nib as usize] as f64;
            }
        }
        T::Mxfp4 => {
            // スケールは E8M0 の 1 バイト = 2^(e-128)。f64 の exp2 で組む
            // (本体は f32 のビット組み立てなので経路が違う)。
            let d = ((x[0] as i32) - 128) as f64;
            let d = d.exp2();
            for i in 0..32 {
                let byte = x[1 + i % 16];
                let nib = if i < 16 { byte & 0x0f } else { byte >> 4 };
                y[i] = KVALUES_FP4[nib as usize] as f64 * d;
            }
        }

        // ---- K 系 (256 要素スーパーブロック) ----------------------------------
        T::Q4K | T::Q5K => {
            let five = ty == T::Q5K;
            let (d, dmin) = (f16_at(x, 0), f16_at(x, 2));
            let sc = &x[4..16];
            let (qh_off, qs_off) = if five { (16usize, 48usize) } else { (0, 16) };
            for i in 0..256 {
                let j4 = i / 64; // 64 要素 x 4
                let sub = (i % 64) / 32; // 32 要素で scale/min が切り替わる
                let l = i % 32;
                let (s, m) = scale_min_k4(j4 * 2 + sub, sc);
                let qb = x[qs_off + j4 * 32 + l];
                let q = if sub == 0 { qb & 0x0f } else { qb >> 4 } as f64;
                let hi = if five {
                    let bit = 1u8 << (2 * j4 + sub);
                    if x[qh_off + l] & bit != 0 {
                        16.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                y[i] = d * s * (q + hi) - dmin * m;
            }
        }
        T::Q6K => {
            let d = f16_at(x, 208);
            for i in 0..256 {
                let chunk = i / 128;
                let quad = (i % 128) / 32;
                let l = i % 32;
                let is = l / 16;
                let ql = x[chunk * 64 + if quad % 2 == 1 { 32 } else { 0 } + l];
                let qh = x[128 + chunk * 32 + l];
                let nib = if quad < 2 { ql & 0x0f } else { ql >> 4 };
                let hi = (qh >> (2 * quad)) & 3;
                let q = (nib as i32 | ((hi as i32) << 4)) - 32;
                let s = x[192 + chunk * 8 + quad * 2 + is] as i8 as f64;
                y[i] = d * s * q as f64;
            }
        }

        // ---- IQ 系 -----------------------------------------------------------
        T::IQ2S => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let qb = x[2 + ib * 4 + l] as usize;
                let idx = qb | (((x[66 + ib] as usize) << (8 - 2 * l)) & 0x300);
                let scb = x[74 + ib];
                let nib = if l < 2 { scb & 0x0f } else { scb >> 4 };
                let db = d * (0.5 + nib as f64) * 0.25;
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let signs = x[2 + 32 + ib * 4 + l];
                y[i] = db * grid[j] as f64 * sgn(signs, j);
            }
        }
        T::IQ3S => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let second = j >= 4;
                let qb = x[2 + ib * 8 + 2 * l + second as usize] as usize;
                let sh = if second { 7 - 2 * l } else { 8 - 2 * l };
                let idx = qb | (((x[66 + ib] as usize) << sh) & 256);
                let scb = x[106 + ib / 2];
                let nib = if ib % 2 == 0 { scb & 0x0f } else { scb >> 4 };
                let db = d * (1.0 + 2.0 * nib as f64);
                let grid = IQ3S_GRID[idx].to_le_bytes();
                let signs = x[74 + ib * 4 + l];
                y[i] = db * grid[j % 4] as f64 * sgn(signs, j);
            }
        }
        T::IQ3Xxs => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let aux = u32_at(x, 66 + ib * 4);
                let db = d * (0.5 + ((aux >> 28) as f64)) * 0.5;
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                // 8 要素 = 4bit 格子 2 本 (前半 4 要素 / 後半 4 要素)
                let gi = x[2 + ib * 8 + 2 * l + j / 4] as usize;
                let grid = IQ3XXS_GRID[gi].to_le_bytes();
                y[i] = db * grid[j % 4] as f64 * sgn(signs, j);
            }
        }
        T::IQ4Xs => {
            let d = f16_at(x, 0);
            let sh = u16_at(x, 2);
            for i in 0..256 {
                let ib = i / 32;
                let half = (i % 32) / 16;
                let j = i % 16;
                let low = (x[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f;
                let ls = (low as i32 | (((sh >> (2 * ib)) & 3) as i32) << 4) - 32;
                let nib = (x[8 + ib * 16 + j] >> (4 * half)) & 0x0f;
                y[i] = d * ls as f64 * KVALUES_IQ4NL[nib as usize] as f64;
            }
        }

        other => panic!("参照が無い型: {other:?}"),
    }
    y
}

// ---------------------------------------------------------------------------
// 比較
// ---------------------------------------------------------------------------

/// 本体の f32 列を f64 参照と突き合わせ、比較した要素数を返す。
///
/// - 参照が NaN -> 本体も NaN (それ以外の伝播は認めない)。
/// - 参照が inf -> 本体も同じ符号の inf。
/// - 参照が有限でも f32 の最大を超える -> 本体は同じ符号の inf (丸めで溢れる)。
/// - それ以外は有限で、絶対 1e-4 + 相対 1e-5 のどちらかを満たす。
/// - ゼロは符号まで比べる。
fn check_parity(ty: T, block: &[u8], ctx: &str) -> usize {
    let n = ty.blck_size();
    let want = dequant_ref64(ty, block);
    let got = dequant_row(ty, block, n);
    assert_eq!(want.len(), n, "{ctx}: 参照の要素数");
    assert_eq!(got.len(), n, "{ctx}: 本体の要素数");
    for i in 0..n {
        let w = want[i];
        let g = got[i] as f64;
        if w.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: 参照 NaN / 本体 {g:e}");
            continue;
        }
        if w.is_infinite() {
            assert!(
                g.is_infinite() && g.is_sign_negative() == w.is_sign_negative(),
                "{ctx}[{i}]: 参照 {w:e} / 本体 {g:e} (符号付き inf でない)"
            );
            continue;
        }
        if w.abs() > f32::MAX as f64 {
            assert!(
                got[i].is_infinite() && g.is_sign_negative() == w.is_sign_negative(),
                "{ctx}[{i}]: f32 で溢れる参照 {w:e} が inf になっていない (本体 {g:e})"
            );
            continue;
        }
        assert!(
            got[i].is_finite(),
            "{ctx}[{i}]: 本体が非有限 {g:e} (参照 {w:e})"
        );
        let abs = (g - w).abs();
        let rel = if w != 0.0 { abs / w.abs() } else { 0.0 };
        assert!(
            abs <= 1e-4 || rel <= 1e-5,
            "{ctx}[{i}]: 本体 {g:e} / 参照 {w:e} (絶対 {abs:e} 相対 {rel:e})"
        );
        if w == 0.0 {
            assert_eq!(
                g.is_sign_negative(),
                w.is_sign_negative(),
                "{ctx}[{i}]: ゼロの符号が違う (本体 {g:e} / 参照 {w:e})"
            );
        }
    }
    n
}

// ---------------------------------------------------------------------------
// 境界ブロックの組み立て
// ---------------------------------------------------------------------------

/// スケールの書き方。
#[derive(Clone, Copy)]
enum Scale {
    /// f16 のビットをスケール欄に書く。
    F16(u16),
    /// MXFP4 の E8M0 指数 (1 バイト)。
    E8M0(u8),
    /// 塗りつぶしたまま (全 0xFF などスケールも極値にしたいとき)。
    Raw,
}

struct Case {
    name: &'static str,
    even: u8,
    odd: u8,
    scale: Scale,
}

/// f16 スケール型の境界ケース。
const F16_CASES: [Case; 9] = [
    Case {
        name: "all_zero",
        even: 0x00,
        odd: 0x00,
        scale: Scale::F16(0x0000),
    },
    Case {
        name: "all_ff_raw",
        even: 0xff,
        odd: 0xff,
        scale: Scale::Raw,
    },
    Case {
        name: "max_scale",
        even: 0xa5,
        odd: 0x5a,
        scale: Scale::F16(0x7bff),
    },
    Case {
        name: "neg_zero_scale",
        even: 0x5a,
        odd: 0xa5,
        scale: Scale::F16(0x8000),
    },
    Case {
        name: "subnormal_scale",
        even: 0xa5,
        odd: 0x5a,
        scale: Scale::F16(0x0001),
    },
    Case {
        name: "nan_scale",
        even: 0x5a,
        odd: 0xa5,
        scale: Scale::F16(0x7e00),
    },
    Case {
        name: "inf_scale",
        even: 0x5a,
        odd: 0xa5,
        scale: Scale::F16(0x7c00),
    },
    Case {
        name: "max_data",
        even: 0xff,
        odd: 0xff,
        scale: Scale::F16(0x3c00),
    },
    Case {
        name: "alt_pattern",
        even: 0x55,
        odd: 0xaa,
        scale: Scale::F16(0x3c00),
    },
];

/// MXFP4 の境界ケース (スケールは E8M0 の指数)。
const MXFP4_CASES: [Case; 7] = [
    Case {
        name: "all_zero",
        even: 0x00,
        odd: 0x00,
        scale: Scale::E8M0(0),
    },
    Case {
        name: "all_ff_raw",
        even: 0xff,
        odd: 0xff,
        scale: Scale::Raw,
    },
    Case {
        name: "e_min_subnormal",
        even: 0x5a,
        odd: 0xa5,
        scale: Scale::E8M0(0),
    },
    Case {
        name: "e_one",
        even: 0x5a,
        odd: 0xa5,
        scale: Scale::E8M0(1),
    },
    Case {
        name: "e_unit",
        even: 0x5a,
        odd: 0xa5,
        scale: Scale::E8M0(128),
    },
    Case {
        name: "e_254_overflow",
        even: 0x8f,
        odd: 0xf0,
        scale: Scale::E8M0(254),
    },
    Case {
        name: "e_255",
        even: 0x0f,
        odd: 0xf0,
        scale: Scale::E8M0(255),
    },
];

/// ブロック内で f16 スケールとして扱われるフィールドの位置。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        T::Q4K | T::Q5K => &[0, 2],
        T::Q6K => &[208],
        T::Mxfp4 => &[],
        _ => &[0],
    }
}

fn build_block(ty: T, case: &Case) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts)
        .map(|k| if k % 2 == 0 { case.even } else { case.odd })
        .collect();
    match case.scale {
        Scale::F16(bits) => {
            for &off in f16_scale_offsets(ty) {
                b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        Scale::E8M0(e) => b[0] = e,
        Scale::Raw => {}
    }
    b
}

fn cases_for(ty: T) -> &'static [Case] {
    if ty == T::Mxfp4 {
        &MXFP4_CASES
    } else {
        &F16_CASES
    }
}

// ---------------------------------------------------------------------------
// 決定的な擬似乱数 (外部クレートを増やさない)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 33) as u8
    }

    fn unit(&mut self) -> f32 {
        // [-1, 1)
        let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (2.0 * v - 1.0) as f32
    }
}

// ---------------------------------------------------------------------------
// 1. 型の寸法と行 API の一貫性
// ---------------------------------------------------------------------------

#[test]
fn target_types_are_supported_and_geometry_matches_layout() {
    // (blck_size, type_size) は ggml-common.h の block_* と同じ値。
    let want: [(T, usize, usize); 11] = [
        (T::Q4_0, 32, 18),
        (T::Q4K, 256, 144),
        (T::Q5K, 256, 176),
        (T::Q6K, 256, 210),
        (T::Q8_0, 32, 34),
        (T::IQ2S, 256, 82),
        (T::IQ3S, 256, 110),
        (T::IQ3Xxs, 256, 98),
        (T::IQ4Nl, 32, 18),
        (T::IQ4Xs, 256, 136),
        (T::Mxfp4, 32, 17),
    ];
    for (ty, bs, ts) in want {
        assert_eq!(ty.blck_size(), bs, "{}: blck_size", ty.name());
        assert_eq!(ty.type_size(), ts, "{}: type_size", ty.name());
        assert!(
            kquant::dequant_supported(ty),
            "{}: デコード非対応",
            ty.name()
        );
    }
    assert_eq!(
        TARGETS.len(),
        want.len(),
        "TARGETS と寸法表の型数がずれている"
    );
}

#[test]
fn row_and_block_api_agree_for_target_types() {
    let mut rng = Rng::new(0x2177_0001);
    let mut compared = 0usize;
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let nblk = 3usize;
        let mut blocks = vec![0u8; nblk * ts];
        for b in blocks.iter_mut() {
            *b = rng.byte();
        }
        // スケールは有限に固定する (比較したいのは API の一致であって非有限の話ではない)。
        for chunk in blocks.chunks_mut(ts) {
            match ty {
                T::Q4K | T::Q5K => {
                    chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
                    chunk[2..4].copy_from_slice(&0x1c00u16.to_le_bytes());
                }
                T::Q6K => chunk[208..210].copy_from_slice(&0x1400u16.to_le_bytes()),
                T::Mxfp4 => chunk[0] = 127,
                _ => chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes()),
            }
        }
        let n = nblk * bs;
        let row = dequant_row(ty, &blocks, n);
        let mut into = vec![0f32; n];
        dequant_row_into(ty, &blocks, &mut into);
        for i in 0..n {
            assert_eq!(
                row[i].to_bits(),
                into[i].to_bits(),
                "{}[{i}]: row と row_into",
                ty.name()
            );
        }
        let mut blkwise = vec![0f32; n];
        let mut tmp = vec![0f32; bs];
        for (i, ch) in blocks.chunks_exact(ts).enumerate() {
            dequant_block_into(ty, ch, &mut tmp);
            blkwise[i * bs..(i + 1) * bs].copy_from_slice(&tmp);
        }
        for i in 0..n {
            assert_eq!(
                row[i].to_bits(),
                blkwise[i].to_bits(),
                "{}[{i}]: 行 API とブロック API",
                ty.name()
            );
        }
        compared += n;
    }
    assert!(compared > 0);
}

// ---------------------------------------------------------------------------
// 2. 境界ブロックの f64 パリティ
// ---------------------------------------------------------------------------

#[test]
fn edge_blocks_match_f64_reference_for_every_target_type() {
    let mut blocks = 0usize;
    let mut elems = 0usize;
    for ty in TARGETS {
        let mut seen_names: Vec<&'static str> = Vec::new();
        for case in cases_for(ty) {
            let blk = build_block(ty, case);
            assert_eq!(blk.len(), ty.type_size(), "{}: ブロック長", ty.name());
            elems += check_parity(ty, &blk, &format!("{} / {}", ty.name(), case.name));
            blocks += 1;
            seen_names.push(case.name);
        }
        assert!(!seen_names.is_empty(), "{}: 境界ケースが無い", ty.name());
    }
    assert_eq!(
        blocks,
        TARGETS.len() * F16_CASES.len() - F16_CASES.len() + MXFP4_CASES.len()
    );
    assert!(elems > 0);
}

/// 全ゼロブロックは全型でゼロになる (スケールもデータも 0)。
///
/// 符号は +0.0 とは限らない: Q4_0 の `(q - 8) * d` は q=0 で `-8 * 0.0` = **-0.0**
/// になる (ggml の dequantize_row_q4_0 も同じ)。ここではゼロであることだけを見て、
/// 符号は [`check_parity`] (f64 参照との突き合わせ) が固定する。
#[test]
fn all_zero_block_is_zero() {
    let mut neg_zero_types = Vec::new();
    for ty in TARGETS {
        let blk = build_block(ty, &cases_for(ty)[0]);
        assert!(
            blk.iter().all(|b| *b == 0),
            "{}: 全ゼロブロックでない",
            ty.name()
        );
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                *v == 0.0,
                "{}[{i}]: 全ゼロブロックがゼロでない ({v:e})",
                ty.name()
            );
        }
        if out.iter().any(|v| v.is_sign_negative()) {
            neg_zero_types.push(ty.name());
        }
    }
    // オフセット付きの型 (Q4_0) は -0.0 を出す。出なくなったら符号の契約が変わっている。
    assert!(
        neg_zero_types.contains(&"Q4_0"),
        "Q4_0 の全ゼロブロックが -0.0 を出さない (符号則が変わった): {neg_zero_types:?}"
    );
}

/// NaN スケールは全要素 NaN に伝播する (有限値に化けない)。
#[test]
fn nan_scale_propagates_to_every_element() {
    let mut checked = 0usize;
    for ty in TARGETS {
        if ty == T::Mxfp4 {
            continue; // E8M0 に NaN は無い (e=0xff も 2^127 の有限スケール)
        }
        let case = cases_for(ty)
            .iter()
            .find(|c| c.name == "nan_scale")
            .expect("nan_scale ケース");
        let blk = build_block(ty, case);
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_nan(),
                "{}[{i}]: NaN スケールが {v:e} になった",
                ty.name()
            );
        }
        checked += 1;
    }
    assert_eq!(checked, TARGETS.len() - 1, "NaN スケールを見た型数");
}

/// inf スケールは非有限にしかならない (有限値へ丸まらない)。panic もしない。
#[test]
fn inf_scale_never_yields_finite_values() {
    for ty in TARGETS {
        if ty == T::Mxfp4 {
            continue;
        }
        let case = cases_for(ty)
            .iter()
            .find(|c| c.name == "inf_scale")
            .expect("inf_scale ケース");
        let blk = build_block(ty, case);
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                !v.is_finite(),
                "{}[{i}]: inf スケールが有限 {v:e} になった",
                ty.name()
            );
        }
    }
}

/// 非正規の f16 スケール (2^-24) は有限のまま (アンダーフローで 0 に潰れてもよい)。
#[test]
fn subnormal_scale_stays_finite() {
    for ty in TARGETS {
        if ty == T::Mxfp4 {
            continue;
        }
        let case = cases_for(ty)
            .iter()
            .find(|c| c.name == "subnormal_scale")
            .expect("subnormal_scale ケース");
        let blk = build_block(ty, case);
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{}[{i}]: 非正規スケールで非有限 {v:e}",
                ty.name()
            );
        }
        // 2^-24 は f32 の正規数の下限 (2^-126) よりはるかに大きいので、
        // 係数が 1 以上なら 0 に潰れない。潰れていないことを 1 例で確かめる。
        assert!(
            out.iter().any(|v| *v != 0.0),
            "{}: 非正規スケールの出力が全部 0",
            ty.name()
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 乱数ブロックの f64 パリティ
// ---------------------------------------------------------------------------

#[test]
fn random_bit_patterns_match_f64_reference() {
    let mut rng = Rng::new(0x2177_0002);
    let rounds = 64usize;
    let mut elems = 0usize;
    for ty in TARGETS {
        let ts = ty.type_size();
        for r in 0..rounds {
            let mut blk = vec![0u8; ts];
            for b in blk.iter_mut() {
                *b = rng.byte();
            }
            elems += check_parity(ty, &blk, &format!("{} / random#{r}", ty.name()));
        }
    }
    assert!(elems >= TARGETS.len() * rounds * 32);
}

// ---------------------------------------------------------------------------
// 4. 手計算の固定値 (参照実装と独立なアンカー)
// ---------------------------------------------------------------------------

#[test]
fn hand_computed_goldens() {
    // Q4_0: d = 1.0、ニブルは下位 8 (=0) / 上位 9 (=1)。
    let mut blk = vec![0u8; T::Q4_0.type_size()];
    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for b in blk[2..].iter_mut() {
        *b = 0x98;
    }
    let out = dequant_row(T::Q4_0, &blk, 32);
    for j in 0..16 {
        assert_eq!(out[j], 0.0, "Q4_0 低ニブル要素 {j}");
        assert_eq!(out[j + 16], 1.0, "Q4_0 高ニブル要素 {}", j + 16);
    }

    // Q8_0: d = 0.5、q = j (j=0 だけ 0xFF = -1)。
    let mut blk = vec![0u8; T::Q8_0.type_size()];
    blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    for j in 0..32 {
        blk[2 + j] = if j == 0 { 0xff } else { j as u8 };
    }
    let out = dequant_row(T::Q8_0, &blk, 32);
    assert_eq!(out[0], -0.5, "Q8_0 要素 0 (i8 の -1)");
    for j in 1..32 {
        assert_eq!(out[j], j as f32 * 0.5, "Q8_0 要素 {j}");
    }

    // Q4_K: d = 1.0 / dmin = 0、scales 先頭 4 バイトだけ 1 (scale=1, min=0)、
    // qs は 0x21 (下位 1 / 上位 2)。最初の 128 要素だけ非ゼロ。
    let mut blk = vec![0u8; T::Q4K.type_size()];
    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
    blk[2..4].copy_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0
    for j in 0..4 {
        blk[4 + j] = 1; // scale 側の 6bit
    }
    for b in blk[16..].iter_mut() {
        *b = 0x21;
    }
    let out = dequant_row(T::Q4K, &blk, 256);
    for i in 0..32 {
        assert_eq!(out[i], 1.0, "Q4_K 要素 {i}");
        assert_eq!(out[32 + i], 2.0, "Q4_K 要素 {}", 32 + i);
        assert_eq!(out[64 + i], 1.0, "Q4_K 要素 {}", 64 + i);
        assert_eq!(out[96 + i], 2.0, "Q4_K 要素 {}", 96 + i);
        assert_eq!(out[128 + i], 0.0, "Q4_K 要素 {}", 128 + i);
        assert_eq!(out[192 + i], 0.0, "Q4_K 要素 {}", 192 + i);
    }

    // Q6_K: d = 1.0 / スケール全 1 / ql と qh を 0 にすると q = -32。
    let mut blk = vec![0u8; T::Q6K.type_size()];
    blk[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
    for b in blk[192..208].iter_mut() {
        *b = 1;
    }
    let out = dequant_row(T::Q6K, &blk, 256);
    assert!(out.iter().all(|v| *v == -32.0), "Q6_K: ql/qh=0 は -32");
    // qh を全ビット立てると 4 つの 2bit すべて 3 -> q = 48 - 32 = 16。
    for b in blk[128..192].iter_mut() {
        *b = 0xff;
    }
    let out = dequant_row(T::Q6K, &blk, 256);
    assert!(out.iter().all(|v| *v == 16.0), "Q6_K: qh=0xFF は 16");

    // MXFP4: e=128 (スケール 1.0)。低ニブル = j、高ニブル = 15-j。
    let mut blk = vec![0u8; T::Mxfp4.type_size()];
    blk[0] = 128;
    for j in 0..16 {
        blk[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    // kvalues_fp4 (ggml-common.h) の値そのもの。表を写さずに手で書く。
    let fp4: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];
    let out = dequant_row(T::Mxfp4, &blk, 32);
    for j in 0..16 {
        assert_eq!(out[j].to_bits(), fp4[j].to_bits(), "MXFP4 低ニブル要素 {j}");
        assert_eq!(
            out[16 + j].to_bits(),
            fp4[15 - j].to_bits(),
            "MXFP4 高ニブル要素 {}",
            16 + j
        );
    }

    // IQ4_NL: d = 1.0、下位ニブル = j、上位ニブル = 0。
    let mut blk = vec![0u8; T::IQ4Nl.type_size()];
    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for j in 0..16 {
        blk[2 + j] = j as u8;
    }
    let out = dequant_row(T::IQ4Nl, &blk, 32);
    for j in 0..16 {
        assert_eq!(out[j], KVALUES_IQ4NL[j] as f32, "IQ4_NL 低ニブル要素 {j}");
        assert_eq!(
            out[16 + j],
            KVALUES_IQ4NL[0] as f32,
            "IQ4_NL 高ニブル要素 {}",
            16 + j
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 融合 dot / スカラー / f64 内積の一致
// ---------------------------------------------------------------------------

/// 1 expert ぶんの重み (n_out 行) を乱数で埋め、スケールだけ穏当な値に固定する。
/// スケールを固定するのは、NaN や inf が混じると内積の比較が意味を失うため。
fn build_random_expert(ty: T, n_in: usize, n_out: usize, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let bs = ty.blck_size();
    let rb = (n_in / bs) * ts;
    let mut blocks = vec![0u8; rb * n_out];
    for chunk in blocks.chunks_mut(ts) {
        for b in chunk.iter_mut() {
            *b = rng.byte();
        }
        match ty {
            T::Q4K | T::Q5K => {
                chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes()); // d = 2^-7
                chunk[2..4].copy_from_slice(&0x1c00u16.to_le_bytes()); // dmin = 2^-8
            }
            T::Q6K => chunk[208..210].copy_from_slice(&0x1400u16.to_le_bytes()), // 2^-10
            T::Mxfp4 => chunk[0] = 127,                                          // 0.5
            _ => chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes()),
        }
    }
    blocks
}

/// 期待するカーネル実行先 (この並びのどれかが 1 回以上走る)。
fn expected_kernels(ty: T) -> &'static [usize] {
    let fused = q4k_fused_supported();
    let det = q4_deterministic_enabled();
    match ty {
        T::Q4K if fused && !det => &[exp_kprof::K_Q4K],
        T::Q5K if fused && q5k_fast_enabled() && !det => &[exp_kprof::K_Q5K],
        T::Q6K if fused && q6k_fast_enabled() => &[exp_kprof::K_Q6K],
        T::Q8_0 => &[exp_kprof::K_Q8_0],
        T::IQ2S if fused => &[exp_kprof::K_IQ_V2, exp_kprof::K_IQ_V3],
        T::IQ3Xxs if fused => &[exp_kprof::K_IQ_V2, exp_kprof::K_IQ_V3],
        T::IQ4Nl if fused => &[
            exp_kprof::K_IQ4NL_M1,
            exp_kprof::K_IQ_V2,
            exp_kprof::K_IQ_V3,
        ],
        T::IQ3S if fused && iq3s_fast_enabled() => &[exp_kprof::K_IQ3S],
        T::IQ4Xs if fused && iq4xs_fast_enabled() => &[exp_kprof::K_IQ4XS],
        // Q4_0 / MXFP4 は融合カーネルを持たない (dequant + 逐次内積がそのまま経路)。
        _ => &[exp_kprof::K_SCALAR],
    }
}

/// f64 の真値 (f32 へ開いた重み x f64 の x) と、スカラー経路 / 融合経路を比べる。
///
/// 併せて `exp_kprof::ty_kernel` で「どのカーネルが実際に走ったか」を数え、
/// 融合カーネルがある型ではスカラーへ落ちていないことを要求する
/// (緑 = 分岐が発火した、ではないので発火自体を検査する)。
#[test]
fn fast_gemv_matches_scalar_and_f64_dot() {
    // `exp_kprof::on()` は OnceLock なので、他のテストが先に呼ぶ前に立てる。
    // このファイルで gemv を呼ぶのはこのテストだけ。
    std::env::set_var("DENNO_EXP_KPROF", "1");
    assert!(exp_kprof::on(), "DENNO_EXP_KPROF を立てたのに計測が off");

    let mat = exp_kprof::OTHER; // 呼び出し側が set_mat しない既定値
    let n_in = 512usize;
    let mut rng = Rng::new(0x2177_0003);
    let mut worst_rel = 0f64;
    let mut fired: Vec<(&'static str, &'static str)> = Vec::new();

    for ty in TARGETS {
        for &n_out in &[1usize, 4usize] {
            let blocks = build_random_expert(ty, n_in, n_out, &mut rng);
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
                .unwrap_or_else(|e| panic!("{}: 融合 GEMV が失敗: {e}", ty.name()));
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
                let label = if want.len() == 1 {
                    "fused"
                } else {
                    "fused(いずれか)"
                };
                fired.push((ty.name(), label));
            } else {
                fired.push((ty.name(), "scalar"));
            }

            for r in 0..n_out {
                // f64 真値: 重みを f32 へ開いてから f64 で内積する。
                let w = dequant_row(ty, &blocks[r * rb..(r + 1) * rb], n_in);
                let mut acc = 0f64;
                for k in 0..n_in {
                    acc += w[k] as f64 * x[k] as f64;
                }
                let got = fast[r] as f64;
                let s = scalar[r] as f64;
                for (label, v) in [("融合", got), ("スカラー", s)] {
                    assert!(v.is_finite(), "{}: {label} の出力が非有限 {v:e}", ty.name());
                    let abs = (v - acc).abs();
                    let rel = if acc != 0.0 { abs / acc.abs() } else { 0.0 };
                    if rel > worst_rel {
                        worst_rel = rel;
                    }
                    assert!(
                        abs <= 1e-4 || rel <= 1e-5,
                        "{} 行 {r} (n_out={n_out}): {label} {v:e} / f64 {acc:e} (絶対 {abs:e} 相対 {rel:e})",
                        ty.name()
                    );
                }
            }
        }
    }
    // 全型が 1 回は通ったこと (行列が縮んで緑にならないように)。
    assert_eq!(fired.len(), TARGETS.len() * 2, "検査した (型, n_out) の数");
    // 融合カーネルを持つ型が実際に複数あったこと (AVX2 が無い環境では全型スカラー)。
    let fused_count = fired.iter().filter(|(_, l)| *l != "scalar").count();
    if q4k_fused_supported() {
        assert!(
            fused_count >= 8,
            "融合経路を通った (型, n_out) が少なすぎる: {fired:?}"
        );
    }
    // 相対誤差が「ほぼ一致」の範囲に収まっていること。
    assert!(worst_rel < 1e-5, "最大相対誤差 {worst_rel:e} が緩すぎる");
}
