//! task 2622: `kquant` の全 25 型に対する誤差上界・ビット一致決定性・
//! ブロック寸法・NaN/非正規スケール耐性の監査 (CPU のみ)。
//!
//! 見るのは 5 つ。
//!
//! 1. **ブロック寸法**: `(blck_size, type_size)` を ggml-common.h の `block_*` の
//!    値として独立に書き、全 25 型で突き合わせる。行 API は `n / blck_size` 個の
//!    ブロックを `type_size` 刻みで読むので、3 ブロックの行がブロック単体の
//!    連結とビット一致することまで固定する。
//!
//! 2. **ビット一致の決定性**: 同じバイト列を 2 回・3 回開いても同じビット列。
//!    呼び出し側バッファを NaN で汚しても同じ。型を交互に開いても同じ。
//!    4 スレッドで同時に開いても同じ (共有可変状態が無いことの検査)。
//!
//! 3. **誤差上界**: 単位スケール (d = 1) のブロックでは、f32 の出力が
//!    要素番号から引き直した f64 参照を f32 へ丸めた値と **ビット一致**する
//!    (誤差 0)。一般の有限スケールでは「絶対 1e-4 + 相対 1e-5」に収まり、
//!    かつ |y| が形式ごとの係数上限 (スケール x 最大コード) を超えない。
//!
//! 4. **NaN / inf スケール**: NaN を書いたスケールは全要素 NaN に伝播し、
//!    inf は有限値に化けない (panic もしない)。MXFP4 は E8M0 なので NaN が
//!    無く、e=0xff は 2^127 の有限スケール (llama.cpp と同じ)。
//!
//! 5. **非正規スケール**: f16 の最小非正規 (2^-24) でも有限のまま 0 に潰れず、
//!    負のゼロのスケールは符号付きゼロを出す。MXFP4 の e=0 (2^-128) は f32 の
//!    非正規数で、0 に flush されない。
//!
//! 数値の扱い: 監査であって最適化ではない。演算順・既定値は変えていない。
//! 唯一の本体変更は `dequant_row_into` / `dequant_block_into` の長さ検査を
//! `debug_assert!` から常時 `assert!` へ上げたこと (release で切り捨て入力が
//! 静かに通る fail-open の修正)。その契約もこのファイルで固定する。

use denno_engine::kquant::{
    self, dequant_block_into, dequant_row, dequant_row_into, GgmlType as T,
};
use denno_engine::kquant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL,
};
use denno_engine::quant_matrix::ALL_TYPES;

/// `kquant.rs` の `IQ1S_DELTA` と同じ値 (0.125)。参照側は f64 で組む。
const IQ1S_DELTA: f64 = 0.125;

// ---------------------------------------------------------------------------
// 基本ヘルパ
// ---------------------------------------------------------------------------

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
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

#[inline]
fn f16_at(x: &[u8], off: usize) -> f64 {
    f16_bits_to_f32(u16::from_le_bytes([x[off], x[off + 1]])) as f64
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
        (
            ((sc[j + 4] & 0x0f) | ((sc[j - 4] >> 6) << 4)) as f64,
            ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f64,
        )
    }
}

// ---------------------------------------------------------------------------
// 独立な f64 参照 (ブロック形式の定義から要素番号を引き直したもの)
// ---------------------------------------------------------------------------

fn dequant_ref64(ty: T, x: &[u8]) -> Vec<f64> {
    let n = ty.blck_size();
    let mut y = vec![0f64; n];
    match ty {
        T::F32 => y[0] = f32::from_le_bytes([x[0], x[1], x[2], x[3]]) as f64,
        T::F16 => y[0] = f16_at(x, 0),
        T::Bf16 => y[0] = f32::from_bits((u16_at(x, 0) as u32) << 16) as f64,

        // ---- 32 要素ブロック -------------------------------------------------
        T::Q2_0 => {
            let d = f16_at(x, 0);
            for i in 0..64 {
                let q = ((x[2 + i / 4] >> (2 * (i % 4))) & 3) as i32;
                y[i] = (q - 1) as f64 * d;
            }
        }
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
        T::Q4_1 => {
            let (d, m) = (f16_at(x, 0), f16_at(x, 2));
            for i in 0..32 {
                let q = if i < 16 {
                    x[4 + i] & 0x0f
                } else {
                    x[4 + i - 16] >> 4
                };
                y[i] = q as f64 * d + m;
            }
        }
        T::Q5_0 | T::Q5_1 => {
            let five = ty == T::Q5_0;
            let d = f16_at(x, 0);
            let m = if five { 0.0 } else { f16_at(x, 2) };
            let qh_off = if five { 2 } else { 4 };
            let qs_off = qh_off + 4;
            let qh = u32_at(x, qh_off);
            for i in 0..32 {
                let bit = ((qh >> i) & 1) as u8;
                let nib = (x[qs_off + i % 16] >> (4 * (i / 16))) & 0x0f;
                let q = (nib | (bit << 4)) as i32;
                y[i] = if five {
                    (q - 16) as f64 * d
                } else {
                    q as f64 * d + m
                };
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
                let nib = (x[2 + i % 16] >> (4 * (i / 16))) & 0x0f;
                y[i] = d * KVALUES_IQ4NL[nib as usize] as f64;
            }
        }

        // ---- K 系 (256 要素スーパーブロック) ---------------------------------
        T::Q2K => {
            let d = f16_at(x, 80);
            let dmin = f16_at(x, 82);
            for i in 0..256 {
                let chunk = i / 128; // 2 つの 128 要素半ブロック
                let j = (i % 128) / 32; // 4 つの 32 要素グループ
                let g = (i % 32) / 16; // 16 要素でスケールが切り替わる
                let l = i % 16;
                let sc = x[chunk * 8 + j * 2 + g];
                // qs は半ブロックあたり 32 バイト (16 要素 x 2)
                let qb = x[16 + chunk * 32 + g * 16 + l];
                let q = (qb >> (2 * j)) & 3;
                y[i] = d * (sc & 0x0f) as f64 * q as f64 - dmin * (sc >> 4) as f64;
            }
        }
        T::Q3K => {
            let d_all = f16_at(x, 108);
            let sc = &x[96..108]; // scales[12]
            for i in 0..256 {
                let chunk = i / 128;
                let j = (i % 128) / 32;
                let g = (i % 32) / 16;
                let l = i % 16;
                // 16 個の 6bit scale: 下位 4bit は sc[0..8] の 8 バイト
                // (i<8 は下ニブル / i>=8 は上ニブル)、上位 2bit は sc[8..12]
                // の 2bit x 4 段。
                let idx = chunk * 8 + j * 2 + g;
                let low = if idx < 8 {
                    sc[idx] & 0x0f
                } else {
                    sc[idx - 8] >> 4
                };
                let high2 = (sc[8 + idx % 4] >> (2 * (idx / 4))) & 3;
                let s = ((low | (high2 << 4)) as i8) as f64 - 32.0;
                let hbit = 1u8 << (4 * chunk + j);
                let qb = x[32 + chunk * 32 + g * 16 + l];
                let q = ((qb >> (2 * j)) & 3) as f64;
                let sub = if x[l + 16 * g] & hbit != 0 { 0.0 } else { 4.0 };
                y[i] = d_all * s * (q - sub);
            }
        }
        T::Q4K | T::Q5K => {
            let five = ty == T::Q5K;
            let (d, dmin) = (f16_at(x, 0), f16_at(x, 2));
            let sc = &x[4..16];
            let (qh_off, qs_off) = if five { (16usize, 48usize) } else { (0, 16) };
            for i in 0..256 {
                let j4 = i / 64; // 64 要素 x 4
                let sub = (i % 64) / 32; // 32 要素ごとに 1 つの scale/min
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
                let quad = (i % 128) / 32; // 32 要素 x 4 (ql/qh の使う場所が変わる)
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

        // ---- IQ 系 ------------------------------------------------------------
        T::IQ2Xxs => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let aux0 = u32_at(x, 2 + ib * 8);
                let aux1 = u32_at(x, 2 + ib * 8 + 4);
                let db = d * (0.5 + ((aux1 >> 28) as f64)) * 0.25;
                let gi = aux0.to_le_bytes()[l] as usize;
                let grid = IQ2XXS_GRID[gi].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                y[i] = db * grid[j] as f64 * sgn(signs, j);
            }
        }
        T::IQ2Xs => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let idx = u16_at(x, 2 + ib * 8 + 2 * l) as usize;
                let scb = x[66 + ib];
                let nib = if l < 2 { scb & 0x0f } else { scb >> 4 };
                let db = d * (0.5 + nib as f64) * 0.25;
                let grid = IQ2XS_GRID[idx & 511].to_le_bytes();
                let signs = KSIGNS_IQ2XS[idx >> 9];
                y[i] = db * grid[j] as f64 * sgn(signs, j);
            }
        }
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
        T::IQ3Xxs => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let aux = u32_at(x, 66 + ib * 4);
                let db = d * (0.5 + ((aux >> 28) as f64)) * 0.5;
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                // 8 要素 = 4bit グリッド 2 本 (前半 4 要素 / 後半 4 要素)
                let gi = x[2 + ib * 8 + 2 * l + j / 4] as usize;
                let grid = IQ3XXS_GRID[gi].to_le_bytes();
                y[i] = db * grid[j % 4] as f64 * sgn(signs, j);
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
        T::IQ1S => {
            let d = f16_at(x, 0);
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let qh = u16_at(x, 34 + 2 * ib);
                let dl = d * (2.0 * ((qh >> 12) & 7) as f64 + 1.0);
                let delta = if qh & 0x8000 != 0 {
                    -IQ1S_DELTA as f64
                } else {
                    IQ1S_DELTA as f64
                };
                let idx = (x[2 + ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                y[i] = dl * (grid[j] as i8 as f64 + delta);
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
        T::Iq1M => {
            let w = [u16_at(x, 48), u16_at(x, 50), u16_at(x, 52), u16_at(x, 54)];
            let d_bits =
                (w[0] >> 12) | ((w[1] >> 8) & 0x00f0) | ((w[2] >> 4) & 0x0f00) | (w[3] & 0xf000);
            let d = f16_bits_to_f32(d_bits) as f64;
            for i in 0..256 {
                let ib = i / 32;
                let l = (i % 32) / 8;
                let j = i % 8;
                let s = w[ib / 2];
                let shift = 6 * (ib % 2);
                let nib = (s >> (shift + 3 * (l / 2))) & 7;
                let dl = d * (2.0 * nib as f64 + 1.0);
                let hb = x[32 + 2 * ib + l / 2];
                let idx = (x[4 * ib + l] as usize)
                    | (((hb as usize) << (if l % 2 == 0 { 8 } else { 4 })) & 0x700);
                let delta = if hb & if l % 2 == 0 { 0x08 } else { 0x80 } != 0 {
                    -IQ1S_DELTA as f64
                } else {
                    IQ1S_DELTA as f64
                };
                let grid = IQ1S_GRID[idx].to_le_bytes();
                y[i] = dl * (grid[j] as i8 as f64 + delta);
            }
        }
        T::Tq1_0 => {
            const POW3: [u32; 5] = [1, 3, 9, 27, 81];
            let d = f16_at(x, 52);
            for i in 0..256 {
                // 先頭 32 バイト x 5 桁 -> 次の 16 バイト x 5 桁 -> qh 4 x 4 桁
                let (src, n) = if i < 160 {
                    (x[i % 32], i / 32)
                } else if i < 240 {
                    let k = i - 160;
                    (x[32 + k % 16], k / 16)
                } else {
                    let k = i - 240;
                    (x[48 + k % 4], k / 4)
                };
                let q = (src as u32 * POW3[n]) as u8;
                let xi = ((q as u16 * 3) >> 8) as i32;
                y[i] = (xi - 1) as f64 * d;
            }
        }

        // MXFP4: e(E8M0) + qs[16]。block 17 バイト、32 要素。
        T::Mxfp4 => {
            // スケールは f64 の exp2 で書き、本体 (ビット組み立て) とは別経路にする。
            let d = ((-128i32 + x[0] as i32) as f64).exp2();
            for i in 0..32 {
                let byte = x[1 + i % 16];
                let q = if i < 16 { byte & 0x0f } else { byte >> 4 };
                let v = KVALUES_FP4[q as usize] as f64;
                y[i] = v * d;
            }
        }
    }
    y
}

// ---------------------------------------------------------------------------
// 決定的な擬似乱数
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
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
}

// ---------------------------------------------------------------------------
// ブロックの組み立て
// ---------------------------------------------------------------------------

/// ブロック内で f16 スケール (またはアフィンの m) として扱われる位置。
///
/// Q4_1 / Q5_1 のオフセット 2 は d ではなく m だが、どちらも「スケール欄」なので
/// NaN / 非正規の検査対象に含める。
fn scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        T::F32 | T::F16 | T::Bf16 => &[],
        T::Q2K => &[80, 82],
        T::Q3K => &[108],
        T::Q4K | T::Q5K => &[0, 2],
        T::Q4_1 | T::Q5_1 => &[0, 2], // d とアフィンの m
        T::Q6K => &[208],
        T::Tq1_0 => &[52],
        // MXFP4 は E8M0 の 1 バイト (build_block が b[0] を書く)。
        // IQ1_M は d が scales[8] の上位ニブルに分散している。
        T::Mxfp4 | T::Iq1M => &[],
        _ => &[0],
    }
}

/// IQ1_M の d (f16 のビット) を scales[8] の上位ニブルへ 4 分割して書く。
fn write_iq1m_d(b: &mut [u8], bits: u16) {
    for w in 0..4 {
        let off = 48 + 2 * w;
        let cur = u16::from_le_bytes([b[off], b[off + 1]]);
        let v = (cur & 0x0fff) | (((bits >> (4 * w)) & 0xf) << 12);
        b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
}

/// 偶数 / 奇数バイトを交互に置き、スケール欄だけ `bits` にする。
/// MXFP4 は `bits` の上位バイトを E8M0 の指数として使う。
fn build_block(ty: T, bits: u16, even: u8, odd: u8) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts)
        .map(|k| if k % 2 == 0 { even } else { odd })
        .collect();
    for &off in scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
    }
    if ty == T::Mxfp4 {
        b[0] = (bits >> 8) as u8;
    }
    if ty == T::Iq1M {
        write_iq1m_d(&mut b, bits);
    }
    b
}

fn is_raw(ty: T) -> bool {
    matches!(ty, T::F32 | T::F16 | T::Bf16)
}

// ---------------------------------------------------------------------------
// 比較
// ---------------------------------------------------------------------------

/// f32 の出力を f64 参照と突き合わせ、比較した要素数を返す。
///
/// 参照が NaN -> 本体も NaN。参照が inf / f32 で溢れる -> 同じ符号の inf。
/// それ以外は絶対 1e-4 + 相対 1e-5。ゼロは符号まで比べる。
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

fn bits_equal(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: 要素数");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{ctx}[{i}]: ビット不一致");
    }
}

// ---------------------------------------------------------------------------
// 1. ブロック寸法 (ggml-common.h の block_* を独立に写した表)
// ---------------------------------------------------------------------------

const WANT_GEOMETRY: [(T, usize, usize); 25] = [
    (T::F32, 1, 4),
    (T::F16, 1, 2),
    (T::Q4_0, 32, 18),
    (T::Q4_1, 32, 20),
    (T::Q5_0, 32, 22),
    (T::Q5_1, 32, 24),
    (T::Q8_0, 32, 34),
    (T::Q2K, 256, 84),
    (T::Q3K, 256, 110),
    (T::Q4K, 256, 144),
    (T::Q5K, 256, 176),
    (T::Q6K, 256, 210),
    (T::IQ2Xxs, 256, 66),
    (T::IQ2Xs, 256, 74),
    (T::IQ3Xxs, 256, 98),
    (T::IQ1S, 256, 50),
    (T::IQ4Nl, 32, 18),
    (T::IQ3S, 256, 110),
    (T::IQ2S, 256, 82),
    (T::IQ4Xs, 256, 136),
    (T::Iq1M, 256, 56),
    (T::Bf16, 1, 2),
    (T::Tq1_0, 256, 54),
    (T::Mxfp4, 32, 17),
    (T::Q2_0, 64, 18),
];

#[test]
fn geometry_and_type_id_roundtrip_cover_all_types() {
    assert_eq!(
        WANT_GEOMETRY.len(),
        ALL_TYPES.len(),
        "寸法表と ALL_TYPES の型数"
    );
    for (ty, bs, ts) in WANT_GEOMETRY {
        assert!(ALL_TYPES.contains(&ty), "{} が ALL_TYPES に無い", ty.name());
        assert_eq!(ty.blck_size(), bs, "{}: blck_size", ty.name());
        assert_eq!(ty.type_size(), ts, "{}: type_size", ty.name());
        assert_eq!(T::from_id(ty.id()), Some(ty), "{}: id 往復", ty.name());
        assert!(
            kquant::dequant_supported(ty),
            "{}: デコード非対応",
            ty.name()
        );
        // 行バイト数は常に (n / blck_size) * type_size で割り切れる。
        for nblk in [1usize, 2, 3, 7] {
            assert_eq!(
                (nblk * ty.blck_size() / ty.blck_size()) * ty.type_size(),
                nblk * ty.type_size(),
                "{}: 行バイト数",
                ty.name()
            );
        }
    }
    // 表に重複が無いこと。
    for (i, (ty, _, _)) in WANT_GEOMETRY.iter().enumerate() {
        for (other, _, _) in WANT_GEOMETRY.iter().skip(i + 1) {
            assert_ne!(ty, other, "寸法表に重複");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 行 API のストライド (ブロック単体の連結とビット一致)
// ---------------------------------------------------------------------------

#[test]
fn multi_block_rows_are_concatenated_blocks_with_exact_stride() {
    let mut rng = Rng::new(0x2622_0001);
    let mut elems = 0usize;
    for &ty in ALL_TYPES {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for nblk in [1usize, 2, 3] {
            let mut bytes = vec![0u8; nblk * ts];
            for b in bytes.iter_mut() {
                *b = rng.byte();
            }
            for chunk in bytes.chunks_mut(ts) {
                // スケールは穏当な値 (d = 1, m = 1) に固定する。
                for &off in scale_offsets(ty) {
                    chunk[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                }
                if ty == T::Mxfp4 {
                    chunk[0] = 128; // 2^(128-128) = 1
                }
                if ty == T::Iq1M {
                    write_iq1m_d(chunk, 0x3c00);
                }
            }
            let row = dequant_row(ty, &bytes, nblk * bs);
            assert_eq!(row.len(), nblk * bs, "{}: 行長", ty.name());
            for b in 0..nblk {
                let one = dequant_row(ty, &bytes[b * ts..(b + 1) * ts], bs);
                bits_equal(
                    &row[b * bs..(b + 1) * bs],
                    &one,
                    &format!("{} / {} ブロック中 {b}", ty.name(), nblk),
                );
            }
            // 2 回目も同じ (ストライドが状態を持たない)。
            let again = dequant_row(ty, &bytes, nblk * bs);
            bits_equal(
                &row,
                &again,
                &format!("{} / {} ブロック再実行", ty.name(), nblk),
            );
            elems += row.len();
        }
    }
    assert!(elems >= 25 * 64, "比較した要素数が少なすぎる: {elems}");
}

// ---------------------------------------------------------------------------
// 3. 決定性 (再実行・汚れたバッファ・型の交互実行・スレッド)
// ---------------------------------------------------------------------------

const PATTERNS: [(u8, u8); 4] = [(0x00, 0x00), (0xa5, 0x5a), (0xff, 0xff), (0x5a, 0xa5)];

#[test]
fn repeated_dequant_is_bit_exact_with_dirty_buffers_and_interleaving() {
    let mut checked = 0usize;
    for &ty in ALL_TYPES {
        let bs = ty.blck_size();
        for &(even, odd) in &PATTERNS {
            let blk = build_block(ty, 0x3c00, even, odd);
            let first = dequant_row(ty, &blk, bs);
            // 2 回目・3 回目。
            for round in 1..3 {
                let again = dequant_row(ty, &blk, bs);
                bits_equal(
                    &first,
                    &again,
                    &format!("{} / {even:#04x}{odd:#04x} #{round}", ty.name()),
                );
            }
            // 呼び出し側バッファを NaN で汚してから書かせる。
            let mut dirty = vec![f32::from_bits(0x7fc0_1234); bs];
            dequant_row_into(ty, &blk, &mut dirty);
            bits_equal(&first, &dirty, &format!("{} / 汚れバッファ", ty.name()));
            // 1 ブロック API も同じ値。
            let mut blockwise = vec![0f32; bs];
            dequant_block_into(ty, &blk, &mut blockwise);
            bits_equal(&first, &blockwise, &format!("{} / ブロック API", ty.name()));
            checked += bs;
        }
    }
    // 型を交互に開いても前の型の状態が残らない。
    for (i, ty) in ALL_TYPES.iter().enumerate() {
        let other = ALL_TYPES[(i + 7) % ALL_TYPES.len()];
        let a = build_block(*ty, 0x3c00, 0xa5, 0x5a);
        let b = build_block(other, 0x3c00, 0x5a, 0xa5);
        let want_a = dequant_row(*ty, &a, ty.blck_size());
        let _ = dequant_row(other, &b, other.blck_size());
        let got_a = dequant_row(*ty, &a, ty.blck_size());
        bits_equal(&want_a, &got_a, &format!("{} / 交互実行", ty.name()));
    }
    assert!(checked >= 25 * 32 * PATTERNS.len());
}

/// 全型 x 全パターンを 4 スレッドで同時に開き、1 スレッドの結果と同じビット列か。
fn determinism_digest() -> u64 {
    let mut acc = 0u64;
    for &ty in ALL_TYPES {
        let bs = ty.blck_size();
        for &(even, odd) in &PATTERNS {
            let blk = build_block(ty, 0x3c00, even, odd);
            let out = dequant_row(ty, &blk, bs);
            for v in out {
                acc = acc.rotate_left(5).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (v.to_bits() as u64);
            }
        }
    }
    acc
}

#[test]
fn dequant_is_thread_deterministic() {
    let want = determinism_digest();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(s.spawn(|| {
                let mut d = 0u64;
                for _ in 0..16 {
                    d = determinism_digest();
                }
                d
            }));
        }
        for h in handles {
            assert_eq!(
                h.join().expect("スレッドが panic した"),
                want,
                "スレッド間で不一致"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// 4. 誤差上界
// ---------------------------------------------------------------------------

/// 単位スケール (d = 1) では f32 の出力が f64 参照を f32 へ丸めた値と
/// ビット一致する (丸め誤差 0)。全 25 型 x 4 パターン。
#[test]
fn unit_scale_output_is_bit_exact_against_f64_reference() {
    let mut elems = 0usize;
    for &ty in ALL_TYPES {
        if is_raw(ty) {
            continue; // 生 float は raw_float_types_pass_through が見る
        }
        let bs = ty.blck_size();
        for &(even, odd) in &PATTERNS {
            let blk = build_block(ty, 0x3c00, even, odd); // f16 1.0
            let want = dequant_ref64(ty, &blk);
            let got = dequant_row(ty, &blk, bs);
            for i in 0..bs {
                let w = want[i];
                assert!(
                    w.is_finite(),
                    "{} / {even:#04x}{odd:#04x}[{i}]: 単位スケールの参照が非有限 {w:e}",
                    ty.name()
                );
                assert_eq!(
                    got[i].to_bits(),
                    (w as f32).to_bits(),
                    "{} / {even:#04x}{odd:#04x}[{i}]: 本体 {got_val:e} / 参照 {w:e}",
                    ty.name(),
                    got_val = got[i]
                );
            }
            elems += bs;
        }
    }
    assert!(elems >= 22 * 64);
}

/// 形式ごとの最大係数 (|y| <= dmax * |d| + mmax * |dmin|)。
///
/// dmax は「スケール 1 のときに取り得る最大の |コード|」で、ブロック形式の
/// ビット幅から決まる。グリッド型はテーブルの最大絶対値を使う (表そのものは
/// kquant_iq_tables_audit_2472 が見ている)。
fn coeff_bound(ty: T) -> (f64, f64) {
    fn grid_max_u64(g: &[u64]) -> f64 {
        g.iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| (b as i8).unsigned_abs() as f64)
            .fold(0.0, f64::max)
    }
    fn grid_max_u32(g: &[u32]) -> f64 {
        g.iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| (b as i8).unsigned_abs() as f64)
            .fold(0.0, f64::max)
    }
    match ty {
        T::Q4_0 => (8.0, 0.0),  // (q - 8), q in 0..15
        T::Q4_1 => (15.0, 1.0), // q * d + m
        T::Q5_0 => (16.0, 0.0), // (q - 16), q in 0..31
        T::Q5_1 => (31.0, 1.0),
        T::Q8_0 => (128.0, 0.0),      // i8 の -128
        T::Q2_0 => (2.0, 0.0),        // (q - 1), q in 0..3
        T::IQ4Nl => (127.0, 0.0),     // kvalues_iq4nl の -127
        T::Q2K => (15.0 * 3.0, 15.0), // sc 15 x q 3 / dmin 15
        T::Q3K => (32.0 * 4.0, 0.0),  // s in -32..31, (q - sub) in -4..3
        T::Q4K => (63.0 * 15.0, 63.0),
        T::Q5K => (63.0 * 31.0, 63.0),
        T::Q6K => (128.0 * 32.0, 0.0), // s i8 x q in -32..31
        T::IQ2Xxs => ((0.5 + 15.0) * 0.25 * grid_max_u64(&IQ2XXS_GRID), 0.0),
        T::IQ2Xs => ((0.5 + 15.0) * 0.25 * grid_max_u64(&IQ2XS_GRID), 0.0),
        T::IQ2S => ((0.5 + 15.0) * 0.25 * grid_max_u64(&IQ2S_GRID), 0.0),
        T::IQ3Xxs => ((0.5 + 15.0) * 0.5 * grid_max_u32(&IQ3XXS_GRID), 0.0),
        T::IQ3S => ((1.0 + 2.0 * 15.0) * grid_max_u64(&IQ3S_GRID), 0.0),
        T::IQ1S => (15.0 * (1.0 + IQ1S_DELTA), 0.0),
        T::Iq1M => (15.0 * (1.0 + IQ1S_DELTA), 0.0),
        T::IQ4Xs => (32.0 * 127.0, 0.0), // (ls - 32) in -32..31 x kvalues
        T::Tq1_0 => (1.0, 0.0),          // (xi - 1) in -1..1
        T::Mxfp4 => (12.0, 0.0),         // kvalues_fp4 の 12
        T::F32 | T::F16 | T::Bf16 => (0.0, 0.0), // 呼ばれない
    }
}

/// ブロック内の (d, dmin または m) を f64 で読む。
fn scales_of(ty: T, b: &[u8]) -> (f64, f64) {
    match ty {
        T::Q2K => (f16_at(b, 80), f16_at(b, 82)),
        T::Q3K => (f16_at(b, 108), 0.0),
        T::Q4K | T::Q5K => (f16_at(b, 0), f16_at(b, 2)),
        T::Q4_1 | T::Q5_1 => (f16_at(b, 0), f16_at(b, 2)),
        T::Q6K => (f16_at(b, 208), 0.0),
        T::Tq1_0 => (f16_at(b, 52), 0.0),
        T::Mxfp4 => (2f64.powi(b[0] as i32 - 128), 0.0),
        T::Iq1M => {
            let w = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
            let bits =
                (w[0] >> 12) | ((w[1] >> 8) & 0x00f0) | ((w[2] >> 4) & 0x0f00) | (w[3] & 0xf000);
            (f16_bits_to_f32(bits) as f64, 0.0)
        }
        _ => (f16_at(b, 0), 0.0),
    }
}

#[test]
fn finite_scales_stay_within_format_error_bound() {
    let mut rng = Rng::new(0x2622_0002);
    let f16_scales = [0x2000u16, 0x3c00, 0x4000, 0xbc00, 0x1400];
    let mut blocks_checked = 0usize;
    for &ty in ALL_TYPES {
        if is_raw(ty) {
            continue;
        }
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let bits_list: Vec<u16> = if ty == T::Mxfp4 {
            // E8M0: e=128 -> 1.0, e=127 -> 0.5, e=129 -> 2.0, e=0 -> 2^-128
            vec![0x8000, 0x7f00, 0x8100, 0x0000]
        } else {
            f16_scales.to_vec()
        };
        let (dmax, mmax) = coeff_bound(ty);
        for &bits in &bits_list {
            for r in 0..8usize {
                let mut blk = vec![0u8; ts];
                for b in blk.iter_mut() {
                    *b = rng.byte();
                }
                for &off in scale_offsets(ty) {
                    blk[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
                if ty == T::Mxfp4 {
                    blk[0] = (bits >> 8) as u8;
                }
                if ty == T::Iq1M {
                    write_iq1m_d(&mut blk, bits);
                }
                check_parity(ty, &blk, &format!("{} / bits {bits:#06x} #{r}", ty.name()));
                let (d, m) = scales_of(ty, &blk);
                let bound = dmax * d.abs() + mmax * m.abs();
                let got = dequant_row(ty, &blk, bs);
                for (i, v) in got.iter().enumerate() {
                    let av = (*v as f64).abs();
                    assert!(
                        av <= bound * (1.0 + 1e-6) + 1e-45,
                        "{} / bits {bits:#06x} #{r}[{i}]: |y| {av:e} が上界 {bound:e} を超えた",
                        ty.name()
                    );
                }
                blocks_checked += 1;
            }
        }
    }
    // 21 型 x 5 スケール x 8 ブロック + MXFP4 の 4 スケール x 8 ブロック。
    assert_eq!(blocks_checked, 21 * 5 * 8 + 4 * 8, "検査したブロック数");
}

// ---------------------------------------------------------------------------
// 5. NaN / inf スケール
// ---------------------------------------------------------------------------

/// NaN を書いたスケールは全要素 NaN に伝播する。
#[test]
fn nan_scale_propagates_to_every_element() {
    let mut checked = 0usize;
    for &ty in ALL_TYPES {
        if is_raw(ty) || ty == T::Mxfp4 {
            continue; // 生 float はスケール無し / E8M0 に NaN は無い
        }
        let blk = build_block(ty, 0x7e00, 0x5a, 0xa5); // f16 の quiet NaN
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_nan(),
                "{}[{i}]: NaN スケールが {v:e} になった",
                ty.name()
            );
        }
        let again = dequant_row(ty, &blk, ty.blck_size());
        bits_equal(&out, &again, &format!("{} / NaN スケール", ty.name()));
        checked += 1;
    }
    assert_eq!(checked, 21, "NaN スケールを見た型数");
}

/// inf スケールは非有限にしかならない (有限値へ丸まらない)。panic もしない。
#[test]
fn inf_scale_never_yields_finite_values() {
    let mut checked = 0usize;
    for &ty in ALL_TYPES {
        if is_raw(ty) || ty == T::Mxfp4 {
            continue;
        }
        let blk = build_block(ty, 0x7c00, 0x5a, 0xa5); // f16 の +inf
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                !v.is_finite(),
                "{}[{i}]: inf スケールが有限 {v:e} になった",
                ty.name()
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 21);
}

/// MXFP4 の E8M0 は NaN を持たない。e=0xff は 2^127 の有限スケールで、
/// 係数 12 を掛けた要素だけが f32 の上限を超えて inf になる (llama.cpp と同じ)。
#[test]
fn mxfp4_e8m0_overflow_is_inf_and_zero_stays_zero() {
    let mut blk = vec![0u8; T::Mxfp4.type_size()];
    blk[0] = 0xff; // 2^127
    for j in 0..16 {
        // 低ニブル = j (要素 j)、高ニブル = 15 - j (要素 16 + j)
        blk[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let out = dequant_row(T::Mxfp4, &blk, 32);
    assert_eq!(out[0].to_bits(), 0f32.to_bits(), "コード 0 は 0 のまま");
    assert!(
        out[7].is_infinite() && !out[7].is_sign_negative(),
        "コード 12 x 2^127 は +inf (実際 {})",
        out[7]
    );
    // e=0 (2^-128) は f32 の非正規数。コード 1 は 0 に flush されない。
    blk[0] = 0;
    blk[1] = 1; // 要素 0 = コード 1
    let out = dequant_row(T::Mxfp4, &blk, 32);
    assert_eq!(out[0], (2f32).powi(-128), "2^-128 の非正規");
    assert!(
        out[0].is_subnormal() && out[0] != 0.0,
        "非正規が 0 に潰れた"
    );
}

// ---------------------------------------------------------------------------
// 6. 非正規スケールと負のゼロ
// ---------------------------------------------------------------------------

#[test]
fn subnormal_scale_stays_finite_nonzero_and_deterministic() {
    let mut checked = 0usize;
    for &ty in ALL_TYPES {
        if is_raw(ty) || ty == T::Mxfp4 {
            continue;
        }
        let blk = build_block(ty, 0x0001, 0xa5, 0x5a); // f16 の最小非正規 2^-24
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{}[{i}]: 非正規スケールで非有限 {v:e}",
                ty.name()
            );
        }
        assert!(
            out.iter().any(|v| *v != 0.0),
            "{}: 非正規スケールの出力が全部 0 (flush された)",
            ty.name()
        );
        let again = dequant_row(ty, &blk, ty.blck_size());
        bits_equal(&out, &again, &format!("{} / 非正規スケール", ty.name()));
        check_parity(ty, &blk, &format!("{} / 非正規スケール", ty.name()));
        checked += 1;
    }
    assert_eq!(checked, 21);
}

#[test]
fn negative_zero_scale_yields_signed_zeros() {
    let mut neg = 0usize;
    for &ty in ALL_TYPES {
        if is_raw(ty) || ty == T::Mxfp4 {
            continue;
        }
        let blk = build_block(ty, 0x8000, 0x5a, 0xa5); // f16 の -0.0
        check_parity(ty, &blk, &format!("{} / -0 スケール", ty.name()));
        let out = dequant_row(ty, &blk, ty.blck_size());
        for (i, v) in out.iter().enumerate() {
            assert!(
                *v == 0.0,
                "{}[{i}]: -0 スケールが非ゼロ {v:e} になった",
                ty.name()
            );
            if v.is_sign_negative() {
                neg += 1;
            }
        }
    }
    assert!(neg > 0, "-0.0 が 1 つも出ていない (検査が退化している)");
}

// ---------------------------------------------------------------------------
// 7. 長さ契約 (release でも fail-open しない)
// ---------------------------------------------------------------------------

/// 短い / 端数 / 余分なブロック列は panic する (release ビルドでも)。
///
/// 旧実装は `debug_assert_eq!` だけだったので、release では `chunks_exact` が
/// 端数を捨てて「残り 0 の行」を成功扱いで返していた。ここはその契約を固定する。
#[test]
fn wrong_sized_inputs_panic_instead_of_silently_truncating() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    // panic メッセージを抑える (この検査だけで最大 100 回 panic させるため)。
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| std::panic::set_hook(Box::new(|_| {})));

    let mut checked = 0usize;
    for &ty in ALL_TYPES {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let mut out = vec![0f32; bs];

        // 1 ブロックより 1 バイト短い。
        let short = vec![0u8; ts - 1];
        let r = catch_unwind(AssertUnwindSafe(|| dequant_row_into(ty, &short, &mut out)));
        assert!(r.is_err(), "{}: 短い入力が panic しない", ty.name());

        // 余分なバイト。
        let long = vec![0u8; ts + 1];
        let r = catch_unwind(AssertUnwindSafe(|| dequant_row_into(ty, &long, &mut out)));
        assert!(r.is_err(), "{}: 余分な入力が panic しない", ty.name());

        // 要素数がブロック長の倍数でない。
        if bs > 1 {
            let full = vec![0u8; ts];
            let mut odd_out = vec![0f32; bs - 1];
            let r = catch_unwind(AssertUnwindSafe(|| {
                dequant_row_into(ty, &full, &mut odd_out)
            }));
            assert!(r.is_err(), "{}: 端数の要素数が panic しない", ty.name());
        }

        // ブロック API。
        let r = catch_unwind(AssertUnwindSafe(|| {
            dequant_block_into(ty, &short, &mut out)
        }));
        assert!(
            r.is_err(),
            "{}: ブロック API の短い入力が panic しない",
            ty.name()
        );
        checked += 1;
    }
    assert_eq!(checked, ALL_TYPES.len());
}

// ---------------------------------------------------------------------------
// 8. 生 float 型 (F32 / F16 / BF16) はビットをそのまま写す
// ---------------------------------------------------------------------------

#[test]
fn raw_float_types_pass_through_bits() {
    for bits in [
        0x0000_0000u32,
        0x8000_0000, // -0.0
        0x0000_0001, // 最小非正規
        0x007f_ffff, // 最大非正規
        0x3f80_0000, // 1.0
        0x7f7f_ffff, // 最大有限
        0xff80_0000, // -inf
        0x7fc0_1234, // NaN (payload 付き)
    ] {
        let raw = bits.to_le_bytes();
        let out = dequant_row(T::F32, &raw, 1);
        assert_eq!(out[0].to_bits(), bits, "F32 {bits:#010x}");
        check_parity(T::F32, &raw, &format!("F32 {bits:#010x}"));
    }
    // F16: 0 / -0 / 最小非正規 / 1 / 65504 / +inf / -inf / NaN
    for bits in [
        0x0000u16, 0x8000, 0x0001, 0x3c00, 0x7bff, 0x7c00, 0xfc00, 0x7e00,
    ] {
        let raw = bits.to_le_bytes();
        let out = dequant_row(T::F16, &raw, 1);
        assert_eq!(
            out[0].to_bits(),
            f16_bits_to_f32(bits).to_bits(),
            "F16 {bits:#06x}"
        );
    }
    // BF16 は f32 の上位 16bit。
    for bits in [0x0000u16, 0x8000, 0x0001, 0x3f80, 0x7f7f, 0x7f80, 0xff80] {
        let raw = bits.to_le_bytes();
        let out = dequant_row(T::Bf16, &raw, 1);
        assert_eq!(
            out[0].to_bits(),
            f32::from_bits((bits as u32) << 16).to_bits(),
            "BF16 {bits:#06x}"
        );
    }
    // 行長は要素数 (bs = 1) と一致する。
    let raw = vec![0u8; 12];
    assert_eq!(dequant_row(T::F32, &raw, 3).len(), 3);
}
