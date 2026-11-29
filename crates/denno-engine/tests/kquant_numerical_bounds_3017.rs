//! task 3017: K-Quant (Q2_K / Q3_K / Q4_K / Q5_K / Q6_K) の
//! dequant と vec_dot の数値境界監査 (CPU のみ)。
//!
//! 見るのは 4 つ。
//!
//! 1. **f64 参照との一致**: ブロック形式の定義から要素番号でバイト位置を
//!    引き直して書いた独立な f64 参照 ([`dequant_ref64`]) と
//!    `kquant::dequant_row` を突き合わせる。クレート内の `kquant::refdev` は
//!    `#[cfg(test)]` なので統合テストからは見えず、ここでは別に書く。
//!    許容は AGENTS.md の方針 (絶対 1e-4 + 相対 1e-5)。ゼロは符号まで比べる。
//!    NaN / inf は「参照と同じ種類の非有限」であることを要求する。
//!
//! 2. **境界ブロック**: 全ゼロ / 全 0xFF / f16 最大 / 負のゼロ / f16 最小非正規 /
//!    NaN スケール / inf スケール / データ全 0xFF / 交互パターンで panic せず、
//!    NaN の伝播が「スケールが NaN なら全要素 NaN」に収まること。
//!
//! 3. **NaN の無いスケール**: スケール欄を有限の f16 値だけから選んだ乱数ブロックで、
//!    出力が 1 要素も NaN / inf にならないこと (Q2_K / Q3_K は d・dmin が f16、
//!    スケールは整数なので常に有限)。
//!
//! 4. **vec_dot**: `moe_expert::expert_gemv_any` (融合カーネルへ振り分ける入口) と
//!    `expert_gemv_scalar` (dequant + 逐次加算)、f64 内積の 3 つを突き合わせる。
//!    さらに one-hot の x で「融合カーネルの dequant が `kquant::dequant_row` と
//!    `to_bits()` 一致する」ことを型ごとに全 256 要素で確かめる。どのカーネルが
//!    実際に走ったかは `exp_kprof::ty_kernel` のカウンタで数える (緑 = 分岐が
//!    発火した、ではないので、Q4_K/Q5_K/Q6_K は融合カーネルの発火を明示的に要求し、
//!    Q2_K/Q3_K はスカラー経路の発火を要求する)。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えていない。

use denno_engine::kquant::{
    self, dequant_block_into, dequant_row, dequant_row_into, GgmlType as T,
};
use denno_engine::model::exp_kprof;
use denno_engine::model::moe_expert::{
    expert_gemv_any, expert_gemv_scalar, q4_deterministic_enabled, q4k_fused_supported,
    q5k_fast_enabled, q6k_fast_enabled,
};

/// 監査対象の 5 型 (task 3017 の Scope)。
const TARGETS: [T; 5] = [T::Q2K, T::Q3K, T::Q4K, T::Q5K, T::Q6K];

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
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(out)
}

/// q4_K / q5_K の 6bit scale / min をビット配置から引き直した版。
/// `sc` は scales[12]。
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

/// q3_K の 6bit スケール `is` (0..16) を scales[12] のビット配置から引き直す。
///
/// 12 バイト = 16 個の 6bit 値。下位 4bit は先頭 8 バイトに 2 個ずつ、
/// 上位 2bit は後ろ 4 バイトに 4 個ずつ入る。ggml の `dequantize_row_q3_K` が
/// 行う `aux` の詰め替えを、要素番号の側から書き直したもの。
fn q3k_scale6(x: &[u8], is: usize) -> i32 {
    let sc = &x[96..108];
    let group = is / 4; // 0..3 (aux[group])
    let k = is % 4; // aux[group] の何バイト目か
                    // aux[0] / aux[1] は先頭 8 バイトの下位 4bit、aux[2] / aux[3] は上位 4bit。
    let src = if group % 2 == 0 { sc[k] } else { sc[4 + k] };
    let lo = if group < 2 { src & 0x0f } else { src >> 4 };
    let hi = (sc[8 + k] >> (2 * group)) & 0x03;
    (lo as i32) | ((hi as i32) << 4)
}

/// 1 ブロックを f64 で復元する独立参照 (索引は要素番号から引き直す)。
///
/// 演算の結合順は本体に合わせる (`d * sc * q` は `(d*sc)*q`、Q2_K/Q4_K/Q5_K の
/// 最小値項は `(dmin*m)` を先に作る)。0 * inf の符号や NaN の出方が変わるため、
/// ここを崩すと非有限の比較が意味を失う。
fn dequant_ref64(ty: T, x: &[u8]) -> Vec<f64> {
    let n = ty.blck_size();
    let mut y = vec![0f64; n];
    match ty {
        // scales[16] + qs[64] + d + dmin
        T::Q2K => {
            let d = f16_at(x, 80);
            let dmin = f16_at(x, 82);
            for i in 0..256 {
                let n128 = i / 128;
                let within = i % 128;
                // 128 要素ごとに scales 8 個。16 要素 (within/16) で切り替わる。
                let sc = x[n128 * 8 + within / 16];
                let dl = d * (sc & 0x0f) as f64;
                let ml = dmin * (sc >> 4) as f64;
                // qs は 128 要素あたり 32 バイト。要素は (バイト, 2bit 面) で決まる:
                // 32 要素の面 j = within/32 が shift 2j、バイトは within%32。
                let qb = x[16 + n128 * 32 + within % 32];
                let q = ((qb >> (2 * (within / 32))) & 3) as f64;
                y[i] = dl * q - ml;
            }
        }
        // hmask[32] + qs[64] + scales[12] + d
        T::Q3K => {
            let d = f16_at(x, 108);
            for i in 0..256 {
                let n128 = i / 128;
                let within = i % 128;
                let is = n128 * 8 + within / 16;
                let dl = d * (q3k_scale6(x, is) as f64 - 32.0);
                let qb = x[32 + n128 * 32 + within % 32];
                let q = ((qb >> (2 * (within / 32))) & 3) as i32;
                // hmask のビットは 4 面 (within/32) ごとに 1,2,4,8。2 つ目の 128 要素は
                // m が 16,32,64,128 へ進む (本体の `m` は n ループで戻さない)。
                let hb = x[within % 32] & (1 << (4 * n128 + within / 32));
                let v = q - if hb != 0 { 0 } else { 4 };
                y[i] = dl * v as f64;
            }
        }
        // d + dmin + scales[12] + qs[128]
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
                    // 5 ビット目は qh[l] の bit (2*j4 + sub)。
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
        // ql[128] + qh[64] + scales i8[16] + d
        T::Q6K => {
            let d = f16_at(x, 208);
            for i in 0..256 {
                let chunk = i / 128; // 128 要素ごとに ql 64B / qh 32B / sc 8B
                let quad = (i % 128) / 32; // 32 要素の面 (0..3)
                let l = i % 32;
                let is = l / 16; // 16 要素ごとにスケールが切り替わる
                let ql = x[chunk * 64 + if quad % 2 == 1 { 32 } else { 0 } + l];
                let qh = x[128 + chunk * 32 + l];
                let nib = if quad < 2 { ql & 0x0f } else { ql >> 4 };
                let hi = (qh >> (2 * quad)) & 3;
                let q = (nib as i32 | ((hi as i32) << 4)) - 32;
                let s = x[192 + chunk * 8 + quad * 2 + is] as i8 as f64;
                y[i] = d * s * q as f64;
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
/// - 参照が有限でも f32 の最大を超える -> 本体は同じ符号の inf。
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

#[derive(Clone, Copy)]
enum Scale {
    /// f16 のビットをスケール欄に書く。
    F16(u16),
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

/// ブロック内で f16 スケールとして扱われるフィールドの位置。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        // Q2_K は d と dmin の 2 本。
        T::Q2K => &[80, 82],
        // Q3_K は d だけ (scales は 6bit の整数)。
        T::Q3K => &[108],
        T::Q4K | T::Q5K => &[0, 2],
        T::Q6K => &[208],
        _ => panic!("対象外の型: {ty:?}"),
    }
}

fn build_block(ty: T, case: &Case) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts)
        .map(|k| if k % 2 == 0 { case.even } else { case.odd })
        .collect();
    if let Scale::F16(bits) = case.scale {
        for &off in f16_scale_offsets(ty) {
            b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    b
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

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[(self.next_u64() % items.len() as u64) as usize]
    }
}

// ---------------------------------------------------------------------------
// 1. 型の寸法と行 API の一貫性
// ---------------------------------------------------------------------------

#[test]
fn target_types_are_supported_and_geometry_matches_layout() {
    // (blck_size, type_size) は ggml-common.h の block_* と同じ値。
    let want: [(T, usize, usize); 5] = [
        (T::Q2K, 256, 84),
        (T::Q3K, 256, 110),
        (T::Q4K, 256, 144),
        (T::Q5K, 256, 176),
        (T::Q6K, 256, 210),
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
    let mut rng = Rng::new(0x3017_0001);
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
            for &off in f16_scale_offsets(ty) {
                chunk[off..off + 2].copy_from_slice(&0x2000u16.to_le_bytes());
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
    assert_eq!(compared, TARGETS.len() * 3 * 256);
}

// ---------------------------------------------------------------------------
// 2. 境界ブロックの f64 パリティ
// ---------------------------------------------------------------------------

#[test]
fn edge_blocks_match_f64_reference_for_every_target_type() {
    let mut blocks = 0usize;
    let mut elems = 0usize;
    for ty in TARGETS {
        for case in F16_CASES.iter() {
            let blk = build_block(ty, case);
            assert_eq!(blk.len(), ty.type_size(), "{}: ブロック長", ty.name());
            elems += check_parity(ty, &blk, &format!("{} / {}", ty.name(), case.name));
            blocks += 1;
        }
    }
    assert_eq!(blocks, TARGETS.len() * F16_CASES.len());
    assert_eq!(elems, blocks * 256);
}

/// 全ゼロブロックは全型でゼロになる (スケールもデータも 0)。
///
/// 符号は +0.0 とは限らない (最小値項のある型は `0*0 - 0*0` の符号で変わり得る)
/// ので、ここではゼロであることだけを見て、符号は [`check_parity`] が固定する。
#[test]
fn all_zero_block_is_zero() {
    for ty in TARGETS {
        let blk = build_block(ty, &F16_CASES[0]);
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
    }
}

/// NaN スケールは全要素 NaN に伝播する (有限値に化けない)。
/// 全 0xFF (f16 スケール欄が NaN) も同じ。
#[test]
fn nan_scale_propagates_to_every_element() {
    for ty in TARGETS {
        for name in ["nan_scale", "all_ff_raw"] {
            let case = F16_CASES
                .iter()
                .find(|c| c.name == name)
                .expect("NaN スケールのケース");
            let blk = build_block(ty, case);
            let out = dequant_row(ty, &blk, ty.blck_size());
            for (i, v) in out.iter().enumerate() {
                assert!(
                    v.is_nan(),
                    "{} / {name}[{i}]: NaN スケールが {v:e} になった",
                    ty.name()
                );
            }
        }
    }
}

/// inf スケールは非有限にしかならない (有限値へ丸まらない)。panic もしない。
#[test]
fn inf_scale_never_yields_finite_values() {
    for ty in TARGETS {
        let case = F16_CASES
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
        let case = F16_CASES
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
        // 2^-24 は f32 の正規数の下限よりはるかに大きいので、係数が 1 以上なら
        // 0 に潰れない。潰れていないことを確かめる。
        assert!(
            out.iter().any(|v| *v != 0.0),
            "{}: 非正規スケールの出力が全部 0",
            ty.name()
        );
    }
}

// ---------------------------------------------------------------------------
// 3. NaN の無いスケール (乱数)
// ---------------------------------------------------------------------------

/// 有限の f16 ビット列 (0 / 最小非正規 / 2^-62 級 / 2^-8 / 1 / 2 / f16 最大 / 負のゼロ)。
const FINITE_SCALE_BITS: [u16; 8] = [
    0x0000, 0x0001, 0x0400, 0x1c00, 0x3c00, 0x4000, 0x7bff, 0x8000,
];

/// スケール欄を有限値だけにした乱数ブロックは 1 要素も NaN / inf を出さず、
/// f64 参照と一致する。
#[test]
fn finite_scales_never_produce_nan_or_inf() {
    let mut rng = Rng::new(0x3017_0002);
    let rounds = 32usize;
    let mut elems = 0usize;
    for ty in TARGETS {
        let ts = ty.type_size();
        for r in 0..rounds {
            let mut blk = vec![0u8; ts];
            for b in blk.iter_mut() {
                *b = rng.byte();
            }
            for &off in f16_scale_offsets(ty) {
                let bits = rng.pick(&FINITE_SCALE_BITS);
                blk[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let ctx = format!("{} / finite#{r}", ty.name());
            let out = dequant_row(ty, &blk, ty.blck_size());
            for (i, v) in out.iter().enumerate() {
                assert!(v.is_finite(), "{ctx}[{i}]: 有限スケールなのに非有限 {v:e}");
            }
            elems += check_parity(ty, &blk, &ctx);
        }
    }
    assert_eq!(elems, TARGETS.len() * rounds * 256);
}

/// 全バイト乱数 (スケールも乱数) でも参照と一致する。f16 の NaN は NaN として、
/// inf は inf として出る (check_parity が種類と符号を見る)。
#[test]
fn random_bit_patterns_match_f64_reference() {
    let mut rng = Rng::new(0x3017_0003);
    let rounds = 32usize;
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
    assert_eq!(elems, TARGETS.len() * rounds * 256);
}

// ---------------------------------------------------------------------------
// 4. 交互符号と手計算の固定値
// ---------------------------------------------------------------------------

/// 符号が交互に振れるように組んだブロック。両符号が出て、符号の反転が
/// 8 回以上あること (境界値だけの監査で符号経路が痩せないようにする)。
fn alternating_sign_block(ty: T) -> Vec<u8> {
    let mut b = vec![0u8; ty.type_size()];
    match ty {
        // d = 1 / dmin = 1 / scale = 1 / min = 2 / q = 0,3,0,3 -> -2,+1,-2,+1
        T::Q2K => {
            b[80..82].copy_from_slice(&0x3c00u16.to_le_bytes());
            b[82..84].copy_from_slice(&0x3c00u16.to_le_bytes());
            for s in b[0..16].iter_mut() {
                *s = 0x21;
            }
            for (i, q) in b[16..80].iter_mut().enumerate() {
                // バイトごとに q の 4 面すべてを 0 と 3 で交互にする
                // (面は 32 要素ごとに切り替わるが、バイト番号の偶奇は要素番号の
                //  偶奇と一致するので、どの面でも要素ごとに符号が振れる)。
                *q = if i % 2 == 0 { 0x00 } else { 0xff };
            }
        }
        // d = 1 / scale6 = 33 (係数 1) / q = 3 / hmask の bit0 を 0,1,0,1 -> -1,+3
        T::Q3K => {
            b[108..110].copy_from_slice(&0x3c00u16.to_le_bytes());
            for h in b[0..32].iter_mut().enumerate() {
                *h.1 = if h.0 % 2 == 0 { 0xaa } else { 0x55 };
            }
            for q in b[32..96].iter_mut() {
                *q = 0xff;
            }
            for s in b[96..100].iter_mut() {
                *s = 0x11;
            }
            for s in b[100..104].iter_mut() {
                *s = 0x11;
            }
            for s in b[104..108].iter_mut() {
                *s = 0xaa;
            }
        }
        // d = dmin = 1 / scale = 1 / min = 2 / 低ニブルの q = 0,3,0,3 -> -2,+1
        T::Q4K | T::Q5K => {
            b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
            for s in b[4..8].iter_mut() {
                *s = 1; // scale
            }
            for s in b[8..12].iter_mut() {
                *s = 2; // min
            }
            let qs = if ty == T::Q5K { 48 } else { 16 };
            for q in b[qs..qs + 32].iter_mut().enumerate() {
                *q.1 = if q.0 % 2 == 0 { 0x00 } else { 0x03 };
            }
        }
        // d = 1 / q = 33 (ql ニブル 1) / scales を +1,-1 交互 (16 要素ごと) -> ±31
        T::Q6K => {
            b[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
            for q in b[0..128].iter_mut() {
                *q = 0x11;
            }
            for (i, s) in b[192..208].iter_mut().enumerate() {
                *s = if i % 2 == 0 { 1 } else { 0xff };
            }
        }
        _ => panic!("対象外の型: {ty:?}"),
    }
    b
}

#[test]
fn alternating_sign_blocks_flip_sign() {
    for ty in TARGETS {
        let blk = alternating_sign_block(ty);
        check_parity(ty, &blk, &format!("{} / alternating", ty.name()));
        let out = dequant_row(ty, &blk, ty.blck_size());
        let mut pos = 0usize;
        let mut neg = 0usize;
        let mut flips = 0usize;
        let mut prev = 0i8;
        for &v in out.iter() {
            let s = if v > 0.0 {
                pos += 1;
                1i8
            } else if v < 0.0 {
                neg += 1;
                -1i8
            } else {
                continue;
            };
            if prev != 0 && s != prev {
                flips += 1;
            }
            prev = s;
        }
        assert!(
            pos > 0 && neg > 0,
            "{}: 両符号が出ていない (正 {pos} / 負 {neg})",
            ty.name()
        );
        assert!(
            flips >= 8,
            "{}: 符号の反転が {flips} 回しかない (交互ブロックの組み方が変わった)",
            ty.name()
        );
    }
}

/// 手計算の固定値 (参照実装と独立なアンカー)。Q2_K / Q3_K はこの監査で
/// 初めて境界を固定する型なので、ビット配置から手で値を書く。
#[test]
fn hand_computed_goldens() {
    // Q2_K: d = 1 / dmin = 1 / scale = 1 / min = 2 / qs のバイトを 0x00 と 0xFF で
    // 交互に (q は 0 と 3)。y = 1*1*q - 1*2 = q - 2。
    let blk = alternating_sign_block(T::Q2K);
    let out = dequant_row(T::Q2K, &blk, 256);
    for i in 0..256 {
        let want = if i % 2 == 0 { -2.0 } else { 1.0 };
        assert_eq!(out[i], want, "Q2_K 要素 {i}");
    }

    // Q3_K: d = 1 / scale6 = 33 (係数 1) / q = 3。
    // hmask 全ビット 1 なら v = q = 3、全ビット 0 なら v = q - 4 = -1。
    let mut blk = vec![0u8; T::Q3K.type_size()];
    blk[108..110].copy_from_slice(&0x3c00u16.to_le_bytes());
    for q in blk[32..96].iter_mut() {
        *q = 0xff;
    }
    for s in blk[96..100].iter_mut() {
        *s = 0x11;
    }
    for s in blk[100..104].iter_mut() {
        *s = 0x11;
    }
    for s in blk[104..108].iter_mut() {
        *s = 0xaa;
    }
    for h in blk[0..32].iter_mut() {
        *h = 0xff;
    }
    let out = dequant_row(T::Q3K, &blk, 256);
    assert!(out.iter().all(|v| *v == 3.0), "Q3_K: hmask 全 1 は 3");
    for h in blk[0..32].iter_mut() {
        *h = 0x00;
    }
    let out = dequant_row(T::Q3K, &blk, 256);
    assert!(out.iter().all(|v| *v == -1.0), "Q3_K: hmask 全 0 は -1");

    // Q5_K: d = 1 / dmin = 0 / scale = 1 / min = 0 / ql の両ニブル 15 / qh = 0xFF。
    // q = 15 + 16 = 31 (5 ビット目が全部立つ)。
    let mut blk = vec![0u8; T::Q5K.type_size()];
    blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for s in blk[4..8].iter_mut() {
        *s = 1;
    }
    // j = 4..7 の scale は scales[8..12] の下位 4bit (上位 2bit は scales[0..4] の上位)。
    for s in blk[12..16].iter_mut() {
        *s = 1;
    }
    for q in blk[16..48].iter_mut() {
        *q = 0xff; // qh: 5 ビット目を全グループで立てる
    }
    for q in blk[48..].iter_mut() {
        *q = 0xff; // qs の両ニブル 15
    }
    let out = dequant_row(T::Q5K, &blk, 256);
    assert!(out.iter().all(|v| *v == 31.0), "Q5_K: q = 15 + 16 は 31");
    // qh を 0 にすると 15。
    for q in blk[16..48].iter_mut() {
        *q = 0x00;
    }
    let out = dequant_row(T::Q5K, &blk, 256);
    assert!(out.iter().all(|v| *v == 15.0), "Q5_K: qh = 0 は 15");

    // Q6_K: d = 1 / スケール全 1 / ql のニブル 15 / qh 全ビット -> q = 15 + 48 = 63。
    // y = 63 - 32 = 31。
    let mut blk = vec![0u8; T::Q6K.type_size()];
    blk[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
    for q in blk[0..128].iter_mut() {
        *q = 0xff;
    }
    for q in blk[128..192].iter_mut() {
        *q = 0xff;
    }
    for s in blk[192..208].iter_mut() {
        *s = 1;
    }
    let out = dequant_row(T::Q6K, &blk, 256);
    assert!(out.iter().all(|v| *v == 31.0), "Q6_K: q = 63 は 31");
    // qh を 0 にすると q = 15 -> -17。
    for q in blk[128..192].iter_mut() {
        *q = 0x00;
    }
    let out = dequant_row(T::Q6K, &blk, 256);
    assert!(out.iter().all(|v| *v == -17.0), "Q6_K: qh = 0 は -17");
}

// ---------------------------------------------------------------------------
// 5. vec_dot: one-hot での dequant 一致と、スカラー / 融合 / f64 の一致
// ---------------------------------------------------------------------------

/// 1 expert ぶんの重み (n_out 行) を乱数で埋め、スケールだけ穏当な値に固定する。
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
            T::Q2K => {
                chunk[80..82].copy_from_slice(&0x2000u16.to_le_bytes()); // d = 2^-7
                chunk[82..84].copy_from_slice(&0x1c00u16.to_le_bytes()); // dmin = 2^-8
            }
            T::Q3K => chunk[108..110].copy_from_slice(&0x2000u16.to_le_bytes()),
            T::Q4K | T::Q5K => {
                chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
                chunk[2..4].copy_from_slice(&0x1c00u16.to_le_bytes());
            }
            T::Q6K => chunk[208..210].copy_from_slice(&0x1400u16.to_le_bytes()), // 2^-10
            _ => panic!("対象外の型: {ty:?}"),
        }
    }
    blocks
}

/// one-hot の x で `expert_gemv_any` の出力 1 要素が `dequant_row` の同じ要素と
/// `to_bits()` 一致すること (融合カーネルの dequant 経路の監査)。
///
/// 融合カーネルは「q を整数のまま積み、`x` を FMA」するので、x が one-hot なら
/// 積は `w * 1.0`、残りは 0 の加算になり、dequant と同じ f32 演算列になる
/// (Q6_K は `(q-32) * (d*sc)`、Q4_K/Q5_K は `(d*sc)*q - dmin*m`)。ここが崩れたら
/// カーネルの dequant が変わっている。
///
/// `#[test]` にしないのは、このファイルで GEMV を呼ぶテストを 1 本にまとめるため
/// (下の [`gemv_kernels_match_dequant_and_f64_dot`] が `DENNO_EXP_KPROF` を立てる
/// 前に別テストが GEMV を呼ぶと、`exp_kprof::on()` の `OnceLock` が false で
/// 固定されてカウンタが動かない)。
fn one_hot_dot_matches_dequant_bitwise() {
    let n_in = 256usize;
    let n_out = 1usize;
    let mut rng = Rng::new(0x3017_0004);
    let mut compared = 0usize;
    for ty in TARGETS {
        let blocks = build_random_expert(ty, n_in, n_out, &mut rng);
        let rb = (n_in / ty.blck_size()) * ty.type_size();
        let want = dequant_row(ty, &blocks[..rb], n_in);
        for i in 0..n_in {
            let mut x = vec![0f32; n_in];
            x[i] = 1.0;
            let mut out = vec![0f32; n_out];
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut out)
                .unwrap_or_else(|e| panic!("{}: GEMV が失敗: {e}", ty.name()));
            let got = out[0];
            let w = want[i];
            // ±0.0 は累積の初期値 (0.0 + -0.0 = +0.0) で符号が落ちるので、
            // どちらもゼロなら一致とみなす (値の契約は変わらない)。
            let same = if got == 0.0 && w == 0.0 {
                true
            } else {
                got.to_bits() == w.to_bits()
            };
            assert!(
                same,
                "{}: one-hot {i} で GEMV {:#x} / dequant {:#x}",
                ty.name(),
                got.to_bits(),
                w.to_bits()
            );
            compared += 1;
        }
    }
    assert_eq!(compared, TARGETS.len() * n_in);
}

/// 期待するカーネル実行先 (この並びのどれかが 1 回以上走る)。
fn expected_kernels(ty: T) -> &'static [usize] {
    let fused = q4k_fused_supported();
    let det = q4_deterministic_enabled();
    match ty {
        T::Q4K if fused && !det => &[exp_kprof::K_Q4K],
        T::Q5K if fused && q5k_fast_enabled() && !det => &[exp_kprof::K_Q5K],
        T::Q6K if fused && q6k_fast_enabled() => &[exp_kprof::K_Q6K],
        // Q2_K / Q3_K は融合カーネルを持たない (dequant + 逐次内積がそのまま経路)。
        _ => &[exp_kprof::K_SCALAR],
    }
}

/// 融合カーネル / スカラー / f64 真値の 3 つを比べ、実際に走ったカーネルを数える。
/// one-hot の dequant 一致 ([`one_hot_dot_matches_dequant_bitwise`]) もここで回す。
#[test]
fn gemv_kernels_match_dequant_and_f64_dot() {
    // `exp_kprof::on()` は OnceLock なので、このファイルで最初の GEMV 呼び出しより
    // 前に立てる必要がある (GEMV を呼ぶテストはこの 1 本だけにしてある)。
    std::env::set_var("DENNO_EXP_KPROF", "1");
    assert!(exp_kprof::on(), "DENNO_EXP_KPROF を立てたのに計測が off");

    one_hot_dot_matches_dequant_bitwise();

    let mat = exp_kprof::OTHER; // 呼び出し側が set_mat しない既定値
    let n_in = 512usize;
    let mut rng = Rng::new(0x3017_0005);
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
                fired.push((ty.name(), "fused"));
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
                    assert!(
                        abs <= 1e-4 || rel <= 1e-5,
                        "{} 行 {r} (n_out={n_out}): {label} {v:e} / f64 {acc:e} (絶対 {abs:e} 相対 {rel:e})",
                        ty.name()
                    );
                }
            }
        }
    }
    assert_eq!(fired.len(), TARGETS.len() * 2, "検査した (型, n_out) の数");
    // AVX2+FMA がある環境では Q4_K / Q5_K / Q6_K が融合経路を通ること。
    if q4k_fused_supported() && !q4_deterministic_enabled() {
        let fused = fired.iter().filter(|(_, l)| *l == "fused").count();
        assert_eq!(fused, 3 * 2, "融合経路を通った (型, n_out): {fired:?}");
    }
    // Q2_K / Q3_K は必ずスカラー経路。
    let scalar = fired.iter().filter(|(_, l)| *l == "scalar").count();
    assert_eq!(scalar, 2 * 2, "スカラー経路の (型, n_out): {fired:?}");
}
