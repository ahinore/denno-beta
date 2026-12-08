//! task 5064: denno-engine の GGUF 量子デコード CPU 経路 (IQ2_S / IQ3_XXS /
//! IQ4_NL / Q2_K / Q4_K / Q6_K / Q8_0) の敵対的境界監査。
//!
//! CPU のみ (CUDA / GPU カーネルは触らない)。合成データだけで外部コードは読まない。
//! 既定の数値・ゲート・演算順は変えない。監査であって最適化ではない。
//!
//! 見る観点 (task 5064 の Do 2):
//! 1. `n_in` がブロック長の倍数でない (端数) -> checked 入口は Err/None、
//!    panic 契約 API は panic、GEMV / GgufLinear は Err。
//! 2. 重みスライスが期待ブロック長より 1 バイト短い -> Err/panic (黙って読まない)。
//! 3. f16 スーパーブロック/ブロックスケールの NaN / ±Inf / 最小非正規 / f16::MAX
//!    -> panic せず、分類が定義どおり (0 は 0、NaN は NaN、Inf は非有限)。
//! 4. 極端な量子コード (全 0x00 / 全 0xFF / 乱数) -> 表引きが範囲内で panic しない。
//! 5. 行オフセット / ブロック数 / バイト数の整数溢れ -> checked な入口が Err/None
//!    (release で wrap した長さを作らない)。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::kquant::{
    dequant_block_into, dequant_row, dequant_row_checked, row_bytes_checked, GgmlType as T,
};
use denno_engine::model::linear_gguf::GgufLinear;
use denno_engine::model::moe_expert::{expert_gemv_any, expert_gemv_scalar};

/// 監査対象 (task 5064 の 7 型)。
const TARGETS: [T; 7] = [
    T::IQ2S,
    T::IQ3Xxs,
    T::IQ4Nl,
    T::Q2K,
    T::Q4K,
    T::Q6K,
    T::Q8_0,
];

// ---------------------------------------------------------------------------
// 決定的な擬似乱数 (外部クレートを増やさない)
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

    fn unit(&mut self) -> f32 {
        let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (2.0 * v - 1.0) as f32
    }
}

// ---------------------------------------------------------------------------
// ブロック組み立て
// ---------------------------------------------------------------------------

/// f16 スケール (d / dmin) のバイト位置。型ごとにブロック内の配置が違う。
fn scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        // Q2_K: scales[16] + qs[64] + d + dmin
        T::Q2K => &[80, 82],
        // Q4_K: d + dmin + scales[12] + qs[128]
        T::Q4K => &[0, 2],
        // Q6_K: ql[128] + qh[64] + scales[16] + d
        T::Q6K => &[208],
        // Q8_0 / IQ2_S / IQ3_XXS / IQ4_NL: 先頭 2 バイトが d
        T::Q8_0 | T::IQ2S | T::IQ3Xxs | T::IQ4Nl => &[0],
        other => panic!("f16 スケール位置が未定義の型 {other:?}"),
    }
}

fn build_block(ty: T, scale_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    for &off in scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
    }
    b
}

fn build_block_fill(ty: T, fill: u8, scale_bits: u16) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b = vec![fill; ts];
    for &off in scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
    }
    b
}

fn build_row(ty: T, nblk: usize, scale_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let mut row = Vec::with_capacity(nblk * ty.type_size());
    for _ in 0..nblk {
        row.extend_from_slice(&build_block(ty, scale_bits, rng));
    }
    row
}

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

/// panic 契約の API が実際に panic することを確認する。
fn expect_panic<F: FnOnce()>(what: &str, f: F) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let res = catch_unwind(AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    assert!(
        res.is_err(),
        "{what}: panic せずに戻った (不整合入力を黙って受理)"
    );
}

/// スカラー GEMV (1 行) を回して結果を返す。
fn gemv_scalar_one(ty: T, blocks: &[u8], x: &[f32]) -> f32 {
    let mut out = vec![0f32; 1];
    expert_gemv_scalar(ty, blocks, x.len(), 1, x, &mut out)
        .unwrap_or_else(|e| panic!("{}: scalar GEMV 失敗: {e}", ty.name()));
    out[0]
}

// ===========================================================================
// 1. 端数次元 (n_in がブロック長の倍数でない)
// ===========================================================================

#[test]
fn non_multiple_dims_are_rejected_without_oob() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for k in [1usize, 3, 31, 33, 63, 255] {
            if k % bs == 0 {
                continue;
            }
            assert!(
                row_bytes_checked(ty, k).is_none(),
                "{}: k={k} の row_bytes_checked が None でない",
                ty.name()
            );
            // 期待より十分大きい列でも Err (端数は読まない)。
            let blocks = vec![0u8; (k / bs + 2) * ts];
            assert!(
                dequant_row_checked(ty, &blocks, k).is_err(),
                "{}: k={k} の checked dequant が Err でない",
                ty.name()
            );
            // panic 契約: 非倍数 k は release でも panic する。
            expect_panic(
                &format!("{}: 非倍数 k={k} の dequant_row", ty.name()),
                || {
                    let _ = dequant_row(ty, &vec![0u8; ts], k);
                },
            );
            // GEMV は非 panic で Err。
            let mut out = vec![0f32; 1];
            assert!(
                expert_gemv_any(ty, &vec![0u8; ts], k, 1, &vec![0f32; k], &mut out).is_err(),
                "{}: 非倍数 n_in={k} の GEMV が Err でない",
                ty.name()
            );
            // GgufLinear も Err。
            assert!(
                GgufLinear::from_slice(ty, k, 1, &vec![0u8; ts]).is_err(),
                "{}: 非倍数 k={k} の GgufLinear が Err でない",
                ty.name()
            );
        }
        // bs-1 / bs+1 も非倍数。
        for k in [bs - 1, bs + 1] {
            assert!(row_bytes_checked(ty, k).is_none(), "{}: k={k}", ty.name());
        }
    }
}

// ===========================================================================
// 2. 切り詰めスライス (1 バイト / 1 ブロック不足)
// ===========================================================================

#[test]
fn truncated_blocks_are_rejected() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        // 1 ブロックちょうどは成功。
        let one = build_block(ty, 0x3c00, &mut Rng::new(0x5064_0101));
        assert_eq!(
            dequant_row(ty, &one, bs).len(),
            bs,
            "{}: 1 ブロック",
            ty.name()
        );
        assert_eq!(
            row_bytes_checked(ty, bs),
            Some(ts),
            "{}: 1 ブロック bytes",
            ty.name()
        );

        // 1 バイト短い / 1 ブロック短い列は checked で Err。
        assert!(
            dequant_row_checked(ty, &vec![0u8; ts - 1], bs).is_err(),
            "{}: 1 バイト短い列",
            ty.name()
        );
        assert!(
            dequant_row_checked(ty, &vec![0u8; 2 * ts - 1], 2 * bs).is_err(),
            "{}: 1 ブロック短い列",
            ty.name()
        );
        // 長すぎる列も Err (黙って読み飛ばさない)。
        assert!(
            dequant_row_checked(ty, &vec![0u8; 2 * ts + 1], 2 * bs).is_err(),
            "{}: 1 バイト長い列",
            ty.name()
        );

        // panic 契約: 短い行 / 短いブロック / 出力長不一致。
        expect_panic(&format!("{}: 短い行", ty.name()), || {
            let _ = dequant_row(ty, &vec![0u8; ts - 1], bs);
        });
        expect_panic(&format!("{}: 短いブロック", ty.name()), || {
            let mut out = vec![0f32; bs];
            dequant_block_into(ty, &vec![0u8; ts - 1], &mut out);
        });
        expect_panic(&format!("{}: 出力長不一致", ty.name()), || {
            let mut out = vec![0f32; bs + 1];
            dequant_block_into(ty, &vec![0u8; ts], &mut out);
        });

        // GEMV: blocks が 1 バイト短い -> Err。
        let x = vec![0f32; bs];
        let mut out1 = vec![0f32; 1];
        assert!(
            expert_gemv_any(ty, &vec![0u8; ts - 1], bs, 1, &x, &mut out1).is_err(),
            "{}: blocks が 1 バイト短い GEMV が Err でない",
            ty.name()
        );
        // GgufLinear: 1 バイト短い / 1 行短い -> Err。
        assert!(
            GgufLinear::from_slice(ty, bs, 1, &vec![0u8; ts - 1]).is_err(),
            "{}: GgufLinear が 1 バイト短い列を受理",
            ty.name()
        );
        assert!(
            GgufLinear::from_slice(ty, bs, 2, &vec![0u8; ts]).is_err(),
            "{}: GgufLinear が 1 行短い列を受理",
            ty.name()
        );
        // 正常形は成功。
        assert!(
            GgufLinear::from_slice(ty, bs, 1, &one).is_ok(),
            "{}: GgufLinear 正常形が Err",
            ty.name()
        );
    }
}

// ===========================================================================
// 3. 極端な f16 スケール (NaN / ±Inf / 非正規 / MAX)
// ===========================================================================

const EXTREME_SCALES: [(&str, u16); 7] = [
    ("plus_zero", 0x0000),
    ("neg_zero", 0x8000),
    ("min_subnormal", 0x0001),
    ("f16_max", 0x7bff),
    ("plus_inf", 0x7c00),
    ("minus_inf", 0xfc00),
    ("nan", 0x7e00),
];

#[test]
fn extreme_f16_scales_are_defined_and_panic_free() {
    let mut rng = Rng::new(0x5064_0201);
    for ty in TARGETS {
        let bs = ty.blck_size();
        for (name, bits) in EXTREME_SCALES {
            let block = build_block(ty, bits, &mut rng);
            let out = dequant_row(ty, &block, bs);
            assert_eq!(out.len(), bs, "{} / {name}: 出力長", ty.name());

            // ブロック API と行 API はビット一致。
            let mut bo = vec![0f32; bs];
            dequant_block_into(ty, &block, &mut bo);
            for (i, (a, b)) in bo.iter().zip(out.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} / {name}: block API[{i}] が行 API と違う",
                    ty.name()
                );
            }

            match bits {
                0x0000 | 0x8000 => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_finite() && *v == 0.0,
                            "{} / {name}: dequant[{i}] がゼロでない ({v:e})",
                            ty.name()
                        );
                    }
                }
                0x0001 | 0x7bff => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_finite(),
                            "{} / {name}: dequant[{i}] が非有限 ({v:e})",
                            ty.name()
                        );
                    }
                }
                0x7e00 => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_nan(),
                            "{} / {name}: dequant[{i}] が NaN でない ({v:e})",
                            ty.name()
                        );
                    }
                }
                0x7c00 | 0xfc00 => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            !v.is_finite(),
                            "{} / {name}: dequant[{i}] が有限 ({v:e})",
                            ty.name()
                        );
                    }
                }
                _ => unreachable!(),
            }

            // GEMV は panic しない。スカラー経路は dequant + 昇順ドットなので、
            // 分類は dequant の値から決まる。
            let x: Vec<f32> = (0..bs).map(|_| rng.unit()).collect();
            let scalar = gemv_scalar_one(ty, &block, &x);
            let mut fused_out = vec![0f32; 1];
            expert_gemv_any(ty, &block, bs, 1, &x, &mut fused_out)
                .unwrap_or_else(|e| panic!("{} / {name}: fused GEMV 失敗: {e}", ty.name()));
            let fused = fused_out[0];
            let ctx = format!("{} / {name} / dot", ty.name());
            if bits == 0x7e00 {
                assert!(scalar.is_nan(), "{ctx}: スカラーが NaN でない");
                assert!(fused.is_nan(), "{ctx}: fused が NaN でない");
            }
            if matches!(bits, 0x0000 | 0x8000) {
                assert_eq!(scalar.to_bits(), 0, "{ctx}: スカラーが +0.0 でない");
            }
        }
    }
}

// ===========================================================================
// 4. 極端な量子コード (表引きの範囲)
// ===========================================================================

#[test]
fn extreme_quant_codes_stay_in_table_bounds() {
    // スケールは 1.0 (0x3c00) に固定し、コードだけを極端にする。
    for ty in TARGETS {
        let bs = ty.blck_size();
        for (label, fill) in [("all_zero", 0x00u8), ("all_ff", 0xffu8)] {
            let block = build_block_fill(ty, fill, 0x3c00);
            let out = dequant_row(ty, &block, bs);
            assert_eq!(out.len(), bs, "{} / {label}: 出力長", ty.name());
            for (i, v) in out.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "{} / {label}: dequant[{i}] が非有限 ({v:e}) — 表引きが範囲外か",
                    ty.name()
                );
            }
            // 1 ブロック GEMV も panic しない。
            let x = vec![1.0f32; bs];
            let mut o = vec![0f32; 1];
            assert!(
                expert_gemv_any(ty, &block, bs, 1, &x, &mut o).is_ok(),
                "{} / {label}: GEMV が Err",
                ty.name()
            );
        }
    }
}

#[test]
fn random_quant_codes_never_index_out_of_bounds() {
    // 乱数ブロックを多数通し、全表引き (格子 / 符号 / 4bit 表) の範囲外 panic を踏む。
    let mut rng = Rng::new(0x5064_0401);
    for ty in TARGETS {
        let bs = ty.blck_size();
        for b in 0..64 {
            // スケールだけ有限 (1.0) に固定し、残りは乱数。
            let block = build_block(ty, 0x3c00, &mut rng);
            let out = dequant_row(ty, &block, bs);
            assert_eq!(out.len(), bs, "{}: ブロック {b} の出力長", ty.name());
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{}: 乱数ブロック {b} で非有限値",
                ty.name()
            );
        }
    }
}

// ===========================================================================
// 5. 行オフセット / ブロック数 / バイト数の整数溢れ
// ===========================================================================

#[test]
fn row_byte_and_block_count_overflow_is_rejected() {
    // Q8_0 は type_size(34) > block_size(32) なので、ブロック長の最大倍数で
    // (k/bs)*ts が usize を溢れる。
    let bs = T::Q8_0.blck_size();
    let k = usize::MAX - (usize::MAX % bs);
    assert_eq!(k % bs, 0);
    assert!(
        (k / bs).checked_mul(T::Q8_0.type_size()).is_none(),
        "前提: Q8_0 の k/bs*ts が溢れるはず"
    );
    assert_eq!(
        row_bytes_checked(T::Q8_0, k),
        None,
        "row_bytes_checked が溢れを弾かない"
    );
    assert!(
        dequant_row_checked(T::Q8_0, &[], k).is_err(),
        "dequant_row_checked が溢れを弾かない"
    );
    let mut out1 = vec![0f32; 1];
    assert!(
        expert_gemv_any(T::Q8_0, &[], k, 1, &[], &mut out1).is_err(),
        "GEMV が行バイト溢れを弾かない"
    );
    assert!(
        GgufLinear::from_slice(T::Q8_0, k, 1, &[]).is_err(),
        "GgufLinear が行バイト溢れを弾かない"
    );

    // 行数 × 行バイトの溢れ (全型)。
    for ty in TARGETS {
        let bs = ty.blck_size();
        assert!(
            GgufLinear::from_slice(ty, bs, usize::MAX, &[]).is_err(),
            "{}: n=usize::MAX の行オフセット溢れを弾かない",
            ty.name()
        );
        // ブロック数 × 型サイズの溢れ (n_out=usize::MAX)。
        let x = vec![0f32; bs];
        let mut out1 = vec![0f32; 1];
        assert!(
            expert_gemv_any(ty, &[], bs, usize::MAX, &x, &mut out1).is_err(),
            "{}: n_out=usize::MAX の溢れを弾かない",
            ty.name()
        );
    }
}

// ===========================================================================
// 6. 行オフセットの範囲外 (GgufLinear)
// ===========================================================================

#[test]
fn gguf_linear_row_offset_and_shape_checks() {
    let mut rng = Rng::new(0x5064_0501);
    for ty in TARGETS {
        let bs = ty.blck_size();
        let (k, n) = (bs, 2usize);
        let bytes = build_row(ty, n, 0x3c00, &mut rng);
        let lin = GgufLinear::from_slice(ty, k, n, &bytes)
            .unwrap_or_else(|e| panic!("{}: GgufLinear 生成失敗: {e}", ty.name()));
        assert_eq!((lin.k(), lin.n()), (k, n), "{}: 形状", ty.name());

        // 行 j = n は範囲外 -> Err (行オフセット計算で OOB しない)。
        assert!(
            lin.dequant_row(n).is_err(),
            "{}: dequant_row({n}) が Err でない",
            ty.name()
        );
        // 正常行は成功し、行 API とビット一致。
        let row0 = lin.dequant_row(0).expect("行 0");
        let direct = dequant_row(ty, &bytes[..ty.type_size()], bs);
        for (i, (a, b)) in row0.iter().zip(direct.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{}: 行 0 要素 {i}", ty.name());
        }

        // x / out の長さ不一致は Err。
        let x = vec![1.0f32; k];
        let mut out = vec![0f32; n];
        assert!(
            lin.gemv(&x[..k - 1], &mut out).is_err(),
            "{}: 短い x を受理",
            ty.name()
        );
        assert!(
            lin.gemv(&x, &mut out[..n - 1]).is_err(),
            "{}: 短い out を受理",
            ty.name()
        );
        assert!(
            lin.gemv(&x, &mut out).is_ok(),
            "{}: 正常 gemv が Err",
            ty.name()
        );
    }
}

// ===========================================================================
// 7. checked と panic 契約 API のビット一致 (正常入力)
// ===========================================================================

#[test]
fn checked_row_matches_unchecked_bits() {
    let mut rng = Rng::new(0x5064_0601);
    for ty in TARGETS {
        let bs = ty.blck_size();
        let row = build_row(ty, 3, 0x3c00, &mut rng);
        let want = dequant_row(ty, &row, 3 * bs);
        let got = dequant_row_checked(ty, &row, 3 * bs)
            .unwrap_or_else(|e| panic!("{}: checked dequant 失敗: {e}", ty.name()));
        assert_eq!(got.len(), want.len(), "{}: 出力長", ty.name());
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{}: 要素 {i} がビット不一致",
                ty.name()
            );
        }
        // スカラー GEMV は dequant + 昇順ドット (i 昇順) に一致する。
        let x: Vec<f32> = (0..3 * bs).map(|_| rng.unit()).collect();
        let mut acc = 0f32;
        for i in 0..3 * bs {
            acc += want[i] * x[i];
        }
        let got_dot = gemv_scalar_one(ty, &row, &x);
        assert_eq!(
            got_dot.to_bits(),
            acc.to_bits(),
            "{}: scalar GEMV が dequant+dot と不一致",
            ty.name()
        );
    }
}
