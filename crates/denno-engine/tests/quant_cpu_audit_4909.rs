//! task 4909: denno-engine の量子化 CPU カーネル (IQ2_S / IQ3_XXS / IQ4_NL /
//! Q8_0 / BF16) の境界・NaN/Inf 安全性・スカラー vs SIMD パリティの敵対的監査。
//!
//! 対象は CPU のみ (CUDA/Xe/GPU コードは触らない)。合成データだけで、外部コード
//! は読まない。数値の既定値・ゲート・演算順は変えない。監査であって最適化ではない。
//!
//! 見る観点:
//! 1. 形状・整列の境界: 0 行/0 列、ブロック長の非倍数 (k=1/31/33/255)、短い・
//!    切り詰めた重み列、入出力スライス長の不一致。panic 契約 API は panic し、
//!    非 panic API (`*_checked` / GEMV) は Err/None を返すこと (release でも)。
//! 2. 数値の極端入力: 量子ブロック内の NaN / ±Inf / 最小非正規 / f16::MAX の
//!    スケール、全ゼロ・全 0xFF ブロック。BF16 は生 16bit パターンで NaN/Inf/
//!    非正規を踏む。決定的・panic 無しで、値の分類が定義どおりであること。
//! 3. スカラー vs SIMD パリティ: IQ2_S / IQ3_XXS / IQ4_NL / Q8_0 の融合カーネル
//!    (`expert_gemv_any`) が one-hot 入力で `dequant_row` の要素と一致し、ランダム
//!    内積が f64 真値の誤差上界内であること。BF16 の専用 GEMV は classic と
//!    ビット一致すること。
//! 4. RMSNorm / RoPE / GDN fallback の CPU カーネルが NaN/Inf/ゼロ/極小入力で
//!    panic せず、定義どおりの値を返すこと (GDN は並列版と逐次参照版がビット一致)。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::gdn::{
    forward_token_core_gate_par, forward_token_core_gate_ref, GateKind, GdnCore, GdnParams,
    GdnState, GdnWeights,
};
use denno_engine::kquant::{
    dequant_block_into, dequant_row, dequant_row_checked, row_bytes_checked, GgmlType as T,
};
use denno_engine::model::moe_expert::{
    expert_gemv_any, expert_gemv_bf16, expert_gemv_scalar, iq_kind,
};
use denno_engine::tensor::{rmsnorm, rmsnorm_into, rope_row, rope_rows};

/// 量子化の監査対象 (BF16 は別扱い: スケール欄が無く block=1)。
const QUANT_TARGETS: [T; 4] = [T::IQ2S, T::IQ3Xxs, T::IQ4Nl, T::Q8_0];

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

/// f16 スケール (d) のバイト位置。対象 4 型はすべて先頭 2 バイトが d。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        T::IQ2S | T::IQ3Xxs | T::IQ4Nl | T::Q8_0 => &[0],
        other => panic!("f16 スケール位置が未定義の型 {other:?}"),
    }
}

fn build_block(ty: T, scale_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    for &off in f16_scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
    }
    b
}

fn build_block_all_ff(ty: T, scale_bits: Option<u16>) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b = vec![0xffu8; ts];
    if let Some(bits) = scale_bits {
        for &off in f16_scale_offsets(ty) {
            b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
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
// 比較ヘルパ
// ---------------------------------------------------------------------------

fn dot_bound(mag: f64) -> f64 {
    1e-6 + 1e-6 * mag
}

fn gemv_one(ty: T, blocks: &[u8], x: &[f32], dispatch: bool) -> f32 {
    let mut out = vec![0f32; 1];
    let res = if dispatch {
        expert_gemv_any(ty, blocks, x.len(), 1, x, &mut out)
    } else {
        expert_gemv_scalar(ty, blocks, x.len(), 1, x, &mut out)
    };
    res.unwrap_or_else(|e| panic!("{}: GEMV 失敗: {e}", ty.name()));
    out[0]
}

/// panic 契約の API が実際に panic することを確認する。
fn expect_panic<F: FnOnce()>(what: &str, f: F) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let res = catch_unwind(AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    assert!(
        res.is_err(),
        "{what}: panic せずに戻った (切り詰め/不整合入力を黙って受理している)"
    );
}

// ===========================================================================
// 1. 形状・整列の境界
// ===========================================================================

/// ブロック長の非倍数 (k=1/31/33/255) と端数は checked API では None/Err、
/// panic 契約 API では panic、GEMV では Err になること。
#[test]
fn non_multiple_dims_are_rejected_without_oob() {
    for ty in QUANT_TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for k in [1usize, 31, 33, 255] {
            // BF16 以外は bs>=32 なので、これらは必ず非倍数。
            assert_ne!(k % bs, 0, "{}: k={k} がブロック長 {bs} の倍数", ty.name());

            assert!(
                row_bytes_checked(ty, k).is_none(),
                "{}: k={k} の row_bytes_checked が None でない",
                ty.name()
            );
            // 期待バイト数より十分大きい列でも Err (端数は読まない)。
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
            let x = vec![0f32; k];
            let mut out = vec![0f32; 1];
            assert!(
                expert_gemv_any(ty, &vec![0u8; ts], k, 1, &x, &mut out).is_err(),
                "{}: 非倍数 n_in={k} の GEMV が Err でない",
                ty.name()
            );
        }
    }
}

/// 0 行/0 列・短い列・長すぎる列・入出力長不一致の契約。
#[test]
fn zero_and_mismatched_shapes_follow_contract() {
    for ty in QUANT_TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        // 0 要素の行は空 (dequant / checked / row_bytes いずれも成功)。
        assert_eq!(
            dequant_row(ty, &[], 0),
            Vec::<f32>::new(),
            "{}: n=0",
            ty.name()
        );
        assert!(
            dequant_row_checked(ty, &[], 0).is_ok(),
            "{}: n=0 checked",
            ty.name()
        );
        assert_eq!(
            row_bytes_checked(ty, 0),
            Some(0),
            "{}: n=0 bytes",
            ty.name()
        );

        // 1 ブロックちょうどは成功。
        let one = build_block(ty, 0x3800, &mut Rng::new(0x4909_0101));
        assert_eq!(one.len(), ts);
        assert_eq!(
            dequant_row(ty, &one, bs).len(),
            bs,
            "{}: 1 ブロック",
            ty.name()
        );
        assert!(
            row_bytes_checked(ty, bs) == Some(ts),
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

        // GEMV: n_out=0 / x 長不一致 / out 長不一致 / blocks 長不一致はすべて Err。
        let good = vec![0u8; ts];
        let x_ok = vec![0f32; bs];
        let mut out1 = vec![0f32; 1];
        assert!(
            expert_gemv_any(ty, &good, bs, 0, &x_ok, &mut Vec::new()).is_err(),
            "{}: n_out=0",
            ty.name()
        );
        assert!(
            expert_gemv_any(ty, &good, bs, 1, &vec![0f32; bs - 1], &mut out1).is_err(),
            "{}: x が短い",
            ty.name()
        );
        let mut out_long = vec![0f32; 2];
        assert!(
            expert_gemv_any(ty, &good, bs, 1, &x_ok, &mut out_long).is_err(),
            "{}: out が長い",
            ty.name()
        );
        assert!(
            expert_gemv_any(
                ty,
                &vec![0u8; 2 * ts + 1],
                2 * bs,
                1,
                &vec![0f32; 2 * bs],
                &mut out1
            )
            .is_err(),
            "{}: blocks が長すぎる",
            ty.name()
        );
        // 正常形は Ok。
        assert!(
            expert_gemv_any(ty, &good, bs, 1, &x_ok, &mut out1).is_ok(),
            "{}: 正常形が Ok でない",
            ty.name()
        );
    }
}

/// 非整列バッファ (1 バイトずらしたスライス) が整列版とビット一致する。
#[test]
fn unaligned_buffers_match_aligned() {
    let mut rng = Rng::new(0x4909_0102);
    for ty in QUANT_TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let row = build_row(ty, 2, 0x3800, &mut rng);
        let want = dequant_row(ty, &row, 2 * bs);

        let mut padded = vec![0xa5u8];
        padded.extend_from_slice(&row);
        padded.push(0x5a);
        let unaligned = &padded[1..1 + row.len()];
        let got = dequant_row(ty, unaligned, 2 * bs);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{}: 非整列 dequant[{i}] が整列版と違う",
                ty.name()
            );
        }
        for (bi, chunk) in unaligned.chunks_exact(ts).enumerate() {
            let mut out = vec![0f32; bs];
            dequant_block_into(ty, chunk, &mut out);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    want[bi * bs + i].to_bits(),
                    "{}: 非整列ブロック {bi}[{i}]",
                    ty.name()
                );
            }
        }
    }
}

/// BF16 は block=1 なので、任意の要素数 (奇数含む) が正当。奇数長の
/// 切り詰め (2 バイト未満) だけが不整合。
#[test]
fn bf16_shape_boundaries() {
    let ty = T::Bf16;
    assert_eq!(ty.blck_size(), 1);
    assert_eq!(ty.type_size(), 2);

    for k in [1usize, 31, 33, 255] {
        assert_eq!(row_bytes_checked(ty, k), Some(2 * k), "BF16: k={k} bytes");
        let raw: Vec<u8> = (0..k).flat_map(|_| [0x80u8, 0x3f]).collect(); // 1.0
        let out = dequant_row(ty, &raw, k);
        assert_eq!(out.len(), k, "BF16: k={k} 出力長");
        assert!(out.iter().all(|v| *v == 1.0), "BF16: k={k} の値");
        // GEMV も任意の k で成功する (BS=1 なので端数が無い)。
        let x = vec![1f32; k];
        let mut o = vec![0f32; 1];
        assert!(
            expert_gemv_any(ty, &raw, k, 1, &x, &mut o).is_ok(),
            "BF16: k={k} の GEMV"
        );
    }

    // 奇数バイト (2 の倍数でない) は不整合 -> checked Err / panic 契約。
    assert!(
        dequant_row_checked(ty, &vec![0u8; 5], 3).is_err(),
        "BF16: 5 バイトで 3 要素"
    );
    assert!(
        dequant_row_checked(ty, &vec![0u8; 4], 3).is_err(),
        "BF16: 4 バイトで 3 要素"
    );
    expect_panic("BF16: 奇数バイトの dequant_row", || {
        let _ = dequant_row(ty, &vec![0u8; 5], 3);
    });
    expect_panic("BF16: 奇数バイトの dequant_block_into", || {
        let mut out = vec![0f32; 1];
        dequant_block_into(ty, &[0u8; 1], &mut out);
    });
    // 正常な 1 ブロック (2 バイト) は成功。
    let mut o = vec![0f32; 1];
    dequant_block_into(ty, &[0x00, 0x3f], &mut o);
    assert_eq!(o[0], 0.5, "BF16: 0x3f00 = 0.5");
}

// ===========================================================================
// 2. 極端な数値入力 (NaN / Inf / 非正規 / 全 0)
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
    let mut rng = Rng::new(0x4909_0201);
    let mut checked = 0usize;

    for ty in QUANT_TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        for (name, bits) in EXTREME_SCALES {
            let block = build_block(ty, bits, &mut rng);
            assert_eq!(block.len(), ts, "{} / {name}: ブロック長", ty.name());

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

            // 内積: panic せず、スカラーと SIMD の分類が一致する。
            let x: Vec<f32> = (0..bs).map(|_| rng.unit()).collect();
            let scalar = gemv_one(ty, &block, &x, false);
            let simd = gemv_one(ty, &block, &x, true);
            let ctx = format!("{} / {name} / dot", ty.name());
            assert_eq!(
                scalar.is_nan(),
                simd.is_nan(),
                "{ctx}: NaN 分類が違う (scalar={scalar:e} simd={simd:e})"
            );
            assert_eq!(
                scalar.is_infinite(),
                simd.is_infinite(),
                "{ctx}: Inf 分類が違う (scalar={scalar:e} simd={simd:e})"
            );
            if matches!(bits, 0x0000 | 0x8000) {
                assert_eq!(scalar.to_bits(), 0, "{ctx}: スカラーが +0.0 でない");
                assert_eq!(simd.to_bits(), 0, "{ctx}: SIMD が +0.0 でない");
            }
            checked += 1;
        }

        // 全 0xFF (スケール 0xFFFF = NaN): 全要素 NaN、内積も NaN。
        let all_ff = build_block_all_ff(ty, None);
        let out = dequant_row(ty, &all_ff, bs);
        assert!(
            out.iter().all(|v| v.is_nan()),
            "{}: 全 0xFF が NaN でない",
            ty.name()
        );
        let x: Vec<f32> = (0..bs).map(|_| rng.unit()).collect();
        assert!(
            gemv_one(ty, &all_ff, &x, false).is_nan(),
            "{}: 全 0xFF scalar",
            ty.name()
        );
        assert!(
            gemv_one(ty, &all_ff, &x, true).is_nan(),
            "{}: 全 0xFF simd",
            ty.name()
        );

        // 全ゼロブロックは全ゼロ (スケール 0)。
        let zeros = vec![0u8; 2 * ts];
        let zout = dequant_row(ty, &zeros, 2 * bs);
        assert!(
            zout.iter().all(|v| *v == 0.0),
            "{}: 全ゼロブロックがゼロでない",
            ty.name()
        );
        checked += 1;
    }

    assert_eq!(checked, QUANT_TARGETS.len() * (EXTREME_SCALES.len() + 1));
}

/// BF16 の生 16bit パターン (NaN / ±Inf / 非正規 / 最大有限 / 符号付きゼロ) を
/// 直接踏む。BF16 -> f32 は上位 16bit の写像なので、期待値は
/// `f32::from_bits(bits << 16)` とビット一致するはず。
#[test]
fn bf16_raw_patterns_are_defined_and_panic_free() {
    let ty = T::Bf16;
    // (name, 16bit pattern, 期待分類)
    let cases: [(&str, u16); 9] = [
        ("pos_zero", 0x0000),
        ("neg_zero", 0x8000),
        ("min_subnormal", 0x0001),
        ("max_subnormal", 0x007f),
        ("max_finite", 0x7f7f),
        ("plus_inf", 0x7f80),
        ("minus_inf", 0xff80),
        ("nan_quiet", 0x7fc0),
        ("nan_all", 0x7fff),
    ];
    for (name, bits) in cases {
        let raw = bits.to_le_bytes();
        let out = dequant_row(ty, &raw, 1);
        assert_eq!(out.len(), 1);
        let want = f32::from_bits((bits as u32) << 16);
        assert_eq!(
            out[0].to_bits(),
            want.to_bits(),
            "BF16 / {name}: dequant が bits<<16 と違う"
        );

        // GEMV (x = 1.0) は dequant 値そのもの。NaN/Inf の分類も一致。
        let mut o = vec![0f32; 1];
        expert_gemv_any(ty, &raw, 1, 1, &[1.0], &mut o).unwrap();
        if want.is_nan() {
            assert!(o[0].is_nan(), "BF16 / {name}: GEMV が NaN でない");
        } else if want == 0.0 {
            // 内積のアキュムレータは +0.0 始まりなので符号付きゼロは +0.0 に畳まれる。
            assert!(o[0] == 0.0, "BF16 / {name}: GEMV がゼロでない");
        } else {
            assert_eq!(o[0].to_bits(), want.to_bits(), "BF16 / {name}: GEMV 値");
        }
    }

    // 全要素 NaN の行: 内積は NaN だが panic しない。
    let nan_row: Vec<u8> = (0..8).flat_map(|_| 0x7fc0u16.to_le_bytes()).collect();
    let x = vec![1f32; 8];
    let mut o = vec![0f32; 1];
    expert_gemv_any(ty, &nan_row, 8, 1, &x, &mut o).unwrap();
    assert!(o[0].is_nan(), "BF16: 全 NaN 行の GEMV が NaN でない");
}

// ===========================================================================
// 3. スカラー vs SIMD パリティ
// ===========================================================================

/// one-hot 入力の SIMD GEMV が `dequant_row` の要素と 1 要素ずつ一致する。
#[test]
fn simd_one_hot_matches_scalar_dequant() {
    let mut rng = Rng::new(0x4909_0301);
    let mut checked = 0usize;

    for ty in QUANT_TARGETS {
        let bs = ty.blck_size();
        let cases: [(&str, Vec<u8>); 2] = [
            ("random", build_block(ty, 0x3800, &mut rng)),
            ("all_ff_data", build_block_all_ff(ty, Some(0x3800))),
        ];
        for (case, block) in &cases {
            let want = dequant_row(ty, block, bs);
            for i in 0..bs {
                let mut x = vec![0f32; bs];
                x[i] = 1.0;
                let got = gemv_one(ty, block, &x, true);
                let ctx = format!("{} / {case} / element {i}", ty.name());
                assert!(got.is_finite(), "{ctx}: SIMD 出力が非有限");
                if want[i] == 0.0 {
                    assert!(got == 0.0, "{ctx}: 0 を期待したが {got:e}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want[i].to_bits(),
                        "{ctx}: SIMD {got:e} != scalar {:e}",
                        want[i]
                    );
                }
                checked += 1;
            }
        }
    }
    assert_eq!(
        checked,
        QUANT_TARGETS
            .iter()
            .map(|t| 2 * t.blck_size())
            .sum::<usize>()
    );
}

fn column_dims(ty: T) -> &'static [usize] {
    match ty.blck_size() {
        32 => &[32, 64, 96, 256],
        _ => &[256, 512, 768],
    }
}

/// ランダム入力の内積で SIMD とスカラー基準が誤差上界内で一致する。
#[test]
fn simd_vs_scalar_dot_parity() {
    let mut rng = Rng::new(0x4909_0302);
    let mut cases = 0usize;

    for ty in QUANT_TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for &n_in in column_dims(ty) {
            let nblk = n_in / bs;
            for &n_out in &[1usize, 2, 3, 5, 7] {
                let mut blocks = Vec::with_capacity(n_out * nblk * ts);
                for _ in 0..n_out {
                    blocks.extend_from_slice(&build_row(ty, nblk, 0x3800, &mut rng));
                }
                let x: Vec<f32> = (0..n_in).map(|_| rng.unit()).collect();
                let mut scalar = vec![0f32; n_out];
                let mut simd = vec![0f32; n_out];
                expert_gemv_scalar(ty, &blocks, n_in, n_out, &x, &mut scalar).unwrap();
                expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut simd).unwrap();

                for r in 0..n_out {
                    let ctx = format!("{} n_in={n_in} n_out={n_out} row={r}", ty.name());
                    let w = dequant_row(ty, &blocks[r * nblk * ts..(r + 1) * nblk * ts], n_in);
                    let (mut truth, mut mag) = (0f64, 0f64);
                    for (a, b) in w.iter().zip(x.iter()) {
                        let p = *a as f64 * *b as f64;
                        truth += p;
                        mag += p.abs();
                    }
                    let bound = dot_bound(mag);
                    let e_s = (scalar[r] as f64 - truth).abs();
                    let e_v = (simd[r] as f64 - truth).abs();
                    assert!(e_s <= bound, "{ctx}: スカラー誤差 {e_s:e} > {bound:e}");
                    assert!(e_v <= bound, "{ctx}: SIMD 誤差 {e_v:e} > {bound:e}");
                    let diff = (simd[r] as f64 - scalar[r] as f64).abs();
                    assert!(
                        diff <= 2.0 * bound,
                        "{ctx}: |SIMD-scalar| {diff:e} > {:e}",
                        2.0 * bound
                    );
                    assert!(scalar[r] != 0.0, "{ctx}: スカラー基準が 0 (縮退)");
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(
        cases,
        QUANT_TARGETS
            .iter()
            .map(|t| column_dims(*t).len() * (1 + 2 + 3 + 5 + 7))
            .sum::<usize>()
    );
}

/// BF16: `expert_gemv_any` は classic スカラー経路に落ち、`expert_gemv_scalar` と
/// **ビット一致**する。専用 GEMV (`expert_gemv_bf16`) の既定は FMA 融合経路で、
/// 累積順が違うため classic とはビット一致しない (契約: 絶対 1e-4 + 相対 1e-5)。
/// ここはその許容内一致と f64 真値誤差を確認する。
#[test]
fn bf16_gemv_paths_are_consistent() {
    let ty = T::Bf16;
    let mut rng = Rng::new(0x4909_0303);
    // 1 要素 2 バイト。有限値の生 BF16 を作る (指数部 0..255 を避けるため
    // 上位バイトを 0x00..=0x7b に収める)。
    let mk = |rng: &mut Rng, n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|_| {
                let hi = (rng.byte() % 0x7c) as u16;
                let lo = rng.byte() as u16;
                ((hi << 8) | lo).to_le_bytes()
            })
            .collect()
    };

    for &n_in in &[1usize, 2, 7, 32, 33, 255] {
        for &n_out in &[1usize, 2, 3, 5] {
            let blocks = mk(&mut rng, n_out * n_in);
            let x: Vec<f32> = (0..n_in).map(|_| rng.unit()).collect();

            let mut scalar = vec![0f32; n_out];
            let mut any = vec![0f32; n_out];
            let mut bf16 = vec![0f32; n_out];
            expert_gemv_scalar(ty, &blocks, n_in, n_out, &x, &mut scalar).unwrap();
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut any).unwrap();
            expert_gemv_bf16(&blocks, n_in, n_out, &x, &mut bf16).unwrap();

            for r in 0..n_out {
                assert_eq!(
                    any[r].to_bits(),
                    scalar[r].to_bits(),
                    "BF16: expert_gemv_any が classic と違う (n_in={n_in} n_out={n_out} row={r})"
                );
                // 専用 FMA 経路は許容内 (絶対 1e-4 + 相対 1e-5)。
                let tol = 1e-4 + 1e-5 * scalar[r].abs();
                assert!(
                    (bf16[r] - scalar[r]).abs() <= tol,
                    "BF16: expert_gemv_bf16 が許容外 (n_in={n_in} n_out={n_out} row={r}): \
                     {} vs {} (tol {tol:e})",
                    bf16[r],
                    scalar[r]
                );
                // f64 真値の誤差上界内であること。
                let w = dequant_row(ty, &blocks[r * n_in * 2..(r + 1) * n_in * 2], n_in);
                let (mut truth, mut mag) = (0f64, 0f64);
                for (a, b) in w.iter().zip(x.iter()) {
                    let p = *a as f64 * *b as f64;
                    truth += p;
                    mag += p.abs();
                }
                let bound = 1e-4 + 1e-5 * mag;
                assert!(
                    (bf16[r] as f64 - truth).abs() <= bound,
                    "BF16: expert_gemv_bf16 が f64 真値から外れる (row={r})"
                );
                assert!(
                    (scalar[r] as f64 - truth).abs() <= bound,
                    "BF16: classic が f64 真値から外れる (row={r})"
                );
            }
        }
    }
}

/// 融合カーネルが対象型に実際に載っていることの確認 (縮退検出)。SIMD が
/// 無いビルドではスカラーと同一コードなので差は出ない — その場合はスキップ。
#[test]
fn iq_kind_covers_audited_types() {
    for (ty, want) in [(T::IQ4Nl, 0u8), (T::IQ2S, 2), (T::IQ3Xxs, 3)] {
        assert_eq!(iq_kind(ty), Some(want), "{}: iq_kind", ty.name());
    }
    // Q8_0 は iq_kind ではなく専用カーネル経路。
    assert_eq!(iq_kind(T::Q8_0), None, "Q8_0 は iq_kind の対象外");
}

// ===========================================================================
// 4. RMSNorm / RoPE / GDN fallback
// ===========================================================================

#[test]
fn rmsnorm_edges_are_panic_free() {
    // cols=0 は要素なしの正当な形。
    assert_eq!(rmsnorm(&[], &[], 0, 1e-6), Vec::<f32>::new());
    let mut out0 = Vec::<f32>::new();
    rmsnorm_into(&[], &[], 0, 1e-6, &mut out0);

    // 全ゼロ行 + eps=0: NaN にせず有限ゼロを返す。
    let z = rmsnorm(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], 3, 0.0);
    assert!(
        z.iter().all(|v| v.is_finite() && *v == 0.0),
        "RMSNorm 全ゼロ: {z:?}"
    );

    // 巨大値 (f32 2 乗和が inf になる): f64 取り直しで有限に保つ。
    let big = rmsnorm(&[1e20, -1e20, 1e20], &[1.0, 1.0, 1.0], 3, 1e-6);
    assert!(big.iter().all(|v| v.is_finite()), "RMSNorm 巨大値: {big:?}");

    // NaN 入力: 出力に NaN が伝播するが panic しない。
    let nan = rmsnorm(&[f32::NAN, 1.0, 2.0], &[1.0, 1.0, 1.0], 3, 1e-6);
    assert!(nan.iter().any(|v| v.is_nan()), "RMSNorm NaN 入力: {nan:?}");

    // Inf 入力: 出力は非有限 (0 に潰さない) で panic しない。
    let inf = rmsnorm(&[f32::INFINITY, 1.0, 2.0], &[1.0, 1.0, 1.0], 3, 1e-6);
    assert!(
        inf.iter().any(|v| !v.is_finite()),
        "RMSNorm Inf 入力: {inf:?}"
    );

    // 最小非正規入力: 有限のまま。
    let sub = rmsnorm(&[1e-40, 2e-40, 3e-40], &[1.0, 1.0, 1.0], 3, 1e-6);
    assert!(sub.iter().all(|v| v.is_finite()), "RMSNorm 非正規: {sub:?}");

    // 出力長不一致は panic 契約。
    expect_panic("rmsnorm_into 出力長不一致", || {
        let mut o = vec![0f32; 2];
        rmsnorm_into(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], 3, 1e-6, &mut o);
    });

    // 決定性: 同じ入力 -> ビット一致。
    let a = rmsnorm(&[0.3, -1.2, 0.7, 2.1], &[1.0, 1.0, 1.0, 1.0], 4, 1e-6);
    let b = rmsnorm(&[0.3, -1.2, 0.7, 2.1], &[1.0, 1.0, 1.0, 1.0], 4, 1e-6);
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn rope_edges_are_panic_free() {
    // theta <= 0 / NaN は恒等 (回転しない)。
    for bad in [0.0f32, -1.0, f32::NAN] {
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        let before = x.clone();
        rope_row(&mut x, 1, 4, 5, bad);
        assert_eq!(x, before, "RoPE theta={bad} が恒等でない");
    }

    // 正常 theta: 有限入力 -> 有限出力、ノルム保存 (回転)。
    let mut x = vec![0.3f32, -1.2, 0.7, 2.1];
    let n0: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    rope_row(&mut x, 1, 4, 7, 10000.0);
    let n1: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(
        (n0 - n1).abs() < 1e-5,
        "RoPE がノルムを保たない {n0} -> {n1}"
    );
    assert!(x.iter().all(|v| v.is_finite()));

    // NaN 入力: NaN が伝播、panic しない。
    let mut xn = vec![f32::NAN, 1.0, 2.0, 3.0];
    rope_row(&mut xn, 1, 4, 3, 10000.0);
    assert!(xn.iter().any(|v| v.is_nan()));

    // Inf 入力: 非有限が伝播、panic しない。
    let mut xi = vec![f32::INFINITY, 1.0, 2.0, 3.0];
    rope_row(&mut xi, 1, 4, 3, 10000.0);
    assert!(xi.iter().any(|v| !v.is_finite()));

    // rope_rows は rope_row を各行に適用したものとビット一致。
    let rows = 3usize;
    let heads = 2usize;
    let dh = 4usize;
    let width = heads * dh;
    let mut rng = Rng::new(0x4909_0401);
    let base: Vec<f32> = (0..rows * width).map(|_| rng.unit()).collect();
    let mut batched = base.clone();
    rope_rows(&mut batched, rows, heads, dh, 11, 10000.0);
    for r in 0..rows {
        let mut single = base[r * width..(r + 1) * width].to_vec();
        rope_row(&mut single, heads, dh, 11 + r, 10000.0);
        for (i, (a, b)) in single.iter().zip(batched[r * width..].iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "rope_rows row {r}[{i}]");
        }
    }
}

// ---- GDN 小型ハーネス (gdn_cpu_edge_1799 と同じ構成) ------------------------

fn gdn_params() -> GdnParams {
    GdnParams {
        n_embd: 4,
        n_k_heads: 2,
        n_v_heads: 2,
        head_k_dim: 3,
        head_v_dim: 2,
        d_conv: 3,
        eps: 1e-6,
    }
}

fn gdn_lcg(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn gdn_weights(p: &GdnParams) -> GdnWeights {
    let mut s = 12345u32;
    let mut v = |n: usize| -> Vec<f32> { (0..n).map(|_| gdn_lcg(&mut s)).collect() };
    GdnWeights {
        w_qkv: v(p.qkv_dim() * p.n_embd),
        w_gate: v(p.value_dim() * p.n_embd),
        w_beta: v(p.n_v_heads * p.n_embd),
        w_alpha: v(p.n_v_heads * p.n_embd),
        conv1d: v(p.conv_dim() * p.d_conv),
        ssm_a: (0..p.n_v_heads).map(|h| -0.8 - 0.1 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.1 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 1.0 + 0.1 * i as f32).collect(),
        w_out: v(p.n_embd * p.value_dim()),
    }
}

fn gdn_core(w: &GdnWeights) -> GdnCore<'_> {
    GdnCore {
        conv1d: &w.conv1d,
        ssm_a: &w.ssm_a,
        ssm_dt: &w.ssm_dt,
        ssm_norm: &w.ssm_norm,
    }
}

/// GDN コアの並列版と逐次参照版がビット一致し、NaN/Inf 入力でも panic せず
/// 同じ分類を返すこと。
#[test]
fn gdn_par_and_ref_agree_on_edges() {
    let p = gdn_params();
    let w = gdn_weights(&p);
    let cw = gdn_core(&w);
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;

    let mut s = 999u32;
    let mut rand_vec = |n: usize| -> Vec<f32> { (0..n).map(|_| gdn_lcg(&mut s)).collect() };

    // (a) 正常な乱数入力: ビット一致。
    for _ in 0..8 {
        let qkv = rand_vec(cd);
        let z = rand_vec(vd);
        let beta = rand_vec(nv);
        let alpha = rand_vec(nv);
        let mut st_par = GdnState::new(&p);
        let mut st_ref = GdnState::new(&p);
        let y_par = forward_token_core_gate_par(
            &p,
            &cw,
            &qkv,
            &z,
            &beta,
            &alpha,
            &mut st_par,
            GateKind::Silu,
        );
        let y_ref = forward_token_core_gate_ref(
            &p,
            &cw,
            &qkv,
            &z,
            &beta,
            &alpha,
            &mut st_ref,
            GateKind::Silu,
        );
        assert_eq!(y_par.len(), vd);
        for (i, (a, b)) in y_par.iter().zip(y_ref.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "GDN par vs ref [{i}] が違う ({a:e} vs {b:e})"
            );
        }
        // 状態もビット一致。
        assert_eq!(
            st_par.ssm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            st_ref.ssm.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            st_par.conv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            st_ref.conv.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // (b) 敵対入力 (NaN / +Inf / -Inf / 極大): panic せず、par と ref の
    //     有限/非有限/NaN の分類が一致する。
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0e38, 0.0];
    for &sval in &specials {
        let mut qkv = vec![0.1f32; cd];
        qkv[0] = sval;
        let mut z = vec![0.2f32; vd];
        z[0] = sval;
        let beta = vec![sval; nv];
        let alpha = vec![sval; nv];
        let mut st_par = GdnState::new(&p);
        let mut st_ref = GdnState::new(&p);
        let y_par = forward_token_core_gate_par(
            &p,
            &cw,
            &qkv,
            &z,
            &beta,
            &alpha,
            &mut st_par,
            GateKind::Sigmoid,
        );
        let y_ref = forward_token_core_gate_ref(
            &p,
            &cw,
            &qkv,
            &z,
            &beta,
            &alpha,
            &mut st_ref,
            GateKind::Sigmoid,
        );
        for (i, (a, b)) in y_par.iter().zip(y_ref.iter()).enumerate() {
            assert_eq!(a.is_nan(), b.is_nan(), "GDN 特殊値 {sval:e}: NaN 分類[{i}]");
            assert_eq!(
                a.is_infinite(),
                b.is_infinite(),
                "GDN 特殊値 {sval:e}: Inf 分類[{i}]"
            );
            if a.is_finite() && b.is_finite() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "GDN 特殊値 {sval:e}: 有限値[{i}] が違う"
                );
            }
        }
    }

    // (c) 決定性: 同一入力・同一初期状態で 2 回 -> ビット一致。
    let qkv = rand_vec(cd);
    let z = rand_vec(vd);
    let beta = rand_vec(nv);
    let alpha = rand_vec(nv);
    let run = || {
        let mut st = GdnState::new(&p);
        forward_token_core_gate_par(&p, &cw, &qkv, &z, &beta, &alpha, &mut st, GateKind::Silu)
    };
    let y1 = run();
    let y2 = run();
    assert_eq!(
        y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
