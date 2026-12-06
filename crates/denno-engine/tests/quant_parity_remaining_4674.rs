//! task 4674: CPU 量子型の SIMD-vs-スカラー パリティと境界監査 (残りの型)。
//!
//! task 4579 が UD-IQ3_XXS / UD-Q4_K_XL の 9 型 (IQ2_S, IQ3_XXS, IQ3_S,
//! IQ4_NL, IQ4_XS, Q2_0, Q4_K, Q6_K, Q8_0) を見た。ここは**残り**の
//! Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K /
//! IQ4_NL / IQ4_XS を、同じ 3 つの観点で監査する:
//!
//! 1. `crates/denno-engine/src/kquant.rs` のスカラー dequant を基準に、
//!    `model::moe_expert` の融合カーネル (AVX2+FMA / AVX-512F、実行時
//!    ディスパッチ) が同じブロックから同じ値を出すか。one-hot 入力の GEMV で
//!    要素ごとに突き合わせ、ランダム入力の内積は f64 真値の誤差上界で見る。
//!    融合カーネルを持たない型 (Q4_0 / Q4_1 / Q5_0 / Q2_K / Q3_K) は
//!    `expert_gemv_any` がスカラー経路に落ちるので、その一致 (ビット一致) と
//!    「スカラー GEMV == dequant_row の内積」を契約として固定する。
//! 2. 敵対的な f16 スケール (0.0 / -0.0 / 最小非正規 / f16::MAX / ±Inf / NaN)
//!    で panic せず、値の分類 (ゼロ / 有限 / 非有限 / NaN) が定義どおりで、
//!    スカラーと SIMD の分類が一致すること。
//! 3. 空入力・切り詰めブロック・長さ不一致: release でも debug でも
//!    範囲外読み・整数アンダーフローを起こさず、非 panic API は Err/None、
//!    panic 契約の API は panic すること (`catch_unwind` で確認)。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えない。
//! CPU のみ・合成データのみ・外部コードは読まない。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::kquant::{
    dequant_block_into, dequant_row, dequant_row_checked, row_bytes_checked, GgmlType as T,
};
use denno_engine::model::moe_expert::{expert_gemv_any, expert_gemv_scalar};

/// この監査の対象型 (task 4579 が見ていない 12 型)。
const TARGETS: [T; 12] = [
    T::Q4_0,
    T::Q4_1,
    T::Q5_0,
    T::Q5_1,
    T::Q8_0,
    T::Q2K,
    T::Q3K,
    T::Q4K,
    T::Q5K,
    T::Q6K,
    T::IQ4Nl,
    T::IQ4Xs,
];

/// 融合カーネル (SIMD) を持つ型。`expert_gemv_any` がスカラー経路に落ちる型は
/// ここに入れない (それらは SIMD とスカラーが同一コードなので、差が出たら逆に異常)。
fn has_fused_kernel(ty: T) -> bool {
    matches!(
        ty,
        T::Q5_1 | T::Q8_0 | T::Q4K | T::Q5K | T::Q6K | T::IQ4Nl | T::IQ4Xs
    )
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
// ブロック組み立て
// ---------------------------------------------------------------------------

/// f16 スケール (または min) として解釈されるフィールドのバイト位置。
/// `dequant_block` の読み出し位置と一致させる (要素番号から引き直した値)。
fn f16_field_offsets(ty: T) -> &'static [usize] {
    match ty {
        // d が先頭、Q4_1 / Q5_1 は m も f16。
        T::Q4_1 | T::Q5_1 | T::Q4K | T::Q5K => &[0, 2],
        // Q2_K は scales[16] + qs[64] の後ろに d, dmin。
        T::Q2K => &[80, 82],
        // Q3_K は hmask[32] + qs[64] + scales[12] の後ろに d。
        T::Q3K => &[108],
        // Q6_K は ql[128] + qh[64] + scales[16] の後ろに d。
        T::Q6K => &[208],
        // それ以外は先頭 f16 が d。
        _ => &[0],
    }
}

/// 乱数データ + 指定スケールの 1 ブロック。
fn build_block(ty: T, scale_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    for &off in f16_field_offsets(ty) {
        b[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
    }
    b
}

/// 全 0xFF の 1 ブロック (データ側の最大値を踏ませる)。`scale_bits` を渡すと
/// f16 フィールドだけ差し替える。
fn build_block_all_ff(ty: T, scale_bits: Option<u16>) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b = vec![0xffu8; ts];
    if let Some(bits) = scale_bits {
        for &off in f16_field_offsets(ty) {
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

/// f32 の積和 (長さ n) の丸め誤差の上界。`mag = Σ |w_i * x_i|` に対する
/// 相対 1e-6 + 絶対 1e-6。逐次加算と 8 レーン分割のどちらも収まる
/// (4579 の実測で最大 1.9e-7 * mag)。
fn dot_bound(mag: f64) -> f64 {
    1e-6 + 1e-6 * mag
}

/// 1 行の GEMV (`dispatch = true` で実行時ディスパッチ = SIMD 側)。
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

/// 逐次加算の参照内積 (`gemv_scalar_body` と同じ `i` 昇順)。
#[inline(never)]
fn dot_seq_ref(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..x.len() {
        acc += w[i] * x[i];
    }
    acc
}

fn fused_kernels_expected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return false;
        }
        const GATES: [&str; 6] = [
            "DENNO_Q4_DETERMINISTIC",
            "DENNO_IQ4XS_FAST",
            "DENNO_Q6K_FAST",
            "DENNO_Q5K_FAST",
            "DENNO_IQ4NL_M1",
            "DENNO_IQ_KERNEL",
        ];
        GATES.iter().all(|k| std::env::var_os(k).is_none())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// 1a. one-hot 入力: SIMD カーネルの dequant が kquant スカラーと 1 要素ずつ一致
// ---------------------------------------------------------------------------

#[test]
fn simd_one_hot_gemv_matches_scalar_dequant_per_element() {
    let mut rng = Rng::new(0x4674_0001);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let cases: [(&str, Vec<u8>); 2] = [
            ("random", build_block(ty, 0x3800, &mut rng)),
            ("all_ff_data", build_block_all_ff(ty, Some(0x3800))),
        ];

        for (case_name, block) in &cases {
            let want = dequant_row(ty, block, bs);
            assert_eq!(want.len(), bs, "{}: dequant 出力長", ty.name());

            // 1 ブロック API も同じ値 (行 API とブロック API の契約)。
            let mut block_out = vec![0f32; bs];
            dequant_block_into(ty, block, &mut block_out);
            for (i, (a, b)) in block_out.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} / {case_name}: block API[{i}] が行 API と違う",
                    ty.name()
                );
            }

            for i in 0..bs {
                let mut x = vec![0f32; bs];
                x[i] = 1.0;
                let got = gemv_one(ty, block, &x, true);
                let ctx = format!("{} / {case_name} / element {i}", ty.name());
                assert!(got.is_finite(), "{ctx}: SIMD 出力が非有限 ({got:e})");
                if want[i] == 0.0 {
                    assert!(
                        got == 0.0,
                        "{ctx}: 0 を期待したが {got:e} (scalar {})",
                        want[i]
                    );
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want[i].to_bits(),
                        "{ctx}: SIMD {got:e} != scalar {:e} (bits {:#010x} vs {:#010x})",
                        want[i],
                        got.to_bits(),
                        want[i].to_bits()
                    );
                }
                checked += 1;
            }
        }
    }
    assert_eq!(
        checked,
        TARGETS.iter().map(|t| 2 * t.blck_size()).sum::<usize>(),
        "比較した要素数"
    );
    eprintln!("4674: one-hot dequant パリティ {checked} 要素");
}

// ---------------------------------------------------------------------------
// 1b. ランダム入力: 行数・列数の端数を含む SIMD-vs-scalar 内積パリティ
// ---------------------------------------------------------------------------

fn column_dims(ty: T) -> &'static [usize] {
    match ty.blck_size() {
        32 => &[32, 64, 96, 256],
        _ => &[256, 512, 768],
    }
}

#[test]
fn simd_vs_scalar_dot_parity_across_edge_shapes() {
    let mut rng = Rng::new(0x4674_0002);
    let mut cases = 0usize;
    let mut worst_abs = 0f64;
    let mut worst_frac = 0f64;
    let mut worst_scalar_frac = 0f64;
    let mut fired: Vec<&'static str> = Vec::new();

    for ty in TARGETS {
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
                expert_gemv_scalar(ty, &blocks, n_in, n_out, &x, &mut scalar)
                    .unwrap_or_else(|e| panic!("{}: scalar GEMV 失敗: {e}", ty.name()));
                expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut simd)
                    .unwrap_or_else(|e| panic!("{}: SIMD GEMV 失敗: {e}", ty.name()));

                for r in 0..n_out {
                    let ctx = format!("{} n_in={n_in} n_out={n_out} row={r}", ty.name());
                    let row = &blocks[r * nblk * ts..(r + 1) * nblk * ts];
                    let w = dequant_row(ty, row, n_in);

                    // スカラー GEMV は dequant_row の逐次内積とビット一致する契約。
                    let want = dot_seq_ref(&w, &x);
                    assert_eq!(
                        scalar[r].to_bits(),
                        want.to_bits(),
                        "{ctx}: scalar GEMV が dequant_row の逐次内積と違う \
                         ({:e} vs {:e})",
                        scalar[r],
                        want
                    );

                    let (mut truth, mut mag) = (0f64, 0f64);
                    for (a, b) in w.iter().zip(x.iter()) {
                        let p = *a as f64 * *b as f64;
                        truth += p;
                        mag += p.abs();
                    }
                    let bound = dot_bound(mag);
                    let e_s = (scalar[r] as f64 - truth).abs();
                    let e_v = (simd[r] as f64 - truth).abs();
                    assert!(
                        e_s <= bound,
                        "{ctx}: スカラー基準が f64 真値から外れる (abs {e_s:e} > {bound:e})"
                    );
                    assert!(
                        e_v <= bound,
                        "{ctx}: SIMD が f64 真値から外れる (abs {e_v:e} > {bound:e})"
                    );
                    let diff = (simd[r] as f64 - scalar[r] as f64).abs();
                    assert!(
                        diff <= 2.0 * bound,
                        "{ctx}: SIMD={:e} scalar={:e} |diff|={diff:e} > {:e}",
                        simd[r],
                        scalar[r],
                        2.0 * bound
                    );
                    assert!(
                        scalar[r] != 0.0,
                        "{ctx}: スカラー基準が 0 (テストが縮退している)"
                    );
                    if mag > 0.0 {
                        worst_scalar_frac = worst_scalar_frac.max(e_s / mag);
                        worst_frac = worst_frac.max(e_v / mag);
                    }
                    worst_abs = worst_abs.max(diff);
                    if diff != 0.0 && !fired.contains(&ty.name()) {
                        fired.push(ty.name());
                    }
                    cases += 1;
                }
            }
        }
    }

    let want_cases: usize = TARGETS
        .iter()
        .map(|t| column_dims(*t).len() * (1 + 2 + 3 + 5 + 7))
        .sum();
    assert_eq!(cases, want_cases, "比較した (型, 列, 行) の数");

    // 縮退検出: 融合カーネルがある型は必ずビット差が出る (累積順が違う)。
    // 融合カーネルが無い型は `expert_gemv_any` が同じスカラー経路なので差は出ない。
    let expected: Vec<&'static str> = if fused_kernels_expected() {
        TARGETS
            .iter()
            .filter(|t| has_fused_kernel(**t))
            .map(|t| t.name())
            .collect()
    } else {
        Vec::new()
    };
    assert_eq!(
        fired, expected,
        "融合カーネルの発火集合が想定と違う (AVX2+FMA と退避 env の状態を確認)"
    );
    eprintln!(
        "4674: SIMD vs scalar {cases} 行 / 最大 |diff| {worst_abs:e} / \
         SIMD 誤差 {worst_frac:e} * mag / scalar 誤差 {worst_scalar_frac:e} * mag / \
         融合カーネル発火 {} 型 {:?}",
        fired.len(),
        fired
    );
}

// ---------------------------------------------------------------------------
// 2. 敵対的な f16 スケール (dequant と内積)
// ---------------------------------------------------------------------------

/// f16 の特殊値。0x0001 は最小非正規、0x7bff は f16::MAX。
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
fn extreme_f16_scales_dequant_is_defined_and_panic_free() {
    let mut rng = Rng::new(0x4674_0003);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        for (name, bits) in EXTREME_SCALES {
            let block = build_block(ty, bits, &mut rng);
            assert_eq!(block.len(), ts, "{} / {name}: ブロック長", ty.name());

            // panic しないこと (panic すればテストが落ちる)。
            let out = dequant_row(ty, &block, bs);
            assert_eq!(out.len(), bs, "{} / {name}: dequant 出力長", ty.name());

            let mut block_out = vec![0f32; bs];
            dequant_block_into(ty, &block, &mut block_out);
            for (i, (a, b)) in block_out.iter().zip(out.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} / {name}: block API[{i}] が行 API と違う",
                    ty.name()
                );
            }

            match bits {
                // ±0 スケール (min も 0): 全要素が数値のゼロ (符号は問わない)。
                0x0000 | 0x8000 => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_finite() && *v == 0.0,
                            "{} / {name}: dequant[{i}] がゼロでない ({v:e})",
                            ty.name()
                        );
                    }
                }
                // 最小非正規 / f16::MAX: 有限のまま (inf/NaN にしない)。
                0x0001 | 0x7bff => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_finite(),
                            "{} / {name}: dequant[{i}] が非有限 ({v:e})",
                            ty.name()
                        );
                    }
                }
                // NaN スケール: 全要素 NaN (0 を掛けても NaN)。
                0x7e00 => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_nan(),
                            "{} / {name}: dequant[{i}] が NaN でない ({v:e})",
                            ty.name()
                        );
                    }
                }
                // ±Inf スケール: 0 との積で NaN が混ざるので「非有限」だけを要求。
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
            checked += 1;

            // 内積も panic せず、スカラーと SIMD の分類が一致すること。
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
        }

        // 全 0xFF (データ最大 + スケール 0xFFFF = NaN): dequant も内積も panic しない。
        let all_ff = build_block_all_ff(ty, None);
        let out = dequant_row(ty, &all_ff, bs);
        assert_eq!(out.len(), bs, "{}: 全 0xFF の出力長", ty.name());
        assert!(
            out.iter().all(|v| v.is_nan()),
            "{}: 全 0xFF のスケール 0xFFFF は NaN になるはず",
            ty.name()
        );
        let x: Vec<f32> = (0..bs).map(|_| rng.unit()).collect();
        let scalar = gemv_one(ty, &all_ff, &x, false);
        let simd = gemv_one(ty, &all_ff, &x, true);
        assert!(
            scalar.is_nan(),
            "{}: 全 0xFF スカラーが NaN でない",
            ty.name()
        );
        assert!(simd.is_nan(), "{}: 全 0xFF SIMD が NaN でない", ty.name());
        checked += 1;
    }

    assert_eq!(
        checked,
        TARGETS.len() * (EXTREME_SCALES.len() + 1),
        "検査した (型, スケール) の数"
    );
}

// ---------------------------------------------------------------------------
// 3. 空入力・切り詰め・長さ不一致 (release でも debug でも)
// ---------------------------------------------------------------------------

/// panic 契約の API が実際に panic することを確認する (メッセージは黙らせる)。
fn expect_panic<F: FnOnce()>(what: &str, f: F) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let res = catch_unwind(AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    assert!(
        res.is_err(),
        "{what}: panic せずに戻った (切り詰め入力を黙って受理している)"
    );
}

#[test]
fn truncated_and_mismatched_inputs_follow_contract() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let name = ty.name();

        // (a) n=0 は空の行 (dequant も checked も Ok)。
        assert_eq!(
            dequant_row(ty, &[], 0),
            Vec::<f32>::new(),
            "{name}: n=0 の dequant が空でない"
        );
        assert!(
            dequant_row_checked(ty, &[], 0).is_ok(),
            "{name}: n=0 の checked dequant が Ok でない"
        );
        assert_eq!(
            row_bytes_checked(ty, 0),
            Some(0),
            "{name}: n=0 の行バイト数"
        );

        // (b) ブロック長の倍数でない n は None / Err。
        assert!(
            row_bytes_checked(ty, bs + 1).is_none(),
            "{name}: 非倍数 n の row_bytes_checked が None でない"
        );
        assert!(
            dequant_row_checked(ty, &vec![0u8; ts], bs + 1).is_err(),
            "{name}: 非倍数 n の checked dequant が Err でない"
        );

        // (c) 短いブロック列 (1 バイト不足 / 1 ブロック不足) は Err。
        assert!(
            dequant_row_checked(ty, &vec![0u8; ts - 1], bs).is_err(),
            "{name}: 1 バイト短い列の checked dequant が Err でない"
        );
        assert!(
            dequant_row_checked(ty, &vec![0u8; 2 * ts - 1], 2 * bs).is_err(),
            "{name}: 1 ブロック短い列の checked dequant が Err でない"
        );
        // 長すぎる列も Err (黙って読み飛ばさない)。
        assert!(
            dequant_row_checked(ty, &vec![0u8; 2 * ts + 1], 2 * bs).is_err(),
            "{name}: 1 バイト長い列の checked dequant が Err でない"
        );

        // (d) 期待バイト数が usize を溢れる n は None (checked_mul で計算)。
        let huge_blocks = usize::MAX / ts + 1;
        match bs.checked_mul(huge_blocks) {
            Some(k) => assert!(
                row_bytes_checked(ty, k).is_none(),
                "{name}: バイト数が溢れる n の row_bytes_checked が None でない"
            ),
            // k 自体が usize を溢れるなら、その n は表現できない (検査対象外)。
            None => {}
        }

        // (e) panic 契約の API は切り詰めで panic する (範囲外読みをしない)。
        expect_panic(&format!("{name}: 短い行の dequant_row"), || {
            let _ = dequant_row(ty, &vec![0u8; ts - 1], bs);
        });
        expect_panic(&format!("{name}: 短い行の dequant_row_into"), || {
            let mut out = vec![0f32; 2 * bs];
            dequant_row_into_probe(ty, &vec![0u8; 2 * ts - 1], &mut out);
        });
        expect_panic(
            &format!("{name}: 短いブロックの dequant_block_into"),
            || {
                let mut out = vec![0f32; bs];
                dequant_block_into(ty, &vec![0u8; ts - 1], &mut out);
            },
        );
        expect_panic(
            &format!("{name}: 出力長が合わない dequant_block_into"),
            || {
                let mut out = vec![0f32; bs + 1];
                dequant_block_into(ty, &vec![0u8; ts], &mut out);
            },
        );

        // (f) GEMV の入口は非 panic で Err を返す (release でも debug でも)。
        let mut out = vec![0f32; 1];
        assert!(
            expert_gemv_scalar(ty, &[], 0, 1, &[], &mut out).is_err(),
            "{name}: n_in=0 の scalar GEMV が Err でない"
        );
        assert!(
            expert_gemv_any(ty, &[], 0, 1, &[], &mut out).is_err(),
            "{name}: n_in=0 の SIMD GEMV が Err でない"
        );
        let bad_n = bs + 1;
        let bad_x = vec![0f32; bad_n];
        assert!(
            expert_gemv_any(ty, &vec![0u8; ts], bad_n, 1, &bad_x, &mut out).is_err(),
            "{name}: 非倍数 n_in の SIMD GEMV が Err でない"
        );
        let short = vec![0u8; 2 * ts - 1];
        let x = vec![0f32; 2 * bs];
        assert!(
            expert_gemv_any(ty, &short, 2 * bs, 1, &x, &mut out).is_err(),
            "{name}: 短い列の SIMD GEMV が Err でない"
        );
        // 長すぎる列 / x の長さ不一致 / out の長さ不一致も Err。
        let long = vec![0u8; 2 * ts + 1];
        assert!(
            expert_gemv_any(ty, &long, 2 * bs, 1, &x, &mut out).is_err(),
            "{name}: 長すぎる列の SIMD GEMV が Err でない"
        );
        let blocks = vec![0u8; ts];
        let x_short = vec![0f32; bs - 1];
        assert!(
            expert_gemv_any(ty, &blocks, bs, 1, &x_short, &mut out).is_err(),
            "{name}: x が短い SIMD GEMV が Err でない"
        );
        let x_ok = vec![0f32; bs];
        let mut out_long = vec![0f32; 2];
        assert!(
            expert_gemv_any(ty, &blocks, bs, 1, &x_ok, &mut out_long).is_err(),
            "{name}: out が長い SIMD GEMV が Err でない"
        );
        // 正しい形は Ok (Err 側だけを厳しくして正常系を壊していないこと)。
        let mut out1 = vec![0f32; 1];
        assert!(
            expert_gemv_any(ty, &blocks, bs, 1, &x_ok, &mut out1).is_ok(),
            "{name}: 正常な形の SIMD GEMV が Ok でない"
        );
    }
}

/// `dequant_row_into` は `kquant` から公開されているが、テスト側で名前を
/// 揃えるために薄いラッパを置く (直接呼ぶとどの API を見ているか曖昧になる)。
fn dequant_row_into_probe(ty: T, blocks: &[u8], out: &mut [f32]) {
    denno_engine::kquant::dequant_row_into(ty, blocks, out);
}
