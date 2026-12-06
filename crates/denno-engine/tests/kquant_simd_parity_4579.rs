//! task 4579: CPU kquant dequant / quantized dot-product の SIMD-vs-scalar
//! パリティと境界監査 (UD-IQ3_XXS / UD-Q4_K_XL が使う型)。
//!
//! `crates/denno-engine/src/kquant.rs` のスカラー dequant を**基準**に、
//! `model::moe_expert` の AVX2 / AVX-512 融合カーネル (実行時ディスパッチ) が
//! 同じブロックから同じ値を出すことを見る。CPU のみ・合成データのみ・
//! 外部コードは読まない。
//!
//! 見るのは 5 点:
//! 1. one-hot 入力の GEMV が `dequant_row` の要素値と 1 要素ずつ一致する
//!    (SIMD カーネルが格子・符号・スケールを 1 要素でも取り違えていたら落ちる)。
//! 2. ランダム入力の内積で SIMD とスカラー基準が許容内で一致する
//!    (行数 1/2/3/5/7、列数は型のブロック長の倍数で 256 の倍数に限らない)。
//! 3. 極端な f16 スケール (+Inf / -Inf / NaN / -0.0 / 最小非正規 / 全 0xFF) で
//!    panic せず、値の分類が定義どおり (ゼロスケールはゼロ、NaN は NaN 等)。
//! 4. 非整列バッファ (1 バイトずらしたスライス) が整列版とビット一致する。
//! 5. ゼロ長スライス・非倍数長・短いブロック列が契約どおりに扱われる
//!    (dequant は空 / panic、checked API と GEMV は Err)。
//!
//! 対象型は UD-IQ3_XXS と UD-Q4_K_XL が実際に混ぜる 9 型
//! (IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0, Q4_K, Q6_K, Q8_0)。
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えない。

use denno_engine::kquant::{
    dequant_block_into, dequant_row, dequant_row_checked, row_bytes_checked, GgmlType as T,
};
use denno_engine::model::moe_expert::{expert_gemv_any, expert_gemv_scalar};

/// UD-IQ3_XXS / UD-Q4_K_XL が混ぜる CPU 量子型。
const TARGETS: [T; 9] = [
    T::IQ2S,
    T::IQ3Xxs,
    T::IQ3S,
    T::IQ4Nl,
    T::IQ4Xs,
    T::Q2_0,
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
        // [-1, 1)
        let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (2.0 * v - 1.0) as f32
    }
}

// ---------------------------------------------------------------------------
// ブロック組み立て
// ---------------------------------------------------------------------------

/// f16 スケールとして解釈されるフィールドのバイト位置 (`dequant_block` と一致)。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        // 今回の対象型のうちスケールが先頭でないもの。
        T::Q4K => &[0, 2], // d, dmin
        T::Q6K => &[208],  // d は末尾
        _ => &[0],         // それ以外は先頭 f16 が d
    }
}

/// 乱数データ + 指定スケールの 1 ブロック。
fn build_block(ty: T, scale_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    for &off in f16_scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
    }
    b
}

/// 全 0xFF の 1 ブロック (スケールも 0xFFFF = NaN になる)。データ側の
/// 最大値を踏ませるためのもの。`scale_bits` を渡すとスケール欄だけ差し替える。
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

// ---------------------------------------------------------------------------
// 比較ヘルパ
// ---------------------------------------------------------------------------

/// f32 の積和 (長さ n) の丸め誤差の上界。`mag = Σ |w_i * x_i|` に対する
/// 相対 1e-6 + 絶対 1e-6 で、逐次加算 (最大 768 項) と SIMD のレーン分割
/// (1 レーン最大 64 項) のどちらも十分に収まる (実測の最大は 1.9e-7 * mag)。
///
/// `|truth|` 基準の相対は打ち消しで破綻する (IQ3_S は 2.4e-4 まで出る) ため、
/// 条件数を見る `Σ|w_i x_i|` 基準を使う。
fn dot_bound(mag: f64) -> f64 {
    1e-6 + 1e-6 * mag
}

/// 1 行の GEMV を回す (`dispatch = true` で実行時ディスパッチ)。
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

/// 1 ブロック (または指定ブロック数) ぶんの行を返す。
fn build_row(ty: T, nblk: usize, scale_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let mut row = Vec::new();
    for _ in 0..nblk {
        row.extend_from_slice(&build_block(ty, scale_bits, rng));
    }
    row
}

// ---------------------------------------------------------------------------
// 1. one-hot 入力: SIMD カーネルの dequant が kquant スカラーと 1 要素ずつ一致
// ---------------------------------------------------------------------------

/// one-hot の x で SIMD GEMV を回すと、その要素の重み値だけが出る
/// (`w_i * 1.0` + 0.0 の積和は丸め無し)。これを `dequant_row` の要素と比べる。
///
/// 全要素を舐めるので、格子・符号・スケール nibble・面の割り当てを取り違えた
/// SIMD カーネルは 1 要素目で落ちる。0 は符号を問わない (`+0.0 + -0.0` は
/// カーネルの横加算で +0.0 に畳まれるため)。
#[test]
fn simd_one_hot_gemv_matches_scalar_dequant_per_element() {
    let mut rng = Rng::new(0x4579_0001);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        // 通常データ (d=0.5) と全 0xFF データ (格子 index / 符号の最大値) の 2 種。
        let cases: [(&str, Vec<u8>); 2] = [
            ("random", build_block(ty, 0x3800, &mut rng)),
            ("all_ff_data", build_block_all_ff(ty, Some(0x3800))),
        ];

        for (case_name, block) in &cases {
            let want = dequant_row(ty, block, bs);
            assert_eq!(want.len(), bs, "{}: dequant 出力長", ty.name());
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
    eprintln!("4579: one-hot dequant パリティ {checked} 要素");
}

// ---------------------------------------------------------------------------
// 2. ランダム入力: 行数・列数の端数を含む SIMD-vs-scalar 内積パリティ
// ---------------------------------------------------------------------------

/// 型ごとの列数 (ブロック長の倍数。256 の倍数に限らない端数を含む)。
fn column_dims(ty: T) -> &'static [usize] {
    match ty.blck_size() {
        32 => &[32, 64, 96, 256],
        64 => &[64, 128, 192, 256],
        _ => &[256, 512, 768],
    }
}

/// このホストで融合カーネル (AVX2+FMA) が既定で選ばれるはずか。
///
/// 退避 env が明示されていれば「発火」を要求しない (テストはゲートを尊重する)。
fn fused_kernels_expected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return false;
        }
        const GATES: [&str; 8] = [
            "DENNO_Q4_DETERMINISTIC",
            "DENNO_IQ3S_FAST",
            "DENNO_IQ4XS_FAST",
            "DENNO_Q6K_FAST",
            "DENNO_Q2_0_FAST",
            "DENNO_IQ4NL_M1",
            "DENNO_IQ2S_FAST",
            "DENNO_IQ_KERNEL",
        ];
        GATES.iter().all(|k| std::env::var_os(k).is_none())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[test]
fn simd_vs_scalar_dot_parity_across_edge_shapes() {
    let mut rng = Rng::new(0x4579_0002);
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
                // 行ごとに別の乱数ブロック列 (2 行同時カーネルの端数も踏む)。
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
                    let w = dequant_row(ty, &blocks[r * nblk * ts..(r + 1) * nblk * ts], n_in);
                    // f64 真値と Σ|w_i x_i| (誤差上界の基準)。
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
                    // SIMD はスカラーより悪化しない (誤差が基準の誤差 + 上界以内)。
                    assert!(
                        e_v <= e_s + bound,
                        "{ctx}: SIMD 誤差 {e_v:e} がスカラー誤差 {e_s:e} より大きい"
                    );
                    // SIMD とスカラーの差も両者の上界の和以内。
                    let diff = (simd[r] as f64 - scalar[r] as f64).abs();
                    assert!(
                        diff <= 2.0 * bound,
                        "{ctx}: SIMD={:e} scalar={:e} |diff|={diff:e} > {:e}",
                        simd[r],
                        scalar[r],
                        2.0 * bound
                    );
                    // 縮退していないこと。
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
    // スカラー同士の比較に退化していないこと: AVX2+FMA があり退避 env も無ければ、
    // 全型で融合カーネルの累積順がスカラーと違う (ビット差が出る) はず。
    if fused_kernels_expected() {
        assert_eq!(
            fired.len(),
            TARGETS.len(),
            "融合カーネルが全型に発火していない (発火 {fired:?})"
        );
    }
    eprintln!(
        "4579: SIMD vs scalar {cases} 行 / 最大 |diff| {worst_abs:e} / \
         SIMD 誤差 {worst_frac:e} * mag / scalar 誤差 {worst_scalar_frac:e} * mag / \
         融合カーネル発火 {} 型 {:?}",
        fired.len(),
        fired
    );
}

// ---------------------------------------------------------------------------
// 3. 極端な f16 スケール (dequant と内積)
// ---------------------------------------------------------------------------

/// f16 の特殊値。`0xffff` は全 0xFF ブロック (スケールも NaN)。
const EXTREME_SCALES: [(&str, u16); 5] = [
    ("plus_inf", 0x7c00),
    ("minus_inf", 0xfc00),
    ("nan", 0x7e00),
    ("neg_zero", 0x8000),
    ("min_subnormal", 0x0001),
];

#[test]
fn extreme_f16_scales_dequant_is_defined_and_panic_free() {
    let mut rng = Rng::new(0x4579_0003);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        for (name, bits) in EXTREME_SCALES {
            // 乱数データ側でも踏む (スケール欄だけ差し替え)。
            let block = build_block(ty, bits, &mut rng);
            assert_eq!(block.len(), ts, "{} / {name}: ブロック長", ty.name());

            // panic しないこと (panic すればテストが落ちる)。
            let out = dequant_row(ty, &block, bs);
            assert_eq!(out.len(), bs, "{} / {name}: dequant 出力長", ty.name());

            match bits {
                // -0.0 スケール: 全要素が数値のゼロ (符号は問わない)。
                0x8000 => {
                    for (i, v) in out.iter().enumerate() {
                        assert!(
                            v.is_finite() && *v == 0.0,
                            "{} / {name}: dequant[{i}] がゼロでない ({v:e})",
                            ty.name()
                        );
                    }
                }
                // 最小非正規: 有限のまま (アンダーフローしても inf/NaN にしない)。
                0x0001 => {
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
            if bits == 0x8000 {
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
// 4. 非整列バッファ
// ---------------------------------------------------------------------------

#[test]
fn unaligned_buffers_match_aligned_slices() {
    let mut rng = Rng::new(0x4579_0004);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let nblk = 2usize;
        let row = build_row(ty, nblk, 0x3800, &mut rng);
        let want = dequant_row(ty, &row, nblk * bs);

        // 1 バイトの前置きで開始アドレスをずらす (u16/u32 の境界を跨ぐ)。
        let mut padded = vec![0xa5u8];
        padded.extend_from_slice(&row);
        padded.push(0x5a);
        let unaligned = &padded[1..1 + row.len()];
        let got = dequant_row(ty, unaligned, nblk * bs);
        assert_eq!(got.len(), want.len(), "{}: 非整列の出力長", ty.name());
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{}: 非整列 dequant[{i}] が整列版と違う",
                ty.name()
            );
        }

        // 1 ブロック API も非整列ブロックで同じ値。
        for (bi, chunk) in unaligned.chunks_exact(ts).enumerate() {
            let mut out = vec![0f32; bs];
            dequant_block_into(ty, chunk, &mut out);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    want[bi * bs + i].to_bits(),
                    "{}: 非整列ブロック {bi}[{i}] が行 API と違う",
                    ty.name()
                );
            }
        }
        checked += 1;
    }
    assert_eq!(checked, TARGETS.len(), "検査した型の数");
}

// ---------------------------------------------------------------------------
// 5. ゼロ長・非倍数長・短いブロック列
// ---------------------------------------------------------------------------

#[test]
fn zero_length_and_malformed_shapes_follow_contract() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        // (a) n=0 は空の行 (dequant も checked も Ok)。
        assert_eq!(
            dequant_row(ty, &[], 0),
            Vec::<f32>::new(),
            "{}: n=0 の dequant が空でない",
            ty.name()
        );
        assert!(
            dequant_row_checked(ty, &[], 0).is_ok(),
            "{}: n=0 の checked dequant が Ok でない",
            ty.name()
        );
        assert_eq!(
            row_bytes_checked(ty, 0),
            Some(0),
            "{}: n=0 の行バイト数",
            ty.name()
        );

        // (b) ブロック長の倍数でない n は None / Err。
        assert!(
            row_bytes_checked(ty, bs + 1).is_none(),
            "{}: 非倍数 n の row_bytes_checked が None でない",
            ty.name()
        );
        assert!(
            dequant_row_checked(ty, &vec![0u8; ts], bs + 1).is_err(),
            "{}: 非倍数 n の checked dequant が Err でない",
            ty.name()
        );

        // (c) 短いブロック列は Err (release でも panic しない)。
        assert!(
            dequant_row_checked(ty, &vec![0u8; 2 * ts - 1], 2 * bs).is_err(),
            "{}: 短いブロック列の checked dequant が Err でない",
            ty.name()
        );

        // (d) GEMV の n_in=0 / 非倍数 / 短い列は Err。
        let mut out = vec![0f32; 1];
        assert!(
            expert_gemv_scalar(ty, &[], 0, 1, &[], &mut out).is_err(),
            "{}: n_in=0 の scalar GEMV が Err でない",
            ty.name()
        );
        assert!(
            expert_gemv_any(ty, &[], 0, 1, &[], &mut out).is_err(),
            "{}: n_in=0 の SIMD GEMV が Err でない",
            ty.name()
        );
        let bad_n = bs + 1;
        let bad_x = vec![0f32; bad_n];
        assert!(
            expert_gemv_any(ty, &vec![0u8; ts], bad_n, 1, &bad_x, &mut out).is_err(),
            "{}: 非倍数 n_in の SIMD GEMV が Err でない",
            ty.name()
        );
        let short = vec![0u8; 2 * ts - 1];
        let x = vec![0f32; 2 * bs];
        assert!(
            expert_gemv_any(ty, &short, 2 * bs, 1, &x, &mut out).is_err(),
            "{}: 短い列の SIMD GEMV が Err でない",
            ty.name()
        );
    }
}
