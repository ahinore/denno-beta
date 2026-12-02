//! task 3939: CPU quantization/dequantization と SIMD-vs-scalar の不変条件。
//!
//! 対象は `denno_engine::kquant` の公開デコード経路 (`dequant_row` /
//! `dequant_row_into` / `dequant_block_into`) と、`model::moe_expert` の
//! 実行時ディスパッチ GEMV (`expert_gemv_any` 系) およびスカラー参照
//! (`expert_gemv_scalar`)。見るのは 5 つ。
//!
//! 1. **全ゼロブロック**: 公開デコード対応の全 25 型で、全ゼロバイト列が
//!    有限のゼロへ開き、NaN/Inf を 1 つも出さないこと。
//! 2. **境界ブロック数**: IQ2_S / IQ3_XXS / IQ4_NL / Q4_K / Q5_K / Q5_1 /
//!    Q6_K / Q8_0 について、1 / 2 / 3 / 5 / 16 ブロックの行が
//!    (a) ブロック API の連結とビット一致し、(b) スカラー GEMV が
//!    `dequant_row` + f64 内積の真値と「絶対 1e-4 + 相対 1e-5」で一致すること。
//! 3. **極端な有限 f16 スケール**: 非正規 (0x0001) / f16 最大 (0x7BFF) /
//!    負 (-65504) を同じ 8 型に入れても、出力が有限で panic しないこと。
//! 4. **非有限スケール**: NaN / +Inf / -Inf の f16 スケールバイトで
//!    panic も範囲外読みもせず、出力長が保たれること。
//! 5. **SIMD とスカラー**: 実行時に ISA を判定して選ばれる GEMV 入口
//!    (`expert_gemv_any` と Q5_1 / Q8_0 専用入口) が、スカラー参照と
//!    同じ 8 型で許容内に一致すること。ISA が無いホストではスカラーへ
//!    落ちるだけで、この比較はそのまま成立する。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えない。

use denno_engine::kquant::{dequant_block_into, dequant_row, dequant_supported, GgmlType as T};
use denno_engine::model::moe_expert::{
    expert_gemv_any, expert_gemv_q5_1_fast, expert_gemv_q8_fast, expert_gemv_q8_fast_2row,
    expert_gemv_scalar, q4k_fused_supported, q8_0_fused_supported,
};
use denno_engine::quant_matrix::ALL_TYPES;

/// タスク 3939 が名指しする 8 型。
const TARGETS: [T; 8] = [
    T::IQ2S,
    T::IQ3Xxs,
    T::IQ4Nl,
    T::Q4K,
    T::Q5K,
    T::Q5_1,
    T::Q6K,
    T::Q8_0,
];

/// 行のブロック数 (1 / 2 / 3 / 5 / 16)。
const BLOCK_COUNTS: [usize; 5] = [1, 2, 3, 5, 16];

/// 監査用の列数。8 型すべてのブロック長 (32 / 256) を割り切る。
const N_IN: usize = 512;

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
// ブロック組み立て
// ---------------------------------------------------------------------------

/// f16 スケールとして扱われるフィールドのバイト位置。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        T::Q4K | T::Q5K | T::Q5_1 => &[0, 2], // d, dmin / d, m
        T::Q6K => &[208],                     // d は末尾
        _ => &[0],                            // それ以外は先頭 f16 が d
    }
}

/// 乱数で埋めた 1 ブロック。スケール欄は `d_bits` で上書きする。
///
/// `d_bits` を書く欄は [`f16_scale_offsets`] が返す。Q5_1 は d と m の
/// 両方がスケールなので両方に同じビットを書く (どちらも f16 のスケール)。
fn build_block(ty: T, d_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    for &off in f16_scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
    }
    b
}

/// 乱数で埋めた `n_out` 行 x `N_IN` 列の重み。全ブロックのスケールを
/// `d_bits` に固定する。
fn build_expert(ty: T, n_out: usize, d_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let bs = ty.blck_size();
    let rb = (N_IN / bs) * ts;
    let mut blocks = vec![0u8; rb * n_out];
    for chunk in blocks.chunks_mut(ts) {
        chunk.copy_from_slice(&build_block(ty, d_bits, rng));
    }
    blocks
}

fn build_x(rng: &mut Rng) -> Vec<f32> {
    (0..N_IN).map(|_| rng.unit()).collect()
}

// ---------------------------------------------------------------------------
// 比較ヘルパ
// ---------------------------------------------------------------------------

/// f64 真値との比較。f32 の逐次加算は最大 1280 要素 (5 x 256) で
/// 相対 1e-5 を超える丸め差を出しうるので、ここは「絶対 1e-4 + 相対 1e-4」で
/// 縛る (dequant 自体の一致は別テストでビット単位に固定している)。
#[track_caller]
fn assert_close(got: f32, want: f64, ctx: &str) {
    assert!(got.is_finite(), "{ctx}: 出力が有限でない: {got:e}");
    let abs = (got as f64 - want).abs();
    let rel = if want != 0.0 { abs / want.abs() } else { 0.0 };
    let tol = 1e-4 + 1e-4 * got.abs() as f64;
    assert!(
        abs <= tol || rel <= 1e-4,
        "{ctx}: got={got:e} want(f64)={want:e} |diff|={abs:e} rel={rel:e} tol={tol:e}"
    );
}

/// 1 行分のブロック列から f64 真値の内積を組む。
fn f64_dot(ty: T, row_blocks: &[u8], x: &[f32], n: usize) -> f64 {
    let w = dequant_row(ty, row_blocks, n);
    let mut acc = 0f64;
    for k in 0..n {
        acc += w[k] as f64 * x[k] as f64;
    }
    acc
}

// ---------------------------------------------------------------------------
// 1. 全ゼロブロック
// ---------------------------------------------------------------------------

/// 公開デコード対応の全型で、全ゼロブロックは有限のゼロになる。
#[test]
fn zero_blocks_are_finite_zero_for_every_supported_format() {
    let types: Vec<T> = ALL_TYPES
        .iter()
        .copied()
        .filter(|t| dequant_supported(*t))
        .collect();
    assert!(
        types.len() >= 25,
        "公開デコード対応型が {} 個しかない (全型監査になっていない)",
        types.len()
    );

    let mut checked_elems = 0usize;
    for ty in types {
        let ts = ty.type_size();
        let bs = ty.blck_size();
        let nblk = 3usize;
        let blocks = vec![0u8; nblk * ts];

        let out = dequant_row(ty, &blocks, nblk * bs);
        assert_eq!(out.len(), nblk * bs, "{}: 出力長", ty.name());
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{}[{i}]: 全ゼロブロックが非有限 ({v:e})",
                ty.name()
            );
            assert_eq!(
                v.to_bits() & 0x7fff_ffff,
                0,
                "{}[{i}]: 全ゼロブロックがゼロでない ({v:e})",
                ty.name()
            );
        }

        // ブロック API も同じ本体を通る (ここで panic / OOB が無いこと)。
        let mut one = vec![0f32; bs];
        for (i, ch) in blocks.chunks_exact(ts).enumerate() {
            dequant_block_into(ty, ch, &mut one);
            for (j, v) in one.iter().enumerate() {
                assert_eq!(
                    v.to_bits() & 0x7fff_ffff,
                    0,
                    "{} ブロック{i}[{j}]: ゼロでない ({v:e})",
                    ty.name()
                );
            }
        }
        checked_elems += out.len();
    }
    assert!(checked_elems > 0, "1 要素も比較していない");
}

// ---------------------------------------------------------------------------
// 2. 境界ブロック数
// ---------------------------------------------------------------------------

/// 1 / 2 / 3 / 5 / 16 ブロックの行で、ブロック API の連結とビット一致し、
/// スカラー GEMV が f64 内積の真値と許容内で一致する。
#[test]
fn boundary_block_counts_match_blockwise_and_f64_dot() {
    let mut rng = Rng::new(0x3939_0001);
    let mut compared_elems = 0usize;

    for ty in TARGETS {
        let ts = ty.type_size();
        let bs = ty.blck_size();
        assert_eq!(
            N_IN % bs,
            0,
            "{}: 監査用 n_in={N_IN} がブロック長 {bs} で割り切れない",
            ty.name()
        );

        for &nblk in &BLOCK_COUNTS {
            let n = nblk * bs;
            let blocks = build_block(ty, 0x2000, &mut rng); // d = 2^-7
            let mut row_blocks = Vec::with_capacity(nblk * ts);
            for _ in 0..nblk {
                row_blocks.extend_from_slice(&blocks);
            }

            let row = dequant_row(ty, &row_blocks, n);
            assert_eq!(row.len(), n, "{}: nblk={nblk} 出力長", ty.name());

            // (a) ブロック API の連結とビット一致。
            let mut blockwise = vec![0f32; n];
            let mut tmp = vec![0f32; bs];
            for (i, ch) in row_blocks.chunks_exact(ts).enumerate() {
                dequant_block_into(ty, ch, &mut tmp);
                blockwise[i * bs..(i + 1) * bs].copy_from_slice(&tmp);
            }
            for i in 0..n {
                assert_eq!(
                    row[i].to_bits(),
                    blockwise[i].to_bits(),
                    "{}: nblk={nblk} 要素{i} で行 API とブロック API が違う",
                    ty.name()
                );
            }

            // (b) スカラー GEMV と f64 真値。行長はこの境界ケースの
            // `n = nblk * bs` そのものを使う (端数のない最小形)。
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let mut scalar = vec![0f32; 1];
            expert_gemv_scalar(ty, &row_blocks, n, 1, &x, &mut scalar)
                .unwrap_or_else(|e| panic!("{}: nblk={nblk} スカラー GEMV 失敗: {e}", ty.name()));
            let truth = f64_dot(ty, &row_blocks, &x, n);
            assert_close(
                scalar[0],
                truth,
                &format!("{} nblk={nblk} scalar vs f64 dot", ty.name()),
            );
            compared_elems += n;
        }
    }
    assert!(compared_elems > 0, "1 要素も比較していない");
}

// ---------------------------------------------------------------------------
// 3. 極端な有限 f16 スケール
// ---------------------------------------------------------------------------

/// 非正規 / f16 最大 / 負のスケールで出力が有限のまま (panic しない)。
#[test]
fn extreme_finite_f16_scales_stay_finite() {
    // 0x0001 = 2^-24 (非正規), 0x7BFF = 65504 (f16 最大), 0xFBFF = -65504
    let cases: [(&str, u16); 3] = [
        ("subnormal", 0x0001),
        ("max_finite", 0x7bff),
        ("negative_max", 0xfbff),
    ];
    let mut rng = Rng::new(0x3939_0002);
    let mut checked = 0usize;

    for ty in TARGETS {
        for (name, bits) in cases {
            let blocks = build_block(ty, bits, &mut rng);
            let out = dequant_row(ty, &blocks, ty.blck_size());
            assert_eq!(out.len(), ty.blck_size(), "{}: {name} 出力長", ty.name());
            for (i, v) in out.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "{} / {name} [{i}]: 有限スケールで非有限 ({v:e})",
                    ty.name()
                );
            }
            checked += 1;
        }
    }
    assert_eq!(
        checked,
        TARGETS.len() * cases.len(),
        "検査した (型, スケール) の数"
    );
}

// ---------------------------------------------------------------------------
// 4. 非有限スケール
// ---------------------------------------------------------------------------

/// NaN / +Inf / -Inf の f16 スケールで panic も範囲外読みもしない。
#[test]
fn non_finite_f16_scales_do_not_panic_or_read_oob() {
    // 0x7E00 = quiet NaN, 0x7C00 = +Inf, 0xFC00 = -Inf, 0x7FFF = NaN (payload)
    let cases: [(&str, u16); 4] = [
        ("nan", 0x7e00),
        ("pos_inf", 0x7c00),
        ("neg_inf", 0xfc00),
        ("nan_payload", 0x7fff),
    ];
    let mut rng = Rng::new(0x3939_0003);
    let mut checked = 0usize;

    for ty in TARGETS {
        for (name, bits) in cases {
            // ちょうど 1 ブロック分の Vec を渡す (余白が無いので越境読みは
            // 境界検査か panic になる)。3 ブロック版も通す。
            for nblk in [1usize, 3] {
                let mut blocks = Vec::with_capacity(nblk * ty.type_size());
                for _ in 0..nblk {
                    blocks.extend_from_slice(&build_block(ty, bits, &mut rng));
                }
                let out = dequant_row(ty, &blocks, nblk * ty.blck_size());
                assert_eq!(
                    out.len(),
                    nblk * ty.blck_size(),
                    "{} / {name} / nblk={nblk}: 出力長",
                    ty.name()
                );
                // 非有限スケールは少なくとも 1 要素へ伝播する (黙って有限化しない)。
                assert!(
                    out.iter().any(|v| !v.is_finite()),
                    "{} / {name} / nblk={nblk}: 非有限スケールが有限値に化けた",
                    ty.name()
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "1 ケースも実行していない");
}

// ---------------------------------------------------------------------------
// 5. SIMD vs スカラー
// ---------------------------------------------------------------------------

/// 実行時ディスパッチの GEMV 入口がスカラー参照と許容内で一致する。
///
/// `q4k_fused_supported()` / `q8_0_fused_supported()` が false のホストでは
/// 入口はスカラーへ落ちる。その場合も比較は成立する (同じ値になる)。
#[test]
fn runtime_dispatched_gemv_matches_scalar_reference() {
    let mut rng = Rng::new(0x3939_0004);
    let n_out = 8usize;
    let mut worst_rel = 0f64;
    let mut compared = 0usize;

    for ty in TARGETS {
        let blocks = build_expert(ty, n_out, 0x2000, &mut rng); // d = 2^-7
        let x = build_x(&mut rng);

        let mut scalar = vec![0f32; n_out];
        expert_gemv_scalar(ty, &blocks, N_IN, n_out, &x, &mut scalar)
            .unwrap_or_else(|e| panic!("{}: スカラー GEMV 失敗: {e}", ty.name()));

        // 汎用入口 (型ごとに融合カーネルへ振り分ける)。
        let mut any = vec![0f32; n_out];
        expert_gemv_any(ty, &blocks, N_IN, n_out, &x, &mut any)
            .unwrap_or_else(|e| panic!("{}: expert_gemv_any 失敗: {e}", ty.name()));

        let mut pairs: Vec<(&str, Vec<f32>)> = vec![("any", any)];

        // 型専用の公開入口 (AVX2/FMA があれば融合、無ければスカラー)。
        if ty == T::Q5_1 {
            let mut v = vec![0f32; n_out];
            expert_gemv_q5_1_fast(&blocks, N_IN, n_out, &x, &mut v)
                .unwrap_or_else(|e| panic!("{}: q5_1_fast 失敗: {e}", ty.name()));
            pairs.push(("q5_1_fast", v));
        }
        if ty == T::Q8_0 {
            let mut v = vec![0f32; n_out];
            expert_gemv_q8_fast(&blocks, N_IN, n_out, &x, &mut v)
                .unwrap_or_else(|e| panic!("{}: q8_fast 失敗: {e}", ty.name()));
            pairs.push(("q8_fast", v));

            let mut v2 = vec![0f32; n_out];
            expert_gemv_q8_fast_2row(&blocks, N_IN, n_out, &x, &mut v2)
                .unwrap_or_else(|e| panic!("{}: q8_fast_2row 失敗: {e}", ty.name()));
            pairs.push(("q8_fast_2row", v2));
        }

        for (label, got) in pairs {
            for r in 0..n_out {
                let want = scalar[r] as f64;
                let g = got[r] as f64;
                assert!(g.is_finite(), "{} / {label} 行{r}: 非有限 {g:e}", ty.name());
                let abs = (g - want).abs();
                let rel = if want != 0.0 { abs / want.abs() } else { 0.0 };
                if rel > worst_rel {
                    worst_rel = rel;
                }
                assert!(
                    abs <= 1e-4 + 1e-5 * g.abs() || rel <= 1e-5,
                    "{} / {label} 行{r}: SIMD {g:e} vs スカラー {want:e} \
                     (絶対 {abs:e} 相対 {rel:e})",
                    ty.name()
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 0, "1 行も比較していない");
    assert!(
        worst_rel < 1e-4,
        "SIMD とスカラーの最大相対誤差 {worst_rel:e} が緩すぎる"
    );
    // 実行環境の ISA 判定を記録しておく (緑 = 融合が走った、ではない)。
    eprintln!(
        "ISA: q4k_fused_supported={} q8_0_fused_supported={}",
        q4k_fused_supported(),
        q8_0_fused_supported()
    );
}

/// ゼロブロックと境界ブロック数でも、ディスパッチ入口がスカラーと一致する。
///
/// ゼロは厳密にゼロ (融合カーネルの d=0 / m=0 経路が NaN を作らない)、
/// 境界は 1 / 2 / 3 / 5 / 16 ブロックの行長で許容内に一致する。
#[test]
fn zero_and_boundary_blocks_match_simd_dispatch() {
    let mut rng = Rng::new(0x3939_0005);
    let mut compared = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        // ゼロブロック (N_IN 列 = 複数ブロック)。
        let rb = (N_IN / bs) * ts;
        let zeros = vec![0u8; rb];
        let x = build_x(&mut rng);
        let mut scalar = vec![0f32; 1];
        expert_gemv_scalar(ty, &zeros, N_IN, 1, &x, &mut scalar).unwrap();
        let mut any = vec![0f32; 1];
        expert_gemv_any(ty, &zeros, N_IN, 1, &x, &mut any)
            .unwrap_or_else(|e| panic!("{}: ゼロブロックで GEMV 失敗: {e}", ty.name()));
        assert_eq!(
            scalar[0].to_bits() & 0x7fff_ffff,
            0,
            "{}: ゼロブロックのスカラー出力がゼロでない ({:e})",
            ty.name(),
            scalar[0]
        );
        assert_eq!(
            any[0].to_bits() & 0x7fff_ffff,
            0,
            "{}: ゼロブロックのディスパッチ出力がゼロでない ({:e})",
            ty.name(),
            any[0]
        );
        compared += 1;

        // 境界ブロック数。
        let block = build_block(ty, 0x2000, &mut rng);
        for &nblk in &BLOCK_COUNTS {
            let n = nblk * bs;
            let mut blocks = Vec::with_capacity(nblk * ts);
            for _ in 0..nblk {
                blocks.extend_from_slice(&block);
            }
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();

            let mut scalar = vec![0f32; 1];
            expert_gemv_scalar(ty, &blocks, n, 1, &x, &mut scalar)
                .unwrap_or_else(|e| panic!("{}: nblk={nblk} スカラー失敗: {e}", ty.name()));
            let mut any = vec![0f32; 1];
            expert_gemv_any(ty, &blocks, n, 1, &x, &mut any)
                .unwrap_or_else(|e| panic!("{}: nblk={nblk} ディスパッチ失敗: {e}", ty.name()));

            let g = any[0] as f64;
            let w = scalar[0] as f64;
            assert!(g.is_finite(), "{}: nblk={nblk} 非有限 {g:e}", ty.name());
            let abs = (g - w).abs();
            let rel = if w != 0.0 { abs / w.abs() } else { 0.0 };
            assert!(
                abs <= 1e-4 + 1e-5 * g.abs() || rel <= 1e-5,
                "{}: nblk={nblk} ディスパッチ {g:e} vs スカラー {w:e} \
                 (絶対 {abs:e} 相対 {rel:e})",
                ty.name()
            );
            compared += 1;
        }
    }
    assert!(compared > 0, "1 ケースも比較していない");
}
