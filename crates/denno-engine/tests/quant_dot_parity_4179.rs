//! task 4179: CPU 量子化の dequant / 内積の厳密性と SIMD-vs-scalar パリティ。
//!
//! 対象は公開 API のみ (CPU のみ・合成データのみ):
//! - `kquant::dequant_row` (GGML ブロックの f32 展開)
//! - `model::moe_expert::expert_gemv_scalar` (dequant + f32 逐次内積 = 直接内積の基準)
//! - `model::moe_expert::expert_gemv_any` (実行時ディスパッチの量子化 matvec)
//!
//! 見るのは 4 点:
//! 1. 直接内積が f64 参照 `sum(dequant_row(w)[i] * x[i])` と
//!    1 / 2 / 8 ブロックの行で「絶対 1e-4 + 相対 1e-5」に収まること。
//!    同時にディスパッチ経路 (SIMD 融合カーネル) がスカラー基準と
//!    「絶対 1e-4 + 相対 1e-4」に収まること (ISA が無ければスカラーへ落ちる)。
//! 2. 全ゼロ重みブロック・全ゼロ `x` が厳密な +0.0 になること (NaN / -0.0 を出さない)。
//! 3. 極端な f16 スケール (最小正規化前の非正規 / 負 / ゼロ / f16 最大) で
//!    dequant と内積が有限のまま panic しないこと。
//! 4. ブロック長の倍数でない行長・短いブロック列が既存契約どおりに
//!    拒否されること (dequant は panic、GEMV は Err)。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えない。

use denno_engine::kquant::{dequant_row, GgmlType as T};
use denno_engine::model::moe_expert::{expert_gemv_any, expert_gemv_scalar};

/// task 4179 が名指しする型 + 公開されている K-quant。
const TARGETS: [T; 11] = [
    T::Q4_0,
    T::Q8_0,
    T::Q2_0,
    T::IQ2S,
    T::IQ3Xxs,
    T::IQ4Nl,
    T::Q2K,
    T::Q3K,
    T::Q4K,
    T::Q5K,
    T::Q6K,
];

/// 行のブロック数 (1 / 2 / 8)。
const BLOCK_COUNTS: [usize; 3] = [1, 2, 8];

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

/// f16 スケールとして解釈されるフィールドのバイト位置。
///
/// `dequant_block` の各分岐と一致させる (ここを間違えると「乱数スケール」を
/// 作ってしまい、NaN 混入の原因になる)。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    match ty {
        T::Q2K => &[80, 82],        // d, dmin
        T::Q3K => &[108],           // d は末尾
        T::Q4K | T::Q5K => &[0, 2], // d, dmin
        T::Q6K => &[208],           // d は末尾
        _ => &[0],                  // それ以外は先頭 f16 が d
    }
}

/// 乱数で埋めた 1 ブロック。スケール欄だけ `d_bits` で上書きする。
fn build_block(ty: T, d_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    for &off in f16_scale_offsets(ty) {
        b[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
    }
    b
}

/// `nblk` ブロックぶんの行 (同一ブロックを連結)。
fn build_row(ty: T, nblk: usize, d_bits: u16, rng: &mut Rng) -> Vec<u8> {
    let block = build_block(ty, d_bits, rng);
    let mut row = Vec::with_capacity(nblk * block.len());
    for _ in 0..nblk {
        row.extend_from_slice(&block);
    }
    row
}

// ---------------------------------------------------------------------------
// 比較ヘルパ
// ---------------------------------------------------------------------------

/// f64 真値との比較 (直接内積用・厳しめ)。f32 の逐次加算だけの丸め差を見る。
#[track_caller]
fn assert_close_tight(got: f32, want: f64, ctx: &str) {
    assert!(got.is_finite(), "{ctx}: 出力が有限でない: {got:e}");
    let abs = (got as f64 - want).abs();
    let rel = if want != 0.0 { abs / want.abs() } else { 0.0 };
    let tol = 1e-4 + 1e-5 * got.abs() as f64;
    assert!(
        abs <= tol || rel <= 1e-5,
        "{ctx}: got={got:e} want(f64)={want:e} |diff|={abs:e} rel={rel:e} tol={tol:e}"
    );
}

/// SIMD 経路とスカラー基準の比較 (累積順・FMA の差を許す)。
#[track_caller]
fn assert_close_dispatch(got: f32, want: f32, ctx: &str) {
    assert!(got.is_finite(), "{ctx}: 出力が有限でない: {got:e}");
    assert!(want.is_finite(), "{ctx}: 基準が有限でない: {want:e}");
    let abs = (got as f64 - want as f64).abs();
    let rel = if want != 0.0 {
        abs / want.abs() as f64
    } else {
        0.0
    };
    let tol = 1e-4 + 1e-4 * got.abs() as f64;
    assert!(
        abs <= tol || rel <= 1e-4,
        "{ctx}: SIMD={got:e} scalar={want:e} |diff|={abs:e} rel={rel:e} tol={tol:e}"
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

/// 1 行だけの GEMV を回す。
fn gemv_one(ty: T, row_blocks: &[u8], x: &[f32], dispatch: bool, ctx: &str) -> f32 {
    let n = x.len();
    let mut out = vec![0f32; 1];
    let res = if dispatch {
        expert_gemv_any(ty, row_blocks, n, 1, x, &mut out)
    } else {
        expert_gemv_scalar(ty, row_blocks, n, 1, x, &mut out)
    };
    res.unwrap_or_else(|e| panic!("{ctx}: GEMV 失敗: {e}"));
    out[0]
}

// ---------------------------------------------------------------------------
// 1. 直接内積 vs f64 参照 / SIMD vs スカラー
// ---------------------------------------------------------------------------

#[test]
fn direct_dot_matches_f64_dequant_reference_and_simd_matches_scalar() {
    let mut rng = Rng::new(0x4179_0001);
    let mut compared = 0usize;
    let mut worst_rel = 0f64;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for &nblk in &BLOCK_COUNTS {
            let n = nblk * bs;
            let row = build_row(ty, nblk, 0x2000, &mut rng); // d = 2^-7
            assert_eq!(row.len(), nblk * ts, "{}: 行バイト数", ty.name());
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();

            // 直接内積 (dequant + 逐次 dot) は f64 参照に厳しく一致する。
            let scalar = gemv_one(ty, &row, &x, false, &format!("{} nblk={nblk}", ty.name()));
            let truth = f64_dot(ty, &row, &x, n);
            assert_close_tight(
                scalar,
                truth,
                &format!("{} nblk={nblk} 直接内積 vs f64", ty.name()),
            );

            // ディスパッチ経路 (SIMD 融合 or スカラー) はスカラー基準に一致する。
            let any = gemv_one(ty, &row, &x, true, &format!("{} nblk={nblk}", ty.name()));
            assert_close_dispatch(
                any,
                scalar,
                &format!("{} nblk={nblk} dispatch vs scalar", ty.name()),
            );

            // 縮退していないこと (全 0 なら一致しても意味が無い)。
            assert!(
                scalar != 0.0,
                "{} nblk={nblk}: 出力が 0 (テストが縮退している)",
                ty.name()
            );

            if truth != 0.0 && truth.abs() > 1e-2 {
                let rel = (scalar as f64 - truth).abs() / truth.abs();
                if rel > worst_rel {
                    worst_rel = rel;
                }
            }
            compared += 1;
        }
    }
    assert_eq!(
        compared,
        TARGETS.len() * BLOCK_COUNTS.len(),
        "比較した (型, 行長) の数"
    );
    assert!(
        worst_rel < 1e-5,
        "直接内積の最大相対誤差 {worst_rel:e} が緩すぎる"
    );
    eprintln!("4179: 直接内積の最大相対誤差 {worst_rel:e} ({compared} ケース)");
}

// ---------------------------------------------------------------------------
// 2. 全ゼロ重み / 全ゼロ x
// ---------------------------------------------------------------------------

#[test]
fn zero_weights_and_zero_x_produce_exact_positive_zero() {
    let mut rng = Rng::new(0x4179_0002);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let nblk = 2usize;
        let n = nblk * bs;
        let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();

        // (a) 全ゼロ重みブロック + 非ゼロ x。
        let zeros = vec![0u8; nblk * ts];
        for dispatch in [false, true] {
            let got = gemv_one(
                ty,
                &zeros,
                &x,
                dispatch,
                &format!("{} 全ゼロ重み", ty.name()),
            );
            assert!(
                got.is_finite(),
                "{}: 全ゼロ重みで非有限 ({got:e})",
                ty.name()
            );
            assert_eq!(
                got.to_bits(),
                0,
                "{} (dispatch={dispatch}): 全ゼロ重みが厳密な +0.0 でない (bits={:#010x})",
                ty.name(),
                got.to_bits()
            );
        }
        // dequant は数値としてのゼロ。-0.0 は ggml の `(q - 8) * d` などで
        // 0.0 に負の整数を掛けた結果そのもので、リファレンス (ggml) と
        // ビット一致する正当な値なので符号は契約に含めない。
        for (i, v) in dequant_row(ty, &zeros, n).iter().enumerate() {
            assert!(
                v.is_finite(),
                "{}: 全ゼロ重み dequant[{i}] が非有限",
                ty.name()
            );
            assert!(
                *v == 0.0,
                "{}: 全ゼロ重み dequant[{i}] が数値のゼロでない ({v:e})",
                ty.name()
            );
        }

        // (b) 非ゼロ重み + 全ゼロ x。
        let row = build_row(ty, nblk, 0x2000, &mut rng);
        let zero_x = vec![0f32; n];
        for dispatch in [false, true] {
            let got = gemv_one(
                ty,
                &row,
                &zero_x,
                dispatch,
                &format!("{} 全ゼロ x", ty.name()),
            );
            assert!(
                got.is_finite(),
                "{}: 全ゼロ x で非有限 ({got:e})",
                ty.name()
            );
            assert_eq!(
                got.to_bits(),
                0,
                "{} (dispatch={dispatch}): 全ゼロ x が厳密な +0.0 でない (bits={:#010x})",
                ty.name(),
                got.to_bits()
            );
        }

        // (c) 全ゼロ重み + 全ゼロ x。
        let got = gemv_one(ty, &zeros, &zero_x, false, &format!("{} 全ゼロ", ty.name()));
        assert_eq!(
            got.to_bits(),
            0,
            "{}: 全ゼロ×全ゼロが +0.0 でない",
            ty.name()
        );

        checked += 1;
    }
    assert_eq!(checked, TARGETS.len(), "検査した型の数");
}

// ---------------------------------------------------------------------------
// 3. 極端な f16 スケール
// ---------------------------------------------------------------------------

#[test]
fn extreme_finite_f16_scales_stay_finite_and_zero_scale_is_zero() {
    // 0x0001 = f16 最小の正 (非正規, 2^-24), 0xB800 = -0.5,
    // 0x0000 = +0.0, 0x7BFF = f16 最大有限 (65504)。
    let cases: [(&str, u16); 4] = [
        ("subnormal_min", 0x0001),
        ("negative", 0xb800),
        ("zero", 0x0000),
        ("max_finite", 0x7bff),
    ];
    let mut rng = Rng::new(0x4179_0003);
    let mut checked = 0usize;

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let nblk = 2usize;
        let n = nblk * bs;

        for (name, bits) in cases {
            let row = build_row(ty, nblk, bits, &mut rng);
            assert_eq!(row.len(), nblk * ts, "{}: {name} 行バイト数", ty.name());

            // dequant は panic せず有限。
            let w = dequant_row(ty, &row, n);
            assert_eq!(w.len(), n, "{}: {name} dequant 出力長", ty.name());
            for (i, v) in w.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "{} / {name} dequant[{i}]: 有限スケールで非有限 ({v:e})",
                    ty.name()
                );
            }

            // スカラー内積も有限。
            let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let scalar = gemv_one(ty, &row, &x, false, &format!("{} / {name}", ty.name()));
            assert!(
                scalar.is_finite(),
                "{} / {name}: 有限スケールで内積が非有限 ({scalar:e})",
                ty.name()
            );

            // スケールが +0.0 なら (K-quant の dmin も 0 なので) 全要素が数値の
            // ゼロ。-0.0 は ggml の式どおり (`(q - 8) * 0.0` など) なので符号は
            // 契約に含めない。内積は +0.0 になる。
            if bits == 0x0000 {
                for (i, v) in w.iter().enumerate() {
                    assert!(
                        v.is_finite(),
                        "{} / ゼロスケール dequant[{i}] が非有限",
                        ty.name()
                    );
                    assert!(
                        *v == 0.0,
                        "{} / ゼロスケール dequant[{i}] が数値のゼロでない ({v:e})",
                        ty.name()
                    );
                }
                assert_eq!(
                    scalar.to_bits(),
                    0,
                    "{} / ゼロスケールの内積が +0.0 でない (bits={:#010x})",
                    ty.name(),
                    scalar.to_bits()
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
// 4. 非整列行長 / 短いブロック列の拒否
// ---------------------------------------------------------------------------

#[test]
fn unaligned_rows_and_short_buffers_are_rejected() {
    let mut rng = Rng::new(0x4179_0004);

    // dequant の panic メッセージをテスト出力に出さない。
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        // (a) 行長がブロック長の倍数でない → dequant は panic。
        let bad_n = 2 * bs + 1;
        let bad_blocks = vec![0u8; 2 * ts];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dequant_row(ty, &bad_blocks, bad_n);
        }));
        assert!(
            r.is_err(),
            "{}: 非整列 n={bad_n} (bs={bs}) の dequant が拒否されなかった",
            ty.name()
        );

        // (b) ブロック列が短い → dequant は panic。
        let good_n = 2 * bs;
        let short = vec![0u8; 2 * ts - 1];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dequant_row(ty, &short, good_n);
        }));
        assert!(
            r.is_err(),
            "{}: 短いブロック列 ({} バイト, 期待 {}) の dequant が拒否されなかった",
            ty.name(),
            short.len(),
            2 * ts
        );

        // (c) GEMV は同じ条件を Err で返す (panic しない)。
        let x = vec![0f32; bad_n];
        let mut out = vec![0f32; 1];
        assert!(
            expert_gemv_scalar(ty, &bad_blocks, bad_n, 1, &x, &mut out).is_err(),
            "{}: 非整列 n={bad_n} の GEMV が Err でない",
            ty.name()
        );
        assert!(
            expert_gemv_any(ty, &bad_blocks, bad_n, 1, &x, &mut out).is_err(),
            "{}: 非整列 n={bad_n} のディスパッチ GEMV が Err でない",
            ty.name()
        );

        let x_ok = vec![0f32; good_n];
        assert!(
            expert_gemv_scalar(ty, &short, good_n, 1, &x_ok, &mut out).is_err(),
            "{}: 短いブロック列の GEMV が Err でない",
            ty.name()
        );

        // (d) n_in=0 も Err (0 除算・空行を静かに通さない)。
        assert!(
            expert_gemv_scalar(ty, &[], 0, 1, &[], &mut out).is_err(),
            "{}: n_in=0 の GEMV が Err でない",
            ty.name()
        );

        // 予期しない panic が出ないことを確かめるためのダミー利用。
        let _ = rng.byte();
    }

    std::panic::set_hook(prev);
}
