//! task 2507: expert CPU fallback GEMV の行チャンク・全量子型・精度の監査 (CPU のみ)。
//!
//! 対象は [`denno_engine::model::moe_expert`] の CPU フォールバック入口
//! ([`expert_gemv_any`] / [`expert_gemv_any_seq`] / [`expert_gemv_any_rows`] /
//! [`expert_gemv_scalar`])。見るのは 3 つ。
//!
//! 1. **行チャンクのビット一致**: `dequant_supported` の全量子型について、
//!    行数 {1, 7, 16, 63, 64, 65, 640} で行並列入口 ([`expert_gemv_any`]) と
//!    逐次入口 ([`expert_gemv_any_seq`]) の出力が `to_bits` で一致すること。
//!    行は互いに独立なので、どの行をどのスレッドが担当しても 1 行の計算順序は
//!    変わらない (この契約が崩れていないことを固定する)。
//! 2. **行範囲 API の一致**: [`expert_gemv_any_rows`] で 640 行を細かい範囲に
//!    切っても、全行入口の同じ行の出力とビット一致すること。端数 (1 行) や
//!    チャンク境界がキャッシュラインに載る形も含める。
//! 3. **精度**: expert の実型 (prefill/decode の融合カーネル対象 + BF16) について、
//!    融合入口とスカラー経路 ([`expert_gemv_scalar`]) を f64 真値 (f32 へ開いた重み x
//!    の f64 内積) と比べる。許容は AGENTS.md の「絶対 1e-4 + 相対 1e-5」。
//!
//! 行並列 region が実際に立つことは [`rowpar`] の統計で数える (緑 = 分岐が
//! 発火した、ではないので、640 行で発火し 63 行 (< `PAR_MIN_ROWS`) で発火しない
//! ことを明示的に要求する)。
//!
//! 数値の扱い: 監査であって最適化ではない。既定値・ゲート・演算順は変えていない。

use denno_engine::kquant::{dequant_row, dequant_supported, GgmlType as T};
use denno_engine::model::moe_expert::{
    expert_gemv_any, expert_gemv_any_rows, expert_gemv_any_seq, expert_gemv_scalar, row_bytes,
};
use denno_engine::model::qwen4exp::mix_kprof::rowpar;
use denno_engine::quant_matrix::{ALL_TYPES, EXPERT_IQ, PREFILL_EXPERT_K};

/// 監査する行数 (1 = 単一行、63/64/65 = チャンク境界の前後、640 = 行並列が立つ)。
const ROW_COUNTS: [usize; 7] = [1, 7, 16, 63, 64, 65, 640];

/// 行並列の既定門番 (`moe_expert::PAR_MIN_ROWS` = 512)。ここを超えると
/// `for_each_row_chunk` が rayon に分割する。
const PAR_MIN_ROWS: usize = 512;

/// 1 行の列数。全ブロックサイズ (1 / 32 / 64 / 256) を割り切る最小の共通値。
const N_IN: usize = 256;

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
// 監査対象と合成重み
// ---------------------------------------------------------------------------

/// CPU でデコードできる全量子型 (25 型のうち `dequant_supported` のもの)。
fn all_dequant_types() -> Vec<T> {
    ALL_TYPES
        .iter()
        .copied()
        .filter(|t| dequant_supported(*t))
        .collect()
}

/// expert 経路が実際に使う量子型 (prefill の K 系 + IQ 系) に BF16 を足したもの。
fn expert_types() -> Vec<T> {
    let mut v: Vec<T> = PREFILL_EXPERT_K
        .iter()
        .chain(EXPERT_IQ.iter())
        .copied()
        .collect();
    if !v.contains(&T::Bf16) {
        v.push(T::Bf16);
    }
    v
}

/// 1 ブロック (または 1 要素) を乱数で埋め、スケールだけ穏当な値に固定する。
///
/// スケールを固定するのは、NaN / inf が混じると精度比較 (f64 真値との差) が
/// 意味を失うため。ビット一致の比較自体は非有限でも成立するが、同じ重みで
/// 両方の性質を見たいのでここで揃える。
fn fill_block(chunk: &mut [u8], ty: T, rng: &mut Rng) {
    for b in chunk.iter_mut() {
        *b = rng.byte();
    }
    match ty {
        // 1 要素 1 ブロックの型は要素そのものを有限値にする。
        T::F32 => {
            let v = rng.unit() * 0.5;
            chunk[0..4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        T::F16 => {
            let v = half::f16::from_f32(rng.unit() * 0.5);
            chunk[0..2].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        T::Bf16 => {
            // BF16 は f32 の上位 16 bit (丸め無しで切り捨て)。
            let v = rng.unit() * 0.5;
            chunk[0..2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        T::Q4K | T::Q5K => {
            chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes()); // d = 2^-7
            chunk[2..4].copy_from_slice(&0x1c00u16.to_le_bytes()); // dmin = 2^-8
        }
        T::Q4_1 | T::Q5_1 => {
            chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes()); // d = 2^-7
            chunk[2..4].copy_from_slice(&0x1800u16.to_le_bytes()); // m = 2^-9
        }
        T::Q6K => chunk[208..210].copy_from_slice(&0x1400u16.to_le_bytes()), // d = 2^-10
        T::Tq1_0 => chunk[52..54].copy_from_slice(&0x2000u16.to_le_bytes()), // d は末尾 2 バイト
        T::Mxfp4 => chunk[0] = 127,                                          // 2^-1 = 0.5
        // Iq1M は f16 スケールを持たない (scales[8] の 4bit で決まる) ので触らない。
        T::Iq1M => {}
        // 残り (Q4_0 / Q5_0 / Q8_0 / Q2_0 / Q2K / Q3K / IQ1S / IQ2Xxs / IQ2Xs /
        // IQ3Xxs / IQ2S / IQ3S / IQ4Xs / IQ4Nl) は先頭 f16 が d。
        _ => chunk[0..2].copy_from_slice(&0x2000u16.to_le_bytes()),
    }
}

/// 1 expert ぶん (n_out 行) の重みを合成する。
fn build_expert(ty: T, n_in: usize, n_out: usize, rng: &mut Rng) -> Vec<u8> {
    let ts = ty.type_size();
    let bs = ty.blck_size();
    let rb = (n_in / bs) * ts;
    let mut blocks = vec![0u8; rb * n_out];
    for chunk in blocks.chunks_mut(ts) {
        fill_block(chunk, ty, rng);
    }
    blocks
}

fn build_x(n_in: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n_in).map(|_| rng.unit()).collect()
}

fn assert_bits(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: 長さが違う");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{ctx}[{i}]: {g:?} != {w:?} (bits {:08x} != {:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// 行並列 region の計測を有効にする。
///
/// `rowpar` のラベルは `DENNO_MIX_KPROF` が立っているときだけ効く。`on()` は
/// `OnceLock` なので、このファイルの全テストが先頭でこれを呼び、最初に `on()` を
/// 評価するスレッドが必ず env を見るようにしておく。
fn enable_rowpar_prof() {
    std::env::set_var("DENNO_MIX_KPROF", "1");
}

// ---------------------------------------------------------------------------
// 1. 型の寸法
// ---------------------------------------------------------------------------

#[test]
fn all_dequant_types_have_valid_geometry() {
    enable_rowpar_prof();
    let types = all_dequant_types();
    assert!(
        types.len() >= 20,
        "デコード可能な型が {} 個しかない (全型の監査になっていない)",
        types.len()
    );
    for ty in types {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        assert!(bs > 0 && ts > 0, "{}: ブロック寸法が 0", ty.name());
        assert_eq!(
            N_IN % bs,
            0,
            "{}: 監査用 n_in={N_IN} がブロックサイズ {bs} で割り切れない",
            ty.name()
        );
        let rb = row_bytes(ty, N_IN).unwrap_or_else(|e| {
            panic!("{}: row_bytes({N_IN}) が失敗: {e}", ty.name());
        });
        assert_eq!(rb, (N_IN / bs) * ts, "{}: row_bytes の式", ty.name());
    }
}

// ---------------------------------------------------------------------------
// 2. 行並列 vs 逐次 (全型 x 全行数)
// ---------------------------------------------------------------------------

/// `expert_gemv_any` (行並列) と `expert_gemv_any_seq` (逐次) は全型・全行数で
/// ビット一致する。行の分割は「どの行をどのスレッドが回るか」だけを変え、
/// 1 行の累積順序は変えない。
#[test]
fn par_and_seq_bit_identical_across_types_and_row_counts() {
    enable_rowpar_prof();
    let mut rng = Rng::new(0x2507_0001);
    let max_rows = *ROW_COUNTS.iter().max().unwrap();
    let mut compared = 0usize;

    for ty in all_dequant_types() {
        let rb = row_bytes(ty, N_IN).unwrap();
        let full = build_expert(ty, N_IN, max_rows, &mut rng);
        let x = build_x(N_IN, &mut rng);
        for &n_out in &ROW_COUNTS {
            let blocks = &full[..n_out * rb];
            let mut seq = vec![0f32; n_out];
            expert_gemv_any_seq(ty, blocks, N_IN, n_out, &x, &mut seq)
                .unwrap_or_else(|e| panic!("{}: 逐次 GEMV が失敗: {e}", ty.name()));
            let mut par = vec![0f32; n_out];
            expert_gemv_any(ty, blocks, N_IN, n_out, &x, &mut par)
                .unwrap_or_else(|e| panic!("{}: 行並列 GEMV が失敗: {e}", ty.name()));
            assert_bits(
                &par,
                &seq,
                &format!("{} (n_out={n_out}) par vs seq", ty.name()),
            );
            compared += n_out;
        }
    }
    assert!(compared > 0, "1 行も比較していない");
}

// ---------------------------------------------------------------------------
// 3. 行範囲 API (expert_gemv_any_rows) と全行入口
// ---------------------------------------------------------------------------

/// 640 行を細かい範囲に切っても、[`expert_gemv_any_rows`] は全行入口
/// ([`expert_gemv_any_seq`]) の同じ行とビット一致する。端数 (1 行) と
/// キャッシュライン境界をまたぐ範囲を含める。
#[test]
fn row_range_chunks_match_full_output() {
    enable_rowpar_prof();
    let mut rng = Rng::new(0x2507_0002);
    let n_out = 640usize;
    // 0 始まり・1 行・境界前後・末尾まで。
    let bounds = [0usize, 1, 2, 8, 24, 63, 64, 65, 128, 320, 639, 640];

    for ty in all_dequant_types() {
        let blocks = build_expert(ty, N_IN, n_out, &mut rng);
        let x = build_x(N_IN, &mut rng);

        let mut want = vec![0f32; n_out];
        expert_gemv_any_seq(ty, &blocks, N_IN, n_out, &x, &mut want)
            .unwrap_or_else(|e| panic!("{}: 逐次 GEMV が失敗: {e}", ty.name()));

        let mut stitched = vec![0f32; n_out];
        for w in bounds.windows(2) {
            let (r0, r1) = (w[0], w[1]);
            let mut got = vec![0f32; r1 - r0];
            expert_gemv_any_rows(ty, &blocks, N_IN, n_out, r0, r1, &x, &mut got)
                .unwrap_or_else(|e| panic!("{}: 行範囲 [{r0},{r1}) が失敗: {e}", ty.name()));
            stitched[r0..r1].copy_from_slice(&got);
        }
        assert_bits(
            &stitched,
            &want,
            &format!("{} (640 行を範囲分割)", ty.name()),
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 行並列 region の発火 (門番の前後)
// ---------------------------------------------------------------------------

/// 行並列 region は `n_out >= PAR_MIN_ROWS` (512) で発火し、それ未満では
/// 発火しない。緑 = 分岐が発火した、ではないので発火自体を数える。
#[test]
fn row_par_region_fires_only_above_threshold() {
    enable_rowpar_prof();
    let mut rng = Rng::new(0x2507_0003);
    let ty = T::Q4K; // 融合カーネルを持つ型。AVX2 無しでもスカラーで同じ region を通る。
    let rb = row_bytes(ty, N_IN).unwrap();
    let blocks = build_expert(ty, N_IN, 640, &mut rng);
    let x = build_x(N_IN, &mut rng);

    rowpar::set_label(rowpar::L_DOWN);

    let before = rowpar::stats(0);
    let mut small = vec![0f32; 63];
    expert_gemv_any(ty, &blocks[..63 * rb], N_IN, 63, &x, &mut small).unwrap();
    let after_small = rowpar::stats(0);
    assert_eq!(
        after_small.1 - before.1,
        0,
        "63 行 (< {PAR_MIN_ROWS}) で行並列 region が発火した"
    );

    let mut big = vec![0f32; 640];
    expert_gemv_any(ty, &blocks, N_IN, 640, &x, &mut big).unwrap();
    let after_big = rowpar::stats(0);
    rowpar::set_label(rowpar::NONE);

    assert!(
        after_big.1 - after_small.1 >= 1,
        "640 行 (>= {PAR_MIN_ROWS}) で行並列 region が発火していない"
    );
    let threads = rayon::current_num_threads();
    if threads > 1 {
        assert!(
            after_big.2 - after_small.2 > 1,
            "スレッド数 {threads} なのにチャンクが {} 個しかない",
            after_big.2 - after_small.2
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 精度 (融合 / スカラー vs f64 真値)
// ---------------------------------------------------------------------------

/// expert の実型について、融合入口とスカラー経路の出力を f64 真値と比べる。
/// 許容は「絶対 1e-4 + 相対 1e-5」。
#[test]
fn fused_and_scalar_match_f64_truth_within_tolerance() {
    enable_rowpar_prof();
    let mut rng = Rng::new(0x2507_0004);
    let mut worst_rel = 0f64;
    let mut checked = 0usize;

    for ty in expert_types() {
        let rb = row_bytes(ty, N_IN).unwrap();
        for &n_out in &[8usize, 640] {
            let blocks = build_expert(ty, N_IN, n_out, &mut rng);
            let x = build_x(N_IN, &mut rng);

            let mut fused = vec![0f32; n_out];
            expert_gemv_any(ty, &blocks, N_IN, n_out, &x, &mut fused)
                .unwrap_or_else(|e| panic!("{}: 融合 GEMV が失敗: {e}", ty.name()));
            let mut scalar = vec![0f32; n_out];
            expert_gemv_scalar(ty, &blocks, N_IN, n_out, &x, &mut scalar)
                .unwrap_or_else(|e| panic!("{}: スカラー GEMV が失敗: {e}", ty.name()));

            for r in 0..n_out {
                let w = dequant_row(ty, &blocks[r * rb..(r + 1) * rb], N_IN);
                let mut acc = 0f64;
                for k in 0..N_IN {
                    acc += w[k] as f64 * x[k] as f64;
                }
                let truth = acc as f32;
                assert!(
                    truth.is_finite(),
                    "{}: r={r} の真値が非有限 (合成重みが悪い)",
                    ty.name()
                );
                for (label, v) in [("融合", fused[r]), ("スカラー", scalar[r])] {
                    assert!(
                        v.is_finite(),
                        "{}: r={r} の{label}出力が非有限 {v:e}",
                        ty.name()
                    );
                    let abs = (v as f64 - acc).abs();
                    let rel = if acc != 0.0 { abs / acc.abs() } else { 0.0 };
                    if rel > worst_rel {
                        worst_rel = rel;
                    }
                    let tol = 1e-4 + 1e-5 * (v as f64).abs();
                    assert!(
                        abs <= tol,
                        "{}: r={r} n_out={n_out} の{label} {v:e} と真値 {truth:e} の差 \
                         {abs:e} が許容 {tol:e} を超える",
                        ty.name()
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "1 行も精度を比較していない");
    assert!(worst_rel.is_finite(), "最悪相対誤差が非有限");
}
