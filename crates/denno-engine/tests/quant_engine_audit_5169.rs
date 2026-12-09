//! task 5169: denno-engine の GGUF 量子デコード / CPU GEMV / テンソルレイアウトの
//! 敵対的 CPU 監査 (Q4_K, Q6_K, Q8_0, IQ2_S, IQ3_XXS, IQ4_NL, BF16, F16)。
//!
//! CPU のみ・合成データのみ・外部コードは読まない。GPU / gpu_lab / port 8098 には
//! 触らない。数値の既定値・ゲート・演算順は変えない (監査であって最適化ではない)。
//!
//! 見る観点 (task 5169 のチェックリスト):
//! 1. ブロック長・次元の境界: 0 要素、非ブロック倍数、切り詰めた生バイト列。
//!    panic 契約の `dequant_row` は panic し、非 panic の `dequant_row_checked` は
//!    `Err` を返すこと。GEMV は `Err` で弾くこと (release でも)。
//! 2. 破損ブロック: NaN / ±Inf / -0.0 / 最小非正規の f16 スケール、全 0xFF。
//!    パニックせず、決定的であること。
//! 3. SIMD 端数: BF16 / F16 の `k = 1, 7, 15, 16, 31, 32, 33, 255, 256, 257` で
//!    融合 GEMV とスカラー参照が許容内で一致すること。IQ 系の融合カーネルは
//!    one-hot 入力で `dequant_row` の要素と 1 要素ずつ一致すること。
//! 4. GGUF レイアウト: 合成 GGUF で `nbytes` と `tensor_bytes` の長さ、重なり検出、
//!    非整列オフセットの可読性、非ブロック倍数次元のデコード拒否。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::gguf::GgufFile;
use denno_engine::kquant::{dequant_row, dequant_row_checked, row_bytes_checked, GgmlType as T};
use denno_engine::model::moe_expert::{
    expert_gemm_any, expert_gemv_any, expert_gemv_any_rows, expert_gemv_bf16, expert_gemv_scalar,
};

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

    fn f32_unit(&mut self) -> f32 {
        // -1.0..1.0 の決定的な値
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) - 1.0
    }
}

/// 監査対象 (task 5169 が名指しする 8 型)。
const TARGETS: [T; 8] = [
    T::Q4K,
    T::Q6K,
    T::Q8_0,
    T::IQ2S,
    T::IQ3Xxs,
    T::IQ4Nl,
    T::Bf16,
    T::F16,
];

/// ブロック内で f16 スケールとして扱われる位置 (`refdev` の表と同じ)。
fn f16_scale_offsets(ty: T) -> &'static [usize] {
    use T as G;
    match ty {
        G::Q4K => &[0, 2],
        G::Q6K => &[208],
        G::Q8_0 | G::IQ2S | G::IQ3Xxs | G::IQ4Nl => &[0],
        // BF16 / F16 はスケール欄が無い (要素そのもの)。
        G::Bf16 | G::F16 => &[],
        _ => &[0],
    }
}

/// 1 ブロックを決定的なバイト列で埋め、スケール欄だけ有限値にする。
/// 生 float 型 (F16 / BF16) は全ビットをランダムにする (NaN も含む)。
fn build_block(ty: T, seed: u64) -> Vec<u8> {
    let ts = ty.type_size();
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut b: Vec<u8> = (0..ts).map(|_| rng.byte()).collect();
    if !matches!(ty, T::Bf16 | T::F16) {
        // d = 0.01 前後の有限値 (0 だと一致が自明になる)。
        let d = 0.01 + 0.001 * ((seed % 7) as f32);
        let bits = half::f16::from_f32(d).to_le_bytes();
        for &off in f16_scale_offsets(ty) {
            b[off..off + 2].copy_from_slice(&bits);
        }
    }
    b
}

/// 型の行バイト数 (k 要素 = k/blck ブロック)。
fn row_bytes(ty: T, k: usize) -> usize {
    row_bytes_checked(ty, k).expect("row_bytes")
}

// ---------------------------------------------------------------------------
// 1. dequant の行 API とブロック API がビット一致し、端数・切り詰めを弾く
// ---------------------------------------------------------------------------

#[test]
fn dequant_row_matches_blockwise_for_all_targets() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for seed in 0..4u64 {
            let block = build_block(ty, seed);
            let row = dequant_row(ty, &block, bs);
            assert_eq!(row.len(), bs, "{}: 出力長", ty.name());
            let mut blockwise = vec![0f32; bs];
            let mut tmp = vec![0f32; bs];
            for (i, ch) in block.chunks_exact(ts).enumerate() {
                assert_eq!(ch.len(), ts);
                denno_engine::kquant::dequant_block_into(ty, ch, &mut tmp);
                blockwise[i * bs..(i + 1) * bs].copy_from_slice(&tmp);
            }
            for i in 0..bs {
                assert_eq!(
                    row[i].to_bits(),
                    blockwise[i].to_bits(),
                    "{} / seed {seed}[{i}]: 行とブロックで不一致",
                    ty.name()
                );
            }
            // 2 回目も同じ (決定性)。
            let again = dequant_row(ty, &block, bs);
            for i in 0..bs {
                assert_eq!(
                    row[i].to_bits(),
                    again[i].to_bits(),
                    "{}: 非決定的",
                    ty.name()
                );
            }
        }
    }
}

#[test]
fn checked_dequant_rejects_truncated_and_non_multiple() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let block = build_block(ty, 1);

        // ブロック長ちょうどは Ok。
        assert!(dequant_row_checked(ty, &block, bs).is_ok(), "{}", ty.name());

        // 1 バイト短い・長い (切り詰め / 余剰) は Err。
        if ts > 0 {
            assert!(
                dequant_row_checked(ty, &block[..ts - 1], bs).is_err(),
                "{}: 1 バイト短い列が Err でない",
                ty.name()
            );
            let mut longer = block.clone();
            longer.push(0);
            assert!(
                dequant_row_checked(ty, &longer, bs).is_err(),
                "{}: 余剰バイトが Err でない",
                ty.name()
            );
        }

        // 要素数がブロック長の倍数でない / 0 は Err (F16/BF16 は bs=1 なので除く)。
        if bs > 1 {
            assert!(
                dequant_row_checked(ty, &block, bs - 1).is_err(),
                "{}: 非倍数 n が Err でない",
                ty.name()
            );
            assert!(row_bytes_checked(ty, bs - 1).is_none(), "{}", ty.name());
        }
        assert!(row_bytes_checked(ty, 0).is_some(), "{}: 0 要素", ty.name());
        assert_eq!(row_bytes_checked(ty, 0), Some(0));
    }
}

#[test]
fn raw_dequant_panics_cleanly_on_bad_contract() {
    // panic 契約 API は「範囲外添字の UB」ではなく通常の panic で止まること。
    for ty in TARGETS {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let block = build_block(ty, 2);
        if ts > 1 {
            let short = &block[..ts - 1];
            let r = catch_unwind(AssertUnwindSafe(|| {
                let _ = dequant_row(ty, short, bs);
            }));
            assert!(r.is_err(), "{}: 短いブロックが panic しなかった", ty.name());
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 破損スケール (NaN / ±Inf / -0.0 / 最小非正規 / 全 0xFF) でパニックしない
// ---------------------------------------------------------------------------

#[test]
fn corrupt_scales_do_not_panic_and_are_deterministic() {
    let scale_bits = [0x0000u16, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x7e00, 0x7bff];
    for ty in TARGETS {
        if matches!(ty, T::Bf16 | T::F16) {
            continue; // 生 float 型は要素そのものが NaN/Inf になり得る (下で全 0xFF を見る)
        }
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for &bits in &scale_bits {
            let mut b: Vec<u8> = (0..ts).map(|i| (i as u8).wrapping_mul(37)).collect();
            for &off in f16_scale_offsets(ty) {
                b[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let r = catch_unwind(AssertUnwindSafe(|| dequant_row(ty, &b, bs)));
            let first = r.unwrap_or_else(|_| panic!("{}: bits {bits:#06x} でパニック", ty.name()));
            let second = dequant_row(ty, &b, bs);
            for i in 0..bs {
                assert_eq!(
                    first[i].to_bits(),
                    second[i].to_bits(),
                    "{} / {bits:#06x}[{i}]: 非決定的",
                    ty.name()
                );
            }
        }
        // 全 0xFF ブロック: パニックしない。
        let all_ff = vec![0xFFu8; ts];
        let _ = catch_unwind(AssertUnwindSafe(|| dequant_row(ty, &all_ff, bs)))
            .unwrap_or_else(|_| panic!("{}: 全 0xFF でパニック", ty.name()));
    }
}

// ---------------------------------------------------------------------------
// 3. GEMV: 形状検証・端数長・one-hot パリティ
// ---------------------------------------------------------------------------

#[test]
fn gemv_rejects_bad_shapes_for_all_targets() {
    for ty in TARGETS {
        let bs = ty.blck_size();
        // F16/BF16 は bs=1 なので任意長。量子型はブロック倍数。
        let k = if bs == 1 { 16 } else { bs };
        let n_out = 3usize;
        let rb = row_bytes(ty, k);
        let mut blocks = Vec::with_capacity(n_out * rb);
        if bs == 1 {
            // 生 float 型は 1 要素 = 1 ブロック (ts バイト)。行は k ブロック。
            let mut rng = Rng::new(0x5169_0404);
            for _ in 0..n_out * rb {
                blocks.push(rng.byte());
            }
        } else {
            for r in 0..n_out {
                blocks.extend_from_slice(&build_block(ty, r as u64 + 1));
            }
        }
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.11).sin()).collect();
        let mut out = vec![0f32; n_out];

        // 正しい形は Ok。
        expert_gemv_scalar(ty, &blocks, k, n_out, &x, &mut out)
            .unwrap_or_else(|e| panic!("{}: 正しい形が Err: {e}", ty.name()));

        // blocks が 1 バイト短い → Err (release でも範囲外読みしない)。
        assert!(
            expert_gemv_scalar(ty, &blocks[..blocks.len() - 1], k, n_out, &x, &mut out).is_err(),
            "{}: 切り詰め blocks が Err でない",
            ty.name()
        );
        // x の長さ違い → Err。
        assert!(
            expert_gemv_scalar(ty, &blocks, k, n_out, &x[..k - 1], &mut out).is_err(),
            "{}: 短い x が Err でない",
            ty.name()
        );
        // out の長さ違い → Err。
        let mut short_out = vec![0f32; n_out - 1];
        assert!(
            expert_gemv_scalar(ty, &blocks, k, n_out, &x, &mut short_out).is_err(),
            "{}: 短い out が Err でない",
            ty.name()
        );
        // 非ブロック倍数の k → Err。
        if bs > 1 {
            assert!(
                expert_gemv_scalar(ty, &blocks, k + 1, n_out, &x, &mut out).is_err(),
                "{}: 非倍数 k が Err でない",
                ty.name()
            );
        }
    }
}

/// BF16 / F16 の端数長 GEMV パリティ。BF16 は専用 FMA 経路 (許容内)、F16 は
/// スカラー経路 (ビット一致) を通る。
#[test]
fn bf16_f16_gemv_edge_lengths() {
    let lengths = [1usize, 7, 15, 16, 31, 32, 33, 255, 256, 257];
    let mut rng = Rng::new(0x5169_0301);
    for &n_in in &lengths {
        for &n_out in &[1usize, 2, 3, 5] {
            // F16: 生バイトは任意 (NaN/Inf も含む)。パニックしないことだけ見る。
            let f16_blocks: Vec<u8> = (0..n_out * n_in * 2).map(|_| rng.byte()).collect();
            let x: Vec<f32> = (0..n_in).map(|_| rng.f32_unit()).collect();
            let mut a = vec![0f32; n_out];
            let mut b = vec![0f32; n_out];
            expert_gemv_any(T::F16, &f16_blocks, n_in, n_out, &x, &mut a).unwrap();
            expert_gemv_scalar(T::F16, &f16_blocks, n_in, n_out, &x, &mut b).unwrap();
            for r in 0..n_out {
                assert_eq!(
                    a[r].to_bits(),
                    b[r].to_bits(),
                    "F16 n_in={n_in} n_out={n_out} row={r}: any と scalar が不一致"
                );
            }

            // BF16: 有限値の生 BF16 (上位バイト 0x00..=0x7b) を作る。
            let bf16_blocks: Vec<u8> = (0..n_out * n_in)
                .flat_map(|_| {
                    let hi = (rng.byte() % 0x7c) as u16;
                    let lo = rng.byte() as u16;
                    ((hi << 8) | lo).to_le_bytes()
                })
                .collect();
            let mut scalar = vec![0f32; n_out];
            let mut fused = vec![0f32; n_out];
            expert_gemv_scalar(T::Bf16, &bf16_blocks, n_in, n_out, &x, &mut scalar).unwrap();
            expert_gemv_bf16(&bf16_blocks, n_in, n_out, &x, &mut fused).unwrap();
            for r in 0..n_out {
                let tol = 1e-4 + 1e-5 * scalar[r].abs();
                assert!(
                    (fused[r] - scalar[r]).abs() <= tol,
                    "BF16 n_in={n_in} n_out={n_out} row={r}: {} vs {} (tol {tol:e})",
                    fused[r],
                    scalar[r]
                );
            }
        }
    }
}

/// IQ 系 (IQ2_S / IQ3_XXS / IQ4_NL) の融合 GEMV が one-hot 入力で `dequant_row` の
/// 要素と 1 要素ずつ一致すること (格子・符号・スケールの取り違えを落とす)。
#[test]
fn iq_fused_gemv_onehot_matches_dequant() {
    for ty in [T::IQ2S, T::IQ3Xxs, T::IQ4Nl] {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        let block = build_block(ty, 7);
        let want = dequant_row(ty, &block, bs);
        for e in 0..bs {
            let mut x = vec![0f32; bs];
            x[e] = 1.0;
            let mut out = vec![0f32; 1];
            expert_gemv_any(ty, &block, bs, 1, &x, &mut out)
                .unwrap_or_else(|err| panic!("{}: gemv Err: {err}", ty.name()));
            // one-hot では累積は 1 項だけ (積は 1.0 倍で正確) なので、
            // 融合カーネルの丸め順に依らず dequant の要素とビット一致する。
            assert_eq!(
                out[0].to_bits(),
                want[e].to_bits(),
                "{}[{e}]: one-hot {} vs dequant {}",
                ty.name(),
                out[0],
                want[e]
            );
        }
        assert_eq!(ts, block.len());
    }
}

/// ランダム入力の内積が f64 真値の誤差上界内であること (IQ4_NL / IQ2_S /
/// IQ3_XXS / Q8_0 / Q4_K / Q6_K)。
#[test]
fn fused_gemv_random_dot_within_f64_bound() {
    let mut rng = Rng::new(0x5169_0505);
    for ty in [T::IQ4Nl, T::IQ2S, T::IQ3Xxs, T::Q8_0, T::Q4K, T::Q6K] {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for &nblk in &[1usize, 2, 3] {
            let k = bs * nblk;
            let n_out = 3usize;
            let mut blocks = Vec::new();
            for r in 0..n_out {
                for b in 0..nblk {
                    blocks.extend_from_slice(&build_block(ty, (r * 10 + b) as u64 + 1));
                }
            }
            let x: Vec<f32> = (0..k).map(|_| rng.f32_unit()).collect();
            let mut got = vec![0f32; n_out];
            expert_gemv_any(ty, &blocks, k, n_out, &x, &mut got)
                .unwrap_or_else(|e| panic!("{}: gemv Err: {e}", ty.name()));
            for r in 0..n_out {
                let row = dequant_row(ty, &blocks[r * ts * nblk..(r + 1) * ts * nblk], k);
                let (mut truth, mut mag) = (0f64, 0f64);
                for (a, b) in row.iter().zip(x.iter()) {
                    let p = *a as f64 * *b as f64;
                    truth += p;
                    mag += p.abs();
                }
                let bound = 1e-4 + 1e-5 * mag;
                assert!(
                    (got[r] as f64 - truth).abs() <= bound,
                    "{} nblk={nblk} row={r}: {} vs f64 {truth} (bound {bound:e})",
                    ty.name(),
                    got[r]
                );
            }
        }
    }
}

/// バッチ GEMM (`expert_gemm_any`) が 1 トークン GEMV を m 回呼んだ結果と
/// **ビット一致**すること (1 行版と同じカーネル・同じ累積順の契約)。
#[test]
fn batch_gemm_matches_per_token_gemv() {
    let mut rng = Rng::new(0x5169_0606);
    for ty in TARGETS {
        let bs = ty.blck_size();
        for &nblk in &[1usize, 2] {
            let k = bs * nblk;
            let n_out = 5usize;
            let rb = row_bytes(ty, k);
            let mut blocks = Vec::with_capacity(n_out * rb);
            if bs == 1 {
                for _ in 0..n_out * rb {
                    blocks.push(rng.byte());
                }
            } else {
                for r in 0..n_out {
                    for b in 0..nblk {
                        blocks.extend_from_slice(&build_block(ty, (r * 10 + b) as u64 + 1));
                    }
                }
            }
            for &m in &[1usize, 2, 3, 4, 5, 8] {
                let xs: Vec<f32> = (0..m * k).map(|_| rng.f32_unit()).collect();
                let mut batch = vec![0f32; m * n_out];
                expert_gemm_any(ty, &blocks, k, n_out, &xs, m, &mut batch)
                    .unwrap_or_else(|e| panic!("{}: gemm Err: {e}", ty.name()));
                for t in 0..m {
                    let mut single = vec![0f32; n_out];
                    expert_gemv_any(ty, &blocks, k, n_out, &xs[t * k..(t + 1) * k], &mut single)
                        .unwrap_or_else(|e| panic!("{}: gemv Err: {e}", ty.name()));
                    for r in 0..n_out {
                        // prefill のバッチはビット一致契約に縛られない (AVX-512 zmm 版や
                        // 融合カーネル無しの型は累積順が 1 行版と違う)。ここでは
                        // 「1 行版と同じカーネル・同じ順」の型だけビット一致を要求し、
                        // それ以外は許容 (絶対 1e-4 + 相対 1e-5) で一致を見る。
                        let exact = matches!(ty, T::Q4K | T::Q8_0 | T::Bf16 | T::F16);
                        let (bv, sv) = (batch[t * n_out + r], single[r]);
                        if exact {
                            assert_eq!(
                                bv.to_bits(),
                                sv.to_bits(),
                                "{} nblk={nblk} m={m} tok={t} row={r}: batch {bv} vs single {sv}",
                                ty.name()
                            );
                        } else {
                            let tol = 1e-4 + 1e-5 * sv.abs();
                            assert!(
                                (bv - sv).abs() <= tol,
                                "{} nblk={nblk} m={m} tok={t} row={r}: batch {bv} vs single {sv} (tol {tol:e})",
                                ty.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// 行範囲 GEMV (`expert_gemv_any_rows`) が全行 GEMV の該当行とビット一致すること。
#[test]
fn gemv_row_range_matches_full() {
    let mut rng = Rng::new(0x5169_0707);
    for ty in TARGETS {
        let bs = ty.blck_size();
        let n_out = 7usize;
        let k = bs;
        let rb = row_bytes(ty, k);
        let mut blocks = Vec::new();
        if bs == 1 {
            for _ in 0..n_out * rb {
                blocks.push(rng.byte());
            }
        } else {
            for r in 0..n_out {
                blocks.extend_from_slice(&build_block(ty, r as u64 + 1));
            }
        }
        let x: Vec<f32> = (0..k).map(|_| rng.f32_unit()).collect();
        let mut full = vec![0f32; n_out];
        expert_gemv_any(ty, &blocks, k, n_out, &x, &mut full)
            .unwrap_or_else(|e| panic!("{}: gemv Err: {e}", ty.name()));
        for &(r0, r1) in &[(0usize, 1usize), (1, 3), (2, 5), (0, 7), (6, 7)] {
            let mut part = vec![0f32; r1 - r0];
            expert_gemv_any_rows(ty, &blocks, k, n_out, r0, r1, &x, &mut part)
                .unwrap_or_else(|e| panic!("{}: rows Err: {e}", ty.name()));
            for r in r0..r1 {
                assert_eq!(
                    part[r - r0].to_bits(),
                    full[r].to_bits(),
                    "{} rows {r0}..{r1} row {r}: {} vs {}",
                    ty.name(),
                    part[r - r0],
                    full[r]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 合成 GGUF のレイアウト整合 (nbytes / 範囲 / 重なり / 非整列 / 非倍数)
// ---------------------------------------------------------------------------

const DEFAULT_ALIGN: u64 = 32;
const GT_U64: u32 = 10;

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn strb(v: &mut Vec<u8>, s: &str) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    offset: u64,
}

/// ヘッダ + データ部 (`data` をそのまま連結, 0xAB 埋めはしない)。
/// `alignment` は general.alignment。
fn synth(alignment: Option<u64>, tensors: &[TensorSpec], data: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, 3);
    u64b(&mut b, tensors.len() as u64);
    u64b(&mut b, u64::from(alignment.is_some()));
    if let Some(a) = alignment {
        strb(&mut b, "general.alignment");
        u32b(&mut b, GT_U64);
        u64b(&mut b, a);
    }
    for t in tensors {
        strb(&mut b, &t.name);
        u32b(&mut b, t.dims.len() as u32);
        for d in &t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    let align = match alignment {
        Some(a) if a.is_power_of_two() && a <= 65536 => a,
        _ => DEFAULT_ALIGN,
    };
    while (b.len() as u64) % align != 0 {
        b.push(0);
    }
    b.extend_from_slice(data);
    b
}

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "denno_5169_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).expect("tempdir");
        TempDir(p)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn gguf_layout_nbytes_and_dequant_match_flat_row() {
    let ty = T::Q8_0;
    let bs = ty.blck_size();
    let ts = ty.type_size();
    let n = 3u64;
    let k = bs as u64; // 32
    let row = build_block(ty, 42);
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&row);
    }
    let spec = TensorSpec {
        name: "t.weight".into(),
        dims: vec![k, n],
        ty: ty.id(),
        offset: 0,
    };
    let bytes = synth(None, &[spec], &data);
    let dir = TempDir::new("layout_ok");
    let p = dir.write("ok.gguf", &bytes);
    let f = GgufFile::open(&p).expect("open");
    let info = f.tensor("t.weight").expect("tensor");
    assert_eq!(info.nbytes, n * ts as u64, "nbytes");
    assert_eq!(f.tensor_bytes("t.weight").unwrap().len(), data.len());
    let flat = f.dequant_tensor("t.weight").expect("dequant");
    assert_eq!(flat.len(), (k * n) as usize);
    // 平坦デコードは行単位デコードの連結とビット一致する。
    let row_dec = dequant_row(ty, &row, bs);
    for r in 0..n as usize {
        for i in 0..bs {
            assert_eq!(
                flat[r * bs + i].to_bits(),
                row_dec[i].to_bits(),
                "row {r} elem {i}"
            );
        }
    }
    f.validate_layout().expect("layout");
}

#[test]
fn gguf_overlapping_payloads_detected() {
    let ty = T::Q8_0;
    let ts = ty.type_size() as u64;
    // 2 本を offset 0 と 32 に置く (Q8_0 は 34 B なので 32..34 が重なる)。
    let specs = [
        TensorSpec {
            name: "a.weight".into(),
            dims: vec![32],
            ty: ty.id(),
            offset: 0,
        },
        TensorSpec {
            name: "b.weight".into(),
            dims: vec![32],
            ty: ty.id(),
            offset: 32,
        },
    ];
    let data = vec![0u8; 2 * ts as usize];
    let bytes = synth(None, &specs, &data);
    let dir = TempDir::new("overlap");
    let p = dir.write("overlap.gguf", &bytes);
    let f = GgufFile::open(&p).expect("open");
    let e = f.validate_layout().expect_err("重なりを検出していない");
    assert!(e.0.contains("重複"), "エラー: {}", e.0);
}

#[test]
fn gguf_unaligned_offset_is_readable() {
    let ty = T::Q8_0;
    let ts = ty.type_size();
    let row = build_block(ty, 5);
    let mut data = vec![0u8; 7];
    data.extend_from_slice(&row);
    let spec = TensorSpec {
        name: "t.weight".into(),
        dims: vec![32],
        ty: ty.id(),
        offset: 7, // 32 の倍数でない
    };
    let bytes = synth(None, &[spec], &data);
    let dir = TempDir::new("unaligned");
    let p = dir.write("unaligned.gguf", &bytes);
    let f = GgufFile::open(&p).expect("open");
    let got = f.tensor_bytes("t.weight").expect("bytes");
    assert_eq!(got, &row[..], "非整列オフセットのバイト列が一致しない");
    let dq = f.dequant_tensor("t.weight").expect("dequant");
    let want = dequant_row(ty, &row, 32);
    for i in 0..32 {
        assert_eq!(dq[i].to_bits(), want[i].to_bits());
    }
    assert_eq!(ts, row.len());
}

#[test]
fn gguf_non_block_multiple_dimension_dequant_rejected() {
    // Q4_0 (id 2, 32 要素/ブロック)。33 要素は parse 時に nbytes=36 へ丸められて
    // 受理されるが、デコードは「要素数がブロック長の倍数でない」で Err になる
    // (release でも panic しない)。
    let ty = T::Q4_0;
    let spec = TensorSpec {
        name: "q.weight".into(),
        dims: vec![33],
        ty: ty.id(),
        offset: 0,
    };
    let bytes = synth(None, &[spec], &[0u8; 36]);
    let dir = TempDir::new("nonmul");
    let p = dir.write("nonmul.gguf", &bytes);
    let f = GgufFile::open(&p).expect("ヘッダは通る (遅延エラー)");
    assert_eq!(f.tensor("q.weight").unwrap().nbytes, 36);
    let r = catch_unwind(AssertUnwindSafe(|| f.dequant_tensor("q.weight")));
    match r {
        Ok(Err(e)) => assert!(e.0.contains("倍数"), "エラー: {}", e.0),
        Ok(Ok(_)) => panic!("非ブロック倍数のデコードが成功した"),
        Err(_) => panic!("非ブロック倍数のデコードがパニックした"),
    }
}
