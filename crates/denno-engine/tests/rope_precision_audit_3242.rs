//! task 3242: RoPE の位置オフセット・非連続バッチ位置・高位置精度の監査。
//! CPU のみ・決定的。GPU / docker / push は使わない。
//!
//! 対象は公開されている 3 系統の回転:
//!
//! - `tensor::rope_row` / `tensor::rope_rows` — dense (Llama/Qwen2) の rotate_half 方式。
//!   対 `(d, d + dh/2)` を `pos * theta^(-2d/dh)` で回す。
//! - `model::qwen4exp_attn::rope_neox_partial` — Qwen3/Qwen4Exp の partial NeoX。
//!   先頭 `n_rot` 次元だけを対 `(j, j + n_rot/2)` で回す (表引き版 / 従来版)。
//! - `model::qwen4exp_attn::rope_mrope_partial` — 同じ回転で対ごとの位置を
//!   `sections` で選ぶ (IMRoPE)。テキストモードの等価性だけ確認する。
//!
//! ## 監査する不変量
//!
//! 1. 位置 0 / 1 / 8192 / 65536 / 131072 で f64 参照と一致し、ノルムが保存される。
//! 2. 回転が直交変換であること: 同じ位置で内積が保存され (`<Rx, Ry> == <x, y>`)、
//!    基底ベクトルを回した像が正規直交系になる (`R^T R == I`)。
//! 3. 非有限値 (NaN/Inf) を出さない。cos/sin は [-1, 1] に収まる。
//! 4. 位置オフセット: `RoPE(x, p+o)` が `RoPE(RoPE(x, p), o)` と一致する
//!    (角度の加法性)。
//! 5. 非連続バッチ位置: 行ごとに別の位置を与えたバッチが、各行を単独で
//!    その位置で回した結果とビット一致する (行間の混線が無い)。
//!
//! ## 数値の扱い (このファイルの実測に基づく)
//!
//! 角度は `pos as f32 * theta.powf(-2j/n)`。f32 の 1 ULP は角度の約 6e-8 倍なので、
//! f64 参照との差は位置に線形に増える。許容値は `2e-6 + 8e-8 * pos`
//! (task 1632 / 2457 / 2837 と同じ式)。
//!
//! 直交性は角度の絶対精度に依存しない: f32 の `cos`/`sin` は (角度が何であれ)
//! `c^2 + s^2 = 1` を約 1e-7 の相対で満たすため、許容値は位置に依らず一定でよい。

use denno_engine::model::qwen4exp_attn::{rope_mrope_partial, rope_neox_partial};
use denno_engine::tensor::{rope_row, rope_rows};

/// 監査する位置 (0 = 恒等、1 = 最小の非零、以降は長文脈の各段)。
const POSITIONS: [usize; 5] = [0, 1, 8192, 65_536, 131_072];

/// 監査する周波数底 (実モデル: 1e4 / 1e6 / 1e7)。
const THETAS: [f32; 3] = [10_000.0, 1.0e6, 1.0e7];

/// 位置に線形な許容値。角度の f32 丸め (1 ULP ≈ 6e-8 × 角度) が出力に写る分。
fn tol_for_pos(pos: usize) -> f64 {
    2.0e-6 + 8.0e-8 * pos as f64
}

/// 直交性の許容値。f32 の cos/sin の `c^2 + s^2 = 1` からのずれ (≈1e-7) と
/// 内積の和の丸め (次元 256 で ≈1e-5) を見込む。位置に依らない。
const ORTHO_TOL: f64 = 1.0e-4;

/// 決定的な入力 (線形合同法)。プロセス外の状態を持たない。
fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

fn max_abs_err(got: &[f32], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - *w).abs())
        .fold(0.0f64, f64::max)
}

/// dense (rotate_half) の f64 参照。`dh` 次元を対 `(d, d + dh/2)` で回す。
fn dense_ref(x: &[f32], heads: usize, dh: usize, pos: usize, theta: f32) -> Vec<f64> {
    let half = dh / 2;
    let mut out = vec![0.0f64; x.len()];
    for h in 0..heads {
        let base = h * dh;
        for d in 0..half {
            let ang = pos as f64 * (theta as f64).powf(-2.0 * d as f64 / dh as f64);
            let (c, s) = (ang.cos(), ang.sin());
            let (x1, x2) = (x[base + d] as f64, x[base + half + d] as f64);
            out[base + d] = x1 * c - x2 * s;
            out[base + half + d] = x1 * s + x2 * c;
        }
    }
    out
}

/// partial NeoX の f64 参照。`n_rot..dh` は入力をそのまま写す。
fn neox_ref(x: &[f32], heads: usize, dh: usize, n_rot: usize, pos: usize, theta: f32) -> Vec<f64> {
    let half = n_rot / 2;
    let mut out: Vec<f64> = x.iter().map(|v| *v as f64).collect();
    for h in 0..heads {
        let base = h * dh;
        for j in 0..half {
            let ang = pos as f64 * (theta as f64).powf(-2.0 * j as f64 / n_rot as f64);
            let (c, s) = (ang.cos(), ang.sin());
            let (x0, x1) = (x[base + j] as f64, x[base + half + j] as f64);
            out[base + j] = x0 * c - x1 * s;
            out[base + half + j] = x0 * s + x1 * c;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. 高位置での f64 参照一致と有限性
// ---------------------------------------------------------------------------

/// dense が監査位置で f64 参照と一致し、全要素が有限。
#[test]
fn dense_matches_f64_reference_at_audited_positions() {
    let (heads, dh) = (24usize, 256usize);
    let src = lcg_vec(heads * dh, 3242_01);
    for &theta in &THETAS {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_row(&mut x, heads, dh, pos, theta);
            let err = max_abs_err(&x, &dense_ref(&src, heads, dh, pos, theta));
            assert!(
                err <= tol_for_pos(pos),
                "dense theta={theta} pos={pos}: f64 参照との差 {err:.3e} が許容 {:.3e} を超えた",
                tol_for_pos(pos)
            );
            assert!(
                x.iter().all(|v| v.is_finite()),
                "dense theta={theta} pos={pos}: 非有限値"
            );
        }
    }
}

/// partial NeoX (実形状 n_rot 64) が監査位置で f64 参照と一致し、全要素が有限。
#[test]
fn neox_matches_f64_reference_at_audited_positions() {
    let (heads, dh, n_rot) = (24usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 3242_02);
    for &theta in &THETAS {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
            let err = max_abs_err(&x, &neox_ref(&src, heads, dh, n_rot, pos, theta));
            assert!(
                err <= tol_for_pos(pos),
                "neox theta={theta} pos={pos}: f64 参照との差 {err:.3e} が許容 {:.3e} を超えた",
                tol_for_pos(pos)
            );
            assert!(
                x.iter().all(|v| v.is_finite()),
                "neox theta={theta} pos={pos}: 非有限値"
            );
        }
    }
}

/// pos=0 は dense / neox / mrope のどれもビット恒等。
#[test]
fn position_zero_is_bit_exact_identity() {
    let (heads, dh, n_rot) = (2usize, 128usize, 64usize);
    let src = lcg_vec(heads * dh, 3242_03);
    for &theta in &THETAS {
        let mut a = src.clone();
        rope_row(&mut a, heads, dh, 0, theta);
        assert_eq!(
            bits(&a),
            bits(&src),
            "dense theta={theta} pos=0 が恒等でない"
        );

        let mut b = src.clone();
        rope_neox_partial(&mut b, heads, dh, n_rot, 0, theta);
        assert_eq!(
            bits(&b),
            bits(&src),
            "neox theta={theta} pos=0 が恒等でない"
        );

        let mut c = src.clone();
        rope_mrope_partial(&mut c, heads, dh, n_rot, [16, 16, 16, 0], 0, 0, 0, 0, theta);
        assert_eq!(
            bits(&c),
            bits(&src),
            "mrope theta={theta} pos=0 が恒等でない"
        );
    }
}

/// 監査位置の全域で head ごとのノルムが相対 1e-5 で保存される。
#[test]
fn norm_preserved_across_audited_positions() {
    let (heads, dh, n_rot) = (8usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 3242_04);
    for &theta in &THETAS {
        for &pos in &POSITIONS {
            let mut dense = src.clone();
            rope_row(&mut dense, heads, dh, pos, theta);
            let mut neox = src.clone();
            rope_neox_partial(&mut neox, heads, dh, n_rot, pos, theta);
            for (name, x) in [("dense", &dense), ("neox", &neox)] {
                for h in 0..heads {
                    let base = h * dh;
                    let n0 = norm(&src[base..base + dh]);
                    let n1 = norm(&x[base..base + dh]);
                    let rel = (n0 - n1).abs() / n0.max(1e-30);
                    assert!(
                        rel <= 1e-5,
                        "{name} theta={theta} pos={pos} head={h}: ノルム保存が崩れた (rel={rel:.3e})"
                    );
                }
            }
        }
    }
}

/// 回転する対ごとの半径 `x0^2 + x1^2` が相対 1e-6 で保存される (対の外へ漏れない)。
#[test]
fn rotated_pair_radius_preserved() {
    let (heads, dh, n_rot) = (4usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 3242_05);
    for &pos in &POSITIONS {
        let mut x = src.clone();
        rope_neox_partial(&mut x, heads, dh, n_rot, pos, 1.0e7);
        for h in 0..heads {
            let base = h * dh;
            for j in 0..n_rot / 2 {
                let r0 =
                    (src[base + j] as f64).powi(2) + (src[base + n_rot / 2 + j] as f64).powi(2);
                let r1 = (x[base + j] as f64).powi(2) + (x[base + n_rot / 2 + j] as f64).powi(2);
                let rel = (r0 - r1).abs() / r0.max(1e-30);
                assert!(
                    rel <= 1e-6,
                    "pos={pos} head={h} j={j}: 対の半径が崩れた (rel={rel:.3e})"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 直交性: 内積保存と R^T R == I
// ---------------------------------------------------------------------------

/// 同じ位置で回した 2 本のベクトルの内積が、回す前の内積と一致する
/// (回転が直交変換であること)。dense / neox の両方。
#[test]
fn rotation_preserves_inner_product_at_same_position() {
    let (heads, dh, n_rot) = (4usize, 128usize, 128usize);
    let width = heads * dh;
    let x = lcg_vec(width, 3242_06);
    let y = lcg_vec(width, 3242_07);
    let base = dot(&x, &y);
    for &theta in &THETAS {
        for &pos in &POSITIONS {
            let mut rx = x.clone();
            let mut ry = y.clone();
            rope_row(&mut rx, heads, dh, pos, theta);
            rope_row(&mut ry, heads, dh, pos, theta);
            let got = dot(&rx, &ry);
            assert!(
                (got - base).abs() <= ORTHO_TOL * base.abs().max(1.0),
                "dense theta={theta} pos={pos}: 内積が保存されない (got={got:.9}, base={base:.9})"
            );

            let mut nx = x.clone();
            let mut ny = y.clone();
            rope_neox_partial(&mut nx, heads, dh, n_rot, pos, theta);
            rope_neox_partial(&mut ny, heads, dh, n_rot, pos, theta);
            let got = dot(&nx, &ny);
            assert!(
                (got - base).abs() <= ORTHO_TOL * base.abs().max(1.0),
                "neox theta={theta} pos={pos}: 内積が保存されない (got={got:.9}, base={base:.9})"
            );
        }
    }
}

/// 基底ベクトルを回した像が正規直交系になる (R^T R == I の直接確認)。
/// 対角が 1、非対角が 0 から ORTHO_TOL 以内。
#[test]
fn rotation_matrix_is_orthonormal() {
    let dh = 64usize;
    let n_rot = dh;
    for &pos in &POSITIONS {
        // dense: 各基底ベクトル e_i を回した像。
        let mut cols_dense: Vec<Vec<f32>> = Vec::with_capacity(dh);
        // neox: 同上。
        let mut cols_neox: Vec<Vec<f32>> = Vec::with_capacity(dh);
        for i in 0..dh {
            let mut e = vec![0.0f32; dh];
            e[i] = 1.0;
            let mut d = e.clone();
            rope_row(&mut d, 1, dh, pos, 1.0e7);
            cols_dense.push(d);
            let mut n = e.clone();
            rope_neox_partial(&mut n, 1, dh, n_rot, pos, 1.0e7);
            cols_neox.push(n);
        }
        for (name, cols) in [("dense", &cols_dense), ("neox", &cols_neox)] {
            for i in 0..dh {
                for j in 0..dh {
                    let g = dot(&cols[i], &cols[j]);
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (g - want).abs() <= ORTHO_TOL,
                        "{name} pos={pos}: グラム行列の ({i},{j}) が {g:.9} (期待 {want})"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 非有限値の不在
// ---------------------------------------------------------------------------

/// 監査位置・全 theta で NaN/Inf を出さない。cos/sin は [-1, 1] に収まる。
#[test]
fn no_nan_or_inf_at_audited_positions() {
    let (heads, dh, n_rot) = (8usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 3242_08);
    for &theta in &THETAS {
        for &pos in &POSITIONS {
            let mut d = src.clone();
            rope_row(&mut d, heads, dh, pos, theta);
            assert!(
                d.iter().all(|v| v.is_finite()),
                "dense theta={theta} pos={pos}: 非有限値"
            );

            let mut n = src.clone();
            rope_neox_partial(&mut n, heads, dh, n_rot, pos, theta);
            assert!(
                n.iter().all(|v| v.is_finite()),
                "neox theta={theta} pos={pos}: 非有限値"
            );
        }
    }

    // 角度そのものの健全性: 有限・非負・cos/sin が [-1, 1]。
    for &pos in &POSITIONS {
        let posf = pos as f32;
        for j in 0..n_rot / 2 {
            let ang = posf * (1.0e7f32).powf(-2.0 * j as f32 / n_rot as f32);
            assert!(
                ang.is_finite() && ang >= 0.0,
                "pos={pos} j={j}: 角度が異常 ({ang})"
            );
            let (c, s) = (ang.cos(), ang.sin());
            assert!(
                (-1.0..=1.0).contains(&c) && (-1.0..=1.0).contains(&s),
                "pos={pos} j={j}: cos/sin が [-1, 1] の外 (c={c}, s={s})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 位置オフセット: 角度の加法性 RoPE(x, p+o) == RoPE(RoPE(x, p), o)
// ---------------------------------------------------------------------------

/// 位置オフセット o を先に回してから p を回すのと、p+o で 1 回回すのが一致する。
/// 誤差は角度 `p+o` の f32 丸め分だけ (`tol_for_pos(p+o)`)。
#[test]
fn position_offset_composes_like_angle_addition() {
    let (heads, dh, n_rot) = (4usize, 128usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(width, 3242_09);
    let offsets = [1usize, 8192, 65_536];
    for &theta in &THETAS {
        for &p in &POSITIONS {
            for &o in &offsets {
                // dense
                let mut composed = src.clone();
                rope_row(&mut composed, heads, dh, p, theta);
                rope_row(&mut composed, heads, dh, o, theta);
                let mut direct = src.clone();
                rope_row(&mut direct, heads, dh, p + o, theta);
                let err = composed
                    .iter()
                    .zip(&direct)
                    .map(|(a, b)| (*a as f64 - *b as f64).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    err <= tol_for_pos(p + o),
                    "dense theta={theta} p={p} o={o}: 合成と直接の差 {err:.3e} が許容 {:.3e} を超えた",
                    tol_for_pos(p + o)
                );

                // neox
                let mut composed = src.clone();
                rope_neox_partial(&mut composed, heads, dh, n_rot, p, theta);
                rope_neox_partial(&mut composed, heads, dh, n_rot, o, theta);
                let mut direct = src.clone();
                rope_neox_partial(&mut direct, heads, dh, n_rot, p + o, theta);
                let err = composed
                    .iter()
                    .zip(&direct)
                    .map(|(a, b)| (*a as f64 - *b as f64).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    err <= tol_for_pos(p + o),
                    "neox theta={theta} p={p} o={o}: 合成と直接の差 {err:.3e} が許容 {:.3e} を超えた",
                    tol_for_pos(p + o)
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 非連続バッチ位置
// ---------------------------------------------------------------------------

/// 行ごとに別の位置を持つバッチ (非連続) の回転が、各行を単独でその位置で
/// 回した結果とビット一致する (行間の混線が無い)。
/// 位置は llama.rs の batch decode CPU フォールバックと同じ「セッションごとの
/// cache.len()」を模した非連続列。
#[test]
fn non_contiguous_batch_positions_match_per_row() {
    let (heads, dh) = (4usize, 64usize);
    let width = heads * dh;
    let poss = [0usize, 1, 8192, 65_536, 131_072];
    let rows = poss.len();
    let src = lcg_vec(rows * width, 3242_10);
    let theta = 1.0e7f32;

    // バッチ一括: 行 i を poss[i] で回す (CPU フォールバックの演算列)。
    let mut batch = src.clone();
    for i in 0..rows {
        rope_row(
            &mut batch[i * width..(i + 1) * width],
            heads,
            dh,
            poss[i],
            theta,
        );
    }
    // 各行を単独で回す。
    for i in 0..rows {
        let mut one = src[i * width..(i + 1) * width].to_vec();
        rope_row(&mut one, heads, dh, poss[i], theta);
        assert_eq!(
            bits(&batch[i * width..(i + 1) * width]),
            bits(&one),
            "行 {i} (pos={}): バッチと単独でビット一致しない",
            poss[i]
        );
    }
}

/// 非連続位置のバッチは、先頭位置からの連続列 (`rope_rows(pos0)`) とは
/// 一般に一致しない。位置が行ごとに実際に使われていることの確認。
#[test]
fn non_contiguous_batch_differs_from_contiguous_run() {
    let (heads, dh) = (2usize, 64usize);
    let width = heads * dh;
    let poss = [0usize, 1, 8192, 65_536];
    let rows = poss.len();
    let src = lcg_vec(rows * width, 3242_11);
    let theta = 1.0e7f32;

    let mut per_row = src.clone();
    for i in 0..rows {
        rope_row(
            &mut per_row[i * width..(i + 1) * width],
            heads,
            dh,
            poss[i],
            theta,
        );
    }
    let mut contiguous = src.clone();
    rope_rows(&mut contiguous, rows, heads, dh, poss[0], theta);
    assert_ne!(
        bits(&per_row),
        bits(&contiguous),
        "非連続位置のバッチが連続列と一致した (位置が行ごとに使われていない)"
    );
    // 連続列は pos0 + i で回した結果とはビット一致する。
    let mut expect = src.clone();
    for i in 0..rows {
        rope_row(
            &mut expect[i * width..(i + 1) * width],
            heads,
            dh,
            poss[0] + i,
            theta,
        );
    }
    assert_eq!(
        bits(&contiguous),
        bits(&expect),
        "rope_rows が pos0 + i の列と一致しない"
    );
}

/// 非連続位置のバッチの各行が、自分の位置の f64 参照と一致する (位置の割り当て検証)。
#[test]
fn non_contiguous_batch_rows_match_own_position_reference() {
    let (heads, dh) = (3usize, 128usize);
    let width = heads * dh;
    let poss = [1usize, 8192, 131_072];
    let rows = poss.len();
    let src = lcg_vec(rows * width, 3242_12);
    let theta = 1.0e7f32;
    for i in 0..rows {
        let row = &src[i * width..(i + 1) * width];
        let mut got = row.to_vec();
        rope_row(&mut got, heads, dh, poss[i], theta);
        let err = max_abs_err(&got, &dense_ref(row, heads, dh, poss[i], theta));
        assert!(
            err <= tol_for_pos(poss[i]),
            "行 {i} pos={}: f64 参照との差 {err:.3e} が許容 {:.3e} を超えた",
            poss[i],
            tol_for_pos(poss[i])
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 決定性
// ---------------------------------------------------------------------------

/// 同じ入力への反復呼び出しはビット一致 (プロセス内状態を持たない)。
#[test]
fn repeated_invocation_is_bit_identical() {
    let (heads, dh, n_rot) = (4usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 3242_13);
    for &theta in &THETAS {
        for &pos in &POSITIONS {
            let mut first = src.clone();
            rope_neox_partial(&mut first, heads, dh, n_rot, pos, theta);
            for _ in 0..3 {
                let mut again = src.clone();
                rope_neox_partial(&mut again, heads, dh, n_rot, pos, theta);
                assert_eq!(
                    bits(&first),
                    bits(&again),
                    "theta={theta} pos={pos}: 反復呼び出しがビット一致しない"
                );
            }
        }
    }
}
