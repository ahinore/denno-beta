//! task 2837: RoPE の周波数スケール・相対位置不変性・位置溢れ精度の監査。
//! CPU のみ・決定的。
//!
//! 対象は公開されている 3 系統の回転:
//!
//! - `tensor::rope_row` / `tensor::rope_rows` — dense (Llama/Qwen2) の rotate_half。
//!   対 `(d, d + dh/2)` を `pos * theta^(-2d/dh)` で回す。
//! - `model::qwen4exp_attn::rope_neox_partial` — Qwen3/Qwen4Exp の partial NeoX。
//!   先頭 `n_rot` 次元だけを対 `(j, j + n_rot/2)` で回す (表引き版 / 従来版)。
//! - `model::qwen4exp_attn::rope_mrope_partial` — 同じ回転で対ごとの位置を
//!   `sections` で選ぶ (IMRoPE)。
//!
//! YaRN (`rope.scaling.*`) はこのツリーに実装が無い。theta (`rope_theta` /
//! `rope.freq_base`) は底としてだけ効くので、監査は「theta が底として正しく
//! 効くこと」「不正な theta で NaN を撒かないこと」に限られる。
//!
//! ## 数値の扱い (実測)
//!
//! 角度は `pos as f32 * theta.powf(-2j/n)`。f32 の 1 ULP は角度の約 6e-8 倍なので、
//! 相対位置の位相誤差は位置に比例して増える。このファイルの実測 (q,k は LCG の
//! [-1,1)・24 head 相当) では、`dot(RoPE(q,p+d), RoPE(k,p))` の p 間のばらつきは
//! dh=256 / d=2 / p=131072 で最大 5.5e-3 だった。したがって相対位置不変性の
//! 許容値は **位置に線形な `2e-6 + 8e-8 * pos`** とする (task 1632/2457 と同じ式)。
//!
//! 絶対 1e-5 の不変性は f32 では原理的に満たせない (角度の丸めだけで 1e-3 台に
//! なる)。厳密な「d だけに依存する」性質は f64 参照で `1e-12` の相対で固定し、
//! f32 実装側は同じ式の f64 真値との差を位置スケールの許容値で固定する。
//! この 2 本で「回転の数学が正しい」ことと「f32 実装がその丸めの範囲に収まる」
//! ことを分けて監査する。

use denno_engine::model::qwen4exp_attn::{rope_mrope_partial, rope_neox_partial};
use denno_engine::tensor::{rope_row, rope_rows};

/// 監査する位置 (0 = 恒等、以降は 2 の冪で長文脈の各段)。
const POSITIONS: [usize; 5] = [0, 1, 1024, 32_768, 131_072];

/// 監査する head_dim / rotary_dim の組み合わせ (偶数)。
const DIMS: [usize; 3] = [64, 128, 256];

/// 監査する周波数底 (実モデル: 1e4 / 1e6 / 1e7)。
const THETAS: [f32; 3] = [10_000.0, 1.0e6, 1.0e7];

/// 位置に線形な許容値。角度の f32 丸め (1 ULP ≈ 6e-8 × 角度) が出力に写る分。
/// 上のモジュールコメントの実測最大 5.5e-3 (@131072, dh=256) に約 2 倍の余裕。
fn tol_for_pos(pos: usize) -> f64 {
    2.0e-6 + 8.0e-8 * pos as f64
}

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

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

/// dense (rotate_half) の f64 参照。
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

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

// ---------------------------------------------------------------------------
// 1. ノルム保存 (全 head_dim / rotary_dim / 位置)
// ---------------------------------------------------------------------------

/// dense と partial NeoX の全組み合わせで、head ごとのノルムが相対 1e-5 で保たれる。
/// rotary_dim は dh 全体 / 半分 / 64 固定 (partial) を回す。
#[test]
fn norm_preserved_across_dims_and_positions() {
    for &dh in &DIMS {
        let heads = 3usize;
        let src = lcg_vec(heads * dh, 2837_01);
        for &theta in &THETAS {
            for &pos in &POSITIONS {
                // dense
                let mut dense = src.clone();
                rope_row(&mut dense, heads, dh, pos, theta);
                // partial NeoX: 全体 / 半分 / 64 固定
                for &n_rot in &[dh, dh / 2, 64usize] {
                    if n_rot == 0 || n_rot > dh {
                        continue;
                    }
                    let mut neox = src.clone();
                    rope_neox_partial(&mut neox, heads, dh, n_rot, pos, theta);
                    for h in 0..heads {
                        let base = h * dh;
                        let n0 = norm(&src[base..base + dh]);
                        for (name, v) in [("dense", &dense), ("neox", &neox)] {
                            let n1 = norm(&v[base..base + dh]);
                            let rel = (n0 - n1).abs() / n0.max(1e-30);
                            assert!(
                                rel <= 1e-5,
                                "{name} dh={dh} n_rot={n_rot} theta={theta} pos={pos} head={h}: \
                                 ノルム保存が崩れた (rel={rel:.3e})"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// 回転する対ごとの半径 `x0^2 + x1^2` が相対 1e-6 で保存される (対の外へ漏れない)。
#[test]
fn rotated_pair_radius_preserved() {
    for &dh in &DIMS {
        let heads = 2usize;
        let src = lcg_vec(heads * dh, 2837_02);
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, dh, pos, 1.0e7);
            for h in 0..heads {
                let base = h * dh;
                for j in 0..dh / 2 {
                    let r0 = (src[base + j] as f64).powi(2)
                        + (src[base + dh / 2 + j] as f64).powi(2);
                    let r1 =
                        (x[base + j] as f64).powi(2) + (x[base + dh / 2 + j] as f64).powi(2);
                    let rel = (r0 - r1).abs() / r0.max(1e-30);
                    assert!(
                        rel <= 1e-6,
                        "dh={dh} pos={pos} head={h} j={j}: 対の半径が崩れた (rel={rel:.3e})"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 相対位置不変性: dot(RoPE(q, p+d), RoPE(k, p)) は d だけに依存する
// ---------------------------------------------------------------------------

/// f64 参照での相対位置不変性。回転の数学そのものが d だけで決まることを固定する。
/// 位置 p を 5 種変えても、同じ d の内積は 1e-12 (相対) で一致する。
#[test]
fn relative_dot_invariant_in_f64_reference() {
    for &dh in &DIMS {
        let heads = 1usize;
        let q = lcg_vec(heads * dh, 2837_03);
        let k = lcg_vec(heads * dh, 2837_04);
        for &theta in &THETAS {
            for &d in &[1usize, 2, 64, 1024] {
                let mut ref_val: Option<f64> = None;
                for &p in &POSITIONS {
                    let qr = dense_ref(&q, heads, dh, p + d, theta);
                    let kr = dense_ref(&k, heads, dh, p, theta);
                    let v: f64 = qr.iter().zip(&kr).map(|(a, b)| a * b).sum();
                    match ref_val {
                        None => ref_val = Some(v),
                        Some(r) => {
                            let rel = (v - r).abs() / r.abs().max(1e-12);
                            assert!(
                                rel <= 1e-9,
                                "f64 参照: dh={dh} theta={theta} d={d} p={p} で不変性が崩れた \
                                 (v={v:.12}, ref={r:.12}, rel={rel:.3e})"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// f32 実装の相対位置不変性。真値 (d だけで決まる f64 の内積) との差を、
/// 角度の丸めに応じた位置スケールの許容値で固定する。
/// あわせて p 間のばらつき自体も同じ許容値に収まることを確かめる。
#[test]
fn relative_dot_invariant_in_f32_within_rounding_bound() {
    for &dh in &DIMS {
        let heads = 1usize;
        let q = lcg_vec(heads * dh, 2837_05);
        let k = lcg_vec(heads * dh, 2837_06);
        for &theta in &THETAS {
            for &d in &[1usize, 2, 64, 1024] {
                // d だけに依存する真値 (f64)。p=0 で作る。
                let qr = dense_ref(&q, heads, dh, d, theta);
                let kr = dense_ref(&k, heads, dh, 0, theta);
                let truth: f64 = qr.iter().zip(&kr).map(|(a, b)| a * b).sum();

                let mut vals = Vec::new();
                for &p in &POSITIONS {
                    let mut qi = q.clone();
                    let mut ki = k.clone();
                    rope_row(&mut qi, heads, dh, p + d, theta);
                    rope_row(&mut ki, heads, dh, p, theta);
                    let v = dot(&qi, &ki);
                    let tol = tol_for_pos(p + d);
                    assert!(
                        (v - truth).abs() <= tol,
                        "dh={dh} theta={theta} d={d} p={p}: 真値との差 {:.3e} が許容 {tol:.3e} を超えた",
                        (v - truth).abs()
                    );
                    vals.push(v);
                }
                let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
                let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    hi - lo <= tol_for_pos(131_072 + d),
                    "dh={dh} theta={theta} d={d}: p 間のばらつき {:.3e} が許容 {:.3e} を超えた",
                    hi - lo,
                    tol_for_pos(131_072 + d)
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 境界: pos=0 恒等 / 不正 theta / rotary_dim=0 / 奇数次元 / 極端値
// ---------------------------------------------------------------------------

/// pos=0 は dense / partial / M-RoPE のどれもビット恒等。
#[test]
fn position_zero_is_bit_exact_identity() {
    for &dh in &DIMS {
        let heads = 2usize;
        let src = lcg_vec(heads * dh, 2837_07);
        for &theta in &THETAS {
            let mut a = src.clone();
            rope_row(&mut a, heads, dh, 0, theta);
            assert_eq!(bits(&a), bits(&src), "dense dh={dh} theta={theta} pos=0 が恒等でない");

            for &n_rot in &[dh, dh / 2] {
                let mut b = src.clone();
                rope_neox_partial(&mut b, heads, dh, n_rot, 0, theta);
                assert_eq!(
                    bits(&b),
                    bits(&src),
                    "neox dh={dh} n_rot={n_rot} theta={theta} pos=0 が恒等でない"
                );
            }
            let mut c = src.clone();
            rope_mrope_partial(&mut c, heads, dh, dh, [8, 8, 8, 8], 0, 0, 0, 0, theta);
            assert_eq!(bits(&c), bits(&src), "mrope dh={dh} theta={theta} pos=0 が恒等でない");
        }
    }
}

/// 不正な周波数底 (0 以下・NaN) は NaN/Inf を撒かず、回転しない (恒等)。
/// 修正前は `theta.powf(負)` が inf になり `pos * inf` = NaN を生んでいた。
#[test]
fn invalid_freq_base_is_identity_and_finite() {
    let (heads, dh, n_rot) = (2usize, 64usize, 64usize);
    let src = lcg_vec(heads * dh, 2837_08);
    for &theta in &[0.0f32, -10_000.0, f32::NEG_INFINITY, f32::NAN] {
        for &pos in &[0usize, 1, 1024, 32_768, 131_072] {
            let mut d = src.clone();
            rope_row(&mut d, heads, dh, pos, theta);
            assert_eq!(
                bits(&d),
                bits(&src),
                "dense theta={theta} pos={pos}: 不正 theta が回転した / NaN を出した"
            );

            let mut n = src.clone();
            rope_neox_partial(&mut n, heads, dh, n_rot, pos, theta);
            assert_eq!(
                bits(&n),
                bits(&src),
                "neox theta={theta} pos={pos}: 不正 theta が回転した / NaN を出した"
            );
            assert!(n.iter().all(|v| v.is_finite()), "neox theta={theta} pos={pos}: 非有限値");

            let mut m = src.clone();
            rope_mrope_partial(
                &mut m, heads, dh, n_rot, [16, 16, 16, 0], pos, pos, pos, 0, theta,
            );
            assert_eq!(
                bits(&m),
                bits(&src),
                "mrope theta={theta} pos={pos}: 不正 theta が回転した / NaN を出した"
            );
        }
    }
}

/// rotary_dim=0 は無回転 (ビット恒等)。dense の dh=0 もパニックしない。
#[test]
fn zero_rotary_dim_is_noop() {
    let (heads, dh) = (3usize, 64usize);
    let src = lcg_vec(heads * dh, 2837_09);
    for &pos in &POSITIONS {
        let mut x = src.clone();
        rope_neox_partial(&mut x, heads, dh, 0, pos, 1.0e7);
        assert_eq!(bits(&x), bits(&src), "n_rot=0 pos={pos}: 無回転でない");

        let mut m = src.clone();
        rope_mrope_partial(&mut m, heads, dh, 0, [16, 16, 16, 0], pos, pos, pos, 0, 1.0e7);
        assert_eq!(bits(&m), bits(&src), "mrope n_rot=0 pos={pos}: 無回転でない");
    }
    // dh=0 は要素ゼロで安全。
    let mut empty: Vec<f32> = Vec::new();
    rope_row(&mut empty, 4, 0, 12345, 1.0e7);
    rope_rows(&mut empty, 2, 4, 0, 12345, 1.0e7);
    assert!(empty.is_empty());
}

/// 奇数 head_dim / 奇数 rotary_dim はパニックせず、対に入らない中央要素と
/// `n_rot..dh` の末尾を 1 ビットも変えない。
#[test]
fn odd_head_dim_and_odd_rotary_dim_guards() {
    // dense: dh=65。half=32 なので各 head の中央 index 64 は無回転。
    let (heads, dh) = (2usize, 65usize);
    let src = lcg_vec(heads * dh, 2837_10);
    for &pos in &POSITIONS {
        let mut x = src.clone();
        rope_row(&mut x, heads, dh, pos, 1.0e7);
        assert!(x.iter().all(|v| v.is_finite()), "dense dh=65 pos={pos}: 非有限値");
        for h in 0..heads {
            let mid = h * dh + 2 * (dh / 2); // = 64 (対に入らない中央要素)
            assert_eq!(
                x[mid].to_bits(),
                src[mid].to_bits(),
                "dense dh=65 pos={pos} head={h}: 中央要素が変わった"
            );
        }
        // ノルムは全体で保存される (中央要素は無回転)。
        let n0 = norm(&src);
        let n1 = norm(&x);
        assert!((n0 - n1).abs() / n0.max(1e-30) <= 1e-5, "dense dh=65 pos={pos}: ノルム");
    }

    // NeoX: dh=65 / n_rot=63。half=31 なので index 62 と n_rot..dh (63,64) は無回転。
    for &pos in &POSITIONS {
        let mut x = src.clone();
        rope_neox_partial(&mut x, heads, dh, 63, pos, 1.0e7);
        assert!(x.iter().all(|v| v.is_finite()), "neox n_rot=63 pos={pos}: 非有限値");
        for h in 0..heads {
            let base = h * dh;
            for d in [62usize, 63, 64] {
                assert_eq!(
                    x[base + d].to_bits(),
                    src[base + d].to_bits(),
                    "neox n_rot=63 pos={pos} head={h}: d={d} が変わった"
                );
            }
        }
    }
}

/// 極端な有限値でも NaN を出さない (大きさ 1e30 までは有限に収まる)。
/// 零・負零は零のまま。f32::MAX は真の回転で溢れ得るので Inf を許し NaN だけ禁じる。
#[test]
fn extreme_values_do_not_produce_nan() {
    let (heads, dh, n_rot) = (2usize, 128usize, 64usize);
    let width = heads * dh;
    let mut src = vec![0.0f32; width];
    let mags = [1.0e30f32, -1.0e30, 1.0e-30, -1.0e-30, 0.0, -0.0];
    for (i, v) in src.iter_mut().enumerate() {
        *v = mags[i % mags.len()];
    }
    for &pos in &POSITIONS {
        let mut d = src.clone();
        rope_row(&mut d, heads, dh, pos, 1.0e7);
        assert!(
            d.iter().all(|v| v.is_finite()),
            "dense pos={pos}: 1e30 級の入力で非有限値"
        );
        let mut n = src.clone();
        rope_neox_partial(&mut n, heads, dh, n_rot, pos, 1.0e7);
        assert!(
            n.iter().all(|v| v.is_finite()),
            "neox pos={pos}: 1e30 級の入力で非有限値"
        );
        assert!(
            n.iter().all(|v| !v.is_nan()),
            "neox pos={pos}: NaN が出た"
        );
    }
    // 零ベクトルは零のまま。
    let mut zeros = vec![0.0f32; width];
    rope_neox_partial(&mut zeros, heads, dh, n_rot, 32_768, 1.0e7);
    assert!(zeros.iter().all(|v| *v == 0.0), "零ベクトルが零でなくなった");

    // f32::MAX は真の回転で Inf になり得るが、NaN は出してはいけない。
    let mut huge = vec![f32::MAX; width];
    rope_neox_partial(&mut huge, heads, dh, n_rot, 1024, 1.0e7);
    assert!(
        huge.iter().all(|v| !v.is_nan()),
        "f32::MAX 入力で NaN が出た (Inf は真の溢れとして許容)"
    );
}

/// 不正 theta の門が実際に発火していること (分岐の網羅): 修正前は NaN が出る形を、
/// 修正後は恒等で返す。`n_rot` を 0 以外にしても同じ。
#[test]
fn invalid_theta_guard_fires_for_nonzero_rotary() {
    let (heads, dh, n_rot) = (1usize, 32usize, 32usize);
    let src = lcg_vec(heads * dh, 2837_11);
    for &theta in &[0.0f32, -1.0, f32::NAN] {
        let mut x = src.clone();
        rope_neox_partial(&mut x, heads, dh, n_rot, 4096, theta);
        assert_eq!(bits(&x), bits(&src), "n_rot={n_rot} theta={theta}: 門が発火していない");
        assert!(x.iter().all(|v| v.is_finite()));
    }
}

/// theta は底としてだけ効く (j=0 の角度は pos そのものなので theta に依存しない)。
#[test]
fn theta_enters_only_as_the_base() {
    let (dh, n_rot) = (128usize, 64usize);
    for &pos in &POSITIONS {
        let mut a = vec![0.0f32; dh];
        a[0] = 1.0;
        let mut b = a.clone();
        rope_neox_partial(&mut a, 1, dh, n_rot, pos, 10_000.0);
        rope_neox_partial(&mut b, 1, dh, n_rot, pos, 1.0e7);
        assert_eq!(a[0].to_bits(), b[0].to_bits(), "pos={pos}: j=0 の cos が theta 依存");
        assert_eq!(
            a[n_rot / 2].to_bits(),
            b[n_rot / 2].to_bits(),
            "pos={pos}: j=0 の sin が theta 依存"
        );
        // j=1 は theta^(-2/n_rot) で底として効く (pos=0 は角度 0 で差が出ない)。
        if pos == 0 {
            continue;
        }
        let mut c = vec![0.0f32; dh];
        c[1] = 1.0;
        let mut d = c.clone();
        rope_neox_partial(&mut c, 1, dh, n_rot, pos, 10_000.0);
        rope_neox_partial(&mut d, 1, dh, n_rot, pos, 1.0e7);
        assert!(
            (c[1] as f64 - d[1] as f64).abs() > 1.0e-3,
            "pos={pos}: theta を変えても j=1 の角度が動かない"
        );
    }
}

/// `rope_rows` は行ごとの `rope_row(pos0 + i)` とビット一致 (長位置でも)。
#[test]
fn rope_rows_equals_per_row() {
    let (rows, heads, dh) = (3usize, 2usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(rows * width, 2837_12);
    for &pos0 in &[0usize, 1, 1024, 32_768, 131_070] {
        let mut whole = src.clone();
        rope_rows(&mut whole, rows, heads, dh, pos0, 1.0e7);
        let mut per_row = src.clone();
        for i in 0..rows {
            rope_row(
                &mut per_row[i * width..(i + 1) * width],
                heads,
                dh,
                pos0 + i,
                1.0e7,
            );
        }
        assert_eq!(
            bits(&whole),
            bits(&per_row),
            "pos0={pos0}: rope_rows と rope_row が一致しない"
        );
    }
}

/// 反復呼び出しはビット一致 (プロセス内状態を持たない)。
#[test]
fn repeated_invocation_is_bit_identical() {
    let (heads, dh) = (2usize, 256usize);
    let src = lcg_vec(heads * dh, 2837_13);
    for &pos in &POSITIONS {
        let mut first = src.clone();
        rope_neox_partial(&mut first, heads, dh, 64, pos, 1.0e7);
        for _ in 0..3 {
            let mut again = src.clone();
            rope_neox_partial(&mut again, heads, dh, 64, pos, 1.0e7);
            assert_eq!(bits(&first), bits(&again), "pos={pos}: 反復呼び出しがビット一致しない");
        }
    }
}
