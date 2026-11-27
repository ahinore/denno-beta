//! task 1632: RoPE 周波数表・長文脈の精度監査 (CPU のみ・決定的)。
//!
//! 対象は 3 系統の回転実装:
//!
//! - `tensor::rope_row` / `rope_rows` — dense (Llama/Qwen2) の rotate_half 方式。
//!   対 `(d, d + dh/2)` を `pos * theta^(-2d/dh)` で回す。
//! - `model::qwen4exp_attn::rope_neox_partial` — Qwen3/Qwen4Exp の partial NeoX。
//!   先頭 `n_rot` 次元だけを対 `(j, j + n_rot/2)` で回す。
//! - `model::qwen4exp_attn::rope_mrope_partial` — 同じ回転で、対ごとの位置を
//!   `sections` で 3 軸 + 追加軸から選ぶ (IMRoPE)。
//!
//! 参照はすべて f64 で同じ角度式から作り、f32 実装との差を位置ごとに固定する。
//! 監査位置は 0 / 2048 / 8192 / 32768 / 131072。
//!
//! YaRN (rope.scaling) はこのツリーに実装が無い (GGUF の `rope.scaling.*` を読む
//! 箇所がゼロ)。theta は `rope_theta` / `rope.freq_base` をそのまま底に使うだけ
//! なので、監査対象は「theta が底として正しく効くこと」に限られる。
//!
//! 角度は f32 で `pos * theta^(-2j/n_rot)` を計算する。pos が大きいと角度の
//! 絶対誤差 (f32 の 1 ULP = 角度 × 約 6e-8) がそのまま cos/sin の差になるため、
//! 許容値は位置ごとに分ける (下の `TOL_*`)。値はこのモジュールの実測で決めた。

use crate::model::qwen4exp_attn::{rope_mrope_partial, rope_neox_partial};
use crate::tensor::{rope_row, rope_rows};

/// 監査する位置 (0 = 恒等、以降は 2 の冪で長文脈の各段)。
const POSITIONS: [usize; 5] = [0, 2048, 8192, 32_768, 131_072];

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

/// 角度の f32 丸めから来る許容値。角度の絶対誤差は `pos * 6e-8` 程度
/// (`pos * theta^(-2j/n)` の f32 丸め) なので、位置に比例して緩める。
///
/// 実測 (このモジュールの診断で取得、f64 参照との最大差):
/// pos 2048 / 8192 / 32768 / 131072 で dense 6.6e-5 / 2.7e-4 / 1.2e-3 / 4.9e-3、
/// neox 2.2e-5 / 9.0e-5 / 3.4e-4 / 2.0e-3。上限は実測の約 2 倍。
fn tol_for_pos(pos: usize) -> f64 {
    2.0e-6 + 8.0e-8 * pos as f64
}

// ---------------------------------------------------------------------------
// dense (tensor::rope_row / rope_rows)
// ---------------------------------------------------------------------------

/// dense 経路が f64 参照と一致する (theta 3 種・実形状 24 head / dh 256)。
#[test]
fn dense_rope_matches_f64_reference_at_audited_positions() {
    let (heads, dh) = (24usize, 256usize);
    let width = heads * dh;
    let src = lcg_vec(width, 1632_01);
    for &theta in &[10_000.0f32, 1.0e6, 1.0e7] {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_row(&mut x, heads, dh, pos, theta);
            let want = dense_ref(&src, heads, dh, pos, theta);
            let err = max_abs_err(&x, &want);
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

/// pos=0 は dense / partial のどちらもビット恒等 (角度 0 → cos=1, sin=0)。
#[test]
fn position_zero_is_bit_exact_identity() {
    let src = lcg_vec(24 * 256, 1632_02);
    for &theta in &[10_000.0f32, 1.0e7] {
        let mut a = src.clone();
        rope_row(&mut a, 24, 256, 0, theta);
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            src.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "dense pos=0 theta={theta} が恒等でない"
        );
        let mut b = src.clone();
        rope_neox_partial(&mut b, 24, 256, 64, 0, theta);
        assert_eq!(
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            src.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "neox pos=0 theta={theta} が恒等でない"
        );
    }
}

// ---------------------------------------------------------------------------
// Qwen3/Qwen4Exp partial NeoX
// ---------------------------------------------------------------------------

/// 実形状 (24 head / dh 256 / n_rot 64) で f64 参照と一致する。
#[test]
fn neox_partial_matches_f64_reference_at_audited_positions() {
    let (heads, dh, n_rot) = (24usize, 256usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(width, 1632_03);
    for &theta in &[10_000.0f32, 5.0e6, 1.0e7] {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
            let want = neox_ref(&src, heads, dh, n_rot, pos, theta);
            let err = max_abs_err(&x, &want);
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

/// partial rotary dim の契約: `n_rot..dh` は 1 ビットも変わらず、
/// 回転するのは各 head の先頭 `n_rot` 次元だけ。
#[test]
fn partial_rotary_dim_leaves_tail_untouched() {
    let (heads, dh) = (4usize, 32usize);
    let src = lcg_vec(heads * dh, 1632_04);
    for &n_rot in &[0usize, 2, 8, 16, 32] {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, 1.0e7);
            for h in 0..heads {
                let base = h * dh;
                for d in n_rot..dh {
                    assert_eq!(
                        x[base + d].to_bits(),
                        src[base + d].to_bits(),
                        "n_rot={n_rot} pos={pos}: head {h} の d={d} (>= n_rot) が変わった"
                    );
                }
            }
            if n_rot == 0 {
                assert_eq!(
                    x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    src.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n_rot=0 は無回転のはず"
                );
            }
        }
    }
}

/// 回転は各 head の先頭 n_rot 次元の対の中だけで閉じる (head をまたがない)。
/// head ごとに単独で回した結果と連結がビット一致する。
#[test]
fn partial_rotation_stays_within_each_head() {
    let (heads, dh, n_rot) = (3usize, 64usize, 32usize);
    let src = lcg_vec(heads * dh, 1632_05);
    for &pos in &POSITIONS {
        let mut whole = src.clone();
        rope_neox_partial(&mut whole, heads, dh, n_rot, pos, 1.0e7);
        for h in 0..heads {
            let mut one = src[h * dh..(h + 1) * dh].to_vec();
            rope_neox_partial(&mut one, 1, dh, n_rot, pos, 1.0e7);
            assert_eq!(
                whole[h * dh..(h + 1) * dh]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "pos={pos} head={h}: 単独回転と一致しない"
            );
        }
    }
}

/// theta は底として効く (指数側にスケールが入っていない)。
/// 同じ (pos, j) で theta を変えたときの角度比が f64 の式と一致する。
#[test]
fn theta_enters_only_as_the_base() {
    let (dh, n_rot, pos) = (256usize, 64usize, 8192usize);
    let theta_a = 10_000.0f32;
    let theta_b = 1.0e7f32;
    // 1 要素だけ立てて、対 (j, j + n_rot/2) の cos / sin を読む。
    let mut a = vec![0.0f32; dh];
    a[0] = 1.0;
    let mut b = a.clone();
    rope_neox_partial(&mut a, 1, dh, n_rot, pos, theta_a);
    rope_neox_partial(&mut b, 1, dh, n_rot, pos, theta_b);
    // d=0 の角度は theta に依らず pos (theta^0 = 1)。
    assert_eq!(
        a[0].to_bits(),
        b[0].to_bits(),
        "d=0 の角度が theta に依存した (theta^0 が 1 でない)"
    );
    // d=1 は theta^(-2/n_rot)。対は (1, 1 + n_rot/2) なので x[1] が cos になる。
    let half = n_rot / 2;
    let mut c = vec![0.0f32; dh];
    c[1] = 1.0;
    let mut d = c.clone();
    rope_neox_partial(&mut c, 1, dh, n_rot, pos, theta_a);
    rope_neox_partial(&mut d, 1, dh, n_rot, pos, theta_b);
    let ang_a = pos as f64 * (theta_a as f64).powf(-2.0 / n_rot as f64);
    let ang_b = pos as f64 * (theta_b as f64).powf(-2.0 / n_rot as f64);
    assert!(
        (c[1] as f64 - ang_a.cos()).abs() <= tol_for_pos(pos),
        "theta_a d=1: {} vs {}",
        c[1],
        ang_a.cos()
    );
    assert!(
        (d[1] as f64 - ang_b.cos()).abs() <= tol_for_pos(pos),
        "theta_b d=1"
    );
    assert!(
        (c[1 + half] as f64 - ang_a.sin()).abs() <= tol_for_pos(pos),
        "sin 側の対が (1, 1+n_rot/2) でない"
    );
    assert!(
        (c[1] as f64 - d[1] as f64).abs() > 1e-3,
        "theta を変えても角度が動かない (底として使われていない)"
    );
}

// ---------------------------------------------------------------------------
// M-RoPE (IMRoPE)
// ---------------------------------------------------------------------------

/// テキストのみの入力 (t=h=w) では M-RoPE が通常の partial NeoX とビット一致。
#[test]
fn mrope_text_mode_matches_neox_at_audited_positions() {
    let (heads, dh, n_rot) = (8usize, 128usize, 64usize);
    let src = lcg_vec(heads * dh, 1632_06);
    let sections = [16u32, 16, 16, 0];
    for &pos in &POSITIONS {
        let mut a = src.clone();
        rope_neox_partial(&mut a, heads, dh, n_rot, pos, 1.0e7);
        let mut b = src.clone();
        rope_mrope_partial(&mut b, heads, dh, n_rot, sections, pos, pos, pos, 0, 1.0e7);
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "pos={pos}: テキストモードの M-RoPE が partial NeoX と一致しない"
        );
    }
}

/// M-RoPE の軸選択: 対 j の sector が t/h/w/e のどれを指すかを f64 参照で固定。
/// 3 軸に違う位置を与え、各対の角度が選ばれた軸の位置で決まることを確認する。
#[test]
fn mrope_axis_selection_matches_f64_reference() {
    let (heads, dh, n_rot) = (2usize, 64usize, 32usize);
    let sections = [4u32, 4, 4, 2];
    let src = lcg_vec(heads * dh, 1632_07);
    let (pos_t, pos_h, pos_w, pos_e) = (100usize, 2048, 8192, 32_768);
    let theta = 1.0e7f32;

    let mut got = src.clone();
    rope_mrope_partial(
        &mut got, heads, dh, n_rot, sections, pos_t, pos_h, pos_w, pos_e, theta,
    );

    let s: [usize; 4] = [
        sections[0] as usize,
        sections[1] as usize,
        sections[2] as usize,
        sections[3] as usize,
    ];
    let sect_dims = s[0] + s[1] + s[2] + s[3];
    let half = n_rot / 2;
    let mut want = src.iter().map(|v| *v as f64).collect::<Vec<_>>();
    for h in 0..heads {
        let base = h * dh;
        for j in 0..half {
            let sector = if sect_dims == 0 { 0 } else { j % sect_dims };
            let pos = if sector % 3 == 1 && sector < 3 * s[1] {
                pos_h
            } else if sector % 3 == 2 && sector < 3 * s[2] {
                pos_w
            } else if sector % 3 == 0 && sector < 3 * s[0] {
                pos_t
            } else {
                pos_e
            };
            let ang = pos as f64 * (theta as f64).powf(-2.0 * j as f64 / n_rot as f64);
            let (c, sn) = (ang.cos(), ang.sin());
            let (x0, x1) = (src[base + j] as f64, src[base + half + j] as f64);
            want[base + j] = x0 * c - x1 * sn;
            want[base + half + j] = x0 * sn + x1 * c;
        }
    }
    let err = max_abs_err(&got, &want);
    assert!(
        err <= tol_for_pos(32_768),
        "M-RoPE の軸選択が f64 参照と一致しない (差 {err:.3e})"
    );
}

/// sections が全て 0 でもパニックせず、全ての対が追加軸 (pos_e) を使う
/// (ggml の `sector < 3*s` が常に偽 → else 分岐)。
#[test]
fn mrope_zero_sections_uses_extra_axis() {
    let src = lcg_vec(2 * 64, 1632_08);
    let mut x = src.clone();
    rope_mrope_partial(&mut x, 2, 64, 32, [0, 0, 0, 0], 0, 0, 0, 7, 1.0e7);
    let mut y = src.clone();
    rope_neox_partial(&mut y, 2, 64, 32, 7, 1.0e7);
    assert_eq!(
        x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "sections=0 は追加軸 (pos_e) の通常 RoPE に縮退するはず"
    );
}

// ---------------------------------------------------------------------------
// 長文脈の数値健全性
// ---------------------------------------------------------------------------

/// 131072 まで回転してもノルムが保存される (f64 で評価、相対 1e-5)。
#[test]
fn norm_preserved_up_to_131072() {
    let (heads, dh, n_rot) = (8usize, 256usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(width, 1632_09);
    for &pos in &POSITIONS {
        let mut x = src.clone();
        rope_neox_partial(&mut x, heads, dh, n_rot, pos, 1.0e7);
        for h in 0..heads {
            let base = h * dh;
            let n0: f64 = src[base..base + dh]
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum::<f64>()
                .sqrt();
            let n1: f64 = x[base..base + dh]
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum::<f64>()
                .sqrt();
            let rel = (n0 - n1).abs() / n0.max(1e-30);
            assert!(
                rel <= 1e-5,
                "pos={pos} head={h}: ノルム保存が崩れた (rel={rel:.3e})"
            );
        }
    }
}

/// 同じ入力への反復呼び出しはビット一致 (プロセス内状態を持たない)。
/// 表引き経路 (`DENNO_PF_ATT_ROPE_TAB` 既定 ON) の状態も含めて確認する。
#[test]
fn repeated_invocation_is_bit_identical() {
    let (heads, dh, n_rot) = (4usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 1632_10);
    for &pos in &POSITIONS {
        let mut first = src.clone();
        rope_neox_partial(&mut first, heads, dh, n_rot, pos, 1.0e7);
        for _ in 0..3 {
            let mut again = src.clone();
            rope_neox_partial(&mut again, heads, dh, n_rot, pos, 1.0e7);
            assert_eq!(
                first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "pos={pos}: 反復呼び出しがビット一致しない"
            );
        }
    }
}

/// `rope_rows` は行ごとの `rope_row(pos0 + i)` とビット一致 (長位置でも)。
#[test]
fn rope_rows_equals_per_row_at_long_positions() {
    let (rows, heads, dh) = (3usize, 4usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(rows * width, 1632_11);
    for &pos0 in &[0usize, 2048, 8192, 32_768, 131_070] {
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
            whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            per_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "pos0={pos0}: rope_rows と rope_row が一致しない"
        );
    }
}
