//! task 2457: RoPE / M-RoPE の極端位置 (256K / 1M) 精度監査。CPU のみ・決定的。
//!
//! 対象はこのツリーの全 RoPE 系統:
//!
//! - `tensor::rope_row` / `tensor::rope_rows` — dense (Llama/Qwen2) の rotate_half 方式。
//!   対 `(d, d + dh/2)` を `pos * theta^(-2d/dh)` で回す。
//! - `model::qwen4exp_attn::rope_neox_partial` — Qwen3/Qwen4Exp の partial NeoX。
//!   先頭 `n_rot` 次元だけを対 `(j, j + n_rot/2)` で回す。実装は 2 系統あり、
//!   対の本数 `n_rot/2 <= 128` なら表引き版 (既定)、超えると対ごとに
//!   `powf`/`cos`/`sin` を払い直す従来版に落ちる (`DENNO_PF_ATT_ROPE_TAB=0` で常に従来版)。
//! - `model::qwen4exp_attn::rope_mrope_partial` — 同じ回転で、対ごとの位置を
//!   `sections` で 3 軸 + 追加軸から選ぶ (IMRoPE)。角度を head ごとに払い直すので、
//!   表引き版の演算列の基準になる。
//! - `model::qwen35::rope_partial_interleaved` — interleaved 方式 (対 `(2d, 2d+1)`)。
//!   非公開関数なので、極端位置の突き合わせは同モジュールの
//!   `rope_partial_interleaved_matches_f64_reference_at_long_positions` が持つ。
//! - `model::qwen4exp_qsa` の indexer / pool key は `rope_neox_partial` を呼ぶだけ。
//!
//! 参照はすべて f64 で同じ角度式から作り、f32 実装との差を位置ごとに固定する。
//!
//! ## 数値の扱い (実測)
//!
//! 角度は `pos as f32 * theta.powf(-2j/n_rot)` で、f32 の丸め誤差は角度に比例する
//! (`f32` の 1 ULP ≈ 6e-8 × 角度)。cos/sin の誤差はそのまま出力の絶対誤差になるので、
//! 許容値は位置に線形な `2e-6 + 8e-8 * pos` とする (task 1632 と同じ式)。
//!
//! このファイルの実測 (24 head / dh 256 / theta 1e4 と 1e7 の最大、f64 参照との差):
//!
//! | pos     | dense   | neox(表) | neox(従来) | mrope   | 許容    |
//! |---------|---------|----------|------------|---------|---------|
//! | 65536   | 2.3e-3  | 1.1e-3   | 3.1e-3     | 1.1e-3  | 5.2e-3  |
//! | 262144  | 9.2e-3  | 4.3e-3   | 1.2e-2     | 4.3e-3  | 2.1e-2  |
//! | 1048576 | 3.8e-2  | 1.4e-2   | 5.5e-2     | 1.4e-2  | 8.4e-2  |
//!
//! 誤差は角度の f32 丸めだけで説明でき、回転のノルムは 1e-5 相対で保存される。
//! 位置そのものは `pos as f32` なので 2^24 = 16777216 以上は隣接位置が同じ値に
//! 潰れる (この監査範囲 1M では起きない。`position_index_resolution_is_exact` が
//! 2^20 までの厳密性と 2^24 の限界を固定する)。
//!
//! YaRN (`rope.scaling.*`) はこのツリーに実装が無い。theta は `rope_theta` /
//! `rope.freq_base` をそのまま底に使うだけなので、監査は「theta が底としてだけ
//! 効くこと」に限られる。

use denno_engine::model::qwen4exp_attn::{rope_mrope_partial, rope_neox_partial};
use denno_engine::tensor::{rope_row, rope_rows};

/// 監査する極端位置 (256K / 1M と、その 1/4)。
const POSITIONS: [usize; 3] = [65_536, 262_144, 1_048_576];

/// 位置に線形な許容値。角度の f32 丸め (1 ULP ≈ 6e-8 × 角度) が出力に写る分。
/// 上の表の実測最大 (5.5e-2 @ 1M) に対して約 1.5 倍の余裕がある。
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

fn max_abs_err(got: &[f32], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - *w).abs())
        .fold(0.0f64, f64::max)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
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
// dense (tensor::rope_row / rope_rows)
// ---------------------------------------------------------------------------

/// dense 経路が極端位置でも f64 参照と一致する (実形状 24 head / dh 256)。
#[test]
fn dense_matches_f64_reference_at_extreme_positions() {
    let (heads, dh) = (24usize, 256usize);
    let src = lcg_vec(heads * dh, 2457_01);
    for &theta in &[10_000.0f32, 1.0e6, 1.0e7] {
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

/// `rope_rows` は行ごとの `rope_row(pos0 + i)` とビット一致 (2^20 境界をまたぐ)。
#[test]
fn rope_rows_equals_per_row_at_extreme_positions() {
    let (rows, heads, dh) = (3usize, 4usize, 64usize);
    let width = heads * dh;
    let src = lcg_vec(rows * width, 2457_02);
    for &pos0 in &[65_534usize, 262_142, 1_048_575] {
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

// ---------------------------------------------------------------------------
// Qwen3/Qwen4Exp partial NeoX (表引き版 / 従来版)
// ---------------------------------------------------------------------------

/// 表引き版 (実形状 n_rot 64 = 対 32 本) が極端位置で f64 参照と一致する。
#[test]
fn neox_table_path_matches_f64_reference_at_extreme_positions() {
    let (heads, dh, n_rot) = (24usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 2457_03);
    for &theta in &[10_000.0f32, 5.0e6, 1.0e7] {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
            let err = max_abs_err(&x, &neox_ref(&src, heads, dh, n_rot, pos, theta));
            assert!(
                err <= tol_for_pos(pos),
                "neox(表) theta={theta} pos={pos}: f64 参照との差 {err:.3e} が許容 {:.3e} を超えた",
                tol_for_pos(pos)
            );
            assert!(
                x.iter().all(|v| v.is_finite()),
                "neox(表) theta={theta} pos={pos}: 非有限値"
            );
        }
    }
}

/// 従来版 (対ごとに `powf`/`cos`/`sin` を払い直す経路) を強制して同じ監査をする。
/// `n_rot/2 = 129 > 128` なので表引き版の上限を超え、必ず従来版に入る。
#[test]
fn neox_serial_fallback_path_matches_f64_reference_at_extreme_positions() {
    let (heads, dh, n_rot) = (8usize, 320usize, 258usize);
    assert!(
        n_rot / 2 > 128,
        "従来版を強制するには n_rot/2 > 表の上限 (128) が要る"
    );
    let src = lcg_vec(heads * dh, 2457_04);
    for &theta in &[10_000.0f32, 1.0e7] {
        for &pos in &POSITIONS {
            let mut x = src.clone();
            rope_neox_partial(&mut x, heads, dh, n_rot, pos, theta);
            let err = max_abs_err(&x, &neox_ref(&src, heads, dh, n_rot, pos, theta));
            assert!(
                err <= tol_for_pos(pos),
                "neox(従来) theta={theta} pos={pos}: f64 参照との差 {err:.3e} が許容 {:.3e} を超えた",
                tol_for_pos(pos)
            );
            assert!(
                x.iter().all(|v| v.is_finite()),
                "neox(従来) theta={theta} pos={pos}: 非有限値"
            );
        }
    }
}

/// 表引き版と従来版の演算列が同じであること (極端位置でもビット一致)。
///
/// `rope_mrope_partial` は角度を head ごとに払い直す (= 従来版と同じ式・同じ順) ので、
/// テキストモード (t=h=w) で両者を突き合わせれば表引き版の基準比較になる。
#[test]
fn table_and_serial_arithmetic_agree_bitwise_at_extreme_positions() {
    let (heads, dh, n_rot) = (8usize, 128usize, 64usize);
    let src = lcg_vec(heads * dh, 2457_05);
    let sections = [16u32, 16, 16, 0];
    for &theta in &[10_000.0f32, 1.0e7] {
        for &pos in &POSITIONS {
            let mut tab = src.clone();
            rope_neox_partial(&mut tab, heads, dh, n_rot, pos, theta);
            let mut serial = src.clone();
            rope_mrope_partial(
                &mut serial,
                heads,
                dh,
                n_rot,
                sections,
                pos,
                pos,
                pos,
                0,
                theta,
            );
            assert_eq!(
                bits(&tab),
                bits(&serial),
                "theta={theta} pos={pos}: 表引き版と従来版の演算列が一致しない"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// M-RoPE (IMRoPE)
// ---------------------------------------------------------------------------

/// 3 軸に違う極端位置を与え、各対の角度が選ばれた軸の位置で決まることを f64 で固定。
#[test]
fn mrope_axis_selection_at_extreme_positions() {
    let (heads, dh, n_rot) = (2usize, 64usize, 32usize);
    let sections = [4u32, 4, 4, 2];
    let src = lcg_vec(heads * dh, 2457_06);
    let (pos_t, pos_h, pos_w, pos_e) = (65_536usize, 262_144, 1_048_576, 1_048_574);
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
        err <= tol_for_pos(1_048_576),
        "M-RoPE の軸選択が f64 参照と一致しない (差 {err:.3e})"
    );
}

/// 軸ごとに位置が違えば結果も違う (軸選択が実際に効いていることの確認)。
/// 全軸同じ位置にすると全対が同じ角度になり、テキストモードと一致する。
#[test]
fn mrope_axis_positions_are_not_collapsed() {
    let (heads, dh, n_rot) = (2usize, 64usize, 32usize);
    let src = lcg_vec(heads * dh, 2457_07);
    let mut split = src.clone();
    rope_mrope_partial(
        &mut split,
        heads,
        dh,
        n_rot,
        [4, 4, 4, 2],
        65_536,
        262_144,
        1_048_576,
        1_048_574,
        1.0e7,
    );
    let mut same = src.clone();
    rope_mrope_partial(
        &mut same,
        heads,
        dh,
        n_rot,
        [4, 4, 4, 2],
        65_536,
        65_536,
        65_536,
        65_536,
        1.0e7,
    );
    assert_ne!(
        bits(&split),
        bits(&same),
        "軸ごとに位置を変えても出力が同じ (位置の選択が効いていない)"
    );
}

// ---------------------------------------------------------------------------
// ノルム保存・角度の巻き戻し (argument reduction)
// ---------------------------------------------------------------------------

/// 1M まで回転しても head ごとのノルムが保存される (f64 で評価、相対 1e-5)。
#[test]
fn norm_preserved_at_extreme_positions() {
    let (heads, dh, n_rot) = (8usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 2457_08);
    for &theta in &[10_000.0f32, 1.0e7] {
        for &pos in &POSITIONS {
            let mut dense = src.clone();
            rope_row(&mut dense, heads, dh, pos, theta);
            let mut neox = src.clone();
            rope_neox_partial(&mut neox, heads, dh, n_rot, pos, theta);
            for (name, x) in [("dense", &dense), ("neox", &neox)] {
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
                        "{name} theta={theta} pos={pos} head={h}: ノルム保存が崩れた (rel={rel:.3e})"
                    );
                }
            }
        }
    }
}

/// 回転する対ごとの半径 `x0^2 + x1^2` が保存される (f64 で評価、相対 1e-6)。
/// ノルム保存より強い: 対の外へ値が漏れていないことの確認。
#[test]
fn rotated_pair_radius_preserved_at_extreme_positions() {
    let (heads, dh, n_rot) = (4usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 2457_09);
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

/// 角度が 1e6 rad を超えても `cos` / `sin` の引数低減が壊れない。
///
/// f32 の `cos` / `sin` に「同じ f32 角度」を f64 で渡した値と比べる。ここが崩れると
/// 位置に依らず回転がデタラメになる (角度の丸めとは別の故障モード)。
#[test]
fn trig_argument_reduction_is_sane_at_extreme_positions() {
    let theta = 1.0e7f32;
    let n_rot = 64usize;
    for &pos in &POSITIONS {
        let posf = pos as f32;
        for j in 0..n_rot / 2 {
            let ang = posf * theta.powf(-2.0 * j as f32 / n_rot as f32);
            assert!(ang.is_finite() && ang >= 0.0, "pos={pos} j={j}: 角度が異常");
            let (c32, s32) = (ang.cos(), ang.sin());
            let (c64, s64) = ((ang as f64).cos(), (ang as f64).sin());
            assert!(
                (c32 as f64 - c64).abs() <= 1.0e-6,
                "pos={pos} j={j}: cos の引数低減がずれた (ang={ang}, 差 {:.3e})",
                (c32 as f64 - c64).abs()
            );
            assert!(
                (s32 as f64 - s64).abs() <= 1.0e-6,
                "pos={pos} j={j}: sin の引数低減がずれた (ang={ang}, 差 {:.3e})",
                (s32 as f64 - s64).abs()
            );
            assert!(
                (-1.0..=1.0).contains(&c32) && (-1.0..=1.0).contains(&s32),
                "pos={pos} j={j}: cos/sin が [-1, 1] の外 (c={c32}, s={s32})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// theta (周波数底) の効き方
// ---------------------------------------------------------------------------

/// theta は底としてだけ効く: 対 j=0 の角度は `pos` そのものなので、
/// theta を変えても出力がビット一致する (極端位置でも `theta^0 == 1`)。
#[test]
fn theta_enters_only_as_the_base_at_extreme_positions() {
    let (dh, n_rot) = (256usize, 64usize);
    for &pos in &POSITIONS {
        let mut a = vec![0.0f32; dh];
        a[0] = 1.0;
        let mut b = a.clone();
        rope_neox_partial(&mut a, 1, dh, n_rot, pos, 10_000.0);
        rope_neox_partial(&mut b, 1, dh, n_rot, pos, 1.0e7);
        assert_eq!(
            a[0].to_bits(),
            b[0].to_bits(),
            "pos={pos}: j=0 の cos が theta 依存"
        );
        assert_eq!(
            a[n_rot / 2].to_bits(),
            b[n_rot / 2].to_bits(),
            "pos={pos}: j=0 の sin が theta 依存"
        );
        // j=1 は theta^(-2/n_rot) で底として効く (f64 参照と一致し、theta 間で差が出る)。
        let mut c = vec![0.0f32; dh];
        c[1] = 1.0;
        let mut d = c.clone();
        rope_neox_partial(&mut c, 1, dh, n_rot, pos, 10_000.0);
        rope_neox_partial(&mut d, 1, dh, n_rot, pos, 1.0e7);
        let ang_a = pos as f64 * (10_000.0f64).powf(-2.0 / n_rot as f64);
        assert!(
            (c[1] as f64 - ang_a.cos()).abs() <= tol_for_pos(pos),
            "pos={pos}: j=1 の cos が f64 参照と違う (theta が底として効いていない)"
        );
        assert!(
            (c[1] as f64 - d[1] as f64).abs() > 1.0e-3,
            "pos={pos}: theta を変えても j=1 の角度が動かない"
        );
    }
}

// ---------------------------------------------------------------------------
// 決定性・位置の分解能
// ---------------------------------------------------------------------------

/// 同じ入力への反復呼び出しはビット一致 (極端位置でもプロセス内状態を持たない)。
#[test]
fn repeated_invocation_is_bit_identical_at_extreme_positions() {
    let (heads, dh, n_rot) = (4usize, 256usize, 64usize);
    let src = lcg_vec(heads * dh, 2457_10);
    for &pos in &POSITIONS {
        let mut first = src.clone();
        rope_neox_partial(&mut first, heads, dh, n_rot, pos, 1.0e7);
        for _ in 0..3 {
            let mut again = src.clone();
            rope_neox_partial(&mut again, heads, dh, n_rot, pos, 1.0e7);
            assert_eq!(
                bits(&first),
                bits(&again),
                "pos={pos}: 反復呼び出しがビット一致しない"
            );
        }
    }
}

/// 位置は `pos as f32` で角度に入る。監査範囲 (<= 2^20) では 1 対 1 で、
/// 2^24 = 16777216 以上は隣接位置が同じ値に潰れる (既知の限界として明示)。
#[test]
fn position_index_resolution_is_exact() {
    for &pos in &POSITIONS {
        assert_eq!(
            (pos as f32) as usize,
            pos,
            "pos={pos} が f32 で厳密に表現されない (監査範囲の前提が崩れた)"
        );
    }
    // 2^24 は f32 の仮数 24 bit の上限。2^24 + 1 は 2^24 に丸まる。
    assert_eq!((16_777_216usize as f32) as usize, 16_777_216);
    assert_eq!(
        (16_777_217usize as f32) as usize,
        16_777_216,
        "f32 位置の分解能の限界 (2^24) が変わった。f64 位置に移したならこのテストを更新する"
    );
    // 監査範囲の上端では隣接位置がまだ別の回転になる。
    let mut a = lcg_vec(64, 2457_11);
    let mut b = a.clone();
    rope_row(&mut a, 1, 64, 1_048_575, 1.0e7);
    rope_row(&mut b, 1, 64, 1_048_576, 1.0e7);
    assert_ne!(bits(&a), bits(&b), "2^20 付近で隣接位置が同じ回転になった");
}
