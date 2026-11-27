//! P2047: `denno_engine::gdn` の「1 トークン逐次 (recurrent)」と「複数トークン
//! チャンク (chunked prefill)」の数値等価性、および極端な decay・長さの端で
//! 有限性を監査する CPU 専用テスト (合成小次元・外部ファイルなし)。
//!
//! 固定する契約:
//! - 逐次 (`forward_token_core*`) と一括 prefill (`forward_batch_core_gate`) は
//!   f32 ビット一致 (既存契約の再確認。Silu / Sigmoid 両ゲート)。
//! - chunked (`scan_chunked_core`) は丸め順のみ異なり、逐次と
//!   絶対 1e-4 + 相対 1e-5 以内で一致する。chunk 長 1 / 3 / 16 / 64、
//!   非倍数長、d_conv 2..8 を含む。
//! - 単一 chunk の chunked は逐次とビット一致する。
//! - conv 状態は入力だけの関数なので chunked と逐次でビット一致する。
//! - 極端な decay (ssm_a がほぼ 0 = eg≈1 / 大きく負 = eg≈0) と softplus の
//!   分岐・sigmoid の飽和でも NaN/Inf を出さず、chunked が逐次と一致する。
//! - 零入力は零出力・状態も零のまま。既存状態は零入力で単調に減衰する。
//! - `reset` 後の状態は新規状態と同じ値・同じ出力になる (出力はビット一致)。
//! - chunked を分割して連続呼び出ししても、一括逐次と同じ結果になる。
//! - f64 の独立参照実装との差が絶対 1e-4 + 相対 1e-5 以内。
//! - chunk 数が被覆より過大でも安全 (範囲外を読まない)、被覆不足は明示的に
//!   拒否される (`scan_chunked_core` の assert)。

use denno_engine::gdn::{
    forward_batch_core_gate, forward_token_core, forward_token_core_gate, scan_chunked_core,
    GateKind, GdnCore, GdnParams, GdnState, GdnWeights,
};

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

/// 小型パラメータ。dk/dv と head 数を変えてタイル repeat 規約も通す。
fn params(nk: usize, nv: usize, dk: usize, dv: usize, dc: usize, n_embd: usize) -> GdnParams {
    GdnParams {
        n_embd,
        n_k_heads: nk,
        n_v_heads: nv,
        head_k_dim: dk,
        head_v_dim: dv,
        d_conv: dc,
        eps: 1e-6,
    }
}

fn weights(p: &GdnParams, seed: u32) -> GdnWeights {
    let mut s = seed;
    GdnWeights {
        w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
        w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
        w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        ssm_a: (0..p.n_v_heads).map(|h| -0.7 - 0.1 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.05 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 0.9 + 0.1 * i as f32).collect(),
        w_out: vec_lcg(p.n_embd * p.value_dim(), &mut s),
    }
}

fn core(w: &GdnWeights) -> GdnCore<'_> {
    GdnCore {
        conv1d: &w.conv1d,
        ssm_a: &w.ssm_a,
        ssm_dt: &w.ssm_dt,
        ssm_norm: &w.ssm_norm,
    }
}

struct Batch {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta_raw: Vec<f32>,
    alpha: Vec<f32>,
    nt: usize,
}

fn batch(p: &GdnParams, nt: usize, seed: u32, scale: f32) -> Batch {
    let mut s = seed;
    Batch {
        qkv: vec_lcg(nt * p.conv_dim(), &mut s)
            .into_iter()
            .map(|v| v * scale)
            .collect(),
        z: vec_lcg(nt * p.value_dim(), &mut s)
            .into_iter()
            .map(|v| v * scale)
            .collect(),
        beta_raw: vec_lcg(nt * p.n_v_heads, &mut s),
        alpha: vec_lcg(nt * p.n_v_heads, &mut s),
        nt,
    }
}

/// 決定論的な非零初期状態 (conv プロローグと状態持ち越しを通す)。
fn state_seed(p: &GdnParams, seed: u32) -> GdnState {
    let mut s = seed;
    GdnState {
        conv: vec_lcg(p.conv_state_len(), &mut s)
            .into_iter()
            .map(|v| 0.3 * v)
            .collect(),
        ssm: vec_lcg(p.ssm_state_len(), &mut s)
            .into_iter()
            .map(|v| 0.2 * v)
            .collect(),
    }
}

// ---- 実行 -------------------------------------------------------------------

fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, b: &Batch, st: &mut GdnState) -> Vec<f32> {
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(b.nt * vd);
    for t in 0..b.nt {
        let yt = forward_token_core(
            p,
            cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            st,
        );
        y.extend_from_slice(&yt);
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn run_chunked(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    qkv: &[f32],
    z: &[f32],
    beta_raw: &[f32],
    alpha: &[f32],
    st: &mut GdnState,
    nc: usize,
    cl: usize,
) -> Vec<f32> {
    scan_chunked_core(p, cw, qkv, z, beta_raw, alpha, st, nc, cl)
}

/// 長さ n を chunk 長 c で割る (`scan_chunked_core` の一様 chunk 前提)。
fn chunk_for(n: usize, c: usize) -> (usize, usize) {
    ((n + c - 1) / c, c)
}

// ---- 検証ヘルパ --------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "長さ不一致");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// 絶対 1e-4 + 相対 1e-5 (AGENTS.md の標準) で f32 同士を比べる。
fn assert_close_std(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さ不一致");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let tol = 1e-4 + 1e-5 * y.abs();
        assert!(
            (x - y).abs() <= tol,
            "{what}[{i}]: {x} vs {y} (diff {:.3e}, tol {:.3e})",
            (x - y).abs(),
            tol
        );
    }
}

fn assert_finite(v: &[f32], what: &str) {
    for (i, x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] が有限でない: {x}");
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

// ---- 1. 逐次 vs chunked (chunk 長 1/3/16/64・非倍数長・d_conv 2..8) -----------

#[test]
fn recurrent_vs_chunked_across_chunk_sizes() {
    // d_conv = 1 は P1799 が見ているので、ここは非自明な 2..8 を厚く。
    for dc in [2usize, 3, 4, 5, 8] {
        let p = params(2, 3, 3, 2, dc, 4);
        let w = weights(&p, 0x2047_0000 + dc as u32);
        let cw = core(&w);
        for n in [1usize, 2, 3, 4, 5, 7, 16, 17, 63, 64, 65, 67, 130] {
            let b = batch(&p, n, 0x1000 + n as u32, 0.5);

            let mut st_seq = GdnState::new(&p);
            let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
            assert_finite(&y_seq, "逐次出力");
            assert_finite(&st_seq.ssm, "逐次 ssm");
            assert_finite(&st_seq.conv, "逐次 conv");

            for c in [1usize, 3, 16, 64] {
                let (nc, cl) = chunk_for(n, c);
                assert_eq!(cl, c);
                assert!(nc * cl >= n);

                let mut st_ch = GdnState::new(&p);
                let y_ch = run_chunked(
                    &p,
                    &cw,
                    &b.qkv,
                    &b.z,
                    &b.beta_raw,
                    &b.alpha,
                    &mut st_ch,
                    nc,
                    cl,
                );
                assert_eq!(y_ch.len(), n * p.value_dim());
                assert_finite(&y_ch, "chunked 出力");
                assert_finite(&st_ch.ssm, "chunked ssm");

                assert_close_std(
                    &y_ch,
                    &y_seq,
                    &format!("chunked y (d_conv={dc}, n={n}, c={c})"),
                );
                assert_close_std(
                    &st_ch.ssm,
                    &st_seq.ssm,
                    &format!("chunked ssm (d_conv={dc}, n={n}, c={c})"),
                );
                // conv 状態は入力の末尾 cs 本だけで決まる → ビット一致する。
                assert_eq!(
                    bits(&st_ch.conv),
                    bits(&st_seq.conv),
                    "conv 状態が chunk 長 {c} で不一致 (d_conv={dc}, n={n})"
                );

                // 単一 chunk は逐次 AR そのものなのでビット一致。
                if nc == 1 {
                    assert_eq!(bits(&y_ch), bits(&y_seq), "単一 chunk の y が不一致");
                    assert_eq!(
                        bits(&st_ch.ssm),
                        bits(&st_seq.ssm),
                        "単一 chunk の ssm が不一致"
                    );
                }
            }
        }
    }
}

/// 非零初期状態から始めても chunked が逐次と一致する (conv プロローグ経路)。
#[test]
fn chunked_matches_sequential_from_nonzero_state() {
    let p = params(2, 3, 3, 2, 4, 4);
    let w = weights(&p, 0x2047_1000);
    let cw = core(&w);
    for n in [1usize, 3, 17, 64, 67] {
        let b = batch(&p, n, 0x2000 + n as u32, 0.5);
        let st0 = state_seed(&p, 0x3000 + n as u32);

        let mut st_seq = st0.clone();
        let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

        for c in [1usize, 3, 16, 64] {
            let (nc, cl) = chunk_for(n, c);
            let mut st_ch = st0.clone();
            let y_ch = run_chunked(
                &p,
                &cw,
                &b.qkv,
                &b.z,
                &b.beta_raw,
                &b.alpha,
                &mut st_ch,
                nc,
                cl,
            );
            assert_close_std(&y_ch, &y_seq, &format!("非零初期 chunked y (n={n}, c={c})"));
            assert_close_std(
                &st_ch.ssm,
                &st_seq.ssm,
                &format!("非零初期 chunked ssm (n={n}, c={c})"),
            );
            assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv));
        }
    }
}

// ---- 2. 逐次 vs 一括 prefill (Silu / Sigmoid) --------------------------------

#[test]
fn batch_prefill_bitexact_both_gates() {
    for dc in [2usize, 3, 4, 5, 8] {
        let p = params(2, 3, 3, 2, dc, 4);
        let w = weights(&p, 0x2047_2000 + dc as u32);
        let cw = core(&w);
        for nt in [1usize, 2, 3, 17, 64] {
            let b = batch(&p, nt, 0x4000 + nt as u32, 0.5);
            let st0 = state_seed(&p, 0x5000 + nt as u32);
            let cd = p.conv_dim();
            let vd = p.value_dim();
            let nv = p.n_v_heads;

            for gate in [GateKind::Silu, GateKind::Sigmoid] {
                let mut st_seq = st0.clone();
                let mut y_seq = Vec::with_capacity(nt * vd);
                for t in 0..nt {
                    let yt = forward_token_core_gate(
                        &p,
                        &cw,
                        &b.qkv[t * cd..(t + 1) * cd],
                        &b.z[t * vd..(t + 1) * vd],
                        &b.beta_raw[t * nv..(t + 1) * nv],
                        &b.alpha[t * nv..(t + 1) * nv],
                        &mut st_seq,
                        gate,
                    );
                    y_seq.extend_from_slice(&yt);
                }

                let mut st_bat = st0.clone();
                let y_bat = forward_batch_core_gate(
                    &p,
                    &cw,
                    &b.qkv,
                    &b.z,
                    &b.beta_raw,
                    &b.alpha,
                    &mut st_bat,
                    gate,
                );
                assert_eq!(
                    bits(&y_seq),
                    bits(&y_bat),
                    "batch != seq (dc={dc}, nt={nt})"
                );
                assert_eq!(bits(&st_seq.ssm), bits(&st_bat.ssm));
                assert_eq!(bits(&st_seq.conv), bits(&st_bat.conv));
            }
        }
    }
}

// ---- 3. 極端な decay ---------------------------------------------------------

#[test]
fn extreme_decay_is_finite_and_equivalent() {
    let dc = 4usize;
    let p = params(2, 3, 3, 2, dc, 4);
    let n = 17usize;
    // ssm_a がほぼ 0 → eg≈1 (減衰ほぼ無し) / 大きく負 → eg≈0 (即減衰)。
    // alpha は softplus の分岐 (x>20)・大きな正負の両端を通す。
    let decays = [-1e-30f32, -1e-6, -1e-3, -1.0, -20.0, -200.0];
    let alphas = [25.0f32, 1e30, -1e30, 0.0];

    for (ai, &a) in decays.iter().enumerate() {
        for (pi, &av) in alphas.iter().enumerate() {
            let mut w = weights(&p, 0x2047_3000 + (ai * 10 + pi) as u32);
            for x in w.ssm_a.iter_mut() {
                *x = a;
            }
            let cw = core(&w);
            let mut b = batch(&p, n, 0x6000 + (ai * 10 + pi) as u32, 0.5);
            for x in b.alpha.iter_mut() {
                *x = av;
            }

            let mut st_seq = GdnState::new(&p);
            let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
            assert_finite(&y_seq, &format!("極端 decay 逐次 y (a={a}, alpha={av})"));
            assert_finite(
                &st_seq.ssm,
                &format!("極端 decay 逐次 ssm (a={a}, alpha={av})"),
            );
            assert_finite(
                &st_seq.conv,
                &format!("極端 decay 逐次 conv (a={a}, alpha={av})"),
            );

            let (nc, cl) = chunk_for(n, 3);
            let mut st_ch = GdnState::new(&p);
            let y_ch = run_chunked(
                &p,
                &cw,
                &b.qkv,
                &b.z,
                &b.beta_raw,
                &b.alpha,
                &mut st_ch,
                nc,
                cl,
            );
            assert_finite(&y_ch, &format!("極端 decay chunked y (a={a}, alpha={av})"));
            assert_finite(
                &st_ch.ssm,
                &format!("極端 decay chunked ssm (a={a}, alpha={av})"),
            );
            assert_close_std(
                &y_ch,
                &y_seq,
                &format!("極端 decay chunked vs 逐次 y (a={a}, alpha={av})"),
            );
            assert_close_std(
                &st_ch.ssm,
                &st_seq.ssm,
                &format!("極端 decay chunked vs 逐次 ssm (a={a}, alpha={av})"),
            );
            assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv));
        }
    }
}

// ---- 4. 零入力・reset --------------------------------------------------------

#[test]
fn zero_input_chunked_and_reset_invariance() {
    let p = params(2, 3, 3, 2, 3, 4);
    let w = weights(&p, 0x2047_4000);
    let cw = core(&w);
    let n = 6usize;

    let zero = Batch {
        qkv: vec![0.0; n * p.conv_dim()],
        z: vec![0.0; n * p.value_dim()],
        beta_raw: vec![0.0; n * p.n_v_heads],
        alpha: vec![0.0; n * p.n_v_heads],
        nt: n,
    };

    // 零入力 → 出力も状態も厳密に零 (逐次と chunked の両方)。
    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &zero, &mut st_seq);
    assert!(y_seq.iter().all(|&x| x == 0.0), "零入力の逐次出力が非零");
    assert!(st_seq.ssm.iter().all(|&x| x == 0.0));
    assert!(st_seq.conv.iter().all(|&x| x == 0.0));

    let (nc, cl) = chunk_for(n, 2);
    let mut st_ch = GdnState::new(&p);
    let y_ch = run_chunked(
        &p,
        &cw,
        &zero.qkv,
        &zero.z,
        &zero.beta_raw,
        &zero.alpha,
        &mut st_ch,
        nc,
        cl,
    );
    assert!(
        y_ch.iter().all(|&x| x == 0.0),
        "零入力の chunked 出力が非零"
    );
    assert!(st_ch.ssm.iter().all(|&x| x == 0.0));
    assert!(st_ch.conv.iter().all(|&x| x == 0.0));

    // 空系列は状態を触らず空を返す。
    let mut st_empty = GdnState::new(&p);
    let y_empty = run_chunked(&p, &cw, &[], &[], &[], &[], &mut st_empty, 1, 1);
    assert!(y_empty.is_empty());
    assert_eq!(bits(&st_empty.ssm), bits(&GdnState::new(&p).ssm));

    // 非零状態 + 零入力: conv が流れ切った後は eg 倍で単調減衰する。
    let mut st_decay = state_seed(&p, 0x7000);
    let before = norm(&st_decay.ssm);
    assert!(before > 0.0);
    for _ in 0..(p.d_conv + 4) {
        let _ = run_seq(&p, &cw, &zero, &mut st_decay);
    }
    assert_finite(&st_decay.ssm, "零入力減衰 ssm");
    assert!(
        norm(&st_decay.ssm) < before,
        "零入力で状態が減衰していない: {before} -> {}",
        norm(&st_decay.ssm)
    );

    // reset は新規状態と同じ値へ戻す (確保済み領域は保つ)。
    let mut st_used = state_seed(&p, 0x7001);
    let _ = run_seq(&p, &cw, &batch(&p, 5, 0x7002, 0.5), &mut st_used);
    let cap_conv = st_used.conv.capacity();
    let cap_ssm = st_used.ssm.capacity();
    st_used.reset();
    let fresh = GdnState::new(&p);
    assert_eq!(bits(&st_used.conv), bits(&fresh.conv));
    assert_eq!(bits(&st_used.ssm), bits(&fresh.ssm));
    assert_eq!(
        st_used.conv.capacity(),
        cap_conv,
        "reset が conv を再確保した"
    );
    assert_eq!(st_used.ssm.capacity(), cap_ssm, "reset が ssm を再確保した");

    // reset 後は新規状態と同じ出力 (ビット一致)。
    let b = batch(&p, 7, 0x7003, 0.5);
    let mut st_new = GdnState::new(&p);
    let y_new = run_seq(&p, &cw, &b, &mut st_new);
    let mut st_reset = state_seed(&p, 0x7004);
    let _ = run_seq(&p, &cw, &b, &mut st_reset);
    st_reset.reset();
    let y_reset = run_seq(&p, &cw, &b, &mut st_reset);
    assert_eq!(bits(&y_new), bits(&y_reset), "reset 後の出力が新規と不一致");

    // chunked でも reset 後の出力が新規と一致する。
    let (nc, cl) = chunk_for(b.nt, 3);
    let mut st_new_ch = GdnState::new(&p);
    let y_new_ch = run_chunked(
        &p,
        &cw,
        &b.qkv,
        &b.z,
        &b.beta_raw,
        &b.alpha,
        &mut st_new_ch,
        nc,
        cl,
    );
    let mut st_reset_ch = state_seed(&p, 0x7005);
    let _ = run_seq(&p, &cw, &b, &mut st_reset_ch);
    st_reset_ch.reset();
    let y_reset_ch = run_chunked(
        &p,
        &cw,
        &b.qkv,
        &b.z,
        &b.beta_raw,
        &b.alpha,
        &mut st_reset_ch,
        nc,
        cl,
    );
    assert_eq!(
        bits(&y_new_ch),
        bits(&y_reset_ch),
        "reset 後の chunked 出力が新規と不一致"
    );
    assert_eq!(bits(&st_new_ch.ssm), bits(&st_reset_ch.ssm));
}

// ---- 5. chunked の分割連続呼び出し ------------------------------------------

#[test]
fn incremental_chunked_segments_match_full_recurrence() {
    let p = params(2, 3, 3, 2, 4, 4);
    let w = weights(&p, 0x2047_5000);
    let cw = core(&w);
    let n = 40usize;
    let b = batch(&p, n, 0x8000, 0.5);
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

    // 前半 17 を chunk 長 5、後半 23 を chunk 長 4 で連続実行する。
    let split = 17usize;
    let mut st_inc = GdnState::new(&p);
    let mut y_inc = Vec::with_capacity(n * vd);
    for (lo, hi, c) in [(0usize, split, 5usize), (split, n, 4usize)] {
        let (nc, cl) = chunk_for(hi - lo, c);
        let part = run_chunked(
            &p,
            &cw,
            &b.qkv[lo * cd..hi * cd],
            &b.z[lo * vd..hi * vd],
            &b.beta_raw[lo * nv..hi * nv],
            &b.alpha[lo * nv..hi * nv],
            &mut st_inc,
            nc,
            cl,
        );
        assert_eq!(part.len(), (hi - lo) * vd);
        y_inc.extend_from_slice(&part);
    }

    assert_close_std(&y_inc, &y_seq, "分割 chunked vs 一括逐次 y");
    assert_close_std(&st_inc.ssm, &st_seq.ssm, "分割 chunked vs 一括逐次 ssm");
    assert_eq!(bits(&st_inc.conv), bits(&st_seq.conv));

    // 一括 chunked (chunk 長 16) とも一致する。
    let (nc, cl) = chunk_for(n, 16);
    let mut st_one = GdnState::new(&p);
    let y_one = run_chunked(
        &p,
        &cw,
        &b.qkv,
        &b.z,
        &b.beta_raw,
        &b.alpha,
        &mut st_one,
        nc,
        cl,
    );
    assert_close_std(&y_one, &y_inc, "一括 chunked vs 分割 chunked y");
    assert_close_std(&st_one.ssm, &st_inc.ssm, "一括 chunked vs 分割 chunked ssm");
}

// ---- 6. chunk 数の境界 (被覆) ------------------------------------------------

#[test]
fn over_specified_chunk_count_is_safe() {
    let p = params(2, 3, 3, 2, 3, 4);
    let w = weights(&p, 0x2047_6000);
    let cw = core(&w);
    for (n, nc, cl) in [(5usize, 8usize, 3usize), (3, 7, 1), (1, 4, 2)] {
        assert!(nc * cl >= n);
        let b = batch(&p, n, 0x9000 + n as u32, 0.5);
        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

        let mut st_ch = GdnState::new(&p);
        let y_ch = run_chunked(
            &p,
            &cw,
            &b.qkv,
            &b.z,
            &b.beta_raw,
            &b.alpha,
            &mut st_ch,
            nc,
            cl,
        );
        assert_eq!(y_ch.len(), n * p.value_dim());
        assert_close_std(
            &y_ch,
            &y_seq,
            &format!("過大 chunk 数 y (n={n}, nc={nc}, cl={cl})"),
        );
        assert_close_std(
            &st_ch.ssm,
            &st_seq.ssm,
            &format!("過大 chunk 数 ssm (n={n}, nc={nc}, cl={cl})"),
        );
        assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv));
    }
}

#[test]
#[should_panic(expected = "n_chunks*chunk_len < n")]
fn under_covered_chunk_count_is_rejected() {
    let p = params(2, 3, 3, 2, 3, 4);
    let w = weights(&p, 0x2047_7000);
    let cw = core(&w);
    let b = batch(&p, 5, 0xa000, 0.5);
    let mut st = GdnState::new(&p);
    // 1 chunk x 3 トークンでは 5 トークンを覆えない → 末尾が黙って零に
    // なるより前に明示的に拒否する。
    let _ = run_chunked(&p, &cw, &b.qkv, &b.z, &b.beta_raw, &b.alpha, &mut st, 1, 3);
}

// ---- 7. f64 独立参照 ---------------------------------------------------------

fn silu64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn l2_64(x: &mut [f64], eps: f64) {
    let s: f64 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (s + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// 数式を f64 で直接書き下した参照 (conv → L2 → delta rule → gated RMS)。
fn oracle_f64(p: &GdnParams, w: &GdnWeights, b: &Batch, st0: &GdnState) -> (Vec<f64>, Vec<f64>) {
    let cd = p.conv_dim();
    let dc = p.d_conv;
    let cs = dc - 1;
    let kd = p.key_dim();
    let dk = p.head_k_dim;
    let dv = p.head_v_dim;
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let eps = p.eps as f64;

    let mut conv_state: Vec<f64> = st0.conv.iter().map(|&v| v as f64).collect();
    let mut ssm: Vec<f64> = st0.ssm.iter().map(|&v| v as f64).collect();
    let mut y = vec![0.0f64; b.nt * vd];

    for t in 0..b.nt {
        // causal depthwise conv: [state (cs 本), 現トークン] をチャネルごとに畳み込む
        let mut conv_in = vec![0.0f64; cd * dc];
        for c in 0..cd {
            for j in 0..cs {
                conv_in[c * dc + j] = conv_state[c * cs + j];
            }
            conv_in[c * dc + cs] = b.qkv[t * cd + c] as f64;
        }
        let mut next_conv = vec![0.0f64; cd * cs];
        for c in 0..cd {
            for j in 0..cs {
                next_conv[c * cs + j] = conv_in[c * dc + 1 + j];
            }
        }
        let mut conv_out = vec![0.0f64; cd];
        for c in 0..cd {
            let mut acc = 0.0f64;
            for j in 0..dc {
                acc += w.conv1d[c * dc + j] as f64 * conv_in[c * dc + j];
            }
            conv_out[c] = silu64(acc);
        }
        conv_state = next_conv;

        let q_raw = &conv_out[0..kd];
        let k_raw = &conv_out[kd..2 * kd];
        let v_raw = &conv_out[2 * kd..2 * kd + vd];

        let mut q = q_raw.to_vec();
        let mut k = k_raw.to_vec();
        let q_scale = 1.0 / (dk as f64).sqrt();
        for h in 0..p.n_k_heads {
            let o = h * dk;
            l2_64(&mut q[o..o + dk], eps);
            l2_64(&mut k[o..o + dk], eps);
            for x in q[o..o + dk].iter_mut() {
                *x *= q_scale;
            }
        }

        let mut o = vec![0.0f64; vd];
        for h in 0..nv {
            let kh = h % p.n_k_heads;
            let qh = &q[kh * dk..kh * dk + dk];
            let khv = &k[kh * dk..kh * dk + dk];
            let vh = &v_raw[h * dv..h * dv + dv];
            let s = &mut ssm[h * dk * dv..(h + 1) * dk * dv];

            let g = w.ssm_a[h] as f64 * softplus64(b.alpha[t * nv + h] as f64 + w.ssm_dt[h] as f64);
            let eg = g.exp();
            let beta = sigmoid64(b.beta_raw[t * nv + h] as f64);

            for x in s.iter_mut() {
                *x *= eg;
            }
            let mut sk = vec![0.0f64; dv];
            for r in 0..dk {
                for c in 0..dv {
                    sk[c] += khv[r] * s[r * dv + c];
                }
            }
            let mut d = vec![0.0f64; dv];
            for c in 0..dv {
                d[c] = beta * (vh[c] - sk[c]);
            }
            for r in 0..dk {
                for c in 0..dv {
                    s[r * dv + c] += khv[r] * d[c];
                }
            }
            for r in 0..dk {
                for c in 0..dv {
                    o[h * dv + c] += qh[r] * s[r * dv + c];
                }
            }
        }

        for h in 0..nv {
            let obase = h * dv;
            let seg = &o[obase..obase + dv];
            let mean2: f64 = seg.iter().map(|x| x * x).sum::<f64>() / dv as f64;
            let inv = 1.0 / (mean2 + eps).sqrt();
            for c in 0..dv {
                let gate = silu64(b.z[t * vd + obase + c] as f64);
                y[t * vd + obase + c] = seg[c] * inv * w.ssm_norm[c] as f64 * gate;
            }
        }
    }
    (y, ssm)
}

fn assert_close_f64(a: &[f32], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さ不一致");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let tol = 1e-4 + 1e-5 * y.abs();
        let d = (*x as f64 - y).abs();
        assert!(
            d <= tol,
            "{what}[{i}]: {x} vs {y} (diff {d:.3e}, tol {tol:.3e})"
        );
    }
}

#[test]
fn matches_f64_reference_within_tolerance() {
    let p = params(1, 1, 2, 2, 3, 3);
    let w = weights(&p, 0x2047_8000);
    let cw = core(&w);
    for (n, seed) in [(9usize, 0xb000u32), (17, 0xb001)] {
        let b = batch(&p, n, seed, 0.5);
        let st0 = state_seed(&p, 0xc000 + n as u32);
        let (y_ref, ssm_ref) = oracle_f64(&p, &w, &b, &st0);

        let mut st_seq = st0.clone();
        let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
        assert_close_f64(&y_seq, &y_ref, &format!("逐次 y vs f64 (n={n})"));
        assert_close_f64(&st_seq.ssm, &ssm_ref, &format!("逐次 ssm vs f64 (n={n})"));

        let (nc, cl) = chunk_for(n, 4);
        let mut st_ch = st0.clone();
        let y_ch = run_chunked(
            &p,
            &cw,
            &b.qkv,
            &b.z,
            &b.beta_raw,
            &b.alpha,
            &mut st_ch,
            nc,
            cl,
        );
        assert_close_f64(&y_ch, &y_ref, &format!("chunked y vs f64 (n={n})"));
        assert_close_f64(&st_ch.ssm, &ssm_ref, &format!("chunked ssm vs f64 (n={n})"));
    }
}

// ---- 8. 決定性 ---------------------------------------------------------------

#[test]
fn chunked_is_deterministic_and_split_invariant() {
    let p = params(2, 3, 3, 2, 4, 4);
    let w = weights(&p, 0x2047_9000);
    let cw = core(&w);
    let n = 37usize;
    let b = batch(&p, n, 0xd000, 0.5);

    let mut s1 = GdnState::new(&p);
    let a = run_chunked(&p, &cw, &b.qkv, &b.z, &b.beta_raw, &b.alpha, &mut s1, 5, 8);
    let mut s2 = GdnState::new(&p);
    let c = run_chunked(&p, &cw, &b.qkv, &b.z, &b.beta_raw, &b.alpha, &mut s2, 5, 8);
    assert_eq!(bits(&a), bits(&c), "同一入力の chunked がビット不一致");
    assert_eq!(bits(&s1.ssm), bits(&s2.ssm));
    assert_eq!(bits(&s1.conv), bits(&s2.conv));

    // 分割の仕方を変えても許容差内 (丸め順のみ異なる)。
    let mut s3 = GdnState::new(&p);
    let d = run_chunked(&p, &cw, &b.qkv, &b.z, &b.beta_raw, &b.alpha, &mut s3, 1, n);
    assert_close_std(&d, &a, "chunk 長の変更で y が許容差を超えた");
    assert_close_std(&s3.ssm, &s1.ssm, "chunk 長の変更で ssm が許容差を超えた");
    assert_eq!(bits(&s3.conv), bits(&s1.conv));
    // 単一 chunk は逐次 AR とビット一致。
    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
    assert_eq!(bits(&d), bits(&y_seq), "単一 chunk が逐次 AR と不一致");
    assert_eq!(bits(&s3.ssm), bits(&st_seq.ssm));
    let _ = max_abs_diff(&a, &d);
}
