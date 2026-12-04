//! Task 4239: GDN (Gated DeltaNet) CPU 状態更新の不変条件テスト。
//!
//! CPU のみ・合成小次元・外部ファイルなし。対象は公開 API だけ:
//! `GdnParams` / `GdnWeights` / `GdnState` / `GdnCore` / `forward_token_core` /
//! `forward_token_core_gate` / `scan_chunked_core` / `chunk_plan`。
//!
//! 固定する契約:
//! - chunked スキャンは逐次 AR と数学的に等価 (丸めのみ異なる。maxabs < 1e-5)。
//!   chunk 境界の末尾が chunk 長の倍数でない場合・複数分割・chunk_len = 1 を含む。
//! - 状態の reset / clone スナップショット / 復元は決定論的 (bit 一致)。
//! - 極端な減衰 (eg → 0 / eg → 1)・beta = 0・q/k/v = 0・巨大有限入力・空系列で
//!   panic / OOB / 非有限値 (NaN/Inf) を出さない。
//!
//! 値の基準は逐次 AR (`forward_token_core`)。chunked は「同じ入力・同じ初期状態
//! から同じ最終状態・同じ出力」を許容差内で満たすことを要求する。

use denno_engine::gdn::{
    chunk_plan, forward_token_core, forward_token_core_gate, scan_chunked_core, GateKind, GdnCore,
    GdnParams, GdnState, GdnWeights,
};

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

/// 小型パラメータ: hidden 6 / K2 V2 / dk 4 / dv 4 / conv 4。
fn params() -> GdnParams {
    GdnParams {
        n_embd: 6,
        n_k_heads: 2,
        n_v_heads: 2,
        head_k_dim: 4,
        head_v_dim: 4,
        d_conv: 4,
        eps: 1e-6,
    }
}

/// k/v ヘッド数が異なる (タイル repeat 規約) 小型パラメータ。
fn params_tiled() -> GdnParams {
    GdnParams {
        n_embd: 4,
        n_k_heads: 1,
        n_v_heads: 3,
        head_k_dim: 2,
        head_v_dim: 3,
        d_conv: 3,
        eps: 1e-6,
    }
}

fn weights(p: &GdnParams) -> GdnWeights {
    let mut s = 0x4239_0001u32;
    GdnWeights {
        w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
        w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
        w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        // ssm_a は負 (減衰契約)。head ごとに少し変える。
        ssm_a: (0..p.n_v_heads).map(|h| -0.9 - 0.2 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.1 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 1.0 + 0.05 * i as f32).collect(),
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

/// 投影済み行 (qkv/z/beta/alpha をトークン方向に平坦化)。
struct Rows {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    n: usize,
}

fn rows_from(p: &GdnParams, n: usize, seed: u32) -> Rows {
    let mut s = seed;
    Rows {
        qkv: vec_lcg(n * p.qkv_dim(), &mut s),
        z: vec_lcg(n * p.value_dim(), &mut s),
        beta: vec_lcg(n * p.n_v_heads, &mut s),
        alpha: vec_lcg(n * p.n_v_heads, &mut s),
        n,
    }
}

fn nonzero_state(p: &GdnParams, seed: u32) -> GdnState {
    let mut s = seed;
    GdnState {
        conv: vec_lcg(p.conv_state_len(), &mut s),
        ssm: vec_lcg(p.ssm_state_len(), &mut s),
    }
}

// ---- 検証ヘルパ --------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    let d = max_abs_diff(a, b);
    assert!(d <= tol, "{what}: max abs diff {d} > {tol}");
}

fn assert_finite(v: &[f32], what: &str) {
    for (i, &x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] is not finite: {x}");
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// 逐次 AR 参照 (out_w 投影前の y [n × value_dim])。
fn ar_rows(p: &GdnParams, cw: &GdnCore<'_>, r: &Rows, st: &mut GdnState) -> Vec<f32> {
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = vec![0.0f32; r.n * vd];
    for t in 0..r.n {
        let yt = forward_token_core(
            p,
            cw,
            &r.qkv[t * cd..(t + 1) * cd],
            &r.z[t * vd..(t + 1) * vd],
            &r.beta[t * nv..(t + 1) * nv],
            &r.alpha[t * nv..(t + 1) * nv],
            st,
        );
        y[t * vd..(t + 1) * vd].copy_from_slice(&yt);
    }
    y
}

/// 指定分割で chunked スキャンを回す。
fn chunked_rows(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    r: &Rows,
    st: &mut GdnState,
    n_chunks: usize,
    chunk_len: usize,
) -> Vec<f32> {
    scan_chunked_core(
        p, cw, &r.qkv, &r.z, &r.beta, &r.alpha, st, n_chunks, chunk_len,
    )
}

// ---- 1. 逐次 AR と chunked の等価性 ------------------------------------------

/// 零状態からの多段系列。末尾が chunk 長の倍数でない分割 (n=11, 4×3 chunks)
/// で chunked が逐次 AR と一致し、最終 conv/SSM 状態も一致する。
#[test]
fn chunked_tail_not_multiple_matches_recurrent_from_zero_state() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let r = rows_from(&p, 11, 0xA11CE);

    let (nc, cl) = chunk_plan(r.n, 0, 4, 16);
    assert_eq!((nc, cl), (3, 4)); // [0,4) [4,8) [8,11) — 末尾 3 トークン
    assert!(nc * cl >= r.n);

    let mut st_ar = GdnState::new(&p);
    let y_ar = ar_rows(&p, &cw, &r, &mut st_ar);
    let mut st_ch = GdnState::new(&p);
    let y_ch = chunked_rows(&p, &cw, &r, &mut st_ch, nc, cl);

    assert_finite(&y_ar, "ar y");
    assert_finite(&y_ch, "chunked y");
    assert_close(&y_ch, &y_ar, 1e-5, "chunked vs ar y (tail)");
    assert_close(&st_ch.conv, &st_ar.conv, 1e-6, "chunked vs ar conv");
    assert_close(&st_ch.ssm, &st_ar.ssm, 1e-5, "chunked vs ar ssm");
}

/// 非ゼロ初期状態 + 複数の分割 (chunk_len=1 の極端分割を含む) で等価。
#[test]
fn chunked_multiple_splits_match_recurrent_from_nonzero_state() {
    let p = params_tiled();
    let w = weights(&p);
    let cw = core(&w);
    let r = rows_from(&p, 13, 0xBEEF_4239);

    let st0 = nonzero_state(&p, 0x5151);
    let mut st_ar = st0.clone();
    let y_ar = ar_rows(&p, &cw, &r, &mut st_ar);

    for (min_tokens, chunk_tokens, max_chunks) in [
        (0usize, 4usize, 16usize),
        (0, 5, 16),
        (0, 1, 16),
        (0, 13, 16),
        (0, 2, 3),
    ] {
        let (nc, cl) = chunk_plan(r.n, min_tokens, chunk_tokens, max_chunks);
        assert!(nc >= 1 && cl >= 1);
        assert!(nc * cl >= r.n, "plan does not cover n");
        let mut st_ch = st0.clone();
        let y_ch = chunked_rows(&p, &cw, &r, &mut st_ch, nc, cl);
        assert_finite(&y_ch, "chunked y");
        assert_close(
            &y_ch,
            &y_ar,
            1e-5,
            &format!("split chunk_tokens={chunk_tokens} max_chunks={max_chunks} y"),
        );
        assert_close(
            &st_ch.ssm,
            &st_ar.ssm,
            1e-5,
            &format!("split chunk_tokens={chunk_tokens} max_chunks={max_chunks} ssm"),
        );
        assert_close(&st_ch.conv, &st_ar.conv, 1e-6, "split conv");
    }
}

/// chunked を 2 区間に分けて連続実行した結果が 1 回の全長実行と一致する
/// (状態の引き継ぎ = スナップショット/復元の決定論)。
#[test]
fn chunked_state_continuity_across_segments() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let n = 10;
    let r = rows_from(&p, n, 0xC0FFEE);
    let st0 = nonzero_state(&p, 0x2222);

    // 全長 1 回
    let (nc_all, cl_all) = chunk_plan(n, 0, 4, 16);
    let mut st_full = st0.clone();
    let y_full = chunked_rows(&p, &cw, &r, &mut st_full, nc_all, cl_all);

    // 前半 6 + 後半 4 に分割
    let split = 6usize;
    let first = Rows {
        qkv: r.qkv[..split * p.qkv_dim()].to_vec(),
        z: r.z[..split * p.value_dim()].to_vec(),
        beta: r.beta[..split * p.n_v_heads].to_vec(),
        alpha: r.alpha[..split * p.n_v_heads].to_vec(),
        n: split,
    };
    let second = Rows {
        qkv: r.qkv[split * p.qkv_dim()..].to_vec(),
        z: r.z[split * p.value_dim()..].to_vec(),
        beta: r.beta[split * p.n_v_heads..].to_vec(),
        alpha: r.alpha[split * p.n_v_heads..].to_vec(),
        n: n - split,
    };

    let mut st_seg = st0.clone();
    let (nc1, cl1) = chunk_plan(first.n, 0, 3, 16);
    let y1 = chunked_rows(&p, &cw, &first, &mut st_seg, nc1, cl1);
    let snapshot = st_seg.clone();
    let (nc2, cl2) = chunk_plan(second.n, 0, 3, 16);
    let y2 = chunked_rows(&p, &cw, &second, &mut st_seg, nc2, cl2);

    let mut y_seg = y1;
    y_seg.extend_from_slice(&y2);
    assert_close(&y_seg, &y_full, 1e-5, "segmented vs full y");
    assert_close(&st_seg.ssm, &st_full.ssm, 1e-5, "segmented vs full ssm");
    assert_close(&st_seg.conv, &st_full.conv, 1e-6, "segmented vs full conv");

    // スナップショットから後半を再実行 → bit 一致 (決定論)
    let mut st_restored = snapshot;
    let y2_again = chunked_rows(&p, &cw, &second, &mut st_restored, nc2, cl2);
    assert_eq!(
        bits(&y2_again),
        bits(&y2),
        "restored replay y not bit-identical"
    );
    assert_eq!(bits(&st_restored.ssm), bits(&st_seg.ssm));
    assert_eq!(bits(&st_restored.conv), bits(&st_seg.conv));
}

// ---- 2. reset / snapshot / restore の決定論 ---------------------------------

#[test]
fn reset_clone_and_restore_are_deterministic() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let r = rows_from(&p, 7, 0x9999);

    let st0 = nonzero_state(&p, 0x4321);
    let snap0 = st0.clone();

    // スナップショットから 1 回実行
    let mut st = st0;
    let y_a = ar_rows(&p, &cw, &r, &mut st);
    assert_finite(&y_a, "first run y");
    let post = st.clone();

    // スナップショットを復元して同じ系列を再実行 → 出力・最終状態とも bit 一致
    let mut restored = snap0.clone();
    let y_b = ar_rows(&p, &cw, &r, &mut restored);
    assert_eq!(bits(&y_b), bits(&y_a), "restored run y differs");
    assert_eq!(bits(&restored.ssm), bits(&post.ssm), "restored ssm differs");
    assert_eq!(
        bits(&restored.conv),
        bits(&post.conv),
        "restored conv differs"
    );

    // reset は new と同じ値・確保領域は維持
    let mut reset_st = post;
    let cap_conv = reset_st.conv.capacity();
    let cap_ssm = reset_st.ssm.capacity();
    reset_st.reset();
    assert_eq!(bits(&reset_st.conv), bits(&GdnState::new(&p).conv));
    assert_eq!(bits(&reset_st.ssm), bits(&GdnState::new(&p).ssm));
    assert_eq!(reset_st.conv.capacity(), cap_conv, "reset reallocated conv");
    assert_eq!(reset_st.ssm.capacity(), cap_ssm, "reset reallocated ssm");

    // reset 後の実行は、零状態からの新規実行と bit 一致
    let y_reset = ar_rows(&p, &cw, &r, &mut reset_st);
    let mut fresh = GdnState::new(&p);
    let y_fresh = ar_rows(&p, &cw, &r, &mut fresh);
    assert_eq!(
        bits(&y_reset),
        bits(&y_fresh),
        "reset run differs from fresh"
    );
    assert_eq!(bits(&reset_st.ssm), bits(&fresh.ssm));
    assert_eq!(bits(&reset_st.conv), bits(&fresh.conv));
}

/// clone した状態は独立 (片方の前進が他方に漏れない)。
#[test]
fn cloned_state_is_isolated() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let r = rows_from(&p, 5, 0x1357);
    let mut a = nonzero_state(&p, 0x2468);
    let b = a.clone();
    let before_b = (bits(&b.conv), bits(&b.ssm));
    let _ = ar_rows(&p, &cw, &r, &mut a);
    assert_eq!(
        (bits(&b.conv), bits(&b.ssm)),
        before_b,
        "clone leaked state"
    );
}

// ---- 3. 極端な減衰・beta・入出力 -------------------------------------------

/// 減衰がほぼ 1 (eg → 1) とほぼ 0 (eg → 0) の両端で有限・等価。
#[test]
fn extreme_decay_bounds_are_finite_and_equivalent() {
    let p = params();
    let mut w = weights(&p);
    // head0: eg ≈ 1 (ssm_a 極小・alpha 大負 → g ≈ 0)
    // head1: eg = 0 (ssm_a 大負・alpha 正 → g ≪ 0)
    w.ssm_a = vec![-1e-6, -50.0];
    w.ssm_dt = vec![0.0, 0.0];
    w.w_alpha.fill(0.0);
    // alpha は投影値なので直接上書き (Rows 側で指定) する方が確実。
    let cw = core(&w);

    let n = 12;
    let mut r = rows_from(&p, n, 0xD00D);
    for t in 0..n {
        r.alpha[t * p.n_v_heads] = -40.0; // head0: softplus(-40) ≈ 0 → g ≈ 0
        r.alpha[t * p.n_v_heads + 1] = 10.0; // head1: g = -50*10 → eg = 0
    }

    let mut st_ar = GdnState::new(&p);
    let y_ar = ar_rows(&p, &cw, &r, &mut st_ar);
    assert_finite(&y_ar, "extreme decay ar y");
    assert_finite(&st_ar.ssm, "extreme decay ar ssm");

    let (nc, cl) = chunk_plan(n, 0, 4, 16);
    let mut st_ch = GdnState::new(&p);
    let y_ch = chunked_rows(&p, &cw, &r, &mut st_ch, nc, cl);
    assert_finite(&y_ch, "extreme decay chunked y");
    assert_close(&y_ch, &y_ar, 1e-5, "extreme decay chunked vs ar");

    // head1 (eg=0) は直前トークンの外積だけが残る。head0 (eg≈1) は蓄積する。
    let dk = p.head_k_dim;
    let dv = p.head_v_dim;
    let h1 = &st_ar.ssm[dk * dv..2 * dk * dv];
    assert_finite(h1, "eg=0 head state");
}

/// beta = 0 (sigmoid 飽和) では状態が減衰のみで更新されない。
#[test]
fn zero_beta_decays_without_update_and_stays_finite() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let n = 8;
    let mut r = rows_from(&p, n, 0xB0B0);
    for v in r.beta.iter_mut() {
        *v = -80.0; // sigmoid(-80) ≈ 0
    }
    let mut st = nonzero_state(&p, 0x7777);
    let before = norm(&st.ssm);
    let y = ar_rows(&p, &cw, &r, &mut st);
    assert_finite(&y, "zero beta y");
    assert_finite(&st.ssm, "zero beta ssm");
    // eg < 1 の減衰のみ → 状態ノルムは単調減少 (更新項ゼロ)
    let after = norm(&st.ssm);
    assert!(
        after <= before + 1e-6,
        "zero beta should not grow state: {before} -> {after}"
    );

    // chunked も同じ結果
    let (nc, cl) = chunk_plan(n, 0, 3, 16);
    let mut st_ch = nonzero_state(&p, 0x7777);
    let y_ch = chunked_rows(&p, &cw, &r, &mut st_ch, nc, cl);
    assert_finite(&y_ch, "zero beta chunked y");
    assert_close(&y_ch, &y, 1e-5, "zero beta chunked vs ar");
}

/// q/k/v が全て零なら出力も状態も零のまま (RMS 正規化の 0/0 経路を含む)。
#[test]
fn zero_qkv_yields_zero_output_and_zero_state() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let n = 6;
    let mut r = rows_from(&p, n, 0x0000);
    r.qkv.fill(0.0);
    // z は非ゼロでも o = 0 なので y = 0。
    let mut st = GdnState::new(&p);
    let y = ar_rows(&p, &cw, &r, &mut st);
    assert!(
        y.iter().all(|&x| x == 0.0),
        "zero qkv should give zero y: {y:?}"
    );
    assert!(
        st.ssm.iter().all(|&x| x == 0.0),
        "zero qkv should keep ssm zero"
    );
    assert!(
        st.conv.iter().all(|&x| x == 0.0),
        "zero qkv should keep conv zero"
    );
}

/// 巨大だが有限な入力で NaN/Inf を出さない (L2 二乗和の inf 経路を含む)。
#[test]
fn large_finite_inputs_stay_finite() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let n = 4;
    let mut r = rows_from(&p, n, 0x1E20);
    r.qkv.fill(1e20);
    r.z.fill(1e20);
    // beta/alpha は有限域に収める
    for v in r.beta.iter_mut() {
        *v = 0.5;
    }
    for v in r.alpha.iter_mut() {
        *v = 0.0;
    }

    let mut st_ar = GdnState::new(&p);
    let y_ar = ar_rows(&p, &cw, &r, &mut st_ar);
    assert_finite(&y_ar, "large input ar y");
    assert_finite(&st_ar.ssm, "large input ar ssm");
    assert_finite(&st_ar.conv, "large input ar conv");

    let (nc, cl) = chunk_plan(n, 0, 3, 16);
    let mut st_ch = GdnState::new(&p);
    let y_ch = chunked_rows(&p, &cw, &r, &mut st_ch, nc, cl);
    assert_finite(&y_ch, "large input chunked y");
    assert_finite(&st_ch.ssm, "large input chunked ssm");
    assert_close(&y_ch, &y_ar, 1e-5, "large input chunked vs ar");
}

// ---- 4. 空系列・chunk_plan 不変条件 -----------------------------------------

#[test]
fn empty_sequence_is_safe_on_all_paths() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);

    // chunk_plan(0) は空 chunk (1, 0)
    assert_eq!(chunk_plan(0, 0, 4, 16), (1, 0));
    assert_eq!(chunk_plan(0, 2048, 1024, 16), (1, 0));

    // scan_chunked_core は空入力を零長で返し、状態を触らない
    let mut st = nonzero_state(&p, 0xABCD);
    let before = (bits(&st.conv), bits(&st.ssm));
    let y = scan_chunked_core(&p, &cw, &[], &[], &[], &[], &mut st, 1, 1);
    assert!(y.is_empty());
    assert_eq!(
        (bits(&st.conv), bits(&st.ssm)),
        before,
        "empty scan mutated state"
    );

    // p.forward の空系列も空
    let mut st2 = GdnState::new(&p);
    let out = p.forward(&w, &[], &mut st2);
    assert!(out.is_empty());
}

/// chunk_plan は n > 0 で必ず非空 chunk・被覆 nc*cl >= n を満たす。
#[test]
fn chunk_plan_never_produces_empty_or_uncovered_chunks() {
    for n in 1..=64usize {
        for chunk_tokens in [1usize, 2, 3, 4, 7, 16] {
            for max_chunks in [1usize, 2, 3, 8, 16] {
                let (nc, cl) = chunk_plan(n, 0, chunk_tokens, max_chunks);
                assert!(
                    nc >= 1 && cl >= 1,
                    "n={n} ct={chunk_tokens} mc={max_chunks}"
                );
                assert!(
                    nc * cl >= n,
                    "uncovered: n={n} nc={nc} cl={cl} ct={chunk_tokens} mc={max_chunks}"
                );
                // 各 chunk は 1 トークン以上 (最終 chunk の端数含む)
                assert!(nc <= n, "too many chunks for n: n={n} nc={nc} cl={cl}");
            }
        }
    }
}

/// GateKind 両方で極端入力が有限 (sigmoid 出力ゲート経路の NaN 防止)。
#[test]
fn both_gate_kinds_stay_finite_on_extremes() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let n = 5;
    let mut r = rows_from(&p, n, 0x6A7E);
    for v in r.beta.iter_mut() {
        *v = 1e4;
    }
    for v in r.alpha.iter_mut() {
        *v = -1e4;
    }
    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        let mut st = GdnState::new(&p);
        let cd = p.qkv_dim();
        let vd = p.value_dim();
        let nv = p.n_v_heads;
        for t in 0..n {
            let y = forward_token_core_gate(
                &p,
                &cw,
                &r.qkv[t * cd..(t + 1) * cd],
                &r.z[t * vd..(t + 1) * vd],
                &r.beta[t * nv..(t + 1) * nv],
                &r.alpha[t * nv..(t + 1) * nv],
                &mut st,
                gate,
            );
            assert_finite(&y, "extreme gate y");
        }
        assert_finite(&st.ssm, "extreme gate ssm");
        assert_finite(&st.conv, "extreme gate conv");
    }
}

/// d_conv = 1 (履歴なし) でも chunked が逐次 AR と一致する。
#[test]
fn chunked_matches_recurrent_without_conv_history() {
    let p = GdnParams {
        n_embd: 4,
        n_k_heads: 1,
        n_v_heads: 2,
        head_k_dim: 3,
        head_v_dim: 2,
        d_conv: 1,
        eps: 1e-6,
    };
    assert_eq!(p.conv_state_len(), 0);
    let w = weights(&p);
    let cw = core(&w);
    let r = rows_from(&p, 9, 0x0C01);

    let mut st_ar = GdnState::new(&p);
    let y_ar = ar_rows(&p, &cw, &r, &mut st_ar);
    let (nc, cl) = chunk_plan(r.n, 0, 4, 16);
    let mut st_ch = GdnState::new(&p);
    let y_ch = chunked_rows(&p, &cw, &r, &mut st_ch, nc, cl);
    assert_finite(&y_ch, "d_conv=1 chunked y");
    assert_close(&y_ch, &y_ar, 1e-5, "d_conv=1 chunked vs ar");
    assert_close(&st_ch.ssm, &st_ar.ssm, 1e-5, "d_conv=1 ssm");
}

/// 被覆より後ろに空 chunk がある過大な n_chunks でも安全に無視される。
#[test]
fn oversized_chunk_count_ignores_empty_trailing_chunks() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let n = 7;
    let r = rows_from(&p, n, 0x07E0);
    let st0 = nonzero_state(&p, 0x0E0E);

    // 通常の分割 (n_chunks=2, chunk_len=4 → 被覆 8 >= 7)
    let (nc, cl) = chunk_plan(n, 0, 4, 16);
    let mut st_ref = st0.clone();
    let y_ref = chunked_rows(&p, &cw, &r, &mut st_ref, nc, cl);

    // 末尾に空 chunk を 3 つ足した過大分割 (chunk_len は同じ)
    let mut st_big = st0.clone();
    let y_big = chunked_rows(&p, &cw, &r, &mut st_big, nc + 3, cl);
    assert_finite(&y_big, "oversized chunk y");
    assert_eq!(
        bits(&y_big),
        bits(&y_ref),
        "empty trailing chunks changed y"
    );
    assert_eq!(bits(&st_big.ssm), bits(&st_ref.ssm));
    assert_eq!(bits(&st_big.conv), bits(&st_ref.conv));
}
