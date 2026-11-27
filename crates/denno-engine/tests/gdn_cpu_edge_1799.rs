//! P1799: `denno_engine::gdn` の状態初期化・リセット・再帰等価性・数値安定性の
//! エッジテスト (CPU のみ・合成小次元・外部ファイルなし)。
//!
//! 対象は公開 API (`GdnParams` / `GdnWeights` / `GdnState` / `GdnCore` /
//! `forward_token_core*` / `forward_batch_core_gate` / `chunk_plan` /
//! `scan_chunked_core` / `wy::wy_head_scan`) だけで、`src/` は変更しない。
//!
//! 固定する既存セマンティクス:
//! - `GdnState::new` は全零、`reset` は確保済み領域を保ったまま `new` と同じ値へ戻す
//! - clone した状態は独立 (片方の前進が他方に漏れない)
//! - 零入力は零出力・状態も零のまま (conv/L2 が 0 を通す)
//! - 既存状態への零入力は decay (`eg < 1`) で単調に減衰する
//! - prefill のバッチ版はトークン逐次版と f32 ビット一致
//! - chunked スキャンは丸め順のみ異なり、逐次と許容差内で一致
//! - 極端なゲート値 (softplus の分岐・sigmoid の飽和) でも NaN/Inf を出さない
//! - 同一入力・同一初期状態で繰り返すとビット一致 (決定論)

use denno_engine::gdn::wy::{wy_head_scan, WY_CHUNK};
use denno_engine::gdn::{
    chunk_plan, forward_batch_core_gate, forward_token_core, forward_token_core_gate,
    forward_token_core_gate_par, forward_token_core_gate_ref, scan_chunked_core, GateKind, GdnCore,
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

/// 小型パラメータ: hidden 4 / K2 V2 / dk 3 / dv 2 / conv 3
fn params() -> GdnParams {
    GdnParams {
        n_embd: 4,
        n_k_heads: 2,
        n_v_heads: 2,
        head_k_dim: 3,
        head_v_dim: 2,
        d_conv: 3,
        eps: 1e-6,
    }
}

/// k/v ヘッド数が異なる (タイル repeat 規約) 小型パラメータ。
fn params_tiled() -> GdnParams {
    GdnParams {
        n_embd: 3,
        n_k_heads: 1,
        n_v_heads: 3,
        head_k_dim: 2,
        head_v_dim: 2,
        d_conv: 2,
        eps: 1e-6,
    }
}

/// d_conv = 1 (履歴無し) の小型パラメータ。
fn params_conv1() -> GdnParams {
    GdnParams {
        n_embd: 2,
        n_k_heads: 1,
        n_v_heads: 1,
        head_k_dim: 2,
        head_v_dim: 2,
        d_conv: 1,
        eps: 1e-6,
    }
}

fn weights(p: &GdnParams) -> GdnWeights {
    let mut s = 12345u32;
    GdnWeights {
        w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
        w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
        w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        ssm_a: (0..p.n_v_heads).map(|h| -0.8 - 0.1 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.1 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 1.0 + 0.1 * i as f32).collect(),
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

fn batch(p: &GdnParams, nt: usize, seed: u32) -> Batch {
    let mut s = seed;
    Batch {
        qkv: vec_lcg(nt * p.conv_dim(), &mut s),
        z: vec_lcg(nt * p.value_dim(), &mut s),
        beta_raw: vec_lcg(nt * p.n_v_heads, &mut s),
        alpha: vec_lcg(nt * p.n_v_heads, &mut s),
        nt,
    }
}

// ---- 検証ヘルパ --------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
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
    for (i, x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] is not finite: {x}");
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// トークン逐次 (decode 相当)。戻り値は [nt × value_dim] を連結したもの。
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

// ---- 1. 状態の初期化・リセット・clone 独立性 --------------------------------

#[test]
fn state_init_reset_and_clone_isolation() {
    for p in [params(), params_tiled()] {
        let w = weights(&p);
        let cw = core(&w);

        let fresh = GdnState::new(&p);
        assert_eq!(fresh.conv.len(), p.conv_state_len());
        assert_eq!(fresh.ssm.len(), p.ssm_state_len());
        assert!(fresh.conv.iter().all(|&x| x == 0.0));
        assert!(fresh.ssm.iter().all(|&x| x == 0.0));

        // 前進させると状態は非零になる
        let b = batch(&p, 5, 7);
        let mut st = GdnState::new(&p);
        let y = run_seq(&p, &cw, &b, &mut st);
        assert_finite(&y, "seq output");
        assert!(st.ssm.iter().any(|&x| x != 0.0));
        assert!(st.conv.iter().any(|&x| x != 0.0));

        // clone は独立: 元を進めても clone は不変
        let mut a = GdnState::new(&p);
        let mut bclone = a.clone();
        let before = bits(&bclone.ssm);
        let _ = run_seq(&p, &cw, &b, &mut a);
        assert_eq!(
            bits(&bclone.ssm),
            before,
            "clone leaked state from original"
        );
        assert_eq!(bits(&bclone.conv), bits(&GdnState::new(&p).conv));

        // clone 同士を同じ入力で進めるとビット一致 (決定論 + 独立性)
        let y_clone = run_seq(&p, &cw, &b, &mut bclone);
        let mut a2 = GdnState::new(&p);
        let y_a2 = run_seq(&p, &cw, &b, &mut a2);
        assert_eq!(bits(&y_clone), bits(&y_a2));
        assert_eq!(bits(&bclone.ssm), bits(&a2.ssm));
        assert_eq!(bits(&bclone.conv), bits(&a2.conv));

        // reset は new と同じ値へ戻し、確保済み容量は保つ
        let cap_conv = st.conv.capacity();
        let cap_ssm = st.ssm.capacity();
        st.reset();
        assert_eq!(bits(&st.conv), bits(&fresh.conv));
        assert_eq!(bits(&st.ssm), bits(&fresh.ssm));
        assert_eq!(st.conv.capacity(), cap_conv, "reset reallocated conv");
        assert_eq!(st.ssm.capacity(), cap_ssm, "reset reallocated ssm");

        // reset 後は new と同じ出力になる
        let mut st_new = GdnState::new(&p);
        let mut st_reset = GdnState::new(&p);
        let y_new = run_seq(&p, &cw, &b, &mut st_new);
        st_reset.reset();
        let y_reset = run_seq(&p, &cw, &b, &mut st_reset);
        assert_eq!(bits(&y_new), bits(&y_reset));
    }
}

// ---- 2. 零入力 ---------------------------------------------------------------

#[test]
fn zero_input_stays_zero() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);

    // 全零入力 (qkv/z/beta/alpha とも 0) → 出力も状態も厳密に 0
    let nt = 4;
    let b = Batch {
        qkv: vec![0.0; nt * p.conv_dim()],
        z: vec![0.0; nt * p.value_dim()],
        beta_raw: vec![0.0; nt * p.n_v_heads],
        alpha: vec![0.0; nt * p.n_v_heads],
        nt,
    };
    let mut st = GdnState::new(&p);
    let y = run_seq(&p, &cw, &b, &mut st);
    assert_eq!(y.len(), nt * p.value_dim());
    assert!(
        y.iter().all(|&x| x == 0.0),
        "zero input produced non-zero output"
    );
    assert!(st.ssm.iter().all(|&x| x == 0.0));
    assert!(st.conv.iter().all(|&x| x == 0.0));

    // 重み込みの forward でも同じ (投影が 0 になる)
    let x = vec![vec![0.0f32; p.n_embd]; nt];
    let mut st2 = GdnState::new(&p);
    let out = p.forward(&w, &x, &mut st2);
    assert!(out.iter().flatten().all(|&v| v == 0.0));

    // 空系列は状態を触らず空を返す
    let mut st3 = GdnState::new(&p);
    let y_empty = run_seq(&p, &cw, &Batch { nt: 0, ..b }, &mut st3);
    assert!(y_empty.is_empty());
    assert_eq!(bits(&st3.ssm), bits(&GdnState::new(&p).ssm));
    let batch_empty =
        forward_batch_core_gate(&p, &cw, &[], &[], &[], &[], &mut st3, GateKind::Silu);
    assert!(batch_empty.is_empty());
    let chunk_empty = scan_chunked_core(&p, &cw, &[], &[], &[], &[], &mut st3, 1, 1);
    assert!(chunk_empty.is_empty());
}

#[test]
fn zero_input_decays_existing_state() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);

    // 非零入力で状態を作る
    let b = batch(&p, 3, 11);
    let mut st = GdnState::new(&p);
    let _ = run_seq(&p, &cw, &b, &mut st);
    assert!(norm(&st.ssm) > 0.0);

    // 以後は零入力。conv 履歴 (cs 本) が残っている間は q/k/v が非零なので
    // 状態はまだ動く。cs 步だけ流して conv を空にしてから減衰を見る。
    let zero = Batch {
        qkv: vec![0.0; p.conv_dim()],
        z: vec![0.0; p.value_dim()],
        beta_raw: vec![0.0; p.n_v_heads],
        alpha: vec![0.0; p.n_v_heads],
        nt: 1,
    };
    let cs = p.d_conv - 1;
    for _ in 0..cs {
        let y = run_seq(&p, &cw, &zero, &mut st);
        assert_finite(&y, "conv flush output");
    }
    assert!(
        st.conv.iter().all(|&x| x == 0.0),
        "conv state did not flush"
    );
    // ここからは conv 出力も零 → S は eg 倍だけで単調減衰する。
    let mut prev = norm(&st.ssm);
    assert!(prev > 0.0);
    for _ in 0..8 {
        let y = run_seq(&p, &cw, &zero, &mut st);
        assert_finite(&y, "decay output");
        let cur = norm(&st.ssm);
        assert!(cur < prev, "ssm norm did not decay: {prev} -> {cur}");
        prev = cur;
    }
    assert!(prev < 1e-3, "ssm did not decay enough: {prev}");
}

// ---- 3. 逐次 vs prefill (バッチ) --------------------------------------------

#[test]
fn batch_prefill_equals_sequential_bitwise() {
    for p in [params(), params_tiled(), params_conv1()] {
        let w = weights(&p);
        let cw = core(&w);
        for nt in [1usize, 2, 7, 33] {
            let b = batch(&p, nt, 0x1799 + nt as u32);

            let mut st_seq = GdnState::new(&p);
            let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

            let mut st_batch = GdnState::new(&p);
            let y_batch = forward_batch_core_gate(
                &p,
                &cw,
                &b.qkv,
                &b.z,
                &b.beta_raw,
                &b.alpha,
                &mut st_batch,
                GateKind::Silu,
            );
            assert_eq!(y_seq.len(), y_batch.len());
            assert_eq!(
                bits(&y_seq),
                bits(&y_batch),
                "batch != sequential (nt={nt})"
            );
            assert_eq!(bits(&st_seq.ssm), bits(&st_batch.ssm));
            assert_eq!(bits(&st_seq.conv), bits(&st_batch.conv));

            // 重み込みの forward (Vec<Vec<f32>>) も逐次 forward_token と一致
            let x: Vec<Vec<f32>> = (0..nt)
                .map(|t| b.qkv[t * p.n_embd..(t + 1) * p.n_embd].to_vec())
                .collect();
            let mut st_fwd = GdnState::new(&p);
            let y_fwd = p.forward(&w, &x, &mut st_fwd);
            let mut st_tok = GdnState::new(&p);
            let mut y_tok = Vec::with_capacity(nt * p.n_embd);
            for xt in &x {
                y_tok.extend_from_slice(&p.forward_token(&w, xt, &mut st_tok));
            }
            assert_eq!(bits(&y_fwd.concat()), bits(&y_tok));
            assert_eq!(bits(&st_fwd.ssm), bits(&st_tok.ssm));
            assert_eq!(bits(&st_fwd.conv), bits(&st_tok.conv));
        }
    }
}

// ---- 4. chunked prefill スキャン --------------------------------------------

#[test]
fn chunked_scan_matches_sequential() {
    for p in [params(), params_tiled(), params_conv1()] {
        let w = weights(&p);
        let cw = core(&w);
        let nt = 19;
        let b = batch(&p, nt, 0x5150);

        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

        // 1 chunk / 2 chunk / 上限 4 chunk の 3 通り
        for (min_tokens, chunk_tokens, max_chunks) in [(1024, 64, 8), (1, 5, 8), (1, 4, 4)] {
            let (nc, cl) = chunk_plan(nt, min_tokens, chunk_tokens, max_chunks);
            assert!(nc >= 1 && cl >= 1);
            assert!(nc * cl >= nt);

            let mut st_ch = GdnState::new(&p);
            let y_ch = scan_chunked_core(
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
            assert_eq!(y_ch.len(), nt * p.value_dim());
            assert_finite(&y_ch, "chunked output");
            assert_close(&y_ch, &y_seq, 1e-5, "chunked vs sequential y");
            // conv 状態は入力だけの関数なのでビット一致する
            assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv));
            assert_close(&st_ch.ssm, &st_seq.ssm, 1e-5, "chunked vs sequential ssm");
        }
    }
}

/// 丸め上げで末尾 chunk が空になり得た分割でも `scan_chunked_core` が
/// 入力範囲外を読まずに逐次と一致すること (n=100 → 15 chunk × 7)。
#[test]
fn chunked_scan_handles_rounding_tail() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);
    let nt = 100;
    let b = batch(&p, nt, 0x7A11);
    let (nc, cl) = chunk_plan(nt, 4, 3, 16);
    assert_eq!((nc, cl), (15, 7));

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
    let mut st_ch = GdnState::new(&p);
    let y_ch = scan_chunked_core(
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
    assert_finite(&y_ch, "rounding tail output");
    assert_close(&y_ch, &y_seq, 1e-5, "rounding tail y");
    assert_close(&st_ch.ssm, &st_seq.ssm, 1e-5, "rounding tail ssm");
}

#[test]
fn chunk_plan_edges() {
    // n = 0 は空チャンク 1 個
    assert_eq!(chunk_plan(0, 8, 4, 2), (1, 0));
    // min_tokens 以下は 1 chunk
    assert_eq!(chunk_plan(5, 8, 4, 2), (1, 5));
    assert_eq!(chunk_plan(8, 8, 4, 2), (1, 8));
    // 端数は最終 chunk に寄せる
    assert_eq!(chunk_plan(10, 1, 4, 8), (3, 4));
    assert_eq!(chunk_plan(9, 1, 4, 2), (2, 5));
    assert_eq!(chunk_plan(100, 1, 10, 3), (3, 34));
    // 丸め上げで末尾が空になるケース: ceil(100/16)=7 → 16*7=112 の最後が空。
    // n_chunks を ceil(n / chunk_len) に詰めて 15 chunk にする。
    assert_eq!(chunk_plan(100, 4, 3, 16), (15, 7));

    for n in [1usize, 2, 3, 7, 16, 31, 64, 100, 999] {
        for &(min_tokens, chunk_tokens, max_chunks) in &[
            (1, 1, 1),
            (1, 4, 4),
            (1, 7, 2),
            (4, 3, 16),
            (0, 5, 3),
            (0, 1, 16),
            (2048, 1024, 16),
        ] {
            let (nc, cl) = chunk_plan(n, min_tokens, chunk_tokens, max_chunks);
            assert!(nc >= 1 && cl >= 1, "n={n}");
            assert!(nc * cl >= n, "plan does not cover n: n={n} nc={nc} cl={cl}");
            assert!(
                (nc - 1) * cl < n,
                "plan has an empty trailing chunk: n={n} nc={nc} cl={cl}"
            );
        }
    }
}

// ---- 5. WY (UT) チャンク版のヘッドスキャン ----------------------------------

#[test]
fn wy_chunked_head_scan_matches_sequential() {
    let (dk, dv) = (3usize, 2usize);
    let n = 7usize;
    let mut s = 4242u32;
    // k/q は L2 正規化済み前提、eg ∈ (0,1]、b ∈ (0,1)
    let mut k = vec_lcg(n * dk, &mut s);
    let mut q = vec_lcg(n * dk, &mut s);
    for t in 0..n {
        let kn: f32 = k[t * dk..(t + 1) * dk].iter().map(|x| x * x).sum();
        let qn: f32 = q[t * dk..(t + 1) * dk].iter().map(|x| x * x).sum();
        let ki = 1.0 / (kn + 1e-6).sqrt();
        let qi = 1.0 / (qn + 1e-6).sqrt();
        for r in 0..dk {
            k[t * dk + r] *= ki;
            q[t * dk + r] *= qi;
        }
    }
    let v = vec_lcg(n * dv, &mut s);
    let eg: Vec<f32> = (0..n).map(|t| 0.5 + 0.05 * t as f32).collect();
    let bb: Vec<f32> = (0..n).map(|t| 0.2 + 0.05 * t as f32).collect();

    let mut o_ref = vec![0.0f32; n * dv];
    let mut s_ref = vec![0.0f32; dk * dv];
    wy_head_scan(dk, dv, 1, &k, &q, &v, &eg, &bb, &mut s_ref, &mut o_ref);
    assert_finite(&o_ref, "wy c=1 output");

    for c in [2usize, 3, n, WY_CHUNK] {
        let mut o = vec![0.0f32; n * dv];
        let mut st = vec![0.0f32; dk * dv];
        wy_head_scan(dk, dv, c, &k, &q, &v, &eg, &bb, &mut st, &mut o);
        assert_finite(&o, "wy chunked output");
        assert_close(&o, &o_ref, 1e-5, "wy output c vs c=1");
        assert_close(&st, &s_ref, 1e-5, "wy state c vs c=1");
    }

    // 状態を持ち越して 2 回に分けても 1 回と一致 (チャンク境界の継続性)
    let half = n / 2;
    let mut o_split = vec![0.0f32; n * dv];
    let mut st_split = vec![0.0f32; dk * dv];
    wy_head_scan(
        dk,
        dv,
        half,
        &k[..half * dk],
        &q[..half * dk],
        &v[..half * dv],
        &eg[..half],
        &bb[..half],
        &mut st_split,
        &mut o_split[..half * dv],
    );
    let rest = n - half;
    wy_head_scan(
        dk,
        dv,
        rest,
        &k[half * dk..],
        &q[half * dk..],
        &v[half * dv..],
        &eg[half..],
        &bb[half..],
        &mut st_split,
        &mut o_split[half * dv..],
    );
    assert_close(&o_split, &o_ref, 1e-5, "wy split output");
    assert_close(&st_split, &s_ref, 1e-5, "wy split state");
}

// ---- 6. 極端なゲート・入力 --------------------------------------------------

#[test]
fn extreme_gate_values_are_finite_and_saturate() {
    let p = params();
    let mut w = weights(&p);
    // head0: alpha = +1e4 → softplus 分岐 (x>20) → g = -1e4 → eg = 0
    // head1: alpha = -1e4 → softplus ≈ 0 → g ≈ 0 → eg = 1
    for j in 0..p.n_embd {
        w.w_alpha[j] = 1e4;
        w.w_alpha[p.n_embd + j] = -1e4;
        // beta も飽和させる (sigmoid(±4e4) = 1 / 0)
        w.w_beta[j] = 1e4;
        w.w_beta[p.n_embd + j] = -1e4;
    }
    w.ssm_a = vec![-1.0; p.n_v_heads];
    w.ssm_dt = vec![0.0; p.n_v_heads];
    let cw = core(&w);

    let mut s = 99u32;
    let qkv = vec_lcg(p.conv_dim(), &mut s);
    let z = vec_lcg(p.value_dim(), &mut s);

    // head ごとの beta / alpha (per-token の投影値)。head0 = 飽和正 / head1 = 飽和負。
    let beta_raw = vec![1e4f32, -1e4];
    let alpha = vec![1e4f32, -1e4];

    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        let mut st = GdnState::new(&p);
        let y = forward_token_core_gate(&p, &cw, &qkv, &z, &beta_raw, &alpha, &mut st, gate);
        assert_finite(&y, "extreme gate output");
        assert_finite(&st.ssm, "extreme gate ssm");

        let dk = p.head_k_dim;
        let dv = p.head_v_dim;
        // head1 は eg=1・b=0 なので状態は零のまま (S ← S + k*0)
        let h1 = &st.ssm[dk * dv..2 * dk * dv];
        assert!(
            h1.iter().all(|&x| x == 0.0),
            "b=0 head should not accumulate state"
        );
        // head0 は eg=0・b=1 なので状態は今トークンの外積だけになる
        let h0 = &st.ssm[..dk * dv];
        assert!(norm(h0) > 0.0, "b=1 head should accumulate state");
        assert_finite(h0, "head0 state");
    }

    // 同じ極端設定で系列を通しても有限のまま
    let nt = 32;
    let b = batch(&p, nt, 0xE6E6);
    let mut st = GdnState::new(&p);
    let y = run_seq(&p, &cw, &b, &mut st);
    assert_finite(&y, "extreme series output");
    assert_finite(&st.ssm, "extreme series ssm");
    assert_finite(&st.conv, "extreme series conv");
}

#[test]
fn extreme_input_magnitude_and_zero_qk_are_finite() {
    let p = params();
    let w = weights(&p);
    let cw = core(&w);

    // 巨大入力: L2 の二乗和が inf に落ちても NaN を出さない (q/k → 0)
    let nt = 3;
    let b = Batch {
        qkv: vec![1e20; nt * p.conv_dim()],
        z: vec![-1e20; nt * p.value_dim()],
        beta_raw: vec![1e20; nt * p.n_v_heads],
        alpha: vec![-1e20; nt * p.n_v_heads],
        nt,
    };
    let mut st = GdnState::new(&p);
    let y = run_seq(&p, &cw, &b, &mut st);
    assert_finite(&y, "huge input output");
    assert_finite(&st.ssm, "huge input ssm");
    assert_finite(&st.conv, "huge input conv");

    // q/k が零ベクトル (qkv の q/k チャネルだけ 0) でも NaN を出さない
    let kd = p.key_dim();
    let mut qkv = vec_lcg(p.conv_dim(), &mut 7u32);
    for c in 0..2 * kd {
        qkv[c] = 0.0;
    }
    let mut st2 = GdnState::new(&p);
    let y2 = forward_token_core(
        &p,
        &cw,
        &qkv,
        &vec_lcg(p.value_dim(), &mut 8u32),
        &vec_lcg(p.n_v_heads, &mut 9u32),
        &vec_lcg(p.n_v_heads, &mut 10u32),
        &mut st2,
    );
    assert_finite(&y2, "zero q/k output");
    assert_finite(&st2.ssm, "zero q/k ssm");

    // 出力ゲートは Silu と Sigmoid で異なる (両方有限)
    let mut sa = GdnState::new(&p);
    let mut sb = GdnState::new(&p);
    let qkv = vec_lcg(p.conv_dim(), &mut 21u32);
    let z = vec_lcg(p.value_dim(), &mut 22u32);
    let beta = vec_lcg(p.n_v_heads, &mut 23u32);
    let alpha = vec_lcg(p.n_v_heads, &mut 24u32);
    let ya = forward_token_core_gate(&p, &cw, &qkv, &z, &beta, &alpha, &mut sa, GateKind::Silu);
    let yb = forward_token_core_gate(&p, &cw, &qkv, &z, &beta, &alpha, &mut sb, GateKind::Sigmoid);
    assert_finite(&ya, "silu output");
    assert_finite(&yb, "sigmoid output");
    assert_ne!(bits(&ya), bits(&yb), "gate kinds should differ");
    assert_eq!(bits(&sa.ssm), bits(&sb.ssm), "gate must not affect state");
}

// ---- 7. 決定論 (ref / par / 反復) -------------------------------------------

#[test]
fn determinism_across_repeated_runs_and_impls() {
    for p in [params(), params_tiled()] {
        let w = weights(&p);
        let cw = core(&w);
        let nt = 11;
        let b = batch(&p, nt, 0xDE7);

        let mut st_a = GdnState::new(&p);
        let mut st_b = GdnState::new(&p);
        let ya = run_seq(&p, &cw, &b, &mut st_a);
        let yb = run_seq(&p, &cw, &b, &mut st_b);
        assert_eq!(bits(&ya), bits(&yb), "repeated run differs");
        assert_eq!(bits(&st_a.ssm), bits(&st_b.ssm));
        assert_eq!(bits(&st_a.conv), bits(&st_b.conv));

        // 参照実装 (トークン逐次) と並列実装はビット一致
        let cd = p.conv_dim();
        let vd = p.value_dim();
        let nv = p.n_v_heads;
        let mut st_ref = GdnState::new(&p);
        let mut st_par = GdnState::new(&p);
        let mut y_ref = Vec::new();
        let mut y_par = Vec::new();
        for t in 0..nt {
            let (qkv, z) = (&b.qkv[t * cd..(t + 1) * cd], &b.z[t * vd..(t + 1) * vd]);
            let (beta, alpha) = (
                &b.beta_raw[t * nv..(t + 1) * nv],
                &b.alpha[t * nv..(t + 1) * nv],
            );
            y_ref.extend_from_slice(&forward_token_core_gate_ref(
                &p,
                &cw,
                qkv,
                z,
                beta,
                alpha,
                &mut st_ref,
                GateKind::Silu,
            ));
            y_par.extend_from_slice(&forward_token_core_gate_par(
                &p,
                &cw,
                qkv,
                z,
                beta,
                alpha,
                &mut st_par,
                GateKind::Silu,
            ));
        }
        assert_eq!(bits(&y_ref), bits(&y_par), "ref vs par output differs");
        assert_eq!(bits(&st_ref.ssm), bits(&st_par.ssm));
        assert_eq!(bits(&st_ref.conv), bits(&st_par.conv));

        // 既定の forward_token_core は Silu 版と一致
        let mut st_def = GdnState::new(&p);
        let y_def = run_seq(&p, &cw, &b, &mut st_def);
        assert_eq!(bits(&y_def), bits(&ya));
    }
}
