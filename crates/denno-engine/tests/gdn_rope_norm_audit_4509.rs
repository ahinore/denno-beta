//! task 4509 (dev5): CPU 監査 — GDN chunked prefill と逐次 recurrent decode の
//! 数学的等価性、RoPE の境界不変量、RMSNorm / SwiGLU の数値安定性。
//!
//! すべて CPU のみ・決定論的。GPU 経路 (`*.cu` / `*.ptx` / `*.cl`) には触れない。
//! 参照式は本ファイル内に f64 で独立実装し、f32 の本番経路と突き合わせる。

use denno_engine::gdn::{
    forward_token_core, scan_chunked_core, GdnCore, GdnParams, GdnState, GdnWeights,
};
use denno_engine::model::expert_batch::silu_mul;
use denno_engine::model::qwen4exp_attn::rope_neox_partial;
use denno_engine::tensor::{rmsnorm, rope_row, silu_inplace};

// ---------------------------------------------------------------------------
// 決定論的ヘルパ
// ---------------------------------------------------------------------------

/// LCG 疑似乱数 (cuda 側テストと同じ定数)。[-0.5, 0.5)。
fn lcg_rng(seed: u64) -> impl FnMut() -> f32 {
    let mut rng = seed;
    move || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 33) as f32) / (u32::MAX as f32) - 0.5
    }
}

/// 小形状 GDN (K2 V2 / dk4 dv4 / conv4)。129 トークンでも高速。
fn rand_params(
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    n_embd: usize,
) -> (GdnParams, GdnWeights) {
    let mut rnd = lcg_rng(0x4509_0bad_c0de_1234);
    let p = GdnParams {
        n_embd,
        n_k_heads: nk,
        n_v_heads: nv,
        head_k_dim: dk,
        head_v_dim: dv,
        d_conv: 4,
        eps: 1e-6,
    };
    let w = GdnWeights {
        w_qkv: (0..p.qkv_dim() * n_embd).map(|_| rnd()).collect(),
        w_gate: (0..p.value_dim() * n_embd).map(|_| rnd()).collect(),
        w_beta: (0..nv * n_embd).map(|_| rnd()).collect(),
        w_alpha: (0..nv * n_embd).map(|_| rnd()).collect(),
        conv1d: (0..p.conv_dim() * p.d_conv).map(|_| rnd()).collect(),
        // 減衰契約: ssm_a < 0
        ssm_a: (0..nv).map(|_| -1.0 - rnd().abs()).collect(),
        ssm_dt: (0..nv).map(|_| rnd()).collect(),
        ssm_norm: (0..dv).map(|_| 0.5 + rnd().abs()).collect(),
        w_out: (0..n_embd * p.value_dim()).map(|_| rnd()).collect(),
    };
    (p, w)
}

/// 非ゼロ初期状態 (直前ターンの conv/SSM 状態を模す)。
fn init_state(p: &GdnParams, seed: u64) -> GdnState {
    let mut rnd = lcg_rng(seed);
    GdnState {
        conv: (0..p.conv_state_len()).map(|_| rnd() * 0.5).collect(),
        ssm: (0..p.ssm_state_len()).map(|_| rnd() * 0.5).collect(),
    }
}

fn core<'a>(w: &'a GdnWeights) -> GdnCore<'a> {
    GdnCore {
        conv1d: &w.conv1d,
        ssm_a: &w.ssm_a,
        ssm_dt: &w.ssm_dt,
        ssm_norm: &w.ssm_norm,
    }
}

fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for i in 0..out_dim {
        let row = &w[i * in_dim..(i + 1) * in_dim];
        let mut acc = 0.0f32;
        for (a, b) in row.iter().zip(x.iter()) {
            acc += a * b;
        }
        out[i] = acc;
    }
    out
}

/// 投影済みの行入力 (qkv / z / beta / alpha) を [T, dim] フラットで作る。
fn project(
    p: &GdnParams,
    w: &GdnWeights,
    xs: &[Vec<f32>],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut qkv = Vec::with_capacity(xs.len() * cd);
    let mut z = Vec::with_capacity(xs.len() * vd);
    let mut beta = Vec::with_capacity(xs.len() * nv);
    let mut alpha = Vec::with_capacity(xs.len() * nv);
    for x in xs {
        qkv.extend(matvec(&w.w_qkv, x, cd, p.n_embd));
        z.extend(matvec(&w.w_gate, x, vd, p.n_embd));
        beta.extend(matvec(&w.w_beta, x, nv, p.n_embd));
        alpha.extend(matvec(&w.w_alpha, x, nv, p.n_embd));
    }
    (qkv, z, beta, alpha)
}

fn input_rows(n: usize, n_embd: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|i| {
            (0..n_embd)
                .map(|j| (((i * 7 + j * 13) % 17) as f32) / 8.0 - 1.0)
                .collect()
        })
        .collect()
}

/// 逐次 AR (本番 `forward_token_core` を 1 トークンずつ)。
fn ar_rows(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    qkv: &[f32],
    z: &[f32],
    beta: &[f32],
    alpha: &[f32],
    st: &mut GdnState,
) -> Vec<f32> {
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let n = z.len() / vd;
    let mut y = vec![0.0f32; n * vd];
    for t in 0..n {
        let yt = forward_token_core(
            p,
            cw,
            &qkv[t * cd..(t + 1) * cd],
            &z[t * vd..(t + 1) * vd],
            &beta[t * nv..(t + 1) * nv],
            &alpha[t * nv..(t + 1) * nv],
            st,
        );
        y[t * vd..(t + 1) * vd].copy_from_slice(&yt);
    }
    y
}

fn maxabs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| *x as f64 * *y as f64)
        .sum();
    let na: f64 = a
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = b
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na * nb)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// 独立参照式 (f64)。本番コードを呼ばず、数式を直接書き下す。
// ---------------------------------------------------------------------------

fn ref_silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

fn ref_softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// GDN 1 層の全トークン逐次参照 (f64)。戻り値: y [T][vd] と最終 SSM 状態。
fn ref_forward(p: &GdnParams, w: &GdnWeights, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<f64>) {
    let dk = p.head_k_dim;
    let dv = p.head_v_dim;
    let nk = p.n_k_heads;
    let nv = p.n_v_heads;
    let cd = p.qkv_dim();
    let wf = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    let w_qkv = wf(&w.w_qkv);
    let w_gate = wf(&w.w_gate);
    let w_beta = wf(&w.w_beta);
    let w_alpha = wf(&w.w_alpha);
    let conv1d = wf(&w.conv1d);
    let ssm_a = wf(&w.ssm_a);
    let ssm_dt = wf(&w.ssm_dt);
    let ssm_norm = wf(&w.ssm_norm);

    // 状態
    let mut conv_hist: Vec<Vec<f64>> = vec![Vec::new(); cd];
    let mut s = vec![0.0f64; nv * dk * dv];
    let mut ys: Vec<Vec<f32>> = Vec::with_capacity(xs.len());

    for x in xs {
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        // 投影
        let mut qkv = vec![0.0f64; cd];
        for i in 0..cd {
            qkv[i] = (0..p.n_embd).map(|j| w_qkv[i * p.n_embd + j] * xf[j]).sum();
        }
        let z: Vec<f64> = (0..p.value_dim())
            .map(|i| {
                (0..p.n_embd)
                    .map(|j| w_gate[i * p.n_embd + j] * xf[j])
                    .sum()
            })
            .collect();
        let beta_raw: Vec<f64> = (0..nv)
            .map(|i| {
                (0..p.n_embd)
                    .map(|j| w_beta[i * p.n_embd + j] * xf[j])
                    .sum()
            })
            .collect();
        let alpha: Vec<f64> = (0..nv)
            .map(|i| {
                (0..p.n_embd)
                    .map(|j| w_alpha[i * p.n_embd + j] * xf[j])
                    .sum()
            })
            .collect();

        // conv (causal, 左パディング 0) + SiLU
        for ch in 0..cd {
            conv_hist[ch].push(qkv[ch]);
            if conv_hist[ch].len() > p.d_conv {
                conv_hist[ch].remove(0);
            }
        }
        let mut conv_out = vec![0.0f64; cd];
        for ch in 0..cd {
            let h = &conv_hist[ch];
            let mut acc = 0.0f64;
            for (k, &v) in h.iter().enumerate() {
                let tap = p.d_conv - h.len() + k;
                acc += conv1d[ch * p.d_conv + tap] * v;
            }
            conv_out[ch] = ref_silu(acc);
        }
        // q / k の L2 正規化 (head ごと) + q の 1/sqrt(dk)
        let kd = p.key_dim();
        let mut q = conv_out[0..kd].to_vec();
        let mut k = conv_out[kd..2 * kd].to_vec();
        for h in 0..nk {
            let o = h * dk;
            let ss: f64 = q[o..o + dk].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss + p.eps as f64).sqrt();
            for v in &mut q[o..o + dk] {
                *v *= inv;
            }
            let ss: f64 = k[o..o + dk].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss + p.eps as f64).sqrt();
            for v in &mut k[o..o + dk] {
                *v *= inv;
            }
        }
        let qscale = 1.0 / (dk as f64).sqrt();
        for v in &mut q {
            *v *= qscale;
        }
        let v_raw = &conv_out[2 * kd..2 * kd + p.value_dim()];

        let mut o = vec![0.0f64; p.value_dim()];
        for h in 0..nv {
            let kh = h % nk;
            let qh = &q[kh * dk..kh * dk + dk];
            let khv = &k[kh * dk..kh * dk + dk];
            let vh = &v_raw[h * dv..h * dv + dv];
            let g = ssm_a[h] * ref_softplus(alpha[h] + ssm_dt[h]);
            let eg = g.exp();
            let b = 1.0 / (1.0 + (-beta_raw[h]).exp());
            let sh = &mut s[h * dk * dv..(h + 1) * dk * dv];
            // decay
            for v in sh.iter_mut() {
                *v *= eg;
            }
            // sk[c] = Σ_r k[r] S[r][c]
            let mut sk = vec![0.0f64; dv];
            for r in 0..dk {
                for c in 0..dv {
                    sk[c] += khv[r] * sh[r * dv + c];
                }
            }
            // d = beta * (v - sk)・S += k ⊗ d
            let mut d = vec![0.0f64; dv];
            for c in 0..dv {
                d[c] = b * (vh[c] - sk[c]);
            }
            for r in 0..dk {
                for c in 0..dv {
                    sh[r * dv + c] += khv[r] * d[c];
                }
            }
            // o[c] = Σ_r q[r] S[r][c]
            for c in 0..dv {
                let mut acc = 0.0f64;
                for r in 0..dk {
                    acc += qh[r] * sh[r * dv + c];
                }
                o[h * dv + c] = acc;
            }
        }
        // gated RMS norm (Qwen3.5 = SiLU ゲート)
        let mut y = vec![0.0f32; p.value_dim()];
        for h in 0..nv {
            let oh = &o[h * dv..h * dv + dv];
            let mean2: f64 = oh.iter().map(|v| v * v).sum::<f64>() / dv as f64;
            let inv = 1.0 / (mean2 + p.eps as f64).sqrt();
            for c in 0..dv {
                let zc = z[h * dv + c];
                let gated = ref_silu(zc);
                y[h * dv + c] = (oh[c] * inv * ssm_norm[c] * gated) as f32;
            }
        }
        ys.push(y);
    }
    (ys, s)
}

// ---------------------------------------------------------------------------
// 1. GDN chunked prefill vs 逐次 recurrent decode
// ---------------------------------------------------------------------------

const AUDIT_LENS: [usize; 8] = [1, 2, 7, 63, 64, 65, 128, 129];

#[test]
fn gdn_chunked_prefill_equals_recurrent_across_chunk_boundaries() {
    let (p, w) = rand_params(2, 3, 8, 8, 16);
    let cw = core(&w);
    for &n in &AUDIT_LENS {
        let xs = input_rows(n, p.n_embd);
        let (qkv, z, beta, alpha) = project(&p, &w, &xs);

        // 非ゼロ初期状態 (turn2 の継続 = 直前ターンの SSM/conv 状態を想定)
        let st0 = init_state(&p, 0x4509_5eed + n as u64);
        let mut st_ar = st0.clone();
        let y_ar = ar_rows(&p, &cw, &qkv, &z, &beta, &alpha, &mut st_ar);

        // chunk_len = 64 固定 (chunk 境界 64 を跨ぐ)。最終 chunk は端数。
        let n_chunks = (n + 63) / 64;
        let mut st_ch = st0.clone();
        let y_ch = scan_chunked_core(&p, &cw, &qkv, &z, &beta, &alpha, &mut st_ch, n_chunks, 64);

        let dy = maxabs_diff(&y_ar, &y_ch);
        let ds = maxabs_diff(&st_ar.ssm, &st_ch.ssm);
        let dc = maxabs_diff(&st_ar.conv, &st_ch.conv);
        assert!(dy < 1e-5, "n={n}: chunked vs recurrent y maxabs={dy:.3e}");
        assert!(ds < 1e-5, "n={n}: chunked vs recurrent ssm maxabs={ds:.3e}");
        assert!(
            dc < 1e-6,
            "n={n}: chunked vs recurrent conv state maxabs={dc:.3e}"
        );
        assert!(
            cosine(&y_ar, &y_ch) > 0.9999,
            "n={n}: cosine={:.7}",
            cosine(&y_ar, &y_ch)
        );

        // 単一 chunk (n <= 64) は逐次と bit 一致 (chunk 分割が恒等)。
        if n <= 64 {
            assert_eq!(bits(&y_ar), bits(&y_ch), "n={n}: 単一 chunk が bit 不一致");
            assert_eq!(
                bits(&st_ar.ssm),
                bits(&st_ch.ssm),
                "n={n}: ssm が bit 不一致"
            );
        }
    }
}

#[test]
fn gdn_recurrent_matches_independent_f64_reference() {
    let (p, w) = rand_params(2, 3, 8, 8, 16);
    let cw = core(&w);
    for &n in &AUDIT_LENS {
        let xs = input_rows(n, p.n_embd);
        let (qkv, z, beta, alpha) = project(&p, &w, &xs);
        let mut st = GdnState::new(&p);
        let y_ar = ar_rows(&p, &cw, &qkv, &z, &beta, &alpha, &mut st);

        let (y_ref, s_ref) = ref_forward(&p, &w, &xs);
        let flat_ar: Vec<f32> = y_ar.to_vec();
        let flat_ref: Vec<f32> = y_ref.iter().flatten().copied().collect();
        let dy = maxabs_diff(&flat_ar, &flat_ref);
        assert!(dy < 1e-4, "n={n}: AR vs f64 参照 y maxabs={dy:.3e}");
        let s_ref32: Vec<f32> = s_ref.iter().map(|&v| v as f32).collect();
        let ds = maxabs_diff(&st.ssm, &s_ref32);
        assert!(ds < 1e-4, "n={n}: AR vs f64 参照 ssm maxabs={ds:.3e}");
    }
}

/// multi-turn: prefill(0..k) の chunked 状態から decode(k..n) を続けた結果が
/// 一括 prefill(0..n) の逐次 AR と一致する (turn2 の状態連続性)。
#[test]
fn gdn_multiturn_split_prefill_then_decode_matches_full_prefill() {
    let (p, w) = rand_params(2, 3, 8, 8, 16);
    let cw = core(&w);
    let n = 129usize;
    let xs = input_rows(n, p.n_embd);
    let (qkv, z, beta, alpha) = project(&p, &w, &xs);
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;

    let st0 = init_state(&p, 0x4509_7ea2);
    let mut st_full = st0.clone();
    let y_full = ar_rows(&p, &cw, &qkv, &z, &beta, &alpha, &mut st_full);

    for &k in &[1usize, 63, 64, 65, 128] {
        let mut st = st0.clone();
        let n_chunks = (k + 63) / 64;
        let y_pre = scan_chunked_core(
            &p,
            &cw,
            &qkv[..k * cd],
            &z[..k * vd],
            &beta[..k * nv],
            &alpha[..k * nv],
            &mut st,
            n_chunks,
            64,
        );
        let mut y = vec![0.0f32; n * vd];
        y[..k * vd].copy_from_slice(&y_pre);
        for t in k..n {
            let yt = forward_token_core(
                &p,
                &cw,
                &qkv[t * cd..(t + 1) * cd],
                &z[t * vd..(t + 1) * vd],
                &beta[t * nv..(t + 1) * nv],
                &alpha[t * nv..(t + 1) * nv],
                &mut st,
            );
            y[t * vd..(t + 1) * vd].copy_from_slice(&yt);
        }
        let dy = maxabs_diff(&y_full, &y);
        let ds = maxabs_diff(&st_full.ssm, &st.ssm);
        assert!(dy < 1e-5, "k={k}: split prefill y maxabs={dy:.3e}");
        assert!(ds < 1e-5, "k={k}: split prefill ssm maxabs={ds:.3e}");
        assert!(cosine(&y_full, &y) > 0.9999, "k={k}: cosine 低下");
    }
}

/// チャンク分割の変え方で出力がほぼ不変 (丸め差のみ)。
#[test]
fn gdn_chunk_split_invariance_near_exact() {
    let (p, w) = rand_params(2, 3, 8, 8, 16);
    let cw = core(&w);
    let n = 129usize;
    let xs = input_rows(n, p.n_embd);
    let (qkv, z, beta, alpha) = project(&p, &w, &xs);

    let st0 = init_state(&p, 0x4509_5b17);
    let mut base_st = st0.clone();
    let base = scan_chunked_core(&p, &cw, &qkv, &z, &beta, &alpha, &mut base_st, 1, n);
    for (nc, cl) in [(2usize, 65usize), (3, 43), (5, 26), (129, 1)] {
        let mut st = st0.clone();
        let y = scan_chunked_core(&p, &cw, &qkv, &z, &beta, &alpha, &mut st, nc, cl);
        let dy = maxabs_diff(&base, &y);
        let ds = maxabs_diff(&base_st.ssm, &st.ssm);
        assert!(dy < 1e-5, "nc={nc} cl={cl}: y maxabs={dy:.3e}");
        assert!(ds < 1e-5, "nc={nc} cl={cl}: ssm maxabs={ds:.3e}");
    }
}

// ---------------------------------------------------------------------------
// 2. RoPE 境界不変量
// ---------------------------------------------------------------------------

fn l2norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn rope_position_zero_is_identity() {
    let heads = 3;
    let dh = 8;
    let mut x: Vec<f32> = (0..heads * dh).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let orig = x.clone();
    rope_row(&mut x, heads, dh, 0, 10_000.0);
    for (a, b) in x.iter().zip(orig.iter()) {
        assert!((a - b).abs() <= 1e-6, "pos=0 で変化: {a} vs {b}");
    }
}

#[test]
fn rope_large_positions_stay_finite_and_norm_preserving() {
    let heads = 2;
    let dh = 8;
    for &pos in &[65_536usize, 131_072] {
        let mut x: Vec<f32> = (0..heads * dh)
            .map(|i| ((i * 37) % 11) as f32 / 5.0 - 1.0)
            .collect();
        let before = l2norm(&x);
        rope_row(&mut x, heads, dh, pos, 10_000.0);
        assert!(x.iter().all(|v| v.is_finite()), "pos={pos}: 非有限値");
        let after = l2norm(&x);
        let rel = (after - before).abs() / before;
        assert!(rel < 1e-4, "pos={pos}: ノルム保存 rel={rel:.3e}");
    }
}

#[test]
fn rope_norm_preservation_random() {
    let mut rnd = lcg_rng(0x0badf00d);
    let heads = 4;
    let dh = 16;
    for _ in 0..32 {
        let mut x: Vec<f32> = (0..heads * dh).map(|_| rnd()).collect();
        let before = l2norm(&x);
        rope_row(&mut x, heads, dh, 1234, 500_000.0);
        let after = l2norm(&x);
        assert!((after - before).abs() / before < 1e-5, "ノルム保存が崩れた");
    }
}

#[test]
fn rope_partial_rotary_leaves_tail_untouched() {
    let heads = 2;
    let dh = 8;
    let n_rot = 4; // rotary_dim < head_dim
    let mut x: Vec<f32> = (0..heads * dh).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let orig = x.clone();
    rope_neox_partial(&mut x, heads, dh, n_rot, 7, 10_000.0);
    for h in 0..heads {
        let base = h * dh;
        for d in n_rot..dh {
            assert_eq!(
                x[base + d].to_bits(),
                orig[base + d].to_bits(),
                "head {h} dim {d}: 非回転次元が変化"
            );
        }
        // 回転次元のノルム保存
        let b = l2norm(&orig[base..base + n_rot]);
        let a = l2norm(&x[base..base + n_rot]);
        assert!((a - b).abs() / b < 1e-6, "部分回転のノルム保存が崩れた");
    }
}

#[test]
fn rope_partial_full_dim_equals_rotation_and_norm_preserved() {
    let heads = 2;
    let dh = 8;
    let mut x: Vec<f32> = (0..heads * dh).map(|i| (i as f32) * 0.1 - 0.8).collect();
    let orig = x.clone();
    rope_neox_partial(&mut x, heads, dh, dh, 11, 10_000.0);
    let b = l2norm(&orig);
    let a = l2norm(&x);
    assert!((a - b).abs() / b < 1e-6, "全次元回転のノルム保存が崩れた");
}

/// <RoPE(q,m), RoPE(k,n)> は m-n のみに依存する (相対位置不変性)。
#[test]
fn rope_relative_position_dot_product_invariance() {
    let dh = 8;
    let mut rnd = lcg_rng(0xfeed_4509);
    let q: Vec<f32> = (0..dh).map(|_| rnd()).collect();
    let k: Vec<f32> = (0..dh).map(|_| rnd()).collect();

    let dot_at = |m: usize, n: usize| -> f64 {
        let mut qq = q.clone();
        let mut kk = k.clone();
        rope_row(&mut qq, 1, dh, m, 10_000.0);
        rope_row(&mut kk, 1, dh, n, 10_000.0);
        qq.iter()
            .zip(kk.iter())
            .map(|(a, b)| *a as f64 * *b as f64)
            .sum()
    };

    // 同じ差 (m-n = 2) なら位置が違っても同じ内積
    let d1 = dot_at(5, 3);
    let d2 = dot_at(12, 10);
    let d3 = dot_at(100, 98);
    for (label, d) in [("12,10", d2), ("100,98", d3)] {
        let rel = (d - d1).abs() / d1.abs().max(1e-12);
        assert!(
            rel < 1e-5,
            "相対位置不変性が崩れた ({label}): rel={rel:.3e}"
        );
    }
    // 差が違えば一般には異なる
    let d4 = dot_at(6, 3);
    assert!((d4 - d1).abs() > 1e-6, "差が違うのに内積が同一");
}

// ---------------------------------------------------------------------------
// 3. RMSNorm / SwiGLU 境界不変量
// ---------------------------------------------------------------------------

fn ref_rmsnorm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f64> {
    let n = x.len() as f64;
    let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n;
    let inv = 1.0 / (ss + eps as f64).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(xv, wv)| *xv as f64 * inv * *wv as f64)
        .collect()
}

#[test]
fn rmsnorm_all_zero_input_is_zero_and_finite() {
    for &eps in &[1e-6f32, 0.0] {
        let x = vec![0.0f32; 8];
        let w = vec![1.0f32; 8];
        let y = rmsnorm(&x, &w, 8, eps);
        assert!(
            y.iter().all(|v| *v == 0.0),
            "eps={eps}: ゼロ入力がゼロでない"
        );
    }
}

#[test]
fn rmsnorm_tiny_subnormal_values_stay_finite() {
    let x = vec![1e-30f32, -2e-30, 3e-30, -4e-30];
    let w = vec![1.0f32; 4];
    let y = rmsnorm(&x, &w, 4, 1e-6);
    assert!(y.iter().all(|v| v.is_finite()), "微小値で非有限");
    // eps が支配的なので出力は ~x/sqrt(eps) と極小・単調符号は保たれる
    for (i, v) in y.iter().enumerate() {
        assert_eq!(
            v.is_sign_negative(),
            x[i].is_sign_negative(),
            "符号が壊れた"
        );
    }
}

#[test]
fn rmsnorm_large_finite_values_do_not_overflow_to_nan() {
    // 1e18: f32 の 2 乗和は (dim<=33 では) 有限。1e20: f32 では inf → f64 経路。
    for &mag in &[1e18f32, 1e20, 3e30] {
        for &dim in &[1usize, 3, 7, 33, 128] {
            let x: Vec<f32> = (0..dim)
                .map(|i| if i % 2 == 0 { mag } else { -mag })
                .collect();
            let w = vec![1.0f32; dim];
            let y = rmsnorm(&x, &w, dim, 1e-6);
            assert!(
                y.iter().all(|v| v.is_finite()),
                "mag={mag} dim={dim}: 非有限 (NaN/Inf)"
            );
            // RMS 正規化後は絶対値 ≈ 1 (eps は相対的に無視できる)
            for v in &y {
                assert!(
                    (*v - 1.0).abs() < 1e-3 || (*v + 1.0).abs() < 1e-3,
                    "mag={mag} dim={dim}: 正規化後の絶対値が 1 でない ({v})"
                );
            }
        }
    }
}

#[test]
fn rmsnorm_zero_weight_gives_zero() {
    let x = vec![1.5f32, -2.5, 3.5, 0.25];
    let w = vec![0.0f32; 4];
    let y = rmsnorm(&x, &w, 4, 1e-6);
    assert!(y.iter().all(|v| *v == 0.0), "ゼロ重みでゼロにならない");
}

#[test]
fn rmsnorm_non_simd_dims_match_f64_reference() {
    for &dim in &[1usize, 3, 7, 15, 31, 33] {
        let x: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.37 - 1.1).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32) * 0.25).collect();
        let y = rmsnorm(&x, &w, dim, 1e-6);
        assert_eq!(y.len(), dim, "dim={dim}: 長さ不一致");
        let r = ref_rmsnorm_row(&x, &w, 1e-6);
        for i in 0..dim {
            let rel = (y[i] as f64 - r[i]).abs() / r[i].abs().max(1e-12);
            assert!(
                rel < 1e-6,
                "dim={dim} i={i}: f64 参照と不一致 rel={rel:.3e}"
            );
        }
    }
}

#[test]
fn rmsnorm_multi_row_boundaries() {
    // cols が SIMD 幅の倍数でない複数行 (行境界の取り違え検出)
    let cols = 7usize;
    let rows = 5usize;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 13) % 19) as f32 / 4.0 - 2.0)
        .collect();
    let w: Vec<f32> = (0..cols).map(|i| 1.0 + (i as f32) * 0.1).collect();
    let y = rmsnorm(&x, &w, cols, 1e-6);
    for r in 0..rows {
        let seg = &x[r * cols..(r + 1) * cols];
        let expect = ref_rmsnorm_row(seg, &w, 1e-6);
        for c in 0..cols {
            let got = y[r * cols + c] as f64;
            assert!(
                (got - expect[c]).abs() < 1e-6,
                "row={r} col={c}: 行境界が壊れた"
            );
        }
    }
}

#[test]
fn silu_edges_are_finite() {
    let mut v = vec![0.0f32, 1e-30, -1e-30, 1000.0, -1000.0, 88.0, -88.0];
    let orig = v.clone();
    silu_inplace(&mut v);
    for (i, y) in v.iter().enumerate() {
        assert!(y.is_finite(), "silu({}) が非有限", orig[i]);
    }
    assert_eq!(v[0], 0.0, "silu(0) != 0");
    assert!((v[3] - 1000.0).abs() < 1e-3, "silu(1000) の漸近が崩れた");
    assert!(v[4].abs() < 1e-3, "silu(-1000) が 0 に収束しない");
}

#[test]
fn swiglu_silu_mul_matches_silu_times_gate() {
    let mut rnd = lcg_rng(0x51_1u64);
    let n = 64usize;
    let g: Vec<f32> = (0..n).map(|_| rnd() * 20.0).collect();
    let u: Vec<f32> = (0..n).map(|_| rnd() * 4.0).collect();
    let mut act = vec![0.0f32; n];
    silu_mul(&g, &u, &mut act);
    let mut expect = g.clone();
    silu_inplace(&mut expect);
    for i in 0..n {
        assert_eq!(
            bits(&[act[i]]),
            bits(&[expect[i] * u[i]]),
            "i={i}: SwiGLU 不一致"
        );
        assert!(act[i].is_finite(), "i={i}: 非有限");
    }
    // 境界: 大きな gate でも有限
    let g2 = vec![1000.0f32, -1000.0, 0.0, 1e-30];
    let u2 = vec![1e18f32, 1e18, 1e18, 1e18];
    let mut a2 = vec![0.0f32; 4];
    silu_mul(&g2, &u2, &mut a2);
    assert!(a2.iter().all(|v| v.is_finite()), "SwiGLU 境界で非有限");
    assert_eq!(a2[2], 0.0, "gate=0 で 0 にならない");
}
