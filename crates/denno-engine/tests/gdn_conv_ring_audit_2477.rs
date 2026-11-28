//! P2477: `denno_engine::gdn` の conv1d 履歴バッファ (リング / シフト) を監査する
//! CPU 専用テスト (合成小次元・外部ファイルなし)。
//!
//! 対象は 2 実装:
//! - 逐次 decode 版 (`forward_token_core_gate*`): `st.conv` を左シフトで回す。
//! - 一括 / チャンク prefill 版 (`forward_batch_core_gate` → `conv_silu_all`):
//!   チャンク内を `(tt + j) % cs` のリングで回す。
//!
//! 固定する契約:
//! - 500 ステップ超 (600) 回しても履歴バッファの内容は「直近 d_conv-1 本の入力」
//!   とビット一致し、長さも確保容量も変わらない (リングの折り返しが壊れない)。
//! - `d_conv` = 1, 2, 3, 4, 5, 7, 8 のすべてで、逐次経路の出力が
//!   「履歴を持たない素朴な密な causal conv1d」の f64 参照と
//!   絶対 1e-4 + 相対 1e-5 以内で一致する。
//! - 一括 / チャンク経路 (チャンク長 1, 3, cs, cs+1, 7, 13, 64, 600) は
//!   逐次経路と f32 ビット一致する (conv の折り返しも含む)。
//! - 逐次経路の並列版と旧実装 (`_ref`) はビット一致し、スレッド数
//!   (1/2/3/5/8) を変えても値が動かない。
//! - 600 ステップ後の `reset` は新規状態とビット一致し、出力もビット一致する。
//!   系列の途中 (250 ステップ後) の reset も新規開始とビット一致する。
//! - `d_conv = 1` は履歴長 0・conv は現トークンだけの写像 (状態に依存しない)。
//! - `scan_chunked_core` も 600 ステップで逐次と一致する。

use denno_engine::gdn::{
    forward_batch_core_gate, forward_token_core_gate, forward_token_core_gate_ref,
    scan_chunked_core, GateKind, GdnCore, GdnParams, GdnState, GdnWeights,
};

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

fn params(dc: usize) -> GdnParams {
    GdnParams {
        n_embd: 8,
        n_k_heads: 2,
        n_v_heads: 2,
        head_k_dim: 4,
        head_v_dim: 4,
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
        ssm_a: (0..p.n_v_heads).map(|h| -0.5 - 0.2 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.03 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 0.8 + 0.05 * i as f32).collect(),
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

/// 入力列 (投影済み qkv / z / beta / alpha)。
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
        beta_raw: (0..nt * p.n_v_heads)
            .map(|_| 0.6 * lcg_f32(&mut s))
            .collect(),
        alpha: (0..nt * p.n_v_heads)
            .map(|_| 0.5 * lcg_f32(&mut s))
            .collect(),
        nt,
    }
}

/// 決定論的な非零初期状態 (履歴の持ち越しと折り返しを通す)。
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

/// 1 トークンずつ 600 ステップ回す (並列版 = 既定の decode 経路)。
fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, b: &Batch, st: &mut GdnState) -> Vec<f32> {
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(b.nt * vd);
    for t in 0..b.nt {
        let yt = forward_token_core_gate(
            p,
            cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            st,
            GateKind::Silu,
        );
        y.extend_from_slice(&yt);
    }
    y
}

/// 旧実装 (`_ref`) で 1 トークンずつ回す。
fn run_seq_ref(p: &GdnParams, cw: &GdnCore<'_>, b: &Batch, st: &mut GdnState) -> Vec<f32> {
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(b.nt * vd);
    for t in 0..b.nt {
        let yt = forward_token_core_gate_ref(
            p,
            cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            st,
            GateKind::Silu,
        );
        y.extend_from_slice(&yt);
    }
    y
}

/// チャンク長 `cl` で `forward_batch_core_gate` を繰り返す (prefill の分割)。
fn run_batch_chunked(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    b: &Batch,
    st: &mut GdnState,
    cl: usize,
) -> Vec<f32> {
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(b.nt * vd);
    let mut t0 = 0;
    while t0 < b.nt {
        let t1 = (t0 + cl).min(b.nt);
        let n = t1 - t0;
        let yc = forward_batch_core_gate(
            p,
            cw,
            &b.qkv[t0 * cd..t1 * cd],
            &b.z[t0 * vd..t1 * vd],
            &b.beta_raw[t0 * nv..t1 * nv],
            &b.alpha[t0 * nv..t1 * nv],
            st,
            GateKind::Silu,
        );
        assert_eq!(yc.len(), n * vd);
        y.extend_from_slice(&yc);
        t0 = t1;
    }
    y
}

// ---- 検証ヘルパ --------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さ不一致");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}[{i}]: {x} vs {y} (ビット不一致)"
        );
    }
}

/// 絶対 1e-4 + 相対 1e-5 (AGENTS.md の標準) で f32 と f64 を比べる。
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

fn assert_finite(v: &[f32], what: &str) {
    for (i, x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] が有限でない: {x}");
    }
}

// ---- f64 参照 (密な causal conv1d・リング無し) --------------------------------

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

/// 時刻 `t` (負は初期状態) の conv 入力を、履歴バッファを使わず毎回引く。
/// これが「素朴な密な conv1d」の参照。`t = token_idx - cs + j`。
fn dense_in_at(qkv: &[f32], st0: &[f32], cd: usize, cs: usize, tau: isize, c: usize) -> f64 {
    if tau >= 0 {
        qkv[tau as usize * cd + c] as f64
    } else {
        st0[c * cs + (tau + cs as isize) as usize] as f64
    }
}

/// conv 段だけを密に計算する (シフトもリングも使わない)。長さ nt*cd。
fn dense_conv_stage(p: &GdnParams, w: &GdnWeights, b: &Batch, st0: &[f32]) -> Vec<f64> {
    let cd = p.conv_dim();
    let dc = p.d_conv;
    let cs = dc - 1;
    let mut out = vec![0.0f64; b.nt * cd];
    for t in 0..b.nt {
        for c in 0..cd {
            let mut acc = 0.0f64;
            for j in 0..dc {
                let tau = t as isize - cs as isize + j as isize;
                acc += w.conv1d[c * dc + j] as f64 * dense_in_at(&b.qkv, st0, cd, cs, tau, c);
            }
            out[t * cd + c] = silu64(acc);
        }
    }
    out
}

/// 逐次経路の conv 段を、状態の持ち方から復元して比較するための参照。
/// 逐次版は conv 出力を公開しないので、履歴バッファの内容を直接検める
/// (`conv_state_matches_last_inputs`) のと合わせて conv 段を拘束する。
fn oracle_y_f64(p: &GdnParams, w: &GdnWeights, b: &Batch, st0: &GdnState) -> Vec<f64> {
    let cd = p.conv_dim();
    let dk = p.head_k_dim;
    let dv = p.head_v_dim;
    let kd = p.key_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let eps = p.eps as f64;

    let conv = dense_conv_stage(p, w, b, &st0.conv);
    let mut ssm: Vec<f64> = st0.ssm.iter().map(|&v| v as f64).collect();
    let mut y = vec![0.0f64; b.nt * vd];

    for t in 0..b.nt {
        let row = &conv[t * cd..(t + 1) * cd];
        let mut q = row[0..kd].to_vec();
        let mut k = row[kd..2 * kd].to_vec();
        let v_raw = &row[2 * kd..2 * kd + vd];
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
    y
}

/// 履歴バッファが「直近 cs 本の入力」を古い順に持つことをビット一致で検める。
fn assert_conv_state_is_last_inputs(p: &GdnParams, b: &Batch, st: &GdnState, t_end: usize) {
    let cd = p.conv_dim();
    let cs = p.d_conv - 1;
    assert_eq!(st.conv.len(), cd * cs, "conv 状態の長さが違う");
    for c in 0..cd {
        for j in 0..cs {
            let tau = t_end as isize - cs as isize + j as isize;
            let want = if tau >= 0 {
                b.qkv[tau as usize * cd + c]
            } else {
                // 初期状態は 0 (state_seed を使わないこの検査では) — 呼び出し側が保証
                panic!("t_end={t_end} が cs={cs} より小さい: 初期状態の検証は別テスト");
            };
            assert_eq!(
                st.conv[c * cs + j].to_bits(),
                want.to_bits(),
                "conv 履歴が入力と不一致 (c={c}, j={j}, t_end={t_end}, cs={cs})"
            );
        }
    }
}

const DCONV_SET: [usize; 7] = [1, 2, 3, 4, 5, 7, 8];
const STEPS: usize = 600;

// ---- 1. 履歴バッファの内容 (折り返し) ----------------------------------------

#[test]
fn conv_history_holds_last_inputs_over_600_steps() {
    for dc in DCONV_SET {
        let p = params(dc);
        let w = weights(&p, 0x2477_0001 + dc as u32);
        let cw = core(&w);
        let b = batch(&p, STEPS, 0x2477_1001 + dc as u32);
        // 初期状態は零 (最後の cs 本 = 入力だけになるので検査が単純になる)
        let mut st = GdnState::new(&p);
        let cd = p.conv_dim();
        let vd = p.value_dim();
        let nv = p.n_v_heads;
        let cs = dc - 1;
        // cs 本目以降だけ検査 (それ以前は初期状態が混ざる)
        let checks: Vec<usize> = vec![cs, cs + 1, 2 * cs + 1, 499, 500, STEPS]
            .into_iter()
            .filter(|&t| t >= cs && t <= STEPS)
            .collect();
        for t in 0..STEPS {
            let _ = forward_token_core_gate(
                &p,
                &cw,
                &b.qkv[t * cd..(t + 1) * cd],
                &b.z[t * vd..(t + 1) * vd],
                &b.beta_raw[t * nv..(t + 1) * nv],
                &b.alpha[t * nv..(t + 1) * nv],
                &mut st,
                GateKind::Silu,
            );
            if checks.contains(&(t + 1)) {
                assert_conv_state_is_last_inputs(&p, &b, &st, t + 1);
            }
        }
        // 長さ・容量が伸びていない (600 ステップで再確保しない)
        assert_eq!(st.conv.len(), cd * cs);
        assert_eq!(st.ssm.len(), p.ssm_state_len());
    }
}

// ---- 2. 素朴な密な conv1d との等価 (600 ステップ) ----------------------------

#[test]
fn incremental_matches_dense_conv1d_oracle_over_600_steps() {
    for dc in DCONV_SET {
        let p = params(dc);
        let w = weights(&p, 0x2477_2001 + dc as u32);
        let cw = core(&w);
        let b = batch(&p, STEPS, 0x2477_3001 + dc as u32);
        // 非零初期状態から始める (プロローグの履歴も参照側で同じに扱う)
        let st0 = state_seed(&p, 0x2477_4001 + dc as u32);
        let mut st = st0.clone();
        let y = run_seq(&p, &cw, &b, &mut st);
        assert_finite(&y, "逐次 y");
        let want = oracle_y_f64(&p, &w, &b, &st0);
        assert_close_f64(&y, &want, &format!("逐次 vs 密 conv1d 参照 (d_conv={dc})"));
    }
}

// ---- 3. 一括 / チャンク経路とのビット一致 (リングの折り返し) ------------------

#[test]
fn batch_chunked_matches_incremental_bitwise_over_600_steps() {
    for dc in DCONV_SET {
        let p = params(dc);
        let w = weights(&p, 0x2477_5001 + dc as u32);
        let cw = core(&w);
        let b = batch(&p, STEPS, 0x2477_6001 + dc as u32);
        let st0 = state_seed(&p, 0x2477_7001 + dc as u32);
        let cs = dc - 1;

        let mut st_seq = st0.clone();
        let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

        let mut lens: Vec<usize> = vec![1, 3, 7, 13, 64, STEPS];
        if cs > 0 {
            lens.push(cs);
            lens.push(cs + 1);
        }
        lens.sort_unstable();
        lens.dedup();
        for cl in lens {
            let mut st_ch = st0.clone();
            let y_ch = run_batch_chunked(&p, &cw, &b, &mut st_ch, cl);
            assert_bits_eq(
                &y_ch,
                &y_seq,
                &format!("batch cl={cl} vs 逐次 (d_conv={dc})"),
            );
            assert_bits_eq(
                &st_ch.conv,
                &st_seq.conv,
                &format!("batch cl={cl} の conv 状態 (d_conv={dc})"),
            );
            assert_bits_eq(
                &st_ch.ssm,
                &st_seq.ssm,
                &format!("batch cl={cl} の ssm 状態 (d_conv={dc})"),
            );
        }

        // 決定性: 同じ入力を 2 回流すと同じビット列
        let mut st_rep = st0.clone();
        let y_rep = run_batch_chunked(&p, &cw, &b, &mut st_rep, 64);
        assert_eq!(bits(&y_rep), bits(&y_seq), "決定性 (d_conv={dc})");
    }
}

// ---- 4. reset の完全性 -------------------------------------------------------

#[test]
fn reset_after_long_run_matches_fresh_state() {
    for dc in DCONV_SET {
        let p = params(dc);
        let w = weights(&p, 0x2477_8001 + dc as u32);
        let cw = core(&w);
        let b = batch(&p, STEPS, 0x2477_9001 + dc as u32);

        // 1) 新規状態から 600 ステップ
        let mut st_new = GdnState::new(&p);
        let y_new = run_seq(&p, &cw, &b, &mut st_new);

        // 2) 非零初期状態から 600 ステップ → reset → 同じ 600 ステップ
        let mut st = state_seed(&p, 0x2477_a001 + dc as u32);
        let _ = run_seq(&p, &cw, &b, &mut st);
        let cap_conv = st.conv.capacity();
        let cap_ssm = st.ssm.capacity();
        st.reset();
        assert_eq!(st.conv.len(), p.conv_state_len(), "reset 後の conv 長");
        assert_eq!(st.ssm.len(), p.ssm_state_len(), "reset 後の ssm 長");
        assert!(
            st.conv.iter().all(|&v| v == 0.0),
            "reset 後 conv が零でない"
        );
        assert!(st.ssm.iter().all(|&v| v == 0.0), "reset 後 ssm が零でない");
        assert_eq!(st.conv.capacity(), cap_conv, "reset が conv を再確保した");
        assert_eq!(st.ssm.capacity(), cap_ssm, "reset が ssm を再確保した");

        let y_after_reset = run_seq(&p, &cw, &b, &mut st);
        assert_bits_eq(
            &y_after_reset,
            &y_new,
            &format!("600 ステップ後 reset の出力 (d_conv={dc})"),
        );
        assert_bits_eq(
            &st.conv,
            &st_new.conv,
            &format!("600 ステップ後 reset の conv 状態 (d_conv={dc})"),
        );
        assert_bits_eq(
            &st.ssm,
            &st_new.ssm,
            &format!("600 ステップ後 reset の ssm 状態 (d_conv={dc})"),
        );
    }
}

#[test]
fn reset_mid_sequence_matches_fresh_start() {
    for dc in DCONV_SET {
        let p = params(dc);
        let w = weights(&p, 0x2477_b001 + dc as u32);
        let cw = core(&w);
        // 前半 250 + 後半 120
        let b_head = batch(&p, 250, 0x2477_c001 + dc as u32);
        let b_tail = batch(&p, 120, 0x2477_d001 + dc as u32);

        let mut st_fresh = GdnState::new(&p);
        let y_tail_fresh = run_seq(&p, &cw, &b_tail, &mut st_fresh);

        let mut st = state_seed(&p, 0x2477_e001 + dc as u32);
        let _ = run_seq(&p, &cw, &b_head, &mut st);
        st.reset();
        let y_tail_after = run_seq(&p, &cw, &b_tail, &mut st);

        assert_bits_eq(
            &y_tail_after,
            &y_tail_fresh,
            &format!("途中 reset の出力 (d_conv={dc})"),
        );
        assert_bits_eq(
            &st.conv,
            &st_fresh.conv,
            &format!("途中 reset の conv 状態 (d_conv={dc})"),
        );
    }
}

// ---- 5. d_conv = 1 (履歴なし) ------------------------------------------------

#[test]
fn d_conv_one_has_no_history() {
    let p = params(1);
    assert_eq!(p.d_conv, 1);
    assert_eq!(p.conv_state_len(), 0, "d_conv=1 の履歴長は 0");

    let w = weights(&p, 0x2477_f001);
    let cw = core(&w);
    let b = batch(&p, STEPS, 0x2477_f002);

    // 600 ステップ回しても conv 領域は確保されない (履歴を持たない)
    let mut st_used = state_seed(&p, 0x2477_f003);
    assert_eq!(st_used.conv.len(), 0);
    let y_seq = run_seq(&p, &cw, &b, &mut st_used);
    assert_eq!(st_used.conv.len(), 0, "d_conv=1 で conv 履歴が生えた");
    assert_eq!(
        st_used.conv.capacity(),
        0,
        "d_conv=1 で conv 領域が確保された"
    );

    // 一括経路も同じ (cs==0 の専用経路) で、同じ初期状態からならビット一致
    let mut st_bat = state_seed(&p, 0x2477_f003);
    let y_bat = run_batch_chunked(&p, &cw, &b, &mut st_bat, 64);
    assert_bits_eq(&y_bat, &y_seq, "d_conv=1 の一括 vs 逐次");
    assert_bits_eq(&st_bat.ssm, &st_used.ssm, "d_conv=1 の ssm 状態");

    // reset 後は新規状態と同じで、conv は空のまま
    st_used.reset();
    assert_eq!(st_used.conv.len(), 0);
    assert_eq!(st_used.conv.capacity(), 0);
    let y_reset = run_seq(&p, &cw, &b, &mut st_used);
    let mut st_new = GdnState::new(&p);
    let y_new = run_seq(&p, &cw, &b, &mut st_new);
    assert_bits_eq(&y_reset, &y_new, "d_conv=1 の reset 後出力");
    assert_bits_eq(&st_used.ssm, &st_new.ssm, "d_conv=1 の reset 後 ssm 状態");
}

// ---- 6. 並列版と旧実装・スレッド数不変 ---------------------------------------

#[test]
fn par_and_ref_match_and_thread_count_is_invariant() {
    let dc = 7;
    let p = params(dc);
    let w = weights(&p, 0x2477_1101);
    let cw = core(&w);
    let b = batch(&p, STEPS, 0x2477_1102);
    let st0 = state_seed(&p, 0x2477_1103);

    let mut st_ref = st0.clone();
    let y_ref = run_seq_ref(&p, &cw, &b, &mut st_ref);

    // 既定 (並列) 経路
    let mut st_par = st0.clone();
    let y_par = run_seq(&p, &cw, &b, &mut st_par);
    assert_bits_eq(&y_par, &y_ref, "並列 vs 旧実装 (600 ステップ)");
    assert_bits_eq(&st_par.conv, &st_ref.conv, "並列 vs 旧実装 conv 状態");
    assert_bits_eq(&st_par.ssm, &st_ref.ssm, "並列 vs 旧実装 ssm 状態");

    // スレッド数を変えても値が動かない (conv ブロック分割が変わる)
    for th in [1usize, 2, 3, 5, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(th)
            .build()
            .expect("rayon pool");
        let (y_seq_th, st_seq_th) = pool.install(|| {
            let mut st = st0.clone();
            let y = run_seq(&p, &cw, &b, &mut st);
            (y, st)
        });
        assert_bits_eq(&y_seq_th, &y_ref, &format!("逐次 th={th} (600 ステップ)"));
        assert_bits_eq(
            &st_seq_th.conv,
            &st_ref.conv,
            &format!("逐次 th={th} conv 状態"),
        );

        let (y_bat_th, st_bat_th) = pool.install(|| {
            let mut st = st0.clone();
            let y = run_batch_chunked(&p, &cw, &b, &mut st, 64);
            (y, st)
        });
        assert_bits_eq(&y_bat_th, &y_ref, &format!("batch th={th} (600 ステップ)"));
        assert_bits_eq(
            &st_bat_th.conv,
            &st_ref.conv,
            &format!("batch th={th} conv 状態"),
        );
    }
}

// ---- 7. chunked scan の 600 ステップ ----------------------------------------

#[test]
fn chunked_scan_matches_incremental_over_600_steps() {
    for dc in [2usize, 4, 7, 8] {
        let p = params(dc);
        let w = weights(&p, 0x2477_1201 + dc as u32);
        let cw = core(&w);
        let b = batch(&p, STEPS, 0x2477_1301 + dc as u32);
        let st0 = state_seed(&p, 0x2477_1401 + dc as u32);

        let mut st_seq = st0.clone();
        let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

        for cl in [1usize, 13, 64, 512] {
            let nc = b.nt.div_ceil(cl);
            let mut st_ch = st0.clone();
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
            // conv 段は入力だけの関数なので状態はビット一致する
            assert_bits_eq(
                &st_ch.conv,
                &st_seq.conv,
                &format!("chunked cl={cl} conv 状態 (d_conv={dc})"),
            );
            // 出力は丸め順のみ異なる (絶対 1e-4 + 相対 1e-5)
            assert_eq!(y_ch.len(), y_seq.len());
            for (i, (x, y)) in y_ch.iter().zip(y_seq.iter()).enumerate() {
                let tol = 1e-4 + 1e-5 * y.abs();
                assert!(
                    (x - y).abs() <= tol,
                    "chunked cl={cl} y[{i}] (d_conv={dc}): {x} vs {y}"
                );
            }
        }
    }
}
