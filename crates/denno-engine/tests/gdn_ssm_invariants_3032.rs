//! P3032: `denno_engine::gdn` の GDN/SSM 状態バッファと再帰演算の監査
//! (CPU 専用・合成小次元・外部ファイルなし)。
//!
//! 固定する不変条件:
//! 1. 減衰 (decay) は `eg = exp(ssm_a * softplus(alpha + dt))`。`ssm_a < 0` の
//!    モデル規約のもとでは常に `0 <= eg <= 1` かつ有限で、状態を増幅しない
//!    (clamp は無いが符号規約で有界)。極端な `alpha+dt` でも `eg` は
//!    アンダーフローで厳密 0 になり、NaN/Inf を出さない。
//! 2. 零入力では conv ウィンドウが流れ切った後 q=k=v=0、出力は厳密 0。
//!    状態は減衰のみで各要素の絶対値が単調非増加 (数値ドリフトを増幅しない)。
//!    減衰は初期状態を忘れる (2 つの初期状態の差が縮む)。
//! 3. conv 履歴バッファ (リング / シフト) は常に「直近 d_conv-1 本の入力」と
//!    ビット一致する。チャンク境界 (chunk 長 < d_conv-1 を含む) をまたいでも
//!    逐次とビット一致する。
//! 4. `GdnState::reset` は新規構築とビット一致し、NaN/Inf で汚染された状態も
//!    完全に 0 に戻す (系列切替の隔離)。状態の clone (スナップショット) は
//!    独立で、復元すると同じ続きをビット再現する。
//!
//! 監査結果: 実装に CPU バグは見つからなかった。上の不変条件を固定する
//! 回帰テストだけを追加する。既定のビット一致経路は変更しない。

use denno_engine::gdn::{
    chunk_plan, forward_batch_core_gate, forward_token_core_gate, forward_token_core_gate_ref,
    scan_chunked_core, GateKind, GdnCore, GdnParams, GdnState,
};

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

/// 実装と同じ規約の softplus (テストの期待値用)。
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// 小型パラメータ (nv>=8 で decode の並列経路も通す)。
fn params(d_conv: usize) -> GdnParams {
    GdnParams {
        n_embd: 8,
        n_k_heads: 2,
        n_v_heads: 8,
        head_k_dim: 4,
        head_v_dim: 4,
        d_conv,
        eps: 1e-6,
    }
}

/// 4 本の小テンソルだけを持つ重みビュー (本体は投影済み入力を直接渡す)。
struct Cw {
    conv1d: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_norm: Vec<f32>,
}

impl Cw {
    fn core(&self) -> GdnCore<'_> {
        GdnCore {
            conv1d: &self.conv1d,
            ssm_a: &self.ssm_a,
            ssm_dt: &self.ssm_dt,
            ssm_norm: &self.ssm_norm,
        }
    }
}

/// 減衰の強さ (`a`) を引数で振れる重み。`ssm_a` は全ヘッドで負値。
fn cw_for(p: &GdnParams, seed: u32, a: f32) -> Cw {
    let mut s = seed;
    Cw {
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        ssm_a: (0..p.n_v_heads).map(|h| a - 0.05 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.02 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 0.9 + 0.02 * i as f32).collect(),
    }
}

/// 投影済み入力一式。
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
        beta_raw: (0..nt * p.n_v_heads)
            .map(|_| 0.6 * lcg_f32(&mut s))
            .collect(),
        alpha: (0..nt * p.n_v_heads)
            .map(|_| 0.4 * lcg_f32(&mut s))
            .collect(),
        nt,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_bit_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さ {} vs {}", a.len(), b.len());
    assert_eq!(bits(a), bits(b), "{what}: f32 ビット一致しない");
}

/// 1 トークンずつ回して出力 (トークン優先) と最終状態を返す (gate 指定版)。
fn run_seq_gate(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    b: &Batch,
    st: &mut GdnState,
    gate: GateKind,
) -> Vec<f32> {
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
            gate,
        );
        y.extend_from_slice(&yt);
    }
    y
}

/// 1 トークンずつ回して出力 (トークン優先) と最終状態を返す。
fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, b: &Batch, st: &mut GdnState) -> Vec<f32> {
    run_seq_gate(p, cw, b, st, GateKind::Sigmoid)
}

/// チャンク長 `cl` で `forward_batch_core_gate` を順に呼ぶ。
fn run_chunked(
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
        let m = t1 - t0;
        let yc = forward_batch_core_gate(
            p,
            cw,
            &b.qkv[t0 * cd..t1 * cd],
            &b.z[t0 * vd..t1 * vd],
            &b.beta_raw[t0 * nv..t1 * nv],
            &b.alpha[t0 * nv..t1 * nv],
            st,
            GateKind::Sigmoid,
        );
        assert_eq!(yc.len(), m * vd);
        y.extend_from_slice(&yc);
        t0 = t1;
    }
    y
}

/// 零入力 (qkv=z=beta=0) の 1 トークンを回す。減衰だけが状態に効く。
fn zero_step(p: &GdnParams, cw: &GdnCore<'_>, st: &mut GdnState) -> Vec<f32> {
    let qkv = vec![0.0f32; p.conv_dim()];
    let z = vec![0.0f32; p.value_dim()];
    let beta = vec![0.0f32; p.n_v_heads];
    let alpha = vec![0.0f32; p.n_v_heads];
    forward_token_core_gate(p, cw, &qkv, &z, &beta, &alpha, st, GateKind::Sigmoid)
}

// ===========================================================================
// 1. 減衰 (decay) の有界性・有限性
// ===========================================================================

/// `eg = exp(ssm_a * softplus(alpha+dt))` を、零入力 1 ステップ後の状態比から
/// 直接観測し、期待値とビット一致・`0 <= eg <= 1`・有限を確認する。
#[test]
fn decay_factor_bounded_and_bit_exact() {
    let p = params(4);
    let dk = p.head_k_dim;
    let dv = p.head_v_dim;
    let nv = p.n_v_heads;

    // (ssm_a の基準, alpha+dt の代表値)。すべて ssm_a < 0 (モデル規約)。
    let a_bases = [-1e-30f32, -0.01, -0.5, -3.0, -30.0, -3e38];
    let x_vals = [
        -1e38f32, -50.0, -1.0, 0.0, 5.0, 19.9, 20.0, 25.0, 1e30, 1e38,
    ];

    for &a in &a_bases {
        for &x in &x_vals {
            let cw = cw_for(&p, 0x3032_0001, a);
            let core = cw.core();

            // 各ヘッドの全要素を 1.0 にした初期状態。零入力 1 ステップで eg 倍。
            let mut st = GdnState::new(&p);
            for v in st.ssm.iter_mut() {
                *v = 1.0;
            }
            // alpha を全ヘッド x に、dt は cw.ssm_dt (ヘッドで違う)。
            let mut alpha = vec![0.0f32; nv];
            for (h, ah) in alpha.iter_mut().enumerate() {
                // alpha[h] + dt[h] == x になるよう alpha を選ぶ
                *ah = x - cw.ssm_dt[h];
            }
            let qkv = vec![0.0f32; p.conv_dim()];
            let z = vec![0.0f32; p.value_dim()];
            let beta = vec![0.0f32; nv];
            let y = forward_token_core_gate(
                &p,
                &core,
                &qkv,
                &z,
                &beta,
                &alpha,
                &mut st,
                GateKind::Sigmoid,
            );

            // 出力は厳密 0 (o=0 → rmsnorm 0 → y=0)
            assert!(
                y.iter().all(|&v| v == 0.0),
                "a={a:e} x={x:e}: 零入力の出力が 0 でない"
            );

            for h in 0..nv {
                let xsum = alpha[h] + cw.ssm_dt[h]; // f32 加算 (実装と同じ)
                let g = cw.ssm_a[h] * softplus(xsum);
                let eg_expected = g.exp();
                // 状態要素はすべて eg 倍されている (1.0 * eg = eg, ビット一致)
                for r in 0..dk {
                    for c in 0..dv {
                        let got = st.ssm[h * dk * dv + r * dv + c];
                        assert_eq!(
                            got.to_bits(),
                            eg_expected.to_bits(),
                            "a={a:e} x={x:e} h={h}: eg のビット不一致 got={got:e} exp={eg_expected:e}"
                        );
                        assert!(got.is_finite(), "eg が非有限 (a={a:e} x={x:e})");
                        assert!(
                            (0.0..=1.0).contains(&got),
                            "eg が [0,1] の外 (a={a:e} x={x:e}): {got:e}"
                        );
                    }
                }
            }
        }
    }
}

/// 強い減衰では `eg` がアンダーフローして厳密 0 になり、状態は 0・出力は 0 で
/// NaN/Inf を出さない。
#[test]
fn decay_underflow_is_exact_zero_not_nan() {
    let p = params(4);
    // ssm_a=-1, alpha+dt を大きく正にして g を大きく負に → exp アンダーフロー
    let mut cw = cw_for(&p, 0x3032_0002, -1.0);
    for d in cw.ssm_dt.iter_mut() {
        *d = 0.0;
    }
    let core = cw.core();
    let mut st = GdnState::new(&p);
    for v in st.ssm.iter_mut() {
        *v = 1.0e30; // 大きな初期状態
    }
    let alpha = vec![1.0e38f32; p.n_v_heads]; // g = -1 * softplus(1e38) = -1e38 → eg=0
    let qkv = vec![0.0f32; p.conv_dim()];
    let z = vec![0.0f32; p.value_dim()];
    let beta = vec![0.0f32; p.n_v_heads];
    let y = forward_token_core_gate(
        &p,
        &core,
        &qkv,
        &z,
        &beta,
        &alpha,
        &mut st,
        GateKind::Sigmoid,
    );

    assert!(
        st.ssm.iter().all(|&v| v == 0.0),
        "eg=0 で状態が 0 になっていない"
    );
    assert!(st.ssm.iter().all(|v| v.is_finite()), "状態に非有限値");
    assert!(
        y.iter().all(|&v| v == 0.0 && v.is_finite()),
        "出力が 0 でない/非有限"
    );
}

/// `alpha+dt` が十分負 → softplus が厳密 0 → `eg = exp(-0) = 1` で状態が
/// ビット一致のまま保存される (減衰が掛からない境界)。
#[test]
fn decay_frozen_when_softplus_zero() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0003, -0.7);
    let core = cw.core();
    let mut st = GdnState::new(&p);
    let mut s = 0x9999_1111u32;
    for v in st.ssm.iter_mut() {
        *v = 0.25 * lcg_f32(&mut s);
    }
    let before = st.ssm.clone();
    // alpha+dt を -1e38 に → exp(-1e38)=0 → 1+0=1 → ln(1)=0 → g=-0.0 → eg=1.0
    let alpha: Vec<f32> = (0..p.n_v_heads).map(|h| -1.0e38 - cw.ssm_dt[h]).collect();
    let _ = zero_step_with_alpha(&p, &core, &mut st, &alpha);
    assert_bit_eq(&st.ssm, &before, "eg=1 で状態が保存されない");
}

fn zero_step_with_alpha(
    p: &GdnParams,
    core: &GdnCore<'_>,
    st: &mut GdnState,
    alpha: &[f32],
) -> Vec<f32> {
    let qkv = vec![0.0f32; p.conv_dim()];
    let z = vec![0.0f32; p.value_dim()];
    let beta = vec![0.0f32; p.n_v_heads];
    forward_token_core_gate(p, core, &qkv, &z, &beta, alpha, st, GateKind::Sigmoid)
}

// ===========================================================================
// 2. 数値ドリフト (零入力での単調減衰・初期状態の忘却)
// ===========================================================================

/// 零入力の連続で状態の各要素の絶対値が単調非増加で、常に有限。
#[test]
fn pure_decay_monotone_nonincrease() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0004, -0.9);
    let core = cw.core();
    let mut st = GdnState::new(&p);
    let mut s = 0x1357_2468u32;
    for v in st.ssm.iter_mut() {
        *v = 0.5 * lcg_f32(&mut s);
    }
    let mut prev_abs: Vec<f32> = st.ssm.iter().map(|v| v.abs()).collect();
    for step in 0..200 {
        let y = zero_step(&p, &core, &mut st);
        assert!(
            y.iter().all(|&v| v == 0.0),
            "零入力の出力が 0 でない (step {step})"
        );
        for (i, v) in st.ssm.iter().enumerate() {
            assert!(v.is_finite(), "状態が非有限 (step {step} idx {i})");
            let a = v.abs();
            assert!(
                a <= prev_abs[i],
                "状態の絶対値が増えた (step {step} idx {i}): {} -> {}",
                prev_abs[i],
                a
            );
            prev_abs[i] = a;
        }
    }
}

/// 減衰が初期状態を忘れる: 大きく異なる 2 つの初期状態の差が縮む。
#[test]
fn decay_forgets_initial_state() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0005, -1.5); // 強めの減衰
    let core = cw.core();
    let mut st_a = GdnState::new(&p);
    let mut st_b = GdnState::new(&p);
    for (i, v) in st_a.ssm.iter_mut().enumerate() {
        *v = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    for v in st_b.ssm.iter_mut() {
        *v = 0.0;
    }
    let diff0: f64 = st_a
        .ssm
        .iter()
        .zip(st_b.ssm.iter())
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    for _ in 0..100 {
        zero_step(&p, &core, &mut st_a);
        zero_step(&p, &core, &mut st_b);
    }
    let diff1: f64 = st_a
        .ssm
        .iter()
        .zip(st_b.ssm.iter())
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        diff1 < diff0 * 1e-3,
        "減衰で初期状態の差が縮まない: {diff0:e} -> {diff1:e}"
    );
    assert!(diff1.is_finite(), "差が非有限");
}

// ===========================================================================
// 3. conv 履歴バッファ (リング) の境界
// ===========================================================================

/// 逐次経路で、各ステップ後の conv 状態が「直近 d_conv-1 本の入力」と
/// ビット一致する (リングの折り返しが壊れない)。
#[test]
fn conv_state_tracks_last_cs_inputs() {
    for &dc in &[2usize, 3, 4, 5] {
        let p = params(dc);
        let cw = cw_for(&p, 0x3032_0100 + dc as u32, -0.5);
        let core = cw.core();
        let cs = p.d_conv - 1;
        let cd = p.conv_dim();
        let b = batch(&p, 40, 0x3032_0200 + dc as u32, 0.7);
        let mut st = GdnState::new(&p);
        // 履歴 (チャネルごとに直近 cs 本を古い→新しいの順で保持)
        let mut hist: Vec<Vec<f32>> = vec![vec![0.0; cs]; cd];
        for t in 0..b.nt {
            let _ = forward_token_core_gate(
                &p,
                &core,
                &b.qkv[t * cd..(t + 1) * cd],
                &b.z[t * p.value_dim()..(t + 1) * p.value_dim()],
                &b.beta_raw[t * p.n_v_heads..(t + 1) * p.n_v_heads],
                &b.alpha[t * p.n_v_heads..(t + 1) * p.n_v_heads],
                &mut st,
                GateKind::Sigmoid,
            );
            for c in 0..cd {
                if cs > 0 {
                    hist[c].remove(0);
                }
                hist[c].push(b.qkv[t * cd + c]);
            }
            // 比較
            for c in 0..cd {
                for j in 0..cs {
                    let got = st.conv[c * cs + j];
                    let want = hist[c][j];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "dc={dc} t={t} ch={c} tap={j}: conv 履歴のビット不一致 got={got:e} want={want:e}"
                    );
                }
            }
        }
    }
}

/// チャンク版 `forward_batch_core_gate` は任意のチャンク長 (chunk 長 < cs を
/// 含む) で逐次と出力・最終 conv・最終 ssm がビット一致する。
#[test]
fn conv_ring_chunked_matches_sequential() {
    for &dc in &[2usize, 3, 4, 5] {
        let p = params(dc);
        let cw = cw_for(&p, 0x3032_0300 + dc as u32, -0.6);
        let core = cw.core();
        let cs = p.d_conv - 1;
        let b = batch(&p, 37, 0x3032_0400 + dc as u32, 0.6);

        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &core, &b, &mut st_seq);

        // chunk 長の候補: 1, 2, cs-1, cs, cs+1, 7, 16, 37
        let mut lens = vec![1usize, 2, 7, 16, 37];
        if cs >= 1 {
            lens.push(cs);
            lens.push(cs + 1);
            if cs >= 2 {
                lens.push(cs - 1);
            }
        }
        for &cl in &lens {
            let mut st_ch = GdnState::new(&p);
            let y_ch = run_chunked(&p, &core, &b, &mut st_ch, cl);
            assert_bit_eq(&y_ch, &y_seq, &format!("dc={dc} cl={cl} 出力"));
            assert_bit_eq(
                &st_ch.conv,
                &st_seq.conv,
                &format!("dc={dc} cl={cl} conv 状態"),
            );
            assert_bit_eq(
                &st_ch.ssm,
                &st_seq.ssm,
                &format!("dc={dc} cl={cl} ssm 状態"),
            );
        }
    }
}

/// `scan_chunked_core` (GPU 参照のチャンク版) も conv 状態は逐次とビット一致し、
/// ssm 状態と出力はドリフトが小さい (chunk 数 1 ではビット一致)。
#[test]
fn chunked_scan_conv_bit_exact_and_drift_bounded() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0500, -0.8);
    let core = cw.core();
    let n = 256usize;
    let b = batch(&p, n, 0x3032_0600, 0.5);

    // `scan_chunked_core` は内部で `forward_token_core` (Silu) を使うので、
    // 逐次ベースラインも Silu で取る (gate は出力だけに効き、状態には効かない)。
    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq_gate(&p, &core, &b, &mut st_seq, GateKind::Silu);

    // chunk 数 1 (= 逐次相当) はビット一致
    let mut st1 = GdnState::new(&p);
    let y1 = scan_chunked_core(
        &p,
        &core,
        &b.qkv,
        &b.z,
        &b.beta_raw,
        &b.alpha,
        &mut st1,
        1,
        n,
    );
    assert_bit_eq(&y1, &y_seq, "chunk=1 出力");
    assert_bit_eq(&st1.conv, &st_seq.conv, "chunk=1 conv 状態");
    assert_bit_eq(&st1.ssm, &st_seq.ssm, "chunk=1 ssm 状態");

    // 複数 chunk: conv はビット一致・出力と ssm はドリフト許容内
    let (nc, cl) = chunk_plan(n, 0, 32, 16);
    let mut stc = GdnState::new(&p);
    let yc = scan_chunked_core(
        &p,
        &core,
        &b.qkv,
        &b.z,
        &b.beta_raw,
        &b.alpha,
        &mut stc,
        nc,
        cl,
    );
    assert_bit_eq(
        &stc.conv,
        &st_seq.conv,
        &format!("chunk={nc}x{cl} conv 状態"),
    );
    let vd = p.value_dim();
    let mut max_abs = 0.0f64;
    for i in 0..n * vd {
        let d = (yc[i] as f64 - y_seq[i] as f64).abs();
        max_abs = max_abs.max(d);
        let tol = 1e-4 + 1e-5 * (y_seq[i].abs() as f64);
        assert!(
            d <= tol,
            "chunk={nc}x{cl} 出力ドリフト idx {i}: {d:e} > {tol:e}"
        );
    }
    // ssm 最終状態のドリフトも有界
    let mut ssm_max = 0.0f64;
    for i in 0..p.ssm_state_len() {
        let d = (stc.ssm[i] as f64 - st_seq.ssm[i] as f64).abs();
        ssm_max = ssm_max.max(d);
        let tol = 1e-4 + 1e-5 * (st_seq.ssm[i].abs() as f64);
        assert!(
            d <= tol,
            "chunk={nc}x{cl} ssm ドリフト idx {i}: {d:e} > {tol:e}"
        );
    }
    assert!(max_abs.is_finite() && ssm_max.is_finite());
}

// ===========================================================================
// 4. reset / スナップショット (系列切替の隔離)
// ===========================================================================

/// 長い系列を回した後の reset は新規構築とビット一致し、続く系列の出力も
/// 新規状態からの出力とビット一致する。
#[test]
fn reset_matches_fresh_bitexact() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0700, -0.7);
    let core = cw.core();
    let warm = batch(&p, 60, 0x3032_0800, 0.8);
    let seq = batch(&p, 25, 0x3032_0900, 0.6);

    let mut st = GdnState::new(&p);
    let _ = run_seq(&p, &core, &warm, &mut st);
    st.reset();
    let fresh = GdnState::new(&p);
    assert_bit_eq(&st.conv, &fresh.conv, "reset 後の conv");
    assert_bit_eq(&st.ssm, &fresh.ssm, "reset 後の ssm");

    let y_after_reset = run_seq(&p, &core, &seq, &mut st);
    let mut st2 = GdnState::new(&p);
    let y_fresh = run_seq(&p, &core, &seq, &mut st2);
    assert_bit_eq(&y_after_reset, &y_fresh, "reset 後の系列出力");
    assert_bit_eq(&st.conv, &st2.conv, "reset 後系列の conv");
    assert_bit_eq(&st.ssm, &st2.ssm, "reset 後系列の ssm");
}

/// NaN/Inf で汚染された状態も reset で完全に 0 に戻り、以降の出力は新規と
/// ビット一致する (系列切替で壊れた状態を残さない)。
#[test]
fn reset_clears_poisoned_state() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0a00, -0.7);
    let core = cw.core();
    let mut st = GdnState::new(&p);
    // 汚染: conv は NaN と Inf、ssm は Inf/-Inf/NaN を混在
    for (i, v) in st.conv.iter_mut().enumerate() {
        *v = match i % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
    }
    for (i, v) in st.ssm.iter_mut().enumerate() {
        *v = match i % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
    }
    st.reset();
    assert!(
        st.conv.iter().all(|&v| v == 0.0 && !v.is_sign_negative()),
        "conv に残留"
    );
    assert!(
        st.ssm.iter().all(|&v| v == 0.0 && !v.is_sign_negative()),
        "ssm に残留"
    );

    // 以降の系列が新規状態と一致する (NaN が伝播しない)
    let seq = batch(&p, 20, 0x3032_0b00, 0.6);
    let y1 = run_seq(&p, &core, &seq, &mut st);
    let mut fresh = GdnState::new(&p);
    let y2 = run_seq(&p, &core, &seq, &mut fresh);
    assert!(y1.iter().all(|v| v.is_finite()), "reset 後も出力に非有限");
    assert_bit_eq(&y1, &y2, "汚染 reset 後の出力");
}

/// 状態の clone (スナップショット) は独立で、復元すると同じ続きをビット再現する。
/// 元の状態を進めても clone は影響を受けない (系列の隔離)。
#[test]
fn snapshot_restore_reproduces_continuation() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_0c00, -0.8);
    let core = cw.core();
    let prefix = batch(&p, 30, 0x3032_0d00, 0.7);
    let suffix = batch(&p, 22, 0x3032_0e00, 0.6);

    let mut st = GdnState::new(&p);
    let _ = run_seq(&p, &core, &prefix, &mut st);

    // スナップショット (系列切替の take に相当)
    let snap = st.clone();

    // 元の状態で suffix を回す (系列 A)
    let y_a = run_seq(&p, &core, &suffix, &mut st);

    // スナップショットから復元して suffix を回す (系列 B)
    let mut restored = snap.clone();
    let y_b = run_seq(&p, &core, &suffix, &mut restored);

    // A と B は同じ続きなのでビット一致
    assert_bit_eq(&y_a, &y_b, "スナップショット復元の続き");
    assert_bit_eq(&st.conv, &restored.conv, "復元後の conv");
    assert_bit_eq(&st.ssm, &restored.ssm, "復元後の ssm");

    // clone の独立性: 元をさらに進めても clone (未使用の別コピー) は変わらない
    let untouched = snap.clone();
    let mut st2 = st.clone();
    let extra = batch(&p, 5, 0x3032_0f00, 0.5);
    let _ = run_seq(&p, &core, &extra, &mut st2);
    assert_bit_eq(&untouched.conv, &snap.conv, "clone の conv が汚染された");
    assert_bit_eq(&untouched.ssm, &snap.ssm, "clone の ssm が汚染された");
}

/// 2 つの状態を交互に進めても、それぞれ単独で回した結果とビット一致する
/// (状態が共有・干渉しない)。
#[test]
fn interleaved_states_are_isolated() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_1000, -0.75);
    let core = cw.core();
    let ba = batch(&p, 24, 0x3032_1100, 0.7);
    let bb = batch(&p, 24, 0x3032_1200, 0.9);

    // 単独実行
    let mut sa = GdnState::new(&p);
    let ya_solo = run_seq(&p, &core, &ba, &mut sa);
    let mut sb = GdnState::new(&p);
    let yb_solo = run_seq(&p, &core, &bb, &mut sb);

    // 交互実行 (1 トークンずつ A, B を交互)
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut ia = GdnState::new(&p);
    let mut ib = GdnState::new(&p);
    let mut ya = Vec::new();
    let mut yb = Vec::new();
    for t in 0..ba.nt {
        let y = forward_token_core_gate(
            &p,
            &core,
            &ba.qkv[t * cd..(t + 1) * cd],
            &ba.z[t * vd..(t + 1) * vd],
            &ba.beta_raw[t * nv..(t + 1) * nv],
            &ba.alpha[t * nv..(t + 1) * nv],
            &mut ia,
            GateKind::Sigmoid,
        );
        ya.extend_from_slice(&y);
        let y = forward_token_core_gate(
            &p,
            &core,
            &bb.qkv[t * cd..(t + 1) * cd],
            &bb.z[t * vd..(t + 1) * vd],
            &bb.beta_raw[t * nv..(t + 1) * nv],
            &bb.alpha[t * nv..(t + 1) * nv],
            &mut ib,
            GateKind::Sigmoid,
        );
        yb.extend_from_slice(&y);
    }
    assert_bit_eq(&ya, &ya_solo, "交互 A の出力");
    assert_bit_eq(&yb, &yb_solo, "交互 B の出力");
    assert_bit_eq(&ia.conv, &sa.conv, "交互 A の conv");
    assert_bit_eq(&ia.ssm, &sa.ssm, "交互 A の ssm");
    assert_bit_eq(&ib.conv, &sb.conv, "交互 B の conv");
    assert_bit_eq(&ib.ssm, &sb.ssm, "交互 B の ssm");
}

// ===========================================================================
// 5. 逐次経路の並列版 vs 旧実装 (ビット一致)
// ===========================================================================

/// 既定 (並列) と旧実装 (`_ref`) がビット一致し、状態も一致する。
#[test]
fn par_and_ref_bit_exact_after_decay_and_ring() {
    let p = params(4);
    let cw = cw_for(&p, 0x3032_1300, -1.0);
    let core = cw.core();
    let b = batch(&p, 50, 0x3032_1400, 0.7);
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;

    let mut st_par = GdnState::new(&p);
    let mut st_ref = GdnState::new(&p);
    let mut y_par = Vec::new();
    let mut y_ref = Vec::new();
    for t in 0..b.nt {
        let yp = forward_token_core_gate(
            &p,
            &core,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            &mut st_par,
            GateKind::Sigmoid,
        );
        let yr = forward_token_core_gate_ref(
            &p,
            &core,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            &mut st_ref,
            GateKind::Sigmoid,
        );
        y_par.extend_from_slice(&yp);
        y_ref.extend_from_slice(&yr);
    }
    assert_bit_eq(&y_par, &y_ref, "par vs ref 出力");
    assert_bit_eq(&st_par.conv, &st_ref.conv, "par vs ref conv");
    assert_bit_eq(&st_par.ssm, &st_ref.ssm, "par vs ref ssm");
}
