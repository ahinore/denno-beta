//! P2637: `denno_engine::gdn` の長系列 (1,024 トークン) における
//! 「1 トークン逐次 (recurrent)」と「複数トークン chunked (scan_chunked_core)」の
//! 数値ドリフト監査、零入力での状態減衰、極端な `ssm_a` / `ssm_dt` / `alpha` の
//! 有限性を固定する CPU 専用テスト (合成小次元・外部ファイルなし)。
//!
//! 監査結果 (release, 2026-11-28, dev3 実測):
//! - 1,024 ステップで逐次 vs chunked の差は |y| で最大 1.6e-7 (相対 3e-7)、
//!   状態 |S| で 6e-8。n=256 / 512 / 1,024 でほぼ同じ値 = **系列長に対して
//!   増幅しない** (chunk 数 16 / 64 でも同じ)。したがって上限は標準の
//!   1e-4 ではなく 1e-5 (絶対) + 1e-5 (相対) で固定する。
//! - 零入力では conv ウィンドウが流れ切った (d_conv-1 トークン後) 時点で
//!   q=k=v=0 になり、出力は厳密に 0。状態は `S *= exp(g)` だけで減衰する。
//!   注意: 最小の非正規化数 (1.4e-45) まで落ちると丸めでそこに留まり、
//!   厳密な 0 にはならない (1e6 ステップ回しても同じ値)。数値的には無害なので
//!   「正規化数の下限未満」を不変条件にして 0 を要求しない。
//! - `exp(g) == 1` (ssm_a == 0 または alpha+dt が softplus で 0 に落ちる) の
//!   零入力では状態がビット一致で保存される (減衰が掛からない)。
//! - 極端な値 (ssm_a = -1e-30 / -3e38、dt = ±1e30 / ±1e38、alpha = ±1e30 /
//!   25) でも NaN/Inf を出さず、chunked が逐次と一致する。
//! - 実形状 (qwen4exp: nv=48 / nk=16 / dk=dv=128) の 1,024 トークンでも
//!   ドリフトは 8.9e-8 (相対 2e-7)。

use denno_engine::gdn::{
    forward_token_core, scan_chunked_core, GdnCore, GdnParams, GdnState, GdnWeights,
};

// ---- 決定的な合成データ ------------------------------------------------------

fn lcg_f32(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*s >> 8) & 0xffff) as f32) / 65535.0 - 0.5
}

fn vec_lcg(n: usize, s: &mut u32) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(s)).collect()
}

/// 小型パラメータ (dk/dv と head 数を変えてタイル repeat 規約も通す)。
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

/// `ssm_a` を全ヘッド共通の `a - 0.1*h` にした重み (減衰の強さを引数で振る)。
fn weights_with_decay(p: &GdnParams, seed: u32, a: f32) -> GdnWeights {
    let mut s = seed;
    GdnWeights {
        w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
        w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
        w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
        conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
        ssm_a: (0..p.n_v_heads).map(|h| a - 0.1 * h as f32).collect(),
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

/// 投影済み入力一式 (qkv / z / beta_raw / alpha)。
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

fn zero_batch(p: &GdnParams, nt: usize) -> Batch {
    Batch {
        qkv: vec![0.0; nt * p.conv_dim()],
        z: vec![0.0; nt * p.value_dim()],
        beta_raw: vec![0.0; nt * p.n_v_heads],
        alpha: vec![0.0; nt * p.n_v_heads],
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

/// 逐次 AR (1 トークンずつ)。戻り値は out_w 投影前の y [n × value_dim]。
fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, b: &Batch, st: &mut GdnState) -> Vec<f32> {
    let cd = p.conv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(b.nt * vd);
    for t in 0..b.nt {
        y.extend_from_slice(&forward_token_core(
            p,
            cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            st,
        ));
    }
    y
}

/// 長さ n を chunk 長 c で割る (scan_chunked_core は一様 chunk 前提)。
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

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

/// 長系列ドリフトの上限 (絶対 1e-5 + 相対 1e-5)。
/// 実測は 1.6e-7 / 相対 3e-7 なので約 30 倍の余裕がある。
fn assert_close_tight(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 長さ不一致");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let tol = 1e-5 + 1e-5 * y.abs();
        assert!(
            (x - y).abs() <= tol,
            "{what}[{i}]: {x} vs {y} (diff {:.3e}, tol {tol:.3e})",
            (x - y).abs()
        );
    }
}

fn assert_finite(v: &[f32], what: &str) {
    for (i, x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] が有限でない: {x}");
    }
}

// ---- 1. 1,024 ステップの逐次 vs chunked (ドリフトが伸びない) -----------------

#[test]
fn recurrent_vs_chunked_1024_steps_drift_is_flat() {
    let p = params(2, 3, 8, 8, 4, 8);
    let n = 1024usize;
    let vd = p.value_dim();

    for a in [-0.02f32, -0.2, -0.7, -2.0] {
        let w = weights_with_decay(&p, 0x2637_0000, a);
        let cw = core(&w);
        for scale in [0.5f32, 2.0] {
            let b = batch(&p, n, 0x1111, scale);
            let mut st_seq = GdnState::new(&p);
            let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
            assert_finite(&y_seq, "逐次 y");
            assert_finite(&st_seq.ssm, "逐次 ssm");

            for cl in [16usize, 64] {
                let (nc, cl) = chunk_for(n, cl);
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
                assert_eq!(y_ch.len(), n * vd);
                assert_finite(&y_ch, "chunked y");
                assert_finite(&st_ch.ssm, "chunked ssm");
                assert_close_tight(
                    &y_ch,
                    &y_seq,
                    &format!("1024 ステップ y (a={a}, scale={scale}, c={cl})"),
                );
                assert_close_tight(
                    &st_ch.ssm,
                    &st_seq.ssm,
                    &format!("1024 ステップ ssm (a={a}, scale={scale}, c={cl})"),
                );
                // conv 状態は入力の末尾 d_conv-1 本だけの関数なのでビット一致する。
                assert_eq!(
                    bits(&st_ch.conv),
                    bits(&st_seq.conv),
                    "conv 状態が chunk 長 {cl} で不一致 (a={a})"
                );

                // 各 1/4 区間でも同じ上限に収まる = 誤差が後半に蓄積していない。
                let q = n / 4;
                for i in 0..4 {
                    let lo = i * q * vd;
                    let hi = (i + 1) * q * vd;
                    let d = max_abs_diff(&y_ch[lo..hi], &y_seq[lo..hi]);
                    assert!(
                        d <= 1e-5 + 1e-5 * max_abs(&y_seq[lo..hi]),
                        "区間 {i} のドリフト {d:.3e} が上限超過 (a={a}, scale={scale}, c={cl})"
                    );
                }
            }
        }
    }
}

/// 系列長を 256 → 1,024 に伸ばしてもドリフトが増幅しないこと。
#[test]
fn drift_does_not_grow_with_sequence_length() {
    let p = params(2, 3, 8, 8, 4, 8);
    let vd = p.value_dim();
    let n_max = 1024usize;
    let w = weights_with_decay(&p, 0x2637_0100, -0.2);
    let cw = core(&w);
    let b = batch(&p, n_max, 0x2222, 0.5);

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

    let drift = |n: usize| -> f32 {
        let (nc, cl) = chunk_for(n, 16);
        let mut st = GdnState::new(&p);
        let y = scan_chunked_core(
            &p,
            &cw,
            &b.qkv[..n * p.conv_dim()],
            &b.z[..n * vd],
            &b.beta_raw[..n * p.n_v_heads],
            &b.alpha[..n * p.n_v_heads],
            &mut st,
            nc,
            cl,
        );
        max_abs_diff(&y, &y_seq[..n * vd])
    };

    let d256 = drift(256);
    let d512 = drift(512);
    let d1024 = drift(1024);
    // 実測: 1.2e-7 / 1.2e-7 / 1.2e-7 (a=-0.2)。増幅の余地を 2 倍 + 1e-7 に抑える。
    assert!(
        d1024 <= 2.0 * d256 + 1e-7,
        "系列長でドリフトが増幅した: n=256 {d256:.3e} -> n=1024 {d1024:.3e}"
    );
    assert!(
        d1024 <= 2.0 * d512 + 1e-7,
        "系列長でドリフトが増幅した: n=512 {d512:.3e} -> n=1024 {d1024:.3e}"
    );
    assert!(
        d1024 <= 1e-5,
        "1,024 ステップのドリフト {d1024:.3e} が上限超過"
    );
}

// ---- 2. 分割 prefill (16 回の連続呼び出し) と 1 回の逐次 --------------------

#[test]
fn incremental_chunked_prefill_1024_matches_single_shot() {
    let p = params(2, 3, 8, 8, 4, 8);
    let (cd, vd, nv) = (p.conv_dim(), p.value_dim(), p.n_v_heads);
    let n = 1024usize;
    let w = weights_with_decay(&p, 0x2637_0200, -0.3);
    let cw = core(&w);
    let b = batch(&p, n, 0x3333, 0.5);

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

    // 64 トークンずつ 16 回 (各回 4 chunk × 16 トークン) に分けて呼ぶ。
    let mut st_inc = GdnState::new(&p);
    let mut y_inc = Vec::with_capacity(n * vd);
    for seg in 0..16 {
        let lo = seg * 64;
        let hi = lo + 64;
        let part = scan_chunked_core(
            &p,
            &cw,
            &b.qkv[lo * cd..hi * cd],
            &b.z[lo * vd..hi * vd],
            &b.beta_raw[lo * nv..hi * nv],
            &b.alpha[lo * nv..hi * nv],
            &mut st_inc,
            4,
            16,
        );
        assert_eq!(part.len(), (hi - lo) * vd);
        y_inc.extend_from_slice(&part);
    }
    assert_close_tight(&y_inc, &y_seq, "分割 prefill 16x64 の y");
    assert_close_tight(&st_inc.ssm, &st_seq.ssm, "分割 prefill 16x64 の ssm");
    assert_eq!(bits(&st_inc.conv), bits(&st_seq.conv));

    // 1 回で 1,024 を流した場合とも一致する。
    let mut st_one = GdnState::new(&p);
    let y_one = scan_chunked_core(
        &p,
        &cw,
        &b.qkv,
        &b.z,
        &b.beta_raw,
        &b.alpha,
        &mut st_one,
        16,
        64,
    );
    assert_close_tight(&y_one, &y_inc, "一括 chunked と分割 chunked の y");
    assert_close_tight(
        &st_one.ssm,
        &st_inc.ssm,
        "一括 chunked と分割 chunked の ssm",
    );
}

// ---- 3. chunked prefill 1,024 + 逐次 decode 256 -----------------------------

#[test]
fn prefill_1024_then_decode_256_matches_full_recurrence() {
    let p = params(2, 3, 8, 8, 4, 8);
    let (cd, vd, nv) = (p.conv_dim(), p.value_dim(), p.n_v_heads);
    let n_pre = 1024usize;
    let n_dec = 256usize;
    let w = weights_with_decay(&p, 0x2637_0300, -0.3);
    let cw = core(&w);
    let b = batch(&p, n_pre + n_dec, 0x4444, 0.5);

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &b, &mut st_seq);

    let mut st = GdnState::new(&p);
    let mut y = scan_chunked_core(
        &p,
        &cw,
        &b.qkv[..n_pre * cd],
        &b.z[..n_pre * vd],
        &b.beta_raw[..n_pre * nv],
        &b.alpha[..n_pre * nv],
        &mut st,
        16,
        64,
    );
    for t in n_pre..(n_pre + n_dec) {
        y.extend_from_slice(&forward_token_core(
            &p,
            &cw,
            &b.qkv[t * cd..(t + 1) * cd],
            &b.z[t * vd..(t + 1) * vd],
            &b.beta_raw[t * nv..(t + 1) * nv],
            &b.alpha[t * nv..(t + 1) * nv],
            &mut st,
        ));
    }
    assert_eq!(y.len(), (n_pre + n_dec) * vd);
    assert_close_tight(&y, &y_seq, "prefill 1024 + decode 256 の y");
    assert_close_tight(&st.ssm, &st_seq.ssm, "prefill 1024 + decode 256 の ssm");
    assert_eq!(bits(&st.conv), bits(&st_seq.conv));
}

// ---- 4. 零入力での状態減衰 (1,024 ステップ) --------------------------------

#[test]
fn zero_input_decays_state_to_subnormal_floor() {
    let p = params(2, 3, 8, 8, 4, 8);
    let n = 1024usize;
    let cs = p.d_conv - 1;
    let w = weights_with_decay(&p, 0x2637_0400, -0.7);
    let cw = core(&w);
    let zero = zero_batch(&p, n);

    // 非零の初期状態 (conv と SSM の両方)。
    let st0 = state_seed(&p, 0x5555);
    let mut st = st0.clone();

    // 先頭 d_conv-1 トークンは conv 初期状態が効く (q/k/v が非零) ので、
    // デルタ則の更新で状態が動く = この経路が生きている証拠になる。
    // 出力 y は零入力だと z=0 → g(z)=silu(0)=0 で常に厳密 0 になるため、
    // 出力の非零では分岐の発火を確かめられない。
    let mut y_head = Vec::new();
    for t in 0..cs {
        y_head.extend_from_slice(&forward_token_core(
            &p,
            &cw,
            &zero.qkv[t * p.conv_dim()..(t + 1) * p.conv_dim()],
            &zero.z[t * p.value_dim()..(t + 1) * p.value_dim()],
            &zero.beta_raw[t * p.n_v_heads..(t + 1) * p.n_v_heads],
            &zero.alpha[t * p.n_v_heads..(t + 1) * p.n_v_heads],
            &mut st,
        ));
    }
    assert!(
        bits(&st.ssm) != bits(&st0.ssm),
        "conv 初期状態があるのに状態が動いていない (テストが空回りしている)"
    );
    assert!(
        y_head.iter().all(|&v| v == 0.0),
        "零入力なのに出力が厳密な 0 でない (ゲート z=0 で 0 になる契約)"
    );

    // 以降は conv 出力が厳密に 0 → q=k=v=0 → 出力は厳密に 0、状態は eg 倍のみ。
    let mut prev = norm(&st.ssm);
    let mut y_rest = Vec::new();
    for t in cs..n {
        y_rest.extend_from_slice(&forward_token_core(
            &p,
            &cw,
            &zero.qkv[t * p.conv_dim()..(t + 1) * p.conv_dim()],
            &zero.z[t * p.value_dim()..(t + 1) * p.value_dim()],
            &zero.beta_raw[t * p.n_v_heads..(t + 1) * p.n_v_heads],
            &zero.alpha[t * p.n_v_heads..(t + 1) * p.n_v_heads],
            &mut st,
        ));
        let cur = norm(&st.ssm);
        assert!(
            cur <= prev,
            "零入力で状態ノルムが増えた (t={t}): {prev:.6e} -> {cur:.6e}"
        );
        prev = cur;
    }
    assert!(
        y_rest.iter().all(|&v| v == 0.0),
        "conv が流れ切った後の零入力出力が厳密な 0 でない"
    );
    assert_finite(&st.ssm, "零入力減衰 ssm");
    assert!(
        st.conv.iter().all(|&v| v == 0.0),
        "零入力なのに conv 状態が非零"
    );
    // 実測: 全要素が最小の非正規化数 (1.4e-45) まで落ちてそこに留まる。
    // 厳密な 0 は要求せず「正規化数の下限未満」を固定する。
    assert!(
        max_abs(&st.ssm) < f32::MIN_POSITIVE,
        "零入力 1,024 ステップ後の状態が正規化数の範囲に残っている: {:.3e}",
        max_abs(&st.ssm)
    );

    // chunked も同じ性質 (零入力なら出力は全トークン厳密 0・状態は減衰のみ)。
    let mut st_ch = st0.clone();
    let y_ch = scan_chunked_core(
        &p,
        &cw,
        &zero.qkv,
        &zero.z,
        &zero.beta_raw,
        &zero.alpha,
        &mut st_ch,
        16,
        64,
    );
    assert!(
        y_ch.iter().all(|&v| v == 0.0),
        "chunked の零入力出力が厳密な 0 でない"
    );
    assert_finite(&st_ch.ssm, "chunked 零入力 ssm");
    assert!(
        max_abs(&st_ch.ssm) < f32::MIN_POSITIVE,
        "chunked 零入力 1,024 ステップ後の状態が正規化数の範囲に残っている: {:.3e}",
        max_abs(&st_ch.ssm)
    );
}

/// `exp(g) == 1` (減衰なし) の零入力では状態がビット一致で保存される。
#[test]
fn zero_decay_zero_input_preserves_state_bitexact() {
    let p = params(2, 3, 8, 8, 4, 8);
    let n = 1024usize;
    let zero = zero_batch(&p, n);

    // (a) ssm_a == 0 → g == 0 → eg == 1。
    // conv 状態は 0 にする: 非零だと先頭 d_conv-1 トークンで k/v が非零になり、
    // eg == 1 でもデルタ則の更新で状態が動いてしまう。
    let mut w = weights_with_decay(&p, 0x2637_0500, -0.7);
    for x in w.ssm_a.iter_mut() {
        *x = 0.0;
    }
    let cw = core(&w);
    let mut st0 = state_seed(&p, 0x6666);
    st0.conv.iter_mut().for_each(|v| *v = 0.0);
    let mut st = st0.clone();
    let y = run_seq(&p, &cw, &zero, &mut st);
    assert_eq!(bits(&st.ssm), bits(&st0.ssm), "ssm_a=0 で状態が変わった");
    assert!(y.iter().all(|&v| v == 0.0));

    // (b) alpha が softplus で 0 に落ちる (alpha+dt <= -1e30) → g == -0.0 → eg == 1。
    let w2 = weights_with_decay(&p, 0x2637_0501, -0.7);
    let cw2 = core(&w2);
    let mut b = zero_batch(&p, n);
    for x in b.alpha.iter_mut() {
        *x = -1e30;
    }
    let mut st2 = st0.clone();
    let y2 = run_seq(&p, &cw2, &b, &mut st2);
    assert_eq!(
        bits(&st2.ssm),
        bits(&st0.ssm),
        "alpha=-1e30 (softplus=0) で状態が変わった"
    );
    assert!(y2.iter().all(|&v| v == 0.0));

    // 同じ状態を chunked に通しても保存される。
    let mut st3 = st0.clone();
    let y3 = scan_chunked_core(
        &p,
        &cw,
        &zero.qkv,
        &zero.z,
        &zero.beta_raw,
        &zero.alpha,
        &mut st3,
        16,
        64,
    );
    assert_eq!(bits(&st3.ssm), bits(&st0.ssm), "chunked で状態が変わった");
    assert!(y3.iter().all(|&v| v == 0.0));
}

// ---- 5. 極端な ssm_a / ssm_dt / alpha (1,024 ステップ) ----------------------

#[test]
fn extreme_decay_params_1024_steps_are_finite_and_equivalent() {
    let p = params(2, 3, 8, 8, 4, 8);
    let n = 1024usize;
    // ssm_a: ほぼ 0 / 通常 / f32 の下限近くまで負 (g = -inf → eg = 0)
    let decay = [-1e-30f32, -0.7, -3e38];
    // ssm_dt: softplus の x>20 分岐の両側と f32 の上下限
    let dts = [1e30f32, -1e30, 1e38, -1e38];
    // alpha: 分岐の上側 (x>20 で x をそのまま返す) と下側 (exp が 0 に落ちる)
    let alphas = [25.0f32, 1e30, -1e30];

    for (di, &a) in decay.iter().enumerate() {
        for (ti, &dt) in dts.iter().enumerate() {
            let mut w = weights_with_decay(&p, 0x2637_0600 + (di * 10 + ti) as u32, a);
            for x in w.ssm_dt.iter_mut() {
                *x = dt;
            }
            let cw = core(&w);
            for (pi, &av) in alphas.iter().enumerate() {
                let mut b = batch(&p, n, 0x7777 + pi as u32, 0.5);
                for x in b.alpha.iter_mut() {
                    *x = av;
                }
                let mut st_seq = GdnState::new(&p);
                let y_seq = run_seq(&p, &cw, &b, &mut st_seq);
                assert_finite(
                    &y_seq,
                    &format!("極端値 逐次 y (a={a}, dt={dt}, alpha={av})"),
                );
                assert_finite(
                    &st_seq.ssm,
                    &format!("極端値 逐次 ssm (a={a}, dt={dt}, alpha={av})"),
                );

                let mut st_ch = GdnState::new(&p);
                let y_ch = scan_chunked_core(
                    &p,
                    &cw,
                    &b.qkv,
                    &b.z,
                    &b.beta_raw,
                    &b.alpha,
                    &mut st_ch,
                    16,
                    64,
                );
                assert_finite(
                    &y_ch,
                    &format!("極端値 chunked y (a={a}, dt={dt}, alpha={av})"),
                );
                assert_finite(
                    &st_ch.ssm,
                    &format!("極端値 chunked ssm (a={a}, dt={dt}, alpha={av})"),
                );
                assert_close_tight(
                    &y_ch,
                    &y_seq,
                    &format!("極端値 chunked vs 逐次 y (a={a}, dt={dt}, alpha={av})"),
                );
                assert_close_tight(
                    &st_ch.ssm,
                    &st_seq.ssm,
                    &format!("極端値 chunked vs 逐次 ssm (a={a}, dt={dt}, alpha={av})"),
                );
                assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv));
            }
        }
    }
}

// ---- 6. 実形状 (qwen4exp: nv=48 / nk=16 / dk=dv=128) の 1,024 ステップ ------

#[test]
fn real_shape_1024_steps_matches_recurrent() {
    let p = GdnParams::qwen4exp();
    let n = 1024usize;
    let (cd, vd, nv) = (p.conv_dim(), p.value_dim(), p.n_v_heads);
    let mut s = 0x2637_7000u32;
    let qkv: Vec<f32> = vec_lcg(n * cd, &mut s)
        .into_iter()
        .map(|v| v * 0.5)
        .collect();
    let z: Vec<f32> = vec_lcg(n * vd, &mut s)
        .into_iter()
        .map(|v| v * 0.5)
        .collect();
    let beta_raw = vec_lcg(n * nv, &mut s);
    let alpha = vec_lcg(n * nv, &mut s);
    let conv1d = vec_lcg(cd * p.d_conv, &mut s);
    // 実モデルに近い減衰 (全ヘッドが弱い減衰)。
    let ssm_a: Vec<f32> = (0..nv).map(|h| -0.15 - 0.01 * h as f32).collect();
    let ssm_dt: Vec<f32> = (0..nv).map(|h| 0.02 * h as f32).collect();
    let ssm_norm: Vec<f32> = (0..p.head_v_dim).map(|i| 0.9 + 0.0001 * i as f32).collect();
    let cw = GdnCore {
        conv1d: &conv1d,
        ssm_a: &ssm_a,
        ssm_dt: &ssm_dt,
        ssm_norm: &ssm_norm,
    };

    let mut st_seq = GdnState::new(&p);
    let mut y_seq = Vec::with_capacity(n * vd);
    for t in 0..n {
        y_seq.extend_from_slice(&forward_token_core(
            &p,
            &cw,
            &qkv[t * cd..(t + 1) * cd],
            &z[t * vd..(t + 1) * vd],
            &beta_raw[t * nv..(t + 1) * nv],
            &alpha[t * nv..(t + 1) * nv],
            &mut st_seq,
        ));
    }
    let mut st_ch = GdnState::new(&p);
    let y_ch = scan_chunked_core(&p, &cw, &qkv, &z, &beta_raw, &alpha, &mut st_ch, 16, 64);
    assert_finite(&y_seq, "実形状 逐次 y");
    assert_finite(&y_ch, "実形状 chunked y");
    assert_close_tight(&y_ch, &y_seq, "実形状 1024 ステップ y");
    assert_close_tight(&st_ch.ssm, &st_seq.ssm, "実形状 1024 ステップ ssm");
    assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv));
}
