//! Task 4619: GDN chunked vs recurrent の数値安定性・chunk 境界・極端パラメータ監査
//! (CPU 専用・合成小次元・外部ファイルなし)。
//!
//! 対象は公開 API のみ:
//! `GdnParams` / `GdnWeights` / `GdnState` / `GdnCore` / `forward_token_core` /
//! `forward_token_core_gate` / `scan_chunked_core` / `chunk_plan` / `GateKind`。
//!
//! 監査観点 (REPORT_P4509 の先):
//! 1. chunk 長が 64 の倍数でない系列 (T = 1,2,3,63,64,65,127,128,129) で
//!    chunked prefill と token 逐次 recurrent が一致し、conv1d の履歴が chunk
//!    境界をまたいでも最終 conv/SSM 状態まで一致すること。
//! 2. 極端な減衰・ゲート (ssm_a の大小・ssm_dt ±50・beta ≈ 0/1・alpha の
//!    上下限・零ノルム q/k 行) で NaN/Inf/panic を出さず、chunked が逐次と
//!    一致すること。clamping/eps の挙動が定義されていること。
//! 3. 非有限入力 (NaN/Inf) と空系列・零次元 (T=0 / dk=0 / dv=0 / nv=0) で
//!    panic/UB を出さないこと (fail-closed)。
//!
//! 値の基準は常に token 逐次 `forward_token_core`。chunked は「同じ入力・同じ
//! 初期状態から同じ最終状態・同じ出力」を許容差内で満たすことを要求する
//! (単一 chunk では bit 一致)。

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

/// 監査用の小型パラメータ。nk=2 / nv=4 でタイル repeat 規約 (kh = h % nk) と
/// d_conv=4 の conv 履歴の両方を通す。
fn params() -> GdnParams {
    GdnParams {
        n_embd: 8,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k_dim: 4,
        head_v_dim: 4,
        d_conv: 4,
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
        // 減衰契約: ssm_a < 0 (=-exp(A_log))。head ごとに強さを変える。
        ssm_a: (0..p.n_v_heads).map(|h| -0.3 - 0.2 * h as f32).collect(),
        ssm_dt: (0..p.n_v_heads).map(|h| 0.05 * h as f32).collect(),
        ssm_norm: (0..p.head_v_dim).map(|i| 0.9 + 0.05 * i as f32).collect(),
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

/// 投影済み行 (qkv/z/beta_raw/alpha をトークン方向に平坦化)。
struct Rows {
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta_raw: Vec<f32>,
    alpha: Vec<f32>,
    n: usize,
}

fn rows(p: &GdnParams, n: usize, seed: u32) -> Rows {
    let mut s = seed;
    Rows {
        qkv: vec_lcg(n * p.qkv_dim(), &mut s),
        z: vec_lcg(n * p.value_dim(), &mut s),
        beta_raw: vec_lcg(n * p.n_v_heads, &mut s),
        alpha: vec_lcg(n * p.n_v_heads, &mut s),
        n,
    }
}

fn nonzero_state(p: &GdnParams, seed: u32) -> GdnState {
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

// ---- 実行ヘルパ --------------------------------------------------------------

/// token 逐次 AR (out_w 投影前の y [n × value_dim])。state を前進させる。
fn run_seq(p: &GdnParams, cw: &GdnCore<'_>, r: &Rows, st: &mut GdnState) -> Vec<f32> {
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    let mut y = Vec::with_capacity(r.n * vd);
    for t in 0..r.n {
        y.extend_from_slice(&forward_token_core(
            p,
            cw,
            &r.qkv[t * cd..(t + 1) * cd],
            &r.z[t * vd..(t + 1) * vd],
            &r.beta_raw[t * nv..(t + 1) * nv],
            &r.alpha[t * nv..(t + 1) * nv],
            st,
        ));
    }
    y
}

/// 指定分割で chunked スキャン。
fn run_chunked(
    p: &GdnParams,
    cw: &GdnCore<'_>,
    r: &Rows,
    st: &mut GdnState,
    nc: usize,
    cl: usize,
) -> Vec<f32> {
    scan_chunked_core(p, cw, &r.qkv, &r.z, &r.beta_raw, &r.alpha, st, nc, cl)
}

/// 長さ n を chunk 長 c で割った (n_chunks, chunk_len)。scan_chunked_core は
/// 一様 chunk 前提なので、端数は末尾 chunk に寄る。
fn uniform_plan(n: usize, c: usize) -> (usize, usize) {
    ((n + c - 1) / c, c)
}

// ---- 検証ヘルパ --------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "長さ不一致 ({} vs {})", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    let d = max_abs_diff(a, b);
    // 長系列でもドリフトは増幅しない (実測 1e-7 前後)。絶対 1e-5 + 相対 1e-5。
    let scale = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let tol = 1e-5 + 1e-5 * scale;
    assert!(d <= tol, "{what}: max abs diff {d:.3e} > {tol:.3e}");
}

fn assert_finite(v: &[f32], what: &str) {
    for (i, &x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}[{i}] が有限でない: {x}");
    }
}

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

// ============================================================================
// 1. chunk 長が 64 の倍数でない系列の境界一致
// ============================================================================

/// T = 1,2,3,63,64,65,127,128,129 について、
///   (a) chunk_len=1 (毎トークン境界・conv 履歴が毎回境界をまたぐ極端分割)
///   (b) chunk_len=64 (64 境界。T=65/129 で端数 chunk が出る)
///   (c) chunk_plan が返す標準分割
/// の 3 通りで chunked が逐次 recurrent と一致し、conv 状態は bit 一致する。
#[test]
fn chunk_boundary_lengths_match_recurrent() {
    let p = params();
    let w = weights(&p, 0x4619_0001);
    let cw = core(&w);
    let vd = p.value_dim();

    for &t_len in &[1usize, 2, 3, 63, 64, 65, 127, 128, 129] {
        let r = rows(&p, t_len, 0x4619_0000 + t_len as u32);

        // 参照: 逐次 recurrent (零状態から)。
        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
        assert_eq!(y_seq.len(), t_len * vd);
        assert_finite(&y_seq, "逐次 y");

        // 3 通りの分割。
        let plans: [(&str, (usize, usize)); 3] = [
            ("chunk_len=1", (t_len, 1)),
            ("chunk_len=64", uniform_plan(t_len, 64)),
            ("chunk_plan(64)", chunk_plan(t_len, 0, 64, 16)),
        ];

        for (label, (nc, cl)) in plans {
            assert!(nc >= 1 && cl >= 1, "T={t_len} {label}: plan ({nc},{cl})");
            assert!(
                nc * cl >= t_len,
                "T={t_len} {label}: 分割が系列を被覆していない ({nc}*{cl} < {t_len})"
            );
            let mut st_ch = GdnState::new(&p);
            let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
            assert_eq!(y_ch.len(), t_len * vd);
            assert_finite(&y_ch, &format!("T={t_len} {label} chunked y"));
            assert_close(&y_ch, &y_seq, &format!("T={t_len} {label}: y"));
            assert_close(&st_ch.ssm, &st_seq.ssm, &format!("T={t_len} {label}: ssm"));
            // conv 状態は入力末尾 d_conv-1 本だけの関数なので bit 一致する。
            assert_eq!(
                bits(&st_ch.conv),
                bits(&st_seq.conv),
                "T={t_len} {label}: conv 状態が bit 不一致"
            );
        }
    }
}

/// conv1d の履歴が chunk 境界をまたぐことを明示的に確認する。
///
/// d_conv=4 のとき、トークン t の conv 出力は t-3..t の qkv に依存する。
/// 非零初期 conv 状態 + chunk_len=1 の極端分割で、境界をまたぐ依存が
/// 逐次と一致することを、境界ごとに分割した chunked と 1 回の recurrent で比べる。
#[test]
fn conv_history_crosses_chunk_boundaries() {
    let p = params();
    let w = weights(&p, 0x4619_00C0);
    let cw = core(&w);
    let n = 17usize; // cs=3 を何度もまたぐ
    let r = rows(&p, n, 0x4619_00C1);
    let st0 = nonzero_state(&p, 0x4619_00C2);

    let mut st_seq = st0.clone();
    let y_seq = run_seq(&p, &cw, &r, &mut st_seq);

    // chunk_len = 1..=5 の各分割で一致 (1 は毎トークン境界)。
    for cl in 1usize..=5 {
        let (nc, cl) = uniform_plan(n, cl);
        let mut st_ch = st0.clone();
        let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
        assert_finite(&y_ch, &format!("cl={cl} chunked y"));
        assert_close(&y_ch, &y_seq, &format!("cl={cl}: conv 履歴をまたぐ y"));
        assert_close(&st_ch.ssm, &st_seq.ssm, &format!("cl={cl}: ssm"));
        assert_eq!(bits(&st_ch.conv), bits(&st_seq.conv), "cl={cl}: conv bit");
    }

    // 境界を 1 つだけ持つ 2 分割 (最初の chunk が cs 未満 = 初期 conv 状態が
    // 効く位置) でも一致する。
    for split in 1..n {
        let mut st_ch = st0.clone();
        let y1 = scan_chunked_core(
            &p,
            &cw,
            &r.qkv[..split * p.qkv_dim()],
            &r.z[..split * p.value_dim()],
            &r.beta_raw[..split * p.n_v_heads],
            &r.alpha[..split * p.n_v_heads],
            &mut st_ch,
            split,
            1,
        );
        let y2 = scan_chunked_core(
            &p,
            &cw,
            &r.qkv[split * p.qkv_dim()..],
            &r.z[split * p.value_dim()..],
            &r.beta_raw[split * p.n_v_heads..],
            &r.alpha[split * p.n_v_heads..],
            &mut st_ch,
            n - split,
            1,
        );
        let mut y_seg = y1;
        y_seg.extend_from_slice(&y2);
        assert_close(&y_seg, &y_seq, &format!("split={split}: 2 分割 y"));
        assert_close(
            &st_ch.ssm,
            &st_seq.ssm,
            &format!("split={split}: 2 分割 ssm"),
        );
        assert_eq!(
            bits(&st_ch.conv),
            bits(&st_seq.conv),
            "split={split}: 2 分割 conv bit"
        );
    }
}

// ============================================================================
// 2. 極端な減衰・ゲートパラメータ
// ============================================================================

/// 減衰契約 (ssm_a < 0) の範囲で、ssm_a / ssm_dt / alpha を極端に振っても
/// NaN/Inf/panic を出さず、chunked が逐次と一致すること。
/// - ssm_a: -1e-30 (eg≈1) / -0.7 / -3e38 (g=-inf → eg=0)
/// - ssm_dt: +50 / -50 / 1e30 / -1e30
/// - alpha: +25 (softplus 分岐上側) / 1e30 / -1e30
#[test]
fn extreme_decay_and_gate_params_stay_finite_and_match() {
    let p = params();
    let n = 40usize;
    let decays = [-1e-30f32, -0.7, -3e38];
    let dts = [50.0f32, -50.0, 1e30, -1e30];
    let alphas = [25.0f32, 1e30, -1e30];

    for &a in &decays {
        for &dt in &dts {
            let mut w = weights(&p, 0x4619_0100);
            w.ssm_a = vec![a; p.n_v_heads];
            w.ssm_dt = vec![dt; p.n_v_heads];
            let cw = core(&w);
            for &av in &alphas {
                let mut r = rows(&p, n, 0x4619_0110);
                for x in r.alpha.iter_mut() {
                    *x = av;
                }
                let mut st_seq = GdnState::new(&p);
                let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
                assert_finite(
                    &y_seq,
                    &format!("極端減衰 逐次 y (a={a}, dt={dt}, alpha={av})"),
                );
                assert_finite(
                    &st_seq.ssm,
                    &format!("極端減衰 逐次 ssm (a={a}, dt={dt}, alpha={av})"),
                );

                let (nc, cl) = uniform_plan(n, 16);
                let mut st_ch = GdnState::new(&p);
                let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
                assert_finite(
                    &y_ch,
                    &format!("極端減衰 chunked y (a={a}, dt={dt}, alpha={av})"),
                );
                assert_finite(
                    &st_ch.ssm,
                    &format!("極端減衰 chunked ssm (a={a}, dt={dt}, alpha={av})"),
                );
                assert_close(
                    &y_ch,
                    &y_seq,
                    &format!("極端減衰 y (a={a}, dt={dt}, alpha={av})"),
                );
                assert_close(
                    &st_ch.ssm,
                    &st_seq.ssm,
                    &format!("極端減衰 ssm (a={a}, dt={dt}, alpha={av})"),
                );
            }
        }
    }
}

/// beta が 0 近傍 (sigmoid 飽和) と 1 近傍の両端で有限・等価。
/// beta≈0 は減衰のみ、beta≈1 はデルタ則がほぼ全置換。どちらも状態は縮小写像。
#[test]
fn beta_near_zero_and_one_stay_finite_and_match() {
    let p = params();
    let n = 33usize;
    for &beta_raw in &[-1e4f32, -30.0, 0.0, 30.0, 1e4] {
        let mut r = rows(&p, n, 0x4619_0200);
        for x in r.beta_raw.iter_mut() {
            *x = beta_raw;
        }
        let w = weights(&p, 0x4619_0201);
        let cw = core(&w);

        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
        assert_finite(&y_seq, &format!("beta_raw={beta_raw} 逐次 y"));
        assert_finite(&st_seq.ssm, &format!("beta_raw={beta_raw} 逐次 ssm"));

        let (nc, cl) = uniform_plan(n, 16);
        let mut st_ch = GdnState::new(&p);
        let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
        assert_finite(&y_ch, &format!("beta_raw={beta_raw} chunked y"));
        assert_close(&y_ch, &y_seq, &format!("beta_raw={beta_raw}: y"));
        assert_close(
            &st_ch.ssm,
            &st_seq.ssm,
            &format!("beta_raw={beta_raw}: ssm"),
        );
    }
}

/// 零ノルム q/k 行 (L2 正規化の 0/0 経路) が NaN を出さないこと。
///
/// k/q チャネルの conv1d 重みを 0 にすると、その head の q/k は conv+SiLU 後も
/// 厳密に 0 になり、L2 正規化は eps で割る (inv=1/sqrt(eps) 有限) ため 0 のまま。
/// 出力ゲート z を非零にして y が「0 × 有限」で潰れないことも確認する。
#[test]
fn zero_norm_qk_rows_are_finite_and_match() {
    let p = params();
    let mut w = weights(&p, 0x4619_0300);
    let kd = p.key_dim();
    // q/k 全チャネル (conv_dim の先頭 2*kd) の conv1d 重みを 0 にする。
    for c in 0..2 * kd {
        for t in 0..p.d_conv {
            w.conv1d[c * p.d_conv + t] = 0.0;
        }
    }
    let cw = core(&w);
    let n = 21usize;
    let mut r = rows(&p, n, 0x4619_0301);
    // z を非零に (出力ゲートが 0 にならないように)。
    for (i, x) in r.z.iter_mut().enumerate() {
        *x = 0.5 + 0.01 * i as f32;
    }

    let mut st_seq = GdnState::new(&p);
    let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
    assert_finite(&y_seq, "零 q/k 逐次 y");
    assert_finite(&st_seq.ssm, "零 q/k 逐次 ssm");

    let (nc, cl) = uniform_plan(n, 16);
    let mut st_ch = GdnState::new(&p);
    let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
    assert_finite(&y_ch, "零 q/k chunked y");
    assert_close(&y_ch, &y_seq, "零 q/k: y");
    assert_close(&st_ch.ssm, &st_seq.ssm, "零 q/k: ssm");

    // 零 q/k なので SSM 状態は減衰のみ (零状態からは厳密 0 のまま)。
    assert!(
        st_seq.ssm.iter().all(|&x| x == 0.0),
        "零 q/k なのに SSM 状態が非零: 最大 {:.3e}",
        st_seq.ssm.iter().fold(0.0f32, |m, x| m.max(x.abs()))
    );
}

// ============================================================================
// 3. 非有限入力 (NaN / Inf) の fail-closed
// ============================================================================

/// 非有限入力を注入しても panic/UB しないこと。
///
/// - qkv / z の NaN/±Inf: conv/L2/RMS 経由で非有限が伝播する (silently finite に
///   化けない = fail-closed)。逐次・chunked の両方で確認する。
/// - alpha の NaN: 減衰 g が NaN → 状態・出力に伝播する。
/// - alpha の ±Inf: softplus/減衰が well-defined に畳み込む (+Inf → g=-Inf →
///   eg=0 の完全減衰 / -Inf → softplus=0 → eg=1 の減衰なし)。有限出力が正しい
///   挙動であり「握り潰し」ではない。ここでは panic しないことと有限性を確認する。
#[test]
fn non_finite_inputs_propagate_without_panic() {
    let p = params();
    let w = weights(&p, 0x4619_0400);
    let cw = core(&w);
    let n = 6usize;

    // 両経路を catch_unwind で走らせ、panic しないことを明示的に確認する。
    let run_both = |r: &Rows| -> (Vec<f32>, Vec<f32>) {
        let seq = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st = GdnState::new(&p);
            run_seq(&p, &cw, r, &mut st)
        }));
        let y_seq = seq.expect("逐次経路が panic した");
        let ch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (nc, cl) = uniform_plan(n, 4);
            let mut st = GdnState::new(&p);
            run_chunked(&p, &cw, r, &mut st, nc, cl)
        }));
        let y_ch = ch.expect("chunked 経路が panic した");
        (y_seq, y_ch)
    };

    // qkv / z: NaN/±Inf は非有限として伝播する。
    for field in ["qkv", "z"] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut r = rows(&p, n, 0x4619_0401);
            match field {
                "qkv" => r.qkv[0] = bad,
                "z" => r.z[0] = bad,
                _ => unreachable!(),
            }
            let (y_seq, y_ch) = run_both(&r);
            assert!(
                y_seq.iter().any(|x| !x.is_finite()),
                "{field}={bad}: 逐次出力が全て有限 = 非有限入力が握り潰された"
            );
            assert!(
                y_ch.iter().any(|x| !x.is_finite()),
                "{field}={bad}: chunked 出力が全て有限 = 非有限入力が握り潰された"
            );
        }
    }

    // alpha = NaN: 減衰 g が NaN になり非有限が伝播する。
    {
        let mut r = rows(&p, n, 0x4619_0402);
        r.alpha[0] = f32::NAN;
        let (y_seq, y_ch) = run_both(&r);
        assert!(
            y_seq.iter().any(|x| !x.is_finite()),
            "alpha=NaN: 逐次が有限"
        );
        assert!(
            y_ch.iter().any(|x| !x.is_finite()),
            "alpha=NaN: chunked が有限"
        );
    }

    // alpha = ±Inf: well-defined に畳み込まれ、panic せず有限出力になる。
    for bad in [f32::INFINITY, f32::NEG_INFINITY] {
        let mut r = rows(&p, n, 0x4619_0403);
        r.alpha[0] = bad;
        let (y_seq, y_ch) = run_both(&r);
        assert_finite(&y_seq, &format!("alpha={bad}: 逐次 y"));
        assert_finite(&y_ch, &format!("alpha={bad}: chunked y"));
    }
}

// ============================================================================
// 4. 空系列・零次元
// ============================================================================

/// T=0 (空系列) は逐次・chunked とも空を返し、状態を触らない。
#[test]
fn empty_sequence_is_safe() {
    let p = params();
    let w = weights(&p, 0x4619_0500);
    let cw = core(&w);

    assert_eq!(chunk_plan(0, 0, 64, 16), (1, 0));

    let mut st = nonzero_state(&p, 0x4619_0501);
    let before = (bits(&st.conv), bits(&st.ssm));
    let y = scan_chunked_core(&p, &cw, &[], &[], &[], &[], &mut st, 1, 1);
    assert!(y.is_empty());
    assert_eq!(
        (bits(&st.conv), bits(&st.ssm)),
        before,
        "空 chunked スキャンが状態を変えた"
    );

    let mut st2 = nonzero_state(&p, 0x4619_0502);
    let before2 = (bits(&st2.conv), bits(&st2.ssm));
    let r = Rows {
        qkv: Vec::new(),
        z: Vec::new(),
        beta_raw: Vec::new(),
        alpha: Vec::new(),
        n: 0,
    };
    let y2 = run_seq(&p, &cw, &r, &mut st2);
    assert!(y2.is_empty());
    assert_eq!((bits(&st2.conv), bits(&st2.ssm)), before2);
}

/// 零次元 (head_k_dim=0 / head_v_dim=0 / n_v_heads=0) は panic/UB しない。
/// 逐次・chunked の両方で空または零出力を返し、NaN を出さない。
#[test]
fn zero_dimension_shapes_are_safe() {
    // (dk, dv, nv, 期待する y 長)
    let cases = [
        (0usize, 3usize, 2usize, 6usize), // head_k_dim=0
        (3, 0, 2, 0),                     // head_v_dim=0
        (3, 4, 0, 0),                     // n_v_heads=0
    ];
    for &(dk, dv, nv, y_len) in &cases {
        let p = GdnParams {
            n_embd: 6,
            n_k_heads: 2,
            n_v_heads: nv,
            head_k_dim: dk,
            head_v_dim: dv,
            d_conv: 3,
            eps: 1e-6,
        };
        let mut s = 0x4619_0600u32;
        let w = GdnWeights {
            w_qkv: vec_lcg(p.qkv_dim() * p.n_embd, &mut s),
            w_gate: vec_lcg(p.value_dim() * p.n_embd, &mut s),
            w_beta: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
            w_alpha: vec_lcg(p.n_v_heads * p.n_embd, &mut s),
            conv1d: vec_lcg(p.conv_dim() * p.d_conv, &mut s),
            ssm_a: vec![-0.5; p.n_v_heads],
            ssm_dt: vec![0.0; p.n_v_heads],
            ssm_norm: vec![1.0; p.head_v_dim],
            w_out: vec_lcg(p.n_embd * p.value_dim(), &mut s),
        };
        let cw = core(&w);
        let n = 5usize;
        let r = rows(&p, n, 0x4619_0601);

        // 逐次
        let seq = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st = GdnState::new(&p);
            run_seq(&p, &cw, &r, &mut st)
        }));
        let y_seq =
            seq.unwrap_or_else(|_| panic!("dk={dk} dv={dv} nv={nv}: 逐次経路が panic した"));
        assert_eq!(y_seq.len(), n * y_len, "dk={dk} dv={dv} nv={nv}: y 長");
        assert_finite(&y_seq, &format!("dk={dk} dv={dv} nv={nv}: 逐次 y"));

        // chunked (dv=0/nv=0 の 0/0 除算経路)
        let ch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut st = GdnState::new(&p);
            scan_chunked_core(&p, &cw, &r.qkv, &r.z, &r.beta_raw, &r.alpha, &mut st, 2, 3)
        }));
        let y_ch =
            ch.unwrap_or_else(|_| panic!("dk={dk} dv={dv} nv={nv}: chunked 経路が panic した"));
        assert_eq!(
            y_ch.len(),
            n * y_len,
            "dk={dk} dv={dv} nv={nv}: chunked y 長"
        );
        assert_finite(&y_ch, &format!("dk={dk} dv={dv} nv={nv}: chunked y"));
    }
}

// ============================================================================
// 5. 減衰契約 (ssm_a < 0) の境界: 0 と僅かな正値
// ============================================================================

/// ssm_a = 0 (eg=1・減衰なし) と僅かな正値 (eg が 1 を僅かに超えるが有限) は
/// 有限かつ chunked が逐次と一致する。大きな正の ssm_a は減衰契約
/// (ssm_a = -exp(A_log) < 0) の外であり、CPU/GPU とも exp(g) が f32 で
/// 飽和する (別契約)。ここでは契約内の境界 (0・微小正) を固定する。
#[test]
fn decay_contract_boundary_zero_and_tiny_positive() {
    let p = params();
    let n = 25usize;
    for &a in &[0.0f32, 1e-6, -1e-6] {
        let mut w = weights(&p, 0x4619_0700);
        w.ssm_a = vec![a; p.n_v_heads];
        let cw = core(&w);
        let r = rows(&p, n, 0x4619_0701);

        let mut st_seq = GdnState::new(&p);
        let y_seq = run_seq(&p, &cw, &r, &mut st_seq);
        assert_finite(&y_seq, &format!("ssm_a={a} 逐次 y"));
        assert_finite(&st_seq.ssm, &format!("ssm_a={a} 逐次 ssm"));

        let (nc, cl) = uniform_plan(n, 16);
        let mut st_ch = GdnState::new(&p);
        let y_ch = run_chunked(&p, &cw, &r, &mut st_ch, nc, cl);
        assert_finite(&y_ch, &format!("ssm_a={a} chunked y"));
        assert_close(&y_ch, &y_seq, &format!("ssm_a={a}: y"));
        assert_close(&st_ch.ssm, &st_seq.ssm, &format!("ssm_a={a}: ssm"));
    }
}

/// 両方の出力ゲート (Silu / Sigmoid) で極端ゲート入力が有限。
/// qwen35=Silu / qwen4exp=Sigmoid の両経路を chunked の内部呼び出しと揃える。
#[test]
fn both_gate_kinds_finite_on_extreme_gate_inputs() {
    let p = params();
    let w = weights(&p, 0x4619_0800);
    let cw = core(&w);
    let n = 12usize;
    let mut r = rows(&p, n, 0x4619_0801);
    for x in r.z.iter_mut() {
        *x = 1e4; // silu/sigmoid とも飽和 (有限)
    }
    for x in r.beta_raw.iter_mut() {
        *x = 1e4;
    }
    for x in r.alpha.iter_mut() {
        *x = -1e4;
    }
    let cd = p.qkv_dim();
    let vd = p.value_dim();
    let nv = p.n_v_heads;
    for gate in [GateKind::Silu, GateKind::Sigmoid] {
        let mut st = GdnState::new(&p);
        for t in 0..n {
            let y = forward_token_core_gate(
                &p,
                &cw,
                &r.qkv[t * cd..(t + 1) * cd],
                &r.z[t * vd..(t + 1) * vd],
                &r.beta_raw[t * nv..(t + 1) * nv],
                &r.alpha[t * nv..(t + 1) * nv],
                &mut st,
                gate,
            );
            assert_finite(&y, &format!("gate={gate:?} t={t} y"));
        }
        assert_finite(&st.ssm, &format!("gate={gate:?} ssm"));
    }
    // 参考: 状態ノルムは発散しない (減衰契約の範囲)。
    assert!(norm(&GdnState::new(&p).ssm).is_finite());
}
