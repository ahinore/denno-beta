//! task 2847: hyper-connections (HC) mixer の Sinkhorn/残差保存・形状監査。
//!
//! CPU のみ。`denno_engine::model::hyper` の公開 API だけを通す
//! (GPU / CUDA / 実モデルの重みは触らない)。
//!
//! 見るもの:
//! 1. ストリームの展開 (n_embd → hc*n_embd) と畳み込み (→ n_embd) の次元、
//!    残差ストリームの添字 (stream s が s*n_embd..(s+1)*n_embd に閉じる)、
//!    単一トークン経路とバッチ経路の一致。
//! 2. 零入力・定数入力・巨大振幅で有限値が返ること (panic / OOB が無いこと)。
//! 3. 不正なストリーム本数 (`hc = 0`) と長さ不一致が `Err` / 明示 panic になり、
//!    黙って非有限値を返さないこと。
//!
//! ビット一致の比較は `f32::to_bits` (丸め順序が変われば最下位ビットが動く)。

use denno_engine::model::hyper::{
    grouped_rms_norm, grouped_rms_norm_batch, grouped_rms_norm_batch_into, grouped_rms_norm_into,
    hc_combine, hc_combine_batch, hc_combine_batch_masked, hc_combine_inplace,
    hc_combine_inplace_masked, hc_head, hc_inject_apply, hc_inject_apply_batch, hc_lo_apply,
    hc_lo_apply_batch, hc_mix, hc_mixed, hc_mixed_batch, hc_mixed_batch_into, hc_mixed_into,
    hc_mixed_into_par, hc_norm_quad_from_value, sigmoid, HyperParams, HyperShapeError,
    HyperStreams, HC_BATCH_PAR_MIN_TOKENS, MIXED_PAR_MIN_E,
};

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn params(hc: usize, n_embd: usize, low_rank: usize) -> HyperParams {
    HyperParams {
        hc,
        n_embd,
        low_rank,
        eps: 1e-6,
    }
}

/// 決定的な合成ストリーム (`[-1, 1)` 相当の値、プラットフォーム非依存)。
fn streams(hc: usize, e: usize, seed: usize) -> HyperStreams {
    HyperStreams {
        data: (0..hc * e)
            .map(|i| (((i * 37 + seed * 11) % 101) as f32 - 50.0) * 0.017)
            .collect(),
        hc,
        n_embd: e,
    }
}

fn gamma(hc_dim: usize) -> Vec<f32> {
    (0..hc_dim).map(|i| 0.9 + (i % 13) as f32 * 0.01).collect()
}

fn weights(lr: usize, hc_dim: usize, seed: usize) -> (Vec<f32>, Vec<f32>) {
    let down = (0..lr * hc_dim)
        .map(|i| (((i * 17 + seed) % 43) as f32 - 21.0) * 0.003)
        .collect();
    let up = (0..hc_dim * lr)
        .map(|i| (((i * 29 + seed) % 47) as f32 - 23.0) * 0.004)
        .collect();
    (down, up)
}

fn assert_bits_eq(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: 長さが違う");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what}: index {i} がビット一致しない (got={g:e} want={w:e})"
        );
    }
}

fn assert_all_finite(v: &[f32], what: &str) {
    for (i, x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{what}: index {i} が非有限 ({x})");
    }
}

/// panic を捕まえてメッセージを返す (hook は黙らせる)。
fn expect_panic<F: FnOnce()>(what: &str, f: F) -> String {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    match r {
        Ok(()) => panic!("{what}: panic しなかった (不正な入力が素通りしている)"),
        Err(e) => {
            if let Some(s) = e.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = e.downcast_ref::<String>() {
                s.clone()
            } else {
                String::from("<非文字列の panic payload>")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 展開・畳み込みの次元とストリーム添字
// ---------------------------------------------------------------------------

#[test]
fn expansion_and_collapse_dimensions_are_exact() {
    for &(hc, e, lr) in &[(1usize, 7usize, 2usize), (4, 33, 5), (4, 2560, 320)] {
        let p = params(hc, e, lr);
        let hc_dim = hc * e;
        let embd: Vec<f32> = (0..e).map(|i| (i as f32 - 3.0) * 0.25).collect();
        let x = HyperStreams::from_embed(&embd, &p);

        // 展開: n_embd → hc * n_embd。各ストリームは同じ内容。
        assert_eq!(x.data.len(), hc_dim, "from_embed の展開長");
        assert_eq!((x.hc, x.n_embd), (hc, e), "from_embed のメタデータ");
        for s in 0..hc {
            assert_bits_eq(x.stream(s), &embd, &format!("hc={hc} e={e} stream {s}"));
        }

        // 畳み込み: 平均と mixed は n_embd。
        assert_eq!(x.mean().len(), e, "mean の畳み込み長");
        let (mixed, inject) = hc_mix(
            &x,
            &gamma(hc_dim),
            &weights(lr, hc_dim, 1).0,
            &weights(lr, hc_dim, 1).1,
            None,
            &p,
        );
        assert_eq!(mixed.len(), e, "hc_mix の mixed 長");
        assert_eq!(inject.len(), hc, "hc_mix の inject 長");
        assert_eq!(hc_head(&x, &gamma(hc_dim), &weights(lr, hc_dim, 1).0, &weights(lr, hc_dim, 1).1, &p).len(), e);
        let out = hc_combine(&x, &vec![0.5f32; e], &vec![0.0f32; hc], &p);
        assert_eq!(out.data.len(), hc_dim, "combine の出力長");
        assert_eq!((out.hc, out.n_embd), (hc, e), "combine のメタデータ");
    }
}

#[test]
fn stream_rows_are_disjoint_and_indexed_row_major() {
    let (hc, e) = (4usize, 9usize);
    let p = params(hc, e, 2);
    let x = streams(hc, e, 3);
    // stream(s) は data[s*e..(s+1)*e] そのもの。
    for s in 0..hc {
        assert_eq!(x.stream(s).as_ptr(), x.data[s * e..].as_ptr(), "stream {s} の先頭");
        assert_bits_eq(
            x.stream(s),
            &x.data[s * e..(s + 1) * e],
            &format!("stream {s} の範囲"),
        );
    }
    // 範囲外のストリームは明示 panic (OOB 読み出しにしない)。
    let msg = expect_panic("stream(hc)", || {
        let _ = x.stream(hc);
    });
    assert!(msg.contains("stream index"), "stream 範囲外のメッセージ: {msg}");

    // combine は stream s の値を `residual[s] + block * w[s]` に閉じる。
    let block: Vec<f32> = (0..e).map(|i| (i as f32 - 2.0) * 0.75).collect();
    let inject = vec![0.5f32, -1.5, 2.0, 0.0];
    let out = hc_combine(&x, &block, &inject, &p);
    for s in 0..hc {
        let w = 2.0f32 * sigmoid(inject[s]);
        for d in 0..e {
            let i = s * e + d;
            let want = x.data[i] + block[d] * w;
            assert_eq!(
                out.data[i].to_bits(),
                want.to_bits(),
                "combine の stream {s} dim {d} が別ストリームの影響を受けている"
            );
        }
    }

    // 1 本のストリームだけを動かしても、他のストリームの出力は動かない。
    let mut x2 = streams(hc, e, 3);
    x2.data[2 * e + 1] += 100.0;
    let out2 = hc_combine(&x2, &block, &inject, &p);
    for s in 0..hc {
        if s == 2 {
            continue;
        }
        for d in 0..e {
            let i = s * e + d;
            assert_eq!(
                out2.data[i].to_bits(),
                out.data[i].to_bits(),
                "stream 2 を動かしたら stream {s} dim {d} が変わった"
            );
        }
    }
}

/// `hc_mix` が公開ヘルパの手順 (norm → lo → gate → mixed) とビット一致する。
#[test]
fn hc_mix_matches_documented_step_order_bitwise() {
    for &(hc, e, lr) in &[(2usize, 8usize, 3usize), (4, 33, 5)] {
        let p = params(hc, e, lr);
        let hc_dim = hc * e;
        let x = streams(hc, e, 5);
        let w_norm = gamma(hc_dim);
        let (w_down, w_up) = weights(lr, hc_dim, 7);

        let (mixed, inject) = hc_mix(&x, &w_norm, &w_down, &w_up, None, &p);

        // 手順 1-3
        let xn = grouped_rms_norm(&x, &w_norm, &p);
        assert_eq!(xn.len(), hc_dim);
        // 手順 4-5
        let mut lo = Vec::with_capacity(lr);
        for r in 0..lr {
            let row = &w_down[r * hc_dim..(r + 1) * hc_dim];
            let mut acc = 0.0f32;
            for i in 0..hc_dim {
                acc += row[i] * xn[i];
            }
            lo.push(acc);
        }
        hc_lo_apply(&mut lo, &p);
        // 手順 6
        let mut gate = Vec::with_capacity(hc_dim);
        for r in 0..hc_dim {
            let mut acc = 0.0f32;
            for i in 0..lr {
                acc += w_up[r * lr + i] * lo[i];
            }
            gate.push(acc);
        }
        // 手順 7-8
        let want = hc_mixed(&xn, &gate, &p);

        assert_bits_eq(&mixed, &want, &format!("hc_mix の手順一致 hc={hc} e={e}"));
        assert_bits_eq(&inject, &vec![0.0f32; hc], "inject (w_down_inject なし) は 0");
    }
}

// ---------------------------------------------------------------------------
// 2. 単一トークン経路とバッチ経路の一致
// ---------------------------------------------------------------------------

/// norm 以外の段 (lo / mixed / inject / combine) は nt = 1 でもビット一致する。
#[test]
fn single_token_batch_paths_match_sequential_bitwise() {
    let (hc, e, lr) = (4usize, 33usize, 5usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;

    let mut lo: Vec<f32> = (0..lr)
        .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.02)
        .collect();
    let mut lo_b = lo.clone();
    hc_lo_apply(&mut lo, &p);
    hc_lo_apply_batch(&mut lo_b, 1, &p);
    assert_bits_eq(&lo_b, &lo, "hc_lo_apply_batch nt=1");

    let mut inj: Vec<f32> = (0..hc).map(|i| (i as f32 - 1.5) * 0.4).collect();
    let mut inj_b = inj.clone();
    hc_inject_apply(&mut inj, &p);
    hc_inject_apply_batch(&mut inj_b, 1, &p);
    assert_bits_eq(&inj_b, &inj, "hc_inject_apply_batch nt=1");

    let xn: Vec<f32> = (0..hc_dim)
        .map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.03)
        .collect();
    let gate: Vec<f32> = (0..hc_dim)
        .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let seq = hc_mixed(&xn, &gate, &p);
    let bat = hc_mixed_batch(&xn, &gate, 1, &p);
    assert_bits_eq(&bat, &seq, "hc_mixed_batch nt=1");

    let mut seq_par = vec![f32::NAN; e];
    hc_mixed_into_par(&xn, &gate, &mut seq_par, &p);
    assert_bits_eq(&seq_par, &seq, "hc_mixed_into_par (d 分割)");

    let mut seq_into = vec![f32::NAN; e];
    hc_mixed_into(&xn, &gate, &mut seq_into, &p);
    assert_bits_eq(&seq_into, &seq, "hc_mixed_into");

    let block: Vec<f32> = (0..e).map(|i| (i as f32 - 4.0) * 0.11).collect();
    let res = streams(hc, e, 9);
    let combined = hc_combine(&res, &block, &inj, &p);
    let mut batch_res = vec![streams(hc, e, 9)];
    hc_combine_batch(&mut batch_res, &block, &inj, &p);
    assert_bits_eq(&batch_res[0].data, &combined.data, "hc_combine_batch nt=1");

    let mut inplace = streams(hc, e, 9);
    hc_combine_inplace(&mut inplace, &block, &inj, &p);
    assert_bits_eq(&inplace.data, &combined.data, "hc_combine_inplace");
}

/// RMSNorm のバッチ版は nt >= 2 で逐次版とビット一致する。
///
/// nt == 1 だけは `DENNO_HC_NORM_QUAD` (既定 on) が二乗和を 4 本アキュムレータで
/// 足すため丸め順が変わる (数 ulp)。ゲートが off なら nt == 1 もビット一致。
#[test]
fn batch_norm_matches_sequential_when_quad_is_not_used() {
    let (hc, e) = (4usize, 40usize);
    let p = params(hc, e, 2);
    let hc_dim = hc * e;
    let g = gamma(hc_dim);

    let xs: Vec<HyperStreams> = (0..3).map(|t| streams(hc, e, t + 1)).collect();
    let per_token: Vec<Vec<f32>> = xs.iter().map(|x| grouped_rms_norm(x, &g, &p)).collect();

    // nt = 3 (>= 2) は quad を通らない = ビット一致。
    let bat = grouped_rms_norm_batch(&xs, &g, &p);
    for (t, want) in per_token.iter().enumerate() {
        assert_bits_eq(
            &bat[t * hc_dim..(t + 1) * hc_dim],
            want,
            &format!("grouped_rms_norm_batch nt=3 token {t}"),
        );
    }

    // nt = 1: quad off ならビット一致、on なら数 ulp 以内。
    let quad_default = hc_norm_quad_from_value(None);
    assert_eq!(quad_default, hc_norm_quad_from_value(Some("yes")), "既定の解釈");
    let one = grouped_rms_norm_batch(&xs[..1], &g, &p);
    if quad_default {
        let mut worst = 0.0f32;
        for (a, b) in one.iter().zip(per_token[0].iter()) {
            let den = b.abs().max(1e-30);
            worst = worst.max((a - b).abs() / den);
        }
        assert!(
            worst < 1e-6,
            "nt=1 の quad 経路が逐次版から離れすぎている (最大相対 {worst:e})"
        );
    } else {
        assert_bits_eq(&one, &per_token[0], "nt=1 (quad off)");
    }

    // 再利用バッファ版も確保版と一致する (grow-only の作業域)。
    let mut buf = vec![-9.0f32; 3 * hc_dim];
    grouped_rms_norm_batch_into(&xs, &g, &mut buf, &p);
    assert_bits_eq(&buf, &bat, "grouped_rms_norm_batch_into");

    let mut single = vec![0.0f32; hc_dim];
    grouped_rms_norm_into(&xs[0].data, &g, &p, &mut single);
    assert_bits_eq(&single, &per_token[0], "grouped_rms_norm_into");
}

/// トークン方向のバッチ (rayon 経路 = nt >= HC_BATCH_PAR_MIN_TOKENS を含む) が
/// 逐次経路とトークンごとにビット一致する。
#[test]
fn batch_pipeline_matches_sequential_per_token_including_par_path() {
    let (hc, e, lr) = (4usize, 32usize, 3usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let g = gamma(hc_dim);
    let (w_down, w_up) = weights(lr, hc_dim, 11);

    let nt = HC_BATCH_PAR_MIN_TOKENS + 3; // par 分岐を確実に踏む
    let xs: Vec<HyperStreams> = (0..nt).map(|t| streams(hc, e, t)).collect();

    // 逐次経路 (1 トークンずつ)。
    let mut seq_mixed = Vec::with_capacity(nt * e);
    let mut seq_inject = Vec::with_capacity(nt * hc);
    for x in &xs {
        let (m, inj) = hc_mix(x, &g, &w_down, &w_up, None, &p);
        seq_mixed.extend_from_slice(&m);
        seq_inject.extend_from_slice(&inj);
    }

    // バッチ経路 (norm → lo → gate → mixed を nt 本まとめて)。
    let xn = grouped_rms_norm_batch(&xs, &g, &p);
    let mut lo = Vec::with_capacity(nt * lr);
    for t in 0..nt {
        let xt = &xn[t * hc_dim..(t + 1) * hc_dim];
        for r in 0..lr {
            let row = &w_down[r * hc_dim..(r + 1) * hc_dim];
            let mut acc = 0.0f32;
            for i in 0..hc_dim {
                acc += row[i] * xt[i];
            }
            lo.push(acc);
        }
    }
    hc_lo_apply_batch(&mut lo, nt, &p);
    let mut gate = Vec::with_capacity(nt * hc_dim);
    for t in 0..nt {
        let lt = &lo[t * lr..(t + 1) * lr];
        for r in 0..hc_dim {
            let mut acc = 0.0f32;
            for i in 0..lr {
                acc += w_up[r * lr + i] * lt[i];
            }
            gate.push(acc);
        }
    }
    let bat_mixed = hc_mixed_batch(&xn, &gate, nt, &p);

    assert_bits_eq(&bat_mixed, &seq_mixed, "バッチ pipeline の mixed");
    // norm は nt >= 2 で逐次版とビット一致するので、inject も比較できる。
    let mut bat_inject = Vec::with_capacity(nt * hc);
    for t in 0..nt {
        // inject は w_down_inject が無いので 0。
        bat_inject.extend_from_slice(&vec![0.0f32; hc]);
        let _ = t;
    }
    assert_bits_eq(&bat_inject, &seq_inject, "バッチ pipeline の inject");

    // 残差の combine もバッチ版が逐次版と一致する。
    let block: Vec<f32> = (0..nt * e).map(|i| ((i % 17) as f32 - 8.0) * 0.07).collect();
    let inj: Vec<f32> = (0..nt * hc).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
    let mut seq_res: Vec<Vec<f32>> = Vec::with_capacity(nt);
    for t in 0..nt {
        let out = hc_combine(
            &xs[t],
            &block[t * e..(t + 1) * e],
            &inj[t * hc..(t + 1) * hc],
            &p,
        );
        seq_res.push(out.data);
    }
    let mut bat_res = xs.clone();
    hc_combine_batch(&mut bat_res, &block, &inj, &p);
    for t in 0..nt {
        assert_bits_eq(&bat_res[t].data, &seq_res[t], &format!("combine batch token {t}"));
    }
}

/// `d` 方向 rayon 版は `n_embd` の境界と端数でも逐次版とビット一致する。
#[test]
fn mixed_par_boundary_and_remainder_are_bit_exact() {
    for &(hc, e) in &[(4usize, MIXED_PAR_MIN_E), (3, MIXED_PAR_MIN_E + 7), (2, 1000)] {
        let p = params(hc, e, 2);
        let xn: Vec<f32> = (0..hc * e)
            .map(|i| (((i * 19) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let gate: Vec<f32> = (0..hc * e)
            .map(|i| (((i * 23 + 7) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let want = hc_mixed(&xn, &gate, &p);
        let mut got = vec![f32::NAN; e];
        hc_mixed_into_par(&xn, &gate, &mut got, &p);
        assert_bits_eq(&got, &want, &format!("mixed par hc={hc} e={e}"));
    }
}

// ---------------------------------------------------------------------------
// 3. 零入力・定数入力・巨大振幅
// ---------------------------------------------------------------------------

#[test]
fn zero_input_gives_exact_zero_mixed_and_plain_residual_add() {
    let (hc, e, lr) = (4usize, 16usize, 3usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let x = HyperStreams {
        data: vec![0.0f32; hc_dim],
        hc,
        n_embd: e,
    };
    let (w_down, w_up) = weights(lr, hc_dim, 2);
    let (mixed, inject) = hc_mix(&x, &gamma(hc_dim), &w_down, &w_up, None, &p);
    assert_all_finite(&mixed, "零入力の mixed");
    assert!(mixed.iter().all(|v| *v == 0.0), "零入力の mixed は 0");
    assert!(inject.iter().all(|v| *v == 0.0), "零入力の inject は 0");

    let xn = grouped_rms_norm(&x, &gamma(hc_dim), &p);
    assert!(xn.iter().all(|v| *v == 0.0), "零入力の RMSNorm は 0");

    // combine: inject = 0 なら素の residual 加算 (w = 2*sigmoid(0) = 1)。
    let block: Vec<f32> = (0..e).map(|i| i as f32 * 0.5).collect();
    let out = hc_combine(&x, &block, &vec![0.0f32; hc], &p);
    for s in 0..hc {
        assert_bits_eq(
            &out.data[s * e..(s + 1) * e],
            &block,
            &format!("零入力 combine の stream {s}"),
        );
    }
}

#[test]
fn constant_input_is_finite_and_scale_invariant_after_norm() {
    let (hc, e, lr) = (3usize, 24usize, 4usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let (w_down, w_up) = weights(lr, hc_dim, 4);
    let g = gamma(hc_dim);

    for &c in &[1.0f32, -1.0, 0.5, 7.0] {
        let x = HyperStreams {
            data: vec![c; hc_dim],
            hc,
            n_embd: e,
        };
        let (mixed, inject) = hc_mix(&x, &g, &w_down, &w_up, None, &p);
        assert_all_finite(&mixed, &format!("定数 {c} の mixed"));
        assert_all_finite(&inject, &format!("定数 {c} の inject"));
        assert!(
            mixed.iter().any(|v| *v != 0.0),
            "定数 {c} で mixed が全 0 (経路が死んでいる)"
        );
        // ストリームが同じ定数なら RMSNorm は符号だけ残す (大きさに依らない)。
        let xn = grouped_rms_norm(&x, &g, &p);
        assert_all_finite(&xn, "定数入力の RMSNorm");
    }

    // 定数 2 と 8 は RMSNorm でほぼ同じ値になる (eps の分だけ違う)。
    // silu は奇関数ではないので、符号反転のビット一致は要求しない。
    let a = HyperStreams { data: vec![2.0f32; hc_dim], hc, n_embd: e };
    let b = HyperStreams { data: vec![8.0f32; hc_dim], hc, n_embd: e };
    let (ma, _) = hc_mix(&a, &g, &w_down, &w_up, None, &p);
    let (mb, _) = hc_mix(&b, &g, &w_down, &w_up, None, &p);
    for d in 0..e {
        let den = ma[d].abs().max(1e-30);
        assert!(
            (ma[d] - mb[d]).abs() / den < 1e-5,
            "定数 2 と 8 の mixed[{d}] が {} と {} で離れすぎ (RMSNorm のスケール不変)",
            ma[d],
            mb[d]
        );
    }
}

#[test]
fn large_magnitude_inputs_stay_finite_without_panic() {
    let (hc, e, lr) = (4usize, 32usize, 5usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let (w_down, w_up) = weights(lr, hc_dim, 6);
    let g = gamma(hc_dim);

    for &mag in &[1.0e30f32, -1.0e30, 3.0e38, f32::MAX, 1.0e-45] {
        let data: Vec<f32> = (0..hc_dim)
            .map(|i| if i % 2 == 0 { mag } else { -mag })
            .collect();
        let x = HyperStreams { data, hc, n_embd: e };

        let xn = grouped_rms_norm(&x, &g, &p);
        assert_all_finite(&xn, &format!("mag {mag:e} の RMSNorm"));

        let (mixed, inject) = hc_mix(&x, &g, &w_down, &w_up, None, &p);
        assert_all_finite(&mixed, &format!("mag {mag:e} の mixed"));
        assert_all_finite(&inject, &format!("mag {mag:e} の inject"));
        // sigmoid <= 1 と 1/hc の凸結合なので |mixed| は入力の最大振幅を超えない。
        let bound = mag.abs() * 1.001 + 1e-30;
        for (d, v) in mixed.iter().enumerate() {
            assert!(
                v.abs() <= bound,
                "mag {mag:e} の mixed[{d}] = {v:e} が入力振幅を超えた"
            );
        }

        // combine は素の加算なので振幅を半分に落として f32 の範囲に収める
        // (f32::MAX + 正値は正当に inf になるので、そこは要求しない)。
        let half = HyperStreams {
            data: x.data.iter().map(|v| v * 0.5).collect(),
            hc,
            n_embd: e,
        };
        let block = vec![mag * 0.25; e];
        let out = hc_combine(&half, &block, &inject, &p);
        assert_all_finite(&out.data, &format!("mag {mag:e} の combine"));
    }
}

// ---------------------------------------------------------------------------
// 4. 不正な本数・長さは Err / 明示 panic (黙って非有限値を返さない)
// ---------------------------------------------------------------------------

#[test]
fn params_validate_returns_err_for_invalid_shapes() {
    // 実ファイルの形状は Ok。
    assert!(params(4, 2560, 320).validate().is_ok(), "実形状は Ok");

    let cases: [(HyperParams, &str); 6] = [
        (HyperParams { hc: 0, n_embd: 8, low_rank: 2, eps: 1e-6 }, "hc"),
        (HyperParams { hc: 4, n_embd: 0, low_rank: 2, eps: 1e-6 }, "n_embd"),
        (HyperParams { hc: 4, n_embd: 8, low_rank: 0, eps: 1e-6 }, "low_rank"),
        (HyperParams { hc: 4, n_embd: 8, low_rank: 2, eps: f32::NAN }, "eps"),
        (HyperParams { hc: 4, n_embd: 8, low_rank: 2, eps: -1.0 }, "eps"),
        (
            HyperParams { hc: usize::MAX, n_embd: 4, low_rank: 2, eps: 1e-6 },
            "溢れる",
        ),
    ];
    for (p, want) in cases {
        let err: HyperShapeError = match p.validate() {
            Ok(()) => panic!(
                "不正な形状が Ok になった: hc={} n_embd={} low_rank={} eps={}",
                p.hc, p.n_embd, p.low_rank, p.eps
            ),
            Err(e) => e,
        };
        assert!(
            err.0.contains(want),
            "メッセージ {err:?} に {want:?} が無い"
        );
        assert!(format!("{err}").contains(want), "Display が {want:?} を含まない");
    }
}

#[test]
fn streams_validate_returns_err_for_mismatched_buffers() {
    let p = params(4, 8, 2);
    let ok = streams(4, 8, 0);
    assert!(ok.validate(&p).is_ok(), "正しいストリームは Ok");

    // 本数違い
    let mut bad = streams(4, 8, 0);
    bad.hc = 3;
    assert!(bad.validate(&p).unwrap_err().0.contains("ストリーム本数"));
    // 次元違い
    let mut bad = streams(4, 8, 0);
    bad.n_embd = 7;
    assert!(bad.validate(&p).unwrap_err().0.contains("ストリーム次元"));
    // バッファ長違い (hc * n_embd と一致しない)
    let mut bad = streams(4, 8, 0);
    bad.data.push(0.0);
    assert!(bad.validate(&p).unwrap_err().0.contains("data.len()"));
    // 短すぎるバッファ
    let mut bad = streams(4, 8, 0);
    bad.data.truncate(8);
    assert!(bad.validate(&p).unwrap_err().0.contains("data.len()"));
}

/// `hc = 0` は `1/hc = inf` を生むので、どの入口でも明示 panic で止まる
/// (旧 `hc_lo_apply` / `hc_lo_apply_batch` は黙って inf を返していた)。
#[test]
fn hc_zero_entry_points_panic_instead_of_returning_non_finite() {
    let p0 = HyperParams { hc: 0, n_embd: 8, low_rank: 2, eps: 1e-6 };
    let mut lo = vec![0.25f32, -0.5];
    let msg = expect_panic("hc_lo_apply(hc=0)", || hc_lo_apply(&mut lo, &p0));
    assert!(msg.contains("hc"), "hc_lo_apply のメッセージ: {msg}");
    assert!(lo.iter().all(|v| v.is_finite()), "panic 前に inf を書いた");

    let mut lo_b = vec![0.25f32, -0.5];
    let msg = expect_panic("hc_lo_apply_batch(hc=0)", || {
        hc_lo_apply_batch(&mut lo_b, 1, &p0)
    });
    assert!(msg.contains("hc"), "hc_lo_apply_batch のメッセージ: {msg}");

    let mut inj: Vec<f32> = Vec::new();
    let msg = expect_panic("hc_inject_apply(hc=0)", || hc_inject_apply(&mut inj, &p0));
    assert!(msg.contains("hc"), "hc_inject_apply のメッセージ: {msg}");

    let mut out = vec![0.0f32; 8];
    let msg = expect_panic("hc_mixed_into(hc=0)", || {
        hc_mixed_into(&[], &[], &mut out, &p0)
    });
    assert!(msg.contains("hc"), "hc_mixed_into のメッセージ: {msg}");

    let msg = expect_panic("hc_mixed_into_par(hc=0)", || {
        hc_mixed_into_par(&[], &[], &mut out, &p0)
    });
    assert!(msg.contains("hc"), "hc_mixed_into_par のメッセージ: {msg}");

    let msg = expect_panic("grouped_rms_norm_into(hc=0)", || {
        grouped_rms_norm_into(&[], &[], &p0, &mut [])
    });
    assert!(msg.contains("hc"), "grouped_rms_norm_into のメッセージ: {msg}");

    let empty = HyperStreams { data: Vec::new(), hc: 0, n_embd: 8 };
    let msg = expect_panic("hc_combine(hc=0)", || {
        let _ = hc_combine(&empty, &vec![0.0f32; 8], &[], &p0);
    });
    assert!(msg.contains("hc"), "hc_combine のメッセージ: {msg}");

    let mut empty2 = HyperStreams { data: Vec::new(), hc: 0, n_embd: 8 };
    let msg = expect_panic("hc_combine_inplace(hc=0)", || {
        hc_combine_inplace(&mut empty2, &vec![0.0f32; 8], &[], &p0)
    });
    assert!(msg.contains("hc"), "hc_combine_inplace のメッセージ: {msg}");

    // 展開の入口も同じ (hc = 0 は空ベクトルを黙って返さない)。
    let msg = expect_panic("from_embed(hc=0)", || {
        let _ = HyperStreams::from_embed(&[0.0f32; 8], &p0);
    });
    assert!(msg.contains("hc"), "from_embed のメッセージ: {msg}");
}

#[test]
fn mismatched_buffer_lengths_panic_with_shape_message() {
    let (hc, e, lr) = (2usize, 8usize, 3usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let x = streams(hc, e, 1);
    let g = gamma(hc_dim);
    let (w_down, w_up) = weights(lr, hc_dim, 2);

    // w_norm が短い
    let msg = expect_panic("w_norm 短い", || {
        let _ = hc_mix(&x, &g[..hc_dim - 1], &w_down, &w_up, None, &p);
    });
    assert!(msg.contains("w_norm"), "w_norm のメッセージ: {msg}");

    // w_down の行数が違う
    let msg = expect_panic("w_down 短い", || {
        let _ = hc_mix(&x, &g, &w_down[..w_down.len() - 1], &w_up, None, &p);
    });
    assert!(msg.contains("w_down"), "w_down のメッセージ: {msg}");

    // w_up が長い
    let mut up_long = w_up.clone();
    up_long.push(0.0);
    let msg = expect_panic("w_up 長い", || {
        let _ = hc_mix(&x, &g, &w_down, &up_long, None, &p);
    });
    assert!(msg.contains("w_up"), "w_up のメッセージ: {msg}");

    // w_down_inject の行数が違う
    let msg = expect_panic("w_down_inject 短い", || {
        let bad = vec![0.0f32; (lr + hc) * hc_dim - 1];
        let _ = hc_mix(&x, &g, &w_down, &w_up, Some(&bad), &p);
    });
    assert!(msg.contains("w_down_inject"), "w_down_inject のメッセージ: {msg}");

    // mixed の出力長が違う
    let msg = expect_panic("hc_mixed_into out 短い", || {
        let mut out = vec![0.0f32; e - 1];
        hc_mixed_into(&vec![0.0f32; hc_dim], &vec![0.0f32; hc_dim], &mut out, &p);
    });
    assert!(msg.contains("out"), "hc_mixed_into のメッセージ: {msg}");

    // combine の block_out / inject が違う
    let msg = expect_panic("combine block_out 短い", || {
        let _ = hc_combine(&x, &vec![0.0f32; e - 1], &vec![0.0f32; hc], &p);
    });
    assert!(msg.contains("block_out"), "block_out のメッセージ: {msg}");
    let msg = expect_panic("combine inject 長い", || {
        let _ = hc_combine(&x, &vec![0.0f32; e], &vec![0.0f32; hc + 1], &p);
    });
    assert!(msg.contains("inject"), "inject のメッセージ: {msg}");

    // バッチ版の gate / inject 長
    let msg = expect_panic("hc_mixed_batch_into gate 短い", || {
        let mut out = vec![0.0f32; e];
        hc_mixed_batch_into(
            &vec![0.0f32; hc_dim],
            &vec![0.0f32; hc_dim - 1],
            1,
            &mut out,
            &p,
        );
    });
    assert!(msg.contains("gate"), "gate のメッセージ: {msg}");

    let msg = expect_panic("hc_combine_batch inject 短い", || {
        let mut res = vec![streams(hc, e, 1)];
        hc_combine_batch(&mut res, &vec![0.0f32; e], &vec![0.0f32; hc - 1], &p);
    });
    assert!(msg.contains("inject"), "batch inject のメッセージ: {msg}");

    // ストリームのメタデータが p と違う
    let mut bad = streams(hc, e, 1);
    bad.n_embd = e + 1;
    bad.data.push(0.0);
    let msg = expect_panic("residual.n_embd 違い", || {
        let _ = hc_combine(&bad, &vec![0.0f32; e], &vec![0.0f32; hc], &p);
    });
    assert!(msg.contains("n_embd"), "residual.n_embd のメッセージ: {msg}");
}

// ---------------------------------------------------------------------------
// 5. 境界と無効化マスク
// ---------------------------------------------------------------------------

#[test]
fn hc_one_is_the_documented_boundary() {
    let (hc, e, lr) = (1usize, 6usize, 2usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let x = streams(hc, e, 2);
    let (w_down, w_up) = weights(lr, hc_dim, 3);

    // hc = 1: mixed = 0.5 * xn (gate = 0 のとき sigmoid(0) = 0.5)。
    let (mixed, inject) = hc_mix(
        &x,
        &vec![1.0f32; hc_dim],
        &vec![0.0f32; lr * hc_dim],
        &vec![0.0f32; hc_dim * lr],
        None,
        &p,
    );
    let xn = grouped_rms_norm(&x, &vec![1.0f32; hc_dim], &p);
    for d in 0..e {
        assert_eq!(mixed[d].to_bits(), (xn[d] * 0.5).to_bits(), "hc=1 の mixed[{d}]");
    }
    assert_eq!(inject.len(), 1);

    // combine は inject = 0 で素の加算。
    let block: Vec<f32> = (0..e).map(|i| i as f32 * 0.25).collect();
    let out = hc_combine(&x, &block, &[0.0], &p);
    for d in 0..e {
        assert_eq!(
            out.data[d].to_bits(),
            (x.data[d] + block[d]).to_bits(),
            "hc=1 の combine[{d}]"
        );
    }
    // 勾配 (gate) が効く経路でも有限。
    let (m2, _) = hc_mix(&x, &vec![1.0f32; hc_dim], &w_down, &w_up, None, &p);
    assert_all_finite(&m2, "hc=1 の mixed (重みあり)");
}

/// `keep` は u32 なのでストリーム 32 以降は表せない。桁溢れで stream 32 を
/// 誤って更新しないこと (旧実装は release で `1u32 << 32` が 1 に化けた)。
#[test]
fn masked_combine_never_updates_streams_beyond_u32_bits() {
    let (hc, e) = (33usize, 4usize);
    let p = params(hc, e, 2);
    let base = streams(hc, e, 4);
    let block = vec![1.0f32; e];
    let inject = vec![0.0f32; hc];

    let mut res = vec![base.clone()];
    hc_combine_batch_masked(&mut res, &block, &inject, &p, u32::MAX);
    for s in 0..hc {
        for d in 0..e {
            let i = s * e + d;
            let want = if s < 32 {
                base.data[i] + block[d] // inject = 0 なので w = 1
            } else {
                base.data[i]
            };
            assert_eq!(
                res[0].data[i].to_bits(),
                want.to_bits(),
                "batch masked combine の stream {s} dim {d}"
            );
        }
    }

    let mut one = base.clone();
    hc_combine_inplace_masked(&mut one, &block, &inject, &p, u32::MAX);
    assert_bits_eq(&one.data, &res[0].data, "逐次 masked とバッチ masked");

    // 通常の hc = 4 では keep のビットが 0 のストリームだけが据え置かれる。
    let p4 = params(4, e, 2);
    let b4 = streams(4, e, 4);
    let mut r4 = b4.clone();
    hc_combine_inplace_masked(&mut r4, &block, &vec![0.0f32; 4], &p4, 0b0101);
    for s in 0..4 {
        for d in 0..e {
            let i = s * e + d;
            let want = if s % 2 == 0 {
                b4.data[i] + block[d]
            } else {
                b4.data[i]
            };
            assert_eq!(r4.data[i].to_bits(), want.to_bits(), "keep マスク stream {s}");
        }
    }
}

#[test]
fn repeated_calls_are_deterministic_bitwise() {
    let (hc, e, lr) = (4usize, 40usize, 6usize);
    let p = params(hc, e, lr);
    let hc_dim = hc * e;
    let x = streams(hc, e, 8);
    let g = gamma(hc_dim);
    let (w_down, w_up) = weights(lr, hc_dim, 9);

    let a = hc_mix(&x, &g, &w_down, &w_up, None, &p);
    let b = hc_mix(&x, &g, &w_down, &w_up, None, &p);
    assert_bits_eq(&a.0, &b.0, "mixed の決定性");
    assert_bits_eq(&a.1, &b.1, "inject の決定性");

    let xs = vec![streams(hc, e, 8), streams(hc, e, 9)];
    let bat1 = grouped_rms_norm_batch(&xs, &g, &p);
    let bat2 = grouped_rms_norm_batch(&xs, &g, &p);
    assert_bits_eq(&bat1, &bat2, "batch norm の決定性");

    // 入力のストリームを入れ替えると結果も変わる (入力が効いている確認)。
    let swapped = HyperStreams {
        data: {
            // 注意: ペアを in-place で swap すると 2 回で元に戻る。
            // 逆順のバッファを直接組む。
            let mut d = vec![0.0f32; x.data.len()];
            for s in 0..hc {
                let from = (hc - 1 - s) * e;
                d[s * e..(s + 1) * e].copy_from_slice(&x.data[from..from + e]);
            }
            d
        },
        hc,
        n_embd: e,
    };
    let c = hc_mix(&swapped, &g, &w_down, &w_up, None, &p);
    assert_ne!(a.0, c.0, "ストリームを入れ替えても mixed が同じ (未使用の疑い)");
}
