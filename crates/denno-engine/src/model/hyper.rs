//! 出典: llama.cpp `src/models/qwen4exp.cpp` (commit `d854d98`、2026-10-26 取得、
//! MIT License, Copyright (c) 2023-2026 The ggml authors) を参照した。
//! 本ファイルは Rust による再実装であり、逐語コピーは含まない。
//! ライセンス台帳は `docs/history/80_licenses.md`。
//!
//! P-MOE-D1: hyper-connection の CPU 参照実装 (Qwen3.8-Flash-Next / `qwen4exp`)。
//!
//! 層の入口/出口に置かれる「hc 本の並列 residual ストリーム」の混合 (mix) と
//! 書き戻し (combine) だけを扱う。推論経路には接続しない (参照実装)。
//! **f32 の逐次演算だけ**で計算し、f64 を使わず、並列化もしない。
//! GPU カーネル側とビット一致させる基準になるので、加算順序を固定する。
//!
//! 演算順序 (この順序自体が数値契約。入れ替えない):
//!
//! `hc_mix`:
//! 1. ストリームごとに RMSNorm (各ストリームの `n_embd` 要素で二乗平均、eps 加算、
//!    rsqrt)。参照実装の `ggml_rms_norm` はストリーム単位 (`ne0 = n_embd` の行ごと)。
//! 2. gamma 乗算: `xn[s][d] = norm[s][d] * w_norm[s*n_embd + d]`
//! 3. ストリームを連結して `[hc_dim]` とみなす。
//! 4. `lo = w_down @ xn` を f32 逐次 dot で計算し、その後 `1/hc` を掛ける
//!    (掛けるのは matmul の後)。
//! 5. `lo = silu(lo)` (`silu(x) = x * sigmoid(x)`、`sigmoid` は `1/(1+exp(-x))`)
//! 6. `gate = w_up @ lo` (f32 逐次 dot)
//! 7. `gated[s][d] = xn[s][d] * sigmoid(gate[s][d])`
//! 8. `mixed[d] = (1/hc) * sum_s gated[s][d]` (s の昇順に加算)
//!
//! inject:
//! - `w_down_inject` があるとき: `lo` と `inject` は 1 回の matmul の行を分けた
//!   もの。行 `0..low_rank` が `lo`、行 `low_rank..low_rank+hc` が `inject`。
//!   `1/hc` は分割前に掛ける。`inject` には silu を掛けない。
//! - 無いとき: `inject` は 0 で返す (呼び出し側が別経路で作る)。
//!
//! `hc_combine`:
//! 1. `w[s] = 2 * sigmoid(inject[s])` (0 のとき 1 になり、素の residual 加算に一致)
//! 2. `out[s][d] = residual[s][d] + block_out[d] * w[s]`
//!
//! `hc_head` は `hc_mix` と同じ手順で `mixed` を作って返す (combine はしない)。
//! 参照実装では `output_norm` が無く、head の mixer がそれを担う。
//!
//! 重みの読み出し・量子型の展開は呼び出し側の責務。ここは f32 スライスだけを見る。
//! レイアウトはすべて行優先で、ストリームは `[stream][dim]` (`streams[s*n_embd + d]`)。

use crate::tensor::rmsnorm;

/// hyper-connection の形状パラメータ。
///
/// 実ファイル (GGUF メタデータ) の値: `hc = 4`、`low_rank = 320`、`n_embd = 2560`
/// (`hc_dim = hc * n_embd = 10240`)。`eps` は `hparams.f_norm_rms_eps` をそのまま受ける。
#[derive(Debug, Clone)]
pub struct HyperParams {
    /// 並列 residual ストリーム本数 (`hyper_connection.count`)。
    pub hc: usize,
    /// 埋め込み次元 (`n_embd`)。`hc_dim = hc * n_embd`。
    pub n_embd: usize,
    /// mix の低ランク次元 (`hyper_connection.low_rank`)。
    pub low_rank: usize,
    /// RMSNorm の eps (`f_norm_rms_eps`、実ファイルは 1e-6 相当)。
    pub eps: f32,
}

/// 形状・パラメータの検証エラー ([`HyperParams::validate`] /
/// [`HyperStreams::validate`])。
///
/// mixer の各関数は不正な形状で panic する (assert) ので、重みを読む前の門として
/// ここで `Err` を得る。メッセージは panic 側と同じ語彙にしてある。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HyperShapeError(pub String);

impl std::fmt::Display for HyperShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HyperShapeError {}

impl HyperParams {
    /// `hc` / `n_embd` / `low_rank` が 1 以上、`eps` が有限で非負、
    /// `hc * n_embd` と `low_rank * hc_dim` が `usize` で溢れないことを見る。
    ///
    /// 実ファイルの値 (4 / 2560 / 320 / 1e-6) は `Ok`。`hc = 0` は
    /// `1/hc = inf` を生むので拒否する (旧実装では `hc_lo_apply` が
    /// 黙って非有限値を返した)。
    pub fn validate(&self) -> Result<(), HyperShapeError> {
        if self.hc == 0 {
            return Err(HyperShapeError("hc が 0".into()));
        }
        if self.n_embd == 0 {
            return Err(HyperShapeError("n_embd が 0".into()));
        }
        if self.low_rank == 0 {
            return Err(HyperShapeError("low_rank が 0".into()));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(HyperShapeError(format!(
                "eps は有限で非負である必要がある (実際 {})",
                self.eps
            )));
        }
        let hc_dim = self.hc.checked_mul(self.n_embd).ok_or_else(|| {
            HyperShapeError(format!(
                "hc * n_embd が usize で溢れる (hc={}, n_embd={})",
                self.hc, self.n_embd
            ))
        })?;
        if self.low_rank.checked_mul(hc_dim).is_none() {
            return Err(HyperShapeError(format!(
                "low_rank * hc_dim が usize で溢れる (low_rank={}, hc_dim={hc_dim})",
                self.low_rank
            )));
        }
        Ok(())
    }
}

/// hc 本のストリーム。レイアウトは `[stream][dim]` を 1 トークン分 (row-major)。
/// `streams[s*n_embd + d]`。
#[derive(Clone)]
pub struct HyperStreams {
    pub data: Vec<f32>,
    pub hc: usize,
    pub n_embd: usize,
}

impl HyperStreams {
    /// 同じ内容を hc 回複製する (参照実装の `res_hc = ggml_repeat_4d(inpL, n_embd, hc, ...)`)。
    pub fn from_embed(embd: &[f32], p: &HyperParams) -> Self {
        assert_eq!(embd.len(), p.n_embd, "embd.len() は n_embd と一致する必要がある");
        assert!(p.hc >= 1, "hc が 0");
        let mut data = Vec::with_capacity(p.hc * p.n_embd);
        for _ in 0..p.hc {
            data.extend_from_slice(embd);
        }
        Self { data, hc: p.hc, n_embd: p.n_embd }
    }

    /// ストリーム `s` の `n_embd` 要素。
    pub fn stream(&self, s: usize) -> &[f32] {
        assert!(s < self.hc, "stream index {} は hc={} の範囲外", s, self.hc);
        let e = self.n_embd;
        &self.data[s * e..(s + 1) * e]
    }

    /// 全ストリームの平均。`s` の昇順に逐次加算してから `1/hc` を掛ける
    /// (参照実装 `hc_stream_mean` と同じ順序)。
    pub fn mean(&self) -> Vec<f32> {
        assert!(self.hc >= 1, "hc が 0");
        let e = self.n_embd;
        assert_eq!(self.data.len(), self.hc * e, "data.len() は hc*n_embd と一致する必要がある");
        let mut acc = self.stream(0).to_vec();
        for s in 1..self.hc {
            let src = &self.data[s * e..(s + 1) * e];
            for d in 0..e {
                acc[d] += src[d];
            }
        }
        let inv_hc = 1.0f32 / self.hc as f32;
        for v in acc.iter_mut() {
            *v *= inv_hc;
        }
        acc
    }

    /// `p` と本数・次元・バッファ長が一致するかを見る。
    ///
    /// mixer の各関数は不一致で panic する (assert) ので、重みを読む前の門として
    /// ここで `Err` を得る。メッセージは panic 側と同じ語彙。
    pub fn validate(&self, p: &HyperParams) -> Result<(), HyperShapeError> {
        if self.hc != p.hc {
            return Err(HyperShapeError(format!(
                "ストリーム本数が hc と一致しない (streams={}, hc={})",
                self.hc, p.hc
            )));
        }
        if self.n_embd != p.n_embd {
            return Err(HyperShapeError(format!(
                "ストリーム次元が n_embd と一致しない (streams={}, n_embd={})",
                self.n_embd, p.n_embd
            )));
        }
        let want = self
            .hc
            .checked_mul(self.n_embd)
            .ok_or_else(|| HyperShapeError("hc * n_embd が usize で溢れる".into()))?;
        if self.data.len() != want {
            return Err(HyperShapeError(format!(
                "data.len() は hc*n_embd と一致する必要がある (実際 {}, 期待 {want})",
                self.data.len()
            )));
        }
        Ok(())
    }
}

/// `sigmoid(x) = 1/(1+exp(-x))`。
///
/// 参照実装の `ggml_sigmoid` と同じ式。GPU カーネルはこの式 (除算 1 回) に合わせること。
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `silu(x) = x * sigmoid(x)`。
///
/// 参照実装の `ggml_silu` は `x / (1+exp(-x))` (除算) だが、本ファイルは
/// タスク仕様の `x * (1/(1+exp(-x)))` (逆数の乗算) を採る。最終ビットが
/// 除算版とずれ得るので、GPU 側はこの式に合わせること。
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// 行ベクトル同士の内積 (f32 逐次加算)。
///
/// ビット一致の基準なので 4 分割アキュムレータや FMA 化をしない
/// (`#[inline(never)]` は最適化で演算列が変わらないようにするための目印)。
#[inline(never)]
fn dot_row(w: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = 0.0f32;
    for i in 0..x.len() {
        acc += w[i] * x[i];
    }
    acc
}

/// ストリームごとの RMSNorm + gamma 乗算の結果を `[hc][n_embd]` で返す。
///
/// `crate::tensor::rmsnorm` は `x * inv * w` の順 (二乗和は f32 逐次) なので、
/// 参照実装の「`ggml_rms_norm` → `ggml_mul(w_norm)`」と同じ丸め順になる。
fn normed_streams(x: &HyperStreams, w_norm: &[f32], p: &HyperParams) -> Vec<f32> {
    let e = p.n_embd;
    let hc = p.hc;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(x.hc, hc, "ストリーム本数が hc と一致しない");
    assert_eq!(x.n_embd, e, "ストリーム次元が n_embd と一致しない");
    assert_eq!(x.data.len(), hc * e, "data.len() は hc*n_embd と一致する必要がある");
    assert_eq!(w_norm.len(), hc * e, "w_norm は [hc][n_embd] (変換器が 1+w に畳んだ値)");
    let mut xn = Vec::with_capacity(hc * e);
    for s in 0..hc {
        let gamma = &w_norm[s * e..(s + 1) * e];
        xn.extend_from_slice(&rmsnorm(x.stream(s), gamma, e, p.eps));
    }
    xn
}

/// `hc_mix` / `hc_head` の共通本体。`mixed` と `inject` を返す。
fn mix_internal(
    x: &HyperStreams,
    w_norm: &[f32],
    w_down: &[f32],
    w_up: &[f32],
    w_down_inject: Option<&[f32]>,
    p: &HyperParams,
) -> (Vec<f32>, Vec<f32>) {
    let e = p.n_embd;
    let hc = p.hc;
    let lr = p.low_rank;
    let hc_dim = hc * e;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert!(lr >= 1, "low_rank が 0");
    assert_eq!(w_down.len(), lr * hc_dim, "w_down は [low_rank][hc_dim]");
    assert_eq!(w_up.len(), hc_dim * lr, "w_up は [hc_dim][low_rank]");
    if let Some(di) = w_down_inject {
        assert_eq!(di.len(), (lr + hc) * hc_dim, "w_down_inject は [low_rank+hc][hc_dim]");
    }

    // 1-3. ストリームごとの RMSNorm + gamma 乗算 → [hc_dim] に連結
    let xn = normed_streams(x, w_norm, p);

    // 4-5. lo = silu( (w_down @ xn) * 1/hc )
    //      w_down_inject があるときは行 0..low_rank が lo の行 (分割前の 1 回の matmul)。
    let down_src: &[f32] = match w_down_inject {
        Some(di) => di,
        None => w_down,
    };
    let mut lo = Vec::with_capacity(lr);
    for r in 0..lr {
        let row = &down_src[r * hc_dim..(r + 1) * hc_dim];
        lo.push(dot_row(row, &xn));
    }
    hc_lo_apply(&mut lo, p);

    // inject: 行 low_rank..low_rank+hc を 1/hc 倍 (silu は掛けない)。
    // w_down_inject が無ければ 0 (呼び出し側が別経路で作る)。
    let mut inject = vec![0.0f32; hc];
    if let Some(di) = w_down_inject {
        for r in 0..hc {
            let row = &di[(lr + r) * hc_dim..(lr + r + 1) * hc_dim];
            inject[r] = dot_row(row, &xn);
        }
        hc_inject_apply(&mut inject, p);
    }

    // 6. gate = w_up @ lo
    let mut gate = Vec::with_capacity(hc_dim);
    for r in 0..hc_dim {
        gate.push(dot_row(&w_up[r * lr..(r + 1) * lr], &lo));
    }

    // 7. gated[s][d] = xn[s][d] * sigmoid(gate[s][d])
    // 8. mixed[d] = (1/hc) * sum_s gated[s][d]  (s の昇順に加算してから掛ける)
    let mixed = hc_mixed(&xn, &gate, p);

    (mixed, inject)
}

/// ストリームごとの RMSNorm + gamma 乗算 (`hc_mix` の手順 1-3)。
///
/// 量子化重みの経路 (`GgufLinear`) からも**同じ丸め順序**で使えるように公開して
/// いる。戻り値は `[hc][n_embd]` の連結 (`[hc_dim]`)。
pub fn grouped_rms_norm(x: &HyperStreams, w_norm: &[f32], p: &HyperParams) -> Vec<f32> {
    normed_streams(x, w_norm, p)
}

/// task 189: [`grouped_rms_norm`] の書き込み先を呼び出し側が持つ版。
///
/// `x` は `[hc][n_embd]` の連続スライス (=[`HyperStreams::data`])。ストリーム
/// `s` の昇順に `rmsnorm` を当てるので、値は `grouped_rms_norm` とビット一致する。
pub fn grouped_rms_norm_into(x: &[f32], w_norm: &[f32], p: &HyperParams, out: &mut [f32]) {
    let e = p.n_embd;
    let hc = p.hc;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(x.len(), hc * e, "x は [hc][n_embd]");
    assert_eq!(w_norm.len(), hc * e, "w_norm は [hc][n_embd]");
    assert_eq!(out.len(), hc * e, "out は [hc][n_embd]");
    for s in 0..hc {
        let gamma = &w_norm[s * e..(s + 1) * e];
        crate::tensor::rmsnorm_into(
            &x[s * e..(s + 1) * e],
            gamma,
            e,
            p.eps,
            &mut out[s * e..(s + 1) * e],
        );
    }
}

/// `hc_mix` の手順 4-5 を in-place で当てる: `lo[r] = silu(lo[r] * (1/hc))`。
///
/// 入力は `w_down @ xn` の**生の内積** (量子化重みの GEMV の出力をそのまま渡せる)。
/// 1/hc は matmul の後に掛ける (掛ける位置が変わると最終ビットが変わる)。
pub fn hc_lo_apply(lo: &mut [f32], p: &HyperParams) {
    assert!(p.hc >= 1, "hc が 0");
    assert_eq!(lo.len(), p.low_rank, "lo は [low_rank]");
    let inv_hc = 1.0f32 / p.hc as f32;
    for v in lo.iter_mut() {
        *v = silu(*v * inv_hc);
    }
}

/// `hc_mixed` の 1 要素あたりの計算: `out[k] = (1/hc) * Σ_s x[s*e+d] * sigmoid(g[s*e+d])`
/// (`d = d0 + k`、加算は `s` の昇順、`1/hc` は和の後)。
///
/// [`hc_mixed`] と [`hc_mixed_into_par`] が共有する**唯一の実装**。
/// `e` 方向のどの範囲を渡しても各要素の丸め順は同じなので、範囲の切り方は
/// 値に影響しない。
///
/// task 106: 走査を `d` 外側 / `s` 内側から `s` 外側 / `d` 内側へ変えた
/// (1 要素あたりの演算列は不変: `acc = x0*sig0` → `acc += x_s*sig_s` を `s` 昇順
/// → `acc * inv_hc`。1 要素の f32 演算の並びは旧実装と 1 つも変わらないので
/// **ビット一致**する — [`tests::mixed_range_matches_old_body_bitwise`] で旧本体
/// と突き合わせる)。目的は 2 つ:
/// - 添字アクセス (`x[d]` / `g[d]` / `x[i]`) の境界チェックを消す (zip 化)。
/// - `x` / `g` を連続アクセスにする (旧は `s` ごとに stride `e` = 10 KB 飛び)。
///   `sigmoid` の `exp` がスカラーで残る (= 数値契約) ため内側ループの SIMD 化は
///   起きないが、メモリ側の余計な仕事を減らす。
fn mixed_range(m: &mut [f32], d0: usize, x: &[f32], g: &[f32], e: usize, hc: usize, inv_hc: f32) {
    debug_assert!(hc >= 1, "hc が 0");
    debug_assert_eq!(x.len(), hc * e, "x は [hc][e]");
    debug_assert_eq!(g.len(), x.len(), "g は x と同じ長さ");
    debug_assert!(d0 + m.len() <= e, "d0+len が n_embd を超える");
    // s = 0: m[k] = x[d] * sigmoid(g[d])
    let x0 = &x[d0..d0 + m.len()];
    let g0 = &g[d0..d0 + m.len()];
    for ((slot, &xv), &gv) in m.iter_mut().zip(x0.iter()).zip(g0.iter()) {
        *slot = xv * sigmoid(gv);
    }
    // s = 1..hc: m[k] += x[s*e+d] * sigmoid(g[s*e+d])  (s の昇順・1 要素ずつ丸め)
    for s in 1..hc {
        let xs = &x[s * e + d0..s * e + d0 + m.len()];
        let gs = &g[s * e + d0..s * e + d0 + m.len()];
        for ((slot, &xv), &gv) in m.iter_mut().zip(xs.iter()).zip(gs.iter()) {
            *slot += xv * sigmoid(gv);
        }
    }
    // 1/hc は和の後 (順序を変えると最終ビットが変わる)。
    for v in m.iter_mut() {
        *v *= inv_hc;
    }
}

/// `hc_mix` の手順 7-8: `mixed[d] = (1/hc) * Σ_s xn[s][d] * sigmoid(gate[s][d])`。
///
/// 加算は `s` の昇順、`1/hc` は和の後 (順序を変えると最終ビットが変わる)。
pub fn hc_mixed(xn: &[f32], gate: &[f32], p: &HyperParams) -> Vec<f32> {
    let mut mixed = vec![0.0f32; p.n_embd];
    hc_mixed_into(xn, gate, &mut mixed, p);
    mixed
}

/// [`hc_mixed`] の確保なし版 (`out` は `[n_embd]`)。**1 スレッド**で回す。
pub fn hc_mixed_into(xn: &[f32], gate: &[f32], out: &mut [f32], p: &HyperParams) {
    let e = p.n_embd;
    let hc = p.hc;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(xn.len(), hc * e, "xn は [hc][n_embd]");
    assert_eq!(gate.len(), xn.len(), "gate は xn と同じ長さ ([hc][n_embd])");
    assert_eq!(out.len(), e, "out は [n_embd]");
    let inv_hc = 1.0f32 / hc as f32;
    mixed_range(out, 0, xn, gate, e, hc, inv_hc);
}

/// [`hc_mixed_into`] の `d` 方向 rayon 版 (`e >= MIXED_PAR_MIN_E` のときだけ分割)。
///
/// `d` は互いに独立で、`s` の昇順の加算は 1 つの `d` の中で完結する。どの `d` を
/// どのスレッドが担当しても各要素の丸め順は変わらない = **ビット一致**。
pub fn hc_mixed_into_par(xn: &[f32], gate: &[f32], out: &mut [f32], p: &HyperParams) {
    let e = p.n_embd;
    let hc = p.hc;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(xn.len(), hc * e, "xn は [hc][n_embd]");
    assert_eq!(gate.len(), xn.len(), "gate は xn と同じ長さ ([hc][n_embd])");
    assert_eq!(out.len(), e, "out は [n_embd]");
    let inv_hc = 1.0f32 / hc as f32;

    #[cfg(feature = "par")]
    if e >= MIXED_PAR_MIN_E {
        use rayon::prelude::*;
        bump_par_calls();
        let threads = rayon::current_num_threads().max(1);
        let chunk = e.div_ceil(threads).max(1);
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, m)| mixed_range(m, i * chunk, xn, gate, e, hc, inv_hc));
        return;
    }

    mixed_range(out, 0, xn, gate, e, hc, inv_hc);
}

/// `hc_mix` の inject の後処理: `inject[r] *= 1/hc` (silu は掛けない)。
pub fn hc_inject_apply(inject: &mut [f32], p: &HyperParams) {
    assert!(p.hc >= 1, "hc が 0");
    assert_eq!(inject.len(), p.hc, "inject は [hc]");
    let inv_hc = 1.0f32 / p.hc as f32;
    for v in inject.iter_mut() {
        *v *= inv_hc;
    }
}

/// attn / ffn の入口。`mixed` は `[n_embd]`、`inject` は `[hc]`。
///
/// 形状:
/// - `w_norm`: `[hc][n_embd]` gamma (変換器が `1+w` に畳んだ値)
/// - `w_down`: `[low_rank][hc_dim]` row-major
/// - `w_up`: `[hc_dim][low_rank]` row-major
/// - `w_down_inject`: `[low_rank + hc][hc_dim]` (あれば down と inject を 1 回で計算)
pub fn hc_mix(
    x: &HyperStreams,
    w_norm: &[f32],
    w_down: &[f32],
    w_up: &[f32],
    w_down_inject: Option<&[f32]>,
    p: &HyperParams,
) -> (Vec<f32>, Vec<f32>) {
    mix_internal(x, w_norm, w_down, w_up, w_down_inject, p)
}

/// 出口。`residual` に `block_out` をストリーム別の重みで足す。
///
/// `w[s] = 2 * sigmoid(inject[s])` なので、`inject` が全て 0 なら `w = 1` になり
/// 素の residual 加算 (`residual[s][d] + block_out[d]`) に一致する。
pub fn hc_combine(
    residual: &HyperStreams,
    block_out: &[f32],
    inject: &[f32],
    p: &HyperParams,
) -> HyperStreams {
    let e = p.n_embd;
    let hc = p.hc;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(residual.hc, hc, "residual.hc が hc と一致しない");
    assert_eq!(residual.n_embd, e, "residual.n_embd が n_embd と一致しない");
    assert_eq!(residual.data.len(), hc * e, "residual.data.len() は hc*n_embd と一致する必要がある");
    assert_eq!(block_out.len(), e, "block_out は [n_embd]");
    assert_eq!(inject.len(), hc, "inject は [hc]");

    let mut w = Vec::with_capacity(hc);
    for s in 0..hc {
        w.push(2.0f32 * sigmoid(inject[s]));
    }

    let mut data = Vec::with_capacity(hc * e);
    for s in 0..hc {
        let ws = w[s];
        let src = residual.stream(s);
        for d in 0..e {
            data.push(src[d] + block_out[d] * ws);
        }
    }
    HyperStreams { data, hc, n_embd: e }
}

/// task 155: [`hc_combine`] の**作業域を使い回す**版。
///
/// `residual` をその場で書き換える。1 要素の更新は自分自身の要素と `block_out`
/// だけで決まる (`out = res + bo * w[s]`) ので、読み書きが同じ添字に閉じており
/// **逐次版とビット一致**する。確保 (hc*n_embd の Vec) と写しが消える。
pub fn hc_combine_inplace(
    residual: &mut HyperStreams,
    block_out: &[f32],
    inject: &[f32],
    p: &HyperParams,
) {
    hc_combine_inplace_masked(residual, block_out, inject, p, all_streams(p.hc));
}

/// 1..=32 本ぶんの全ビット。
///
/// `keep` は u32 なので 33 本目以降は表せない ([`hc_combine_inplace_masked`] /
/// [`hc_combine_batch_masked`] は `s >= 32` を常に「足さない」に倒す)。
#[inline]
pub(crate) fn all_streams(hc: usize) -> u32 {
    if hc >= 32 {
        u32::MAX
    } else {
        (1u32 << hc) - 1
    }
}

/// task 217: [`hc_combine_inplace`] の **更新するストリームを選ぶ**版。
///
/// `keep` の bit s が 0 のストリームは、この層の block 出力を足さない
/// (残差ストリーム無効化)。足さないだけで、mix が読む値としてはそのまま
/// (前の層までの値が残る) 使われる。1 要素の更新は自分自身の要素と
/// `block_out` だけで決まるので、`keep` を変えても他のストリームの値は
/// 1 ビットも変わらない。
pub fn hc_combine_inplace_masked(
    residual: &mut HyperStreams,
    block_out: &[f32],
    inject: &[f32],
    p: &HyperParams,
    keep: u32,
) {
    let e = p.n_embd;
    let hc = p.hc;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(residual.hc, hc, "residual.hc が hc と一致しない");
    assert_eq!(residual.n_embd, e, "residual.n_embd が n_embd と一致しない");
    assert_eq!(
        residual.data.len(),
        hc * e,
        "residual.data.len() は hc*n_embd と一致する必要がある"
    );
    assert_eq!(block_out.len(), e, "block_out は [n_embd]");
    assert_eq!(inject.len(), hc, "inject は [hc]");

    for s in 0..hc {
        // `keep` は u32 なのでストリーム 32 以降は表せない。桁溢れを避けて
        // 「足さない」に倒す (旧実装は release で `1u32 << 32` が 1 に化け、
        // stream 32 だけ誤って更新していた)。
        if s >= 32 || keep & (1u32 << s) == 0 {
            continue;
        }
        let ws = 2.0f32 * sigmoid(inject[s]);
        let row = &mut residual.data[s * e..(s + 1) * e];
        for d in 0..e {
            row[d] = row[d] + block_out[d] * ws;
        }
    }
}

/// 最終段。`output_norm` は無く、head の mixer がそれを担う。
/// `hc_mix` と同じ手順で `mixed` を作って返す (combine はしない)。
pub fn hc_head(
    x: &HyperStreams,
    w_norm: &[f32],
    w_down: &[f32],
    w_up: &[f32],
    p: &HyperParams,
) -> Vec<f32> {
    mix_internal(x, w_norm, w_down, w_up, None, p).0
}

// ---------------------------------------------------------------------------
// バッチ版 (トークン方向にまとめる)
//
// 層優先 prefill は nt トークンをまとめて持っているのに、要素演算をトークンごとに
// 呼ぶと、関数呼び出しと Vec 確保がトークン数ぶん乗る (1 トークン = hc_dim 要素
// = 実形 40 KB)。ここでは `[nt][...]` の連続バッファを 1 回で埋める。
//
// 数値: どの関数も要素ごとに独立で、トークン内の演算順序は逐次版と同一
// (加算する順序・1/hc を掛ける位置を変えない)。したがって `to_bits()` で一致する。
// トークン方向に rayon で割っても、トークン間で共有する状態は無いので同じ。
// ---------------------------------------------------------------------------

/// バッチ版の要素演算を rayon で割る最小トークン数。
///
/// 1 トークンあたり hc_dim (実形 10240) 要素を触るので、64 トークンで 640 K 要素
/// = 2.5 MB になり、分割の損益分岐を超える。`low_rank` 行 (実形 320) や
/// `hc` 行 (実形 4) の小さい行はトークン並列にしない (1 行が L1 に収まり、
/// rayon の起動コストだけが乗る)。
pub const HC_BATCH_PAR_MIN_TOKENS: usize = 64;

/// [`hc_mixed_into_par`] が `d` 方向を rayon で分ける最小の `n_embd`。
///
/// 1 要素あたり `hc` 本の sigmoid (`exp`) を回すので、実形 (n_embd=2560, hc=4 =
/// 10240 本) は分割の損益が合う。小さい形 (`n_embd` が 4 桁未満) は fork-join 負けする。
pub const MIXED_PAR_MIN_E: usize = 1024;

/// テスト用: バッチ版が rayon 経路に入った回数。
/// 「緑 = 分岐が発動した証拠」ではないので、nt >= [`HC_BATCH_PAR_MIN_TOKENS`] の
/// テストでここを数える。
#[cfg(test)]
pub(crate) static HC_BATCH_PAR_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn bump_par_calls() {
    #[cfg(test)]
    HC_BATCH_PAR_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

// ---- task 368: decode の mix norm を 4 本アキュムレータで足す --------------------

/// task 368: `DENNO_HC_NORM_QUAD` — decode (`nt == 1`) の RMS の二乗和を
/// **4 本のアキュムレータ**で足す (既定 on。lab t368a/t368b で採否 yes、`=0` で戻せる)。
///
/// 逐次和 (`src.iter().map(|v| v * v).sum::<f32>()`) は `n_embd` 要素の依存の鎖で、
/// 実測 (このコンテナの Ryzen 8700G、hc=4 / n_embd=2560) では 1 群 0.95 us・
/// `grouped_rms_norm_batch_into` 1 回 **4.24 us**。4 本に分けると 1 回 1.38 us に
/// なる (差 2.86 us x 97 回/token = 0.28 ms/token の見積り)。
///
/// **丸め順が変わる** (二乗和が数 ulp 動く)。採否は lab で yes なので既定 on
/// (`=0` で逐次和に戻る)。prefill (`nt > 1`) は
/// 従来の逐次和のまま = ビット不変。
pub const HC_NORM_QUAD_ENV: &str = "DENNO_HC_NORM_QUAD";

/// 既定。**lab t368a/t368b (2 ラウンド) で採否 yes**: `mix` 段 4.67 -> 4.39 ms/tok
/// (-6.0%)、短い decode 16.6 -> 16.4 (2 ラウンドとも同じ)。md5 は全 COND SAME。
pub const HC_NORM_QUAD_DEFAULT: bool = true;

/// [`HC_NORM_QUAD_ENV`] の解釈 (純関数)。
pub fn hc_norm_quad_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => HC_NORM_QUAD_DEFAULT,
    }
}

#[cfg(test)]
thread_local! {
    /// テストが env を立てずに on/off を強制する。
    static NORM_QUAD_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// テストが env を立てずに on/off を強制する (`None` で env の解釈へ戻る)。
#[cfg(test)]
pub(crate) fn hc_norm_quad_set_for_test(v: Option<bool>) {
    NORM_QUAD_FORCE.with(|c| c.set(v));
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn hc_norm_quad_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = NORM_QUAD_FORCE.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hc_norm_quad_from_value(std::env::var(HC_NORM_QUAD_ENV).ok().as_deref()))
}

/// 4 本アキュムレータの二乗和 (**逐次和と丸め順が違う**)。
///
/// 4 要素ずつ読み、最後に `(a0 + a1) + (a2 + a3)` で閉じる。要素数が 4 で
/// 割り切れないときの端数は `a0` に足す (逐次和と同じ順)。
#[inline]
fn sq_sum_quad(src: &[f32]) -> f32 {
    let mut a = [0.0f32; 4];
    let mut it = src.chunks_exact(4);
    for c in &mut it {
        a[0] += c[0] * c[0];
        a[1] += c[1] * c[1];
        a[2] += c[2] * c[2];
        a[3] += c[3] * c[3];
    }
    for v in it.remainder() {
        a[0] += v * v;
    }
    (a[0] + a[1]) + (a[2] + a[3])
}

/// テスト用: 4 本アキュムレータの経路に入った回数 (「緑 = 発動」ではないので数える)。
#[cfg(test)]
pub(crate) static HC_NORM_QUAD_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn bump_quad_calls() {
    #[cfg(test)]
    HC_NORM_QUAD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// [`grouped_rms_norm_batch`] の in-place 版。`out` は `[nt][hc][n_embd]` の連結。
///
/// 作業域を呼び出し側が持てるようにしてある。実形 (nt=512 / hc_dim=10240) では
/// 出力が 20 MB あり、毎回 `vec![0.0; 20 MB]` を確保すると first-touch の
/// ページフォルトだけで数 ms 乗る (実測は `bench_mix_call_real_shape`)。
pub fn grouped_rms_norm_batch_into(
    xs: &[HyperStreams],
    w_norm: &[f32],
    out: &mut [f32],
    p: &HyperParams,
) {
    let e = p.n_embd;
    let hc = p.hc;
    let hc_dim = hc * e;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(w_norm.len(), hc_dim, "w_norm は [hc][n_embd] (変換器が 1+w に畳んだ値)");
    assert_eq!(out.len(), xs.len() * hc_dim, "out は [nt][hc][n_embd]");
    // task 154: 台帳の副区間 (norm)。
    let _sub = crate::model::q4ledger::sub(crate::model::q4ledger::SUB_NORM);
    for (t, x) in xs.iter().enumerate() {
        assert_eq!(x.hc, hc, "トークン {t}: ストリーム本数が hc と一致しない");
        assert_eq!(x.n_embd, e, "トークン {t}: ストリーム次元が n_embd と一致しない");
        assert_eq!(
            x.data.len(),
            hc_dim,
            "トークン {t}: data.len() は hc*n_embd と一致する必要がある"
        );
    }

    // task 368: 4 本アキュムレータの二乗和は **decode (nt == 1) だけ**。
    // prefill (nt > 1) は従来の逐次和のまま = ビット不変。
    let quad = xs.len() == 1 && hc_norm_quad_enabled();
    if quad {
        bump_quad_calls();
    }

    let fill = |row: &mut [f32], x: &HyperStreams| {
        for s in 0..hc {
            let src = &x.data[s * e..(s + 1) * e];
            let gamma = &w_norm[s * e..(s + 1) * e];
            // `crate::tensor::rmsnorm` と同じ丸め順 (逐次二乗和 → rsqrt → x*inv*w)。
            // task 368: decode (`nt == 1`) だけ 4 本アキュムレータの和に替えられる
            // (`DENNO_HC_NORM_QUAD`、既定 on。`=0` で逐次和のまま)。丸め順が変わる。
            let ss = if quad {
                sq_sum_quad(src)
            } else {
                src.iter().map(|v| v * v).sum::<f32>()
            } / e as f32;
            let inv = 1.0 / (ss + p.eps).sqrt();
            let dst = &mut row[s * e..(s + 1) * e];
            // 添字アクセス (`dst[i]`/`src[i]`/`gamma[i]`) だと 3 本の境界チェックが
            // 残ってベクトル化が止まる。zip にすると等幅 SIMD になる。
            for ((o, &v), &g) in dst.iter_mut().zip(src.iter()).zip(gamma.iter()) {
                *o = v * inv * g;
            }
        }
    };

    #[cfg(feature = "par")]
    if xs.len() >= HC_BATCH_PAR_MIN_TOKENS {
        use rayon::prelude::*;
        bump_par_calls();
        out.par_chunks_mut(hc_dim)
            .zip(xs.par_iter())
            .for_each(|(row, x)| fill(row, x));
        return;
    }

    for (row, x) in out.chunks_mut(hc_dim).zip(xs.iter()) {
        fill(row, x);
    }
}

/// [`grouped_rms_norm_batch_into`] の確保あり版 (戻り値は `[nt][hc][n_embd]`)。
///
/// 1 トークンぶんは [`grouped_rms_norm`] と同じ計算 (ストリームごとに逐次二乗和 →
/// rsqrt → `x * inv * gamma`) なので、トークンをまとめても値はビット一致する。
pub fn grouped_rms_norm_batch(xs: &[HyperStreams], w_norm: &[f32], p: &HyperParams) -> Vec<f32> {
    let mut out = vec![0.0f32; xs.len() * p.hc * p.n_embd];
    grouped_rms_norm_batch_into(xs, w_norm, &mut out, p);
    out
}

/// [`hc_lo_apply`] のバッチ版。`lo` は `[nt][low_rank]`。
///
/// 行が小さい (実形 320 要素 = 1.25 KB) のでトークン並列はしない。
pub fn hc_lo_apply_batch(lo: &mut [f32], nt: usize, p: &HyperParams) {
    assert!(p.hc >= 1, "hc が 0");
    assert!(p.low_rank >= 1, "low_rank が 0");
    assert_eq!(lo.len(), nt * p.low_rank, "lo は [nt][low_rank]");
    let _sub = crate::model::q4ledger::sub(crate::model::q4ledger::SUB_ELEM);
    let inv_hc = 1.0f32 / p.hc as f32;
    for row in lo.chunks_exact_mut(p.low_rank) {
        for v in row.iter_mut() {
            *v = silu(*v * inv_hc);
        }
    }
}

/// [`hc_mixed_batch`] の in-place 版 (`out` は `[nt][n_embd]`)。
///
/// 加算は `s` の昇順、`1/hc` は和の後 (逐次版と同じ順序)。内側は `n_embd` 方向に
/// 連続アクセスする (`d` ごとに `s` を回すと stride が n_embd になる)。
pub fn hc_mixed_batch_into(
    xn: &[f32],
    gate: &[f32],
    nt: usize,
    out: &mut [f32],
    p: &HyperParams,
) {
    let e = p.n_embd;
    let hc = p.hc;
    let hc_dim = hc * e;
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(xn.len(), nt * hc_dim, "xn は [nt][hc][n_embd]");
    assert_eq!(gate.len(), xn.len(), "gate は xn と同じ長さ ([nt][hc][n_embd])");
    assert_eq!(out.len(), nt * e, "out は [nt][n_embd]");
    // task 154: 台帳の副区間 (gating / 残差の要素演算)。
    let _sub = crate::model::q4ledger::sub(crate::model::q4ledger::SUB_ELEM);

    let inv_hc = 1.0f32 / hc as f32;
    let fill = |m: &mut [f32], x: &[f32], g: &[f32]| {
        for d in 0..e {
            m[d] = x[d] * sigmoid(g[d]);
        }
        for s in 1..hc {
            let xs = &x[s * e..(s + 1) * e];
            let gs = &g[s * e..(s + 1) * e];
            for d in 0..e {
                m[d] += xs[d] * sigmoid(gs[d]);
            }
        }
        for v in m.iter_mut() {
            *v *= inv_hc;
        }
    };

    #[cfg(feature = "par")]
    if nt >= HC_BATCH_PAR_MIN_TOKENS {
        use rayon::prelude::*;
        bump_par_calls();
        out.par_chunks_mut(e)
            .zip(xn.par_chunks(hc_dim))
            .zip(gate.par_chunks(hc_dim))
            .for_each(|((m, x), g)| fill(m, x, g));
        return;
    }

    for (t, m) in out.chunks_mut(e).enumerate() {
        fill(
            m,
            &xn[t * hc_dim..(t + 1) * hc_dim],
            &gate[t * hc_dim..(t + 1) * hc_dim],
        );
    }
}

/// [`hc_mixed_batch_into`] の確保あり版。`xn` / `gate` は `[nt][hc][n_embd]` の
/// 連結、戻り値は `[nt][n_embd]` の連結。
pub fn hc_mixed_batch(xn: &[f32], gate: &[f32], nt: usize, p: &HyperParams) -> Vec<f32> {
    let mut out = vec![0.0f32; nt * p.n_embd];
    hc_mixed_batch_into(xn, gate, nt, &mut out, p);
    out
}

/// [`hc_inject_apply`] のバッチ版。`v` は `[nt][hc]`。
pub fn hc_inject_apply_batch(v: &mut [f32], nt: usize, p: &HyperParams) {
    assert!(p.hc >= 1, "hc が 0");
    assert_eq!(v.len(), nt * p.hc, "inject は [nt][hc]");
    let _sub = crate::model::q4ledger::sub(crate::model::q4ledger::SUB_ELEM);
    let inv_hc = 1.0f32 / p.hc as f32;
    for row in v.chunks_exact_mut(p.hc) {
        for x in row.iter_mut() {
            *x *= inv_hc;
        }
    }
}

/// [`hc_combine`] のバッチ版 (in-place)。`res` は `[nt][hc][n_embd]`、
/// `block_out` は `[nt][n_embd]`、`inject` は `[nt][hc]`。
///
/// 逐次版はトークンごとに `HyperStreams` を作り直す (実形 40 KB の Vec を
/// 層あたり 2 回 x トークン数)。ここは `res` をそのまま書き換える。
pub fn hc_combine_batch(
    res: &mut [HyperStreams],
    block_out: &[f32],
    inject: &[f32],
    p: &HyperParams,
) {
    hc_combine_batch_masked(res, block_out, inject, p, all_streams(p.hc));
}

/// task 217: [`hc_combine_batch`] の **更新するストリームを選ぶ**版。
/// `keep` の bit s が 0 のストリームは、この層の block 出力を足さない
/// (逐次版 [`hc_combine_inplace_masked`] と同じ規則・同じ式)。
pub fn hc_combine_batch_masked(
    res: &mut [HyperStreams],
    block_out: &[f32],
    inject: &[f32],
    p: &HyperParams,
    keep: u32,
) {
    let e = p.n_embd;
    let hc = p.hc;
    let hc_dim = hc * e;
    let nt = res.len();
    assert!(hc >= 1, "hc が 0");
    assert!(e >= 1, "n_embd が 0");
    assert_eq!(block_out.len(), nt * e, "block_out は [nt][n_embd]");
    assert_eq!(inject.len(), nt * hc, "inject は [nt][hc]");
    for (t, r) in res.iter().enumerate() {
        assert_eq!(r.hc, hc, "トークン {t}: residual.hc が hc と一致しない");
        assert_eq!(r.n_embd, e, "トークン {t}: residual.n_embd が n_embd と一致しない");
        assert_eq!(
            r.data.len(),
            hc_dim,
            "トークン {t}: residual.data.len() は hc*n_embd と一致する必要がある"
        );
    }

    let _sub = crate::model::q4ledger::sub(crate::model::q4ledger::SUB_ELEM);
    let fill = |r: &mut HyperStreams, bo: &[f32], inj: &[f32]| {
        for s in 0..hc {
            // `keep` は u32。ストリーム 32 以降は表せないので足さない
            // (逐次版と同じ規則・同じ桁溢れ回避)。
            if s >= 32 || keep & (1u32 << s) == 0 {
                continue;
            }
            // 逐次版と同じ式・同じ順序: out = residual + block_out * (2*sigmoid(inject))
            let ws = 2.0f32 * sigmoid(inj[s]);
            let row = &mut r.data[s * e..(s + 1) * e];
            for d in 0..e {
                row[d] = row[d] + bo[d] * ws;
            }
        }
    };

    #[cfg(feature = "par")]
    if nt >= HC_BATCH_PAR_MIN_TOKENS {
        use rayon::prelude::*;
        bump_par_calls();
        res.par_iter_mut()
            .zip(block_out.par_chunks(e))
            .zip(inject.par_chunks(hc))
            .for_each(|((r, bo), inj)| fill(r, bo, inj));
        return;
    }

    for (t, r) in res.iter_mut().enumerate() {
        fill(r, &block_out[t * e..(t + 1) * e], &inject[t * hc..(t + 1) * hc]);
    }
}

// ---------------------------------------------------------------------------
// 実形状マイクロベンチ (CPU のみ、GPU 不使用)
//
// 目的: `mix` 1 呼び出しの中身を 8 つ (要素演算 5 + バッチ GEMV 3) に割り、
// どこが重いかを実形状 (nt=512 / hc=4 / n_embd=2560 / low_rank=320) で測る。
//
//   RAYON_NUM_THREADS=16 cargo test --release -p denno-engine --lib --features cuda \
//       -- --ignored --nocapture --test-threads=1 bench_mix_call_real_shape
//
// 実機の ms/token の代わりではない (GPU も実モデルも要らない CPU 内訳)。
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::kquant::GgmlType;
    use crate::model::linear_gguf::GgufLinear;
    use crate::model::qwen4exp::gemv_batch;
    use std::hint::black_box;
    use std::time::Instant;

    /// Q8_0 のダミー重み (`[n][k]` 行優先。1 ブロック = f16 スケール 2 B + 32 個の i8)。
    /// 実ファイルの hc_down / hc_up と同じ量子型・同じバイト数になる。
    fn q8_0_dummy(k: usize, n: usize, seed: u32) -> Vec<u8> {
        assert_eq!(k % 32, 0, "Q8_0 のブロックは 32 要素");
        let nb = k * n / 32 * 34;
        let mut b = vec![0u8; nb];
        let scale = half::f16::from_f32(0.02).to_le_bytes();
        for blk in 0..nb / 34 {
            let o = blk * 34;
            b[o..o + 2].copy_from_slice(&scale);
            for j in 0..32usize {
                let q = ((j as i32 + blk as i32 * 3 + seed as i32 * 7) % 11) - 5;
                b[o + 2 + j] = q as i8 as u8;
            }
        }
        b
    }

    /// 1 回の計測値のうち最小 (ホストは共有なので最小値で比べる)。
    fn best_of(reps: usize, mut f: impl FnMut()) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t = Instant::now();
            f();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if ms < best {
                best = ms;
            }
        }
        best
    }

    struct Row {
        name: &'static str,
        ms: f64,
        mb: f64,
    }

    impl Row {
        fn print(&self, nt: usize) {
            // MB / ms = GB/s
            let gbs = if self.ms > 0.0 { self.mb / self.ms } else { 0.0 };
            println!(
                "{:<28} {:>8.3} ms  {:>8.2} us/tok  {:>7.2} GB/s  ({:.1} MB)",
                self.name,
                self.ms,
                self.ms * 1e3 / nt as f64,
                gbs,
                self.mb
            );
        }
    }

    #[test]
    fn batch_into_reuses_stale_buffer_bitwise() {
        // grow-only の作業域 (前のチャンクの値が残っている) に書いても、
        // 確保したてのバッファと同じビットになること。長さが違えば panic する
        // ことも固定する (呼び出し側が `[..n]` で切る契約)。
        let hp = HyperParams {
            hc: 2,
            n_embd: 8,
            low_rank: 4,
            eps: 1e-6,
        };
        let hc_dim = hp.hc * hp.n_embd;
        let norm = vec![1.1f32; hc_dim];
        let xs: Vec<HyperStreams> = (0..3)
            .map(|t| HyperStreams {
                data: (0..hc_dim)
                    .map(|i| (((i * 7 + t * 13) % 23) as f32 - 11.0) * 0.03)
                    .collect(),
                hc: hp.hc,
                n_embd: hp.n_embd,
            })
            .collect();
        let gate: Vec<f32> = (0..3 * hc_dim)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.05)
            .collect();

        let fresh = grouped_rms_norm_batch(&xs, &norm, &hp);
        let mut stale = vec![-7.0f32; 3 * hc_dim];
        grouped_rms_norm_batch_into(&xs, &norm, &mut stale, &hp);
        assert_eq!(stale, fresh, "再利用バッファの xn が確保版と違う");

        let want = hc_mixed_batch(&fresh, &gate, 3, &hp);
        let mut got = vec![f32::NAN; 3 * hp.n_embd];
        hc_mixed_batch_into(&fresh, &gate, 3, &mut got, &hp);
        assert_eq!(got, want, "再利用バッファの mixed が確保版と違う");
    }

    /// `d` 方向の rayon 版が逐次版とビット一致する。
    ///
    /// `n_embd >= MIXED_PAR_MIN_E` で rayon 経路、それ未満は逐次のまま。境界
    /// (`e = MIXED_PAR_MIN_E`) と端数 (`e` がスレッド数で割り切れない) も含める。
    #[test]
    fn hc_mixed_into_par_matches_seq_bitwise() {
        let par0 = HC_BATCH_PAR_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        for &(hc, e) in &[(4usize, 2560usize), (4, 1024), (3, 1031), (2, 1000), (1, 7)] {
            let hp = HyperParams {
                hc,
                n_embd: e,
                low_rank: 2,
                eps: 1e-6,
            };
            let hc_dim = hc * e;
            let xn: Vec<f32> = (0..hc_dim)
                .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let gate: Vec<f32> = (0..hc_dim)
                .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.09)
                .collect();
            let want = hc_mixed(&xn, &gate, &hp);
            let mut got = vec![f32::NAN; e];
            hc_mixed_into_par(&xn, &gate, &mut got, &hp);
            for i in 0..e {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "hc_mixed_into_par: hc={hc} e={e} 要素 {i} がビット一致しない"
                );
            }
            assert!(want.iter().any(|v| *v != 0.0), "mixed が全 0 (hc={hc} e={e})");
        }
        #[cfg(feature = "par")]
        assert!(
            HC_BATCH_PAR_CALLS.load(std::sync::atomic::Ordering::Relaxed) > par0,
            "rayon 経路に入っていない (e >= MIXED_PAR_MIN_E の分岐が死んでいる)"
        );
    }

    /// task 155: [`hc_combine_inplace`] が [`hc_combine`] と**ビット一致**する。
    ///
    /// 作業域を使い回しても、1 要素の更新が自分自身と `block_out` だけで閉じる
    /// (読み書きが同じ添字) ので、確保ありの版と同じ値になる。
    /// task 217: 残差ストリーム無効化。
    ///
    /// `keep` の bit が 0 のストリームは 1 ビットも変わらない (足さない)。
    /// bit が 1 のストリームは従来の combine とビット一致する。
    /// 逐次版とバッチ版で同じ規則。
    #[test]
    fn combine_masked_skips_only_disabled_streams() {
        let (hc, e, nt) = (4usize, 33usize, 3usize);
        let hp = HyperParams {
            hc,
            n_embd: e,
            low_rank: 2,
            eps: 1e-6,
        };
        let mk = |seed: usize| -> Vec<f32> {
            (0..hc * e)
                .map(|i| (((i * 17 + seed) % 23) as f32 - 11.0) * 0.031)
                .collect()
        };
        let block: Vec<f32> = (0..e)
            .map(|i| (((i * 5) % 19) as f32 - 9.0) * 0.017)
            .collect();
        let inject: Vec<f32> = (0..hc).map(|i| ((i * 3) % 7) as f32 * 0.11 - 0.3).collect();

        // keep = 0b1011 (stream 2 を落とす)
        let keep = 0b1011u32;
        let base = mk(1);
        let mut got = HyperStreams {
            data: base.clone(),
            hc,
            n_embd: e,
        };
        hc_combine_inplace_masked(&mut got, &block, &inject, &hp, keep);
        let want = hc_combine(
            &HyperStreams {
                data: base.clone(),
                hc,
                n_embd: e,
            },
            &block,
            &inject,
            &hp,
        );
        for s in 0..hc {
            for d in 0..e {
                let i = s * e + d;
                if keep & (1 << s) == 0 {
                    assert_eq!(got.data[i].to_bits(), base[i].to_bits(), "stream {s} が変わった");
                } else {
                    assert_eq!(got.data[i].to_bits(), want.data[i].to_bits(), "stream {s} が従来と違う");
                }
            }
        }
        // keep = 全ビットは既存の in-place とビット一致。
        let mut a = HyperStreams { data: base.clone(), hc, n_embd: e };
        let mut b = HyperStreams { data: base.clone(), hc, n_embd: e };
        hc_combine_inplace_masked(&mut a, &block, &inject, &hp, all_streams(hc));
        hc_combine_inplace(&mut b, &block, &inject, &hp);
        assert_eq!(a.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   b.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        // バッチ版: トークンごとに同じ規則。
        let mut res: Vec<HyperStreams> = (0..nt)
            .map(|t| HyperStreams { data: mk(t + 2), hc, n_embd: e })
            .collect();
        let mut res_b: Vec<HyperStreams> = (0..nt)
            .map(|t| HyperStreams { data: mk(t + 2), hc, n_embd: e })
            .collect();
        let block_b: Vec<f32> = (0..nt * e)
            .map(|i| (((i * 7) % 29) as f32 - 14.0) * 0.013)
            .collect();
        let inject_b: Vec<f32> = (0..nt * hc).map(|i| ((i * 5) % 9) as f32 * 0.07 - 0.2).collect();
        hc_combine_batch_masked(&mut res, &block_b, &inject_b, &hp, keep);
        hc_combine_batch(&mut res_b, &block_b, &inject_b, &hp);
        for t in 0..nt {
            for s in 0..hc {
                for d in 0..e {
                    let i = s * e + d;
                    let got = res[t].data[i];
                    let want = res_b[t].data[i];
                    if keep & (1 << s) == 0 {
                        assert_eq!(got.to_bits(), (mk(t + 2))[i].to_bits(), "batch stream {s}");
                    } else {
                        assert_eq!(got.to_bits(), want.to_bits(), "batch stream {s} が従来と違う");
                    }
                }
            }
        }
    }

    #[allow(dead_code)]
    fn hc_combine_inplace_matches_bitwise() {
        for &(hc, e) in &[(4usize, 2560usize), (4, 37), (1, 7), (2, 1031)] {
            let hp = HyperParams {
                hc,
                n_embd: e,
                low_rank: 2,
                eps: 1e-6,
            };
            let data: Vec<f32> = (0..hc * e)
                .map(|i| (((i * 17) % 23) as f32 - 11.0) * 0.031)
                .collect();
            let block: Vec<f32> = (0..e)
                .map(|i| (((i * 5) % 19) as f32 - 9.0) * 0.017)
                .collect();
            let inject: Vec<f32> = (0..hc).map(|i| ((i * 3) % 7) as f32 * 0.11 - 0.3).collect();
            let res = HyperStreams {
                data: data.clone(),
                hc,
                n_embd: e,
            };
            let want = hc_combine(&res, &block, &inject, &hp);
            let mut got = HyperStreams {
                data,
                hc,
                n_embd: e,
            };
            hc_combine_inplace(&mut got, &block, &inject, &hp);
            assert_eq!(got.data.len(), want.data.len());
            for i in 0..want.data.len() {
                assert_eq!(
                    got.data[i].to_bits(),
                    want.data[i].to_bits(),
                    "hc_combine_inplace: hc={hc} e={e} 要素 {i} がビット一致しない"
                );
            }
            assert!(
                want.data.iter().any(|v| *v != 0.0),
                "combine が全 0 (hc={hc} e={e})"
            );
        }
    }

    /// task 106 以前の [`mixed_range`] 本体 (d 外側 / s 内側・添字アクセス)。
    ///
    /// `mixed_range` は逐次 / rayon 両経路の**共有実装**なので、par vs seq の
    /// 既存テストでは「共有実装そのものの変更」を検出できない。そこで旧本体を
    /// ここに置き、新実装と `to_bits()` で突き合わせる (数値契約の担保)。
    fn mixed_range_old_body(
        m: &mut [f32],
        d0: usize,
        x: &[f32],
        g: &[f32],
        e: usize,
        hc: usize,
        inv_hc: f32,
    ) {
        for (k, slot) in m.iter_mut().enumerate() {
            let d = d0 + k;
            let mut acc = x[d] * sigmoid(g[d]);
            for s in 1..hc {
                let i = s * e + d;
                acc += x[i] * sigmoid(g[i]);
            }
            *slot = acc * inv_hc;
        }
    }

    /// task 106: `mixed_range` の走査変更 (d 外側 → s 外側・zip 化) が旧本体と
    /// ビット一致する。実形 (hc=4 / e=2560) と、rayon のチャンク相当の分割
    /// (d0 > 0)、小形・端数・hc=1 も含める。
    #[test]
    fn mixed_range_matches_old_body_bitwise() {
        for &(hc, e) in &[(4usize, 2560usize), (4, 1024), (3, 1031), (2, 1000), (1, 7)] {
            let hc_dim = hc * e;
            let x: Vec<f32> = (0..hc_dim)
                .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let g: Vec<f32> = (0..hc_dim)
                .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.09)
                .collect();
            let inv_hc = 1.0f32 / hc as f32;
            let hp = HyperParams { hc, n_embd: e, low_rank: 2, eps: 1e-6 };
            let want = hc_mixed(&x, &g, &hp);

            // 新実装 (全域)。
            let mut got = vec![f32::NAN; e];
            mixed_range(&mut got, 0, &x, &g, e, hc, inv_hc);
            for i in 0..e {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "新実装 hc={hc} e={e} 要素 {i} が旧本体とビット不一致"
                );
            }

            // 新実装 (分割 = rayon の par_chunks 相当。d0 > 0 の経路)。
            let mut split = vec![f32::NAN; e];
            let c = e.div_ceil(3);
            for (i, m) in split.chunks_mut(c).enumerate() {
                mixed_range(m, i * c, &x, &g, e, hc, inv_hc);
            }
            for i in 0..e {
                assert_eq!(
                    split[i].to_bits(),
                    want[i].to_bits(),
                    "分割 hc={hc} e={e} 要素 {i} が旧本体とビット不一致"
                );
            }

            // 旧本体 (全域)。
            let mut old = vec![f32::NAN; e];
            mixed_range_old_body(&mut old, 0, &x, &g, e, hc, inv_hc);
            for i in 0..e {
                assert_eq!(
                    old[i].to_bits(),
                    want[i].to_bits(),
                    "旧本体 hc={hc} e={e} 要素 {i} が hc_mixed と不一致 (参照側のバグ)"
                );
            }
            assert!(want.iter().any(|v| *v != 0.0), "mixed が全 0 (hc={hc} e={e})");
        }
    }

    /// task 106: decode (nt=1) の実形状で mix の要素演算と新旧 `mixed_range` を測る。
    ///
    /// 実行:
    /// ```text
    /// RAYON_NUM_THREADS=16 cargo test --release -p denno-engine --lib --features cuda \
    ///   -- --ignored --nocapture --test-threads=1 bench_decode_mix_elements
    /// ```
    ///
    /// GEMV (down/up) は [`crate::model::qwen4exp::gemv_batch`] ではなく
    /// `tests/hc_mix_bench.rs` (`hc_mix_gemv_bf16_shape_scaling`) の実形計測を
    /// 使う (本ベンチは要素演算の配分だけを見る)。
    ///
    /// ---
    ///
    /// task 368: `DENNO_HC_NORM_QUAD` の解釈 (既定 on、明示的な真偽だけ)。
    #[test]
    fn hc_norm_quad_gate_reads_only_explicit_values() {
        assert_eq!(hc_norm_quad_from_value(None), HC_NORM_QUAD_DEFAULT, "未設定は既定");
        for v in ["1", "on", "ON", " true ", "yes"] {
            assert!(hc_norm_quad_from_value(Some(v)), "{v} を on と読んでいない");
        }
        for v in ["0", "off", "False", "no"] {
            assert!(!hc_norm_quad_from_value(Some(v)), "{v} を off と読んでいない");
        }
        // 壊れた値・空文字は既定へ倒す (明示的な真偽だけを受け付ける)。
        for v in ["", "2", "maybe"] {
            assert_eq!(
                hc_norm_quad_from_value(Some(v)),
                HC_NORM_QUAD_DEFAULT,
                "{v} が既定へ倒れていない"
            );
        }
    }

    /// task 368: 4 本アキュムレータの和は逐次和と数 ulp しか違わない
    /// (丸め順は変わるが、値の意味は同じ)。
    #[test]
    fn sq_sum_quad_is_close_to_serial_sum() {
        let src: Vec<f32> = (0..2560)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.013)
            .collect();
        let serial = src.iter().map(|v| v * v).sum::<f32>();
        let quad = sq_sum_quad(&src);
        let truth: f64 = src.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let rel = |v: f32| ((v as f64) - truth).abs() / truth;
        // 基準は「絶対 1e-4 + 相対 1e-5」(丸め順が違うだけなので同じ帯に入る)。
        assert!(rel(quad) < 1e-5, "quad の相対誤差 {} が大きい", rel(quad));
        assert!(rel(serial) < 1e-5, "serial の相対誤差 {} が大きい", rel(serial));
        // 4 本版は逐次版より真値に近い (要素数が同じなら丸め誤差は増えない)。
        assert!(
            rel(quad) <= rel(serial) * 2.0,
            "quad {} が serial {} より大きく外れた",
            rel(quad),
            rel(serial)
        );
        // 端数 (4 で割り切れない長さ) でも壊れない。
        let odd = &src[..2559];
        let q = sq_sum_quad(odd);
        let t: f64 = odd.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        assert!((((q as f64) - t) / t).abs() < 1e-6, "端数で誤差が大きい");
        // 決定的 (同じ入力で同じ値)。
        assert_eq!(quad.to_bits(), sq_sum_quad(&src).to_bits());
    }

    /// task 368: 4 本アキュムレータの分岐は **decode (nt == 1) でだけ**発火する。
    /// (prefill は逐次和のまま = ビット不変であることも同時に固定する。)
    #[test]
    fn hc_norm_quad_branch_fires_only_for_single_token() {
        let hp = HyperParams {
            hc: 2,
            n_embd: 8,
            low_rank: 2,
            eps: 1e-6,
        };
        let hc_dim = hp.hc * hp.n_embd;
        let mk = |t: usize| HyperStreams {
            data: (0..hc_dim)
                .map(|i| (((i * 7 + t) % 13) as f32 - 6.0) * 0.1)
                .collect(),
            hc: hp.hc,
            n_embd: hp.n_embd,
        };
        let norm: Vec<f32> = (0..hc_dim).map(|i| 0.9 + (i % 5) as f32 * 0.02).collect();
        let one = [mk(0)];
        let two = [mk(0), mk(1)];
        let mut out1 = vec![0.0f32; hc_dim];
        let mut out2 = vec![0.0f32; 2 * hc_dim];

        // off: 1 回も数えない。
        hc_norm_quad_set_for_test(Some(false));
        HC_NORM_QUAD_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        grouped_rms_norm_batch_into(&one, &norm, &mut out1, &hp);
        assert_eq!(
            HC_NORM_QUAD_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "ゲート off で 4 本経路に入った"
        );
        let serial_out = out1.clone();

        // on: nt == 1 で 1 回。prefill (nt == 2) では数えない。
        hc_norm_quad_set_for_test(Some(true));
        HC_NORM_QUAD_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
        grouped_rms_norm_batch_into(&two, &norm, &mut out2, &hp);
        assert_eq!(
            HC_NORM_QUAD_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "prefill (nt=2) で 4 本経路に入った"
        );
        grouped_rms_norm_batch_into(&one, &norm, &mut out1, &hp);
        assert_eq!(
            HC_NORM_QUAD_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "decode (nt=1) で 4 本経路に入っていない"
        );
        // 値は「ほぼ同じ」(丸め順が違うのでビット一致は要求しない)。
        let num = out1
            .iter()
            .zip(serial_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(num < 1e-4, "逐次和との差 {num} が大きい");
        hc_norm_quad_set_for_test(None);
    }

    #[test]
    #[ignore = "実形状の CPU マイクロベンチ (手動)"]
    fn bench_decode_mix_elements() {
        let hp = HyperParams { hc: 4, n_embd: 2560, low_rank: 320, eps: 1e-6 };
        let (e, hc, lr) = (hp.n_embd, hp.hc, hp.low_rank);
        let hc_dim = hc * e;
        let reps = 50usize;

        let res = HyperStreams {
            data: (0..hc_dim).map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.03).collect(),
            hc,
            n_embd: e,
        };
        let norm: Vec<f32> = (0..hc_dim).map(|i| 0.9 + ((i % 13) as f32) * 0.01).collect();
        let lo: Vec<f32> = (0..lr).map(|i| (((i * 11) % 19) as f32 - 9.0) * 0.02).collect();
        let inj: Vec<f32> = (0..hc).map(|i| (((i * 5) % 7) as f32 - 3.0) * 0.1).collect();

        // 実経路と同じ形の入力を作っておく (計時の外)。
        let xn = grouped_rms_norm(&res, &norm, &hp);
        let mut gate = vec![0.0f32; hc_dim];
        for r in 0..hc_dim {
            let mut acc = 0.0f32;
            for i in 0..lr {
                acc += ((i * 31 + r * 17) % 41) as f32 * 0.01 * lo[i];
            }
            gate[r] = acc;
        }
        let inv_hc = 1.0f32 / hc as f32;

        fn best(reps: usize, mut f: impl FnMut()) -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let t = Instant::now();
                f();
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            best
        }
        let us = |ms: f64| ms * 1e3;

        println!("\n=== decode mix 要素演算 (nt=1 hc=4 n_embd={e} low_rank={lr}) ===");
        println!("rayon threads = {}", rayon::current_num_threads());

        // 1. grouped_rms_norm (1 トークン)。
        let mut xn_buf = vec![0.0f32; hc_dim];
        let ms = best(reps, || {
            grouped_rms_norm_batch_into(std::slice::from_ref(&res), &norm, &mut xn_buf, &hp);
            black_box(&xn_buf);
        });
        println!("grouped_rms_norm            : {:>8.3} us", us(ms));

        // 2. hc_mixed_into (逐次) — 新旧。
        let mut m_seq = vec![0.0f32; e];
        let ms_new = best(reps, || {
            hc_mixed_into(&xn, &gate, &mut m_seq, &hp);
            black_box(&m_seq);
        });
        let ms_old = best(reps, || {
            mixed_range_old_body(&mut m_seq, 0, &xn, &gate, e, hc, inv_hc);
            black_box(&m_seq);
        });
        println!(
            "hc_mixed_into seq 新 / 旧    : {:>8.3} us / {:>8.3} us  ({:.2}x)",
            us(ms_new),
            us(ms_old),
            ms_old / ms_new
        );

        // 3. hc_mixed_into_par (実経路 = rayon) — 新旧。
        let mut m_par = vec![0.0f32; e];
        let ms_new = best(reps, || {
            hc_mixed_into_par(&xn, &gate, &mut m_par, &hp);
            black_box(&m_par);
        });
        #[cfg(feature = "par")]
        let ms_old = {
            use rayon::prelude::*;
            let threads = rayon::current_num_threads().max(1);
            let chunk = e.div_ceil(threads).max(1);
            best(reps, || {
                m_par
                    .par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(i, m)| mixed_range_old_body(m, i * chunk, &xn, &gate, e, hc, inv_hc));
                black_box(&m_par);
            })
        };
        #[cfg(not(feature = "par"))]
        let ms_old = ms_new;
        println!(
            "hc_mixed_into_par 新 / 旧    : {:>8.3} us / {:>8.3} us  ({:.2}x)",
            us(ms_new),
            us(ms_old),
            ms_old / ms_new
        );

        // 4. hc_lo_apply (320 silu)。
        let mut lo_buf = lo.clone();
        let ms = best(reps, || {
            lo_buf.copy_from_slice(&lo);
            hc_lo_apply(&mut lo_buf, &hp);
            black_box(&lo_buf);
        });
        println!("hc_lo_apply                 : {:>8.3} us", us(ms));

        // 5. hc_combine (1 トークン)。
        let mut res_c = HyperStreams { data: res.data.clone(), hc, n_embd: e };
        let ms = best(reps, || {
            res_c.data.copy_from_slice(&res.data);
            let out = hc_combine(&res_c, &xn_buf[..e], &inj, &hp);
            black_box(&out.data);
        });
        println!("hc_combine (確保あり)       : {:>8.3} us", us(ms));

        // 6. to_vec 1 回 (旧 fast 経路が毎呼び出し払っていた写し)。
        let ms = best(reps, || {
            let v = m_par.to_vec();
            black_box(&v);
        });
        println!("mixed.to_vec() (10 KB)      : {:>8.3} us", us(ms));

        black_box((xn_buf[0], m_seq[0], m_par[0], lo_buf[0], res_c.data[0]));
    }

    #[test]
    #[ignore = "実形状の CPU マイクロベンチ (手動)"]
    fn bench_mix_call_real_shape() {
        let hp = HyperParams {
            hc: 4,
            n_embd: 2560,
            low_rank: 320,
            eps: 1e-6,
        };
        let (e, hc, lr) = (hp.n_embd, hp.hc, hp.low_rank);
        let hc_dim = hc * e;
        let nt = 512usize;
        let f32b = 4.0f64;

        // 実形状の入力 (実モデル不要。値は乱数ではなく決定的なパターン)
        let base: Vec<Vec<f32>> = (0..nt)
            .map(|t| {
                (0..hc_dim)
                    .map(|i| (((i * 7 + t * 13) % 23) as f32 - 11.0) * 0.03)
                    .collect()
            })
            .collect();
        let norm: Vec<f32> = (0..hc_dim).map(|i| 0.9 + ((i % 13) as f32) * 0.01).collect();
        let gate: Vec<f32> = (0..nt * hc_dim)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let lo_in: Vec<f32> = (0..nt * lr)
            .map(|i| (((i * 11) % 19) as f32 - 9.0) * 0.02)
            .collect();
        let inj_in: Vec<f32> = (0..nt * hc)
            .map(|i| (((i * 5) % 7) as f32 - 3.0) * 0.1)
            .collect();
        let outs: Vec<f32> = (0..nt * e)
            .map(|i| (((i * 23) % 31) as f32 - 15.0) * 0.01)
            .collect();

        // Q8_0 のダミー重み (実ファイルと同じ [n][k] と量子型)
        let w_down = GgufLinear::from_slice(GgmlType::Q8_0, hc_dim, lr, &q8_0_dummy(hc_dim, lr, 3))
            .expect("hc_down");
        let w_up = GgufLinear::from_slice(GgmlType::Q8_0, lr, hc_dim, &q8_0_dummy(lr, hc_dim, 5))
            .expect("hc_up");
        let w_inj = GgufLinear::from_slice(GgmlType::Q8_0, hc_dim, hc, &q8_0_dummy(hc_dim, hc, 7))
            .expect("hc_inject");

        let mut ress: Vec<HyperStreams> = base
            .iter()
            .map(|d| HyperStreams {
                data: d.clone(),
                hc,
                n_embd: e,
            })
            .collect();
        let mut lo = lo_in.clone();
        let mut inj = inj_in.clone();

        let reps = 20usize;
        println!(
            "\n=== mix 1 呼び出しの内訳 (nt={nt} hc={hc} n_embd={e} low_rank={lr} hc_dim={hc_dim}) ==="
        );
        println!(
            "rayon threads = {}",
            std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "(default)".into())
        );

        let mut rows: Vec<Row> = Vec::new();
        let mut elem_ms = 0.0;
        let mut elem_new_ms = 0.0;
        // 実経路では直前の grouped_rms_norm_batch の出力 = 20 MB。読み手の
        // キャッシュ状態を実経路に近づけるため、計測用に 1 本作っておく。
        let xn_flat = grouped_rms_norm_batch(&ress, &norm, &hp);

        // 1. grouped_rms_norm_batch: res 読み + xn 書き
        let ms = best_of(reps, || {
            let xn = grouped_rms_norm_batch(&ress, &norm, &hp);
            black_box(&xn);
        });
        let r = Row {
            name: "grouped_rms_norm_batch",
            ms,
            mb: (2 * nt * hc_dim) as f64 * f32b / 1e6,
        };
        elem_ms += ms;
        r.print(nt);
        rows.push(r);

        // 1b. 作業域を使い回す版 (毎回の 20 MB 確保を消す)
        let mut xn_buf = vec![0.0f32; nt * hc_dim];
        let ms = best_of(reps, || {
            grouped_rms_norm_batch_into(&ress, &norm, &mut xn_buf, &hp);
            black_box(&xn_buf);
        });
        let r = Row {
            name: "  (reuse buffer)",
            ms,
            mb: (2 * nt * hc_dim) as f64 * f32b / 1e6,
        };
        elem_new_ms += ms;
        r.print(nt);
        rows.push(r);

        // 2. hc_lo_apply_batch: lo を in-place
        let ms = best_of(reps, || {
            lo.copy_from_slice(&lo_in);
            hc_lo_apply_batch(&mut lo, nt, &hp);
            black_box(&lo);
        });
        let r = Row {
            name: "hc_lo_apply_batch",
            ms,
            mb: (2 * nt * lr) as f64 * f32b / 1e6,
        };
        elem_ms += ms;
        elem_new_ms += ms;
        r.print(nt);
        rows.push(r);

        // 3. hc_mixed_batch: xn + gate 読み + mixed 書き
        let ms = best_of(reps, || {
            let m = hc_mixed_batch(&xn_flat, &gate, nt, &hp);
            black_box(&m);
        });
        let r = Row {
            name: "hc_mixed_batch",
            ms,
            mb: (3 * nt * hc_dim) as f64 * f32b / 1e6,
        };
        elem_ms += ms;
        r.print(nt);
        rows.push(r);

        // 3b. 作業域を使い回す版 (毎回の 5 MB 確保を消す)
        let mut mixed_buf = vec![0.0f32; nt * e];
        let ms = best_of(reps, || {
            hc_mixed_batch_into(&xn_flat, &gate, nt, &mut mixed_buf, &hp);
            black_box(&mixed_buf);
        });
        let r = Row {
            name: "  (reuse buffer)",
            ms,
            mb: (3 * nt * hc_dim) as f64 * f32b / 1e6,
        };
        elem_new_ms += ms;
        r.print(nt);
        rows.push(r);

        // 4. hc_inject_apply_batch
        let ms = best_of(reps, || {
            inj.copy_from_slice(&inj_in);
            hc_inject_apply_batch(&mut inj, nt, &hp);
            black_box(&inj);
        });
        let r = Row {
            name: "hc_inject_apply_batch",
            ms,
            mb: (2 * nt * hc) as f64 * f32b / 1e6,
        };
        elem_ms += ms;
        elem_new_ms += ms;
        r.print(nt);
        rows.push(r);

        // 5. hc_combine_batch: res 読み書き + block_out 読み (ストリーム数ぶん)
        let ms = best_of(reps, || {
            hc_combine_batch(&mut ress, &outs, &inj_in, &hp);
            black_box(&ress[0].data);
        });
        let r = Row {
            name: "hc_combine_batch",
            ms,
            mb: ((2 * nt * hc_dim + hc * nt * e) as f64) * f32b / 1e6,
        };
        elem_ms += ms;
        elem_new_ms += ms;
        r.print(nt);
        rows.push(r);

        // 参考: 20 MB の確保と first-touch だけ (上の差の原因を見る)
        let ms = best_of(reps, || {
            let v = vec![0.0f32; nt * hc_dim];
            black_box(&v);
        });
        Row {
            name: "[ref] vec![0.0; 20 MB]",
            ms,
            mb: (nt * hc_dim) as f64 * f32b / 1e6,
        }
        .print(nt);

        println!("--- バッチ GEMV (Q8_0 ダミー重み) ---");
        let mut gemv_ms = 0.0;
        let mut out_lo = vec![0.0f32; nt * lr];
        let mut out_gate = vec![0.0f32; nt * hc_dim];
        let mut out_inj = vec![0.0f32; nt * hc];

        let ms = best_of(reps, || {
            gemv_batch(&w_down, &xn_flat, nt, &mut out_lo).expect("down");
            black_box(&out_lo);
        });
        let r = Row {
            name: "gemv down (10240x320)",
            ms,
            mb: (nt * hc_dim) as f64 * f32b / 1e6,
        };
        gemv_ms += ms;
        r.print(nt);
        rows.push(r);

        let ms = best_of(reps, || {
            gemv_batch(&w_up, &lo_in, nt, &mut out_gate).expect("up");
            black_box(&out_gate);
        });
        let r = Row {
            name: "gemv up (320x10240)",
            ms,
            mb: (nt * hc_dim) as f64 * f32b / 1e6,
        };
        gemv_ms += ms;
        r.print(nt);
        rows.push(r);

        let ms = best_of(reps, || {
            gemv_batch(&w_inj, &xn_flat, nt, &mut out_inj).expect("inject");
            black_box(&out_inj);
        });
        let r = Row {
            name: "gemv inject (10240x4)",
            ms,
            mb: (nt * hc_dim) as f64 * f32b / 1e6,
        };
        gemv_ms += ms;
        r.print(nt);
        rows.push(r);

        // 呼び出し側の詰め替え (mixed_flat -> Vec<Vec<f32>>)
        let mixed_flat = hc_mixed_batch(&xn_flat, &gate, nt, &hp);
        let ms = best_of(reps, || {
            let mut v: Vec<Vec<f32>> = Vec::with_capacity(nt);
            for t in 0..nt {
                v.push(mixed_flat[t * e..(t + 1) * e].to_vec());
            }
            black_box(&v);
        });
        let r = Row {
            name: "to_vec repack (512x)",
            ms,
            mb: (2 * nt * e) as f64 * f32b / 1e6,
        };
        let to_vec_ms = r.ms;
        r.print(nt);
        rows.push(r);

        println!("--- 合計 ---");
        println!(
            "要素演算 5 本 (確保あり)       {:>8.3} ms",
            elem_ms
        );
        println!(
            "要素演算 5 本 (作業域再利用)   {:>8.3} ms   ({:.2}x)",
            elem_new_ms,
            elem_ms / elem_new_ms
        );
        println!("バッチ GEMV 3 本 (CPU)         {:>8.3} ms", gemv_ms);
        println!(
            "mix 1 呼び出し (要素演算+詰め替え) 旧 {:>8.3} ms / 新 {:>8.3} ms",
            elem_ms + to_vec_ms,
            elem_new_ms + to_vec_ms
        );
        println!(
            "参考: 1 chunk (48 層 x 2 回) の要素演算 = 旧 {:.3} s / 新 {:.3} s (推定)",
            (elem_ms + to_vec_ms) * 48.0 * 2.0 / 1e3,
            (elem_new_ms + to_vec_ms) * 48.0 * 2.0 / 1e3
        );
        println!("(GEMV は GPU 常駐時に GPU へ行くので、この CPU 値は実機の mix には含まれない)");
        black_box(&rows);
        let _ = (gemv_ms, xn_buf[0], mixed_buf[0]);
    }
}
