//! MoE expert のスライス切り出しと GEMV (P-MOE-B1)。
//!
//! 出典: expert テンソルの配置 (`ne = [n_in, n_out, n_expert]`) と量子型の使い分けは
//! llama.cpp `src/models/qwen4exp.cpp` (commit `d854d98`、2026-10-26 取得、
//! MIT License, Copyright (c) 2023-2026 The ggml authors) を参照した。
//! 本ファイルは Rust による再実装であり、逐語コピーは含まない。
//! 行のデコードは本リポジトリの `kquant.rs` (同じく MIT 由来) を再利用している。
//! ライセンス台帳は `docs/history/80_licenses.md`。
//!
//! Flash-Next 系の expert テンソルは GGUF 上で 3 次元 (`ne = [n_in, n_out, n_expert]`、
//! ne[0] が最内 = 行長) で、1 ファイルに全 expert ぶんが連結されている。
//! 1 トークンで使うのは各層 top-k 個だけなので、expert 単位でバイト範囲を切り出して
//! GEMV する経路が要る。ここに置くのはその **CPU 参照実装**だけで、
//! GPU カーネルのビット一致比較の基準になる。推論経路には接続しない。
//!
//! 契約:
//!
//! - 対象量子型は実ファイルで使われている 4 種のみ
//!   (**Q4_K / Q5_K / Q5_1 / Q8_0**)。それ以外は `Err`。黙って別経路に落とさない。
//! - 行のデ量子化は [`crate::kquant::dequant_row_into`] そのものを使う
//!   ([`crate::kquant::dequant_row`] は同じ本体に `Vec` を渡すだけなので値は同一)。
//! - **スカラー経路** ([`expert_gemv_scalar`]) の内積は `0..n_in` の昇順に逐次加算。
//!   SIMD 化・分割アキュムレータ・FMA 化をしない。
//!   Rust は既定で浮動小数の再結合を許さないので、素直な `acc += w[i] * x[i]` は
//!   丸め順序が固定される (これがビット一致の根拠)。GPU カーネルとの比較相手はこちら。
//! - **Q4_K だけ**は AVX2+FMA の融合カーネル ([`gemv_q4k_avx2`]) を持つ。行を f32 に
//!   展開せず、144 バイトの量子化ブロックから直接 FMA で内積を取る。累積順が変わるので
//!   スカラー経路とはビット一致しない (相対 1e-5 / 絶対 1e-4 以内)。
//!   実行時に `is_x86_feature_detected!` で判定し、AVX2/FMA が無ければスカラーへ落ちる。
//! - **decode (M=1) 専用**に、活性を 32 要素ブロックで int8 にして `vpdpbusd` で
//!   積む経路を持つ ([`expert_gemv_any_vnni`])。Q4_K / Q5_1 / Q8_0 が対象で、
//!   `DENNO_GEMV_VNNI=1` のときだけ [`expert_gemv_any`] の代わりに使われる
//!   (既定 off。活性を量子化するので f32 経路とはビット一致しない)。
//! - 行バッファは 1 本だけ確保して行ごとに使い回す (行ごとに `Vec` を作らない)。

use anyhow::{bail, Result};

use crate::kquant::{dequant_row_into, GgmlType};

/// 1 expert ぶんのバイト範囲 (テンソル先頭からの相対)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlice {
    /// テンソルのデータ先頭からのオフセット (バイト)
    pub off: usize,
    /// 1 expert ぶんのバイト数
    pub len: usize,
}

impl ExpertSlice {
    /// `ne = [n_in, n_out, n_expert]` の expert テンソルから expert `e` の範囲を返す。
    ///
    /// `off = e * n_out * row_bytes(n_in, ty)`、`len = n_out * row_bytes(n_in, ty)`。
    /// メモリ上は expert が最外なので、expert のバイト列は連続する。
    pub fn new(ty: GgmlType, n_in: usize, n_out: usize, n_expert: usize, e: usize) -> Result<Self> {
        let rb = row_bytes(ty, n_in)?;
        if n_out == 0 {
            bail!("n_out が 0 (行が無い)");
        }
        if n_expert == 0 {
            bail!("n_expert が 0");
        }
        if e >= n_expert {
            bail!("expert index {} が範囲外 (n_expert={})", e, n_expert);
        }
        let len = n_out
            .checked_mul(rb)
            .ok_or_else(|| anyhow::anyhow!("1 expert のバイト数が usize を溢れる (n_out={})", n_out))?;
        let off = e
            .checked_mul(len)
            .ok_or_else(|| anyhow::anyhow!("expert offset が usize を溢れる (e={})", e))?;
        // task 3252: 範囲の終端 (off + len) も usize で表せることをここで保証する。
        // [`ExpertSlice::end`] は「テンソル長を超えていないか」の境界検査に使われる
        // ので、終端が溢れて wrap すると検査そのものが 0 に化ける (範囲外の expert を
        // 通してしまう)。検証済みの GGUF 次元では起きないが、境界計算の側で閉じる。
        off.checked_add(len).ok_or_else(|| {
            anyhow::anyhow!(
                "expert 範囲の終端 off+len が usize を溢れる (e={}, len={})",
                e,
                len
            )
        })?;
        Ok(ExpertSlice { off, len })
    }

    /// 範囲の終端 (排他)。テンソル総バイト数以下であることを呼び出し側で確認する。
    pub fn end(&self) -> usize {
        self.off + self.len
    }
}

/// 1 行 (`n_in` 要素) あたりのバイト数。`n_in` は量子型のブロックサイズで割り切れる必要がある。
///
/// **型の許可制はしない** (2026-10-31): 融合カーネルを使うかどうかは
/// [`expert_gemv_inner`] / [`gemm_rows`] の型一致で決まり、それ以外の型は
/// `dequant_row_into` を 1 ブロックずつ呼ぶスカラー経路に落ちる。IQ 系や Q2_0 の
/// ような「融合カーネルが無い型」でも動かせるようにここは通す
/// (Swift 1.5 の GGUF は expert が IQ2_S / Q2_0 で、以前はここで弾かれていた)。
pub fn row_bytes(ty: GgmlType, n_in: usize) -> Result<usize> {
    let bs = ty.blck_size();
    let ts = ty.type_size();
    if bs == 0 || ts == 0 {
        bail!("ブロックサイズ/型サイズが 0 の量子型: {:?}", ty);
    }
    if n_in == 0 {
        bail!("n_in が 0");
    }
    if bs == 0 || n_in % bs != 0 {
        bail!("n_in={} がブロックサイズ {} で割り切れない (端数は扱わない)", n_in, bs);
    }
    // task 3272: `(n_in/bs)*ts` は usize で溢れうる (Q8_0 は ts>bs)。
    (n_in / bs)
        .checked_mul(ts)
        .ok_or_else(|| anyhow::anyhow!("1 行のバイト数が usize を溢れる (n_in={n_in}, ty={ty:?})"))
}

/// 内積 (f32 逐次加算・`0..n` 昇順)。
///
/// ビット一致の基準なので分割アキュムレータや FMA 化をしない
/// (`#[inline(never)]` は最適化で演算列が畳まれないようにするための目印)。
#[inline(never)]
fn dot_seq(w: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = 0.0f32;
    for i in 0..x.len() {
        acc += w[i] * x[i];
    }
    acc
}

/// `kquant::get_scale_min_k4` と同じ式 (あちらは非公開なので写しを持つ)。
///
/// `q` は Q4_K ブロックの `scales[12]`。戻り値は `(scale, min)`。
/// 値が一致することは `q4k_fused_matches_scalar_within_tolerance` が
/// スカラー経路との突き合わせで間接的に固定している。
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// 32 要素ごとの `x` の和。Q4_K の最小値項 `Σ m*x` は `x` だけで決まるので、
/// 行ループの外で 1 回だけ作って使い回す (行ごとに作り直さない)。
fn group_sums_32(x: &[f32]) -> Vec<f32> {
    let mut v = Vec::with_capacity(x.len() / 32);
    for c in x.chunks_exact(32) {
        let mut s = 0.0f32;
        for &e in c {
            s += e;
        }
        v.push(s);
    }
    v
}

/// Q4_K 融合カーネルが実行時に使えるか (x86_64 + AVX2 + FMA)。
pub fn q4k_fused_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `DENNO_Q4_DETERMINISTIC` の値の解釈 (純関数)。**既定 off**。
///
/// 真偽の綴りは `1` / `true` / `on` / `yes` (大小文字を問わない) だけを真とする。
/// 空文字・その他の値は偽 (= 従来どおり融合カーネル)。
pub fn q4_det_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static Q4_DET_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// task 810: Q4 系 (UD-Q4_K_XL) の expert GEMV を**載っている場所に依らず**
/// 同じ丸め順にする決定論モード。
///
/// # 何が揺れていたか
///
/// decode では VRAM に載っている expert は CUDA の順序 (1 行 = 1 スレッドが
/// `i` 昇順に f32 で `acc += y * x[i]`、`-fmad=false`。`kernels_moe*.cu` の契約)
/// で、載っていない expert は CPU の AVX2 融合カーネル (8 レーン累積 + `Σ_32 x`
/// の min 項) で計算される。後者だけが `i` 昇順でないため、ラウンド間で expert の
/// 常駐状態 (= VRAM / page cache の温まり方) が変わると最下位ビットがずれ、
/// 同じプロンプトでも md5 が変わる (2026-11-24 の標準ベンチで Q3 = 全ラウンド一致、
/// Q4 = 不一致だった原因)。
///
/// # on で何をするか
///
/// 1. CPU: Q4_K / Q5_K の融合カーネル (1 行版と prefill バッチ版) を通さず、
///    `gemv_scalar_body` (= `dot_seq` の `i` 昇順) にする。CUDA の v2 カーネルは
///    この順序とビット一致する (`cuda_moe_gemv_v2_bit_exact_vs_cpu` が契約)。
///    Q5_1 / Q6_K は元からスカラーなので何もしない (Q6_K に CUDA カーネルは無い)。
/// 2. GPU: GEMV モードを v2 に固定し (`DENNO_GEMV_V3` / `DENNO_GEMV_FP16` を無視)、
///    warp 木和の高速 seg カーネル (`DENNO_SEG_K`) と層一括の seg 経路
///    (`DENNO_SEG_LAYER`) を止める。どちらも CPU とビット一致しない経路。
///    残る per-expert の v2 と層一括の旧カーネル (`kernels_moe_batch.cu`) は
///    どちらも `i` 昇順で、CPU スカラーとビット一致する。
///
/// 既定 off。数値 (下位ビット) が変わるので、A/B と切り戻しのために env で戻せる
/// ようにしてある。コストは推定で「CPU ミスの GEMV がベクトル化を失う」ぶん。
pub fn q4_deterministic_enabled() -> bool {
    #[cfg(test)]
    match Q4_DET_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| q4_det_from_value(std::env::var("DENNO_Q4_DETERMINISTIC").ok().as_deref()))
}

/// テスト専用: 決定論モードの on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_q4_deterministic_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    Q4_DET_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// テスト用: 融合カーネルが実際に発火した回数。
/// 「テストが緑」= 「融合経路が通った」ではないので、ゲートの通過を数える。
#[cfg(test)]
static FUSED_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// テスト用: `DENNO_Q4_DETERMINISTIC` が Q4_K / Q5_K をスカラー経路へ落とした回数。
// スレッドローカル (テストは 1 本 1 スレッドで、4 行の行列は行並列に入らない)。
#[cfg(test)]
thread_local! {
    static Q4_DET_SCALAR_CALLS: std::cell::Cell<usize> = std::cell::Cell::new(0);
}

/// テスト専用: [`Q4_DET_SCALAR_CALLS`] の現在値 (呼び出しスレッド)。
#[cfg(test)]
pub(crate) fn q4_det_scalar_calls() -> usize {
    Q4_DET_SCALAR_CALLS.with(|c| c.get())
}

/// テスト用: GEMV の**行並列領域**を立てた回数 (行列 1 回 = 1)。
///
/// [`for_each_row_chunk`] が実際に `par_chunks` を回したときだけ増える
/// (`par=false` と `n_out < PAR_MIN_ROWS` では増えない)。
/// 「1 層あたりの rayon 並列領域の回数」を数えるためのもの (P64)。
#[cfg(test)]
pub(crate) static ROW_PAR_REGIONS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Q4_K の融合 GEMV (AVX2 + FMA)。`out[r] = Σ_i w_ri * x_i` を、
/// 行を f32 に展開せず 144 バイトブロックから直接 FMA で取る。
///
/// Q4_K ブロックの値は `y = d*sc*q - dmin*m` (q は 4bit、sc/m は 32 要素ごと) なので
/// `Σ y*x = Σ (d*sc)*(q*x) - Σ (dmin*m)*(Σ_32 x)`。
/// 前半を 8 レーン FMA で積み、後半は [`group_sums_32`] の 32 要素和で引く。
/// 累積順がスカラー経路と違うためビット一致しない (差は相対 1e-5 / 絶対 1e-4 以内)。
///
/// # Safety
///
/// - `n_in % 256 == 0`、`blocks.len() == n_out * (n_in/256)*144`、`x.len() == n_in`、
///   `out.len() == n_out` を呼び出し側 ([`expert_gemv`]) が検証済みであること。
/// - 実行 CPU が AVX2 と FMA を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q4k_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 144; // Q4_K 1 ブロック = 256 要素

    let nb = n_in / 256; // 行あたりのブロック数
    let rb = nb * BLK; // 行バイト数
    let gsum = group_sums_32(x);
    let xp = x.as_ptr();

    /// 32 バイト (= 64 要素の nibble 面) を f32 へ開き、`x` と FMA して 8 レーン累積を返す。
    /// `dv` は 32 要素ブロックの実効スケール `d*sc`。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fma32(acc: __m256, nib: __m256i, xp: *const f32, dv: __m256) -> __m256 {
        let l = _mm256_castsi256_si128(nib);
        let h = _mm256_extracti128_si256::<1>(nib);
        let mut a = acc;
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l)), dv),
            _mm256_loadu_ps(xp),
            a,
        );
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(l))),
                dv,
            ),
            _mm256_loadu_ps(xp.add(8)),
            a,
        );
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h)), dv),
            _mm256_loadu_ps(xp.add(16)),
            a,
        );
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(h))),
                dv,
            ),
            _mm256_loadu_ps(xp.add(24)),
            a,
        );
        a
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    for r in 0..n_out {
        let row = blocks.as_ptr().add(r * rb);
        // 累積はブロック (256 要素) ごとに畳んでから f32 で足す。
        // 行全体を 1 本のベクタ累積で回すと、1 レーンあたり 320 項・部分和が
        // 数十まで育って丸め誤差が 1e-4 台になる (スカラー経路との差が許容を超える)。
        // ブロック単位なら 1 レーン 32 項で済み、差は 1e-5 台に収まる。
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = std::slice::from_raw_parts(row.add(b * BLK), BLK);
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let sc = &blk[4..16];
            let qrow = row.add(b * BLK + 16);
            // 低 nibble 面と高 nibble 面で別のアキュムレータを持つ (依存チェーンを短くする)。
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut minsum = 0.0f32;
            for j in 0..4usize {
                let (s0, m0) = scale_min_k4(2 * j, sc);
                let (s1, m1) = scale_min_k4(2 * j + 1, sc);
                let dv0 = _mm256_set1_ps(d * s0 as f32);
                let dv1 = _mm256_set1_ps(d * s1 as f32);
                let qv = _mm256_loadu_si256(qrow.add(j * 32) as *const __m256i);
                let lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x0f));
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), _mm256_set1_epi8(0x0f));
                let g = b * 8 + j * 2; // 32 要素グループの添字 (x 側)
                let xb = xp.add(b * 256 + j * 64);
                acc0 = fma32(acc0, lo, xb, dv0);
                acc1 = fma32(acc1, hi, xb.add(32), dv1);
                minsum += dmin * m0 as f32 * *gsum.get_unchecked(g);
                minsum += dmin * m1 as f32 * *gsum.get_unchecked(g + 1);
            }
            total += hsum8(_mm256_add_ps(acc0, acc1)) - minsum;
        }
        *out.get_unchecked_mut(r) = total;
    }
}

/// [`gemv_q4k_avx2`] の**prof 版** (`DENNO_EXP_KPROF=1` のときだけ通る)。
///
/// 算術は本体と 1 命令ずつ同じ (nibble 抽出 → int→f32 → スケール乗算 → FMA の順、
/// `acc0`/`acc1` の積和順も同じ) なので出力はビット一致する。面 (32 要素) ごとに
/// `rdtsc` で dequant と FMA を切り分けて `exp_kprof` に積む。
/// rdtsc の分だけ遅くなるので、**比率だけ**を読むこと。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q4k_avx2_prof(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    mat: usize,
) {
    use crate::model::exp_kprof::{add_ticks, DEQ, FMA, WB};
    use std::arch::x86_64::*;

    const BLK: usize = 144;
    let nb = n_in / 256;
    let rb = nb * BLK;
    let gsum = group_sums_32(x);
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// fma32 を「dequant (4 本のスケール済み重み)」と「FMA」に割って時間を積む。
    macro_rules! prof_face {
        ($acc:expr, $nib:expr, $xb:expr, $dv:expr, $sample:expr) => {{
            let take = $sample;
            let t0 = if take { _rdtsc() } else { 0 };
            let l = _mm256_castsi256_si128($nib);
            let h = _mm256_extracti128_si256::<1>($nib);
            let p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l)), $dv);
            let p1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(l))),
                $dv,
            );
            let p2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h)), $dv);
            let p3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(h))),
                $dv,
            );
            let t1 = if take { _rdtsc() } else { 0 };
            let mut a = $acc;
            a = _mm256_fmadd_ps(p0, _mm256_loadu_ps($xb), a);
            a = _mm256_fmadd_ps(p1, _mm256_loadu_ps($xb.add(8)), a);
            a = _mm256_fmadd_ps(p2, _mm256_loadu_ps($xb.add(16)), a);
            a = _mm256_fmadd_ps(p3, _mm256_loadu_ps($xb.add(24)), a);
            let t2 = if take { _rdtsc() } else { 0 };
            if take {
                add_ticks(mat, DEQ, t1.wrapping_sub(t0));
                add_ticks(mat, FMA, t2.wrapping_sub(t1));
            }
            a
        }};
    }

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut total = 0.0f32;
        for b in 0..nb {
            // rdtsc は 1 回 20-30 サイクルなので 8 ブロックに 1 回だけ取る
            // (比率は偏らない。絶対値の歪みは 1 割程度に収まる)。
            let sample = b % crate::model::exp_kprof::SAMPLE_EVERY == 0;
            let blk = std::slice::from_raw_parts(row.add(b * BLK), BLK);
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let sc = &blk[4..16];
            let qrow = blk.as_ptr().add(16);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut minsum = 0.0f32;
            for j in 0..4usize {
                let (s0, m0) = scale_min_k4(2 * j, sc);
                let (s1, m1) = scale_min_k4(2 * j + 1, sc);
                let dv0 = _mm256_set1_ps(d * s0 as f32);
                let dv1 = _mm256_set1_ps(d * s1 as f32);
                let qv = _mm256_loadu_si256(qrow.add(j * 32) as *const __m256i);
                let lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x0f));
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), _mm256_set1_epi8(0x0f));
                let g = b * 8 + j * 2;
                let xb = xp.add(b * 256 + j * 64);
                acc0 = prof_face!(acc0, lo, xb, dv0, sample);
                acc1 = prof_face!(acc1, hi, xb.add(32), dv1, sample);
                minsum += dmin * m0 as f32 * *gsum.get_unchecked(g);
                minsum += dmin * m1 as f32 * *gsum.get_unchecked(g + 1);
            }
            if sample {
                let t3 = _rdtsc();
                total += hsum8(_mm256_add_ps(acc0, acc1)) - minsum;
                let t4 = _rdtsc();
                add_ticks(mat, WB, t4.wrapping_sub(t3));
            } else {
                total += hsum8(_mm256_add_ps(acc0, acc1)) - minsum;
            }
        }
        *out.get_unchecked_mut(r) = total;
    }
}

/// Q6_K の融合 GEMV (AVX2 + FMA、P93)。本番モデルの `ffn_gate_exps` / `ffn_up_exps`
/// の実型のひとつ (層により Q4_K / Q5_K / IQ4_XS と混在)。
///
/// classic ([`gemv_scalar_body`]) とは累積順が違うのでビット一致しない代わりに、
/// 次を契約に固定する ([`crate::kquant::dequant_row`] が参照):
/// - dequant の値は kquant 参照と `to_bits()` 一致 (one-hot な x で抜き出す)。
///   `w = (d * sc) * (q - 32)` を 2 つの f32 乗算 (`d*sc` と `(d*sc)*(q-32)`) で作る
///   (1 本の FMA に畳まない。IQ4_XS カーネルと同じ規約)、
/// - f64 真値との誤差は classic 以下 (32 要素ごとに hsum して f32 で足すので
///   部分和が小さい。classic は 2560 項の逐次 f32 累積)。
///
/// ブロック (210 B = 256 要素) の半分 (128 要素) ごとに 4 面 (32 要素) があり、
/// 面 `c` の 8 要素ベクトルは
/// `q = (ql の nibble) | ((qh[l] >> 2c) & 3) << 4)` (0..63)、スケールは
/// 16 要素ごとに `sc[2c + l/16]` (kquant 参照の `dequantize_row_q6_K` と同じ割り当て)。
/// `-32` はバイト演算で足し込む (`q - 32` は -32..31 で i8 に収まる)。
///
/// # Safety
///
/// - `n_in % 256 == 0`、`blocks.len() == n_out * (n_in/256)*210`、`x.len() == n_in`、
///   `out.len() == n_out` を呼び出し側 ([`expert_gemv_inner`]) が検証済みであること。
/// - 実行 CPU が AVX2 と FMA を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q6k_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 210; // ql[128] + qh[64] + scales i8[16] + d f16

    let nb = n_in / 256;
    let rb = nb * BLK;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// 128 要素の半分の面 `CH` (32 要素) 1 つぶんの `Σ w·x` (`w = d·sc·(q-32)`)。
    /// `ql` / `qh` / `sc` / `xp` はそれぞれ半分の先頭を指す。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q6k_face<const CH: usize>(
        ql: *const u8,
        qh: *const u8,
        sc: *const u8,
        d: f32,
        xp: *const f32,
    ) -> f32 {
        // 面 c の nibble: c=0 は ql[l] の下位 (要素 0..32)、c=1 は ql[l+32] の下位
        // (要素 32..64)、c=2 は ql[l] の上位 (64..96)、c=3 は ql[l+32] の上位 (96..128)。
        // バイトのずれ (+32) は奇数面、nibble の上下は c>=2 で決まる (独立の条件)。
        let qlo = ql.add(if CH % 2 == 1 { 32 } else { 0 });
        let mut acc = _mm256_setzero_ps();
        for h in 0..4usize {
            let l = h * 8;
            let qv = _mm_loadl_epi64(qlo.add(l) as *const __m128i);
            let nib = if CH >= 2 {
                _mm_and_si128(_mm_srli_epi16::<4>(qv), _mm_set1_epi8(0x0f))
            } else {
                _mm_and_si128(qv, _mm_set1_epi8(0x0f))
            };
            // 2bit 面: qh[l] の bit (2c, 2c+1)。epi16 シフト + バイトマスク 3 で
            // 8 バイト分を 1 命令ずつ (シフトで隣バイトに漏れてもマスクで落ちる)。
            let hv = _mm_loadl_epi64(qh.add(l) as *const __m128i);
            let h2 = match CH {
                0 => _mm_and_si128(hv, _mm_set1_epi8(3)),
                1 => _mm_and_si128(_mm_srli_epi16::<2>(hv), _mm_set1_epi8(3)),
                2 => _mm_and_si128(_mm_srli_epi16::<4>(hv), _mm_set1_epi8(3)),
                _ => _mm_and_si128(_mm_srli_epi16::<6>(hv), _mm_set1_epi8(3)),
            };
            // q6 = nibble | h2 << 4 (0..63)。h2 は 2bit なので <<4 が隣バイトに漏れない。
            let q6 = _mm_or_si128(nib, _mm_slli_epi16::<4>(h2));
            // -32 は i8 のうちに引く (q6 - 32 は -32..31)。f32 で引くと
            // 「(d*sc)*q6 - 32*(d*sc)」の 2 回目の丸めが入って dequant が 1 ビットずれる。
            let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_sub_epi8(q6, _mm_set1_epi8(32))));
            // スケールは 16 要素ごと: h<2 は sc[2c]、h>=2 は sc[2c+1]。
            let s = *sc.add(2 * CH + usize::from(h >= 2)) as i8 as f32;
            let w = _mm256_mul_ps(v, _mm256_set1_ps(d * s));
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(CH * 32 + l)), acc);
        }
        hsum8(acc)
    }

    for r in 0..n_out {
        let row = bp.add(r * rb);
        // 累積は 32 要素面ごとに hsum して f32 で足す (1 レーンの部分和は 4 項)。
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = row.add(b * BLK);
            let d = half::f16::from_le_bytes([*blk.add(208), *blk.add(209)]).to_f32();
            let ql = blk;
            let qh = blk.add(128);
            let sc = blk.add(192);
            let xb = xp.add(b * 256);
            // 半分 0 (要素 0..128)。
            total += q6k_face::<0>(ql, qh, sc, d, xb);
            total += q6k_face::<1>(ql, qh, sc, d, xb);
            total += q6k_face::<2>(ql, qh, sc, d, xb);
            total += q6k_face::<3>(ql, qh, sc, d, xb);
            // 半分 1 (要素 128..256)。
            let ql1 = ql.add(64);
            let qh1 = qh.add(32);
            let sc1 = sc.add(8);
            let xb1 = xb.add(128);
            total += q6k_face::<0>(ql1, qh1, sc1, d, xb1);
            total += q6k_face::<1>(ql1, qh1, sc1, d, xb1);
            total += q6k_face::<2>(ql1, qh1, sc1, d, xb1);
            total += q6k_face::<3>(ql1, qh1, sc1, d, xb1);
        }
        *out.get_unchecked_mut(r) = total;
    }
}

/// Q5_K の融合 GEMV (AVX2 + FMA、P93)。本番モデルの `ffn_gate_exps` / `ffn_up_exps`
/// の実型のひとつ。構成は [`gemv_q4k_avx2`] と同じで、4bit nibble に qh の
/// 5 ビット目 (`qh[l]` の bit 2j / 2j+1) を足して 1 バイト (0..31) に組んでから
/// FMA する点だけが違う。
///
/// 契約は [`gemv_q6k_avx2`] と同じ (dequant は one-hot x で kquant 参照と
/// `to_bits()` 一致、f64 真値誤差は classic 以下。最小値項は [`group_sums_32`] の
/// 32 要素和で引く — Q4_K カーネルと同じ式 `Σ (d·sc)·q·x - Σ (dmin·m)·Σx`)。
///
/// # Safety
///
/// - `n_in % 256 == 0`、`blocks.len() == n_out * (n_in/256)*176`、`x.len() == n_in`、
///   `out.len() == n_out` を呼び出し側 ([`expert_gemv_inner`]) が検証済みであること。
/// - 実行 CPU が AVX2 と FMA を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q5k_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 176; // d(2) + dmin(2) + scales[12] + qh[32] + qs[128]

    let nb = n_in / 256;
    let rb = nb * BLK;
    let gsum = group_sums_32(x);
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// 32 バイト (= 64 要素の nibble 面) を f32 へ開き、`x` と FMA して 8 レーン累積。
    /// [`gemv_q4k_avx2`] の `fma32` と 1 命令ずつ同じ。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fma32(acc: __m256, nib: __m256i, xbp: *const f32, dv: __m256) -> __m256 {
        let l = _mm256_castsi256_si128(nib);
        let h = _mm256_extracti128_si256::<1>(nib);
        let mut a = acc;
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l)), dv),
            _mm256_loadu_ps(xbp),
            a,
        );
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(l))),
                dv,
            ),
            _mm256_loadu_ps(xbp.add(8)),
            a,
        );
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h)), dv),
            _mm256_loadu_ps(xbp.add(16)),
            a,
        );
        a = _mm256_fmadd_ps(
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(h))),
                dv,
            ),
            _mm256_loadu_ps(xbp.add(24)),
            a,
        );
        a
    }

    /// 64 要素グループ `J` の 2 面 (low / high) を FMA する。
    /// 5 ビット目は `qh[l]` の bit `2J` (low 面) / `2J+1` (high 面)
    /// (kquant 参照の `u1 = 1 << 2j` / `u2 = 1 << (2j+1)` と同じ)。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q5k_group<const J: usize>(
        qrow: *const u8,
        qhv: __m256i,
        dv0: __m256,
        dv1: __m256,
        xp: *const f32,
        xoff: usize,
        acc0: __m256,
        acc1: __m256,
    ) -> (__m256, __m256) {
        let qv = _mm256_loadu_si256(qrow.add(J * 32) as *const __m256i);
        let lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x0f));
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), _mm256_set1_epi8(0x0f));
        let hbl = match J {
            0 => _mm256_and_si256(qhv, _mm256_set1_epi8(1)),
            1 => _mm256_and_si256(_mm256_srli_epi16::<2>(qhv), _mm256_set1_epi8(1)),
            2 => _mm256_and_si256(_mm256_srli_epi16::<4>(qhv), _mm256_set1_epi8(1)),
            _ => _mm256_and_si256(_mm256_srli_epi16::<6>(qhv), _mm256_set1_epi8(1)),
        };
        let hbh = match J {
            0 => _mm256_and_si256(_mm256_srli_epi16::<1>(qhv), _mm256_set1_epi8(1)),
            1 => _mm256_and_si256(_mm256_srli_epi16::<3>(qhv), _mm256_set1_epi8(1)),
            2 => _mm256_and_si256(_mm256_srli_epi16::<5>(qhv), _mm256_set1_epi8(1)),
            _ => _mm256_and_si256(_mm256_srli_epi16::<7>(qhv), _mm256_set1_epi8(1)),
        };
        // q5 = nibble | hb << 4 (0..31)。hb は 1bit なので <<4 が隣バイトに漏れない。
        let q5l = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(hbl));
        let q5h = _mm256_or_si256(hi, _mm256_slli_epi16::<4>(hbh));
        let xb = xp.add(xoff);
        let a0 = fma32(acc0, q5l, xb, dv0);
        let a1 = fma32(acc1, q5h, xb.add(32), dv1);
        (a0, a1)
    }

    for r in 0..n_out {
        let row = bp.add(r * rb);
        // 累積はブロック (256 要素) ごとに畳んでから f32 で足す ([`gemv_q4k_avx2`] と同じ)。
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = std::slice::from_raw_parts(row.add(b * BLK), BLK);
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let sc = &blk[4..16];
            let qhrow = blk.as_ptr().add(16);
            let qrow = blk.as_ptr().add(48);
            // qh 32 B は 4 グループで共有 (グループ j は bit 2j / 2j+1 を使う)。
            let qhv = _mm256_loadu_si256(qhrow as *const __m256i);
            // 低 nibble 面と高 nibble 面で別のアキュムレータ (Q4_K カーネルと同じ)。
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut minsum = 0.0f32;
            // グループ j の 5 ビット目のシフト量 (2j / 2j+1) は定数でないと
            // SIMD シフトにならないので、4 通りをマクロで明示する。
            macro_rules! q5k_step {
                ($j:literal) => {{
                    let (s0, m0) = scale_min_k4(2 * $j, sc);
                    let (s1, m1) = scale_min_k4(2 * $j + 1, sc);
                    let dv0 = _mm256_set1_ps(d * s0 as f32);
                    let dv1 = _mm256_set1_ps(d * s1 as f32);
                    let g = b * 8 + 2 * $j;
                    let (a0, a1) =
                        q5k_group::<$j>(qrow, qhv, dv0, dv1, xp, b * 256 + 64 * $j, acc0, acc1);
                    acc0 = a0;
                    acc1 = a1;
                    minsum += dmin * m0 as f32 * *gsum.get_unchecked(g);
                    minsum += dmin * m1 as f32 * *gsum.get_unchecked(g + 1);
                }};
            }
            q5k_step!(0);
            q5k_step!(1);
            q5k_step!(2);
            q5k_step!(3);
            total += hsum8(_mm256_add_ps(acc0, acc1)) - minsum;
        }
        *out.get_unchecked_mut(r) = total;
    }
}

/// 引数検証 (スカラー経路と融合経路で共通)。行バイト数を返す。
fn check_gemv_args(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &[f32],
) -> Result<usize> {
    let rb = row_bytes(ty, n_in)?;
    if n_out == 0 {
        bail!("n_out が 0 (行が無い)");
    }
    if x.len() != n_in {
        bail!("x の長さ {} が n_in={} と違う", x.len(), n_in);
    }
    if out.len() != n_out {
        bail!("out の長さ {} が n_out={} と違う", out.len(), n_out);
    }
    let want = n_out
        .checked_mul(rb)
        .ok_or_else(|| anyhow::anyhow!("1 expert のバイト数が usize を溢れる (n_out={})", n_out))?;
    if blocks.len() != want {
        bail!("blocks の長さ {} が n_out * row_bytes = {} と違う", blocks.len(), want);
    }
    Ok(rb)
}

/// スカラー経路の本体 (検証済みの引数を受ける)。
///
/// 行バッファは 1 本だけ。行ごとに Vec を確保しない。
fn gemv_scalar_body(
    ty: GgmlType,
    rb: usize,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let mut row = vec![0.0f32; n_in];
    for r in 0..n_out {
        let src = &blocks[r * rb..(r + 1) * rb];
        dequant_row_into(ty, src, &mut row);
        out[r] = dot_seq(&row, x);
    }
}

/// ページ単位に切り下げた範囲へ `MADV_WILLNEED` を投げる (非同期の先読み依頼)。
///
/// expert の重みは mmap 越しなので、初回のタッチはページフォルトになる。
/// 1 トークンで触る expert の量は 487 MB (48 層 × 11 行列 × 921 KB) あり、
/// フォルト待ちが forward の 9 割を占めていた (層 4594 ms のうち計算は 1.2 ms/層)。
/// GEMV を回す前にまとめて投げると、I/O と計算が重なる。
///
/// Linux 以外・非 x86_64 では何もしない (戻り値も見ない。失敗しても遅くなるだけ)。
pub fn prefetch_range(bytes: &[u8]) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // libc クレートを足さずに済むよう、必要な 1 本だけ宣言する。
        extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_WILLNEED: i32 = 3; // linux/mman-common.h
        const PAGE: usize = 4096;

        if bytes.is_empty() {
            return;
        }
        let start = bytes.as_ptr() as usize;
        let aligned = start & !(PAGE - 1);
        let len = (start - aligned) + bytes.len();
        // SAFETY: `aligned` はページ境界で、`len` はその境界から元のスライス末尾まで。
        // どちらも同じ mmap の読み取り専用写像の内側なので、範囲外を指さない。
        unsafe {
            madvise(aligned as *mut core::ffi::c_void, len, MADV_WILLNEED);
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = bytes;
    }
}

/// ページ単位に外側へ丸めた範囲へ `MADV_HUGEPAGE` を投げる (2 MB ページの利用を促す)。
///
/// 戻り値は `madvise(2)` が 0 を返したか。**失敗しても呼び出し側は続行する**
/// (遅くなるだけで、読むバイト列は変わらない)。
///
/// 効くのはカーネルとファイルシステムが read-only のファイル写像に対する
/// Transparent Huge Page をサポートしている場合だけ。**このコンテナ
/// (kernel 6.17 / overlayfs) では `MADV_COLLAPSE` が EINVAL、`FilePmdMapped` は
/// 0 のままで、実測の効果は無かった** (`REPORT_task67.md`)。
///
/// Linux 以外・非 x86_64 では何もせず false を返す。
pub fn advise_hugepage_range(bytes: &[u8]) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14; // linux/mman-common.h
        const PAGE: usize = 4096;

        if bytes.is_empty() {
            return false;
        }
        let start = bytes.as_ptr() as usize;
        let aligned = start & !(PAGE - 1);
        // テンソルの末尾はページ境界に揃っていないので、外側へ丸める
        // (VMA はファイル長をページに丸めた長さなので、丸めた末尾は写像の内側)。
        let end = (start + bytes.len() + PAGE - 1) & !(PAGE - 1);
        let len = end - aligned;
        // SAFETY: `aligned` はページ境界で、`len` はその境界から元のスライス末尾を
        // ページ単位に切り上げた位置まで。どちらも同じ mmap の読み取り専用写像の
        // 内側なので範囲外を指さない。`madvise` はメモリの中身を変えない。
        unsafe { madvise(aligned as *mut core::ffi::c_void, len, MADV_HUGEPAGE) == 0 }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = bytes;
        false
    }
}

/// 行方向の並列化しきい値。これ未満の行列はスレッドを立てる損のほうが大きい。
pub(crate) const PAR_MIN_ROWS: usize = 512;

/// 行分割の 1 スレッドあたり最小行数 (既定)。チャンクが細かすぎると fork-join が勝つ。
const PAR_MIN_CHUNK_ROWS: usize = 64;

/// `hc_*_down` のような「行が少ないが 1 行が長い」行列を並列化するときの
/// 1 スレッドあたり最小行数。320 行 / 16 スレッド = 20 行を許す。
pub(crate) const PAR_MIN_CHUNK_ROWS_TIGHT: usize = 16;

/// この監査 (task 1642) が使うキャッシュライン幅。x86_64 は 64 B。
/// 値の計算には使わない (粒度の監査だけ)。
/// `par` feature 無しのビルドでは行分割そのものが無いので未使用になる。
#[cfg_attr(not(feature = "par"), allow(dead_code))]
#[allow(dead_code)]
pub(crate) const CACHE_LINE_BYTES: usize = 64;

/// 1 チャンク (1 スレッド) が担当する行数を決める純粋関数。
///
/// `n_out.div_ceil(threads)` を下限 `min_chunk` で持ち上げ、`n_out` で切る。
/// **値には影響しない** (どの行をどのスレッドが回るかだけ) が、粒度には効く:
///
/// - `min_chunk` が大きいとチャンク数 `n_out.div_ceil(rows)` が `threads` を
///   下回り、遊ぶスレッドが出る (例: 640 行 / 16 スレッド / `min_chunk` 64 は
///   10 チャンク = 6 スレッド遊び)。
/// - 1 行 4 バイトなので、`rows * 4` が [`CACHE_LINE_BYTES`] の倍数でないとき
///   チャンク境界がラインの内側に落ちる。隣り合う 2 スレッドが同じラインの
///   別々の 4 バイトへ書く形になり、false sharing の条件が成立する
///   (`rows % 16 != 0`)。境界の行数が 16 の倍数なら成立しない。
///
/// task 1642 の `row_chunk_granularity_contract` と
/// `row_chunk_boundaries_and_cache_lines` がこの 2 点を固定する。
#[cfg_attr(not(feature = "par"), allow(dead_code))]
fn row_chunk_rows(n_out: usize, threads: usize, min_chunk: usize) -> usize {
    n_out.div_ceil(threads.max(1)).max(min_chunk).min(n_out)
}

/// `n_out` 行を rayon で分けて `f(chunk_blocks, chunk_out)` を回す。
///
/// **行は互いに独立**なので、どの行をどのスレッドが担当しても各要素の計算順序は
/// 変わらない (ビット一致は保たれる)。`f` は行チャンクぶんの `blocks` と `out` を受ける。
///
/// `par == false` のときは呼び出しスレッドだけで全行を回す。外側で expert を
/// rayon 並列化しているとき (P-MOE-G5) に内側で二重にスレッドを立てないための入口で、
/// 分割の有無は各要素の計算順序を変えないので結果はビット一致する。
///
/// `min_rows` は「これ未満ならスレッドを立てない」門番、`min_chunk` は 1 スレッドに
/// 残す最小行数。どちらも値には影響しない (分割の粒度だけ)。
#[cfg(feature = "par")]
#[allow(clippy::too_many_arguments)]
fn for_each_row_chunk<F>(
    blocks: &[u8],
    n_out: usize,
    rb: usize,
    out: &mut [f32],
    par: bool,
    min_rows: usize,
    min_chunk: usize,
    chunk_override: usize,
    f: F,
) where
    F: Fn(&[u8], &mut [f32]) + Sync + Send,
{
    use rayon::prelude::*;
    // P84: hc mix の行並列 region を計上する (ラベル 0 = 未設定は何も積まない)。
    let lbl = crate::model::qwen4exp::mix_kprof::rowpar::label();
    if !par || n_out < min_rows {
        if lbl != 0 {
            let t0 = std::time::Instant::now();
            f(blocks, out);
            let ns = t0.elapsed().as_nanos() as u64;
            // task 96: 逐次 region は skew (開始/完了オフセット) を積まない
            // (record 側で fired のときだけ使う)。
            crate::model::qwen4exp::mix_kprof::rowpar::record(lbl, false, 1, ns, ns, 0, 0, 0);
        } else {
            f(blocks, out);
        }
        return;
    }
    #[cfg(test)]
    ROW_PAR_REGIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let threads = rayon::current_num_threads().max(1);
    // task 93: `chunk_override > 0` は BF16 融合経路だけが渡す (`DENNO_BF16_CHUNK`)。
    // 目標チャンク数 N に対して 1 チャンクの行数 = `n_out.div_ceil(N)`。`min_chunk`
    // の下支えは無視する (粒度そのものを掃引する明示指定)。行の割り方で値は
    // 変わらない (行は互いに独立で、1 行の累積順序は分割に依らない)。
    let rows = if chunk_override > 0 {
        n_out.div_ceil(chunk_override)
    } else {
        row_chunk_rows(n_out, threads, min_chunk)
    };
    let bytes = rows * rb;
    if lbl != 0 {
        let comp = std::sync::atomic::AtomicU64::new(0);
        let comp_ref = &comp;
        // task 96: チャンクの開始/完了オフセット (region 先頭 = `t0` 基準)。
        // `first_end` は「最初のチャンクが完了するまでの時間」、`start_sum` は
        // 全チャンクの開始オフセットの和 (チャンク平均 = スレッドが仕事を得る
        // までの待ちの平均)。`Instant` の追加取得は無い (既存の `tc` と
        // `tc.elapsed()` を再利用する。atomic 2 操作/チャンクのみ)。
        let first_end = std::sync::atomic::AtomicU64::new(u64::MAX);
        let first_end_ref = &first_end;
        let start_sum = std::sync::atomic::AtomicU64::new(0);
        let start_sum_ref = &start_sum;
        let t0 = std::time::Instant::now();
        blocks
            .par_chunks(bytes)
            .zip(out.par_chunks_mut(rows))
            .for_each(|(b, o)| {
                let tc = std::time::Instant::now();
                let start_off = tc.duration_since(t0).as_nanos() as u64;
                f(b, o);
                let dur = tc.elapsed().as_nanos() as u64;
                comp_ref.fetch_add(dur, std::sync::atomic::Ordering::Relaxed);
                start_sum_ref.fetch_add(start_off, std::sync::atomic::Ordering::Relaxed);
                first_end_ref.fetch_min(
                    start_off.saturating_add(dur),
                    std::sync::atomic::Ordering::Relaxed,
                );
            });
        let wall = t0.elapsed().as_nanos() as u64;
        crate::model::qwen4exp::mix_kprof::rowpar::record(
            lbl,
            true,
            n_out.div_ceil(rows),
            wall,
            comp.load(std::sync::atomic::Ordering::Relaxed),
            threads,
            // 完了オフセットは join 前に完了したチャンクのものなので wall 以下
            // (クロックのゆらぎの保険で min を取る)。u64::MAX のまま (チャンク 0)
            // でも wall にクランプされる。
            first_end
                .load(std::sync::atomic::Ordering::Relaxed)
                .min(wall),
            start_sum.load(std::sync::atomic::Ordering::Relaxed),
        );
    } else {
        blocks
            .par_chunks(bytes)
            .zip(out.par_chunks_mut(rows))
            .for_each(|(b, o)| f(b, o));
    }
}

#[cfg(not(feature = "par"))]
#[allow(clippy::too_many_arguments)]
fn for_each_row_chunk<F>(
    blocks: &[u8],
    _n_out: usize,
    _rb: usize,
    out: &mut [f32],
    _par: bool,
    _min_rows: usize,
    _min_chunk: usize,
    _chunk_override: usize,
    f: F,
) where
    F: Fn(&[u8], &mut [f32]),
{
    // P84: par feature 無しは逐次固定。ラベルが立っていれば逐次 region として計上する。
    let lbl = crate::model::qwen4exp::mix_kprof::rowpar::label();
    if lbl != 0 {
        let t0 = std::time::Instant::now();
        f(blocks, out);
        let ns = t0.elapsed().as_nanos() as u64;
        // task 96: 逐次 region は skew (開始/完了オフセット) を積まない。
        crate::model::qwen4exp::mix_kprof::rowpar::record(lbl, false, 1, ns, ns, 0, 0, 0);
    } else {
        f(blocks, out);
    }
}

/// 1 expert ぶんの生バイト (`blocks`) に対する GEMV。`out[r] = dot(row_r, x)`。
///
/// - `blocks` は [`ExpertSlice`] で切り出した 1 expert ぶん (`len` バイトちょうど)。
/// - 行は `0..n_out` の昇順。
/// - **Q4_K かつ AVX2+FMA が使える環境では融合カーネル** ([`gemv_q4k_avx2`]) を通る。
///   それ以外 (他 3 型・AVX2/FMA 無し) は [`expert_gemv_scalar`] と同じスカラー経路。
///   融合経路は累積順が変わるので、スカラー経路とはビット一致しない。
pub fn expert_gemv(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_inner(ty, blocks, n_in, n_out, x, out, true, PAR_MIN_ROWS, PAR_MIN_CHUNK_ROWS)
}

/// task 88: 行並列の門番 (`min_rows`) を呼び出し側が決める版。
///
/// hc mix の decode 経路 (`two_row` 明示の呼び出し) が、Q8_0 以外の量子化型
/// (Swift-1.5 の hc down/up が Q8_0 でない場合の IQ4_XS / IQ3_S など) でも
/// 行並列に乗せるために使う。融合カーネルの有無・スカラーへの落ち方は
/// [`expert_gemv`] と同じ (`ty` だけで決まり、行の分割に依らない)。
///
/// 値は [`expert_gemv`] と**ビット一致**する:
/// - 行は互いに独立で、1 行の計算 ([`gemv_scalar_body`] = 1 行デコード +
///   [`dot_seq`] の k 昇順、または融合カーネル) は行の分割に依らない。
/// - 変わるのは「どの行をどのスレッドが担当するか」の粒度だけ。
///
/// `min_rows >= PAR_MIN_ROWS` (既定の門番) のときは 1 スレッドあたりの行数の
/// 下限も [`PAR_MIN_CHUNK_ROWS`] に戻す。門番を下げた呼び出し
/// (hc down の 320 行 / 16 スレッド = 20 行) は [`PAR_MIN_CHUNK_ROWS_TIGHT`]
/// を使う ([`expert_gemv_q8_fast_min_2row`] と同じ規約)。
pub fn expert_gemv_par_min(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    let min_chunk = if min_rows >= PAR_MIN_ROWS {
        PAR_MIN_CHUNK_ROWS
    } else {
        PAR_MIN_CHUNK_ROWS_TIGHT
    };
    expert_gemv_inner(ty, blocks, n_in, n_out, x, out, true, min_rows, min_chunk)
}

/// [`expert_gemv`] の本体。`par == false` なら行方向の rayon 並列を使わない
/// (外側で expert を並列化しているとき用。P-MOE-G5)。
#[allow(clippy::too_many_arguments)]
fn expert_gemv_inner(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
    min_rows: usize,
    min_chunk: usize,
) -> Result<()> {
    let rb = check_gemv_args(ty, blocks, n_in, n_out, x, out)?;

    // task 95: Q2_0 (Swift 1.5 の ffn_down_exps の実型) はジェネリックな
    // [`gemv_iq`] (v2) ではなく専用の融合カーネルへ。v2 は 8 要素ごとに 2 バイトを
    // スカラーで読むため dequant が頭打ち (このコンテナの実測 3.48 GB/s。IQ4_NL v2 は
    // 9.12 GB/s / bench80)。`DENNO_Q2_0_FAST=0` で下の経路に戻る (退避路)。
    if ty == GgmlType::Q2_0 && q4k_fused_supported() && q2_0_fast_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q2_0,
            );
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                0,
                |b, o| unsafe { gemv_q2_0_avx2(b, n_in, o.len(), x, o) },
            );
            #[cfg(test)]
            Q2_0_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
    }

    // task 98: IQ4_NL (decode m=1 の down_exps) は専用融合カーネルへ。AVX-512F が
    // ある環境だけで zmm 版 ([`gemv_iq4nl_m1_avx512`]) を選ぶ。AVX2 版は 2026-11-01 の
    // 実 dispatch 実測で v2 比 0.925-0.945x (27B 実形 2 形 × 1T/8T の全部で悪化) だった
    // ため dispatch から外し、task 101 で削除した (悪化を本番に残さない規則)。
    // AVX-512F が無い環境は従来の gemv_iq (v2) に留まる。`DENNO_IQ4NL_M1=0` でも
    // 同じ下の経路に戻る (退避路)。
    if ty == GgmlType::IQ4Nl
        && q4k_fused_supported()
        && iq4nl_m1_enabled()
        && iq4nl_m1_zmm_ok()
    {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ4NL_M1,
            );
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                0,
                |b, o| unsafe { gemv_iq4nl_m1_avx512(b, n_in, o.len(), x, o) },
            );
            #[cfg(test)]
            IQ4NL_M1_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
    }

    // task 117: IQ3_S (swift15-abl の gate/up、decode の expert 時間の 63.6%) は
    // 1 トークン融合カーネルへ。classic スカラー (dequant + dot_seq) は 1T 0.35 GB/s
    // の実測で頭打ちだった ([`gemv_iq3s_avx2`] は prefill バッチと同じ
    // [`iq3s_subblock_w`] で dequant し、累積は [`gemv_iq`] と同じ 2 本の
    // アキュムレータ)。classic とは累積順が違うのでビット一致しない
    // (gemv_iq / IQ4_NL m1 と同じ立場)。`DENNO_IQ3S_FAST=0` で下の classic
    // スカラー経路に戻る (退避路)。
    // task 348: AVX-512F 版 (16 要素/zmm) も書いて測ったが、実形 2560x640 で
    // **AVX2 版の 0.56x (1T 4.59 -> 2.56 GB/s、8T 31.2 -> 18.4 GB/s、min of 30)**。
    // IQ3_S の dequant は 32 要素あたり 8 本の格子 (IQ3S_GRID) の**スカラー
    // ロード**が本体で、FMA を半分にしても縮まない (IQ4_NL が 1.17x になったのは
    // 格子が 16 エントリで zmm の VPERMD に載ったため)。同じ理由で 14 スレッド
    // では DRAM 帯域 (~48 GB/s) が上に来るので、カーネルを速くしても効かない。
    // よってカーネルは AVX2 版だけを残す (task 361 で zmm 版は削除)。
    if ty == GgmlType::IQ3S && q4k_fused_supported() && iq3s_fast_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ3S,
            );
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                0,
                |b, o| unsafe { gemv_iq3s_avx2(b, n_in, o.len(), x, o) },
            );
            return Ok(());
        }
    }

    // IQ4_NL / Q2_0 (Swift 1.5 の ffn_down_exps) は AVX2 融合カーネルへ。
    // 2026-10-31 実測: スカラー 2788 ms/token -> 下記カーネルで短縮。
    if iq_kind(ty).is_some() && q4k_fused_supported() {
        #[cfg(target_arch = "x86_64")]
        {
            let kind = iq_kind(ty).unwrap_or(0);
            // v3 (副ブロック一括) は IQ2_S / IQ3_XXS だけで効く ([`gemv_iq_dispatch`])。
            let ker = if kind >= 2 && iq_kernel_v3() {
                crate::model::exp_kprof::K_IQ_V3
            } else {
                crate::model::exp_kprof::K_IQ_V2
            };
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                ker,
            );
            let f: unsafe fn(&[u8], usize, usize, &[f32], &mut [f32]) = match iq_kind(ty) {
                Some(0) => gemv_iq_dispatch::<0>,
                Some(1) => gemv_iq_dispatch::<1>,
                Some(2) => gemv_iq_dispatch::<2>,
                _ => gemv_iq_dispatch::<3>,
            };
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                0,
                |b, o| unsafe { f(b, n_in, o.len(), x, o) },
            );
            return Ok(());
        }
    }

    // IQ4_XS (hc テンソルの実型・Swift 1.5 系の密層) は AVX2 融合カーネルへ (P89)。
    // P80 の IQ カーネル選択と同じスタイルの型判定で、`DENNO_IQ4XS_FAST=0` で
    // 下のスカラー経路に戻る。task 90: 門番 (`min_rows` / `min_chunk`) は
    // 呼び出し側 ([`expert_gemv_par_min`]) の指定をそのまま通す。旧実装は
    // `PAR_MIN_ROWS` を上書きしていて、門番 64 を渡した呼び出しの行並列が
    // 発火しなかった (fired=0。マージで dev2 のテストが赤になった実原因)。
    if ty == GgmlType::IQ4Xs && q4k_fused_supported() && iq4xs_fast_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ4XS,
            );
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                0,
                |b, o| unsafe { gemv_iq4xs_avx2(b, n_in, o.len(), x, o) },
            );
            #[cfg(test)]
            IQ4XS_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
    }

    // task 810: `DENNO_Q4_DETERMINISTIC=1` では融合カーネルを通さない。
    // CUDA 側 (v2 / kernels_moe_batch) は `i` 昇順の 1 本アキュムレータで、上の
    // スカラー経路 (`dot_seq`) とビット一致する。融合カーネルはその順序を変えるので、
    // VRAM ヒットと CPU ミスが混ざる decode では md5 が揺れる (下の Q5_K も同じ)。
    if ty == GgmlType::Q4K && q4k_fused_supported() && !q4_deterministic_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q4K,
            );
            // `DENNO_EXP_KPROF=1` のときだけ prof 版 (dequant / FMA を rdtsc で
            // 切り分ける)。既定は通らない (分岐 1 回だけ)。
            if crate::model::exp_kprof::on() {
                let mat = crate::model::exp_kprof::cur_mat();
                unsafe { gemv_q4k_avx2_prof(blocks, n_in, n_out, x, out, mat) };
                #[cfg(test)]
                FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(());
            }
            // SAFETY: check_gemv_args が n_in%256==0・blocks/x/out の長さを検証済みで、
            // q4k_fused_supported() が AVX2 と FMA の存在を実行時に確認している。
            // 行は独立なので、チャンク分割しても各要素の計算順序は変わらない。
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                0,
                |b, o| unsafe { gemv_q4k_avx2(b, n_in, o.len(), x, o) },
            );
            #[cfg(test)]
            FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
    }

    // P93: Q6_K / Q5_K (本番モデルの gate/up の残りの実型) も融合カーネルへ。
    // classic とは累積順が違う (ビット一致しない)。dequant は one-hot x で
    // kquant 参照と to_bits 一致、f64 真値誤差は classic 以下
    // (`q6k_q5k_fused_dequant_and_f64_accuracy` を参照)。
    // `DENNO_Q6K_FAST=0` / `DENNO_Q5K_FAST=0` で下のスカラー経路に戻る。
    if ty == GgmlType::Q6K && q4k_fused_supported() && q6k_fast_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q6K,
            );
            // SAFETY: check_gemv_args が n_in%256==0・blocks/x/out の長さを検証済みで、
            // q4k_fused_supported() が AVX2 と FMA の存在を実行時に確認している。
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk, 0,
                |b, o| unsafe { gemv_q6k_avx2(b, n_in, o.len(), x, o) },
            );
            q6k_q5k_fired(true);
            return Ok(());
        }
    }
    if ty == GgmlType::Q5K && q4k_fused_supported() && q5k_fast_enabled() && !q4_deterministic_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q5K,
            );
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk, 0,
                |b, o| unsafe { gemv_q5k_avx2(b, n_in, o.len(), x, o) },
            );
            q6k_q5k_fired(false);
            return Ok(());
        }
    }

    // task 88: スカラー経路 (融合カーネルの無い型) も行チャンクで回す。
    // 行は独立で、`gemv_scalar_body` は担当チャンクの先頭行から連続で計算する
    // ので、分割しても各要素の値は変わらない (1 行の内積は [`dot_seq`] の
    // k 昇順のまま)。旧実装は 1 スレッドで全行を回していた。

    // task 810: 決定論モードが Q4_K / Q5_K をスカラーへ落としたことを数える
    // (発火の証拠。緑 = ゲートが効いた、ではない)。
    #[cfg(test)]
    if q4_deterministic_enabled() && matches!(ty, GgmlType::Q4K | GgmlType::Q5K) {
        Q4_DET_SCALAR_CALLS.with(|c| c.set(c.get() + 1));
    }

    crate::model::exp_kprof::bump_kernel(
        crate::model::exp_kprof::PH_DECODE,
        crate::model::exp_kprof::cur_mat(),
        ty.id(),
        crate::model::exp_kprof::K_SCALAR,
    );
    // task 117: 静かに classic スカラーに落ちた型を隠さない (型ごとに 1 回だけ
    // stderr に出す。定常状態のコストは relaxed load 1 回)。
    // task 810: 決定論モードの Q4_K / Q5_K は**意図して**スカラーなので警告しない
    // (lab のエラー数が「フォールバック」行を数えるため。ゲートは呼び出し側が明示)。
    if !(q4_deterministic_enabled() && matches!(ty, GgmlType::Q4K | GgmlType::Q5K)) {
        decode_scalar_fallback_warn(ty);
    }
    for_each_row_chunk(blocks, n_out, rb, out, par, min_rows, min_chunk, 0, |b, o| {
        gemv_scalar_body(ty, rb, b, n_in, o.len(), x, o);
    });
    Ok(())
}

/// task 117: decode が classic スカラー経路 ([`gemv_scalar_body`]) に落ちた型を
/// 型ごとに 1 回だけ stderr に出す (`[flash] decode scalar fallback ty=...`)。
/// 静かにスカラーのままになっている量子型を隠さないための警戒線で、
/// [`expert_gemv_inner`] の最後のフォールバックからだけ呼ぶ。
///
/// コスト: 既に警告済みの型は relaxed load 1 回で帰る。未警告の型の最初の 1 回だけ
/// compare_exchange (relaxed) が増える (それ以降は load 1 回に戻る)。
/// `id` は ggml 型値そのまま (現行の最大は Q2_0 = 42) なので 64 項で足りる。
/// 将来 64 以上の id が出ても黙るだけで壊れない。
fn decode_scalar_fallback_warn(ty: GgmlType) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static LOGGED: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];
    let Some(slot) = LOGGED.get(ty.id() as usize) else {
        return;
    };
    if slot.load(Relaxed) {
        return;
    }
    if slot.compare_exchange(false, true, Relaxed, Relaxed).is_ok() {
        eprintln!("[flash] decode scalar fallback ty={:?}", ty);
    }
}

/// Q8_0 (34 バイトブロック = 32 要素) の AVX2+FMA 融合カーネル。
///
/// ブロックは `d: f16` (2 バイト) + `qs: [i8; 32]`。行を f32 に開かず、i8 を 8 本ずつ
/// f32 へ変換して FMA する。累積順が変わるのでスカラー経路とはビット一致しない
/// (相対 1e-6 程度)。AVX2/FMA の判定は呼び出し側で行う。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q8_0_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 34; // d(2) + qs(32)
    let nb = n_in / 32; // 行あたりのブロック数
    let rb = nb * BLK; // 行バイト数
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let q = p.add(2);
            let lo = _mm_loadu_si128(q as *const __m128i);
            let hi = _mm_loadu_si128(q.add(16) as *const __m128i);
            let x0 = xp.add(b * 32);
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo)));
            let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi)));
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(v0, dv), _mm256_loadu_ps(x0), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(v1, dv), _mm256_loadu_ps(x0.add(8)), a1);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(v2, dv), _mm256_loadu_ps(x0.add(16)), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(v3, dv), _mm256_loadu_ps(x0.add(24)), a1);
        }
        let s = _mm256_add_ps(a0, a1);
        let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        out[r] = _mm_cvtss_f32(h);
    }
}

/// [`gemv_q8_0_avx2`] の 2 行同時版 (P84)。
///
/// 1 行ずつの処理では `a0` / `a1` の FMA 依存チェーンが律速で、1 スレッドで
/// 9-13 GMAC/s しか出ない (実測: `tests/hc_mix_bench`。up の 1 行 = 10 ブロック
/// でチェーン 20 段 × ~4.5 サイクル ≈ 228 µs が実測 248 µs とほぼ一致)。
/// 隣接 2 行を同じブロック位置で処理すると、**行ごとの累積チェーンはそのまま**
/// (同じオペランド・同じ順序) で独立なチェーンが 2 本になりレイテンシが隠れる。
/// x ブロックのロードは 2 行で共有する (down の x 再読みが半分になる)。
/// 出力は classic 版と**ビット一致**する (行ごとの演算順序を一切変えていない)。
/// 奇数行の端数は最後に 1 行ずつ classic と同じループで回す。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q8_0_avx2_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    const BLK: usize = 34; // d(2) + qs(32)
    let nb = n_in / 32; // 行あたりのブロック数
    let rb = nb * BLK; // 行バイト数
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();
    let npair = n_out & !1usize;

    let mut r = 0usize;
    while r < npair {
        let row0 = bp.add(r * rb);
        let row1 = bp.add((r + 1) * rb);
        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        for b in 0..nb {
            let x0 = xp.add(b * 32);
            // x ブロックは 2 行で共有 (1 回だけ読む)。
            let xv0 = _mm256_loadu_ps(x0);
            let xv1 = _mm256_loadu_ps(x0.add(8));
            let xv2 = _mm256_loadu_ps(x0.add(16));
            let xv3 = _mm256_loadu_ps(x0.add(24));
            let p0 = row0.add(b * BLK);
            let p1 = row1.add(b * BLK);
            // 行 r (classic と同じ順: lo の下位 → a0、lo の上位 → a1、
            // hi の下位 → a0、hi の上位 → a1)。
            let dv0 = _mm256_set1_ps(
                half::f16::from_bits(std::ptr::read_unaligned(p0 as *const u16)).to_f32(),
            );
            let q0 = p0.add(2);
            let l0 = _mm_loadu_si128(q0 as *const __m128i);
            let h0 = _mm_loadu_si128(q0.add(16) as *const __m128i);
            a00 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l0)), dv0),
                xv0,
                a00,
            );
            a01 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(l0))),
                    dv0,
                ),
                xv1,
                a01,
            );
            a00 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h0)), dv0),
                xv2,
                a00,
            );
            a01 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(h0))),
                    dv0,
                ),
                xv3,
                a01,
            );
            // 行 r+1 (行 r と独立なチェーン)。
            let dv1 = _mm256_set1_ps(
                half::f16::from_bits(std::ptr::read_unaligned(p1 as *const u16)).to_f32(),
            );
            let q1 = p1.add(2);
            let l1 = _mm_loadu_si128(q1 as *const __m128i);
            let h1 = _mm_loadu_si128(q1.add(16) as *const __m128i);
            a10 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l1)), dv1),
                xv0,
                a10,
            );
            a11 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(l1))),
                    dv1,
                ),
                xv1,
                a11,
            );
            a10 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h1)), dv1),
                xv2,
                a10,
            );
            a11 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(h1))),
                    dv1,
                ),
                xv3,
                a11,
            );
        }
        out[r] = q8_hadd(a00, a01);
        out[r + 1] = q8_hadd(a10, a11);
        r += 2;
    }
    // 端数の 1 行 (n_out が奇数のとき) は classic と同じ 1 行ループ。
    if n_out != npair {
        let row = bp.add(npair * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let q = p.add(2);
            let lo = _mm_loadu_si128(q as *const __m128i);
            let hi = _mm_loadu_si128(q.add(16) as *const __m128i);
            let x0 = xp.add(b * 32);
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo)));
            let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi)));
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(v0, dv), _mm256_loadu_ps(x0), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(v1, dv), _mm256_loadu_ps(x0.add(8)), a1);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(v2, dv), _mm256_loadu_ps(x0.add(16)), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(v3, dv), _mm256_loadu_ps(x0.add(24)), a1);
        }
        out[npair] = q8_hadd(a0, a1);
    }
}

/// Q8_0 カーネルの末尾の横加算 (`a0 + a1` をスカラーへ)。classic 版と同じ順。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn q8_hadd(a0: std::arch::x86_64::__m256, a1: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm256_add_ps(a0, a1);
    let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
    _mm_cvtss_f32(h)
}

/// IQ 系 4 型の「ブロック内 8 要素」を f32 レーンへ開く共通部品。
///
/// `KIND`: 0 = IQ4_NL (32 要素/18 B)、1 = Q2_0 (64 要素/18 B)、
/// 2 = IQ2_S (256 要素/82 B)、3 = IQ3_XXS (256 要素/98 B)。
/// `h` はブロック内の 8 要素グループ番号で、`h * 8` 要素目から始まる。
/// 係数 (`d` やスケール) を掛けた**重み値そのもの**を返す。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::missing_safety_doc)]
unsafe fn iq_vec8<const KIND: u8>(p: *const u8, h: usize) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    match KIND {
        // ---- IQ4_NL: d(f16) + qs[16] を 16 エントリ表で引く ----------------------
        0 => {
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let t16 = _mm_loadu_si128(crate::kquant::kvalues_iq4nl().as_ptr() as *const __m128i);
            // 8 要素ぶん (8 バイト) だけ読む。ブロックは 18 バイトなので
            // 16 バイト読みだと最終ブロックで行末を越える。
            let q = _mm_loadl_epi64(p.add(2 + (h % 2) * 8) as *const __m128i);
            let idx = if h < 2 {
                _mm_and_si128(q, _mm_set1_epi8(0x0f))
            } else {
                _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0f))
            };
            let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(t16, idx)));
            _mm256_mul_ps(v, dv)
        }
        // ---- Q2_0: d(f16) + qs[16]、2 ビット (値は (q-1)) -----------------------
        1 => {
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let qs = p.add(2);
            let b0 = *qs.add(h * 2) as i32;
            let b1 = *qs.add(h * 2 + 1) as i32;
            let bcast = _mm256_setr_epi32(b0, b0, b0, b0, b1, b1, b1, b1);
            let shifts = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
            let codes = _mm256_and_si256(_mm256_srlv_epi32(bcast, shifts), _mm256_set1_epi32(3));
            let f = _mm256_sub_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(1.0));
            _mm256_mul_ps(f, dv)
        }
        // ---- IQ2_S: 8 要素 = 格子 1 本 (u64) + 符号 1 バイト ---------------------
        2 => {
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let ib = h / 4;
            let l = h % 4;
            let sc = *p.add(74 + ib);
            let db = d
                * if l < 2 {
                    (0.5 + (sc & 0xf) as f32) * 0.25
                } else {
                    (0.5 + (sc >> 4) as f32) * 0.25
                };
            let qhb = *p.add(66 + ib) as usize;
            let idx = (*p.add(2 + ib * 4 + l) as usize) | ((qhb << (8 - 2 * l)) & 0x300);
            let g = crate::kquant::iq2s_grid().as_ptr().add(idx) as *const i8;
            let sg = *p.add(34 + ib * 4 + l) as i32;
            let vi = _mm_loadl_epi64(g as *const __m128i);
            let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi));
            // レーンごとにビット位置が違うので、比較で符号ビット (bit31) を作る。
            let hit = _mm256_and_si256(
                _mm256_set1_epi32(sg),
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
            );
            let pos = _mm256_cmpeq_epi32(hit, _mm256_setzero_si256());
            let neg = _mm256_andnot_si256(pos, _mm256_set1_epi32(i32::MIN));
            _mm256_mul_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg)), _mm256_set1_ps(db))
        }
        // ---- IQ3_XXS: 8 要素 = 4 要素の格子 2 本 + 符号表 ------------------------
        _ => {
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let ib = h / 4;
            let l = h % 4;
            let aux32 = std::ptr::read_unaligned(p.add(66 + ib * 4) as *const u32);
            let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
            let sg = *crate::kquant::ksigns_iq2xs().as_ptr().add(((aux32 >> (7 * l)) & 127) as usize) as i32;
            let g1 = *crate::kquant::iq3xxs_grid().as_ptr().add(*p.add(2 + ib * 8 + 2 * l) as usize) as u64;
            let g2 = *crate::kquant::iq3xxs_grid().as_ptr().add(*p.add(2 + ib * 8 + 2 * l + 1) as usize) as u64;
            let bytes = (g1 | (g2 << 32)).to_le_bytes();
            let vi = _mm_loadl_epi64(bytes.as_ptr() as *const __m128i);
            let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi));
            let hit = _mm256_and_si256(
                _mm256_set1_epi32(sg),
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
            );
            let pos = _mm256_cmpeq_epi32(hit, _mm256_setzero_si256());
            let neg = _mm256_andnot_si256(pos, _mm256_set1_epi32(i32::MIN));
            _mm256_mul_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg)), _mm256_set1_ps(db))
        }
    }
}

/// IQ 系の `(ブロックバイト数, ブロック内の 8 要素グループ数)`。
const fn iq_geom(kind: u8) -> (usize, usize) {
    match kind {
        0 => (18, 4),
        1 => (18, 8),
        2 => (82, 32),
        _ => (98, 32),
    }
}

/// IQ 系 4 型の 1 行 GEMV (1 トークン)。`expert_gemv_inner` から呼ぶ。
///
/// 行ごとに 8 要素ベクトルを 1 本作り、2 本の累積 (`a0`/`a1` をグループ番号の
/// 偶奇で振り分け) へ FMA する。累積順はスカラー経路と違う (相対 1e-6 程度)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq<const KIND: u8>(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let (blk, nvec) = iq_geom(KIND);
    let nb = n_in / (nvec * 8);
    let rb = nb * blk;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * blk);
            let xb = xp.add(b * nvec * 8);
            for h in 0..nvec {
                let v = iq_vec8::<KIND>(p, h);
                let xo = xb.add(h * 8);
                if h % 2 == 0 {
                    a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(xo), a0);
                } else {
                    a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(xo), a1);
                }
            }
        }
        let s = _mm256_add_ps(a0, a1);
        let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        out[r] = _mm_cvtss_f32(h);
    }
}

/// 8 レーン f32 の横加算。**足す順序は [`gemv_iq`] のインライン展開と同じ**
/// (下位 128 + 上位 128 → movehl → shuffle 0x55) なので、値はビット一致する。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::missing_safety_doc)]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
    _mm_cvtss_f32(h)
}

/// `DENNO_IQ_KERNEL` (P80): IQ 系 GEMV の実装選択。
///
/// - `v2` = 8 要素グループを 1 本ずつ作る従来カーネル ([`gemv_iq`])
/// - `v3` = 副ブロック 32 要素 (4 グループ) をまとめて作る新カーネル ([`gemv_iq_ib`]、既定)
///
/// どちらも **1 行あたりの累積順は同じ** なので出力はビット一致する
/// (`h` 昇順・偶奇 2 本の累積・横加算の順序を変えない)。
/// v3 は IQ2_S (1.87x) / IQ3_XXS (1.62x) でだけ速い。IQ4_NL / Q2_0 は副ブロックで
/// 共有できるスカラーが無く、v3 にすると 1.03x / 0.93〜0.99x (ブレ)なので v2 のまま。
fn iq_kernel_v3() -> bool {
    #[cfg(test)]
    if let Some(v) = iq_v3_force() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("DENNO_IQ_KERNEL")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            // 既定は v2。v3 は実機 (Swift-1.5 IQ3_S, 1196 tok) で
            // prefill 79.4 -> 85.6 s (71 -> 77 ms/tok)、decode 246 -> 245 ms/tok
            // と **prefill が 8 % 遅い**。マイクロベンチの 1.87 倍は L2 常駐の
            // 重みでの話で、実機では出ない。`DENNO_IQ_KERNEL=v3` で戻せる。
            Some("v3") | Some("ib") | Some("on")
        )
    })
}

/// テストが env (プロセスで 1 回しか読めない) を迂回して経路を固定するための上書き。
/// `-1` = 未設定 (env を見る)。
#[cfg(test)]
static IQ_V3_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

#[cfg(test)]
fn iq_v3_force() -> Option<bool> {
    match IQ_V3_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        -1 => None,
        v => Some(v != 0),
    }
}

/// テスト用: 経路を固定する (`None` で env の解釈に戻る)。
#[cfg(test)]
fn set_iq_kernel_for_test(v: Option<bool>) {
    IQ_V3_FORCE.store(match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    }, std::sync::atomic::Ordering::Relaxed);
}

/// テスト用: v3 カーネルが実際に発火した回数。
#[cfg(test)]
static IQ_V3_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `DENNO_IQ_KERNEL` に従って IQ 系 GEMV の実体を選ぶ (1 行入口の関数ポインタ)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq_dispatch<const KIND: u8>(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) {
    // 副ブロック (32 要素) を 4 グループで共有できるのは IQ2_S / IQ3_XXS だけ。
    // IQ4_NL / Q2_0 は v3 にすると横ばい〜わずかに遅い (0.93〜0.99x) ので v2 のまま。
    if KIND >= 2 && iq_kernel_v3() {
        #[cfg(test)]
        IQ_V3_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        gemv_iq_ib::<KIND>(blocks, n_in, n_out, x, out);
    } else {
        gemv_iq::<KIND>(blocks, n_in, n_out, x, out);
    }
}

/// 8 要素の格子値 (int8) に符号バイトを掛けて f32 8 レーンへ広げる。
///
/// 符号は「bit j が立っていれば負」(`ksigns_iq2xs` と同じ約束)で、
/// f32 の符号ビット (bit31) を XOR するのと同じ値になる。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::missing_safety_doc)]
unsafe fn iq_sign_i8(
    vi: std::arch::x86_64::__m128i,
    sg: i32,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi));
    // レーンごとにビット位置が違うので、比較で符号ビットを作る。
    let hit = _mm256_and_si256(
        _mm256_set1_epi32(sg),
        _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
    );
    let pos = _mm256_cmpeq_epi32(hit, _mm256_setzero_si256());
    let neg = _mm256_andnot_si256(pos, _mm256_set1_epi32(i32::MIN));
    _mm256_xor_ps(v, _mm256_castsi256_ps(neg))
}

/// 1 ブロック内の 4 グループ (32 要素) ぶんの重みベクトルをまとめて作る。
///
/// IQ2_S / IQ3_XXS では **ブロック内の副ブロック `ib` が 4 グループを共有する** ので、
/// `qh` / `scale` / `aux32` のロードと `ib` 由来のアドレス計算を 4 グループで 1 回に
/// する (従来は 8 要素ごとに同じバイトを読み直していた)。戻り値の並びは
/// `h = 4g + l` の昇順で、[`iq_vec8`] を 4 回呼んだのと同じ値。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::missing_safety_doc)]
unsafe fn iq_vec8_4<const KIND: u8>(p: *const u8, g: usize) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;

    if KIND < 2 {
        return [
            iq_vec8::<KIND>(p, 4 * g),
            iq_vec8::<KIND>(p, 4 * g + 1),
            iq_vec8::<KIND>(p, 4 * g + 2),
            iq_vec8::<KIND>(p, 4 * g + 3),
        ];
    }

    let mut out = [_mm256_setzero_ps(); 4];
    let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
    if KIND == 2 {
        let qhb = *p.add(66 + g) as usize;
        let sc = *p.add(74 + g);
        let db0 = d * ((0.5 + (sc & 0xf) as f32) * 0.25);
        let db1 = d * ((0.5 + (sc >> 4) as f32) * 0.25);
        let gp = crate::kquant::iq2s_grid().as_ptr();
        for l in 0..4 {
            let idx = (*p.add(2 + g * 4 + l) as usize) | ((qhb << (8 - 2 * l)) & 0x300);
            let vi = _mm_loadl_epi64(gp.add(idx) as *const __m128i);
            let sg = *p.add(34 + g * 4 + l) as i32;
            let vs = iq_sign_i8(vi, sg);
            out[l] = _mm256_mul_ps(vs, _mm256_set1_ps(if l < 2 { db0 } else { db1 }));
        }
    } else {
        let aux32 = std::ptr::read_unaligned(p.add(66 + g * 4) as *const u32);
        let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
        let gp = crate::kquant::iq3xxs_grid().as_ptr();
        let ks = crate::kquant::ksigns_iq2xs().as_ptr();
        // task 3711: 8 本の格子インデックスは連続 8 バイトなので 1 回で読む
        // (ロード 8 本 -> 1 本。値は同じ = 同じ索引)。
        let idx8 = std::ptr::read_unaligned(p.add(2 + g * 8) as *const u64);
        for l in 0..4 {
            let sg = *ks.add(((aux32 >> (7 * l)) & 127) as usize) as i32;
            let g1 = *gp.add(((idx8 >> (16 * l)) & 0xff) as usize);
            let g2 = *gp.add(((idx8 >> (16 * l + 8)) & 0xff) as usize);
            // 8 要素 = g1 の 4 バイト + g2 の 4 バイト (下位 64 ビットに詰める)。
            // スタック経由の `to_le_bytes` をやめて movq 1 本にする。
            let vi = _mm_cvtsi64_si128(((g1 as u64) | ((g2 as u64) << 32)) as i64);
            let vs = iq_sign_i8(vi, sg);
            out[l] = _mm256_mul_ps(vs, _mm256_set1_ps(db));
        }
    }
    out
}

/// IQ 系 4 型の 1 行 GEMV (P80 の新経路、`DENNO_IQ_KERNEL=v3`)。
///
/// [`iq_vec8_4`] で 32 要素 (4 グループ) ずつ重みベクトルを作り、`x` の 32 要素と
/// 1 行ぶん積和する。**累積順は [`gemv_iq`] と同じ** (`h` 昇順・偶奇 2 本・
/// 横加算の順序を変えない) なので出力はビット一致する。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq_ib<const KIND: u8>(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let (blk, nvec) = iq_geom(KIND);
    let nb = n_in / (nvec * 8);
    let rb = nb * blk;
    let ng = nvec / 4; // 1 ブロック内の 32 要素単位の数
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * blk);
            let xb = xp.add(b * nvec * 8);
            for g in 0..ng {
                let vs = iq_vec8_4::<KIND>(p, g);
                for l in 0..4 {
                    let xv = _mm256_loadu_ps(xb.add(g * 32 + l * 8));
                    if l % 2 == 0 {
                        a0 = _mm256_fmadd_ps(vs[l], xv, a0);
                    } else {
                        a1 = _mm256_fmadd_ps(vs[l], xv, a1);
                    }
                }
            }
        }
        out[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/// IQ 系 4 型のバッチ GEMM (`m` トークン)。prefill の expert 経路。
///
/// トークン方向を 4 本ずつまとめ、1 本の重みベクトルを 4 トークンで使い回す。
/// 累積は 1 トークンあたり 2 本 (`h` の偶奇) で [`gemv_iq`] と同じ順序なので、
/// `m = 1` のとき [`gemv_iq`] とビット一致する。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq<const KIND: u8>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const TG: usize = 4; // 同時に回すトークン数
    let (blk, nvec) = iq_geom(KIND);
    let nb = n_in / (nvec * 8);
    let rb = nb * blk;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();

    for r in r0..r1 {
        let row = bp.add(r * rb);
        let mut t0 = 0usize;
        while t0 < m {
            let tg = TG.min(m - t0);
            let mut acc = [[_mm256_setzero_ps(); 2]; TG];
            for b in 0..nb {
                let p = row.add(b * blk);
                for h in 0..nvec {
                    let v = iq_vec8::<KIND>(p, h);
                    let e = h % 2;
                    let xo = h * 8;
                    for (g, a) in acc.iter_mut().enumerate().take(tg) {
                        let xr = xp.add((t0 + g) * n_in + b * nvec * 8 + xo);
                        a[e] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xr), a[e]);
                    }
                }
            }
            for (g, a) in acc.iter().enumerate().take(tg) {
                let s = _mm256_add_ps(a[0], a[1]);
                let hh = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
                let hh = _mm_add_ps(hh, _mm_movehl_ps(hh, hh));
                let hh = _mm_add_ss(hh, _mm_shuffle_ps(hh, hh, 0x55));
                *out.add((t0 + g) * stride + (r - r0)) = _mm_cvtss_f32(hh);
            }
            t0 += tg;
        }
    }
}

/// `DENNO_GEMM_IQ_V2` (P83): prefill の IQ 系バッチ GEMM の実装選択。
///
/// - 既定 / `1` = IQ2_S / IQ3_XXS (256 要素ブロック) は dequant を 1 ブロック 1 回に
///   まとめた新経路 ([`gemm_iq_v2`])。IQ4_NL / Q2_0 (32/64 要素) は従来カーネルのまま
///   (bench83 実測: down 形では v2 が 0.57-0.94x しか出ない)。
/// - `0` = 全型を従来の 4 トークン使い回し ([`gemm_iq`]) に戻す逃げ道
///
/// 判定はプロセスで 1 回だけ ([`std::sync::OnceLock`])。
///
/// テスト用: v2 カーネルが dispatcher から実際に発火した回数 (プロセス全体)。
#[cfg(test)]
static GEMM_IQ_V2_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト用: v2 経路の発火を数える (off のビルドでは何もしない)。
#[inline]
fn gemm_iq_v2_fired() {
    #[cfg(test)]
    GEMM_IQ_V2_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn gemm_iq_v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("DENNO_GEMM_IQ_V2")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// IQ 系 4 型のバッチ GEMM (`m` トークン) — dequant を 1 ブロック 1 回にした版 (P83)。
///
/// 本番の dispatcher は IQ2_S / IQ3_XXS だけをここに振る ([`gemm_iq_v2_enabled`])。
/// IQ4_NL / Q2_0 は [`gemm_iq`] のまま (下記の構成の弱点: ブロックが小さいと
/// 累積のメモリ出し入れが FMA 1 回あたり 1 回に達する)。
///
/// [`gemm_iq`] は重みベクトル 1 本 (8 要素) を 4 トークン (TG) で使い回すが、
/// `m > TG` のとき同じ 8 要素を `ceil(m / TG)` 回 dequant し直す。IQ2_S / IQ3_XXS
/// は dequant が重い (格子表引き + 符号展開) ので、prefill ではこれが支配的になる。
///
/// この版は **ブロックごとに 1 回だけ dequant して f32 タイル (`nvec` 本の
/// `__m256`、IQ2_S / IQ3_XXS で 256 要素 = 1 KB) を作り**、全トークンの FMA で
/// 使い回す。タイルの値は [`iq_vec8`] と 1 ビットも違わない ([`iq_vec8_4`] は
/// 4 グループをまとめて作るだけで値は同じ)。累積はトークンごとに「ブロック昇順 →
/// ブロック内 `h` 昇順 → 偶奇 2 本」で [`gemm_iq`] と同じ順序、横加算も同じなので
/// **出力はビット一致**する (m が TG の倍数でなくても同じ)。
///
/// 累積器はトークンあたり 2 本だが `m` 分はレジスタに収まらないのでメモリに置く
/// ([`gemm_q8_0_avx2`] と同じ構成)。ブロック 1 回ごとに 4 トークンぶんを
/// レジスタに引き取って `h` ループを回し、書き戻す。
///
/// `DENNO_GEMM_IQ_KPROF=1` のとき、[`crate::model::gemm_iq_kprof::SAMPLE_EVERY`]
/// ブロックに 1 回 `rdtsc` でタイル生成 (dequant) と FMA を切り分けて積む
/// (比率を見るためのもの。本体の分岐は 1 回だけで、off なら計測はゼロコスト)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq_v2<const KIND: u8>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const TG: usize = 4; // レジスタに置くトークン数 (累積 8 本 + タイル/活性で 10 本程度)
    let prof = crate::model::gemm_iq_kprof::on();
    let (blk, nvec) = iq_geom(KIND);
    let ng = nvec / 4; // 1 ブロック内の 32 要素 (4 グループ) 単位の数
    let nb = n_in / (nvec * 8);
    let rb = nb * blk;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();

    // トークンごとの 8 レーン累積 2 本 (行をまたいで使い回す)。
    let mut acc = vec![[_mm256_setzero_ps(); 2]; m];
    // ブロック 1 個ぶんの重みタイル。`nvec` は型で固定 (最大 32 = IQ2_S / IQ3_XXS)。
    let mut tile = [_mm256_setzero_ps(); 32];

    for r in r0..r1 {
        let row = bp.add(r * rb);
        for a in acc.iter_mut() {
            *a = [_mm256_setzero_ps(); 2];
        }
        for b in 0..nb {
            let p = row.add(b * blk);
            // rdtsc は 1 回 20-30 サイクルなので 8 ブロックに 1 回だけ取る
            // (比率は偏らない。絶対値の歪みは 1 割程度に収まる)。
            let sample = prof && b % crate::model::gemm_iq_kprof::SAMPLE_EVERY == 0;
            let td0 = if sample { _rdtsc() } else { 0 };
            for g in 0..ng {
                let vs = iq_vec8_4::<KIND>(p, g);
                tile[g * 4] = vs[0];
                tile[g * 4 + 1] = vs[1];
                tile[g * 4 + 2] = vs[2];
                tile[g * 4 + 3] = vs[3];
            }
            let td1 = if sample { _rdtsc() } else { 0 };
            let xbb = xp.add(b * nvec * 8);
            // 満杯グループ (TG=4)。g のループは定数回なので完全展開され、
            // 累積 8 本はレジスタに乗る (動的な tg のままだと実測 2 倍遅い)。
            let mut t = 0usize;
            while t + TG <= m {
                let mut a0 = [_mm256_setzero_ps(); TG];
                let mut a1 = [_mm256_setzero_ps(); TG];
                a0[0] = acc[t][0];
                a1[0] = acc[t][1];
                a0[1] = acc[t + 1][0];
                a1[1] = acc[t + 1][1];
                a0[2] = acc[t + 2][0];
                a1[2] = acc[t + 2][1];
                a0[3] = acc[t + 3][0];
                a1[3] = acc[t + 3][1];
                for h in 0..nvec {
                    let v = tile[h];
                    let x0 = xbb.add(t * n_in + h * 8);
                    if h % 2 == 0 {
                        a0[0] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0), a0[0]);
                        a0[1] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0.add(n_in)), a0[1]);
                        a0[2] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0.add(2 * n_in)), a0[2]);
                        a0[3] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0.add(3 * n_in)), a0[3]);
                    } else {
                        a1[0] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0), a1[0]);
                        a1[1] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0.add(n_in)), a1[1]);
                        a1[2] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0.add(2 * n_in)), a1[2]);
                        a1[3] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0.add(3 * n_in)), a1[3]);
                    }
                }
                acc[t][0] = a0[0];
                acc[t][1] = a1[0];
                acc[t + 1][0] = a0[1];
                acc[t + 1][1] = a1[1];
                acc[t + 2][0] = a0[2];
                acc[t + 2][1] = a1[2];
                acc[t + 3][0] = a0[3];
                acc[t + 3][1] = a1[3];
                t += TG;
            }
            // 端数 (m が TG の倍数でないときの残り 1..3 トークン)。
            // ここは動的 tg のまま (全体の FMA に占める割合は m/TG 分の 1 以下)。
            if t < m {
                let tg = m - t;
                let mut a0 = [_mm256_setzero_ps(); TG];
                let mut a1 = [_mm256_setzero_ps(); TG];
                for g in 0..tg {
                    a0[g] = acc[t + g][0];
                    a1[g] = acc[t + g][1];
                }
                for h in 0..nvec {
                    let v = tile[h];
                    let e = h % 2;
                    for g in 0..tg {
                        let xr = xbb.add((t + g) * n_in + h * 8);
                        if e == 0 {
                            a0[g] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xr), a0[g]);
                        } else {
                            a1[g] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xr), a1[g]);
                        }
                    }
                }
                for g in 0..tg {
                    acc[t + g][0] = a0[g];
                    acc[t + g][1] = a1[g];
                }
            }
            if sample {
                let td2 = _rdtsc();
                crate::model::gemm_iq_kprof::add_deq(td1.wrapping_sub(td0), m);
                crate::model::gemm_iq_kprof::add_fma(td2.wrapping_sub(td1), m);
            }
        }
        // 書き込み区間 (横加算 + out store) を行サンプルで積む (P85)。
        let wsample = prof && (r - r0) % crate::model::gemm_iq_kprof::SAMPLE_EVERY == 0;
        let tw0 = if wsample { _rdtsc() } else { 0 };
        for g in 0..m {
            let s = _mm256_add_ps(acc[g][0], acc[g][1]);
            let hh = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
            let hh = _mm_add_ps(hh, _mm_movehl_ps(hh, hh));
            let hh = _mm_add_ss(hh, _mm_shuffle_ps(hh, hh, 0x55));
            *out.add(g * stride + (r - r0)) = _mm_cvtss_f32(hh);
        }
        if wsample {
            crate::model::gemm_iq_kprof::add_write(_rdtsc().wrapping_sub(tw0), m);
        }
    }
}

/// `DENNO_GEMM_IQ_Z` (P85): IQ 系バッチ GEMM の AVX-512 版を使うか。
///
/// - 既定 / `1` = 対応 CPU (avx512f + avx512dq) で [`gemm_iq_z`] に振る。
///   ただし `nb % NBLK == 0` の形 (実機の k=2560 / k=640) に限る。
/// - `0` = [`gemm_iq_v2`] / [`gemm_iq`] に戻す逃げ道。
///
/// 判定はプロセスで 1 回だけ ([`std::sync::OnceLock`])。
pub fn gemm_iq_z_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("DENNO_GEMM_IQ_Z")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// ZMM 版のトークングループ幅 (`DENNO_GEMM_IQ_Z_TG`、4 または 8)。
/// 既定 8 は bench85 実測 (このコンテナ, 1T, 交互 A/B min) による:
/// IQ2_S / IQ3_XXS は tg8 が最良 (m=64 で 34.3 / 60.0 GMAC/s)、IQ4_NL だけは
/// tg4 が 5-8% 良いが tg8 でも v1 比 1.1 倍。実機での A/B は `=4`。
pub fn gemm_iq_z_tg() -> usize {
    static TG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TG.get_or_init(|| match std::env::var("DENNO_GEMM_IQ_Z_TG").ok().as_deref() {
        Some("4") => 4,
        _ => 8,
    })
}

/// ZMM 版の行ペア幅 (`DENNO_GEMM_IQ_Z_R`、1 または 2)。
/// 既定 2 (bench85 実測: R=2 は R=1 比 1.3-2.5 倍。x の 1 ロードを 2 行で
/// 使い回すことでロードポートの頭打ちが外れる。R=1 は v2 と同程度か悪い)。
pub fn gemm_iq_z_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| match std::env::var("DENNO_GEMM_IQ_Z_R").ok().as_deref() {
        Some("1") => 1,
        _ => 2,
    })
}

/// ZMM 版が実行時に使えるか (CPU 機能 + env)。
pub fn gemm_iq_z_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            gemm_iq_z_enabled()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// 型ごとの ZMM 版 1 ラウンドのブロック数。`nb % NBLK == 0` の形だけ振れる。
///
/// - IQ2_S / IQ3_XXS (256 要素ブロック): 1 ブロック = 1 ラウンド (16 h ペア)。
/// - IQ4_NL (32 要素): 4 ブロック = 128 要素 = 8 h ペア (k=640 で nb=20 が割り切れる)。
/// - Q2_0 (64 要素): 5 ブロック = 320 要素 = 20 h ペア (k=640 で nb=10 が割り切れる)。
fn gemm_iq_z_nblk(kind: u8) -> usize {
    match kind {
        0 => 4,
        1 => 5,
        _ => 1,
    }
}

/// テスト用: ZMM カーネルが dispatcher から実際に発火した回数 (プロセス全体)。
#[cfg(test)]
static GEMM_IQ_Z_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// テスト用: ZMM 経路の発火を数える。
#[inline]
fn gemm_iq_z_fired() {
    #[cfg(test)]
    GEMM_IQ_Z_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// IQ 系 4 型のバッチ GEMM — AVX-512 (ZMM) 版 (P85)。
///
/// [`gemm_iq_v2`] の構成を 512 ビットに持ち上げたもの。**ビット一致の仕組み**:
///
/// - ZMM 1 本 = 16 要素 = 8 要素グループ 2 個の詰め合わせ。**下位 256 ビット =
///   偶数グループ (v1/v2 の `a0`)、上位 256 ビット = 奇数グループ (`a1`)**。
///   タイルは [`iq_vec8_4`] の 4 本の `__m256` を 2 本の ZMM に詰めるだけで、
///   値は 1 ビットも違わない。
/// - `x` も 16 要素 (2 グループぶん) を 1 本の ZMM で読むので、1 FMA が下位レーンに
///   偶数グループの積和、上位レーンに奇数グループの積和を同時に足す。レーンごとの
///   FMA 列は v1/v2 と完全に同じ (偶数チェーン = グループ昇順、奇数チェーン = 同じ。
///   FMA はレーン独立なので、2 グループを 1 命令にまとめても丸め順は変わらない)。
/// - 行末の横加算は ZMM を 256 ビット 2 本に割って v2 と同じ 4 段
///   (`a0 + a1` → low+high → movehl → shuffle 0x55) で行う。
///
/// v2 との速度上の違い:
/// - 1 ラウンド = `NBLK` ブロック (IQ2_S/IQ3_XXS: 1 = 256 要素、IQ4_NL: 4 = 128 要素、
///   Q2_0: 5 = 320 要素)。ラウンドが大きいほど累積のメモリ往復が 1 FMA あたり薄くなる
///   (IQ4_NL/Q2_0 は P83 の v2 がこの往復で負けたので、ラウンドをまとめた)。
/// - トークンを `TC=64` ずつのチャンクに切って行を回す (m が大きいとき x のチャンクが
///   L2 に常駐する。v2 は x 全体が L2 を超えると落ちる)。
/// - `R=2` のとき 2 行を同時に回し、x の 1 ロードを 2 行で使い回す (行は互いに独立な
///   ので、x を共有しても各トークンの累積チェーンは変わらない)。
///
/// dispatcher は `nb % NBLK == 0` の形 (実機の k=2560 / k=640) だけここに振る。
/// 累積器のメモリ往復は 1 ラウンドごとで、往復で丸めは起こらない (ビットの保存)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512dq")]
unsafe fn gemm_iq_z<const KIND: u8, const NBLK: usize, const TG: usize, const R: usize>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const TC: usize = 64; // トークンチャンク (x の L2 常駐幅)

    let (blk, nvec) = iq_geom(KIND);
    let ng = nvec / 4; // 1 ブロック内の iq_vec8_4 呼び出し数
    let nb = n_in / (nvec * 8);
    let nr = nb / NBLK; // ラウンド数 (dispatcher が割り切れる形だけ渡す)
    let rb = nb * blk;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let prof = crate::model::gemm_iq_kprof::on();

    // トークンごとの累積 1 本 (下位 256 = 偶数チェーン a0、上位 256 = 奇数チェーン a1)。
    let mut acc = [[_mm512_setzero_ps(); TC]; R];
    // ラウンド 1 個ぶんの重みタイル。実際に使うのは先頭 `nh` 本
    // (= NBLK * nvec / 2、最大 20 = Q2_0)。配列長は固定最大値で確保する
    // (ジェネリクスの算術は配列長に書けない。nh は const fn の定数畳み込みで
    // 各単一化ごとに定数になるので、hp ループは LLVM が完全展開する)。
    let mut tile = [[_mm512_setzero_ps(); 20]; R];
    let nh = NBLK * iq_geom(KIND).1 / 2;
    debug_assert!(nh <= 20, "tile の固定長 20 を超えた (kind/nblk の組み合わせ)");

    let mut rc = r0;
    while rc < r1 {
        // R=2 で行が 1 余るときはこの反復を 1 行ぶんだけ書く (tile[1] / acc[1] は
        // 使われないゴミで、out へは書かない)。
        let rows = if R == 2 && rc + 1 < r1 { 2 } else { 1 };
        for t0 in (0..m).step_by(TC) {
            let tc = TC.min(m - t0);
            for a in acc.iter_mut() {
                for v in a.iter_mut() {
                    *v = _mm512_setzero_ps();
                }
            }
            for b in 0..nr {
                let sample = prof && b % crate::model::gemm_iq_kprof::SAMPLE_EVERY == 0;
                let td0 = if sample { _rdtsc() } else { 0 };
                // タイル生成: NBLK ブロックぶんを R 行分 (iq_vec8_4 の 4 本を
                // 2 本の ZMM に詰める。値は iq_vec8 と 1 ビットも違わない)。
                for ri in 0..rows {
                    let row = bp.add((rc + ri) * rb + b * NBLK * blk);
                    for bi in 0..NBLK {
                        let p = row.add(bi * blk);
                        for g in 0..ng {
                            let vs = iq_vec8_4::<KIND>(p, g);
                            tile[ri][(bi * ng + g) * 2] =
                                _mm512_insertf32x8::<1>(_mm512_castps256_ps512(vs[0]), vs[1]);
                            tile[ri][(bi * ng + g) * 2 + 1] =
                                _mm512_insertf32x8::<1>(_mm512_castps256_ps512(vs[2]), vs[3]);
                        }
                    }
                }
                let td1 = if sample { _rdtsc() } else { 0 };
                let xbb = xp.add(t0 * n_in + b * NBLK * nvec * 8);
                // 満杯グループ (TG トークン)。hp / tt / ri は定数回で完全展開され、
                // 累積 R*TG 本はレジスタに乗る (R=2, TG=8 で 16 本 = 32 本の半分)。
                let mut tg0 = 0usize;
                while tg0 + TG <= tc {
                    let mut a = [[_mm512_setzero_ps(); TG]; R];
                    for ri in 0..R {
                        for tt in 0..TG {
                            a[ri][tt] = acc[ri][tg0 + tt];
                        }
                    }
                    for hp in 0..nh {
                        let xbase = xbb.add(hp * 16);
                        for tt in 0..TG {
                            // x は行に依存しないので R=2 では 2 行で使い回す。
                            let xv = _mm512_loadu_ps(xbase.add((tg0 + tt) * n_in));
                            for ri in 0..R {
                                a[ri][tt] = _mm512_fmadd_ps(tile[ri][hp], xv, a[ri][tt]);
                            }
                        }
                    }
                    for ri in 0..R {
                        for tt in 0..TG {
                            acc[ri][tg0 + tt] = a[ri][tt];
                        }
                    }
                    tg0 += TG;
                }
                // 端数 (1..TG-1 トークン)。ここは動的 tg のまま。
                if tg0 < tc {
                    let tg = tc - tg0;
                    let mut a = [[_mm512_setzero_ps(); TG]; R];
                    for ri in 0..R {
                        for tt in 0..tg {
                            a[ri][tt] = acc[ri][tg0 + tt];
                        }
                    }
                    for hp in 0..nh {
                        let xbase = xbb.add(hp * 16);
                        for tt in 0..tg {
                            let xv = _mm512_loadu_ps(xbase.add((tg0 + tt) * n_in));
                            for ri in 0..R {
                                a[ri][tt] = _mm512_fmadd_ps(tile[ri][hp], xv, a[ri][tt]);
                            }
                        }
                    }
                    for ri in 0..R {
                        for tt in 0..tg {
                            acc[ri][tg0 + tt] = a[ri][tt];
                        }
                    }
                }
                if sample {
                    let td2 = _rdtsc();
                    crate::model::gemm_iq_kprof::add_deq(td1.wrapping_sub(td0), m);
                    crate::model::gemm_iq_kprof::add_fma(td2.wrapping_sub(td1), m);
                }
            }
            // チャンクの書き出し。横加算は v2 と同じ 4 段
            // (ZMM を 256 ビット 2 本に割ったもの = a0 + a1)。
            let wsample = prof && (rc - r0) % crate::model::gemm_iq_kprof::SAMPLE_EVERY == 0;
            let tw0 = if wsample { _rdtsc() } else { 0 };
            for ri in 0..rows {
                for tt in 0..tc {
                    let s = acc[ri][tt];
                    let s256 = _mm256_add_ps(
                        _mm512_castps512_ps256(s),
                        _mm512_extractf32x8_ps::<1>(s),
                    );
                    let hh = _mm_add_ps(
                        _mm256_castps256_ps128(s256),
                        _mm256_extractf128_ps(s256, 1),
                    );
                    let hh = _mm_add_ps(hh, _mm_movehl_ps(hh, hh));
                    let hh = _mm_add_ss(hh, _mm_shuffle_ps(hh, hh, 0x55));
                    *out.add((t0 + tt) * stride + (rc + ri - r0)) = _mm_cvtss_f32(hh);
                }
            }
            if wsample {
                crate::model::gemm_iq_kprof::add_write(_rdtsc().wrapping_sub(tw0), m);
            }
        }
        rc += rows;
    }
}

/// ZMM 版の dispatcher。`(kind, tg, rows)` で単一化したカーネルを返す
/// (`nb % NBLK == 0` の確認は呼び出し側)。対応外の組は `None`。
#[cfg(target_arch = "x86_64")]
fn gemm_iq_z_pick(kind: u8, tg: usize, rows: usize) -> Option<unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize)> {
    type K = unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize);
    let f = match (kind, tg, rows) {
        (0, 4, 1) => gemm_iq_z::<0, 4, 4, 1> as K,
        (0, 4, 2) => gemm_iq_z::<0, 4, 4, 2> as K,
        (0, 8, 1) => gemm_iq_z::<0, 4, 8, 1> as K,
        (0, 8, 2) => gemm_iq_z::<0, 4, 8, 2> as K,
        (1, 4, 1) => gemm_iq_z::<1, 5, 4, 1> as K,
        (1, 4, 2) => gemm_iq_z::<1, 5, 4, 2> as K,
        (1, 8, 1) => gemm_iq_z::<1, 5, 8, 1> as K,
        (1, 8, 2) => gemm_iq_z::<1, 5, 8, 2> as K,
        (2, 4, 1) => gemm_iq_z::<2, 1, 4, 1> as K,
        (2, 4, 2) => gemm_iq_z::<2, 1, 4, 2> as K,
        (2, 8, 1) => gemm_iq_z::<2, 1, 8, 1> as K,
        (2, 8, 2) => gemm_iq_z::<2, 1, 8, 2> as K,
        (3, 4, 1) => gemm_iq_z::<3, 1, 4, 1> as K,
        (3, 4, 2) => gemm_iq_z::<3, 1, 4, 2> as K,
        (3, 8, 1) => gemm_iq_z::<3, 1, 8, 1> as K,
        (3, 8, 2) => gemm_iq_z::<3, 1, 8, 2> as K,
        _ => return None,
    };
    Some(f)
}

/// task 3711: 小さい `m` (1..=8) の IQ 系 GEMV (AVX-512、`R` 行 x `TM` トークン)。
///
/// [`gemm_iq_z`] は `tile[2][20]` (40 ZMM) と `acc[2][8]` (16 ZMM) を確保するため、
/// `m` が小さいときはレジスタに収まらずスタックへ落ちる (タイルを読み直すたびに
/// ストア→ロードの往復が入る)。ここではタイル配列を持たず、「16 要素を開く →
/// その場で `R` 行 x `TM` トークンへ FMA」を回す。`R` 行を同時に回して x の
/// ロードを共有し、独立な依存鎖を `R` 本にする。`TM` は `m` と同じ値で単一化する
/// (累積器をレジスタに固定するため。`m > 8` は [`gemm_iq_z`] のまま)。
///
/// **値は [`gemm_iq_z`] と 1 ビットも違わない**: レーン `j` の累積は
/// ブロック昇順 → グループ昇順 → (w0, w1) の同じ順序で、同じ `iq_vec8_4` の
/// 出力に同じ FMA を掛け、最後の横加算も同じ 4 段
/// (ZMM → 256 ビット 2 本の和 → movehl → shuffle 0x55)。
///
/// 行数 `r1 - r0` は `R` の倍数であること (呼び出し側の dispatcher が確かめる)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512dq")]
unsafe fn gemm_iq_zm<const KIND: u8, const R: usize, const TM: usize>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(m, TM, "gemm_iq_zm は TM トークン専用");
    debug_assert_eq!((r1 - r0) % R, 0, "行数が R の倍数でない");
    let (blk, nvec) = iq_geom(KIND);
    let ng = nvec / 4;
    let nb = n_in / (nvec * 8);
    let rb = nb * blk;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();

    let mut rc = r0;
    while rc < r1 {
        let mut acc = [[_mm512_setzero_ps(); TM]; R];
        for a in acc.iter_mut() {
            for v in a.iter_mut() {
                *v = _mm512_setzero_ps();
            }
        }
        for b in 0..nb {
            let xbb = xp.add(b * nvec * 8);
            for g in 0..ng {
                // x は 16 要素 x TM トークン。行に依らないので R 行で共有する。
                let mut xv0 = [_mm512_setzero_ps(); TM];
                let mut xv1 = [_mm512_setzero_ps(); TM];
                for t in 0..TM {
                    let p = xbb.add(t * n_in + g * 32);
                    xv0[t] = _mm512_loadu_ps(p);
                    xv1[t] = _mm512_loadu_ps(p.add(16));
                }
                for ri in 0..R {
                    let p = bp.add((rc + ri) * rb + b * blk);
                    let vs = iq_vec8_4::<KIND>(p, g);
                    let w0 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(vs[0]), vs[1]);
                    let w1 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(vs[2]), vs[3]);
                    for t in 0..TM {
                        acc[ri][t] = _mm512_fmadd_ps(w0, xv0[t], acc[ri][t]);
                        acc[ri][t] = _mm512_fmadd_ps(w1, xv1[t], acc[ri][t]);
                    }
                }
            }
        }
        for ri in 0..R {
            for t in 0..TM {
                let s = acc[ri][t];
                let s256 = _mm256_add_ps(
                    _mm512_castps512_ps256(s),
                    _mm512_extractf32x8_ps::<1>(s),
                );
                let hh = _mm_add_ps(
                    _mm256_castps256_ps128(s256),
                    _mm256_extractf128_ps(s256, 1),
                );
                let hh = _mm_add_ps(hh, _mm_movehl_ps(hh, hh));
                let hh = _mm_add_ss(hh, _mm_shuffle_ps(hh, hh, 0x55));
                *out.add(t * stride + (rc + ri - r0)) = _mm_cvtss_f32(hh);
            }
        }
        rc += R;
    }
}

/// task 3711: 小さい `m` 版の dispatcher (`(kind, R, m)` で単一化)。
///
/// 行数が `R` の倍数でない形と `m > 8` は `None` (呼び出し側は [`gemm_iq_z`] へ)。
#[cfg(target_arch = "x86_64")]
fn gemm_iq_zm_pick(
    kind: u8,
    rows: usize,
    m: usize,
    r0: usize,
    r1: usize,
) -> Option<unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize)> {
    type K = unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize);
    if m == 0 || m > 8 || rows == 0 || (r1 - r0) % rows != 0 {
        return None;
    }
    macro_rules! pick {
        ($k:expr, $rows:expr) => {
            match m {
                1 => gemm_iq_zm::<$k, $rows, 1> as K,
                2 => gemm_iq_zm::<$k, $rows, 2> as K,
                3 => gemm_iq_zm::<$k, $rows, 3> as K,
                4 => gemm_iq_zm::<$k, $rows, 4> as K,
                5 => gemm_iq_zm::<$k, $rows, 5> as K,
                6 => gemm_iq_zm::<$k, $rows, 6> as K,
                7 => gemm_iq_zm::<$k, $rows, 7> as K,
                _ => gemm_iq_zm::<$k, $rows, 8> as K,
            }
        };
    }
    let f = match (kind, rows) {
        (0, 2) => pick!(0, 2),
        (0, 4) => pick!(0, 4),
        (1, 2) => pick!(1, 2),
        (1, 4) => pick!(1, 4),
        (2, 2) => pick!(2, 2),
        (2, 4) => pick!(2, 4),
        (3, 2) => pick!(3, 2),
        (3, 4) => pick!(3, 4),
        _ => return None,
    };
    Some(f)
}

/// Q5_1 (24 バイトブロック = 32 要素) の AVX2+FMA 融合カーネル。
///
/// ブロックは `d: f16` + `m: f16` + `qh: u32` (5 ビット目) + `qs: [u8; 16]`
/// (下位 4 ビット、要素 j と j+16 を 1 バイトに詰める)。`w = d*q + m` なので
/// `dot(w, x) = d*dot(q, x) + m*sum(x)` に分け、`sum(x)` はブロック位置ごとに
/// 1 度だけ作る。5 ビットの展開はスカラーで行う (32 要素で 100 命令程度)。
/// Q5_1 の 5 ビット目の展開を SIMD で行うか (`DENNO_Q51_SIMD=0` で従来のスカラー展開)。
///
/// スカラー展開は 1 ブロック (32 要素) あたり 16 回のループで `q[32]` を組み立ててから
/// 32 バイトのロードで読み直す (store-to-load forwarding が効かない形)。SIMD 版は
/// `vpsrlvd` で 5 ビット目を 8 レーンぶんまとめて取り出す。**値は同じ** (int→f32 の
/// 変換も積和の順も変えない) ので、出力はビット一致する。
fn q51_simd_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("DENNO_Q51_SIMD")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0") | Some("off") | Some("false")
        )
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q5_1_avx2(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    simd: bool,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 24;
    let nb = n_in / 32;
    let rb = nb * BLK;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    // ブロック位置ごとの `sum(x[32])` (行に依らないので先に 1 回だけ)。
    let mut gsum = vec![0f32; nb];
    for (b, g) in gsum.iter_mut().enumerate() {
        let mut acc = 0f32;
        for j in 0..32 {
            acc += *xp.add(b * 32 + j);
        }
        *g = acc;
    }

    let mut q = [0f32; 32];
    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut macc = 0f32;
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let m = half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let xb = xp.add(b * 32);
            if simd {
                // 5 ビット目: 要素 j (0..16) は bit j、要素 j+16 は bit j+16 を 0x10 として足す。
                let qh = _mm256_set1_epi32(std::ptr::read_unaligned(p.add(4) as *const i32));
                let raw = _mm_loadu_si128(p.add(8) as *const __m128i);
                let lo4 = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
                let hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
                let one = _mm256_set1_epi32(1);
                let b0 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
                    one,
                ));
                let b1 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15)),
                    one,
                ));
                let b2 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23)),
                    one,
                ));
                let b3 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31)),
                    one,
                ));
                let lo = _mm256_or_si256(_mm256_cvtepu8_epi32(lo4), b0);
                let lo2 =
                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo4)), b1);
                let hi = _mm256_or_si256(_mm256_cvtepu8_epi32(hi4), b2);
                let hi2 =
                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi4)), b3);
                a0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(lo), dv),
                    _mm256_loadu_ps(xb),
                    a0,
                );
                a1 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(lo2), dv),
                    _mm256_loadu_ps(xb.add(8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(hi), dv),
                    _mm256_loadu_ps(xb.add(16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(hi2), dv),
                    _mm256_loadu_ps(xb.add(24)),
                    a3,
                );
            } else {
                let qh = std::ptr::read_unaligned(p.add(4) as *const u32);
                let qs = p.add(8);
                for j in 0..16 {
                    let byte = *qs.add(j);
                    let xh0 = (((qh >> j) << 4) & 0x10) as u8 as i32;
                    let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                    q[j] = (((byte & 0x0f) as i32) | xh0) as f32;
                    q[j + 16] = (((byte >> 4) as i32) | xh1) as f32;
                }
                let qp = q.as_ptr();
                a0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(qp), dv),
                    _mm256_loadu_ps(xb),
                    a0,
                );
                a1 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(qp.add(8)), dv),
                    _mm256_loadu_ps(xb.add(8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(qp.add(16)), dv),
                    _mm256_loadu_ps(xb.add(16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(qp.add(24)), dv),
                    _mm256_loadu_ps(xb.add(24)),
                    a3,
                );
            }
            macc += m * gsum[b];
        }
        let s01 = _mm256_add_ps(a0, a1);
        let s23 = _mm256_add_ps(a2, a3);
        let s = _mm256_add_ps(s01, s23);
        let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        out[r] = _mm_cvtss_f32(h) + macc;
    }
}

/// [`gemv_q5_1_avx2`] の**prof 版** (`DENNO_EXP_KPROF=1` のときだけ通る)。
///
/// 算術は本体と 1 命令ずつ同じ (変換→スケール乗算→FMA の順、`a0..a3` の積和順も同じ)
/// なので出力はビット一致する。ブロックごとに `rdtsc` で dequant と FMA を切り分けて
/// `exp_kprof` に積む。rdtsc の分だけ遅くなるので、**比率だけ**を読むこと。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q5_1_avx2_prof(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    mat: usize,
    simd: bool,
) {
    use std::arch::x86_64::*;
    use crate::model::exp_kprof::{add_ticks, DEQ, FMA, WB};

    const BLK: usize = 24;
    let nb = n_in / 32;
    let rb = nb * BLK;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    let mut gsum = vec![0f32; nb];
    for (b, g) in gsum.iter_mut().enumerate() {
        let mut acc = 0f32;
        for j in 0..32 {
            acc += *xp.add(b * 32 + j);
        }
        *g = acc;
    }

    let mut q = [0f32; 32];
    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut macc = 0f32;
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let m = half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let xb = xp.add(b * 32);
            let take = b % crate::model::exp_kprof::SAMPLE_EVERY == 0;
            let t0 = if take { _rdtsc() } else { 0 };
            let (w0, w1, w2, w3);
            if simd {
                let qh = _mm256_set1_epi32(std::ptr::read_unaligned(p.add(4) as *const i32));
                let raw = _mm_loadu_si128(p.add(8) as *const __m128i);
                let lo4 = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
                let hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
                let one = _mm256_set1_epi32(1);
                let b0 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),
                    one,
                ));
                let b1 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15)),
                    one,
                ));
                let b2 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23)),
                    one,
                ));
                let b3 = _mm256_slli_epi32::<4>(_mm256_and_si256(
                    _mm256_srlv_epi32(qh, _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31)),
                    one,
                ));
                let l0 = _mm256_or_si256(_mm256_cvtepu8_epi32(lo4), b0);
                let l1 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo4)), b1);
                let h0 = _mm256_or_si256(_mm256_cvtepu8_epi32(hi4), b2);
                let h1 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi4)), b3);
                w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(l0), dv);
                w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(l1), dv);
                w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(h0), dv);
                w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(h1), dv);
            } else {
                let qh = std::ptr::read_unaligned(p.add(4) as *const u32);
                let qs = p.add(8);
                for j in 0..16 {
                    let byte = *qs.add(j);
                    let xh0 = (((qh >> j) << 4) & 0x10) as u8 as i32;
                    let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                    q[j] = (((byte & 0x0f) as i32) | xh0) as f32;
                    q[j + 16] = (((byte >> 4) as i32) | xh1) as f32;
                }
                let qp = q.as_ptr();
                w0 = _mm256_mul_ps(_mm256_loadu_ps(qp), dv);
                w1 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(8)), dv);
                w2 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(16)), dv);
                w3 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(24)), dv);
            }
            macc += m * gsum[b];
            let t1 = if take { _rdtsc() } else { 0 };
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), a1);
            a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), a2);
            a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), a3);
            let t2 = if take { _rdtsc() } else { 0 };
            if take {
                add_ticks(mat, DEQ, t1.wrapping_sub(t0));
                add_ticks(mat, FMA, t2.wrapping_sub(t1));
            }
        }
        let t3 = _rdtsc();
        let s01 = _mm256_add_ps(a0, a1);
        let s23 = _mm256_add_ps(a2, a3);
        let s = _mm256_add_ps(s01, s23);
        let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
        out[r] = _mm_cvtss_f32(h) + macc;
        let t4 = _rdtsc();
        add_ticks(mat, WB, t4.wrapping_sub(t3));
    }
}

/// Q5_1 専用の入口。融合カーネルが使えなければ [`expert_gemv`] へ落ちる。
pub fn expert_gemv_q5_1_fast(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_q5_1_inner(blocks, n_in, n_out, x, out, true)
}

fn expert_gemv_q5_1_inner(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
) -> Result<()> {
    check_gemv_args(GgmlType::Q5_1, blocks, n_in, n_out, x, out)?;
    if n_in % 32 == 0 && q8_0_fused_supported() {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: 引数は check_gemv_args が検証済み (n_in%32==0 は直前で確認) で、
            // q8_0_fused_supported() が AVX2 と FMA の存在を実行時に確認している。
            let rb = n_in / 32 * 24;
            let simd = q51_simd_enabled();
            if crate::model::exp_kprof::on() {
                let mat = crate::model::exp_kprof::cur_mat();
                unsafe { gemv_q5_1_avx2_prof(blocks, n_in, n_out, x, out, mat, simd) };
                return Ok(());
            }
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                PAR_MIN_ROWS,
                PAR_MIN_CHUNK_ROWS,
                0,
                |b, o| unsafe { gemv_q5_1_avx2(b, n_in, o.len(), x, o, simd) },
            );
            return Ok(());
        }
    }
    expert_gemv_inner(
        GgmlType::Q5_1,
        blocks,
        n_in,
        n_out,
        x,
        out,
        par,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
    )
}

/// Q8_0 の融合カーネルが使えるか (AVX2 + FMA の実行時判定)。
pub fn q8_0_fused_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Q8_0 専用の入口。融合カーネルが使えなければ [`expert_gemv`] へ落ちる。
///
/// [`expert_gemv`] から自動では呼ばない (27B の 1 本の Q8_0 テンソルが
/// ビット一致契約の対象なので、使うモデル側が明示的に選ぶ)。
pub fn expert_gemv_q8_fast(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_q8_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
        false,
    )
}

/// [`expert_gemv_q8_fast`] の行並列しきい値を呼び出し側が決める版。
///
/// `hc_*_down` (320 行 × 10240) のように「既定の門番 (512 行) には届かないが
/// 1 行が長い」行列を並列化するために使う。行は独立なので `min_rows` /
/// `min_chunk` をどう選んでも出力はビット一致する (変わるのは分割の粒度だけ)。
pub(crate) fn expert_gemv_q8_fast_min(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    expert_gemv_q8_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        min_rows,
        PAR_MIN_CHUNK_ROWS_TIGHT,
        false,
    )
}

/// [`expert_gemv_q8_fast`] の 2 行同時カーネル版 (P84)。
///
/// 出力は [`expert_gemv_q8_fast`] と**ビット一致**する (行ごとの累積順序は
/// 一切変わらない。[`gemv_q8_0_avx2_2row`] のドキュメント)。
pub fn expert_gemv_q8_fast_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_q8_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
        true,
    )
}

/// [`expert_gemv_q8_fast_min`] の 2 行同時カーネル版 (P84)。
pub fn expert_gemv_q8_fast_min_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    expert_gemv_q8_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        min_rows,
        PAR_MIN_CHUNK_ROWS_TIGHT,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn expert_gemv_q8_inner(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
    min_rows: usize,
    min_chunk: usize,
    two_row: bool,
) -> Result<()> {
    check_gemv_args(GgmlType::Q8_0, blocks, n_in, n_out, x, out)?;
    if n_in % 32 == 0 && q8_0_fused_supported() {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: 引数は check_gemv_args が検証済み (n_in%32==0 は直前で確認) で、
            // q8_0_fused_supported() が AVX2 と FMA の存在を実行時に確認している。
            // 2 行版も AVX2+FMA だけで動く (行ごとの累積順序は classic 版と同じで
            // ビット一致する)。
            let rb = n_in / 32 * 34;
            let kern: unsafe fn(&[u8], usize, usize, &[f32], &mut [f32]) = if two_row {
                gemv_q8_0_avx2_2row
            } else {
                gemv_q8_0_avx2
            };
            for_each_row_chunk(blocks, n_out, rb, out, par, min_rows, min_chunk, 0, |b, o| unsafe {
                kern(b, n_in, o.len(), x, o)
            });
            return Ok(());
        }
    }
    expert_gemv_inner(
        GgmlType::Q8_0,
        blocks,
        n_in,
        n_out,
        x,
        out,
        par,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
    )
}

// ---- IQ4_XS の 1 トークン融合 GEMV (P89) ------------------------------------
//
// hc テンソル (本番モデルの実型、k=10240 / k=320 の両形を想定) と Swift 1.5 系の
// 密 IQ4_XS 層が対象。方針は [`expert_gemv_q8_fast`] と同じ:
//
// - 行ごとにブロック昇順で処理し、32 要素サブブロックごとに
//   `[0..8] -> a0` / `[8..16] -> a1` / `[16..24] -> a0` / `[24..32] -> a1`
//   のレーン割り当て (Q8_0 カーネルと同じ) で FMA する。末尾の横加算は
//   [`q8_hadd`] を使い回す。
// - dequant の値は kquant.rs の参照 (GgmlType::IQ4Xs 分岐) と 1 ビットも違わない:
//   `dl = d * (ls - 32)` と `w = dl * kvalues[nibble]` を**別々の f32 乗算**で
//   計算する (1 本の FMA に畳まない。乗算は可換なのでオペランド順は影響しない)。
// - 内積は `w * x` を FMA で累積するので、classic (dequant + [`dot_seq`]) とは
//   累積順・積の丸めが違い**ビット一致しない** (相対 1e-6 程度。Q8_0 融合と
//   同じ立場)。1 行版 / 2 行版 / 行並列しきい値の差ではビット一致する。
//
// `DENNO_IQ4XS_FAST=0` で classic 経路へ戻せる (退避路)。

/// `DENNO_IQ4XS_FAST` の値の解釈。**既定 on**。`0` / `false` / `off` のときだけ無効。
fn iq4xs_fast_from_value(v: Option<&str>) -> bool {
    match v {
        None => true,
        Some(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
    }
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
/// env はプロセスで 1 回しか読めず、テストは並列に走るので
/// [`cpu_gemv_par_enabled`] と同じく明示的な入口を用意する。
#[cfg(test)]
static IQ4XS_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: IQ4_XS 融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_iq4xs_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    IQ4XS_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_IQ4XS_FAST` をプロセスで 1 回だけ読む (既定 on)。
pub fn iq4xs_fast_enabled() -> bool {
    #[cfg(test)]
    match IQ4XS_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq4xs_fast_from_value(std::env::var("DENNO_IQ4XS_FAST").ok().as_deref()))
}

/// `DENNO_IQ3S_FAST` の値の解釈 (**既定 on**、[`iq4xs_fast_from_value`] と同じ規約)。
fn iq3s_fast_from_value(v: Option<&str>) -> bool {
    iq4xs_fast_from_value(v)
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static IQ3S_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: IQ3_S バッチ融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_iq3s_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    IQ3S_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_IQ3S_FAST` をプロセスで 1 回だけ読む (既定 on)。IQ3_S は prefill の
/// バッチ GEMM (task 97) と decode の m=1 融合 GEMV (task 117、
/// [`gemv_iq3s_avx2`]) の**両方**のゲート。`0` で両方 classic スカラーへ戻す
/// (退避路)。
pub fn iq3s_fast_enabled() -> bool {
    #[cfg(test)]
    match IQ3S_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq3s_fast_from_value(std::env::var("DENNO_IQ3S_FAST").ok().as_deref()))
}

// ---- IQ2_S / IQ3_XXS のバッチ融合 GEMM (task 99) -----------------------------
//
// Swift-1.5 形の expert gate/up の残り 2 型。P80 以降、prefill のバッチは
// [`gemm_iq`] 系 (v1 / v2 / z) に**既に入っていて**、スカラーには落ちていない。
// task 97 ([`gemm_iq4xs_avx2`] / [`gemm_iq3s_avx2`]) と同じ「ブロックごとに
// `q8_hadd`」の累計に置き替えたが、bench99 の実測 (このコンテナ, RYON=1, rep3 min)
// では m=512 で従来 z (AVX-512) 経路の 0.33-0.41x しか出ない (P97 系カーネルは
// (行, トークン) ごとの f32 累計をメモリに置くのに対し、z はトークンをグループ化して
// レジスタ累計 + 2 行で x を使い回す)。そこで **既定 off の opt-in** にする
// (`DENNO_IQ2S_FAST=1` / `DENNO_IQ3XXS_FAST=1` で発火。既定のままでは
// prefill の値も速度も 1 ビットも変わらない。実機 A/B 用)。
// `0` / 未設定で従来 gemv_iq 経路 (v1 / v2 / z。どれも同じ値) のまま。

/// `DENNO_IQ2S_FAST` の値の解釈 (**既定 off**。`1` / `true` / `on` など非零値で有効)。
fn iq2s_fast_from_value(v: Option<&str>) -> bool {
    match v {
        None => false,
        Some(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
    }
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static IQ2S_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: IQ2_S バッチ融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_iq2s_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    IQ2S_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_IQ2S_FAST` をプロセスで 1 回だけ読む (既定 off、opt-in)。
pub fn iq2s_fast_enabled() -> bool {
    #[cfg(test)]
    match IQ2S_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq2s_fast_from_value(std::env::var("DENNO_IQ2S_FAST").ok().as_deref()))
}

/// `DENNO_IQ3XXS_FAST` の値の解釈 (**既定 off**。[`iq2s_fast_from_value`] と同じ規約)。
fn iq3xxs_fast_from_value(v: Option<&str>) -> bool {
    iq2s_fast_from_value(v)
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static IQ3XXS_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: IQ3_XXS バッチ融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_iq3xxs_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    IQ3XXS_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_IQ3XXS_FAST` をプロセスで 1 回だけ読む (既定 off、opt-in)。
pub fn iq3xxs_fast_enabled() -> bool {
    #[cfg(test)]
    match IQ3XXS_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq3xxs_fast_from_value(std::env::var("DENNO_IQ3XXS_FAST").ok().as_deref()))
}

/// テスト用: IQ4_XS 融合カーネルが実際に発火した回数。
/// 「緑 = 経路が発動した証拠ではない」ので、発火の証拠としてはこのカウンタを見る。
#[cfg(test)]
pub(crate) static IQ4XS_FUSED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// ---- Q2_0 の融合 GEMV (task 95) ---------------------------------------------
//
// 本番モデル (Swift 1.5 系) の `ffn_down_exps` の実型。従来はジェネリックな
// [`gemv_iq`] (v2) を通っていたが、8 要素ごとに 2 バイトをスカラーで読んで
// `srlv` で広げる形なので dequant が頭打ちになる (このコンテナの 1 スレッド実測
// 3.48 GB/s。IQ4_NL v2 は 9.12 GB/s / bench80)。カーネルは [`gemv_q2_0_avx2`]。
// `DENNO_Q2_0_FAST=0` で classic 経路へ戻せる (退避路)。

/// `DENNO_Q2_0_FAST` の値の解釈。**既定 on** ([`iq4xs_fast_from_value`] と同じ規約)。
fn q2_0_fast_from_value(v: Option<&str>) -> bool {
    iq4xs_fast_from_value(v)
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static Q2_0_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: Q2_0 融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_q2_0_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    Q2_0_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_Q2_0_FAST` をプロセスで 1 回だけ読む (既定 on)。
pub fn q2_0_fast_enabled() -> bool {
    #[cfg(test)]
    match Q2_0_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| q2_0_fast_from_value(std::env::var("DENNO_Q2_0_FAST").ok().as_deref()))
}

/// テスト用: Q2_0 融合カーネルが実際に発火した回数 ([`IQ4XS_FUSED_CALLS`] と同じ)。
#[cfg(test)]
pub(crate) static Q2_0_FUSED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// ---- IQ4_NL の融合 GEMV m=1 (task 98) ----------------------------------------
//
// 本番モデルの `ffn_down_exps` (IQ4_NL) は decode で従来の [`gemv_iq`] (v2) を
// 通っている (9.12 GB/s / bench80)。v2 は 8 要素ごとに LUT 展開 (shuffle 1 回 +
// `cvtepi8_epi32`) を回すので、1 ブロック 32 要素に 4 回の展開列が付く。zmm 版
// ([`gemv_iq4nl_m1_avx512`]) は qs を 16 バイト 1 読みにして展開列をブロックあたり
// 2 回に圧縮する。`DENNO_IQ4NL_M1=0` で classic 経路へ戻せる (退避路)。
// AVX2 版は実 v2 比 0.925-0.945x で悪化のため dispatch から外し、task 101 で削除した。
// バッチ (prefill) 側の gemm_iq は触らない (dev1 が別 task で扱う)。

/// `DENNO_IQ4NL_M1` の値の解釈。**既定 on** ([`iq4xs_fast_from_value`] と同じ規約)。
fn iq4nl_m1_from_value(v: Option<&str>) -> bool {
    iq4xs_fast_from_value(v)
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static IQ4NL_M1_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: IQ4_NL 融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_iq4nl_m1_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    IQ4NL_M1_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_IQ4NL_M1` をプロセスで 1 回だけ読む (既定 on)。
pub fn iq4nl_m1_enabled() -> bool {
    #[cfg(test)]
    match IQ4NL_M1_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq4nl_m1_from_value(std::env::var("DENNO_IQ4NL_M1").ok().as_deref()))
}

/// テスト用: IQ4_NL 融合カーネルが実際に発火した回数 ([`Q2_0_FUSED_CALLS`] と同じ)。
#[cfg(test)]
pub(crate) static IQ4NL_M1_FUSED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// AVX-512F 版 ([`gemv_iq4nl_m1_avx512`]) が実行時に選べるか。
///
/// AVX2+FMA は分岐の外側 ([`q4k_fused_supported`]) で済んでいるので、ここでは
/// AVX-512F だけを見る。無い CPU (AVX2 まで) は融合を使わず従来の gemv_iq (v2) に
/// 留まる (AVX2 版は 2026-11-01 の実 dispatch 実測 0.925-0.945x で悪化のため外した)。
fn iq4nl_m1_zmm_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---- Q6_K / Q5_K の融合 GEMV (P93) ------------------------------------------
//
// 本番モデル (Flash-Next) の `ffn_gate_exps` / `ffn_up_exps` は層ごとに型が混在して
// いて、Q4_K (融合済み) / IQ4_XS (P89 で融合済み) 以外の Q6_K / Q5_K だけが
// スカラー経路に残っていた。カーネルは [`gemv_q6k_avx2`] / [`gemv_q5k_avx2`]。
// `DENNO_Q6K_FAST=0` / `DENNO_Q5K_FAST=0` で classic 経路へ戻せる (退避路)。

/// `DENNO_Q6K_FAST` の値の解釈。**既定 on** ([`iq4xs_fast_from_value`] と同じ規約)。
fn q6k_fast_from_value(v: Option<&str>) -> bool {
    match v {
        None => true,
        Some(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
    }
}

/// `DENNO_Q5K_FAST` の値の解釈。**既定 on**。
fn q5k_fast_from_value(v: Option<&str>) -> bool {
    q6k_fast_from_value(v)
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static Q6K_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static Q5K_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: Q6_K 融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_q6k_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    Q6K_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// テスト専用: Q5_K 融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_q5k_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    Q5K_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// テスト用: Q6_K 融合カーネルが実際に発火した回数。
#[cfg(test)]
pub(crate) static Q6K_FUSED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト用: Q5_K 融合カーネルが実際に発火した回数。
#[cfg(test)]
pub(crate) static Q5K_FUSED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// `DENNO_Q6K_FAST` をプロセスで 1 回だけ読む (既定 on)。
pub fn q6k_fast_enabled() -> bool {
    #[cfg(test)]
    match Q6K_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| q6k_fast_from_value(std::env::var("DENNO_Q6K_FAST").ok().as_deref()))
}

/// `DENNO_Q5K_FAST` をプロセスで 1 回だけ読む (既定 on)。
pub fn q5k_fast_enabled() -> bool {
    #[cfg(test)]
    match Q5K_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| q5k_fast_from_value(std::env::var("DENNO_Q5K_FAST").ok().as_deref()))
}

/// テスト用: Q6_K / Q5_K 融合カーネルの発火を数える (off のビルドでは何もしない)。
#[inline]
fn q6k_q5k_fired(q6k: bool) {
    #[cfg(test)]
    {
        if q6k {
            Q6K_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            Q5K_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(test))]
    let _ = q6k;
}

/// IQ4_XS のサブブロック `ib` (32 要素) の重みベクトル 4 本を作る。
///
/// 戻り値は `[要素 0..8, 8..16, 16..24, 24..32]`。`p` は 136 B ブロックの先頭
/// (d=2 B + scales_h=2 B + scales_l=4 B + qs=128 B)。nibble → kvalues の引きは
/// [`iq_vec8`] の IQ4_NL (KIND 0) と同じ `pshufb` で、要素順は kquant 参照と同じ
/// (qs[j] の下位 nibble = 要素 j、上位 nibble = 要素 j+16)。
///
/// 値の丸め: `dl = d * (ls-32)` (スカラー f32 積)、`w = kvalues[..] * dl`
/// (ベクトル f32 積)。kquant 参照は `dl * KVALUES[..]` だが、f32 乗算は可換で
/// ビットも一致する。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn iq4xs_subblock_w(
    p: *const u8,
    ib: usize,
    sh: u16,
    d: f32,
    t16: std::arch::x86_64::__m128i,
) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;

    // ls = scales_l の nibble (下位 4bit) | scales_h の 2bit << 4 (kquant 参照どおり)。
    let lb = *p.add(4 + ib / 2) as i32;
    let nib = (lb >> (4 * (ib % 2))) & 0xf;
    let hi2 = ((sh >> (2 * ib)) & 3) as i32;
    let ls = nib | (hi2 << 4);
    let dlv = _mm256_set1_ps(d * ((ls - 32) as f32));

    let q = _mm_loadu_si128(p.add(8 + ib * 16) as *const __m128i);
    let m0f = _mm_set1_epi8(0x0f);
    // 下位 nibble → 要素 0..15、上位 nibble → 要素 16..31。
    let lo = _mm_shuffle_epi8(t16, _mm_and_si128(q, m0f));
    let hi = _mm_shuffle_epi8(t16, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
    [
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dlv),
        _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
            dlv,
        ),
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dlv),
        _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
            dlv,
        ),
    ]
}

/// IQ4_XS (256 要素 / 136 B ブロック) の 1 行 GEMV (1 トークン)。
///
/// [`gemv_q8_0_avx2`] と同じ構成: 行ごとにブロック昇順、32 要素サブブロックごとに
/// w[0..8]/w[16..24] を `a0` へ、w[8..16]/w[24..32] を `a1` へ FMA し、末尾で
/// [`q8_hadd`]。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq4xs_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 136; // d(2) + scales_h(2) + scales_l(4) + qs(128)
    const SUB: usize = 8; // 1 ブロック = 32 要素 x 8
    let nb = n_in / 256; // 行あたりのブロック数
    let rb = nb * BLK;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();
    let t16 = _mm_loadu_si128(crate::kquant::kvalues_iq4nl().as_ptr() as *const __m128i);

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let sh = std::ptr::read_unaligned(p.add(2) as *const u16);
            let xb = xp.add(b * 256);
            for ib in 0..SUB {
                let w = iq4xs_subblock_w(p, ib, sh, d, t16);
                let xo = xb.add(ib * 32);
                a0 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0);
                a1 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1);
                a0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0);
                a1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1);
            }
        }
        out[r] = q8_hadd(a0, a1);
    }
}

/// [`gemv_iq4xs_avx2`] の 2 行同時版 ([`gemv_q8_0_avx2_2row`] と同じ構成)。
///
/// 隣接 2 行を同じサブブロック位置で処理し、x の 32 要素ロードを 2 行で共有する。
/// 行ごとの累積チェーン (同じオペランド・同じ順序) は 1 行版と一切変わらないので
/// 出力は 1 行版と**ビット一致**する。奇数行の端数は 1 行版と同じループで回す。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq4xs_avx2_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    const BLK: usize = 136;
    const SUB: usize = 8;
    let nb = n_in / 256;
    let rb = nb * BLK;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();
    let t16 = _mm_loadu_si128(crate::kquant::kvalues_iq4nl().as_ptr() as *const __m128i);
    let npair = n_out & !1usize;

    let mut r = 0usize;
    while r < npair {
        let row0 = bp.add(r * rb);
        let row1 = bp.add((r + 1) * rb);
        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        for b in 0..nb {
            let p0 = row0.add(b * BLK);
            let p1 = row1.add(b * BLK);
            let d0 = half::f16::from_bits(std::ptr::read_unaligned(p0 as *const u16)).to_f32();
            let sh0 = std::ptr::read_unaligned(p0.add(2) as *const u16);
            let d1 = half::f16::from_bits(std::ptr::read_unaligned(p1 as *const u16)).to_f32();
            let sh1 = std::ptr::read_unaligned(p1.add(2) as *const u16);
            let xb = xp.add(b * 256);
            for ib in 0..SUB {
                // x ブロックは 2 行で共有 (1 回だけ読む)。
                let xo = xb.add(ib * 32);
                let xv0 = _mm256_loadu_ps(xo);
                let xv1 = _mm256_loadu_ps(xo.add(8));
                let xv2 = _mm256_loadu_ps(xo.add(16));
                let xv3 = _mm256_loadu_ps(xo.add(24));
                // 行 r (1 行版と同じ順: [0..8]->a0, [8..16]->a1, [16..24]->a0, [24..32]->a1)。
                let w0 = iq4xs_subblock_w(p0, ib, sh0, d0, t16);
                a00 = _mm256_fmadd_ps(w0[0], xv0, a00);
                a01 = _mm256_fmadd_ps(w0[1], xv1, a01);
                a00 = _mm256_fmadd_ps(w0[2], xv2, a00);
                a01 = _mm256_fmadd_ps(w0[3], xv3, a01);
                // 行 r+1 (行 r と独立なチェーン)。
                let w1 = iq4xs_subblock_w(p1, ib, sh1, d1, t16);
                a10 = _mm256_fmadd_ps(w1[0], xv0, a10);
                a11 = _mm256_fmadd_ps(w1[1], xv1, a11);
                a10 = _mm256_fmadd_ps(w1[2], xv2, a10);
                a11 = _mm256_fmadd_ps(w1[3], xv3, a11);
            }
        }
        out[r] = q8_hadd(a00, a01);
        out[r + 1] = q8_hadd(a10, a11);
        r += 2;
    }
    // 端数の 1 行 (n_out が奇数) は 1 行版と同じループ。
    if n_out != npair {
        let row = bp.add(npair * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let sh = std::ptr::read_unaligned(p.add(2) as *const u16);
            let xb = xp.add(b * 256);
            for ib in 0..SUB {
                let w = iq4xs_subblock_w(p, ib, sh, d, t16);
                let xo = xb.add(ib * 32);
                a0 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0);
                a1 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1);
                a0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0);
                a1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1);
            }
        }
        out[npair] = q8_hadd(a0, a1);
    }
}

/// IQ4_XS 専用入口の共通本体 ([`expert_gemv_q8_inner`] と同じ形)。
///
/// AVX2+FMA が無い / `n_in` が 256 の倍数でない / `DENNO_IQ4XS_FAST=0` のときは
/// classic ([`gemv_scalar_body`] = dequant + [`dot_seq`]) に落ちる (退避路)。
#[allow(clippy::too_many_arguments)]
fn expert_gemv_iq4xs_inner(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
    min_rows: usize,
    min_chunk: usize,
    two_row: bool,
) -> Result<()> {
    let rb = check_gemv_args(GgmlType::IQ4Xs, blocks, n_in, n_out, x, out)?;
    if n_in % 256 == 0 && q4k_fused_supported() && iq4xs_fast_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: 引数は check_gemv_args が検証済み (n_in%256==0 は直前で確認) で、
            // q4k_fused_supported() が AVX2 と FMA の存在を実行時に確認している。
            // 2 行版も AVX2+FMA だけで動く (行ごとの累積順序は 1 行版と同じで
            // ビット一致する)。
            let kern: unsafe fn(&[u8], usize, usize, &[f32], &mut [f32]) = if two_row {
                gemv_iq4xs_avx2_2row
            } else {
                gemv_iq4xs_avx2
            };
            #[cfg(test)]
            IQ4XS_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for_each_row_chunk(blocks, n_out, rb, out, par, min_rows, min_chunk, 0, |b, o| unsafe {
                kern(b, n_in, o.len(), x, o)
            });
            return Ok(());
        }
    }
    // 退避路: classic (dequant + 逐次内積)。融合経路と比べると累積順が違うだけで、
    // dequant の値は同じ。
    gemv_scalar_body(GgmlType::IQ4Xs, rb, blocks, n_in, n_out, x, out);
    Ok(())
}

/// IQ4_XS の 1 トークン融合 GEMV (P89)。AVX2+FMA が使える環境で
/// [`expert_gemv_scalar`] より速い (dequant を行バッファに開かない)。
///
/// 値は classic とビット一致**しない** (内積を FMA で累積するため。相対 1e-6 程度)。
/// `DENNO_IQ4XS_FAST=0` で classic に戻る。
pub fn expert_gemv_iq4xs(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_iq4xs_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
        false,
    )
}

/// [`expert_gemv_iq4xs`] の 2 行同時カーネル版。出力は 1 行版と**ビット一致**する。
pub fn expert_gemv_iq4xs_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_iq4xs_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
        true,
    )
}

/// [`expert_gemv_iq4xs`] の行並列しきい値を呼び出し側が決める版。
/// 行は独立なので `min_rows` をどう選んでも出力はビット一致する。
pub(crate) fn expert_gemv_iq4xs_min(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    expert_gemv_iq4xs_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        min_rows,
        PAR_MIN_CHUNK_ROWS_TIGHT,
        false,
    )
}

/// [`expert_gemv_iq4xs_min`] の 2 行同時カーネル版。
pub(crate) fn expert_gemv_iq4xs_min_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    expert_gemv_iq4xs_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        min_rows,
        PAR_MIN_CHUNK_ROWS_TIGHT,
        true,
    )
}

// ---- BF16 (hc mix の down/up 実型, task 92) --------------------------------
//
// 本番モデルの hc down/up は BF16 [k=10240, n=320] / [k=320, n=10240] (各 6.55 MB)
// で、`GgufLinear` の無量子型経路 (dequant + [`dot_seq`]) が 1 呼び出し 0.68 ms
// (実機 mix-kprof)。BF16 は f32 の上位 16 bit なので変換が正確に定義され、
// **積を i 昇順で逐次加算する限り** AVX2 に持ち上げても [`dot_seq`] と丸め順序が
// 同じままになる (FMA もレーン並列の部分和も使わない)。速度は、8 要素の dequant
// (16 B ロード + シフト) と乗算をベクトルで行い、8 行ぶんの加算チェーンを交互に
// 回して逐次加算のレイテンシを隠すことで出す (行ごとの値は classic とビット一致)。

/// `DENNO_BF16_FAST` の値の解釈 (既定 on)。
fn bf16_fast_from_value(v: Option<&str>) -> bool {
    match v {
        None => true,
        Some(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
    }
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static BF16_FAST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: BF16 融合経路の on/off を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_bf16_fast_for_test(v: Option<bool>) {
    use std::sync::atomic::Ordering;
    BF16_FAST_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// `DENNO_BF16_FAST` をプロセスで 1 回だけ読む (既定 on)。
pub fn bf16_fast_enabled() -> bool {
    #[cfg(test)]
    match BF16_FAST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bf16_fast_from_value(std::env::var("DENNO_BF16_FAST").ok().as_deref()))
}

/// task 93: `DENNO_BF16_CHUNK` の値の解釈 (0 または未設定 = 自動)。
fn bf16_chunk_from_value(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0)
}

/// テスト用の上書き (0 = env を見る / >0 = 強制値)。
#[cfg(test)]
static BF16_CHUNK_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト専用: BF16 融合経路の目標チャンク数を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_bf16_chunk_for_test(v: Option<usize>) {
    BF16_CHUNK_OVERRIDE.store(
        match v {
            None => 0,
            Some(n) => n,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_BF16_CHUNK` をプロセスで 1 回だけ読む (0 = 自動)。
///
/// task 93: BF16 融合 GEMV (`hc mix` の down/up) の行チャンクの**目標チャンク数**。
/// 未設定 / `0` は従来どおり 1 チャンクの行数を `n_out.div_ceil(rayon スレッド数)`
/// で決める (実機の `[mix-kprof]` `chunks=16.0` はプール 16 スレッドの結果)。
/// 実機は物理コア数よりスレッドが多い (SMT を取り合う) 疑いがあるので、チャンク数
/// を env で指定して実機で掃引できるようにする。`N > 0` は 1 チャンクの行数を
/// `n_out.div_ceil(N)` で決め、`min_chunk` の下支えを無視する (粒度そのものを
/// 掃引する明示指定)。値には影響しない: 行は互いに独立で、1 行の累積順序は
/// 行の割り方に依らない (テスト `bf16_chunk_override_bit_matches_auto`)。
/// BF16 融合経路だけがこの値を渡す (他の型の行チャンクは従来どおり自動)。
pub fn bf16_chunk_override() -> usize {
    #[cfg(test)]
    match BF16_CHUNK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        v => return v,
    }
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| bf16_chunk_from_value(std::env::var("DENNO_BF16_CHUNK").ok().as_deref()))
}

/// task 107: `DENNO_BF16_GROUP` の解釈 (未設定 / 範囲外 = 4)。
///
/// 既定は task 107 のコンテナ実測 (decode 実形の mix 呼び出し交互 A/B、6 ラン
/// すべてで base 比 -4..-11%) を取った 4。従来値は `DENNO_BF16_GROUP=8`。
fn bf16_group_from_value(v: Option<&str>) -> usize {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(g @ 1..=8) => g,
        _ => 4,
    }
}

/// テスト用の上書き (0 = env を見る / >0 = グループ幅 +1)。
#[cfg(test)]
static BF16_GROUP_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト専用: BF16 融合カーネルの行グループ幅を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_bf16_group_for_test(v: Option<usize>) {
    BF16_GROUP_OVERRIDE.store(
        match v {
            None => 0,
            Some(g) => g + 1,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_BF16_GROUP`: BF16 融合カーネルが 1 パスで交互に回す行数 (1..=8、既定 4)。
///
/// カーネルは G 行の累積チェーンを交互に回す。G を下げると 1 スレッドが同時に
/// 走らせる DRAM ストリームが減る (G=8 は行 8 本が 16 B ごとに交互)。従来値は
/// `DENNO_BF16_GROUP=8`。値には影響しない: 行は互いに独立で、1 行の累積は
/// c 昇順・レーン順のまま (グループ化は行をまたぐ演算を作らない。
/// [`bf16_chunk_override`] と同じ根拠)。
pub fn bf16_group_override() -> usize {
    #[cfg(test)]
    match BF16_GROUP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        v => return v - 1,
    }
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *G.get_or_init(|| bf16_group_from_value(std::env::var("DENNO_BF16_GROUP").ok().as_deref()))
}

/// task 107: `DENNO_BF16_PF` の解釈 (未設定 / 範囲外 = 8)。
///
/// 既定は task 107 のコンテナ実測で最も安定していた 8 (1 行ストリームの先
/// 128 B = 2 ライン)。off は `DENNO_BF16_PF=0`。
fn bf16_pf_from_value(v: Option<&str>) -> usize {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(p @ 1..=4096) => p,
        _ => 8,
    }
}

/// テスト用の上書き (0 = env を見る / >0 = 距離 +1)。
#[cfg(test)]
static BF16_PF_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト専用: BF16 融合カーネルのプリフェッチ距離を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_bf16_pf_for_test(v: Option<usize>) {
    BF16_PF_OVERRIDE.store(
        match v {
            None => 0,
            Some(p) => p + 1,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_BF16_PF`: BF16 融合カーネルのソフトウェアプリフェッチ距離
/// (8 要素チャンク単位、既定 8 = 1 行ストリームの先 128 B)。`0` で無し
/// (HW プリフェッチだけ)。
///
/// 1 スレッドが G 行のストリームを 16 B ごとに交互に読むので、DRAM 待ちが
/// カーネルの実効帯域を決める環境 (実機) で効く可能性がある。prefetch は
/// 値に触らない (キャッシュへの読み込みだけ)。
pub fn bf16_pf_override() -> usize {
    #[cfg(test)]
    match BF16_PF_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        v => return v - 1,
    }
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| bf16_pf_from_value(std::env::var("DENNO_BF16_PF").ok().as_deref()))
}

/// テスト用: BF16 融合カーネルが実際に発火した回数。
/// 「緑 = 経路が発動した証拠ではない」ので、発火の証拠としてはこのカウンタを見る。
#[cfg(test)]
pub(crate) static BF16_FUSED_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト用: task 119 の FMA カーネルが実際に発火した回数 (融合入口 1 呼び出し =
/// 行チャンクごとに 1 増える)。exact ([`bf16_exact_enabled`]) では増えないので、
/// 「FMA 経路が通った / 通らなかった」の証拠に使う。
#[cfg(test)]
pub(crate) static BF16_FMA_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// task 119: `DENNO_BF16_EXACT` の値の解釈 (既定 off = FMA 経路)。
///
/// 値の表は `linear_gguf` の `router_gpu_from_value` と同じ (`1` / `on` / `true` /
/// `yes` だけ on。前後の空白と大文字小文字を無視)。純粋な値解析 (env を読まない)。
fn bf16_exact_from_value(v: Option<&str>) -> bool {
    match v {
        None => false,
        Some(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static BF16_EXACT_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: BF16 の exact (逐次加算) カーネルを強制する (`None` で env に戻す)。
///
/// task 119 で既定が FMA (classic と丸め順序が違う) になったため、classic との
/// ビット一致を要求する既存テストはこれを `Some(true)` にして従来カーネルで
/// 走らせる (期待値は変えない)。
#[cfg(test)]
pub(crate) fn set_bf16_exact_for_test(v: Option<bool>) {
    BF16_EXACT_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_BF16_EXACT`: `1` で task 92/107 の逐次加算カーネル (classic とビット
/// 一致) に戻す。既定 (未設定) は task 119 の FMA 経路
/// ([`gemv_bf16_rows_fma_avx2`]。丸め順序が変わる。契約は「絶対 1e-4 + 相対
/// 1e-5」と f64 真値誤差が exact 以下+余裕。`bf16_tests` のテスト)。
/// プロセスで 1 回だけ読む。
pub fn bf16_exact_enabled() -> bool {
    #[cfg(test)]
    match BF16_EXACT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bf16_exact_from_value(std::env::var("DENNO_BF16_EXACT").ok().as_deref()))
}

/// task 119: `DENNO_BF16_ACC` の解釈 (未設定 / 範囲外 = 既定)。
///
/// FMA カーネルが 1 行で同時に回すベクトル累積器の本数 (1..=4)。2 以上は
/// FMA レイテンシ (Zen 4 で ~5 サイクル) を隠すのに使い、G (交互に回す行数) が
/// 小さいほど効く。既定はコンテナのマイクロベンチ (`bench_bf16_fma`) で
/// 最も安定していた値。累積器は k をブロック分割するので値が変わる
/// (許容差の契約は exact と同じ)。
fn bf16_acc_from_value(v: Option<&str>) -> usize {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(a @ 1..=4) => a,
        _ => 2,
    }
}

/// テスト用の上書き (0 = env を見る / >0 = 累積器数 +1)。
#[cfg(test)]
static BF16_ACC_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// テスト専用: FMA カーネルの累積器数を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_bf16_acc_for_test(v: Option<usize>) {
    BF16_ACC_OVERRIDE.store(
        match v {
            None => 0,
            Some(a) => a + 1,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_BF16_ACC`: FMA カーネルの 1 行あたり累積器数 (1..=4、既定 2)。
///
/// 値には影響しない性質 (行の独立性・チャンク不変性) は保たれる。累積器の
/// 分割は k のブロック分割なので、A を変えると 1 行の部分和の区切りが変わる
/// (= 値が変わる。exact / classic とのビット一致は要求しない)。
pub fn bf16_acc_override() -> usize {
    #[cfg(test)]
    match BF16_ACC_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        v => return v - 1,
    }
    static A: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *A.get_or_init(|| bf16_acc_from_value(std::env::var("DENNO_BF16_ACC").ok().as_deref()))
}

/// bf16 16 バイト (8 要素) を f32 の 8 レーンへ開く。
///
/// bf16 は f32 の上位 16 bit なので、`u16` を `u32` に広げて 16 bit 左シフトする
/// だけで正確 ([`crate::kquant::dequant_row_into`] の Bf16 枝と同じ式)。
/// 端数・非正規・無限大もビットがそのまま写る (丸めは発生しない)。
/// `target_feature` を付けずに `inline(always)` で呼び出し側 (AVX2 指定) に
/// 畳み込む (`iq4xs_subblock_w` と同じ形)。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bf16_w8(p: *const u8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let q = _mm_loadu_si128(p as *const __m128i);
    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(q), 16))
}

/// 8 レーンの積 `p` をレーン順 (0..8) で `acc` に逐次加算する。
///
/// 1 レーンずつ `_mm_add_ss` で足すので、`acc += w[i] * x[i]` の i 昇順と
/// **丸め順序が完全に同じ**になる (ここが FMA / レーン並列部分和との違い)。
/// 積 `p` の各レーンは 1 回の f32 乗算で、スカラーの `w[i] * x[i]` と同じ丸め。
/// `target_feature` を付けずに `inline(always)` で呼び出し側 (AVX2 指定) に
/// 畳み込む (`iq4xs_subblock_w` と同じ形)。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bf16_seq_add8(acc: f32, p: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(p);
    let hi = _mm256_extractf128_ps(p, 1);
    let m2 = _mm_movehl_ps(lo, lo); // [lo2, lo3, ..]
    let m3 = _mm_movehl_ps(hi, hi); // [hi2, hi3, ..]
    let mut a = _mm_add_ss(_mm_set_ss(acc), lo); // lane 0
    a = _mm_add_ss(a, _mm_shuffle_ps(lo, lo, 0x55)); // lane 1
    a = _mm_add_ss(a, m2); // lane 2
    a = _mm_add_ss(a, _mm_shuffle_ps(m2, m2, 0x55)); // lane 3
    a = _mm_add_ss(a, hi); // lane 4
    a = _mm_add_ss(a, _mm_shuffle_ps(hi, hi, 0x55)); // lane 5
    a = _mm_add_ss(a, m3); // lane 6
    a = _mm_add_ss(a, _mm_shuffle_ps(m3, m3, 0x55)); // lane 7
    _mm_cvtss_f32(a)
}

/// `G` 行を同じ k 位置で交互に回す (行ごとの加算チェーンは独立なので、
/// 逐次加算のレイテンシが G 本のチェーンで隠れる。P86 の 2 行カーネルと同じ発想)。
///
/// 行 1 本の計算は [`dot_seq`] と同じ「積を i 昇順で逐次加算」で、dequant を
/// 行バッファに開かず 16 B の bf16 から直接行う (融合)。G 行で x の 8 要素
/// ロードを共有する (classic が行ごとに読み直す x が 1/G になる)。
/// k の 8 の端数はスカラー尾で `i` 昇順に足す (逐次経路と同じ順)。
///
/// # Safety
///
/// - `bp` から `rows * n_in * 2` バイト以上が読めること、`x.len() >= n_in`、
///   `out.len() >= rows` であること (呼び出し側の `check_gemv_args` が保証)。
/// - `rows` は `G` の倍数であること (呼び出し側で切り分ける)。
/// - 実行 CPU が AVX2 を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_bf16_rows_avx2<const G: usize>(
    bp: *const u8,
    n_in: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    pf: usize,
) {
    use std::arch::x86_64::*;
    let rb = n_in * 2;
    let xp = x.as_ptr();
    let nv = n_in / 8; // 8 要素チャンク数
    let tail = nv * 8;
    let mut r = 0usize;
    while r + G <= rows {
        let row0 = bp.add(r * rb);
        let mut acc = [0f32; G];
        for c in 0..nv {
            if pf > 0 {
                // task 107: G 行のストリームの先で読む行を張っておく (値に触らない)。
                let cp = (c + pf).min(nv - 1);
                for g in 0..G {
                    _mm_prefetch(row0.add(g * rb + cp * 16) as *const i8, _MM_HINT_T0);
                }
            }
            let xv = _mm256_loadu_ps(xp.add(c * 8));
            for g in 0..G {
                let w = bf16_w8(row0.add(g * rb + c * 16));
                acc[g] = bf16_seq_add8(acc[g], _mm256_mul_ps(w, xv));
            }
        }
        for g in 0..G {
            let row = row0.add(g * rb);
            let mut a = acc[g];
            for j in tail..n_in {
                let w = f32::from_bits(
                    (u16::from_le_bytes([*row.add(j * 2), *row.add(j * 2 + 1)]) as u32) << 16,
                );
                a += w * *xp.add(j);
            }
            out[r + g] = a;
        }
        r += G;
    }
}

/// task 119: FMA の 8 レーン水平和 (exact モードと違いレーン順の規約は無いので、
/// 標準的な縮約でよい。`bf16_seq_add8` の 8 逐次加算の代わりに 1 行 1 回だけ)。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fma_hsum8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s2 = _mm_add_ps(s, _mm_movehl_ps(s, s)); // [0+2, 1+3, -, -]
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x11)); // [0..3 の和, ..]
    _mm_cvtss_f32(s3)
}

/// task 119: [`gemv_bf16_rows_avx2`] の FMA 版。`G` 行を同じ k 位置で交互に回し、
/// 行ごとに `A` 本のベクトル累積器で `_mm256_fmadd_ps` する (レーン並列 + FMA。
/// 逐次加算チェーンを持たないので classic / exact とは丸め順序が違う = ビット
/// 不一致。契約は「絶対 1e-4 + 相対 1e-5」と f64 真値誤差が exact 以下+余裕)。
///
/// 累積器は k を `A` 分割の**ブロック**で割り当てる (累積器 `a` がチャンク
/// `[a*nv/A, (a+1)*nv/A)` を担当。c 昇順なので各累積器の部分和の項の順序は
/// 逐次と同じ。ストライド分割より誤差の形が classic に近い)。`A=1` では
/// `c * A / nv == 0` で常に累積器 0 になる (専用枝は要らない)。
///
/// x の 8 要素ロードは G 行で共有する ([`gemv_bf16_rows_avx2`] と同じ)。水和は
/// 行の終わりに 1 回 ([`fma_hsum8`]。旧カーネルは 8 要素チャンクごとに 8 回の
/// `_mm_add_ss` だったのが、ここでは 1 行 = `A-1` 回の `add_ps` + 水和 1 回)。
/// k の 8 の端数はスカラー尾で `i` 昇順に足す (exact と同じ扱い)。
///
/// # Safety
///
/// - [`gemv_bf16_rows_avx2`] と同じ (`bp` から `rows * n_in * 2` バイト以上が
///   読めること、`x.len() >= n_in`、`out.len() >= rows`、`rows` は `G` の倍数)。
/// - 実行 CPU が AVX2 + FMA を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_bf16_rows_fma_avx2<const G: usize, const A: usize>(
    bp: *const u8,
    n_in: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    pf: usize,
) {
    use std::arch::x86_64::*;
    let rb = n_in * 2;
    let xp = x.as_ptr();
    let nv = n_in / 8; // 8 要素チャンク数
    let tail = nv * 8;
    let mut r = 0usize;
    while r + G <= rows {
        let row0 = bp.add(r * rb);
        let mut acc = [[_mm256_setzero_ps(); A]; G];
        for c in 0..nv {
            if pf > 0 {
                // task 107 の prefetch をそのまま使う (G 行のストリームの先で
                // 読む行を張る。値に触らない)。
                let cp = (c + pf).min(nv - 1);
                for g in 0..G {
                    _mm_prefetch(row0.add(g * rb + cp * 16) as *const i8, _MM_HINT_T0);
                }
            }
            let xv = _mm256_loadu_ps(xp.add(c * 8));
            let a = c * A / nv;
            for g in 0..G {
                let w = bf16_w8(row0.add(g * rb + c * 16));
                acc[g][a] = _mm256_fmadd_ps(w, xv, acc[g][a]);
            }
        }
        for g in 0..G {
            let row = row0.add(g * rb);
            let mut v = acc[g][0];
            for a in 1..A {
                v = _mm256_add_ps(v, acc[g][a]);
            }
            let mut sum = fma_hsum8(v);
            for j in tail..n_in {
                let w = f32::from_bits(
                    (u16::from_le_bytes([*row.add(j * 2), *row.add(j * 2 + 1)]) as u32) << 16,
                );
                sum += w * *xp.add(j);
            }
            out[r + g] = sum;
        }
        r += G;
    }
}

/// BF16 の 1 expert ぶんの融合 GEMV (task 119 の dispatcher)。
///
/// 既定は FMA 経路 ([`gemv_bf16_rows_fma_avx2`]。レーン並列 + FMA のベクトル
/// 累積器。classic とは丸め順序が違う = ビット不一致。契約は「絶対 1e-4 + 相対
/// 1e-5」と f64 真値誤差が exact 以下+余裕)。`DENNO_BF16_EXACT=1` では task
/// 92/107 の逐次加算カーネル ([`gemv_bf16_avx2_exact`]。classic とビット一致)
/// に戻る。行グループ (`DENNO_BF16_GROUP`) / プリフェッチ (`DENNO_BF16_PF`) /
/// 累積器数 (`DENNO_BF16_ACC`) の各ノブは FMA 経路でも有効。
///
/// # Safety
///
/// - `check_gemv_args` と同じ条件 (`blocks.len() == n_out * n_in * 2`、
///   `x.len() == n_in`、`out.len() == n_out`) を呼び出し側が検証済みであること。
/// - 実行 CPU が AVX2 (+FMA) を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_bf16_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    if bf16_exact_enabled() {
        // SAFETY: 呼び出し側の前提 (長さ検証済み + q4k_fused_supported の実行時
        // 確認) は exact 経路でも同じ (exact は AVX2 だけで動く)。
        unsafe { gemv_bf16_avx2_exact(blocks, n_in, n_out, x, out) };
        return;
    }
    let bp = blocks.as_ptr();
    let rb = n_in * 2;
    let g = bf16_group_override();
    let pf = bf16_pf_override();
    #[cfg(test)]
    BF16_FMA_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // 有効 G は従来の一般経路と同じ丸め (3/5/6/7 は 8)。累積器数は ymm 16 本に
    // 収めるため G が大きいほど絞る (G>=8: 1 / G=4: 2 / G<=2: 4)。
    let ga = match g {
        1 => 1,
        2 => 2,
        4 => 4,
        _ => 8,
    };
    let a = bf16_acc_override().min(if ga >= 8 {
        1
    } else if ga == 4 {
        2
    } else {
        4
    });
    // 実効の累積器数 (端数行にもそのまま使う)。`ga >= 8` の行グループは下の
    // 表で `_ =>` の腕に落ちて G=4 / A=2 のカーネルで回るので、端数行も A=2 で
    // 回さないと「1 行の部分和の区切り」が変わり、行チャンクの割り方 (= スレッド
    // 数) で値が動く (P808: 6 スレッドで発覚。2560/6=427 行チャンクの端数 3 行が
    // A=1 になっていた)。
    let a_eff = if ga >= 8 { 2 } else { a };
    let full = n_out - n_out % ga;
    if full > 0 {
        match (ga, a) {
            (1, 1) => gemv_bf16_rows_fma_avx2::<1, 1>(bp, n_in, full, x, out, pf),
            (1, 2) => gemv_bf16_rows_fma_avx2::<1, 2>(bp, n_in, full, x, out, pf),
            (1, 3) => gemv_bf16_rows_fma_avx2::<1, 3>(bp, n_in, full, x, out, pf),
            (1, _) => gemv_bf16_rows_fma_avx2::<1, 4>(bp, n_in, full, x, out, pf),
            (2, 1) => gemv_bf16_rows_fma_avx2::<2, 1>(bp, n_in, full, x, out, pf),
            (2, 2) => gemv_bf16_rows_fma_avx2::<2, 2>(bp, n_in, full, x, out, pf),
            (2, 3) => gemv_bf16_rows_fma_avx2::<2, 3>(bp, n_in, full, x, out, pf),
            (2, _) => gemv_bf16_rows_fma_avx2::<2, 4>(bp, n_in, full, x, out, pf),
            (4, 1) => gemv_bf16_rows_fma_avx2::<4, 1>(bp, n_in, full, x, out, pf),
            // (4, >=2) と (8, _) の両方がここに落ちる (どちらも G=4 / A=2)。
            _ => gemv_bf16_rows_fma_avx2::<4, 2>(bp, n_in, full, x, out, pf),
        }
    }
    let rest = n_out - full;
    if rest > 0 {
        // 端数行は 1 行ずつ。A は full 側の実効値 (`a_eff`) と同じものを使う
        // (G は 1 行の演算列に影響しないが、A は 1 行の部分和の区切りを変える)。
        match a_eff {
            1 => gemv_bf16_rows_fma_avx2::<1, 1>(bp.add(full * rb), n_in, rest, x, &mut out[full..], pf),
            2 => gemv_bf16_rows_fma_avx2::<1, 2>(bp.add(full * rb), n_in, rest, x, &mut out[full..], pf),
            3 => gemv_bf16_rows_fma_avx2::<1, 3>(bp.add(full * rb), n_in, rest, x, &mut out[full..], pf),
            _ => gemv_bf16_rows_fma_avx2::<1, 4>(bp.add(full * rb), n_in, rest, x, &mut out[full..], pf),
        }
    }
}

/// [`gemv_bf16_avx2`] の exact 版 (task 92/107 の逐次加算カーネル。classic と
/// ビット一致)。task 119 からは `DENNO_BF16_EXACT=1` (テスト上書き) のときだけ
/// 呼ばれる。本体は task 107 時点から変えていない (8 行ずつ交互に回し、残りを
/// 4 行 / 1 行で処理する。グループの分け方は値に影響しない)。
///
/// # Safety
///
/// [`gemv_bf16_avx2`] と同じ。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_bf16_avx2_exact(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    let bp = blocks.as_ptr();
    let rb = n_in * 2;
    let g = bf16_group_override();
    let pf = bf16_pf_override();
    if g == 8 && pf == 0 {
        // 従来幾何 (`DENNO_BF16_GROUP=8 DENNO_BF16_PF=0`) の専用経路
        // (8 行 / 4 行 / 1 行のグループ配分)。
        let n8 = n_out & !7usize;
        if n8 > 0 {
            gemv_bf16_rows_avx2::<8>(bp, n_in, n8, x, out, 0);
        }
        let rest = n_out - n8;
        let n4 = rest & !3usize;
        if n4 > 0 {
            gemv_bf16_rows_avx2::<4>(bp.add(n8 * rb), n_in, n4, x, &mut out[n8..], 0);
        }
        let rest2 = rest - n4;
        if rest2 > 0 {
            gemv_bf16_rows_avx2::<1>(
                bp.add((n8 + n4) * rb),
                n_in,
                rest2,
                x,
                &mut out[n8 + n4..],
                0,
            );
        }
        return;
    }
    // task 107: グループ幅 / プリフェッチつきの一般経路 (既定 G=4 / pf=8 も
    // ここを通る)。行のグループ化と prefetch は値に触らない (1 行の累積は
    // c 昇順・レーン順のまま。末尾の端数行は 1 行ずつ)。
    let full = n_out - n_out % g;
    if full > 0 {
        match g {
            1 => gemv_bf16_rows_avx2::<1>(bp, n_in, full, x, out, pf),
            2 => gemv_bf16_rows_avx2::<2>(bp, n_in, full, x, out, pf),
            4 => gemv_bf16_rows_avx2::<4>(bp, n_in, full, x, out, pf),
            _ => gemv_bf16_rows_avx2::<8>(bp, n_in, full, x, out, pf),
        }
    }
    let rest = n_out - full;
    if rest > 0 {
        gemv_bf16_rows_avx2::<1>(bp.add(full * rb), n_in, rest, x, &mut out[full..], pf);
    }
}

/// [`expert_gemv_bf16`] 系の本体。`par == false` なら行方向の rayon 並列を使わない。
///
/// `two_row` (hc mix の 2 行カーネル指定) は BF16 では値も経路も変えない:
/// カーネルはもともと 8 行を交互に回すので、2 行指定はその部分集合になる
/// (Q8_0 / IQ4_XS の 2 行専用カーネルに相当するものは持たない)。
#[allow(clippy::too_many_arguments)]
fn expert_gemv_bf16_inner(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
    min_rows: usize,
    min_chunk: usize,
    _two_row: bool,
) -> Result<()> {
    let rb = check_gemv_args(GgmlType::Bf16, blocks, n_in, n_out, x, out)?;
    if q4k_fused_supported() && bf16_fast_enabled() {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(test)]
            BF16_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: check_gemv_args が blocks/x/out の長さを検証済みで、
            // q4k_fused_supported() が AVX2 (+FMA) の存在を実行時に確認している。
            // 行は独立なので、チャンク分割しても各行の累積順序は変わらない。
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                min_rows,
                min_chunk,
                bf16_chunk_override(),
                |b, o| unsafe { gemv_bf16_avx2(b, n_in, o.len(), x, o) },
            );
            return Ok(());
        }
    }
    // 退避路: classic (dequant + 逐次内積)。融合経路とビット一致する
    // (BF16 -> f32 変換は正確で、積和の順序も同じ)。
    gemv_scalar_body(GgmlType::Bf16, rb, blocks, n_in, n_out, x, out);
    Ok(())
}

/// BF16 の 1 トークン融合 GEMV (task 92、hc mix の down/up 実型)。
///
/// 値は classic ([`expert_gemv_scalar`] = 1 行 dequant + [`dot_seq`]) と
/// **ビット一致する** (BF16 -> f32 変換は正確で、カーネルは積を i 昇順で
/// 逐次加算する。FMA もレーン並列の部分和も使わない)。
/// `DENNO_BF16_FAST=0` で classic に戻る (戻っても値は変わらない)。
pub fn expert_gemv_bf16(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_bf16_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
        false,
    )
}

/// [`expert_gemv_bf16`] の 2 行指定版 (hc mix の `_par_2row` 入口と同じ形)。
/// 出力は 1 行版と**ビット一致**する (上の `_two_row` の説明を参照)。
pub fn expert_gemv_bf16_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    expert_gemv_bf16_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        PAR_MIN_ROWS,
        PAR_MIN_CHUNK_ROWS,
        true,
    )
}

/// [`expert_gemv_bf16`] の行並列しきい値を呼び出し側が決める版。
/// 行は独立なので `min_rows` をどう選んでも出力はビット一致する。
pub(crate) fn expert_gemv_bf16_min(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    expert_gemv_bf16_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        min_rows,
        PAR_MIN_CHUNK_ROWS_TIGHT,
        false,
    )
}

/// [`expert_gemv_bf16_min`] の 2 行指定版。
pub(crate) fn expert_gemv_bf16_min_2row(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    min_rows: usize,
) -> Result<()> {
    expert_gemv_bf16_inner(
        blocks,
        n_in,
        n_out,
        x,
        out,
        true,
        min_rows,
        PAR_MIN_CHUNK_ROWS_TIGHT,
        true,
    )
}

// ---- task 119: F32 (ルータ ffn_gate_inp の実型) の FMA 行カーネル ------------
//
// decode で残っていた「classic とビット一致のためだけに逐次 dot のまま」の
// 最後のカーネル。ルータは `gemv()` (m=1) で `feature = "par"` の行チャンク
// (linear_gguf) に入り、各チャンクで dequant + `acc += row[i] * x[i]` の逐次
// 加算を回していた (実測 16T 9.3 ms/tok / 1T 39 ms)。丸め順序は classic の
// 逐次 dot と同じに保たれていたが、このカーネルは bit identity の理由がない
// (出力は softmax + top-k に入るだけ) ので、BF16 と同じ方針で FMA 化する。

/// テスト用: task 119 の F32 (ルータ) FMA カーネルが発火した回数。
#[cfg(test)]
pub(crate) static F32_FMA_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// task 119: `DENNO_F32_EXACT` の値の解釈 (既定 off = FMA 経路)。
/// [`bf16_exact_from_value`] と同じ表 (純粋な値解析)。
fn f32_exact_from_value(v: Option<&str>) -> bool {
    match v {
        None => false,
        Some(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static F32_EXACT_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テスト専用: F32 (ルータ) の classic (逐次加算) 経路を強制する (`None` で env に戻す)。
#[cfg(test)]
pub(crate) fn set_f32_exact_for_test(v: Option<bool>) {
    F32_EXACT_OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `DENNO_F32_EXACT`: `1` でルータの classic (逐次加算) 経路に戻す。既定
/// (未設定) は task 119 の FMA 行カーネル ([`gemv_f32_router`]。丸め順序が
/// 変わる。許容差の契約は linear_gguf のテスト)。プロセスで 1 回だけ読む。
pub fn f32_exact_enabled() -> bool {
    #[cfg(test)]
    match F32_EXACT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| f32_exact_from_value(std::env::var("DENNO_F32_EXACT").ok().as_deref()))
}

/// task 119: F32 行の FMA 版 G 行交互カーネル ([`gemv_bf16_rows_fma_avx2`] の
/// F32 版。重みは 4 B の f32 をそのまま 32 B ロードするので dequant が要らない)。
/// 累積器は k のブロック分割 (BF16 版と同じ)。プリフェッチは持たない (行が
/// 10 KB (k=2560) と長く、HW プリフェッチで足りる。BF16 は行が 16 B ずつの
/// 交互読みだったのでソフト.prefetch が効いていた)。
///
/// # Safety
///
/// - `bp` から `rows * n_in * 4` バイト以上が読めること、`x.len() >= n_in`、
///   `out.len() >= rows` であること (呼び出し側が保証)。
/// - `rows` は `G` の倍数であること。
/// - 実行 CPU が AVX2 + FMA を持つこと ([`q4k_fused_supported`] で確認する)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gemv_f32_rows_fma_avx2<const G: usize, const A: usize>(
    bp: *const u8,
    n_in: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let rb = n_in * 4;
    let xp = x.as_ptr();
    let nv = n_in / 8;
    let tail = nv * 8;
    let mut r = 0usize;
    while r + G <= rows {
        let row0 = bp.add(r * rb);
        let mut acc = [[_mm256_setzero_ps(); A]; G];
        for c in 0..nv {
            let xv = _mm256_loadu_ps(xp.add(c * 8));
            let a = c * A / nv;
            for g in 0..G {
                let w = _mm256_loadu_ps(row0.add(g * rb + c * 32) as *const f32);
                acc[g][a] = _mm256_fmadd_ps(w, xv, acc[g][a]);
            }
        }
        for g in 0..G {
            let row = row0.add(g * rb) as *const f32;
            let mut v = acc[g][0];
            for a in 1..A {
                v = _mm256_add_ps(v, acc[g][a]);
            }
            let mut sum = fma_hsum8(v);
            for j in tail..n_in {
                sum += *row.add(j) * *xp.add(j);
            }
            out[r + g] = sum;
        }
        r += G;
    }
}

/// task 119: F32 行の GEMV (ルータ `ffn_gate_inp` の decode 経路用)。
///
/// AVX2+FMA があって exact ゲートが off のときだけ FMA 行カーネル (G=2 / A=2。
/// k=2560 の 1 行 10 KB を 2 本交互に読み、FMA レイテンシを 4 チェーンで隠す)
/// で埋めて `true` を返す。それ以外は `false` を返すだけで何も書かない
/// (呼び出し側の従来のスカラー経路がそのまま走る)。
///
/// FMA カーネルは累積順が classic (逐次加算) と違うので**ビット一致しない**。
/// `DENNO_F32_EXACT=1` で呼び出し側が classic を使う。
///
/// # Safety
///
/// `blocks.len() >= out.len() * n_in * 4`、`x.len() == n_in`、`out.len() == rows`
/// であること (呼び出し側の行チャンク分割が保証)。
pub(crate) fn gemv_f32_router(blocks: &[u8], n_in: usize, out: &mut [f32], x: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if q4k_fused_supported() && !f32_exact_enabled() {
            let rows = out.len();
            let bp = blocks.as_ptr();
            let rb = n_in * 4;
            let full = rows - rows % 2;
            #[cfg(test)]
            F32_FMA_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: 呼び出し側 (linear_gguf の par 行チャンク) が blocks と out の
            // 長さを検証済みで、q4k_fused_supported() が AVX2+FMA を確認している。
            unsafe {
                if full > 0 {
                    gemv_f32_rows_fma_avx2::<2, 2>(bp, n_in, full, x, out);
                }
                if full < rows {
                    gemv_f32_rows_fma_avx2::<1, 2>(
                        bp.add(full * rb),
                        n_in,
                        rows - full,
                        x,
                        &mut out[full..],
                    );
                }
            }
            return true;
        }
    }
    false
}

/// task 484: 行数の少ない F32 GEMV (hc inject の実形 = hc 行 x hc_dim) の入口。
///
/// 既存の [`gemv_f32_rows_fma_avx2`] を `n_out` 行ぶん一度に回す。1 行ずつ
/// 逐次和する従来経路 (`gemv_scalar_body`) は、hc inject の実形
/// (k = 10,240 / n = 4 / 160 KB) で **1 回 16.7 us** かかっていた
/// (dev 実測 `examples/inj_gemv_bench.rs`。lab t484a の `[dec-kprof-avg]`
/// `mix_inj` = 16.1 us と一致)。この形は x の 1 ブロックを全行で共有し、
/// 行ごとに独立な FMA チェーンを立てるので **0.98 us** になる
/// (同じベンチ。重み 160 KB は L2 に載るので帯域ではなく演算で決まる)。
///
/// 値は FMA と 8 レーン縮約のぶんだけ classic の逐次和と丸め順が違う
/// (実測の差は 2.3e-6、|ref| ≈ 1.0 で、既定の許容 1e-4 + 1e-5 の内側)。
///
/// 累積器は **1 行 1 本 (A = 1)**。A = 2 (k を 2 分割) にすると内側ループの
/// `acc[g][a]` が動的添字になってスタックへ落ち、3.18 us だった (A = 1 は
/// 1.00 us。行ごとの独立チェーンだけで FMA レイテンシは隠れる)。
///
/// `true` = `out` を書いた / `false` = この形が使えない (呼び出し側の従来経路へ)。
pub fn expert_gemv_f32_rows_small(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    if n_out == 0 || n_out > 4 || n_in == 0 || x.len() != n_in || out.len() != n_out {
        return false;
    }
    if blocks.len() < n_out.saturating_mul(n_in).saturating_mul(4) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !q4k_fused_supported() || f32_exact_enabled() {
            return false;
        }
        let bp = blocks.as_ptr();
        // SAFETY: 上の検査で blocks / x / out の長さを確認済みで、
        // q4k_fused_supported() が AVX2 + FMA を実行時に確認している。
        unsafe {
            match n_out {
                4 => gemv_f32_rows_fma_avx2::<4, 1>(bp, n_in, 4, x, out),
                3 => gemv_f32_rows_fma_avx2::<3, 1>(bp, n_in, 3, x, out),
                2 => gemv_f32_rows_fma_avx2::<2, 1>(bp, n_in, 2, x, out),
                _ => gemv_f32_rows_fma_avx2::<1, 1>(bp, n_in, 1, x, out),
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// expert テンソルの量子型で GEMV を振り分ける (P-MOE-G1 で追加)。
///
/// mmap 経路 ([`crate::model::qwen4exp`] の `ExpertW::gemv`) とキャッシュ経路
/// (`ExpertCacheSet::get` が返したバイト列) の**両方がこれを通る**ので、
/// 同じバイト列に対しては必ず同じカーネル・同じ丸め順になる (ビット一致の根拠)。
///
/// - Q5_1 / Q8_0 は AVX2+FMA の融合カーネル、それ以外 (Q4_K / Q5_K) は
///   [`expert_gemv`] (Q4_K は AVX2+FMA があれば融合)。
pub fn expert_gemv_any(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    #[cfg(test)]
    ANY_CALLS.with(|c| c.set(c.get() + 1));
    expert_gemv_any_inner(ty, blocks, n_in, n_out, x, out, true)
}

// テスト用: [`expert_gemv_any`] を通った回数 (スレッドごと)。
//
// 「GPU 経路を切ったときに CPU の入口が実際に使われた」ことを数えるためのもの。
// スレッドローカルにしてあるので、並列に走る他のテストの呼び出しと混ざらない
// (行並列の内側は別スレッドだが、数えるのは top-level の呼び出しだけ)。
#[cfg(test)]
thread_local! {
    pub(crate) static ANY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// テスト用: このスレッドの [`ANY_CALLS`]。
#[cfg(test)]
pub(crate) fn any_calls() -> usize {
    ANY_CALLS.with(|c| c.get())
}

/// テスト用: 行並列なしの入口 ([`expert_gemv_any_seq`]) を通った回数。
/// 「外側 expert 並列の内側が逐次版を通っている」ことをテストで数えるためのもの。
#[cfg(test)]
pub(crate) static SEQ_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// [`expert_gemv_any`] の**行並列を使わない**版 (P-MOE-G5)。
///
/// 外側で expert ループを rayon 並列化しているときに呼ぶ。内側でも並列にすると
/// スレッドが二重に立ってオーバーサブスクライブするので、ここでは行を分割しない。
/// 行は互いに独立で、分割の有無は各要素の計算順序を変えないため、
/// [`expert_gemv_any`] と**ビット一致**する (同じカーネルを通る)。
pub fn expert_gemv_any_seq(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    #[cfg(test)]
    SEQ_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    expert_gemv_any_inner(ty, blocks, n_in, n_out, x, out, false)
}

/// 行範囲の検証 (行 `[r0, r1)` を切り出す)。
///
/// 戻り値は (切り出した expert のブロック列, 行数)。`blocks` は **1 expert 全体**
/// (`n_out * row_bytes`) を要求する (呼び出し側が誤って部分列を渡すと、
/// 行番号とバイト位置がずれたまま静かに別の重みを読むため)。
fn check_row_range<'a>(
    ty: GgmlType,
    blocks: &'a [u8],
    n_in: usize,
    n_out: usize,
    r0: usize,
    r1: usize,
    out_len: usize,
) -> Result<(&'a [u8], usize)> {
    let rb = row_bytes(ty, n_in)?;
    if r1 <= r0 || r1 > n_out {
        bail!("行範囲 {r0}..{r1} が 0..{n_out} の外");
    }
    let nrows = r1 - r0;
    if out_len != nrows {
        bail!("out の長さ {out_len} が行数 {nrows} と違う");
    }
    let want = n_out
        .checked_mul(rb)
        .ok_or_else(|| anyhow::anyhow!("1 expert のバイト数が usize を溢れる (n_out={n_out})"))?;
    if blocks.len() != want {
        bail!("blocks の長さ {} が n_out * row_bytes = {want} と違う", blocks.len());
    }
    Ok((&blocks[r0 * rb..r1 * rb], nrows))
}

/// [`expert_gemv_any_seq`] の**行範囲**版 (P70)。
///
/// 1 expert のうち行 `[r0, r1)` だけを計算し、`out` (長さ `r1 - r0`) に書く。
/// 行は互いに独立で、行チャンクでも全行でも同じカーネルの同じ行順を通るので、
/// [`expert_gemv_any_seq`] と**ビット一致**する。
///
/// decode の expert 寄与を expert 横断で 1 本のタスク列に平坦化するために置いた
/// (`DENNO_EXPERT_FLAT_DECODE`)。1 タスク = 1 行チャンク。
#[allow(clippy::too_many_arguments)]
pub fn expert_gemv_any_rows(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (sub, nrows) = check_row_range(ty, blocks, n_in, n_out, r0, r1, out.len())?;
    expert_gemv_any_inner(ty, sub, n_in, nrows, x, out, false)
}

fn expert_gemv_any_inner(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
) -> Result<()> {
    // `DENNO_EXP_KPROF=1` のときだけ、呼び出し全体の時間と読んだ重みのバイトを積む。
    // 既定 off では `stamp()` が `None` を返すので分岐 1 回だけ。
    let prof = crate::model::exp_kprof::stamp();
    let mat = crate::model::exp_kprof::cur_mat();
    let res = match ty {
        GgmlType::Q5_1 => {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q5_1,
            );
            expert_gemv_q5_1_inner(blocks, n_in, n_out, x, out, par)
        }
        // expert の Q8_0 は classic カーネルのまま (P84 の f16c 版は hc mix 専用)。
        GgmlType::Q8_0 => {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_DECODE,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q8_0,
            );
            expert_gemv_q8_inner(
                blocks,
                n_in,
                n_out,
                x,
                out,
                par,
                PAR_MIN_ROWS,
                PAR_MIN_CHUNK_ROWS,
                false,
            )
        }
        _ => expert_gemv_inner(ty, blocks, n_in, n_out, x, out, par, PAR_MIN_ROWS, PAR_MIN_CHUNK_ROWS),
    };
    if let Some(t) = prof {
        if res.is_ok() {
            crate::model::exp_kprof::record_call(mat, blocks.len(), n_out, t.elapsed());
            // P93: (行列, 型) ごとの内訳 (カーネル実行先は分岐側で数える)。
            crate::model::exp_kprof::record_call_ty(mat, ty.id(), blocks.len(), n_out, t.elapsed());
        }
    }
    res
}

/// スカラー経路そのもの (`dequant_row_into` + [`dot_seq`])。**ビット一致の基準**。
///
/// [`expert_gemv`] が融合カーネルへ振る Q4_K でも、こちらは常に逐次加算のままなので、
/// GPU カーネル・参照実装との比較にはこの関数を使う。
pub fn expert_gemv_scalar(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let rb = check_gemv_args(ty, blocks, n_in, n_out, x, out)?;
    gemv_scalar_body(ty, rb, blocks, n_in, n_out, x, out);
    Ok(())
}

// ---- Q2_0 の 1 トークン融合 GEMV (task 95) ----------------------------------
//
// [`gemv_iq4xs_avx2`] (P89) と同じ構成: 行ごとにブロック昇順、8 バイト (32 要素)
// ごとに 2 ビット コードを `cvtepu8_epi32` で 8 レーンに広げてから 4 本に切る。
// レーン j がバイト j (要素 4j + k) を持つので、x を**コード位置ごとの飛び配列**
// `xs_k[i] = x[4i + k]` に 1 回並べ替えておけば転置なしでそのまま FMA に載る
// (並べ替えは 1 呼び出し 1 回。重みは行数分あるのでコストは無視できる)。
//
// 数値:
// - dequant は `w = (q - 1) as f32 * d`。[`crate::kquant`] 参照 ([`dequant_block`]
//   の Q2_0 分岐) と同じ 1 回の f32 乗算なので **to_bits 一致**する。
// - 内積は `w * x` を FMA で累積するので、classic (dequant + [`dot_seq`]) とは
//   累積順・積の丸めが違い**ビット一致しない** (相対 1e-6 程度。P89 と同じ立場)。
//   累積は 8 バイト グループ内でコード位置 k = 0,1,2,3 の順 (a0/a1 に振り分け)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q2_0_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 18; // d(2) + qs(16)。64 要素
    let nb = n_in / 64;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    // x をコード位置 k ごとの飛び配列に並べ替える (xs_k[i] = x[4i + k])。
    // 8 バイト グループのコード ベクトル c_k (レーン j = 要素 4(8g + j) + k) は
    // xs_k[8g..8g + 8] とそのままペアになる。
    let n4 = n_in / 4;
    let mut xs = vec![0f32; 4 * n4];
    for i in 0..n4 {
        let x4 = [x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]];
        xs[i] = x4[0];
        xs[n4 + i] = x4[1];
        xs[2 * n4 + i] = x4[2];
        xs[3 * n4 + i] = x4[3];
    }
    let (x0, rest) = xs.split_at(n4);
    let (x1, rest) = rest.split_at(n4);
    let (x2, x3) = rest.split_at(n4);
    let m3 = _mm256_set1_epi32(3);
    let one = _mm256_set1_epi32(1);

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            // 前半 8 バイト (要素 0..31) / 後半 8 バイト (要素 32..63)。
            // レーン j がバイト j = 要素 4(8g + j) + k を持つ。
            for h in 0..2usize {
                let g = b * 2 + h; // 8 バイト グループの番号
                let q = _mm_loadl_epi64(p.add(2 + h * 8) as *const __m128i);
                let v = _mm256_cvtepu8_epi32(q);
                // 2 ビット コード k (要素 4(8g + j) + k) を 4 本に切る。
                let c0 = _mm256_and_si256(v, m3);
                let c1 = _mm256_and_si256(_mm256_srli_epi32::<2>(v), m3);
                let c2 = _mm256_and_si256(_mm256_srli_epi32::<4>(v), m3);
                let c3 = _mm256_and_si256(_mm256_srli_epi32::<6>(v), m3);
                // w = (q - 1) as f32 * d (参照と同じ 1 回の f32 乗算)。
                let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c0, one)), dv);
                let w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c1, one)), dv);
                let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c2, one)), dv);
                let w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c3, one)), dv);
                let o = g * 8;
                a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0.as_ptr().add(o)), a0);
                a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1.as_ptr().add(o)), a1);
                a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2.as_ptr().add(o)), a0);
                a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x3.as_ptr().add(o)), a1);
            }
        }
        out[r] = q8_hadd(a0, a1);
    }
}

// ---- IQ4_NL の 1 トークン融合 GEMV (task 98) ----------------------------------
//
// [`gemv_q2_0_avx2`] (task 95) と同じ立場:
// - dequant は `w = d * KVALUES_IQ4NL[code]`。kquant 参照 ([`crate::kquant`]
//   `dequant_block` の IQ4_NL 分岐) と同じ 1 回の f32 乗算なので **to_bits 一致**する。
// - 内積は `w * x` を FMA で累積するので、classic (dequant + [`dot_seq`]) とは
//   累積順・積の丸めが違い**ビット一致しない** (相対 2e-4 以内。Q2_0 / P89 と同じ立場)。
//
// 実行先 (2026-11-01 の実 dispatch 実測で決めた。27B 実形 2 形、1T/8T):
// - AVX-512F がある CPU は [`gemv_iq4nl_m1_avx512`]: qs の 16 バイトを
//   `cvtepu8_epi32` (zmm) で 16 レーンに開き、i32 LUT を VPERMD で 1 uop で引く。
//   1 ブロック 32 要素が zmm 2 本で閉じる。実 v2 比 **1.165-1.180x** (1T)。
// - AVX2 版は実 v2 比 0.925-0.945x で悪化したため dispatch から外し、task 101 で削除した
//   (スクラッチ比 1.15x という当初の見積りは
//   proxy の v2 が実装より遅かった (5.7 対 9.0 GB/s) ため実経路には移転しなかった。
//   AVX2 では vpshufb + vpmovsxbd の shuffle 系がブロックあたり 8 uop で頭打ち)。
//
// ニブルの取り出しは `vpshufb` / `VPERMD` の index 規約に注意:
// `vpshufb` は selector の bit7 が立つと 0 を返し、`VPERMD` は index の下位 4 ビット
// だけを使う (範囲外は 0)。どちらも生バイトをそのまま渡せないので AND 0x0f が必須。
// 16 バイト読みの末尾はブロック 18 バイトのうち qs (2..18) ぴったりで行末を越えない。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn gemv_iq4nl_m1_avx512(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 18; // d(2) + qs(16)。32 要素
    let nb = n_in / 32;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = x.as_ptr();
    // i32 LUT 16 エントリ (64 B = zmm 1 本)。
    let mut lut = [0i32; 16];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = crate::kquant::kvalues_iq4nl()[i] as i32;
    }
    let lut = std::ptr::read(lut.as_ptr() as *const __m512i);
    let m15 = _mm512_set1_epi32(0x0f);

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm512_set1_ps(d);
            // qs[0..16] を 1 回で読む。低ニブル = 要素 0..16、高ニブル = 要素 16..32。
            let raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(2) as *const __m128i));
            let clo = _mm512_and_si512(raw, m15);
            let chi = _mm512_and_si512(_mm512_srli_epi32::<4>(raw), m15);
            // 表引き (VPERMD。index は下位 4 ビットで解釈されるので AND が必須)。
            let klo = _mm512_permutexvar_epi32(clo, lut);
            let khi = _mm512_permutexvar_epi32(chi, lut);
            // w = d * (表値 as f32) (参照と同じ 1 回の f32 乗算)。
            let w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(klo), dv);
            let w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(khi), dv);
            let xb = xp.add(b * 32);
            a0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), a0);
            a1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb.add(16)), a1);
        }
        // 累積 2 本 → 16 レーン横加算 (順序はこのカーネル固定)。
        // vextractf64x4 は AVX512F の範囲で確実に使える (extractf32x8 は DQ)。
        let s = _mm512_add_ps(a0, a1);
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(s)));
        out[r] = q8_hadd(_mm512_castps512_ps256(s), hi);
    }
}

// ---- H3: 量子型のバッチ GEMV (GEMM) --------------------------------------
//
// prefill はプロンプト全体 (m トークン) を 1 回で流す。1 行版 ([`expert_gemv_any`]) を
// m 回呼ぶと同じ重み行を m 回読むことになり、mmap 越しの 1 expert 921 KB が
// そのまま RAM 帯域に当たる。ここでは**重み行のデコードを 1 回だけ行い m トークンに
// 使い回す**。
//
// 数値契約: `outs[t * n_out + r]` は [`expert_gemv_any`] を m 回呼んだ結果とビット一致。
// 根拠は「1 行版と同じカーネル・同じ順序」:
//
// - Q8_0 / Q5_1 / Q4_K / Q5_K かつ AVX2+FMA がある環境では、1 行版と同じ融合カーネルと
//   同じレーンの累積順を持つバッチ版を通す。ブロックの int→f32 変換
//   (`w = q * d` の丸め) は行に依らないので、ブロックごとに 1 回へ括り出しても
//   積和の順序は変わらない (各行の累積チェーンは独立で、行間で共有しない)。
//   Q5_K は P93 ([`gemm_q5k_avx2`])。ゲートは 1 行版と同じ
//   [`q5k_fast_enabled`] なので、`DENNO_Q5K_FAST=0` なら 1 行版もバッチも
//   スカラーへ落ちて一致する。
// - それ以外 (AVX2/FMA 無し) は 1 行版がスカラー経路に落ちるので、
//   [`dequant_row_into`] の結果 1 本を m 行で共有して [`dot_seq`] する。
// - Q4_K / Q5_1 のバッチ融合カーネルは k 方向をチャンクに切って**外側**で回す
//   ([`gemm_k_blocks`])。行ループの内側で x のチャンク (`m × KB × ブロック`) を
//   使い回すので、行ごとに x 全体を L2 から引き直さない。チャンク内のブロックは
//   昇順のままなので、(行, トークン) ごとの加算順は 1 行版と変わらない。

/// [`expert_gemm_any`] の引数検証。行バイト数を返す。
///
/// 対象型の門番は [`row_bytes`] と同じ (Q4_K / Q5_K / Q5_1 / Q8_0)。
fn check_gemm_args(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    xs: &[f32],
    m: usize,
    outs: &[f32],
) -> Result<usize> {
    let rb = check_gemm_matrix(ty, blocks, n_in, n_out, xs, m)?;
    let want_o = m
        .checked_mul(n_out)
        .ok_or_else(|| anyhow::anyhow!("outs の長さが usize を溢れる (m={}, n_out={})", m, n_out))?;
    if outs.len() != want_o {
        bail!("outs の長さ {} が m * n_out = {} と違う", outs.len(), want_o);
    }
    Ok(rb)
}

/// [`check_gemm_args`] のうち **出力スライスを見ない** 部分 (行バイト数を返す)。
///
/// 層全体のタスク表を 1 本の rayon で回す経路 ([`crate::model::qwen4exp`] の
/// flat スケジューラ) は、出力を `*mut f32` で受けて行チャンクごとに書く。
/// 出力の長さ検証は呼び出し側が 1 度だけ行うので、ここでは行列と `xs` だけを見る。
/// 検証内容・エラー文は [`check_gemm_args`] と同一。
pub(crate) fn check_gemm_matrix(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    xs: &[f32],
    m: usize,
) -> Result<usize> {
    let rb = row_bytes(ty, n_in)?;
    if n_out == 0 {
        bail!("n_out が 0 (行が無い)");
    }
    if m == 0 {
        bail!("m が 0 (トークンが無い)");
    }
    let want_x = m
        .checked_mul(n_in)
        .ok_or_else(|| anyhow::anyhow!("xs の長さが usize を溢れる (m={}, n_in={})", m, n_in))?;
    if xs.len() != want_x {
        bail!("xs の長さ {} が m * n_in = {} と違う", xs.len(), want_x);
    }
    let want_b = n_out
        .checked_mul(rb)
        .ok_or_else(|| anyhow::anyhow!("1 expert のバイト数が usize を溢れる (n_out={})", n_out))?;
    if blocks.len() != want_b {
        bail!("blocks の長さ {} が n_out * row_bytes = {} と違う", blocks.len(), want_b);
    }
    Ok(rb)
}

/// task 291: 活性を索引で引く経路用の形状検証。
///
/// [`check_gemm_matrix`] から「`xs` の長さが `m * n_in`」の検査だけを外した形。
/// 索引付き経路は活性の行が連続でない (タイル全体を `tid` で引く) ので、
/// 呼び出し側が `tid` の範囲を別に検査する。
pub(crate) fn check_gemm_matrix_shape(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    m: usize,
) -> Result<usize> {
    let rb = row_bytes(ty, n_in)?;
    if n_out == 0 {
        bail!("n_out が 0 (行が無い)");
    }
    if m == 0 {
        bail!("m が 0 (トークンが無い)");
    }
    let want_b = n_out
        .checked_mul(rb)
        .ok_or_else(|| anyhow::anyhow!("1 expert のバイト数が usize を溢れる (n_out={})", n_out))?;
    if blocks.len() != want_b {
        bail!("blocks の長さ {} が n_out * row_bytes = {} と違う", blocks.len(), want_b);
    }
    Ok(rb)
}

// テスト用: バッチ融合カーネルが実際に発火した回数 (スレッドローカル)。
// 「テストが緑」= 「融合経路が通った」ではないので、ゲートの通過を数える。
// テストは 1 本 1 スレッドで走るので、スレッドローカルなら他のテストと混ざらない
// (行数が少ない行列は rayon を使わないので、数えるのは常に呼び出しスレッド)。
#[cfg(test)]
thread_local! {
    static GEMM_FUSED_CALLS: std::cell::Cell<usize> = std::cell::Cell::new(0);
}

#[inline]
fn gemm_fused_fired() {
    #[cfg(test)]
    GEMM_FUSED_CALLS.with(|c| c.set(c.get() + 1));
}

/// テスト用: このスレッドでバッチ融合カーネルが発火した累計回数。
#[cfg(test)]
fn gemm_fused_count() -> usize {
    GEMM_FUSED_CALLS.with(|c| c.get())
}

/// 行範囲 `r0..r1` を計算し、`out.add(t * stride + (r - r0))` に書く。
///
/// 行範囲で切るのは、行が互いに独立で、切っても各要素の計算順序が変わらないため
/// (どのスレッドが担当しても結果はビット一致)。
///
/// # 出力ポインタの安全性 (呼び出し側が守る条件)
///
/// - `out` は `m * stride` 要素以上の有効な領域を指すこと。呼び出し元は
///   `stride = n_out` を渡し、`outs.len() == m * n_out` は [`check_gemm_args`] が
///   検証済み。
/// - `[r0, r1)` は [`gemm_row_ranges`] が返した `[0, n_out)` の分割の 1 つで
///   `r1 <= n_out`。書き込みは `t * n_out + [r0, r1)` に限られるので、チャンク
///   同士 (rayon のタスク同士) で重ならない。
/// - どのカーネルも `(m-1)*n_out + n_out - 1` より先へは書かない。
///
/// 上の条件は [`expert_gemm_inner`] (行列 1 本を丸ごと回す) と、層全体の
/// タスク表を 1 本の rayon で回す flat スケジューラ
/// (`crate::model::qwen4exp::moe_experts_flat`) の両方が満たす。flat 側は
/// 行列・`xs`・出力長を [`check_gemm_matrix`] で 1 度だけ検証し、あとは
/// `[0, n_out)` を重ならない行範囲に切ってここへ渡す (チャンクごとの再検証はしない)。
pub(crate) fn gemm_rows(
    ty: GgmlType,
    rb: usize,
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
    fused: bool,
) {
    // task 95: `DENNO_EXP_KPROF=1` のときだけ prefill 位相として (行列, 型) ごとの
    // 呼び出し数 / バイト / 時間を積む。既定 off では `stamp()` が `None` = 分岐なし。
    // 行列 (`mat`) は呼び出し側 (moe_experts_flat) が `exp_kprof::set_mat` で立てる。
    let prof = crate::model::exp_kprof::stamp();
    let mat = crate::model::exp_kprof::cur_mat();
    // task 3711: 小さい m (<= 8) の専用カーネルに振るか
    // (ゲート off なら 1 回の atomic load で false)。
    let m1 = m <= 8
        && crate::model::pf_m1::cpu2_on()
        && fused
        && iq_kind(ty).is_some()
        && q4k_fused_supported()
        && gemm_iq_z_supported();
    if m1 || crate::model::pf_m1::ledger_on() {
        let t = std::time::Instant::now();
        gemm_rows_disp(ty, rb, blocks, n_in, r0, r1, xs, m, out, stride, fused);
        crate::model::pf_m1::note_task(
            m1,
            r1 - r0,
            (r1 - r0) * rb,
            t.elapsed().as_nanos() as u64,
        );
    } else {
        gemm_rows_disp(ty, rb, blocks, n_in, r0, r1, xs, m, out, stride, fused);
    }
    if let Some(t) = prof {
        crate::model::exp_kprof::record_call_ph(
            crate::model::exp_kprof::PH_PREFILL,
            mat,
            ty.id(),
            (r1 - r0) * rb,
            r1 - r0,
            m,
            t.elapsed(),
        );
    }
}

/// [`gemm_rows`] の本体 (経路の振り分けだけ。記録は包装側)。
fn gemm_rows_disp(
    ty: GgmlType,
    rb: usize,
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
    fused: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if fused && ty == GgmlType::Q8_0 && q8_0_fused_supported() {
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q8_0,
            );
            // SAFETY: 引数は check_gemm_args が検証済み (n_in%32==0 は row_bytes が保証) で、
            // q8_0_fused_supported() が AVX2 と FMA の存在を実行時に確認している。
            // `out` は m*stride 要素ちょうど (debug_assert 済み)。
            unsafe { gemm_q8_0_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && ty == GgmlType::Q5_1 && q8_0_fused_supported() {
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q5_1,
            );
            // SAFETY: 同上 (Q5_1 のブロックは 32 要素 = 24 バイト)。
            unsafe { gemm_q5_1_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && ty == GgmlType::Q4K && q4k_fused_supported() && !q4_deterministic_enabled() {
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q4K,
            );
            // SAFETY: 同上 (Q4_K は n_in%256==0 が row_bytes で保証される)。
            unsafe { gemm_q4k_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused
            && ty == GgmlType::Q5K
            && q4k_fused_supported()
            && q5k_fast_enabled()
            && !q4_deterministic_enabled()
        {
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_Q5K,
            );
            // SAFETY: 同上 (Q5_K は n_in%256==0 が row_bytes で保証される)。
            // ゲートは 1 行版 ([`expert_gemv_inner`] の Q5_K 分岐) と同じ
            // [`q5k_fast_enabled`]。`DENNO_Q5K_FAST=0` では 1 行版がスカラーへ落ちる
            // ので、ここも通さない (バッチは下の `gemm_rows_scalar` になり、
            // 1 行版の classic とビット一致する)。
            unsafe { gemm_q5k_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && ty == GgmlType::IQ4Xs && q4k_fused_supported() && iq4xs_fast_enabled() {
            // task 97: prefill の gate/up 残塊。バッチ融合カーネルは 1 行版
            // ([`gemv_iq4xs_avx2`]) と累積順が違う (ブロックごとに hsum) ので
            // ビット一致しない。`DENNO_IQ4XS_FAST=0` で下のスカラー バッチに戻る
            // (1 行版の退避と同じゲート。スカラー バッチは classic とビット一致)。
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ4XS,
            );
            // SAFETY: 同上 (IQ4_XS は n_in%256==0 が row_bytes で保証される)。
            unsafe { gemm_iq4xs_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && ty == GgmlType::IQ3S && q4k_fused_supported() && iq3s_fast_enabled() {
            // task 97: IQ3_S quant の prefill 最大塊。バッチ融合のみ (m=1 は後回し)。
            // `DENNO_IQ3S_FAST=0` で下のスカラー バッチに戻る。
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ3S,
            );
            // SAFETY: 同上 (IQ3_S は n_in%256==0 が row_bytes で保証される)。
            unsafe { gemm_iq3s_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && ty == GgmlType::IQ2S && q4k_fused_supported() && iq2s_fast_enabled() {
            // task 99: Swift-1.5 形 gate/up (IQ2_S)。**既定 off の opt-in**
            // (`DENNO_IQ2S_FAST=1`)。この型のバッチは P80 以降、下の gemv_iq 系
            // (v1 / v2 / z) で融合済みで、実測では z のほうが速い (bench99:
            // m=512 で 0.33-0.41x)。このカーネルはブロックごとに hsum するので
            // v1 系とはビット一致しない (R1 相対 1e-6 程度)。env を外せば
            // 従来 gemv_iq 経路に戻る (v1 / v2 / z はどれも同じ値)。
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ2XS,
            );
            // SAFETY: 同上 (IQ2_S は n_in%256==0 が row_bytes で保証される)。
            unsafe { gemm_iq2s_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && ty == GgmlType::IQ3Xxs && q4k_fused_supported() && iq3xxs_fast_enabled() {
            // task 99: Swift-1.5 形 gate/up (IQ3_XXS)。実機 (P93) の gate/up に
            // 混在する型。扱いは IQ2_S 分岐と同じ (**既定 off の opt-in**)。
            gemm_fused_fired();
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                crate::model::exp_kprof::K_IQ3XXS,
            );
            // SAFETY: 同上 (IQ3_XXS は n_in%256==0 が row_bytes で保証される)。
            unsafe { gemm_iq3xxs_avx2(blocks, n_in, r0, r1, xs, m, out, stride) };
            return;
        }
        if fused && iq_kind(ty).is_some() && q4k_fused_supported() {
            // SAFETY: 既存カーネルと同じ規約 (`blocks` は全行、`out` は行 r0 の位置).
            gemm_fused_fired();
            // P83: 既定は dequant を 1 ブロック 1 回にまとめた v2 ([`gemm_iq_v2`])。
            // `DENNO_GEMM_IQ_V2=0` で全部従来カーネル (4 トークン使い回し) に戻す。
            //
            // P85: さらに AVX-512 版 ([`gemm_iq_z`]) を優先する。`DENNO_GEMM_IQ_V2=0`
            // なら ZMM も一緒に沈む (v1 へ)。`DENNO_GEMM_IQ_Z=0` で v2 に戻る。
            // ZMM を振るのは `nb % NBLK == 0` の形だけ (実機の k=2560 / k=640 は OK)。
            let kind = iq_kind(ty).unwrap();
            // task 3711: 小さい m (1..=8) は専用カーネル (タイル配列を持たない) へ。
            // 値は `gemm_iq_z` とビット一致 (累積順と横加算の木が同じ)。
            if m <= 8 && crate::model::pf_m1::cpu2_on() {
                if let Some(k) = gemm_iq_zm_pick(
                    kind,
                    crate::model::pf_m1::cpu2_rows(),
                    m,
                    r0,
                    r1,
                ) {
                    crate::model::pf_m1::maybe_probe(blocks);
                    // SAFETY: 呼び出し規約は `gemm_iq_z` と同じ (`blocks` は全行、
                    // `out` は行 r0 の位置、`out` は m*stride 要素以上)。
                    unsafe { k(blocks, n_in, r0, r1, xs, m, out, stride) };
                    return;
                }
            }
            let v2 = gemm_iq_v2_enabled();
            type GemmIQ = unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize);
            let mut z_used = false;
            let z_kern: Option<GemmIQ> = if v2 && gemm_iq_z_supported() {
                let nb = n_in / ty.blck_size();
                if nb % gemm_iq_z_nblk(kind) == 0 {
                    let picked = gemm_iq_z_pick(kind, gemm_iq_z_tg(), gemm_iq_z_rows());
                    if picked.is_some() {
                        z_used = true;
                        gemm_iq_z_fired();
                    }
                    picked
                } else {
                    None
                }
            } else {
                None
            };
            let v2_used = !z_used && v2 && matches!(iq_kind(ty), Some(2) | Some(3));
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                crate::model::exp_kprof::cur_mat(),
                ty.id(),
                if z_used {
                    crate::model::exp_kprof::K_GIQ_Z
                } else if v2_used {
                    crate::model::exp_kprof::K_IQ_V2
                } else {
                    crate::model::exp_kprof::K_GIQ_V1
                },
            );
            if v2_used {
                gemm_iq_v2_fired();
            }
            let kern: GemmIQ = z_kern.unwrap_or_else(|| {
                match (iq_kind(ty), v2_used) {
                    (Some(0), _) => gemm_iq::<0>,
                    (Some(1), _) => gemm_iq::<1>,
                    (Some(2), true) => gemm_iq_v2::<2>,
                    (Some(2), false) => gemm_iq::<2>,
                    (_, true) => gemm_iq_v2::<3>,
                    (_, false) => gemm_iq::<3>,
                }
            });
            // P83: `DENNO_GEMM_IQ_KPROF=1` のときだけ 1 呼び出しずつ積む
            // (off では分岐 1 回だけ。呼び出しは ms 単位なので Instant も無視できる)。
            if crate::model::gemm_iq_kprof::on() {
                let t = std::time::Instant::now();
                // SAFETY: 上と同じ規約。
                unsafe { kern(blocks, n_in, r0, r1, xs, m, out, stride) };
                crate::model::gemm_iq_kprof::record(
                    v2_used,
                    z_used,
                    (r1 - r0) * rb,
                    m * n_in * (r1 - r0),
                    m,
                    t.elapsed().as_nanos() as u64,
                );
            } else {
                // SAFETY: 上と同じ規約。
                unsafe { kern(blocks, n_in, r0, r1, xs, m, out, stride) };
            }
            return;
        }
    }
    let _ = fused;
    crate::model::exp_kprof::bump_kernel(
        crate::model::exp_kprof::PH_PREFILL,
        crate::model::exp_kprof::cur_mat(),
        ty.id(),
        crate::model::exp_kprof::K_SCALAR,
    );
    gemm_rows_scalar(ty, rb, blocks, n_in, r0, r1, xs, m, out, stride);
}

/// スカラー経路のバッチ版 ([`expert_gemv_scalar`] を m 回呼んだのと同じ順序)。
///
/// 行を f32 に開かない。**1 ブロックずつデコードし、その場で m トークンぶんの
/// 積和へ配る** (作業バッファは 1 ブロック = 32 or 256 要素だけ)。重みのバイト列を
/// 読むのは 1 行あたり 1 回で済む。
///
/// 数値: トークン t の累積は「ブロックを先頭から、ブロック内の要素 i を昇順」に
/// `acc += w[i] * x[i]` する逐次加算そのもの ([`dot_seq`] と同じ順序) なので、
/// `dequant_row_into` + [`dot_seq`] と**ビット一致**する。トークン方向のループを
/// 内側に置くか外側に置くかは、各トークンの累積チェーンが独立なので値に影響しない。
fn gemm_rows_scalar(
    ty: GgmlType,
    rb: usize,
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    let bs = ty.blck_size();
    let ts = ty.type_size();
    debug_assert_eq!((n_in / bs) * ts, rb, "gemm_rows_scalar: 行長");
    let nb = n_in / bs;
    let mut w = vec![0f32; bs];
    let mut acc = vec![0f32; m];
    for r in r0..r1 {
        for a in acc.iter_mut() {
            *a = 0.0f32;
        }
        let row = &blocks[r * rb..(r + 1) * rb];
        for b in 0..nb {
            crate::kquant::dequant_block_into(ty, &row[b * ts..(b + 1) * ts], &mut w);
            let base = b * bs;
            for (t, a) in acc.iter_mut().enumerate() {
                let xb = &xs[t * n_in + base..t * n_in + base + bs];
                let mut s = *a;
                for i in 0..bs {
                    s += w[i] * xb[i];
                }
                *a = s;
            }
        }
        for (t, a) in acc.iter().enumerate() {
            // SAFETY: out は m * stride 要素以上 (gemm_rows の条件) で、
            // t < m / r0 <= r < r1 <= n_out = stride なので範囲内。
            unsafe { *out.add(t * stride + (r - r0)) = *a };
        }
    }
}

/// task 874: 展開済み f32 の expert 行列を使う行バッチ GEMM。
///
/// `rows` は **行優先** の f32 (`rows[r * n_in + i]`)。呼び出し側の契約は
/// [`gemm_rows`] と同じ (`r0..r1` は `[0, stride)` の分割の 1 つ、`xs` は
/// `m * n_in`、`out` は `m * stride` 要素以上)。
///
/// # 数値
///
/// 1 要素は「4 本の部分和に i 昇順で足し、最後に `a0 + a1 + a2 + a3` の順で
/// 畳む」。融合カーネル (量子ブロックを 8 レーンで回して hsum) とは累積順が
/// 違うので **ビット一致しない**。量子 → f32 の展開そのものは
/// [`crate::kquant::dequant_row_into`] と同一。決定的 (同じ入力 → 同じビット)
/// で、行・トークンの分割に依らない。
pub(crate) fn gemm_rows_f32(
    rows: &[f32],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    debug_assert!(rows.len() >= r1 * n_in);
    debug_assert!(xs.len() >= m * n_in);
    for r in r0..r1 {
        let w = &rows[r * n_in..(r + 1) * n_in];
        for t in 0..m {
            let x = &xs[t * n_in..(t + 1) * n_in];
            let mut a = [0.0f32; 4];
            let mut i = 0usize;
            while i + 4 <= n_in {
                a[0] += w[i] * x[i];
                a[1] += w[i + 1] * x[i + 1];
                a[2] += w[i + 2] * x[i + 2];
                a[3] += w[i + 3] * x[i + 3];
                i += 4;
            }
            let mut s = a[0] + a[1] + a[2] + a[3];
            while i < n_in {
                s += w[i] * x[i];
                i += 1;
            }
            // SAFETY: 呼び出し側の契約どおり `out` は m * stride 要素以上、
            // t < m / r0 <= r < r1 <= n_out = stride。
            unsafe { *out.add(t * stride + (r - r0)) = s };
        }
    }
}

/// Q8_0 のバッチ融合カーネル。[`gemv_q8_0_avx2`] と**同じレーン累積順**。
///
/// 1 行版はブロックごとに `w = q*d` を変換し直すが、`w` は行に依らないので
/// ここではブロックごとに 1 回だけ変換し、m トークンの積和で共有する。
/// 累積は 8 レーン 2 本 (`a0`/`a1`) で、行ごとに同じ順序で回るので値は 1 行版と同一。
///
/// # Safety
///
/// `blocks.len() == (r1 - r0 を含む全行) * (n_in/32)*34`、`xs.len() == m*n_in`、
/// `out` が `m*stride` 要素以上の有効な領域を指す (`r0..r1` は `[0, n_out)` の
/// 分割の 1 つ = [`gemm_rows`] の条件)、`r1 <= n_out`、実行 CPU が AVX2 と FMA を持つこと。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_0_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 34; // d(2) + qs(32)
    let nb = n_in / 32;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();

    // トークンごとの 8 レーン累積 2 本。レジスタには収まらないのでメモリに置く
    // (行あたり nb 回のロード/ストアだけ。重みの読みは 1 回で済む)。
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];

    for r in r0..r1 {
        for v in a0.iter_mut() {
            *v = _mm256_setzero_ps();
        }
        for v in a1.iter_mut() {
            *v = _mm256_setzero_ps();
        }
        let row = bp.add(r * rb);
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dv = _mm256_set1_ps(d);
            let q = p.add(2);
            let lo = _mm_loadu_si128(q as *const __m128i);
            let hi = _mm_loadu_si128(q.add(16) as *const __m128i);
            // ブロックのデコード (行に依らない) は 1 回だけ。
            let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv);
            let w1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
                dv,
            );
            let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv);
            let w3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
                dv,
            );
            for t in 0..m {
                let xb = xp.add(t * n_in + b * 32);
                let mut c0 = a0[t];
                let mut c1 = a1[t];
                c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), c0);
                c1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), c1);
                c0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), c0);
                c1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), c1);
                a0[t] = c0;
                a1[t] = c1;
            }
        }
        for t in 0..m {
            let s = _mm256_add_ps(a0[t], a1[t]);
            let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            let h = _mm_add_ss(h, _mm_shuffle_ps::<0x55>(h, h));
            *out.add(t * stride + (r - r0)) = _mm_cvtss_f32(h);
        }
    }
}

/// Q5_1 のバッチ融合カーネル (旧実装 / 参照用)。[`gemv_q5_1_avx2`] と**同じレーン累積順**。
///
/// k ブロック版 ([`gemm_q5_1_avx2`]) のビット一致テストとマイクロベンチの
/// 「変更前」としてのみ使う (`#[cfg(test)]`)。
///
/// 5 ビットの展開 (`qh` + `qs` → 32 要素) は行に依らないのでブロックごとに 1 回だけ。
/// 最小値項 `Σ m*x` は `sum(x[32])` をトークンごとに先に作っておく (1 行版と同じ)。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ (Q5_1 のブロックは 32 要素 = 24 バイト)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)] // ビット一致の参照実装 (旧カーネル)。テストからのみ呼ぶ。
unsafe fn gemm_q5_1_avx2_ref(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 24; // d(2) + m(2) + qh(4) + qs(16)
    let nb = n_in / 32;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();

    // ブロック位置ごとの `sum(x[32])` (1 行版と同じ昇順の和)。トークンごとに違う。
    let mut gsums = vec![0f32; m * nb];
    for t in 0..m {
        for b in 0..nb {
            let mut acc = 0f32;
            for j in 0..32 {
                acc += *xp.add(t * n_in + b * 32 + j);
            }
            gsums[t * nb + b] = acc;
        }
    }

    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];
    let mut a2 = vec![_mm256_setzero_ps(); m];
    let mut a3 = vec![_mm256_setzero_ps(); m];
    let mut macc = vec![0f32; m];
    let mut q = [0f32; 32];

    for r in r0..r1 {
        for t in 0..m {
            a0[t] = _mm256_setzero_ps();
            a1[t] = _mm256_setzero_ps();
            a2[t] = _mm256_setzero_ps();
            a3[t] = _mm256_setzero_ps();
            macc[t] = 0f32;
        }
        let row = bp.add(r * rb);
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let mv = half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16)).to_f32();
            let qh = std::ptr::read_unaligned(p.add(4) as *const u32);
            let qs = p.add(8);
            for j in 0..16 {
                let byte = *qs.add(j);
                let xh0 = (((qh >> j) << 4) & 0x10) as u8 as i32;
                let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                q[j] = (((byte & 0x0f) as i32) | xh0) as f32;
                q[j + 16] = (((byte >> 4) as i32) | xh1) as f32;
            }
            let dv = _mm256_set1_ps(d);
            let qp = q.as_ptr();
            // ブロックのデコード (行に依らない) は 1 回だけ。
            let w0 = _mm256_mul_ps(_mm256_loadu_ps(qp), dv);
            let w1 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(8)), dv);
            let w2 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(16)), dv);
            let w3 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(24)), dv);
            for t in 0..m {
                let xb = xp.add(t * n_in + b * 32);
                let mut c0 = a0[t];
                let mut c1 = a1[t];
                let mut c2 = a2[t];
                let mut c3 = a3[t];
                c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), c0);
                c1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), c1);
                c2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), c2);
                c3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), c3);
                a0[t] = c0;
                a1[t] = c1;
                a2[t] = c2;
                a3[t] = c3;
                macc[t] += mv * gsums[t * nb + b];
            }
        }
        for t in 0..m {
            let s01 = _mm256_add_ps(a0[t], a1[t]);
            let s23 = _mm256_add_ps(a2[t], a3[t]);
            let s = _mm256_add_ps(s01, s23);
            let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            let h = _mm_add_ss(h, _mm_shuffle_ps::<0x55>(h, h));
            *out.add(t * stride + (r - r0)) = _mm_cvtss_f32(h) + macc[t];
        }
    }
}

/// Q4_K のバッチ融合カーネル (旧実装 / 参照用)。[`gemv_q4k_avx2`] と**同じレーン累積順**。
///
/// k ブロック版 ([`gemm_q4k_avx2`]) のビット一致テストとマイクロベンチの
/// 「変更前」としてのみ使う (`#[cfg(test)]`)。
///
/// 1 行版は 256 要素ブロックごとに nibble を f32 へ開き直すが、その値
/// (`w = nib * d*sc`) は行に依らないので、ブロックごとに 1 回だけ作って m トークンで
/// 共有する。累積は 8 レーン 2 本をブロック内でリセットし、ブロックごとに
/// `hsum8(acc0+acc1) - minsum` を `total` へ足す (1 行版と同じ順序)。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて Q4_K は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)] // ビット一致の参照実装 (旧カーネル)。テストからのみ呼ぶ。
unsafe fn gemm_q4k_avx2_ref(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 144; // Q4_K 1 ブロック = 256 要素

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();

    /// 8 レーンの水平和 ([`gemv_q4k_avx2`] の `hsum8` と同じ順序)。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    // 32 要素グループごとの `sum(x)` (最小値項 Σ m*x 用)。1 行版と同じ昇順の和。
    let ng32 = n_in / 32;
    let mut gsums = vec![0f32; m * ng32];
    for t in 0..m {
        for g in 0..ng32 {
            let mut acc = 0f32;
            for j in 0..32 {
                acc += *xp.add(t * n_in + g * 32 + j);
            }
            gsums[t * ng32 + g] = acc;
        }
    }

    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];
    let mut minsum = vec![0f32; m];
    let mut total = vec![0f32; m];

    for r in r0..r1 {
        for t in 0..m {
            total[t] = 0f32;
        }
        let row = bp.add(r * rb);
        for b in 0..nb {
            let blk = std::slice::from_raw_parts(row.add(b * BLK), BLK);
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let sc = &blk[4..16];
            let qrow = row.add(b * BLK + 16);
            for t in 0..m {
                a0[t] = _mm256_setzero_ps();
                a1[t] = _mm256_setzero_ps();
                minsum[t] = 0f32;
            }
            for j in 0..4usize {
                let (s0, m0) = scale_min_k4(2 * j, sc);
                let (s1, m1) = scale_min_k4(2 * j + 1, sc);
                let dv0 = _mm256_set1_ps(d * s0 as f32);
                let dv1 = _mm256_set1_ps(d * s1 as f32);
                let qv = _mm256_loadu_si256(qrow.add(j * 32) as *const __m256i);
                let lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x0f));
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), _mm256_set1_epi8(0x0f));
                // ブロックのデコード (行に依らない) は 1 回だけ。
                let lol = _mm256_castsi256_si128(lo);
                let loh = _mm256_extracti128_si256::<1>(lo);
                let hil = _mm256_castsi256_si128(hi);
                let hih = _mm256_extracti128_si256::<1>(hi);
                let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lol)), dv0);
                let w1 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lol))),
                    dv0,
                );
                let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(loh)), dv0);
                let w3 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(loh))),
                    dv0,
                );
                let w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hil)), dv1);
                let w5 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hil))),
                    dv1,
                );
                let w6 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hih)), dv1);
                let w7 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hih))),
                    dv1,
                );
                let g = b * 8 + j * 2; // 32 要素グループの添字 (x 側)
                for t in 0..m {
                    let xb = xp.add(t * n_in + b * 256 + j * 64);
                    let mut c0 = a0[t];
                    let mut c1 = a1[t];
                    c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), c0);
                    c0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), c0);
                    c0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), c0);
                    c0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), c0);
                    c1 = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xb.add(32)), c1);
                    c1 = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xb.add(40)), c1);
                    c1 = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xb.add(48)), c1);
                    c1 = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xb.add(56)), c1);
                    a0[t] = c0;
                    a1[t] = c1;
                    minsum[t] += dmin * m0 as f32 * *gsums.get_unchecked(t * ng32 + g);
                    minsum[t] += dmin * m1 as f32 * *gsums.get_unchecked(t * ng32 + g + 1);
                }
            }
            for t in 0..m {
                total[t] += hsum8(_mm256_add_ps(a0[t], a1[t])) - minsum[t];
            }
        }
        for t in 0..m {
            *out.add(t * stride + (r - r0)) = total[t];
        }
    }
}

/// x の k チャンクを L1 に保つための目標バイト数。
///
/// L1D は 32 KB (Zen4 / Ice Lake)。重みのストリーム (行 × KB ブロック) と
/// 累積バッファに半分を残し、x には 16 KB を割り当てる。
const GEMM_X_L1_BUDGET: usize = 16 * 1024;

/// 1 つの k チャンクに含めるブロック数を、x が L1 に収まる範囲で選ぶ。
///
/// x の 1 ブロックぶんは `blk_elems * 4 * m` バイト (m トークンぶん)。
/// これが [`GEMM_X_L1_BUDGET`] に収まる本数を `1..=cap` に丸める。
/// - Q4_K (256 要素) / m = 15: 15,360 B/ブロック → 1 ブロック (x は 15 KB)
/// - Q5_1 (32 要素) / m = 15: 1,920 B/ブロック → 8 ブロック (x は 15 KB)
/// - m = 1 なら cap まで広げる (x は小さいのでチャンクを跨ぐ回数だけが増える)。
///
/// m > 15 では 1 ブロックでも予算を超えるので 1 に張り付く。その場合 x は L2 に
/// 落ちるが、それでも「行ごとに x 全体を引き直す」現行より L2 の再読みが
/// 行数ぶん減る。
#[inline]
fn gemm_k_blocks(blk_elems: usize, m: usize, cap: usize) -> usize {
    let per_block = blk_elems * 4 * m.max(1);
    (GEMM_X_L1_BUDGET / per_block).clamp(1, cap)
}

/// Q4_K のバッチ融合カーネル (k ブロック版)。[`gemm_q4k_avx2_ref`] と**ビット一致**。
///
/// ループ順は `k チャンク → 行 → ブロック → トークン`。行ループの内側で
/// x のチャンク部分 (m × KB × 256 × 4 バイト) を使い回すので、行ごとに x 全体
/// (m × n_in × 4 バイト = m=15 で 150 KB) を L2 から引き直さずに済む。
/// KB は [`gemm_k_blocks`] が L1 32 KB に収まる値として選ぶ。
///
/// 数値: (行, トークン) ごとの累計 `total` を k チャンクを跨いで持ち、
/// ブロック昇順に `hsum8(a0+a1) - minsum` を足す。チャンク内のブロック順も
/// 昇順なので、加算順は現行と同一 (ブロックを跨いだ部分和は作らない)。
/// `w0..w7` のレーン割り当て・`minsum` の加算順・`hsum8` の畳み方も変えていない。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて Q4_K は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q4k_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 144; // Q4_K 1 ブロック = 256 要素
    const KB_MAX: usize = 4;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }

    /// 8 レーンの水平和 ([`gemm_q4k_avx2_ref`] の `hsum8` と同じ順序)。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    // 32 要素グループごとの `sum(x)` (最小値項 Σ m*x 用)。1 行版と同じ昇順の和。
    let ng32 = n_in / 32;
    let mut gsums = vec![0f32; m * ng32];
    for t in 0..m {
        for g in 0..ng32 {
            let mut acc = 0f32;
            for j in 0..32 {
                acc += *xp.add(t * n_in + g * 32 + j);
            }
            gsums[t * ng32 + g] = acc;
        }
    }

    // (行, トークン) ごとの累計。k チャンクを跨いでブロック昇順の和を保つ。
    let mut total = vec![0f32; rows * m];
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];
    let mut minsum = vec![0f32; m];

    let kb = gemm_k_blocks(256, m, KB_MAX);
    let mut b0 = 0usize;
    while b0 < nb {
        let b1 = (b0 + kb).min(nb);
        for r in r0..r1 {
            let row = bp.add(r * rb);
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for b in b0..b1 {
                let blk = std::slice::from_raw_parts(row.add(b * BLK), BLK);
                let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let sc = &blk[4..16];
                let qrow = row.add(b * BLK + 16);
                for t in 0..m {
                    a0[t] = _mm256_setzero_ps();
                    a1[t] = _mm256_setzero_ps();
                    minsum[t] = 0f32;
                }
                for j in 0..4usize {
                    let (s0, m0) = scale_min_k4(2 * j, sc);
                    let (s1, m1) = scale_min_k4(2 * j + 1, sc);
                    let dv0 = _mm256_set1_ps(d * s0 as f32);
                    let dv1 = _mm256_set1_ps(d * s1 as f32);
                    let qv = _mm256_loadu_si256(qrow.add(j * 32) as *const __m256i);
                    let lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x0f));
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), _mm256_set1_epi8(0x0f));
                    // ブロックのデコード (行に依らない) は 1 回だけ。
                    let lol = _mm256_castsi256_si128(lo);
                    let loh = _mm256_extracti128_si256::<1>(lo);
                    let hil = _mm256_castsi256_si128(hi);
                    let hih = _mm256_extracti128_si256::<1>(hi);
                    let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lol)), dv0);
                    let w1 = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lol))),
                        dv0,
                    );
                    let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(loh)), dv0);
                    let w3 = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(loh))),
                        dv0,
                    );
                    let w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hil)), dv1);
                    let w5 = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hil))),
                        dv1,
                    );
                    let w6 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hih)), dv1);
                    let w7 = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hih))),
                        dv1,
                    );
                    let g = b * 8 + j * 2; // 32 要素グループの添字 (x 側)
                    for t in 0..m {
                        let xb = xp.add(t * n_in + b * 256 + j * 64);
                        let mut c0 = a0[t];
                        let mut c1 = a1[t];
                        c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), c0);
                        c0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), c0);
                        c0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), c0);
                        c0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), c0);
                        c1 = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xb.add(32)), c1);
                        c1 = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xb.add(40)), c1);
                        c1 = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xb.add(48)), c1);
                        c1 = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xb.add(56)), c1);
                        a0[t] = c0;
                        a1[t] = c1;
                        minsum[t] += dmin * m0 as f32 * *gsums.get_unchecked(t * ng32 + g);
                        minsum[t] += dmin * m1 as f32 * *gsums.get_unchecked(t * ng32 + g + 1);
                    }
                }
                for t in 0..m {
                    *tot.add(t) += hsum8(_mm256_add_ps(a0[t], a1[t])) - minsum[t];
                }
            }
        }
        b0 = b1;
    }
    for t in 0..m {
        let base = t * stride;
        for ri in 0..rows {
            *out.add(base + ri) = *total.get_unchecked(ri * m + t);
        }
    }
}

/// Q5_K のバッチ融合カーネル (k ブロック版)。[`gemv_q5k_avx2`] (1 行版の融合カーネル) と
/// **ビット一致**。
///
/// ループ順・累計の持ち方は [`gemm_q4k_avx2`] と同じ (`k チャンク → 行 → ブロック
/// → トークン`、(行, トークン) ごとの `total` をチャンクを跨いでブロック昇順に足す)。
/// Q4_K との違いは重みの 5 ビット目だけ: 64 要素グループ `J` の low 面は `qh[l]` の
/// bit `2J`、high 面は bit `2J+1` を nibble に足す (`q5 = nibble | hb << 4`)。
/// この合成は整数演算なので丸めが発生せず、1 行版 ([`gemv_q5k_avx2`] の
/// `q5k_group`) と 1 命令も違わない。`minsum` も 1 行版と同じ
/// `dmin * m * Σx` (32 要素グループ和、昇順) で、加算順も同じ。
///
/// 数値: (行, トークン) ごとの累計 `total` を k チャンクを跨いで持ち、ブロック昇順に
/// `hsum8(a0+a1) - minsum` を足す。チャンク内のブロック順も昇順なので、加算順は
/// 1 行版と同一 (ブロックを跨いだ部分和は作らない)。`w0..w7` のレーン割り当てと
/// `hsum8` の畳み方も 1 行版 (`fma32`) と同じ。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて Q5_K は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q5k_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 176; // d(2) + dmin(2) + scales[12] + qh[32] + qs[128]
    const KB_MAX: usize = 4;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }

    /// 8 レーンの水平和 ([`gemv_q5k_avx2`] の `hsum8` と同じ順序)。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// 64 要素グループ `J` の 2 面 (low / high) を 5 ビット目付きで作る。
    /// 5 ビット目は `qh[l]` の bit `2J` (low 面) / `2J+1` (high 面)
    /// ([`gemv_q5k_avx2`] の `q5k_group` のデコード部分と 1 命令ずつ同じ)。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q5k_decode2<const J: usize>(qrow: *const u8, qhv: __m256i) -> (__m256i, __m256i) {
        let qv = _mm256_loadu_si256(qrow.add(J * 32) as *const __m256i);
        let lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x0f));
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), _mm256_set1_epi8(0x0f));
        let hbl = match J {
            0 => _mm256_and_si256(qhv, _mm256_set1_epi8(1)),
            1 => _mm256_and_si256(_mm256_srli_epi16::<2>(qhv), _mm256_set1_epi8(1)),
            2 => _mm256_and_si256(_mm256_srli_epi16::<4>(qhv), _mm256_set1_epi8(1)),
            _ => _mm256_and_si256(_mm256_srli_epi16::<6>(qhv), _mm256_set1_epi8(1)),
        };
        let hbh = match J {
            0 => _mm256_and_si256(_mm256_srli_epi16::<1>(qhv), _mm256_set1_epi8(1)),
            1 => _mm256_and_si256(_mm256_srli_epi16::<3>(qhv), _mm256_set1_epi8(1)),
            2 => _mm256_and_si256(_mm256_srli_epi16::<5>(qhv), _mm256_set1_epi8(1)),
            _ => _mm256_and_si256(_mm256_srli_epi16::<7>(qhv), _mm256_set1_epi8(1)),
        };
        // q5 = nibble | hb << 4 (0..31)。hb は 1bit なので <<4 が隣バイトに漏れない。
        let q5l = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(hbl));
        let q5h = _mm256_or_si256(hi, _mm256_slli_epi16::<4>(hbh));
        (q5l, q5h)
    }

    // 32 要素グループごとの `sum(x)` (最小値項 Σ m*x 用)。1 行版と同じ昇順の和。
    let ng32 = n_in / 32;
    let mut gsums = vec![0f32; m * ng32];
    for t in 0..m {
        for g in 0..ng32 {
            let mut acc = 0f32;
            for j in 0..32 {
                acc += *xp.add(t * n_in + g * 32 + j);
            }
            gsums[t * ng32 + g] = acc;
        }
    }

    // (行, トークン) ごとの累計。k チャンクを跨いでブロック昇順の和を保つ。
    let mut total = vec![0f32; rows * m];
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];
    let mut minsum = vec![0f32; m];

    let kb = gemm_k_blocks(256, m, KB_MAX);
    let mut b0 = 0usize;
    while b0 < nb {
        let b1 = (b0 + kb).min(nb);
        for r in r0..r1 {
            let row = bp.add(r * rb);
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for b in b0..b1 {
                let blk = std::slice::from_raw_parts(row.add(b * BLK), BLK);
                let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let sc = &blk[4..16];
                let qhrow = blk.as_ptr().add(16);
                let qrow = blk.as_ptr().add(48);
                // qh 32 B は 4 グループで共有 (グループ j は bit 2j / 2j+1 を使う)。
                let qhv = _mm256_loadu_si256(qhrow as *const __m256i);
                for t in 0..m {
                    a0[t] = _mm256_setzero_ps();
                    a1[t] = _mm256_setzero_ps();
                    minsum[t] = 0f32;
                }
                // グループ j の 5 ビット目のシフト量 (2j / 2j+1) は定数でないと
                // SIMD シフトにならないので、4 通りをマクロで明示する
                // (1 行版の `q5k_step!` と同じ形)。
                macro_rules! q5k_step {
                    ($j:literal) => {{
                        let (s0, m0) = scale_min_k4(2 * $j, sc);
                        let (s1, m1) = scale_min_k4(2 * $j + 1, sc);
                        let dv0 = _mm256_set1_ps(d * s0 as f32);
                        let dv1 = _mm256_set1_ps(d * s1 as f32);
                        // ブロックのデコード (行に依らない) は 1 回だけ。
                        let (q5l, q5h) = q5k_decode2::<$j>(qrow, qhv);
                        let lol = _mm256_castsi256_si128(q5l);
                        let loh = _mm256_extracti128_si256::<1>(q5l);
                        let hil = _mm256_castsi256_si128(q5h);
                        let hih = _mm256_extracti128_si256::<1>(q5h);
                        let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lol)), dv0);
                        let w1 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lol))),
                            dv0,
                        );
                        let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(loh)), dv0);
                        let w3 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(loh))),
                            dv0,
                        );
                        let w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hil)), dv1);
                        let w5 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hil))),
                            dv1,
                        );
                        let w6 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hih)), dv1);
                        let w7 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hih))),
                            dv1,
                        );
                        let g = b * 8 + 2 * $j; // 32 要素グループの添字 (x 側)
                        for t in 0..m {
                            let xb = xp.add(t * n_in + b * 256 + 64 * $j);
                            let mut c0 = a0[t];
                            let mut c1 = a1[t];
                            c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), c0);
                            c0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), c0);
                            c0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), c0);
                            c0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), c0);
                            c1 = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xb.add(32)), c1);
                            c1 = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xb.add(40)), c1);
                            c1 = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xb.add(48)), c1);
                            c1 = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xb.add(56)), c1);
                            a0[t] = c0;
                            a1[t] = c1;
                            minsum[t] += dmin * m0 as f32 * *gsums.get_unchecked(t * ng32 + g);
                            minsum[t] += dmin * m1 as f32 * *gsums.get_unchecked(t * ng32 + g + 1);
                        }
                    }};
                }
                q5k_step!(0);
                q5k_step!(1);
                q5k_step!(2);
                q5k_step!(3);
                for t in 0..m {
                    *tot.add(t) += hsum8(_mm256_add_ps(a0[t], a1[t])) - minsum[t];
                }
            }
        }
        b0 = b1;
    }
    for t in 0..m {
        let base = t * stride;
        for ri in 0..rows {
            *out.add(base + ri) = *total.get_unchecked(ri * m + t);
        }
    }
}

/// Q5_K バッチの参照実装 (テスト専用)。1 行版の融合カーネル ([`gemv_q5k_avx2`]) を
/// (トークン, 行) ごとに呼ぶ形で、P93 契約 (バッチ ≡ 1 行版の m 回) の基準にする。
///
/// # Safety
///
/// [`gemm_q4k_avx2`] と同じ。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn gemm_q5k_avx2_ref(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    const BLK: usize = 176;
    let rb = (n_in / 256) * BLK;
    let nrows = r1 - r0;
    let mut row = vec![0f32; nrows];
    for t in 0..m {
        gemv_q5k_avx2(
            &blocks[r0 * rb..r1 * rb],
            n_in,
            nrows,
            &xs[t * n_in..(t + 1) * n_in],
            &mut row,
        );
        for (ri, v) in row.iter().enumerate() {
            *out.add(t * stride + ri) = *v;
        }
    }
}

/// IQ4_XS のバッチ融合カーネル (k ブロック版、task 97)。
///
/// ループ順・累計の持ち方は [`gemm_q4k_avx2`] と同じ (`k チャンク → 行 → ブロック →
/// トークン`、(行, トークン) ごとの `total` をチャンクを跨いでブロック昇順に足す)。
/// Q4_K と違い最小値項は無い (IQ4_XS は `d*(ls-32)*kv` だけで、`dmin*Σx` を持たない)。
///
/// dequant は 1 行版 ([`gemv_iq4xs_avx2`]) と同じ [`iq4xs_subblock_w`] を使い、
/// kquant 参照と `to_bits()` 一致する (`d*(ls-32)` をスカラー積、`kv*dl` をベクトル積
/// に分ける規約。1 ブロックのスケール読みは行に依るので行ループの内側で 1 回)。
///
/// 数値: ブロックごとに `q8_hadd(a0, a1)` を f32 の `total` に足すので、1 レーンの
/// 部分和は 32 項 (Q4_K バッチと同じ粒度)。1 行版 ([`gemv_iq4xs_avx2`]) はベクタ累積
/// を行全体で回して最後に 1 回畳むため、**累積順が違いビット一致しない**
/// (相対 1e-6 程度。Q2_0 融合と同じ立場。精度の契約は f64 真値誤差が classic 以下)。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて IQ4_XS は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq4xs_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 136; // IQ4_XS 1 ブロック = 256 要素
    const SUB: usize = 8; // 1 ブロック = 32 要素 x 8
    const KB_MAX: usize = 4;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }
    let t16 = _mm_loadu_si128(crate::kquant::kvalues_iq4nl().as_ptr() as *const __m128i);

    // (行, トークン) ごとの累計。k チャンクを跨いでブロック昇順の和を保つ。
    let mut total = vec![0f32; rows * m];
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];

    let kb = gemm_k_blocks(256, m, KB_MAX);
    let mut b0 = 0usize;
    while b0 < nb {
        let b1 = (b0 + kb).min(nb);
        for r in r0..r1 {
            let row = bp.add(r * rb);
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for b in b0..b1 {
                let p = row.add(b * BLK);
                let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
                let sh = std::ptr::read_unaligned(p.add(2) as *const u16);
                for t in 0..m {
                    a0[t] = _mm256_setzero_ps();
                    a1[t] = _mm256_setzero_ps();
                }
                for ib in 0..SUB {
                    // ブロックのデコード (行に依る) は 1 ブロック 1 回、トークンで共有。
                    let w = iq4xs_subblock_w(p, ib, sh, d, t16);
                    let xoff = b * 256 + ib * 32;
                    for t in 0..m {
                        let xo = xp.add(t * n_in + xoff);
                        a0[t] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1[t]);
                        a0[t] = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1[t]);
                    }
                }
                for t in 0..m {
                    *tot.add(t) += q8_hadd(a0[t], a1[t]);
                }
            }
        }
        b0 = b1;
    }
    for t in 0..m {
        let base = t * stride;
        for ri in 0..rows {
            *out.add(base + ri) = *total.get_unchecked(ri * m + t);
        }
    }
}

/// IQ3_S の 32 要素サブブロック `ib` (0..8) の重みベクトル 4 本を作る。
///
/// kquant 参照 ([`crate::kquant`] の `GgmlType::IQ3S` 分岐) と `to_bits()` 一致:
/// - `db = d * (1 + 2*スケール nibble)` をスカラーで 1 回 (参照と同じ式)。
/// - 格子値は `IQ3S_GRID` エントリの下位 4 バイト (LE) を i8 x4 として開き、
///   `cvtepi8 -> f32` (正確)。乗算は参照と同じ `(db * g) * s` の値になる
///   (符号ビット XOR は ±1 倍と同じ値。db > 0 なので db*g の ±0 は +0 のみで
///   XOR との差は出ない)。
/// - 符号バイトのレーン割り当てはレーン 0..4 が bit 0..4、レーン 4..8 が bit 4..8
///   ([`iq_sign_i8`] と同じ。KMASK_IQ2XS = [1,2,4,8,16,32,64,128])。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn iq3s_subblock_w(p: *const u8, ib: usize, d: f32) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;

    // d(2) + qs[64] + qh[8] + signs[32] + scales[4]
    let sc = *p.add(106 + ib / 2);
    let nib = if ib % 2 == 0 { sc & 0xf } else { sc >> 4 };
    let dbv = _mm256_set1_ps(d * (1.0f32 + 2.0f32 * nib as f32));
    let qh = *p.add(66 + ib) as usize;
    let qs = p.add(2 + ib * 8);
    let mut out = [_mm256_setzero_ps(); 4];
    for l in 0..4usize {
        let i1 = (*qs.add(2 * l) as usize) | ((qh << (8 - 2 * l)) & 256);
        let i2 = (*qs.add(2 * l + 1) as usize) | ((qh << (7 - 2 * l)) & 256);
        // 格子エントリ (u64) の下位 4 バイトに i8 x4 が入る (kquant 参照の
        // to_le_bytes()[0..4] と同じ。LE なので u32 ロードでそのまま取れる)。
        let g1 = crate::kquant_tables::IQ3S_GRID[i1] as u32;
        let g2 = crate::kquant_tables::IQ3S_GRID[i2] as u32;
        let pair = _mm_unpacklo_epi32(
            _mm_cvtsi32_si128(g1 as i32),
            _mm_cvtsi32_si128(g2 as i32),
        );
        let signed = iq_sign_i8(pair, *p.add(74 + ib * 4 + l) as i32);
        out[l] = _mm256_mul_ps(signed, dbv);
    }
    out
}

/// IQ3_S (256 要素 / 110 B ブロック) のバッチ融合カーネル (k ブロック版、task 97)。
///
/// ループ順・累計の持ち方は [`gemm_iq4xs_avx2`] と同じ (`k チャンク → 行 → ブロック →
/// トークン`、(行, トークン) ごとの `total` をブロック昇順で足す)。dequant は
/// [`iq3s_subblock_w`] で kquant 参照と `to_bits()` 一致。
///
/// decode (m=1) は task 117 で専用の 1 行融合カーネル [`gemv_iq3s_avx2`] が
/// ある (累積は行全体を 2 本のアキュムレータで回すので、このバッチ版の m=1 とは
/// ビット一致しない)。`DENNO_IQ3S_FAST=0` は decode も prefill も classic へ戻す。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて IQ3_S は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq3s_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 110; // IQ3_S 1 ブロック = 256 要素
    const SUB: usize = 8; // 1 ブロック = 32 要素 x 8
    const KB_MAX: usize = 4;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }

    let mut total = vec![0f32; rows * m];
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];

    let kb = gemm_k_blocks(256, m, KB_MAX);
    let mut b0 = 0usize;
    while b0 < nb {
        let b1 = (b0 + kb).min(nb);
        for r in r0..r1 {
            let row = bp.add(r * rb);
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for b in b0..b1 {
                let p = row.add(b * BLK);
                let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
                for t in 0..m {
                    a0[t] = _mm256_setzero_ps();
                    a1[t] = _mm256_setzero_ps();
                }
                for ib in 0..SUB {
                    let w = iq3s_subblock_w(p, ib, d);
                    let xoff = b * 256 + ib * 32;
                    for t in 0..m {
                        let xo = xp.add(t * n_in + xoff);
                        a0[t] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1[t]);
                        a0[t] = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1[t]);
                    }
                }
                for t in 0..m {
                    *tot.add(t) += q8_hadd(a0[t], a1[t]);
                }
            }
        }
        b0 = b1;
    }
    for t in 0..m {
        let base = t * stride;
        for ri in 0..rows {
            *out.add(base + ri) = *total.get_unchecked(ri * m + t);
        }
    }
}

/// IQ3_S (256 要素 / 110 B ブロック) の 1 トークン融合 GEMV (task 117)。
///
/// dequant は prefill バッチ ([`gemm_iq3s_avx2`]) と同じ [`iq3s_subblock_w`]
/// (kquant 参照と `to_bits()` 一致)。累積は [`gemv_iq`] と同じ構成:
/// 副ブロック内の 4 ベクトルを `w[0]/w[2] -> a0`、`w[1]/w[3] -> a1` の 2 本の
/// アキュムレータに行の先頭から末尾まで FMA し、最後に 1 回だけ横加算する
/// (足す順序は [`hsum256`] と同じ `a0+a1 -> 下位 128 + 上位 128 -> movehl ->
/// shuffle 0x55`)。
///
/// classic スカラー (dequant + [`dot_seq`]) とは累積順・積の丸め (FMA) が違い
/// **ビット一致しない** (相対 1e-5 程度。gemv_iq / IQ4_NL m1 と同じ立場)。
/// 行チャンクで分割しても各行は独立なので値は変わらない。
/// プリフェッチは付けない (マイクロベンチで有利が出なかったため。task 117)。
///
/// # Safety
///
/// [`gemv_iq4xs_avx2`] と同じ。加えて IQ3_S は `n_in % 256 == 0` が
/// [`row_bytes`] で保証される (呼び出し側 [`expert_gemv_inner`] は
/// [`check_gemv_args`] を先に通す)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_iq3s_avx2(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    const BLK: usize = 110; // d(2) + qs[64] + qh[8] + signs[32] + scales[4]
    const SUB: usize = 8; // 1 ブロック = 32 要素 x 8
    let nb = n_in / 256;
    let rb = nb * BLK;
    let xp = x.as_ptr();
    let bp = blocks.as_ptr();

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let xb = xp.add(b * 256);
            for ib in 0..SUB {
                let w = iq3s_subblock_w(p, ib, d);
                let xo = xb.add(ib * 32);
                a0 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0);
                a1 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1);
                a0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0);
                a1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1);
            }
        }
        out[r] = q8_hadd(a0, a1);
    }
}

/// IQ2_S の 32 要素サブブロック `ib` (0..8) の重みベクトル 4 本を作る。
///
/// kquant 参照 ([`crate::kquant`] の `GgmlType::IQ2S` 分岐) と `to_bits()` 一致:
/// - `db = d * (0.5 + スケール nibble) * 0.25` をスカラーで 1 回 (参照と同じ式の順)。
///   下位 nibble がグループ l=0,1、上位が l=2,3。
/// - 格子値は `IQ2S_GRID` エントリ (u64, 10 ビット index) の 8 バイト (LE) を
///   **ゼロ拡張**で f32 へ開く (参照の `grid[j] as f32` = u8 → f32 と同じ。表の
///   全バイトは 0x80 未満なので [`iq_sign_i8`] の cvtepi8 とも一致する)。
/// - 符号バイト (`signs = qs の後半 32 バイト`) はレーン j ↔ bit j
///   ([`iq_sign_i8`] と同じ約束。KMASK_IQ2XS = [1,2,4,8,16,32,64,128])。
///   参照の `(db * g) * sgn` と `(±g) * db` は ±1 倍が exact なので to_bits 一致。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn iq2s_subblock_w(p: *const u8, ib: usize, d: f32) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;

    // d(2) + qs[64] (前半 32 = 格子 index、後半 32 = signs) + qh[8] + scales[8]
    let sc = *p.add(74 + ib);
    let db_lo = d * (0.5f32 + (sc & 0xf) as f32) * 0.25f32;
    let db_hi = d * (0.5f32 + (sc >> 4) as f32) * 0.25f32;
    let qh = *p.add(66 + ib) as usize;
    let qs = p.add(2 + ib * 4);
    let signs = p.add(34 + ib * 4);
    let mut out = [_mm256_setzero_ps(); 4];
    for l in 0..4usize {
        let idx = (*qs.add(l) as usize) | ((qh << (8 - 2 * l)) & 0x300);
        // 格子エントリ (u64) の 8 バイト (LE) をそのまま u32 x2 で取れる。
        let g = crate::kquant::iq2s_grid().as_ptr().add(idx).read_unaligned();
        let pair = _mm_unpacklo_epi32(
            _mm_cvtsi32_si128(g as u32 as i32),
            _mm_cvtsi32_si128((g >> 32) as u32 as i32),
        );
        // 参照は u8 → f32 (ゼロ拡張)。
        let v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(pair));
        let sg = *signs.add(l) as i32;
        let hit = _mm256_and_si256(
            _mm256_set1_epi32(sg),
            _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
        );
        let pos = _mm256_cmpeq_epi32(hit, _mm256_setzero_si256());
        let neg = _mm256_andnot_si256(pos, _mm256_set1_epi32(i32::MIN));
        let signed = _mm256_xor_ps(v, _mm256_castsi256_ps(neg));
        out[l] = _mm256_mul_ps(signed, _mm256_set1_ps(if l < 2 { db_lo } else { db_hi }));
    }
    out
}

/// IQ3_XXS の 32 要素サブブロック `ib` (0..8) の重みベクトル 4 本を作る。
///
/// kquant 参照 ([`crate::kquant`] の `GgmlType::IQ3Xxs` 分岐) と `to_bits()` 一致:
/// - `aux32 = scales_and_signs[ib*4..]` (LE u32) の上位 4 ビットがスケール。
///   `db = d * (0.5 + スケール) * 0.5` をスカラーで 1 回 (参照と同じ式の順)。
/// - 符号は `KSIGNS_IQ2XS[(aux32 >> 7l) & 127]` の 8 ビット (レーン j ↔ bit j)。
/// - 格子値は `IQ3XXS_GRID` (u32, 256 entry) 2 本の 4 バイト (LE) を
///   **ゼロ拡張**で f32 へ開く (参照の `g[j] as f32` = u8 → f32 と同じ)。
///   乗算は参照と同じ `(db * g) * s` の値になる (±1 倍が exact)。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn iq3xxs_subblock_w(p: *const u8, ib: usize, d: f32) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;

    // d(2) + qs[96] (最後の 32 バイト = scales_and_signs)
    let aux32 = std::ptr::read_unaligned(p.add(66 + ib * 4) as *const u32);
    let db = d * (0.5f32 + ((aux32 >> 28) as f32)) * 0.5f32;
    let dbv = _mm256_set1_ps(db);
    let qs = p.add(2 + ib * 8);
    let ksigns = crate::kquant::ksigns_iq2xs().as_ptr();
    let grid = crate::kquant::iq3xxs_grid().as_ptr();
    let mut out = [_mm256_setzero_ps(); 4];
    for l in 0..4usize {
        let sg = *ksigns.add(((aux32 >> (7 * l)) & 127) as usize) as i32;
        let g1 = *grid.add(*qs.add(2 * l) as usize);
        let g2 = *grid.add(*qs.add(2 * l + 1) as usize);
        let pair = _mm_unpacklo_epi32(_mm_cvtsi32_si128(g1 as i32), _mm_cvtsi32_si128(g2 as i32));
        let v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(pair));
        let hit = _mm256_and_si256(
            _mm256_set1_epi32(sg),
            _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128),
        );
        let pos = _mm256_cmpeq_epi32(hit, _mm256_setzero_si256());
        let neg = _mm256_andnot_si256(pos, _mm256_set1_epi32(i32::MIN));
        out[l] = _mm256_mul_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(neg)), dbv);
    }
    out
}

/// IQ2_S (256 要素 / 82 B ブロック) のバッチ融合カーネル (k ブロック版、task 99)。
///
/// ループ順・累計の持ち方は [`gemm_iq3s_avx2`] と同じ (`k チャンク → 行 → ブロック →
/// トークン`、(行, トークン) ごとの `total` をブロック昇順で足す)。dequant は
/// [`iq2s_subblock_w`] で kquant 参照と `to_bits()` 一致。
///
/// P80 以降、IQ2_S の prefill バッチは [`gemm_iq`] 系 (v1 / v2 / z) に入っていた。
/// このカーネルは累計を「ブロックごとに `q8_hadd`」へ変えるので **v1 系とは
/// ビット一致しない** (相対 1e-6 程度、R1。精度の契約は f64 真値誤差が classic
/// 以下)。この経路は **既定 off** ([`iq2s_fast_enabled`])。`DENNO_IQ2S_FAST=1` で
/// 有効化し、外せば従来の gemv_iq 経路に戻る (v1 / v2 / z はどれも
/// 同じ値を出すので戻り先の値は 1 つ)。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて IQ2_S は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq2s_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 82; // IQ2_S 1 ブロック = 256 要素
    const SUB: usize = 8; // 1 ブロック = 32 要素 x 8
    const KB_MAX: usize = 4;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }

    let mut total = vec![0f32; rows * m];
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];

    let kb = gemm_k_blocks(256, m, KB_MAX);
    let mut b0 = 0usize;
    while b0 < nb {
        let b1 = (b0 + kb).min(nb);
        for r in r0..r1 {
            let row = bp.add(r * rb);
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for b in b0..b1 {
                let p = row.add(b * BLK);
                let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
                for t in 0..m {
                    a0[t] = _mm256_setzero_ps();
                    a1[t] = _mm256_setzero_ps();
                }
                for ib in 0..SUB {
                    let w = iq2s_subblock_w(p, ib, d);
                    let xoff = b * 256 + ib * 32;
                    for t in 0..m {
                        let xo = xp.add(t * n_in + xoff);
                        a0[t] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1[t]);
                        a0[t] = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1[t]);
                    }
                }
                for t in 0..m {
                    *tot.add(t) += q8_hadd(a0[t], a1[t]);
                }
            }
        }
        b0 = b1;
    }
    for t in 0..m {
        let base = t * stride;
        for ri in 0..rows {
            *out.add(base + ri) = *total.get_unchecked(ri * m + t);
        }
    }
}

/// IQ3_XXS (256 要素 / 98 B ブロック) のバッチ融合カーネル (k ブロック版、task 99)。
///
/// ループ順・累計の持ち方は [`gemm_iq2s_avx2`] と同じ。dequant は
/// [`iq3xxs_subblock_w`] で kquant 参照と `to_bits()` 一致。累計が v1 系と違う点
/// ([`gemm_iq2s_avx2`] の doc 参照) も同じ。この経路は **既定 off**
/// ([`iq3xxs_fast_enabled`])。`DENNO_IQ3XXS_FAST=1` で有効化し、外せば従来の
/// gemv_iq 経路に戻る。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ。加えて IQ3_XXS は `n_in % 256 == 0` が [`row_bytes`] で
/// 保証される。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq3xxs_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 98; // IQ3_XXS 1 ブロック = 256 要素
    const SUB: usize = 8; // 1 ブロック = 32 要素 x 8
    const KB_MAX: usize = 4;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }

    let mut total = vec![0f32; rows * m];
    let mut a0 = vec![_mm256_setzero_ps(); m];
    let mut a1 = vec![_mm256_setzero_ps(); m];

    let kb = gemm_k_blocks(256, m, KB_MAX);
    let mut b0 = 0usize;
    while b0 < nb {
        let b1 = (b0 + kb).min(nb);
        for r in r0..r1 {
            let row = bp.add(r * rb);
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for b in b0..b1 {
                let p = row.add(b * BLK);
                let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
                for t in 0..m {
                    a0[t] = _mm256_setzero_ps();
                    a1[t] = _mm256_setzero_ps();
                }
                for ib in 0..SUB {
                    let w = iq3xxs_subblock_w(p, ib, d);
                    let xoff = b * 256 + ib * 32;
                    for t in 0..m {
                        let xo = xp.add(t * n_in + xoff);
                        a0[t] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xo), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xo.add(8)), a1[t]);
                        a0[t] = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xo.add(16)), a0[t]);
                        a1[t] = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xo.add(24)), a1[t]);
                    }
                }
                for t in 0..m {
                    *tot.add(t) += q8_hadd(a0[t], a1[t]);
                }
            }
        }
        b0 = b1;
    }
    for t in 0..m {
        let base = t * stride;
        for ri in 0..rows {
            *out.add(base + ri) = *total.get_unchecked(ri * m + t);
        }
    }
}

/// Q5_1 のバッチ融合カーネル (k ブロック版)。[`gemm_q5_1_avx2_ref`] と**ビット一致**。
///
/// 1 行版は 4 本のベクトル累積 (`a0..a3`) を**行全体**で回し、最後に 1 回だけ
/// hsum する。そのため k ブロック化では、この 4 本 + スカラー (`macc`) を
/// (行, トークン) ごとに保持したまま k チャンクを回す必要がある。
/// 保持する量は行タイル `rt` で L1 に収まるように区切る
/// (`rt × m × 4 × 32 バイト ≦ 16 KB` → m=15 なら 8 行)。
///
/// ループ順は `行タイル → k チャンク → 行 → ブロック → トークン`。
/// 行ループの内側で x のチャンク部分 (m × KB × 32 × 4 バイト) を使い回す。
///
/// 数値: (行, トークン) ごとにブロック昇順で 4 本の FMA と `macc` の加算を進め、
/// 最後に `hsum(a0+a1+a2+a3) + macc` を取る。チャンクを跨いでもブロック順は
/// 昇順のままなので、加算順は現行と同一。
///
/// # Safety
///
/// [`gemm_q8_0_avx2`] と同じ (Q5_1 のブロックは 32 要素 = 24 バイト)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q5_1_avx2(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    xs: &[f32],
    m: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 24; // d(2) + m(2) + qh(4) + qs(16)
    const KB_MAX: usize = 8;
    let nb = n_in / 32;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = xs.as_ptr();
    let rows = r1.saturating_sub(r0);
    if rows == 0 || m == 0 {
        return;
    }

    // ブロック位置ごとの `sum(x[32])` (1 行版と同じ昇順の和)。トークンごとに違う。
    let mut gsums = vec![0f32; m * nb];
    for t in 0..m {
        for b in 0..nb {
            let mut acc = 0f32;
            for j in 0..32 {
                acc += *xp.add(t * n_in + b * 32 + j);
            }
            gsums[t * nb + b] = acc;
        }
    }

    // 1 チャンク = 8 ブロック (256 要素) 以下。m=15 なら 8 ブロック = x 15 KB。
    //
    // ただし 1 行ぶんの x (m * n_in * 4 バイト) が予算に収まるなら、行ループの
    // 内側で x は元から L1 に載っている。分けても x の再読みは減らず、チャンクを
    // 跨ぐぶんループだけが増えるので 1 チャンクにする (m = 1 の 10 KB がこれ)。
    let kb = if m * n_in * 4 <= GEMM_X_L1_BUDGET {
        nb
    } else {
        gemm_k_blocks(32, m, KB_MAX)
    };
    // 4 本のベクトル + スカラー 1 本を (行, トークン) ごとに持つので、
    // 行タイルはそれが L1 (16 KB) に収まる行数にする。
    let rt = (GEMM_X_L1_BUDGET / (m * 4 * 32)).max(1);
    let tile = rt.min(rows);
    let mut acc = vec![_mm256_setzero_ps(); tile * m * 4];
    let mut macc = vec![0f32; tile * m];
    let mut q = [0f32; 32];

    let mut ra = r0;
    while ra < r1 {
        let re = (ra + tile).min(r1);
        let rn = re - ra;
        for v in acc[..rn * m * 4].iter_mut() {
            *v = _mm256_setzero_ps();
        }
        for v in macc[..rn * m].iter_mut() {
            *v = 0f32;
        }

        let mut b0 = 0usize;
        while b0 < nb {
            let b1 = (b0 + kb).min(nb);
            for r in ra..re {
                let row = bp.add(r * rb);
                let ai = (r - ra) * m * 4;
                let mi = (r - ra) * m;
                for b in b0..b1 {
                    let p = row.add(b * BLK);
                    let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
                    let mv =
                        half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16)).to_f32();
                    let qh = std::ptr::read_unaligned(p.add(4) as *const u32);
                    let qs = p.add(8);
                    for j in 0..16 {
                        let byte = *qs.add(j);
                        let xh0 = (((qh >> j) << 4) & 0x10) as u8 as i32;
                        let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                        q[j] = (((byte & 0x0f) as i32) | xh0) as f32;
                        q[j + 16] = (((byte >> 4) as i32) | xh1) as f32;
                    }
                    let dv = _mm256_set1_ps(d);
                    let qp = q.as_ptr();
                    // ブロックのデコード (行に依らない) は 1 回だけ。
                    let w0 = _mm256_mul_ps(_mm256_loadu_ps(qp), dv);
                    let w1 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(8)), dv);
                    let w2 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(16)), dv);
                    let w3 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(24)), dv);
                    for t in 0..m {
                        let xb = xp.add(t * n_in + b * 32);
                        let o = ai + t * 4;
                        let mut c0 = *acc.get_unchecked(o);
                        let mut c1 = *acc.get_unchecked(o + 1);
                        let mut c2 = *acc.get_unchecked(o + 2);
                        let mut c3 = *acc.get_unchecked(o + 3);
                        c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), c0);
                        c1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), c1);
                        c2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), c2);
                        c3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), c3);
                        *acc.get_unchecked_mut(o) = c0;
                        *acc.get_unchecked_mut(o + 1) = c1;
                        *acc.get_unchecked_mut(o + 2) = c2;
                        *acc.get_unchecked_mut(o + 3) = c3;
                        *macc.get_unchecked_mut(mi + t) +=
                            mv * *gsums.get_unchecked(t * nb + b);
                    }
                }
            }
            b0 = b1;
        }

        for t in 0..m {
            for r in ra..re {
                let o = ((r - ra) * m + t) * 4;
                let a0 = *acc.get_unchecked(o);
                let a1 = *acc.get_unchecked(o + 1);
                let a2 = *acc.get_unchecked(o + 2);
                let a3 = *acc.get_unchecked(o + 3);
                let s01 = _mm256_add_ps(a0, a1);
                let s23 = _mm256_add_ps(a2, a3);
                let s = _mm256_add_ps(s01, s23);
                let h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
                let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
                let h = _mm_add_ss(h, _mm_shuffle_ps::<0x55>(h, h));
                *out.add(t * stride + (r - r0)) =
                    _mm_cvtss_f32(h) + *macc.get_unchecked((r - ra) * m + t);
            }
        }
        ra = re;
    }
}

/// 行チャンクの切り方。`par == false`・`n_out` が小さい・`par` feature 無しでは
/// 1 チャンク (= 呼び出しスレッドだけで全行)。
fn gemm_row_ranges(n_out: usize, par: bool) -> Vec<(usize, usize)> {
    #[cfg(feature = "par")]
    {
        if par && n_out >= PAR_MIN_ROWS {
            let threads = rayon::current_num_threads().max(1);
            // 64 行固定だと n_out=640 / 16 スレッドで 10 チャンクしか立たず 6 本が遊ぶ。
            // スレッド数で割り切れる幅にして 16 本すべてを埋める (下限 32 行は据え置き)。
            let want = n_out.div_ceil(threads).max(32).min(n_out);
            return (0..n_out)
                .step_by(want)
                .map(|a| (a, (a + want).min(n_out)))
                .collect();
        }
    }
    #[cfg(not(feature = "par"))]
    {
        let _ = par;
    }
    vec![(0, n_out)]
}

/// 量子型のバッチ GEMV (GEMM)。`outs[t * n_out + r] = dot(row_r, xs[t])`。
///
/// - `xs` は `m * n_in` (行優先、1 行 = 1 トークン)、`outs` は `m * n_out`。
/// - 重み (`blocks`) は 1 expert ぶん ([`ExpertSlice`] で切り出したもの)。
/// - 結果は [`expert_gemv_any`] を m 回呼んだ結果と**ビット一致**する
///   (根拠は上のモジュール内コメント)。
/// - 行 (`n_out`) 方向に rayon で分割する。行は独立なので分割しても値は変わらない。
pub fn expert_gemm_any(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    xs: &[f32],
    m: usize,
    outs: &mut [f32],
) -> Result<()> {
    expert_gemm_inner(ty, blocks, n_in, n_out, xs, m, outs, true, true)
}

/// IQ 系 4 型の識別子 (`iq_vec8` の `KIND`)。それ以外は `None`。
///
/// 2026-10-31: Swift-1.5 の expert は gate/up が IQ2_S / IQ3_XXS、down が
/// IQ4_NL / Q2_0。どれも融合カーネルが無く、decode は 1 行ずつデコードする
/// スカラー経路、prefill はトークン方向がストライド読みで SIMD 化されない
/// スカラー GEMM に落ちていた (実測: decode 3960 ms/token、prefill 149 ms/tok)。
pub fn iq_kind(ty: GgmlType) -> Option<u8> {
    match ty {
        GgmlType::IQ4Nl => Some(0),
        GgmlType::Q2_0 => Some(1),
        GgmlType::IQ2S => Some(2),
        GgmlType::IQ3Xxs => Some(3),
        _ => None,
    }
}

/// [`expert_gemm_any`] の**融合カーネルを使わない**版。
///
/// 1 行版がスカラー経路に落ちる入口 (`GgufLinear::gemv` の Q5_1 / `fast_q8` 無しの
/// Q8_0) をバッチ化するときに使う。融合カーネルは同じ型でも 1 行版と累積順が
/// 違う (1 ulp ずれる) ので、ここを取り違えるとビット一致が壊れる。
///
/// 結果は [`expert_gemv_scalar`] を m 回呼んだ結果とビット一致する。
pub fn expert_gemm_scalar(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    xs: &[f32],
    m: usize,
    outs: &mut [f32],
) -> Result<()> {
    expert_gemm_inner(ty, blocks, n_in, n_out, xs, m, outs, true, false)
}

/// [`expert_gemm_any`] の**行並列を使わない**版。
///
/// 外側で expert ループを rayon 並列化しているときに呼ぶ (内側で二重にスレッドを
/// 立てない)。行の分割は各要素の計算順序を変えないので結果はビット一致する。
pub fn expert_gemm_any_seq(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    xs: &[f32],
    m: usize,
    outs: &mut [f32],
) -> Result<()> {
    expert_gemm_inner(ty, blocks, n_in, n_out, xs, m, outs, false, true)
}

/// rayon のタスクへ `*mut f32` を渡すための薄いラッパ。
///
/// # 安全性 (この型を `Send`/`Sync` にしてよい理由)
///
/// - `ranges` ([`gemm_row_ranges`] の戻り値) は `[0, n_out)` の分割なので、
///   タスクが書く `t*n_out + [a, b)` はタスク間で重ならない。
/// - `outs.len() == m * n_out` は [`check_gemm_args`] が検証済み。
/// - どのカーネルも `(m-1)*n_out + n_out - 1` より先へは書かない。
///
/// したがって異なるタスクが同じ要素へ書くことはなく、ポインタを共有しても
/// data race にならない。
#[derive(Clone, Copy)]
pub(crate) struct OutPtr(*mut f32);

impl OutPtr {
    /// 生ポインタから作る。指す先の条件 (この型のドキュメント) は呼び出し側が守る。
    #[inline]
    pub(crate) fn new(p: *mut f32) -> Self {
        Self(p)
    }

    /// ラッパごと (構造体の値として) 取り出す。フィールドを直接触ると
    /// Rust 2021 の閉包キャプチャが `*mut f32` 単体を掴み、`Send`/`Sync` を
    /// 満たさなくなるため、メソッド経由にして `OutPtr` を捕捉させる。
    #[inline]
    pub(crate) fn get(self) -> *mut f32 {
        self.0
    }

    /// `n` 要素先を指す新しいラッパ (元のラッパの範囲は呼び出し側が管理する)。
    ///
    /// # Safety
    /// 元のポインタの指す領域が `n` 要素以上あること (この型のドキュメント)。
    #[inline]
    pub(crate) fn add(self, n: usize) -> Self {
        // SAFETY: 呼び出し側が領域の大きさを保証している (上の Safety)。
        Self(unsafe { self.0.add(n) })
    }
}

// SAFETY: 上の条件により書き込み領域はタスク間で重ならない (ポインタ値の
// コピーは読み取りだけで、指す先への書き込みは各タスクの範囲に閉じる)。
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

fn expert_gemm_inner(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    xs: &[f32],
    m: usize,
    outs: &mut [f32],
    par: bool,
    fused: bool,
) -> Result<()> {
    let rb = check_gemm_args(ty, blocks, n_in, n_out, xs, m, outs)?;
    let ranges = gemm_row_ranges(n_out, par);
    // `outs` はトークン優先 (`outs[t * n_out + r]`) なので行チャンクは連続しないが、
    // `ranges` は [0, n_out) の分割なので、タスクが書く `t * n_out + [a, b)` は
    // 互いに重ならない。よって各タスクは `outs.as_mut_ptr().add(a)` を基点に
    // stride = n_out, r0 = a で直接書ける (中間バッファの確保・ゼロ埋め・コピー無し)。
    if ranges.len() > 1 {
        #[cfg(feature = "par")]
        {
            use rayon::prelude::*;
            let base = OutPtr(outs.as_mut_ptr());
            ranges.par_iter().for_each(move |&(a, b)| {
                // SAFETY: `[a, b)` は [0, n_out) の分割の 1 つで、outs.len() == m * n_out
                // は check_gemm_args が検証済み。書き込みは base.get().add(a) から
                // t * n_out + (r - a) (r < b) に限られるので他タスクと重ならない。
                gemm_rows(
                    ty,
                    rb,
                    blocks,
                    n_in,
                    a,
                    b,
                    xs,
                    m,
                    unsafe { base.get().add(a) },
                    n_out,
                    fused,
                );
            });
            return Ok(());
        }
    }
    let (a, b) = ranges[0];
    gemm_rows(ty, rb, blocks, n_in, a, b, xs, m, outs.as_mut_ptr(), n_out, fused);
    Ok(())
}

// ===========================================================================
// AVX-512 VNNI (`vpdpbusd`) 経路
// ===========================================================================
//
// 2026-10-28 のオペレーター指示により **prefill はビット一致契約に縛られない**。
// 活性を int8 に量子化する誤差はこの経路の中だけに閉じ、f32 経路
// ([`gemm_rows`] / [`expert_gemm_any`] / `expert_gemv*`) の値は 1 ビットも変えない。
//
// - 実行時判定: `is_x86_feature_detected!` + `#[target_feature]`。
//   `-C target-cpu=native` は使わない (CI は x86-64-v3)。
// - `DENNO_VNNI=0` で f32 経路に戻る ([`vnni_enabled`])。
// - 量子化の粒度は型のブロックに合わせる: Q4_K は 256 要素、Q5_1 は 32 要素。
//   32 要素ごとの `Σ x` (f32 の厳密和) は Q4_K の最小値項と Q5_1 の加算項に使う。
// - Q4_K は `y_i = d*sc*q_i - dmin*m_i` を
//   `Σ y x = (d*sc) * Σ q x - dmin * Σ m x` に分ける。前者を `vpdpbusd`
//   (q を u8 のまま 0..15、x を s8)、後者を 32 要素グループごとの `Σ x` で取る。
// - Q5_1 は `y_i = d*q_i + m` を `Σ y x = d * Σ q x + m * Σ x` に分ける
//   (q は 0..31 なので u8 に収まる)。

/// `vpdpbusd` (u8 × s8 → i32) が実行時に使えるか。
///
/// 512 ビット版は 1 命令 64 MAC、256 ビット版は 32 MAC。
pub fn vnni_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// このプロセスで VNNI 経路を使ってよいか。`DENNO_VNNI=0` で無効 (f32 経路へ)。
///
/// 判定はプロセスで 1 回だけ ([`std::sync::OnceLock`])。
pub fn vnni_enabled() -> bool {
    #[cfg(test)]
    {
        // テストが「VNNI を切ったときのビット一致」を明示的に確かめられるようにする
        // (`moe_test_guard` を取ったテストだけが触る)。
        match VNNI_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            0 => return false,
            1 => return vnni_supported(),
            _ => {}
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let off = matches!(std::env::var("DENNO_VNNI").ok().as_deref(), Some("0"));
        vnni_supported() && !off
    })
}

/// テスト用: VNNI の可否を上書きする (`None` で既定に戻す)。
///
/// `moe_test_guard` (MoE のテストを直列化する mutex) を取ったテストだけが呼ぶこと。
#[cfg(test)]
pub(crate) fn set_vnni_for_test(on: Option<bool>) {
    let v = match on {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    VNNI_TEST_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
static VNNI_TEST_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// 量子型から活性の量子化ブロック長を返す (VNNI 経路を持たない型は `None`)。
pub(crate) fn vnni_act_block(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::Q4K => Some(256),
        GgmlType::Q5_1 => Some(32),
        _ => None,
    }
}

/// 量子化済みの活性 (`m × n_in`)。[`quant_act_i8`] が埋める。
///
/// task 291: `tid` が空でなければ「活性はトークン順のタイル全体」を指し、
/// 行 `t` は `tid[t]` 番目のトークンを使う (gather を省くための索引)。
/// 空のときは従来どおり行 `t` = タイル内 `t` 番目 (expert ごとに詰め直した形)。
#[derive(Clone, Copy)]
pub(crate) struct VnniAct<'a> {
    /// 索引なし: `m * n_in` の int8 (トークン優先、1 トークン = `n_in` 要素)
    /// 索引あり: `ntok * n_in` の int8 (タイル全体、トークン優先)
    pub q: &'a [i8],
    /// `(行 or トークン) * (n_in / blk)` のスケール (`max|x| / 127`、0 のとき 1.0)
    pub sc: &'a [f32],
    /// `(行 or トークン) * (n_in / 32)` の `Σ x` (量子化前の f32 の逐次和)
    pub gs: &'a [f32],
    pub m: usize,
    pub n_in: usize,
    /// 活性の量子化ブロック長 (Q4_K は 256、Q5_1 は 32)
    pub blk: usize,
    /// task 291: 行 → タイル内トークン番号 (空 = 詰め直し済みの行をそのまま使う)
    pub tid: &'a [u32],
}

/// 活性 `xs` (`m × n_in`、トークン優先) を int8 に量子化する。
///
/// - `blk` 要素ごとに 1 スケール: `scale = max|x| / 127` (max が 0 なら 1.0)。
/// - `q[i] = round(x[i] * (1/scale))` を `[-127, 127]` に丸める (round-to-nearest)。
/// - `gs` は **32 要素ごと** の `Σ x`。量子化前の f32 を昇順に足す
///   (Q4_K の `Σ m x` と Q5_1 の `m Σ x` に使う)。
///
/// 引数の長さは `q = m*n_in`、`sc = m*(n_in/blk)`、`gs = m*(n_in/32)`。
pub(crate) fn quant_act_i8(
    xs: &[f32],
    m: usize,
    n_in: usize,
    blk: usize,
    q: &mut [i8],
    sc: &mut [f32],
    gs: &mut [f32],
) -> Result<()> {
    if m == 0 || n_in == 0 {
        bail!("quant_act_i8: m={} n_in={} が 0", m, n_in);
    }
    if blk < 32 || blk % 32 != 0 || n_in % blk != 0 {
        bail!("quant_act_i8: blk={} が 32 の倍数でないか n_in={} を割り切れない", blk, n_in);
    }
    let nb = n_in / blk;
    let ng32 = n_in / 32;
    if xs.len() != m * n_in || q.len() != m * n_in || sc.len() != m * nb || gs.len() != m * ng32 {
        bail!(
            "quant_act_i8: 長さが違う (xs={} q={} sc={} gs={}, 期待 {} {} {} {})",
            xs.len(),
            q.len(),
            sc.len(),
            gs.len(),
            m * n_in,
            m * n_in,
            m * nb,
            m * ng32
        );
    }
    for t in 0..m {
        for b in 0..nb {
            let xb = &xs[t * n_in + b * blk..t * n_in + (b + 1) * blk];
            let mut mx = 0.0f32;
            for &v in xb {
                mx = mx.max(v.abs());
            }
            let scale = if mx == 0.0 { 1.0 } else { mx / 127.0 };
            let inv = 1.0 / scale;
            let qb = &mut q[t * n_in + b * blk..t * n_in + (b + 1) * blk];
            for (qi, &v) in qb.iter_mut().zip(xb.iter()) {
                let r = (v * inv).round().clamp(-127.0, 127.0);
                *qi = r as i8;
            }
            sc[t * nb + b] = scale;
            let base = b * (blk / 32);
            for g in 0..blk / 32 {
                let mut s = 0.0f32;
                for &v in &xb[g * 32..(g + 1) * 32] {
                    s += v;
                }
                gs[t * ng32 + base + g] = s;
            }
        }
    }
    Ok(())
}

/// テスト用: VNNI カーネルが発火した回数 (プロセス全体)。
/// 「テストが緑」= 「VNNI 経路が通った」ではないので通過を数える。
/// flat スケジューラは rayon のワーカースレッドから呼ぶので、スレッドローカルではなく
/// プロセス全体で数える。
#[cfg(test)]
static VNNI_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn vnni_fired() {
    #[cfg(test)]
    VNNI_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// テスト用: VNNI カーネルが発火した累計回数。
#[cfg(test)]
pub(crate) fn vnni_calls() -> usize {
    VNNI_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Q4_K の VNNI バッチ融合カーネル。行範囲 `r0..r1` を計算して
/// `out.add(t * stride + (r - r0))` に書く。
///
/// ループ順は `ブロック → 行 → トークン → チャンク (64 要素)`。ブロック (256 要素) を
/// 外側に置くので、そのブロックぶんの活性 `m × 256 バイト` (m=40 で 10 KB) が
/// 行ループの間ずっと L1 に載る。`total` は (行, トークン) ごとの f32 累計で、
/// ブロックごとに `xd * (Σ q x) - dmin * (Σ m x)` を足す。
///
/// task 291: `IDX` が真なら活性の行 `t` は `act.tid[t]` 番目のトークンを使う
/// (gather を省いた形)。`q` / `sc` / `gs` はタイル全体 (トークン順) を指す。
///
/// # Safety
///
/// - `blocks.len() == n_out * row_bytes(Q4K, n_in)` (`n_in % 256 == 0`)。
/// - `act` は `quant_act_i8` を通した活性で、`blk == 256`・長さは型どおり
///   (`IDX` のときは `tid` の指すトークンが `q` の範囲内、は呼び出し側が保証)。
/// - `out` は `m * stride` 要素以上の有効な領域を指し、`r0..r1` は `[0, n_out)` の分割。
/// - 実行 CPU が AVX-512 (F/BW/VL/DQ/VNNI) を持つこと。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn gemm_q4k_vnni<const IDX: bool>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    act: &VnniAct<'_>,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 144; // Q4_K 1 ブロック = 256 要素
    /// 同じタスクの中で何行先まで先読みするか (重みは毎層 cold で来る)。
    const PF_ROWS: usize = 3;

    let nb = n_in / 256;
    let rb = nb * BLK;
    let ng32 = n_in / 32;
    let rows = r1.saturating_sub(r0);
    let m = act.m;
    if rows == 0 || m == 0 {
        return;
    }
    debug_assert_eq!(act.n_in, n_in, "gemm_q4k_vnni: 活性の n_in");
    debug_assert_eq!(act.blk, 256, "gemm_q4k_vnni: 活性のブロック長");
    let bp = blocks.as_ptr();
    let xp = act.q.as_ptr();
    let scp = act.sc.as_ptr();
    let gp = act.gs.as_ptr();
    let tidp = act.tid.as_ptr();

    /// 8 レーンの水平和 (既存 AVX2 カーネルと同じ順序)。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// 16 レーンの水平和 (hsum8 の 2 本を足す)。
    #[inline]
    #[target_feature(enable = "avx2,fma,avx512f")]
    unsafe fn hsum16(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        // 128 ビット組を [2,3,2,3] に並べ替えると下位 256 ビットが上半分になる。
        let hi = _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0b11_10_11_10>(v, v));
        hsum8(_mm256_add_ps(lo, hi))
    }

    let mut total = vec![0f32; rows * m];
    // ブロック (行に依らない) のデコード結果をトークンループの外へ出す。
    let mut qv = [_mm512_setzero_si512(); 4];
    let mut av = [_mm512_setzero_ps(); 4];

    for b in 0..nb {
        for r in r0..r1 {
            let row = bp.add(r * rb + b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(row as *const u16)).to_f32();
            let dmin =
                half::f16::from_bits(std::ptr::read_unaligned(row.add(2) as *const u16)).to_f32();
            let scq = std::slice::from_raw_parts(row.add(4), 12);
            let mut mnf = [0f32; 8];
            for j in 0..4usize {
                let qs = _mm256_loadu_si256(row.add(16 + j * 32) as *const __m256i);
                let lo = _mm256_and_si256(qs, _mm256_set1_epi8(0x0f));
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qs), _mm256_set1_epi8(0x0f));
                // 要素順: 下位 nibble が先頭 32 要素、上位 nibble が次の 32 要素。
                qv[j] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                let (s0, m0) = scale_min_k4(2 * j, scq);
                let (s1, m1) = scale_min_k4(2 * j + 1, scq);
                mnf[2 * j] = m0 as f32;
                mnf[2 * j + 1] = m1 as f32;
                let v0 = _mm256_set1_ps(d * s0 as f32);
                let v1 = _mm256_set1_ps(d * s1 as f32);
                av[j] = _mm512_insertf32x8(_mm512_castps256_ps512(v0), v1, 1);
            }
            let mnv = _mm256_loadu_ps(mnf.as_ptr());
            let tot = total.as_mut_ptr().add((r - r0) * m);
            for t in 0..m {
                // task 291: 索引ありは行ではなくトークン番号で活性を引く
                // (gather をしない代わりに、`q`/`sc`/`gs` はタイル全体を指す)。
                let ti = if IDX { *tidp.add(t) as usize } else { t };
                let xb = xp.add(ti * n_in + b * 256);
                let mut acc = _mm512_setzero_ps();
                for j in 0..4usize {
                    let xv = _mm512_loadu_si512(xb.add(j * 64) as *const __m512i);
                    // q は u8 (0..15)、x は s8。64 要素 = 2 グループを 1 命令で取る。
                    let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv[j], xv);
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), av[j], acc);
                }
                // 最小値項: dmin * Σ_g m_g * (Σ x)。
                let gsv = _mm256_loadu_ps(gp.add(ti * ng32 + b * 8));
                let msum = hsum8(_mm256_mul_ps(mnv, gsv));
                let xd = *scp.add(ti * nb + b);
                *tot.add(t) += xd * hsum16(acc) - dmin * msum;
            }
            // 重みは毎層 cold: 数行先の行頭を L1 へ先読みする (残りは HW に任せる)。
            if r + PF_ROWS < r1 {
                let nx = row.add(PF_ROWS * rb);
                let mut o = 0usize;
                while o < rb {
                    _mm_prefetch(nx.add(o) as *const i8, _MM_HINT_T0);
                    o += 128;
                }
            }
        }
    }

    for t in 0..m {
        let base = t * stride;
        for k in 0..rows {
            *out.add(base + k) = *total.get_unchecked(k * m + t);
        }
    }
}

/// Q5_1 の VNNI バッチ融合カーネル。[`gemm_q5_1_vnni`] の説明は下。
///
/// 1 ブロック = 32 要素 = 24 バイト。`y_i = d*q_i + m` なので
/// `Σ y x = d * Σ q x + m * Σ x`。`vpdpbusd` (256 ビット = 32 MAC) で `Σ q x` を取り、
/// 8 レーンの累積に `d * xd` を掛けながら足す (ブロックごとに `d` が違うため、
/// 32 要素ずつスケールを掛けてから累積する)。`m * Σ x` はスカラーで足す。
///
/// ループ順は `行タイル (16 行) → ブロック → 行 → トークン`。8 レーンの累積は
/// (行, トークン) ごとに持つので、行タイルはそれが L1 に収まる 16 行にする
/// (m=40 で 16 × 40 × 32 バイト = 20 KB)。
///
/// # Safety
///
/// [`gemm_q4k_vnni`] と同じ (Q5_1 は `n_in % 32 == 0` が [`row_bytes`] で保証される)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn gemm_q5_1_vnni<const IDX: bool>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    act: &VnniAct<'_>,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 24; // d(2) + m(2) + qh(4) + qs(16)
    const RT: usize = 16; // 行タイル
    const PF_ROWS: usize = 3;

    let nb = n_in / 32;
    let rb = nb * BLK;
    let ng32 = n_in / 32;
    let rows = r1.saturating_sub(r0);
    let m = act.m;
    if rows == 0 || m == 0 {
        return;
    }
    debug_assert_eq!(act.n_in, n_in, "gemm_q5_1_vnni: 活性の n_in");
    debug_assert_eq!(act.blk, 32, "gemm_q5_1_vnni: 活性のブロック長");
    let bp = blocks.as_ptr();
    let xp = act.q.as_ptr();
    let scp = act.sc.as_ptr();
    let gp = act.gs.as_ptr();
    let tidp = act.tid.as_ptr();

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum8(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// 16 ビットの各ビットを 1 バイトずつ (0x10 / 0x00) に展開する。
    /// Q5_1 の 5 ビット目 (`qh`) を 32 バイトの u8 に載せるために使う。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn spread_hi_bits(v: u16) -> __m128i {
        let mask = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
        let lo = _mm_set1_epi16(v as i16);
        let hi = _mm_set1_epi16((v >> 8) as i16);
        let a = _mm_and_si128(
            _mm_cmpeq_epi16(_mm_and_si128(lo, mask), mask),
            _mm_set1_epi16(0x10),
        );
        let b = _mm_and_si128(
            _mm_cmpeq_epi16(_mm_and_si128(hi, mask), mask),
            _mm_set1_epi16(0x10),
        );
        _mm_packus_epi16(a, b)
    }

    let mut ra = r0;
    while ra < r1 {
        let re = (ra + RT).min(r1);
        let rn = re - ra;
        let mut acc = vec![_mm256_setzero_ps(); rn * m];
        let mut ms = vec![0f32; rn * m];

        for b in 0..nb {
            for r in ra..re {
                let p = bp.add(r * rb + b * BLK);
                let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
                let mc = half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16))
                    .to_f32();
                let qh = std::ptr::read_unaligned(p.add(4) as *const u32);
                let qs = _mm_loadu_si128(p.add(8) as *const __m128i);
                let nib_lo = _mm_and_si128(qs, _mm_set1_epi8(0x0f));
                let nib_hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), _mm_set1_epi8(0x0f));
                // 要素 0..31 = [下位 nibble 16 個, 上位 nibble 16 個] | 5 ビット目
                let qv = _mm256_set_m128i(
                    _mm_or_si128(nib_hi, spread_hi_bits((qh >> 16) as u16)),
                    _mm_or_si128(nib_lo, spread_hi_bits(qh as u16)),
                );
                let ai = (r - ra) * m;
                for t in 0..m {
                    // task 291: 索引ありはトークン番号で活性を引く。
                    let ti = if IDX { *tidp.add(t) as usize } else { t };
                    let xv = _mm256_loadu_si256(xp.add(ti * n_in + b * 32) as *const __m256i);
                    let dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qv, xv);
                    let xd = *scp.add(ti * nb + b);
                    let sv = _mm256_set1_ps(d * xd);
                    let o = ai + t;
                    let a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), sv, *acc.get_unchecked(o));
                    *acc.get_unchecked_mut(o) = a;
                    // gs は量子化前の Σ x なので xd を掛けない (掛けると最小値項が xd 倍に潰れる)。
                    *ms.get_unchecked_mut(o) += mc * *gp.add(ti * ng32 + b);
                }
                // 重みは毎層 cold: 数行先の同じブロック位置を L1 へ先読みする。
                if r + PF_ROWS < re {
                    let nx = bp.add((r + PF_ROWS) * rb + b * BLK);
                    _mm_prefetch(nx as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nx.add(64) as *const i8, _MM_HINT_T0);
                }
            }
        }

        for t in 0..m {
            for r in ra..re {
                let o = (r - ra) * m + t;
                *out.add(t * stride + (r - r0)) =
                    hsum8(*acc.get_unchecked(o)) + *ms.get_unchecked(o);
            }
        }
        ra = re;
    }
}

/// Q5_1 の 2 ブロック (64 要素) の量子値を u8 の 512 ビットに組む。
///
/// レイアウトは [`gemm_q5_1_vnni`] の 1 ブロック版と同じ (要素 0..15 = 下位
/// nibble、16..31 = 上位 nibble、5 ビット目は `qh`)。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn q5_1_pair_q(p: *const u8) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    const BLK: usize = 24;
    let mut v = [_mm256_setzero_si256(); 2];
    for (j, slot) in v.iter_mut().enumerate() {
        let b = p.add(j * BLK);
        let qh = std::ptr::read_unaligned(b.add(4) as *const u32);
        let qs = _mm_loadu_si128(b.add(8) as *const __m128i);
        let lo = _mm_or_si128(
            _mm_and_si128(qs, _mm_set1_epi8(0x0f)),
            spread_hi_bits(qh as u16),
        );
        let hi = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16::<4>(qs), _mm_set1_epi8(0x0f)),
            spread_hi_bits((qh >> 16) as u16),
        );
        *slot = _mm256_set_m128i(hi, lo);
    }
    _mm512_inserti64x4(_mm512_castsi256_si512(v[0]), v[1], 1)
}

/// task 291: Q5_1 の 4 ブロック (128 要素) まとめ食い版 (`DENNO_Q51_BLK4`)。
///
/// 1 ブロック = 32 要素なので、旧 [`gemm_q5_1_vnni`] は **32 MAC ごとに水平加算**
/// していた (256 ビット `vpdpbusd` 1 本 + 8 レーンの縮約 + 累積の読み書き)。
/// ここでは 2 ブロックを 1 本の 512 ビット `vpdpbusd` に載せ、縮約を 128 要素に
/// 1 回へ減らす。`d * xd` は 8 レーンごとに違うので、レーンへブロック単位で
/// 配ってから掛ける (レーンは独立に f32 で掛けて最後に足すので、式は旧カーネルと
/// 同じ `Σ_b d_b * xd_b * (Σ q x)`)。最小値項 `Σ_b m_b * (Σ x)` は 4 本まとめて
/// スカラーで足す。
///
/// 前提は [`gemm_q5_1_vnni`] と同じ。加えて `nb % 4 == 0` (実形 640/32 = 20)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn gemm_q5_1_vnni4<const IDX: bool>(
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    act: &VnniAct<'_>,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    const BLK: usize = 24;
    /// 行タイル: acc が (行 × トークン) の `__m512` なので L1 に収める。
    const RT: usize = 4;
    const PF_ROWS: usize = 3;

    let nb = n_in / 32;
    let rb = nb * BLK;
    let ng32 = n_in / 32;
    let rows = r1.saturating_sub(r0);
    let m = act.m;
    if rows == 0 || m == 0 {
        return;
    }
    debug_assert_eq!(act.n_in, n_in, "gemm_q5_1_vnni4: 活性の n_in");
    debug_assert_eq!(act.blk, 32, "gemm_q5_1_vnni4: 活性のブロック長");
    let bp = blocks.as_ptr();
    let xp = act.q.as_ptr();
    let scp = act.sc.as_ptr();
    let gp = act.gs.as_ptr();
    let tidp = act.tid.as_ptr();
    // レーンの割り当て: 前半 8 レーン = ブロック b0、後半 8 レーン = b0+1。
    let i01 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let i23 = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum4(v: __m128) -> f32 {
        let s = _mm_add_ps(v, _mm_movehl_ps(v, v));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// 16 レーンの水平和 (Q4_K カーネルと同じ順序)。
    #[inline]
    #[target_feature(enable = "avx2,fma,avx512f")]
    unsafe fn hsum16(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0b11_10_11_10>(v, v));
        let s = _mm256_add_ps(lo, hi);
        let s = _mm_add_ps(
            _mm256_castps256_ps128(s),
            _mm256_extractf128_ps::<1>(s),
        );
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    let mut ra = r0;
    while ra < r1 {
        let re = (ra + RT).min(r1);
        let rn = re - ra;
        let mut acc = vec![_mm512_setzero_ps(); rn * m];
        let mut ms = vec![0f32; rn * m];
        for q in 0..(nb / 4) {
            let b0 = q * 4;
            for r in ra..re {
                let p = bp.add(r * rb + b0 * BLK);
                let qv01 = q5_1_pair_q(p);
                let qv23 = q5_1_pair_q(p.add(2 * BLK));
                let mut dv = [0f32; 4];
                let mut mv = [0f32; 4];
                for b in 0..4 {
                    let pb = p.add(b * BLK);
                    dv[b] = half::f16::from_bits(std::ptr::read_unaligned(pb as *const u16))
                        .to_f32();
                    mv[b] = half::f16::from_bits(std::ptr::read_unaligned(pb.add(2) as *const u16))
                        .to_f32();
                }
                let dv4 = _mm_loadu_ps(dv.as_ptr());
                let mv4 = _mm_loadu_ps(mv.as_ptr());
                let ai = (r - ra) * m;
                for t in 0..m {
                    let ti = if IDX { *tidp.add(t) as usize } else { t };
                    let xb = xp.add(ti * n_in + b0 * 32);
                    let xa = _mm512_loadu_si512(xb as *const __m512i);
                    let xc = _mm512_loadu_si512(xb.add(64) as *const __m512i);
                    // 活性のスケールは 32 要素ごと (4 本まとめて読む)。
                    let xd4 = _mm_loadu_ps(scp.add(ti * nb + b0));
                    let s4 = _mm_mul_ps(dv4, xd4);
                    let four = _mm512_broadcast_f32x4(s4);
                    let sv01 = _mm512_permutexvar_ps(i01, four);
                    let sv23 = _mm512_permutexvar_ps(i23, four);
                    let dpa = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv01, xa);
                    let dpc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv23, xc);
                    let mut a = _mm512_mul_ps(_mm512_cvtepi32_ps(dpa), sv01);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpc), sv23, a);
                    let o = ai + t;
                    *acc.get_unchecked_mut(o) = _mm512_add_ps(*acc.get_unchecked(o), a);
                    // 最小値項: Σ_b m_b * (Σ x)。gs は量子化前の 32 要素和。
                    let g4 = _mm_loadu_ps(gp.add(ti * ng32 + b0));
                    *ms.get_unchecked_mut(o) += hsum4(_mm_mul_ps(mv4, g4));
                }
                if r + PF_ROWS < re {
                    let nx = bp.add((r + PF_ROWS) * rb + b0 * BLK);
                    _mm_prefetch(nx as *const i8, _MM_HINT_T0);
                    _mm_prefetch(nx.add(64) as *const i8, _MM_HINT_T0);
                }
            }
        }
        for t in 0..m {
            for r in ra..re {
                let o = (r - ra) * m + t;
                *out.add(t * stride + (r - r0)) =
                    hsum16(*acc.get_unchecked(o)) + *ms.get_unchecked(o);
            }
        }
        ra = re;
    }
}

/// task 291: Q5_1 の 4 ブロック版を使うか (**既定 on**。`DENNO_Q51_BLK4=0` で旧版)。
///
/// lab t291b では on で UD-Q4_K_XL の 3,826 cold prefill が 40.3 -> 36.8 s
/// (-8.6%)、down の位相が 152 -> 84 ms/層 (-44%、ローカル実測)。task 291 では
/// target の 30% に届かないため既定 off で置いたが、task 297 で target 20% に
/// 対して採否 yes になり **既定 on** にした。`=0` で旧カーネルへ戻せる。
fn q5_1_blk4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        q5_1_blk4_from_value(std::env::var("DENNO_Q51_BLK4").ok().as_deref())
    })
}

/// task 297: `DENNO_Q51_BLK4` の解釈 (純関数)。`0`/`off`/`false`/`no`/空だけが off。
fn q5_1_blk4_from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(str::trim),
        Some("0") | Some("off") | Some("false") | Some("no") | Some("")
    )
}

/// VNNI 経路で行範囲 `r0..r1` を計算する。使えないときは `false` を返す
/// (呼び出し側は [`gemm_rows`] の f32 経路へ落とす)。
///
/// 使えない条件: 対象外の量子型、活性の形 (`m` / `n_in` / `blk`) が合わない、
/// 実行 CPU が AVX-512 VNNI を持たない。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_rows_vnni(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    r0: usize,
    r1: usize,
    act: &VnniAct<'_>,
    out: *mut f32,
    stride: usize,
) -> bool {
    let Some(blk) = vnni_act_block(ty) else {
        return false;
    };
    if act.m == 0 || act.n_in != n_in || act.blk != blk {
        return false;
    }
    let nb = n_in / blk;
    let ng32 = n_in / 32;
    if act.tid.is_empty() {
        if act.q.len() < act.m * n_in || act.sc.len() < act.m * nb || act.gs.len() < act.m * ng32 {
            return false;
        }
    } else {
        // task 291: 索引付き = 活性はトークン順のタイル全体。`tid` の各値が
        // タイルのトークン数に収まっていることだけ見る (gather をしない)。
        if act.tid.len() != act.m || act.q.len() % n_in != 0 {
            return false;
        }
        let ntok = act.q.len() / n_in;
        if act.sc.len() != ntok * nb || act.gs.len() != ntok * ng32 {
            return false;
        }
        if act.tid.iter().any(|&i| i as usize >= ntok) {
            return false;
        }
    }
    let rb = match row_bytes(ty, n_in) {
        Ok(rb) => rb,
        Err(_) => return false,
    };
    if blocks.len() < r1 * rb || r0 > r1 || r1 > blocks.len() / rb {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !vnni_supported() {
            return false;
        }
        vnni_fired();
        // task 95: `DENNO_EXP_KPROF=1` のときだけ prefill 位相 (VNNI 経路) を積む。
        let prof = crate::model::exp_kprof::stamp();
        let mat = crate::model::exp_kprof::cur_mat();
        // SAFETY: 上の検証で `blocks` の行数・`act` の形・`r0..r1` の範囲は確認済み。
        // `out` の指す先 (m * stride 要素以上) は呼び出し側の契約
        // ([`gemm_rows`] の Safety) と同じ。実行 CPU の機能は `vnni_supported` が見た。
        unsafe {
            match ty {
                GgmlType::Q4K => {
                    if act.tid.is_empty() {
                        gemm_q4k_vnni::<false>(blocks, n_in, r0, r1, act, out, stride);
                    } else {
                        gemm_q4k_vnni::<true>(blocks, n_in, r0, r1, act, out, stride);
                    }
                }
                GgmlType::Q5_1 => {
                    // task 291: 4 ブロックまとめ食い (縮約を 128 要素に 1 回)。
                    let v4 = blk == 32 && nb % 4 == 0 && q5_1_blk4_on();
                    match (act.tid.is_empty(), v4) {
                        (true, false) => {
                            gemm_q5_1_vnni::<false>(blocks, n_in, r0, r1, act, out, stride)
                        }
                        (false, false) => {
                            gemm_q5_1_vnni::<true>(blocks, n_in, r0, r1, act, out, stride)
                        }
                        (true, true) => {
                            gemm_q5_1_vnni4::<false>(blocks, n_in, r0, r1, act, out, stride)
                        }
                        (false, true) => {
                            gemm_q5_1_vnni4::<true>(blocks, n_in, r0, r1, act, out, stride)
                        }
                    }
                }
                _ => return false,
            }
        }
        if let Some(t) = prof {
            crate::model::exp_kprof::bump_kernel(
                crate::model::exp_kprof::PH_PREFILL,
                mat,
                ty.id(),
                crate::model::exp_kprof::K_VNNI,
            );
            crate::model::exp_kprof::record_call_ph(
                crate::model::exp_kprof::PH_PREFILL,
                mat,
                ty.id(),
                (r1 - r0) * rb,
                r1 - r0,
                act.m,
                t.elapsed(),
            );
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (blocks, r0, r1, out, stride);
        false
    }
}

// ===========================================================================
// ===========================================================================
// M=1 (decode) の VNNI GEMV: 活性を 32 要素ブロックで int8 にして `vpdpbusd`
// ===========================================================================
//
// prefill のバッチ経路 ([`gemm_rows_vnni`]) は活性の量子化ブロック長が型ごとに
// 違う (Q4_K は 256、Q5_1 は 32) が、decode は 1 トークン = 1 行なので
// **型によらず 32 要素固定**で 1 回だけ量子化し、行ループの外に置く。
//
// 数値: f32 経路 ([`expert_gemv_any`]) とはビット一致しない。差の出所は
// (a) 累積順、(b) 活性の int8 量子化。重み側は整数のまま `vpdpbusd` に載るので、
// 重みの復元式 (Q4_K `d*sc*q - dmin*m`、Q5_1 `d*q + m`、Q8_0 `d*q`) は f32 経路と同一。

/// M=1 用に量子化した活性 (32 要素ブロック。`n_in % 32 == 0` が前提)。
///
/// 1 回の GEMV 呼び出しの中で 1 度だけ埋め、行ループでは読むだけにする
/// (行ごとに量子化し直さない)。
#[derive(Default)]
pub(crate) struct VnniActM1 {
    /// `n_in` 要素の int8 (`round(x / sc[g])` を `[-127, 127]` に clamp)
    pub q: Vec<i8>,
    /// `n_in / 32` のスケール (`max|x| / 127`。max が 0 のブロックは 1.0)
    pub sc: Vec<f32>,
    /// `n_in / 32` の `Σ x` (量子化前の f32。Q4_K の `Σ m x` と Q5_1 の `m Σ x` 用)
    pub gs: Vec<f32>,
    /// `n_in / 32` の `Σ q` (int)。Q8_0 は重みを +128 して u8 にするので、
    /// その分を i32 で引き戻すのに使う。
    pub sq: Vec<i32>,
    /// Q8_0 の引き戻しベクトル (8 レーン × グループ数)。レーン 0 に `128 * Σ q`、
    /// 残りは 0。ブロックごとに `_mm256_setr_epi32` を組まないための表。
    pub q8_fix: Vec<i32>,
}

impl VnniActM1 {
    /// `x` を 32 要素ブロックで int8 に量子化する (スケールはブロック単位で f32)。
    pub fn quantize(&mut self, x: &[f32]) -> Result<()> {
        let n_in = x.len();
        if n_in == 0 || n_in % 32 != 0 {
            bail!("VNNI GEMV の活性長 {} が 32 の倍数でない", n_in);
        }
        let ng = n_in / 32;
        self.q.clear();
        self.q.resize(n_in, 0);
        self.sc.clear();
        self.sc.resize(ng, 0.0);
        self.gs.clear();
        self.gs.resize(ng, 0.0);
        // ブロック長 32 固定 (`max|x| / 127`)。gs も 32 要素ごとに作られる。
        quant_act_i8(x, 1, n_in, 32, &mut self.q, &mut self.sc, &mut self.gs)?;
        self.sq.clear();
        self.q8_fix.clear();
        self.q8_fix.resize(ng * 8, 0);
        for (g, c) in self.q.chunks_exact(32).enumerate() {
            let mut s = 0i32;
            for &v in c {
                s += v as i32;
            }
            self.sq.push(s);
            self.q8_fix[g * 8] = 128 * s;
        }
        Ok(())
    }
}

/// 8 レーンの水平和 (既存 AVX2 カーネルと同じ順序)。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum8_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
    _mm_cvtss_f32(s)
}

/// 16 レーンの水平和 (`hsum8_avx2` の 2 本を足す)。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn hsum16_avx512(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castps512_ps256(v);
    // 128 ビット組を [2,3,2,3] に並べ替えると下位 256 ビットが上半分になる。
    let hi = _mm512_castps512_ps256(_mm512_shuffle_f32x4::<0b11_10_11_10>(v, v));
    hsum8_avx2(_mm256_add_ps(lo, hi))
}

/// 16 ビットの各ビットを 1 バイトずつ (0x10 / 0x00) に展開する。
///
/// Q5_1 の 5 ビット目 (`qh`) を 32 バイトの u8 に載せるために使う。
/// `gemm_q5_1_vnni` の中にも同じものがある (prefill 側はそのままにしてある)。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn spread_hi_bits(v: u16) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let mask = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
    let lo = _mm_set1_epi16(v as i16);
    let hi = _mm_set1_epi16((v >> 8) as i16);
    let a = _mm_and_si128(
        _mm_cmpeq_epi16(_mm_and_si128(lo, mask), mask),
        _mm_set1_epi16(0x10),
    );
    let b = _mm_and_si128(
        _mm_cmpeq_epi16(_mm_and_si128(hi, mask), mask),
        _mm_set1_epi16(0x10),
    );
    _mm_packus_epi16(a, b)
}

/// 数行先の行頭を L1 へ先読みする (重みは decode では毎層 cold で来る)。
///
/// 範囲は `r + PF_ROWS < rows` のときに限るので、行チャンクの外へは触らない。
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn prefetch_rows_ahead(row: *const u8, rb: usize, r: usize, rows: usize, ahead: usize) {
    use std::arch::x86_64::*;
    if ahead == 0 {
        return; // A/B 用の逃げ道 (定数なので最適化で消える)
    }
    if r + ahead < rows {
        let nx = row.add(ahead * rb);
        let mut o = 0usize;
        while o < rb {
            _mm_prefetch(nx.add(o) as *const i8, _MM_HINT_T0);
            o += 128;
        }
    }
}

/// Q4_K の M=1 VNNI カーネル。`out[r] = dot(row_r, x)` (r は渡したチャンク内)。
///
/// 1 ブロック (256 要素) = 4 個の 64 要素チャンク。各チャンクは
/// `[下位 nibble 32 B][上位 nibble 32 B]` を 1 本の 512 ビットにして `vpdpbusd`
/// 1 回で 64 MAC を取る (`gemm_q4k_vnni` と同じ nibble 順)。
/// 復元式は `y = (d*sc)*q - dmin*m` なので
/// `Σ y x = (d*sc)*sd*Σ q xq - dmin*m*Σ x` (sd は 32 要素グループの活性スケール)。
/// 最小値項の `Σ x` は量子化前の f32 ([`VnniActM1::gs`]) を使う
/// (活性スケールを掛けると最小値項だけが sd 倍に潰れる)。
///
/// # Safety
///
/// - `n_in % 256 == 0`、`blocks.len() == n_out * row_bytes(Q4K, n_in)`、
///   `act` は `n_in` 要素を量子化済み、`out.len() == n_out`。
/// - 実行 CPU が AVX-512 (F/BW/VL/DQ/VNNI) を持つこと ([`vnni_supported`])。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn gemv_q4k_vnni(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    act: &VnniActM1,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    const BLK: usize = 144; // Q4_K 1 ブロック = 256 要素
    const PF_ROWS: usize = 3;

    let nb = n_in / 256; // 行あたりのブロック数
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = act.q.as_ptr();
    let scp = act.sc.as_ptr();
    let gsp = act.gs.as_ptr();
    let nib = _mm256_set1_epi8(0x0f);

    for r in 0..n_out {
        let row = bp.add(r * rb);
        // 行全体で 1 本のベクタ累積。1 レーンあたりの項数は 4 (チャンク内の
        // 4 要素) × 4 (チャンク) × ブロック数 = 160 で、誤差は量子化より十分小さい。
        let mut acc = _mm512_setzero_ps();
        let mut minsum = 0.0f32;
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let dmin =
                half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16)).to_f32();
            let scq = std::slice::from_raw_parts(p.add(4), 12);
            let g0 = b * 8; // 32 要素グループの先頭添字
            let xb = xp.add(b * 256);
            for j in 0..4usize {
                let (s0, m0) = scale_min_k4(2 * j, scq);
                let (s1, m1) = scale_min_k4(2 * j + 1, scq);
                // 64 要素 = 2 グループ。スケールは [g(2j) ×8, g(2j+1) ×8]。
                let v0 = _mm256_set1_ps(d * s0 as f32 * *scp.add(g0 + 2 * j));
                let v1 = _mm256_set1_ps(d * s1 as f32 * *scp.add(g0 + 2 * j + 1));
                let av = _mm512_insertf32x8(_mm512_castps256_ps512(v0), v1, 1);
                let qs = _mm256_loadu_si256(p.add(16 + j * 32) as *const __m256i);
                let lo = _mm256_and_si256(qs, nib);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qs), nib);
                // 要素順: 下位 nibble が先頭 32 要素、上位 nibble が次の 32 要素。
                let qv = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                let xv = _mm512_loadu_si512(xb.add(j * 64) as *const __m512i);
                let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv, xv);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), av, acc);
                minsum += dmin * m0 as f32 * *gsp.add(g0 + 2 * j);
                minsum += dmin * m1 as f32 * *gsp.add(g0 + 2 * j + 1);
            }
        }
        prefetch_rows_ahead(row, rb, r, n_out, PF_ROWS);
        *out.get_unchecked_mut(r) = hsum16_avx512(acc) - minsum;
    }
}

/// Q5_1 の M=1 VNNI カーネル (1 ブロック = 32 要素 = 24 バイト)。
///
/// `y = d*q + m` なので `Σ y x = d*sd*Σ q xq + m*Σ x`。`vpdpbusd` (256 ビット =
/// 32 MAC) 1 回で `Σ q xq` を取り、ブロックごとに `d*sd` を掛けて累積する。
/// `m*Σ x` は量子化前の `Σ x` をスカラーで足す。
///
/// # Safety
///
/// [`gemv_q4k_vnni`] と同じ (Q5_1 は `n_in % 32 == 0` が [`row_bytes`] で保証される)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn gemv_q5_1_vnni(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    act: &VnniActM1,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    const BLK: usize = 24; // d(2) + m(2) + qh(4) + qs(16)
    const PF_ROWS: usize = 3;

    let nb = n_in / 32;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = act.q.as_ptr();
    let scp = act.sc.as_ptr();
    let gsp = act.gs.as_ptr();
    let nib = _mm_set1_epi8(0x0f);

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut acc = _mm256_setzero_ps();
        let mut msum = 0.0f32;
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let mc =
                half::f16::from_bits(std::ptr::read_unaligned(p.add(2) as *const u16)).to_f32();
            let qh = std::ptr::read_unaligned(p.add(4) as *const u32);
            let qs = _mm_loadu_si128(p.add(8) as *const __m128i);
            let nib_lo = _mm_and_si128(qs, nib);
            let nib_hi = _mm_and_si128(_mm_srli_epi16::<4>(qs), nib);
            // 要素 0..31 = [下位 nibble 16 個, 上位 nibble 16 個] | 5 ビット目
            let qv = _mm256_set_m128i(
                _mm_or_si128(nib_hi, spread_hi_bits((qh >> 16) as u16)),
                _mm_or_si128(nib_lo, spread_hi_bits(qh as u16)),
            );
            let xv = _mm256_loadu_si256(xp.add(b * 32) as *const __m256i);
            let dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qv, xv);
            let sd = *scp.add(b);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * sd), acc);
            // gs は量子化前の Σ x なので sd を掛けない (掛けると最小値項が潰れる)。
            msum += mc * *gsp.add(b);
        }
        prefetch_rows_ahead(row, rb, r, n_out, PF_ROWS);
        *out.get_unchecked_mut(r) = hsum8_avx2(acc) + msum;
    }
}

/// Q8_0 の M=1 VNNI カーネル (1 ブロック = 32 要素 = 34 バイト)。
///
/// `y = d*q` (q は i8) だが `vpdpbusd` の片側は u8 でなければならない。
/// そこで重みを `q ^ 0x80 = q + 128` で u8 にし、`128 * Σ q` を i32 のうちに
/// 引き戻す (`dpbusd` の後に `_mm256_sub_epi32`)。f32 で引くと大きな値の差し引きに
/// なって桁落ちする。`Σ q` は 32 要素グループごとに 1 回だけ作る
/// ([`VnniActM1::q8_fix`])。
///
/// # Safety
///
/// [`gemv_q4k_vnni`] と同じ。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn gemv_q8_0_vnni(
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    act: &VnniActM1,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    const BLK: usize = 34; // d(2) + qs(32)
    // Q8_0 は行が 2720 B と短く、先読みの命令数が本体に比べて重い (実測で 1T が
    // 33.7 -> 22.6 GMAC/s に落ちた)。ここだけ先読みしない。
    const PF_ROWS: usize = 0;

    let nb = n_in / 32;
    let rb = nb * BLK;
    let bp = blocks.as_ptr();
    let xp = act.q.as_ptr();
    let scp = act.sc.as_ptr();
    let fixp = act.q8_fix.as_ptr();
    let bias = _mm256_set1_epi8(-128);

    for r in 0..n_out {
        let row = bp.add(r * rb);
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let p = row.add(b * BLK);
            let d = half::f16::from_bits(std::ptr::read_unaligned(p as *const u16)).to_f32();
            let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let qu = _mm256_xor_si256(q, bias);
            let xv = _mm256_loadu_si256(xp.add(b * 32) as *const __m256i);
            let dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qu, xv);
            let dp = _mm256_sub_epi32(dp, _mm256_loadu_si256(fixp.add(b * 8) as *const __m256i));
            let sd = *scp.add(b);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * sd), acc);
        }
        prefetch_rows_ahead(row, rb, r, n_out, PF_ROWS);
        *out.get_unchecked_mut(r) = hsum8_avx2(acc);
    }
}

/// このプロセスで M=1 (decode) の VNNI GEMV を使ってよいか。
///
/// 既定は無効。`DENNO_GEMV_VNNI=1` のときだけ有効 (判定はプロセスで 1 回)。
/// prefill のバッチ経路 (`DENNO_VNNI`) とは別のスイッチにしてある
/// (decode と prefill を独立に A/B できるようにするため)。
pub fn gemv_vnni_enabled() -> bool {
    #[cfg(test)]
    {
        match GEMV_VNNI_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            0 => return false,
            1 => return vnni_supported(),
            _ => {}
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        vnni_supported()
            && matches!(
                std::env::var("DENNO_GEMV_VNNI").ok().as_deref(),
                Some("1")
            )
    })
}

/// テスト用: M=1 VNNI のゲートを上書きする (`None` で既定に戻す)。
///
/// プロセス全体の状態なので、[`gemv_vnni_guard`] (テスト内) を取ったテストだけが呼ぶこと。
#[cfg(test)]
pub(crate) fn set_gemv_vnni_for_test(on: Option<bool>) {
    let v = match on {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    GEMV_VNNI_TEST_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
static GEMV_VNNI_TEST_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// テスト用: M=1 VNNI のゲートを開け、Drop で必ず既定へ戻す (panic でも戻る)。
#[cfg(test)]
pub(crate) struct VnniGateGuard;

#[cfg(test)]
impl VnniGateGuard {
    pub(crate) fn on() -> Self {
        set_gemv_vnni_for_test(Some(true));
        VnniGateGuard
    }
}

#[cfg(test)]
impl Drop for VnniGateGuard {
    fn drop(&mut self) {
        set_gemv_vnni_for_test(None);
    }
}

/// テスト用: MoE の forward と VNNI のゲートを直列化する共有ロック。
///
/// ゲートはプロセス全体の状態なので、**ゲートを開くテストは forward を回すテストと
/// 同じミューテックスを取る**必要がある (取らないと、par/seq のビット一致を
/// 前後 2 回の呼び出しで見ているテストの間にゲートが開いて落ちる)。
/// `qwen4exp` 側の `moe_test_guard` もここを指す。
#[cfg(test)]
pub(crate) fn moe_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    match L.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// テスト用: ゲートを触るテストの直列化 ([`moe_test_lock`] と同じミューテックス)。
#[cfg(test)]
pub(crate) fn gemv_vnni_test_guard() -> std::sync::MutexGuard<'static, ()> {
    moe_test_lock()
}

/// テスト用: M=1 VNNI カーネルが発火した回数 (プロセス全体)。
#[cfg(test)]
static GEMV_VNNI_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn gemv_vnni_fired() {
    #[cfg(test)]
    GEMV_VNNI_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// テスト用: M=1 VNNI カーネルが発火した累計回数。
#[cfg(test)]
pub(crate) fn gemv_vnni_calls() -> usize {
    GEMV_VNNI_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

// 活性の量子化を 1 回だけ行うためのスクラッチ (スレッドごとに使い回す)。
// GEMV は 1 トークンで 1440 回呼ばれるので、呼び出しごとに `Vec` を 5 本
// 確保しない (行並列のワーカーも同じスレッドのスクラッチを再利用する)。
thread_local! {
    static GEMV_VNNI_ACT: std::cell::RefCell<VnniActM1> =
        std::cell::RefCell::new(VnniActM1::default());
}

/// Flash-Next の decode (M=1) 用 VNNI GEMV。使えたときだけ `true` を返す。
///
/// - 対象は Q4_K / Q5_1 / Q8_0。`n_in` は Q4_K が 256 の倍数、Q5_1 / Q8_0 が 32 の倍数。
/// - `DENNO_GEMV_VNNI=1` が無い / AVX-512 VNNI が無い / 対象外の型・形 → `Ok(false)`
///   (呼び出し側は [`expert_gemv_any`] へ落とす)。
/// - [`expert_gemv_any`] の既定動作は変えない (27B のビット一致契約に触らない)。
pub fn expert_gemv_any_vnni(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<bool> {
    expert_gemv_any_vnni_inner(ty, blocks, n_in, n_out, x, out, true)
}

/// [`expert_gemv_any_vnni`] の**行並列を使わない**版。
///
/// [`expert_gemv_any_seq`] と同じ用途 (外側で expert を並列化しているとき)。
/// 行は独立なので、行の分割の有無で各要素の計算順序は変わらない
/// (どちらの入口も同じカーネル・同じ活性量子化を通るので結果は一致する)。
pub fn expert_gemv_any_vnni_seq(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<bool> {
    expert_gemv_any_vnni_inner(ty, blocks, n_in, n_out, x, out, false)
}

/// [`expert_gemv_any_vnni_seq`] の**行範囲**版 (P70)。
///
/// [`expert_gemv_any_rows`] と同じ用途 (decode の expert 寄与の平坦化)。
/// VNNI が無効なときは `Ok(false)` を返し、呼び出し側は f32 の行範囲入口へ落ちる。
#[allow(clippy::too_many_arguments)]
pub fn expert_gemv_any_vnni_rows(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<bool> {
    if !gemv_vnni_enabled() {
        return Ok(false);
    }
    let (sub, nrows) = check_row_range(ty, blocks, n_in, n_out, r0, r1, out.len())?;
    expert_gemv_any_vnni_inner(ty, sub, n_in, nrows, x, out, false)
}

fn expert_gemv_any_vnni_inner(
    ty: GgmlType,
    blocks: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    out: &mut [f32],
    par: bool,
) -> Result<bool> {
    // ゲートを最初に見る (既定 off のときは引数検証もせずに f32 経路へ返す)。
    if !gemv_vnni_enabled() {
        return Ok(false);
    }
    match ty {
        GgmlType::Q4K if n_in % 256 == 0 && n_in > 0 => {}
        GgmlType::Q5_1 | GgmlType::Q8_0 if n_in % 32 == 0 && n_in > 0 => {}
        _ => return Ok(false),
    }
    let rb = check_gemv_args(ty, blocks, n_in, n_out, x, out)?;

    #[cfg(target_arch = "x86_64")]
    {
        GEMV_VNNI_ACT.with(|cell| {
            let mut act = cell.borrow_mut();
            act.quantize(x)?;
            gemv_vnni_fired();
            // クロージャには `&VnniActM1` だけを渡す (RefMut を持たせると !Sync)。
            let a: &VnniActM1 = &act;
            // SAFETY: check_gemv_args が blocks/x/out の長さと n_in の粒度を検証済みで、
            // 直前の n_in % 256 / % 32 の確認と vnni_supported() (gemv_vnni_enabled が
            // 見ている) がカーネルの前提を満たす。行は独立なので分割しても値は変わらない。
            for_each_row_chunk(
                blocks,
                n_out,
                rb,
                out,
                par,
                PAR_MIN_ROWS,
                PAR_MIN_CHUNK_ROWS,
                0,
                |b, o| unsafe {
                    match ty {
                        GgmlType::Q4K => gemv_q4k_vnni(b, n_in, o.len(), a, o),
                        GgmlType::Q5_1 => gemv_q5_1_vnni(b, n_in, o.len(), a, o),
                        GgmlType::Q8_0 => gemv_q8_0_vnni(b, n_in, o.len(), a, o),
                        _ => unreachable!("対象外の型は上で弾いている"),
                    }
                },
            );
            Ok(true)
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (rb, par);
        Ok(false)
    }
}

// ===========================================================================
// 可変 m の grouped GEMM: タスク表 (Segment) と CPU 参照実装
// ===========================================================================
//
// 1 層ぶんの expert 呼び出しを「expert ごとの (m, 入力の範囲, 出力の範囲)」の列に
// ならしたもの。GPU 側 (重みを都度転送して可変 m の GEMM を回すカーネル) に渡す
// 入力形式と、その正解データを出す CPU 参照実装をここに置く。推論経路には
// 接続しない (既存の flat / legacy 経路の数値は 1 ビットも変えない)。
//
// - `Segment` は GPU の引数にそのまま載る固定幅 (`u16` / `u32`)。
//   オフセットは **f32 要素単位** (バイトではない)。
// - 並びは **m の降順** (同 m は expert 昇順)。GPU 側のブロック割当で重い仕事が
//   先に始まるようにするため。segment は互いに素な範囲を書くだけなので、
//   並び順は値に影響しない。
// - `xs` は expert ごとにトークンを詰め直した入力 (m_total × n_in)、
//   `outs` は同じ行順の出力 (m_total × n_out)。行 → 元トークンの対応は
//   呼び出し側の gather 索引 (`by_expert[expert][i].0`) と同じ。

/// 1 層ぶんの expert 呼び出し 1 本 (可変 m の grouped GEMM の 1 単位)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// 重みの何番目の expert か。
    pub expert: u16,
    /// この expert に割り当たったトークン数。
    pub m: u32,
    /// `xs` の先頭 (f32 要素単位)。範囲は `m * n_in`。
    pub x_off: u32,
    /// `outs` の先頭 (f32 要素単位)。範囲は `m * n_out`。
    pub out_off: u32,
}

/// [`build_grouped_batch`] の結果 (タスク表 + 詰め直した入力)。
#[derive(Debug, Clone)]
pub struct GroupedBatch {
    /// m の降順 (同 m は expert 昇順) のタスク表。
    pub segs: Vec<Segment>,
    /// expert ごとに詰め直した入力 (`m_total × n_in`、行優先)。
    pub xs: Vec<f32>,
    /// `xs` / `outs` の行数 (= Σ m)。
    pub m_total: usize,
}

impl GroupedBatch {
    /// `outs` に必要な要素数 (`m_total * n_out`)。
    pub fn outs_len(&self, n_out: usize) -> usize {
        self.m_total * n_out
    }
}

/// gather 索引から segment 表と詰め直した入力を作る。
///
/// `by_expert[expert]` は既存の flat 経路と同じ形 (`(トークン, ルータのスロット)`
/// の列、expert 内はトークン昇順)。`xs` はトークン優先の入力 (`nt × n_in`)。
///
/// 行の詰め方は既存の gather と同一 (expert 内はトークン昇順) だが、segment を
/// **m の降順** に並べるので `xs` の行順もその並びになる。`outs` は呼び出し側が
/// `outs_len(n_out)` 要素で確保する (中身は [`grouped_expert_gemm_cpu`] が全部書く)。
pub fn build_grouped_batch(
    by_expert: &[Vec<(usize, usize)>],
    xs: &[f32],
    n_in: usize,
    n_out: usize,
) -> Result<GroupedBatch> {
    if n_in == 0 {
        bail!("build_grouped_batch: n_in が 0");
    }
    if n_out == 0 {
        bail!("build_grouped_batch: n_out が 0");
    }
    if xs.len() % n_in != 0 {
        bail!(
            "build_grouped_batch: xs の長さ {} が n_in={} で割り切れない",
            xs.len(),
            n_in
        );
    }
    let nt = xs.len() / n_in;

    // 1. 空でない expert と件数を集める。
    let mut active: Vec<(usize, usize)> = Vec::new(); // (expert, m)
    let mut m_total = 0usize;
    for (ei, picks) in by_expert.iter().enumerate() {
        if picks.is_empty() {
            continue;
        }
        for &(t, _) in picks {
            if t >= nt {
                bail!(
                    "build_grouped_batch: expert {ei} のトークン {t} が範囲外 (nt={nt})"
                );
            }
        }
        active.push((ei, picks.len()));
        m_total += picks.len();
    }

    // 2. m の降順・同 m は expert 昇順 (決定的な並び)。
    active.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 3. オフセットを詰めながら gather する (行は segment の並びに従う)。
    let mut segs: Vec<Segment> = Vec::with_capacity(active.len());
    let mut gx: Vec<f32> = vec![0.0; m_total * n_in];
    let (mut xo, mut oo) = (0usize, 0usize);
    for (ei, m) in active {
        let x_off = u32::try_from(xo)
            .map_err(|_| anyhow::anyhow!("build_grouped_batch: x_off {xo} が u32 を超える"))?;
        let out_off = u32::try_from(oo)
            .map_err(|_| anyhow::anyhow!("build_grouped_batch: out_off {oo} が u32 を超える"))?;
        let expert = u16::try_from(ei)
            .map_err(|_| anyhow::anyhow!("build_grouped_batch: expert {ei} が u16 を超える"))?;
        let m32 = u32::try_from(m)
            .map_err(|_| anyhow::anyhow!("build_grouped_batch: m {m} が u32 を超える"))?;
        for (i, &(t, _)) in by_expert[ei].iter().enumerate() {
            let dst = xo + i * n_in;
            gx[dst..dst + n_in].copy_from_slice(&xs[t * n_in..(t + 1) * n_in]);
        }
        segs.push(Segment {
            expert,
            m: m32,
            x_off,
            out_off,
        });
        xo += m * n_in;
        oo += m * n_out;
    }
    // 4. 合計の検算 (Σ m == m_total、x/out の範囲が総量に一致)。
    if xo != m_total * n_in || oo != m_total * n_out {
        bail!(
            "build_grouped_batch: 合計が合わない (Σm={m_total}, x={xo}/{}, out={oo}/{})",
            m_total * n_in,
            m_total * n_out
        );
    }
    Ok(GroupedBatch {
        segs,
        xs: gx,
        m_total,
    })
}

/// segment 表の整合性を検証し、`m_total` を返す。
///
/// 契約: `x_off` / `out_off` は 0 から**隙間なく連続**し (重複・飛びなし)、
/// 最後の segment の終端が `xs_len` / `outs_len` に一致する。
/// `m == 0` の segment は認めない (GPU 側で空タスクを回さない)。
pub fn check_segments(
    segs: &[Segment],
    n_in: usize,
    n_out: usize,
    xs_len: usize,
    outs_len: usize,
) -> Result<usize> {
    let (mut xo, mut oo, mut m_total) = (0usize, 0usize, 0usize);
    for (i, s) in segs.iter().enumerate() {
        if s.m == 0 {
            bail!("segment {i}: m が 0");
        }
        if s.x_off as usize != xo {
            bail!(
                "segment {i}: x_off {} が連続でない (期待 {xo})",
                s.x_off
            );
        }
        if s.out_off as usize != oo {
            bail!(
                "segment {i}: out_off {} が連続でない (期待 {oo})",
                s.out_off
            );
        }
        xo += s.m as usize * n_in;
        oo += s.m as usize * n_out;
        m_total += s.m as usize;
    }
    if xo != xs_len {
        bail!("segment の x 範囲の合計 {xo} が xs の長さ {xs_len} と違う");
    }
    if oo != outs_len {
        bail!("segment の out 範囲の合計 {oo} が outs の長さ {outs_len} と違う");
    }
    Ok(m_total)
}

/// CPU 参照実装 (GPU カーネルの正解データ)。
///
/// Segment ごとに「expert の重み (量子化ブロック) を 1 行ずつ f32 に開いて、
/// `xs` の m 行と内積を取る」。`weights[expert]` は [`ExpertSlice`] で切り出した
/// 1 expert ぶんのバイト列 (`n_out * row_bytes(ty, n_in)`)。
///
/// # ビット一致の根拠
///
/// 行のデコードは [`crate::kquant::dequant_row_into`] (中身は [`crate::kquant::dequant_block`]
/// を 1 ブロックずつ呼ぶだけ)、内積は [`dot_seq`] (`0..n_in` の昇順に
/// `acc += w[i] * x[i]`)。これは [`expert_gemm_scalar`] の
/// `gemm_rows_scalar` と同じ演算列 (ブロック昇順・ブロック内要素昇順の逐次加算)
/// なので、**丸めの順序が変わらずビット一致**する。
///
/// 行 (`n_out`) とトークンのループは segment 内で独立、segment 同士も互いに素な
/// 範囲を書くので、どの順に回しても値は変わらない。
///
/// 注意: 本体の推論で使う融合カーネル ([`gemm_rows`] の AVX2 版) は
/// レーン累積のため**この参照とは丸め順が違う** (相対 1e-6 程度)。GPU との
/// 比較相手は、モジュール冒頭の契約どおりスカラー経路 (= この関数) にする。
#[allow(clippy::too_many_arguments)]
pub fn grouped_expert_gemm_cpu(
    ty: GgmlType,
    weights: &[&[u8]],
    n_in: usize,
    n_out: usize,
    segs: &[Segment],
    xs: &[f32],
    outs: &mut [f32],
) -> Result<()> {
    let rb = row_bytes(ty, n_in)?;
    check_segments(segs, n_in, n_out, xs.len(), outs.len())?;
    grouped_range_cpu(ty, rb, n_in, n_out, weights, segs, xs, 0, outs)
}

/// [`grouped_expert_gemm_cpu`] の本体 (segment の部分列を回す)。
///
/// `outs` は全体の `out_base` 要素目から始まる部分スライス。並列化するときは
/// segment の列を切り、その先頭の `out_off` を `out_base` にして渡す
/// (segment の範囲は連続なので、切り口は必ず重ならない部分スライスになる)。
#[allow(clippy::too_many_arguments)]
fn grouped_range_cpu(
    ty: GgmlType,
    rb: usize,
    n_in: usize,
    n_out: usize,
    weights: &[&[u8]],
    segs: &[Segment],
    xs: &[f32],
    out_base: usize,
    outs: &mut [f32],
) -> Result<()> {
    let want_b = n_out
        .checked_mul(rb)
        .ok_or_else(|| anyhow::anyhow!("1 expert のバイト数が usize を溢れる (n_out={n_out})"))?;
    let mut w = vec![0.0f32; n_in];
    for (i, seg) in segs.iter().enumerate() {
        let ei = seg.expert as usize;
        let Some(blocks) = weights.get(ei) else {
            bail!("segment {i}: expert {ei} の重みが無い (weights={})", weights.len());
        };
        if blocks.len() != want_b {
            bail!(
                "segment {i}: expert {ei} の重みの長さ {} が n_out * row_bytes = {want_b} と違う",
                blocks.len()
            );
        }
        let m = seg.m as usize;
        let x0 = seg.x_off as usize;
        let o0 = seg.out_off as usize - out_base;
        for r in 0..n_out {
            dequant_row_into(ty, &blocks[r * rb..(r + 1) * rb], &mut w);
            for t in 0..m {
                let xb = &xs[x0 + t * n_in..x0 + (t + 1) * n_in];
                outs[o0 + t * n_out + r] = dot_seq(&w, xb);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! 実ファイルはこのコンテナから見えないので、ブロックはテスト内で組み立てる。
    //! 期待値は「dequant_row + 素直な逐次内積」を独立に書き下した参照ループと
    //! `to_bits()` で比較する (Q8_0 の 1 本だけは手計算値も突き合わせる)。

    use super::*;
    use crate::kquant::dequant_row;

    const N_IN: usize = 256;
    const N_OUT: usize = 4;
    const N_EXPERT: usize = 3;

    /// テスト用の決定的バイト列 (0..=255)。
    fn pat(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    fn f16_bytes(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    /// IQ4_XS の 1 ブロック (136 B = d f16 + scales_h u16 + scales_l u8x4 + qs u8x128)。
    ///
    /// dequant は任意のバイト列で決定的 (KVALUES_IQ4NL の 4bit テーブル参照) なので、
    /// スケール類だけ有限値に固定して残りを決定的パターンに詰める。
    /// 値そのものの正しさは `dequant_row` 参照との比較 (既存テスト) が担保し、
    /// ここでは「行の分割で値が変わらない」ことだけを見る。
    fn iq4_xs_block(seed: u32) -> Vec<u8> {
        let ts = GgmlType::IQ4Xs.type_size();
        let mut b = vec![0u8; ts];
        b[0..2].copy_from_slice(&f16_bytes(0.01));
        // scales_h の上位 2bit (ib 8..16) は 0..3 に制限しなくてもよい (2bit しか読まない)。
        let sh = (pat(0, seed) as u16) | (((pat(1, seed) as u16) & 0x3) << 8);
        b[2..4].copy_from_slice(&sh.to_le_bytes());
        for i in 4..ts {
            b[i] = pat(i, seed);
        }
        b
    }

    /// IQ4_XS の重み行列 (行優先の生バイト)。`k` は 256 の倍数。
    fn iq4_xs_weights(k: usize, n: usize, seed: u32) -> Vec<u8> {
        assert_eq!(k % 256, 0, "IQ4_XS のブロックは 256 要素");
        let nblk = k / 256;
        let mut v = Vec::new();
        for r in 0..n {
            for blk in 0..nblk {
                v.extend_from_slice(&iq4_xs_block((seed as usize * 10_000 + r * 100 + blk) as u32));
            }
        }
        v
    }

    /// 1 ブロックを組み立てる。スケール類は有限値に固定する
    /// (生バイトをそのまま d に入れると f16 が NaN/Inf になり、テストが無意味になる)。
    fn make_block(ty: GgmlType, seed: u32) -> Vec<u8> {
        let ts = ty.type_size();
        let mut b = vec![0u8; ts];
        match ty {
            // d(2) + dmin(2) + scales[12] + qs[128]
            GgmlType::Q4K => {
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                b[2..4].copy_from_slice(&f16_bytes(0.005));
                for i in 4..16 {
                    // 下位 6bit = scale (0..63)、上位 2bit = min の上位ビット
                    b[i] = (pat(i, seed) & 0x3f) | ((pat(i + 7, seed) & 0x3) << 6);
                }
                for i in 16..144 {
                    b[i] = pat(i, seed);
                }
            }
            // d(2) + dmin(2) + scales[12] + qh[32] + qs[128]
            GgmlType::Q5K => {
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                b[2..4].copy_from_slice(&f16_bytes(0.005));
                for i in 4..16 {
                    b[i] = (pat(i, seed) & 0x3f) | ((pat(i + 7, seed) & 0x3) << 6);
                }
                for i in 16..176 {
                    b[i] = pat(i, seed);
                }
            }
            // d(2) + m(2) + qh(4) + qs[16]
            GgmlType::Q5_1 => {
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                b[2..4].copy_from_slice(&f16_bytes(0.005));
                for i in 4..24 {
                    b[i] = pat(i, seed);
                }
            }
            // d(2) + qs[32]
            GgmlType::Q8_0 => {
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                for i in 2..34 {
                    b[i] = pat(i, seed);
                }
            }
            // d(2) + qs[64] + qh[8] + signs[32] + scales[4]。
            // 全バイトが有効 (qs の 9bit 格子インデックスは 0..511 すべて表に有る)。
            GgmlType::IQ3S => {
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                for i in 2..110 {
                    b[i] = pat(i, seed);
                }
            }
            // task 3711: IQ 系 4 型 (m=1 カーネルの比較用)。
            // どれも全バイトが有効 (格子インデックスは表の全範囲、符号も 7 bit)。
            GgmlType::IQ3Xxs => {
                // d(2) + qs[64] (格子 0..255) + aux[32] (符号 7 bit + スケール 3 bit)。
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                for i in 2..98 {
                    b[i] = pat(i, seed);
                }
            }
            GgmlType::IQ4Nl => {
                // d(2) + qs[16] (4 bit の 16 エントリ表)。
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                for i in 2..18 {
                    b[i] = pat(i, seed);
                }
            }
            GgmlType::IQ2S => {
                // d(2) + qs[32] + qh[8] + signs[32] + scales[8]。
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                for i in 2..82 {
                    b[i] = pat(i, seed);
                }
            }
            GgmlType::Q2_0 => {
                // d(2) + qs[16] (2 bit x 4)。
                b[0..2].copy_from_slice(&f16_bytes(0.01));
                for i in 2..18 {
                    b[i] = pat(i, seed);
                }
            }
            other => panic!("テスト対象外の型: {:?}", other),
        }
        b
    }

    /// 1 expert ぶんのブロック列を、`(expert, row, block)` ごとに別 seed で組む。
    fn make_expert(ty: GgmlType, n_in: usize, n_out: usize, e: usize) -> Vec<u8> {
        let bs = ty.blck_size();
        let nblk = n_in / bs;
        let mut v = Vec::new();
        for r in 0..n_out {
            for blk in 0..nblk {
                let seed = (e * 10_000 + r * 100 + blk) as u32;
                v.extend_from_slice(&make_block(ty, seed));
            }
        }
        v
    }

    /// expert テンソル全体 (expert が最外で連結)。
    fn make_tensor(ty: GgmlType, n_in: usize, n_out: usize, n_expert: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for e in 0..n_expert {
            v.extend_from_slice(&make_expert(ty, n_in, n_out, e));
        }
        v
    }

    fn make_x(n_in: usize) -> Vec<f32> {
        (0..n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect()
    }

    /// 参照: `dequant_row` (Vec 確保版) + 素直な逐次内積。
    fn ref_gemv(ty: GgmlType, blocks: &[u8], n_in: usize, n_out: usize, x: &[f32]) -> Vec<f32> {
        let rb = row_bytes(ty, n_in).unwrap();
        let mut out = vec![0.0f32; n_out];
        for r in 0..n_out {
            let w = dequant_row(ty, &blocks[r * rb..(r + 1) * rb], n_in);
            let mut acc = 0.0f32;
            for i in 0..n_in {
                acc += w[i] * x[i];
            }
            out[r] = acc;
        }
        out
    }

    /// P70: 行範囲入口 ([`expert_gemv_any_rows`]) は全行入口
    /// ([`expert_gemv_any_seq`]) とビット一致する (行は独立)。
    #[test]
    fn any_rows_matches_any_seq() {
        for (ty, n_in) in [
            (GgmlType::Q4K, 512usize),
            (GgmlType::Q5_1, 256),
            (GgmlType::Q8_0, 256),
        ] {
            let n_out = 96usize;
            let blocks = make_expert(ty, n_in, n_out, 0);
            let x = make_x(n_in);
            let mut want = vec![0.0f32; n_out];
            expert_gemv_any_seq(ty, &blocks, n_in, n_out, &x, &mut want).expect("全行");

            // 端数が出る範囲 (1..95) と 0 開始・末尾までを混ぜる。
            for (r0, r1) in [(0usize, 32usize), (32, 64), (64, 96), (0, 96), (1, 95)] {
                let mut got = vec![0.0f32; r1 - r0];
                expert_gemv_any_rows(ty, &blocks, n_in, n_out, r0, r1, &x, &mut got)
                    .expect("行範囲");
                expect_bits(&got, &want[r0..r1]);
            }

            // 範囲・長さの誤りは落ちる (静かに別の行を読まない)。
            let mut one = [0.0f32; 1];
            assert!(expert_gemv_any_rows(ty, &blocks, n_in, n_out, 5, 5, &x, &mut one).is_err());
            let mut over = vec![0.0f32; n_out + 1];
            assert!(
                expert_gemv_any_rows(ty, &blocks, n_in, n_out, 0, n_out + 1, &x, &mut over).is_err()
            );
            let mut short = vec![0.0f32; 31];
            assert!(
                expert_gemv_any_rows(ty, &blocks, n_in, n_out, 0, 32, &x, &mut short).is_err()
            );
            // expert 全体でないブロック列 (1 行ぶん欠けた列) も落ちる。
            let mut cut = blocks.clone();
            cut.truncate(cut.len() - row_bytes(ty, n_in).unwrap());
            let mut all = vec![0.0f32; n_out];
            assert!(
                expert_gemv_any_rows(ty, &cut, n_in, n_out, 0, n_out, &x, &mut all).is_err()
            );
        }
    }

    /// task 117: IQ3_S m=1 融合 ([`gemv_iq3s_avx2`]、decode 経路) vs classic スカラー
    /// vs f64 真値。バッチ版 (`iq3s_gemm_batch_matches_scalar_and_f64_accuracy`) と
    /// 同じ立て方。融合と classic は累積順が違うのでビット一致しない
    /// (相対 1e-5 程度)、f64 真値に対する誤差は classic より大幅に悪くならない。
    #[test]
    fn iq3s_gemv_m1_matches_scalar_and_f64_accuracy() {
        if !fused_ready("iq3s_gemv_m1_matches_scalar_and_f64_accuracy") {
            return;
        }
        let _g = moe_test_lock();
        set_iq3s_fast_for_test(Some(true));
        for (n_in, n_out) in [(256usize, 8usize), (2560, 640), (512, 2560)] {
            let blocks = make_expert(GgmlType::IQ3S, n_in, n_out, 0);
            let rb = row_bytes(GgmlType::IQ3S, n_in).unwrap();
            let x = make_x(n_in);
            let mut fused = vec![0f32; n_out];
            expert_gemv(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut fused).unwrap();
            assert!(
                fused.iter().any(|v| *v != 0.0),
                "n_in={n_in}: 出力が全 0 (経路の生死が分からない)"
            );
            let mut scalar = vec![0f32; n_out];
            expert_gemv_scalar(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut scalar).unwrap();
            let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
            for r in 0..n_out {
                let w = dequant_row(GgmlType::IQ3S, &blocks[r * rb..(r + 1) * rb], n_in);
                let mut acc = 0.0f64;
                for i in 0..n_in {
                    acc += w[i] as f64 * x[i] as f64;
                }
                let truth = acc as f32;
                let diff = (fused[r] - scalar[r]).abs();
                d_fs = d_fs.max(diff);
                d_ft = d_ft.max((fused[r] - truth).abs());
                d_st = d_st.max((scalar[r] - truth).abs());
                // 許容は「絶対 1e-4 + 相対 1e-5」(task 95/98 の gemv テストと同じ)。
                // 相対 1e-5 単独では classic 側自身の 2560 項逐次 f32 累積誤差
                // (実測 2.5e-5 絶対) より厳しく、累積順の差として成立しない。
                let tol = 1e-4 + 1e-5 * scalar[r].abs();
                assert!(
                    diff <= tol,
                    "n_in={n_in} r={r}: 融合 {} とスカラー {} の差 {diff} が許容 {tol} を超える",
                    fused[r],
                    scalar[r]
                );
            }
            assert!(
                d_ft <= d_st + 1e-4,
                "n_in={n_in}: m=1 融合の f64 真値誤差 {d_ft:.3e} が classic の {d_st:.3e} を大きく超えた"
            );
            eprintln!(
                "IQ3_S gemv m=1 {n_out}x{n_in}: 融合vsスカラー {d_fs:.3e} / f64真値差 融合 {d_ft:.3e} classic {d_st:.3e}"
            );
        }
        set_iq3s_fast_for_test(None);
    }

    /// task 117: IQ3_S m=1 融合の行チャンク不変性。行範囲入口
    /// ([`expert_gemv_any_rows`]) と行並列 ([`expert_gemv_any`] / 門番を下げた
    /// [`expert_gemv_par_min`]) のどの分割でも全行入口 ([`expert_gemv_any_seq`])
    /// と `to_bits()` 一致する (行は独立)。par が実際に発火したことは
    /// [`ROW_PAR_REGIONS`] で見る (緑は発火の証拠にならない)。
    #[test]
    fn iq3s_gemv_m1_row_chunk_invariance_and_par_fires() {
        if !fused_ready("iq3s_gemv_m1_row_chunk_invariance_and_par_fires") {
            return;
        }
        let _g = moe_test_lock();
        set_iq3s_fast_for_test(Some(true));
        let (n_in, n_out) = (256usize, 1024usize);
        let blocks = make_expert(GgmlType::IQ3S, n_in, n_out, 0);
        let x = make_x(n_in);
        let mut want = vec![0f32; n_out];
        expert_gemv_any_seq(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut want).unwrap();

        // flat decode 入口の行範囲 (1 タスク = 1 行チャンクの形)。
        for (r0, r1) in [(0usize, 1usize), (0, 64), (100, 356), (1023, 1024), (0, 1024)] {
            let mut got = vec![0f32; r1 - r0];
            expert_gemv_any_rows(GgmlType::IQ3S, &blocks, n_in, n_out, r0, r1, &x, &mut got)
                .unwrap();
            expect_bits(&got, &want[r0..r1]);
        }

        // 行並列 (par)。1024 行 >= PAR_MIN_ROWS (512) なので発火する。
        let before = ROW_PAR_REGIONS.load(std::sync::atomic::Ordering::Relaxed);
        let mut par_out = vec![0f32; n_out];
        expert_gemv_any(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut par_out).unwrap();
        let after = ROW_PAR_REGIONS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "行並列 region が発火していない (分割の証拠が無い)");
        expect_bits(&par_out, &want);

        // 門番を下げた経路 (min_chunk 16) でも同じ値 (チャンク幅が変わる別の分割)。
        let mut tight = vec![0f32; n_out];
        expert_gemv_par_min(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut tight, 1).unwrap();
        expect_bits(&tight, &want);
        set_iq3s_fast_for_test(None);
    }

    /// task 117: IQ3_S は `n_in` が 256 の倍数でないと拒否される (融合分岐の前の
    /// [`check_gemv_args`] で落ちる。扱いは task 117 前と同じ)。
    #[test]
    fn iq3s_gemv_m1_ragged_n_in_rejected() {
        let _g = moe_test_lock();
        set_iq3s_fast_for_test(Some(true));
        let n_in = 256 + 128; // 384: 256 の倍数でない
        let n_out = 4usize;
        let blocks = vec![0u8; 8 * 110 * n_out];
        let x = vec![0.5f32; n_in];
        let mut out = vec![0f32; n_out];
        assert!(
            expert_gemv(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut out).is_err(),
            "n_in={n_in} が通ってしまった"
        );
        assert!(row_bytes(GgmlType::IQ3S, n_in).is_err());
        set_iq3s_fast_for_test(None);
    }

    /// task 117 マイクロベンチ (手動・相対比較用): IQ3_S m=1 の classic vs 融合。
    /// 実形状 (n_in=2560, n_out=640、1 行列 704 KB)。hot = 1 行列常駐、
    /// cold = 32 行列 (合計 22.5 MB) を巡回して L3 (16 MB) を溢れさせる。
    /// 1T は逐次入口、8T は 8 スレッドの rayon プールで行並列。
    /// 交互に測って rep の min を取る (このコンテナはホスト共有で負荷が揺れる)。
    /// `cargo test --release -p denno-engine --lib bench_iq3s_gemv_m1 -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn bench_iq3s_gemv_m1() {
        use std::hint::black_box;
        use std::time::Instant;
        let _g = moe_test_lock();
        let (n_in, n_out) = (2560usize, 640usize);
        let rb = row_bytes(GgmlType::IQ3S, n_in).unwrap(); // 1100 B/行
        let bytes = n_out * rb; // 704_000 B = 1 行列ぶんの重み
        let n_mat = 32usize; // 22.5 MB > L3 16 MB
        let mats: Vec<Vec<u8>> = (0..n_mat)
            .map(|m| make_expert(GgmlType::IQ3S, n_in, n_out, m))
            .collect();
        let x = make_x(n_in);
        let mut out = vec![0f32; n_out];
        let reps = 30usize;

        // ウォームアップ (初回のページフォルト / テーブル populate を外す)。
        set_iq3s_fast_for_test(Some(true));
        expert_gemv_any_seq(GgmlType::IQ3S, &mats[0], n_in, n_out, &x, &mut out).unwrap();
        set_iq3s_fast_for_test(Some(false));
        expert_gemv_any_seq(GgmlType::IQ3S, &mats[0], n_in, n_out, &x, &mut out).unwrap();

        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        for (tag, hot) in [("hot", true), ("cold", false)] {
            for threads in [1usize, 8] {
                let (mut f_min, mut s_min) = (f64::INFINITY, f64::INFINITY);
                for rep in 0..reps {
                    let mi = if hot { 0 } else { rep % n_mat };
                    let mat = mats[mi].as_slice();
                    let mut run = |fused: bool| -> f64 {
                        set_iq3s_fast_for_test(Some(fused));
                        let t0 = Instant::now();
                        if threads == 1 {
                            expert_gemv_any_seq(GgmlType::IQ3S, mat, n_in, n_out, &x, &mut out)
                                .unwrap();
                        } else {
                            pool.install(|| {
                                expert_gemv_any(GgmlType::IQ3S, mat, n_in, n_out, &x, &mut out)
                                    .unwrap();
                            });
                        }
                        t0.elapsed().as_secs_f64()
                    };
                    f_min = f_min.min(run(true));
                    s_min = s_min.min(run(false));
                }
                set_iq3s_fast_for_test(None);
                black_box(&out);
                let f_gb = bytes as f64 / f_min / 1e9;
                let s_gb = bytes as f64 / s_min / 1e9;
                eprintln!(
                    "[bench117] IQ3_S m=1 {tag} {threads}T: fused {f_gb:.2} GB/s  classic {s_gb:.2} GB/s  ratio {:.2}x",
                    f_gb / s_gb
                );
            }
        }
    }

    fn expect_bits(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "長さが違う");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "row {} がビット一致しない: got={} ({:#010x}) want={} ({:#010x})",
                i,
                g,
                g.to_bits(),
                w,
                w.to_bits()
            );
        }
    }

    const ALL_TYPES: [GgmlType; 4] =
        [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q5_1, GgmlType::Q8_0];

    // ---- 1. スライス切り出し ------------------------------------------------

    #[test]
    fn slice_matches_manual_expert_split() {
        for ty in ALL_TYPES {
            let tensor = make_tensor(ty, N_IN, N_OUT, N_EXPERT);
            let total = tensor.len();
            let mut covered = 0usize;
            for e in 0..N_EXPERT {
                let sl = ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, e).unwrap();
                let want = make_expert(ty, N_IN, N_OUT, e);
                assert_eq!(sl.len, want.len(), "{:?}: expert {} の len が違う", ty, e);
                assert_eq!(
                    &tensor[sl.off..sl.end()],
                    &want[..],
                    "{:?}: expert {} の範囲が手で分割した範囲と違う",
                    ty,
                    e
                );
                covered += sl.len;
            }
            assert_eq!(covered, total, "{:?}: スライスが全体を過不足なく覆っていない", ty);
            // 最後の expert の終端がテンソル総バイト数に一致する
            let last = ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, N_EXPERT - 1).unwrap();
            assert_eq!(last.end(), total, "{:?}: 最終 expert の終端が総バイト数と違う", ty);
        }
    }

    #[test]
    fn slice_offset_is_contiguous_and_ordered() {
        let ty = GgmlType::Q4K;
        let rb = row_bytes(ty, N_IN).unwrap();
        let per = N_OUT * rb;
        for e in 0..N_EXPERT {
            let sl = ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, e).unwrap();
            assert_eq!(sl.off, e * per);
            assert_eq!(sl.len, per);
        }
    }

    // ---- 2. GEMV が dequant_row + 逐次内積とビット一致 -----------------------

    #[test]
    fn gemv_bits_equal_dequant_row_and_sequential_dot() {
        // Q4_K の `expert_gemv` は AVX2+FMA の融合カーネルへ振れるようになったので、
        // ここは**スカラー経路 (`expert_gemv_scalar`) の値を固定する**。
        // 融合経路の一致は `q4k_fused_matches_scalar_within_tolerance` が見る。
        let x = make_x(N_IN);
        for ty in ALL_TYPES {
            let tensor = make_tensor(ty, N_IN, N_OUT, N_EXPERT);
            for e in 0..N_EXPERT {
                let sl = ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, e).unwrap();
                let blocks = &tensor[sl.off..sl.end()];
                let mut got = vec![0.0f32; N_OUT];
                expert_gemv_scalar(ty, blocks, N_IN, N_OUT, &x, &mut got).unwrap();
                let want = ref_gemv(ty, blocks, N_IN, N_OUT, &x);
                expect_bits(&got, &want);
                // 縮退していないこと (全行 0 なら一致しても意味が無い)
                assert!(
                    got.iter().any(|v| *v != 0.0),
                    "{:?}: expert {} の出力が全 0",
                    ty,
                    e
                );
                assert!(got.iter().all(|v| v.is_finite()), "{:?}: 非有限値", ty);
            }
        }
    }

    #[test]
    fn gemv_on_extracted_slice_equals_gemv_on_standalone_bytes() {
        // ExpertSlice で切り出したバイト列と、expert 単体で組んだバイト列は同一のはず。
        let x = make_x(N_IN);
        for ty in ALL_TYPES {
            let tensor = make_tensor(ty, N_IN, N_OUT, N_EXPERT);
            let standalone = make_expert(ty, N_IN, N_OUT, 1);
            let sl = ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, 1).unwrap();
            let mut a = vec![0.0f32; N_OUT];
            let mut b = vec![0.0f32; N_OUT];
            expert_gemv(ty, &tensor[sl.off..sl.end()], N_IN, N_OUT, &x, &mut a).unwrap();
            expert_gemv(ty, &standalone, N_IN, N_OUT, &x, &mut b).unwrap();
            expect_bits(&a, &b);
        }
    }

    #[test]
    fn gemv_q8_0_matches_hand_computed_value() {
        // d = 0.5、qs = 1..=32、x = 全 1.0 → out = 0.5 * (1+...+32) = 0.5 * 528 = 264。
        // 0.5 * q は f32 で厳密、和も 264 まで厳密なので丸めの余地が無い。
        let n_in = 32usize;
        let n_out = 1usize;
        let mut b = vec![0u8; GgmlType::Q8_0.type_size()];
        b[0..2].copy_from_slice(&f16_bytes(0.5));
        for j in 0..32 {
            b[2 + j] = (j as u8) + 1;
        }
        let x = vec![1.0f32; n_in];
        let mut out = vec![0.0f32; n_out];
        expert_gemv(GgmlType::Q8_0, &b, n_in, n_out, &x, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), 264.0f32.to_bits(), "got {}", out[0]);
    }

    // ---- 3. n_in がブロックサイズで割り切れない -----------------------------

    #[test]
    fn row_bytes_rejects_ragged_n_in() {
        for (ty, bad) in [
            (GgmlType::Q4K, 257usize),
            (GgmlType::Q5K, 255),
            (GgmlType::Q5_1, 33),
            (GgmlType::Q8_0, 31),
        ] {
            assert!(row_bytes(ty, bad).is_err(), "{:?}: n_in={} が通ってしまった", ty, bad);
            assert!(
                ExpertSlice::new(ty, bad, N_OUT, N_EXPERT, 0).is_err(),
                "{:?}: ExpertSlice が端数を許した",
                ty
            );
            // gemv も同じ検査で落ちる (デ量子化の debug_assert より前に弾く)
            let blocks = vec![0u8; 4096];
            let x = vec![0.0f32; bad];
            let mut out = vec![0.0f32; N_OUT];
            assert!(expert_gemv(ty, &blocks, bad, N_OUT, &x, &mut out).is_err());
        }
        // 0 も弾く
        assert!(row_bytes(GgmlType::Q4K, 0).is_err());
    }

    // ---- 4. e >= n_expert ---------------------------------------------------

    #[test]
    fn slice_rejects_out_of_range_expert() {
        for ty in ALL_TYPES {
            assert!(ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, N_EXPERT).is_err());
            assert!(ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, N_EXPERT + 5).is_err());
            assert!(ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, N_EXPERT - 1).is_ok());
        }
        // n_expert = 0 は誰も選べない
        assert!(ExpertSlice::new(GgmlType::Q4K, N_IN, N_OUT, 0, 0).is_err());
    }

    // ---- 5. 範囲外読みが起きないこと ---------------------------------------

    #[test]
    fn last_expert_slice_fits_in_tensor() {
        for ty in ALL_TYPES {
            let tensor = make_tensor(ty, N_IN, N_OUT, N_EXPERT);
            for e in 0..N_EXPERT {
                let sl = ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, e).unwrap();
                assert!(
                    sl.end() <= tensor.len(),
                    "{:?}: expert {} の終端 {} がテンソル長 {} を超える",
                    ty,
                    e,
                    sl.end(),
                    tensor.len()
                );
                // 実際にスライスして GEMV しても落ちない (境界の実読み)
                let x = make_x(N_IN);
                let mut out = vec![0.0f32; N_OUT];
                expert_gemv(ty, &tensor[sl.off..sl.end()], N_IN, N_OUT, &x, &mut out).unwrap();
            }
        }
    }

    #[test]
    fn gemv_rejects_wrong_buffer_lengths() {
        let ty = GgmlType::Q4K;
        let blocks = make_expert(ty, N_IN, N_OUT, 0);
        let x = make_x(N_IN);
        let mut out = vec![0.0f32; N_OUT];
        // blocks が 1 バイト短い / 長い
        assert!(expert_gemv(ty, &blocks[..blocks.len() - 1], N_IN, N_OUT, &x, &mut out).is_err());
        let mut longer = blocks.clone();
        longer.push(0);
        assert!(expert_gemv(ty, &longer, N_IN, N_OUT, &x, &mut out).is_err());
        // x / out の長さ違い
        assert!(expert_gemv(ty, &blocks, N_IN, N_OUT, &x[..N_IN - 1], &mut out).is_err());
        let mut short_out = vec![0.0f32; N_OUT - 1];
        assert!(expert_gemv(ty, &blocks, N_IN, N_OUT, &x, &mut short_out).is_err());
        // n_out = 0
        assert!(expert_gemv(ty, &[], N_IN, 0, &x, &mut []).is_err());
    }

    // ---- 型の門番 -----------------------------------------------------------

    #[test]
    fn unsupported_types_are_rejected() {
        // 2026-10-31: 方針変更。融合カーネルを持たない型も **スカラー経路で通す**
        // (Swift 1.5 の expert は IQ2_S / Q2_0 で、旧実装はここで弾いていた)。
        // 代わりに「形が合わないもの」を弾くことを固定する。
        for ty in [
            GgmlType::F32,
            GgmlType::Q4_0,
            GgmlType::Q6K,
            GgmlType::Q2_0,
            GgmlType::IQ2S,
            GgmlType::Q8_0,
        ] {
            assert!(row_bytes(ty, N_IN).is_ok(), "{:?} は通す", ty);
            assert!(
                ExpertSlice::new(ty, N_IN, N_OUT, N_EXPERT, 0).is_ok(),
                "{:?} は通す",
                ty
            );
        }
        // ブロックサイズで割り切れない n_in は弾く (N_IN=256 は 64 で割れるが 100 は割れない)
        assert!(row_bytes(GgmlType::Q2_0, 100).is_err());
        assert!(row_bytes(GgmlType::IQ2S, 300).is_err());
        // IQ4_XS は 256 要素/ブロックなので、hc up の入力 (low_rank=320) は表現できない。
        // 実機 GGUF ヘッダの「hc テンソル (down [10240, 320] / up [320, 10240]) が
        // IQ4_XS」の前提は up で破れる (down の k=10240 は表現できる)。
        assert!(row_bytes(GgmlType::IQ4Xs, 320).is_err());
        assert_eq!(row_bytes(GgmlType::IQ4Xs, 10240).unwrap(), 10240 / 256 * 136);

        // 形が合わない blocks (バッファ不足) は expert_gemv でも弾く
        let x = make_x(N_IN);
        let mut out = vec![0.0f32; N_OUT];
        assert!(expert_gemv(GgmlType::Q6K, &[], N_IN, N_OUT, &x, &mut out).is_err());
        assert!(expert_gemv(GgmlType::Q2_0, &[0u8; 3], N_IN, N_OUT, &x, &mut out).is_err());
    }

    /// task 90: IQ4_XS の行並列 GEMV ([`expert_gemv_par_min`]) の契約。
    ///
    /// P89 マージで旧「スカラー参照とのビット一致」テストが落ちたため、融合カーネル
    /// (AVX2+FMA, 実測 15.3 GMAC/s vs classic 1.0・f64 真値誤差は classic の約 6 分の 1)
    /// を正として書き直したもの (Q8_0 fast と同じ立場)。classic
    /// ([`expert_gemv_scalar`] = 1 行デコード + [`dot_seq`] の k 昇順) とは累積順が
    /// 違うのでビット一致しない代わりに、次を契約に固定する:
    /// - dequant の値は kquant 参照 ([`dequant_row`]) と `to_bits()` 一致
    ///   (one-hot な x で w_i を 1 出力に抜き出す。FMA 累積は fma(w, 1, ±0) = w
    ///   で厳密。±0 の符号だけレーン縮約で崩れうるので「両方 0」を同一視する)、
    /// - f64 真値との誤差は classic 以下 (classic が丸めで偶然真値に一致する行が
    ///   あるので、絶対 1e-6 の同値許容を足す)。
    /// 行の分割 (`min_rows`) が値を変えないことは [`expert_gemv`] とのビット一致で見る。
    /// 形は実機の hc down (k=10240 / n=320) を中心に、up 相当 (行が多い・1 行が
    /// 短い)、端数 (奇数行)、門番未満 (63 行) を並べる。
    #[test]
    fn iq4xs_gemv_par_min_dequant_and_f64_accuracy() {
        if !q4k_fused_supported() {
            eprintln!(
                "skip iq4xs_gemv_par_min_dequant_and_f64_accuracy: この CPU には AVX2/FMA が無い (融合経路は選ばれずスカラーへ落ちる)"
            );
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));

        // (1) dequant の to_bits 一致。k=256 (up 相当の 1 ブロック行) は全要素、
        //     実形 (k=10240) は両端と中間の 8 点を抜く (全要素だと 1 万回の
        //     GEMV 呼び出しになる)。n_out=128 / 320 は min_rows=64 で
        //     行並列に割れた経路で見る (task 90 で門番を通すように直した分岐)。
        for (name, k, n, probes) in [
            (
                "up 相当",
                256usize,
                128usize,
                (0..256usize).collect::<Vec<usize>>(),
            ),
            (
                "down 実形",
                10240usize,
                320usize,
                vec![0, 1, 127, 255, 5120, 8191, 10238, 10239],
            ),
        ] {
            let blocks = iq4_xs_weights(k, n, 11);
            let rb = row_bytes(GgmlType::IQ4Xs, k).unwrap();
            let ws: Vec<Vec<f32>> = (0..n)
                .map(|r| dequant_row(GgmlType::IQ4Xs, &blocks[r * rb..(r + 1) * rb], k))
                .collect();
            let mut out = vec![0.0f32; n];
            for i in probes {
                let mut x = vec![0.0f32; k];
                x[i] = 1.0;
                expert_gemv_par_min(GgmlType::IQ4Xs, &blocks, k, n, &x, &mut out, 64).unwrap();
                for r in 0..n {
                    let (kv, rw) = (out[r].to_bits(), ws[r][i].to_bits());
                    assert!(
                        kv == rw || (out[r] == 0.0 && ws[r][i] == 0.0),
                        "{name} i={i} row {r}: カーネルの w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                        out[r],
                        ws[r][i]
                    );
                }
            }
            assert!(
                ws.iter().any(|w| w.iter().any(|v| *v != 0.0)),
                "{name}: 参照行が全 0 (fixture が壊れた)"
            );
        }

        // (2) f64 真値との誤差は classic 以下 + 行分割が値を変えない。
        let shapes = [
            ("down 実形", 10240usize, 320usize),
            ("up 相当 (1 行が短い)", 256usize, 1024usize),
            ("端数 (奇数行)", 10240usize, 321usize),
            ("門番未満 (63 行)", 10240usize, 63usize),
        ];
        for (name, k, n) in shapes {
            let blocks = iq4_xs_weights(k, n, 11);
            let x: Vec<f32> = (0..k).map(|i| (((i * 31) % 97) as f32 - 48.0) * 0.011).collect();
            let rb = row_bytes(GgmlType::IQ4Xs, k).unwrap();
            let mut a = vec![0.0f32; n];
            expert_gemv_scalar(GgmlType::IQ4Xs, &blocks, k, n, &x, &mut a).unwrap();
            assert!(
                a.iter().any(|v| *v != 0.0),
                "{name}: 出力が全 0 (経路の生死が分からない)"
            );
            // 真値: dequant 値を f64 で累積したものを f32 に戻す。
            let t: Vec<f32> = (0..n)
                .map(|r| {
                    let w = dequant_row(GgmlType::IQ4Xs, &blocks[r * rb..(r + 1) * rb], k);
                    let mut acc = 0.0f64;
                    for (i, wi) in w.iter().enumerate() {
                        acc += *wi as f64 * x[i] as f64;
                    }
                    acc as f32
                })
                .collect();
            let d_st = a
                .iter()
                .zip(t.iter())
                .map(|(v, tv)| (v - tv).abs())
                .fold(0.0f32, f32::max);
            for min_rows in [64usize, PAR_MIN_ROWS] {
                let mut b = vec![0.0f32; n];
                expert_gemv_par_min(GgmlType::IQ4Xs, &blocks, k, n, &x, &mut b, min_rows).unwrap();
                let d_ft = b
                    .iter()
                    .zip(t.iter())
                    .map(|(v, tv)| (v - tv).abs())
                    .fold(0.0f32, f32::max);
                // 絶対 1e-6 は「classic が丸めで偶然真値に一致する行」があるための
                // 同値許容 (P89 実測では融合の誤差は classic の約 6 分の 1)。
                assert!(
                    d_ft <= d_st + 1e-6,
                    "{name} (min_rows={min_rows}): 融合の f64 真値誤差 {d_ft:.3e} が classic の {d_st:.3e} を超える"
                );
                // 行の分割 (min_rows) が値を変えない: [`expert_gemv`] とビット一致。
                // 行は独立で、1 行の累積順序はチャンク分割に依らない。
                let mut c = vec![0.0f32; n];
                expert_gemv(GgmlType::IQ4Xs, &blocks, k, n, &x, &mut c).unwrap();
                assert_eq!(
                    b.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    c.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    "{name} (min_rows={min_rows}): par_min が expert_gemv とビット不一致"
                );
            }
        }
        set_iq4xs_fast_for_test(None);
    }

    /// task 90: 行並列の門番が実際に下がっていること (発火の証拠)。
    ///
    /// hc down の 320 行は既定の門番 ([`PAR_MIN_ROWS`] = 512) 未満なので
    /// [`expert_gemv`] では 1 スレッド。[`expert_gemv_par_min`] に 64 を渡すと
    /// 行チャンクに割れる。P89 マージ後は IQ4_XS も AVX2 融合カーネルに流れる
    /// ([`expert_gemv_inner`] の IQ4_XS 分岐。task 90 で `min_rows` / `min_chunk`
    /// を呼び出し側の指定のまま通すように直した) ので、発火は
    /// [`mix_kprof::rowpar`] のラベル方式に加えて融合カウンタ
    /// ([`IQ4XS_FUSED_CALLS`]) で「融合カーネルの [`for_each_row_chunk`] を通った」
    /// ことまで見る (ラベルは thread-local で、ラベルを立てていない呼び出しは
    /// 1 件も積まない。プロセス共通の [`ROW_PAR_REGIONS`] を before/after で見ると、
    /// 同じカウンタを使う他のテストと並列実行で干渉するため)。
    #[test]
    fn iq4xs_gemv_par_min_fires_below_default_gate() {
        use crate::model::qwen4exp::mix_kprof::{self, rowpar};
        if !q4k_fused_supported() {
            eprintln!("skip iq4xs_gemv_par_min_fires_below_default_gate: この CPU には AVX2/FMA が無い");
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        let (k, n) = (10240usize, 320usize);
        let blocks = iq4_xs_weights(k, n, 5);
        let x: Vec<f32> = (0..k).map(|i| (i % 13) as f32 - 6.0).collect();
        let mut out = vec![0.0f32; n];

        mix_kprof::set_for_test(true);
        mix_kprof::reset();
        rowpar::set_label(rowpar::L_DOWN);
        // 既定の門番 (512) では 320 行は 1 スレッド → fired は立たない。
        // region 自体は計上される (record は逐次チャンクも 1 件積む。
        // 実機の `regions=0` は「ラベル付き GEMV が 1 回も届いていない」の意味)。
        expert_gemv(GgmlType::IQ4Xs, &blocks, k, n, &x, &mut out).unwrap();
        let (regions0, fired0, ..) = rowpar::stats(rowpar::L_DOWN as usize - 1);
        // 門番 64 は行チャンクに割れる。前半の逐次 1 件を戻してから見るので
        // ここでは down の region が 1 回・発火 1 回。融合カウンタも増える
        // (IQ4_XS は P89 の AVX2 融合カーネル経路で割れている証拠)。
        rowpar::reset();
        let fused0 = IQ4XS_FUSED_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        expert_gemv_par_min(GgmlType::IQ4Xs, &blocks, k, n, &x, &mut out, 64).unwrap();
        let fused_n = IQ4XS_FUSED_CALLS.load(std::sync::atomic::Ordering::Relaxed) - fused0;
        rowpar::set_label(rowpar::NONE);
        let (regions, fired, chunks, _, _) = rowpar::stats(rowpar::L_DOWN as usize - 1);
        mix_kprof::reset();
        mix_kprof::set_for_test(false);
        set_iq4xs_fast_for_test(None);

        assert_eq!(
            fired0, 0,
            "expert_gemv (既定門番 512) で 320 行が行並列に入った"
        );
        assert_eq!(
            regions0, 1,
            "expert_gemv (既定門番 512) の逐次 region が計上されていない"
        );
        assert_eq!(
            regions, 1,
            "expert_gemv_par_min(64) の down region が 1 回計上されていない"
        );
        assert_eq!(
            fired, 1,
            "expert_gemv_par_min(64) で 320 行が行並列に入っていない"
        );
        assert!(
            chunks >= 2,
            "down が 1 チャンクしか割れていない (chunks={chunks})"
        );
        assert!(
            fused_n >= 1,
            "expert_gemv_par_min(64) が AVX2 融合カーネルを通っていない (スカラーに落ちた, fused_n={fused_n})"
        );
    }

    // ---- 実ファイルの形 (前提の実測値) との突き合わせ -----------------------

    #[test]
    fn row_bytes_match_flash_next_measurements() {
        // 前提表: ffn_{gate,up}_exps は [2560, 640, 512] で Q4_K の行が 1440 B、
        // ffn_down_exps は [640, 2560, 512] で Q5_1 の行が 480 B。
        assert_eq!(row_bytes(GgmlType::Q4K, 2560).unwrap(), 1440);
        assert_eq!(row_bytes(GgmlType::Q5K, 2560).unwrap(), 1760);
        assert_eq!(row_bytes(GgmlType::Q5_1, 640).unwrap(), 480);
        assert_eq!(row_bytes(GgmlType::Q8_0, 640).unwrap(), 680);
        // 1 expert ぶんのバイト数 (前提表の 921.7 KB / 1.23 MB に対応)
        assert_eq!(ExpertSlice::new(GgmlType::Q4K, 2560, 640, 512, 0).unwrap().len, 921_600);
        assert_eq!(ExpertSlice::new(GgmlType::Q5_1, 640, 2560, 512, 0).unwrap().len, 1_228_800);
        // 512 expert 全体のバイト数
        let sl = ExpertSlice::new(GgmlType::Q4K, 2560, 640, 512, 511).unwrap();
        assert_eq!(sl.off, 511 * 921_600);
        assert_eq!(sl.end(), 512 * 921_600);
    }

    // ---- 6. Q4_K 融合カーネル (AVX2 + FMA) ---------------------------------

    /// 実形状 (640 行 × 2560 列 = 10 ブロック/行)。
    const PERF_N_IN: usize = 2560;
    const PERF_N_OUT: usize = 640;

    /// 融合経路の x。`make_x` と同じく決定的で、行ごとに符号が変わる。
    fn make_x_wide(n_in: usize) -> Vec<f32> {
        (0..n_in)
            .map(|i| ((i * 61 % 127) as f32 - 63.0) / 96.0)
            .collect()
    }

    /// AVX2/FMA が無い環境では黙って緑にせず、理由を出して skip する。
    fn fused_ready(what: &str) -> bool {
        if q4k_fused_supported() {
            return true;
        }
        eprintln!(
            "skip {}: この CPU には AVX2/FMA が無い (融合経路は選ばれずスカラーへ落ちる)",
            what
        );
        false
    }

    #[test]
    fn q4k_fused_matches_scalar_within_tolerance() {
        if !fused_ready("q4k_fused_matches_scalar_within_tolerance") {
            return;
        }
        use std::sync::atomic::Ordering::Relaxed;

        // 256 = 1 ブロック/行 (境界の最小)、2560 = 実形状の 10 ブロック/行
        for (n_in, n_out) in [(256usize, 4usize), (PERF_N_IN, PERF_N_OUT)] {
            let x = make_x_wide(n_in);
            let blocks = make_expert(GgmlType::Q4K, n_in, n_out, 0);
            let mut fused = vec![0.0f32; n_out];
            let mut scalar = vec![0.0f32; n_out];

            let before = FUSED_CALLS.load(Relaxed);
            expert_gemv(GgmlType::Q4K, &blocks, n_in, n_out, &x, &mut fused).unwrap();
            let fired = FUSED_CALLS.load(Relaxed) - before;
            expert_gemv_scalar(GgmlType::Q4K, &blocks, n_in, n_out, &x, &mut scalar).unwrap();

            // ゲートが実際に開いたこと (緑 = 経路が発動した証拠、ではないので数を数える)
            assert!(fired >= 1, "n_in={}: 融合カーネルが発火していない", n_in);

            // 縮退していないこと
            assert!(
                scalar.iter().any(|v| *v != 0.0),
                "n_in={}: スカラー出力が全 0 (比較が無意味)",
                n_in
            );
            assert!(
                scalar.iter().all(|v| v.is_finite()),
                "n_in={}: 非有限値が出た",
                n_in
            );

            let truth = ref_gemv_f64(&blocks, n_in, n_out, &x);
            let (mut d_fs, mut d_ft, mut d_st, mut r_fs) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (r, ((g, w), t)) in fused.iter().zip(scalar.iter()).zip(truth.iter()).enumerate() {
                let diff = (g - w).abs();
                // 許容は「絶対 1e-4 + 相対 1e-5」。実測では差の大半は**スカラー経路側**の
                // 逐次 f32 累積の誤差で、f64 真値に対しては融合のほうが約 10 倍正確
                // (640x2560 で 融合 1.7e-5 / スカラー 1.7e-4)。下の assert で毎回確認する。
                let tol = 1e-4 + 1e-5 * w.abs();
                assert!(
                    diff <= tol,
                    "n_in={} row {}: 融合 {} とスカラー {} の差 {} が許容 {} を超える",
                    n_in,
                    r,
                    g,
                    w,
                    diff,
                    tol
                );
                // 真値 (f64) からの誤差も見る。融合が系統的に悪化していないことの根拠。
                d_ft = d_ft.max((g - *t as f32).abs());
                d_st = d_st.max((w - *t as f32).abs());
                d_fs = d_fs.max(diff);
                if *t != 0.0 {
                    r_fs = r_fs.max(diff / t.abs() as f32);
                }
            }
            eprintln!(
                "Q4_K {} 行 x {} 列: 融合vsスカラー 最大絶対差 {:.3e} (最大相対差 {:.3e}) / \
                 f64真値との最大差 融合 {:.3e} スカラー {:.3e}",
                n_out, n_in, d_fs, r_fs, d_ft, d_st
            );
            // 融合経路はスカラー経路より悪化しない (丸め順が違うだけであることの確認)。
            // 係数 2 は「同じ f32 精度で、レーン分割により誤差が同程度以下」の意味。
            assert!(
                d_ft <= 2.0 * d_st + 1e-6,
                "n_in={}: 融合の真値誤差 {:.3e} がスカラーの {:.3e} より大きすぎる",
                n_in,
                d_ft,
                d_st
            );
        }
    }

    // ---- task 810: Q4 決定論モード (`DENNO_Q4_DETERMINISTIC`) ----------------

    /// env の値の解釈 (既定 off。真にするのは 1/true/on/yes だけ)。
    #[test]
    fn q4_deterministic_value_parsing() {
        for v in [
            None,
            Some(""),
            Some(" "),
            Some("0"),
            Some("off"),
            Some("false"),
            Some("no"),
            Some("2"),
            Some("deterministic"),
        ] {
            assert!(!q4_det_from_value(v), "{v:?} を真として読んでいる");
        }
        for v in ["1", "true", "on", "yes", " TRUE ", "Yes"] {
            assert!(q4_det_from_value(Some(v)), "{v} を偽として読んでいる");
        }
        // 既定 (env 未設定) は off。テストの上書きが残っていないことも見る。
        set_q4_deterministic_for_test(None);
        assert!(!q4_deterministic_enabled(), "既定が on になっている");
    }

    /// 揺れの再現と修正: 既定では Q4_K / Q5_K の融合カーネルが CPU スカラー
    /// (= CUDA v2 / kernels_moe_batch とビット一致する順序) と食い違う。
    /// `DENNO_Q4_DETERMINISTIC=1` では同じ入力・同じ重みで**ビット一致**し、
    /// 実際にスカラー経路へ落ちたことを数える。
    ///
    /// CUDA の無いこのコンテナでは GPU 側を走らせられないので、ここで固定できるのは
    /// 「CPU の 2 経路のどちらが GPU の契約と同じ順序か」まで。GPU 側の数値一致は
    /// `cuda_moe_gemv_v2_bit_exact_vs_cpu` (GPU のある環境で走る) が契約。
    #[test]
    fn q4_deterministic_routes_q4k_q5k_to_bit_exact_scalar() {
        let _g = moe_test_lock();
        if !fused_ready("q4_deterministic_routes_q4k_q5k_to_bit_exact_scalar") {
            return;
        }
        // Q5_K の融合カーネルは env ゲート付きなので、テスト中は明示 on に固定する。
        set_q5k_fast_for_test(Some(true));
        for ty in [GgmlType::Q4K, GgmlType::Q5K] {
            for (n_in, n_out) in [(256usize, 4usize), (PERF_N_IN, 8usize)] {
                let x = make_x_wide(n_in);
                let blocks = make_expert(ty, n_in, n_out, 0);
                let mut scalar = vec![0.0f32; n_out];
                expert_gemv_scalar(ty, &blocks, n_in, n_out, &x, &mut scalar).unwrap();
                assert!(
                    scalar.iter().any(|v| *v != 0.0) && scalar.iter().all(|v| v.is_finite()),
                    "{ty:?} n_in={n_in}: 参照が縮退している (全 0 / 非有限)"
                );

                // 既定 (ゲート off): 融合カーネルはスカラーと 1 行以上で食い違う。
                // ここが揺れの正体 (VRAM ヒットは CUDA 順序 = スカラー順)。
                set_q4_deterministic_for_test(Some(false));
                let mut fused = vec![0.0f32; n_out];
                expert_gemv(ty, &blocks, n_in, n_out, &x, &mut fused).unwrap();
                let ndiff_off = (0..n_out)
                    .filter(|&i| fused[i].to_bits() != scalar[i].to_bits())
                    .count();
                assert!(
                    ndiff_off > 0,
                    "{ty:?} n_in={n_in}: 融合とスカラーが 1 行も違わない = 融合カーネルが \
                     走っていない (比較が無意味)"
                );

                // ゲート on: スカラー経路へ落ち、スカラーと 1 bit も違わない。
                set_q4_deterministic_for_test(Some(true));
                let before = q4_det_scalar_calls();
                let mut det = vec![0.0f32; n_out];
                expert_gemv(ty, &blocks, n_in, n_out, &x, &mut det).unwrap();
                let fired = q4_det_scalar_calls() - before;
                set_q4_deterministic_for_test(None);
                assert!(
                    fired >= 1,
                    "{ty:?} n_in={n_in}: 決定論モードがスカラー経路を選んでいない (fired=0)"
                );
                for r in 0..n_out {
                    assert_eq!(
                        det[r].to_bits(),
                        scalar[r].to_bits(),
                        "{ty:?} n_in={n_in} 行 {r}: det={} scalar={}",
                        det[r],
                        scalar[r]
                    );
                }
                let _ = ndiff_off;
            }
        }
        set_q5k_fast_for_test(None);
    }

    /// prefill のバッチ経路も同じゲートでスカラーへ落ち、1 行版のスカラーと
    /// (トークン, 行) ごとにビット一致すること。
    #[test]
    fn q4_deterministic_batch_matches_scalar_per_token() {
        let _g = moe_test_lock();
        if !fused_ready("q4_deterministic_batch_matches_scalar_per_token") {
            return;
        }
        set_q5k_fast_for_test(Some(true));
        let (n_in, n_out, m) = (256usize, 4usize, 3usize);
        for ty in [GgmlType::Q4K, GgmlType::Q5K] {
            let blocks = make_expert(ty, n_in, n_out, 0);
            // トークンごとに違う入力 (同じ入力だと行間の違いを見落とす)
            let xs: Vec<f32> = (0..m)
                .flat_map(|t| {
                    make_x_wide(n_in)
                        .into_iter()
                        .map(move |v| v * (1.0 + t as f32 * 0.25))
                })
                .collect();
            let mut want = vec![0.0f32; m * n_out];
            for t in 0..m {
                expert_gemv_scalar(
                    ty,
                    &blocks,
                    n_in,
                    n_out,
                    &xs[t * n_in..(t + 1) * n_in],
                    &mut want[t * n_out..(t + 1) * n_out],
                )
                .unwrap();
            }

            // 既定: 融合バッチはスカラーと食い違う (揺れの再現)
            set_q4_deterministic_for_test(Some(false));
            let mut fused = vec![0.0f32; m * n_out];
            expert_gemm_any(ty, &blocks, n_in, n_out, &xs, m, &mut fused).unwrap();
            let ndiff_off = (0..m * n_out)
                .filter(|&i| fused[i].to_bits() != want[i].to_bits())
                .count();
            assert!(
                ndiff_off > 0,
                "{ty:?}: バッチ融合とスカラーが 1 要素も違わない = 融合が走っていない"
            );

            // ゲート on: ビット一致
            set_q4_deterministic_for_test(Some(true));
            let mut det = vec![0.0f32; m * n_out];
            expert_gemm_any(ty, &blocks, n_in, n_out, &xs, m, &mut det).unwrap();
            set_q4_deterministic_for_test(None);
            for i in 0..m * n_out {
                assert_eq!(
                    det[i].to_bits(),
                    want[i].to_bits(),
                    "{ty:?} 要素 {i} (t={}, r={}): det={} scalar={}",
                    i / n_out,
                    i % n_out,
                    det[i],
                    want[i]
                );
            }
        }
        set_q5k_fast_for_test(None);
    }

    /// Q8_0 の融合カーネル (attention の投影が Q8_0 なので、こちらのほうが効く)。
    #[test]
    fn q8_0_fused_matches_scalar_within_tolerance() {
        if !fused_ready("q8_0_fused_matches_scalar_within_tolerance") {
            return;
        }
        // 256 = 8 ブロック/行、2560 = 実形状 (n_embd) の 80 ブロック/行
        for (n_in, n_out) in [(256usize, 4usize), (PERF_N_IN, PERF_N_OUT)] {
            let x = make_x_wide(n_in);
            let blocks = make_expert(GgmlType::Q8_0, n_in, n_out, 0);
            let mut fused = vec![0.0f32; n_out];
            let mut scalar = vec![0.0f32; n_out];

            expert_gemv_q8_fast(&blocks, n_in, n_out, &x, &mut fused).unwrap();
            expert_gemv_scalar(GgmlType::Q8_0, &blocks, n_in, n_out, &x, &mut scalar).unwrap();

            assert!(
                scalar.iter().any(|v| *v != 0.0),
                "n_in={}: スカラー出力が全 0 (比較が無意味)",
                n_in
            );

            let rb = row_bytes(GgmlType::Q8_0, n_in).unwrap();
            let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
            for r in 0..n_out {
                let w = dequant_row(GgmlType::Q8_0, &blocks[r * rb..(r + 1) * rb], n_in);
                let mut acc = 0.0f64;
                for i in 0..n_in {
                    acc += w[i] as f64 * x[i] as f64;
                }
                let t = acc as f32;
                let diff = (fused[r] - scalar[r]).abs();
                d_fs = d_fs.max(diff);
                d_ft = d_ft.max((fused[r] - t).abs());
                d_st = d_st.max((scalar[r] - t).abs());
                let tol = 1e-4 + 1e-5 * scalar[r].abs();
                assert!(
                    diff <= tol,
                    "n_in={} row {}: 融合 {} とスカラー {} の差 {} が許容 {} を超える",
                    n_in,
                    r,
                    fused[r],
                    scalar[r],
                    diff,
                    tol
                );
            }
            eprintln!(
                "Q8_0 {} 行 x {} 列: 融合vsスカラー 最大絶対差 {:.3e} / f64真値との最大差 融合 {:.3e} スカラー {:.3e}",
                n_out, n_in, d_fs, d_ft, d_st
            );
            assert!(
                d_ft <= 2.0 * d_st + 1e-6,
                "n_in={}: 融合の真値誤差 {:.3e} がスカラーの {:.3e} より大きすぎる",
                n_in,
                d_ft,
                d_st
            );
        }
    }

    /// Q5_1 の融合カーネル (Flash-Next の `ffn_down_exps` がこの型)。
    #[test]
    fn q5_1_fused_matches_scalar_within_tolerance() {
        if !fused_ready("q5_1_fused_matches_scalar_within_tolerance") {
            return;
        }
        // 640 = 実形状 (expert の列数) の 20 ブロック/行、2560 = 行数側の実形状
        for (n_in, n_out) in [(256usize, 4usize), (640, 256)] {
            let x = make_x_wide(n_in);
            let blocks = make_expert(GgmlType::Q5_1, n_in, n_out, 0);
            let mut fused = vec![0.0f32; n_out];
            let mut scalar = vec![0.0f32; n_out];

            expert_gemv_q5_1_fast(&blocks, n_in, n_out, &x, &mut fused).unwrap();
            expert_gemv_scalar(GgmlType::Q5_1, &blocks, n_in, n_out, &x, &mut scalar).unwrap();

            assert!(
                scalar.iter().any(|v| *v != 0.0),
                "n_in={}: スカラー出力が全 0 (比較が無意味)",
                n_in
            );

            let rb = row_bytes(GgmlType::Q5_1, n_in).unwrap();
            let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
            for r in 0..n_out {
                let w = dequant_row(GgmlType::Q5_1, &blocks[r * rb..(r + 1) * rb], n_in);
                let mut acc = 0.0f64;
                for i in 0..n_in {
                    acc += w[i] as f64 * x[i] as f64;
                }
                let t = acc as f32;
                let diff = (fused[r] - scalar[r]).abs();
                d_fs = d_fs.max(diff);
                d_ft = d_ft.max((fused[r] - t).abs());
                d_st = d_st.max((scalar[r] - t).abs());
                let tol = 1e-4 + 1e-5 * scalar[r].abs();
                assert!(
                    diff <= tol,
                    "n_in={} row {}: 融合 {} とスカラー {} の差 {} が許容 {} を超える",
                    n_in,
                    r,
                    fused[r],
                    scalar[r],
                    diff,
                    tol
                );
            }
            eprintln!(
                "Q5_1 {} 行 x {} 列: 融合vsスカラー 最大絶対差 {:.3e} / f64真値との最大差 融合 {:.3e} スカラー {:.3e}",
                n_out, n_in, d_fs, d_ft, d_st
            );
            assert!(
                d_ft <= 2.0 * d_st + 1e-6,
                "n_in={}: 融合の真値誤差 {:.3e} がスカラーの {:.3e} より大きすぎる",
                n_in,
                d_ft,
                d_st
            );
        }
    }

    /// P-MOE-G5: 行並列なしの入口 [`expert_gemv_any_seq`] は行並列版と**ビット一致**する。
    ///
    /// `n_out` を [`PAR_MIN_ROWS`] (512) 以上にして、行並列版が実際にチャンクへ
    /// 分割する条件で比べる (分割の有無が各要素の計算順序を変えないことの確認)。
    #[test]
    fn seq_entry_matches_row_parallel_entry_on_large_matrix() {
        let n_in = N_IN;
        let n_out = 640;
        assert!(n_out >= PAR_MIN_ROWS, "行並列が分割する大きさで比べる");
        let x: Vec<f32> = (0..n_in)
            .map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.01)
            .collect();
        for ty in [GgmlType::Q4K, GgmlType::Q5_1, GgmlType::Q8_0] {
            // 1 行 = n_in 要素ぶんのブロック (Q4_K は 256 要素/blk、Q5_1・Q8_0 は 32)。
            let per_row = row_bytes(ty, n_in).expect("row_bytes") / ty.type_size();
            let mut blocks = Vec::new();
            for r in 0..n_out {
                for b in 0..per_row {
                    blocks.extend_from_slice(&make_block(ty, (r * per_row + b) as u32 + 1));
                }
            }
            let mut par = vec![0.0f32; n_out];
            let mut seq = vec![0.0f32; n_out];
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut par).expect("行並列");
            expert_gemv_any_seq(ty, &blocks, n_in, n_out, &x, &mut seq).expect("行並列なし");
            assert!(
                par.iter().any(|v| *v != 0.0),
                "{ty:?}: 出力が全 0 (テストが無意味)"
            );
            for r in 0..n_out {
                assert_eq!(
                    par[r].to_bits(),
                    seq[r].to_bits(),
                    "{ty:?}: 行 {r} がビット一致しない"
                );
            }
        }
    }

    /// task 1642: 行チャンクの粒度の契約 (純粋関数 [`row_chunk_rows`])。
    ///
    /// 期待値は「`n_out.div_ceil(threads)` を下限 `min_chunk` で持ち上げ、
    /// `n_out` で切る」の手計算。**値には影響しない**が、チャンク数が
    /// スレッド数を下回ると遊ぶスレッドが出る (640 行 / 16 スレッド /
    /// 下限 64 は 10 チャンク = 6 本遊び) ことをここで固定する。
    #[test]
    fn row_chunk_granularity_contract() {
        // (n_out, threads, min_chunk) -> (rows, chunks)
        let cases = [
            (640usize, 8usize, PAR_MIN_CHUNK_ROWS, 80usize, 8usize),
            // 実形状 + 16 スレッド: 640/16 = 40 だが下限 64 が勝ち 10 チャンク。
            (640, 16, PAR_MIN_CHUNK_ROWS, 64, 10),
            // 下限を 32 / 16 に下げれば 16 本すべて埋まる。
            (640, 16, 32, 40, 16),
            (640, 16, PAR_MIN_CHUNK_ROWS_TIGHT, 40, 16),
            // hc down の実形 (320 行 / 16 スレッド = 20 行)。
            (320, 16, PAR_MIN_CHUNK_ROWS_TIGHT, 20, 16),
            (320, 8, PAR_MIN_CHUNK_ROWS, 64, 5),
            (512, 8, PAR_MIN_CHUNK_ROWS, 64, 8),
            (1024, 8, PAR_MIN_CHUNK_ROWS, 128, 8),
            // 小さい形 (行並列の門番 512 未満) は下限がそのまま効く。
            (96, 8, PAR_MIN_CHUNK_ROWS, 64, 2),
            (96, 8, PAR_MIN_CHUNK_ROWS_TIGHT, 16, 6),
            (100, 16, PAR_MIN_CHUNK_ROWS_TIGHT, 16, 7),
            // 端数: `n_out` で切るので rows が n_out を超えない。
            (4, 8, PAR_MIN_CHUNK_ROWS, 4, 1),
            (1, 8, PAR_MIN_CHUNK_ROWS, 1, 1),
        ];
        for (n_out, threads, min_chunk, want_rows, want_chunks) in cases {
            let rows = row_chunk_rows(n_out, threads, min_chunk);
            assert_eq!(
                rows, want_rows,
                "n_out={n_out} threads={threads} min_chunk={min_chunk}: rows"
            );
            assert_eq!(
                n_out.div_ceil(rows),
                want_chunks,
                "n_out={n_out} threads={threads} min_chunk={min_chunk}: チャンク数"
            );
        }
        // 0 スレッドは 1 に丸める (rayon の current_num_threads は 1 以上だが防御)。
        assert_eq!(row_chunk_rows(640, 0, 1), 640);
    }

    /// task 1642: 出力行の false sharing 監査。
    ///
    /// `out.par_chunks_mut(rows)` は 1 行 4 バイトなので、チャンク境界の
    /// バイトオフセットは `k * rows * 4`。これが [`CACHE_LINE_BYTES`] の倍数で
    /// ないとき、隣り合う 2 チャンク (= 2 スレッド) が同じラインの別の 4 バイトへ
    /// 書く形になり false sharing の条件が成立する。
    ///
    /// ここで固定する事実:
    /// - `rows % 16 == 0` (rows*4 が 64 の倍数) なら境界はライン頭に揃う。
    /// - 実形状 640 行 / 16 スレッド / 下限 64 の 64 行、8 スレッドの 80 行は揃う。
    /// - hc down の tight 経路 (320 行 / 16 スレッド = 20 行 = 80 B 刻み) は
    ///   16 チャンク中 12 境界がライン内に落ちる。
    /// - 640 行 / 16 スレッド / 下限 32 の 40 行 (160 B 刻み) は 16 中 8 境界。
    /// 値のビット一致とは独立 (書き込みは各チャンクの自分の行だけ)。
    #[test]
    fn row_chunk_boundaries_and_cache_lines() {
        fn misaligned_boundaries(rows: usize, n_out: usize) -> usize {
            let chunks = n_out.div_ceil(rows);
            (1..chunks)
                .filter(|k| (k * rows * 4) % CACHE_LINE_BYTES != 0)
                .count()
        }

        // 16 の倍数の行数はライン境界に揃う。
        for rows in [16usize, 32, 64, 80, 128] {
            assert_eq!(rows * 4 % CACHE_LINE_BYTES, 0, "rows={rows} の前提");
            assert_eq!(
                misaligned_boundaries(rows, 640),
                0,
                "rows={rows}: 境界がライン内に落ちた"
            );
        }
        // 既定の門番で選ばれる実形状の行数は揃う側。
        let rows = row_chunk_rows(640, 16, PAR_MIN_CHUNK_ROWS);
        assert_eq!(rows, 64);
        assert_eq!(misaligned_boundaries(rows, 640), 0);
        let rows = row_chunk_rows(640, 8, PAR_MIN_CHUNK_ROWS);
        assert_eq!(rows, 80);
        assert_eq!(misaligned_boundaries(rows, 640), 0);

        // tight 経路 (hc down) は 20 行 = 80 B 刻み。16 チャンク中 12 境界が
        // ライン内 (k=4,8,12 だけが 64 B に揃う)。
        let rows = row_chunk_rows(320, 16, PAR_MIN_CHUNK_ROWS_TIGHT);
        assert_eq!(rows, 20);
        assert_eq!(rows * 4 % CACHE_LINE_BYTES, 16);
        assert_eq!(misaligned_boundaries(rows, 320), 12);

        // 下限 32 にしたときの 40 行 = 160 B 刻みは 16 中 8 境界 (偶数 k だけ揃う)。
        let rows = row_chunk_rows(640, 16, 32);
        assert_eq!(rows, 40);
        assert_eq!(rows * 4 % CACHE_LINE_BYTES, 32);
        assert_eq!(misaligned_boundaries(rows, 640), 8);

        // 小さい形の端数チャンク (96 行 / 16 行 = 6 チャンク、最後は 96 行ちょうど) も
        // 境界はライン頭。
        let rows = row_chunk_rows(96, 8, PAR_MIN_CHUNK_ROWS_TIGHT);
        assert_eq!(rows, 16);
        assert_eq!(misaligned_boundaries(rows, 96), 0);
    }

    /// task 1642: 小さい形と大きい形の両方で、行チャンク幅を振っても
    /// 同じ入口の逐次実行と**ビット一致**する。
    ///
    /// (a) [`expert_gemv_inner`] に `min_rows = 1` を渡して門番を外し、
    ///     `min_chunk` を 1 / 16 / 64 / 128 と振る (チャンク数も境界のライン
    ///     アラインメントも変わる)。Q4_K / Q5_K / IQ3_S は融合カーネル、
    ///     Q5_1 / Q8_0 はこの入口では**スカラー経路** (`dequant_row_into` +
    ///     [`dot_seq`]) なので、CPU fallback の基準側も同時に通る。
    /// (b) 本番入口 ([`expert_gemv_any`]) と全行逐次入口
    ///     ([`expert_gemv_any_seq`]) の一致 (Q5_1 / Q8_0 は専用カーネルへ
    ///     振られるので、こちらで経路を揃えて比べる)。
    ///
    /// 行は独立なので、どの分割でも 1 行の累積順はカーネル内のまま変わらない。
    /// 既存の `seq_entry_matches_row_parallel_entry_on_large_matrix` は
    /// 既定粒度の 3 型だけなので、型 (Q5_K / IQ3_S)・粒度・小さい形を足す。
    #[test]
    fn row_par_bitwise_across_chunk_widths_small_and_large() {
        let _g = moe_test_lock();
        for (ty, n_in) in [
            (GgmlType::Q4K, 512usize),
            (GgmlType::Q5K, 512),
            (GgmlType::Q5_1, 256),
            (GgmlType::Q8_0, 256),
            (GgmlType::IQ3S, 256),
        ] {
            // 96 行 = 門番 512 未満 (小さい形)、640 行 = 実形状 (大きい形)。
            for n_out in [96usize, 640] {
                let blocks = make_expert(ty, n_in, n_out, 0);
                let x = make_x(n_in);
                // (a) 同じ入口 (expert_gemv_inner) の par=false を基準にする。
                let mut want = vec![0.0f32; n_out];
                expert_gemv_inner(
                    ty,
                    &blocks,
                    n_in,
                    n_out,
                    &x,
                    &mut want,
                    false,
                    PAR_MIN_ROWS,
                    PAR_MIN_CHUNK_ROWS,
                )
                .expect("逐次");
                assert!(
                    want.iter().any(|v| *v != 0.0),
                    "{ty:?} n_out={n_out}: 出力が全 0 (比較が無意味)"
                );
                for min_chunk in [1usize, PAR_MIN_CHUNK_ROWS_TIGHT, PAR_MIN_CHUNK_ROWS, 128] {
                    let mut got = vec![0.0f32; n_out];
                    expert_gemv_inner(
                        ty,
                        &blocks,
                        n_in,
                        n_out,
                        &x,
                        &mut got,
                        true,
                        1,
                        min_chunk,
                    )
                    .expect("行並列");
                    assert_eq!(
                        got.len(),
                        want.len(),
                        "{ty:?} n_out={n_out} min_chunk={min_chunk}"
                    );
                    for (r, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "{ty:?} n_out={n_out} min_chunk={min_chunk} 行 {r}: \
                             got={g} ({:#010x}) want={w} ({:#010x})",
                            g.to_bits(),
                            w.to_bits()
                        );
                    }
                }
                // (b) 本番入口の par / seq (既定粒度)。
                let mut want = vec![0.0f32; n_out];
                expert_gemv_any_seq(ty, &blocks, n_in, n_out, &x, &mut want).expect("全行");
                let mut got = vec![0.0f32; n_out];
                expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut got).expect("行並列");
                for (r, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{ty:?} n_out={n_out} 本番入口 行 {r}: got={g} want={w}"
                    );
                }
            }
        }
    }

    /// task 1642: 行並列の門番 (`PAR_MIN_ROWS`) が小さい行列で分割せず、
    /// 大きい行列で分割することをカウンタで確かめる (緑 = 発火の証拠、ではない)。
    #[test]
    fn row_par_gate_skips_small_matrix_and_fires_large() {
        use std::sync::atomic::Ordering::Relaxed;
        let _g = moe_test_lock();
        let ty = GgmlType::Q8_0;
        let n_in = 256usize;
        let x = make_x(n_in);

        // 96 行 < PAR_MIN_ROWS: 分割しない (呼び出しスレッドだけで全行)。
        let small = make_expert(ty, n_in, 96, 0);
        let mut o = vec![0.0f32; 96];
        let before = ROW_PAR_REGIONS.load(Relaxed);
        expert_gemv_inner(
            ty,
            &small,
            n_in,
            96,
            &x,
            &mut o,
            true,
            PAR_MIN_ROWS,
            PAR_MIN_CHUNK_ROWS,
        )
        .unwrap();
        assert_eq!(
            ROW_PAR_REGIONS.load(Relaxed),
            before,
            "96 行 (< PAR_MIN_ROWS) で行並列 region が立った"
        );

        // 640 行 >= PAR_MIN_ROWS: 分割する。
        let large = make_expert(ty, n_in, 640, 0);
        let mut o2 = vec![0.0f32; 640];
        expert_gemv_inner(
            ty,
            &large,
            n_in,
            640,
            &x,
            &mut o2,
            true,
            PAR_MIN_ROWS,
            PAR_MIN_CHUNK_ROWS,
        )
        .unwrap();
        assert!(
            ROW_PAR_REGIONS.load(Relaxed) > before,
            "640 行で行並列 region が発火していない"
        );
    }

    /// task 1642 マイクロベンチ (手動・相対比較用): CPU fallback GEMV の
    /// 行チャンク幅とスレッド数の関係。**絶対値は環境依存なので合否に使わない。**
    ///
    /// 形は小さい方 (96x256) と実形状 (640x2560)、型は Q8_0 (スカラー経路) と
    /// Q4K (AVX2 融合経路)。`min_chunk` を 16 / 32 / 64 / 128 と振り、行並列と
    /// 逐次 (`par=false`) の ns/行、チャンク数、ライン内に落ちる境界数を出す。
    /// `cargo test --release -p denno-engine --lib bench_row_par_chunk_granularity -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn bench_row_par_chunk_granularity() {
        if !fused_ready("bench_row_par_chunk_granularity") {
            return;
        }
        let _g = moe_test_lock();
        let threads = rayon::current_num_threads();
        let reps = 20usize;
        for (ty, n_in, n_out) in [
            (GgmlType::Q8_0, 256usize, 96usize),
            (GgmlType::Q4K, 2560, 640),
        ] {
            let blocks = make_expert(ty, n_in, n_out, 0);
            let x = make_x(n_in);
            let mut out = vec![0.0f32; n_out];
            let mut seq_ns = f64::MAX;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                expert_gemv_inner(
                    ty,
                    &blocks,
                    n_in,
                    n_out,
                    &x,
                    &mut out,
                    false,
                    PAR_MIN_ROWS,
                    PAR_MIN_CHUNK_ROWS,
                )
                .unwrap();
                seq_ns = seq_ns.min(t.elapsed().as_nanos() as f64);
            }
            eprintln!(
                "[bench1642] {ty:?} {n_out}x{n_in} threads={threads} seq {:.1} ns/行",
                seq_ns / n_out as f64
            );
            for min_chunk in [16usize, 32, 64, 128] {
                let rows = row_chunk_rows(n_out, threads, min_chunk);
                let chunks = n_out.div_ceil(rows);
                let misaligned = (1..chunks)
                    .filter(|k| (k * rows * 4) % CACHE_LINE_BYTES != 0)
                    .count();
                let mut par_ns = f64::MAX;
                for _ in 0..reps {
                    let t = std::time::Instant::now();
                    expert_gemv_inner(
                        ty,
                        &blocks,
                        n_in,
                        n_out,
                        &x,
                        &mut out,
                        true,
                        1,
                        min_chunk,
                    )
                    .unwrap();
                    par_ns = par_ns.min(t.elapsed().as_nanos() as f64);
                }
                eprintln!(
                    "[bench1642] {ty:?} {n_out}x{n_in} min_chunk={min_chunk}: rows={rows} chunks={chunks} \
                     line_misaligned_boundaries={misaligned} par {:.1} ns/行 ({:.2}x vs seq)",
                    par_ns / n_out as f64,
                    seq_ns / par_ns
                );
            }
        }
    }

    /// f64 の真値。`kquant::dequant_row` (参照実装由来) の値を f64 で逐次内積する。
    /// 融合カーネルとは独立な経路なので、nibble の取り違え・スケールの取り違えを検出する。
    fn ref_gemv_f64(blocks: &[u8], n_in: usize, n_out: usize, x: &[f32]) -> Vec<f64> {
        let rb = row_bytes(GgmlType::Q4K, n_in).unwrap();
        let mut out = vec![0.0f64; n_out];
        for r in 0..n_out {
            let w = dequant_row(GgmlType::Q4K, &blocks[r * rb..(r + 1) * rb], n_in);
            let mut acc = 0.0f64;
            for i in 0..n_in {
                acc += w[i] as f64 * x[i] as f64;
            }
            out[r] = acc;
        }
        out
    }

    /// 実形状 (640x2560) の合成データでスカラー経路と融合経路の ns/行 を出す。
    /// 実モデルは読まない。速度は環境依存なので合否判定には使わない (数値だけ出す)。
    #[test]
    fn perf_q4k_fused_vs_scalar_ns_per_row() {
        if !fused_ready("perf_q4k_fused_vs_scalar_ns_per_row") {
            return;
        }
        use std::hint::black_box;
        use std::time::Instant;

        let x = make_x_wide(PERF_N_IN);
        let blocks = make_expert(GgmlType::Q4K, PERF_N_IN, PERF_N_OUT, 0);
        let mut out = vec![0.0f32; PERF_N_OUT];
        let (xs, bs) = (x.as_slice(), blocks.as_slice());

        // ウォームアップ (初回のページフォルトを測り込みから外す)
        expert_gemv_scalar(GgmlType::Q4K, black_box(bs), PERF_N_IN, PERF_N_OUT, black_box(xs), &mut out)
            .unwrap();
        expert_gemv(GgmlType::Q4K, black_box(bs), PERF_N_IN, PERF_N_OUT, black_box(xs), &mut out)
            .unwrap();

        let reps = 10usize;
        let t = Instant::now();
        for _ in 0..reps {
            expert_gemv_scalar(
                GgmlType::Q4K,
                black_box(bs),
                PERF_N_IN,
                PERF_N_OUT,
                black_box(xs),
                &mut out,
            )
            .unwrap();
            black_box(&out);
        }
        let scalar = t.elapsed();

        let t = Instant::now();
        for _ in 0..reps {
            expert_gemv(
                GgmlType::Q4K,
                black_box(bs),
                PERF_N_IN,
                PERF_N_OUT,
                black_box(xs),
                &mut out,
            )
            .unwrap();
            black_box(&out);
        }
        let fused = t.elapsed();

        let rows = (reps * PERF_N_OUT) as f64;
        let sc_ns = scalar.as_nanos() as f64 / rows;
        let fu_ns = fused.as_nanos() as f64 / rows;
        eprintln!(
            "Q4_K {} 行 x {} 列: スカラー {:.1} ns/行, 融合 {:.1} ns/行, {:.2} 倍 (reps={})",
            PERF_N_OUT,
            PERF_N_IN,
            sc_ns,
            fu_ns,
            sc_ns / fu_ns,
            reps
        );
        assert!(sc_ns > 0.0 && fu_ns > 0.0, "計測値が 0 (測れていない)");
    }

    // ---- 7. バッチ GEMM (H3) -----------------------------------------------

    /// m トークンぶんの入力 (`xs[t*n_in + i]`)。トークンごとに値の列を変える
    /// (トークンと行の取り違え、行の使い回しを検出するため)。
    fn make_xs(m: usize, n_in: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(m * n_in);
        for t in 0..m {
            for i in 0..n_in {
                let k = (i * 37 + t * 911) % 101;
                v.push((k as f32 - 50.0) / 64.0);
            }
        }
        v
    }

    /// 参照: `expert_gemv_any` を m 回呼んだ結果を、GEMM と同じ並び (`t*n_out + r`) に詰める。
    fn gemv_any_m_times(
        ty: GgmlType,
        blocks: &[u8],
        n_in: usize,
        n_out: usize,
        xs: &[f32],
        m: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n_out];
        let mut one = vec![0.0f32; n_out];
        for t in 0..m {
            one.iter_mut().for_each(|v| *v = 0.0);
            expert_gemv_any(ty, blocks, n_in, n_out, &xs[t * n_in..(t + 1) * n_in], &mut one)
                .expect("gemv_any");
            out[t * n_out..(t + 1) * n_out].copy_from_slice(&one);
        }
        out
    }

    #[test]
    fn gemm_matches_m_times_gemv_any_bits() {
        // 本体の契約: `outs[t*n_out + r]` が 1 行版を m 回呼んだ結果とビット一致。
        // m = 1 (1 行版と同値) / 4 / 17 (タイル外れ) で見る。
        for ty in ALL_TYPES {
            let blocks = make_expert(ty, N_IN, N_OUT, 0);
            for m in [1usize, 4, 17] {
                let xs = make_xs(m, N_IN);
                let mut got = vec![0.0f32; m * N_OUT];
                expert_gemm_any(ty, &blocks, N_IN, N_OUT, &xs, m, &mut got)
                    .unwrap_or_else(|e| panic!("{ty:?} m={m}: {e}"));
                let want = gemv_any_m_times(ty, &blocks, N_IN, N_OUT, &xs, m);
                expect_bits(&got, &want);
                // 縮退していないこと (全 0 なら一致しても意味が無い)
                assert!(
                    got.iter().any(|v| *v != 0.0),
                    "{ty:?} m={m}: 出力が全 0 (テストが無意味)"
                );
                assert!(got.iter().all(|v| v.is_finite()), "{ty:?} m={m}: 非有限値");
                // トークンごとに値が違うこと (行の取り違え・共有の検出)
                if m > 1 {
                    let t0 = &got[0..N_OUT];
                    assert!(
                        (1..m).any(|t| got[t * N_OUT..(t + 1) * N_OUT] != *t0),
                        "{ty:?} m={m}: 全トークンが同じ値 (入力を共有している疑い)"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_matches_m_times_gemv_scalar_bits() {
        // スカラー経路 (`dequant_row_into` + 逐次内積) のバッチ本体 `gemm_rows_scalar` を
        // 直接呼び、1 行版のスカラー経路を m 回呼んだ結果とビット一致することを見る。
        // 「デコードを 1 回に括り出す」変形が丸め順を変えていないことの直接確認で、
        // AVX2/FMA が無い環境で実際に使われる経路でもある。
        // (融合カーネルへ振れる型の `expert_gemm_any` は 1 行版の融合経路と一致するので、
        //  そちらは `gemm_matches_m_times_gemv_any_bits` が見る。)
        for ty in ALL_TYPES {
            let rb = row_bytes(ty, N_IN).unwrap();
            let blocks = make_expert(ty, N_IN, N_OUT, 0);
            for m in [1usize, 4, 17] {
                let xs = make_xs(m, N_IN);
                let mut got = vec![0.0f32; m * N_OUT];
                gemm_rows_scalar(ty, rb, &blocks, N_IN, 0, N_OUT, &xs, m, got.as_mut_ptr(), N_OUT);
                let mut want = vec![0.0f32; m * N_OUT];
                for t in 0..m {
                    let mut one = vec![0.0f32; N_OUT];
                    expert_gemv_scalar(
                        ty,
                        &blocks,
                        N_IN,
                        N_OUT,
                        &xs[t * N_IN..(t + 1) * N_IN],
                        &mut one,
                    )
                    .unwrap();
                    want[t * N_OUT..(t + 1) * N_OUT].copy_from_slice(&one);
                }
                expect_bits(&got, &want);
                assert!(got.iter().any(|v| *v != 0.0), "{ty:?} m={m}: 出力が全 0");
            }
        }
    }

    #[test]
    fn gemm_matches_gemv_any_on_real_shape() {
        // 実形状 (640 行 x 2560 列 = 10 ブロック/行) かつ n_out >= PAR_MIN_ROWS なので、
        // 行チャンクの並列経路とチャンク詰めもここで通る。
        for ty in ALL_TYPES {
            let blocks = make_expert(ty, PERF_N_IN, PERF_N_OUT, 0);
            for m in [1usize, 4] {
                let xs = make_xs(m, PERF_N_IN);
                let mut got = vec![0.0f32; m * PERF_N_OUT];
                expert_gemm_any(ty, &blocks, PERF_N_IN, PERF_N_OUT, &xs, m, &mut got).unwrap();
                let want = gemv_any_m_times(ty, &blocks, PERF_N_IN, PERF_N_OUT, &xs, m);
                expect_bits(&got, &want);
                assert!(got.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");
            }
        }
    }

    #[test]
    fn gemm_seq_entry_matches_parallel_entry() {
        // 行の分割の有無は各要素の計算順序を変えない (ビット一致)。
        let n_out = 640;
        assert!(n_out >= PAR_MIN_ROWS, "行並列が分割する大きさで比べる");
        for ty in ALL_TYPES {
            let blocks = make_expert(ty, N_IN, n_out, 0);
            let m = 3usize;
            let xs = make_xs(m, N_IN);
            let mut par = vec![0.0f32; m * n_out];
            let mut seq = vec![0.0f32; m * n_out];
            expert_gemm_any(ty, &blocks, N_IN, n_out, &xs, m, &mut par).unwrap();
            expert_gemm_any_seq(ty, &blocks, N_IN, n_out, &xs, m, &mut seq).unwrap();
            assert!(par.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");
            expect_bits(&par, &seq);
        }
    }

    #[test]
    fn gemm_fused_gate_fires() {
        // 「緑 = 経路が発動した証拠」ではないので、バッチ融合カーネルの発火を数える。
        // 行数が PAR_MIN_ROWS 未満なので rayon は使わず、このスレッドで数えられる。
        if !q8_0_fused_supported() {
            eprintln!("skip gemm_fused_gate_fires: この CPU には AVX2/FMA が無い");
            return;
        }
        assert!(N_OUT < PAR_MIN_ROWS, "ゲートの計数は逐次経路で行う");
        let xs = make_xs(4, N_IN);
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q5_1, GgmlType::Q8_0] {
            let blocks = make_expert(ty, N_IN, N_OUT, 0);
            let mut out = vec![0.0f32; 4 * N_OUT];
            let before = gemm_fused_count();
            expert_gemm_any(ty, &blocks, N_IN, N_OUT, &xs, 4, &mut out).unwrap();
            let fired = gemm_fused_count() - before;
            assert!(fired >= 1, "{ty:?}: バッチ融合カーネルが発火していない");
        }
        // 対照: Q5_K の退避路 (`DENNO_Q5K_FAST=0`) では 1 行版がスカラー経路なので、
        // バッチ融合も選ばれない (gemm_rows_scalar = expert_gemm_scalar とビット一致)。
        {
            let _g = moe_test_lock();
            set_q5k_fast_for_test(Some(false));
            let blocks = make_expert(GgmlType::Q5K, N_IN, N_OUT, 0);
            let mut out = vec![0.0f32; 4 * N_OUT];
            let mut want = vec![0.0f32; 4 * N_OUT];
            let before = gemm_fused_count();
            expert_gemm_any(GgmlType::Q5K, &blocks, N_IN, N_OUT, &xs, 4, &mut out).unwrap();
            assert_eq!(
                gemm_fused_count(),
                before,
                "Q5_K の退避路でバッチ融合カーネルが発火した (スカラー経路のはず)"
            );
            assert!(out.iter().any(|v| *v != 0.0), "Q5_K: 出力が全 0");
            expert_gemm_scalar(GgmlType::Q5K, &blocks, N_IN, N_OUT, &xs, 4, &mut want).unwrap();
            expect_bits(&out, &want);
            set_q5k_fast_for_test(None);
        }
    }

    #[test]
    fn gemm_rejects_wrong_lengths() {
        let ty = GgmlType::Q8_0;
        let blocks = make_expert(ty, N_IN, N_OUT, 0);
        let m = 3usize;
        let xs = make_xs(m, N_IN);
        let mut out = vec![0.0f32; m * N_OUT];

        // m = 0 / xs の長さ違い / outs の長さ違い
        assert!(expert_gemm_any(ty, &blocks, N_IN, N_OUT, &xs, 0, &mut []).is_err());
        assert!(expert_gemm_any(ty, &blocks, N_IN, N_OUT, &xs[..m * N_IN - 1], m, &mut out).is_err());
        let mut short = vec![0.0f32; m * N_OUT - 1];
        assert!(expert_gemm_any(ty, &blocks, N_IN, N_OUT, &xs, m, &mut short).is_err());
        // blocks の長さ違い
        assert!(expert_gemm_any(ty, &blocks[..blocks.len() - 1], N_IN, N_OUT, &xs, m, &mut out).is_err());
        // n_out = 0
        assert!(expert_gemm_any(ty, &[], N_IN, 0, &[], 0, &mut []).is_err());
        // 対象外の型 (1 行版と同じ門番)
        assert!(expert_gemm_any(GgmlType::F32, &blocks, N_IN, N_OUT, &xs, m, &mut out).is_err());
        assert!(expert_gemm_any(GgmlType::Q6K, &blocks, N_IN, N_OUT, &xs, m, &mut out).is_err());
        // 正常系が通ること (上の否定だけでは「常に Err」でも緑になる)
        assert!(expert_gemm_any(ty, &blocks, N_IN, N_OUT, &xs, m, &mut out).is_ok());
    }

    // ---- 8. k ブロック版 GEMM (moe_xblk) -------------------------------------

    #[test]
    fn gemm_k_block_choice_matches_l1_budget() {
        // KB の選び方そのものを見る (k チャンクが 1 回で終わると、
        // 「k ブロックを外側に出す」変更が発動した証拠にならない)。
        // Q4_K (256 要素): m=1 は cap の 4、m=15 は 1 ブロック (15,360 B)。
        assert_eq!(gemm_k_blocks(256, 1, 4), 4);
        assert_eq!(gemm_k_blocks(256, 8, 4), 2);
        assert_eq!(gemm_k_blocks(256, 15, 4), 1);
        assert_eq!(gemm_k_blocks(256, 32, 4), 1);
        // Q5_1 (32 要素): m=15 は 8 ブロック (256 要素 = 15,360 B)。
        assert_eq!(gemm_k_blocks(32, 1, 8), 8);
        assert_eq!(gemm_k_blocks(32, 15, 8), 8);
        assert_eq!(gemm_k_blocks(32, 32, 8), 4);
        // 実形状では Q4_K / Q5_1 とも k チャンクが複数回に分かれる。
        assert!(PERF_N_IN / 256 > gemm_k_blocks(256, 15, 4));
        assert!(PERF_N_IN / 32 > gemm_k_blocks(32, 15, 8));
    }

    /// k ブロック版と旧カーネル (参照実装) のビット一致を見る共通部。
    fn expect_kblock_bits(
        ty: GgmlType,
        new_k: unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize),
        ref_k: unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize),
        ms: &[usize],
    ) -> usize {
        let n_in = PERF_N_IN;
        let n_out = PERF_N_OUT;
        let blocks = make_expert(ty, n_in, n_out, 0);
        let mut compared = 0usize;
        for &m in ms {
            let xs = make_xs(m, n_in);
            let mut got = vec![0.0f32; m * n_out];
            let mut want = vec![0.0f32; m * n_out];
            // SAFETY: 形状は check_gemm_args と同じ条件を満たし、AVX2/FMA は
            // 呼び出し側が確認している。
            unsafe { new_k(&blocks, n_in, 0, n_out, &xs, m, got.as_mut_ptr(), n_out) };
            unsafe { ref_k(&blocks, n_in, 0, n_out, &xs, m, want.as_mut_ptr(), n_out) };
            expect_bits(&got, &want);
            assert!(
                got.iter().any(|v| *v != 0.0),
                "{ty:?} m={m}: 出力が全 0 (テストが無意味)"
            );
            assert!(got.iter().all(|v| v.is_finite()), "{ty:?} m={m}: 非有限値");
            compared += 1;
        }
        // 行範囲を途中から取る経路 (rayon の行チャンクと同じ形) も見る。
        let m = 15usize;
        let (r0, r1) = (137usize, 381usize);
        let xs = make_xs(m, n_in);
        let mut got = vec![0.0f32; m * (r1 - r0)];
        let mut want = vec![0.0f32; m * (r1 - r0)];
        unsafe { new_k(&blocks, n_in, r0, r1, &xs, m, got.as_mut_ptr(), r1 - r0) };
        unsafe { ref_k(&blocks, n_in, r0, r1, &xs, m, want.as_mut_ptr(), r1 - r0) };
        expect_bits(&got, &want);
        compared += 1;
        compared
    }

    #[test]
    fn gemm_kblock_q4k_matches_ref_bits() {
        if !q8_0_fused_supported() {
            eprintln!("skip gemm_kblock_q4k_matches_ref_bits: AVX2/FMA が無い");
            return;
        }
        // 実形状 (640 行 x 2560 列 = 10 ブロック/行) で m = 1 / 3 / 15 / 16 / 33。
        // m=15 は KB=1 (k チャンク 10 回)、m=1 は KB=4 (3 回) を通る。
        let n = expect_kblock_bits(
            GgmlType::Q4K,
            gemm_q4k_avx2,
            gemm_q4k_avx2_ref,
            &[1, 3, 15, 16, 33],
        );
        eprintln!("gemm_kblock_q4k_matches_ref_bits: {n} 形状がビット一致");
        assert!(n >= 6);
    }

    #[test]
    fn gemm_kblock_q5k_matches_gemv_bits() {
        if !q8_0_fused_supported() {
            eprintln!("skip gemm_kblock_q5k_matches_gemv_bits: AVX2/FMA が無い");
            return;
        }
        // P93 契約: Q5_K のバッチ融合カーネルは 1 行版の融合カーネル
        // ([`gemv_q5k_avx2`]) を m 回呼んだ結果とビット一致する。構造は
        // [`gemm_q4k_avx2`] と同じ k ブロック版で、違いは 5 ビット目のデコードだけ
        // (整数演算なので丸めは発生しない)。実形状 (640 行 x 2560 列) で
        // m = 1 / 3 / 15 / 16 / 33 と行範囲 (137..381) を見る。
        let n = expect_kblock_bits(GgmlType::Q5K, gemm_q5k_avx2, gemm_q5k_avx2_ref, &[
            1, 3, 15, 16, 33,
        ]);
        eprintln!("gemm_kblock_q5k_matches_gemv_bits: {n} 形状がビット一致");
        assert!(n >= 6);
    }

    #[test]
    fn gemm_kblock_q5_1_matches_ref_bits() {
        if !q8_0_fused_supported() {
            eprintln!("skip gemm_kblock_q5_1_matches_ref_bits: AVX2/FMA が無い");
            return;
        }
        let n = expect_kblock_bits(
            GgmlType::Q5_1,
            gemm_q5_1_avx2,
            gemm_q5_1_avx2_ref,
            &[1, 3, 15, 16, 33],
        );
        eprintln!("gemm_kblock_q5_1_matches_ref_bits: {n} 形状がビット一致");
        assert!(n >= 6);
    }

    #[test]
    fn gemm_kblock_through_expert_gemm_any_bits() {
        // 公開入口から呼んでも (行並列あり / なし) 旧カーネルとビット一致すること。
        // `expert_gemm_any` は n_out >= PAR_MIN_ROWS で rayon 分割するので、
        // 行チャンク版の経路がここでも通る。
        if !q8_0_fused_supported() {
            eprintln!("skip gemm_kblock_through_expert_gemm_any_bits: AVX2/FMA が無い");
            return;
        }
        assert!(PERF_N_OUT >= PAR_MIN_ROWS);
        for ty in [GgmlType::Q4K, GgmlType::Q5_1] {
            let n_in = PERF_N_IN;
            let n_out = PERF_N_OUT;
            let blocks = make_expert(ty, n_in, n_out, 0);
            for m in [1usize, 15] {
                let xs = make_xs(m, n_in);
                let mut got = vec![0.0f32; m * n_out];
                let mut want = vec![0.0f32; m * n_out];
                expert_gemm_any(ty, &blocks, n_in, n_out, &xs, m, &mut got).unwrap();
                unsafe {
                    match ty {
                        GgmlType::Q4K => {
                            gemm_q4k_avx2_ref(
                                &blocks,
                                n_in,
                                0,
                                n_out,
                                &xs,
                                m,
                                want.as_mut_ptr(),
                                n_out,
                            )
                        }
                        GgmlType::Q5_1 => {
                            gemm_q5_1_avx2_ref(
                                &blocks,
                                n_in,
                                0,
                                n_out,
                                &xs,
                                m,
                                want.as_mut_ptr(),
                                n_out,
                            )
                        }
                        _ => unreachable!(),
                    }
                }
                expect_bits(&got, &want);
                assert!(got.iter().any(|v| *v != 0.0), "{ty:?} m={m}: 出力が全 0");
            }
        }
    }

    /// マイクロベンチ (CPU だけで完結)。旧カーネルと k ブロック版を同じ
    /// ハーネスで測る。実行:
    /// `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_gemm_kblock`
    #[test]
    #[ignore = "マイクロベンチ (500 回 x 4 形状 x 2 カーネル x 2 型)"]
    fn bench_gemm_kblock_vs_ref_gmacs() {
        use std::hint::black_box;
        use std::time::Instant;
        if !q8_0_fused_supported() {
            eprintln!("skip bench_gemm_kblock_vs_ref_gmacs: AVX2/FMA が無い");
            return;
        }
        const ITERS: usize = 500;
        const WARM: usize = 20;
        let n_in = PERF_N_IN;
        let n_out = PERF_N_OUT;

        macro_rules! run {
            ($label:expr, $k:expr, $m:expr, $blocks:expr, $xs:expr, $out:expr) => {{
                let k: unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize) = $k;
                for _ in 0..WARM {
                    unsafe {
                        k(
                            black_box(&$blocks),
                            n_in,
                            0,
                            n_out,
                            black_box(&$xs),
                            $m,
                            $out.as_mut_ptr(),
                            n_out,
                        )
                    };
                }
                let t0 = Instant::now();
                for _ in 0..ITERS {
                    unsafe {
                        k(
                            black_box(&$blocks),
                            n_in,
                            0,
                            n_out,
                            black_box(&$xs),
                            $m,
                            $out.as_mut_ptr(),
                            n_out,
                        )
                    };
                }
                let dt = t0.elapsed().as_secs_f64();
                let macs = ($m * n_in * n_out * ITERS) as f64;
                eprintln!(
                    "{:<20} m={:<3} {:8.3} ms/回  {:7.1} GMAC/s (1 スレッド)",
                    $label,
                    $m,
                    dt * 1e3 / ITERS as f64,
                    macs / dt / 1e9
                );
                black_box(&$out);
            }};
        }

        for m in [1usize, 8, 15, 32] {
            let xs = make_xs(m, n_in);
            let mut out = vec![0.0f32; m * n_out];
            let q4 = make_expert(GgmlType::Q4K, n_in, n_out, 0);
            let q51 = make_expert(GgmlType::Q5_1, n_in, n_out, 0);
            run!("Q4_K 旧 (ref)", gemm_q4k_avx2_ref, m, q4, xs, out);
            run!("Q4_K 新 (k block)", gemm_q4k_avx2, m, q4, xs, out);
            run!("Q5_1 旧 (ref)", gemm_q5_1_avx2_ref, m, q51, xs, out);
            run!("Q5_1 新 (k block)", gemm_q5_1_avx2, m, q51, xs, out);
        }
    }

    /// task 97 マイクロベンチ: IQ4_XS バッチ融合 vs スカラー バッチ (classic)。
    /// 同一バイナリ内で `set_iq4xs_fast_for_test` で A/B する (load average の
    /// 変動に強い。rep の min を取る)。gate 形 (k=2560, n=640 = 実形 10 ブロック) と
    /// down 代用形 (k=512, n=2560 — down 形 k=640 は 256 の倍数でなく IQ4_XS では
    /// 表現不可。P89 と同じ近傍代用)。
    ///
    /// 実行:
    /// `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_iq4xs_gemm97`
    #[test]
    #[ignore = "マイクロベンチ (IQ4_XS/IQ3_S gate/down 形, m=1/512)"]
    fn bench_iq4xs_gemm97() {
        use std::hint::black_box;
        use std::time::Instant;
        if !q8_0_fused_supported() {
            eprintln!("skip bench_iq4xs_gemm97: AVX2/FMA が無い");
            return;
        }
        let _g = moe_test_lock();
        let set4: fn(Option<bool>) = set_iq4xs_fast_for_test;
        let set3: fn(Option<bool>) = set_iq3s_fast_for_test;
        for (tname, ty, force) in
            [("iq4xs", GgmlType::IQ4Xs, set4), ("iq3s", GgmlType::IQ3S, set3)]
        {
            for (name, k, n) in [("gate", 2560usize, 640usize), ("down-sub", 512usize, 2560usize)]
            {
                // IQ4Xs は既存の fixture (iq4_xs_weights)、IQ3S は make_expert。
                let blocks = match ty {
                    GgmlType::IQ4Xs => iq4_xs_weights(k, n, 11),
                    _ => make_expert(ty, k, n, 0),
                };
                let rb = row_bytes(ty, k).unwrap();
                for m in [1usize, 512] {
                    let xs: Vec<f32> = (0..m * k)
                        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                        .collect();
                    let mut out = vec![0f32; m * n];
                    let mut run = |fused: bool| -> f64 {
                        // ウォームアップ 1 回 + 3 rep の min。
                        gemm_rows(ty, rb, &blocks, k, 0, n, &xs, m, out.as_mut_ptr(), n, fused);
                        let mut best = f64::INFINITY;
                        for _ in 0..3 {
                            let t0 = Instant::now();
                            gemm_rows(
                                ty,
                                rb,
                                &blocks,
                                k,
                                0,
                                n,
                                &xs,
                                m,
                                out.as_mut_ptr(),
                                n,
                                fused,
                            );
                            best = best.min(t0.elapsed().as_secs_f64());
                        }
                        black_box(&out);
                        best
                    };
                    force(Some(true));
                    let t_fused = run(true);
                    force(Some(false));
                    let t_scalar = run(false);
                    force(None);
                    let macs = (m * k * n) as f64;
                    eprintln!(
                        "[bench97] {tname} {name} k={k} n={n} m={m:<3} | fused {:8.3} ms ({:6.1} GMAC/s) | scalar {:8.3} ms ({:6.1} GMAC/s) | {:.2}x",
                        t_fused * 1e3,
                        macs / t_fused / 1e9,
                        t_scalar * 1e3,
                        macs / t_scalar / 1e9,
                        t_scalar / t_fused,
                    );
                }
            }
        }
    }

    /// 行チャンクごとの確保・ゼロ埋め・コピーを消した効果を、実形状
    /// (n_in=2560, n_out=640, m=60, Q4_K) の 1 呼び出しあたり µs で見る。
    ///
    /// 実行:
    /// `RAYON_NUM_THREADS=16 cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_gemm_chunk_alloc`
    #[test]
    #[ignore = "マイクロベンチ (実形状 640x2560, Q4_K, m=60)"]
    fn bench_gemm_chunk_alloc_q4k_m60() {
        use std::hint::black_box;
        use std::time::Instant;
        if !q8_0_fused_supported() {
            eprintln!("skip bench_gemm_chunk_alloc_q4k_m60: AVX2/FMA が無い");
            return;
        }
        const ITERS: usize = 100;
        const WARM: usize = 10;
        const REPS: usize = 5;
        let n_in = PERF_N_IN;
        let n_out = PERF_N_OUT;
        let m = 60usize;
        assert!(n_out >= PAR_MIN_ROWS, "行並列が分割する大きさで測る");
        let blocks = make_expert(GgmlType::Q4K, n_in, n_out, 0);
        let xs = make_xs(m, n_in);
        let mut out = vec![0.0f32; m * n_out];
        let ranges = gemm_row_ranges(n_out, true);
        eprintln!(
            "threads={} ranges={} rows/range={}",
            rayon::current_num_threads(),
            ranges.len(),
            ranges[0].1 - ranges[0].0
        );
        for _ in 0..WARM {
            expert_gemm_any(GgmlType::Q4K, &blocks, n_in, n_out, &xs, m, &mut out).unwrap();
        }
        let mut best = f64::INFINITY;
        let mut worst = 0f64;
        for _ in 0..REPS {
            let t0 = Instant::now();
            for _ in 0..ITERS {
                expert_gemm_any(
                    GgmlType::Q4K,
                    black_box(&blocks),
                    n_in,
                    n_out,
                    black_box(&xs),
                    m,
                    black_box(&mut out),
                )
                .unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            best = best.min(us);
            worst = worst.max(us);
        }
        let macs = (m * n_in * n_out) as f64;
        eprintln!(
            "bench_gemm_chunk_alloc_q4k_m60: {best:.1} us/回 (min, max={worst:.1})  {:.1} GMAC/s",
            macs / (best * 1e-6) / 1e9
        );
        black_box(&out);
    }

    // ---- VNNI (AVX-512) 経路 ------------------------------------------------

    /// 活性を量子化して (`q`, `sc`, `gs`) を確保する (テスト用)。
    fn make_act(xs: &[f32], m: usize, n_in: usize, blk: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
        let mut q = vec![0i8; m * n_in];
        let mut sc = vec![0f32; m * (n_in / blk)];
        let mut gs = vec![0f32; m * (n_in / 32)];
        quant_act_i8(xs, m, n_in, blk, &mut q, &mut sc, &mut gs).expect("quant");
        (q, sc, gs)
    }

    /// カーネルが計算する式の f64 参照実装。
    ///
    /// `Σ_i (w_i の量子化式) * (q_i * xd_b)` を f64 で足す。ただし最小値項 (Q4_K の
    /// `-dmin*m`、Q5_1 の `+m`) は **量子化前の `Σ x`** を使う (カーネルと同じ)。
    /// ここが一致すれば、nibble / 5 ビット目の並び・スケールの割り当て・グループの
    /// 対応は正しい (差は f32 の累積順だけになる)。
    fn ref_kernel_formula(
        ty: GgmlType,
        blocks: &[u8],
        n_in: usize,
        n_out: usize,
        q: &[i8],
        sc: &[f32],
        gs: &[f32],
        t: usize,
    ) -> Vec<f32> {
        let rb = row_bytes(ty, n_in).unwrap();
        let ts = ty.type_size();
        let blk = vnni_act_block(ty).unwrap();
        let nb = n_in / blk;
        let ng32 = n_in / 32;
        let mut out = vec![0f32; n_out];
        let xq = |i: usize| q[t * n_in + i] as f64;
        for (r, o) in out.iter_mut().enumerate() {
            let row = &blocks[r * rb..(r + 1) * rb];
            let mut acc = 0.0f64;
            for b in 0..nb {
                let xd = sc[t * nb + b] as f64;
                let bl = &row[b * ts..(b + 1) * ts];
                let d = half::f16::from_le_bytes([bl[0], bl[1]]).to_f64();
                match ty {
                    GgmlType::Q4K => {
                        let dmin = half::f16::from_le_bytes([bl[2], bl[3]]).to_f64();
                        let scq = &bl[4..16];
                        for j in 0..4usize {
                            for half_i in 0..2usize {
                                let g = 2 * j + half_i;
                                let (sg, mg) = scale_min_k4(g, scq);
                                let mut dot = 0.0f64;
                                for i in 0..32usize {
                                    let byte = bl[16 + j * 32 + i];
                                    let qn =
                                        if half_i == 0 { byte & 0x0f } else { byte >> 4 } as f64;
                                    dot += qn * xq(b * 256 + j * 64 + half_i * 32 + i);
                                }
                                acc += xd * d * (sg as f64) * dot
                                    - dmin * (mg as f64) * gs[t * ng32 + b * 8 + g] as f64;
                            }
                        }
                    }
                    GgmlType::Q5_1 => {
                        let mc = half::f16::from_le_bytes([bl[2], bl[3]]).to_f64();
                        let qh = u32::from_le_bytes([bl[4], bl[5], bl[6], bl[7]]);
                        let mut dot = 0.0f64;
                        for j in 0..16usize {
                            let byte = bl[8 + j];
                            let lo = ((byte & 0x0f) as u32 | (((qh >> j) & 1) << 4)) as f64;
                            let hi = (((byte >> 4) as u32) | (((qh >> (16 + j)) & 1) << 4)) as f64;
                            dot += lo * xq(b * 32 + j) + hi * xq(b * 32 + 16 + j);
                        }
                        acc += xd * d * dot + mc * gs[t * ng32 + b] as f64;
                    }
                    _ => unreachable!(),
                }
            }
            *o = acc as f32;
        }
        out
    }

    /// task 297: `DENNO_Q51_BLK4` の解釈。既定 (未設定) が on で、明示的な偽値だけが
    /// 旧カーネルへ戻す。env は `OnceLock` で 1 回しか読まないので、判定は純関数で固定する。
    #[test]
    fn q5_1_blk4_gate_defaults_on() {
        assert!(q5_1_blk4_from_value(None), "未設定は既定 on");
        assert!(q5_1_blk4_from_value(Some("1")));
        assert!(q5_1_blk4_from_value(Some("on")));
        for off in ["0", "off", "false", "no", "", " 0 "] {
            assert!(
                !q5_1_blk4_from_value(Some(off)),
                "{off:?} は off (旧カーネル) のはず"
            );
        }
    }

    /// task 291: 索引付き VNNI (`VnniAct::tid`) は「トークンを詰め直した活性」と
    /// **ビット一致**する。活性の量子化は行ごとに独立なので、タイル全体を 1 回
    /// 量子化して索引で引いても、expert ごとに詰め直して量子化しても同じ値になる。
    #[test]
    fn vnni_indexed_rows_match_gathered_rows_bitwise() {
        if !vnni_supported() {
            eprintln!("skip vnni_indexed_rows_match_gathered_rows_bitwise: avx512vnni が無い");
            return;
        }
        for (ty, n_in, n_out, blk) in [
            (GgmlType::Q4K, 1024usize, 8usize, 256usize),
            (GgmlType::Q5_1, 128usize, 6usize, 32usize),
        ] {
            let nt = 7usize;
            let xs: Vec<f32> = (0..nt * n_in)
                .map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0)
                .collect();
            let blocks = make_expert(ty, n_in, n_out, 3);
            // タイル全体を 1 回だけ量子化する (索引付き経路と同じ形)。
            let (q, sc, gs) = make_act(&xs, nt, n_in, blk);
            // 2 expert にトークンを分ける (gather した並びはトークン昇順)。
            let picks: [&[usize]; 2] = [&[0, 2, 3], &[1, 4, 5, 6]];
            let mut indexed_all: Vec<Vec<f32>> = Vec::new();
            let mut gathered_all: Vec<Vec<f32>> = Vec::new();
            for sel in picks {
                let m = sel.len();
                // (a) 索引付き: タイルの量子化をそのまま引き、行 → トークン番号を渡す。
                let tid: Vec<u32> = sel.iter().map(|&t| t as u32).collect();
                let act_i = VnniAct {
                    q: &q,
                    sc: &sc,
                    gs: &gs,
                    m,
                    n_in,
                    blk,
                    tid: &tid,
                };
                let mut got = vec![0f32; m * n_out];
                assert!(
                    gemm_rows_vnni(ty, &blocks, n_in, 0, n_out, &act_i, got.as_mut_ptr(), n_out),
                    "{ty:?}: 索引付き VNNI が使われていない"
                );
                // (b) 詰め直し: トークンの行をコピーしてから量子化する (従来経路)。
                let mut gath = Vec::with_capacity(m * n_in);
                for &t in sel {
                    gath.extend_from_slice(&xs[t * n_in..(t + 1) * n_in]);
                }
                let (qg, scg, gsg) = make_act(&gath, m, n_in, blk);
                let act_g = VnniAct {
                    q: &qg,
                    sc: &scg,
                    gs: &gsg,
                    m,
                    n_in,
                    blk,
                    tid: &[],
                };
                let mut want = vec![0f32; m * n_out];
                assert!(
                    gemm_rows_vnni(ty, &blocks, n_in, 0, n_out, &act_g, want.as_mut_ptr(), n_out),
                    "{ty:?}: 詰め直し VNNI が使われていない"
                );
                assert!(
                    got.iter().any(|v| *v != 0.0),
                    "{ty:?}: 出力が全 0 (経路の生死が分からない)"
                );
                let gb: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                let wb: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
                assert_eq!(gb, wb, "{ty:?}: 索引付きと詰め直しで値が違う (n_tok={m})");
                indexed_all.push(got);
                gathered_all.push(want);
            }
            assert_eq!(indexed_all.len(), gathered_all.len());
        }
    }

    /// `quant_act_i8` のスケール・丸め・グループ和を手計算と突き合わせる。
    #[test]
    fn quant_act_i8_scales_rounding_and_groups() {
        // 第 1 ブロック (32 要素) は両端だけ ±1.0 → scale = 1/127、両端は ±127 に張り付く。
        // 第 2 ブロックは全部 0 → scale 1.0・q は全部 0。
        let mut xs = vec![0.0f32; 64];
        xs[0] = -1.0;
        xs[31] = 1.0;
        let (q, sc, gs) = make_act(&xs, 1, 64, 32);
        assert!((sc[0] - 1.0 / 127.0).abs() < 1e-9, "scale {}", sc[0]);
        assert_eq!(q[0], -127, "最小値は -127 に張り付く");
        assert_eq!(q[31], 127, "最大値は 127 に張り付く");
        assert!(q[1..31].iter().all(|&v| v == 0), "0 は 0 のまま");
        assert_eq!(sc[1], 1.0, "全部 0 のブロックのスケールは 1.0");
        assert!(q[32..].iter().all(|&v| v == 0));
        // gs は量子化前の f32 の和 (第 1 ブロックは -1 + 1 = 0)
        assert!(gs[0].abs() < 1e-6, "gs[0]={}", gs[0]);
        assert_eq!(gs[1], 0.0);

        // round-to-nearest: max=1.0 なので q = round(x * 127)
        let mut x2 = vec![0.0f32; 32];
        x2[1] = 1.0;
        x2[2] = -1.0;
        x2[3] = 0.6;
        x2[4] = 0.4;
        x2[5] = 0.0039; // 127 * 0.0039 = 0.4953 → 0
        let (q2, _, gs2) = make_act(&x2, 1, 32, 32);
        assert_eq!(
            &q2[..6],
            &[0, 127, -127, 76, 51, 0],
            "丸めが round-to-nearest でない"
        );
        assert!((gs2[0] - x2.iter().sum::<f32>()).abs() < 1e-6);
    }

    /// VNNI 経路が実際に発火し、f32 融合カーネルと許容誤差で一致する。
    ///
    /// 誤差の出所は活性の int8 量子化だけ (重みは量子化しない) なので、
    /// 相対誤差は 1 ブロックの量子化刻み (`max|x|/127`) の数倍に収まる。
    #[test]
    fn vnni_gemm_matches_fused_kernels_within_tolerance() {
        if !vnni_supported() {
            eprintln!("skip vnni_gemm_matches_fused_kernels_within_tolerance: avx512vnni が無い");
            return;
        }
        for (ty, n_in, n_out, blk) in [
            (GgmlType::Q4K, 512usize, 16usize, 256usize),
            // task 291: nb = 8 (4 ブロック版の経路) も参照式と突き合わせる。
            (GgmlType::Q5_1, 256usize, 512usize, 32usize),
        ] {
            let m = 5usize;
            let blocks = make_expert(ty, n_in, n_out, 0);
            let rb = row_bytes(ty, n_in).unwrap();
            let xs: Vec<f32> = (0..m * n_in)
                .map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0)
                .collect();
            let (q, sc, gs) = make_act(&xs, m, n_in, blk);
            let act = VnniAct {
                q: &q,
                sc: &sc,
                gs: &gs,
                m,
                n_in,
                blk,
                tid: &[],
            };
            let mut got = vec![0f32; m * n_out];
            let before = vnni_calls();
            let used =
                gemm_rows_vnni(ty, &blocks, n_in, 0, n_out, &act, got.as_mut_ptr(), n_out);
            assert!(used, "{ty:?}: VNNI 経路が使われていない");
            assert!(
                vnni_calls() > before,
                "{ty:?}: VNNI カーネルが発火していない (ゲートの通過を数える)"
            );

            let mut want = vec![0f32; m * n_out];
            gemm_rows(
                ty,
                rb,
                &blocks,
                n_in,
                0,
                n_out,
                &xs,
                m,
                want.as_mut_ptr(),
                n_out,
                true,
            );

            assert!(
                got.iter().any(|v| *v != 0.0),
                "{ty:?}: 出力が全 0 (経路の生死が分からない)"
            );

            // (a) 量子化した式そのものとの一致 (カーネルの数式・並びの検証)。
            for t in 0..m {
                let want_q = ref_kernel_formula(ty, &blocks, n_in, n_out, &q, &sc, &gs, t);
                let g = &got[t * n_out..(t + 1) * n_out];
                let s_q = want_q.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
                let rel_q = g
                    .iter()
                    .zip(&want_q)
                    .map(|(a, b)| (a - b).abs() / s_q)
                    .fold(0f32, f32::max);
                eprintln!("{ty:?} t={t}: カーネルの式との差 (f64 基準) {rel_q:.3e}");
                // f32 の累積順の違いだけで 1e-4 台まで出る (キャンセルが大きい形)。
                // 式や並びが違えば O(1) になるので、1e-3 で十分に切り分けられる。
                assert!(
                    rel_q < 1e-3,
                    "{ty:?} t={t}: カーネルの式と一致しない (rel {rel_q:.3e}) — 式か並びが違う"
                );
            }
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
            let max_rel = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs() / scale)
                .fold(0f32, f32::max);
            let mean_rel = got
                .iter()
                .zip(&want)
                .map(|(g, w)| ((g - w).abs() / scale) as f64)
                .sum::<f64>()
                / got.len() as f64;
            let max_abs = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "{ty:?}: max rel {max_rel:.3e} / mean rel {mean_rel:.3e} / max abs {max_abs:.3e} \
                 (基準の最大 |out| = {scale:.3e})"
            );
            // ここは活性の int8 量子化そのものの誤差 (合成データはキャンセルが大きく
            // 最悪側に出る)。実形状での値は `bench_vnni_vs_f32_gmacs` が数字で出す。
            assert!(max_rel < 5e-2, "{ty:?}: 相対誤差 {max_rel} が大きすぎる");
        }
    }

    /// 対象外の型・粒度の違う活性では VNNI 経路を名乗らない (黙って別経路に落とさない)。
    #[test]
    fn vnni_refuses_unsupported_types_and_block_sizes() {
        let (n_in, n_out) = (256usize, 4usize);
        let xs = make_x(n_in);
        let (q, sc, gs) = make_act(&xs, 1, n_in, 256);
        let act = VnniAct {
            q: &q,
            sc: &sc,
            gs: &gs,
            m: 1,
            n_in,
            blk: 256,
            tid: &[],
        };
        let mut out = vec![0f32; n_out];
        for ty in [GgmlType::Q8_0, GgmlType::Q5K] {
            let blocks = make_expert(ty, n_in, n_out, 0);
            assert!(
                !gemm_rows_vnni(ty, &blocks, n_in, 0, n_out, &act, out.as_mut_ptr(), n_out),
                "{ty:?}: 対象外の型なのに VNNI 経路を使おうとした"
            );
        }
        // Q5_1 の活性ブロックは 32 要素なので、256 で作った活性は使えない
        let blocks51 = make_expert(GgmlType::Q5_1, n_in, n_out, 0);
        assert!(
            !gemm_rows_vnni(
                GgmlType::Q5_1,
                &blocks51,
                n_in,
                0,
                n_out,
                &act,
                out.as_mut_ptr(),
                n_out
            ),
            "Q5_1 に 256 要素ブロックの活性を渡せてしまう"
        );
    }

    /// `vnni_enabled` は機能検出と矛盾しない (機能が無ければ必ず false)。
    #[test]
    fn vnni_enabled_needs_feature_detection() {
        if !vnni_supported() {
            assert!(!vnni_enabled(), "機能が無いのに有効になっている");
        }
    }

    /// m の実測分布を模した列 (130 expert / 合計 5120 / 最小 5 / 最大 492)。
    fn bench_m_distribution() -> Vec<usize> {
        let n = 130usize;
        let total = 5120usize;
        let mut ms: Vec<usize> = (0..n).map(|i| 20 + (i * 7) % 41).collect();
        ms[0] = 492;
        ms[1] = 300;
        let mut sum: usize = ms.iter().sum();
        let mut i = 2usize;
        while sum > total {
            let room = ms[i % n].saturating_sub(5);
            let take = (sum - total).min(room).min(20);
            ms[i % n] -= take;
            sum -= take;
            i += 1;
            assert!(i < 100_000, "m 分布を作れない");
        }
        while sum < total {
            ms[i % n] += 1;
            sum += 1;
            i += 1;
        }
        assert_eq!(ms.iter().sum::<usize>(), total);
        ms
    }

    /// 実形状マイクロベンチ (実モデル不要)。
    ///
    /// - 形状: (Q4_K) n_in=2560 / n_out=640、(Q5_1) n_in=640 / n_out=2560。
    /// - m: 130 expert で合計 5120 (5〜492 の裾) の分布と、固定 m=15。
    /// - 重みは 130 expert ぶんを確保し 1 周で全部触るので、重みは L3 (16 MB) に載らない
    ///   (cold を模す)。固定 m=15 は 1 expert だけを繰り返し触る (hot)。
    /// - 1 スレッドと 8 スレッド (この機は 8 コア / 16 SMT)。
    ///
    /// 実行:
    /// `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_vnni_vs_f32`
    #[test]
    #[ignore = "マイクロベンチ (130 expert x 実形状、約 300 MB を確保)"]
    fn bench_vnni_vs_f32_gmacs() {
        use std::time::Instant;
        if !vnni_supported() {
            eprintln!("skip bench_vnni_vs_f32_gmacs: avx512vnni が無い");
            return;
        }
        const ROWS: usize = 64; // 本番の flat スケジューラ (MOE_FLAT_ROWS) と同じ行チャンク
        const REPS: usize = 3;
        const HOT_ITERS: usize = 200;
        let n_expert = 130usize;
        let ms = bench_m_distribution();
        let m_max = *ms.iter().max().unwrap();

        for (tag, ty, n_in, n_out) in [
            ("Q4_K (gate/up)", GgmlType::Q4K, 2560usize, 640usize),
            ("Q5_1 (down)", GgmlType::Q5_1, 640usize, 2560usize),
        ] {
            let blk = vnni_act_block(ty).expect("VNNI 対象型");
            let rb = row_bytes(ty, n_in).unwrap();
            eprintln!(
                "\n== {tag}: n_in={n_in} n_out={n_out} expert={n_expert} 合計 m={} (max {m_max}) \
                 重み {} MB ==",
                ms.iter().sum::<usize>(),
                n_expert * n_out * rb / (1024 * 1024)
            );

            // 重み (130 expert) と活性 (m_max トークン) を確保する。
            let ws: Vec<Vec<u8>> = (0..n_expert)
                .map(|e| make_expert(ty, n_in, n_out, e))
                .collect();
            let xs: Vec<f32> = (0..m_max * n_in)
                .map(|i| ((i * 61 % 127) as f32 - 63.0) / 96.0)
                .collect();
            // VNNI 用の量子化済み活性 (本番では層ごとに expert あたり 1 回だけ作る)。
            let mut acts: Vec<(Vec<i8>, Vec<f32>, Vec<f32>)> = ms
                .iter()
                .map(|&m| make_act(&xs[..m * n_in], m, n_in, blk))
                .collect();

            // 1 スイープ = 全 expert × 行チャンク 64 行。`vnni` で経路を選ぶ。
            struct Ctx<'a> {
                ty: GgmlType,
                n_in: usize,
                n_out: usize,
                blk: usize,
                rb: usize,
                rows: usize,
                xs: &'a [f32],
            }
            fn sweep(
                c: &Ctx<'_>,
                ws: &[Vec<u8>],
                acts: &[(Vec<i8>, Vec<f32>, Vec<f32>)],
                ms: &[usize],
                threads: usize,
                vnni: bool,
                scratches: &mut [Vec<f32>],
            ) -> f64 {
                use std::time::Instant;
                /// 1 スレッドぶんの本体 (expert `lo..hi`)。出力は使い捨て。
                fn run(
                    c: &Ctx<'_>,
                    ws: &[Vec<u8>],
                    acts: &[(Vec<i8>, Vec<f32>, Vec<f32>)],
                    ms: &[usize],
                    vnni: bool,
                    p: *mut f32,
                    lo: usize,
                    hi: usize,
                ) {
                    use std::hint::black_box;
                    for e in lo..hi {
                        let m = ms[e];
                        let x = &c.xs[..m * c.n_in];
                        let mut a = 0usize;
                        while a < c.n_out {
                            let b = (a + c.rows).min(c.n_out);
                            // SAFETY: p は m_max * n_out 要素。a < n_out なので範囲内。
                            let pa = unsafe { p.add(a) };
                            if vnni {
                                let (q, sc, gs) = &acts[e];
                                let act = VnniAct {
                                    q,
                                    sc,
                                    gs,
                                    m,
                                    n_in: c.n_in,
                                    blk: c.blk,
                                    tid: &[],
                                };
                                let used = gemm_rows_vnni(
                                    c.ty,
                                    black_box(&ws[e]),
                                    c.n_in,
                                    a,
                                    b,
                                    &act,
                                    pa,
                                    c.n_out,
                                );
                                assert!(used, "VNNI 経路が使われていない");
                            } else {
                                gemm_rows(
                                    c.ty,
                                    c.rb,
                                    black_box(&ws[e]),
                                    c.n_in,
                                    a,
                                    b,
                                    black_box(x),
                                    m,
                                    pa,
                                    c.n_out,
                                    true,
                                );
                            }
                            a = b;
                        }
                    }
                    black_box(p);
                }
                let per = ws.len().div_ceil(threads.max(1));
                let t0 = Instant::now();
                if threads <= 1 {
                    let p = scratches[0].as_mut_ptr();
                    // SAFETY: scratches[0] は m_max * n_out 要素。書き込みは n_out 列まで。
                    run(c, ws, acts, ms, vnni, p, 0, ws.len());
                } else {
                    std::thread::scope(|s| {
                        let mut hs = Vec::with_capacity(threads);
                        for (ti, sc) in scratches.iter_mut().enumerate().take(threads) {
                            let lo = (ti * per).min(ws.len());
                            let hi = ((ti + 1) * per).min(ws.len());
                            hs.push(s.spawn(move || {
                                let p = sc.as_mut_ptr();
                                run(c, ws, acts, ms, vnni, p, lo, hi);
                            }));
                        }
                        for h in hs {
                            h.join().unwrap();
                        }
                    });
                }
                t0.elapsed().as_secs_f64()
            }

            /// 量子化だけのスイープ (本番では expert ごとに 1 回)。
            fn quant_sweep(
                c: &Ctx<'_>,
                acts: &mut [(Vec<i8>, Vec<f32>, Vec<f32>)],
                ms: &[usize],
                threads: usize,
            ) -> f64 {
                use std::time::Instant;
                let per = acts.len().div_ceil(threads);
                let t0 = Instant::now();
                let parts: Vec<&mut [(Vec<i8>, Vec<f32>, Vec<f32>)]> =
                    acts.chunks_mut(per).collect();
                std::thread::scope(|s| {
                    let mut hs = Vec::with_capacity(parts.len());
                    for (ti, part) in parts.into_iter().enumerate() {
                        let msl = &ms[ti * per..];
                        hs.push(s.spawn(move || {
                            for (k, (q, sc, gs)) in part.iter_mut().enumerate() {
                                let m = msl[k];
                                quant_act_i8(&c.xs[..m * c.n_in], m, c.n_in, c.blk, q, sc, gs)
                                    .unwrap();
                            }
                        }));
                    }
                    for h in hs {
                        h.join().unwrap();
                    }
                });
                t0.elapsed().as_secs_f64()
            }
            let ctx = Ctx {
                ty,
                n_in,
                n_out,
                blk,
                rb,
                rows: ROWS,
                xs: &xs,
            };

            let macs = |ms: &[usize]| -> f64 {
                ms.iter().map(|&m| (m * n_in * n_out) as f64).sum::<f64>()
            };
            let best = |f: &mut dyn FnMut() -> f64| -> f64 {
                let mut b = f64::INFINITY;
                for _ in 0..REPS {
                    b = b.min(f());
                }
                b
            };

            // (a) 固定 m=15 / 1 expert / hot (従来の表と同じ条件)
            {
                let m = 15usize;
                let one = vec![make_expert(ty, n_in, n_out, 0)];
                let one_ms = vec![m];
                let (q, sc, gs) = make_act(&xs[..m * n_in], m, n_in, blk);
                let one_act = vec![(q, sc, gs)];
                let mac = macs(&one_ms) * HOT_ITERS as f64;
                let mut hot_scratch = vec![vec![0f32; m_max * n_out]];
                let t_f = {
                    let mut f = || {
                        let t0 = Instant::now();
                        for _ in 0..HOT_ITERS {
                            sweep(&ctx, &one, &one_act, &one_ms, 1, false, &mut hot_scratch);
                        }
                        t0.elapsed().as_secs_f64()
                    };
                    best(&mut f)
                };
                let t_v = {
                    let mut v = || {
                        let t0 = Instant::now();
                        for _ in 0..HOT_ITERS {
                            sweep(&ctx, &one, &one_act, &one_ms, 1, true, &mut hot_scratch);
                        }
                        t0.elapsed().as_secs_f64()
                    };
                    best(&mut v)
                };
                eprintln!(
                    "  m=15 hot 1T : f32 {:8.1} GMAC/s | VNNI {:8.1} GMAC/s | 比 {:.2}x",
                    mac / t_f / 1e9,
                    mac / t_v / 1e9,
                    t_f / t_v
                );
            }

            // (a2) f32 経路に対する相対誤差 (全 expert・全行。誤差の出所は活性の int8 量子化だけ)
            {
                let mut out_f = vec![0f32; m_max * n_out];
                let mut out_v = vec![0f32; m_max * n_out];
                let (mut max_abs, mut max_ref) = (0f32, 0f32);
                let (mut sum_abs, mut sum_ref) = (0f64, 0f64);
                for e in 0..n_expert {
                    let m = ms[e];
                    let (q, sc, gs) = &acts[e];
                    let act = VnniAct {
                        q,
                        sc,
                        gs,
                        m,
                        n_in,
                        blk,
                        tid: &[],
                    };
                    let used = gemm_rows_vnni(
                        ty,
                        &ws[e],
                        n_in,
                        0,
                        n_out,
                        &act,
                        out_v.as_mut_ptr(),
                        n_out,
                    );
                    assert!(used, "VNNI 経路が使われていない");
                    gemm_rows(
                        ty,
                        rb,
                        &ws[e],
                        n_in,
                        0,
                        n_out,
                        &xs[..m * n_in],
                        m,
                        out_f.as_mut_ptr(),
                        n_out,
                        true,
                    );
                    for k in 0..m * n_out {
                        let (a, b) = (out_v[k], out_f[k]);
                        max_abs = max_abs.max((a - b).abs());
                        max_ref = max_ref.max(b.abs());
                        sum_abs += (a - b).abs() as f64;
                        sum_ref += b.abs() as f64;
                    }
                }
                eprintln!(
                    "  誤差 (f32 経路比): max |Δ|/max |ref| = {:.3e} / mean |Δ|/mean |ref| = {:.3e}",
                    max_abs / max_ref.max(1e-30),
                    sum_abs / sum_ref.max(1e-30)
                );
            }

            // (b) 分布 / 1 スレッド / cold、(c) 分布 / 8 スレッド / cold
            for threads in [1usize, 8] {
                let mac = macs(&ms);
                let mut scratches: Vec<Vec<f32>> =
                    (0..threads).map(|_| vec![0f32; m_max * n_out]).collect();
                let t_f = {
                    let mut f = || sweep(&ctx, &ws, &acts, &ms, threads, false, &mut scratches);
                    best(&mut f)
                };
                let t_v = {
                    let mut v = || sweep(&ctx, &ws, &acts, &ms, threads, true, &mut scratches);
                    best(&mut v)
                };
                let t_q = {
                    let mut q = || quant_sweep(&ctx, &mut acts, &ms, threads);
                    best(&mut q)
                };
                eprintln!(
                    "  dist cold {threads}T: f32 {:8.1} GMAC/s ({:7.1} ms) | VNNI {:8.1} GMAC/s \
                     ({:7.1} ms) | 量子化 {:6.1} ms | 比 {:.2}x",
                    mac / t_f / 1e9,
                    t_f * 1e3,
                    mac / t_v / 1e9,
                    t_v * 1e3,
                    t_q * 1e3,
                    t_f / (t_v + t_q)
                );
            }
        }
    }

    // ---- M=1 (decode) の VNNI GEMV -----------------------------------------

    /// M=1 VNNI カーネルが計算する式の f64 参照実装。
    ///
    /// **量子化済みの活性** (`q`, `sc`, `gs`) を使うので、差は f32 の累積順だけになる。
    /// ここが一致すれば nibble / 5 ビット目の並び・32 要素グループと重みスケールの
    /// 対応・最小値項の扱いが正しい。
    fn ref_gemv_quantized_f64(
        ty: GgmlType,
        blocks: &[u8],
        n_in: usize,
        n_out: usize,
        q: &[i8],
        sc: &[f32],
        gs: &[f32],
    ) -> Vec<f64> {
        let rb = row_bytes(ty, n_in).unwrap();
        let ts = ty.type_size();
        let xq = |i: usize| q[i] as f64;
        let mut out = vec![0f64; n_out];
        for (r, o) in out.iter_mut().enumerate() {
            let row = &blocks[r * rb..(r + 1) * rb];
            let mut acc = 0.0f64;
            match ty {
                GgmlType::Q4K => {
                    let nb = n_in / 256;
                    for b in 0..nb {
                        let bl = &row[b * ts..(b + 1) * ts];
                        let d = half::f16::from_le_bytes([bl[0], bl[1]]).to_f64();
                        let dmin = half::f16::from_le_bytes([bl[2], bl[3]]).to_f64();
                        let scq = &bl[4..16];
                        for j in 0..4usize {
                            for half_i in 0..2usize {
                                let g8 = 2 * j + half_i;
                                let (sg, mg) = scale_min_k4(g8, scq);
                                let grp = b * 8 + g8; // 32 要素グループ
                                let mut dot = 0.0f64;
                                for i in 0..32usize {
                                    let byte = bl[16 + j * 32 + i];
                                    let qn = if half_i == 0 {
                                        byte & 0x0f
                                    } else {
                                        byte >> 4
                                    } as f64;
                                    dot += qn * xq(grp * 32 + i);
                                }
                                acc += sc[grp] as f64 * d * sg as f64 * dot
                                    - dmin * mg as f64 * gs[grp] as f64;
                            }
                        }
                    }
                }
                GgmlType::Q5_1 => {
                    let nb = n_in / 32;
                    for b in 0..nb {
                        let bl = &row[b * ts..(b + 1) * ts];
                        let d = half::f16::from_le_bytes([bl[0], bl[1]]).to_f64();
                        let mc = half::f16::from_le_bytes([bl[2], bl[3]]).to_f64();
                        let qh = u32::from_le_bytes([bl[4], bl[5], bl[6], bl[7]]);
                        let mut dot = 0.0f64;
                        for j in 0..16usize {
                            let byte = bl[8 + j];
                            let lo = ((byte & 0x0f) as u32 | (((qh >> j) & 1) << 4)) as f64;
                            let hi =
                                (((byte >> 4) as u32) | (((qh >> (16 + j)) & 1) << 4)) as f64;
                            dot += lo * xq(b * 32 + j) + hi * xq(b * 32 + 16 + j);
                        }
                        acc += sc[b] as f64 * d * dot + mc * gs[b] as f64;
                    }
                }
                GgmlType::Q8_0 => {
                    let nb = n_in / 32;
                    for b in 0..nb {
                        let bl = &row[b * ts..(b + 1) * ts];
                        let d = half::f16::from_le_bytes([bl[0], bl[1]]).to_f64();
                        let mut dot = 0.0f64;
                        for i in 0..32usize {
                            dot += (bl[2 + i] as i8) as f64 * xq(b * 32 + i);
                        }
                        acc += sc[b] as f64 * d * dot;
                    }
                }
                other => panic!("テスト対象外の型: {:?}", other),
            }
            *o = acc;
        }
        out
    }

    /// 量子化のブロック長・スケール・`Σ x`・`Σ q` を手計算と突き合わせる。
    #[test]
    fn vnni_m1_quantize_blocks_scales_and_sums() {
        let mut x = vec![0f32; 64];
        x[0] = 2.0;
        x[1] = -1.0;
        // 第 2 ブロック (32..64) は全部 0 → スケール 1.0・q は全部 0。
        let mut a = VnniActM1::default();
        a.quantize(&x).unwrap();
        assert_eq!(a.q.len(), 64);
        assert_eq!(a.sc.len(), 2);
        assert!((a.sc[0] - 2.0 / 127.0).abs() < 1e-12, "sc[0]={}", a.sc[0]);
        assert_eq!(a.sc[1], 1.0, "max=0 のブロックのスケールは 1.0");
        assert_eq!((a.q[0], a.q[1]), (127, -64), "丸めが round-to-nearest でない");
        assert!(a.q[32..].iter().all(|&v| v == 0));
        assert!((a.gs[0] - 1.0).abs() < 1e-6, "gs[0]={}", a.gs[0]);
        assert_eq!(a.gs[1], 0.0);
        assert_eq!(a.sq[0], 127 - 64);
        assert_eq!(a.sq[1], 0);
        assert_eq!(a.q8_fix[0], 128 * (127 - 64));
        assert_eq!(a.q8_fix[8], 0);
        assert_eq!(a.q8_fix.len(), 16, "8 レーン x グループ数");
        // 32 の倍数でない活性は弾く (黙って端数を落とさない)。
        assert!(a.quantize(&vec![0f32; 48]).is_err());
    }

    /// 実形 3 種で f32 経路と比べる (誤差の出所は活性の int8 量子化だけ)。
    ///
    /// `|x|` が大きいケース (i8 に落とすときの飽和側) も同じループで見る。
    /// 量子化はブロックごとに `max|x|/127` で正規化するので、値の絶対値では
    /// 相対誤差は変わらない (変わるのは i8 の飽和ではなく f32 の丸め)。
    #[test]
    fn gemv_vnni_matches_f32_path_within_tolerance() {
        let _g = gemv_vnni_test_guard();
        if !vnni_supported() {
            eprintln!("skip gemv_vnni_matches_f32_path_within_tolerance: avx512vnni が無い");
            return;
        }
        let _gate = VnniGateGuard::on();
        for (tag, ty, n_in, n_out) in [
            ("Q4_K 2560x640", GgmlType::Q4K, 2560usize, 640usize),
            ("Q5_1 640x2560", GgmlType::Q5_1, 640usize, 2560usize),
            ("Q8_0 2560x640", GgmlType::Q8_0, 2560usize, 640usize),
        ] {
            let blocks = make_expert(ty, n_in, n_out, 0);
            for (case, k) in [("通常", 1.0f32), ("|x| 大 (1e4 倍)", 1.0e4f32)] {
                let x: Vec<f32> = make_x_wide(n_in).iter().map(|v| v * k).collect();
                let mut want = vec![0f32; n_out];
                expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut want).unwrap();
                let mut got = vec![0f32; n_out];
                let before = gemv_vnni_calls();
                let used = expert_gemv_any_vnni(ty, &blocks, n_in, n_out, &x, &mut got).unwrap();
                assert!(used, "{tag}: VNNI 経路が使われていない");
                assert!(
                    gemv_vnni_calls() > before,
                    "{tag}: ゲートは開いたがカーネルが発火していない"
                );
                assert!(
                    want.iter().any(|v| *v != 0.0),
                    "{tag}: f32 経路の出力が全 0 (比較が無意味)"
                );
                assert!(got.iter().all(|v| v.is_finite()), "{tag}: 非有限値が出た");

                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
                let max_abs = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (g - w).abs())
                    .fold(0f32, f32::max);
                let mean_abs = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| ((g - w).abs() / scale) as f64)
                    .sum::<f64>()
                    / got.len() as f64;
                // 行ごとの相対誤差 (|want| が基準の 1% 未満の行は除く)。
                let mut row_rel = 0f32;
                for (g, w) in got.iter().zip(&want) {
                    if w.abs() >= 0.01 * scale {
                        row_rel = row_rel.max((g - w).abs() / w.abs());
                    }
                }
                eprintln!(
                    "{tag} [{case}]: max|Δ|/max|ref| = {:.3e} / mean = {:.3e} / 行相対の最大 = {:.3e}",
                    max_abs / scale,
                    mean_abs,
                    row_rel
                );
                // 量子化の刻みは `max|x|/127` の半分 = 入力の 0.39%。積和で
                // 平均化されるので、出力の相対誤差はその 1 桁上に出る。
                assert!(
                    max_abs / scale < 1e-2,
                    "{tag} [{case}]: 相対誤差 {:.3e} が大きすぎる",
                    max_abs / scale
                );
            }
        }
    }

    /// カーネルが「量子化済みの式」をそのまま計算していること (f64 参照との比較)。
    ///
    /// ここは活性の量子化誤差が入らないので、nibble 順・スケール割り当て・最小値項の
    /// 対応が違えば O(1) の差になり、正しければ f32 の累積順だけで 1e-4 台に収まる。
    #[test]
    fn gemv_vnni_matches_quantized_f64_reference() {
        let _g = gemv_vnni_test_guard();
        if !vnni_supported() {
            eprintln!("skip gemv_vnni_matches_quantized_f64_reference: avx512vnni が無い");
            return;
        }
        let _gate = VnniGateGuard::on();
        for (tag, ty, n_in, n_out) in [
            ("Q4_K 2560x640", GgmlType::Q4K, 2560usize, 640usize),
            ("Q5_1 640x2560", GgmlType::Q5_1, 640usize, 2560usize),
            ("Q8_0 2560x640", GgmlType::Q8_0, 2560usize, 640usize),
        ] {
            let blocks = make_expert(ty, n_in, n_out, 0);
            let x = make_x_wide(n_in);
            let mut act = VnniActM1::default();
            act.quantize(&x).unwrap();
            let mut got = vec![0f32; n_out];
            assert!(
                expert_gemv_any_vnni(ty, &blocks, n_in, n_out, &x, &mut got).unwrap(),
                "{tag}: VNNI 経路が使われていない"
            );
            let want = ref_gemv_quantized_f64(ty, &blocks, n_in, n_out, &act.q, &act.sc, &act.gs);
            let scale = want.iter().fold(0f64, |a, v| a.max(v.abs())).max(1e-30);
            let max_rel = got
                .iter()
                .zip(&want)
                .map(|(g, w)| ((*g as f64) - *w).abs() / scale)
                .fold(0f64, f64::max);
            eprintln!("{tag}: 量子化した式との差 (f64 基準) {max_rel:.3e}");
            assert!(
                max_rel < 1e-3,
                "{tag}: カーネルの式と一致しない (rel {max_rel:.3e}) — nibble 順かスケールが違う"
            );
        }
    }

    /// 既定 (env 未設定) では VNNI 経路を名乗らない = `expert_gemv_any` の動作を変えない。
    #[test]
    fn gemv_vnni_is_off_by_default() {
        let _g = gemv_vnni_test_guard();
        set_gemv_vnni_for_test(Some(false));
        let (n_in, n_out) = (2560usize, 640usize);
        let blocks = make_expert(GgmlType::Q4K, n_in, n_out, 0);
        let x = make_x_wide(n_in);
        let mut out = vec![0f32; n_out];
        let before = gemv_vnni_calls();
        assert!(
            !expert_gemv_any_vnni(GgmlType::Q4K, &blocks, n_in, n_out, &x, &mut out).unwrap(),
            "既定で VNNI 経路を名乗った"
        );
        assert_eq!(gemv_vnni_calls(), before, "既定でカーネルが発火した");
        set_gemv_vnni_for_test(None);
    }

    /// M=1 VNNI のマイクロベンチ (1 スレッド / 8 スレッド、f32 経路との比)。
    ///
    /// - 形は実形: Q4_K 2560x640 / Q5_1 640x2560 / Q8_0 2560x640 (n_in x n_out)。
    /// - decode は 1 トークンで 48 層 x 10 expert の別々の重み (合計 487 MB) を触るので、
    ///   ここでは 24 枚を巡回して L3 (16 MB) に載りきらない条件にする
    ///   (実機の mmap cold よりは温かい = 比は上振れしうる)。
    /// - 実行:
    ///   `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_gemv_vnni`
    #[test]
    #[ignore = "マイクロベンチ (24 枚 x 3 形の重みを確保、約 90 MB)"]
    fn bench_gemv_vnni_m1_gmacs() {
        use std::time::Instant;
        let _g = gemv_vnni_test_guard();
        if !vnni_supported() {
            eprintln!("skip bench_gemv_vnni_m1_gmacs: avx512vnni が無い");
            return;
        }
        let _gate = VnniGateGuard::on();
        const N_MAT: usize = 24;
        const REPS: usize = 7;

        /// f32 と VNNI を交互に測り、それぞれの最小を返す。
        ///
        /// このコンテナはホスト共有で load average が動くので、別々に測ると
        /// 比が ±30% ぶれる。同じ rep の中で続けて測って交互に取る。
        fn paired(reps: usize, mut a: impl FnMut(), mut b: impl FnMut()) -> (f64, f64) {
            let (mut ba, mut bb) = (f64::INFINITY, f64::INFINITY);
            for i in 0..reps {
                let t0 = Instant::now();
                a();
                let ta = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                b();
                let tb = t0.elapsed().as_secs_f64();
                if i > 0 {
                    // 1 回目はウォームアップとして捨てる。
                    ba = ba.min(ta);
                    bb = bb.min(tb);
                }
            }
            (ba, bb)
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("8 スレッドの rayon プール");

        for (tag, ty, n_in, n_out) in [
            ("Q4_K 2560x640", GgmlType::Q4K, 2560usize, 640usize),
            ("Q5_1 640x2560", GgmlType::Q5_1, 640usize, 2560usize),
            ("Q8_0 2560x640", GgmlType::Q8_0, 2560usize, 640usize),
        ] {
            let ws: Vec<Vec<u8>> = (0..N_MAT)
                .map(|e| make_expert(ty, n_in, n_out, e))
                .collect();
            let x = make_x_wide(n_in);
            let mut of = vec![0f32; n_out]; // f32 経路の出力
            let mut ov = vec![0f32; n_out]; // VNNI 経路の出力
            let bytes = N_MAT * n_out * row_bytes(ty, n_in).unwrap();
            let macs = (N_MAT * n_in * n_out) as f64;
            let before = gemv_vnni_calls();

            // (a) 24 枚を巡回 (L3 16 MB に載りきらない = 帯域も見る)。
            let (t_f1, t_v1) = paired(
                REPS,
                || {
                    for w in &ws {
                        expert_gemv_any_seq(ty, w, n_in, n_out, &x, &mut of).unwrap();
                    }
                    std::hint::black_box(&of);
                },
                || {
                    for w in &ws {
                        assert!(expert_gemv_any_vnni_seq(ty, w, n_in, n_out, &x, &mut ov).unwrap());
                    }
                    std::hint::black_box(&ov);
                },
            );
            let (t_f8, t_v8) = paired(
                REPS,
                || {
                    pool.install(|| {
                        for w in &ws {
                            expert_gemv_any(ty, w, n_in, n_out, &x, &mut of).unwrap();
                        }
                    });
                },
                || {
                    pool.install(|| {
                        for w in &ws {
                            assert!(expert_gemv_any_vnni(ty, w, n_in, n_out, &x, &mut ov).unwrap());
                        }
                    });
                },
            );
            // (b) 1 枚を 24 回 (毎回同じ重み = L2 に載る)。帯域ではなく
            //     カーネルとスレッド起動のコストを見る。
            let one = &ws[0];
            let (h_f1, h_v1) = paired(
                REPS,
                || {
                    for _ in 0..N_MAT {
                        expert_gemv_any_seq(ty, one, n_in, n_out, &x, &mut of).unwrap();
                    }
                    std::hint::black_box(&of);
                },
                || {
                    for _ in 0..N_MAT {
                        assert!(expert_gemv_any_vnni_seq(ty, one, n_in, n_out, &x, &mut ov).unwrap());
                    }
                    std::hint::black_box(&ov);
                },
            );
            let (h_f8, h_v8) = paired(
                REPS,
                || {
                    pool.install(|| {
                        for _ in 0..N_MAT {
                            expert_gemv_any(ty, one, n_in, n_out, &x, &mut of).unwrap();
                        }
                    });
                },
                || {
                    pool.install(|| {
                        for _ in 0..N_MAT {
                            assert!(
                                expert_gemv_any_vnni(ty, one, n_in, n_out, &x, &mut ov).unwrap()
                            );
                        }
                    });
                },
            );
            assert!(
                gemv_vnni_calls() > before,
                "{tag}: VNNI カーネルが発火していない (ゲートの通過を数える)"
            );
            eprintln!(
                "{tag}: 重み {} MB / {} MAC/枚\n  \
                 24 枚 (L3 超)  1T f32 {:6.1} -> VNNI {:6.1} GMAC/s ({:.2}x) \
                 | 8T f32 {:6.1} -> VNNI {:6.1} GMAC/s ({:.2}x)\n  \
                 1 枚 x24 (L2)  1T f32 {:6.1} -> VNNI {:6.1} GMAC/s ({:.2}x) \
                 | 8T f32 {:6.1} -> VNNI {:6.1} GMAC/s ({:.2}x)",
                bytes / (1024 * 1024),
                n_in * n_out,
                macs / t_f1 / 1e9,
                macs / t_v1 / 1e9,
                t_f1 / t_v1,
                macs / t_f8 / 1e9,
                macs / t_v8 / 1e9,
                t_f8 / t_v8,
                macs / h_f1 / 1e9,
                macs / h_v1 / 1e9,
                h_f1 / h_v1,
                macs / h_f8 / 1e9,
                macs / h_v8 / 1e9,
                h_f8 / h_v8,
            );
        }
    }

    // ---- 9. grouped GEMM (可変 m) ------------------------------------------

    /// m の一覧から gather 索引 (`by_expert`) を組み立てる。
    ///
    /// expert 内のトークンは `(e * 37) % (ntok - m + 1)` から連続 m 個 (昇順・重複なし)。
    /// ルータのスロットは `i % k`。
    fn by_expert_from_ms(ms: &[usize], ntok: usize, k: usize) -> Vec<Vec<(usize, usize)>> {
        ms.iter()
            .enumerate()
            .map(|(e, &m)| {
                assert!(m <= ntok, "m {m} がトークン数 {ntok} を超える");
                let base = (e * 37) % (ntok - m + 1);
                (0..m).map(|i| (base + i, i % k)).collect()
            })
            .collect()
    }

    #[test]
    fn grouped_segments_are_descending_and_contiguous() {
        let ms = [7usize, 3, 7, 1, 6, 3];
        let (n_in, n_out) = (8usize, 4usize);
        let ntok = 9usize;
        let x_all = make_xs(ntok, n_in);
        let by = by_expert_from_ms(&ms, ntok, 3);
        let gb = build_grouped_batch(&by, &x_all, n_in, n_out).unwrap();

        assert_eq!(gb.m_total, ms.iter().sum::<usize>());
        assert_eq!(gb.segs.len(), ms.len());
        // m の降順 (同 m は expert 昇順)
        for w in gb.segs.windows(2) {
            assert!(w[0].m >= w[1].m, "m が降順でない: {:?} -> {:?}", w[0], w[1]);
            if w[0].m == w[1].m {
                assert!(
                    w[0].expert < w[1].expert,
                    "同 m で expert 昇順でない: {:?} -> {:?}",
                    w[0],
                    w[1]
                );
            }
        }
        // オフセットは 0 から隙間なく連続し、終端が xs / outs の長さに一致する
        let (mut xo, mut oo) = (0usize, 0usize);
        for s in &gb.segs {
            assert_eq!(s.x_off as usize, xo, "x_off が連続でない: {s:?}");
            assert_eq!(s.out_off as usize, oo, "out_off が連続でない: {s:?}");
            xo += s.m as usize * n_in;
            oo += s.m as usize * n_out;
        }
        assert_eq!(xo, gb.xs.len());
        assert_eq!(xo, gb.m_total * n_in);
        assert_eq!(oo, gb.outs_len(n_out));
        assert_eq!(
            check_segments(&gb.segs, n_in, n_out, gb.xs.len(), gb.outs_len(n_out)).unwrap(),
            gb.m_total
        );
        // xs は gather した行 (expert 内はトークン昇順)
        for s in &gb.segs {
            let picks = &by[s.expert as usize];
            assert_eq!(picks.len(), s.m as usize);
            for (i, &(t, _)) in picks.iter().enumerate() {
                let a = s.x_off as usize + i * n_in;
                assert_eq!(
                    &gb.xs[a..a + n_in],
                    &x_all[t * n_in..(t + 1) * n_in],
                    "segment expert={} 行 {i} が gather と違う",
                    s.expert
                );
            }
        }
        // 空の expert は segment にならない (m = 0 の空タスクを作らない)
        let mut by2 = by.clone();
        by2[2] = Vec::new();
        let gb2 = build_grouped_batch(&by2, &x_all, n_in, n_out).unwrap();
        assert_eq!(gb2.segs.len(), ms.len() - 1);
        assert!(gb2.segs.iter().all(|s| s.expert != 2));
    }

    #[test]
    fn grouped_cpu_matches_scalar_entry_all_types() {
        // 小さな形で全 4 型を「既存の per-expert 経路 (スカラー)」とビット比較する。
        let (n_in, n_out) = (N_IN, N_OUT);
        let ms = [3usize, 1, 4, 2];
        let ntok = 5usize;
        let x_all = make_xs(ntok, n_in);
        let by = by_expert_from_ms(&ms, ntok, 2);
        for ty in ALL_TYPES {
            let ws: Vec<Vec<u8>> = (0..ms.len())
                .map(|e| make_expert(ty, n_in, n_out, e))
                .collect();
            let wrefs: Vec<&[u8]> = ws.iter().map(|v| v.as_slice()).collect();
            let gb = build_grouped_batch(&by, &x_all, n_in, n_out).unwrap();
            let mut got = vec![0.0f32; gb.outs_len(n_out)];
            grouped_expert_gemm_cpu(ty, &wrefs, n_in, n_out, &gb.segs, &gb.xs, &mut got)
                .unwrap_or_else(|e| panic!("{ty:?}: {e}"));
            for s in &gb.segs {
                let m = s.m as usize;
                let x0 = s.x_off as usize;
                let o = s.out_off as usize;
                let mut want = vec![0.0f32; m * n_out];
                expert_gemm_scalar(
                    ty,
                    wrefs[s.expert as usize],
                    n_in,
                    n_out,
                    &gb.xs[x0..x0 + m * n_in],
                    m,
                    &mut want,
                )
                .unwrap();
                expect_bits(&got[o..o + m * n_out], &want);
                assert!(
                    want.iter().any(|v| *v != 0.0),
                    "{ty:?} expert {}: 出力が全 0 (テストが無意味)",
                    s.expert
                );
            }
            assert!(got.iter().all(|v| v.is_finite()), "{ty:?}: 非有限値");
        }
    }

    #[test]
    fn grouped_cpu_matches_per_expert_bits_real_shape() {
        // 実形状 (n_in=2560 / n_out=640、130 expert、合計 5120、m は 5〜492)。
        // Q4_K は gate/up 形、Q5_1 は down 形 (n_in=640 → n_out=2560)。
        let ms = bench_m_distribution();
        let ntok = 512usize; // 512 トークン × k=10 = 5120
        assert_eq!(ms.len(), 130);
        assert_eq!(ms.iter().sum::<usize>(), 5120);
        assert_eq!(ms.iter().max(), Some(&492));
        assert_eq!(ms.iter().min(), Some(&5));
        let by = by_expert_from_ms(&ms, ntok, 10);
        for (ty, n_in, n_out) in [
            (GgmlType::Q4K, PERF_N_IN, PERF_N_OUT),
            (GgmlType::Q5_1, PERF_N_OUT, PERF_N_IN),
        ] {
            let ws: Vec<Vec<u8>> = (0..ms.len())
                .map(|e| make_expert(ty, n_in, n_out, e))
                .collect();
            let wrefs: Vec<&[u8]> = ws.iter().map(|v| v.as_slice()).collect();
            let x_all = make_xs(ntok, n_in);
            let gb = build_grouped_batch(&by, &x_all, n_in, n_out).unwrap();
            assert_eq!(gb.segs.len(), 130);
            let mut got = vec![0.0f32; gb.outs_len(n_out)];
            grouped_expert_gemm_cpu(ty, &wrefs, n_in, n_out, &gb.segs, &gb.xs, &mut got)
                .unwrap_or_else(|e| panic!("{ty:?}: {e}"));
            // (a) 既存の per-expert 経路 (スカラー) とビット一致
            for s in &gb.segs {
                let m = s.m as usize;
                let x0 = s.x_off as usize;
                let o = s.out_off as usize;
                let mut want = vec![0.0f32; m * n_out];
                expert_gemm_scalar(
                    ty,
                    wrefs[s.expert as usize],
                    n_in,
                    n_out,
                    &gb.xs[x0..x0 + m * n_in],
                    m,
                    &mut want,
                )
                .unwrap();
                expect_bits(&got[o..o + m * n_out], &want);
                assert!(
                    want.iter().any(|v| *v != 0.0),
                    "{ty:?} expert {}: 出力が全 0",
                    s.expert
                );
            }
            assert!(got.iter().all(|v| v.is_finite()), "{ty:?}: 非有限値");
            // トークン (行) の取り違えが無いこと: 最大 m の expert の先頭 2 行は別の値
            let s0 = gb.segs[0];
            assert!(s0.m > 1, "先頭 segment の m が 1");
            let o0 = s0.out_off as usize;
            assert_ne!(
                got[o0..o0 + n_out],
                got[o0 + n_out..o0 + 2 * n_out],
                "{ty:?}: 同じ expert の 2 トークンが同値 (行を共有している疑い)"
            );
        }
    }

    #[test]
    fn grouped_cpu_does_not_depend_on_segment_order() {
        // m 降順の並びを逆 (m 昇順) に組み直しても結果が変わらないこと。
        let ms = [5usize, 3, 9, 1, 6, 4, 7];
        let ntok = 12usize;
        // n_in は Q4_K のブロック長 256 で割り切れる必要がある (row_bytes の門番)。
        let (n_in, n_out) = (256usize, 8usize);
        let x_all = make_xs(ntok, n_in);
        let by = by_expert_from_ms(&ms, ntok, 4);
        for ty in [GgmlType::Q4K, GgmlType::Q5_1] {
            let ws: Vec<Vec<u8>> = (0..ms.len())
                .map(|e| make_expert(ty, n_in, n_out, e))
                .collect();
            let wrefs: Vec<&[u8]> = ws.iter().map(|v| v.as_slice()).collect();
            let gb = build_grouped_batch(&by, &x_all, n_in, n_out).unwrap();
            let mut want = vec![0.0f32; gb.outs_len(n_out)];
            grouped_expert_gemm_cpu(ty, &wrefs, n_in, n_out, &gb.segs, &gb.xs, &mut want).unwrap();

            let mut perm: Vec<usize> = (0..gb.segs.len()).collect();
            perm.reverse();
            let mut segs2: Vec<Segment> = Vec::with_capacity(gb.segs.len());
            let mut xs2: Vec<f32> = Vec::with_capacity(gb.xs.len());
            let (mut xo, mut oo) = (0usize, 0usize);
            for &i in &perm {
                let s = gb.segs[i];
                let m = s.m as usize;
                let x0 = s.x_off as usize;
                segs2.push(Segment {
                    expert: s.expert,
                    m: s.m,
                    x_off: xo as u32,
                    out_off: oo as u32,
                });
                xs2.extend_from_slice(&gb.xs[x0..x0 + m * n_in]);
                xo += m * n_in;
                oo += m * n_out;
            }
            let mut got = vec![0.0f32; gb.outs_len(n_out)];
            grouped_expert_gemm_cpu(ty, &wrefs, n_in, n_out, &segs2, &xs2, &mut got).unwrap();
            // 元の並びへ戻して突き合わせる。
            let mut back = vec![0.0f32; gb.outs_len(n_out)];
            let mut o = 0usize;
            for &i in &perm {
                let d = gb.segs[i].out_off as usize;
                let n = gb.segs[i].m as usize * n_out;
                back[d..d + n].copy_from_slice(&got[o..o + n]);
                o += n;
            }
            expect_bits(&back, &want);
            assert!(want.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");
            assert_ne!(
                want[..n_out],
                want[gb.segs[0].m as usize * n_out..],
                "{ty:?}: segment の範囲がずれている疑い"
            );
        }
    }

    #[test]
    fn grouped_cpu_rejects_bad_tables() {
        let (n_in, n_out) = (N_IN, N_OUT);
        for ty in [GgmlType::Q4K, GgmlType::Q5_1] {
            let w0 = make_expert(ty, n_in, n_out, 0);
            let weights: [&[u8]; 1] = [&w0];
            let xs = make_xs(3, n_in);
            let mut outs = vec![0.0f32; 3 * n_out];
            let ok = [Segment {
                expert: 0,
                m: 3,
                x_off: 0,
                out_off: 0,
            }];
            grouped_expert_gemm_cpu(ty, &weights, n_in, n_out, &ok, &xs, &mut outs).unwrap();
            assert!(outs.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");

            // xs が短い (m の合計と合わない)
            let e = grouped_expert_gemm_cpu(ty, &weights, n_in, n_out, &ok, &xs[..xs.len() - 1], &mut outs)
                .unwrap_err();
            assert!(format!("{e}").contains("xs"), "エラー文が違う: {e}");
            // outs が短い
            let n = outs.len() - 1;
            let e = grouped_expert_gemm_cpu(ty, &weights, n_in, n_out, &ok, &xs, &mut outs[..n])
                .unwrap_err();
            assert!(format!("{e}").contains("outs"), "エラー文が違う: {e}");
            // オフセットが連続でない (重複)
            let dup = [
                Segment {
                    expert: 0,
                    m: 2,
                    x_off: 0,
                    out_off: 0,
                },
                Segment {
                    expert: 0,
                    m: 1,
                    x_off: 0,
                    out_off: (2 * n_out) as u32,
                },
            ];
            assert!(
                grouped_expert_gemm_cpu(ty, &weights, n_in, n_out, &dup, &xs, &mut outs).is_err(),
                "{ty:?}: 重複した x_off を通した"
            );
            // m == 0 の segment
            let zero = [Segment {
                expert: 0,
                m: 0,
                x_off: 0,
                out_off: 0,
            }];
            assert!(check_segments(&zero, n_in, n_out, 0, 0).is_err());
            // 重みが無い expert
            let missing = [Segment {
                expert: 1,
                m: 3,
                x_off: 0,
                out_off: 0,
            }];
            let e = grouped_expert_gemm_cpu(ty, &weights, n_in, n_out, &missing, &xs, &mut outs)
                .unwrap_err();
            assert!(format!("{e}").contains("重みが無い"), "エラー文が違う: {e}");
            // 重みの長さが違う
            let short: [&[u8]; 1] = [&w0[..w0.len() - 1]];
            assert!(
                grouped_expert_gemm_cpu(ty, &short, n_in, n_out, &ok, &xs, &mut outs).is_err(),
                "{ty:?}: 短い重みを通した"
            );
        }
    }

    /// grouped CPU 参照実装のマイクロベンチ (GPU 側の比較対象)。
    ///
    /// - 形状: Q4_K は gate/up (n_in=2560 / n_out=640)、Q5_1 は down (640 / 2560)。
    /// - m: 130 expert で合計 5120 (5〜492) の実測分布。
    /// - 1 スレッドと 8 スレッド (segment の列を割る。segment は互いに素な範囲を
    ///   書くだけなので、スレッド数を変えても値は変わらない)。
    /// - 重み 130 expert を 1 周で全部触るので cold (Q4_K 120 MB / Q5_1 160 MB)。
    ///
    /// 実行:
    /// `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_grouped_cpu_gmacs`
    #[test]
    #[ignore = "マイクロベンチ (130 expert x 実形状、約 300 MB を確保)"]
    fn bench_grouped_cpu_gmacs() {
        use std::time::Instant;
        const REPS: usize = 2;
        let ms = bench_m_distribution();
        let n_expert = ms.len();
        let ntok = 512usize;
        let by = by_expert_from_ms(&ms, ntok, 10);

        /// segment の列を `threads` 本に割り、重ならない outs の部分スライスで回す。
        #[allow(clippy::too_many_arguments)]
        fn run_split(
            ty: GgmlType,
            n_in: usize,
            n_out: usize,
            weights: &[&[u8]],
            segs: &[Segment],
            xs: &[f32],
            outs: &mut [f32],
            threads: usize,
        ) -> f64 {
            let rb = row_bytes(ty, n_in).unwrap();
            let per = segs.len().div_ceil(threads.max(1));
            let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::new(); // lo, hi, o_lo, o_hi
            let mut i = 0usize;
            while i < segs.len() {
                let hi = (i + per).min(segs.len());
                let o_lo = segs[i].out_off as usize;
                let last = &segs[hi - 1];
                let o_hi = last.out_off as usize + last.m as usize * n_out;
                ranges.push((i, hi, o_lo, o_hi));
                i = hi;
            }
            // outs を ranges の順に重ならない部分スライスへ切る (範囲は連続している)。
            let mut parts: Vec<&mut [f32]> = Vec::with_capacity(ranges.len());
            let mut rest: &mut [f32] = outs;
            let mut cur = 0usize;
            for &(_, _, o_lo, o_hi) in &ranges {
                let (gap, tail) = rest.split_at_mut(o_lo - cur);
                debug_assert!(gap.is_empty(), "outs の範囲に隙間がある");
                let (mid, tail) = tail.split_at_mut(o_hi - o_lo);
                parts.push(mid);
                rest = tail;
                cur = o_hi;
            }
            let t0 = Instant::now();
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(parts.len());
                for ((lo, hi, _, _), part) in ranges.into_iter().zip(parts) {
                    let part_segs = &segs[lo..hi];
                    let base = part_segs[0].out_off as usize;
                    hs.push(s.spawn(move || {
                        grouped_range_cpu(
                            ty, rb, n_in, n_out, weights, part_segs, xs, base, part,
                        )
                        .unwrap();
                    }));
                }
                for h in hs {
                    h.join().unwrap();
                }
            });
            t0.elapsed().as_secs_f64()
        }

        for (tag, ty, n_in, n_out) in [
            ("Q4_K (gate/up)", GgmlType::Q4K, PERF_N_IN, PERF_N_OUT),
            ("Q5_1 (down)", GgmlType::Q5_1, PERF_N_OUT, PERF_N_IN),
        ] {
            let rb = row_bytes(ty, n_in).unwrap();
            let ws: Vec<Vec<u8>> = (0..n_expert)
                .map(|e| make_expert(ty, n_in, n_out, e))
                .collect();
            let wrefs: Vec<&[u8]> = ws.iter().map(|v| v.as_slice()).collect();
            let x_all = make_xs(ntok, n_in);
            let gb = build_grouped_batch(&by, &x_all, n_in, n_out).unwrap();
            let mut outs = vec![0.0f32; gb.outs_len(n_out)];
            let macs = gb.m_total as f64 * n_in as f64 * n_out as f64;
            eprintln!(
                "\n== {tag}: n_in={n_in} n_out={n_out} expert={n_expert} m_total={} (m {}..{}) \
                 重み {} MB ({rb} B/行) ==",
                gb.m_total,
                ms.iter().min().unwrap(),
                ms.iter().max().unwrap(),
                n_expert * n_out * rb / (1024 * 1024)
            );
            let mut base: Option<Vec<f32>> = None;
            for threads in [1usize, 8] {
                let mut best = f64::INFINITY;
                for _ in 0..REPS {
                    best = best.min(run_split(
                        ty, n_in, n_out, &wrefs, &gb.segs, &gb.xs, &mut outs, threads,
                    ));
                }
                assert!(outs.iter().any(|v| *v != 0.0), "{tag}: 出力が全 0 (計測が無意味)");
                assert!(best > 0.0, "{tag}: 計測値が 0");
                match &base {
                    None => base = Some(outs.clone()),
                    Some(b) => {
                        // スレッド数で値が変わらないこと (segment は互いに素)
                        for (a, w) in outs.iter().zip(b.iter()) {
                            assert_eq!(a.to_bits(), w.to_bits(), "{tag}: {threads}T で値が違う");
                        }
                    }
                }
                eprintln!(
                    "  {threads}T: {:6.3} s = {:6.2} GMAC/s ({:.2} G MAC)",
                    best,
                    macs / best / 1e9,
                    macs / 1e9
                );
            }
        }
    }


    /// IQ4_NL / Q2_0 の AVX2 融合カーネルがスカラー経路と一致すること。
    /// (累積順が違うのでビット一致ではなく相対 1e-4 で見る)
    #[test]
    fn fused_iq_types_match_scalar() {
        if !q4k_fused_supported() {
            return;
        }
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        for ty in [GgmlType::IQ4Nl, GgmlType::Q2_0, GgmlType::IQ2S, GgmlType::IQ3Xxs] {
            let (n_in, n_out) = (256usize, 7usize);
            let blk = ty.blck_size();
            let ts = ty.type_size();
            let nb = n_in / blk;
            let rb = nb * ts;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let p = &mut blocks[r * rb + b * ts..r * rb + (b + 1) * ts];
                    let d = half::f16::from_f32(0.011 + 0.001 * b as f32);
                    p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for j in 2..ts {
                        p[j] = (rnd() * 200.0) as i8 as u8;
                    }
                }
            }
            let x: Vec<f32> = (0..n_in).map(|_| rnd()).collect();
            let mut a = vec![0f32; n_out];
            let mut b2 = vec![0f32; n_out];
            expert_gemv_inner(ty, &blocks, n_in, n_out, &x, &mut a, false, PAR_MIN_ROWS, PAR_MIN_CHUNK_ROWS).unwrap();
            gemv_scalar_body(ty, rb, &blocks, n_in, n_out, &x, &mut b2);
            for i in 0..n_out {
                let scale = b2[i].abs().max(1e-3);
                assert!(
                    (a[i] - b2[i]).abs() / scale < 1e-4,
                    "{ty:?} 行 {i}: fused {} vs scalar {}",
                    a[i],
                    b2[i]
                );
            }
        }
    }

    /// IQ 系のバッチ GEMM がモートークン GEMV とビット一致すること。
    /// (トークン方向のループ位置だけが違い、1 トークンの累積順は同じ)
    /// 例外: Q2_0 (task 95) と IQ4_NL (task 98) の融合 m=1 GEMV は FMA 累積で
    /// 累積順がバッチと違うため非ビット一致 (相対 1e-6 程度)。dequant はビット一致。
    #[test]
    fn fused_iq_gemm_matches_gemv_bitwise() {
        if !q4k_fused_supported() {
            return;
        }
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        for ty in [GgmlType::IQ4Nl, GgmlType::Q2_0, GgmlType::IQ2S, GgmlType::IQ3Xxs] {
            let (n_in, n_out, m) = (256usize, 5usize, 3usize);
            let blk = ty.blck_size();
            let ts = ty.type_size();
            let nb = n_in / blk;
            let rb = nb * ts;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let p = &mut blocks[r * rb + b * ts..r * rb + (b + 1) * ts];
                    let d = half::f16::from_f32(0.013 + 0.002 * b as f32);
                    p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for j in 2..ts {
                        p[j] = (rnd() * 200.0) as i8 as u8;
                    }
                }
            }
            let xs: Vec<f32> = (0..m * n_in).map(|_| rnd()).collect();
            let mut batch = vec![0f32; m * n_out];
            expert_gemm_any(ty, &blocks, n_in, n_out, &xs, m, &mut batch).unwrap();
            for t in 0..m {
                let mut one = vec![0f32; n_out];
                expert_gemv_inner(
                    ty,
                    &blocks,
                    n_in,
                    n_out,
                    &xs[t * n_in..(t + 1) * n_in],
                    &mut one,
                    false,
                    PAR_MIN_ROWS,
                    PAR_MIN_CHUNK_ROWS,
                )
                .unwrap();
                for r in 0..n_out {
                    if matches!(
                        ty,
                        GgmlType::Q2_0 | GgmlType::IQ4Nl | GgmlType::IQ2S | GgmlType::IQ3Xxs
                    ) {
                        // Q2_0 (task 95) / IQ4_NL (task 98) / IQ2_S・IQ3_XXS (task 99)
                        // の融合 m=1 GEMV とバッチの累積順は違う (P89 と同じ立場)。
                        // dequant はビット一致、内積は相対 1e-5。
                        let a = one[r];
                        let b = batch[t * n_out + r];
                        let diff = (a - b).abs();
                        let scale = a.abs().max(b.abs()).max(1e-30);
                        assert!(
                            diff / scale < 1e-5,
                            "{ty:?} token {t} 行 {r}: gemv {} vs gemm {} (rel {})",
                            a, b, diff / scale
                        );
                    } else {
                        assert_eq!(
                            one[r].to_bits(),
                            batch[t * n_out + r].to_bits(),
                            "{ty:?} token {t} 行 {r}: gemv {} vs gemm {}",
                            one[r], batch[t * n_out + r]
                        );
                    }
                }
            }
        }
    }

    /// IQ 系のバッチ GEMM v2 (dequant 1 ブロック 1 回) が v1 (4 トークン使い回し) と
    /// **ビット一致**すること。累積順 (ブロック昇順 → ブロック内 h 昇順 → 偶奇 2 本)
    /// と横加算は同じで、タイルの値も `iq_vec8` と同じだから、m が TG の倍数で
    /// なくても 1 ビットも違わないはず (P83)。
    #[test]
    fn gemm_iq_v2_matches_v1_bitwise() {
        if !q4k_fused_supported() {
            return;
        }
        // gate/up 形 (k=2560) は 4 型全部、down 形 (k=640) はブロックが 32/64 要素の
        // IQ4_NL / Q2_0 だけ (IQ2_S / IQ3_XXS は 256 要素ブロックなので 640 を割れない)。
        let shapes: [(GgmlType, usize, usize); 6] = [
            (GgmlType::IQ4Nl, 2560, 24),
            (GgmlType::Q2_0, 2560, 24),
            (GgmlType::IQ2S, 2560, 24),
            (GgmlType::IQ3Xxs, 2560, 24),
            (GgmlType::IQ4Nl, 640, 16),
            (GgmlType::Q2_0, 640, 16),
        ];
        for (ty, n_in, n_out) in shapes {
            let blk = ty.blck_size();
            let ts = ty.type_size();
            let nb = n_in / blk;
            let rb = nb * ts;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let p = &mut blocks[r * rb + b * ts..r * rb + (b + 1) * ts];
                    let d = half::f16::from_f32(0.013 + 0.002 * b as f32);
                    p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for j in 2..ts {
                        p[j] = pat(j, (r * 131 + b * 17) as u32 + 3);
                    }
                }
            }
            for m in [1usize, 7, 8, 64] {
                let xs = make_xs(m, n_in);
                let mut v1 = vec![0f32; m * n_out];
                let mut v2 = vec![0f32; m * n_out];
                unsafe {
                    match ty {
                        GgmlType::IQ4Nl => {
                            gemm_iq::<0>(&blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out);
                            gemm_iq_v2::<0>(&blocks, n_in, 0, n_out, &xs, m, v2.as_mut_ptr(), n_out);
                        }
                        GgmlType::Q2_0 => {
                            gemm_iq::<1>(&blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out);
                            gemm_iq_v2::<1>(&blocks, n_in, 0, n_out, &xs, m, v2.as_mut_ptr(), n_out);
                        }
                        GgmlType::IQ2S => {
                            gemm_iq::<2>(&blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out);
                            gemm_iq_v2::<2>(&blocks, n_in, 0, n_out, &xs, m, v2.as_mut_ptr(), n_out);
                        }
                        _ => {
                            gemm_iq::<3>(&blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out);
                            gemm_iq_v2::<3>(&blocks, n_in, 0, n_out, &xs, m, v2.as_mut_ptr(), n_out);
                        }
                    }
                }
                for i in 0..m * n_out {
                    assert_eq!(
                        v1[i].to_bits(),
                        v2[i].to_bits(),
                        "{ty:?} n_in={n_in} m={m} 要素 {i}: v1 {} vs v2 {}",
                        v1[i],
                        v2[i]
                    );
                }
            }
        }
    }

    /// P85: AVX-512 (ZMM) 版 ([`gemm_iq_z`]) が v1 とビット一致すること。
    ///
    /// 4 型 × 実形 (k=2560 / k=640) × m = 1/3/7/8/64/129 × tg/r の 4 組合わせ。
    /// m=129 はトークンチャンク (TC=64) の境目 (64 + 64 + 1) と TG の端数を通す。
    /// n_out=7 (奇数) は R=2 の行ペア端数 (最後の 1 行) を通す。
    /// 出力は全要素 `to_bits()` で一致を要求する。
    #[test]
    fn gemm_iq_z_matches_v1_bitwise() {
        if !q4k_fused_supported() || !gemm_iq_z_supported() {
            return;
        }
        // gate/up は k=2560 のみ (k=640 は 256 で割れない)。down は k=640 と k=2560
        // の両方 (NBLK=4 / 5 がどちらも割り切れる形)。
        let shapes: [(GgmlType, Vec<usize>); 4] = [
            (GgmlType::IQ2S, vec![2560]),
            (GgmlType::IQ3Xxs, vec![2560]),
            (GgmlType::IQ4Nl, vec![640, 2560]),
            (GgmlType::Q2_0, vec![640, 2560]),
        ];
        for (ty, n_ins) in shapes {
        for n_in in n_ins {
            let blk = ty.blck_size();
            let ts = ty.type_size();
            let nb = n_in / blk;
            let rb = nb * ts;
            let n_out = 7usize;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let p = &mut blocks[r * rb + b * ts..r * rb + (b + 1) * ts];
                    let d = half::f16::from_f32(0.013 + 0.002 * b as f32);
                    p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for j in 2..ts {
                        p[j] = pat(j, (r * 131 + b * 17) as u32 + 3);
                    }
                }
            }
            // ZMM の前提 (nb % NBLK == 0) を確認 (実形は割り切れる)。
            let kind = iq_kind(ty).unwrap();
            let nblk = gemm_iq_z_nblk(kind);
            assert_eq!(nb % nblk, 0, "{ty:?}: nb={nb} が NBLK={nblk} で割り切れない");
            for m in [1usize, 3, 7, 8, 64, 129] {
                let xs = make_xs(m, n_in);
                let mut v1 = vec![0f32; m * n_out];
                unsafe {
                    match ty {
                        GgmlType::IQ4Nl => gemm_iq::<0>(
                            &blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out,
                        ),
                        GgmlType::Q2_0 => gemm_iq::<1>(
                            &blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out,
                        ),
                        GgmlType::IQ2S => gemm_iq::<2>(
                            &blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out,
                        ),
                        _ => gemm_iq::<3>(
                            &blocks, n_in, 0, n_out, &xs, m, v1.as_mut_ptr(), n_out,
                        ),
                    }
                }
                for (tg, rows) in [(4usize, 1usize), (4, 2), (8, 1), (8, 2)] {
                    let kz = gemm_iq_z_pick(kind, tg, rows)
                        .unwrap_or_else(|| panic!("{ty:?}: z kernel (tg={tg}, r={rows})"));
                    let mut vz = vec![0f32; m * n_out];
                    unsafe { kz(&blocks, n_in, 0, n_out, &xs, m, vz.as_mut_ptr(), n_out) };
                    for i in 0..m * n_out {
                        assert_eq!(
                            v1[i].to_bits(),
                            vz[i].to_bits(),
                            "{ty:?} n_in={n_in} m={m} tg={tg} r={rows} 要素 {i}: v1 {} vs z {}",
                            v1[i],
                            vz[i]
                        );
                    }
                }
            }
        }
        }
    }

    /// P85 マイクロベンチ: v1 (4 トークン使い回し) / v2 (AVX2 タイル) / z (AVX-512,
    /// tg × r の 4 組) を**同一バイナリ内で交互に**測り、rep の最小を出す。
    /// 実行:
    /// `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_gemm_iq_z85`
    #[test]
    #[ignore = "マイクロベンチ (P85: IQ2_S/IQ3_XXS k=2560 n=640, IQ4_NL/Q2_0 k=640 n=2560)"]
    fn bench_gemm_iq_z85() {
        use std::hint::black_box;
        use std::time::Instant;
        if !q4k_fused_supported() {
            eprintln!("skip bench_gemm_iq_z85: AVX2/FMA が無い");
            return;
        }
        const REPS: usize = 7;
        const WARM: usize = 3;
        type Kernel = unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize);
        let shapes: [(GgmlType, usize, usize); 4] = [
            (GgmlType::IQ2S, 2560, 640),
            (GgmlType::IQ3Xxs, 2560, 640),
            (GgmlType::IQ4Nl, 640, 2560),
            (GgmlType::Q2_0, 640, 2560),
        ];
        let z_ok = gemm_iq_z_supported();
        for (ty, n_in, n_out) in shapes {
            let blk = ty.blck_size();
            let ts = ty.type_size();
            let nb = n_in / blk;
            let rb = nb * ts;
            let kind = iq_kind(ty).unwrap();
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let p = &mut blocks[r * rb + b * ts..r * rb + (b + 1) * ts];
                    let d = half::f16::from_f32(0.013 + 0.002 * b as f32);
                    p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for j in 2..ts {
                        p[j] = pat(j, (r * 131 + b * 17) as u32 + 3);
                    }
                }
            }
            // 変種表: (名前, カーネル)。z は 4 組合わせ。
            let mut names: Vec<String> = vec!["v1".into(), "v2".into()];
            let mut kerns: Vec<Kernel> = vec![
                match ty {
                    GgmlType::IQ4Nl => gemm_iq::<0> as Kernel,
                    GgmlType::Q2_0 => gemm_iq::<1> as Kernel,
                    GgmlType::IQ2S => gemm_iq::<2> as Kernel,
                    _ => gemm_iq::<3> as Kernel,
                },
                match ty {
                    GgmlType::IQ4Nl => gemm_iq_v2::<0> as Kernel,
                    GgmlType::Q2_0 => gemm_iq_v2::<1> as Kernel,
                    GgmlType::IQ2S => gemm_iq_v2::<2> as Kernel,
                    _ => gemm_iq_v2::<3> as Kernel,
                },
            ];
            if z_ok {
                for (tg, rows) in [(4usize, 1usize), (4, 2), (8, 1), (8, 2)] {
                    if let Some(k) = gemm_iq_z_pick(kind, tg, rows) {
                        names.push(format!("z tg{tg} r{rows}"));
                        kerns.push(k);
                    }
                }
            }
            for m in [8usize, 32, 64, 128, 256] {
                let xs = make_xs(m, n_in);
                let mut out = vec![0f32; m * n_out];
                let iters = (600 / m).clamp(4, 75);
                for k in &kerns {
                    for _ in 0..WARM {
                        unsafe { k(&blocks, n_in, 0, n_out, &xs, m, out.as_mut_ptr(), n_out) };
                    }
                }
                let nv = kerns.len();
                let mut best = vec![f64::INFINITY; nv];
                for rep in 0..REPS {
                    // 交互に測る (v1 -> v2 -> z... -> v1 -> ...)。
                    for (ki, k) in kerns.iter().enumerate() {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            unsafe {
                                k(
                                    black_box(&blocks),
                                    n_in,
                                    0,
                                    n_out,
                                    black_box(&xs),
                                    m,
                                    out.as_mut_ptr(),
                                    n_out,
                                )
                            };
                        }
                        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                        if rep == 0 || us < best[ki] {
                            best[ki] = best[ki].min(us);
                        }
                    }
                }
                let macs = (m * n_in * n_out) as f64;
                let s: Vec<String> = names
                    .iter()
                    .zip(best.iter())
                    .map(|(n, b)| format!("{n} {:6.1}", macs / (b * 1e-6) / 1e9))
                    .collect();
                eprintln!("[bench85] {ty:?} k={n_in} n={n_out} m={m:<3} | {}", s.join(" | "));
                black_box(&out);
            }
            // 区分内訳 (dequant / fma / write): kprof を強制 on にして既定 z 構成を
            // 1 回 (m=128) 回し、rdtsc サンプルから 1 行を出す。
            if z_ok {
                if let (Some(kz), Some(kv2)) = (
                    gemm_iq_z_pick(kind, gemm_iq_z_tg(), gemm_iq_z_rows()),
                    Some(match ty {
                        GgmlType::IQ4Nl => gemm_iq_v2::<0> as Kernel,
                        GgmlType::Q2_0 => gemm_iq_v2::<1> as Kernel,
                        GgmlType::IQ2S => gemm_iq_v2::<2> as Kernel,
                        _ => gemm_iq_v2::<3> as Kernel,
                    }),
                ) {
                    let m = 128usize;
                    let xs = make_xs(m, n_in);
                    let mut out = vec![0f32; m * n_out];
                    crate::model::gemm_iq_kprof::set_for_test(true);
                    for (name, k) in [("z", kz), ("v2", kv2)] {
                        crate::model::gemm_iq_kprof::reset();
                        for _ in 0..40 {
                            unsafe { k(&blocks, n_in, 0, n_out, &xs, m, out.as_mut_ptr(), n_out) };
                        }
                        if let Some(line) = crate::model::gemm_iq_kprof::line() {
                            let tail = line.split("|").skip(2).collect::<Vec<_>>().join("|");
                            eprintln!("[bench85] kprof {ty:?} m={m} {name}: {tail}");
                        }
                    }
                    crate::model::gemm_iq_kprof::reset();
                    crate::model::gemm_iq_kprof::set_for_test(false);
                }
            }
        }
    }

    /// dispatcher が型と env ゲートに従って z (AVX-512) / v2 / v1 を振り分けていること。
    /// 出力はどれもビット一致なので、カウンタで分岐の通過を見る。
    /// (`DENNO_GEMM_IQ_V2=0` で動かすと z も v2 も発火 0 になる = 逃げ道の確認になる。)
    #[test]
    fn gemm_iq_v2_gate_routes_by_kind() {
        if !q4k_fused_supported() {
            return;
        }
        let want_v2 = gemm_iq_v2_enabled();
        let want_z = want_v2 && gemm_iq_z_supported();
        let (n_in, n_out, m) = (256usize, 5usize, 3usize);
        for ty in [GgmlType::IQ2S, GgmlType::IQ4Nl] {
            let ts = ty.type_size();
            let rb = (n_in / ty.blck_size()) * ts;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                let p = &mut blocks[r * rb..(r + 1) * rb];
                let d = half::f16::from_f32(0.013);
                p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                for j in 2..ts {
                    p[j] = pat(j, r as u32 + 3);
                }
            }
            let xs = make_xs(m, n_in);
            let mut out = vec![0f32; m * n_out];
            let before = GEMM_IQ_V2_CALLS.load(std::sync::atomic::Ordering::Relaxed);
            let z_before = GEMM_IQ_Z_CALLS.load(std::sync::atomic::Ordering::Relaxed);
            // task 99: IQ2_S は既定で task 99 のバッチ融合カーネルへ行くので、
            // このテスト (v2 / z の振り分け) は退避側 (`DENNO_IQ2S_FAST=0` 相当) で見る。
            if ty == GgmlType::IQ2S {
                set_iq2s_fast_for_test(Some(false));
            }
            expert_gemm_any(ty, &blocks, n_in, n_out, &xs, m, &mut out).unwrap();
            if ty == GgmlType::IQ2S {
                set_iq2s_fast_for_test(None);
            }
            let fired = GEMM_IQ_V2_CALLS.load(std::sync::atomic::Ordering::Relaxed) - before;
            let z_fired = GEMM_IQ_Z_CALLS.load(std::sync::atomic::Ordering::Relaxed) - z_before;
            // P85: ZMM が使える CPU では nb % NBLK == 0 の型はすべて z に振られる
            // (このテストの n_in=256 は IQ2S nb=1 / IQ4Nl nb=8 でどちらも割り切れる)。
            // z が使えない環境では v2 / v1 の従来の振り分け。
            let (expect_v2, expect_z) = if want_z {
                (0, 1)
            } else {
                (usize::from(want_v2 && ty == GgmlType::IQ2S), 0)
            };
            assert_eq!(
                fired, expect_v2,
                "{ty:?}: v2 発火回数が期待と違う (v2_enabled={want_v2} z={want_z})"
            );
            assert_eq!(z_fired, expect_z, "{ty:?}: z 発火回数が期待と違う");
        }
    }

    /// gemm_iq_kprof の 1 行形式 (`DENNO_GEMM_IQ_KPROF=1` 相当をテストから強制)。
    ///
    /// 後半は `gemm_rows` の IQ 分岐から `record()` まで通す (v2 カーネルの rdtsc
    /// サンプリングも発火する。m=3 は端数 = トークン 3 個の tail 経路)。
    #[test]
    fn gemm_iq_kprof_line_format() {
        // kprof の累積はプロセス全体の static。他のテストが同じ計器へ積まないよう、
        // MoE のゲート / 計器を触るテストと同じ共有ロックで直列化する。
        let _g = moe_test_lock();
        if !q4k_fused_supported() {
            return;
        }
        crate::model::gemm_iq_kprof::set_for_test(true);
        crate::model::gemm_iq_kprof::reset();
        // 行チャンクタスク 2 回ぶんの実測を積む (m はビン 5 と 6)。
        crate::model::gemm_iq_kprof::record(true, false, 640 * 820, 60 * 2560 * 640, 60, 1_500_000);
        crate::model::gemm_iq_kprof::record(true, false, 640 * 820, 100 * 2560 * 640, 100, 2_500_000);
        crate::model::gemm_iq_kprof::record_experts(37, 64);
        crate::model::gemm_iq_kprof::add_deq(1_000, 60);
        crate::model::gemm_iq_kprof::add_fma(3_000, 60);
        crate::model::gemm_iq_kprof::add_write(500, 60);
        let line = crate::model::gemm_iq_kprof::line().expect("kprof line");
        assert!(line.starts_with("[giq-kprof] calls=2 v2=2 z=0"), "{line}");
        assert!(line.contains("33-64:1") && line.contains("65-128:1"), "{line}");
        assert!(
            line.contains("dequant") && line.contains("fma") && line.contains("write"),
            "{line}"
        );
        assert!(line.contains("m min=60 mean=80.0 max=100"), "{line}");
        assert!(line.contains("nonempty=37/64"), "{line}");
        assert!(line.contains("33-64:25%"), "{line}"); // deq%/m のビン内訳
        crate::model::gemm_iq_kprof::reset();

        // gemm_rows 経路 (IQ2S は既定で v2 に振る)。n_out=5 < PAR_MIN_ROWS なので
        // 行チャンクは 1 個 = record は 1 呼び出しずつ。
        let (n_in, n_out, m) = (256usize, 5usize, 3usize);
        let ts = GgmlType::IQ2S.type_size();
        let mut blocks = vec![0u8; ts * n_out];
        for r in 0..n_out {
            let p = &mut blocks[r * ts..(r + 1) * ts];
            let d = half::f16::from_f32(0.013);
            p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
            for j in 2..ts {
                p[j] = pat(j, r as u32 + 3);
            }
        }
        let xs = make_xs(m, n_in);
        let mut out = vec![0f32; m * n_out];
        // task 99: IQ2S は既定で task 99 のバッチ融合カーネルへ行くので、
        // この経路確認 (kprof の 1 呼び出し積み) は退避側で通す。
        set_iq2s_fast_for_test(Some(false));
        expert_gemm_any(GgmlType::IQ2S, &blocks, n_in, n_out, &xs, m, &mut out).unwrap();
        set_iq2s_fast_for_test(None);
        let line = crate::model::gemm_iq_kprof::line().expect("kprof line (gemm_rows)");
        // P85: AVX-512 が使える環境では z=1 (v2=0)、無い環境では v2=1。
        let head = if gemm_iq_z_supported() {
            "[giq-kprof] calls=1 v2=0 z=1"
        } else {
            "[giq-kprof] calls=1 v2=1 z=0"
        };
        assert!(line.starts_with(head), "{line}");
        assert!(line.contains("2-4:1"), "{line}");
        assert!(line.contains("dequant") && line.contains("fma"), "{line}");
        crate::model::gemm_iq_kprof::reset();
        crate::model::gemm_iq_kprof::set_for_test(false);
        assert!(crate::model::gemm_iq_kprof::line().is_none());
    }

    /// P83 マイクロベンチ: gemm_iq v1 (dequant を 4 トークンで使い回す) と v2
    /// (1 ブロック 1 回 dequant して m トークンに使い回す) を**同一バイナリ内で
    /// 交互に**測り、rep の最小を出す (ホスト共有の負荷変動で別バイナリ比較は
    /// ±35% 動くため)。実行:
    /// `cargo test --release -p denno-engine --lib -- --ignored --nocapture bench_gemm_iq_m_reuse`
    #[test]
    #[ignore = "マイクロベンチ (IQ2_S/IQ3_XXS k=2560 n=640, IQ4_NL/Q2_0 k=640 n=2560)"]
    fn bench_gemm_iq_m_reuse() {
        use std::hint::black_box;
        use std::time::Instant;
        if !q4k_fused_supported() {
            eprintln!("skip bench_gemm_iq_m_reuse: AVX2/FMA が無い");
            return;
        }
        const REPS: usize = 7;
        const WARM: usize = 3;
        let shapes: [(GgmlType, usize, usize); 4] = [
            (GgmlType::IQ2S, 2560, 640),
            (GgmlType::IQ3Xxs, 2560, 640),
            (GgmlType::IQ4Nl, 640, 2560),
            (GgmlType::Q2_0, 640, 2560),
        ];
        type Kernel = unsafe fn(&[u8], usize, usize, usize, &[f32], usize, *mut f32, usize);
        for (ty, n_in, n_out) in shapes {
            let blk = ty.blck_size();
            let ts = ty.type_size();
            let nb = n_in / blk;
            let rb = nb * ts;
            let (v1, v2): (Kernel, Kernel) = match ty {
                GgmlType::IQ4Nl => (gemm_iq::<0>, gemm_iq_v2::<0>),
                GgmlType::Q2_0 => (gemm_iq::<1>, gemm_iq_v2::<1>),
                GgmlType::IQ2S => (gemm_iq::<2>, gemm_iq_v2::<2>),
                _ => (gemm_iq::<3>, gemm_iq_v2::<3>),
            };
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let p = &mut blocks[r * rb + b * ts..r * rb + (b + 1) * ts];
                    let d = half::f16::from_f32(0.013 + 0.002 * b as f32);
                    p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for j in 2..ts {
                        p[j] = pat(j, (r * 131 + b * 17) as u32 + 3);
                    }
                }
            }
            for m in [1usize, 4, 8, 32, 64, 128] {
                let xs = make_xs(m, n_in);
                let mut out = vec![0f32; m * n_out];
                let iters = (600 / m).clamp(4, 75);
                for _ in 0..WARM {
                    unsafe { v1(&blocks, n_in, 0, n_out, &xs, m, out.as_mut_ptr(), n_out) };
                    unsafe { v2(&blocks, n_in, 0, n_out, &xs, m, out.as_mut_ptr(), n_out) };
                }
                let mut best = [f64::INFINITY; 2];
                for rep in 0..REPS {
                    // 交互に測る (v1 -> v2 -> v1 -> ...)。
                    for (ki, k) in [v1, v2].into_iter().enumerate() {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            unsafe {
                                k(black_box(&blocks), n_in, 0, n_out, black_box(&xs), m, out.as_mut_ptr(), n_out)
                            };
                        }
                        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                        if rep == 0 || us < best[ki] {
                            best[ki] = best[ki].min(us);
                        }
                    }
                }
                let macs = (m * n_in * n_out) as f64;
                eprintln!(
                    "[bench83] {ty:?} k={n_in} n={n_out} m={m:<3} v1 {:7.1} GMAC/s | v2 {:7.1} GMAC/s | x{:.2} (us/回 v1 {:.0} v2 {:.0})",
                    macs / (best[0] * 1e-6) / 1e9,
                    macs / (best[1] * 1e-6) / 1e9,
                    best[0] / best[1],
                    best[0],
                    best[1]
                );
                black_box(&out);
            }
        }

        // dequant 単体: 1 行分のタイル生成 (nb ブロック × nvec ベクトル) を回す。
        // 「1 dequant (8 要素) あたり何 ns か」と「m 倍の再利用でどれだけ消えるか」の
        // 分母になる値。ブロックの生バイトをそのまま測る (d が有限になる先頭だけ固定)。
        for (ty, kind, n_in) in [
            (GgmlType::IQ2S, 2usize, 2560usize),
            (GgmlType::IQ3Xxs, 3, 2560),
            (GgmlType::IQ4Nl, 0, 640),
            (GgmlType::Q2_0, 1, 640),
        ] {
            let ts = ty.type_size();
            let nb = n_in / ty.blck_size();
            let mut row = vec![0u8; nb * ts];
            for b in 0..nb {
                let p = &mut row[b * ts..(b + 1) * ts];
                let d = half::f16::from_f32(0.013);
                p[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                for j in 2..ts {
                    p[j] = pat(j, (b * 17) as u32 + 3);
                }
            }
            let (_, nvec) = iq_geom(kind as u8);
            let ng = nvec / 4;
            let p = row.as_ptr();
            let iters = 2000usize;
            // ウォームアップ (キャッシュ + 分岐予測)
            let mut acc = 0f32;
            for _ in 0..20 {
                for b in 0..nb {
                    for g in 0..ng {
                        let vs = unsafe { iq_vec8_4_kind(kind, p.add(b * ts), g) };
                        acc += unsafe { std::arch::x86_64::_mm_cvtss_f32(std::arch::x86_64::_mm256_castps256_ps128(vs[0])) };
                    }
                }
            }
            black_box(acc);
            let t0 = Instant::now();
            for _ in 0..iters {
                for b in 0..nb {
                    for g in 0..ng {
                        let vs = unsafe { iq_vec8_4_kind(kind, p.add(b * ts), g) };
                        acc += unsafe { std::arch::x86_64::_mm_cvtss_f32(std::arch::x86_64::_mm256_castps256_ps128(vs[0])) };
                    }
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            black_box(acc);
            let per = dt * 1e9 / (iters * nb * nvec) as f64;
            eprintln!(
                "[bench83] dequant {ty:?} 1 ベクトル (8 要素) {:.1} ns (1 行 {:.1} us, {} ベクトル/行)",
                per,
                dt * 1e6 / iters as f64,
                nb * nvec
            );
        }
    }

    /// `iq_vec8_4` の KIND を動的に選ぶラッパ (ベンチ専用。本体は使わない)。
    #[cfg(test)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq_vec8_4_kind(kind: usize, p: *const u8, g: usize) -> [std::arch::x86_64::__m256; 4] {
        match kind {
            0 => iq_vec8_4::<0>(p, g),
            1 => iq_vec8_4::<1>(p, g),
            2 => iq_vec8_4::<2>(p, g),
            _ => iq_vec8_4::<3>(p, g),
        }
    }
    // ------------------------------------------------------------------
    // task 3711: m=1 専用カーネル (`gemm_iq_z_m1`)
    // ------------------------------------------------------------------

    /// 小さい m 専用カーネルは `gemm_iq_z` とビット一致する (m・行数・R に依らない)。
    #[test]
    fn task3711_m1_kernel_matches_gemm_iq_z_bitwise() {
        let _g = moe_test_lock();
        for (ty, n_in, n_out) in [
            (GgmlType::IQ3Xxs, 2560usize, 7usize),
            (GgmlType::IQ3Xxs, 2560, 64),
            (GgmlType::IQ3Xxs, 2560, 130),
            (GgmlType::IQ4Nl, 640, 9),
            (GgmlType::IQ4Nl, 640, 128),
            (GgmlType::IQ2S, 2560, 13),
            (GgmlType::Q2_0, 640, 11),
        ] {
            let rb = row_bytes(ty, n_in).unwrap();
            let blocks = make_expert(ty, n_in, n_out, 3);
            for m in 1..=9usize {
                let xs = make_xs(m, n_in);
                let mut want = vec![0f32; m * n_out];
                crate::model::pf_m1::set_cpu2_for_test(Some(false));
                // 64 行チャンク (本番の MOE_FLAT_ROWS と同じ切り方)。
                for r0 in (0..n_out).step_by(64) {
                    let r1 = (r0 + 64).min(n_out);
                    gemm_rows(
                        ty,
                        rb,
                        &blocks,
                        n_in,
                        r0,
                        r1,
                        &xs,
                        m,
                        want.as_mut_ptr().wrapping_add(r0),
                        n_out,
                        true,
                    );
                }
                for rows in [2usize, 4] {
                    crate::model::pf_m1::set_cpu2_for_test(Some(true));
                    crate::model::pf_m1::set_rows_for_test(Some(rows));
                    let mut got = vec![f32::NAN; m * n_out];
                    for r0 in (0..n_out).step_by(64) {
                        let r1 = (r0 + 64).min(n_out);
                        gemm_rows(
                            ty,
                            rb,
                            &blocks,
                            n_in,
                            r0,
                            r1,
                            &xs,
                            m,
                            got.as_mut_ptr().wrapping_add(r0),
                            n_out,
                            true,
                        );
                    }
                    crate::model::pf_m1::set_cpu2_for_test(None);
                    crate::model::pf_m1::set_rows_for_test(None);
                    for i in 0..m * n_out {
                        assert_eq!(
                            want[i].to_bits(),
                            got[i].to_bits(),
                            "{ty:?} n_in={n_in} n_out={n_out} m={m} R={rows} 要素 {i}: {} vs {}",
                            want[i],
                            got[i]
                        );
                    }
                }
            }
        }
    }

    /// m > 8 は専用カーネルの対象外 (ゲート on でも従来カーネルのまま = ビット一致)。
    #[test]
    fn task3711_m1_kernel_leaves_multi_token_alone() {
        let _g = moe_test_lock();
        let ty = GgmlType::IQ3Xxs;
        let (n_in, n_out, m) = (2560usize, 32usize, 12usize);
        let rb = row_bytes(ty, n_in).unwrap();
        let blocks = make_expert(ty, n_in, n_out, 5);
        let xs = make_xs(m, n_in);
        let mut want = vec![0f32; m * n_out];
        let mut got = vec![0f32; m * n_out];
        crate::model::pf_m1::set_cpu2_for_test(Some(false));
        gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &xs, m, want.as_mut_ptr(), n_out, true);
        crate::model::pf_m1::set_cpu2_for_test(Some(true));
        gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &xs, m, got.as_mut_ptr(), n_out, true);
        crate::model::pf_m1::set_cpu2_for_test(None);
        for i in 0..m * n_out {
            assert_eq!(want[i].to_bits(), got[i].to_bits(), "m={m} 要素 {i}");
        }
    }

    /// ゲート on のときだけ専用カーネルが発火する (緑 = 発火の証拠にしない)。
    #[test]
    fn task3711_m1_kernel_fires_only_when_on() {
        let _g = moe_test_lock();
        let ty = GgmlType::IQ3Xxs;
        let (n_in, n_out) = (2560usize, 64usize);
        let rb = row_bytes(ty, n_in).unwrap();
        let blocks = make_expert(ty, n_in, n_out, 7);
        let x = make_x(n_in);
        let mut out = vec![0f32; n_out];
        crate::model::pf_m1::set_cpu2_for_test(Some(false));
        let before = crate::model::pf_m1::m1_fired();
        gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &x, 1, out.as_mut_ptr(), n_out, true);
        assert_eq!(
            crate::model::pf_m1::m1_fired(),
            before,
            "ゲート off なのに m=1 経路が発火した"
        );
        crate::model::pf_m1::set_cpu2_for_test(Some(true));
        gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &x, 1, out.as_mut_ptr(), n_out, true);
        crate::model::pf_m1::set_cpu2_for_test(None);
        assert_eq!(
            crate::model::pf_m1::m1_fired(),
            before + 1,
            "ゲート on なのに m=1 経路が発火していない"
        );
    }

    /// 実形 (gate/up IQ3_XXS 640x2560 + down IQ4_NL 2560x640) の 1 スレッド比較。
    ///
    /// このコンテナは CPU クォータ 2 で load が動くので**相対値**としてだけ読む。
    #[test]
    #[ignore]
    fn bench_m1_miss_shape() {
        use std::time::Instant;
        let (n_in, ff, e) = (2560usize, 640usize, 2560usize);
        let ne: usize = std::env::var("MISS_BENCH_NE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(18);
        let gate: Vec<Vec<u8>> = (0..ne).map(|i| make_expert(GgmlType::IQ3Xxs, n_in, ff, i)).collect();
        let down: Vec<Vec<u8>> = (0..ne)
            .map(|i| make_expert(GgmlType::IQ4Nl, ff, e, i))
            .collect();
        let x = make_x(n_in);
        let xd = make_x(ff);
        let rb_g = row_bytes(GgmlType::IQ3Xxs, n_in).unwrap();
        let rb_d = row_bytes(GgmlType::IQ4Nl, ff).unwrap();
        let per_expert = (2 * gate[0].len() + down[0].len()) as f64;
        eprintln!(
            "[bench3711] expert bytes gate={} down={} total/expert={:.2} MB set={:.0} MB",
            gate[0].len(),
            down[0].len(),
            per_expert / 1e6,
            per_expert * ne as f64 / 1e6
        );
        let mut o1 = vec![0f32; ff];
        let mut o2 = vec![0f32; e];
        // 交互 A/B: 1 ラウンドで 3 変種を順に回し、変種ごとの最小を採る
        // (このコンテナは load が動くので、時間方向に交互にしないと比べられない)。
        let vars: [(&str, bool, usize); 3] = [("old(m1)", false, 4), ("m1 R=2", true, 2), ("m1 R=4", true, 4)];
        let mut best = [f64::MAX; 3];
        for _rep in 0..9 {
            for (vi, &(_, cpu2, rows)) in vars.iter().enumerate() {
                crate::model::pf_m1::set_cpu2_for_test(if cpu2 { Some(true) } else { Some(false) });
                crate::model::pf_m1::set_rows_for_test(Some(rows));
                let t = Instant::now();
                let mut acc = 0.0f64;
                for i in 0..ne {
                    for r0 in (0..ff).step_by(64) {
                        gemm_rows(
                            GgmlType::IQ3Xxs,
                            rb_g,
                            &gate[i],
                            n_in,
                            r0,
                            (r0 + 64).min(ff),
                            &x,
                            1,
                            o1.as_mut_ptr().wrapping_add(r0),
                            ff,
                            true,
                        );
                    }
                    for r0 in (0..e).step_by(64) {
                        gemm_rows(
                            GgmlType::IQ4Nl,
                            rb_d,
                            &down[i],
                            ff,
                            r0,
                            (r0 + 64).min(e),
                            &xd,
                            1,
                            o2.as_mut_ptr().wrapping_add(r0),
                            e,
                            true,
                        );
                    }
                    acc += o1[3] as f64 + o2[5] as f64;
                }
                std::hint::black_box(acc);
                let dt = t.elapsed().as_secs_f64() / ne as f64;
                if dt < best[vi] {
                    best[vi] = dt;
                }
            }
        }
        crate::model::pf_m1::set_cpu2_for_test(None);
        crate::model::pf_m1::set_rows_for_test(None);
        for (vi, &(name, _, _)) in vars.iter().enumerate() {
            eprintln!(
                "[bench3711] {name:>10}: {:7.3} ms/expert = {:5.2} GB/s  ({:.3}x vs old)",
                best[vi] * 1e3,
                per_expert / best[vi] / 1e9,
                best[0] / best[vi]
            );
        }
    }
}

/// `DENNO_EXP_KPROF` (P77) の検証と、Q5_1 の 5bit SIMD 展開のマイクロベンチ。
#[cfg(test)]
mod exp_kprof_tests {
    use super::*;
    use crate::model::exp_kprof as kp;

    /// `exp_kprof` の強制フラグはプロセス全体なので、触るテストは直列化する。
    fn kprof_lock() -> std::sync::MutexGuard<'static, ()> {
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn f16b(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    fn byte_at(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    /// IQ4_XS の 1 expert ぶん (`n_out * (n_in/256) * 136` バイト)。
    /// サブブロックの 6bit スケールが `(seed + ib*9) % 64` を巡回する (iq4xs_tests の
    /// fixture と同じ詰め方。こちらは exp_kprof の発火確認専用で値の契約は見ない)。
    fn iq4xs_expert(n_in: usize, n_out: usize) -> Vec<u8> {
        let nb = n_in / 256;
        let mut v = Vec::with_capacity(n_out * nb * 136);
        for r in 0..n_out {
            for b in 0..nb {
                let mut blk = vec![0u8; 136];
                blk[0..2].copy_from_slice(&f16b(0.01 + 0.001 * (b % 7) as f32));
                for ib in 0..8usize {
                    let ls = ((r * 131 + b * 17 + ib * 9) % 64) as u16;
                    let nib = (ls & 0xf) as u8;
                    let hi2 = ((ls >> 4) & 0x3) as u8;
                    if ib % 2 == 0 {
                        blk[4 + ib / 2] |= nib;
                    } else {
                        blk[4 + ib / 2] |= nib << 4;
                    }
                    let sh = u16::from_le_bytes([blk[2], blk[3]]) | ((hi2 as u16) << (2 * ib));
                    blk[2..4].copy_from_slice(&sh.to_le_bytes());
                }
                for (i, q) in blk.iter_mut().enumerate().skip(8) {
                    *q = byte_at(i, (r * 131 + b * 17) as u32 + 5);
                }
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// Q4_K の 1 expert ぶん (`n_out * (n_in/256) * 144` バイト)。
    fn q4k_expert(n_in: usize, n_out: usize) -> Vec<u8> {
        let nb = n_in / 256;
        let mut v = Vec::with_capacity(n_out * nb * 144);
        for r in 0..n_out {
            for b in 0..nb {
                let seed = (r * 131 + b * 17) as u32 + 3;
                let mut blk = [0u8; 144];
                blk[0..2].copy_from_slice(&f16b(0.01));
                blk[2..4].copy_from_slice(&f16b(0.005));
                for i in 4..144 {
                    blk[i] = byte_at(i, seed);
                }
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// Q5_1 の 1 expert ぶん (`n_out * (n_in/32) * 24` バイト)。
    fn q5_1_expert(n_in: usize, n_out: usize) -> Vec<u8> {
        let nb = n_in / 32;
        let mut v = Vec::with_capacity(n_out * nb * 24);
        for r in 0..n_out {
            for b in 0..nb {
                let seed = (r * 131 + b * 17) as u32 + 5;
                let mut blk = [0u8; 24];
                blk[0..2].copy_from_slice(&f16b(0.01));
                blk[2..4].copy_from_slice(&f16b(-0.004));
                for i in 4..24 {
                    blk[i] = byte_at(i, seed);
                }
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// prof カーネルは本体と**ビット一致**し、区間のカウンタが積まれる。
    ///
    /// ゲートが実際に prof 側へ分岐した証拠は「tick が 0 でないこと」で見る
    /// (緑 = 分岐した、ではないため)。
    #[test]
    fn prof_kernels_are_bit_identical_and_count_ticks() {
        let _g = kprof_lock();
        let (n_in, n_out) = (512usize, 64usize);
        let x: Vec<f32> = (0..n_in)
            .map(|i| ((i as f32) * 0.017).sin() + 0.1 * (i % 7) as f32)
            .collect();

        for ty in [GgmlType::Q4K, GgmlType::Q5_1] {
            let blocks = if ty == GgmlType::Q4K {
                q4k_expert(n_in, n_out)
            } else {
                q5_1_expert(n_in, n_out)
            };
            let mut plain = vec![0.0f32; n_out];
            let mut prof = vec![0.0f32; n_out];
            kp::set_for_test(false);
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut plain).expect("本体");
            kp::set_for_test(true);
            kp::set_mat(kp::GATE);
            let before = kp::mat_stats(kp::GATE);
            let ticks_before = kp::kernel_ns(kp::GATE, kp::DEQ);
            expert_gemv_any(ty, &blocks, n_in, n_out, &x, &mut prof).expect("prof");
            let after = kp::mat_stats(kp::GATE);
            let ticks_after = kp::kernel_ns(kp::GATE, kp::DEQ);
            kp::set_for_test(false);
            kp::set_mat(kp::OTHER);

            assert_eq!(
                bits(&plain),
                bits(&prof),
                "{ty:?}: prof カーネルがビット一致しない"
            );
            assert!(plain.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");
            assert!(
                after.0 > before.0,
                "{ty:?}: prof 経路の呼び出しが数えられていない"
            );
            // カウンタはプロセス全体なので、並列に走る他のテストの分が混ざりうる
            // (下限で見る)。
            assert!(
                after.1 - before.1 >= blocks.len() as u64,
                "{ty:?}: 読んだバイトが足りない ({} < {})",
                after.1 - before.1,
                blocks.len()
            );
            assert!(ticks_after > ticks_before, "{ty:?}: dequant の tick が 0");
            assert!(
                kp::kernel_ns(kp::GATE, kp::FMA) > 0.0,
                "{ty:?}: FMA の tick が 0"
            );
        }
    }

    /// レポート行は行列ごとの GB/s と区間の割合を出す (無効時は None)。
    #[test]
    fn prof_report_has_per_matrix_rows() {
        let _g = kprof_lock();
        kp::set_for_test(false);
        assert!(kp::line().is_none(), "off なのにレポートが出た");
        kp::reset();
        kp::set_for_test(true);
        let (n_in, n_out) = (256usize, 8usize);
        let blocks = q4k_expert(n_in, n_out);
        let x = vec![0.5f32; n_in];
        let mut out = vec![0.0f32; n_out];
        kp::set_mat(kp::GATE);
        kp::bump_layer();
        expert_gemv_any(GgmlType::Q4K, &blocks, n_in, n_out, &x, &mut out).expect("gemv");
        let s = kp::line().expect("on なのにレポートが無い");
        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
        assert!(s.contains("layers=1"), "{s}");
        assert!(s.contains("gate calls=1"), "{s}");
        assert!(s.contains("GB/s"), "{s}");
        assert!(s.contains("dequant"), "{s}");
        assert!(s.contains("fma"), "{s}");
        assert!(s.contains("writeback"), "{s}");
    }

    /// Q5_1 の 5bit SIMD 展開はスカラー展開と**ビット一致**する。
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q51_simd_matches_scalar_expansion() {
        if !q8_0_fused_supported() {
            return;
        }
        let (n_in, n_out) = (640usize, 256usize);
        let blocks = q5_1_expert(n_in, n_out);
        let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.031).cos()).collect();
        let mut a = vec![0.0f32; n_out];
        let mut b = vec![0.0f32; n_out];
        unsafe {
            gemv_q5_1_avx2(&blocks, n_in, n_out, &x, &mut a, false);
            gemv_q5_1_avx2(&blocks, n_in, n_out, &x, &mut b, true);
        }
        assert_eq!(bits(&a), bits(&b), "SIMD 展開がスカラー展開と一致しない");
        assert!(a.iter().any(|v| *v != 0.0), "出力が全 0");
    }

    /// P77 マイクロベンチ: Q5_1 (down 相当、2560 行 x 640 列) を 8 スレッドで回し、
    /// 5bit SIMD 展開の有無で GB/s を比べる。**同一実行内で交互に測り min を取る**
    /// (共有ホストなので 1 回測りを信じない)。
    ///
    /// 実行: `cargo test --release -p denno-engine --lib --features par -- --ignored \
    ///        --nocapture --test-threads=1 bench_q51_simd_gbs`
    #[test]
    #[cfg(target_arch = "x86_64")]
    #[ignore = "P77 マイクロベンチ (実測。通常のテストでは走らせない)"]
    fn bench_q51_simd_gbs() {
        if !q8_0_fused_supported() {
            eprintln!("[bench77] AVX2/FMA が無いので計測しない");
            return;
        }
        let (n_in, n_out) = (640usize, 2560usize);
        let row_bytes = (n_in / 32) * 24;
        let matrix = q5_1_expert(n_in, n_out);
        assert_eq!(matrix.len(), n_out * row_bytes);
        let copies = 768usize; // 768 x 1,228,800 B = 944 MB (L3 16 MB の外)
        let mut buf = Vec::with_capacity(matrix.len() * copies);
        for _ in 0..copies {
            buf.extend_from_slice(&matrix);
        }
        let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.031).cos()).collect();

        let run = |simd: bool, threads: usize| -> Vec<f32> {
            let per = copies / threads;
            let mut outs: Vec<Vec<f32>> = (0..threads).map(|_| vec![0.0f32; n_out]).collect();
            std::thread::scope(|sc| {
                for (t, o) in outs.iter_mut().enumerate() {
                    let b = &buf[t * per * row_bytes..(t + 1) * per * row_bytes];
                    let xr = &x;
                    sc.spawn(move || {
                        let om = o.as_mut_slice();
                        for c in 0..per {
                            unsafe {
                                gemv_q5_1_avx2(
                                    &b[c * row_bytes..(c + 1) * row_bytes],
                                    n_in,
                                    n_out,
                                    xr,
                                    om,
                                    simd,
                                )
                            };
                        }
                    });
                }
            });
            outs[0].clone()
        };

        // 値の一致 (同じバイト列に対して 2 経路が同じ値を出す)
        let a = run(false, 1);
        let b = run(true, 1);
        assert_eq!(bits(&a), bits(&b), "SIMD 経路がビット一致しない");

        let reps = 7usize;
        let mut ms = [[f64::INFINITY; 2]; 3];
        for threads in [8usize, 16] {
            let mut v0 = Vec::new();
            let mut v1 = Vec::new();
            for rep in 0..reps {
                for vi in 0..2 {
                    let vi = (vi + rep) % 2;
                    let t0 = std::time::Instant::now();
                    let out = run(vi == 1, threads);
                    let d = t0.elapsed().as_secs_f64() * 1e3;
                    std::hint::black_box(&out);
                    if vi == 0 {
                        v0.push(d);
                    } else {
                        v1.push(d);
                    }
                }
            }
            let mn = |v: &Vec<f64>| v.iter().cloned().fold(f64::INFINITY, f64::min);
            let gb = (buf.len() as f64 / 1e6) / 1e3;
            let (m0, m1) = (mn(&v0), mn(&v1));
            eprintln!(
                "[bench77] threads={threads} {:.0} MB x {reps} | スカラー展開 min {m0:.2} ms                  ({:.2} GB/s) | SIMD 展開 min {m1:.2} ms ({:.2} GB/s) | {:.3}x",
                buf.len() as f64 / 1e6,
                gb / (m0 / 1e3),
                gb / (m1 / 1e3),
                m0 / m1
            );
            ms[if threads == 8 { 0 } else { 1 }] = [m0, m1];
        }
        let _ = ms;
    }

    /// Q6_K の 1 expert ぶん (`n_out * (n_in/256) * 210` バイト)。
    fn q6k_expert(n_in: usize, n_out: usize) -> Vec<u8> {
        let nb = n_in / 256;
        let mut v = Vec::with_capacity(n_out * nb * 210);
        for r in 0..n_out {
            for b in 0..nb {
                let seed = (r * 131 + b * 17) as u32 + 9;
                let mut blk = vec![0u8; 210];
                for (i, q) in blk.iter_mut().enumerate() {
                    *q = byte_at(i, seed);
                }
                blk[208..210].copy_from_slice(&f16b(0.01 + 0.001 * (b % 5) as f32));
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// P93: (行列, 型) ごとの内訳 (呼び出し数 / カーネル実行先 / m 分布) が
    /// [`kp::line`] に載ること。decode の 1 タスク形 (64 行チャンク、Q6_K の
    /// gate) を 1 回通して数える。
    #[test]
    fn exp_kprof_ty_breakdown_counts_type_kernel_and_m() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        if !q4k_fused_supported() {
            eprintln!("skip exp_kprof_ty_breakdown: この CPU には AVX2/FMA が無い");
            return;
        }
        set_q6k_fast_for_test(Some(true));
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);

        // gate (Q6_K) を 64 行チャンクで 1 回 (decode の 1 タスクと同じ形)。
        let (n_in, n_out) = (2560usize, 64usize);
        let blocks = q6k_expert(n_in, n_out);
        let x: Vec<f32> = (0..n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        kp::set_mat(kp::GATE);
        let mut out = vec![0f32; n_out];
        expert_gemv_any_seq(GgmlType::Q6K, &blocks, n_in, n_out, &x, &mut out).unwrap();

        let (c, b, rows, ns) = kp::ty_stats(kp::PH_DECODE, kp::GATE, GgmlType::Q6K.id());
        assert_eq!(c, 1, "Q6_K gate の呼び出し数");
        assert_eq!(b, blocks.len() as u64, "Q6_K gate のバイト数");
        assert_eq!(rows, 64, "Q6_K gate の行数");
        assert!(ns > 0, "Q6_K gate の時間が積まれていない");
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::Q6K.id(), kp::K_Q6K),
            1,
            "Q6_K が q6k カーネルとして数えられていない"
        );
        assert_eq!(kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::Q6K.id(), kp::K_SCALAR), 0);
        // m 分布: 64 行はビン 6 (33..=64)。
        assert_eq!(kp::ty_mbin(kp::PH_DECODE, kp::GATE, GgmlType::Q6K.id(), 6), 1);
        assert_eq!(kp::ty_mbin(kp::PH_DECODE, kp::GATE, GgmlType::Q6K.id(), 5), 0);

        let line = kp::line().expect("on なのにレポートが無い");
        assert!(line.contains("Q6_K"), "型名が無い: {line}");
        assert!(line.contains("ker q6k=1"), "カーネル実行先が無い: {line}");
        assert!(line.contains("m 64:1"), "m 分布が無い: {line}");
        // task 95: decode 位相のタグと経路の粗分類。
        assert!(line.contains("d gate"), "decode 位相のタグが無い: {line}");
        assert!(line.contains("d total"), "decode 位相の合計が無い: {line}");
        assert!(line.contains("path=fused"), "経路が無い: {line}");

        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
        set_q6k_fast_for_test(None);
    }

    /// task 95: prefill (バッチ GEMM) 位相が (行列, 型) ごとに積まれること。
    ///
    /// decode 位相 ([`expert_gemv_any_seq`]) とは別スロットに出る。Q6_K には
    /// バッチ融合カーネルが無いので [`gemm_rows`] はスカラー バッチ
    /// ([`gemm_rows_scalar`]) を通る — その分岐が `path=scalar` / `ker scalar=1`
    /// として見えることまで確かめる。
    #[test]
    fn exp_kprof_prefill_phase_counts_gemm_rows() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);

        // gate (Q6_K) を m=4 トークンで 1 回 (prefill のバッチ形)。
        let (n_in, n_out, m) = (256usize, 64usize, 4usize);
        let blocks = q6k_expert(n_in, n_out);
        let xs: Vec<f32> = (0..m * n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        kp::set_mat(kp::GATE);
        let mut out = vec![0f32; m * n_out];
        gemm_rows(
            GgmlType::Q6K,
            row_bytes(GgmlType::Q6K, n_in).unwrap(),
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            out.as_mut_ptr(),
            n_out,
            true,
        );

        // prefill 位相に積まれている (呼び出し 1 / バイト = 1 expert 分 / 行 = n_out)。
        let (c, b, rows, ns) = kp::ty_stats(kp::PH_PREFILL, kp::GATE, GgmlType::Q6K.id());
        assert_eq!(c, 1, "prefill Q6_K gate の呼び出し数");
        assert_eq!(b, blocks.len() as u64, "prefill Q6_K gate のバイト数");
        assert_eq!(rows, n_out as u64, "prefill Q6_K gate の行数");
        assert!(ns > 0, "prefill Q6_K gate の時間が積まれていない");
        // Q6_K にはバッチ融合カーネルが無い -> スカラー バッチ。
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::Q6K.id(), kp::K_SCALAR),
            1,
            "prefill Q6_K が scalar として数えられていない"
        );
        // m 分布はトークン数で振る (m=4 はビン 2 = 2..=4。ビン 1 は 2 まで)。
        assert_eq!(kp::ty_mbin(kp::PH_PREFILL, kp::GATE, GgmlType::Q6K.id(), 2), 1);
        assert_eq!(kp::ty_mbin(kp::PH_PREFILL, kp::GATE, GgmlType::Q6K.id(), 1), 0);
        // decode 位相は触れていない。
        assert_eq!(
            kp::ty_stats(kp::PH_DECODE, kp::GATE, GgmlType::Q6K.id()).0,
            0,
            "prefill の記録が decode 位相に漏れている"
        );

        let line = kp::line().expect("on なのにレポートが無い");
        assert!(line.contains("p gate"), "prefill 位相のタグが無い: {line}");
        assert!(line.contains("p total"), "prefill 位相の合計が無い: {line}");
        assert!(line.contains("path=scalar"), "経路が無い: {line}");

        // VNNI 経路 (Q4_K) の記録も prefill 位相に載ること (CPU が対応するときだけ)。
        // 出力値の正しさは vnni_gemm_matches_fused_kernels_within_tolerance が見る。
        if vnni_supported() {
            kp::reset();
            let (n_in, n_out, m) = (256usize, 16usize, 5usize);
            // Q4_K の 1 expert ぶん (内容は任意。ここでは記録の通過だけを見る)。
            let rb = 144usize;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                let p = &mut blocks[r * rb..(r + 1) * rb];
                p[0..2].copy_from_slice(&f16b(0.01));
                p[2..4].copy_from_slice(&f16b(0.001));
            }
            let xs: Vec<f32> = (0..m * n_in)
                .map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0)
                .collect();
            let mut q = vec![0i8; m * n_in];
            let mut sc = vec![0f32; m * (n_in / 256)];
            let mut gs = vec![0f32; m * (n_in / 32)];
            quant_act_i8(&xs, m, n_in, 256, &mut q, &mut sc, &mut gs).unwrap();
            let act = VnniAct {
                q: &q,
                sc: &sc,
                gs: &gs,
                m,
                n_in,
                blk: 256,
                tid: &[],
            };
            let mut got = vec![0f32; m * n_out];
            let used = gemm_rows_vnni(
                GgmlType::Q4K,
                &blocks,
                n_in,
                0,
                n_out,
                &act,
                got.as_mut_ptr(),
                n_out,
            );
            assert!(used, "VNNI 経路が使われていない");
            assert_eq!(
                kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::Q4K.id(), kp::K_VNNI),
                1,
                "VNNI が prefill 位相に数えられていない"
            );
            assert_eq!(
                kp::ty_stats(kp::PH_PREFILL, kp::GATE, GgmlType::Q4K.id()).0,
                1,
                "VNNI の呼び出しが prefill 位相に積まれていない"
            );
        }

        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
    }

    /// task 97: prefill の IQ4_XS がバッチ融合カーネル (K_IQ4XS) に乗ること。
    /// `DENNO_IQ4XS_FAST=0` 相当ではスカラー バッチ (K_SCALAR) に戻る
    /// (1 行版の退避と同じゲートがバッチにも効く)。
    #[test]
    fn exp_kprof_prefill_iq4xs_fused_and_escape() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);

        // gate (IQ4_XS) を m=4 トークンで 1 回 (prefill のバッチ形)。
        let (n_in, n_out, m) = (256usize, 64usize, 4usize);
        let blocks = iq4xs_expert(n_in, n_out);
        let xs: Vec<f32> = (0..m * n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let rb = row_bytes(GgmlType::IQ4Xs, n_in).unwrap();
        let mut out = vec![0f32; m * n_out];

        // (1) 既定 (融合 on): K_IQ4XS に乗る。
        set_iq4xs_fast_for_test(Some(true));
        kp::set_mat(kp::GATE);
        gemm_rows(
            GgmlType::IQ4Xs,
            rb,
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            out.as_mut_ptr(),
            n_out,
            true,
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ4Xs.id(), kp::K_IQ4XS),
            1,
            "prefill IQ4_XS がバッチ融合カーネルとして数えられていない"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ4Xs.id(), kp::K_SCALAR),
            0,
            "融合 on なのに scalar にも数えられている"
        );
        let (c, b, rows) = {
            let (c, b, rows, _) = kp::ty_stats(kp::PH_PREFILL, kp::GATE, GgmlType::IQ4Xs.id());
            (c, b, rows)
        };
        assert_eq!(c, 1, "prefill IQ4_XS gate の呼び出し数");
        assert_eq!(b, blocks.len() as u64, "prefill IQ4_XS gate のバイト数");
        assert_eq!(rows, n_out as u64, "prefill IQ4_XS gate の行数");

        // (2) 退避 (FAST=0 相当): 同じ呼び出しが K_SCALAR に落ちる。
        set_iq4xs_fast_for_test(Some(false));
        let mut out2 = vec![0f32; m * n_out];
        gemm_rows(
            GgmlType::IQ4Xs,
            rb,
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            out2.as_mut_ptr(),
            n_out,
            true,
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ4Xs.id(), kp::K_IQ4XS),
            1,
            "退避路なのに融合カーネルが増えた"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ4Xs.id(), kp::K_SCALAR),
            1,
            "退避路が scalar として数えられていない"
        );
        // 退避路の出力は classic スカラー バッチとビット一致する。
        let mut want = vec![0f32; m * n_out];
        gemm_rows_scalar(
            GgmlType::IQ4Xs,
            rb,
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            want.as_mut_ptr(),
            n_out,
        );
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&out2),
            bits(&want),
            "退避路の出力がスカラー バッチとビット不一致"
        );

        set_iq4xs_fast_for_test(None);
        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
    }

    /// IQ3_S の 1 expert ぶん (`n_out * (n_in/256) * 110` バイト)。
    /// 全バイトが有効 (格子インデックス 0..511 すべて表に有る) なので決定的
    /// パターンをそのまま詰める。発火確認専用 (値の契約は iq3s_tests)。
    fn iq3s_expert(n_in: usize, n_out: usize) -> Vec<u8> {
        let nb = n_in / 256;
        let mut v = Vec::with_capacity(n_out * nb * 110);
        for r in 0..n_out {
            for b in 0..nb {
                let mut blk = vec![0u8; 110];
                blk[0..2].copy_from_slice(&f16b(0.01 + 0.001 * (b % 7) as f32));
                for (i, q) in blk.iter_mut().enumerate().skip(2) {
                    *q = byte_at(i, (r * 131 + b * 17) as u32 + 7);
                }
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// task 97: prefill の IQ3_S がバッチ融合カーネル (K_IQ3S) に乗ること。
    /// `DENNO_IQ3S_FAST=0` 相当ではスカラー バッチ (K_SCALAR) に戻る。
    #[test]
    fn exp_kprof_prefill_iq3s_fused_and_escape() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);

        let (n_in, n_out, m) = (256usize, 64usize, 4usize);
        let blocks = iq3s_expert(n_in, n_out);
        let xs: Vec<f32> = (0..m * n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let rb = row_bytes(GgmlType::IQ3S, n_in).unwrap();
        let mut out = vec![0f32; m * n_out];

        set_iq3s_fast_for_test(Some(true));
        kp::set_mat(kp::GATE);
        gemm_rows(
            GgmlType::IQ3S,
            rb,
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            out.as_mut_ptr(),
            n_out,
            true,
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ3S.id(), kp::K_IQ3S),
            1,
            "prefill IQ3_S がバッチ融合カーネルとして数えられていない"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ3S.id(), kp::K_SCALAR),
            0,
            "融合 on なのに scalar にも数えられている"
        );

        set_iq3s_fast_for_test(Some(false));
        let mut out2 = vec![0f32; m * n_out];
        gemm_rows(
            GgmlType::IQ3S,
            rb,
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            out2.as_mut_ptr(),
            n_out,
            true,
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ3S.id(), kp::K_IQ3S),
            1,
            "退避路なのに融合カーネルが増えた"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_PREFILL, kp::GATE, GgmlType::IQ3S.id(), kp::K_SCALAR),
            1,
            "退避路が scalar として数えられていない"
        );
        let mut want = vec![0f32; m * n_out];
        gemm_rows_scalar(
            GgmlType::IQ3S,
            rb,
            &blocks,
            n_in,
            0,
            n_out,
            &xs,
            m,
            want.as_mut_ptr(),
            n_out,
        );
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&out2),
            bits(&want),
            "退避路の出力がスカラー バッチとビット不一致"
        );

        set_iq3s_fast_for_test(None);
        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
    }

    /// task 117: decode の IQ3_S m=1 融合 ([`gemv_iq3s_avx2`]) が K_IQ3S として数え
    /// られること。flat decode 入口 ([`expert_gemv_any_rows`]) から
    /// [`expert_gemv_any_inner`] 経由で発火することまで見る (緑だけでは経路の証拠に
    /// ならないのでカウンタで見る)。`DENNO_IQ3S_FAST=0` 相当では classic スカラー
    /// (K_SCALAR) に戻り、出力は classic ([`expert_gemv_scalar`]) とビット一致する。
    #[test]
    fn exp_kprof_decode_iq3s_m1_fused_and_escape() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        if !q4k_fused_supported() {
            eprintln!(
                "skip exp_kprof_decode_iq3s_m1: この CPU には AVX2/FMA が無い (融合経路は選ばれない)"
            );
            return;
        }
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);
        kp::set_mat(kp::GATE);

        let (n_in, n_out) = (256usize, 64usize);
        let blocks = iq3s_expert(n_in, n_out);
        let x: Vec<f32> = (0..n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let mut out = vec![0f32; n_out];

        // flat decode 入口 (行範囲 = 全行。DENNO_EXPERT_FLAT_DECODE の 1 タスク形)。
        set_iq3s_fast_for_test(Some(true));
        expert_gemv_any_rows(GgmlType::IQ3S, &blocks, n_in, n_out, 0, n_out, &x, &mut out).unwrap();
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::IQ3S.id(), kp::K_IQ3S),
            1,
            "decode IQ3_S が m=1 融合カーネルとして数えられていない"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::IQ3S.id(), kp::K_SCALAR),
            0,
            "融合 on なのに scalar にも数えられている"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::IQ3S.id(), kp::K_IQ_V2),
            0,
            "IQ3_S は iq_kind に無いので v2 経路には乗らない"
        );

        // 退避路 (DENNO_IQ3S_FAST=0): classic スカラーへ戻る。
        set_iq3s_fast_for_test(Some(false));
        kp::reset();
        let mut out2 = vec![0f32; n_out];
        expert_gemv_any_rows(GgmlType::IQ3S, &blocks, n_in, n_out, 0, n_out, &x, &mut out2)
            .unwrap();
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::IQ3S.id(), kp::K_IQ3S),
            0,
            "退避路なのに融合カーネルが発火した"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::GATE, GgmlType::IQ3S.id(), kp::K_SCALAR),
            1,
            "退避路が scalar として数えられていない"
        );
        let mut want = vec![0f32; n_out];
        expert_gemv_scalar(GgmlType::IQ3S, &blocks, n_in, n_out, &x, &mut want).unwrap();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&out2),
            bits(&want),
            "退避路の出力が classic スカラーとビット不一致"
        );

        set_iq3s_fast_for_test(None);
        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
    }

    /// task 99: IQ2_S / IQ3_XXS の prefill バッチ融合 (opt-in カーネル) の発火
    /// (K_IQ2XS / K_IQ3XXS) と退避。経路自体は **既定 off** なので、env を
    /// 強制しない限り本番の経路は従来 gemv_iq のまま。このテストは両側を強制して:
    /// (a) FAST=1 で専用カーネルに乗ること、(b) FAST=0 で従来 gemv_iq 経路
    /// (v1 / v2 / z) に落ち、出力は v1 ([`gemm_iq`]) とビット一致すること
    /// (v2 / z は v1 とビット一致済み、[`gemm_iq_v2_matches_v1_bitwise`] /
    /// [`gemm_iq_z_matches_v1_bitwise`]) を見る。
    #[test]
    fn exp_kprof_prefill_iq2s_iq3xxs_fused_and_escape() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        if !q4k_fused_supported() {
            eprintln!(
                "skip exp_kprof_prefill_iq2s_iq3xxs: この CPU には AVX2/FMA が無い (融合経路は選ばれない)"
            );
            return;
        }
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);

        let (n_in, n_out, m) = (256usize, 64usize, 4usize);
        let xs: Vec<f32> = (0..m * n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        for (ty, ker, set_fast) in [
            (
                GgmlType::IQ2S,
                kp::K_IQ2XS,
                set_iq2s_fast_for_test as fn(Option<bool>),
            ),
            (
                GgmlType::IQ3Xxs,
                kp::K_IQ3XXS,
                set_iq3xxs_fast_for_test as fn(Option<bool>),
            ),
        ] {
            // mod tests の make_expert はこの mod から見えないので、byte_at で組む
            // (IQ2_S / IQ3_XXS は全バイトが有効な fixture。発火確認専用で値の契約は
            // iq2s_iq3xxs_tests が見る)。
            let blocks = {
                let nb = n_in / 256;
                let ts = ty.type_size();
                let mut v = Vec::with_capacity(n_out * nb * ts);
                for r in 0..n_out {
                    for b in 0..nb {
                        let mut blk = vec![0u8; ts];
                        blk[0..2].copy_from_slice(&f16b(0.01 + 0.001 * (b % 7) as f32));
                        for (i, q) in blk.iter_mut().enumerate().skip(2) {
                            *q = byte_at(i, (r * 131 + b * 17) as u32 + 7);
                        }
                        v.extend_from_slice(&blk);
                    }
                }
                v
            };
            let rb = row_bytes(ty, n_in).unwrap();
            let gi_family = |ty: GgmlType| -> u64 {
                let id = ty.id();
                kp::ty_kernel(kp::PH_PREFILL, kp::GATE, id, kp::K_GIQ_Z)
                    + kp::ty_kernel(kp::PH_PREFILL, kp::GATE, id, kp::K_IQ_V2)
                    + kp::ty_kernel(kp::PH_PREFILL, kp::GATE, id, kp::K_GIQ_V1)
            };

            // (1) 既定 (融合 on): 専用カーネルに乗り、scalar / gemv_iq 系には乗らない。
            set_fast(Some(true));
            kp::set_mat(kp::GATE);
            let mut out = vec![0f32; m * n_out];
            gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &xs, m, out.as_mut_ptr(), n_out, true);
            assert_eq!(
                kp::ty_kernel(kp::PH_PREFILL, kp::GATE, ty.id(), ker),
                1,
                "{ty:?}: prefill がバッチ融合カーネルとして数えられていない"
            );
            assert_eq!(
                gi_family(ty),
                0,
                "{ty:?}: 融合 on なのに従来 gemv_iq 系にも数えられている"
            );
            assert_eq!(
                kp::ty_kernel(kp::PH_PREFILL, kp::GATE, ty.id(), kp::K_SCALAR),
                0,
                "{ty:?}: 融合 on なのに scalar にも数えられている"
            );
            assert!(out.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");

            // (2) 退避 (FAST=0 相当): 同じ呼び出しが従来 gemv_iq 経路に落ち、
            //     出力は v1 とビット一致。
            //     task 3711: m<=8 の専用カーネル (既定 on) はこの判定より前に
            //     入るので、この節だけ切って退避路そのものを見る。
            crate::model::pf_m1::set_cpu2_for_test(Some(false));
            set_fast(Some(false));
            kp::reset();
            let mut out2 = vec![0f32; m * n_out];
            gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &xs, m, out2.as_mut_ptr(), n_out, true);
            assert_eq!(
                kp::ty_kernel(kp::PH_PREFILL, kp::GATE, ty.id(), ker),
                0,
                "{ty:?}: 退避路なのに専用カーネルが発火した"
            );
            assert!(
                gi_family(ty) >= 1,
                "{ty:?}: 退避路が従来 gemv_iq 経路に落ちていない"
            );
            let mut want = vec![0f32; m * n_out];
            // SAFETY: 形状は check_gemm_args と同じ条件、AVX2/FMA は冒頭で確認済み。
            unsafe {
                match ty {
                    GgmlType::IQ2S => {
                        gemm_iq::<2>(&blocks, n_in, 0, n_out, &xs, m, want.as_mut_ptr(), n_out)
                    }
                    _ => {
                        gemm_iq::<3>(&blocks, n_in, 0, n_out, &xs, m, want.as_mut_ptr(), n_out)
                    }
                }
            }
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&out2),
                bits(&want),
                "{ty:?}: 退避路の出力が従来 gemm_iq (v1) とビット不一致"
            );

            crate::model::pf_m1::set_cpu2_for_test(None);
            set_fast(None);
        }
        kp::set_for_test(false);
        kp::set_mat(kp::OTHER);
        kp::reset();
    }

    /// task 95: Q2_0 融合 GEMV ([`gemv_q2_0_avx2`]) の検証。
    ///
    /// 契約は P89 (IQ4_XS) と同じ立て方:
    /// (1) dequant は kquant 参照 (classic = dequant + `dot_seq`) と **to_bits 一致**
    ///     (one-hot x で 1 要素ずつ見る。one-hot の内積は `w * 1.0` なので値がそのまま出る)。
    /// (2) 内積は classic と相対 1e-4 以内で、f64 真値との誤差は classic 以下。
    /// (3) 発火は exp_kprof の K_Q2_0 bump で数える。`DENNO_Q2_0_FAST=0` 相当では
    ///     K_SCALAR に落ちること (退避路が実際に効くこと) も確認する。
    #[test]
    fn q2_0_fused_gemv_dequant_bits_and_accuracy() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        if !q4k_fused_supported() {
            eprintln!("skip q2_0_fused_gemv: この CPU には AVX2/FMA が無い");
            return;
        }
        set_q2_0_fast_for_test(Some(true));

        // Q2_0 の 1 expert ぶん (1 ブロック 18 バイト = 64 要素)。
        // ブロック index と行で d とコードをずらす (全ブロック同一だと
        // 出力が潰れて生死が見えない)。
        let q2_blocks = |n_in: usize, n_out: usize| -> Vec<u8> {
            let nb = n_in / 64;
            let mut v = Vec::with_capacity(n_out * nb * 18);
            for r in 0..n_out {
                for b in 0..nb {
                    let mut blk = vec![0u8; 18];
                    blk[0..2].copy_from_slice(&f16b(0.01 + 0.003 * ((r + b) % 7) as f32));
                    for i in 0..16usize {
                        blk[2 + i] = byte_at(i, (r * 131 + b * 17) as u32 + 9);
                    }
                    v.extend_from_slice(&blk);
                }
            }
            v
        };
        // f64 の参照 dequant (kquant の dequant_block Q2_0 分岐と同じ式)。
        let q2_row_f64 = |bytes: &[u8], k: usize| -> Vec<f64> {
            let nb = k / 64;
            let mut w = vec![0f64; k];
            for b in 0..nb {
                let blk = &bytes[b * 18..(b + 1) * 18];
                let d =
                    half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32() as f64;
                for j in 0..64usize {
                    let q = ((blk[2 + j / 4] >> ((j % 4) * 2)) & 0x03) as i64;
                    w[b * 64 + j] = (q - 1) as f64 * d;
                }
            }
            w
        };

        // (1) dequant の to_bits 一致 (one-hot)。1 ブロック形は全 64 要素、
        //     down 形 (n_in=640) は両端と中間の 9 点。
        for (name, k, n, probes) in [
            (
                "1 ブロック",
                64usize,
                96usize,
                (0..64usize).collect::<Vec<usize>>(),
            ),
            (
                "down 形",
                640usize,
                128usize,
                vec![0, 1, 63, 64, 127, 255, 320, 511, 639],
            ),
        ] {
            let blocks = q2_blocks(k, n);
            let mut ref_out = vec![0f32; n];
            let mut got = vec![0f32; n];
            for i in probes {
                let mut x = vec![0f32; k];
                x[i] = 1.0;
                expert_gemv_scalar(GgmlType::Q2_0, &blocks, k, n, &x, &mut ref_out).unwrap();
                expert_gemv(GgmlType::Q2_0, &blocks, k, n, &x, &mut got).unwrap();
                for r in 0..n {
                    let (kv, rw) = (got[r].to_bits(), ref_out[r].to_bits());
                    assert!(
                        kv == rw || (got[r] == 0.0 && ref_out[r] == 0.0),
                        "{name} i={i} row {r}: 融合 {} ({kv:#x}) が classic {} ({rw:#x}) と不一致",
                        got[r],
                        ref_out[r]
                    );
                }
            }
            assert!(
                ref_out.iter().any(|v| *v != 0.0),
                "{name}: 参照が全 0 (fixture が壊れた)"
            );
        }

        // (2) classic との相対誤差と f64 真値。
        for (name, k, n) in [
            ("down 形", 640usize, 2560usize),
            ("1 ブロック", 64usize, 1024usize),
            ("奇数行", 640usize, 321usize),
            ("門番未満 (63 行)", 640usize, 63usize),
        ] {
            let blocks = q2_blocks(k, n);
            let x: Vec<f32> = (0..k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                .collect();
            let mut a = vec![0f32; n];
            let mut b = vec![0f32; n];
            expert_gemv_scalar(GgmlType::Q2_0, &blocks, k, n, &x, &mut a).unwrap();
            expert_gemv(GgmlType::Q2_0, &blocks, k, n, &x, &mut b).unwrap();
            assert!(
                b.iter().any(|v| *v != 0.0),
                "{name}: 出力が全 0 (経路の生死が分からない)"
            );
            let rb = row_bytes(GgmlType::Q2_0, k).unwrap();
            for r in 0..n {
                let w = q2_row_f64(&blocks[r * rb..(r + 1) * rb], k);
                let truth: f32 = w
                    .iter()
                    .zip(x.iter())
                    .map(|(wv, xv)| wv * *xv as f64)
                    .sum::<f64>() as f32;
                let scale = truth.abs().max(1e-3);
                let rel_fa = (b[r] - truth).abs() / scale;
                let rel_fc = (a[r] - b[r]).abs() / scale;
                assert!(
                    rel_fc < 1e-4,
                    "{name} row {r}: 融合 {} が classic {} から相対 {rel_fc} 外れた",
                    b[r],
                    a[r]
                );
                assert!(
                    rel_fa < 1e-4,
                    "{name} row {r}: 融合 {} の f64 真値 {} に対する相対誤差 {rel_fa}",
                    b[r],
                    truth
                );
            }
        }

        // (3) 発火 (exp_kprof の K_Q2_0) と退避路 (FAST=0 で K_SCALAR へ)。
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);
        let (k, n) = (640usize, 64usize);
        let blocks = q2_blocks(k, n);
        let x: Vec<f32> = (0..k).map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0).collect();
        let mut out = vec![0f32; n];
        expert_gemv(GgmlType::Q2_0, &blocks, k, n, &x, &mut out).unwrap();
        assert!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::Q2_0.id(), kp::K_Q2_0) >= 1,
            "Q2_0 が融合カーネルとして数えられていない"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::Q2_0.id(), kp::K_SCALAR),
            0
        );
        kp::reset();
        set_q2_0_fast_for_test(Some(false));
        expert_gemv(GgmlType::Q2_0, &blocks, k, n, &x, &mut out).unwrap();
        // 退避路はスカラーではなく従来の gemm_iq (v2) カーネル (IQ4_XS と同じ立て方)。
        assert!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::Q2_0.id(), kp::K_IQ_V2) >= 1,
            "退避路 (FAST=0) が従来の gemv_iq に落ちていない"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::Q2_0.id(), kp::K_Q2_0),
            0,
            "FAST=0 なのに融合カーネルが発火した"
        );
        set_q2_0_fast_for_test(None);
        kp::set_for_test(false);
        kp::reset();
    }

    /// task 95 マイクロベンチ: Q2_0 の融合 GEMV と従来の gemv_iq (v2) を
    /// down 実形 (n_in=640 / n_out=2560、1 expert) で比べる。1 スレッド、
    /// 重みは L2 に載る大きさ (512 KB)。
    ///
    /// 実行: `cargo test --release -p denno-engine --lib \
    ///        -- --ignored --nocapture --test-threads=1 bench_q2_0_gemv`
    #[test]
    #[ignore = "task 95 マイクロベンチ (実測。通常のテストでは走らせない)"]
    fn bench_q2_0_gemv_fused_vs_v2() {
        if !q4k_fused_supported() {
            eprintln!("[bench95] AVX2/FMA が無いので計測しない");
            return;
        }
        let _g = kprof_lock();
        let _m = moe_test_lock();
        let (n_in, n_out) = (640usize, 2560usize);
        let nb = n_in / 64;
        let rb = nb * 18;
        let mut blocks = vec![0u8; rb * n_out];
        for r in 0..n_out {
            for b in 0..nb {
                let blk = &mut blocks[r * rb + b * 18..r * rb + (b + 1) * 18];
                blk[0..2].copy_from_slice(&f16b(0.01 + 0.003 * ((r + b) % 7) as f32));
                for i in 0..16usize {
                    blk[2 + i] = byte_at(i, (r * 131 + b * 17) as u32 + 9);
                }
            }
        }
        let x: Vec<f32> = (0..n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let gb = blocks.len() as f64 / 1e9;
        let mut out = vec![0f32; n_out];
        let mut best = [f64::INFINITY; 2];
        #[allow(unused_variables)]
        for rep in 0..12 {
            for vi in 0..2usize {
                set_q2_0_fast_for_test(Some(vi == 0));
                let t0 = std::time::Instant::now();
                expert_gemv(GgmlType::Q2_0, &blocks, n_in, n_out, &x, &mut out).unwrap();
                let dt = t0.elapsed().as_secs_f64();
                std::hint::black_box(&out);
                best[vi] = best[vi].min(dt);
            }
        }
        set_q2_0_fast_for_test(None);
        eprintln!(
            "[bench95] Q2_0 {n_in}x{n_out} 1T | 融合 {:8.1} us {:6.2} GB/s | v2 {:8.1} us {:6.2} GB/s | {:.3}x",
            best[0] * 1e6,
            gb / best[0],
            best[1] * 1e6,
            gb / best[1],
            best[1] / best[0]
        );
    }

    /// task 98: IQ4_NL 融合 GEMV の検証 (dispatch は zmm 版。AVX2 版は cfg(test) の
    /// カーネルを直参照して検証する)。
    ///
    /// 契約は task 95 (Q2_0) と同じ立て方:
    /// (1) dequant は kquant 参照 (classic = dequant + `dot_seq`) と **to_bits 一致**
    ///     (one-hot x で 1 要素ずつ見る。one-hot の内積は `w * 1.0` なので値がそのまま出る)。
    /// (2) 内積は classic と非ビット一致 (FMA 累積) だが、classic との相対差は 2e-4 以内、
    ///     f64 真値との誤差は 1.5e-4 以内。IQ4_NL は重みの桁が Q2_0 より広い (表値 -8..12 に対し
    ///     Q2_0 は -1..2) ため classic 側の誤差も大きく、caps はこの fixture の実測に合わせる
    ///     (down 形 640x2560 の実測: AVX-512 版の真値誤差 max 1.13e-4、classic 同 1.41e-4、
    ///     融合-classic 差 max 1.76e-4。融合は row 単位では classic を超える行が
    ///     あるが、最大誤差は classic を下回る = FMA で積の丸めが無い分、全体では精度が良い)。
    /// (3) 発火は exp_kprof の K_IQ4NL_M1 bump で数える (AVX-512F がある環境)。
    ///     AVX-512F が無い環境では融合を使わず v2 に留まること (AVX2 版は 2026-11-01
    ///     実測 0.925-0.945x で悪化したため dispatch から外れ task 101 で削除) と、
    ///     `DENNO_IQ4NL_M1=0` 相当で従来の gemv_iq (v2) に落ちること (退避路が実際に
    ///     効くこと) も確認する。
    #[test]
    fn iq4nl_m1_fused_gemv_dequant_bits_and_accuracy() {
        let _g = kprof_lock();
        let _m = moe_test_lock();
        if !q4k_fused_supported() {
            eprintln!("skip iq4nl_m1_fused_gemv: この CPU には AVX2/FMA が無い");
            return;
        }
        set_iq4nl_m1_for_test(Some(true));

        // IQ4_NL の 1 expert ぶん (1 ブロック 18 バイト = 32 要素)。
        // ブロック index と行で d とコードをずらす (全ブロック同一だと
        // 出力が潰れて生死が見えない)。
        let nl_blocks = |n_in: usize, n_out: usize| -> Vec<u8> {
            let nb = n_in / 32;
            let mut v = Vec::with_capacity(n_out * nb * 18);
            for r in 0..n_out {
                for b in 0..nb {
                    let mut blk = vec![0u8; 18];
                    blk[0..2].copy_from_slice(&f16b(0.01 + 0.003 * ((r + b) % 7) as f32));
                    for i in 0..16usize {
                        blk[2 + i] = byte_at(i, (r * 131 + b * 17) as u32 + 9);
                    }
                    v.extend_from_slice(&blk);
                }
            }
            v
        };
        // f64 の参照 dequant (kquant の dequant_block IQ4_NL 分岐と同じ式)。
        let nl_row_f64 = |bytes: &[u8], k: usize| -> Vec<f64> {
            let kv = crate::kquant::kvalues_iq4nl();
            let nb = k / 32;
            let mut w = vec![0f64; k];
            for b in 0..nb {
                let blk = &bytes[b * 18..(b + 1) * 18];
                let d =
                    half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32() as f64;
                for j in 0..16usize {
                    // 低ニブルが要素 j、高ニブルが要素 j + 16。
                    w[b * 32 + j] = d * kv[(blk[2 + j] & 0xf) as usize] as f64;
                    w[b * 32 + j + 16] = d * kv[(blk[2 + j] >> 4) as usize] as f64;
                }
            }
            w
        };

        // (1) dequant の to_bits 一致 (one-hot)。1 ブロック形は全 32 要素、
        //     down 形 (n_in=640) は両端と中間の 11 点。expert_gemv の経路
        //     (この CPU では AVX-512 版) を見る。
        for (name, k, n, probes) in [
            (
                "1 ブロック",
                32usize,
                96usize,
                (0..32usize).collect::<Vec<usize>>(),
            ),
            (
                "down 形",
                640usize,
                128usize,
                vec![0, 1, 15, 16, 31, 32, 127, 255, 320, 511, 639],
            ),
        ] {
            let blocks = nl_blocks(k, n);
            let mut ref_out = vec![0f32; n];
            let mut got = vec![0f32; n];
            for i in probes {
                let mut x = vec![0f32; k];
                x[i] = 1.0;
                expert_gemv_scalar(GgmlType::IQ4Nl, &blocks, k, n, &x, &mut ref_out).unwrap();
                expert_gemv(GgmlType::IQ4Nl, &blocks, k, n, &x, &mut got).unwrap();
                for (label, outs) in [("経路", &got)] {
                    for r in 0..n {
                        let (kv, rw) = (outs[r].to_bits(), ref_out[r].to_bits());
                        assert!(
                            kv == rw || (outs[r] == 0.0 && ref_out[r] == 0.0),
                            "{name}/{label} i={i} row {r}: 融合 {} ({kv:#x}) が classic {} ({rw:#x}) と不一致",
                            outs[r],
                            ref_out[r]
                        );
                    }
                }
            }
            assert!(
                ref_out.iter().any(|v| *v != 0.0),
                "{name}: 参照が全 0 (fixture が壊れた)"
            );
        }

        // (2) classic との相対誤差と f64 真値 (経路のカーネルと AVX2 版の両方)。
        for (name, k, n) in [
            ("down 形", 640usize, 2560usize),
            ("1 ブロック", 32usize, 1024usize),
            ("奇数行", 640usize, 321usize),
            ("門番未満 (63 行)", 640usize, 63usize),
        ] {
            let blocks = nl_blocks(k, n);
            let x: Vec<f32> = (0..k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                .collect();
            let mut a = vec![0f32; n];
            let mut b = vec![0f32; n];
            expert_gemv_scalar(GgmlType::IQ4Nl, &blocks, k, n, &x, &mut a).unwrap();
            expert_gemv(GgmlType::IQ4Nl, &blocks, k, n, &x, &mut b).unwrap();
            assert!(
                b.iter().any(|v| *v != 0.0),
                "{name}: 出力が全 0 (経路の生死が分からない)"
            );
            let rb = row_bytes(GgmlType::IQ4Nl, k).unwrap();
            for r in 0..n {
                let w = nl_row_f64(&blocks[r * rb..(r + 1) * rb], k);
                let truth: f32 = w
                    .iter()
                    .zip(x.iter())
                    .map(|(wv, xv)| wv * *xv as f64)
                    .sum::<f64>() as f32;
                let scale = truth.abs().max(1e-3);
                for (label, v) in [("経路", b[r])] {
                    let rel_fa = (v - truth).abs() / scale;
                    let rel_fc = (a[r] - v).abs() / scale;
                    assert!(
                        rel_fc < 2e-4,
                        "{name}/{label} row {r}: 融合 {} が classic {} から相対 {rel_fc} 外れた",
                        v,
                        a[r]
                    );
                    assert!(
                        rel_fa < 1.5e-4,
                        "{name}/{label} row {r}: 融合 {} の f64 真値 {} に対する相対誤差 {rel_fa}",
                        v,
                        truth
                    );
                }
            }
        }

        // (3) 発火 (exp_kprof の K_IQ4NL_M1) と退避路 (M1=0 で gemv_iq v2 へ)。
        kp::set_for_test(false);
        kp::reset();
        kp::set_for_test(true);
        let (k, n) = (640usize, 64usize);
        let blocks = nl_blocks(k, n);
        let x: Vec<f32> = (0..k).map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0).collect();
        let mut out = vec![0f32; n];
        expert_gemv(GgmlType::IQ4Nl, &blocks, k, n, &x, &mut out).unwrap();
        if iq4nl_m1_zmm_ok() {
            assert!(
                kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_IQ4NL_M1) >= 1,
                "IQ4_NL が融合カーネルとして数えられていない"
            );
            assert_eq!(
                kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_IQ_V2),
                0,
                "AVX-512F があるのに融合ではなく v2 で計算した"
            );
        } else {
            // AVX-512F 無しの環境は融合を使わない (AVX2 版は実測 0.925-0.945x で
            // 悪化のため dispatch から外れ task 101 で削除)。v2 に留まることを確認する。
            assert!(
                kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_IQ_V2) >= 1,
                "AVX-512F 無しで v2 に落ちていない"
            );
            assert_eq!(
                kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_IQ4NL_M1),
                0,
                "AVX-512F 無しで融合カーネルが発火した"
            );
        }
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_SCALAR),
            0
        );
        kp::reset();
        set_iq4nl_m1_for_test(Some(false));
        expert_gemv(GgmlType::IQ4Nl, &blocks, k, n, &x, &mut out).unwrap();
        // 退避路は従来の gemm_iq (v2) カーネル (Q2_0 と同じ立て方)。
        assert!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_IQ_V2) >= 1,
            "退避路 (M1=0) が従来の gemv_iq に落ちていない"
        );
        assert_eq!(
            kp::ty_kernel(kp::PH_DECODE, kp::OTHER, GgmlType::IQ4Nl.id(), kp::K_IQ4NL_M1),
            0,
            "M1=0 なのに融合カーネルが発火した"
        );
        set_iq4nl_m1_for_test(None);
        kp::set_for_test(false);
        kp::reset();
    }

    /// task 98 マイクロベンチ: IQ4_NL の融合 GEMV と従来の gemv_iq (v2) を
    /// down 実形 (n_in=640 / n_out=2560、1 expert) と gate 形 (n_in=2560 / n_out=640)
    /// で比べる。1T / 8T はローカル rayon プールで固定 (グローバル プールは触らない)。
    /// 重みは L2 に載る大きさ (down 形 1 expert 360 KB / gate 形 1.44 MB)。
    ///
    /// 実行: `cargo test --release -p denno-engine --lib \
    ///        -- --ignored --nocapture --test-threads=1 bench_iq4nl_gemv`
    #[test]
    #[ignore = "task 98 マイクロベンチ (実測。通常のテストでは走らせない)"]
    fn bench_iq4nl_gemv_fused_vs_v2() {
        if !q4k_fused_supported() {
            eprintln!("[bench98] AVX2/FMA が無いので計測しない");
            return;
        }
        if !iq4nl_m1_zmm_ok() {
            // AVX-512F 無しでは融合 dispatch が無効 (v2 に退避) のため比較にならない。
            eprintln!("[bench98] AVX-512F 無し: 融合 dispatch が無効なので計測しない");
            return;
        }
        let _g = kprof_lock();
        let _m = moe_test_lock();
        for (n_in, n_out) in [(640usize, 2560usize), (2560usize, 640usize)] {
            let nb = n_in / 32;
            let rb = nb * 18;
            let mut blocks = vec![0u8; rb * n_out];
            for r in 0..n_out {
                for b in 0..nb {
                    let blk = &mut blocks[r * rb + b * 18..r * rb + (b + 1) * 18];
                    blk[0..2].copy_from_slice(&f16b(0.01 + 0.003 * ((r + b) % 7) as f32));
                    for i in 0..16usize {
                        blk[2 + i] = byte_at(i, (r * 131 + b * 17) as u32 + 9);
                    }
                }
            }
            let x: Vec<f32> = (0..n_in)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                .collect();
            let gb = blocks.len() as f64 / 1e9;
            let mut out = vec![0f32; n_out];
            for nt in [1usize, 8usize] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(nt)
                    .build()
                    .unwrap();
                let mut best = [f64::INFINITY; 2];
                #[allow(unused_variables)]
                for rep in 0..12 {
                    for vi in 0..2usize {
                        set_iq4nl_m1_for_test(Some(vi == 0));
                        let t0 = std::time::Instant::now();
                        pool.install(|| {
                            expert_gemv(GgmlType::IQ4Nl, &blocks, n_in, n_out, &x, &mut out)
                                .unwrap()
                        });
                        let dt = t0.elapsed().as_secs_f64();
                        std::hint::black_box(&out);
                        best[vi] = best[vi].min(dt);
                    }
                }
                set_iq4nl_m1_for_test(None);
                eprintln!(
                    "[bench98] IQ4_NL {n_in}x{n_out} {nt}T | 融合 {:8.1} us {:6.2} GB/s | v2 {:8.1} us {:6.2} GB/s | {:.3}x",
                    best[0] * 1e6,
                    gb / best[0],
                    best[1] * 1e6,
                    gb / best[1],
                    best[1] / best[0]
                );
            }
        }
    }
}

/// P80: IQ 系 GEMV の副ブロック一括版 (v3) の検証とマイクロベンチ。
#[cfg(test)]
mod iq_kernel_tests {
    use super::*;

    fn f16b(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    fn byte_at(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    /// IQ 系 4 型の合成ブロック列 (`n_out * (n_in / blck) * type_size`)。
    fn iq_expert(ty: GgmlType, n_in: usize, n_out: usize) -> Vec<u8> {
        let ts = ty.type_size();
        let nb = n_in / ty.blck_size();
        let mut v = Vec::with_capacity(n_out * nb * ts);
        for r in 0..n_out {
            for b in 0..nb {
                let seed = (r * 131 + b * 17) as u32 + 11;
                let mut blk = vec![0u8; ts];
                blk[0..2].copy_from_slice(&f16b(0.011 + 0.0001 * (b % 13) as f32));
                for (i, q) in blk.iter_mut().enumerate().skip(2) {
                    *q = byte_at(i, seed);
                }
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// 型ごとに `iq_vec8` の `KIND` を決めて実装を選ぶ。
    unsafe fn run_kind<const KIND: u8>(
        variant: usize,
        blocks: &[u8],
        n_in: usize,
        n_out: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        match variant {
            0 => gemv_iq::<KIND>(blocks, n_in, n_out, x, out),
            1 => gemv_iq_ib::<KIND>(blocks, n_in, n_out, x, out),
            _ => gemv_iq_dispatch::<KIND>(blocks, n_in, n_out, x, out),
        }
    }

    /// ベンチ・テストで回す実装の名前 (添字が `run_kind` の `variant`)。
    const VARIANT_NAMES: [&str; 3] = ["v2 1row", "v3 ib", "dispatch"];

    unsafe fn run_kernel(
        ty: GgmlType,
        variant: usize,
        blocks: &[u8],
        n_in: usize,
        n_out: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        match iq_kind(ty).expect("IQ 系の型") {
            0 => run_kind::<0>(variant, blocks, n_in, n_out, x, out),
            1 => run_kind::<1>(variant, blocks, n_in, n_out, x, out),
            2 => run_kind::<2>(variant, blocks, n_in, n_out, x, out),
            _ => run_kind::<3>(variant, blocks, n_in, n_out, x, out),
        }
    }

    /// 副ブロック一括版 (v3) は 1 グループ版 (v2) と**ビット一致**する。
    ///
    /// 1 行あたりの累積順 (`h` 昇順・偶奇 2 本・横加算の順序) を変えていないので、
    /// 32 要素ずつまとめて作っても値は変わらない。n_out が偶数/奇数 (端数行) の両方を見る。
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn iq_ib_kernel_matches_single_row_bitwise() {
        if !q4k_fused_supported() {
            return;
        }
        let n_in = 512usize;
        let mut seed = 0x5eed_1234_9abc_def1u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        for ty in [
            GgmlType::IQ4Nl,
            GgmlType::Q2_0,
            GgmlType::IQ2S,
            GgmlType::IQ3Xxs,
        ] {
            for n_out in [1usize, 7, 16] {
                let blocks = iq_expert(ty, n_in, n_out);
                let x: Vec<f32> = (0..n_in).map(|_| rnd()).collect();
                let mut outs: Vec<Vec<f32>> = (0..VARIANT_NAMES.len())
                    .map(|_| vec![0f32; n_out])
                    .collect();
                for (variant, o) in outs.iter_mut().enumerate() {
                    unsafe { run_kernel(ty, variant, &blocks, n_in, n_out, &x, o) };
                }
                assert!(
                    outs[0].iter().any(|v| *v != 0.0),
                    "{ty:?} n_out={n_out}: 出力が全 0 (入力を作り直すこと)"
                );
                for variant in 1..VARIANT_NAMES.len() {
                    let same: Vec<u32> = outs[0].iter().map(|f| f.to_bits()).collect();
                    let got: Vec<u32> = outs[variant].iter().map(|f| f.to_bits()).collect();
                    assert_eq!(
                        same, got,
                        "{ty:?} n_out={n_out} ({}): v2 とビット一致しない ({:?} vs {:?})",
                        VARIANT_NAMES[variant], outs[0], outs[variant]
                    );
                }
            }
        }
    }

    /// `DENNO_IQ_KERNEL` の分岐が**両方**実際に通ること。
    /// (緑 = 分岐した証拠、ではないので、v3 側は発火カウンタで見る)
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn iq_kernel_gate_selects_both_paths() {
        if !q4k_fused_supported() {
            return;
        }
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = L.lock().unwrap_or_else(|e| e.into_inner());
        let (n_in, n_out) = (256usize, 4usize);
        let blocks = iq_expert(GgmlType::IQ2S, n_in, n_out);
        let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.11).sin()).collect();

        let mut v2 = vec![0f32; n_out];
        unsafe { gemv_iq::<2>(&blocks, n_in, n_out, &x, &mut v2) };

        // v2 固定: ゲートが v3 に入らないこと (カウンタが動かない)
        let before = IQ_V3_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        set_iq_kernel_for_test(Some(false));
        let mut got2 = vec![0f32; n_out];
        unsafe { gemv_iq_dispatch::<2>(&blocks, n_in, n_out, &x, &mut got2) };
        let after_v2 = IQ_V3_CALLS.load(std::sync::atomic::Ordering::Relaxed);

        // v3 固定: ゲートが v3 に入ること
        set_iq_kernel_for_test(Some(true));
        let mut got3 = vec![0f32; n_out];
        unsafe { gemv_iq_dispatch::<2>(&blocks, n_in, n_out, &x, &mut got3) };
        let after_v3 = IQ_V3_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        set_iq_kernel_for_test(None);

        assert_eq!(
            before, after_v2,
            "DENNO_IQ_KERNEL=v2 なのに v3 カーネルが動いた"
        );
        assert!(
            after_v3 > after_v2,
            "DENNO_IQ_KERNEL=v3 なのに v3 カーネルが動いていない"
        );
        let b = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(b(&v2), b(&got2), "v2 固定の出力が v2 と違う");
        assert_eq!(b(&v2), b(&got3), "v3 固定の出力が v2 と違う");
    }

    /// P80 マイクロベンチ。v2 (8 要素ずつ) と v3 (32 要素ずつ) を**同一実行内で交互**に
    /// 回し、最小値を取る (共有ホストなので 1 回測りは信じない)。
    ///
    /// - (A) 1 スレッド: 1 行あたりの ns と GB/s (重みは L2 に載る = 計算律速)。
    /// - (B) `RAYON_NUM_THREADS` スレッド + L3 を越える作業集合: 実機と同じ行分割
    ///   (`for_each_row_chunk`) を通した実効 GB/s。
    ///
    /// 実行: `RAYON_NUM_THREADS=8 cargo test --release -p denno-engine --lib \
    ///        -- --ignored --nocapture --test-threads=1 bench_iq_gemv_ns_per_row`
    #[test]
    #[cfg(target_arch = "x86_64")]
    #[ignore = "P80 マイクロベンチ (実測。通常のテストでは走らせない)"]
    fn bench_iq_gemv_ns_per_row() {
        if !q4k_fused_supported() {
            eprintln!("[bench80] AVX2/FMA が無いので計測しない");
            return;
        }
        let (n_in, n_out) = (2560usize, 640usize);
        let x: Vec<f32> = (0..n_in)
            .map(|i| ((i as f32) * 0.017).sin() + 0.05 * ((i % 11) as f32))
            .collect();
        let names = VARIANT_NAMES;
        const NV: usize = 2; // dispatch は (B) でだけ見る

        // ---- (A) 1 スレッド
        eprintln!("[bench80] --- 1 スレッド (重み L2 常駐) ---");
        for ty in [GgmlType::IQ2S, GgmlType::IQ3Xxs] {
            let blocks = iq_expert(ty, n_in, n_out);
            let gb = blocks.len() as f64 / 1e9;
            let mut out = vec![0f32; n_out];
            let mut best = [f64::INFINITY; NV];
            for rep in 0..9 {
                for vi in 0..NV {
                    let vi = (vi + rep) % NV;
                    let t0 = std::time::Instant::now();
                    unsafe { run_kernel(ty, vi, &blocks, n_in, n_out, &x, &mut out) };
                    let d = t0.elapsed().as_secs_f64();
                    std::hint::black_box(&out);
                    best[vi] = best[vi].min(d);
                }
            }
            for (vi, name) in names.iter().enumerate().take(NV) {
                eprintln!(
                    "[bench80] {ty:?} {name:8}: {:8.1} us/行列 {:7.1} ns/行 {:6.2} GB/s {:5.3}x",
                    best[vi] * 1e6,
                    best[vi] * 1e9 / n_out as f64,
                    gb / best[vi],
                    best[0] / best[vi]
                );
            }
        }

        // ---- ダウン形 (n_in=640, n_out=2560) の比較対照
        {
            let (di, do_) = (640usize, 2560usize);
            let xd: Vec<f32> = (0..di).map(|i| ((i as f32) * 0.013).cos()).collect();
            for ty in [GgmlType::IQ4Nl, GgmlType::Q2_0] {
                let blocks = iq_expert(ty, di, do_);
                let gb = blocks.len() as f64 / 1e9;
                let mut out = vec![0f32; do_];
                let mut best = [f64::INFINITY; NV];
                for rep in 0..9 {
                    for vi in 0..NV {
                        let vi = (vi + rep) % NV;
                        let t0 = std::time::Instant::now();
                        unsafe { run_kernel(ty, vi, &blocks, di, do_, &xd, &mut out) };
                        let d = t0.elapsed().as_secs_f64();
                        std::hint::black_box(&out);
                        best[vi] = best[vi].min(d);
                    }
                }
                for (vi, name) in names.iter().enumerate().take(NV) {
                    eprintln!(
                        "[bench80] {ty:?} {name:8}: {:8.1} us/行列 {:6.1} ns/行 {:6.2} GB/s {:5.3}x",
                        best[vi] * 1e6,
                        best[vi] * 1e9 / do_ as f64,
                        gb / best[vi],
                        best[0] / best[vi]
                    );
                }
            }
        }

        // ---- (B) 実機と同じ行分割 + L3 を越える作業集合
        let threads = rayon::current_num_threads();
        eprintln!("[bench80] --- {threads} スレッド (expert 64 本 = L3 超過) ---");
        for ty in [GgmlType::IQ2S, GgmlType::IQ3Xxs] {
            let blocks = iq_expert(ty, n_in, n_out);
            let per = blocks.len();
            let nexp = 64usize;
            let mut big = Vec::with_capacity(per * nexp);
            for _ in 0..nexp {
                big.extend_from_slice(&blocks);
            }
            let mut best = [f64::INFINITY; 2];
            for rep in 0..7 {
                for vi in 0..2 {
                    let vi = (vi + rep) % 2;
                    set_iq_kernel_for_test(Some(vi == 1));
                    let mut out = vec![0f32; n_out];
                    let t0 = std::time::Instant::now();
                    for c in 0..nexp {
                        expert_gemv_inner(
                            ty,
                            &big[c * per..(c + 1) * per],
                            n_in,
                            n_out,
                            &x,
                            &mut out,
                            true,
                            PAR_MIN_ROWS,
                            PAR_MIN_CHUNK_ROWS,
                        )
                        .expect("gemv");
                    }
                    let d = t0.elapsed().as_secs_f64();
                    set_iq_kernel_for_test(None);
                    std::hint::black_box(&out);
                    best[vi] = best[vi].min(d);
                }
                if rep == 0 {
                    // v2 と v3 が同じ値を出すことを 1 度だけ確かめる
                    let mut a = vec![0f32; n_out];
                    set_iq_kernel_for_test(Some(false));
                    expert_gemv_inner(ty, &blocks, n_in, n_out, &x, &mut a, false, PAR_MIN_ROWS, PAR_MIN_CHUNK_ROWS).unwrap();
                    let mut b = vec![0f32; n_out];
                    set_iq_kernel_for_test(Some(true));
                    expert_gemv_inner(ty, &blocks, n_in, n_out, &x, &mut b, false, PAR_MIN_ROWS, PAR_MIN_CHUNK_ROWS).unwrap();
                    set_iq_kernel_for_test(None);
                    assert_eq!(
                        a.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        b.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        "{ty:?}: bench データで v2 と v3 がビット一致しない"
                    );
                    assert!(a.iter().any(|v| *v != 0.0), "{ty:?}: bench 出力が全 0");
                }
            }
            let gb = big.len() as f64 / 1e9;
            for (vi, name) in ["v2 1row", "v3 ib"].iter().enumerate() {
                eprintln!(
                    "[bench80] {ty:?} {name:8}: {:8.2} ms / {:.0} MB {:6.2} GB/s",
                    best[vi] * 1e3,
                    big.len() as f64 / 1e6,
                    gb / best[vi]
                );
            }
            eprintln!(
                "[bench80] {ty:?} 実効 {:.3}x (v3/v2)",
                best[0] / best[1]
            );
        }
    }
}

/// P89: IQ4_XS 融合 GEMV カーネルの検証と発火確認。
///
/// 値の契約は 3 段階:
/// 1. **dequant の値**は kquant 参照 ([`crate::kquant::dequant_row`]) と
///    `to_bits()` 一致 (1 入力 one-hot で全要素を抽出する)。
/// 2. **内積**は classic (dequant + [`dot_seq`]) と許容内で一致 (FMA 累積の
///    ためビット一致しない。Q8_0 融合と同じ立場)。
/// 3. 1 行版 / 2 行版 / 行並列しきい値の差では `to_bits()` 一致。
#[cfg(test)]
mod iq4xs_tests {
    use super::*;
    use crate::kquant::dequant_row;
    use std::sync::atomic::Ordering::Relaxed;

    /// テスト用の決定的バイト列 (0..=255)。`mod tests` の `pat` と同じ式の写し
    /// (あちらは非公開なので共有しない)。
    fn pat(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    fn f16_bytes(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    /// AVX2/FMA が無い環境では黙って緑にせず、理由を出して skip する。
    fn fused_ready(what: &str) -> bool {
        if q4k_fused_supported() {
            return true;
        }
        eprintln!(
            "skip {what}: この CPU には AVX2/FMA が無い (融合経路は選ばれずスカラーへ落ちる)"
        );
        false
    }

    /// IQ4_XS の 1 ブロック (136 B = d(2) + scales_h(2) + scales_l(4) + qs(128))。
    ///
    /// サブブロック `ib` の 6bit スケール `ls` が `(seed + ib * 9) % 64` を巡回する
    /// (9 と 64 は互いに素なので 1 ブロックで 0..=63 の全値を通る。`ls - 32` の
    /// 負 / 0 / 正の三態を含む)。qs は nibble 全域 (0..=15) を通す。
    fn iq4xs_block(seed: u32) -> [u8; 136] {
        let mut b = [0u8; 136];
        b[0..2].copy_from_slice(&f16_bytes(0.01 + 0.001 * (seed % 17) as f32));
        let mut scales_l = [0u8; 4];
        let mut scales_h: u16 = 0;
        for ib in 0..8usize {
            let ls = ((seed as usize + ib * 9) % 64) as u16;
            let nib = (ls & 0xf) as u8;
            let hi2 = ((ls >> 4) & 0x3) as u16;
            // kquant 参照と同じ詰め方: 偶数 ib が下位 nibble、奇数 ib が上位。
            scales_l[ib / 2] = if ib % 2 == 0 {
                (scales_l[ib / 2] & 0xf0) | nib
            } else {
                (scales_l[ib / 2] & 0x0f) | (nib << 4)
            };
            scales_h |= hi2 << (2 * ib);
        }
        b[2..4].copy_from_slice(&scales_h.to_le_bytes());
        b[4..8].copy_from_slice(&scales_l);
        for i in 8..136 {
            b[i] = pat(i, seed);
        }
        b
    }

    /// `n_out * (n_in / 256)` ブロックの合成 IQ4_XS 行列 (行・ブロックごとに別 seed)。
    fn iq4xs_rows(n_in: usize, n_out: usize) -> Vec<u8> {
        assert_eq!(n_in % 256, 0, "IQ4_XS の行長は 256 の倍数");
        let nb = n_in / 256;
        let mut v = Vec::with_capacity(n_out * nb * 136);
        for r in 0..n_out {
            for b in 0..nb {
                v.extend_from_slice(&iq4xs_block((r * 131 + b * 17) as u32 + 5));
            }
        }
        v
    }

    fn xvec(n_in: usize) -> Vec<f32> {
        (0..n_in)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect()
    }

    /// 融合経路が classic (dequant + 逐次内積) と許容内で一致する。
    /// あわせて `expert_gemv` (P80 型判定の入口) からも融合カーネルが発火することを
    /// カウンタで確認する (緑 = 発動の証拠ではないので数える)。
    #[test]
    fn iq4xs_fused_matches_scalar_within_tolerance() {
        if !fused_ready("iq4xs_fused_matches_scalar_within_tolerance") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        // 256 = 1 ブロック/行 (最小)、10240 = 実形 hc_down の行長 (40 ブロック)。
        for (n_in, n_out) in [(256usize, 4usize), (10240, 320)] {
            let x = xvec(n_in);
            let blocks = iq4xs_rows(n_in, n_out);
            let mut fused = vec![0.0f32; n_out];
            let mut scalar = vec![0.0f32; n_out];

            let before = IQ4XS_FUSED_CALLS.load(Relaxed);
            expert_gemv(GgmlType::IQ4Xs, &blocks, n_in, n_out, &x, &mut fused).unwrap();
            let fired = IQ4XS_FUSED_CALLS.load(Relaxed) - before;
            expert_gemv_scalar(GgmlType::IQ4Xs, &blocks, n_in, n_out, &x, &mut scalar).unwrap();

            assert!(fired >= 1, "n_in={n_in}: 融合カーネルが発火していない");
            assert!(
                scalar.iter().any(|v| *v != 0.0),
                "n_in={n_in}: スカラー出力が全 0 (入力を作り直すこと)"
            );

            let rb = row_bytes(GgmlType::IQ4Xs, n_in).unwrap();
            let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
            for r in 0..n_out {
                let w = dequant_row(GgmlType::IQ4Xs, &blocks[r * rb..(r + 1) * rb], n_in);
                let mut acc = 0.0f64;
                for i in 0..n_in {
                    acc += w[i] as f64 * x[i] as f64;
                }
                let t = acc as f32;
                let diff = (fused[r] - scalar[r]).abs();
                d_fs = d_fs.max(diff);
                d_ft = d_ft.max((fused[r] - t).abs());
                d_st = d_st.max((scalar[r] - t).abs());
                // 許容は「絶対 1e-3 + 相対 1e-3」のサニティ境界。この fixture は
                // 部分和が数百に育って打ち消す行があり (row 9: 出力 0.70 に対し
                // 経路差 4.0e-4 実測)、f32 累積の誤差は出力値ではなく部分和の
                // 大きさに比例するので相対幅では押さえられない。精度の契約は
                // f64 真値との比較 (下の assert) で固定する。
                let tol = 1e-3 + 1e-3 * scalar[r].abs();
                assert!(
                    diff <= tol,
                    "n_in={n_in} row {r}: 融合 {} とスカラー {} の差 {diff} が許容 {tol} を超える",
                    fused[r],
                    scalar[r]
                );
            }
            eprintln!(
                "IQ4_XS {n_out} 行 x {n_in} 列: 融合vsスカラー 最大絶対差 {d_fs:.3e} / f64真値との最大差 融合 {d_ft:.3e} スカラー {d_st:.3e}"
            );
            assert!(
                d_ft <= 2.0 * d_st + 1e-6,
                "n_in={n_in}: 融合の真値誤差 {d_ft:.3e} がスカラーの {d_st:.3e} より大きすぎる"
            );
        }
        set_iq4xs_fast_for_test(None);
    }

    /// 2 行版 / 行並列しきい値差し替え版は 1 行版と `to_bits()` 一致する
    /// (行ごとの累積順序は不変。n_out が偶数 / 奇数 = 端数行の両方を見る)。
    #[test]
    fn iq4xs_variants_match_1row_bitwise() {
        if !fused_ready("iq4xs_variants_match_1row_bitwise") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        for (n_in, n_out) in [(256usize, 1usize), (512, 7), (512, 8), (768, 9)] {
            let x = xvec(n_in);
            let blocks = iq4xs_rows(n_in, n_out);
            let mut one = vec![0.0f32; n_out];
            expert_gemv_iq4xs(&blocks, n_in, n_out, &x, &mut one).unwrap();
            assert!(
                one.iter().any(|v| *v != 0.0),
                "n_in={n_in}: 1 行版の出力が全 0 (入力を作り直すこと)"
            );

            let mut two = vec![0.0f32; n_out];
            expert_gemv_iq4xs_2row(&blocks, n_in, n_out, &x, &mut two).unwrap();
            let want: Vec<u32> = one.iter().map(|v| v.to_bits()).collect();
            let got: Vec<u32> = two.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                want, got,
                "n_in={n_in} n_out={n_out}: 2 行版が 1 行版とビット不一致"
            );

            // 行並列しきい値を下げても行は独立なのでビット一致する。
            for min_rows in [1usize, 4, 64] {
                let mut par = vec![0.0f32; n_out];
                expert_gemv_iq4xs_min(&blocks, n_in, n_out, &x, &mut par, min_rows).unwrap();
                let got: Vec<u32> = par.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    want, got,
                    "n_in={n_in} n_out={n_out} min_rows={min_rows}: 行並列版がビット不一致"
                );
                let mut par2 = vec![0.0f32; n_out];
                expert_gemv_iq4xs_min_2row(&blocks, n_in, n_out, &x, &mut par2, min_rows).unwrap();
                let got: Vec<u32> = par2.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    want, got,
                    "n_in={n_in} n_out={n_out} min_rows={min_rows}: 2 行並列版がビット不一致"
                );
            }
        }
        set_iq4xs_fast_for_test(None);
    }

    /// dequant の値は kquant 参照と `to_bits()` 一致。
    ///
    /// one-hot な x (要素 i だけ 1.0) を通すと、積は w_i * 1.0 = w_i だけで
    /// 他は ±0 なので、FMA 累積の順序に依らず出力 = w_i になる
    /// (fma(w, 1.0, ±0) = w は厳密。ただし w が ±0 のときの符号だけは
    /// レーン縮約で落ちるので「両方 0」を同一視する)。
    #[test]
    fn iq4xs_dequant_values_match_kquant_bitwise() {
        if !fused_ready("iq4xs_dequant_values_match_kquant_bitwise") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        for n_in in [256usize, 512] {
            let n_out = 3usize;
            let blocks = iq4xs_rows(n_in, n_out);
            let rb = row_bytes(GgmlType::IQ4Xs, n_in).unwrap();
            let mut out = vec![0.0f32; n_out];
            for i in 0..n_in {
                let mut x = vec![0.0f32; n_in];
                x[i] = 1.0;
                expert_gemv_iq4xs(&blocks, n_in, n_out, &x, &mut out).unwrap();
                let w = dequant_row(GgmlType::IQ4Xs, &blocks[0..rb], n_in);
                let (kv, rw) = (out[0].to_bits(), w[i].to_bits());
                assert!(
                    kv == rw || (out[0] == 0.0 && w[i] == 0.0),
                    "n_in={n_in} i={i}: カーネルの w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                    out[0],
                    w[i]
                );
            }
            // 念のため: one-hot の和が 0 でない要素がある (抽出が空振りでない)。
            let w = dequant_row(GgmlType::IQ4Xs, &blocks[0..rb], n_in);
            assert!(
                w.iter().any(|v| *v != 0.0),
                "参照行が全 0 (fixture が壊れた)"
            );
        }
        set_iq4xs_fast_for_test(None);
    }

    /// 実形 (hc_down 形) で行並列の分割が走ったときも 1 行版とビット一致する。
    #[test]
    fn iq4xs_row_par_real_shape_bitwise() {
        if !fused_ready("iq4xs_row_par_real_shape_bitwise") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        let (n_in, n_out) = (10240usize, 320usize);
        let x = xvec(n_in);
        let blocks = iq4xs_rows(n_in, n_out);
        let mut seq = vec![0.0f32; n_out];
        expert_gemv_iq4xs(&blocks, n_in, n_out, &x, &mut seq).unwrap();
        // min_rows=64: 320 行は rayon のチャンクに分割される (行は独立)。
        let mut par = vec![0.0f32; n_out];
        expert_gemv_iq4xs_min(&blocks, n_in, n_out, &x, &mut par, 64).unwrap();
        let want: Vec<u32> = seq.iter().map(|v| v.to_bits()).collect();
        let got: Vec<u32> = par.iter().map(|v| v.to_bits()).collect();
        assert_eq!(want, got, "行並列版が逐次版とビット不一致 (実形 320 行)");
        set_iq4xs_fast_for_test(None);
    }

    /// `DENNO_IQ4XS_FAST=0` (テスト上書き) で classic へ戻る。
    /// 出力はスカラー経路と `to_bits()` 一致し、融合カウンタは増えない。
    #[test]
    fn iq4xs_escape_falls_back_to_scalar() {
        if !fused_ready("iq4xs_escape_falls_back_to_scalar") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(false));
        let (n_in, n_out) = (512usize, 7usize);
        let x = xvec(n_in);
        let blocks = iq4xs_rows(n_in, n_out);
        let mut got = vec![0.0f32; n_out];
        let before = IQ4XS_FUSED_CALLS.load(Relaxed);
        expert_gemv(GgmlType::IQ4Xs, &blocks, n_in, n_out, &x, &mut got).unwrap();
        assert_eq!(
            IQ4XS_FUSED_CALLS.load(Relaxed),
            before,
            "退避路なのに融合カーネルが発火した"
        );
        let mut want = vec![0.0f32; n_out];
        expert_gemv_scalar(GgmlType::IQ4Xs, &blocks, n_in, n_out, &x, &mut want).unwrap();
        let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        assert_eq!(want, got, "退避路の出力がスカラー経路とビット不一致");
        set_iq4xs_fast_for_test(None);
    }

    // ---- task 97: バッチ融合 GEMM (prefill の gate/up 残塊) --------------------

    /// バッチ融合カーネル ([`gemm_rows`] の IQ4_XS 分岐) は classic スカラー バッチ
    /// ([`gemm_rows_scalar`]) と許容内で一致し、**f64 真値誤差は classic 以下**
    /// (タスクの契約)。累積は Q4_K バッチと同じ「(行, トークン) ごとにブロック昇順」
    /// なので、classic の逐次 f32 より部分和が育たない (1 レーン 32 項)。
    #[test]
    fn iq4xs_gemm_batch_matches_scalar_and_f64_accuracy() {
        if !fused_ready("iq4xs_gemm_batch_matches_scalar_and_f64_accuracy") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        // (256, 4) = 1 ブロック最小。 (2560, 640) = gate/up の実形 (10 ブロック)。
        // (512, 2560) = down 形の代用 (down 形 k=640 は 256 の倍数でなく IQ4_XS では
        // 表現不可。P89 と同じ近傍代用で、ブロック数 2 の短 k 長 n を見る)。
        // m=1 は KB=4、m=15 は KB=2、m=64 は KB=1 の k チャンク分割を通る。
        for (n_in, n_out, ms) in [
            (256usize, 4usize, &[1usize, 512][..]),
            (2560, 640, &[1, 15, 64][..]),
            (512, 2560, &[15][..]),
        ] {
            let blocks = iq4xs_rows(n_in, n_out);
            let rb = row_bytes(GgmlType::IQ4Xs, n_in).unwrap();
            for &m in ms {
                let xs: Vec<f32> = (0..m * n_in)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                    .collect();
                let mut fused = vec![0f32; m * n_out];
                gemm_rows(
                    GgmlType::IQ4Xs,
                    rb,
                    &blocks,
                    n_in,
                    0,
                    n_out,
                    &xs,
                    m,
                    fused.as_mut_ptr(),
                    n_out,
                    true,
                );
                assert!(
                    fused.iter().any(|v| *v != 0.0),
                    "n_in={n_in} m={m}: 出力が全 0 (経路の生死が分からない)"
                );
                let mut scalar = vec![0f32; m * n_out];
                gemm_rows_scalar(
                    GgmlType::IQ4Xs,
                    rb,
                    &blocks,
                    n_in,
                    0,
                    n_out,
                    &xs,
                    m,
                    scalar.as_mut_ptr(),
                    n_out,
                );
                let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
                for r in 0..n_out {
                    // dequant は行 1 回だけ作り直し、トークンで使い回す。
                    let w = dequant_row(GgmlType::IQ4Xs, &blocks[r * rb..(r + 1) * rb], n_in);
                    for t in 0..m {
                        let xb = &xs[t * n_in..(t + 1) * n_in];
                        let mut acc = 0.0f64;
                        for i in 0..n_in {
                            acc += w[i] as f64 * xb[i] as f64;
                        }
                        let truth = acc as f32;
                        let fi = t * n_out + r;
                        let diff = (fused[fi] - scalar[fi]).abs();
                        d_fs = d_fs.max(diff);
                        d_ft = d_ft.max((fused[fi] - truth).abs());
                        d_st = d_st.max((scalar[fi] - truth).abs());
                        // サニティ境界は「絶対 + 相対 1e-3」(P89 と同じ)。f32 累積の
                        // 誤差は出力値でなく部分和の大きさに比例するので相対幅だけ
                        // では押さえられない。精度の契約は下の f64 真値の assert。
                        let tol = 1e-3 + 1e-3 * scalar[fi].abs();
                        assert!(
                            diff <= tol,
                            "n_in={n_in} m={m} t={t} r={r}: 融合 {} とスカラー {} の差 {diff} が許容 {tol} を超える",
                            fused[fi],
                            scalar[fi]
                        );
                    }
                }
                assert!(
                    d_ft <= d_st + 1e-6,
                    "n_in={n_in} m={m}: バッチ融合の f64 真値誤差 {d_ft:.3e} が classic の {d_st:.3e} を超えた"
                );
                eprintln!(
                    "IQ4_XS gemm {n_out}x{n_in} m={m}: 融合vsスカラー {d_fs:.3e} / f64真値差 融合 {d_ft:.3e} classic {d_st:.3e}"
                );
            }
        }
        set_iq4xs_fast_for_test(None);
    }

    /// バッチ経路でも dequant は kquant 参照と `to_bits()` 一致 (one-hot x、m=1)。
    /// バッチはブロックごとに `hsum8` して f32 の total に足すが、one-hot の
    /// 非対称項は 1 ブロックだけなので足し合わせても値は変わらない
    /// (±0 の符号だけは縮約で落ちるので「両方 0」を同一視する。1 行版と同じ)。
    #[test]
    fn iq4xs_gemm_batch_dequant_bits_match_kquant() {
        if !fused_ready("iq4xs_gemm_batch_dequant_bits_match_kquant") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        for n_in in [256usize, 512] {
            let n_out = 3usize;
            let blocks = iq4xs_rows(n_in, n_out);
            let rb = row_bytes(GgmlType::IQ4Xs, n_in).unwrap();
            let mut out = vec![0.0f32; n_out];
            for i in 0..n_in {
                let mut x = vec![0.0f32; n_in];
                x[i] = 1.0;
                gemm_rows(
                    GgmlType::IQ4Xs,
                    rb,
                    &blocks,
                    n_in,
                    0,
                    n_out,
                    &x,
                    1,
                    out.as_mut_ptr(),
                    n_out,
                    true,
                );
                let w = dequant_row(GgmlType::IQ4Xs, &blocks[0..rb], n_in);
                let (kv, rw) = (out[0].to_bits(), w[i].to_bits());
                assert!(
                    kv == rw || (out[0] == 0.0 && w[i] == 0.0),
                    "n_in={n_in} i={i}: バッチ経路の w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                    out[0],
                    w[i]
                );
            }
            let w = dequant_row(GgmlType::IQ4Xs, &blocks[0..rb], n_in);
            assert!(
                w.iter().any(|v| *v != 0.0),
                "参照行が全 0 (fixture が壊れた)"
            );
        }
        set_iq4xs_fast_for_test(None);
    }

    /// バッチ融合 (m=1) と 1 行版融合 ([`expert_gemv`]) は**ビット一致しない**
    /// (1 行版はベクタ累積を全ブロックで回し最後に 1 回畳む、バッチはブロックごとに
    /// hsum。Q2_0 融合と同じ立場)。スケール正規化の相対で緩く固定する。
    #[test]
    fn iq4xs_gemm_batch_m1_vs_gemv_relaxed() {
        if !fused_ready("iq4xs_gemm_batch_m1_vs_gemv_relaxed") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        for (n_in, n_out) in [(256usize, 7usize), (512, 33), (2560, 640)] {
            let x = xvec(n_in);
            let blocks = iq4xs_rows(n_in, n_out);
            let rb = row_bytes(GgmlType::IQ4Xs, n_in).unwrap();
            let mut gemv = vec![0f32; n_out];
            expert_gemv(GgmlType::IQ4Xs, &blocks, n_in, n_out, &x, &mut gemv).unwrap();
            let mut batch = vec![0f32; n_out];
            gemm_rows(
                GgmlType::IQ4Xs,
                rb,
                &blocks,
                n_in,
                0,
                n_out,
                &x,
                1,
                batch.as_mut_ptr(),
                n_out,
                true,
            );
            assert!(batch.iter().any(|v| *v != 0.0), "n_in={n_in}: 出力が全 0");
            // 出力スケールで正規化 (打ち消しで 0 に近い行で相対が暴れないように)。
            let scale = gemv.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-3);
            let max_rel = batch
                .iter()
                .zip(&gemv)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0f32, f32::max);
            eprintln!(
                "IQ4_XS gemv-vs-gemm n_in={n_in}: 出力スケール正規化 最大差 {max_rel:.3e}"
            );
            assert!(
                max_rel < 1e-5,
                "n_in={n_in}: バッチ m=1 が 1 行版から出力スケール相対 {max_rel:.3e} 外れた (累積順の差としては大きすぎる)"
            );
        }
        set_iq4xs_fast_for_test(None);
    }

    /// 行範囲を分けて呼んでも (rayon の行チャンクと同じ形) 各行の値は
    /// **ビット一致**する (行は独立で、(行, トークン) ごとの累積順は不変)。
    #[test]
    fn iq4xs_gemm_batch_row_split_bitwise() {
        if !fused_ready("iq4xs_gemm_batch_row_split_bitwise") {
            return;
        }
        let _g = moe_test_lock();
        set_iq4xs_fast_for_test(Some(true));
        let (n_in, n_out, m) = (2560usize, 640usize, 15usize);
        let blocks = iq4xs_rows(n_in, n_out);
        let xs: Vec<f32> = (0..m * n_in)
            .map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0)
            .collect();
        let mut full = vec![0f32; m * n_out];
        // SAFETY: 形状は check_gemm_args と同じ条件を満たし、AVX2/FMA は
        // fused_ready が確認している。
        unsafe { gemm_iq4xs_avx2(&blocks, n_in, 0, n_out, &xs, m, full.as_mut_ptr(), n_out) };
        let (a, b) = (137usize, 381usize);
        let mut part = vec![0f32; m * (b - a)];
        // SAFETY: 同上 (行範囲 [a, b) は [0, n_out) の分割)。
        unsafe { gemm_iq4xs_avx2(&blocks, n_in, a, b, &xs, m, part.as_mut_ptr(), b - a) };
        assert!(full.iter().any(|v| *v != 0.0), "出力が全 0");
        for t in 0..m {
            for r in a..b {
                assert_eq!(
                    full[t * n_out + r].to_bits(),
                    part[t * (b - a) + (r - a)].to_bits(),
                    "t={t} r={r}: 行分割で値が変わった"
                );
            }
        }
        set_iq4xs_fast_for_test(None);
    }
}


/// task 97: IQ3_S バッチ融合 GEMM ([`gemm_iq3s_avx2`]) の検証。
///
/// 契約は IQ4_XS バッチ (task 97) と同じ立て方:
/// 1. dequant は kquant 参照 ([`crate::kquant::dequant_row`] の IQ3S 分岐) と
///    `to_bits()` 一致 (one-hot x、格子インデックス 0..511 の全域を通す)。
/// 2. バッチ融合は classic スカラー バッチと許容内で一致し、f64 真値誤差は
///    classic 以下。
/// 3. m=1 の融合 GEMV は無い (decode は従来どおり classic)。行分割でビット不変。
#[cfg(test)]
mod iq3s_tests {
    use super::*;
    use crate::kquant::dequant_row;

    /// テスト用の決定的バイト列 (0..=255)。`mod tests` の `pat` と同じ式の写し
    /// (あちらは非公開なので共有しない)。
    fn pat(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    fn f16_bytes(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    /// AVX2/FMA が無い環境では黙って緑にせず、理由を出して skip する。
    fn fused_ready(what: &str) -> bool {
        if q4k_fused_supported() {
            return true;
        }
        eprintln!(
            "skip {what}: この CPU には AVX2/FMA が無い (融合経路は選ばれずスカラーへ落ちる)"
        );
        false
    }

    /// IQ3_S の 1 ブロック (110 B = d f16 + qs[64] + qh[8] + signs[32] + scales[4])。
    /// qs / qh / signs / scales は全バイトが有効 (格子インデックス 0..511 すべて表に
    /// 有る) なので決定的パターンをそのまま詰める。d は行・ブロックでずらす。
    fn iq3s_block(seed: u32) -> [u8; 110] {
        let mut b = [0u8; 110];
        b[0..2].copy_from_slice(&f16_bytes(0.01 + 0.001 * (seed % 13) as f32));
        for i in 2..110 {
            b[i] = pat(i, seed);
        }
        b
    }

    /// `n_out * (n_in / 256)` ブロックの合成 IQ3_S 行列。
    fn iq3s_rows(n_in: usize, n_out: usize) -> Vec<u8> {
        assert_eq!(n_in % 256, 0, "IQ3_S の行長は 256 の倍数");
        let nb = n_in / 256;
        let mut v = Vec::with_capacity(n_out * nb * 110);
        for r in 0..n_out {
            for b in 0..nb {
                v.extend_from_slice(&iq3s_block((r * 131 + b * 17) as u32 + 7));
            }
        }
        v
    }

    /// バッチ融合 vs classic スカラー バッチのサニティ + f64 真値誤差が classic 以下。
    #[test]
    fn iq3s_gemm_batch_matches_scalar_and_f64_accuracy() {
        if !fused_ready("iq3s_gemm_batch_matches_scalar_and_f64_accuracy") {
            return;
        }
        let _g = moe_test_lock();
        set_iq3s_fast_for_test(Some(true));
        for (n_in, n_out, ms) in [
            (256usize, 4usize, &[1usize, 512][..]),
            (2560, 640, &[1, 15, 64][..]),
            (512, 2560, &[15][..]),
        ] {
            let blocks = iq3s_rows(n_in, n_out);
            let rb = row_bytes(GgmlType::IQ3S, n_in).unwrap();
            for &m in ms {
                let xs: Vec<f32> = (0..m * n_in)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                    .collect();
                let mut fused = vec![0f32; m * n_out];
                gemm_rows(
                    GgmlType::IQ3S,
                    rb,
                    &blocks,
                    n_in,
                    0,
                    n_out,
                    &xs,
                    m,
                    fused.as_mut_ptr(),
                    n_out,
                    true,
                );
                assert!(
                    fused.iter().any(|v| *v != 0.0),
                    "n_in={n_in} m={m}: 出力が全 0 (経路の生死が分からない)"
                );
                let mut scalar = vec![0f32; m * n_out];
                gemm_rows_scalar(
                    GgmlType::IQ3S,
                    rb,
                    &blocks,
                    n_in,
                    0,
                    n_out,
                    &xs,
                    m,
                    scalar.as_mut_ptr(),
                    n_out,
                );
                let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
                for r in 0..n_out {
                    let w = dequant_row(GgmlType::IQ3S, &blocks[r * rb..(r + 1) * rb], n_in);
                    for t in 0..m {
                        let xb = &xs[t * n_in..(t + 1) * n_in];
                        let mut acc = 0.0f64;
                        for i in 0..n_in {
                            acc += w[i] as f64 * xb[i] as f64;
                        }
                        let truth = acc as f32;
                        let fi = t * n_out + r;
                        let diff = (fused[fi] - scalar[fi]).abs();
                        d_fs = d_fs.max(diff);
                        d_ft = d_ft.max((fused[fi] - truth).abs());
                        d_st = d_st.max((scalar[fi] - truth).abs());
                        let tol = 1e-3 + 1e-3 * scalar[fi].abs();
                        assert!(
                            diff <= tol,
                            "n_in={n_in} m={m} t={t} r={r}: 融合 {} とスカラー {} の差 {diff} が許容 {tol} を超える",
                            fused[fi],
                            scalar[fi]
                        );
                    }
                }
                assert!(
                    d_ft <= d_st + 1e-6,
                    "n_in={n_in} m={m}: バッチ融合の f64 真値誤差 {d_ft:.3e} が classic の {d_st:.3e} を超えた"
                );
                eprintln!(
                    "IQ3_S gemm {n_out}x{n_in} m={m}: 融合vsスカラー {d_fs:.3e} / f64真値差 融合 {d_ft:.3e} classic {d_st:.3e}"
                );
            }
        }
        set_iq3s_fast_for_test(None);
    }

    /// dequant の to_bits 一致 (one-hot、バッチ経路 m=1)。
    /// 格子インデックスの 9 ビット目 (qh) が立つ要素も含めて全要素を見る。
    #[test]
    fn iq3s_gemm_batch_dequant_bits_match_kquant() {
        if !fused_ready("iq3s_gemm_batch_dequant_bits_match_kquant") {
            return;
        }
        let _g = moe_test_lock();
        set_iq3s_fast_for_test(Some(true));
        for n_in in [256usize, 512] {
            let n_out = 3usize;
            let blocks = iq3s_rows(n_in, n_out);
            let rb = row_bytes(GgmlType::IQ3S, n_in).unwrap();
            let mut out = vec![0.0f32; n_out];
            for i in 0..n_in {
                let mut x = vec![0.0f32; n_in];
                x[i] = 1.0;
                gemm_rows(
                    GgmlType::IQ3S,
                    rb,
                    &blocks,
                    n_in,
                    0,
                    n_out,
                    &x,
                    1,
                    out.as_mut_ptr(),
                    n_out,
                    true,
                );
                let w = dequant_row(GgmlType::IQ3S, &blocks[0..rb], n_in);
                let (kv, rw) = (out[0].to_bits(), w[i].to_bits());
                assert!(
                    kv == rw || (out[0] == 0.0 && w[i] == 0.0),
                    "n_in={n_in} i={i}: バッチ経路の w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                    out[0],
                    w[i]
                );
            }
            let w = dequant_row(GgmlType::IQ3S, &blocks[0..rb], n_in);
            assert!(
                w.iter().any(|v| *v != 0.0),
                "参照行が全 0 (fixture が壊れた)"
            );
        }
        set_iq3s_fast_for_test(None);
    }

    /// 行範囲を分けて呼んでも各行の値はビット一致する。
    #[test]
    fn iq3s_gemm_batch_row_split_bitwise() {
        if !fused_ready("iq3s_gemm_batch_row_split_bitwise") {
            return;
        }
        let _g = moe_test_lock();
        set_iq3s_fast_for_test(Some(true));
        let (n_in, n_out, m) = (2560usize, 640usize, 15usize);
        let blocks = iq3s_rows(n_in, n_out);
        let xs: Vec<f32> = (0..m * n_in)
            .map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0)
            .collect();
        let mut full = vec![0f32; m * n_out];
        // SAFETY: 形状は check_gemm_args と同じ条件を満たし、AVX2/FMA は
        // fused_ready が確認している。
        unsafe { gemm_iq3s_avx2(&blocks, n_in, 0, n_out, &xs, m, full.as_mut_ptr(), n_out) };
        let (a, b) = (137usize, 381usize);
        let mut part = vec![0f32; m * (b - a)];
        // SAFETY: 同上。
        unsafe { gemm_iq3s_avx2(&blocks, n_in, a, b, &xs, m, part.as_mut_ptr(), b - a) };
        assert!(full.iter().any(|v| *v != 0.0), "出力が全 0");
        for t in 0..m {
            for r in a..b {
                assert_eq!(
                    full[t * n_out + r].to_bits(),
                    part[t * (b - a) + (r - a)].to_bits(),
                    "t={t} r={r}: 行分割で値が変わった"
                );
            }
        }
        set_iq3s_fast_for_test(None);
    }
}


/// task 99: IQ2_S / IQ3_XXS バッチ融合 GEMM ([`gemm_iq2s_avx2`] /
/// [`gemm_iq3xxs_avx2`]) の検証。
///
/// 契約は task 97 (IQ4_XS / IQ3_S バッチ) と同じ立て方:
/// 1. dequant は kquant 参照 ([`crate::kquant::dequant_row`]) と `to_bits()` 一致
///    (one-hot x、全要素を通す。格子 index / 符号ビットは全バイトが有効)。
/// 2. バッチ融合は classic スカラー バッチと許容内で一致し、f64 真値誤差は
///    classic 以下。
/// 3. 経路は **既定 off の opt-in** (`DENNO_IQ2S_FAST=1` /
///    `DENNO_IQ3XXS_FAST=1`)。env を外した既定では従来 gemv_iq (v1 系) のまま
///    ([`exp_kprof_prefill_iq2s_iq3xxs_fused_and_escape`] で発火/退避の両側を確認)。
/// 4. 行分割でビット不変。
///
/// 既定 off の理由 (bench99 実測、このコンテナ): 新カーネルは classic スカラー バッチ比
/// 6.55-8.73x だが、現行の z (AVX-512) 経路比では m=512 で 0.33-0.41x。本番
/// (Zen4) は z で走っているので、既定 on は prefill の悪化になる。
#[cfg(test)]
mod iq2s_iq3xxs_tests {
    use super::*;
    use crate::kquant::dequant_row;

    /// テスト用の決定的バイト列 (0..=255)。`mod tests` の `pat` と同じ式の写し
    /// (あちらは非公開なので共有しない)。
    fn pat(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    fn f16_bytes(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    /// AVX2/FMA が無い環境では黙って緑にせず、理由を出して skip する。
    fn fused_ready(what: &str) -> bool {
        if q4k_fused_supported() {
            return true;
        }
        eprintln!(
            "skip {what}: この CPU には AVX2/FMA が無い (融合経路は選ばれずスカラーへ落ちる)"
        );
        false
    }

    /// IQ2_S の 1 ブロック (82 B = d f16 + qs[64] (前半格子 index + 後半 signs) +
    /// qh[8] + scales[8])。格子 index は 10 ビット (0..1023) で表が 1024 エントリ、
    /// 符号ビットは KMASK なので全バイトが有効。d は行・ブロックでずらす。
    fn iq2s_block(seed: u32) -> [u8; 82] {
        let mut b = [0u8; 82];
        b[0..2].copy_from_slice(&f16_bytes(0.01 + 0.001 * (seed % 13) as f32));
        for i in 2..82 {
            b[i] = pat(i, seed);
        }
        b
    }

    /// IQ3_XXS の 1 ブロック (98 B = d f16 + qs[96]、最後の 32 バイトが
    /// scales_and_signs)。格子 index は 8 ビット (0..255) で表が 256 エントリなので
    /// 全バイトが有効。
    fn iq3xxs_block(seed: u32) -> [u8; 98] {
        let mut b = [0u8; 98];
        b[0..2].copy_from_slice(&f16_bytes(0.01 + 0.001 * (seed % 13) as f32));
        for i in 2..98 {
            b[i] = pat(i, seed);
        }
        b
    }

    /// `n_out * (n_in / 256)` ブロックの合成行列。
    fn rows(ty: GgmlType, n_in: usize, n_out: usize) -> Vec<u8> {
        assert_eq!(n_in % 256, 0, "行長は 256 の倍数");
        let nb = n_in / 256;
        let ts = ty.type_size();
        let mut v = Vec::with_capacity(n_out * nb * ts);
        for r in 0..n_out {
            for b in 0..nb {
                let blk = match ty {
                    GgmlType::IQ2S => iq2s_block((r * 131 + b * 17) as u32 + 7).to_vec(),
                    _ => iq3xxs_block((r * 131 + b * 17) as u32 + 7).to_vec(),
                };
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// バッチ融合 vs classic スカラー バッチのサニティ + f64 真値誤差が classic 以下。
    #[test]
    fn iq2s_iq3xxs_gemm_batch_matches_scalar_and_f64_accuracy() {
        for (ty, set_fast) in [
            (GgmlType::IQ2S, set_iq2s_fast_for_test as fn(Option<bool>)),
            (GgmlType::IQ3Xxs, set_iq3xxs_fast_for_test as fn(Option<bool>)),
        ] {
            if !fused_ready("iq2s_iq3xxs_gemm_batch_matches_scalar_and_f64_accuracy") {
                return;
            }
            let _g = moe_test_lock();
            set_fast(Some(true));
            for (n_in, n_out, ms) in [
                (256usize, 4usize, &[1usize, 512][..]),
                (2560, 640, &[1, 15, 64][..]),
                (512, 2560, &[15][..]),
            ] {
                let blocks = rows(ty, n_in, n_out);
                let rb = row_bytes(ty, n_in).unwrap();
                for &m in ms {
                    let xs: Vec<f32> = (0..m * n_in)
                        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                        .collect();
                    let mut fused = vec![0f32; m * n_out];
                    gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &xs, m, fused.as_mut_ptr(), n_out, true);
                    assert!(
                        fused.iter().any(|v| *v != 0.0),
                        "{ty:?} n_in={n_in} m={m}: 出力が全 0 (経路の生死が分からない)"
                    );
                    let mut scalar = vec![0f32; m * n_out];
                    gemm_rows_scalar(ty, rb, &blocks, n_in, 0, n_out, &xs, m, scalar.as_mut_ptr(), n_out);
                    let (mut d_fs, mut d_ft, mut d_st) = (0.0f32, 0.0f32, 0.0f32);
                    for r in 0..n_out {
                        let w = dequant_row(ty, &blocks[r * rb..(r + 1) * rb], n_in);
                        for t in 0..m {
                            let xb = &xs[t * n_in..(t + 1) * n_in];
                            let mut acc = 0.0f64;
                            for i in 0..n_in {
                                acc += w[i] as f64 * xb[i] as f64;
                            }
                            let truth = acc as f32;
                            let fi = t * n_out + r;
                            let diff = (fused[fi] - scalar[fi]).abs();
                            d_fs = d_fs.max(diff);
                            d_ft = d_ft.max((fused[fi] - truth).abs());
                            d_st = d_st.max((scalar[fi] - truth).abs());
                            let tol = 1e-3 + 1e-3 * scalar[fi].abs();
                            assert!(
                                diff <= tol,
                                "{ty:?} n_in={n_in} m={m} t={t} r={r}: 融合 {} とスカラー {} の差 {diff} が許容 {tol} を超える",
                                fused[fi],
                                scalar[fi]
                            );
                        }
                    }
                    assert!(
                        d_ft <= d_st + 1e-6,
                        "{ty:?} n_in={n_in} m={m}: バッチ融合の f64 真値誤差 {d_ft:.3e} が classic の {d_st:.3e} を超えた"
                    );
                    eprintln!(
                        "{ty:?} gemm {n_out}x{n_in} m={m}: 融合vsスカラー {d_fs:.3e} / f64真値差 融合 {d_ft:.3e} classic {d_st:.3e}"
                    );
                }
            }
            set_fast(None);
        }
    }

    /// dequant の to_bits 一致 (one-hot、バッチ経路 m=1)。全要素を見る。
    /// IQ2_S は格子 index の 9/10 ビット目 (qh)、IQ3_XXS は aux32 由来の
    /// 符号表引きを含む。
    #[test]
    fn iq2s_iq3xxs_gemm_batch_dequant_bits_match_kquant() {
        for (ty, set_fast) in [
            (GgmlType::IQ2S, set_iq2s_fast_for_test as fn(Option<bool>)),
            (GgmlType::IQ3Xxs, set_iq3xxs_fast_for_test as fn(Option<bool>)),
        ] {
            if !fused_ready("iq2s_iq3xxs_gemm_batch_dequant_bits_match_kquant") {
                return;
            }
            let _g = moe_test_lock();
            set_fast(Some(true));
            for n_in in [256usize, 512] {
                let n_out = 3usize;
                let blocks = rows(ty, n_in, n_out);
                let rb = row_bytes(ty, n_in).unwrap();
                let mut out = vec![0.0f32; n_out];
                for i in 0..n_in {
                    let mut x = vec![0.0f32; n_in];
                    x[i] = 1.0;
                    gemm_rows(ty, rb, &blocks, n_in, 0, n_out, &x, 1, out.as_mut_ptr(), n_out, true);
                    let w = dequant_row(ty, &blocks[0..rb], n_in);
                    let (kv, rw) = (out[0].to_bits(), w[i].to_bits());
                    assert!(
                        kv == rw || (out[0] == 0.0 && w[i] == 0.0),
                        "{ty:?} n_in={n_in} i={i}: バッチ経路の w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                        out[0],
                        w[i]
                    );
                }
                let w = dequant_row(ty, &blocks[0..rb], n_in);
                assert!(
                    w.iter().any(|v| *v != 0.0),
                    "{ty:?}: 参照行が全 0 (fixture が壊れた)"
                );
            }
            set_fast(None);
        }
    }

    /// 行範囲を分けて呼んでも各行の値はビット一致する。
    #[test]
    fn iq2s_iq3xxs_gemm_batch_row_split_bitwise() {
        for (ty, set_fast, kern) in [
            (
                GgmlType::IQ2S,
                set_iq2s_fast_for_test as fn(Option<bool>),
                1usize,
            ),
            (GgmlType::IQ3Xxs, set_iq3xxs_fast_for_test as fn(Option<bool>), 3),
        ] {
            if !fused_ready("iq2s_iq3xxs_gemm_batch_row_split_bitwise") {
                return;
            }
            let _g = moe_test_lock();
            set_fast(Some(true));
            let (n_in, n_out, m) = (2560usize, 640usize, 15usize);
            let blocks = rows(ty, n_in, n_out);
            let xs: Vec<f32> = (0..m * n_in)
                .map(|i| ((i * 53 % 211) as f32 - 105.0) / 128.0)
                .collect();
            let mut full = vec![0f32; m * n_out];
            // SAFETY: 形状は check_gemm_args と同じ条件を満たし、AVX2/FMA は
            // fused_ready が確認している。
            unsafe {
                match kern {
                    1 => gemm_iq2s_avx2(&blocks, n_in, 0, n_out, &xs, m, full.as_mut_ptr(), n_out),
                    _ => {
                        gemm_iq3xxs_avx2(&blocks, n_in, 0, n_out, &xs, m, full.as_mut_ptr(), n_out)
                    }
                }
            }
            let (a, b) = (137usize, 381usize);
            let mut part = vec![0f32; m * (b - a)];
            // SAFETY: 同上。
            unsafe {
                match kern {
                    1 => gemm_iq2s_avx2(&blocks, n_in, a, b, &xs, m, part.as_mut_ptr(), b - a),
                    _ => gemm_iq3xxs_avx2(&blocks, n_in, a, b, &xs, m, part.as_mut_ptr(), b - a),
                }
            }
            assert!(full.iter().any(|v| *v != 0.0), "{ty:?}: 出力が全 0");
            for t in 0..m {
                for r in a..b {
                    assert_eq!(
                        full[t * n_out + r].to_bits(),
                        part[t * (b - a) + (r - a)].to_bits(),
                        "{ty:?} t={t} r={r}: 行分割で値が変わった"
                    );
                }
            }
            set_fast(None);
        }
    }

    /// task 99 マイクロベンチ: バッチ融合 vs classic スカラー バッチ vs
    /// 従来 gemv_iq 経路 (退避側。このコンテナでは AVX-512 z に振られる) を
    /// 同一バイナリ内で測る。gate 実形 (k=2560, n=640) と down-sub 近傍
    /// (k=512, n=2560。256 要素ブロックなので k=640 は表現できない) の
    /// m = 1 / 512。rep3 min、1 スレッド相当 (gemm_rows 直呼びは行並列の門番
    /// 未満の行数では rayon を使わない。n=640 は門番を越えるので
    /// RAYON_NUM_THREADS=1 で実行すること)。
    ///
    /// 実行:
    /// `RAYON_NUM_THREADS=1 cargo test --release -p denno-engine --lib \
    ///     -- --ignored --nocapture --test-threads=1 bench_iq2s_iq3xxs_gemm99`
    #[test]
    #[ignore = "マイクロベンチ (task 99: IQ2_S/IQ3_XXS gate k=2560 n=640, down-sub k=512 n=2560)"]
    fn bench_iq2s_iq3xxs_gemm99() {
        use std::hint::black_box;
        use std::time::Instant;
        if !q4k_fused_supported() {
            eprintln!("skip bench_iq2s_iq3xxs_gemm99: AVX2/FMA が無い");
            return;
        }
        let _g = moe_test_lock();
        let set2: fn(Option<bool>) = set_iq2s_fast_for_test;
        let set3: fn(Option<bool>) = set_iq3xxs_fast_for_test;
        for (tname, ty, force) in [
            ("iq2s", GgmlType::IQ2S, set2),
            ("iq3xxs", GgmlType::IQ3Xxs, set3),
        ] {
            for (name, k, n) in [
                ("gate", 2560usize, 640usize),
                ("down-sub", 512usize, 2560usize),
            ] {
                let blocks = rows(ty, k, n);
                let rb = row_bytes(ty, k).unwrap();
                for m in [1usize, 512] {
                    let xs: Vec<f32> = (0..m * k)
                        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
                        .collect();
                    let mut out = vec![0f32; m * n];
                    // leg: 0 = 新カーネル (FAST=1, fused=true)、
                    //      1 = 従来 gemv_iq (FAST=0, fused=true)、
                    //      2 = classic スカラー バッチ (fused=false)。
                    let mut run = |leg: usize| -> f64 {
                        match leg {
                            0 => force(Some(true)),
                            1 => force(Some(false)),
                            _ => {}
                        }
                        gemm_rows(
                            ty, rb, &blocks, k, 0, n, &xs, m, out.as_mut_ptr(), n,
                            leg != 2,
                        );
                        let mut best = f64::INFINITY;
                        for _ in 0..3 {
                            let t0 = Instant::now();
                            gemm_rows(
                                ty, rb, &blocks, k, 0, n, &xs, m, out.as_mut_ptr(), n,
                                leg != 2,
                            );
                            best = best.min(t0.elapsed().as_secs_f64());
                        }
                        force(None);
                        black_box(&out);
                        best
                    };
                    let t_new = run(0);
                    let t_gi = run(1);
                    let t_scalar = run(2);
                    let macs = (m * k * n) as f64;
                    eprintln!(
                        "[bench99] {tname} {name} k={k} n={n} m={m:<3} | new {:8.3} ms ({:6.1} GMAC/s) | gemv_iq {:8.3} ms ({:6.1}) | scalar {:8.3} ms ({:6.1}) | new/scalar {:.2}x new/gi {:.2}x",
                        t_new * 1e3,
                        macs / t_new / 1e9,
                        t_gi * 1e3,
                        macs / t_gi / 1e9,
                        t_scalar * 1e3,
                        macs / t_scalar / 1e9,
                        t_scalar / t_new,
                        t_gi / t_new,
                    );
                }
            }
        }
    }
}

/// task 92: BF16 融合 GEMV カーネル (`expert_gemv_bf16*`) の検証と発火確認。
///
/// 契約は P89 と同じ立て方で、classic に対しては**さらに強い**:
/// 1. **classic との `to_bits()` 一致**。BF16 -> f32 変換は正確 (上位 16 bit の
///    シフト) で、カーネルは積を i 昇順で逐次加算する ([`dot_seq`] と丸め順序が
///    同じ。FMA もレーン並列の部分和も使わない)。
/// 2. 1 行 / 8 行交互 / 4 行 / 1 行の端数 / 2 行指定 / 行並列しきい値 / スレッド数の
///    差でも `to_bits()` 一致 (行は独立で 1 行の累積順序は不変)。
/// 3. `DENNO_BF16_FAST=0` 相当 ([`set_bf16_fast_for_test`]) で classic に戻る
///    (戻っても値は変わらない。発火は [`BF16_FUSED_CALLS`] で数える)。
#[cfg(test)]
mod bf16_tests {
    use super::*;
    use crate::kquant::dequant_row;
    use std::sync::atomic::Ordering::Relaxed;

    /// AVX2 が無い環境では黙って緑にせず、理由を出して skip する。
    fn fused_ready(what: &str) -> bool {
        if q4k_fused_supported() {
            return true;
        }
        eprintln!(
            "skip {what}: この CPU には AVX2/FMA が無い (融合経路は選ばれず classic に落ちる)"
        );
        false
    }

    /// f32 を bf16 に落とす (llama.cpp と同じ切り捨て: bits >> 16)。
    fn bf16_of(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    /// `n_out * n_in` の合成 BF16 行列 (行・要素ごとに決定的な値)。
    ///
    /// 値は通常域 (±8192) に加えて、0 / -0 / 1 / -1 / f32 最小正規 / 大きい有限値
    /// などの特殊ケースを数点混ぜる (変換がビット保存することを見るため)。
    fn bf16_rows(n_in: usize, n_out: usize) -> Vec<u8> {
        let mut v = vec![0u8; n_out * n_in * 2];
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            f32::from_bits(0x0080_0000), // f32 最小正規 (bf16 に落とすと 0)
            f32::from_bits(0x7F7F_FFFF), // 大きい有限値
        ];
        for r in 0..n_out {
            for i in 0..n_in {
                let w = if (r.wrapping_mul(n_in) + i) % 211 == 0 {
                    specials[(r + i) % specials.len()]
                } else {
                    let h = ((i.wrapping_mul(2_654_435_761)) ^ (r.wrapping_mul(40_503))) & 0xFF_FFFF;
                    // bf16 に正確に表現できる値 (仮数 8 bit に収まるよう 2 の冪で縮める)
                    let f = (h as f32 / 2_048.0 - 4_096.0) * 2.0;
                    f
                };
                let bits = bf16_of(w);
                v[(r * n_in + i) * 2..(r * n_in + i) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        v
    }

    fn xvec(n_in: usize) -> Vec<f32> {
        (0..n_in)
            .map(|i| {
                let m = i % 17;
                match m {
                    0 => 0.0,
                    1 => -1.0e-6,
                    2 => 1.0e6,
                    _ => ((i * 37 % 101) as f32 - 50.0) / 64.0,
                }
            })
            .collect()
    }

    /// task 119b: (7) 専用の有限フィクスチャ。
    ///
    /// 共有の [`bf16_rows`] は特殊値に bf16 最大域 (~3.4e38) を含むため、通常域の
    /// 重みとの部分和が f32 で ±inf に達し、FMA vs exact の差が NaN (inf - inf)
    /// になる。x を 1e6 に下げても 3.4e38 の特殊値 2 個で overflow するので、
    /// このテストは重みも有限域に置き換える (0 / -0 / ±1 / ±0.5 / 最小正規 +
    /// 通常域 ±0.9。ビット保存の特殊値契約は [`bf16_rows`] を使う他のテストが
    /// 見る)。許容差は緩めない。
    fn bf16_rows_finite(n_in: usize, n_out: usize) -> Vec<u8> {
        let mut v = vec![0u8; n_out * n_in * 2];
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            f32::from_bits(0x0080_0000), // f32 最小正規 (bf16 に落としても表現できる)
        ];
        for r in 0..n_out {
            for i in 0..n_in {
                let w = if (r.wrapping_mul(n_in) + i) % 211 == 0 {
                    specials[(r + i) % specials.len()]
                } else {
                    let h = ((i.wrapping_mul(2_654_435_761)) ^ (r.wrapping_mul(40_503))) & 0xFF_FFFF;
                    // 現実域 (±0.9)。値そのものではなく格納後の bf16 バイトを
                    // 全経路が読むので、bf16 への切り捨てがテストに影響しない。
                    (h as f32 / 8_388_608.0 - 1.0) * 0.9
                };
                let bits = bf16_of(w);
                v[(r * n_in + i) * 2..(r * n_in + i) * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        v
    }

    /// task 119b: (7) 専用の現実的な x (隠れ状態域 ±1.5 前後 + たまに 0)。
    /// 共有の [`xvec`] は 1e6 を含み (重み最大域と積で f32 が溢れる)、
    /// このテストの許容差契約の範囲外。
    fn xvec_real(n_in: usize) -> Vec<f32> {
        (0..n_in)
            .map(|i| {
                if i % 17 == 0 {
                    0.0
                } else {
                    (((i * 37) % 97) as f32 - 48.0) / 32.0
                }
            })
            .collect()
    }

    /// (1) 融合カーネルが classic ([`expert_gemv_scalar`]) と `to_bits()` 一致する。
    ///     発火もカウンタで確認する。実形 2 形 + 端数 (k % 8 != 0 / 奇数行) を含む。
    #[test]
    fn bf16_fused_matches_classic_bits() {
        if !fused_ready("bf16_fused_matches_classic_bits") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_fast_for_test(Some(true));
        // task 119: 既定が FMA (classic と非ビット一致) になったので、このテストは
        // exact を強制して従来カーネル (classic とビット一致) で見る (期待値は変えない)。
        set_bf16_exact_for_test(Some(true));
        // (k, n): down 実形 / up 実形 / 奇数行 / k 端数 / 最小形。
        let shapes = [
            ("down 実形", 10240usize, 320usize),
            ("up 実形", 320usize, 10240usize),
            ("奇数行", 320usize, 321usize),
            ("k 端数 (k%8=7)", 23usize, 5usize),
            ("1 チャンク + 端数行", 8usize, 9usize),
        ];
        for (name, k, n) in shapes {
            let blocks = bf16_rows(k, n);
            let x = xvec(k);
            let mut fused = vec![0.0f32; n];
            let mut classic = vec![0.0f32; n];

            let before = BF16_FUSED_CALLS.load(Relaxed);
            expert_gemv_bf16(&blocks, k, n, &x, &mut fused).unwrap();
            let fired = BF16_FUSED_CALLS.load(Relaxed) - before;
            expert_gemv_scalar(GgmlType::Bf16, &blocks, k, n, &x, &mut classic).unwrap();

            assert!(fired >= 1, "{name}: 融合カーネルが発火していない");
            assert!(
                classic.iter().any(|v| *v != 0.0),
                "{name}: classic 出力が全 0 (fixture が壊れた)"
            );
            for (r, (a, b)) in fused.iter().zip(classic.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name} 行 {r}: 融合 {} ({:#x}) が classic {} ({:#x}) とビット不一致",
                    a,
                    a.to_bits(),
                    b,
                    b.to_bits()
                );
            }
        }
        set_bf16_exact_for_test(None);
        set_bf16_fast_for_test(None);
    }

    /// (2) one-hot な x で重み w_i を 1 出力に抜き出し、kquant 参照
    ///     ([`crate::kquant::dequant_row`]) と `to_bits()` 比較する (P89 と同じ形)。
    ///     逐次加算は `0.0 + w*1.0` を通るので ±0 の符号だけは「両方 0」を同一視する。
    #[test]
    fn bf16_fused_dequant_matches_kquant_reference() {
        if !fused_ready("bf16_fused_dequant_matches_kquant_reference") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_fast_for_test(Some(true));
        let (k, n) = (320usize, 8usize);
        let blocks = bf16_rows(k, n);
        let rb = row_bytes(GgmlType::Bf16, k).unwrap();
        let ws: Vec<Vec<f32>> = (0..n)
            .map(|r| dequant_row(GgmlType::Bf16, &blocks[r * rb..(r + 1) * rb], k))
            .collect();
        let mut out = vec![0.0f32; n];
        for i in [0usize, 1, 7, 63, 159, 319] {
            let mut x = vec![0.0f32; k];
            x[i] = 1.0;
            expert_gemv_bf16(&blocks, k, n, &x, &mut out).unwrap();
            for r in 0..n {
                let (kv, rw) = (out[r].to_bits(), ws[r][i].to_bits());
                assert!(
                    kv == rw || (out[r] == 0.0 && ws[r][i] == 0.0),
                    "i={i} 行 {r}: カーネルの w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                    out[r],
                    ws[r][i]
                );
            }
        }
        assert!(
            ws.iter().any(|w| w.iter().any(|v| *v != 0.0)),
            "参照行が全 0 (fixture が壊れた)"
        );
        set_bf16_fast_for_test(None);
    }

    /// (3) 1 行版 / 2 行指定 / 行並列しきい値の差で `to_bits()` 一致。
    #[test]
    fn bf16_entries_and_row_split_bit_identical() {
        if !fused_ready("bf16_entries_and_row_split_bit_identical") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_fast_for_test(Some(true));
        let shapes = [
            ("down 実形", 10240usize, 320usize),
            ("up 実形", 320usize, 10240usize),
        ];
        for (name, k, n) in shapes {
            let blocks = bf16_rows(k, n);
            let x = xvec(k);
            let mut base = vec![0.0f32; n];
            expert_gemv_bf16(&blocks, k, n, &x, &mut base).unwrap();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            let base = bits(&base);

            let mut two = vec![0.0f32; n];
            expert_gemv_bf16_2row(&blocks, k, n, &x, &mut two).unwrap();
            assert_eq!(bits(&two), base, "{name}: 2 行指定が 1 行版とビット不一致");

            for min_rows in [16usize, 64, PAR_MIN_ROWS] {
                let mut m = vec![0.0f32; n];
                expert_gemv_bf16_min(&blocks, k, n, &x, &mut m, min_rows).unwrap();
                assert_eq!(
                    bits(&m),
                    base,
                    "{name}: min_rows={min_rows} が 1 行版とビット不一致"
                );
                let mut mt = vec![0.0f32; n];
                expert_gemv_bf16_min_2row(&blocks, k, n, &x, &mut mt, min_rows).unwrap();
                assert_eq!(
                    bits(&mt),
                    base,
                    "{name}: min_rows={min_rows} の 2 行指定が 1 行版とビット不一致"
                );
            }
        }
        set_bf16_fast_for_test(None);
    }

    /// (4) スレッド数 (行チャンク分割) が変わっても値は動かない。
    #[test]
    #[cfg(feature = "par")]
    fn bf16_row_parallel_threads_bit_identical() {
        if !fused_ready("bf16_row_parallel_threads_bit_identical") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_fast_for_test(Some(true));
        let (k, n) = (320usize, 1024usize);
        let blocks = bf16_rows(k, n);
        let x = xvec(k);
        let mut want = vec![0.0f32; n];
        expert_gemv_bf16(&blocks, k, n, &x, &mut want).unwrap();
        let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        for threads in [1usize, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut got = vec![0.0f32; n];
            pool.install(|| {
                expert_gemv_bf16_min(&blocks, k, n, &x, &mut got, 1).unwrap();
            });
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(want, got, "{threads} スレッドでビット不一致");
        }
        set_bf16_fast_for_test(None);
    }

    /// (5) `DENNO_BF16_FAST=0` 相当で classic に戻る (発火しない・値も同じ)。
    #[test]
    fn bf16_gate_off_falls_back_to_classic() {
        let _g = moe_test_lock();
        set_bf16_fast_for_test(Some(false));
        let (k, n) = (320usize, 9usize);
        let blocks = bf16_rows(k, n);
        let x = xvec(k);
        let mut a = vec![0.0f32; n];
        let before = BF16_FUSED_CALLS.load(Relaxed);
        expert_gemv_bf16(&blocks, k, n, &x, &mut a).unwrap();
        assert_eq!(
            BF16_FUSED_CALLS.load(Relaxed),
            before,
            "gate off で融合カーネルが発火した"
        );
        let mut b = vec![0.0f32; n];
        expert_gemv_scalar(GgmlType::Bf16, &blocks, k, n, &x, &mut b).unwrap();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b), "退避路の出力が classic とビット不一致");
        set_bf16_fast_for_test(None);
    }

    /// (6) task 119: `DENNO_BF16_EXACT` の値の表 (純粋な値解析。env を読まない)。
    /// F32 (ルータ) 側と累積器数 (`DENNO_BF16_ACC`) の表も同じ場所で固定する。
    #[test]
    fn bf16_exact_gate_truth_table() {
        assert!(!bf16_exact_from_value(None), "未設定は FMA (既定)");
        assert!(!bf16_exact_from_value(Some("")));
        assert!(!bf16_exact_from_value(Some("0")));
        assert!(!bf16_exact_from_value(Some("false")));
        assert!(!bf16_exact_from_value(Some("OFF")));
        assert!(!bf16_exact_from_value(Some("2")));
        assert!(bf16_exact_from_value(Some("1")));
        assert!(bf16_exact_from_value(Some("on")));
        assert!(bf16_exact_from_value(Some("TRUE")));
        assert!(bf16_exact_from_value(Some(" yes ")));
        // F32 (ルータ) 側も同じ表。
        assert!(!f32_exact_from_value(None));
        assert!(f32_exact_from_value(Some("1")));
        assert!(!f32_exact_from_value(Some("off")));
        // 累積器数の表 (1..=4 だけ受ける。範囲外は既定)。
        assert_eq!(bf16_acc_from_value(None), 2);
        assert_eq!(bf16_acc_from_value(Some("0")), 2);
        assert_eq!(bf16_acc_from_value(Some("5")), 2);
        assert_eq!(bf16_acc_from_value(Some("1")), 1);
        assert_eq!(bf16_acc_from_value(Some(" 4 ")), 4);
    }

    /// (7) task 119: FMA カーネル (既定) vs exact (逐次加算) vs f64 真値。
    ///
    /// task の実形 2 形 (up は 2560 行 x 640 列 / down は 640 行 x 2560 列。
    /// 同バイト数で行長が逆) で比べる。FMA は累積順が違うので classic と
    /// ビット一致しない。契約は「絶対 1e-4 + 相対 1e-5」(task 95/98/117 の
    /// gemv テストと同じ立て方) と、f64 真値誤差が exact より大幅に悪くならない
    /// こと。発火は `BF16_FMA_CALLS` で見る (exact では増えない)。
    #[test]
    fn bf16_fma_matches_exact_within_tolerance() {
        if !fused_ready("bf16_fma_matches_exact_within_tolerance") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_exact_for_test(Some(false));
        for (name, k, n) in [("up 実形", 640usize, 2560usize), ("down 実形", 2560, 640)] {
            // task 119b: 共有 fixture は bf16 最大域 (~3.4e38) の特殊値を含み部分和が
            // f32 で ±inf になった (inf - inf = NaN で契約が判定できない)。
            // このテストは有限域の fixture + 現実域の x で契約を見る (許容差は変えない)。
            let blocks = bf16_rows_finite(k, n);
            let x = xvec_real(k);
            let mut fma = vec![0.0f32; n];
            let before = BF16_FMA_CALLS.load(Relaxed);
            expert_gemv_bf16(&blocks, k, n, &x, &mut fma).unwrap();
            assert!(
                BF16_FMA_CALLS.load(Relaxed) > before,
                "{name}: FMA カーネルが発火していない"
            );
            assert!(fma.iter().any(|v| *v != 0.0), "{name}: 出力が全 0");
            // exact (DENNO_BF16_EXACT=1 相当の逐次加算カーネル) と classic。
            set_bf16_exact_for_test(Some(true));
            let mut exact = vec![0.0f32; n];
            expert_gemv_bf16(&blocks, k, n, &x, &mut exact).unwrap();
            set_bf16_exact_for_test(Some(false));
            let mut classic = vec![0.0f32; n];
            expert_gemv_scalar(GgmlType::Bf16, &blocks, k, n, &x, &mut classic).unwrap();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&exact),
                bits(&classic),
                "{name}: exact カーネルが classic とビット不一致"
            );
            // f64 真値: bf16 を正確に f32 に開いて f64 で累積 (積は f64 で正確)。
            let rb = k * 2;
            let (mut d_fe, mut d_ft, mut d_et) = (0.0f32, 0.0f32, 0.0f32);
            for r in 0..n {
                let row = &blocks[r * rb..(r + 1) * rb];
                let mut acc = 0.0f64;
                for i in 0..k {
                    let w = f32::from_bits(
                        (u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]) as u32) << 16,
                    );
                    acc += w as f64 * x[i] as f64;
                }
                let truth = acc as f32;
                let diff = (fma[r] - exact[r]).abs();
                d_fe = d_fe.max(diff);
                d_ft = d_ft.max((fma[r] - truth).abs());
                d_et = d_et.max((exact[r] - truth).abs());
                // 許容は「絶対 1e-4 + 相対 1e-5」(task 95/98/117 の gemv テストと同じ)。
                let tol = 1e-4 + 1e-5 * exact[r].abs();
                assert!(
                    diff <= tol,
                    "{name} 行 {r}: FMA {} と exact {} の差 {diff} が許容 {tol} を超える",
                    fma[r],
                    exact[r]
                );
            }
            assert!(
                d_ft <= d_et + 1e-4,
                "{name}: FMA の f64 真値誤差 {d_ft:.3e} が exact の {d_et:.3e} を大きく超えた"
            );
            eprintln!(
                "BF16 FMA {name} {n}x{k}: FMAvsExact {d_fe:.3e} / f64真値差 FMA {d_ft:.3e} exact {d_et:.3e}"
            );
        }
        set_bf16_exact_for_test(None);
    }

    /// (8) task 119: FMA カーネルは行の割り方 (行並列 / チャンク / グループ /
    /// プリフェッチ) で値が動かない (行は独立で、1 行の演算列はどの割り方でも
    /// 同じ)。par が実際に発火する形も含む。累積器数 (`DENNO_BF16_ACC`) だけは
    /// 1 行の部分和の区切りを変えるので除外する。
    #[test]
    #[cfg(feature = "par")]
    fn bf16_fma_row_split_bit_identical() {
        if !fused_ready("bf16_fma_row_split_bit_identical") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_exact_for_test(Some(false));
        let (k, n) = (640usize, 2560usize); // up 実形 (2560 行 x 640 列)
        let blocks = bf16_rows(k, n);
        let x = xvec(k);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let mut base = vec![0.0f32; n];
        expert_gemv_bf16(&blocks, k, n, &x, &mut base).unwrap();
        let base = bits(&base);

        // 2 行指定 / 行並列しきい値 / 逐次 (usize::MAX = par を立てない)。
        let mut two = vec![0.0f32; n];
        expert_gemv_bf16_2row(&blocks, k, n, &x, &mut two).unwrap();
        assert_eq!(bits(&two), base, "2 行指定が 1 行版とビット不一致");
        for min_rows in [64usize, usize::MAX] {
            let mut m = vec![0.0f32; n];
            expert_gemv_bf16_min(&blocks, k, n, &x, &mut m, min_rows).unwrap();
            assert_eq!(
                bits(&m),
                base,
                "min_rows={min_rows} ({}並列) が 1 行版とビット不一致",
                if min_rows == usize::MAX { "逐次" } else { "行" }
            );
        }
        // チャンク数 (端数が出る N も含む)。
        for chunk in [1usize, 3, 7, 64] {
            set_bf16_chunk_for_test(Some(chunk));
            let mut got = vec![0.0f32; n];
            expert_gemv_bf16(&blocks, k, n, &x, &mut got).unwrap();
            set_bf16_chunk_for_test(None);
            assert_eq!(bits(&got), base, "chunk={chunk} が 1 行版とビット不一致");
        }
        // グループ幅 x プリフェッチ。
        for g in [1usize, 2, 4, 8] {
            for pf in [0usize, 8, 88] {
                set_bf16_group_for_test(Some(g));
                set_bf16_pf_for_test(Some(pf));
                let mut got = vec![0.0f32; n];
                expert_gemv_bf16(&blocks, k, n, &x, &mut got).unwrap();
                set_bf16_group_for_test(None);
                set_bf16_pf_for_test(None);
                assert_eq!(
                    bits(&got),
                    base,
                    "group={g} pf={pf} が 1 行版とビット不一致"
                );
            }
        }
        // スレッド数 (行チャンクの分割数)。
        for threads in [1usize, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut got = vec![0.0f32; n];
            pool.install(|| {
                expert_gemv_bf16_min(&blocks, k, n, &x, &mut got, 1).unwrap();
            });
            assert_eq!(bits(&got), base, "{threads} スレッドでビット不一致");
        }
        set_bf16_exact_for_test(None);
    }

    /// (9) P808: 行チャンクの分割 (= スレッド数) は値に影響しない、を
    /// **スレッド数の掃引**で確かめる。6 CPU のコンテナで
    /// `bf16_fma_row_split_bit_identical` が落ちた回帰の再発防止。
    ///
    /// 原因は「チャンク末尾の端数行が full 行と違う累積器数 (A) で回っていた」
    /// こと。A は 1 行の部分和の区切りを変えるので、行チャンクの割り方で値が
    /// 動く (2560 行 / 6 スレッド = 427 行チャンク → 各チャンク末尾の 3 行)。
    /// グループ幅 4 (既定) と 8 (端数行が A=1 に落ちていた経路) の両方を見る。
    #[test]
    #[cfg(feature = "par")]
    fn bf16_fma_thread_count_bit_identical() {
        if !fused_ready("bf16_fma_thread_count_bit_identical") {
            return;
        }
        let _g = moe_test_lock();
        set_bf16_exact_for_test(Some(false));
        let (k, n) = (640usize, 2560usize); // up 実形
        let blocks = bf16_rows(k, n);
        let x = xvec(k);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let threads_list = [1usize, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24];
        let mut tail_legs = 0usize; // チャンク末尾の端数行を踏んだ組合せ数
        for group in [4usize, 8] {
            set_bf16_group_for_test(Some(group));
            set_bf16_pf_for_test(Some(0));
            // 基準は 1 スレッド = 1 チャンク (端数行なし) の値。
            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("thread pool");
            let mut base_v = vec![0.0f32; n];
            pool1.install(|| {
                expert_gemv_bf16_min(&blocks, k, n, &x, &mut base_v, 1).unwrap();
            });
            let base = bits(&base_v);
            for threads in threads_list {
                let rows = n.div_ceil(threads).max(16).min(n);
                if rows % 4 != 0 && rows < n {
                    tail_legs += 1;
                }
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool");
                let before = ROW_PAR_REGIONS.load(Relaxed);
                let mut got = vec![0.0f32; n];
                pool.install(|| {
                    expert_gemv_bf16_min(&blocks, k, n, &x, &mut got, 1).unwrap();
                });
                assert!(
                    ROW_PAR_REGIONS.load(Relaxed) > before,
                    "group={group} threads={threads}: 行チャンク並列が発火していない"
                );
                assert_eq!(
                    bits(&got),
                    base,
                    "group={group} threads={threads} (rows={rows}) が 1 スレッド版とビット不一致"
                );
            }
            set_bf16_group_for_test(None);
            set_bf16_pf_for_test(None);
        }
        assert!(
            tail_legs > 0,
            "チャンク末尾の端数行を踏む組合せが無い (分岐を叩いていない)"
        );
        eprintln!("BF16 FMA 行分割: {tail_legs} 組合せがチャンク末尾の端数行を踏んだ");
        set_bf16_exact_for_test(None);
    }
}

/// P93: Q6_K / Q5_K 融合 GEMV カーネル ([`gemv_q6k_avx2`] / [`gemv_q5k_avx2`]) の
/// 検証と発火確認。契約は P89 と同じ立て方:
/// 1. **dequant の値**は kquant 参照 ([`crate::kquant::dequant_row`]) と
///    `to_bits()` 一致 (1 入力 one-hot で全要素を抽出する。両方 0 は同一視)、
/// 2. **内積**は f64 真値との誤差が classic 以下 (classic が丸めで偶然真値に一致
///    する行があるので絶対 1e-6 の同値許容を足す)、
/// 3. 行の分割 (min_rows / 行チャンク) の差では `to_bits()` 一致。
#[cfg(test)]
mod q6k_q5k_tests {
    use super::*;
    use crate::kquant::dequant_row;
    use std::sync::atomic::Ordering::Relaxed;

    fn pat(i: usize, seed: u32) -> u8 {
        let mut x = (i as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(40_503));
        x ^= x >> 13;
        x = x.wrapping_mul(0x9E37_79B1);
        x ^= x >> 16;
        x as u8
    }

    fn f16b(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_le_bytes()
    }

    /// Q6_K の 1 ブロック (210 B)。ql/qh/scales は任意の決定バイト、d だけ有限値。
    fn q6k_block(seed: u32) -> Vec<u8> {
        let ts = GgmlType::Q6K.type_size();
        let mut b = vec![0u8; ts];
        for i in 0..ts {
            b[i] = pat(i, seed);
        }
        b[208..210].copy_from_slice(&f16b(0.01 + 0.001 * (seed % 7) as f32));
        b
    }

    /// Q5_K の 1 ブロック (176 B)。d / dmin だけ有限値に固定する。
    fn q5k_block(seed: u32) -> Vec<u8> {
        let ts = GgmlType::Q5K.type_size();
        let mut b = vec![0u8; ts];
        for i in 0..ts {
            b[i] = pat(i, seed);
        }
        b[0..2].copy_from_slice(&f16b(0.01));
        b[2..4].copy_from_slice(&f16b(0.005));
        b
    }

    fn qk_weights(ty: GgmlType, k: usize, n: usize, seed: u32) -> Vec<u8> {
        let ts = ty.type_size();
        let nblk = k / ty.blck_size();
        let mut v = Vec::with_capacity(n * nblk * ts);
        for r in 0..n {
            for b in 0..nblk {
                let blk = match ty {
                    GgmlType::Q6K => q6k_block(seed.wrapping_add((r * 131 + b * 17) as u32)),
                    _ => q5k_block(seed.wrapping_add((r * 131 + b * 17) as u32)),
                };
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    /// IQ 系 (down 形の IQ4_NL / Q2_0) の 1 expert ぶん。d だけ有限値に固定する。
    fn iq_w(ty: GgmlType, n_in: usize, n_out: usize) -> Vec<u8> {
        let ts = ty.type_size();
        let nblk = n_in / ty.blck_size();
        let mut v = Vec::with_capacity(n_out * nblk * ts);
        for r in 0..n_out {
            for b in 0..nblk {
                let seed = (r * 131 + b * 17) as u32 + 11;
                let mut blk = vec![0u8; ts];
                blk[0..2].copy_from_slice(&f16b(0.011 + 0.0001 * (b % 13) as f32));
                for (i, q) in blk.iter_mut().enumerate().skip(2) {
                    *q = pat(i, seed);
                }
                v.extend_from_slice(&blk);
            }
        }
        v
    }

    fn xvec(k: usize) -> Vec<f32> {
        (0..k)
            .map(|i| (((i * 31) % 97) as f32 - 48.0) * 0.011)
            .collect()
    }

    /// (1) dequant の to_bits 一致 (one-hot x) + (2) f64 真値誤差は classic 以下 +
    /// (3) 行分割の差でビット一致。Q6_K / Q5_K の両方を通す。
    #[test]
    fn q6k_q5k_fused_dequant_and_f64_accuracy() {
        if !q4k_fused_supported() {
            eprintln!(
                "skip q6k_q5k_fused_dequant_and_f64_accuracy: この CPU には AVX2/FMA が無い (融合経路は選ばれずスカラーへ落ちる)"
            );
            return;
        }
        let _g = moe_test_lock();
        set_q6k_fast_for_test(Some(true));
        set_q5k_fast_for_test(Some(true));

        let q6k_before = Q6K_FUSED_CALLS.load(Relaxed);
        let q5k_before = Q5K_FUSED_CALLS.load(Relaxed);

        for (ty, label) in [(GgmlType::Q6K, "Q6_K"), (GgmlType::Q5K, "Q5_K")] {
            // (1) dequant の to_bits 一致。k=256 (1 ブロック) は全要素、実形
            //     (k=2560) は両端と中間の 11 点を抜く (全要素だと 2560 回の GEMV)。
            for (name, k, n, probes) in [
                (
                    "1 ブロック",
                    256usize,
                    64usize,
                    (0..256usize).collect::<Vec<usize>>(),
                ),
                (
                    "gate 実形",
                    2560usize,
                    128usize,
                    vec![0, 1, 63, 64, 127, 128, 255, 511, 1024, 2047, 2559],
                ),
            ] {
                let blocks = qk_weights(ty, k, n, 11);
                let rb = row_bytes(ty, k).unwrap();
                let ws: Vec<Vec<f32>> = (0..n)
                    .map(|r| dequant_row(ty, &blocks[r * rb..(r + 1) * rb], k))
                    .collect();
                assert!(
                    ws.iter().any(|w| w.iter().any(|v| *v != 0.0)),
                    "{label} {name}: 参照行が全 0 (fixture が壊れた)"
                );
                let mut out = vec![0.0f32; n];
                for i in probes {
                    let mut x = vec![0.0f32; k];
                    x[i] = 1.0;
                    expert_gemv_par_min(ty, &blocks, k, n, &x, &mut out, 64).unwrap();
                    for r in 0..n {
                        let (kv, rw) = (out[r].to_bits(), ws[r][i].to_bits());
                        assert!(
                            kv == rw || (out[r] == 0.0 && ws[r][i] == 0.0),
                            "{label} {name} i={i} row {r}: カーネルの w {} ({kv:#x}) が kquant 参照 {} ({rw:#x}) と違う",
                            out[r],
                            ws[r][i]
                        );
                    }
                }
            }

            // (2) f64 真値との誤差は classic 以下 + (3) 行分割が値を変えない。
            let shapes = [
                ("gate 実形", 2560usize, 640usize),
                ("奇数行", 2560usize, 321usize),
                ("門番未満", 2560usize, 63usize),
                ("1 ブロック", 256usize, 512usize),
            ];
            for (name, k, n) in shapes {
                let blocks = qk_weights(ty, k, n, 13);
                let x = xvec(k);
                let rb = row_bytes(ty, k).unwrap();
                let mut a = vec![0.0f32; n];
                expert_gemv_scalar(ty, &blocks, k, n, &x, &mut a).unwrap();
                assert!(
                    a.iter().any(|v| *v != 0.0),
                    "{label} {name}: 出力が全 0 (経路の生死が分からない)"
                );
                // 真値: dequant 値を f64 で累積したものを f32 に戻す。
                let t: Vec<f32> = (0..n)
                    .map(|r| {
                        let w = dequant_row(ty, &blocks[r * rb..(r + 1) * rb], k);
                        let mut acc = 0.0f64;
                        for (i, wi) in w.iter().enumerate() {
                            acc += *wi as f64 * x[i] as f64;
                        }
                        acc as f32
                    })
                    .collect();
                let d_st = a
                    .iter()
                    .zip(t.iter())
                    .map(|(v, tv)| (v - tv).abs())
                    .fold(0.0f32, f32::max);
                for min_rows in [64usize, PAR_MIN_ROWS] {
                    let mut b = vec![0.0f32; n];
                    expert_gemv_par_min(ty, &blocks, k, n, &x, &mut b, min_rows).unwrap();
                    let d_ft = b
                        .iter()
                        .zip(t.iter())
                        .map(|(v, tv)| (v - tv).abs())
                        .fold(0.0f32, f32::max);
                    // 絶対 1e-6 は「classic が丸めで偶然真値に一致する行」があるための
                    // 同値許容 (P89 と同じ規約)。
                    assert!(
                        d_ft <= d_st + 1e-6,
                        "{label} {name} (min_rows={min_rows}): 融合の f64 真値誤差 {d_ft:.3e} が classic の {d_st:.3e} を超える"
                    );
                    // 行の分割 (min_rows) が値を変えない: [`expert_gemv`] とビット一致。
                    let mut c = vec![0.0f32; n];
                    expert_gemv(ty, &blocks, k, n, &x, &mut c).unwrap();
                    assert_eq!(
                        b.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        c.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        "{label} {name} (min_rows={min_rows}): par_min が expert_gemv とビット不一致"
                    );
                    // 行範囲入口 ([`expert_gemv_any_rows`]) も同じ値 (decode の 1 タスク形)。
                    let mut d = vec![0.0f32; n];
                    expert_gemv_any_rows(ty, &blocks, k, n, 0, n, &x, &mut d).unwrap();
                    assert_eq!(
                        b.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        d.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        "{label} {name}: any_rows が expert_gemv とビット不一致"
                    );
                }
            }
        }

        // 発火の証拠 (「緑 = 通った」ではないので数える)。
        assert!(
            Q6K_FUSED_CALLS.load(Relaxed) > q6k_before,
            "Q6_K 融合カーネルが発火していない"
        );
        assert!(
            Q5K_FUSED_CALLS.load(Relaxed) > q5k_before,
            "Q5_K 融合カーネルが発火していない"
        );
        set_q6k_fast_for_test(None);
        set_q5k_fast_for_test(None);
    }

    /// 退避路: `DENNO_Q6K_FAST=0` / `DENNO_Q5K_FAST=0` でスカラー経路に戻り、
    /// 出力は classic とビット一致する (スカラーそのものになる)。
    #[test]
    fn q6k_q5k_gate_off_falls_back_to_scalar() {
        let _g = moe_test_lock();
        set_q6k_fast_for_test(Some(false));
        set_q5k_fast_for_test(Some(false));
        for ty in [GgmlType::Q6K, GgmlType::Q5K] {
            let (k, n) = (512usize, 9usize);
            let blocks = qk_weights(ty, k, n, 21);
            let x = xvec(k);
            let mut a = vec![0.0f32; n];
            expert_gemv(ty, &blocks, k, n, &x, &mut a).unwrap();
            let mut b = vec![0.0f32; n];
            expert_gemv_scalar(ty, &blocks, k, n, &x, &mut b).unwrap();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a), bits(&b), "{ty:?}: 退避路の出力が classic とビット不一致");
        }
        set_q6k_fast_for_test(None);
        set_q5k_fast_for_test(None);
    }

    /// P93 マイクロベンチ: 選択 expert の m=1 GEMV を実型 × 実形で 1/2/4/8 スレッド。
    ///
    /// 使い方:
    /// ```text
    /// cargo test --release -p denno-engine --lib q6k_q5k_tests::bench_p93 \
    ///   -- --ignored --nocapture --test-threads=1
    /// ```
    /// gate/up 形 (n_in=2560 / n_out=640) は Q4_K / Q6_K / Q5_K、down 形
    /// (n_in=640 / n_out=2560) は IQ4_NL / Q2_0 (本番モデルの実型の組合せ)。
    /// classic ([`expert_gemv_scalar`]) を 1 スレッドの基準に、融合経路
    /// ([`expert_gemv`]、行並列あり) をスレッド数を変えて測る。rep の min を取る。
    #[test]
    #[cfg(target_arch = "x86_64")]
    #[ignore = "P93 マイクロベンチ (実測。通常のテストでは走らせない)"]
    fn bench_p93_decode_expert_gemv_types() {
        use std::hint::black_box;
        use std::time::Instant;

        if !q4k_fused_supported() {
            eprintln!("[bench93] AVX2/FMA が無いので計測しない");
            return;
        }
        set_q6k_fast_for_test(Some(true));
        set_q5k_fast_for_test(Some(true));

        /// 型ごとの 1 expert 重み (実形)。IQ 系は [`iq_expert`] (d だけ有限値)。
        fn weights(ty: GgmlType, n_in: usize, n_out: usize) -> Vec<u8> {
            match ty {
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
                    let ts = ty.type_size();
                    let nblk = n_in / 256;
                    let mut v = Vec::with_capacity(n_out * nblk * ts);
                    for r in 0..n_out {
                        for b in 0..nblk {
                            let seed = (r * 131 + b * 17) as u32 + 5;
                            let mut blk = vec![0u8; ts];
                            for (i, q) in blk.iter_mut().enumerate() {
                                *q = pat(i, seed);
                            }
                            match ty {
                                GgmlType::Q4K => {
                                    blk[0..2].copy_from_slice(&f16b(0.01));
                                    blk[2..4].copy_from_slice(&f16b(0.005));
                                }
                                GgmlType::Q5K => {
                                    blk[0..2].copy_from_slice(&f16b(0.01));
                                    blk[2..4].copy_from_slice(&f16b(0.005));
                                }
                                _ => {
                                    blk[208..210].copy_from_slice(&f16b(0.01));
                                }
                            }
                            v.extend_from_slice(&blk);
                        }
                    }
                    v
                }
                _ => iq_w(ty, n_in, n_out),
            }
        }

        let reps = 7usize;
        let groups: [(&str, (usize, usize), Vec<GgmlType>); 2] = [
            (
                "gate/up 形",
                (2560usize, 640usize),
                vec![GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q5K],
            ),
            (
                "down 形",
                (640usize, 2560usize),
                vec![GgmlType::IQ4Nl, GgmlType::Q2_0],
            ),
        ];
        for (label, (n_in, n_out), tys) in groups {
            for ty in tys {
                let blocks = weights(ty, n_in, n_out);
                let x: Vec<f32> = (0..n_in)
                    .map(|i| ((i as f32) * 0.017).sin() + 0.05 * ((i % 11) as f32))
                    .collect();
                let gb = blocks.len() as f64 / 1e9;
                let mut out = vec![0f32; n_out];

                // classic (スカラー) 1 スレッドの基準。
                let mut sc = f64::INFINITY;
                for _ in 0..reps {
                    let t0 = Instant::now();
                    expert_gemv_scalar(ty, black_box(&blocks), n_in, n_out, black_box(&x), &mut out)
                        .unwrap();
                    sc = sc.min(t0.elapsed().as_secs_f64());
                }
                eprintln!(
                    "[bench93] {label} {ty:?} classic 1T: {:8.1} us {:6.2} GB/s",
                    sc * 1e6,
                    gb / sc
                );

                // 融合経路 (行並列あり) を 1/2/4/8 スレッドで。
                for &t in &[1usize, 2, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(t)
                        .build()
                        .unwrap();
                    let mut best = f64::INFINITY;
                    for rep in 0..reps {
                        let t0 = Instant::now();
                        pool.install(|| {
                            expert_gemv(ty, black_box(&blocks), n_in, n_out, black_box(&x), &mut out)
                                .unwrap();
                        });
                        let d = t0.elapsed().as_secs_f64();
                        black_box(&out);
                        best = best.min(d);
                        let _ = rep;
                    }
                    eprintln!(
                        "[bench93] {label} {ty:?} fused {t}T: {:8.1} us {:6.2} GB/s {:5.2}x (vs classic 1T)",
                        best * 1e6,
                        gb / best,
                        sc / best
                    );
                }

                // decode の 1 タスク (64 行チャンク、1 スレッド) の単位時間
                // (本番の平坦化経路は 1 タスク = 64 行を expert 横断で並べる)。
                let rb = row_bytes(ty, n_in).unwrap();
                let rows = 64usize;
                let mut o64 = vec![0f32; rows];
                expert_gemv_any_rows(ty, &blocks, n_in, n_out, 0, rows, &x, &mut o64).unwrap();
                let mut best64 = f64::INFINITY;
                for _ in 0..reps {
                    let t0 = Instant::now();
                    expert_gemv_any_rows(ty, &blocks, n_in, n_out, 0, rows, &x, &mut o64).unwrap();
                    best64 = best64.min(t0.elapsed().as_secs_f64());
                }
                black_box(&o64);
                eprintln!(
                    "[bench93]   64 行チャンク 1T: {:7.2} us/タスク ({:.2} GB/s)",
                    best64 * 1e6,
                    (rows * rb) as f64 / 1e9 / best64
                );
            }
        }
        set_q6k_fast_for_test(None);
        set_q5k_fast_for_test(None);
    }
}
