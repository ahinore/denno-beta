//! P-MOE-F4: Flash-Next (`qwen4exp`) の full attention 層 (12 層) を dense 経路で実装する。
//!
//! 出典: llama.cpp `src/models/qwen4exp.cpp` (commit `d854d98`、MIT License,
//! Copyright (c) 2023-2026 The ggml authors) の `build_layer_attn` (1014-1100 行) と
//! `src/ggml/src/ggml-cpu/ggml-cpu.c` の `rotate_pairs` / `ggml_mrope_cache_init`。
//! 本ファイルは Rust による再実装であり、逐語コピーは含まない。
//!
//! # 担当範囲
//!
//! `(il + 1) % full_attention_interval == 0` の 12 層 (3, 7, ..., 47) を
//! dense GQA + 出力ゲートで回す。
//!
//! 参照実装は `compress_ratios[il] > 0` のときだけ `build_qsa_sel` を通す。
//! ここでは既定で dense 側 (`build_attn`) を回し、`DENNO_QSA=1` のときだけ
//! [`crate::model::qwen4exp_qsa::QsaState`] の選択結果を
//! [`AttnLayer::attend_visible`] に食わせる (G2)。選択の継ぎ目は
//! [`AttnLayer::norm_rope_q`] の後・[`AttnLayer::attend`] の前。
//! `DENNO_QSA` が未設定 / 0 なら indexer のテンソルは読まない (dense 経路そのまま)。
//!
//! ssm 層 (`il % 4 != 3`) は [`FullAttn::forward`] が「担当外」を返す
//! (F2 の [`crate::model::qwen4exp_ssm::SsmLayer`] と組み合わせるのは F5)。
//!
//! # 数値の契約 (参照実装との対応)
//!
//! 1. `attn_q.weight` は q と gate の融合で、head h の `2 * head_dim` 要素のうち
//!    先頭 `head_dim` が q、後半 `head_dim` が gate。`build_layer_attn` の
//!    `Qcur` / `gate` の `ggml_view_3d` (1034 行 / 1052 行) は
//!    `nb1 = elem * n_embd_head * 2` で offset が 0 と `elem * n_embd_head` なので、
//!    head ストライドは `2 * head_dim`。
//! 2. q は head_dim ごとに RMS 正規化してから `attn_q_norm` を掛ける (1039 行)。
//!    k も同じ (`attn_k_norm`、1049 行)。**gate は正規化しない** (生のまま sigmoid)。
//! 3. rope は q と k の先頭 `n_rot` 次元だけ (1062 行 / 1068 行の `ggml_rope_multi`)。
//!    **テキストのみの入力では M-RoPE の 3 軸が同じ位置を指す**ので `sections` は
//!    実質効かず、通常の rope と等価になる。等価性は [`rope_neox_partial`] と
//!    [`rope_mrope_partial`] のビット一致でテストに固定してある。
//!    回転は NeoX 方式 = 対 `(j, j + n_rot/2)`。ggml の `rotate_pairs` は
//!    NEOX / MROPE / IMROPE のいずれでも `n_offset = n_dims/2` で呼ばれる
//!    (`ggml_compute_forward_rope_flt` の 6523-6529 行)。`GGML_ROPE_TYPE_NORMAL`
//!    だけが `n_offset = 1` だが、`ggml_rope_multi` は sections を伴う
//!    MROPE / IMROPE 経路なのでここでは選ばれない。
//! 4. attention は GQA (q head h → kv head `h * n_head_kv / n_head`)、
//!    score = `dot * (1/sqrt(head_dim))` (1078 行の `kq_scale`)、softmax は
//!    max 引きの f32 逐次、出力は j 昇順の逐次加算。
//! 5. 出力ゲートは **`attn_output` の手前** で掛ける。参照実装の順は
//!    `cur = ggml_mul(attn, ggml_sigmoid(gate))` (1089 / 1092 行) →
//!    `build_lora_mm(wo, cur)` (1095 行) なので、掛ける相手は
//!    `head_dim * n_head` の連結ベクトル (2560 次元ではない)。
//!
//! # 重みの持ち方
//!
//! `attn_q` / `attn_k` / `attn_v` / `attn_output` は量子化ブロックのまま
//! [`GgufLinear`] で持つ (f32 へ展開しない)。`attn_q_norm` / `attn_k_norm`
//! (各 `[head_dim]` = 1 KB) だけ f32 常駐。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};

use crate::gguf::GgufFile;
use crate::kquant::GgmlType;
use crate::model::linear_gguf::{FusedLinear, GgufLinear};
use crate::model::qwen4exp::{
    gemv_batch, one, q4prof, LayerAttn, LayerKind, Qwen4ExpError, Qwen4ExpParams, SeqState,
    SpecFullSnap,
};
use crate::model::qwen4exp_qsa::QsaState;
use crate::quant::WeightBlocks;
use crate::tensor::{qknorm_rows_inplace, softmax};

/// 出力ゲートの sigmoid (`expf` = f32 の指数関数)。
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// 部分 RoPE (NeoX 方式)。各 head の先頭 `n_rot` 次元の対 `(j, j + n_rot/2)` を
/// 角度 `theta_j = pos * freq_base^(-2j/n_rot)` で回す。`n_rot..head_dim` は触らない。
///
/// 演算列は `x0 * c - x1 * s` / `x0 * s + x1 * c` の順 (左から)。
/// `cos` / `sin` は f32 の [`f32::cos`] / [`f32::sin`] (= `cosf` / `sinf`)。
///
/// 角度は対ごとに `pos * theta^(-2j/n_rot)` を `powf` で出す (リポジトリの
/// `tensor::rope_row` / `qwen35::rope_partial_interleaved` と同じ式・同じ順)。
/// ggml は `theta_scale = powf(freq_base, -2/n_dims)` を 1 回だけ出して
/// 対ごとに掛けていくので、角度の下位ビットが 1 ULP ずれうる。実機の
/// アンカー比較で差が出たら、ここを掛け算の連鎖に置き換える (テストの
/// 期待値も同じ列で作る)。
pub fn rope_neox_partial(
    x: &mut [f32],
    heads: usize,
    dh: usize,
    n_rot: usize,
    pos: usize,
    theta: f32,
) {
    // 周波数底が不正 (0 以下・NaN) なら `theta.powf(負)` が inf になり
    // `pos * inf` = NaN を生む。回転しない (恒等) に倒して有限性を守る。
    // 実モデルの rope_theta は常に正なので production では発火しない。
    if !(theta > 0.0) {
        return;
    }
    // 回転次元が head 次元を超える不正形状では、対 (j, j + n_rot/2) の
    // 後半が head の外 (次 head / バッファ末尾) を読み書きして panic する。
    // 実形状は n_rot <= dh なので、超えた分だけ dh に丸めて安全に有界に倒す
    // (正常入力の数値は不変)。
    let n_rot = n_rot.min(dh);
    // half が表の上限を超える形だけ従来版に落とす (実形状の n_rot は 64 = half 32)。
    if rope_tab_on() && n_rot / 2 <= ROPE_TAB_MAX {
        rope_neox_partial_tab(x, heads, dh, n_rot, pos, theta);
    } else {
        rope_neox_partial_serial(x, heads, dh, n_rot, pos, theta);
    }
}

/// 表の上限 (対の本数)。`n_rot <= 2 * ROPE_TAB_MAX` まで表引き版を使う。
const ROPE_TAB_MAX: usize = 128;

/// 表引き (`DENNO_PF_ATT_ROPE_TAB=0` で従来版・既定 ON)。A/B 用。
static ROPE_TAB: OnceLock<AtomicBool> = OnceLock::new();

fn rope_tab_on() -> bool {
    ROPE_TAB
        .get_or_init(|| AtomicBool::new(denno_telemetry::env_parse::bool_or(std::env::var("DENNO_PF_ATT_ROPE_TAB").ok().as_deref(), true)))
        .load(AtomicOrdering::Relaxed)
}

/// 従来版 (基準実装): 対ごとの `powf` / `cos` / `sin` を **head ごとに** 払い直す。
///
/// 実形状 (heads 24 / half 32) では 1 トークンあたり 768 回の超越関数になる。
/// 値の基準なので消さず、`DENNO_PF_ATT_ROPE_TAB=0` とテストの比較対象に残す。
fn rope_neox_partial_serial(
    x: &mut [f32],
    heads: usize,
    dh: usize,
    n_rot: usize,
    pos: usize,
    theta: f32,
) {
    let half = n_rot / 2;
    let posf = pos as f32;
    for h in 0..heads {
        let base = h * dh;
        for j in 0..half {
            let ang = posf * theta.powf(-2.0 * j as f32 / n_rot as f32);
            let (c, s) = (ang.cos(), ang.sin());
            let x0 = x[base + j];
            let x1 = x[base + half + j];
            x[base + j] = x0 * c - x1 * s;
            x[base + half + j] = x0 * s + x1 * c;
        }
    }
}

/// 表引き版: 角度 `pos * theta^(-2j/n_rot)` と `cos` / `sin` は **head に
/// 依存しない**ので、対ごとに 1 回だけ出して全 head で使い回す。
///
/// 1 要素の演算列 (`x0*c - x1*s` / `x0*s + x1*c`、左から) と角度の式は
/// 従来版と同一の式・同一の f32 演算なので、出力はビット一致する
/// (テスト `rope_tab_matches_serial_bitexact`)。
fn rope_neox_partial_tab(
    x: &mut [f32],
    heads: usize,
    dh: usize,
    n_rot: usize,
    pos: usize,
    theta: f32,
) {
    let half = n_rot / 2;
    if half == 0 {
        return;
    }
    let posf = pos as f32;
    // (c, s) の表。half <= ROPE_TAB_MAX は呼び出し側で保証済み。
    let mut cs = [0f32; ROPE_TAB_MAX * 2];
    for j in 0..half {
        let ang = posf * theta.powf(-2.0 * j as f32 / n_rot as f32);
        cs[j * 2] = ang.cos();
        cs[j * 2 + 1] = ang.sin();
    }
    for h in 0..heads {
        let base = h * dh;
        for j in 0..half {
            let (c, s) = (cs[j * 2], cs[j * 2 + 1]);
            let x0 = x[base + j];
            let x1 = x[base + half + j];
            x[base + j] = x0 * c - x1 * s;
            x[base + half + j] = x0 * s + x1 * c;
        }
    }
}

/// M-RoPE (IMRoPE) 版。[`rope_neox_partial`] と同じ回転で、**対ごとに使う位置**
/// だけを `sections` で切り替える (ggml `ggml_mrope_cache_init` の `is_imrope`
/// 分岐と同じ規則)。
///
/// `sections = [t, h, w, e]`、`sector = j % (t + h + w + e)` として
/// - `sector % 3 == 1 && sector < 3t'` → h 軸
/// - `sector % 3 == 2 && sector < 3w'` → w 軸
/// - `sector % 3 == 0 && sector < 3t'` → t 軸
/// - それ以外 → 追加軸 (e)
///
/// テキストのみの入力では `pos_t == pos_h == pos_w` なので、どの分岐でも同じ
/// 角度になり [`rope_neox_partial`] とビット一致する (テストで固定)。
/// この関数はその等価性の証明用で、本番経路 ([`AttnLayer::norm_rope_q`]) は
/// [`rope_neox_partial`] を呼ぶ。
pub fn rope_mrope_partial(
    x: &mut [f32],
    heads: usize,
    dh: usize,
    n_rot: usize,
    sections: [u32; 4],
    pos_t: usize,
    pos_h: usize,
    pos_w: usize,
    pos_e: usize,
    theta: f32,
) {
    // 周波数底が不正 (0 以下・NaN) なら `theta.powf(負)` が inf になり
    // `pos * inf` = NaN を生む。回転しない (恒等) に倒して有限性を守る。
    if !(theta > 0.0) {
        return;
    }
    // 回転次元が head 次元を超える不正形状で head の外を触らないよう丸める
    // (実形状は n_rot <= dh。正常入力の数値は不変)。
    let n_rot = n_rot.min(dh);
    let half = n_rot / 2;
    let s: [usize; 4] = [
        sections[0] as usize,
        sections[1] as usize,
        sections[2] as usize,
        sections[3] as usize,
    ];
    let sect_dims = s[0] + s[1] + s[2] + s[3];
    for h in 0..heads {
        let base = h * dh;
        for j in 0..half {
            let sector = if sect_dims == 0 { 0 } else { j % sect_dims };
            let pos = if sector % 3 == 1 && sector < 3 * s[1] {
                pos_h
            } else if sector % 3 == 2 && sector < 3 * s[2] {
                pos_w
            } else if sector % 3 == 0 && sector < 3 * s[0] {
                pos_t
            } else {
                pos_e
            };
            let ang = pos as f32 * theta.powf(-2.0 * j as f32 / n_rot as f32);
            let (c, sn) = (ang.cos(), ang.sin());
            let x0 = x[base + j];
            let x1 = x[base + half + j];
            x[base + j] = x0 * c - x1 * sn;
            x[base + half + j] = x0 * sn + x1 * c;
        }
    }
}

// ---------------------------------------------------------------------------
// KV キャッシュ
// ---------------------------------------------------------------------------

/// full attention 層の KV キャッシュ。層ごとに `[pos][n_head_kv][head_dim]` を
/// 平坦に持つ (行 = `n_head_kv * head_dim`)。
///
/// 容量は `max_ctx` で固定し、超過は**エラー**にする (黙って捨てない)。
/// 領域は push のたびに必要長まで伸ばすので、ロード時に
/// `max_ctx * 層数 * 2 * row * 4 B` を確保しない。
pub struct AttnCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: Vec<usize>,
    n_head_kv: usize,
    head_dim: usize,
    max_ctx: usize,
    /// task 133: このキャッシュの一意な ID (プロセス内で単調増加)。
    /// GPU ミラー (cuda::q4_attn_decode) の鍵にする。作り直しで ID が変わるので、
    /// 同じアドレスに別のキャッシュが載っても古いミラーを引かない。
    id: u64,
    /// task 133: 層ごとの内容世代。**行の中身が別物になった**ときだけ進める
    /// (`clear` / `clear_all` / `truncate_layer`)。push は追記なので進めない。
    /// GPU ミラーは gen が変わった層を全行 H2D し直す。
    gen: Vec<u64>,
}

/// task 133: [`AttnCache`] の ID 採番 (1 始まり。0 は「未設定」に使わない)。
static NEXT_ATTN_CACHE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl AttnCache {
    /// `n_layer` 層ぶんの空きを作る。`max_ctx == 0` は不正。
    pub fn new(n_layer: usize, n_head_kv: usize, head_dim: usize, max_ctx: usize) -> Result<Self> {
        if n_head_kv == 0 || head_dim == 0 {
            bail!("AttnCache: n_head_kv={n_head_kv}, head_dim={head_dim} は不正");
        }
        if max_ctx == 0 {
            bail!("AttnCache: max_ctx=0 は不正 (容量が無い)");
        }
        Ok(Self {
            k: vec![Vec::new(); n_layer],
            v: vec![Vec::new(); n_layer],
            len: vec![0; n_layer],
            n_head_kv,
            head_dim,
            max_ctx,
            id: NEXT_ATTN_CACHE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            gen: vec![0; n_layer],
        })
    }

    /// task 133: GPU ミラーの鍵にする一意な ID (プロセス内で単調増加)。
    pub fn id(&self) -> u64 {
        self.id
    }

    /// task 133: 層 `layer` の内容世代。`clear` / `clear_all` / `truncate_layer`
    /// で進む (行の中身が別物になった合図)。
    pub fn gen(&self, layer: usize) -> Result<u64> {
        self.gen
            .get(layer)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("AttnCache: 層 {layer} は範囲外 (n_layer = {})", self.gen.len()))
    }

    /// 1 位置ぶんの行長 = `n_head_kv * head_dim`
    pub fn row(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    /// task 206: KV のヘッド数 (層を作り直すときに使う)。
    pub fn n_head_kv(&self) -> usize {
        self.n_head_kv
    }
    /// task 206: 1 ヘッドの次元 (層を作り直すときに使う)。
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    /// task 206: 確保している k/v のバイト数 (容量ベース。len より大きいことがある)。
    pub fn bytes(&self) -> usize {
        let k: usize = self.k.iter().map(|v| v.capacity()).sum();
        let v: usize = self.v.iter().map(|v| v.capacity()).sum();
        (k + v) * std::mem::size_of::<f32>()
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn n_layer(&self) -> usize {
        self.len.len()
    }
    /// 積まれている位置数
    pub fn len(&self, layer: usize) -> Result<usize> {
        self.len
            .get(layer)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("AttnCache: 層 {layer} は範囲外 (n_layer = {})", self.len.len()))
    }
    /// 層ごとの積まれている位置数 (P109: spec スナップショット用)。
    pub fn lens(&self) -> &[usize] {
        &self.len
    }
    pub fn is_empty(&self, layer: usize) -> Result<bool> {
        Ok(self.len(layer)? == 0)
    }

    /// 層 `layer` の k (`len * row` 要素)。
    pub fn k(&self, layer: usize) -> Result<&[f32]> {
        let n = self.len(layer)?;
        Ok(&self.k[layer][..n * self.row()])
    }
    /// 層 `layer` の v (`len * row` 要素)。
    pub fn v(&self, layer: usize) -> Result<&[f32]> {
        let n = self.len(layer)?;
        Ok(&self.v[layer][..n * self.row()])
    }

    /// 末尾に 1 位置ぶん積む。`k` / `v` は `row()` 要素ちょうど。
    pub fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let row = self.row();
        let n = self.len(layer)?;
        if k.len() != row || v.len() != row {
            bail!(
                "AttnCache::push: 層 {layer} の k/v 長 {} / {} が row = {row} と違う",
                k.len(),
                v.len()
            );
        }
        if n >= self.max_ctx {
            bail!(
                "AttnCache::push: 層 {layer} が容量 max_ctx = {} に達した (明示的に clear すること)",
                self.max_ctx
            );
        }
        let need = (n + 1) * row;
        if self.k[layer].len() < need {
            self.k[layer].resize(need, 0.0);
            self.v[layer].resize(need, 0.0);
        }
        self.k[layer][n * row..need].copy_from_slice(k);
        self.v[layer][n * row..need].copy_from_slice(v);
        self.len[layer] = n + 1;
        Ok(())
    }

    /// task 393: `n` 位置ぶんをまとめて積む (`push` を `n` 回呼ぶのと同じ結果)。
    ///
    /// `push` は 1 位置ごとに `len` / `row` を引いて 1 KB ずつ写すので、
    /// prefill の full 層 (14k で 12 層 x 7 チャンク x 2,048 位置 = 17 万回) では
    /// 呼び出しと小さな `copy_from_slice` の固定費が積み上がる。ここでは
    /// **1 回の `copy_from_slice`** で `n * row` 要素を写す (値も順序も同じ)。
    /// `k` / `v` は先頭 `n * row` 要素だけ読む。
    pub fn push_many(&mut self, layer: usize, k: &[f32], v: &[f32], n: usize) -> Result<()> {
        let par = if pf_kv_push_par_on() {
            rayon::current_num_threads().clamp(1, 16)
        } else {
            1
        };
        self.push_many_opts(
            layer,
            k,
            v,
            n,
            pf_kv_noresize_on(),
            par,
            pf_kv_reserve_on(),
        )
    }

    /// task 561: テスト用に層の確保済み容量 (要素数) を返す。
    #[cfg(test)]
    pub(crate) fn kv_capacity(&self, layer: usize) -> usize {
        self.k.get(layer).map(|v| v.capacity()).unwrap_or(0)
    }

    /// task 505: [`Self::push_many`] の中身。ゲートを引数で受ける
    /// (テストが両方の値を渡して同じバイト列になることを確かめる)。
    ///
    /// `noresize` のときは伸ばすときにゼロ埋めをしない (`extend_from_slice`)。
    /// `par > 1` のときは写しを rayon で分ける。どちらも入るバイト列は同じ。
    /// `reserve` のときは層に初めて積むときに容量を先に確保する (task 561)。
    fn push_many_opts(
        &mut self,
        layer: usize,
        k: &[f32],
        v: &[f32],
        n: usize,
        noresize: bool,
        par: usize,
        reserve: bool,
    ) -> Result<()> {
        let row = self.row();
        let cur = self.len(layer)?;
        if n == 0 {
            return Ok(());
        }
        let src = n * row;
        if k.len() < src || v.len() < src {
            bail!(
                "AttnCache::push_many: 層 {layer} の k/v 長 {} / {} が {src} (n = {n} x row = {row}) より短い",
                k.len(),
                v.len()
            );
        }
        if cur + n > self.max_ctx {
            bail!(
                "AttnCache::push_many: 層 {layer} が容量 max_ctx = {} を超える ({cur} + {n})",
                self.max_ctx
            );
        }
        let need = (cur + n) * row;
        {
            let _s = crate::model::q4ledger::sub(crate::model::q4ledger::SUB_PF_KVPUSH);
            // task 561: 層に初めて積むときだけ、容量を先に確保する
            // (realloc の写し直しと、捨てた領域を踏み直すフォルトを消す)。
            if reserve && cur == 0 {
                let rows = self.max_ctx.min(PF_KV_RESERVE_MAX_ROWS);
                kv_reserve_capacity(&mut self.k[layer], rows, row);
                kv_reserve_capacity(&mut self.v[layer], rows, row);
                if pf_kv_hpage_on() {
                    kv_hpage_advise(&self.k[layer]);
                    kv_hpage_advise(&self.v[layer]);
                }
            }
            if noresize {
                kv_push_noresize(&mut self.k[layer], &k[..src], cur * row, row, n, par);
                kv_push_noresize(&mut self.v[layer], &v[..src], cur * row, row, n, par);
            } else {
                if self.k[layer].len() < need {
                    self.k[layer].resize(need, 0.0);
                    self.v[layer].resize(need, 0.0);
                }
                let (k0, v0) = (cur * row, cur * row);
                kv_push_rows(&mut self.k[layer][k0..need], &k[..src], par);
                kv_push_rows(&mut self.v[layer][v0..need], &v[..src], par);
            }
        }
        self.len[layer] = cur + n;
        Ok(())
    }

    /// 層 `layer` を空にする (確保済みの領域は残す)。
    pub fn clear(&mut self, layer: usize) -> Result<()> {
        self.len(layer)?;
        self.len[layer] = 0;
        // task 133: 行の中身が別物になった (GPU ミラーは全行を H2D し直す)。
        self.gen[layer] = self.gen[layer].wrapping_add(1);
        Ok(())
    }

    /// 全層を空にする。
    pub fn clear_all(&mut self) {
        for (n, g) in self.len.iter_mut().zip(self.gen.iter_mut()) {
            *n = 0;
            *g = g.wrapping_add(1);
        }
    }

    /// 層 `layer` の長さを `len` に戻す (P109: spec decode の巻き戻し用)。
    ///
    /// KV は push でしか伸びないので、長さを戻すだけで領域は壊れない
    /// (次の push が同じ位置に上書きする)。`len` が現在長を超えるのは
    /// 呼び出し側のバグ (エラーにする。黙って伸ばさない)。
    pub fn truncate_layer(&mut self, layer: usize, len: usize) -> Result<()> {
        let cur = self.len(layer)?;
        if len > cur {
            bail!(
                "AttnCache::truncate_layer: 層 {layer} の戻し先 {len} が現在長 {cur} を超える"
            );
        }
        self.len[layer] = len;
        if len != cur {
            // task 133: 同じ位置に次の push が別の行を書く → ミラーは全行し直し。
            self.gen[layer] = self.gen[layer].wrapping_add(1);
        }
        Ok(())
    }
}

/// task 210: cache が消えたら GPU ミラーも返す。
///
/// ミラー (`cuda::q4_attn_decode` / `q4_attn_prefill`) は `id` を鍵にした LRU で、
/// 上限まで残る。task 206 の文脈の差し替えは空の cache を新しい `id` で作り、
/// 置き換えのリクエストがそれを使うので、放っておくと死んだ cache のミラーが
/// リクエストごとに 1 本ずつ溜まる (lab t209a の 14k で 384 MiB)。
impl Drop for AttnCache {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if crate::cuda::attn_mirror_forget_on() {
            crate::cuda::q4_attn_mirror_forget(self.id);
        }
    }
}

// ---------------------------------------------------------------------------
// task 393: full 層 KV のホストミラーへの積み方 (`DENNO_PF_KV_BULK`)
// ---------------------------------------------------------------------------
//
// 14k cold prefill の `[q4ledger-pf]` では `full` が wall 1,140.4 ms / cpu 655.1 ms
// / exposed 501.6 ms で、CPU の内訳は「チャンクごとに `vec![0f32; nt*kv]` を 2 本
// 作る」(12 層 x 7 チャンク x 8 MB = 672 MB の新しいページ) と「pinned から
// `ks`/`vs` へ写す」(689 MB) と「2,048 回の `AttnCache::push`」(689 MB を 2 KB
// ずつ) だった。ここでは **積み方だけ**を変える:
//
// - k / v の一時バッファをスレッド局所で使い回す (grow-only)
// - pinned の保留をそのまま `push_many` で 1 回の `copy_from_slice` にする
//
// デバイスへ渡るバイト列・ホストミラーのバイト列・積む順序は同じ (md5 は動かない)。

/// task 393: `DENNO_PF_KV_BULK` の env 名。
pub const PF_KV_BULK_ENV: &str = "DENNO_PF_KV_BULK";

/// 未設定のときの既定 (**lab で採ったので on**)。`=0` で切り戻す。
///
/// 実測 (lab t393a / t393b、model=flash-next-UD-IQ3_XXS、depth8k、2 ラウンドずつ):
/// 3,826 の `full` 段が wall 134.2-138.5 -> 126.8-129.6 ms (-3.4% / -7.9% /
/// -7.0% / -7.2% の 4 サンプル)。14k は 881.7 -> 880.5 ms (差なし)。
/// 壁は 3,826 で -0.1% / -0.5%、14k で ±0.1%。decode と md5 は全 COND 不変。
pub const DEFAULT_PF_KV_BULK: bool = true;

/// [`PF_KV_BULK_ENV`] の解釈 (未設定・空は [`DEFAULT_PF_KV_BULK`])。
pub(crate) fn pf_kv_bulk_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_PF_KV_BULK,
    }
}

/// KV をまとめて積むか (プロセスで 1 回だけ env を読む)。
pub(crate) fn pf_kv_bulk_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_kv_bulk_from_value(std::env::var(PF_KV_BULK_ENV).ok().as_deref()))
}

// ---------------------------------------------------------------------------
// task 505: ミラーへの積み方 (ゼロ埋めをやめる / 写しを分ける)
// ---------------------------------------------------------------------------
//
// 14k cold prefill の `[q4ledger-pf]` は `full` 段の cpu 列が 502 ms
// (壁 5.71 s の 8.8%) で、その大半が `AttnCache::push_many` の写しだった
// (P369 の注記: 689 MB を 2.3 GB/s)。`push_many` は伸ばすときに
// `resize(need, 0.0)` で新しい領域をゼロ埋めしてから `copy_from_slice` で
// 上書きするので、**同じページを 2 回**書いていた (新しいページはフォルトの
// コストも 2 倍)。`DENNO_PF_KV_NORESIZE` ではインプレースで書ける範囲を
// `copy_from_slice`、足りない末尾だけ `extend_from_slice` にする
// (キャッシュに入るバイト列は同じ。値も順序も変わらない)。

/// task 505: `DENNO_PF_KV_NORESIZE` の env 名。
pub const PF_KV_NORESIZE_ENV: &str = "DENNO_PF_KV_NORESIZE";

/// 未設定のときの既定 (**lab で採ったので on**)。切り戻しは `=0` / `off`。
///
/// 実測 (GPU ラボ、`MODEL=flash-next-UD-IQ3_XXS`、depth8k、PROFILE=1):
///
/// | 段 | run / COND | 3,826 cold | 14k cold |
/// | --- | --- | --- | --- |
/// | `full` 段の壁 | t505b b / nz | 109.9 / **105.0** ms | 868.0 / **780.9** ms |
/// | `full` 段の壁 | t505c b / np / b2 | 108.5 / **95.5** / 108.9 ms | 840.3 / **782.8** / 831.6 ms |
/// | `kv_push` | t505c b / np / b2 | 29.6 / **16.6** / 30.0 ms | 305.0 / **241.0** / 284.7 ms |
///
/// 3,826 は 2 ラウンドとも同じ向き (108.3-108.9 -> 95.5-95.6)、14k も
/// (-6.9% / -6.7%)。壁時計は動かない (3,826 は 1.88 s で全 COND 同じ、
/// 14k は 5.02-5.07 s が COND の位置で動く) — 段の勝ちだけを採った。
/// デバイスへ渡るバイト列・ホストのキャッシュの中身は従来と同一 (md5 全 SAME)。
pub const DEFAULT_PF_KV_NORESIZE: bool = true;

/// [`PF_KV_NORESIZE_ENV`] の解釈 (未設定・空は既定、明示的な偽値だけ off)。
pub fn pf_kv_noresize_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_PF_KV_NORESIZE,
    }
}

/// ゼロ埋めせずに積むか (プロセスで 1 回だけ env を読む)。
pub(crate) fn pf_kv_noresize_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_kv_noresize_from_value(std::env::var(PF_KV_NORESIZE_ENV).ok().as_deref()))
}

/// task 505: `DENNO_PF_KV_PUSH_PAR` の env 名。ミラーへの写しを rayon で分ける。
pub const PF_KV_PUSH_PAR_ENV: &str = "DENNO_PF_KV_PUSH_PAR";

/// 未設定のときの既定 (task 553 の lab t553a/b で採ったので on)。
///
/// 実測 (depth8k、PROFILE=1、`MODEL=flash-next-UD-IQ3_XXS`、同じ run の b/b2 と対)。
/// `full` 段の `kv_push` (14k は 689 MB、3,826 は 188 MB の写し):
///
/// | run / COND | 3,826 | 14k |
/// | --- | ---: | ---: |
/// | t553a b / np | 25.2-26.0 / **16.6-18.3** ms | 239.1 / **199.3** ms |
/// | t553b b / np | 25.5-25.7 / **16.8-18.3** ms | 249.2 / **202.7** ms |
/// | t553b b / kvdnp | 25.5-25.7 / **15.0-15.6** ms | 249.2 / **226.5** ms |
///
/// 値・順序・md5 は全 COND で SAME。切り戻しは `DENNO_PF_KV_PUSH_PAR=0`。
pub const DEFAULT_PF_KV_PUSH_PAR: bool = true;

/// [`PF_KV_PUSH_PAR_ENV`] の解釈 (未設定・空は既定、明示的な偽値だけ off)。
pub fn pf_kv_push_par_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_PF_KV_PUSH_PAR,
    }
}

/// 写しを分けるか (プロセスで 1 回だけ env を読む)。
pub(crate) fn pf_kv_push_par_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_kv_push_par_from_value(std::env::var(PF_KV_PUSH_PAR_ENV).ok().as_deref()))
}

/// task 505: 1 本の写しを `par` 本に割る (分割の境目は要素数だけで決まる)。
fn kv_push_rows(dst: &mut [f32], src: &[f32], par: usize) {
    debug_assert!(dst.len() <= src.len());
    if par > 1 && dst.len() >= KV_PUSH_PAR_MIN {
        let per = dst.len().div_ceil(par).max(1);
        use rayon::prelude::*;
        dst.par_chunks_mut(per).enumerate().for_each(|(i, d)| {
            let o = i * per;
            d.copy_from_slice(&src[o..o + d.len()]);
        });
    } else {
        dst.copy_from_slice(&src[..dst.len()]);
    }
}

/// この要素数未満は 1 本で写す (rayon の分割コストが見合わない)。
const KV_PUSH_PAR_MIN: usize = 1 << 18;

// ---------------------------------------------------------------------------
// task 561: 14k cold の `full` 段の `kv_push` (689 MB の写し) を安くする 2 つの案
// ---------------------------------------------------------------------------
//
// 台帳 (t557c b_1 の c8000_cold、14,018 トークン) では `full` が
// wall 785.4 / gpu_busy 553.6 / exposed 231.8 ms で、CPU の内訳は
// `kv_wait=87.9` + `kv_push=290.6`。689 MB を 2.37 GB/s でしか書けていない
// (同じホストの単発 memcpy は 15 GB/s)。伸ばす経路が **14 チャンク x 12 層**で
// 毎回 `reserve` して倍々に realloc し、古い領域を捨てて新しいページを踏み直す
// のが疑わしい (ページのフォルトは要求中に 470k 回)。ここでは 2 つを別ゲートにする:
//
// - `DENNO_PF_KV_RESERVE` (**既定 on**): 層に初めて積むとき (`cur == 0`) に容量を
//   `min(max_ctx, 32,768) * row` まで確保する。**アドレス空間だけ**で、ページは
//   書いた分しか触らない (max_ctx まで確保しない元の方針は変えない)。
//   realloc の写し直しとフォルトの踏み直しが消える。値・順序は変わらない。
// - `DENNO_PF_KV_HPAGE` (既定 off): その確保した領域に `madvise(MADV_HUGEPAGE)`
//   を 1 回かける (このホストの THP は `madvise`)。値は変わらない。
//
// 実測 (lab t561a、depth8k、PROFILE=1、x0/b/r/rh/b2 を 1 つの run で、各 COND 2 周):
//
// | 段 / 内訳 | 3,826 cold b (2 周) | r | rh |
// | --- | --- | --- | --- |
// | `full` 段の壁 | 53.2 / 50.6 (b2 52.8 / 50.6) ms | **46.1 / 44.6** | **45.0 / 44.8** |
// | `kv_push` | 15.0 / 13.5 (b2 15.7 / 13.5) | **9.3 / 9.6** | **10.0 / 9.3** |
// | `kv_realloc` | 48 回 (188.1 MB) | **0** | **0** |
//
// 3,826 の `full` 段は **-12% (2 ラウンドとも)**。14k cold では `full` の壁が
// 708.7 (b) / 715.6 (r) / 710.5 (rh) / 709.0 (b2) で**動かない** が、
// `kv_push` は 224.4 -> 108.9 ms (-51%)、`kv_wait` は 88.7 -> 87.4 で不変。
// 14k は **CPU が GPU の裏に完全に隠れている** (full の gpu_busy 553.3 対 cpu 407.0)
// ので、CPU を減らしても壁は動かない。3,826 は段が短く CPU が露出するため効く。
// `DENNO_PF_KV_HPAGE` は -51% -> -54% で差は noise の内側 (既定 off のまま)。
// md5 は全 COND x 全 6 文脈 SAME、errors 0、text sane。

/// task 561: `DENNO_PF_KV_RESERVE` の env 名。
pub const PF_KV_RESERVE_ENV: &str = "DENNO_PF_KV_RESERVE";

/// 未設定のときの既定 (**lab t561a で採ったので on**)。切り戻しは `=0`。
///
/// 3,826 cold の `full` 段が 53.2/50.6 -> 46.1/44.6 ms (-12%、2 ラウンド)、
/// `kv_push` が 15.0/13.5 -> 9.3/9.6 ms、realloc が 48 -> 0 回。
/// 14k cold は `full` の壁が動かない (CPU が GPU に隠れている) が悪くもならない。
pub const DEFAULT_PF_KV_RESERVE: bool = true;

/// [`PF_KV_RESERVE_ENV`] の解釈 (未設定・空は既定、明示的な真値だけ on)。
pub fn pf_kv_reserve_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_PF_KV_RESERVE,
    }
}

/// 初回に容量まで確保するか (プロセスで 1 回だけ env を読む)。
pub(crate) fn pf_kv_reserve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_kv_reserve_from_value(std::env::var(PF_KV_RESERVE_ENV).ok().as_deref()))
}

/// task 561: `DENNO_PF_KV_HPAGE` の env 名。
pub const PF_KV_HPAGE_ENV: &str = "DENNO_PF_KV_HPAGE";

/// 未設定のときの既定 (**lab t561a で reserve との差が noise だったので off**)。
pub const DEFAULT_PF_KV_HPAGE: bool = false;

/// [`PF_KV_HPAGE_ENV`] の解釈 (未設定・空は既定、明示的な真値だけ on)。
pub fn pf_kv_hpage_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_PF_KV_HPAGE,
    }
}

/// 2 MB ページを頼むか (プロセスで 1 回だけ env を読む)。
pub(crate) fn pf_kv_hpage_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_kv_hpage_from_value(std::env::var(PF_KV_HPAGE_ENV).ok().as_deref()))
}

/// 先に確保する行数の上限 (`max_ctx` が大きくても VA を取りすぎない)。
const PF_KV_RESERVE_MAX_ROWS: usize = 32768;

/// task 561: ミラーを伸ばした回数と、そのバイト数 (k と v で別々に数える)。
/// ゲートが効いていれば 0 になる (机序の証拠を lab のログに出すため)。
static KV_GROW_EVENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static KV_GROW_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 伸ばした回数とバイト数を読んで 0 に戻す (`[q4ledger-pf]` が 1 要求ごとに出す)。
pub fn pf_kv_grow_take() -> (u64, u64) {
    let n = KV_GROW_EVENTS.swap(0, std::sync::atomic::Ordering::Relaxed);
    let b = KV_GROW_BYTES.swap(0, std::sync::atomic::Ordering::Relaxed);
    (n, b)
}

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut std::os::raw::c_void, len: usize, advice: i32) -> i32;
}

/// `v` の確保済み領域に 2 MB ページを頼む (失敗は黙って無視する)。
fn kv_hpage_advise(v: &Vec<f32>) {
    #[cfg(target_os = "linux")]
    {
        const MADV_HUGEPAGE: i32 = 14;
        let len = v.capacity() * std::mem::size_of::<f32>();
        if len == 0 {
            return;
        }
        // SAFETY: `capacity` 要素ぶんの確保済み領域を指す。madvise は助言で、
        // 失敗しても -1 が返るだけ (領域の中身は触らない)。
        unsafe {
            let _ = madvise(
                v.as_ptr() as *mut std::os::raw::c_void,
                len,
                MADV_HUGEPAGE,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = v;
    }
}

/// 層に初めて積むときに容量を `rows * row` まで確保する (アドレス空間だけ)。
fn kv_reserve_capacity(v: &mut Vec<f32>, rows: usize, row: usize) {
    let want = rows * row;
    if want == 0 {
        return;
    }
    if v.capacity() < want {
        v.reserve(want - v.len());
    }
}

/// task 505: ゼロ埋めせずに `dst_off` から `n * row` 要素を積む。
///
/// `kv.len()` は常に `row` の倍数 (積むのは full 層の行だけ)。既にある範囲は
/// その場で書き、足りない末尾は `reserve` してから空き領域へ直接書く
/// (新しいページのフォルトを `par` 本に分ける。`extend_from_slice` は 1 本なので
/// 14k の初回 = 689 MB のフォルトが直列になっていた)。
fn kv_push_noresize(dst: &mut Vec<f32>, src: &[f32], dst_off: usize, row: usize, n: usize, par: usize) {
    let need = dst_off + n * row;
    let have = dst.len().min(need);
    let m = have.saturating_sub(dst_off);
    if m > 0 {
        kv_push_rows(&mut dst[dst_off..have], &src[..m], par);
    }
    let add = need.saturating_sub(dst.len());
    if add == 0 {
        return;
    }
    let s = &src[m..n * row];
    debug_assert_eq!(s.len(), add);
    // task 561: **容量が足りなくて realloc になる**回数だけ数える (確保済みの
    // 後ろへ書くだけの追記は数えない)。reserve が効いていれば 0 になる。
    if dst.capacity() - dst.len() < add {
        KV_GROW_EVENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        KV_GROW_BYTES.fetch_add(
            (add * std::mem::size_of::<f32>()) as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    dst.reserve(add);
    // SAFETY: `reserve(add)` で `len + add` 以上ある。`add` 要素を全部書いてから
    // `set_len` する。`f32` は Copy で、書いた範囲だけを長さに含める。
    unsafe {
        let spare = dst.spare_capacity_mut();
        if par > 1 && add >= KV_PUSH_PAR_MIN {
            use rayon::prelude::*;
            let per = add.div_ceil(par).max(1);
            spare[..add]
                .par_chunks_mut(per)
                .enumerate()
                .for_each(|(i, d)| {
                    std::ptr::copy_nonoverlapping(
                        s.as_ptr().add(i * per),
                        d.as_mut_ptr() as *mut f32,
                        d.len(),
                    );
                });
        } else {
            std::ptr::copy_nonoverlapping(s.as_ptr(), spare.as_mut_ptr() as *mut f32, add);
        }
        dst.set_len(need);
    }
}

thread_local! {
    /// task 393: full 層 1 チャンクぶんの k / v の使い回し (`DENNO_PF_KV_BULK`)。
    static KV_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// 長さ `need` の k / v を借りる (足りなければ育つ)。
fn pf_kv_scratch_take(need: usize) -> (Vec<f32>, Vec<f32>) {
    KV_SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        let mut k = std::mem::take(&mut g.0);
        let mut v = std::mem::take(&mut g.1);
        if k.len() < need {
            k.resize(need, 0.0);
        } else {
            k.truncate(need);
        }
        if v.len() < need {
            v.resize(need, 0.0);
        } else {
            v.truncate(need);
        }
        (k, v)
    })
}

/// 借りた k / v を返す (grow-only。容量は捨てない)。
fn pf_kv_scratch_return(k: Vec<f32>, v: Vec<f32>) {
    KV_SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        g.0 = k;
        g.1 = v;
    });
}

/// task 393: full 層 1 チャンクの k / v バッファ。
///
/// ゲート on ではスレッド局所の 2 本を使い回し、drop で返す (途中で
/// `Ok(None)` に落ちる経路でも取りこぼさない)。off では従来どおり
/// チャンクごとに `vec![0f32; n]` を作る。
struct KvBulkScratch {
    k: Vec<f32>,
    v: Vec<f32>,
    reuse: bool,
}

impl KvBulkScratch {
    fn take(need: usize, reuse: bool) -> Self {
        if reuse {
            let (k, v) = pf_kv_scratch_take(need);
            Self { k, v, reuse }
        } else {
            Self {
                k: vec![0.0f32; need],
                v: vec![0.0f32; need],
                reuse,
            }
        }
    }
}

impl Drop for KvBulkScratch {
    fn drop(&mut self) {
        if self.reuse {
            let k = std::mem::take(&mut self.k);
            let v = std::mem::take(&mut self.v);
            pf_kv_scratch_return(k, v);
        }
    }
}

#[cfg(test)]
mod attn_cache_tests {
    use super::AttnCache;

    /// この 2 本はプロセス共通のゲートを触るので直列化する (並走で揺らさない)。
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// task 393: `push_many` は `push` を n 回呼ぶのと同じバイト列を作る
    /// (まとめ積みが値を変えないことの CPU 側の証拠)。
    #[test]
    fn push_many_matches_push_one_by_one() {
        let row = 2 * 8; // n_head_kv = 2, head_dim = 8
        let nt = 5usize;
        let mut a = AttnCache::new(1, 2, 8, 16).expect("cache");
        let mut b = AttnCache::new(1, 2, 8, 16).expect("cache");
        let k: Vec<f32> = (0..nt * row).map(|i| i as f32 * 0.5 - 3.0).collect();
        let v: Vec<f32> = (0..nt * row).map(|i| -(i as f32) * 0.25 + 1.0).collect();
        for t in 0..nt {
            a.push(0, &k[t * row..(t + 1) * row], &v[t * row..(t + 1) * row])
                .expect("push");
        }
        b.push_many(0, &k, &v, nt).expect("push_many");
        assert_eq!(a.len(0).unwrap(), b.len(0).unwrap(), "長さが違う");
        assert_eq!(a.k(0).unwrap(), b.k(0).unwrap(), "k が違う");
        assert_eq!(a.v(0).unwrap(), b.v(0).unwrap(), "v が違う");
        // 追記 (既存の後ろに積む) も同じ。
        a.push(0, &k[..row], &v[..row]).expect("push2");
        b.push_many(0, &k[..row], &v[..row], 1).expect("push_many2");
        assert_eq!(a.k(0).unwrap(), b.k(0).unwrap(), "追記後の k が違う");
        assert_eq!(a.v(0).unwrap(), b.v(0).unwrap(), "追記後の v が違う");
        // 容量を超える要求はエラー (黙って伸ばさない)。
        let over = vec![0.0f32; 16 * row];
        assert!(
            b.push_many(0, &over, &over, 16).is_err(),
            "max_ctx 超過が通った"
        );
        // 短い入力もエラー。
        assert!(
            b.push_many(0, &k[..row - 1], &v[..row], 1).is_err(),
            "短い k が通った"
        );
    }

    /// task 505: ゼロ埋めしない積み方と、写しを分ける積み方が、従来の
    /// `resize` + `copy_from_slice` と同じバイト列・同じ長さになること。
    #[test]
    fn task505_push_many_noresize_and_par_match_resize() {
        let row = 2 * 8; // n_head_kv = 2, head_dim = 8
        let mut base = AttnCache::new(1, 2, 8, 64).expect("cache");
        let mut nr = AttnCache::new(1, 2, 8, 64).expect("cache");
        let mut npr = AttnCache::new(1, 2, 8, 64).expect("cache");
        // task 561: 初回に容量まで確保する経路 (値も長さも同じであること)。
        let mut rsv = AttnCache::new(1, 2, 8, 64).expect("cache");
        // 3 回に分けて積む (1 回目だけが「伸ばす」経路、2 回目以降は書き込み先が
        // 既にある = インプレース。ここが本番の 2 チャンク目以降に対応する)。
        for (i, n) in [3usize, 5, 7].into_iter().enumerate() {
            let k: Vec<f32> = (0..n * row)
                .map(|j| (j as f32) * 0.5 + i as f32 * 100.0 - 3.0)
                .collect();
            let v: Vec<f32> = (0..n * row)
                .map(|j| -(j as f32) * 0.25 + i as f32 * 7.0 + 1.0)
                .collect();
            base.push_many_opts(0, &k, &v, n, false, 1, false).expect("base");
            nr.push_many_opts(0, &k, &v, n, true, 1, false).expect("noresize");
            npr.push_many_opts(0, &k, &v, n, true, 4, false).expect("noresize+par");
            rsv.push_many_opts(0, &k, &v, n, true, 4, true).expect("noresize+par+reserve");
        }
        for (name, c) in [
            ("noresize", &nr),
            ("noresize+par", &npr),
            ("noresize+par+reserve", &rsv),
        ] {
            assert_eq!(base.len(0).unwrap(), c.len(0).unwrap(), "{name}: 長さが違う");
            assert_eq!(base.k(0).unwrap(), c.k(0).unwrap(), "{name}: k が違う");
            assert_eq!(base.v(0).unwrap(), c.v(0).unwrap(), "{name}: v が違う");
        }
        // 巻き戻して短く積み直す (clear 後) と同じ長さで積む経路も一致する。
        for c in [&mut base, &mut nr, &mut npr, &mut rsv] {
            c.clear(0).expect("clear");
        }
        let k: Vec<f32> = (0..2 * row).map(|j| (j as f32) * 1.5 - 9.0).collect();
        let v: Vec<f32> = (0..2 * row).map(|j| 4.0 - (j as f32)).collect();
        base.push_many_opts(0, &k, &v, 2, false, 1, false).expect("base2");
        nr.push_many_opts(0, &k, &v, 2, true, 1, false).expect("nr2");
        npr.push_many_opts(0, &k, &v, 2, true, 4, false).expect("npr2");
        rsv.push_many_opts(0, &k, &v, 2, true, 4, true).expect("rsv2");
        assert_eq!(base.k(0).unwrap(), nr.k(0).unwrap(), "clear 後の k が違う");
        assert_eq!(base.v(0).unwrap(), npr.v(0).unwrap(), "clear 後の v が違う");
        assert_eq!(base.k(0).unwrap(), rsv.k(0).unwrap(), "clear 後 (reserve) の k が違う");
        assert_eq!(base.v(0).unwrap(), rsv.v(0).unwrap(), "clear 後 (reserve) の v が違う");
        assert_eq!(base.len(0).unwrap(), rsv.len(0).unwrap(), "clear 後 (reserve) の長さが違う");
        // 容量超過と短い入力はどの経路でもエラー (黙って伸ばさない)。
        let over = vec![0.0f32; 64 * row];
        assert!(nr.push_many_opts(0, &over, &over, 64, true, 1, false).is_err());
        assert!(rsv.push_many_opts(0, &over, &over, 64, true, 1, true).is_err());
        assert!(npr.push_many_opts(0, &k[..row - 1], &v[..row], 1, true, 4, false).is_err());
    }

    /// task 505: 伸ばす経路も `par` で分けたとき (1 MB 以上の写し) に同じ結果に
    /// なること。分割の境目が要素数だけで決まることを固定する。
    #[test]
    fn task505_push_many_parallel_growth_matches_serial() {
        let row = 2048; // n_head_kv = 8, head_dim = 256
        let mut a = AttnCache::new(1, 8, 256, 256).expect("cache");
        let mut b = AttnCache::new(1, 8, 256, 256).expect("cache");
        for (i, n) in [128usize, 128].into_iter().enumerate() {
            assert!(n * row >= super::KV_PUSH_PAR_MIN, "並列の枝に入らない");
            let k: Vec<f32> = (0..n * row).map(|j| (j as f32) * 1e-3 + i as f32).collect();
            let v: Vec<f32> = (0..n * row).map(|j| 7.0 - (j as f32) * 1e-3).collect();
            a.push_many_opts(0, &k, &v, n, true, 1, false).expect("serial");
            b.push_many_opts(0, &k, &v, n, true, 4, true).expect("par");
        }
        assert_eq!(a.len(0).unwrap(), b.len(0).unwrap(), "長さが違う");
        assert_eq!(a.k(0).unwrap(), b.k(0).unwrap(), "k が違う");
        assert_eq!(a.v(0).unwrap(), b.v(0).unwrap(), "v が違う");
    }

    /// task 505 / 553: 2 つのゲートの真理値表。`DENNO_PF_KV_NORESIZE` と
    /// `DENNO_PF_KV_PUSH_PAR` は lab で採ったので未設定・空は on
    /// (明示的な偽値だけ off)。
    #[test]
    fn task505_kv_push_gates_truth_table() {
        assert!(
            super::pf_kv_noresize_from_value(None),
            "noresize: 未設定が off になった (lab で採ったので既定 on)"
        );
        assert!(super::pf_kv_noresize_from_value(Some("")));
        for raw in [Some("0"), Some("off"), Some("no"), Some("false")] {
            assert!(
                !super::pf_kv_noresize_from_value(raw),
                "noresize が on になった: {raw:?}"
            );
        }
        for raw in [Some("1"), Some("on"), Some("true"), Some("yes"), Some(" ON ")] {
            assert!(
                super::pf_kv_noresize_from_value(raw),
                "noresize が off のまま: {raw:?}"
            );
        }
        for raw in [Some("0"), Some("off"), Some("no")] {
            assert!(
                !super::pf_kv_push_par_from_value(raw),
                "push_par が on になった: {raw:?}"
            );
        }
        for raw in [
            None,
            Some(""),
            Some("1"),
            Some("on"),
            Some("true"),
            Some("yes"),
            Some(" ON "),
        ] {
            assert!(
                super::pf_kv_push_par_from_value(raw),
                "push_par が off のまま: {raw:?}"
            );
        }
    }

    /// task 561: `DENNO_PF_KV_RESERVE` (lab で採ったので既定 on) と
    /// `DENNO_PF_KV_HPAGE` (既定 off) の真理値表。
    #[test]
    fn task561_kv_reserve_and_hpage_gates_truth_table() {
        assert!(
            super::pf_kv_reserve_from_value(None),
            "reserve: 未設定が off になった (lab で採ったので既定 on)"
        );
        assert!(super::pf_kv_reserve_from_value(Some("")));
        for raw in [Some("0"), Some("off"), Some("no"), Some("false")] {
            assert!(
                !super::pf_kv_reserve_from_value(raw),
                "reserve が on になった: {raw:?}"
            );
        }
        for raw in [Some("1"), Some("on"), Some("true"), Some("yes"), Some(" ON ")] {
            assert!(
                super::pf_kv_reserve_from_value(raw),
                "reserve が off のまま: {raw:?}"
            );
        }
        for raw in [None, Some(""), Some("0"), Some("off"), Some("no"), Some("false")] {
            assert!(
                !super::pf_kv_hpage_from_value(raw),
                "hpage が on になった: {raw:?}"
            );
        }
        for raw in [Some("1"), Some("on"), Some("true"), Some("yes"), Some(" ON ")] {
            assert!(
                super::pf_kv_hpage_from_value(raw),
                "hpage が off のまま: {raw:?}"
            );
        }
    }

    /// task 561: 先に容量を確保すると、伸ばすときの `realloc` が起きない
    /// (lab で見る `kv_push` の差の機序を CPU 側で固定する)。
    #[test]
    fn task561_reserve_takes_capacity_in_one_go() {
        let row = 2 * 8;
        let mut a = AttnCache::new(1, 2, 8, 64).expect("cache");
        let mut b = AttnCache::new(1, 2, 8, 64).expect("cache");
        let k: Vec<f32> = (0..8 * row).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..8 * row).map(|i| -(i as f32)).collect();
        // 1 チャンク目で容量が max_ctx * row まで確保される (reserve あり)。
        a.push_many_opts(0, &k, &v, 8, true, 1, true).expect("rsv");
        let cap_a = a.kv_capacity(0);
        // 64 行 x 32 要素 = 2048 要素 (max_ctx = 64)。
        assert_eq!(cap_a, 64 * row, "reserve 後の容量が max_ctx*row でない");
        // reserve 無しはチャンクぶんだけ (後で必ず伸ばし直しが起きる)。
        b.push_many_opts(0, &k, &v, 8, true, 1, false).expect("norsv");
        assert!(
            b.kv_capacity(0) < 64 * row,
            "reserve 無しで容量が先に育っている"
        );
        // 続くチャンクで容量が増えない (realloc が起きない)。
        a.push_many_opts(0, &k, &v, 8, true, 1, true).expect("rsv2");
        assert_eq!(a.kv_capacity(0), cap_a, "reserve 後に容量が動いた");
    }

    /// task 561: realloc の回数を数える計器が、reserve 無しでは立ち、
    /// reserve ありでは 0 になること (lab のログで機序を確かめるための計器)。
    #[test]
    fn task561_realloc_counter_sees_the_growth_branch() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let row = 2 * 8;
        // まず reserve 無し: 3 チャンクで容量が足りなくなるので数える。
        let mut a = AttnCache::new(1, 2, 8, 64).expect("cache");
        let k: Vec<f32> = (0..4 * row).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..4 * row).map(|i| -(i as f32)).collect();
        let _ = super::pf_kv_grow_take();
        a.push_many_opts(0, &k, &v, 4, true, 1, false).expect("a1");
        a.push_many_opts(0, &k, &v, 4, true, 1, false).expect("a2");
        let (n, b) = super::pf_kv_grow_take();
        assert!(n >= 2, "realloc を数えていない: {n}");
        assert!(b > 0, "realloc のバイト数が 0");
        // reserve あり: 初回だけ容量を取り、以降は確保済みの後ろへ書く。
        let mut c = AttnCache::new(1, 2, 8, 64).expect("cache");
        c.push_many_opts(0, &k, &v, 4, true, 1, true).expect("c1");
        c.push_many_opts(0, &k, &v, 4, true, 1, true).expect("c2");
        let (n2, _) = super::pf_kv_grow_take();
        assert_eq!(n2, 0, "reserve ありで realloc が起きた: {n2}");
    }

    /// task 393: ゲートの真理値表 (未設定・空は既定、明示的な偽値だけ off)。
    #[test]
    fn kv_bulk_gate_truth_table() {
        assert!(
            super::pf_kv_bulk_from_value(None),
            "未設定が off になった (lab で採ったので既定 on)"
        );
        assert!(super::pf_kv_bulk_from_value(Some("")));
        for v in ["0", "off", "false", "no", " off "] {
            assert!(!super::pf_kv_bulk_from_value(Some(v)), "{v:?} が on になった");
        }
        for v in ["1", "on", "true", "yes", " ON "] {
            assert!(super::pf_kv_bulk_from_value(Some(v)), "{v:?} が off のまま");
        }
        if std::env::var_os(super::PF_KV_BULK_ENV).is_none() {
            assert!(super::pf_kv_bulk_on(), "未設定で既定 on になっていない");
        }
    }

    /// task 393: スレッド局所の k / v は要求長で返り、返したものが再利用される。
    #[test]
    fn kv_scratch_reuses_and_resizes() {
        let (k, v) = super::pf_kv_scratch_take(8);
        assert_eq!((k.len(), v.len()), (8, 8));
        super::pf_kv_scratch_return(k, v);
        // 小さい要求は同じ容量のまま (truncate)、大きい要求は育つ。
        let (k, v) = super::pf_kv_scratch_take(4);
        assert_eq!((k.len(), v.len()), (4, 4));
        assert!(k.capacity() >= 8, "容量を捨てた");
        super::pf_kv_scratch_return(k, v);
        let (k, v) = super::pf_kv_scratch_take(12);
        assert_eq!((k.len(), v.len()), (12, 12));
        super::pf_kv_scratch_return(k, v);
        let s = super::KvBulkScratch::take(6, true);
        assert_eq!((s.k.len(), s.v.len()), (6, 6));
        drop(s);
        let s = super::KvBulkScratch::take(6, false);
        assert_eq!((s.k.len(), s.v.len()), (6, 6));
        drop(s);
    }

    /// task 210: cache を捨てたらミラーの解放口を呼ぶ (VRAM が実際に返るかは GPU 実機)。
    ///
    /// task 206 の文脈の差し替えは空の cache を新しい ID で作るので、これを
    /// 忘れると死んだ cache のミラーがリクエストごとに積み上がる。
    #[cfg(feature = "cuda")]
    #[test]
    fn drop_forgets_the_mirror_of_that_cache() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let prev = crate::cuda::set_attn_mirror_forget_for_test(true);
        let before = crate::cuda::q4_attn_mirror_forgets();
        {
            let c = AttnCache::new(1, 2, 8, 16).expect("cache");
            assert!(c.id() > 0);
        }
        let after = crate::cuda::q4_attn_mirror_forgets();
        crate::cuda::set_attn_mirror_forget_for_test(prev);
        assert!(
            after > before,
            "AttnCache の Drop がミラーの解放を呼んでいない"
        );
    }

    /// task 210: ゲートを切ったら呼ばない (A/B と切り戻しのため)。
    #[cfg(feature = "cuda")]
    #[test]
    fn gate_off_keeps_the_mirror() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let prev = crate::cuda::set_attn_mirror_forget_for_test(false);
        let before = crate::cuda::q4_attn_mirror_forgets();
        drop(AttnCache::new(1, 2, 8, 16).expect("cache"));
        let after = crate::cuda::q4_attn_mirror_forgets();
        crate::cuda::set_attn_mirror_forget_for_test(prev);
        assert_eq!(after, before, "ゲート off なのに解放を呼んだ");
    }
}

// ---------------------------------------------------------------------------
// 1 層ぶんの重み
// ---------------------------------------------------------------------------

/// [`AttnLayer::attend_batch`] が走った回数。
///
/// 緑 = 経路が発動した証拠ではないので、テストが「バッチ版が実際に呼ばれた」
/// ことをこれで見る。層×チャンクで 1 回だけ増える (relaxed の fetch_add) ので
/// 実測への影響は無視できる。
static ATTN_BATCH_CALLS: AtomicUsize = AtomicUsize::new(0);

/// [`AttnLayer::attend_batch`] が走った回数 (プロセス通算)。
pub fn attend_batch_calls() -> usize {
    ATTN_BATCH_CALLS.load(AtomicOrdering::Relaxed)
}

/// [`AttnLayer::attend_batch`] がトークン方向の rayon 経路を走らせた回数。
///
/// 緑 = 経路が発動した証拠ではないので、テストが「並列の枝が実際に通った」
/// ことをこれで見る (層×チャンクで 1 回)。
static ATTN_BATCH_PAR_CALLS: AtomicUsize = AtomicUsize::new(0);

/// [`AttnLayer::attend_batch`] が並列経路を走らせた回数 (プロセス通算)。
pub fn attend_batch_par_calls() -> usize {
    ATTN_BATCH_PAR_CALLS.load(AtomicOrdering::Relaxed)
}

/// task 134: [`AttnLayer::attend_batch`] が GPU 経路を**試した**回数
/// (発動ゲートを通った回数)。
///
/// 緑 = 経路が発動した証拠ではないので、テストが「GPU の分岐に入った」ことを
/// これで見る。dev コンテナ (GPU 無し) ではこの後 `q4_attn_prefill` が `None` を
/// 返して CPU に落ちる。
static ATTN_BATCH_GPU_TRIES: AtomicUsize = AtomicUsize::new(0);

/// [`ATTN_BATCH_GPU_TRIES`] の読み出し。
pub fn attend_batch_gpu_tries() -> usize {
    ATTN_BATCH_GPU_TRIES.load(AtomicOrdering::Relaxed)
}

/// task 134: [`AttnLayer::attend_batch`] が GPU の出力を採用した回数。
static ATTN_BATCH_GPU_CALLS: AtomicUsize = AtomicUsize::new(0);

/// [`ATTN_BATCH_GPU_CALLS`] の読み出し。
pub fn attend_batch_gpu_calls() -> usize {
    ATTN_BATCH_GPU_CALLS.load(AtomicOrdering::Relaxed)
}

/// トークン方向の並列化を始める最小 `nt` (既定 8)。
///
/// 1 トークンぶんの計算は head_dim 256 × 24 head × 位置数で、nt が 1 桁だと
/// rayon の分割コスト (µs 台) が仕事量に比べて無視できない。実測 (CPU) で
/// nt = 8 前後から並列が勝ち始めたのでここを既定にした
/// (`crates/denno-engine/tests/qwen4exp_attn_batch.rs` のベンチ)。
const ATTN_PAR_MIN_DEFAULT: usize = 8;

static ATTN_PAR_MIN: AtomicUsize = AtomicUsize::new(ATTN_PAR_MIN_DEFAULT);

/// 現在の並列化しきい値 (`nt` がこれ未満なら逐次)。
pub fn attend_par_min() -> usize {
    ATTN_PAR_MIN.load(AtomicOrdering::Relaxed)
}

/// しきい値を差し替え、以前の値を返す。
///
/// ベンチが「バッチ逐次」を測るためだけに使う (`usize::MAX` で強制逐次)。
/// 本番経路は既定値のまま。
pub fn set_attend_par_min(nt: usize) -> usize {
    ATTN_PAR_MIN.swap(nt, AtomicOrdering::Relaxed)
}

/// decode の GQA まとめ経路 (`DENNO_ATTN_GQA_FAST=0` で従来の head 個別版)。
///
/// 既定 ON。head ごとの加算順 (内積は d 昇順、出力は j 昇順) を変えないので
/// ビット一致が保てる。env は最初の 1 回だけ読む (プロセス内で固定)。
static ATTN_GQA_FAST: OnceLock<AtomicBool> = OnceLock::new();

fn attn_gqa_fast() -> bool {
    ATTN_GQA_FAST
        .get_or_init(|| {
            AtomicBool::new(denno_telemetry::env_parse::bool_or(std::env::var("DENNO_ATTN_GQA_FAST").ok().as_deref(), true))
        })
        .load(AtomicOrdering::Relaxed)
}

/// decode の GQA まとめ経路が走った回数 (プロセス通算)。
///
/// 緑 = 経路が発動した証拠ではないので、テストが「まとめ経路が実際に
/// 呼ばれた」ことをこれで見る (層 × トークンで 1 回)。
static ATTN_GQA_CALLS: AtomicUsize = AtomicUsize::new(0);

/// [`ATTN_GQA_CALLS`] の読み出し。
pub fn attend_gqa_calls() -> usize {
    ATTN_GQA_CALLS.load(AtomicOrdering::Relaxed)
}

/// まとめ経路のうち rayon の並列枝を走らせた回数 (プロセス通算)。
static ATTN_GQA_PAR_CALLS: AtomicUsize = AtomicUsize::new(0);

/// [`ATTN_GQA_PAR_CALLS`] の読み出し。
pub fn attend_gqa_par_calls() -> usize {
    ATTN_GQA_PAR_CALLS.load(AtomicOrdering::Relaxed)
}


// ---------------------------------------------------------------------------
// task 172: full attention 1 チャンクをデバイスで閉じるための表
// ---------------------------------------------------------------------------

/// pos ごとの rope 表 `[nt][n_rot]` (前半 half が cos、後半 half が sin)。
///
/// 角度の式は [`rope_neox_partial_tab`] と同じ `pos * theta^(-2j/n_rot)` を
/// f32 の `powf` / `cos` / `sin` で出す (デバイス側はこの表を引くだけ)。
/// 形が表引き版の前提外 (`half > ROPE_TAB_MAX` など) は `None`。
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn rope_cs_table(nt: usize, base: usize, n_rot: usize, theta: f32) -> Option<Vec<f32>> {
    let half = n_rot / 2;
    // 周波数底が不正 (0 以下・NaN) なら表を作らない (呼び出し側は GPU 経路を諦めて
    // CPU 経路へ落ちる)。NaN の cos/sin をデバイスへ渡さないための門。
    if !(theta > 0.0) || nt == 0 || n_rot == 0 || n_rot % 2 != 0 || half > ROPE_TAB_MAX {
        return None;
    }
    let mut out = vec![0f32; nt * n_rot];
    for t in 0..nt {
        let posf = (base + t) as f32;
        for j in 0..half {
            let ang = posf * theta.powf(-2.0 * j as f32 / n_rot as f32);
            out[t * n_rot + j] = ang.cos();
            out[t * n_rot + half + j] = ang.sin();
        }
    }
    Some(out)
}

thread_local! {
    /// `(nt, base, n_rot, theta.to_bits())` を鍵にした cos/sin 表の使い回し。
    /// 12 個の full 層が同じ (base, nt) を回すので、チャンク内は 1 回で済む。
    static PF_CS_CACHE: std::cell::RefCell<Option<(usize, usize, usize, u32, Vec<f32>)>> =
        const { std::cell::RefCell::new(None) };
}

/// [`rope_cs_table`] をチャンク内で使い回す版 (同じ鍵なら clone だけ)。
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn rope_cs_cached(nt: usize, base: usize, n_rot: usize, theta: f32) -> Option<Vec<f32>> {
    let bits = theta.to_bits();
    PF_CS_CACHE.with(|c| {
        let mut slot = c.borrow_mut();
        if let Some((n0, b0, r0, t0, v)) = slot.as_ref() {
            if *n0 == nt && *b0 == base && *r0 == n_rot && *t0 == bits {
                return Some(v.clone());
            }
        }
        let v = rope_cs_table(nt, base, n_rot, theta)?;
        *slot = Some((nt, base, n_rot, bits, v.clone()));
        Some(v)
    })
}


/// task 172: `GgufLinear` をデバイス連鎖の行列記述へ (qwen4exp.rs の `pf_lin` と同型)。
#[cfg(feature = "cuda")]
fn pf_lin_of(w: &GgufLinear) -> crate::cuda::PfLin<'_> {
    crate::cuda::PfLin {
        uid: w.uid(),
        ty: w.ty(),
        blocks: w.blocks().as_slice(),
        k: w.k(),
        n: w.n(),
    }
}

/// full attention 層 1 つぶんの重み。
pub struct AttnLayer {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// `1 / sqrt(head_dim)`。参照実装の `kq_scale` で、この arch には
    /// `attention.scale` (`f_attention_scale`) が無いので常にこの値。
    pub kq_scale: f32,
    /// `attn_q.weight` (in `n_embd` → out `2 * n_head * head_dim`) /
    /// `attn_k.weight` / `attn_v.weight` (in `n_embd` → out `n_head_kv * head_dim`)
    /// を行方向に連結した 1 本。
    ///
    /// task 72: 3 本とも同じ入力 `cur` を取るので 1 回の GEMV にする。実モデルでは
    /// どれも Q8_0 なので連結できる。行は独立なので値はビット一致する。
    qkv: FusedLinear,
    /// `attn_output.weight` — in `n_head * head_dim` → out `n_embd`
    wo: GgufLinear,
    /// `attn_q_norm.weight` — `[head_dim]` (head 間で共有)
    pub q_norm: Vec<f32>,
    /// `attn_k_norm.weight` — `[head_dim]`
    pub k_norm: Vec<f32>,
}

impl AttnLayer {
    /// `blk.{il}.*` から読む。形状・型の取り違えはここで落とす。
    pub fn from_gguf(f: &GgufFile, p: &Qwen4ExpParams, il: usize) -> Result<Self> {
        let dh = p.n_embd_head_k;
        if p.n_embd_head_v != dh {
            bail!(
                "層 {il}: value_length {} が key_length {dh} と違う (参照実装は等しい前提)",
                p.n_embd_head_v
            );
        }
        if dh == 0 || p.n_head == 0 || p.n_head_kv == 0 {
            bail!(
                "層 {il}: head_dim / head 数が 0 (dh={dh}, n_head={}, n_head_kv={})",
                p.n_head,
                p.n_head_kv
            );
        }
        if p.n_head % p.n_head_kv != 0 {
            bail!(
                "層 {il}: head_count {} が head_count_kv {} で割り切れない",
                p.n_head,
                p.n_head_kv
            );
        }
        if p.n_rot > dh || p.n_rot % 2 != 0 {
            bail!("層 {il}: n_rot {} が head_dim {dh} に対して不正 (偶数かつ <= head_dim)", p.n_rot);
        }

        let name = |s: &str| format!("blk.{il}.{s}");
        let q_out = 2 * p.n_head * dh;
        let kv_out = p.n_head_kv * dh;
        expect_2d(f, &name("attn_q.weight"), p.n_embd, q_out)?;
        expect_2d(f, &name("attn_k.weight"), p.n_embd, kv_out)?;
        expect_2d(f, &name("attn_v.weight"), p.n_embd, kv_out)?;
        expect_2d(f, &name("attn_output.weight"), p.n_head * dh, p.n_embd)?;
        expect_1d(f, &name("attn_q_norm.weight"), dh)?;
        expect_1d(f, &name("attn_k_norm.weight"), dh)?;

        let q_norm = dequant_exact(f, &name("attn_q_norm.weight"), dh)?;
        let k_norm = dequant_exact(f, &name("attn_k_norm.weight"), dh)?;

        Ok(Self {
            n_embd: p.n_embd,
            n_head: p.n_head,
            n_head_kv: p.n_head_kv,
            head_dim: dh,
            n_rot: p.n_rot,
            rope_theta: p.rope_freq_base,
            rms_eps: p.rms_eps,
            kq_scale: 1.0 / (dh as f32).sqrt(),
            // task 72: q / k / v は同じ入力 cur を取るので 1 本の GEMV にまとめる
            // (実モデルはどれも Q8_0。揃わなければ自動で個別のまま)。
            qkv: FusedLinear::concat(vec![
                linear(f, &name("attn_q.weight"), p.n_embd, q_out)?,
                linear(f, &name("attn_k.weight"), p.n_embd, kv_out)?,
                linear(f, &name("attn_v.weight"), p.n_embd, kv_out)?,
            ]),
            wo: linear(f, &name("attn_output.weight"), p.n_head * dh, p.n_embd)?,
            q_norm,
            k_norm,
        })
    }

    /// q の長さ = `n_head * head_dim` (= `attn_output` の入力長)
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    /// k / v の長さ = `n_head_kv * head_dim`
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    /// `attn_q` の出力長 = `2 * n_head * head_dim` (q と gate の融合)
    pub fn qg_dim(&self) -> usize {
        2 * self.q_dim()
    }
    /// q head `h` が読む kv head (`h * n_head_kv / n_head`)
    pub fn kv_head(&self, h: usize) -> usize {
        h * self.n_head_kv / self.n_head
    }

    /// `attn_q` / `attn_k` / `attn_v` を 1 回の GEMV で投影する (task 72)。
    ///
    /// 戻り値は `qkv.n()` 要素。`q` / `k` / `v` の位置は [`FusedLinear::range`] で
    /// 引く ([`Self::proj_part`])。
    fn project_qkv_concat(&self, cur: &[f32]) -> Result<Vec<f32>> {
        let mut buf = vec![0f32; self.qkv.n()];
        self.qkv.gemv_concat_into("qkv", cur, &mut buf)?;
        Ok(buf)
    }

    /// 連結バッファから `i` 番目 (0=q, 1=k, 2=v) の行範囲を切り出す。
    fn proj_part<'a>(&self, buf: &'a [f32], i: usize) -> &'a [f32] {
        &buf[self.qkv.range(i)]
    }

    /// `attn_q` の投影 (q と gate が交互に並ぶ)。
    ///
    /// task 72: q/k/v は連結されているので、この入口でも k/v を計算する
    /// (テスト・診断用。decode の本線は [`Self::forward_token`])。
    pub fn project_q_gate(&self, cur: &[f32]) -> Result<Vec<f32>> {
        let buf = self.project_qkv_concat(cur)?;
        Ok(self.proj_part(&buf, 0).to_vec())
    }
    /// `attn_k` の投影
    pub fn project_k(&self, cur: &[f32]) -> Result<Vec<f32>> {
        let buf = self.project_qkv_concat(cur)?;
        Ok(self.proj_part(&buf, 1).to_vec())
    }
    /// `attn_v` の投影
    pub fn project_v(&self, cur: &[f32]) -> Result<Vec<f32>> {
        let buf = self.project_qkv_concat(cur)?;
        Ok(self.proj_part(&buf, 2).to_vec())
    }

    /// task 72: q/k/v が 1 本の GEMV に連結されているか (発動確認用)。
    pub fn qkv_is_fused(&self) -> bool {
        self.qkv.is_fused()
    }

    /// `attn_q` の出力を q と gate に割る。head h の 2*dh 要素のうち
    /// 先頭 dh が q、後半 dh が gate。
    pub fn split_q_gate(&self, qg: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if qg.len() != self.qg_dim() {
            bail!(
                "split_q_gate: 入力長 {} が 2 * n_head * head_dim = {} と違う",
                qg.len(),
                self.qg_dim()
            );
        }
        let dh = self.head_dim;
        let mut q = vec![0f32; self.q_dim()];
        let mut gate = vec![0f32; self.q_dim()];
        for h in 0..self.n_head {
            let base = h * 2 * dh;
            q[h * dh..(h + 1) * dh].copy_from_slice(&qg[base..base + dh]);
            gate[h * dh..(h + 1) * dh].copy_from_slice(&qg[base + dh..base + 2 * dh]);
        }
        Ok((q, gate))
    }

    /// q に head_dim ごとの RMS 正規化 (`attn_q_norm`) と rope を掛ける (in-place)。
    pub fn norm_rope_q(&self, q: &mut [f32], pos: usize) -> Result<()> {
        if q.len() != self.q_dim() {
            bail!("norm_rope_q: 長さ {} が n_head * head_dim = {} と違う", q.len(), self.q_dim());
        }
        qknorm_rows_inplace(q, 1, self.n_head, self.head_dim, &self.q_norm, self.rms_eps);
        rope_neox_partial(q, self.n_head, self.head_dim, self.n_rot, pos, self.rope_theta);
        Ok(())
    }

    /// k に head_dim ごとの RMS 正規化 (`attn_k_norm`) と rope を掛ける (in-place)。
    /// v には掛けない。
    pub fn norm_rope_k(&self, k: &mut [f32], pos: usize) -> Result<()> {
        if k.len() != self.kv_dim() {
            bail!("norm_rope_k: 長さ {} が n_head_kv * head_dim = {} と違う", k.len(), self.kv_dim());
        }
        qknorm_rows_inplace(k, 1, self.n_head_kv, self.head_dim, &self.k_norm, self.rms_eps);
        rope_neox_partial(k, self.n_head_kv, self.head_dim, self.n_rot, pos, self.rope_theta);
        Ok(())
    }

    /// 正規化・rope 済みの q と、層 `layer` のキャッシュ `0..len` で GQA attention。
    /// **見るのは積まれた本数 (`len`) だけ** — 未来の位置はキャッシュに無いので
    /// スコアに入らない (因果性はここで閉じる)。
    ///
    /// 実体は [`AttnLayer::attend_impl`] (`cells = None` = 全範囲)。dense 経路の
    /// 丸め順序 (dot は k 昇順、softmax は max 引きの逐次、出力は j 昇順の逐次加算)
    /// は G2 以前と同じで、値はビット一致する。
    pub fn attend(&self, q: &[f32], cache: &AttnCache, layer: usize) -> Result<Vec<f32>> {
        let len = cache.len(layer)?;
        self.attend_impl(q, cache, layer, None, len)
    }

    /// [`AttnLayer::attend`] を GQA まとめ経路の on/off 明示で回す (テスト・A/B 用)。
    ///
    /// `gqa_fast = false` は `DENNO_ATTN_GQA_FAST=0` と同じ従来の head 個別経路。
    /// どちらも同じ値になる (テスト `attend_group_matches_per_head_bits`)。
    #[doc(hidden)]
    pub fn attend_gqa_mode(
        &self,
        q: &[f32],
        cache: &AttnCache,
        layer: usize,
        gqa_fast: bool,
    ) -> Result<Vec<f32>> {
        let len = cache.len(layer)?;
        self.attend_impl_mode(q, cache, layer, None, len, gqa_fast)
    }

    /// [`AttnLayer::attend`] の decode 版 (task 133)。
    ///
    /// GPU (cuda::q4_attn_decode) が使えればそちらで回し、使えない・制約に
    /// 合わない・転送や起動に失敗したときは従来の CPU 経路へ落ちる
    /// (fail closed)。GPU 側の丸め順は CPU と違うのでビット一致はしない
    /// (attention は P17g から exactness 契約を緩和済み)。
    fn attend_decode(&self, q: &[f32], cache: &AttnCache, layer: usize) -> Result<Vec<f32>> {
        #[cfg(feature = "cuda")]
        {
            let call = crate::cuda::Q4AttnCall {
                cache_id: cache.id(),
                n_layer: cache.n_layer(),
                layer,
                layer_gen: cache.gen(layer)?,
                len: cache.len(layer)?,
                kv_dim: cache.row(),
                heads: self.n_head,
                group: self.heads_per_kv(),
                dh: self.head_dim,
                scale: self.kq_scale,
                q,
                k: cache.k(layer)?,
                v: cache.v(layer)?,
            };
            if let Some(out) = crate::cuda::q4_attn_decode(&call) {
                return Ok(out);
            }
        }
        self.attend(q, cache, layer)
    }

    /// 見る cell を `cells` に限定した attention (QSA の選択結果を食わせる口)。
    ///
    /// `cells` は **昇順・重複なし・すべて `cache.len(layer)` 未満** でなければ
    /// エラー (並べ替えて黙って通さない)。softmax の和も出力の積算も `cells` の
    /// 昇順で回すので、`cells == 0..len` のとき [`AttnLayer::attend`] と
    /// ビット一致する (テスト A)。
    pub fn attend_visible(
        &self,
        q: &[f32],
        cache: &AttnCache,
        layer: usize,
        cells: &[usize],
    ) -> Result<Vec<f32>> {
        let len = cache.len(layer)?;
        if cells.is_empty() {
            bail!("attend_visible: 見る cell が空 (層 {layer})");
        }
        let mut prev: Option<usize> = None;
        for &c in cells {
            if c >= len {
                bail!("attend_visible: cell {c} が積まれた本数 {len} の範囲外 (層 {layer})");
            }
            if let Some(p) = prev {
                if c <= p {
                    bail!("attend_visible: cells が昇順でない ({p} の次が {c}、層 {layer})");
                }
            }
            prev = Some(c);
        }
        self.attend_impl(q, cache, layer, Some(cells), len)
    }

    /// `attend` / `attend_visible` の共通本体。
    ///
    /// `cells = None` のとき `i -> i` (全範囲)、`Some(c)` のとき `i -> c[i]`。
    /// どちらも `i` 昇順に同じ式を回すので、`c == 0..len` なら dense と
    /// ビット一致する。
    fn attend_impl(
        &self,
        q: &[f32],
        cache: &AttnCache,
        layer: usize,
        cells: Option<&[usize]>,
        len: usize,
    ) -> Result<Vec<f32>> {
        self.attend_impl_mode(q, cache, layer, cells, len, attn_gqa_fast())
    }

    /// [`AttnLayer::attend_impl`] の本体。`gqa_fast` は decode のまとめ経路の
    /// on/off で、本番は env `DENNO_ATTN_GQA_FAST`、テストは明示指定で両経路を
    /// 比べる (テストが env のプロセス内キャッシュに触らないようにするため)。
    #[allow(clippy::too_many_arguments)]
    fn attend_impl_mode(
        &self,
        q: &[f32],
        cache: &AttnCache,
        layer: usize,
        cells: Option<&[usize]>,
        len: usize,
        gqa_fast: bool,
    ) -> Result<Vec<f32>> {
        if q.len() != self.q_dim() {
            bail!("attend: q の長さ {} が n_head * head_dim = {} と違う", q.len(), self.q_dim());
        }
        let row = cache.row();
        if row != self.kv_dim() {
            bail!("attend: キャッシュの row = {row} が kv_dim = {} と違う", self.kv_dim());
        }
        let kb = cache.k(layer)?;
        let vb = cache.v(layer)?;
        let dh = self.head_dim;
        let n = match cells {
            Some(c) => c.len(),
            None => len,
        };
        let at = |i: usize| match cells {
            Some(c) => c[i],
            None => i,
        };
        // decode (cells = None) は GQA まとめ経路: kv head ごとに q head を
        // まとめ、KV の行を 1 回だけ読む。`cells` 付き (QSA) は位置の対応が
        // 飛び番になるので従来の head 個別版のまま (どちらもビット一致)。
        if cells.is_none() && gqa_fast {
            ATTN_GQA_CALLS.fetch_add(1, AtomicOrdering::Relaxed);
            return Ok(self.attend_dense_grouped(q, kb, vb, row, len));
        }
        let mut out = vec![0f32; self.q_dim()];
        let mut scores = vec![0f32; n];
        for h in 0..self.n_head {
            let hk = self.kv_head(h);
            for i in 0..n {
                let j = at(i);
                let krow = &kb[j * row + hk * dh..][..dh];
                let mut acc = 0f32;
                for d in 0..dh {
                    acc += q[h * dh + d] * krow[d];
                }
                scores[i] = acc * self.kq_scale;
            }
            // max 引きの f32 逐次 softmax (expf)
            softmax(&mut scores);
            for i in 0..n {
                let j = at(i);
                let vrow = &vb[j * row + hk * dh..][..dh];
                let p = scores[i];
                for d in 0..dh {
                    out[h * dh + d] += p * vrow[d];
                }
            }
        }
        Ok(out)
    }

    /// 1 つの kv head を共有する q head 数 (`n_head / n_head_kv`)。
    /// [`AttnLayer::from_gguf`] が割り切れることを検査済み。
    fn heads_per_kv(&self) -> usize {
        self.n_head / self.n_head_kv
    }

    /// 1 トークンの attention を kv head グループ単位で回す ([`AttnLayer::attend_impl`]
    /// の decode 用まとめ経路、`DENNO_ATTN_GQA_FAST=0` で従来版)。
    ///
    /// q head を「同じ kv head を共有する範囲」に区切り、その中を
    /// [`gqa_chunk_heads`] ごとのタスクに割って rayon に渡す。各 (head, d) の
    /// 出力は j 昇順の逐次加算のまま、各 (head, j) の内積は d 昇順のままなので、
    /// **スレッド数にも分割の仕方にも依存せず**従来の head 個別版とビット一致する
    /// (変わるのは「どの head をどのスレッドが計算するか」だけ)。
    ///
    /// タスクは同じ kv head の中だけで切るので、1 タスクが 2 つの kv head を
    /// またぐことはない (`chunk` は `heads_per_kv()` の約数)。
    fn attend_dense_grouped(
        &self,
        q: &[f32],
        kb: &[f32],
        vb: &[f32],
        row: usize,
        len: usize,
    ) -> Vec<f32> {
        let dh = self.head_dim;
        let ng = self.heads_per_kv();
        let mut out = vec![0f32; self.q_dim()];
        if len == 0 {
            return out;
        }
        let chunk = gqa_chunk_heads(ng);
        let ntasks = self.n_head / chunk;
        debug_assert_eq!(ntasks * chunk, self.n_head);

        #[cfg(feature = "par")]
        if ntasks > 1 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;

            ATTN_GQA_PAR_CALLS.fetch_add(1, AtomicOrdering::Relaxed);
            out.par_chunks_mut(chunk * dh)
                .enumerate()
                .for_each_init(|| vec![0f32; chunk * len], |scores, (t, obuf)| {
                    let h0 = t * chunk;
                    attend_group_into(
                        q,
                        kb,
                        vb,
                        row,
                        len,
                        h0 / ng,
                        h0,
                        chunk,
                        dh,
                        self.kq_scale,
                        h0,
                        scores,
                        obuf,
                    );
                });
            return out;
        }

        // 逐次 (rayon 無効 / 1 スレッド / タスク 1 本)。並列と同じ関数を回す。
        let mut scores = vec![0f32; chunk * len];
        for t in 0..ntasks {
            let h0 = t * chunk;
            attend_group_into(
                q,
                kb,
                vb,
                row,
                len,
                h0 / ng,
                h0,
                chunk,
                dh,
                self.kq_scale,
                h0,
                &mut scores,
                &mut out[h0 * dh..(h0 + chunk) * dh],
            );
        }
        out
    }

    /// チャンクぶんの attention を回す (バッチ prefill 用)。
    ///
    /// `qs` は `nt * q_dim` (トークン順、各 head は正規化 + rope 済み)。
    /// 呼ぶ前に層 `layer` のキャッシュへ今回の `nt` 行を push してあること
    /// (末尾 `nt` 行が今回のぶん)。トークン `t` が見るのは `0..=(base + t)`
    /// (`base = cache.len(layer) - nt`) で、[`AttnLayer::attend`] を
    /// `len = base + t + 1` で呼んだ場合と同じ範囲 (因果性はここで閉じる)。
    ///
    /// 丸め順序の契約 (1 トークン版と同一):
    /// - スコアの内積は d 昇順 (`acc += q[d] * k[d]`)、`* kq_scale` は最後に 1 回
    /// - softmax は [`softmax`] (max 引き → exp → 前からの和)
    /// - 出力の重み付き和は **j 昇順**の逐次加算 (`out[d] += p * v[d]`)
    ///
    /// # 並列化 (トークン方向)
    ///
    /// トークン `t` が見る範囲は `0..=(base + t)` で閉じていて、トークン同士は
    /// 状態を共有しない (KV キャッシュは読むだけ)。1 トークンぶんの計算を
    /// [`AttnLayer::attend_one_into`] に切り出し、`0..nt` を `par_chunks_mut` で
    /// 割る。各 (t, head, d) の加算列は j 昇順、各 (t, 位置, head) の内積は
    /// d 昇順のまま変わらないので、**スレッド数にも分割の仕方にも依存せず
    /// ビット一致する**。変わるのは「どのトークンをどのスレッドが計算するか」
    /// だけ。KV は (トークン, kv head) ごとに 1 回だけ読む (GQA の q head は
    /// 同じ行を共有する)。
    ///
    /// `nt` が [`attend_par_min`] 未満のときは**同じ関数**をトークン順に回す
    /// (rayon の分割コストが見合わない)。経路が違っても計算は同一なので値は
    /// 動かない。呼び出し側が既に rayon の中でも work-stealing でそのまま走る。
    pub fn attend_batch(
        &self,
        qs: &[f32],
        nt: usize,
        cache: &AttnCache,
        layer: usize,
    ) -> Result<Vec<f32>> {
        let qd = self.q_dim();
        if qs.len() != nt * qd {
            bail!(
                "attend_batch: q の長さ {} が nt({nt}) * q_dim({qd}) と違う",
                qs.len()
            );
        }
        let row = cache.row();
        if row != self.kv_dim() {
            bail!(
                "attend_batch: キャッシュの row = {row} が kv_dim = {} と違う",
                self.kv_dim()
            );
        }
        let len = cache.len(layer)?;
        if nt > len {
            bail!("attend_batch: nt({nt}) が積まれている本数 {len} より多い (層 {layer})");
        }
        let base = len - nt;
        let mut out = vec![0f32; nt * qd];
        if nt == 0 {
            return Ok(out);
        }
        ATTN_BATCH_CALLS.fetch_add(1, AtomicOrdering::Relaxed);
        let kb = cache.k(layer)?;
        let vb = cache.v(layer)?;

        // task 134: チャンク attention を GPU (dno_attention_prefill) へ。
        // ミラーは task 133 の decode と同じ台帳・同じ再同期規則で、チャンクの
        // 追記行だけを H2D する。ゲート・形状・転送のどれかで落ちたら下の CPU
        // 経路へ静かに戻る (数値は CPU と丸め順だけが違う。決定論は維持)。
        #[cfg(feature = "cuda")]
        if crate::cuda::q4_attn_pf_eligible(nt, len) {
            ATTN_BATCH_GPU_TRIES.fetch_add(1, AtomicOrdering::Relaxed);
            let call = crate::cuda::Q4AttnPfCall {
                cache_id: cache.id(),
                n_layer: cache.n_layer(),
                layer,
                layer_gen: cache.gen(layer)?,
                t_total: len,
                pos0: base,
                n: nt,
                kv_dim: row,
                heads: self.n_head,
                group: self.heads_per_kv(),
                dh: self.head_dim,
                scale: self.kq_scale,
                q: qs,
                k: kb,
                v: vb,
            };
            if let Some(out) = crate::cuda::q4_attn_prefill(&call) {
                ATTN_BATCH_GPU_CALLS.fetch_add(1, AtomicOrdering::Relaxed);
                return Ok(out);
            }
        }

        // 作業バッファは 1 トークンぶん (1 kv head を共有する q head 数 × 可視位置の最大)。
        let scratch_len = self.heads_per_kv() * len;

        // トークン方向の並列。`nt` がしきい値以上なら rayon に割る。
        #[cfg(feature = "par")]
        if nt >= attend_par_min() {
            use rayon::prelude::*;

            ATTN_BATCH_PAR_CALLS.fetch_add(1, AtomicOrdering::Relaxed);
            // `for_each_init` でスレッドごとに 1 本の作業バッファを使い回す。
            out.par_chunks_mut(qd)
                .enumerate()
                .for_each_init(|| vec![0f32; scratch_len], |scores, (t, o)| {
                    self.attend_one_into(
                        &qs[t * qd..(t + 1) * qd],
                        kb,
                        vb,
                        row,
                        base + t + 1,
                        scores,
                        o,
                    );
                });
            return Ok(out);
        }

        // 逐次 (nt が小さいとき / `par` 無効時)。並列と同じ関数をトークン順に回す。
        let mut scores = vec![0f32; scratch_len];
        for t in 0..nt {
            self.attend_one_into(
                &qs[t * qd..(t + 1) * qd],
                kb,
                vb,
                row,
                base + t + 1,
                &mut scores,
                &mut out[t * qd..(t + 1) * qd],
            );
        }
        Ok(out)
    }

    /// 1 トークンぶんの GQA attention を `out` に書く
    /// ([`AttnLayer::attend_batch`] の本体)。
    ///
    /// `nvis` = 見る位置の本数 (トークン `t` なら `base + t + 1`)。キャッシュの
    /// `0..nvis` 行だけを見る (因果性は呼び出し側が閉じる)。加算順は 1 トークン版
    /// と同一: 内積は d 昇順 → `* kq_scale` 1 回、[`softmax`] は前からの和、
    /// 出力は j 昇順の逐次加算。
    ///
    /// `scores` は `ng * nvis` 以上 (ng = 1 kv head を共有する q head 数)、`out` は
    /// `q_dim` で、呼ぶ前に 0 で埋まっていること。トークン内では kv head ごとに
    /// k / v の行を 1 回だけ読み、その kv head を共有する q head をまとめて回す。
    #[allow(clippy::too_many_arguments)]
    fn attend_one_into(
        &self,
        qrow: &[f32],
        kb: &[f32],
        vb: &[f32],
        row: usize,
        nvis: usize,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        debug_assert_eq!(qrow.len(), self.q_dim());
        debug_assert_eq!(out.len(), self.q_dim());
        debug_assert!(nvis >= 1);
        let ng = self.heads_per_kv();
        for hk in 0..self.n_head_kv {
            debug_assert!(scores.len() >= ng * nvis);
            attend_group_into(
                qrow,
                kb,
                vb,
                row,
                nvis,
                hk,
                hk * ng,
                ng,
                self.head_dim,
                self.kq_scale,
                0,
                scores,
                out,
            );
            // 次のグループは自分の `ng * nvis` だけを使う (先頭から書き直す)。
        }
    }
}

/// 1 タスクぶんの q head 数 (GQA まとめ経路の分割単位)。
///
/// 出力は head ごとに独立に足すので、足し算の順序を保つには **head 境界で
/// しか割れない**。細かく割るほど並列度は上がるが、そのぶん同じ kv 行を
/// タスク数だけ読み直す。実形状 (12 head 共有) では半分の 6 head = 4 タスクに
/// すると、KV の再読みが 2 倍・タスクが 4 本になり、読み出し増 (全体の数 %)
/// より並列の利得が上回る。共有数が 12 未満なら割らない (内積の ILP 幅 8 に
/// 対してレーンが余り、割るほど 1 本あたりの効率が落ちる)。
fn gqa_chunk_heads(ng: usize) -> usize {
    let mut want = ATTN_GQA_CHUNK.load(AtomicOrdering::Relaxed);
    if want == usize::MAX {
        // 最初の 1 回だけ env を読む (負けた側は同じ値なので上書きしない)。
        let v = std::env::var("DENNO_ATTN_GQA_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let _ = ATTN_GQA_CHUNK.compare_exchange(
            usize::MAX,
            v,
            AtomicOrdering::Relaxed,
            AtomicOrdering::Relaxed,
        );
        want = ATTN_GQA_CHUNK.load(AtomicOrdering::Relaxed);
    }
    let mut c = if want == 0 {
        if ng >= 12 && ng % 2 == 0 {
            ng / 2
        } else {
            ng
        }
    } else {
        want.clamp(1, ng)
    };
    // `out` は head 境界でしか切れないので、ng の約数に丸める。
    while c > 1 && ng % c != 0 {
        c -= 1;
    }
    c
}

/// 1 タスクの q head 数 (`DENNO_ATTN_GQA_CHUNK`、0 = 自動)。`usize::MAX` = 未初期化。
static ATTN_GQA_CHUNK: AtomicUsize = AtomicUsize::new(usize::MAX);

/// テスト・A/B 用: 1 タスクの q head 数を上書きし、以前の値を返す (0 = 自動)。
#[doc(hidden)]
pub fn set_attn_gqa_chunk(c: usize) -> usize {
    ATTN_GQA_CHUNK.swap(c, AtomicOrdering::Relaxed)
}

/// 1 トークン・1 kv head グループぶんの attention ([`AttnLayer::attend_one_into`]
/// と [`AttnLayer::attend_dense_grouped`] の本体)。
///
/// `head0..head0 + ng` は同じ kv head を共有する q head (昇順)。`scores` は
/// `ng * nvis` 以上、`out` は `out_base * dh` ぶん後ろから
/// `(head0 + ng - out_base) * dh` 要素以上 (`out_base` はタスクの先頭 head。
/// グループ全体を 1 タスクで回すときは 0)。
///
/// 計算順は [`AttnLayer::attend_batch`] の doc と同じ:
/// 内積は d 昇順 → `* kq_scale` 1 回、softmax は [`softmax`]、出力は j 昇順。
/// 内積を head 方向にまとめる版 ([`attend_group_scores_ilp`]) も **head ごとの
/// 累積列は d 昇順のまま**なので、値は逐次版とビット一致する。
#[allow(clippy::too_many_arguments)]
fn attend_group_into(
    qrow: &[f32],
    kb: &[f32],
    vb: &[f32],
    row: usize,
    nvis: usize,
    hk: usize,
    head0: usize,
    ng: usize,
    dh: usize,
    kq_scale: f32,
    out_base: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    debug_assert!(ng >= 1);
    debug_assert!(scores.len() >= ng * nvis);
    let sc = &mut scores[..ng * nvis];
    // 1) スコア: j (位置) を外・head を内にして k 行を 1 回だけ読む。
    if attend_ilp_on() && ng <= ATTEND_ILP_LANES {
        attend_group_scores_ilp(qrow, kb, row, nvis, hk, head0, ng, dh, kq_scale, sc);
    } else {
        attend_group_scores_serial(qrow, kb, row, nvis, hk, head0, ng, dh, kq_scale, sc);
    }
    // 2) softmax は可視範囲だけ ([`softmax`] そのもの)。
    for li in 0..ng {
        softmax(&mut sc[li * nvis..(li + 1) * nvis]);
    }
    // 3) 出力: j 昇順の逐次加算 (v 行も 1 回だけ読む)。
    for j in 0..nvis {
        let vrow = &vb[j * row + hk * dh..][..dh];
        for li in 0..ng {
            let p = sc[li * nvis + j];
            let orow = &mut out[(head0 + li - out_base) * dh..][..dh];
            for d in 0..dh {
                orow[d] += p * vrow[d];
            }
        }
    }
}

/// head を内側で同時に進める本数 (実形状の GQA 比 24/2 = 12 を 8 + 4 で覆う)。
const ATTEND_ILP_LANES: usize = 8;

/// 内積の head 同時化 (`DENNO_PF_ATT_ILP=0` で従来版・既定 ON)。A/B 用。
static ATTEND_ILP: OnceLock<AtomicBool> = OnceLock::new();

fn attend_ilp_on() -> bool {
    ATTEND_ILP
        .get_or_init(|| {
            AtomicBool::new(denno_telemetry::env_parse::bool_or(std::env::var("DENNO_PF_ATT_ILP").ok().as_deref(), true))
        })
        .load(AtomicOrdering::Relaxed)
}

/// 内積を head 方向に同時に進める版 (`DENNO_PF_ATT_ILP=0` で逐次版)。
///
/// 1 head ずつ回すと 256 要素の FMA 依存鎖 (レイテンシ 4 クロック/要素) が
/// そのまま律速になり、FMA ユニットが埋まらない。独立な鎖を 8 本立てる
/// (レーンが足りないときは末尾 head で埋めて捨てる) と、同じ FMA 本数でも
/// スループット側に寄る。
///
/// 数値: `acc[k]` の加算は d 昇順・head ごとに独立なので、逐次版とビット一致
/// (テスト `attend_ilp_matches_serial_bitexact`)。
#[allow(clippy::too_many_arguments)]
fn attend_group_scores_ilp(
    qrow: &[f32],
    kb: &[f32],
    row: usize,
    nvis: usize,
    hk: usize,
    head0: usize,
    ng: usize,
    dh: usize,
    kq_scale: f32,
    sc: &mut [f32],
) {
    const L: usize = ATTEND_ILP_LANES;
    let mut i = 0;
    while i < ng {
        let w = (ng - i).min(L);
        // 8 レーン固定で回すため、余りは末尾 head で埋める (値は捨てる)。
        let mut off = [0usize; L];
        for k in 0..L {
            let h = if k < w { head0 + i + k } else { head0 + ng - 1 };
            off[k] = h * dh;
        }
        for j in 0..nvis {
            let krow = &kb[j * row + hk * dh..][..dh];
            let mut acc = [0f32; L];
            for d in 0..dh {
                let kv = krow[d];
                acc[0] += qrow[off[0] + d] * kv;
                acc[1] += qrow[off[1] + d] * kv;
                acc[2] += qrow[off[2] + d] * kv;
                acc[3] += qrow[off[3] + d] * kv;
                acc[4] += qrow[off[4] + d] * kv;
                acc[5] += qrow[off[5] + d] * kv;
                acc[6] += qrow[off[6] + d] * kv;
                acc[7] += qrow[off[7] + d] * kv;
            }
            for k in 0..w {
                sc[(i + k) * nvis + j] = acc[k] * kq_scale;
            }
        }
        i += w;
    }
}

/// 従来版 (基準実装): head ごとに 1 本の累積で d 昇順に足す。
#[allow(clippy::too_many_arguments)]
fn attend_group_scores_serial(
    qrow: &[f32],
    kb: &[f32],
    row: usize,
    nvis: usize,
    hk: usize,
    head0: usize,
    ng: usize,
    dh: usize,
    kq_scale: f32,
    sc: &mut [f32],
) {
    for j in 0..nvis {
        let krow = &kb[j * row + hk * dh..][..dh];
        for li in 0..ng {
            let qh = &qrow[(head0 + li) * dh..][..dh];
            let mut acc = 0f32;
            for d in 0..dh {
                acc += qh[d] * krow[d];
            }
            sc[li * nvis + j] = acc * kq_scale;
        }
    }
}

impl AttnLayer {
    /// 出力ゲート: `attn * sigmoid(gate)` (要素ごと)。
    pub fn gate_mul(&self, attn: &[f32], gate: &[f32]) -> Result<Vec<f32>> {
        if attn.len() != self.q_dim() || gate.len() != self.q_dim() {
            bail!(
                "gate_mul: 長さ {} / {} が n_head * head_dim = {} と違う",
                attn.len(),
                gate.len(),
                self.q_dim()
            );
        }
        Ok(attn
            .iter()
            .zip(gate.iter())
            .map(|(a, g)| a * sigmoid(*g))
            .collect())
    }

    /// `attn_output` の投影 (`n_head * head_dim` → `n_embd`)。
    pub fn project_out(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.n_embd];
        self.wo.gemv_label("attn_out", x, &mut out)?;
        Ok(out)
    }

    /// 1 トークンぶん通す: 投影 → 切り分け → 正規化+rope → キャッシュに積む →
    /// attention → 出力ゲート → `attn_output`。
    pub fn forward_token(
        &mut self,
        cur: &[f32],
        cache: &mut AttnCache,
        layer: usize,
        pos: usize,
    ) -> Result<Vec<f32>> {
        self.forward_token_impl(cur, cache, layer, pos, None)
    }

    /// [`AttnLayer::forward_token`] の「見る cell を限定する」版。
    /// attention だけ [`AttnLayer::attend_visible`] に差し替える (投影・rope・
    /// ゲート・`attn_output` は同じ)。
    pub fn forward_token_visible(
        &mut self,
        cur: &[f32],
        cache: &mut AttnCache,
        layer: usize,
        pos: usize,
        cells: &[usize],
    ) -> Result<Vec<f32>> {
        self.forward_token_impl(cur, cache, layer, pos, Some(cells))
    }

    /// task 179: 1 層をデバイスで閉じる経路 (`DENNO_FULL_DEC_DEV`・既定 off)。
    ///
    /// `None` = この回は従来のホスト経路 (形・ミラー・PTX のどれかが欠けた)。
    /// 成功したらホスト KV キャッシュへ行を push してから層の出力を返す。
    #[allow(clippy::too_many_arguments)]
    fn dev_forward(
        &mut self,
        cur: &[f32],
        cache: &mut AttnCache,
        layer: usize,
        pos: usize,
        cells: Option<&[usize]>,
    ) -> Result<Option<Vec<f32>>> {
        #[cfg(feature = "cuda")]
        {
            // task 468: `cur` が空 = 直前の mix の鎖が defer した回 (入力は鎖が
            // デバイスに残した `mixed`)。控えが無ければ**黙って別経路で計算せずに**
            // 要求を落とす (空の入力で層を回さない)。
            let x_dev = if cur.is_empty() {
                match crate::cuda::full_x_in_mix_take(self.n_embd) {
                    Some(p) => Some(p),
                    None => bail!(
                        "full attn: 入力が空で mix の控えも無い (DENNO_MIX_NOWAIT=full の前提が崩れた)"
                    ),
                }
            } else {
                None
            };
            if cells.is_none() && crate::cuda::dec_full_dev::on() {
                // 連結できた層は 1 本、できない層 (q/k/v で型が違う) は 3 本。
                // どちらも同じ入力 cur を取り、`qkv` バッファの行範囲へ書く。
                let units: Vec<crate::cuda::dec_full_dev::Unit<'_>> = self
                    .qkv
                    .gemv_units()
                    .iter()
                    .enumerate()
                    .map(|(i, u)| crate::cuda::dec_full_dev::Unit {
                        uid: u.uid(),
                        ty: u.ty(),
                        blocks: u.blocks().as_slice(),
                        k: u.k(),
                        n: u.n(),
                        out_row: self.qkv.range(i).start,
                    })
                    .collect();
                {
                    let call = crate::cuda::dec_full_dev::Call {
                        cache_id: cache.id(),
                        n_layer: cache.n_layer(),
                        layer,
                        layer_gen: cache.gen(layer)?,
                        len: cache.len(layer)? + 1,
                        kv_dim: self.kv_dim(),
                        heads: self.n_head,
                        group: self.heads_per_kv(),
                        dh: self.head_dim,
                        scale: self.kq_scale,
                        n_rot: self.n_rot,
                        pos,
                        theta: self.rope_theta,
                        eps: self.rms_eps,
                        q_norm: &self.q_norm,
                        k_norm: &self.k_norm,
                        qkv_units: &units,
                        qkv_k: self.qkv.k(),
                        qkv_n: self.qkv.n(),
                        q_off: self.qkv.range(0).start,
                        k_off: self.qkv.range(1).start,
                        v_off: self.qkv.range(2).start,
                        wo_uid: self.wo.uid(),
                        wo_ty: self.wo.ty(),
                        wo_blocks: self.wo.blocks().as_slice(),
                        wo_k: self.wo.k(),
                        wo_n: self.wo.n(),
                        n_embd: self.n_embd,
                        cur,
                        // task 572: ミラーが遅れている回に埋めるためのホスト K/V
                        // (`len - 1` 行ぶん。今の行はデバイス側で作る)。
                        k_host: cache.k(layer)?,
                        v_host: cache.v(layer)?,
                        x_dev,
                    };
                    if let Some(o) = crate::cuda::dec_full_dev::forward(&call) {
                        cache.push(layer, &o.k, &o.v)?;
                        return Ok(Some(o.out));
                    }
                }
            }
            if x_dev.is_some() {
                // defer した層で device 経路が走らなかった = ホストの `cur` は無い。
                // 空の入力で CPU 経路へ落ちない (fail loud)。
                bail!("full attn: 入力をデバイスから読む回で device 経路が走らなかった");
            }
        }
        let _ = (cur, cache, layer, pos, cells);
        Ok(None)
    }

    fn forward_token_impl(
        &mut self,
        cur: &[f32],
        cache: &mut AttnCache,
        layer: usize,
        pos: usize,
        cells: Option<&[usize]>,
    ) -> Result<Vec<f32>> {
        // task 132: full attention 層の decode 時間を q4prof の A_FULL に積む
        // (範囲は prefill の `forward_batch` と同じ = 投影から出力投影まで)。
        // attend 本体には触らない (task 133 の GPU 化と衝突しないよう、
        // タイマーはこの関数の頭と末尾だけ)。task 133 側も同じ場所で
        // stamp していたので、merge で二重に取らないようここ 1 箇所に寄せた
        // (A_FULL への加算も末尾の 1 回だけ)。
        let t_all = q4prof::stamp();
        // task 468: 空は「入力はデバイス側 (mix の鎖の `mixed`)」の合図。
        if cur.len() != self.n_embd && !cur.is_empty() {
            bail!(
                "AttnLayer::forward_token: 入力長 {} が n_embd = {} と違う",
                cur.len(),
                self.n_embd
            );
        }
        // task 179: デバイス経路 (成功したらそこで層が終わる)。
        let out = match self.dev_forward(cur, cache, layer, pos, cells)? {
            Some(o) => o,
            None => {
                // task 72: q / k / v は同じ入力 cur を取るので 1 回の GEMV で得る。
                // 行は独立なので、個別に投影した場合とビット一致する。
                let proj = self.project_qkv_concat(cur)?;
                // task 179: ホスト仕事を名前付きで測る (`DENNO_GDN_DEC_KPROF`)。
                // 計測が off のときは closure をそのまま呼ぶだけ (分岐 1 回)。
                macro_rules! kp_step {
                    ($name:expr, $e:expr) => {{
                        #[cfg(feature = "cuda")]
                        {
                            crate::cuda::dec_kprof::step($name, || $e)
                        }
                        #[cfg(not(feature = "cuda"))]
                        {
                            $e
                        }
                    }};
                }
                let (mut q, gate) =
                    kp_step!("kv_split", self.split_q_gate(self.proj_part(&proj, 0)))?;
                kp_step!("rope_q", self.norm_rope_q(&mut q, pos))?;

                let mut k = kp_step!("k_take", self.proj_part(&proj, 1).to_vec());
                kp_step!("rope_k", self.norm_rope_k(&mut k, pos))?;
                let v = kp_step!("v_take", self.proj_part(&proj, 2).to_vec());

                // 積んでから全 len に対して attention (参照実装の KV 書き込みと同じ順)。
                kp_step!("cache_push", cache.push(layer, &k, &v))?;
                let attn = match cells {
                    None => self.attend_decode(&q, cache, layer)?,
                    Some(c) => self.attend_visible(&q, cache, layer, c)?,
                };
                let gated = kp_step!("gate_mul", self.gate_mul(&attn, &gate))?;
                self.project_out(&gated)?
            }
        };
        if let Some(t) = t_all {
            q4prof::add(&q4prof::A_FULL, t);
        }
        Ok(out)
    }

    /// 1 トークンあたりの重みバイト数 (量子化ブロック + norm)。
    pub fn weight_bytes(&self) -> usize {
        self.qkv.weight_bytes()
            + self.wo.weight_bytes()
            + self.q_norm.len() * 4
            + self.k_norm.len() * 4
    }
}

// ---------------------------------------------------------------------------
// 全層をまとめる差し替え口
// ---------------------------------------------------------------------------

/// full attention 層 12 本をまとめ、[`LayerAttn`] として回す。
///
/// ssm 層 (`layers[il] == None`) に来たら「担当外」を返す。F2 の
/// [`crate::model::qwen4exp_ssm::SsmLayer`] との合成は F5 で行う。
pub struct FullAttn {
    n_embd: usize,
    layers: Vec<Option<AttnLayer>>,
    cache: AttnCache,
    pos: usize,
    /// full attention 層ごとに「このトークンで既に積んだか」。同じ層を 1 トークンで
    /// 二度通したときに黙って二重 push しないための番人。全層が揃ったら false に戻す。
    /// QSA (indexer による key 選択)。`DENNO_QSA=1` のときだけ `Some`。
    /// 既定 (`DENNO_QSA` 未設定 / 0) は `None` で、indexer のテンソルは読まない
    /// (dense 経路そのまま・追加確保なし)。
    qsa: Option<QsaState>,
}

/// `DENNO_QSA=1` のときだけ QSA 選択を有効にする (既定 0 = dense 経路そのまま)。
/// `"1"` 以外 (`"true"` / `"yes"` など) は無効として扱う (取り違えを増やさない)。
fn qsa_from_env() -> bool {
    matches!(std::env::var("DENNO_QSA").as_deref(), Ok("1"))
}

impl FullAttn {
    /// 実 GGUF から組む。full attention 層のテンソルだけを読む
    /// (ssm 層のテンソルは F2 の担当)。
    ///
    /// QSA は環境変数 `DENNO_QSA` で切り替える (`1` のときだけ indexer を組む)。
    pub fn from_gguf(f: &GgufFile, p: &Qwen4ExpParams, max_ctx: usize) -> Result<Self> {
        Self::from_gguf_with(f, p, max_ctx, qsa_from_env())
    }

    /// QSA の有無を明示する版 (テストが環境変数に触らずに両経路を比べるため)。
    pub fn from_gguf_with(
        f: &GgufFile,
        p: &Qwen4ExpParams,
        max_ctx: usize,
        use_qsa: bool,
    ) -> Result<Self> {
        if p.full_attn_interval == 0 {
            bail!("FullAttn::from_gguf: full_attention_interval = 0 では層を選べない");
        }
        let mut layers = Vec::with_capacity(p.n_layer);
        let mut n_full = 0usize;
        for il in 0..p.n_layer {
            match p.layer_kind(il)? {
                LayerKind::FullAttn => {
                    layers.push(Some(
                        AttnLayer::from_gguf(f, p, il)
                            .with_context(|| format!("層 {il} (full attention)"))?,
                    ));
                    n_full += 1;
                }
                LayerKind::Ssm => layers.push(None),
            }
        }
        let want = (p.n_layer + p.full_attn_interval - 1) / p.full_attn_interval;
        if n_full != want {
            bail!(
                "FullAttn::from_gguf: full attention 層が {n_full} 本 (期待 {want} 本 = block_count {} / interval {})",
                p.n_layer,
                p.full_attn_interval
            );
        }
        let cache = AttnCache::new(p.n_layer, p.n_head_kv, p.n_embd_head_k, max_ctx)?;
        let _layers_len = layers.len();
        // QSA を切っているときは indexer のテンソルに触らない (dense 経路の前提を変えない)。
        let qsa = if use_qsa {
            Some(QsaState::from_gguf(f, p, max_ctx).context("FullAttn: QSA を組めない")?)
        } else {
            None
        };
        Ok(Self {
            n_embd: p.n_embd,
            layers,
            cache,
            pos: 0,
            qsa,
        })
    }

    /// 次に積む位置 (= これまでに通したトークン数)
    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }
    pub fn cache(&self) -> &AttnCache {
        &self.cache
    }
    pub fn cache_mut(&mut self) -> &mut AttnCache {
        &mut self.cache
    }
    /// 層 `il` が full attention なら重みを返す (ssm 層・範囲外は `None`)。
    pub fn layer(&self, il: usize) -> Option<&AttnLayer> {
        self.layers.get(il).and_then(|l| l.as_ref())
    }
    /// 層 `il` が full attention の担当か。
    pub fn is_full(&self, il: usize) -> bool {
        matches!(self.layers.get(il), Some(Some(_)))
    }
    /// キャッシュを空にし、位置も 0 に戻す。
    pub fn reset(&mut self) {
        // task 553: 保留にした KV を先に積んでから空にする (積んだまま捨てると
        // 次のリクエストの最初の層チャンクが前の文脈の行を積む)。
        #[cfg(feature = "cuda")]
        {
            let _ = self.kv_flush_deferred();
        }
        self.cache.clear_all();
        self.pos = 0;
        if let Some(q) = self.qsa.as_mut() {
            q.reset();
        }
    }

    /// QSA の状態 (無効なら `None`)。
    pub fn qsa(&self) -> Option<&QsaState> {
        self.qsa.as_ref()
    }

    /// QSA の重みバイト数 (無効なら 0)。呼び出し側が容量を見積もるための値で、
    /// 生キー / pool の作業域は含まない (それは文脈長に比例する)。
    pub fn qsa_weight_bytes(&self) -> usize {
        self.qsa.as_ref().map_or(0, |q| q.weight_bytes())
    }

    /// P109: spec decode の巻き戻しに対応するか。
    ///
    /// KV は「長さを戻す」だけで復元できるが、QSA は indexer にトークンごとの
    /// 生キーを積むので長さを戻すだけでは復元できない (非対応)。
    pub fn spec_restorable(&self) -> bool {
        self.qsa.is_none()
    }

    /// P109: KV の層ごとの長さと pos を保存する。
    pub fn spec_snapshot(&self) -> SpecFullSnap {
        SpecFullSnap {
            pos: self.pos,
            lens: self.cache.lens().to_vec(),
        }
    }

    /// P109: KV をスナップショット時の長さへ戻す (領域は残る)。
    pub fn spec_restore(&mut self, snap: &SpecFullSnap) -> Result<()> {
        if self.qsa.is_some() {
            bail!("FullAttn::spec_restore: QSA 有効時は spec の巻き戻しに非対応");
        }
        if snap.lens.len() != self.cache.n_layer() {
            bail!(
                "FullAttn::spec_restore: スナップショットの層数 {} がキャッシュの層数 {} と違う",
                snap.lens.len(),
                self.cache.n_layer()
            );
        }
        // task 553: 保留にした KV を先に積む (積まずに切り詰めると、あとから
        // 巻き戻した位置の行が積まれて長さが合わなくなる)。
        #[cfg(feature = "cuda")]
        self.kv_flush_deferred()?;
        for (layer, &len) in snap.lens.iter().enumerate() {
            self.cache.truncate_layer(layer, len)?;
        }
        self.pos = snap.pos;
        Ok(())
    }

    /// [`LayerAttn::forward`] の anyhow 版 (テストと F5 の合成から使う)。
    pub fn forward_token(&mut self, layer: usize, cur: &[f32]) -> Result<Vec<f32>> {
        // task 177: full attention 1 層の操作別内訳 (`DENNO_GDN_DEC_KPROF`・既定 off)。
        // guard の drop (この関数の出口) で表を出す。cuda feature 無しでは
        // `crate::cuda` が無いので、束縛ごと落とす (数値経路は変わらない)。
        #[cfg(feature = "cuda")]
        let _kp_win = crate::cuda::dec_kprof::window(
            crate::cuda::dec_kprof::FULL,
            layer,
            crate::cuda::dec_kprof::cur_pos(),
            0,
        );
        // task 468: 空は「入力はデバイス側 (mix の鎖の `mixed`)」の合図。長さの
        // 検査は `forward_token_impl` / `dev_forward` が行い、device 経路が
        // 走らなければ要求を落とす (空のまま CPU 経路へ落ちない)。
        let cur_dev = cur.is_empty();
        if cur.len() != self.n_embd && !cur_dev {
            bail!(
                "FullAttn::forward: 入力長 {} が n_embd = {} と違う",
                cur.len(),
                self.n_embd
            );
        }
        // QSA は生キーを `cur` から作るので、空の入力では回せない (fail loud)。
        if cur_dev {
            #[cfg(feature = "cuda")]
            if self.qsa.as_ref().is_some_and(|q| q.is_qsa(layer)) {
                bail!("FullAttn::forward: 入力が空の層で QSA は回せない");
            }
        }
        let Some(slot) = self.layers.get(layer) else {
            bail!("FullAttn::forward: 層 {layer} は範囲外 (n_layer = {})", self.layers.len());
        };
        if slot.is_none() {
            bail!("FullAttn::forward: 層 {layer} は ssm 層で full attention の担当外 (F5 で合成する)");
        }
        // 位置は**層ごとのキャッシュ長**から取る。層優先の prefill では、層 L の
        // t 番目を積む時点で他層は既に t+1 番目まで進んでいるため、全層で共有する
        // `pos` は使えない (逐次経路では全層が同じ長さなので値は一致する)。
        // 二重 push の番人は置かない。層ごとの長さが位置そのものなので、同じ層を
        // 続けて 2 回呼ばれた場合と「次のトークン」が区別できない (token-major の
        // 共有 pos があって初めて区別できた)。守りは 16 トークンの参照一致
        // (real_model_greedy_matches_llamacpp) と全テストで取る。
        // task 553: 保留にした KV を先に積む (`cache.len` を読む前)。decode では
        // prefill の最後の層チャンクの保留がここで降りる。
        #[cfg(feature = "cuda")]
        self.kv_flush_deferred()?;
        let pos = self.cache.len(layer)?;
        if pos >= self.cache.max_ctx() {
            bail!("FullAttn::forward: 層 {layer} が容量 max_ctx = {} に達した", self.cache.max_ctx());
        }
        let l = self.layers[layer].as_mut().expect("上の is_none で除外済み");
        // QSA 層なら、このトークンの生キーを indexer に積んで見える cell を貰う。
        // 積むのは attention の投影より前 (どちらも `cur` だけに依存し、順序は
        // 数値に影響しない)。QSA 無効時は何も確保しない。
        let cells = match self.qsa.as_mut() {
            Some(q) if q.is_qsa(layer) => Some(q.push_token(layer, cur, pos)?),
            _ => None,
        };
        let out = match cells.as_deref() {
            Some(c) => l.forward_token_visible(cur, &mut self.cache, layer, pos, c)?,
            None => l.forward_token(cur, &mut self.cache, layer, pos)?,
        };
        // 対外的な「何トークン進んだか」は最大値で持つ (診断とリセット用)。
        if self.pos < pos + 1 {
            self.pos = pos + 1;
        }
        Ok(out)
    }

    /// チャンクぶんの full attention 層をまとめて回す (バッチ prefill 用)。
    ///
    /// [`FullAttn::forward_token`] をトークン順に呼んだ場合とビット一致する。
    /// 変えるのは (1) 4 本の投影をチャンクで 1 回にまとめる ([`gemv_batch`] は
    /// 1 トークン版と同じカーネル・同じ丸め順)、(2) `attend` を
    /// [`AttnLayer::attend_batch`] (KV を 1 回走査) にする、の 2 点だけ。
    /// KV キャッシュへは `forward_token` と同じくトークン順に push するので、
    /// 積まれる内容も順序も同じ。位置は層ごとのキャッシュ長から取る
    /// (`forward_token` と同じ規則)。
    ///
    /// 1 トークンのチャンクと QSA 層 (`DENNO_QSA=1` で選択が有効な層) は
    /// 逐次経路 ([`FullAttn::forward_token`]) に任せる。QSA の選択結果は
    /// トークンごとに依存するので dense のバッチ経路と混ぜない。
    pub fn forward_batch(&mut self, layer: usize, curs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let e = self.n_embd;
        let mut flat = Vec::with_capacity(curs.len() * e);
        for (i, cur) in curs.iter().enumerate() {
            if cur.len() != e {
                bail!(
                    "FullAttn::forward_batch: トークン {i} の入力長 {} が n_embd = {e} と違う",
                    cur.len()
                );
            }
            flat.extend_from_slice(cur);
        }
        let outs = self.forward_batch_flat(layer, &flat, curs.len())?;
        Ok(outs.chunks_exact(e).map(|c| c.to_vec()).collect())
    }

    /// task 553: `DENNO_PF_KV_DEFER` で後ろへ回した KV の書き戻しをここで積む。
    ///
    /// 前の呼び出し (層チャンク) の D2H はそのあいだに GPU が 1 回転ぶん
    /// (mix / MoE / ssm) 働くので、`cuEventSynchronize` はほぼ即返る。
    /// 積むバイト列は従来と同じ (`AttnCache::push_many` の値も同じ)。
    ///
    /// 呼ぶ場所は **`cache.len(layer)` を読む前**でなければならない
    /// (保留があると長さが 1 チャンクぶん短い = 位置がずれる)。
    #[cfg(feature = "cuda")]
    fn kv_flush_deferred(&mut self) -> Result<()> {
        if !crate::cuda::pf_kv_defer_on() {
            return Ok(());
        }
        let cache = &mut self.cache;
        while let Some((layer, nt)) = crate::cuda::pf_kv_wb_peek() {
            let mut err: Option<anyhow::Error> = None;
            // task 553: push の経路 (`DENNO_PF_KV_PUSH` / `DENNO_PF_KV_BULK`) に
            // かかわらず 1 回の `push_many` で積む (値も順序も同じ)。
            let used = crate::cuda::pf_kv_wb_with(|k: &[f32], v: &[f32]| {
                if let Err(e) = cache.push_many(layer, k, v, nt) {
                    err = Some(e);
                }
            });
            if !used {
                let Some((kf, vf)) = crate::cuda::pf_kv_wb_len() else {
                    break;
                };
                if kf == 0 {
                    break;
                }
                let mut k = vec![0f32; kf];
                let mut v = vec![0f32; vf];
                if crate::cuda::pf_kv_wb_copy_into(&mut k, &mut v) {
                    cache.push_many(layer, &k, &v, nt)?;
                }
            }
            if let Some(e) = err {
                return Err(e);
            }
        }
        Ok(())
    }

    /// task 200: [`Self::forward_batch`] の平坦版。入力 `flat` (`nt` 行 ×
    /// `n_embd`) をそのまま使い、出力も平坦な 1 本で返す (トークンごとの
    /// `Vec<f32>` を作らない)。数値は [`Self::forward_batch`] とビット一致する。
    pub fn forward_batch_flat(
        &mut self,
        layer: usize,
        flat: &[f32],
        nt: usize,
    ) -> Result<Vec<f32>> {
        let n_embd = self.n_embd;
        if nt == 0 {
            return Ok(Vec::new());
        }
        // task 553: 保留にした KV を先に積む (`cache.len` を読む前に)。
        #[cfg(feature = "cuda")]
        self.kv_flush_deferred()?;
        if flat.len() != nt * n_embd {
            bail!(
                "FullAttn::forward_batch_flat: 入力長 {} が nt={nt} * n_embd={n_embd} と違う",
                flat.len()
            );
        }
        let Some(slot) = self.layers.get(layer) else {
            bail!(
                "FullAttn::forward_batch_flat: 層 {layer} は範囲外 (n_layer = {})",
                self.layers.len()
            );
        };
        if slot.is_none() {
            bail!("FullAttn::forward_batch_flat: 層 {layer} は ssm 層で full attention の担当外");
        }
        // task 230: 直前の mix を D2H していない (dev-only) のにホスト経路で読むと
        // 古いバイト列になる。デバイス連鎖を通らない分岐のときだけ先に降ろす
        // (通る分岐では `forward_batch_dev` が失敗時に自分で降ろす)。
        #[cfg(feature = "cuda")]
        {
            let dev_chain = crate::model::qwen4exp::pf_full_dev_on()
                || crate::model::qwen4exp::pf_full_fused_on();
            let host_path = !dev_chain || nt == 1 || matches!(&self.qsa, Some(q) if q.is_qsa(layer));
            if host_path {
                crate::cuda::pf_mixed_restore_host(flat.as_ptr() as *mut f32, nt, n_embd);
            }
        }
        if nt == 1 || matches!(&self.qsa, Some(q) if q.is_qsa(layer)) {
            let mut out = Vec::with_capacity(nt * n_embd);
            for t in 0..nt {
                let o = self.forward_token(layer, &flat[t * n_embd..(t + 1) * n_embd])?;
                if o.len() != n_embd {
                    bail!(
                        "FullAttn::forward_batch_flat: トークン {t} の出力長 {} が n_embd = {n_embd} と違う",
                        o.len()
                    );
                }
                out.extend_from_slice(&o);
            }
            return Ok(out);
        }
        let base = self.cache.len(layer)?;
        if base + nt > self.cache.max_ctx() {
            bail!(
                "FullAttn::forward_batch_flat: 層 {layer} が容量 max_ctx = {} を超える ({base} + {nt})",
                self.cache.max_ctx()
            );
        }
        // task 172: 1 チャンクぶんの活性を GPU に置いたまま full 層を閉じる。
        // task 183: `DENNO_PF_FULL_FUSED` は融合 qkv もこの連鎖に載せる
        // (融合 1 本を 1 回の GEMM で撃ち、行オフセットで q/k/v を読む)。
        // (`DENNO_PF_FULL_DEV`。使えない形・環境では None が返り従来経路へ)
        #[cfg(feature = "cuda")]
        if crate::model::qwen4exp::pf_full_dev_on()
            || crate::model::qwen4exp::pf_full_fused_on()
        {
            if let Some(flat_out) = self.forward_batch_dev(layer, flat, nt, base)? {
                return Ok(flat_out);
            }
        }
        // task 200: 入力は呼び出し側の平坦な配列をそのまま読む (連結コピー無し)。

        // P49: 段別の時間 (`DENNO_Q4_PROFILE` か `DENNO_PF_ATT_DBG` のときだけ取る)。
        let t_all = q4prof::stamp();
        q4prof::bump_nt(layer, nt);

        let l = self.layers[layer]
            .as_mut()
            .expect("上の is_none で除外済み");
        let qd = l.q_dim();
        let kv = l.kv_dim();
        let qg = l.qg_dim();

        // 投影はチャンクで 1 回ずつ (トークンごとの `gemv` と同じカーネル)。
        // task 72: q/k/v は 1 本に連結されているので、バッチも 1 回で回す。
        let t_qkv = q4prof::stamp();
        let mut qgs = vec![0f32; nt * qg];
        let mut ks = vec![0f32; nt * kv];
        let mut vs = vec![0f32; nt * kv];
        l.qkv
            .gemv_batch_split(flat, nt, &mut [&mut qgs[..], &mut ks[..], &mut vs[..]])?;
        q4prof::mark_l(t_qkv, layer, q4prof::ST_QKV);

        // 正規化 + rope はトークンごと (pos が違う)。k は rope 後にキャッシュへ積む。
        let t_rope = q4prof::stamp();
        let mut qs = vec![0f32; nt * qd];
        let mut gates = vec![0f32; nt * qd];
        for t in 0..nt {
            let (mut q, gate) = l.split_q_gate(&qgs[t * qg..(t + 1) * qg])?;
            let pos = base + t;
            l.norm_rope_q(&mut q, pos)?;
            qs[t * qd..(t + 1) * qd].copy_from_slice(&q);
            gates[t * qd..(t + 1) * qd].copy_from_slice(&gate);
            l.norm_rope_k(&mut ks[t * kv..(t + 1) * kv], pos)?;
            self.cache.push(
                layer,
                &ks[t * kv..(t + 1) * kv],
                &vs[t * kv..(t + 1) * kv],
            )?;
        }
        q4prof::mark_l(t_rope, layer, q4prof::ST_ROPE);

        let t_att = q4prof::stamp();
        let attn = l.attend_batch(&qs, nt, &self.cache, layer)?;
        q4prof::mark_l(t_att, layer, q4prof::ST_ATTEND);
        let t_gmul = q4prof::stamp();
        let mut gated = vec![0f32; nt * qd];
        for t in 0..nt {
            let g = l.gate_mul(
                &attn[t * qd..(t + 1) * qd],
                &gates[t * qd..(t + 1) * qd],
            )?;
            gated[t * qd..(t + 1) * qd].copy_from_slice(&g);
        }
        q4prof::mark_l(t_gmul, layer, q4prof::ST_GMUL);
        let t_out = q4prof::stamp();
        let mut outs = vec![0f32; nt * n_embd];
        gemv_batch(&l.wo, &gated, nt, &mut outs)?;
        q4prof::mark_l(t_out, layer, q4prof::ST_OUT);
        // full 層の合計 (`dump_attn` の A_FULL。従来は誰も加算していなかった)。
        if let Some(t) = t_all {
            q4prof::add(&q4prof::A_FULL, t);
        }
        // 対外的な「何トークン進んだか」は最大値で持つ (`forward_token` と同じ)。
        if self.pos < base + nt {
            self.pos = base + nt;
        }
        Ok(outs)
    }

    /// task 172: 1 チャンクの full attention を「入力 1 H2D / 出力 1 D2H」で閉じる。
    ///
    /// デバイスの中で qkv 3 射影 → q の per-head RMSNorm + partial NeoX rope →
    /// attention → 出力ゲート → `attn_output` までを通し、ホストとの往復は
    /// 入力行の H2D と出力行の D2H、そして KV をホストのキャッシュへ積むための
    /// k / v の D2H だけにする。
    ///
    /// 使えない形・環境 (重みが融合済み / 量子型が違う / PTX が無い / nt が小さい)
    /// では `Ok(None)` を返す。**ホストの状態は触らない**ので、呼び出し側は
    /// そのまま従来経路を走らせてよい。
    /// task 200: 入力は平坦な配列 (`nt` 行 × `n_embd`) をそのまま受け取り、
    /// 出力も平坦な 1 本で返す (トークンごとの `Vec<f32>` を作らない)。
    /// task 230: `forward_batch_dev_inner` の入口。入力が「D2H していない
    /// (デバイスだけが正)」状態でホスト経路へ落ちると古いバイト列を読むので、
    /// 落ちた (`Ok(None)`) ときだけ 1 回降ろして埋め直す。
    #[cfg(feature = "cuda")]
    fn forward_batch_dev(
        &mut self,
        layer: usize,
        flat: &[f32],
        nt: usize,
        base: usize,
    ) -> Result<Option<Vec<f32>>> {
        let e = self.n_embd;
        let r = self.forward_batch_dev_inner(layer, flat, nt, base);
        if matches!(&r, Ok(None)) {
            crate::cuda::pf_mixed_restore_host(flat.as_ptr() as *mut f32, nt, e);
        }
        r
    }

    #[cfg(feature = "cuda")]
    fn forward_batch_dev_inner(
        &mut self,
        layer: usize,
        flat: &[f32],
        nt: usize,
        base: usize,
    ) -> Result<Option<Vec<f32>>> {
        let e = self.n_embd;
        let l = match self.layers[layer].as_ref() {
            Some(l) => l,
            None => return Ok(None),
        };
        let fused = l.qkv.is_fused();
        // task 183: 融合済み qkv は `DENNO_PF_FULL_FUSED` のときだけ連鎖に載せる
        // (1 回の GEMM + 行オフセットで読む)。融合していない層は従来どおり
        // `DENNO_PF_FULL_DEV` (または FULL_FUSED) で連鎖に載る。
        if fused && !crate::model::qwen4exp::pf_full_fused_on() {
            crate::cuda::pf2_decline(1);
            return Ok(None);
        }
        if !fused && !crate::model::qwen4exp::pf_full_dev_on() && !crate::model::qwen4exp::pf_full_fused_on() {
            crate::cuda::pf2_decline(1);
            return Ok(None);
        }
        if !fused && l.qkv.parts().len() != 3 {
            crate::cuda::pf2_decline(1);
            return Ok(None);
        }
        let qd = l.q_dim();
        let kv = l.kv_dim();
        let gate_src = if fused {
            // 融合 1 本: q|gate (2*qd 行) / k (kv 行) / v (kv 行) が連続。
            let inner = match l.qkv.inner() {
                Some(i) => i,
                None => {
                    crate::cuda::pf2_decline(1);
                    return Ok(None);
                }
            };
            let (r0, r1, r2) = (l.qkv.range(0), l.qkv.range(1), l.qkv.range(2));
            let n_all = inner.n();
            if r0.len() != 2 * qd || r1.len() != kv || r2.len() != kv || r2.end != n_all {
                crate::cuda::pf2_decline(1);
                return Ok(None);
            }
            Some((pf_lin_of(inner), r0.start, r1.start, r2.start, n_all))
        } else {
            None
        };
        let wo_lin = pf_lin_of(&l.wo);
        let cs = match rope_cs_cached(nt, base, l.n_rot, l.rope_theta) {
            Some(v) => v,
            None => {
                crate::cuda::pf2_decline(1);
                return Ok(None);
            }
        };
        // task 393: `DENNO_PF_KV_BULK` では k / v の一時バッファをスレッドで
        // 使い回す (チャンクごとの `vec![0f32; n]` は 14k で 84 回 x 8 MB =
        // 672 MB の新しいページを踏み、マイナーフォルトとして露出する)。
        let kv_bulk = pf_kv_bulk_on();
        let mut kv_scratch = KvBulkScratch::take(nt * kv, kv_bulk);
        let cache_id = self.cache.id();
        let n_layer = self.cache.n_layer();
        let gen = self.cache.gen(layer)?;
        let t_total = base + nt;
        // task 553: この呼び出しの D2H を実際に積めたかを、通し番号の前後で見る。
        let kv_seq0 = crate::cuda::pf_kv_wb_seq();
        // 前半: qkv (+ qk norm/rope)。k / v はホストへ戻る。
        let ok = if let Some((lin, q_off, k_off, v_off, _n_all)) = gate_src {
            crate::cuda::pf_full_qkv_fused(
                &flat,
                nt,
                e,
                lin,
                q_off,
                k_off,
                v_off,
                &l.q_norm,
                &l.k_norm,
                &cs,
                l.n_head,
                l.n_head_kv,
                l.head_dim,
                l.n_rot,
                l.rms_eps,
                cache_id,
                n_layer,
                layer,
                gen,
                t_total,
                base,
                &mut kv_scratch.k,
                &mut kv_scratch.v,
            )
        } else {
            let parts = l.qkv.parts();
            let (q_lin, k_lin, v_lin) = (
                pf_lin_of(&parts[0]),
                pf_lin_of(&parts[1]),
                pf_lin_of(&parts[2]),
            );
            crate::cuda::pf_full_qkv(
                &flat,
                nt,
                e,
                q_lin,
                k_lin,
                v_lin,
                &l.q_norm,
                &l.k_norm,
                &cs,
                l.n_head,
                l.n_head_kv,
                l.head_dim,
                l.n_rot,
                l.rms_eps,
                cache_id,
                n_layer,
                layer,
                gen,
                t_total,
                base,
                &mut kv_scratch.k,
                &mut kv_scratch.v,
            )
        };
        if !ok {
            crate::cuda::pf_kv_wb_discard();
            return Ok(None);
        }
        // task 369: k/v の D2H を非同期で積んだとき (`DENNO_PF_KV_ASYNC`) は、
        // `pf_full_out` がホスト KV を読まないと分かる間だけ push を後ろへ回す。
        // それ以外は従来どおり「先に積んでから後半へ」。
        let wb_deferred = crate::cuda::pf_full_mirror_direct(cache_id, layer, gen, base + nt, kv);
        // KV は従来経路と同じ順序・同じ値でホストのキャッシュへ積む。
        if !wb_deferred {
            crate::cuda::pf_kv_wb_copy_into(&mut kv_scratch.k, &mut kv_scratch.v);
            if kv_bulk {
                self.cache
                    .push_many(layer, &kv_scratch.k, &kv_scratch.v, nt)?;
            } else {
                for t in 0..nt {
                    self.cache.push(
                        layer,
                        &kv_scratch.k[t * kv..(t + 1) * kv],
                        &kv_scratch.v[t * kv..(t + 1) * kv],
                    )?;
                }
            }
        }
        let kb = self.cache.k(layer)?;
        let vb = self.cache.v(layer)?;
        // task 308: 層出力をデバイスに残す (`DENNO_PF_FULL_DEVRES`)。呼び出し側が
        // 「combine がデバイスを読む」と決めたときだけ。D2H の代わりに
        // 出力バッファのポインタを記録し、直後の combine がそのまま読む。
        let keep_dev =
            crate::cuda::pf_attn_dev_requested() && crate::model::qwen4exp::pf_full_devres_on();
        // 分岐が実際に発火した証拠を lab のログに 1 回だけ出す。
        if keep_dev {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                eprintln!("[pf308] full 層の出力をデバイスに残す (DENNO_PF_FULL_DEVRES)");
            });
        }
        let mut flat_out = if keep_dev {
            Vec::new()
        } else {
            vec![0f32; nt * e]
        };
        let done = crate::cuda::pf_full_out(
            cache_id,
            n_layer,
            layer,
            gen,
            t_total,
            base,
            nt,
            l.n_head,
            l.heads_per_kv(),
            l.head_dim,
            kv,
            l.kq_scale,
            kb,
            vb,
            wo_lin,
            e,
            gate_src.is_some(),
            gate_src.map(|g| g.1).unwrap_or(0),
            gate_src.map(|g| g.4).unwrap_or(0),
            keep_dev,
            &mut flat_out,
        );
        if !done {
            crate::cuda::pf_kv_wb_discard();
            // 後半で落ちたら積んだ KV を巻き戻す (従来経路が二重に積まない)。
            self.cache.truncate_layer(layer, base)?;
            return Ok(None);
        }
        if wb_deferred {
            // ここで初めて転送を待つ (attention と out のカーネルの裏に隠れる)。
            // `DENNO_PF_KV_PUSH` では pinned から直接積む (ks/vs への写しを省く)。
            // task 393: `DENNO_PF_KV_BULK` では pinned から **1 回の写し**で積む
            // (2,048 回の `push` を 1 回の `push_many` にする。値は同じ)。
            //
            // task 553: `DENNO_PF_KV_DEFER` では、この層チャンクの D2H が保留に
            // 載っているなら積むのを次の呼び出し (次の層チャンク) の頭まで回す。
            // 次の `forward_batch_flat` / `forward_token` が `kv_flush_deferred`
            // で積む。1 回転ぶん GPU が働くので `cuEventSynchronize` が消える。
            let kv_defer_this = crate::cuda::pf_kv_defer_on()
                && crate::cuda::pf_kv_wb_seq() > kv_seq0
                && crate::cuda::pf_kv_wb_peek() == Some((layer, nt));
            if kv_defer_this {
                crate::cuda::pf_kv_defer_note();
            } else {
                let mut err = None;
                let used = (crate::cuda::pf_kv_push_on() || kv_bulk)
                    && crate::cuda::pf_kv_wb_with(|k: &[f32], v: &[f32]| {
                        if kv_bulk {
                            if let Err(e) = self.cache.push_many(layer, k, v, nt) {
                                err = Some(e);
                            }
                            return;
                        }
                        for t in 0..nt {
                            if let Err(e) = self.cache.push(
                                layer,
                                &k[t * kv..(t + 1) * kv],
                                &v[t * kv..(t + 1) * kv],
                            ) {
                                err = Some(e);
                                return;
                            }
                        }
                    });
                if !used {
                    crate::cuda::pf_kv_wb_copy_into(&mut kv_scratch.k, &mut kv_scratch.v);
                    if kv_bulk {
                        self.cache
                            .push_many(layer, &kv_scratch.k, &kv_scratch.v, nt)?;
                    } else {
                        for t in 0..nt {
                            self.cache.push(
                                layer,
                                &kv_scratch.k[t * kv..(t + 1) * kv],
                                &kv_scratch.v[t * kv..(t + 1) * kv],
                            )?;
                        }
                    }
                }
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }
        if self.pos < base + nt {
            self.pos = base + nt;
        }
        // task 308: デバイスに残した (空の Vec が「combine はデバイスを読む」の印)。
        // 記録が無いまま空を返すと combine が落ちるので、契約をここで確かめる。
        debug_assert!(
            !keep_dev || crate::cuda::pf_attn_dev_peek(nt, e),
            "keep_dev なのに層出力の記録が無い"
        );
        Ok(Some(flat_out))
    }
}

/// task 206: [`FullAttn`] の系列状態 (KV と位置)。
///
/// KV は [`AttnCache`] ごと移す (コピーしない)。`AttnCache` は id と層ごとの
/// 世代を持つので、文脈を入れ替えても GPU ミラー (id 引き) はそのまま使える
/// — 元の文脈へ戻したとき、デバイス側の行はそのまま残っている。
pub struct FullSeqState {
    cache: AttnCache,
    pos: usize,
}

impl LayerAttn for FullAttn {
    fn forward(
        &mut self,
        layer: usize,
        cur: &[f32],
    ) -> std::result::Result<Vec<f32>, Qwen4ExpError> {
        self.forward_token(layer, cur)
            .map_err(|e| Qwen4ExpError(vec![format!("{e:#}")]))
    }

    /// task 468: full attention の device 経路が、mix の鎖がデバイスに残した
    /// `mixed` を qkv GEMV の入力にそのまま使えるか。
    ///
    /// 形の静的検査はモデル固定なのでここでは見ない (崩れていたら
    /// `dev_forward` が要求を落とす = 黙って別経路で計算しない)。
    fn takes_dev_input(&self, layer: usize) -> bool {
        #[cfg(feature = "cuda")]
        {
            if !crate::cuda::mix_nowait_full_on() || !crate::cuda::gdn_x_mix_on() {
                return false;
            }
            let Ok(len) = self.cache.len(layer) else {
                return false;
            };
            let Ok(gen) = self.cache.gen(layer) else {
                return false;
            };
            crate::cuda::dec_full_dev::dev_input_ok(len + 1)
                // 種の無いミラー (新しい文脈の最初の層) では device 経路が
                // 従来経路へ落ちるので defer しない (その回はホストの cur が要る)。
                && crate::cuda::dec_full_dev::mirror_ready(
                    self.cache.id(),
                    self.cache.n_layer(),
                    self.cache.n_head_kv() * self.cache.head_dim(),
                    layer,
                    gen,
                    len + 1,
                )
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = layer;
            false
        }
    }

    /// チャンクぶんの full attention を KV 1 回走査で回す
    /// ([`FullAttn::forward_batch`])。1 トークン版とビット一致する。
    fn forward_batch(
        &mut self,
        layer: usize,
        curs: &[Vec<f32>],
    ) -> std::result::Result<Vec<Vec<f32>>, Qwen4ExpError> {
        FullAttn::forward_batch(self, layer, curs)
            .map_err(|e| Qwen4ExpError(vec![format!("{e:#}")]))
    }

    /// task 200: 平坦なまま受けて平坦なまま返す ([`FullAttn::forward_batch_flat`])。
    fn forward_batch_flat(
        &mut self,
        layer: usize,
        flat: &[f32],
        nt: usize,
    ) -> std::result::Result<Vec<f32>, Qwen4ExpError> {
        FullAttn::forward_batch_flat(self, layer, flat, nt)
            .map_err(|e| Qwen4ExpError(vec![format!("{e:#}")]))
    }

    /// 層優先の順序でも安全。KV は層ごとに独立して持ち、forward は 1 層に
    /// 1 トークンを積むだけなので、層優先でも各層の中ではトークン順が保たれる。
    fn layer_major_safe(&self) -> bool {
        true
    }

    /// P118: KV・pos・QSA を空にする (固有の [`FullAttn::reset`] へ委譲)。
    fn reset(&mut self) {
        FullAttn::reset(self)
    }

    /// task 553: 後ろへ回した KV の書き戻しを今すぐ積む。
    fn flush_deferred(
        &mut self,
    ) -> std::result::Result<(), crate::model::qwen4exp::Qwen4ExpError> {
        #[cfg(feature = "cuda")]
        {
            self.kv_flush_deferred()
                .map_err(|e| crate::model::qwen4exp::Qwen4ExpError(vec![format!("{e:#}")]))
        }
        #[cfg(not(feature = "cuda"))]
        {
            Ok(())
        }
    }

    /// P109: QSA 無効なら KV の長さ戻しで巻き戻せる。
    fn spec_restorable(&self) -> bool {
        FullAttn::spec_restorable(self)
    }

    /// P109: KV の層ごとの長さと pos を [`SpecFullSnap`] で保存する。
    fn spec_snapshot(&self) -> Box<dyn std::any::Any + Send> {
        Box::new(FullAttn::spec_snapshot(self))
    }

    /// P109: [`SpecFullSnap`] へ戻す (KV は長さを戻すだけ。領域は残る)。
    fn spec_restore(&mut self, snap: &dyn std::any::Any) -> std::result::Result<(), Qwen4ExpError> {
        let s = snap
            .downcast_ref::<SpecFullSnap>()
            .expect("FullAttn::spec_restore: スナップショットの型が違う");
        FullAttn::spec_restore(self, s).map_err(|e| Qwen4ExpError(vec![format!("{e:#}")]))
    }

    /// task 206: KV と pos を move で差し替えられる。QSA 有効時は indexer の
    /// 生キー (文脈長ぶん) を運ぶ口が無いので非対応。
    fn seq_state_supported(&self) -> bool {
        self.qsa.is_none()
    }

    /// task 206: KV ([`AttnCache`]) と pos を取り出し、空の cache と pos = 0 を置く。
    fn seq_state_take(&mut self) -> Option<SeqState> {
        if self.qsa.is_some() {
            return None;
        }
        let fresh = AttnCache::new(
            self.cache.n_layer(),
            self.cache.n_head_kv(),
            self.cache.head_dim(),
            self.cache.max_ctx(),
        )
        .ok()?;
        let bytes = self.cache.bytes() + std::mem::size_of::<usize>();
        let cache = std::mem::replace(&mut self.cache, fresh);
        let pos = std::mem::replace(&mut self.pos, 0);
        Some(SeqState::new(Box::new(FullSeqState { cache, pos }), bytes))
    }

    /// task 206: KV と pos を戻す。形状が違えば `Err` (状態は変えない)。
    fn seq_state_put(&mut self, st: SeqState) -> std::result::Result<(), Qwen4ExpError> {
        let s = st
            .into_inner()
            .downcast::<FullSeqState>()
            .map_err(|_| one("FullAttn::seq_state_put: 状態の型が違う"))?;
        if s.cache.n_layer() != self.cache.n_layer()
            || s.cache.n_head_kv() != self.cache.n_head_kv()
            || s.cache.head_dim() != self.cache.head_dim()
            || s.cache.max_ctx() != self.cache.max_ctx()
        {
            return Err(one("FullAttn::seq_state_put: KV の形状が今のモデルと違う"));
        }
        self.cache = s.cache;
        self.pos = s.pos;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GGUF からの読み出し
// ---------------------------------------------------------------------------

/// `(ne0, ne1)` が期待どおりで、余次元が 1 であることを確かめる。
fn expect_2d(f: &GgufFile, name: &str, k: usize, n: usize) -> Result<()> {
    let t = f
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("テンソル {name} が GGUF に無い"))?;
    if t.dims[0] as usize != k || t.dims[1] as usize != n {
        bail!("{name}: ne={:?} が期待 [{k}, {n}] と違う", &t.dims[..2]);
    }
    if t.dims[2] != 1 || t.dims[3] != 1 {
        bail!("{name}: 2 次元を超えるテンソル (ne={:?})", t.dims);
    }
    Ok(())
}

/// `ne0 == n` の 1 次元テンソルであることを確かめる。
fn expect_1d(f: &GgufFile, name: &str, n: usize) -> Result<()> {
    let t = f
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("テンソル {name} が GGUF に無い"))?;
    if t.dims[0] as usize != n || t.dims[1..].iter().any(|&d| d != 1) {
        bail!("{name}: ne={:?} が期待 [{n}] と違う", t.dims);
    }
    Ok(())
}

/// [`GgufLinear`] の `gemv` が扱える型か。
fn gemv_supported(ty: GgmlType) -> bool {
    // 融合カーネルの有無ではなく「デコードできるか」で通す (2026-10-31)。
    crate::kquant::dequant_supported(ty)
}

/// 量子化ブロックを保持したまま [`GgufLinear`] を作る (mmap のスライスを共有)。
fn linear(f: &GgufFile, name: &str, k: usize, n: usize) -> Result<GgufLinear> {
    let t = f
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("テンソル {name} が GGUF に無い"))?;
    if !gemv_supported(t.ty) {
        bail!("{name}: 未対応の量子型 {:?}", t.ty);
    }
    let ty = t.ty;
    if let Some((file, off, len)) = f.tensor_mapping_parts(name) {
        if let Some(map) = f.mmap_handle_at(file) {
            let l = GgufLinear::new(ty, k, n, WeightBlocks::mapped(map, off, len))
                .with_context(|| format!("{name}: mmap ブロックから GgufLinear を作れない"))?;
            return crate::model::linear_gguf::maybe_requant(l)
                .map(|l| l.with_fast_q8(true))
                .with_context(|| format!("{name}: Q8_0 へ作り直せない"));
        }
    }
    let bytes = f
        .tensor_bytes(name)
        .with_context(|| format!("tensor {name}"))?;
    let l = GgufLinear::new(ty, k, n, WeightBlocks::from_vec(bytes.to_vec()))
        .with_context(|| format!("{name}: GgufLinear を作れない"))?;
    crate::model::linear_gguf::maybe_requant(l)
        .map(|l| l.with_fast_q8(true))
        .with_context(|| format!("{name}: Q8_0 へ作り直せない"))
}

/// 小さい f32 テンソルを厳密な要素数で読み出す。
fn dequant_exact(f: &GgufFile, name: &str, want: usize) -> Result<Vec<f32>> {
    let v = f
        .dequant_tensor(name)
        .with_context(|| format!("tensor {name}"))?;
    if v.len() != want {
        bail!("{name}: 要素数 {} が期待 {want} と違う", v.len());
    }
    Ok(v)
}

// ---------------------------------------------------------------------------
// P49: attn の段別テストと実形状ベンチ (このコンテナの CPU)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod p49 {
    //! prefill の full attention を段別に見るためのテスト群。
    //!
    //! - 数値: 新しい経路 (rope の表引き・内積の head 同時化) が従来版と
    //!   **ビット一致**することを固定する。
    //! - 実測: 実形状 (Flash-Next = 24 head / 2 kv head / dh 256) の段別コスト。
    //!   `cargo test --release -p denno-engine --lib p49 -- --ignored --nocapture -j 8`
    //!   で回す (既定のテストでは走らない)。
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed | 1;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        }
    }

    fn fill(seed: u64, v: &mut [f32]) {
        let mut r = lcg(seed);
        for x in v.iter_mut() {
            *x = r();
        }
    }

    /// 表引き版 rope が従来版とビット一致する (実形状 + 端の形)。
    #[test]
    fn rope_tab_matches_serial_bitexact() {
        for &(heads, dh, n_rot, pos) in &[
            (24usize, 256usize, 64usize, 0usize),
            (24, 256, 64, 1),
            (24, 256, 64, 511),
            (24, 256, 64, 65535),
            (2, 256, 64, 7),
            (3, 128, 32, 13),
            (1, 64, 64, 5),
        ] {
            let mut a = vec![0f32; heads * dh];
            fill(0x51 + pos as u64, &mut a);
            let mut b = a.clone();
            rope_neox_partial_serial(&mut a, heads, dh, n_rot, pos, 10_000_000.0);
            rope_neox_partial_tab(&mut b, heads, dh, n_rot, pos, 10_000_000.0);
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "rope 表引きが従来版と違う (heads {heads} dh {dh} n_rot {n_rot} pos {pos} i {i})"
                );
            }
            // 回転していること (全要素が入力と同一なら経路が死んでいる)
            assert!(
                a.iter().zip(b.iter()).any(|(x, _)| *x != 0.0),
                "rope の出力が全部 0"
            );
        }
    }

    /// 内積の head 同時化が従来版とビット一致する (グループ長 1 / 5 / 12 / 16)。
    #[test]
    fn attend_ilp_matches_serial_bitexact() {
        let dh = 64usize;
        let row = 2 * dh; // kv head 2 本ぶんの行
        for &ng in &[1usize, 5, 8, 12, 16] {
            for &nvis in &[1usize, 7, 33] {
                let mut q = vec![0f32; 24 * dh];
                fill(0x91 + ng as u64, &mut q);
                let mut kb = vec![0f32; 40 * row];
                fill(0x37 + nvis as u64, &mut kb);
                let mut serial = vec![0f32; ng * nvis];
                let mut ilp = vec![0f32; ng * nvis];
                attend_group_scores_serial(
                    &q,
                    &kb,
                    row,
                    nvis,
                    1,
                    0,
                    ng,
                    dh,
                    1.0 / (dh as f32).sqrt(),
                    &mut serial,
                );
                attend_group_scores_ilp(
                    &q,
                    &kb,
                    row,
                    nvis,
                    1,
                    0,
                    ng,
                    dh,
                    1.0 / (dh as f32).sqrt(),
                    &mut ilp,
                );
                for (i, (a, b)) in serial.iter().zip(ilp.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "head 同時化が逐次版と違う (ng {ng} nvis {nvis} i {i})"
                    );
                }
                assert!(
                    serial.iter().any(|v| *v != 0.0),
                    "スコアが全部 0 (経路が死んでいる)"
                );
            }
        }
    }

    // ---- 実形状ベンチ -----------------------------------------------------

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// Flash-Next full 層の実形状: n_head 24 / n_head_kv 2 / dh 256 / n_rot 64。
    const P49_HEADS: usize = 24;
    const P49_KV: usize = 2;
    const P49_DH: usize = 256;
    const P49_NROT: usize = 64;
    const P49_ROW: usize = P49_KV * P49_DH;

    /// rope 1 トークンぶん (q 24 head + k 2 head) の従来版 / 表引き版。
    #[test]
    #[ignore]
    fn bench_rope_p49() {
        let mut q_serial = vec![0f32; P49_HEADS * P49_DH];
        let mut q_tab = vec![0f32; P49_HEADS * P49_DH];
        let mut k_serial = vec![0f32; P49_KV * P49_DH];
        let mut k_tab = vec![0f32; P49_KV * P49_DH];
        fill(1, &mut q_serial);
        fill(2, &mut k_serial);
        q_tab.copy_from_slice(&q_serial);
        k_tab.copy_from_slice(&k_serial);
        let reps = 2000usize;
        let mut ts = Vec::new();
        let mut tt = Vec::new();
        for _ in 0..7 {
            let s = std::time::Instant::now();
            for i in 0..reps {
                rope_neox_partial_serial(&mut q_serial, P49_HEADS, P49_DH, P49_NROT, i, 1e7);
                rope_neox_partial_serial(&mut k_serial, P49_KV, P49_DH, P49_NROT, i, 1e7);
            }
            ts.push(s.elapsed().as_secs_f64() * 1e6 / reps as f64);
            let s = std::time::Instant::now();
            for i in 0..reps {
                rope_neox_partial_tab(&mut q_tab, P49_HEADS, P49_DH, P49_NROT, i, 1e7);
                rope_neox_partial_tab(&mut k_tab, P49_KV, P49_DH, P49_NROT, i, 1e7);
            }
            tt.push(s.elapsed().as_secs_f64() * 1e6 / reps as f64);
        }
        let (a, b) = (median(ts), median(tt));
        println!(
            "[p49] rope 1 token (24 head + 2 head, dh 256, n_rot 64): serial {a:.2} us / tab {b:.2} us = {:.2}x",
            a / b
        );
        assert!(b < a, "表引き版が遅い (serial {a:.2} us / tab {b:.2} us)");
    }

    /// attend 1 トークン (nvis 512 = チャンク末尾) の スコア / softmax+PV / 合計。
    #[test]
    #[ignore]
    fn bench_attend_p49() {
        let nvis = 512usize;
        let mut q = vec![0f32; P49_HEADS * P49_DH];
        fill(11, &mut q);
        let mut kb = vec![0f32; nvis * P49_ROW];
        let mut vb = vec![0f32; nvis * P49_ROW];
        fill(12, &mut kb);
        fill(13, &mut vb);
        let ng = P49_HEADS / P49_KV;
        let mut sc_serial = vec![0f32; ng * nvis];
        let mut sc_ilp = vec![0f32; ng * nvis];
        let mut out = vec![0f32; P49_HEADS * P49_DH];
        // `attend_group_into` は softmax 後でスコアを上書きするので、比較用の
        // 生スコアは別バッファに残す。
        let mut sc_used = vec![0f32; ng * nvis];
        let kq = 1.0f32 / (P49_DH as f32).sqrt();
        let reps = 200usize;
        let mut t_serial = Vec::new();
        let mut t_ilp = Vec::new();
        let mut t_full = Vec::new();
        for _ in 0..5 {
            let s = std::time::Instant::now();
            for _ in 0..reps {
                attend_group_scores_serial(
                    &q, &kb, P49_ROW, nvis, 0, 0, ng, P49_DH, kq, &mut sc_serial,
                );
            }
            t_serial.push(s.elapsed().as_secs_f64() * 1e6 / reps as f64);
            let s = std::time::Instant::now();
            for _ in 0..reps {
                attend_group_scores_ilp(
                    &q, &kb, P49_ROW, nvis, 0, 0, ng, P49_DH, kq, &mut sc_ilp,
                );
            }
            t_ilp.push(s.elapsed().as_secs_f64() * 1e6 / reps as f64);
            let s = std::time::Instant::now();
            for _ in 0..reps {
                // 1 kv head グループ × 2 (2 kv head ぶんが 1 トークンの全 q head)
                attend_group_into(
                    &q, &kb, &vb, P49_ROW, nvis, 0, 0, ng, P49_DH, kq, 0, &mut sc_used,
                    &mut out,
                );
                attend_group_into(
                    &q, &kb, &vb, P49_ROW, nvis, 1, ng, ng, P49_DH, kq, 0, &mut sc_used,
                    &mut out,
                );
            }
            t_full.push(s.elapsed().as_secs_f64() * 1e6 / reps as f64);
        }
        let (a, b, c) = (median(t_serial), median(t_ilp), median(t_full));
        println!(
            "[p49] attend 1 token nvis {nvis} (2 kv head x {ng} head, dh {P49_DH}): \
             scores/1kvhead serial {a:.1} us / ilp {b:.1} us ({:.2}x) / 2kvhead total {c:.1} us / \
             softmax+PV {:.1} us",
            a / b,
            c - 2.0 * b,
        );
        for (i, (x, y)) in sc_serial.iter().zip(sc_ilp.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "スコアが一致しない (i {i})");
        }
    }

    /// `DENNO_PF_ATT_DBG` の層別集計と 1 行出力が実際に組み上がる
    /// (緑 = 経路が発動した証拠ではないので、行の中身まで見る)。
    #[test]
    fn att_dbg_layers_build_one_line_each() {
        use crate::model::qwen4exp::q4prof;
        q4prof::set_att_dbg_for_test(true);
        q4prof::reset();

        // ssm 層 (0): gdn に 1 ms、qkv に 0.5 ms 相当を積む
        q4prof::bump_nt(0, 512);
        let t = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(1));
        q4prof::mark(Some(t), &q4prof::A_QKV, 0, q4prof::ST_QKV);
        q4prof::mark_l(Some(t), 0, q4prof::ST_GDN);

        // full 層 (47): attend に 1 ms 相当
        q4prof::bump_nt(47, 512);
        q4prof::mark_l(Some(t), 47, q4prof::ST_ATTEND);

        let ssm = q4prof::layer_line(0, false).expect("ssm 層の行が出ない");
        assert!(ssm.starts_with("[pf-att] layer 0 "), "行の頭が違う: {ssm}");
        assert!(ssm.contains("qkv ") && ssm.contains("gate ") && ssm.contains("gdn "),
            "ssm の段名が揃っていない: {ssm}");
        assert!(ssm.contains("nt 512"), "分母 (nt) が出ていない: {ssm}");
        let gdn_ms: f64 = ssm
            .split("gdn ")
            .nth(1)
            .and_then(|s| s.split(' ').next())
            .and_then(|s| s.parse().ok())
            .expect("gdn の ms が読めない");
        // 並行して走る他のテストも同じ束に積むので「以上」で見る (値は増える方向だけ)。
        assert!(gdn_ms >= 0.5, "gdn の ms が積まれていない: {ssm}");

        let full = q4prof::layer_line(47, true).expect("full 層の行が出ない");
        assert!(full.starts_with("[pf-att] layer 47 (full)"), "行の頭が違う: {full}");
        assert!(full.contains("rope ") && full.contains("attend ") && full.contains("gmul "),
            "full の段名が揃っていない: {full}");

        // 内訳の対象外の層は行を出さない (空行で埋めない)。DBG_LAYERS の 23 は
        // 並行テストが積みうるので、対象外の層番号で見る。
        assert!(q4prof::layer_line(5, true).is_none(), "対象外の層に行が出た");

        // 内訳は Q4_PROFILE の束 (A_FULL) を汚さない
        q4prof::reset();
        q4prof::set_att_dbg_for_test(false);
    }

    /// task 136: full 層の合計 (`A_FULL`) は 1 回の forward で 1 回だけ積む。
    ///
    /// br132 (decode の層の外) と task 133 (GPU の full 合計) は同じ関数の頭で
    /// `t_all` を取っていたので、単純に merge すると片方が影になり、あとで
    /// どちらかを消すと二重計上へ戻る。ソースの形をここで固定する
    /// (値そのものは lab の「attn の内訳が attn 合計に収まる」で見る)。
    #[test]
    fn a_full_is_added_once_per_forward() {
        let src = include_str!("qwen4exp_attn.rs");
        let slice = |start: &str, end: &str| -> &'static str {
            let i = src.find(start).unwrap_or_else(|| panic!("{start} が無い"));
            let rest = &src[i..];
            let j = rest
                .find(end)
                .unwrap_or_else(|| panic!("{end} が {start} の後に無い"));
            &rest[..j]
        };

        // decode (`forward_token_impl`): stamp 1 本 / A_FULL 加算 1 回。
        let dec = slice("fn forward_token_impl(", "\n    /// 1 トークンあたりの重みバイト数");
        assert_eq!(
            dec.matches("q4prof::stamp()").count(),
            1,
            "decode の full タイマーが 1 本でない (影になった stamp が残っている)"
        );
        assert_eq!(
            dec.matches("q4prof::add(&q4prof::A_FULL").count(),
            1,
            "decode の A_FULL 加算が 1 回でない"
        );

        // prefill のチャンク (`forward_batch`) も 1 回だけ。
        let pf = slice("pub fn forward_batch(", "\nimpl LayerAttn for FullAttn");
        assert_eq!(
            pf.matches("q4prof::add(&q4prof::A_FULL").count(),
            1,
            "prefill の A_FULL 加算が 1 回でない"
        );
        assert_eq!(
            pf.matches("let t_all = q4prof::stamp();").count(),
            1,
            "prefill の full タイマーが 1 本でない"
        );
    }
}

#[cfg(test)]
mod p172 {
    //! task 172: デバイス連鎖の数値の契約。
    //!
    //! GPU の無いこのコンテナではカーネルを起動できないので、**カーネルの演算列
    //! をスカラーで書き下した参照**を CPU の現行関数と突き合わせて固定する
    //! (`dno_pf2_qknorm_rope` / `dno_pf2_gate_mul` の中身と同じ順序・同じ丸め)。

    use super::*;

    /// `dno_pf2_qknorm_rope` の 1 head ぶんをスカラーで再現する。
    fn norm_rope_ref(x: &[f32], w: &[f32], cs_t: &[f32], dh: usize, n_rot: usize, eps: f32) -> Vec<f32> {
        // 1) 2 乗和は i 昇順の逐次
        let mut ss = 0.0f32;
        for i in 0..dh {
            ss += x[i] * x[i];
        }
        let ss = ss / dh as f32;
        let inv = 1.0f32 / (ss + eps).sqrt();
        let mut sh: Vec<f32> = (0..dh).map(|i| (x[i] * inv) * w[i]).collect();
        // 2) partial NeoX rope (対 (j, j + half))
        let half = n_rot / 2;
        for j in 0..half {
            let c = cs_t[j];
            let s = cs_t[half + j];
            let x0 = sh[j];
            let x1 = sh[j + half];
            sh[j] = x0 * c - x1 * s;
            sh[j + half] = x0 * s + x1 * c;
        }
        sh
    }

    /// rope の表 + スカラー参照が、CPU の `qknorm_rows_inplace` + `rope_neox_partial`
    /// と**ビット一致**する (実形: dh 256 / n_rot 64 / heads 3 / pos は 0 と 4,000)。
    #[test]
    fn pf2_qknorm_rope_ref_matches_cpu() {
        let dh = 256usize;
        let n_rot = 64usize;
        let heads = 3usize;
        let theta = 1_000_000.0f32;
        let eps = 1e-6f32;
        let w: Vec<f32> = (0..dh).map(|i| 0.5 + ((i * 7) % 13) as f32 * 0.05).collect();
        let nt = 5usize;
        let base = 4_000usize;
        let cs = rope_cs_table(nt, base, n_rot, theta).expect("rope 表");
        let x: Vec<f32> = (0..nt * heads * dh)
            .map(|i| (((i * 31 + 7) % 29) as f32 - 14.0) * 0.017)
            .collect();
        // CPU 参照 (現行経路)
        let mut cpu = x.clone();
        for t in 0..nt {
            let row = &mut cpu[t * heads * dh..(t + 1) * heads * dh];
            crate::tensor::qknorm_rows_inplace(row, 1, heads, dh, &w, eps);
            rope_neox_partial(row, heads, dh, n_rot, base + t, theta);
        }
        // カーネルの演算列
        let mut dev = x.clone();
        for t in 0..nt {
            for h in 0..heads {
                let i0 = t * heads * dh + h * dh;
                let got = norm_rope_ref(
                    &x[i0..i0 + dh],
                    &w,
                    &cs[t * n_rot..(t + 1) * n_rot],
                    dh,
                    n_rot,
                    eps,
                );
                dev[i0..i0 + dh].copy_from_slice(&got);
            }
        }
        for (i, (a, b)) in cpu.iter().zip(dev.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "要素 {i}: CPU {a} / カーネル列 {b}");
        }
    }

    /// 出力ゲートの式 (`att * sigmoid(gate)`) が CPU と同一であること。
    #[test]
    fn pf2_gate_mul_ref_matches_cpu_sigmoid() {
        for &g in &[-9.0f32, -1.5, -1e-7, 0.0, 0.3, 2.0, 11.0] {
            for &a in &[-2.0f32, 0.0, 0.7, 13.5] {
                let cpu = a * sigmoid(g);
                // カーネル: __fmul_rn(a, __fdiv_rn(1, __fadd_rn(1, expf(-g))))
                let dev = a * (1.0f32 / (1.0f32 + (-g).exp()));
                assert_eq!(cpu.to_bits(), dev.to_bits(), "a={a} g={g}");
            }
        }
    }

    /// 表の鍵 (`nt` / `base` / `n_rot` / theta) が変わったら作り直されること。
    #[test]
    fn pf2_rope_cs_cache_keyed() {
        let a = rope_cs_cached(3, 5, 64, 1e6).expect("表");
        let b = rope_cs_cached(3, 6, 64, 1e6).expect("表");
        assert_ne!(a, b, "base が違うのに同じ表を返した");
        let c = rope_cs_cached(3, 5, 64, 1e6).expect("表");
        assert_eq!(a, c, "同じ鍵で表が変わった");
        assert!(rope_cs_table(3, 0, 63, 1e6).is_none(), "奇数 n_rot は表を作らない");
    }

    /// task 2837: 不正な周波数底 (0 以下・NaN) は表を作らない (NaN を GPU へ渡さない)。
    #[test]
    fn pf2_rope_cs_table_rejects_invalid_theta() {
        for &theta in &[0.0f32, -1.0, f32::NEG_INFINITY, f32::NAN] {
            assert!(
                rope_cs_table(3, 0, 64, theta).is_none(),
                "theta={theta}: 不正な底で表を作った"
            );
            assert!(
                rope_cs_cached(3, 0, 64, theta).is_none(),
                "theta={theta}: キャッシュ経由で表を作った"
            );
        }
        assert!(
            rope_cs_table(3, 0, 64, 1e7).is_some(),
            "正の底では表を作る (門が常時閉じていない)"
        );
    }
}
