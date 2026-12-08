//! task 144: IQ 系の量子型 expert を GPU で回すための入口 (GPU 非依存の部分)。
//!
//! # なぜ要るか
//!
//! P39/P43 の VRAM 常駐経路は `cuda::gguf_row_bytes` が返す **Q8_0 / Q5_1 / Q4_K /
//! Q5_K の 4 型**しか GPU で読めない。本番 (swift15 IQ3_S) の expert は
//! gate/up = IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS、down = IQ4_NL / Q2_0 なので、
//! `expert_vram::acquire` の `moe_gemv_dev_ready` が **型の判定で false** になり、
//! 1 本も VRAM に載らなかった (実測: VRAM 使用 0 MiB / ヒット 0 / 全 480 expert が
//! CPU で 99〜108 ms/tok)。`f_moe` (PTX のモジュール) は正常で、原因は型。
//!
//! ここでは新しいカーネル (`kernels_exp_iq.cu`) が読める型の判定・起動形・
//! ゲートの解釈を持つ。cuda.rs は `feature = "cuda"` のときしかコンパイルされない
//! ので、**GPU 無しで検証できる部分をこちらに置く**。
//!
//! # カーネルの契約 (cuda 側と共有)
//!
//! - 1 行 = 1 warp。32 レーンが 8 要素ずつ (IQ4_NL / Q2_0 は 1 レーン = 1 ブロック)
//!   受け持ち、`__shfl_down_sync` の固定順で足す。
//! - ブロック = 4 warp (4 行)、共有メモリ無し。
//! - 累積の順序は CPU と違う (task 144 はビット一致を要求しない)。**決定性**は
//!   起動形が同じなら保たれる。
//!
//! [`dequant_mirror`] / [`dot_mirror`] はカーネルと同じ索引・同じ累積順を Rust で
//! 書き下したもの。GPU の無いコンテナでも「要素 → バイト」の対応が正しいことを
//! `kquant::dequant_row` とのビット一致で確かめられる。
//!
//! # ラボ実測 (task 144, swift15-abl IQ3_S, 14 T, 8098 同居)
//!
//! `DENNO_EXPERT_IQ_GPU=1 DENNO_EXPERT_VRAM_MB=14000 DENNO_EXPERT_GPU_MIN_HIT=0`,
//! SCENARIO=depth, commit 9c8fe9b5d (t144e):
//!
//! | cond | decode ms/tok | prefill s | md5 |
//! | --- | --- | --- | --- |
//! | base | 74 | 1.39 / 108.01 | 基準 |
//! | on | 63 | 1.38 / 107.93 | SAME |
//!
//! リクエスト別 (base -> on): a1 74->63, b 75->73, a2 74->58 (ヒット率 0.889),
//! c2000_cold 76->72, c2000_turn2 76->66。VRAM は 1 リクエストで 14 GB まで埋まる。
//! 1 層あたり GPU wall 151 us / kernel 76 us (9.3 expert)。**GATE 1 の 400 us は
//! 2.6 倍の余裕で通る**。上げ直しは pageable H2D で 0.27〜0.31 ms/本
//! (pinned staging は 0.34〜0.42 で負け)。既定 off のまま。
//!
//! # ラボ実測 (task 147: int-auto にマージ後、8098 停止で GPU 単独)
//!
//! SCENARIO=depth8k, commit 47c0e5128 (t147a / t147b)。`DENNO_EXPERT_IQ_GPU=1
//! DENNO_EXPERT_GPU_MIN_HIT=0`、production env (`DENNO_GPU_WEIGHT_MB=12000` なので
//! 予算は `DENNO_EXPERT_VRAM_MB + 12000` MiB)。decode は**温まった後**の値
//! (28 tok は 2 本目のリクエスト):
//!
//! | cond | decode ms/tok 28 / 3,954 / 14,139 | hit rate | VRAM 実測 |
//! | --- | --- | --- | --- |
//! | base | 74 / 76 / 83 | - | - |
//! | v14 | 58 / 68 / 66 | 0.911 / 0.848 / 0.915 | 13,999 MiB |
//! | v20 | 47 / 58 / 57 | 0.990 / 0.922 / 0.963 | 19,999 MiB |
//! | v22 | 47 / 55 / 58 | 0.990 / 0.944 / 0.972 | 21,997 MiB |
//! | v24 | 47 / 55 / 139 | - (14k prefill で OOM) | 22,735 MiB で停止 |
//!
//! 24,000 と 26,000 は 14,018 トークンの prefill 中に `cuMemAlloc` が失敗し
//! (空き 9 MiB / 総 32,110 MiB)、以後 q4 attention まで CPU に落ちて
//! 132〜140 ms/tok・md5 DIFF になった。22,000 は 14k で 9 MiB まで埋まり、
//! リクエスト境界で 0 byte の上げ直しが 1 回失敗して以後アップロードが止まる
//! (decode は 57〜58 ms/tok のまま)。20,000 は 2 ラウンドとも確保失敗なし。
//! **production には 20,000 を推奨** (14k で headroom 2 GB、decode は 22,000 と
//! 同等、3,954 で 5% 遅いだけ)。md5 は base と全条件で SAME (24k/26k の 14k のみ DIFF)。

use std::sync::atomic::{AtomicU64, Ordering};

use crate::kquant::GgmlType;

/// `DENNO_EXPERT_IQ_GPU=1`: IQ 系 expert を VRAM 常駐 + GPU GEMV で回す。既定 off。
pub const EXPERT_IQ_GPU_ENV: &str = "DENNO_EXPERT_IQ_GPU";

/// `DENNO_EXPERT_IQ_UPLOAD`: 1 トークンあたりに VRAM へ上げ直す expert の本数の上限。
///
/// ミスした expert は CPU で計算し、**トークンを止めない範囲**で後から VRAM へ
/// 上げる。0 で「上げ直さない」(= 最初に載ったものだけがヒットする)。
pub const EXPERT_IQ_UPLOAD_ENV: &str = "DENNO_EXPERT_IQ_UPLOAD";

/// `DENNO_EXPERT_IQ_UPLOAD_FULL`: LRU が埋まっているときの 1 トークンあたりの上限。
///
/// 埋まっている (= 追い出しが起きる) 状態では、ミスの挿入は「その expert がまた
/// 来るか」の賭けになる。lab t144d の実測では 48 本/token を入れ続けると 1 本
/// 0.27 ms の H2D が 7 ms/token になり、GPU の節約 (約 25 ms) を一部食っていた。
pub const EXPERT_IQ_UPLOAD_FULL_ENV: &str = "DENNO_EXPERT_IQ_UPLOAD_FULL";

/// [`EXPERT_IQ_UPLOAD_FULL_ENV`] の既定値。
pub const DEFAULT_UPLOAD_WHEN_FULL: usize = 16;

/// `DENNO_EXPERT_IQ_MIN_HITS`: 1 層を GPU で回すのに要るヒット本数 (既定 4)。
///
/// 1 層 1 同期の実測が 74 us、1 expert あたりの CPU 計算が約 81 us・GPU が約 7 us
/// なので、4 本未満では同期の方が高い。0 で常に GPU。
pub const EXPERT_IQ_MIN_HITS_ENV: &str = "DENNO_EXPERT_IQ_MIN_HITS";

/// [`EXPERT_IQ_MIN_HITS_ENV`] の既定値。
pub const DEFAULT_MIN_HITS_PER_LAYER: usize = 4;

/// 1 層を GPU で回すのに要るヒット本数 (プロセスで 1 回だけ env を読む)。
pub fn min_hits_per_layer() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var(EXPERT_IQ_MIN_HITS_ENV).ok() {
        Some(s) if !s.trim().is_empty() => s.trim().parse().unwrap_or(DEFAULT_MIN_HITS_PER_LAYER),
        _ => DEFAULT_MIN_HITS_PER_LAYER,
    })
}

/// [`EXPERT_IQ_UPLOAD_ENV`] の既定値 (1 トークンあたり、LRU に空きがあるとき)。
///
/// 1 本 = 約 2.05 MB、H2D は実測 0.27 ms (pageable)。空きがある間は詰め込む
/// (lab t144d: 8 本/token では 1 ラウンド (約 530 decode トークン) でヒット率が
/// 0.5 までしか上がらず decode 83 ms、48 本/token なら 0.88 まで上がって 68 ms)。
pub const DEFAULT_UPLOAD_PER_TOKEN: usize = 48;

/// カーネルのスロット数 (型の数)。
pub const SLOTS: usize = 6;

/// `DENNO_EXPERT_IQ_GPU` の解釈 (純関数)。`"1"` / `"true"` / `"on"` だけが真。
pub fn iq_gpu_from_value(v: Option<&str>) -> bool {
    crate::model::expert_vram::flag_on(v)
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn iq_gpu_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq_gpu_from_value(std::env::var(EXPERT_IQ_GPU_ENV).ok().as_deref()))
}

/// task 190: `DENNO_EXP_IQ_V2` — 層一括 GEMV を v2 カーネル
/// (`kernels_exp_iq_v2.ptx`) で回す。**既定 on** (lab t190c で採否 yes。
/// decode 短/3.9k/14k で -4.3〜-4.8%、prefill ±1%、md5 SAME)。
///
/// v2 は v1 と同じ segment 表・同じ起動形で、中の実装だけが違う
/// (ベクタロード / 次ブロックの先読み / アキュムレータ 4 本 / 表を shared へ /
/// IQ4_NL・Q2_0 のレーン分割)。PTX が無いときは v1 へ落ちる (fail closed)。
/// 明示的な偽値 `0` / `off` / `false` / `no` だけ切る。
pub const EXPERT_IQ_V2_ENV: &str = "DENNO_EXP_IQ_V2";

/// [`EXPERT_IQ_V2_ENV`] の解釈 (純関数)。既定 on。
pub fn iq_v2_from_value(v: Option<&str>) -> bool {
    match v {
        Some(s) => !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        None => true,
    }
}

/// v2 カーネルを使うか (プロセスで 1 回だけ env を読む)。
pub fn iq_v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq_v2_from_value(std::env::var(EXPERT_IQ_V2_ENV).ok().as_deref()))
}

/// task 275: `DENNO_EXP_IQ_V3` — IQ2_S / IQ3_S のグリッド表を詰めた v3 カーネル
/// (`kernels_exp_iq_v3.ptx`) で回す。**既定 off** (採否は lab で決める)。
///
/// v3 は v2 と同じ起動形・同じ segment 表で、変わるのは shared に置く表だけ:
/// IQ2_S は 8 KB の u64 を 2 bit x 8 に詰めた 2 KB、IQ3_S は 4 KB の u64 のうち
/// 使われている下位 32 bit だけの 2 KB (上位 32 bit は全 0 で誰も読まない)。
/// 表の値と積の順は v2 と同じなので**値は v2 と一致する** (lab の md5 で確認)。
/// PTX が無いときは v2 のまま (fail closed = 性能だけのゲート)。
pub const EXPERT_IQ_V3_ENV: &str = "DENNO_EXP_IQ_V3";

/// [`EXPERT_IQ_V3_ENV`] の解釈 (純関数)。`"1"` / `"true"` / `"on"` だけが真。
pub fn iq_v3_from_value(v: Option<&str>) -> bool {
    // tasks 269+275 adopted by the operator (2026-11-13): default on; only an
    // explicit false value (0 / off / false / no) turns it off.
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// v3 カーネルを使うか (プロセスで 1 回だけ env を読む)。
pub fn iq_v3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq_v3_from_value(std::env::var(EXPERT_IQ_V3_ENV).ok().as_deref()))
}

/// v3 が差し替えるスロット (`kernels_exp_iq_v3.cu` にあるカーネルの型)。
pub const IQ_V3_SLOTS: [usize; 2] = [0, 2];

/// task 940: `DENNO_CUDA_IQ3_LUT_OPT` — IQ3_XXS / IQ3_S の decode GEMV を
/// LUT 版 (`kernels_exp_iq_lut.ptx`) で回す。**既定 off** (opt-in。GPU ラボで
/// 採否を決める)。
///
/// 変えるのは表の持ち方だけで、表の値・積の順・アキュムレータ 4 本・warp の木・
/// 起動形は v2 / v3 と同一 = **出力はビット一致**(性能だけのゲート)。
///
/// - IQ3_XXS: ksigns (128 バイト) を shared のバイト gather ではなく
///   「1 レーン = 1 語をレジスタに持ち `__shfl_sync` で引く」形にする。
/// - IQ3_S: 格子を u32 (2 KB) から 4 bit 詰めの u16 (1 KB) にする。
///
/// PTX が無い / `.param` の数が 8 でないときは v2 / v3 のまま (fail closed)。
pub const EXPERT_IQ_LUT_ENV: &str = "DENNO_CUDA_IQ3_LUT_OPT";

/// [`EXPERT_IQ_LUT_ENV`] の解釈 (純関数)。既定 off、`1` / `true` / `on` だけが真。
pub fn iq_lut_from_value(v: Option<&str>) -> bool {
    crate::model::expert_vram::flag_on(v)
}

/// LUT 版を使うか (プロセスで 1 回だけ env を読む)。
pub fn iq_lut_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| iq_lut_from_value(std::env::var(EXPERT_IQ_LUT_ENV).ok().as_deref()))
}

/// LUT 版が差し替えるスロット (IQ3_XXS = 1 / IQ3_S = 2)。
pub const IQ_LUT_SLOTS: [usize; 2] = [1, 2];

/// LUT 版の PTX のエントリ名の接尾辞 (`dno_exp_gemv_iq3xxs_lut` など)。
pub const IQ_LUT_SUFFIX: &str = "_lut";

/// task 3645: `DENNO_DEC_EXP_IQ_LD2` — IQ 系 expert GEMV の decode 経路を
/// LD2 版 (`kernels_exp_iq_ld2.ptx`) で回す。**既定 on**。
///
/// 変えるのは**読み方だけ**: 次のブロックの活性化 (x) を 1 ブロック先まで
/// 読んでレジスタに置く。v2 が先読みするのは次のブロックのヘッダだけで、x の
/// 2 本の float4 ロードはループの中で使う直前に出ていた。
///
/// 土台は既定経路と同じ (IQ2_S / IQ3_S は v3 の詰め表 2 KB、IQ3_XXS と
/// IQ4_XS / IQ4_NL / Q2_0 は v2)。格子・起動形・segment 表・積の順・
/// アキュムレータ 4 本・warp の木は同一なので**出力はビット一致**
/// (性能だけのゲート)。
///
/// PTX が無い / 7 エントリが揃っていないときは v2 / v3 のまま (fail closed)。
/// **既定 on** (lab t3645c/t3645e で採否 yes。`=0` で切り戻す)。
pub const EXPERT_IQ_LD2_ENV: &str = "DENNO_DEC_EXP_IQ_LD2";

/// [`EXPERT_IQ_LD2_ENV`] の解釈 (純関数)。**既定 on**。
/// 明示的な偽値 `0` / `off` / `false` / `no` だけが切る。
pub fn iq_ld2_from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// LD2 版の PTX のエントリ名の接尾辞 (無し = v2 と同じ名前)。
pub const IQ_LD2_SUFFIX: &str = "";

// ---------------------------------------------------------------------------
// task 4080: decode expert GEMV の down 側を 2 行 / warp で回す (`DENNO_DEC_EXP_DN2`)
// ---------------------------------------------------------------------------
//
// P2510 / P3645 の台帳: decode の expert 段 44.6 us/層のうち down が 16.1 us/層
// (IQ4_NL、k=640 / n_out=2,560)。ncu (P1635 / P2485) の実測は DRAM 17.6% /
// L1/TEX 58.7% (最大のパイプ) / 占有 64% (regs 56)。L1 が最大なのは x (活性化) の
// 読み直しが重みの 7 倍あるため (1 層 65 MB 対 9.2 MB)。
//
// 既存カーネルは 2 レーン / 32 要素ブロックなので k=640 (20 ブロック) では
// 1 warp が 16 ブロックを見て 2 周目は 8 レーンしか働かず、レーン利用率 62.5%。
// `dno_exp_gemv_iq4nl_x2` (`kernels_exp_iq_dn2.cu`) は 8 レーン / ブロック・
// 1 レーン 4 要素にして 100% にし、さらに **1 warp = 2 行**で同じ x を 2 行に
// 使い回す (x の L1 トラフィック半減、レジスタも大きく減る)。
//
// 足す順が変わるので既存経路とはビット一致しない (決定性は保つ)。
// **既定 on** (lab t4080b: down 16.7 -> 13.6 us/層 = -18%、experts 段
// 43.6 -> 40.6 us/層 = -6.9%、短い decode 9.6 -> 9.4 ms/tok、text 全 COND
// looks ok / errors 0。10% の線には届かないが、どの点も悪化しない本物の短縮)。
pub const EXPERT_DN2_ENV: &str = "DENNO_DEC_EXP_DN2";

/// [`EXPERT_DN2_ENV`] の解釈 (純関数)。**既定 on**。明示的な偽値だけが切る。
pub fn exp_dn2_from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn exp_dn2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| exp_dn2_from_value(std::env::var(EXPERT_DN2_ENV).ok().as_deref()))
}

/// この形を `dno_exp_gemv_iq4nl_x2` で回せるか (純関数)。
///
/// カーネルは 1 周で 4 個の 32 要素ブロックを見るので `k % 128 == 0` が要る。
/// 行は 2 行 / warp なので `n_out % 8 == 0` が要る (端数の扱いを入れない)。
pub fn dn2_shape_ok(k: usize, n_out: usize) -> bool {
    k != 0 && n_out != 0 && k % 128 == 0 && n_out % 8 == 0
}

/// task 4080: `DENNO_DEC_EXP_SUM4` — decode の expert 和 (`dno_dec_exp_sum`) を
/// 4 本の独立アキュムレータ版 (`dno_dec_exp_sum4`) で回す。**既定 off**。
///
/// 既存版は t 昇順の 1 アキュムレータなので `h[t*e+j]` の 10 本のロードが直列に
/// つながる。e=2,560 / blockDim 256 で 10 ブロックしか出ないため、その依存鎖が
/// そのままカーネル時間になる (実測 4.1 us/層 = 0.2 ms/tok)。足す順が変わるので
/// ビット一致はしない (決定性は保つ)。
pub const EXPERT_SUM4_ENV: &str = "DENNO_DEC_EXP_SUM4";

/// [`EXPERT_SUM4_ENV`] の解釈 (純関数)。**既定 off**。明示的な真値だけ on。
pub fn exp_sum4_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn exp_sum4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| exp_sum4_from_value(std::env::var(EXPERT_SUM4_ENV).ok().as_deref()))
}

/// `dno_exp_gemv_iq4nl_x2` の起動形 (純関数)。`None` = この形では撃たない。
pub fn dn2_launch(nseg: usize, n_out: usize) -> Option<IqLaunch> {
    if nseg == 0 || n_out == 0 || n_out % 8 != 0 {
        return None;
    }
    let tiles = n_out / 8;
    if nseg > 65535 || tiles > 65535 {
        return None;
    }
    Some(IqLaunch {
        grid: (tiles as u32, nseg as u32, 1),
        block: (128, 1, 1),
    })
}

// ---------------------------------------------------------------------------
// task 5141: IQ4_NL の down を 1 wave に収める版 (`DENNO_DEC_EXP_IQ4NL_WAVE1`)
// ---------------------------------------------------------------------------
//
// P5082 (lab t5082a) の ncu: `dno_exp_gemv_iq4nl_x2` は実形 (k=640 / n_out=2,560 /
// nseg=6) で grid (320, nseg) x 128 = 1,920 ブロック = **1.13 wave**。2 周目に
// こぼれた 220 ブロックが、ほぼ空の 2 周目を丸ごと待つ (tail)。DRAM 19.7% /
// sector 43% 余り。
//
// `dno_exp_gemv_iq4nl_wave1` / `_wave1s` は **1 warp = 4 行** (x2 は 2 行) にして
// warp 数を半分へ減らし、1 ブロック 16 行 = grid.x 160 にする。実形 nseg=6 で
// 960 ブロック、nseg=8 で 1,280 ブロック = 1 wave に収まる。1 行の積和の順は
// x2 と同一なので **値はビット一致**する見込み。
//
// 値: `0`/`off`/`false`/`no` = x2 のまま。`1`/`on`/`true`/`yes` = wave1 (重みは
// global から)。`2` = wave1s (16 行ぶんの重みを shared へ 32 bit 一括コピーで
// 先読みしてから計算 = global の sector の余りを消す)。既定は lab の結果で決める。
pub const EXPERT_DN2_WAVE1_ENV: &str = "DENNO_DEC_EXP_IQ4NL_WAVE1";

/// [`EXPERT_DN2_WAVE1_ENV`] の解釈 (純関数)。0 = off / 1 = wave1 / 2 = wave1s。
///
/// **既定 1** (lab t5141b: ncu のカーネル時間が同じ nseg で -13〜-17%、短い decode の
/// 中央値 9.0 -> 8.8 ms/tok、text 全 COND looks ok / md5 は off と同一 / errors 0)。
/// 明示的な偽値だけが x2 に戻す。
pub fn exp_dn2_wave1_from_value(v: Option<&str>) -> u8 {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

/// ゲートの段 (プロセスで 1 回だけ env を読む)。
pub fn exp_dn2_wave1_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        exp_dn2_wave1_from_value(std::env::var(EXPERT_DN2_WAVE1_ENV).ok().as_deref())
    })
}

/// ゲートが on か (既定 on の台帳 `DEFAULT_ON_GATES` 用)。
pub fn exp_dn2_wave1_on() -> bool {
    exp_dn2_wave1_mode() != 0
}

/// `DEFAULT_ON_GATES` 用の真偽版 (段 2 も on とみなす。未設定は on)。
pub fn exp_dn2_wave1_enabled_from_value(v: Option<&str>) -> bool {
    exp_dn2_wave1_from_value(v) != 0
}

/// この形を wave1 / wave1s で回せるか (純関数)。
///
/// カーネルは 1 warp が 1 周で 4 個の 32 要素ブロックを見るので `k % 128 == 0`、
/// 1 ブロック 16 行なので `n_out % 16 == 0` (端数の扱いを入れない)。shared 版は
/// 16 * row_bytes バイトを静的に確保するので 48 KiB を超える形は撃たない。
pub fn wave1_shape_ok(k: usize, n_out: usize, row_bytes: usize) -> bool {
    k != 0
        && n_out != 0
        && k % 128 == 0
        && n_out % 16 == 0
        && row_bytes != 0
        && row_bytes % 2 == 0
        && 16 * row_bytes <= 48 * 1024
}

/// `dno_exp_gemv_iq4nl_wave1(s)` の起動形と動的 shared バイト数 (純関数)。
/// `None` = この形では撃たない。
pub fn wave1_launch(nseg: usize, n_out: usize, row_bytes: usize) -> Option<(IqLaunch, u32)> {
    if nseg == 0 || n_out == 0 || n_out % 16 != 0 || row_bytes == 0 {
        return None;
    }
    let tiles = n_out / 16;
    if nseg > 65535 || tiles > 65535 {
        return None;
    }
    let smem = 16 * row_bytes;
    if smem > 48 * 1024 {
        return None;
    }
    Some((
        IqLaunch {
            grid: (tiles as u32, nseg as u32, 1),
            block: (128, 1, 1),
        },
        smem as u32,
    ))
}


// ---------------------------------------------------------------------------
// task 3720: decode MoE の融合 (`DENNO_DEC_FUSE_MOE`)
// ---------------------------------------------------------------------------

/// 融合ゲートの env 名。値は 0 / 1 / 2 の段階。
///
/// - `0`: 従来経路 (gate+up 融合 1 発 → silu → down → 和)。
/// - `1` (**既定**): gate と up と silu を **1 起動**に畳む (`kernels_moe_fuse.cu` の
///   `dno_moe_fuse_gu_<ty>`)。gate/up の出力を global へ書いて silu が読み直す
///   往復と、silu の起動 1 本/層が消える (task 3800 で既定 on、lab t3800a/t3800b)。
/// - `2`: さらに down と重み付き和を **1 起動**に畳む (`dno_moe_fuse_dc_<ty>`。
///   split-K の last-block 縮約)。和の起動 1 本/層と h の D2H 待ちが減る。
///   こちらは lab t3720 で +1.0% だったので既定 off。
///
/// どちらも 1 行の積和と和の順序は従来と同一なので、ミスの無い層の出力は
/// **ビット一致**する (md5 SAME が期待値)。
pub const FUSE_MOE_ENV: &str = "DENNO_DEC_FUSE_MOE";

/// [`FUSE_MOE_ENV`] の真偽版 (**既定 on**、task 3800)。明示的な偽値だけが切る。
/// `gate_audit` の既定 on 台帳が `fn(Option<&str>) -> bool` を要求するので、
/// 明示的な偽値だけを受ける形をここに置く (段 2 も on とみなす)。
pub fn fuse_moe_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        _ => true,
    }
}

/// [`FUSE_MOE_ENV`] の解釈 (純関数)。**既定 1**。
///
/// `2` は 2、明示的な偽値 (`0` / `off` / `false` / `no`) は 0、それ以外
/// (未設定・`1` / `on` / `true` / `yes`・知らない値) は 1。既定 on なので、
/// 打ち間違いも従来経路ではなく**既定の融合経路**のままにする。
pub fn fuse_moe_mode_from_value(v: Option<&str>) -> u8 {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("2") => 2,
        Some("0" | "off" | "false" | "no") => 0,
        _ => 1,
    }
}

/// プロセスで 1 回だけ読む [`FUSE_MOE_ENV`]。
pub fn fuse_moe_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| fuse_moe_mode_from_value(std::env::var(FUSE_MOE_ENV).ok().as_deref()))
}

/// `gate_audit` 台帳用の真偽ラッパー (`DENNO_DEC_FUSE_MOE` が 0 以外で on)。
pub fn fuse_moe_on() -> bool {
    fuse_moe_mode() > 0
}

// ---------------------------------------------------------------------------
// task 356: expert 段の寄与 D2H を専用ストリームへ (`DENNO_DEC_EXP_D2H_STREAM`)
// ---------------------------------------------------------------------------
//
// IQ expert の層一括経路は「カーネルを積む -> 非同期 D2H -> CPU ミス -> 同期」で
// GPU と CPU を重ねる。ところが D2H を **null ストリーム** に出しているので、
// 小さいコピー (和モードは e = 2,560 要素 = 10 KB) では driver がコピーの完了を
// 呼び出しの中で待つ経路に入ることがある。その待ちは CPU ミスの**前**に直列に
// 挟まるので、重ね打ちが丸ごと効かなくなる (lab t352a の台帳: experts 段
// 5.39 ms/tok に対し GPU 3.07 + ミス 2.78 で、重なりは 8% しか無い)。
//
// 専用の非ブロッキングストリームへ出すと、コピーは「この層のカーネルの完了」を
// イベントで待つだけになり、呼び出しはホストを止めない。待ちは CPU ミスの後へ
// 回す。**デバイスへ渡るバイト列・カーネル・発行順は 1 つも変わらない**。
pub const DEC_D2H_STREAM_ENV: &str = "DENNO_DEC_EXP_D2H_STREAM";

/// [`DEC_D2H_STREAM_ENV`] の解釈 (純関数)。**既定 off**。
///
/// 明示的な真値 (`1` / `on` / `true` / `yes`) だけ on にする (A/B 用のゲート)。
pub fn dec_d2h_stream_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
        None => false,
    }
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn dec_d2h_stream_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dec_d2h_stream_from_value(std::env::var(DEC_D2H_STREAM_ENV).ok().as_deref()))
}

/// 専用ストリームへ出したコピーの本数 (**分岐が発火した証拠**)。
static D2H_STREAM_COPIES: AtomicU64 = AtomicU64::new(0);
/// 専用ストリームのコピーを待った合計時間 (ns)。
static D2H_STREAM_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// 専用ストリームを作れず従来経路へ落ちた回数。
static D2H_STREAM_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// コピーを 1 本、専用ストリームへ出した。
pub fn note_d2h_stream_copy() {
    D2H_STREAM_COPIES.fetch_add(1, Ordering::Relaxed);
}

/// 専用ストリームのコピーを待った (`ns` = 待ち時間)。
pub fn note_d2h_stream_wait(ns: u64) {
    D2H_STREAM_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 専用ストリームを作れず従来経路へ落ちた。
pub fn note_d2h_stream_fallback() {
    D2H_STREAM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// 1 リクエストぶんの 1 行 (ゲート on でもコピーが 0 なら `None`)。
pub fn d2h_stream_line() -> Option<String> {
    d2h_stream_line_with(dec_d2h_stream_enabled())
}

/// [`d2h_stream_line`] の本体 (ゲートの真偽を引数で受ける = テストで両側を踏める)。
fn d2h_stream_line_with(on: bool) -> Option<String> {
    if !on {
        return None;
    }
    let copies = D2H_STREAM_COPIES.load(Ordering::Relaxed);
    if copies == 0 && D2H_STREAM_FALLBACKS.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let wait_ms = D2H_STREAM_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let us = if copies > 0 {
        wait_ms * 1e3 / copies as f64
    } else {
        0.0
    };
    Some(format!(
        "[dec-exp-d2h] stream=1 copies={copies} fallback={} wait={wait_ms:.2}ms us/copy={us:.1}",
        D2H_STREAM_FALLBACKS.load(Ordering::Relaxed)
    ))
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn d2h_stream_reset() {
    for c in [&D2H_STREAM_COPIES, &D2H_STREAM_WAIT_NS, &D2H_STREAM_FALLBACKS] {
        c.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// task 356: 和の出力を **pinned のホストバッファへ直接書く** (`DENNO_DEC_EXP_SUM_ZC`)
// ---------------------------------------------------------------------------
//
// lab t356a の実測 (IQ3_S、depth8k、hit_rate 0.99、decode 14.8 ms/tok) では
// experts 段が 1 層 71.7 us で、そのうち GPU の鎖が 54 us:
// gate+up 25.9 / silu 3.9 / down 16.8 / sum 5.0 / **d2h 5.5** (us/層)。
// d2h は `dno_dec_exp_sum` の e = 2,560 要素 (10 KB) を VRAM から pinned へ
// 写すだけで、DMA の起動待ちがそのまま層の鎖に乗る。t356a で専用ストリームへ
// 出しても decode は変わらなかった (ホストが結局その完了を待つため)。
//
// ならば**コピーそのものを消す**: 和のカーネルの出力ポインタに pinned のホスト
// バッファのアドレスを渡す (UVA なのでデバイスから同じアドレスで書ける)。カーネルが
// ホストへ直接書くので、D2H も、その完了待ちも要らない。値は同じ (同じカーネル・
// 同じ式・同じ並び)。ストリームの同期は従来どおり 1 回で、その後ホストが
// バッファを読む (カーネル完了 = 書き込みが見える)。
//
// lab t356b (2 ラウンド、交互、4 COND) の実測:
// - `[dec-exp-kprof]` の 1 層あたり: base = gate 23.2 / up 4.2 / silu 4.9 /
//   down 15.4 / d2h 10.0 / sum 5.2 (計 62.9) -> 本ゲート = d2h 1.3 / sum 7.2
//   (計 56.8)。**d2h -8.7 us の代わりに sum +2.0 us** (ホストへの 10 KB 書き) で
//   正味 -5.4〜-6.0 us/層。
// - `[q4ledger] experts` (ms/tok、同じ request 同士の比較):
//   28 tok 窓 base 3.41/3.48・base2 3.46/3.44 -> **3.23/3.20 (-6.7%)**、
//   3929 tok 窓 4.36/4.19・4.21/4.19 -> 4.03/3.99 (-5.4%)、
//   3826 tok 窓 5.39/4.85・4.86/4.87 -> 4.63/4.69 (-4.2%)。
//   2 ラウンドとも同じ向き。md5 は全 COND SAME、errors 0。
// - decode 中央値は 16.8 (base/base2) -> 16.7 (本ゲート) で、段の -6.7% が
//   トークンでは -1.4% 相当 (きれいな窓の step 13.80 -> 13.61)。
pub const SUM_ZC_ENV: &str = "DENNO_DEC_EXP_SUM_ZC";

/// [`SUM_ZC_ENV`] の解釈 (純関数)。**既定 on** (lab t356b で採否 yes)。
///
/// 明示的な偽値 (`0` / `off` / `false` / `no`) だけ切る。
pub fn sum_zc_from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn sum_zc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sum_zc_from_value(std::env::var(SUM_ZC_ENV).ok().as_deref()))
}

/// 和を pinned のホストへ直接書いた層の数 (**分岐が発火した証拠**)。
static SUM_ZC_LAYERS: AtomicU64 = AtomicU64::new(0);
/// pinned を確保できず従来の D2H 経路へ落ちた層の数。
static SUM_ZC_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// 和をホストへ直接書いた層を 1 つ数える。
pub fn note_sum_zc_layer() {
    SUM_ZC_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// pinned を確保できず従来経路へ落ちた層を 1 つ数える。
pub fn note_sum_zc_fallback() {
    SUM_ZC_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// 1 リクエストぶんの 1 行 (ゲート on でも 0 層なら `None`)。
pub fn sum_zc_line() -> Option<String> {
    sum_zc_line_with(sum_zc_enabled())
}

/// [`sum_zc_line`] の本体 (ゲートの真偽を引数で受ける = テストで両側を踏める)。
fn sum_zc_line_with(on: bool) -> Option<String> {
    if !on {
        return None;
    }
    let layers = SUM_ZC_LAYERS.load(Ordering::Relaxed);
    let fb = SUM_ZC_FALLBACKS.load(Ordering::Relaxed);
    if layers == 0 && fb == 0 {
        return None;
    }
    Some(format!("[dec-exp-zc] sum_zc_layers={layers} fallback={fb}"))
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn sum_zc_reset() {
    for c in [&SUM_ZC_LAYERS, &SUM_ZC_FALLBACKS] {
        c.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// task 4300: expert の和と shared expert の寄与をデバイスで 1 回に閉じる
//           (`DENNO_DEC_EXP_COMB_DEV`)
// ---------------------------------------------------------------------------
//
// 従来の decode は 1 層あたり 2 回ホストへ降りていた:
//   1. expert の和 (`dno_dec_exp_sum` -> pinned / D2H) を待つ同期
//   2. shared expert の down 出力 (`shared_gemv_finish` の event 待ち + 写し)
// 2 つ目は「expert の和が出た後でしか shared を足せない」ために直列に残る。
// 和のカーネルは `sh` / `sgw` / `has_sh` を既に受け取れるので、shared の down
// 出力 (デバイス) と `sigmoid(gate_inp_shexp @ x)` を渡せば **1 回の同期**で
// `out = sum_t w_t h_t + sgw * sh` が完成する。ホストの足し込みも消える。
//
// 前提が崩れた層は従来どおりホストで足す (fail closed):
// - ミス expert がある層 (`cpu_misses > 0`) — ミスの足し込み順を変えない
// - shared が 4 発のデバイス経路で積まれていない層 / 和のカーネルが無い層
//
// 数値: ミスの無い層では「ヒットの和 + shared」の順序が従来と同じ
// (どちらも `dno_dec_exp_sum` の 1 アキュムレータの最後に `sgw * sh` を足す)。
pub const EXP_COMB_DEV_ENV: &str = "DENNO_DEC_EXP_COMB_DEV";

/// [`EXP_COMB_DEV_ENV`] の解釈 (純関数)。**既定 on** (task 4312: lab t4312a で
/// 交互 3 ラウンドすべて勝ち、md5 SAME・errors 0)。明示的な偽値
/// (`0` / `off` / `false` / `no`) だけ切る。
pub fn exp_comb_dev_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None => true,
        Some(s) => !matches!(
            s.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
    }
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn exp_comb_dev_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        exp_comb_dev_from_value(std::env::var(EXP_COMB_DEV_ENV).ok().as_deref())
    })
}

/// デバイスで shared を足した層の数 (**分岐が発火した証拠**)。
static COMB_DEV_LAYERS: AtomicU64 = AtomicU64::new(0);
/// 前提が崩れてホスト加算へ落ちた層の数。
static COMB_DEV_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// デバイスで足した層を 1 つ数える。
pub fn note_comb_dev_layer() {
    COMB_DEV_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// ホスト加算へ落ちた層を 1 つ数える。
pub fn note_comb_dev_fallback() {
    COMB_DEV_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// 1 リクエストぶんの 1 行 (ゲート on でも 0 層なら `None`)。
pub fn comb_dev_line() -> Option<String> {
    comb_dev_line_with(exp_comb_dev_enabled())
}

/// [`comb_dev_line`] の本体 (ゲートの真偽を引数で受ける = テストで両側を踏める)。
fn comb_dev_line_with(on: bool) -> Option<String> {
    if !on {
        return None;
    }
    let layers = COMB_DEV_LAYERS.load(Ordering::Relaxed);
    let fb = COMB_DEV_FALLBACKS.load(Ordering::Relaxed);
    if layers == 0 && fb == 0 {
        return None;
    }
    Some(format!("[dec-exp-comb] dev_layers={layers} fallback={fb}"))
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn comb_dev_reset() {
    for c in [&COMB_DEV_LAYERS, &COMB_DEV_FALLBACKS] {
        c.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// task 3570: 層ごとのホスト仕事を削る (`DENNO_DEC_EXP_HOSTFAST`)
// ---------------------------------------------------------------------------
//
// P3515 の台帳では experts 段が cpu 2.97 / gpu 0.00 で「ホスト側の投入」と
// 読めていたが、sum 経路は `enter(EXPERT)` を開いていなかったので GPU 時間が
// どこにも積まれていなかった (台帳の穴)。t3570a で `EXPERT` を開き直して
// 読むと、段の内訳は「GPU の鎖 + 層ごとの確保と解放」だった。
//
// このゲートは**カーネルも発行回数も変えず**、層ごとに作っていた作業域を
// スレッドローカルの使い回しに置き換えるだけ:
//
// - VRAM 参照 (`keys` / `lookup_many` の戻り Vec) を呼び出し側の器へ書く
// - ポインタ表 (`pg` / `pu` / `pd`) と segment 表を器へ書く
// - 和の出力 / ミス出力 / 重み / 位置表 / `is_hit` を使い回す
// - ミスが 0 本の層では CPU ミス用の `rayon` spawn (`in_place_scope` + channel)
//   を作らない。**実測ではこれが本体だった**: t3570a の base は exp_iq の cpu が
//   1.59 ms/tok、t3570b の本ゲートは 0.75 ms/tok で、層あたり 19 us が空の
//   spawn の往復だった (器の使い回しの寄与は exp_lookup 0.09 -> 0.04 程度)。
//
// 値は 1 ビットも変わらない (同じカーネル・同じ引数・同じ並び。器の寿命だけ
// が伸びる)。同じゲートは「ミス 0 本の層では CPU ミス用の `rayon` spawn も
// channel も作らない」も含む (ミスが無ければ `middle` は何もしないので値は同じ)。
//
// **既定 on** (lab t3570b で採否 yes: experts 段 3.95 -> 3.09 ms/tok (-22%)、
// 短い decode 10.9 -> 10.4 ms/tok (-4.6%)、md5 SAME)。切り戻しはこの env に
// 偽値 (`0` / `off` / `false` / `no`)。
pub const HOSTFAST_ENV: &str = "DENNO_DEC_EXP_HOSTFAST";

/// [`HOSTFAST_ENV`] の解釈 (純関数)。**既定 on**。明示的な偽値だけ切る。
pub fn hostfast_from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn hostfast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hostfast_from_value(std::env::var(HOSTFAST_ENV).ok().as_deref()))
}

/// 使い回しの器で回した層の数 (**分岐が発火した証拠**)。
static HOSTFAST_LAYERS: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶんを数える。
pub fn note_hostfast_layer() {
    HOSTFAST_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// 器で回した層の数。
pub fn hostfast_layers() -> u64 {
    HOSTFAST_LAYERS.load(Ordering::Relaxed)
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn hostfast_reset() {
    HOSTFAST_LAYERS.store(0, Ordering::Relaxed);
}

/// 1 リクエストぶんの 1 行 (0 層なら `None`)。`[exp-hostfast] layers=N`。
pub fn hostfast_line() -> Option<String> {
    hostfast_line_with(hostfast_enabled(), hostfast_layers())
}

/// [`hostfast_line`] の本体 (ゲートの真偽を引数で受ける = テストで両側を踏める)。
fn hostfast_line_with(on: bool, layers: u64) -> Option<String> {
    if !on || layers == 0 {
        return None;
    }
    Some(format!("[exp-hostfast] layers={layers}"))
}

// ---------------------------------------------------------------------------
// task 388: ミスの CPU 計算を GPU の起動と重ねる (`DENNO_DEC_MISS_SPAWN`)
// ---------------------------------------------------------------------------
//
// いまの `iq_layer_run` は「カーネルを全部積む -> `cpu_miss` (ミスの CPU GEMV)
// -> 同期」の順で、CPU の仕事は**起動が終わってから**始まる。起動 (1 層 4 本 =
// 実測 5-6 us) の裏へ回せば、そのぶん層が縮む。
//
// `DENNO_DEC_MISS_SPAWN=1` では `cpu_miss` を rayon のプールへ先に流し、
// 呼び出しスレッドは起動と同期だけを行う (scoped なので借用はそのまま)。
// 値は変えない (同じカーネル・同じ順序・同じ足し込み)。
//
// `DENNO_DEC_MISS_SERIAL=1` は**診断用**: 同期と控えの写しを先に済ませてから
// CPU ミスを回す (= 重ね打ちを完全に切る)。既定との差が「いま重ね打ちが
// 効いている量」になる。
//
// 既定は spawn **on** (lab t388b: experts 段 -4.5% / -6.9% の 2 ラウンド、
// decode 15.8 -> 15.6、14k 後 17.2 -> 15.3、md5 全 SAME、errors 0)。
pub const DEC_MISS_SPAWN_ENV: &str = "DENNO_DEC_MISS_SPAWN";
pub const DEC_MISS_SERIAL_ENV: &str = "DENNO_DEC_MISS_SERIAL";

/// 真理値の解釈 (純関数)。明示的な真値だけ on (既定 off)。
fn on_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
        None => false,
    }
}

/// [`DEC_MISS_SPAWN_ENV`] の解釈 (純関数)。**既定 on** (lab t388b で採否 yes)。
///
/// 明示的な偽値 (`0` / `off` / `false` / `no`) だけ切る。
pub fn miss_spawn_from_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(str::trim).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("0") | Some("off") | Some("false") | Some("no")
    )
}

/// `DENNO_DEC_MISS_SPAWN` が有効か (プロセスで 1 回だけ env を読む)。
pub fn miss_spawn_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| miss_spawn_from_value(std::env::var(DEC_MISS_SPAWN_ENV).ok().as_deref()))
}

/// `DENNO_DEC_MISS_SERIAL` が有効か (プロセスで 1 回だけ env を読む)。
pub fn miss_serial_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_from_value(std::env::var(DEC_MISS_SERIAL_ENV).ok().as_deref()))
}

/// 分岐が発火した層数 (spawn / serial)。**緑 = 経路が通った証拠ではない**ので、
/// 発火を数えて 1 行で出す。
static MISS_SPAWN_LAYERS: AtomicU64 = AtomicU64::new(0);
static MISS_SERIAL_LAYERS: AtomicU64 = AtomicU64::new(0);

/// spawn 経路を 1 層ぶん数える。
pub fn note_miss_spawn_layer() {
    MISS_SPAWN_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// serial 経路を 1 層ぶん数える。
pub fn note_miss_serial_layer() {
    MISS_SERIAL_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// 1 リクエストぶんの 1 行 (どちらのゲートも off、または 0 層なら `None`)。
pub fn miss_spawn_line() -> Option<String> {
    miss_spawn_line_with(
        miss_spawn_enabled(),
        miss_serial_enabled(),
        MISS_SPAWN_LAYERS.load(Ordering::Relaxed),
        MISS_SERIAL_LAYERS.load(Ordering::Relaxed),
    )
}

/// [`miss_spawn_line`] の本体 (テストで両側を踏めるように引数で受ける)。
fn miss_spawn_line_with(on: bool, serial: bool, spawn: u64, ser: u64) -> Option<String> {
    if !on && !serial {
        return None;
    }
    if spawn == 0 && ser == 0 {
        return None;
    }
    Some(format!(
        "[dec-miss-spawn] spawn_layers={spawn} serial_layers={ser}"
    ))
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn miss_spawn_reset() {
    for c in [&MISS_SPAWN_LAYERS, &MISS_SERIAL_LAYERS] {
        c.store(0, Ordering::Relaxed);
    }
}

/// [`EXPERT_IQ_UPLOAD_ENV`] の解釈 (純関数)。未設定・数値でない値は既定値。
pub fn upload_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse().unwrap_or(DEFAULT_UPLOAD_PER_TOKEN),
        _ => DEFAULT_UPLOAD_PER_TOKEN,
    }
}

/// 1 トークンあたりの上げ直し上限 (プロセスで 1 回だけ env を読む)。
pub fn upload_per_token() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| upload_from_value(std::env::var(EXPERT_IQ_UPLOAD_ENV).ok().as_deref()))
}

/// LRU が埋まっているときの上限 (プロセスで 1 回だけ env を読む)。
pub fn upload_when_full() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var(EXPERT_IQ_UPLOAD_FULL_ENV).ok() {
            Some(s) if !s.trim().is_empty() => {
                s.trim().parse().unwrap_or(DEFAULT_UPLOAD_WHEN_FULL)
            }
            _ => DEFAULT_UPLOAD_WHEN_FULL,
        }
    })
}

/// 型 → カーネルのスロット。未対応は `None` (呼び出し側は CPU へ = fail closed)。
pub fn slot(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ2S => Some(0),
        GgmlType::IQ3Xxs => Some(1),
        GgmlType::IQ3S => Some(2),
        GgmlType::IQ4Xs => Some(3),
        GgmlType::IQ4Nl => Some(4),
        GgmlType::Q2_0 => Some(5),
        _ => None,
    }
}

/// この型を新しいカーネルで読めるか。
pub fn supported(ty: GgmlType) -> bool {
    slot(ty).is_some()
}

/// カーネル名 (PTX の `.visible .entry`)。`cuModuleGetFunction` に渡す形。
pub fn kernel_name(slot: usize) -> Option<&'static str> {
    Some(match slot {
        0 => "dno_exp_gemv_iq2s",
        1 => "dno_exp_gemv_iq3xxs",
        2 => "dno_exp_gemv_iq3s",
        3 => "dno_exp_gemv_iq4xs",
        4 => "dno_exp_gemv_iq4nl",
        5 => "dno_exp_gemv_q2_0",
        _ => return None,
    })
}

/// silu カーネルの名前。
pub const SILU_KERNEL: &str = "dno_exp_silu_mul";

/// task 3720: 融合カーネル (`kernels_moe_fuse.cu`) のエントリ名。
///
/// `gate + up + silu` を 1 発で回す版と、`down + 重み付き和` を 1 発で回す版。
/// どちらもスロット順 ([`slot`]) で引く。
pub fn fuse_gu_kernel_name(slot: usize) -> Option<&'static str> {
    Some(match slot {
        0 => "dno_moe_fuse_gu_iq2s",
        1 => "dno_moe_fuse_gu_iq3xxs",
        2 => "dno_moe_fuse_gu_iq3s",
        3 => "dno_moe_fuse_gu_iq4xs",
        4 => "dno_moe_fuse_gu_iq4nl",
        5 => "dno_moe_fuse_gu_q2_0",
        _ => return None,
    })
}

/// task 3720: 融合 `down + 和` のエントリ名 (スロット順)。
pub fn fuse_dc_kernel_name(slot: usize) -> Option<&'static str> {
    Some(match slot {
        0 => "dno_moe_fuse_dc_iq2s",
        1 => "dno_moe_fuse_dc_iq3xxs",
        2 => "dno_moe_fuse_dc_iq3s",
        3 => "dno_moe_fuse_dc_iq4xs",
        4 => "dno_moe_fuse_dc_iq4nl",
        5 => "dno_moe_fuse_dc_q2_0",
        _ => return None,
    })
}

/// 1 行あたりのバイト数。ブロックサイズで割り切れない k は `None`。
///
/// `moe_expert::row_bytes` と同じ式だが、こちらは型の許可制を持たない純関数
/// (`(k / blck) * type_size`)。
pub fn row_bytes(ty: GgmlType, k: usize) -> Option<usize> {
    let bs = ty.blck_size();
    let ts = ty.type_size();
    if bs == 0 || ts == 0 || k == 0 || k % bs != 0 {
        return None;
    }
    // task 4009: `(k/bs)*ts` は usize で溢れうる (F32 の k=usize::MAX など)。
    // 溢れは None (呼び出し側は「この形は扱えない」へ落ちる)。
    (k / bs).checked_mul(ts)
}

/// カーネルの起動形。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IqLaunch {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
}

/// 層一括 GEMV の起動形 (純関数)。`None` = この形では起動しない。
///
/// 行は warp 単位なので `n_out` は 4 で切り上げる (端数 warp は `row >= n_out` で
/// 何も書かない)。`nseg` は grid.y、上限は 65535。
pub fn launch_plan(nseg: usize, n_out: usize) -> Option<IqLaunch> {
    const ROWS: usize = 4; // kernels_exp_iq.cu の EI_ROWS
    if nseg == 0 || n_out == 0 {
        return None;
    }
    let tiles = n_out.div_ceil(ROWS);
    if nseg > 65535 || tiles > 65535 {
        return None;
    }
    Some(IqLaunch {
        grid: (tiles as u32, nseg as u32, 1),
        block: (32 * ROWS as u32, 1, 1),
    })
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 1 リクエストぶんの観測 (task 144 の REPORT 用)
// ---------------------------------------------------------------------------
//
// ヒット率は「層で参照した expert のうち VRAM に載っていた割合」。GPU に倒した
// トークンだけでなく CPU のトークンも数える (載っていないと永久に上がらないため、
// 上げ直しの効果を同じ物差しで見たい)。台帳 (`DENNO_Q4_PROFILE`) とは独立に、
// リクエスト終端で 1 行だけ出す。

static LOOKUPS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static GPU_LAYERS: AtomicU64 = AtomicU64::new(0);
static GPU_EXPERTS: AtomicU64 = AtomicU64::new(0);
static UPLOADS: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶんの参照を積む (`lookups` = 選択 expert 数、`hits` = 載っていた数)。
pub fn note_lookup(lookups: u32, hits: u32) {
    LOOKUPS.fetch_add(lookups as u64, Ordering::Relaxed);
    HITS.fetch_add(hits as u64, Ordering::Relaxed);
}

/// 層一括 GEMV を 1 層ぶん回したことを積む (`n` = GPU で回した expert 数)。
pub fn note_gpu_layer(n: u32) {
    GPU_LAYERS.fetch_add(1, Ordering::Relaxed);
    GPU_EXPERTS.fetch_add(n as u64, Ordering::Relaxed);
}

/// task 261: 層一括 (旧 4 型) 経路が 1 層を GPU で完了した回数。
static BATCH_OK: AtomicU64 = AtomicU64::new(0);

/// task 261: 層一括経路が expert を載せられず per-expert 経路へ落ちた回数。
static BATCH_BAIL: AtomicU64 = AtomicU64::new(0);

/// 層一括経路が 1 層を回し切った。
pub fn note_batch_ok() {
    BATCH_OK.fetch_add(1, Ordering::Relaxed);
}

/// 層一括経路が途中で諦めた (1 本でも VRAM に載らなかった)。
pub fn note_batch_bail() {
    BATCH_BAIL.fetch_add(1, Ordering::Relaxed);
}

/// 上げ直し (H2D) を 1 本ぶん積む。
pub fn note_upload() {
    UPLOADS.fetch_add(1, Ordering::Relaxed);
}

/// 上げ直しに使ったホスト時間 (ns)。acquire = ページフォルト + H2D。
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);

/// 上げ直しのホスト時間を積む。
pub fn note_upload_ns(ns: u64) {
    UPLOAD_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 1 リクエストぶんの 1 行。ゲートが off / 参照 0 件なら `None`。
pub fn stats_line() -> Option<String> {
    if !iq_gpu_enabled() {
        return None;
    }
    let l = LOOKUPS.load(Ordering::Relaxed);
    if l == 0 {
        return None;
    }
    let h = HITS.load(Ordering::Relaxed);
    let layers = GPU_LAYERS.load(Ordering::Relaxed);
    let exps = GPU_EXPERTS.load(Ordering::Relaxed);
    let up = UPLOADS.load(Ordering::Relaxed);
    let vram = match crate::model::expert_vram::budget_usage() {
        Some((used, pinned, cap)) => format!(
            "vram={}MiB/{}MiB pin={}MiB",
            used >> 20,
            cap >> 20,
            pinned >> 20
        ),
        None => "vram=-".to_string(),
    };
    let up_ms = UPLOAD_NS.load(Ordering::Relaxed) as f64 / 1e6;
    // task 261: 載らなかった理由の内訳 (`type` = カーネルが無い型 / `budget` =
    // 予算に 1 本が入らない / `alloc` = 実メモリの確保に失敗)。
    #[cfg(feature = "cuda")]
    let (fb, fb_ty, fb_budget, fb_alloc) = crate::model::expert_vram::fallback_breakdown();
    #[cfg(not(feature = "cuda"))]
    let (fb, fb_ty, fb_budget, fb_alloc) = (0u64, 0u64, 0u64, 0u64);
    // task 794: 載せ替え方針と、頻度ゲートで載せなかった回数 (発火の証拠)。
    let pol = crate::model::expert_vram::policy_stats()
        .map(|(p, rej, _)| format!("policy={} adm_rej={rej}", p.as_str()))
        .unwrap_or_else(|| "policy=-".to_string());
    // task 261: 旧 4 型 (Q4_K / Q5_K / Q5_1 / Q8_0) の層一括経路の当たり外れ。
    let batch_ok = BATCH_OK.load(Ordering::Relaxed);
    let batch_bail = BATCH_BAIL.load(Ordering::Relaxed);
    Some(format!(
        "[exp-iq] lookups={l} hits={h} hit_rate={:.3} gpu_layers={layers} gpu_experts={exps} uploads={up} up_ms={up_ms:.1} batch_ok={batch_ok} batch_bail={batch_bail} fb={fb}(type={fb_ty} budget={fb_budget} alloc={fb_alloc}) {pol} {vram}",
        h as f64 / l as f64
    ))
}

/// task 271: 直前のリクエストの参照数と VRAM ヒット数。
///
/// `stats_line` と同じ積算を、整形せずに返す。`/v1/experts/stats` が
/// 「直前のリクエストの tier 別ヒット率」を出すのに使う (リクエスト終端で
/// [`stats_reset`] が 0 に戻す前に写す)。ゲート off でも 0/0 を返すだけ。
pub fn lookups_hits() -> (u64, u64) {
    (
        LOOKUPS.load(Ordering::Relaxed),
        HITS.load(Ordering::Relaxed),
    )
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn stats_reset() {
    for c in [
        &LOOKUPS,
        &HITS,
        &GPU_LAYERS,
        &GPU_EXPERTS,
        &UPLOADS,
        &UPLOAD_NS,
        &MISS_LAYERS,
        &MISS_N,
        &MISS_NS,
        &UPLOAD_LAYERS,
        &UPLOAD_N,
        &UPLOAD_LAYERS_NS,
        &BATCH_OK,
        &BATCH_BAIL,
    ] {
        c.store(0, Ordering::Relaxed);
    }
    for h in 0..=MAX_HIT_BUCKET {
        MH_LAYERS[h].store(0, Ordering::Relaxed);
        MH_MISS[h].store(0, Ordering::Relaxed);
        MH_MISS_NS[h].store(0, Ordering::Relaxed);
        MH_UP[h].store(0, Ordering::Relaxed);
        MH_UP_NS[h].store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// task 190: ヒット本数ごとの「ミス CPU 計算」と「上げ直し」
// ---------------------------------------------------------------------------
//
// `exp_miss` / `exp_upload` は台帳では 1 本の数字しか出ないので、
// 「ヒット率が変わるとどう変わるか」が読めない。ここでは 1 層ぶんの実測を
// ヒット本数 (GPU で回した expert 数) のバケットへ積み、リクエスト終端に
// 1 行で出す。計測は `DENNO_Q4_PROFILE` のときだけ (Instant 2 回/層)。
//
// 列: ヒット本数 / 層数 / ミス本数 / ミス CPU の合計 ms / 1 トークンあたり /
//     上げ直した本数 / 上げ直しの合計 ms / 1 本あたり us。

/// ヒット本数のバケット上限 (n_expert_used = 10 まで)。
pub const MAX_HIT_BUCKET: usize = 10;

static MH_LAYERS: [AtomicU64; MAX_HIT_BUCKET + 1] =
    [const { AtomicU64::new(0) }; MAX_HIT_BUCKET + 1];
static MH_MISS: [AtomicU64; MAX_HIT_BUCKET + 1] =
    [const { AtomicU64::new(0) }; MAX_HIT_BUCKET + 1];
static MH_MISS_NS: [AtomicU64; MAX_HIT_BUCKET + 1] =
    [const { AtomicU64::new(0) }; MAX_HIT_BUCKET + 1];
static MH_UP: [AtomicU64; MAX_HIT_BUCKET + 1] =
    [const { AtomicU64::new(0) }; MAX_HIT_BUCKET + 1];
static MH_UP_NS: [AtomicU64; MAX_HIT_BUCKET + 1] =
    [const { AtomicU64::new(0) }; MAX_HIT_BUCKET + 1];

/// 直近の層ぶんの合計 (行を出すときの分母に使う)。
static MISS_LAYERS: AtomicU64 = AtomicU64::new(0);
static MISS_N: AtomicU64 = AtomicU64::new(0);
static MISS_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_LAYERS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_N: AtomicU64 = AtomicU64::new(0);
static UPLOAD_LAYERS_NS: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶんのミス CPU 計算を積む (`hits` = GPU で回した本数)。
pub fn note_layer_miss(hits: u32, n_miss: u32, ns: u64) {
    if !crate::model::q4ledger::enabled() {
        return;
    }
    let h = (hits as usize).min(MAX_HIT_BUCKET);
    MH_LAYERS[h].fetch_add(1, Ordering::Relaxed);
    MH_MISS[h].fetch_add(n_miss as u64, Ordering::Relaxed);
    MH_MISS_NS[h].fetch_add(ns, Ordering::Relaxed);
    MISS_LAYERS.fetch_add(1, Ordering::Relaxed);
    MISS_N.fetch_add(n_miss as u64, Ordering::Relaxed);
    MISS_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 1 層ぶんの上げ直し (ページフォルト + H2D) を積む。
pub fn note_layer_upload(hits: u32, n_up: u32, ns: u64) {
    if !crate::model::q4ledger::enabled() {
        return;
    }
    let h = (hits as usize).min(MAX_HIT_BUCKET);
    MH_UP[h].fetch_add(n_up as u64, Ordering::Relaxed);
    MH_UP_NS[h].fetch_add(ns, Ordering::Relaxed);
    UPLOAD_LAYERS.fetch_add(1, Ordering::Relaxed);
    UPLOAD_N.fetch_add(n_up as u64, Ordering::Relaxed);
    UPLOAD_LAYERS_NS.fetch_add(ns, Ordering::Relaxed);
}

/// task 190: ヒット本数ごとの表 (PROFILE のときだけ 1 行)。
///
/// `tok` は窓のトークン数 (128)。「1 トークンあたり」の列に使う。
pub fn hit_lines(tok: u64) -> Vec<String> {
    if !crate::model::q4ledger::enabled() || !iq_gpu_enabled() {
        return Vec::new();
    }
    let layers = MISS_LAYERS.load(Ordering::Relaxed);
    if layers == 0 {
        return Vec::new();
    }
    let tok = tok.max(1);
    let mut s = String::from(
        "[exp-iq-hit] ヒット本数ごと (gpu expert 数): 層 ミス ミスCPUms/tok 上げ本 上げms/tok us/本",
    );
    for h in 0..=MAX_HIT_BUCKET {
        let n = MH_LAYERS[h].load(Ordering::Relaxed);
        if n == 0 {
            continue;
        }
        let miss = MH_MISS[h].load(Ordering::Relaxed);
        let miss_ms = MH_MISS_NS[h].load(Ordering::Relaxed) as f64 / 1e6;
        let up = MH_UP[h].load(Ordering::Relaxed);
        let up_ms = MH_UP_NS[h].load(Ordering::Relaxed) as f64 / 1e6;
        let us_up = if up > 0 {
            up_ms * 1e3 / up as f64
        } else {
            0.0
        };
        s.push_str(&format!(
            " | h{h} {n}層 {miss}本 {:.3} {up}本 {:.3} {us_up:.0}us",
            miss_ms / tok as f64,
            up_ms / tok as f64
        ));
    }
    s.push_str(&format!(
        " || 計 {layers}層 ミス{}本/{}層 {:.3}ms/tok 上げ{}本 {:.3}ms/tok",
        MISS_N.load(Ordering::Relaxed),
        MISS_LAYERS.load(Ordering::Relaxed),
        MISS_NS.load(Ordering::Relaxed) as f64 / 1e6 / tok as f64,
        UPLOAD_N.load(Ordering::Relaxed),
        UPLOAD_LAYERS_NS.load(Ordering::Relaxed) as f64 / 1e6 / tok as f64
    ));
    vec![s]
}

// カーネルのミラー (GPU 無しで索引と累積順を確かめるため)
// ---------------------------------------------------------------------------

/// カーネルが 1 レーンぶん読む要素数 (256 要素ブロックの型)。
const LANE_ELEMS: usize = 8;

/// カーネルと同じ手順で 1 ブロック (`blk`) の 256 要素 (IQ4_NL は 32、Q2_0 は 64) を
/// `out_block` に書く。`lane` は 0..32。
///
/// 返り値は書いた要素数 (`None` ならこの型はミラー未対応)。
#[allow(clippy::too_many_arguments)]
fn mirror_block(ty: GgmlType, blk: &[u8], lane: usize, out_block: &mut [f32]) -> Option<usize> {
    use crate::kquant_tables as t;
    match ty {
        GgmlType::IQ2S => {
            // d(2) + qs[32] + signs[32] + qh[8] + scales[8]
            let d = f16(blk, 0);
            let ib32 = lane >> 2;
            let l4 = lane & 3;
            let qh = blk[66 + ib32] as u32;
            let idx = blk[2 + lane] as usize | (((qh << (8 - 2 * l4)) & 0x300) as usize);
            let sg = blk[34 + lane];
            let sc = blk[74 + ib32];
            let nib = if l4 & 2 != 0 { sc >> 4 } else { sc & 0x0f };
            let db = d * (0.5 + nib as f32) * 0.25;
            let grid = t::IQ2S_GRID[idx].to_le_bytes();
            for j in 0..8 {
                let gv = grid[j] as f32;
                let sgn = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                out_block[lane * LANE_ELEMS + j] = db * gv * sgn;
            }
            Some(256)
        }
        GgmlType::IQ3Xxs => {
            let d = f16(blk, 0);
            let ib32 = lane >> 2;
            let l4 = lane & 3;
            let aux = u32::from_le_bytes([
                blk[66 + ib32 * 4],
                blk[67 + ib32 * 4],
                blk[68 + ib32 * 4],
                blk[69 + ib32 * 4],
            ]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let signs = t::KSIGNS_IQ2XS[((aux >> (7 * l4)) & 127) as usize];
            let g1 = t::IQ3XXS_GRID[blk[2 + ib32 * 8 + 2 * l4] as usize].to_le_bytes();
            let g2 = t::IQ3XXS_GRID[blk[2 + ib32 * 8 + 2 * l4 + 1] as usize].to_le_bytes();
            for j in 0..4 {
                let s0 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                let s1 = if signs & (1 << (j + 4)) != 0 {
                    -1.0
                } else {
                    1.0
                };
                out_block[lane * LANE_ELEMS + j] = db * g1[j] as f32 * s0;
                out_block[lane * LANE_ELEMS + 4 + j] = db * g2[j] as f32 * s1;
            }
            Some(256)
        }
        GgmlType::IQ3S => {
            let d = f16(blk, 0);
            let g = lane >> 2;
            let l4 = lane & 3;
            let sc = blk[106 + (g >> 1)];
            let nib = if g & 1 != 0 { sc >> 4 } else { sc & 0x0f };
            let db = d * (1.0 + 2.0 * nib as f32);
            let qh = blk[66 + g] as u32;
            let idx1 = blk[2 + g * 8 + 2 * l4] as usize | (((qh << (8 - 2 * l4)) & 256) as usize);
            let idx2 =
                blk[2 + g * 8 + 2 * l4 + 1] as usize | (((qh << (7 - 2 * l4)) & 256) as usize);
            let signs = blk[74 + g * 4 + l4];
            let g1 = t::IQ3S_GRID[idx1].to_le_bytes();
            let g2 = t::IQ3S_GRID[idx2].to_le_bytes();
            for j in 0..4 {
                let s0 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                let s1 = if signs & (1 << (j + 4)) != 0 {
                    -1.0
                } else {
                    1.0
                };
                out_block[lane * LANE_ELEMS + j] = db * g1[j] as f32 * s0;
                out_block[lane * LANE_ELEMS + 4 + j] = db * g2[j] as f32 * s1;
            }
            Some(256)
        }
        GgmlType::IQ4Xs => {
            let d = f16(blk, 0);
            let g = lane >> 2;
            let h4 = lane & 3;
            let half = h4 >> 1;
            let jbase = (h4 & 1) * 8;
            let sh = blk[2] as u32 | ((blk[3] as u32) << 8);
            let sl = blk[4 + (g >> 1)] as u32;
            let ls = ((sl >> (4 * (g & 1))) & 0x0f) | (((sh >> (2 * g)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for j in 0..8 {
                let byte = blk[8 + g * 16 + jbase + j];
                let q = if half != 0 { byte >> 4 } else { byte & 0x0f } as usize;
                let gv = t::KVALUES_IQ4NL[q] as f32;
                out_block[lane * LANE_ELEMS + j] = dl * gv;
            }
            Some(256)
        }
        GgmlType::IQ4Nl => {
            // レーン 1 本 = 1 ブロック (32 要素)。`out_block` は 32 要素。
            let d = f16(blk, 0);
            for j in 0..16 {
                let lo = (blk[2 + j] & 0x0f) as usize;
                let hi = (blk[2 + j] >> 4) as usize;
                out_block[j] = d * t::KVALUES_IQ4NL[lo] as f32;
                out_block[16 + j] = d * t::KVALUES_IQ4NL[hi] as f32;
            }
            Some(32)
        }
        GgmlType::Q2_0 => {
            // レーン 1 本 = 1 ブロック (64 要素)。
            let d = f16(blk, 0);
            for j in 0..64 {
                let q = ((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3) as i32;
                out_block[j] = (q - 1) as f32 * d;
            }
            Some(64)
        }
        _ => None,
    }
}

/// 行のバイト列を 1 行ぶんデコードする (カーネルと同じ索引)。
///
/// `out.len()` は `k`。要素の並びは [`crate::kquant::dequant_row`] と一致する
/// (テストがビット一致で確かめる)。
pub fn dequant_mirror(ty: GgmlType, row: &[u8], k: usize, out: &mut [f32]) -> bool {
    let Some(bs) = mirror_block_size(ty) else {
        return false;
    };
    if out.len() != k || k % bs != 0 {
        return false;
    }
    let nb = k / bs;
    let mut block = vec![0.0f32; bs];
    for b in 0..nb {
        let bytes = &row[b * ty.type_size()..(b + 1) * ty.type_size()];
        if bs == 256 {
            // 32 レーンが 8 要素ずつ (lane * 8 + j の位置へ書く)。
            for lane in 0..32 {
                mirror_block(ty, bytes, lane, &mut block).expect("mirror");
            }
        } else {
            // 1 レーン = 1 ブロック。ブロック内の並びをそのまま使う。
            mirror_block(ty, bytes, 0, &mut block).expect("mirror");
        }
        out[b * bs..(b + 1) * bs].copy_from_slice(&block);
    }
    true
}

/// 1 ブロックの要素数 (カーネルのレーン割り当ての単位)。
pub fn mirror_block_size(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ2S | GgmlType::IQ3Xxs | GgmlType::IQ3S | GgmlType::IQ4Xs => Some(256),
        GgmlType::IQ4Nl => Some(32),
        GgmlType::Q2_0 => Some(64),
        _ => None,
    }
}

/// カーネルの累積順そのままで 1 行の内積を取る (テスト用)。
///
/// レーンごとに自分の要素を昇順に足し、最後に `__shfl_down_sync` と同じ木で束ねる。
pub fn dot_mirror(ty: GgmlType, row: &[u8], k: usize, x: &[f32]) -> Option<f32> {
    let bs = mirror_block_size(ty)?;
    if x.len() != k || k % bs != 0 {
        return None;
    }
    let nb = k / bs;
    let mut lane_acc = [0.0f32; 32];
    let mut block = vec![0.0f32; bs];
    for b in 0..nb {
        let bytes = &row[b * ty.type_size()..(b + 1) * ty.type_size()];
        let xb = &x[b * bs..(b + 1) * bs];
        if bs == 256 {
            for lane in 0..32 {
                mirror_block(ty, bytes, lane, &mut block).expect("mirror");
                for j in 0..8 {
                    lane_acc[lane] += block[lane * 8 + j] * xb[lane * 8 + j];
                }
            }
        } else {
            mirror_block(ty, bytes, 0, &mut block).expect("mirror");
            // 1 レーン = 1 ブロック: レーン b % 32 がこのブロックを持つ。
            let lane = b % 32;
            for j in 0..bs {
                lane_acc[lane] += block[j] * xb[j];
            }
        }
    }
    // __shfl_down_sync と同じ木 (同時更新)。
    let mut a = lane_acc;
    let mut off = 16;
    while off > 0 {
        for l in 0..off {
            a[l] += a[l + off];
        }
        off >>= 1;
    }
    Some(a[0])
}

/// blk の先頭 2 バイトを f16 として f32 にする (`kquant` の `f16_to_f32` と同じ式)。
fn f16(blk: &[u8], off: usize) -> f32 {
    let h = u16::from_le_bytes([blk[off], blk[off + 1]]);
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut m = man;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kquant;

    /// 決定的な擬似乱数 (外部クレートを使わない)。
    fn fill(seed: u64, buf: &mut [u8]) {
        let mut s = seed | 1;
        for b in buf.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s >> 24) as u8;
        }
    }

    fn types() -> Vec<GgmlType> {
        vec![
            GgmlType::IQ2S,
            GgmlType::IQ3Xxs,
            GgmlType::IQ3S,
            GgmlType::IQ4Xs,
            GgmlType::IQ4Nl,
            GgmlType::Q2_0,
        ]
    }

    /// task 356: `DENNO_DEC_EXP_D2H_STREAM` は**既定 off** で、明示的な真値だけ on。
    ///
    /// lab の COND は `VAR=value` をそのまま env にするので、`0` / 空 / 未知の値で
    /// 黙って on になると A/B が壊れる。ここで解釈を固定する。
    #[test]
    fn dec_d2h_stream_gate_defaults_off() {
        assert!(!dec_d2h_stream_from_value(None), "未設定は off");
        for v in ["", "0", "off", "false", "no", "2", "abc", " ON?"] {
            assert!(!dec_d2h_stream_from_value(Some(v)), "{v:?} は off");
        }
        for v in ["1", "on", "true", "yes", " ON ", "True"] {
            assert!(dec_d2h_stream_from_value(Some(v)), "{v:?} は on");
        }
    }

    /// task 356: 積算が 0 のときは行を出さず、コピーを数えると 1 行になる
    /// (ゲート on でも「分岐が発火したか」を数字で読めるようにする)。
    #[test]
    fn dec_d2h_stream_line_counts_copies() {
        d2h_stream_reset();
        assert!(d2h_stream_line_with(true).is_none(), "0 本なら行を出さない");
        note_d2h_stream_copy();
        assert!(
            d2h_stream_line_with(false).is_none(),
            "ゲート off は数えていても行を出さない"
        );
        let line = d2h_stream_line_with(true).expect("ゲート on なら行が出る");
        assert!(line.contains("copies=1"), "{line}");
        note_d2h_stream_wait(2_000_000);
        note_d2h_stream_fallback();
        let line = d2h_stream_line_with(true).expect("行が出る");
        assert!(line.contains("wait=2.00ms"), "{line}");
        assert!(line.contains("fallback=1"), "{line}");
        assert!(line.contains("us/copy=2000.0"), "{line}");
        d2h_stream_reset();
        assert!(d2h_stream_line_with(true).is_none(), "0 に戻したら行を出さない");
    }

    /// task 356: `DENNO_DEC_EXP_SUM_ZC` は**既定 on** (lab t356b で採否 yes)。
    /// 明示的な偽値だけ切る (lab の COND は `VAR=value` をそのまま env にする)。
    #[test]
    fn sum_zc_gate_defaults_on() {
        assert!(sum_zc_from_value(None), "未設定は on");
        for v in ["0", "off", "false", "no", " OFF ", "False"] {
            assert!(!sum_zc_from_value(Some(v)), "{v:?} は off");
        }
        for v in ["", "1", "on", "true", "yes", "2", "abc"] {
            assert!(sum_zc_from_value(Some(v)), "{v:?} は on (偽値だけ切る)");
        }
    }

    /// task 3570: `DENNO_DEC_EXP_HOSTFAST` は**既定 on** (lab t3570b で採否 yes)。
    #[test]
    fn hostfast_gate_defaults_on() {
        assert!(hostfast_from_value(None), "未設定は on");
        for v in ["0", "off", "FALSE", " no "] {
            assert!(!hostfast_from_value(Some(v)), "{v:?} は off");
        }
        for v in ["", "1", "on", "true", "yes", "2", "abc"] {
            assert!(hostfast_from_value(Some(v)), "{v:?} は on (偽値だけ切る)");
        }
    }

    /// task 3570: 器を使い回した層数を数える (0 層なら行を出さない)。
    #[test]
    fn hostfast_line_counts_layers() {
        hostfast_reset();
        assert!(hostfast_line_with(true, 0).is_none(), "0 層なら出さない");
        note_hostfast_layer();
        note_hostfast_layer();
        assert_eq!(hostfast_layers(), 2, "数える");
        let line = hostfast_line_with(true, 2).expect("ゲート on なら出る");
        assert!(line.contains("layers=2"), "{line}");
        assert!(
            hostfast_line_with(false, 2).is_none(),
            "ゲート off は数えていても出さない"
        );
        hostfast_reset();
        assert_eq!(hostfast_layers(), 0);
    }

    /// task 356: 和の ZC の積算 (0 層なら行を出さない / 数えると出る)。
    #[test]
    fn sum_zc_line_counts_layers() {
        sum_zc_reset();
        assert!(sum_zc_line_with(true).is_none(), "0 層なら行を出さない");
        note_sum_zc_layer();
        note_sum_zc_layer();
        assert!(
            sum_zc_line_with(false).is_none(),
            "ゲート off は数えていても行を出さない"
        );
        let line = sum_zc_line_with(true).expect("ゲート on なら行が出る");
        assert!(line.contains("sum_zc_layers=2"), "{line}");
        note_sum_zc_fallback();
        let line = sum_zc_line_with(true).expect("行が出る");
        assert!(line.contains("fallback=1"), "{line}");
        sum_zc_reset();
        assert!(sum_zc_line_with(true).is_none(), "0 に戻したら行を出さない");
    }

    /// task 4312: `DENNO_DEC_EXP_COMB_DEV` は**既定 on** (明示的な偽値だけ off)。
    /// 分岐が発火した層数を 1 行で出す (ゲート on でも 0 層なら出さない)。
    #[test]
    fn comb_dev_gate_and_line() {
        assert!(exp_comb_dev_from_value(None), "既定 on");
        assert!(exp_comb_dev_from_value(Some("")), "空は既定 (on)");
        for v in ["0", "off", "false", "no", " OFF ", "False"] {
            assert!(!exp_comb_dev_from_value(Some(v)), "{v:?} は off");
        }
        for v in ["1", "on", "true", "yes", " ON ", "TRUE"] {
            assert!(exp_comb_dev_from_value(Some(v)), "{v:?} は on");
        }
        comb_dev_reset();
        assert!(comb_dev_line_with(true).is_none(), "0 層なら行を出さない");
        note_comb_dev_layer();
        note_comb_dev_layer();
        assert!(
            comb_dev_line_with(false).is_none(),
            "ゲート off は数えていても行を出さない"
        );
        let line = comb_dev_line_with(true).expect("ゲート on なら行が出る");
        assert!(line.contains("dev_layers=2"), "{line}");
        note_comb_dev_fallback();
        let line = comb_dev_line_with(true).expect("行が出る");
        assert!(line.contains("fallback=1"), "{line}");
        comb_dev_reset();
        assert!(comb_dev_line_with(true).is_none(), "0 に戻したら行を出さない");
    }

    /// task 388: `DENNO_DEC_MISS_SPAWN` は**既定 on** (lab t388b で採否 yes)、
    /// 明示的な偽値だけ切る。`DENNO_DEC_MISS_SERIAL` は既定 off (診断用)。
    #[test]
    fn miss_spawn_gates_parse_explicitly() {
        assert!(miss_spawn_from_value(None), "既定 on");
        assert!(miss_spawn_from_value(Some("")), "空は on");
        for v in ["0", "off", "false", "no", " OFF ", "False"] {
            assert!(!miss_spawn_from_value(Some(v)), "{v:?} は off");
        }
        for v in ["1", "on", "true", "yes", "2", "abc"] {
            assert!(miss_spawn_from_value(Some(v)), "{v:?} は on (偽値だけ切る)");
        }
        // serial は診断用なので既定 off (明示的な真値だけ on)。
        assert!(!on_from_value(None));
        assert!(!on_from_value(Some("0")));
        assert!(on_from_value(Some("1")));
        assert!(on_from_value(Some("TRUE")));
    }

    /// task 388: 発火した層数を数えて 1 行で出す (ゲート off / 0 層なら出さない)。
    #[test]
    fn miss_spawn_line_counts_fired_layers() {
        miss_spawn_reset();
        assert!(miss_spawn_line_with(true, true, 0, 0).is_none(), "0 層なら出さない");
        note_miss_spawn_layer();
        note_miss_spawn_layer();
        note_miss_serial_layer();
        let spawn = MISS_SPAWN_LAYERS.load(Ordering::Relaxed);
        let ser = MISS_SERIAL_LAYERS.load(Ordering::Relaxed);
        assert_eq!((spawn, ser), (2, 1), "数える");
        let line = miss_spawn_line_with(true, false, spawn, ser).expect("ゲート on なら出る");
        assert!(line.contains("spawn_layers=2"), "{line}");
        assert!(line.contains("serial_layers=1"), "{line}");
        assert!(
            miss_spawn_line_with(false, false, spawn, ser).is_none(),
            "ゲート off は数えていても出さない"
        );
        miss_spawn_reset();
        assert_eq!(MISS_SPAWN_LAYERS.load(Ordering::Relaxed), 0);
        assert_eq!(MISS_SERIAL_LAYERS.load(Ordering::Relaxed), 0);
    }


    /// ミラーの索引が `kquant::dequant_row` とビット一致する (全 6 型 x 実形の k)。
    #[test]
    fn mirror_matches_dequant_row() {
        for ty in types() {
            let ts = ty.type_size();
            for k in [256usize, 640, 2560, 5120] {
                if k % ty.blck_size() != 0 {
                    continue;
                }
                let nblk = k / ty.blck_size();
                let mut row = vec![0u8; nblk * ts];
                fill(
                    0x9e37_79b9_7f4a_7c15u64.wrapping_mul(k as u64 + 1),
                    &mut row,
                );
                // f16 のスケールが inf/NaN になると比較が意味を失うので指数部を抑える。
                for b in 0..nblk {
                    row[b * ts + 1] &= 0x3b; // 指数の上位ビットを落とす (|exp| を小さく)
                }
                let want = kquant::dequant_row(ty, &row, k);
                let mut got = vec![0.0f32; k];
                assert!(
                    dequant_mirror(ty, &row, k, &mut got),
                    "{ty:?} k={k}: mirror 未対応"
                );
                for i in 0..k {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "{ty:?} k={k} 要素 {i}: mirror と dequant_row がずれた"
                    );
                }
                assert!(
                    got.iter().any(|v| *v != 0.0),
                    "{ty:?}: 全部 0 では比較にならない"
                );
            }
        }
    }

    /// ミラーの内積が逐次 f32 内積と相対 1e-5 以内 (累積順が違うだけ)。
    #[test]
    fn dot_mirror_is_close_to_sequential_dot() {
        for ty in types() {
            let k = 2560usize;
            let ts = ty.type_size();
            let nblk = k / ty.blck_size();
            let mut row = vec![0u8; nblk * ts];
            fill(0x1234_5678_9abc_def1, &mut row);
            for b in 0..nblk {
                row[b * ts + 1] &= 0x3b;
            }
            let x: Vec<f32> = (0..k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
                .collect();
            let w = kquant::dequant_row(ty, &row, k);
            let mut seq = 0.0f32;
            for i in 0..k {
                seq += w[i] * x[i];
            }
            let got = dot_mirror(ty, &row, k, &x).expect("dot");
            let denom = seq.abs().max(1e-6);
            assert!(
                (got - seq).abs() / denom < 1e-5,
                "{ty:?}: mirror {got} と逐次 {seq} が離れすぎ"
            );
        }
    }

    /// スロット・行長・起動形の基本。
    #[test]
    fn slots_and_launch_plan() {
        assert_eq!(slot(GgmlType::IQ2S), Some(0));
        assert_eq!(slot(GgmlType::Q2_0), Some(5));
        assert_eq!(slot(GgmlType::Q4K), None, "既存 4 型は IQ 経路の担当外");
        assert!(kernel_name(0).unwrap().starts_with("dno_exp_gemv_"));
        assert!(kernel_name(SLOTS).is_none());
        // gate (k=2560 IQ2_S): 820 B/行、down (k=640 IQ4_NL): 360 B/行
        assert_eq!(row_bytes(GgmlType::IQ2S, 2560), Some(820));
        assert_eq!(row_bytes(GgmlType::IQ4Nl, 640), Some(360));
        assert_eq!(row_bytes(GgmlType::Q2_0, 640), Some(180));
        assert_eq!(row_bytes(GgmlType::IQ2S, 640), None, "256 で割り切れない");
        // gate/up: 640 行 -> 160 タイル、down: 2560 行 -> 640 タイル
        let p = launch_plan(10, 640).expect("plan");
        assert_eq!(p.grid, (160, 10, 1));
        assert_eq!(p.block, (128, 1, 1));
        let q = launch_plan(10, 2560).expect("plan");
        assert_eq!(q.grid, (640, 10, 1));
        assert!(launch_plan(0, 640).is_none());
        assert!(launch_plan(10, 0).is_none());
    }

    /// ホスト側が読む名前が .cu のカーネル名と一致する (名前の食い違いは
    /// 実機でしか分からないので、ソースを読んで突き合わせる)。
    #[test]
    fn kernel_names_exist_in_cu_source() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let cu = std::fs::read_to_string(dir.join("kernels_exp_iq.cu")).expect(".cu が読めない");
        for i in 0..SLOTS {
            let name = kernel_name(i).expect("slot");
            assert!(
                cu.contains(&format!("__global__ void {name}(")),
                "{name} が kernels_exp_iq.cu に無い"
            );
        }
        assert!(
            cu.contains(&format!("__global__ void {SILU_KERNEL}(")),
            "{SILU_KERNEL} が kernels_exp_iq.cu に無い"
        );
        // PTX の生成先 (build_ptx.sh の exp_iq) と cuda.rs が読む名前が同じであること。
        let sh = std::fs::read_to_string(dir.join("build_ptx.sh")).expect("build_ptx.sh");
        assert!(
            sh.contains("exp_iq)       echo \"kernels_exp_iq.cu"),
            "build_ptx.sh に exp_iq の規則が無い"
        );
    }

    /// コミット済みの PTX が .cu と同じ引数の数を持つ (ABI の取り違えは実機で
    /// しか分からないので、PTX の `.param` 行を数えて固定する)。
    #[test]
    fn committed_ptx_has_expected_params() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_exp_iq.ptx")) else {
            // PTX 未生成のツリーでは何も言えない (カーネル無し = CPU へ落ちるだけ)。
            return;
        };
        let count = |name: &str| -> Option<usize> {
            let head = format!(".visible .entry {name}(");
            let i = ptx.find(&head)?;
            let rest = &ptx[i + head.len()..];
            let end = rest.find(')').unwrap_or(rest.len());
            Some(rest[..end].matches(".param").count())
        };
        for i in 0..SLOTS {
            let name = kernel_name(i).expect("slot");
            assert_eq!(count(name), Some(8), "{name} の引数の数が .cu と違う");
        }
        assert_eq!(count(SILU_KERNEL), Some(4), "{SILU_KERNEL} の引数の数");
    }

    /// task 190: v2 ゲートは**既定 on** (`DENNO_EXP_IQ_V2`、lab t190c で採用)。
    /// PTX があれば引数の数も v1 と同じ 8 / silu は 4 であることを固定する。
    #[test]
    fn v2_gate_and_ptx_params() {
        assert!(iq_v2_from_value(None));
        assert!(iq_v2_from_value(Some("1")));
        assert!(iq_v2_from_value(Some("on")));
        assert!(iq_v2_from_value(Some(" ON ")));
        assert!(!iq_v2_from_value(Some("0")));
        assert!(!iq_v2_from_value(Some("off")));
        assert!(!iq_v2_from_value(Some("false")));
        assert!(!iq_v2_from_value(Some("no")));
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_exp_iq_v2.ptx")) else {
            return;
        };
        let count = |name: &str| -> Option<usize> {
            let head = format!(".visible .entry {name}(");
            let i = ptx.find(&head)?;
            let rest = &ptx[i + head.len()..];
            let end = rest.find(')').unwrap_or(rest.len());
            Some(rest[..end].matches(".param").count())
        };
        for i in 0..SLOTS {
            let name = kernel_name(i).expect("slot");
            assert_eq!(count(name), Some(8), "v2: {name} の引数の数が .cu と違う");
        }
        assert_eq!(count(SILU_KERNEL), Some(4), "v2: {SILU_KERNEL} の引数の数");
    }

    /// task 275: v3 ゲートは**既定 off** (`DENNO_EXP_IQ_V3`)。名前は .cu に在り、
    /// v2 と同じ 8 引数であること (PTX があれば引数の数も見る)。
    #[test]
    fn v3_gate_and_kernel_names() {
        // adopted 2026-11-13: default on, explicit false values turn it off.
        assert!(iq_v3_from_value(None));
        assert!(iq_v3_from_value(Some("")));
        assert!(iq_v3_from_value(Some("1")));
        assert!(iq_v3_from_value(Some("on")));
        assert!(iq_v3_from_value(Some(" true ")));
        assert!(!iq_v3_from_value(Some("0")));
        assert!(!iq_v3_from_value(Some("off")));
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let cu = std::fs::read_to_string(dir.join("kernels_exp_iq_v3.cu")).expect(".cu が読めない");
        for i in IQ_V3_SLOTS {
            let name = kernel_name(i).expect("slot");
            let full = format!("{name}_v3");
            assert!(cu.contains(&format!("__global__ void {full}(")), "{full} が .cu に無い");
        }
        // v3 が差し替えないスロットは v2 の名前のまま (取り違えの防止)。
        for i in 0..SLOTS {
            if IQ_V3_SLOTS.contains(&i) {
                continue;
            }
            let name = kernel_name(i).expect("slot");
            assert!(!cu.contains(&format!("__global__ void {name}_v3(")), "{name} は v3 の担当外");
        }
        // PTX があれば引数 8 本 (v1/v2 と同じ segment 表)。
        let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_exp_iq_v3.ptx")) else {
            return;
        };
        for i in IQ_V3_SLOTS {
            let name = format!("{}_v3", kernel_name(i).expect("slot"));
            let head = format!(".visible .entry {name}(");
            let j = ptx.find(&head).expect("v3 PTX に kernel が無い");
            let rest = &ptx[j + head.len()..];
            let end = rest.find(')').unwrap_or(rest.len());
            assert_eq!(rest[..end].matches(".param").count(), 8, "{name} の引数の数");
        }
    }

    /// .h の C 配列を数値列にする (0x.. / 10 進 / 接尾辞 u ull を食う)。
    fn header_values(src: &str, name: &str) -> Vec<u64> {
        let head = format!("{name}[");
        let i = src.find(&head).unwrap_or_else(|| panic!("{name} が .h に無い"));
        let open = src[i..].find('{').expect("{ が無い") + i;
        let close = src[open..].find('}').expect("} が無い") + open;
        let body = &src[open + 1..close];
        let mut out = Vec::new();
        for tok in body.split(',') {
            let t = tok.trim().trim_end_matches("ull").trim_end_matches('u').trim();
            if t.is_empty() {
                continue;
            }
            let v = if let Some(h) = t.strip_prefix("0x") {
                u64::from_str_radix(h, 16).expect("hex")
            } else {
                t.parse::<u64>().expect("dec")
            };
            out.push(v);
        }
        out
    }

    /// task 275: 詰めた表 (`dno_iq2s_grid2` / `dno_iq3s_grid32`) が元の表と
    /// **同じ値**を与えること。GPU 無しで確かめられる部分をここで固定する。
    #[test]
    fn compact_tables_match_originals() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let h = std::fs::read_to_string(dir.join("kernels_exp_iq_tables.h")).expect(".h が読めない");
        const LUT: [u64; 3] = [8, 25, 43];
        let g = header_values(&h, "dno_iq2s_grid2");
        let full = header_values(&h, "dno_iq2s_grid");
        assert_eq!(g.len(), 1024);
        assert_eq!(full.len(), 1024);
        for i in 0..1024 {
            for j in 0..8 {
                let code = (g[i] >> (2 * j)) & 3;
                let want = (full[i] >> (8 * j)) & 0xff;
                assert_ne!(code, 3, "iq2s: code 3 が使われている (entry {i} j {j})");
                assert_eq!(LUT[code as usize], want, "iq2s: entry {i} j {j}");
            }
        }
        let g32 = header_values(&h, "dno_iq3s_grid32");
        let full3 = header_values(&h, "dno_iq3s_grid");
        assert_eq!(g32.len(), 512);
        assert_eq!(full3.len(), 512);
        for i in 0..512 {
            assert_eq!(full3[i] >> 32, 0, "iq3s: 上位 32 bit が 0 でない (entry {i})");
            assert_eq!(g32[i], full3[i] & 0xffff_ffff, "iq3s: entry {i}");
        }
    }

    /// task 190: ヒット本数ごとの表はゲート off では空。
    #[test]
    fn hit_lines_are_silent_when_off() {
        stats_reset();
        if !crate::model::q4ledger::enabled() {
            assert!(hit_lines(128).is_empty());
        }
        note_layer_miss(9, 1, 1000);
        note_layer_upload(9, 1, 1000);
        stats_reset();
        assert_eq!(MISS_N.load(Ordering::Relaxed), 0);
        assert_eq!(UPLOAD_N.load(Ordering::Relaxed), 0);
    }

    /// ゲートは既定 off、`DENNO_EXPERT_IQ_UPLOAD` の既定は 8。
    #[test]
    fn env_parsing() {
        assert!(!iq_gpu_from_value(None));
        assert!(iq_gpu_from_value(Some("1")));
        assert!(iq_gpu_from_value(Some(" on ")));
        assert!(!iq_gpu_from_value(Some("0")));
        assert_eq!(upload_from_value(None), DEFAULT_UPLOAD_PER_TOKEN);
        assert_eq!(upload_from_value(Some("")), DEFAULT_UPLOAD_PER_TOKEN);
        assert_eq!(upload_from_value(Some("0")), 0);
        assert_eq!(upload_from_value(Some("24")), 24);
        assert_eq!(upload_from_value(Some("x")), DEFAULT_UPLOAD_PER_TOKEN);
    }

    // -----------------------------------------------------------------------
    // task 940: LUT 版 (`DENNO_CUDA_IQ3_LUT_OPT`) の CPU ミラー
    //
    // カーネル (`kernels_exp_iq_lut.cu`) は v2 / v3 と **表の持ち方だけ**が違う
    // (IQ3_XXS は ksigns を u32 語 + shuffle、IQ3_S は格子を 4 bit 詰めの u16)。
    // ここでは同じ索引・同じ詰め表を使うミラーを書き、参照ミラー
    // ([`dot_mirror`] / [`mirror_block`]) と f32 のビットまで一致することを固定する。
    // GPU が無くても「詰め方が値を変えていない」ことがここで落ちる。
    // -----------------------------------------------------------------------

    /// テスト用の f32 列 ([-0.5, 0.5) の一様)。NaN / inf を作らない。
    fn xs(seed: u64, k: usize) -> Vec<f32> {
        let mut b = vec![0u8; k * 4];
        fill(seed, &mut b);
        b.chunks_exact(4)
            .map(|c| {
                let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (u >> 8) as f32 / 16_777_216.0 - 0.5
            })
            .collect()
    }

    /// LUT 版カーネルと同じ索引 + 詰め表で 1 ブロックを `out_block` へ書く。
    ///
    /// `ks32` は ksigns の u32 語 (32 本)、`g16` は IQ3_S 格子の 4 bit 詰め (512 本)。
    /// 1 レーン = 8 要素の割り当てと積の順は [`mirror_block`] と同じ。
    fn mirror_block_lut(
        ty: GgmlType,
        blk: &[u8],
        lane: usize,
        out_block: &mut [f32],
        ks32: &[u32],
        g16: &[u16],
    ) -> Option<usize> {
        use crate::kquant_tables as t;
        match ty {
            GgmlType::IQ3Xxs => {
                let d = f16(blk, 0);
                let ib32 = lane >> 2;
                let l4 = lane & 3;
                let aux = u32::from_le_bytes([
                    blk[66 + ib32 * 4],
                    blk[67 + ib32 * 4],
                    blk[68 + ib32 * 4],
                    blk[69 + ib32 * 4],
                ]);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                // `__shfl_sync(my, idx >> 2)`: 語 (idx >> 2) はレーン (idx >> 2) が持つ。
                let sidx = ((aux >> (7 * l4)) & 127) as usize;
                let word = ks32[sidx >> 2];
                let signs = ((word >> (8 * (sidx & 3))) & 0xff) as u8;
                let g1 = t::IQ3XXS_GRID[blk[2 + ib32 * 8 + 2 * l4] as usize].to_le_bytes();
                let g2 = t::IQ3XXS_GRID[blk[2 + ib32 * 8 + 2 * l4 + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s0 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    let s1 = if signs & (1 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out_block[lane * LANE_ELEMS + j] = db * g1[j] as f32 * s0;
                    out_block[lane * LANE_ELEMS + 4 + j] = db * g2[j] as f32 * s1;
                }
                Some(256)
            }
            GgmlType::IQ3S => {
                let d = f16(blk, 0);
                let g = lane >> 2;
                let l4 = lane & 3;
                let sc = blk[106 + (g >> 1)];
                let nib = if g & 1 != 0 { sc >> 4 } else { sc & 0x0f };
                let db = d * (1.0 + 2.0 * nib as f32);
                let qh = blk[66 + g] as u32;
                let idx1 = blk[2 + g * 8 + 2 * l4] as usize
                    | (((qh << (8 - 2 * l4)) & 256) as usize);
                let idx2 = blk[2 + g * 8 + 2 * l4 + 1] as usize
                    | (((qh << (7 - 2 * l4)) & 256) as usize);
                let signs = blk[74 + g * 4 + l4];
                let p1 = g16[idx1];
                let p2 = g16[idx2];
                for j in 0..4 {
                    let v1 = ((p1 >> (4 * j)) & 0xf) as f32;
                    let v2 = ((p2 >> (4 * j)) & 0xf) as f32;
                    let s0 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    let s1 = if signs & (1 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out_block[lane * LANE_ELEMS + j] = db * v1 * s0;
                    out_block[lane * LANE_ELEMS + 4 + j] = db * v2 * s1;
                }
                Some(256)
            }
            _ => None,
        }
    }

    /// [`dot_mirror`] と同じ累積順で、LUT 版の詰め表から 1 行の内積を取る。
    fn dot_mirror_lut(
        ty: GgmlType,
        row: &[u8],
        k: usize,
        x: &[f32],
        ks32: &[u32],
        g16: &[u16],
    ) -> Option<f32> {
        let bs = mirror_block_size(ty)?;
        if x.len() != k || k % bs != 0 {
            return None;
        }
        let nb = k / bs;
        let mut lane_acc = [0.0f32; 32];
        let mut block = vec![0.0f32; bs];
        for b in 0..nb {
            let bytes = &row[b * ty.type_size()..(b + 1) * ty.type_size()];
            let xb = &x[b * bs..(b + 1) * bs];
            for lane in 0..32 {
                mirror_block_lut(ty, bytes, lane, &mut block, ks32, g16).expect("mirror");
                for j in 0..8 {
                    lane_acc[lane] += block[lane * 8 + j] * xb[lane * 8 + j];
                }
            }
        }
        let mut a = lane_acc;
        let mut off = 16;
        while off > 0 {
            for l in 0..off {
                a[l] += a[l + off];
            }
            off >>= 1;
        }
        Some(a[0])
    }

    /// 詰め表 (`.h` の `dno_iq3s_grid16` / `dno_ksigns_iq2xs32`) が元の表と同じ値を
    /// 与えること。4 bit 詰めが成り立つ前提 (下位 4 バイトが 0..15) もここで見る。
    #[test]
    fn lut_packed_tables_match_originals() {
        use crate::kquant_tables as t;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let h = std::fs::read_to_string(dir.join("kernels_exp_iq_tables.h"))
            .expect(".h が読めない");
        let g16 = header_values(&h, "dno_iq3s_grid16");
        assert_eq!(g16.len(), 512, "IQ3_S の 4 bit 詰め表の本数");
        for i in 0..512 {
            let full = t::IQ3S_GRID[i].to_le_bytes();
            for j in 0..4 {
                assert!(
                    full[j] < 16,
                    "iq3s: entry {i} byte {j} が 4 bit に収まらない ({})",
                    full[j]
                );
                let got = (g16[i] >> (4 * j)) & 0xf;
                assert_eq!(got, full[j] as u64, "iq3s: entry {i} nibble {j}");
            }
        }
        let ks32 = header_values(&h, "dno_ksigns_iq2xs32");
        assert_eq!(ks32.len(), 32, "ksigns の u32 語の本数");
        for i in 0..32 {
            let mut want = 0u64;
            for j in 0..4 {
                want |= (t::KSIGNS_IQ2XS[i * 4 + j] as u64) << (8 * j);
            }
            assert_eq!(ks32[i], want, "ksigns の語 {i}");
        }
        // IQ3_XXS の格子の値は {4,12,20,28,36,44,52,62} の 8 種だけ (監査の前提)。
        let mut seen = [false; 256];
        for &v in t::IQ3XXS_GRID.iter() {
            for j in 0..4 {
                seen[((v >> (8 * j)) & 0xff) as usize] = true;
            }
        }
        let used: Vec<usize> = (0..256).filter(|&i| seen[i]).collect();
        assert_eq!(used, vec![4, 12, 20, 28, 36, 44, 52, 62], "iq3xxs の格子の値");
    }

    /// ミラー全体のビット一致: 参照 (v2 / v3 と同じ表) と LUT 版 (詰め表) が
    /// 同じ行で同じ f32 を返すこと。行の長さを 2 通り振る。
    #[test]
    fn lut_row_mirror_is_bit_identical() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let h = std::fs::read_to_string(dir.join("kernels_exp_iq_tables.h"))
            .expect(".h が読めない");
        let ks32: Vec<u32> = header_values(&h, "dno_ksigns_iq2xs32")
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let g16: Vec<u16> = header_values(&h, "dno_iq3s_grid16")
            .into_iter()
            .map(|v| v as u16)
            .collect();
        assert_eq!((ks32.len(), g16.len()), (32, 512));
        for (ty, k) in [
            (GgmlType::IQ3Xxs, 512usize),
            (GgmlType::IQ3Xxs, 2560),
            (GgmlType::IQ3S, 768),
            (GgmlType::IQ3S, 2560),
        ] {
            let ts = ty.type_size();
            let nb = k / 256;
            for seed in [0x1u64, 0x51ed, 0xbeef, 0x9e37] {
                let mut row = vec![0u8; nb * ts];
                fill(seed, &mut row);
                // f16 のスケールの指数部を抑える (inf / NaN を作らない)。
                for b in 0..nb {
                    row[b * ts + 1] &= 0x3b;
                }
                let x = xs(seed ^ 0x5a5a, k);
                let r = dot_mirror(ty, &row, k, &x).expect("参照ミラー");
                let l = dot_mirror_lut(ty, &row, k, &x, &ks32, &g16).expect("LUT ミラー");
                assert!(r.is_finite() && r != 0.0, "{ty:?} k={k}: 参照が 0 / 非有限");
                assert_eq!(
                    r.to_bits(),
                    l.to_bits(),
                    "{ty:?} k={k} seed={seed:#x}: 参照 {r} vs LUT {l}"
                );
            }
        }
    }


    /// LUT ミラーが**本当に詰め表を読んでいる**ことの裏取り。
    ///
    /// 索引を 0 に固定したブロックを手で作り、(1) 詰め表そのままで参照と一致、
    /// (2) 詰め表の 1 本を壊すと一致しなくなる、の 2 点を見る。緑 (一致) だけでは
    /// 「LUT 経路を通っていない」を見抜けないため。
    #[test]
    fn lut_mirror_reads_the_packed_tables() {
        // IQ3_XXS: d = f16(0x3c00) = 1.0、qs の索引と aux (符号索引 0) は 0。
        let mut xx = vec![0u8; 98];
        xx[0] = 0x00;
        xx[1] = 0x3c;
        let x = vec![1.0f32; 256];
        let base = vec![0u32; 32];
        let mut ks32 = base.clone();
        for i in 0..32 {
            ks32[i] = crate::kquant::ksigns_iq2xs()[i * 4..i * 4 + 4]
                .iter()
                .enumerate()
                .fold(0u32, |w, (j, &b)| w | ((b as u32) << (8 * j)));
        }
        let g16: Vec<u16> = (0..512)
        .map(|i| {
            let b = crate::kquant_tables::IQ3S_GRID[i].to_le_bytes();
            (b[0] as u16) | ((b[1] as u16) << 4) | ((b[2] as u16) << 8) | ((b[3] as u16) << 12)
        })
        .collect();
        let r = dot_mirror(GgmlType::IQ3Xxs, &xx, 256, &x).expect("参照ミラー");
        let l = dot_mirror_lut(GgmlType::IQ3Xxs, &xx, 256, &x, &ks32, &g16).expect("LUT");
        assert_eq!(r.to_bits(), l.to_bits(), "IQ3_XXS: 詰め表そのままで不一致");
        // 符号語 0 を壊すと (符号索引 0 を使っているので) 値が変わる。
        let mut bad = ks32.clone();
        bad[0] ^= 0x0000_ffff;
        let l2 = dot_mirror_lut(GgmlType::IQ3Xxs, &xx, 256, &x, &bad, &g16).expect("LUT");
        assert_ne!(l.to_bits(), l2.to_bits(), "IQ3_XXS: ksigns32 を読んでいない");

        // IQ3_S: d = 1.0、qs の索引と qh と scales は 0 (格子 0 と 1 を引く)。
        let mut s3 = vec![0u8; 110];
        s3[0] = 0x00;
        s3[1] = 0x3c;
        let r3 = dot_mirror(GgmlType::IQ3S, &s3, 256, &x).expect("参照ミラー");
        let l3 = dot_mirror_lut(GgmlType::IQ3S, &s3, 256, &x, &ks32, &g16).expect("LUT");
        assert_eq!(r3.to_bits(), l3.to_bits(), "IQ3_S: 詰め表そのままで不一致");
        // 格子 0 の下位ニブルを壊すと値が変わる。
        let mut bad16 = g16.clone();
        bad16[0] ^= 0x0001;
        let l4 = dot_mirror_lut(GgmlType::IQ3S, &s3, 256, &x, &ks32, &bad16).expect("LUT");
        assert_ne!(l3.to_bits(), l4.to_bits(), "IQ3_S: grid16 を読んでいない");
    }


    /// task 3720 / 3800: `DENNO_DEC_FUSE_MOE` は 0 / 1 / 2 の段階。**既定 1**
    /// (task 3800 で on)。明示的な偽値だけが 0 にし、知らない値は既定のまま。
    #[test]
    fn fuse_moe_gate_values() {
        use super::fuse_moe_mode_from_value as f;
        assert_eq!(f(None), 1, "未設定は既定 (融合 1)");
        assert_eq!(f(Some("")), 1);
        assert_eq!(f(Some("0")), 0);
        assert_eq!(f(Some("off")), 0);
        assert_eq!(f(Some("no")), 0);
        assert_eq!(f(Some("false")), 0);
        assert_eq!(f(Some("1")), 1);
        assert_eq!(f(Some(" on ")), 1);
        assert_eq!(f(Some("true")), 1);
        assert_eq!(f(Some("yes")), 1);
        assert_eq!(f(Some("2")), 2);
        assert_eq!(f(Some("3")), 1, "知らない値は既定 (1) のまま");
        assert_eq!(f(Some("on2")), 1);
        // 真偽版も既定 on。
        assert!(super::fuse_moe_from_value(None));
        assert!(!super::fuse_moe_from_value(Some("off")));
        assert!(super::fuse_moe_from_value(Some("2")));
    }

    /// task 3720: 融合カーネルのエントリ名は 6 スロットぶんあり、gu と dc で
    /// 接尾辞だけが違う (取り違えの防止)。
    #[test]
    fn fuse_kernel_names_cover_all_slots() {
        for i in 0..SLOTS {
            let g = super::fuse_gu_kernel_name(i).expect("gu");
            let d = super::fuse_dc_kernel_name(i).expect("dc");
            assert!(g.starts_with("dno_moe_fuse_gu_"), "{g}");
            assert!(d.starts_with("dno_moe_fuse_dc_"), "{d}");
            assert_eq!(g.replace("_gu_", "_dc_"), d, "接尾辞だけが違う");
        }
        assert!(super::fuse_gu_kernel_name(SLOTS).is_none());
        assert!(super::fuse_dc_kernel_name(SLOTS).is_none());
    }

    /// task 940: ゲート `DENNO_CUDA_IQ3_LUT_OPT` は既定 off。明示的な真値だけ on。
    #[test]
    fn lut_gate_defaults_off() {
        assert!(!iq_lut_from_value(None));
        assert!(!iq_lut_from_value(Some("")));
        assert!(!iq_lut_from_value(Some("0")));
        assert!(!iq_lut_from_value(Some("off")));
        assert!(!iq_lut_from_value(Some("false")));
        assert!(iq_lut_from_value(Some("yes")));
        assert!(iq_lut_from_value(Some("1")));
        assert!(iq_lut_from_value(Some(" on ")));
        assert!(iq_lut_from_value(Some("true")));
        // 差し替えるスロットと PTX の名前 (取り違え防止)。
        assert_eq!(IQ_LUT_SLOTS, [1, 2]);
        assert_eq!(kernel_name(IQ_LUT_SLOTS[0]), Some("dno_exp_gemv_iq3xxs"));
        assert_eq!(kernel_name(IQ_LUT_SLOTS[1]), Some("dno_exp_gemv_iq3s"));
        assert_eq!(IQ_LUT_SUFFIX, "_lut");
        assert_eq!(EXPERT_IQ_LUT_ENV, "DENNO_CUDA_IQ3_LUT_OPT");
    }

    /// task 3645: ゲート `DENNO_DEC_EXP_IQ_LD2` は**既定 on** (lab t3645c/t3645e)。
    /// 明示的な偽値だけが切る。
    #[test]
    fn ld2_gate_defaults_on() {
        assert!(iq_ld2_from_value(None));
        assert!(iq_ld2_from_value(Some("")));
        assert!(iq_ld2_from_value(Some("1")));
        assert!(iq_ld2_from_value(Some(" on ")));
        assert!(iq_ld2_from_value(Some("true")));
        assert!(!iq_ld2_from_value(Some("0")));
        assert!(!iq_ld2_from_value(Some("off")));
        assert!(!iq_ld2_from_value(Some("false")));
        assert!(!iq_ld2_from_value(Some("no")));
        assert_eq!(EXPERT_IQ_LD2_ENV, "DENNO_DEC_EXP_IQ_LD2");
        // v2 と同じ名前で 6 スロット全部を差し替える (接尾辞なし)。
        assert_eq!(IQ_LD2_SUFFIX, "");
        for i in 0..SLOTS {
            assert!(kernel_name(i).is_some(), "slot {i}");
        }
    }

    /// task 4080: `DENNO_DEC_EXP_DN2` は lab t4080b で採否 yes = **既定 on**
    /// (明示的な偽値だけが切る)。`DENNO_DEC_EXP_SUM4` は中立だったので既定 off。
    #[test]
    fn dn2_defaults_on_and_sum4_defaults_off() {
        assert!(exp_dn2_from_value(None));
        assert!(exp_dn2_from_value(Some("")));
        assert!(exp_dn2_from_value(Some("1")));
        assert!(exp_dn2_from_value(Some(" on ")));
        assert!(!exp_dn2_from_value(Some("0")));
        assert!(!exp_dn2_from_value(Some("off")));
        assert!(!exp_dn2_from_value(Some("false")));
        assert!(!exp_dn2_from_value(Some("no")));
        for f in [exp_sum4_from_value] {
            assert!(!f(None));
            assert!(!f(Some("")));
            assert!(!f(Some("0")));
            assert!(!f(Some("off")));
            assert!(!f(Some("false")));
            assert!(!f(Some("no")));
            assert!(f(Some("1")));
            assert!(f(Some(" on ")));
            assert!(f(Some("true")));
            assert!(f(Some("yes")));
        }
        assert_eq!(EXPERT_DN2_ENV, "DENNO_DEC_EXP_DN2");
        assert_eq!(EXPERT_SUM4_ENV, "DENNO_DEC_EXP_SUM4");
    }

    /// task 4080: 2 行 / warp 版の起動形と形の門番。
    #[test]
    fn dn2_launch_covers_rows_and_guards_shape() {
        // 実形 (down: k=640 / n_out=2,560 / nseg=10) と gate/up (k=2,560 / n_out=640)。
        let p = dn2_launch(10, 2560).expect("down");
        assert_eq!(p.grid, (320, 10, 1));
        assert_eq!(p.block, (128, 1, 1));
        let p = dn2_launch(8, 640).expect("gate/up");
        assert_eq!(p.grid, (80, 8, 1));
        // 1 ブロック 8 行 x 4 warp なので、行数は 8 の倍数だけ。
        assert!(dn2_launch(1, 12).is_none());
        assert!(dn2_launch(0, 8).is_none());
        assert!(dn2_shape_ok(640, 2560));
        assert!(dn2_shape_ok(2560, 640));
        assert!(!dn2_shape_ok(96, 2560), "k が 128 の倍数でない");
        assert!(!dn2_shape_ok(640, 100), "n_out が 8 の倍数でない");
    }

    /// task 5141: 1 wave 版のゲート解釈 (0 = off / 1 = wave1 / 2 = wave1s)。
    #[test]
    fn wave1_from_value_is_staged() {
        // 既定 on (lab t5141b)。明示的な偽値だけが x2 に戻す。
        assert_eq!(exp_dn2_wave1_from_value(None), 1);
        assert_eq!(exp_dn2_wave1_from_value(Some("")), 1);
        assert_eq!(exp_dn2_wave1_from_value(Some("1")), 1);
        assert_eq!(exp_dn2_wave1_from_value(Some(" on ")), 1);
        assert_eq!(exp_dn2_wave1_from_value(Some("なにか")), 1);
        assert_eq!(exp_dn2_wave1_from_value(Some("0")), 0);
        assert_eq!(exp_dn2_wave1_from_value(Some("off")), 0);
        assert_eq!(exp_dn2_wave1_from_value(Some("false")), 0);
        assert_eq!(exp_dn2_wave1_from_value(Some("no")), 0);
        assert_eq!(exp_dn2_wave1_from_value(Some("2")), 2);
        assert!(!exp_dn2_wave1_enabled_from_value(Some("0")));
        assert!(exp_dn2_wave1_enabled_from_value(None));
        assert!(exp_dn2_wave1_enabled_from_value(Some("2")));
    }

    /// task 5141: 起動形 (実形 k=640 / n_out=2,560 / row_bytes=360)。x2 の
    /// 1,920 ブロック (ncu: 1.13 wave) に対して 960 ブロック = 1 wave に収まる。
    #[test]
    fn wave1_launch_fits_one_wave() {
        let (p, smem) = wave1_launch(6, 2560, 360).expect("実形");
        assert_eq!(p.grid, (160, 6, 1));
        assert_eq!(p.block, (128, 1, 1));
        assert_eq!(smem, 16 * 360);
        let x2 = dn2_launch(6, 2560).expect("x2");
        assert_eq!(x2.grid, (320, 6, 1));
        let b1 = p.grid.0 as usize * p.grid.1 as usize;
        let b2 = x2.grid.0 as usize * x2.grid.1 as usize;
        assert_eq!((b1, b2), (960, 1920));
        // 170 SM x 12 ブロック (128 スレッド / 40 regs 相当) に収まる。
        assert!(b1 <= 170 * 12, "1 wave に収まらない: {b1}");
        // nseg=8 でも 1 wave。
        let (p8, _) = wave1_launch(8, 2560, 360).expect("nseg=8");
        assert!(p8.grid.0 as usize * p8.grid.1 as usize <= 170 * 12);
        // 形の門番: 16 行 / ブロックなので n_out は 16 の倍数、k は 128 の倍数。
        assert!(wave1_shape_ok(640, 2560, 360));
        assert!(!wave1_shape_ok(96, 2560, 360));
        assert!(!wave1_shape_ok(640, 2552, 360));
        assert!(wave1_launch(1, 12, 360).is_none());
        // shared 版の 48 KiB 上限 (16 * row_bytes)。
        assert!(!wave1_shape_ok(640, 2560, 4000));
    }

    /// task 5141: 16 行 / ブロック x 4 行 / warp が全行をちょうど 1 回覆う。
    #[test]
    fn wave1_row_cover_is_a_permutation() {
        const ROWS_PER_WARP: usize = 4;
        const WARPS: usize = 4;
        const ROWS: usize = ROWS_PER_WARP * WARPS;
        let n_out = 2560;
        let mut seen = vec![0u32; n_out];
        for bx in 0..n_out / ROWS {
            for w in 0..WARPS {
                let r0 = bx * ROWS + w * ROWS_PER_WARP;
                for r in 0..ROWS_PER_WARP {
                    seen[r0 + r] += 1;
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "行の覆いが 1 回ずつでない");
    }

    /// task 4080: レーン割り当てが (ブロック, 要素) をちょうど 1 回ずつ覆う。
    /// カーネルは 8 レーン / 32 要素ブロック、1 レーン 4 要素、1 周で 4 ブロック。
    #[test]
    fn dn2_lane_mapping_is_a_permutation() {
        const NB: usize = 20; // k=640 のブロック数
        let mut seen = vec![0u32; NB * 32];
        let npass = NB / 4;
        for p in 0..npass {
            for lane in 0..32usize {
                let g = lane & 7;
                let bi = lane >> 3;
                let blk = p * 4 + bi;
                for j in 0..4 {
                    seen[blk * 32 + g * 4 + j] += 1;
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "覆い方が 1 回ずつでない");
        assert_eq!(seen.len(), 640);
    }

    /// task 3645: コミット済みの LD2 版 PTX (あれば) が 8 引数で、`.cu` と同じ
    /// エントリ名を 7 本 (6 スロット + silu) 持つこと。無いツリーでは何も言わない。
    #[test]
    fn ld2_committed_ptx_has_expected_params() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_exp_iq_ld2.ptx")) else {
            return;
        };
        for i in 0..SLOTS {
            let name = kernel_name(i).expect("slot");
            let head = format!(".visible .entry {name}(");
            let at = ptx.find(&head).unwrap_or_else(|| panic!("{name} が PTX に無い"));
            let rest = &ptx[at + head.len()..];
            let end = rest.find(')').unwrap_or(rest.len());
            assert_eq!(rest[..end].matches(".param").count(), 8, "{name} の引数の数");
        }
        assert!(
            ptx.contains(".visible .entry dno_exp_silu_mul("),
            "silu が PTX に無い"
        );
    }

    /// task 940: コミット済みの LUT 版 PTX (あれば) が 8 引数で、`.cu` と同じ
    /// エントリ名を持つこと。PTX が無いツリーでは何も言わない (fail closed)。
    #[test]
    fn lut_committed_ptx_has_expected_params() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_exp_iq_lut.ptx")) else {
            return;
        };
        let count = |name: &str| -> Option<usize> {
            let head = format!(".visible .entry {name}(");
            let i = ptx.find(&head)?;
            let rest = &ptx[i + head.len()..];
            let end = rest.find(')').unwrap_or(rest.len());
            Some(rest[..end].matches(".param").count())
        };
        for i in IQ_LUT_SLOTS {
            let name = format!("{}{}", kernel_name(i).expect("slot"), IQ_LUT_SUFFIX);
            assert_eq!(count(&name), Some(8), "{name} の引数の数が .cu と違う");
        }
    }

}
