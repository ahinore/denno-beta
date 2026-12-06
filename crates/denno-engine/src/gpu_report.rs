//! GPU の計器の読み出し口。`cuda` feature の有無にかかわらず同じ名前で呼べる。
//!
//! `denno-cli` は `cuda` feature を持たない (feature は denno-engine 側にある) ので、
//! `crate::cuda` を直接呼ぶと CPU だけのビルドが通らない。ここを経由すれば、
//! CUDA 無しのビルドでは「何も積んでいない」(0 / `None`) が返る。

/// task 382: `DENNO_MIX_UPQ8` の融合版が発火した回数。
pub fn mix_upq8_hits() -> u64 {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_upq8_hits();
    #[cfg(not(feature = "cuda"))]
    0
}

/// task 382: [`mix_upq8_hits`] を 0 に戻す。
pub fn mix_upq8_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::mix_upq8_reset();
}

/// task 437: `DENNO_MIX_UPQ8=u4` 系 (1 対 = 4 レーンの up) が発火した回数。
pub fn mix_up4_hits() -> u64 {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_up4_hits();
    #[cfg(not(feature = "cuda"))]
    0
}

/// task 437: [`mix_up4_hits`] を 0 に戻す。
pub fn mix_up4_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::mix_up4_reset();
}

/// task 382: `DENNO_MIX_UPQ8=check` の比較結果 (積んでいるときだけ)。
pub fn mix_upq8_check_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_upq8_check_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 382: mix の鎖から H2D / D2H を消した回数 `(no_h2d, no_d2h)`。
pub fn mix_zc_hits() -> (u64, u64) {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_zc_hits();
    #[cfg(not(feature = "cuda"))]
    (0, 0)
}

/// task 1617: ゼロコピーの門番が損な形 (ホストの pinned を GPU の入力に
/// する経路) を落とした回数。0 でなければ `DENNO_MIX_ZC` の指定が
/// 危険な形に当たっていた (t1377a: gate/gdn 344 -> 9119 ms)。
pub fn mix_zc_guard_hits() -> u64 {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_zc_guard_hits();
    #[cfg(not(feature = "cuda"))]
    0
}

/// task 392: GDN の ba matvec を qkv GEMV と重ねた層数の行
/// (`DENNO_GDN_BA_PAR=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn gdn_ba_par_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::gdn_ba_par_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 392: [`gdn_ba_par_line`] の積算を 0 に戻す。
pub fn gdn_ba_par_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::gdn_ba_par_reset();
}

/// task 392: GDN の入力 `cur` の H2D を mix の device 出力で置き換えた層数の行
/// (`DENNO_GDN_X_MIX=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn gdn_x_mix_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::gdn_x_mix_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 392: [`gdn_x_mix_line`] の積算を 0 に戻す。
pub fn gdn_x_mix_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::gdn_x_mix_reset();
}

/// task 860: Q/K 正規化 + RoPE + KV 行追記を 1 起動に畳んだ層数
/// (`DENNO_CUDA_FUSED_QKV_POST=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn fused_qkv_post_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::fused_qkv_post_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 860: [`fused_qkv_post_line`] の積算を 0 に戻す。
pub fn fused_qkv_post_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::fused_qkv_post_reset();
}

/// task 464: mix の鎖の待ちを後ろ倒しにした層数の行
/// (`DENNO_MIX_NOWAIT=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn mix_nowait_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_nowait_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 464: [`mix_nowait_line`] の積算を 0 に戻す。
pub fn mix_nowait_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::mix_nowait_reset();
}

/// task 468: full 層の attn mix も defer した層数の行
/// (`DENNO_MIX_NOWAIT=full` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn mix_nowait_full_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::mix_nowait_full_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 468: [`mix_nowait_full_line`] の積算を 0 に戻す。
pub fn mix_nowait_full_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::mix_nowait_full_reset();
}

/// task 382: [`mix_zc_hits`] を 0 に戻す。
pub fn mix_zc_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::mix_zc_reset();
}

/// decode の同期ストリームの集計行 (積んでいるときだけ)。
pub fn dec_sync_stream_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_sync_stream_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_sync_stream_line`] の集計を 0 に戻す。
pub fn dec_sync_stream_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_sync_stream_reset();
}

/// task 4450: `DENNO_DEC_NOSYNC_MIX` の発火行 (on で 1 回でも通ったときだけ)。
pub fn dec_nosync_mix_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_nosync_mix_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 4460: `DENNO_DEC_MIX_OPT3` の発火行 (on で 1 回でも通ったときだけ)。
pub fn dec_mix_opt3_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_mix_opt3_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_mix_opt3_line`] の積算を 0 に戻す。
pub fn dec_mix_opt3_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::mix_sk_p_reset();
}

/// task 4455: decode のルータ選択をデバイスで回した回数の行
/// (`DENNO_DEC_MOE_DEVCHAIN=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn dec_moe_devchain_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_moe_devchain_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_moe_devchain_line`] の積算を 0 に戻す。
pub fn dec_moe_devchain_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_moe_devchain_reset();
}

/// task 4475: defer した mix 鎖の drain 待ちを省いた回数の行
/// (`DENNO_DEC_MIX_NOSYNC2=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn dec_mix_nosync2_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_mix_nosync2_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_mix_nosync2_line`] の積算を 0 に戻す。
pub fn dec_mix_nosync2_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_mix_nosync2_reset();
}

/// task 4475: 起動 1 行 (lab の COND が env を届けたかを確かめる)。
///
/// 例: `[flash] dec-mix-nosync2: off (DENNO_DEC_MIX_NOSYNC2)`。
pub fn dec_mix_nosync2_boot_line() -> String {
    #[cfg(feature = "cuda")]
    {
        let on = crate::cuda::dec_mix_nosync2_enabled();
        return format!(
            "[flash] dec-mix-nosync2: {} (DENNO_DEC_MIX_NOSYNC2)",
            if on { "on" } else { "off" }
        );
    }
    #[cfg(not(feature = "cuda"))]
    "[flash] dec-mix-nosync2: off (cuda feature 無し)".to_string()
}

/// task 4500: mix の待ちの API を減らした回数の行
/// (`DENNO_DEC_MIX_HOST_OPT=1` のときだけ 1 行 = 分岐が発火した証拠)。
pub fn dec_mix_host_opt_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_mix_host_opt_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_mix_host_opt_line`] の積算を 0 に戻す。
pub fn dec_mix_host_opt_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_mix_host_opt_reset();
}

/// task 4500: 起動 1 行 (lab の COND が env を届けたかを確かめる)。
///
/// 例: `[flash] dec-mix-host-opt: off (DENNO_DEC_MIX_HOST_OPT)`。
pub fn dec_mix_host_opt_boot_line() -> String {
    #[cfg(feature = "cuda")]
    {
        let on = crate::cuda::dec_mix_host_opt_on();
        return format!(
            "[flash] dec-mix-host-opt: {} (DENNO_DEC_MIX_HOST_OPT)",
            if on { "on" } else { "off" }
        );
    }
    #[cfg(not(feature = "cuda"))]
    "[flash] dec-mix-host-opt: off (cuda feature 無し)".to_string()
}

/// task 4450: decode の同期・ブロッキングコピーのサイト別台帳
/// (`DENNO_DEC_SYNC_AUDIT=1` のときだけ 1 行)。
pub fn dec_sync_audit_line() -> Option<String> {
    crate::model::dec_sync_audit::stats_line()
}

/// task 4480: 層ごとの待ちを 1 発に畳んだ回数 (`DENNO_DEC_DEFWAIT_CUT=1` のときだけ)。
pub fn dec_defwait_line() -> Option<String> {
    crate::model::dec_defwait::stats_line()
}

/// [`dec_defwait_line`] の積算を 0 に戻す。
pub fn dec_defwait_reset() {
    crate::model::dec_defwait::reset();
}

/// task 4480: 起動 1 行 (lab の COND が env を届けたかを確かめる)。
pub fn dec_defwait_boot_line() -> String {
    crate::model::dec_defwait::boot_line_with(crate::model::dec_defwait::enabled())
}

/// [`dec_sync_audit_line`] の積算を 0 に戻す。
pub fn dec_sync_audit_reset() {
    crate::model::dec_sync_audit::reset();
}

/// task 4272: ssm 層の CUDA Graph の捕獲/再生の行
/// (`DENNO_DEC_SSM_GRAPH=1` のときだけ。1 回も通らなければ `None`)。
pub fn dec_ssm_graph_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_graph::stats_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_ssm_graph_line`] の積算を 0 に戻す。
pub fn dec_ssm_graph_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_graph::stats_reset();
}

/// task 4385: full attention 層の CUDA Graph の捕獲/再生の行
/// (`DENNO_DEC_FULL_GRAPH=1` のときだけ。1 回も通らなければ `None`)。
pub fn dec_full_graph_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_full_graph::stats_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_full_graph_line`] の積算を 0 に戻す。
pub fn dec_full_graph_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_full_graph::stats_reset();
}

/// task 4430: mix 鎖の CUDA Graph の捕獲/再生の行
/// (`DENNO_DEC_LAYER_GRAPH=1` のときだけ。1 回も通らなければ `None`)。
pub fn dec_layer_graph_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::dec_layer_graph::stats_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`dec_layer_graph_line`] の積算を 0 に戻す。
pub fn dec_layer_graph_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::dec_layer_graph::stats_reset();
}

/// prefill の pinned 転送の集計行 (積んでいるときだけ)。
pub fn pf_pin_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::pf_pin_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// [`pf_pin_line`] の集計を 0 に戻す。
pub fn pf_pin_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::pf_pin_reset();
}

/// task 448: decode の flash decoding の実装選択 (起動時に 1 行)。
/// lab の COND で env が届いたか、測ったバイナリが新しいかをログで判別する。
pub fn attn_fdec_boot_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return Some(crate::cuda::attn_fdec_boot_line());
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 576: shared expert の gate+up+silu 融合 (`DENNO_DEC_SH_GU`) の診断行。
/// ゲート off なら `None`。cuda 無しのビルドでは常に `None`。
pub fn sh_gu_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::sh_gu_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 4177: shared expert の 1 warp = 1 行版 (`DENNO_DEC_SH2`) の診断行。
/// ゲート off なら `None`。cuda 無しのビルドでは常に `None`。
pub fn sh2_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::sh2_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 4080: down 側 (IQ4_NL) の 2 行 / warp 版 (`DENNO_DEC_EXP_DN2`) の診断行。
/// ゲート off なら `None`。cuda 無しのビルドでは常に `None`。
pub fn exp_dn2_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::exp_dn2_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 1377: PDL (`DENNO_CUDA_PDL`) の集計行。
/// ゲート off / 1 回も判定していなければ `None`。cuda 無しでは常に `None`。
pub fn cuda_pdl_line() -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::cuda::pdl::stats_line();
    #[cfg(not(feature = "cuda"))]
    None
}

/// task 1377: [`cuda_pdl_line`] の積算を 0 に戻す。
pub fn cuda_pdl_reset() {
    #[cfg(feature = "cuda")]
    crate::cuda::pdl::reset();
}

/// task 1377: decode 1 トークンの鎖のガード。cuda 無しのビルドでは何もしない。
///
/// `forward_token_at` が `nt == 1` で開く。この窓の中の **null ストリーム** の
/// 発行にだけ `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` が付く
/// (`DENNO_CUDA_PDL=1` かつ SM 90+ のとき)。drop で深さが戻る。
pub struct CudaPdlWindow {
    #[cfg(feature = "cuda")]
    _w: Option<crate::cuda::pdl::DecodeWindow>,
}

/// task 1377: decode の窓を開く (cuda 無しのビルドでは空のガード)。
pub fn cuda_pdl_window(on: bool) -> CudaPdlWindow {
    #[cfg(feature = "cuda")]
    return CudaPdlWindow {
        _w: Some(crate::cuda::pdl::decode_window(on)),
    };
    #[cfg(not(feature = "cuda"))]
    {
        let _ = on;
        CudaPdlWindow {}
    }
}
