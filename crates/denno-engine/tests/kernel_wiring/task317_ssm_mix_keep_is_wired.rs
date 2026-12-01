use crate::*;

/// task 317: ssm 層の attn mix を D2H しない経路の配線。
///
/// - ゲート `DENNO_PF_MIXKEEP_SSM` (既定 off)
/// - `gdn_pf_chain` が「D2H していない」記録を見て `b.x` への H2D を飛ばす
/// - 連鎖に乗らなかった層は `forward_batch_flat` がホストへ埋め直す
///   (古いバイト列で計算しない)
/// - 層優先の経路も同じ判定を通る (task 317 まで D2H 固定だった)
#[test]
fn task317_ssm_mix_keep_is_wired() {
    assert!(
        cuda_rs().contains("pub(crate) fn pf_mix_keep_ssm_on()"),
        "ゲートの実体が無い"
    );
    assert!(
        cuda_rs().contains("DENNO_PF_MIXKEEP_SSM"),
        "env 名が無い"
    );
    // gdn_pf_chain: 記録があれば x を H2D しない。
    let chain = cuda_rs()
        .split("pub fn gdn_pf_chain(")
        .nth(1)
        .expect("gdn_pf_chain が無い");
    assert!(
        chain.contains("let xdev = if pf_mix_keep_ssm_on() {"),
        "gdn_pf_chain がゲートを見ていない"
    );
    assert!(
        chain.contains("pf_mixed_dev_in_ptr(flat.as_ptr(), nt, e)"),
        "gdn_pf_chain がデバイスの mixed を引いていない"
    );
    assert!(
        chain.contains("if xdev.is_none() {"),
        "gdn_pf_chain の x H2D が条件付きでない"
    );
    assert!(
        chain.contains("xdev.unwrap_or_else(|| b.buf(0))"),
        "gdn_pf_chain がデバイスの mixed を使っていない"
    );
    // 判定は層種別ごと (full = MIXKEEP、ssm = MIXKEEP_SSM)。
    assert!(
        qwen4exp_src().contains("crate::cuda::pf_mix_keep_ssm_on() && pf_gdn_chain_on()"),
        "ssm 層の keep 判定が無い (連鎖が off の環境で D2H を飛ばすと無駄)"
    );
    // 層優先の経路も keep を通る (D2H 固定のままなら発火しない)。
    let lm = qwen4exp_src()
        .split("fn forward_prefill_batch_resident_lm(")
        .nth(1)
        .expect("forward_prefill_batch_resident_lm が無い");
    assert!(
        lm.contains("if Self::pf_mix_keep_layer(flat_attn, nt, self.p.layer_kind(il).ok()) {"),
        "層優先の attn mix が keep を通っていない"
    );
    // 落ちたときの埋め直し (D2H) が host 経路の前に在る。
    assert!(
        QWEN4EXP_SSM_RS.contains("crate::cuda::pf_mixed_restore_host(h, nt, e)"),
        "連鎖に乗らなかったときの復元が無い"
    );
    let flat_fn = QWEN4EXP_SSM_RS
        .split("pub fn forward_batch_flat(")
        .nth(1)
        .expect("forward_batch_flat が無い");
    let chain_at = flat_fn.find("forward_batch_chain(flat, nt)").expect("連鎖の呼び出しが無い");
    let restore_at = flat_fn.find("pf_mixed_restore_host(h, nt, e)").expect("復元が無い");
    let host_qkv_at = flat_fn.find("gemv_batch_split(flat, nt").expect("host qkv が無い");
    assert!(
        chain_at < restore_at && restore_at < host_qkv_at,
        "復元が host 経路の後ろにある (古いバイト列で計算する)"
    );
}
