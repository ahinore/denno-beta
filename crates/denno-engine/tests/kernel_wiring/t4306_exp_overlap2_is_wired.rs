use crate::*;

/// task 4306: `DENNO_PF_EXP_OVERLAP2` の配線。
///
/// 層 L の 1 チャンク目の routing で選ばれた expert を、残りチャンクの
/// ssm / full / mix の GPU 計算の裏で arena へ前倒し転送し、expert 段では
/// 「常駐」として飛ばす (2 度上げない)。
///
/// 緑は発火の証拠ではないので、lab では `[pf-preup]` 行と `[exp-pf-stream]` の
/// `up_MB` の減少を読む。ここでは配線 (ゲート・呼び出し位置・本体・後始末) を固定する。
#[test]
fn t4306_exp_overlap2_is_wired() {
    const PREUP_SRC: &str = include_str!("../../src/cuda/pf_preup.rs");
    for k in [
        "pub const OVERLAP2_ENV: &str = \"DENNO_PF_EXP_OVERLAP2\"",
        "pub const OVERLAP2_MB_ENV: &str = \"DENNO_PF_EXP_OVERLAP2_MB\"",
        "pub const DEFAULT_OVERLAP2: bool = true",
        "pub fn overlap2_on(",
        "pub(crate) fn pf_preup_submit(",
        "pub(crate) fn pf_preup_ready(",
        "pub(crate) fn pf_preup_lookup(",
        "pub(crate) fn pf_preup_release(",
    ] {
        assert!(PREUP_SRC.contains(k), "pf_preup に {k} が無い");
    }
    // 層優先のループ: 1 チャンク目、early route のあと。
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    let er = lm
        .find("pf_early_route_prefetch(")
        .expect("early route の呼び出しが無い");
    let pre = lm
        .find("pf_preup_layer(")
        .expect("層優先のループに pf_preup_layer が無い");
    assert!(er < pre, "前倒しが early route より前にある");
    // 本体: ゲート → 窓 → 実 routing → 提出。
    let f = fn_body(qwen4exp_src(), "fn pf_preup_layer(");
    for k in [
        "crate::cuda::overlap2_on()",
        "crate::model::exp_pf::early_route_window_ok(nt0, nt_all)",
        "crate::cuda::pf_router_dev_topk(",
        "crate::cuda::pf_preup_submit(lw.il, ne, &items)",
    ] {
        assert!(f.contains(k), "pf_preup_layer に {k} が無い");
    }
    let gate = f.find("overlap2_on()").expect("ゲートを読んでいない");
    let router = f.find("pf_router_dev_topk(").expect("router が無い");
    assert!(gate < router, "ゲートの判定が router より後ろにある");
    // expert 段: 完了を待ってから lookup で常駐扱いにする。
    let io = fn_body(qwen4exp_src(), "fn iq_pf_stream_layer(");
    let ready = io
        .find("crate::cuda::pf_preup_ready(lw.il)")
        .expect("pf_preup_ready が無い");
    let lookup = io
        .find("crate::cuda::pf_preup_lookup(lw.il, ei as u16)")
        .expect("pf_preup_lookup が無い");
    assert!(ready < lookup, "lookup が ready より前にある");
    // 後始末: リクエスト終端で arena を返す。
    let rel = fn_body(cuda_rs(), "pub fn pf_lm_release()");
    assert!(
        rel.contains("crate::cuda::pf_preup_release()"),
        "pf_lm_release が arena を返していない"
    );
}
