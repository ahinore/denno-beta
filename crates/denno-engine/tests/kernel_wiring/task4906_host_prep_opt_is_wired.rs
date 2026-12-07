use crate::*;

/// task 4906: `DENNO_PF_HOST_PREP_OPT` の配線。
///
/// 層優先 prefill の 1 チャンク目は、`pf_early_route_prefetch` と
/// `pf_preup_layer` (task 4306) が**同じ入力** (`pf_lm_mixed_ptr(0)`) で
/// `pf_router_dev_topk` を 2 回解いていた (`sub other pf_er` 14k 102.2 ms)。
/// ゲートが on のときは 1 回目の `sel32` を層で使い回す。
///
/// 緑は発火の証拠ではないので、lab では `DENNO_PF_LM_DBG=1` の
/// `[pf-lm-dbg] ... router_reuse=<回>` を読む。ここでは配線だけを固定する。
#[test]
fn t4906_host_prep_opt_is_wired() {
    const EXP_PF_SRC: &str = include_str!("../../src/model/exp_pf.rs");
    for k in [
        "pub const HOST_PREP_OPT_ENV: &str = \"DENNO_PF_HOST_PREP_OPT\"",
        "pub fn host_prep_opt(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 既定は on (lab t4906b で採った。台帳の走査が読む 1 行のリテラル)。
    assert!(
        EXP_PF_SRC.contains("std::env::var(\"DENNO_PF_HOST_PREP_OPT\").ok().as_deref(), true)"),
        "host_prep_opt の既定がリテラルで読めない"
    );
    assert_eq!(
        denno_engine::gate_audit::KNOWN_ENV_DEFAULTS
            .iter()
            .find(|(k, _)| *k == "DENNO_PF_HOST_PREP_OPT")
            .map(|(_, v)| *v),
        Some("on"),
        "既定台帳が on でない"
    );

    // 1 回目 (先読み) が top-k を置く。
    let er = fn_body(qwen4exp_src(), "fn pf_early_route_prefetch(");
    let router = er
        .find("crate::cuda::pf_router_dev_topk(")
        .expect("pf_early_route_prefetch に router が無い");
    let store = er
        .find("pf_router_topk_store(lw.il, nt0, k, ne, &sel32)")
        .expect("top-k を置いていない");
    assert!(router < store, "置くのが router より前にある");

    // 2 回目 (前倒し転送) が使い回す。router の呼び出しは残す (miss のとき)。
    let pre = fn_body(qwen4exp_src(), "fn pf_preup_layer(");
    let take = pre
        .find("pf_router_topk_take(lw.il, nt0, k, ne)")
        .expect("pf_preup_layer が top-k を使い回していない");
    let router2 = pre
        .find("crate::cuda::pf_router_dev_topk(")
        .expect("pf_preup_layer の従来経路が消えている");
    assert!(take < router2, "使い回しの判定が従来経路より後ろにある");
    // page cache 速度なら前倒しごと降りる (router の同期を払わない)。
    let ph = pre
        .find("er_stream_page_hit(rb, rn)")
        .expect("page hit の判定が無い");
    assert!(ph < router2, "page hit の判定が router より後ろにある");
    assert!(
        pre.contains("pf_preup_note_skip(\"page_hit\")"),
        "page hit の降り方が数えられていない"
    );

    // 世代はリクエスト先頭 (層ループの前) で進める。
    let lm = fn_body(
        qwen4exp_src(),
        "fn forward_prefill_batch_resident_lm(",
    );
    let begin = lm
        .find("pf_router_topk_begin();")
        .expect("世代を進める呼び出しが無い");
    let layer_loop = lm.find("for il in 0..n_layer {").expect("層ループが無い");
    assert!(begin < layer_loop, "世代が層ループより後ろにある");
    // 発火を数える計器が診断行に出ている。
    assert!(
        lm.contains("router_reuse="),
        "[pf-lm-dbg] に使い回しの回数が無い"
    );
}
