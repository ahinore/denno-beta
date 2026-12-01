use crate::*;

/// router の top-k がゲートで挿入法に切り替わること。
#[test]
fn pf195_router_fast_is_wired() {
    assert!(
        qwen4exp_src().contains("select_topk_into_fast(pr, k, s)"),
        "router_topk_rows が挿入法を使っていない"
    );
    assert!(
        qwen4exp_src().contains("pf_router_fast_on(),"),
        "呼び出し側がゲートを渡していない"
    );
    assert!(
        MOE_SRC.contains("pub(crate) fn select_topk_into_fast("),
        "moe.rs に select_topk_into_fast が無い"
    );
}

const MOE_SRC: &str = include_str!("../../src/model/moe.rs");
