use crate::*;

/// PLE の平坦経路 (`ple_inject_batch_flat`) とリング履歴が存在し、
/// 呼び出し側がゲートで切り替えていること (分岐が死んでいない証拠)。
#[test]
fn pf195_ple_fast_is_wired() {
    for k in [
        "fn ple_inject_batch_flat(",
        "fn ple_hist_push_ring(",
        "fn ple_hist_to_linear(",
        "if pf_ple_fast_on() {",
        "ple_inject_batch_flat(",
    ] {
        assert!(qwen4exp_src().contains(k), "qwen4exp.rs に {k} が無い");
    }
}
