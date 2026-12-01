use crate::*;

/// task 357: PLE gather の本数は env ゲートで決まり、プールへそのまま渡る。
#[test]
fn t357_ple_threads_gate_is_wired_to_the_pool() {
    use denno_engine::model::exp_pf::{
        ple_threads_from_value, DEFAULT_PLE_THREADS, PLE_THREADS_ENV,
    };
    assert_eq!(PLE_THREADS_ENV, "DENNO_PF_PLE_THREADS");
    // task 419: lab t419b で 128 本が ple 段 -8% だったので既定を 128 にした。
    assert_eq!(DEFAULT_PLE_THREADS, 128, "既定は lab t419b の 128 本");
    assert_eq!(ple_threads_from_value(None), 128);
    assert_eq!(ple_threads_from_value(Some("64")), 64);
    assert_eq!(
        ple_threads_from_value(Some("32")),
        32,
        "切り戻しは 32 (task 353 の値)"
    );
    assert_eq!(ple_threads_from_value(Some("0")), 128, "0 は既定へ (逐次にはしない)");
    assert_eq!(ple_threads_from_value(Some("4096")), 128, "上限 128");
    // プールの生成に env の本数が渡る (定数で固定されていない)。
    assert!(
        qwen4exp_src().contains(".num_threads(ple_threads)"),
        "プールの本数が env を見ていない"
    );
    assert!(
        !qwen4exp_src().contains("const PLE_PIPE_THREADS: usize = 32;"),
        "32 本固定が残っている"
    );
}
