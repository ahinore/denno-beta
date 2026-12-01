#[allow(unused_imports)]
use crate::*;

/// task 3711: 小さい m (1..=8) の IQ 系 GEMV を専用カーネルで回すゲート
/// (`DENNO_PF_MISS_CPU2`) が既定 on で、行数が 2 であること。
///
/// PTX を読まないゲートなので `gate_audit::DEFAULT_ON_GATES` には載せない
/// (task 3637 の `DENNO_PF_WORK_SLIM_UD` と同じ扱い。あちらは
/// `pf_pool::DEFAULT_PF_WORK_SLIM` と本ファイルで既定を固定している)。
/// lab t3711c: c2000_turn2 の `cpu_miss` 105.0 -> 73.1 ms、c8000_turn2 74.0 -> 59.7 ms。
/// (task 3734 の分割後に merge したため kernel_invariants.rs の末尾からここへ移した。)
#[test]
fn task3711_small_m_iq_gemm_is_default_on() {
    use denno_engine::model::pf_m1;
    assert!(
        pf_m1::cpu2_on(),
        "DENNO_PF_MISS_CPU2 が既定 on でない (lab t3711c で採否 yes)"
    );
    assert_eq!(pf_m1::cpu2_rows(), 2, "同時に回す行数の既定が 2 でない");
}
