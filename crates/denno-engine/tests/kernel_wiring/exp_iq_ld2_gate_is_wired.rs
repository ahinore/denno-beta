use crate::*;

/// ゲートと差し替え先がホスト側に配線されていること。
#[test]
fn exp_iq_ld2_gate_is_wired() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model/exp_iq.rs"),
    )
    .expect("exp_iq.rs");
    for s in [
        "pub const EXPERT_IQ_LD2_ENV: &str = \"DENNO_DEC_EXP_IQ_LD2\";",
        "pub fn iq_ld2_from_value(v: Option<&str>) -> bool {",
        "Some(\"0\" | \"off\" | \"false\" | \"no\")",
    ] {
        assert!(src.contains(s), "exp_iq.rs に {s} が無い");
    }
    // 6 スロット + silu の完全なモジュールとして差し替える。
    for s in [
        "fn exp_iq_ld2_ptx_path() -> std::path::PathBuf {",
        "\"DENNO_EXP_IQ_LD2_PTX\"",
        "if iq_ld2_on() {",
        "if let Some(ld2) = exp_iq_kernels_ld2() {",
        "silu: ld2.silu,",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // 既定 on なので起動時監査の台帳 (DEFAULT_ON_GATES) に載せる。
    let ga = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gate_audit.rs"),
    )
    .expect("gate_audit.rs");
    let on = ga
        .split("pub const OPT_IN_PTX_GATES")
        .next()
        .expect("DEFAULT_ON_GATES の範囲");
    assert!(
        on.contains("env: \"DENNO_DEC_EXP_IQ_LD2\","),
        "gate_audit の DEFAULT_ON_GATES に無い"
    );
}
