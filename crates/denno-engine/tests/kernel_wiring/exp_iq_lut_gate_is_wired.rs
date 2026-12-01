use crate::*;

/// ゲートと差し替え先がホスト側に配線されていること。
#[test]
fn exp_iq_lut_gate_is_wired() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model/exp_iq.rs"),
    )
    .expect("exp_iq.rs");
    for s in [
        "pub const EXPERT_IQ_LUT_ENV: &str = \"DENNO_CUDA_IQ3_LUT_OPT\";",
        "pub const IQ_LUT_SLOTS: [usize; 2] = [1, 2];",
        "pub const IQ_LUT_SUFFIX: &str = \"_lut\";",
        "pub fn iq_lut_from_value(v: Option<&str>) -> bool {",
    ] {
        assert!(src.contains(s), "exp_iq.rs に {s} が無い");
    }
    // 既定 off: 純関数は `flag_on` (1 / true / on だけが真) を使う。
    assert!(
        src.contains("crate::model::expert_vram::flag_on(v)"),
        "LUT ゲートが既定 off の純関数でない"
    );
    // decode 用の合成で v3 の後ろに LUT 版を重ねる。
    for s in [
        "if crate::model::exp_iq::iq_lut_enabled() {",
        "for &i in crate::model::exp_iq::IQ_LUT_SLOTS.iter() {",
        "if !lut.fns[i].is_null() {",
        "k.fns[i] = lut.fns[i];",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // ABI 検査 (`.param` 8 本) を通してから使う。
    assert!(
        cuda_rs().contains("match crate::cuda::ptx_entry_params(&text, &full) {"),
        "PTX の引数検査が無い"
    );
}
