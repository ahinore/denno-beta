use crate::*;

/// Q5_K の v5 カーネルは v3 / v4 / v5 と同じ 8 引数 ABI で、cuda.rs が
/// 別モジュール (`kernels_moe_v5_q5k.ptx`) として読んでいること。
#[test]
fn gemv_v5_q5k_kernel_is_wired() {
    let p = kernel_params(MOE_V5_Q5K_SRC, "dno_gemv_q5k_v5");
    assert_eq!(
        p,
        vec!["w", "x", "out", "n_in", "n_out", "row_bytes", "rows_per_block", "lanes"],
        "dno_gemv_q5k_v5 の引数が v4 ABI と違う: {p:?}"
    );
    // 176 B のスーパーブロックを 11 本の uint4 で読む (v4 のバイト読みではない)。
    assert!(
        MOE_V5_Q5K_SRC.contains("uint4 u[11];"),
        "Q5_K のスーパーブロックを uint4 x11 で読んでいない"
    );
    assert!(
        MOE_V5_Q5K_SRC.contains("for (int i = 0; i < 11; ++i) u[i] = src[i];"),
        "11 本のベクタロードが無い"
    );
    // 5 ビット目は qh[l] の bit s (CPU / v4 と同じ位置)。
    assert!(
        MOE_V5_Q5K_SRC.contains("(hw >> (((l & 3) * 8) + s)) & 1u"),
        "Q5_K の 5 ビット目の取り出しが変わった"
    );
    assert!(
        MOE_V5_Q5K_SRC.contains("__fsub_rn(__fmul_rn(ds, (float)(nib + hb)), ms)"),
        "dequant の演算列 (ds*(nib+hb)-ms) が変わった"
    );
    // cuda.rs: 別ファイルを読み、名前と 8 引数を検査している。
    assert!(
        cuda_rs().contains("kernels_moe_v5_q5k.ptx"),
        "cuda.rs が kernels_moe_v5_q5k.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains(r#"const V5_Q5K_KERNEL_NAME: &str = "dno_gemv_q5k_v5";"#),
        "cuda.rs のカーネル名が変わった"
    );
    assert!(
        cuda_rs().contains("ptx_entry_params(&text, V5_Q5K_KERNEL_NAME) != Some(V5_NARGS)"),
        "Q5_K の ABI (8 引数) 検査が無い"
    );
    // 計画: Q5_K は Q4_K と同じくスーパーブロック単位・v5 のゲートで切れる。
    let plan = fn_body(cuda_rs(), "fn plan_moe_gemv_v5(");
    assert!(
        plan.contains("T::Q5K => {"),
        "plan_moe_gemv_v5 に Q5_K の腕が無い"
    );
    assert!(
        plan.contains("if !gdn_dec_gemv_q5k_on() {"),
        "Q5_K の切り戻しゲートが計画に入っていない"
    );
    // build_ptx.sh: nofmad で targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("moe_v5_q5k)   echo \"kernels_moe_v5_q5k.cu|nofmad\" ;;"),
        "build_ptx.sh の moe_v5_q5k が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("moe_v5_q5k"),
        "build_ptx.sh の targets_all に moe_v5_q5k が無い: {targets}"
    );
}

const MOE_V5_Q5K_SRC: &str = include_str!("../../kernels/kernels_moe_v5_q5k.cu");
