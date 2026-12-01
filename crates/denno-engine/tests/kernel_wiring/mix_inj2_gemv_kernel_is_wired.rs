use crate::*;

#[test]
fn mix_inj2_gemv_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_inj2_bf16\\0\""),
        "cuda.rs が dno_mix_inj2_bf16 を読んでいない"
    );
    assert!(
        MIX_INJ2_SRC.contains("dno_mix_inj2_bf16"),
        "kernels_mix_inj2.cu にカーネルが無い"
    );
    for line in ["#define MXI2_THREADS 256", "#define MXI2_MAX_N 8"] {
        assert!(MIX_INJ2_SRC.contains(line), "{line} が無い");
    }
    assert!(
        !MIX_INJ2_SRC.contains("atomicAdd"),
        "k 分割カーネルに atomicAdd が入っている (決定論が崩れる)"
    );
    assert!(
        MIX_INJ2_SRC.contains("for (int stride = MXI2_THREADS / 2; stride > 0; stride >>= 1)"),
        "縮約が固定木でない"
    );
    assert!(
        MIX_INJ2_SRC.contains("acc[j] = __fmaf_rn(mixi2_bf16_to_f32("),
        "部分和が明示 fma でない"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_inj2)     echo \"kernels_mix_inj2.cu|nofmad\""),
        "build_ptx.sh の mix_inj2 の spec 行が変わった"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("mix_inj2"),
        "build_ptx.sh の targets_all に mix_inj2 が無い: {targets}"
    );
    for line in [
        "pub(crate) const MIX_INJ2_THREADS: usize = 256;",
        "pub(crate) const MIX_INJ2_MAX_N: usize = 8;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_inj2_bf16"),
        ShapeStatus::Resolved([256, 1, 1]),
        "dno_mix_inj2_bf16 の block 形状が解決できない: {}",
        map.summary()
    );
}

// ---------------------------------------------------------------------------
// task 195: mix の inject を k 分割する GEMV (`kernels_mix_inj2.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が nofmad で作る」「起動サイトの block
// 形状が #define と一致する」「縮約が固定木 (atomic 無し = 決定論的)」を固定する。
const MIX_INJ2_SRC: &str = include_str!("../../kernels/kernels_mix_inj2.cu");
