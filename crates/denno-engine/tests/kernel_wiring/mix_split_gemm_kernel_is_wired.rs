use crate::*;

#[test]
fn mix_split_gemm_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_split_gemm\\0\""),
        "cuda.rs が dno_mix_split_gemm を読んでいない"
    );
    assert!(
        MIX_SPLIT_SRC.contains("dno_mix_split_gemm"),
        "kernels_mix_split.cu にカーネルが無い"
    );
    for line in [
        "#define MXS_BM 32",
        "#define MXS_BN 32",
        "#define MXS_BK 32",
        "#define MXS_THREADS 128",
        "#define MXS_PAD 33",
    ] {
        assert!(MIX_SPLIT_SRC.contains(line), "{line} が無い");
    }
    // 値の契約: 出力 1 要素 1 アキュムレータ・k 昇順の fma (既存 GEMM と同一順)。
    assert!(
        MIX_SPLIT_SRC.contains("acc[r][t] = __fmaf_rn(wv[r], xv[t], acc[r][t]);"),
        "アキュムレートが 1 出力 1 アキュムレータの fma でない"
    );
    assert!(
        MIX_SPLIT_SRC.contains("__uint_as_float((unsigned int)b << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    assert!(
        !MIX_SPLIT_SRC.contains("atomicAdd"),
        "n 分割カーネルに atomicAdd が入っている (決定論が崩れる)"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_split)    echo \"kernels_mix_split.cu|fmad\""),
        "build_ptx.sh の mix_split の spec 行が変わった"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("mix_split"),
        "build_ptx.sh の targets_all に mix_split が無い: {targets}"
    );
    for line in [
        "pub(crate) const MIX_SPLIT_BN: usize = 32;",
        "pub(crate) const MIX_SPLIT_BM: usize = 32;",
        "pub(crate) const MIX_SPLIT_THREADS: usize = 128;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_split_gemm"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_mix_split_gemm の block 形状が解決できない: {}",
        map.summary()
    );
}

// ---------------------------------------------------------------------------
// task 195: mix の n 分割 GEMM (`kernels_mix_split.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が mix_split を作る」「起動サイトの
// block 形状が #define と一致する」「1 出力 1 アキュムレータ・k 昇順の fma」
// (= 既存 GEMM とビット一致する根拠) を固定する。
const MIX_SPLIT_SRC: &str = include_str!("../../kernels/kernels_mix_split.cu");
