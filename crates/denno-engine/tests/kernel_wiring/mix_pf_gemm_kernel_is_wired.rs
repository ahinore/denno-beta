use crate::*;

#[test]
fn mix_pf_gemm_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_pf_gemm\\0\""),
        "cuda.rs が dno_mix_pf_gemm を読んでいない"
    );
    assert!(
        MIX_PF_SRC.contains("dno_mix_pf_gemm"),
        "kernels_mix_pf.cu にカーネルが無い"
    );
    for line in [
        "#define MIXP_BM 32",
        "#define MIXP_BN 64",
        "#define MIXP_BK 16",
        "#define MIXP_TX 16",
        "#define MIXP_TY 8",
        "#define MIXP_TPT 4",
        "#define MIXP_RPT 4",
        "#define MIXP_THREADS 128",
        "#define MIXP_PAD 17",
    ] {
        assert!(MIX_PF_SRC.contains(line), "{line} が無い");
    }
    // 値の契約: 出力 1 要素 1 アキュムレータ・k 昇順の fma (既存カーネルと同一)。
    assert!(
        MIX_PF_SRC.contains("acc[r][t] = __fmaf_rn(wv[r], xv[t], acc[r][t]);"),
        "アキュムレートが 1 出力 1 アキュムレータの fma でない"
    );
    // BF16 -> f32 は上位 16 bit の複製 (CPU の dequant と同一)。
    assert!(
        MIX_PF_SRC.contains("__uint_as_float((unsigned int)b << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    // build_ptx.sh: 新 target (fmad は明示 intrinsic なので既定でよい)
    assert!(
        BUILD_PTX_SH.contains("mix_pf)       echo \"kernels_mix_pf.cu|fmad\""),
        "build_ptx.sh の mix_pf の spec 行が変わった"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("mix_pf"),
        "build_ptx.sh の targets_all に mix_pf が無い: {targets}"
    );
    // 起動サイト: block は 128 に静的解決できる
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_pf_gemm"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_mix_pf_gemm の block 形状が解決できない: {}",
        map.summary()
    );
    // Rust 側のミラー定数がカーネルの #define と一致する
    for line in [
        "pub(crate) const MIX_PF_BN: usize = 64;",
        "pub(crate) const MIX_PF_BM: usize = 32;",
        "pub(crate) const MIX_PF_THREADS: usize = 128;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
}

// ---------------------------------------------------------------------------
// task 186: prefill hc mix の down / up GEMM (`kernels_mix_pf.cu`)
// ---------------------------------------------------------------------------
//
// 新しい .cu は「cuda.rs が読んでいる」「build_ptx.sh が作る」「起動サイトの
// block 形状がカーネルの #define と一致する」の 3 点を固定する。値の一致
// (既存 `dno_gemm_bf16_mt` とビット一致) は GPU 側の検算テストの担当。
const MIX_PF_SRC: &str = include_str!("../../kernels/kernels_mix_pf.cu");
