use crate::*;

/// task 4211: `dno_gemm_f32_ba2` (32 行 x 32 トークン、k を float4 で読む版)。
///
/// 「cuda.rs が読んでいる」「build_ptx.sh が nofmad で作る」「起動形状が
/// #define と一致する」を固定する。値の一致は CPU のミラー
/// (`cuda::tests::pf4211_tests`) と GPU 側の担当。
#[test]
fn task4211_gemm_ba2_is_wired() {
    assert!(GEMM_BA2_SRC.contains("dno_gemm_f32_ba2"));
    assert!(
        cuda_rs().contains("b\"dno_gemm_f32_ba2\\0\""),
        "cuda.rs が dno_gemm_f32_ba2 を読んでいない"
    );
    for line in [
        "#define BA2_ROWS 128",
        "#define BA2_TOKS 32",
        "#define BA2_KTILE 32",
        "#define BA2_THREADS 512",
    ] {
        assert!(GEMM_BA2_SRC.contains(line), "{line} が無い");
    }
    assert_eq!(
        cu_kernel_nargs(GEMM_BA2_SRC, "dno_gemm_f32_ba2"),
        6,
        "引数の個数がホストの起動と違う"
    );
    // ホスト側の定数がカーネルのタイルと一致する。
    assert!(
        cuda_rs().contains("pub(crate) const BA2_ROWS: usize = 128;"),
        "BA2_ROWS が .cu の BA2_ROWS と違う"
    );
    assert!(
        cuda_rs().contains("pub(crate) const BA2_TOKS: usize = 32;"),
        "BA2_TOKS が .cu の BA2_TOKS と違う"
    );
    assert!(
        cuda_rs().contains("ctx.launch_async(fns.ba2_gemm, grid, (512, 1, 1), 0, &mut args)"),
        "ba2 の block が 512 でない"
    );
    // 旧カーネル (ba225) が残っていて、ba2 が撃てないときの受け皿になっている。
    assert!(
        cuda_rs().contains("if pf_ba2_gemm_dev_launch(ctx, w, x, y, nt, k, n)? {"),
        "ba2 の分岐が pf_ba_gemm_dev_launch に無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gemm_ba2)     echo \"kernels_gemm_ba2.cu|nofmad\""),
        "build_ptx.sh の gemm_ba2 が nofmad でない"
    );
    assert!(
        build_ptx_targets_all_text().contains("gemm_ba2"),
        "targets_all に gemm_ba2 が無い"
    );
    // 1 要素 1 アキュムレータ・k 昇順の明示 FMA (旧カーネルとビット一致)。
    assert!(
        GEMM_BA2_SRC.contains("acc[i][j] = __fmaf_rn(wv[i].x, xv[j].x, acc[i][j]);"),
        "積和が明示 FMA の k 昇順になっていない"
    );
}

const GEMM_BA2_SRC: &str = include_str!("../../kernels/kernels_gemm_ba2.cu");
