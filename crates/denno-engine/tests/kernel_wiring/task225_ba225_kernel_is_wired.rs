use crate::*;

#[test]
fn task225_ba225_kernel_is_wired() {
    assert!(GEMM_BA225_SRC.contains("dno_gemm_f32_ba"));
    assert!(
        cuda_rs().contains("b\"dno_gemm_f32_ba\\0\""),
        "cuda.rs が dno_gemm_f32_ba を読んでいない"
    );
    for line in [
        "#define BA225_ROWS 48",
        "#define BA225_TOKS 64",
        "#define BA225_KTILE 32",
        "#define BA225_THREADS 256",
    ] {
        assert!(GEMM_BA225_SRC.contains(line), "{line} が無い");
    }
    assert_eq!(
        cu_kernel_nargs(GEMM_BA225_SRC, "dno_gemm_f32_ba"),
        6,
        "引数の個数がホストの起動と違う"
    );
    // ホスト側の定数がカーネルのタイルと一致する (起動形状の食い違い防止)。
    assert!(
        cuda_rs().contains("pub(crate) const BA225_ROWS: usize = 48;"),
        "BA225_ROWS が .cu の BA225_ROWS と違う"
    );
    assert!(
        cuda_rs().contains("pub(crate) const BA225_TOKS: usize = 64;"),
        "BA225_TOKS が .cu の BA225_TOKS と違う"
    );
    assert!(
        cuda_rs().contains("ctx.launch_async(fns.ba_gemm, grid, (256, 1, 1), 0, &mut args)"),
        "beta/alpha GEMM の block が 256 でない"
    );
    assert!(
        BUILD_PTX_SH.contains("gemm_ba225)   echo \"kernels_gemm_ba225.cu|nofmad\""),
        "build_ptx.sh の gemm_ba225 が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gemm_ba225"),
        "targets_all に gemm_ba225 が無い"
    );
    // 出力 1 要素 1 アキュムレータ・k 昇順の FMA (決定論)。
    assert!(
        GEMM_BA225_SRC.contains("acc[i][j] = __fmaf_rn(wv[i], xv[j], acc[i][j]);"),
        "積和が明示 FMA の k 昇順になっていない"
    );
    // task 225: 未連結 (parts 2 本) でもデバイス射影に入れる。
    assert!(
        QWEN4EXP_SSM_RS.contains("alpha_w: Some(pw(&parts[1]))"),
        "parts 2 本の alpha が連鎖に渡っていない"
    );
    // task 228: 型の判定は F32 固定ではなく `pf_ba_w_check` (型を問わず f32 へ
    // 展開できるか) に一本化した。呼び出し側と `gdn_pf_chain` が同じ純関数を
    // 使うこと (= 片側だけ開いて連鎖が諦める経路に戻っていないこと) を固定する。
    assert!(
        QWEN4EXP_SSM_RS.contains("crate::cuda::pf_ba_w_check("),
        "呼び出し側が pf_ba_w_check で型・形を確かめていない"
    );
    assert!(
        cuda_rs().contains("pf_ba_w_check(w.ty, w.k, w.n, &ba.beta_rows, nv, e)"),
        "gdn_pf_chain が同じ判定を使っていない"
    );
    assert!(
        !QWEN4EXP_SSM_RS.contains("parts[0].ty() == T::F32"),
        "古い F32 固定の判定が残っている"
    );
    // router の logits も同じカーネルで回す (累積順が同じなので値はビット一致)。
    assert!(
        cuda_rs().contains("pf_ba_gemm_dev_launch(ctx, wp, xp, dlogit.ptr(), nt, k_in, n)"),
        "router の logits GEMM が専用カーネルに切り替わっていない"
    );
}

// ---------------------------------------------------------------------------
// task 225: prefill の beta/alpha GEMM / router softmax+top-k / GDN スキャン v3
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が正しい -fmad / arch で作る」
// 「起動形状が #define と一致する」を固定する。値の一致は GPU 側の担当。
const GEMM_BA225_SRC: &str = include_str!("../../kernels/kernels_gemm_ba225.cu");
