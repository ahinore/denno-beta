use crate::*;

/// mix の fold 版は 9 引数で、cuda.rs が `DENNO_MIX_DEC_FOLD` の下で
/// 1 ブロック起動していること。
#[test]
fn mix_fold_kernel_is_wired() {
    let p = kernel_params(MIX_DEV2_SRC, "dno_mix_norm_inj");
    assert_eq!(
        p,
        vec!["x", "gamma", "out", "w", "inj", "e", "hc", "k", "eps"],
        "dno_mix_norm_inj の引数が違う: {p:?}"
    );
    // hc 方向を 1 ブロックに畳む (grid = 1) ので、ストリームのループは定数上限。
    assert!(
        MIX_DEV2_SRC.contains("#define DNO_MIX2_HC_MAX 4"),
        "hc の上限が無い"
    );
    assert!(
        MIX_DEV2_SRC.contains("#define DNO_MIX2_THREADS 256"),
        "グループ幅 (256) が無い"
    );
    assert!(
        MIX_DEV2_SRC.contains("if (hc <= 0 || hc > DNO_MIX2_HC_MAX || g >= hc)"),
        "hc の門番が無い"
    );
    // norm と inject の間に 1 回だけ barrier を置く (正規化の書き終わりを待つ)。
    assert!(
        MIX_DEV2_SRC.contains("// inject は正規化後の out を全部読むので、書き終わるまで待つ。"),
        "norm -> inject の barrier が無い"
    );
    // 2 本版と同じ縮約木 (ビット一致の根拠)。
    assert!(
        MIX_DEV2_SRC.contains("__shfl_down_sync(0xffffffffu, v, off)"),
        "warp 縮約が 2 本版と違う"
    );
    assert!(
        MIX_DEV2_SRC.contains("__fadd_rn(ss, __fmul_rn(v, v))"),
        "二乗和の演算列が 2 本版と違う"
    );
    assert!(
        MIX_DEV2_SRC.contains("__fmul_rn(__fmul_rn(src[i], iv), gm[i])"),
        "正規化の乗算順が 2 本版と違う"
    );
    assert!(
        MIX_DEV2_SRC.contains("__fadd_rn(acc, __fmul_rn(wv, out[i]))"),
        "inject の内積が 2 本版と違う"
    );
    // cuda.rs: 別ファイル・9 引数・ゲート・起動 (grid 1 / block 256)。
    assert!(
        cuda_rs().contains("kernels_mix_dev2.ptx"),
        "cuda.rs が kernels_mix_dev2.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains("const MIX_FOLD_NARGS: usize = 9;"),
        "fold 版の ABI 検査が 9 引数でない"
    );
    let body = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    assert!(
        body.contains("mix_dec_fold_on() && hc <= 4"),
        "fold 版の門番 (hc <= 4) が無い"
    );
    assert!(
        body.contains("let folded = if mix_dec_fold_on()"),
        "fold 版の分岐が無い"
    );
    assert!(
        body.contains("f_fold,") && body.contains("(1, 1, 1),"),
        "fold 版が grid 1 で起動されていない"
    );
    assert!(
        body.contains("((THREADS * hc) as u32, 1, 1),"),
        "fold 版の block が 256 * hc でない (並列度が 2 本版より落ちる)"
    );
    // build_ptx.sh
    assert!(
        BUILD_PTX_SH.contains("mix_dev2)     echo \"kernels_mix_dev2.cu|nofmad\" ;;"),
        "build_ptx.sh の mix_dev2 が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("mix_dev2"),
        "build_ptx.sh の targets_all に mix_dev2 が無い: {targets}"
    );
}

const MIX_DEV2_SRC: &str = include_str!("../../kernels/kernels_mix_dev2.cu");
