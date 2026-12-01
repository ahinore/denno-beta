use crate::*;

#[test]
fn mix_up_warp_per_row_kernel_is_wired() {
    let p = kernel_params(MIX_UP_SRC, "dno_mix_up_bf16");
    // **先頭が入力 x、次が重み** (既存 dno_matvec_bf16_r と同じ並び)。lab t192b で
    // ここを (w, x, ...) にしていて、重みを入力として読む E700 を出した。
    assert_eq!(
        p,
        vec!["x", "w", "out", "k", "n"],
        "dno_mix_up_bf16 の引数が (x, w, out, k, n) と違う: {p:?}"
    );
    let launch = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    assert!(
        launch.contains("let (mut ph2, mut pw2, mut po2) = (dlo.ptr(), wp2, dout.ptr());"),
        "up の起動が (入力, 重み, 出力) の順でない"
    );
    assert!(
        MIX_UP_SRC.contains("const int row = blockIdx.x * DNO_MIXUP_WARPS + warp;"),
        "1 warp = 1 行の割り当てが変わった"
    );
    assert!(
        MIX_UP_SRC.contains("#define DNO_MIXUP_WARPS 8"),
        "1 ブロックの行数が 8 でない"
    );
    // uint4 = 8 BF16 のベクタロード (バイト読みではない)。
    assert!(
        MIX_UP_SRC.contains("*reinterpret_cast<const uint4*>(rowp + c)"),
        "8 要素のベクタロードが無い"
    );
    // BF16 -> f32 は上位 16 bit の複製と 1 演算 1 丸め。
    assert!(
        MIX_UP_SRC.contains("__uint_as_float(h << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    assert!(
        MIX_UP_SRC.contains("acc = __fadd_rn(acc, __fmul_rn("),
        "積和が明示の 2 演算でない"
    );
    // cuda.rs: 別ファイル・5 引数・fold ゲート・grid = n/8。
    assert!(
        cuda_rs().contains("kernels_mix_up.ptx"),
        "cuda.rs が kernels_mix_up.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains("const MIX_UP_NARGS: usize = 5;"),
        "up 版の ABI 検査が 5 引数でない"
    );
    assert!(
        cuda_rs().contains("const MIX_UP_ROWS: usize = 8;"),
        "up 版の行数ミラーが無い"
    );
    let body = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    // task 216: up 版の選択は「融合版が選ばれていない」「upw ゲート」「up_reduce」
    // 「k2 % 8」の 4 条件を全部見る (行の折り返しに依らず条件ごとに固定する)。
    assert!(
        body.contains("mix_dec_upw_on() || dec_mix_upw_on()"),
        "up 版の門番 (upw) が無い"
    );
    assert!(
        body.contains("upmix.is_none()"),
        "up 版の選択が融合版を避けていない (2 本撃ちになる)"
    );
    assert!(
        body.contains("n2.div_ceil(MIX_UP_ROWS) as u32"),
        "up 版の grid が n/8 でない"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_up)       echo \"kernels_mix_up.cu|nofmad\" ;;"),
        "build_ptx.sh の mix_up が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("mix_up"),
        "build_ptx.sh の targets_all に mix_up が無い: {targets}"
    );
}

/// task 192: mix の up (BF16) は 1 warp = 1 行。cuda.rs が
/// `DENNO_MIX_DEC_FOLD` の下で grid = n/8 を渡すこと。
const MIX_UP_SRC: &str = include_str!("../../kernels/kernels_mix_up.cu");
