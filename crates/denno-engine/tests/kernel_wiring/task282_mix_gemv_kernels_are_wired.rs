use crate::*;

// task 282: 量子型 mix の GEMV 2 本 (down = 1 行 1 ブロック / up = 1 warp 8 行)

/// 契約だけを固定する (GPU 無しでは走らせられない)。
///
/// lab t282b の `[dec-kprof-avg]` 実測: 従来の `plan_moe_gemv` は
/// `lanes=2 / rows=8 / blockDim=16` で 1 行列 54 us だった。down (320 行 x
/// 10,240) は 1 行 1 ブロックで k を 8 warp に割り、up (10,240 行 x 320) は
/// 1 warp 8 行で固定費を 8 分の 1 にする。
#[test]
fn task282_mix_gemv_kernels_are_wired() {
    // up: 1 warp 8 行。seg_k と同じ 8 引数 ABI、1 ブロック 4 warp = 32 行。
    assert!(SEG_K_SRC.contains("dno_mix_gemv_q8_0_r8"), "r8 が .cu に無い");
    assert_eq!(cu_kernel_nargs(SEG_K_SRC, "dno_mix_gemv_q8_0_r8"), 8);
    assert!(SEG_K_SRC.contains("#define SK_R8 8"), "r8 の行数が 8 でない");
    assert!(
        cuda_rs().contains("b\"dno_mix_gemv_q8_0_r8\\0\""),
        "cuda.rs が r8 を読んでいない"
    );
    assert!(
        cuda_rs().contains("(((n2 + 31) / 32) as u32, 1, 1)"),
        "r8 の grid が 32 行 / ブロックでない"
    );
    // down: 1 行 1 ブロック 256 スレッド (8 warp)、部分和 8 本を固定順で加算。
    assert!(
        SEG_K_SRC.contains("dno_mix_gemv_q8_0_rowblk"),
        "rowblk が .cu に無い"
    );
    assert_eq!(cu_kernel_nargs(SEG_K_SRC, "dno_mix_gemv_q8_0_rowblk"), 6);
    assert!(SEG_K_SRC.contains("#define SKROW_THREADS 256"));
    assert!(SEG_K_SRC.contains("#define SKROW_WARPS 8"));
    assert!(
        SEG_K_SRC.contains("for (int w = 0; w < SKROW_WARPS; ++w) s += red[w];"),
        "部分和の加算順が固定でない"
    );
    assert!(
        cuda_rs().contains("b\"dno_mix_gemv_q8_0_rowblk\\0\""),
        "cuda.rs が rowblk を読んでいない"
    );
    assert!(
        cuda_rs().contains("(n1 as u32, 1, 1), (256, 1, 1), 32"),
        "rowblk の起動形 (grid=行数 / block=256 / smem=32) が違う"
    );
    // ゲート名と、既定 on の台帳 (gate_audit) への登録。
    assert!(cuda_rs().contains("\"DENNO_MIX_QK\""), "DENNO_MIX_QK のゲートが無い");
    let audit = include_str!("../../src/gate_audit.rs");
    assert!(
        audit.contains("\"DENNO_MIX_QK\""),
        "DENNO_MIX_QK が既定 on の台帳に無い"
    );
    // task 286: 既定は v5 形 (`dno_gemv_q8_0_v5` = kernels_moe_v5.ptx) なので、
    // 台帳もそちらを見る。task 282 の 2 本は `DENNO_MIX_QK=blk` で今も使う。
    assert!(
        audit.contains("\"dno_gemv_q8_0_v5\""),
        "台帳のエントリに v5 が無い"
    );
    assert!(
        audit.contains("kernels_moe_v5.ptx"),
        "台帳が v5 の PTX を見ていない"
    );
}
