use crate::*;

#[test]
fn task225_gdn_pf3_kernel_is_wired() {
    assert!(GDN_PF3_SRC.contains("dno_gdn_pf_scan32"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_scan32\\0\""),
        "cuda.rs が dno_gdn_pf_scan32 を読んでいない"
    );
    for line in [
        "#define PF3_DK 128",
        "#define PF3_LANES 8",
        "#define PF3_NR 16",
        "#define PF3_COLS 32",
        "#define PF3_THREADS 256",
        "#define PF3_DCONV 4",
        "#define PF3_CS 3",
        "#define PF3_RING 4",
    ] {
        assert!(GDN_PF3_SRC.contains(line), "{line} が無い");
    }
    // 8 レーン x 16 行 = 128 行、block = 32 列 x 8 レーン = 256 スレッド。
    assert_eq!(8 * 16, 128, "レーン x 行が dk でない");
    assert_eq!(32 * 8, 256, "列 x レーンがスレッド数でない");
    assert_eq!(
        cu_kernel_nargs(GDN_PF3_SRC, "dno_gdn_pf_scan32"),
        17,
        "引数の個数が v2 (gdn_pf2_launch) と違う"
    );
    // 縮約は 8 レーン (xor 1 -> 2 -> 4)。
    for what in ["sq", "sk2", "skv", "o"] {
        for off in [1, 2, 4] {
            assert!(
                GDN_PF3_SRC.contains(&format!("__shfl_xor_sync(0xffffffffu, {what}, {off})")),
                "{what} の xor {off} 縮約が無い"
            );
        }
    }
    assert!(
        GDN_PF3_SRC.contains("float S[PF3_NR];"),
        "状態配列がレジスタ常駐の形になっていない"
    );
    // barrier は「プロローグ 1 + ループ末尾 1」の 2 個。
    assert_eq!(
        GDN_PF3_SRC.matches("__syncthreads()").count(),
        2,
        "barrier が 2 個でない"
    );
    assert!(
        cuda_rs().contains("(nv as u32, GDN_PF3_BLOCKS, 1)"),
        "v3 スキャンの grid が (nv, 4) でない"
    );
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF3_BLOCKS: u32 = 4;"),
        "GDN_PF3_BLOCKS が 4 でない"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf3)      echo \"kernels_gdn_pf3.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf3 が nofmad/compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gdn_pf3"),
        "targets_all に gdn_pf3 が無い"
    );
    // v2 の norm を再利用する (演算列を増やさない)。
    assert!(
        cuda_rs().contains("let norm = gdn_pf2_kernels()?.norm;"),
        "v3 が v2 の norm を使っていない"
    );
}

const GDN_PF3_SRC: &str = include_str!("../../kernels/kernels_gdn_pf3.cu");
