use crate::*;

#[test]
fn gdn_pf_scan_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_scan128\\0\""),
        "cuda.rs が dno_gdn_pf_scan128 を読んでいない"
    );
    assert!(
        GDN_PF_SRC.contains("dno_gdn_pf_scan128"),
        "kernels_gdn_pf.cu にカーネルが無い"
    );
    // カーネル側の前提 (レーン数・1 レーンの行数・スレッド数)
    for line in [
        "#define PF_DK 128",
        "#define PF_LANES 4",
        "#define PF_NR 32",
        "#define PF_THREADS 512",
        "#define PF_DCONV 4",
        "#define PF_CS 3",
    ] {
        assert!(GDN_PF_SRC.contains(line), "{line} が無い");
    }
    // 状態はレジスタ常駐 (ローカル配列を共有メモリへ置かない)
    assert!(
        GDN_PF_SRC.contains("float S[PF_NR];"),
        "状態配列がレジスタ常駐の形になっていない"
    );
    // 縮約は 4 レーン (xor 1 / xor 2) で作る
    assert!(
        GDN_PF_SRC.contains("__shfl_xor_sync(0xffffffffu, skv, 1)")
            && GDN_PF_SRC.contains("__shfl_xor_sync(0xffffffffu, skv, 2)"),
        "skv のレーン縮約が無い"
    );
    // build_ptx.sh: 新 target が compute_90 / -fmad=false
    assert!(
        BUILD_PTX_SH.contains("gdn_pf)       echo \"kernels_gdn_pf.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf が nofmad/compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gdn_pf"),
        "build_ptx.sh の targets_all に gdn_pf が無い: {targets}"
    );
    // 起動サイト: block は 512 に静的解決できる (グリッドは nv なので動的でよい)
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_gdn_pf_scan128"),
        ShapeStatus::Resolved([512, 1, 1]),
        "dno_gdn_pf_scan128 の block 形状が解決できない: {}",
        map.summary()
    );
    // Rust 側のスレッド数定数とカーネルの #define が一致する
    assert!(
        cuda_rs().contains("const GDN_PF_SCAN_THREADS: usize = 512;"),
        "GDN_PF_SCAN_THREADS が 512 でない"
    );
    assert!(
        cuda_rs().contains("const GDN_PF_DK: usize = 128;"),
        "GDN_PF_DK が 128 でない"
    );
}

// ---------------------------------------------------------------------------
// task 173: prefill GDN スキャン (`kernels_gdn_pf.cu`)
// ---------------------------------------------------------------------------
//
// 新しい .cu は「cuda.rs が読んでいる」「build_ptx.sh が compute_90 で作る」
// 「PTX の名前と Rust の launch サイトが同じカーネルを指す」の 3 点を固定する。
// block 形状は 512 (= 128 列 × 4 レーン) で、カーネル側の #define と一致する。
const GDN_PF_SRC: &str = include_str!("../../kernels/kernels_gdn_pf.cu");
