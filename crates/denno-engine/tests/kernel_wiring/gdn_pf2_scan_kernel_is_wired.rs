use crate::*;

#[test]
fn gdn_pf2_scan_kernel_is_wired() {
    for name in ["dno_gdn_pf_scan64", "dno_gdn_pf_norm128"] {
        assert!(
            GDN_PF2_SRC.contains(name),
            "kernels_gdn_pf2.cu に {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }
    for line in [
        "#define PF2_DK 128",
        "#define PF2_LANES 4",
        "#define PF2_NR 32",
        "#define PF2_COLS 64",
        "#define PF2_THREADS 256",
        "#define PF2_DCONV 4",
        "#define PF2_CS 3",
        "#define PF2_RING 3",
        "#define PF2_NORM_THREADS 128",
        "#define PF2_OFF_K 128",
        "#define PF2_OFF_V 256",
        "#define PF2_OFF_G 320",
    ] {
        assert!(GDN_PF2_SRC.contains(line), "{line} が無い");
    }
    // 状態はレジスタ常駐・縮約は 4 レーン (scan128 と同じ木)
    assert!(
        GDN_PF2_SRC.contains("float S[PF2_NR];"),
        "状態配列がレジスタ常駐の形になっていない"
    );
    for what in ["sq", "sk2", "skv", "o", "ss"] {
        assert!(
            GDN_PF2_SRC.contains(&format!("__shfl_xor_sync(0xffffffffu, {what}, 1)"))
                && GDN_PF2_SRC.contains(&format!("__shfl_xor_sync(0xffffffffu, {what}, 2)")),
            "{what} のレーン縮約が無い"
        );
    }
    // 1 トークン 1 barrier (末尾にだけ置く) と、リング経由の先読み。
    assert_eq!(
        GDN_PF2_SRC.matches("__syncthreads()").count(),
        2,
        "barrier が「プロローグ 1 + ループ末尾 1」の 2 個でない"
    );
    assert!(
        GDN_PF2_SRC.contains("#define PF2_FILL(T, B)"),
        "conv の手順がマクロ化されていない (式の順序を 1 箇所に保つ)"
    );
    // 出力 RMS は gdn_pf と同じ木 ((s0+s1)+(s2+s3))・同じ式。
    assert!(
        GDN_PF2_SRC.contains("oy[k] = oy[k] * rms * wnorm[c] * (1.0f / (1.0f + expf(-zv)));"),
        "gated RMS norm の式が gdn_pf と違う"
    );
    // build_ptx.sh: compute_90 / -fmad=false
    // task 186 (3/n): -fmad 可版は lab t186b で scan_pf -1.4% だけだったので
    // nofmad に戻した (scan128 とビット一致を保つ)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf2)      echo \"kernels_gdn_pf2.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf2 が nofmad/compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains("moe_v5"), "targets_all に moe_v5 が無い: {targets}");
}

// ---------------------------------------------------------------------------
// task 186: prefill GDN スキャン v2 (`kernels_gdn_pf2.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が compute_90 / -fmad=false で作る」
// 「起動サイトの block 形状が #define と一致する」を固定する。値の一致
// (gdn_pf の scan128 とビット一致) は GPU 側の検算の担当。
const GDN_PF2_SRC: &str = include_str!("../../kernels/kernels_gdn_pf2.cu");
