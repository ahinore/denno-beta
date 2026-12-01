use crate::*;

/// down+inject 版は 10 引数で、down の本体が `dno_mix_down_bf16` と同一、
/// inject は `dno_mix_inj` と同じ 256 スレッド固定の木であること。
#[test]
fn mix_dev3_down_inj_is_wired() {
    let p = kernel_params(MIX_DEV3_SRC, "dno_mix_down_bf16_inj");
    assert_eq!(
        p,
        vec!["x", "w", "out", "k", "n", "inv_hc", "wi", "inj", "ki", "hc"],
        "dno_mix_down_bf16_inj の引数が違う: {p:?}"
    );
    // down の本体 (1 スレッド 8 要素の uint4 読み・warp 木・最後に tid 0 が書く)。
    assert!(MIX_DEV3_SRC.contains("for (int c = tid * 8; c < k; c += (int)blockDim.x * 8)"));
    assert!(MIX_DEV3_SRC.contains("const uint4 v = *reinterpret_cast<const uint4*>(rowp + c);"));
    assert!(MIX_DEV3_SRC.contains("out[j] = __fdiv_rn(v, __fadd_rn(1.0f, dno_expf(-v)));"));
    // inject は 256 スレッド固定 (dno_mix_inj と同じ刻み・同じ木)。
    assert!(MIX_DEV3_SRC.contains("for (int i = tid; i < ki; i += 256)"));
    assert!(MIX_DEV3_SRC.contains("if (active && (t & 31) == 0) red[t >> 5] = v;"));
    // barrier を分岐で割らない (do_inj はブロックで一様)。
    assert!(
        MIX_DEV3_SRC.contains("const bool do_inj = (wi != 0) && (inj != 0) && (j < hc);"),
        "do_inj に tid 依存が入っている (barrier が分岐する)"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_dev3)     echo \"kernels_mix_dev3.cu|nofmad\""),
        "build_ptx.sh の mix_dev3 が nofmad でない"
    );
    assert!(
        build_ptx_targets_all_text().contains("mix_dev3"),
        "targets_all に mix_dev3 が無い"
    );
}

const MIX_DEV3_SRC: &str = include_str!("../../kernels/kernels_mix_dev3.cu");
