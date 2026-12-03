use crate::*;

const MIX_TCSK_SRC: &str = include_str!("../../kernels/kernels_mix_tcsk.cu");

/// task 4056: hc mix の down / up (Q8_0) を回す k 分割テンソルコア GEMM が
/// 配線されていること (Rust 側のゲート・ミラー定数・縮約の再利用・build_ptx.sh)。
#[test]
fn mix_tcsk_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_tcsk_q8_0\\0\""),
        "cuda/mix.rs が dno_mix_tcsk_q8_0 を読んでいない"
    );
    assert!(
        MIX_TCSK_SRC.contains("__global__ void dno_mix_tcsk_q8_0("),
        "kernels_mix_tcsk.cu にカーネルが無い"
    );
    // タイルの定数は sn3 と同じ (Rust 側のミラーと一致していること)。
    for line in [
        "#define TCSK_BM 64",
        "#define TCSK_BN 64",
        "#define TCSK_BK 32",
        "#define TCSK_LD 40",
        "#define TCSK_THREADS 256",
    ] {
        assert!(MIX_TCSK_SRC.contains(line), "{line} が無い");
    }
    for line in [
        "pub(crate) const PF_TCSK_BM: usize = 64;",
        "pub(crate) const PF_TCSK_BN: usize = 64;",
        "pub(crate) const PF_TCSK_MAX_SPLIT: usize = 8;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    // k 分割は blockIdx.z、部分和は [z][m][n] の f32。
    assert!(
        MIX_TCSK_SRC.contains("const int b0 = blockIdx.z * per;"),
        "k 範囲の始点が blockIdx.z でない"
    );
    assert!(
        MIX_TCSK_SRC.contains("part + (size_t)blockIdx.z * nt * n_out"),
        "部分和のレイアウトが変わった"
    );
    // 重みは 16 レーンで 32 バイト (量子ブロック 1 個) を連続に読む
    // (t4056b の ncu が 1 バイト読み = 過剰セクタ 71% と出したため)。
    assert!(
        MIX_TCSK_SRC.contains("const int c2 = (lane & 15) << 1;"),
        "重みの連続読みのレーン割りが変わった"
    );
    // 縮約は kernels_mix_sk.cu の `dno_mix_sk_reduce` をそのまま使う (s 昇順)。
    assert!(
        cuda_rs().contains("let red = mix_sk_kernels().ok_or_else"),
        "縮約に dno_mix_sk_reduce を使っていない"
    );
    // 既定 on のゲート (lab t4056e で採択)。
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_PF_MIX_TCSK\")"),
        "ゲート DENNO_PF_MIX_TCSK を読んでいない"
    );
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_MIX_TCSK_PTX\")"),
        "PTX パス DENNO_MIX_TCSK_PTX を読んでいない"
    );
    // build_ptx.sh: spec 行と targets_all の末尾。
    assert!(
        BUILD_PTX_SH.contains("mix_tcsk)     echo \"kernels_mix_tcsk.cu|fmad|compute_90\""),
        "build_ptx.sh の mix_tcsk の spec 行が変わった"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("mix_tcsk"),
        "build_ptx.sh の targets_all に mix_tcsk が無い: {targets}"
    );
    // gate_audit の既定 on 台帳に載っている。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_MIX_TCSK\""),
        "gate_audit に DENNO_PF_MIX_TCSK の行が無い"
    );
}
