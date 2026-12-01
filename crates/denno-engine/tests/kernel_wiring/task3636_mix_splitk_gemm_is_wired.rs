use crate::*;

// ---------------------------------------------------------------------------
// task 3636: 小さい nt の hc mix down を k 分割する GEMM (`kernels_mix_sk.cu`)
// ---------------------------------------------------------------------------
//
// 19 トークン (turn2) の down は grid (20,1,1) で SM 170 枚を埋めず、
// ncu で 0.02 wave / occupancy 16.67% / 1.43 ms だった。k を 8 分割して
// (20,1,8) にし、部分和を s 昇順で足す。値は丸め順だけが変わる。
#[test]
fn task3636_mix_splitk_gemm_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cu = std::fs::read_to_string(manifest.join("kernels/kernels_mix_sk.cu"))
        .expect("kernels_mix_sk.cu が読めない");
    // entry 名 (Rust 側の module_get_function と同じ)。
    for name in ["dno_mix_sk_q8_0", "dno_mix_sk_reduce"] {
        assert!(
            cu.contains(&format!("__global__ void {name}(")),
            "entry {name} が .cu に無い"
        );
    }
    // 1 ブロック 16 行 x 16 トークン列 (Rust の PF_SPLITK_ROWS = 16)。
    assert!(cu.contains("#define SK_ROWS 16"), "SK_ROWS が 16 でない");
    // 分割は blockIdx.z、部分和は [s][t][row] に書く。
    assert!(
        cu.contains("const int b0 = blockIdx.z * per;"),
        "分割の開始が blockIdx.z でない"
    );
    assert!(
        cu.contains("part[((size_t)blockIdx.z * nt + t) * n_out + row0 + tx]"),
        "部分和のレイアウトが変わった"
    );
    // 縮約は s の昇順 (決定論)。
    assert!(
        cu.contains("for (int s = 0; s < nsplit; ++s)"),
        "reduce が s 昇順でない"
    );
    // build_ptx.sh: target があり、fmad (kernels_gemm と同じ) で作る。
    assert!(
        BUILD_PTX_SH.contains(r#"mix_sk)       echo "kernels_mix_sk.cu|fmad" ;;"#),
        "build_ptx.sh の mix_sk が fmad でない"
    );
    // ホスト側: ゲート (既定 on)・PTX のパス env・分割の形。
    let cuda = cuda_rs();
    assert!(
        cuda.contains(r#"pub const PF_SMALL_SPLITK_ENV: &str = "DENNO_PF_SMALL_SPLITK";"#),
        "ゲート名が無い"
    );
    assert!(
        cuda.contains(r#"Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),"#),
        "PTX のパス差し替えが無い"
    );
    assert!(
        cuda.contains(r#"std::env::var("DENNO_MIX_SK_PTX")"#),
        "DENNO_MIX_SK_PTX が無い"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK_MAX_TOK: usize = 64;"),
        "nt の上限が 64 でない (sn3 の BM と揃える)"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK_NSPLIT: usize = 8;"),
        "分割数が 8 でない"
    );
    // 台帳 (既定 on のゲート) に載っている。
    let audit = std::fs::read_to_string(manifest.join("src/gate_audit.rs"))
        .expect("gate_audit.rs が読めない");
    assert!(
        audit.contains(r#"env: "DENNO_PF_SMALL_SPLITK""#),
        "gate_audit の台帳に無い"
    );
}
