use crate::*;

/// task 3666: 小さい nt の一般の Q8_0 射影 (ssm qkv/z/out、shared) の k 分割。
///
/// mix down 用の `dno_mix_sk_q8_0` をそのまま一般の GEMM に使うので、.cu は
/// 増えない。ここでは「ゲート・計画・2 つの配線・台帳」の字面を固定する。
#[test]
fn task3666_small_splitk2_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cuda = cuda_rs();
    assert!(
        cuda.contains(r#"pub const PF_SMALL_SPLITK2_ENV: &str = "DENNO_PF_SMALL_SPLITK2";"#),
        "ゲート名が無い"
    );
    assert!(
        cuda.contains("pub(crate) fn pf_splitk2_plan(nt: usize, k: usize, n: usize) -> Option<usize>"),
        "計画関数が無い"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK2_MAX_BLOCKS: usize = 170;"),
        "SM 数の上限が 170 でない"
    );
    // 配線: gguf_gemm_dev_launch (ssm の qkv/z/out) と pf2_gemm_shared (shared)。
    assert!(
        cuda.contains("if matches!(ty, T::Q8_0)\n        && pf_small_splitk2_gemm(ctx, wptr, xptr, optr, nt, n_in, n_out)?"),
        "gguf_gemm_dev_launch に配線が無い"
    );
    assert!(
        cuda.contains("&& super::pf_small_splitk2_gemm(ctx, w, x, y, nt, n_in, n_out)?"),
        "pf2_gemm_shared に配線が無い"
    );
    // ホスト側 GEMM (moe_gemm_dev) にも同じ配線がある。
    assert!(
        cuda.contains("crate::cuda::pf_small_splitk2_launch("),
        "moe_gemm_dev に配線が無い"
    );
    // 既定は on (明示的な偽値だけ off)。
    assert!(
        cuda.contains(r#"Some(s) => !matches!(s.as_str(), "0" | "off" | "false" | "no" | "")"#),
        "既定 on の解釈が変わった"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK2_MAX_TOK: usize = 128;"),
        "nt の上限が 128 でない"
    );
    let audit = std::fs::read_to_string(manifest.join("src/gate_audit.rs"))
        .expect("gate_audit.rs が読めない");
    assert!(
        audit.contains(r#"env: "DENNO_PF_SMALL_SPLITK2""#),
        "gate_audit の台帳に無い"
    );
}
