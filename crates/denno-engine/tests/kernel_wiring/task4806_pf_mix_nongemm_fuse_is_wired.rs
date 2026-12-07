// ---------------------------------------------------------------------------
// task 4722: prefill hc mix の末尾 3 段 (mixed / inject / inject の 1/hc) を
// 1 起動に畳む `DENNO_PF_MIX_NON_GEMM_FUSE` (既定 off) の配線。
//
// カーネルは `kernels_mix_nongemm.cu` の `dno_pf_mix_nongemm_fuse` 1 本で、
// ホストは `cuda/mix.rs` の `pf_mix` が mixed 段と inject 段の代わりに撃つ。
// PTX は lab (`PTX=mix_nongemm`) が生成して commit する。未生成のときは
// 従来の 2 段へ落ちるので、ここでは**ソースの配線**だけを検査する。
// ---------------------------------------------------------------------------

use crate::*;

/// 1. ゲートの器と env 名、形の門番。
#[test]
fn task4722_mix_nongemm_gate_is_wired() {
    let mix = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cuda/mix.rs"),
    )
    .expect("src/cuda/mix.rs が読める");
    assert!(
        mix.contains("fn pf_mix_nongemm_from_value("),
        "DENNO_PF_MIX_NON_GEMM_FUSE の解釈関数が無い"
    );
    assert!(
        mix.contains("fn pf_mix_nongemm_on("),
        "DENNO_PF_MIX_NON_GEMM_FUSE のゲート関数が無い"
    );
    assert!(
        mix.contains("std::env::var(\"DENNO_PF_MIX_NON_GEMM_FUSE\")"),
        "mix.rs が DENNO_PF_MIX_NON_GEMM_FUSE を読んでいない"
    );
    assert!(
        mix.contains("fn pf_mix_nongemm_ok("),
        "形の門番 pf_mix_nongemm_ok が無い"
    );
    // 発火の証拠 (カウンタ) と、従来の 2 段を消さずに分岐していること。
    assert!(
        mix.contains("PF_MIX_NONGEMM_CALLS.fetch_add("),
        "発火カウンタを増やしていない"
    );
    assert!(
        mix.contains("mix_nongemm_kernels()"),
        "PTX ローダを呼んでいない"
    );
    assert!(
        mix.contains("pf_mix_kprof::begin(pf_mix_kprof::INJ);"),
        "従来の inject 段 (fail open の落とし先) が消えている"
    );
}

/// 2. `.cu` の前提とホストの定数が一致すること。
#[test]
fn task4722_mix_nongemm_kernel_and_host_agree() {
    let cu = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_nongemm.cu"),
    )
    .expect("kernels/kernels_mix_nongemm.cu が読める");
    let mix = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cuda/mix.rs"),
    )
    .expect("src/cuda/mix.rs が読める");
    for (cu_def, host_def, value) in [
        ("#define MXF_THREADS ", "const PF_MIX_NONGEMM_THREADS: usize = ", "256"),
        ("#define MXF_MAX_HC ", "const PF_MIX_NONGEMM_MAX_HC: usize = ", "8"),
    ] {
        assert!(
            cu.contains(&format!("{cu_def}{value}")),
            "カーネル側の {cu_def}{value} が変わっている"
        );
        assert!(
            mix.contains(&format!("{host_def}{value};")),
            "ホスト側の {host_def}{value} が変わっている"
        );
    }
    assert!(
        cu.contains("dno_pf_mix_nongemm_fuse("),
        "第 1 段のエントリ名が変わっている"
    );
    assert!(
        cu.contains("dno_pf_mix_nongemm_red("),
        "第 2 段 (部分和の縮約) のエントリ名が変わっている"
    );
    assert!(
        mix.contains("b\"dno_pf_mix_nongemm_red\\0\""),
        "ホストが第 2 段を引いていない"
    );
    // -fmad=false (1 積和 1 丸め) で作ること。
    let build = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/build_ptx.sh"),
    )
    .expect("kernels/build_ptx.sh が読める");
    assert!(
        build.contains("mix_nongemm)  echo \"kernels_mix_nongemm.cu|nofmad\""),
        "build_ptx.sh の mix_nongemm が -fmad=false でない"
    );
    assert!(
        build.contains("    mix_nongemm\n"),
        "build_ptx.sh の targets_all に mix_nongemm が無い"
    );
}

/// 3. 台帳 (env / gate_audit / docs) に載っていること。
#[test]
fn task4722_mix_nongemm_is_in_the_ledgers() {
    let gates = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/env_gates.rs"),
    )
    .expect("src/env_gates.rs が読める");
    assert!(
        gates.contains("\"DENNO_PF_MIX_NON_GEMM_FUSE\","),
        "KNOWN_ENV_GATES に DENNO_PF_MIX_NON_GEMM_FUSE が無い"
    );
    // ASCII 昇順 (`KPROF` < `NON_GEMM` < `NORMP`)。
    let k = gates
        .find("\"DENNO_PF_MIX_KPROF\",")
        .expect("MIX_KPROF");
    let n = gates
        .find("\"DENNO_PF_MIX_NON_GEMM_FUSE\",")
        .expect("MIX_NON_GEMM_FUSE");
    let nor = gates.find("\"DENNO_PF_MIX_NORMP\",").expect("MIX_NORMP");
    assert!(k < n && n < nor, "KNOWN_ENV_GATES の並びが ASCII 昇順でない");
    // 既定 on の台帳 (PTX 付き) に居ること。既定 off の台帳には入れない。
    #[cfg(feature = "cuda")]
    {
        let on_at = GATE_AUDIT_SRC
            .find("pub const DEFAULT_ON_GATES")
            .expect("DEFAULT_ON_GATES");
        let opt_at = GATE_AUDIT_SRC
            .find("pub const OPT_IN_PTX_GATES")
            .expect("OPT_IN_PTX_GATES");
        let at = GATE_AUDIT_SRC
            .find("env: \"DENNO_PF_MIX_NON_GEMM_FUSE\",")
            .expect("gate_audit に DENNO_PF_MIX_NON_GEMM_FUSE が無い");
        assert!(on_at < at && at < opt_at, "既定 on の台帳に居ない");
        assert!(
            !GATE_AUDIT_SRC.contains("parse: crate::cuda::pf_mix_nongemm_from_value,"),
            "既定 off の台帳にも載っている"
        );
        assert!(
            GATE_AUDIT_SRC.contains("ptx: \"kernels_mix_nongemm.ptx\","),
            "PTX の名前が台帳に無い"
        );
        assert!(
            GATE_AUDIT_SRC.contains("on: crate::cuda::pf_mix_nongemm_on,"),
            "gate_audit の on が pf_mix_nongemm_on でない"
        );
        assert!(
            GATE_AUDIT_SRC.contains(
                "entries: &[\"dno_pf_mix_nongemm_fuse\", \"dno_pf_mix_nongemm_red\"],"
            ),
            "エントリの台帳が 2 本でない"
        );
    }
    let doc = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/ENV_GATES.md"),
    )
    .expect("docs/ENV_GATES.md が読める");
    assert!(
        doc.contains("`DENNO_PF_MIX_NON_GEMM_FUSE`"),
        "docs/ENV_GATES.md に DENNO_PF_MIX_NON_GEMM_FUSE が無い (gen-env-gates を回す)"
    );
}
