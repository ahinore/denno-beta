use crate::*;

/// task 4460: k 分割 GEMM (`dno_mix_sk_q8_0`) の共有メモリ行 stride を
/// 32 -> 33 にした版 (`dno_mix_sk_q8_0p`) とゲート `DENNO_DEC_MIX_OPT3` の配線。
///
/// 見るのは 6 点。(1) `.cu` にパディング版があり、stride が 33 で、積和の式が
/// 従来版と同一 (値がビット一致することの根拠)。(2) ホストが PTX から
/// そのエントリを引く。(3) 起動サイト 2 箇所 (`pf_small_splitk2_launch` と
/// 一般 GEMM 経路) が同じ選択関数を通る。(4) ゲートは既定 off・`bool_or` 形式。
/// (5) 台帳 (`env_gates`) と監査 (`gate_audit`) に登録されている。
/// (6) 発火の証拠の行 (`[mix-opt3]`) が gpu_report + serve_flash に出る。
#[test]
fn task4460_dec_mix_opt3_is_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cu = std::fs::read_to_string(root.join("kernels/kernels_mix_sk.cu"))
        .expect("kernels_mix_sk.cu が読めない");
    let mix = std::fs::read_to_string(root.join("src/cuda/mix.rs")).expect("mix.rs が読めない");
    let envs =
        std::fs::read_to_string(root.join("src/env_gates.rs")).expect("env_gates.rs が読めない");
    let gate =
        std::fs::read_to_string(root.join("src/gate_audit.rs")).expect("gate_audit.rs が読めない");
    let report =
        std::fs::read_to_string(root.join("src/gpu_report.rs")).expect("gpu_report.rs が読めない");
    let serve = std::fs::read_to_string(root.join("../denno-cli/src/serve_flash.rs"))
        .expect("serve_flash.rs が読めない");

    // 1. `.cu`: パディング版のエントリと stride 33。
    assert!(
        cu.contains("extern \"C\" __global__ void dno_mix_sk_q8_0p("),
        "kernels_mix_sk.cu に dno_mix_sk_q8_0p が無い"
    );
    assert_eq!(
        cu_kernel_nargs(&cu, "dno_mix_sk_q8_0p"),
        8,
        "パディング版の引数の数が従来版 (8) と違う"
    );
    assert!(
        cu.contains("sW[r * (32 + 1) + j]") && cu.contains("sW + tx * (32 + 1)"),
        "パディング版の stride が 33 になっていない"
    );
    // 積和は従来版と同じ式 (fmaf の 1 本)。値のビット一致の根拠。
    let body_p = cu
        .split("dno_mix_sk_q8_0p(")
        .nth(1)
        .expect("パディング版の本体が無い");
    assert!(
        body_p.contains("for (int j = 0; j < 32; ++j) a = fmaf(wr[j], xb[j], a);"),
        "パディング版の積和が従来版と違う"
    );
    assert!(
        body_p.contains("part[((size_t)blockIdx.z * nt + t) * n_out + row0 + tx] = acc[g];"),
        "パディング版の部分和の書き先が従来版と違う"
    );

    // 2. ホスト: PTX から引く (無ければ null = 静かに従来版へ)。
    assert!(
        mix.contains("b\"dno_mix_sk_q8_0p\\0\""),
        "mix.rs が dno_mix_sk_q8_0p を PTX から引いていない"
    );
    assert!(
        mix.contains("sk_p: CUfunction"),
        "MixSkKernels に sk_p が無い"
    );

    // 3. 起動サイト: 2 箇所とも `mix_sk_pick` を通る (共有メモリのサイズも一緒に選ぶ)。
    assert_eq!(
        mix.matches("let (sk_fn, sk_smem) = mix_sk_pick(fns);")
            .count(),
        2,
        "mix_sk_pick を通る起動サイトが 2 箇所でない"
    );
    assert!(
        mix.contains("pub(crate) fn mix_sk_pick(fns: &MixSkKernels) -> (CUfunction, u32) {"),
        "mix_sk_pick が無い"
    );
    assert!(
        mix.contains("MIX_SK_ROW_STRIDE * 4) as u32"),
        "パディング版の動的共有メモリ (16 x 33 x 4) を渡していない"
    );

    // 4. ゲート: 既定 off・`bool_or` 形式。
    for s in [
        "pub fn dec_mix_opt3_from_value(v: Option<&str>) -> bool {",
        "denno_telemetry::env_parse::bool_or(v, false)",
        "pub fn dec_mix_opt3_on() -> bool {",
        "pub fn dec_mix_opt3_line() -> Option<String> {",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }

    // 5. 台帳と監査。
    assert!(
        envs.contains("\"DENNO_DEC_MIX_OPT3\","),
        "env_gates.rs の KNOWN_ENV_GATES に OPT3 が無い"
    );
    assert!(
        envs.contains("(\"DENNO_DEC_MIX_OPT3\", \"off\")"),
        "env_gates.rs の既定台帳に OPT3 が無い"
    );
    assert!(
        gate.contains("env: \"DENNO_DEC_MIX_OPT3\","),
        "gate_audit.rs の DEFAULT_OFF_GATES に OPT3 が無い"
    );
    assert!(
        gate.contains("parse: crate::cuda::dec_mix_opt3_from_value,"),
        "gate_audit.rs の parse が繋がっていない"
    );

    // 6. 発火の証拠の行 (gpu_report + serve_flash)。
    assert!(
        report.contains("crate::cuda::dec_mix_opt3_line()"),
        "gpu_report が OPT3 の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_mix_opt3_line()"),
        "serve_flash が OPT3 の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_mix_opt3_reset();"),
        "serve_flash が OPT3 の積算を戻していない"
    );
}

/// ゲートの解釈 (既定 off、明示的な真値だけ on) と、発火の計数の初期値。
#[test]
fn task4460_dec_mix_opt3_parses_off_by_default() {
    #[cfg(feature = "cuda")]
    {
        use denno_engine::cuda::{dec_mix_opt3_from_value, mix_sk_p_hits};
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("false"),
            Some("no"),
            Some(" OFF "),
        ] {
            assert!(!dec_mix_opt3_from_value(off), "{off:?} で on になった");
        }
        for on in [
            Some("1"),
            Some("on"),
            Some("true"),
            Some("yes"),
            Some(" ON "),
        ] {
            assert!(dec_mix_opt3_from_value(on), "{on:?} で off のまま");
        }
        // カウンタは 0 から始まる (発火していないのに行が出ない)。
        assert_eq!(mix_sk_p_hits(), 0, "起動直後の計数が 0 でない");
    }
}
