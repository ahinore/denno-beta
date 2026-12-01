use crate::*;

/// task 3502: bf16 だけの decode KV ミラー (`DENNO_DEC_KV_BF16_ONLY`) の配線。
///
/// GPU 無しでは走らせられないので契約だけを固定する:
/// - ゲート名と波数の値 env が台帳に載っている (kernel_invariants の分類漏れ防止)、
/// - bf16-only が bf16 のミラー (dec6) を有効にし、prefill で bf16 を手放す、
/// - 分割は文脈長と SM 数から選び、16 B ロードのカーネルへ渡る。
#[test]
fn dec_kv_bf16_only_wiring() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_attn_dec6.cu"))
        .expect("kernels_attn_dec6.cu が無い");
    // 16 B (uint4) のロードで K/V を読む。
    assert!(cu.contains("const uint4 kx"), "K が 16 B ロードでない");
    assert!(cu.contains("const uint4 vx"), "V が 16 B ロードでない");

    let attn = cuda_rs();
    for s in [
        "DENNO_DEC_KV_BF16_ONLY",
        "DENNO_DEC_KV_BF16_WAVES",
        "fn parse_dec_kv_bf16_only(",
        "fn parse_dec_kv_bf16_waves(",
        "fn dec_kv_bf16_only_on(",
        "fn kv_bf16_effective(",
        "fn dec_bf16_only_chunk(",
        "dec6_only_log(",
        "gemv_sm_count()",
    ] {
        assert!(attn.contains(s), "cuda 側に {s} が無い");
    }
    // bf16 の選択と prefill の手放しが新しい実効ゲートを通っている。
    assert!(
        attn.contains("let kv_bf16 = kv_bf16_effective()"),
        "bf16 の選択が kv_bf16_effective でない"
    );
    let stage = attn
        .find("pub(crate) fn q4_attn_mirror_stage_dev(")
        .expect("stage_dev が無い");
    let body = &attn[stage..stage + 4000];
    let gate = body
        .find("if dec_kv_bf16_only_on()")
        .expect("prefill で bf16 を手放していない");
    let grow = body.find("let new_cap").expect("cap の計算が無い");
    assert!(gate < grow, "bf16 の手放しが f32 の確保より後ろにある");
    assert!(
        body[gate..].contains("m.k16[l] = None") && body[gate..].contains("m.v16[l] = None"),
        "bf16 のミラーを解放していない"
    );

    // 2 段 combine: .cu の定義と PTX の引数 (7 本)、ホストの配線。
    let cu4 = std::fs::read_to_string(dir.join("kernels_attn_dec4.cu"))
        .expect("kernels_attn_dec4.cu が無い");
    assert!(
        cu4.contains("extern \"C\" __global__ void dno_attn_flashdec_cbg_chunk("),
        "dno_attn_flashdec_cbg_chunk の定義が無い"
    );
    let ptx4 = std::fs::read_to_string(dir.join("kernels_attn_dec4.ptx"))
        .expect("kernels_attn_dec4.ptx が無い");
    let m4 = ptx_kernels(&ptx4);
    assert_eq!(
        m4.get("dno_attn_flashdec_cbg_chunk"),
        Some(&7),
        "cbg_chunk の引数 (PTX 再生成が必要)"
    );
    assert_eq!(
        m4.get("dno_attn_flashdec_cbg"),
        Some(&6),
        "cbg の引数が変わった"
    );
    for s in [
        "DENNO_DEC_KV_BF16_CHUNK",
        "FCBG_CHUNK_NARGS",
        "fn fcbg_chunk_kernels(",
        "dno_attn_flashdec_cbg_chunk",
        "s.part2",
    ] {
        assert!(cuda_rs().contains(s), "cuda 側に {s} が無い");
    }

    let audit = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gate_audit.rs"),
    )
    .expect("gate_audit.rs が読めない");
    for s in [
        "\"DENNO_DEC_KV_BF16_ONLY\"",
        "\"DENNO_DEC_KV_BF16_WAVES\"",
        "\"DENNO_DEC_KV_BF16_CHUNK\"",
        "crate::cuda::dec_kv_bf16_only_on",
    ] {
        assert!(audit.contains(s), "gate_audit に {s} が無い");
    }
}
