use crate::*;

/// task 3611: 2 block/SM 版の GDN スキャン (`dno_gdn_c64_scan_lite`) の配線。
///
/// 99,840 B のパディング版は 1 block/SM で、ブロック 192 が SM 170 枚に対して
/// 1.13 ウェーブ = 22 ブロックが 2 ウェーブ目に落ちる (lab t3541b の ncu)。
/// 42,496 B 版が本当に 2 block/SM で撃たれることを、ホストの smem 見積りと
/// .cu の #define の一致で固定する (t3541 は黙って無パディング版へ落ちていた)。
#[test]
fn task3611_gdn_pf_c64_scan_lite_is_wired() {
    let cuda = cuda_rs();
    let src = include_str!("../../kernels/kernels_gdn_pf_c64.cu");
    assert!(
        src.contains("dno_gdn_c64_scan_lite"),
        "2 block/SM 版の entry が .cu に無い"
    );
    assert!(
        src.contains("c64_scan_lite_body("),
        "2 block/SM 版の本体が .cu に無い"
    );
    assert!(
        cuda.contains("b\"dno_gdn_c64_scan_lite\\0\""),
        "cuda/ が dno_gdn_c64_scan_lite を読んでいない"
    );
    assert_eq!(
        cu_kernel_nargs(src, "dno_gdn_c64_scan_lite"),
        15,
        "scan_lite の引数 (無パディング版と同じ)"
    );
    assert!(
        src.contains("#define C64_SCAN_SMEM_C64_LITE 42496"),
        "smem の #define が 42,496 B でない"
    );
    // ホスト側の見積りが .cu の #define と一致する。
    assert!(
        cuda.contains("pub(crate) fn c64_scan_smem_bytes_lite(chunk: usize) -> usize {"),
        "ホストの c64_scan_smem_bytes_lite が無い"
    );
    assert!(
        cuda.contains("\"DENNO_PF_GDN_C64_SMEM2\""),
        "SMEM2 の env が無い"
    );
    assert!(
        cuda.contains("pub const DEFAULT_GDN_C64_SMEM2: bool = true;"),
        "SMEM2 の既定が on でない (task 3611 の採否)"
    );
    // 既定 on の台帳 (gate_audit) に載っている (PTX 欠けを起動時に WARN する)。
    let audit_src = include_str!("../../src/gate_audit.rs");
    assert!(
        audit_src.contains("env: \"DENNO_PF_GDN_C64_SMEM2\""),
        "DENNO_PF_GDN_C64_SMEM2 が既定 on の台帳に無い"
    );
    assert!(
        audit_src.contains("entries: &[\"dno_gdn_c64_scan_lite\"]"),
        "台帳の entry が lite でない"
    );
    // 選択はゲート越しで、落ちたらパディング版 -> 無パディング版の順。
    for s in [
        "Some(f) if gdn_pf_c64_smem2_on() =>",
        "Some(f) if gdn_pf_c64_pad_on() =>",
    ] {
        assert!(cuda.contains(s), "cuda/ に {s} が無い");
    }
    // どの実体で撃ったかを出す (黙って落ちるのを防ぐ)。
    assert!(
        cuda.contains("[gdn-pf-c64] scan の実体: {scan_kind}"),
        "scan の実体のログが無い"
    );
    // K/Q/W'/G を共有メモリへ写していない (smem を 56 KB 減らした本体)。
    let body_at = src.find("c64_scan_lite_body(").expect("本体");
    let body = &src[body_at..];
    for gone in ["sK[", "sQ[", "sW[", "sG["] {
        assert!(
            !body.contains(gone),
            "2 block/SM 版が {gone} を共有メモリに持っている"
        );
    }
}
