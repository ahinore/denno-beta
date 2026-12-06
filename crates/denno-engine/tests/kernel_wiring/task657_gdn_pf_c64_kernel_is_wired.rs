use crate::*;

/// task 657: 3 パス版 GDN スキャン (`kernels_gdn_pf_c64.cu`) の配線。
///
/// 値 (丸めが wy5 と違うこと・誤差の桁) は `src/cuda/gdn.rs` の数値ミラー
/// (`gdn_c64_mirror_tests`) と lab の段の時間 / md5 の担当。ここでは
/// **ホストと .cu の契約** (カーネル名 / 引数の個数 / 定数 / smem / build_ptx.sh)
/// だけを固定する。
#[test]
fn task657_gdn_pf_c64_kernel_is_wired() {
    let cuda = cuda_rs();
    let src = include_str!("../../kernels/kernels_gdn_pf_c64.cu");
    for name in ["dno_gdn_c64_pre", "dno_gdn_c64_wy", "dno_gdn_c64_scan"] {
        assert!(src.contains(name), "{name} が無い");
        assert!(
            cuda.contains(&format!("b\"{name}\\0\"")),
            "cuda/ が {name} を読んでいない"
        );
    }
    // 引数の個数 (ホストの launch と一致)。
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_c64_pre"), 23, "pre の引数");
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_c64_wy"), 14, "wy の引数");
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_c64_scan"), 15, "scan の引数");
    // task 3541: パディング版 (同じ引数、同じ本体のテンプレート)。
    assert!(
        src.contains("dno_gdn_c64_scan_pad"),
        "パディング版の entry が .cu に無い"
    );
    assert!(
        cuda.contains("b\"dno_gdn_c64_scan_pad\\0\""),
        "cuda/ が dno_gdn_c64_scan_pad を読んでいない"
    );
    assert_eq!(
        cu_kernel_nargs(src, "dno_gdn_c64_scan_pad"),
        15,
        "scan_pad の引数 (無パディング版と同じ)"
    );
    // 本体は 1 本のテンプレートで、2 つの entry がそれを呼ぶ (式の二重管理を避ける)。
    assert!(
        src.contains("c64_scan_body<false>(") && src.contains("c64_scan_body<true>("),
        "テンプレートの実体化が 2 本でない"
    );
    for line in [
        "#define C64_DK 128",
        "#define C64_DV 32",
        "#define C64_VBLOCKS 4",
        "#define C64_DCONV 4",
        "#define C64_CS 3",
        "#define C64_PRE_THREADS 128",
        "#define C64_WY_THREADS 256",
        "#define C64_SCAN_THREADS 256",
        "#define C64_WY_SMEM_C64 99072",
        "#define C64_SCAN_SMEM_C64 98816",
        "#define C64_SCAN_SMEM_C64_PAD 99840",
    ] {
        assert!(src.contains(line), "{line} が無い");
    }
    // ホスト側の定数と見積り (kernel_invariants が .cu の #define と突き合わせる)。
    assert!(
        cuda.contains("pub(crate) const GDN_C64_DK: usize = 128;"),
        "GDN_C64_DK が 128 でない"
    );
    assert!(
        cuda.contains("pub(crate) const GDN_C64_DV: usize = 32;"),
        "GDN_C64_DV が 32 でない"
    );
    assert!(
        cuda.contains("pub(crate) const GDN_C64_VBLOCKS: usize = 4;"),
        "GDN_C64_VBLOCKS が 4 でない"
    );
    // ゲートは task 3536 から既定 on。両方の env 名が実装にあること。
    assert!(cuda.contains("\"DENNO_PF_GDN_C64\""), "C64 の env が無い");
    assert!(cuda.contains("\"DENNO_PF_GDN_C32\""), "C32 の env が無い");
    assert!(
        cuda.contains("pub const DEFAULT_GDN_C64: bool = true;"),
        "C64 が既定 on でない (task 3536 の採否)"
    );
    assert!(
        cuda.contains("pub const DEFAULT_GDN_C64: bool = true;")
            && cuda.contains("Some(s) if s.is_empty() => DEFAULT_GDN_C64"),
        "空文字が既定 (on) に落ちない"
    );
    // 既定 on の台帳 (gate_audit) に載っている (PTX 欠けを起動時に WARN する)。
    let audit_src = include_str!("../../src/gate_audit.rs");
    assert!(
        audit_src.contains("env: \"DENNO_PF_GDN_C64\""),
        "DENNO_PF_GDN_C64 が既定 on の台帳に無い"
    );
    assert!(
        audit_src.contains("ptx: \"kernels_gdn_pf_c64.ptx\""),
        "台帳が c64 の PTX を見ていない"
    );
    assert!(
        cuda.contains("let pf_scan_c64 = if gdn_pf_c64_any_on()"),
        "選択が gdn_pf_c64_any_on() でゲートされていない"
    );
    // 起動は pre -> wy -> scan の 3 本 (grid は (nk+nv, nchunks) / (nv, nchunks) /
    // (nv, VBLOCKS))。
    for s in [
        "((nk + nv) as u32, nchunks as u32, 1)",
        "(nv as u32, nchunks as u32, 1)",
        // task 4387: パス 3 の y 次元は選択 (opt3 なら 8 / それ以外は 4) で決まる。
        "(nv as u32, scan_vblocks as u32, 1)",
        "let nchunks = nt.div_ceil(pf_c64_chunk);",
    ] {
        assert!(cuda.contains(s), "cuda/ に {s} が無い");
    }
    // 作業域は 10 本 (qn/kn/vn/lam/rlm/b/eg/w/u/g)。
    assert!(
        cuda.contains("fn c64_ptrs(&self) -> [CUdeviceptr; 10]"),
        "c64_ptrs が 10 本でない"
    );
    // build_ptx.sh の target (bf16 mma なので compute_90)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_c64)   echo \"kernels_gdn_pf_c64.cu|fmad|compute_90\""),
        "build_ptx.sh の gdn_pf_c64 が fmad/compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gdn_pf_c64"),
        "targets_all に gdn_pf_c64 が無い"
    );
}
