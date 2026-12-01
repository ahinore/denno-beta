use crate::*;

/// scan 第 2 版の前提 (dk=dv=128 / 4 レーン / 512 スレッド) と起動。
#[test]
fn gdn_scan2_kernel_is_wired() {
    assert!(
        GDN_SCAN2_SRC.contains("#define DNO_S2_DK 128"),
        "scan2 の dk 前提が無い"
    );
    assert!(
        GDN_SCAN2_SRC.contains("#define DNO_S2_NS 32"),
        "scan2 の 1 レーン行数 (32) が無い"
    );
    // 状態はレジスタ (固定長配列 + 全展開)。
    assert!(
        GDN_SCAN2_SRC.contains("float S[DNO_S2_NS];"),
        "scan2 の状態がレジスタ配列でない"
    );
    assert!(
        GDN_SCAN2_SRC.contains("__shfl_down_sync(0xffffffffu, v, 1, 4)")
            && GDN_SCAN2_SRC.contains("__shfl_down_sync(0xffffffffu, v, 2, 4)"),
        "scan2 の 4 レーン縮約が無い"
    );
    assert!(
        GDN_SCAN2_SRC.contains("const int c = t >> 2;") && GDN_SCAN2_SRC.contains("const int lane = t & 3;"),
        "scan2 のスレッド割り当て (列 = t/4、レーン = t%4) が変わった"
    );
    let p = kernel_params(GDN_SCAN2_SRC, "dno_gdn_scan_sig2");
    assert_eq!(p.len(), 23, "scan2 の引数が 23 本でない: {}", p.len());
    // ホスト側: dk == dv == 128 のときだけ選び、block は 4*dk。
    let pick = fn_body(cuda_rs(), "fn gdn_scan_pick(");
    assert!(
        pick.contains("dk == 128 && dv == 128"),
        "scan2 の形の門番が無い"
    );
    assert!(
        pick.contains("return (f, (4 * dk) as u32);"),
        "scan2 の block が 4*dk でない"
    );
    assert!(
        cuda_rs().contains(r#"if ptx_entry_params(&text, "dno_gdn_scan_sig2") != Some(23)"#),
        "scan2 の ABI 検査が無い"
    );
    assert!(
        cuda_rs().contains("(scan_thr, 1, 1),"),
        "起動が scan_thr を使っていない"
    );
    // ゲートは lab t184a の採否で既定 on。
    assert!(
        cuda_rs().contains("const GDN_SCAN2_DEFAULT: bool = true;"),
        "scan2 が既定 on でない (lab t184a で採否 yes)"
    );
    let gate = fn_body(cuda_rs(), "fn gdn_scan2_from_value(");
    assert!(
        gate.contains(r#""0" | "false" | "off" | "no""#),
        "scan2 の真理値表に明示 off が無い"
    );
    assert!(
        BUILD_PTX_SH.contains(r#"gdn_scan2)    echo "kernels_gdn_scan2.cu|nofmad" ;;"#),
        "build_ptx.sh の gdn_scan2 が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gdn_scan2"),
        "targets_all に gdn_scan2 が無い: {targets}"
    );
}

const GDN_SCAN2_SRC: &str = include_str!("../../kernels/kernels_gdn_scan2.cu");
