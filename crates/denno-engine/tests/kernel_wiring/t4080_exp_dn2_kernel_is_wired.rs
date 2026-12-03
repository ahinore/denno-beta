use crate::*;

// task 4080: decode expert GEMV の down 側 (IQ4_NL) を 2 行 / warp で回す版
// (`kernels_exp_iq_dn2.cu` の `dno_exp_gemv_iq4nl_x2`、ゲート `DENNO_DEC_EXP_DN2`)。
//
// 既存の down カーネル (2 レーン / 32 要素ブロック = k=640 でレーン利用率 62.5%) を
// 8 レーン / ブロック + 2 行 / warp に変える。引数は既存と同じ 8 本。

const DN2_SRC: &str = include_str!("../../kernels/kernels_exp_iq_dn2.cu");

/// エントリ名と引数 8 本 (既存カーネルと同じ ABI)。
#[test]
fn exp_dn2_kernel_is_wired() {
    assert_eq!(
        kernel_params(DN2_SRC, "dno_exp_gemv_iq4nl_x2"),
        vec![
            "wptrs", "xbase", "obase", "seg", "nseg", "n_in", "n_out", "row_bytes"
        ],
        "引数が既存の down カーネルと違う"
    );
    // 2 行 / warp (8 行 / 128 スレッド) とレーン割り当ての定数。
    for s in [
        "#define DN2_ROWS 8",
        "#define DN2_WARPS 4",
        "#define DN2_LANES_PER_BLK 8",
        "#define DN2_ELEMS 4",
        "const int g = lane & (DN2_LANES_PER_BLK - 1);",
        "const int bi = lane >> 3;",
        "const int rowA = (int)blockIdx.x * DN2_ROWS + 2 * warp;",
        "const int rowB = rowA + 1;",
    ] {
        assert!(DN2_SRC.contains(s), "dn2 カーネルに {s} が無い");
    }
    // x は 1 レーン 1 本の float4 (16 B)、重みは qs 4 バイト (u32) + d。
    for s in [
        "__ldg(reinterpret_cast<const float4*>(x + (size_t)blk * 32u + (size_t)g * 4u))",
        "const unsigned char* q = blk + 2 + 4 * (g & 3);",
        "const bool hi = g >= 4;",
        "const int sh = hi ? 4 : 0;",
    ] {
        assert!(DN2_SRC.contains(s), "dn2 カーネルに {s} が無い");
    }
    // IQ4_NL のニブル配置 (バイト i = 要素 i / i+16) を取り違えていないこと。
    assert!(
        DN2_SRC.contains("要素 i+16 (上位ニブル)"),
        "ニブル配置のコメントが無い (バイト i = 要素 i / i+16)"
    );
    // 2 行ぶんの出力を別々に書く (取り違えの防止)。
    assert!(DN2_SRC.contains("out[rowA] = sa;"), "rowA を書いていない");
    assert!(DN2_SRC.contains("out[rowB] = sb;"), "rowB を書いていない");
    // 表は既存と同じ 16 バイトの kv 表だけを shared に置く。
    assert!(
        DN2_SRC.contains("sh_kv[i] = dno_kvalues_iq4nl[i];"),
        "kv 表を shared に置いていない"
    );
    // build_ptx.sh の target (fmad) と targets_all の位置。
    assert!(
        BUILD_PTX_SH.contains("exp_iq_dn2)   echo \"kernels_exp_iq_dn2.cu|fmad\""),
        "build_ptx.sh に exp_iq_dn2 (fmad) が無い"
    );
    assert!(
        build_ptx_targets_all_text().contains("mix_inj3 exp_iq_dn2 mix_upmix_q8"),
        "targets_all の exp_iq_dn2 の位置が想定と違う"
    );
}

/// ゲートと配線 (既定 off、差し替えるスロットは IQ4_NL、起動形は 8 行 / ブロック)。
#[test]
fn exp_dn2_gate_is_wired() {
    let gates = denno_engine::env_gates::KNOWN_ENV_GATES;
    for name in [
        "DENNO_DEC_EXP_DN2",
        "DENNO_DEC_EXP_SUM4",
        "DENNO_EXP_IQ_DN2_PTX",
    ] {
        assert!(gates.contains(&name), "{name} が KNOWN_ENV_GATES に無い");
    }
    #[cfg(feature = "cuda")]
    {
        // DN2 は lab t4080b で採否 yes = 既定 on の台帳 (PTX とエントリ付き)。
        let on = denno_engine::gate_audit::DEFAULT_ON_GATES;
        let dn2 = on
            .iter()
            .find(|g| g.env == "DENNO_DEC_EXP_DN2")
            .expect("DENNO_DEC_EXP_DN2 が既定 on の台帳に無い");
        assert_eq!(dn2.ptx, "kernels_exp_iq_dn2.ptx");
        assert_eq!(dn2.entries, &["dno_exp_gemv_iq4nl_x2"]);
        assert_eq!(dn2.path_env, "DENNO_EXP_IQ_DN2_PTX");
        assert!((dn2.on)(), "DENNO_DEC_EXP_DN2 が既定 on でない");
        // SUM4 は lab で中立だったので既定 off のまま。
        assert!(
            denno_engine::gate_audit::DEFAULT_OFF_GATES
                .iter()
                .any(|g| g.env == "DENNO_DEC_EXP_SUM4"),
            "DENNO_DEC_EXP_SUM4 が既定 off の台帳に無い"
        );
    }
    // 起動形: grid = (n_out / 8, nseg)、block 128。
    let plan = denno_engine::model::exp_iq::dn2_launch(10, 2560).expect("実形");
    assert_eq!(plan.grid, (320, 10, 1));
    assert_eq!(plan.block, (128, 1, 1));
    // 形の門番: k は 128 の倍数、n_out は 8 の倍数だけ。
    assert!(denno_engine::model::exp_iq::dn2_shape_ok(640, 2560));
    assert!(denno_engine::model::exp_iq::dn2_shape_ok(2560, 640));
    assert!(!denno_engine::model::exp_iq::dn2_shape_ok(96, 2560));
    assert!(!denno_engine::model::exp_iq::dn2_shape_ok(640, 100));
    // 差し替え先のスロットは IQ4_NL (4)。
    assert_eq!(
        denno_engine::model::exp_iq::slot(denno_engine::kquant::GgmlType::IQ4Nl),
        Some(4)
    );
    // 和の 4 アキュムレータ版も PTX のエントリ名が決まっている。
    assert!(DEC_EPI_SRC.contains("dno_dec_exp_sum4("), "sum4 が .cu に無い");
}
