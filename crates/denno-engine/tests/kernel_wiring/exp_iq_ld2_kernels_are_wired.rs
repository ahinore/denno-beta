use crate::*;

// task 3645: decode IQ expert GEMV の協調読み版 (`kernels_exp_iq_ld2.cu`)
//
// ゲート `DENNO_DEC_EXP_IQ_LD2` (既定 off)。変えるのは**読み方だけ**
// (ブロック 1 個を 1 warp で協調読み + x を 1 ブロック先読み) で、引数 8 本・
// 起動形 (4 行 / ブロック)・積の順・アキュムレータ 4 本は v2 と同一
// = 出力はビット一致。

/// 6 スロット + silu が v2 と同じ名前・同じ 8 引数で入っていること。
#[test]
fn exp_iq_ld2_kernels_are_wired() {
    for name in [
        "dno_exp_gemv_iq2s",
        "dno_exp_gemv_iq3xxs",
        "dno_exp_gemv_iq3s",
        "dno_exp_gemv_iq4xs",
        "dno_exp_gemv_iq4nl",
        "dno_exp_gemv_q2_0",
    ] {
        assert_eq!(
            kernel_params(EXP_IQ_LD2_SRC, name),
            vec![
                "wptrs", "xbase", "obase", "seg", "nseg", "n_in", "n_out", "row_bytes"
            ],
            "{name} の引数が v2 と違う"
        );
    }
    assert!(
        EXP_IQ_LD2_SRC.contains("#define E5_ROWS 4"),
        "行数 (4 行 / ブロック) が v2 と違う"
    );
    // 重みの読み方は v2 / v3 のまま (バイトロード)。t3645a で協調読みは負けた。
    for s in [
        "const unsigned int aux = e5_u32(blk + 66 + ib32 * 4);",
        "r.g1 = grid[blk[2 + ib32 * 8 + 2 * l4]];",
        "const unsigned int idx = (unsigned int)blk[2 + lane]",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    // 土台は既定経路と同じ表 (IQ2_S / IQ3_S は v3 の詰め表 = 2 KB)。
    for s in [
        "__shared__ unsigned short sh[1024];",
        "sh[i] = dno_iq2s_grid2[i];",
        "__shared__ unsigned int sh[512];",
        "sh[i] = dno_iq3s_grid32[i];",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    assert!(
        !EXP_IQ_LD2_SRC.contains("dno_iq2s_grid["),
        "LD2 版が IQ2_S の u64 8 KB 表を読んでいる (既定経路は v3)"
    );
    assert!(
        !EXP_IQ_LD2_SRC.contains("dno_iq3s_grid["),
        "LD2 版が IQ3_S の u64 4 KB 表を読んでいる (既定経路は v3)"
    );
    assert!(
        !EXP_IQ_LD2_SRC.contains("e5_load_word"),
        "LD2 版に協調読み (負けた版) が残っている"
    );
    // x の 1 ブロック先読み: 次のブロックの x を先にレジスタへ出す。
    for s in [
        "e5_load8(s.x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);",
        "e5_load8(s.x + (size_t)lane * 8u, xa);",
        "for (int j = 0; j < 8; ++j) xa[j] = xb[j];",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    // 触らない 3 本は v2 のまま (1 レーン = 1 ブロック / 136 B)。
    for s in [
        "for (int i = 0; i < 16; ++i) r.q[i] = blk[2 + i];",
        "for (int i = 0; i < 4; ++i) r.q[i] = qb[i];",
        "const unsigned char* qs = blk + 8 + g * 16 + jbase;",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    // 積の順・アキュムレータ 4 本・畳み方は v2 と同じ。
    for s in [
        "const float p = (db * gv) * e5_sgn(sg, j);",
        "float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));",
        "if (lane == 0) s.out[row] = acc;",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    assert!(
        BUILD_PTX_SH.contains("exp_iq_ld2)   echo \"kernels_exp_iq_ld2.cu|fmad\""),
        "build_ptx.sh の exp_iq_ld2 が fmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("exp_k_tc exp_iq_ld2 mix_inj3"),
        "targets_all の exp_iq_ld2 の位置が想定と違う: {targets}"
    );
}

const EXP_IQ_LD2_SRC: &str = include_str!("../../kernels/kernels_exp_iq_ld2.cu");
