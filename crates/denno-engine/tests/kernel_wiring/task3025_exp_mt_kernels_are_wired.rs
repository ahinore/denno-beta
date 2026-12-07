use crate::*;

// task 3025: 多トークン検証の expert 重複除去カーネル (`DENNO_CUDA_DEC_MT_EXP`)。
// 1 行ぶんの演算列は検証列のベースラインである pf カーネル
// (`kernels_exp_iq_pf.cu`) と同一 = 1 本のアキュムレータ + j 昇順。

#[test]
fn task3025_exp_mt_kernels_are_wired() {
    for name in [
        "dno_exp_gemv_mt_iq2s",
        "dno_exp_gemv_mt_iq3xxs",
        "dno_exp_gemv_mt_iq4xs",
        "dno_exp_gemv_mt_iq4nl",
    ] {
        let p = kernel_params(EXP_MT_SRC, name);
        assert_eq!(
            p,
            vec![
                "wptrs", "xbase", "obase", "seg", "rows", "nseg", "n_in", "n_out", "row_bytes"
            ],
            "{name} の引数が想定と違う: {p:?}"
        );
        assert!(
            EXP_MT_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "{name} が extern \"C\" で宣言されていない"
        );
    }
    // 起動形 (4 行 / ブロック) と列数の上限は .cu と Rust で一致させる。
    assert!(EXP_MT_SRC.contains("#define MT_ROWS 4"));
    assert!(EXP_MT_SRC.contains("#define MT_MAX_M 4"));
    // pf と同じ **1 本** のアキュムレータ (v2 の 4 本 + fold4 ではない)。
    assert!(
        EXP_MT_SRC.contains("float acc[MT_MAX_M];"),
        "単一アキュムレータでない (pf と丸め順が違う)"
    );
    assert!(
        !EXP_MT_SRC.contains("mt_fold4(acc[rr]"),
        "fold4 で畳んでいる (pf は 1 本のアキュムレータ)"
    );
    assert!(
        EXP_MT_SRC.contains("const float a = mt_reduce(acc[rr]);"),
        "最終の木が mt_reduce(acc[rr]) でない"
    );
    // 行のループはコンパイル時に開く (実行時の添字だとアキュムレータが
    // ローカルメモリへ落ちる)。MT_MAX_M まで回して c 未満だけ使う。
    assert!(EXP_MT_SRC.contains("for (int rr = 0; rr < MT_MAX_M; ++rr)"));
    assert!(EXP_MT_SRC.contains("if (rr >= c) continue;"));
    assert!(EXP_MT_SRC.contains("acc += __shfl_down_sync(0xffffffffu, acc, 16);"));
    // IQ4_NL は pf と同じ 32 レーンのブロック割り (b = lane, lane+32, ...)。
    assert!(
        EXP_MT_SRC.contains("for (int b = lane; b < nb; b += 32)"),
        "IQ4_NL のレーン割りが pf と違う"
    );
    // 重みブロックの前置きは 1 回だけ (行のループの中に無い)。
    assert!(
        EXP_MT_SRC.contains("MtIq2s cur = mt_prep_iq2s(rowp, sh, lane, ib32, l4);"),
        "IQ2_S の前置きがブロックの外に無い"
    );
    // build_ptx.sh: fmad (pf と同じ FMA) で targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("exp_mt)       echo \"kernels_exp_mt.cu|fmad\""),
        "build_ptx.sh の exp_mt が fmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains(" exp_mt "), "targets_all に exp_mt が無い");
    assert!(
        targets.trim_end().ends_with("attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse gdn_norm2 gdn_pre2 attn_pf5 attn_pf6 attn_pf7 attn_pf9 mix_tcsk sh_gu2 mix_dn7c mix_nongemm gdn_pre2_split"),
        "targets_all の末尾が動いた"
    );
}

const EXP_MT_SRC: &str = include_str!("../../kernels/kernels_exp_mt.cu");
