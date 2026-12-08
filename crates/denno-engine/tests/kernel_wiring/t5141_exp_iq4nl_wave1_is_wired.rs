use crate::*;

// task 5141: IQ4_NL の down (`dno_exp_gemv_iq4nl_x2`) を **1 warp = 4 行 /
// 1 ブロック 16 行**にして grid を 1 wave に収める版
// (`dno_exp_gemv_iq4nl_wave1` / `_wave1s`、ゲート `DENNO_DEC_EXP_IQ4NL_WAVE1`)。
//
// P5082 (lab t5082a) の ncu: x2 は実形 (k=640 / n_out=2,560 / nseg=6) で
// grid (320, nseg) x 128 = 1,920 ブロック = 1.13 wave。2 周目にこぼれた 220
// ブロックが、ほぼ空の 2 周目を丸ごと待つ。wave1 は同じ形を 960 ブロック
// (= 1 wave) に畳む。1 行の積和の順は x2 と同一なので値はビット一致の見込み。

const DN2_SRC: &str = include_str!("../../kernels/kernels_exp_iq_dn2.cu");
const DN2_PTX: &str = include_str!("../../kernels/kernels_exp_iq_dn2.ptx");

/// エントリ名と引数 8 本 (x2 と同じ ABI)。
#[test]
fn wave1_kernels_are_wired() {
    let x2 = kernel_params(DN2_SRC, "dno_exp_gemv_iq4nl_x2");
    for name in ["dno_exp_gemv_iq4nl_wave1", "dno_exp_gemv_iq4nl_wave1s"] {
        assert_eq!(
            kernel_params(DN2_SRC, name),
            x2,
            "{name} の引数が x2 と違う (segment 表 ABI を変えない)"
        );
    }
    // 1 warp = 4 行 / 1 ブロック 16 行 / 128 スレッド。
    for s in [
        "#define WV1_ROWS_PER_WARP 4",
        "#define WV1_WARPS 4",
        "#define WV1_ROWS (WV1_ROWS_PER_WARP * WV1_WARPS)",
        "#define WV1_THREADS (WV1_WARPS * 32)",
        "const int r0 = (int)blockIdx.x * WV1_ROWS + (int)(threadIdx.x >> 5) * WV1_ROWS_PER_WARP;",
        "wv1_warp4(rowp, x, sh_kv, lane & 7, lane >> 3, (lane & 7) >= 4, npass, out, r0, nrow, lane);",
        // 4 行ぶんの出力を別々に書く (取り違えの防止)。
        "if (lane == 0 && r < nrow) {",
    ] {
        assert!(DN2_SRC.contains(s), "wave1 カーネルに {s} が無い");
    }
    // 1 行の積和は x2 と同一 (足す順を変えない) = 値がビット一致する根拠。
    for s in [
        "dn2_acc4(wv[r], xf, kv, hi, a0[r], a1[r], a2[r], a3[r]);",
        "const float s = dn2_reduce(dn2_fold4(a0[r], a1[r], a2[r], a3[r]));",
    ] {
        assert!(DN2_SRC.contains(s), "wave1 カーネルに {s} が無い");
    }
    // (b) shared 版: 16 行ぶんの重みを 32 bit 一括コピーで先読みしてから計算する。
    for s in [
        "extern __shared__ unsigned char sh_w[];",
        "const uint4* s4 = reinterpret_cast<const uint4*>(src);",
        "d4[i] = __ldg(s4 + i);",
        "rowp[r] = sh_w + (size_t)rr * (size_t)row_bytes;",
    ] {
        assert!(DN2_SRC.contains(s), "wave1s カーネルに {s} が無い");
    }
    // 端数は最終行で代用して読む (範囲外を読まない)。
    assert!(
        DN2_SRC.contains("const int rr = (r < nrow) ? r : (nrow - 1);"),
        "端数の行を最終行で代用していない"
    );
    // 同じ .cu から PTX を作るので build_ptx.sh の target は変わらない。
    assert!(
        BUILD_PTX_SH.contains("exp_iq_dn2)   echo \"kernels_exp_iq_dn2.cu|fmad\""),
        "build_ptx.sh に exp_iq_dn2 (fmad) が無い"
    );
}

/// PTX に 2 エントリが入っていて、引数が 8 本であること
/// (再生成前のコミットではエントリが無いので、あるときだけ数える)。
#[test]
fn wave1_ptx_entries_have_eight_params() {
    if !DN2_PTX.contains(".visible .entry dno_exp_gemv_iq4nl_wave1(") {
        return;
    }
    for name in ["dno_exp_gemv_iq4nl_wave1", "dno_exp_gemv_iq4nl_wave1s"] {
        let head = format!(".visible .entry {name}(");
        let at = DN2_PTX
            .find(&head)
            .unwrap_or_else(|| panic!("{name} が PTX に無い"));
        let rest = &DN2_PTX[at + head.len()..];
        let end = rest.find(')').unwrap_or(rest.len());
        assert_eq!(
            rest[..end].matches(".param").count(),
            8,
            "{name} の引数の数が .cu と違う"
        );
    }
}

/// ゲートと配線 (既定 off、PTX は x2 と同じファイル)。
#[test]
fn wave1_gate_is_wired() {
    let gates = denno_engine::env_gates::KNOWN_ENV_GATES;
    assert!(
        gates.contains(&"DENNO_DEC_EXP_IQ4NL_WAVE1"),
        "DENNO_DEC_EXP_IQ4NL_WAVE1 が KNOWN_ENV_GATES に無い"
    );
    // 撃つ場所: down の 1 wave 版を選び、撃った回数を数える。
    let cuda = cuda_rs();
    assert!(
        cuda.contains("crate::model::exp_iq::wave1_launch(nseg, e, dn2_rb)"),
        "moe_pf に wave1_launch の起動形が無い"
    );
    assert!(
        cuda.contains("crate::cuda::moe_dec::note_exp_dn2_wave1_launch();"),
        "moe_pf で wave1 の発火を数えていない"
    );
    assert!(
        cuda.contains("let smem = if wv1_mode >= 2 { wsmem } else { 0 };"),
        "段 1 で動的 shared を確保している (占有が落ちる)"
    );
    assert!(
        cuda.contains(
            "pub(crate) const EXP_DN2_WAVE1_KERNEL: &str = \"dno_exp_gemv_iq4nl_wave1\";"
        ),
        "エントリ名の定数が無い"
    );
    // 起動形: grid = (n_out / 16, nseg)、block 128、動的 shared = 16 * row_bytes。
    let (p, smem) = denno_engine::model::exp_iq::wave1_launch(6, 2560, 360).expect("実形");
    assert_eq!(p.grid, (160, 6, 1));
    assert_eq!(p.block, (128, 1, 1));
    assert_eq!(smem, 5_760);
    assert!(denno_engine::model::exp_iq::wave1_shape_ok(640, 2560, 360));
    assert!(!denno_engine::model::exp_iq::wave1_shape_ok(640, 2552, 360));
    #[cfg(feature = "cuda")]
    {
        // 既定 on の台帳 (PTX とエントリ付き)。lab t5141b で採否 yes。
        let on = denno_engine::gate_audit::DEFAULT_ON_GATES;
        let g = on
            .iter()
            .find(|g| g.env == "DENNO_DEC_EXP_IQ4NL_WAVE1")
            .expect("DENNO_DEC_EXP_IQ4NL_WAVE1 が既定 on の台帳に無い");
        assert_eq!(g.ptx, "kernels_exp_iq_dn2.ptx");
        assert_eq!(
            g.entries,
            &["dno_exp_gemv_iq4nl_wave1", "dno_exp_gemv_iq4nl_wave1s"]
        );
        assert_eq!(g.path_env, "DENNO_EXP_IQ_DN2_PTX");
        assert!((g.on)(), "DENNO_DEC_EXP_IQ4NL_WAVE1 が既定 on でない");
        // 既定 off の台帳には載せない (二重計上しない)。
        assert!(
            !denno_engine::gate_audit::DEFAULT_OFF_GATES
                .iter()
                .any(|g| g.env == "DENNO_DEC_EXP_IQ4NL_WAVE1"),
            "DENNO_DEC_EXP_IQ4NL_WAVE1 が既定 off の台帳にも載っている"
        );
        // 既定は 1 (wave1)。
        assert!(
            denno_engine::model::exp_iq::exp_dn2_wave1_enabled_from_value(None),
            "既定が on でない"
        );
    }
}
