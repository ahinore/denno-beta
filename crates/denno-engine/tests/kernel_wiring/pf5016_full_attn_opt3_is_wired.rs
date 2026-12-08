use crate::*;

/// task 5016: `DENNO_PF_FULL_ATTN_OPT3` (full 層 prefill attention の 64 行タイル版)
/// の配線。既定 off / 台帳 / カーネルの定数 / ホストの起動形を固定する。
#[test]
fn pf5016_full_attn_opt3_is_wired() {
    // 1. カーネルは v9 と同じ `kernels_attn_pf9.cu` の中の別エントリ
    //    (build_ptx.sh の対象は attn_pf9 のままで、PTX も 1 本)。
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.split(' ').any(|t| t == "attn_pf9"),
        "build_ptx.sh の targets_all に attn_pf9 が無い: {targets}"
    );
    assert!(
        !targets.split(' ').any(|t| t == "attn_pf9b"),
        "attn_pf9b という別 target を作ってはいけない (同じ .cu の別エントリ)"
    );

    let cu = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_attn_pf9.cu"),
    )
    .expect("kernels_attn_pf9.cu が読めない");
    // v9 (既存) と v9b (追加) が同じファイルに居る。
    assert!(
        cu.contains("extern \"C\" __global__ void dno_attention_prefill9("),
        "v9 のエントリが消えた"
    );
    assert!(
        cu.contains("extern \"C\" __global__ void dno_attention_prefill9b("),
        "cu に dno_attention_prefill9b が無い"
    );
    // 定数: 64 行 / 128 行ぶんの smem / 256 スレッド / smem は 1 ブロック上限ちょうど。
    for (k, v) in [
        ("#define A9B_BQ ", "64"),
        ("#define A9B_R ", "128"),
        ("#define A9B_THREADS ", "256"),
        ("#define A9B_SMEM_BYTES ", "101376"),
    ] {
        assert!(cu.contains(&format!("{k}{v}")), "cu に {k}{v} が無い");
    }
    // Q の bf16 化は 1 スレッド = 1 行の半分 (128 行 = 256 スレッド / 2)。
    assert!(
        cu.contains("const int r = tid >> 1;"),
        "Q の行割り当てが無い"
    );
    // 8 warp = 2 head x 4 行タイル。
    assert!(
        cu.contains("const int gh = warp / (A9B_BQ / 16);"),
        "warp -> head の割り当てが無い"
    );
    // K/V の流し込みは 256 スレッドで 512 チャンク = 2 周。
    assert!(
        cu.contains("dno_a9b_ld_tile"),
        "v9b 専用の K/V 流し込みが無い"
    );

    for line in [
        "pub(crate) const ATTN_PF9B_SMEM_BYTES: usize = 101_376;",
        "pub(crate) const ATTN_PF9B_BQ: usize = 64;",
        "pub(crate) const ATTN_PF9B_THREADS: usize = 256;",
    ] {
        assert!(cuda_rs().contains(line), "Rust のミラー定数が無い: {line}");
    }

    // 2. ホストの配線: ゲート off なら `None`、on で PTX が読めれば v9b、
    //    撃つ grid は (heads/2, ceil(nt/64))。
    assert!(
        cuda_rs().contains("if !pf_full_attn_opt3_on() {"),
        "v9b のハンドルがゲートを見ていない"
    );
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill9b\\0\""),
        "v9b のエントリ名が無い"
    );
    assert!(
        cuda_rs().contains("let v9bf = if v4kv.is_some() && pf_attn_pf9b_shape_ok(heads, group, dh)"),
        "v9b の形状判定が無い"
    );
    assert!(
        cuda_rs().contains("nt.div_ceil(ATTN_PF9B_BQ) as u32"),
        "v9b の grid.y が ATTN_PF9B_BQ を使っていない"
    );
    assert!(
        cuda_rs().contains("if let Some(fns9b) = v9bf {"),
        "v9b を v9 より先に撃つ分岐が無い"
    );
    // 切り戻し: v9b の分岐の後ろに v9 の分岐が残っている (v9 へ落ちる)。
    assert!(
        cuda_rs().contains("} else if let Some(fns) = v9f {"),
        "v9 への切り戻しが無い"
    );

    // 3. 台帳 (既定 off)。未設定で false。
    #[cfg(feature = "cuda")]
    {
        use denno_engine::env_gates::KNOWN_ENV_GATES;
        use denno_engine::gate_audit::{DEFAULT_OFF_GATES, DEFAULT_ON_GATES};
        assert!(
            KNOWN_ENV_GATES.contains(&"DENNO_PF_FULL_ATTN_OPT3"),
            "KNOWN_ENV_GATES に無い"
        );
        assert!(
            KNOWN_ENV_GATES.contains(&"DENNO_PF_FULL_ATTN_OPT3_CHECK"),
            "診断ゲートが KNOWN_ENV_GATES に無い"
        );
        let off: Vec<_> = DEFAULT_OFF_GATES
            .iter()
            .filter(|g| g.env == "DENNO_PF_FULL_ATTN_OPT3")
            .collect();
        assert_eq!(off.len(), 1, "既定 off の台帳に 1 行だけ無い");
        assert!(
            !(off[0].parse)(None),
            "未設定で on になった (既定 off でない)"
        );
        assert!((off[0].parse)(Some("1")), "明示的な真値で on にならない");
        let on: Vec<_> = DEFAULT_ON_GATES
            .iter()
            .filter(|g| g.env == "DENNO_PF_FULL_ATTN_OPT3")
            .collect();
        assert_eq!(on.len(), 1, "PTX 台帳に 1 行だけ無い");
        assert_eq!(on[0].ptx, "kernels_attn_pf9.ptx");
        assert_eq!(on[0].entries, &["dno_attention_prefill9b"]);
        assert_eq!(on[0].path_env, "DENNO_PF_ATTN9_PTX");
    }
}
