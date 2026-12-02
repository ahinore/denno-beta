use crate::*;

/// task 418: mix の down を 1 ブロック 1 行・1 レーン 1 対で読む新カーネル
/// (`DENNO_MIX_QK=dn5`、既定 off) の配線。
///
/// 見るもの: `.cu` とホストの定数 (名前 / 引数 6 本 / warp の上限) が一致 /
/// 起動形が grid = n_out・block = 32 * warps / 既定は (Dn5, V5) /
/// build_ptx.sh の target / targets_all に足してある (末尾は動かさない) /
/// 収録済みの PTX があるなら entry と引数の数が一致。
#[test]
fn task418_mix_dn5_kernel_is_wired() {
    let src = include_str!("../../kernels/kernels_mix_dn5.cu");
    assert!(src.contains("dno_mix_gemv_q8_0_dn5"), "カーネル名が無い");
    assert_eq!(cu_kernel_nargs(src, "dno_mix_gemv_q8_0_dn5"), 6, "引数の数が違う");
    // `.cu` の前提 (1 レーン = 1 対 = 68 B、warp の部分和は 8 本まで)。
    for line in [
        "const int pair = wid * 32 + lane;",
        "const int np = n_in >> 6;",
        "__shared__ float part[8];",
        "dno_dn5_load17(cur, rowp + (size_t)pair * 68u);",
        "v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));",
        "for (int i = 1; i < warps; ++i) s = __fadd_rn(s, part[i]);",
    ] {
        assert!(src.contains(line), "`.cu` に {line} が無い");
    }
    // ホスト側: 名前 / 引数の数 / warp の上限 / 起動形。
    assert!(
        cuda_rs().contains("const MIX_DN5_KERNEL_NAME: &str = \"dno_mix_gemv_q8_0_dn5\";"),
        "cuda.rs のカーネル名が違う"
    );
    assert!(cuda_rs().contains("const MIX_DN5_NARGS: usize = 6;"));
    assert!(cuda_rs().contains("const MIX_DN5_MAX_WARPS: usize = 8;"), "`.cu` の part[8]");
    assert_eq!(
        cuda_rs().matches(".join(\"kernels_mix_dn5.ptx\")").count(),
        1,
        "PTX のパスが違う"
    );
    // ゲート: dn5 は明示したときだけ (既定は v5 のまま)。
    assert!(
        cuda_rs().contains("Some(\"dn5\") | Some(\"d5\") => (MixGemv::Dn5, MixGemv::V5),"),
        "ゲートの解釈が無い"
    );
    // task 422: 既定は dn6 になったので、dn5 は明示したときだけ (切り戻し段)。
    assert!(
        cuda_rs().contains("_ => (MixGemv::Dn7, MixGemv::V5),"),
        "既定が dn6 になっていない"
    );
    // 形の門番と launch (block = 32 * warps)。
    assert!(cuda_rs().contains("pub fn mix_dn5_warps(n_in: usize) -> Option<usize> {"));
    assert!(cuda_rs().contains("((32 * warps) as u32, 1, 1),"), "block が 32 * warps でない");
    assert!(
        cuda_rs().contains("launch_mix_dn5(ctx, wd, xdev, dlo.ptr(), k1, n1, rb_d, warps)?;"),
        "down の起動点が dn5 を通っていない"
    );
    // build_ptx.sh: target と targets_all (末尾の wy7q は動かさない)。
    assert!(
        BUILD_PTX_SH.contains("mix_dn5)      echo \"kernels_mix_dn5.cu|nofmad\" ;;"),
        "build_ptx.sh に target が無い"
    );
    assert!(
        build_ptx_targets_all_text().contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
        "targets_all に足していない"
    );
    assert!(
        build_ptx_targets_all_text().contains("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse"),
        "targets_all の末尾を動かしている (他ブランチと衝突する)"
    );
    // 収録済みの PTX (lab が生成) があるなら entry と引数の数を検査する。
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn5.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_mix_gemv_q8_0_dn5(";
        let i = text
            .find(pat)
            .unwrap_or_else(|| panic!("PTX に entry が無い (再生成が必要)"));
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        let got = text[i..j].matches(".param .").count();
        assert_eq!(got, 6, "PTX の引数が {got} 個 (ホスト側は 6 個)");
    }

}
