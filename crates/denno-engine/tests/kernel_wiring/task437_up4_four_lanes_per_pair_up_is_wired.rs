use crate::*;

/// task 437: mix の up (silu + up + hc_mixed) を 1 対 = 4 レーンで回す
/// `dno_mix_upmix_q8_up4` / `_up4f` / `_up4w` の配線。
///
/// lab t437a の mix band: down (dn7) 12.1 us / up 11.3 us。up は
/// grid 427 x block 128 = 10 warp/SM で 3.48 MB を 322 GB/s しか出ていない。
/// down を dn7 にしたのと同じ理屈 (1 対を 16 要素ずつ 4 レーンに割る) を
/// up にも当てる。ゲートは既存 env の新しい値 `DENNO_MIX_UPQ8=u4` 系。
#[test]
fn task437_up4_four_lanes_per_pair_up_is_wired() {
    // 新しい .cu と target を足した (PTX は lab が生成して commit する)。
    assert!(
        build_ptx_targets_all_text().contains("mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse"),
        "build_ptx.sh の targets_all に mix_up4 が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_up4)      echo \"kernels_mix_up4.cu|nofmad\" ;;"),
        "build_ptx.sh に mix_up4 の spec が無い"
    );
    let cu = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_up4.cu"),
    )
    .expect("kernels_mix_up4.cu が無い");
    for name in [
        "dno_mix_upmix_q8_up4",
        "dno_mix_upmix_q8_up4f",
        "dno_mix_upmix_q8_up4w",
        "dno_mix_upmix_q8_up4x",
    ] {
        assert!(
            cu.contains(&format!("extern \"C\" __global__ void {name}(")),
            "カーネルの entry {name} が無い"
        );
    }
    // 1 対 = 4 レーン (down の dn7 と同じ割り) と 3 種の起動形。
    assert!(cu.contains("const int pair = within >> 2;"), "対の切り出しが無い");
    assert!(cu.contains("const int sub = within & 3;"), "レーンの切り出しが無い");
    assert!(
        cu.contains("const int qoff = 2 + 16 * sub + ((sub >= 2) ? 2 : 0);"),
        "レーンごとの qs 先頭が 16 要素ずつになっていない"
    );
    assert!(cu.contains("dno_up4_body<false, 6>"), "u4 (JC=6) が無い");
    assert!(cu.contains("dno_up4_body<true, 6>"), "u4f (JC=6, SFU) が無い");
    assert!(cu.contains("dno_up4_body<false, 12>"), "u4w (JC=12) が無い");
    assert!(cu.contains("dno_up4_body<true, 4>"), "u4x (JC=4, SFU) が無い");
    assert!(cu.contains("#define UP4_XSTRIDE 68"), "x の窓が 68 でない");
    assert!(
        cu.contains("#define UP4_LPR (UP4_PAIRS * 4)"),
        "1 行 20 スレッドでない"
    );
    // ホスト側: 3 本の読み込み・門番・起動形・計数・ゲート。
    assert!(cuda_rs().contains("const MIX_UP4_KERNEL: &str = \"dno_mix_upmix_q8_up4\";"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_JC: usize = 6;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_THREADS: u32 = 480;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_JC_W: usize = 12;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_THREADS_W: u32 = 960;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_JC_X: usize = 4;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_THREADS_X: u32 = 320;"));
    assert!(cuda_rs().contains("pub fn mix_up4_plan(v: u8) -> Option<(u8, usize, u32)> {"));
    assert!(cuda_rs().contains("Some(\"3\") | Some(\"u4\") | Some(\"up4\") => 3,"));
    assert!(cuda_rs().contains("Some(\"4\") | Some(\"u4f\") | Some(\"up4f\") => 4,"));
    assert!(cuda_rs().contains("Some(\"5\") | Some(\"u4w\") | Some(\"up4w\") => 5,"));
    assert!(cuda_rs().contains("Some(\"6\") | Some(\"u4x\") | Some(\"up4x\") => 6,"));
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    assert!(
        f.contains("let up4_plan = if fu_pre.is_some() && mix_up4_kernels().is_some() {"),
        "u4 の選択が無い"
    );
    assert!(f.contains("1 => k.up4f,"), "u4f の選択が無い");
    assert!(f.contains("2 => k.up4w,"), "u4w の選択が無い");
    assert!(f.contains("3 => k.up4x,"), "u4x の選択が無い");
    assert!(
        f.contains("MIX_UP4_HITS.fetch_add(1, AO::Relaxed)"),
        "発火の計数が無い"
    );
    // PTX が入っていれば 3 本の entry と引数の数を検査する (無い間はスキップ)。
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_up4.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        for name in [
            "dno_mix_upmix_q8_up4",
            "dno_mix_upmix_q8_up4f",
            "dno_mix_upmix_q8_up4w",
            "dno_mix_upmix_q8_up4x",
        ] {
            let pat = format!(".entry {name}(");
            let i = text
                .find(&pat)
                .unwrap_or_else(|| panic!("PTX に {name} が無い (再生成が必要)"));
            let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
            assert_eq!(
                text[i..j].matches(".param .").count(),
                8,
                "{name} の引数が 8 本でない"
            );
        }
    }
}
