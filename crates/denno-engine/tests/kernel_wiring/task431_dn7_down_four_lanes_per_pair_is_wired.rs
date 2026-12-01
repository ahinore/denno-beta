use crate::*;

/// task 431: mix down を 1 対 = 4 レーンで回す `dno_mix_gemv_q8_0_dn7` の配線。
///
/// mix down は 3.48 MB を 245 GB/s でしか読めていない (9.4 warp/SM)。
/// 1 レーン = 1 対のままだとスレッド数が固定なので、1 対を 16 要素ずつ
/// 4 レーンに割って 4 倍にする。ゲートは既存 env の新しい値 `DENNO_MIX_QK=dn7`。
#[test]
fn task431_dn7_down_four_lanes_per_pair_is_wired() {
    // 新しい .cu と target を足した (PTX は lab が生成して commit する)。
    // task 437 が末尾に mix_up4 を足したので、末尾の 1 つ手前までを見る。
    assert!(
        build_ptx_targets_all_text().contains("gdn_pf_wy7q mix_dn7"),
        "build_ptx.sh の targets_all に mix_dn7 が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_dn7)      echo \"kernels_mix_dn7.cu|nofmad\" ;;"),
        "build_ptx.sh に mix_dn7 の spec が無い"
    );
    let cu = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn7.cu"),
    )
    .expect("kernels_mix_dn7.cu が無い");
    assert!(
        cu.contains("extern \"C\" __global__ void dno_mix_gemv_q8_0_dn7("),
        "カーネルの entry が無い"
    );
    // 1 対 = 4 レーン: レーンごとの qs の開始バイトと担当 16 要素。
    assert!(cu.contains("const int pair = within >> 2;"), "対の切り出しが無い");
    assert!(cu.contains("const int sub = within & 3;"), "レーンの切り出しが無い");
    assert!(
        cu.contains("const int qoff = 2 + 16 * sub + ((sub >= 2) ? 2 : 0);"),
        "レーンごとの qs 先頭が 16 要素ずつになっていない"
    );
    assert!(
        cu.contains("(size_t)pair * 64u + (size_t)(16 * sub)"),
        "x の 16 要素が 64 バイト境界から読まれていない"
    );
    // ホスト側: 門番・起動・計数・ゲート。
    assert!(cuda_rs().contains("pub fn mix_dn7_plan(n_in: usize, n_out: usize) -> Option<(usize, usize)> {"));
    assert!(cuda_rs().contains("const MIX_DN7_KERNEL_NAME: &str = \"dno_mix_gemv_q8_0_dn7\";"));
    assert!(cuda_rs().contains("const MIX_DN7_NARGS: usize = 7;"));
    assert!(cuda_rs().contains("fn launch_mix_dn7("));
    assert!(
        cuda_rs().contains("Some(\"dn7\") | Some(\"d7\") => (MixGemv::Dn7, MixGemv::V5),"),
        "ゲートの解釈が無い"
    );
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    assert!(
        f.contains("MixGemv::Dn7 => {"),
        "鎖の down が dn7 を撃っていない"
    );
    assert!(
        f.contains("MIX_DN7_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)"),
        "発火の計数が無い"
    );
    assert!(qwen4exp_src().contains("dn7={dn7}"), "`[mix-qchain]` に dn7 が無い");
    // PTX が入っていれば entry と引数の数を検査する (無い間はスキップ)。
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn7.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_mix_gemv_q8_0_dn7(";
        let i = text.find(pat).expect("PTX に entry が無い (再生成が必要)");
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        assert_eq!(text[i..j].matches(".param .").count(), 7, "PTX の引数が 7 本でない");
    }
}
