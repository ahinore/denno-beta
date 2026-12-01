use crate::*;

/// task 407 (2 本目): バリア削減版 (wy7) と P/QP の S 読み直し削減版 (wy7q)。
///
/// 見るもの: カーネル名 / 引数 17 個 / `#define` (スレッド数・ワープ数) /
/// 共有メモリの区画 (wy7 は wy5 と同一、wy7q は部分和 2 x 8 x C x DV を足した
/// 11,489 float) / バリア本数 (wy5 9 -> wy7 7 -> wy7q 8) / 起動形 (スレッド 256 の
/// まま、smem だけ wy7q が広い) / build_ptx.sh の target と targets_all の末尾。
#[test]
fn task407_gdn_pf_wy7_kernel_is_wired() {
    let src5 = include_str!("../../kernels/kernels_gdn_pf_wy5.cu");
    let src7 = include_str!("../../kernels/kernels_gdn_pf_wy7.cu");
    let src7q = include_str!("../../kernels/kernels_gdn_pf_wy7q.cu");
    assert!(src7.contains("dno_gdn_pf_wy7"));
    assert!(src7q.contains("dno_gdn_pf_wy7q"));
    assert!(cuda_rs().contains("b\"dno_gdn_pf_wy7\\0\""), "cuda.rs が wy7 を読んでいない");
    assert!(cuda_rs().contains("b\"dno_gdn_pf_wy7q\\0\""), "cuda.rs が wy7q を読んでいない");
    assert_eq!(cu_kernel_nargs(src7, "dno_gdn_pf_wy7"), 17, "引数の個数が wy5 と違う");
    assert_eq!(cu_kernel_nargs(src7q, "dno_gdn_pf_wy7q"), 17, "引数の個数が wy5 と違う");
    for line in [
        "#define WY7_DK 128",
        "#define WY7_DV 32",
        "#define WY7_C 8",
        "#define WY7_THREADS 256",
        "#define WY7_WARPS 8",
    ] {
        assert!(src7.contains(line), "wy7 に {line} が無い");
    }
    for line in [
        "#define WY7Q_DK 128",
        "#define WY7Q_DV 32",
        "#define WY7Q_C 8",
        "#define WY7Q_THREADS 256",
        "#define WY7Q_WARPS 8",
    ] {
        assert!(src7q.contains(line), "wy7q に {line} が無い");
    }
    let define = |src: &str, name: &str| -> usize {
        src.lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    // wy7: wy5 と 1 つずつ同じオフセット、終端 7,393。
    for name in [
        "S", "KC", "QC", "VC", "DC", "PC", "QPC", "RDEC", "AC", "GC", "LAM", "RL", "EG", "BC", "LL",
    ] {
        assert_eq!(
            define(src7, &format!("WY7_{name}")),
            define(src5, &format!("WY5_{name}")),
            "WY7_{name} のオフセットが wy5 と違う"
        );
        assert_eq!(
            define(src7q, &format!("WY7Q_{name}")),
            define(src5, &format!("WY5_{name}")),
            "WY7Q_{name} のオフセットが wy5 と違う"
        );
    }
    assert_eq!(define(src7, "WY7_TOTAL"), 7393);
    // wy7q: 部分和 2 x 8 x 8 x 32 = 4,096 float を LL の後ろに置く。
    let pp = define(src7q, "WY7Q_PP");
    let qp = define(src7q, "WY7Q_QP");
    assert_eq!(pp, 7393, "Pp が LL の直後でない");
    assert_eq!(qp - pp, 2048, "Pp の大きさが 8 ワープ x C x DV でない");
    assert_eq!(define(src7q, "WY7Q_TOTAL") - qp, 2048, "Qp の大きさが違う");
    assert_eq!(define(src7q, "WY7Q_TOTAL"), 11489);
    assert!(define(src7q, "WY7Q_TOTAL") * 4 < 48 * 1024, "48 KB の既定を超える");
    // バリア本数: 実物 (`;` 付き) を数える。wy5 9 -> wy7 7 -> wy7q 8。
    assert_eq!(src5.matches("__syncthreads();").count(), 9);
    assert_eq!(src7.matches("__syncthreads();").count(), 7, "wy7 で 2 本減っていない");
    assert_eq!(src7q.matches("__syncthreads();").count(), 8);
    // wy7 は (5) の形を変えない / wy7q だけが Pp / Qp を使う。
    assert_eq!(src7.matches("float sk0 = 0.0f;").count(), 1);
    assert!(src7q.contains("float* Pp = sh + WY7Q_PP;"));
    assert!(src7q.contains("float* Qp = sh + WY7Q_QP;"));
    assert!(src7q.contains("Pp[warp * WY7Q_C * WY7Q_DV + i * WY7Q_DV + c] = sk[i];"));
    assert!(src7q.contains("for (int w = 0; w < WY7Q_WARPS; ++w) {"));
    // ホスト側: 定数と起動形 (スレッドは 256 のまま、smem だけ wy7q が広い)。
    assert!(cuda_rs().contains("pub(crate) const GDN_PF_WY7_SMEM_BYTES: usize = GDN_PF_WY7_SMEM_FLOATS * 4;"));
    assert!(cuda_rs().contains("pub(crate) const GDN_PF_WY7Q_PART_FLOATS: usize = 2 * 8 * 8 * 32;"));
    assert_eq!(
        cuda_rs()
            .matches("GDN_PF_WY6_BLOCKS, GDN_PF_WY4_THREADS, GDN_PF_WY7Q_SMEM_BYTES as u32,")
            .count(),
        1,
        "wy7q の起動が 256 スレッド + wy7q の smem を渡していない"
    );
    assert_eq!(
        cuda_rs()
            .matches("GDN_PF_WY6_BLOCKS, GDN_PF_WY4_THREADS, GDN_PF_WY7_SMEM_BYTES as u32,")
            .count(),
        1,
        "wy7 の起動が 256 スレッド + wy7 の smem を渡していない"
    );
    // build_ptx.sh の target と targets_all の末尾。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy7)  echo \"kernels_gdn_pf_wy7.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy7 の target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy7q) echo \"kernels_gdn_pf_wy7q.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy7q の target が無い"
    );
    assert!(
        build_ptx_targets_all_text().contains("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse"),
        "targets_all の末尾に足していない (他ブランチと衝突する)"
    );
}
