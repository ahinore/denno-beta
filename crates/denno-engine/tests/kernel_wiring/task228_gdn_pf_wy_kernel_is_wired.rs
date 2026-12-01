use crate::*;

/// `.cu` とホスト側の起動・共有メモリ・build_ptx.sh の結線。
///
/// 値の一致 (v3 / CPU 参照との差) は GPU 側と `gdn/wy.rs` のテストの担当。
#[test]
fn task228_gdn_pf_wy_kernel_is_wired() {
    assert!(GDN_PF_WY_SRC.contains("dno_gdn_pf_wy32"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy32\\0\""),
        "cuda.rs が dno_gdn_pf_wy32 を読んでいない"
    );
    for line in [
        "#define WY_DK 128",
        "#define WY_C 8",
        "#define WY_THREADS 512",
        "#define WY_WARPS 16",
        "#define WY_DCONV 4",
        "#define WY_CS 3",
    ] {
        assert!(GDN_PF_WY_SRC.contains(line), "{line} が無い");
    }
    // チャンク長とヘッド次元はソースから読む (C を変えたときに領域の
    // 期待値を手で直さなくて済むようにする)。
    let define = |name: &str| -> usize {
        GDN_PF_WY_SRC
            .lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    let wy_c = define("WY_C");
    let wy_dk = define("WY_DK");
    assert!(wy_c >= 1 && wy_dk >= 1);
    // 引数は v2/v3 と同じ 17 個 (並びも同じ)。
    assert_eq!(
        cu_kernel_nargs(GDN_PF_WY_SRC, "dno_gdn_pf_wy32"),
        17,
        "引数の個数が v2/v3 と違う"
    );
    // 共有メモリの並びが重ならないこと (オフセット + 要素数 <= 次のオフセット)。
    let total: usize = GDN_PF_WY_SRC
        .lines()
        .find_map(|l| l.strip_prefix("#define WY_TOTAL "))
        .and_then(|r| r.trim().parse().ok())
        .expect("WY_TOTAL が無い");
    let region = |name: &str, size: usize| -> (usize, usize) {
        let off: usize = GDN_PF_WY_SRC
            .lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"));
        (off, off + size)
    };
    let regions = [
        region("WY_S", wy_dk * wy_dk),
        region("WY_KC", wy_c * wy_dk),
        region("WY_QC", wy_c * wy_dk),
        region("WY_VC", wy_c * wy_dk),
        region("WY_DC", wy_c * wy_dk),
        region("WY_PC", wy_c * wy_dk),
        region("WY_QPC", wy_c * wy_dk),
        region("WY_RDEC", wy_c * wy_c),
        region("WY_AC", wy_c * wy_c),
        region("WY_GC", wy_c * wy_c),
        region("WY_LAM", wy_c),
        region("WY_RL", wy_c),
        region("WY_EG", wy_c),
        region("WY_BC", wy_c),
        region("WY_LL", 1),
    ];
    let mut at = 0usize;
    for (lo, hi) in regions {
        assert_eq!(lo, at, "共有メモリの並びに隙間/重なりがある ({lo} != {at})");
        at = hi;
    }
    assert_eq!(at, total, "WY_TOTAL が最後の領域の終端と違う");
    // lab t228a: 実機 (RTX 5090, sm_120) の opt-in 上限は 99 KB。C = 32 の
    // 176,644 B は起動できず v3 へ落ちたので、上限に収まっていることを固定する。
    assert!(
        total * 4 <= 99 * 1024,
        "共有メモリ {} B がデバイスの opt-in 上限 (99 KB) を超える",
        total * 4
    );
    assert_eq!(
        total,
        cuda_rs()
            .lines()
            .find_map(|l| l
                .trim()
                .strip_prefix("pub(crate) const GDN_PF_WY_SMEM_FLOATS: usize = "))
            .and_then(|r| r.trim_end_matches(';').parse::<usize>().ok())
            .expect("GDN_PF_WY_SMEM_FLOATS が無い"),
        "Rust 側の smem 見積りが .cu の WY_TOTAL と違う"
    );
    // 1 ブロック = 1 ヘッド (grid の y を使わない) / スレッド数は #define と同じ。
    // task 311: 起動形状は `gdn_pf_wy_launch` の引数になったので、呼び出し側が
    // wy32 の形 (vblocks=1 / 512 / 91,012 B) を渡していることを見る。
    assert!(
        cuda_rs().contains("1, GDN_PF_WY_THREADS, GDN_PF_WY_SMEM_BYTES as u32,"),
        "WY (wy32) の呼び出しが vblocks=1 / GDN_PF_WY_THREADS / WY_SMEM でない"
    );
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF_WY_THREADS: usize = 512;"),
        "GDN_PF_WY_THREADS が 512 でない"
    );
    // 状態は共有メモリ、縮約はワープ (32 レーン)。
    assert!(
        GDN_PF_WY_SRC.contains("float* S = sh + WY_S;"),
        "状態が共有メモリに置かれていない"
    );
    assert!(
        GDN_PF_WY_SRC.contains("for (int off = 16; off > 0; off >>= 1)"),
        "L2 正規化のワープ縮約が無い"
    );
    assert!(
        GDN_PF_WY_SRC.matches("__syncthreads()").count() <= 10,
        "バリアが多すぎる (チャンク内は 8 個 + プロローグ 1 のはず)"
    );
    // build_ptx.sh は nofmad / compute_90 で作り、targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy)   echo \"kernels_gdn_pf_wy.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf_wy が nofmad/compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains("gdn_pf_wy"), "targets_all に gdn_pf_wy が無い");
}

const GDN_PF_WY_SRC: &str = include_str!("../../kernels/kernels_gdn_pf_wy.cu");
