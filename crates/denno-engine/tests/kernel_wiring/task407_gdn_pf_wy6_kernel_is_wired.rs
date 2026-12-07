use crate::*;

/// task 407: GDN prefill スキャンの 512 スレッド版 (wy6) と P/QP 2 分割版 (wy6p)。
///
/// 見るもの: カーネル名 / 引数 17 個 (ホストの `gdn_pf_wy_launch` を共有) /
/// `#define` の値 (スレッド数とワープ数が揃っていること) / 共有メモリの区画が
/// wy5 と 1 つずつ同じで重ならないこと / ホスト側の選択順 (wy6p -> wy6 -> wy5 ->
/// wy4) と起動形 / `build_ptx.sh` の target と `targets_all` の**末尾** /
/// kprof が未完了の段を捨てないこと (P397 §6-1 の数え落としの修正)。
#[test]
fn task407_gdn_pf_wy6_kernel_is_wired() {
    let src6 = include_str!("../../kernels/kernels_gdn_pf_wy6.cu");
    let src6p = include_str!("../../kernels/kernels_gdn_pf_wy6p.cu");
    let src5 = include_str!("../../kernels/kernels_gdn_pf_wy5.cu");
    assert!(src6.contains("dno_gdn_pf_wy6"));
    assert!(src6p.contains("dno_gdn_pf_wy6p"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy6\\0\""),
        "cuda.rs が dno_gdn_pf_wy6 を読んでいない"
    );
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy6p\\0\""),
        "cuda.rs が dno_gdn_pf_wy6p を読んでいない"
    );
    assert_eq!(cu_kernel_nargs(src6, "dno_gdn_pf_wy6"), 17, "引数の個数が wy5 と違う");
    assert_eq!(cu_kernel_nargs(src6p, "dno_gdn_pf_wy6p"), 17, "引数の個数が wy5 と違う");
    for line in [
        "#define WY6_DK 128",
        "#define WY6_DV 32",
        "#define WY6_C 8",
        "#define WY6_THREADS 512",
        "#define WY6_WARPS 16",
        "#define WY6_DCONV 4",
        "#define WY6_CS 3",
    ] {
        assert!(src6.contains(line), "wy6 に {line} が無い");
    }
    for line in [
        "#define WY6P_DK 128",
        "#define WY6P_DV 32",
        "#define WY6P_C 8",
        "#define WY6P_THREADS 512",
        "#define WY6P_WARPS 16",
    ] {
        assert!(src6p.contains(line), "wy6p に {line} が無い");
    }
    let define = |src: &str, name: &str| -> usize {
        src.lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    // 区画: 隙間も重なりも無く、終端が TOTAL。wy5 と 1 つずつ同じ値。
    for (src, p, total) in [(src6, "WY6_", 7393usize), (src6p, "WY6P_", 7393usize)] {
        let dk = define(src, &format!("{p}DK"));
        let dv = define(src, &format!("{p}DV"));
        let c = define(src, &format!("{p}C"));
        assert_eq!(define(src, &format!("{p}THREADS")), 512);
        assert_eq!(
            define(src, &format!("{p}WARPS")) * 32,
            512,
            "{p}WARPS と THREADS が違う"
        );
        assert_eq!(define(src, &format!("{p}DV")) * 4, dk, "4 分割で dk を覆っていない");
        let regions = [
            (format!("{p}S"), dk * dv),
            (format!("{p}KC"), c * dk),
            (format!("{p}QC"), c * dk),
            (format!("{p}VC"), c * dv),
            (format!("{p}DC"), c * dv),
            (format!("{p}PC"), c * dv),
            (format!("{p}QPC"), c * dv),
            (format!("{p}RDEC"), c * c),
            (format!("{p}AC"), c * c),
            (format!("{p}GC"), c * c),
            (format!("{p}LAM"), c),
            (format!("{p}RL"), c),
            (format!("{p}EG"), c),
            (format!("{p}BC"), c),
            (format!("{p}LL"), 1),
        ];
        let mut at = 0usize;
        for (name, size) in regions {
            let lo = define(src, &name);
            assert_eq!(lo, at, "{name} の並びに隙間/重なりがある ({lo} != {at})");
            assert_eq!(
                lo,
                define(src5, &name.replacen(p, "WY5_", 1)),
                "{name} のオフセットが wy5 と違う"
            );
            at = lo + size;
        }
        assert_eq!(at, define(src, &format!("{p}TOTAL")), "{p}TOTAL が終端と違う");
        assert_eq!(at, total, "wy5 と同じ 29,572 B でない");
    }
    // wy6 は wy5 と同じ演算列 (P/QP は 4 アキュムレータのまま)。
    assert!(!src6.contains("__shfl_xor_sync(0xffffffffu, sk, 1)"));
    // wy6p だけが P/QP を r 方向に 2 分割する (隣接レーンで足す)。
    assert!(src6p.contains("for (int j = tid; j < 2 * len * WY6P_DV; j += WY6P_THREADS)"));
    assert!(src6p.contains("__shfl_xor_sync(0xffffffffu, sk, 1)"));
    assert!(src6p.contains("if (half == 0) {"), "片側だけが書く形でない");
    // バリアはチャンク内 8 個 + プロローグ 1 個まで (wy5 と同じ本数)。
    assert!(src6.matches("__syncthreads()").count() <= 10, "バリアが多すぎる");
    assert!(src6p.matches("__syncthreads()").count() <= 10, "バリアが多すぎる");
    // ホスト側: 定数と起動形。
    assert!(
        cuda_rs().contains(
            "pub(crate) const GDN_PF_WY6_SMEM_FLOATS: usize = GDN_PF_WY4_SMEM_FLOATS;"
        ),
        "共有メモリが wy4 と同じでない"
    );
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF_WY6_THREADS: usize = 512;"),
        "スレッド数が 512 でない"
    );
    assert_eq!(
        cuda_rs()
            .matches("GDN_PF_WY6_BLOCKS, GDN_PF_WY6_THREADS, GDN_PF_WY6_SMEM_BYTES as u32,")
            .count(),
        2,
        "wy6 / wy6p の起動が (BLOCKS, THREADS, SMEM) を渡していない"
    );
    // 選択順: wy7q -> wy7 -> wy6p -> wy6 -> wy5 -> wy4。
    let picks = [
        ("wy7q", "let pf_scan_wy7q = if pf_scan_c64.is_none()"),
        ("wy7", "let pf_scan_wy7 = if pf_scan_wy7q.is_none()"),
        ("wy6p", "let pf_scan_wy6p = if pf_scan_wy7q.is_none()"),
        ("wy6", "let pf_scan_wy6 = if pf_scan_wy6p.is_none()"),
        ("wy5", "let pf_scan_wy5 = if pf_scan_wy6p.is_none()"),
        ("wy4", "let pf_scan_wy4 = if pf_scan_wy5.is_none()"),
    ];
    let mut prev = 0usize;
    for (name, pat) in picks {
        let at = cuda_rs()
            .find(pat)
            .unwrap_or_else(|| panic!("{name} の選択が無い"));
        assert!(at > prev || prev == 0, "{name} の選択順が wy7q -> wy7 -> wy6p -> wy6 -> wy5 -> wy4 でない");
        prev = at;
    }
    let launches = [
        ("wy7q", "if let Some(fns) = pf_scan_wy7q {"),
        ("wy7", "} else if let Some(fns) = pf_scan_wy7 {"),
        ("wy6p", "} else if let Some(fns) = pf_scan_wy6p {"),
        ("wy6", "} else if let Some(fns) = pf_scan_wy6 {"),
        ("wy5", "} else if let Some(fns) = pf_scan_wy5 {"),
    ];
    let mut prev = 0usize;
    for (name, pat) in launches {
        let at = cuda_rs()
            .find(pat)
            .unwrap_or_else(|| panic!("{name} の起動が無い"));
        assert!(at > prev || prev == 0, "{name} の起動順が選択順と違う");
        prev = at;
    }
    // fail closed の判定にも全部入っていること。
    assert!(
        cuda_rs().contains(
            "&& pf_scan_wy7q.is_none()\n        && pf_scan_wy7.is_none()\n        && pf_scan_wy6p.is_none()\n        && pf_scan_wy6.is_none()\n        && pf_scan_wy5.is_none()"
        ),
        "fail closed の判定に wy7q / wy7 / wy6p / wy6 が入っていない"
    );
    // build_ptx.sh: target が引けること + targets_all の末尾 (衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6)  echo \"kernels_gdn_pf_wy6.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy6 の target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6p) echo \"kernels_gdn_pf_wy6p.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy6p の target が無い"
    );
    // task 407: 末尾は wy6 / wy6p (自分の分を足すときは必ず末尾に足す)。
    // task 3876: attn_pf5 / attn_pf6 を末尾に足した。
    assert!(
        build_ptx_targets_all_text().trim_end().ends_with("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse gdn_norm2 gdn_pre2 attn_pf5 attn_pf6 attn_pf7 attn_pf9 mix_tcsk sh_gu2 mix_dn7c mix_nongemm gdn_pre2_split"),
        "targets_all の末尾に足していない (他ブランチと衝突する)"
    );
    // kprof: 未完了の段を捨てない (捨てると段の合計が小さく出る)。
    let kprof = cuda_rs()
        .split("pub mod gdn_pf_kprof {")
        .nth(1)
        .expect("gdn_pf_kprof が無い");
    assert!(kprof.contains("keep.push((item, a, b));"), "未完了の段を捨てている");
    assert!(
        kprof.contains("PEND.with(|c| c.borrow_mut().extend(keep));"),
        "未完了の段を次回へ回していない"
    );
}
