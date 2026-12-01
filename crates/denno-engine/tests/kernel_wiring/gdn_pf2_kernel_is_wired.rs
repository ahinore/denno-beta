use crate::*;

#[test]
fn gdn_pf2_kernel_is_wired() {
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gdn_pf2"),
        "build_ptx.sh の targets_all に gdn_pf2 が無い: {targets}"
    );
    // 起動サイトの block 形状
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_gdn_pf_scan64"),
        ShapeStatus::Resolved([256, 1, 1]),
        "dno_gdn_pf_scan64 の block 形状が解決できない: {}",
        map.summary()
    );
    assert_eq!(
        map.block_status("dno_gdn_pf_norm128"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_gdn_pf_norm128 の block 形状が解決できない: {}",
        map.summary()
    );
    // Rust 側のミラー定数
    for line in [
        "pub(crate) const GDN_PF2_THREADS: usize = 256;",
        "pub(crate) const GDN_PF2_COLS: usize = 64;",
        "pub(crate) const GDN_PF2_NORM_THREADS: usize = 128;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
}
