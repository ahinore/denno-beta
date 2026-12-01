use crate::*;

/// task 1617: `DENNO_MIX_ZC=os` の +318% 退行 (t1377a: decode 34.2 -> 143.1
/// ms/tok、gate/gdn 344 -> 9119 ms) の門番。原因は D2H を消した先 (ホストの
/// pinned) を `DENNO_GDN_X_MIX` が GDN の qkv GEMV の入力に控えること
/// (GEMV は行ごとに入力全要素を読むので PCIe 読みが行数倍に増幅する)。
///
/// 門番は (1) ホストの pinned を GPU 側の控えに渡さない / (2) zc_x は
/// 読みの増幅が上限を超える形では落とす / (3) zc_out と defer を併用しない。
#[test]
fn task1617_mix_zc_host_pinned_guard_is_wired() {
    // 純関数 3 本と上限。
    assert!(
        cuda_rs().contains("pub const MIX_ZC_HOST_READ_CAP: usize = 1 << 20;"),
        "読みの増幅の上限が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_x_ok(k: usize, n_rows: usize) -> bool {"),
        "zc_x の門番が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_arm_host_ptr_ok(zc_out: bool) -> bool {"),
        "控えの門番が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_effective_defer(defer: bool, zc_out: bool) -> bool {"),
        "defer の門番が無い"
    );
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    // (1) 控えは門番を通ってから撃つ (zc_out のホストポインタを渡さない)。
    assert!(
        f.contains("if mix_zc_arm_host_ptr_ok(zc_out) {"),
        "GDN の控えが門番を通っていない (ホストの pinned を GEMV の入力にする)"
    );
    assert!(
        f.contains("crate::cuda::gdn_x_in_mix_arm(mdev, e);"),
        "控えそのものが消えている"
    );
    // (2) zc_x は読みの増幅で落とす。
    assert!(
        f.contains("if zc_x && !mix_zc_x_ok(k1, n1) {"),
        "zc_x が形を見ていない"
    );
    // (3) zc_out の回は defer を解く。
    assert!(
        f.contains("let defer = mix_zc_effective_defer(defer, zc_out);"),
        "zc_out と defer の併用が残っている"
    );
    // 発火の証拠 (門番が落とした回数) を診断行に出す。
    assert!(
        SERVE_FLASH_SRC.contains("guard={zg}"),
        "serve_flash.rs の [mix-zc] に guard が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_guard_hits() -> u64 {"),
        "門番の計数が無い"
    );
}
