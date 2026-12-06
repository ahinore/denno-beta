use crate::*;

/// task 474: 先読みした RAM の置き場を MoE の写しが使う配線。
///
/// - 窓の終わり (`rc_stop`) は**層の MoE の直前**で、先読みの呼び出しより後ろ。
/// - 写し (`pf_copy_into_pin`) は置き場に当たれば `rc_copy_into` で memcpy し、
///   外れたら従来どおり `read_part_ptr`。
/// - 置き場の索引は (パート, 絶対オフセット, 長さ) の**完全一致**だけで当たる
///   (`rc_has`) = バイト列は必ず同じ (値が変わらない)。
/// - 台帳が `[exp-pf-stream]` に出る。
#[test]
fn t474_ram_readahead_cache_is_wired() {
    for k in [
        "pub const RC_CACHE_MB_ENV: &str = \"DENNO_PF_RA_CACHE_MB\"",
        "pub const RC_THREADS_ENV: &str = \"DENNO_PF_RA_THREADS\"",
        "pub fn rc_layout(",
        "pub fn rc_plan(",
        "pub fn rc_commit_one(",
        "pub fn rc_has(",
        "pub unsafe fn rc_copy_into(",
        "pub fn rc_stop(",
        "pub fn rc_join(",
        "out.push_str(&rc_stats())",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 索引の一致は完全一致 (部分一致で当てると別のバイト列を持ってくる)。
    let has = fn_body(EXP_PF_SRC, "pub fn rc_has(");
    for k in ["e.file == file", "e.off == off", "e.len as usize == len"] {
        assert!(has.contains(k), "rc_has が {k} を見ていない");
    }
    let cp = fn_body(EXP_PF_SRC, "pub unsafe fn rc_copy_into(");
    for k in ["copy_nonoverlapping", "RC_N.load", "RA_MISS"] {
        assert!(
            cp.contains(k) || cp.contains(&k.replace("RA_MISS", "RC_MISS")),
            "rc_copy_into に {k} が無い"
        );
    }
    // 写しの側: 当たれば置き場から、外れればディスク。
    let pin = fn_body(cuda_rs(), "fn pf_copy_into_pin_impl(");
    let hit = pin.find("exp_pf::rc_copy_into(").expect("置き場を使っていない");
    // task 4446: COPYMT の `read(2)` の枝 (既定 off) が手前にあるので、
    // 既定経路の buffered pread (最後の出現) と比べる。
    let rd = pin
        .rfind("exp_pf::read_part_ptr(")
        .expect("ディスクの読みが無い");
    assert!(hit < rd, "置き場の判定がディスクの読みより後ろにある");
    assert!(
        pin.contains("exp_pf::rc_has("),
        "区間まるごとの判定 (rc_has) が無い"
    );
    // 窓の終わりは層の MoE の直前 (先読みの呼び出しより後ろ)。
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    let call = lm
        .find("pf_early_route_prefetch(")
        .expect("先読みの呼び出しが無い");
    let stop = lm
        .find("crate::model::exp_pf::rc_stop()")
        .expect("窓の終わり (rc_stop) が無い");
    let moe = lm
        .find("// ---- 2. 層で 1 回の MoE")
        .expect("MoE の区切りが無い");
    assert!(call < stop && stop < moe, "rc_stop が MoE の直前でない");
}
