use crate::*;

const PF_POOL_SRC: &str = include_str!("../../src/model/pf_pool.rs");

/// task 4706: `DENNO_PF_D2D_FUSE` の配線と、残差の作業域 (`PF_DEV.res`) を
/// 取らない経路。
///
/// - 残差の読み書きは全部 `pf_res_view` を通す (差し替え中は退避域の区画)。
/// - `pf_begin` の `fuse_res` が真なら `PF_DEV.res` を確保しない。
/// - プールのレイアウトも `DevRes` を落とす (`layout_with_flags`) ので、
///   借り直しても 84 MB は戻らない。
/// - 層優先の prefill は `pf_d2d_fuse()` を `pf_begin` / `choose_big` /
///   `pf_pool_acquire_capped_slim` の 3 箇所へ渡す (食い違わせない)。
#[test]
fn task4706_pf_d2d_fuse_is_wired() {
    // 1. ゲートと既定値。
    for k in [
        "pub const PF_D2D_FUSE_ENV: &str = \"DENNO_PF_D2D_FUSE\"",
        "pub const DEFAULT_PF_D2D_FUSE: bool =",
        "pub fn pf_d2d_fuse_from_value(",
        "pub fn pf_d2d_fuse()",
        // task 4706: lab t4706a/t4706b で採択して既定 on にした。
        "pub const DEFAULT_PF_D2D_FUSE: bool = true",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }

    // 2. 残差を読む・書く側は `pf_res_view` を通す (d.res を直接見ない)。
    let cuda = cuda_rs();
    assert!(
        cuda.contains("pub(crate) fn pf_res_view("),
        "pf_res_view が無い"
    );
    let view = fn_body(cuda, "pub(crate) fn pf_res_view(");
    for k in ["RES_BIND.with", "RES_BIND_BYTES.with", "d.res.as_ref()"] {
        assert!(view.contains(k), "pf_res_view が {k} を見ていない");
    }
    for sig in [
        "pub fn pf_upload_res(",
        "pub fn pf_download_res(",
        "pub fn pf_download_res_row(",
        "fn pf_combine_core(",
        "pub(crate) fn pf_res_dev_ptr(",
    ] {
        let body = fn_body(cuda, sig);
        assert!(
            body.contains("pf_res_view("),
            "{sig} が pf_res_view を通していない"
        );
    }

    // 3. `pf_begin` の `fuse_res`。
    let begin = fn_body(cuda, "pub fn pf_begin(");
    assert!(
        begin.contains("fuse_res: bool"),
        "pf_begin に fuse_res が無い"
    );
    let skip = begin.find("if fuse_res {").expect("fuse_res の分岐が無い");
    // 形が変わったときの解放 (`d.res = None`) が手前にあるので、最後の 1 本
    // (fuse_res の枝) を見る。
    let none = begin.rfind("d.res = None;").expect("d.res = None が無い");
    let ensure = begin
        .find("ensure_region(&mut d.res")
        .expect("d.res の確保が無い");
    assert!(
        skip < none && none < ensure,
        "fuse_res で d.res を落としていない"
    );

    // 4. レイアウトは `fuse_res` で `DevRes` を 0 にする。
    let lay = fn_body(PF_POOL_SRC, "fn layout_with_fuse(");
    let fuse = lay
        .find("if fuse_res {")
        .expect("レイアウトに fuse_res の分岐が無い");
    let zero = lay
        .find("l.set(R::DevRes, 0, 1)?")
        .expect("DevRes を 0 にしていない");
    let full = lay
        .find("l.set(R::DevRes, elems4(n.chunk, hc_e)?, 1)?")
        .expect("従来の DevRes が無い");
    assert!(
        fuse < zero && zero < full,
        "fuse_res の分岐が DevRes より後ろ"
    );
    assert!(
        PF_POOL_SRC.contains("pub fn layout_with_flags(")
            && PF_POOL_SRC.contains("pub fn choose_big_flags(")
            && PF_POOL_SRC.contains("pub fn borrow_plan_flags("),
        "flags 版の入口が揃っていない"
    );

    // 5. 層優先 prefill は同じゲートを 3 箇所へ渡す。
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    let n_gate = lm.matches("crate::model::exp_pf::pf_d2d_fuse()").count();
    assert!(n_gate >= 2, "pf_d2d_fuse() の読みが {n_gate} 箇所しかない");
    for k in [
        "pf_begin(chunk.min(nt_all), hc, e, lr, d2d_fuse)",
        "pf_pool_acquire_capped_slim(&need, pool_cap, reserve, fuse_res)",
        "pf_res_bind_slot(ci)",
        "pf_res_unbind()",
    ] {
        assert!(lm.contains(k), "層優先 prefill に {k} が無い");
    }
    let pick = fn_body(qwen4exp_src(), "fn pf_pool_pick(");
    assert!(
        pick.contains("choose_big_flags(&base, budget, max_chunk, slim, fuse_res)"),
        "形の選択が fuse_res を見ていない"
    );
}
