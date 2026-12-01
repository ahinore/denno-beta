use crate::*;

/// v3 が既定 on (task 244)、MIXKEEP も既定 on (task 317) で、`pf_full_out` と mix の D2H に
/// 配線されていること。
#[test]
fn pf230_gates_are_wired_and_defaults_set() {
    for (fname, var, default_on) in [
        ("pub(crate) fn pf_attn_v3_from_value(", "DENNO_PF_ATTN_V3", true),
        // task 317: MIXKEEP は ssm 側 (`DENNO_PF_MIXKEEP_SSM`) と重ねて採択。
        ("pub(crate) fn pf_mix_keep_from_value(", "DENNO_PF_MIXKEEP", true),
        (
            "pub(crate) fn pf_mix_keep_ssm_from_value(",
            "DENNO_PF_MIXKEEP_SSM",
            true,
        ),
    ] {
        let at = cuda_rs().find(fname).unwrap_or_else(|| panic!("{fname} が無い"));
        let body = &cuda_rs()[at..];
        let end = body.find("\n}").expect("関数の終わりが無い");
        let body = &body[..end];
        assert!(
            body.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
            "{var}: 明示的な真値を受ける形でない"
        );
        // task 244: v3 は採択されて既定 on、MIXKEEP は不採用で既定 off。
        let want = if default_on { "None => true" } else { "None => false" };
        assert!(
            body.contains(want),
            "{var}: 既定が {} でない",
            if default_on { "on" } else { "off" }
        );
        assert!(
            cuda_rs().contains(&format!("std::env::var(\"{var}\")")),
            "{var} を env から読んでいない"
        );
    }
    // v3 の起動: ゲートと形 (dh) と PTX の有無を見て、ダメなら v2 / 従来へ。
    assert!(
        cuda_rs().contains("let use_v3 = pf_attn_v3_on()")
            && cuda_rs().contains("&& dh == ATTN_PF3_DH")
            && cuda_rs().contains("&& !ctx.f_attn_pf3.is_null();"),
        "pf_full_out が v3 の形 (dh / PTX) を検査していない"
    );
    assert!(
        cuda_rs().contains("(heads as u32, nt.div_ceil(ATTN_PF3_BQ) as u32, 1),"),
        "v3 のグリッドが (head, クエリブロック) でない"
    );
    assert!(
        cuda_rs().contains("let use_v2 = !use_v3"),
        "v3 が使えないときの v2 への切り戻しが無い"
    );
    // MIXKEEP: full 層の attn mix で D2H を飛ばし、qkv がデバイスから読む。
    assert!(
        qwen4exp_src().contains("if Self::pf_mix_keep_layer(flat_attn, nt, self.p.layer_kind(il).ok()) {")
            && qwen4exp_src().contains("crate::cuda::pf_mixed_keep_dev(mixed_flat.as_ptr(), nt, e);"),
        "mix の D2H を飛ばす分岐が無い"
    );
    // task 317: ゲートは層種別ごと (full = MIXKEEP、ssm = MIXKEEP_SSM)。
    // task 3786: 短い nt のぶん (`DENNO_PF_MIX_D2H`) を同じ match に足した。
    assert!(
        qwen4exp_src().contains("Some(LayerKind::FullAttn) => {")
            && qwen4exp_src().contains("crate::cuda::pf_mix_keep_on()")
            && qwen4exp_src().contains("crate::cuda::pf_mix_keep_ssm_on() && pf_gdn_chain_on()")
            && qwen4exp_src().contains("crate::cuda::pf_mix_d2h_on()"),
        "MIXKEEP の層種別の切り分けが無い"
    );
    assert!(
        cuda_rs().contains("let xptr = match pf2_dev_x(x, nt, e) {")
            && cuda_rs().contains("fn pf2_dev_x(x: &[f32], nt: usize, e: usize) -> Option<CUdeviceptr> {"),
        "qkv がデバイス入力を読む経路が無い"
    );
    assert!(
        cuda_rs().contains("pub(crate) fn pf_mixed_restore_host("),
        "dev-only を降ろす経路が無い (古いバイト列で計算する)"
    );
    assert!(
        QWEN_ATTN_SRC.contains("crate::cuda::pf_mixed_restore_host(flat.as_ptr() as *mut f32, nt, e);")
            && QWEN_ATTN_SRC.contains("crate::cuda::pf_mixed_restore_host(flat.as_ptr() as *mut f32, nt, n_embd);"),
        "attn 側に dev-only の埋め戻しが無い"
    );
}

/// task 230: full attention の入口 (MIXKEEP の埋め戻しを検査する)。
const QWEN_ATTN_SRC: &str = include_str!("../../src/model/qwen4exp_attn.rs");
