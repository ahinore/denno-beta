use crate::*;

/// ゲートが既定 on (lab t222b で採用) で、`pf_full_out` の起動が v2 と従来で切り替わること。
#[test]
fn pf222_attn_pf2_gate_is_wired_and_default_on() {
    let at = cuda_rs()
        .find("pub(crate) fn pf_attn_tc_from_value(")
        .expect("pf_attn_tc_from_value が無い");
    let body = &cuda_rs()[at..];
    let end = body.find("\n}").expect("関数の終わりが無い");
    let body = &body[..end];
    assert!(
        body.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "明示的な真値を受ける形でない"
    );
    assert!(
        body.contains("None => true"),
        "既定が on でない (lab t222b で採用)"
    );
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_PF_ATTN_TC\")"),
        "DENNO_PF_ATTN_TC を env から読んでいない"
    );
    // 起動の切り替え: ゲートと形 (dh) と PTX の有無を見て、ダメなら従来カーネルへ。
    // task 230: v3 (DENNO_PF_ATTN_V3) が優先で、v2 はその次。
    assert!(
        cuda_rs().contains("let use_v2 = !use_v3\n                    && pf_attn_tc_on()")
            && cuda_rs().contains("&& dh == ATTN_PF2_DH")
            && cuda_rs().contains("&& !ctx.f_attn_pf2.is_null();"),
        "pf_full_out が v2 の形 (dh / PTX) を検査していない"
    );
    // 従来カーネルへの切り戻しが else 側に残っていること。
    assert!(
        cuda_rs().contains("ctx.f_attn_pf2,")
            && cuda_rs().contains("(attn_pf_sh_f(dh) * 4) as u32,"),
        "v2 が使えないときの従来カーネルへの切り戻しが無い"
    );
    // PTX 名と引数 (12 個) の一致。
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill2\\0\""),
        "cuda.rs が dno_attention_prefill2 を読んでいない"
    );
    let sig = ATTN_PF2_SRC
        .find("extern \"C\" __global__ void dno_attention_prefill2(")
        .expect("入口が無い");
    let head = &ATTN_PF2_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    // 行コメントを落としてから , を数える (コメント内の , を拾わない)。
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    let nargs = code.matches(',').count();
    assert_eq!(nargs, 11, "引数の数が従来カーネル (12 個) と違う");
}
