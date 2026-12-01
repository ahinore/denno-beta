use crate::*;

/// 3 本は lab t222b で採用して既定 on・sh4 は既定 off。配線も見る。
#[test]
fn pf222_sn3_gates_are_wired_and_default_on() {
    // 純関数の既定は lib 側の `pf_sn3_gate_truth_table` が固定する。
    // ここでは「明示的な偽値で切れる形」と env 名の実在を見る。
    for (fname, env, default_on) in [
        ("pf_tc_shared3_from_value", "DENNO_PF_TC_SHARED3", true),
        ("pf_mix_tc_from_value", "DENNO_PF_MIX_TC", true),
        ("pf_mix_q8_tc_from_value", "DENNO_PF_MIX_Q8TC", true),
        ("pf_tc_shared4_from_value", "DENNO_PF_TC_SHARED4", false),
    ] {
        let at = cuda_rs()
            .find(&format!("pub(crate) fn {fname}("))
            .unwrap_or_else(|| panic!("{fname} が無い"));
        let body = &cuda_rs()[at..];
        let end = body.find("\n}").expect("関数の終わりが無い");
        let body = &body[..end];
        assert!(
            body.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
            "{fname} が明示的な真値を受ける形でない"
        );
        if default_on {
            assert!(body.contains("None => true"), "{fname} の既定が on でない");
        } else {
            assert!(
                !body.contains("None => true") && !body.contains("_ => true"),
                "{fname} の既定が on になっている"
            );
        }
        // ゲートは env から読む (強制はテスト用の static)。
        assert!(
            cuda_rs().contains(&format!("std::env::var(\"{env}\")")),
            "{env} を env から読んでいない"
        );
    }
    // shared: sh4 (tc2, N>=2048) → sn3 → sn2 → 従来の順で、sn3 が sn2 より先。
    let shared_at = cuda_rs()
        .find("fn pf2_gemm_shared(")
        .expect("pf2_gemm_shared が無い");
    let shared = &cuda_rs()[shared_at..];
    let sh4_at = shared
        .find("pf_tc_shared4_on() && pf_tc_shared4_eligible(")
        .expect("shared に sh4 の分岐が無い");
    let sn3_at = shared
        .find("pf_tc_shared3_on() && pf_tc_sn3_eligible(")
        .expect("shared に sn3 の分岐が無い");
    let sn2_at = shared
        .find("pf_tc_shared2_on() && pf_tc_smalln2_eligible(")
        .expect("shared に sn2 の分岐が無い");
    assert!(
        sh4_at < sn3_at && sn3_at < sn2_at,
        "shared の分岐順が sh4 → sn3 → sn2 でない"
    );
    // mix: BF16 (既定 on) と Q8_0 (task 301、既定 on) の down / up を sn3 に渡すこと。
    assert!(
        cuda_rs().contains(
            "PfWKind::Bf16 if pf_mix_tc_on() => Some((crate::kquant::GgmlType::Bf16, kk * 2))"
        ) && cuda_rs().contains(
            "PfWKind::Quant(crate::kquant::GgmlType::Q8_0, _, rb, _) if pf_mix_q8_tc_on()"
        ),
        "mix の BF16 / Q8_0 経路が sn3 に繋がっていない"
    );
    assert!(
        cuda_rs().contains("return sn3_gemm_launch(ctx, fns, ty, w, x, y, nt, kk, nn, rb)"),
        "mix の sn3 起動が行バイト数を型から渡していない"
    );
    // 入力の下限: 64 行未満 (19 トークンの next turn) は従来経路のまま。
    assert!(
        cuda_rs().contains("&& nt >= min_m.max(SN3_BM)"),
        "sn3 の行数の下限が SN3_BM でない"
    );
}
