use crate::*;

/// task 617: F32 の inject 重みを BF16 に丸めて k 分割 GEMV へ載せる配線。
///
/// - ゲート名 (`DENNO_PF_INJ_F32_BF16`) と既定 on (t617a/t617b で採否 yes)
/// - `pf_weight` の F32 腕が `pf_inj_bf16_shape` を見て `PF_INJ_BF_W` へ BF16 写しを上げる
/// - 撃った回数 (`inj2_calls=`) を `[pf-mix-kprof]` に出す
#[test]
fn pf_inj_f32_bf16_is_wired() {
    assert!(
        cuda_rs().contains("pub const PF_INJ_F32_BF16_ENV: &str = \"DENNO_PF_INJ_F32_BF16\";"),
        "ゲート名が無い"
    );
    let i = cuda_rs()
        .find("pub(crate) fn pf_inj_f32_bf16_from_value")
        .expect("pf_inj_f32_bf16_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(300).collect();
    assert!(
        body.contains("None => true,"),
        "既定が on でない (t617a/t617b で採否 yes): {body}"
    );
    assert!(
        body.contains("\"off\"") && body.contains("\"false\"") && body.contains("\"no\""),
        "明示 off の表が変わった: {body}"
    );
    // pf_weight の F32 腕: BF16 写しの表と形の判定。
    let w = cuda_rs()
        .find("fn pf_weight(")
        .expect("pf_weight が無い");
    let arm: String = cuda_rs()[w..].chars().take(2200).collect();
    for s in [
        "pf_inj_f32_bf16_on()",
        "mix_inj2_on()",
        "pf_inj_bf16_shape(l.k, l.n)",
        "PF_INJ_BF_W",
        "f32_bytes_to_bf16_bytes(l.blocks)",
        "Some((p, PfWKind::Bf16))",
    ] {
        assert!(arm.contains(s), "pf_weight の F32 腕に {s} が無い");
    }
    // 発火の計数が台帳に出る。
    assert!(cuda_rs().contains("| inj2_calls={inj2}"), "inj2_calls= が無い");
    assert!(
        cuda_rs().contains("if tag == \"inject\" {"),
        "inject のときだけ数えていない"
    );
}
