// ---------------------------------------------------------------------------
// task 4661: prefill expert の gu (IQ2_S / IQ3_XXS) の dequant を整数の
// 固定小数点へ置き換えるゲート `DENNO_PF_EXP_GU_OPT` の配線。
//
// ncu (t4362b、`gu_iq2s` 14k、520.96 us) の読み: 最も忙しいパイプは FP64 56.5%
// (f64 演算は無いので実体は変換命令)、次が ALU 26%、占有 30.2% (register 126)。
//
// 検査する点:
//   1. ゲートが既定 off で、台帳 (env_gates / gate_audit) と docs に載っている
//   2. .cu に `_opt` の 2 本が居て、IQ2_S は整数の積 + シフトで丸める
//   3. ホストは `_opt` を BM=128 / 非 BYTOK の起動形と**対で**選ぶ
//      (BM=256 版 / BYTOK 版とは排他)
//   4. PTX に `_opt` が無い回は従来版へ落ちる (has_opt の門)
//   5. 真理値表
// ---------------------------------------------------------------------------

const MOE_PF: &str = include_str!("../../src/cuda/moe_pf.rs");
const CTX: &str = include_str!("../../src/cuda/ctx.rs");
const MOD: &str = include_str!("../../src/cuda/mod.rs");
const EXP_PF: &str = include_str!("../../src/model/exp_pf.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const CU: &str = include_str!("../../kernels/kernels_exp_iq_tc8q3.cu");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. 既定 on (lab t4661a で採択) で、台帳と文書に載っている。
#[test]
fn task4661_gate_defaults_on_and_is_registered() {
    assert!(
        EXP_PF.contains("pub const DEFAULT_PF_EXP_GU_OPT: bool = true;"),
        "既定 on でない (lab t4661a で採択した)"
    );
    assert!(
        EXP_PF.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_PF_EXP_GU_OPT)"),
        "bool_or 形の既定読みでない"
    );
    assert!(
        ENV_GATES.contains("\"DENNO_PF_EXP_GU_OPT\""),
        "KNOWN_ENV_GATES に無い"
    );
    assert!(
        DOC.contains("DENNO_PF_EXP_GU_OPT"),
        "docs/ENV_GATES.md に無い"
    );
    // 既定 on のゲートは PTX の台帳 (DEFAULT_ON_GATES) に載る。
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_EXP_GU_OPT\""),
        "DEFAULT_ON_GATES に無い"
    );
    assert!(
        GATE_AUDIT.contains("on: crate::model::exp_pf::pf_exp_gu_opt_on,"),
        "既定 on の台帳が GU_OPT を読んでいない"
    );
    // 既定 off の台帳には載せない (二重登録は既定の解釈が矛盾する)。
    let off_at = GATE_AUDIT
        .find("pub const DEFAULT_OFF_GATES")
        .expect("DEFAULT_OFF_GATES が無い");
    let off = &GATE_AUDIT[off_at..];
    assert!(
        !off.contains("env: \"DENNO_PF_EXP_GU_OPT\""),
        "既定 off の台帳にも載っている"
    );
}

/// 2. .cu に `_opt` の実体があり、IQ2_S は整数の積 + シフトで丸める。
#[test]
fn task4661_the_kernel_rounds_with_integers() {
    for n in ["dno_exp_tc8q3_gu_iq2s_opt", "dno_exp_tc8q3_gu_iq3xxs_opt"] {
        assert!(CU.contains(n), "{n} が kernels_exp_iq_tc8q3.cu に無い");
        assert!(MOD.contains(n), "カーネル名 {n} がホストに無い");
    }
    assert!(
        CU.contains("t8q2_body_gu_v3<0, false, true>"),
        "IQ2_S の整数 dequant 版が実体化されていない"
    );
    assert!(
        CU.contains("t8q2_body_gu_v3<1, false, true>"),
        "IQ3_XXS の `_opt` が実体化されていない"
    );
    // 8 値あたり 1 回の固定小数点化 + 整数の積 + 丸めのシフト。
    let at = CU
        .find("t8q2_w8_iq2s_s_opt")
        .expect("整数 dequant の関数が無い");
    let body = &CU[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(
        body.contains("__float2int_rn(mul * 1048576.0f)"),
        "mul を 2^20 の固定小数点へ落としていない"
    );
    assert!(
        body.contains("(gv * mfix + 524288) >> 20"),
        "整数の積 + シフトで丸めていない"
    );
    assert!(
        !body.contains("__float2int_rn(gv * mul)"),
        "従来の per-element 変換が残っている"
    );
}

/// 3. ホストは `_opt` を BM=128 / 非 BYTOK の起動形と対で選ぶ。
#[test]
fn task4661_picks_the_opt_gu_in_pair_with_the_launch_shape() {
    let at = MOE_PF
        .find("} else if gu_tile.0 != EXTC8_BM2")
        .expect("_opt の選択が無い");
    let body = &MOE_PF[at..];
    let body = &body[..body
        .find("} else {\n                                gu_base")
        .unwrap_or(body.len())];
    assert!(
        body.contains("crate::model::exp_pf::pf_exp_gu_opt_on()"),
        "GU_OPT のゲートを読んでいない"
    );
    assert!(
        body.contains("match tc.gu_opt(slot_g) {"),
        "gu_opt を引いていない"
    );
    assert!(
        body.contains("None => gu_base,"),
        "無い回に従来版へ落ちない"
    );
    assert!(
        body.contains("[pf-guopt] gu の整数 dequant 版を使う"),
        "発火の記録が無い (緑は分岐の証拠ではない)"
    );
    assert!(
        body.contains("gu_tile.0 != EXTC8_BM2"),
        "BM=256 の起動形と `_opt` (BM=128) を混ぜる門が無い"
    );
    assert!(
        CTX.contains("pub(crate) fn gu_opt(&self, slot_gu: usize) -> Option<CUfunction>"),
        "TcSet::gu_opt が無い"
    );
    // 引数の数は従来と同じ 13。
    assert_eq!(
        MOD.matches("TC8Q3_GU_NARGS: usize = 13").count(),
        1,
        "gu の引数の数が変わっている"
    );
}

/// 4. PTX に `_opt` が無い回は従来版へ落ちる。
#[test]
fn task4661_missing_opt_kernels_fall_back() {
    assert!(
        MOE_PF.contains("has_opt = ptx_entry_params(&text, \"dno_exp_tc8q3_gu_iq2s_opt\")"),
        "_opt の有無を見ていない"
    );
    assert!(
        MOE_PF.contains("let gu_opt: Option<[CUfunction; 2]> = if has_opt {"),
        "無い回に None を焼き付けていない"
    );
}

/// 5. 真理値表 (既定 on、明示的な偽値だけ off)。
#[test]
fn task4661_gate_truth_table() {
    use denno_engine::model::exp_pf::pf_exp_gu_opt_from_value as on;
    for v in [None, Some(""), Some(" ON ")] {
        assert!(on(v), "{v:?} で既定 (on) にならない");
    }
    for v in [Some("0"), Some("off"), Some("false"), Some("no")] {
        assert!(!on(v), "{v:?} で off にならない");
    }
    for v in [Some("1"), Some("on"), Some("true"), Some("yes")] {
        assert!(on(v), "{v:?} で on にならない");
    }
}
