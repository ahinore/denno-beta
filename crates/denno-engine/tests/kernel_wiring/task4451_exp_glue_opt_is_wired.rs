// ---------------------------------------------------------------------------
// task 4451: prefill の expert 糊 (gather した行の int8 量子化) を**トークン単位
// の 1 回**へ畳むゲート `DENNO_PF_EXP_GLUE_OPT` の配線。
//
// 検査する点:
//   1. ゲートが `q_on` と BYTOK 版の gu の有無の両方で読まれる
//   2. トークン単位の量子化を**グループの前**に 1 回だけ撃つ (恒等行表 + ntok)
//   3. `pf_launch_group_tc8q` に `quant_pre` が渡り、グループ内の quant を飛ばす
//   4. gu は BYTOK 版と対で選ぶ (BM=256 を選んだ回は BM=256 の BYTOK 版)
//   5. .cu の BYTOK 版が `rows` でトークン番号を引く (13 引数は従来と同じ)
//   6. 既定 off で、台帳 (env_gates / gate_audit) と docs に載っている
// ---------------------------------------------------------------------------

const MOE_PF: &str = include_str!("../../src/cuda/moe_pf.rs");
const GEMM: &str = include_str!("../../src/cuda/gemm.rs");
const CTX: &str = include_str!("../../src/cuda/ctx.rs");
const MOD: &str = include_str!("../../src/cuda/mod.rs");
const EXP_PF: &str = include_str!("../../src/model/exp_pf.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const CU: &str = include_str!("../../kernels/kernels_exp_iq_tc8q3.cu");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. ゲートは `q_on` と BYTOK 版の有無の両方で読む (無い PTX では従来経路)。
#[test]
fn task4451_gate_needs_q_on_and_the_tok_kernels() {
    let at = MOE_PF
        .find("let tok_q = q_on")
        .expect("tok_q の判定が無い");
    let body = &MOE_PF[at..];
    let body = &body[..body.find(';').unwrap_or(body.len())];
    assert!(
        body.contains("exp_pf::exp_glue_opt_on()"),
        "GLUE_OPT のゲートを読んでいない"
    );
    assert!(body.contains("gu_tok(slot_g)"), "BYTOK 版 gu の有無を見ていない");
    assert!(
        body.contains("gu_bm256_tok(slot_g)"),
        "BM=256 の BYTOK 版の有無を見ていない"
    );
}

/// 2. トークン単位の量子化をグループの前に 1 回だけ撃つ。
#[test]
fn task4451_quantizes_tokens_once_before_the_group_loop() {
    let at = MOE_PF
        .find("if tok_q {\n                if let Some(qf) = tc_kernels.and_then(|t| t.quant())")
        .expect("トークン単位の量子化の起動が無い");
    let body = &MOE_PF[at..];
    let body = &body[..body.find("// 2. グループごとに上げて計算する。").expect("グループのループが無い")];
    assert!(
        body.contains("(ntok * nb) as u64"),
        "行数が ntok でない (gather した行のまま)"
    );
    assert!(body.contains("let mut pr = rid;"), "行表が恒等表 (rows_id) でない");
    assert!(
        body.contains("exp_pf::note_glue_quant_pre();"),
        "発火が数えられていない"
    );
}

/// 3. `quant_pre` が tc8q の起動まで渡り、グループ内の quant を飛ばす。
#[test]
fn task4451_quant_pre_reaches_the_launch_and_skips_the_group_quant() {
    let at = GEMM
        .find("pub(crate) unsafe fn pf_launch_group_tc8q(")
        .expect("pf_launch_group_tc8q が無い");
    let body = &GEMM[at..];
    let body = &body[..body.find("\n}\n").unwrap_or(body.len())];
    assert!(body.contains("quant_pre: bool,"), "quant_pre の引数が無い");
    assert!(
        body.contains("if !quant_pre {"),
        "グループ内の quant を飛ばしていない"
    );
    // 置き場のポインタは動かさない (BYTOK 版が rows でトークン番号を引く)。
    assert!(
        !body.contains("xq_g"),
        "xq のポインタを動かしている (BYTOK では絶対のトークン番号で引く)"
    );
    // 呼び出し側は `tok_q` を渡す。
    assert!(
        MOE_PF.contains("                                gu_tile,\n                                tok_q,"),
        "呼び出しが quant_pre を渡していない"
    );
}

/// 4. gu は BYTOK 版と**対で**選ぶ (起動形とカーネルは必ず対)。
#[test]
fn task4451_picks_the_tok_gu_in_pair_with_the_launch_shape() {
    let at = MOE_PF
        .find("let gu_launch = if tok_q {")
        .expect("gu の選択が無い");
    let body = &MOE_PF[at..];
    let body = &body[..body.find("} else {\n                                gu_base").unwrap_or(body.len())];
    assert!(
        body.contains("if gu_tile.0 == EXTC8_BM2"),
        "BM=256 を選んだ回に BM=128 の BYTOK 版を選んでいる"
    );
    assert!(body.contains("tc.gu_bm256_tok(slot_g)"), "BM=256 の BYTOK 版が無い");
    assert!(body.contains("tc.gu_tok(slot_g)"), "BM=128 の BYTOK 版が無い");
    // PTX の ABI は従来と同じ 13 引数。
    assert_eq!(
        MOD.matches("TC8Q3_GU_NARGS: usize = 13").count(),
        1,
        "gu の引数の数が変わっている"
    );
    for n in [
        "dno_exp_tc8q3_gu_iq2s_tok",
        "dno_exp_tc8q3_gu_iq3xxs_tok",
        "dno_exp_tc8q3_gu_iq2s_bm256_tok",
        "dno_exp_tc8q3_gu_iq3xxs_bm256_tok",
    ] {
        assert!(MOD.contains(n), "カーネル名 {n} がホストに無い");
        assert!(CU.contains(n), "{n} が kernels_exp_iq_tc8q3.cu に無い");
    }
    assert!(
        CTX.contains("pub(crate) fn gu_tok(&self, slot_gu: usize) -> Option<CUfunction>"),
        "TcSet::gu_tok が無い"
    );
    assert!(
        CTX.contains("pub(crate) fn gu_bm256_tok(&self, slot_gu: usize) -> Option<CUfunction>"),
        "TcSet::gu_bm256_tok が無い"
    );
}

/// 5. .cu の BYTOK 版は `rows` (行 → トークン番号) で xq を引く。
#[test]
fn task4451_the_kernel_indexes_xq_by_token() {
    assert!(
        CU.contains("const size_t xr0 = v0 ? (BYTOK ? (size_t)rows[s.ro + tok0] : (size_t)(rb + tok0)) : 0u;"),
        "BYTOK のとき rows でトークン番号を引いていない"
    );
    // BYTOK の実体は 2 つ (v3 = BM=128、v3m2 = BM=256)。
    assert!(
        CU.contains("t8q2_body_gu_v3<0, true>") && CU.contains("t8q2_body_gu_v3<1, true>"),
        "BM=128 の BYTOK 版が実体化されていない"
    );
    assert!(
        CU.contains("t8q2_body_gu_v3m2<0, true>") && CU.contains("t8q2_body_gu_v3m2<1, true>"),
        "BM=256 の BYTOK 版が実体化されていない"
    );
    // 従来版は BYTOK=false で 1 行も変えない。
    assert!(CU.contains("t8q2_body_gu_v3<0, false>"), "従来の v3 が消えた");
    assert!(CU.contains("t8q2_body_gu_v3m2<1, false>"), "従来の v3m2 が消えた");
}

/// 6. 既定 off で、台帳と文書に載っている。
#[test]
fn task4451_gate_defaults_off_and_is_registered() {
    assert!(
        EXP_PF.contains("pub const DEFAULT_EXP_GLUE_OPT: bool = false;"),
        "既定 off でない"
    );
    assert!(
        EXP_PF.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_EXP_GLUE_OPT)"),
        "bool_or 形の既定読みでない"
    );
    assert!(
        ENV_GATES.contains("\"DENNO_PF_EXP_GLUE_OPT\""),
        "KNOWN_ENV_GATES に無い"
    );
    assert!(DOC.contains("DENNO_PF_EXP_GLUE_OPT"), "docs/ENV_GATES.md に無い");
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_EXP_GLUE_OPT\""),
        "DEFAULT_OFF_GATES に無い"
    );
    assert!(
        GATE_AUDIT.contains("crate::model::exp_pf::exp_glue_opt_from_value"),
        "既定 off の probe が GLUE_OPT を読んでいない"
    );
}

/// 7. ゲートの真理値表 (明示的な真値だけ on)。
#[test]
fn task4451_gate_truth_table() {
    use denno_engine::model::exp_pf::exp_glue_opt_from_value as on;
    for v in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no")] {
        assert!(!on(v), "{v:?} で off にならない");
    }
    for v in [Some("1"), Some("on"), Some("true"), Some("yes")] {
        assert!(on(v), "{v:?} で on にならない");
    }
}
