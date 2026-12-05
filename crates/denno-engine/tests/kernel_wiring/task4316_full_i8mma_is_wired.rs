// ---------------------------------------------------------------------------
// task 4316: full 層の Q8_0 射影 (融合 qkv / out) を、ssm と同じ行スケール
// int8 GEMM (`dno_gemm_tc_i8_quant2` + `dno_gemm_tc_i8_w3`) で回す
// `DENNO_PF_FULL_I8MMA` (既定 on) の配線。
// ---------------------------------------------------------------------------

use crate::*;

/// ゲート関数・選択関数・3 つの呼び出し・台帳 (env / gate_audit / docs) が
/// 揃っていること。
#[test]
fn task4316_full_i8mma_is_wired() {
    let cuda = cuda_rs();
    // 1. ゲート関数は既定 on (bool_or(.., true)) で env を読む。
    let at = cuda
        .find("pub(crate) fn pf_full_i8mma_on(")
        .expect("pf_full_i8mma_on が無い");
    let body = &cuda[at..];
    let body = &body[..body.find("\n}").expect("関数の終わりが無い")];
    assert!(
        body.contains("std::env::var(\"DENNO_PF_FULL_I8MMA\")"),
        "DENNO_PF_FULL_I8MMA を env から読んでいない"
    );
    assert!(
        body.contains("bool_or(") && body.contains("true"),
        "既定が on でない"
    );
    // 2. 選択関数は Q8_0 の形を見て、撃てなければ従来の pf2_gemm へ落ちる。
    let at = cuda
        .find("pub(crate) fn pf2_gemm_full(")
        .expect("pf2_gemm_full が無い");
    let body = &cuda[at..];
    let body = &body[..body.find("\n}").expect("関数の終わりが無い")];
    assert!(
        body.contains("pf_full_i8mma_on()") && body.contains("pf_q8_i8mma_eligible("),
        "ゲートと形の判定が無い"
    );
    assert!(
        body.contains("q8_i8mma_prepare(") && body.contains("q8_i8mma_gemm("),
        "int8 GEMM を撃っていない"
    );
    assert!(
        body.contains("pf2_gemm(ctx, w, kind, x, y, nt, n_in, n_out)"),
        "従来の GEMM への切り戻しが無い"
    );
    // 発火を数える (分岐が実際に通った証拠)。
    assert!(
        body.contains("PF_FULL_I8MMA_HITS") && body.contains("fetch_add(1"),
        "int8 経路の発火を数えていない"
    );
    // 3. full の射影が pf2_gemm_full を通る (q / k / v の 3 本 + 融合 qkv 1 本 + out 1 本)。
    assert_eq!(
        cuda.matches("pf2_gemm_full(ctx,").count(),
        5,
        "pf2_gemm_full の呼び出しが 5 つ (q/k/v + 融合 qkv + out) でない"
    );
    // 4. 環境変数台帳 (既定 on)。
    let env = include_str!("../../src/env_gates.rs");
    assert!(
        env.contains("\"DENNO_PF_FULL_I8MMA\""),
        "KNOWN_ENV_GATES に無い"
    );
    assert!(
        env.contains("(\"DENNO_PF_FULL_I8MMA\", \"on\")"),
        "KNOWN_ENV_DEFAULTS で既定 on でない"
    );
    // 5. gate_audit の既定 on 台帳に、ssm と同じ PTX で載っている。
    let audit = include_str!("../../src/gate_audit.rs");
    let at = audit
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let table = &audit[at..];
    let row = table
        .find("env: \"DENNO_PF_FULL_I8MMA\"")
        .expect("DEFAULT_ON_GATES に DENNO_PF_FULL_I8MMA が無い");
    let row = &table[row..];
    let row = &row[..row.find('}').expect("行の終わりが無い")];
    assert!(
        row.contains("ptx: \"kernels_gemm_tc_i8.ptx\""),
        "PTX が ssm の int8 GEMM と違う"
    );
    assert!(
        row.contains("\"dno_gemm_tc_i8_quant2\"") && row.contains("\"dno_gemm_tc_i8_w3\""),
        "必要なエントリ (quant2 / w3) が無い"
    );
    // 6. docs/ENV_GATES.md に既定 on で載っている。
    let docs = include_str!("../../../../docs/ENV_GATES.md");
    assert!(
        docs.contains("DENNO_PF_FULL_I8MMA"),
        "docs/ENV_GATES.md に無い (gen-env-gates で再生成)"
    );
}
