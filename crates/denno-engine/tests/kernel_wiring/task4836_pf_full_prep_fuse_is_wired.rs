// ---------------------------------------------------------------------------
// task 4836: full 層の前処理の融合 (`DENNO_PF_FULL_PREP_FUSE`) の配線。
//
// 検査する点:
//   1. ゲートは読み取りサイトで `bool_or(..., false)` (既定 off) を直接読む
//   2. 融合版のカーネルは `kernels_pf2.ptx` の別ローダで引き、無ければ従来経路
//      (古い PTX でも既存の qknorm/gate_mul を壊さない)
//   3. 2 乗和はブロック並列の木 (thread 0 の逐次ループではない)
//   4. k / v の bf16 は norm/rope と gather の同じパスで書き、書いた行を
//      `pf_attn_v4_kv_wrote` で記録する
//   5. `pf_attn_v4_kv_prepare` は記録が一致したときだけ変換カーネルを飛ばす
//      (印は 1 回だけ消費する)
//   6. 発火を `pf_full_prep_fuse_hits()` で数える (緑は分岐の証拠ではない)
//   7. 台帳 (env_gates / gate_audit) と docs に載っている
// ---------------------------------------------------------------------------

const PF_CHAIN: &str = include_str!("../../src/cuda/pf_chain.rs");
const ATTN: &str = include_str!("../../src/cuda/attn.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const CU: &str = include_str!("../../kernels/kernels_pf2.cu");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. ゲートは読み取りサイトで `bool_or(env, true)` を直接読む (既定 on)。
#[test]
fn task4836_gate_is_read_directly_default_on() {
    let at = PF_CHAIN
        .find("pub(crate) fn pf_full_prep_fuse_on() -> bool {")
        .expect("pf_full_prep_fuse_on が無い");
    let body = &PF_CHAIN[at..];
    let body = &body[..body.find("\n}\n").expect("関数の終端が無い")];
    assert!(
        body.contains("std::env::var(\"DENNO_PF_FULL_PREP_FUSE\")"),
        "ゲートが env を読んでいない"
    );
    assert!(
        body.contains("denno_telemetry::env_parse::bool_or("),
        "bool_or を通していない"
    );
    // 既定は 1 行の `bool_or(..., true)` (env_gate_defaults_3654 のリテラル検出に
    // 合う形。複数行に割ると既定を文書と突き合わせられない)。
    assert!(
        body.contains(".ok().as_deref(), true)"),
        "既定が true でない (lab t4836b で既定 on)"
    );
}

/// 2. 融合版は別ローダで引く (無ければ None = 従来経路)。
#[test]
fn task4836_fused_kernels_have_their_own_loader() {
    assert!(
        PF_CHAIN.contains("fn pf2b_kernels() -> Option<&'static Pf2bKernels>"),
        "別ローダ pf2b_kernels が無い"
    );
    assert!(
        PF_CHAIN.contains("b\"dno_pf2_qknorm_rope_par\\0\"")
            && PF_CHAIN.contains("b\"dno_pf2_gather16\\0\""),
        "融合版のエントリ名が無い"
    );
    // 既存の pf2_kernels は 2 本のまま (壊さない)。
    assert!(
        PF_CHAIN.contains("kr.qknorm_rope,") && PF_CHAIN.contains("kr.gate_mul,"),
        "従来の qknorm/gate_mul の起動が消えた"
    );
}

/// 3. 2 乗和はブロック並列の木で、thread 0 の逐次ループではない。
#[test]
fn task4836_sum_is_a_block_parallel_tree() {
    let at = CU
        .find("extern \"C\" __global__ void dno_pf2_qknorm_rope_par(")
        .expect("dno_pf2_qknorm_rope_par が無い");
    let body = &CU[at..];
    let body = &body[..body.find("\n}\n").expect("カーネルの終端が無い")];
    assert!(
        body.contains("__shfl_down_sync(0xffffffffu, sq, off)"),
        "warp 内の木が無い"
    );
    assert!(
        body.contains("__shfl_down_sync(0xffffffffu, v, off)"),
        "warp 間の木が無い"
    );
    // 従来カーネルの逐次ループ (thread 0 が i 昇順) が残っていないこと。
    assert!(
        !body.contains("for (int i = 0; i < cols; ++i)"),
        "逐次ループが残っている"
    );
}

/// 4. k / v の bf16 は同じパスで書き、書いた行を記録する。
#[test]
fn task4836_bf16_kv_is_written_in_the_same_pass() {
    assert!(
        CU.contains("out16[o] = dno_pf2_bf16_rne(sh[d]);"),
        "k の bf16 出力が qknorm カーネルに無い"
    );
    assert!(
        CU.contains("dst16[o] = dno_pf2_bf16_rne(v);"),
        "v の bf16 出力が gather16 に無い"
    );
    assert!(
        PF_CHAIN.contains("crate::cuda::pf_attn_v4_kv_wrote(pos0, nt);"),
        "書いた行の記録が無い"
    );
    assert!(
        PF_CHAIN.contains("crate::cuda::pf_attn_v4_kv_reserve(kv, t_total)"),
        "bf16 の置き場の先取りが無い"
    );
    assert!(
        PF_CHAIN.contains("let kv16 = if pf_full_prep_fuse_on()"),
        "ゲートが融合経路の入口に無い"
    );
}

/// 5. 変換カーネルは印が一致したときだけ飛ぶ (印は 1 回だけ消費)。
#[test]
fn task4836_prepare_skips_the_conversion_only_once() {
    assert!(
        ATTN.contains("let wrote = g.wrote.take();"),
        "印の消費が無い (持ち越すと次の層で変換が飛ぶ)"
    );
    assert!(
        ATTN.contains("if matches!(wrote, Some((p0, n)) if p0 == pos0 && n == nt)"),
        "一致判定が無い"
    );
    assert!(
        ATTN.contains("pub(crate) fn pf_attn_v4_kv_wrote(pos0: usize, nt: usize)"),
        "記録の関数が無い"
    );
    // 従来の変換の起動は残っている (印が無い回は今までどおり)。
    assert!(
        ATTN.contains("fns.conv,"),
        "変換カーネルの起動が消えた"
    );
}

/// 6. 発火を数える (緑は分岐の証拠ではない)。
#[test]
fn task4836_hits_are_counted() {
    assert!(
        PF_CHAIN.contains("static PF_FULL_PREP_FUSE_HITS"),
        "発火のカウンタが無い"
    );
    assert!(
        PF_CHAIN.contains("pub fn pf_full_prep_fuse_hits() -> u64"),
        "カウンタの読み出しが無い"
    );
    assert_eq!(
        PF_CHAIN
            .matches("PF_FULL_PREP_FUSE_HITS.fetch_add(1")
            .count(),
        2,
        "q/k と v の 2 箇所で数えていない"
    );
}

/// 7. 台帳と docs に載っている。
#[test]
fn task4836_gate_is_registered() {
    assert!(
        ENV_GATES.contains("\"DENNO_PF_FULL_PREP_FUSE\","),
        "env_gates に無い"
    );
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_FULL_PREP_FUSE\","),
        "gate_audit に無い"
    );
    // 既定 on の台帳に載っている (opt-in 側ではない)。
    let on_at = GATE_AUDIT
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let opt_at = GATE_AUDIT
        .find("pub const OPT_IN_PTX_GATES")
        .expect("OPT_IN_PTX_GATES が無い");
    let me = GATE_AUDIT
        .find("env: \"DENNO_PF_FULL_PREP_FUSE\",")
        .expect("台帳に無い");
    assert!(on_at < me && me < opt_at, "DEFAULT_ON_GATES に無い");
    assert!(
        GATE_AUDIT.contains("\"dno_pf2_qknorm_rope_par\", \"dno_pf2_gather16\""),
        "gate_audit のエントリが違う"
    );
    assert!(
        DOC.contains("| `DENNO_PF_FULL_PREP_FUSE` |"),
        "docs/ENV_GATES.md に無い"
    );
}
