// ---------------------------------------------------------------------------
// task 4321: 行スケール版 (`dno_gemm_tc_i8_w3`) の重みを 4 B/8 B 整列へ 1 回だけ
// 詰め替え (`dno_gemm_tc_i8_pack5`)、8 B 整列の `ld.shared.v2.b32` 1 本で B 断片を
// 読む版 (`dno_gemm_tc_i8_w6`) の配線。ゲートは `DENNO_PF_Q8_I8MMA5`。
// ---------------------------------------------------------------------------

/// カーネル / ホスト / 台帳の 4 点が揃っていること。
#[test]
fn task4321_q8_i8mma5_pack5_is_wired() {
    let src = include_str!("../../kernels/kernels_gemm_tc_i8.cu");

    // 1. 2 つの入口が PTX の名前で引ける形で存在する。
    for name in ["dno_gemm_tc_i8_pack5", "dno_gemm_tc_i8_w6"] {
        assert!(
            src.contains(&format!("extern \"C\" __global__ void {name}(")),
            "入口 {name} が無い"
        );
    }

    // 2. 詰め替えは 34 B ブロックの 2 mod 4 を funnel shift で抜く。
    assert!(
        src.contains("__funnelshift_r(a[0], a[1], 16)"),
        "2 mod 4 の 4 B 読みが funnel shift でない"
    );

    // 3. GEMM は 8 B 整列の v2.b32 (uint2) 1 本で B 断片を読む。
    let at = src.find("void dno_gi5_body(").expect("dno_gi5_body が無い");
    let body = &src[at..];
    let body = &body[..body.find("// w6: 詰め替え済み").unwrap_or(body.len())];
    assert!(
        body.contains("base + (j * 8 + g) * GI5_ROW + b * 32 + 8 * t"),
        "B 断片が 8 B 整列の位置から読まれていない"
    );
    // 活性は 2 本 (tok[r][0] / tok[r][1])、重みは 1 本。
    assert_eq!(
        body.matches("const uint2 v = *reinterpret_cast<const uint2*>(")
            .count(),
        3,
        "8 B 読みが 3 本 (活性 2 + 重み 1) でない"
    );
    // 行ストライド 288 B (8 x 32 B + 32 B 詰め物) と smem の大きさ。
    assert!(
        src.contains("#define GI5_ROW 288"),
        "行ストライドが 288 B でない (8 B 読みの bank が崩れる)"
    );
    assert!(
        src.contains("#define GI5_SMEM 36864"),
        "smem の大きさが 2 x 64 x 288 でない"
    );

    // 4. 行スケール版の性質を保つ: 活性スケールの読みは 2 本だけ (b ループの外)、
    //    ブロック別スケールの詰め直し (sfill) は無い (4 B 写しだけ)。
    assert_eq!(
        body.matches("__half2float(xs[").count(),
        2,
        "活性スケールを b ループの中で読んでいる"
    );
    assert!(
        !body.contains("dno_gi_sfill"),
        "詰め替え版に w3 の sfill (2 B 詰め直し) が残っている"
    );
    assert!(
        body.contains("dno_gi5_dfill"),
        "スケールを [kb][row] から 4 B で写していない"
    );

    // 5. ホスト: 任意ロード + 詰め替えキャッシュ (uid を鍵に混ぜる) + w6 経路。
    let gemm = include_str!("../../src/cuda/gemm.rs");
    for e in ["dno_gemm_tc_i8_pack5", "dno_gemm_tc_i8_w6"] {
        assert!(
            gemm.contains(&format!("b\"{e}\\0\"")),
            "ホストが {e} を読んでいない"
        );
    }
    assert!(
        gemm.contains("struct Q8I8Pack5Ent"),
        "詰め替えキャッシュの型が無い"
    );
    assert!(
        gemm.contains("key: (u64, u64, usize, usize)"),
        "キャッシュの鍵に uid が入っていない (別の重みを取り違える)"
    );
    assert!(
        gemm.contains("let key = (uid, wptr as u64, n_in, n_out);"),
        "キャッシュの鍵の作り方が違う"
    );
    assert!(
        gemm.contains("if b.row_scale && pf_q8_i8mma5_on()"),
        "w6 の経路が行スケール + ゲートで守られていない"
    );
    assert!(
        gemm.contains("let (f, grid_y) = if b.row_scale {"),
        "w6 が撃てないときに w3 へ落ちる形が無い"
    );
    assert!(
        gemm.contains("pub(crate) fn pf_q8_i8mma5_from_value(v: Option<&str>) -> bool {")
            && gemm.contains("bool_or(v, true)"),
        "ゲートの既定が on でない"
    );

    // 6. 台帳: env 名 / 既定 / gate_audit の opt-in 行 / docs。
    let env = include_str!("../../src/env_gates.rs");
    assert!(
        env.contains("\"DENNO_PF_Q8_I8MMA5\""),
        "KNOWN_ENV_GATES に無い"
    );
    assert!(
        env.contains("(\"DENNO_PF_Q8_I8MMA5\", \"on\")"),
        "KNOWN_ENV_DEFAULTS に既定 on で載っていない"
    );
    // 既定 on なので DEFAULT_ON_GATES に、ssm と同じ PTX で載っている。
    let audit = include_str!("../../src/gate_audit.rs");
    let at = audit
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let table = &audit[at..];
    let row = table
        .find("env: \"DENNO_PF_Q8_I8MMA5\"")
        .expect("DEFAULT_ON_GATES に DENNO_PF_Q8_I8MMA5 が無い");
    let row = &table[row..];
    let row = &row[..row.find('}').expect("行の終わりが無い")];
    assert!(
        row.contains("ptx: \"kernels_gemm_tc_i8.ptx\""),
        "PTX が ssm の int8 GEMM と違う"
    );
    assert!(
        row.contains("\"dno_gemm_tc_i8_pack5\"") && row.contains("\"dno_gemm_tc_i8_w6\""),
        "必要なエントリ (pack5 / w6) が無い"
    );
    assert!(
        row.contains("on: crate::cuda::pf_q8_i8mma5_on,"),
        "gate_audit の on が pf_q8_i8mma5_on でない"
    );
    // 既定 off 台帳からは外れている (二重計上しない)。
    let off_at = audit.find("pub const DEFAULT_OFF_GATES").expect("無い");
    assert!(
        !audit[off_at..].contains("env: \"DENNO_PF_Q8_I8MMA5\""),
        "DEFAULT_OFF_GATES にも載っている"
    );
    let docs = include_str!("../../../../docs/ENV_GATES.md");
    assert!(
        docs.contains("DENNO_PF_Q8_I8MMA5"),
        "docs/ENV_GATES.md に無い (gen-env-gates で再生成)"
    );
    // 7. ASCII 昇順 (`I8MMA5` < `I8MMA_PTX`)。
    let i5 = env.find("\"DENNO_PF_Q8_I8MMA5\"").expect("無い");
    let ip = env.find("\"DENNO_PF_Q8_I8MMA_PTX\"").expect("無い");
    assert!(i5 < ip, "KNOWN_ENV_GATES の並びが ASCII 昇順でない");
}
