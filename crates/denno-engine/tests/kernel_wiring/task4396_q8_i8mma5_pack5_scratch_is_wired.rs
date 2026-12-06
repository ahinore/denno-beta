// ---------------------------------------------------------------------------
// task 4396: 行スケール版 (`dno_gemm_tc_i8_w3`) の重みを 4 B/8 B 整列へ 1 回だけ
// 詰め替え (`dno_gemm_tc_i8_pack5`)、8 B 整列の `ld.shared.v2.b32` 1 本で B 断片を
// 読む版 (`dno_gemm_tc_i8_w6`) の配線。ゲートは `DENNO_PF_Q8_I8MMA5`。
//
// task 4321 との違いは**常駐 0 MiB** の点: 1 本ぶんの使い捨てスクラッチを持ち、
// 別の重みへ移るときと prefill の終わり (`pf_timing_read`) に解放する。
// 確保の前に `cuMemGetInfo` の空きが「必要 + 余白」を下回らないかを見る。
// ---------------------------------------------------------------------------

/// カーネル / ホスト / 台帳 / 解放点の 5 点が揃っていること。
#[test]
fn task4396_q8_i8mma5_pack5_scratch_is_wired() {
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

    // 5. ホスト: 任意ロード + 1 本ぶんのスクラッチ + w6 経路 + 余白ゲート。
    let gemm = include_str!("../../src/cuda/gemm.rs");
    for e in ["dno_gemm_tc_i8_pack5", "dno_gemm_tc_i8_w6"] {
        assert!(
            gemm.contains(&format!("b\"{e}\\0\"")),
            "ホストが {e} を読んでいない"
        );
    }
    assert!(
        gemm.contains("struct Q8I8Pack5Scratch"),
        "1 本ぶんのスクラッチの型が無い"
    );
    assert!(
        gemm.contains("static Q8_I8MMA_PACK5: std::cell::RefCell<Option<Q8I8Pack5Scratch>>"),
        "スクラッチが Option (0 本 = 常駐なし) でない"
    );
    // 4 本 / 192 MiB の常駐 LRU (task 4321 の OOM の原因) が戻っていないこと。
    assert!(
        !gemm.contains("Q8I8_PACK5_MAX_ENTRIES"),
        "常駐 LRU の本数上限が戻っている (depth8kaux で OOM する)"
    );
    assert!(
        gemm.contains("key: (u64, u64, usize, usize)"),
        "スクラッチの鍵に uid が入っていない (別の重みを取り違える)"
    );
    assert!(
        gemm.contains("let key = (uid, wptr as u64, n_in, n_out);"),
        "鍵の作り方が違う"
    );
    assert!(
        gemm.contains("if b.row_scale && pf_q8_i8mma5_on()"),
        "w6 の経路が行スケール + ゲートで守られていない"
    );
    assert!(
        gemm.contains("let (f, grid_y) = if b.row_scale {"),
        "w6 が撃てないときに w3 へ落ちる形が無い"
    );
    // 余白ゲート: 確保の直前に cuMemGetInfo を見る。
    assert!(
        gemm.contains("if !pack5_alloc_fits(dev_mem_mb().map(|(f, _)| f), total, pf_q8_i8mma5_margin_mb())"),
        "確保の前に空き VRAM の余白を見ていない"
    );
    assert!(
        gemm.contains("pub(crate) fn pack5_alloc_fits(free_mb: Option<usize>, need_bytes: usize, margin_mb: usize) -> bool {"),
        "余白判定の純関数が無い"
    );
    // 既定は off (lab の採否が出るまで)。
    assert!(
        gemm.contains("pub(crate) fn pf_q8_i8mma5_from_value(v: Option<&str>) -> bool {")
            && gemm.contains("bool_or(v, false)"),
        "ゲートの既定が off でない"
    );
    // 解放の入口が 2 つ: prefill 末尾と、別の重みへ移るとき。
    assert!(
        gemm.contains("pub(crate) fn q8_i8mma_pack5_release() -> usize {"),
        "スクラッチの解放関数が無い"
    );
    assert!(
        gemm.contains("drop(c.take());"),
        "別の重みへ移るときに前の 1 本を捨てていない (2 本同時に生かす)"
    );

    // 6. prefill の終わりに必ず解放する。
    let chain = include_str!("../../src/cuda/pf_chain.rs");
    let at = chain
        .find("pub fn pf_timing_read() {")
        .expect("pf_timing_read が無い");
    let body = &chain[at..];
    let body = &body[..body.find("\n}\n").expect("関数の終わりが無い")];
    assert!(
        body.contains("crate::cuda::q8_i8mma_pack5_release()"),
        "prefill の終わりにスクラッチを解放していない"
    );

    // 7. 台帳: env 名 / 既定 / gate_audit の既定 off 行 / docs。
    let env = include_str!("../../src/env_gates.rs");
    for name in [
        "\"DENNO_PF_Q8_I8MMA5\"",
        "\"DENNO_PF_Q8_I8MMA5_MARGIN_MB\"",
    ] {
        assert!(env.contains(name), "KNOWN_ENV_GATES に {name} が無い");
    }
    assert!(
        env.contains("(\"DENNO_PF_Q8_I8MMA5\", \"off\")"),
        "KNOWN_ENV_DEFAULTS に既定 off で載っていない"
    );
    assert!(
        env.contains("(\"DENNO_PF_Q8_I8MMA5_MARGIN_MB\", \"128\")"),
        "余白の既定 (128 MiB) が KNOWN_ENV_DEFAULTS に無い"
    );
    let audit = include_str!("../../src/gate_audit.rs");
    let off_at = audit.find("pub const DEFAULT_OFF_GATES").expect("無い");
    let table = &audit[off_at..];
    let row = table
        .find("env: \"DENNO_PF_Q8_I8MMA5\"")
        .expect("DEFAULT_OFF_GATES に DENNO_PF_Q8_I8MMA5 が無い");
    let row = &table[row..];
    let row = &row[..row.find('}').expect("行の終わりが無い")];
    assert!(
        row.contains("parse: crate::cuda::pf_q8_i8mma5_from_value,"),
        "既定 off 台帳の parse が違う"
    );
    // 既定 on の台帳には載っていない (二重計上しない)。
    let on_at = audit.find("pub const DEFAULT_ON_GATES").expect("無い");
    let on_end = audit[on_at..].find("pub const DEFAULT_OFF_GATES").expect("無い") + on_at;
    assert!(
        !audit[on_at..on_end].contains("env: \"DENNO_PF_Q8_I8MMA5\""),
        "DEFAULT_ON_GATES にも載っている"
    );
    let docs = include_str!("../../../../docs/ENV_GATES.md");
    for name in ["DENNO_PF_Q8_I8MMA5", "DENNO_PF_Q8_I8MMA5_MARGIN_MB"] {
        assert!(
            docs.contains(name),
            "docs/ENV_GATES.md に {name} が無い (gen-env-gates で再生成)"
        );
    }
    // 8. ASCII 昇順 (`I8MMA5` < `I8MMA5_MARGIN_MB` < `I8MMA_PTX`)。
    let i5 = env.find("\"DENNO_PF_Q8_I8MMA5\"").expect("無い");
    let im = env
        .find("\"DENNO_PF_Q8_I8MMA5_MARGIN_MB\"")
        .expect("無い");
    let ip = env.find("\"DENNO_PF_Q8_I8MMA_PTX\"").expect("無い");
    assert!(i5 < im && im < ip, "KNOWN_ENV_GATES の並びが ASCII 昇順でない");
}
