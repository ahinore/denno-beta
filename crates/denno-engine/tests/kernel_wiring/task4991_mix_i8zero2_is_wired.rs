// ---------------------------------------------------------------------------
// task 4991: hc mix の down (k = 10,240) と up (k = 320) を、k 分割 + k 端数
// 対応の int8 テンソルコア GEMM (`dno_gemm_tc_i8_w3k`) で撃つ
// `DENNO_PF_MIX_I8ZERO2` の配線。
//
// 置き場は down が `PF_DEV.gate` (down のあいだ誰も書かない)、up が
// `PF_DEV.mixed` (step 5 まで書かれない。up の出力は gate そのもの) から
// 借りるので、常駐の増分は 0 MiB。k 分割の部分和も同じ借りた区画に置く。
// ---------------------------------------------------------------------------

fn read(rel: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel))
        .unwrap_or_else(|e| panic!("{rel} が読めない: {e}"))
}

/// 1. ゲートの器と env 名 (既定 off)。
#[test]
fn task4991_mix_i8zero2_gate_is_wired() {
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) fn pf_mix_i8zero2_from_value(",
        "pub(crate) fn pf_mix_i8zero2_on(",
        "std::env::var(\"DENNO_PF_MIX_I8ZERO2\")",
        "if pf_mix_i8zero2_on() && (tag == \"down\" || tag == \"up\") {",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 既定はヘルパの中で決める (リテラル既定を持たない = 台帳の Default は `-`)。
    assert!(
        mix.contains("pub(crate) fn pf_mix_i8zero2_from_value(v: Option<&str>) -> bool {"),
        "I8ZERO2 の解釈関数の形が違う"
    );
}

/// 2. カーネル: w3k のエントリと、k 端数 (tail_blk) / k 分割 (nsplit) の実装。
#[test]
fn task4991_w3k_kernel_has_split_and_tail() {
    let cu = read("kernels/kernels_gemm_tc_i8.cu");
    for s in [
        "extern \"C\" __global__ void dno_gemm_tc_i8_w3k(",
        "int nt, int n_in, int n_out, int row_bytes, int nsplit)",
        "dno_gi_body2<32>(w, xq, xs, o, nt, n_in, n_out, row_bytes, nsplit,",
        "const int tail_blk = nblk - nstep_all * GI_BLOCKS;",
        "dno_gi_fill_tail(sW, w, n0, row_bytes, st0c, st0c & 1, tail_blk);",
        "const int nb = (st == nstep_all) ? tail_blk : GI_BLOCKS;",
        "if ((((size_t)src) & 15u) == 0) {",
    ] {
        assert!(cu.contains(s), "kernels_gemm_tc_i8.cu に {s} が無い");
    }
    // 端数を落とさない: b ループは GI_BLOCKS 固定ではなく nb で回す。
    assert!(
        cu.contains("for (int b = 0; b < nb; ++b) {"),
        "dno_gi_body2 の b ループが nb で回っていない (端数を落とす)"
    );
    // w3 / w4 は分割なし (nsplit = 1) で従来と同じ経路。
    assert!(
        cu.matches("row_bytes, 1, 0);").count() >= 2,
        "w3 / w4 が nsplit = 1 で呼ばれていない"
    );
    // PTX に w3k のエントリが入っている (lab で再生成したもの)。
    let ptx = read("kernels/kernels_gemm_tc_i8.ptx");
    assert!(
        ptx.contains("dno_gemm_tc_i8_w3k"),
        "PTX に w3k のエントリが無い (PTX=gemm_tc_i8 で再生成が要る)"
    );
    assert!(
        ptx.contains(".param .u32 dno_gemm_tc_i8_w3k_param_8"),
        "w3k の引数が 9 本 (nsplit 付き) になっていない"
    );
}

/// 3. ホスト: 端数を持つ形の門番と、k 分割の撃ち方。
#[test]
fn task4991_host_split_and_tail_wiring() {
    let gemm = read("src/cuda/gemm.rs");
    for s in [
        "pub(crate) fn pf_q8_i8mma_eligible_ktail(",
        "pub(crate) fn q8_i8mma_gemm_split(",
        "let Some(f) = fns.w3k else {",
        "let tail_shape = n_in % GI_BK != 0;",
        "let w3k = opt(b\"dno_gemm_tc_i8_w3k\\0\");",
    ] {
        assert!(gemm.contains(s), "gemm.rs に {s} が無い");
    }
    // 端数を持つ形は w3 固定 (w6 / w3o / w3p は端数を落とす)。
    assert!(
        gemm.contains("let (f, bn) = if tail_shape {"),
        "端数を持つ形で w3 を選んでいない"
    );
    // 分割の部分和は借りた置き場の後ろ (xq | xs | part)。
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) fn pf_mix_i8zero2_plan(",
        "pub(crate) fn pf_mix_i8zero2_win(",
        "let part_off = win * kk + (win * (kk / 32)) * 2;",
        "crate::cuda::gemm::q8_i8mma_gemm_split(",
        "let (sbase, scap) = if down {",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 借り先: down は gate、up は mixed (up の出力が gate そのもの)。
    assert!(
        mix.contains("(gate.ptr(), gate.bytes())") && mix.contains("(mixed.ptr(), mixed.bytes())"),
        "借り先が gate / mixed になっていない"
    );
}

/// 4. 発火の証拠を数える。
#[test]
fn task4991_counts_and_reports_firing() {
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) static PF_MIX_I8ZERO2_CALLS: AtomicU64 = AtomicU64::new(0);",
        "pub(crate) static PF_MIX_I8ZERO2_SPLIT_CALLS: AtomicU64 = AtomicU64::new(0);",
        "PF_MIX_I8ZERO2_CALLS.fetch_add(1, Ordering::Relaxed);",
        "PF_MIX_I8ZERO2_SPLIT_CALLS.fetch_add(1, Ordering::Relaxed);",
        " | i8zero2_calls={z2} i8zero2_split={}",
        "\"[pf-mix-i8] down+up を int8 w3k で撃つ",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
}

/// 5. 台帳 (`env_gates`)・監査 (`gate_audit`)・生成物 (`docs/ENV_GATES.md`)。
#[test]
fn task4991_is_in_the_ledgers() {
    let envs = read("src/env_gates.rs");
    assert!(
        envs.contains("\"DENNO_PF_MIX_I8ZERO2\","),
        "env_gates.rs に I8ZERO2 が無い"
    );
    let gate = read("src/gate_audit.rs");
    assert!(
        gate.contains("env: \"DENNO_PF_MIX_I8ZERO2\","),
        "gate_audit.rs に I8ZERO2 の監査が無い"
    );
    assert!(
        gate.contains("on: crate::cuda::pf_mix_i8zero2_on,"),
        "gate_audit.rs の監査がゲート関数を指していない"
    );
    assert!(
        gate.contains("entries: &[\"dno_gemm_tc_i8_quant2\", \"dno_gemm_tc_i8_w3k\"],"),
        "gate_audit.rs が w3k のエントリを見ていない"
    );
    // task 4991: lab の 2 対で採択したので既定 on の台帳に載る。
    let on_at = gate.find("pub const DEFAULT_ON_GATES").expect("DEFAULT_ON_GATES が無い");
    let off_at = gate.find("pub const DEFAULT_OFF_GATES").expect("DEFAULT_OFF_GATES が無い");
    let opt_in_at = gate.find("pub const OPT_IN_PTX_GATES").expect("OPT_IN_PTX_GATES が無い");
    let entry_at = gate
        .find("env: \"DENNO_PF_MIX_I8ZERO2\",")
        .expect("I8ZERO2 の台帳行が無い");
    assert!(
        entry_at > on_at && entry_at < off_at.min(opt_in_at),
        "I8ZERO2 が DEFAULT_ON_GATES に無い (既定 on になっていない)"
    );
    let docs = read("../../docs/ENV_GATES.md");
    assert!(
        docs.contains("| `DENNO_PF_MIX_I8ZERO2` |"),
        "docs/ENV_GATES.md に I8ZERO2 が無い (gen-env-gates で再生成)"
    );
}
