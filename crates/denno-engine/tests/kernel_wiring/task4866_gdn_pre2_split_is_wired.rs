use crate::*;

// ---------------------------------------------------------------------------
// task 4866: GDN prefill のパス 1 で q ヘッドと k ヘッドを別ブロックへ割る版
// (`DENNO_PF_GDN_PRE2_SPLIT`) の配線。
//
// 検査する点:
//   1. カーネル本体の形 (entry / 引数 23 / grid の割り方 / smem の 1 枚化)
//   2. 演算列が pre2 と同一 (conv の 4 項和・L2 正規化・silu) = 値はビット一致
//   3. ホスト側のゲート・ローダ・起動・フォールバック (fail closed)
//   4. smem が 48 KB 未満 (2-3 block/SM の前提)
//   5. 台帳 (env_gates / gate_audit)・docs・build_ptx.sh に載っている
// ---------------------------------------------------------------------------

const CU: &str = include_str!("../../kernels/kernels_gdn_pre2_split.cu");
const GDN: &str = include_str!("../../src/cuda/gdn.rs");
const ENV_GATES: &str = include_str!("../../src/env_gates.rs");
const GATE_AUDIT: &str = include_str!("../../src/gate_audit.rs");
const DOC: &str = include_str!("../../../../docs/ENV_GATES.md");

/// 1. カーネル本体: entry / 引数 / #define。
#[test]
fn task4866_gdn_pre2_split_kernel_shape() {
    assert!(CU.contains("dno_gdn_pre2_split("), "entry が .cu に無い");
    assert_eq!(cu_kernel_nargs(CU, "dno_gdn_pre2_split"), 23, "引数の数");
    for line in [
        "#define C64_MAXC 64",
        "#define C64_DK 128",
        "#define C64_DCONV 4",
        "#define C64_CS 3",
        "#define C64_PRE_THREADS 128",
    ] {
        assert!(CU.contains(line), "{line} が無い");
    }
}

/// 2. q と k を別ブロックへ割り、大きい置き場を 1 枚だけ持つ。
#[test]
fn task4866_splits_q_and_k_into_separate_blocks() {
    for s in [
        "if (x < 2 * nk) {",
        "const int is_q = (x < nk);",
        "const int kh = is_q ? x : (x - nk);",
        "const int ch = is_q ? (kh * C64_DK + r) : (kd_total + kh * C64_DK + r);",
        "__nv_bfloat16* out = is_q ? qn : kn;",
        "const int h = x - 2 * nk;",
        "float* sa = (float*)smem;",
    ] {
        assert!(CU.contains(s), ".cu に {s:?} が無い (分割の前提が崩れた)");
    }
    // 1 ブロックが持つ大きい置き場は sa の 1 枚だけ (sb が無い)。
    assert!(
        !CU.contains("float* sb ="),
        "sb (2 枚目) がまだある (smem が半分にならない)"
    );
}

/// 3. 演算列は pre2 と同一 (値はビット一致)。
#[test]
fn task4866_math_order_matches_pre2() {
    for s in [
        "const float a = w[0] * w0 + w[1] * w1 + w[2] * w2 + w[3] * x0;",
        "const float acc = wv[0] * w0 + wv[1] * w1 + wv[2] * w2 + wv[3] * x0;",
        "ss += __shfl_xor_sync(0xffffffffu, ss, off);",
        "s0[tq] = (1.0f / sqrtf(ss + eps)) * (is_q ? q_scale : 1.0f);",
        "return x / (1.0f + expf(-x));",
        "return __float2bfloat16_rn(x);",
        // 4 トークン先読み (pre2 と同じ読み方)。
        "for (; tt + 4 <= len; tt += 4) {",
        "for (; tv + 4 <= len; tv += 4) {",
    ] {
        assert!(CU.contains(s), ".cu に {s:?} が無い (数値の契約が崩れた)");
    }
}

/// 4. ホスト側: ゲート・smem・ローダ・起動・フォールバック。
#[test]
fn task4866_host_wiring() {
    for s in [
        "pub const PF_GDN_PRE2_SPLIT_ENV: &str = \"DENNO_PF_GDN_PRE2_SPLIT\";",
        "pub const DEFAULT_GDN_PRE2_SPLIT: bool = true;",
        "pub(crate) fn gdn_pre2_split_from_value(",
        "pub(crate) fn gdn_pre2_split_on() -> bool {",
        "fn gdn_pre2_split_fn() -> Option<CUfunction> {",
        "fn gdn_pre2_split_load() -> Option<GdnPre2SplitKernels> {",
        "join(\"kernels_gdn_pre2_split.ptx\")",
        "b\"dno_gdn_pre2_split\\0\"",
        "pub(crate) fn c64_pre_smem_bytes_split(chunk: usize) -> usize {",
        "chunk * GDN_C64_DK * 4 + 4 * chunk * 4",
    ] {
        assert!(GDN.contains(s), "gdn.rs に {s:?} が無い");
    }
    // 起動は (2*nk + nv, nchunks) で、分割版の smem を渡す。PTX が無ければ
    // pre2 -> 旧 pre へ落ちる (fail closed)。
    for s in [
        "let pre2_split = if gdn_pre2_split_on() {",
        "((2 * nk + nv) as u32, nchunks as u32, 1)",
        "c64_pre_smem_bytes_split(chunk) as u32",
        "let pre2 = if gdn_pre2_on() { gdn_pre2_fn() } else { None };",
        "let f = pre2.unwrap_or(fns.f_c64_pre);",
    ] {
        assert!(GDN.contains(s), "gdn.rs に {s:?} が無い (起動の配線)");
    }
    // smem は C = 64 で 33,792 B (48 KB 未満 = 2-3 block/SM)。
    assert!(
        GDN.contains("c64_pre_smem_bytes_split(64)"),
        "ローダが smem を 64 で見ていない"
    );
    assert_eq!(64 * 128 * 4 + 4 * 64 * 4, 33_792);
    assert!(33_792 < 48 * 1024);
}

/// 5. 台帳・docs・build_ptx.sh。
#[test]
fn task4866_registered_in_ledgers_and_docs() {
    assert!(
        ENV_GATES.contains("\"DENNO_PF_GDN_PRE2_SPLIT\","),
        "env_gates に無い"
    );
    assert!(
        ENV_GATES.contains("\"DENNO_PF_GDN_PRE2_SPLIT_PTX\","),
        "env_gates に PTX 上書きが無い"
    );
    // 既定 on の台帳 (DEFAULT_ON_GATES) に載る。`=0` で切り戻せる。
    assert!(
        GATE_AUDIT.contains("env: \"DENNO_PF_GDN_PRE2_SPLIT\","),
        "gate_audit に無い"
    );
    assert!(
        GATE_AUDIT.contains("entries: &[\"dno_gdn_pre2_split\"]"),
        "既定 on の台帳に entry が無い"
    );
    assert!(
        GATE_AUDIT.contains("ptx: \"kernels_gdn_pre2_split.ptx\","),
        "既定 on の台帳に PTX 名が無い"
    );
    // 焼いた PTX がリポジトリに居る (既定 on の前提)。
    let ptx = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_gdn_pre2_split.ptx"),
    )
    .expect("kernels_gdn_pre2_split.ptx が無い");
    assert!(
        ptx.contains(".visible .entry dno_gdn_pre2_split("),
        "PTX に entry が無い"
    );
    assert!(
        DOC.contains("`DENNO_PF_GDN_PRE2_SPLIT`"),
        "docs/ENV_GATES.md に無い"
    );
    assert!(
        BUILD_PTX_SH
            .contains("gdn_pre2_split) echo \"kernels_gdn_pre2_split.cu|fmad|compute_90\" ;;"),
        "build_ptx.sh に target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("    gdn_pre2_split\n"),
        "build_ptx.sh の --list に無い"
    );
}
