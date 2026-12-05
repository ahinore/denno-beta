use crate::*;

/// task 4425: dn7 の協調ロード版 (`dno_gemv_q8_0_dn7c`) が
/// ssm の out / full の wo 投影に配線され、ゲート `DENNO_DEC_OUT_COAL`
/// (既定 off) で切り替わり、CUDA Graph の指紋に入っていること。
#[test]
fn task4425_dec_out_coal_gemv_is_wired() {
    let src = include_str!("../../kernels/kernels_mix_dn7c.cu");
    assert!(src.contains("dno_gemv_q8_0_dn7c"), "カーネル名が無い");
    assert_eq!(cu_kernel_nargs(src, "dno_gemv_q8_0_dn7c"), 7, "引数の数が違う");
    for line in [
        // 重み 1 行を 4 バイトずつ協調ロードして shared へ (無駄セクタ 0)。
        "extern __shared__ unsigned int smem[];",
        "const unsigned int* src =",
        "for (int c = within; c < nw; c += per_row) dst[c] = src[c];",
        "const int nw = row_bytes >> 2;",
        "unsigned int* dst = smem + (size_t)r * (size_t)(row_bytes >> 2);",
        // そのあと各レーンは shared から読む (global は 4 バイトだけ)。
        "(const unsigned char*)smem +",
        // 積和と縮約は dn7 と同一 (値がビット一致する根拠)。
        "float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;",
        "v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));",
        "v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));",
        "v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 16));",
        "if ((tid & 31) == 0) part[r][wid] = v;",
        "__syncthreads();",
    ] {
        assert!(src.contains(line), "`.cu` に {line} が無い");
    }
    // dn7 の .cu は触らない (両方が並ぶ)。
    let dn7 = include_str!("../../kernels/kernels_mix_dn7.cu");
    assert!(dn7.contains("dno_mix_gemv_q8_0_dn7"));
    assert!(!dn7.contains("dno_gemv_q8_0_dn7c"));

    // ホスト側: 名前 / 引数 / PTX パス / plan / launch (shmem を渡す)。
    assert!(cuda_rs().contains("const MIX_DN7C_KERNEL_NAME: &str = \"dno_gemv_q8_0_dn7c\";"));
    assert!(cuda_rs().contains("const MIX_DN7C_NARGS: usize = 7;"));
    assert_eq!(
        cuda_rs().matches(".join(\"kernels_mix_dn7c.ptx\")").count(),
        1,
        "PTX のパスが違う"
    );
    assert!(cuda_rs().contains(
        "pub fn mix_dn7c_plan(n_in: usize, n_out: usize, want_rows: usize) -> Option<(usize, usize, usize)> {"
    ));
    assert!(cuda_rs().contains("shmem as u32,"), "shared を渡していない");
    // 1 行 = np*4 スレッド・rows=1・row_bytes = np*68 (dn7 と同じ形)。
    assert!(cuda_rs().contains("let per_row = np * MIX_DN7C_LANES;"));
    assert!(cuda_rs().contains("let row_bytes = np * 68;"));
    // 門番: 4 バイト読みの前提 (row_bytes % 4 == 0) を落とす。
    assert!(cuda_rs().contains("if row_bytes % 4 != 0 {"));
    // PTX か形が無ければ dn7 へ落ちる (受け皿を消していない)。
    assert!(cuda_rs().contains("pub(crate) fn launch_dn7_out_proj("));
    assert!(cuda_rs().contains("Some(Dn7Flavor::Dn7c) => {"));
    assert!(cuda_rs().contains("if let Some((rows, threads)) = mix_dn7_plan(k, n) {"));

    // ゲート: `DENNO_DEC_OUT_COAL` の真理値 (既定 off) と env 台帳。
    // `denno_engine::cuda` は cuda feature のときだけ生える (無しのビルドは
    // テキスト検査だけ通す)。
    #[cfg(feature = "cuda")]
    {
        use denno_engine::cuda::dec_out_coal_from_value;
        for off in [None, Some("0"), Some("off"), Some("false"), Some("no"), Some(" OFF ")] {
            assert!(!dec_out_coal_from_value(off), "{off:?} で on になった");
        }
        for on in [Some("1"), Some("on"), Some("true"), Some("yes"), Some(" ON ")] {
            assert!(dec_out_coal_from_value(on), "{on:?} で off のまま");
        }
    }
    assert!(cuda_rs().contains("pub fn dec_out_coal_on() -> bool {"));
    let env_gates = include_str!("../../src/env_gates.rs");
    assert!(env_gates.contains("\"DENNO_DEC_OUT_COAL\","));
    assert!(env_gates.contains("\"DENNO_MIX_DN7C_PTX\","));
    assert!(env_gates.contains("(\"DENNO_DEC_OUT_COAL\", \"off\")"));
    let gate_audit = include_str!("../../src/gate_audit.rs");
    assert!(gate_audit.contains("env: \"DENNO_DEC_OUT_COAL\","));
    assert!(gate_audit.contains("parse: crate::cuda::dec_out_coal_from_value,"));

    // 起動点: ssm の out (gdn.rs) と full の wo (attn.rs) の両方が
    // launch_dn7_out_proj を通る (dn7 直撃を残していない)。
    assert_eq!(
        cuda_rs().matches("launch_dn7_out_proj(").count(),
        3,
        "呼び出しが 2 か所 + 定義 1 本でない (dn7 直撃が残っている)"
    );
    // CUDA Graph の指紋: 切り替えで捕獲し直す。
    assert_eq!(
        cuda_rs().matches("kpush!(dec_out_coal_on());").count(),
        1,
        "ssm graph の指紋に入っていない"
    );
    assert_eq!(
        cuda_rs().matches("k.push(dec_out_coal_on() as u64);").count(),
        2,
        "full graph の指紋 (pre/post) に入っていない"
    );

    // 発火の証拠 (`[mix-qchain]` の c7f / c7o) と計数の reset。
    assert!(cuda_rs().contains("pub fn dn7c_dec_hits() -> (u64, u64) {"));
    assert!(cuda_rs().contains("pub fn dn7c_dec_reset() {"));
    assert!(cuda_rs().contains("pub(crate) fn note_dn7c_full_hit() {"));
    assert!(cuda_rs().contains("pub(crate) fn note_dn7c_out_hit() {"));
    assert!(qwen4exp_src().contains("c7f={c7f} c7o={c7o}"), "[mix-qchain] に c7 が無い");
    assert!(qwen4exp_src().contains("crate::cuda::dn7c_dec_reset();"));

    // build_ptx.sh: target と targets_all の末尾。
    assert!(
        BUILD_PTX_SH.contains("mix_dn7c)     echo \"kernels_mix_dn7c.cu|nofmad\" ;;"),
        "build_ptx.sh に target が無い"
    );
    assert!(
        build_ptx_targets_all_text().contains("mix_tcsk sh_gu2 mix_dn7c"),
        "targets_all の末尾に足していない"
    );

    // 収録済みの PTX (lab が生成) があるなら entry と引数の数を検査する。
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn7c.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_gemv_q8_0_dn7c(";
        let i = text
            .find(pat)
            .unwrap_or_else(|| panic!("PTX に entry が無い (再生成が必要)"));
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        let got = text[i..j].matches(".param .").count();
        assert_eq!(got, 7, "PTX の引数が {got} 個 (ホスト側は 7 個)");
    }
}
