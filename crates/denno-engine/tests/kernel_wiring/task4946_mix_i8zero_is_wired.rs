// ---------------------------------------------------------------------------
// task 4946: hc mix の down を int8 テンソルコア GEMM で撃つ
// `DENNO_PF_MIX_I8BUNDLE` と、その活性の置き場を既存の prefill 作業域から
// 借りる `DENNO_PF_MIX_I8ZERO` (常駐 0 MiB) の配線。
//
// task 4462 は mix down+up を int8 にして mix の GPU busy を -12% にしたが、
// 活性と部分和に 21 MiB の**新しい** VRAM を取ったため expert の常駐枠を
// 削り、CPU 側の expert 取りこぼしを +10..+27 ms 戻していた。ここでは
// その置き場を `PF_DEV.gate` ([nt][hc][e] f32、down のあいだは誰も書かない)
// から借りるので、常駐の増分は 0 MiB。
//
// 形の条件: 既存の int8 GEMM (`dno_gi_body2`) は k が 256 の倍数の形しか
// 正しく回さない。mix の down (k = hc_dim = 10,240) は満たすが up
// (k = lr = 320) は満たさないので、この経路が撃つのは down だけ。
// ---------------------------------------------------------------------------

fn read(rel: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel))
        .unwrap_or_else(|e| panic!("{rel} が読めない: {e}"))
}

/// 1. ゲートの器と env 名。子 (I8BUNDLE) は既定 off、置き場 (I8ZERO) は既定 on、
///    親 (I8ZERO_BUNDLE) は既定 off。
#[test]
fn task4946_mix_i8zero_gates_are_wired() {
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) fn pf_mix_i8bundle_from_value(",
        "pub(crate) fn pf_mix_i8bundle_from_values(",
        "pub(crate) fn pf_mix_i8bundle_on(",
        "pub(crate) fn pf_mix_i8zero_from_value(",
        "pub(crate) fn pf_mix_i8zero_on(",
        "pub(crate) fn pf_mix_i8zero_bundle_from_value(",
        "std::env::var(\"DENNO_PF_MIX_I8BUNDLE\")",
        "std::env::var(\"DENNO_PF_MIX_I8ZERO\")",
        "std::env::var(\"DENNO_PF_MIX_I8ZERO_BUNDLE\")",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 既定はヘルパの中で決める (リテラル既定を持たない = 台帳の Default は `-`)。
    assert!(
        mix.contains("pub(crate) fn pf_mix_i8bundle_from_value(v: Option<&str>) -> bool {"),
        "I8BUNDLE の解釈関数の形が違う"
    );
    // 形の門番: down (k = hc_dim, n = lr) だけを通す。
    assert!(
        mix.contains("if pf_mix_i8bundle_on() && kk == hc_dim && nn == lr {"),
        "down だけを通す門番が無い"
    );
    // 既存の int8 GEMM の形の門番 (k が 256 の倍数) を通す。
    assert!(
        mix.contains("crate::cuda::gemm::pf_q8_i8mma_eligible("),
        "k が 256 の倍数かの門番を通していない"
    );
}

/// 2. 置き場は呼び出し側が貸す (貸されているあいだは自前の xq / xs を確保しない)。
#[test]
fn task4946_mix_i8zero_borrows_the_prefill_scratch() {
    let gemm = read("src/cuda/gemm.rs");
    for s in [
        "pub(crate) fn q8_i8mma_set_ext_scratch(",
        "pub(crate) fn q8_i8mma_clear_ext_scratch(",
        "pub(crate) struct Q8I8MmaExtGuard(());",
        "impl Drop for Q8I8MmaExtGuard",
        "ext: Option<(CUdeviceptr, CUdeviceptr, usize)>,",
        "fn qp(&self) -> CUdeviceptr {",
        "fn sp(&self) -> CUdeviceptr {",
    ] {
        assert!(gemm.contains(s), "gemm.rs に {s} が無い");
    }
    // 貸されているあいだは確保しない。入らないときは false を返して従来へ落とす。
    assert!(
        gemm.contains("if let Some((_, _, cap)) = b.ext {"),
        "貸し置き場の分岐が無い (常駐 0 MiB にならない)"
    );
    assert!(
        gemm.contains("if need_q + need_s > cap {"),
        "貸された区画に入るかの検査が無い"
    );
    // 量子化と GEMM の両方が貸された置き場を読む。
    assert!(
        gemm.matches("let qp = b.qp();").count() >= 2,
        "prepare と gemm の両方が貸し置き場を読んでいない"
    );
    assert!(
        gemm.matches("let sp = b.sp();").count() >= 2,
        "prepare と gemm の両方が貸し置き場を読んでいない"
    );

    let mix = read("src/cuda/mix.rs");
    // 借りるのは down のあいだ誰も書かない `gate`。
    assert!(
        mix.contains("ext = Some((gate.ptr(), gate.bytes()));"),
        "gate から借りていない"
    );
    assert!(
        mix.contains("crate::cuda::gemm::q8_i8mma_set_ext_scratch("),
        "置き場を貸す呼び出しが無い"
    );
    assert!(
        mix.contains("crate::cuda::gemm::Q8I8MmaExtGuard::new()"),
        "置き場を返す番犬を立てていない"
    );
    // 窓とバイト数の計算は純関数に切り出してある (テストで数えられる)。
    assert!(
        mix.contains("pub(crate) fn pf_mix_i8bundle_win("),
        "窓の計算が無い"
    );
    assert!(
        mix.contains("pub(crate) fn pf_mix_i8zero_bytes("),
        "置き場のバイト数の計算が無い"
    );
}

/// 3. 発火の証拠を数える。ゲート on で撃った回数と、そのうち借りた回数を
///    別々に持ち、台帳の 1 行に出す。
#[test]
fn task4946_mix_i8zero_counts_and_reports_firing() {
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) static PF_MIX_I8BUNDLE_CALLS: AtomicU64 = AtomicU64::new(0);",
        "pub(crate) static PF_MIX_I8ZERO_CALLS: AtomicU64 = AtomicU64::new(0);",
        "PF_MIX_I8BUNDLE_CALLS.fetch_add(1, Ordering::Relaxed);",
        "PF_MIX_I8ZERO_CALLS.fetch_add(1, Ordering::Relaxed);",
        " | i8bundle_calls={i8b} i8zero_calls={}",
        "\"[pf-mix-i8] mix down を int8 w3 で撃つ",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 借りた回数は借りたときだけ数える。
    assert!(
        mix.contains("if ext.is_some() {\n                                PF_MIX_I8ZERO_CALLS"),
        "借りた回数が条件付きで数えられていない"
    );
}

/// 4. 台帳 (`env_gates`)・監査 (`gate_audit`)・生成物 (`docs/ENV_GATES.md`) の
///    三者に載っている。
#[test]
fn task4946_mix_i8zero_is_in_the_ledgers() {
    let envs = read("src/env_gates.rs");
    for n in [
        "\"DENNO_PF_MIX_I8BUNDLE\",",
        "\"DENNO_PF_MIX_I8ZERO\",",
        "\"DENNO_PF_MIX_I8ZERO_BUNDLE\",",
    ] {
        assert!(envs.contains(n), "env_gates.rs に {n} が無い");
    }
    let gate = read("src/gate_audit.rs");
    assert!(
        gate.contains("env: \"DENNO_PF_MIX_I8BUNDLE\","),
        "gate_audit.rs に I8BUNDLE の監査が無い"
    );
    assert!(
        gate.contains("on: crate::cuda::pf_mix_i8bundle_on,"),
        "gate_audit.rs の監査がゲート関数を指していない"
    );
    let docs = read("../../docs/ENV_GATES.md");
    for n in [
        "| `DENNO_PF_MIX_I8BUNDLE` |",
        "| `DENNO_PF_MIX_I8ZERO` |",
        "| `DENNO_PF_MIX_I8ZERO_BUNDLE` |",
    ] {
        assert!(docs.contains(n), "docs/ENV_GATES.md に {n} が無い");
    }
}
