//! task 4476: DENNO_PF_ATTN9 (prefill attention v9) と DENNO_PF_GDN_OPT4
//! (GDN prefill の wy stride 65 + scan v 列 1/8) を束ねて既定 on にした。
//!
//! lab t4476b (depth8k) / t4476c (depth8kaux) の 14k 実測:
//! - `full` busy 406.5 -> 358.8 / 409.1 -> 359.1 ms (-11.7% / -12.2%)
//! - `ssm`  busy 546.2 -> 520.8 / 549.5 -> 520.6 ms (-4.7% / -5.3%)
//! - total gpu_busy 2297.5 -> 2225.8 / 2311.7 -> 2238.4 ms (-3.1% / -3.2%)
//! - depth8kaux 4 COND すべて errors=0 / text ok / OOM なし
//!
//! どちらも `=0` で個別に切り戻せる (bool_or 形式)。

use crate::*;

const GATE_AUDIT_SRC: &str = include_str!("../../src/gate_audit.rs");

fn manifest() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(manifest().join(rel)).unwrap_or_else(|_| panic!("{rel} が読めない"))
}

/// `DEFAULT_ON_GATES` のテキスト (台帳の終わりまで)。
fn on_table() -> &'static str {
    let t = GATE_AUDIT_SRC
        .split("pub const DEFAULT_ON_GATES")
        .nth(1)
        .expect("DEFAULT_ON_GATES が無い");
    &t[..t.find("\n];").expect("台帳の終わりが無い")]
}

/// `DEFAULT_OFF_GATES` のテキスト (台帳の終わりまで)。
fn off_table() -> &'static str {
    let t = GATE_AUDIT_SRC
        .split("pub const DEFAULT_OFF_GATES")
        .nth(1)
        .expect("DEFAULT_OFF_GATES が無い");
    &t[..t.find("\n];").expect("台帳の終わりが無い")]
}

/// ATTN9 は既定 on の台帳に載り、PTX と entry が正しい。
#[test]
fn task4476_attn9_is_in_the_default_on_table() {
    let on = on_table();
    assert!(
        on.contains("env: \"DENNO_PF_ATTN9\","),
        "DENNO_PF_ATTN9 が DEFAULT_ON_GATES に無い"
    );
    assert!(
        on.contains("ptx: \"kernels_attn_pf9.ptx\","),
        "ATTN9 の PTX が kernels_attn_pf9.ptx でない"
    );
    assert!(
        on.contains("entries: &[\"dno_attention_prefill9\"]"),
        "ATTN9 の entry が dno_attention_prefill9 でない"
    );
    assert!(
        !off_table().contains("env: \"DENNO_PF_ATTN9\","),
        "DENNO_PF_ATTN9 が DEFAULT_OFF_GATES にも残っている"
    );
    assert!(
        cuda_rs().contains("pub const DEFAULT_PF_ATTN9: bool = true;"),
        "ATTN9 の既定が on でない"
    );
    assert!(
        cuda_rs().contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_PF_ATTN9)"),
        "ATTN9 が bool_or 形式で読まれていない (=0 で切り戻せない)"
    );
}

/// GDN_OPT4 は既定 on の台帳に載り、wy_opt4 と scan_opt3 の両方を要求する。
#[test]
fn task4476_gdn_opt4_is_in_the_default_on_table() {
    let on = on_table();
    assert!(
        on.contains("env: \"DENNO_PF_GDN_OPT4\","),
        "DENNO_PF_GDN_OPT4 が DEFAULT_ON_GATES に無い"
    );
    assert!(
        on.contains("entries: &[\"dno_gdn_c64_wy_opt4\", \"dno_gdn_c64_scan_opt3\"]"),
        "GDN_OPT4 の entries が wy_opt4 + scan_opt3 でない"
    );
    assert!(
        !off_table().contains("env: \"DENNO_PF_GDN_OPT4\","),
        "DENNO_PF_GDN_OPT4 が DEFAULT_OFF_GATES にも残っている"
    );
    let opt_in = GATE_AUDIT_SRC
        .split("pub const OPT_IN_PTX_GATES")
        .nth(1)
        .expect("OPT_IN_PTX_GATES が無い");
    let opt_in = &opt_in[..opt_in.find("\n];").expect("台帳の終わりが無い")];
    assert!(
        !opt_in.contains("env: \"DENNO_PF_GDN_OPT4\","),
        "既定 on なのに OPT_IN_PTX_GATES にも載っている"
    );
    let gdn = read("src/cuda/gdn.rs");
    assert!(
        gdn.contains("pub const DEFAULT_GDN_OPT4: bool = true;"),
        "GDN_OPT4 の既定が on でない"
    );
    assert!(
        gdn.contains("denno_telemetry::env_parse::bool_or(v, DEFAULT_GDN_OPT4)"),
        "GDN_OPT4 が bool_or 形式で読まれていない (=0 で切り戻せない)"
    );
}

/// 実 API: 両方とも未設定で on、`=0` 用の解釈は別途 bool_or が持つ。
#[cfg(feature = "cuda")]
#[test]
fn task4476_both_gates_are_on_by_default() {
    use denno_engine::gate_audit::DEFAULT_ON_GATES;
    for env in ["DENNO_PF_ATTN9", "DENNO_PF_GDN_OPT4"] {
        let g = DEFAULT_ON_GATES
            .iter()
            .find(|g| g.env == env)
            .unwrap_or_else(|| panic!("{env} が DEFAULT_ON_GATES に無い"));
        assert!((g.on)(), "{env} が未設定で on にならない");
    }
}
