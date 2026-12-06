use crate::*;

/// task 4480: decode の層ごとの待ちを `cuStreamSynchronize` 1 発に畳むゲート
/// (`DENNO_DEC_DEFWAIT_CUT`) の配線。
///
/// 見るのは 6 点。(1) ゲートの名前・既定 off・`bool_or` 形式。(2) `cuStreamSynchronize`
/// の束縛と、null ストリームだけを待つ入口 (`sync_stream_api`) がある。
/// (3) full attn 12 箇所の待ちが新しい入口を通る。(4) expert 層の待ち (46 箇所) が
/// `sync_layer_defwait` を通る (待つ範囲は従来と同じ null ストリーム)。
/// (5) 台帳 (`env_gates`)・監査 (`gate_audit`)・発火行 (gpu_report / serve_flash)。
/// (6) 既定 off を監査の probe で確かめる。
#[test]
fn task4480_dec_defwait_cut_is_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let defwait = std::fs::read_to_string(root.join("src/model/dec_defwait.rs"))
        .expect("dec_defwait.rs が読めない");
    let cuda_mod =
        std::fs::read_to_string(root.join("src/cuda/mod.rs")).expect("cuda/mod.rs が読めない");
    let ctx =
        std::fs::read_to_string(root.join("src/cuda/ctx.rs")).expect("cuda/ctx.rs が読めない");
    let attn =
        std::fs::read_to_string(root.join("src/cuda/attn.rs")).expect("cuda/attn.rs が読めない");
    let moe_pf = std::fs::read_to_string(root.join("src/cuda/moe_pf.rs"))
        .expect("cuda/moe_pf.rs が読めない");
    let moe_dec = std::fs::read_to_string(root.join("src/cuda/moe_dec.rs"))
        .expect("cuda/moe_dec.rs が読めない");
    let envs =
        std::fs::read_to_string(root.join("src/env_gates.rs")).expect("env_gates.rs が読めない");
    let gate =
        std::fs::read_to_string(root.join("src/gate_audit.rs")).expect("gate_audit.rs が読めない");
    let report =
        std::fs::read_to_string(root.join("src/gpu_report.rs")).expect("gpu_report.rs が読めない");
    let serve = std::fs::read_to_string(root.join("../denno-cli/src/serve_flash.rs"))
        .expect("serve_flash.rs が読めない");

    // 1. ゲート: 名前は 1 箇所の定数、既定 off、`bool_or` 形式。
    for s in [
        "pub const DEFWAIT_CUT_ENV: &str = \"DENNO_DEC_DEFWAIT_CUT\";",
        "pub fn from_value(v: Option<&str>) -> bool {",
        "denno_telemetry::env_parse::bool_or(v, false)",
        "pub fn enabled() -> bool {",
        "pub fn note_attn()",
        "pub fn note_exp()",
        "pub fn stats_line() -> Option<String> {",
        "pub fn reset() {",
        "pub fn boot_line_with(on: bool) -> String {",
    ] {
        assert!(defwait.contains(s), "dec_defwait.rs に {s} が無い");
    }

    // 2. `cuStreamSynchronize` の束縛 (無ければ従来の待ちへ落ちる = Option)。
    assert!(
        cuda_mod.contains(
            "pub(crate) type FnCuStreamSync = unsafe extern \"C\" fn(CUstream) -> CUresult;"
        ),
        "FnCuStreamSync が無い"
    );
    assert!(
        cuda_mod.contains("stream_sync: Option<FnCuStreamSync>,"),
        "CudaLib に stream_sync が無い"
    );
    assert!(
        cuda_mod.contains("sym_opt(handle, \"cuStreamSynchronize\")"),
        "cuStreamSynchronize を dlsym していない"
    );
    assert!(
        ctx.contains("pub fn sync_stream_api(&self) -> Result<bool> {"),
        "sync_stream_api が無い"
    );
    assert!(
        ctx.contains("check(f(std::ptr::null_mut()), \"cuStreamSynchronize\")"),
        "null ストリームを待っていない"
    );

    // 3. full attn の待ち (12 箇所) は新しい入口を通る。
    assert!(
        attn.contains("ctx.sync_decode_defwait()?;"),
        "attn.rs が sync_decode_defwait を通っていない"
    );
    assert!(
        ctx.contains("pub fn sync_decode_defwait(&self) -> Result<()> {"),
        "sync_decode_defwait が無い"
    );

    // 4. expert 層の待ち (46 箇所) は sync_layer_defwait を通る。従来の待ちも残す。
    assert!(
        cuda_mod.contains(
            "pub(crate) fn sync_layer_defwait(ctx: &CudaCtx, scoped: bool) -> Result<()> {"
        ),
        "sync_layer_defwait が無い"
    );
    assert!(
        cuda_mod.contains(
            "pub(crate) fn sync_default_or_ctx(ctx: &CudaCtx, scoped: bool) -> Result<()> {"
        ),
        "従来の sync_default_or_ctx が消えている"
    );
    assert_eq!(
        moe_pf
            .matches("sync_layer_defwait(ctx, dec_overlap_enabled())?;")
            .count(),
        2,
        "moe_pf.rs の待ち 2 箇所が新しい入口を通っていない"
    );
    assert!(
        moe_dec.contains("sync_layer_defwait(ctx, dec_overlap_enabled())?;"),
        "moe_dec.rs のミス層の待ちが新しい入口を通っていない"
    );

    // 5. 台帳・監査・発火行。
    assert!(
        envs.contains("\"DENNO_DEC_DEFWAIT_CUT\","),
        "env_gates.rs の KNOWN_ENV_GATES に DEFWAIT_CUT が無い"
    );
    assert!(
        envs.contains("(\"DENNO_DEC_DEFWAIT_CUT\", \"off\")"),
        "env_gates.rs の既定台帳に DEFWAIT_CUT が無い"
    );
    assert!(
        gate.contains("env: \"DENNO_DEC_DEFWAIT_CUT\","),
        "gate_audit.rs の DEFAULT_OFF_GATES に DEFWAIT_CUT が無い"
    );
    assert!(
        gate.contains("parse: crate::model::dec_defwait::from_value,"),
        "gate_audit.rs の parse が繋がっていない"
    );
    assert!(
        report.contains("crate::model::dec_defwait::stats_line()"),
        "gpu_report が発火行を出していない"
    );
    assert!(
        report.contains("pub fn dec_defwait_boot_line() -> String {"),
        "gpu_report に起動行が無い"
    );
    assert!(
        serve.contains("gpu_report::dec_defwait_line()"),
        "serve_flash が発火行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_defwait_boot_line()"),
        "serve_flash が起動行を出していない"
    );
}

/// 既定 off を監査の台帳 (`DEFAULT_OFF_GATES`) の実物で確かめる。
#[cfg(feature = "cuda")]
#[test]
fn task4480_dec_defwait_cut_defaults_off_in_audit() {
    let g = denno_engine::gate_audit::DEFAULT_OFF_GATES
        .iter()
        .find(|g| g.env == "DENNO_DEC_DEFWAIT_CUT")
        .expect("DEFAULT_OFF_GATES に DENNO_DEC_DEFWAIT_CUT が無い");
    assert!(!(g.parse)(None), "未設定は off のはず");
    for v in ["1", "on", "true", "yes", " ON "] {
        assert!((g.parse)(Some(v)), "{v} は on のはず");
    }
    for v in ["0", "off", "false", "no", ""] {
        assert!(!(g.parse)(Some(v)), "{v} は off のはず");
    }
}
