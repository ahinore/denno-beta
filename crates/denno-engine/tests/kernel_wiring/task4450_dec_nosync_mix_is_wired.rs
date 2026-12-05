use crate::*;

/// task 4450: decode の層間の待ちを文脈全体の drain から null ストリームへ狭める
/// ゲート (`DENNO_DEC_NOSYNC_MIX`) と、サイト別の同期台帳
/// (`DENNO_DEC_SYNC_AUDIT`) の配線。
///
/// 見るのは 6 点。(1) ゲートの名前・既定 off・`bool_or` 形式。(2) `sync_decode()`
/// がゲートで null ストリーム待ちに切り替わる。(3) seg 経路も同じゲートで
/// `sync_stream()` へ。(4) 台帳モジュールがサイト別カウンタを持つ。(5) 台帳と
/// 監査に登録されている。(6) 発火の証拠の行がある。
#[test]
fn task4450_dec_nosync_mix_and_sync_audit_are_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let lib = std::fs::read_to_string(root.join("src/cuda/mod.rs")).expect("mod.rs が読めない");
    let audit_mod = std::fs::read_to_string(root.join("src/model/dec_sync_audit.rs"))
        .expect("dec_sync_audit.rs が読めない");
    let model_mod =
        std::fs::read_to_string(root.join("src/model/mod.rs")).expect("model/mod.rs が読めない");
    let moe_dec =
        std::fs::read_to_string(root.join("src/cuda/moe_dec.rs")).expect("moe_dec.rs が読めない");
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
        "pub const DEC_NOSYNC_MIX_ENV: &str = \"DENNO_DEC_NOSYNC_MIX\";",
        "pub fn dec_nosync_mix_from_value(v: Option<&str>) -> bool {",
        "denno_telemetry::env_parse::bool_or(v, false)",
        "pub fn dec_nosync_mix_enabled() -> bool {",
        "pub fn dec_nosync_mix_line() -> Option<String> {",
    ] {
        assert!(lib.contains(s), "cuda/mod.rs に {s} が無い");
    }

    // 2. `sync_decode()` がゲートで null ストリーム待ちへ切り替わる。
    //    `dec_sync_stream_enabled()` が NOSYNC_MIX を OR している。
    let stream_fn = lib
        .find("pub fn dec_sync_stream_enabled() -> bool {")
        .expect("dec_sync_stream_enabled が無い");
    let rest = &lib[stream_fn..];
    let end = rest.find("\n}\n").map(|e| e + 2).unwrap_or(rest.len());
    let window = &rest[..end];
    assert!(
        window.contains("|| dec_nosync_mix_enabled()"),
        "dec_sync_stream_enabled が NOSYNC_MIX を OR していない"
    );

    // 3. seg 経路も同じゲートで `sync_stream()` へ。
    assert!(
        moe_dec.contains("if crate::cuda::dec_nosync_mix_enabled() {")
            && moe_dec.contains("ctx.sync_stream()?;"),
        "seg 経路が NOSYNC_MIX で sync_stream へ切り替わっていない"
    );

    // 4. 台帳モジュール: サイト別のカウンタと行。
    assert!(
        model_mod.contains("pub mod dec_sync_audit;"),
        "model/mod.rs に dec_sync_audit の宣言が無い"
    );
    for s in [
        "pub const DEC_SYNC_AUDIT_ENV: &str = \"DENNO_DEC_SYNC_AUDIT\";",
        "denno_telemetry::env_parse::bool_or(v, false)",
        "pub const MIX_CHAIN: usize = 0;",
        "pub const SYNC_D2H: usize = 8;",
        "pub fn note(site: usize, ns: u64) {",
        "pub fn stats_line() -> Option<String> {",
        "[dec-sync-audit]",
    ] {
        assert!(audit_mod.contains(s), "dec_sync_audit.rs に {s} が無い");
    }

    // 5. 台帳と監査に登録されている。
    assert!(
        envs.contains("\"DENNO_DEC_NOSYNC_MIX\","),
        "env_gates.rs の KNOWN_ENV_GATES に NOSYNC_MIX が無い"
    );
    assert!(
        envs.contains("\"DENNO_DEC_SYNC_AUDIT\","),
        "env_gates.rs の KNOWN_ENV_GATES に SYNC_AUDIT が無い"
    );
    assert!(
        gate.contains("env: \"DENNO_DEC_NOSYNC_MIX\","),
        "gate_audit.rs の DEFAULT_OFF_GATES に NOSYNC_MIX が無い"
    );
    assert!(
        gate.contains("parse: crate::cuda::dec_nosync_mix_from_value,"),
        "gate_audit.rs の parse が繋がっていない"
    );

    // 6. 発火の証拠の行 (gpu_report + serve_flash)。
    assert!(
        report.contains("crate::cuda::dec_nosync_mix_line()"),
        "gpu_report が NOSYNC_MIX の行を出していない"
    );
    assert!(
        report.contains("crate::model::dec_sync_audit::stats_line()"),
        "gpu_report が同期台帳の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_nosync_mix_line()"),
        "serve_flash が NOSYNC_MIX の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_sync_audit_line()"),
        "serve_flash が同期台帳の行を出していない"
    );
}
