use crate::*;

/// task 4475: defer した mix 鎖の drain 待ち (`seg_ev::wait(8)`) を省くゲート
/// (`DENNO_DEC_MIX_NOSYNC2`) の配線。
///
/// 見るのは 6 点。(1) ゲートの名前・既定 off・`bool_or` 形式。(2) 鎖の入口が
/// 待つ前に skip を判定し、印 (`MIX_PENDING_EV`) を落とす。(3) 例外の門番
/// (別ストリーム H2D のときは待つ)。(4) 台帳 (`env_gates`) と監査
/// (`gate_audit`) に登録されている。(5) 発火の証拠の行がある。(6) 既定 off を
/// 監査の probe で確かめる。
#[test]
fn task4475_dec_mix_nosync2_is_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mix = std::fs::read_to_string(root.join("src/cuda/mix.rs")).expect("mix.rs が読めない");
    let cuda_mod =
        std::fs::read_to_string(root.join("src/cuda/mod.rs")).expect("cuda/mod.rs が読めない");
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
        "pub const MIX_NOSYNC2_ENV: &str = \"DENNO_DEC_MIX_NOSYNC2\";",
        "pub fn mix_nosync2_from_value(v: Option<&str>) -> bool {",
        "denno_telemetry::env_parse::bool_or(v, false)",
        "pub fn mix_nosync2_enabled() -> bool {",
        "pub fn mix_nosync2_line() -> Option<String> {",
        "pub fn mix_nosync2_reset() {",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }

    // 2. 鎖の入口: 待つ前に skip を判定し、印を落として数える。
    for s in [
        "if mix_nosync2_skip_drain() {",
        "if MIX_PENDING_EV.with(|c| c.replace(false)) {",
        "MIX_NOSYNC2_HITS.fetch_add(1, AO::Relaxed);",
        "} else if let Err(err) = mix_pending_drain() {",
        // 既存の drain 本体はそのまま (待つ経路が消えていない)。
        "fn mix_pending_drain() -> Result<()> {",
        "seg_ev::wait(8)?;",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }

    // 3. 例外の門番: xn の H2D を別ストリームへ出す回だけは待つ。
    assert!(
        mix.contains("pub(crate) fn mix_nosync2_skip_drain() -> bool {"),
        "skip の判定関数が無い"
    );
    assert!(
        mix.contains("mix_nosync2_enabled() && !mix_zc_h2d_stream()"),
        "別ストリーム H2D の門番が無い"
    );

    // 4. 台帳と監査に登録されている。
    assert!(
        envs.contains("\"DENNO_DEC_MIX_NOSYNC2\","),
        "env_gates.rs の KNOWN_ENV_GATES に NOSYNC2 が無い"
    );
    assert!(
        envs.contains("(\"DENNO_DEC_MIX_NOSYNC2\", \"off\")"),
        "env_gates.rs の既定台帳に NOSYNC2 が無い"
    );
    assert!(
        gate.contains("env: \"DENNO_DEC_MIX_NOSYNC2\","),
        "gate_audit.rs の DEFAULT_OFF_GATES に NOSYNC2 が無い"
    );
    assert!(
        gate.contains("parse: crate::cuda::mix_nosync2_from_value,"),
        "gate_audit.rs の parse が繋がっていない"
    );
    assert!(
        cuda_mod.contains("pub fn dec_mix_nosync2_enabled() -> bool {"),
        "cuda/mod.rs に再輸出が無い"
    );
    assert!(
        cuda_mod.contains("pub use self::mix::*;"),
        "mix の解釈関数が cuda の名前空間へ出ていない"
    );

    // 5. 発火の証拠の行 (gpu_report + serve_flash)。
    assert!(
        report.contains("crate::cuda::dec_mix_nosync2_line()"),
        "gpu_report が NOSYNC2 の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_mix_nosync2_line()"),
        "serve_flash が NOSYNC2 の行を出していない"
    );
    // 起動 1 行 (lab の COND が env を届けたかを確かめる)。
    assert!(
        report.contains("pub fn dec_mix_nosync2_boot_line() -> String {"),
        "gpu_report に起動行が無い"
    );
    assert!(
        serve.contains("gpu_report::dec_mix_nosync2_boot_line()"),
        "serve_flash が起動行を出していない"
    );
}

/// 既定 off を監査の台帳 (`DEFAULT_OFF_GATES`) の実物で確かめる。
#[cfg(feature = "cuda")]
#[test]
fn task4475_dec_mix_nosync2_defaults_off_in_audit() {
    let g = denno_engine::gate_audit::DEFAULT_OFF_GATES
        .iter()
        .find(|g| g.env == "DENNO_DEC_MIX_NOSYNC2")
        .expect("DEFAULT_OFF_GATES に DENNO_DEC_MIX_NOSYNC2 が無い");
    assert!(!(g.parse)(None), "未設定は off のはず");
    for v in ["1", "on", "true", "yes", " ON "] {
        assert!((g.parse)(Some(v)), "{v} は on のはず");
    }
    for v in ["0", "off", "false", "no", ""] {
        assert!(!(g.parse)(Some(v)), "{v} は off のはず");
    }
}
