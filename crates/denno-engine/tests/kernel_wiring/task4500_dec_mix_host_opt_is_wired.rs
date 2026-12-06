use crate::*;

/// task 4500: decode mix の待ちの API を減らすゲート (`DENNO_DEC_MIX_HOST_OPT`)
/// の配線。
///
/// 見るのは 6 点。(1) ゲートの名前・既定 off・`bool_or` 形式。(2) 鎖の末尾が
/// defer の回でイベントを打たず、非 defer の回で `cuStreamSynchronize` 1 発へ
/// 畳む。(3) 例外の門番 (別ストリーム H2D のときは従来どおり)。(4) 台帳
/// (`env_gates`) と監査 (`gate_audit`) に登録されている。(5) 発火の証拠の行が
/// ある。(6) 既定 off を監査の probe で確かめる。
#[test]
fn task4500_dec_mix_host_opt_is_wired() {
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

    // 1. ゲート: 名前は 1 箇所の定数、既定 on、`bool_or` 形式。
    for s in [
        "pub const DEC_MIX_HOST_OPT_ENV: &str = \"DENNO_DEC_MIX_HOST_OPT\";",
        "pub fn dec_mix_host_opt_from_value(v: Option<&str>) -> bool {",
        "denno_telemetry::env_parse::bool_or(v, true)",
        "pub fn dec_mix_host_opt_on() -> bool {",
        "pub fn dec_mix_host_opt_line() -> Option<String> {",
        "pub fn dec_mix_host_opt_reset() {",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 既定 on はリテラルの `bool_or(.., true)` で書く (既定台帳の走査が読む)。
    // 走査 (`env_gate_defaults_3654`) は 1 行形しか読めないので、複数行に割らない。
    assert!(
        mix.contains("std::env::var(DEC_MIX_HOST_OPT_ENV).ok().as_deref(), true)"),
        "env の読みが 1 行の `bool_or(.., true)` の形になっていない"
    );

    // 2. 鎖の末尾: defer はイベントを打たず、非 defer は 1 発の stream sync へ。
    for s in [
        "if dec_mix_host_opt_on() {",
        "if defer && !mix_zc_h2d_stream() {",
        "MIX_PENDING_EV.with(|c| c.set(false));",
        "DEC_MIX_HOST_OPT_HITS.fetch_add(1, AO::Relaxed);",
        "} else if ctx.sync_stream_api()? {",
        // 従来経路は残っている (ゲート off は 1 命令も変わらない)。
        // `mix_evrec` は task464 の配線テストが `seg_ev::record_raw(8)` の行を
        // ソース文字列で検査するので `dec_kprof::step` で包まない (計器の
        // 代わりにこの行が残る)。
        "} else if seg_ev::record_raw(8) {",
        "dec_kprof::step(\"mix_wait\", || seg_ev::wait(8))?;",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }

    // 3. 台帳と監査: 既定 on (PTX を読まないので DEFAULT_ON_GATES には載せない)。
    assert!(
        envs.contains("\"DENNO_DEC_MIX_HOST_OPT\","),
        "env_gates.rs の KNOWN_ENV_GATES に HOST_OPT が無い"
    );
    assert!(
        envs.contains("(\"DENNO_DEC_MIX_HOST_OPT\", \"on\")"),
        "env_gates.rs の既定台帳が on になっていない"
    );
    assert!(
        !gate.contains("env: \"DENNO_DEC_MIX_HOST_OPT\","),
        "既定 on なのに DEFAULT_OFF_GATES に残っている"
    );
    assert!(
        cuda_mod.contains("pub fn dec_mix_host_opt_line() -> Option<String> {"),
        "cuda/mod.rs に再輸出が無い"
    );
    assert!(
        cuda_mod.contains("pub fn dec_mix_host_opt_reset() {"),
        "cuda/mod.rs に reset の再輸出が無い"
    );

    // 4. 発火の証拠の行 (gpu_report + serve_flash)。
    assert!(
        report.contains("crate::cuda::dec_mix_host_opt_line()"),
        "gpu_report が HOST_OPT の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_mix_host_opt_line()"),
        "serve_flash が HOST_OPT の行を出していない"
    );
    assert!(
        report.contains("pub fn dec_mix_host_opt_boot_line() -> String {"),
        "gpu_report に起動行が無い"
    );
    assert!(
        serve.contains("gpu_report::dec_mix_host_opt_boot_line()"),
        "serve_flash が起動行を出していない"
    );
    // 積算はリクエスト終端で 0 に戻す (次のリクエストの行に前の回が混ざらない)。
    assert!(
        serve.contains("gpu_report::dec_mix_host_opt_reset();"),
        "serve_flash が HOST_OPT の積算を戻していない"
    );
}

/// task 4500: 既定 on を実物のゲート関数で確かめる (lab t4500b で採否 yes)。
#[cfg(feature = "cuda")]
#[test]
fn task4500_dec_mix_host_opt_is_default_on() {
    assert!(
        denno_engine::cuda::dec_mix_host_opt_on(),
        "DENNO_DEC_MIX_HOST_OPT が既定 on でない (lab t4500b で採否 yes)"
    );
    // 明示的な偽値だけが切り戻しになる。
    for off in ["0", "off", "false", "no"] {
        assert!(
            !denno_engine::cuda::dec_mix_host_opt_from_value(Some(off)),
            "{off} で切れない"
        );
    }
    // 既定 off の台帳に残っていないこと (載るのは PTX を読むゲートだけ)。
    assert!(
        !denno_engine::gate_audit::DEFAULT_OFF_GATES
            .iter()
            .any(|g| g.env == "DENNO_DEC_MIX_HOST_OPT"),
        "既定 on なのに DEFAULT_OFF_GATES に載っている"
    );
}
