use crate::*;

/// task 4455: decode のルータ softmax + top-k をデバイスで回すゲート
/// (`DENNO_DEC_MOE_DEVCHAIN`) の配線。
///
/// 見るのは 7 点。(1) ゲートの名前・既定 off・`bool_or` 形式。(2) 計画の門番。
/// (3) 鎖 (`router_in_mix_enqueue`) が logits の代わりに top-k を降ろす。
/// (4) `router_select_pre` がデバイスの選択を先に取り、剪定・マスク・統計が
/// 絡む回は従来経路へ落とす。(5) 台帳 (`env_gates`) と監査 (`gate_audit`) に
/// 登録されている。(6) 発火の証拠の行がある。(7) `ROUTER_FILLED` を落とす口。
#[test]
fn task4455_dec_moe_devchain_is_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let dev = std::fs::read_to_string(root.join("src/cuda/router_devchain.rs"))
        .expect("router_devchain.rs が読めない");
    let cuda_mod =
        std::fs::read_to_string(root.join("src/cuda/mod.rs")).expect("cuda/mod.rs が読めない");
    let mix = std::fs::read_to_string(root.join("src/cuda/mix.rs")).expect("mix.rs が読めない");
    let gemm = std::fs::read_to_string(root.join("src/cuda/gemm.rs")).expect("gemm.rs が読めない");
    let moe = std::fs::read_to_string(root.join("src/model/qwen4exp/moe.rs"))
        .expect("qwen4exp/moe.rs が読めない");
    let model_mod = std::fs::read_to_string(root.join("src/model/qwen4exp/mod.rs"))
        .expect("qwen4exp/mod.rs が読めない");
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
        "pub const DEC_MOE_DEVCHAIN_ENV: &str = \"DENNO_DEC_MOE_DEVCHAIN\";",
        "pub fn devchain_from_value(v: Option<&str>) -> bool {",
        "denno_telemetry::env_parse::bool_or(v, false)",
        "pub fn devchain_enabled() -> bool {",
        "pub fn devchain_line() -> Option<String> {",
    ] {
        assert!(dev.contains(s), "router_devchain.rs に {s} が無い");
    }

    // 2. 計画の門番 (k <= 32 / ne <= 1024) とカーネルの起動。
    assert!(
        dev.contains("pub fn plan_ok(ne: usize, k: usize) -> bool {"),
        "plan_ok が無い"
    );
    assert!(
        dev.contains("dno_router_softmax_topk") || dev.contains("router_dev_fns"),
        "既存カーネル (kernels_router225) を撃っていない"
    );

    // 3. 鎖: デバイス選択の回は logits を降ろさない。
    assert!(
        mix.contains("crate::cuda::router_devchain::enqueue("),
        "mix.rs の鎖が devchain を撃っていない"
    );
    assert!(
        mix.contains("if !dev_ok {"),
        "mix.rs の鎖が dev_ok で従来 D2H へ落ちていない"
    );
    assert!(
        mix.contains("pub fn router_in_mix_arm_with_topk("),
        "top-k の k を渡す arm が無い"
    );

    // 4. 選択の入口: デバイスの結果を先に取り、剪定・マスク・統計は従来経路。
    assert!(
        moe.contains("crate::cuda::router_devchain::take(lw.il, ne, k)"),
        "router_select_pre がデバイスの選択を取っていない"
    );
    for s in [
        "iv.expert_mask(lw.il).is_none()",
        "expert_prune_cfg(k) == (None, None)",
        "!router_sanitize_on()",
        "!expert_w_stats_on()",
    ] {
        assert!(moe.contains(s), "moe.rs の門番 {s} が無い");
    }
    // トークン入口で控えを落とす / 層入口で top-k の k を渡す。
    assert!(
        model_mod.contains("crate::cuda::router_devchain::token_start();"),
        "トークン入口で控えを落としていない"
    );
    assert!(
        model_mod.contains("router_in_mix_arm_with_topk("),
        "層入口が top-k の k を渡していない"
    );

    // 5. `ROUTER_FILLED` を落とす口 (古い pinned を読まない)。
    assert!(
        gemm.contains("pub(crate) fn router_filled_clear() {"),
        "gemm.rs に router_filled_clear が無い"
    );
    assert!(
        dev.contains("super::gemm::router_filled_clear();"),
        "take が ROUTER_FILLED を落としていない"
    );

    // 6. 台帳と監査に登録されている。
    assert!(
        envs.contains("\"DENNO_DEC_MOE_DEVCHAIN\","),
        "env_gates.rs の KNOWN_ENV_GATES に DEVCHAIN が無い"
    );
    assert!(
        envs.contains("(\"DENNO_DEC_MOE_DEVCHAIN\", \"off\")"),
        "env_gates.rs の既定台帳に DEVCHAIN が無い"
    );
    assert!(
        gate.contains("env: \"DENNO_DEC_MOE_DEVCHAIN\","),
        "gate_audit.rs の DEFAULT_OFF_GATES に DEVCHAIN が無い"
    );
    assert!(
        gate.contains("parse: crate::cuda::router_devchain::devchain_from_value,"),
        "gate_audit.rs の parse が繋がっていない"
    );
    assert!(
        cuda_mod.contains("pub fn dec_moe_devchain_from_value(v: Option<&str>) -> bool {"),
        "cuda/mod.rs に再輸出が無い"
    );

    // 7. 発火の証拠の行 (gpu_report + serve_flash)。
    assert!(
        report.contains("crate::cuda::dec_moe_devchain_line()"),
        "gpu_report が DEVCHAIN の行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_moe_devchain_line()"),
        "serve_flash が DEVCHAIN の行を出していない"
    );
}
