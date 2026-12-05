use crate::*;

/// task 4430: decode の mix 鎖 (H2D → down/up GEMV → hc_mixed → ルータ GEMV →
/// D2H) を層ごとに CUDA Graph 1 発へ畳む配線 (`DENNO_DEC_LAYER_GRAPH`)。
///
/// 見るのは 5 点。(1) ゲートの名前と既定 off、台帳への登録。(2) 区間の入口が
/// H2D より前、出口が D2H の後ろ (= 同期の手前) にある。(3) 再生の回は
/// H2D / D2H を撃たない (`lg_skip`)。(4) 捕獲は 2 回目以降で、失敗したら
/// `capture_failed` で呼び出し側を従来経路へ落とす。(5) 発火の証拠の行がある。
#[test]
fn task4430_dec_layer_graph_is_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mix = std::fs::read_to_string(root.join("src/cuda/mix.rs")).expect("mix.rs が読めない");
    let graph = std::fs::read_to_string(root.join("src/cuda/dec_layer_graph.rs"))
        .expect("dec_layer_graph.rs が読めない");
    let lib = std::fs::read_to_string(root.join("src/cuda/mod.rs")).expect("mod.rs が読めない");
    let envs =
        std::fs::read_to_string(root.join("src/env_gates.rs")).expect("env_gates.rs が読めない");
    let audit =
        std::fs::read_to_string(root.join("src/gate_audit.rs")).expect("gate_audit.rs が読めない");
    let report =
        std::fs::read_to_string(root.join("src/gpu_report.rs")).expect("gpu_report.rs が読めない");
    let serve = std::fs::read_to_string(root.join("../denno-cli/src/serve_flash.rs"))
        .expect("serve_flash.rs が読めない");

    // 1. ゲート: 名前は 1 箇所の定数、既定は off。台帳と監査に載っている。
    for s in [
        "pub(crate) const LAYER_GRAPH_ENV: &str = \"DENNO_DEC_LAYER_GRAPH\";",
        "pub(crate) const DEFAULT_ON: bool = false;",
        "pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {",
        "pub(crate) fn usable() -> bool {",
        "pub(crate) fn capture_failed() -> bool {",
        "pub(crate) fn begin_capture() -> Option<Capture> {",
    ] {
        assert!(graph.contains(s), "dec_layer_graph.rs に {s} が無い");
    }
    assert!(
        envs.contains("\"DENNO_DEC_LAYER_GRAPH\","),
        "env_gates.rs の KNOWN_ENV_GATES に名前が無い"
    );
    assert!(
        audit.contains("env: \"DENNO_DEC_LAYER_GRAPH\","),
        "gate_audit.rs の DEFAULT_OFF_GATES に無い"
    );
    assert!(
        audit.contains("parse: crate::cuda::dec_layer_graph::parse_enabled,"),
        "gate_audit.rs の parse が繋がっていない"
    );
    assert!(
        lib.contains("pub(crate) mod dec_layer_graph;"),
        "cuda/mod.rs にモジュール宣言が無い"
    );

    // 2. 区間の入口と出口の順序: 入口 < 最初の H2D < D2H < 出口 < イベント待ち。
    let gate = mix
        .find("// ---- task 4430: mix 鎖 (H2D -> GEMV 列 -> D2H) をグラフ 1 発に")
        .expect("区間の入口が無い");
    let h2d = mix
        .find("if !lg_skip {\n                unsafe {\n                    check(\n                        (lib.memcpy_htod_async)(")
        .expect("H2D の抑止が無い");
    let d2h = mix
        .find("if !lg_skip {\n                unsafe {\n                    check(\n                        (lib.memcpy_dtoh_async)(ho.ptr, dm.ptr(), e * 4, std::ptr::null_mut()),")
        .expect("D2H の抑止が無い");
    let end = mix
        .find("// ---- task 4430: 捕獲の後始末")
        .expect("区間の出口が無い");
    let wait = mix
        .find("// task 282: 待ちは null ストリームのイベント 1 本。")
        .expect("同期の位置が無い");
    assert!(gate < h2d, "入口が H2D より後ろにある");
    assert!(h2d < d2h, "H2D が D2H より後ろにある");
    assert!(d2h < end, "出口が D2H より前にある");
    assert!(
        end < wait,
        "出口が同期より後ろにある (同期をグラフに巻き込んでいる)"
    );

    // 3. 再生の回は H2D / D2H を撃たない (グラフが同じコピーをする)。
    for s in [
        "let lg_skip = lg_replay;",
        "lg_suppress = Some(dec_graph::SuppressGuard::new());",
        "lg_cap = dec_layer_graph::begin_capture();",
        "drop(lg_suppress);",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    assert!(
        mix.contains("if !dec_graph::suppressed() {"),
        "ルータ GEMV の D2H が抑止されていない"
    );
    // グラフの再生はホストの詰め替えのあと (先に撃つと H2D が古いバイト列を読む)。
    let replay = mix
        .find("if lg_replay && !dec_layer_graph::launch(lg_key) {")
        .expect("再生の位置が無い");
    assert!(
        h2d < replay,
        "再生が H2D の手前にある (詰め替え前のバイト列を読む)"
    );
    assert!(replay < wait, "再生が同期より後ろにある");

    // 4. 指紋と捕獲失敗の扱い。
    for s in [
        "let lg_action = if lg_on {",
        "dec_graph::Action::Replay => {",
        "dec_graph::Action::Capture => {",
        "if let Some(c) = lg_cap.take() {",
        "dec_layer_graph::store(lg_key, exec);",
        "dec_layer_graph::note_capture_failed();",
        "if dec_layer_graph::capture_failed() {",
        "lgpush!(mix_gemv_tag(down_kind));",
        "lgpush!(mix_gemv_tag(up_kind));",
        "let (ru, rk, rn) = router_in_mix_armed_peek(e);",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 捕獲は 2 回目以降 (重みの初回 H2D を済ませてから)。
    assert!(
        graph.contains("match dec_graph::plan(state, seen) {"),
        "dec_graph::plan (2 回目以降の捕獲) を通していない"
    );

    // 5. 発火の証拠 (captures / replays / fallbacks) を出す。
    assert!(
        graph.contains("[dec-layer-graph] captures={c} replays={r} fallbacks={f}"),
        "統計行の書式が無い"
    );
    assert!(
        report.contains("crate::cuda::dec_layer_graph::stats_line()"),
        "gpu_report が統計行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_layer_graph_line()"),
        "serve_flash が統計行を出していない"
    );
}
