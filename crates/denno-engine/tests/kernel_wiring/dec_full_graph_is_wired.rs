use crate::*;

/// task 4385: decode の full attention 12 層の起動列を 2 つの区間
/// (`DENNO_DEC_FULL_GRAPH`) で CUDA Graph にする配線。
///
/// 見るのは 5 点。(1) ゲートの名前と既定 off。(2) 区間の入口が
/// `dec_full_dev::forward_inner` の qkv GEMV の手前と attention の手前にあり、
/// 出口 (`finish`) が q/k 正規化の後と出力投影の後にある。(3) 捕獲中の確保を
/// 避けるため、norm の H2D と scratch の ensure が区間の手前へ出ている。
/// (4) 動的な引数 (pos/len 依存) を差し替える口が `launch_async_on` にあり、
/// ノードの並びを捕獲時の記録と突き合わせている。(5) 発火の証拠の行がある。
#[test]
fn task4385_dec_full_graph_is_wired() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let attn = std::fs::read_to_string(root.join("src/cuda/attn.rs")).expect("attn.rs が読めない");
    let graph = std::fs::read_to_string(root.join("src/cuda/dec_full_graph.rs"))
        .expect("dec_full_graph.rs が読めない");
    let ctx = std::fs::read_to_string(root.join("src/cuda/ctx.rs")).expect("ctx.rs が読めない");
    let lib = std::fs::read_to_string(root.join("src/cuda/mod.rs")).expect("mod.rs が読めない");
    let envs = std::fs::read_to_string(root.join("src/env_gates.rs")).expect("env_gates.rs が読めない");
    let report = std::fs::read_to_string(root.join("src/gpu_report.rs")).expect("gpu_report.rs が読めない");
    let serve = std::fs::read_to_string(root.join("../denno-cli/src/serve_flash.rs"))
        .expect("serve_flash.rs が読めない");

    // 1. ゲート: 名前は 1 箇所の定数、既定は off。
    for s in [
        "pub(crate) const ENV: &str = \"DENNO_DEC_FULL_GRAPH\";",
        "pub(crate) const DEFAULT_ON: bool = false;",
        "pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {",
        "pub(crate) fn usable() -> bool {",
        "pub(crate) fn graph_available() -> bool {",
    ] {
        assert!(graph.contains(s), "dec_full_graph.rs に {s} が無い");
    }
    assert!(
        envs.contains("\"DENNO_DEC_FULL_GRAPH\","),
        "env_gates.rs の KNOWN_ENV_GATES に名前が無い"
    );
    // 既定はコードの定数 (`DEFAULT_ON`) で決めるので、既定台帳には載せない
    // (DENNO_DEC_SSM_GRAPH と同じ扱い)。
    assert!(
        !envs.contains("(\"DENNO_DEC_FULL_GRAPH\","),
        "既定台帳に載っている (定数既定と二重管理になる)"
    );

    // 2. 区間の入口と出口。PRE は qkv GEMV の手前で入り、正規化の後で閉じる。
    //    POST は attention の手前で入り、出力投影の後で閉じる。
    for s in [
        "let mut pre = if qkv_post::fused_qkv_post_on() {",
        "dec_full_graph::Segment::begin(",
        "dec_graph::slot_for(a.cache_id, a.layer, 0),",
        "pre.start_capture();",
        "pre.finish()?;",
        "// task 4385: bf16 の KV ミラーでも区間にする",
        "dec_graph::slot_for(a.cache_id, a.layer, 1),",
        "post.start_capture();",
        "post.finish()?;",
    ] {
        assert!(attn.contains(s), "attn.rs に {s} が無い");
    }
    let pre_at = attn.find("let mut pre = if qkv_post::fused_qkv_post_on() {").unwrap();
    let qkv_loop = attn.find("for u in a.qkv_units {").unwrap();
    let pre_end = attn.find("pre.finish()?;").unwrap();
    let attn_launch = attn.find("let (aptr, a_gated) = attn_launch(").unwrap();
    let post_at = attn
        .find("// task 4385: bf16 の KV ミラーでも区間にする")
        .unwrap();
    let post_end = attn.find("post.finish()?;").unwrap();
    assert!(pre_at < qkv_loop, "PRE の入口が qkv GEMV より後ろにある");
    assert!(pre_end < attn_launch, "PRE の出口が attention より後ろにある");
    assert!(post_at < attn_launch, "POST の入口が attention より後ろにある");
    assert!(attn_launch < post_end, "POST の出口が attention より前にある");

    // 3. 捕獲中の cuMemAlloc を避ける: norm の H2D と scratch の ensure が
    //    区間の手前 (PRE の入口より前) にある。
    let upload = attn.find("upload_norms(st, a)?;").unwrap();
    assert!(upload < pre_at, "upload_norms が PRE 区間の中にある");
    let ensure = attn.find("fn pre_ensure_attn_scratch(").unwrap();
    let ensure_call = attn
        .find("let (sout, spart, spart2) = pre_ensure_attn_scratch(a, qd)?;")
        .unwrap();
    assert!(ensure > 0, "pre_ensure_attn_scratch の定義が無い");
    // 呼び出しは `Segment::begin` の直前 (else 腕の中) にあり、捕獲の開始より前。
    let begin_after = attn.find("dec_graph::slot_for(a.cache_id, a.layer, 1),").unwrap();
    assert!(
        ensure_call < begin_after,
        "scratch の ensure が POST 区間の開始より後ろにある"
    );

    // 4. 動的な引数の差し替えと、ノードの並びの検証。
    for s in [
        "if super::dec_full_graph::replay_launch(f, grid, block, shmem, args)? {",
        "super::dec_full_graph::note_capture_launch(f, grid, block, shmem);",
    ] {
        assert!(ctx.contains(s), "ctx.rs に {s} が無い");
    }
    for s in [
        "pub(crate) fn replay_launch(",
        "\"cuGraphExecKernelNodeSetParams\"",
        "\"cuGraphGetNodes\"",
        "\"cuGraphKernelNodeGetParams\"",
        "fn graph_nodes(graph: CUgraph, sigs: &[Sig]) -> Result<Vec<CUgraphNode>> {",
        "bail!(\"full graph: ノード {} の並びが記録と違う\", i)",
    ] {
        assert!(graph.contains(s), "dec_full_graph.rs に {s} が無い");
    }
    // 指紋は attn.rs の dec_full_dev 側 (層のポインタと形を知っている場所) にある。
    for s in [
        "fn pre_key(",
        "fn post_key(",
        "fn pre_ensure_attn_scratch(",
        // pos 依存の cs と len 依存の t / ミラー行は指紋に入れない (差し替える)。
        "/// `cs` (pos 依存) は**入れない**",
    ] {
        assert!(attn.contains(s), "attn.rs に {s} が無い");
    }
    for s in [
        "graph_get_nodes: Option<dec_full_graph::FnCuGraphGetNodes>,",
        "graph_kernel_node_get_params: Option<dec_full_graph::FnCuGraphKernelNodeGetParams>,",
        "graph_exec_kernel_node_set_params: Option<dec_full_graph::FnCuGraphExecKernelNodeSetParams>,",
        "sym_opt(handle, \"cuGraphExecKernelNodeSetParams\")",
    ] {
        assert!(lib.contains(s), "mod.rs に {s} が無い");
    }

    // 5. 発火の証拠 (captures / replays / fallbacks / setparams) を出す。
    for s in [
        "pub(crate) fn stats_line() -> Option<String> {",
        "captures={c} replays={r} fallbacks={f} setparams={s}",
    ] {
        assert!(graph.contains(s), "dec_full_graph.rs に {s} が無い");
    }
    assert!(
        report.contains("crate::cuda::dec_full_graph::stats_line()"),
        "gpu_report が統計行を出していない"
    );
    assert!(
        serve.contains("gpu_report::dec_full_graph_line()"),
        "serve_flash が統計行を出していない"
    );
}
