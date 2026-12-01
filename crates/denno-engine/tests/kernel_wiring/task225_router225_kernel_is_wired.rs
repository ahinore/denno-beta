use crate::*;

#[test]
fn task225_router225_kernel_is_wired() {
    assert!(ROUTER225_SRC.contains("dno_router_softmax_topk"));
    assert!(
        cuda_rs().contains("b\"dno_router_softmax_topk\\0\""),
        "cuda.rs が dno_router_softmax_topk を読んでいない"
    );
    for line in [
        "#define RT_MAX_PER 32",
        "#define RT_MAX_K 32",
        "#define RT_WARPS 4",
        "#define RT_THREADS (RT_WARPS * 32)",
    ] {
        assert!(ROUTER225_SRC.contains(line), "{line} が無い");
    }
    assert_eq!(
        cu_kernel_nargs(ROUTER225_SRC, "dno_router_softmax_topk"),
        7,
        "引数の個数がホストの起動と違う (logits/sels/wts/rowsum/nt/ne/k)"
    );
    assert!(
        ROUTER225_SRC.contains("const int t = blockIdx.x * RT_WARPS + wid;"),
        "1 ブロック 4 ワープ = 4 トークンの割り方が変わっている"
    );
    assert!(
        cuda_rs().contains("let grid = (nt.div_ceil(4) as u32, 1, 1);"),
        "router カーネルの grid が ceil(nt/4) でない"
    );
    assert!(
        cuda_rs().contains("ctx.launch_async(f_rt, grid, (128, 1, 1), 0, &mut args)"),
        "router カーネルの block が 128 でない"
    );
    // ゲートは qwen4exp の router 経路に配線されている (mask 有りはホストへ)。
    assert!(
        qwen4exp_src().contains("crate::cuda::pf_router_dev_on()"),
        "router のデバイス経路が qwen4exp に配線されていない"
    );
    assert!(
        qwen4exp_src().contains("&& expert_mask.is_none()"),
        "mask 有り (介入中) でデバイス経路に入ってしまう"
    );
    assert!(
        BUILD_PTX_SH.contains("router225)    echo \"kernels_router225.cu|nofmad\""),
        "build_ptx.sh の router225 が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("router225"),
        "targets_all に router225 が無い"
    );
}

const ROUTER225_SRC: &str = include_str!("../../kernels/kernels_router225.cu");
