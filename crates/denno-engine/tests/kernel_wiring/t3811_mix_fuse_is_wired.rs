use crate::*;

/// task 3811: `kernels_mix_fuse.cu` (mix の 8 発を 1 起動に畳む) の配線。
///
/// 検査するもの:
/// 1. `build_ptx.sh` に対象と `-fmad=false` がある (PTX=fuse で作る)。
/// 2. ホスト (`src/cuda/mix.rs`) がゲート付きで撃ち、形と PTX を見て
///    ダメなら従来の鎖へ落ちる。
/// 3. `DENNO_PF_MIX_FUSE` / `DENNO_PF_MIX_FUSE_MAX` が env 台帳にある。
/// 4. 発火の計数 (PF_MIX_FUSE_CALLS) をテストが読む (撃った証拠)。
#[test]
fn t3811_mix_fuse_is_wired() {
    let src = include_str!("../../kernels/build_ptx.sh");
    assert!(
        src.contains("    mix_fuse\n"),
        "build_ptx.sh の targets_all に mix_fuse が無い"
    );
    assert!(
        src.contains("mix_fuse)     echo \"kernels_mix_fuse.cu|nofmad\""),
        "build_ptx.sh の mix_fuse が kernels_mix_fuse.cu を -fmad=false で作らない"
    );
    let cu = include_str!("../../kernels/kernels_mix_fuse.cu");
    for entry in ["dno_mix_fuse_down", "dno_mix_fuse_up"] {
        assert!(
            cu.contains(&format!("__global__ void {entry}(")),
            "kernels_mix_fuse.cu に {entry} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{entry}\\0\"")),
            "ローダが {entry} を引いていない"
        );
    }

    // ホスト: ゲート → 形の条件 → 1 起動。落ちたら従来の鎖。
    assert!(
        cuda_rs().contains("if pf_mix_fuse_on() && nt <= pf_mix_fuse_max_tok() {")
            && cuda_rs().contains("if pf_mix_fuse(norm, down, up, inject, nt, hc, e, lr, eps) {"),
        "pf_mix が融合経路をゲート付きで呼んでいない"
    );
    assert!(
        cuda_rs().contains("kernels_mix_fuse.ptx"),
        "融合カーネルの PTX の置き場所が無い"
    );
    for cond in [
        "if down.ty != T::Q8_0 || up.ty != T::Q8_0 {",
        "if inject.k != kx || inject.n != hc {",
        "if smem_down > PF_MIX_FUSE_SMEM_MAX || smem_up > PF_MIX_FUSE_SMEM_MAX {",
        "let pb = PF_MIX_FUSE_BLOCKS_UP.min(e);",
        "let tt = PF_MIX_FUSE_TOK_TILE.min(nt);",
        "let wi_bf16 = match pi_k {",
    ] {
        assert!(cuda_rs().contains(cond), "形の条件 {cond} が無い");
    }
    // 撃った回数を数える (分岐が発火した証拠)。
    assert!(
        cuda_rs().contains("PF_MIX_FUSE_CALLS.fetch_add(1, Ordering::Relaxed);"),
        "発火の計数が無い"
    );

    // env 台帳 (env_gates.rs) に 2 名が載っている。
    for name in ["DENNO_PF_MIX_FUSE", "DENNO_PF_MIX_FUSE_MAX"] {
        assert!(
            cuda_rs().contains(&format!("std::env::var(\"{name}\")")),
            "{name} を env から読んでいない"
        );
    }
    assert!(
        cuda_rs().contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "ゲートが明示的な真値を受ける形でない"
    );
    // 既定は off (`None => false`)。採択したらこの行を既定 on に変える。
    let at = cuda_rs()
        .find("pub(crate) fn pf_mix_fuse_from_value(")
        .expect("pf_mix_fuse_from_value が無い");
    let body = &cuda_rs()[at..];
    let end = body.find("\n}").expect("関数の終わりが無い");
    assert!(
        body[..end].contains("None => false"),
        "DENNO_PF_MIX_FUSE の既定が off でない"
    );
}
