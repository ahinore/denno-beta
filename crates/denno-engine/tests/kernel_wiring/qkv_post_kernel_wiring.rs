use crate::*;

/// task 860: `kernels_qkv_post.cu` (Q/K 正規化 + RoPE + KV 行追記の融合) の配線。
///
/// GPU 無しでは走らせられないので、**ホストと .cu の契約**だけを固定する:
/// カーネル名 / 引数 17 個の並び / unfused と同じ丸めの式 / KV 行への直書き /
/// build_ptx.sh の target (`nofmad`) / ホスト側のゲート名と PTX のパスと ABI 数。
/// 数値は CPU ミラーと lab の A/B (md5 と [fused-qkv-post]) が見る。
#[test]
fn qkv_post_kernel_wiring() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_qkv_post.cu"))
        .expect("kernels_qkv_post.cu が無い");
    let sig = cu
        .find("extern \"C\" __global__ void dno_dec_qknorm_rope_kv(")
        .expect("dno_dec_qknorm_rope_kv の定義が無い");
    let body = &cu[sig..];
    let head = &body[..body.find(')').expect("引数リストが閉じない")];
    let names = [
        "const float* __restrict__ qkv",
        "float* __restrict__ q_out",
        "float* __restrict__ gate_out",
        "float* __restrict__ k_out",
        "float* __restrict__ kv_out",
        "float* __restrict__ dst_k_row",
        "float* __restrict__ dst_v_row",
        "const float* __restrict__ wq",
        "const float* __restrict__ wk",
        "DnoRopeCsKv cs",
        "int heads",
        "int kv_heads",
        "int dh",
        "int n_rot",
        "int qg_dim",
        "int kv_dim",
        "float eps",
    ];
    let mut at = 0usize;
    for n in names {
        let pos = head[at..]
            .find(n)
            .unwrap_or_else(|| panic!("引数 {n} がこの順に無い"));
        at += pos + n.len();
    }
    // 正規化と rope は unfused の `dno_dec_qknorm_rope` と同じ演算列。
    assert!(
        cu.contains("sn[i] = __fmul_rn(__fmul_rn(sh[i], inv), w[i]);"),
        "正規化の式が違う"
    );
    assert!(
        cu.contains("v = __fsub_rn(__fmul_rn(sn[i], c), __fmul_rn(sn[i + half], s));"),
        "rope 前半の式が違う"
    );
    assert!(
        cu.contains("v = __fadd_rn(__fmul_rn(sn[j], s), __fmul_rn(sn[i], c));"),
        "rope 後半の式が違う"
    );
    // KV 行への直書き (D2D を省く本体)。
    assert!(cu.contains("dst_k_row[o] = v;"), "K 行への直書きが無い");
    // V のミラー行は K と別バッファなので、位置は K と同じ `kh * dh + i`
    // (lab t860b の自己診断で `voff + i` が別の行を壊していたのを直した)。
    assert!(
        cu.contains("dst_v_row[(size_t)kh * (size_t)dh + (size_t)i] = v;"),
        "V 行への直書きが無い"
    );
    assert!(
        !cu.contains("dst_v_row[voff"),
        "V 行に kv_out の [K | V] 並び (voff) を使ってはいけない"
    );
    // build_ptx.sh: target が nofmad で、targets_all の末尾に居る。
    assert!(
        BUILD_PTX_SH.contains("qkv_post)     echo \"kernels_qkv_post.cu|nofmad\""),
        "build_ptx.sh の qkv_post が nofmad でない"
    );
    assert!(
        build_ptx_targets_all_text().contains("gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse"),
        "targets_all の末尾に qkv_post が無い"
    );
    // ホスト側: ゲート名・PTX のパス・カーネル名・ABI の本数。
    for s in [
        "DENNO_CUDA_FUSED_QKV_POST",
        "kernels_qkv_post.ptx",
        "dno_dec_qknorm_rope_kv",
        "QKV_POST_NARGS",
    ] {
        assert!(cuda_rs().contains(s), "cuda 側に {s} が無い");
    }
}
