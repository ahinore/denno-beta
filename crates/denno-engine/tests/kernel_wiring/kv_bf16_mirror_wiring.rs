use crate::*;

/// task 1602: decode の KV ミラーを bf16 で持つ (`DENNO_CUDA_KV_BF16`) の配線。
///
/// GPU 無しでは走らせられないので、**ホストと .cu / PTX の契約**だけを固定する:
/// カーネル名と引数 (12 本 / 7 本) / bf16 のロードと変換の丸め / build_ptx.sh の
/// target と arch / ホスト側のゲート名・PTX のパス・変換の呼び出し。
#[test]
fn kv_bf16_mirror_wiring() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_attn_dec6.cu"))
        .expect("kernels_attn_dec6.cu が無い");
    let ptx = std::fs::read_to_string(dir.join("kernels_attn_dec6.ptx"))
        .expect("kernels_attn_dec6.ptx が無い");
    // .cu: 2 本のカーネルと、bf16 のロード (8 要素 = 16 B) と丸め。
    assert!(
        cu.contains("extern \"C\" __global__ void dno_attn_flashdec_t2b("),
        "dno_attn_flashdec_t2b の定義が無い"
    );
    assert!(
        cu.contains("extern \"C\" __global__ void dno_kv_f32_to_bf16_d("),
        "dno_kv_f32_to_bf16_d の定義が無い"
    );
    assert!(
        cu.contains("const __nv_bfloat16 *__restrict__ kc"),
        "K が bf16 のポインタでない (f32 を読む版と取り違えている)"
    );
    assert!(
        cu.contains("__floats2bfloat162_rn(v[0], v[1])"),
        "変換の丸めが prefill v4 と違う"
    );
    // PTX: 引数の個数 (第 3 版と同じ 12 本 / 変換 7 本)。
    let m = ptx_kernels(&ptx);
    assert_eq!(m.get("dno_attn_flashdec_t2b"), Some(&12), "t2b の引数");
    assert_eq!(
        m.get("dno_kv_f32_to_bf16_d"),
        Some(&7),
        "変換カーネルの引数"
    );
    // build_ptx.sh: target が nofmad + compute_90 で、targets_all の末尾に居る。
    assert!(
        BUILD_PTX_SH.contains("attn_dec6)    echo \"kernels_attn_dec6.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_dec6 の spec が違う"
    );
    assert!(
        build_ptx_targets_all_text().contains("gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse"),
        "targets_all の末尾に attn_dec6 が無い"
    );
    // ホスト側: ゲート名・PTX のパス・カーネル名・変換の呼び出し・
    // decode の入口 (1 行追記と attention の選択) が配線されている。
    for s in [
        "DENNO_CUDA_KV_BF16",
        "kernels_attn_dec6.ptx",
        "DEC6_NARGS",
        "DEC6_CONV_NARGS",
        "dno_attn_flashdec_t2b",
        "dno_kv_f32_to_bf16_d",
        "fn mirror_row_reserve_bf16(",
        "fn mirror_append_bf16(",
        "fn launch_kv_conv(",
        "dec6_shape_ok(",
    ] {
        assert!(cuda_rs().contains(s), "cuda 側に {s} が無い");
    }
    // f32 を手放すのは変換が通った後だけ (失敗したら f32 で回せる)。
    let attn = cuda_rs();
    let conv = attn
        .find("fn mirror_append_bf16(")
        .expect("mirror_append_bf16 が無い");
    let body = &attn[conv..];
    let launch = body.find("launch_kv_conv(").expect("変換の起動が無い");
    let commit = body
        .find("mirror_row_commit16(")
        .expect("台帳の前進が無い");
    assert!(
        launch < commit,
        "変換の起動より先に f32 を手放している (失敗時に戻れない)"
    );
}
