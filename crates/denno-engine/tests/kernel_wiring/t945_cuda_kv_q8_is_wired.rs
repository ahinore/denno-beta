use crate::*;

// task 945 / 2470: Q8_0 の KV ミラー (decode full attention・opt-in)

/// `DENNO_CUDA_KV_Q8` の配線 (静的検査) と、PTX があるときの ABI (11 引数)。
///
/// 緑は発火の証拠ではない。lab では
/// `[attn-kvq8] on: row_bytes=...` / `[attn-kvq8] PTX ok` /
/// `[q4attn] ... kvq8 layers=N fallback=M ...` を数える。
#[test]
fn t945_cuda_kv_q8_is_wired() {
    const CU: &str = include_str!("../../kernels/kernels_attn_kvq8.cu");
    const KQ: &str = include_str!("../../src/cuda/kv_q8.rs");

    // 1. .cu: entry は extern "C" (mangle されると ABI 検査が静かに落ちる)。
    assert!(
        CU.contains("extern \"C\" __global__ void dno_attn_kvq8_decode("),
        "kernels_attn_kvq8.cu の entry が extern \"C\" でない"
    );
    // Q8_0 のブロック定義 (32 値 / 34 B) と行の長さの式。
    assert!(CU.contains("#define DNO_KVQ8_BLK 32"));
    assert!(CU.contains("#define DNO_KVQ8_BLOCK_BYTES 34"));
    assert!(
        CU.contains("const int row_bytes = (kv_dim >> 5) * DNO_KVQ8_BLOCK_BYTES;"),
        "行の長さが kv_dim/32*34 でない"
    );
    assert!(
        CU.contains("const int inb = e & 31;"),
        "ブロック内位置を e & 31 で出していない"
    );
    // 引数は 11 個 (Rust 側の KVQ8_NARGS と一致)。
    for p in [
        "*__restrict__ q,",
        "*__restrict__ kc,",
        "*__restrict__ vc,",
        "*__restrict__ part,",
        "int kv_dim,",
        "int t_total,",
        "int group,",
        "int dh,",
        "float scale,",
        "int n_split,",
        "int tile) {",
    ] {
        assert!(CU.contains(p), "dno_attn_kvq8_decode の引数に {p} が無い");
    }
    assert!(
        CU.contains("int tile) {") && !CU.contains("int tile2"),
        "引数は tile で終わる (KVQ8_NARGS = 11)"
    );

    // 2. Rust: ゲート / レイアウト / ABI の定数。
    for s in [
        "\"DENNO_CUDA_KV_Q8\"",
        "pub(crate) fn parse_gate(v: Option<&str>) -> bool {",
        // task 3027: 数値部は統合テスト (tests/q8_quant_roundtrip_3027.rs) から
        // 監査するため pub。ゲート/PTX は pub(crate) のまま。
        "pub fn pack_row(src: &[f32], dst: &mut [u8]) {",
        "pub fn row_bytes(kv_dim: usize) -> Option<usize> {",
        "pub(crate) const KVQ8_NARGS: usize = 11;",
        "pub(crate) const KVQ8_PACK_NARGS: usize = 5;",
        "dno_attn_kvq8_decode",
        "dno_kvq8_pack_row",
        "\"DENNO_CUDA_KV_Q8_KEEP_F32\"",
    ] {
        assert!(KQ.contains(s), "kv_q8.rs に {s} が無い");
    }
    // ゲートの既定は off (未知の値も off)。
    assert!(KQ.contains("None => false,"), "ゲートの既定が off でない");

    // 3. attn.rs: decode の入口で Q8 を先に試し、失敗したら f32 へ落ちる。
    for s in [
        "fn q4_attn_decode_kvq8(a: &Q4AttnCall<'_>) -> Option<Vec<f32>> {",
        "kv_q8::gate_on()",
        "kv_q8::note_fallback();",
        "kvq8_mirror_prepare(",
        "kvq8_mirror_stats()",
        "kvq8_gate_log(",
        "drop_f32_mirror_layer(cache_id, layer);",
        // decode の実サーバ経路 (デバイス連鎖) も Q8 を使う。
        "let kv_q8 = kv_q8::gate_on()",
        "Some((k, v)) => (k, v, KvStore::Q8),",
        "Q8 の attention は flashdec の門の外",
        "let tile_arg = q8 || t2_k.is_some() || tile_k.is_some();",
        // bf16 の門が開いている回は bf16 を優先する (混在させない)。
        "&& !kv_bf16",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // ミラーは f32 の登録簿と別 (prefill が f32 を要求するため)。
    assert!(
        cuda_rs().contains("pub(crate) static KVQ8_ATTN_MIRRORS"),
        "Q8 のミラー登録簿が無い"
    );
    // 融合カーネル (`DENNO_CUDA_FUSED_QKV_POST`) は Q8 の回に使わない
    // (ミラーへ f32 の行を直接書くため)。
    assert!(
        cuda_rs().contains("if qkv_post::fused_qkv_post_on() && !kv_bf16 && !kv_q8 {"),
        "Q8 の回に融合 qkv_post を止めていない"
    );

    // 3b. 1 行の量子化カーネル (decode のデバイス連鎖用)。ホストの pack と
    //     同じ丸め (f16 は round-to-nearest、量子化は roundf) であること。
    for s in [
        "extern \"C\" __global__ void dno_kvq8_pack_row(",
        "__float2half_rn(dk)",
        "roundf(xk * ik)",
        "fminf(fmaxf(roundf(xk * ik), -127.0f), 127.0f)",
    ] {
        assert!(CU.contains(s), "kernels_attn_kvq8.cu に {s} が無い");
    }

    // 4. build_ptx.sh: spec と targets_all (末尾)。-fmad=false は attention と揃える。
    let sh = include_str!("../../kernels/build_ptx.sh");
    assert!(
        sh.contains("attn_kvq8)    echo \"kernels_attn_kvq8.cu|nofmad\""),
        "build_ptx.sh に attn_kvq8 の spec が無い"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.ends_with("attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk mix_fuse gdn_norm2 gdn_pre2 attn_pf5 attn_pf6 attn_pf7 attn_pf9 mix_tcsk sh_gu2 mix_dn7c mix_nongemm gdn_pre2_split"),
        "targets_all の末尾に attn_kvq8 が無い: {targets}"
    );

    // 5. 収録済み PTX があれば ABI を数える (未生成ならスキップ = 再生成が要る)。
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ptx = root.join("kernels_attn_kvq8.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        let n = text
            .lines()
            .skip_while(|l| !l.contains(".visible .entry dno_attn_kvq8_decode("))
            .take_while(|l| !l.contains(')'))
            .filter(|l| l.trim_start().starts_with(".param"))
            .count();
        assert_eq!(n, 11, "PTX の dno_attn_kvq8_decode が 11 引数でない");
        let np = text
            .lines()
            .skip_while(|l| !l.contains(".visible .entry dno_kvq8_pack_row("))
            .take_while(|l| !l.contains(')'))
            .filter(|l| l.trim_start().starts_with(".param"))
            .count();
        assert_eq!(np, 5, "PTX の dno_kvq8_pack_row が 5 引数でない");
    }
}
