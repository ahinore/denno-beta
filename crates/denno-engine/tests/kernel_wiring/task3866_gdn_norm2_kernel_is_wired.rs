use crate::*;

/// task 3866: 出力 gated RMS norm の合体読み版 (`kernels_gdn_norm2.cu`) の配線。
///
/// 値の契約は「決定論」。旧 `dno_gdn_pf_norm128` と**和の木だけ**が違うので、
/// ここでは (1) .cu の形 (1 ワープ = 1 組 / float4 / 128 要素 / 式の順)、
/// (2) ホストのゲート・ローダ・起動・フォールバック、(3) 数値ミラー
/// (同じ 128 要素を 2 つの木で足したときの差) を固定する。
#[test]
fn task3866_gdn_norm2_kernel_is_wired() {
    let cuda = cuda_rs();
    let src = include_str!("../../kernels/kernels_gdn_norm2.cu");

    // ---- (1) カーネル本体 ----
    assert!(src.contains("dno_gdn_norm2("), "entry が .cu に無い");
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_norm2"), 6, "norm2 の引数");
    for line in [
        "#define NORM2_DV 128",
        "#define NORM2_THREADS 256",
        "#define NORM2_WARPS (NORM2_THREADS / 32)",
    ] {
        assert!(src.contains(line), "{line} が無い");
    }
    // 1 ワープ = 1 組 (lane が列を 4 本ずつ持ち、float4 で読む)。
    for s in [
        "const int lane = threadIdx.x & 31;",
        "const int slot = threadIdx.x >> 5;",
        "const long long row = (long long)blockIdx.x * NORM2_WARPS + slot;",
        "const int c = lane * 4;",
        "const float4 y4 = norm2_ld4(oy + base + c);",
        "const float4 z4 = norm2_ld4(z + base + c);",
        "const float4 w4 = norm2_ld4(wnorm + c);",
        "*(float4*)(oy + base + c) = o4;",
    ] {
        assert!(
            src.contains(s),
            ".cu に {s:?} が無い (合体読みの前提が崩れた)"
        );
    }
    // 和の木 (4 要素の昇順 -> xor 16,8,4,2,1) と 1 要素の式順。
    for s in [
        "ss += __shfl_xor_sync(0xffffffffu, ss, 16);",
        "ss += __shfl_xor_sync(0xffffffffu, ss, 8);",
        "ss += __shfl_xor_sync(0xffffffffu, ss, 4);",
        "ss += __shfl_xor_sync(0xffffffffu, ss, 2);",
        "ss += __shfl_xor_sync(0xffffffffu, ss, 1);",
        "const float rms = 1.0f / sqrtf(ss / (float)NORM2_DV + eps);",
        "o4.x = y4.x * rms * w4.x * (1.0f / (1.0f + expf(-z4.x)));",
    ] {
        assert!(src.contains(s), ".cu に {s:?} が無い (数値の契約が崩れた)");
    }

    // ---- (2) ホスト側 ----
    assert!(
        cuda.contains("b\"dno_gdn_norm2\\0\""),
        "cuda/ が dno_gdn_norm2 を名前で引いていない"
    );
    for s in [
        "pub const PF_GDN_NORM2_ENV: &str = \"DENNO_PF_GDN_NORM2\";",
        "pub const DEFAULT_GDN_NORM2: bool = false;",
        "fn gdn_norm2_on() -> bool {",
        "fn gdn_norm2_fn() -> Option<CUfunction> {",
        "const GDN_NORM2_THREADS: usize = 256;",
        "join(\"kernels_gdn_norm2.ptx\")",
        // ゲート off / PTX 無し / entry 無しは旧 norm へ落ちる (fail closed)。
        "let norm2 = if gdn_norm2_on() { gdn_norm2_fn() } else { None };",
        "fns.norm,",
    ] {
        assert!(cuda.contains(s), "cuda/ に {s:?} が無い");
    }
    // 起動は 1 ワープ = 1 組のブロックで、旧 norm と同じ引数を渡す。
    assert!(
        cuda.contains(".div_ceil(GDN_NORM2_THREADS / 32)"),
        "grid が 1 ブロック = GDN_NORM2_THREADS / 32 組になっていない"
    );

    // ---- build_ptx.sh ----
    assert!(
        BUILD_PTX_SH.contains("gdn_norm2)    echo \"kernels_gdn_norm2.cu|fmad|compute_90\" ;;"),
        "build_ptx.sh に gdn_norm2 の target が無い"
    );
    assert!(
        build_ptx_targets_all_text().contains("mix_fuse gdn_norm2"),
        "targets_all の末尾に gdn_norm2 を足していない"
    );

    // ---- 数値ミラー: 128 要素の二乗和を 2 つの木で足す ----
    // 旧: 4 本 x 32 要素の昇順和 -> xor 1,2 (4 本の木)
    // 新: 32 本 x 4 要素の昇順和 -> xor 16,8,4,2,1 (32 本の木)
    // 差は丸めだけ (相対 1e-6 の桁) であることを確かめる。
    let mut seed = 12345u64;
    let mut worst = 0.0f64;
    for _ in 0..64 {
        let x: Vec<f32> = (0..128)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect();
        // 旧: lane l が [32l, 32l+32) を昇順に足す。
        let mut old = [0f32; 4];
        for (l, slot) in old.iter_mut().enumerate() {
            let mut s = 0f32;
            for i in 0..32 {
                let v = x[l * 32 + i];
                s += v * v;
            }
            *slot = s;
        }
        let old = (old[0] + old[1]) + (old[2] + old[3]);
        // 新: lane l が [4l, 4l+4) を昇順に足し、xor 16,8,4,2,1 の木。
        let mut part = [0f32; 32];
        for (l, slot) in part.iter_mut().enumerate() {
            let mut s = 0f32;
            for i in 0..4 {
                let v = x[l * 4 + i];
                s += v * v;
            }
            *slot = s;
        }
        for off in [16usize, 8, 4, 2, 1] {
            for l in 0..32 {
                part[l] += part[l ^ off];
            }
        }
        let new = part[0];
        let d = (old as f64 - new as f64).abs();
        let scale = (old as f64).abs().max(1e-30);
        worst = worst.max(d / scale);
    }
    assert!(
        worst < 1e-5,
        "和の木の差が相対 {worst:.3e} (丸めの桁を超えている)"
    );
}
