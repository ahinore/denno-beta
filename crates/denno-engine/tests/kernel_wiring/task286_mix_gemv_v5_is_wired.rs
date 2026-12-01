use crate::*;

// task 286: mix の GEMV を v5 形 (68 B の対読み + 先読み) で撃つ。
//           PTX は kernels_moe_v5.ptx の既存エントリで、新しいカーネルは無い。
//           形は cuda::mix_v5_shape が決め、引数は **8 本固定** (lanes=1 でも
//           rows_per_block / lanes を渡す)。

#[test]
fn task286_mix_gemv_v5_is_wired() {
    // カーネルは既存の v5 (GDN の decode GEMV と同じ ABI)。
    assert_eq!(cu_kernel_nargs(MOE_V5_SRC, "dno_gemv_q8_0_v5"), 8);
    assert!(
        MOE_V5_SRC.contains("dno_v5_load17"),
        "v5 の 68 B の対読みが無い"
    );
    assert!(
        MOE_V5_SRC.contains("lane * per") && MOE_V5_SRC.contains("np / lanes"),
        "v5 のレーン分割が変わった"
    );
    // cuda.rs: 形の決定 (純関数)・起動・v5 の関数ポインタ。
    assert!(cuda_rs().contains("pub fn mix_v5_shape("), "mix_v5_shape が無い");
    assert!(cuda_rs().contains("fn launch_mix_v5("), "launch_mix_v5 が無い");
    assert!(
        cuda_rs().contains("gemv_v5_kernels()?.f[0]"),
        "mix_v5_plan が v5 の Q8_0 を取っていない"
    );
    // 引数 8 本 (rows_per_block / lanes を落とさない)。
    assert!(
        cuda_rs().contains("let (mut rows, mut lanes) = (plan.rows_per_block as c_int, plan.lanes as c_int);"),
        "launch_mix_v5 が rows/lanes を渡していない"
    );
    // 既定は task 422 で down だけ dn6、up は v5。`v5` / `1` / `both` で
    // v5 両方向 (task 286 の形) へ戻せる。
    assert!(
        cuda_rs().contains("_ => (MixGemv::Dn7, MixGemv::V5),"),
        "既定が (Dn6, V5) になっていない"
    );
    assert!(
        cuda_rs().contains("Some(\"1\") | Some(\"both\") | Some(\"v5\") => (MixGemv::V5, MixGemv::V5),"),
        "v5 両方向への切り戻しが無い"
    );
    assert!(
        cuda_rs().contains("Some(\"blk\") | Some(\"r8\") => (MixGemv::Blk, MixGemv::R8)"),
        "task 282 の形への切り戻しが無い"
    );
}
