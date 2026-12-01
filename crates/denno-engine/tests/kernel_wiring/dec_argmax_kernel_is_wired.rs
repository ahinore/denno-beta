use crate::*;

#[test]
fn dec_argmax_kernel_is_wired() {
    for want in ["dno_argmax_partial", "dno_argmax_final"] {
        assert!(
            DEC_ARGMAX_SRC.contains(want),
            "kernels_dec_argmax.cu に {want} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("\"{want}\\0\"")),
            "src/cuda が {want} を読んでいない (PTX の entry と launch が繋がらない)"
        );
    }
    // 同点は添字の小さい方 (CPU の argmax_first と同じ)。
    assert!(
        DEC_ARGMAX_SRC.contains("(x > bv || (x == bv && (unsigned int)i < bi))"),
        "同点を先頭に寄せる比較がカーネルに無い"
    );
    // NaN は比較が偽なので最大値にならない。-inf の初期値が番兵。
    assert!(
        DEC_ARGMAX_SRC.contains("__int_as_float(0xff800000u)"),
        "-inf の初期値がカーネルに無い"
    );
    // 有効な最大値が無い (全部 NaN) ときは CPU と同じ 0。
    assert!(
        DEC_ARGMAX_SRC.contains("const bool no_max = (bi == 0xffffffffu) || (bv == __int_as_float(0xff800000u));"),
        "番兵 / -inf のとき 0 を返す判定がカーネルに無い"
    );
    // 起動形: block は 256 固定 (dec_argmax.rs の ARGMAX_THREADS と一致)。
    assert!(
        cuda_rs().contains("pub const ARGMAX_THREADS: usize = 256"),
        "ARGMAX_THREADS が 256 でない"
    );
    // build_ptx.sh: target が nofmad で、targets_all にも入っている。
    assert!(
        BUILD_PTX_SH.contains("dec_argmax)   echo \"kernels_dec_argmax.cu|nofmad\""),
        "build_ptx.sh の dec_argmax が nofmad でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("dec_argmax"),
        "build_ptx.sh の targets_all に dec_argmax が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 1650: デバイス側 greedy argmax (`kernels_dec_argmax.cu`)
// ---------------------------------------------------------------------------
//
// logits (248,320 x 4 B) を D2H せず、デバイスで argmax して 4 B だけ戻す。
// ここで固定するのは 3 点:
//   1. カーネル 2 本の名前と、ホスト側 (`src/cuda/dec_argmax.rs`) が同じ名前を
//      読んでいること (PTX の entry 名と launch の対応)
//   2. CPU の `argmax_first` と同じ規則 (同点は先頭 / NaN は無視 / 全部 NaN なら 0)
//      の比較式と初期値がカーネルに書かれていること
//   3. `build_ptx.sh` がこの target を `-fmad=false` で作ること (丸め演算は無いが、
//      値の比較だけなので FMA の有無で変わらない。既存の nofmad 群に揃える)
const DEC_ARGMAX_SRC: &str = include_str!("../../kernels/kernels_dec_argmax.cu");
