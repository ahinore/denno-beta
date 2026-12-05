use crate::*;

// ---------------------------------------------------------------------------
// task 4314: `module_get_function` のフィールド名 -> カーネル名の対応は
// 「その起動サイトと同じファイル」で解決する。
//
// br4286 では gemm.rs の `fns.gemm` (dno_gemm_tc_i8_w, block 256) と
// mix.rs の `fns.gemm` (dno_mix_pf_gemm, block 128) が同じフィールド名
// `gemm` を使っていた。旧パーサはフィールド名だけをキーにした大域表
// (後勝ち) だったため、両方の起動サイトが dno_mix_pf_gemm に寄り、
// block 256 と 128 の不一致で
// `mix_pf_gemm_kernel_is_wired` が落ちた。
//
// ここでは 2 ファイルを連結した合成ソースで、各起動サイトが自分の
// ファイルで宣言された対応へ解決されることを固定する。
// ---------------------------------------------------------------------------

fn register(field: &str, kernel: &str) -> String {
    format!(
        "let mut {field}: u64 = 0;\n\
         (lib.module_get_function)(&mut {field}, module, b\"{kernel}\\0\".as_ptr() as *const c_char);\n"
    )
}

fn launch(field: &str, block: u32) -> String {
    format!("ctx.launch_async(fns.{field}, (1, 1, 1), ({block}, 1, 1), 0, &mut args);\n")
}

#[test]
fn parser_resolves_field_names_within_the_declaring_file() {
    let src = concat_cuda_files(&[
        (
            "gemm_like.rs",
            &(register("gemm", "dno_gemm_tc_i8_w") + &launch("gemm", 256)),
        ),
        (
            "mix_like.rs",
            &(register("gemm", "dno_mix_pf_gemm") + &launch("gemm", 128)),
        ),
    ]);
    let map = launch_map_from_cuda(&src);
    assert_eq!(
        map.block_status("dno_gemm_tc_i8_w"),
        ShapeStatus::Resolved([256, 1, 1]),
        "gemm_like.rs の fns.gemm が別ファイルのカーネルへ寄った: {}",
        map.summary()
    );
    assert_eq!(
        map.block_status("dno_mix_pf_gemm"),
        ShapeStatus::Resolved([128, 1, 1]),
        "mix_like.rs の fns.gemm が別ファイルのカーネルへ寄った: {}",
        map.summary()
    );
}

#[test]
fn parser_does_not_guess_an_ambiguous_cross_file_field() {
    // 宣言元が 2 つあるフィールドを、どちらでも宣言していないファイルから
    // 撃った場合は推測しない (旧実装は後勝ちで片方へ寄せていた)。
    let src = concat_cuda_files(&[
        ("a.rs", &register("gemm", "dno_a")),
        ("b.rs", &register("gemm", "dno_b")),
        ("c.rs", &launch("gemm", 64)),
    ]);
    let map = launch_map_from_cuda(&src);
    assert!(
        matches!(map.block_status("dno_a"), ShapeStatus::Unresolved(_)),
        "曖昧な fns.gemm が dno_a へ推測された: {}",
        map.summary()
    );
    assert!(
        matches!(map.block_status("dno_b"), ShapeStatus::Unresolved(_)),
        "曖昧な fns.gemm が dno_b へ推測された: {}",
        map.summary()
    );
    assert!(
        map.unresolved_sites
            .iter()
            .any(|(_, why)| why.contains("曖昧")),
        "曖昧さが unresolved として記録されていない: {:?}",
        map.unresolved_sites
    );
}
