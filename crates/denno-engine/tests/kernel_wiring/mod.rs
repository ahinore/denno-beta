//! カーネル配線テスト (1 カーネル = 1 ファイル)。
//!
//! `kernel_invariants.rs` は「共有のヘルパ + `.cu` / ホスト側の静的不変条件」を持ち、
//! ここは「新しいカーネル / ゲートを撃つ配線の検査」だけを持つ。目的は merge の
//! 衝突を減らすことで、以前は新しいカーネルの配線テストを `kernel_invariants.rs` の
//! **末尾の同じアンカー**へ追記していたため、速度系の枝が並行すると毎回そこで
//! 衝突していた (br3536/br3510、br3645 で実際に起きた)。
//!
//! # 新しいカーネルの配線テストを足すとき
//!
//! 1. `tests/kernel_wiring/<名前>.rs` を**新規作成**する。中身は
//!    `use crate::*;` + `#[test] fn ...` だけ。`cuda_rs()` などの共有ヘルパと、
//!    `kernel_invariants.rs` に残っている共有 `include_str!` 定数は `crate::*` で見える。
//! 2. このファイルの `mod` 一覧へ 1 行だけ足す (**アルファベット順**を保つ。
//!    下の `kernel_wiring_module_list_is_sorted_without_duplicates` が検査する)。
//! 3. `kernel_invariants.rs` の末尾には何も足さない (共有の末尾アンカーを作らない)。
//!
//! `include_str!` のパスはこのディレクトリ基準なので、`kernel_invariants.rs` から
//! 移した検査では `../../kernels/...` / `../../src/...` と 1 段深く書く。
//!
//! 1 ファイル 1 検査なので、2 本の枝が別々のカーネルを足したときに触るのは
//! 「自分の新しいファイル」と「この一覧の 1 行」だけで済む。

mod dec_argmax_kernel_is_wired;
mod dec_full_graph_is_wired;
mod dec_kv_bf16_only_wiring;
mod exp_iq_ld2_gate_is_wired;
mod exp_iq_ld2_kernels_are_wired;
mod exp_iq_lut_gate_is_wired;
mod exp_iq_lut_kernels_are_wired;
mod gdn_kprof_line_is_wired_at_prefill_end_without_sync;
mod gdn_pf2_kernel_is_wired;
mod gdn_pf2_scan_kernel_is_wired;
mod gdn_pf_scan_kernel_is_wired;
mod gdn_scan2_kernel_is_wired;
mod gdn_scan3_kernel_is_wired;
mod gemv_v5_q5k_kernel_is_wired;
mod kv_bf16_mirror_wiring;
mod mix_dev3_down_inj_is_wired;
mod mix_down_uint4_kernel_is_wired;
mod mix_fold_kernel_is_wired;
mod mix_inj2_gemv_kernel_is_wired;
mod mix_inj_gemv_kernel_is_wired;
mod mix_pf_gemm_kernel_is_wired;
mod mix_split_gemm_kernel_is_wired;
mod mix_tcsk_kernel_is_wired;
mod mix_up_warp_per_row_kernel_is_wired;
mod mix_upmix_kernel_is_wired;
mod parser_field_scope_is_per_file;
mod pf195_ple_fast_is_wired;
mod pf195_router_fast_is_wired;
mod pf209_pin_and_mixdevin_gates_default_on_and_are_wired;
mod pf222_attn_pf2_gate_is_wired_and_default_on;
mod pf222_sn3_gates_are_wired_and_default_on;
mod pf230_gates_are_wired_and_defaults_set;
mod pf5016_full_attn_opt3_is_wired;
mod pf_attn_devres_gate_defaults_on_and_is_wired;
mod pf_attn_flat_gate_defaults_on_and_is_wired;
mod pf_inj_f32_bf16_is_wired;
mod qkv_post_kernel_wiring;
mod t349_ple_pipe_is_wired_and_does_not_double_read;
mod t349_stream_pread_is_wired_through_the_wc_decision;
mod t357_ple_threads_gate_is_wired_to_the_pool;
mod t369_kv_async_is_wired;
mod t3811_mix_fuse_is_wired;
mod t394_restore_mt_is_wired;
mod t4080_exp_dn2_kernel_is_wired;
mod t4306_exp_overlap2_is_wired;
mod t470_early_route_is_wired;
mod t474_ram_readahead_cache_is_wired;
mod t482_early_route_window_exit_is_wired;
mod t486_early_route_small_window_is_wired;
mod t490_wide_window_budget_is_wired;
mod t5141_exp_iq4nl_wave1_is_wired;
mod t514_host_page_cache_instruments_and_end_drop_are_wired;
mod t530_staging_copy_instruments_and_gates_are_wired;
mod t534_down_q5_1_vector_kernel_is_wired;
mod t534_seg_fast_gates_are_wired;
mod t546_odirect_bounce_is_wired;
mod t565_res_pin_and_restore_nosync_are_wired;
mod t945_cuda_kv_q8_is_wired;
mod task1617_mix_zc_host_pinned_guard_is_wired;
mod task225_ba225_kernel_is_wired;
mod task225_gdn_pf3_kernel_is_wired;
mod task225_router225_kernel_is_wired;
mod task228_gdn_pf_wy_kernel_is_wired;
mod task278_seg_k_kernels_are_wired;
mod task282_mix_gemv_kernels_are_wired;
mod task286_mix_gemv_v5_is_wired;
mod task3025_exp_mt_kernels_are_wired;
mod task311_gdn_pf_wy4_kernel_is_wired;
mod task317_ssm_mix_keep_is_wired;
mod task320_upload_thread_lookahead_is_wired;
mod task3510_gdn_chain3_kernel_is_wired;
mod task3611_gdn_pf_c64_scan_lite_is_wired;
mod task3636_mix_splitk_gemm_is_wired;
mod task3666_small_splitk2_is_wired;
mod task3711_small_m_iq_gemm_is_default_on;
mod task3866_gdn_norm2_kernel_is_wired;
mod task393_gdn_wstat_is_wired_through_one_helper;
mod task393_kv_bulk_is_wired_through_push_many;
mod task393_ple_pin_is_wired_to_the_round_trip_buffer;
mod task397_gdn_pf_wy5_kernel_is_wired;
mod task407_gdn_pf_wy6_kernel_is_wired;
mod task407_gdn_pf_wy7_kernel_is_wired;
mod task407_gdn_tc1_gate_is_wired;
mod task415_embed_par_and_overlap_are_wired;
mod task4177_sh2_kernel_is_wired;
mod task418_mix_dn5_kernel_is_wired;
mod task419_iq_min_rows_is_wired_into_the_stream_split;
mod task4211_gemm_ba2_is_wired;
mod task422_mix_dn6_kernel_is_wired;
mod task4261_tc8q3_is_wired;
mod task427_dn6_reused_for_full_and_head_is_wired;
mod task4316_full_i8mma_is_wired;
mod task431_dn7_down_four_lanes_per_pair_is_wired;
mod task431_mix_zc_out_with_fused_up_and_side_stream_h2d_are_wired;
mod task437_up4_four_lanes_per_pair_up_is_wired;
mod task4387_gdn_pf_c64_scan_opt3_is_wired;
mod task4396_q8_i8mma5_pack5_scratch_is_wired;
mod task4411_bg_dma_is_wired;
mod task4416_bm256_is_wired;
mod task4420_dec_exp_hit2_is_wired;
mod task4425_dec_out_coal_gemv_is_wired;
mod task4430_dec_layer_graph_is_wired;
mod task4432_pf_attn_v9_is_wired;
mod task4441_gdn_pf_c64_opt4_is_wired;
mod task4446_exp_copymt_is_wired;
mod task4450_dec_nosync_mix_is_wired;
mod task4451_exp_glue_opt_is_wired;
mod task4452_pf_attn_v9_parity_is_wired;
mod task4455_dec_moe_devchain_is_wired;
mod task4460_dec_mix_opt3_is_wired;
mod task4475_dec_mix_nosync2_is_wired;
mod task4476_bundle_promotes_attn9_and_gdn_opt4;
mod task4480_dec_defwait_cut_is_wired;
mod task448_flashdec_tile_kernel_and_wiring;
mod task4500_dec_mix_host_opt_is_wired;
mod task457_pf_elem_kernel_and_wiring;
mod task460_flashdec_combine_gate_kernel_and_wiring;
mod task461_pf_ple_kernel_and_wiring;
mod task464_mix_nowait_wiring;
mod task4661_gu_opt_is_wired;
mod task468_full_mix_nowait_wiring;
mod task4706_pf_d2d_fuse_is_wired;
mod task4806_pf_mix_nongemm_fuse_is_wired;
mod task481_up_split_dma_wiring;
mod task4831_pf_expmoe_prep_opt_is_wired;
mod task4836_pf_full_prep_fuse_is_wired;
mod task4866_gdn_pre2_split_is_wired;
mod task4906_host_prep_opt_is_wired;
mod task4946_mix_i8zero_is_wired;
mod task496_mix_dn8_lane_packed_gemv_is_wired;
mod task4991_mix_i8zero2_is_wired;
mod task4996_mix_elem_opt_is_wired;
mod task520_flashdec_two_key_kernel_and_wiring;
mod task657_gdn_pf_c64_kernel_is_wired;

/// 上の `mod` 一覧がソート済みで重複が無いことを検査する。
///
/// 1 行 1 エントリの一覧は「1 行足すだけ」で済む代わりに、足す場所を間違えると
/// 並びが崩れて次の merge で無駄な衝突になる。ここで機械的に固定しておく。
#[test]
fn kernel_wiring_module_list_is_sorted_without_duplicates() {
    let src = include_str!("mod.rs");
    let mods: Vec<&str> = src
        .lines()
        .filter_map(|l| l.trim().strip_prefix("mod "))
        .map(|l| l.trim_end_matches(';').trim())
        .collect();
    assert!(!mods.is_empty(), "mod 一覧が空 (このテストの解析が壊れている)");
    let mut sorted = mods.clone();
    sorted.sort_unstable();
    assert_eq!(mods, sorted, "mod 一覧がアルファベット順でない");
    let mut uniq = mods.clone();
    uniq.dedup();
    assert_eq!(mods.len(), uniq.len(), "mod 一覧に重複がある");
}
