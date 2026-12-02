//! task 3949: `DENNO_*` 環境変数パーサの全域性 (totality) を固定する。
//!
//! 目的は 3 つ。
//!
//! 1. すべての公開 env パーサに敵対的入力 (None / 空 / 空白 / 負 / 桁あふれ /
//!    NaN / inf / NUL / 改行付き / 4 KiB / マルチバイト UTF-8) を流し、
//!    **panic しない**ことと **実行時間が有界**であることを確かめる。
//! 2. 真偽・数値ゲートは未設定・空・空白・解析不能値で「既定」に落ちること
//!    (`denno_telemetry::env_parse` の規則) を確かめる。代表的なゲートは
//!    既定値をリテラルで固定する (既定の黙った変更を検出する)。
//! 3. `crates/denno-engine/src` と `crates/denno-server/src` の本番コードに
//!    `std::env::var(...)...parse()...unwrap()/expect()` が無いことを静的に監査する。
//!
//! このテストは CPU だけで決定的に走る (env を書き換えない。パーサは純関数)。
//! env を実際に設定する経路は `tests/env_value_parse_3754.rs` が見ている。

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use denno_telemetry::env_parse::{
    bool_or, parse_bool, parse_f32, parse_f64, parse_num_opt, parse_u64, parse_usize,
};

/// 1 呼び出しの上限。4 KiB 文字列でも µs 台なので、これは「停止しない」ことの
/// 検出器 (無限ループ・病的な再帰) として十分に緩い。
const CALL_BUDGET: Duration = Duration::from_secs(2);

/// 真値の表記 (小文字化後)。
const ON_SPELLINGS: &[&str] = &["1", "true", "yes", "on", "TRUE", "On", " 1 ", "\ttrue\n"];
/// 偽値の表記。
const OFF_SPELLINGS: &[&str] = &["0", "false", "no", "off", "FALSE", "Off", " 0 ", "\toff\n"];

/// 敵対的入力の全体。task 3949 が列挙したものをすべて含む。
fn adversarial() -> Vec<Option<String>> {
    let mut v: Vec<Option<String>> = vec![None];
    for s in [
        "",
        " ",
        "\t \n",
        "0",
        "1",
        "-1",
        "true",
        "false",
        "yes",
        "no",
        "on",
        "off",
        "999999999999999999999999999999",
        "-999999999999999999999",
        "NaN",
        "inf",
        "-inf",
        "\u{0}",
        "1\n",
        "1\u{0}",
        "2",
        "auto",
        "yesplease",
        "8 MiB",
        "0x10",
        "--1",
        "++1",
    ] {
        v.push(Some(s.to_string()));
    }
    // 4 KiB ASCII (上限判定の外側でも panic しないこと)。
    v.push(Some("A".repeat(4096)));
    // マルチバイト UTF-8 (バイト境界での slicing が無いこと)。
    v.push(Some("日本語Ω🚀é".to_string()));
    v.push(Some("Ω".repeat(1024)));
    v
}

/// 解析不能 (どの真偽/数値表記にもならない) 文字列。
/// 浮動小数では `-1` は有効 (範囲外は clamp) なので、浮動小数用は別に持つ。
const FLOAT_GARBAGE: &[&str] = &["yesplease", "1k", "0x10", "8 MiB", "なにか", "1\u{0}"];

const GARBAGE: &[&str] = &[
    "yesplease",
    "-1",
    "1k",
    "0x10",
    "8 MiB",
    "なにか",
    "1\u{0}",
    "999999999999999999999999999999",
];

/// `f` を `input` で 1 回呼び、panic せず `CALL_BUDGET` 内に終わることを確かめる。
fn call_bounded<T>(label: &str, input: Option<&str>, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|_| panic!("{label} が入力 {input:?} で panic した"));
    let dt = start.elapsed();
    assert!(
        dt < CALL_BUDGET,
        "{label} が入力 {input:?} で {dt:?} かかった (上限 {CALL_BUDGET:?})"
    );
    out
}

// ---------------------------------------------------------------------------
// 1) 全公開パーサの全域性スイープ
// ---------------------------------------------------------------------------

/// `(表示名, パーサ)`。戻り値は `Debug` 表記の文字列に潰す (型を問わず
/// 「呼べた」ことだけを見る)。すべて非捕捉クロージャなので fn ポインタに落ちる。
type SweepParser = (&'static str, fn(Option<&str>) -> String);

macro_rules! parser {
    ($name:expr, $f:expr) => {{
        fn wrapper(v: Option<&str>) -> String {
            format!("{:?}", $f(v))
        }
        ($name, wrapper as fn(Option<&str>) -> String)
    }};
}

fn sweep_parsers() -> Vec<SweepParser> {
    use denno_engine::model::*;
    let mut p: Vec<SweepParser> = vec![
        // --- denno-telemetry の共通規則 ---
        parser!("telemetry::parse_bool", parse_bool),
        parser!("telemetry::bool_or_false", |v| bool_or(v, false)),
        parser!("telemetry::bool_or_true", |v| bool_or(v, true)),
        parser!("telemetry::parse_usize", |v| parse_usize("T", v, 7)),
        parser!("telemetry::parse_u64", |v| parse_u64("T", v, 7)),
        parser!("telemetry::parse_f32", |v| parse_f32("T", v, 0.5)),
        parser!("telemetry::parse_f64", |v| parse_f64("T", v, 0.5)),
        parser!("telemetry::parse_num_opt_u64", |v| parse_num_opt::<u64>(
            "T", v
        )),
        // --- auto_config / kv / gpu_budget / mem_audit / prof / quant / sampler ---
        parser!("auto_config::is_unset", denno_engine::auto_config::is_unset),
        parser!(
            "auto_config::is_auto_sentinel",
            denno_engine::auto_config::is_auto_sentinel
        ),
        parser!("auto_config::auto_requested", |v| {
            denno_engine::auto_config::auto_requested(None, v)
        }),
        parser!(
            "auto_config::vram_total_override",
            denno_engine::auto_config::vram_total_override
        ),
        parser!(
            "kv_snapshot::dir_from_value",
            denno_engine::kv_snapshot::dir_from_value
        ),
        parser!(
            "kv_snapshot::quota_mb_from_value",
            denno_engine::kv_snapshot::quota_mb_from_value
        ),
        parser!(
            "gpu_budget::parse_weight_cap_mb",
            denno_engine::gpu_budget::parse_weight_cap_mb
        ),
        parser!(
            "mem_audit::parse_mem_invariant",
            denno_engine::mem_audit::parse_mem_invariant
        ),
        parser!("mem_audit::parse_fill_free", |v| {
            denno_engine::mem_audit::parse_fill_free(v, false)
        }),
        parser!("mem_audit::parse_card_budget", |v| {
            denno_engine::mem_audit::parse_card_budget(v, true)
        }),
        parser!(
            "prof::parse_sample_every",
            denno_engine::prof::parse_sample_every
        ),
        parser!(
            "quant::mmap_weights_from_value",
            denno_engine::quant::mmap_weights_from_value
        ),
        parser!(
            "quant::gguf_passthrough_from_value",
            denno_engine::quant::gguf_passthrough_from_value
        ),
        parser!(
            "quant::gguf_chunked_from_value",
            denno_engine::quant::gguf_chunked_from_value
        ),
        parser!(
            "quant::embed_ondemand_from_value",
            denno_engine::quant::embed_ondemand_from_value
        ),
        parser!(
            "sampler::argmax_fast_from_value",
            denno_engine::sampler::argmax_fast_from_value
        ),
        parser!(
            "ple::ram_from_value",
            denno_engine::ple::PleTable::ram_from_value
        ),
        // --- model 直下 ---
        parser!(
            "cache_policy::policy_from_value",
            cache_policy::policy_from_value
        ),
        parser!(
            "cache_policy::victim_sample_from_value",
            cache_policy::victim_sample_from_value
        ),
        parser!("dec_hit::from_value", dec_hit::from_value),
        parser!("dec_ud_sync::from_value", dec_ud_sync::from_value),
        parser!(
            "dec_ud_sync::ledger_from_value",
            dec_ud_sync::ledger_from_value
        ),
        parser!(
            "expert_batch::batch_from_value",
            expert_batch::batch_from_value
        ),
        parser!(
            "expert_batch::seg_layer_from_value",
            expert_batch::seg_layer_from_value
        ),
        parser!("expert_ram::mb_from_value", expert_ram::mb_from_value),
        parser!(
            "expert_ram::enabled_from_value",
            expert_ram::enabled_from_value
        ),
        parser!("expert_ram::budget_bytes", |v| {
            expert_ram::budget_bytes(v, Some(1 << 30), 1 << 20, 0)
        }),
        parser!(
            "expert_ram::margin_mb_from_value",
            expert_ram::margin_mb_from_value
        ),
        parser!("expert_ram::pin_from_value", expert_ram::pin_from_value),
        parser!("expert_ram::fill_from_value", expert_ram::fill_from_value),
        parser!("expert_slab::slab_from_value", |v| {
            expert_slab::slab_from_value(v, false)
        }),
        parser!(
            "expert_slab::chunk_mb_from_value",
            expert_slab::chunk_mb_from_value
        ),
        parser!(
            "expert_slab::slack_pct_from_value",
            expert_slab::slack_pct_from_value
        ),
        parser!("expert_vram::flag_on", expert_vram::flag_on),
        parser!(
            "expert_vram::vram_mb_from_value",
            expert_vram::vram_mb_from_value
        ),
        parser!(
            "expert_vram::min_hit_from_value",
            expert_vram::min_hit_from_value
        ),
        parser!(
            "expert_vram::gate_bypass_from_value",
            expert_vram::gate_bypass_from_value
        ),
        parser!("expert_vram::gate_bypass", |v| {
            expert_vram::gate_bypass(0.5, cache_policy::CachePolicy::Lru, v)
        }),
        parser!("h2d_ring::enabled_from_value", h2d_ring::enabled_from_value),
        parser!("h2d_ring::slots_from_value", h2d_ring::slots_from_value),
        parser!(
            "hyper::hc_norm_quad_from_value",
            hyper::hc_norm_quad_from_value
        ),
        parser!(
            "moe_expert::q4_det_from_value",
            moe_expert::q4_det_from_value
        ),
        parser!("mtp::parse", |v| { model_mtp_parse_is_ok(v) }),
        parser!(
            "pf_budget::memadapt_from_value",
            pf_budget::memadapt_from_value
        ),
        parser!("pf_budget::hyst_from_value", pf_budget::hyst_from_value),
        parser!(
            "pf_budget::anon_strict_from_value",
            pf_budget::anon_strict_from_value
        ),
        parser!("pf_m1::on_from_value", pf_m1::on_from_value),
        parser!("pf_m1::off_from_value", pf_m1::off_from_value),
        parser!(
            "pf_pool::pf_pool_min_tok_from_value",
            pf_pool::pf_pool_min_tok_from_value
        ),
        parser!("pf_pool::pf_pool_from_value", pf_pool::pf_pool_from_value),
        parser!(
            "pf_pool::pf_pool_mb_from_value",
            pf_pool::pf_pool_mb_from_value
        ),
        parser!(
            "pf_pool::lm_need_legacy_from_value",
            pf_pool::lm_need_legacy_from_value
        ),
        parser!(
            "pf_pool::pf_work_slim_from_value",
            pf_pool::pf_work_slim_from_value
        ),
        parser!(
            "pf_pool::pf_work_ledger_from_value",
            pf_pool::pf_work_ledger_from_value
        ),
        parser!(
            "pf_pool::pf_pool_big_from_value",
            pf_pool::pf_pool_big_from_value
        ),
        parser!(
            "pf_pool::pf_pool_big_mb_from_value",
            pf_pool::pf_pool_big_mb_from_value
        ),
        parser!(
            "pf_pool::pf_pool_big_free_from_value",
            pf_pool::pf_pool_big_free_from_value
        ),
        parser!(
            "pf_pool::pf_pool_big_free_mb_from_value",
            pf_pool::pf_pool_big_free_mb_from_value
        ),
        parser!(
            "pf_pool::big_chunk_from_value",
            pf_pool::big_chunk_from_value
        ),
        parser!(
            "pf_pool::pf_pool_reserve_mb_from_value",
            pf_pool::pf_pool_reserve_mb_from_value
        ),
        parser!(
            "pf_pool::pf_pool_reserve_cpu_mb_from_value",
            pf_pool::pf_pool_reserve_cpu_mb_from_value
        ),
        parser!("pop_init::enabled_from", pop_init::enabled_from),
        parser!("pop_init::save_from", pop_init::save_from),
        parser!("pop_init::fallback_from", pop_init::fallback_from),
        parser!("pop_init::resolve_path", |v| {
            pop_init::resolve_path(v, None, "models/m", 1 << 20)
        }),
        parser!("start_warm::enabled_from", start_warm::enabled_from),
        parser!("start_warm::fast_init_from", start_warm::fast_init_from),
        parser!("start_warm::secs_from", start_warm::secs_from),
        parser!("start_warm::threads_from", start_warm::threads_from),
        parser!("start_warm::bg_from", start_warm::bg_from),
        parser!("start_warm::bg_mb_from", start_warm::bg_mb_from),
        parser!("start_warm::bg_secs_from", start_warm::bg_secs_from),
        parser!("start_warm::bg_threads_from", start_warm::bg_threads_from),
        parser!(
            "seg_prof::seg_sum_pin_from_value",
            seg_prof::seg_sum_pin_from_value
        ),
        parser!(
            "seg_prof::seg_sum_async_from_value",
            seg_prof::seg_sum_async_from_value
        ),
        parser!(
            "seg_prof::seg_h2d_pin_from_value",
            seg_prof::seg_h2d_pin_from_value
        ),
    ];

    // --- model::exp_* ---
    p.push(parser!(
        "exp_iq::iq_gpu_from_value",
        exp_iq::iq_gpu_from_value
    ));
    p.push(parser!(
        "exp_iq::iq_v2_from_value",
        exp_iq::iq_v2_from_value
    ));
    p.push(parser!(
        "exp_iq::iq_v3_from_value",
        exp_iq::iq_v3_from_value
    ));
    p.push(parser!(
        "exp_iq::iq_lut_from_value",
        exp_iq::iq_lut_from_value
    ));
    p.push(parser!(
        "exp_iq::iq_ld2_from_value",
        exp_iq::iq_ld2_from_value
    ));
    p.push(parser!(
        "exp_iq::fuse_moe_from_value",
        exp_iq::fuse_moe_from_value
    ));
    p.push(parser!(
        "exp_iq::fuse_moe_mode_from_value",
        exp_iq::fuse_moe_mode_from_value
    ));
    p.push(parser!(
        "exp_iq::dec_d2h_stream_from_value",
        exp_iq::dec_d2h_stream_from_value
    ));
    p.push(parser!(
        "exp_iq::sum_zc_from_value",
        exp_iq::sum_zc_from_value
    ));
    p.push(parser!(
        "exp_iq::hostfast_from_value",
        exp_iq::hostfast_from_value
    ));
    p.push(parser!(
        "exp_iq::miss_spawn_from_value",
        exp_iq::miss_spawn_from_value
    ));
    p.push(parser!(
        "exp_iq::upload_from_value",
        exp_iq::upload_from_value
    ));
    p.push(parser!(
        "exp_markov::on_from_value",
        exp_markov::on_from_value
    ));
    p.push(parser!(
        "exp_miss_up::mode_from_value",
        exp_miss_up::mode_from_value
    ));
    p.push(parser!(
        "exp_miss_up::fast_from_value",
        exp_miss_up::fast_from_value
    ));
    p.push(parser!(
        "exp_page_hint::on_from_value",
        exp_page_hint::on_from_value
    ));
    p.push(parser!(
        "exp_page_hint::willneed_from_value",
        exp_page_hint::willneed_from_value
    ));
    p.push(parser!(
        "exp_page_hint::keep_tok_from_value",
        exp_page_hint::keep_tok_from_value
    ));
    p.push(parser!(
        "exp_page_hint::dec_tok_from_value",
        exp_page_hint::dec_tok_from_value
    ));
    p.push(parser!(
        "exp_page_hint::min_tok_from_value",
        exp_page_hint::min_tok_from_value
    ));
    p.push(parser!(
        "exp_page_hint::warm_mb_from_value",
        exp_page_hint::warm_mb_from_value
    ));
    p.push(parser!(
        "exp_prefetch::on_from_value",
        exp_prefetch::on_from_value
    ));
    p.push(parser!(
        "exp_prefetch::miss_read_from_value",
        exp_prefetch::miss_read_from_value
    ));
    p.push(parser!(
        "exp_stats::stats_file_from_value",
        exp_stats::stats_file_from_value
    ));
    p.push(parser!(
        "exp_stats::reserve_mb_from_value",
        exp_stats::reserve_mb_from_value
    ));
    p.push(parser!(
        "exp_stats::warm_experts_from_value",
        exp_stats::warm_experts_from_value
    ));
    p.push(parser!(
        "exp_stats::warm_mb_from_value",
        exp_stats::warm_mb_from_value
    ));
    p.push(parser!("exp_stats::gate", |v| exp_stats::gate(true, v)));
    p.push(parser!(
        "exp_up_worker::on_from_value",
        exp_up_worker::on_from_value
    ));
    p.push(parser!(
        "exp_up_worker::max_from_value",
        exp_up_worker::max_from_value
    ));
    p.push(parser!(
        "exp_up_worker::stream_from_value",
        exp_up_worker::stream_from_value
    ));
    p.push(parser!(
        "exp_up_worker::fill_from_value",
        exp_up_worker::fill_from_value
    ));
    p.push(parser!(
        "exp_up_worker::fill_mult_from_value",
        exp_up_worker::fill_mult_from_value
    ));

    // --- exp_pf (bool) ---
    macro_rules! pf_bool {
        ($($f:ident),* $(,)?) => {{
            $( p.push(parser!(concat!("exp_pf::", stringify!($f)), exp_pf::$f)); )*
        }};
    }
    pf_bool!(
        chunk_balance_from_value,
        chunk_balance_long_from_value,
        chunk_auto_from_value,
        dec_reseed_from_value,
        up_decouple_from_value,
        up_gpuwait_from_value,
        stream_nosync_from_value,
        stage_nosync_from_value,
        attn_nosync_from_value,
        mix_gamma_cache_from_value,
        gdn_wb_direct_from_value,
        gdn_wb_last_from_value,
        gdn_wb_async_from_value,
        pin_grow_from_value,
        tc_exp_from_value,
        tc8_fuse_from_value,
        tc_exp_k_from_value,
        pool_k_plan_from_value,
        onepass_from_value,
        lm_reserve_from_value,
        lm_layer_from_value,
        pread_from_value,
        pread_pool_per_up_from_value,
        stream_pread_from_value,
        ple_pipe_from_value,
        embed_ovl_from_value,
        ple_ljoin_from_value,
        nc_first_from_value,
        nc_from_value,
        odirect_from_value,
        odb_from_value,
        range_ledger_from_value,
        pread_merge_from_value,
        pin_file_order_from_value,
        disk_probe_from_value,
        dma_probe_from_value,
        pf_restore_mt_from_value,
        pf_restore_nosync_from_value,
        pf_res_pin_from_value,
        pf_res_mt_from_value,
        pf_res_xprof_from_value,
        layer_pre_from_value,
        early_route_from_value,
        er_early_exit_from_value,
        er_small_from_value,
        er_page_hit_from_value,
    );
    // --- exp_pf (数値 / mode) ---
    p.push(parser!(
        "exp_pf::dec_reseed_tok_from_value",
        exp_pf::dec_reseed_tok_from_value
    ));
    p.push(parser!(
        "exp_pf::chunk_override_from_value",
        exp_pf::chunk_override_from_value
    ));
    p.push(parser!(
        "exp_pf::stream_lookahead_pread_from_value",
        exp_pf::stream_lookahead_pread_from_value
    ));
    p.push(parser!(
        "exp_pf::stream_lookahead_from_value",
        exp_pf::stream_lookahead_from_value
    ));
    p.push(parser!(
        "exp_pf::up_workers_from_value",
        exp_pf::up_workers_from_value
    ));
    p.push(parser!(
        "exp_pf::stream_first_group_from_value",
        exp_pf::stream_first_group_from_value
    ));
    p.push(parser!(
        "exp_pf::stream_split_from_value",
        exp_pf::stream_split_from_value
    ));
    p.push(parser!(
        "exp_pf::k_min_rows_from_value",
        exp_pf::k_min_rows_from_value
    ));
    p.push(parser!(
        "exp_pf::iq_min_rows_from_value",
        exp_pf::iq_min_rows_from_value
    ));
    p.push(parser!(
        "exp_pf::stage_wait_ms_from_value",
        exp_pf::stage_wait_ms_from_value
    ));
    p.push(parser!(
        "exp_pf::stream_src_from_value",
        exp_pf::stream_src_from_value
    ));
    p.push(parser!(
        "exp_pf::lm_tile_from_value",
        exp_pf::lm_tile_from_value
    ));
    p.push(parser!(
        "exp_pf::ra_groups_from_value",
        exp_pf::ra_groups_from_value
    ));
    p.push(parser!(
        "exp_pf::pread_kb_from_value",
        exp_pf::pread_kb_from_value
    ));
    p.push(parser!(
        "exp_pf::up_split_kb_from_value",
        exp_pf::up_split_kb_from_value
    ));
    p.push(parser!(
        "exp_pf::split_wide_kb_from_value",
        exp_pf::split_wide_kb_from_value
    ));
    p.push(parser!(
        "exp_pf::pread_threads_from_value",
        exp_pf::pread_threads_from_value
    ));
    p.push(parser!(
        "exp_pf::ple_threads_from_value",
        exp_pf::ple_threads_from_value
    ));
    p.push(parser!(
        "exp_pf::embed_par_from_value",
        exp_pf::embed_par_from_value
    ));
    p.push(parser!(
        "exp_pf::early_route_mode_from_value",
        exp_pf::early_route_mode_from_value
    ));
    p.push(parser!(
        "exp_pf::early_route_mb_from_value",
        exp_pf::early_route_mb_from_value
    ));
    p.push(parser!(
        "exp_pf::early_route_kb_from_value",
        exp_pf::early_route_kb_from_value
    ));
    p.push(parser!(
        "exp_pf::er_kb_wide_from_value",
        exp_pf::er_kb_wide_from_value
    ));
    p.push(parser!(
        "exp_pf::rc_cache_mb_from_value",
        exp_pf::rc_cache_mb_from_value
    ));
    p.push(parser!(
        "exp_pf::rc_threads_from_value",
        exp_pf::rc_threads_from_value
    ));
    p.push(parser!(
        "exp_pf::pf_restore_threads_from_value",
        exp_pf::pf_restore_threads_from_value
    ));
    // 追加引数を持つものは固定引数で包む。
    p.push(parser!("exp_pf::pf_from_value", |v| exp_pf::pf_from_value(
        true, v
    )));
    p.push(parser!("exp_pf::k_from_value", |v| exp_pf::k_from_value(
        true, v
    )));
    p.push(parser!("exp_pf::stream_from_value", |v| {
        exp_pf::stream_from_value(true, v)
    }));
    p.push(parser!("exp_pf::stream_ut_from_value", |v| {
        exp_pf::stream_ut_from_value(true, v)
    }));
    p.push(parser!("exp_pf::stream_wc_from_value", |v| {
        exp_pf::stream_wc_from_value(true, v)
    }));
    p.push(parser!("exp_pf::stream_wc_for_from", |v| {
        exp_pf::stream_wc_for_from(v, true, true)
    }));

    // --- qwen4exp ---
    p.push(parser!(
        "qwen4exp::mt_exp::dec_mt_exp_from_value",
        qwen4exp::mt_exp::dec_mt_exp_from_value
    ));
    p.push(parser!(
        "qwen4exp::roofline::from_value",
        qwen4exp::roofline::from_value
    ));
    p.push(parser!(
        "qwen4exp_attn::pf_kv_noresize_from_value",
        qwen4exp_attn::pf_kv_noresize_from_value
    ));
    p.push(parser!(
        "qwen4exp_attn::pf_kv_push_par_from_value",
        qwen4exp_attn::pf_kv_push_par_from_value
    ));
    p.push(parser!(
        "qwen4exp_attn::pf_kv_reserve_from_value",
        qwen4exp_attn::pf_kv_reserve_from_value
    ));
    p.push(parser!(
        "qwen4exp_attn::pf_kv_hpage_from_value",
        qwen4exp_attn::pf_kv_hpage_from_value
    ));

    // --- denno-server の純関数パーサ (dev-dependency 経由でリンク) ---
    p.push(parser!(
        "server::parse_cors_origin",
        denno_server::parse_cors_origin
    ));
    p.push(parser!("server::resolve_cors_origin", |v| {
        denno_server::resolve_cors_origin(v)
    }));
    p.push(parser!("server::resolve_api_keys", |v| {
        denno_server::resolve_api_keys(&[v])
    }));
    p.push(parser!("server::resolve_drain_timeout_secs", |v| {
        denno_server::resolve_drain_timeout(v, None)
    }));
    p.push(parser!("server::resolve_drain_timeout_ms", |v| {
        denno_server::resolve_drain_timeout(None, v)
    }));
    p.push(parser!("server::ratelimit_parse_rpm", |v| {
        denno_server::ratelimit::RateLimitConfig::parse(v, None)
    }));
    p.push(parser!("server::ratelimit_parse_burst", |v| {
        denno_server::ratelimit::RateLimitConfig::parse(None, v)
    }));
    p.push(parser!(
        "server::summarize_auth",
        denno_server::startup::summarize_auth
    ));

    p
}

/// `Mtp::parse` は `Result` を返す (panic しない)。ここでは「Err でも良いので
/// 呼べた」ことだけを見る。
fn model_mtp_parse_is_ok(v: Option<&str>) -> bool {
    denno_engine::model::mtp::KvPolicy::parse(v, None, 1024).is_ok()
}

#[test]
fn every_public_env_parser_is_total_and_bounded() {
    let inputs = adversarial();
    let parsers = sweep_parsers();
    // 取りこぼし検出: 少なくとも 200 本を登録している。
    assert!(
        parsers.len() >= 200,
        "登録パーサが少なすぎる: {}",
        parsers.len()
    );
    for (name, f) in &parsers {
        for input in &inputs {
            let _ = call_bounded(name, input.as_deref(), || f(input.as_deref()));
        }
    }
}

// ---------------------------------------------------------------------------
// 2) 真偽ゲート: 未設定・空・空白・解析不能は既定、on/off 表記は厳密
// ---------------------------------------------------------------------------

type BoolGate = (&'static str, fn(Option<&str>) -> bool);

fn bool_gates() -> Vec<BoolGate> {
    use denno_engine::model::*;
    macro_rules! bg {
        ($name:literal, $f:expr) => {
            ($name, $f as fn(Option<&str>) -> bool)
        };
    }
    let mut v: Vec<BoolGate> = vec![
        bg!("dec_hit::from_value", dec_hit::from_value),
        bg!("dec_ud_sync::from_value", dec_ud_sync::from_value),
        bg!(
            "dec_ud_sync::ledger_from_value",
            dec_ud_sync::ledger_from_value
        ),
        bg!(
            "expert_batch::batch_from_value",
            expert_batch::batch_from_value
        ),
        bg!(
            "expert_batch::seg_layer_from_value",
            expert_batch::seg_layer_from_value
        ),
        bg!("expert_ram::pin_from_value", expert_ram::pin_from_value),
        bg!("expert_ram::fill_from_value", expert_ram::fill_from_value),
        bg!("expert_vram::flag_on", expert_vram::flag_on),
        bg!(
            "expert_vram::gate_bypass_from_value",
            expert_vram::gate_bypass_from_value
        ),
        bg!("h2d_ring::enabled_from_value", h2d_ring::enabled_from_value),
        bg!(
            "hyper::hc_norm_quad_from_value",
            hyper::hc_norm_quad_from_value
        ),
        bg!(
            "moe_expert::q4_det_from_value",
            moe_expert::q4_det_from_value
        ),
        bg!(
            "pf_budget::memadapt_from_value",
            pf_budget::memadapt_from_value
        ),
        bg!("pf_budget::hyst_from_value", pf_budget::hyst_from_value),
        bg!(
            "pf_budget::anon_strict_from_value",
            pf_budget::anon_strict_from_value
        ),
        bg!("pf_m1::on_from_value", pf_m1::on_from_value),
        bg!("pf_pool::pf_pool_from_value", pf_pool::pf_pool_from_value),
        bg!(
            "pf_pool::lm_need_legacy_from_value",
            pf_pool::lm_need_legacy_from_value
        ),
        bg!(
            "pf_pool::pf_work_slim_from_value",
            pf_pool::pf_work_slim_from_value
        ),
        bg!(
            "pf_pool::pf_work_ledger_from_value",
            pf_pool::pf_work_ledger_from_value
        ),
        bg!(
            "pf_pool::pf_pool_big_from_value",
            pf_pool::pf_pool_big_from_value
        ),
        bg!(
            "pf_pool::pf_pool_big_free_from_value",
            pf_pool::pf_pool_big_free_from_value
        ),
        bg!("pop_init::enabled_from", pop_init::enabled_from),
        bg!("pop_init::save_from", pop_init::save_from),
        bg!("pop_init::fallback_from", pop_init::fallback_from),
        bg!("start_warm::enabled_from", start_warm::enabled_from),
        bg!("start_warm::fast_init_from", start_warm::fast_init_from),
        bg!("start_warm::bg_from", start_warm::bg_from),
        bg!(
            "seg_prof::seg_sum_pin_from_value",
            seg_prof::seg_sum_pin_from_value
        ),
        bg!(
            "seg_prof::seg_sum_async_from_value",
            seg_prof::seg_sum_async_from_value
        ),
        bg!(
            "seg_prof::seg_h2d_pin_from_value",
            seg_prof::seg_h2d_pin_from_value
        ),
        bg!(
            "ple::ram_from_value",
            denno_engine::ple::PleTable::ram_from_value
        ),
        bg!(
            "quant::mmap_weights_from_value",
            denno_engine::quant::mmap_weights_from_value
        ),
        bg!(
            "quant::gguf_passthrough_from_value",
            denno_engine::quant::gguf_passthrough_from_value
        ),
        bg!(
            "quant::gguf_chunked_from_value",
            denno_engine::quant::gguf_chunked_from_value
        ),
        bg!(
            "quant::embed_ondemand_from_value",
            denno_engine::quant::embed_ondemand_from_value
        ),
        bg!(
            "sampler::argmax_fast_from_value",
            denno_engine::sampler::argmax_fast_from_value
        ),
        bg!(
            "mem_audit::parse_mem_invariant",
            denno_engine::mem_audit::parse_mem_invariant
        ),
        bg!("mem_audit::parse_fill_free", |v| {
            denno_engine::mem_audit::parse_fill_free(v, true)
        }),
        bg!("mem_audit::parse_card_budget", |v| {
            denno_engine::mem_audit::parse_card_budget(v, true)
        }),
        bg!("expert_slab::slab_from_value", |v| {
            expert_slab::slab_from_value(v, true)
        }),
    ];
    v.extend([
        bg!("exp_iq::iq_gpu_from_value", exp_iq::iq_gpu_from_value),
        bg!("exp_iq::iq_v2_from_value", exp_iq::iq_v2_from_value),
        bg!("exp_iq::iq_v3_from_value", exp_iq::iq_v3_from_value),
        bg!("exp_iq::iq_lut_from_value", exp_iq::iq_lut_from_value),
        bg!("exp_iq::iq_ld2_from_value", exp_iq::iq_ld2_from_value),
        bg!("exp_iq::fuse_moe_from_value", exp_iq::fuse_moe_from_value),
        bg!(
            "exp_iq::dec_d2h_stream_from_value",
            exp_iq::dec_d2h_stream_from_value
        ),
        bg!("exp_iq::sum_zc_from_value", exp_iq::sum_zc_from_value),
        bg!("exp_iq::hostfast_from_value", exp_iq::hostfast_from_value),
        bg!(
            "exp_iq::miss_spawn_from_value",
            exp_iq::miss_spawn_from_value
        ),
        bg!("exp_markov::on_from_value", exp_markov::on_from_value),
        bg!("exp_miss_up::fast_from_value", exp_miss_up::fast_from_value),
        bg!("exp_page_hint::on_from_value", exp_page_hint::on_from_value),
        bg!(
            "exp_page_hint::willneed_from_value",
            exp_page_hint::willneed_from_value
        ),
        bg!("exp_prefetch::on_from_value", exp_prefetch::on_from_value),
        bg!(
            "exp_prefetch::miss_read_from_value",
            exp_prefetch::miss_read_from_value
        ),
        bg!("exp_up_worker::on_from_value", exp_up_worker::on_from_value),
        bg!(
            "exp_up_worker::stream_from_value",
            exp_up_worker::stream_from_value
        ),
        bg!(
            "exp_up_worker::fill_from_value",
            exp_up_worker::fill_from_value
        ),
        bg!(
            "qwen4exp::mt_exp::dec_mt_exp_from_value",
            qwen4exp::mt_exp::dec_mt_exp_from_value
        ),
        bg!(
            "qwen4exp::roofline::from_value",
            qwen4exp::roofline::from_value
        ),
        bg!(
            "qwen4exp_attn::pf_kv_noresize_from_value",
            qwen4exp_attn::pf_kv_noresize_from_value
        ),
        bg!(
            "qwen4exp_attn::pf_kv_push_par_from_value",
            qwen4exp_attn::pf_kv_push_par_from_value
        ),
        bg!(
            "qwen4exp_attn::pf_kv_reserve_from_value",
            qwen4exp_attn::pf_kv_reserve_from_value
        ),
        bg!(
            "qwen4exp_attn::pf_kv_hpage_from_value",
            qwen4exp_attn::pf_kv_hpage_from_value
        ),
    ]);
    // exp_pf の真偽ゲート。
    v.extend([
        bg!(
            "exp_pf::chunk_balance_from_value",
            exp_pf::chunk_balance_from_value
        ),
        bg!(
            "exp_pf::chunk_balance_long_from_value",
            exp_pf::chunk_balance_long_from_value
        ),
        bg!(
            "exp_pf::chunk_auto_from_value",
            exp_pf::chunk_auto_from_value
        ),
        bg!(
            "exp_pf::dec_reseed_from_value",
            exp_pf::dec_reseed_from_value
        ),
        bg!(
            "exp_pf::up_decouple_from_value",
            exp_pf::up_decouple_from_value
        ),
        bg!(
            "exp_pf::up_gpuwait_from_value",
            exp_pf::up_gpuwait_from_value
        ),
        bg!(
            "exp_pf::stream_nosync_from_value",
            exp_pf::stream_nosync_from_value
        ),
        bg!(
            "exp_pf::stage_nosync_from_value",
            exp_pf::stage_nosync_from_value
        ),
        bg!(
            "exp_pf::attn_nosync_from_value",
            exp_pf::attn_nosync_from_value
        ),
        bg!(
            "exp_pf::mix_gamma_cache_from_value",
            exp_pf::mix_gamma_cache_from_value
        ),
        bg!(
            "exp_pf::gdn_wb_direct_from_value",
            exp_pf::gdn_wb_direct_from_value
        ),
        bg!(
            "exp_pf::gdn_wb_last_from_value",
            exp_pf::gdn_wb_last_from_value
        ),
        bg!(
            "exp_pf::gdn_wb_async_from_value",
            exp_pf::gdn_wb_async_from_value
        ),
        bg!("exp_pf::pin_grow_from_value", exp_pf::pin_grow_from_value),
        bg!("exp_pf::tc_exp_from_value", exp_pf::tc_exp_from_value),
        bg!("exp_pf::tc8_fuse_from_value", exp_pf::tc8_fuse_from_value),
        bg!("exp_pf::tc_exp_k_from_value", exp_pf::tc_exp_k_from_value),
        bg!(
            "exp_pf::pool_k_plan_from_value",
            exp_pf::pool_k_plan_from_value
        ),
        bg!("exp_pf::onepass_from_value", exp_pf::onepass_from_value),
        bg!(
            "exp_pf::lm_reserve_from_value",
            exp_pf::lm_reserve_from_value
        ),
        bg!("exp_pf::lm_layer_from_value", exp_pf::lm_layer_from_value),
        bg!("exp_pf::pread_from_value", exp_pf::pread_from_value),
        bg!(
            "exp_pf::pread_pool_per_up_from_value",
            exp_pf::pread_pool_per_up_from_value
        ),
        bg!(
            "exp_pf::stream_pread_from_value",
            exp_pf::stream_pread_from_value
        ),
        bg!("exp_pf::embed_ovl_from_value", exp_pf::embed_ovl_from_value),
        bg!("exp_pf::ple_ljoin_from_value", exp_pf::ple_ljoin_from_value),
        bg!("exp_pf::nc_first_from_value", exp_pf::nc_first_from_value),
        bg!("exp_pf::nc_from_value", exp_pf::nc_from_value),
        bg!("exp_pf::odirect_from_value", exp_pf::odirect_from_value),
        bg!("exp_pf::odb_from_value", exp_pf::odb_from_value),
        bg!(
            "exp_pf::range_ledger_from_value",
            exp_pf::range_ledger_from_value
        ),
        bg!(
            "exp_pf::pread_merge_from_value",
            exp_pf::pread_merge_from_value
        ),
        bg!(
            "exp_pf::pin_file_order_from_value",
            exp_pf::pin_file_order_from_value
        ),
        bg!(
            "exp_pf::disk_probe_from_value",
            exp_pf::disk_probe_from_value
        ),
        bg!("exp_pf::dma_probe_from_value", exp_pf::dma_probe_from_value),
        bg!(
            "exp_pf::pf_restore_mt_from_value",
            exp_pf::pf_restore_mt_from_value
        ),
        bg!(
            "exp_pf::pf_restore_nosync_from_value",
            exp_pf::pf_restore_nosync_from_value
        ),
        bg!(
            "exp_pf::pf_res_pin_from_value",
            exp_pf::pf_res_pin_from_value
        ),
        bg!("exp_pf::pf_res_mt_from_value", exp_pf::pf_res_mt_from_value),
        bg!(
            "exp_pf::pf_res_xprof_from_value",
            exp_pf::pf_res_xprof_from_value
        ),
        bg!("exp_pf::layer_pre_from_value", exp_pf::layer_pre_from_value),
        bg!(
            "exp_pf::early_route_from_value",
            exp_pf::early_route_from_value
        ),
        bg!(
            "exp_pf::er_early_exit_from_value",
            exp_pf::er_early_exit_from_value
        ),
        bg!("exp_pf::er_small_from_value", exp_pf::er_small_from_value),
        bg!(
            "exp_pf::er_page_hit_from_value",
            exp_pf::er_page_hit_from_value
        ),
        bg!("exp_pf::pf_from_value", |v| exp_pf::pf_from_value(true, v)),
        bg!("exp_pf::k_from_value", |v| exp_pf::k_from_value(true, v)),
        bg!("exp_pf::stream_from_value", |v| exp_pf::stream_from_value(
            true, v
        )),
        bg!("exp_pf::stream_ut_from_value", |v| {
            exp_pf::stream_ut_from_value(true, v)
        }),
        bg!("exp_pf::stream_wc_from_value", |v| {
            exp_pf::stream_wc_from_value(true, v)
        }),
        bg!(
            "exp_pf::stream_wc_for_from",
            |v| exp_pf::stream_wc_for_from(v, true, true)
        ),
    ]);
    v
}

#[test]
fn bool_gates_share_one_rule() {
    let gates = bool_gates();
    assert!(
        gates.len() >= 100,
        "真偽ゲートが少なすぎる: {}",
        gates.len()
    );
    for (name, f) in &gates {
        let default = call_bounded(name, None, || f(None));
        // 空・空白は「未設定」と同じ。
        assert_eq!(f(Some("")), default, "{name}: 空文字が既定でない");
        assert_eq!(f(Some("  \t\n")), default, "{name}: 空白のみが既定でない");
        // on / off 表記は既定に関係なく厳密。
        for v in ON_SPELLINGS {
            assert!(
                call_bounded(name, Some(v), || f(Some(v))),
                "{name}: {v:?} が on でない"
            );
        }
        for v in OFF_SPELLINGS {
            assert!(
                !call_bounded(name, Some(v), || f(Some(v))),
                "{name}: {v:?} が off でない"
            );
        }
        // 解析不能値は既定へ。
        for v in GARBAGE {
            assert_eq!(
                call_bounded(name, Some(v), || f(Some(v))),
                default,
                "{name}: 解析不能 {v:?} が既定でない"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3) 数値ゲート: 未設定・空・空白・解析不能は既定、有効値はその値
// ---------------------------------------------------------------------------

type UsizeGate = (&'static str, fn(Option<&str>) -> usize);
type U64Gate = (&'static str, fn(Option<&str>) -> u64);
type F32Gate = (&'static str, fn(Option<&str>) -> f32);
type F64Gate = (&'static str, fn(Option<&str>) -> f64);
type U8Gate = (&'static str, fn(Option<&str>) -> u8);

fn usize_gates() -> Vec<UsizeGate> {
    use denno_engine::model::*;
    vec![
        (
            "cache_policy::victim_sample_from_value",
            cache_policy::victim_sample_from_value,
        ),
        ("exp_iq::upload_from_value", exp_iq::upload_from_value),
        (
            "exp_page_hint::keep_tok_from_value",
            exp_page_hint::keep_tok_from_value,
        ),
        (
            "exp_page_hint::dec_tok_from_value",
            exp_page_hint::dec_tok_from_value,
        ),
        (
            "exp_page_hint::min_tok_from_value",
            exp_page_hint::min_tok_from_value,
        ),
        (
            "exp_pf::dec_reseed_tok_from_value",
            exp_pf::dec_reseed_tok_from_value,
        ),
        (
            "exp_pf::stream_lookahead_pread_from_value",
            exp_pf::stream_lookahead_pread_from_value,
        ),
        (
            "exp_pf::stream_lookahead_from_value",
            exp_pf::stream_lookahead_from_value,
        ),
        (
            "exp_pf::up_workers_from_value",
            exp_pf::up_workers_from_value,
        ),
        (
            "exp_pf::stream_first_group_from_value",
            exp_pf::stream_first_group_from_value,
        ),
        (
            "exp_pf::stream_split_from_value",
            exp_pf::stream_split_from_value,
        ),
        (
            "exp_pf::k_min_rows_from_value",
            exp_pf::k_min_rows_from_value,
        ),
        (
            "exp_pf::iq_min_rows_from_value",
            exp_pf::iq_min_rows_from_value,
        ),
        (
            "exp_pf::stage_wait_ms_from_value",
            exp_pf::stage_wait_ms_from_value,
        ),
        ("exp_pf::ra_groups_from_value", exp_pf::ra_groups_from_value),
        ("exp_pf::pread_kb_from_value", exp_pf::pread_kb_from_value),
        (
            "exp_pf::up_split_kb_from_value",
            exp_pf::up_split_kb_from_value,
        ),
        (
            "exp_pf::split_wide_kb_from_value",
            exp_pf::split_wide_kb_from_value,
        ),
        (
            "exp_pf::pread_threads_from_value",
            exp_pf::pread_threads_from_value,
        ),
        (
            "exp_pf::ple_threads_from_value",
            exp_pf::ple_threads_from_value,
        ),
        ("exp_pf::embed_par_from_value", exp_pf::embed_par_from_value),
        (
            "exp_pf::early_route_mb_from_value",
            exp_pf::early_route_mb_from_value,
        ),
        (
            "exp_pf::early_route_kb_from_value",
            exp_pf::early_route_kb_from_value,
        ),
        (
            "exp_pf::er_kb_wide_from_value",
            exp_pf::er_kb_wide_from_value,
        ),
        (
            "exp_pf::rc_cache_mb_from_value",
            exp_pf::rc_cache_mb_from_value,
        ),
        (
            "exp_pf::rc_threads_from_value",
            exp_pf::rc_threads_from_value,
        ),
        (
            "exp_pf::pf_restore_threads_from_value",
            exp_pf::pf_restore_threads_from_value,
        ),
        (
            "exp_stats::reserve_mb_from_value",
            exp_stats::reserve_mb_from_value,
        ),
        (
            "exp_up_worker::fill_mult_from_value",
            exp_up_worker::fill_mult_from_value,
        ),
        (
            "expert_slab::chunk_mb_from_value",
            expert_slab::chunk_mb_from_value,
        ),
        (
            "expert_slab::slack_pct_from_value",
            expert_slab::slack_pct_from_value,
        ),
        (
            "expert_vram::vram_mb_from_value",
            expert_vram::vram_mb_from_value,
        ),
        ("h2d_ring::slots_from_value", h2d_ring::slots_from_value),
        (
            "pf_pool::pf_pool_min_tok_from_value",
            pf_pool::pf_pool_min_tok_from_value,
        ),
        (
            "pf_pool::pf_pool_mb_from_value",
            pf_pool::pf_pool_mb_from_value,
        ),
        (
            "pf_pool::pf_pool_big_mb_from_value",
            pf_pool::pf_pool_big_mb_from_value,
        ),
        (
            "pf_pool::pf_pool_big_free_mb_from_value",
            pf_pool::pf_pool_big_free_mb_from_value,
        ),
        (
            "pf_pool::big_chunk_from_value",
            pf_pool::big_chunk_from_value,
        ),
        (
            "pf_pool::pf_pool_reserve_mb_from_value",
            pf_pool::pf_pool_reserve_mb_from_value,
        ),
        (
            "pf_pool::pf_pool_reserve_cpu_mb_from_value",
            pf_pool::pf_pool_reserve_cpu_mb_from_value,
        ),
        ("start_warm::threads_from", start_warm::threads_from),
        ("start_warm::bg_mb_from", start_warm::bg_mb_from),
        ("start_warm::bg_threads_from", start_warm::bg_threads_from),
    ]
}

fn u64_gates() -> Vec<U64Gate> {
    use denno_engine::model::*;
    vec![
        (
            "gpu_budget::parse_weight_cap_mb",
            denno_engine::gpu_budget::parse_weight_cap_mb,
        ),
        (
            "kv_snapshot::quota_mb_from_value",
            denno_engine::kv_snapshot::quota_mb_from_value,
        ),
        (
            "exp_page_hint::warm_mb_from_value",
            exp_page_hint::warm_mb_from_value,
        ),
        (
            "expert_ram::margin_mb_from_value",
            expert_ram::margin_mb_from_value,
        ),
        (
            "prof::parse_sample_every",
            denno_engine::prof::parse_sample_every,
        ),
    ]
}

fn f32_gates() -> Vec<F32Gate> {
    vec![(
        "expert_vram::min_hit_from_value",
        denno_engine::model::expert_vram::min_hit_from_value,
    )]
}

fn f64_gates() -> Vec<F64Gate> {
    vec![
        (
            "start_warm::secs_from",
            denno_engine::model::start_warm::secs_from,
        ),
        (
            "start_warm::bg_secs_from",
            denno_engine::model::start_warm::bg_secs_from,
        ),
    ]
}

fn u8_gates() -> Vec<U8Gate> {
    use denno_engine::model::*;
    vec![
        (
            "exp_iq::fuse_moe_mode_from_value",
            exp_iq::fuse_moe_mode_from_value,
        ),
        ("exp_miss_up::mode_from_value", exp_miss_up::mode_from_value),
        (
            "exp_pf::stream_src_from_value",
            exp_pf::stream_src_from_value,
        ),
        (
            "exp_pf::early_route_mode_from_value",
            exp_pf::early_route_mode_from_value,
        ),
    ]
}

/// 未設定・空・空白が同じ既定になり、解析不能値もその既定に落ちることを確かめる。
fn check_numeric_fallback<T: PartialEq + std::fmt::Debug + Copy>(
    name: &str,
    f: fn(Option<&str>) -> T,
) -> T {
    let default = call_bounded(name, None, || f(None));
    assert_eq!(f(Some("")), default, "{name}: 空文字が既定でない");
    assert_eq!(f(Some("  \t\n")), default, "{name}: 空白のみが既定でない");
    for v in GARBAGE {
        assert_eq!(
            call_bounded(name, Some(v), || f(Some(v))),
            default,
            "{name}: 解析不能 {v:?} が既定でない"
        );
    }
    default
}

/// 浮動小数ゲート版。`-1` は clamp される有効値なので解析不能リストから外す。
fn check_float_fallback<T: PartialEq + std::fmt::Debug + Copy>(
    name: &str,
    f: fn(Option<&str>) -> T,
) -> T {
    let default = call_bounded(name, None, || f(None));
    assert_eq!(f(Some("")), default, "{name}: 空文字が既定でない");
    assert_eq!(f(Some("  \t\n")), default, "{name}: 空白のみが既定でない");
    for v in FLOAT_GARBAGE {
        assert_eq!(
            call_bounded(name, Some(v), || f(Some(v))),
            default,
            "{name}: 解析不能 {v:?} が既定でない"
        );
    }
    default
}

/// `DENNO_PF_PLE_PIPE` は「明示的な真値だけ on」を仕様として持つ
/// (未設定・空は既定 on、解析不能は off)。このゲートだけは既定と解析不能が
/// 一致しないので、仕様どおりであることを別に固定する。
#[test]
fn ple_pipe_gate_is_explicit_true_only() {
    use denno_engine::model::exp_pf::{ple_pipe_from_value, DEFAULT_PLE_PIPE};
    assert!(DEFAULT_PLE_PIPE);
    assert_eq!(ple_pipe_from_value(None), DEFAULT_PLE_PIPE);
    assert_eq!(ple_pipe_from_value(Some("")), DEFAULT_PLE_PIPE);
    assert_eq!(ple_pipe_from_value(Some("  ")), DEFAULT_PLE_PIPE);
    for v in ON_SPELLINGS {
        assert!(ple_pipe_from_value(Some(v)), "{v:?}");
    }
    for v in OFF_SPELLINGS {
        assert!(!ple_pipe_from_value(Some(v)), "{v:?}");
    }
    for v in GARBAGE {
        assert!(!ple_pipe_from_value(Some(v)), "解析不能 {v:?} は off");
    }
}

#[test]
fn numeric_gates_fall_back_to_default() {
    for (name, f) in &usize_gates() {
        check_numeric_fallback(name, *f);
    }
    for (name, f) in &u64_gates() {
        check_numeric_fallback(name, *f);
    }
    for (name, f) in &f32_gates() {
        check_float_fallback(name, *f);
    }
    for (name, f) in &f64_gates() {
        check_float_fallback(name, *f);
    }
    // u8 は「モード値」なので 2 が有効な場合がある。既定へのフォールバックだけを見る。
    for (name, f) in &u8_gates() {
        check_numeric_fallback(name, *f);
    }
}

#[test]
fn numeric_gates_accept_valid_values() {
    // 代表的な数値ゲートは有効値をそのまま読む (clamp の無いものだけ)。
    assert_eq!(parse_usize("T", Some("42"), 7), 42);
    assert_eq!(parse_u64("T", Some("42"), 7), 42);
    assert_eq!(parse_f32("T", Some("0.25"), 9.0), 0.25);
    assert_eq!(parse_f64("T", Some("2.5"), 9.0), 2.5);
    assert_eq!(
        denno_engine::kv_snapshot::quota_mb_from_value(Some("42")),
        42
    );
    assert_eq!(
        denno_engine::model::expert_vram::vram_mb_from_value(Some("42")),
        42
    );
    assert_eq!(
        denno_engine::model::exp_page_hint::keep_tok_from_value(Some("42")),
        42
    );
    assert_eq!(
        denno_engine::model::exp_pf::early_route_kb_from_value(Some("42")),
        42
    );
}

// ---------------------------------------------------------------------------
// 4) 共通規則 (denno_telemetry::env_parse) の厳密な真理値表
// ---------------------------------------------------------------------------

#[test]
fn telemetry_primitives_are_exact() {
    // 空・空白・未設定は None。
    for v in [None, Some(""), Some(" "), Some("\t\n")] {
        assert_eq!(parse_bool(v), None, "{v:?}");
        assert_eq!(parse_num_opt::<u64>("T", v), None, "{v:?}");
    }
    // on / off。
    for v in ON_SPELLINGS {
        assert_eq!(parse_bool(Some(v)), Some(true), "{v:?}");
    }
    for v in OFF_SPELLINGS {
        assert_eq!(parse_bool(Some(v)), Some(false), "{v:?}");
    }
    // 解析不能は None。
    for v in GARBAGE {
        assert_eq!(parse_bool(Some(v)), None, "{v:?}");
    }
    // 数値の既定。
    assert_eq!(parse_usize("T", Some("-1"), 3), 3);
    assert_eq!(
        parse_usize("T", Some("999999999999999999999999999999"), 3),
        3
    );
    assert_eq!(parse_u64("T", Some("-999999999999999999999"), 5), 5);
    assert_eq!(parse_u64("T", Some("1.5"), 5), 5);
    assert_eq!(parse_f32("T", Some("NaN"), 0.5), 0.5);
    assert_eq!(parse_f32("T", Some("inf"), 0.5), 0.5);
    assert_eq!(parse_f64("T", Some("-inf"), 0.5), 0.5);
    // 4 KiB / マルチバイトでも panic しない。
    let long = "9".repeat(4096);
    let _ = parse_usize("T", Some(&long), 3);
    let _ = parse_bool(Some("日本語"));
    // NUL 付き。
    assert_eq!(parse_bool(Some("1\u{0}")), None);
    assert_eq!(parse_usize("T", Some("1\u{0}"), 3), 3);
}

// ---------------------------------------------------------------------------
// 5) 代表ゲートの既定値をリテラルで固定する
// ---------------------------------------------------------------------------

#[test]
fn documented_defaults_are_exact() {
    use denno_engine::kv_snapshot::DEFAULT_QUOTA_MB;
    use denno_engine::model::exp_page_hint::{DEFAULT_MIN_TOK, DEFAULT_WARM_MB};
    use denno_engine::model::expert_vram::DEFAULT_EXPERT_GPU_MIN_HIT;
    use denno_engine::model::start_warm::{DEFAULT_ON, DEFAULT_SECS, DEFAULT_THREADS};

    assert_eq!(
        denno_engine::kv_snapshot::quota_mb_from_value(None),
        DEFAULT_QUOTA_MB
    );
    assert_eq!(
        denno_engine::model::exp_page_hint::min_tok_from_value(None),
        DEFAULT_MIN_TOK
    );
    assert_eq!(
        denno_engine::model::exp_page_hint::warm_mb_from_value(None),
        DEFAULT_WARM_MB
    );
    assert_eq!(
        denno_engine::model::expert_vram::min_hit_from_value(None),
        DEFAULT_EXPERT_GPU_MIN_HIT
    );
    assert_eq!(
        denno_engine::model::start_warm::enabled_from(None),
        DEFAULT_ON
    );
    assert_eq!(
        denno_engine::model::start_warm::secs_from(None),
        DEFAULT_SECS
    );
    assert_eq!(
        denno_engine::model::start_warm::threads_from(None),
        DEFAULT_THREADS
    );
    // 既定 off のゲートは未設定で false。
    assert!(!denno_engine::model::expert_vram::flag_on(None));
    assert!(!denno_engine::quant::mmap_weights_from_value(None));
    assert!(!denno_engine::mem_audit::parse_mem_invariant(None));
    // 既定 on のゲートは未設定で true。
    assert!(denno_engine::model::expert_batch::batch_from_value(None));
    assert!(denno_engine::sampler::argmax_fast_from_value(None));
    assert!(denno_engine::quant::gguf_chunked_from_value(None));
    assert!(denno_engine::model::expert_vram::gate_bypass_from_value(
        None
    ));
    assert!(denno_engine::model::exp_pf::early_route_from_value(None));
    // 数値ゲートの既定 0。
    assert_eq!(
        denno_engine::model::expert_vram::vram_mb_from_value(None),
        0
    );
    // 追加既定引数を持つもの。
    assert!(denno_engine::mem_audit::parse_fill_free(None, true));
    assert!(!denno_engine::mem_audit::parse_fill_free(None, false));
    assert!(denno_engine::mem_audit::parse_card_budget(None, true));
    assert!(!denno_engine::mem_audit::parse_card_budget(None, false));
}

// ---------------------------------------------------------------------------
// 6) 静的な監査: 本番コードに env の parse().unwrap()/expect() が無いこと
// ---------------------------------------------------------------------------

/// コメントを空白 (改行は残す) に潰す。位置と行番号を保つ。
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = vec![b' '; bytes.len()];
    let mut i = 0;
    let mut in_str = false;
    let mut in_char = false;
    let mut in_line = false;
    let mut in_block = false;
    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        if in_line {
            if b == b'\n' {
                in_line = false;
                out[i] = b'\n';
            }
            i += 1;
            continue;
        }
        if in_block {
            if b == b'*' && next == Some(b'/') {
                in_block = false;
                i += 2;
            } else {
                if b == b'\n' {
                    out[i] = b'\n';
                }
                i += 1;
            }
            continue;
        }
        if in_str {
            out[i] = b;
            if b == b'\\' {
                if let Some(n) = next {
                    out[i + 1] = n;
                    i += 2;
                    continue;
                }
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            out[i] = b;
            if b == b'\\' {
                if let Some(n) = next {
                    out[i + 1] = n;
                    i += 2;
                    continue;
                }
            } else if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'/' if next == Some(b'/') => {
                in_line = true;
                i += 2;
            }
            b'/' if next == Some(b'*') => {
                in_block = true;
                i += 2;
            }
            b'"' => {
                in_str = true;
                out[i] = b;
                i += 1;
            }
            b'\'' => {
                in_char = true;
                out[i] = b;
                i += 1;
            }
            _ => {
                out[i] = b;
                i += 1;
            }
        }
    }
    // コメントは空白に潰したので、UTF-8 の非 ASCII バイトは元のまま残る。
    String::from_utf8(out).unwrap_or_default()
}

/// `#[cfg(test)]` の付いた `mod ... { ... }` ブロックを空白に潰す。
fn strip_cfg_test(src: &str) -> String {
    let mut out = src.as_bytes().to_vec();
    let needle = "#[cfg(test)]";
    let mut from = 0;
    while let Some(rel) = src[from..].find(needle) {
        let at = from + rel;
        // `mod` の位置を探す。
        let after = &src[at + needle.len()..];
        let Some(mod_rel) = after.find("mod ") else {
            from = at + needle.len();
            continue;
        };
        let mod_at = at + needle.len() + mod_rel;
        // 最初の `{` から対応する `}` までを潰す。
        let Some(open_rel) = src[mod_at..].find('{') else {
            from = mod_at;
            continue;
        };
        let open = mod_at + open_rel;
        let mut depth = 0i32;
        let mut i = open;
        let mut close = None;
        while i < src.len() {
            match src.as_bytes()[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let Some(close) = close else {
            from = mod_at;
            continue;
        };
        for byte in out.iter_mut().take(close + 1).skip(at) {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
        from = close + 1;
    }
    String::from_utf8(out).unwrap_or_default()
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// `env::var` の直後の文に `.parse` があり、その後ろに `.unwrap(` か
/// `.expect(` が続くものを列挙する。本番コードでは 0 件でなければならない。
fn env_parse_unwraps(src: &str) -> Vec<String> {
    let clean = strip_cfg_test(&strip_comments(src));
    let bytes = clean.as_bytes();
    let mut hits = Vec::new();
    let mut from = 0;
    while let Some(rel) = clean[from..].find("env::var") {
        let at = from + rel;
        // 文の終わり (`;`) までを 1 単位とする。
        let end = clean[at..]
            .find(';')
            .map(|e| at + e)
            .unwrap_or(clean.len().min(at + 512));
        let stmt = &clean[at..end];
        if let Some(parse_rel) = stmt.find(".parse") {
            let tail = &stmt[parse_rel..];
            if tail.contains(".unwrap(") || tail.contains(".expect(") {
                let line = bytes[..at].iter().filter(|&&b| b == b'\n').count() + 1;
                hits.push(format!("line {line}: {}", stmt.trim().replace('\n', " ")));
            }
        }
        from = at + "env::var".len();
    }
    hits
}

#[test]
fn no_unwrap_or_expect_on_env_parse_in_production() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない");
    let mut files = Vec::new();
    for crate_dir in ["denno-engine", "denno-server"] {
        collect_rs(&root.join("crates").join(crate_dir).join("src"), &mut files);
    }
    files.sort();
    assert!(files.len() > 50, "走査対象が少なすぎる: {}", files.len());

    let mut violations = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        for hit in env_parse_unwraps(&text) {
            violations.push(format!("{}: {hit}", f.display()));
        }
    }
    assert!(
        violations.is_empty(),
        "本番コードに env の parse().unwrap()/expect() がある ({} 件):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn audit_helper_detects_a_planted_violation() {
    // 監査器自体が効いていること (空振りで緑にならないこと) を固定する。
    let bad = r#"
        fn f() {
            let n: usize = std::env::var("DENNO_X").ok().as_deref().unwrap_or("1").parse().unwrap();
        }
    "#;
    assert_eq!(env_parse_unwraps(bad).len(), 1, "unwrap を検出できない");

    let good = r#"
        fn f() {
            let n: usize = std::env::var("DENNO_X").ok().as_deref().and_then(|s| s.parse().ok()).unwrap_or(1);
        }
    "#;
    assert!(env_parse_unwraps(good).is_empty(), "安全な式を誤検出した");

    // `#[cfg(test)]` の中は対象外。
    let in_test = r#"
        #[cfg(test)]
        mod tests {
            #[test]
            fn t() {
                let n: u64 = std::env::var("DENNO_X").unwrap().parse().unwrap();
            }
        }
    "#;
    assert!(
        env_parse_unwraps(in_test).is_empty(),
        "テスト内を誤検出した"
    );
}
