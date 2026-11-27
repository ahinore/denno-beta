//! task 1784: `denno_engine::gpu_report` と `denno_engine::prof` の公開 API 境界テスト。
//!
//! 観点:
//! - CUDA 無し (既定 CPU ビルド) で計器の読み出しが panic せず、0 / `None` という
//!   定義済みの既定値を返すこと。
//! - 0 件・0 時間の割り算ガード (平均・率の計算で NaN / Inf / 0 除算 panic を出さない)。
//! - 書式 (summary) の決定性と、reset 後の全リーダが 0 に戻る会計の一貫性。
//!
//! `prof` のカウンタはプロセス全体の static なので、このファイル内では [`serial`] で
//! 直列化し、各テストの先頭で [`prof::reset`] してから読む。環境変数は書き換えない
//! (`enabled()` の OnceLock を揺らさないため)。CPU-only・GPU 不要・外部モデル不要。

use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use denno_engine::gpu_report;
use denno_engine::prof::{self, GapFwdParts, Phase};

/// `prof` のグローバルカウンタを触るテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// カウンタを 0 に戻したうえで排他を取る。poison はテストの失敗を握り潰さないよう
/// 中身を取り出して続行する (ロックの目的は直列化だけで、状態は毎回 reset する)。
fn serial() -> MutexGuard<'static, ()> {
    let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    prof::reset();
    g
}

// ---------------------------------------------------------------------------
// gpu_report: CUDA 無しの既定値
// ---------------------------------------------------------------------------

/// cuda feature 無しでは全カウンタが 0、全診断行が `None`。読み出しは panic しない。
#[test]
fn gpu_report_defaults_without_cuda() {
    // 連続読み出しが単調非減少であること (reset を挟まない)。
    let a = gpu_report::mix_upq8_hits();
    let b = gpu_report::mix_upq8_hits();
    assert!(b >= a, "hits は単調非減少");
    assert!(gpu_report::mix_up4_hits() <= gpu_report::mix_up4_hits());

    let (no_h2d, no_d2h) = gpu_report::mix_zc_hits();
    assert!(no_h2d <= no_h2d.max(0) && no_d2h <= no_d2h.max(0));

    // 診断行はどれも Option<String> で、読むだけで panic しない。
    let _ = gpu_report::mix_upq8_check_line();
    let _ = gpu_report::gdn_ba_par_line();
    let _ = gpu_report::gdn_x_mix_line();
    let _ = gpu_report::mix_nowait_line();
    let _ = gpu_report::mix_nowait_full_line();
    let _ = gpu_report::dec_sync_stream_line();
    let _ = gpu_report::pf_pin_line();
    let _ = gpu_report::attn_fdec_boot_line();
    let _ = gpu_report::sh_gu_line();
    let _ = gpu_report::cuda_pdl_line();

    #[cfg(not(feature = "cuda"))]
    {
        assert_eq!(gpu_report::mix_upq8_hits(), 0);
        assert_eq!(gpu_report::mix_up4_hits(), 0);
        assert_eq!(gpu_report::mix_zc_hits(), (0, 0));
        assert!(gpu_report::mix_upq8_check_line().is_none());
        assert!(gpu_report::gdn_ba_par_line().is_none());
        assert!(gpu_report::gdn_x_mix_line().is_none());
        assert!(gpu_report::mix_nowait_line().is_none());
        assert!(gpu_report::mix_nowait_full_line().is_none());
        assert!(gpu_report::dec_sync_stream_line().is_none());
        assert!(gpu_report::pf_pin_line().is_none());
        assert!(gpu_report::attn_fdec_boot_line().is_none());
        assert!(gpu_report::sh_gu_line().is_none());
        assert!(gpu_report::cuda_pdl_line().is_none());
    }
}

/// reset は何度呼んでも同じ 0 状態に落ちる (冪等)。cuda 無しでは reset 自体も no-op。
#[test]
fn gpu_report_reset_is_idempotent() {
    gpu_report::mix_upq8_reset();
    gpu_report::mix_upq8_reset();
    gpu_report::mix_up4_reset();
    gpu_report::mix_up4_reset();
    gpu_report::mix_zc_reset();
    gpu_report::mix_zc_reset();
    gpu_report::gdn_ba_par_reset();
    gpu_report::gdn_ba_par_reset();
    gpu_report::gdn_x_mix_reset();
    gpu_report::gdn_x_mix_reset();
    gpu_report::mix_nowait_reset();
    gpu_report::mix_nowait_reset();
    gpu_report::mix_nowait_full_reset();
    gpu_report::mix_nowait_full_reset();
    gpu_report::dec_sync_stream_reset();
    gpu_report::dec_sync_stream_reset();
    gpu_report::pf_pin_reset();
    gpu_report::pf_pin_reset();
    gpu_report::cuda_pdl_reset();
    gpu_report::cuda_pdl_reset();

    #[cfg(not(feature = "cuda"))]
    {
        assert_eq!(gpu_report::mix_upq8_hits(), 0);
        assert_eq!(gpu_report::mix_up4_hits(), 0);
        assert_eq!(gpu_report::mix_zc_hits(), (0, 0));
    }
}

/// PDL の decode 窓は on/off どちらでも開閉でき、drop で panic しない。
#[test]
fn gpu_report_pdl_window_noop() {
    {
        let _off = gpu_report::cuda_pdl_window(false);
    }
    {
        let _on = gpu_report::cuda_pdl_window(true);
    }
}

// ---------------------------------------------------------------------------
// prof: 0 除算・境界の純関数
// ---------------------------------------------------------------------------

/// `secs_to_ns` は非正・NaN を 0 に落とし、正の値だけ ns へ丸める。
#[test]
fn prof_secs_to_ns_guards() {
    assert_eq!(prof::secs_to_ns(0.0), 0);
    assert_eq!(prof::secs_to_ns(-0.0), 0);
    assert_eq!(prof::secs_to_ns(-1.0), 0);
    assert_eq!(prof::secs_to_ns(f64::NAN), 0, "NaN は 0 (比較が偽)");
    assert_eq!(prof::secs_to_ns(f64::NEG_INFINITY), 0);
    assert_eq!(prof::secs_to_ns(1.0), 1_000_000_000);
    assert_eq!(prof::secs_to_ns(0.5), 500_000_000);
    assert_eq!(prof::secs_to_ns(1e-9), 1);
    assert_eq!(prof::secs_to_ns(1e-12), 0, "0.001 ns は丸めて 0");
    // +Inf は u64 の飽和へ落ちる (Rust の float→int は飽和)。panic しないことだけ固定。
    assert!(prof::secs_to_ns(f64::INFINITY) > 0);
}

/// `exec_label` は calls == 0 を最優先で `-` にする (0 除算より前に弾く)。
#[test]
fn prof_exec_label_zero_calls() {
    assert_eq!(prof::exec_label(false, 0, 0), "-");
    assert_eq!(prof::exec_label(true, 0, 0), "-");
    assert_eq!(prof::exec_label(true, 0, 9), "-");
    assert_eq!(prof::exec_label(false, 1, 0), "cpu*");
    assert_eq!(prof::exec_label(false, 5, 5), "cpu*");
    assert_eq!(prof::exec_label(true, 1, 0), "cpu");
    assert_eq!(prof::exec_label(true, 1, 1), "gpu");
    assert_eq!(prof::exec_label(true, 2, 1), "mixed");
    // gpu_calls >= calls は gpu (過大カウントでも mixed にしない)。
    assert_eq!(prof::exec_label(true, 2, 3), "gpu");
}

/// `parse_sample_every` は「測らない」へ静かに落とさず、既定 1 と上限へ飽和する。
#[test]
fn prof_parse_sample_every_bounds() {
    assert_eq!(prof::parse_sample_every(None), prof::SAMPLE_EVERY_DEFAULT);
    assert_eq!(
        prof::parse_sample_every(Some("")),
        prof::SAMPLE_EVERY_DEFAULT
    );
    assert_eq!(
        prof::parse_sample_every(Some("   ")),
        prof::SAMPLE_EVERY_DEFAULT
    );
    assert_eq!(
        prof::parse_sample_every(Some("0")),
        prof::SAMPLE_EVERY_DEFAULT
    );
    assert_eq!(
        prof::parse_sample_every(Some("-3")),
        prof::SAMPLE_EVERY_DEFAULT
    );
    assert_eq!(
        prof::parse_sample_every(Some("abc")),
        prof::SAMPLE_EVERY_DEFAULT
    );
    assert_eq!(prof::parse_sample_every(Some("1")), 1);
    assert_eq!(prof::parse_sample_every(Some(" 5 ")), 5);
    assert_eq!(
        prof::parse_sample_every(Some("1000000")),
        prof::SAMPLE_EVERY_MAX
    );
    assert_eq!(
        prof::parse_sample_every(Some("999999999999999999999")),
        prof::SAMPLE_EVERY_DEFAULT,
        "u64 に収まらない値は既定 (解析失敗)"
    );
    assert_eq!(
        prof::parse_sample_every(Some("1000001")),
        prof::SAMPLE_EVERY_MAX
    );
}

/// `sample_hit` は 0 起点の周期判定で、N=1 なら常に真。0 除算しない。
#[test]
fn prof_sample_hit_periodic() {
    let n = prof::sample_every();
    assert!(n >= 1 && n <= prof::SAMPLE_EVERY_MAX, "周期は 1..=MAX");
    assert!(prof::sample_hit(0), "0 番目は必ず測る");
    for i in [0u64, 1, 2, 3, 17, 1_000_000] {
        assert_eq!(prof::sample_hit(i), i % n == 0);
        assert_eq!(prof::sample_hit(i), prof::sample_hit(i + n));
    }
}

/// `split_slot` の範囲判定と、表どうしが連続 (重複なし) であること。
#[test]
fn prof_split_slot_and_row_bounds() {
    assert_eq!(
        prof::split_slot(prof::SPLIT_CHAIN_FIRST),
        Some((prof::SPLIT_CHAIN_TABLE, 0))
    );
    assert_eq!(
        prof::split_slot(prof::SPLIT_CHAIN_FIRST + prof::SPLIT_CHAIN_ROWS - 1),
        Some((prof::SPLIT_CHAIN_TABLE, prof::SPLIT_CHAIN_ROWS - 1))
    );
    // 表 A の直後は表 B の先頭 (隙間も重複もない)。
    assert_eq!(
        prof::split_slot(prof::SPLIT_CHAIN_FIRST + prof::SPLIT_CHAIN_ROWS),
        Some((prof::SPLIT_Q4_TABLE, 0))
    );
    assert_eq!(
        prof::split_slot(prof::SPLIT_Q4_FIRST + prof::SPLIT_Q4_N),
        Some((prof::SPLIT_SERVE_TABLE, 0))
    );
    assert_eq!(prof::split_slot(0), None);
    assert_eq!(prof::split_slot(prof::D2H), None);
    assert_eq!(
        prof::split_slot(prof::SPLIT_SERVE_FIRST + prof::SPLIT_SERVE_N),
        None
    );
    assert_eq!(prof::split_slot(usize::MAX), None);

    assert_eq!(
        prof::split_rows(prof::SPLIT_CHAIN_TABLE),
        prof::SPLIT_CHAIN_ROWS
    );
    assert_eq!(prof::split_rows(prof::SPLIT_Q4_TABLE), prof::SPLIT_Q4_N);
    assert_eq!(
        prof::split_rows(prof::SPLIT_SERVE_TABLE),
        prof::SPLIT_SERVE_N
    );
    assert_eq!(prof::split_rows(prof::SPLIT_TABLES), 0);
    assert_eq!(prof::split_rows(usize::MAX), 0);

    for t in 0..prof::SPLIT_TABLES {
        let rows = prof::split_rows(t);
        assert!(rows > 0);
        for r in 0..rows {
            let name = prof::split_row_name(t, r);
            assert!(name.is_some(), "有効な行に名前がある");
            assert!(!name.unwrap().is_empty());
        }
        assert_eq!(prof::split_row_name(t, rows), None, "行数ちょうどは範囲外");
    }
    assert_eq!(prof::split_row_name(prof::SPLIT_TABLES, 0), None);
}

/// 表 C の表示名引きは有効範囲だけ `Some`。範囲外は `None` で panic しない。
#[test]
fn prof_serve_row_name_bounds() {
    assert_eq!(
        prof::serve_row_name(prof::SPLIT_SERVE_FIRST),
        prof::split_row_name(prof::SPLIT_SERVE_TABLE, 0)
    );
    assert_eq!(
        prof::serve_row_name(prof::SPLIT_SERVE_FIRST + prof::SPLIT_SERVE_N - 1),
        prof::split_row_name(prof::SPLIT_SERVE_TABLE, prof::SPLIT_SERVE_N - 1)
    );
    assert_eq!(
        prof::serve_row_name(prof::SPLIT_SERVE_FIRST + prof::SPLIT_SERVE_N),
        None
    );
    assert_eq!(prof::serve_row_name(usize::MAX), None);
}

// ---------------------------------------------------------------------------
// prof: reset の会計と書式の決定性
// ---------------------------------------------------------------------------

/// reset 後は公開リーダがすべて 0 / 既定値になる。
#[test]
fn prof_reset_zeroes_all_readers() {
    let _g = serial();

    assert_eq!(prof::request_wall(), (0, 0));
    for p in [Phase::Prefill.idx(), Phase::Decode.idx(), Phase::Both.idx()] {
        assert_eq!(prof::request_wall_for(p), (0, 0));
        assert_eq!(prof::serve_samples(p), 0);
        assert_eq!(prof::serve_lin_samples(p), 0);
        assert_eq!(prof::serve_ticks(p), 0);
        assert_eq!(prof::decode_steps(p), 0);
        assert_eq!(prof::gap_fwd_parts(p), GapFwdParts::default());
        assert_eq!(prof::gap_fwd_part_ticks(p), [0u64; 7]);
        assert_eq!(prof::gap_fwd_residual_ns(p), 0);
        for i in 0..prof::N_OPS {
            assert_eq!(prof::parent_self_ns(p, i), 0, "self は飽和して 0");
        }
        for t in 0..prof::SPLIT_TABLES {
            assert_eq!(prof::split_tick_count(t), 0);
            assert_eq!(prof::split_sample_count(Phase::Prefill, t), 0);
            assert_eq!(prof::split_sample_count(Phase::Decode, t), 0);
        }
        for r in 0..prof::SPLIT_SERVE_N {
            let op = prof::SPLIT_SERVE_FIRST + r;
            assert_eq!(prof::serve_row_ns(p, op), 0);
            assert_eq!(prof::serve_row_calls(p, op), 0);
            assert_eq!(prof::serve_row_ticks(p, op), 0);
            assert_eq!(prof::serve_row_ends(p, op), 0);
        }
        // 表 C でない id は 0 (範囲外の読み出しで panic しない)。
        assert_eq!(prof::serve_row_ns(p, prof::D2H), 0);
        assert_eq!(prof::serve_row_calls(p, 0), 0);
    }

    assert_eq!(prof::skipped_spans(), 0);
    assert_eq!(prof::overflow_drops(), 0);
    assert_eq!(prof::split_step_count(), 0);
    assert_eq!(prof::serve_ticks_for(Phase::Prefill.idx()), 0);
    assert_eq!(prof::linear_stage_total(Phase::Prefill), (0, 0));
    assert_eq!(prof::linear_stage_total(Phase::Decode), (0, 0));
    assert_eq!(prof::lin_dispatch_calls(Phase::Both), 0);
    assert_eq!(prof::lin_dispatch_calls(Phase::Prefill), 0);
    assert_eq!(prof::lin_dispatch_calls(Phase::Decode), 0);
    assert_eq!(prof::lin_other_samples(Phase::Prefill.idx()), 0);
    assert_eq!(prof::lin_other_samples(Phase::Decode.idx()), 0);

    // COVERAGE の期待値も 0 (0 件のまま「期待だけ立つ」状態を作らない)。
    for p in [Phase::Prefill.idx(), Phase::Decode.idx()] {
        let expected = prof::serve_expected(p);
        assert_eq!(expected.len(), 5);
        for (_, _, exp, _) in expected {
            assert_eq!(exp, 0);
        }
    }

    // 0 件でも gap は 0 (見つからない全体行は 0)。
    assert_eq!(prof::step_gap(prof::SL_STEP), 0);
    assert_eq!(prof::step_gap(prof::SL_LIN), 0);
    assert_eq!(prof::step_gap(prof::EMBED), 0);
    assert_eq!(prof::step_gap(usize::MAX), 0);
}

/// 0 件状態の summary は空にならず、NaN / Inf を出さず、2 回呼んでも同一文字列。
#[test]
fn prof_summary_empty_is_deterministic_and_finite() {
    let _g = serial();

    let a = prof::summary();
    let b = prof::summary();
    assert_eq!(a, b, "同じ 0 状態なら書式は決定的");
    assert!(!a.is_empty());
    assert!(a.ends_with('\n'));

    // 節の見出しは 0 件でも必ず出る (節の切れ目を読む既存の読み手のため)。
    for needle in [
        "PROFILE (",
        "[prefill]",
        "[decode]",
        "[cumulative]",
        "TOTAL 0.0 ms",
        "COVERAGE [prefill]",
        "COVERAGE [decode]",
    ] {
        assert!(a.contains(needle), "summary に {needle:?} が無い");
    }

    // 0 除算の兆候 (NaN / Inf) を 1 文字も出さない。
    assert!(!a.contains("NaN"), "NaN 表記が出た");
    assert!(!a.contains("inf"), "Inf 表記が出た");
    assert!(!a.contains("Inf"));
    for line in a.lines() {
        assert!(!line.contains("NaN"), "行に NaN: {line}");
    }
}

/// 表 C でない id の `push` は捨てられ、どの行にも積まれない (panic しない)。
#[test]
fn prof_push_ignores_non_serve_ids() {
    let _g = serial();

    prof::push(0, 123, 1);
    prof::push(prof::D2H, 123, 1);
    prof::push(prof::SPLIT_SERVE_FIRST + prof::SPLIT_SERVE_N, 123, 1);
    prof::push(usize::MAX, 123, 1);

    for p in [Phase::Prefill.idx(), Phase::Decode.idx(), Phase::Both.idx()] {
        for r in 0..prof::SPLIT_SERVE_N {
            let op = prof::SPLIT_SERVE_FIRST + r;
            assert_eq!(prof::serve_row_ns(p, op), 0);
            assert_eq!(prof::serve_row_calls(p, op), 0);
        }
    }
}

/// 計測 OFF (既定 CPU ビルド) では `time*` が値を素通しし、カウンタを汚さない。
#[test]
fn prof_time_passthrough_when_disabled() {
    if prof::enabled() {
        // 環境変数で計測が ON の実行では、このテストの前提 (素通し) が成り立たない。
        return;
    }

    assert_eq!(prof::time(prof::EMBED, || 41u32), 41);
    assert_eq!(prof::time_full(prof::EMBED, 4, false, || 7u32), 7);
    assert_eq!(prof::time_n(prof::EMBED, 2, || 8u32), 8);
    assert_eq!(prof::time_layer(prof::EMBED, 0, || 9u32), 9);
    assert_eq!(prof::time_if_on(prof::EMBED, || 10u32), 10);
    assert_eq!(prof::time_if_on_n(prof::EMBED, 3, || 11u32), 11);

    {
        let _amb = prof::Ambient::enter(prof::EMBED);
        let _inner = prof::Ambient::enter(prof::ATTN);
    }
    let mut seq = prof::Seq::begin(prof::EMBED, Instant::now());
    seq.lap(prof::ATTN);
    seq.end();

    // OFF なので 1 件も積まれない。
    assert_eq!(prof::parent_self_ns(Phase::Both.idx(), prof::EMBED), 0);
    assert_eq!(prof::parent_self_ns(Phase::Both.idx(), prof::ATTN), 0);
}

/// `with_phase` は終了時に元のフェーズへ戻す (OFF なら set 自体を行わない)。
#[test]
fn prof_with_phase_restores() {
    let before = prof::phase();
    let other = if before == Phase::Prefill {
        Phase::Decode
    } else {
        Phase::Prefill
    };
    let enabled = prof::enabled();

    let observed = prof::with_phase(other, prof::phase);
    assert_eq!(observed, if enabled { other } else { before });
    assert_eq!(prof::phase(), before, "終了後に元のフェーズへ戻る");
}
