//! task 2502: `gpu_report` と `mem_audit` の並行更新・読み出し・リセットの監査。
//!
//! 観点:
//! - 8 スレッドから同時に `note_alloc` / `note_free` しても合計が回り込まない
//!   (引きすぎは 0 で止まる)。以前は「load -> min -> fetch_sub」だったため、
//!   8 スレッドが同時に引きすぎると 0 を通り越して `usize::MAX` 付近へ回り込んだ。
//! - 加算も上限で飽和する (`usize::MAX` 級の確保を 2 回記帳しても小さい数に化けない)。
//! - ピークの 1 枚は「控えた合計 = 控えた内訳の合計」を常に満たす (並行時も)。
//! - リセットの意味: 全部解放すると合計 0・内訳 0 本・窓を閉じると控えは消える。
//! - `gpu_report` の読み出しと reset は 8 スレッドから叩いても panic せず、
//!   reset 後は空状態 (cuda 無しビルドでは 0 / `None`) に落ちる。
//! - どちらの出力にもホストのパス・URL・メールらしき文字列を載せない。
//!
//! 台帳と `gpu_report` のカウンタはプロセス全体の static なので、このファイル内では
//! [`serial`] で直列化し、各テストの先頭で合計を 0 に揃える。タグ別の内訳は
//! `DENNO_Q4_PROFILE` が要るため、最初の [`serial`] で env を立てる
//! (子プロセスを作らないので他へ影響しない)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, Once};
use std::thread;

use denno_engine::gpu_report;
use denno_engine::mem_audit::{
    audit_on, experts_live_bytes, ledger_rows, live_bytes, note_alloc, note_free, peak_end,
    peak_snapshot, peak_window, table_lines, TAG_EXPERTS, TAG_OTHER,
};

/// 台帳 / カウンタを触るテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// 計測を ON にする (`audit_on` の `OnceLock` より前に 1 回だけ)。
static ENV: Once = Once::new();

/// このファイル専用のタグ (他テストの行と混ざらないようにする)。
const T_WORK: &str = "t2502:work";
const T_OVER: &str = "t2502:over";
const T_PEAK_A: &str = "t2502:peak_a";
const T_PEAK_B: &str = "t2502:peak_b";
const T_BIG: &str = "t2502:big";

/// 台帳 static を触るテスト用の guard。取った時点で合計を 0 に揃える。
fn serial() -> MutexGuard<'static, ()> {
    ENV.call_once(|| std::env::set_var("DENNO_Q4_PROFILE", "1"));
    let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    zero_globals();
    g
}

/// 合計を 0 に戻す。公開 API だけで済ませる (引きすぎは飽和する前提)。
fn zero_globals() {
    note_free(TAG_OTHER, live_bytes());
    note_free(TAG_EXPERTS, experts_live_bytes());
    for (tag, _, bytes) in ledger_rows() {
        if tag.starts_with("t2502:") {
            note_free(tag, bytes);
        }
    }
}

/// このファイルのタグだけを抜き出す。
fn mine(rows: &[(&'static str, usize, usize)]) -> Vec<(&'static str, usize, usize)> {
    rows.iter()
        .filter(|(t, _, _)| t.starts_with("t2502:"))
        .copied()
        .collect()
}

/// ホスト名・パス・URL・メールらしき文字列 (このファイル自体に残さないよう組み立てる)。
fn forbidden_markers() -> Vec<String> {
    vec![
        format!("{}{}", "/", "home"),
        format!("{}{}", "/", "tmp"),
        format!("{}{}", "/", "work"),
        format!("{}{}", "/", "root"),
        format!("{}{}", "http", "://"),
        format!("{}{}", "https", "://"),
        format!("{}{}", "ssh", "://"),
        format!("{}{}", "local", "host"),
        format!("{}{}", "127.0.", "0.1"),
        "@".into(),
        "\\\\".into(),
    ]
}

/// 文字列の並びに漏れが無いことを見る。
fn assert_no_leaks(lines: &[String], what: &str) {
    let bad = forbidden_markers();
    for line in lines {
        for m in &bad {
            assert!(
                !line.contains(m.as_str()),
                "{what}: {m:?} が出力に漏れた: {line:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 並行の会計
// ---------------------------------------------------------------------------

/// 8 スレッドが確保と解放を繰り返しても、合計は 0 に戻り内訳も残らない。
#[test]
fn eight_threads_alloc_free_keep_the_ledger_balanced() {
    let _g = serial();
    assert!(audit_on(), "DENNO_Q4_PROFILE が立っていない");

    const THREADS: usize = 8;
    const ROUNDS: usize = 200;
    let barrier = Arc::new(Barrier::new(THREADS));
    let peak_seen = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for i in 0..THREADS {
        let b = Arc::clone(&barrier);
        let peak = Arc::clone(&peak_seen);
        handles.push(thread::spawn(move || {
            let bytes = (i + 1) * 1024;
            b.wait();
            for _ in 0..ROUNDS {
                note_alloc(T_WORK, bytes);
                // スレッドごとに expert 分も混ぜる (LIVE_EXPERTS の経路)。
                note_alloc(TAG_EXPERTS, bytes);
                let seen = live_bytes();
                peak.fetch_max(seen, Ordering::Relaxed);
                note_free(TAG_EXPERTS, bytes);
                note_free(T_WORK, bytes);
            }
        }));
    }
    for h in handles {
        h.join().expect("スレッドが panic した");
    }

    assert_eq!(live_bytes(), 0, "全部解放したのに合計が残った");
    assert_eq!(experts_live_bytes(), 0, "expert 分が残った");
    assert!(
        mine(&ledger_rows()).is_empty(),
        "解放後に内訳が残った: {:?}",
        mine(&ledger_rows())
    );
    // 途中で見えた合計は 8 スレッド x 2 本 x 最大 8 KiB を超えない
    // (回り込んで巨大な値になっていないことの粗い検査)。
    let peak = peak_seen.load(Ordering::Relaxed);
    assert!(
        peak <= 8 * 2 * 8 * 1024,
        "合計が確保量を超えた (回り込み): {peak}"
    );
}

/// 引きすぎが 8 スレッドで重なっても 0 で止まる (回り込まない)。
///
/// 以前の `note_free` は「現在値を load -> min -> fetch_sub」だったので、
/// 合計 4 KiB に対して 8 スレッドが同時に 4 KiB ずつ引くと、0 を越えて
/// `usize::MAX` 付近へ回り込んだ。ここではラウンドごとに同じ形を作る。
#[test]
fn concurrent_over_free_saturates_at_zero() {
    let _g = serial();

    const THREADS: usize = 8;
    const ROUNDS: usize = 200;
    const CHUNK: usize = 4096;
    // 本体 + 8 スレッドで 1 ラウンドを 2 回同期する。
    let barrier = Arc::new(Barrier::new(THREADS + 1));
    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            for _ in 0..ROUNDS {
                b.wait();
                // 合計は 1 本ぶんしかないのに、全スレッドが同じだけ引く。
                note_free(T_OVER, CHUNK);
                b.wait();
            }
        }));
    }
    for round in 0..ROUNDS {
        note_alloc(T_OVER, CHUNK);
        barrier.wait();
        barrier.wait();
        assert_eq!(
            live_bytes(),
            0,
            "round {round}: 引きすぎで合計が 0 を通り越した"
        );
        assert_eq!(experts_live_bytes(), 0, "round {round}: expert 分が動いた");
    }
    for h in handles {
        h.join().expect("スレッドが panic した");
    }

    assert_eq!(live_bytes(), 0);
    assert!(
        mine(&ledger_rows()).is_empty(),
        "引きすぎの後に内訳が残った: {:?}",
        mine(&ledger_rows())
    );
}

/// 加算は上限で飽和する (`usize::MAX` 級でも小さい数に化けない)。
#[test]
fn alloc_overflow_saturates_at_the_limit() {
    let _g = serial();

    note_alloc(T_BIG, usize::MAX);
    assert_eq!(live_bytes(), usize::MAX, "1 本目で上限に達していない");
    note_alloc(T_BIG, 1);
    assert_eq!(
        live_bytes(),
        usize::MAX,
        "2 本目で回り込んだ (上限で飽和していない)"
    );
    note_free(T_BIG, usize::MAX);
    note_free(T_BIG, 1);
    assert_eq!(live_bytes(), 0, "解放後に 0 へ戻らない");
    assert!(
        mine(&ledger_rows()).is_empty(),
        "解放後に内訳が残った: {:?}",
        mine(&ledger_rows())
    );
}

// ---------------------------------------------------------------------------
// ピークの窓
// ---------------------------------------------------------------------------

/// ピークの 1 枚は「合計 = 内訳の合計」を保ち、閉じると消える。
#[test]
fn peak_snapshot_matches_its_breakdown_and_clears() {
    let _g = serial();

    let w = peak_window("t2502");
    note_alloc(T_PEAK_A, 100 << 20);
    note_alloc(T_PEAK_B, 200 << 20);
    // ピークを取った後に解放する (現在値は 100 MiB)。
    note_free(T_PEAK_B, 200 << 20);
    assert_eq!(live_bytes(), 100 << 20, "現在値は 100 MiB");

    let (live, rows) = peak_snapshot().expect("ピークが無い");
    let sum: usize = rows.iter().map(|(_, _, b)| *b).sum();
    assert_eq!(live, sum, "控えた合計と内訳の合計が食い違う");
    assert_eq!(live, 300 << 20, "ピークは 300 MiB");
    assert!(
        rows.iter()
            .any(|(t, _, b)| *t == T_PEAK_B && *b == 200 << 20),
        "解放済みのタグがピークの内訳から消えた: {rows:?}"
    );

    drop(w);
    assert_eq!(peak_snapshot(), None, "窓を閉じたら控えは消える");
    // 閉じた後に確保しても控えは戻らない。
    note_alloc(T_PEAK_A, 1 << 20);
    assert_eq!(peak_snapshot(), None);
    note_free(T_PEAK_A, 1 << 20);
}

/// 8 スレッドが窓の中で確保・解放しても、控えた合計と内訳は食い違わない。
#[test]
fn peak_snapshot_is_consistent_under_eight_threads() {
    let _g = serial();

    const THREADS: usize = 8;
    const ROUNDS: usize = 100;
    let w = peak_window("t2502-par");
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for i in 0..THREADS {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let bytes = (i + 1) << 20;
            b.wait();
            for _ in 0..ROUNDS {
                note_alloc(T_WORK, bytes);
                note_free(T_WORK, bytes);
            }
        }));
    }
    for h in handles {
        h.join().expect("スレッドが panic した");
    }

    let (live, rows) = peak_snapshot().expect("ピークが無い");
    let sum: usize = rows.iter().map(|(_, _, b)| *b).sum();
    assert_eq!(live, sum, "並行時に控えた合計と内訳が食い違った");
    assert!(live > 0, "1 度も確保を控えていない");
    // 1 スレッドの最大は 8 MiB、8 スレッドが同時でも 64 MiB を超えない。
    assert!(live <= (8 << 20) * 8, "ピークが確保量を超えた: {live}");

    drop(w);
    assert_eq!(peak_snapshot(), None);
    assert_eq!(live_bytes(), 0, "全部解放したのに合計が残った");
}

/// 窓を開いていないときの `peak_end` は冪等 (panic しない・控えを作らない)。
#[test]
fn peak_end_without_a_window_is_a_no_op() {
    let _g = serial();
    peak_end();
    peak_end();
    assert_eq!(peak_snapshot(), None);
}

// ---------------------------------------------------------------------------
// 表の出力
// ---------------------------------------------------------------------------

/// 台帳の表は並行の後でも同じ入力に同じ出力で、ホスト情報を載せない。
#[test]
fn ledger_table_is_stable_and_secret_free() {
    let _g = serial();

    const THREADS: usize = 8;
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for i in 0..THREADS {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let bytes = (i + 1) << 20;
            b.wait();
            note_alloc(T_WORK, bytes);
            note_alloc(TAG_EXPERTS, bytes);
        }));
    }
    for h in handles {
        h.join().expect("スレッドが panic した");
    }

    let rows = ledger_rows();
    let total: usize = rows.iter().map(|(_, _, b)| *b).sum();
    let want = 36 << 20; // 1+2+...+8 MiB
    assert_eq!(total, 2 * want, "8 本 x 2 タグの合計が合わない");
    assert_eq!(live_bytes(), total, "合計と内訳が食い違う");
    assert_eq!(experts_live_bytes(), want, "expert 分が合わない");

    let a = table_lines("t2502", Some((512, 1024)), &rows);
    let b = table_lines("t2502", Some((512, 1024)), &rows);
    assert_eq!(a, b, "同じ入力で表が変わった");
    assert_no_leaks(&a, "mem-audit 表");
    assert_no_leaks(&b, "mem-audit 表");

    for (tag, _, bytes) in rows {
        note_free(tag, bytes);
    }
    assert_eq!(live_bytes(), 0);
    assert_eq!(experts_live_bytes(), 0);
}

// ---------------------------------------------------------------------------
// gpu_report
// ---------------------------------------------------------------------------

/// `gpu_report` の読み出しを固定順で返す (列順を兼ねる)。
fn diagnostic_lines() -> Vec<(&'static str, Option<String>)> {
    vec![
        ("mix_upq8_check", gpu_report::mix_upq8_check_line()),
        ("gdn_ba_par", gpu_report::gdn_ba_par_line()),
        ("gdn_x_mix", gpu_report::gdn_x_mix_line()),
        ("fused_qkv_post", gpu_report::fused_qkv_post_line()),
        ("mix_nowait", gpu_report::mix_nowait_line()),
        ("mix_nowait_full", gpu_report::mix_nowait_full_line()),
        ("dec_sync_stream", gpu_report::dec_sync_stream_line()),
        ("dec_ssm_graph", gpu_report::dec_ssm_graph_line()),
        ("pf_pin", gpu_report::pf_pin_line()),
        ("attn_fdec_boot", gpu_report::attn_fdec_boot_line()),
        ("sh_gu", gpu_report::sh_gu_line()),
        ("cuda_pdl", gpu_report::cuda_pdl_line()),
    ]
}

/// 公開されている reset をすべて呼ぶ。
fn reset_all() {
    gpu_report::mix_upq8_reset();
    gpu_report::mix_up4_reset();
    gpu_report::mix_zc_reset();
    gpu_report::gdn_ba_par_reset();
    gpu_report::gdn_x_mix_reset();
    gpu_report::fused_qkv_post_reset();
    gpu_report::mix_nowait_reset();
    gpu_report::mix_nowait_full_reset();
    gpu_report::dec_sync_stream_reset();
    gpu_report::dec_ssm_graph_reset();
    gpu_report::pf_pin_reset();
    gpu_report::cuda_pdl_reset();
}

/// 8 スレッドが読み出しと reset を同時に叩いても panic せず、reset 後は空状態。
#[test]
fn gpu_report_readers_and_resets_are_thread_safe() {
    let _g = serial();
    reset_all();

    const THREADS: usize = 8;
    const ROUNDS: usize = 500;
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for i in 0..THREADS {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            for r in 0..ROUNDS {
                let _ = gpu_report::mix_upq8_hits();
                let _ = gpu_report::mix_up4_hits();
                let _ = gpu_report::mix_zc_hits();
                let _ = gpu_report::mix_zc_guard_hits();
                for (_, line) in diagnostic_lines() {
                    if let Some(s) = line {
                        assert!(!s.contains('\n'), "診断行が複数行になった: {s}");
                    }
                }
                // reset はカウンタを 0 に戻す (cuda 無しでは no-op の器)。
                if (i + r) % 8 == 0 {
                    reset_all();
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("スレッドが panic した");
    }

    reset_all();
    assert_eq!(gpu_report::mix_upq8_hits(), 0, "reset 後に 0 でない");
    assert_eq!(gpu_report::mix_up4_hits(), 0);
    assert_eq!(gpu_report::mix_zc_hits(), (0, 0));
    assert_eq!(gpu_report::mix_zc_guard_hits(), 0);
    if cfg!(not(feature = "cuda")) {
        for (name, line) in diagnostic_lines() {
            assert!(line.is_none(), "{name} は cuda 無しでは None");
        }
    }

    // reset は冪等。
    reset_all();
    assert_eq!(gpu_report::mix_upq8_hits(), 0);
    assert_eq!(gpu_report::mix_zc_hits(), (0, 0));
}

/// PDL の窓は cuda 無しでも安全に開閉でき、診断行にホスト情報を載せない。
#[test]
fn gpu_report_lines_and_pdl_window_are_secret_free() {
    let _g = serial();
    reset_all();

    {
        let _w = gpu_report::cuda_pdl_window(true);
        // 窓の中で読んでも panic しない。
        let _ = gpu_report::cuda_pdl_line();
    }
    {
        let _w = gpu_report::cuda_pdl_window(false);
        let _ = gpu_report::cuda_pdl_line();
    }

    let lines: Vec<String> = diagnostic_lines()
        .into_iter()
        .filter_map(|(_, l)| l)
        .collect();
    for s in &lines {
        assert_eq!(s, s.trim(), "診断行の前後に空白: {s:?}");
        assert!(!s.contains('\r') && !s.contains('\0'), "{s:?}");
    }
    assert_no_leaks(&lines, "gpu_report 診断行");
    if cfg!(not(feature = "cuda")) {
        assert!(lines.is_empty(), "cuda 無しで診断行が出た: {lines:?}");
    }
}
