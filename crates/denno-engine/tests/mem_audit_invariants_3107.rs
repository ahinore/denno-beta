//! task 3107: `mem_audit` の台帳と、scratch (作業域) 予約の会計の不変量監査。
//!
//! 観点 (公開 API のみ。CPU だけで走る):
//! - 溢れ安全: 合計は `usize::MAX` で飽和し、引きすぎは 0 で止まる。
//!   `signed_delta` は `usize` の全範囲で i64 に飽和する (task 3107 で修正)。
//! - ピーク水位の単調性: 窓の中のピークは下がらず、同値では先に控えた
//!   内訳を保つ。窓を閉じると控えは消え、次の窓は 0 から始まる。
//! - 並行増減: 複数スレッドの確保/解放が合計を狂わせない。同時に引きすぎても
//!   回り込まない (task 2502 の CAS が生きていることの回帰)。
//! - 後始末: 全部返したら台帳の行が消え、合計が 0 に戻る。
//! - 作業域の予約 (`expert_vram::reserve_work_area`): 0 の予約は no-op、
//!   入れ子の予約と解放が元の値に戻る。引きすぎは 0 で止まる。
//!
//! 台帳はプロセス全体の static なので、このファイル内では [`serial`] で直列化し、
//! 各テストの先頭で合計と内訳を 0 に戻す。タグ別の内訳は `DENNO_Q4_PROFILE` が
//! 要るため、このバイナリで最初の [`serial`] が env を立てる (子プロセスを作らない
//! ので他へ影響しない)。

use std::sync::{Mutex, MutexGuard, Once};

use denno_engine::mem_audit::{
    audit_on, experts_live_bytes, invariant_line, is_scratch_tag, ledger_rows, live_bytes,
    note_alloc, note_free, peak_snapshot, peak_window, signed_delta, table_lines, InvariantSnap,
    SCRATCH_TAGS, TAG_ARENA, TAG_EXPERTS, TAG_GEMV, TAG_OTHER, TAG_SEG, TAG_WEIGHTS,
};
use denno_engine::model::expert_vram::{
    reserve_deficit, reserve_work_area, reserved_work_bytes, should_retry_after_fail,
};

/// 台帳 static を触るテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// 計測を ON にする (`audit_on` の `OnceLock` より前に 1 回だけ)。
static ENV: Once = Once::new();

/// このファイル専用のタグ (他と混ざらないようにする)。
const T_A: &str = "t3107:a";
const T_B: &str = "t3107:b";
const T_C: &str = "t3107:c";
const T_HUGE: &str = "t3107:huge";
const T_OVER: &str = "t3107:over";
const T_THREAD: &str = "t3107:thread";

/// このファイルのタグだけを抜き出す (`ledger_rows` は全体を返す)。
fn mine(rows: &[(&'static str, usize, usize)]) -> Vec<(&'static str, usize, usize)> {
    rows.iter()
        .filter(|(t, _, _)| t.starts_with("t3107:"))
        .copied()
        .collect()
}

/// このファイルが足した内訳を 0 に戻す (前のテストが panic しても残らない)。
fn clear_mine() {
    for (tag, _, bytes) in mine(&ledger_rows()) {
        note_free(tag, bytes);
    }
}

/// 台帳 static を触るテスト用の guard。取った時点で合計と内訳を 0 に揃える。
fn serial() -> MutexGuard<'static, ()> {
    ENV.call_once(|| std::env::set_var("DENNO_Q4_PROFILE", "1"));
    let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    note_free(TAG_OTHER, live_bytes());
    note_free(TAG_EXPERTS, experts_live_bytes());
    clear_mine();
    g
}

// ---------------------------------------------------------------------------
// 溢れ安全
// ---------------------------------------------------------------------------

/// 計測 ON の前提 (内訳が取れないとピークのテストが空回りする)。
#[test]
fn audit_is_enabled_and_the_slate_is_clean() {
    let _g = serial();
    assert!(audit_on(), "DENNO_Q4_PROFILE が立っていない");
    assert_eq!(live_bytes(), 0, "前のテストの合計が残っている");
    assert_eq!(experts_live_bytes(), 0);
    assert!(
        mine(&ledger_rows()).is_empty(),
        "前のテストの内訳が残っている: {:?}",
        mine(&ledger_rows())
    );
}

/// 合計は `usize::MAX` で飽和し、そこから全部返すと 0 に戻る。
#[test]
fn total_saturates_at_usize_max_then_resets() {
    let _g = serial();
    note_alloc(T_HUGE, usize::MAX);
    assert_eq!(live_bytes(), usize::MAX);
    // さらに足しても回り込まない (飽和)。
    note_alloc(T_A, 4096);
    assert_eq!(live_bytes(), usize::MAX, "飽和せず回り込んだ");
    // expert 分も独立に飽和する。
    note_alloc(TAG_EXPERTS, usize::MAX);
    note_alloc(TAG_EXPERTS, 1);
    assert_eq!(experts_live_bytes(), usize::MAX);

    note_free(T_HUGE, usize::MAX);
    note_free(T_A, 4096);
    assert_eq!(live_bytes(), 0, "巨大な値を返した後に 0 へ戻らない");
    note_free(TAG_EXPERTS, usize::MAX);
    note_free(TAG_EXPERTS, 1);
    assert_eq!(experts_live_bytes(), 0, "引きすぎで回り込んだ");
}

/// 引きすぎは何度でも 0 で止まる (0 を通り越して `usize::MAX` へ行かない)。
#[test]
fn repeated_over_free_stays_at_zero() {
    let _g = serial();
    note_alloc(T_A, 1000);
    for _ in 0..3 {
        note_free(T_A, 1000);
        assert_eq!(live_bytes(), 0, "2 回目以降の解放で回り込んだ");
    }
    // 何も確保していない状態から巨大値を引いても 0。
    note_free(T_B, usize::MAX);
    assert_eq!(live_bytes(), 0);
    note_free(TAG_EXPERTS, usize::MAX);
    assert_eq!(experts_live_bytes(), 0);
}

/// `signed_delta` は `usize` の全範囲で i64 に飽和する (task 3107 の修正)。
///
/// 修正前は `cur as i64 - prev as i64` で、debug では overflow panic、
/// release では符号が反転した値 (`usize::MAX - 0` が -1) になっていた。
#[test]
fn signed_delta_is_exact_then_saturating() {
    assert_eq!(signed_delta(0, 0), 0);
    assert_eq!(signed_delta(10, 4), 6);
    assert_eq!(signed_delta(4, 10), -6);
    // i64 に収まる範囲は厳密。
    assert_eq!(signed_delta(1 << 62, 0), 1i64 << 62);
    assert_eq!(signed_delta(0, 1 << 62), -(1i64 << 62));
    // i64 を超える差は飽和する (符号は向きのまま)。
    assert_eq!(signed_delta(usize::MAX, 0), i64::MAX, "正の差が飽和しない");
    assert_eq!(signed_delta(0, usize::MAX), i64::MIN, "負の差が飽和しない");
    assert_eq!(signed_delta(usize::MAX, usize::MAX), 0);
    // 両方が i64 を超えても差は小さい (以前は cast で符号が壊れた)。
    assert_eq!(signed_delta(usize::MAX, usize::MAX - 7), 7);
}

/// 台帳の合計と dev の総量が `usize::MAX` 級でも表が回り込まない。
#[test]
fn table_lines_saturate_with_huge_rows() {
    let rows = [(T_A, 1usize, usize::MAX), (T_B, 1usize, usize::MAX)];
    let lines = table_lines("huge", Some((0, usize::MAX)), &rows);
    // 2^64-1 B の切り上げ MiB は 2^44。
    let mib_max = (usize::MAX >> 20) + 1;
    assert!(
        lines[0].contains(&format!("ledger {mib_max} MiB")),
        "合計が飽和していない: {:?}",
        lines[0]
    );
    assert!(
        lines[0].contains("residual 0 MiB"),
        "residual が負に回った: {:?}",
        lines[0]
    );
    let sum = lines.last().expect("sum 行");
    assert!(sum.contains(&format!("{mib_max} MiB")), "{sum:?}");
    // dev 不明でも同じ入力で桁が落ちない。
    let none = table_lines("huge", None, &rows);
    assert!(none[0].contains(&format!("ledger {mib_max} MiB")), "{none:?}");
}

/// 飽和した合計でも 1 行の整形が panic しない (差分は i64 に飽和)。
#[test]
fn invariant_line_survives_saturated_totals() {
    let small = InvariantSnap::from_rows(0, 0, &[]);
    let huge = InvariantSnap::from_rows(usize::MAX, usize::MAX, &[]);
    let line = invariant_line(1, 28, Some(small), huge);
    assert!(line.contains("req=1 ctx=28"), "{line}");
    assert!(line.contains("d_live=+"), "{line}");
    assert!(line.contains("d_experts=+"), "{line}");
    // 逆向きは負。
    let back = invariant_line(2, 28, Some(huge), small);
    assert!(back.contains("d_live=-"), "{back}");
}

// ---------------------------------------------------------------------------
// ピーク水位の単調性と後始末
// ---------------------------------------------------------------------------

/// 窓の中のピークは下がらない。窓を開いた直後は 0 の控えで、閉じると消える。
#[test]
fn peak_watermark_is_monotone_and_cleared_on_close() {
    let _g = serial();
    note_alloc(T_WEIGHTS_RESIDENT, 100);
    let w = peak_window("t3107");
    // 開いた直後は 0 から (前の窓の控えを持ち越さない)。
    assert_eq!(peak_snapshot(), Some((0, Vec::new())), "窓が 0 から始まらない");

    let mut prev = 0usize;
    for (tag, bytes) in [(T_A, 10usize), (T_B, 30), (T_C, 5)] {
        note_alloc(tag, bytes);
        let (live, rows) = peak_snapshot().expect("窓が開いていない");
        assert!(live >= prev, "ピークが下がった: {prev} -> {live}");
        let sum: usize = rows.iter().map(|(_, _, b)| *b).sum();
        assert_eq!(live, sum, "控えた合計と内訳の合計が違う: {rows:?}");
        prev = live;
    }
    // 解放してもピークは下がらない (常駐 100 + 作業域 45 = 145 が最大)。
    note_free(T_C, 5);
    let (live, _) = peak_snapshot().expect("窓が開いていない");
    assert_eq!(live, 145, "ピークが最大値でない: {live}");
    assert!(live >= prev);

    drop(w);
    assert_eq!(peak_snapshot(), None, "窓を閉じても控えが残った");
    // 閉じた後の確保は控えない。
    note_alloc(T_A, 10_000);
    assert_eq!(peak_snapshot(), None);
    note_free(T_A, 10_000);
    note_free(T_WEIGHTS_RESIDENT, 100);
}

/// 常駐 100 B。ピークのテストで使うタグ (このファイルの prefix を付ける)。
const T_WEIGHTS_RESIDENT: &str = "t3107:resident";

/// 同じ高さのピークは先に控えた内訳を保つ (同値で上書きしない)。
#[test]
fn equal_peak_keeps_the_first_breakdown() {
    let _g = serial();
    let w = peak_window("t3107-eq");
    note_alloc(T_A, 100);
    note_free(T_A, 100);
    // 別のタグで同じ高さまで上げる: ピークは更新しない。
    note_alloc(T_B, 100);
    let (live, rows) = peak_snapshot().expect("窓が開いていない");
    assert_eq!(live, 100);
    assert!(
        rows.iter().any(|(t, _, b)| *t == T_A && *b == 100),
        "先に控えた内訳が消えた: {rows:?}"
    );
    assert!(
        !rows.iter().any(|(t, _, _)| *t == T_B),
        "同値で内訳が上書きされた: {rows:?}"
    );
    note_free(T_B, 100);
    drop(w);
}

/// 窓を開け直すと控えは 0 から始まる (前の窓のピークを持ち越さない)。
#[test]
fn reopened_window_starts_from_zero() {
    let _g = serial();
    note_alloc(T_A, 100);
    {
        let w = peak_window("t3107-first");
        note_alloc(T_B, 500);
        assert_eq!(peak_snapshot().map(|(l, _)| l), Some(600));
        drop(w);
    }
    assert_eq!(peak_snapshot(), None);
    {
        let _w = peak_window("t3107-second");
        assert_eq!(peak_snapshot(), Some((0, Vec::new())), "再開が 0 でない");
        note_alloc(T_C, 10);
        let (live, _) = peak_snapshot().expect("窓が開いていない");
        assert_eq!(live, 610, "再開後のピークが台帳の現在値でない: {live}");
    }
    note_free(T_C, 10);
    note_free(T_B, 500);
    note_free(T_A, 100);
}

// ---------------------------------------------------------------------------
// 並行増減
// ---------------------------------------------------------------------------

/// 8 スレッドが確保と解放を繰り返しても、最後は 0 に戻る (合計の取りこぼし無し)。
#[test]
fn concurrent_alloc_free_returns_to_zero() {
    let _g = serial();
    let threads = 8;
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || {
                for i in 0..200usize {
                    let b = (t + 1) * 4096 + i;
                    note_alloc(T_THREAD, b);
                    note_alloc(TAG_EXPERTS, b);
                    note_free(T_THREAD, b);
                    note_free(TAG_EXPERTS, b);
                }
            });
        }
    });
    assert_eq!(live_bytes(), 0, "並行の確保/解放で合計が残った");
    assert_eq!(experts_live_bytes(), 0, "expert 分が残った");
    assert!(
        mine(&ledger_rows()).is_empty(),
        "内訳が残った: {:?}",
        mine(&ledger_rows())
    );
}

/// 8 スレッドが同時に引きすぎても 0 で止まる (task 2502 の CAS の回帰)。
///
/// 以前は load -> min -> fetch_sub だったので、同時に引くと 0 を通り越して
/// `usize::MAX` 付近へ回り込んだ。
#[test]
fn concurrent_over_free_never_wraps() {
    let _g = serial();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..500 {
                    note_free(T_OVER, 4096);
                    note_free(TAG_EXPERTS, 4096);
                }
            });
        }
    });
    assert_eq!(live_bytes(), 0, "同時の引きすぎで回り込んだ");
    assert_eq!(experts_live_bytes(), 0, "expert 分が回り込んだ");
}

/// 確保を先に済ませ、複数スレッドで手分けして解放しても合計は 0 に戻る。
///
/// (確保と解放を同時に走らせると、先に走った解放が 0 で飽和して情報が落ちる
/// ため、ここでは「確保済みを並行に返す」形で会計の正確さだけを見る。)
#[test]
fn concurrent_frees_on_separate_threads_balance() {
    let _g = serial();
    let n = 400usize;
    for i in 0..n {
        note_alloc(T_A, 1024 + i);
    }
    std::thread::scope(|s| {
        for t in 0..4usize {
            s.spawn(move || {
                for i in (t..n).step_by(4) {
                    note_free(T_A, 1024 + i);
                }
            });
        }
    });
    assert_eq!(live_bytes(), 0, "交錯で合計が残った: {}", live_bytes());
    assert!(mine(&ledger_rows()).is_empty(), "内訳が残った");
}

// ---------------------------------------------------------------------------
// 作業域 (scratch) の予約会計
// ---------------------------------------------------------------------------

/// 予約の不足分は `need - reserved - free` で、全引数が極端でも溢れない。
#[test]
fn reserve_deficit_saturates_at_extremes() {
    assert_eq!(reserve_deficit(0, 0, 0), 0);
    assert_eq!(reserve_deficit(usize::MAX, 0, 0), usize::MAX);
    assert_eq!(reserve_deficit(usize::MAX, usize::MAX, 0), 0);
    assert_eq!(reserve_deficit(usize::MAX, 0, usize::MAX), 0);
    assert_eq!(reserve_deficit(usize::MAX, usize::MAX, usize::MAX), 0);
    // 予約済み + 空きが要求を超えても負にしない。
    assert_eq!(reserve_deficit(1, usize::MAX, usize::MAX), 0);
}

/// 0 バイトの予約は no-op (カウンタを動かさない)。
#[test]
fn zero_work_reserve_is_a_no_op() {
    let _g = serial();
    let base = reserved_work_bytes();
    let w = reserve_work_area(0);
    assert_eq!(w.bytes(), 0);
    assert!(w.report().is_empty());
    assert_eq!(reserved_work_bytes(), base, "0 の予約でカウンタが動いた");
    drop(w);
    assert_eq!(reserved_work_bytes(), base, "0 の解放でカウンタが動いた");
}

/// 入れ子の予約は積み上がり、解放で元の値に戻る (引きすぎない)。
#[test]
fn nested_work_reserves_return_to_the_base() {
    let _g = serial();
    let base = reserved_work_bytes();
    let a = reserve_work_area(1 << 20);
    assert_eq!(a.bytes(), 1 << 20);
    assert_eq!(reserved_work_bytes(), base + (1 << 20));
    let b = reserve_work_area(2 << 20);
    assert_eq!(reserved_work_bytes(), base + (3 << 20));
    // 内側から解放する。
    drop(b);
    assert_eq!(reserved_work_bytes(), base + (1 << 20), "内側の解放が合わない");
    drop(a);
    assert_eq!(reserved_work_bytes(), base, "外側の解放が合わない");
}

/// 並行に予約して解放しても、カウンタは元の値に戻る (回り込まない)。
#[test]
fn concurrent_work_reserves_return_to_the_base() {
    let _g = serial();
    let base = reserved_work_bytes();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..50 {
                    let w = reserve_work_area(4 << 20);
                    drop(w);
                }
            });
        }
    });
    assert_eq!(
        reserved_work_bytes(),
        base,
        "並行の予約/解放でカウンタが残った"
    );
}

/// 確保失敗後の再試行は「1 回目だけ」「1 バイト以上空けたときだけ」。
#[test]
fn retry_after_fail_is_single_shot() {
    assert!(should_retry_after_fail(0, 1));
    assert!(!should_retry_after_fail(0, 0), "空けていないのに再試行");
    assert!(!should_retry_after_fail(1, 1024), "2 回目を再試行");
}

// ---------------------------------------------------------------------------
// 後始末 (clean reset)
// ---------------------------------------------------------------------------

/// 作業域タグの集合は重複なしで、常駐タグは含まない。
#[test]
fn scratch_tag_set_is_disjoint_from_residents() {
    let mut seen = std::collections::HashSet::new();
    for tag in SCRATCH_TAGS {
        assert!(seen.insert(tag), "重複したタグ: {tag}");
        assert!(is_scratch_tag(tag), "集合と判定がずれている: {tag}");
    }
    for tag in [TAG_WEIGHTS, TAG_EXPERTS, TAG_OTHER, "w:lm_head"] {
        assert!(!is_scratch_tag(tag), "常駐タグが作業域に入った: {tag}");
    }
    for tag in [TAG_ARENA, TAG_SEG, TAG_GEMV] {
        assert!(is_scratch_tag(tag), "{tag} が作業域でない");
    }
}

/// 全部返したら台帳の行が消え、合計が 0 に戻る (返し忘れを検出できる形)。
#[test]
fn balanced_frees_remove_every_row() {
    let _g = serial();
    note_alloc(T_A, 1 << 20);
    note_alloc(T_B, 2 << 20);
    note_alloc(TAG_EXPERTS, 3 << 20);
    assert_eq!(mine(&ledger_rows()).len(), 2, "前提 (内訳 2 本)");
    note_free(T_A, 1 << 20);
    note_free(T_B, 2 << 20);
    note_free(TAG_EXPERTS, 3 << 20);
    assert_eq!(live_bytes(), 0);
    assert_eq!(experts_live_bytes(), 0);
    assert!(mine(&ledger_rows()).is_empty(), "0 バイトの行が残った");
}

/// 同じ作業域タグが複数行に分かれても、スナップショットは飽和して畳む。
#[test]
fn invariant_snapshot_folds_duplicate_scratch_rows() {
    let rows = [
        (TAG_ARENA, 1usize, usize::MAX),
        (TAG_ARENA, 1usize, 10usize),
        (TAG_WEIGHTS, 1usize, 500usize),
    ];
    let s = InvariantSnap::from_rows(usize::MAX, 0, &rows);
    let ia = SCRATCH_TAGS.iter().position(|t| *t == TAG_ARENA).unwrap();
    assert_eq!(s.scratch_tags[ia], usize::MAX, "重複行の畳み込みで回り込んだ");
    assert_eq!(s.scratch_total(), usize::MAX, "合計が飽和していない");
    assert_eq!(s.live, usize::MAX);
    // 常駐タグは scratch に入らない。
    assert_eq!(s.scratch, s.scratch_total());
    let empty = InvariantSnap::from_rows(0, 0, &[]);
    assert_eq!(empty.scratch_total(), 0);
    assert!(empty.scratch_tags.iter().all(|b| *b == 0));
}

/// 観測用の補助: このファイルのテストが台帳を 0 に戻したまま終わること。
#[test]
fn ledger_is_clean_at_the_end() {
    let _g = serial();
    assert_eq!(live_bytes(), 0);
    assert!(mine(&ledger_rows()).is_empty());
    // 予約カウンタの読み出しは値を変えない (同じ値を 2 回読む)。
    let a = reserved_work_bytes();
    assert_eq!(a, reserved_work_bytes());
}
