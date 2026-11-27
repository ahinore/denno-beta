//! task 2134: `mem_audit` の会計・書式・溢れ無しの境界テスト (公開 API のみ)。
//!
//! 観点:
//! - 空の台帳 (行 0 本) と 0 バイトの記帳・行の扱い。
//! - 数 GiB 級の合計でも溢れず、MiB 変換が切り上げで単調なこと。
//! - `ledger_rows` の並び (バイト数降順 -> 同値はタグ名昇順) と、
//!   `table_lines` の書式が入力に対して決定的なこと。
//! - 表の行にホスト名・パス・IP・メールが漏れないこと。
//!
//! CPU-only・GPU 不要・外部モデル不要。台帳はプロセス全体の static なので、
//! このファイル内では [`serial`] で直列化し、各テストの先頭で合計を 0 に戻す。
//! タグ別の内訳は `DENNO_Q4_PROFILE` が要るため、このバイナリでは
//! 最初の [`serial`] で env を立てる (子プロセスを作らないので他へ影響しない)。

use std::sync::{Mutex, MutexGuard, Once};

use denno_engine::mem_audit::{
    audit_on, experts_live_bytes, ledger_rows, live_bytes, note_alloc, note_free, table_lines,
    TAG_EXPERTS, TAG_OTHER,
};

/// 台帳 static を触るテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// 計測を ON にする (`audit_on` の `OnceLock` より前に 1 回だけ)。
static ENV: Once = Once::new();

/// 台帳 static を触るテスト用の guard。取った時点で合計を 0 に揃える。
fn serial() -> MutexGuard<'static, ()> {
    ENV.call_once(|| std::env::set_var("DENNO_Q4_PROFILE", "1"));
    let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    note_free(TAG_OTHER, live_bytes());
    note_free(TAG_EXPERTS, experts_live_bytes());
    clear_mine();
    g
}

/// このファイル専用のタグ (他テストの行と混ざらないようにする)。
const T_ZERO: &str = "t2134:zero";
const T_G1: &str = "t2134:g1";
const T_G2: &str = "t2134:g2";
const T_G3: &str = "t2134:g3";
const T_SMALL: &str = "t2134:small";
const T_MID_A: &str = "t2134:mid_a";
const T_MID_B: &str = "t2134:mid_b";
const T_BIG: &str = "t2134:big";

/// このファイルのタグだけを抜き出す (`ledger_rows` は全体を返す)。
fn mine(rows: &[(&'static str, usize, usize)]) -> Vec<(&'static str, usize, usize)> {
    rows.iter()
        .filter(|(t, _, _)| t.starts_with("t2134:"))
        .copied()
        .collect()
}

/// このファイルが足した内訳を 0 に戻す (前のテストが panic しても残らない)。
fn clear_mine() {
    for (tag, _, bytes) in mine(&ledger_rows()) {
        note_free(tag, bytes);
    }
}

// ---------------------------------------------------------------------------
// 空の台帳 / 0 バイト
// ---------------------------------------------------------------------------

/// 行が 0 本でも summary と sum の 2 行を返し、すべて 0 になる。
#[test]
fn empty_ledger_table_has_zero_rows() {
    let _g = serial();
    assert_eq!(live_bytes(), 0);

    let lines = table_lines("empty", None, &[]);
    assert_eq!(lines.len(), 2, "summary + sum の 2 行: {lines:?}");
    assert!(
        lines[0].contains("ledger 0 MiB (0 本)"),
        "空台帳の合計が 0 でない: {:?}",
        lines[0]
    );
    assert!(lines[1].contains("0 本"), "{:?}", lines[1]);
    assert!(lines[1].contains("0 MiB"), "{:?}", lines[1]);

    // デバイス既知でも同じ (residual は 0 に飽和)。
    let dev = table_lines("empty", Some((0, 0)), &[]);
    assert!(dev[0].contains("dev used 0 MiB"), "{dev:?}");
    assert!(dev[0].contains("residual 0 MiB"), "{dev:?}");
}

/// 0 バイトの記帳は合計を動かさず、内訳の行にも出ない (b > 0 で絞る)。
#[test]
fn zero_byte_entries_are_counted_but_never_rows() {
    let _g = serial();
    assert_eq!(live_bytes(), 0);

    note_alloc(T_ZERO, 0);
    assert_eq!(live_bytes(), 0, "0 バイトで合計が動いた");
    assert_eq!(experts_live_bytes(), 0);
    assert!(
        mine(&ledger_rows()).is_empty(),
        "0 バイトのタグが行に出た: {:?}",
        mine(&ledger_rows())
    );

    // 0 バイトを解放しても合計は 0 のまま (回り込まない)。
    note_free(T_ZERO, 0);
    assert_eq!(live_bytes(), 0);

    // 明示的に 0 バイト行を渡した場合: 本数は数え、MiB は 0。
    let rows = [(T_ZERO, 3usize, 0usize)];
    let lines = table_lines("zero", Some((100, 200)), &rows);
    assert!(lines[0].contains("ledger 0 MiB (3 本)"), "{:?}", lines[0]);
    assert!(lines[1].contains(T_ZERO), "{lines:?}");
    assert!(lines[1].contains("3 本"), "{:?}", lines[1]);
    assert!(lines[1].contains("0 MiB"), "{:?}", lines[1]);
    assert!(lines[2].contains("0 MiB"), "{:?}", lines[2]);
}

// ---------------------------------------------------------------------------
// 数 GiB 級の合計 (溢れ無し)
// ---------------------------------------------------------------------------

/// 8 GiB を 3 本 (24 GiB) 記帳しても合計・内訳が一致し、解放で 0 に戻る。
#[test]
fn multi_gib_totals_do_not_overflow() {
    let _g = serial();
    let gib = 1usize << 30;
    let eight = 8 * gib;

    note_alloc(T_G1, eight);
    note_alloc(T_G2, eight);
    note_alloc(T_G3, eight);
    note_alloc(TAG_EXPERTS, eight);

    assert_eq!(
        live_bytes(),
        32 * gib,
        "24 GiB (内訳 3 本) + 8 GiB (expert) の合計が合わない"
    );
    assert_eq!(experts_live_bytes(), eight, "expert 分が合わない");

    let rows = mine(&ledger_rows());
    assert_eq!(rows.len(), 3, "内訳の本数: {rows:?}");
    for (tag, count, bytes) in &rows {
        assert_eq!(*count, 1, "{tag} の本数");
        assert_eq!(*bytes, eight, "{tag} のバイト数");
    }

    // 表は生バイトを 1 回だけ MiB に切り上げる。24 GiB = 24576 MiB。
    let lines = table_lines("multi", Some((0, 1024)), &rows);
    assert!(
        lines[0].contains("ledger 24576 MiB (3 本)"),
        "24 GiB が 24576 MiB でない: {:?}",
        lines[0]
    );
    assert!(
        lines[0].contains("residual 0 MiB"),
        "台帳 > デバイスで residual が負に回った: {:?}",
        lines[0]
    );
    let sum = lines.last().expect("sum 行");
    assert!(sum.contains("sum"), "{sum:?}");
    assert!(sum.contains("24576 MiB"), "{sum:?}");

    for tag in [T_G1, T_G2, T_G3] {
        note_free(tag, eight);
    }
    note_free(TAG_EXPERTS, eight);
    assert_eq!(live_bytes(), 0, "解放後に合計が残った");
    assert_eq!(experts_live_bytes(), 0);
    assert!(
        mine(&ledger_rows()).is_empty(),
        "解放後に 0 バイト行が残った"
    );
}

/// MiB 変換は切り上げで単調。GiB/TiB 級でも桁が落ちない。
#[test]
fn large_byte_counts_keep_mib_monotonic() {
    let gib = 1usize << 30;
    let tib = 1usize << 40;
    let cases = [
        (0usize, 0usize),
        (1, 1),
        (1 << 20, 1),
        ((1 << 20) + 1, 2),
        (gib, 1024),
        (gib + 1, 1025),
        (tib, 1024 * 1024),
    ];
    let mut prev = 0usize;
    for (bytes, want_mib) in cases {
        let rows = [(T_G1, 1usize, bytes)];
        let lines = table_lines("mib", None, &rows);
        assert!(
            lines[0].contains(&format!("ledger {want_mib} MiB")),
            "{bytes} B が {want_mib} MiB でない: {:?}",
            lines[0]
        );
        assert!(want_mib >= prev, "MiB 変換が単調でない");
        prev = want_mib;
    }
}

// ---------------------------------------------------------------------------
// 並び (決定的) と書式
// ---------------------------------------------------------------------------

/// 内訳はバイト数降順、同値はタグ名昇順。2 回呼んでも同じ。
#[test]
fn ledger_rows_sort_is_deterministic_with_ties() {
    let _g = serial();
    let mib = 1usize << 20;

    note_alloc(T_SMALL, mib);
    note_alloc(T_BIG, 5 * mib);
    note_alloc(T_MID_B, 3 * mib);
    note_alloc(T_MID_A, 3 * mib);

    let a = mine(&ledger_rows());
    let b = mine(&ledger_rows());
    assert_eq!(a, b, "同じ台帳で並びが変わった");

    let order: Vec<&'static str> = a.iter().map(|(t, _, _)| *t).collect();
    assert_eq!(
        order,
        vec![T_BIG, T_MID_A, T_MID_B, T_SMALL],
        "バイト数降順 -> タグ名昇順になっていない"
    );
    assert_eq!(a[0].2, 5 * mib);
    assert_eq!(a[1].2, a[2].2, "同値ケースの前提が崩れた");

    for tag in [T_SMALL, T_BIG, T_MID_B, T_MID_A] {
        note_free(tag, ledger_bytes(tag, &a));
    }
    assert!(mine(&ledger_rows()).is_empty(), "解放後に行が残った");
}

/// 上のテストで使うタグのバイト数を引く (見つからなければ 0)。
fn ledger_bytes(tag: &str, rows: &[(&'static str, usize, usize)]) -> usize {
    rows.iter().find(|(t, _, _)| *t == tag).map_or(0, |r| r.2)
}

/// 行と summary の書式を固定する (同じ入力 -> バイト単位で同じ出力)。
#[test]
fn table_lines_format_is_exact_and_stable() {
    let rows = [(T_G1, 2usize, 3usize << 20)];
    let a = table_lines("fmt", Some((512, 1024)), &rows);
    let b = table_lines("fmt", Some((512, 1024)), &rows);
    assert_eq!(a, b, "同じ入力で出力が変わった");
    assert_eq!(a.len(), 3, "summary + 1 行 + sum: {a:?}");

    assert_eq!(
        a[0],
        "[mem-audit] fmt: dev used 512 MiB / free 512 MiB / total 1024 MiB, \
         ledger 3 MiB (2 本), residual 509 MiB (context + JIT + 断片)"
    );
    // 行の桁 (タグ 16 幅 / 本数 6 幅 / MiB 8 幅) を固定する。
    assert_eq!(
        a[1],
        format!("[mem-audit]   {:<16} {:>6} 本 {:>8} MiB", T_G1, 2, 3)
    );
    assert_eq!(
        a[2],
        format!("[mem-audit]   {:<16} {:>6} 本 {:>8} MiB", "sum", 2, 3)
    );

    // デバイス不明の書式も固定。
    let none = table_lines("nodev", None, &rows);
    assert_eq!(none[0], "[mem-audit] nodev: dev 不明, ledger 3 MiB (2 本)");
}

// ---------------------------------------------------------------------------
// ホスト / パス / IP の漏れ無し
// ---------------------------------------------------------------------------

/// 表のどの行にもホスト名・パス・IP・メール・URL が出ない。
#[test]
fn table_lines_leak_no_host_or_path() {
    let _g = serial();
    let mib = 1usize << 20;
    note_alloc(T_G1, 4 * mib);
    note_alloc(T_G2, 2 * mib);

    let rows = mine(&ledger_rows());
    assert!(!rows.is_empty(), "漏れ検査の前提 (行が空)");

    // 検査語は分割して組み立てる (このファイル自体にパス/IP/ホスト名を残さない)。
    let forbidden: Vec<String> = vec![
        format!("{}{}", "/", "home"),
        format!("{}{}", "/", "tmp"),
        format!("{}{}", "/", "work"),
        format!("{}{}", "/", "root"),
        "\\".into(),
        "@".into(),
        format!("{}{}", "http", "://"),
        format!("{}{}", "https", "://"),
        format!("{}{}", "local", "host"),
        format!("{}{}", "127.0.", "0.1"),
        "::1".into(),
        format!("{}{}", ".", "local"),
        format!("{}{}", "ssh", "://"),
    ];
    let mut lines = table_lines("leak", Some((1024, 2048)), &rows);
    lines.extend(table_lines("leak", None, &rows));
    for line in &lines {
        for bad in &forbidden {
            assert!(
                !line.contains(bad.as_str()),
                "{bad:?} が表の行に漏れた: {line:?}"
            );
        }
        // 行はこのファイルのタグか sum だけ (未知の混入を検出する)。
        if line.contains(" 本 ") {
            assert!(
                line.contains("t2134:") || line.contains("sum"),
                "未知の行: {line:?}"
            );
        }
    }

    note_free(T_G1, 4 * mib);
    note_free(T_G2, 2 * mib);
}

/// 計測 ON の前提が崩れていないこと (内訳が取れないと上 2 本が無意味になる)。
#[test]
fn audit_is_enabled_for_this_binary() {
    let _g = serial();
    assert!(audit_on(), "DENNO_Q4_PROFILE が立っていない");
}
