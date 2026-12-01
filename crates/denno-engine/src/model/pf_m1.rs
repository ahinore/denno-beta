//! task 3711: turn2 (19 トークン) の prefill で **CPU に残したミス expert** を回す
//! m=1 の IQ 系 GEMV を速くするゲートと、その経路の台帳。
//!
//! # 背景 (P3641 / P3676 / P3671 の実測)
//!
//! turn2 の `experts` 段は 86-88 ms で、その 96% が `cpu_miss` (VRAM に載らない
//! expert を CPU で回す時間)。ミスは 1 層あたり約 18 本、重みは 1 本 2.0 MB で、
//! 合計 1.77 GB を 14 スレッドで読む。実測 79 ms = 22.4 GB/s に対し、同じ
//! プロセスの素の読みは 36.6 GB/s (61%)。ミスの行数は 1 本あたり 0.5 行
//! (= ほぼ m=1) なので、ミス経路の本体は **m=1 の IQ 系 GEMV** である。
//!
//! 実経路は `gemm_rows` -> `gemm_iq_z` (AVX-512) を通るが、このカーネルは
//! `tile[2][20]` (40 ZMM) を確保するので m=1 ではレジスタに収まらずスタックへ
//! 落ちる。m=1 専用の [`crate::model::moe_expert`] の `gemm_iq_z_m1` は
//! タイル配列を持たず、`R` 行を同時に回して x のロードを共有する。
//!
//! # ゲート
//!
//! - `DENNO_PF_MISS_CPU2` (既定 off): m=1 の IQ 系タスクを専用カーネルで回す。
//!   値は `gemm_iq_z` の m=1 とビット一致 (レーンの累積順と横加算の木が同じ)。
//! - `DENNO_PF_MISS_CPU2_R` (既定 4、`=2` で 2 行同時)。
//! - `DENNO_PF_MISS_LEDGER` (既定 off): 台帳 (`[pf-m1]` 行)。
//! - `DENNO_PF_MISS_PROBE` (既定 off): 同じプロセスで**素の読み**の帯域を測る
//!   (`[pf-m1-probe]` 行)。台帳の GB/s の分母。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// m=1 専用カーネルを使うゲート。
pub const CPU2_ENV: &str = "DENNO_PF_MISS_CPU2";
/// 同時に回す行数 (`2` または `4`)。
pub const CPU2_R_ENV: &str = "DENNO_PF_MISS_CPU2_R";
/// 台帳 (`[pf-m1]`) のゲート。
pub const LEDGER_ENV: &str = "DENNO_PF_MISS_LEDGER";
/// 素の読みの帯域を測るプローブのゲート。
pub const PROBE_ENV: &str = "DENNO_PF_MISS_PROBE";

/// 真値の解釈 (純関数)。明示的な真値だけ on (既定 off)。
pub fn on_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("on") | Some("true") | Some("yes")
    )
}

fn env_on(name: &str) -> bool {
    let v = std::env::var(name).ok();
    on_from_value(v.as_deref())
}

/// 真値の解釈のうち、**既定 on** のゲート用 (`0` / `off` / `false` / `no` だけ off)。
pub fn off_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0") | Some("off") | Some("false") | Some("no")
    )
}

/// 小さい m の専用カーネルを使うか (既定 on)。
#[inline]
pub fn cpu2_on() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !off_from_value(std::env::var(CPU2_ENV).ok().as_deref()))
}

/// 同時に回す行数 (既定 2)。テストからも差し替えられるようにしておく。
#[inline]
pub fn cpu2_rows() -> usize {
    match R_OVERRIDE.load(Ordering::Relaxed) {
        2 => return 2,
        4 => return 4,
        _ => {}
    }
    static R: OnceLock<usize> = OnceLock::new();
    *R.get_or_init(|| match std::env::var(CPU2_R_ENV).ok().as_deref() {
        Some("4") => 4,
        _ => 2,
    })
}

/// 台帳を積むか。
#[inline]
pub fn ledger_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on(LEDGER_ENV))
}

/// 素の読みのプローブを回すか。
#[inline]
pub fn probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on(PROBE_ENV))
}

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
static OVERRIDE: AtomicU64 = AtomicU64::new(0);
/// テスト用の行数上書き (0 = env を見る)。
static R_OVERRIDE: AtomicU64 = AtomicU64::new(0);

/// テスト専用: ゲートを強制する (`None` で env 読みに戻す)。
#[cfg(test)]
pub fn set_cpu2_for_test(v: Option<bool>) {
    OVERRIDE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// テスト専用: 行数を強制する (`None` で env 読みに戻す)。
#[cfg(test)]
pub fn set_rows_for_test(v: Option<usize>) {
    R_OVERRIDE.store(v.unwrap_or(0) as u64, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// 台帳
// ---------------------------------------------------------------------------

/// m=1 専用カーネルで回したタスク数 (**ゲートに関係なく数える** = 分岐の証拠)。
static M1_TASKS: AtomicU64 = AtomicU64::new(0);
/// m=1 専用カーネルが計算した行数。
static M1_ROWS: AtomicU64 = AtomicU64::new(0);
/// 従来カーネルで回したタスク数。
static OLD_TASKS: AtomicU64 = AtomicU64::new(0);
/// 従来カーネルが計算した行数。
static OLD_ROWS: AtomicU64 = AtomicU64::new(0);
/// 台帳が見た重みのバイト数。
static BYTES: AtomicU64 = AtomicU64::new(0);
/// ミス仕事を実行したスレッドのビットマスク (スレッドごとに 1 ビット)。
static THREAD_MASK: AtomicU64 = AtomicU64::new(0);
/// 台帳が見たタスクの実行時間の和 (スレッド時間、ns)。
static WORK_NS: AtomicU64 = AtomicU64::new(0);

/// m=1 経路が発火した回数 (テスト・診断用)。
#[inline]
pub fn m1_fired() -> u64 {
    M1_TASKS.load(Ordering::Relaxed)
}

thread_local! {
    /// スレッドごとのビット位置 (0..64)。64 本目以降は 63 に丸める。
    static SLOT: std::cell::Cell<u8> = const { std::cell::Cell::new(u8::MAX) };
}

/// このスレッドのビット位置 (初回に 1 回だけ確保する)。
fn slot() -> u8 {
    SLOT.with(|c| {
        let v = c.get();
        if v != u8::MAX {
            return v;
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed).min(63) as u8;
        c.set(n);
        n
    })
}

/// 1 タスクぶんの台帳 (`m1` = 専用カーネルで回したか)。
///
/// 積算は `ledger_on()` のときだけ。呼び出し側は「1 回の `gemm_rows`」= 1 タスク。
#[inline]
pub fn note_task(m1: bool, rows: usize, bytes: usize, ns: u64) {
    if m1 {
        M1_TASKS.fetch_add(1, Ordering::Relaxed);
        M1_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    } else {
        OLD_TASKS.fetch_add(1, Ordering::Relaxed);
        OLD_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    }
    if !ledger_on() {
        return;
    }
    BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    WORK_NS.fetch_add(ns, Ordering::Relaxed);
    THREAD_MASK.fetch_or(1u64 << slot(), Ordering::Relaxed);
}

/// 台帳を 1 行にして返す (off または実績 0 なら `None`)。
pub fn line() -> Option<String> {
    if !ledger_on() {
        return None;
    }
    let tasks = M1_TASKS.load(Ordering::Relaxed) + OLD_TASKS.load(Ordering::Relaxed);
    if tasks == 0 {
        return None;
    }
    let bytes = BYTES.load(Ordering::Relaxed);
    let ns = WORK_NS.load(Ordering::Relaxed);
    let mask = THREAD_MASK.load(Ordering::Relaxed);
    let gbs = if ns > 0 {
        bytes as f64 / (ns as f64 / 1e9) / 1e9
    } else {
        0.0
    };
    Some(format!(
        "[pf-m1] tasks={tasks} m1_tasks={} m1_rows={} old_tasks={} old_rows={} \
         bytes={:.1}MB threads={} work={:.1}ms per_thread_GBs={gbs:.2}",
        M1_TASKS.load(Ordering::Relaxed),
        M1_ROWS.load(Ordering::Relaxed),
        OLD_TASKS.load(Ordering::Relaxed),
        OLD_ROWS.load(Ordering::Relaxed),
        bytes as f64 / 1e6,
        mask.count_ones(),
        ns as f64 / 1e6,
    ))
}

/// 1 リクエストぶんの台帳を返して積算を 0 に戻す (台帳 off なら空)。
///
/// `[pf-host]` (ホスト台帳) と同じ窓で呼ぶ。`m1_tasks` が 0 なら
/// m=1 専用カーネルが 1 度も発火していない (= ゲートが届いていないか形が違う)。
#[must_use]
pub fn report(tag: &str, tok: usize) -> Vec<String> {
    let l = line();
    reset();
    match l {
        Some(l) => vec![format!(
            "[pf-m1] {tag} tok={tok} {}",
            l.trim_start_matches("[pf-m1] ").trim()
        )],
        None => Vec::new(),
    }
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn reset() {
    for c in [
        &M1_TASKS,
        &M1_ROWS,
        &OLD_TASKS,
        &OLD_ROWS,
        &BYTES,
        &THREAD_MASK,
        &WORK_NS,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

/// テスト用: 台帳の現在値 `(m1_tasks, m1_rows, old_tasks, old_rows, bytes, threads)`。
#[cfg(test)]
pub fn counters() -> (u64, u64, u64, u64, u64, u32) {
    (
        M1_TASKS.load(Ordering::Relaxed),
        M1_ROWS.load(Ordering::Relaxed),
        OLD_TASKS.load(Ordering::Relaxed),
        OLD_ROWS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        THREAD_MASK.load(Ordering::Relaxed).count_ones(),
    )
}

// ---------------------------------------------------------------------------
// 素の読みのプローブ
// ---------------------------------------------------------------------------

/// `bytes` を **1 スレッド**で読んで GB/s を返す (ページキャッシュ / mmap の素の帯域)。
///
/// 8 バイトずつ 64 バイトおきに読んで足すだけ。値は使わない
/// (`black_box` で消されないようにする)。ミス経路の 1 スレッドあたりの
/// 上限を測るのが目的 (ミス経路の実測は `per_thread_GBs`)。
pub fn plain_read_gbs(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let t = std::time::Instant::now();
    let mut s = 0u64;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let v = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        s = s.wrapping_add(v);
        i += 64;
    }
    std::hint::black_box(s);
    let dt = t.elapsed().as_secs_f64();
    if dt <= 0.0 {
        0.0
    } else {
        bytes.len() as f64 / dt / 1e9
    }
}

/// プローブの 1 行 (`bytes` は読んだ量)。
pub fn probe_line(gbs: f64, bytes: usize) -> String {
    format!(
        "[pf-m1-probe] plain_read={gbs:.2} GB/s over {:.2} MB threads=1",
        bytes as f64 / 1e6
    )
}

/// 同じプロセスの**素の読み**を 1 回だけ測って stderr へ出す (プローブ on のとき)。
///
/// `blocks` はミス経路が実際に読んでいる重み (1 expert の行列 = 実形 0.6 MB)。
/// 先頭 4 MiB までを 1 スレッドで読む。**この大きさは L2/L3 に載る**ので、出る値は
/// 「同じプロセスの上限」であって DRAM の床ではない (lab t3711c は 14.4 GB/s)。
/// DRAM の床と比べるときは台帳の `per_thread_GBs` と並べないこと。
pub fn maybe_probe(blocks: &[u8]) {
    if !probe_on() {
        return;
    }
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    let n = blocks.len().min(4 << 20);
    let gbs = plain_read_gbs(&blocks[..n]);
    eprintln!("{}", probe_line(gbs, n));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        crate::model::moe_expert::moe_test_lock()
    }

    #[test]
    fn on_from_value_is_strict() {
        assert!(!on_from_value(None));
        assert!(!on_from_value(Some("")));
        assert!(!on_from_value(Some("0")));
        assert!(!on_from_value(Some("off")));
        assert!(on_from_value(Some("1")));
        assert!(on_from_value(Some(" TRUE ")));
        assert!(on_from_value(Some("on")));
    }

    #[test]
    fn cpu2_gate_override_works() {
        let _g = lock();
        set_cpu2_for_test(Some(false));
        assert!(!cpu2_on(), "off に固定したのに on");
        set_cpu2_for_test(Some(true));
        assert!(cpu2_on(), "on に固定したのに off");
        set_cpu2_for_test(None);
        // 既定 on (lab t3711c で採否 yes)。
        assert!(cpu2_on(), "env 未設定で既定 off になっている");
        assert!(off_from_value(Some("0")), "`0` で戻せない");
        assert!(off_from_value(Some(" OFF ")), "`off` で戻せない");
        assert!(!off_from_value(None), "未設定を off と読んでいる");
        assert!(!off_from_value(Some("1")), "`1` を off と読んでいる");
    }

    #[test]
    fn cpu2_rows_default_is_two() {
        let _g = lock();
        set_rows_for_test(None);
        assert_eq!(cpu2_rows(), 2, "既定の行数が 2 でない");
        set_rows_for_test(Some(4));
        assert_eq!(cpu2_rows(), 4);
        set_rows_for_test(None);
    }

    #[test]
    fn ledger_counts_m1_and_old_separately() {
        let _g = lock();
        reset();
        note_task(true, 64, 70_400, 1_000_000);
        note_task(false, 64, 70_400, 2_000_000);
        let (m1t, m1r, ot, or, bytes, _thr) = counters();
        assert_eq!((m1t, m1r, ot, or), (1, 64, 1, 64), "区分けが違う");
        if ledger_on() {
            assert_eq!(bytes, 140_800);
            assert!(line().is_some(), "on なのに台帳の行が無い");
        }
        reset();
        assert_eq!(counters().0, 0, "reset で 0 に戻っていない");
    }

    #[test]
    fn plain_read_probe_measures_something() {
        let buf = vec![0u8; 32 * 1024 * 1024];
        let gbs = plain_read_gbs(&buf);
        assert!(gbs > 0.0, "素の読みの帯域が 0");
        assert!(probe_line(gbs, buf.len()).contains("plain_read="));
    }
}
