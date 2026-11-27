//! task 2374: 送出ハブの購読者ライフサイクル / 容量境界 / 非ブロッキング性。
//!
//! `hub_stress_1199.rs` (容量・ドロップ会計・並行 publisher) と
//! `telemetry_edge_2064.rs` (フレーム順序・fan-out・EOF) を補完し、
//! 公開 API だけで次の境界を確かめる:
//!
//! - 送出中に購読者が動的に参加・離脱しても publisher は panic せず、
//!   `受信 + ドロップ = 送出` の会計が保たれる。各購読者が自分で受け取った
//!   列は送出順のまま (`pos` 昇順) で、二重配信も無い。
//! - 購読者が離脱して誰も読まなくなっても publisher は止まらず、溢れた分は
//!   ドロップ計上される (待たない)。
//! - アイドル時の `recv_global_timeout` は指定時間で速やかに `None` を返す
//!   (複数購読者の競合でも合計が膨らまない)。
//! - 容量境界 (`channel_cap - 1` / ちょうど / +1) でドロップ計上が正しい。
//! - 波 (wave) をまたいでも受信列は送出列と一致し、`pos` が連続する。
//!
//! ハブはプロセス全体で 1 本 (static) なので、このファイルのテストは
//! [`serial`] の Mutex で直列化する。各テストは開始時に溜まりを捨て、
//! `dropped()` は常に差分で見る。

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use denno_telemetry as telem;
use denno_telemetry::{ClientsGuard, Frame};

/// グローバルハブを共有するテストを直列化する。
static SERIAL: Mutex<()> = Mutex::new(());

/// 直列化ロック。前のテストが panic しても (poison でも) 取得できる。
fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// ハブに溜まっているフレームを全部取り出す (非ブロッキング)。
fn drain_all() -> Vec<Frame> {
    let mut out = Vec::new();
    while let Some(f) = telem::try_recv_nowait() {
        out.push(f);
    }
    out
}

/// テスト用にハブを有効化し、前のテストの残りを捨てる。
fn setup() {
    telem::set_enabled_for_tests(true);
    assert!(telem::enabled(), "テレメトリを有効化できていない");
    let _ = drain_all();
}

fn token(session: u32, pos: u32) -> Frame {
    Frame::Token {
        session,
        token: pos,
        pos,
    }
}

fn pos_of(frame: &Frame) -> u32 {
    match frame {
        Frame::Token { pos, .. } => *pos,
        other => panic!("想定外のフレーム: {other:?}"),
    }
}

/// 1 購読者ぶんの受信列を集める。`stop` が立つまで `timeout` 付きで読み続ける。
fn collect_subscriber(stop: &AtomicBool, timeout: Duration) -> Vec<Frame> {
    let mut got = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        if let Some(f) = telem::recv_global_timeout(timeout) {
            got.push(f);
        }
    }
    got
}

/// 送出中に購読者が参加・離脱しても publisher は panic せず、会計が合い、
/// 各購読者の受信列は送出順のまま (二重配信なし)。
#[test]
fn dynamic_subscriber_join_leave_while_publishing() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    // 容量の 2 倍を流し、途中で読まれない時間帯を作ってドロップも起こす。
    let total: u32 = (cap * 2) as u32;
    let d0 = telem::dropped();

    let received: Arc<Mutex<Vec<(usize, u32)>>> = Arc::new(Mutex::new(Vec::new()));
    let publishers_done = Arc::new(AtomicBool::new(false));

    std::thread::scope(|s| {
        let publisher = {
            let done = Arc::clone(&publishers_done);
            s.spawn(move || {
                for pos in 0..total {
                    telem::emit(token(11, pos));
                }
                done.store(true, Ordering::Relaxed);
            })
        };

        // 第 1 波: 2 人の購読者が参加し、少し読んでから離脱する。
        let stop_a = Arc::new(AtomicBool::new(false));
        let mut wave_a = Vec::new();
        for id in 0..2usize {
            let stop = Arc::clone(&stop_a);
            let received = Arc::clone(&received);
            wave_a.push(s.spawn(move || {
                let got = collect_subscriber(&stop, Duration::from_millis(1));
                let mut sink = received.lock().unwrap_or_else(|e| e.into_inner());
                for f in got {
                    sink.push((id, pos_of(&f)));
                }
            }));
        }
        // 少しだけ読ませてから離脱させる (参加 -> 離脱の境界を作る)。
        std::thread::sleep(Duration::from_millis(5));
        stop_a.store(true, Ordering::Relaxed);
        for h in wave_a {
            h.join().expect("購読者 (第 1 波) が panic した");
        }

        // 第 2 波: 別の購読者が参加し、publisher の終了まで読む。
        let stop_b = Arc::new(AtomicBool::new(false));
        let wave_b = {
            let stop = Arc::clone(&stop_b);
            let received = Arc::clone(&received);
            s.spawn(move || {
                let got = collect_subscriber(&stop, Duration::from_millis(1));
                let mut sink = received.lock().unwrap_or_else(|e| e.into_inner());
                for f in got {
                    sink.push((2usize, pos_of(&f)));
                }
            })
        };
        // publisher が終わるまで待ってから第 2 波を離脱させる。
        let deadline = Instant::now() + Duration::from_secs(10);
        while !publishers_done.load(Ordering::Relaxed) {
            assert!(Instant::now() < deadline, "publisher が終わらない");
            std::thread::sleep(Duration::from_millis(1));
        }
        stop_b.store(true, Ordering::Relaxed);
        wave_b.join().expect("購読者 (第 2 波) が panic した");
        publisher.join().expect("publisher が panic した");
    });

    let leftover = drain_all();
    let dropped = telem::dropped() - d0;
    let got = Arc::try_unwrap(received)
        .ok()
        .expect("Arc が残っている")
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());

    // 会計: 受信 (各購読者) + ドレイン + ドロップ = 送出。
    assert_eq!(
        got.len() as u64 + leftover.len() as u64 + dropped,
        total as u64,
        "受信 + ドレイン + ドロップ = 送出 が崩れた"
    );
    assert!(!got.is_empty(), "1 枚も受信できていない");

    // 二重配信なし (同一 pos が 2 回届いたら失敗)。
    let mut seen = std::collections::HashSet::new();
    for (_, pos) in &got {
        assert!(seen.insert(*pos), "pos {pos} が二重に届いた");
        assert!(*pos < total, "範囲外の pos: {pos}");
    }

    // 購読者ごとの受信列は送出順のまま (pos 昇順)。
    for id in 0..3usize {
        let mut last: Option<u32> = None;
        for (who, pos) in &got {
            if *who != id {
                continue;
            }
            if let Some(prev) = last {
                assert!(*pos > prev, "購読者 {id} の順序が崩れた: {prev} -> {pos}");
            }
            last = Some(*pos);
        }
    }

    // ドレイン後に残っていない。
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 購読者が離脱して誰も読まなくなっても publisher は止まらず、
/// 溢れた分はドロップ計上される。
#[test]
fn dropped_subscriber_does_not_stall_publisher() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    let d0 = telem::dropped();

    // 参加した購読者が数枚だけ読んで離脱する。
    let stop = Arc::new(AtomicBool::new(false));
    let early = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let got = collect_subscriber(&stop, Duration::from_millis(1));
            got.len()
        })
    };
    std::thread::sleep(Duration::from_millis(5));
    stop.store(true, Ordering::Relaxed);
    let early_count = early.join().expect("購読者が panic した");

    // 以降は読む相手が居ない。publisher は待たずに流し切る。
    let total = (cap * 3) as u64;
    let t = Instant::now();
    for i in 0..total {
        telem::emit(token(12, i as u32));
    }
    let elapsed = t.elapsed();

    let dropped = telem::dropped() - d0;
    let leftover = drain_all().len() as u64;
    assert_eq!(
        early_count as u64 + leftover + dropped,
        total,
        "受信 + ドレイン + ドロップ = 送出 が崩れた"
    );
    assert!(dropped > 0, "誰も読まないのにドロップが 0 (テストが弱い)");
    assert!(
        elapsed < Duration::from_secs(2),
        "購読者離脱後に publisher が待っている (推定: {elapsed:?})"
    );
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// アイドル時の `recv_global_timeout` は指定時間で速やかに `None` を返す。
/// 複数購読者が競合しても合計待ちが膨らまない。
#[test]
fn idle_timeout_recv_returns_promptly() {
    let _s = serial();
    setup();

    // 単発: 20ms 指定で 2 秒以内に None。
    let t = Instant::now();
    assert!(
        telem::recv_global_timeout(Duration::from_millis(20)).is_none(),
        "空のハブからフレームが返った"
    );
    let single = t.elapsed();
    assert!(
        single < Duration::from_secs(2),
        "単発のアイドル受信が戻らない (推定: {single:?})"
    );
    assert!(
        single >= Duration::from_millis(15),
        "timeout を待っていない: {single:?}"
    );

    // 複数購読者 (4 本) が同時に待っても、合計は 1 本ぶん + 余裕に収まる。
    const SUBS: usize = 4;
    let t = Instant::now();
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..SUBS {
            hs.push(s.spawn(|| telem::recv_global_timeout(Duration::from_millis(20)).is_none()));
        }
        for h in hs {
            assert!(h.join().expect("購読者が panic した"), "フレームが返った");
        }
    });
    let concurrent = t.elapsed();
    assert!(
        concurrent < Duration::from_secs(2),
        "{SUBS} 本のアイドル受信が戻らない (推定: {concurrent:?})"
    );

    // 無効時も timeout で戻り、フレームは出ない。
    telem::set_enabled_for_tests(false);
    let t = Instant::now();
    assert!(telem::recv_global_timeout(Duration::from_millis(10)).is_none());
    assert!(
        t.elapsed() < Duration::from_secs(2),
        "無効時の受信が戻らない (推定: {:?})",
        t.elapsed()
    );
    telem::set_enabled_for_tests(true);
}

/// 容量境界: `cap - 1` / ちょうど `cap` / `cap + 1` でドロップ計上が正しい。
#[test]
fn capacity_boundary_counts_exactly() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    let d0 = telem::dropped();

    // cap - 1 枚: 落ちない。
    for pos in 0..(cap as u32 - 1) {
        telem::emit(token(13, pos));
    }
    assert_eq!(telem::dropped(), d0, "cap-1 枚で落ちた");

    // ちょうど cap 枚: まだ落ちない。
    telem::emit(token(13, cap as u32 - 1));
    assert_eq!(telem::dropped(), d0, "ちょうど cap 枚で落ちた");

    // cap + 1 枚目: 1 枚だけ落ちる。
    telem::emit(token(13, cap as u32));
    assert_eq!(telem::dropped(), d0 + 1, "cap+1 枚目が落ちていない");

    // 受信は容量ぶん、pos は 0..cap の連続。
    let got = drain_all();
    assert_eq!(got.len(), cap, "受信枚数が容量と違う");
    for (i, f) in got.iter().enumerate() {
        assert_eq!(pos_of(f), i as u32, "受信 pos が連続でない");
    }
    assert_eq!(telem::dropped(), d0 + 1, "ドレインでドロップ計上が動いた");

    // 空になった直後の 1 枚は再び受け付けられる。
    telem::emit(token(13, cap as u32 + 1));
    assert_eq!(telem::dropped(), d0 + 1, "空にした直後の 1 枚が落ちた");
    assert_eq!(drain_all().len(), 1);
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 波をまたいでも受信列は送出列と一致し、`pos` が連続する。
/// 波の間に購読者の参加・離脱 (ClientsGuard) を挟んでも順序は乱れない。
#[test]
fn sequence_ordering_holds_across_waves() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    // 各波は容量内に収め、波ごとに全部読み切る (ドロップを挟まない)。
    let waves = [cap / 4, 1, cap / 2, cap - 1];
    let mut expected_pos = 0u32;
    let mut total_sent = 0u64;
    let d0 = telem::dropped();

    for (w, &len) in waves.iter().enumerate() {
        // 波の境目で購読者数が増減する (参加 -> 離脱 -> 参加)。
        let guard = ClientsGuard::new((w % 2) + 1);
        assert!(
            telem::has_clients(),
            "購読者が居るのに has_clients() が false"
        );

        let before = telem::dropped();
        for _ in 0..len {
            telem::emit(token(14, expected_pos));
            expected_pos += 1;
        }
        assert_eq!(telem::dropped(), before, "容量内の波でドロップした");

        let got = drain_all();
        assert_eq!(got.len(), len, "波 {w} の受信枚数が違う");
        for (i, f) in got.iter().enumerate() {
            assert_eq!(
                pos_of(f),
                total_sent as u32 + i as u32,
                "波 {w} の受信順が送出順と違う"
            );
        }
        total_sent += len as u64;
        drop(guard);
    }

    assert_eq!(telem::dropped(), d0, "容量内なのにドロップが動いた");
    assert_eq!(expected_pos as u64, total_sent, "送出台数が合わない");
    assert_eq!(telem::clients(), 0, "ClientsGuard が戻していない");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 離脱した購読者が読み残した分も、次の購読者が順序どおり引き継げる。
#[test]
fn join_after_leave_resumes_in_order() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    // 前の購読者が半分だけ読んで離脱する。
    let d0 = telem::dropped();
    for pos in 0..(cap as u32) {
        telem::emit(token(15, pos));
    }
    let mut got = Vec::new();
    for _ in 0..(cap / 2) {
        let f = telem::recv_global_timeout(Duration::from_millis(5)).expect("取り出せない");
        got.push(pos_of(&f));
    }

    // 新しい購読者が参加し、残りを読み切る。
    let guard = ClientsGuard::new(1);
    assert_eq!(telem::clients(), 1);
    while let Some(f) = telem::recv_global_timeout(Duration::from_millis(5)) {
        got.push(pos_of(&f));
    }
    drop(guard);

    assert_eq!(got.len(), cap, "受信枚数が容量と違う");
    for (i, pos) in got.iter().enumerate() {
        assert_eq!(*pos, i as u32, "引き継ぎで順序が乱れた");
    }
    assert_eq!(telem::dropped(), d0, "容量内なのにドロップした");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 参加・離脱を繰り返しても購読者数の記録とフレーム会計が保たれる。
#[test]
fn repeated_join_leave_keeps_accounting() {
    let _s = serial();
    setup();
    let d0 = telem::dropped();
    let total = Arc::new(AtomicUsize::new(0));

    for round in 0..8u32 {
        let guard = ClientsGuard::new((round % 3) as usize + 1);
        assert!(telem::clients() >= 1);

        // 各ラウンドで 16 枚だけ流して読み切る (溢れない)。
        for i in 0..16u32 {
            telem::emit(token(16 + round, i));
        }
        total.fetch_add(16, Ordering::Relaxed);
        let got = drain_all();
        assert_eq!(got.len(), 16, "ラウンド {round} の受信枚数が違う");
        for (i, f) in got.iter().enumerate() {
            assert_eq!(pos_of(f), i as u32, "ラウンド {round} の順序が乱れた");
        }
        drop(guard);
        assert_eq!(telem::clients(), 0, "ラウンド {round} で購読者数が戻らない");
    }

    assert_eq!(
        telem::dropped(),
        d0,
        "容量内なのにドロップが動いた (送出 {} 枚)",
        total.load(Ordering::Relaxed)
    );
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}
