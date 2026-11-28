//! task 2656: 複数セッションの混在送出・遅い購読者のドロップ・復帰の監査。
//!
//! `telemetry_hub_edge_2374.rs` (購読者ライフサイクル・容量境界) と
//! `hub_stress_1199.rs` (並行 publisher) を補完し、次を公開 API だけで確かめる:
//!
//! - **混在フレームの同一性**: 複数セッションのフレームをラウンドロビンで
//!   混ぜて流しても、受信列は送出列と 1 枚ずつ一致し、セッションごとの
//!   部分列は `pos` 昇順・欠落なしのまま。
//! - **遅い購読者のドロップ数が厳密**: 読まない間に容量を超えた分だけが
//!   落ちる (`送出 - 容量`)。途中まで読んでから溢れさせた場合は
//!   `送出 - 空き` が落ちる。1 枚の過不足も許さない。
//! - **復帰**: 溢れた後に読み切れば、次の送出は再び全て受理され、
//!   `dropped()` は動かない (恒久的な詰まりが無い)。
//! - **並行の会計**: 速い購読者と遅い購読者が同じハブを奪い合っても、
//!   `受信A + 受信B + 残り + ドロップ = 送出` が厳密に成立し、同じ
//!   フレームが 2 人に届かない。publisher は待たされず panic しない。
//!
//! ハブはプロセス全体で 1 本 (static) なので、このファイルのテストは
//! [`serial`] の Mutex で直列化する。`dropped()` は常に差分で見る。

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use denno_telemetry as telem;
use denno_telemetry::{ClientsGuard, Frame};

/// グローバルハブを共有するテストを直列化する。
static SERIAL: Mutex<()> = Mutex::new(());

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

/// 混在させるセッション数。
const SESSIONS: u32 = 4;

/// ラウンドロビンで `i` 番目に送るフレーム。セッションは `i % SESSIONS`、
/// セッション内の位置は `i / SESSIONS`。`token` は `pos` と別系列にして
/// フィールドの取り違えも検出できるようにする。
fn interleaved(i: u64) -> Frame {
    let session = (i % SESSIONS as u64) as u32;
    let pos = (i / SESSIONS as u64) as u32;
    Frame::Token {
        session,
        token: pos.wrapping_mul(7).wrapping_add(session),
        pos,
    }
}

/// 受信列が `interleaved(0..n)` と 1 枚ずつ一致することを確かめる。
fn assert_interleaved_exact(got: &[Frame], n: u64) {
    assert_eq!(got.len() as u64, n, "受信枚数が送出枚数と違う");
    for (i, f) in got.iter().enumerate() {
        assert_eq!(*f, interleaved(i as u64), "フレーム {i} が送出列と違う");
    }
}

/// セッションごとの部分列が `pos` 昇順・連続で、期待する枚数ちょうどか。
fn assert_per_session_contiguous(got: &[Frame], per_session: u32) {
    for session in 0..SESSIONS {
        let mut next = 0u32;
        for f in got {
            let Frame::Token {
                session: s,
                token,
                pos,
            } = f
            else {
                panic!("想定外のフレーム: {f:?}");
            };
            if *s != session {
                continue;
            }
            assert_eq!(*pos, next, "セッション {session} の pos が飛んだ/重複した");
            assert_eq!(
                *token,
                pos.wrapping_mul(7).wrapping_add(session),
                "セッション {session} の token が化けた"
            );
            next += 1;
        }
        assert_eq!(
            next, per_session,
            "セッション {session} の受信枚数が {per_session} でない"
        );
    }
}

/// 複数セッションを混在させても、容量内なら 1 枚も落ちず順序も崩れない。
#[test]
fn interleaved_multi_session_frames_keep_identity_and_order() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    // 容量ちょうどまで混在させる (セッション数で割り切れる枚数を選ぶ)。
    let total = (cap as u64 / SESSIONS as u64) * SESSIONS as u64;
    let per_session = (total / SESSIONS as u64) as u32;
    let d0 = telem::dropped();

    // 2 人の購読者が居る状態で流す (lazy 経路を挟んでも順序が乱れない)。
    let guard = ClientsGuard::new(2);
    for i in 0..total {
        telem::emit(interleaved(i));
    }
    assert_eq!(telem::dropped(), d0, "容量内なのにドロップした");

    let got = drain_all();
    assert_interleaved_exact(&got, total);
    assert_per_session_contiguous(&got, per_session);
    drop(guard);

    assert_eq!(telem::dropped(), d0, "ドレインでドロップ計上が動いた");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 読まない間に容量を超えた分だけが厳密に落ち、読み切ると復帰する。
#[test]
fn slow_reader_drops_exactly_the_overflow_then_recovers() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    // 遅い購読者は繋がっているが読まない (バースト中の典型)。
    let guard = ClientsGuard::new(1);
    let d0 = telem::dropped();

    // 容量ちょうど: 落ちない。
    for i in 0..cap as u64 {
        telem::emit(interleaved(i));
    }
    assert_eq!(telem::dropped(), d0, "容量ちょうどで落ちた");

    // 容量 + 1,500 枚: 溢れた 1,500 枚だけが落ちる。
    const OVERFLOW: u64 = 1_500;
    let total = cap as u64 + OVERFLOW;
    for i in cap as u64..total {
        telem::emit(interleaved(i));
    }
    assert_eq!(
        telem::dropped() - d0,
        OVERFLOW,
        "溢れドロップ数が厳密でない"
    );

    // 読み切ると、残っているのは先頭 `cap` 枚だけ (落ちた分は末尾)。
    let got = drain_all();
    assert_interleaved_exact(&got, cap as u64);
    assert_eq!(
        telem::dropped() - d0,
        OVERFLOW,
        "ドレインでドロップ計上が動いた"
    );

    // 復帰: 空になった後の送出は全て受理される。
    for i in 0..cap as u64 {
        telem::emit(interleaved(i));
    }
    assert_eq!(
        telem::dropped() - d0,
        OVERFLOW,
        "復帰後の送出が落ちた (詰まったまま)"
    );
    assert_interleaved_exact(&drain_all(), cap as u64);

    // 途中まで読んでから溢れさせる: 落ちるのは `送出 - 空き` ちょうど。
    let half = (cap / 2) as u64;
    for i in 0..cap as u64 {
        telem::emit(interleaved(i));
    }
    for i in 0..half {
        let f =
            telem::recv_global_timeout(Duration::from_millis(5)).expect("途中の購読で取り出せない");
        assert_eq!(f, interleaved(i), "途中の購読で受信列が崩れた");
    }
    let before = telem::dropped();
    for i in 0..cap as u64 {
        telem::emit(interleaved(i));
    }
    assert_eq!(
        telem::dropped() - before,
        half,
        "半端に空いた状態のドロップ数が厳密でない"
    );
    assert_eq!(drain_all().len() as u64, cap as u64, "残り枚数が違う");
    drop(guard);

    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 速い購読者と遅い購読者が同じハブを奪い合っても会計が厳密に合い、
/// 二重配信が無く、publisher は待たされない。
#[test]
fn fast_and_slow_subscribers_share_hub_without_double_delivery() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    let total: u64 = (cap as u64) * 2;
    let d0 = telem::dropped();

    // 速い購読者: 1ms タイムアウトで回り続ける。遅い購読者: 5ms 寝てから読む。
    let fast_stop = Arc::new(AtomicBool::new(false));
    let slow_stop = Arc::new(AtomicBool::new(false));
    let published = Arc::new(AtomicBool::new(false));

    let fast = {
        let stop = Arc::clone(&fast_stop);
        let published = Arc::clone(&published);
        std::thread::spawn(move || {
            let mut got = Vec::new();
            loop {
                if let Some(f) = telem::recv_global_timeout(Duration::from_millis(1)) {
                    got.push(f);
                } else if stop.load(Ordering::Relaxed) && published.load(Ordering::Relaxed) {
                    break;
                }
            }
            got
        })
    };
    let slow = {
        let stop = Arc::clone(&slow_stop);
        let published = Arc::clone(&published);
        std::thread::spawn(move || {
            let mut got = Vec::new();
            loop {
                std::thread::sleep(Duration::from_millis(5));
                while let Some(f) = telem::recv_global_timeout(Duration::from_millis(1)) {
                    got.push(f);
                }
                if stop.load(Ordering::Relaxed) && published.load(Ordering::Relaxed) {
                    break;
                }
            }
            got
        })
    };

    let t = Instant::now();
    for i in 0..total {
        telem::emit(interleaved(i));
    }
    let publish_elapsed = t.elapsed();
    published.store(true, Ordering::Relaxed);
    fast_stop.store(true, Ordering::Relaxed);
    slow_stop.store(true, Ordering::Relaxed);

    let fast_got = fast.join().expect("速い購読者が panic した");
    let slow_got = slow.join().expect("遅い購読者が panic した");
    let leftover = drain_all();

    let dropped = telem::dropped() - d0;
    assert_eq!(
        fast_got.len() as u64 + slow_got.len() as u64 + leftover.len() as u64 + dropped,
        total,
        "受信(速) + 受信(遅) + 残り + ドロップ = 送出 が崩れた"
    );
    assert!(
        publish_elapsed < Duration::from_secs(5),
        "publisher が待たされている (推定: {publish_elapsed:?})"
    );
    assert!(!fast_got.is_empty(), "速い購読者が 1 枚も受信していない");

    // 二重配信なし: (session, pos) は全体で 1 回だけ届く。
    let mut seen: HashSet<(u32, u32)> = HashSet::new();
    for f in fast_got
        .iter()
        .chain(slow_got.iter())
        .chain(leftover.iter())
    {
        let Frame::Token { session, pos, .. } = f else {
            panic!("想定外のフレーム: {f:?}");
        };
        assert!(*session < SESSIONS, "範囲外の session: {session}");
        assert!(
            seen.insert((*session, *pos)),
            "({session}, {pos}) が二重に届いた"
        );
    }

    // 購読者ごと・セッションごとの部分列は送出順のまま。
    for (name, got) in [("速い", &fast_got), ("遅い", &slow_got)] {
        for session in 0..SESSIONS {
            let mut last: Option<u32> = None;
            for f in got.iter() {
                let Frame::Token {
                    session: s, pos, ..
                } = f
                else {
                    panic!("想定外のフレーム: {f:?}");
                };
                if *s != session {
                    continue;
                }
                if let Some(prev) = last {
                    assert!(
                        *pos > prev,
                        "{name}購読者 session {session} の順序が崩れた: {prev} -> {pos}"
                    );
                }
                last = Some(*pos);
            }
        }
    }

    // 復帰: 溢れた後に読み切ったので、次の送出は全て受理される。
    let after = telem::dropped();
    for i in 0..cap as u64 {
        telem::emit(interleaved(i));
    }
    assert_eq!(telem::dropped(), after, "復帰後の送出が落ちた");
    assert_eq!(drain_all().len(), cap, "復帰後の受信枚数が違う");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}
