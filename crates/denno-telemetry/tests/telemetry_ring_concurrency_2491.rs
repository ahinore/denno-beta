//! task 2491: 送出ハブ (bounded ring + 単一受信路) の並行 producer/consumer 監査。
//!
//! 検証すること:
//! - 8 producer + 8 購読者 (速度をばらけさせる) を同時に走らせても、
//!   受信 + ドロップ = 送出 が厳密に一致する (ドロップ会計)
//! - 購読者ごとのストリームで producer の順序 (session ごとの pos 昇順) が保たれる
//! - 同じフレームが 2 回届かない (単一受信路 = ちょうど 1 回)
//! - 満杯の飽和状態でも `emit` は待たない (ブロックしない)
//! - 締切付きの番犬で、デッドロックしたらハングではなく失敗になる
//!
//! ハブはプロセス全体で 1 本 (static) なので、このファイルのテストは
//! [`serial`] の Mutex で直列化し、`dropped()` は常に差分で見る。
//! ハブは `sync_channel` (容量 [`telem::channel_cap`]) の ring で、
//! 受信路は Mutex 付きの 1 本。購読者は競合消費者 (各フレームは 1 回だけ)。

use denno_telemetry as telem;
use denno_telemetry::{ClientsGuard, Frame};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// グローバルハブを共有するテストを直列化する。
static SERIAL: Mutex<()> = Mutex::new(());

/// 直列化ロック (前のテストが panic しても poison を解いて取得する)。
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

/// テレメトリを有効化し、前のテストの残りを捨てる。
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

const PRODUCERS: usize = 8;
const SUBSCRIBERS: usize = 8;

/// 番犬。これを超えたらハングではなくテスト失敗にする。
const WATCHDOG: Duration = Duration::from_secs(30);

/// 購読者 1 本ぶんの受信ループ。速度は sid で変える (競合消費)。
///
/// 0,1 = 待たずに取り続ける / 2,3 = 1ms タイムアウトで待つ /
/// 4..7 = 1 枚ごとに 120〜480us 眠る遅い購読者。
fn subscribe(sid: usize, stop: &AtomicBool, timed_out: &AtomicBool) -> Vec<(u32, u32)> {
    let deadline = Instant::now() + WATCHDOG;
    let mut got = Vec::new();
    loop {
        let f = match sid % 4 {
            0 | 1 => telem::try_recv_nowait(),
            2 | 3 => telem::recv_global_timeout(Duration::from_millis(1)),
            _ => {
                let f = telem::try_recv_nowait();
                if f.is_none() {
                    std::thread::sleep(Duration::from_micros((sid as u64 - 3) * 120));
                }
                f
            }
        };
        match f {
            Some(Frame::Token { session, pos, .. }) => got.push((session, pos)),
            Some(other) => panic!("想定外のフレーム: {other:?}"),
            None => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if Instant::now() > deadline {
                    timed_out.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::yield_now();
            }
        }
    }
    got
}

/// 1 枚ごとに眠る遅い購読者 (飽和を作る側)。
fn subscribe_slow(sid: usize, stop: &AtomicBool, timed_out: &AtomicBool) -> Vec<(u32, u32)> {
    let deadline = Instant::now() + WATCHDOG;
    let mut got = Vec::new();
    loop {
        match telem::try_recv_nowait() {
            Some(Frame::Token { session, pos, .. }) => {
                got.push((session, pos));
                std::thread::sleep(Duration::from_micros(120 + 30 * sid as u64));
            }
            Some(other) => panic!("想定外のフレーム: {other:?}"),
            None => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if Instant::now() > deadline {
                    timed_out.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    }
    got
}

/// producer 1 本。pid で送出ペースを変える (0 = 最速の洪水)。
fn publish(pid: usize, count: u32) {
    let session = 300 + pid as u32;
    for pos in 0..count {
        telem::emit(token(session, pos));
        match pid % 4 {
            0 => {}
            1 => {
                if pos % 64 == 0 {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            2 => {
                if pos % 32 == 0 {
                    std::thread::sleep(Duration::from_micros(120));
                }
            }
            _ => {
                if pos % 16 == 0 {
                    std::thread::sleep(Duration::from_micros(250));
                }
            }
        }
    }
}

/// 購読者ストリームごとに、session の pos が昇順であることを確認する。
fn assert_monotonic(streams: &[Vec<(u32, u32)>]) {
    for (sid, got) in streams.iter().enumerate() {
        let mut last: HashMap<u32, u32> = HashMap::new();
        for &(session, pos) in got {
            if let Some(&prev) = last.get(&session) {
                assert!(
                    pos > prev,
                    "購読者 {sid}: session {session} の順序が崩れた ({prev} -> {pos})"
                );
            }
            last.insert(session, pos);
        }
    }
}

/// 8 producer + 8 購読者 (速度混在) の会計・順序・二重配信の監査。
#[test]
fn eight_producers_eight_subscribers_conserve_and_keep_order() {
    let _s = serial();
    setup();
    let _clients = ClientsGuard::new(SUBSCRIBERS);

    let cap = telem::channel_cap();
    let per = ((cap * 3) / PRODUCERS) as u32;
    let total = per as u64 * PRODUCERS as u64;

    let stop = AtomicBool::new(false);
    let timed_out = AtomicBool::new(false);
    let d0 = telem::dropped();
    let t0 = Instant::now();

    let streams = std::thread::scope(|s| {
        let mut subs = Vec::with_capacity(SUBSCRIBERS);
        for sid in 0..SUBSCRIBERS {
            let stop = &stop;
            let timed_out = &timed_out;
            subs.push(s.spawn(move || subscribe(sid, stop, timed_out)));
        }
        let mut pubs = Vec::with_capacity(PRODUCERS);
        for pid in 0..PRODUCERS {
            pubs.push(s.spawn(move || publish(pid, per)));
        }
        for p in pubs {
            p.join().expect("producer が panic した");
        }
        stop.store(true, Ordering::Relaxed);
        subs.into_iter()
            .map(|h| h.join().expect("購読者が panic した"))
            .collect::<Vec<_>>()
    });

    assert!(
        !timed_out.load(Ordering::Relaxed),
        "購読者が締切 {WATCHDOG:?} までに終わらない (デッドロックの疑い)"
    );
    let elapsed = t0.elapsed();
    assert!(elapsed < WATCHDOG, "監査が締切を超えた (推定: {elapsed:?})");

    let mut received: u64 = streams.iter().map(|v| v.len() as u64).sum();
    received += drain_all().len() as u64;
    let dropped = telem::dropped() - d0;

    assert_eq!(received + dropped, total, "受信 + ドロップ = 送出 が崩れた");
    assert!(received > 0, "1 枚も届いていない");

    assert_monotonic(&streams);

    let mut seen: HashSet<(u32, u32)> = HashSet::new();
    for got in &streams {
        for &(session, pos) in got {
            assert!(
                pos < per,
                "producer の範囲外の pos {pos} (session {session})"
            );
            assert!(
                seen.insert((session, pos)),
                "同じフレームが二重に届いた: session {session} pos {pos}"
            );
        }
    }
    assert_eq!(
        seen.len() as u64,
        received,
        "受信枚数と一意なフレーム数が違う"
    );

    // どの producer も少なくとも 1 枚は通っている (全滅していない)。
    for pid in 0..PRODUCERS {
        let session = 300 + pid as u32;
        assert!(
            seen.iter().any(|&(s, _)| s == session),
            "producer {pid} のフレームが 1 枚も届いていない"
        );
    }
}

/// 満杯の飽和: emit が待たないこと、ドロップが全部計上されること、
/// 締切内に終わること (デッドロックしないこと)。
#[test]
fn saturated_hub_counts_drops_without_blocking_or_deadlock() {
    let _s = serial();
    setup();

    let cap = telem::channel_cap();
    let per = cap as u32;
    let total = per as u64 * PRODUCERS as u64;

    let stop = AtomicBool::new(false);
    let timed_out = AtomicBool::new(false);
    let d0 = telem::dropped();

    let (streams, publish_elapsed) = std::thread::scope(|s| {
        let mut subs = Vec::with_capacity(SUBSCRIBERS);
        for sid in 0..SUBSCRIBERS {
            let stop = &stop;
            let timed_out = &timed_out;
            subs.push(s.spawn(move || subscribe_slow(sid, stop, timed_out)));
        }
        let mut pubs = Vec::with_capacity(PRODUCERS);
        for pid in 0..PRODUCERS {
            pubs.push(s.spawn(move || publish(pid, per)));
        }
        let pt = Instant::now();
        for p in pubs {
            p.join().expect("producer が panic した");
        }
        let publish_elapsed = pt.elapsed();
        stop.store(true, Ordering::Relaxed);
        let streams = subs
            .into_iter()
            .map(|h| h.join().expect("購読者が panic した"))
            .collect::<Vec<_>>();
        (streams, publish_elapsed)
    });

    assert!(
        !timed_out.load(Ordering::Relaxed),
        "購読者が締切 {WATCHDOG:?} までに終わらない (デッドロックの疑い)"
    );
    assert!(
        publish_elapsed < Duration::from_secs(5),
        "満杯時に emit が待っている (推定: {publish_elapsed:?})"
    );

    let mut received: u64 = streams.iter().map(|v| v.len() as u64).sum();
    received += drain_all().len() as u64;
    let dropped = telem::dropped() - d0;

    assert_eq!(received + dropped, total, "受信 + ドロップ = 送出 が崩れた");
    assert!(
        dropped > 0,
        "飽和しているのに 1 枚も落ちていない (テストが弱い)"
    );
    assert!(received > 0, "1 枚も届いていない");

    assert_monotonic(&streams);
}

/// 容量内に収まる送出では、1 購読者が全 producer の全 pos を順序どおり
/// ちょうど 1 回ずつ受け取る (ドロップ 0、順序の全数確認)。
#[test]
fn single_subscriber_sees_every_sequence_in_order_without_drops() {
    let _s = serial();
    setup();

    let cap = telem::channel_cap();
    let per: u32 = 200;
    let total = per as u64 * PRODUCERS as u64;
    assert!(
        (total as usize) < cap,
        "容量 {cap} を超えると全数確認にならない (total {total})"
    );

    let stop = AtomicBool::new(false);
    let timed_out = AtomicBool::new(false);
    let d0 = telem::dropped();

    let got = std::thread::scope(|s| {
        let stop_ref = &stop;
        let timed_out_ref = &timed_out;
        let sub = s.spawn(move || subscribe(0, stop_ref, timed_out_ref));
        let mut pubs = Vec::with_capacity(PRODUCERS);
        for pid in 0..PRODUCERS {
            pubs.push(s.spawn(move || publish(pid, per)));
        }
        for p in pubs {
            p.join().expect("producer が panic した");
        }
        stop.store(true, Ordering::Relaxed);
        let mut got = sub.join().expect("購読者が panic した");
        while let Some(Frame::Token { session, pos, .. }) = telem::try_recv_nowait() {
            got.push((session, pos));
        }
        got
    });

    assert!(
        !timed_out.load(Ordering::Relaxed),
        "購読者が締切 {WATCHDOG:?} までに終わらない (デッドロックの疑い)"
    );
    assert_eq!(telem::dropped() - d0, 0, "容量内なのに落ちた");
    assert_eq!(got.len() as u64, total, "全数が届いていない");

    let mut by_session: HashMap<u32, Vec<u32>> = HashMap::new();
    for (session, pos) in got {
        by_session.entry(session).or_default().push(pos);
    }
    for pid in 0..PRODUCERS {
        let session = 300 + pid as u32;
        let seq = by_session
            .get(&session)
            .unwrap_or_else(|| panic!("producer {pid} のフレームが無い"));
        let want: Vec<u32> = (0..per).collect();
        assert_eq!(seq, &want, "producer {pid} の並びが 0..{per} と違う");
    }
}
