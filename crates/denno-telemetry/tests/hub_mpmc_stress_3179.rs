//! task 3179: 送出ハブの多 producer / 多 consumer 同時ストレス。
//!
//! このクレートのハブ ([`telem::emit`] / [`telem::try_recv_nowait`]) は
//! **プロセス全体で 1 本の bounded channel** で、consumer は受信を奪い合う
//! (購読者ごとに複製する fan-out ではない)。ここでは実際の意味論に合わせて
//!
//! - 8 producer が同時に `emit` し、8 consumer (速い 4 + 遅い 4) が同時に受信しても
//!   panic せず、**受信 + ドロップ = 送出** が厳密に成り立つこと
//! - 各 consumer が受け取った列の中で producer ごとの送出順が保存されること
//!   (単一チャネル FIFO の帰結。consumer 間の横断順は意味を持たない)
//! - チャネルが満杯になるまで受信しない状況で、ドロップ数 (= lag) が
//!   **送出数 - 容量** に厳密一致し、各 producer の受信分が先頭からの連続
//!   プレフィクスになること
//! - 全 producer が drop しても consumer が取り残されず、ハブが再利用できること
//!
//! を検証する。
//!
//! ハブは static なので、このファイル内のテストは [`serial`] で直列化し、
//! `dropped()` は常に差分で見る。

use denno_telemetry as telem;
use denno_telemetry::Frame;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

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

/// テスト用に有効化し、前のテストの残りを捨てる。
fn setup() {
    telem::set_enabled_for_tests(true);
    assert!(telem::enabled(), "テレメトリを有効化できていない");
    let _ = drain_all();
}

fn token(session: u32, token: u32, pos: u32) -> Frame {
    Frame::Token {
        session,
        token,
        pos,
    }
}

/// 1 本の受信列の中で producer ごとの pos が昇順であることを確認する。
///
/// 送出は producer スレッド内で逐次、チャネルは FIFO なので、1 つの consumer が
/// 受け取った列は producer ごとに昇順でなければならない。複数 consumer の列を
/// 連結した順序には意味が無い (受信は奪い合い) ので、列ごとに検査する。
fn assert_per_producer_order(frames: &[Frame], base_session: u32, producers: u32) {
    let mut last: Vec<Option<u32>> = vec![None; producers as usize];
    for f in frames {
        match f {
            Frame::Token { session, pos, .. } => {
                let idx = session
                    .checked_sub(base_session)
                    .unwrap_or_else(|| panic!("想定外の session {session}"))
                    as usize;
                assert!(idx < producers as usize, "producer index が範囲外: {idx}");
                if let Some(prev) = last[idx] {
                    assert!(
                        *pos > prev,
                        "producer {idx} の順序が崩れた: {prev} -> {pos}"
                    );
                }
                last[idx] = Some(*pos);
            }
            other => panic!("想定外のフレーム: {other:?}"),
        }
    }
}

/// 8 producer + 8 consumer (速い 4 / 遅い 4) を同時に走らせ、
/// panic せず、受信 + ドロップ = 送出 が厳密に成り立つこと。
#[test]
fn eight_producers_eight_consumers_conserve_frames() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    const PRODUCERS: u32 = 8;
    const CONSUMERS: u32 = 8;
    // 容量の 8 倍を送る。遅い consumer が居るので満杯になり、ドロップも出る。
    let per: u32 = cap as u32;
    let total = (per as u64) * (PRODUCERS as u64);
    let base_session = 1000u32;

    let d0 = telem::dropped();
    let mut batches: Vec<Vec<Frame>> = Vec::new();
    // scope の外で持つ (scoped thread は 'scope より長生きする借用を要求する)。
    let done = AtomicBool::new(false);

    std::thread::scope(|s| {
        let done = &done;

        // consumer を先に起動する。
        let mut cons = Vec::new();
        for cid in 0..CONSUMERS {
            let slow = cid % 2 == 1;
            cons.push(s.spawn(move || {
                let mut out: Vec<Frame> = Vec::new();
                let mut idle = 0u32;
                let deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    match telem::try_recv_nowait() {
                        Some(f) => {
                            out.push(f);
                            idle = 0;
                            if slow {
                                std::thread::sleep(Duration::from_micros(200));
                            }
                        }
                        None => {
                            if done.load(Ordering::Acquire) {
                                idle += 1;
                                // done 後、空が続いたら終了 (他 consumer が
                                // 取り切った直後の取りこぼしを避けるため猶予を置く)。
                                if idle >= 64 {
                                    break;
                                }
                            } else if Instant::now() >= deadline {
                                break;
                            }
                            std::thread::yield_now();
                        }
                    }
                }
                out
            }));
        }

        // producer を同時に走らせる。
        let mut prods = Vec::new();
        for pid in 0..PRODUCERS {
            prods.push(s.spawn(move || {
                for seq in 0..per {
                    telem::emit(token(base_session + pid, seq, seq));
                }
            }));
        }
        for p in prods {
            p.join().expect("producer が panic した");
        }
        done.store(true, Ordering::Release);
        for c in cons {
            batches.push(c.join().expect("consumer が panic した"));
        }
    });

    // 取り残しを吸い出す (consumer は done 後 empty を見て抜けている)。
    let tail = drain_all();

    let received: Vec<&Frame> = batches.iter().flatten().chain(tail.iter()).collect();
    let dropped = telem::dropped() - d0;
    assert_eq!(
        received.len() as u64 + dropped,
        total,
        "受信 + ドロップ = 送出 が崩れた"
    );
    assert!(!received.is_empty(), "1 枚も届いていない");

    // 二重配信なし: 送出した (session, pos) は全て一意。
    let uniq: HashSet<(u32, u32)> = received
        .iter()
        .map(|f| match f {
            Frame::Token { session, pos, .. } => (*session, *pos),
            other => panic!("想定外のフレーム: {other:?}"),
        })
        .collect();
    assert_eq!(uniq.len(), received.len(), "同じフレームが二重に届いた");

    // 受信列ごとに producer の順序を検査する。
    for b in &batches {
        assert_per_producer_order(b, base_session, PRODUCERS);
    }
    assert_per_producer_order(&tail, base_session, PRODUCERS);
}

/// 受信せずに 8 producer が容量を超えて送出したときの lag 計上が厳密であること。
///
/// チャネルが満杯になった後は全 producer の `try_send` が失敗するので、
/// - ドロップ数 = 送出数 - 容量
/// - 受信できるのは各 producer の**先頭からの連続プレフィクス**だけ
#[test]
fn lag_accounting_is_exact_when_channel_fills_with_eight_producers() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    const PRODUCERS: u32 = 8;
    let per = cap as u32;
    let total = (per as u64) * (PRODUCERS as u64);
    let base_session = 2000u32;

    let d0 = telem::dropped();
    std::thread::scope(|s| {
        let mut prods = Vec::new();
        for pid in 0..PRODUCERS {
            prods.push(s.spawn(move || {
                for seq in 0..per {
                    telem::emit(token(base_session + pid, seq, seq));
                }
            }));
        }
        for p in prods {
            p.join().expect("producer が panic した");
        }
    });

    let lost = telem::dropped() - d0;
    assert_eq!(lost, total - cap as u64, "ドロップ数が 送出 - 容量 でない");

    let got = drain_all();
    assert_eq!(got.len(), cap, "チャネルには容量ぶんだけ残るはず");

    // 各 producer の受信分は pos = 0..k の連続プレフィクス。
    let mut count = vec![0u32; PRODUCERS as usize];
    for f in &got {
        if let Frame::Token { session, pos, .. } = f {
            let idx = (session - base_session) as usize;
            assert!(idx < PRODUCERS as usize, "session が範囲外: {session}");
            // 受信順は producer ごとに昇順 (FIFO)。連続性はここで確認する。
            assert_eq!(*pos, count[idx], "producer {idx} が連続プレフィクスでない");
            count[idx] += 1;
        } else {
            panic!("想定外のフレーム: {f:?}");
        }
    }
    let sum: u64 = count.iter().map(|&c| c as u64).sum();
    assert_eq!(sum, cap as u64, "受信合計が容量と一致しない");

    // relay と同じ規則で作る Gap が lag を過不足なく表すこと。
    let gap = Frame::Gap { lost: lost as u32 };
    let dec = Frame::decode(&gap.encode()).expect("Gap の復号");
    assert_eq!(dec, gap, "Gap {{ lost }} が往復しない");
    assert_eq!(lost + got.len() as u64, total, "Gap + 受信 != 送出");

    // 空になった後は Gap を 1 枚だけ届けられる。
    telem::emit(gap.clone());
    let after = drain_all();
    assert_eq!(after, vec![gap], "ドレイン後の Gap が届かない");
}

/// 全 producer が drop しても consumer が取り残されず、ハブが再利用できること。
#[test]
fn clean_shutdown_when_producers_drop_and_hub_is_reusable() {
    let _s = serial();
    setup();
    const PRODUCERS: u32 = 8;
    const CONSUMERS: u32 = 8;
    let per = 32u32; // 合計 256 < 容量。ドロップは起きない。
    let total = (per as u64) * (PRODUCERS as u64);
    let base_session = 3000u32;

    let d0 = telem::dropped();
    let started = Instant::now();
    let mut batches: Vec<Vec<Frame>> = Vec::new();
    // scope の外で持つ (scoped thread の借用期間)。
    let done = AtomicBool::new(false);

    std::thread::scope(|s| {
        let done = &done;

        let mut cons = Vec::new();
        for _ in 0..CONSUMERS {
            cons.push(s.spawn(move || {
                let mut out: Vec<Frame> = Vec::new();
                let mut idle = 0u32;
                let deadline = Instant::now() + Duration::from_secs(10);
                loop {
                    match telem::try_recv_nowait() {
                        Some(f) => {
                            out.push(f);
                            idle = 0;
                        }
                        None => {
                            if done.load(Ordering::Acquire) {
                                idle += 1;
                                if idle >= 64 {
                                    break;
                                }
                            } else if Instant::now() >= deadline {
                                break;
                            }
                            std::thread::yield_now();
                        }
                    }
                }
                out
            }));
        }

        // producer は短いバーストを出して即座に drop する。
        let mut prods = Vec::new();
        for pid in 0..PRODUCERS {
            prods.push(s.spawn(move || {
                for seq in 0..per {
                    telem::emit(token(base_session + pid, seq, seq));
                }
            }));
        }
        for p in prods {
            p.join().expect("producer が panic した");
        }
        done.store(true, Ordering::Release);
        for c in cons {
            batches.push(c.join().expect("consumer が panic した"));
        }
    });

    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "consumer が producer drop 後に終了しない (推定: {elapsed:?})"
    );

    let tail = drain_all();
    let received: Vec<&Frame> = batches.iter().flatten().chain(tail.iter()).collect();
    assert_eq!(
        received.len() as u64,
        total,
        "全 producer の分が届いていない"
    );
    assert_eq!(telem::dropped() - d0, 0, "容量内なのにドロップした");
    for b in &batches {
        assert_per_producer_order(b, base_session, PRODUCERS);
    }
    assert_per_producer_order(&tail, base_session, PRODUCERS);

    // producer が全部消えた後もハブは生きている (送信側 static は保持される)。
    // ここが Disconnected になると emit が静かに全ドロップする。
    let probe = token(3999, 7, 7);
    telem::emit(probe.clone());
    assert_eq!(
        telem::dropped() - d0,
        0,
        "producer 消滅後に emit がドロップした (ハブが切断扱い)"
    );
    assert_eq!(
        telem::try_recv_nowait(),
        Some(probe),
        "producer 消滅後にハブが使えない"
    );
    assert!(
        telem::try_recv_nowait().is_none(),
        "余計なフレームが残っている"
    );
}
