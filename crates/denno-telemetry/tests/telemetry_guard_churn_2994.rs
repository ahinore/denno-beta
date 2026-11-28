//! task 2994: 購読者ライフサイクル (`ClientsGuard`) の高速 re-attach と
//! 購読者 0 人時の送出ストレステスト。
//!
//! 検証すること:
//! - 4 スレッドが 100 回ずつ `ClientsGuard` を作って落とす間、別スレッドが
//!   フレームを送り続けても panic もデッドロックも起きない。
//! - 全 guard が drop した後に `clients()` が厳密に 0 へ戻る
//!   (旧実装は保存値の書き戻し競合で 0 に戻らないことがあった)。
//! - 購読者 0 人でも `emit` は待たず、チャネルは容量で頭打ちになり
//!   (メモリが増え続けない)、超過分だけが `dropped()` に計上される。
//!
//! ハブはプロセス全体で 1 本 (static) なので、このファイルのテストは
//! [`serial`] の Mutex で直列化し、`dropped()` は常に差分で見る。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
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

fn token(session: u32, pos: u32) -> Frame {
    Frame::Token {
        session,
        token: pos,
        pos,
    }
}

/// guard の作成・破棄を繰り返すスレッド数と回数。
const THREADS: usize = 4;
const CYCLES: usize = 100;

/// 4 スレッド x 100 回の guard churn と連続送出を同時に走らせる。
///
/// デッドロックを検出できるよう、シナリオ全体を別スレッドで実行し、
/// 完了通知をタイムアウト付きで待つ (join だけだと永久に待つ)。
#[test]
fn rapid_guard_churn_under_continuous_emit() {
    let _s = serial();
    setup();
    assert_eq!(telem::clients(), 0, "開始時に購読者が残っている");

    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let stop = Arc::new(AtomicBool::new(false));
        let emitted = Arc::new(AtomicU64::new(0));
        let received = Arc::new(AtomicU64::new(0));
        let d0 = telem::dropped();

        // 送出は 2 本。guard の生死と無関係に回り続ける。
        let emitters: Vec<_> = (0..2u32)
            .map(|id| {
                let stop = Arc::clone(&stop);
                let emitted = Arc::clone(&emitted);
                std::thread::spawn(move || {
                    let mut pos = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        telem::emit(token(id, pos));
                        pos = pos.wrapping_add(1);
                        emitted.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();

        // 購読者 (消費者) 1 本。読み切れない分はドロップとして会計される。
        let consumer = {
            let stop = Arc::clone(&stop);
            let received = Arc::clone(&received);
            std::thread::spawn(move || {
                loop {
                    while telem::try_recv_nowait().is_some() {
                        received.fetch_add(1, Ordering::Relaxed);
                    }
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::yield_now();
                }
            })
        };

        // 送出が始まるまで待ってから churn を開始する (空回りで終わらせない)。
        let deadline = Instant::now() + Duration::from_secs(5);
        while emitted.load(Ordering::Relaxed) == 0 {
            assert!(Instant::now() < deadline, "送出スレッドが動き出さない");
            std::thread::yield_now();
        }

        let barrier = Arc::new(std::sync::Barrier::new(THREADS));
        let churn: Vec<_> = (0..THREADS)
            .map(|t| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    for cycle in 0..CYCLES {
                        let guard = ClientsGuard::new(1);
                        // 全員が guard を持った状態を毎サイクル作る (重なりを確実にする)。
                        barrier.wait();
                        let n = telem::clients();
                        assert_eq!(
                            n, 1,
                            "スレッド {t} cycle {cycle}: 上書き中の購読者数が 1 でない"
                        );
                        // 購読者が居る間は lazy 判定が true になる。
                        assert!(
                            telem::has_clients(),
                            "スレッド {t} cycle {cycle}: has_clients() が false"
                        );
                        drop(guard);
                        // 次サイクルの前に全員の drop を待つ (作成と破棄を交互に)。
                        barrier.wait();
                    }
                })
            })
            .collect();

        for h in churn {
            h.join().expect("guard churn スレッドが panic した");
        }

        stop.store(true, Ordering::Relaxed);
        for h in emitters {
            h.join().expect("送出スレッドが panic した");
        }
        consumer.join().expect("購読スレッドが panic した");

        // 止めた後に残りを読み切る。
        while telem::try_recv_nowait().is_some() {
            received.fetch_add(1, Ordering::Relaxed);
        }

        let total = emitted.load(Ordering::Relaxed);
        let got = received.load(Ordering::Relaxed);
        let lost = telem::dropped() - d0;
        assert!(total > 0, "1 枚も送出されていない");
        assert_eq!(got + lost, total, "受信 + ドロップ = 送出 が崩れた");

        done_tx.send(()).ok();
    });

    done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("guard churn がデッドロックした (30 秒で完了しない)");
    worker.join().expect("シナリオスレッドが panic した");

    assert_eq!(
        telem::clients(),
        0,
        "全 guard が drop したのに購読者数が 0 に戻っていない"
    );
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 購読者 0 人でも送出は待たず、チャネルは容量で頭打ちになる。
#[test]
fn zero_subscriber_emit_is_bounded_and_nonblocking() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap();
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    let guard = ClientsGuard::new(0);
    assert_eq!(telem::clients(), 0, "購読者 0 の上書きが効いていない");

    let d0 = telem::dropped();
    // 容量の 8 倍を一気に流す。読み手は居ない。
    let total = (cap as u64) * 8;
    let started = Instant::now();
    for i in 0..total {
        telem::emit(token(7, i as u32));
    }
    let elapsed = started.elapsed();

    // ブロックしない (待っていたら 8*4096 枚でこの時間を大きく超える)。
    assert!(
        elapsed < Duration::from_secs(5),
        "購読者 0 人で emit が待たされた (推定: {elapsed:?})"
    );
    // 溢れた分だけがドロップ。1 枚の過不足も許さない。
    assert_eq!(
        telem::dropped() - d0,
        total - cap as u64,
        "購読者 0 人時のドロップ数が厳密でない"
    );

    // チャネルに残るのは容量ぶんだけ = メモリは容量で頭打ち。
    let got = drain_all();
    assert_eq!(got.len(), cap, "チャネルに容量以上のフレームが溜まった");
    for (i, f) in got.iter().enumerate() {
        assert_eq!(*f, token(7, i as u32), "フレーム {i} が送出列と違う");
    }
    assert_eq!(
        telem::dropped() - d0,
        total - cap as u64,
        "ドレインでドロップ計上が動いた"
    );

    // 空になった後も同じ: さらに 8 倍流しても受信は容量ぶんだけ。
    for i in 0..total {
        telem::emit(token(8, i as u32));
    }
    assert_eq!(drain_all().len(), cap, "2 巡目も容量で頭打ちにならない");

    drop(guard);
    assert_eq!(telem::clients(), 0, "ClientsGuard が戻していない");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}
