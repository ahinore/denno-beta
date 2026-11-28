//! task 2589: 送出ハブ (bounded ring) の周回・ちょうど容量・複数ギャップ会計。
//!
//! 検証すること:
//!
//! - ちょうど容量 (`channel_cap()`) 枚を消費せずに送出すると、1 枚も落ちずに
//!   全数が FIFO 順で取り出せる。容量 + 1 枚目だけがドロップとして計上される。
//! - 一部を drain して空いたスロットを、リングの先頭へ巻き戻って再利用できる
//!   (wrap-around)。再利用分も順序どおり・ドロップ 0。
//! - 容量を超える送出を何周も繰り返すと、各周のドロップが過不足なく累積し、
//!   `受信 + ドロップ = 送出` が全周で厳密に一致する。落ちた枚数は
//!   [`Frame::Gap`] の `lost` としても同じ値で報告できる。
//! - リングを drain し切ったあとは `try_recv_nowait` / `recv_global_timeout` が
//!   静かに `None` を返し (clean EOF)、取り出したフレーム列は NDJSON に書き出して
//!   読み戻すと 1 枚も欠けず・壊れず、末尾改行が無い最終行でもエラーにならない。
//!
//! ハブはプロセス全体で 1 本 (static) なので、このファイルのテストは
//! [`serial`] の Mutex で直列化し、`dropped()` は常に差分で見る。

use std::io::Cursor;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use denno_telemetry as telem;
use denno_telemetry::{read_frames_ndjson, write_frames_ndjson, Frame};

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

/// テレメトリを有効化し、前のテストの残りを捨ててドロップ基準値を返す。
fn setup() -> u64 {
    telem::set_enabled_for_tests(true);
    assert!(telem::enabled(), "テレメトリを有効化できていない");
    let _ = drain_all();
    telem::dropped()
}

fn token(session: u32, pos: u32) -> Frame {
    Frame::Token {
        session,
        token: pos,
        pos,
    }
}

/// ちょうど容量ぶんは落ちず、容量 + 1 枚目だけが落ちる (exact capacity)。
#[test]
fn exact_capacity_fill_accepts_cap_and_drops_only_the_overflow() {
    let _s = serial();
    let d0 = setup();

    let cap = telem::channel_cap();
    assert!(cap > 0, "容量が 0");

    for pos in 0..cap as u32 {
        telem::emit(token(1, pos));
    }
    assert_eq!(
        telem::dropped() - d0,
        0,
        "ちょうど容量ぶんなのにドロップした"
    );

    // 容量を 1 枚超えると、その 1 枚だけが落ちる。
    telem::emit(token(1, cap as u32));
    assert_eq!(
        telem::dropped() - d0,
        1,
        "容量超過の 1 枚が計上されていない"
    );

    // 受信は容量ぶん。FIFO 順で pos = 0..cap がそろい、超過分は入らない。
    let frames = drain_all();
    assert_eq!(frames.len(), cap, "受信枚数が容量と違う");
    for (i, f) in frames.iter().enumerate() {
        let Frame::Token { session, pos, .. } = f else {
            panic!("想定外のフレーム: {f:?}");
        };
        assert_eq!(*session, 1, "session が違う (frame {i})");
        assert_eq!(*pos as usize, i, "FIFO 順が崩れた (frame {i})");
        assert!((*pos as usize) < cap, "容量外のフレームが届いた");
    }

    let sent = cap as u64 + 1;
    let received = frames.len() as u64;
    let lost = telem::dropped() - d0;
    assert_eq!(received + lost, sent, "受信 + ドロップ = 送出 が崩れた");
}

/// 一部を drain して空いたスロットをリング先頭へ巻き戻して再利用できる。
#[test]
fn wrap_around_after_partial_drain_reuses_freed_slots() {
    let _s = serial();
    let d0 = setup();

    let cap = telem::channel_cap();
    assert!(cap >= 4, "容量が小さすぎて wrap-around を試せない: {cap}");
    let half = cap / 2;

    for pos in 0..cap as u32 {
        telem::emit(token(2, pos));
    }
    assert_eq!(telem::dropped() - d0, 0, "初回の充填でドロップした");

    // 前半を消費して half 個ぶんの空きを作る。
    for i in 0..half {
        let f = telem::try_recv_nowait().expect("前半が取り出せない");
        assert_eq!(f, token(2, i as u32), "前半の順序が違う (frame {i})");
    }

    // 空いた half 個をそのまま再利用する (リングの先頭へ巻き戻る)。
    for pos in cap as u32..(cap + half) as u32 {
        telem::emit(token(2, pos));
    }
    assert_eq!(
        telem::dropped() - d0,
        0,
        "空きスロットの再利用でドロップした"
    );

    // 残り前半 -> 再利用分の順に取り出せる。
    let rest = drain_all();
    assert_eq!(rest.len(), cap, "drain 枚数が容量と違う");
    for (i, f) in rest.iter().enumerate() {
        let want = if i < half {
            (half + i) as u32
        } else {
            (cap + i - half) as u32
        };
        assert_eq!(*f, token(2, want), "wrap-around 後の順序が違う (frame {i})");
    }

    let sent = cap as u64 + half as u64;
    let received = half as u64 + rest.len() as u64;
    let lost = telem::dropped() - d0;
    assert_eq!(received + lost, sent, "受信 + ドロップ = 送出 が崩れた");
}

/// 容量超過の送出を何周も繰り返し、ドロップが過不足なく累積すること。
#[test]
fn multi_wrap_drops_account_received_plus_lost_equals_sent() {
    let _s = serial();
    let d0 = setup();

    let cap = telem::channel_cap();
    const CYCLES: u32 = 3;
    const EXTRA: u32 = 11;

    let mut total_sent: u64 = 0;
    let mut total_received: u64 = 0;

    for cycle in 0..CYCLES {
        let session = 10 + cycle;
        let sent = cap as u32 + EXTRA;
        for pos in 0..sent {
            telem::emit(token(session, pos));
        }
        let lost = telem::dropped() - d0;
        // 周ごとの累積ドロップは EXTRA * (cycle + 1)。
        assert_eq!(
            lost,
            EXTRA as u64 * (cycle as u64 + 1),
            "cycle {cycle}: ドロップの累積が違う"
        );

        // 満杯のままでは Gap も入らないので、まず容量ぶんを取り出す。
        let frames = drain_all();
        assert_eq!(frames.len(), cap, "cycle {cycle}: 受信枚数が容量と違う");
        for (i, f) in frames.iter().enumerate() {
            let Frame::Token {
                session: s, pos, ..
            } = f
            else {
                panic!("想定外のフレーム: {f:?}");
            };
            assert_eq!(*s, session, "cycle {cycle}: session が違う");
            assert_eq!(*pos as usize, i, "cycle {cycle}: FIFO 順が崩れた");
            assert!((*pos as usize) < cap, "cycle {cycle}: 容量外が届いた");
        }

        // 落ちた枚数を Gap として明示し、これも受信側で読めることを確かめる。
        telem::emit(Frame::Gap { lost: EXTRA });
        let gap = telem::try_recv_nowait().expect("Gap が届かない");
        assert_eq!(gap, Frame::Gap { lost: EXTRA }, "Gap の lost が違う");

        total_sent += sent as u64 + 1; // Token 全部 + Gap 1 枚
        total_received += cap as u64 + 1;
    }

    let lost = telem::dropped() - d0;
    assert_eq!(
        lost,
        EXTRA as u64 * CYCLES as u64,
        "全周のドロップ合計が違う"
    );
    assert_eq!(
        total_received + lost,
        total_sent,
        "全周で 受信 + ドロップ = 送出 が崩れた"
    );
    assert_eq!(total_sent, total_received + lost, "会計の再確認");
}

/// drain し切ったリングは静かに終わり (clean EOF)、取り出した列は
/// NDJSON 往復で欠けも壊れもなく、末尾改行が無くても読める。
#[test]
fn drained_ring_ends_cleanly_and_ndjson_roundtrips() {
    let _s = serial();
    let d0 = setup();

    // 小さめの混在列 (Token と Gap) を流して取り出す。
    let mut sent = Vec::new();
    for pos in 0..5u32 {
        let f = token(3, pos);
        telem::emit(f.clone());
        sent.push(f);
    }
    telem::emit(Frame::Gap { lost: 7 });
    sent.push(Frame::Gap { lost: 7 });
    telem::emit(Frame::Step { width: 4, ns: 123 });
    sent.push(Frame::Step { width: 4, ns: 123 });

    let frames = drain_all();
    assert_eq!(frames, sent, "リングから取り出した列が送出順と違う");
    assert_eq!(telem::dropped() - d0, 0, "容量内なのにドロップした");

    // clean EOF: 空のリングは非ブロッキングでも待っても静かに None。
    assert!(
        telem::try_recv_nowait().is_none(),
        "drain 後にフレームが残った"
    );
    assert!(
        telem::recv_global_timeout(Duration::from_millis(10)).is_none(),
        "空のリングで recv がフレームを返した"
    );

    // NDJSON へ書き出して読み戻す (行数・内容・エラー 0)。
    let mut wire = Vec::new();
    let written = write_frames_ndjson(&mut wire, &frames).expect("NDJSON 書き出しに失敗");
    assert_eq!(written, frames.len(), "書き出し行数が違う");
    let (back, errors) = read_frames_ndjson(Cursor::new(&wire));
    assert!(errors.is_empty(), "読み戻しでエラー: {errors:?}");
    assert_eq!(back, frames, "NDJSON 往復で内容が変わった");

    // 末尾改行を落としても最終行は EOF で正しく読める (clean EOF)。
    assert_eq!(wire.last(), Some(&b'\n'), "最終行に改行が無い");
    wire.pop();
    let (back, errors) = read_frames_ndjson(Cursor::new(&wire));
    assert!(errors.is_empty(), "末尾改行なしでエラー: {errors:?}");
    assert_eq!(back, frames, "末尾改行なしの往復で内容が変わった");

    // 空入力は 0 枚・0 エラーで終わる。
    let (empty, errors) = read_frames_ndjson(Cursor::new(Vec::<u8>::new()));
    assert!(empty.is_empty(), "空入力からフレームが出た");
    assert!(errors.is_empty(), "空入力でエラー: {errors:?}");

    telem::set_enabled_for_tests(false);
}
