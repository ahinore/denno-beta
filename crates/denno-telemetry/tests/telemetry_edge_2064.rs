//! task 2064: denno-telemetry のフレーム順序 / 複数購読者 fan-out /
//! 遅い購読者のドロップ会計 / 終了 (EOF) の停止性。
//!
//! `ring_stress_1904.rs` (リング・並行 producer) と `dntl_fuzz_1719.rs`
//! (壊れた入力) を補完し、次の不変条件を公開 API だけで確かめる:
//!
//! - セッション ID の採番は単調増加で、並行に取っても重複しない。
//! - 1 セッションのフレーム (Prefill -> Token* -> SessionDone) は送出順のまま
//!   ハブから FIFO で届き、`pos` が 1 ずつ進む。
//! - 1 本のハブから N 購読者へ中継 (fan-out) すると、各購読者が全フレームを
//!   ちょうど 1 回ずつ、同じ順序で受け取る。
//! - 購読者がリング容量より遅いとき、落ちるのは常に新しい側で、受信した
//!   `pos` は先頭からの連続区間になる。窓ごとの `Gap { lost }` を並べると
//!   送出した系列が復元でき、`受信 + ドロップ = 送出` が保たれる。
//! - NDJSON 読み取りは末尾改行なし・空行・壊れた行・I/O エラーでも停止し、
//!   終端後の `next()` は何度呼んでも `None` を返す (EOF でハングしない)。
//!   ハブの受信もアイドル時はタイムアウトで戻る。
//!
//! ハブはプロセス全体で 1 本なので、ハブを触るテストは [`serial`] で直列化し、
//! 各テストの開始時に溜まりを捨てる。`dropped()` は常に差分で見る。

use std::collections::HashSet;
use std::io::{BufReader, Cursor, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use denno_telemetry as telem;
use denno_telemetry::{read_frames_ndjson, write_frame_ndjson, Frame, NdjsonFrames};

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

/// 1 セッションぶんのフレーム列を作る (Prefill -> Token* -> SessionDone)。
fn session_frames(session: u32, n_tokens: u32) -> Vec<Frame> {
    let mut v = Vec::with_capacity(n_tokens as usize + 2);
    v.push(Frame::SessionAdmit {
        session,
        slot: session % 4,
        prompt_tokens: 3,
    });
    v.push(Frame::Prefill {
        session,
        prompt_tokens: 3,
        ns: 1_000,
        tokens: vec![10, 11, 12],
    });
    for pos in 0..n_tokens {
        v.push(Frame::Token {
            session,
            token: 1000 + pos,
            pos,
        });
    }
    v.push(Frame::SessionDone {
        session,
        reason: telem::done_reason::END_TURN,
        output_tokens: n_tokens,
    });
    v
}

/// セッション ID は単調増加・並行でも重複しない。1 セッションのフレームは
/// 送出順のまま FIFO で届き、`pos` が 1 ずつ進む。
#[test]
fn session_ids_and_frame_order_are_monotonic() {
    // --- 採番: 並行に取っても一意で、全体が隙間の無い連続区間になる。 ---
    const THREADS: usize = 8;
    const PER_THREAD: usize = 500;

    let ids: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..THREADS {
            let ids = Arc::clone(&ids);
            hs.push(s.spawn(move || {
                let mut local = Vec::with_capacity(PER_THREAD);
                for _ in 0..PER_THREAD {
                    local.push(telem::next_session_id());
                }
                ids.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
            }));
        }
        for h in hs {
            h.join().expect("採番スレッドが panic した");
        }
    });
    let mut all = Arc::try_unwrap(ids)
        .ok()
        .expect("Arc が残っている")
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(all.len(), THREADS * PER_THREAD, "採番数が合わない");
    let uniq: HashSet<u32> = all.iter().copied().collect();
    assert_eq!(uniq.len(), all.len(), "セッション ID が重複した");
    all.sort_unstable();
    for w in all.windows(2) {
        assert_eq!(w[1], w[0] + 1, "採番に隙間がある: {} -> {}", w[0], w[1]);
    }

    // --- フレーム順序: 1 producer の送出はハブの FIFO で保たれる。 ---
    let _s = serial();
    setup();
    const TOKENS: u32 = 300;
    let frames = session_frames(7, TOKENS);
    assert!(frames.len() < telem::channel_cap(), "容量を超える枚数");
    let d0 = telem::dropped();
    for f in &frames {
        telem::emit(f.clone());
    }
    assert_eq!(telem::dropped(), d0, "容量内なのにドロップした");

    let got = drain_all();
    assert_eq!(got, frames, "受信順・内容が送出順と違う");
    let mut next_pos = 0u32;
    for f in &got {
        if let Frame::Token { session, pos, .. } = f {
            assert_eq!(*session, 7, "セッションが混ざった");
            assert_eq!(*pos, next_pos, "pos が連続していない");
            next_pos += 1;
        }
    }
    assert_eq!(next_pos, TOKENS, "Token が欠けた");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 1 本のハブから N 購読者へ中継すると、各購読者が全フレームをちょうど 1 回
/// ずつ同じ順序で受け取る (fan-out で欠落も二重配信も無い)。
#[test]
fn fanout_to_multiple_subscribers_is_complete_and_ordered() {
    let _s = serial();
    setup();
    const SUBS: usize = 4;
    const TOTAL: u32 = 400;

    let sent: Vec<Frame> = (0..TOTAL)
        .map(|pos| Frame::Token {
            session: 42,
            token: pos,
            pos,
        })
        .collect();

    // 購読者ごとの受信路 (無界チャネル。fan-out 側は待たない)。
    let mut senders = Vec::with_capacity(SUBS);
    let mut receivers = Vec::with_capacity(SUBS);
    for _ in 0..SUBS {
        let (tx, rx) = mpsc::channel::<Frame>();
        senders.push(tx);
        receivers.push(rx);
    }

    let d0 = telem::dropped();
    let done = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        // 中継役: ハブから 1 枚読むたび、全購読者へ複製を配る。
        let relay = {
            let done = Arc::clone(&done);
            s.spawn(move || {
                loop {
                    match telem::recv_global_timeout(Duration::from_millis(5)) {
                        Some(f) => {
                            for tx in &senders {
                                tx.send(f.clone()).expect("購読者の受信路が切れた");
                            }
                        }
                        None => {
                            if done.load(Ordering::Relaxed) {
                                break;
                            }
                        }
                    }
                }
                drop(senders); // 購読者の recv を終わらせる。
            })
        };

        // 購読者: 届いた順に集める。
        let mut subs = Vec::with_capacity(SUBS);
        for rx in receivers {
            subs.push(s.spawn(move || {
                let mut got = Vec::new();
                for f in rx {
                    got.push(f);
                }
                got
            }));
        }

        for f in &sent {
            telem::emit(f.clone());
        }
        assert_eq!(telem::dropped(), d0, "容量内なのにドロップした");
        done.store(true, Ordering::Relaxed);
        relay.join().expect("中継が panic した");

        for (i, h) in subs.into_iter().enumerate() {
            let got = h.join().expect("購読者が panic した");
            assert_eq!(got.len(), sent.len(), "購読者 {i} の受信枚数が違う");
            assert_eq!(got, sent, "購読者 {i} の受信列が送出列と違う");
        }
    });

    assert!(drain_all().is_empty(), "ハブに取り残しがある");
}

/// 購読者がリング容量より遅いとき: 落ちるのは新しい側で、受信 `pos` は
/// 先頭からの連続区間。窓ごとの Gap を並べると送出系列が復元でき、
/// `受信 + ドロップ = 送出` が保たれる。
#[test]
fn lagging_subscriber_drops_newest_and_gap_accounts_for_all() {
    let _s = serial();
    setup();
    let cap = telem::channel_cap() as u32;
    assert!(cap >= 64, "capacity が小さすぎる: {cap}");

    let mut expected_next_pos = 0u32;
    let mut total_sent = 0u64;
    let mut total_received = 0u64;
    let mut total_lost = 0u64;
    let mut gaps = Vec::new();

    // 窓ごとに「容量 + 超過分」を一気に送り、その後でゆっくり読む。
    for overflow in [0u32, 1, 37, cap / 2] {
        let send = cap + overflow;
        let before = telem::dropped();
        for i in 0..send {
            telem::emit(Frame::Token {
                session: 5,
                token: i,
                pos: expected_next_pos + i,
            });
        }
        let lost = (telem::dropped() - before) as u32;
        assert_eq!(lost, overflow, "overflow {overflow}: 超過分だけ落ちる");

        let got = drain_all();
        assert_eq!(got.len() as u32, cap, "受信は容量ぶん (窓 {overflow})");

        // 遅い購読者が受け取ったのは古い側 (先頭からの連続区間)。
        let mut last_pos: Option<u32> = None;
        for f in &got {
            let Frame::Token { pos, .. } = f else {
                panic!("想定外のフレーム: {f:?}");
            };
            assert_eq!(*pos, expected_next_pos, "受信が先頭からの連続区間でない");
            if let Some(prev) = last_pos {
                assert_eq!(*pos, prev + 1, "受信 pos が飛んだ");
            }
            last_pos = Some(*pos);
            expected_next_pos += 1;
        }

        // 購読側 (relay) と同じ規則で Gap を作り、往復させる。
        let gap = Frame::Gap { lost };
        assert_eq!(Frame::decode(&gap.encode()).expect("Gap の復号"), gap);
        expected_next_pos += lost;
        gaps.push(gap);

        total_sent += send as u64;
        total_received += got.len() as u64;
        total_lost += lost as u64;
    }

    assert!(total_lost > 0, "満杯に達していない (テストが弱い)");
    assert_eq!(
        total_received + total_lost,
        total_sent,
        "受信 + ドロップ = 送出"
    );

    // Gap を並べると、送出した pos の系列 (0..expected_next_pos) が復元できる。
    let lost_sum: u64 = gaps
        .iter()
        .map(|g| match g {
            Frame::Gap { lost } => *lost as u64,
            _ => 0,
        })
        .sum();
    assert_eq!(lost_sum, total_lost, "Gap の lost 合計がドロップ数と違う");
    assert_eq!(expected_next_pos as u64, total_sent, "系列の総数が合わない");
    assert!(drain_all().is_empty(), "ドレイン後に残っている");
}

/// 壊れた `Read` 実装: 一定バイト数までは返し、その後は I/O エラー。
struct FailingReader {
    data: Vec<u8>,
    pos: usize,
    fail_after: usize,
}

impl Read for FailingReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.fail_after {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "shutdown",
            ));
        }
        let n = (self.fail_after - self.pos)
            .min(out.len())
            .min(self.data.len() - self.pos);
        out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// EOF / 終了: 末尾改行なし・空行・壊れた行・I/O エラーのどれでも停止し、
/// 終端後の `next()` は何度でも `None`。ハブの受信もアイドル時に戻る。
#[test]
fn eof_and_shutdown_terminate_without_hanging() {
    // --- 末尾改行なし + 空行 + 空白行を吸収し、EOF で止まる。 ---
    let mut buf = Vec::new();
    write_frame_ndjson(&mut buf, &Frame::Gap { lost: 1 }).expect("書き出し");
    buf.extend_from_slice(b"\n   \n");
    write_frame_ndjson(&mut buf, &Frame::Gap { lost: 2 }).expect("書き出し");
    // 最後のフレームの末尾改行を落とす (ストリーム断)。
    assert_eq!(buf.pop(), Some(b'\n'));

    let mut it = NdjsonFrames::new(Cursor::new(buf));
    let first = it.next().expect("1 枚目が無い").expect("1 枚目の復号");
    let second = it.next().expect("2 枚目が無い").expect("2 枚目の復号");
    assert_eq!(first, Frame::Gap { lost: 1 });
    assert_eq!(second, Frame::Gap { lost: 2 });
    assert!(it.next().is_none(), "EOF で None にならない");
    assert!(it.next().is_none(), "終端後の next() が None でない");
    assert_eq!(it.line_no(), 4, "読んだ行数が違う");

    // --- 壊れた行は Err を 1 個返して次へ進み、その後の EOF で止まる。 ---
    let mut mixed = Vec::new();
    mixed.extend_from_slice(b"{not json}\n");
    write_frame_ndjson(&mut mixed, &Frame::Gap { lost: 3 }).expect("書き出し");
    let (frames, errors) = read_frames_ndjson(Cursor::new(mixed));
    assert_eq!(errors.len(), 1, "壊れた行が 1 個の Err になっていない");
    assert_eq!(errors[0].line, 1, "壊れた行の番号が違う");
    assert_eq!(frames, vec![Frame::Gap { lost: 3 }], "復号結果が違う");

    // --- 空入力は即 EOF (行数 0)。 ---
    let (frames, errors) = read_frames_ndjson(Cursor::new(Vec::new()));
    assert!(frames.is_empty() && errors.is_empty(), "空入力で何か出た");

    // --- I/O エラーは Err を返して停止し、以降は None。 ---
    let mut data = Vec::new();
    write_frame_ndjson(&mut data, &Frame::Gap { lost: 4 }).expect("書き出し");
    let cut = data.len() - 2; // 2 枚目のヘッダ途中で切れた状態からエラー。
    let failing = FailingReader {
        data,
        pos: 0,
        fail_after: cut,
    };
    let mut it = NdjsonFrames::new(BufReader::new(failing));
    let mut saw_err = false;
    let mut ok = 0usize;
    for item in &mut it {
        match item {
            Ok(_) => ok += 1,
            Err(_) => saw_err = true,
        }
    }
    assert!(saw_err, "I/O エラーが Err になっていない");
    assert_eq!(ok, 0, "途中で切れたフレームを成功として返した");
    assert!(it.next().is_none(), "I/O エラー後に None にならない");
    assert!(it.next().is_none(), "I/O エラー後の next() が停止しない");

    // --- ハブ: アイドル時はタイムアウトで戻る (待ち続けない)。 ---
    let _s = serial();
    setup();
    let t = Instant::now();
    assert!(
        telem::recv_global_timeout(Duration::from_millis(20)).is_none(),
        "空のハブからフレームが返った"
    );
    assert!(
        t.elapsed() < Duration::from_secs(2),
        "アイドル受信が戻らない (推定: {:?})",
        t.elapsed()
    );

    // 無効時も timeout で戻り、フレームは出ない。
    telem::set_enabled_for_tests(false);
    let t = Instant::now();
    assert!(telem::recv_global_timeout(Duration::from_millis(20)).is_none());
    assert!(
        t.elapsed() < Duration::from_secs(2),
        "無効時の受信が戻らない (推定: {:?})",
        t.elapsed()
    );
    telem::set_enabled_for_tests(true);
}
