//! task 4764: `denno-telemetry` の敵対的入力監査。
//!
//! 信頼できないバイナリ (DNTL) / NDJSON 入力、リングバッファの容量境界と
//! ラップ、壊れた NDJSON キャプチャの読み戻し、統計の極値入力に対して
//! **fail-closed** (panic しない・過大確保しない・無限に増えない) ことを
//! 決定的に固定する。すべて CPU-only・外部依存なし。
//!
//! 注意: このクレートに「percentile / quantile」を計算する公開 API は無い
//! (監査時点で `src/` 全体を grep して 0 件)。統計面は [`RollingLayerStats`]
//! の窓内集計と [`topk_softmax`] の順序付き選択が該当するため、そこに
//! NaN / ±Inf / f64::MAX / u64::MAX を通して panic・不正比較が起きないことを
//! 確かめる。
//!
//! プロセスグローバルな送出ハブを触るテストは [`HUB_LOCK`] で直列化する
//! (タスク指定の `--test-threads=1` でも、他の実行形態で並列になっても
//! 会計が壊れないようにするため)。

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use denno_telemetry::capture::{FileSink, Format};
use denno_telemetry::{
    channel_cap, dropped, emit, frame_to_ndjson, parse_frame_line, put_varint_u32, put_varint_u64,
    read_frames_ndjson, set_enabled_for_tests, try_recv_nowait, Frame, NdjsonFrames,
    RollingLayerStats, MAX_FRAME_BYTES, MAX_NDJSON_LINE_BYTES,
};

/// 送出ハブ (プロセスグローバル) を触るテストの直列化。
static HUB_LOCK: Mutex<()> = Mutex::new(());

fn hub_guard() -> std::sync::MutexGuard<'static, ()> {
    HUB_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// 6 バイトのフレームヘッダ (magic 4B + version 1B + kind 1B)。
fn header(kind: u8) -> Vec<u8> {
    let mut v = Vec::from(*b"DNTL");
    v.push(1);
    v.push(kind);
    v
}

fn varint_u32(v: u32) -> Vec<u8> {
    let mut b = Vec::new();
    put_varint_u32(&mut b, v);
    b
}

fn varint_u64(v: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_varint_u64(&mut b, v);
    b
}

// ---------------------------------------------------------------------------
// DNTL ワイヤ: 切り詰めヘッダ / 不正 magic・version・kind
// ---------------------------------------------------------------------------

#[test]
fn wire_truncated_headers_and_bad_tags_fail_closed() {
    // 空 / magic の途中 / version 欠落。
    for input in [&b""[..], b"D", b"DN", b"DNTL", b"DNTL\x01", b"XNT\x01\x01"] {
        assert!(
            Frame::decode(input).is_err(),
            "header {input:?} は Err のはず"
        );
    }

    // 正常フレームの全プレフィックス (ヘッダ含む) は panic せず Err。
    let enc = Frame::Token {
        session: 7,
        token: 99,
        pos: 3,
    }
    .encode();
    for n in 0..enc.len() {
        let r = std::panic::catch_unwind(|| Frame::decode(&enc[..n]));
        assert!(r.is_ok(), "prefix {n} で panic");
        assert!(r.unwrap().is_err(), "prefix {n} は Err のはず");
    }
    assert_eq!(
        Frame::decode(&enc).unwrap(),
        Frame::Token {
            session: 7,
            token: 99,
            pos: 3
        }
    );

    // version 違い / 未知の kind タグ。
    let mut bad_ver = enc.clone();
    bad_ver[4] = 2;
    assert!(Frame::decode(&bad_ver).is_err(), "version 2 は拒否");
    for k in [0u8, 18, 200, 255] {
        let mut b = header(k);
        b.extend_from_slice(&[0, 0, 0]);
        assert!(Frame::decode(&b).is_err(), "kind {k} は拒否");
    }
}

#[test]
fn wire_huge_declared_lengths_reject_before_allocating() {
    let start = Instant::now();

    // ServerInfo の文字列長プレフィクスに u32::MAX。
    let mut b = header(1);
    b.extend_from_slice(&varint_u32(u32::MAX));
    let e = Frame::decode(&b).unwrap_err();
    assert!(e.contains("too large") || e.contains("大きすぎる"), "{e}");

    // Prefill の要素数に u32::MAX (varint 1 個だけ)。
    let mut b = header(4);
    b.extend_from_slice(&varint_u32(1)); // session
    b.extend_from_slice(&varint_u32(1)); // prompt_tokens
    b.extend_from_slice(&varint_u64(1)); // ns
    b.extend_from_slice(&varint_u32(u32::MAX));
    let e = Frame::decode(&b).unwrap_err();
    assert!(e.contains("大きすぎる") || e.contains("too large"), "{e}");

    // LayerAct の要素数に u32::MAX。
    let mut b = header(12);
    b.extend_from_slice(&varint_u32(0)); // layer
    b.extend_from_slice(&varint_u32(u32::MAX));
    assert!(Frame::decode(&b).is_err());

    // 1 フレーム上限 + 1 を宣言しても本体読み取りに進まない。
    let mut b = header(1);
    b.extend_from_slice(&varint_u32((MAX_FRAME_BYTES + 1) as u32));
    assert!(Frame::decode(&b).is_err());

    // 上限ちょうどの要素数でも、実バイトが足りなければ Err (確保は入力長以下)。
    let mut b = header(4);
    b.extend_from_slice(&varint_u32(0));
    b.extend_from_slice(&varint_u32(0));
    b.extend_from_slice(&varint_u64(0));
    b.extend_from_slice(&varint_u32(MAX_FRAME_BYTES as u32));
    assert!(Frame::decode(&b).is_err());

    assert!(
        start.elapsed() < Duration::from_secs(5),
        "過大長の拒否に時間がかかりすぎた: {:?}",
        start.elapsed()
    );
}

#[test]
fn wire_invalid_utf8_unknown_kind_and_trailing_garbage_are_errors() {
    // ServerInfo の model に不正 UTF-8。
    let mut b = header(1);
    b.extend_from_slice(&varint_u32(2));
    b.extend_from_slice(&[0xff, 0xfe]);
    let e = Frame::decode(&b).unwrap_err();
    assert!(e.contains("utf-8") || e.contains("utf8"), "{e}");

    // 末尾ゴミ (decode は完全一致のみ受理、decode_prefix は先頭だけ見る)。
    let one = Frame::Gap { lost: 9 }.encode();
    let two = Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    }
    .encode();
    let mut joined = one.clone();
    joined.extend_from_slice(&two);
    joined.push(0);
    assert!(Frame::decode(&joined).is_err(), "trailing bytes は拒否");
    let (f, used) = Frame::decode_prefix(&joined).unwrap();
    assert_eq!(f, Frame::Gap { lost: 9 });
    assert_eq!(used, one.len());
    let (f2, used2) = Frame::decode_prefix(&joined[used..]).unwrap();
    assert_eq!(
        f2,
        Frame::Token {
            session: 1,
            token: 2,
            pos: 3
        }
    );
    assert_eq!(used + used2, one.len() + two.len());
}

// ---------------------------------------------------------------------------
// NDJSON: 空 / 切り詰め / 不正 UTF-8 / NUL / 壊れた行の後の正常行
// ---------------------------------------------------------------------------

#[test]
fn ndjson_empty_truncated_and_corrupt_lines_recover() {
    // 空入力。
    let (frames, errs) = read_frames_ndjson(Cursor::new(Vec::<u8>::new()));
    assert!(frames.is_empty() && errs.is_empty());

    let good1 = frame_to_ndjson(&Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    });
    let good2 = frame_to_ndjson(&Frame::Step { width: 4, ns: 5 });

    // 末尾の行が改行無しで途中で切れている → 先行行は読め、最後は Err。
    let mut input = Vec::new();
    input.extend_from_slice(good1.as_bytes());
    input.push(b'\n');
    input.extend_from_slice(b"{\"kind\":\"token\",\"session\":1");
    let (frames, errs) = read_frames_ndjson(Cursor::new(input));
    assert_eq!(frames.len(), 1, "壊れた最終行より前は読める");
    assert_eq!(
        frames[0],
        Frame::Token {
            session: 1,
            token: 2,
            pos: 3
        }
    );
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].line, 2);

    // 非 UTF-8 バイトを含む行 → 1 エラー、その後の正常行は回復。
    let mut input = Vec::new();
    input.extend_from_slice(&[0xff, 0xfe, 0xfd, b'\n']);
    input.extend_from_slice(good2.as_bytes());
    input.push(b'\n');
    let (frames, errs) = read_frames_ndjson(Cursor::new(input));
    assert_eq!(errs.len(), 1);
    assert!(
        errs[0].message.contains("invalid utf-8"),
        "{}",
        errs[0].message
    );
    assert_eq!(frames, vec![Frame::Step { width: 4, ns: 5 }]);
    assert_eq!(errs[0].line, 1);

    // 行末の NUL (JSON の後のゴミ) と、文字列中の生 NUL。
    let mut input = Vec::new();
    input.extend_from_slice(good1.as_bytes());
    input.push(0);
    input.push(b'\n');
    input.extend_from_slice(
        b"{\"kind\":\"token\",\"session\":1,\"token\":2,\"pos\":3,\"x\":\"a\0b\"}",
    );
    input.push(b'\n');
    input.extend_from_slice(good2.as_bytes());
    input.push(b'\n');
    let (frames, errs) = read_frames_ndjson(Cursor::new(input));
    assert_eq!(errs.len(), 2, "NUL 付き 2 行はどちらも Err: {errs:?}");
    assert_eq!(frames.len(), 1, "末尾の正常行は読める");
    assert_eq!(frames[0], Frame::Step { width: 4, ns: 5 });
    assert_eq!(errs[0].line, 1);
    assert_eq!(errs[1].line, 2);
}

#[test]
fn ndjson_overlong_line_is_discarded_and_stream_resumes() {
    // 改行の無い巨大行 (上限 + 少し) は内容を保持せず 1 エラー。
    let mut input = Vec::with_capacity(MAX_NDJSON_LINE_BYTES + 64);
    input.resize(MAX_NDJSON_LINE_BYTES + 32, b'a');
    input.push(b'\n');
    let good = frame_to_ndjson(&Frame::Gap { lost: 1 });
    input.extend_from_slice(good.as_bytes());
    input.push(b'\n');

    let mut it = NdjsonFrames::new(Cursor::new(input));
    let first = it.next().expect("overlong 行の Err");
    let e = first.unwrap_err();
    assert!(e.message.contains("line too long"), "{}", e.message);
    assert_eq!(e.line, 1);
    let second = it.next().expect("次の正常行");
    assert_eq!(second.unwrap(), Frame::Gap { lost: 1 });
    assert_eq!(it.line_no(), 2);
    assert!(it.next().is_none());
}

// ---------------------------------------------------------------------------
// NDJSON / DNTL ファイルシンク: 空・往復・末尾切れからの回復
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "denno-tel-4764-{}-{}-{}",
            std::process::id(),
            tag,
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).expect("temp dir");
        Self(p)
    }
    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn ndjson_sink_roundtrip_and_truncated_tail_recovery() {
    let dir = TempDir::new("ndjson");
    let path = dir.path().join("trace.ndjson");

    // 空ファイル → 0 フレーム 0 エラー。
    std::fs::write(&path, b"").unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let (frames, errs) = read_frames_ndjson(std::io::BufReader::new(f));
    assert!(frames.is_empty() && errs.is_empty());

    // シンクで 3 フレーム書いて往復。
    let src = vec![
        Frame::ServerInfo {
            model: "m".into(),
            model_id: "id".into(),
            quant: "q4".into(),
            slots: 1,
            context: 2,
            layers: 3,
        },
        Frame::Token {
            session: 1,
            token: 2,
            pos: 3,
        },
        Frame::Step {
            width: u32::MAX,
            ns: u64::MAX,
        },
    ];
    {
        let mut sink = FileSink::create(&path, Format::Ndjson).unwrap();
        assert_eq!(sink.write_frames(&src).unwrap(), 3);
        let stats = sink.finish().unwrap();
        assert_eq!(stats.frames, 3);
    }
    let f = std::fs::File::open(&path).unwrap();
    let (frames, errs) = read_frames_ndjson(std::io::BufReader::new(f));
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(frames, src, "NDJSON 往復 (u64::MAX / u32::MAX 含む)");

    // 末尾フレームを途中で切る (クラッシュ相当) → 先行フレームは読める。
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes.last(), Some(&b'\n'), "正常終了時は改行で終わる");
    std::fs::write(&path, &bytes[..bytes.len() - 7]).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let (frames, errs) = read_frames_ndjson(std::io::BufReader::new(f));
    assert_eq!(frames.len(), 2, "切れる前の 2 行は読める");
    assert_eq!(errs.len(), 1, "切れた最終行は 1 エラー: {errs:?}");
    assert_eq!(errs[0].line, 3);
}

#[test]
fn dntl_sink_truncated_tail_decodes_prefixes_only() {
    let dir = TempDir::new("dntl");
    let path = dir.path().join("trace.bin");
    let src = vec![
        Frame::Gap { lost: 1 },
        Frame::Token {
            session: 2,
            token: 3,
            pos: 4,
        },
        Frame::Prefill {
            session: 1,
            prompt_tokens: 2,
            ns: 3,
            tokens: vec![10, 11, 12],
        },
    ];
    {
        let mut sink = FileSink::create(&path, Format::Dntl).unwrap();
        assert_eq!(sink.write_frames(&src).unwrap(), 3);
        sink.finish().unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    // 最後のフレームを 2 バイト削る。
    std::fs::write(&path, &bytes[..bytes.len() - 2]).unwrap();
    let bytes = std::fs::read(&path).unwrap();

    let mut off = 0usize;
    let mut got = Vec::new();
    while off < bytes.len() {
        match Frame::decode_prefix(&bytes[off..]) {
            Ok((f, used)) => {
                assert!(used > 0);
                off += used;
                got.push(f);
            }
            Err(_) => break,
        }
    }
    assert_eq!(got, src[..2], "切れた末尾フレームは Err で打ち切る");
}

// ---------------------------------------------------------------------------
// リングバッファ: 容量 0 / 1、ラップ順序、有界メモリ
// ---------------------------------------------------------------------------

#[test]
fn ring_capacity_zero_and_one_and_wrap_order() {
    // 層数 0: どこも範囲外。
    let s = RollingLayerStats::new(0, 0);
    assert_eq!(s.window(), 1, "窓長 0 は 1 に切り上げ");
    assert_eq!(s.stats(0), None);
    assert_eq!(s.total_samples(), 0);

    // 容量 0 は 1 に丸められ、空統計は count 0 / 0 値 (0 除算しない)。
    let s = RollingLayerStats::new(1, 0);
    let st = s.stats(0).unwrap();
    assert_eq!((st.count, st.min, st.max, st.mean), (0, 0.0, 0.0, 0.0));

    // 容量 1: 常に最後の 1 個。
    let mut s = RollingLayerStats::new(1, 1);
    for v in [7.0f32, -2.0, 100.0] {
        assert!(s.push(0, v));
    }
    let st = s.stats(0).unwrap();
    assert_eq!(
        (st.count, st.min, st.max, st.mean),
        (1, 100.0, 100.0, 100.0)
    );

    // ラップ後の順序保持: window=2 に 5,1,9 → 直近は {1,9}。
    let mut s = RollingLayerStats::new(1, 2);
    for v in [5.0f32, 1.0, 9.0] {
        assert!(s.push(0, v));
    }
    let st = s.stats(0).unwrap();
    assert_eq!((st.count, st.min, st.max, st.mean), (2, 1.0, 9.0, 5.0));

    // window=3 に 9,1,5,2,7 → 直近 {5,2,7}。
    let mut s = RollingLayerStats::new(1, 3);
    for v in [9.0f32, 1.0, 5.0, 2.0, 7.0] {
        assert!(s.push(0, v));
    }
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 3);
    assert_eq!(st.min, 2.0);
    assert_eq!(st.max, 7.0);
    assert!((st.mean - 14.0 / 3.0).abs() < 1e-6, "mean={}", st.mean);

    // 大量 push でも保持数は窓長で頭打ち (メモリは構築時固定)。
    let mut big = RollingLayerStats::new(1, 7);
    for i in 0..100_000u32 {
        assert!(big.push(0, (i % 11) as f32));
    }
    assert_eq!(big.total_samples(), 7);
    assert_eq!(big.stats(0).unwrap().count, 7);

    // reset / 範囲外。
    assert!(big.reset_layer(0));
    assert!(!big.reset_layer(1));
    assert_eq!(big.total_samples(), 0);
    big.push(0, 1.0);
    big.reset();
    assert_eq!(big.total_samples(), 0);
}

// ---------------------------------------------------------------------------
// 統計 / 順序付き選択: 空・1 個・全同値・NaN / ±Inf / 極値
// ---------------------------------------------------------------------------

#[test]
fn stats_extremes_do_not_panic_or_miscompare() {
    // 1 個。
    let mut s = RollingLayerStats::new(1, 8);
    assert!(s.push(0, -3.5));
    let st = s.stats(0).unwrap();
    assert_eq!((st.count, st.min, st.max, st.mean), (1, -3.5, -3.5, -3.5));

    // 全同値。
    let mut s = RollingLayerStats::new(1, 8);
    for _ in 0..5 {
        assert!(s.push(0, 42.0));
    }
    let st = s.stats(0).unwrap();
    assert_eq!((st.count, st.min, st.max, st.mean), (5, 42.0, 42.0, 42.0));

    // NaN / ±Inf / f64::MAX (f32 では Inf) は棄却され、窓を乱さない。
    let mut s = RollingLayerStats::new(1, 8);
    assert!(s.push(0, 1.0));
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f64::MAX as f32,
        f64::MIN as f32,
    ] {
        assert!(!s.push(0, bad), "{bad} は棄却");
    }
    assert_eq!(s.rejected(0), Some(5));
    let st = s.stats(0).unwrap();
    assert_eq!((st.count, st.min, st.max), (1, 1.0, 1.0));

    // f32::MAX / u64::MAX 相当 (有限) は受理され、集計は有限のまま。
    let mut s = RollingLayerStats::new(1, 4);
    assert!(s.push(0, f32::MAX));
    assert!(s.push(0, u64::MAX as f32));
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 2);
    assert!(st.min.is_finite() && st.max.is_finite() && st.mean.is_finite());
    assert_eq!(st.max, f32::MAX);
    assert!(st.min > 0.0);

    // topk_softmax: 極値・非有限でも panic せず、確率は有限 [0,1]。
    for logits in [
        vec![],
        vec![f32::NAN],
        vec![f32::INFINITY, f32::NEG_INFINITY, 0.0],
        vec![f64::MAX as f32, u64::MAX as f32, f32::MAX],
        vec![
            f32::NAN,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            u64::MAX as f32,
        ],
    ] {
        let t = denno_telemetry::topk_softmax(&logits, 3);
        assert!(
            t.entropy.is_finite() && t.entropy >= 0.0,
            "entropy={}",
            t.entropy
        );
        for (_, p) in &t.entries {
            assert!(p.is_finite() && (0.0..=1.0).contains(p), "p={p}");
        }
    }

    // u64::MAX の varint 往復 (整数経路の極値)。
    let mut b = Vec::new();
    put_varint_u64(&mut b, u64::MAX);
    let (v, n) = denno_telemetry::get_varint_u64(&b).unwrap();
    assert_eq!((v, n), (u64::MAX, b.len()));

    // NDJSON 経由でも u64::MAX / u32::MAX が精度を落とさない。
    let f = Frame::Step {
        width: u32::MAX,
        ns: u64::MAX,
    };
    let back = parse_frame_line(&frame_to_ndjson(&f)).unwrap();
    assert_eq!(back, f);
}

// ---------------------------------------------------------------------------
// 送出ハブ: 遅い購読者 / 停止した購読者 / 同時バースト
// ---------------------------------------------------------------------------

/// チャネルを空にする (ハブ未初期化なら何もしない)。
fn drain_hub() -> u64 {
    let mut n = 0u64;
    while try_recv_nowait().is_some() {
        n += 1;
    }
    n
}

#[test]
fn hub_slow_and_stopped_subscriber_never_blocks_and_stays_bounded() {
    let _g = hub_guard();
    set_enabled_for_tests(true);
    let _ = drain_hub();
    let cap = channel_cap();
    assert!(cap >= 1);

    // 購読者が止まった状態 (受信しない) で容量 + 余剰を送出。
    // try_send だけなので emit はブロックせず、溢れは即ドロップ。
    let base = dropped();
    let extra = 5_000u32;
    let start = Instant::now();
    for i in 0..(cap as u32 + extra) {
        emit(Frame::Step {
            width: i,
            ns: i as u64,
        });
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "emit が遅すぎる: {elapsed:?}"
    );
    assert_eq!(
        dropped() - base,
        extra as u64,
        "溢れた分だけドロップし、受信は容量で頭打ち"
    );

    // 受信を再開すると、容量ぶんだけ順序どおり取り出せる (有界)。
    let mut got = 0u32;
    while let Some(f) = try_recv_nowait() {
        match f {
            Frame::Step { width, .. } => assert_eq!(width, got, "順序保持"),
            other => panic!("unexpected frame: {other:?}"),
        }
        got += 1;
    }
    assert_eq!(got as usize, cap, "チャネルには容量ぶんしか残らない");
    assert!(drain_hub() == 0);

    // 購読者が完全に離脱した後も emit は即戻る。まず容量まで埋め、その後の
    // 送出は全てドロップ計上される (受信されないので有界のまま)。
    let base = dropped();
    for i in 0..cap {
        emit(Frame::Gap { lost: i as u32 });
    }
    assert_eq!(dropped(), base, "空のチャネルへは容量まで受け付ける");
    for _ in 0..1000 {
        emit(Frame::Gap { lost: 0 });
    }
    assert_eq!(dropped() - base, 1000, "受信されない分は全てドロップ計上");
    assert_eq!(drain_hub() as usize, cap, "保持は容量で頭打ち");
}

#[test]
fn hub_concurrent_burst_with_slow_consumer_accounts_every_frame() {
    let _g = hub_guard();
    set_enabled_for_tests(true);
    let _ = drain_hub();
    let base = dropped();

    let producers = 4usize;
    let per = 3_000u32;
    let total = producers as u32 * per;
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let consumer = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut n = 0u32;
            while !stop.load(Ordering::Relaxed) {
                if try_recv_nowait().is_some() {
                    n += 1;
                } else {
                    // 遅い購読者: 空振り時だけ少し待つ。
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            while try_recv_nowait().is_some() {
                n += 1;
            }
            n
        })
    };

    let mut handles = Vec::new();
    for p in 0..producers {
        handles.push(std::thread::spawn(move || {
            for i in 0..per {
                emit(Frame::Step {
                    width: p as u32,
                    ns: i as u64,
                });
            }
        }));
    }

    let deadline = Instant::now() + Duration::from_secs(30);
    for h in handles {
        h.join().expect("producer panicked");
        assert!(
            Instant::now() < deadline,
            "producer が遅すぎる (deadlock 疑い)"
        );
    }
    // 生産完了後に受信ループを止め、残りを数える。
    stop.store(true, Ordering::Relaxed);
    let received = consumer.join().expect("consumer panicked");
    let lost = dropped() - base;

    assert_eq!(
        received as u64 + lost,
        total as u64,
        "received={received} dropped={lost} total={total}"
    );
    assert!(drain_hub() == 0, "join 後に残りが無い");
}

// 統計の窓内 min/max/mean が「直近 window 個」であることは上のリングテストで
// 固定済み。percentile 相当の API が無いため、これ以上の統計面は無い。
#[allow(dead_code)]
fn _percentile_api_absent_note() {}
