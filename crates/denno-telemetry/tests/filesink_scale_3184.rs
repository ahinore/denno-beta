//! task 3184: `FileSink` の大規模キャプチャ (10,000 フレーム) の完全性・
//! サイズ会計・後始末の監査。
//!
//! 検証すること:
//!
//! 1. DNTL: 10,000 フレームを書いたとき、`SinkStats { frames, bytes }` が
//!    書いたフレーム数と `Frame::encode` の連結長に完全一致し、公開ファイル長
//!    とも一致する。読み戻しは `Frame::decode_prefix` で全フレームが元と一致し、
//!    消費バイトの合計がファイル長と一致する (余り・欠けなし)。
//! 2. NDJSON: 同じ 10,000 フレームで `SinkStats` が `frame_to_ndjson + '\n'` の
//!    合計長に一致し、`read_frames_ndjson` で全行がエラー無く元の列と一致する。
//! 3. 分割書き (`write_frames` を小分け) でも累積の `frames_written` /
//!    `bytes_written` が逐次正しく、finish 後の統計と一致する。
//! 4. どの経路でも `.tmp.` の残骸が 1 個も残らない。
//!
//! 注: 実 ENOSPC / SIGKILL は起こさない。サイズ会計と読み戻しの完全一致、
//! および一時ファイルの後始末だけを対象にする。

use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_telemetry::capture::{FileSink, Format};
use denno_telemetry::{frame_to_ndjson, read_frames_ndjson, Frame};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// テスト専用の一時ディレクトリ。終了時に `Drop` で消す。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno_t3184_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// ディレクトリ直下のエントリ名 (ソート済み)。
fn entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .expect("read_dir")
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    v.sort();
    v
}

/// `.tmp.` を含む残骸 (空であるべき)。
fn tmp_residue(dir: &Path) -> Vec<String> {
    entries(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp."))
        .collect()
}

/// 決定的な 10,000 フレーム列。全種別を巡回させ、可変長ペイロードも混ぜる。
fn big_frames(n: usize) -> Vec<Frame> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = i as u32;
        let f = match i % 8 {
            0 => Frame::Token {
                session: s % 97,
                token: 1000 + s,
                pos: s,
            },
            1 => Frame::Step {
                width: 1 + (s % 16),
                ns: 1_000_000 + s as u64 * 37,
            },
            2 => Frame::Gap { lost: s % 1000 },
            3 => Frame::OpSummary {
                ops: vec![(1, s as u64), (7, 2 * s as u64), (9, 3 * s as u64)],
            },
            4 => Frame::KvUsage {
                busy: vec![s % 2 == 0, true, false, s % 3 == 0],
                t_lens: vec![s, 0, 300, 65535],
            },
            5 => Frame::Prefill {
                session: s % 13,
                prompt_tokens: 3,
                ns: 9_000 + s as u64,
                tokens: vec![s, s + 1, s + 2],
            },
            6 => Frame::SessionAdmit {
                session: s,
                slot: s % 4,
                prompt_tokens: s % 512,
            },
            _ => Frame::SessionDone {
                session: s,
                reason: denno_telemetry::done_reason::END_TURN,
                output_tokens: s % 300,
            },
        };
        out.push(f);
    }
    out
}

/// DNTL の連結を先頭から読み、フレーム列と消費バイト合計を返す。
/// 各フレームが正準エンコードであること・末尾に余りが無いことも検査する。
fn read_dntl(bytes: &[u8]) -> (Vec<Frame>, usize) {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let (f, used) = Frame::decode_prefix(&bytes[off..]).unwrap_or_else(|e| {
            panic!(
                "frame at {off} failed to decode: {e} (total {} B)",
                bytes.len()
            )
        });
        assert!(used >= 6, "consumed too few bytes at {off}");
        assert_eq!(
            &bytes[off..off + used],
            &f.encode()[..],
            "frame at {off} is not the canonical encoding"
        );
        off += used;
        out.push(f);
    }
    assert_eq!(off, bytes.len(), "trailing bytes after last frame");
    (out, off)
}

#[test]
fn dntl_10k_frames_exact_stats_and_readback() {
    const N: usize = 10_000;
    let dir = TempDir::new("dntl10k");
    let path = dir.join("big.bin");
    let frames = big_frames(N);

    // 期待するバイト数 = 各フレームの正準エンコード長の合計。
    let expected_bytes: u64 = frames.iter().map(|f| f.encode().len() as u64).sum();

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    assert!(!path.exists(), "published before finish");

    // 途中経過の会計が逐次正しいこと (1,000 フレームごと)。
    let mut written = 0u64;
    let mut expected_so_far = 0u64;
    for chunk in frames.chunks(1_000) {
        sink.write_frames(chunk).expect("write_frames");
        written += chunk.len() as u64;
        expected_so_far += chunk.iter().map(|f| f.encode().len() as u64).sum::<u64>();
        assert_eq!(sink.frames_written(), written, "frames_written mid-stream");
        assert_eq!(
            sink.bytes_written(),
            expected_so_far,
            "bytes_written mid-stream"
        );
        assert!(!path.exists(), "published mid-stream");
    }
    assert_eq!(sink.frames_written(), N as u64);
    assert_eq!(sink.bytes_written(), expected_bytes);

    let stats = sink.finish().expect("finish");
    assert_eq!(stats.frames, N as u64, "stats.frames");
    assert_eq!(stats.bytes, expected_bytes, "stats.bytes");

    assert!(path.is_file(), "target not published");
    let file_len = fs::metadata(&path).expect("metadata").len();
    assert_eq!(file_len, stats.bytes, "file length != stats.bytes");

    let bytes = fs::read(&path).expect("read target");
    let (got, consumed) = read_dntl(&bytes);
    assert_eq!(got.len(), N, "read back frame count");
    assert_eq!(consumed, bytes.len(), "consumed != file length");
    assert_eq!(got, frames, "read back frames differ from written frames");
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "stale tmp after finish"
    );
    assert_eq!(
        entries(&dir.path),
        vec!["big.bin".to_string()],
        "unexpected entries"
    );
}

#[test]
fn ndjson_10k_frames_exact_stats_and_readback() {
    const N: usize = 10_000;
    let dir = TempDir::new("ndjson10k");
    let path = dir.join("big.ndjson");
    let frames = big_frames(N);

    // 期待するバイト数 = 各フレームの NDJSON 行 + '\n' の合計。
    let expected_bytes: u64 = frames
        .iter()
        .map(|f| frame_to_ndjson(f).len() as u64 + 1)
        .sum();

    let mut sink = FileSink::create(&path, Format::Ndjson).expect("create");
    let mut written = 0u64;
    let mut expected_so_far = 0u64;
    for chunk in frames.chunks(1_000) {
        sink.write_frames(chunk).expect("write_frames");
        written += chunk.len() as u64;
        expected_so_far += chunk
            .iter()
            .map(|f| frame_to_ndjson(f).len() as u64 + 1)
            .sum::<u64>();
        assert_eq!(sink.frames_written(), written, "frames_written mid-stream");
        assert_eq!(
            sink.bytes_written(),
            expected_so_far,
            "bytes_written mid-stream"
        );
    }

    let stats = sink.finish().expect("finish");
    assert_eq!(stats.frames, N as u64, "stats.frames");
    assert_eq!(stats.bytes, expected_bytes, "stats.bytes");

    let file_len = fs::metadata(&path).expect("metadata").len();
    assert_eq!(file_len, stats.bytes, "file length != stats.bytes");

    let text = fs::read_to_string(&path).expect("utf8 target");
    assert!(text.ends_with('\n'), "NDJSON must end with a newline");
    assert_eq!(text.lines().count(), N, "line count != frames");

    let file = fs::File::open(&path).expect("open target");
    let (got, errors) = read_frames_ndjson(BufReader::new(file));
    assert!(errors.is_empty(), "corrupt NDJSON lines: {errors:?}");
    assert_eq!(got.len(), N, "read back frame count");
    assert_eq!(got, frames, "read back frames differ from written frames");
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "stale tmp after finish"
    );
    assert_eq!(
        entries(&dir.path),
        vec!["big.ndjson".to_string()],
        "unexpected entries"
    );
}

/// drop (finish せず) 経路でも 10,000 フレームが完全に公開され、会計と
/// ファイル長が一致し、tmp が残らないこと。
#[test]
fn drop_after_10k_frames_publishes_complete_dntl() {
    const N: usize = 10_000;
    let dir = TempDir::new("drop10k");
    let path = dir.join("drop.bin");
    let frames = big_frames(N);
    let expected_bytes: u64 = frames.iter().map(|f| f.encode().len() as u64).sum();

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&frames).expect("write_frames");
    assert!(!path.exists(), "published before drop");
    let bytes_written = sink.bytes_written();
    assert_eq!(bytes_written, expected_bytes);
    drop(sink);

    assert!(path.is_file(), "drop did not publish");
    assert_eq!(
        fs::metadata(&path).expect("metadata").len(),
        bytes_written,
        "drop: file length != bytes_written"
    );
    let (got, consumed) = read_dntl(&fs::read(&path).expect("read target"));
    assert_eq!(consumed, bytes_written as usize);
    assert_eq!(got, frames, "drop: read back frames differ");
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "stale tmp after drop"
    );
}
