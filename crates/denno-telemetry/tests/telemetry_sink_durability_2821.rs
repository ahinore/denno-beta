//! task 2821: denno-telemetry のキャプチャ (ファイル) シンクの永続性監査。
//!
//! 検証すること:
//!
//! 1. DNTL / NDJSON を書き、`drop` / `finish` でフラッシュされ、開き直して
//!    フレーム数と payload が完全一致する (末尾欠け・余計なバイトが無い)。
//! 2. 書けない公開先 (親が無い・親がファイル・公開先がディレクトリ・
//!    読み取り専用ディレクトリ) は panic せず `Err` を返し、`.tmp` の
//!    残骸を残さない。
//! 3. 並行ライタ (8 本) と短い open/write/close の繰り返しでもフレーム
//!    境界が壊れない。
//! 4. 書き込み途中で公開先がディレクトリに化けた場合 (rename 失敗) は
//!    `Err` + 一時ファイル削除で、既存の公開先を壊さない。
//!
//! 注: 本物の ENOSPC (ディスク満杯) は mount 権限が要るため、ここでは
//! 同じ失敗経路 (write / rename の `Err` → 一時ファイル削除) を権限・
//! パス種別のエラー注入で覆う。REPORT に明記する。

use std::fs;
use std::io::BufReader;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use denno_telemetry::capture::{FileSink, Format};
use denno_telemetry::{read_frames_ndjson, Frame};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// テスト専用の一時ディレクトリ。終了時に `Drop` で消す。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno_t2821_{}_{}_{}",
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
        // 読み取り専用にしたディレクトリを戻してから消す。
        let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// ディレクトリ直下の `.tmp` を含むエントリ名 (残骸検査用)。
fn entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .expect("read_dir")
        .map(|e| e.expect("dir entry").file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

fn tmp_residue(dir: &Path) -> Vec<String> {
    entries(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp."))
        .collect()
}

/// 決定的なフレーム列 (全 kind を 1 巡し、値を index で変える)。
fn frames(n: usize, seed: u32) -> Vec<Frame> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = seed.wrapping_add(i as u32);
        let f = match i % 10 {
            0 => Frame::Token {
                session: s,
                token: 1000 + s,
                pos: i as u32,
            },
            1 => Frame::Step {
                width: 1 + (s % 8),
                ns: 1_000_000 + s as u64 * 37,
            },
            2 => Frame::Gap { lost: s },
            3 => Frame::OpSummary {
                ops: vec![(1, s as u64), (7, 2 * s as u64)],
            },
            4 => Frame::KvUsage {
                busy: vec![s % 2 == 0, true, false],
                t_lens: vec![s as u32, 0, 300],
            },
            5 => Frame::Prefill {
                session: s,
                prompt_tokens: 3,
                ns: 9_000 + s as u64,
                tokens: vec![s, s + 1, s + 2],
            },
            6 => Frame::SessionAdmit {
                session: s,
                slot: s % 4,
                prompt_tokens: s,
            },
            7 => Frame::SessionDone {
                session: s,
                reason: denno_telemetry::done_reason::END_TURN,
                output_tokens: s,
            },
            8 => Frame::LayerRun {
                layer: (s % 48) as u16,
                ops: vec![(0, 10), (2, 20), (5, 30)],
            },
            _ => Frame::RoleAct {
                layer: (s % 48) as u16,
                attn: 0x3c00,
                gdn: 0x3800,
                router: s as u16,
                shex: 0,
                ple: 0x0001,
            },
        };
        out.push(f);
    }
    out
}

/// DNTL の連結を先頭から読み、フレーム列と総バイト数を返す。
/// 各フレームは再 encode とバイト一致することも確かめる (境界の検証)。
fn read_dntl(bytes: &[u8]) -> (Vec<Frame>, usize) {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let (f, used) = Frame::decode_prefix(&bytes[off..]).unwrap_or_else(|e| {
            panic!("frame at {off} failed to decode: {e} (total {} B)", bytes.len())
        });
        let enc = f.encode();
        assert!(used >= 6, "consumed too few bytes at {off}");
        assert_eq!(
            &bytes[off..off + used],
            &enc[..],
            "frame at {off} is not the canonical encoding"
        );
        off += used;
        out.push(f);
    }
    assert_eq!(off, bytes.len(), "trailing bytes after last frame");
    (out, off)
}

#[test]
fn dntl_drop_flushes_and_reopens_exact() {
    let dir = TempDir::new("dntl");
    let path = dir.join("capture.bin");
    let want = frames(97, 11);

    {
        let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
        assert_eq!(sink.format(), Format::Dntl);
        assert_eq!(sink.write_frames(&want).expect("write"), want.len());
        assert_eq!(sink.frames_written(), want.len() as u64);
        // drop が flush + 公開を行う。
    }

    assert!(path.is_file(), "drop did not publish the capture file");
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");

    let bytes = fs::read(&path).expect("read back");
    let (got, consumed) = read_dntl(&bytes);
    assert_eq!(got, want, "frame payloads diverged after reopen");
    assert_eq!(consumed, bytes.len());

    // ファイル長は encode 長の合計と一致する。
    let expected: usize = want.iter().map(|f| f.encode().len()).sum();
    assert_eq!(bytes.len(), expected);
    assert_eq!(fs::metadata(&path).unwrap().len(), expected as u64);
}

#[test]
fn ndjson_finish_flushes_and_reopens_exact() {
    let dir = TempDir::new("ndjson");
    let path = dir.join("capture.ndjson");
    let want = frames(64, 3);

    let mut sink = FileSink::create(&path, Format::Ndjson).expect("create");
    assert_eq!(sink.write_frames(&want).expect("write"), want.len());
    // 明示的な flush はデータだけ永続化する (公開はまだ)。
    sink.flush().expect("flush");
    assert!(!path.exists(), "flush must not publish before finish");
    let stats = sink.finish().expect("finish");
    assert_eq!(stats.frames, want.len() as u64);

    let file = fs::File::open(&path).expect("open");
    let (got, errors) = read_frames_ndjson(BufReader::new(file));
    assert!(errors.is_empty(), "corrupt NDJSON lines: {errors:?}");
    assert_eq!(got, want);
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");

    // 1 行 1 フレーム + 末尾改行であること。
    let text = fs::read_to_string(&path).expect("utf8");
    assert!(text.ends_with('\n'));
    assert_eq!(text.lines().count(), want.len());
    assert_eq!(text.len() as u64, stats.bytes);
}

#[test]
fn empty_sink_publishes_empty_file_without_tmp() {
    let dir = TempDir::new("empty");
    for (name, fmt) in [("a.bin", Format::Dntl), ("a.ndjson", Format::Ndjson)] {
        let path = dir.join(name);
        let sink = FileSink::create(&path, fmt).expect("create");
        let stats = sink.finish().expect("finish");
        assert_eq!(stats.frames, 0);
        assert_eq!(stats.bytes, 0);
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);
    }
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn missing_parent_returns_err_without_residue() {
    let dir = TempDir::new("noparent");
    let path = dir.path.join("does-not-exist").join("x.bin");
    let err = FileSink::create(&path, Format::Dntl).expect_err("must fail");
    assert!(
        matches!(
            err.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
        ),
        "unexpected error kind: {err:?}"
    );
    assert!(!path.exists());
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn parent_is_a_file_returns_err_without_residue() {
    let dir = TempDir::new("parentfile");
    let parent = dir.join("plain.txt");
    fs::write(&parent, b"not a directory").unwrap();
    let path = parent.join("x.bin");
    let err = FileSink::create(&path, Format::Dntl).expect_err("must fail");
    assert!(
        matches!(
            err.kind(),
            std::io::ErrorKind::NotADirectory | std::io::ErrorKind::AlreadyExists
        ),
        "unexpected error kind: {err:?}"
    );
    assert_eq!(fs::read(&parent).unwrap(), b"not a directory");
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn directory_target_returns_err_without_touching_it() {
    let dir = TempDir::new("dirtarget");
    let target = dir.join("capture.bin");
    fs::create_dir(&target).unwrap();
    fs::write(target.join("keep"), b"keep me").unwrap();

    let err = FileSink::create(&target, Format::Dntl).expect_err("must fail");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err:?}");
    assert!(target.is_dir(), "target directory was removed");
    assert_eq!(fs::read(target.join("keep")).unwrap(), b"keep me");
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn read_only_directory_returns_err_without_residue() {
    let dir = TempDir::new("readonly");
    let ro = dir.join("ro");
    fs::create_dir(&ro).unwrap();
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).unwrap();

    let path = ro.join("x.bin");
    let err = FileSink::create(&path, Format::Dntl).expect_err("must fail");
    assert!(
        matches!(
            err.kind(),
            std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem
        ),
        "unexpected error kind: {err:?}"
    );
    assert!(!path.exists());
    assert_eq!(entries(&ro), Vec::<String>::new(), "residue in read-only dir");
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn rename_failure_removes_tmp_and_keeps_existing_target() {
    let dir = TempDir::new("renamefail");
    let path = dir.join("capture.bin");
    // 直前の正常なキャプチャ (壊してはいけない既存ファイル)。
    fs::write(&path, b"old-capture").unwrap();

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&frames(5, 1)).expect("write");
    // create 後に公開先をディレクトリへ差し替える (rename が必ず失敗する)。
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();

    let err = sink.finish().expect_err("rename must fail");
    assert!(
        matches!(
            err.kind(),
            std::io::ErrorKind::IsADirectory
                | std::io::ErrorKind::Other
                | std::io::ErrorKind::PermissionDenied
        ),
        "unexpected error kind: {err:?}"
    );
    assert!(path.is_dir(), "target directory was replaced");
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn concurrent_writers_preserve_framing() {
    let dir = Arc::new(TempDir::new("concurrent"));
    let mut handles = Vec::new();
    for t in 0..8u32 {
        let dir = Arc::clone(&dir);
        handles.push(std::thread::spawn(move || {
            let path = dir.join(&format!("w{t}.bin"));
            let want = frames(200, 100 * t);
            let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
            sink.write_frames(&want).expect("write");
            sink.finish().expect("finish");
            let bytes = fs::read(&path).expect("read");
            let (got, _) = read_dntl(&bytes);
            assert_eq!(got, want, "writer {t}: payload mismatch");
        }));
    }
    for h in handles {
        h.join().expect("writer thread panicked");
    }
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn rapid_open_write_close_cycles_preserve_framing() {
    let dir = TempDir::new("cycles");
    let path = dir.join("rot.bin");
    for i in 0..50usize {
        let want = frames(i % 4, i as u32);
        let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
        sink.write_frames(&want).expect("write");
        if i % 3 == 0 {
            sink.finish().expect("finish");
        } else {
            // 明示的に drop して公開させる (ループ末尾の暗黙 drop では
            // 読み戻しが先に走ってしまう)。
            drop(sink);
        }
        let bytes = fs::read(&path).expect("read after close");
        let (got, _) = read_dntl(&bytes);
        assert_eq!(got, want, "cycle {i}");
        assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "cycle {i}: stale tmp");
    }
}
