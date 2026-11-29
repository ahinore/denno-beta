//! task 3101: `denno-telemetry` の `capture::FileSink` の crash-recovery /
//! 一時ファイル / 並行リーダー監査。
//!
//! 検証すること:
//!
//! 1. `finish` 前にハンドルを落としても (drop)、書いたフレーム列が完全な形で
//!    公開され、`bytes_written()` と公開ファイル長が一致する (DNTL / NDJSON)。
//! 2. 書き込み途中でプロセスが落ちた状況 (tmp に完全フレーム + 途中で切れた
//!    末尾、commit 無し) でも、公開パスは直前の完全なスナップショットのまま
//!    で、壊れた内容は決して公開されない。
//! 3. 既存の公開パスが壊れた (末尾が途中で切れた) キャプチャでも、`flush`
//!    では触らず、`finish` で完全なスナップショットに原子的に置き換わる。
//! 4. commit (rename) が失敗する drop は公開先を壊さず、tmp を残さない。
//! 5. 親ディレクトリが読み取り専用になった後の `finish` は
//!    `PermissionDenied` を返し、公開先を変えない (tmp は削除できないので残る)。
//! 6. 同じ公開パスへの 2 本のシンクは、それぞれ `finish` した時点の完全な
//!    スナップショットだけを公開する (最後の finish が勝つ)。
//! 7. 並行リーダーは部分的なフレーム列 (torn snapshot) を一切観測しない。
//!
//! 注: 本物の ENOSPC や SIGKILL は起こせないため、同じ失敗経路
//! (write 中の tmp / rename の `Err`) を tmp の切り詰め・権限変更・
//! `mem::forget` で再現している。REPORT_P3101.md に明記する。

use std::fs;
use std::io::BufReader;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
            "denno_t3101_{}_{}_{}",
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

/// ディレクトリ直下のエントリ名 (残骸検査用)。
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

fn tmp_residue(dir: &Path) -> Vec<String> {
    entries(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp."))
        .collect()
}

/// 世代 `gen` のスナップショット。全フレームが同じ `session` (= gen) を
/// 持ち、フレーム数も gen から一意に決まるので、リーダーは「混ざった
/// スナップショット」を検出できる。
fn snapshot(gen: u32) -> Vec<Frame> {
    let n = 5 + (gen % 7) as usize;
    (0..n)
        .map(|i| Frame::Token {
            session: gen,
            token: gen.wrapping_mul(1000).wrapping_add(i as u32),
            pos: i as u32,
        })
        .collect()
}

fn dntl_bytes(frames: &[Frame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        out.extend_from_slice(&f.encode());
    }
    out
}

/// DNTL の連結を先頭から完全に読み切る。途中で切れた末尾・余計なバイトは panic。
fn read_dntl_exact(bytes: &[u8]) -> Vec<Frame> {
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
        off += used;
        out.push(f);
    }
    assert_eq!(off, bytes.len(), "trailing bytes after last frame");
    out
}

/// 途中で切れた末尾を許すデコード (tmp の検査用)。完全なフレーム列と、
/// 末尾の失敗理由を返す。
fn decode_dntl_lenient(bytes: &[u8]) -> (Vec<Frame>, Option<String>) {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        match Frame::decode_prefix(&bytes[off..]) {
            Ok((f, used)) => {
                off += used;
                out.push(f);
            }
            Err(e) => return (out, Some(e)),
        }
    }
    (out, None)
}

#[test]
fn drop_before_finish_publishes_complete_snapshot() {
    let dir = TempDir::new("drop");
    for (name, fmt) in [("a.bin", Format::Dntl), ("a.ndjson", Format::Ndjson)] {
        let path = dir.join(name);
        let want = snapshot(3);

        let mut sink = FileSink::create(&path, fmt).expect("create");
        for f in &want {
            sink.write_frame(f).expect("write_frame");
        }
        assert!(!path.exists(), "{name}: published before drop");
        assert_eq!(sink.frames_written(), want.len() as u64);
        let bytes_written = sink.bytes_written();
        // finish せずにハンドルを落とす (drop が flush + 公開を行う)。
        drop(sink);

        assert!(path.is_file(), "{name}: drop did not publish");
        assert_eq!(
            fs::metadata(&path).unwrap().len(),
            bytes_written,
            "{name}: bytes_written() does not match the published file length"
        );
        match fmt {
            Format::Dntl => assert_eq!(read_dntl_exact(&fs::read(&path).unwrap()), want, "{name}"),
            Format::Ndjson => {
                let file = fs::File::open(&path).expect("open");
                let (got, errors) = read_frames_ndjson(BufReader::new(file));
                assert!(errors.is_empty(), "{name}: corrupt NDJSON: {errors:?}");
                assert_eq!(got, want, "{name}");
            }
        }
        assert_eq!(
            tmp_residue(&dir.path),
            Vec::<String>::new(),
            "{name}: stale tmp"
        );
    }
}

#[test]
fn crash_torn_tmp_never_reaches_published_path() {
    let dir = TempDir::new("torn");
    let path = dir.join("capture.bin");

    // 直前の正常なスナップショット (壊してはいけない)。
    let good = snapshot(1);
    {
        let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
        sink.write_frames(&good).expect("write");
        sink.finish().expect("finish");
    }
    let baseline = fs::read(&path).expect("read baseline");
    assert_eq!(read_dntl_exact(&baseline), good);

    // 次の世代を書き、flush したところで「プロセスが落ちた」状況を作る。
    let want = snapshot(2);
    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&want).expect("write");
    sink.flush().expect("flush");

    let tmps = tmp_residue(&dir.path);
    assert_eq!(
        tmps.len(),
        1,
        "expected exactly one tmp while writing: {tmps:?}"
    );
    let tmp = dir.join(&tmps[0]);
    let len = fs::metadata(&tmp).unwrap().len();
    assert!(len > 0, "tmp is empty after flush");
    // 最後の 1 バイトを落とす = 書き込み途中で切れた tmp。
    fs::OpenOptions::new()
        .write(true)
        .open(&tmp)
        .unwrap()
        .set_len(len - 1)
        .unwrap();
    // commit (rename) を一切走らせずにハンドルを失う。
    std::mem::forget(sink);

    // 公開パスは前の完全なスナップショットのまま。
    assert_eq!(
        fs::read(&path).unwrap(),
        baseline,
        "an aborted sink changed the published file"
    );
    assert_eq!(read_dntl_exact(&fs::read(&path).unwrap()), good);

    // tmp は完全なフレーム列 + 途中で切れた末尾。
    let torn = fs::read(&tmp).expect("read torn tmp");
    let (prefix, err) = decode_dntl_lenient(&torn);
    assert_eq!(
        prefix,
        want[..want.len() - 1],
        "tmp prefix is not a clean frame prefix"
    );
    assert!(err.is_some(), "truncated tmp unexpectedly decoded cleanly");

    fs::remove_file(&tmp).expect("cleanup torn tmp");
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new());
}

#[test]
fn torn_existing_capture_is_only_replaced_by_complete_snapshot() {
    let dir = TempDir::new("replace");
    let path = dir.join("capture.bin");

    // 旧ライタが残した「末尾が途中で切れた」公開ファイル。
    let full = dntl_bytes(&snapshot(4));
    fs::write(&path, &full[..full.len() - 1]).expect("seed torn capture");
    let before = fs::read(&path).unwrap();

    let want = snapshot(9);
    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&want).expect("write");
    sink.flush().expect("flush");
    assert_eq!(
        fs::read(&path).unwrap(),
        before,
        "flush must not touch the published path"
    );

    sink.finish().expect("finish");
    assert_eq!(read_dntl_exact(&fs::read(&path).unwrap()), want);
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

#[test]
fn dropped_sink_with_failing_rename_keeps_target_and_removes_tmp() {
    let dir = TempDir::new("dropfail");
    let path = dir.join("capture.bin");
    fs::write(&path, b"old-capture").expect("seed");

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&snapshot(2)).expect("write");
    // create 後に公開先をディレクトリへ差し替える (rename が必ず失敗する)。
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();

    // finish ではなく drop で commit させる。
    drop(sink);

    assert!(path.is_dir(), "target directory was replaced");
    assert_eq!(
        entries(&path),
        Vec::<String>::new(),
        "target dir was written into"
    );
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "tmp left behind after a failed drop"
    );
}

#[test]
fn finish_into_read_only_parent_reports_permission_denied_and_keeps_target() {
    let dir = TempDir::new("rofinish");
    let sub = dir.join("sub");
    fs::create_dir(&sub).unwrap();
    let path = sub.join("capture.bin");
    fs::write(&path, b"old-capture").expect("seed");

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&snapshot(2)).expect("write");
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o555)).unwrap();

    let err = sink
        .finish()
        .expect_err("rename must fail in a read-only parent");
    assert!(
        matches!(
            err.kind(),
            std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem
        ),
        "unexpected error kind: {err:?}"
    );
    assert_eq!(
        fs::read(&path).unwrap(),
        b"old-capture",
        "published file changed by a failed finish"
    );

    // 監査メモ: 親が読み取り専用なので commit 失敗後の tmp 削除も失敗し、
    // 一時ファイルが残る (既知の限界。公開パスは壊れない)。
    let residue = tmp_residue(&sub);
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        residue.len(),
        1,
        "expected the unremovable tmp to remain: {residue:?}"
    );
    fs::remove_file(sub.join(&residue[0])).expect("cleanup tmp");
}

#[test]
fn interleaved_sinks_publish_only_complete_snapshots() {
    let dir = TempDir::new("interleave");
    let path = dir.join("capture.bin");
    let a = snapshot(10);
    let b = snapshot(11);

    let mut sa = FileSink::create(&path, Format::Dntl).expect("create a");
    let mut sb = FileSink::create(&path, Format::Dntl).expect("create b");
    sa.write_frames(&a).expect("write a");
    sb.write_frames(&b).expect("write b");
    assert_eq!(
        tmp_residue(&dir.path).len(),
        2,
        "each sink needs its own tmp"
    );

    sa.finish().expect("finish a");
    assert_eq!(read_dntl_exact(&fs::read(&path).unwrap()), a);
    sb.finish().expect("finish b");
    assert_eq!(read_dntl_exact(&fs::read(&path).unwrap()), b);
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
}

/// 並行リーダーを `readers` 本立て、`total` 世代を公開する。
/// リーダーは完全なスナップショット以外を観測してはいけない。
fn concurrent_snapshot_audit(tag: &str, format: Format, readers: usize, total: u32) {
    let dir = Arc::new(TempDir::new(tag));
    let path = Arc::new(dir.join(match format {
        Format::Dntl => "capture.bin",
        Format::Ndjson => "capture.ndjson",
    }));
    let published = Arc::new(AtomicU64::new(0));
    let deadline = Instant::now() + Duration::from_secs(120);

    let mut handles = Vec::new();
    for r in 0..readers {
        let path = Arc::clone(&path);
        handles.push(std::thread::spawn(move || {
            let mut reads = 0u64;
            let mut last_gen = 0u32;
            while Instant::now() < deadline {
                match fs::read(&*path) {
                    Ok(bytes) => {
                        let got = match format {
                            Format::Dntl => read_dntl_exact(&bytes),
                            Format::Ndjson => {
                                let (frames, errors) =
                                    read_frames_ndjson(BufReader::new(&bytes[..]));
                                assert!(
                                    errors.is_empty(),
                                    "reader {r} saw corrupt NDJSON: {errors:?}"
                                );
                                frames
                            }
                        };
                        let gen = match got.first() {
                            Some(Frame::Token { session, .. }) => *session,
                            other => panic!("reader {r} saw a non-snapshot: {other:?}"),
                        };
                        assert!(
                            gen >= last_gen,
                            "reader {r}: generation went backwards ({last_gen} -> {gen})"
                        );
                        last_gen = gen;
                        assert_eq!(
                            got,
                            snapshot(gen),
                            "reader {r} saw a torn/mixed snapshot (gen {gen})"
                        );
                        reads += 1;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => panic!("reader {r}: read failed: {e}"),
                }
                // 最終世代を観測するまで回す (途中の更新を必ず跨ぐ)。
                if last_gen == total {
                    break;
                }
                std::thread::yield_now();
            }
            (reads, last_gen)
        }));
    }

    for gen in 1..=total {
        let mut sink = FileSink::create(&*path, format).expect("create");
        sink.write_frames(&snapshot(gen)).expect("write");
        if gen % 5 == 0 {
            sink.finish().expect("finish");
        } else {
            // finish せずに drop させる経路も同時に監査する。
            drop(sink);
        }
        published.fetch_add(1, Ordering::Release);
    }

    let mut total_reads = 0u64;
    for h in handles {
        let (reads, last_gen) = h.join().expect("reader thread panicked");
        assert_eq!(
            last_gen, total,
            "{tag}: a reader never observed the final snapshot"
        );
        total_reads += reads;
    }
    assert!(total_reads > 0, "{tag}: readers never observed a snapshot");
    assert_eq!(published.load(Ordering::Acquire), total as u64);

    let bytes = fs::read(&*path).expect("read final");
    match format {
        Format::Dntl => assert_eq!(read_dntl_exact(&bytes), snapshot(total)),
        Format::Ndjson => {
            let (frames, errors) = read_frames_ndjson(BufReader::new(&bytes[..]));
            assert!(errors.is_empty(), "{tag}: corrupt final NDJSON: {errors:?}");
            assert_eq!(frames, snapshot(total));
        }
    }
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "{tag}: stale tmp"
    );
}

#[test]
fn concurrent_readers_see_only_complete_snapshots_dntl() {
    concurrent_snapshot_audit("readersdntl", Format::Dntl, 4, 60);
}

#[test]
fn concurrent_readers_see_only_complete_snapshots_ndjson() {
    concurrent_snapshot_audit("readersndjson", Format::Ndjson, 2, 20);
}
