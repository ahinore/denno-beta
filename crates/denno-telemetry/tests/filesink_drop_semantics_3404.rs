//! task 3404: `capture::FileSink` の Drop 無し finish と明示 finish の
//! 等価性、および書き込み I/O エラー後の「公開しない / `.tmp` を残さない」
//! 不変条件 (エラーフラグの粘着性) の監査。
//!
//! 検証すること:
//!
//! 1. 同じフレーム列を書いた 2 本のシンクは、片方を `finish()`、もう片方を
//!    `drop` で閉じても、公開ファイルのバイト列が完全に一致する
//!    (DNTL / NDJSON)。`bytes_written()` も公開ファイル長と一致する。
//! 2. 書き込み中に I/O エラー (EFBIG: `RLIMIT_FSIZE` 超過) が起きたら、
//!    その後 `write_frame` が成功しても (バッファに載るだけでも) エラー
//!    フラグは粘着し、`finish()` は公開せず `Err`、`drop` は公開せず
//!    `.tmp` を消す。既存の公開パスは 1 バイトも変わらない。
//! 3. commit (rename) が I/O エラーで失敗した場合も、公開パスを壊さず
//!    `.tmp` を残さない (`finish` / `drop` の両経路)。
//!
//! 注: 本物の ENOSPC は mount 権限が要るため、同じ「書き込み中の I/O エラー」
//! 経路を `RLIMIT_FSIZE` (EFBIG) で再現している。`SIGXFSZ` はテスト中だけ
//! 無視し、終了時に必ず元へ戻す (REPORT_P3404.md に明記)。

use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use denno_telemetry::capture::{FileSink, Format};
use denno_telemetry::{read_frames_ndjson, Frame};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// このファイルのテストは `RLIMIT_FSIZE` というプロセス全体の状態を書き換える
/// ため、同一バイナリ内で並列に走ると互いを壊す。全テストが先頭でこのロックを
/// 取り、1 本ずつ直列に実行する (ハーネスの並列度に依存しない)。
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// テスト専用の一時ディレクトリ。終了時に `Drop` で消す。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno_t3404_{}_{}_{}",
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

/// 決定的なフレーム列 (DNTL / NDJSON どちらでも再現可能)。
fn snapshot(seed: u32, n: usize) -> Vec<Frame> {
    (0..n)
        .map(|i| {
            let s = seed.wrapping_add(i as u32);
            Frame::Token {
                session: s,
                token: s.wrapping_mul(31).wrapping_add(7),
                pos: i as u32,
            }
        })
        .collect()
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

fn decode_published(path: &Path, fmt: Format) -> Vec<Frame> {
    match fmt {
        Format::Dntl => read_dntl_exact(&fs::read(path).expect("read published")),
        Format::Ndjson => {
            let file = fs::File::open(path).expect("open published");
            let (frames, errors) = read_frames_ndjson(BufReader::new(file));
            assert!(errors.is_empty(), "corrupt NDJSON: {errors:?}");
            frames
        }
    }
}

// ---------- RLIMIT_FSIZE による本物の書き込みエラー注入 (Linux) ----------

#[repr(C)]
struct Rlimit {
    rlim_cur: u64,
    rlim_max: u64,
}

extern "C" {
    fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
    fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
    fn signal(signum: i32, handler: usize) -> usize;
}

// Linux の定数 (x86_64 / aarch64 共通)。
const RLIMIT_FSIZE: i32 = 1;
const SIGXFSZ: i32 = 25;
const SIG_IGN: usize = 1;

/// `RLIMIT_FSIZE` を `cur` に下げ、`SIGXFSZ` を無視する。`Drop` で必ず元に戻す。
///
/// これを張っている間は、サイズ上限を超えてファイルを伸ばす `write` が
/// `EFBIG` を返す (本物の I/O エラー)。`SIGXFSZ` を無視しないと既定動作で
/// プロセスが終了するため、必ず `SIG_IGN` にしてから上限を下げる。
struct FsizeGuard {
    orig: Rlimit,
    orig_handler: usize,
}

impl FsizeGuard {
    fn limit_to(cur: u64) -> Self {
        // SAFETY: すべて自プロセスのリソース上限とシグナル設定を読む/書くだけ。
        // `orig` は書き込み可能なローカルで、getrlimit/setrlimit はその型の
        // 有効なポインタを受け取る。
        unsafe {
            let mut orig = Rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            assert_eq!(getrlimit(RLIMIT_FSIZE, &mut orig), 0, "getrlimit failed");
            let handler = signal(SIGXFSZ, SIG_IGN);
            assert!(handler != usize::MAX, "signal(SIGXFSZ, SIG_IGN) failed");
            let lim = Rlimit {
                rlim_cur: cur,
                rlim_max: orig.rlim_max,
            };
            assert_eq!(setrlimit(RLIMIT_FSIZE, &lim), 0, "setrlimit failed");
            Self {
                orig,
                orig_handler: handler,
            }
        }
    }
}

impl Drop for FsizeGuard {
    fn drop(&mut self) {
        // SAFETY: `self.orig` は limit_to で実際に取得した元の上限値で、
        // 自プロセスの RLIMIT_FSIZE に戻すだけ。シグナルハンドラも元に戻す。
        unsafe {
            let _ = setrlimit(RLIMIT_FSIZE, &self.orig);
            signal(SIGXFSZ, self.orig_handler);
        }
    }
}

/// バッファ (8 KiB) を確実に超える大きさの 1 フレーム。BufWriter が直接
/// 下位ファイルへ書きに行き、`RLIMIT_FSIZE` を超えて `EFBIG` を起こす。
fn big_frame() -> Frame {
    let tokens: Vec<u32> = (0..6000u32).map(|i| 1000 + i).collect();
    Frame::Prefill {
        session: 1,
        prompt_tokens: tokens.len() as u32,
        ns: 42,
        tokens,
    }
}

// ---------- 1. finish と drop の等価性 ----------

#[test]
fn finish_and_drop_publish_identical_snapshot() {
    let _serial = serial();
    let dir = TempDir::new("equiv");
    for (name, fmt) in [("a.bin", Format::Dntl), ("a.ndjson", Format::Ndjson)] {
        let want = snapshot(7, 41);

        let via_finish = dir.join(&format!("finish_{name}"));
        let mut sf = FileSink::create(&via_finish, fmt).expect("create finish");
        sf.write_frames(&want).expect("write finish");
        let finish_stats = sf.finish().expect("finish");

        let via_drop = dir.join(&format!("drop_{name}"));
        let mut sd = FileSink::create(&via_drop, fmt).expect("create drop");
        sd.write_frames(&want).expect("write drop");
        let drop_bytes = sd.bytes_written();
        let drop_frames = sd.frames_written();
        // finish せずにハンドルを落とす (drop が flush + 公開する)。
        drop(sd);

        // 両経路とも公開され、バイト列が完全一致する。
        assert!(via_finish.is_file(), "{name}: finish did not publish");
        assert!(via_drop.is_file(), "{name}: drop did not publish");
        let bytes_finish = fs::read(&via_finish).expect("read finish");
        let bytes_drop = fs::read(&via_drop).expect("read drop");
        assert_eq!(
            bytes_finish, bytes_drop,
            "{name}: finish and drop published different bytes"
        );

        // 統計とファイル長の整合。
        assert_eq!(finish_stats.frames, want.len() as u64, "{name}");
        assert_eq!(finish_stats.bytes, bytes_finish.len() as u64, "{name}");
        assert_eq!(drop_frames, want.len() as u64, "{name}");
        assert_eq!(drop_bytes, bytes_drop.len() as u64, "{name}");
        assert_eq!(
            fs::metadata(&via_drop).unwrap().len(),
            drop_bytes,
            "{name}: bytes_written() != published length"
        );

        // 中身も完全なスナップショット。
        assert_eq!(decode_published(&via_finish, fmt), want, "{name} finish");
        assert_eq!(decode_published(&via_drop, fmt), want, "{name} drop");

        // どちらの経路も .tmp を残さない。
        assert_eq!(
            tmp_residue(&dir.path),
            Vec::<String>::new(),
            "{name}: stale tmp after finish/drop"
        );
    }
}

// ---------- 2. 書き込みエラー後の粘着性 ----------

#[test]
fn write_error_is_sticky_never_publishes_and_cleans_tmp() {
    let _serial = serial();
    let dir = TempDir::new("sticky");
    let path = dir.join("capture.bin");

    // 直前の公開済みキャプチャ (壊してはいけない)。
    fs::write(&path, b"old-capture").expect("seed published");
    let before = fs::read(&path).unwrap();

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&snapshot(1, 3)).expect("write prefix");
    // ここまでを確実にディスクへ出す (以降のサイズを確定させる)。
    sink.flush().expect("flush prefix");
    let on_disk = {
        let tmps = tmp_residue(&dir.path);
        assert_eq!(tmps.len(), 1, "expected one tmp: {tmps:?}");
        fs::metadata(dir.join(&tmps[0])).unwrap().len()
    };

    // 書き込み上限を「現在のサイズ + 8 バイト」に絞る。次の大フレームは
    // 8 バイト書いた所で EFBIG になり、write_frame が Err を返す。
    let err = {
        let _guard = FsizeGuard::limit_to(on_disk + 8);
        sink.write_frame(&big_frame())
            .expect_err("write beyond RLIMIT_FSIZE must fail")
    };
    // 上限とシグナルはガードの Drop で復元済み。
    // 本物の EFBIG (raw errno 27) であることを確認する (別要因の失敗を弾く)。
    assert_eq!(
        err.raw_os_error(),
        Some(27),
        "expected EFBIG (errno 27), got: {err:?}"
    );

    // エラー後も「バッファに載るだけ」の小さな書き込みは成功しうるが、
    // エラーフラグは粘着するので公開は起きてはならない。
    sink.write_frame(&Frame::Gap { lost: 5 })
        .expect("small buffered write after the error should still be accepted");

    // finish は公開せず Err を返す。
    let finish_err = sink
        .finish()
        .expect_err("finish must refuse after a write error");
    assert!(
        finish_err.to_string().contains("previous write failed"),
        "unexpected finish error: {finish_err}"
    );

    // 公開パスは 1 バイトも変わっていない。
    assert_eq!(
        fs::read(&path).unwrap(),
        before,
        "a failed sink overwrote the published capture"
    );
    // .tmp は残らない。
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "stale tmp after a write error"
    );
}

#[test]
fn write_error_then_drop_never_publishes_and_cleans_tmp() {
    let _serial = serial();
    let dir = TempDir::new("stickydrop");
    let path = dir.join("capture.bin");
    // 公開先が無い状態から始める (途中の内容が公開されてはいけない)。
    assert!(!path.exists());

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&snapshot(2, 4)).expect("write prefix");
    sink.flush().expect("flush prefix");
    let on_disk = {
        let tmps = tmp_residue(&dir.path);
        assert_eq!(tmps.len(), 1, "expected one tmp: {tmps:?}");
        fs::metadata(dir.join(&tmps[0])).unwrap().len()
    };

    {
        let _guard = FsizeGuard::limit_to(on_disk + 8);
        let err = sink
            .write_frame(&big_frame())
            .expect_err("write beyond RLIMIT_FSIZE must fail");
        assert_eq!(
            err.raw_os_error(),
            Some(27),
            "expected EFBIG (errno 27), got: {err:?}"
        );
    }

    // finish ではなく drop で閉じる。エラーフラグが立っているので公開しない。
    drop(sink);

    assert!(
        !path.exists(),
        "drop published a capture after a write error (partial file leaked)"
    );
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "stale tmp after a write error + drop"
    );
}

// ---------- 3. commit (rename) エラー時の .tmp 掃除 ----------

#[test]
fn commit_error_on_finish_cleans_tmp_and_keeps_target_dir() {
    let _serial = serial();
    let dir = TempDir::new("commitfinish");
    let path = dir.join("capture.bin");

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&snapshot(3, 5)).expect("write");
    // create 後に公開先をディレクトリへ差し替える (rename が必ず失敗する)。
    fs::create_dir(&path).expect("replace target with dir");

    let err = sink.finish().expect_err("rename must fail");
    assert!(!err.to_string().is_empty());

    // 公開先ディレクトリは空のまま (書き込まれていない)。
    assert!(path.is_dir(), "target directory was replaced");
    assert_eq!(
        entries(&path),
        Vec::<String>::new(),
        "target dir was written into"
    );
    // commit 失敗後の .tmp は消えている。
    assert_eq!(
        tmp_residue(&dir.path),
        Vec::<String>::new(),
        "stale tmp after a failed commit"
    );
}

#[test]
fn commit_error_on_drop_cleans_tmp_and_keeps_target_dir() {
    let _serial = serial();
    let dir = TempDir::new("commitdrop");
    let path = dir.join("capture.bin");

    let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
    sink.write_frames(&snapshot(4, 6)).expect("write");
    fs::create_dir(&path).expect("replace target with dir");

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
        "stale tmp after a failed drop"
    );
}
