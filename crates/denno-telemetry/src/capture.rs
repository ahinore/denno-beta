//! テレメトリのキャプチャ (ファイル) シンク (P2821)。
//!
//! ## 背景
//!
//! このクレートは DNTL / NDJSON のエンコーダとデコーダだけを持ち、ファイルへ
//! 書く側は各呼び出し元が `std::fs::write` などで直接行っていた。そのため
//!
//! - 書き込み途中で落ちると、公開済みのパスに**半端なフレーム列**が残る
//! - 書き込みエラー (権限無し・ディスク満杯) が `panic` か黙殺になり、
//!   一時ファイルが残る
//! - `drop` 時の flush 保証が無く、プロセス終了で末尾が欠ける
//!
//! という 3 つの穴があった。ここでは「同一ディレクトリの一時ファイルへ書く →
//! flush + fsync → `rename` で原子的に公開」という 1 経路だけを提供する。
//! 一時ファイルは公開パスと同じディレクトリに置くので `rename` は同一
//! ファイルシステム内で原子的に行われる。
//!
//! ## 保証
//!
//! - `write_frame` / `write_frames` はフレーム境界を壊さない (DNTL は
//!   `Frame::encode` の連結、NDJSON は 1 フレーム 1 行 + `\n`)。
//! - 読み戻し側 ([`crate::Frame::decode_prefix`] / [`crate::parse_frame_line`])
//!   が拒否する大きさ (DNTL は [`crate::MAX_FRAME_BYTES`]、NDJSON は
//!   [`crate::MAX_NDJSON_LINE_BYTES`] 超) のフレームは**書く前に** `Err`
//!   (`InvalidInput`) にして公開しない (task 5099: 読めないキャプチャを
//!   公開しない)。
//! - `finish()` は成功時のみ公開パスを更新する。失敗時は一時ファイルを消して
//!   `Err` を返し、既存の公開パスには触らない。
//! - `Drop` は `finish()` と同じ公開を best-effort で試み、失敗したら一時
//!   ファイルを消す (パニックしない・残骸を残さない)。
//! - 公開パスがディレクトリ、親が無い、親がファイル、書き込み権限が無い、
//!   のいずれでも `create` / `finish` が `Err` を返す (panic しない)。
//!
//! 依存は std のみ (このクレートの方針)。

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{frame_to_ndjson, Frame};

/// 書き出す形式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// `DNTL` magic のバイナリフレーム連結 (ビューワの `/capture.bin` 形式)。
    Dntl,
    /// 1 フレーム 1 行の NDJSON。
    Ndjson,
}

impl Format {
    /// 形式名 (診断用)。
    pub fn name(self) -> &'static str {
        match self {
            Format::Dntl => "dntl",
            Format::Ndjson => "ndjson",
        }
    }
}

/// `finish` が返す統計。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SinkStats {
    /// 書いたフレーム数。
    pub frames: u64,
    /// 書いたペイロードのバイト数 (公開パスのファイル長と一致する)。
    pub bytes: u64,
}

/// 一時ファイル名の連番 (プロセス内で一意)。
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 原子的に公開するキャプチャファイルシンク。
#[derive(Debug)]
pub struct FileSink {
    format: Format,
    /// 公開先。
    path: PathBuf,
    /// 書き込み中の一時ファイル。
    tmp: PathBuf,
    /// `None` = 既に close 済み (finish / 失敗後)。
    writer: Option<BufWriter<File>>,
    frames: u64,
    bytes: u64,
    /// 公開パスを更新済みか。
    committed: bool,
    /// 書き込み中に起きたエラー (drop 時の公開を止める)。
    failed: bool,
}

impl FileSink {
    /// `path` を公開先としてシンクを作る。既存の `path` は `finish` まで
    /// 変更されない (途中で落ちても古い内容が残る)。
    pub fn create(path: impl AsRef<Path>, format: Format) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if path.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "capture sink: empty path",
            ));
        }
        if path.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("capture sink: target is a directory: {}", path.display()),
            ));
        }
        let (tmp, file) = create_temp(&path)?;
        Ok(Self {
            format,
            path,
            tmp,
            writer: Some(BufWriter::new(file)),
            frames: 0,
            bytes: 0,
            committed: false,
            failed: false,
        })
    }

    /// 公開先。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 書き出し形式。
    pub fn format(&self) -> Format {
        self.format
    }

    /// ここまでに書いたフレーム数。
    pub fn frames_written(&self) -> u64 {
        self.frames
    }

    /// ここまでに書いたバイト数。
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// フレーム 1 個を書く。フレーム境界は常に保たれる。
    pub fn write_frame(&mut self, frame: &Frame) -> io::Result<()> {
        let w = match self.writer.as_mut() {
            Some(w) => w,
            None => {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "capture sink: already finished",
                ))
            }
        };
        let res = match self.format {
            Format::Dntl => {
                let enc = frame.encode();
                // 再生側 (`Frame::decode_prefix`) は 1 フレームが
                // MAX_FRAME_BYTES を超えると Err にする。ここで書いてしまうと
                // 「公開済みだが途中から読めないキャプチャ」になるので、
                // 書く前に拒否して failed を立てる (fail-closed。公開しない)。
                if enc.len() > crate::MAX_FRAME_BYTES {
                    self.failed = true;
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "capture sink: frame {} B > MAX_FRAME_BYTES {}",
                            enc.len(),
                            crate::MAX_FRAME_BYTES
                        ),
                    ));
                }
                let r = w.write_all(&enc);
                if r.is_ok() {
                    self.bytes += enc.len() as u64;
                }
                r
            }
            Format::Ndjson => {
                let mut line = frame_to_ndjson(frame);
                line.push('\n');
                // 読み戻し (`parse_frame_line`) は改行を除く内容長で上限を掛ける。
                // 同じ判定で書く前に拒否する。
                if line.len() - 1 > crate::MAX_NDJSON_LINE_BYTES {
                    self.failed = true;
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "capture sink: ndjson line {} B > MAX_NDJSON_LINE_BYTES {}",
                            line.len() - 1,
                            crate::MAX_NDJSON_LINE_BYTES
                        ),
                    ));
                }
                let r = w.write_all(line.as_bytes());
                if r.is_ok() {
                    self.bytes += line.len() as u64;
                }
                r
            }
        };
        match res {
            Ok(()) => {
                self.frames += 1;
                Ok(())
            }
            Err(e) => {
                // 途中まで書いたフレームは捨てる: 公開しない (drop で tmp を消す)。
                self.failed = true;
                Err(e)
            }
        }
    }

    /// フレーム列を書く。書いた数を返す (途中で失敗したら `Err`)。
    pub fn write_frames(&mut self, frames: &[Frame]) -> io::Result<usize> {
        for f in frames {
            self.write_frame(f)?;
        }
        Ok(frames.len())
    }

    /// バッファを吐いて fsync する。公開パスはまだ更新しない (データだけ
    /// 永続化する)。`finish` / `drop` が公開を行う。
    pub fn flush(&mut self) -> io::Result<()> {
        let w = match self.writer.as_mut() {
            Some(w) => w,
            None => return Ok(()),
        };
        w.flush()?;
        w.get_ref().sync_data()?;
        Ok(())
    }

    /// バッファを吐いて fsync し、`rename` で公開パスを原子的に更新する。
    /// 成功したら統計を返す。失敗時は一時ファイルを消し、公開パスは変えない。
    pub fn finish(mut self) -> io::Result<SinkStats> {
        let stats = SinkStats {
            frames: self.frames,
            bytes: self.bytes,
        };
        self.commit()?;
        Ok(stats)
    }

    /// 実際の公開処理。成功で `committed = true`。
    fn commit(&mut self) -> io::Result<()> {
        if self.committed {
            return Ok(());
        }
        if self.failed {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "capture sink: previous write failed",
            ));
        }
        if let Some(w) = self.writer.take() {
            // into_inner は BufWriter の flush も行う。
            let file = w.into_inner().map_err(|e| {
                self.failed = true;
                e.into_error()
            })?;
            file.sync_all()?;
            drop(file);
        }
        match std::fs::rename(&self.tmp, &self.path) {
            Ok(()) => {
                self.committed = true;
                // ディレクトリエントリの永続化は best-effort (失敗しても
                // データは公開済み。対応していない FS もある)。
                if let Some(dir) = self.path.parent() {
                    let dir = if dir.as_os_str().is_empty() {
                        Path::new(".")
                    } else {
                        dir
                    };
                    if let Ok(d) = File::open(dir) {
                        let _ = d.sync_all();
                    }
                }
                Ok(())
            }
            Err(e) => {
                self.failed = true;
                let _ = std::fs::remove_file(&self.tmp);
                Err(e)
            }
        }
    }
}

impl Drop for FileSink {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        // 失敗していても、書き込みエラーより前のフレームを公開したければ
        // ここで commit を試みる。失敗したら tmp を必ず消す。
        if self.commit().is_err() {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// 公開先と同じディレクトリに一意な一時ファイルを作る。
fn create_temp(path: &Path) -> io::Result<(PathBuf, File)> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let name = path
        .file_name()
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("capture sink: no file name in {}", path.display()),
            )
        })?
        .to_string_lossy()
        .into_owned();
    let pid = std::process::id();
    let mut last = None;
    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!("{name}.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                last = Some(e);
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| {
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            "capture sink: temp name collision",
        )
    }))
}
