//! task 3099: `FileSink` の一時ファイル名の一意性と原子的 rename の並行監査。
//!
//! 検証すること:
//!
//! 1. 同一ディレクトリ・同一公開先へ同時に開いた N 本のライタは、互いに
//!    衝突しない `.tmp.<pid>.<seq>` を 1 本ずつ作り、公開先は誰も
//!    `finish` するまで現れない。
//! 2. 同一公開先への並行 DNTL / NDJSON ライタの最終ファイルは、どれか 1 本の
//!    ライタが書いた完全なフレーム列と一致する (バイト混在が無い)。
//! 3. 同一公開先への高頻度 create/write/finish を回しても、一度消えた
//!    一時ファイル名が再び現れない (連番が単調で、`create_new` と併用される)。
//! 4. 同一ディレクトリ内の別々の公開先へ並行に書いても、全ファイルが
//!    完全で、`.tmp` の残骸が 1 個も残らない。
//!
//! 注: 一時ファイル名はプロセス内連番 + pid なので、プロセスを跨いだ
//! 一意性はカーネルの `O_EXCL` (`create_new`) が担う。ここではスレッド
//! 並行のみを対象にし、REPORT に明記する。

use std::collections::HashSet;
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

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
            "denno_t3099_{}_{}_{}",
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

/// `.tmp.` を含むエントリ名だけを残す。
fn tmp_names(dir: &Path) -> Vec<String> {
    entries(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp."))
        .collect()
}

/// `.tmp.` を含む残骸 (空であるべき)。
fn tmp_residue(dir: &Path) -> Vec<String> {
    tmp_names(dir)
}

/// `<target>.tmp.<pid>.<seq>` から `(pid, seq)` を取り出す。
fn parse_tmp_name(name: &str) -> Option<(u32, u64)> {
    let (_, suffix) = name.rsplit_once(".tmp.")?;
    let (pid, seq) = suffix.split_once('.')?;
    Some((pid.parse().ok()?, seq.parse().ok()?))
}

/// 決定的なフレーム列 (値を seed でずらす)。
fn frames(n: usize, seed: u32) -> Vec<Frame> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = seed.wrapping_add(i as u32);
        let f = match i % 8 {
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
            _ => Frame::SessionDone {
                session: s,
                reason: denno_telemetry::done_reason::END_TURN,
                output_tokens: s,
            },
        };
        out.push(f);
    }
    out
}

/// DNTL の連結を先頭から読み、フレーム列を返す。末尾バイトの欠け・余りは
/// panic する (境界の検証)。
fn read_dntl(bytes: &[u8]) -> Vec<Frame> {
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
    out
}

/// N 本の同時ライタが作った一時ファイル名を走査し、一意性を確かめる。
#[test]
fn same_target_concurrent_writers_use_unique_temp_names() {
    const N: usize = 12;
    let dir = Arc::new(TempDir::new("unique"));
    let path = dir.join("shared.bin");
    let wants: Vec<Vec<Frame>> = (0..N).map(|t| frames(40, (t as u32) * 1000 + 7)).collect();

    let barrier = Arc::new(Barrier::new(N + 1));
    let mut handles = Vec::new();
    for want in wants.iter().cloned() {
        let dir = Arc::clone(&dir);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let path = dir.join("shared.bin");
            let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
            sink.write_frames(&want).expect("write");
            // 全員の一時ファイルが存在する状態を保つ。
            barrier.wait();
            barrier.wait();
            sink.finish().expect("finish");
        }));
    }

    barrier.wait(); // 全ライタが create 済み
    let names = entries(&dir.path);
    let tmps: Vec<String> = names
        .iter()
        .filter(|n| n.contains(".tmp."))
        .cloned()
        .collect();
    assert_eq!(tmps.len(), N, "live temp files: {tmps:?}");
    let unique: HashSet<&String> = tmps.iter().collect();
    assert_eq!(unique.len(), N, "duplicate temp names: {tmps:?}");

    let pid = std::process::id();
    let mut seqs = HashSet::new();
    for name in &tmps {
        assert!(
            name.starts_with("shared.bin.tmp."),
            "unexpected temp name: {name}"
        );
        let (got_pid, seq) =
            parse_tmp_name(name).unwrap_or_else(|| panic!("bad temp name: {name}"));
        assert_eq!(got_pid, pid, "temp name pid mismatch: {name}");
        assert!(seqs.insert(seq), "temp seq reused: {name}");
        // 公開先と同じディレクトリ (= 同一ファイルシステム) にあること。
        assert!(
            dir.join(name).is_file(),
            "temp is not a file in dir: {name}"
        );
    }
    // 誰も finish していないので公開先はまだ無い。
    assert!(!path.exists(), "target published before any finish");
    assert_eq!(names.len(), N, "unexpected entries: {names:?}");

    barrier.wait(); // 走査完了、finish を許可
    for h in handles {
        h.join().expect("writer thread panicked");
    }

    assert!(path.is_file(), "target was not published");
    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");

    let bytes = fs::read(&path).expect("read target");
    let got = read_dntl(&bytes);
    assert!(
        wants.iter().any(|w| w == &got),
        "final file does not match any single writer ({} frames)",
        got.len()
    );
    let matches = wants.iter().filter(|w| *w == &got).count();
    assert_eq!(matches, 1, "final file matches {matches} writers");
}

/// 同一公開先への並行 NDJSON ライタの最終ファイルは 1 本分の完全な行列。
#[test]
fn same_target_concurrent_ndjson_publishes_one_complete_file() {
    const N: usize = 10;
    let dir = Arc::new(TempDir::new("ndjson"));
    let path = dir.join("shared.ndjson");
    let wants: Vec<Vec<Frame>> = (0..N)
        .map(|t| frames(30, 50_000 + (t as u32) * 100))
        .collect();

    let barrier = Arc::new(Barrier::new(N + 1));
    let mut handles = Vec::new();
    for want in wants.iter().cloned() {
        let dir = Arc::clone(&dir);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let path = dir.join("shared.ndjson");
            let mut sink = FileSink::create(&path, Format::Ndjson).expect("create");
            sink.write_frames(&want).expect("write");
            barrier.wait();
            sink.finish().expect("finish");
        }));
    }
    barrier.wait();
    for h in handles {
        h.join().expect("writer thread panicked");
    }

    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
    let text = fs::read_to_string(&path).expect("utf8 target");
    assert!(text.ends_with('\n'), "NDJSON must end with a newline");
    let file = fs::File::open(&path).expect("open target");
    let (got, errors) = read_frames_ndjson(BufReader::new(file));
    assert!(errors.is_empty(), "corrupt NDJSON lines: {errors:?}");
    assert_eq!(text.lines().count(), got.len(), "line/frame count mismatch");
    assert!(
        wants.iter().any(|w| w == &got),
        "final NDJSON does not match any single writer"
    );
    let matches = wants.iter().filter(|w| *w == &got).count();
    assert_eq!(matches, 1, "final file matches {matches} writers");
}

/// 高頻度 churn 中に、消えた一時ファイル名が再出現しないこと。
#[test]
fn same_target_churn_never_reuses_temp_names() {
    const THREADS: usize = 8;
    const ITERS: usize = 6;
    let dir = Arc::new(TempDir::new("churn"));
    let stop = Arc::new(AtomicBool::new(false));
    let phase = Arc::new(Barrier::new(THREADS + 1));

    let watcher = {
        let dir = Arc::clone(&dir);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut live: HashSet<String> = HashSet::new();
            let mut retired: HashSet<String> = HashSet::new();
            let mut observed = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let current: HashSet<String> = tmp_names(&dir.path).into_iter().collect();
                for name in &current {
                    assert!(
                        name.starts_with("hot.bin.tmp."),
                        "unexpected temp name: {name}"
                    );
                    let (pid, _) =
                        parse_tmp_name(name).unwrap_or_else(|| panic!("bad temp name: {name}"));
                    assert_eq!(pid, std::process::id(), "temp name pid mismatch: {name}");
                    if !live.contains(name) {
                        assert!(
                            !retired.contains(name),
                            "temp name reappeared after removal: {name}"
                        );
                        observed += 1;
                    }
                }
                retired.extend(live.difference(&current).cloned());
                live = current;
                std::thread::yield_now();
            }
            // 終了時に残っている一時ファイルは残骸なので、テスト側で検出する。
            (observed, retired)
        })
    };

    let mut handles = Vec::new();
    for t in 0..THREADS {
        let dir = Arc::clone(&dir);
        let phase = Arc::clone(&phase);
        handles.push(std::thread::spawn(move || {
            let path = dir.join("hot.bin");
            for i in 0..ITERS {
                let want = frames(20, (t as u32) * 10_000 + i as u32 * 37 + 1);
                let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
                sink.write_frames(&want).expect("write");
                if i == 0 {
                    // 全員の一時ファイルが同時に存在する瞬間を作る。
                    phase.wait();
                    phase.wait();
                }
                if i % 2 == 0 {
                    sink.finish().expect("finish");
                } else {
                    drop(sink); // Drop 経由の公開
                }
                // 同一公開先を共有しているので、読み戻しは「他の誰かの
                // 完全なファイル」でもよい。部分書き・混在だけを禁じる。
                let bytes = fs::read(&path).expect("read after publish");
                let got = read_dntl(&bytes);
                assert_eq!(
                    got.len(),
                    want.len(),
                    "thread {t} iter {i}: partial or mixed file"
                );
            }
        }));
    }

    phase.wait();
    let live = tmp_names(&dir.path);
    assert_eq!(live.len(), THREADS, "live temp files: {live:?}");
    assert_eq!(
        live.iter().collect::<HashSet<_>>().len(),
        THREADS,
        "duplicate temp names: {live:?}"
    );
    phase.wait();

    for h in handles {
        h.join().expect("writer thread panicked");
    }
    stop.store(true, Ordering::Relaxed);
    let (observed, _retired) = watcher.join().expect("watcher panicked");

    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
    // 位相同期で少なくとも THREADS 本は観測できる。
    assert!(
        observed >= THREADS,
        "watcher observed only {observed} temp names"
    );
    // 最終ファイルは最後のイテレーションを書いた誰か 1 本の完全な列。
    let last: Vec<Vec<Frame>> = (0..THREADS)
        .map(|t| frames(20, (t as u32) * 10_000 + (ITERS as u32 - 1) * 37 + 1))
        .collect();
    let bytes = fs::read(dir.join("hot.bin")).expect("read final target");
    let got = read_dntl(&bytes);
    assert!(
        last.iter().any(|w| w == &got),
        "final file matches no writer's last iteration"
    );
    assert!(dir.join("hot.bin").is_file(), "target missing");
}

/// 同一ディレクトリ内の別々の公開先へ並行に書いても全ファイルが完全。
#[test]
fn same_dir_distinct_targets_all_publish_complete_files() {
    const N: usize = 16;
    let dir = Arc::new(TempDir::new("distinct"));
    let wants: Vec<Vec<Frame>> = (0..N)
        .map(|t| frames(25, 200_000 + (t as u32) * 1000))
        .collect();

    let barrier = Arc::new(Barrier::new(N + 1));
    let mut handles = Vec::new();
    for (t, want) in wants.iter().cloned().enumerate() {
        let dir = Arc::clone(&dir);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let name = format!("w{t}.bin");
            let path = dir.join(&name);
            let mut sink = FileSink::create(&path, Format::Dntl).expect("create");
            sink.write_frames(&want).expect("write");
            barrier.wait();
            sink.finish().expect("finish");
        }));
    }
    barrier.wait();
    for h in handles {
        h.join().expect("writer thread panicked");
    }

    assert_eq!(tmp_residue(&dir.path), Vec::<String>::new(), "stale tmp");
    for (t, want) in wants.iter().enumerate() {
        let bytes = fs::read(dir.join(&format!("w{t}.bin"))).expect("read target");
        let got = read_dntl(&bytes);
        assert_eq!(&got, want, "target w{t}.bin mismatch");
    }
    assert_eq!(entries(&dir.path).len(), N, "unexpected entries");
}
