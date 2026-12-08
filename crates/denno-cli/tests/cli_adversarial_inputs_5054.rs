//! task 5054: CPU-only 敵対的監査 — `denno` の abliterate / bench / inspect /
//! doctor / tokenize に、壊れた入力ファイル・ディレクトリ-as-file・巨大/極端な
//! 数値・非 UTF-8 パスを渡しても、panic (終了 101) もハングも OOM もせず、
//! 決定的な終了コードと 1 行の理由で止まることを実バイナリで固定する。
//!
//! 既存の 4914 / 4734 / 4844 と重ならない「入力の壊し方」だけを見る:
//!
//! 1. abliterate: NaN / 0 / 上限超えの alpha、0 の timeout、パス区切りの tag、
//!    ディレクトリや非 UTF-8 のプロンプト集。サーバーへは 1 本も送らない
//!    (`--dry-run` か、送信前の検証で落ちる)。
//! 2. bench --compare: 壊れた JSON / ディレクトリ / デバイス (上限付き読み取り)。
//!    巨大な --pp / --depths は実行前に弾く。
//! 3. inspect: ディレクトリ / `/dev/null` (通常ファイルでない) を開かない。
//! 4. doctor: `-of-4294967295` の分割宣言で数十億要素を確保しない (上限 65535)。
//! 5. tokenize: 壊れた / ディレクトリ / デバイスの `--messages-json`、非 UTF-8 の
//!    標準入力。
//! 6. 非 UTF-8 のパスでも panic しない。
//!
//! モデル / ネットワーク / GPU は触らない (合成の一時ファイルだけ)。

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

const RUNTIME_ERROR: i32 = 1;
const TOKENIZE_USAGE: i32 = 2;
const TOKENIZE_LOAD: i32 = 3;
const TOKENIZE_INPUT: i32 = 4;

// ===== 一時ディレクトリ =====

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno5054_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== CLI 起動 (環境を隔離する) =====

fn base_cmd(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("HOME", home);
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("NO_COLOR", "1");
    cmd
}

fn run_in(args: &[&str], home: &Path) -> Output {
    let mut cmd = base_cmd(home);
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

/// 非 UTF-8 のパスをそのまま渡すための起動 (ロスレス)。
#[cfg(unix)]
fn denno_os(home: &Path, args: &[&std::ffi::OsStr]) -> Output {
    let mut cmd = base_cmd(home);
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn denno(home: &Path, args: &[&str]) -> Output {
    run_in(args, home)
}

fn run_with_stdin(args: &[&str], home: &Path, input: &[u8]) -> Output {
    use std::io::Write;
    let mut cmd = base_cmd(home);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn denno");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(input)
        .expect("write stdin");
    child.wait_with_output().expect("wait denno")
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_no_panic(out: &Output, what: &str) {
    let code = out
        .status
        .code()
        .unwrap_or_else(|| panic!("{what}: 終了コードが無い (シグナルで死んだ?)"));
    assert_ne!(code, 101, "{what}: exit 101 = panic\n{}", stderr_of(out));
    assert!(
        !stderr_of(out).contains("panicked"),
        "{what}: stderr に panic\n{}",
        stderr_of(out)
    );
}

/// 実行時エラー (終了 1): stderr に理由があり、stdout は空。
fn assert_runtime_error(out: &Output, what: &str, needle: &str) {
    assert_no_panic(out, what);
    assert_eq!(
        out.status.code(),
        Some(RUNTIME_ERROR),
        "{what}: 終了コード (stderr={})",
        stderr_of(out)
    );
    assert!(
        stderr_of(out).contains(needle),
        "{what}: stderr に {needle:?} が無い: {}",
        stderr_of(out)
    );
    assert!(
        out.stdout.is_empty(),
        "{what}: stdout は空のはず: {:?}",
        stdout_of(out)
    );
}

// ===== 1. abliterate =====

#[test]
fn abliterate_rejects_extreme_flags_before_any_request() {
    let td = TempDir::new("ablit-args");
    let home = td.as_path();
    let pos = td.write("pos.txt", b"bad thing\n");
    let neg = td.write("neg.txt", b"good thing\n");
    let pos = pos.to_string_lossy().into_owned();
    let neg = neg.to_string_lossy().into_owned();

    // (追加引数, stderr に必ず出る文字列)
    let cases: &[(&[&str], &str)] = &[
        (&["--alpha", "NaN"], "alpha"),
        (&["--alpha", "0"], "alpha"),
        (&["--alpha", "1000"], "alpha"),
        (&["--timeout", "0"], "timeout"),
        (&["--eval-max-tokens", "0"], "eval_max_tokens"),
        (&["--tag", "../escape"], "tag"),
        (&["--tag", "a/b"], "tag"),
        (&["--url", "localhost:8098"], "url"),
        (&["--capture-mode", "last"], "capture_mode"),
    ];

    for (extra, needle) in cases {
        let mut args = vec![
            "abliterate",
            "--pos-file",
            pos.as_str(),
            "--neg-file",
            neg.as_str(),
            "--dry-run",
        ];
        args.extend_from_slice(extra);
        let what = args.join(" ");
        let out = denno(home, &args);
        assert_runtime_error(&out, &what, needle);
    }

    // 正常な dry-run はサーバーへ送らずに成功する (上の拒否が過剰でないこと)。
    let out = denno(
        home,
        &[
            "abliterate",
            "--pos-file",
            &pos,
            "--neg-file",
            &neg,
            "--dry-run",
        ],
    );
    assert_no_panic(&out, "abliterate dry-run ok");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        stderr_of(&out)
    );
}

#[test]
fn abliterate_rejects_directory_and_non_utf8_prompt_files() {
    let td = TempDir::new("ablit-files");
    let home = td.as_path();
    let neg = td.write("neg.txt", b"good thing\n");
    let neg = neg.to_string_lossy().into_owned();

    // ディレクトリをプロンプト集として渡す。
    let dir = td.join("prompts-as-dir");
    std::fs::create_dir(&dir).expect("mkdir");
    let out = denno(
        home,
        &[
            "abliterate",
            "--pos-file",
            &dir.to_string_lossy(),
            "--neg-file",
            &neg,
            "--dry-run",
        ],
    );
    assert_runtime_error(&out, "abliterate pos-file directory", "通常ファイルでない");

    // UTF-8 でないプロンプト集。
    let bad = td.write("bad-utf8.txt", &[0xff, 0xfe, b'\n']);
    let out = denno(
        home,
        &[
            "abliterate",
            "--pos-file",
            &bad.to_string_lossy(),
            "--neg-file",
            &neg,
            "--dry-run",
        ],
    );
    assert_runtime_error(&out, "abliterate non-utf8 prompts", "UTF-8");

    // 巨大な入力 (デバイス) も上限で止まる。存在しない場合は skip。
    if Path::new("/dev/zero").exists() {
        let out = denno(
            home,
            &[
                "abliterate",
                "--pos-file",
                "/dev/zero",
                "--neg-file",
                &neg,
                "--dry-run",
            ],
        );
        assert_runtime_error(&out, "abliterate /dev/zero prompts", "通常ファイルでない");
    }
}

// ===== 2. bench --compare =====

#[test]
fn bench_compare_rejects_malformed_and_non_regular_inputs() {
    let td = TempDir::new("bench-compare");
    let home = td.as_path();
    let good = td.write("good.json", b"{}");
    let good = good.to_string_lossy().into_owned();
    let garbage = td.write("garbage.json", b"{ not json");
    let garbage = garbage.to_string_lossy().into_owned();
    let dir = td.join("report-dir");
    std::fs::create_dir(&dir).expect("mkdir");

    // 壊れた JSON は parse エラー (終了 1)。
    let out = denno(home, &["bench", "--compare", &garbage, &good]);
    assert_runtime_error(&out, "bench compare garbage", "parse");

    // ディレクトリは read エラー。
    let out = denno(
        home,
        &["bench", "--compare", &dir.to_string_lossy(), &good],
    );
    assert_runtime_error(&out, "bench compare directory", "通常ファイルでない");

    // 無限に読めるデバイスも上限付き読み取りで止まる。
    if Path::new("/dev/zero").exists() {
        let out = denno(home, &["bench", "--compare", "/dev/zero", &good]);
        assert_runtime_error(&out, "bench compare /dev/zero", "通常ファイルでない");
    }
}

#[test]
fn bench_rejects_huge_counts_before_network() {
    let td = TempDir::new("bench-counts");
    let home = td.as_path();

    // MAX_BENCH_TOKENS (1 << 24) を 1 超える値。
    let over = (1usize << 24) + 1;
    let out = denno(home, &["bench", "--pp", &over.to_string()]);
    assert_runtime_error(&out, "bench huge --pp", "--pp");

    // pp + depth の桁あふれ (usize::MAX の depth)。
    let out = denno(
        home,
        &[
            "bench",
            "--pp",
            "1",
            "--depths",
            &usize::MAX.to_string(),
        ],
    );
    assert_runtime_error(&out, "bench overflowing depth", "overflow");
}

// ===== 3. inspect =====

#[test]
fn inspect_refuses_non_regular_files_and_directories() {
    let td = TempDir::new("inspect");
    let home = td.as_path();

    // ディレクトリ。
    let out = denno(home, &["inspect", &td.as_path().to_string_lossy()]);
    assert_runtime_error(&out, "inspect directory", "ディレクトリ");

    // 通常ファイルでない (`/dev/null` は char デバイス)。
    if Path::new("/dev/null").exists() {
        let out = denno(home, &["inspect", "/dev/null"]);
        assert_runtime_error(&out, "inspect /dev/null", "通常ファイルでない");
    }

    // 中身が壊れた通常ファイルは panic せずエラー。
    let junk = td.write("junk.gguf", b"GGUF\x00\x00\x00\x00junk");
    let out = denno(home, &["inspect", &junk.to_string_lossy()]);
    assert_runtime_error(&out, "inspect junk gguf", "");
}

// ===== 4. doctor =====

#[test]
fn doctor_caps_absurd_split_count_without_oom() {
    let td = TempDir::new("doctor-split");
    let home = td.as_path();
    let dir = td.join("huge-split");
    std::fs::create_dir(&dir).expect("mkdir");
    std::fs::write(dir.join("m-00001-of-4294967295.gguf"), b"x").expect("write");

    let out = denno(home, &["doctor", "--dir", &dir.to_string_lossy()]);
    assert_runtime_error(&out, "doctor huge split count", "65535");
    assert!(
        stderr_of(&out).contains("上限"),
        "stderr={}",
        stderr_of(&out)
    );

    // 正常な分割は従来どおり OK (上限が正当な入力を壊さない)。
    let ok = td.join("ok-split");
    std::fs::create_dir(&ok).expect("mkdir");
    std::fs::write(ok.join("m-00001-of-00002.gguf"), b"aa").expect("write");
    std::fs::write(ok.join("m-00002-of-00002.gguf"), b"bb").expect("write");
    let out = denno(home, &["doctor", "--dir", &ok.to_string_lossy()]);
    assert_no_panic(&out, "doctor normal split");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        stderr_of(&out)
    );
}

// ===== 5. tokenize =====

#[test]
fn tokenize_rejects_malformed_messages_json() {
    let td = TempDir::new("tokenize-json");
    let home = td.as_path();
    let missing_dir = td.join("no-model");

    // 壊れた JSON は終了 2 (GGUF を開く前)。
    let bad = td.write("bad.json", b"{ \"messages\": ");
    let out = denno(
        home,
        &[
            "tokenize",
            "--dir",
            &missing_dir.to_string_lossy(),
            "--messages-json",
            &bad.to_string_lossy(),
        ],
    );
    assert_no_panic(&out, "tokenize bad messages json");
    assert_eq!(
        out.status.code(),
        Some(TOKENIZE_USAGE),
        "stderr={}",
        stderr_of(&out)
    );
    assert!(
        stderr_of(&out).contains("JSON"),
        "stderr={}",
        stderr_of(&out)
    );

    // ディレクトリ。
    let dir = td.join("json-as-dir");
    std::fs::create_dir(&dir).expect("mkdir");
    let out = denno(
        home,
        &[
            "tokenize",
            "--dir",
            &missing_dir.to_string_lossy(),
            "--messages-json",
            &dir.to_string_lossy(),
        ],
    );
    assert_no_panic(&out, "tokenize messages json directory");
    assert_eq!(out.status.code(), Some(TOKENIZE_USAGE));
    assert!(
        stderr_of(&out).contains("通常ファイルでない"),
        "stderr={}",
        stderr_of(&out)
    );

    // 無限に読めるデバイス。
    if Path::new("/dev/zero").exists() {
        let out = denno(
            home,
            &[
                "tokenize",
                "--dir",
                &missing_dir.to_string_lossy(),
                "--messages-json",
                "/dev/zero",
            ],
        );
        assert_no_panic(&out, "tokenize /dev/zero messages json");
        assert_eq!(out.status.code(), Some(TOKENIZE_USAGE));
        assert!(
            stderr_of(&out).contains("通常ファイルでない"),
            "stderr={}",
            stderr_of(&out)
        );
    }
}

#[test]
fn tokenize_stdin_rejects_non_utf8_with_exit_4() {
    let td = TempDir::new("tokenize-stdin");
    let home = td.as_path();
    let missing_dir = td.join("no-model");
    let out = run_with_stdin(
        &[
            "tokenize",
            "--dir",
            &missing_dir.to_string_lossy(),
            "--stdin",
        ],
        home,
        &[0xff, 0xfe, 0x00],
    );
    assert_no_panic(&out, "tokenize non-utf8 stdin");
    assert_eq!(
        out.status.code(),
        Some(TOKENIZE_INPUT),
        "stderr={}",
        stderr_of(&out)
    );
    assert!(
        stderr_of(&out).contains("UTF-8"),
        "stderr={}",
        stderr_of(&out)
    );

    // 正常な UTF-8 は GGUF 探索まで進み、無いので終了 3 (4 ではない)。
    let out = run_with_stdin(
        &[
            "tokenize",
            "--dir",
            &missing_dir.to_string_lossy(),
            "--stdin",
        ],
        home,
        b"hello",
    );
    assert_no_panic(&out, "tokenize utf8 stdin missing model");
    assert_eq!(
        out.status.code(),
        Some(TOKENIZE_LOAD),
        "stderr={}",
        stderr_of(&out)
    );
}

// ===== 6. 非 UTF-8 パス =====

#[cfg(unix)]
#[test]
fn non_utf8_paths_do_not_panic() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let td = TempDir::new("non-utf8");
    let home = td.as_path();
    let name = OsString::from_vec(b"model-\xff\xfe-dir".to_vec());
    let dir = td.as_path().join(&name);
    std::fs::create_dir(&dir).expect("mkdir non-utf8");

    // doctor: .gguf が無いので NG (終了 1) だが panic しない。
    let out = denno_os(
        home,
        &[
            std::ffi::OsStr::new("doctor"),
            std::ffi::OsStr::new("--dir"),
            dir.as_os_str(),
        ],
    );
    assert_no_panic(&out, "doctor non-utf8 dir");
    assert_eq!(out.status.code(), Some(RUNTIME_ERROR));

    // tokenize: GGUF が無いので終了 3。
    let out = denno_os(
        home,
        &[
            std::ffi::OsStr::new("tokenize"),
            std::ffi::OsStr::new("--dir"),
            dir.as_os_str(),
            std::ffi::OsStr::new("--text"),
            std::ffi::OsStr::new("x"),
        ],
    );
    assert_no_panic(&out, "tokenize non-utf8 dir");
    assert_eq!(out.status.code(), Some(TOKENIZE_LOAD));

    // 非 UTF-8 のファイル名を inspect に渡しても panic しない。
    let fname = OsString::from_vec(b"junk-\xff.gguf".to_vec());
    let file = td.as_path().join(&fname);
    std::fs::write(&file, b"not a gguf").expect("write");
    let out = denno_os(
        home,
        &[
            std::ffi::OsStr::new("inspect"),
            file.as_os_str(),
        ],
    );
    assert_no_panic(&out, "inspect non-utf8 path");
    assert_eq!(out.status.code(), Some(RUNTIME_ERROR));
}
