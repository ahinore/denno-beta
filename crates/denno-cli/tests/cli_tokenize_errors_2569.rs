//! task 2569: `denno tokenize` の「読めない入力」境界 (欠損パス / `.gguf` という
//! 名前のディレクトリ / 空・壊れたファイル / UTF-8 でないバイト列) を固定する。
//!
//! 既存の試験との分担:
//! - `tokenize_941`: 基本契約 (成功経路 / 終了コード 3・4 の代表例 / 分割 GGUF)
//! - `tokenize_edge_1149`: UTF-8 のバイト数と制御文字の表示
//! - `tokenize_edge_1634`: 引数の排他行列 / clap の解析エラー
//! - `tokenize_audit_1856`: JSON スキーマ / 数の整合 / `.gguf` ディレクトリの
//!   非採用 (P1856) / 切り詰めた GGUF の全オフセット
//!
//! ここは 2569 の範囲だけを厚くする:
//!
//! 1. 欠損パス (ファイル様の名前 / 既存ディレクトリ配下 / 末尾区切り /
//!    UTF-8 でないバイト列) は終了コード 3 の 1 行診断。
//! 2. `.gguf` で終わる名前のディレクトリを `--dir` に渡しても「モデル」として
//!    開かず、中身の `.gguf` ファイルだけを見る。
//! 3. 0 バイト / マジックのみ / 不正マジック / 全ゼロ / 疑似乱数 /
//!    UTF-8 でないバイト列のファイルは終了コード 3 で、stdout を汚さない。
//! 4. UTF-8 でない `--messages-json` は終了コード 2 (使い方の誤り)。
//!
//! 実モデル / ネットワーク / GPU は使わない。GGUF を組む必要も無い: ここで
//! 固定するのは「開けない入力をどう診断するか」だけで、成功経路は 941 / 1856
//! が持っている。

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

const USAGE_ERROR: i32 = 2;
const LOAD_ERROR: i32 = 3;
const STDERR_PREFIX: &str = "denno tokenize: ";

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
            "denno2569_{}_{}_{}_{}",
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
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    /// UTF-8 でないバイト列の名前でファイルを作る (パス表示の検査用)。
    fn write_raw_name(&self, name: &[u8], bytes: &[u8]) -> PathBuf {
        let p = self.path.join(OsStr::from_bytes(name));
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn mkdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("create dir");
        p
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn as_path(&self) -> &Path {
        &self.path
    }

    fn as_str(&self) -> &str {
        self.path.to_str().expect("temp dir is utf8")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== CLI 起動 =====

fn denno() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_denno"));
    // tokenize は DENNO_* を読まないが、ホスト環境で挙動が変わらないよう隔離する。
    for k in [
        "DENNO_FLASH_DIR",
        "DENNO_FLASH_HOST",
        "DENNO_FLASH_PORT",
        "DENNO_EXPERT_CACHE_MB",
        "DENNO_AUTO_CONFIG",
        "DENNO_API_KEYS",
    ] {
        c.env_remove(k);
    }
    c
}

fn run_os(dir: &OsStr, extra: &[&OsStr]) -> Output {
    let mut c = denno();
    c.arg("tokenize").arg("--dir").arg(dir);
    for e in extra {
        c.arg(e);
    }
    c.output().expect("spawn denno")
}

fn run_str(dir: &str, extra: &[&str]) -> Output {
    let mut c = denno();
    c.arg("tokenize").arg("--dir").arg(dir);
    for e in extra {
        c.arg(e);
    }
    c.output().expect("spawn denno")
}

fn run_path(dir: &Path, text: &str) -> Output {
    run_os(dir.as_os_str(), &[OsStr::new("--text"), OsStr::new(text)])
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// 読み込み段の失敗の共通形: 終了コード 3 / stdout 空 / 前置き付き 1 行 /
/// パニック無し。`needles` は診断に必ず含まれる断片。
fn assert_load_error(out: &Output, shown: &str, needles: &[&str]) {
    let err = stderr_of(out);
    assert_eq!(
        out.status.code(),
        Some(LOAD_ERROR),
        "`{shown}`: exit was {:?}, stderr={err}",
        out.status.code()
    );
    assert!(
        out.stdout.is_empty(),
        "`{shown}`: load error wrote to stdout: {}",
        stdout_of(out)
    );
    assert!(
        err.starts_with(STDERR_PREFIX),
        "`{shown}`: stderr must start with {STDERR_PREFIX:?}: {err}"
    );
    assert_eq!(
        err.lines().count(),
        1,
        "`{shown}`: diagnostic should be one line: {err}"
    );
    assert!(!err.contains("panicked"), "`{shown}`: panicked: {err}");
    for n in needles {
        assert!(err.contains(n), "`{shown}`: stderr lacks {n:?}: {err}");
    }
}

/// 使い方の失敗の共通形: 終了コード 2 / stdout 空 / 前置き付き 1 行。
fn assert_usage_error(out: &Output, shown: &str, needles: &[&str]) {
    let err = stderr_of(out);
    assert_eq!(
        out.status.code(),
        Some(USAGE_ERROR),
        "`{shown}`: exit was {:?}, stderr={err}",
        out.status.code()
    );
    assert!(
        out.stdout.is_empty(),
        "`{shown}`: usage error wrote to stdout: {}",
        stdout_of(out)
    );
    assert!(
        err.starts_with(STDERR_PREFIX),
        "`{shown}`: stderr must start with {STDERR_PREFIX:?}: {err}"
    );
    assert!(!err.contains("panicked"), "`{shown}`: panicked: {err}");
    for n in needles {
        assert!(err.contains(n), "`{shown}`: stderr lacks {n:?}: {err}");
    }
}

// ===== 1. 欠損パス =====

#[test]
fn missing_path_with_gguf_extension_is_a_load_error() {
    // 拡張子が `.gguf` でも存在しなければ「モデルを開けない」(3)。
    let td = TempDir::new("missgguf");
    let p = td.join("absent-2569.gguf");
    let out = run_path(&p, "a");
    assert_load_error(
        &out,
        &p.display().to_string(),
        &["存在しない", "absent-2569.gguf"],
    );
}

#[test]
fn missing_path_below_an_existing_directory_is_a_load_error() {
    // 親は在るが子が無い形。`read_dir` の失敗ではなく存在判定で 3 になる。
    let td = TempDir::new("misschild");
    let p = td.join("nested").join("model-2569.gguf");
    let out = run_path(&p, "a");
    assert_load_error(
        &out,
        &p.display().to_string(),
        &["存在しない", "model-2569.gguf"],
    );
}

#[test]
fn missing_path_with_trailing_separator_is_a_load_error() {
    let td = TempDir::new("trailsep");
    let mut p = td.join("ghost-2569").into_os_string();
    p.push("/");
    let out = run_os(&p, &[OsStr::new("--text"), OsStr::new("a")]);
    assert_load_error(&out, &p.to_string_lossy(), &["存在しない", "ghost-2569"]);
}

#[test]
fn missing_path_with_non_utf8_bytes_is_a_load_error() {
    // UTF-8 でないパスでも診断は 1 行で返る (display は置換文字になる)。
    let td = TempDir::new("badutf8path");
    let mut raw = td.as_path().as_os_str().as_bytes().to_vec();
    raw.extend_from_slice(b"/missing-\xff-2569.gguf");
    let p = OsStr::from_bytes(&raw);
    let out = run_os(p, &[OsStr::new("--text"), OsStr::new("a")]);
    assert_load_error(&out, &format!("{p:?}"), &["存在しない", "missing-"]);
}

// ===== 2. `.gguf` という名前のディレクトリ =====

#[test]
fn directory_named_like_a_gguf_is_not_opened_as_a_model() {
    // `--dir` 自体が `x.gguf` というディレクトリ。ファイルではないので中を
    // 走査し、`.gguf` ファイルが無いので 3 (ディレクトリをモデルとして開かない)。
    let td = TempDir::new("dirnamedgguf");
    let d = td.mkdir("model-2569.gguf");
    let out = run_path(&d, "a");
    assert_load_error(
        &out,
        &d.display().to_string(),
        &["model-2569.gguf", ".gguf"],
    );
    assert!(
        !stderr_of(&out).contains("GGUF を開けない"),
        "ディレクトリを GGUF として開いてはいけない: {}",
        stderr_of(&out)
    );
}

#[test]
fn directory_named_like_a_gguf_with_only_nested_dirs_has_no_model() {
    // `model.gguf/` の中に `part.gguf/` だけがある形。どちらもファイルでは
    // ないので採用されず「1 本も無い」で 3。
    let td = TempDir::new("dironlynested");
    let d = td.mkdir("model-2569.gguf");
    std::fs::create_dir_all(d.join("part-2569.gguf")).expect("create nested dir");
    let out = run_path(&d, "a");
    assert_load_error(
        &out,
        &d.display().to_string(),
        &["model-2569.gguf", "1 本も無い"],
    );
}

#[test]
fn nested_gguf_directory_is_skipped_but_a_sibling_file_is_used() {
    // `.gguf` 名のディレクトリと、壊れた `.gguf` ファイルが同居する形。
    // ディレクトリは捨てられ、ファイルだけが開かれて「GGUF を開けない」で 3。
    let td = TempDir::new("mixdir");
    let d = td.as_path().to_path_buf();
    std::fs::create_dir_all(d.join("sub-2569.gguf")).expect("create nested dir");
    td.write("real-2569.gguf", b"GGUF\x03\x00\x00\x00");
    let out = run_path(&d, "a");
    let err = stderr_of(&out);
    assert_load_error(&out, &d.display().to_string(), &["GGUF を開けない"]);
    assert!(
        !err.contains("1 本も無い"),
        "ファイルがあるのに「1 本も無い」は誤り: {err}"
    );
    // ディレクトリを開いた場合は診断にそのパスが載る (open/mmap の失敗)。
    // 載っていないこと = ディレクトリは採用されず、ファイルだけが開かれた。
    assert!(
        !err.contains("sub-2569.gguf"),
        "`.gguf` 名のディレクトリをモデルとして開いてはいけない: {err}"
    );
}

#[test]
fn empty_directory_has_no_model() {
    let td = TempDir::new("emptydir");
    let out = run_path(td.as_path(), "a");
    assert_load_error(&out, td.as_str(), &[".gguf", "1 本も無い"]);
}

// ===== 3. 空 / 壊れたファイル =====

#[test]
fn zero_length_gguf_file_is_a_load_error() {
    // 0 バイトは mmap できず、開けない (3)。
    let td = TempDir::new("zero");
    let p = td.write("empty-2569.gguf", b"");
    let out = run_path(&p, "a");
    // 0 バイトはヘッダ解析の EOF になる (診断はパスを含まない)。
    assert_load_error(&out, &p.display().to_string(), &["GGUF を開けない"]);
}

#[test]
fn truncated_and_wrong_magic_inputs_are_load_errors() {
    // マジックのみ / マジック + 途中までのバージョン / 不正マジック / 全ゼロ /
    // 疑似乱数。どれも 3 で 1 行、stdout は空。
    let mut pseudo_random = vec![0u8; 4096];
    let mut x: u32 = 0x1234_5678;
    for b in pseudo_random.iter_mut() {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (x >> 24) as u8;
    }
    let cases: &[(&str, Vec<u8>)] = &[
        ("magic_only", b"GGUF".to_vec()),
        ("magic_version", b"GGUF\x03\x00".to_vec()),
        ("wrong_magic", b"GGUX\x03\x00\x00\x00".to_vec()),
        ("zeros", vec![0u8; 64]),
        ("pseudo_random", pseudo_random),
    ];
    for (tag, bytes) in cases {
        let td = TempDir::new(tag);
        let name = format!("{tag}-2569.gguf");
        let p = td.write(&name, bytes);
        let out = run_path(&p, "a");
        assert_load_error(&out, &p.display().to_string(), &["GGUF を開けない"]);
    }
}

#[test]
fn non_utf8_file_contents_are_load_errors() {
    // ファイルの中身が UTF-8 でなくても診断は 1 行の 3 (パニックしない)。
    let td = TempDir::new("badutf8body");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&[0xFF, 0xFE, 0x80, 0x81, 0x00]);
    let p = td.write("bad-2569.gguf", &bytes);
    let out = run_path(&p, "a");
    assert_load_error(&out, &p.display().to_string(), &["GGUF を開けない"]);
}

#[test]
fn non_utf8_file_name_is_reported_without_panic() {
    // `.gguf` で終わるが名前が UTF-8 でないファイル。表示は置換文字になるが、
    // 診断は 1 行で返り、stdout は空のまま 3。
    let td = TempDir::new("badutf8name");
    let p = td.write_raw_name(b"model-\xff-2569.gguf", b"GGUF\x03\x00\x00\x00");
    let out = run_path(td.as_path(), "a");
    let err = stderr_of(&out);
    assert_eq!(
        out.status.code(),
        Some(LOAD_ERROR),
        "exit was {:?}, stderr={err}",
        out.status.code()
    );
    assert!(
        out.stdout.is_empty(),
        "stdout must stay empty: {}",
        stdout_of(&out)
    );
    assert!(err.starts_with(STDERR_PREFIX), "stderr prefix: {err}");
    assert_eq!(
        err.lines().count(),
        1,
        "diagnostic should be one line: {err}"
    );
    assert!(!err.contains("panicked"), "panicked: {err}");
    assert!(
        err.contains("GGUF を開けない"),
        "must report the open failure: {err}"
    );
    // stderr は UTF-8 として妥当 (生バイトをそのまま流さない)。
    String::from_utf8(out.stderr.clone()).expect("stderr must stay valid UTF-8");
    assert!(p.exists(), "fixture must still exist while asserted");
}

// ===== 4. UTF-8 でない --messages-json =====

#[test]
fn non_utf8_messages_json_is_a_usage_error() {
    // JSON ファイルが UTF-8 でない = 使い方の誤り (2)。GGUF の読み込みより先。
    let td = TempDir::new("badjson");
    td.write("m-2569.gguf", b"GGUF\x03\x00\x00\x00");
    let p = td.write("messages-2569.json", &[0xFF, 0xFE, 0x7B, 0x7D]);
    let out = run_str(
        td.as_str(),
        &["--messages-json", p.to_str().expect("utf8 path")],
    );
    assert_usage_error(
        &out,
        &p.display().to_string(),
        &["--messages-json", "読めない"],
    );
}
