//! task 2549: 全サブコマンドの `--help` が終了コード 0、未知フラグが非 0 で
//! 終わることを実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! CPU のみ。ネットワーク・GPU・外部モデルファイルには一切触れない。各子
//! プロセスはテスト専用の一時ディレクトリを cwd と `HOME` に据えるので、
//! モデルキャッシュは空のまま固定され、ホストの状態に依存しない。
//!
//! 固定する契約:
//! 1. 全サブコマンドの `--help` / `-h` は終了コード 0、stdout に `Usage:`、
//!    stderr は空、panic / backtrace の痕跡なし。
//! 2. トップレベルの `--help` は全サブコマンド名を列挙する。
//! 3. `--version` / `-V` / `version` サブコマンドは終了コード 0 で同じ
//!    バージョン文字列を出す。
//! 4. 全サブコマンドの未知フラグ、未知のトップレベルフラグ、未知の
//!    サブコマンドは非 0 で終わり、stdout は空、stderr に診断を出す。
//! 5. `--help` と解析エラーは cwd にファイルを作らない。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `src/main.rs` の `enum Commands` と 1 対 1 で対応する kebab-case 名。
/// `subcommands_match_main_rs` が乖離を検出する。
const SUBCOMMANDS: &[&str] = &[
    "pull",
    "models",
    "info",
    "generate",
    "serve-flash",
    "chat",
    "abliterate",
    "bench",
    "serve",
    "inspect",
    "tokenize",
    "doctor",
    "version",
];

const CLAP_ERROR: i32 = 2;
const PANIC: i32 = 101;

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ (Drop で再帰削除)。cwd と HOME の両方に使う。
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
            "denno2549_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn as_path(&self) -> &Path {
        &self.path
    }

    fn home(&self) -> PathBuf {
        self.path.join("home")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// 隔離した環境で denno を起動する。cwd と HOME を一時ディレクトリへ差し替え、
/// `DENNO_*` / `RUST_LOG` / `RUST_BACKTRACE` を落として出力を決定的にする。
fn denno(t: &TempDir, args: &[&str]) -> Output {
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.current_dir(t.as_path());
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    cmd.env_remove("RUST_LOG");
    cmd.env_remove("RUST_BACKTRACE");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("DENNO_") {
            cmd.env_remove(&k);
        }
    }
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// panic の痕跡 (終了コード 101 / `panicked at` / backtrace 注記) が無いこと。
fn assert_no_panic(o: &Output, what: &str) {
    let err = stderr(o);
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{what}: 子プロセスが panic した: stderr=\n{err}"
    );
    for needle in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(
            !err.contains(needle),
            "{what}: stderr に {needle:?} がある:\n{err}"
        );
    }
}

/// cwd 配下の全エントリ (相対パス、ソート済み)。stray file 検査用。
fn snapshot(dir: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .to_string();
            out.push(rel);
            if p.is_dir() {
                walk(root, &p, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// `--help` の共通形: 終了コード 0、stdout に `Usage:`、stderr 空。
fn assert_help_ok(o: &Output, what: &str) {
    assert_no_panic(o, what);
    assert!(
        o.status.success(),
        "{what}: exit was {:?}, stderr={}",
        o.status.code(),
        stderr(o)
    );
    let out = stdout(o);
    assert!(!out.trim().is_empty(), "{what}: stdout is empty");
    assert!(out.contains("Usage:"), "{what}: no Usage section: {out}");
    assert!(
        stderr(o).is_empty(),
        "{what}: help wrote to stderr: {}",
        stderr(o)
    );
}

/// 未知フラグ / 未知サブコマンドの共通形: 非 0、stdout 空、stderr に診断。
fn assert_nonzero_diagnostic(o: &Output, what: &str) {
    assert_no_panic(o, what);
    let code = o.status.code();
    assert!(
        !o.status.success(),
        "{what}: 未知フラグなのに終了コード 0 で成功した"
    );
    assert_ne!(
        code,
        Some(PANIC),
        "{what}: panic した: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{what}: 解析エラーで stdout に何か出た");
    let err = stderr(o);
    assert!(!err.trim().is_empty(), "{what}: stderr が空");
    let first = err.lines().next().unwrap_or("");
    assert!(
        first.starts_with("error:"),
        "{what}: stderr 1 行目が `error:` で始まらない: {err}"
    );
}

// ===== 1. 全サブコマンドの --help / -h =====

#[test]
fn every_subcommand_help_exits_zero() {
    for sub in SUBCOMMANDS {
        for flag in ["--help", "-h"] {
            let t = TempDir::new("help");
            let o = denno(&t, &[sub, flag]);
            let what = format!("denno {sub} {flag}");
            assert_help_ok(&o, &what);
            assert!(
                stdout(&o).contains(sub),
                "{what}: usage text does not mention `{sub}`"
            );
            assert_eq!(
                snapshot(t.as_path()),
                vec!["home".to_string()],
                "{what}: ヘルプが cwd にファイルを作った"
            );
        }
    }
}

#[test]
fn top_level_help_lists_every_subcommand() {
    let t = TempDir::new("top_help");
    let o = denno(&t, &["--help"]);
    assert_help_ok(&o, "denno --help");
    let out = stdout(&o);
    for sub in SUBCOMMANDS {
        assert!(
            out.contains(sub),
            "denno --help does not mention subcommand `{sub}`"
        );
    }
}

// ===== 2. バージョン =====

#[test]
fn version_flags_exit_zero_and_agree() {
    let t = TempDir::new("version");
    let long = denno(&t, &["--version"]);
    let short = denno(&t, &["-V"]);
    let sub = denno(&t, &["version"]);

    for (o, what) in [
        (&long, "denno --version"),
        (&short, "denno -V"),
        (&sub, "denno version"),
    ] {
        assert_no_panic(o, what);
        assert!(
            o.status.success(),
            "{what}: exit was {:?}, stderr={}",
            o.status.code(),
            stderr(o)
        );
        assert!(
            stderr(o).is_empty(),
            "{what}: wrote to stderr: {}",
            stderr(o)
        );
    }

    let expected = format!("denno {}", env!("CARGO_PKG_VERSION"));
    assert_eq!(stdout(&long).trim_end(), expected, "--version mismatch");
    assert_eq!(stdout(&short).trim_end(), expected, "-V mismatch");
    let sub_first = stdout(&sub).lines().next().unwrap_or("").to_string();
    assert_eq!(
        sub_first, expected,
        "`version` の 1 行目が --version と一致しない"
    );
}

// ===== 3. 未知フラグは非 0 =====

#[test]
fn every_subcommand_rejects_unknown_flag() {
    for sub in SUBCOMMANDS {
        let t = TempDir::new("unknown_flag");
        let o = denno(&t, &[sub, "--definitely-not-a-flag-2549"]);
        let what = format!("denno {sub} --definitely-not-a-flag-2549");
        assert_nonzero_diagnostic(&o, &what);
        assert_eq!(
            o.status.code(),
            Some(CLAP_ERROR),
            "{what}: clap の解析エラーは 2 で終わるはず: stderr=\n{}",
            stderr(&o)
        );
        assert!(
            stderr(&o).contains("--definitely-not-a-flag-2549"),
            "{what}: stderr が問題のフラグを名指ししない"
        );
        assert_eq!(
            snapshot(t.as_path()),
            vec!["home".to_string()],
            "{what}: 解析エラーが cwd にファイルを作った"
        );
    }
}

#[test]
fn unknown_top_level_flag_and_subcommand_fail() {
    let t = TempDir::new("unknown_top");
    let flag = denno(&t, &["--definitely-not-a-flag-2549"]);
    assert_nonzero_diagnostic(&flag, "denno --definitely-not-a-flag-2549");

    let sub = denno(&t, &["definitely-not-a-subcommand-2549"]);
    assert_nonzero_diagnostic(&sub, "denno definitely-not-a-subcommand-2549");
    assert!(
        stderr(&sub).contains("definitely-not-a-subcommand-2549"),
        "未知サブコマンドの診断が名前を含まない: {}",
        stderr(&sub)
    );
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "未知サブコマンドが cwd にファイルを作った"
    );
}

// ===== 4. src/main.rs との同期 =====

/// CamelCase の variant 名を clap 既定の kebab-case に直す。
fn kebab(variant: &str) -> String {
    let mut out = String::new();
    for (i, ch) in variant.char_indices() {
        if ch.is_ascii_uppercase() {
            if i != 0 {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// `src/main.rs` の `enum Commands { ... }` から variant 名を拾う。
fn variants_in_main() -> Vec<String> {
    let src = include_str!("../src/main.rs");
    let mut in_enum = false;
    let mut found = Vec::new();
    for line in src.lines() {
        if !in_enum {
            if line.trim() == "enum Commands {" {
                in_enum = true;
            }
            continue;
        }
        // enum 本体はトップレベルの `}` で終わる。
        if !line.starts_with(' ') && line.trim_start().starts_with('}') {
            break;
        }
        // variant は 4 スペース字下げ。フィールド (8 スペース) と
        // ネストした variant 本体の閉じ括弧は無視する。
        let indent = line.len() - line.trim_start().len();
        if indent != 4 {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.starts_with('#') || trimmed.starts_with('}') {
            continue;
        }
        if let Some(first) = trimmed.split(|c: char| !c.is_alphanumeric()).next() {
            if first.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                found.push(kebab(first));
            }
        }
    }
    found
}

#[test]
fn subcommands_match_main_rs() {
    let mut from_src = variants_in_main();
    from_src.sort();
    let mut listed: Vec<String> = SUBCOMMANDS.iter().map(|s| s.to_string()).collect();
    listed.sort();
    assert_eq!(
        from_src, listed,
        "tests の SUBCOMMANDS が src/main.rs の enum Commands とずれている"
    );
}
