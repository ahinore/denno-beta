//! task 1809: `denno` の終了コード・ヘルプ・バージョン・未知フラグの一貫性試験。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を起動する。ネットワークにも GPU にも
//! 触れない入力だけを与える。各子プロセスはテスト専用の一時ディレクトリを
//! cwd と `HOME` に据えるので、モデルキャッシュは空のまま固定される。
//!
//! 固定する契約:
//! 1. 全サブコマンドの `--help` / `-h` は終了コード 0、stdout に `Usage:`、
//!    stderr は空、panic / backtrace の痕跡なし。
//! 2. `--version` / `-V` / `version` サブコマンドは同じバージョン文字列を出し、
//!    終了コード 0。`version` の 1 行目が `--version` の出力と一致する。
//! 3. 未知のサブコマンド / 未知フラグ / サブコマンド無しは終了コード 2、
//!    stdout 空、stderr の 1 行目が `error:` で始まる簡潔な診断。
//! 4. オフライン系サブコマンドの必須引数欠落は非 0 で終わり、cwd に
//!    ファイルを一切作らない。
//!
//! 実測メモ: `config` というサブコマンドは存在しない (設定は
//! `serve-flash --config PATH` のフラグ)。したがって「config」の欠落試験は
//! 存在しない設定ファイルを `--print-config` 付きで渡す形で固定する。
//!
//! 終了コードは clap が 2、main の `Result` 経路 (anyhow) が 1、
//! `tokenize` の自前経路は 2 (使い方) / 3 (GGUF) / 4 (標準入力) を返す。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const CLAP_ERROR: i32 = 2;
const RUNTIME_ERROR: i32 = 1;
const PANIC: i32 = 101;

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
            "denno1809_{}_{}_{}_{}",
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
    // ホストの DENNO_* をすべて落とす (設定の解決結果を固定する)。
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

/// clap の解析エラー共通形: 終了コード 2、stdout 空、stderr 1 行目が `error:`。
fn assert_clap_error(o: &Output, what: &str, needles: &[&str]) {
    assert_no_panic(o, what);
    assert_eq!(
        o.status.code(),
        Some(CLAP_ERROR),
        "{what}: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{what}: clap エラーで stdout に何か出た");
    let err = stderr(o);
    let first = err.lines().next().unwrap_or("");
    assert!(
        first.starts_with("error:"),
        "{what}: stderr 1 行目が `error:` で始まらない: {err}"
    );
    // 「簡潔」= 1 行目が長すぎない (usage の羅列を 1 行に詰めない)。
    assert!(
        first.len() < 240,
        "{what}: エラー 1 行目が長すぎる ({} 文字): {first}",
        first.len()
    );
    for n in needles {
        assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
    }
}

// ===== 1. ヘルプ =====

#[test]
fn every_subcommand_help_exits_zero_with_usage() {
    for sub in SUBCOMMANDS {
        for flag in ["--help", "-h"] {
            let t = TempDir::new("help");
            let o = denno(&t, &[sub, flag]);
            let what = format!("denno {sub} {flag}");
            assert_help_ok(&o, &what);
            let out = stdout(&o);
            assert!(
                out.contains(sub),
                "{what}: usage text does not mention `{sub}`: {out}"
            );
            // ヘルプは読み取り専用 (cwd にファイルを作らない)。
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

#[test]
fn no_arguments_prints_usage_and_exits_two() {
    // clap の `DisplayHelpOnMissingArgumentOrSubcommand` 経路。`error:` 行は
    // 出さず、ヘルプ全文を stderr に出して終了コード 2 で止まる (実測)。
    let t = TempDir::new("no_args");
    let o = denno(&t, &[]);
    assert_no_panic(&o, "denno");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr=\n{}", stderr(&o));
    assert_eq!(stdout(&o), "", "denno (引数なし) が stdout に書いた");
    let err = stderr(&o);
    assert!(err.contains("Usage:"), "引数なしで Usage が無い:\n{err}");
    assert!(!err.contains("panicked"), "引数なしで panic した:\n{err}");
}

// ===== 2. バージョン =====

#[test]
fn version_flags_agree_with_version_subcommand() {
    let t = TempDir::new("version");
    let long = denno(&t, &["--version"]);
    let short = denno(&t, &["-V"]);
    let sub = denno(&t, &["version"]);

    for (o, what) in [(&long, "denno --version"), (&short, "denno -V")] {
        assert_no_panic(o, what);
        assert!(
            o.status.success(),
            "{what}: exit was {:?}, stderr={}",
            o.status.code(),
            stderr(o)
        );
        assert!(
            stderr(o).is_empty(),
            "{what}: version wrote to stderr: {}",
            stderr(o)
        );
    }
    assert_no_panic(&sub, "denno version");
    assert!(
        sub.status.success(),
        "denno version: exit was {:?}",
        sub.status.code()
    );
    assert!(
        stderr(&sub).is_empty(),
        "denno version: wrote to stderr: {}",
        stderr(&sub)
    );

    let expected = format!("denno {}", env!("CARGO_PKG_VERSION"));
    assert_eq!(stdout(&long).trim_end(), expected, "--version mismatch");
    assert_eq!(stdout(&short).trim_end(), expected, "-V mismatch");
    let sub_first = stdout(&sub).lines().next().unwrap_or("").to_string();
    assert_eq!(
        sub_first, expected,
        "`version` の 1 行目が --version と一致しない"
    );
}

#[test]
fn version_help_is_clean() {
    let t = TempDir::new("version_help");
    let o = denno(&t, &["version", "--help"]);
    assert_help_ok(&o, "denno version --help");
    assert!(
        stdout(&o).contains("--json"),
        "denno version --help does not mention --json"
    );
}

// ===== 3. 未知のサブコマンド / 未知フラグ =====

#[test]
fn unknown_subcommand_is_a_concise_clap_error() {
    let t = TempDir::new("unknown_sub");
    let o = denno(&t, &["definitely-not-a-subcommand-1809"]);
    assert_clap_error(
        &o,
        "denno definitely-not-a-subcommand-1809",
        &[
            "unrecognized subcommand",
            "definitely-not-a-subcommand-1809",
        ],
    );
}

#[test]
fn unknown_top_level_flag_is_a_concise_clap_error() {
    let t = TempDir::new("unknown_top_flag");
    let o = denno(&t, &["--definitely-not-a-flag-1809"]);
    assert_clap_error(
        &o,
        "denno --definitely-not-a-flag-1809",
        &["unexpected argument", "--definitely-not-a-flag-1809"],
    );
}

#[test]
fn every_subcommand_rejects_unknown_flag() {
    for sub in SUBCOMMANDS {
        let t = TempDir::new("unknown_flag");
        let o = denno(&t, &[sub, "--definitely-not-a-flag-1809"]);
        let what = format!("denno {sub} --definitely-not-a-flag-1809");
        assert_clap_error(
            &o,
            &what,
            &["unexpected argument", "--definitely-not-a-flag-1809"],
        );
        assert_eq!(
            snapshot(t.as_path()),
            vec!["home".to_string()],
            "{what}: 解析エラーが cwd にファイルを作った"
        );
    }
}

// ===== 4. 必須引数の欠落と stray file =====

#[test]
fn missing_required_arguments_fail_without_stray_files() {
    // (argv, stderr に必ず出る断片, 終了コード)
    let cases: &[(&[&str], &[&str], i32)] = &[
        (&["inspect"], &["required arguments", "<PATH>"], CLAP_ERROR),
        (&["tokenize"], &["required arguments", "--dir"], CLAP_ERROR),
        // 引数解析は通るが使い方の誤り (自前経路で 2)。
        (
            &["tokenize", "--dir", "."],
            &["--text", "--stdin"],
            CLAP_ERROR,
        ),
        // `--compare` は 2 値必須。1 値だけだと clap が拒否する。
        (
            &["bench", "--compare", "only-one.json"],
            &["--compare", "2 values required"],
            CLAP_ERROR,
        ),
    ];
    for (args, needles, code) in cases {
        let t = TempDir::new("missing_arg");
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_no_panic(&o, &what);
        assert_eq!(
            o.status.code(),
            Some(*code),
            "{what}: stderr=\n{}",
            stderr(&o)
        );
        assert_eq!(stdout(&o), "", "{what}: エラーで stdout に何か出た");
        let err = stderr(&o);
        assert!(!err.trim().is_empty(), "{what}: stderr が空");
        for n in *needles {
            assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
        }
        assert_eq!(
            snapshot(t.as_path()),
            vec!["home".to_string()],
            "{what}: cwd にファイルを作った"
        );
    }
}

#[test]
fn missing_config_file_fails_cleanly_without_stray_files() {
    // `config` というサブコマンドは無い。オフラインの設定経路は
    // `serve-flash --config PATH --print-config` で、読み込みは bind より前。
    let t = TempDir::new("missing_cfg");
    let missing = t.as_path().join("definitely-missing-1809.toml");
    let o = denno(
        &t,
        &[
            "serve-flash",
            "--config",
            missing.to_str().unwrap(),
            "--print-config",
        ],
    );
    assert_no_panic(&o, "denno serve-flash --config <missing> --print-config");
    assert_eq!(
        o.status.code(),
        Some(RUNTIME_ERROR),
        "stderr=\n{}",
        stderr(&o)
    );
    assert_eq!(stdout(&o), "", "設定読み込み失敗で stdout に何か出た");
    let err = stderr(&o);
    assert!(!err.trim().is_empty(), "設定読み込み失敗の stderr が空");
    assert!(
        err.contains("definitely-missing-1809.toml"),
        "stderr が問題のパスを名指ししない:\n{err}"
    );
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "設定読み込み失敗で cwd にファイルを作った"
    );
}

#[test]
fn print_config_writes_nothing_and_exits_zero() {
    // 正の対照: `--print-config` は解決結果を stdout に出すだけで、
    // サーバーも bind もせず、cwd にファイルを作らない。
    let t = TempDir::new("print_cfg");
    let dir = t.as_path().join("models");
    let o = denno(
        &t,
        &[
            "serve-flash",
            "--dir",
            dir.to_str().unwrap(),
            "--print-config",
        ],
    );
    assert_no_panic(&o, "denno serve-flash --dir <tmp> --print-config");
    assert!(
        o.status.success(),
        "print-config: exit was {:?}, stderr={}",
        o.status.code(),
        stderr(&o)
    );
    assert!(!stdout(&o).trim().is_empty(), "print-config: stdout が空");
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "print-config が cwd にファイルを作った"
    );
}

// ===== 5. src/main.rs との同期 =====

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
        if line == "}" {
            break;
        }
        let Some(rest) = line.strip_prefix("    ") else {
            continue;
        };
        if rest.starts_with(char::is_whitespace) {
            continue; // 8 スペース = フィールド
        }
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        if name.is_empty() || !name.starts_with(|c: char| c.is_ascii_uppercase()) {
            continue;
        }
        let after = &rest[name.len()..];
        if after.trim_start().starts_with('{') || after.trim_start().starts_with(',') {
            found.push(name);
        }
    }
    assert!(
        !found.is_empty(),
        "could not parse `enum Commands` variants from src/main.rs"
    );
    found
}

#[test]
fn subcommands_match_main_rs() {
    let mut expected: Vec<String> = variants_in_main().iter().map(|v| kebab(v)).collect();
    let mut listed: Vec<String> = SUBCOMMANDS.iter().map(|s| s.to_string()).collect();
    expected.sort();
    listed.sort();
    assert_eq!(
        listed, expected,
        "SUBCOMMANDS is out of sync with `enum Commands` in src/main.rs"
    );
}
