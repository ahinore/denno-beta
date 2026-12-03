//! task 3979: denno-cli のサブコマンド / フラグ契約を実バイナリで固定する。
//!
//! 対象:
//! 1. `--help` / `--version` / `version` と、登録済み全サブコマンドの
//!    `<sub> --help` が終了 0・非空 stdout で終わる。
//! 2. 未知サブコマンド / 未知フラグ / 必須引数欠落は非 0 で止まり、stderr が
//!    `error:` で始まり、問題のトークンを名指しする。
//! 3. 存在しないモデル / 設定ファイルのパスは非 0 で止まり、panic しない。
//! 4. 数値・境界フラグ (`--port`, `--max-ctx`, `--temperature`, `--threads`) の
//!    不正値は非 0 で止まり、panic しない。
//! 5. 同時指定できないフラグ / 前提フラグを欠く組み合わせは非 0 で止まる。
//!
//! CPU のみ。GPU・ネットワーク・実モデルファイル・待ち受けソケットは使わない。
//! 各子プロセスはテスト専用の一時ディレクトリを cwd と HOME に据え、
//! `DENNO_*` / `RUST_LOG` / `RUST_BACKTRACE` を落とすのでホスト状態に依存しない。
//!
//! 実測メモ:
//! - `--port 0` は `serve` / `serve-flash` の「OS 任せの一時ポート」として
//!   既存契約 (cli_startup_summary_3029 / cli_bind_edges_3176 等) が 0 を受け取る。
//!   ここでは `serve repo/x --port 0` が「未キャッシュ」で非 0 になることと、
//!   `serve-flash --port 0 --print-config` がソケットを開かず 0 で終わることを
//!   固定し、0 を不正値として潰さない (既存の待ち受け契約を壊さない)。
//! - `--threads` という CLI フラグは denno に存在しない (スレッド数は
//!   `RAYON_NUM_THREADS` と論理 CPU から自動決定)。`--threads 0/-1` は
//!   未知フラグとして終了 2 になることを固定する。
//! - `--temperature -1` は clap が `-1` をフラグ位置のトークンとして拒否する
//!   (終了 2)。task 2699 の既存契約を維持する。`NaN` / `inf` は値として通り、
//!   task 3979 で送信前の引数エラー (終了 1、`--temperature` を名指し) にした。
//!   以前は `chat --temperature NaN` が REPL に入り終了 0 になっていた。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// tokenize の自前エラー (入力ファイル不在など)。
const TOKENIZE_INPUT_ERROR: i32 = 3;
/// Rust の panic。
const PANIC: i32 = 101;

/// `Commands` enum に登録されている全サブコマンド (clap の kebab-case 名)。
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
            "denno3979_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn home(&self) -> PathBuf {
        self.path.join("home")
    }

    fn missing(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// 隔離した環境で denno を起動する。stdin は閉じる (chat の REPL が待たない)。
fn denno(t: &TempDir, args: &[&str]) -> Output {
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.current_dir(t.path());
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("DENNO_") {
            cmd.env_remove(&k);
        }
    }
    cmd.env_remove("RUST_LOG");
    cmd.env_remove("RUST_BACKTRACE");
    cmd.stdin(std::process::Stdio::null());
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn what(args: &[&str]) -> String {
    format!("denno {}", args.join(" "))
}

/// panic の痕跡 (終了コード 101 / `panicked at` / backtrace 注記) が無いこと。
fn assert_no_panic(o: &Output, ctx: &str) {
    let err = stderr(o);
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{ctx}: 子プロセスが panic した: stderr=\n{err}"
    );
    for needle in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(
            !err.contains(needle),
            "{ctx}: stderr に {needle:?} がある:\n{err}"
        );
    }
}

/// 失敗の共通契約: 非 0、panic 無し、非空 stderr、ANSI エスケープ無し。
fn assert_clean_failure(o: &Output, ctx: &str) -> String {
    assert_no_panic(o, ctx);
    assert!(
        !o.status.success(),
        "{ctx}: 不正な入力なのに終了 0\nstdout:\n{}",
        stdout(o)
    );
    let err = stderr(o);
    assert!(!err.trim().is_empty(), "{ctx}: stderr が空");
    assert!(
        !err.contains('\u{1b}'),
        "{ctx}: stderr に ANSI エスケープが混ざった:\n{err:?}"
    );
    err
}

/// clap の解析エラー共通形: 終了コード 2、stdout 空、1 行目が `error:`、
/// 問題のトークンと直し方 (Usage / --help 案内) を含む。
fn assert_clap_error(o: &Output, ctx: &str, needles: &[&str]) {
    assert_no_panic(o, ctx);
    assert_eq!(
        o.status.code(),
        Some(CLAP_ERROR),
        "{ctx}: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{ctx}: 解析エラーで stdout に何か出た");
    let err = stderr(o);
    let first = err.lines().next().unwrap_or("");
    assert!(
        first.starts_with("error:"),
        "{ctx}: stderr 1 行目が `error:` で始まらない: {err}"
    );
    assert!(
        err.contains("Usage:") || err.contains("For more information, try '--help'"),
        "{ctx}: stderr に直し方が無い:\n{err}"
    );
    for n in needles {
        assert!(err.contains(n), "{ctx}: stderr に {n:?} が無い:\n{err}");
    }
}

fn assert_ok(o: &Output, ctx: &str) {
    assert_no_panic(o, ctx);
    assert!(
        o.status.success(),
        "{ctx}: 終了コード {:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        stdout(o),
        stderr(o)
    );
}

// ===== 1. help / version =====

#[test]
fn help_and_version_succeed_with_nonempty_stdout() {
    let t = TempDir::new("help");

    for args in [
        &["--help"][..],
        &["--version"][..],
        &["version"][..],
        &["version", "--json"][..],
    ] {
        let o = denno(&t, args);
        let ctx = what(args);
        assert_ok(&o, &ctx);
        assert!(!stdout(&o).trim().is_empty(), "{ctx}: stdout が空");
    }

    for sub in SUBCOMMANDS {
        let args = [*sub, "--help"];
        let o = denno(&t, &args);
        let ctx = what(&args);
        assert_ok(&o, &ctx);
        let out = stdout(&o);
        assert!(!out.trim().is_empty(), "{ctx}: stdout が空");
        assert!(
            out.contains("Usage:"),
            "{ctx}: ヘルプに Usage: が無い:\n{out}"
        );
    }
}

#[test]
fn top_level_help_lists_every_registered_subcommand() {
    let t = TempDir::new("help_list");
    let o = denno(&t, &["--help"]);
    assert_ok(&o, "denno --help");
    let out = stdout(&o);
    for sub in SUBCOMMANDS {
        assert!(
            out.contains(sub),
            "denno --help にサブコマンド {sub:?} が無い:\n{out}"
        );
    }
}

// ===== 2. 未知サブコマンド / 未知フラグ =====

#[test]
fn unknown_subcommand_exits_two_with_clean_stderr() {
    let t = TempDir::new("unknown_sub");
    for args in [
        &["definitely-not-a-subcommand-3979"][..],
        &["--definitely-not-a-flag-3979"][..],
    ] {
        let o = denno(&t, args);
        let ctx = what(args);
        let err = assert_clean_failure(&o, &ctx);
        assert_eq!(o.status.code(), Some(CLAP_ERROR), "{ctx}: stderr=\n{err}");
        assert_eq!(stdout(&o), "", "{ctx}: stdout に何か出た");
        assert!(
            err.lines().next().unwrap_or("").starts_with("error:"),
            "{ctx}: stderr 1 行目が `error:` で始まらない:\n{err}"
        );
    }
}

#[test]
fn no_arguments_prints_help_and_exits_two() {
    // サブコマンド必須。clap は help を stderr に出して終了 2
    // (`error:` 前置きではなく Usage 一覧)。panic はしない。
    let t = TempDir::new("no_args");
    let o = denno(&t, &[]);
    let err = assert_clean_failure(&o, "denno");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr:\n{err}");
    assert_eq!(stdout(&o), "", "denno: stdout に何か出た");
    assert!(err.contains("Usage:"), "stderr に Usage: が無い:\n{err}");
}

#[test]
fn unknown_flag_matrix_exits_two() {
    let t = TempDir::new("unknown_flag");
    let cases: &[(&[&str], &str)] = &[
        (
            &["serve", "repo/x", "--definitely-not-a-flag-3979"],
            "--definitely-not-a-flag-3979",
        ),
        (
            &["serve-flash", "--definitely-not-a-flag-3979"],
            "--definitely-not-a-flag-3979",
        ),
        (
            &["chat", "--definitely-not-a-flag-3979"],
            "--definitely-not-a-flag-3979",
        ),
        (
            &[
                "generate",
                "repo/x",
                "--prompt",
                "p",
                "--definitely-not-a-flag-3979",
            ],
            "--definitely-not-a-flag-3979",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "m.gguf",
                "--definitely-not-a-flag-3979",
            ],
            "--definitely-not-a-flag-3979",
        ),
        (
            &["inspect", "m.gguf", "--definitely-not-a-flag-3979"],
            "--definitely-not-a-flag-3979",
        ),
        (
            &["doctor", "--definitely-not-a-flag-3979"],
            "--definitely-not-a-flag-3979",
        ),
        (
            &["bench", "--definitely-not-a-flag-3979"],
            "--definitely-not-a-flag-3979",
        ),
    ];
    for (args, token) in cases {
        let o = denno(&t, args);
        let ctx = what(args);
        assert_clap_error(&o, &ctx, &["unexpected argument", token]);
    }
}

#[test]
fn threads_flag_does_not_exist_and_is_rejected_cleanly() {
    // denno に --threads は無い。0 / -1 も「未知フラグ」として終了 2。
    let t = TempDir::new("threads");
    for value in ["0", "-1", "4"] {
        let args = ["generate", "repo/x", "--prompt", "p", "--threads", value];
        let o = denno(&t, &args);
        let ctx = what(&args);
        assert_clap_error(&o, &ctx, &["unexpected argument", "--threads"]);
    }
}

// ===== 3. 必須引数欠落 =====

#[test]
fn missing_required_arguments_exit_two() {
    let t = TempDir::new("missing");
    let cases: &[&[&str]] = &[
        &["pull"],
        &["info"],
        &["serve"],
        &["generate"],
        &["generate", "repo/x"],
        &["inspect"],
        &["tokenize"],
        &["abliterate"],
        &["abliterate", "--pos-file", "p.txt"],
        &["bench", "--compare", "a.json"],
        &["bench", "--compare", "a.json", "b.json", "c.json"],
    ];
    for args in cases {
        let o = denno(&t, args);
        let ctx = what(args);
        assert_clap_error(&o, &ctx, &[]);
    }
}

// ===== 4. 存在しないモデル / 設定ファイル =====

#[test]
fn unreadable_paths_fail_without_panic() {
    let t = TempDir::new("paths");
    let missing = t.missing("no-such-file-3979");
    let missing_s = missing.to_string_lossy().to_string();
    let missing_toml = t.missing("no-such-3979.toml");
    let missing_toml_s = missing_toml.to_string_lossy().to_string();

    let cases: Vec<(Vec<&str>, i32, &str)> = vec![
        (vec!["inspect", &missing_s], 1, &missing_s),
        (
            vec!["tokenize", "--dir", &missing_s, "--text", "a"],
            TOKENIZE_INPUT_ERROR,
            &missing_s,
        ),
        (
            vec!["serve-flash", "--config", &missing_toml_s, "--print-config"],
            1,
            "--config",
        ),
        (vec!["generate", "repo/x", "--prompt", "p"], 1, "not cached"),
        (vec!["serve", "repo/x"], 1, "not cached"),
        (vec!["info", "repo/x"], 1, "not cached"),
    ];
    for (args, code, needle) in cases {
        let o = denno(&t, &args);
        let ctx = what(&args);
        let err = assert_clean_failure(&o, &ctx);
        assert_eq!(o.status.code(), Some(code), "{ctx}: stderr=\n{err}");
        assert!(
            err.contains(needle),
            "{ctx}: stderr に {needle:?} が無い:\n{err}"
        );
    }
}

// ===== 5. 数値 / 境界フラグ =====

#[test]
fn port_boundaries_are_clean() {
    let t = TempDir::new("port");

    // 範囲外 / 非数値は clap が 2 で拒否する。
    for args in [
        &["serve-flash", "--port", "65536", "--print-config"][..],
        &["serve-flash", "--port", "abc", "--print-config"][..],
        &["serve", "repo/x", "--port", "65536"][..],
        &["serve", "repo/x", "--port", "abc"][..],
    ] {
        let o = denno(&t, args);
        let ctx = what(args);
        assert_clap_error(&o, &ctx, &["--port"]);
    }

    // 0 は「OS 任せの一時ポート」として既存契約が受理する。ソケットを開かない
    // --print-config では 0 で終わり、serve は未キャッシュで非 0 (panic 無し)。
    let args = ["serve-flash", "--port", "0", "--print-config"];
    let o = denno(&t, &args);
    assert_ok(&o, &what(&args));

    let args = ["serve", "repo/x", "--port", "0"];
    let o = denno(&t, &args);
    let err = assert_clean_failure(&o, &what(&args));
    assert!(err.contains("not cached"), "stderr:\n{err}");
}

#[test]
fn max_ctx_boundaries_are_clean() {
    let t = TempDir::new("maxctx");
    // 0 は clap を通り、設定解決の下限 1 で終了 1。
    let args = ["serve-flash", "--max-ctx", "0", "--print-config"];
    let o = denno(&t, &args);
    let err = assert_clean_failure(&o, &what(&args));
    assert_eq!(o.status.code(), Some(1), "stderr:\n{err}");
    assert!(
        err.contains("max_ctx") && err.contains("1..=4294967295") && err.contains("--max-ctx"),
        "stderr:\n{err}"
    );

    // 非数値は clap が 2。
    let args = ["serve-flash", "--max-ctx", "abc", "--print-config"];
    let o = denno(&t, &args);
    assert_clap_error(&o, &what(&args), &["--max-ctx"]);
}

#[test]
fn temperature_boundaries_are_clean() {
    let t = TempDir::new("temperature");

    // 非有限は値として通り、task 3979 の引数エラー (終了 1) で止まる。
    for args in [
        &[
            "generate",
            "repo/x",
            "--prompt",
            "p",
            "--temperature",
            "NaN",
        ][..],
        &[
            "generate",
            "repo/x",
            "--prompt",
            "p",
            "--temperature",
            "inf",
        ][..],
        &["chat", "--temperature", "NaN"][..],
        &["chat", "--temperature", "inf"][..],
    ] {
        let o = denno(&t, args);
        let ctx = what(args);
        let err = assert_clean_failure(&o, &ctx);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
        assert!(
            err.contains("--temperature"),
            "{ctx}: stderr に --temperature が無い:\n{err}"
        );
    }

    // 負値は clap がフラグ位置のトークンとして拒否する (既存 task 2699 の契約)。
    for args in [
        &["generate", "repo/x", "--prompt", "p", "--temperature", "-1"][..],
        &["chat", "--temperature", "-1"][..],
    ] {
        let o = denno(&t, args);
        let ctx = what(args);
        assert_clap_error(&o, &ctx, &["-1"]);
    }
}

// ===== 6. 同時指定 / 前提フラグ =====

#[test]
fn conflicting_flag_combinations_fail_cleanly() {
    let t = TempDir::new("conflict");

    // clap の conflicts_with: 終了 2 で両方のフラグを名指しする。
    let cases: &[(&[&str], &str, &str)] = &[
        (
            &["tokenize", "--dir", "m.gguf", "--text", "a", "--stdin"],
            "--text",
            "--stdin",
        ),
        (
            &[
                "tokenize", "--dir", "m.gguf", "--text", "a", "--system", "s",
            ],
            "--text",
            "--system",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "m.gguf",
                "--stdin",
                "--messages-json",
                "f.json",
            ],
            "--stdin",
            "--messages-json",
        ),
    ];
    for (args, a, b) in cases {
        let o = denno(&t, args);
        let ctx = what(args);
        assert_clap_error(&o, &ctx, &["cannot be used with", a, b]);
    }

    // 実行時の前提フラグ欠落: 終了 1、panic 無し、理由を名指しする。
    let runtime: &[(&[&str], &str)] = &[
        (
            &[
                "bench",
                "--compare",
                "a.json",
                "b.json",
                "--json",
                "out.json",
            ],
            "--json is not used with --compare",
        ),
        (
            &["bench", "--fail-on-regress-pct", "5"],
            "--fail-on-regress-pct requires --compare",
        ),
        (
            &["bench", "--compare-json", "out.json"],
            "--compare-json requires --compare",
        ),
    ];
    for (args, needle) in runtime {
        let o = denno(&t, args);
        let ctx = what(args);
        let err = assert_clean_failure(&o, &ctx);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
        assert!(
            err.contains(needle),
            "{ctx}: stderr に {needle:?} が無い:\n{err}"
        );
    }
}

// ===== 7. 再現性 =====

#[test]
fn same_invalid_argv_is_deterministic() {
    let t = TempDir::new("determinism");
    let args = ["serve-flash", "--max-ctx", "0", "--print-config"];
    let a = denno(&t, &args);
    let b = denno(&t, &args);
    assert_eq!(a.status.code(), b.status.code(), "終了コードが揺れた");
    assert_eq!(stderr(&a), stderr(&b), "stderr が揺れた");
}
