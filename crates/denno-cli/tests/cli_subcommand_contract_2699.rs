//! task 2699: denno-cli のサブコマンド契約 (ヘルプ / バージョン / 終了コード /
//! 不正フラグ / 環境隔離) を実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! CPU のみ。ネットワーク・GPU・外部モデルファイルには一切触れない。各子
//! プロセスはテスト専用の一時ディレクトリを cwd と `HOME` に据えるので、
//! モデルキャッシュは空のまま固定され、ホストの状態に依存しない。
//!
//! 固定する契約:
//! 1. トップレベルの `--help` / `-h` / `--version` / `-V` と、宣言済み全
//!    サブコマンドの `--help` / `-h` は終了コード 0、stdout 非空、stderr 空。
//! 2. 未知サブコマンド / 未知フラグ / 必須引数の欠落 / 不正な数値フラグは
//!    非 0 で終わり、stdout は空、stderr に直し方が分かる診断を出す。
//!    どの経路でも panic (終了コード 101 / `panicked at`) を起こさない。
//! 3. `--help` / `--version` はユーザの HOME 設定も `DENNO_*` もネットワークも
//!    読まない (HOME に壊れた設定とキャッシュを置いても出力が変わらない)。
//!
//! 実測メモ:
//! - `serve-flash --max-ctx 0` は clap ではなく設定解決段で落ちる (終了コード 1)。
//!   stderr はキー名と許容範囲 `1..=4294967295` を出す。
//! - `generate --temperature -1` は clap が `-1` をフラグ位置のトークンとして
//!   扱い、`unexpected argument '-1'` + `tip:` + `Usage:` を出して終了コード 2。
//!   負値は「不正な数値」として非 0 になり、直し方 (値を `--` の後ろに置く)
//!   まで示すので、ここではその観測済みの契約を固定する。
//! - 組み込みの `help` はサブコマンド名を取るため `denno help --help` は
//!   「未知のサブコマンド」として終了コード 2。宣言済み 13 個の
//!   `--help` 契約とは別物として扱う。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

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

/// clap の解析エラー。
const CLAP_ERROR: i32 = 2;
/// main の `Result` 経路 (anyhow) と設定解決エラー。
const RUNTIME_ERROR: i32 = 1;
/// Rust の panic。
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
            "denno2699_{}_{}_{}_{}",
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
fn command(t: &TempDir, args: &[&str]) -> Command {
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
    cmd
}

fn denno(t: &TempDir, args: &[&str]) -> Output {
    command(t, args).output().expect("spawn denno")
}

/// 追加の環境変数を明示的に載せて起動する (隔離テスト用)。
fn denno_env(t: &TempDir, args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = command(t, args);
    for (k, v) in envs {
        cmd.env(k, v);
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

/// cwd / HOME 配下の全エントリ (相対パス、ソート済み)。stray file 検査用。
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

/// `--help` の共通形: 終了コード 0、stdout 非空、stderr 空。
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
    assert_eq!(stdout(o), "", "{what}: 解析エラーで stdout に何か出た");
    let err = stderr(o);
    let first = err.lines().next().unwrap_or("");
    assert!(
        first.starts_with("error:"),
        "{what}: stderr 1 行目が `error:` で始まらない: {err}"
    );
    assert!(
        err.contains("Usage:") || err.contains("For more information"),
        "{what}: stderr に直し方 (Usage / help 案内) が無い: {err}"
    );
    for n in needles {
        assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
    }
}

/// 非 0 + stdout 空 + stderr に必要語。clap 以外の経路 (設定解決など) 用。
fn assert_nonzero_diagnostic(o: &Output, what: &str, code: Option<i32>, needles: &[&str]) {
    assert_no_panic(o, what);
    assert!(
        !o.status.success(),
        "{what}: 失敗するはずが終了コード 0 だった: stdout={}",
        stdout(o)
    );
    if let Some(expected) = code {
        assert_eq!(
            o.status.code(),
            Some(expected),
            "{what}: 終了コードが想定と違う: stderr=\n{}",
            stderr(o)
        );
    }
    assert_eq!(stdout(o), "", "{what}: エラーで stdout に何か出た");
    let err = stderr(o);
    assert!(!err.trim().is_empty(), "{what}: stderr が空");
    for n in needles {
        assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
    }
}

// ===== 1. ヘルプとバージョンは 0 / stdout 非空 / stderr 空 =====

#[test]
fn top_level_help_and_version_exit_zero_with_clean_stderr() {
    let t = TempDir::new("top_help");
    for args in [&["--help"][..], &["-h"][..]] {
        let what = format!("denno {}", args.join(" "));
        let o = denno(&t, args);
        assert_help_ok(&o, &what);
        let out = stdout(&o);
        for sub in SUBCOMMANDS {
            assert!(
                out.contains(sub),
                "{what}: ヘルプがサブコマンド `{sub}` を列挙しない:\n{out}"
            );
        }
    }

    let expected = format!("denno {}", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let what = format!("denno {flag}");
        let o = denno(&t, &[flag]);
        assert_no_panic(&o, &what);
        assert_eq!(o.status.code(), Some(0), "{what}: stderr={}", stderr(&o));
        assert!(!stdout(&o).trim().is_empty(), "{what}: stdout is empty");
        assert!(
            stderr(&o).is_empty(),
            "{what}: wrote to stderr: {}",
            stderr(&o)
        );
        assert_eq!(
            stdout(&o).trim_end(),
            expected,
            "{what}: バナーが crate version と違う"
        );
    }
}

#[test]
fn every_subcommand_help_exits_zero_with_clean_stderr() {
    for sub in SUBCOMMANDS {
        for flag in ["--help", "-h"] {
            let t = TempDir::new("sub_help");
            let o = denno(&t, &[sub, flag]);
            let what = format!("denno {sub} {flag}");
            assert_help_ok(&o, &what);
            assert!(
                stdout(&o).contains(sub),
                "{what}: usage text does not mention `{sub}`"
            );
        }
    }
}

#[test]
fn help_subcommand_matches_top_level_help_and_per_subcommand_help() {
    // `denno help` は `denno --help` と同じ本文。`denno help <sub>` は
    // `<sub> --help` と同じ本文。いずれも 0 / stderr 空。
    let t = TempDir::new("help_builtin");
    let via_help = denno(&t, &["help"]);
    let via_flag = denno(&t, &["--help"]);
    assert_help_ok(&via_help, "denno help");
    assert_eq!(
        stdout(&via_help),
        stdout(&via_flag),
        "`help` と `--help` の本文が違う"
    );

    for sub in SUBCOMMANDS {
        let a = denno(&t, &["help", sub]);
        let b = denno(&t, &[sub, "--help"]);
        let what = format!("denno help {sub}");
        assert_help_ok(&a, &what);
        assert_eq!(
            stdout(&a),
            stdout(&b),
            "{what}: `{sub} --help` と本文が違う"
        );
    }
}

// ===== 2. 未知 / 欠落 / 不正な数値は非 0 + 診断 =====

#[test]
fn unknown_subcommand_and_top_level_flag_fail() {
    let t = TempDir::new("unknown_top");
    let sub = denno(&t, &["definitely-not-a-subcommand-2699"]);
    assert_clap_error(
        &sub,
        "denno definitely-not-a-subcommand-2699",
        &[
            "unrecognized subcommand",
            "definitely-not-a-subcommand-2699",
        ],
    );

    let flag = denno(&t, &["--definitely-not-a-flag-2699"]);
    assert_clap_error(
        &flag,
        "denno --definitely-not-a-flag-2699",
        &["unexpected argument", "--definitely-not-a-flag-2699"],
    );

    // サブコマンド無しは「必須のサブコマンド欠落」。clap は使い方を stderr に出す。
    let none = denno(&t, &[]);
    assert_nonzero_diagnostic(&none, "denno (no args)", Some(CLAP_ERROR), &["Usage:"]);
}

#[test]
fn every_subcommand_rejects_unknown_flag() {
    for sub in SUBCOMMANDS {
        let t = TempDir::new("unknown_flag");
        let o = denno(&t, &[sub, "--definitely-not-a-flag-2699"]);
        let what = format!("denno {sub} --definitely-not-a-flag-2699");
        assert_clap_error(&o, &what, &["--definitely-not-a-flag-2699"]);
    }
}

#[test]
fn missing_required_arguments_fail() {
    // (args, 診断に必ず出る語)
    let cases: &[(&[&str], &[&str])] = &[
        (&["pull"], &["required arguments", "<REPO>"]),
        (&["info"], &["required arguments", "<REPO>"]),
        (&["generate"], &["required arguments", "--prompt", "<REPO>"]),
        (&["serve"], &["required arguments", "<REPO>"]),
        (&["inspect"], &["required arguments", "<PATH>"]),
        (&["tokenize"], &["required arguments", "--dir"]),
        (
            &["abliterate"],
            &["required arguments", "--pos-file", "--neg-file"],
        ),
    ];
    for (args, needles) in cases {
        let t = TempDir::new("missing");
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_clap_error(&o, &what, needles);
    }

    // 片方だけ渡した場合も欠けた方の名前を出す。
    let t = TempDir::new("missing_half");
    let o = denno(&t, &["abliterate", "--pos-file", "pos.txt"]);
    assert_clap_error(
        &o,
        "denno abliterate --pos-file pos.txt",
        &["required arguments", "--neg-file"],
    );
}

#[test]
fn invalid_numeric_flags_fail_without_panic() {
    // --port 99999 は u16 の範囲外。clap が範囲を明示して 2 で落ちる。
    let t = TempDir::new("bad_port");
    for args in [
        &["serve-flash", "--port", "99999", "--print-config"][..],
        &["serve", "repo/x", "--port", "99999"][..],
    ] {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_clap_error(&o, &what, &["--port", "99999"]);
    }

    // --max-ctx 0 は clap を通り、設定解決段で下限 1 を割って 1 で落ちる。
    let o = denno(&t, &["serve-flash", "--max-ctx", "0", "--print-config"]);
    assert_nonzero_diagnostic(
        &o,
        "denno serve-flash --max-ctx 0 --print-config",
        Some(RUNTIME_ERROR),
        &["max_ctx", "1..=4294967295", "0"],
    );

    // --temperature -1 は clap が `-1` をフラグ位置のトークンとして拒否する
    // (終了コード 2)。`tip:` と `Usage:` で直し方を示す。
    let o = denno(
        &t,
        &["generate", "repo/x", "--prompt", "p", "--temperature", "-1"],
    );
    assert_clap_error(
        &o,
        "denno generate repo/x --prompt p --temperature -1",
        &["-1", "tip:"],
    );

    // 非整数の数値フラグも clap が 2 で落とす (panic しない)。
    let o = denno(&t, &["serve-flash", "--max-ctx", "abc", "--print-config"]);
    assert_clap_error(
        &o,
        "denno serve-flash --max-ctx abc --print-config",
        &["--max-ctx", "abc", "invalid"],
    );
}

#[test]
fn error_paths_never_panic_across_the_cli_surface() {
    // 典型的な誤用を一通り踏み、終了コード 101 と panic 痕跡が無いことを固定する。
    let cases: &[&[&str]] = &[
        &["--definitely-not-a-flag-2699"],
        &["definitely-not-a-subcommand-2699"],
        &[],
        &["pull"],
        &["generate"],
        &["serve"],
        &["inspect"],
        &["tokenize"],
        &["abliterate"],
        &["serve-flash", "--port", "99999", "--print-config"],
        &["serve-flash", "--max-ctx", "0", "--print-config"],
        &["serve-flash", "--max-ctx", "abc", "--print-config"],
        &["generate", "repo/x", "--prompt", "p", "--temperature", "-1"],
        &["generate", "repo/x", "--prompt", "p", "--max-tokens", "-1"],
        &["bench", "--rounds", "-1"],
        &["chat", "--timeout", "-1"],
    ];
    let t = TempDir::new("no_panic");
    for args in cases {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_no_panic(&o, &what);
        assert!(
            !o.status.success(),
            "{what}: 誤用が終了コード 0 で通った: stdout={}",
            stdout(&o)
        );
    }
}

// ===== 3. 環境隔離: HOME 設定 / DENNO_* / ネットワークを読まない =====

/// `--help` / `--version` を汚染された HOME と環境変数の下で実行する。
#[test]
fn help_and_version_ignore_home_config_and_denno_env() {
    let t = TempDir::new("isolation");
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create home");

    // 読まれたら壊れる設定とキャッシュを HOME に置く。
    let cfg_dir = home.join(".config").join("denno");
    std::fs::create_dir_all(&cfg_dir).expect("create config dir");
    std::fs::write(
        cfg_dir.join("config.toml"),
        "this is not = = valid toml [[[\n",
    )
    .expect("write poison config");
    let model = home
        .join(".cache")
        .join("denno")
        .join("hub")
        .join("models--poison--poison");
    std::fs::create_dir_all(&model).expect("create poison cache");
    std::fs::write(model.join("config.json"), "{ not json").expect("write poison json");

    let poison: &[(&str, &str)] = &[
        ("DENNO_FLASH_DIR", "/definitely/not/a/real/dir-2699"),
        ("DENNO_FLASH_MAX_CTX", "not-a-number"),
        ("DENNO_FLASH_MAX_TOKENS", "-5"),
        ("DENNO_PORT", "not-a-port"),
        ("DENNO_KV_SLOTS", "999"),
        ("DENNO_API_KEYS", "leak-me-2699"),
        ("DENNO_AUTO_CONFIG", "auto"),
        ("DENNO_FLASH_STRICT_ENV", "1"),
        ("DENNO_MTP_PATH", "/definitely/not/a/mtp-2699"),
        ("DENNO_STEER_RECIPE", "/definitely/not/a/recipe-2699"),
        ("DENNO_CORS_ORIGIN", "*"),
        ("DENNO_MAX_BODY_MB", "not-a-number"),
        ("DENNO_PREFIX_CACHE_MAX_TOKENS", "not-a-number"),
        ("DENNO_REQUEST_TIMEOUT_SECS", "not-a-number"),
        ("DENNO_MAX_QUEUE_DEPTH", "not-a-number"),
        ("HTTPS_PROXY", "http://127.0.0.1:1"),
        ("HTTP_PROXY", "http://127.0.0.1:1"),
        ("https_proxy", "http://127.0.0.1:1"),
        ("http_proxy", "http://127.0.0.1:1"),
    ];

    let home_before = snapshot(&home);
    let cwd_before = snapshot(t.as_path());

    for args in [
        &["--help"][..],
        &["-h"][..],
        &["--version"][..],
        &["-V"][..],
    ] {
        let what = format!("denno {} (poisoned env)", args.join(" "));
        let o = denno_env(&t, args, poison);
        assert_no_panic(&o, &what);
        assert_eq!(o.status.code(), Some(0), "{what}: stderr={}", stderr(&o));
        assert!(!stdout(&o).trim().is_empty(), "{what}: stdout is empty");
        assert!(
            stderr(&o).is_empty(),
            "{what}: wrote to stderr: {}",
            stderr(&o)
        );
    }

    for sub in SUBCOMMANDS {
        let what = format!("denno {sub} --help (poisoned env)");
        let o = denno_env(&t, &[sub, "--help"], poison);
        assert_help_ok(&o, &what);
    }

    assert_eq!(
        snapshot(&home),
        home_before,
        "help/version が HOME を書き換えた"
    );
    assert_eq!(
        snapshot(t.as_path()),
        cwd_before,
        "help/version が cwd にファイルを作った"
    );
}

/// 対照実験: 同じ隔離下で `serve-flash --print-config` は `DENNO_FLASH_DIR` を
/// 実際に読む。ヘルプが env を無視するのは「env が届いていないから」ではない。
#[test]
fn print_config_does_read_denno_env_control() {
    let t = TempDir::new("control");
    let dir = format!("/tmp/denno2699_control_{}", std::process::id());
    let o = denno_env(
        &t,
        &["serve-flash", "--print-config"],
        &[("DENNO_FLASH_DIR", &dir), ("DENNO_FLASH_MAX_CTX", "2048")],
    );
    assert_no_panic(&o, "denno serve-flash --print-config (control)");
    assert_eq!(o.status.code(), Some(0), "control: stderr=\n{}", stderr(&o));
    let out = stdout(&o);
    assert!(
        out.contains(&dir),
        "control: DENNO_FLASH_DIR が解決結果に出ない:\n{out}"
    );
    assert!(
        out.contains("source: env DENNO_FLASH_DIR"),
        "control: env 由来と表示されない:\n{out}"
    );
    assert!(
        out.contains("max_ctx = 2048"),
        "control: DENNO_FLASH_MAX_CTX が効いていない:\n{out}"
    );
}

/// ネットワークを使わないことの間接確認: 到達不能プロキシを向けても
/// `--help` / `--version` は即座に 0 で終わる (接続待ちで固まらない)。
#[test]
fn help_and_version_do_not_wait_on_network() {
    let t = TempDir::new("network");
    let proxy = "http://127.0.0.1:1";
    let envs: &[(&str, &str)] = &[
        ("HTTPS_PROXY", proxy),
        ("HTTP_PROXY", proxy),
        ("https_proxy", proxy),
        ("http_proxy", proxy),
        ("ALL_PROXY", proxy),
    ];
    for args in [&["--help"][..], &["--version"][..]] {
        let what = format!("denno {} (unreachable proxy)", args.join(" "));
        let started = Instant::now();
        let o = denno_env(&t, args, envs);
        let elapsed = started.elapsed();
        assert_no_panic(&o, &what);
        assert_eq!(o.status.code(), Some(0), "{what}: stderr={}", stderr(&o));
        assert!(
            elapsed < Duration::from_secs(10),
            "{what}: {elapsed:?} かかった (ネットワーク待ちの疑い)"
        );
    }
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
        // variant は 4 スペース字下げ。フィールド (8 スペース) は無視する。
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
