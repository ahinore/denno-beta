//! task 3019: denno-cli の全サブコマンドについて、ヘルプ / バージョン / 未知
//! サブコマンド / 未知フラグ / 必須引数欠落の終了コードと stderr の診断を実
//! バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! CPU のみ。GPU・ネットワーク・実モデルファイルには触れない。各子プロセスは
//! テスト専用の一時ディレクトリを cwd と `HOME` に据え、`DENNO_*` / `RUST_LOG`
//! / `RUST_BACKTRACE` を落とすので、ホストの状態に依存しない。
//!
//! 固定する契約:
//! 1. 全サブコマンドの `--help` / `-h` は終了コード 0、stdout に `Usage:`、
//!    stderr は空、cwd にファイルを作らない。
//! 2. `--version` / `-V` は終了コード 0 で同一のバージョン文字列を出し、
//!    `version` サブコマンドの 1 行目と一致する。`version --json` は機械可読で
//!    crate version を含む。
//! 3. 未知サブコマンド / 未知フラグは終了コード 2、stdout 空、stderr 1 行目が
//!    `error:` で始まり、問題のトークンと直し方 (Usage / help 案内) を含む。
//! 4. 必須引数の欠落は終了コード 2 で、欠けた引数名をすべて列挙する。
//!    値付きフラグの値欠落も終了コード 2 でフラグ名を名指しする。
//! 5. 実行時エラー (設定解決・モデル不在など) は終了コード 1 (tokenize の
//!    自前経路は 2/3/4) で、stdout 空、stderr に次の手が分かる語を含む。
//! 6. どの経路でも panic (終了コード 101 / `panicked at`) を起こさない。
//! 7. 同じ argv を同じ環境で 2 回実行すると終了コード / stdout / stderr が
//!    完全に一致する (決定的)。
//!
//! 実測メモ:
//! - `serve-flash` は必須 CLI 引数を持たない。引数なしは設定解決段で終了
//!   コード 1 になり、`--dir` / `DENNO_FLASH_DIR` / 設定ファイルの `dir` を
//!   案内する。`--max-ctx 0` も同じ段で終了コード 1、許容範囲を出す。
//! - `tokenize` の自前経路は stderr を `denno tokenize: ` で始める
//!   (既存の tokenize 系テストが固定している契約。ここでも同じ前置きを要求
//!    するが、`error:` 前置きは要求しない)。
//! - 引数なしの `denno` は `error:` 行を出さずヘルプ全文を stderr に出して
//!   終了コード 2 で止まる (clap の missing subcommand 経路)。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `src/main.rs` の `enum Commands` と 1 対 1 で対応する kebab-case 名。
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

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// main の `Result` 経路 (anyhow) と設定解決エラー。
const RUNTIME_ERROR: i32 = 1;
/// Rust の panic。
const PANIC: i32 = 101;

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ (Drop で再帰削除)。cwd と HOME に使う。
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
            "denno3019_{}_{}_{}_{}",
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

/// 隔離した環境で denno を起動する。stdin は閉じる (chat の REPL が
/// 入力を待たないようにする)。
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
    if args.is_empty() {
        "denno".to_string()
    } else {
        format!("denno {}", args.join(" "))
    }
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

/// cwd に `home` 以外の何も作られていないこと。
fn assert_no_stray_files(t: &TempDir, what: &str) {
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "{what}: cwd に想定外のファイルを作った"
    );
}

// ===== 1. ヘルプ =====

#[test]
fn help_exits_zero_for_every_subcommand() {
    for sub in SUBCOMMANDS {
        for flag in ["--help", "-h"] {
            let t = TempDir::new("help");
            let args = [*sub, flag];
            let o = denno(&t, &args);
            let what = what(&args);
            assert_no_panic(&o, &what);
            assert_eq!(o.status.code(), Some(0), "{what}: stderr=\n{}", stderr(&o));
            let out = stdout(&o);
            assert!(!out.trim().is_empty(), "{what}: stdout が空");
            assert!(
                out.contains("Usage:"),
                "{what}: ヘルプに Usage: が無い:\n{out}"
            );
            assert!(
                out.contains(sub),
                "{what}: ヘルプがサブコマンド名 `{sub}` を含まない"
            );
            assert_eq!(stderr(&o), "", "{what}: ヘルプが stderr に書いた");
            assert_no_stray_files(&t, &what);
        }
    }
}

#[test]
fn top_level_help_and_help_subcommand_agree() {
    let t = TempDir::new("top_help");
    let via_flag = denno(&t, &["--help"]);
    let via_help = denno(&t, &["help"]);
    for (o, name) in [(&via_flag, "denno --help"), (&via_help, "denno help")] {
        assert_no_panic(o, name);
        assert_eq!(o.status.code(), Some(0), "{name}: stderr=\n{}", stderr(o));
        assert_eq!(stderr(o), "", "{name}: stderr が空でない");
        assert!(stdout(o).contains("Usage:"), "{name}: Usage: が無い");
    }
    assert_eq!(
        stdout(&via_flag),
        stdout(&via_help),
        "`denno --help` と `denno help` の本文が違う"
    );
    let out = stdout(&via_flag);
    for sub in SUBCOMMANDS {
        assert!(
            out.contains(sub),
            "`denno --help` がサブコマンド `{sub}` を列挙しない"
        );
    }
}

#[test]
fn per_subcommand_help_matches_builtin_help() {
    let t = TempDir::new("help_builtin");
    for sub in SUBCOMMANDS {
        let a = denno(&t, &["help", sub]);
        let b = denno(&t, &[sub, "--help"]);
        let what = format!("denno help {sub}");
        assert_no_panic(&a, &what);
        assert_eq!(a.status.code(), Some(0), "{what}: stderr=\n{}", stderr(&a));
        assert_eq!(
            stdout(&a),
            stdout(&b),
            "{what}: `{sub} --help` と本文が違う"
        );
    }
}

// ===== 2. バージョン =====

#[test]
fn version_contract_is_deterministic() {
    let t = TempDir::new("version");
    let long = denno(&t, &["--version"]);
    let short = denno(&t, &["-V"]);
    let sub = denno(&t, &["version"]);
    let expected = format!("denno {}", env!("CARGO_PKG_VERSION"));

    for (o, name) in [
        (&long, "denno --version"),
        (&short, "denno -V"),
        (&sub, "denno version"),
    ] {
        assert_no_panic(o, name);
        assert_eq!(o.status.code(), Some(0), "{name}: stderr=\n{}", stderr(o));
        assert_eq!(stderr(o), "", "{name}: stderr が空でない");
    }
    assert_eq!(stdout(&long).trim_end(), expected, "--version の文言");
    assert_eq!(stdout(&short).trim_end(), expected, "-V の文言");
    assert_eq!(
        stdout(&long),
        stdout(&short),
        "--version と -V の出力が違う"
    );
    let sub_first = stdout(&sub).lines().next().unwrap_or("").to_string();
    assert_eq!(
        sub_first, expected,
        "`version` の 1 行目が --version と一致しない"
    );

    // 2 回実行しても同じ (ビルド定数だけを出す)。
    let again = denno(&t, &["--version"]);
    assert_eq!(stdout(&long), stdout(&again), "--version が決定的でない");
    assert_no_stray_files(&t, "denno --version");
}

#[test]
fn version_json_is_machine_readable() {
    let t = TempDir::new("version_json");
    let o = denno(&t, &["version", "--json"]);
    assert_no_panic(&o, "denno version --json");
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr(&o));
    assert_eq!(stderr(&o), "", "version --json が stderr に書いた");
    let text = stdout(&o);
    let v: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("version --json が JSON でない: {e}: {text}"));
    assert_eq!(
        v.get("version").and_then(|x| x.as_str()),
        Some(env!("CARGO_PKG_VERSION")),
        "version フィールドが crate version と違う: {text}"
    );
    let sha = v
        .get("build_sha")
        .and_then(|x| x.as_str())
        .unwrap_or_default();
    if sha == "unknown" {
        // build.rs は `git rev-parse` が失敗したときだけ "unknown" を埋める。
        // ビルド時に git が見えなかった (= .git が無い / DENNO_BUILD_SHA 未設定)
        // 場合に限り許す。テスト木に .git があるのに "unknown" なら失敗。
        let git_ok = std::process::Command::new("git")
            .args(["rev-parse", "--short=12", "HEAD"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        let build_env = option_env!("DENNO_BUILD_SHA");
        assert!(
            !git_ok && build_env.is_none(),
            "build_sha が unknown (git={git_ok}, DENNO_BUILD_SHA={build_env:?}): {text}"
        );
    } else {
        assert!(
            !sha.is_empty() && sha.chars().all(|c| c.is_ascii_hexdigit()),
            "build_sha が 16 進文字列でない: {text}"
        );
    }
    assert!(
        v.get("target_arch").and_then(|x| x.as_str()).is_some(),
        "target_arch が無い: {text}"
    );
    assert_no_stray_files(&t, "denno version --json");
}

// ===== 3. 未知サブコマンド / 未知フラグ =====

/// clap の解析エラー共通形: 終了コード 2、stdout 空、1 行目が `error:`、
/// 問題のトークンを名指しし、直し方 (Usage / help 案内) を出す。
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
        first.len() < 240,
        "{what}: エラー 1 行目が長すぎる ({} 文字): {first}",
        first.len()
    );
    assert!(
        err.contains("Usage:") || err.contains("For more information, try '--help'"),
        "{what}: stderr に直し方が無い:\n{err}"
    );
    for n in needles {
        assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
    }
}

#[test]
fn unknown_subcommand_and_top_level_flag_exit_two() {
    let t = TempDir::new("unknown_top");
    let sub = denno(&t, &["definitely-not-a-subcommand-3019"]);
    assert_clap_error(
        &sub,
        "denno definitely-not-a-subcommand-3019",
        &[
            "unrecognized subcommand",
            "definitely-not-a-subcommand-3019",
        ],
    );
    assert_no_stray_files(&t, "denno <unknown subcommand>");

    let flag = denno(&t, &["--definitely-not-a-flag-3019"]);
    assert_clap_error(
        &flag,
        "denno --definitely-not-a-flag-3019",
        &["unexpected argument", "--definitely-not-a-flag-3019"],
    );
    assert_no_stray_files(&t, "denno <unknown top flag>");
}

#[test]
fn every_subcommand_rejects_unknown_flag_with_hint() {
    for sub in SUBCOMMANDS {
        let t = TempDir::new("unknown_flag");
        let args = [*sub, "--definitely-not-a-flag-3019"];
        let o = denno(&t, &args);
        let what = what(&args);
        assert_clap_error(
            &o,
            &what,
            &["unexpected argument", "--definitely-not-a-flag-3019"],
        );
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn no_subcommand_prints_usage_and_exits_two() {
    let t = TempDir::new("no_args");
    let o = denno(&t, &[]);
    assert_no_panic(&o, "denno");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr=\n{}", stderr(&o));
    assert_eq!(stdout(&o), "", "引数なしで stdout に書いた");
    let err = stderr(&o);
    assert!(err.contains("Usage:"), "引数なしで Usage: が無い:\n{err}");
    assert_no_stray_files(&t, "denno");
}

// ===== 4. 必須引数の欠落 =====

#[test]
fn missing_required_arguments_are_named() {
    // (argv, stderr に必ず出る引数名)
    let cases: &[(&[&str], &[&str])] = &[
        (&["pull"], &["<REPO>"]),
        (&["info"], &["<REPO>"]),
        (&["generate"], &["--prompt", "<REPO>"]),
        (&["serve"], &["<REPO>"]),
        (&["inspect"], &["<PATH>"]),
        (&["tokenize"], &["--dir"]),
        (&["abliterate"], &["--pos-file", "--neg-file"]),
    ];
    for (args, needles) in cases {
        let t = TempDir::new("missing");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(
            &o,
            &what,
            &[
                "required arguments were not provided",
                needles[0],
                needles[1 % needles.len()],
            ],
        );
        assert_no_stray_files(&t, &what);
    }

    // 片方だけ渡した場合も、欠けた方の名前を出す。
    let t = TempDir::new("missing_half");
    let o = denno(&t, &["abliterate", "--pos-file", "pos.txt"]);
    assert_clap_error(
        &o,
        "denno abliterate --pos-file pos.txt",
        &["required arguments were not provided", "--neg-file"],
    );
}

#[test]
fn missing_flag_value_is_named_and_exits_two() {
    // 値付きフラグに値が無い場合も clap が 2 で落ち、フラグ名を名指しする。
    let cases: &[(&[&str], &str)] = &[
        (&["serve-flash", "--dir"], "--dir"),
        (&["serve", "repo/x", "--name"], "--name"),
        (&["tokenize", "--dir"], "--dir"),
        (&["bench", "--json"], "--json"),
        (&["chat", "--url"], "--url"),
        (&["inspect", "--expert-cache-mib"], "--expert-cache-mib"),
        (&["doctor", "--dir"], "--dir"),
        (&["abliterate", "--pos-file"], "--pos-file"),
    ];
    for (args, flag) in cases {
        let t = TempDir::new("missing_value");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(
            &o,
            &what,
            &["a value is required", &format!("'{flag}"), flag],
        );
    }
}

// ===== 5. 実行時エラーは非 0 + 次の手 =====

#[test]
fn runtime_errors_are_actionable() {
    // (argv, 終了コード, stderr に必ず出る語)
    let cases: &[(&[&str], i32, &[&str])] = &[
        (
            &["info", "repo/x"],
            RUNTIME_ERROR,
            &["not cached", "denno pull"],
        ),
        (
            &["generate", "repo/x", "--prompt", "p"],
            RUNTIME_ERROR,
            &["not cached", "denno pull"],
        ),
        (
            &["inspect", "/nonexistent-3019.gguf"],
            RUNTIME_ERROR,
            &["/nonexistent-3019.gguf", "No such file or directory"],
        ),
        (
            &["serve-flash"],
            RUNTIME_ERROR,
            &["--dir", "DENNO_FLASH_DIR", "dir"],
        ),
        (
            &["serve-flash", "--max-ctx", "0", "--print-config"],
            RUNTIME_ERROR,
            &["max_ctx", "1..=4294967295"],
        ),
        (&["bench", "--rounds", "0"], RUNTIME_ERROR, &["--rounds"]),
        (
            &["tokenize", "--dir", "."],
            CLAP_ERROR,
            &["denno tokenize: ", "--text", "--stdin"],
        ),
        (
            &[
                "abliterate",
                "--pos-file",
                "nope.txt",
                "--neg-file",
                "nope2.txt",
                "--dry-run",
            ],
            RUNTIME_ERROR,
            &["nope.txt"],
        ),
    ];
    for (args, code, needles) in cases {
        let t = TempDir::new("runtime");
        let o = denno(&t, args);
        let what = what(args);
        assert_no_panic(&o, &what);
        assert_eq!(
            o.status.code(),
            Some(*code),
            "{what}: 終了コードが想定と違う: stderr=\n{}",
            stderr(&o)
        );
        assert_eq!(stdout(&o), "", "{what}: エラーで stdout に書いた");
        let err = stderr(&o);
        assert!(!err.trim().is_empty(), "{what}: stderr が空");
        for n in *needles {
            assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
        }
        assert_no_stray_files(&t, &what);
    }
}

// ===== 6. 決定的であること =====

#[test]
fn exit_codes_and_outputs_are_deterministic() {
    // 同じ環境で 2 回実行し、終了コード / stdout / stderr が完全一致すること。
    let cases: &[&[&str]] = &[
        &["--help"],
        &["--version"],
        &["version"],
        &["version", "--json"],
        &["pull", "--help"],
        &["pull"],
        &["pull", "--definitely-not-a-flag-3019"],
        &["definitely-not-a-subcommand-3019"],
        &["inspect"],
        &["tokenize", "--dir", "."],
        &["serve-flash"],
        &["serve-flash", "--max-ctx", "0", "--print-config"],
    ];
    for args in cases {
        let t = TempDir::new("determinism");
        let a = denno(&t, args);
        let b = denno(&t, args);
        let what = what(args);
        assert_eq!(
            a.status.code(),
            b.status.code(),
            "{what}: 終了コードが実行ごとに違う"
        );
        assert_eq!(stdout(&a), stdout(&b), "{what}: stdout が実行ごとに違う");
        assert_eq!(stderr(&a), stderr(&b), "{what}: stderr が実行ごとに違う");
    }
}

// ===== 7. src/main.rs との同期 =====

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
        if !line.starts_with(' ') && line.trim_start().starts_with('}') {
            break;
        }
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
