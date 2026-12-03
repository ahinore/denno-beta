//! task 4079: denno-cli の引数解析・フラグ競合・env 優先順位・終了コード契約。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を隔離環境で起動して固定する:
//!
//! 1. `--help` / `--version` は終了 0・非空 stdout・stderr 空 (panic 無し)。
//! 2. 未知フラグ / 未知サブコマンド / 必須値・必須引数の欠落は clap の終了 2 で
//!    `error:` から始まる stderr を出し、panic (101 / `panicked at`) しない。
//! 3. 数値・範囲の不正値 (負のポート、65535 超、`--max-ctx 0`、`--max-tokens 0`、
//!    `--max-body-mb 0`、NaN / Inf のサンプリング値、負の repetition penalty、
//!    範囲外の no-repeat n-gram) は非 0 で止まり、そのフラグ名を stderr に出す。
//! 4. `serve-flash` の解決順は CLI > `DENNO_*` > 設定ファイル > 既定値。
//!    `--print-config` の `# source:` 注記で出所を確認する。
//! 5. 不在モデル / 読めない・不正な設定ファイルは非 0 で止まり、panic しない。
//! 6. サブコマンドの振り分けと排他フラグ (`tokenize --text` vs `--stdin`、
//!    `bench --compare` の前提・排他) は非 0 で止まる。
//!
//! CPU のみ。GPU・ネットワーク・実モデル・待ち受けソケットは使わない。
//! 各子プロセスはテスト専用の一時ディレクトリを cwd / HOME に据え、env を
//! すべて落としてから必要な `DENNO_*` だけを渡す。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// tokenize の入力エラー (GGUF / 標準入力)。
const TOKENIZE_INPUT_ERROR: i32 = 3;
/// Rust の panic。
const PANIC: i32 = 101;

/// `Commands` に登録されている全サブコマンド (clap の kebab-case 名)。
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

/// 未キャッシュのモデル repo (実ファイルを読ませないための停止点)。
const UNCACHED: &str = "task4079/not-cached";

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
            "denno4079_{}_{}_{}_{}",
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

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write temp file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// 隔離環境で denno を起動する。stdin は閉じる (chat の REPL を待たせない)。
fn denno(t: &TempDir, args: &[&str], envs: &[(&str, &str)]) -> Output {
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.current_dir(t.path());
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    for (k, v) in envs {
        cmd.env(k, v);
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

/// 成功の共通契約: 終了 0、panic 無し、stderr 空。
fn assert_ok_silent_stderr(o: &Output, ctx: &str) -> String {
    assert_no_panic(o, ctx);
    assert!(
        o.status.success(),
        "{ctx}: 終了コード {:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        stdout(o),
        stderr(o)
    );
    assert_eq!(stderr(o), "", "{ctx}: 成功なのに stderr が出た");
    stdout(o)
}

/// 失敗の共通契約: 非 0、panic 無し、非空 stderr、ANSI エスケープ無し。
/// 戻り値は stderr。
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

/// clap の解析エラー共通形: 終了 2、stdout 空、1 行目が `error:`、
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

/// 実行時エラー (anyhow) の共通形: 非 0、panic 無し、`Error:` 行がある。
fn assert_runtime_error(o: &Output, ctx: &str, needles: &[&str]) -> String {
    let err = assert_clean_failure(o, ctx);
    assert!(
        err.contains("Error:"),
        "{ctx}: stderr に `Error:` が無い:\n{err}"
    );
    for n in needles {
        assert!(err.contains(n), "{ctx}: stderr に {n:?} が無い:\n{err}");
    }
    err
}

// ---------------------------------------------------------------------------
// 1. --help / --version
// ---------------------------------------------------------------------------

#[test]
fn help_and_version_exit_zero_with_nonempty_stdout() {
    let t = TempDir::new("helpver");
    for args in [&["--help"][..], &["--version"][..]] {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        let out = assert_ok_silent_stderr(&o, &ctx);
        assert!(!out.trim().is_empty(), "{ctx}: stdout が空");
    }

    // `--help` は全サブコマンドを列挙する (振り分けの一覧が欠けない)。
    let out = assert_ok_silent_stderr(&denno(&t, &["--help"], &[]), "denno --help");
    for sub in SUBCOMMANDS {
        assert!(out.contains(sub), "`--help` に `{sub}` が無い:\n{out}");
    }

    // 各サブコマンドの `--help` も終了 0・非空 stdout。
    for sub in SUBCOMMANDS {
        let args = [*sub, "--help"];
        let ctx = what(&args);
        let out = assert_ok_silent_stderr(&denno(&t, &args, &[]), &ctx);
        assert!(!out.trim().is_empty(), "{ctx}: stdout が空");
    }

    // `version --json` は機械可読で、成功時 stderr は空。
    let out = assert_ok_silent_stderr(
        &denno(&t, &["version", "--json"], &[]),
        "denno version --json",
    );
    let v: serde_json::Value = serde_json::from_str(&out).expect("version --json が JSON でない");
    assert!(v.get("version").and_then(|v| v.as_str()).is_some());
    assert!(v.get("build_sha").and_then(|v| v.as_str()).is_some());
}

// ---------------------------------------------------------------------------
// 2. 未知フラグ / 未知サブコマンド / 必須値の欠落
// ---------------------------------------------------------------------------

#[test]
fn unknown_flag_and_subcommand_are_clap_errors() {
    let t = TempDir::new("unknown");
    let cases: &[(&[&str], &[&str])] = &[
        (&["--bogus"], &["--bogus"]),
        (&["bogussub"], &["bogussub"]),
        (&["serve-flash", "--nope", "1"], &["--nope"]),
        (&["serve", UNCACHED, "--nope"], &["--nope"]),
        (
            &["generate", UNCACHED, "--prompt", "p", "--threads", "2"],
            &["--threads"],
        ),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args, &[]);
        assert_clap_error(&o, &what(args), needles);
    }
}

#[test]
fn missing_required_value_or_argument_is_clap_error() {
    let t = TempDir::new("missing");
    let cases: &[(&[&str], &[&str])] = &[
        (&["serve", UNCACHED, "--port"], &["--port"]),
        (&["serve-flash", "--config"], &["--config"]),
        (&["generate", UNCACHED, "--prompt"], &["--prompt"]),
        (&["info"], &["<REPO>"]),
        (&["tokenize", "--dir"], &["--dir"]),
        (&["inspect"], &["<PATH>"]),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args, &[]);
        assert_clap_error(&o, &what(args), needles);
    }
}

// ---------------------------------------------------------------------------
// 3. 数値・範囲の不正値
// ---------------------------------------------------------------------------

#[test]
fn invalid_port_values_are_rejected() {
    let t = TempDir::new("port");
    for value in ["-1", "70000", "abc", "65536"] {
        for sub in ["serve", "serve-flash"] {
            let args = [sub, "--port", value];
            let o = denno(&t, &args, &[]);
            assert_clap_error(&o, &what(&args), &["--port", value]);
        }
    }
    // 65535 と 0 は clap を通る (0 は OS 任せの一時ポート。既存契約を壊さない)。
    // serve は未キャッシュで止まる = フラグ解析は通っている。
    for value in ["0", "65535"] {
        let args = ["serve", UNCACHED, "--port", value];
        let err = assert_runtime_error(&denno(&t, &args, &[]), &what(&args), &["not cached"]);
        assert!(
            !err.contains("invalid value"),
            "有効なポートが clap に拒否された:\n{err}"
        );
    }
}

#[test]
fn invalid_limits_and_context_are_rejected() {
    let t = TempDir::new("limits");
    // clap の range で弾く (終了 2)。
    let cases: &[(&[&str], &[&str])] = &[
        (
            &["serve", UNCACHED, "--max-body-mb", "0"],
            &["--max-body-mb"],
        ),
        (
            &["serve", UNCACHED, "--max-request-items", "0"],
            &["--max-request-items"],
        ),
        (&["serve-flash", "--max-ctx", "-1"], &["--max-ctx"]),
        (&["serve-flash", "--max-ctx", "abc"], &["--max-ctx"]),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args, &[]);
        assert_clap_error(&o, &what(args), needles);
    }

    // 設定解決で弾く (終了 1、フラグ名と範囲を出す)。
    let cases: &[(&[&str], &[&str])] = &[
        (
            &["serve-flash", "--max-ctx", "0", "--print-config"],
            &["--max-ctx", "max_ctx", "1..=4294967295"],
        ),
        (
            &["serve-flash", "--max-tokens", "0", "--print-config"],
            &["--max-tokens", "max_tokens", "1..=4294967295"],
        ),
        (
            &["serve-flash", "--kv-slots", "999", "--print-config"],
            &["--kv-slots", "kv_slots", "0..=8"],
        ),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{}", stderr(&o));
        assert_runtime_error(&o, &ctx, needles);
    }
}

#[test]
fn invalid_sampling_params_are_rejected() {
    let t = TempDir::new("sampling");

    // temperature: 非有限は値として通り、引数エラー (終了 1) で止まる。
    // `-inf` は clap がフラグと誤認するので `--temperature=-inf` の形で渡す
    // (どちらも値の検証に到達すれば同じ引数エラーになる)。
    for sub in ["generate", "chat"] {
        for token in ["NaN", "inf", "--temperature=-inf"] {
            let args = if sub == "generate" {
                if token.starts_with("--") {
                    vec!["generate", UNCACHED, "--prompt", "p", token]
                } else {
                    vec![
                        "generate",
                        UNCACHED,
                        "--prompt",
                        "p",
                        "--temperature",
                        token,
                    ]
                }
            } else if token.starts_with("--") {
                vec!["chat", token]
            } else {
                vec!["chat", "--temperature", token]
            };
            let o = denno(&t, &args, &[]);
            let ctx = what(&args);
            let err = assert_runtime_error(&o, &ctx, &["--temperature"]);
            assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
        }
    }

    // repetition penalty: 非有限 / 0 / 負値は生成を始める前に止まる
    // (task 4079 で generate 側の検証を追加。以前は NaN/Inf が engine まで届いた)。
    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "generate",
                UNCACHED,
                "--prompt",
                "p",
                "--repetition-penalty",
                "NaN",
            ],
            "NaN",
        ),
        (
            &[
                "generate",
                UNCACHED,
                "--prompt",
                "p",
                "--repetition-penalty",
                "inf",
            ],
            "inf",
        ),
        (
            &[
                "generate",
                UNCACHED,
                "--prompt",
                "p",
                "--repetition-penalty",
                "0",
            ],
            "0",
        ),
        (
            &[
                "generate",
                UNCACHED,
                "--prompt",
                "p",
                "--repetition-penalty=-1",
            ],
            "-1",
        ),
    ];
    for (args, value) in cases {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        let err = assert_runtime_error(&o, &ctx, &["--repetition-penalty", value]);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
    }

    // serve の repetition penalty も同じ規則 (既存契約の回帰確認)。
    for value in ["NaN", "0"] {
        let args = ["serve", UNCACHED, "--repetition-penalty", value];
        let o = denno(&t, &args, &[]);
        let ctx = what(&args);
        assert_runtime_error(&o, &ctx, &["--repetition-penalty"]);
    }

    // frequency / presence penalty の非有限も止まる (負値は OpenAI 互換で有効)。
    for flag in ["--frequency-penalty", "--presence-penalty"] {
        let args = ["generate", UNCACHED, "--prompt", "p", flag, "NaN"];
        let o = denno(&t, &args, &[]);
        let ctx = what(&args);
        assert_runtime_error(&o, &ctx, &[flag]);
    }

    // no-repeat n-gram は 2..=1024。
    for (value, needle) in [("1", "2 以上"), ("0", "2 以上"), ("1025", "1024 以下")] {
        let args = [
            "generate",
            UNCACHED,
            "--prompt",
            "p",
            "--no-repeat-ngram-size",
            value,
        ];
        let o = denno(&t, &args, &[]);
        let ctx = what(&args);
        assert_runtime_error(&o, &ctx, &["--no-repeat-ngram-size", needle]);
    }

    // bench の生成・反復数は 1 以上。
    for (flag, value) in [("--tg", "0"), ("--rounds", "0")] {
        let args = [
            "bench",
            flag,
            value,
            "--url",
            "http://127.0.0.1:1",
            "--timeout",
            "1",
        ];
        let o = denno(&t, &args, &[]);
        let ctx = what(&args);
        assert_runtime_error(&o, &ctx, &[flag]);
    }

    // 退行閾値の非有限は比較を黙って無効化するので拒否する。
    let args = [
        "bench",
        "--compare",
        "a.json",
        "b.json",
        "--fail-on-regress-pct",
        "NaN",
    ];
    let o = denno(&t, &args, &[]);
    let ctx = what(&args);
    assert_runtime_error(&o, &ctx, &["--fail-on-regress-pct", "finite"]);
}

// ---------------------------------------------------------------------------
// 4. CLI > env > 設定ファイル > 既定値
// ---------------------------------------------------------------------------

/// `--print-config` の 1 行から値と出所を取り出す。
fn resolved_line(out: &str, key: &str) -> String {
    out.lines()
        .find(|l| l.starts_with(&format!("{key} =")))
        .unwrap_or_else(|| panic!("`{key}` の行が無い:\n{out}"))
        .to_string()
}

#[test]
fn env_overrides_default_and_cli_overrides_env() {
    let t = TempDir::new("precedence");
    let base = ["serve-flash", "--print-config"];

    // 既定値。
    let out = assert_ok_silent_stderr(&denno(&t, &base, &[]), "no env");
    let port = resolved_line(&out, "port");
    assert!(port.contains("8098"), "既定ポートでない: {port}");
    assert!(port.contains("source: default"), "既定の出所でない: {port}");

    // env が既定を上書きする。
    let out = assert_ok_silent_stderr(
        &denno(&t, &base, &[("DENNO_FLASH_PORT", "9002")]),
        "env port",
    );
    let port = resolved_line(&out, "port");
    assert!(port.contains("9002"), "env のポートが効いていない: {port}");
    assert!(
        port.contains("source: env DENNO_FLASH_PORT"),
        "env の出所でない: {port}"
    );

    // CLI が env を上書きする。この組み合わせは「env は使われない」という
    // 診断の警告が stderr に出るので、終了 0 と解決値・警告の両方を見る。
    let args = ["serve-flash", "--port", "7000", "--print-config"];
    let o = denno(&t, &args, &[("DENNO_FLASH_PORT", "9002")]);
    assert!(o.status.success(), "cli port: {}", stderr(&o));
    let port = resolved_line(&stdout(&o), "port");
    assert!(port.contains("7000"), "CLI のポートが勝っていない: {port}");
    assert!(port.contains("source: cli"), "CLI の出所でない: {port}");
    assert!(
        stderr(&o).contains("DENNO_FLASH_PORT"),
        "上書きの警告が無い: {}",
        stderr(&o)
    );

    // max_ctx も同じ順序 (max_tokens 既定 512 を超える値にして余計な警告を避ける)。
    let out = assert_ok_silent_stderr(
        &denno(&t, &base, &[("DENNO_FLASH_MAX_CTX", "8192")]),
        "env max_ctx",
    );
    let line = resolved_line(&out, "max_ctx");
    assert!(
        line.contains("8192"),
        "env の max_ctx が効いていない: {line}"
    );
    let args = ["serve-flash", "--max-ctx", "16384", "--print-config"];
    let o = denno(&t, &args, &[("DENNO_FLASH_MAX_CTX", "8192")]);
    assert!(o.status.success(), "cli max_ctx: {}", stderr(&o));
    let line = resolved_line(&stdout(&o), "max_ctx");
    assert!(
        line.contains("16384"),
        "CLI の max_ctx が勝っていない: {line}"
    );
    assert!(line.contains("source: cli"), "CLI の出所でない: {line}");

    // 設定ファイルが既定を上書きし、env が設定ファイルを上書きする。
    let cfg = t.write("base.toml", "port = 8100\nmax_ctx = 2048\n");
    let args = [
        "serve-flash",
        "--config",
        cfg.to_str().unwrap(),
        "--print-config",
    ];
    let out = assert_ok_silent_stderr(&denno(&t, &args, &[]), "config port");
    let port = resolved_line(&out, "port");
    assert!(
        port.contains("8100"),
        "設定ファイルのポートが効いていない: {port}"
    );
    assert!(port.contains("source: config"), "設定の出所でない: {port}");

    // env が設定ファイルに勝つ。この組み合わせは診断の警告 (出所の食い違い) が
    // stderr に出るので、終了 0 と解決値だけを見る。
    let o = denno(&t, &args, &[("DENNO_FLASH_PORT", "9002")]);
    assert!(o.status.success(), "env over config: {}", stderr(&o));
    let out = stdout(&o);
    let port = resolved_line(&out, "port");
    assert!(port.contains("9002"), "env が設定ファイルに負けた: {port}");
}

#[test]
fn invalid_or_empty_env_values_are_clean() {
    let t = TempDir::new("bad-env");
    let base = ["serve-flash", "--print-config"];

    // 不正な env は env 名を名指しして終了 1。
    for (k, v, needle) in [
        ("DENNO_FLASH_PORT", "http", "DENNO_FLASH_PORT"),
        ("DENNO_FLASH_PORT", "70000", "DENNO_FLASH_PORT"),
        ("DENNO_FLASH_MAX_CTX", "0", "DENNO_FLASH_MAX_CTX"),
        ("DENNO_FLASH_MAX_CTX", "abc", "DENNO_FLASH_MAX_CTX"),
        ("DENNO_FLASH_MAX_TOKENS", "0", "DENNO_FLASH_MAX_TOKENS"),
    ] {
        let o = denno(&t, &base, &[(k, v)]);
        let ctx = format!("{k}={v}");
        let err = assert_runtime_error(&o, &ctx, &[needle]);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
    }

    // 空値は「未設定」として既定に戻る (終了 0、stderr に警告)。
    let out = denno(&t, &base, &[("DENNO_FLASH_PORT", "")]);
    assert!(out.status.success(), "空 env で失敗: {}", stderr(&out));
    let port = resolved_line(&stdout(&out), "port");
    assert!(port.contains("8098"), "空 env が既定に戻っていない: {port}");
    assert!(stderr(&out).contains("DENNO_FLASH_PORT"), "警告が無い");

    // 未知の DENNO_* は警告だけで起動は継続。
    let o = denno(&t, &base, &[("DENNO_FLASH_BOGUS", "1")]);
    assert!(o.status.success(), "未知 env で失敗: {}", stderr(&o));
    assert!(stderr(&o).contains("DENNO_FLASH_BOGUS"), "警告が無い");
}

// ---------------------------------------------------------------------------
// 5. 不在モデル / 読めない・不正な設定ファイル
// ---------------------------------------------------------------------------

#[test]
fn missing_model_and_bad_config_are_clean_errors() {
    let t = TempDir::new("paths");

    // 不在モデル。
    for args in [
        &["info", UNCACHED][..],
        &["serve", UNCACHED][..],
        &["generate", UNCACHED, "--prompt", "p"][..],
    ] {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        let err = assert_runtime_error(&o, &ctx, &["not cached"]);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
    }

    // 不在の設定ファイル。
    let missing = t.path().join("no-such.toml");
    let args = [
        "serve-flash",
        "--config",
        missing.to_str().unwrap(),
        "--print-config",
    ];
    let o = denno(&t, &args, &[]);
    assert_runtime_error(&o, &what(&args), &["--config", "no-such.toml"]);

    // 設定ファイルの代わりにディレクトリ。
    let args = [
        "serve-flash",
        "--config",
        t.path().to_str().unwrap(),
        "--print-config",
    ];
    let o = denno(&t, &args, &[]);
    assert_runtime_error(&o, &what(&args), &["--config"]);

    // 構文不正 / 範囲外 / 未知キーの TOML。
    for (body, needle) in [
        ("port = \n", "値が無い"),
        ("port = 99999\n", "port"),
        ("unknown_key = 1\n", "unknown_key"),
    ] {
        let cfg = t.write("bad.toml", body);
        let args = [
            "serve-flash",
            "--config",
            cfg.to_str().unwrap(),
            "--print-config",
        ];
        let o = denno(&t, &args, &[]);
        let ctx = what(&args);
        let err = assert_runtime_error(&o, &ctx, &[needle]);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
    }

    // 不在の GGUF / ディレクトリ。tokenize は専用の終了コード 3。
    let missing_gguf = t.path().join("no-such.gguf");
    let args = ["inspect", missing_gguf.to_str().unwrap()];
    assert_runtime_error(&denno(&t, &args, &[]), &what(&args), &["stat"]);

    let args = [
        "tokenize",
        "--dir",
        missing_gguf.to_str().unwrap(),
        "--text",
        "hi",
    ];
    let o = denno(&t, &args, &[]);
    let ctx = what(&args);
    assert_no_panic(&o, &ctx);
    assert_eq!(
        o.status.code(),
        Some(TOKENIZE_INPUT_ERROR),
        "{ctx}: stderr=\n{}",
        stderr(&o)
    );
    assert!(!stderr(&o).trim().is_empty(), "{ctx}: stderr が空");
}

// ---------------------------------------------------------------------------
// 6. サブコマンド振り分け / 排他フラグ / 前提フラグ
// ---------------------------------------------------------------------------

#[test]
fn mutually_exclusive_flags_are_rejected() {
    let t = TempDir::new("conflict");
    let cases: &[(&[&str], &[&str])] = &[
        (
            &["tokenize", "--dir", "/tmp", "--text", "a", "--stdin"],
            &["--text", "--stdin"],
        ),
        (
            &["tokenize", "--dir", "/tmp", "--text", "a", "--system", "s"],
            &["--text", "--system"],
        ),
        (
            &[
                "tokenize",
                "--dir",
                "/tmp",
                "--system",
                "s",
                "--messages-json",
                "m.json",
            ],
            &["--system", "--messages-json"],
        ),
        (
            &["bench", "--compare", "only-one.json"],
            &["--compare", "2 values"],
        ),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args, &[]);
        assert_clap_error(&o, &what(args), needles);
    }
}

#[test]
fn dependent_flags_are_rejected_without_their_prerequisite() {
    let t = TempDir::new("dependent");
    let cases: &[(&[&str], &[&str])] = &[
        (
            &["bench", "--compare-json", "out.json"],
            &["--compare-json", "--compare"],
        ),
        (
            &["bench", "--fail-on-regress-pct", "5"],
            &["--fail-on-regress-pct", "--compare"],
        ),
        (
            &[
                "bench",
                "--compare",
                "a.json",
                "b.json",
                "--json",
                "out.json",
            ],
            &["--json", "--compare"],
        ),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        let err = assert_runtime_error(&o, &ctx, needles);
        assert_eq!(o.status.code(), Some(1), "{ctx}: stderr=\n{err}");
    }
}

#[test]
fn subcommand_dispatch_and_print_config_do_not_start_server() {
    let t = TempDir::new("dispatch");

    // serve-flash は --dir 未指定なら「dir が決まらない」で終了 1。
    let o = denno(&t, &["serve-flash"], &[]);
    let err = assert_runtime_error(&o, &"denno serve-flash", &["dir"]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{err}");

    // --print-config はソケットを開かずに解決結果だけ出して 0。
    let args = [
        "serve-flash",
        "--dir",
        t.path().to_str().unwrap(),
        "--print-config",
    ];
    let out = assert_ok_silent_stderr(&denno(&t, &args, &[]), &what(&args));
    assert!(
        out.starts_with("# denno serve-flash resolved config"),
        "print-config の見出しが無い:\n{out}"
    );
    for key in ["dir", "host", "port", "max_ctx", "name", "max_tokens"] {
        assert!(
            out.lines().any(|l| l.starts_with(&format!("{key} ="))),
            "`{key}` が解決結果に無い:\n{out}"
        );
    }

    // --strict-env は警告 1 件でも起動を中止する (終了 1)。
    let o = denno(
        &t,
        &["serve-flash", "--strict-env"],
        &[("DENNO_FLASH_BOGUS", "1")],
    );
    let err = assert_runtime_error(&o, &"denno serve-flash --strict-env", &["--strict-env"]);
    assert_eq!(o.status.code(), Some(1), "stderr:\n{err}");

    // 空の --name は解決器が拒否する (空のモデル ID で起動しない)。
    let args = ["serve-flash", "--name", "", "--print-config"];
    let o = denno(&t, &args, &[]);
    assert_runtime_error(&o, &what(&args), &["--name"]);

    // 不正な --vram-budget も解決器が拒否する。
    for value in ["0", "abc"] {
        let args = ["serve-flash", "--vram-budget", value, "--print-config"];
        let o = denno(&t, &args, &[]);
        assert_runtime_error(&o, &what(&args), &["--vram-budget"]);
    }
}
