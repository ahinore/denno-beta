//! task 2364: `denno version` の出力形式と `denno chat` のフラグ境界の統合テスト。
//!
//! `chat_edge_1349.rs` (REPL の挙動) と `cli_subcmd_edge_2159.rs` (サブコマンドの
//! ヘルプ・終了コード) の補完として、実バイナリ (`CARGO_BIN_EXE_denno`) を
//! ネットワークにも GPU にもモデルファイルにも触れない入力で起動する。
//!
//! 固定する契約:
//!
//! 1. `denno version` は 5 行の固定キー出力で終了コード 0。バナーは crate の
//!    バージョンと一致し、`--json` は単体で解析できる 1 オブジェクト。
//! 2. `denno chat --help` / `-h` は終了コード 0 で、chat 固有のフラグと既定値を
//!    列挙する (stdout のみ、stderr は空)。
//! 3. `--max-tokens -1` と値なしの `--model` は clap の解析段で終了コード 2。
//!    stdout は空で、stderr 1 行目が `error:`。
//! 4. `--temperature nan` は clap の f32 解析を通るが、task 3979 で送信前の
//!    引数エラー (終了コード 1、`--temperature` を名指し) になる。
//! 5. 接続先が無いときの発話は stderr に `error:` を出して REPL を続け、
//!    EOF で終了コード 0。panic も backtrace も出さない。
//!
//! 実測メモ: `--temperature nan` は clap の `f32` パーサが受け付けるため解析
//! エラーにならない (値の妥当性は main が検査する)。`--max-tokens -1` は負数
//! リテラルとしてフラグ扱いされ `unexpected argument '-1'` になる。どちらも
//! panic はしない。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー。
const CLAP_ERROR: i32 = 2;
/// panic 時の終了コード (Rust の既定)。
const PANIC: i32 = 101;

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。cwd と HOME に使い、Drop で再帰削除する。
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
            "denno2364_{}_{}_{}_{}",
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

/// 標準入力にスクリプトを流して起動する (`chat` の REPL 用)。
fn denno_with_stdin(t: &TempDir, args: &[&str], input: &str) -> Output {
    let mut child = command(t, args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn denno");
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(input.as_bytes())
        .expect("write stdin");
    child.wait_with_output().expect("wait denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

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
    for n in needles {
        assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
    }
}

// ===== 1. `denno version` の出力形式 =====

#[test]
fn version_text_output_has_fixed_five_line_format() {
    let t = TempDir::new("version_text");
    let o = denno(&t, &["version"]);
    assert_no_panic(&o, "denno version");
    assert_eq!(
        o.status.code(),
        Some(0),
        "denno version: stderr={}",
        stderr(&o)
    );
    assert!(stderr(&o).is_empty(), "denno version wrote to stderr");

    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 5, "expected 5 lines, got: {out}");
    assert_eq!(
        lines[0],
        format!("denno {}", env!("CARGO_PKG_VERSION")),
        "banner does not match the crate version: {out}"
    );
    assert!(lines[1].starts_with("build_sha: "), "got: {out}");
    assert!(
        !lines[1].trim_end().ends_with(':'),
        "build_sha is empty: {out}"
    );
    assert!(lines[2].starts_with("features: "), "got: {out}");
    assert!(lines[3].starts_with("target: "), "got: {out}");
    assert!(
        lines[4] == "profile: release" || lines[4] == "profile: debug",
        "unexpected profile line: {out}"
    );
    assert!(
        out.ends_with('\n'),
        "version output has no trailing newline"
    );
}

#[test]
fn version_json_is_one_object_that_agrees_with_text() {
    let t = TempDir::new("version_json");
    let text = denno(&t, &["version"]);
    let json_out = denno(&t, &["version", "--json"]);
    assert_no_panic(&json_out, "denno version --json");
    assert_eq!(
        json_out.status.code(),
        Some(0),
        "denno version --json: stderr={}",
        stderr(&json_out)
    );
    assert!(
        stderr(&json_out).is_empty(),
        "--json wrote to stderr: {}",
        stderr(&json_out)
    );

    let raw = stdout(&json_out);
    let v: serde_json::Value = serde_json::from_str(&raw).expect("stdout is not one JSON value");
    let obj = v.as_object().expect("top-level is not an object");
    let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
    keys.sort();
    assert_eq!(
        keys,
        vec![
            "build_sha",
            "features",
            "profile",
            "target_arch",
            "target_os",
            "version"
        ],
        "unexpected key set: {raw}"
    );
    assert_eq!(obj["version"].as_str(), Some(env!("CARGO_PKG_VERSION")));
    assert_eq!(
        obj["target_arch"].as_str(),
        Some(std::env::consts::ARCH),
        "target_arch mismatch: {raw}"
    );
    assert_eq!(
        obj["target_os"].as_str(),
        Some(std::env::consts::OS),
        "target_os mismatch: {raw}"
    );
    let profile = obj["profile"].as_str().expect("profile not a string");
    assert!(
        profile == "release" || profile == "debug",
        "profile: {profile}"
    );

    let text_out = stdout(&text);
    let banner = text_out
        .lines()
        .next()
        .and_then(|l| l.strip_prefix("denno "))
        .expect("no banner in text output");
    assert_eq!(Some(banner), obj["version"].as_str());
}

// ===== 2. `denno chat --help` =====

#[test]
fn chat_help_lists_flags_and_defaults_without_stderr() {
    let t = TempDir::new("chat_help");
    let long = denno(&t, &["chat", "--help"]);
    assert_no_panic(&long, "denno chat --help");
    assert_eq!(
        long.status.code(),
        Some(0),
        "denno chat --help: stderr={}",
        stderr(&long)
    );
    assert!(
        stderr(&long).is_empty(),
        "chat --help wrote to stderr: {}",
        stderr(&long)
    );
    let out = stdout(&long);
    assert!(
        out.contains("Usage: denno chat [OPTIONS]"),
        "no chat usage line: {out}"
    );
    for flag in [
        "--url",
        "--api",
        "--system",
        "--max-tokens",
        "--temperature",
        "--model",
        "--api-key",
        "--timeout",
        "-h, --help",
    ] {
        assert!(out.contains(flag), "chat help lacks {flag:?}: {out}");
    }
    assert!(
        out.contains("[default: 512]") && out.contains("[default: 0.7]"),
        "chat help lost the numeric defaults: {out}"
    );

    // `-h` は `--help` と同じ本文。
    let short = denno(&t, &["chat", "-h"]);
    assert_eq!(
        short.status.code(),
        Some(0),
        "-h: stderr={}",
        stderr(&short)
    );
    assert_eq!(stdout(&short), out, "`-h` and `--help` differ");
}

// ===== 3. 不正な数値引数は解析段で終了コード 2 =====

#[test]
fn chat_rejects_negative_max_tokens_at_parse_time() {
    let t = TempDir::new("neg_max_tokens");
    // clap は負数を短フラグの束として読み、先頭の `-1` / `-5` を名指しする。
    // `-1024` のような複数桁でも診断は `-1` になる (実測)。
    for value in ["-1", "-5"] {
        let o = denno(&t, &["chat", "--max-tokens", value]);
        let what = format!("denno chat --max-tokens {value}");
        assert_clap_error(&o, &what, &["unexpected argument", value]);
    }
    let multi = denno(&t, &["chat", "--max-tokens", "-1024"]);
    assert_clap_error(
        &multi,
        "denno chat --max-tokens -1024",
        &["unexpected argument", "-1"],
    );
}

#[test]
fn chat_rejects_missing_model_value_at_parse_time() {
    let t = TempDir::new("missing_model");
    let o = denno(&t, &["chat", "--model"]);
    assert_clap_error(
        &o,
        "denno chat --model",
        &["a value is required", "--model"],
    );

    // 空文字は「値なし」ではなく値として通り、解析エラーにならない (実測)。
    let empty = denno_with_stdin(&t, &["chat", "--model", ""], "");
    assert_no_panic(&empty, "denno chat --model ''");
    assert_eq!(
        empty.status.code(),
        Some(0),
        "empty --model: stderr={}",
        stderr(&empty)
    );
}

#[test]
fn chat_rejects_non_numeric_temperature_and_max_tokens() {
    let t = TempDir::new("non_numeric");
    let cases: &[(&[&str], &[&str])] = &[
        (
            &["chat", "--temperature", "abc"],
            &["invalid value", "--temperature", "invalid float literal"],
        ),
        (
            &["chat", "--max-tokens", "abc"],
            &["invalid value", "--max-tokens", "invalid digit"],
        ),
        (
            &["chat", "--max-tokens", "18446744073709551616"],
            &["invalid value", "--max-tokens", "number too large"],
        ),
    ];
    for (args, needles) in cases {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_clap_error(&o, &what, needles);
    }
}

// ===== 4. `nan` は値として通り、送信前に引数エラー =====

#[test]
fn chat_rejects_nan_temperature_before_connecting() {
    // `--temperature nan` は clap の f32 パーサが受理する (解析エラーではない)。
    // task 3979: 非有限値は REPL / HTTP に入る前に引数エラー (終了 1) で止める。
    let t = TempDir::new("nan_temp");
    let o = denno_with_stdin(&t, &["chat", "--temperature", "nan"], "");
    assert_no_panic(&o, "denno chat --temperature nan");
    assert_eq!(
        o.status.code(),
        Some(1),
        "nan temperature: stderr={}",
        stderr(&o)
    );
    assert!(
        stdout(&o).is_empty(),
        "nan temperature wrote to stdout: {}",
        stdout(&o)
    );
    let err = stderr(&o);
    assert!(
        err.contains("--temperature"),
        "nan temperature did not name the flag: {err}"
    );
    assert!(
        !err.contains("invalid value"),
        "nan was rejected by clap, expectation changed: {err}"
    );
}

// ===== 5. 接続先が無いときも panic せず REPL が続く =====

#[test]
fn chat_connection_failure_prints_diagnostic_and_exits_cleanly() {
    let t = TempDir::new("conn_fail");
    // ループバックの未使用ポート。外部ネットワークには出ない。
    let o = denno_with_stdin(
        &t,
        &["chat", "--url", "http://127.0.0.1:1", "--timeout", "1"],
        "hi\n/exit\n",
    );
    assert_no_panic(&o, "denno chat (connection refused)");
    assert_eq!(
        o.status.code(),
        Some(0),
        "connection failure: stderr={}",
        stderr(&o)
    );
    let err = stderr(&o);
    assert!(
        err.contains("error:"),
        "connection failure has no diagnostic: {err}"
    );
    assert!(
        err.contains("/v1/messages"),
        "diagnostic does not name the request path: {err}"
    );
}
