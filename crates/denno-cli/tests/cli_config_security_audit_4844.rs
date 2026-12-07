//! task 4844: denno-cli の引数解析 / 設定の優先順 / パス安全 / 秘密の伏せ字を
//! 実バイナリ (`CARGO_BIN_EXE_denno`) で監査する CPU-only の統合テスト。
//!
//! 対象 (task 4844 の 4 項目):
//! 1. 壊れた CLI 引数: 重複フラグ / 値の欠落 / 整数の桁あふれ / NaN・inf /
//!    未知フラグ / 非 UTF-8 の argv。すべて panic せず、clap は終了 2、
//!    値の検査は終了 1 でフラグ名を出す。
//! 2. 優先順: CLI フラグ > env > 設定ファイル > 既定値。空 env は未設定、
//!    不正な env は単独なら終了 1、CLI が上書きするなら [error] を出して続行。
//! 3. 秘密: `DENNO_API_KEY` / `DENNO_HF_TOKEN` / `DENNO_AUTH_HEADER` /
//!    `DENNO_FLASH_API_KEY` と設定ファイルの秘密名キーの値を、`--print-config`
//!    と `doctor` (text / json) の出力に出さない。名前だけは出す。
//! 4. パス: 存在しない / ディレクトリ / 空 / 長すぎるパス、設定ファイル中の
//!    NUL バイト (U+0000) を panic せず行番号付きで拒否する。NUL は生のまま
//!    stdout / stderr に現れない (task 4844 の修正点)。
//!
//! サーバーは起動しない (`--print-config` / `doctor` / 引数エラーだけ)。
//! 各子プロセスは env を clear し、専用 HOME / cwd を渡すのでホスト非依存。

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// 実行時の引数 / 設定エラー。
const RUNTIME_ERROR: i32 = 1;
/// Rust の panic。
const PANIC: i32 = 101;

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
            "denno4844_{}_{}_{}_{}",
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

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&p, bytes).expect("write file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ===== 子プロセス起動 (env を隔離) =====

fn denno(t: &TempDir, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let os_envs: Vec<(String, String)> = envs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let os_pairs: Vec<(&OsStr, &OsStr)> = os_envs
        .iter()
        .map(|(k, v)| (OsStr::new(k), OsStr::new(v)))
        .collect();
    let os_args: Vec<&OsStr> = args.iter().map(|a| OsStr::new(a)).collect();
    denno_os(t, &os_pairs, &os_args)
}

fn denno_os(t: &TempDir, envs: &[(&OsStr, &OsStr)], args: &[&OsStr]) -> Output {
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args);
    cmd.current_dir(t.path());
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    cmd.env("TMPDIR", t.path());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    // chat の REPL などが stdin を待たないように閉じる。
    cmd.stdin(Stdio::null());
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn what(args: &[&str]) -> String {
    format!("denno {}", args.join(" "))
}

fn assert_no_panic(o: &Output, ctx: &str) {
    let err = stderr(o);
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{ctx}: 子プロセスが panic した:\n{err}"
    );
    for needle in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(!err.contains(needle), "{ctx}: stderr に {needle:?}:\n{err}");
    }
}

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
    assert!(
        err.lines().next().unwrap_or("").starts_with("error:") || err.contains("Usage:"),
        "{ctx}: stderr が使い方エラーらしくない:\n{err}"
    );
    for n in needles {
        assert!(err.contains(n), "{ctx}: stderr に {n:?} が無い:\n{err}");
    }
}

fn assert_clean_failure(o: &Output, ctx: &str, code: i32, needles: &[&str]) -> String {
    assert_no_panic(o, ctx);
    assert_eq!(o.status.code(), Some(code), "{ctx}: stderr=\n{}", stderr(o));
    let err = stderr(o);
    assert!(!err.trim().is_empty(), "{ctx}: stderr が空");
    assert!(
        !err.contains('\u{1b}'),
        "{ctx}: stderr に ANSI エスケープ:\n{err:?}"
    );
    for n in needles {
        assert!(err.contains(n), "{ctx}: stderr に {n:?} が無い:\n{err}");
    }
    err
}

fn assert_ok(o: &Output, ctx: &str) -> String {
    assert_no_panic(o, ctx);
    assert!(
        o.status.success(),
        "{ctx}: 終了コード {:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        stdout(o),
        stderr(o)
    );
    stdout(o)
}

/// `--print-config` 出力から `key = value` 行を探す。
fn config_line<'a>(out: &'a str, key: &str) -> &'a str {
    out.lines()
        .find(|l| l.starts_with(&format!("{key} = ")))
        .unwrap_or_else(|| panic!("{key} の行が無い:\n{out}"))
}

// ===== 1. 壊れた CLI 引数 =====

#[test]
fn duplicate_and_missing_flags_are_usage_errors() {
    let t = TempDir::new("dups");
    t.write("a.toml", b"port = 1\n");
    t.write("b.toml", b"port = 2\n");
    let a = t.join("a.toml");
    let b = t.join("b.toml");
    let (as_, bs) = (a.to_str().unwrap(), b.to_str().unwrap());

    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "serve-flash",
                "--port",
                "7001",
                "--port",
                "7002",
                "--print-config",
            ],
            "--port",
        ),
        (
            &[
                "serve-flash",
                "--config",
                as_,
                "--config",
                bs,
                "--print-config",
            ],
            "--config",
        ),
        // 値の欠落 (末尾で値が来ない)。
        (&["serve-flash", "--max-ctx"], "--max-ctx"),
        (&["serve-flash", "--config"], "--config"),
        // サブコマンド無し / 未知フラグ。
        (&[], "Usage:"),
        (
            &["--definitely-not-a-flag-4844"],
            "--definitely-not-a-flag-4844",
        ),
    ];
    for (args, needle) in cases {
        let o = denno(&t, &[], args);
        let ctx = what(args);
        if args.is_empty() {
            // サブコマンド必須は `error:` 前置きではなく Usage 一覧。
            assert_clean_failure(&o, &ctx, CLAP_ERROR, &["Usage:"]);
            assert_eq!(stdout(&o), "", "{ctx}: stdout に何か出た");
        } else {
            assert_clap_error(&o, &ctx, &[needle]);
        }
    }

    // 重複は「最後が勝つ」ではなく明示的な使い方エラー (値が黙って変わるより安全)。
    let o = denno(
        &t,
        &[],
        &[
            "serve-flash",
            "--port",
            "7001",
            "--port",
            "7002",
            "--print-config",
        ],
    );
    assert!(
        stderr(&o).contains("multiple times"),
        "重複フラグが multiple times で拒否されない:\n{}",
        stderr(&o)
    );
}

#[test]
fn integer_overflow_and_nonfinite_floats_fail_cleanly() {
    let t = TempDir::new("overflow");
    let u64_max = "18446744073709551615";

    // u64::MAX は clap (usize) を通り、設定解決の範囲検査で終了 1。
    for (flag, key, range) in [
        ("--max-ctx", "max_ctx", "1..=4294967295"),
        ("--max-tokens", "max_tokens", "1..=4294967295"),
        ("--kv-slots", "kv_slots", "0..=8"),
    ] {
        let args = ["serve-flash", flag, u64_max, "--print-config"];
        let err = assert_clean_failure(
            &denno(&t, &[], &args),
            &what(&args),
            RUNTIME_ERROR,
            &[key, range, flag],
        );
        assert!(
            err.contains(u64_max),
            "{}: 指定値が stderr に無い:\n{err}",
            what(&args)
        );
    }

    // NaN / inf は f32 として通り、送信前の引数検査で止まる。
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
        assert_clean_failure(
            &denno(&t, &[], args),
            &what(args),
            RUNTIME_ERROR,
            &["--temperature"],
        );
    }

    // 負の温度は clap がフラグ位置のトークンとして拒否する (終了 2)。
    let args = ["generate", "repo/x", "--prompt", "p", "--temperature", "-1"];
    assert_clap_error(&denno(&t, &[], &args), &what(&args), &["-1"]);
}

#[test]
fn non_utf8_argv_is_rejected_before_dispatch() {
    let t = TempDir::new("argv_utf8");
    let bad = OsStr::from_bytes(b"bad\xffname");
    let args = [
        OsStr::new("serve-flash"),
        OsStr::new("--name"),
        bad,
        OsStr::new("--print-config"),
    ];
    let o = denno_os(&t, &[], &args);
    assert_no_panic(&o, "non-utf8 --name");
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr:\n{}", stderr(&o));
    assert!(
        stderr(&o).contains("invalid UTF-8"),
        "非 UTF-8 argv が invalid UTF-8 で拒否されない:\n{}",
        stderr(&o)
    );

    // 非 UTF-8 のパスは clap を通り、`--dir` の変換で明示的に終了 1。
    let bad_dir = OsStr::from_bytes(b"bad\xffdir");
    let args = [
        OsStr::new("serve-flash"),
        OsStr::new("--dir"),
        bad_dir,
        OsStr::new("--print-config"),
    ];
    let o = denno_os(&t, &[], &args);
    assert_clean_failure(&o, "non-utf8 --dir", RUNTIME_ERROR, &["dir", "UTF-8"]);
    assert_eq!(stdout(&o), "", "non-utf8 --dir: stdout に設定が出た");
}

// ===== 2. 優先順 (CLI > env > 設定ファイル > 既定値) =====

#[test]
fn precedence_matrix_is_cli_env_file_default() {
    let t = TempDir::new("prec");
    let cfg = t.write(
        "c.toml",
        b"port = 7001\nhost = \"cfg-host\"\nname = \"cfg-name\"\nmax_ctx = 1234\n",
    );
    let cs = cfg.to_str().unwrap();
    let envs = [
        ("DENNO_FLASH_PORT", "7002"),
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_MAX_CTX", "2345"),
    ];
    let args = [
        "serve-flash",
        "--config",
        cs,
        "--port",
        "7003",
        "--max-ctx",
        "3456",
        "--print-config",
    ];
    let out = assert_ok(&denno(&t, &envs, &args), &what(&args));

    let port = config_line(&out, "port");
    assert!(
        port.contains("port = 7003") && port.contains("source: cli"),
        "CLI が env / 設定ファイルに勝たない: {port}"
    );
    let host = config_line(&out, "host");
    assert!(
        host.contains("host = \"env-host\"") && host.contains("source: env DENNO_FLASH_HOST"),
        "env が設定ファイルに勝たない: {host}"
    );
    let name = config_line(&out, "name");
    assert!(
        name.contains("name = \"cfg-name\"") && name.contains("source: config"),
        "設定ファイルが既定値に勝たない: {name}"
    );
    let max_ctx = config_line(&out, "max_ctx");
    assert!(
        max_ctx.contains("max_ctx = 3456") && max_ctx.contains("source: cli"),
        "max_ctx の優先順が崩れた: {max_ctx}"
    );
    let max_tokens = config_line(&out, "max_tokens");
    assert!(
        max_tokens.contains("max_tokens = 512") && max_tokens.contains("source: default"),
        "既定値が使われない: {max_tokens}"
    );
    assert!(
        out.contains("# dir = <unset>"),
        "dir が未設定でない:\n{out}"
    );
}

#[test]
fn empty_env_is_unset_and_invalid_env_fails_closed_or_warns() {
    let t = TempDir::new("env_prec");
    let cfg = t.write("c.toml", b"port = 7101\n");
    let cs = cfg.to_str().unwrap();

    // 空 / 空白だけの env は未設定。設定ファイルの値に落ちる。
    for empty in ["", "   ", "\t"] {
        let args = ["serve-flash", "--config", cs, "--print-config"];
        let o = denno(&t, &[("DENNO_FLASH_PORT", empty)], &args);
        let out = assert_ok(&o, &what(&args));
        let port = config_line(&out, "port");
        assert!(
            port.contains("port = 7101") && port.contains("source: config"),
            "空 env ({empty:?}) が設定ファイルを覆い隠した: {port}"
        );
        assert!(
            stderr(&o).contains("空値は未設定"),
            "空 env ({empty:?}) の警告が無い:\n{}",
            stderr(&o)
        );
    }

    // 不正な env 単独は終了 1。値ではなく変数名を出し、stdout は空。
    let args = ["serve-flash", "--print-config"];
    let o = denno(&t, &[("DENNO_FLASH_PORT", "abc")], &args);
    assert_clean_failure(&o, &what(&args), RUNTIME_ERROR, &["DENNO_FLASH_PORT"]);
    assert_eq!(stdout(&o), "", "失敗時に --print-config 本文が出た");

    // CLI が上書きするなら終了 0。それでも不正 env は [error] として報告する。
    let args = ["serve-flash", "--port", "7200", "--print-config"];
    let o = denno(&t, &[("DENNO_FLASH_PORT", "abc")], &args);
    let out = assert_ok(&o, &what(&args));
    assert!(out.contains("port = 7200"), "CLI の port が出ない:\n{out}");
    let err = stderr(&o);
    assert!(err.contains("DENNO_FLASH_PORT"), "env 名が無い:\n{err}");
    assert!(err.contains("[error]"), "[error] が無い:\n{err}");

    // 範囲外の env も panic せず終了 1。
    let o = denno(
        &t,
        &[("DENNO_FLASH_MAX_CTX", "18446744073709551615")],
        &["serve-flash", "--print-config"],
    );
    assert_clean_failure(
        &o,
        "env max_ctx overflow",
        RUNTIME_ERROR,
        &["DENNO_FLASH_MAX_CTX"],
    );
}

#[test]
fn non_utf8_env_values_do_not_panic() {
    let t = TempDir::new("env_utf8");

    // 非 UTF-8 の数値 env は lossy 変換後に解析エラー (終了 1)。
    let bad_port = OsStr::from_bytes(b"90\xff00");
    let o = denno_os(
        &t,
        &[(OsStr::new("DENNO_FLASH_PORT"), bad_port)],
        &[OsStr::new("serve-flash"), OsStr::new("--print-config")],
    );
    assert_clean_failure(
        &o,
        "non-utf8 DENNO_FLASH_PORT",
        RUNTIME_ERROR,
        &["DENNO_FLASH_PORT"],
    );

    // 非 UTF-8 の文字列 env は lossy で読まれ、print-config は成功する。
    let bad_name = OsStr::from_bytes(b"bad\xffname");
    let o = denno_os(
        &t,
        &[(OsStr::new("DENNO_FLASH_NAME"), bad_name)],
        &[OsStr::new("serve-flash"), OsStr::new("--print-config")],
    );
    assert_ok(&o, "non-utf8 DENNO_FLASH_NAME");
}

// ===== 3. 秘密 / 資格情報の非漏洩 =====

const CANARY_ENV_KEY: &str = "sk-4844-ENV-KEY-CANARY";
const CANARY_ENV_HF: &str = "hf_4844_HF_TOKEN_CANARY";
const CANARY_ENV_AUTH: &str = "Bearer-4844-AUTH-CANARY";
const CANARY_ENV_FLASH: &str = "pw-4844-FLASH-API-CANARY";
const CANARY_FILE: &str = "sk-4844-FILE-CANARY";
const CANARY_CLI: &str = "sk-4844-CLI-CANARY";

fn assert_no_canary(hay: &str, ctx: &str) {
    for c in [
        CANARY_ENV_KEY,
        CANARY_ENV_HF,
        CANARY_ENV_AUTH,
        CANARY_ENV_FLASH,
        CANARY_FILE,
        CANARY_CLI,
    ] {
        assert!(!hay.contains(c), "{ctx}: 秘密 {c:?} が出力に漏れた:\n{hay}");
    }
}

#[test]
fn secrets_never_reach_print_config_doctor_or_errors() {
    let t = TempDir::new("secrets");
    let envs = [
        ("DENNO_API_KEY", CANARY_ENV_KEY),
        ("DENNO_HF_TOKEN", CANARY_ENV_HF),
        ("DENNO_AUTH_HEADER", CANARY_ENV_AUTH),
        ("DENNO_FLASH_API_KEY", CANARY_ENV_FLASH),
    ];

    // `--print-config` は既知の 10 キーだけを出し、秘密 env の値は出さない。
    let args = ["serve-flash", "--print-config"];
    let o = denno(&t, &envs, &args);
    let out = assert_ok(&o, &what(&args));
    let all = format!("{}{}", out, stderr(&o));
    assert_no_canary(&all, "print-config");
    assert!(
        all.contains("DENNO_API_KEY"),
        "秘密 env の名前まで消えた (診断できない):\n{all}"
    );

    // `doctor` は値を伏せて名前だけを出す (text / json とも)。
    for args in [&["doctor"][..], &["doctor", "--json"][..]] {
        let o = denno(&t, &envs, args);
        let out = assert_ok(&o, &what(args));
        let all = format!("{}{}", out, stderr(&o));
        assert_no_canary(&all, &what(args));
        assert!(
            all.contains("DENNO_API_KEY"),
            "{}: 秘密 env の名前が無い:\n{all}",
            what(args)
        );
    }

    // 設定ファイルの秘密名キー: 正しい文字列でも未クォートでも値を出さない。
    for (name, body) in [
        ("quoted.toml", format!("api_key = \"{CANARY_FILE}\"\n")),
        ("unquoted.toml", format!("bearer_token = {CANARY_FILE}\n")),
    ] {
        let p = t.write(name, body.as_bytes());
        let ps = p.to_str().unwrap();
        let args = ["serve-flash", "--config", ps, "--print-config"];
        let o = denno(&t, &[], &args);
        assert_clean_failure(&o, &what(&args), RUNTIME_ERROR, &[]);
        assert_no_canary(&stdout(&o), name);
        assert_no_canary(&stderr(&o), name);
    }

    // `serve --api-key` は起動前エラー (未キャッシュ) でも値を復唱しない。
    let args = ["serve", "repo/uncached-4844", "--api-key", CANARY_CLI];
    let o = denno(&t, &[], &args);
    assert_clean_failure(&o, &what(&args), RUNTIME_ERROR, &["not cached"]);
    assert_no_canary(&stdout(&o), "serve --api-key stdout");
    assert_no_canary(&stderr(&o), "serve --api-key stderr");
}

// ===== 4. パス安全 =====

#[test]
fn config_path_edges_fail_cleanly() {
    let t = TempDir::new("cfg_paths");
    let missing = t.join("missing-4844.toml");
    let as_dir = t.join("as-dir");
    std::fs::create_dir_all(&as_dir).expect("mkdir as-dir");

    let missing_s = missing.to_str().unwrap();
    let dir_s = as_dir.to_str().unwrap();
    for (path, ctx) in [(&missing, "missing config"), (&as_dir, "config is dir")] {
        let p = path.to_str().unwrap();
        let args = ["serve-flash", "--config", p, "--print-config"];
        let err = assert_clean_failure(
            &denno(&t, &[], &args),
            &what(&args),
            RUNTIME_ERROR,
            &["読めない"],
        );
        assert!(err.contains(p), "{ctx}: パスが stderr に無い:\n{err}");
    }
    assert!(missing_s.ends_with("missing-4844.toml") && dir_s.ends_with("as-dir"));

    // 長すぎるパス (ENAMETOOLONG) も panic せず終了 1。
    let long = format!("{}.toml", "a".repeat(5000));
    let args = ["serve-flash", "--config", &long, "--print-config"];
    assert_clean_failure(
        &denno(&t, &[], &args),
        "long --config",
        RUNTIME_ERROR,
        &["読めない"],
    );

    // 空の設定ファイルは既定値だけを出す (成功)。
    let empty = t.write("empty.toml", b"");
    let es = empty.to_str().unwrap();
    let args = ["serve-flash", "--config", es, "--print-config"];
    let out = assert_ok(&denno(&t, &[], &args), &what(&args));
    assert!(out.contains("port = 8098"), "既定 port が無い:\n{out}");

    // `..` を含む相対パスは解決される (存在しない扱いにはしない)。
    let cfg = t.write("sub/../c.toml", b"port = 7300\n");
    assert!(cfg.exists());
    let args = ["serve-flash", "--config", "sub/../c.toml", "--print-config"];
    let out = assert_ok(&denno(&t, &[], &args), &what(&args));
    assert!(
        out.contains("port = 7300"),
        "相対パスが解決されない:\n{out}"
    );
}

#[test]
fn model_path_edges_fail_cleanly() {
    let t = TempDir::new("model_paths");
    let long = format!("{}.gguf", "a".repeat(5000));

    // 存在しない / ディレクトリ / 長すぎるパス。
    for (arg, needles) in [
        ("/nonexistent-4844/model.gguf", vec!["nonexistent-4844"]),
        (".", vec!["ディレクトリ"]),
    ] {
        let args = ["inspect", arg];
        assert_clean_failure(
            &denno(&t, &[], &args),
            &what(&args),
            RUNTIME_ERROR,
            &needles,
        );
    }
    let args = ["inspect", &long];
    assert_clean_failure(
        &denno(&t, &[], &args),
        "long inspect path",
        RUNTIME_ERROR,
        &[],
    );

    // 空文字列は clap が「値が無い」として終了 2。
    let args = ["inspect", ""];
    let o = denno(&t, &[], &args);
    assert_no_panic(&o, &what(&args));
    assert_eq!(o.status.code(), Some(CLAP_ERROR), "stderr:\n{}", stderr(&o));
}

#[test]
fn nul_bytes_in_config_are_rejected_without_leaking() {
    let t = TempDir::new("nul");
    // 引用符内 / 未クォート値 / キー名 / 2 行目の 4 経路。
    let cases: &[(&str, &[u8], &str)] = &[
        ("quoted.toml", b"dir = \"a\0b\"\n", ":1:"),
        ("unquoted.toml", b"name = ab\0cd\n", ":1:"),
        ("key.toml", b"a\0b = 1\n", ":1:"),
        ("line2.toml", b"port = 5\nname = \"x\0y\"\n", ":2:"),
        ("comment.toml", b"# hi\0there\nport = 5\n", ":1:"),
    ];
    for (name, body, where_) in cases {
        let p = t.write(name, body);
        let ps = p.to_str().unwrap();
        let args = ["serve-flash", "--config", ps, "--print-config"];
        let ctx = format!("NUL in {name}");
        let err = assert_clean_failure(
            &denno(&t, &[], &args),
            &ctx,
            RUNTIME_ERROR,
            &["NUL", where_, ps],
        );
        // 生の NUL は stderr にも stdout にも出さない。
        assert!(!err.contains('\0'), "{ctx}: stderr に生の NUL:\n{err:?}");
        let out = stdout(&denno(&t, &[], &args));
        assert_eq!(out, "", "{ctx}: 拒否したのに stdout に設定が出た");
        assert!(!out.contains('\0'), "{ctx}: stdout に生の NUL");
    }

    // 修正前の回帰: 引用符内の NUL は終了 0 で `--print-config` に生のまま出ていた。
    let p = t.write("regress.toml", b"name = \"x\0y\"\n");
    let ps = p.to_str().unwrap();
    let args = ["serve-flash", "--config", ps, "--print-config"];
    let o = denno(&t, &[], &args);
    assert_eq!(
        o.status.code(),
        Some(RUNTIME_ERROR),
        "NUL 入り設定が受理された: stdout={:?}",
        stdout(&o)
    );
}

#[test]
fn same_argv_is_deterministic() {
    let t = TempDir::new("determinism");
    let args = ["serve-flash", "--max-ctx", "0", "--print-config"];
    let a = denno(&t, &[], &args);
    let b = denno(&t, &[], &args);
    assert_eq!(a.status.code(), b.status.code(), "終了コードが揺れた");
    assert_eq!(stderr(&a), stderr(&b), "stderr が揺れた");
}
