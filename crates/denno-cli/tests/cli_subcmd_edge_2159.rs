//! task 2159: オフライン系サブコマンドのヘルプ・フラグ衝突・終了コード契約。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を、ネットワークにも GPU にも触れない
//! 入力だけで起動する。各子プロセスはテスト専用の一時ディレクトリを cwd と
//! `HOME` に据えるので、モデルキャッシュは空のまま固定される。
//!
//! `cli_flags_edge_1339.rs` / `cli_exitcode_edge_1809.rs` の補完として、
//! 次の 3 点を固定する:
//!
//! 1. `help` サブコマンド (clap 組み込み) が `--help` と同じ本文を出し、
//!    未知のサブコマンド名では終了コード 2 で拒否される。`help` は
//!    サブコマンドごとに必須フラグを列挙する。
//! 2. サブコマンドは `--version` を継承しない (clap の `propagate_version`
//!    無し)。各サブコマンドの `--version` は未知フラグとして終了コード 2。
//! 3. 終了コードのクラス分け: clap の解析エラー = 2、`tokenize` の自前経路 =
//!    2 (使い方) / 3 (GGUF) / 4 (標準入力が UTF-8 でない)、それ以外の
//!    実行時エラー = 1。`--help` は衝突や必須引数欠落より優先される。
//!
//! 実測メモ: `tokenize --text ""` は「値が空」であって「値の欠落」ではない。
//! 解析は通り、GGUF 解決の段で終了コード 3 になる。`--help` は衝突と必須引数
//! 欠落より優先されるが、`bench --compare` の `num_args` 個数検証だけは
//! `--help` より先に走る (個数不足のまま 2 で返る)。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー。
const CLAP_ERROR: i32 = 2;
/// main の `Result` 経路 (anyhow)。
const RUNTIME_ERROR: i32 = 1;
/// `tokenize` の GGUF / トークナイザ読み込み失敗。
const TOKENIZE_LOAD: i32 = 3;
/// `tokenize` の標準入力が UTF-8 でない。
const TOKENIZE_INPUT: i32 = 4;
const PANIC: i32 = 101;

/// ネットワークも GPU も使わず、`--help` が完結するサブコマンド。
/// `pull` / `serve` / `chat` / `abliterate` は実行に外部資源が要るため
/// ヘルプ契約の対象から外す (ヘルプ自体は 1339 / 1809 が見ている)。
const OFFLINE_SUBCOMMANDS: &[&str] = &[
    "models",
    "info",
    "generate",
    "serve-flash",
    "bench",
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
            "denno2159_{}_{}_{}_{}",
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

/// 標準入力に任意バイト列を流して起動する (`tokenize --stdin` の検査用)。
fn denno_with_stdin(t: &TempDir, args: &[&str], input: &[u8]) -> Output {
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
        .write_all(input)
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

// ===== 1. `help` サブコマンド =====

#[test]
fn help_subcommand_matches_flag_help_byte_for_byte() {
    // `denno help` は `denno --help` と同じ本文を stdout に出し、0 で終わる。
    let t = TempDir::new("help_top");
    let sub = denno(&t, &["help"]);
    let flag = denno(&t, &["--help"]);
    assert_no_panic(&sub, "denno help");
    assert_eq!(
        sub.status.code(),
        Some(0),
        "denno help: stderr={}",
        stderr(&sub)
    );
    assert_eq!(
        stdout(&sub),
        stdout(&flag),
        "`help` と `--help` の本文が違う"
    );
    assert!(stderr(&sub).is_empty(), "denno help wrote to stderr");

    for name in OFFLINE_SUBCOMMANDS {
        let via_help = denno(&t, &["help", name]);
        let via_flag = denno(&t, &[name, "--help"]);
        let what = format!("denno help {name}");
        assert_no_panic(&via_help, &what);
        assert_eq!(
            via_help.status.code(),
            Some(0),
            "{what}: stderr={}",
            stderr(&via_help)
        );
        assert_eq!(
            stdout(&via_help),
            stdout(&via_flag),
            "{what}: `{name} --help` と本文が違う"
        );
        assert!(stderr(&via_help).is_empty(), "{what}: wrote to stderr");
    }
}

#[test]
fn help_for_unknown_subcommand_is_a_clap_error() {
    let t = TempDir::new("help_unknown");
    let o = denno(&t, &["help", "definitely-not-a-subcommand-2159"]);
    assert_clap_error(
        &o,
        "denno help definitely-not-a-subcommand-2159",
        &[
            "unrecognized subcommand",
            "definitely-not-a-subcommand-2159",
        ],
    );
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "help が cwd にファイルを作った"
    );
}

#[test]
fn help_lists_required_and_conflicting_flags_per_subcommand() {
    // サブコマンドのヘルプが、そのサブコマンド固有のフラグを列挙する。
    // (`--dir` のような共通名だけでは「ヘルプが別物」を見逃す)
    let cases: &[(&str, &[&str])] = &[
        (
            "tokenize",
            &[
                "--dir",
                "--text",
                "--stdin",
                "--system",
                "--user",
                "--messages-json",
                "--json",
            ],
        ),
        ("inspect", &["--json", "--expert-cache-mib"]),
        ("doctor", &["--dir", "--json"]),
        ("version", &["--json"]),
        (
            "serve-flash",
            &[
                "--dir",
                "--port",
                "--config",
                "--print-config",
                "--strict-env",
            ],
        ),
        (
            "bench",
            &[
                "--compare",
                "--json",
                "--fail-on-regress-pct",
                "--compare-json",
            ],
        ),
        (
            "generate",
            &["--prompt", "--max-tokens", "--quant", "--raw"],
        ),
        ("models", &["Usage:"]),
        ("info", &["Usage:"]),
    ];
    let t = TempDir::new("help_flags");
    for (sub, needles) in cases {
        let o = denno(&t, &["help", sub]);
        let what = format!("denno help {sub}");
        assert_no_panic(&o, &what);
        assert_eq!(o.status.code(), Some(0), "{what}: stderr={}", stderr(&o));
        let out = stdout(&o);
        for n in *needles {
            assert!(out.contains(n), "{what}: ヘルプに {n:?} が無い:\n{out}");
        }
    }
}

// ===== 2. `--version` はサブコマンドに継承されない =====

#[test]
fn subcommands_reject_version_flag_as_unexpected() {
    let t = TempDir::new("sub_version");
    for sub in OFFLINE_SUBCOMMANDS {
        let o = denno(&t, &[sub, "--version"]);
        let what = format!("denno {sub} --version");
        assert_clap_error(&o, &what, &["unexpected argument", "--version"]);
        let o_short = denno(&t, &[sub, "-V"]);
        assert_clap_error(
            &o_short,
            &format!("denno {sub} -V"),
            &["unexpected argument", "-V"],
        );
    }
    // 正の対照: トップレベルでは同じフラグが 0 で通る。
    for flag in ["--version", "-V"] {
        let o = denno(&t, &[flag]);
        assert_no_panic(&o, flag);
        assert_eq!(o.status.code(), Some(0), "denno {flag}");
        assert!(
            stdout(&o).starts_with("denno "),
            "denno {flag}: バナーでない"
        );
    }
}

// ===== 3. `--help` は衝突・必須引数欠落より優先される =====

#[test]
fn help_wins_over_conflicts_and_missing_required_args() {
    // clap は `--help` を最優先で処理する。衝突や必須引数欠落があっても
    // 終了コード 0 でヘルプを出す (利用者が自力で直せるようにするため)。
    let cases: &[&[&str]] = &[
        &["tokenize", "--text", "a", "--stdin", "--help"],
        &[
            "tokenize", "--text", "a", "--system", "s", "--user", "u", "--help",
        ],
        &["tokenize", "--help"],
        &["inspect", "--help"],
    ];
    let t = TempDir::new("help_priority");
    for args in cases {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_no_panic(&o, &what);
        assert_eq!(
            o.status.code(),
            Some(0),
            "{what}: ヘルプが優先されなかった: stderr={}",
            stderr(&o)
        );
        assert!(stdout(&o).contains("Usage:"), "{what}: Usage が無い");
        assert!(stderr(&o).is_empty(), "{what}: help wrote to stderr");
    }
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "ヘルプが cwd にファイルを作った"
    );
}

// ===== 4. `tokenize` のフラグ衝突 =====

/// `tokenize` の入力源フラグ同士の全衝突ペア。`--dir` は常に付ける。
const TOKENIZE_CONFLICTS: &[(&[&str], &[&str])] = &[
    (&["--text", "a", "--stdin"], &["--text", "--stdin"]),
    (&["--text", "a", "--system", "s"], &["--text", "--system"]),
    (&["--text", "a", "--user", "u"], &["--text", "--user"]),
    (
        &["--text", "a", "--messages-json", "m.json"],
        &["--text", "--messages-json"],
    ),
    (&["--stdin", "--system", "s"], &["--stdin", "--system"]),
    (&["--stdin", "--user", "u"], &["--stdin", "--user"]),
    (
        &["--stdin", "--messages-json", "m.json"],
        &["--stdin", "--messages-json"],
    ),
    (
        &["--system", "s", "--messages-json", "m.json"],
        &["--system", "--messages-json"],
    ),
    (
        &["--user", "u", "--messages-json", "m.json"],
        &["--user", "--messages-json"],
    ),
];

#[test]
fn tokenize_rejects_every_conflicting_input_pair() {
    for (extra, flags) in TOKENIZE_CONFLICTS {
        let mut args = vec!["tokenize", "--dir", "."];
        args.extend_from_slice(extra);
        let t = TempDir::new("conflict");
        let o = denno(&t, &args);
        let what = format!("denno {}", args.join(" "));
        assert_clap_error(&o, &what, &["cannot be used with"]);
        // 衝突した両方のフラグ名が stderr に出る (どちらを外すか分かる)。
        let err = stderr(&o);
        for f in *flags {
            assert!(
                err.contains(f),
                "{what}: stderr が衝突フラグ {f:?} を名指ししない:\n{err}"
            );
        }
        assert_eq!(
            snapshot(t.as_path()),
            vec!["home".to_string()],
            "{what}: 解析エラーが cwd にファイルを作った"
        );
    }
}

// ===== 5. `tokenize` の自前終了コード (2 / 3 / 4) =====

/// `tokenize` の自前経路は stderr 1 行目が `denno tokenize: ` で始まる
/// (`error:` ではない)。stdout は空。
fn assert_tokenize_error(o: &Output, what: &str, code: i32, needle: &str) {
    assert_no_panic(o, what);
    assert_eq!(
        o.status.code(),
        Some(code),
        "{what}: stderr=\n{}",
        stderr(o)
    );
    assert_eq!(stdout(o), "", "{what}: エラーで stdout に何か出た");
    let err = stderr(o);
    let first = err.lines().next().unwrap_or("");
    assert!(
        first.starts_with("denno tokenize: "),
        "{what}: stderr 1 行目が `denno tokenize: ` で始まらない: {err}"
    );
    assert!(
        err.contains(needle),
        "{what}: stderr に {needle:?} が無い:\n{err}"
    );
}

#[test]
fn tokenize_usage_errors_exit_two() {
    let t = TempDir::new("tok_usage");
    let missing_json = t.as_path().join("missing-2159.json");
    let bad_json = t.as_path().join("bad-2159.json");
    std::fs::write(&bad_json, "{ this is not json").expect("write bad json");
    let empty_messages = t.as_path().join("empty-2159.json");
    std::fs::write(&empty_messages, "{\"messages\":[]}").expect("write empty messages");
    let no_messages = t.as_path().join("no-messages-2159.json");
    std::fs::write(&no_messages, "{\"system\":\"s\"}").expect("write no messages");

    let cases: Vec<(Vec<&str>, &str)> = vec![
        // 入力源が無い
        (vec!["tokenize", "--dir", "."], "どちらかを指定する"),
        // --system だけ (--user が無い)
        (vec!["tokenize", "--dir", ".", "--system", "s"], "--user"),
        // --messages-json の読み込み失敗
        (
            vec![
                "tokenize",
                "--dir",
                ".",
                "--messages-json",
                missing_json.to_str().unwrap(),
            ],
            "を読めない",
        ),
        // JSON として壊れている
        (
            vec![
                "tokenize",
                "--dir",
                ".",
                "--messages-json",
                bad_json.to_str().unwrap(),
            ],
            "JSON",
        ),
        // messages が空
        (
            vec![
                "tokenize",
                "--dir",
                ".",
                "--messages-json",
                empty_messages.to_str().unwrap(),
            ],
            "messages が空",
        ),
        // messages キーが無い
        (
            vec![
                "tokenize",
                "--dir",
                ".",
                "--messages-json",
                no_messages.to_str().unwrap(),
            ],
            "messages",
        ),
    ];
    for (args, needle) in &cases {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_tokenize_error(&o, &what, CLAP_ERROR, needle);
    }
}

#[test]
fn tokenize_load_errors_exit_three() {
    let t = TempDir::new("tok_load");
    let empty_dir = t.as_path().join("empty-models");
    std::fs::create_dir_all(&empty_dir).expect("create empty model dir");
    let missing = t.as_path().join("definitely-missing-2159.gguf");

    let cases: Vec<(Vec<&str>, &str)> = vec![
        // 存在しないディレクトリ
        (
            vec![
                "tokenize",
                "--dir",
                missing.to_str().unwrap(),
                "--text",
                "hi",
            ],
            "存在しない",
        ),
        // 存在するが .gguf が 1 本も無い
        (
            vec![
                "tokenize",
                "--dir",
                empty_dir.to_str().unwrap(),
                "--text",
                "hi",
            ],
            ".gguf",
        ),
        // 存在しないファイルを直接指定
        (
            vec!["tokenize", "--dir", missing.to_str().unwrap(), "--stdin"],
            "存在しない",
        ),
    ];
    for (args, needle) in &cases {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_tokenize_error(&o, &what, TOKENIZE_LOAD, needle);
    }
}

#[test]
fn tokenize_invalid_stdin_exits_four() {
    let t = TempDir::new("tok_stdin");
    let o = denno_with_stdin(
        &t,
        &["tokenize", "--dir", ".", "--stdin"],
        &[0xff, 0xfe, 0x00],
    );
    assert_tokenize_error(
        &o,
        "denno tokenize --stdin (invalid utf-8)",
        TOKENIZE_INPUT,
        "UTF-8",
    );
}

#[test]
fn tokenize_empty_text_is_a_value_not_a_missing_input() {
    // `--text ""` は空文字列という値。解析も入力源の決定も通り、
    // GGUF 解決の段で 3 になる (「入力源が無い」の 2 ではない)。
    let t = TempDir::new("tok_empty");
    let o = denno(&t, &["tokenize", "--dir", ".", "--text", ""]);
    assert_tokenize_error(&o, "denno tokenize --text ''", TOKENIZE_LOAD, ".gguf");
}

// ===== 6. それ以外の実行時エラーは 1 =====

#[test]
fn offline_runtime_errors_exit_one_with_error_prefix() {
    let t = TempDir::new("runtime");
    let missing = t.as_path().join("missing-2159.gguf");
    let missing_dir = t.as_path().join("missing-dir-2159");
    let cases: Vec<Vec<&str>> = vec![
        vec!["inspect", missing.to_str().unwrap()],
        vec!["info", "definitely-not-cached-2159"],
        vec!["doctor", "--dir", missing_dir.to_str().unwrap(), "--json"],
    ];
    for args in &cases {
        let o = denno(&t, args);
        let what = format!("denno {}", args.join(" "));
        assert_no_panic(&o, &what);
        assert_eq!(
            o.status.code(),
            Some(RUNTIME_ERROR),
            "{what}: stderr=\n{}",
            stderr(&o)
        );
        assert_eq!(stdout(&o), "", "{what}: エラーで stdout に何か出た");
        let err = stderr(&o);
        assert!(
            err.starts_with("Error:"),
            "{what}: stderr が `Error:` で始まらない:\n{err}"
        );
        assert!(!err.trim().is_empty(), "{what}: stderr が空");
    }
}

// ===== 7. オフラインで 0 終了する経路 =====

#[test]
fn models_with_empty_cache_exits_zero() {
    let t = TempDir::new("models");
    let o = denno(&t, &["models"]);
    assert_no_panic(&o, "denno models");
    assert_eq!(o.status.code(), Some(0), "stderr={}", stderr(&o));
    assert!(
        stdout(&o).contains("cache is empty"),
        "空キャッシュの案内が無い: {}",
        stdout(&o)
    );
    assert!(stderr(&o).is_empty(), "denno models wrote to stderr");
}

#[test]
fn version_json_exits_zero_with_contract_keys() {
    let t = TempDir::new("version_json");
    let o = denno(&t, &["version", "--json"]);
    assert_no_panic(&o, "denno version --json");
    assert_eq!(o.status.code(), Some(0), "stderr={}", stderr(&o));
    assert!(
        stderr(&o).is_empty(),
        "denno version --json wrote to stderr"
    );
    let out = stdout(&o);
    let v: serde_json::Value =
        serde_json::from_str(out.trim()).expect("version --json が JSON でない");
    let obj = v.as_object().expect("version --json がオブジェクトでない");
    for key in [
        "version",
        "build_sha",
        "features",
        "target_arch",
        "target_os",
    ] {
        assert!(
            obj.contains_key(key),
            "version --json に {key:?} が無い: {out}"
        );
    }
    assert_eq!(
        obj["version"].as_str(),
        Some(env!("CARGO_PKG_VERSION")),
        "version --json の crate version が一致しない"
    );
}

#[test]
fn serve_flash_print_config_exits_zero_without_side_effects() {
    // `--print-config` は解決結果を stdout に出すだけで、bind もファイル作成もしない。
    let t = TempDir::new("print_config");
    let dir = t.as_path().join("models");
    let o = denno(
        &t,
        &[
            "serve-flash",
            "--dir",
            dir.to_str().unwrap(),
            "--port",
            "0",
            "--print-config",
        ],
    );
    assert_no_panic(&o, "denno serve-flash --print-config");
    assert_eq!(o.status.code(), Some(0), "stderr={}", stderr(&o));
    assert!(stderr(&o).is_empty(), "print-config wrote to stderr");
    let out = stdout(&o);
    for needle in ["dir =", "port = 0", "source:"] {
        assert!(
            out.contains(needle),
            "print-config に {needle:?} が無い:\n{out}"
        );
    }
    assert_eq!(
        snapshot(t.as_path()),
        vec!["home".to_string()],
        "print-config が cwd にファイルを作った"
    );
}

#[test]
fn bench_compare_arity_is_two_values() {
    // `--compare` は num_args = 2。1 値だけなら clap が終了コード 2 で拒否し、
    // 0 値 (フラグのみ) は値欠落として拒否する。
    let t = TempDir::new("bench_compare");
    let one = denno(&t, &["bench", "--compare", "only-one-2159.json"]);
    assert_clap_error(
        &one,
        "denno bench --compare only-one-2159.json",
        &["2 values required", "--compare"],
    );
    let zero = denno(&t, &["bench", "--compare"]);
    assert_clap_error(
        &zero,
        "denno bench --compare",
        &["a value is required", "--compare"],
    );
}

#[test]
fn bench_compare_arity_error_beats_help() {
    // 実測: `num_args` の個数検証は `--help` より先に走る。`--help` を
    // 付けても個数不足が 2 で返る (衝突・必須引数欠落とは挙動が違う)。
    let t = TempDir::new("bench_compare_help");
    let o = denno(&t, &["bench", "--compare", "only-one-2159.json", "--help"]);
    assert_clap_error(
        &o,
        "denno bench --compare only-one-2159.json --help",
        &["2 values required", "--compare"],
    );
}
