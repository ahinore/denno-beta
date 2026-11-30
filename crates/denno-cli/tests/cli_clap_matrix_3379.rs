//! task 3379: denno-cli の 8 サブコマンド (serve / serve-flash / chat /
//! tokenize / info / inspect / doctor / bench) について、clap が扱う
//! 「未知オプション」「同時指定できないフラグ」「値の欠落」の終了コードと
//! stderr を実バイナリ (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! CPU のみ。GPU・ネットワーク・実モデルファイルには触れない。各子プロセスは
//! テスト専用の一時ディレクトリを cwd と `HOME` に据え、`DENNO_*` / `RUST_LOG`
//! / `RUST_BACKTRACE` を落とすので、ホストの状態に依存しない。
//!
//! 固定する契約:
//! 1. 未知の長オプション / 短オプションは、位置 (positional の前後) に
//!    かかわらず終了コード 2。stdout は空、stderr 1 行目は `error:` で
//!    始まり、問題のトークンを名指しし、`Usage:` か `--help` 案内を出す。
//! 2. tokenize の `conflicts_with(_all)` は終了コード 2 で
//!    `cannot be used with` を出し、両方のフラグ名を名指しする。
//!    衝突しない組 (`--system` + `--user`) は clap を通り、実行時エラー
//!    (終了コード 3) まで進む。
//! 3. スカラー値フラグの 2 回指定は終了コード 2 で
//!    `cannot be used multiple times` を出す (serve / serve-flash / chat /
//!    tokenize / inspect / doctor / bench)。`bench --compare` も同じ契約。
//! 4. 値付きフラグの値欠落は終了コード 2 で `a value is required for` と
//!    フラグ名を出す。`--dir=` のような空値も同じ経路で 2。
//!    `--compare` の値が 1 個なら `2 values required`、3 個目は
//!    `unexpected argument` で 2。
//! 5. どの経路でも stdout に書かず、panic (終了コード 101 / `panicked at`)
//!    せず、ANSI エスケープを混ぜない。同じ argv の 2 回実行は完全一致する。
//!
//! 実測メモ:
//! - `info` はオプションを 1 つも持たない。未知オプションの拒否だけを検査し、
//!   重複・値欠落のケースは対象外にする。
//! - `bench --pp` / `--depths` は `Vec` + `value_delimiter` で、繰り返し指定が
//!   加算される設計。重複エラーの対象にはしない。
//! - task 3379 で `bench --compare` の `action` を既定の Append から Set に
//!   変えた。以前は `--compare a b --compare c d` が main の bail まで通り
//!   終了コード 1 (`Error:` 前置き) になっていた。今は他のフラグと同じ
//!   clap の usage エラー (終了コード 2) になる。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// tokenize の自前エラー (入力ファイル不在など)。
const TOKENIZE_INPUT_ERROR: i32 = 3;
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
            "denno3379_{}_{}_{}_{}",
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
    format!("denno {}", args.join(" "))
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

/// clap の解析エラー共通形: 終了コード 2、stdout 空、stderr 1 行目が
/// `error:`、問題のトークンを含み、直し方 (Usage / help 案内) を出す。
/// ANSI エスケープと panic の痕跡も拒否する。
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
    assert!(!err.trim().is_empty(), "{what}: stderr が空");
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
        !err.contains('\u{1b}'),
        "{what}: stderr に ANSI エスケープが混ざった:\n{err:?}"
    );
    assert!(
        err.contains("Usage:") || err.contains("For more information, try '--help'"),
        "{what}: stderr に直し方が無い:\n{err}"
    );
    for n in needles {
        assert!(err.contains(n), "{what}: stderr に {n:?} が無い:\n{err}");
    }
}

// ===== 1. 未知オプション =====

#[test]
fn unknown_long_option_matrix_exits_two() {
    // (argv, stderr に必ず出るトークン)
    let cases: &[(&[&str], &str)] = &[
        (
            &["serve", "repo/x", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
        (
            &["serve-flash", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
        (
            &["chat", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "model.gguf",
                "--definitely-not-a-flag-3379",
            ],
            "--definitely-not-a-flag-3379",
        ),
        (
            &["info", "repo/x", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
        (
            &["inspect", "model.gguf", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
        (
            &["doctor", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
        (
            &["bench", "--definitely-not-a-flag-3379"],
            "--definitely-not-a-flag-3379",
        ),
    ];
    for (args, token) in cases {
        let t = TempDir::new("unknown_long");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(&o, &what, &["unexpected argument", token]);
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn unknown_long_option_before_positional_also_exits_two() {
    // positional より前に置いても、clap は positional の値として飲み込まず
    // 未知オプションとして拒否する。
    let cases: &[&[&str]] = &[
        &["serve", "--definitely-not-a-flag-3379", "repo/x"],
        &["info", "--definitely-not-a-flag-3379", "repo/x"],
        &["inspect", "--definitely-not-a-flag-3379", "model.gguf"],
        &[
            "tokenize",
            "--definitely-not-a-flag-3379",
            "--dir",
            "model.gguf",
        ],
    ];
    for args in cases {
        let t = TempDir::new("unknown_before");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(
            &o,
            &what,
            &["unexpected argument", "--definitely-not-a-flag-3379"],
        );
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn unknown_short_option_matrix_exits_two() {
    let cases: &[&[&str]] = &[
        &["serve", "repo/x", "-Z"],
        &["serve-flash", "-Z"],
        &["chat", "-Z"],
        &["tokenize", "--dir", "model.gguf", "-Z"],
        &["info", "repo/x", "-Z"],
        &["inspect", "model.gguf", "-Z"],
        &["doctor", "-Z"],
        &["bench", "-Z"],
    ];
    for args in cases {
        let t = TempDir::new("unknown_short");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(&o, &what, &["unexpected argument", "-Z"]);
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn info_rejects_flags_it_does_not_define() {
    // info はオプションを持たないので、他サブコマンドにある --json も未知扱い。
    for args in [
        &["info", "--json", "repo/x"][..],
        &["info", "repo/x", "--json"][..],
    ] {
        let t = TempDir::new("info_no_flags");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(&o, &what, &["unexpected argument", "--json"]);
        assert_no_stray_files(&t, &what);
    }
}

// ===== 2. 同時指定できないフラグ =====

#[test]
fn tokenize_conflicting_flags_exit_two_and_name_both() {
    // (argv, 衝突する 2 フラグの表示名)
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
            &["tokenize", "--dir", "m.gguf", "--text", "a", "--user", "u"],
            "--text",
            "--user",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "m.gguf",
                "--text",
                "a",
                "--messages-json",
                "f.json",
            ],
            "--text",
            "--messages-json",
        ),
        (
            &["tokenize", "--dir", "m.gguf", "--stdin", "--system", "s"],
            "--stdin",
            "--system",
        ),
        (
            &["tokenize", "--dir", "m.gguf", "--stdin", "--user", "u"],
            "--stdin",
            "--user",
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
        (
            &[
                "tokenize",
                "--dir",
                "m.gguf",
                "--system",
                "s",
                "--messages-json",
                "f.json",
            ],
            "--system",
            "--messages-json",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "m.gguf",
                "--user",
                "u",
                "--messages-json",
                "f.json",
            ],
            "--user",
            "--messages-json",
        ),
    ];
    for (args, a, b) in cases {
        let t = TempDir::new("tokenize_conflict");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(&o, &what, &["cannot be used with", a, b]);
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn tokenize_system_and_user_together_are_not_a_conflict() {
    // --system と --user は組で使う設計。clap を通り、存在しない dir の
    // 実行時エラー (終了コード 3) まで進むことを固定する。
    let t = TempDir::new("tokenize_pair");
    let args = [
        "tokenize", "--dir", "m.gguf", "--system", "s", "--user", "u",
    ];
    let o = denno(&t, &args);
    let what = what(&args);
    assert_no_panic(&o, &what);
    assert_eq!(
        o.status.code(),
        Some(TOKENIZE_INPUT_ERROR),
        "{what}: stderr=\n{}",
        stderr(&o)
    );
    assert!(
        !stderr(&o).contains("cannot be used with"),
        "{what}: 衝突しない組が clap に拒否された:\n{}",
        stderr(&o)
    );
}

// ===== 3. 同じフラグの 2 回指定 =====

#[test]
fn duplicate_scalar_flags_exit_two() {
    // (argv, stderr に必ず出るフラグ名)
    let cases: &[(&[&str], &str)] = &[
        (&["serve", "repo/x", "--host", "a", "--host", "b"], "--host"),
        (&["serve", "repo/x", "--port", "1", "--port", "2"], "--port"),
        (
            &["serve", "repo/x", "--api-key", "a", "--api-key", "b"],
            "--api-key",
        ),
        (
            &["serve", "repo/x", "--quant", "fp32", "--quant", "int8"],
            "--quant",
        ),
        (&["serve-flash", "--port", "1", "--port", "2"], "--port"),
        (&["serve-flash", "--dir", "a", "--dir", "b"], "--dir"),
        (
            &["serve-flash", "--print-config", "--print-config"],
            "--print-config",
        ),
        (
            &["serve-flash", "--strict-env", "--strict-env"],
            "--strict-env",
        ),
        (&["chat", "--url", "a", "--url", "b"], "--url"),
        (&["chat", "--api", "anthropic", "--api", "openai"], "--api"),
        (&["chat", "--model", "a", "--model", "b"], "--model"),
        (&["tokenize", "--dir", "a", "--dir", "b"], "--dir"),
        (
            &["tokenize", "--dir", "m", "--text", "a", "--text", "b"],
            "--text",
        ),
        (&["tokenize", "--dir", "m", "--json", "--json"], "--json"),
        (&["inspect", "m.gguf", "--json", "--json"], "--json"),
        (
            &[
                "inspect",
                "m.gguf",
                "--expert-cache-mib",
                "1",
                "--expert-cache-mib",
                "2",
            ],
            "--expert-cache-mib",
        ),
        (&["doctor", "--dir", "a", "--dir", "b"], "--dir"),
        (&["doctor", "--json", "--json"], "--json"),
        (&["bench", "--rounds", "1", "--rounds", "2"], "--rounds"),
        (&["bench", "--url", "a", "--url", "b"], "--url"),
        (&["bench", "--no-flush", "--no-flush"], "--no-flush"),
        (&["bench", "--markdown", "--markdown"], "--markdown"),
        // task 3379: Append だと main の bail (終了コード 1) まで通っていた。
        (
            &["bench", "--compare", "a", "b", "--compare", "c", "d"],
            "--compare",
        ),
    ];
    for (args, flag) in cases {
        let t = TempDir::new("duplicate");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(&o, &what, &["cannot be used multiple times", flag]);
        assert_no_stray_files(&t, &what);
    }
}

// ===== 4. 値の欠落 =====

#[test]
fn missing_flag_value_matrix_exits_two() {
    // (argv, stderr に必ず出るフラグ名)
    let cases: &[(&[&str], &str)] = &[
        (&["serve", "repo/x", "--port"], "--port"),
        (&["serve", "repo/x", "--host"], "--host"),
        (&["serve-flash", "--port"], "--port"),
        (&["serve-flash", "--dir"], "--dir"),
        (&["chat", "--url"], "--url"),
        (&["chat", "--api"], "--api"),
        (&["tokenize", "--dir"], "--dir"),
        (
            &["inspect", "m.gguf", "--expert-cache-mib"],
            "--expert-cache-mib",
        ),
        (&["doctor", "--dir"], "--dir"),
        (&["bench", "--rounds"], "--rounds"),
        (&["bench", "--compare-json"], "--compare-json"),
    ];
    for (args, flag) in cases {
        let t = TempDir::new("missing_value");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(
            &o,
            &what,
            &["a value is required for", &format!("'{flag}"), flag],
        );
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn empty_value_after_equals_is_a_missing_value() {
    // PathBuf の値に `--dir=` を渡すと clap は空値を欠落として扱う。
    for args in [&["doctor", "--dir="][..], &["tokenize", "--dir="][..]] {
        let t = TempDir::new("empty_value");
        let o = denno(&t, args);
        let what = what(args);
        assert_clap_error(&o, &what, &["a value is required for", "--dir"]);
        assert_no_stray_files(&t, &what);
    }
}

#[test]
fn bench_compare_arity_errors_exit_two() {
    // --compare はちょうど 2 値。1 値は値数の不足、3 値目は未知引数として 2。
    let t = TempDir::new("compare_arity");
    let one = ["bench", "--compare", "a.json"];
    let o = denno(&t, &one);
    assert_clap_error(
        &o,
        &what(&one),
        &["2 values required", "--compare", "1 was provided"],
    );
    assert_no_stray_files(&t, &what(&one));

    let three = ["bench", "--compare", "a", "b", "c"];
    let o = denno(&t, &three);
    assert_clap_error(&o, &what(&three), &["unexpected argument", "'c'"]);
    assert_no_stray_files(&t, &what(&three));
}

// ===== 5. 決定的であること =====

#[test]
fn clap_error_output_is_deterministic() {
    let cases: &[&[&str]] = &[
        &["serve", "repo/x", "--bogus"],
        &["tokenize", "--dir", "m", "--text", "a", "--stdin"],
        &["bench", "--rounds"],
        &["bench", "--compare", "a", "b", "--compare", "c", "d"],
        &["info", "--json", "repo/x"],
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
