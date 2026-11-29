//! task 3091: `serve-flash` の設定が CLI / env / 設定ファイルで食い違うときの
//! 診断と、不正値・秘密値の扱い (エラー衛生) を固定する。
//!
//! 見ているもの:
//! 1. 3 段 (CLI > env > 設定ファイル) がすべて違うとき、shadow 診断の
//!    「実効」が**実際に勝つ段**を指すこと (CLI があるのに env を実効と
//!    書いていた誤表示の回帰)。
//! 2. 診断行の形。関係する env 名が無い診断 (CLI が設定ファイルを上書き) は
//!    `[warn] : ...` のような空の区切りを出さない。
//! 3. 空 / 空白だけの env は「未設定」で、食い違いとして報告しない。
//! 4. 非推奨名 (`DENNO_MAX_CTX`) は読まれないので、設定ファイルとの
//!    食い違い診断を出さない (出すと「env が勝つ」と嘘になる)。
//! 5. 不正な env / CLI の整数は、名前・範囲・出所付きの 1 行で非 0 終了し、
//!    パニックしない。clap が型で弾く `--port` は終了コード 2。
//! 6. 秘密名の env / 設定キーは、診断・エラー・`--print-config` のどこにも
//!    値を出さない (sentinel で直接確認)。
//!
//! GPU・ネットワーク・モデル重みには触れない。`--print-config` と、
//! 解決が失敗する経路 (`--strict-env` / 不正値) だけを使うので、
//! サーバーは起動しない。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::diag::{diagnose, Level};
use config::parse_str;

/// 実在の鍵とは無関係な監査用 sentinel。
const SECRETS: [&str; 3] = ["sk-3091-SENTINEL-AAAA", "hf_3091_BBBB", "pw3091CCCC"];

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ------------------------------------------------------------------ 純関数

fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn codes(d: &[config::diag::Diag]) -> Vec<&'static str> {
    d.iter().map(|x| x.code).collect()
}

fn by_code<'a>(
    d: &'a [config::diag::Diag],
    code: &str,
) -> Option<&'a config::diag::Diag> {
    d.iter().find(|x| x.code == code)
}

/// 3 段すべてが違い、CLI が勝つ。env > 設定ファイル の診断が
/// 「実効: env」と書いていたら、実際の解決値と食い違う。
#[test]
fn three_way_conflict_reports_cli_as_effective() {
    let file = parse_str("port = 9001\n", "c.toml").unwrap();
    let env = env_of(&[("DENNO_FLASH_PORT", "9002")]);
    let cli = vec![("port", "9003".to_string())];
    let d = diagnose(&cli, &env, Some(&file));

    let env_over_file = by_code(&d, "config_shadowed_by_env").expect("config_shadowed_by_env");
    assert!(
        env_over_file.message.contains("実効: `9003`"),
        "{}",
        env_over_file.message
    );
    assert!(
        !env_over_file.message.contains("実効: `9002`"),
        "CLI が勝つのに env を実効と表示した: {}",
        env_over_file.message
    );

    let cli_over_env = by_code(&d, "env_shadowed_by_cli").expect("env_shadowed_by_cli");
    assert!(cli_over_env.message.contains("実効: `9003`"), "{}", cli_over_env.message);
    assert!(by_code(&d, "config_shadowed_by_cli").is_none(), "{d:?}");

    // 解決結果そのものも CLI
    let r = config::resolve(&cli, &env, Some(&file)).unwrap();
    assert_eq!(r.string("port").as_deref(), Some("9003"));
}

/// CLI が無ければ env が実効。ここは従来どおり。
#[test]
fn env_over_file_without_cli_reports_env_as_effective() {
    let file = parse_str("port = 9001\n", "c.toml").unwrap();
    let env = env_of(&[("DENNO_FLASH_PORT", "9002")]);
    let d = diagnose(&[], &env, Some(&file));
    let x = by_code(&d, "config_shadowed_by_env").expect("config_shadowed_by_env");
    assert!(x.message.contains("実効: `9002`"), "{}", x.message);
    assert!(by_code(&d, "env_shadowed_by_cli").is_none(), "{d:?}");
}

/// env 名を持たない診断行は空の区切りを出さない (旧: `[warn] : ...`)。
#[test]
fn diag_line_without_env_name_has_no_empty_separator() {
    let file = parse_str("name = 'cfg-name'\n", "c.toml").unwrap();
    let cli = vec![("name", "cli-name".to_string())];
    let d = diagnose(&cli, &BTreeMap::new(), Some(&file));
    let x = by_code(&d, "config_shadowed_by_cli").expect("config_shadowed_by_cli");
    assert!(x.vars.is_empty(), "{:?}", x.vars);
    let line = x.line();
    assert!(line.starts_with("[warn] `name`"), "{line}");
    assert!(!line.contains(": :"), "{line}");
    assert!(!line.starts_with("[warn] :"), "{line}");
}

/// 同じ値なら 3 段が揃っていても食い違いではない。
#[test]
fn identical_values_are_not_conflicts() {
    let file = parse_str("port = 9002\nhost = \"h\"\n", "c.toml").unwrap();
    let env = env_of(&[("DENNO_FLASH_PORT", "9002"), ("DENNO_FLASH_HOST", "h")]);
    let cli = vec![
        ("port", "9002".to_string()),
        ("host", "h".to_string()),
    ];
    let d = diagnose(&cli, &env, Some(&file));
    let shadowed: Vec<_> = d
        .iter()
        .filter(|x| x.code.contains("shadowed"))
        .collect();
    assert!(shadowed.is_empty(), "{shadowed:?}");
}

/// 空 / 空白だけの env は未設定扱い。設定ファイルの値が実効で、食い違いは出ない。
#[test]
fn empty_or_blank_env_is_unset_not_a_conflict() {
    let file = parse_str("port = 9001\n", "c.toml").unwrap();
    for blank in ["", "   ", "\t"] {
        let env = env_of(&[("DENNO_FLASH_PORT", blank)]);
        let d = diagnose(&[], &env, Some(&file));
        assert!(
            by_code(&d, "config_shadowed_by_env").is_none(),
            "blank={blank:?}: {d:?}"
        );
        let r = config::resolve(&[], &env, Some(&file)).unwrap();
        assert_eq!(r.string("port").as_deref(), Some("9001"));
    }
}

/// 非推奨名は解決に使われない。設定ファイルとの食い違い診断を出すと嘘になる。
#[test]
fn deprecated_env_does_not_shadow_config_file() {
    let file = parse_str("max_ctx = 2048\n", "c.toml").unwrap();
    let env = env_of(&[("DENNO_MAX_CTX", "1024")]);
    let d = diagnose(&[], &env, Some(&file));
    assert!(by_code(&d, "env_deprecated").is_some(), "{d:?}");
    assert!(by_code(&d, "config_shadowed_by_env").is_none(), "{d:?}");
    let r = config::resolve(&[], &env, Some(&file)).unwrap();
    assert_eq!(r.string("max_ctx").as_deref(), Some("2048"));
}

/// 不正な env 整数は Error 2 件 (値の検査 + 解決失敗) で、名前・範囲・値を持つ。
#[test]
fn invalid_env_integer_is_reported_with_name_and_range() {
    let env = env_of(&[("DENNO_FLASH_PORT", "http")]);
    let d = diagnose(&[], &env, None);
    let not_int = by_code(&d, "env_not_integer").expect("env_not_integer");
    assert_eq!(not_int.level, Level::Error);
    assert_eq!(not_int.vars, vec!["DENNO_FLASH_PORT".to_string()]);
    assert!(not_int.message.contains("0..=65535"), "{}", not_int.message);
    assert!(not_int.message.contains("`http`"), "{}", not_int.message);

    let resolve_err = by_code(&d, "resolve_error").expect("resolve_error");
    assert_eq!(resolve_err.level, Level::Error);
    assert!(
        resolve_err.message.contains("DENNO_FLASH_PORT"),
        "出所が無い: {}",
        resolve_err.message
    );
}

/// 範囲外の env 整数も同じ形。
#[test]
fn out_of_range_env_integer_is_reported() {
    let env = env_of(&[("DENNO_FLASH_PORT", "70000")]);
    let d = diagnose(&[], &env, None);
    let x = by_code(&d, "env_out_of_range").expect("env_out_of_range");
    assert_eq!(x.level, Level::Error);
    assert!(x.message.contains("0..=65535"), "{}", x.message);
    assert!(x.message.contains("70000"), "{}", x.message);
}

/// 秘密名の env は名前だけ。値 (sentinel) は診断のどこにも出ない。
#[test]
fn secret_named_env_value_never_appears_in_diags() {
    let env = env_of(&[
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_HF_TOKEN", SECRETS[1]),
    ]);
    let d = diagnose(&[], &env, None);
    let all: String = d.iter().map(|x| format!("{}\n", x.line())).collect();
    for s in SECRETS {
        assert!(!all.contains(s), "秘密が漏れた: {s}\n{all}");
    }
    let unknown = d.iter().filter(|x| x.code == "env_unknown").count();
    assert_eq!(unknown, 2, "{d:?}");
    assert!(all.contains("DENNO_API_KEY"), "{all}");
}

/// kv_slots の旧来 0 と設定ファイルの食い違いは、実効 0 と legacy 警告の両方。
#[test]
fn kv_slots_zero_conflict_keeps_effective_value() {
    let file = parse_str("kv_slots = 4\n", "c.toml").unwrap();
    let env = env_of(&[("DENNO_KV_SLOTS", "0")]);
    let d = diagnose(&[], &env, Some(&file));
    let x = by_code(&d, "config_shadowed_by_env").expect("config_shadowed_by_env");
    assert!(x.message.contains("実効: `0`"), "{}", x.message);
    assert!(by_code(&d, "kv_slots_legacy_zero").is_some(), "{d:?}");
}

/// 3 段食い違いでも実効値どうしの矛盾 (max_tokens > max_ctx) は報告する。
#[test]
fn value_conflict_is_reported_alongside_source_conflicts() {
    let file = parse_str("max_ctx = 2048\n", "c.toml").unwrap();
    let env = env_of(&[("DENNO_FLASH_MAX_CTX", "1024")]);
    let cli = vec![("max_tokens", "8192".to_string())];
    let d = diagnose(&cli, &env, Some(&file));
    assert!(by_code(&d, "max_tokens_over_ctx").is_some(), "{d:?}");
    assert!(by_code(&d, "config_shadowed_by_env").is_some(), "{d:?}");
    assert_eq!(
        codes(&d)
            .iter()
            .filter(|c| **c == "max_tokens_over_ctx")
            .count(),
        1
    );
}

// ---------------------------------------------------------------- 実バイナリ

struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno3091_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write file");
        p
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.current_dir(cwd);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_no_panic(o: &Output, what: &str) {
    let e = stderr(o);
    assert!(!e.contains("panicked at"), "{what} panicked:\n{e}");
    assert!(!e.contains("RUST_BACKTRACE"), "{what} panicked:\n{e}");
}

fn assert_no_secret(hay: &str, what: &str) {
    for s in SECRETS {
        assert!(!hay.contains(s), "{what} に秘密が漏れた: {s}\n{hay}");
    }
}

/// `--print-config` の 1 行から (値, 出所) を取る。
fn line_of(out: &str, key: &str) -> Option<(String, String)> {
    for l in out.lines() {
        let l = l.trim_start();
        if let Some(rest) = l.strip_prefix(&format!("{key} = ")) {
            return Some(match rest.split_once("  # source: ") {
                Some((v, s)) => (v.to_string(), s.to_string()),
                None => (rest.to_string(), String::new()),
            });
        }
    }
    None
}

const CONFLICT_FILE: &str = "\
dir = \"/cfg/models\"
host = \"cfg-host\"
port = 9001
kv_slots = 4
";

/// 3 段食い違い: 値と出所が正しく、警告は stderr、stdout は決定的。
#[test]
fn print_config_resolves_three_way_conflict() {
    let tmp = TmpDir::new("threeway");
    let cfg = tmp.write("c.toml", CONFLICT_FILE);
    let cfg_s = cfg.to_str().unwrap();
    let envs = [
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_NAME", "env-name"),
    ];
    let args = [
        "serve-flash",
        "--config",
        cfg_s,
        "--print-config",
        "--dir",
        "/cli/models",
        "--port",
        "9003",
    ];

    let o = denno(tmp.path(), &envs, &args);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_no_panic(&o, "print-config");
    let out = stdout(&o);
    assert_no_secret(&out, "print-config stdout");

    assert_eq!(
        line_of(&out, "dir"),
        Some(("\"/cli/models\"".into(), "cli".into()))
    );
    assert_eq!(
        line_of(&out, "host"),
        Some(("\"env-host\"".into(), "env DENNO_FLASH_HOST".into()))
    );
    assert_eq!(line_of(&out, "port"), Some(("9003".into(), "cli".into())));
    assert_eq!(
        line_of(&out, "name"),
        Some(("\"env-name\"".into(), "env DENNO_FLASH_NAME".into()))
    );
    assert_eq!(
        line_of(&out, "max_ctx"),
        Some(("4096".into(), "default".into()))
    );
    assert_eq!(
        line_of(&out, "kv_slots"),
        Some(("4".into(), format!("config {cfg_s}")))
    );

    let err = stderr(&o);
    assert!(err.contains("[flash] env: [warn]"), "{err}");
    assert!(err.contains("`dir` は CLI が最優先"), "{err}");
    assert!(err.contains("`port` は env > 設定ファイル"), "{err}");
    // 実効は CLI (9003)。env (9002) を実効と書かない。
    assert!(err.contains("実効: `9003`"), "{err}");
    assert!(!err.contains("実効: `9002`"), "{err}");
    // env 名の無い診断に空の区切りを出さない。
    assert!(!err.contains("[warn] : "), "{err}");

    // 2 回目も同じ stdout (決定性)。
    let o2 = denno(tmp.path(), &envs, &args);
    assert_eq!(stdout(&o2), out);
}

/// `--strict-env` は警告 1 件以上で起動を中止し、終了コード 1。
#[test]
fn strict_env_blocks_start_with_nonzero_exit() {
    let tmp = TmpDir::new("strict");
    let cfg = tmp.write("c.toml", CONFLICT_FILE);
    let cfg_s = cfg.to_str().unwrap();
    let envs = [("DENNO_FLASH_PORT", "9002")];
    let o = denno(
        tmp.path(),
        &envs,
        &[
            "serve-flash",
            "--config",
            cfg_s,
            "--strict-env",
            "--dir",
            "/cli/models",
        ],
    );
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert_no_panic(&o, "strict-env");
    let err = stderr(&o);
    assert!(err.contains("--strict-env"), "{err}");
    assert!(err.contains("警告"), "{err}");
    // サーバーは起動していない (待ち受けログが無い)。
    assert!(!err.contains("listening"), "{err}");
}

/// `--strict-env` でも `--print-config` は表示して 0 で終わる (診断だけの用途)。
#[test]
fn strict_env_with_print_config_exits_zero() {
    let tmp = TmpDir::new("strictpc");
    let cfg = tmp.write("c.toml", CONFLICT_FILE);
    let cfg_s = cfg.to_str().unwrap();
    let o = denno(
        tmp.path(),
        &[("DENNO_FLASH_PORT", "9002")],
        &[
            "serve-flash",
            "--config",
            cfg_s,
            "--strict-env",
            "--print-config",
        ],
    );
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_no_panic(&o, "strict-env --print-config");
    assert!(stderr(&o).contains("[warn]"), "{}", stderr(&o));
    assert!(line_of(&stdout(&o), "port").is_some(), "{}", stdout(&o));
}

/// 不正な env 整数は 1 行で理由を出して終了コード 1、stdout は空。
#[test]
fn invalid_env_integer_exits_one_with_clean_stdout() {
    let tmp = TmpDir::new("badenv");
    let cfg = tmp.write("c.toml", "port = 9001\n");
    let cfg_s = cfg.to_str().unwrap();
    let o = denno(
        tmp.path(),
        &[("DENNO_FLASH_PORT", "http")],
        &["serve-flash", "--config", cfg_s, "--print-config"],
    );
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert_no_panic(&o, "invalid env int");
    assert_eq!(stdout(&o), "", "失敗時に設定を出した");
    let err = stderr(&o);
    assert!(err.contains("DENNO_FLASH_PORT"), "{err}");
    assert!(err.contains("0..=65535"), "{err}");
    assert!(err.contains("`http`"), "{err}");
}

/// 範囲外の CLI 値は解決段で弾かれ、出所 `cli` 付きで終了コード 1。
#[test]
fn out_of_range_cli_value_exits_one() {
    let tmp = TmpDir::new("badcli");
    let o = denno(
        tmp.path(),
        &[],
        &["serve-flash", "--print-config", "--max-ctx", "0"],
    );
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert_no_panic(&o, "bad cli value");
    let err = stderr(&o);
    assert!(err.contains("max_ctx"), "{err}");
    assert!(err.contains("1..=4294967295"), "{err}");
    assert!(err.contains("cli"), "{err}");
    assert_eq!(stdout(&o), "");
}

/// clap の型 (u16) で弾かれる `--port` は終了コード 2。解決段の 1 と混ざらない。
#[test]
fn invalid_port_flag_is_clap_error_exit_two() {
    let tmp = TmpDir::new("clap");
    let o = denno(
        tmp.path(),
        &[],
        &["serve-flash", "--print-config", "--port", "70000"],
    );
    assert_eq!(o.status.code(), Some(2), "{}", stderr(&o));
    assert_no_panic(&o, "clap port");
    let err = stderr(&o);
    assert!(err.contains("invalid value"), "{err}");
    assert!(err.contains("--port"), "{err}");
}

/// 秘密名の設定キー: 値が構文エラーでも、未知キーでも値を出さない。
/// 構文エラーは行番号と `<redacted>` を出し、未知キーはキー名を出す。
#[test]
fn secret_config_keys_are_redacted_on_error() {
    let tmp = TmpDir::new("secretcfg");
    for (tag, body, expect_key, expect_redacted) in [
        ("syntax", format!("api_key = {}\n", SECRETS[0]), None, true),
        (
            "unknown",
            format!("hf_token = \"{}\"\n", SECRETS[1]),
            Some("hf_token"),
            false,
        ),
        (
            "db",
            format!("db-password = '{}'\n", SECRETS[2]),
            Some("db-password"),
            false,
        ),
    ] {
        let cfg = tmp.write(&format!("{tag}.toml"), &body);
        let cfg_s = cfg.to_str().unwrap();
        let o = denno(
            tmp.path(),
            &[],
            &["serve-flash", "--config", cfg_s, "--print-config"],
        );
        assert_eq!(o.status.code(), Some(1), "{tag}: {}", stderr(&o));
        assert_no_panic(&o, tag);
        let all = format!("{}{}", stdout(&o), stderr(&o));
        assert_no_secret(&all, tag);
        if expect_redacted {
            assert!(all.contains("<redacted>"), "{tag}: 伏せ字が無い\n{all}");
        }
        if let Some(k) = expect_key {
            assert!(all.contains(k), "{tag}: キー名が出ない\n{all}");
        }
        assert!(all.contains(":1:"), "{tag}: 行番号が出ない\n{all}");
    }
}

/// 食い違い経路のどこにも秘密値が混ざらない (env の秘密名 + 通常の衝突)。
#[test]
fn conflict_paths_never_leak_secret_values() {
    let tmp = TmpDir::new("leak");
    let cfg = tmp.write("c.toml", "port = 9001\nhost = \"cfg-host\"\n");
    let cfg_s = cfg.to_str().unwrap();
    let envs = [
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_HF_TOKEN", SECRETS[1]),
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_HOST", "env-host"),
    ];
    let o = denno(
        tmp.path(),
        &envs,
        &[
            "serve-flash",
            "--config",
            cfg_s,
            "--print-config",
            "--port",
            "9003",
        ],
    );
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_no_panic(&o, "leak matrix");
    let all = format!("{}{}", stdout(&o), stderr(&o));
    assert_no_secret(&all, "conflict matrix");
    assert!(!all.contains("/home/"), "ホストのホームパスが漏れた\n{all}");
}

/// 大小の取り違え env は「読まれない」と案内し、値の解決は変えない。
#[test]
fn lowercase_env_is_reported_and_ignored() {
    let tmp = TmpDir::new("case");
    let o = denno(
        tmp.path(),
        &[("denno_flash_port", "9999")],
        &["serve-flash", "--print-config"],
    );
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let err = stderr(&o);
    assert!(err.contains("DENNO_FLASH_PORT"), "{err}");
    assert!(err.contains("大文字小文字"), "{err}");
    assert_eq!(
        line_of(&stdout(&o), "port"),
        Some(("8098".into(), "default".into()))
    );
}
