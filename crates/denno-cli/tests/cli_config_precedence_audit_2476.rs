//! task 2476: `serve-flash` の設定解決 (`src/config.rs`) の解決順と秘密伏せ字の監査。
//!
//! 固定する契約:
//!
//! 1. **解決順は全 10 キーで `CLI > env > 設定ファイル > 既定値`**。
//!    4 段を 1 段ずつ落として、値と出所 (`Slot::source` / `Slot::detail` /
//!    `origin_label()`) が期待どおりに切り替わることを見る。
//! 2. **既定値は最下段**。設定ファイルに無いキーだけが既定値に落ち、
//!    既定値を持たないキーは `None` のまま (空文字で埋めない)。
//! 3. **空の env は未設定**。`DENNO_FLASH_HOST=` / 空白だけは次の段に落ちる。
//! 4. **整数の型・範囲は出所に依らず同じ**。ファイル・env・CLI のどこ由来でも
//!    同じ min..=max で弾き、エラーにキー名と出所を残す。
//! 5. **解析エラーは秘密値を echo しない**。秘密名のキーは値が `<redacted>` に
//!    なり、`=` の無い行 (キーと値の境目が無い) も行ごと伏せる。
//!    秘密でない行は誤字の手掛かりとして従来どおり出す (伏せすぎない)。
//! 6. **`--print-config` は既知の 10 キー以外を出さない**。秘密名の env は
//!    診断に名前だけが残り、値は stdout / stderr のどちらにも出ない。
//!
//! denno-cli は bin クレートなので、既存の `config_906.rs` / `config_precedence_1549.rs`
//! と同じく `#[path]` で `src/config.rs` を読み、CLI 側は `CARGO_BIN_EXE_denno` で
//! 確かめる。GPU・ネットワーク・モデルファイルには触れない。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{default_value, env_var, parse_str, resolve, Source, KEYS};

const U32_MAX: u64 = u32::MAX as u64;

/// 整数キーとその範囲 (src/config.rs の `SPEC` と一致させる)。
const INT_KEYS: [(&str, u64, u64); 4] = [
    ("port", 0, 65535),
    ("max_ctx", 1, U32_MAX),
    ("max_tokens", 1, U32_MAX),
    ("kv_slots", 0, 8),
];

/// 監査用のダミー秘密値。実在の鍵とは無関係。
const SECRETS: [&str; 4] = ["tokZZZ42", "hunter2ZZZ", "BearerZZZvalue", "pwZZZ9001"];

/// 全 10 キーを設定ファイルに書いた本文。
const FILE_BODY: &str = "\
dir = \"/cfg/models\"
host = \"cfg-host\"
port = 9001
max_ctx = 2048
name = \"cfg-name\"
max_tokens = 256
mtp_path = \"/cfg/mtp.bin\"
kv_slots = 3
steer_recipe = \"/cfg/recipe.json\"
vram_budget = \"12000\"
";

/// 設定ファイル段の期待値 (`KEYS` 順、`Value::as_text()` の形)。
const FILE_VALUES: [&str; 10] = [
    "/cfg/models",
    "cfg-host",
    "9001",
    "2048",
    "cfg-name",
    "256",
    "/cfg/mtp.bin",
    "3",
    "/cfg/recipe.json",
    "12000",
];

/// env 段の期待値 (`KEYS` 順)。
const ENV_VALUES: [&str; 10] = [
    "/env/models",
    "env-host",
    "9002",
    "1024",
    "env-name",
    "64",
    "/env/mtp.bin",
    "2",
    "/env/recipe.json",
    "auto",
];

/// CLI 段の期待値 (`KEYS` 順)。
const CLI_VALUES: [&str; 10] = [
    "/cli/models",
    "cli-host",
    "9003",
    "512",
    "cli-name",
    "128",
    "/cli/mtp.bin",
    "1",
    "/cli/recipe.json",
    "20000",
];

fn env_all() -> BTreeMap<String, String> {
    KEYS.iter()
        .zip(ENV_VALUES)
        .map(|(key, value)| (env_var(key).expect("env 名").to_string(), value.to_string()))
        .collect()
}

fn cli_all() -> Vec<(&'static str, String)> {
    KEYS.iter()
        .zip(CLI_VALUES)
        .map(|(key, value)| (*key, value.to_string()))
        .collect()
}

fn file_config() -> config::FileConfig {
    parse_str(FILE_BODY, "audit.toml").expect("監査用の設定ファイルは妥当")
}

// ------------------------------------------------------------ 純関数: 解決順

#[test]
fn precedence_matrix_covers_all_keys() {
    let file = file_config();
    let env = env_all();
    let cli = cli_all();

    // 1. CLI が最優先。env / ファイルに値があっても CLI が勝つ。
    let r = resolve(&cli, &env, Some(&file)).unwrap();
    for (i, key) in KEYS.iter().enumerate() {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot が無い"));
        assert_eq!(slot.source, Source::Cli, "{key}: 出所が cli でない");
        assert_eq!(slot.value, CLI_VALUES[i], "{key}: CLI 値でない");
        assert_eq!(slot.detail, "", "{key}: cli の detail は空のはず");
        assert_eq!(slot.origin_label(), "cli", "{key}");
    }

    // 2. CLI を落とすと env。detail は env 名。
    let r = resolve(&[], &env, Some(&file)).unwrap();
    for (i, key) in KEYS.iter().enumerate() {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot が無い"));
        let env_name = env_var(key).unwrap();
        assert_eq!(slot.source, Source::Env, "{key}: 出所が env でない");
        assert_eq!(slot.value, ENV_VALUES[i], "{key}: env 値でない");
        assert_eq!(slot.detail, env_name, "{key}: detail が env 名でない");
        assert_eq!(slot.origin_label(), format!("env {env_name}"), "{key}");
    }

    // 3. env も落とすと設定ファイル。detail はファイルの origin。
    let r = resolve(&[], &BTreeMap::new(), Some(&file)).unwrap();
    for (i, key) in KEYS.iter().enumerate() {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot が無い"));
        assert_eq!(slot.source, Source::Config, "{key}: 出所が config でない");
        assert_eq!(slot.value, FILE_VALUES[i], "{key}: ファイル値でない");
        assert_eq!(slot.detail, "audit.toml", "{key}: detail がパスでない");
        assert_eq!(slot.origin_label(), "config audit.toml", "{key}");
    }
}

#[test]
fn defaults_are_the_lowest_layer() {
    let r = resolve(&[], &BTreeMap::new(), None).unwrap();

    // 既定値を持つ 5 キーだけが default に落ちる。
    for key in KEYS {
        match default_value(key) {
            Some(expected) => {
                let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot が無い"));
                assert_eq!(slot.source, Source::Default, "{key}: default でない");
                assert_eq!(slot.value, expected, "{key}: 既定値が違う");
                assert_eq!(slot.detail, "", "{key}: default の detail は空のはず");
                assert_eq!(slot.origin_label(), "default", "{key}");
            }
            None => {
                assert!(r.slot(key).is_none(), "{key}: 既定値が無いのに slot がある");
                assert!(r.string(key).is_none(), "{key}: 値が生えた");
            }
        }
    }

    // 既定値を持つキーの集合を固定する (SPEC の増減を検知する)。
    let with_default: Vec<&str> = KEYS
        .iter()
        .copied()
        .filter(|k| default_value(k).is_some())
        .collect();
    assert_eq!(
        with_default,
        ["host", "port", "max_ctx", "name", "max_tokens"]
    );
}

#[test]
fn empty_env_falls_through_to_config_then_default() {
    let file = parse_str("host = \"cfg-host\"\n", "audit.toml").unwrap();

    for blank in ["", "   ", "\t"] {
        let env: BTreeMap<String, String> = [("DENNO_FLASH_HOST".to_string(), blank.to_string())]
            .into_iter()
            .collect();
        let r = resolve(&[], &env, Some(&file)).unwrap();
        assert_eq!(r.source("host"), Some(Source::Config), "{blank:?}");
        assert_eq!(r.string("host").as_deref(), Some("cfg-host"), "{blank:?}");

        // ファイルも無ければ既定値まで落ちる。
        let r = resolve(&[], &env, None).unwrap();
        assert_eq!(r.source("host"), Some(Source::Default), "{blank:?}");
        assert_eq!(r.string("host").as_deref(), Some("127.0.0.1"), "{blank:?}");
    }
}

#[test]
fn integer_range_is_enforced_identically_at_every_layer() {
    for (key, min, max) in INT_KEYS {
        let too_big = (max + 1).to_string();
        let too_small = min.saturating_sub(1);

        // 設定ファイル段: 解析時に弾く (行番号 + 範囲)。
        let e = parse_str(&format!("{key} = {too_big}\n"), "audit.toml").unwrap_err();
        assert!(e.contains(key), "{key}: キー名が無い: {e}");
        assert!(
            e.contains(&format!("{min}..={max}")),
            "{key}: 範囲が無い: {e}"
        );
        assert!(e.contains("audit.toml:1"), "{key}: 行番号が無い: {e}");

        // env 段: 解決時に弾く (出所 = env 名)。
        let env_name = env_var(key).unwrap();
        let env: BTreeMap<String, String> = [(env_name.to_string(), too_big.clone())]
            .into_iter()
            .collect();
        let e = resolve(&[], &env, None).unwrap_err();
        assert!(e.contains(key), "{key}: キー名が無い: {e}");
        assert!(
            e.contains(&format!("{min}..={max}")),
            "{key}: 範囲が無い: {e}"
        );
        assert!(e.contains(env_name), "{key}: 出所 (env 名) が無い: {e}");

        // CLI 段: 同じ範囲で弾く (出所 = cli)。
        let cli = vec![(key, too_big)];
        let e = resolve(&cli, &BTreeMap::new(), None).unwrap_err();
        assert!(e.contains(key), "{key}: キー名が無い: {e}");
        assert!(
            e.contains(&format!("{min}..={max}")),
            "{key}: 範囲が無い: {e}"
        );
        assert!(e.contains("出所: cli"), "{key}: 出所が cli でない: {e}");

        // 下限割れも同じ (min == 0 のキーは負値で見る)。
        if min > 0 {
            let body = format!("{key} = {too_small}\n");
            let e = parse_str(&body, "audit.toml").unwrap_err();
            assert!(e.contains(&format!("{min}..={max}")), "{key}: {e}");
        }
    }
}

// ------------------------------------------------- 純関数: 解析エラーの秘密伏せ字

#[test]
fn missing_equal_sign_does_not_echo_secret_values() {
    // `=` の無い行はキーと値の境目が分からない。秘密名らしい語を含む行は
    // 行ごと伏せる (fail-closed)。
    let cases = [
        ("api_key tokZZZ42\n", "api_key"),
        ("x-api-key BearerZZZvalue\n", "x-api-key"),
        ("DENNO_HF_TOKEN hunter2ZZZ\n", "DENNO_HF_TOKEN"),
    ];
    for (body, key) in cases {
        let e = parse_str(body, "audit.toml").unwrap_err();
        assert!(
            e.contains("形になっていない"),
            "{key}: エラー種別が違う: {e}"
        );
        assert!(e.contains("audit.toml:1"), "{key}: 行番号が無い: {e}");
        for secret in SECRETS {
            assert!(!e.contains(secret), "{key}: 秘密 {secret} が漏れた: {e}");
        }
        assert!(e.contains("<redacted>"), "{key}: 伏せ字が無い: {e}");
    }
}

#[test]
fn parse_errors_redact_secret_values_on_other_paths() {
    // 引用符なし / 閉じた文字列の後ろの余分な文字 / 未知キー / セクション。
    let cases = [
        ("api_key = tokZZZ42\n", "未対応"),
        ("x-api-key = BearerZZZvalue\n", "未対応"),
        ("api_key = 'x' hunter2ZZZ\n", "余分な文字"),
        ("x-api-key = \"x\" pwZZZ9001\n", "余分な文字"),
    ];
    for (body, marker) in cases {
        let e = parse_str(body, "audit.toml").unwrap_err();
        assert!(e.contains(marker), "{body:?}: {marker} が無い: {e}");
        for secret in SECRETS {
            assert!(!e.contains(secret), "{body:?}: 秘密 {secret} が漏れた: {e}");
        }
    }

    // 未知キー (引用符付きの秘密値): 名前だけを出し、値は出さない。
    let e = parse_str("api_key = \"hunter2ZZZ\"\n", "audit.toml").unwrap_err();
    assert!(e.contains("未知のキー `api_key`"), "{e}");
    for secret in SECRETS {
        assert!(!e.contains(secret), "未知キー: 秘密 {secret} が漏れた: {e}");
    }

    // セクション行は値を含まない (行番号だけ)。
    let e = parse_str("[api_key]\n", "audit.toml").unwrap_err();
    assert!(e.contains("セクション"), "{e}");
    for secret in SECRETS {
        assert!(
            !e.contains(secret),
            "セクション: 秘密 {secret} が漏れた: {e}"
        );
    }

    // 重複キーは行番号だけを出し、値は出さない。
    let e = parse_str("port = 1\nport = 2\n", "audit.toml").unwrap_err();
    assert!(e.contains("重複"), "{e}");
    assert!(e.contains("audit.toml:2"), "{e}");
    assert!(!e.contains("`1`") && !e.contains("`2`"), "値が漏れた: {e}");
}

#[test]
fn non_secret_parse_error_still_shows_the_line() {
    // 伏せすぎない: 秘密名でない行は誤字の手掛かりとしてそのまま出す。
    let e = parse_str("host 127.0.0.1\n", "audit.toml").unwrap_err();
    assert!(e.contains("形になっていない"), "{e}");
    assert!(e.contains("`host 127.0.0.1`"), "{e}");
    assert!(!e.contains("<redacted>"), "{e}");
}

// ------------------------------------------------------------ 実バイナリ

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。Drop で丸ごと消す。
struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("denno2476_{}_{}_{}", tag, std::process::id(), n));
        std::fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write config");
        p
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// ホストの env に左右されないよう空にして起動する。
fn denno(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.current_dir(cwd);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("denno を起動できない")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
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
            let (value, src) = match rest.split_once("  # source: ") {
                Some((v, s)) => (v.to_string(), s.to_string()),
                None => (rest.to_string(), String::new()),
            };
            return Some((value, src));
        }
    }
    None
}

#[test]
fn print_config_emits_only_known_keys_and_no_secret() {
    let td = TmpDir::new("pc");
    let envs = [
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_HF_TOKEN", SECRETS[1]),
        ("DENNO_X-API-KEY", SECRETS[2]),
        ("DENNO_DB_PASSWORD", SECRETS[3]),
    ];

    let o = denno(td.path(), &envs, &["serve-flash", "--print-config"]);
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr(&o));
    let out = stdout(&o);
    let err = stderr(&o);

    // stdout は既知の 10 キーだけ。未知の秘密名が設定行として混ざらない。
    for l in out.lines() {
        if l.starts_with('#') {
            continue;
        }
        let key = l.split(" = ").next().unwrap_or("");
        assert!(
            KEYS.contains(&key),
            "print-config に未知のキー行がある: {l:?}\n{out}"
        );
    }
    for key in KEYS {
        assert!(
            line_of(&out, key).is_some() || out.contains(&format!("# {key} = <unset>")),
            "{key} が print-config に無い:\n{out}"
        );
    }

    // 秘密値は stdout / stderr のどちらにも出ない。診断は名前だけを残す。
    assert_no_secret(&out, "print-config stdout");
    assert_no_secret(&err, "print-config stderr");
    for (name, _) in envs {
        assert!(err.contains(name), "診断に {name} が無い:\n{err}");
    }
}

#[test]
fn print_config_precedence_wiring_cli_over_env_over_file_over_default() {
    let td = TmpDir::new("wire");
    let cfg = td.write(
        "flash.toml",
        "port = 9001\nhost = \"cfg-host\"\nname = \"cfg-name\"\nmax_ctx = 1024\n",
    );
    let envs = [
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_HOST", "env-host"),
        // name はファイルだけ (env なし)
        ("DENNO_FLASH_MAX_TOKENS", "77"),
    ];
    let o = denno(
        td.path(),
        &envs,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().expect("utf8 path"),
            "--port",
            "9003",
            "--name",
            "cli-name",
        ],
    );
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr(&o));
    let out = stdout(&o);
    let src = format!("config {}", cfg.display());

    // CLI > env > file
    assert_eq!(
        line_of(&out, "port"),
        Some(("9003".to_string(), "cli".to_string())),
        "{out}"
    );
    assert_eq!(
        line_of(&out, "name"),
        Some(("\"cli-name\"".to_string(), "cli".to_string())),
        "{out}"
    );
    // env > file
    assert_eq!(
        line_of(&out, "host"),
        Some((
            "\"env-host\"".to_string(),
            "env DENNO_FLASH_HOST".to_string()
        )),
        "{out}"
    );
    // file > default
    assert_eq!(
        line_of(&out, "max_ctx"),
        Some(("1024".to_string(), src.clone())),
        "{out}"
    );
    // env > default
    assert_eq!(
        line_of(&out, "max_tokens"),
        Some(("77".to_string(), "env DENNO_FLASH_MAX_TOKENS".to_string())),
        "{out}"
    );
    // default
    assert_eq!(
        line_of(&out, "max_tokens").is_some(),
        true,
        "max_tokens が無い:\n{out}"
    );
    // 既定値を持たないキーは <unset> のまま (空文字で埋めない)。
    assert!(out.contains("# mtp_path = <unset>"), "{out}");
    assert!(out.contains("# dir = <unset>"), "{out}");
}

#[test]
fn config_parse_error_through_binary_does_not_echo_secret() {
    let td = TmpDir::new("cfg_err");
    // `=` を忘れた行。値はキー無しで書かれるため、行ごと伏せる必要がある。
    let p = td.write("bad.toml", "api_key tokZZZ42\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--config",
            p.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_eq!(o.status.code(), Some(1), "stderr=\n{}", stderr(&o));
    assert_eq!(stdout(&o), "", "解析エラーで stdout に出た");
    let err = stderr(&o);
    assert!(err.contains("bad.toml:1"), "{err}");
    assert!(err.contains("形になっていない"), "{err}");
    assert_no_secret(&err, "config parse error stderr");
}
