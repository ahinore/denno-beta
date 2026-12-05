//! task 4284: `denno-cli` の設定優先順位 (CLI > env > 設定ファイル > 既定値)、
//! 不正な数値の早期拒否、設定ファイル失敗、秘密の伏せ字の監査。
//!
//! 既存スイート (`cli_args_contract_4079` / `config_security_4189` /
//! `cli_config_precedence_2754`) と重ならない角度だけを固定する:
//!
//! 1. 純関数 `config::resolve` で 4 段の切り替わりを host / port / max_ctx /
//!    max_tokens / name / dir / mtp_path / steer_recipe について確認する。
//! 2. 空・空白だけの env は「未設定」で、設定ファイル / 既定値に落ちる。
//! 3. 不正な整数 (範囲外 / 小数 / 負数 / 0) は出所 (CLI フラグ名 / env 名) を
//!    出して拒否される。
//! 4. 未知キーの**未クォート値**も `<redacted>` にする (task 4284 の修正)。
//!    既知キーの型違いは直す手掛かりとして値を残す。
//! 5. 実バイナリで `--port 99999` / `--max-ctx 0` / `--max-tokens -5` /
//!    `--kv-slots 9` がモデルを読む前に非 0 で止まり、panic しない。
//! 6. `--temperature NaN|-1`、`--top-p`、`--no-repeat-ngram-size 1` も非 0。
//! 7. `--port 0` は SPEC の「OS 任せ」契約どおり受理する (既存挙動を壊さない)。
//! 8. 実バイナリの CLI > env > 設定ファイルの 3 段を `--print-config` で確認。
//! 9. 不在 / ディレクトリ / 非 UTF-8 / JSON 風 / `=` 無し / 未知キー / 範囲外 /
//!    i64 超えの設定ファイルは終了 1 で、パスと理由を出す。
//! 10. 非 UTF-8 の env 値でも panic しない (task 4189 の回帰を別経路で確認)。
//! 11. 秘密 sentinel が CLI / env / 設定ファイルのどの経路でも stdout / stderr に
//!     出ない。
//!
//! CPU のみ。GPU・ネットワーク・実モデル・待ち受けソケットは使わない。
//! `--print-config` は解決結果を出すだけでサーバーを起動しない。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{parse_str, resolve, Source, KEYS};

/// 監査用 sentinel。実在の鍵とは無関係。
const SECRETS: [&str; 6] = [
    "sk-4284-FILELEAK",
    "sk-4284-QUOTED",
    "sk-4284-ENVKEY",
    "Bearer-4284-ENVTOKEN",
    "sk-4284-CLIFLAG",
    "pw4284SECRET",
];

/// 未キャッシュの repo (実モデルを読ませないための停止点)。
const UNCACHED: &str = "task4284/not-cached";

const CLAP_ERROR: i32 = 2;
const RUNTIME_ERROR: i32 = 1;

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
            "denno4284_{}_{}_{}_{}",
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

    fn write_bytes(&self, name: &str, body: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).expect("write temp bytes");
        p
    }

    fn subdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("create subdir");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn denno_os(t: &TempDir, args: &[&str], envs: &[(&OsStr, &OsStr)]) -> Output {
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
    cmd.stdin(Stdio::null());
    cmd.output().expect("spawn denno")
}

fn denno(t: &TempDir, args: &[&str], envs: &[(&str, &str)]) -> Output {
    let env_os: Vec<(&OsStr, &OsStr)> = envs
        .iter()
        .map(|(k, v)| (OsStr::new(*k), OsStr::new(*v)))
        .collect();
    denno_os(t, args, &env_os)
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
    assert_ne!(o.status.code(), Some(101), "{ctx} panicked (101):\n{err}");
    assert!(!err.contains("panicked at"), "{ctx} panicked:\n{err}");
    assert!(
        !err.contains("RUST_BACKTRACE"),
        "{ctx} に backtrace 案内が出た:\n{err}"
    );
}

/// 非 0 で終わり、stdout が空で、stderr に needle を含むこと。
fn assert_clean_failure(o: &Output, ctx: &str, code: i32, needles: &[&str]) -> String {
    assert_no_panic(o, ctx);
    assert_eq!(o.status.code(), Some(code), "{ctx}: stderr=\n{}", stderr(o));
    let err = stderr(o);
    assert!(!err.trim().is_empty(), "{ctx}: stderr が空");
    assert!(stdout(o).is_empty(), "{ctx}: 失敗時に stdout が非空");
    for needle in needles {
        assert!(err.contains(needle), "{ctx}: `{needle}` が stderr に無い:\n{err}");
    }
    err
}

fn assert_no_secret(hay: &str, ctx: &str) {
    for s in SECRETS {
        assert!(!hay.contains(s), "{ctx} に秘密が漏れた: {s}\n{hay}");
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

fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. 4 段の優先順位 (純関数)
// ---------------------------------------------------------------------------

#[test]
fn precedence_matrix_covers_core_keys() {
    let file = parse_str(
        "host = \"cfg-host\"\nport = 9100\nmax_ctx = 2048\nname = \"cfg-name\"\nmax_tokens = 256\n",
        "audit4284.toml",
    )
    .expect("valid config");
    let env = env_of(&[
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_PORT", "9200"),
        ("DENNO_FLASH_MAX_CTX", "1024"),
        ("DENNO_FLASH_NAME", "env-name"),
        ("DENNO_FLASH_MAX_TOKENS", "128"),
    ]);
    let cli = vec![
        ("port", "9300".to_string()),
        ("max_ctx", "512".to_string()),
    ];

    let r = resolve(&cli, &env, Some(&file)).expect("resolve");
    // CLI が最優先
    assert_eq!(r.string("port").as_deref(), Some("9300"));
    assert_eq!(r.source("port"), Some(Source::Cli));
    assert_eq!(r.string("max_ctx").as_deref(), Some("512"));
    assert_eq!(r.source("max_ctx"), Some(Source::Cli));
    // env が設定ファイルに勝つ
    assert_eq!(r.string("host").as_deref(), Some("env-host"));
    assert_eq!(r.source("host"), Some(Source::Env));
    assert_eq!(r.string("name").as_deref(), Some("env-name"));
    assert_eq!(r.source("name"), Some(Source::Env));
    assert_eq!(r.string("max_tokens").as_deref(), Some("128"));
    assert_eq!(r.source("max_tokens"), Some(Source::Env));

    // env を外すと設定ファイル
    let r = resolve(&[], &BTreeMap::new(), Some(&file)).expect("resolve file");
    assert_eq!(r.string("port").as_deref(), Some("9100"));
    assert_eq!(r.source("port"), Some(Source::Config));
    assert_eq!(r.string("host").as_deref(), Some("cfg-host"));
    assert_eq!(r.source("host"), Some(Source::Config));
    assert_eq!(r.string("name").as_deref(), Some("cfg-name"));
    assert_eq!(r.source("name"), Some(Source::Config));
    assert_eq!(r.string("max_tokens").as_deref(), Some("256"));
    assert_eq!(r.source("max_tokens"), Some(Source::Config));

    // 何も無ければ既定値
    let r = resolve(&[], &BTreeMap::new(), None).expect("resolve defaults");
    assert_eq!(r.string("host").as_deref(), Some("127.0.0.1"));
    assert_eq!(r.source("host"), Some(Source::Default));
    assert_eq!(r.string("port").as_deref(), Some("8098"));
    assert_eq!(r.source("port"), Some(Source::Default));
    assert_eq!(r.string("max_ctx").as_deref(), Some("4096"));
    assert_eq!(r.source("max_ctx"), Some(Source::Default));
    assert_eq!(r.string("name").as_deref(), Some("qwen3.8-flash-next"));
    assert_eq!(r.source("name"), Some(Source::Default));
    assert_eq!(r.string("max_tokens").as_deref(), Some("512"));
    assert_eq!(r.source("max_tokens"), Some(Source::Default));
    assert_eq!(r.string("dir"), None);
}

#[test]
fn empty_or_whitespace_env_falls_back_to_file_then_default() {
    let file = parse_str("port = 9100\nhost = \"cfg-host\"\n", "empty-env.toml").expect("config");
    let env = env_of(&[
        ("DENNO_FLASH_PORT", "   "),
        ("DENNO_FLASH_HOST", ""),
        ("DENNO_FLASH_MAX_TOKENS", "\t"),
    ]);
    let r = resolve(&[], &env, Some(&file)).expect("resolve");
    assert_eq!(r.string("port").as_deref(), Some("9100"));
    assert_eq!(r.source("port"), Some(Source::Config));
    assert_eq!(r.string("host").as_deref(), Some("cfg-host"));
    assert_eq!(r.source("host"), Some(Source::Config));
    // 設定ファイルにも無いキーは既定値
    assert_eq!(r.string("max_tokens").as_deref(), Some("512"));
    assert_eq!(r.source("max_tokens"), Some(Source::Default));
}

#[test]
fn path_keys_precedence_is_independent_per_key() {
    let file = parse_str(
        "dir = \"/cfg/models\"\nmtp_path = \"/cfg/mtp.bin\"\nsteer_recipe = \"/cfg/r.json\"\n",
        "paths.toml",
    )
    .expect("config");
    let env = env_of(&[
        ("DENNO_FLASH_DIR", "/env/models"),
        ("DENNO_MTP_PATH", "/env/mtp.bin"),
        ("DENNO_STEER_RECIPE", "/env/r.json"),
    ]);
    let cli = vec![("dir", "/cli/models".to_string())];

    let r = resolve(&cli, &env, Some(&file)).expect("resolve");
    assert_eq!(r.path("dir"), Some(PathBuf::from("/cli/models")));
    assert_eq!(r.source("dir"), Some(Source::Cli));
    assert_eq!(r.path("mtp_path"), Some(PathBuf::from("/env/mtp.bin")));
    assert_eq!(r.source("mtp_path"), Some(Source::Env));
    assert_eq!(r.path("steer_recipe"), Some(PathBuf::from("/env/r.json")));
    assert_eq!(r.source("steer_recipe"), Some(Source::Env));
}

#[test]
fn invalid_integer_sources_name_their_origin() {
    for (key, name, value, needle) in [
        ("port", "DENNO_FLASH_PORT", "70000", "DENNO_FLASH_PORT"),
        (
            "max_tokens",
            "DENNO_FLASH_MAX_TOKENS",
            "1.5",
            "DENNO_FLASH_MAX_TOKENS",
        ),
        ("kv_slots", "DENNO_KV_SLOTS", "9", "DENNO_KV_SLOTS"),
    ] {
        let env = env_of(&[(name, value)]);
        let e = resolve(&[], &env, None).expect_err(key);
        assert!(e.contains(needle), "{key}: {e}");
        assert!(e.contains("出所"), "{key}: {e}");
    }

    for (key, value, needle) in [
        ("max_ctx", "0", "--max-ctx"),
        ("max_tokens", "0", "--max-tokens"),
        ("kv_slots", "9", "--kv-slots"),
        ("port", "abc", "--port"),
    ] {
        let cli = vec![(key, value.to_string())];
        let e = resolve(&cli, &BTreeMap::new(), None).expect_err(key);
        assert!(e.contains(needle), "{key}: {e}");
        assert!(e.contains("cli"), "{key}: {e}");
    }
}

// ---------------------------------------------------------------------------
// 2. 未知キー / 秘密の伏せ字 (純関数)
// ---------------------------------------------------------------------------

#[test]
fn unknown_key_unquoted_value_is_redacted() {
    let cases = [
        "foo = sk-4284-FILELEAK\n",
        "foo = \"x\" sk-4284-FILELEAK\n",
        "api_key = sk-4284-FILELEAK\n",
        "bearer_token = sk-4284-FILELEAK\n",
        "client_secret = sk-4284-FILELEAK\n",
        "x-api-key = Bearer-4284-ENVTOKEN\n",
    ];
    for body in cases {
        let e = parse_str(body, "redact4284.toml").expect_err(body);
        assert!(
            e.contains("<redacted>"),
            "{body:?}: 未知キーの値が伏されていない: {e}"
        );
        assert!(
            !e.contains("sk-4284-FILELEAK") && !e.contains("Bearer-4284-ENVTOKEN"),
            "{body:?}: sentinel が漏れた: {e}"
        );
        assert!(
            e.contains("未知のキー") || e.contains("未対応") || e.contains("余分な文字"),
            "{body:?}: 期待した種別のエラーでない: {e}"
        );
    }
}

#[test]
fn unknown_key_with_valid_quoted_value_shows_name_only() {
    for body in [
        "api_key = \"sk-4284-QUOTED\"\n",
        "foo = \"sk-4284-QUOTED\"\n",
    ] {
        let e = parse_str(body, "unknown4284.toml").expect_err(body);
        assert!(e.contains("未知のキー"), "{body:?}: {e}");
        assert!(!e.contains("sk-4284-QUOTED"), "{body:?}: 値が漏れた: {e}");
    }
}

#[test]
fn known_key_type_error_keeps_value_for_actionability() {
    // 修正が広がりすぎて既知キーの診断まで伏せていないこと。
    let e = parse_str("max_tokens = \"not-a-number\"\n", "known4284.toml").expect_err("max_tokens");
    assert!(e.contains("`max_tokens` は整数"), "{e}");
    assert!(e.contains("not-a-number"), "既知キーの値が伏せられた: {e}");
    assert!(!e.contains("<redacted>"), "{e}");

    let e = parse_str("max_ctx = 2048.5\n", "known4284.toml").expect_err("max_ctx");
    assert!(e.contains("2048.5"), "既知キーの値が伏せられた: {e}");
    assert!(!e.contains("<redacted>"), "{e}");
}

#[test]
fn malformed_config_forms_are_clean_errors() {
    let cases = [
        "port 9100\n",
        "[serve]\nport = 9100\n",
        "port = \"unterminated\n",
        "name = \"a\\q\"\n",
        "port = 1\nport = 2\n",
        "port = \"abc\"\n",
        "port = -1\n",
        "port = 65536\n",
        "max_ctx = 0\n",
        "max_tokens = 0\n",
        "kv_slots = 9\n",
        "max_ctx = 99999999999999999999\n",
        "max_ctx = 1e3\n",
        "= 1\n",
        "port =\n",
    ];
    for body in cases {
        let e = parse_str(body, "bad4284.toml").expect_err(body);
        assert!(!e.is_empty(), "{body:?}: 空のエラー");
        assert!(
            e.starts_with("bad4284.toml:"),
            "{body:?}: 出所 (パス:行) が無い: {e}"
        );
        assert!(!e.contains("panicked"), "{body:?}: {e}");
    }
}

#[test]
fn render_contains_only_known_keys_and_no_secret_env_values() {
    let env = env_of(&[
        ("DENNO_FLASH_PORT", "9200"),
        ("DENNO_API_KEY", "sk-4284-ENVKEY"),
        ("DENNO_BEARER_TOKEN", "Bearer-4284-ENVTOKEN"),
        ("DENNO_FLASH_API_KEY", "pw4284SECRET"),
    ]);
    let r = resolve(&[], &env, None).expect("resolve");
    let text = r.render();
    assert_no_secret(&text, "render");
    assert!(text.contains("port = 9200  # source: env DENNO_FLASH_PORT"), "{text}");
    // 解決結果に出るのは KEYS の行だけ (未知 env は混ざらない)。文字列値は
    // render がクォートするため、キー名だけを取り出して検査する。
    let mut value_keys: Vec<&str> = Vec::new();
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let key = l.split_once(" = ").map(|(k, _)| k).unwrap_or("");
        assert!(KEYS.contains(&key), "未知のキー行: {l:?}\n{text}");
        value_keys.push(key);
    }
    assert_eq!(value_keys.len(), 5, "{text}");
    assert!(value_keys.contains(&"port"), "{text}");
    assert!(!value_keys.contains(&"dir"), "{text}");
}

// ---------------------------------------------------------------------------
// 3. 実バイナリ: 不正引数の早期拒否
// ---------------------------------------------------------------------------

#[test]
fn invalid_cli_bounds_exit_nonzero_before_model_load() {
    let t = TempDir::new("bounds");
    let cases: &[(&[&str], i32, &str)] = &[
        (
            &["serve-flash", "--print-config", "--port", "99999"],
            CLAP_ERROR,
            "--port",
        ),
        (
            &["serve-flash", "--print-config", "--max-ctx", "0"],
            RUNTIME_ERROR,
            "--max-ctx",
        ),
        (
            &["serve-flash", "--print-config", "--max-tokens", "-5"],
            CLAP_ERROR,
            "--max-tokens",
        ),
        (
            &["serve-flash", "--print-config", "--max-tokens=0"],
            RUNTIME_ERROR,
            "--max-tokens",
        ),
        (
            &["serve-flash", "--print-config", "--kv-slots", "9"],
            RUNTIME_ERROR,
            "--kv-slots",
        ),
    ];
    for (args, code, needle) in cases {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        assert_clean_failure(&o, &ctx, *code, &[needle]);
    }
}

#[test]
fn sampling_param_bounds_exit_nonzero() {
    let t = TempDir::new("sampling");
    let runtime: &[&[&str]] = &[
        &["generate", UNCACHED, "--prompt", "p", "--temperature", "NaN"],
        &["generate", UNCACHED, "--prompt", "p", "--temperature=-1"],
        &["generate", UNCACHED, "--prompt", "p", "--temperature", "inf"],
        &["chat", "--temperature", "NaN"],
        &["chat", "--temperature=-1"],
        &["generate", UNCACHED, "--prompt", "p", "--no-repeat-ngram-size", "1"],
        &["generate", UNCACHED, "--prompt", "p", "--repetition-penalty", "0"],
    ];
    for args in runtime {
        let o = denno(&t, args, &[]);
        let ctx = what(args);
        let err = assert_clean_failure(&o, &ctx, RUNTIME_ERROR, &[]);
        assert!(
            err.contains("--temperature")
                || err.contains("--no-repeat-ngram-size")
                || err.contains("--repetition-penalty"),
            "{ctx}: フラグ名が stderr に無い:\n{err}"
        );
    }

    // 未知のサンプリングフラグは clap の終了 2 (値の検証には到達しない)。
    let o = denno(
        &t,
        &["generate", UNCACHED, "--prompt", "p", "--top-p", "1.5"],
        &[],
    );
    assert_clean_failure(
        &o,
        "denno generate --top-p 1.5",
        CLAP_ERROR,
        &["--top-p"],
    );

    // 空白区切りの負値は clap がフラグと誤認して終了 2。panic しないことを固定する
    // (`--temperature=-1` の形なら上の実行時検証で終了 1)。
    let o = denno(
        &t,
        &["generate", UNCACHED, "--prompt", "p", "--temperature", "-1"],
        &[],
    );
    assert_no_panic(&o, "denno generate --temperature -1");
    assert_ne!(o.status.code(), Some(0), "負の temperature が受理された");
    assert!(!stderr(&o).trim().is_empty(), "stderr が空");
}

#[test]
fn port_zero_is_os_assigned_not_rejected() {
    // config.rs の SPEC は `port = 0` を「OS 任せ」として明示的に許可している。
    // 不正値として拒否すると既存の `--port 0` 契約を壊すため、受理側を固定する。
    let t = TempDir::new("port0");
    let o = denno(&t, &["serve-flash", "--print-config", "--port", "0"], &[]);
    assert_no_panic(&o, "port 0");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(
        line_of(&out, "port"),
        Some(("0".to_string(), "cli".to_string())),
        "{out}"
    );
    assert!(stderr(&o).trim().is_empty(), "stderr:\n{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// 4. 実バイナリ: 3 段の優先順位
// ---------------------------------------------------------------------------

#[test]
fn cli_env_file_precedence_end_to_end() {
    let t = TempDir::new("precedence");
    let cfg = t.write(
        "cfg.toml",
        "dir = \"/cfg/models\"\nhost = \"cfg-host\"\nport = 9100\nmax_ctx = 2048\n\
         name = \"cfg-name\"\nmax_tokens = 256\n",
    );
    let cfg_s = cfg.to_str().expect("utf8 path");

    // 設定ファイルのみ
    let o = denno(
        &t,
        &["serve-flash", "--print-config", "--config", cfg_s],
        &[],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(
        line_of(&out, "port"),
        Some(("9100".to_string(), format!("config {cfg_s}")))
    );
    assert_eq!(
        line_of(&out, "host"),
        Some(("\"cfg-host\"".to_string(), format!("config {cfg_s}")))
    );

    // env が設定ファイルに勝つ
    let o = denno(
        &t,
        &["serve-flash", "--print-config", "--config", cfg_s],
        &[("DENNO_FLASH_PORT", "9200"), ("DENNO_FLASH_MAX_CTX", "1024")],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(
        line_of(&out, "port"),
        Some(("9200".to_string(), "env DENNO_FLASH_PORT".to_string()))
    );
    assert_eq!(
        line_of(&out, "max_ctx"),
        Some(("1024".to_string(), "env DENNO_FLASH_MAX_CTX".to_string()))
    );
    // 触っていないキーは設定ファイルのまま
    assert_eq!(
        line_of(&out, "name"),
        Some(("\"cfg-name\"".to_string(), format!("config {cfg_s}")))
    );
    assert!(
        stderr(&o).contains("env > 設定ファイル"),
        "上書き警告が無い:\n{}",
        stderr(&o)
    );

    // CLI が env にも設定ファイルにも勝つ
    let o = denno(
        &t,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg_s,
            "--port",
            "9300",
            "--max-ctx",
            "512",
        ],
        &[("DENNO_FLASH_PORT", "9200"), ("DENNO_FLASH_MAX_CTX", "1024")],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(
        line_of(&out, "port"),
        Some(("9300".to_string(), "cli".to_string()))
    );
    assert_eq!(
        line_of(&out, "max_ctx"),
        Some(("512".to_string(), "cli".to_string()))
    );
    let err = stderr(&o);
    assert!(err.contains("CLI が最優先"), "CLI 上書き警告が無い:\n{err}");
    assert_no_panic(&o, "cli > env > file");
}

#[test]
fn empty_env_does_not_override_config_end_to_end() {
    let t = TempDir::new("emptyenv");
    let cfg = t.write("cfg.toml", "port = 9100\nhost = \"cfg-host\"\n");
    let cfg_s = cfg.to_str().expect("utf8 path");
    let o = denno(
        &t,
        &["serve-flash", "--print-config", "--config", cfg_s],
        &[("DENNO_FLASH_PORT", "   "), ("DENNO_FLASH_HOST", "")],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    assert_eq!(
        line_of(&out, "port"),
        Some(("9100".to_string(), format!("config {cfg_s}")))
    );
    assert_eq!(
        line_of(&out, "host"),
        Some(("\"cfg-host\"".to_string(), format!("config {cfg_s}")))
    );
    assert!(
        stderr(&o).contains("空値は未設定"),
        "空 env の警告が無い:\n{}",
        stderr(&o)
    );
}

// ---------------------------------------------------------------------------
// 5. 実バイナリ: 設定ファイル失敗と非 UTF-8
// ---------------------------------------------------------------------------

#[test]
fn config_failures_are_clean_nonzero() {
    let t = TempDir::new("badcfg");
    let missing = t.path().join("missing.toml");
    let dir = t.subdir("as-dir");
    let bad_utf8 = t.write_bytes("bad-utf8.toml", b"port = 9100\n\xff\xfe\n");
    let json_like = t.write("json.toml", "{\"port\": 9100}\n");
    let no_sep = t.write("nosep.toml", "port 9100\n");
    let unknown = t.write("unknown.toml", "unknown_key = 1\n");
    let range = t.write("range.toml", "port = 70000\n");
    let overflow = t.write("overflow.toml", "max_ctx = 99999999999999999999\n");

    let cases: &[(&Path, &str)] = &[
        (&missing, "読めない"),
        (&dir, "読めない"),
        (&bad_utf8, "UTF-8"),
        (&json_like, "key = value"),
        (&no_sep, "key = value"),
        (&unknown, "未知のキー"),
        (&range, "0..=65535"),
        (&overflow, "整数として読めない"),
    ];
    for (path, needle) in cases {
        let p = path.to_str().expect("utf8 path");
        let o = denno(&t, &["serve-flash", "--print-config", "--config", p], &[]);
        let ctx = format!("--config {p}");
        let err = assert_clean_failure(&o, &ctx, RUNTIME_ERROR, &[needle]);
        assert!(err.contains(p), "{ctx}: パスが stderr に無い:\n{err}");
    }
}

#[test]
fn non_utf8_env_value_does_not_panic() {
    let t = TempDir::new("nonutf8");
    // 非 UTF-8 の env 値。lossy 変換後に整数として解析できず、出所付きで終了 1。
    let bad_port = OsStr::from_bytes(b"90\xff00");
    let o = denno_os(
        &t,
        &["serve-flash", "--print-config"],
        &[(OsStr::new("DENNO_FLASH_PORT"), bad_port)],
    );
    let ctx = "non-utf8 DENNO_FLASH_PORT";
    let err = assert_clean_failure(&o, ctx, RUNTIME_ERROR, &["DENNO_FLASH_PORT"]);
    assert!(!err.contains("panicked at"), "{ctx}:\n{err}");

    // 非 UTF-8 の文字列 env は lossy で読まれ、print-config は panic しない。
    let bad_name = OsStr::from_bytes(b"bad\xffname");
    let o = denno_os(
        &t,
        &["serve-flash", "--print-config"],
        &[(OsStr::new("DENNO_FLASH_NAME"), bad_name)],
    );
    assert_no_panic(&o, "non-utf8 DENNO_FLASH_NAME");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    assert!(!stdout(&o).trim().is_empty(), "print-config が空");
}

// ---------------------------------------------------------------------------
// 6. 実バイナリ: 秘密の伏せ字
// ---------------------------------------------------------------------------

#[test]
fn secret_redaction_across_cli_env_and_file() {
    let t = TempDir::new("secrets");

    // 設定ファイル: 未知キーの未クォート値 (修正前は漏れた) と正しい文字列。
    let unquoted = t.write("unquoted.toml", "foo = sk-4284-FILELEAK\n");
    let quoted = t.write("quoted.toml", "api_key = \"sk-4284-QUOTED\"\n");
    let secret_name = t.write("secret-name.toml", "bearer_token = pw4284SECRET\n");
    // 未クォート値は構文エラー経由で値が現れ得るため `<redacted>` を要求する。
    // 正しいクォート済みの未知キーは名前だけを出し、値は一切現れない。
    for (path, ctx, needles) in [
        (&unquoted, "config unknown unquoted", &["未対応", "<redacted>"][..]),
        (&quoted, "config unknown quoted", &["未知のキー"][..]),
        (&secret_name, "config unknown secret name", &["未対応", "<redacted>"][..]),
    ] {
        let p = path.to_str().expect("utf8 path");
        let o = denno(&t, &["serve-flash", "--print-config", "--config", p], &[]);
        assert_clean_failure(&o, ctx, RUNTIME_ERROR, needles);
        assert_no_secret(&stdout(&o), ctx);
        assert_no_secret(&stderr(&o), ctx);
    }

    // env: 未知の秘密名は警告に名前だけを出し、print-config 本文にも値を出さない。
    let o = denno(
        &t,
        &["serve-flash", "--print-config"],
        &[
            ("DENNO_API_KEY", "sk-4284-ENVKEY"),
            ("DENNO_BEARER_TOKEN", "Bearer-4284-ENVTOKEN"),
            ("DENNO_FLASH_API_KEY", "pw4284SECRET"),
        ],
    );
    assert_no_panic(&o, "secret env");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let all = format!("{}{}", stdout(&o), stderr(&o));
    assert_no_secret(&all, "secret env");
    assert!(all.contains("DENNO_API_KEY"), "env 名が出ていない:\n{all}");
    assert!(all.contains("DENNO_BEARER_TOKEN"), "env 名が出ていない:\n{all}");

    // CLI: `serve --api-key` の値は起動前エラーでも復唱しない。
    let o = denno(
        &t,
        &["serve", UNCACHED, "--api-key", "sk-4284-CLIFLAG"],
        &[],
    );
    assert_clean_failure(&o, "serve --api-key", RUNTIME_ERROR, &["not cached"]);
    assert_no_secret(&stdout(&o), "serve --api-key stdout");
    assert_no_secret(&stderr(&o), "serve --api-key stderr");
}
