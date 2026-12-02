//! task 2754: `denno-cli` の設定解決 (CLI > env > 設定ファイル > 既定値)、
//! 壊れた設定 (TOML / JSON / 読めないパス / 未知キー) の非ゼロ終了、
//! 実効設定・doctor・起動サマリの秘密伏せ字を固定する。
//!
//! 対象:
//! 1. host / port / max_ctx / model path (`dir`) / MTP path (`mtp_path`) の
//!    4 段解決。純関数 (`config::resolve`) と実バイナリ (`--print-config`) の
//!    両方で、値と出所が同じ段で切り替わることを見る。
//! 2. api-key は `denno serve` の認証経路。実装 (task 951) は
//!    `--api-key` / `--api-keys` / `DENNO_API_KEYS` の **和** を受理する契約なので、
//!    「CLI で渡したキーが env に食われない」ことと、起動サマリが本数だけを出す
//!    ことを固定する (生の値は型として起動サマリに渡らない)。
//! 3. 壊れた TOML (未知キー / `=` 無し / セクション / 重複 / 型違い)、
//!    読めない `--config` (不在 / ディレクトリ)、壊れた `config.json` は
//!    panic せず非ゼロで終わり、直し方が分かる文言を出す。
//! 4. 実効設定 (text / `summary_json`)、`denno doctor` (text / `--json`)、
//!    起動サマリ (text) のどこにも sentinel 秘密値が出ない。
//!
//! GPU・ネットワーク・モデル重みには触れない。`--print-config` と `doctor` は
//! どちらも読み取りだけで完結する。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{default_value, parse_str, resolve, Source, KEYS};
use denno_server::{
    format_startup_summary, parse_api_keys, resolve_api_keys, summarize_auth, AuthState,
    CorsSummary, RateLimitSummary, StartupSummary,
};

/// 監査用 sentinel。実在の鍵とは無関係。
const SECRETS: [&str; 4] = [
    "sk-2754-AAAA",
    "hf_2754_BBBB",
    "Bearer-2754-CCCC",
    "pw2754DDDD",
];

const FILE_BODY: &str = "\
dir = \"/cfg/models\"
host = \"cfg-host\"
port = 9001
max_ctx = 2048
mtp_path = \"/cfg/mtp.bin\"
";

// ---------------------------------------------------------------- 補助

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno2754_{}_{}_{}",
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

    fn subdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::create_dir_all(&p).expect("subdir");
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

fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

// ------------------------------------------------------- 1. 解決順 (純関数)

#[test]
fn precedence_matrix_for_requested_options() {
    let file = parse_str(FILE_BODY, "audit.toml").expect("valid config");
    let env = env_of(&[
        ("DENNO_FLASH_DIR", "/env/models"),
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_MAX_CTX", "1024"),
        ("DENNO_MTP_PATH", "/env/mtp.bin"),
    ]);
    let cli: Vec<(&'static str, String)> = vec![
        ("dir", "/cli/models".to_string()),
        ("host", "cli-host".to_string()),
        ("port", "9003".to_string()),
        ("max_ctx", "512".to_string()),
        ("mtp_path", "/cli/mtp.bin".to_string()),
    ];
    let keys = ["dir", "host", "port", "max_ctx", "mtp_path"];
    let cli_values = ["/cli/models", "cli-host", "9003", "512", "/cli/mtp.bin"];
    let env_values = ["/env/models", "env-host", "9002", "1024", "/env/mtp.bin"];
    let file_values = ["/cfg/models", "cfg-host", "9001", "2048", "/cfg/mtp.bin"];

    // 段 1: CLI が最優先。
    let r = resolve(&cli, &env, Some(&file)).unwrap();
    for (i, key) in keys.iter().enumerate() {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot 無し"));
        assert_eq!(slot.source, Source::Cli, "{key}");
        assert_eq!(slot.value, cli_values[i], "{key}");
        assert_eq!(slot.detail, "", "{key}");
    }

    // 段 2: CLI を落とすと env。
    let r = resolve(&[], &env, Some(&file)).unwrap();
    for (i, key) in keys.iter().enumerate() {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot 無し"));
        assert_eq!(slot.source, Source::Env, "{key}");
        assert_eq!(slot.value, env_values[i], "{key}");
        assert_eq!(slot.origin_label(), format!("env {}", config::env_var(key).unwrap()));
    }

    // 段 3: env も落とすと設定ファイル。
    let r = resolve(&[], &BTreeMap::new(), Some(&file)).unwrap();
    for (i, key) in keys.iter().enumerate() {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot 無し"));
        assert_eq!(slot.source, Source::Config, "{key}");
        assert_eq!(slot.value, file_values[i], "{key}");
        assert_eq!(slot.detail, "audit.toml", "{key}");
    }

    // 段 4: 全部落とすと既定値。パス 2 本は既定値を持たない。
    let r = resolve(&[], &BTreeMap::new(), None).unwrap();
    for key in ["host", "port", "max_ctx"] {
        let slot = r.slot(key).unwrap_or_else(|| panic!("{key}: slot 無し"));
        assert_eq!(slot.source, Source::Default, "{key}");
        assert_eq!(Some(slot.value.as_str()), default_value(key), "{key}");
    }
    for key in ["dir", "mtp_path"] {
        assert!(r.slot(key).is_none(), "{key}: 既定値が生えた");
        assert!(r.string(key).is_none(), "{key}: 値が生えた");
    }
}

// ------------------------------------------------------- 1. 解決順 (実バイナリ)

#[test]
fn print_config_wiring_uses_cli_then_env_then_file() {
    let td = TmpDir::new("prec");
    let cfg = td.write("flash.toml", FILE_BODY);
    let cfg_arg = cfg.to_str().expect("utf8 path");
    let envs = [
        ("DENNO_FLASH_DIR", "/env/models"),
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_MAX_CTX", "1024"),
        ("DENNO_MTP_PATH", "/env/mtp.bin"),
    ];

    // 全段を同時に渡し、CLI が勝つことを確認する。
    let o = denno(
        td.path(),
        &envs,
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg_arg,
            "--dir",
            "/cli/models",
            "--host",
            "cli-host",
            "--port",
            "9003",
            "--max-ctx",
            "512",
            "--mtp-path",
            "/cli/mtp.bin",
        ],
    );
    assert_no_panic(&o, "cli layer");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    for (key, value) in [
        ("dir", "\"/cli/models\""),
        ("host", "\"cli-host\""),
        ("port", "9003"),
        ("max_ctx", "512"),
        ("mtp_path", "\"/cli/mtp.bin\""),
    ] {
        assert_eq!(
            line_of(&out, key),
            Some((value.to_string(), "cli".to_string())),
            "{key}:\n{out}"
        );
    }

    // CLI を外すと env 段。出所は env 名になる。
    let o = denno(
        td.path(),
        &envs,
        &["serve-flash", "--print-config", "--config", cfg_arg],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    for (key, value, env_name) in [
        ("dir", "\"/env/models\"", "DENNO_FLASH_DIR"),
        ("host", "\"env-host\"", "DENNO_FLASH_HOST"),
        ("port", "9002", "DENNO_FLASH_PORT"),
        ("max_ctx", "1024", "DENNO_FLASH_MAX_CTX"),
        ("mtp_path", "\"/env/mtp.bin\"", "DENNO_MTP_PATH"),
    ] {
        assert_eq!(
            line_of(&out, key),
            Some((value.to_string(), format!("env {env_name}"))),
            "{key}:\n{out}"
        );
    }

    // env も外すと設定ファイル段。既定値の host/port/max_ctx は使われない。
    let o = denno(
        td.path(),
        &[],
        &["serve-flash", "--print-config", "--config", cfg_arg],
    );
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    let src = format!("config {}", cfg.display());
    for (key, value) in [
        ("dir", "\"/cfg/models\""),
        ("host", "\"cfg-host\""),
        ("port", "9001"),
        ("max_ctx", "2048"),
        ("mtp_path", "\"/cfg/mtp.bin\""),
    ] {
        assert_eq!(
            line_of(&out, key),
            Some((value.to_string(), src.clone())),
            "{key}:\n{out}"
        );
    }
}

// ------------------------------------------------------------- 2. api-key

#[test]
fn api_key_sources_are_merged_and_banner_hides_values() {
    // task 951 の契約: `--api-key` / `--api-keys` / `DENNO_API_KEYS` の和。
    // CLI で渡したキーが env に食われない (= どちらも受理される) ことを固定する。
    let cli_only = resolve_api_keys(&[Some(SECRETS[0]), None, None]).unwrap();
    assert_eq!(cli_only, SECRETS[0]);

    let env_only = resolve_api_keys(&[None, None, Some(SECRETS[1])]).unwrap();
    assert_eq!(env_only, SECRETS[1]);

    let both = resolve_api_keys(&[Some(SECRETS[0]), None, Some(SECRETS[1])]).unwrap();
    assert_eq!(both, format!("{},{}", SECRETS[0], SECRETS[1]));

    // 空白・重複・空要素は正規化される (順序は保つ)。
    let raw = format!("  {} , {}, , {}", SECRETS[1], SECRETS[0], SECRETS[1]);
    let merged = resolve_api_keys(&[None, Some(&raw), None]).unwrap();
    assert_eq!(merged, format!("{},{}", SECRETS[1], SECRETS[0]));
    assert_eq!(parse_api_keys(&raw), vec![SECRETS[1].to_string(), SECRETS[0].to_string()]);

    // 1 本も無ければ None (= 認証なし)。
    assert_eq!(resolve_api_keys(&[None, None, None]), None);
    assert_eq!(resolve_api_keys(&[Some(""), Some(" , "), None]), None);

    // 本数だけを持つ AuthState。
    assert_eq!(summarize_auth(None), AuthState::Disabled);
    assert_eq!(summarize_auth(Some(" , ")), AuthState::Disabled);
    assert_eq!(summarize_auth(Some(&merged)), AuthState::Enabled { key_count: 2 });

    // 起動サマリ (text) は本数だけを出し、生のキーを構造的に持たない。
    let summary = StartupSummary {
        host: "127.0.0.1",
        port: 8098,
        model_id: "org/model",
        model_name: "model",
        context_tokens: 4096,
        kv_slots: 2,
        quant: "fp32",
        layers: 28,
        auth: summarize_auth(Some(&merged)),
        metrics_enabled: false,
        queue_depth: 32,
        request_timeout_secs: 0,
        drain_timeout: std::time::Duration::from_secs(10),
        cors: CorsSummary::LoopbackOnly,
        max_body_bytes: 16 * 1024 * 1024,
        rate_limit: RateLimitSummary::Disabled,
    };
    let text = format_startup_summary(&summary);
    assert!(text.contains("auth:        enabled (2 key(s), values hidden)"), "{text}");
    assert!(text.contains("bind:        http://127.0.0.1:8098"), "{text}");
    assert_no_secret(&text, "startup summary");

    // 未設定なら従来どおり「無効」。
    let disabled = StartupSummary {
        auth: AuthState::Disabled,
        ..summary
    };
    let text = format_startup_summary(&disabled);
    assert!(text.contains("auth:        disabled (no api key configured)"), "{text}");
}

// ------------------------------------------- 3. 壊れた TOML は非ゼロで止まる

#[test]
fn invalid_toml_reports_actionable_error_without_panic() {
    // (本文, エラーに残るはずの断片)
    let cases: [(&str, &str); 6] = [
        ("porrt = 1\n", "未知のキー `porrt`"),
        ("host 127.0.0.1\n", "`key = value` の形になっていない"),
        ("[serve]\nport = 1\n", "セクション"),
        ("port = 1\nport = 2\n", "重複"),
        ("port = \"abc\"\n", "`port` は整数"),
        ("max_ctx = 2048.5\n", "未対応"),
    ];

    for (body, want) in cases {
        let td = TmpDir::new("badtoml");
        let cfg = td.write("bad.toml", body);
        let o = denno(
            td.path(),
            &[],
            &[
                "serve-flash",
                "--print-config",
                "--config",
                cfg.to_str().expect("utf8 path"),
            ],
        );
        assert_no_panic(&o, body);
        assert_eq!(o.status.code(), Some(1), "{body:?}: stderr:\n{}", stderr(&o));
        assert!(stdout(&o).is_empty(), "{body:?}: 解析エラーで stdout に出た");
        let e = stderr(&o);
        assert!(e.contains("bad.toml:"), "{body:?}: 行番号が無い:\n{e}");
        assert!(e.contains(want), "{body:?}: {want:?} が無い:\n{e}");
    }

    // 未知キーは有効なキー一覧と綴り候補まで出す (直し方が分かる)。
    let td = TmpDir::new("typo");
    let cfg = td.write("typo.toml", "porrt = 1\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().expect("utf8 path"),
        ],
    );
    let e = stderr(&o);
    assert!(e.contains("もしかして: port"), "{e}");
    for key in KEYS {
        assert!(e.contains(key), "有効キー {key} が無い:\n{e}");
    }

    // 重複は 2 行目を指し、値そのものは出さない。
    let td = TmpDir::new("dup");
    let cfg = td.write("dup.toml", "port = 1\nport = 2\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().expect("utf8 path"),
        ],
    );
    let e = stderr(&o);
    assert!(e.contains("dup.toml:2:"), "{e}");
    assert!(!e.contains("`1`") && !e.contains("`2`"), "重複エラーに値が漏れた:\n{e}");
}

#[test]
fn max_tokens_error_shows_value_but_secret_keys_stay_redacted() {
    // 修正点: 設定キー `max_tokens` は env 名 `DENNO_FLASH_MAX_TOKENS` と同じ
    // 設定。env 経由では値を出すのに設定ファイル経由だけ伏せる、という
    // 食い違いを無くす (`show_config_value` が env 名で判定する)。
    let td = TmpDir::new("mt_redact");
    let cfg = td.write("mt.toml", "max_tokens = \"not-a-number\"\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().expect("utf8 path"),
        ],
    );
    assert_no_panic(&o, "max_tokens type error");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("`max_tokens` は整数"), "{e}");
    assert!(e.contains("not-a-number"), "非秘密の値が伏せられた:\n{e}");
    assert!(!e.contains("<redacted>"), "{e}");

    // `=` の無い行も同じ規約で、max_tokens は誤字の手掛かりとして出す。
    let cfg = td.write("mt_nosep.toml", "max_tokens abc\n");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            cfg.to_str().expect("utf8 path"),
        ],
    );
    let e = stderr(&o);
    assert!(e.contains("`max_tokens abc`"), "{e}");
    assert!(!e.contains("<redacted>"), "{e}");

    // 秘密名のキーは従来どおり値も行も伏せる (fail-closed)。
    let secret_cases = [
        ("api_key = \"sk-2754-AAAA\"\n", "未知のキー `api_key`"),
        ("api_key sk-2754-AAAA\n", "形になっていない"),
        ("x-api-key = \"Bearer-2754-CCCC\"\n", "未知のキー `x-api-key`"),
    ];
    for (body, want) in secret_cases {
        let cfg = td.write("secret.toml", body);
        let o = denno(
            td.path(),
            &[],
            &[
                "serve-flash",
                "--print-config",
                "--config",
                cfg.to_str().expect("utf8 path"),
            ],
        );
        assert_no_panic(&o, body);
        assert_eq!(o.status.code(), Some(1), "{body:?}: stderr:\n{}", stderr(&o));
        let e = stderr(&o);
        assert!(e.contains(want), "{body:?}: {want:?} が無い:\n{e}");
        assert_no_secret(&e, body);
        assert!(!stdout(&o).contains(SECRETS[0]), "{body:?}: stdout に漏れた");
    }
}

// --------------------------------------- 3. 読めない設定 / 壊れた JSON

#[test]
fn unreadable_or_missing_config_path_is_a_clean_error() {
    let td = TmpDir::new("unreadable");

    // 不在。
    let missing = td.path().join("does-not-exist.toml");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            missing.to_str().expect("utf8 path"),
        ],
    );
    assert_no_panic(&o, "missing config");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty());
    let e = stderr(&o);
    assert!(e.contains("does-not-exist.toml"), "{e}");
    assert!(e.contains("読めない"), "{e}");

    // ディレクトリ (権限に依らず必ず読めない)。
    let dir = td.subdir("a-directory");
    let o = denno(
        td.path(),
        &[],
        &[
            "serve-flash",
            "--print-config",
            "--config",
            dir.to_str().expect("utf8 path"),
        ],
    );
    assert_no_panic(&o, "directory config");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stdout(&o).is_empty());
    let e = stderr(&o);
    assert!(e.contains("a-directory"), "{e}");
    assert!(e.contains("読めない"), "{e}");
}

#[test]
fn invalid_json_model_config_is_a_clean_error() {
    let td = TmpDir::new("json");

    // 構文エラー: panic せず、どのファイルか + 原因を出す。
    let bad = td.subdir("bad-json");
    std::fs::write(bad.join("config.json"), "{ this is not json").expect("write json");
    let o = denno(td.path(), &[], &["info", bad.to_str().expect("utf8 path")]);
    assert_no_panic(&o, "invalid json");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("config.json を解釈できません"), "{e}");
    assert!(e.contains("bad-json/config.json"), "{e}");

    // 不在: 「開けません」で止まる。
    let empty = td.subdir("no-json");
    let o = denno(td.path(), &[], &["info", empty.to_str().expect("utf8 path")]);
    assert_no_panic(&o, "missing json");
    assert_eq!(o.status.code(), Some(1), "stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("config.json を開けません"), "{}", stderr(&o));

    // 構文としては妥当な JSON は panic しない (次元が取れないだけ)。
    let shape = td.subdir("shape-json");
    std::fs::write(shape.join("config.json"), "[]").expect("write json");
    let o = denno(td.path(), &[], &["info", shape.to_str().expect("utf8 path")]);
    assert_no_panic(&o, "json shape");
}

// ------------------------------------- 4. 実効設定の伏せ字 (text / JSON)

#[test]
fn effective_config_text_and_json_never_contain_secret_env_values() {
    let td = TmpDir::new("effcfg");
    let cfg = td.write("flash.toml", FILE_BODY);
    let cfg_arg = cfg.to_str().expect("utf8 path");
    let envs = [
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_API_KEYS", SECRETS[1]),
        ("DENNO_HF_TOKEN", SECRETS[2]),
        ("DENNO_DB_PASSWORD", SECRETS[3]),
        ("DENNO_FLASH_PORT", "9002"),
    ];

    let o = denno(
        td.path(),
        &envs,
        &["serve-flash", "--print-config", "--config", cfg_arg],
    );
    assert_no_panic(&o, "effective config");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let out = stdout(&o);
    let err = stderr(&o);

    // 出力は既知の 10 キーだけで、未知の秘密名は設定行として混ざらない。
    for l in out.lines() {
        if l.starts_with('#') {
            continue;
        }
        let key = l.split(" = ").next().unwrap_or("");
        assert!(KEYS.contains(&key), "print-config に未知のキー行: {l:?}\n{out}");
    }
    assert_no_secret(&out, "effective config stdout");
    assert_no_secret(&err, "effective config stderr");
    for (name, _) in envs {
        assert!(err.contains(name), "診断に {name} が無い:\n{err}");
    }

    // JSON 版 (`summary_json`) も同じ解決結果で、秘密は入らない。
    let file = parse_str(FILE_BODY, "audit.toml").unwrap();
    let env = env_of(&envs);
    let r = resolve(&[], &env, Some(&file)).unwrap();
    let json = r.summary_json();
    let obj = json.as_object().expect("object");
    assert_eq!(obj.len(), KEYS.len(), "summary_json のキー数");
    for key in KEYS {
        assert!(obj.contains_key(key), "{key} が summary_json に無い");
    }
    assert_eq!(json["port"]["value"], 9002);
    assert_eq!(json["port"]["source"], "env");
    assert_eq!(json["host"]["source"], "config");
    assert_eq!(json["max_ctx"]["source"], "config");
    let rendered = r.render_json();
    assert_no_secret(&rendered, "effective config json");
    for (name, _) in envs {
        if name == "DENNO_FLASH_PORT" {
            // 解決に使う通常の env 名は出所として載ってよい。
            continue;
        }
        assert!(!rendered.contains(name), "secret env {name} が JSON に混ざった");
    }
}

// ------------------------------------------- 4. doctor の伏せ字 (text / JSON)

#[test]
fn doctor_text_and_json_redact_api_keys_and_auth_tokens() {
    let td = TmpDir::new("doctor");
    let envs = [
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_API_KEYS", SECRETS[1]),
        ("DENNO_HF_TOKEN", SECRETS[2]),
        ("DENNO_AUTH_HEADER", SECRETS[3]),
        ("DENNO_FLASH_HOST", "visible-host"),
    ];

    // テキスト: 秘密は `<redacted>`、秘密でない値はそのまま。
    let o = denno(td.path(), &envs, &["doctor"]);
    assert_no_panic(&o, "doctor text");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let text = stdout(&o);
    for name in [
        "DENNO_API_KEY",
        "DENNO_API_KEYS",
        "DENNO_HF_TOKEN",
        "DENNO_AUTH_HEADER",
    ] {
        assert!(
            text.contains(&format!("{name}=<redacted>")),
            "{name} が伏せられていない:\n{text}"
        );
    }
    assert!(text.contains("DENNO_FLASH_HOST=visible-host"), "{text}");
    assert_no_secret(&text, "doctor text");

    // JSON: value は `<redacted>` / redacted=true / redacted_keys に載る。
    let o = denno(td.path(), &envs, &["doctor", "--json"]);
    assert_no_panic(&o, "doctor json");
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let v: serde_json::Value =
        serde_json::from_slice(&o.stdout).expect("doctor --json は JSON を出す");
    let entries = v["env"]["entries"].as_array().expect("env.entries");
    for name in [
        "DENNO_API_KEY",
        "DENNO_API_KEYS",
        "DENNO_HF_TOKEN",
        "DENNO_AUTH_HEADER",
    ] {
        let e = entries
            .iter()
            .find(|e| e["key"] == name)
            .unwrap_or_else(|| panic!("{name} が env.entries に無い"));
        assert_eq!(e["value"], "<redacted>", "{name}: {e}");
        assert_eq!(e["redacted"], true, "{name}: {e}");
        assert!(
            v["env"]["redacted_keys"]
                .as_array()
                .expect("redacted_keys")
                .iter()
                .any(|k| k == name),
            "{name} が redacted_keys に無い: {v}"
        );
    }
    let visible = entries
        .iter()
        .find(|e| e["key"] == "DENNO_FLASH_HOST")
        .expect("DENNO_FLASH_HOST");
    assert_eq!(visible["value"], "visible-host");
    assert_eq!(visible["redacted"], false);
    assert_no_secret(&stdout(&o), "doctor json stdout");
    assert_no_secret(&stderr(&o), "doctor json stderr");
}
