//! task 1851: `denno serve-flash --print-config` (設定の表示経路) と
//! `denno doctor` の秘密伏せ字・解決順・機械可読出力をまとめて監査する。
//!
//! 現行 CLI に `denno config` という独立サブコマンドは無い。設定の解決結果を
//! 出すのは `denno serve-flash --print-config` なので、これを「config」経路と
//! して扱う (task 2009 と同じ読み替え)。
//!
//! 固定すること:
//! 1. 秘密名 (API_KEY / TOKEN / PASSWORD / AUTH / SECRET / *-KEY) の値は、
//!    doctor の text / `--json`、設定診断の stderr、設定ファイルの解析エラーの
//!    どこにも出ない (`<redacted>` に置き換わる)。名前と行番号だけは残る。
//! 2. 解決順 CLI > env > 設定ファイル > 既定値を 10 キー全部で 1 段ずつ確認する。
//! 3. 壊れた設定 / 未知キー / 範囲外は exit 1・stdout 空・行番号付きで終わる。
//! 4. `doctor --json` と `config::render_json` は単一の妥当な JSON で、キー集合と
//!    型が文書どおり。秘密値を含まない。
//!
//! denno-cli は bin クレートなので `#[path]` で `src/config.rs` を読む
//! (既存の config_* テストと同じ)。GPU / ネットワーク / モデルは触らない。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{default_value, parse_str, resolve, Source, KEYS};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。Drop で丸ごと消す。
struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno1851_{}_{}_{}",
            std::process::id(),
            n,
            tag
        ));
        std::fs::create_dir_all(&path).expect("temp dir");
        Self { path }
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

/// ホスト側の `DENNO_*` に左右されないよう、env を空にしてから起動する。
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

fn json(o: &Output) -> serde_json::Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("JSON として読めない ({e}):\n{}\nstderr:\n{}", stdout(o), stderr(o))
    })
}

fn assert_no_secret(hay: &str, secrets: &[&str], what: &str) {
    for s in secrets {
        assert!(!hay.contains(s), "{what} に秘密が漏れた: {s}");
    }
    assert!(!hay.contains("panicked at"), "{what} が panic した:\n{hay}");
}

/// 監査で使う秘密のダミー値。実在の鍵とは無関係。
const SECRETS: [&str; 4] = ["hunter2ZZZ", "BearerZZZvalue", "pwZZZ9001", "tokZZZ42"];

// ---------------------------------------------------------------- doctor

#[test]
fn doctor_json_and_text_redact_secret_env_values() {
    let td = TmpDir::new("doctor");
    let envs = [
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_HF_TOKEN", SECRETS[1]),
        ("DENNO_DB_PASSWORD", SECRETS[2]),
        ("DENNO_AUTH_HEADER", SECRETS[3]),
        // allowlist 済みの数値リミットは値が出る (伏せすぎない)
        ("DENNO_FLASH_MAX_TOKENS", "321"),
    ];

    let o = denno(&td.path, &envs, &["doctor", "--json"]);
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let v = json(&o);

    // トップレベルのキー集合は固定 (serde_json の Map は既定でキー昇順)
    let mut top: Vec<String> = v
        .as_object()
        .expect("doctor --json は object")
        .keys()
        .cloned()
        .collect();
    top.sort();
    assert_eq!(
        top,
        [
            "cpu",
            "disk",
            "env",
            "fd_limits",
            "gpu",
            "memory",
            "model",
            "recommendations"
        ]
    );

    let entries = v["env"]["entries"].as_array().expect("env.entries");
    for (key, secret) in [
        ("DENNO_API_KEY", SECRETS[0]),
        ("DENNO_HF_TOKEN", SECRETS[1]),
        ("DENNO_DB_PASSWORD", SECRETS[2]),
        ("DENNO_AUTH_HEADER", SECRETS[3]),
    ] {
        let e = entries
            .iter()
            .find(|e| e["key"] == key)
            .unwrap_or_else(|| panic!("{key} が env.entries に無い: {v}"));
        assert_eq!(e["redacted"], true, "{key} は伏せるはず: {e}");
        assert_eq!(e["value"], "<redacted>", "{key} の値: {e}");
        assert_ne!(e["value"], secret, "{key} の生値が出た");
    }

    let shown = entries
        .iter()
        .find(|e| e["key"] == "DENNO_FLASH_MAX_TOKENS")
        .expect("allowlist 名が env.entries に無い");
    assert_eq!(shown["redacted"], false, "{shown}");
    assert_eq!(shown["value"], "321", "{shown}");

    let redacted_keys: Vec<&str> = v["env"]["redacted_keys"]
        .as_array()
        .expect("redacted_keys")
        .iter()
        .map(|x| x.as_str().expect("string"))
        .collect();
    for key in [
        "DENNO_API_KEY",
        "DENNO_HF_TOKEN",
        "DENNO_DB_PASSWORD",
        "DENNO_AUTH_HEADER",
    ] {
        assert!(redacted_keys.contains(&key), "{key} が redacted_keys に無い");
    }
    assert!(!redacted_keys.contains(&"DENNO_FLASH_MAX_TOKENS"));

    assert_no_secret(&stdout(&o), &SECRETS, "doctor --json stdout");
    assert_no_secret(&stderr(&o), &SECRETS, "doctor --json stderr");

    // テキスト表示も同じ値で揃う
    let t = denno(&td.path, &envs, &["doctor"]);
    assert_eq!(t.status.code(), Some(0), "stderr: {}", stderr(&t));
    let text = stdout(&t);
    assert!(text.starts_with("denno doctor"), "{text}");
    assert!(text.contains("DENNO_API_KEY=<redacted>"), "{text}");
    assert!(
        text.contains("DENNO_FLASH_MAX_TOKENS=321"),
        "allowlist 名の値が text に出ない: {text}"
    );
    assert_no_secret(&text, &SECRETS, "doctor text stdout");
    assert_no_secret(&stderr(&t), &SECRETS, "doctor text stderr");
}

#[test]
fn doctor_json_has_stable_structure_across_runs() {
    let td = TmpDir::new("doctor_shape");
    let envs = [("DENNO_API_KEY", SECRETS[0]), ("DENNO_FLASH_DIR", "/models/x")];
    let a = denno(&td.path, &envs, &["doctor", "--json"]);
    let b = denno(&td.path, &envs, &["doctor", "--json"]);
    assert_eq!(a.status.code(), Some(0), "stderr: {}", stderr(&a));
    assert_eq!(b.status.code(), Some(0), "stderr: {}", stderr(&b));
    let va = json(&a);
    let vb = json(&b);

    // 値 (空き RAM など) は動くが、構造は動かない
    let keys = |v: &serde_json::Value| -> Vec<String> {
        v["env"]["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .map(|e| e["key"].as_str().expect("key").to_string())
            .collect()
    };
    assert_eq!(keys(&va), keys(&vb));
    for e in va["env"]["entries"].as_array().expect("entries") {
        let mut k: Vec<&String> = e.as_object().expect("entry object").keys().collect();
        k.sort();
        assert_eq!(k, ["key", "redacted", "value"], "entry のキー集合: {e}");
    }
    // モデル未指定なので model は既定形、recommendations は配列
    assert!(va["model"].is_object(), "{va}");
    assert!(va["recommendations"].is_array(), "{va}");
}

// ---------------------------------------------------- 設定ファイルの解析エラー

#[test]
fn config_parse_errors_never_echo_secret_values() {
    let td = TmpDir::new("cfgerr");
    let cases: [(&str, &str, &str); 4] = [
        // 未対応の値 (裸の文字列) でも値を出さない
        ("api_key = hunter2ZZZ\n", SECRETS[0], "未対応"),
        // 閉じた文字列の後ろの余分な文字も出さない
        ("db_password = \"x\" hunter2ZZZ\n", SECRETS[0], "余分な文字"),
        ("bearer_token = BearerZZZvalue\n", SECRETS[1], "未対応"),
        // 区切りが `-` の秘密名も同じ規約で伏せる
        ("x-api-key = tokZZZ42\n", SECRETS[3], "未対応"),
    ];
    for (i, (body, secret, marker)) in cases.iter().enumerate() {
        let p = td.write(&format!("bad{i}.toml"), body);
        let o = denno(
            &td.path,
            &[],
            &[
                "serve-flash",
                "--config",
                p.to_str().expect("utf8 path"),
                "--print-config",
            ],
        );
        assert_eq!(o.status.code(), Some(1), "case {i}: stderr {}", stderr(&o));
        assert!(stdout(&o).is_empty(), "case {i}: stdout {}", stdout(&o));
        let e = stderr(&o);
        assert!(e.contains(":1:"), "case {i}: 行番号が無い: {e}");
        assert!(e.contains(marker), "case {i}: `{marker}` が無い: {e}");
        assert!(
            e.contains("<redacted>"),
            "case {i}: 伏せ字が無い: {e}"
        );
        assert!(!e.contains(secret), "case {i}: 秘密が漏れた: {e}");
        assert!(!e.contains("panicked at"), "case {i}: panic: {e}");
    }
}

#[test]
fn unknown_secret_key_names_the_key_but_not_the_value() {
    let td = TmpDir::new("unknown_secret");
    let p = td.write("u.toml", "api_key = \"hunter2ZZZ\"\n");
    let o = denno(
        &td.path,
        &[],
        &[
            "serve-flash",
            "--config",
            p.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty());
    let e = stderr(&o);
    assert!(e.contains("未知のキー `api_key`"), "{e}");
    assert!(!e.contains(SECRETS[0]), "秘密が漏れた: {e}");
}

#[test]
fn print_config_diagnostics_redact_secret_env_values() {
    let td = TmpDir::new("diag_secret");
    let o = denno(
        &td.path,
        &[
            ("DENNO_API_KEY", SECRETS[0]),
            ("DENNO_FLASH_HOST", "cfg-host"),
            ("DENNO_FLASH_PORT", "9102"),
        ],
        &["serve-flash", "--print-config"],
    );
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let e = stderr(&o);
    // 未知の秘密 env は名前だけ報告する
    assert!(e.contains("DENNO_API_KEY"), "診断に名前が無い: {e}");
    assert_no_secret(&e, &SECRETS, "print-config 診断 stderr");
    assert_no_secret(&stdout(&o), &SECRETS, "print-config stdout");
}

// ------------------------------------------------------------ 解決順 (純関数)

const FILE_BODY: &str = "\
dir = \"/models/file\"
host = \"file-host\"
port = 9101
max_ctx = 1024
name = \"file-name\"
max_tokens = 32
mtp_path = \"/models/fmtp\"
kv_slots = 2
steer_recipe = \"/models/fr.json\"
vram_budget = 24000
";

fn cli_all() -> Vec<(&'static str, String)> {
    vec![
        ("dir", "/models/cli".to_string()),
        ("host", "cli-host".to_string()),
        ("port", "9003".to_string()),
        ("max_ctx", "2048".to_string()),
        ("name", "cli-name".to_string()),
        ("max_tokens", "64".to_string()),
        ("mtp_path", "/models/cmtp".to_string()),
        ("kv_slots", "3".to_string()),
        ("steer_recipe", "/models/cr.json".to_string()),
        ("vram_budget", "auto".to_string()),
    ]
}

fn env_all() -> BTreeMap<String, String> {
    let pairs = [
        ("DENNO_FLASH_DIR", "/models/env"),
        ("DENNO_FLASH_HOST", "env-host"),
        ("DENNO_FLASH_PORT", "9102"),
        ("DENNO_FLASH_MAX_CTX", "512"),
        ("DENNO_FLASH_NAME", "env-name"),
        ("DENNO_FLASH_MAX_TOKENS", "16"),
        ("DENNO_MTP_PATH", "/models/emtp"),
        ("DENNO_KV_SLOTS", "1"),
        ("DENNO_STEER_RECIPE", "/models/er.json"),
        ("DENNO_AUTO_CONFIG", "12000"),
    ];
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[test]
fn precedence_drops_one_layer_at_a_time_for_every_key() {
    let file = parse_str(FILE_BODY, "c.toml").expect("FILE_BODY は妥当");

    // CLI > env > file > default
    let r = resolve(&cli_all(), &env_all(), Some(&file)).expect("resolve");
    for key in KEYS {
        assert_eq!(r.source(key), Some(Source::Cli), "{key} は cli が最優先");
    }
    assert_eq!(r.string("port").as_deref(), Some("9003"));
    assert_eq!(r.slot("port").expect("port").origin_label(), "cli");

    // env > file > default
    let r = resolve(&[], &env_all(), Some(&file)).expect("resolve");
    for key in KEYS {
        assert_eq!(r.source(key), Some(Source::Env), "{key} は env が次点");
    }
    assert_eq!(r.string("host").as_deref(), Some("env-host"));
    assert_eq!(
        r.slot("host").expect("host").origin_label(),
        "env DENNO_FLASH_HOST"
    );

    // file > default
    let r = resolve(&[], &BTreeMap::new(), Some(&file)).expect("resolve");
    for key in KEYS {
        assert_eq!(r.source(key), Some(Source::Config), "{key} は file 由来");
    }
    // 整数で書いた vram_budget は文字列として保持される
    assert_eq!(r.string("vram_budget").as_deref(), Some("24000"));
    assert_eq!(
        r.slot("port").expect("port").origin_label(),
        "config c.toml"
    );

    // default だけ
    let r = resolve(&[], &BTreeMap::new(), None).expect("resolve");
    for key in ["host", "port", "max_ctx", "name", "max_tokens"] {
        assert_eq!(r.source(key), Some(Source::Default), "{key}");
        assert_eq!(r.string(key).as_deref(), default_value(key), "{key}");
    }
    for key in ["dir", "mtp_path", "kv_slots", "steer_recipe", "vram_budget"] {
        assert!(r.slot(key).is_none(), "{key} は既定値を持たない");
    }
}

#[test]
fn empty_env_is_unset_and_falls_through_to_file() {
    let file = parse_str(FILE_BODY, "c.toml").expect("FILE_BODY は妥当");
    let mut env = BTreeMap::new();
    env.insert("DENNO_FLASH_PORT".to_string(), "   ".to_string());
    env.insert("DENNO_FLASH_HOST".to_string(), "".to_string());
    let r = resolve(&[], &env, Some(&file)).expect("resolve");
    assert_eq!(r.source("port"), Some(Source::Config), "空白だけの env は未設定");
    assert_eq!(r.source("host"), Some(Source::Config), "空の env は未設定");
    assert_eq!(r.string("port").as_deref(), Some("9101"));
}

#[test]
fn precedence_end_to_end_through_print_config() {
    let td = TmpDir::new("prec_e2e");
    let p = td.write("c.toml", "port = 9101\nhost = \"file-host\"\n");
    let cfg = p.to_str().expect("utf8 path");

    // CLI > env > file
    let o = denno(
        &td.path,
        &[("DENNO_FLASH_PORT", "9102"), ("DENNO_FLASH_HOST", "env-host")],
        &[
            "serve-flash",
            "--config",
            cfg,
            "--port",
            "9103",
            "--host",
            "cli-host",
            "--print-config",
        ],
    );
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("port = 9103  # source: cli"), "{out}");
    assert!(out.contains("host = \"cli-host\"  # source: cli"), "{out}");
    assert!(stderr(&o).contains("CLI が最優先"), "{}", stderr(&o));

    // env > file
    let o = denno(
        &td.path,
        &[("DENNO_FLASH_PORT", "9102"), ("DENNO_FLASH_HOST", "env-host")],
        &["serve-flash", "--config", cfg, "--print-config"],
    );
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(
        out.contains("port = 9102  # source: env DENNO_FLASH_PORT"),
        "{out}"
    );
    assert!(
        out.contains("host = \"env-host\"  # source: env DENNO_FLASH_HOST"),
        "{out}"
    );

    // file > default
    let o = denno(&td.path, &[], &["serve-flash", "--config", cfg, "--print-config"]);
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(
        out.contains(&format!("port = 9101  # source: config {cfg}")),
        "{out}"
    );

    // default
    let o = denno(&td.path, &[], &["serve-flash", "--print-config"]);
    assert_eq!(o.status.code(), Some(0), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("port = 8098  # source: default"), "{out}");
    assert!(out.contains("# dir = <unset>"), "{out}");
}

// -------------------------------------------------- 壊れた設定は clean に落ちる

#[test]
fn invalid_config_diagnostics_exit_cleanly() {
    let td = TmpDir::new("invalid");
    let cases: [(&str, &str, &str); 4] = [
        ("por = 1\n", "未知のキー `por`", "もしかして: port"),
        ("[serve]\nport = 1\n", "セクション", ":1:"),
        ("port = 1\nport = 2\n", "重複", ":2:"),
        ("port = 70000\n", "0..=65535", ":1:"),
    ];
    for (i, (body, first, second)) in cases.iter().enumerate() {
        let p = td.write(&format!("bad{i}.toml"), body);
        let o = denno(
            &td.path,
            &[],
            &[
                "serve-flash",
                "--config",
                p.to_str().expect("utf8 path"),
                "--print-config",
            ],
        );
        assert_eq!(o.status.code(), Some(1), "case {i}: {}", stderr(&o));
        assert!(stdout(&o).is_empty(), "case {i}: stdout {}", stdout(&o));
        let e = stderr(&o);
        assert!(e.contains(first), "case {i}: `{first}` が無い: {e}");
        assert!(e.contains(second), "case {i}: `{second}` が無い: {e}");
        assert!(!e.contains("panicked at"), "case {i}: panic: {e}");
    }

    // 存在しないファイルも exit 1 で stdout を汚さない
    let missing = td.path.join("nope.toml");
    let o = denno(
        &td.path,
        &[],
        &[
            "serve-flash",
            "--config",
            missing.to_str().expect("utf8 path"),
            "--print-config",
        ],
    );
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty());
    assert!(stderr(&o).contains("読めない"), "{}", stderr(&o));
}

// ------------------------------------------------------- JSON サマリ (設定)

#[test]
fn config_summary_json_is_valid_typed_and_secret_free() {
    let file = parse_str(FILE_BODY, "c.toml").expect("FILE_BODY は妥当");
    let mut env = env_all();
    env.insert("DENNO_API_KEY".to_string(), SECRETS[0].to_string());
    let r = resolve(&[], &env, Some(&file)).expect("resolve");

    let text = r.render_json();
    assert!(!text.contains(SECRETS[0]), "JSON に秘密が入った");
    let v: serde_json::Value = serde_json::from_str(&text).expect("妥当な JSON");
    let obj = v.as_object().expect("object");
    assert_eq!(obj.len(), KEYS.len(), "キー数が KEYS と違う: {v}");

    for key in KEYS {
        let e = &v[key];
        assert_eq!(e["set"], true, "{key}: {e}");
        assert_eq!(e["source"], "env", "{key}: {e}");
        assert!(e["detail"].is_string(), "{key}: {e}");
        assert!(
            e["origin"].as_str().expect("origin").starts_with("env "),
            "{key}: {e}"
        );
        assert!(e["spec"]["kind"].is_string(), "{key}: {e}");
    }
    // 整数キーは JSON 数値 (文字列ではない)
    for key in ["port", "max_ctx", "max_tokens", "kv_slots"] {
        assert!(v[key]["value"].is_u64(), "{key}: {}", v[key]["value"]);
    }
    // 文字列キーは文字列
    for key in ["dir", "host", "name", "mtp_path", "steer_recipe", "vram_budget"] {
        assert!(v[key]["value"].is_string(), "{key}: {}", v[key]["value"]);
    }

    // render() の `# source:` と JSON の origin が一致する
    let rendered = r.render();
    for key in KEYS {
        let origin = v[key]["origin"].as_str().expect("origin");
        let needle = format!("# source: {origin}");
        assert!(rendered.contains(&needle), "{key}: `{needle}` が render に無い");
    }

    // 決定的 (2 回で同じ本文)
    assert_eq!(text, r.render_json());

    // 未設定キーは {set:false, source:"unset"}
    let r2 = resolve(&[], &BTreeMap::new(), None).expect("resolve");
    let v2: serde_json::Value =
        serde_json::from_str(&r2.render_json()).expect("妥当な JSON");
    for key in ["dir", "mtp_path", "kv_slots", "steer_recipe", "vram_budget"] {
        assert_eq!(v2[key]["set"], false, "{key}: {}", v2[key]);
        assert_eq!(v2[key]["source"], "unset", "{key}: {}", v2[key]);
    }
}
