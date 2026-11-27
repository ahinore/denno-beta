//! task 2009: 設定の表示経路 (`serve-flash --print-config`) の境界試験。
//!
//! 注: 現行 CLI に `denno config` という独立サブコマンドは無く、設定の解決結果を
//! 出すのは `denno serve-flash --print-config`。以下は実バイナリ
//! (`CARGO_BIN_EXE_denno`) を相手に次を固定する:
//!
//! 1. 正しい設定ファイルが全キーぶん解決され、`# source: config <path>` で出る。
//! 2. 壊れた設定 (構文 / 未知キー / 型違い / 範囲外 / 欠損ファイル) は
//!    非ゼロ終了・stdout 空・行番号付きメッセージになる。
//! 3. 診断出力は秘密名を名指しするが、その値は決して出さない。
//! 4. 機械可読サマリ (`config::render_json`) は妥当な JSON で、キー集合と
//!    型が文書化された形に一致し、秘密値を含まない。
//!
//! denno-cli は bin クレートなので、既存の `config_diag_*` と同じく
//! `#[path]` で `src/config.rs` を読む。GPU もモデルもネットワークも触らない。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ。Drop で丸ごと消す。
struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("denno2009_{}_{}_{}", std::process::id(), n, tag));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `denno` を空に近い環境で起動する (ホスト側の `DENNO_*` に左右されない)。
fn denno(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("denno を起動できない")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn config_arg(path: &Path) -> String {
    path.to_str().expect("temp path is UTF-8").to_string()
}

fn print_config(cfg: &Path) -> Output {
    denno(
        &[
            "serve-flash",
            "--print-config",
            "--config",
            &config_arg(cfg),
        ],
        &[],
    )
}

// ------------------------------------------------ 正しい設定ファイル

#[test]
fn valid_config_file_resolves_every_key_with_its_path() {
    let tmp = TmpDir::new("valid");
    let cfg = tmp.write(
        "flash.toml",
        "dir = \"/models/2009\"\n\
         host = \"cfg-host\"\n\
         port = 9101\n\
         max_ctx = 2048\n\
         name = \"cfg-name\"\n\
         max_tokens = 128\n\
         mtp_path = \"/models/2009/mtp.safetensors\"\n\
         kv_slots = 3\n\
         steer_recipe = \"/models/2009/recipe.json\"\n\
         vram_budget = 24000\n",
    );
    let o = print_config(&cfg);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert_eq!(o.status.code(), Some(0));

    let out = stdout(&o);
    assert!(
        out.starts_with("# denno serve-flash resolved config (cli > env > config > default)\n"),
        "ヘッダが無い: {out}"
    );
    let src = format!("config {}", cfg.display());
    let expected = [
        ("dir", "\"/models/2009\"".to_string()),
        ("host", "\"cfg-host\"".to_string()),
        ("port", "9101".to_string()),
        ("max_ctx", "2048".to_string()),
        ("name", "\"cfg-name\"".to_string()),
        ("max_tokens", "128".to_string()),
        ("mtp_path", "\"/models/2009/mtp.safetensors\"".to_string()),
        ("kv_slots", "3".to_string()),
        ("steer_recipe", "\"/models/2009/recipe.json\"".to_string()),
        // 整数で書いた vram_budget は文字列として保持される
        ("vram_budget", "\"24000\"".to_string()),
    ];
    for (key, value) in expected {
        let line = format!("{key} = {value}  # source: {src}");
        assert!(out.contains(&line), "`{line}` が無い: {out}");
    }
    // 全キーがファイル由来 (既定値の行が混ざらない)
    assert!(!out.contains("# source: default"), "{out}");
    assert!(!out.contains("<unset>"), "{out}");
}

// ------------------------------------------------ 壊れた設定ファイル

#[test]
fn invalid_value_syntax_is_rejected_with_line_number() {
    let tmp = TmpDir::new("syntax");
    let cfg = tmp.write("bad.toml", "dir = \"/m\"\nport = abc\n");
    let o = print_config(&cfg);
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout: {}", stdout(&o));
    let e = stderr(&o);
    assert!(e.contains(":2:"), "行番号が無い: {e}");
    assert!(e.contains("未対応"), "{e}");
    assert!(e.contains("abc"), "{e}");
}

#[test]
fn unknown_key_is_rejected_with_suggestion_and_valid_key_list() {
    let tmp = TmpDir::new("unknown");
    let cfg = tmp.write("unknown.toml", "por = 9101\n");
    let o = print_config(&cfg);
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout: {}", stdout(&o));
    let e = stderr(&o);
    assert!(e.contains("未知のキー `por`"), "{e}");
    assert!(e.contains("もしかして: port"), "typo 候補が無い: {e}");
    assert!(e.contains("有効なキー: dir, host, port"), "{e}");
    assert!(e.contains(":1:"), "{e}");
}

#[test]
fn wrong_type_for_integer_key_is_rejected() {
    let tmp = TmpDir::new("wrongtype");
    let cfg = tmp.write("wrongtype.toml", "port = \"9101\"\n");
    let o = print_config(&cfg);
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty());
    let e = stderr(&o);
    assert!(e.contains("`port` は整数 0..=65535"), "{e}");
    assert!(e.contains("`9101`"), "{e}");
}

#[test]
fn out_of_range_integer_is_rejected() {
    let tmp = TmpDir::new("range");
    let cfg = tmp.write("range.toml", "kv_slots = 9\n");
    let o = print_config(&cfg);
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty());
    let e = stderr(&o);
    assert!(e.contains("`kv_slots` の範囲は 0..=8"), "{e}");
    assert!(e.contains("9"), "{e}");
}

#[test]
fn missing_config_file_is_rejected_without_partial_output() {
    let tmp = TmpDir::new("missing");
    let missing = tmp.path.join("does-not-exist.toml");
    assert!(!missing.exists());
    let o = print_config(&missing);
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout: {}", stdout(&o));
    let e = stderr(&o);
    assert!(e.contains("読めない"), "{e}");
    assert!(e.contains(&missing.display().to_string()), "{e}");
}

// ------------------------------------------------ 秘密値の非漏洩

#[test]
fn cli_diagnostics_name_secrets_but_never_print_their_values() {
    let o = denno(
        &["serve-flash", "--print-config"],
        &[
            ("DENNO_API_KEY", "sk-live-2009-aaaa"),
            ("DENNO_HF_TOKEN", "hf_2009_bbbb"),
            ("DENNO_DB_PASSWORD", "pw-2009-cccc"),
        ],
    );
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let all = format!("{}{}", stdout(&o), stderr(&o));
    for secret in ["sk-live-2009-aaaa", "hf_2009_bbbb", "pw-2009-cccc"] {
        assert!(!all.contains(secret), "秘密が漏れた: {all}");
    }
    // 名前は出る (何が設定されているかは分かる)
    let e = stderr(&o);
    for name in ["DENNO_API_KEY", "DENNO_HF_TOKEN", "DENNO_DB_PASSWORD"] {
        assert!(e.contains(name), "{name} が報告されない: {e}");
    }
}

// ------------------------------------------------ 機械可読サマリ (JSON)

fn resolved_from(text: &str) -> config::Resolved {
    let file = config::parse_str(text, "inline.toml").expect("parse");
    config::resolve(&[], &BTreeMap::new(), Some(&file)).expect("resolve")
}

#[test]
fn json_summary_is_valid_json_with_documented_shape() {
    let r = resolved_from("dir = \"/m\"\nport = 9101\n");
    let text = r.render_json();
    let v: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("壊れた JSON ({e}): {text}"));

    let obj = v.as_object().expect("object");
    assert_eq!(obj.len(), config::KEYS.len(), "{v}");
    for key in config::KEYS {
        assert!(obj.contains_key(key), "`{key}` が無い: {v}");
    }

    // 設定ファイル由来の整数キー
    let port = &v["port"];
    assert_eq!(port["set"], serde_json::json!(true));
    assert_eq!(port["value"], serde_json::json!(9101));
    assert_eq!(port["source"], serde_json::json!("config"));
    assert_eq!(port["detail"], serde_json::json!("inline.toml"));
    assert_eq!(port["origin"], serde_json::json!("config inline.toml"));
    assert_eq!(port["spec"]["kind"], serde_json::json!("int"));
    assert_eq!(port["spec"]["min"], serde_json::json!(0));
    assert_eq!(port["spec"]["max"], serde_json::json!(65535));

    // 既定値の文字列キー
    let host = &v["host"];
    assert_eq!(host["set"], serde_json::json!(true));
    assert_eq!(host["value"], serde_json::json!("127.0.0.1"));
    assert_eq!(host["source"], serde_json::json!("default"));
    assert_eq!(host["spec"]["kind"], serde_json::json!("str"));

    // 未設定キーは set/source の 2 フィールドだけ
    let mtp = &v["mtp_path"];
    assert_eq!(mtp["set"], serde_json::json!(false));
    assert_eq!(mtp["source"], serde_json::json!("unset"));
    assert_eq!(
        mtp.as_object().map(|m| m.len()),
        Some(2),
        "未設定キーの形: {mtp}"
    );

    // render_json は summary_json の整形版
    assert_eq!(r.summary_json(), v);
}

#[test]
fn json_summary_ignores_secret_env_and_keeps_only_config_keys() {
    let mut env = BTreeMap::new();
    env.insert(
        "DENNO_API_KEY".to_string(),
        "sk-live-2009-json-secret".to_string(),
    );
    env.insert("DENNO_FLASH_PORT".to_string(), "9102".to_string());
    let r = config::resolve(&[], &env, None).expect("resolve");
    let text = r.render_json();
    assert!(
        !text.contains("sk-live-2009-json-secret"),
        "秘密が漏れた: {text}"
    );

    let v: serde_json::Value = serde_json::from_str(&text).expect("valid json");
    assert_eq!(v.as_object().map(|m| m.len()), Some(config::KEYS.len()));
    // env 由来は detail に env 名だけを持つ
    assert_eq!(v["port"]["source"], serde_json::json!("env"));
    assert_eq!(v["port"]["detail"], serde_json::json!("DENNO_FLASH_PORT"));
    assert_eq!(v["port"]["value"], serde_json::json!(9102));
    assert!(v.get("DENNO_API_KEY").is_none(), "{v}");
}

// ------------------------------------------------ --json フラグの境界

#[test]
fn print_config_has_no_json_flag_and_emits_no_partial_text() {
    // 機械可読表現は `config::render_json` (上で検証) が持ち、CLI フラグは未配線。
    // 未知フラグは clap が usage エラー (終了コード 2) にし、stdout は空のまま。
    let o = denno(&["serve-flash", "--print-config", "--json"], &[]);
    assert_eq!(o.status.code(), Some(2), "stderr: {}", stderr(&o));
    assert!(stdout(&o).is_empty(), "stdout: {}", stdout(&o));
    let e = stderr(&o);
    assert!(e.contains("--json"), "未知フラグが報告されない: {e}");
    assert!(!e.contains("resolved config"), "設定本文が出た: {e}");
}
