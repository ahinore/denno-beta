//! task 3389: denno-cli の環境変数伏せ字マトリクス。
//!
//! 見ていること:
//!
//! 1. 秘密っぽい名前 (`*KEY*` / `*TOKEN*` / `*SECRET*` / `*AUTH*` / `*PASS*`) は
//!    名前だけで伏せる (`config::diag::is_secret_name`)。区切りが `-` でも、
//!    小文字でも同じ。`APIKEY` のように区切り無しで `KEY` が続く綴りも伏せる。
//! 2. 数値リミットとして明示許可された `DENNO_FLASH_MAX_TOKENS` /
//!    `DENNO_MAX_TOKENS` だけは値を出す。綴り違い (`DENNO_FLASH_MAX_TOKENS_X`
//!    など) は伏せる (fail-closed)。
//! 3. `denno doctor --json` とテキスト表示が同じ判定を使い、生の値が
//!    stdout / stderr のどこにも出ない。
//! 4. `config::diag` の診断文も値を載せない (`max_tokens` の実値だけは載る)。
//!
//! denno-cli は bin クレートなので、純関数は `#[path]` で実ファイルを取り込み、
//! プロセス全体の挙動は実バイナリ (`CARGO_BIN_EXE_denno`) で見る。
//! GPU・ネットワークは使わない (`doctor` は読み取りだけ)。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::process::{Command, Output};

use config::diag::{diagnose, diagnose_env, is_secret_name, NON_SECRET_VALUE_NAMES};

/// 秘密として伏せるべき名前。`doctor` は `DENNO_` 接頭辞だけを列挙するので、
/// バイナリ側のマトリクスにはこの配列をそのまま使う。
const SECRET_NAMES: [&str; 21] = [
    // *KEY*
    "DENNO_API_KEY",
    "DENNO_API_KEYS",
    "DENNO_APIKEY",
    "DENNO_KEY_FILE",
    "DENNO_PRIVATE_KEY",
    "DENNO_WEBHOOK_KEY",
    "DENNO_ACCESS_KEY_ID",
    "DENNO_X-API-KEY",
    // *TOKEN*
    "DENNO_HF_TOKEN",
    "DENNO_BOT_TOKEN",
    "DENNO_TOKEN",
    "DENNO_FLASH_MAX_TOKEN",
    "DENNO_FLASH_MAX_TOKENS_X",
    // *SECRET*
    "DENNO_SECRET",
    "DENNO_CLIENT_SECRET",
    // *AUTH*
    "DENNO_AUTH_HEADER",
    "DENNO_AUTHORIZATION",
    // *PASS*
    "DENNO_PASS",
    "DENNO_DB_PASS",
    "DENNO_PASSWORD",
    "DENNO_PASSPHRASE",
];

/// 値をそのまま出してよい名前 (数値リミットと、秘密に見えない設定名)。
const VISIBLE_NAMES: [(&str, &str); 7] = [
    ("DENNO_FLASH_MAX_TOKENS", "256"),
    ("DENNO_MAX_TOKENS", "512"),
    ("DENNO_MAX_CTX", "8192"),
    ("DENNO_FLASH_PORT", "8098"),
    ("DENNO_MODEL_DIR", "/models/3389"),
    ("DENNO_KEYRING_DIR_X", "/keyring/3389"),
    ("DENNO_EXPERT_CACHE_MB", "2048"),
];

/// 1 本ごとに違う番兵値。どの値も出力に出てはいけない。
fn sentinel(i: usize) -> String {
    format!("SENTINEL-3389-{i:02}-DO-NOT-PRINT")
}

fn denno(envs: &[(&str, String)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", "/nonexistent-denno3389-home");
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

fn json(o: &Output) -> serde_json::Value {
    serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("bad json ({e}):\n{}\nstderr:\n{}", stdout(o), stderr(o)))
}

fn entry<'a>(v: &'a serde_json::Value, key: &str) -> &'a serde_json::Value {
    v["env"]["entries"]
        .as_array()
        .expect("env.entries array")
        .iter()
        .find(|e| e["key"] == key)
        .unwrap_or_else(|| panic!("{key} missing from env entries: {v}"))
}

fn redacted_keys(v: &serde_json::Value) -> Vec<String> {
    v["env"]["redacted_keys"]
        .as_array()
        .expect("redacted_keys array")
        .iter()
        .map(|x| x.as_str().expect("string").to_string())
        .collect()
}

// ---------------------------------------------------------------------------
// 1. 名前だけの判定 (純関数)
// ---------------------------------------------------------------------------

#[test]
fn every_secret_pattern_is_redacted_by_name_only() {
    for (i, name) in SECRET_NAMES.iter().enumerate() {
        assert!(is_secret_name(name), "{name} should be redacted");
        // 小文字・区切り違いでも同じ判定 (doctor は大文字だけ列挙するが、
        // 設定ファイルのキー経由では小文字が来る)。
        let lower = name.to_ascii_lowercase();
        assert!(is_secret_name(&lower), "{lower} should be redacted");
        // 値は見ない: 何を渡しても判定が変わらない。
        let _ = i;
    }
}

#[test]
fn numeric_limit_names_stay_visible_and_near_misses_are_redacted() {
    for name in NON_SECRET_VALUE_NAMES {
        assert!(!is_secret_name(name), "{name} must stay visible");
    }
    // allowlist の綴りを少し変えた名前は伏せる (fail-closed)。
    for name in [
        "DENNO_FLASH_MAX_TOKENS_X",
        "X_DENNO_FLASH_MAX_TOKENS",
        "DENNO_FLASH_MAX_TOKEN",
        "DENNO_MAX_TOKENS2",
        "DENNO_PASS_MAX_TOKENS",
        "denno_flash_max_tokens",
    ] {
        assert!(is_secret_name(name), "{name} should stay redacted");
    }
}

#[test]
fn non_secret_config_names_are_not_redacted() {
    for (name, _) in VISIBLE_NAMES {
        assert!(!is_secret_name(name), "{name} should be visible");
    }
    // 1 語の `KEYRING` / `MONKEY` は語分割で一致しないので巻き込まない。
    for name in [
        "DENNO_KEYRING_DIR_X",
        "DENNO_MONKEY_MODE",
        "DENNO_MAX_CTX",
        "DENNO_MODEL_DIR",
    ] {
        assert!(!is_secret_name(name), "{name} should be visible");
    }
    // 接頭辞の無い設定キーでも同じ規約。
    for name in [
        "x-api-key",
        "api_key",
        "password",
        "client_secret",
        "auth_header",
    ] {
        assert!(is_secret_name(name), "{name} should be redacted");
    }
    // 設定ファイルのキーは `secret_name_for_key` で env 名に寄せてから判定する
    // (`max_tokens` → `DENNO_FLASH_MAX_TOKENS` = 許可済み)。生のキー名だけを見ると
    // `max_tokens` は `*TOKEN*` に当たるので、ここでは env 名に寄らないキーを見る。
    for name in ["monkey", "keyring", "max_ctx", "port", "vram_budget"] {
        assert!(!is_secret_name(name), "{name} should be visible");
    }
}

// ---------------------------------------------------------------------------
// 2. doctor の実出力 (JSON)
// ---------------------------------------------------------------------------

#[test]
fn doctor_json_redacts_the_whole_secret_matrix() {
    let mut envs: Vec<(&str, String)> = SECRET_NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| (*name, sentinel(i)))
        .collect();
    for (name, value) in VISIBLE_NAMES {
        envs.push((name, value.to_string()));
    }

    let o = denno(&envs, &["doctor", "--json"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let v = json(&o);
    let red = redacted_keys(&v);

    for (i, name) in SECRET_NAMES.iter().enumerate() {
        let e = entry(&v, name);
        assert_eq!(e["value"], "<redacted>", "{name}: {e}");
        assert_eq!(e["redacted"], true, "{name}: {e}");
        assert!(
            red.iter().any(|k| k == name),
            "{name} missing from redacted_keys: {red:?}"
        );
    }

    for (name, want) in VISIBLE_NAMES {
        let e = entry(&v, name);
        assert_eq!(e["value"], want, "{name}: {e}");
        assert_eq!(e["redacted"], false, "{name}: {e}");
        assert!(
            !red.iter().any(|k| k == name),
            "{name} wrongly in redacted_keys: {red:?}"
        );
    }

    // 生の値は JSON にも stderr にも 1 バイトも出ない。
    let raw = format!("{}{}", stdout(&o), stderr(&o));
    for i in 0..SECRET_NAMES.len() {
        let s = sentinel(i);
        assert!(!raw.contains(&s), "{s} leaked:\n{raw}");
    }
    // 名前は出してよい (どの変数が伏せられたか分かる)。
    for name in SECRET_NAMES {
        assert!(raw.contains(name), "{name} name missing from output");
    }
}

#[test]
fn doctor_text_redacts_the_whole_secret_matrix() {
    let mut envs: Vec<(&str, String)> = SECRET_NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| (*name, sentinel(i)))
        .collect();
    for (name, value) in VISIBLE_NAMES {
        envs.push((name, value.to_string()));
    }

    let o = denno(&envs, &["doctor"]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let t = stdout(&o);

    for (i, name) in SECRET_NAMES.iter().enumerate() {
        let want = format!("{name}=<redacted>");
        assert!(t.contains(&want), "{want} missing:\n{t}");
        let s = sentinel(i);
        assert!(!t.contains(&s), "{s} leaked:\n{t}");
    }
    for (name, want) in VISIBLE_NAMES {
        let line = format!("{name}={want}");
        assert!(t.contains(&line), "{line} missing:\n{t}");
    }
}

// ---------------------------------------------------------------------------
// 3. config::diag の診断文
// ---------------------------------------------------------------------------

#[test]
fn diag_messages_never_carry_secret_values() {
    for (i, name) in SECRET_NAMES.iter().enumerate() {
        let env: BTreeMap<String, String> = [(name.to_string(), sentinel(i))].into_iter().collect();
        let text: String = diagnose_env(&env)
            .iter()
            .map(|d| format!("{}\n", d.line()))
            .collect();
        assert!(!text.contains(&sentinel(i)), "{name} leaked: {text}");
        assert!(text.contains(name), "{name} name missing: {text}");
    }
}

#[test]
fn diag_keeps_numeric_max_tokens_value_visible() {
    let env: BTreeMap<String, String> = [
        ("DENNO_FLASH_MAX_TOKENS".to_string(), "8192".to_string()),
        ("DENNO_DB_PASS".to_string(), sentinel(0)),
    ]
    .into_iter()
    .collect();
    let cli = vec![("max_tokens", "1024".to_string())];
    let diags = diagnose(&cli, &env, None);
    let text: String = diags
        .iter()
        .map(|d| format!("{} {}\n", d.vars.join(","), d.message))
        .collect();

    let shadow = diags
        .iter()
        .find(|d| d.code == "env_shadowed_by_cli")
        .unwrap_or_else(|| panic!("env_shadowed_by_cli missing: {text}"));
    assert!(
        shadow.message.contains("8192"),
        "max_tokens の値が出ていない: {}",
        shadow.message
    );
    assert!(!text.contains(&sentinel(0)), "PASS の値が漏れた: {text}");
}
