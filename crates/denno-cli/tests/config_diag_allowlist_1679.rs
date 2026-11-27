//! task 1679: 起動時 `config::diag` の「エンジン env allowlist」と秘密伏せ字の端。
//!
//! task 1066 (診断の契約) と task 1611 (quiet フィルタの配線)、task 1496
//! (数値リミットの allowlist) の上に、境界だけを固定する:
//!
//! 1. denno-engine / denno-server が読む `DENNO_*` は、設定名に近くない限り
//!    起動時に「未知」と言わない。個別に 1 本ずつでも同じ (相互抑制ではない)。
//!    フィルタを外せば従来どおり全部出る = 黙っているのは分類の結果。
//! 2. 秘密名 (`*TOKEN*` / `*SECRET*` / `*PASSWORD*` / `*AUTH*` / `*_KEY`) は
//!    エンジン側の名前でも黙らない (読まれない鍵を設定している事故を見逃さない)。
//!    ただし値は絶対に出さず、名前だけを出す (fail-closed)。
//! 3. `DENNO_FLASH_MAX_TOKENS` は数値リミットなので値が見える — diag の
//!    上書きメッセージ、`denno doctor` の JSON / テキスト、`redacted_keys` の
//!    どこでも伏せない。allowlist は完全一致だけで、綴りが違えば伏せる。
//!
//! denno-cli は bin クレートなので、既存テストと同じく `#[path]` で
//! `src/config.rs` を読む。GPU もモデルも触らない (env を見るだけ)。
//! すべて決定的: プロセスの env は子プロセスで `env_clear` してから組む。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::process::{Command, Output};

use config::diag::{
    diagnose, diagnose_env, diagnose_env_with, diagnose_with, is_quiet_unknown, is_secret_name,
    known_env_vars, Diag, Level, NON_SECRET_VALUE_NAMES,
};

fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn all_text(diags: &[Diag]) -> String {
    diags
        .iter()
        .map(|d| format!("{} {}\n", d.vars.join(","), d.message))
        .collect()
}

fn unknown_vars(diags: &[Diag]) -> Vec<String> {
    diags
        .iter()
        .filter(|d| d.code == "env_unknown")
        .flat_map(|d| d.vars.iter().cloned())
        .collect()
}

/// denno-engine / denno-server が実際に読む `DENNO_*` の代表。
///
/// すべて設定名 (`DENNO_FLASH_*` など) から十分に遠いので、起動時診断では
/// 「未知」にならない。名前空間を横断するように選んである
/// (`PF_` / `EXPERT_` / `ATTN_` / `BF16_` / `CPU_` / `DEC_` / `CUDA_` /
/// `ALLOC_` / `BATCH_`)。
const ENGINE_ENVS: [(&str, &str); 14] = [
    ("DENNO_PF_EARLY_ROUTE", "0"),
    ("DENNO_PF_LM_TILE", "8"),
    ("DENNO_EXPERT_CACHE_MB", "2048"),
    ("DENNO_EXPERT_IQ_GPU", "1"),
    ("DENNO_EXPERT_VRAM_DYNAMIC", "1"),
    ("DENNO_ATTN_KPROF", "1"),
    ("DENNO_ATTN_FLASHDEC_TILE", "16"),
    ("DENNO_BF16_ACC", "1"),
    ("DENNO_CPU_GEMV_PAR", "4"),
    ("DENNO_DEC_HEAD_FAST", "1"),
    ("DENNO_CUDA_L2_PERSIST_MB", "32"),
    ("DENNO_ALLOC_KEEP_EXPERTS", "1"),
    ("DENNO_BATCH_SLOTS", "2"),
    ("DENNO_START_DROP_CACHE", "1"),
];

/// 値は伏せるが、名前は報告するエンジン側の秘密名。
const ENGINE_SECRET_ENVS: [(&str, &str); 3] = [
    ("DENNO_PREFIX_CACHE_MAX_TOKENS", "7331"),
    ("DENNO_MAX_PROMPT_TOKENS", "7332"),
    ("DENNO_EXPERT_VRAM_DYNAMIC_HYST_TOKENS", "7333"),
];

// ------------------------------------------------ エンジン env は黙る (allowlist)

#[test]
fn engine_envs_produce_no_startup_diagnostics() {
    let env = env_of(&ENGINE_ENVS);
    assert_eq!(
        diagnose_env_with(&env, true),
        Vec::new(),
        "エンジン env で起動時警告が出た"
    );
    // 解決も CLI 突き合わせも同じ env で静か
    assert_eq!(diagnose_with(&[], &env, None, true), Vec::new());
}

#[test]
fn each_engine_env_is_quiet_on_its_own() {
    // まとめて静かなのは「互いに打ち消し合っているから」ではないことを固定する。
    for (name, value) in ENGINE_ENVS {
        let d = diagnose_env_with(&env_of(&[(name, value)]), true);
        assert_eq!(d, Vec::new(), "{name} 単独で警告が出た: {d:?}");
    }
}

#[test]
fn engine_envs_are_reported_when_the_filter_is_off() {
    let env = env_of(&ENGINE_ENVS);
    let loud = diagnose_env(&env);
    assert_eq!(
        unknown_vars(&loud).len(),
        ENGINE_ENVS.len(),
        "フィルタ無しでは全部 unknown のはず: {loud:?}"
    );
    for (name, _) in ENGINE_ENVS {
        assert!(
            unknown_vars(&loud).iter().any(|v| v == name),
            "{name} が unfiltered で出ない: {loud:?}"
        );
        assert!(
            is_quiet_unknown(name),
            "{name} は quiet 対象のはず"
        );
    }
    // quiet 側が本当に分岐した証拠
    assert_ne!(diagnose_env(&env), diagnose_env_with(&env, true));
}

#[test]
fn engine_envs_are_not_config_names() {
    let known = known_env_vars();
    for (name, _) in ENGINE_ENVS {
        assert!(
            !known.contains(&name),
            "{name} が設定名として登録されている (print-config に出てしまう)"
        );
    }
}

#[test]
fn quiet_filter_still_keeps_denno_flash_and_secret_namespaces() {
    // `DENNO_FLASH_` は serve-flash の名前空間なので未知でも残す
    assert!(!is_quiet_unknown("DENNO_FLASH_FUTURE_KNOB"));
    // 秘密名はエンジン側でも黙らない (値は出さない)
    for (name, _) in ENGINE_SECRET_ENVS {
        assert!(!is_quiet_unknown(name), "{name} を黙らせてはいけない");
        assert!(is_secret_name(name), "{name} は秘密名のはず");
    }
    // `DENNO_` で始まらない名前は quiet の対象外
    assert!(!is_quiet_unknown("HOME"));
}

// -------------------------------- 秘密名のエンジン env は名前だけ出す (fail-closed)

#[test]
fn secret_named_engine_envs_keep_the_name_and_hide_the_value() {
    let env = env_of(&ENGINE_SECRET_ENVS);
    let d = diagnose_env_with(&env, true);
    assert_eq!(
        unknown_vars(&d).len(),
        ENGINE_SECRET_ENVS.len(),
        "{d:?}"
    );
    let text = all_text(&d);
    for (name, value) in ENGINE_SECRET_ENVS {
        assert!(text.contains(name), "{name} が報告されない: {text}");
        assert!(!text.contains(value), "{name} の値が漏れた: {text}");
    }
    // unknown は警告どまり (起動は止めない)
    assert!(d.iter().all(|x| x.level == Level::Warn), "{d:?}");
}

#[test]
fn secret_values_never_appear_in_the_line_format() {
    let env = env_of(&[
        ("DENNO_API_KEY", "sk-edge-1679-aaaa"),
        ("DENNO_HF_TOKEN", "hf_edge_1679_bbbb"),
        ("DENNO_DB_PASSWORD", "pw-edge-1679-cccc"),
        ("DENNO_CLIENT_SECRET", "cs-edge-1679-dddd"),
        ("DENNO_PF_LM_TILE", "8"),
    ]);
    let d = diagnose_env_with(&env, true);
    let lines: String = d.iter().map(|x| format!("{}\n", x.line())).collect();
    for secret in [
        "sk-edge-1679-aaaa",
        "hf_edge_1679_bbbb",
        "pw-edge-1679-cccc",
        "cs-edge-1679-dddd",
    ] {
        assert!(!lines.contains(secret), "秘密が漏れた: {lines}");
    }
    for name in [
        "DENNO_API_KEY",
        "DENNO_HF_TOKEN",
        "DENNO_DB_PASSWORD",
        "DENNO_CLIENT_SECRET",
    ] {
        assert!(lines.contains(name), "{name} が報告されない: {lines}");
    }
    assert!(!lines.contains("DENNO_PF_LM_TILE"), "{lines}");
}

// --------------------------------------- 数値リミット allowlist は完全一致だけ

#[test]
fn numeric_limit_allowlist_is_exact_match_only() {
    assert_eq!(
        NON_SECRET_VALUE_NAMES,
        ["DENNO_FLASH_MAX_TOKENS", "DENNO_MAX_TOKENS"]
    );
    for name in NON_SECRET_VALUE_NAMES {
        assert!(!is_secret_name(name), "{name} は見えてよい");
    }
    // 1 文字でも違えば伏せる (接尾辞・前置・大小・複数形)
    for name in [
        "DENNO_FLASH_MAX_TOKEN",
        "DENNO_FLASH_MAX_TOKENS_X",
        "X_DENNO_FLASH_MAX_TOKENS",
        "DENNO_MAX_TOKENS2",
        "denno_flash_max_tokens",
        "DENNO_SECRET_MAX_TOKENS",
    ] {
        assert!(is_secret_name(name), "{name} は伏せるはず");
    }
}

#[test]
fn max_tokens_env_is_visible_and_never_redacted_in_diag() {
    let env = env_of(&[("DENNO_FLASH_MAX_TOKENS", "640")]);
    // 単独では警告なし (設定名として既知、範囲内)
    assert_eq!(diagnose_env_with(&env, true), Vec::new());
    assert_eq!(diagnose(&[], &env, None), Vec::new());

    // CLI が上書きしても、実値は伏せずに両方出す
    let cli = vec![("max_tokens", "128".to_string())];
    let d = diagnose(&cli, &env, None);
    let x = d
        .iter()
        .find(|x| x.code == "env_shadowed_by_cli")
        .unwrap_or_else(|| panic!("env_shadowed_by_cli が無い: {d:?}"));
    assert!(x.vars.iter().any(|v| v == "DENNO_FLASH_MAX_TOKENS"), "{x:?}");
    assert!(x.message.contains("640"), "{}", x.message);
    assert!(x.message.contains("128"), "{}", x.message);
    assert!(!x.message.contains("<redacted>"), "{}", x.message);
    // quiet でも同じ (quiet は unknown の分類だけを変える)
    assert_eq!(d, diagnose_with(&cli, &env, None, true));
}

// --------------------------------------------------------------- CLI (バイナリ)

fn denno(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn denno")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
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

#[test]
fn cli_engine_env_is_silent_and_max_tokens_is_printed() {
    let mut envs: Vec<(&str, &str)> = ENGINE_ENVS.to_vec();
    envs.push(("DENNO_FLASH_MAX_TOKENS", "640"));
    envs.push(("DENNO_FLASH_HOST", "127.0.0.1"));
    let o = denno(&["serve-flash", "--print-config"], &envs);
    assert!(o.status.success(), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(
        !e.contains("[flash] env:"),
        "エンジン env で起動時警告が出た: {e}"
    );
    // 値はそのまま出る (伏せ字にならない)
    let out = stdout(&o);
    assert!(
        out.contains("max_tokens = 640  # source: env DENNO_FLASH_MAX_TOKENS"),
        "{out}"
    );
    assert!(!out.contains("<redacted>"), "{out}");
    assert!(out.contains("host = \"127.0.0.1\""), "{out}");
}

#[test]
fn cli_secret_env_is_named_but_never_printed() {
    let mut envs: Vec<(&str, &str)> = ENGINE_ENVS.to_vec();
    envs.push(("DENNO_API_KEY", "sk-cli-1679-eeee"));
    envs.push(("DENNO_DB_PASSWORD", "pw-cli-1679-ffff"));
    let o = denno(&["serve-flash", "--print-config"], &envs);
    assert!(o.status.success(), "stderr:\n{}", stderr(&o));
    let e = stderr(&o);
    assert!(e.contains("[warn] DENNO_API_KEY:"), "{e}");
    assert!(e.contains("[warn] DENNO_DB_PASSWORD:"), "{e}");
    let all = format!("{}{}", stdout(&o), stderr(&o));
    assert!(!all.contains("sk-cli-1679-eeee"), "秘密が漏れた: {all}");
    assert!(!all.contains("pw-cli-1679-ffff"), "秘密が漏れた: {all}");
}

#[test]
fn cli_doctor_shows_the_limit_and_redacts_secrets() {
    let mut envs: Vec<(&str, &str)> = ENGINE_ENVS.to_vec();
    envs.push(("DENNO_FLASH_MAX_TOKENS", "640"));
    envs.push(("DENNO_API_KEY", "sk-doc-1679-gggg"));
    envs.push(("DENNO_HF_TOKEN", "hf_doc_1679_hhhh"));
    envs.push(("DENNO_DB_PASSWORD", "pw-doc-1679-iiii"));

    let o = denno(&["doctor", "--json"], &envs);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr(&o));
    let v: serde_json::Value =
        serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("bad json ({e})"));

    let mt = entry(&v, "DENNO_FLASH_MAX_TOKENS");
    assert_eq!(mt["value"], "640", "{mt}");
    assert_eq!(mt["redacted"], false, "{mt}");
    assert!(
        !redacted_keys(&v)
            .iter()
            .any(|k| k == "DENNO_FLASH_MAX_TOKENS"),
        "{:?}",
        redacted_keys(&v)
    );

    let red = redacted_keys(&v);
    for key in ["DENNO_API_KEY", "DENNO_HF_TOKEN", "DENNO_DB_PASSWORD"] {
        let e = entry(&v, key);
        assert_eq!(e["value"], "<redacted>", "{key}: {e}");
        assert_eq!(e["redacted"], true, "{key}: {e}");
        assert!(red.iter().any(|k| k == key), "{key} missing from {red:?}");
    }

    // エンジン env は doctor では (秘密でないので) 値ごと見える
    let tile = entry(&v, "DENNO_PF_LM_TILE");
    assert_eq!(tile["value"], "8", "{tile}");
    assert_eq!(tile["redacted"], false, "{tile}");

    let all = format!("{}{}", stdout(&o), stderr(&o));
    for secret in ["sk-doc-1679-gggg", "hf_doc_1679_hhhh", "pw-doc-1679-iiii"] {
        assert!(!all.contains(secret), "秘密が漏れた: {all}");
    }

    // テキスト表示でも数値は出て秘密は出ない
    let t = denno(&["doctor"], &envs);
    assert_eq!(t.status.code(), Some(0), "stderr:\n{}", stderr(&t));
    let text = stdout(&t);
    assert!(text.contains("DENNO_FLASH_MAX_TOKENS=640"), "{text}");
    assert!(text.contains("DENNO_API_KEY=<redacted>"), "{text}");
    assert!(!text.contains("sk-doc-1679-gggg"), "{text}");
}

#[test]
fn cli_clean_env_has_no_diagnostic_lines() {
    let o = denno(&["serve-flash", "--print-config"], &[]);
    assert!(o.status.success(), "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains("[flash] env:"), "{}", stderr(&o));
    assert!(stdout(&o).contains("host = "), "{}", stdout(&o));
}
