//! task 3169: denno-cli の env 解釈マトリクスを doctor / info / serve-flash の
//! 3 面で突き合わせる。
//!
//! 見ていること:
//!
//! 1. **真偽値** (`1` / `0` / `true` / `false` / `yes` / `no` / 空 / 空白) の
//!    解釈が純関数ごとに決まっていること。既定 on のフラグは `0` / `false` /
//!    `no` / `off` だけ off (task 4276 で `DENNO_KV_RADIX` もこの群に入った)。
//!    空白・大文字・桁あふれは「その他」= 既定に落ちる。
//! 2. **数値** の解釈が `config::resolve` と serve-flash の純関数で一致すること
//!    (前後の空白と先頭 `+` は読み、負・非数・桁あふれは既定 / エラー)。
//! 3. **診断** が同じであること: 同じ env に対して
//!    - `doctor --json` は値を 1 バイトも変えずに列挙する (変換しない)
//!    - `info` は `DENNO_*` を読まないので出力が変わらない
//!    - `serve-flash --print-config` は `config::diag` の全行を stderr に出し、
//!      Error があれば非 0 で止まる
//! 4. **`DENNO_AUTO_CONFIG` の実行時解釈**。env の `1` / `true` / `yes` は
//!    auto 計画であって「1 MiB の固定予算」ではない。実行時の
//!    `vram_budget` に env を混ぜない (`config::runtime_vram_budget`)。
//!
//! denno-cli は bin クレートなので crate 内部へは触れない。純関数は `#[path]`
//! で実ファイルを取り込み、プロセス全体の挙動は実バイナリ
//! (`CARGO_BIN_EXE_denno`) で見る。GPU・ネットワークは使わない
//! (serve-flash は解決だけで終わる。`--port 0` も使わない)。

#[path = "../src/config.rs"]
mod config;
#[path = "../src/flash_batch.rs"]
mod flash_batch;
#[path = "../src/kv_radix.rs"]
#[allow(dead_code)]
mod kv_radix;
#[path = "../src/serve_flash_env.rs"]
#[allow(dead_code)]
mod serve_flash_env;
#[path = "../src/serve_metrics.rs"]
#[allow(dead_code)]
mod serve_metrics;

use std::collections::BTreeMap;
use std::process::{Command, Output};

use config::diag::{diagnose, diagnose_env, Level};
use config::{parse_str, resolve, runtime_vram_budget, Source};

/// 真偽値・数値・パスのどれとしても解釈されうる値。
const VALUES: [&str; 12] = [
    "0",
    "1",
    "true",
    "false",
    "yes",
    "no",
    "",
    "  ",
    "-1",
    "65536",
    "9",
    "18446744073709551616",
];

/// 代表的な env 名と、それに対応する設定キー。
const VARS: [(&str, &str); 5] = [
    ("DENNO_FLASH_PORT", "port"),
    ("DENNO_FLASH_MAX_CTX", "max_ctx"),
    ("DENNO_KV_SLOTS", "kv_slots"),
    ("DENNO_AUTO_CONFIG", "vram_budget"),
    ("DENNO_FLASH_DIR", "dir"),
];

fn env_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// `denno` を最小 env で起動する。親の `DENNO_*` を落とし、`HOME` は
/// 存在しない一時パスに固定する (info のキャッシュ根を空にする)。
fn denno(envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_denno"));
    c.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/nonexistent-denno3169-home");
    for (k, v) in envs {
        c.env(k, v);
    }
    c.args(args);
    c.output().expect("run denno")
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_no_panic(out: &Output, ctx: &str) {
    let err = stderr_of(out);
    assert!(!err.contains("panicked at"), "{ctx}: panic:\n{err}");
    assert_ne!(out.status.code(), Some(101), "{ctx}: exit 101:\n{err}");
}

/// stderr の `[flash] env: ...` 行 (診断だけ) を取り出す。
fn diag_lines(stderr: &str) -> Vec<String> {
    stderr
        .lines()
        .filter_map(|l| l.strip_prefix("[flash] env: ").map(str::to_string))
        .collect()
}

fn codes(diags: &[config::diag::Diag]) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = diags.iter().map(|d| d.code).collect();
    v.sort_unstable();
    v
}

// ---------------------------------------------------------------------------
// 1. 真偽値のマトリクス (純関数)
// ---------------------------------------------------------------------------

#[test]
fn default_on_flags_only_turn_off_on_0_false_no() {
    // 既定 on の 3 フラグ + metrics のゲートは同じ規約 (task 3754)。
    // 前後の空白は無視、大文字小文字は区別しない。on/off の明示表記だけが
    // 効き、未知の値は既定 on に落ちる。
    let cases: &[(Option<&str>, bool)] = &[
        (None, true),
        (Some(""), true),
        (Some("  "), true),
        (Some("1"), true),
        (Some("true"), true),
        (Some("yes"), true),
        (Some("on"), true),
        (Some(" ON "), true),
        (Some("0"), false),
        (Some("false"), false),
        (Some("no"), false),
        (Some("off"), false),
        (Some(" 0 "), false),
        (Some("FALSE"), false),
        (Some("No"), false),
        (Some("00"), true),
        (Some("-1"), true),
        (Some("2"), true),
        (Some("18446744073709551616"), true),
    ];
    for &(input, want) in cases {
        assert_eq!(
            serve_flash_env::aux_ctx_enabled(input),
            want,
            "AUX_CTX {input:?}"
        );
        assert_eq!(
            serve_flash_env::model_reuse_enabled(input),
            want,
            "MODEL_REUSE {input:?}"
        );
        assert_eq!(
            serve_flash_env::prefix_splice_enabled(input),
            want,
            "PREFIX_SPLICE {input:?}"
        );
        assert_eq!(
            serve_metrics::enabled_from_value(input),
            want,
            "DENNO_METRICS {input:?}"
        );
    }
}

#[test]
fn default_on_radix_flag_is_off_only_by_false_spellings() {
    // task 4276: 既定 on。`0` / `false` / `no` / `off` だけ off。
    let cases: &[(Option<&str>, bool)] = &[
        (None, true),
        (Some(""), true),
        (Some("  "), true),
        (Some("0"), false),
        (Some("false"), false),
        (Some("no"), false),
        (Some("off"), false),
        (Some(" OFF "), false),
        (Some("TRUE"), true),
        (Some("Yes"), true),
        (Some(" 1 "), true),
        (Some("1"), true),
        (Some("true"), true),
        (Some("yes"), true),
        (Some("on"), true),
        // typo は既定 (on) に落ちる。
        (Some("2"), true),
        (Some("x"), true),
    ];
    for &(input, want) in cases {
        assert_eq!(kv_radix::kv_radix_enabled(input), want, "{input:?}");
    }
}

// ---------------------------------------------------------------------------
// 2. 数値のマトリクス: config と serve-flash の純関数が一致する
// ---------------------------------------------------------------------------

/// `DENNO_KV_SLOTS` は config が 0..=8 を検査し、serve-flash は 1..=8 以外を
/// 既定 2 に落とす。0 は「未指定」なので両方 2 になる。
#[test]
fn kv_slots_interpretation_matches_between_config_and_serve_flash() {
    for v in [
        "0",
        "1",
        "8",
        "9",
        "-1",
        " 3 ",
        "+3",
        "",
        "  ",
        "true",
        "18446744073709551616",
    ] {
        let env = env_map(&[("DENNO_KV_SLOTS", v)]);
        let pure = serve_flash_env::kv_slots_from(Some(v));
        match resolve(&[], &env, None) {
            Ok(r) => {
                let n = r.number("kv_slots").expect("解決済みなら数値").unwrap_or(0);
                let want = if (1..=8).contains(&n) { n as usize } else { 2 };
                assert_eq!(pure, want, "DENNO_KV_SLOTS={v:?}");
            }
            Err(_) => assert_eq!(pure, 2, "config が弾く値は既定 2: {v:?}"),
        }
    }
}

/// 整数キーは前後の空白と先頭 `+` を読み、負・非数・範囲外・桁あふれは
/// エラーにする。エラーメッセージは変数名と出所を名指しする。
#[test]
fn integer_keys_trim_and_reject_out_of_range_or_overflow() {
    let ok = [
        ("DENNO_FLASH_PORT", "port", " 9001 ", 9001u64),
        ("DENNO_FLASH_PORT", "port", "+9002", 9002),
        ("DENNO_FLASH_PORT", "port", "0", 0),
        ("DENNO_FLASH_PORT", "port", "65535", 65535),
        ("DENNO_FLASH_MAX_CTX", "max_ctx", " 4096 ", 4096),
        ("DENNO_FLASH_MAX_CTX", "max_ctx", "1", 1),
    ];
    for (name, key, raw, want) in ok {
        let env = env_map(&[(name, raw)]);
        let r = resolve(&[], &env, None).expect("解決");
        assert_eq!(r.number(key).unwrap(), Some(want), "{name}={raw:?}");
        assert_eq!(r.source(key), Some(Source::Env), "{name}");
    }

    let bad = [
        ("DENNO_FLASH_PORT", "port", "65536"),
        ("DENNO_FLASH_PORT", "port", "-1"),
        ("DENNO_FLASH_PORT", "port", "true"),
        ("DENNO_FLASH_PORT", "port", "18446744073709551616"),
        ("DENNO_FLASH_MAX_CTX", "max_ctx", "0"),
        ("DENNO_FLASH_MAX_CTX", "max_ctx", "NaN"),
        ("DENNO_KV_SLOTS", "kv_slots", "9"),
        ("DENNO_KV_SLOTS", "kv_slots", "false"),
    ];
    for (name, key, raw) in bad {
        let env = env_map(&[(name, raw)]);
        let e = resolve(&[], &env, None).expect_err("弾かれるはず");
        assert!(e.contains(&format!("`{key}`")), "{name}={raw:?}: {e}");
        assert!(e.contains(name), "出所の変数名が無い: {e}");
    }
}

// ---------------------------------------------------------------------------
// 3. 診断コードのマトリクス (純関数)
// ---------------------------------------------------------------------------

/// 値ごとの期待コードを、実装とは別にここで組み立てて突き合わせる。
fn expected_codes(name: &str, value: &str) -> Vec<&'static str> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return vec!["env_empty"];
    }
    match name {
        "DENNO_FLASH_PORT" | "DENNO_FLASH_MAX_CTX" | "DENNO_KV_SLOTS" => {
            let (min, max) = match name {
                "DENNO_FLASH_PORT" => (0u64, 65535u64),
                "DENNO_FLASH_MAX_CTX" => (1, u32::MAX as u64),
                _ => (0, 8),
            };
            match trimmed.parse::<u64>() {
                Ok(n) if n < min || n > max => vec!["env_out_of_range"],
                Ok(0) if name == "DENNO_KV_SLOTS" => vec!["kv_slots_legacy_zero"],
                Ok(_) => vec![],
                Err(_) => vec!["env_not_integer"],
            }
        }
        "DENNO_AUTO_CONFIG" => {
            let ok = matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes" | "auto" | "0" | "false" | "off" | "no"
            );
            if ok {
                vec![]
            } else {
                vec!["auto_config_spelling"]
            }
        }
        // パス / 文字列キーは型検査をしない (空だけが警告)。
        _ => vec![],
    }
}

#[test]
fn diagnostic_codes_follow_the_matrix() {
    for (name, _key) in VARS {
        for value in VALUES {
            let diags = diagnose_env(&env_map(&[(name, value)]));
            let got = codes(&diags);
            let mut want = expected_codes(name, value);
            want.sort_unstable();
            assert_eq!(got, want, "{name}={value:?}: {diags:?}");
        }
    }
}

/// 秘密名の値は診断に出さない (名前だけ)。マトリクスのどの値でも同じ。
#[test]
fn secret_values_never_reach_the_message() {
    const SECRET: &str = "SENTINEL-3169-DO-NOT-PRINT";
    let diags = diagnose_env(&env_map(&[("DENNO_API_KEY", SECRET)]));
    let text: String = diags.iter().map(|d| format!("{}\n", d.line())).collect();
    assert!(!text.contains(SECRET), "値が漏れた: {text}");
    assert!(text.contains("DENNO_API_KEY"), "名前は出してよい: {text}");
}

// ---------------------------------------------------------------------------
// 4. 実行時の `vram_budget` に env を混ぜない
// ---------------------------------------------------------------------------

#[test]
fn runtime_vram_budget_excludes_env_but_keeps_cli_and_file() {
    // env の真偽値 / 数値は auto_requested が読む。ここには入れない。
    for v in [
        "1", "true", "yes", "on", "auto", "12000", "0", "false", "no",
    ] {
        let env = env_map(&[("DENNO_AUTO_CONFIG", v)]);
        let r = resolve(&[], &env, None).expect("解決");
        assert_eq!(r.source("vram_budget"), Some(Source::Env), "{v}");
        assert_eq!(runtime_vram_budget(&r), None, "env {v} を実行時予算にした");
    }

    // 設定ファイルの vram_budget は実行時の予算になる。
    let f = parse_str("vram_budget = \"auto\"\n", "c.toml").expect("設定");
    let r = resolve(&[], &BTreeMap::new(), Some(&f)).expect("解決");
    assert_eq!(runtime_vram_budget(&r).as_deref(), Some("auto"));

    // CLI が最優先。
    let cli = vec![("vram_budget", "12000".to_string())];
    let env = env_map(&[("DENNO_AUTO_CONFIG", "1")]);
    let r = resolve(&cli, &env, Some(&f)).expect("解決");
    assert_eq!(runtime_vram_budget(&r).as_deref(), Some("12000"));
    assert_eq!(r.source("vram_budget"), Some(Source::Cli));

    // 未設定なら None (auto 計画は env 側の判定に任せる)。
    let r = resolve(&[], &BTreeMap::new(), None).expect("解決");
    assert_eq!(runtime_vram_budget(&r), None);
}

/// `DENNO_AUTO_CONFIG=12000` は診断が「MiB は --vram-budget で渡す」と言う。
/// 以前は実行時にも固定予算として効いていた (診断と挙動の食い違い)。
#[test]
fn auto_config_numeric_env_is_only_a_diagnostic_warning() {
    for v in ["12000", "-1", "NaN"] {
        let diags = diagnose_env(&env_map(&[("DENNO_AUTO_CONFIG", v)]));
        assert_eq!(codes(&diags), vec!["auto_config_spelling"], "{v}");
        let r = resolve(&[], &env_map(&[("DENNO_AUTO_CONFIG", v)]), None).expect("解決");
        assert_eq!(runtime_vram_budget(&r), None, "{v}");
    }
    for v in ["1", "true", "yes", "on", "auto"] {
        let diags = diagnose_env(&env_map(&[("DENNO_AUTO_CONFIG", v)]));
        assert!(diags.is_empty(), "{v}: {diags:?}");
    }
}

// ---------------------------------------------------------------------------
// 5. doctor / info / serve-flash の突き合わせ (実バイナリ)
// ---------------------------------------------------------------------------

/// 同じ env を 3 面に与え、doctor は生値、info は無変化、serve-flash は
/// `config::diag` と同じ診断、という契約を固定する。
#[test]
fn doctor_info_and_serve_flash_agree_on_the_same_env() {
    let repo = "definitely-not-cached-3169";
    let baseline_info = denno(&[], &["info", repo]);
    assert_eq!(baseline_info.status.code(), Some(1));
    let base_out = stdout_of(&baseline_info);
    let base_err = stderr_of(&baseline_info);
    assert!(base_err.contains("not cached"), "{base_err}");

    for (name, key) in VARS {
        for value in VALUES {
            let ctx = format!("{name}={value:?}");

            // doctor: 生値のまま 1 エントリ。
            let d = denno(&[(name, value)], &["doctor", "--json"]);
            assert_no_panic(&d, &format!("doctor {ctx}"));
            assert_eq!(d.status.code(), Some(0), "doctor {ctx}: {}", stderr_of(&d));
            let v: serde_json::Value =
                serde_json::from_str(&stdout_of(&d)).expect("doctor --json は JSON 1 個");
            let hit = v["env"]["entries"]
                .as_array()
                .expect("env.entries")
                .iter()
                .find(|e| e["key"] == name)
                .unwrap_or_else(|| panic!("doctor {ctx}: エントリが無い"));
            assert_eq!(hit["value"], value, "doctor {ctx}: 値が化けた");
            assert_eq!(hit["redacted"], false, "doctor {ctx}: 不要に伏せた");

            // info: DENNO_* を読まないので出力が変わらない。
            let i = denno(&[(name, value)], &["info", repo]);
            assert_no_panic(&i, &format!("info {ctx}"));
            assert_eq!(i.status.code(), Some(1), "info {ctx}");
            assert_eq!(stdout_of(&i), base_out, "info {ctx}: stdout が変わった");
            assert_eq!(stderr_of(&i), base_err, "info {ctx}: stderr が変わった");

            // serve-flash --print-config: 診断は純関数と完全一致。
            let p = denno(&[(name, value)], &["serve-flash", "--print-config"]);
            assert_no_panic(&p, &format!("print-config {ctx}"));
            let diags = diagnose(&[], &env_map(&[(name, value)]), None);
            let err = stderr_of(&p);
            for d in &diags {
                let want = format!("[flash] env: {}", d.line());
                assert!(
                    err.contains(&want),
                    "print-config {ctx}: 診断行が無い: {want}\nstderr:\n{err}"
                );
            }
            assert_eq!(
                diag_lines(&err).len(),
                diags.len(),
                "print-config {ctx}: 診断行数が違う\nstderr:\n{err}"
            );
            let has_error = diags.iter().any(|d| d.level == Level::Error);
            assert_eq!(
                p.status.code(),
                Some(if has_error { 1 } else { 0 }),
                "print-config {ctx}: exit code\nstderr:\n{err}"
            );

            if !has_error {
                let body = stdout_of(&p);
                if value.trim().is_empty() {
                    let want = match key {
                        "port" => "port = 8098  # source: default".to_string(),
                        "max_ctx" => "max_ctx = 4096  # source: default".to_string(),
                        other => format!("# {other} = <unset>"),
                    };
                    assert!(
                        body.contains(&want),
                        "print-config {ctx}: 空値が既定に落ちていない: {want}\n{body}"
                    );
                } else {
                    assert!(
                        body.contains(&format!("# source: env {name}")),
                        "print-config {ctx}: 出所が env でない\n{body}"
                    );
                    // 整数キーは生値 (trim しない) がそのまま出る。
                    if matches!(key, "port" | "max_ctx" | "kv_slots") {
                        assert!(
                            body.contains(&format!("{key} = {value}  # source: env {name}")),
                            "print-config {ctx}: 整数キーの行が違う\n{body}"
                        );
                    }
                }
            }
        }
    }
}

/// 解決エラーになる env は、起動経路 (`--print-config` を付けない) でも
/// 同じ診断を出して非 0 で止まる (bind まで行かない)。
#[test]
fn startup_path_reports_the_same_errors_before_binding() {
    for (name, value) in [
        ("DENNO_FLASH_PORT", "true"),
        ("DENNO_FLASH_PORT", "65536"),
        ("DENNO_FLASH_MAX_CTX", "0"),
        ("DENNO_FLASH_MAX_CTX", "18446744073709551616"),
        ("DENNO_KV_SLOTS", "9"),
        ("DENNO_KV_SLOTS", "false"),
    ] {
        let ctx = format!("{name}={value:?}");
        let out = denno(&[(name, value)], &["serve-flash"]);
        assert_no_panic(&out, &ctx);
        assert_eq!(out.status.code(), Some(1), "{ctx}: {}", stderr_of(&out));
        let err = stderr_of(&out);
        let diags = diagnose(&[], &env_map(&[(name, value)]), None);
        for d in &diags {
            assert!(
                err.contains(&format!("[flash] env: {}", d.line())),
                "{ctx}: 診断行が無い\nstderr:\n{err}"
            );
        }
        assert_eq!(diag_lines(&err).len(), diags.len(), "{ctx}: {err}");
        assert!(
            err.contains("Error:"),
            "{ctx}: 起動エラーの行が無い\nstderr:\n{err}"
        );
        assert!(
            !err.contains("を listen できない"),
            "{ctx}: 解決エラーなのに bind した\nstderr:\n{err}"
        );
    }
}
