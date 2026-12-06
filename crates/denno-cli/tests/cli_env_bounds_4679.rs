//! task 4679: denno-cli の引数解析と `DENNO_*` 環境変数パーサの CPU 境界監査。
//!
//! 対象:
//! 1. `serve` / `serve-flash` / `bench` / `inspect` / `doctor` / `tokenize` /
//!    `generate` の引数境界。範囲外・型違い・欠落・衝突は panic せず、
//!    人間向けの stderr を出して非 0 で止まること。
//! 2. `DENNO_*` の数値 / 真偽値パーサ。空文字 `""`、空白 `"  "`、負 `"-1"`、
//!    桁あふれ `"99999999999999999999999"`、ゴミ `"abc"`、`"NaN"`、`"inf"` が
//!    パニックせず「既定へ落ちる」か「設定解決で Err」になること。
//! 3. `src/config.rs` / `src/serve_flash_env.rs` / `src/flash_batch.rs` の
//!    純関数を実ファイルのまま取り込み、実物の解釈を固定する。
//!
//! GPU・ネットワーク・実モデルの重みは使わない。各子プロセスは env を clear し、
//! 専用の HOME / cwd を渡すのでホスト状態に依存しない。
//!
//! 実行:
//!   cargo test --release -p denno-cli --test cli_env_bounds_4679 -- --test-threads=1
//!   CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
//!     cargo test -p denno-cli --test cli_env_bounds_4679 -- --test-threads=1

#[path = "../src/config.rs"]
mod config;

#[path = "../src/serve_flash_env.rs"]
mod flash_env;

#[path = "../src/flash_batch.rs"]
mod flash_batch;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use denno_telemetry::env_parse;

/// clap の解析エラー (使い方の誤り)。
const CLAP_ERROR: i32 = 2;
/// main の `Result` 経路 / 設定解決エラー。
const RUNTIME_ERROR: i32 = 1;
/// tokenize の自前エラー。
const TOKENIZE_ERROR: i32 = 3;
/// Rust の panic。
const PANIC: i32 = 101;

/// 極端 / 不正な env 値。真偽値・数値のどちらとしても解釈されうる。
const BAD_VALUES: [&str; 7] = [
    "",
    "  ",
    "-1",
    "99999999999999999999999",
    "abc",
    "NaN",
    "inf",
];

static SEQ: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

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
            "denno4679_{}_{}_{}_{}",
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn stderr_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn stdout_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

/// `denno` を隔離環境で起動する。`envs` で明示した `DENNO_*` だけが見える。
fn denno(t: &TempDir, args: &[&str], envs: &[(&str, &str)]) -> Output {
    let home = t.home();
    std::fs::create_dir_all(&home).expect("create temp home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.args(args)
        .current_dir(t.path())
        .env_clear()
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn denno")
}

/// panic の痕跡が無く、非 0 で、stderr に手掛かりがあること。
fn assert_fail_closed(o: &Output, label: &str, needle: &str) {
    let err = stderr_of(o);
    let out = stdout_of(o);
    assert_ne!(
        o.status.code(),
        Some(PANIC),
        "{label}: panic した (exit 101): stderr=\n{err}"
    );
    assert_ne!(
        o.status.code(),
        Some(0),
        "{label}: 非 0 で止まるべきが成功した: stdout=\n{out}\nstderr=\n{err}"
    );
    for bad in ["panicked at", "stack backtrace:", "RUST_BACKTRACE"] {
        assert!(
            !err.contains(bad),
            "{label}: stderr に {bad:?} がある:\n{err}"
        );
    }
    assert!(!err.trim().is_empty(), "{label}: 失敗したのに stderr が空");
    assert!(
        err.contains(needle),
        "{label}: stderr に {needle:?} が無い:\n{err}"
    );
    assert!(
        out.trim().is_empty(),
        "{label}: 失敗経路なのに stdout へ出力した:\n{out}"
    );
}

/// `serve-flash --print-config` の stdout から `key = value` の値を取り出す。
fn print_config_value(stdout: &str, key: &str) -> Option<String> {
    for line in stdout.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix(key) {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let v = rest.split('#').next().unwrap_or("").trim();
                return Some(v.trim_matches('"').to_string());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 1. denno-telemetry::env_parse の真偽表
// ---------------------------------------------------------------------------

#[test]
fn env_parse_bool_matrix_falls_back_without_panic() {
    // 極端値はどれも真偽値として読めない = 呼び出し側の既定へ落ちる。
    for v in BAD_VALUES {
        assert_eq!(env_parse::parse_bool(Some(v)), None, "parse_bool({v:?})");
        assert!(env_parse::bool_or(Some(v), true), "bool_or({v:?}, true)");
        assert!(!env_parse::bool_or(Some(v), false), "bool_or({v:?}, false)");
    }
    assert_eq!(env_parse::parse_bool(None), None);

    // 正しい綴りは前後空白・大文字小文字を無視して読む。
    for v in ["1", "true", "yes", "on", " TRUE ", "On", "yEs"] {
        assert_eq!(env_parse::parse_bool(Some(v)), Some(true), "{v:?}");
    }
    for v in ["0", "false", "no", "off", " FALSE ", "No", "Off"] {
        assert_eq!(env_parse::parse_bool(Some(v)), Some(false), "{v:?}");
    }
}

#[test]
fn env_parse_numeric_matrix_falls_back_without_panic() {
    // 整数は 7 種すべて読めない = 既定へ落ちる。
    for v in BAD_VALUES {
        assert_eq!(
            env_parse::parse_usize("T_USIZE", Some(v), 7),
            7,
            "parse_usize({v:?})"
        );
        assert_eq!(
            env_parse::parse_u64("T_U64", Some(v), 9),
            9,
            "parse_u64({v:?})"
        );
    }
    // 浮動小数は負値と有限の巨大値を正当な値として読む。NaN / inf / ゴミ /
    // 空だけが既定へ落ちる (非有限は受理しない)。
    for v in ["", "  ", "abc", "NaN", "inf", "-inf", "Infinity"] {
        assert_eq!(
            env_parse::parse_f32("T_F32", Some(v), 1.5),
            1.5,
            "parse_f32({v:?})"
        );
        assert_eq!(
            env_parse::parse_f64("T_F64", Some(v), 2.5),
            2.5,
            "parse_f64({v:?})"
        );
    }
    assert_eq!(env_parse::parse_f32("T", Some("-1"), 1.5), -1.0);
    assert_eq!(env_parse::parse_f64("T", Some("-1"), 2.5), -1.0);
    assert!(env_parse::parse_f64("T", Some("99999999999999999999999"), 0.0).is_finite());

    // 読める値は前後空白と先頭 `+` を許す。
    assert_eq!(env_parse::parse_usize("T", Some(" 42 "), 0), 42);
    assert_eq!(env_parse::parse_usize("T", Some("+42"), 0), 42);
    assert_eq!(env_parse::parse_u64("T", Some("\t64\n"), 0), 64);
    assert_eq!(env_parse::parse_f32("T", Some(" 0.25 "), 0.0), 0.25);
    assert_eq!(env_parse::parse_f64("T", Some("-0.5"), 0.0), -0.5);
    // 未設定・空は既定。
    assert_eq!(env_parse::parse_usize("T", None, 3), 3);
    assert_eq!(env_parse::parse_usize("T", Some(""), 3), 3);
}

// ---------------------------------------------------------------------------
// 2. serve-flash の設定解決 (config.rs) の境界
// ---------------------------------------------------------------------------

fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

/// 整数キーごとの (env 名, 既定値, 最小, 最大)。
const INT_KEYS: [(&str, &str, u64, u64, u64); 4] = [
    ("port", "DENNO_FLASH_PORT", 8098, 0, 65535),
    ("max_ctx", "DENNO_FLASH_MAX_CTX", 4096, 1, u32::MAX as u64),
    (
        "max_tokens",
        "DENNO_FLASH_MAX_TOKENS",
        512,
        1,
        u32::MAX as u64,
    ),
    ("kv_slots", "DENNO_KV_SLOTS", 0, 0, 8),
];

#[test]
fn config_int_env_empty_and_whitespace_fall_back_to_default() {
    for (key, env_name, dflt, _, _) in INT_KEYS {
        for v in ["", "  ", "\t"] {
            let env = env_of(&[(env_name, v)]);
            let r = config::resolve(&[], &env, None)
                .unwrap_or_else(|e| panic!("{env_name}={v:?}: {e}"));
            // 空 / 空白は「未設定」なので既定値の出所になる。
            if dflt == 0 {
                assert!(r.slot(key).is_none(), "{env_name}={v:?}: 未設定のはず");
            } else {
                let got = r.number(key).expect("number").expect("some");
                assert_eq!(got, dflt, "{env_name}={v:?}");
                assert_eq!(r.source(key), Some(config::Source::Default));
            }
        }
    }
}

#[test]
fn config_int_env_out_of_range_is_err_not_panic() {
    for (key, env_name, _, min, max) in INT_KEYS {
        for v in ["-1", "99999999999999999999999", "abc", "NaN", "inf"] {
            let env = env_of(&[(env_name, v)]);
            let res = config::resolve(&[], &env, None);
            assert!(
                res.is_err(),
                "{env_name}={v:?} は {key} として Err になるべき: {res:?}"
            );
            // 境界の外側も Err。
            if let Ok(n) = v.parse::<u64>() {
                if n < min || n > max {
                    assert!(res.is_err(), "{env_name}={v:?}");
                }
            }
        }
        // 範囲のすぐ外側。
        let too_small = env_of(&[(env_name, &min.saturating_sub(1).to_string())]);
        if min > 0 {
            assert!(
                config::resolve(&[], &too_small, None).is_err(),
                "{env_name} min-1"
            );
        }
        let too_big = env_of(&[(env_name, &(max + 1).to_string())]);
        assert!(
            config::resolve(&[], &too_big, None).is_err(),
            "{env_name} max+1"
        );
    }
}

#[test]
fn config_int_env_valid_boundaries_are_accepted() {
    for (key, env_name, _, min, max) in INT_KEYS {
        for v in [min, max] {
            let env = env_of(&[(env_name, &v.to_string())]);
            let r =
                config::resolve(&[], &env, None).unwrap_or_else(|e| panic!("{env_name}={v}: {e}"));
            assert_eq!(r.number(key).unwrap(), Some(v), "{env_name}={v}");
        }
        // 前後の空白と先頭 `+` は許す。
        let env = env_of(&[(env_name, &format!(" {min} "))]);
        let r = config::resolve(&[], &env, None).expect("trimmed value");
        assert_eq!(r.number(key).unwrap(), Some(min), "{env_name} 前後空白");
        let env = env_of(&[(env_name, &format!("+{min}"))]);
        let r = config::resolve(&[], &env, None).expect("plus value");
        assert_eq!(r.number(key).unwrap(), Some(min), "{env_name} 先頭 +");
    }
}

#[test]
fn config_string_env_empty_is_unset_but_nonempty_is_kept() {
    // 空 / 空白だけの文字列 env は未設定 (既定へ)。空白付きの非空はそのまま。
    let env = env_of(&[("DENNO_FLASH_HOST", "   ")]);
    let r = config::resolve(&[], &env, None).expect("resolve");
    assert_eq!(r.string("host").as_deref(), Some("127.0.0.1"));
    assert_eq!(r.source("host"), Some(config::Source::Default));

    let env = env_of(&[("DENNO_FLASH_HOST", " 0.0.0.0 ")]);
    let r = config::resolve(&[], &env, None).expect("resolve");
    assert_eq!(r.string("host").as_deref(), Some(" 0.0.0.0 "));
}

// ---------------------------------------------------------------------------
// 3. serve-flash / flash_batch の純関数
// ---------------------------------------------------------------------------

#[test]
fn flash_env_numeric_bounds() {
    for v in BAD_VALUES {
        // aux_ctx_max_tok: 既定 2048、下限 8。
        assert_eq!(flash_env::aux_ctx_max_tok(Some(v)), 2048, "aux_tok {v:?}");
        // aux_ctx_ratio: 既定 4。0 はそのまま 0。
        assert_eq!(flash_env::aux_ctx_ratio(Some(v)), 4, "aux_ratio {v:?}");
        // kv_slots_from: 既定 2 (0 / 範囲外 / 不正は 2)。
        assert_eq!(flash_env::kv_slots_from(Some(v)), 2, "kv_slots {v:?}");
        // kv_slot_max_tok: 既定は max_ctx。
        assert_eq!(
            flash_env::kv_slot_max_tok(Some(v), 1000),
            1000,
            "kv_slot_tok {v:?}"
        );
    }
    assert_eq!(flash_env::aux_ctx_max_tok(None), 2048);
    assert_eq!(flash_env::aux_ctx_max_tok(Some("0")), 8);
    assert_eq!(flash_env::aux_ctx_max_tok(Some(" 16 ")), 16);
    assert_eq!(flash_env::aux_ctx_ratio(Some("0")), 0);
    assert_eq!(flash_env::aux_ctx_ratio(Some(" 8 ")), 8);
    assert_eq!(flash_env::kv_slots_from(Some("1")), 1);
    assert_eq!(flash_env::kv_slots_from(Some("8")), 8);
    assert_eq!(flash_env::kv_slots_from(Some("9")), 2);
    assert_eq!(flash_env::kv_slot_max_tok(Some("7"), 1000), 1000);
    assert_eq!(flash_env::kv_slot_max_tok(Some("8"), 1000), 8);
    assert_eq!(flash_env::kv_slot_max_tok(Some("9999"), 1000), 1000);
}

#[test]
fn flash_env_bools_fall_back_to_default() {
    for v in BAD_VALUES {
        assert!(flash_env::aux_ctx_enabled(Some(v)), "aux {v:?}");
        assert!(flash_env::model_reuse_enabled(Some(v)), "reuse {v:?}");
        assert!(flash_env::prefix_splice_enabled(Some(v)), "splice {v:?}");
    }
    for v in ["0", "false", "no", "off", " OFF "] {
        assert!(!flash_env::aux_ctx_enabled(Some(v)), "aux {v:?}");
        assert!(!flash_env::model_reuse_enabled(Some(v)), "reuse {v:?}");
        assert!(!flash_env::prefix_splice_enabled(Some(v)), "splice {v:?}");
    }
}

#[test]
fn flash_batch_bounds() {
    for v in BAD_VALUES {
        assert_eq!(flash_batch::max_batch_from(Some(v)), 1, "{v:?}");
    }
    assert_eq!(flash_batch::max_batch_from(None), 1);
    assert_eq!(flash_batch::max_batch_from(Some("0")), 1);
    assert_eq!(flash_batch::max_batch_from(Some(" 4 ")), 4);
    assert_eq!(flash_batch::max_batch_from(Some("8")), 8);
    assert_eq!(flash_batch::max_batch_from(Some("9")), 8);
}

// ---------------------------------------------------------------------------
// 4. 実バイナリ: 引数境界は panic せず非 0 で止まる
// ---------------------------------------------------------------------------

#[test]
fn cli_arg_boundaries_fail_closed() {
    // (args, 期待する stderr の手掛かり)
    let cases: &[(&[&str], &str)] = &[
        (&["serve", "/nonexistent", "--port", "65536"], "port"),
        (&["serve", "/nonexistent", "--port", "-1"], "port"),
        (
            &["serve", "/nonexistent", "--max-body-mb", "0"],
            "max-body-mb",
        ),
        (
            &["serve", "/nonexistent", "--max-request-items", "0"],
            "max-request-items",
        ),
        (&["serve-flash", "--max-ctx", "0"], "max_ctx"),
        (&["serve-flash", "--max-ctx", "-1"], "--max-ctx"),
        (&["serve-flash", "--max-tokens", "0"], "max_tokens"),
        (&["serve-flash", "--port", "65536"], "port"),
        (&["serve-flash", "--port", "-1"], "port"),
        (&["bench", "--rounds", "0"], "--rounds"),
        (&["bench", "--tg", "0"], "--tg"),
        (&["bench", "--pp", "0"], "--pp"),
        (&["bench", "--compare", "onlyone"], "compare"),
        (
            &["bench", "--json", "x.json", "--compare", "a", "b"],
            "--json",
        ),
        (&["bench", "--compare-json", "x.json"], "--compare-json"),
        (&["inspect", "/nonexistent/x.gguf"], "stat"),
        (&["doctor", "--dir", "/nonexistent"], "/nonexistent"),
        (
            &["tokenize", "--dir", "/nonexistent", "--text", ""],
            "tokenize",
        ),
        (
            &[
                "tokenize",
                "--dir",
                "/nonexistent",
                "--text",
                "a",
                "--stdin",
            ],
            "cannot be used with",
        ),
        (
            &["generate", "notacachedrepo", "--prompt", "hi"],
            "not cached",
        ),
    ];

    for (args, needle) in cases {
        let t = TempDir::new("args");
        let o = denno(&t, args, &[]);
        let label = format!("denno {}", args.join(" "));
        assert_fail_closed(&o, &label, needle);
        // clap の解析エラーか実行時エラーのどちらかで、panic (101) ではない。
        let code = o.status.code().expect("exit code");
        assert!(
            code == CLAP_ERROR || code == RUNTIME_ERROR || code == TOKENIZE_ERROR,
            "{label}: 想定外の終了コード {code}\nstderr:\n{}",
            stderr_of(&o)
        );
    }
}

#[test]
fn cli_port_zero_is_os_assigned_not_an_error() {
    let t = TempDir::new("port0");
    // --print-config は bind しない。0 は既存契約として受理される。
    let o = denno(&t, &["serve-flash", "--print-config", "--port", "0"], &[]);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{}", stderr_of(&o));
    assert_eq!(
        print_config_value(&stdout_of(&o), "port").as_deref(),
        Some("0")
    );

    // モデルが無いので serve は実行時エラーになるが、ポート 0 自体は clap を通る。
    let o = denno(&t, &["serve", "/nonexistent", "--port", "0"], &[]);
    let err = stderr_of(&o);
    assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "stderr:\n{err}");
    assert!(err.contains("not cached"), "stderr:\n{err}");
    assert!(!err.contains("invalid value"), "stderr:\n{err}");
}

#[test]
fn cli_valid_extremes_are_accepted_by_print_config() {
    let t = TempDir::new("valid");
    for args in [
        vec!["serve-flash", "--print-config", "--max-ctx", "4294967295"],
        vec![
            "serve-flash",
            "--print-config",
            "--max-tokens",
            "4294967295",
        ],
        vec!["serve-flash", "--print-config", "--kv-slots", "0"],
        vec!["serve-flash", "--print-config", "--kv-slots", "8"],
    ] {
        let o = denno(&t, &args, &[]);
        assert_eq!(
            o.status.code(),
            Some(0),
            "denno {}: stderr=\n{}",
            args.join(" "),
            stderr_of(&o)
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 実バイナリ: `DENNO_*` の極端値で print-config が安全に落ちる
// ---------------------------------------------------------------------------

/// 数値 env の極端値。空 / 空白は既定、それ以外は設定解決エラー。
#[test]
fn cli_env_int_matrix_on_serve_flash() {
    for (key, env_name, dflt) in [
        ("max_ctx", "DENNO_FLASH_MAX_CTX", "4096"),
        ("max_tokens", "DENNO_FLASH_MAX_TOKENS", "512"),
        ("port", "DENNO_FLASH_PORT", "8098"),
    ] {
        for v in ["", "  ", "\t"] {
            let t = TempDir::new("envempty");
            let o = denno(&t, &["serve-flash", "--print-config"], &[(env_name, v)]);
            assert_eq!(
                o.status.code(),
                Some(0),
                "{env_name}={v:?}: stderr=\n{}",
                stderr_of(&o)
            );
            assert_eq!(
                print_config_value(&stdout_of(&o), key).as_deref(),
                Some(dflt),
                "{env_name}={v:?}"
            );
        }
        for v in ["-1", "99999999999999999999999", "abc", "NaN", "inf"] {
            let t = TempDir::new("envbad");
            let o = denno(&t, &["serve-flash", "--print-config"], &[(env_name, v)]);
            let label = format!("{env_name}={v:?}");
            assert_fail_closed(&o, &label, env_name);
            assert_eq!(o.status.code(), Some(RUNTIME_ERROR), "{label}");
        }
    }
}

#[test]
fn cli_env_kv_slots_matrix() {
    // 0 と 8 は受理、9 は範囲外、極端値は Err。
    for (v, want) in [("0", 0), ("8", 0)] {
        let t = TempDir::new("kvok");
        let o = denno(
            &t,
            &["serve-flash", "--print-config"],
            &[("DENNO_KV_SLOTS", v)],
        );
        assert_eq!(o.status.code(), Some(want), "DENNO_KV_SLOTS={v}");
    }
    for v in ["9", "-1", "99999999999999999999999", "abc", "NaN", "inf"] {
        let t = TempDir::new("kvbad");
        let o = denno(
            &t,
            &["serve-flash", "--print-config"],
            &[("DENNO_KV_SLOTS", v)],
        );
        assert_fail_closed(&o, &format!("DENNO_KV_SLOTS={v}"), "DENNO_KV_SLOTS");
    }
}

#[test]
fn cli_env_bool_garbage_falls_back_without_panic() {
    // 真偽値として読めない値は既定 (auto ではない) へ落ち、print-config は成功する。
    for v in [
        "",
        "  ",
        "-1",
        "99999999999999999999999",
        "abc",
        "NaN",
        "inf",
    ] {
        let t = TempDir::new("boolbad");
        let o = denno(
            &t,
            &["serve-flash", "--print-config"],
            &[
                ("DENNO_AUTO_CONFIG", v),
                ("DENNO_FLASH_STRICT_ENV", v),
                ("DENNO_FLASH_AUX_CTX", v),
            ],
        );
        assert_eq!(
            o.status.code(),
            Some(0),
            "value {v:?}: stderr=\n{}",
            stderr_of(&o)
        );
        assert!(
            !stderr_of(&o).contains("panicked at"),
            "value {v:?}: stderr=\n{}",
            stderr_of(&o)
        );
    }
    // 真値は auto 計画を要求する (print-config 自体は成功)。
    let t = TempDir::new("boolon");
    let o = denno(
        &t,
        &["serve-flash", "--print-config"],
        &[("DENNO_AUTO_CONFIG", "1")],
    );
    assert_eq!(o.status.code(), Some(0), "stderr=\n{}", stderr_of(&o));
}

#[test]
fn cli_doctor_tolerates_extreme_env() {
    // doctor は値を文字列のまま監査に載せる。数値化しないので極端値でも成功する。
    for v in BAD_VALUES {
        let t = TempDir::new("doctor");
        let o = denno(
            &t,
            &["doctor", "--json"],
            &[
                ("DENNO_FLASH_PORT", v),
                ("DENNO_KV_SLOTS", v),
                ("DENNO_CHAT_MAX_LINE_BYTES", v),
                ("DENNO_AUTO_CONFIG", v),
            ],
        );
        assert_eq!(
            o.status.code(),
            Some(0),
            "value {v:?}: stderr=\n{}",
            stderr_of(&o)
        );
        assert!(
            !stderr_of(&o).contains("panicked at"),
            "value {v:?}: stderr=\n{}",
            stderr_of(&o)
        );
    }
}

#[test]
fn cli_help_is_independent_of_extreme_env() {
    // `--help` は env を一切読まない。極端値でも同じ本文・終了 0。
    let t = TempDir::new("help");
    let base = denno(&t, &["serve", "--help"], &[]);
    assert_eq!(base.status.code(), Some(0));
    let base_out = stdout_of(&base);
    assert!(base_out.contains("Usage:"), "{}", base_out);

    for v in BAD_VALUES {
        let o = denno(
            &t,
            &["serve", "--help"],
            &[
                ("DENNO_FLASH_PORT", v),
                ("DENNO_KV_SLOTS", v),
                ("DENNO_AUTO_CONFIG", v),
            ],
        );
        assert_eq!(o.status.code(), Some(0), "value {v:?}");
        assert_eq!(stdout_of(&o), base_out, "value {v:?}: --help が変わった");
        assert!(
            stderr_of(&o).trim().is_empty(),
            "value {v:?}: stderr=\n{}",
            stderr_of(&o)
        );
    }
}
