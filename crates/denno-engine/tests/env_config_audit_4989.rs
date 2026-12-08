//! task 4989: `DENNO_*` の env / 設定解決まわりの敵対的 CPU 監査。
//!
//! 対象 (CPU-only。GPU / 数値既定には触れない):
//! - `denno_engine::gate_audit` の台帳 (`KNOWN_ENV_GATES` / `KNOWN_ENV_DEFAULTS`)
//! - `docs/ENV_GATES.md` と `gen-env-gates` のバイト一致
//! - `denno_telemetry::env_parse` の真偽 / 数値の解釈 (空・空白・Unicode 空白・
//!   負・桁あふれ・NaN / Inf・末尾ゴミ・NUL)
//! - `denno-cli` の設定解決 (`config.rs`)。CLI > env > 設定ファイル > 既定値、
//!   壊れた値の決定的なエラー、`u16` / `usize` の切り詰めが無いこと。
//!
//! `config.rs` は bin crate の内部だが、std と serde_json だけで閉じているので
//! `#[path]` で実ファイルのまま取り込む (既存の `cli_env_bounds_4679` と同じ)。
//!
//! 実行:
//!   cargo test --release -p denno-engine --test env_config_audit_4989

#[path = "../../denno-cli/src/config.rs"]
mod config;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use denno_engine::gate_audit::{INTERNAL_ENV_GATES, KNOWN_ENV_DEFAULTS, KNOWN_ENV_GATES};
use denno_telemetry::env_parse::{
    bool_or, parse_bool, parse_f32, parse_f64, parse_u64, parse_usize,
};

use config::{parse_str, resolve, Source, Value};

/// 監査用の env 名。実在のゲートとは無関係 (警告を 1 回だけ出すための名前)。
const PROBE: &str = "DENNO_T4989_PROBE";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn is_env_name(s: &str) -> bool {
    s.starts_with("DENNO_")
        && s.len() > "DENNO_".len()
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

// ---------------------------------------------------------------------------
// 1. 台帳の不変条件
// ---------------------------------------------------------------------------

#[test]
fn known_env_gates_is_sorted_unique_and_well_formed() {
    assert!(
        KNOWN_ENV_GATES.len() > 700,
        "台帳が小さすぎる: {}",
        KNOWN_ENV_GATES.len()
    );
    for name in KNOWN_ENV_GATES {
        assert!(is_env_name(name), "名前の形が不正: {name:?}");
    }
    for w in KNOWN_ENV_GATES.windows(2) {
        assert!(
            w[0] < w[1],
            "ASCII 昇順でない / 重複: {:?} then {:?}",
            w[0],
            w[1]
        );
    }
    for internal in INTERNAL_ENV_GATES {
        assert!(
            KNOWN_ENV_GATES.contains(internal),
            "内部名が台帳に無い: {internal}"
        );
    }
}

#[test]
fn known_env_defaults_is_a_sorted_subset_with_valid_values() {
    for w in KNOWN_ENV_DEFAULTS.windows(2) {
        assert!(w[0].0 < w[1].0, "既定台帳が昇順でない: {:?}", w);
    }
    let gates: BTreeSet<&str> = KNOWN_ENV_GATES.iter().copied().collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (name, value) in KNOWN_ENV_DEFAULTS {
        assert!(seen.insert(name), "既定台帳に重複: {name}");
        assert!(gates.contains(name), "既定台帳に台帳外の名前: {name}");
        assert!(!value.is_empty(), "{name} の既定が空");
        assert_eq!(*value, value.trim(), "{name} の既定に前後空白");
        if *value != "on" && *value != "off" {
            assert!(
                value.bytes().all(|b| b.is_ascii_digit()),
                "{name} の既定 {value:?} は on/off/10 進整数でない"
            );
            value
                .parse::<u64>()
                .unwrap_or_else(|e| panic!("{name} の既定 {value:?} が u64 として読めない: {e}"));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. docs/ENV_GATES.md と生成器の一致
// ---------------------------------------------------------------------------

/// `| `NAME` | `path` | DEF |` の行から (名前, Default 列) を取り出す。
fn doc_rows(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.starts_with("| `DENNO_") {
            continue;
        }
        let cells: Vec<&str> = line.split('|').collect();
        assert!(cells.len() >= 5, "表の列が足りない: {line:?}");
        let name = cells[1].trim().trim_matches('`').to_string();
        let default = cells[3].trim().to_string();
        out.push((name, default));
    }
    out
}

#[test]
fn docs_env_gates_md_matches_generator_and_ledgers() {
    let out = Command::new(env!("CARGO_BIN_EXE_gen-env-gates"))
        .arg("--stdout")
        .arg(root())
        .output()
        .expect("gen-env-gates を起動できない");
    assert!(
        out.status.success(),
        "gen-env-gates が失敗した (status {:?}):\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let generated = String::from_utf8(out.stdout).expect("生成結果が UTF-8 でない");
    let path = root().join("docs/ENV_GATES.md");
    let committed = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        committed, generated,
        "docs/ENV_GATES.md が生成結果と一致しない。再生成: \
         cargo run -q -p denno-engine --bin gen-env-gates"
    );

    let rows = doc_rows(&committed);
    let doc_names: BTreeSet<String> = rows.iter().map(|(n, _)| n.clone()).collect();
    let expected: BTreeSet<String> = KNOWN_ENV_GATES
        .iter()
        .filter(|n| !INTERNAL_ENV_GATES.contains(n))
        .map(|n| n.to_string())
        .collect();
    assert_eq!(
        doc_names, expected,
        "文書と台帳の名前集合が違う (内部名は文書に載せない)"
    );

    let doc_defaults: BTreeMap<&str, &str> =
        rows.iter().map(|(n, d)| (n.as_str(), d.as_str())).collect();
    for (name, value) in KNOWN_ENV_DEFAULTS {
        assert_eq!(
            doc_defaults.get(name).copied(),
            Some(*value),
            "文書の Default 列が既定台帳と違う: {name}"
        );
    }
    assert!(
        committed.contains(&format!("Total: {} names.", expected.len())),
        "Total 行が台帳の件数と違う"
    );
}

// ---------------------------------------------------------------------------
// 3. env_parse の敵対的入力
// ---------------------------------------------------------------------------

#[test]
fn env_parse_adversarial_values_fall_back_without_panic() {
    // Unicode 空白は「値の一部」= 未知の綴り。前後の ASCII 空白だけを落とす。
    for ws in ["\u{00A0}", "\u{3000}", "\u{2003}"] {
        assert_eq!(parse_bool(Some(ws)), None, "{ws:?}");
        assert_eq!(parse_usize(PROBE, Some(ws), 7), 7, "{ws:?}");
        assert_eq!(parse_u64(PROBE, Some(ws), 7), 7, "{ws:?}");
        assert_eq!(parse_f32(PROBE, Some(ws), 1.5), 1.5, "{ws:?}");
        assert_eq!(parse_f64(PROBE, Some(ws), 2.5), 2.5, "{ws:?}");
        let padded = format!("{ws}1");
        assert_eq!(parse_bool(Some(&padded)), None, "{padded:?}");
        assert_eq!(parse_usize(PROBE, Some(&padded), 7), 7, "{padded:?}");
        let suffix = format!("1{ws}");
        assert_eq!(parse_usize(PROBE, Some(&suffix), 7), 7, "{suffix:?}");
    }

    // VT (`\u{0B}`) は ASCII 空白なので従来どおり落とす (task 4464)。
    assert_eq!(parse_bool(Some("\u{000B}1")), Some(true));
    assert_eq!(parse_usize(PROBE, Some("\u{000B}42"), 7), 42);

    // 空 / 空白 / NUL / 制御文字 / 末尾ゴミは既定へ。
    for v in [
        "",
        " ",
        "\t\n",
        "\u{0}",
        "1\u{0}",
        "true\u{0}",
        "1abc",
        "0x10",
        "1.5",
        "+1x",
        "--1",
    ] {
        assert_eq!(parse_bool(Some(v)), None, "{v:?}");
        assert_eq!(parse_usize(PROBE, Some(v), 7), 7, "{v:?}");
        assert_eq!(parse_u64(PROBE, Some(v), 7), 7, "{v:?}");
    }
    // 末尾の改行 / 前後の空白は無視する。
    assert_eq!(parse_bool(Some("1\n")), Some(true));
    assert_eq!(parse_bool(Some("true ")), Some(true));
    assert_eq!(parse_usize(PROBE, Some("42\n"), 7), 42);
    assert_eq!(parse_usize(PROBE, Some("+42"), 7), 42);

    // 整数の境界: u64::MAX は通り、+1 は既定へ (panic / wrap しない)。
    let max = u64::MAX.to_string();
    assert_eq!(parse_u64(PROBE, Some(&max), 0), u64::MAX);
    let over = "18446744073709551616";
    assert_eq!(parse_u64(PROBE, Some(over), 9), 9);
    assert_eq!(parse_usize(PROBE, Some(over), 9), 9);

    // NaN / Inf / 桁あふれは既定へ。
    for v in ["NaN", "nan", "inf", "-inf", "Infinity", "1e400", "-1e400"] {
        assert_eq!(parse_f32(PROBE, Some(v), 1.5), 1.5, "{v:?}");
        assert_eq!(parse_f64(PROBE, Some(v), 2.5), 2.5, "{v:?}");
    }
    assert_eq!(parse_f32(PROBE, Some("0.5"), 1.5), 0.5);
    assert_eq!(parse_f64(PROBE, Some("-0.25"), 2.5), -0.25);
    assert!(parse_f32(PROBE, Some("-0.0"), 1.5).is_sign_negative());

    // 未知の綴りは bool_or の既定へ。
    assert!(bool_or(Some("2"), true));
    assert!(!bool_or(Some("2"), false));
    assert!(!bool_or(Some("0"), true));
}

// ---------------------------------------------------------------------------
// 4. denno-cli 設定解決: 壊れた env と Unicode 空白
// ---------------------------------------------------------------------------

#[test]
fn config_env_empty_is_unset_and_malformed_is_a_deterministic_error() {
    // ASCII の空 / 空白だけは未設定 (既定へ)。
    for v in ["", " ", "\t\n", "\r"] {
        let r = resolve(&[], &env_of(&[("DENNO_FLASH_PORT", v)]), None).expect("解決");
        assert_eq!(r.string("port").as_deref(), Some("8098"), "{v:?}");
        assert_eq!(r.source("port"), Some(Source::Default), "{v:?}");
    }

    // ASCII の前後空白は落とす (VT も ASCII 空白)。
    for v in [" 9002 ", "9002\n", "\t9002", "\u{000B}9002"] {
        let r = resolve(&[], &env_of(&[("DENNO_FLASH_PORT", v)]), None).expect("解決");
        assert_eq!(r.u16("port"), Ok(Some(9002)), "{v:?}");
    }

    // 負 / 範囲外 / 桁あふれ / 小数 / NaN / Inf / 末尾ゴミ / Unicode 空白は
    // panic せず Err。エラー文には出所 (env 名) が入る。
    for v in [
        "-1",
        "70000",
        "18446744073709551615",
        "18446744073709551616",
        "1.5",
        "NaN",
        "inf",
        "1abc",
        "0x10",
        "\u{00A0}9002",
        "9002\u{3000}",
        "\u{00A0}",
        "\u{3000}",
    ] {
        let e = resolve(&[], &env_of(&[("DENNO_FLASH_PORT", v)]), None)
            .unwrap_err_or_else(|| panic!("{v:?} が通った"));
        assert!(
            e.contains("DENNO_FLASH_PORT") || e.contains("port"),
            "{v:?}: {e}"
        );
    }
}

/// `Result::unwrap_err` の診断付き版 (標準の unwrap_err は T: Debug を要求する)。
trait UnwrapErrOrElse<E> {
    fn unwrap_err_or_else<F: FnOnce() -> E>(self, f: F) -> E;
}

impl<T, E> UnwrapErrOrElse<E> for Result<T, E> {
    fn unwrap_err_or_else<F: FnOnce() -> E>(self, f: F) -> E {
        match self {
            Ok(_) => f(),
            Err(e) => e,
        }
    }
}

#[test]
fn config_u16_and_usize_do_not_silently_wrap() {
    // max_ctx は u32 全域を受けるので 65536 は number() では通る。
    // 以前の `n as u16` は 0 に化けていた (silent wrap)。今は Err。
    let env = env_of(&[("DENNO_FLASH_MAX_CTX", "65536")]);
    let r = resolve(&[], &env, None).expect("解決");
    assert_eq!(r.number("max_ctx"), Ok(Some(65536)));
    let e = r.u16("max_ctx").expect_err("u16 の範囲外は Err");
    assert!(e.contains("u16"), "{e}");
    assert!(e.contains("65536"), "{e}");

    // port の上限はそのまま u16 に収まる。
    let r = resolve(&[], &env_of(&[("DENNO_FLASH_PORT", "65535")]), None).expect("解決");
    assert_eq!(r.u16("port"), Ok(Some(65535)));

    // usize は u32 の最大値を切り詰めない (64 ビット環境)。
    let r = resolve(&[], &env_of(&[("DENNO_FLASH_MAX_CTX", "4294967295")]), None).expect("解決");
    assert_eq!(r.usize("max_ctx"), Ok(Some(u32::MAX as usize)));
}

#[test]
fn config_precedence_is_cli_env_file_default() {
    let file = parse_str("port = 9001\nhost = \"cfg-host\"\n", "t.toml").expect("設定");
    let env = env_of(&[
        ("DENNO_FLASH_PORT", "9002"),
        ("DENNO_FLASH_HOST", "env-host"),
    ]);

    let r = resolve(&[("port", "9003".to_string())], &env, Some(&file)).expect("解決");
    assert_eq!(r.string("port").as_deref(), Some("9003"));
    assert_eq!(r.source("port"), Some(Source::Cli));
    assert_eq!(r.string("host").as_deref(), Some("env-host"));
    assert_eq!(r.source("host"), Some(Source::Env));

    let r = resolve(&[], &env, Some(&file)).expect("解決");
    assert_eq!(r.string("port").as_deref(), Some("9002"));
    assert_eq!(r.source("port"), Some(Source::Env));

    let r = resolve(&[], &BTreeMap::new(), Some(&file)).expect("解決");
    assert_eq!(r.string("port").as_deref(), Some("9001"));
    assert_eq!(r.source("port"), Some(Source::Config));

    let r = resolve(&[], &BTreeMap::new(), None).expect("解決");
    assert_eq!(r.string("port").as_deref(), Some("8098"));
    assert_eq!(r.source("port"), Some(Source::Default));
}

// ---------------------------------------------------------------------------
// 5. 明示した子ゲート =0 が serving bundle =1 に勝つ
// ---------------------------------------------------------------------------

/// このファイル内の env 書き換えを直列化する。
static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn explicit_child_gate_zero_is_kept_over_auto_bundle() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const KEY: &str = "DENNO_MIX_GPU";
    let prev = std::env::var(KEY).ok();

    // auto 計画は「未設定のときだけ」書く。明示した 0 は上書きしない。
    std::env::set_var(KEY, "0");
    let (applied, kept) = denno_engine::auto_config::apply_env_pairs(&[(KEY, "1".to_string())]);
    assert!(applied.is_empty(), "明示 0 を上書きした: {applied:?}");
    assert_eq!(kept, vec![KEY]);
    assert_eq!(std::env::var(KEY).as_deref(), Ok("0"));

    // 未設定なら bundle の 1 を書く。
    std::env::remove_var(KEY);
    let (applied, kept) = denno_engine::auto_config::apply_env_pairs(&[(KEY, "1".to_string())]);
    assert_eq!(applied, vec![KEY]);
    assert!(kept.is_empty());
    assert_eq!(std::env::var(KEY).as_deref(), Ok("1"));

    // `auto` は「この変数だけ計画に任せる」の意味なので書く。
    std::env::set_var(KEY, "auto");
    let (applied, _) = denno_engine::auto_config::apply_env_pairs(&[(KEY, "1".to_string())]);
    assert_eq!(applied, vec![KEY]);
    assert_eq!(std::env::var(KEY).as_deref(), Ok("1"));

    match prev {
        Some(v) => std::env::set_var(KEY, v),
        None => std::env::remove_var(KEY),
    }
}

// ---------------------------------------------------------------------------
// 6. 設定ファイルの壊れた値 (行番号付きで Err、panic しない)
// ---------------------------------------------------------------------------

#[test]
fn config_file_malformed_values_error_with_line_numbers() {
    let cases: &[(&str, &str)] = &[
        ("port = 70000\n", "0..=65535"),
        ("port = -1\n", "0 以上"),
        ("port = \"9002\"\n", "整数"),
        ("max_ctx = 18446744073709551616\n", "整数として読めない"),
        (
            "max_ctx = 999999999999999999999999999999\n",
            "整数として読めない",
        ),
        ("max_ctx = 2048.5\n", "未対応"),
        ("port = 9002abc\n", "未対応"),
        ("dir = \"a\0b\"\n", "NUL"),
        ("dir = \"\\u0000\"\n", "NUL"),
        ("dir = \"x\" trailing\n", "余分な文字"),
        ("[serve]\n", "セクション"),
        ("= 1\n", "キーが空"),
        ("port\n", "key = value"),
        ("port = 1\nport = 2\n", "重複"),
        ("prot = 1\n", "未知のキー"),
    ];
    for (body, needle) in cases {
        let e = parse_str(body, "t.toml").unwrap_err_or_else(|| panic!("{body:?} が通った"));
        assert!(e.contains(needle), "{body:?}: {e}");
        assert!(e.contains("t.toml:"), "{body:?} に行番号が無い: {e}");
        assert!(!e.contains('\0'), "{body:?}: エラー文に生の NUL: {e:?}");
    }

    // NUL の行番号は NUL の直前の行で数える。
    let e = parse_str("port = 1\nname = \"a\0b\"\n", "t.toml")
        .unwrap_err_or_else(|| panic!("NUL が通った"));
    assert!(e.contains("t.toml:2:"), "{e}");
    assert!(!e.contains('\0'), "エラー文に生の NUL: {e:?}");
}

#[test]
fn config_control_chars_are_escaped_and_bom_is_skipped() {
    // 引用符内の制御文字は受理するが、--print-config では \uXXXX に逃がす。
    let f = parse_str("name = \"a\u{1b}b\"\n", "t.toml").expect("設定");
    let r = resolve(&[], &BTreeMap::new(), Some(&f)).expect("解決");
    let rendered = r.render();
    assert!(rendered.contains("\\u001B"), "{rendered}");
    assert!(
        !rendered.contains('\u{1b}'),
        "生の ESC が漏れた: {rendered:?}"
    );

    // 先頭の BOM は 1 個だけ読み飛ばす (行番号は変わらない)。
    let f = parse_str("\u{feff}port = 9001\n", "t.toml").expect("BOM");
    assert_eq!(f.get("port"), Some(&Value::Int(9001)));
}
