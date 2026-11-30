//! task 3384: 設定ファイル (`src/config.rs`) の数値範囲・真偽値の綴り・INI
//! セクション・重複キーの診断を固定する。
//!
//! 対象は `parse_str` / `load` / `resolve` の診断文だけ。解決順 (cli > env >
//! config > default) は既存の `config_precedence_*` が見ている。
//! ここで固定するのは次の 6 点:
//!
//! 1. `port` は u16 の上限 65535 まで受け、65536 以上を「キー名 + 行番号 +
//!    範囲 + 指定値」付きで弾く。i64 に収まらない桁数は範囲エラーではなく
//!    「整数として読めない」になる。
//! 2. `max_ctx` / `max_tokens` / `kv_slots` の下限 (0 と負値) と上限
//!    (`u32::MAX` / 8) が対称に検査される。
//! 3. `true` / `false` / `yes` / `on` のような真偽値の綴りは未対応であり、
//!    裸の値として「文字列は `"..."`、数値は 10 進整数」を案内する。
//!    引用符付きなら文字列として通り、整数キーでは型エラーになる。
//! 4. `[section]` / `[[table]]` は行番号付きで弾かれ、引用符の中やコメントの
//!    `[` は値・コメントとして扱われる。
//! 5. 重複キーは 2 回目と 1 回目の行番号を出す。範囲エラーが先に来る行では
//!    範囲エラーが勝つ (最初に壊れている場所を指す)。
//! 6. 診断文は 1 行で、秘密名のキーの値は `<redacted>` になり、sentinel が
//!    一切漏れない。
//!
//! denno-cli は bin クレートなので、`cli_config_parser_3024.rs` と同じく
//! `#[path]` で `src/config.rs` をそのまま読み込む。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{load, parse_str, resolve, Value};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmpdir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("denno3384_{}_{}_{}", std::process::id(), n, tag));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// 診断文の共通形: 1 行・先頭が出所と行番号・長さは端末を埋めない程度。
fn assert_actionable(err: &str, origin: &str, line: usize) {
    assert!(!err.contains('\n'), "診断が複数行: {err:?}");
    assert!(
        err.starts_with(&format!("{origin}:{line}: ")),
        "出所と行番号が先頭に無い: {err:?}"
    );
    assert!(
        err.chars().count() < 512,
        "診断が長すぎる ({} 文字): {err:?}",
        err.chars().count()
    );
}

// ------------------------------------------------- 1. port (u16) の上限

#[test]
fn port_u16_max_is_accepted_and_casts_losslessly() {
    let f = parse_str("port = 65535\n", "t.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(65535)));

    let r = resolve(&[], &BTreeMap::new(), Some(&f)).unwrap();
    assert_eq!(r.number("port").unwrap(), Some(65535));
    assert_eq!(r.u16("port").unwrap(), Some(65535));
}

#[test]
fn port_one_past_u16_max_is_rejected_with_range_and_value() {
    let e = parse_str("port = 65536\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("`port`"), "{e}");
    assert!(e.contains("0..=65535"), "{e}");
    assert!(e.contains("指定値 65536"), "{e}");
}

#[test]
fn port_oversized_values_are_all_rejected() {
    // 65536 / 99999 / 2^32 / i64::MAX はすべて同じ範囲エラー。
    for v in ["65536", "99999", "4294967296", "9223372036854775807"] {
        let e = parse_str(&format!("port = {v}\n"), "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("0..=65535"), "{v}: {e}");
        assert!(e.contains(&format!("指定値 {v}")), "{v}: {e}");
    }
}

#[test]
fn port_beyond_i64_is_not_reported_as_a_range_error() {
    // 2^63 は i64 に収まらない。範囲 (0..=65535) の話ではなく字句の問題。
    let e = parse_str("port = 9223372036854775808\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("`port`"), "キー名が無い: {e}");
    assert!(e.contains("整数として読めない"), "{e}");
    assert!(!e.contains("0..=65535"), "{e}");
}

#[test]
fn port_negative_is_rejected() {
    for v in ["-1", "-65536"] {
        let e = parse_str(&format!("port = {v}\n"), "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("`port` は 0 以上 65535 以下"), "{v}: {e}");
        assert!(e.contains(&format!("指定値 {v}")), "{v}: {e}");
    }
}

#[test]
fn port_overflow_after_valid_lines_reports_the_physical_line() {
    let e = parse_str(
        "dir = \"/models/3384\"\nhost = \"127.0.0.1\"\nport = 70000\n",
        "t.toml",
    )
    .unwrap_err();
    assert_actionable(&e, "t.toml", 3);
    assert!(e.contains("`port`"), "{e}");
}

// --------------------------------------- 2. max_ctx / max_tokens / kv_slots

#[test]
fn max_ctx_zero_and_negative_are_rejected() {
    for v in ["0", "-1", "-4096"] {
        let e = parse_str(&format!("max_ctx = {v}\n"), "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("`max_ctx`"), "{v}: {e}");
        assert!(e.contains(&format!("指定値 {v}")), "{v}: {e}");
        // 上限も同時に案内する (u32::MAX)。
        assert!(e.contains("4294967295"), "{v}: {e}");
    }
    // 負値は範囲エラー (0 以上 ... 以下) として出る。
    let e = parse_str("max_ctx = -3\n", "t.toml").unwrap_err();
    assert!(
        e.contains("`max_ctx` は 0 以上 4294967295 以下 (指定値 -3)"),
        "{e}"
    );
}

#[test]
fn max_ctx_bounds_are_u32_exclusive_at_the_top() {
    let ok = parse_str("max_ctx = 4294967295\n", "t.toml").unwrap();
    assert_eq!(ok.get("max_ctx"), Some(&Value::Int(4294967295)));
    let r = resolve(&[], &BTreeMap::new(), Some(&ok)).unwrap();
    assert_eq!(r.number("max_ctx").unwrap(), Some(u32::MAX as u64));

    let e = parse_str("max_ctx = 4294967296\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("1..=4294967295"), "{e}");
    assert!(e.contains("指定値 4294967296"), "{e}");
}

#[test]
fn max_tokens_zero_and_negative_are_rejected() {
    for v in ["0", "-1"] {
        let e = parse_str(&format!("max_tokens = {v}\n"), "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("`max_tokens`"), "{v}: {e}");
        assert!(e.contains(&format!("指定値 {v}")), "{v}: {e}");
    }
}

#[test]
fn kv_slots_accepts_zero_through_eight_only() {
    for v in 0..=8 {
        let f = parse_str(&format!("kv_slots = {v}\n"), "t.toml").unwrap();
        assert_eq!(f.get("kv_slots"), Some(&Value::Int(v)), "kv_slots = {v}");
    }

    for v in ["9", "100"] {
        let e = parse_str(&format!("kv_slots = {v}\n"), "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("0..=8"), "{v}: {e}");
        assert!(e.contains(&format!("指定値 {v}")), "{v}: {e}");
    }

    let e = parse_str("kv_slots = -1\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("`kv_slots` は 0 以上 8 以下"), "{e}");
}

// ------------------------------------------ 3. 真偽値の綴り (未対応)

#[test]
fn boolean_spellings_are_rejected_for_integer_keys() {
    let cases = [
        ("port = true\n", "true"),
        ("max_ctx = false\n", "false"),
        ("max_tokens = TRUE\n", "TRUE"),
        ("kv_slots = False\n", "False"),
        ("port = yes\n", "yes"),
        ("max_ctx = on\n", "on"),
        ("port = null\n", "null"),
    ];
    for (body, value) in cases {
        let e = parse_str(body, "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("未対応"), "{body:?}: {e}");
        assert!(e.contains(value), "{body:?}: 値が診断に無い: {e}");
        // 直し方 (引用符付き文字列 / 10 進整数) まで案内する。
        assert!(e.contains("文字列は `\"...\"`"), "{body:?}: {e}");
        assert!(e.contains("10 進整数"), "{body:?}: {e}");
        // 未知キー扱いにはしない (キー自体は正しい)。
        assert!(!e.contains("未知のキー"), "{body:?}: {e}");
    }
}

#[test]
fn boolean_spellings_are_rejected_for_string_keys_too() {
    // 文字列キーでも裸の値は受けない (`vram_budget = true` は auto の意味に
    // ならない。auto は env だけの綴り)。
    for body in ["vram_budget = true\n", "host = yes\n", "name = on\n"] {
        let e = parse_str(body, "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("未対応"), "{body:?}: {e}");
        assert!(e.contains("文字列は `\"...\"`"), "{body:?}: {e}");
    }
}

#[test]
fn quoted_boolean_looking_values_are_plain_strings() {
    let f = parse_str(
        "name = \"true\"\nhost = 'false'\nvram_budget = \"yes\"\ndir = \"on\"\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("name"), Some(&Value::Str("true".into())));
    assert_eq!(f.get("host"), Some(&Value::Str("false".into())));
    assert_eq!(f.get("vram_budget"), Some(&Value::Str("yes".into())));
    assert_eq!(f.get("dir"), Some(&Value::Str("on".into())));
}

#[test]
fn quoted_boolean_for_an_integer_key_is_a_type_error_with_the_value() {
    for (key, body) in [
        ("port", "port = \"true\"\n"),
        ("max_ctx", "max_ctx = 'false'\n"),
    ] {
        let e = parse_str(body, "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains(&format!("`{key}` は整数")), "{body:?}: {e}");
        // 非秘密のキーなので指定値はそのまま出す (直す手掛かり)。
        assert!(
            e.contains("`true`") || e.contains("`false`"),
            "{body:?}: 指定値が無い: {e}"
        );
    }
}

#[test]
fn vram_budget_accepts_auto_and_mib_integers() {
    let f = parse_str("vram_budget = \"auto\"\nvram_budget2 = 0\n", "t.toml");
    // vram_budget2 は未知キー。1 キーずつ確かめる。
    assert!(f.is_err());
    let f = parse_str("vram_budget = \"auto\"\n", "t.toml").unwrap();
    assert_eq!(f.get("vram_budget"), Some(&Value::Str("auto".into())));
    let f = parse_str("vram_budget = 1024\n", "t.toml").unwrap();
    assert_eq!(f.get("vram_budget"), Some(&Value::Str("1024".into())));
}

// ------------------------------------------------------ 4. INI セクション

#[test]
fn ini_section_on_the_first_line_is_rejected() {
    let e = parse_str("[server]\nport = 8080\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("セクション ([...]) は未対応"), "{e}");
    assert!(e.contains("`key = value` を並べる"), "{e}");
    assert!(e.contains("[server]") || e.contains("セクション"), "{e}");
}

#[test]
fn ini_section_after_entries_reports_its_own_line() {
    let e = parse_str("port = 8080\nhost = \"127.0.0.1\"\n[server]\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 3);
    assert!(e.contains("セクション"), "{e}");
}

#[test]
fn ini_section_variants_are_all_rejected() {
    for body in [
        "[server]\n",
        "  [ server ]\n",
        "[[table]]\n",
        "[a.b]\n",
        "\t[section]\n",
    ] {
        let e = parse_str(body, "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("セクション"), "{body:?}: {e}");
    }
}

#[test]
fn section_like_text_inside_a_quoted_value_is_not_a_section() {
    let f = parse_str(
        "name = \"[server]\"\nhost = '[a.b]'\ndir = \"C:\\\\x[1]\"\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("name"), Some(&Value::Str("[server]".into())));
    assert_eq!(f.get("host"), Some(&Value::Str("[a.b]".into())));
    assert_eq!(f.get("dir"), Some(&Value::Str("C:\\x[1]".into())));
}

#[test]
fn section_like_text_in_a_comment_is_ignored() {
    let f = parse_str("# [server]\nport = 8080 # [other]\n", "t.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(8080)));
    assert_eq!(f.entries.len(), 1);
}

// -------------------------------------------------------- 5. 重複キー

#[test]
fn duplicate_key_reports_second_and_first_lines() {
    let e = parse_str("port = 8080\nhost = \"127.0.0.1\"\nport = 8081\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 3);
    assert!(e.contains("キー `port` が重複"), "{e}");
    assert!(e.contains("1 行目で既に定義"), "{e}");
}

#[test]
fn duplicate_with_identical_value_is_still_rejected() {
    let e = parse_str("max_ctx = 4096\nmax_ctx = 4096\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 2);
    assert!(e.contains("重複"), "{e}");
    assert!(e.contains("1 行目で既に定義"), "{e}");
}

#[test]
fn duplicate_across_comments_and_blank_lines_uses_physical_lines() {
    let e = parse_str("# c\n\nkv_slots = 2\n\nkv_slots = 3\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 5);
    assert!(e.contains("3 行目で既に定義"), "{e}");
}

#[test]
fn range_error_wins_over_duplicate_on_the_first_occurrence() {
    // 1 回目が範囲外。重複 (2 行目) より先に、最初に壊れている行を指す。
    let e = parse_str("port = 70000\nport = 8080\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("0..=65535"), "{e}");
    assert!(!e.contains("重複"), "{e}");
}

#[test]
fn section_error_wins_over_a_later_duplicate() {
    let e = parse_str("[server]\nport = 8080\nport = 8081\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("セクション"), "{e}");
    assert!(!e.contains("重複"), "{e}");
}

#[test]
fn keys_are_case_sensitive_so_a_case_variant_is_unknown_not_duplicate() {
    let e = parse_str("Port = 8080\nport = 8081\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("未知のキー `Port`"), "{e}");
    assert!(e.contains("もしかして: port"), "{e}");
    assert!(!e.contains("重複"), "{e}");
}

// --------------------------------- 6. 診断は 1 行・秘密値は出さない

#[test]
fn integer_range_errors_show_the_value_for_non_secret_keys() {
    // `max_tokens` は名前だけなら *TOKEN* に当たるが、env 名が非秘密の
    // 数値リミットとして明示されているので値を出してよい。
    let e = parse_str("max_tokens = 0\n", "t.toml").unwrap_err();
    assert!(e.contains("`max_tokens`"), "{e}");
    assert!(e.contains("指定値 0"), "{e}");
    assert!(!e.contains("<redacted>"), "{e}");
}

#[test]
fn secret_named_key_values_are_redacted_in_value_errors() {
    // 裸の値 (未対応の書き方) はキー名だけで秘密判定し、値を伏せる。
    for (key, body) in [
        ("api_key", "api_key = zq3384sentinelA\n"),
        ("x-api-key", "x-api-key = zq3384sentinelB\n"),
        ("db-password", "db-password = zq3384sentinelC\n"),
        ("auth_token", "auth_token = zq3384sentinelD\n"),
    ] {
        let e = parse_str(body, "t.toml").unwrap_err();
        assert_actionable(&e, "t.toml", 1);
        assert!(e.contains("<redacted>"), "{key}: {e}");
        assert!(!e.contains("zq3384sentinel"), "{key}: 秘密値が漏れた: {e}");
        assert!(e.contains(key), "{key}: キー名が無い: {e}");
    }
}

#[test]
fn unknown_secret_key_error_shows_name_only() {
    let e = parse_str("api_key = \"zq3384sentinelE\"\n", "t.toml").unwrap_err();
    assert_actionable(&e, "t.toml", 1);
    assert!(e.contains("未知のキー `api_key`"), "{e}");
    assert!(!e.contains("zq3384sentinelE"), "秘密値が漏れた: {e}");
    // 有効キー一覧まで出す (直し方が分かる)。
    for key in config::KEYS {
        assert!(e.contains(key), "有効キー {key} が無い: {e}");
    }
}

#[test]
fn load_reports_path_line_and_never_leaks_a_secret_elsewhere() {
    let dir = tmpdir("load");
    let path = dir.join("bad.toml");
    std::fs::write(
        &path,
        "dir = \"/models/3384\"\nport = 65536\napi_key = \"zq3384sentinelF\"\n",
    )
    .unwrap();

    let e = load(&path).unwrap_err();
    let origin = path.display().to_string();
    assert_actionable(&e, &origin, 2);
    assert!(e.contains("`port`"), "{e}");
    assert!(e.contains("0..=65535"), "{e}");
    assert!(!e.contains("zq3384sentinelF"), "秘密値が漏れた: {e}");
    assert!(!e.contains("panicked at"), "{e}");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn every_upper_bound_reports_the_same_range_in_the_error() {
    // 上限 +1 の診断文が、キーごとの期待範囲と一致すること。
    let cases: [(&str, u64, u64); 4] = [
        ("port", 0, 65535),
        ("max_ctx", 1, u32::MAX as u64),
        ("max_tokens", 1, u32::MAX as u64),
        ("kv_slots", 0, 8),
    ];
    for (key, min, max) in cases {
        let e = parse_str(&format!("{key} = {}\n", max + 1), "t.toml").unwrap_err();
        assert!(
            e.contains(&format!("{min}..={max}")),
            "{key}: 診断の範囲が期待と違う: {e}"
        );
        // 上限そのものは通る。
        let f = parse_str(&format!("{key} = {max}\n"), "t.toml").unwrap();
        assert_eq!(f.get(key), Some(&Value::Int(max as i64)), "{key}");
    }
}
