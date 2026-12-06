//! task 3754: `DENNO_*` 環境変数の値を読む規則を 1 か所にまとめる。
//!
//! この木には `DENNO_*` のゲートが約 700 本あり、値を読む小さな関数が
//! crate をまたいで多数ある。以前は同じ綴り (`"1"` / `"true"` / `"on"` /
//! `"0"` / `"false"` / 空 / 前後の空白 / 大文字) が関数ごとに違う意味に
//! なっていた。ここで **1 つの規則** を決め、各 crate のヘルパはこれに
//! 委譲する。
//!
//! ## 真偽値 (`parse_bool` / `bool_or`)
//!
//! 1. 前後の ASCII 空白は無視する。
//! 2. 空文字は「未設定」と同じ扱い (`None` を返す)。
//! 3. ASCII の大文字小文字は区別しない。
//! 4. on: `"1"` / `"true"` / `"yes"` / `"on"`。
//! 5. off: `"0"` / `"false"` / `"no"` / `"off"`。
//! 6. それ以外 (`"2"`、`"yesplease"`、単位付き、負号付きなど) は
//!    `None`。呼び出し側の既定値に落ちる。panic はしない。
//!
//! 既定値はゲートごとに違ってよい (既定 on のゲートは `bool_or(v, true)`、
//! 既定 off は `bool_or(v, false)`)。**値の解釈** が全ゲートで同じ、という
//! のがこの規則の意味。`"1"` / `"0"` / 未設定 の意味は変えない。
//!
//! ## 数値 (`parse_usize` / `parse_u64` / `parse_f32` / `parse_f64`)
//!
//! 1. 前後の ASCII 空白は無視する。
//! 2. 空文字は「未設定」と同じ (既定を返す)。
//! 3. その型として読めない値 (負号・小数・桁あふれ・単位付き・末尾ゴミ)
//!    は既定を返す。panic しない。
//! 4. 読めない値は **env 名ごとに 1 回だけ** stderr に警告を出す。
//!    黙って 0 になることはない (既定が 0 のゲートは既定として 0)。
//!
//! 範囲の clamp や「0 は無効」といったゲート固有の後処理は呼び出し側に
//! 残す。ここは「文字列 → 型」の解釈だけを持つ。

use std::collections::HashSet;
use std::str::FromStr;
use std::sync::{Mutex, OnceLock};

/// 真偽値の on 表記 (小文字)。`parse_bool` の唯一の定義。
pub const TRUE_SPELLINGS: &[&str] = &["1", "true", "yes", "on"];
/// 真偽値の off 表記 (小文字)。`parse_bool` の唯一の定義。
pub const FALSE_SPELLINGS: &[&str] = &["0", "false", "no", "off"];

/// 前後の ASCII 空白だけを落とす。
///
/// `str::trim` は Unicode 空白 (NBSP / 全角空白 / LINE SEPARATOR) も落とすため、
/// このモジュールの規則「前後の **ASCII** 空白は無視する」と食い違っていた
/// (task 4464)。`"\\u{00A0}1"` が `true` になっていたのを、未知の綴り
/// (= `None` → ゲート既定) に戻す。VT (`\u{0B}`) は Unicode の White_Space
/// かつ ASCII なので従来どおり落とす。
fn trim_ascii_whitespace(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_ascii() && c.is_whitespace())
}

/// `DENNO_*` の真偽値を読む。空・未設定・未知の綴りは `None`。
///
/// 既定値へ落とすには [`bool_or`] を使う。
pub fn parse_bool(v: Option<&str>) -> Option<bool> {
    let s = trim_ascii_whitespace(v?);
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if TRUE_SPELLINGS.contains(&lower.as_str()) {
        Some(true)
    } else if FALSE_SPELLINGS.contains(&lower.as_str()) {
        Some(false)
    } else {
        None
    }
}

/// [`parse_bool`] + ゲートの既定値。
pub fn bool_or(v: Option<&str>, default: bool) -> bool {
    parse_bool(v).unwrap_or(default)
}

/// 警告済みの env 名 (プロセスで 1 回だけ出す)。
fn warned() -> &'static Mutex<HashSet<&'static str>> {
    static WARNED: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    WARNED.get_or_init(|| Mutex::new(HashSet::new()))
}

fn warn_once(name: &'static str, raw: &str) {
    let mut set = match warned().lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if set.insert(name) {
        eprintln!("DENNO: ignoring invalid value for {name}: {raw:?} (using default)");
    }
}

/// 数値 env を読む共通規則。読めない値は既定 + env 名ごとに 1 回警告。
pub fn parse_num<T>(name: &'static str, v: Option<&str>, default: T) -> T
where
    T: FromStr,
{
    parse_num_opt(name, v).unwrap_or(default)
}

/// [`parse_num`] の「既定が呼び出し側にある」版。未設定・空・読めない値は
/// `None` (読めない値は警告する)。
pub fn parse_num_opt<T>(name: &'static str, v: Option<&str>) -> Option<T>
where
    T: FromStr,
{
    let s = v.map(trim_ascii_whitespace).filter(|s| !s.is_empty())?;
    match s.parse::<T>() {
        Ok(n) => Some(n),
        Err(_) => {
            warn_once(name, s);
            None
        }
    }
}

/// `usize` 版。負号・小数・桁あふれ・単位付きは既定。
pub fn parse_usize(name: &'static str, v: Option<&str>, default: usize) -> usize {
    parse_num(name, v, default)
}

/// `u64` 版。
pub fn parse_u64(name: &'static str, v: Option<&str>, default: u64) -> u64 {
    parse_num(name, v, default)
}

/// `f32` 版。NaN / inf は既定。
pub fn parse_f32(name: &'static str, v: Option<&str>, default: f32) -> f32 {
    match parse_num::<f32>(name, v, default) {
        x if x.is_finite() => x,
        _ => default,
    }
}

/// `f64` 版。NaN / inf は既定。
pub fn parse_f64(name: &'static str, v: Option<&str>, default: f64) -> f64 {
    match parse_num::<f64>(name, v, default) {
        x if x.is_finite() => x,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bool_truth_table() {
        for v in [None, Some(""), Some("   "), Some("\t\n")] {
            assert_eq!(parse_bool(v), None, "{v:?}");
        }
        for v in ["1", "true", "yes", "on", " TRUE ", "On", "yEs"] {
            assert_eq!(parse_bool(Some(v)), Some(true), "{v:?}");
        }
        for v in ["0", "false", "no", "off", " FALSE ", "No", "Off"] {
            assert_eq!(parse_bool(Some(v)), Some(false), "{v:?}");
        }
        for v in ["2", "yesplease", "なにか", "-1", "true ", " 1"] {
            let want = match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Some(true),
                "0" | "false" | "no" | "off" => Some(false),
                _ => None,
            };
            assert_eq!(parse_bool(Some(v)), want, "{v:?}");
        }
        for v in ["2", "yesplease", "なにか", "-1", "1k", "0x1"] {
            assert_eq!(parse_bool(Some(v)), None, "{v:?}");
        }
    }

    #[test]
    fn bool_or_uses_default_for_empty_and_unknown() {
        assert!(bool_or(None, true));
        assert!(!bool_or(None, false));
        assert!(bool_or(Some(""), true));
        assert!(!bool_or(Some(""), false));
        assert!(bool_or(Some("2"), true));
        assert!(!bool_or(Some("2"), false));
        assert!(bool_or(Some(" ON "), false));
        assert!(!bool_or(Some(" OFF "), true));
    }

    #[test]
    fn numbers_trim_and_fall_back() {
        assert_eq!(parse_usize("T", Some(" 8 "), 3), 8);
        assert_eq!(parse_usize("T", Some("+8"), 3), 8);
        assert_eq!(parse_usize("T", Some("8k"), 3), 3);
        assert_eq!(parse_usize("T", Some("-1"), 3), 3);
        assert_eq!(parse_usize("T", Some("18446744073709551616"), 3), 3);
        assert_eq!(parse_usize("T", None, 3), 3);
        assert_eq!(parse_usize("T", Some("   "), 3), 3);
        assert_eq!(parse_u64("T", Some(" 12 "), 5), 12);
        assert_eq!(parse_u64("T", Some("1.5"), 5), 5);
        assert_eq!(parse_f32("T", Some(" 0.5 "), 1.0), 0.5);
        assert_eq!(parse_f32("T", Some("NaN"), 1.0), 1.0);
        assert_eq!(parse_f64("T", Some("inf"), 2.0), 2.0);
        assert_eq!(parse_f64("T", Some("-0.25"), 2.0), -0.25);
    }
}
