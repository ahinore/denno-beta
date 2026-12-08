//! task 5074: 不正な UTF-8 の `OsString` を値に持つ `DENNO_*` 環境変数の扱い。
//!
//! task 3754 / 4464 の規則は「値は `&str` として読む。読めない値は既定へ落ちる」。
//! `denno_telemetry::env_parse` は `Option<&str>` を受けるので、不正な UTF-8 の
//! `OsString` を値に持つ env は **呼び出し側の `env::var(name).ok()` が `None` に
//! なる**ことで既定へ落ちる。ここが崩れる (lossy 変換などで未知の綴りが真値に
//! 化ける) と fail-open になるため、その境界を決定的に固定する。
//!
//! - `env::var` は不正 UTF-8 で `Err` を返す (→ `env_parse` の既定へ)。
//! - `env::var_os` は生バイトをそのまま返す (存在判定ゲートは「設定済み」と見る)。
//! - 不正 UTF-8 はどの真偽表記にも化けない (既定 off のゲートは off のまま)。
//!
//! Unix 専用 (`OsStringExt::from_vec` で生バイトを組む)。

#![cfg(unix)]

use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::sync::Mutex;

use denno_telemetry::env_parse::{bool_or, parse_bool, parse_f32, parse_u64, parse_usize};

/// このファイル内の env 操作を直列化する。
static LOCK: Mutex<()> = Mutex::new(());

/// env を生バイトで設定し、drop で元へ戻す。
struct RawEnv {
    key: &'static str,
    prev: Option<OsString>,
}

impl RawEnv {
    fn set(key: &'static str, bytes: &[u8]) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, OsString::from_vec(bytes.to_vec()));
        Self { key, prev }
    }
}

impl Drop for RawEnv {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

/// 有効な UTF-8 にならない生バイト列 (単独の 0xFF / 途中で切れた 2 バイト列など)。
const INVALID: &[&[u8]] = &[
    &[0xFF],
    &[0xFE, 0xFF],
    &[0x80],
    b"1\xFF",    // 「1」+ 不正バイト
    b"\xFF1",    // 不正バイト + 「1」
    b"tr\xFFue", // 途中に不正バイト
    b"\xC3\x28", // 不正な 2 バイト列 (UTF-8 として不完全)
];

#[test]
fn invalid_utf8_env_value_is_unreadable_as_str_and_falls_back() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (i, raw) in INVALID.iter().enumerate() {
        // テストごとに別名 (他テストの OnceLock キャッシュと混ざらないように)。
        let key: &'static str = Box::leak(format!("DENNO_TEST_UTF8_EDGE_{i}").into_boxed_str());
        let _env = RawEnv::set(key, raw);

        // (1) `&str` としては読めない。これが既定へ落ちる根拠。
        assert!(
            std::env::var(key).is_err(),
            "不正 UTF-8 {raw:?} が env::var で読めてしまった"
        );

        // (2) `var_os` は生バイトを保つ (存在判定ゲートは「設定済み」を見る)。
        let os = std::env::var_os(key).expect("var_os は設定済みを返すはず");
        assert_eq!(os.as_encoded_bytes(), *raw, "var_os がバイトを変えた");

        // (3) 共有規則に通すと「未設定」と同じ = 既定へ。fail-open しない。
        let as_str = std::env::var(key).ok();
        assert_eq!(parse_bool(as_str.as_deref()), None, "{raw:?}");
        assert_eq!(parse_usize(key, as_str.as_deref(), 7), 7, "{raw:?}");
        assert_eq!(parse_u64(key, as_str.as_deref(), 7), 7, "{raw:?}");
        assert_eq!(parse_f32(key, as_str.as_deref(), 1.5), 1.5, "{raw:?}");
        // 既定 off のゲートは off のまま / 既定 on のゲートは既定 on のまま。
        assert!(!bool_or(as_str.as_deref(), false), "{raw:?}");
        assert!(bool_or(as_str.as_deref(), true), "{raw:?}");
    }
}

#[test]
fn valid_value_after_invalid_is_read_normally() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let key: &'static str = "DENNO_TEST_UTF8_EDGE_VALID";
    {
        let _env = RawEnv::set(key, &[0xFF]);
        assert!(std::env::var(key).is_err());
    }
    // drop で元へ戻ったあと、正常値は普通に読める。
    let _env = RawEnv::set(key, b"  on  ");
    assert_eq!(parse_bool(std::env::var(key).ok().as_deref()), Some(true));
}
