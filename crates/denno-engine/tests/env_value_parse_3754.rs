//! task 3754: `DENNO_*` の値を読む規則が全ゲートで同じであることを固定する。
//!
//! 対象は `denno-telemetry::env_parse` の共通規則と、それに委譲した各 crate の
//! 代表的なゲート。真偽値は
//!   - 前後の空白を無視 / 空は未設定と同じ / ASCII 大文字小文字を無視
//!   - on: `1` `true` `yes` `on` / off: `0` `false` `no` `off`
//!   - 未知の値はゲートの既定へ
//! 数値は
//!   - 前後の空白を無視 / 空は既定
//!   - 負号・小数・桁あふれ・単位付き・末尾ゴミは既定 (panic しない)
//!
//! どのケースも in-process で env を設定してから読み、必ず元に戻す。

use std::sync::Mutex;

use denno_telemetry::env_parse::{
    bool_or, parse_bool, parse_f32, parse_f64, parse_num_opt, parse_u64, parse_usize,
};

/// このファイル内の env 操作を直列化する (他テストの env と混ぜない)。
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::set_var(key, value);
        Self { key, prev }
    }

    fn unset(key: &'static str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::remove_var(key);
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

const ON: &[&str] = &["1", "true", "yes", "on", " TRUE ", "On", "yEs", " 1 "];
const OFF: &[&str] = &["0", "false", "no", "off", " FALSE ", "No", "Off", " 0 "];
const UNKNOWN: &[&str] = &["2", "yesplease", "-1", "00", "null", "1k", "0x1", "なにか"];

#[test]
fn parse_bool_truth_table_is_one_rule() {
    for v in [None, Some(""), Some(" "), Some("\t\n")] {
        assert_eq!(parse_bool(v), None, "空/未設定は None: {v:?}");
    }
    for v in ON {
        assert_eq!(parse_bool(Some(v)), Some(true), "{v:?}");
    }
    for v in OFF {
        assert_eq!(parse_bool(Some(v)), Some(false), "{v:?}");
    }
    for v in UNKNOWN {
        assert_eq!(parse_bool(Some(v)), None, "未知は None: {v:?}");
    }
    // 非 ASCII・NUL・長大文字列でも panic しない。
    let long = "x".repeat(4096);
    for v in ["Ω", "ｌｒｕ", "1\u{0}", "true\u{3000}", long.as_str()] {
        let _ = parse_bool(Some(v));
    }
}

#[test]
fn bool_or_defaults_are_per_gate_but_parsing_is_shared() {
    assert!(bool_or(None, true));
    assert!(!bool_or(None, false));
    assert!(bool_or(Some(""), true));
    assert!(!bool_or(Some(""), false));
    for v in UNKNOWN {
        assert!(bool_or(Some(v), true), "{v:?} default true");
        assert!(!bool_or(Some(v), false), "{v:?} default false");
    }
}

#[test]
fn numeric_rule_trims_signs_overflow_units_and_garbage() {
    // 前後の空白・先頭の + は読む。
    assert_eq!(parse_usize("T1", Some(" 8 "), 3), 8);
    assert_eq!(parse_usize("T2", Some("+8"), 3), 8);
    assert_eq!(parse_u64("T3", Some(" 18446744073709551615 "), 0), u64::MAX);
    assert_eq!(parse_f32("T4", Some(" 0.25 "), 1.0), 0.25);
    assert_eq!(parse_f64("T5", Some("-0.5"), 2.0), -0.5);
    // 負・小数 (整数型)・桁あふれ・単位付き・末尾ゴミは既定。
    for v in ["-1", "1.5", "8k", "8 MiB", "8x", "0x10", "1e3", "18446744073709551616"] {
        assert_eq!(parse_usize("T6", Some(v), 7), 7, "{v:?}");
        assert_eq!(parse_u64("T7", Some(v), 7), 7, "{v:?}");
    }
    // 空・未設定・空白は既定。NaN/inf も既定。
    assert_eq!(parse_usize("T8", None, 7), 7);
    assert_eq!(parse_usize("T9", Some("   "), 7), 7);
    assert_eq!(parse_f32("T10", Some("NaN"), 0.5), 0.5);
    assert_eq!(parse_f64("T11", Some("inf"), 0.5), 0.5);
    // 「既定が呼び出し側」版は未設定/空/不正で None。
    assert_eq!(parse_num_opt::<u64>("T12", None), None);
    assert_eq!(parse_num_opt::<u64>("T13", Some("")), None);
    assert_eq!(parse_num_opt::<u64>("T14", Some("junk")), None);
    assert_eq!(parse_num_opt::<u64>("T15", Some(" 42 ")), Some(42));
}

#[test]
fn engine_bool_gates_agree() {
    use denno_engine::model::expert_batch::batch_from_value;
    use denno_engine::model::expert_vram::flag_on;
    use denno_engine::model::exp_page_hint::on_from_value;
    use denno_engine::model::h2d_ring::enabled_from_value;
    use denno_engine::model::moe_expert::q4_det_from_value;
    use denno_engine::model::start_warm::{enabled_from, fast_init_from};
    use denno_engine::quant::{gguf_chunked_from_value, mmap_weights_from_value};
    use denno_engine::sampler::argmax_fast_from_value;

    // (名前, 既定 on?, 純関数)
    let gates: &[(&str, bool, fn(Option<&str>) -> bool)] = &[
        ("expert_vram::flag_on", false, flag_on),
        ("exp_page_hint::on_from_value", false, on_from_value),
        ("h2d_ring::enabled_from_value", false, enabled_from_value),
        ("moe_expert::q4_det_from_value", false, q4_det_from_value),
        ("quant::mmap_weights_from_value", false, mmap_weights_from_value),
        ("sampler::argmax_fast_from_value", true, argmax_fast_from_value),
        ("expert_batch::batch_from_value", true, batch_from_value),
        ("start_warm::enabled_from", false, enabled_from),
        ("start_warm::fast_init_from", true, fast_init_from),
        ("quant::gguf_chunked_from_value", true, gguf_chunked_from_value),
    ];
    for &(name, default, f) in gates {
        assert_eq!(f(None), default, "{name}: 未設定は既定");
        assert_eq!(f(Some("")), default, "{name}: 空は未設定と同じ");
        assert_eq!(f(Some("   ")), default, "{name}: 空白のみは未設定と同じ");
        for v in ON {
            assert!(f(Some(v)), "{name}: on 表記 {v:?}");
        }
        for v in OFF {
            assert!(!f(Some(v)), "{name}: off 表記 {v:?}");
        }
        for v in UNKNOWN {
            assert_eq!(f(Some(v)), default, "{name}: 未知 {v:?} は既定");
        }
    }
}

#[test]
fn telemetry_bool_gates_agree() {
    use denno_telemetry::{
        act_dbg_from_value, act_from_value, arch_dbg_from_value, arch_from_value, lazy_from_value,
        topk_telemetry_from_value,
    };

    let gates: &[(&str, bool, fn(Option<&str>) -> bool)] = &[
        ("lazy_from_value", true, lazy_from_value),
        ("arch_from_value", false, arch_from_value),
        ("arch_dbg_from_value", false, arch_dbg_from_value),
        ("act_from_value", false, act_from_value),
        ("act_dbg_from_value", false, act_dbg_from_value),
        ("topk_telemetry_from_value", false, topk_telemetry_from_value),
    ];
    for &(name, default, f) in gates {
        assert_eq!(f(None), default, "{name}: 未設定");
        assert_eq!(f(Some("")), default, "{name}: 空");
        for v in ON {
            assert!(f(Some(v)), "{name}: {v:?}");
        }
        for v in OFF {
            assert!(!f(Some(v)), "{name}: {v:?}");
        }
        for v in UNKNOWN {
            assert_eq!(f(Some(v)), default, "{name}: 未知 {v:?}");
        }
    }
}

#[test]
fn numeric_gates_agree_and_never_become_zero_on_garbage() {
    use denno_engine::kv_snapshot::{quota_mb_from_value, DEFAULT_QUOTA_MB};
    use denno_engine::model::expert_vram::{min_hit_from_value, vram_mb_from_value};
    use denno_engine::model::exp_page_hint::{
        min_tok_from_value, warm_mb_from_value, DEFAULT_MIN_TOK, DEFAULT_WARM_MB,
    };
    use denno_engine::model::h2d_ring::slots_from_value;
    use denno_engine::model::start_warm::{secs_from, threads_from, DEFAULT_SECS, DEFAULT_THREADS};
    use denno_telemetry::act_topk_from_value;

    // 未設定・空は既定。
    assert_eq!(quota_mb_from_value(None), DEFAULT_QUOTA_MB);
    assert_eq!(quota_mb_from_value(Some("")), DEFAULT_QUOTA_MB);
    assert_eq!(min_tok_from_value(None), DEFAULT_MIN_TOK);
    assert_eq!(warm_mb_from_value(Some(" ")), DEFAULT_WARM_MB);
    assert_eq!(act_topk_from_value(Some("")), 64);
    assert_eq!(threads_from(None), DEFAULT_THREADS);
    assert_eq!(secs_from(None), DEFAULT_SECS);

    // 空白付き・先頭 + は読む。
    assert_eq!(quota_mb_from_value(Some(" 1024 ")), 1024);
    assert_eq!(min_tok_from_value(Some("+2048")), 2048);
    assert_eq!(warm_mb_from_value(Some(" 256 ")), 256);
    assert_eq!(act_topk_from_value(Some(" 32 ")), 32);
    assert_eq!(threads_from(Some(" 4 ")), 4);
    assert_eq!(secs_from(Some(" 2.5 ")), 2.5);

    // 不正値は既定 (0 に化けない)。secs は f64 なので "1.5"/"1e3" は有効。
    for v in ["junk", "-1", "1.5", "8k", "18446744073709551616"] {
        assert_eq!(quota_mb_from_value(Some(v)), DEFAULT_QUOTA_MB, "{v:?}");
        assert_eq!(min_tok_from_value(Some(v)), DEFAULT_MIN_TOK, "{v:?}");
        assert_eq!(warm_mb_from_value(Some(v)), DEFAULT_WARM_MB, "{v:?}");
        assert_eq!(act_topk_from_value(Some(v)), 64, "{v:?}");
        assert_eq!(threads_from(Some(v)), DEFAULT_THREADS, "{v:?}");
        assert_eq!(vram_mb_from_value(Some(v)), 0, "{v:?}");
        assert_eq!(slots_from_value(Some(v)), slots_from_value(None), "{v:?}");
    }
    for v in ["junk", "-1", "8k", "8 MiB", "8x", "0x10", "NaN", "inf"] {
        assert_eq!(secs_from(Some(v)), DEFAULT_SECS, "{v:?}");
    }

    // 0 は有効値 (ゲート固有の「無効」を含む)。
    assert_eq!(quota_mb_from_value(Some("0")), 0);
    assert_eq!(vram_mb_from_value(Some("0")), 0);

    // 0..1 に clamp する f32 ゲートも既定へ落ちる。
    let default_hit = min_hit_from_value(None);
    assert_eq!(min_hit_from_value(Some("junk")), default_hit);
    assert_eq!(min_hit_from_value(Some("NaN")), default_hit);
    assert_eq!(min_hit_from_value(Some("0.25")), 0.25);
}

/// 実際の env 読み出し経路を in-process で回す (設定 → 読む → 元に戻す)。
#[test]
fn real_env_readers_use_the_same_rule() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 数値ゲート: 空白付きは読み、ゴミは既定。
    {
        let _e = EnvGuard::set("DENNO_KV_SNAPSHOT_MB", " 1024 ");
        assert_eq!(
            denno_engine::kv_snapshot::quota_bytes_from_env(),
            1024 * 1024 * 1024
        );
    }
    {
        let _e = EnvGuard::set("DENNO_KV_SNAPSHOT_MB", "garbage");
        assert_eq!(
            denno_engine::kv_snapshot::quota_bytes_from_env(),
            denno_engine::kv_snapshot::DEFAULT_QUOTA_MB * 1024 * 1024
        );
    }
    {
        let _e = EnvGuard::unset("DENNO_KV_SNAPSHOT_MB");
        assert_eq!(
            denno_engine::kv_snapshot::quota_bytes_from_env(),
            denno_engine::kv_snapshot::DEFAULT_QUOTA_MB * 1024 * 1024
        );
    }

    // 真偽ゲート: 共通規則を env 経由で読む (OnceLock を使わない経路)。
    for (raw, want) in [(" 1 ", true), ("ON", true), ("0", false), ("", false)] {
        let _e = EnvGuard::set("DENNO_TASK3754_PROBE", raw);
        let got = bool_or(
            std::env::var("DENNO_TASK3754_PROBE").ok().as_deref(),
            false,
        );
        assert_eq!(got, want, "{raw:?}");
    }
    {
        let _e = EnvGuard::set("DENNO_TASK3754_PROBE", "2");
        assert!(bool_or(
            std::env::var("DENNO_TASK3754_PROBE").ok().as_deref(),
            true
        ));
        assert!(!bool_or(
            std::env::var("DENNO_TASK3754_PROBE").ok().as_deref(),
            false
        ));
    }
}

/// 各 crate のヘルパが共通規則へ委譲していることをソースで固定する。
/// (cli / server は denno-engine の統合テストからリンクできないため。)
#[test]
fn helpers_delegate_to_the_shared_rule() {
    let cli_env = include_str!("../../denno-cli/src/serve_flash_env.rs");
    let cli_metrics = include_str!("../../denno-cli/src/serve_metrics.rs");
    let cli_radix = include_str!("../../denno-cli/src/kv_radix.rs");
    let srv_metrics = include_str!("../../denno-server/src/metrics.rs");
    for (name, src) in [
        ("denno-cli/serve_flash_env.rs", cli_env),
        ("denno-cli/serve_metrics.rs", cli_metrics),
        ("denno-cli/kv_radix.rs", cli_radix),
        ("denno-server/metrics.rs", srv_metrics),
    ] {
        assert!(
            src.contains("env_parse::bool_or") || src.contains("env_parse::parse_"),
            "{name} が共通ヘルパに委譲していない"
        );
    }

    let engine_flag = include_str!("../src/model/expert_vram.rs");
    let engine_warm = include_str!("../src/model/start_warm.rs");
    assert!(engine_flag.contains("env_parse::bool_or"));
    assert!(engine_warm.contains("env_parse::bool_or"));
    assert!(engine_warm.contains("env_parse::parse_"));

    // 旧来の「set されていれば値に関係なく on」は bool ゲートから消えている。
    let telemetry_lib = include_str!("../../denno-telemetry/src/lib.rs");
    assert!(!telemetry_lib.contains("map(|v| v != \"0\")"));
}
