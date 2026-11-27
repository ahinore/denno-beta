//! task 2029: `denno_engine::gpu_report` の空状態・書式・非有限値・情報漏れの境界テスト。
//!
//! # 対象 API の実状 (src/gpu_report.rs を先に確認した結果)
//!
//! `gpu_report` は JSON を直接書かない。公開しているのは
//! (1) `u64` のヒット数リーダ 5 種、(2) `Option<String>` の診断行 10 種、
//! (3) それらの reset、(4) PDL 窓のガードだけ。したがって「JSON」は
//! 呼び出し側 (denno-cli の serve ログ / 計測集計) がこの読み出し口から
//! 組み立てる投影になる。ここではその投影をテスト内で固定し、
//! 数値がすべて整数 (u64) で、NaN / Infinity を JSON に混ぜないこと、
//! 出力が決定的であることを縛る。src/ は変更しない。
//!
//! 診断行は `cuda` feature 無しでは常に `None`。CPU ゲートでは「空状態」と
//! 「読み出しが panic しないこと」が主で、`Some` が返る環境 (cuda 有り) でも
//! 同じアサーションが通るよう、行の中身は一般則 (単一行・非空・非有限表記なし・
//! ホスト情報なし) だけを見る。
//!
//! カウンタはプロセス全体の static なので、このファイル内では [`serial`] で
//! 直列化し、各テストの先頭で全 reset してから読む。環境変数は書き換えない。

use std::sync::{Mutex, MutexGuard};

use denno_engine::gpu_report;
use serde_json::{json, Value};

/// `gpu_report` のグローバルカウンタを触るテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// 全リーダを既定状態に戻したうえで排他を取る。poison はテスト失敗を
/// 握り潰さないよう中身を取り出して続行する (目的は直列化だけ)。
fn serial() -> MutexGuard<'static, ()> {
    let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_all();
    g
}

/// 公開されている reset をすべて呼ぶ。
fn reset_all() {
    gpu_report::mix_upq8_reset();
    gpu_report::mix_up4_reset();
    gpu_report::mix_zc_reset();
    gpu_report::gdn_ba_par_reset();
    gpu_report::gdn_x_mix_reset();
    gpu_report::fused_qkv_post_reset();
    gpu_report::mix_nowait_reset();
    gpu_report::mix_nowait_full_reset();
    gpu_report::dec_sync_stream_reset();
    gpu_report::pf_pin_reset();
    gpu_report::cuda_pdl_reset();
}

/// 診断行の (名前, 値) を固定順で返す。順序はレポートの列順を兼ねる。
fn diagnostic_lines() -> Vec<(&'static str, Option<String>)> {
    vec![
        ("mix_upq8_check", gpu_report::mix_upq8_check_line()),
        ("gdn_ba_par", gpu_report::gdn_ba_par_line()),
        ("gdn_x_mix", gpu_report::gdn_x_mix_line()),
        ("fused_qkv_post", gpu_report::fused_qkv_post_line()),
        ("mix_nowait", gpu_report::mix_nowait_line()),
        ("mix_nowait_full", gpu_report::mix_nowait_full_line()),
        ("dec_sync_stream", gpu_report::dec_sync_stream_line()),
        ("pf_pin", gpu_report::pf_pin_line()),
        ("attn_fdec_boot", gpu_report::attn_fdec_boot_line()),
        ("sh_gu", gpu_report::sh_gu_line()),
        ("cuda_pdl", gpu_report::cuda_pdl_line()),
    ]
}

/// 呼び出し側が組み立てる想定の JSON 投影。数値はすべて u64 のまま、
/// 診断行は本文ではなく「出たかどうか」だけを持つ (本文は別経路のログ)。
fn json_projection() -> Value {
    let (no_h2d, no_d2h) = gpu_report::mix_zc_hits();
    let lines: serde_json::Map<String, Value> = diagnostic_lines()
        .into_iter()
        .map(|(name, line)| (name.to_string(), Value::Bool(line.is_some())))
        .collect();
    json!({
        "mix_upq8_hits": gpu_report::mix_upq8_hits(),
        "mix_up4_hits": gpu_report::mix_up4_hits(),
        "mix_zc_no_h2d": no_h2d,
        "mix_zc_no_d2h": no_d2h,
        "mix_zc_guard_hits": gpu_report::mix_zc_guard_hits(),
        "lines": Value::Object(lines),
    })
}

/// 非有限値の表記 (NaN / inf / Infinity) を空白区切りのトークンとして探す。
/// `info` のような語を誤検出しないよう、前後の記号を落として完全一致で見る。
fn has_non_finite_token(s: &str) -> bool {
    s.split_whitespace().any(|raw| {
        let t = raw.trim_matches(|c: char| {
            !(c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
        });
        matches!(
            t.to_ascii_lowercase().as_str(),
            "nan"
                | "+nan"
                | "-nan"
                | "inf"
                | "+inf"
                | "-inf"
                | "infinity"
                | "+infinity"
                | "-infinity"
        )
    })
}

/// ホスト名・ユーザ名・パス・URL の漏れを粗く検出する。
fn leak_markers(s: &str) -> Vec<&'static str> {
    const MARKERS: [&str; 8] = [
        "/home/",
        "/Users/",
        "/work/",
        "/tmp/",
        "\\Users\\",
        "file://",
        "http://",
        "https://",
    ];
    MARKERS.iter().copied().filter(|m| s.contains(m)).collect()
}

// ---------------------------------------------------------------------------
// 空状態
// ---------------------------------------------------------------------------

/// reset 直後の空レポート: 全カウンタ 0、全診断行 `None` (cuda 無しビルド)。
#[test]
fn empty_report_has_zero_counters_and_no_lines() {
    let _g = serial();

    assert_eq!(gpu_report::mix_upq8_hits(), 0);
    assert_eq!(gpu_report::mix_up4_hits(), 0);
    assert_eq!(gpu_report::mix_zc_hits(), (0, 0));
    assert_eq!(gpu_report::mix_zc_guard_hits(), 0);

    let lines = diagnostic_lines();
    assert_eq!(lines.len(), 11, "診断行の本数 (列順) を固定する");
    for (name, line) in &lines {
        if cfg!(not(feature = "cuda")) {
            assert!(line.is_none(), "{name} は cuda 無しでは None");
        }
    }
}

/// reset は冪等で、何度呼んでも同じ空状態に落ちる。
#[test]
fn reset_is_idempotent() {
    let _g = serial();
    reset_all();
    reset_all();

    assert_eq!(gpu_report::mix_upq8_hits(), 0);
    assert_eq!(gpu_report::mix_up4_hits(), 0);
    assert_eq!(gpu_report::mix_zc_hits(), (0, 0));
    assert_eq!(gpu_report::mix_zc_guard_hits(), 0);
    for (name, line) in diagnostic_lines() {
        if cfg!(not(feature = "cuda")) {
            assert!(line.is_none(), "{name} は reset 後 None");
        }
    }
}

/// 読み出しは panic せず、同じ状態での連続読み出しが同じ値を返す。
#[test]
fn readers_are_repeatable_without_panic() {
    let _g = serial();

    let first = (
        gpu_report::mix_upq8_hits(),
        gpu_report::mix_up4_hits(),
        gpu_report::mix_zc_hits(),
        gpu_report::mix_zc_guard_hits(),
    );
    let second = (
        gpu_report::mix_upq8_hits(),
        gpu_report::mix_up4_hits(),
        gpu_report::mix_zc_hits(),
        gpu_report::mix_zc_guard_hits(),
    );
    assert_eq!(first, second, "カウンタ読み出しは副作用なし");
}

// ---------------------------------------------------------------------------
// テキスト書式
// ---------------------------------------------------------------------------

/// 診断行は 1 行・非空・前後空白なし。`Some` のときだけ検査する。
#[test]
fn diagnostic_lines_are_single_line_non_empty() {
    let _g = serial();

    for (name, line) in diagnostic_lines() {
        if let Some(s) = line {
            assert!(!s.is_empty(), "{name} は空文字を返さない");
            assert_eq!(s, s.trim(), "{name} の前後に空白を付けない");
            assert!(!s.contains('\n'), "{name} は改行を含まない");
            assert!(!s.contains('\r'), "{name} は CR を含まない");
            assert!(!s.contains('\0'), "{name} は NUL を含まない");
        }
    }
}

/// 非有限値 (NaN / inf / Infinity) を診断行に出さない。
/// `mix_upq8_check_line` は `{:.3e}` で float を整形するので、
/// 比較結果が非有限になった場合はここで捕まる。
#[test]
fn diagnostic_lines_have_no_non_finite_tokens() {
    let _g = serial();

    for (name, line) in diagnostic_lines() {
        if let Some(s) = line {
            assert!(
                !has_non_finite_token(&s),
                "{name} に非有限値の表記が混ざった: {s}"
            );
        }
    }
}

/// 同じ空状態から 2 回組み立てたテキスト/JSON 投影は一致する (決定的)。
#[test]
fn report_projection_is_deterministic() {
    let _g = serial();

    // 行リーダの一部は読むと積算を 0 に戻す (drain) ので、同じ空状態を
    // reset で作り直してから 2 回組み立て、出力を比べる。
    reset_all();
    let a = json_projection().to_string();
    let lines_a: Vec<_> = diagnostic_lines();
    reset_all();
    let b = json_projection().to_string();
    let lines_b: Vec<_> = diagnostic_lines();

    assert_eq!(a, b, "JSON 投影は決定的");
    assert_eq!(lines_a, lines_b, "診断行の読み出し順・内容は決定的");
}

// ---------------------------------------------------------------------------
// JSON 投影
// ---------------------------------------------------------------------------

/// 投影のキー集合と型を固定する。数値はすべて u64 の整数 (float を混ぜない)。
#[test]
fn json_projection_has_integer_metrics_only() {
    let _g = serial();

    let v = json_projection();
    let obj = v.as_object().expect("投影はオブジェクト");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "lines",
            "mix_up4_hits",
            "mix_upq8_hits",
            "mix_zc_guard_hits",
            "mix_zc_no_d2h",
            "mix_zc_no_h2d",
        ]
    );

    for key in [
        "mix_upq8_hits",
        "mix_up4_hits",
        "mix_zc_no_h2d",
        "mix_zc_no_d2h",
        "mix_zc_guard_hits",
    ] {
        let n = v[key].as_u64().unwrap_or_else(|| panic!("{key} は u64"));
        assert_eq!(n, 0, "{key} は空状態で 0");
    }

    let lines = v["lines"].as_object().expect("lines はオブジェクト");
    assert_eq!(lines.len(), 11, "診断行の本数");
    for (name, present) in lines {
        let b = present
            .as_bool()
            .unwrap_or_else(|| panic!("lines.{name} は bool"));
        if cfg!(not(feature = "cuda")) {
            assert!(!b, "lines.{name} は cuda 無しでは false");
        }
    }

    let text = v.to_string();
    assert!(!text.contains("NaN"), "JSON に NaN を出さない");
    assert!(!text.contains("Infinity"), "JSON に Infinity を出さない");
}

/// u64 の境界 (0 と u64::MAX) が JSON で丸め・指数表記にならず往復する。
/// レポートの巨大カウンタが f64 経由で壊れないことの契約。
#[test]
fn json_u64_boundaries_round_trip_exactly() {
    for n in [0u64, 1, u64::MAX] {
        let text = json!({ "hits": n }).to_string();
        assert!(
            !text.contains('e') && !text.contains('E'),
            "u64 を指数表記にしない: {text}"
        );
        let back: Value = serde_json::from_str(&text).expect("往復できる");
        assert_eq!(back["hits"].as_u64(), Some(n), "u64 の往復で値が変わる");
    }

    // 非有限の float は JSON 数値として表現できない (表現可能なら null に落とす)。
    assert!(serde_json::Number::from_f64(f64::NAN).is_none());
    assert!(serde_json::Number::from_f64(f64::INFINITY).is_none());
    assert!(serde_json::Number::from_f64(f64::NEG_INFINITY).is_none());
}

// ---------------------------------------------------------------------------
// 情報漏れ
// ---------------------------------------------------------------------------

/// 診断行と JSON 投影にホストのパス・URL・メールらしき文字列を載せない。
#[test]
fn report_has_no_host_or_path_leaks() {
    let _g = serial();

    let mut surfaces: Vec<String> = diagnostic_lines()
        .into_iter()
        .filter_map(|(_, l)| l)
        .collect();
    surfaces.push(json_projection().to_string());

    for s in surfaces {
        let leaks = leak_markers(&s);
        assert!(leaks.is_empty(), "ホスト情報の漏れ {leaks:?}: {s}");
        assert!(!s.contains('@'), "メール/ユーザ表記を載せない: {s}");
    }
}
