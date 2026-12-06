//! task 4464: `denno-telemetry` の `env_parse` / ローリング統計 / NDJSON 直列化の
//! 境界を監査し、契約を固定する。
//!
//! 監査で見つけた実不具合 (このファイルのテストで固定する):
//!
//! 1. `env_parse` の doc は「前後の **ASCII** 空白を無視する」と定めているのに、
//!    実装は `str::trim` (= Unicode 空白も落とす) を使っていた。NBSP (U+00A0) /
//!    全角空白 (U+3000) / LINE SEPARATOR (U+2028) で包んだ `"1"` が `true` に
//!    なっていた。ASCII 空白だけを落とすよう修正した
//!    (`ascii_whitespace_only` で固定)。
//! 2. 数値も同じ規則 (`" 8 "` は読むが `"\u{00A0}8"` は既定)。
//!
//! 契約 (このファイルが固定する範囲):
//!
//! - `parse_bool`: on = `1`/`true`/`yes`/`on`、off = `0`/`false`/`no`/`off`。
//!   ASCII 大文字小文字は無視、前後の ASCII 空白は無視、空は未設定 (`None`)、
//!   それ以外は `None`。非 ASCII の綴り (全角・アラビア数字) も `None`。
//! - 数値: 読めない値 (負号・小数・桁あふれ・単位付き・非 ASCII 空白) は既定。
//!   f32/f64 は NaN / ±Inf を既定に落とす。アンダーフロー (`1e-400`) は 0。
//! - `RollingLayerStats`: 空の窓は 0、1 サンプル / 同値 / 負値 / f32 極値でも
//!   panic せず、NaN / ±Inf は捨てて拒否回数に数える。窓は固定長。
//! - NDJSON: ラベル文字列 (モデル名など) に引用符・バックスラッシュ・改行・
//!   CR・タブ・NUL・C0 制御・DEL・非 ASCII が入っても 1 行を壊さず、
//!   `parse_frame_line` で元のフレームに戻る。
//!
//! すべて純関数のみ (プロセスグローバルなハブ / env / メトリクスに触れない)。
//! CPU-only・外部依存なし・決定的。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_telemetry::env_parse::{
    bool_or, parse_bool, parse_f32, parse_f64, parse_num_opt, parse_u64, parse_usize,
    FALSE_SPELLINGS, TRUE_SPELLINGS,
};
use denno_telemetry::{
    f16_bits_to_f32, frame_to_ndjson, parse_frame_line, topk_softmax, Frame, LayerWindowStats,
    RollingLayerStats,
};

// ---------------------------------------------------------------------------
// env_parse: 真偽値の全真理値表
// ---------------------------------------------------------------------------

/// 綴りの大文字小文字を混ぜた表記を列挙する (ASCII のみ)。
fn case_variants(word: &str) -> Vec<String> {
    let upper = word.to_ascii_uppercase();
    let mut title = word.to_string();
    if let Some(first) = title.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    let mut alternating = String::new();
    for (i, c) in word.chars().enumerate() {
        if i % 2 == 0 {
            alternating.push(c.to_ascii_uppercase());
        } else {
            alternating.push(c);
        }
    }
    vec![
        word.to_string(),
        upper.clone(),
        title,
        alternating,
        format!(" {word} "),
        format!("\t{word}\r\n"),
        format!("{upper} "),
    ]
}

#[test]
fn env_parse_bool_truth_table_is_exhaustive() {
    assert_eq!(TRUE_SPELLINGS, &["1", "true", "yes", "on"]);
    assert_eq!(FALSE_SPELLINGS, &["0", "false", "no", "off"]);

    for word in TRUE_SPELLINGS {
        for v in case_variants(word) {
            assert_eq!(parse_bool(Some(&v)), Some(true), "on: {v:?}");
            assert!(bool_or(Some(&v), false), "on (default false): {v:?}");
        }
    }
    for word in FALSE_SPELLINGS {
        for v in case_variants(word) {
            assert_eq!(parse_bool(Some(&v)), Some(false), "off: {v:?}");
            assert!(!bool_or(Some(&v), true), "off (default true): {v:?}");
        }
    }

    // 空 / 空白のみ / 未設定は None (呼び出し側の既定へ)。
    for v in [
        None,
        Some(""),
        Some(" "),
        Some("\t"),
        Some("\n"),
        Some("\r"),
        Some(" \t\r\n\u{0b}\u{0c} "),
    ] {
        assert_eq!(parse_bool(v), None, "empty: {v:?}");
        assert!(bool_or(v, true));
        assert!(!bool_or(v, false));
    }

    // 未知の綴り。数値に見えるもの・接頭辞・接尾辞・全角・非 ASCII 数字は None。
    for v in [
        "2",
        "00",
        "01",
        "10",
        "-1",
        "+1",
        "+0",
        "1k",
        "1.0",
        "0x1",
        "0b1",
        "true1",
        "1true",
        "yesplease",
        "yess",
        "y",
        "n",
        "t",
        "f",
        "o n",
        "truth",
        "falsey",
        "null",
        "None",
        "nan",
        "なにか",
        "はい",
        "いいえ",
        "ＴＲＵＥ",
        "ｔｒｕｅ",
        "ＯＮ",
        "ＯＦＦ",
        "１",
        "０",
        "١",
        "١٢",
        "true\u{200b}",
        "true\u{200d}",
        "1\u{0}",
        "true\u{0}",
        "\u{feff}1",
        "1\u{feff}",
    ] {
        assert_eq!(parse_bool(Some(v)), None, "unknown: {v:?}");
    }

    // 長大な値でも panic しない。4096 バイトの "1" は綴りが違うので None、
    // 4095 バイトの空白 + "1" は trim 後に "1" なので true。
    for (v, want) in [
        ("1".repeat(4096), None),
        ("x".repeat(4096), None),
        (format!("{}1", " ".repeat(4095)), Some(true)),
    ] {
        let got =
            catch_unwind(AssertUnwindSafe(|| parse_bool(Some(&v)))).expect("parse_bool panicked");
        assert_eq!(got, want, "long value ({} B)", v.len());
    }
}

#[test]
fn env_parse_bool_trims_ascii_whitespace_only() {
    // ASCII 空白 (space / tab / LF / CR / VT / FF) は前後とも落とす。
    for ws in [
        " ",
        "\t",
        "\n",
        "\r",
        "\u{0b}",
        "\u{0c}",
        " \t\n\r\u{0b}\u{0c}",
    ] {
        let on = format!("{ws}1{ws}");
        let off = format!("{ws}OFF{ws}");
        assert_eq!(parse_bool(Some(&on)), Some(true), "{on:?}");
        assert_eq!(parse_bool(Some(&off)), Some(false), "{off:?}");
    }

    // 非 ASCII 空白は「ASCII 空白」ではないので落とさない (doc の規則どおり)。
    // ここは修正前は true になっていた実バグの回帰テスト。
    for ws in [
        "\u{00a0}", "\u{3000}", "\u{2028}", "\u{2029}", "\u{2003}", "\u{1680}",
    ] {
        let on = format!("{ws}1{ws}");
        let on_true = format!("{ws}true{ws}");
        assert_eq!(parse_bool(Some(&on)), None, "non-ASCII ws: {on:?}");
        assert_eq!(
            parse_bool(Some(&on_true)),
            None,
            "non-ASCII ws: {on_true:?}"
        );
        assert!(bool_or(Some(&on), true), "falls back to default: {on:?}");
    }

    // ゼロ幅文字は空白ではない (修正前後で同じ)。
    for ws in ["\u{200b}", "\u{200c}", "\u{200d}", "\u{feff}"] {
        let on = format!("{ws}1");
        assert_eq!(parse_bool(Some(&on)), None, "zero width: {on:?}");
    }
}

// ---------------------------------------------------------------------------
// env_parse: 数値の境界 (桁あふれ / アンダーフロー / 非 ASCII 空白)
// ---------------------------------------------------------------------------

#[test]
fn env_parse_integer_bounds_and_overflow() {
    // u64 の上限は読める。+1 は桁あふれで既定。
    assert_eq!(parse_u64("T", Some("18446744073709551615"), 7), u64::MAX);
    assert_eq!(parse_u64("T", Some(" 18446744073709551615 "), 7), u64::MAX);
    assert_eq!(parse_u64("T", Some("18446744073709551616"), 7), 7);
    assert_eq!(
        parse_u64("T", Some("99999999999999999999999999999999"), 7),
        7
    );

    // usize は 64-bit 環境では u64 と同じ上限。ビット幅に依らず
    // 「usize::MAX は読み、その +1 は既定」を文字列で確かめる。
    let max = usize::MAX.to_string();
    let over = format!("{}0", max); // 10 進で MAX*10+0 > MAX
    assert_eq!(parse_usize("T", Some(&max), 7), usize::MAX);
    assert_eq!(parse_usize("T", Some(&over), 7), 7);

    // 符号・小数・指数・単位・末尾ゴミは既定。先頭の + だけは読む。
    for v in [
        "-1", "-0", "1.0", "1e3", "1E3", "8k", "8 MiB", "8x", "0x10", "0b1", "1_000", "--1", "++1",
        "+-1", " 8 8 ",
    ] {
        assert_eq!(parse_usize("T", Some(v), 7), 7, "usize {v:?}");
        assert_eq!(parse_u64("T", Some(v), 7), 7, "u64 {v:?}");
    }
    assert_eq!(parse_usize("T", Some("+8"), 7), 8);
    assert_eq!(parse_u64("T", Some("+0"), 7), 0);

    // 空・未設定・空白のみは既定。
    for v in [None, Some(""), Some("   "), Some("\t\n")] {
        assert_eq!(parse_usize("T", v, 7), 7, "{v:?}");
        assert_eq!(parse_u64("T", v, 7), 7, "{v:?}");
    }

    // 非 ASCII 空白で包んだ数値は「ASCII 空白ではない」ので既定 (修正前は
    // Unicode trim で 8 になっていた)。
    for ws in ["\u{00a0}", "\u{3000}", "\u{2028}"] {
        let v = format!("{ws}8{ws}");
        assert_eq!(parse_usize("T", Some(&v), 7), 7, "non-ASCII ws {v:?}");
        assert_eq!(parse_u64("T", Some(&v), 7), 7, "non-ASCII ws {v:?}");
    }
}

#[test]
fn env_parse_float_bounds_nan_and_underflow() {
    // f32 の最大有限値は読める。その上は Inf になり既定へ落ちる。
    let f32_max = f32::MAX.to_string();
    assert_eq!(parse_f32("T", Some(&f32_max), 1.0), f32::MAX);
    assert_eq!(parse_f32("T", Some("3.5e38"), 1.0), 1.0); // > MAX
    assert_eq!(parse_f32("T", Some("1e39"), 1.0), 1.0);
    assert_eq!(parse_f32("T", Some("-1e39"), 1.0), 1.0);

    // アンダーフローは 0 (読めた値)。符号は保存される。
    assert_eq!(parse_f32("T", Some("1e-50"), 1.0), 0.0);
    assert_eq!(parse_f32("T", Some("-1e-50"), 1.0), 0.0);
    assert!(parse_f32("T", Some("-1e-50"), 1.0).is_sign_negative());
    // 最小非正規は読める。
    assert!(parse_f32("T", Some("1e-45"), 1.0) > 0.0);

    // f64 の最大有限値 / 桁あふれ / 最小非正規。
    let f64_max = f64::MAX.to_string();
    assert_eq!(parse_f64("T", Some(&f64_max), 2.0), f64::MAX);
    assert_eq!(parse_f64("T", Some("1e309"), 2.0), 2.0);
    assert_eq!(parse_f64("T", Some("-1e309"), 2.0), 2.0);
    assert_eq!(parse_f64("T", Some("1e-400"), 2.0), 0.0);
    assert!(parse_f64("T", Some("5e-324"), 2.0) > 0.0);
    assert!(parse_f64("T", Some("5e-324"), 2.0).is_subnormal());

    // NaN / ±Inf / infinity は既定 (f32 / f64 とも)。
    for v in [
        "NaN",
        "nan",
        "NAN",
        "inf",
        "INF",
        "Inf",
        "+inf",
        "-inf",
        "infinity",
        "Infinity",
        "-Infinity",
    ] {
        assert_eq!(parse_f32("T", Some(v), 1.5), 1.5, "f32 {v:?}");
        assert_eq!(parse_f64("T", Some(v), 2.5), 2.5, "f64 {v:?}");
    }

    // 前後の ASCII 空白は落とし、非 ASCII 空白は落とさない。
    assert_eq!(parse_f64("T", Some(" \t-0.25\r\n"), 2.0), -0.25);
    for ws in ["\u{00a0}", "\u{3000}"] {
        let v = format!("{ws}0.5{ws}");
        assert_eq!(parse_f64("T", Some(&v), 2.0), 2.0, "non-ASCII ws {v:?}");
    }

    // 単位・末尾ゴミ・カンマ小数点は既定。
    for v in ["1.5k", "1,5", "0.5x", " 0.5 0.5 ", "0x1p3"] {
        assert_eq!(parse_f64("T", Some(v), 2.0), 2.0, "{v:?}");
    }

    // parse_num_opt は「既定が呼び出し側」版。不正は None、正常は Some。
    assert_eq!(parse_num_opt::<f64>("T", Some("0.5")), Some(0.5));
    // parse_num_opt は型のパースだけを行う (NaN の除去は parse_f64 の責務)。
    assert!(matches!(
        parse_num_opt::<f64>("T", Some("NaN")),
        Some(v) if v.is_nan()
    ));
    assert_eq!(parse_num_opt::<u64>("T", Some("-1")), None);
    assert_eq!(parse_num_opt::<u64>("T", None), None);
    assert_eq!(parse_num_opt::<u64>("T", Some(" 42 ")), Some(42));
}

// ---------------------------------------------------------------------------
// RollingLayerStats: 0 / 1 / 同値 / 負値 / 極値 / 非有限
// ---------------------------------------------------------------------------

#[test]
fn rolling_stats_zero_one_identical_and_negative() {
    let mut s = RollingLayerStats::new(3, 4);
    for layer in 0..3u16 {
        assert_eq!(
            s.stats(layer),
            Some(LayerWindowStats::default()),
            "layer {layer}"
        );
    }
    assert_eq!(s.stats(3), None);
    assert_eq!(s.rejected(3), None);
    assert_eq!(s.total_samples(), 0);

    // 1 サンプル。
    assert!(s.push(0, -7.5));
    assert_eq!(
        s.stats(0).unwrap(),
        LayerWindowStats {
            count: 1,
            min: -7.5,
            max: -7.5,
            mean: -7.5
        }
    );

    // 全同値 (負値) は窓が埋まっても一定。
    for _ in 0..10 {
        assert!(s.push(1, -3.25));
    }
    assert_eq!(
        s.stats(1).unwrap(),
        LayerWindowStats {
            count: 4,
            min: -3.25,
            max: -3.25,
            mean: -3.25
        }
    );

    // 窓長 0 は 1 に切り上げ。
    let mut w1 = RollingLayerStats::new(1, 0);
    assert_eq!(w1.window(), 1);
    assert!(w1.push(0, 1.0));
    assert!(w1.push(0, 2.0));
    assert_eq!(
        w1.stats(0).unwrap(),
        LayerWindowStats {
            count: 1,
            min: 2.0,
            max: 2.0,
            mean: 2.0
        }
    );

    // 空スライスは 0 個。受け付けた個数だけ数える。
    let mut sl = RollingLayerStats::new(1, 4);
    assert_eq!(sl.push_slice(0, &[]), 0);
    assert_eq!(sl.push_slice(0, &[1.0, -2.0, 3.0]), 3);
    assert_eq!(sl.stats(0).unwrap().count, 3);
    assert_eq!(sl.stats(0).unwrap().min, -2.0);
    assert_eq!(sl.stats(0).unwrap().max, 3.0);
}

#[test]
fn rolling_stats_extremes_do_not_overflow_or_panic() {
    // f32::MAX を複数積んでも mean は f64 合計で有限に収まる。
    let mut s = RollingLayerStats::new(1, 8);
    for _ in 0..8 {
        assert!(s.push(0, f32::MAX));
    }
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 8);
    assert_eq!(st.min, f32::MAX);
    assert_eq!(st.max, f32::MAX);
    assert_eq!(st.mean, f32::MAX);

    // MAX と MIN を混ぜると mean は 0 (f32 の加算では Inf になる組み合わせ)。
    let mut mix = RollingLayerStats::new(1, 2);
    assert!(mix.push(0, f32::MAX));
    assert!(mix.push(0, f32::MIN));
    let st = mix.stats(0).unwrap();
    assert_eq!(st.min, f32::MIN);
    assert_eq!(st.max, f32::MAX);
    assert!(st.mean.is_finite(), "mean={}", st.mean);
    assert_eq!(st.mean, 0.0);

    // 非正規数もそのまま保持 (0 に潰さない)。
    let sub = f32::from_bits(1);
    let mut sub_s = RollingLayerStats::new(1, 2);
    assert!(sub_s.push(0, sub));
    assert!(sub_s.push(0, sub));
    let st = sub_s.stats(0).unwrap();
    assert_eq!(st.min.to_bits(), sub.to_bits());
    assert_eq!(st.max.to_bits(), sub.to_bits());
    assert_eq!(st.mean.to_bits(), sub.to_bits());

    // 非有限は記録せず、拒否回数だけ増える。窓の中身は変わらない。
    let mut bad = RollingLayerStats::new(1, 3);
    assert!(bad.push(0, 1.0));
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -f32::NAN] {
        assert!(!bad.push(0, v), "{v} は棄却");
    }
    assert_eq!(bad.rejected(0), Some(4));
    assert_eq!(bad.stats(0).unwrap().count, 1);
    assert_eq!(bad.stats(0).unwrap().mean, 1.0);

    // u64 相当の大量 push でも count は窓長で頭打ち、panic / overflow しない。
    let mut big = RollingLayerStats::new(1, 16);
    for i in 0..200_000u32 {
        assert!(big.push(0, i as f32));
    }
    let st = big.stats(0).unwrap();
    assert_eq!(st.count, 16);
    assert_eq!(st.min, (200_000u32 - 16) as f32);
    assert_eq!(st.max, 199_999.0);
    assert_eq!(big.total_samples(), 16);
    assert_eq!(big.rejected_total(), 0);

    // 範囲外 layer は状態を変えない。
    assert!(!big.push(u16::MAX, 1.0));
    assert_eq!(big.total_samples(), 16);
}

#[test]
fn rolling_stats_reset_and_rejection_edges() {
    let mut s = RollingLayerStats::new(2, 4);
    assert!(s.push(0, 1.0));
    assert!(!s.push(0, f32::NAN));
    assert!(s.push(1, 2.0));
    assert_eq!(s.rejected_total(), 1);

    assert!(s.reset_layer(0));
    assert_eq!(s.stats(0).unwrap(), LayerWindowStats::default());
    assert_eq!(s.rejected(0), Some(0));
    assert_eq!(s.stats(1).unwrap().count, 1);

    // リセット後の再 push はリングの先頭から。
    assert!(s.push(0, 5.0));
    assert_eq!(
        s.stats(0).unwrap(),
        LayerWindowStats {
            count: 1,
            min: 5.0,
            max: 5.0,
            mean: 5.0
        }
    );

    s.reset();
    assert_eq!(s.total_samples(), 0);
    assert_eq!(s.rejected_total(), 0);
    assert!(!s.reset_layer(2));
}

// ---------------------------------------------------------------------------
// NDJSON: 敵対的なラベル文字列のエスケープと往復
// ---------------------------------------------------------------------------

/// 1 行の NDJSON に生で出てはいけない制御文字 (C0 と LF/CR/TAB)。
/// DEL (U+007F) は JSON では合法な生文字なので許す。
fn assert_no_raw_controls(line: &str) {
    for c in line.chars() {
        assert!(
            !c.is_control() || c == '\u{7f}',
            "生の制御文字 {:?} (U+{:04X}) が NDJSON 行に出ている: {line:?}",
            c,
            c as u32
        );
    }
}

#[test]
fn ndjson_escapes_adversarial_model_strings_and_roundtrips() {
    let adversarial = [
        String::new(),
        "plain".to_string(),
        "a\"b".to_string(),
        "a\\b".to_string(),
        "a\\\"b".to_string(),
        "line1\nline2".to_string(),
        "cr\rlf\n".to_string(),
        "tab\there".to_string(),
        "\u{0}\u{1}\u{1f}\u{7f}".to_string(),
        "back\\slash\"quote\nnewline".to_string(),
        "日本語のモデル名".to_string(),
        "emoji 😀🚀".to_string(),
        "sep\u{2028}para\u{2029}end".to_string(),
        "zwsp\u{200b}zwj\u{200d}bom\u{feff}".to_string(),
        "\u{0}start".to_string(),
        "end\u{0}".to_string(),
        "\"".repeat(64),
        "\\".repeat(64),
    ];

    for model in adversarial {
        let frame = Frame::ServerInfo {
            model: model.clone(),
            model_id: format!("{model}/id"),
            quant: format!("q\"{model}"),
            slots: u32::MAX,
            context: 0,
            layers: 65_535,
        };
        let line = frame_to_ndjson(&frame);
        assert!(!line.contains('\n'), "NDJSON 行が複数行になった: {line:?}");
        assert_no_raw_controls(&line);

        // JSON のエスケープ: 引用符・バックスラッシュ・改行・CR・タブは
        // 必ずバックスラッシュ付きで出る。
        if model.contains('"') {
            assert!(
                line.contains("\\\""),
                "引用符がエスケープされていない: {line:?}"
            );
        }
        if model.contains('\\') {
            assert!(
                line.contains("\\\\"),
                "バックスラッシュがエスケープされていない: {line:?}"
            );
        }
        if model.contains('\n') {
            assert!(
                line.contains("\\n"),
                "改行がエスケープされていない: {line:?}"
            );
        }
        if model.contains('\r') {
            assert!(
                line.contains("\\r"),
                "CR がエスケープされていない: {line:?}"
            );
        }
        if model.contains('\t') {
            assert!(
                line.contains("\\t"),
                "タブがエスケープされていない: {line:?}"
            );
        }
        if model.contains('\u{0}') {
            assert!(
                line.contains("\\u0000"),
                "NUL が \\u0000 になっていない: {line:?}"
            );
        }
        if model.contains('\u{1f}') {
            assert!(
                line.contains("\\u001f"),
                "C0 制御が \\u001f になっていない: {line:?}"
            );
        }

        // 読み戻すと元のフレームと完全一致する。
        let back =
            parse_frame_line(&line).unwrap_or_else(|e| panic!("parse failed: {e}: {line:?}"));
        assert_eq!(back, frame, "roundtrip 不一致: {line:?}");
    }
}

#[test]
fn ndjson_control_bytes_never_break_the_line() {
    // C0 全部 (0x00..=0x1f) と DEL を 1 文字ずつ入れて、行が 1 本のまま
    // 往復することを確かめる。
    for b in 0u32..0x20 {
        let c = char::from_u32(b).unwrap();
        let model = format!("x{c}y");
        let frame = Frame::ServerInfo {
            model: model.clone(),
            model_id: "id".to_string(),
            quant: "q".to_string(),
            slots: 1,
            context: 1,
            layers: 1,
        };
        let line = frame_to_ndjson(&frame);
        assert_no_raw_controls(&line);
        assert!(!line.contains('\n'));
        assert_eq!(parse_frame_line(&line).unwrap(), frame, "U+{b:04X}");
    }

    // DEL (U+007F) は JSON では合法な生文字。往復だけを固定する。
    let frame = Frame::ServerInfo {
        model: "del\u{7f}here".to_string(),
        model_id: "id".to_string(),
        quant: "q".to_string(),
        slots: 1,
        context: 1,
        layers: 1,
    };
    let line = frame_to_ndjson(&frame);
    assert!(line.contains('\u{7f}'), "DEL は JSON の生文字として出る");
    assert_eq!(parse_frame_line(&line).unwrap(), frame);

    // 壊れた入力 (生の制御文字 / 閉じない文字列) は panic せず Err。
    for bad in [
        "{\"kind\":\"server_info\",\"model\":\"a\u{0}b\"}",
        "{\"kind\":\"server_info\",\"model\":\"unterminated}",
        "{\"kind\":\"server_info\",\"model\":\"a\\qb\"}",
    ] {
        let r = catch_unwind(AssertUnwindSafe(|| parse_frame_line(bad)));
        let r = r.expect("parse_frame_line panicked");
        assert!(r.is_err(), "壊れた行が通った: {bad:?}");
    }
}

// ---------------------------------------------------------------------------
// topk_softmax: 非有限 logits でも確率 / エントロピーが壊れない
// ---------------------------------------------------------------------------

#[test]
fn topk_softmax_nonfinite_logits_stay_finite() {
    let cases: &[(&[f32], usize)] = &[
        (&[], 8),
        (&[42.0], 8),
        (&[1.0, 1.0, 1.0, 1.0], 4),
        (&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0], 8),
        (&[f32::NAN; 4], 8),
        (&[f32::INFINITY; 4], 2),
        (&[f32::NEG_INFINITY; 4], 2),
        (&[f32::MAX, f32::MIN, 0.0, f32::from_bits(1)], 3),
        (&[0.0, -0.0, 1.0], 0),
        (&[1.0, 2.0, 3.0], usize::MAX),
    ];
    for &(logits, k) in cases {
        let tk = catch_unwind(AssertUnwindSafe(|| topk_softmax(logits, k)))
            .unwrap_or_else(|_| panic!("topk_softmax panicked: {logits:?} k={k}"));
        assert!(
            tk.entropy.is_finite() && tk.entropy >= 0.0,
            "entropy={} for {logits:?}",
            tk.entropy
        );
        assert!(tk.entries.len() <= k.min(logits.len()));
        for (id, p) in &tk.entries {
            assert!((*id as usize) < logits.len(), "id={id} out of range");
            assert!(p.is_finite(), "p={p} for {logits:?}");
            assert!((0.0..=1.0).contains(p), "p={p} for {logits:?}");
        }
    }

    // 正常な分布では確率の和が 1、エントロピーが ln(n) 以下。
    let tk = topk_softmax(&[0.0, 0.0, 0.0, 0.0], 4);
    let sum: f32 = tk.entries.iter().map(|&(_, p)| p).sum();
    assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    assert!(
        (tk.entropy - 4f32.ln()).abs() < 1e-5,
        "entropy={}",
        tk.entropy
    );

    // f16 に落としても確率が有限であること (ビューアの棒グラフ前提)。
    for &(_, p) in &tk.entries {
        let back = f16_bits_to_f32(denno_telemetry::f32_to_f16_bits(p));
        assert!(
            back.is_finite() && (0.0..=1.0).contains(&back),
            "f16 p={back}"
        );
    }
}
