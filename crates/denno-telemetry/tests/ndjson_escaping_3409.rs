//! task 3409: NDJSON の文字列エスケープ (引用符 / バックスラッシュ / 改行 /
//! NUL / 制御文字 / CJK / 絵文字) の往復と、JSON 文字列としての妥当性を固定する。
//!
//! 検証すること:
//!
//! 1. **全文字列フィールドの往復**: [`Frame::ServerInfo`] の `model` /
//!    `model_id` / `quant` に厄介な文字列を入れ、`frame_to_ndjson` →
//!    `parse_frame_line` で 1 文字も変わらず戻る。
//! 2. **1 行 1 フレームの不変条件**: 文字列に生の改行・NUL・制御文字が入っても
//!    出力行に生の制御バイト (< 0x20) は現れず、行数はフレーム数と一致する。
//!    ストリーム (`write_frames_ndjson` → `read_frames_ndjson`) でも同じ。
//! 3. **手書きエスケープの受理**: `\u00e9` / `\uD83D\uDE00` (サロゲートペア) /
//!    `\u0000` / `\/` / `\b` / `\f` / 大文字 16 進を正しく復号する。
//! 4. **不正入力の拒否**: 孤立サロゲート、不正エスケープ、生の制御バイト、
//!    未終端文字列、不正 UTF-8 を panic せず `Err` にする。
//! 5. **DNTL (バイナリ) との一致**: 同じ文字列が `encode`/`decode` でも往復し、
//!    長さプレフィクスがバイト長 (UTF-8) であることを固定する。

use denno_telemetry::{
    frame_to_ndjson, parse_frame_line, read_frames_ndjson, write_frames_ndjson, Frame,
};
use std::io::Cursor;

/// エスケープが絡む文字列の一覧。
fn tricky_strings() -> Vec<String> {
    vec![
        String::new(),
        "plain ascii".to_string(),
        "quote \" inside".to_string(),
        "backslash \\ inside".to_string(),
        "backslash-then-quote \\\" inside".to_string(),
        "trailing backslash \\".to_string(),
        "double backslash \\\\ inside".to_string(),
        "newline \n carriage \r tab \t end".to_string(),
        "crlf \r\n end".to_string(),
        "nul \u{0} inside".to_string(),
        "all c0: \u{1}\u{2}\u{7}\u{8}\u{b}\u{c}\u{1f}".to_string(),
        "del \u{7f} inside".to_string(),
        "slash / and solidus \u{2f}".to_string(),
        "cjk 日本語のモデル 名前".to_string(),
        "hangul 한글과 漢字".to_string(),
        "emoji 😀🚀🧪 end".to_string(),
        "zwj family 👨‍👩‍👧‍👦".to_string(),
        "combining e\u{301} and a\u{308}".to_string(),
        "line sep \u{2028} para sep \u{2029}".to_string(),
        "bom \u{feff} start".to_string(),
        "max scalar \u{10ffff}".to_string(),
        // JSON のエスケープ表記に見えるが、実体はただの文字列。
        "literal \\u0041 and \\n text".to_string(),
        "json-ish {\"k\":\"v\"} [1,2]".to_string(),
    ]
}

fn server_info(model: &str, model_id: &str, quant: &str) -> Frame {
    Frame::ServerInfo {
        model: model.to_string(),
        model_id: model_id.to_string(),
        quant: quant.to_string(),
        slots: 4,
        context: 32768,
        layers: 48,
    }
}

/// 生の制御バイト (< 0x20) を含むか。JSON 文字列内にあってはならない。
fn has_raw_control_byte(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20)
}

#[test]
fn ndjson_roundtrip_all_string_fields() {
    for s in tricky_strings() {
        // 3 フィールドを別々の文字列にして、フィールド間の混線も見る。
        let f = server_info(&s, &format!("id-{s}"), &s);
        let line = frame_to_ndjson(&f);
        assert!(
            !has_raw_control_byte(&line),
            "raw control byte leaked into NDJSON line for {s:?}: {line:?}"
        );
        assert!(
            !line.contains('\n'),
            "line must be a single line for {s:?}: {line:?}"
        );
        let back = parse_frame_line(&line)
            .unwrap_or_else(|e| panic!("parse failed for {s:?}: {e} (line={line:?})"));
        assert_eq!(back, f, "roundtrip mismatch for {s:?}");
    }
}

#[test]
fn ndjson_stream_roundtrip_keeps_line_count() {
    let frames: Vec<Frame> = tricky_strings()
        .into_iter()
        .map(|s| server_info(&s, &s, &s))
        .collect();
    let mut out = Vec::new();
    let n = write_frames_ndjson(&mut out, &frames).unwrap();
    assert_eq!(n, frames.len());

    let text = String::from_utf8(out.clone()).expect("NDJSON must be valid UTF-8");
    assert_eq!(
        text.matches('\n').count(),
        frames.len(),
        "each frame must occupy exactly one line"
    );
    assert!(
        text.split('\n').all(|line| !has_raw_control_byte(line)),
        "raw control byte leaked into a line"
    );

    let (got, errs) = read_frames_ndjson(Cursor::new(out));
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(got, frames);
}

#[test]
fn ndjson_escapes_are_specific_and_minimal() {
    let s = "q\" b\\ n\n r\r t\t z\u{0} c\u{1f}";
    let line = frame_to_ndjson(&server_info(s, "", ""));
    assert!(
        line.contains(r#"q\" b\\ n\n r\r t\t z\u0000 c\u001f"#),
        "{line}"
    );
    // 空文字列は `""` になり、null や欠落にならない。
    assert!(line.contains(r#""model_id":"""#), "{line}");
    // 出力行は ASCII 制御バイトを含まない。
    assert!(!has_raw_control_byte(&line));
}

#[test]
fn ndjson_parses_handwritten_escapes() {
    let line = concat!(
        r#"{"kind":"server_info","model":"caf\u00e9 \uD83D\uDE00 \u0000 \/ \b \f \u001F"#,
        r#"","model_id":"\u65e5\u672c\u8a9e","quant":"q4_k_m","slots":1,"context":2,"layers":3}"#
    );
    let f = parse_frame_line(line).expect("handwritten escapes must parse");
    match f {
        Frame::ServerInfo {
            model,
            model_id,
            quant,
            slots,
            context,
            layers,
        } => {
            assert_eq!(model, "café 😀 \u{0} / \u{8} \u{c} \u{1f}");
            assert_eq!(model_id, "日本語");
            assert_eq!(quant, "q4_k_m");
            assert_eq!((slots, context, layers), (1, 2, 3));
        }
        other => panic!("unexpected frame: {other:?}"),
    }
}

#[test]
fn ndjson_rejects_malformed_strings() {
    let bad = [
        // 孤立した上位サロゲート
        r#"{"kind":"server_info","model":"\uD800","model_id":"","quant":"q","slots":1,"context":2,"layers":3}"#,
        // 孤立した下位サロゲート
        r#"{"kind":"server_info","model":"\uDC00","model_id":"","quant":"q","slots":1,"context":2,"layers":3}"#,
        // 不正な低サロゲート
        r#"{"kind":"server_info","model":"\uD800\u0041","model_id":"","quant":"q","slots":1,"context":2,"layers":3}"#,
        // 未知のエスケープ
        r#"{"kind":"server_info","model":"\x41","model_id":"","quant":"q","slots":1,"context":2,"layers":3}"#,
        // 16 進でない \u
        r#"{"kind":"server_info","model":"\uZZZZ","model_id":"","quant":"q","slots":1,"context":2,"layers":3}"#,
        // 生の制御バイト
        "{\"kind\":\"server_info\",\"model\":\"a\u{1}b\",\"model_id\":\"\",\"quant\":\"q\",\"slots\":1,\"context\":2,\"layers\":3}",
        // 未終端
        r#"{"kind":"server_info","model":"unterminated"#,
        // 末尾の余分なバイト
        r#"{"kind":"server_info","model":"a","model_id":"","quant":"q","slots":1,"context":2,"layers":3} x"#,
    ];
    for line in bad {
        assert!(parse_frame_line(line).is_err(), "must reject: {line:?}");
    }
}

#[test]
fn ndjson_stream_rejects_invalid_utf8_without_losing_frames() {
    let mut bytes = Vec::new();
    write_frames_ndjson(&mut bytes, &[server_info("ok", "", "q")]).unwrap();
    // 生の 0xFF (UTF-8 として不正) を 1 行挟む。
    bytes.extend_from_slice(b"\xff\xfe\n");
    write_frames_ndjson(&mut bytes, &[server_info("after", "", "q")]).unwrap();

    let (frames, errs) = read_frames_ndjson(Cursor::new(bytes));
    assert_eq!(frames.len(), 2, "valid frames must survive: {frames:?}");
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].line, 2);
    assert!(errs[0].message.contains("invalid utf-8"), "{:?}", errs[0]);
    assert_eq!(frames[0], server_info("ok", "", "q"));
    assert_eq!(frames[1], server_info("after", "", "q"));
}

#[test]
fn ndjson_roundtrip_character_sweep() {
    // 1/2/3/4 バイト UTF-8 の境界と、制御文字の全域を 1 文字ずつ往復する。
    let mut ranges: Vec<u32> = (0x00..=0x7f).collect();
    ranges.extend(0x80..=0x7ff);
    ranges.extend([0x07ff, 0x0800, 0x0fff, 0x2028, 0x2029, 0xd7ff, 0xe000]);
    ranges.extend(0xfffd..=0xffff);
    ranges.extend([0x10000, 0x1f600, 0x1f9ea, 0x10ffff]);
    for cp in ranges {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let s: String = c.to_string();
        let f = server_info(&s, &s, &s);
        let line = frame_to_ndjson(&f);
        assert!(!has_raw_control_byte(&line), "raw control for U+{cp:04X}");
        let back =
            parse_frame_line(&line).unwrap_or_else(|e| panic!("parse failed for U+{cp:04X}: {e}"));
        assert_eq!(back, f, "roundtrip mismatch for U+{cp:04X}");
    }
}

#[test]
fn ndjson_u64_precision_is_exact() {
    // f64 を経由すると 2^53+1 が丸まる。NDJSON は原文の 10 進をそのまま読む。
    for ns in [0, 1, (1u64 << 53) + 1, u64::MAX - 1, u64::MAX] {
        let f = Frame::Prefill {
            session: 7,
            prompt_tokens: 2,
            ns,
            tokens: vec![1, 2, 3],
        };
        let line = frame_to_ndjson(&f);
        assert!(line.contains(&format!("\"ns\":{ns}")), "{line}");
        assert_eq!(parse_frame_line(&line).unwrap(), f);
    }
    // 指数表記は u64 フィールドとして拒否する (丸めた値を黙って受け取らない)。
    let exp = r#"{"kind":"prefill","session":1,"prompt_tokens":1,"ns":1e3,"tokens":[]}"#;
    assert!(parse_frame_line(exp).is_err());
    // f64 で正確に表せない整数も、原文どおりに読めば一致する。
    let big = r#"{"kind":"step","width":1,"ns":9007199254740993}"#;
    assert_eq!(
        parse_frame_line(big).unwrap(),
        Frame::Step {
            width: 1,
            ns: 9007199254740993
        }
    );
}

#[test]
fn dntl_binary_roundtrip_tricky_strings() {
    for s in tricky_strings() {
        let f = server_info(&s, &s, &s);
        let bytes = f.encode();
        let (back, used) = Frame::decode_prefix(&bytes).expect("decode");
        assert_eq!(used, bytes.len());
        assert_eq!(back, f, "DNTL roundtrip mismatch for {s:?}");
        // 長さプレフィクスはバイト長 (UTF-8) で、文字数ではない。
        let first_len = bytes[6] as usize; // 先頭文字列は 1 バイト varint 長
        assert_eq!(first_len, s.len(), "byte length prefix for {s:?}");
    }
}
