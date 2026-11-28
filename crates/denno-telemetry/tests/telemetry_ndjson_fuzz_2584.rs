//! task 2584: NDJSON の空ストリーム・空行・制御文字・Unicode 文字列・
//! 壊れた JSON の拒否に関する CPU-only エッジ/ファズテスト。
//!
//! 検証する不変条件:
//!
//! - 0 バイトのストリーム、改行だけのストリーム、空白だけのストリームは
//!   フレームもエラーも生まない。空行は行番号を進めるがスキップされる。
//! - CRLF と末尾改行なしを受け入れ、垂直タブ (0x0b) だけの行は
//!   空白行ではなく壊れた行として報告する。
//! - 生の C0 制御バイトは文字列内でも外でも拒否し、エスケープ表記は
//!   すべて受理して往復する。直列化した行に生の制御バイト (< 0x20) は
//!   1 個も残らない。
//! - BMP / astral / 結合文字 / RTL 制御 / BOM / 非文字 / 行区切り文字を
//!   含む Unicode 文字列が 1 行のまま往復し、`\uXXXX` とサロゲートペアの
//!   入力表記も同じ文字列に復元される。不正な `\u` 表記は拒否する。
//! - 構文破壊・型違い・範囲外・欠落・未知 kind・深すぎる入れ子・巨大行は
//!   すべて `Err` (panic しない)。
//! - 壊れた行を含むストリームは停止せず、有効なフレームを順序どおり返し、
//!   壊れた行を行番号付きで報告する。
//! - 決定的な擬似乱数で生成した行とバイト列を投げても panic せず、
//!   `Ok` になったフレームは直列化 -> 再 parse で同一に戻る。

use std::io::{BufReader, Cursor};

use denno_telemetry::{frame_to_ndjson, parse_frame_line, read_frames_ndjson, Frame, NdjsonFrames};

fn server_info(model: &str, model_id: &str, quant: &str) -> Frame {
    Frame::ServerInfo {
        model: model.to_string(),
        model_id: model_id.to_string(),
        quant: quant.to_string(),
        slots: 3,
        context: 4096,
        layers: 48,
    }
}

fn model_of(f: &Frame) -> &str {
    match f {
        Frame::ServerInfo { model, .. } => model,
        other => panic!("ServerInfo に戻らなかった: {other:?}"),
    }
}

/// 直列化した 1 行に生の C0 制御バイトが無いこと。
fn assert_no_raw_c0(line: &str) {
    for &b in line.as_bytes() {
        assert!(
            b >= 0x20,
            "生の制御バイト {b:#04x} が行に混入した: {line:?}"
        );
    }
}

/// 1 行の NDJSON として最低限の形を満たすこと。
fn assert_one_json_line(line: &str) {
    assert!(
        line.starts_with('{'),
        "JSON オブジェクトで始まらない: {line:?}"
    );
    assert!(
        line.ends_with('}'),
        "JSON オブジェクトで終わらない: {line:?}"
    );
    assert!(!line.contains('\n'), "生の LF が混入した: {line:?}");
    assert!(!line.contains('\r'), "生の CR が混入した: {line:?}");
    assert_no_raw_c0(line);
    assert!(
        std::str::from_utf8(line.as_bytes()).is_ok(),
        "行が UTF-8 でない"
    );
}

#[test]
fn empty_and_whitespace_only_streams_yield_no_frames_or_errors() {
    // (入力バイト列, 期待する読んだ行数)
    let cases: &[(&[u8], u64)] = &[
        (b"", 0),
        (b"\n", 1),
        (b"\n\n\n", 3),
        (b"   ", 1),
        (b"\r\n", 1),
        (b"\r\n\r\n", 2),
        (b"\t \r\n \t", 2),
        (b"\x0c", 1), // 単独の改ページ (ASCII 空白) は空行扱い
        (b"\x0c\n", 1),
    ];

    for (bytes, want_lines) in cases {
        let (frames, errors) = read_frames_ndjson(BufReader::new(Cursor::new(bytes)));
        assert!(
            frames.is_empty(),
            "空ストリームからフレームが出た: {bytes:?} -> {frames:?}"
        );
        assert!(
            errors.is_empty(),
            "空ストリームがエラーになった: {bytes:?} -> {errors:?}"
        );

        let mut it = NdjsonFrames::new(BufReader::with_capacity(1, Cursor::new(bytes)));
        assert_eq!(
            it.by_ref().count(),
            0,
            "空ストリームで項目が出た: {bytes:?}"
        );
        assert_eq!(it.line_no(), *want_lines, "読んだ行数が違う: {bytes:?}");
    }

    // 0 フレームの書き出しは 0 バイト。
    let mut out = Vec::new();
    assert_eq!(
        denno_telemetry::write_frames_ndjson(&mut out, &[]).expect("write"),
        0
    );
    assert!(out.is_empty(), "空のフレーム列で出力が出た: {out:?}");
}

#[test]
fn blank_lines_crlf_and_missing_trailing_newline_are_handled() {
    let gap = Frame::Gap { lost: 4 };
    let token = Frame::Token {
        session: 2,
        token: 42,
        pos: 9,
    };
    let step = Frame::Step {
        width: 3,
        ns: 1_000_000_007,
    };

    // 行 1: 有効 / 2,3: 空行 / 4: 空白のみ / 5: 有効 / 6: 有効 (末尾改行なし)。
    let text = format!(
        "{}\r\n\r\n\r\n   \r\n{}\n{}",
        frame_to_ndjson(&gap),
        frame_to_ndjson(&token),
        frame_to_ndjson(&step),
    );

    let mut it = NdjsonFrames::new(BufReader::with_capacity(5, Cursor::new(text.as_bytes())));
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    for item in it.by_ref() {
        match item {
            Ok(f) => frames.push(f),
            Err(e) => errors.push(e),
        }
    }
    assert!(errors.is_empty(), "空行/CRLF をエラーにした: {errors:?}");
    assert_eq!(
        frames,
        vec![gap.clone(), token.clone(), step.clone()],
        "有効なフレームが失われた"
    );
    assert_eq!(it.line_no(), 6, "空行を含む行数が違う");

    // 末尾改行の有無でフレーム列が変わらない。
    let with_newline = format!("{}\n", frame_to_ndjson(&step));
    for bytes in [text.as_bytes(), with_newline.as_bytes()] {
        let (frames, errors) = read_frames_ndjson(BufReader::new(Cursor::new(bytes)));
        assert!(errors.is_empty(), "末尾改行の扱いが違う: {errors:?}");
        assert_eq!(
            frames.last(),
            Some(&Frame::Step {
                width: 3,
                ns: 1_000_000_007
            })
        );
    }

    // 垂直タブ (0x0b) だけの行は ASCII 空白ではないので壊れた行になる。
    let vt = format!(
        "{}\n\x0b\n{}\n",
        frame_to_ndjson(&gap),
        frame_to_ndjson(&token)
    );
    let (frames, errors) = read_frames_ndjson(BufReader::new(Cursor::new(vt.as_bytes())));
    assert_eq!(frames, vec![gap, token], "垂直タブ行の前後が失われた");
    assert_eq!(errors.len(), 1, "垂直タブ行の扱いが違う: {errors:?}");
    assert_eq!(errors[0].line, 2, "垂直タブ行の行番号が違う: {errors:?}");
}

#[test]
fn raw_control_bytes_are_rejected_and_escapes_roundtrip() {
    // 全 C0 + DEL + 引用符 + 円記号を含む文字列。
    let mut ctrl = String::new();
    for cp in 0x00u32..=0x1f {
        ctrl.push(char::from_u32(cp).expect("valid C0 code point"));
    }
    let model = format!("{ctrl}\u{7f}\"\\");
    let f = server_info(&model, "id", "q");

    let line = frame_to_ndjson(&f);
    assert_one_json_line(&line);
    assert_eq!(
        parse_frame_line(&line).expect("parse"),
        f,
        "制御文字を含む文字列の往復が壊れた"
    );
    assert_eq!(model_of(&parse_frame_line(&line).expect("parse")), model);

    // 個々のエスケープ表記が出力に現れる (LF/CR/TAB は短縮形)。
    for cp in 0x00u32..=0x1f {
        let expected = match cp {
            0x09 => "\\t".to_string(),
            0x0a => "\\n".to_string(),
            0x0d => "\\r".to_string(),
            _ => format!("\\u{cp:04x}"),
        };
        assert!(
            line.contains(&expected),
            "制御文字 {cp:#04x} が {expected} にエスケープされていない: {line:?}"
        );
    }

    // 文字列中の生の制御バイトは拒否する。
    for raw in ['\u{0000}', '\u{0001}', '\u{001f}', '\u{000b}'] {
        let bad = format!(
            "{{\"kind\":\"server_info\",\"model\":\"a{raw}b\",\"model_id\":\"x\",\"quant\":\"y\",\"slots\":0,\"context\":0,\"layers\":0}}"
        );
        let err = parse_frame_line(&bad).expect_err("生の制御文字を通した");
        assert!(!err.is_empty(), "エラーメッセージが空");
    }

    // 文字列の外側の生の制御バイトも拒否する。
    for bad in ["\u{0001}{}", "{\u{0002}\"kind\":\"gap\",\"lost\":1}"] {
        let text = if bad.contains("kind") {
            bad.to_string()
        } else {
            bad.replace("{}", "{\"kind\":\"gap\",\"lost\":1}")
        };
        assert!(
            parse_frame_line(&text).is_err(),
            "外側の制御バイトを通した: {text:?}"
        );
    }

    // エスケープ表記はすべて受理し、元の文字列に戻る。
    let mut escaped = String::new();
    for cp in 0x00u32..=0x1f {
        escaped.push_str(&format!("\\u{cp:04x}"));
    }
    escaped.push_str("\\u007f\\\"\\\\\\/\\b\\f\\n\\r\\t");
    let mut want: String = (0x00u32..=0x1f)
        .map(|cp| char::from_u32(cp).expect("valid C0"))
        .collect();
    want.push_str("\u{7f}\"\\/\u{0008}\u{000c}\n\r\t");
    let line = format!(
        "{{\"kind\":\"server_info\",\"model\":\"{escaped}\",\"model_id\":\"\",\"quant\":\"\",\"slots\":0,\"context\":0,\"layers\":0}}"
    );
    let parsed = parse_frame_line(&line).expect("escape を含む行の parse");
    assert_eq!(model_of(&parsed), want, "各エスケープの解釈が違う");

    // 不正なエスケープ表記は拒否する。
    for bad in [r#""\q""#, r#""\u12""#, r#""\u12G4""#, r#""\u""#] {
        let text = format!(
            "{{\"kind\":\"server_info\",\"model\":{bad},\"model_id\":\"\",\"quant\":\"\",\"slots\":0,\"context\":0,\"layers\":0}}"
        );
        assert!(
            parse_frame_line(&text).is_err(),
            "不正なエスケープを通した: {text:?}"
        );
    }
}

#[test]
fn unicode_strings_and_escape_forms_roundtrip() {
    let tricky: Vec<String> = vec![
        "日本語ラベル".into(),
        "😀🚀".into(),
        "\u{1F469}\u{200D}\u{1F469}\u{200D}\u{1F467}".into(), // ZWJ 絵文字
        "e\u{301}\u{302}\u{303}".into(),                      // 結合文字
        "\u{202E}abc\u{202C}".into(),                         // RTL override
        "\u{FEFF}".into(),                                    // BOM
        "\u{FFFE}\u{FFFF}".into(),                            // 非文字
        "a\u{2028}b\u{2029}c".into(),                         // 行区切り文字
        "日本語".repeat(512),                                 // 長いマルチバイト列
        String::new(),
    ];

    for s in &tricky {
        for slot in 0..3 {
            let f = match slot {
                0 => server_info(s, "id", "q"),
                1 => server_info("m", s, "q"),
                _ => server_info("m", "id", s),
            };
            let line = frame_to_ndjson(&f);
            assert_one_json_line(&line);
            assert_eq!(
                parse_frame_line(&line).expect("parse"),
                f,
                "Unicode 文字列の往復が壊れた (slot {slot}): {s:?}"
            );
        }
        // 3 フィールド同時でも往復する。
        let f = server_info(s, s, s);
        assert_eq!(parse_frame_line(&frame_to_ndjson(&f)).expect("parse"), f);
    }

    // `\uXXXX` とサロゲートペアの入力表記。
    let cases: &[(&str, &str)] = &[
        (r"\u65e5\u672c\u8a9e", "日本語"),
        (r"\uD83D\uDE00", "😀"),
        (r"a\uD83D\uDE80b", "a🚀b"),
        (r"\u0041\u00e9\u4e2d", "Aé中"),
    ];
    for (escaped, want) in cases {
        let line = format!(
            "{{\"kind\":\"server_info\",\"model\":\"{escaped}\",\"model_id\":\"\",\"quant\":\"\",\"slots\":0,\"context\":0,\"layers\":0}}"
        );
        let parsed = parse_frame_line(&line).expect("escape の parse");
        assert_eq!(
            model_of(&parsed),
            *want,
            "エスケープの解釈が違う: {escaped}"
        );
    }

    // 不正なサロゲートは拒否する。
    for bad in [r"\ud800", r"\udc00", r"\ud800\u0041", r"\ud800x"] {
        let line = format!(
            "{{\"kind\":\"server_info\",\"model\":\"{bad}\",\"model_id\":\"\",\"quant\":\"\",\"slots\":0,\"context\":0,\"layers\":0}}"
        );
        assert!(
            parse_frame_line(&line).is_err(),
            "不正なサロゲートを通した: {bad}"
        );
    }
}

#[test]
fn corrupt_json_lines_are_rejected_without_panic() {
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let huge = "x".repeat(1 << 20);
    let cases: Vec<String> = vec![
        String::new(),
        "   ".into(),
        "\n".into(),
        "{".into(),
        "}".into(),
        "[]".into(),
        "\"gap\"".into(),
        "null".into(),
        "true".into(),
        "123".into(),
        r#"{"kind":"gap"}"#.into(),
        r#"{"kind":"gap","lost":}"#.into(),
        r#"{"kind":"gap","lost":1"#.into(),
        r#"{"kind":"gap","lost":1}}"#.into(),
        r#"{"kind":"gap","lost":1}x"#.into(),
        r#"{"kind":"nope","lost":1}"#.into(),
        r#"{"kind":1,"lost":1}"#.into(),
        r#"{"kind":"gap","lost":-1}"#.into(),
        r#"{"kind":"gap","lost":1.0}"#.into(),
        r#"{"kind":"gap","lost":1e3}"#.into(),
        r#"{"kind":"gap","lost":4294967296}"#.into(),
        r#"{"kind":"gap","lost":"1"}"#.into(),
        r#"{"kind":"gap","lost":true}"#.into(),
        r#"{"kind":"gap","lost":null}"#.into(),
        r#"{"kind":"gap","lost":1,}"#.into(),
        r#"{"kind":"step","width":1,"ns":18446744073709551616}"#.into(),
        r#"{"kind":"kv_usage","busy":[1],"t_lens":[]}"#.into(),
        r#"{"kind":"top_k","session":0,"chosen":0,"entropy_f16":0,"entries":[[1]]}"#.into(),
        r#"{"kind":"op_summary","ops":[[0,1,2]]}"#.into(),
        r#"{"kind":"layer_act","layer":0,"idx":[],"val":[65536]}"#.into(),
        r#"{"kind":"layer_act","layer":65536,"idx":[],"val":[]}"#.into(),
        deep,
        huge,
    ];

    for bad in &cases {
        let err = parse_frame_line(bad).expect_err("壊れた行を通した");
        assert!(!err.is_empty(), "エラーメッセージが空: {bad:?}");
    }

    // 前後の空白 (改行を含む) は許し、完全な行は通る。
    let good = frame_to_ndjson(&Frame::Gap { lost: 7 });
    for wrapped in [
        format!("  \t{good}"),
        format!("{good}  \t"),
        format!("\n{good}\n"),
    ] {
        assert_eq!(
            parse_frame_line(&wrapped).expect("前後空白付きの行"),
            Frame::Gap { lost: 7 },
            "前後空白の扱いが違う: {wrapped:?}"
        );
    }
}

#[test]
fn corrupt_lines_mid_stream_do_not_stop_following_frames() {
    let good = [
        Frame::Gap { lost: 1 },
        Frame::Token {
            session: 5,
            token: 7,
            pos: 11,
        },
        Frame::Step {
            width: 1,
            ns: 3_000_000_000,
        },
    ];

    let truncated = {
        let l = frame_to_ndjson(&Frame::Prefill {
            session: 0,
            prompt_tokens: 1,
            ns: 9,
            tokens: vec![1, 2, 3],
        });
        l[..l.len() - 4].to_string()
    };

    // 1 有効 / 2 非 JSON / 3 空行 / 4 範囲外 / 5 有効 / 6 生制御文字 /
    // 7 切り詰め / 8 有効。
    let text = format!(
        "{}\nnot json\n\n{}\n{}\n{}\n{}\n{}\n",
        frame_to_ndjson(&good[0]),
        r#"{"kind":"gap","lost":-1}"#,
        frame_to_ndjson(&good[1]),
        "{\"kind\":\"gap\",\"lost\":\"a\u{0001}b\"}",
        truncated,
        frame_to_ndjson(&good[2]),
    );

    let mut it = NdjsonFrames::new(BufReader::with_capacity(13, Cursor::new(text.as_bytes())));
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    for item in it.by_ref() {
        match item {
            Ok(f) => frames.push(f),
            Err(e) => errors.push(e),
        }
    }

    assert_eq!(frames, good, "壊れた行の後で有効なフレームが失われた");
    let lines: Vec<u64> = errors.iter().map(|e| e.line).collect();
    assert_eq!(
        lines,
        vec![2, 4, 6, 7],
        "壊れた行の行番号が違う: {errors:?}"
    );
    for e in &errors {
        assert!(!e.message.is_empty(), "エラーにメッセージが無い: {e:?}");
    }
    assert_eq!(it.line_no(), 8, "空行を含む行数が違う");

    // 不正な UTF-8 の行も 1 行のエラーとして扱い、前後は読める。
    let mut bytes = Vec::new();
    bytes.extend_from_slice(frame_to_ndjson(&Frame::Gap { lost: 1 }).as_bytes());
    bytes.push(b'\n');
    bytes.extend_from_slice(b"{\"kind\":\"gap\",\"lost\":\xff}\n");
    bytes.extend_from_slice(frame_to_ndjson(&Frame::Gap { lost: 2 }).as_bytes());
    bytes.push(b'\n');

    let (frames, errors) = read_frames_ndjson(BufReader::new(Cursor::new(bytes)));
    assert_eq!(frames, vec![Frame::Gap { lost: 1 }, Frame::Gap { lost: 2 }]);
    assert_eq!(errors.len(), 1, "不正 UTF-8 の扱いが違う: {errors:?}");
    assert_eq!(errors[0].line, 2);
    assert!(
        errors[0].message.contains("utf-8"),
        "不正 UTF-8 のメッセージが違う: {}",
        errors[0].message
    );
}

/// 決定的な xorshift64。
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn deterministic_byte_fuzz_never_panics_and_ok_frames_roundtrip() {
    // 構造文字を多めに含む ASCII 表。
    const ALPHABET: &[u8] = b"{}[]\":,0123456789abcdefghijklmnopqrstuvwxyz \t\r\n-+._\\/";
    let mut state = 0x9E37_79B9_7F4A_7C15u64;

    // 1) ランダムな ASCII 行: panic せず、Ok は直列化 -> 再 parse で同一。
    for _ in 0..3000 {
        let len = (next_u64(&mut state) % 96) as usize;
        let mut line = String::with_capacity(len);
        for _ in 0..len {
            let b = ALPHABET[(next_u64(&mut state) as usize) % ALPHABET.len()];
            line.push(b as char);
        }
        if let Ok(f) = parse_frame_line(&line) {
            let re = frame_to_ndjson(&f);
            assert_one_json_line(&re);
            assert_eq!(
                parse_frame_line(&re).expect("再 parse"),
                f,
                "Ok になった行の往復が壊れた: {line:?}"
            );
            assert_eq!(
                Frame::decode(&f.encode()).expect("binary decode"),
                f,
                "Ok になった行のバイナリ往復が壊れた: {line:?}"
            );
        }
    }

    // 2) ランダムなバイト列 (不正 UTF-8 を含む): 行数が保存され、panic しない。
    for _ in 0..200 {
        let len = (next_u64(&mut state) % 512) as usize;
        let mut bytes = Vec::with_capacity(len);
        for _ in 0..len {
            // 改行を多めに混ぜ、行境界を増やす。
            let r = next_u64(&mut state);
            let b = if r % 5 == 0 { b'\n' } else { (r >> 8) as u8 };
            bytes.push(b);
        }

        let want_lines = bytes.iter().filter(|&&b| b == b'\n').count() as u64
            + u64::from(bytes.last().is_some_and(|&b| b != b'\n'));

        let mut it = NdjsonFrames::new(BufReader::with_capacity(7, Cursor::new(&bytes)));
        let mut seen = 0u64;
        let mut last_line = 0u64;
        for item in it.by_ref() {
            seen += 1;
            match item {
                Ok(_) => {}
                Err(e) => {
                    assert!(e.line > last_line, "行番号が単調増加でない: {e:?}");
                    assert!(e.line <= want_lines, "行番号が総行数を超えた: {e:?}");
                    assert!(!e.message.is_empty(), "エラーにメッセージが無い: {e:?}");
                    last_line = e.line;
                }
            }
        }
        assert!(
            seen <= want_lines,
            "項目数が行数を超えた: {seen} > {want_lines}"
        );
        assert_eq!(it.line_no(), want_lines, "読んだ行数が保存されていない");
    }
}
