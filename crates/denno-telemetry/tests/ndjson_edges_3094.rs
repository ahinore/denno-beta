//! task 3094: NDJSON の空行 / CRLF / 壊れた行からの復帰、NaN/Inf の f16 ビット、
//! 巨大行の上限、全 [`Frame`] 変種の厳密な往復を固定する。
//!
//! 検証すること:
//!
//! 1. **全変種の厳密往復**: DNTL (`encode`/`decode`) と NDJSON
//!    (`frame_to_ndjson`/`parse_frame_line` と書き出し/読み戻し) の両方で、
//!    u32::MAX / u64::MAX / u16 境界 / 空ベクトル / 制御文字を含む文字列が
//!    1 ビットも変わらず戻る。kind 1..=17 を全て含む。
//! 2. **空行と CRLF**: 空行・空白のみの行・`\r\n` 終端・末尾改行なしの最終行を
//!    読み飛ばし/受理し、行番号の数え方が変わらない。
//! 3. **壊れた行からの復帰**: 不正 JSON・未知 kind・欠落フィールド・末尾ゴミ・
//!    非オブジェクト・NaN/Infinity リテラル・不正 UTF-8 を挟んでも、前後の
//!    有効なフレームは失われず、エラーは行番号付きで 1 行 1 個返る。
//! 4. **NaN/Inf**: f16 の ±Inf / NaN / 最大 NaN ビットが両ワイヤで保存され、
//!    f32 との変換が期待どおり。JSON の `NaN`/`Infinity` は不正として拒否。
//! 5. **巨大行の上限**: [`MAX_NDJSON_LINE_BYTES`] を超える行は内容を保持せず
//!    1 個の `line too long` エラーになり、次の行から読み続ける。上限直下の
//!    正当な行は通る。
//!
//! 「panic しない」は catch_unwind ではなく素で呼んで落ちたらテストが落ちる
//! ことで検証する (既存の NDJSON/DNTL テストと同じ方針)。

use denno_telemetry::{
    f16_bits_to_f32, f32_to_f16_bits, frame_to_ndjson, parse_frame_line, read_frames_ndjson,
    write_frame_ndjson, Frame, NdjsonFrames, MAX_NDJSON_LINE_BYTES,
};
use std::io::Cursor;

/// kind 1..=17 を全て含む、境界値だらけのフレーム列。
fn all_variants() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno/モデル \"q\" \\ b\n\t\u{1}\u{7f}".to_string(),
            model_id: String::new(),
            quant: "q4_k_m".to_string(),
            slots: u32::MAX,
            context: 32768,
            layers: 48,
        },
        Frame::SessionAdmit {
            session: u32::MAX,
            slot: 0,
            prompt_tokens: 1,
        },
        Frame::SessionDone {
            session: 1,
            reason: u8::MAX,
            output_tokens: u32::MAX,
        },
        Frame::Prefill {
            session: 2,
            prompt_tokens: 3,
            ns: u64::MAX,
            tokens: vec![0, 1, 127, 128, u32::MAX],
        },
        Frame::Token {
            session: 0,
            token: u32::MAX,
            pos: u32::MAX,
        },
        Frame::Step {
            width: u32::MAX,
            ns: 0,
        },
        Frame::OpSummary {
            ops: vec![(0, 0), (255, u64::MAX)],
        },
        Frame::KvUsage {
            busy: vec![true, false, true],
            t_lens: vec![0, u32::MAX, 7],
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TopK {
            session: 9,
            chosen: u32::MAX,
            entropy_f16: 0x7e00,
            entries: vec![(0, 0x7c00), (u32::MAX, 0xfc00)],
        },
        Frame::LayerRun {
            layer: u16::MAX,
            ops: vec![(0, 0), (255, u64::MAX)],
        },
        Frame::LayerAct {
            layer: u16::MAX,
            idx: vec![0, u32::MAX],
            val: vec![0x7c00, 0xfe00],
        },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: 0x7c00,
            gdn: 0xfc00,
            router: 0x7e00,
            shex: 0xfe00,
            ple: 0x7fff,
        },
        Frame::ExpertResidency {
            layer: 0,
            in_vram: vec![0, 511, u16::MAX],
        },
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: 0,
            ram_experts: u32::MAX,
            ssd_reads: 1,
        },
        Frame::RouterTopK {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
            weights: vec![0x7c00, 0xfe00],
        },
        Frame::ExpertSkip {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
        },
    ]
}

#[test]
fn all_frame_variants_roundtrip_strictly() {
    let frames = all_variants();

    // kind 1..=17 を網羅している (新しい変種を足したらこのテストも更新する)。
    let mut kinds: Vec<u8> = frames.iter().map(|f| f.kind()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    assert_eq!(kinds, (1u8..=17).collect::<Vec<_>>(), "kind の網羅が違う");

    for f in &frames {
        // DNTL: encode → decode
        let enc = f.encode();
        assert_eq!(
            Frame::decode(&enc).expect("DNTL decode"),
            *f,
            "DNTL 往復で変わった: {f:?}"
        );

        // NDJSON: 文字列化 → parse
        let line = frame_to_ndjson(f);
        assert!(!line.contains('\n'), "1 フレーム 1 行でない: {line:?}");
        assert_eq!(
            parse_frame_line(&line).expect("parse_frame_line"),
            *f,
            "NDJSON 往復で変わった: {line}"
        );

        // NDJSON: 書き出し → 読み戻し (改行込み)
        let mut out = Vec::new();
        write_frame_ndjson(&mut out, f).expect("write_frame_ndjson");
        assert_eq!(out.last(), Some(&b'\n'), "行末の改行が無い");
        let (got, errors) = read_frames_ndjson(Cursor::new(out));
        assert!(errors.is_empty(), "往復でエラー: {errors:?}");
        assert_eq!(got, vec![f.clone()], "NDJSON ストリーム往復で変わった");
    }

    // 列全体を 1 本のストリームとしても順序どおり戻る。
    let mut out = Vec::new();
    for f in &frames {
        write_frame_ndjson(&mut out, f).unwrap();
    }
    let (got, errors) = read_frames_ndjson(Cursor::new(out));
    assert!(errors.is_empty(), "ストリーム往復でエラー: {errors:?}");
    assert_eq!(got, frames, "ストリーム往復で順序/内容が変わった");
}

#[test]
fn blank_lines_and_crlf_are_skipped() {
    let a = Frame::Gap { lost: 1 };
    let b = Frame::Token {
        session: 7,
        token: 42,
        pos: 3,
    };
    let c = Frame::Gap { lost: 2 };

    let mut clean = String::new();
    clean.push_str("\r\n"); // 空行 (CRLF)
    clean.push_str("   \r\n"); // 空白のみ
    clean.push_str("\t\n"); // タブのみ
    clean.push_str(&frame_to_ndjson(&a));
    clean.push_str("\r\n");
    clean.push('\n'); // 空行 (LF)
    clean.push_str(&frame_to_ndjson(&b));
    clean.push_str("\r\n");
    clean.push_str(&frame_to_ndjson(&c)); // 末尾改行なし

    let mut it = NdjsonFrames::new(Cursor::new(clean.into_bytes()));
    let mut frames = Vec::new();
    for item in &mut it {
        frames.push(item.expect("有効な行が Err になった"));
    }
    assert_eq!(frames, vec![a, b, c], "CRLF/空行の読み飛ばしが違う");
    // 1:空, 2:空白, 3:タブ, 4:a, 5:空, 6:b, 7:c → 7 行
    assert_eq!(it.line_no(), 7, "読んだ行数が違う");

    // CRLF だけの空入力 → フレームもエラーも無い。
    let (frames, errors) = read_frames_ndjson(Cursor::new(b"\r\n \r\n\t\r\n".to_vec()));
    assert!(frames.is_empty() && errors.is_empty(), "{frames:?} {errors:?}");
}

#[test]
fn malformed_lines_are_reported_and_recovery_continues() {
    let good1 = Frame::Gap { lost: 1 };
    let good2 = Frame::Token {
        session: 5,
        token: 6,
        pos: 7,
    };
    let good3 = Frame::Gap { lost: 2 };
    let good4 = Frame::Gap { lost: 3 };

    let mut bytes: Vec<u8> = Vec::new();
    let push = |b: &mut Vec<u8>, line: &[u8]| {
        b.extend_from_slice(line);
        b.push(b'\n');
    };
    // 1: 有効
    push(&mut bytes, frame_to_ndjson(&good1).as_bytes());
    // 2: 不正 JSON
    push(&mut bytes, b"{not json");
    // 3: 空行 (読み飛ばし。行番号は進む)
    push(&mut bytes, b"");
    // 4: 未知 kind
    push(&mut bytes, br#"{"kind":"nope","lost":1}"#);
    // 5: 有効
    push(&mut bytes, frame_to_ndjson(&good2).as_bytes());
    // 6: 欠落フィールド
    push(&mut bytes, br#"{"kind":"gap"}"#);
    // 7: 末尾ゴミ
    push(&mut bytes, br#"{"kind":"gap","lost":1} trailing"#);
    // 8: トップレベルがオブジェクトでない
    push(&mut bytes, br#"[1,2,3]"#);
    // 9: NaN リテラル (JSON ではない)
    push(&mut bytes, br#"{"kind":"gap","lost":NaN}"#);
    // 10: 有効
    push(&mut bytes, frame_to_ndjson(&good3).as_bytes());
    // 11: 不正 UTF-8
    push(&mut bytes, b"{\"kind\":\"gap\",\"lost\":\xff}");
    // 12: 有効 (末尾改行なし)
    bytes.extend_from_slice(frame_to_ndjson(&good4).as_bytes());

    let mut it = NdjsonFrames::new(Cursor::new(bytes));
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    for item in &mut it {
        match item {
            Ok(f) => frames.push(f),
            Err(e) => errors.push(e),
        }
    }
    assert_eq!(frames, vec![good1, good2, good3, good4], "有効行が失われた");
    let lines: Vec<u64> = errors.iter().map(|e| e.line).collect();
    assert_eq!(lines, vec![2, 4, 6, 7, 8, 9, 11], "壊れた行の行番号が違う");
    for e in &errors {
        assert!(!e.message.is_empty(), "エラー文言が空: {e:?}");
        assert!(e.to_string().starts_with(&format!("line {}: ", e.line)));
    }
    assert_eq!(it.line_no(), 12, "読んだ行数が違う");

    // 単体の parse_frame_line でも NaN/Infinity/範囲外は Err (panic しない)。
    for bad in [
        r#"{"kind":"gap","lost":NaN}"#,
        r#"{"kind":"gap","lost":Infinity}"#,
        r#"{"kind":"gap","lost":-Infinity}"#,
        r#"{"kind":"gap","lost":1e999}"#,
        r#"{"kind":"role_act","layer":0,"attn":Infinity,"gdn":0,"router":0,"shex":0,"ple":0}"#,
    ] {
        let err = parse_frame_line(bad).expect_err(bad);
        assert!(!err.is_empty(), "文言が空: {bad}");
    }
}

#[test]
fn nan_and_inf_f16_bits_are_preserved() {
    // f32 → f16: Inf は符号付き Inf、NaN は quiet NaN に畳まれる。
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
    assert_eq!(f32_to_f16_bits(f32::NAN), 0x7e00);
    assert_eq!(f32_to_f16_bits(-f32::NAN), 0xfe00);
    // f16 → f32
    assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_bits_to_f32(0x7e00).is_nan());
    assert!(f16_bits_to_f32(0xfe00).is_nan());
    assert!(f16_bits_to_f32(0x7fff).is_nan());

    // 全 f16 ビットパターンのうち NaN/Inf を載せたフレームが両ワイヤで
    // 1 ビットも変わらず戻る (u16 を数値として運ぶので丸めは起きない)。
    let specials = [0x7c00u16, 0xfc00, 0x7e00, 0xfe00, 0x7fff, 0xffff];
    let frames = vec![
        Frame::TopK {
            session: 1,
            chosen: 2,
            entropy_f16: 0x7e00,
            entries: specials.iter().map(|&p| (0u32, p)).collect(),
        },
        Frame::RoleAct {
            layer: 3,
            attn: 0x7c00,
            gdn: 0xfc00,
            router: 0x7e00,
            shex: 0xfe00,
            ple: 0xffff,
        },
        Frame::LayerAct {
            layer: 4,
            idx: (0..specials.len() as u32).collect(),
            val: specials.to_vec(),
        },
        Frame::RouterTopK {
            layer: 5,
            experts: (0..specials.len() as u16).collect(),
            weights: specials.to_vec(),
        },
    ];
    for f in &frames {
        assert_eq!(Frame::decode(&f.encode()).unwrap(), *f, "DNTL: {f:?}");
        assert_eq!(
            parse_frame_line(&frame_to_ndjson(f)).unwrap(),
            *f,
            "NDJSON: {f:?}"
        );
    }
}

#[test]
fn huge_line_is_capped_and_reader_recovers() {
    // parse_frame_line は上限超過を走査前に弾く。
    let huge = "x".repeat(MAX_NDJSON_LINE_BYTES + 1);
    let err = parse_frame_line(&huge).expect_err("上限超過の行を通した");
    assert!(err.contains("line too long"), "文言が違う: {err}");
    assert!(err.contains(&MAX_NDJSON_LINE_BYTES.to_string()));

    // 上限ちょうどは「長すぎる」では弾かれない (JSON として不正なので Err だが
    // 分類語は line too long ではない)。
    let at_cap = "x".repeat(MAX_NDJSON_LINE_BYTES);
    let err = parse_frame_line(&at_cap).expect_err("不正 JSON を通した");
    assert!(
        !err.contains("line too long"),
        "上限ちょうどを弾いた: {err}"
    );

    // ストリーム: 有効行 → 巨大行 (改行あり) → 有効行。
    let before = Frame::Gap { lost: 1 };
    let after = Frame::Gap { lost: 2 };
    let mut bytes = Vec::new();
    bytes.extend_from_slice(frame_to_ndjson(&before).as_bytes());
    bytes.push(b'\n');
    bytes.extend(std::iter::repeat(b'x').take(MAX_NDJSON_LINE_BYTES + 1));
    bytes.push(b'\n');
    bytes.extend_from_slice(frame_to_ndjson(&after).as_bytes());
    bytes.push(b'\n');

    let mut it = NdjsonFrames::new(Cursor::new(bytes));
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    for item in &mut it {
        match item {
            Ok(f) => frames.push(f),
            Err(e) => errors.push(e),
        }
    }
    assert_eq!(frames, vec![before, after], "巨大行の後で復帰できていない");
    assert_eq!(errors.len(), 1, "巨大行のエラー数が違う: {errors:?}");
    assert_eq!(errors[0].line, 2);
    assert!(
        errors[0].message.contains("line too long"),
        "文言が違う: {}",
        errors[0].message
    );
    assert_eq!(it.line_no(), 3);

    // 改行なしで EOF に達する巨大行でも、1 エラーで止まり無限に伸びない。
    let mut bytes = Vec::new();
    bytes.extend(std::iter::repeat(b'x').take(MAX_NDJSON_LINE_BYTES + 1));
    let mut it = NdjsonFrames::new(Cursor::new(bytes));
    let first = it.next().expect("1 個目の結果が無い");
    assert!(first.is_err(), "巨大行が Err でない");
    assert!(it.next().is_none(), "EOF 後も要素を返した");
}

#[test]
fn valid_line_just_below_cap_roundtrips() {
    // 上限直下の正当な行 (ServerInfo の model 文字列) は通る。
    let model = "a".repeat(MAX_NDJSON_LINE_BYTES - 256);
    let f = Frame::ServerInfo {
        model,
        model_id: "m".to_string(),
        quant: "q".to_string(),
        slots: 1,
        context: 2,
        layers: 3,
    };
    let line = frame_to_ndjson(&f);
    assert!(
        line.len() < MAX_NDJSON_LINE_BYTES,
        "テストの行長 {} が上限 {} 以上",
        line.len(),
        MAX_NDJSON_LINE_BYTES
    );
    assert_eq!(parse_frame_line(&line).unwrap(), f);

    let mut out = Vec::new();
    write_frame_ndjson(&mut out, &f).unwrap();
    let (got, errors) = read_frames_ndjson(Cursor::new(out));
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(got, vec![f]);
}
