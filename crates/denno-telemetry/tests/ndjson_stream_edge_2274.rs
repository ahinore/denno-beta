//! task 2274: NDJSON ストリームの往復・エスケープ・行フレーミング・
//! 切り詰め入力の境界テスト (`ndjson_edge_1659.rs` の補完)。
//!
//! 検証する不変条件:
//!
//! - 全 17 フレーム種別が「現実的な値」(境界値だけではない) で NDJSON 1 行 <->
//!   [`Frame`] を往復し、バイナリ表現の encode -> decode とも一致する。
//! - 文字列フィールド (model / model_id / quant) のどれに制御文字・DEL・引用符・
//!   円記号・結合文字・RTL 制御・ZWJ 絵文字・非文字コードポイントを入れても
//!   1 行のまま往復し、生の制御バイトを 1 個も漏らさない。
//! - 2^53 を超える大きな単調増加タイムスタンプ (ns) が 10 進整数のまま往復し、
//!   f64 を経由した丸めが起きない。u64 の上限付近も同様。
//! - 有効な行の**すべての真の接頭辞** (バイト境界) は panic せず `Err` になる。
//! - 壊れた行を含むストリームは停止せず、有効なフレームを順序どおり返し、
//!   壊れた行を行番号 (1 始まり、空行も数える) 付きで報告する。不正な UTF-8 も
//!   同様に 1 行のエラーとして扱う。
//! - 非整数の数値トークン (`-1` / `1.0` / `1e3`)・u16 オーバーフロー・深すぎる
//!   入れ子・極端に長い行は `Err` (panic しない)。

use std::io::{BufReader, Cursor};

use denno_telemetry::{
    frame_to_ndjson, parse_frame_line, read_frames_ndjson, write_frames_ndjson, Frame,
};

/// 境界値ではなく、実際に流れる程度の値で全 17 種別を 1 枚ずつ作る。
fn realistic_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno-3b-q4".into(),
            model_id: "denno/3b-q4".into(),
            quant: "q4_k_m".into(),
            slots: 4,
            context: 8192,
            layers: 48,
        },
        Frame::SessionAdmit {
            session: 7,
            slot: 2,
            prompt_tokens: 128,
        },
        Frame::SessionDone {
            session: 7,
            reason: 1,
            output_tokens: 256,
        },
        Frame::Prefill {
            session: 7,
            prompt_tokens: 128,
            ns: 9_000_000_000,
            tokens: vec![1, 42, 999, 128000],
        },
        Frame::Token {
            session: 7,
            token: 128000,
            pos: 129,
        },
        Frame::Step {
            width: 8,
            ns: 4_500_000,
        },
        Frame::OpSummary {
            ops: vec![(0, 100), (3, 2_000_000), (7, 55_000)],
        },
        Frame::KvUsage {
            busy: vec![true, false, true, false],
            t_lens: vec![512, 0, 77, 0],
        },
        Frame::Gap { lost: 13 },
        Frame::TopK {
            session: 7,
            chosen: 128000,
            entropy_f16: 0x3c00,
            entries: vec![(128000, 0x3c00), (42, 0x2e66), (999, 0x1c00)],
        },
        Frame::LayerRun {
            layer: 17,
            ops: vec![(0, 10), (1, 250), (5, 3000)],
        },
        Frame::LayerAct {
            layer: 17,
            idx: vec![3, 19, 77, 512],
            val: vec![0x3c00, 0x3800, 0x3000, 0x2000],
        },
        Frame::RoleAct {
            layer: 17,
            attn: 0x3c00,
            gdn: 0,
            router: 0x3800,
            shex: 0x3000,
            ple: 0x2800,
        },
        Frame::ExpertResidency {
            layer: 17,
            in_vram: vec![0, 4, 9, 31],
        },
        Frame::TierStats {
            vram_used_mb: 2048,
            vram_total_mb: 4096,
            ram_experts: 64,
            ssd_reads: 1234,
        },
        Frame::RouterTopK {
            layer: 17,
            experts: vec![4, 9, 31],
            weights: vec![0x3c00, 0x3800, 0x3000],
        },
        Frame::ExpertSkip {
            layer: 17,
            experts: vec![2, 11],
        },
    ]
}

/// 生の C0 制御バイト (0x00..=0x1f) が行に 1 個も無いこと。
fn assert_no_raw_control_bytes(line: &str) {
    for &b in line.as_bytes() {
        assert!(
            b >= 0x20,
            "生の制御バイト {b:#04x} が行に混入した: {line:?}"
        );
    }
}

/// 1 行の NDJSON として最低限の形を満たすこと。
fn assert_single_json_line(line: &str) {
    assert!(
        line.starts_with('{'),
        "行が JSON オブジェクトで始まらない: {line}"
    );
    assert!(
        line.ends_with('}'),
        "行が JSON オブジェクトで終わらない: {line}"
    );
    assert!(!line.contains('\n'), "生の LF が行に混入した: {line:?}");
    assert!(!line.contains('\r'), "生の CR が行に混入した: {line:?}");
    assert_no_raw_control_bytes(line);
    assert!(
        std::str::from_utf8(line.as_bytes()).is_ok(),
        "行が UTF-8 でない"
    );
}

#[test]
fn all_17_variants_roundtrip_through_ndjson_and_binary() {
    let frames = realistic_frames();

    let mut kinds: Vec<u8> = frames.iter().map(Frame::kind).collect();
    kinds.sort_unstable();
    assert_eq!(
        kinds,
        (1..=17).collect::<Vec<u8>>(),
        "17 種別を網羅していない: {kinds:?}"
    );

    for f in &frames {
        let line = frame_to_ndjson(f);
        assert_single_json_line(&line);
        assert!(
            !line.contains("\"kind\":\"unknown\""),
            "kind 名が無い種別がある: {line}"
        );

        let back = parse_frame_line(&line).unwrap_or_else(|e| panic!("parse 失敗: {e}: {line}"));
        assert_eq!(&back, f, "NDJSON 往復でフレームが変わった: {line}");
        assert_eq!(
            back.encode(),
            f.encode(),
            "往復後のバイナリが変わった: {line}"
        );
        assert_eq!(frame_to_ndjson(&back), line, "再直列化が非決定的: {line}");

        // バイナリ表現も単体で往復する。
        let bin = f.encode();
        let decoded =
            Frame::decode(&bin).unwrap_or_else(|e| panic!("binary decode 失敗: {e}: {line}"));
        assert_eq!(&decoded, f, "バイナリ往復でフレームが変わった: {line}");
    }
}

/// 各文字列フィールドに入れて往復を試す文字列。
fn tricky_strings() -> Vec<String> {
    let mut out = Vec::new();
    // C0 制御文字を 1 文字ずつ (エスケープ表記の個別確認用)。
    for cp in 0x00u32..=0x1f {
        out.push(char::from_u32(cp).expect("valid C0 code point").to_string());
    }
    out.push("\u{7f}".into()); // DEL
    out.push("\"\\/".into()); // 引用符 / 円記号 / スラッシュ
    out.push("日本語ラベル".into());
    out.push("e\u{301}\u{302}\u{303}".into()); // 結合文字
    out.push("\u{202e}abc\u{202c}".into()); // RTL override
    out.push("\u{1F600}\u{1F680}\u{1F469}\u{200d}\u{1F469}\u{200d}\u{1F467}".into()); // ZWJ 絵文字
    out.push("\u{feff}".into()); // BOM
    out.push("\u{fffe}\u{ffff}".into()); // 非文字
    out.push("a\u{2028}b\u{2029}c".into()); // 行区切り文字 (生のまま出てよい)
    out.push(String::new());
    out
}

#[test]
fn every_string_field_roundtrips_control_chars_and_unicode() {
    let strings = tricky_strings();

    for s in &strings {
        for slot in 0..3 {
            let mut model = "m".to_string();
            let mut model_id = "i".to_string();
            let mut quant = "q".to_string();
            match slot {
                0 => model = s.clone(),
                1 => model_id = s.clone(),
                _ => quant = s.clone(),
            }
            let f = Frame::ServerInfo {
                model: model.clone(),
                model_id: model_id.clone(),
                quant: quant.clone(),
                slots: 3,
                context: 4096,
                layers: 48,
            };
            let line = frame_to_ndjson(&f);
            assert_single_json_line(&line);
            let back =
                parse_frame_line(&line).unwrap_or_else(|e| panic!("parse 失敗: {e}: {line}"));
            match back {
                Frame::ServerInfo {
                    model: m,
                    model_id: mi,
                    quant: q,
                    slots,
                    ..
                } => {
                    assert_eq!(m, model, "model の往復が壊れた: {line:?}");
                    assert_eq!(mi, model_id, "model_id の往復が壊れた: {line:?}");
                    assert_eq!(q, quant, "quant の往復が壊れた: {line:?}");
                    assert_eq!(slots, 3);
                }
                other => panic!("ServerInfo に戻らなかった: {other:?}"),
            }
        }

        // 3 フィールド同時に入れても往復する。
        let f = Frame::ServerInfo {
            model: s.clone(),
            model_id: s.clone(),
            quant: s.clone(),
            slots: 1,
            context: 1,
            layers: 1,
        };
        let line = frame_to_ndjson(&f);
        assert_single_json_line(&line);
        assert_eq!(
            parse_frame_line(&line).expect("parse"),
            f,
            "3 フィールド同時の往復が壊れた"
        );
    }

    // C0 制御文字 1 個の文字列は、期待どおりのエスケープ表記になる。
    for cp in 0x00u32..=0x1f {
        let s = char::from_u32(cp).expect("valid C0").to_string();
        let f = Frame::ServerInfo {
            model: s,
            model_id: String::new(),
            quant: String::new(),
            slots: 0,
            context: 0,
            layers: 0,
        };
        let line = frame_to_ndjson(&f);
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
}

#[test]
fn large_monotonic_timestamps_roundtrip_without_precision_loss() {
    // 2^53 を超えると f64 では奇数を表現できない。ここではその先を使う。
    const BASE: u64 = (1u64 << 53) + 7;
    const STEP: u64 = 1_000_003;
    assert!(
        (BASE as f64) as u64 != BASE,
        "検査の前提が崩れている: BASE が f64 で正確に表せる"
    );

    let mut frames = Vec::new();
    let mut expect = Vec::new();
    for i in 0..512u64 {
        let ns = BASE + i * STEP;
        expect.push(ns);
        frames.push(Frame::Step {
            width: (i % 8) as u32 + 1,
            ns,
        });
    }
    // u64 の上限付近も単調増加のまま続ける。
    for ns in [u64::MAX - 3, u64::MAX - 2, u64::MAX - 1, u64::MAX] {
        expect.push(ns);
        frames.push(Frame::Step { width: 1, ns });
    }

    let mut buf = Vec::new();
    let n = write_frames_ndjson(&mut buf, &frames).expect("write");
    assert_eq!(n, frames.len());
    assert_eq!(
        buf.iter().filter(|&&b| b == b'\n').count(),
        frames.len(),
        "フレーム数と改行数が一致しない"
    );

    let lines: Vec<&str> = std::str::from_utf8(&buf).expect("utf-8").lines().collect();
    assert_eq!(lines.len(), frames.len());
    for (line, ns) in lines.iter().zip(expect.iter()) {
        assert_single_json_line(line);
        // ns フィールドの数値部分だけを取り出し、10 進整数そのものであること
        // (指数表記・小数表記・丸めが無いこと) を見る。
        let ns_field = line
            .split_once("\"ns\":")
            .map(|(_, rest)| rest)
            .unwrap_or_else(|| panic!("ns フィールドが無い: {line}"));
        let digits: String = ns_field
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        assert_eq!(
            digits,
            ns.to_string(),
            "ns {ns} が 10 進整数で書かれていない: {line}"
        );
    }

    let (got, errors) =
        read_frames_ndjson(BufReader::with_capacity(31, Cursor::new(buf.as_slice())));
    assert!(
        errors.is_empty(),
        "有効なストリームをエラーにした: {errors:?}"
    );
    assert_eq!(got, frames, "大きな ns の往復が壊れた");

    // 読み戻した ns が厳密に単調増加している。
    let ns_seq: Vec<u64> = got
        .iter()
        .map(|f| match f {
            Frame::Step { ns, .. } => *ns,
            other => panic!("Step に戻らなかった: {other:?}"),
        })
        .collect();
    assert_eq!(ns_seq, expect);
    for w in ns_seq.windows(2) {
        assert!(w[0] < w[1], "単調増加が壊れた: {} -> {}", w[0], w[1]);
    }

    // u64 の ns を持つ他の種別も上限付近で往復する。
    let deep = vec![
        Frame::Prefill {
            session: 1,
            prompt_tokens: 3,
            ns: u64::MAX - 5,
            tokens: vec![1, 2, 3],
        },
        Frame::OpSummary {
            ops: vec![(0, u64::MAX), (1, (1u64 << 53) + 1)],
        },
        Frame::LayerRun {
            layer: 0,
            ops: vec![(2, u64::MAX - 1)],
        },
    ];
    for f in &deep {
        let line = frame_to_ndjson(f);
        assert_single_json_line(&line);
        assert_eq!(
            &parse_frame_line(&line).expect("parse"),
            f,
            "ns の往復が壊れた: {line}"
        );
        assert_eq!(Frame::decode(&f.encode()).expect("decode"), *f);
    }
}

#[test]
fn every_proper_prefix_of_a_line_is_rejected_without_panic() {
    let cases = vec![
        Frame::ServerInfo {
            model: "日本\u{1F600}\"\\\n".into(),
            model_id: "id".into(),
            quant: "q".into(),
            slots: 1,
            context: 2,
            layers: 3,
        },
        Frame::Token {
            session: 1,
            token: 2,
            pos: 3,
        },
        Frame::KvUsage {
            busy: vec![true, false],
            t_lens: vec![1, 2],
        },
        Frame::TopK {
            session: 1,
            chosen: 2,
            entropy_f16: 3,
            entries: vec![(4, 5)],
        },
        Frame::Prefill {
            session: 0,
            prompt_tokens: 2,
            ns: 3,
            tokens: vec![7, 8],
        },
    ];

    for f in &cases {
        let line = frame_to_ndjson(f);
        let mut bounds: Vec<usize> = line.char_indices().map(|(i, _)| i).collect();
        bounds.push(line.len());
        for &end in &bounds[..bounds.len() - 1] {
            let prefix = &line[..end];
            assert!(
                parse_frame_line(prefix).is_err(),
                "切り詰め {end}/{} バイトを通した: {prefix:?}",
                line.len()
            );
        }
        assert_eq!(
            parse_frame_line(&line).expect("完全な行"),
            *f,
            "完全な行の parse が壊れた"
        );
    }
}

#[test]
fn malformed_lines_are_skipped_with_line_numbers_and_stream_continues() {
    let good = vec![
        Frame::Token {
            session: 3,
            token: 42,
            pos: 7,
        },
        Frame::Gap { lost: 5 },
        Frame::Step {
            width: 2,
            ns: (1u64 << 53) + 1,
        },
        Frame::ServerInfo {
            model: "m".into(),
            model_id: "i".into(),
            quant: "q".into(),
            slots: 1,
            context: 2048,
            layers: 2,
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

    // 行 1 有効 / 2 壊れ / 3 有効 / 4 切り詰め / 5 空行 / 6 空白のみ /
    // 7 有効 / 8 未知 kind / 9 有効。
    let text = format!(
        "{}\nnot json\n{}\n{}\n\n   \n{}\n{}\n{}\n",
        frame_to_ndjson(&good[0]),
        frame_to_ndjson(&good[1]),
        truncated,
        frame_to_ndjson(&good[2]),
        r#"{"kind":"nope"}"#,
        frame_to_ndjson(&good[3]),
    );

    let mut it = denno_telemetry::NdjsonFrames::new(BufReader::with_capacity(
        17,
        Cursor::new(text.as_bytes()),
    ));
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
    assert_eq!(lines, vec![2, 4, 8], "壊れた行の行番号が違う: {errors:?}");
    for e in &errors {
        assert!(!e.message.is_empty(), "エラーにメッセージが無い: {e:?}");
    }
    assert_eq!(it.line_no(), 9, "読んだ行数 (空行を含む) が違う");

    // 不正な UTF-8 の行は 1 行のエラーになり、前後の行は読める。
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

#[test]
fn non_integer_numbers_deep_nesting_and_huge_lines_are_rejected() {
    for bad in [
        r#"{"kind":"gap","lost":-1}"#,
        r#"{"kind":"gap","lost":1.0}"#,
        r#"{"kind":"gap","lost":1e3}"#,
        r#"{"kind":"gap","lost":"1"}"#,
        r#"{"kind":"gap","lost":true}"#,
        r#"{"kind":"layer_act","layer":65536,"idx":[],"val":[]}"#,
        r#"{"kind":"role_act","layer":0,"attn":65536,"gdn":0,"router":0,"shex":0,"ple":0}"#,
        r#"{"kind":"prefill","session":0,"prompt_tokens":0,"ns":0,"tokens":[4294967296]}"#,
    ] {
        assert!(parse_frame_line(bad).is_err(), "不正な行を通した: {bad}");
    }

    // 10 進整数の上限は通る。
    assert_eq!(
        parse_frame_line(r#"{"kind":"gap","lost":4294967295}"#).expect("u32::MAX"),
        Frame::Gap { lost: u32::MAX }
    );
    assert_eq!(
        parse_frame_line(r#"{"kind":"step","width":1,"ns":18446744073709551615}"#)
            .expect("u64::MAX"),
        Frame::Step {
            width: 1,
            ns: u64::MAX
        }
    );

    // 深すぎる入れ子はスタックを食わずに Err。
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    assert!(parse_frame_line(&deep).is_err(), "深い入れ子を通した");

    // 極端に長い行も panic せず Err。
    let huge = "x".repeat(1 << 20);
    assert!(parse_frame_line(&huge).is_err(), "長大な行を通した");
}
