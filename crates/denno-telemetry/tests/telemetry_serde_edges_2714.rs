//! task 2714: denno-telemetry の直列化往復・スキーマ版・破損フレーム拒否の
//! 境界テスト。
//!
//! ここで固定する契約 (公開 API だけで検証する):
//!
//! - 全 17 フレーム種別が NDJSON 1 行 <-> [`Frame`] を往復し、数値フィールド
//!   (u32 / u64 / f16 ビット) と文字列エスケープがバイト単位で保たれる。
//!   `2^53 + 1` や `u64::MAX` も f64 を経由せず復元される。
//! - 同じフレームの DNTL バイナリ encode -> decode も一致し、再 encode が
//!   バイト一致する (直列化は決定的)。
//! - 非有限 float (`NaN` / `Inf` / `-Inf`) はヘルパ経由で安全に扱われる:
//!   役割活性は 0 に落ち、層活性は有限の f16 だけを送り、ルータ重みは
//!   panic せず往復する。
//! - 空ベクタ・最大長 (u16::MAX バイト) の文字列・大きな index 列が往復する。
//! - 未知の `kind` は `unknown kind` 付きで拒否し、未知/余分なフィールドは
//!   前方互換のため無視する (壊れた値ではない)。
//! - 壊れた JSON (切り詰め・型違い・欠落・先頭ゼロの数値・生の制御文字・
//!   深すぎる入れ子・不正サロゲート) は panic せず `Err` になる。
//! - バイナリのスキーマ版は 1 のみ受理し、それ以外の 255 値と magic 破壊・
//!   末尾余分バイトを拒否する。
//! - 壊れた行を含む NDJSON ストリームは停止せず、有効なフレームを順序どおり
//!   返し、壊れた行を行番号 (1 始まり) 付きで報告する (後続を汚染しない)。

use std::io::{BufReader, Cursor};

use denno_telemetry::{
    f16_bits_to_f32, f32_to_f16_bits, frame_to_ndjson, layer_act_frame, ndjson_kind_from_name,
    ndjson_kind_name, normalize_roles, parse_frame_line, read_frames_ndjson, role_act_frame,
    router_topk_frame, rms, write_frames_ndjson, Frame, MAGIC, VERSION,
};

/// 全 17 種別を 1 枚ずつ。並列配列は同じ本数に揃える (encode の正規化に頼らない)。
fn sample_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno-3b \"q4\" \\ 日本語 \u{1F600}".into(),
            model_id: "id/0\t\x01".into(),
            quant: "q4_k_m".into(),
            slots: 4,
            context: 32_768,
            layers: 48,
        },
        Frame::SessionAdmit { session: 1, slot: 2, prompt_tokens: 34 },
        Frame::SessionDone { session: 1, reason: denno_telemetry::done_reason::ERROR, output_tokens: 26 },
        Frame::Prefill {
            session: 1,
            prompt_tokens: 34,
            ns: 9_007_199_254_740_993, // 2^53 + 1
            tokens: vec![0, 972, 198, u32::MAX],
        },
        Frame::Token { session: 1, token: 99_999, pos: 12 },
        Frame::Step { width: 4, ns: u64::MAX },
        Frame::OpSummary { ops: vec![(0, 0), (4, 1_000), (31, u64::MAX)] },
        Frame::KvUsage { busy: vec![true, false, true], t_lens: vec![0, 7, u32::MAX] },
        Frame::Gap { lost: 5 },
        Frame::TopK {
            session: 1,
            chosen: 7,
            entropy_f16: 0x3c00,
            entries: vec![(0, 0x0000), (u32::MAX, 0x7bff)],
        },
        Frame::LayerRun { layer: 47, ops: vec![(4, 1_200), (5, 900)] },
        Frame::LayerAct { layer: 3, idx: vec![0, 12, u32::MAX], val: vec![0x3c00, 0x0001, 0x7bff] },
        Frame::RoleAct {
            layer: 48,
            attn: 0x3c00,
            gdn: 0x0000,
            router: 0x3800,
            shex: 0x7c00,
            ple: 0xfc00,
        },
        Frame::ExpertResidency { layer: 9, in_vram: vec![0, 1, 511] },
        Frame::TierStats { vram_used_mb: 1_024, vram_total_mb: 2_048, ram_experts: 32, ssd_reads: 7 },
        Frame::RouterTopK { layer: 11, experts: vec![3, 7], weights: vec![0x3c00, 0x3800] },
        Frame::ExpertSkip { layer: 11, experts: vec![2, 9] },
    ]
}

fn assert_one_line(line: &str) {
    assert!(!line.contains('\n'), "生の LF が行に混入した: {line:?}");
    assert!(!line.contains('\r'), "生の CR が行に混入した: {line:?}");
    assert!(line.starts_with('{'), "行が JSON オブジェクトで始まらない: {line}");
    assert!(line.ends_with('}'), "行が JSON オブジェクトで終わらない: {line}");
    for c in line.chars() {
        assert!(
            c as u32 >= 0x20,
            "生の制御文字 {:#04x} が行に残っている: {line:?}",
            c as u32
        );
    }
}

#[test]
fn all_frame_variants_roundtrip_ndjson_and_binary() {
    let frames = sample_frames();
    assert_eq!(frames.len(), 17, "17 種別を用意していない");

    let mut kinds = Vec::new();
    for f in &frames {
        let line = frame_to_ndjson(f);
        assert_one_line(&line);

        let back = parse_frame_line(&line).unwrap_or_else(|e| panic!("parse 失敗: {e}: {line}"));
        assert_eq!(&back, f, "NDJSON 往復でフレームが変わった: {line}");
        assert_eq!(frame_to_ndjson(&back), line, "再直列化が非決定的: {line}");

        let bytes = f.encode();
        let decoded = Frame::decode(&bytes).unwrap_or_else(|e| panic!("decode 失敗: {e}: {line}"));
        assert_eq!(&decoded, f, "バイナリ往復でフレームが変わった: {line}");
        assert_eq!(decoded.encode(), bytes, "再 encode がバイト一致しない: {line}");

        // NDJSON 経由でもバイナリ表現が変わらない。
        assert_eq!(back.encode(), bytes, "NDJSON 往復後のバイナリが変わった: {line}");
        kinds.push(f.kind());
    }

    kinds.sort_unstable();
    assert_eq!(kinds, (1..=17).collect::<Vec<u8>>(), "kind の集合が 1..=17 でない");
}

#[test]
fn large_u64_and_u32_extremes_survive_ndjson() {
    // 2^53 + 1 は f64 で表現できない。10 進整数のまま戻ることを固定する。
    let f = Frame::Prefill {
        session: u32::MAX,
        prompt_tokens: u32::MAX,
        ns: 9_007_199_254_740_993,
        tokens: vec![u32::MAX, 0],
    };
    let line = frame_to_ndjson(&f);
    assert!(line.contains("\"ns\":9007199254740993"), "ns が 10 進整数でない: {line}");
    assert_eq!(parse_frame_line(&line).expect("parse"), f);

    let f = Frame::Step { width: u32::MAX, ns: u64::MAX };
    let line = frame_to_ndjson(&f);
    assert!(line.contains("\"ns\":18446744073709551615"), "u64::MAX が壊れた: {line}");
    assert_eq!(parse_frame_line(&line).expect("parse"), f);
    assert_eq!(Frame::decode(&f.encode()).expect("decode"), f);
}

#[test]
fn non_finite_floats_are_handled_without_panic() {
    // f32 -> f16: NaN は NaN、Inf は Inf のビットになる。
    let nan_bits = f32_to_f16_bits(f32::NAN);
    assert_eq!(nan_bits & 0x7c00, 0x7c00, "NaN が f16 の Inf/NaN 指数でない");
    assert_ne!(nan_bits & 0x03ff, 0, "NaN の仮数ビットが 0 (Inf になった)");
    assert!(f16_bits_to_f32(nan_bits).is_nan());
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
    assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);

    // 役割活性: NaN / Inf は 0 に落ち、有限値だけが層内最大で正規化される。
    let n = normalize_roles([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, 2.0]);
    assert_eq!(n, [0.0, 0.0, 0.0, 0.5, 1.0]);
    assert!(n.iter().all(|v| v.is_finite()));

    let f = role_act_frame(5, [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, 2.0]);
    let line = frame_to_ndjson(&f);
    assert_one_line(&line);
    assert_eq!(parse_frame_line(&line).expect("parse"), f);
    assert_eq!(Frame::decode(&f.encode()).expect("decode"), f);

    // 層活性: 非有限値は選ばず、送る値は必ず有限の f16。
    let x = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0, -4.0, 2.0];
    let mut scratch = Vec::new();
    let f = layer_act_frame(3, &x, 64, &mut scratch);
    match &f {
        Frame::LayerAct { layer, idx, val } => {
            assert_eq!(*layer, 3);
            assert_eq!(idx, &vec![4, 5, 6], "非有限値/0 を送っている: {idx:?}");
            assert_eq!(val.len(), idx.len());
            for &b in val {
                assert_ne!(b & 0x7c00, 0x7c00, "層活性に NaN/Inf の f16 が混じった: {b:#06x}");
                assert!(f16_bits_to_f32(b).is_finite());
                assert!(b != 0, "値 0 の帯を送っている");
            }
            assert_eq!(f16_bits_to_f32(val[0]), 0.25);
            assert_eq!(f16_bits_to_f32(val[1]), 1.0);
            assert_eq!(f16_bits_to_f32(val[2]), 0.5);
        }
        other => panic!("LayerAct でない: {other:?}"),
    }
    let line = frame_to_ndjson(&f);
    assert_eq!(parse_frame_line(&line).expect("parse"), f);

    // ルータ重み: NaN / Inf でも panic せず、f16 ビットのまま往復する。
    let f = router_topk_frame(11, &[0, 1, 2, 3], &[f32::NAN, f32::INFINITY, 0.5, f32::NEG_INFINITY]);
    match &f {
        Frame::RouterTopK { experts, weights, .. } => {
            assert_eq!(experts.len(), weights.len());
            assert_eq!(weights.len(), 4);
        }
        other => panic!("RouterTopK でない: {other:?}"),
    }
    let line = frame_to_ndjson(&f);
    assert_one_line(&line);
    assert_eq!(parse_frame_line(&line).expect("parse"), f);
    assert_eq!(Frame::decode(&f.encode()).expect("decode"), f);

    // rms は非有限入力でも panic しない (NaN / Inf をそのまま返す)。
    assert_eq!(rms(&[]), 0.0);
    assert!(rms(&[f32::NAN]).is_nan());
    assert!(rms(&[f32::INFINITY]).is_infinite());
}

#[test]
fn empty_and_max_length_payloads_roundtrip() {
    let empties = vec![
        Frame::Prefill { session: 0, prompt_tokens: 0, ns: 0, tokens: vec![] },
        Frame::OpSummary { ops: vec![] },
        Frame::KvUsage { busy: vec![], t_lens: vec![] },
        Frame::TopK { session: 0, chosen: 0, entropy_f16: 0, entries: vec![] },
        Frame::LayerRun { layer: 0, ops: vec![] },
        Frame::LayerAct { layer: 0, idx: vec![], val: vec![] },
        Frame::ExpertResidency { layer: 0, in_vram: vec![] },
        Frame::RouterTopK { layer: 0, experts: vec![], weights: vec![] },
        Frame::ExpertSkip { layer: 0, experts: vec![] },
    ];
    for f in &empties {
        let line = frame_to_ndjson(f);
        assert!(line.contains("[]"), "空配列が [] でない: {line}");
        assert_eq!(parse_frame_line(&line).expect("parse"), *f);
        assert_eq!(Frame::decode(&f.encode()).expect("decode"), *f);
    }

    // u16::MAX バイトの文字列 (バイナリの長さ varint が 3 バイトになる)。
    let long = "a".repeat(u16::MAX as usize);
    let f = Frame::ServerInfo {
        model: long.clone(),
        model_id: String::new(),
        quant: "\u{1F600}".repeat(1_000),
        slots: 0,
        context: u32::MAX,
        layers: u32::MAX,
    };
    let line = frame_to_ndjson(&f);
    assert_one_line(&line);
    assert_eq!(parse_frame_line(&line).expect("parse"), f);
    assert_eq!(Frame::decode(&f.encode()).expect("decode"), f);

    // 大きな index 列 (count varint) も往復する。
    let tokens: Vec<u32> = (0..4_096u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let f = Frame::Prefill { session: 9, prompt_tokens: 4_096, ns: 1, tokens };
    let line = frame_to_ndjson(&f);
    assert_eq!(parse_frame_line(&line).expect("parse"), f);
    assert_eq!(Frame::decode(&f.encode()).expect("decode"), f);
}

#[test]
fn unknown_extra_fields_are_ignored_but_unknown_kind_is_rejected() {
    // 前方互換: 未知のフィールド (将来のスキーマ版を含む) は無視する。
    let line = r#"{"kind":"gap","lost":7,"version":99,"extra":{"a":[1,2,3]},"note":null,"flag":true}"#;
    assert_eq!(parse_frame_line(line).expect("extra fields"), Frame::Gap { lost: 7 });

    // 未知の kind は説明付きで拒否する。
    let err = parse_frame_line(r#"{"kind":"steer","epoch":1}"#).unwrap_err();
    assert!(err.contains("unknown kind"), "未知 kind のエラーが不明瞭: {err}");
    assert!(err.contains("steer"), "未知 kind 名がエラーに無い: {err}");

    // kind 名 <-> バイトは 1..=17 で全単射。
    let mut names = Vec::new();
    for k in 1..=17u8 {
        let name = ndjson_kind_name(k).unwrap_or_else(|| panic!("kind {k} の名前が無い"));
        assert_eq!(ndjson_kind_from_name(name), Some(k), "kind 名 {name} が戻らない");
        names.push(name);
    }
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 17, "kind 名が重複している");
    assert_eq!(ndjson_kind_name(0), None);
    assert_eq!(ndjson_kind_name(18), None);
    assert_eq!(ndjson_kind_from_name("unknown"), None);
}

#[test]
fn corrupt_json_is_rejected_with_descriptive_error() {
    let mut deep = String::from(r#"{"kind":"gap","lost":1,"x":"#);
    deep.push_str(&"[".repeat(100));
    deep.push('0');
    deep.push_str(&"]".repeat(100));
    deep.push('}');

    let corrupt: Vec<&str> = vec![
        "",
        "   ",
        "{}",                                            // kind 欠落
        "{\"kind\":123}",                                // kind が文字列でない
        "{\"kind\":\"nope\"}",                           // 未知 kind
        "{\"kind\":\"gap\",\"lost\":01}",                // 先頭ゼロ (不正 JSON)
        "{\"kind\":\"gap\",\"lost\":007}",               // 先頭ゼロ (不正 JSON)
        "{\"kind\":\"gap\",\"lost\":1.0}",               // 整数でない
        "{\"kind\":\"gap\",\"lost\":1e3}",               // 整数でない
        "{\"kind\":\"gap\",\"lost\":-1}",                // 負数
        "{\"kind\":\"gap\",\"lost\":\"3\"}",             // 型違い
        "{\"kind\":\"gap\",\"lost\":4294967296}",        // u32 範囲外
        "{\"kind\":\"gap\",\"lost\":1} extra",           // 末尾余分バイト
        "{\"kind\":\"gap\",\"lost\":1",                  // 切り詰め
        "[1,2,3]",                                       // オブジェクトでない
        "{\"kind\":\"token\",\"session\":1}",            // フィールド欠落
        "{\"kind\":\"gap\",\"lost\":1,}",                // 末尾カンマ
        "{\"kind\":\"gap\"\"lost\":1}",                  // カンマ欠落
        "{\"kind\":\"gap\",\"lost\":1,\"x\":\"\\q\"}",   // 不正エスケープ
        "{\"kind\":\"gap\",\"lost\":1,\"x\":\"\\ud800\"}", // 孤立サロゲート
        "{\"kind\":\"gap\",\"lost\":1,\"x\":\"\u{0001}\"}", // 生の制御文字
    ];

    for line in corrupt {
        let err = parse_frame_line(line)
            .err()
            .unwrap_or_else(|| panic!("壊れた入力が受理された: {line:?}"));
        assert!(!err.is_empty(), "空のエラーメッセージ: {line:?}");
    }

    // 先頭ゼロの数値は「数値として不正」と説明する (汎用の型エラーではない)。
    for line in [r#"{"kind":"gap","lost":01}"#, r#"{"kind":"gap","lost":007}"#] {
        let err = parse_frame_line(line).unwrap_err();
        assert!(err.contains("invalid number"), "先頭ゼロの説明が不明瞭: {err}");
    }

    // 深すぎる入れ子も panic せず拒否する。
    assert!(parse_frame_line(&deep).is_err(), "深すぎる入れ子が通った");
}

#[test]
fn binary_schema_version_is_enforced() {
    assert_eq!(VERSION, 1, "ワイヤのスキーマ版が 1 でない");
    let good = Frame::Gap { lost: 1 }.encode();
    assert_eq!(&good[..4], &MAGIC);
    assert_eq!(good[4], VERSION);

    // version は 1 以外の全 255 値を拒否する。
    for v in 0u8..=255 {
        if v == VERSION {
            continue;
        }
        let mut b = good.clone();
        b[4] = v;
        let err = Frame::decode(&b).unwrap_err();
        assert!(err.contains("unsupported version"), "version {v} の拒否が不明瞭: {err}");
    }

    // magic は 1 バイトでも違えば拒否する。
    for i in 0..4 {
        let mut b = good.clone();
        b[i] ^= 0xff;
        assert!(Frame::decode(&b).is_err(), "magic バイト {i} の破壊が通った");
    }

    // 6 バイト未満のヘッダと末尾の余分バイトを拒否する。
    for n in 0..6 {
        assert!(Frame::decode(&good[..n]).is_err(), "ヘッダ {n} バイトが通った");
    }
    let mut extra = good.clone();
    extra.push(0);
    let err = Frame::decode(&extra).unwrap_err();
    assert!(err.contains("trailing"), "末尾余分バイトの拒否が不明瞭: {err}");
}

#[test]
fn corrupt_lines_do_not_poison_following_frames() {
    let frames = vec![
        Frame::Gap { lost: 1 },
        Frame::Token { session: 2, token: 3, pos: 4 },
        Frame::SessionDone { session: 2, reason: denno_telemetry::done_reason::END_TURN, output_tokens: 5 },
    ];
    let mut text = String::new();
    text.push_str(&frame_to_ndjson(&frames[0]));
    text.push('\n');
    text.push_str("{not json}\n");                       // 2: 壊れた JSON
    text.push_str(&frame_to_ndjson(&frames[1]));
    text.push('\n');
    text.push_str("{\"kind\":\"token\",\"session\":2,\"token\":");  // 4: 切り詰め
    text.push('\n');
    text.push_str("   \n");                              // 5: 空行 (スキップ)
    text.push_str("{\"kind\":\"future_frame\",\"x\":1}\n"); // 6: 未知 kind
    text.push_str(&frame_to_ndjson(&frames[2]));
    text.push('\n');

    let (got, errors) = read_frames_ndjson(BufReader::new(Cursor::new(text)));
    assert_eq!(got, frames, "壊れた行が後続のフレームを汚染した");
    assert_eq!(errors.len(), 3, "壊れた行の数が違う: {errors:?}");
    assert_eq!(errors.iter().map(|e| e.line).collect::<Vec<_>>(), vec![2, 4, 6]);
    for e in &errors {
        assert!(!e.message.is_empty());
    }
    assert!(errors[2].message.contains("unknown kind"), "未知 kind の説明が無い: {}", errors[2]);

    // write_frames_ndjson の往復も同じフレーム列を保つ。
    let mut out = Vec::new();
    assert_eq!(write_frames_ndjson(&mut out, &frames).expect("write"), frames.len());
    let (got, errors) = read_frames_ndjson(BufReader::new(Cursor::new(out)));
    assert_eq!(got, frames);
    assert!(errors.is_empty());
}
