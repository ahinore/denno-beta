//! task 2426: denno-telemetry のバイナリワイヤ / NDJSON ワイヤの
//! パリティ・切り詰め・ファズ境界の監査。
//!
//! 固定する契約 (すべて公開 API だけで検証する):
//!
//! 1. **全 17 variant の等価往復**: 極値 (`0` / `u32::MAX` / `u64::MAX` /
//!    f16 の NaN・Inf・-0) を入れても
//!    `Frame -> binary -> Frame -> NDJSON -> Frame -> binary` が
//!    バイト一致・構造一致で戻る。
//! 2. **長い UTF-8**: 4 バイト varint の長さ前置きを跨ぐ 10 万バイト級の
//!    文字列と、制御文字・引用符・サロゲート域外の文字が両ワイヤで無損失。
//! 3. **空バッチ**: コレクションを持つ variant が空配列でも往復し、
//!    NDJSON は `[]` を書く。
//! 4. **varint 境界**: 1/2/3/5 バイトの境界値が u32 / u64 の両方で無損失。
//! 5. **壊れたバイナリの決定的エラー**: 全 variant の全切り詰め prefix・
//!    magic/version/kind 破壊・過大 count が毎回同じ文字列で `Err`。
//! 6. **壊れた NDJSON の決定的エラー**: 行番号 (1 始まり・空行も数える) が
//!    安定し、同じ入力から同じ `(frames, errors)` が出る。
//! 7. **層番号の範囲**: binary と NDJSON が同じく u16 超を拒否する
//!    (旧 binary は `as u16` で黙って切り捨てていた。task 2426 で修正)。
//! 8. **非正規 bool の正規化**: busy のバイト 2 は `true` に落ち、
//!    再 encode で 1 になる (一度で正規形に収束する)。
//!
//! 「panic しない」は catch_unwind を使わず、素で呼んでテストが落ちない
//! ことで検証する (既存 `codec_robustness.rs` と同じ方針)。

use std::collections::BTreeSet;
use std::io::Cursor;

use denno_telemetry::{
    f16_bits_to_f32, f32_to_f16_bits, frame_to_ndjson, get_varint_u32, kind, parse_frame_line,
    put_varint_u32, read_frames_ndjson, Frame, MAGIC, VERSION,
};

// ---------- ヘルパ ----------

/// 極値入りの全 17 variant (並列配列の長さは正規化済み)。
fn extreme_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: String::new(),
            model_id: "a/b".into(),
            quant: "IQ3_XXS".into(),
            slots: 0,
            context: u32::MAX,
            layers: u32::MAX,
        },
        Frame::SessionAdmit {
            session: 0,
            slot: u32::MAX,
            prompt_tokens: 0,
        },
        Frame::SessionDone {
            session: u32::MAX,
            reason: 0,
            output_tokens: 0,
        },
        Frame::SessionDone {
            session: 0,
            reason: u8::MAX,
            output_tokens: u32::MAX,
        },
        Frame::Prefill {
            session: u32::MAX,
            prompt_tokens: 0,
            ns: u64::MAX,
            tokens: vec![0, u32::MAX],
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
        Frame::Step {
            width: 0,
            ns: u64::MAX,
        },
        Frame::OpSummary {
            ops: vec![(0, 0), (255, u64::MAX), (31, 1)],
        },
        Frame::KvUsage {
            busy: vec![false, true, false],
            t_lens: vec![0, u32::MAX, 1],
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TopK {
            session: u32::MAX,
            chosen: 0,
            entropy_f16: 0xffff,
            entries: vec![(0, 0x0000), (u32::MAX, 0xffff)],
        },
        Frame::LayerRun {
            layer: u16::MAX,
            ops: vec![(7, u64::MAX), (0, 0)],
        },
        Frame::LayerAct {
            layer: 0,
            idx: vec![u32::MAX, 0],
            val: vec![0x7c00, 0x8000],
        },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: 0x7c00,
            gdn: 0xfc00,
            router: 0x7e00,
            shex: 0xffff,
            ple: 0x8000,
        },
        Frame::ExpertResidency {
            layer: u16::MAX,
            in_vram: vec![0, u16::MAX],
        },
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: 0,
            ram_experts: u32::MAX,
            ssd_reads: 0,
        },
        Frame::RouterTopK {
            layer: 0,
            experts: vec![u16::MAX, 0],
            weights: vec![0x3c00, 0xfc00],
        },
        Frame::ExpertSkip {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
        },
    ]
}

/// 正規化済みフレームが両ワイヤで完全一致して戻ることを検査する。
fn assert_wire_parity(f: &Frame) {
    let bin = f.encode();
    let dec = Frame::decode(&bin)
        .unwrap_or_else(|e| panic!("binary decode failed ({e}): {}", frame_to_ndjson(f)));
    assert_eq!(&dec, f, "binary roundtrip mismatch: {}", frame_to_ndjson(f));
    assert_eq!(
        dec.encode(),
        bin,
        "binary re-encode is not stable: {}",
        frame_to_ndjson(f)
    );

    let line = frame_to_ndjson(f);
    assert!(
        !line.contains('\n'),
        "NDJSON must be one physical line: {line}"
    );
    assert!(!line.contains('\r'), "NDJSON must not contain CR: {line}");
    let from_line =
        parse_frame_line(&line).unwrap_or_else(|e| panic!("ndjson parse failed ({e}): {line}"));
    assert_eq!(&from_line, f, "ndjson roundtrip mismatch: {line}");
    assert_eq!(
        from_line.encode(),
        bin,
        "ndjson -> binary bytes differ: {line}"
    );
    assert_eq!(
        frame_to_ndjson(&from_line),
        line,
        "ndjson re-encode is not stable: {line}"
    );
}

fn with_header(k: u8, payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(6 + payload.len());
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    v.push(k);
    v.extend_from_slice(payload);
    v
}

// ---------- 1. 全 variant の極値往復 ----------

#[test]
fn extreme_values_roundtrip_identically_on_both_wires() {
    let frames = extreme_frames();
    // 全 17 kind が揃っていること (追加漏れを検出する)。
    let kinds: BTreeSet<u8> = frames.iter().map(Frame::kind).collect();
    assert_eq!(kinds.len(), 17, "全 17 variant を網羅していない: {kinds:?}");
    for f in &frames {
        assert_wire_parity(f);
    }
}

// ---------- 2. f16 の非有限ビット (NaN / Inf / -0) ----------

#[test]
fn f16_nan_inf_and_negative_zero_bits_survive_both_wires() {
    let values = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0f32,
        0.0f32,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ];
    let bits: Vec<u16> = values.iter().map(|v| f32_to_f16_bits(*v)).collect();

    // f16 のビット列そのものはワイヤ上 u16。NaN/Inf/-0 が丸められない。
    let f = Frame::LayerAct {
        layer: 7,
        idx: (0..bits.len() as u32).collect(),
        val: bits.clone(),
    };
    assert_wire_parity(&f);
    let back = Frame::decode(&f.encode()).unwrap();
    let Frame::LayerAct { val, .. } = back else {
        panic!("variant changed")
    };
    assert_eq!(val, bits, "f16 ビットがワイヤで変わった");

    // 代表値の意味も保たれる。
    assert!(f16_bits_to_f32(bits[0]).is_nan());
    assert!(f16_bits_to_f32(bits[1]).is_nan());
    assert_eq!(f16_bits_to_f32(bits[2]), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(bits[3]), f32::NEG_INFINITY);
    assert_eq!(f16_bits_to_f32(bits[4]).to_bits(), (-0.0f32).to_bits());

    // RoleAct / TopK の f16 フィールドも同じビットを保持する。
    assert_wire_parity(&Frame::RoleAct {
        layer: 1,
        attn: bits[0],
        gdn: bits[2],
        router: bits[3],
        shex: bits[4],
        ple: bits[5],
    });
    assert_wire_parity(&Frame::TopK {
        session: 1,
        chosen: 0,
        entropy_f16: bits[1],
        entries: bits
            .iter()
            .enumerate()
            .map(|(i, b)| (i as u32, *b))
            .collect(),
    });
}

// ---------- 3. 長い UTF-8 文字列 ----------

#[test]
fn long_utf8_strings_roundtrip_and_use_byte_length_prefix() {
    // 3 バイト / 4 バイト文字、制御文字、引用符、バックスラッシュを混ぜる。
    let unit = "日本語テレメトリ🚀é\"\\\n\t\u{0001}\u{2028}";
    let mut model = String::new();
    while model.len() < 100_000 {
        model.push_str(unit);
    }
    let bytes_len = model.len();
    assert!(
        bytes_len > 0xffff,
        "3 バイト varint の境界を跨ぐ長さにする: {bytes_len}"
    );

    let f = Frame::ServerInfo {
        model: model.clone(),
        model_id: "🚀/モデル".into(),
        quant: "Q4_K_M".into(),
        slots: 1,
        context: 131072,
        layers: 48,
    };
    assert_wire_parity(&f);

    // バイナリの長さ前置きは **バイト数** (文字数ではない)。
    let bin = f.encode();
    let (n, used) = get_varint_u32(&bin[6..]).unwrap();
    assert_eq!(n as usize, bytes_len, "長さ前置きがバイト数でない");
    assert!(used >= 3, "10 万バイトは 3 バイト varint 以上: used={used}");

    // NDJSON は 1 行のまま (改行・制御文字はエスケープされる)。
    let line = frame_to_ndjson(&f);
    assert_eq!(line.lines().count(), 1);
    assert!(
        !line.as_bytes().iter().any(|b| *b < 0x20),
        "生の制御バイトが残っている"
    );

    // 空文字列も往復する。
    assert_wire_parity(&Frame::ServerInfo {
        model: String::new(),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    });
}

// ---------- 4. 空バッチ ----------

#[test]
fn empty_batches_roundtrip_and_serialize_as_empty_arrays() {
    let frames = vec![
        Frame::Prefill {
            session: 1,
            prompt_tokens: 0,
            ns: 0,
            tokens: vec![],
        },
        Frame::OpSummary { ops: vec![] },
        Frame::KvUsage {
            busy: vec![],
            t_lens: vec![],
        },
        Frame::TopK {
            session: 1,
            chosen: 0,
            entropy_f16: 0,
            entries: vec![],
        },
        Frame::LayerRun {
            layer: 0,
            ops: vec![],
        },
        Frame::LayerAct {
            layer: 0,
            idx: vec![],
            val: vec![],
        },
        Frame::ExpertResidency {
            layer: 0,
            in_vram: vec![],
        },
        Frame::RouterTopK {
            layer: 0,
            experts: vec![],
            weights: vec![],
        },
        Frame::ExpertSkip {
            layer: 0,
            experts: vec![],
        },
    ];
    for f in &frames {
        assert_wire_parity(f);
        let line = frame_to_ndjson(f);
        assert!(line.contains("[]"), "空配列が [] で書かれていない: {line}");
        // ヘッダ 6 バイト + 小さな payload に収まる (空配列で膨らまない)。
        assert!(
            f.encode().len() <= 24,
            "空バッチのバイナリが大きすぎる: {} bytes",
            f.encode().len()
        );
    }
}

// ---------- 5. varint 境界 ----------

#[test]
fn varint_boundaries_roundtrip_for_u32_and_u64_fields() {
    let u32_vals: [u32; 10] = [
        0,
        1,
        0x7f,
        0x80,
        0x3fff,
        0x4000,
        0x1f_ffff,
        0x20_0000,
        0x7fff_ffff,
        u32::MAX,
    ];
    for v in u32_vals {
        assert_wire_parity(&Frame::Token {
            session: v,
            token: v,
            pos: v,
        });
        assert_wire_parity(&Frame::Gap { lost: v });
        assert_wire_parity(&Frame::TierStats {
            vram_used_mb: v,
            vram_total_mb: v,
            ram_experts: v,
            ssd_reads: v,
        });
    }

    let u64_vals: [u64; 9] = [
        0,
        0x7f,
        0x80,
        0x3fff,
        0x4000,
        u32::MAX as u64,
        u32::MAX as u64 + 1,
        1 << 63,
        u64::MAX,
    ];
    for ns in u64_vals {
        assert_wire_parity(&Frame::Step { width: 1, ns });
        assert_wire_parity(&Frame::Prefill {
            session: 1,
            prompt_tokens: 1,
            ns,
            tokens: vec![0],
        });
        assert_wire_parity(&Frame::OpSummary { ops: vec![(0, ns)] });
        assert_wire_parity(&Frame::LayerRun {
            layer: 0,
            ops: vec![(0, ns)],
        });
    }
}

// ---------- 6. 壊れたバイナリの決定的エラー ----------

#[test]
fn corrupt_binary_errors_are_deterministic_and_positioned() {
    let frames = extreme_frames();
    let mut messages = BTreeSet::new();
    let mut checked = 0usize;

    for f in &frames {
        let bin = f.encode();
        // 全切り詰め prefix は Err。同じ prefix を 2 回 decode しても同じ文字列。
        for cut in 0..bin.len() {
            let a = Frame::decode(&bin[..cut]).expect_err("切り詰め prefix が通った");
            let b = Frame::decode(&bin[..cut]).expect_err("2 回目で挙動が変わった");
            assert_eq!(a, b, "同じ入力でエラー文字列が揺れた (cut={cut})");
            assert!(!a.is_empty(), "空のエラーメッセージ");
            messages.insert(a);
            checked += 1;
        }
        // 末尾に 1 バイト足すと必ず Err (余剰バイト)。
        let mut long = bin.clone();
        long.push(0);
        let e = Frame::decode(&long).expect_err("末尾の余剰バイトが通った");
        assert!(
            e.contains("trailing bytes"),
            "余剰バイトのエラーが位置情報を持たない: {e}"
        );
        assert_eq!(Frame::decode(&long).unwrap_err(), e);
    }
    assert!(checked > 100, "切り詰め検査の本数が少なすぎる: {checked}");
    assert!(
        messages.len() > 10,
        "エラーが 1 種類に潰れている: {}",
        messages.len()
    );

    // ヘッダ破壊は全 kind で同じ経路 (magic / version / kind)。
    for f in &frames {
        let mut bin = f.encode();
        for i in 0..4 {
            bin[i] ^= 0xff;
            let e = Frame::decode(&bin).expect_err("magic 破壊が通った");
            assert_eq!(e, "bad magic");
            bin[i] ^= 0xff;
        }
        let mut bad_ver = bin.clone();
        bad_ver[4] = VERSION.wrapping_add(1);
        assert_eq!(
            Frame::decode(&bad_ver).unwrap_err(),
            format!("unsupported version: {}", VERSION.wrapping_add(1))
        );

        let mut bad_kind = bin.clone();
        bad_kind[5] = 0;
        assert_eq!(Frame::decode(&bad_kind).unwrap_err(), "unknown kind: 0");
        bad_kind[5] = 18;
        assert_eq!(Frame::decode(&bad_kind).unwrap_err(), "unknown kind: 18");
        bad_kind[5] = 255;
        assert_eq!(Frame::decode(&bad_kind).unwrap_err(), "unknown kind: 255");
    }
}

#[test]
fn oversized_counts_are_rejected_before_allocation_and_deterministically() {
    // Prefill: session, prompt_tokens, ns=0, その後に count=u32::MAX。
    let mut payload = Vec::new();
    put_varint_u32(&mut payload, 1);
    put_varint_u32(&mut payload, 1);
    put_varint_u32(&mut payload, 0);
    put_varint_u32(&mut payload, u32::MAX);
    let buf = with_header(kind::PREFILL, &payload);
    let e = Frame::decode(&buf).expect_err("過大 count が通った");
    assert!(e.contains("大きすぎる"), "過大 count のエラーが想定外: {e}");
    assert_eq!(Frame::decode(&buf).unwrap_err(), e);

    // 残りバイト数ちょうどの count でも、要素が読めなければ Err。
    // KvUsage: count=1, busy=1, t_len が継続ビットだけ (0x80) で終わる。
    let buf = with_header(kind::KV_USAGE, &[1, 1, 0x80]);
    let e = Frame::decode(&buf).expect_err("要素欠落が通った");
    assert_eq!(e, "varint truncated", "切り詰めのエラーが想定外: {e}");
    assert_eq!(Frame::decode(&buf).unwrap_err(), e);
}

// ---------- 7. 壊れた NDJSON の決定的エラー ----------

#[test]
fn corrupt_ndjson_stream_reports_stable_1based_line_numbers() {
    let ok_token = frame_to_ndjson(&Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    });
    let ok_gap = frame_to_ndjson(&Frame::Gap { lost: 9 });
    let ok_step = frame_to_ndjson(&Frame::Step { width: 1, ns: 5 });
    let truncated = &ok_token[..ok_token.len() - 1];

    let lines = [
        ok_token.as_str(),                                            // 1: 有効
        "",                                                           // 2: 空行 (数える)
        "   ",                                                        // 3: 空白のみ (数える)
        "{",                                                          // 4: 壊れた JSON
        ok_gap.as_str(),                                              // 5: 有効
        r#"{"kind":"token","session":1,"token":2}"#,                  // 6: フィールド欠落
        truncated,                                                    // 7: 切り詰め
        r#"{"kind":"token","session":1,"token":2,"pos":3}x"#,         // 8: 末尾ゴミ
        r#"{"kind":"token","session":-1,"token":2,"pos":3}"#,         // 9: 負数
        r#"{"kind":"token","session":4294967296,"token":2,"pos":3}"#, // 10: u32 超
        r#"{"kind":"nope","x":1}"#,                                   // 11: 未知 kind
        ok_step.as_str(),                                             // 12: 有効
    ];
    let stream = format!("{}\n", lines.join("\n"));

    let (frames, errors) = read_frames_ndjson(Cursor::new(stream.as_bytes()));
    let (frames2, errors2) = read_frames_ndjson(Cursor::new(stream.as_bytes()));
    assert_eq!(frames, frames2, "同じ入力で有効フレームが揺れた");
    assert_eq!(errors, errors2, "同じ入力でエラーが揺れた");

    assert_eq!(
        frames,
        vec![
            Frame::Token {
                session: 1,
                token: 2,
                pos: 3
            },
            Frame::Gap { lost: 9 },
            Frame::Step { width: 1, ns: 5 },
        ]
    );
    let got: Vec<u64> = errors.iter().map(|e| e.line).collect();
    assert_eq!(
        got,
        vec![4, 6, 7, 8, 9, 10, 11],
        "行番号 (1 始まり) がずれた: {errors:?}"
    );
    for e in &errors {
        assert!(!e.message.is_empty());
        assert!(!e.message.contains('\n'));
        // Display は "line N: message" 形式で固定。
        assert_eq!(e.to_string(), format!("line {}: {}", e.line, e.message));
    }
    // 過大な整数は u32 として弾かれる (binary 側にこの形は無い)。
    assert!(errors
        .iter()
        .any(|e| e.line == 10 && e.message.contains("overflows u32")));
    assert!(errors
        .iter()
        .any(|e| e.line == 11 && e.message.contains("unknown kind")));

    // 空ストリームは何も返さない。
    let (f, e) = read_frames_ndjson(Cursor::new(&b""[..]));
    assert!(f.is_empty() && e.is_empty());
    // 改行のみのストリームも同様。
    let (f, e) = read_frames_ndjson(Cursor::new(&b"\n\n\r\n"[..]));
    assert!(f.is_empty() && e.is_empty());
}

// ---------- 8. 層番号の範囲パリティ (監査で見つけた非対称の修正) ----------

#[test]
fn layer_out_of_u16_range_is_rejected_by_both_wires() {
    // 層番号を持つ 6 kind。binary は varint の u32 を読むので、範囲検査が
    // 無いと `as u16` で黙って切り捨てていた (70000 -> 4464)。
    for layer in [65536u32, 70000, u32::MAX] {
        let mut run = Vec::new();
        put_varint_u32(&mut run, layer);
        put_varint_u32(&mut run, 0);
        let cases: Vec<(u8, Vec<u8>)> = vec![
            (kind::LAYER_RUN, run.clone()),
            (kind::LAYER_ACT, run.clone()),
            (kind::EXPERT_RESIDENCY, run.clone()),
            (kind::ROUTER_TOPK, run.clone()),
            (kind::EXPERT_SKIP, run.clone()),
            (kind::ROLE_ACT, {
                let mut p = Vec::new();
                put_varint_u32(&mut p, layer);
                p.extend_from_slice(&[0u8; 10]);
                p
            }),
        ];
        for (k, payload) in cases {
            let buf = with_header(k, &payload);
            let e = match Frame::decode(&buf) {
                Ok(f) => panic!("layer={layer} kind={k} が切り捨てで通った: {f:?}"),
                Err(e) => e,
            };
            assert!(
                e.contains("u16"),
                "layer={layer} kind={k} のエラーが範囲外を示さない: {e}"
            );
            assert_eq!(
                Frame::decode(&buf).unwrap_err(),
                e,
                "同じ入力でエラーが揺れた"
            );
        }
    }

    // u16::MAX は有効 (過剰に拒否していない)。
    assert_wire_parity(&Frame::LayerRun {
        layer: u16::MAX,
        ops: vec![],
    });
    assert_wire_parity(&Frame::LayerAct {
        layer: u16::MAX,
        idx: vec![],
        val: vec![],
    });
    assert_wire_parity(&Frame::RoleAct {
        layer: u16::MAX,
        attn: 0,
        gdn: 0,
        router: 0,
        shex: 0,
        ple: 0,
    });

    // NDJSON 側も同じ境界で拒否する (修正前から厳格だった側)。
    for line in [
        r#"{"kind":"layer_run","layer":65536,"ops":[]}"#,
        r#"{"kind":"layer_act","layer":70000,"idx":[],"val":[]}"#,
        r#"{"kind":"expert_skip","layer":4294967295,"experts":[]}"#,
    ] {
        let e = parse_frame_line(line).expect_err("NDJSON が u16 超の layer を通した");
        assert!(e.contains("overflows u16"), "想定外のエラー: {e}");
    }
}

// ---------- 9. 非正規 bool の正規化 ----------

#[test]
fn non_canonical_bool_bytes_canonicalize_in_one_round() {
    // KvUsage の busy は 1 バイト。0 以外は true として読み、再 encode は 1。
    let raw = with_header(kind::KV_USAGE, &[2, 2, 0, 5, 7]);
    let f = Frame::decode(&raw).expect("非正規 bool が読めない");
    assert_eq!(
        f,
        Frame::KvUsage {
            busy: vec![true, false],
            t_lens: vec![5, 7]
        }
    );
    let canonical = with_header(kind::KV_USAGE, &[2, 1, 0, 5, 7]);
    assert_eq!(f.encode(), canonical, "再 encode が正規形になっていない");
    // 正規形は不動点。
    let again = Frame::decode(&f.encode()).unwrap();
    assert_eq!(again, f);
    assert_eq!(again.encode(), f.encode());
}
