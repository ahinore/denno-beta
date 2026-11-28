//! task 2961: DNTL バイナリ <-> NDJSON の cross-format 等価性とセッション ID 監査。
//!
//! 検証すること (公開 API だけで完結する):
//!
//! 1. **全 17 kind の cross-format 往復**: 境界値 (`session = 0`、`u64::MAX`、
//!    空文字列、`u64` / `u32` / `u16` の端) を含むフレームを
//!    `Frame -> DNTL -> Frame -> NDJSON -> Frame` に通し、構造が完全一致し、
//!    再 encode もバイト一致することを固定する。
//! 2. **混在 NDJSON ストリーム**: 有効行と壊れた行 (空行・非 JSON・切り詰め・
//!    未知 kind) を混ぜても、有効フレームの順序と壊れた行の 1 始まり行番号が
//!    正確であること。
//! 3. **連結マルチセッション DNTL**: 複数セッションのフレームを連結した
//!    バイト列を `decode_prefix` で先頭から順に読み、順序・消費バイト数・
//!    壊れた末尾の報告が正確であること。
//! 4. **並列配列の正規化一致**: 長さの食い違う `KvUsage` / `LayerAct` /
//!    `RouterTopK` が DNTL と NDJSON で同じ構造になること (task 2961 で
//!    NDJSON 側を短い方に切り揃えて修正した食い違いの回帰)。

use std::io::{BufReader, Cursor};

use denno_telemetry::{
    frame_to_ndjson, parse_frame_line, read_frames_ndjson, write_frames_ndjson, Frame, NdjsonFrames,
    RESIDENCY_MAX,
};

/// 全 17 variant を、境界値を含めて網羅する。並列配列の長さは一致
/// (正規化済み) のフレームだけを使う。食い違いは専用テストで扱う。
fn boundary_frames() -> Vec<Frame> {
    let mut f = vec![
        // 1: 空文字列
        Frame::ServerInfo {
            model: String::new(),
            model_id: String::new(),
            quant: String::new(),
            slots: 0,
            context: 0,
            layers: 0,
        },
        // 2: 引用符・backslash・制御文字・非 ASCII
        Frame::ServerInfo {
            model: "日本語 \"quoted\" \\back\\slash\n\t\u{01}".into(),
            model_id: "Qwen/Qwen2.5-0.5B-Instruct".into(),
            quant: "fp32".into(),
            slots: u32::MAX,
            context: u32::MAX,
            layers: u32::MAX,
        },
        // 3-4: session = 0 / u32::MAX
        Frame::SessionAdmit { session: 0, slot: 0, prompt_tokens: 0 },
        Frame::SessionAdmit { session: u32::MAX, slot: u32::MAX, prompt_tokens: u32::MAX },
        Frame::SessionDone { session: 0, reason: 0, output_tokens: 0 },
        Frame::SessionDone { session: u32::MAX, reason: u8::MAX, output_tokens: u32::MAX },
        // 5-6: 空 token 列 / ns の端 (0 と u64::MAX)
        Frame::Prefill { session: 0, prompt_tokens: 0, ns: 0, tokens: Vec::new() },
        Frame::Prefill {
            session: u32::MAX,
            prompt_tokens: 1,
            ns: u64::MAX,
            tokens: vec![0, 1, u32::MAX],
        },
        Frame::Token { session: 0, token: 0, pos: 0 },
        Frame::Token { session: u32::MAX, token: u32::MAX, pos: u32::MAX },
        // 7: Step の時刻境界 (0 / u64::MAX)
        Frame::Step { width: 0, ns: 0 },
        Frame::Step { width: u32::MAX, ns: u64::MAX },
        Frame::OpSummary { ops: Vec::new() },
        Frame::OpSummary { ops: vec![(0, 0), (u8::MAX, u64::MAX)] },
        // 8: KV 使用状況 (空 / 端)
        Frame::KvUsage { busy: Vec::new(), t_lens: Vec::new() },
        Frame::KvUsage { busy: vec![true, false, true], t_lens: vec![0, u32::MAX, 1] },
        Frame::Gap { lost: 0 },
        Frame::Gap { lost: u32::MAX },
        // 9: top-k (空 / 端)
        Frame::TopK { session: 0, chosen: 0, entropy_f16: 0, entries: Vec::new() },
        Frame::TopK {
            session: u32::MAX,
            chosen: u32::MAX,
            entropy_f16: u16::MAX,
            entries: vec![(0, 0), (u32::MAX, u16::MAX)],
        },
        // 10: 層 run (空 / 端)
        Frame::LayerRun { layer: 0, ops: Vec::new() },
        Frame::LayerRun { layer: u16::MAX, ops: vec![(0, 0), (u8::MAX, u64::MAX)] },
        // 11: 層活性 (空 / 端)
        Frame::LayerAct { layer: 0, idx: Vec::new(), val: Vec::new() },
        Frame::LayerAct { layer: u16::MAX, idx: vec![0, u32::MAX], val: vec![0, u16::MAX] },
        // 12: 役割別活性 (全部 0 / 全部 u16::MAX)
        Frame::RoleAct { layer: 0, attn: 0, gdn: 0, router: 0, shex: 0, ple: 0 },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: u16::MAX,
            gdn: u16::MAX,
            router: u16::MAX,
            shex: u16::MAX,
            ple: u16::MAX,
        },
        // 13: expert 在庫 (空 / 上限本数)
        Frame::ExpertResidency { layer: 0, in_vram: Vec::new() },
        Frame::ExpertResidency {
            layer: u16::MAX,
            in_vram: (0..RESIDENCY_MAX as u16).collect(),
        },
        // 14: tier 統計 (0 / 端)
        Frame::TierStats { vram_used_mb: 0, vram_total_mb: 0, ram_experts: 0, ssd_reads: 0 },
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: u32::MAX,
            ram_experts: u32::MAX,
            ssd_reads: u32::MAX,
        },
        // 15: router top-k (空 / 端)
        Frame::RouterTopK { layer: 0, experts: Vec::new(), weights: Vec::new() },
        Frame::RouterTopK {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
            weights: vec![0, u16::MAX],
        },
        // 16: expert skip (空 / 端)
        Frame::ExpertSkip { layer: 0, experts: Vec::new() },
        Frame::ExpertSkip { layer: u16::MAX, experts: vec![0, u16::MAX] },
    ];
    // 17 kind を重複なく含むことを型で担保する (個数は下のテストで見る)。
    f.push(Frame::Gap { lost: 1 });
    f
}

// ---------- 1. 全 17 kind の cross-format 往復 ----------

#[test]
fn all_kinds_cross_format_roundtrip_is_exact() {
    let frames = boundary_frames();
    let kinds: std::collections::BTreeSet<u8> = frames.iter().map(Frame::kind).collect();
    assert_eq!(kinds.len(), 17, "全 17 kind を網羅していない: {kinds:?}");
    assert_eq!(kinds, (1u8..=17).collect(), "kind が 1..=17 でない");

    let mut ndjson_lines = Vec::new();
    for f in &frames {
        // DNTL: encode -> decode が構造一致。
        let bytes = f.encode();
        let from_dntl = Frame::decode(&bytes).expect("DNTL decode が失敗した");
        assert_eq!(&from_dntl, f, "DNTL 往復で構造が変わった: {f:?}");
        assert_eq!(from_dntl.encode(), bytes, "DNTL 再 encode がバイト一致しない: {f:?}");

        // DNTL で読んだフレームを NDJSON にして、もう一度読む。
        let line = frame_to_ndjson(&from_dntl);
        assert!(!line.contains('\n'), "NDJSON 1 行に改行が混ざった: {line}");
        let from_ndjson = parse_frame_line(&line).expect("NDJSON parse が失敗した");
        assert_eq!(&from_ndjson, f, "NDJSON 往復で構造が変わった: {f:?}");
        assert_eq!(
            from_ndjson.encode(),
            bytes,
            "NDJSON 経由の再 encode が DNTL と一致しない: {f:?}"
        );

        // NDJSON -> Frame -> DNTL -> Frame も一致 (逆方向)。
        let re_dntl = Frame::decode(&from_ndjson.encode()).expect("逆方向 DNTL decode");
        assert_eq!(&re_dntl, f, "逆方向の往復が崩れた: {f:?}");

        ndjson_lines.push(line);
    }

    // ストリームとしても同じ順序で戻る。
    let text = ndjson_lines.join("\n") + "\n";
    let (stream_frames, errors) = read_frames_ndjson(BufReader::new(Cursor::new(text.as_bytes())));
    assert!(errors.is_empty(), "有効な NDJSON でエラーが出た: {errors:?}");
    assert_eq!(stream_frames, frames, "NDJSON ストリームの順序・構造が変わった");

    // DNTL を連結して decode_prefix で読んでも同じ。
    let mut stream = Vec::new();
    for f in &frames {
        stream.extend_from_slice(&f.encode());
    }
    let mut got = Vec::new();
    let mut off = 0usize;
    while off < stream.len() {
        let (f, used) = Frame::decode_prefix(&stream[off..]).expect("decode_prefix が失敗した");
        assert!(used > 0, "消費バイト数が 0");
        got.push(f);
        off += used;
    }
    assert_eq!(off, stream.len(), "消費バイト数の合計が入力長と違う");
    assert_eq!(got, frames, "DNTL 連結ストリームの順序・構造が変わった");
}

// ---------- 2. 混在 NDJSON ストリームの順序とエラー行番号 ----------

#[test]
fn mixed_ndjson_stream_keeps_order_and_line_numbers() {
    let good = [
        Frame::Token { session: 0, token: 42, pos: 0 },
        Frame::Gap { lost: 3 },
        Frame::Step { width: 1, ns: u64::MAX },
        Frame::SessionDone { session: 0, reason: 1, output_tokens: 7 },
    ];
    // 1 始まりの行番号を固定する。空行 (2) はエラーにせず読み飛ばす。
    let l0 = frame_to_ndjson(&good[0]);
    let l1 = frame_to_ndjson(&good[1]);
    let l2 = frame_to_ndjson(&good[2]);
    let l3 = frame_to_ndjson(&good[3]);
    let lines: Vec<&str> = vec![
        &l0,
        "",                                              // 2: 空行 (skip)
        "not json",                                      // 3: 非 JSON
        &l1,
        "{\"kind\":\"token\",\"session\":1",             // 5: 切り詰め
        &l2,
        "{\"kind\":\"mystery\"}",                        // 7: 未知 kind
        &l3,
    ];
    let text = lines.join("\n") + "\n";

    let mut it = NdjsonFrames::new(BufReader::new(Cursor::new(text.as_bytes())));
    let mut frames = Vec::new();
    let mut errors = Vec::new();
    for item in it.by_ref() {
        match item {
            Ok(f) => frames.push(f),
            Err(e) => errors.push(e),
        }
    }
    assert_eq!(it.line_no(), 8, "読んだ行数が違う");
    assert_eq!(frames, good, "有効フレームの順序が崩れた");
    let err_lines: Vec<u64> = errors.iter().map(|e| e.line).collect();
    assert_eq!(err_lines, vec![3, 5, 7], "壊れた行の行番号が違う: {errors:?}");
    assert!(
        errors[1].message.contains("unexpected end of input"),
        "切り詰め行のエラーが想定外: {}",
        errors[1].message
    );
    assert!(
        errors[2].message.contains("unknown kind"),
        "未知 kind のエラーが想定外: {}",
        errors[2].message
    );

    // 書き出し側も行数・順序を保つ。
    let mut out = Vec::new();
    let n = write_frames_ndjson(&mut out, &good).expect("write が失敗した");
    assert_eq!(n, good.len());
    let text = String::from_utf8(out).unwrap();
    let again = text.lines().map(|l| parse_frame_line(l).unwrap()).collect::<Vec<_>>();
    assert_eq!(again, good, "write -> parse の順序・構造が変わった");
}

// ---------- 3. 連結マルチセッション DNTL の順序 ----------

#[test]
fn concatenated_multi_session_dntl_preserves_order_and_reports_corruption() {
    // session 0 と session u32::MAX を、同じ kind の並びで連結する。
    let session_a = vec![
        Frame::SessionAdmit { session: 0, slot: 0, prompt_tokens: 4 },
        Frame::Prefill { session: 0, prompt_tokens: 4, ns: 0, tokens: vec![1, 2, 3, 4] },
        Frame::Token { session: 0, token: 9, pos: 4 },
        Frame::SessionDone { session: 0, reason: 0, output_tokens: 1 },
    ];
    let session_b = vec![
        Frame::SessionAdmit { session: u32::MAX, slot: 3, prompt_tokens: 2 },
        Frame::Prefill { session: u32::MAX, prompt_tokens: 2, ns: u64::MAX, tokens: vec![0, u32::MAX] },
        Frame::Token { session: u32::MAX, token: u32::MAX, pos: u32::MAX },
        Frame::SessionDone { session: u32::MAX, reason: u8::MAX, output_tokens: u32::MAX },
    ];
    let all: Vec<Frame> = session_a.iter().chain(session_b.iter()).cloned().collect();

    let mut stream = Vec::new();
    for f in &all {
        stream.extend_from_slice(&f.encode());
    }

    // 先頭から順に読み、セッション ID の並びまで確認する。
    let mut got = Vec::new();
    let mut off = 0usize;
    while off < stream.len() {
        let (f, used) = Frame::decode_prefix(&stream[off..]).expect("decode_prefix が失敗した");
        got.push(f);
        off += used;
    }
    assert_eq!(off, stream.len());
    assert_eq!(got, all, "連結ストリームのフレーム順が崩れた");
    let sessions: Vec<u32> = got
        .iter()
        .map(|f| match f {
            Frame::SessionAdmit { session, .. }
            | Frame::Prefill { session, .. }
            | Frame::Token { session, .. }
            | Frame::SessionDone { session, .. } => *session,
            other => panic!("想定外の kind: {other:?}"),
        })
        .collect();
    assert_eq!(
        sessions,
        vec![0, 0, 0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        "セッション ID の並びが崩れた"
    );

    // 末尾に壊れたバイト列を足しても、その手前までは完全に復元できる。
    for tail in [
        b"DNTL".to_vec(),                     // ヘッダ不足
        b"DNTL\x01".to_vec(),                 // version のみ
        b"XXXX\x01\x05\x00".to_vec(),         // magic 破壊
        vec![0u8; 3],                         // 短すぎる
    ] {
        let mut bad = stream.clone();
        bad.extend_from_slice(&tail);
        let mut recovered = Vec::new();
        let mut o = 0usize;
        let mut err = None;
        while o < bad.len() {
            match Frame::decode_prefix(&bad[o..]) {
                Ok((f, used)) => {
                    recovered.push(f);
                    o += used;
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert_eq!(recovered, all, "壊れた末尾の手前の復元が崩れた (tail={tail:?})");
        assert!(err.is_some(), "壊れた末尾を黙って捨てた (tail={tail:?})");
    }

    // 最後のフレームを 1 バイト切り詰めると、その 1 枚は Err になり
    // 手前の 7 枚は残る (欠落を隠さない)。
    let last = all.last().unwrap().encode();
    let mut truncated = stream[..stream.len() - 1].to_vec();
    assert!(Frame::decode_prefix(&truncated[stream.len() - 1 - last.len()..]).is_err());
    // 先頭 7 枚は完全に読める。
    let mut o = 0usize;
    let mut n = 0;
    while o < truncated.len() {
        match Frame::decode_prefix(&truncated[o..]) {
            Ok((_, used)) => {
                o += used;
                n += 1;
            }
            Err(_) => break,
        }
    }
    assert_eq!(n, all.len() - 1, "切り詰め末尾の手前の枚数が違う");
    truncated.clear();
}

// ---------- 4. 並列配列の食い違い (cross-format の正規化一致) ----------

/// DNTL 経由の結果と NDJSON 経由の結果を比べる。
fn assert_formats_agree(f: &Frame) -> Frame {
    let via_dntl = Frame::decode(&f.encode()).expect("DNTL decode");
    let line = frame_to_ndjson(f);
    let via_ndjson = parse_frame_line(&line).expect("NDJSON parse");
    assert_eq!(via_dntl, via_ndjson, "形式で構造が食い違う: {f:?} / {line}");
    assert_eq!(
        via_ndjson.encode(),
        via_dntl.encode(),
        "形式で再 encode が食い違う: {f:?}"
    );
    via_dntl
}

#[test]
fn mismatched_parallel_arrays_agree_across_formats() {
    // KvUsage: busy 4 / t_lens 2 -> 2 本
    let f = Frame::KvUsage {
        busy: vec![true, false, true, true],
        t_lens: vec![10, 20],
    };
    assert_eq!(
        assert_formats_agree(&f),
        Frame::KvUsage { busy: vec![true, false], t_lens: vec![10, 20] }
    );
    let line = frame_to_ndjson(&f);
    assert!(line.contains("\"busy\":[true,false]"), "NDJSON が全長を書いた: {line}");
    assert!(line.contains("\"t_lens\":[10,20]"), "NDJSON が全長を書いた: {line}");

    // LayerAct: idx 2 / val 3 -> 2 本
    let f = Frame::LayerAct { layer: 1, idx: vec![5, 6], val: vec![1, 2, 3] };
    assert_eq!(
        assert_formats_agree(&f),
        Frame::LayerAct { layer: 1, idx: vec![5, 6], val: vec![1, 2] }
    );

    // RouterTopK: experts 3 / weights 1 -> 1 本
    let f = Frame::RouterTopK { layer: 2, experts: vec![1, 2, 3], weights: vec![0x3c00] };
    assert_eq!(
        assert_formats_agree(&f),
        Frame::RouterTopK { layer: 2, experts: vec![1], weights: vec![0x3c00] }
    );

    // 手書きの食い違い NDJSON も DNTL と同じ正規形に落ちる。
    let raw = r#"{"kind":"kv_usage","busy":[true,false,true],"t_lens":[7]}"#;
    let parsed = parse_frame_line(raw).expect("parse");
    assert_eq!(
        parsed,
        Frame::KvUsage { busy: vec![true], t_lens: vec![7] },
        "NDJSON の食い違いが DNTL と違う構造になった"
    );
    assert_eq!(parsed.encode(), Frame::decode(&parsed.encode()).unwrap().encode());
}
