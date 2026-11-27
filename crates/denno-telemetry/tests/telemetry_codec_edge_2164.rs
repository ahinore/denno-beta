//! task 2164: DNTL フレーム codec の破損入力テスト。
//!
//! ここで固定する契約 (すべて公開 API だけで検証する):
//!
//! - 正しいフレームの**全切り詰め prefix** は `Err` (panic しない)
//! - magic の 4 バイトは 1 バイトでも違えば `Err`
//! - version は 1 以外の全 255 値で `Err`、kind は未知値で `Err`
//! - 長さ / count の varint 前置きが過大なら、確保せずに `Err`
//! - payload が空のフレームは往復し、再 encode も同一バイト列
//! - 6 バイトのヘッダだけ (payload ゼロ長) は全 kind で `Err`
//!
//! 「panic しない」ことは decode を素で呼び、panic すればテストが落ちることで
//! 検証する (catch_unwind は使わない)。

use denno_telemetry::{kind, put_varint_u32, Frame, MAGIC, VERSION};

/// 既知の kind 全 17 個。
fn all_kinds() -> [u8; 17] {
    [
        kind::SERVER_INFO,
        kind::SESSION_ADMIT,
        kind::SESSION_DONE,
        kind::PREFILL,
        kind::TOKEN,
        kind::STEP,
        kind::OP_SUMMARY,
        kind::KV_USAGE,
        kind::GAP,
        kind::TOP_K,
        kind::LAYER_RUN,
        kind::LAYER_ACT,
        kind::ROLE_ACT,
        kind::EXPERT_RESIDENCY,
        kind::TIER_STATS,
        kind::ROUTER_TOPK,
        kind::EXPERT_SKIP,
    ]
}

/// 全 kind を 1 枚ずつ。payload が空になる形も混ぜる。
fn sample_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno-edge".into(),
            model_id: "m-2164".into(),
            quant: "fp32".into(),
            slots: 2,
            context: 32_768,
            layers: 24,
        },
        Frame::SessionAdmit {
            session: 0,
            slot: 0,
            prompt_tokens: 0,
        },
        Frame::SessionDone {
            session: 7,
            reason: 1,
            output_tokens: 0,
        },
        Frame::Prefill {
            session: 7,
            prompt_tokens: 5,
            ns: 123_456_789,
            tokens: vec![972, 198, 3_585, 370, 151_644],
        },
        Frame::Token {
            session: 7,
            token: 99_999,
            pos: 12,
        },
        Frame::Step {
            width: 4,
            ns: 8_765_432,
        },
        Frame::OpSummary {
            ops: vec![(4, 1_000), (11, 2_500)],
        },
        Frame::KvUsage {
            busy: vec![true, false, true, true],
            t_lens: vec![10, 0, 300, 777],
        },
        Frame::Gap { lost: 42 },
        Frame::TopK {
            session: 3,
            chosen: 831,
            entropy_f16: 0x3d00,
            entries: vec![(831, 0x3800), (12, 0x3400)],
        },
        Frame::LayerRun {
            layer: 5,
            ops: vec![(1, 2_100), (3, 154_000), (2, 8_800)],
        },
        Frame::LayerAct {
            layer: 47,
            idx: vec![0, 1_531, 2_560],
            val: vec![0x3c00, 0x3800, 0x0001],
        },
        Frame::RoleAct {
            layer: 47,
            attn: 0,
            gdn: 0x3c00,
            router: 0x3800,
            shex: 0,
            ple: 1,
        },
        Frame::ExpertResidency {
            layer: 5,
            in_vram: (0..512u16).collect(),
        },
        Frame::TierStats {
            vram_used_mb: 4_096,
            vram_total_mb: 8_192,
            ram_experts: 64,
            ssd_reads: 9,
        },
        Frame::RouterTopK {
            layer: 3,
            experts: (0..10u16).map(|i| 502 + i).collect(),
            weights: (0..10u16).map(|i| 0x3c00 - i * 13).collect(),
        },
        Frame::ExpertSkip {
            layer: 47,
            experts: (0..10u16).map(|i| 300 + i).collect(),
        },
    ]
}

/// payload が空 (長さ 0) のフレーム。
fn zero_payload_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: String::new(),
            model_id: String::new(),
            quant: String::new(),
            slots: 0,
            context: 0,
            layers: 0,
        },
        Frame::SessionAdmit {
            session: 0,
            slot: 0,
            prompt_tokens: 0,
        },
        Frame::SessionDone {
            session: 0,
            reason: 0,
            output_tokens: 0,
        },
        Frame::Prefill {
            session: 0,
            prompt_tokens: 0,
            ns: 0,
            tokens: Vec::new(),
        },
        Frame::Token {
            session: 0,
            token: 0,
            pos: 0,
        },
        Frame::Step { width: 0, ns: 0 },
        Frame::OpSummary { ops: Vec::new() },
        Frame::KvUsage {
            busy: Vec::new(),
            t_lens: Vec::new(),
        },
        Frame::Gap { lost: 0 },
        Frame::TopK {
            session: 0,
            chosen: 0,
            entropy_f16: 0,
            entries: Vec::new(),
        },
        Frame::LayerRun {
            layer: 0,
            ops: Vec::new(),
        },
        Frame::LayerAct {
            layer: 0,
            idx: Vec::new(),
            val: Vec::new(),
        },
        Frame::RoleAct {
            layer: 0,
            attn: 0,
            gdn: 0,
            router: 0,
            shex: 0,
            ple: 0,
        },
        Frame::ExpertResidency {
            layer: 0,
            in_vram: Vec::new(),
        },
        Frame::TierStats {
            vram_used_mb: 0,
            vram_total_mb: 0,
            ram_experts: 0,
            ssd_reads: 0,
        },
        Frame::RouterTopK {
            layer: 0,
            experts: Vec::new(),
            weights: Vec::new(),
        },
        Frame::ExpertSkip {
            layer: 0,
            experts: Vec::new(),
        },
    ]
}

/// `MAGIC | VERSION | kind | prefix...` の前置きを作る。
fn header(k: u8) -> Vec<u8> {
    let mut v = Vec::with_capacity(16);
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    v.push(k);
    v
}

// ---------- 全切り詰め prefix ----------

#[test]
fn every_truncated_prefix_is_rejected() {
    for f in sample_frames() {
        let enc = f.encode();
        for cut in 0..enc.len() {
            match Frame::decode(&enc[..cut]) {
                Err(e) => assert!(!e.is_empty(), "kind {}: 空のエラーメッセージ", f.kind()),
                Ok(got) => panic!(
                    "kind {}: 先頭 {cut}/{} バイトの切り詰めが通った: {got:?}",
                    f.kind(),
                    enc.len()
                ),
            }
        }
    }
}

#[test]
fn every_truncated_prefix_of_empty_payload_frames_is_rejected() {
    for f in zero_payload_frames() {
        let enc = f.encode();
        for cut in 0..enc.len() {
            assert!(
                Frame::decode(&enc[..cut]).is_err(),
                "kind {}: 空 payload フレームの先頭 {cut}/{} バイトが通った",
                f.kind(),
                enc.len()
            );
        }
    }
}

// ---------- ヘッダ破損 ----------

#[test]
fn any_wrong_magic_byte_is_rejected() {
    let enc = Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    }
    .encode();
    assert_eq!(&enc[..4], &MAGIC);
    for pos in 0..4usize {
        for b in 0u8..=255 {
            if b == MAGIC[pos] {
                continue;
            }
            let mut bad = enc.clone();
            bad[pos] = b;
            let err = Frame::decode(&bad).expect_err("magic 破損が通った");
            assert!(err.contains("magic"), "pos {pos} byte {b}: {err}");
        }
    }
}

#[test]
fn every_non_v1_version_is_rejected() {
    let enc = Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    }
    .encode();
    assert_eq!(enc[4], VERSION);
    for v in 0u8..=255 {
        let mut bad = enc.clone();
        bad[4] = v;
        if v == VERSION {
            assert_eq!(
                Frame::decode(&bad).unwrap(),
                Frame::Token {
                    session: 1,
                    token: 2,
                    pos: 3
                }
            );
        } else {
            let err = Frame::decode(&bad).expect_err("未知 version が通った");
            assert!(err.contains("version"), "version {v}: {err}");
        }
    }
}

#[test]
fn unknown_kind_bytes_are_rejected() {
    let known = all_kinds();
    for k in 0u8..=255 {
        if known.contains(&k) {
            continue;
        }
        let mut buf = header(k);
        put_varint_u32(&mut buf, 0);
        let err = Frame::decode(&buf).expect_err("未知 kind が通った");
        assert!(err.contains("unknown kind"), "kind {k}: {err}");
    }
}

#[test]
fn header_only_payload_is_rejected_for_all_kinds() {
    for k in all_kinds() {
        let buf = header(k);
        assert_eq!(buf.len(), 6);
        let err = Frame::decode(&buf).expect_err("payload ゼロ長が通った");
        assert!(!err.is_empty(), "kind {k}: 空のエラーメッセージ");
    }
}

// ---------- 過大な長さ / count 前置き ----------

/// 過大な count 前置きを置く kind と、その手前のフィールド列。
fn count_prefixed_kinds() -> Vec<(u8, Vec<u8>)> {
    vec![
        // Prefill: session, prompt_tokens, ns
        (kind::PREFILL, vec![1, 1, 0]),
        (kind::OP_SUMMARY, Vec::new()),
        (kind::KV_USAGE, Vec::new()),
        // TopK: session, chosen, entropy_f16 (2B)
        (kind::TOP_K, vec![1, 1, 0, 0]),
        (kind::LAYER_RUN, vec![0]),
        (kind::LAYER_ACT, vec![0]),
        (kind::EXPERT_RESIDENCY, vec![0]),
        (kind::ROUTER_TOPK, vec![0]),
        (kind::EXPERT_SKIP, vec![0]),
    ]
}

#[test]
fn oversized_length_prefixes_are_rejected_without_allocation() {
    let huge = [u32::MAX, 0x7fff_ffff, 1 << 24, 1 << 20];
    for (k, prefix) in count_prefixed_kinds() {
        for &n in &huge {
            let mut buf = header(k);
            buf.extend_from_slice(&prefix);
            put_varint_u32(&mut buf, n);
            let err = Frame::decode(&buf).expect_err("過大 count が通った");
            assert!(
                err.contains("count") || err.contains("truncated"),
                "kind {k} count {n}: 期待したエラーでない: {err}"
            );
        }
    }
}

#[test]
fn oversized_string_length_prefixes_are_rejected() {
    let huge = [u32::MAX, 0x7fff_ffff, 1 << 24, 1 << 20];
    for &n in &huge {
        // model の長さだけ過大で中身が無い
        let mut buf = header(kind::SERVER_INFO);
        put_varint_u32(&mut buf, n);
        assert!(
            Frame::decode(&buf).is_err(),
            "model len {n}: 中身なしが通った"
        );
        // 実データ 1 バイトだけある (長さと中身が食い違う)
        buf.push(b'A');
        assert!(
            Frame::decode(&buf).is_err(),
            "model len {n}: 1 バイトだけで通った"
        );
    }
}

#[test]
fn length_prefix_that_fits_remaining_but_exceeds_elements_is_rejected() {
    // RouterTopK: 1 要素 = expert varint + 重み 2B なので count 3 の下限。
    // count 2 で残り 3 バイトだと 2 要素目で切れる (確保は count 分だけ)。
    let mut buf = header(kind::ROUTER_TOPK);
    put_varint_u32(&mut buf, 0); // layer
    put_varint_u32(&mut buf, 2); // n
    put_varint_u32(&mut buf, 1); // expert 0
    put_varint_u32(&mut buf, 2); // expert 1
                                 // 重みが 2 個分 (4B) 無い
    buf.extend_from_slice(&[0x00, 0x3c]);
    assert!(
        Frame::decode(&buf).is_err(),
        "重みが欠けた RouterTopK が通った"
    );
}

// ---------- 空 payload の往復 ----------

#[test]
fn zero_length_payload_frames_roundtrip() {
    for f in zero_payload_frames() {
        let enc = f.encode();
        assert_eq!(&enc[..4], &MAGIC);
        assert_eq!(enc[4], VERSION);
        assert_eq!(enc[5], f.kind());
        let dec =
            Frame::decode(&enc).unwrap_or_else(|e| panic!("kind {}: decode 失敗: {e}", f.kind()));
        assert_eq!(dec, f, "kind {}: 空 payload の往復が崩れた", f.kind());
        assert_eq!(dec.encode(), enc, "kind {}: 再 encode が違う", f.kind());
    }
}

#[test]
fn zero_length_payload_encoding_is_minimal() {
    // 可変長配列を持つ kind は「count = 0」の 1 バイトだけが payload。
    let cases: Vec<(Frame, usize)> = vec![
        (Frame::OpSummary { ops: Vec::new() }, 1),
        (
            Frame::KvUsage {
                busy: Vec::new(),
                t_lens: Vec::new(),
            },
            1,
        ),
        (
            Frame::Prefill {
                session: 0,
                prompt_tokens: 0,
                ns: 0,
                tokens: Vec::new(),
            },
            4,
        ),
        (
            Frame::TopK {
                session: 0,
                chosen: 0,
                entropy_f16: 0,
                entries: Vec::new(),
            },
            5,
        ),
        (
            Frame::LayerRun {
                layer: 0,
                ops: Vec::new(),
            },
            2,
        ),
        (
            Frame::LayerAct {
                layer: 0,
                idx: Vec::new(),
                val: Vec::new(),
            },
            2,
        ),
        (
            Frame::ExpertResidency {
                layer: 0,
                in_vram: Vec::new(),
            },
            2,
        ),
        (
            Frame::RouterTopK {
                layer: 0,
                experts: Vec::new(),
                weights: Vec::new(),
            },
            2,
        ),
        (
            Frame::ExpertSkip {
                layer: 0,
                experts: Vec::new(),
            },
            2,
        ),
        // 空文字 3 本 + 0 の 3 つ
        (
            Frame::ServerInfo {
                model: String::new(),
                model_id: String::new(),
                quant: String::new(),
                slots: 0,
                context: 0,
                layers: 0,
            },
            6,
        ),
        // 固定長 payload (RoleAct は 1 + 10)
        (
            Frame::RoleAct {
                layer: 0,
                attn: 0,
                gdn: 0,
                router: 0,
                shex: 0,
                ple: 0,
            },
            11,
        ),
    ];
    for (f, payload_len) in cases {
        let enc = f.encode();
        assert_eq!(
            enc.len(),
            6 + payload_len,
            "kind {}: payload 長が違う",
            f.kind()
        );
        assert_eq!(
            Frame::decode(&enc).unwrap(),
            f,
            "kind {}: 往復が崩れた",
            f.kind()
        );
    }
}

// ---------- 往復の不変条件 ----------

#[test]
fn valid_roundtrip_invariants_hold() {
    for f in sample_frames() {
        let a = f.encode();
        let b = f.encode();
        assert_eq!(a, b, "kind {}: encode が非決定的", f.kind());
        assert_eq!(&a[..4], &MAGIC);
        assert_eq!(a[4], VERSION);
        assert_eq!(a[5], f.kind());
        assert!(a.len() >= 6);
        let dec =
            Frame::decode(&a).unwrap_or_else(|e| panic!("kind {}: decode 失敗: {e}", f.kind()));
        assert_eq!(dec, f, "kind {}: 往復が崩れた", f.kind());
        assert_eq!(dec.kind(), f.kind());
        assert_eq!(dec.encode(), a, "kind {}: 再 encode が違う", f.kind());
    }
}

#[test]
fn multibyte_count_and_string_lengths_roundtrip() {
    // count / 文字列長が varint 2 バイト以上になる境界 (127 / 128) でも往復する。
    let tokens: Vec<u32> = (0..128u32).collect();
    let long = "x".repeat(128);
    let frames = vec![
        Frame::Prefill {
            session: 1,
            prompt_tokens: 128,
            ns: u64::MAX,
            tokens,
        },
        Frame::ServerInfo {
            model: long.clone(),
            model_id: long.clone(),
            quant: long.clone(),
            slots: u32::MAX,
            context: 0,
            layers: 128,
        },
        Frame::ExpertResidency {
            layer: u16::MAX,
            in_vram: (0..128u16).collect(),
        },
    ];
    for f in frames {
        let enc = f.encode();
        let dec =
            Frame::decode(&enc).unwrap_or_else(|e| panic!("kind {}: decode 失敗: {e}", f.kind()));
        assert_eq!(dec, f, "kind {}: 2 バイト varint の往復が崩れた", f.kind());
        assert_eq!(dec.encode(), enc, "kind {}: 再 encode が違う", f.kind());
    }
}
