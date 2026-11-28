//! task 2579: DNTL バイナリフレームの全 kind 往復・varint 長境界・
//! 不正な magic/version の拒否を固定する。
//!
//! 検証すること (公開 API だけで完結する):
//!
//! 1. **全 17 kind の往復**: `Frame -> encode -> decode` が構造一致し、
//!    再 encode もバイト一致する。kind 定数は 1..=17 を重複なく覆う。
//! 2. **varint の長さ境界**: u32 は 1〜5 バイト、u64 は 1〜10 バイトの
//!    各遷移値で encode 長と decode 値が一致する (1/2/4/8 バイトを含む)。
//! 3. **フレーム payload 内の varint 境界**: `Gap` / `Token` / `Step` /
//!    `TierStats` に境界値を入れても往復で無損失。
//! 4. **不正入力の拒否**: u32 範囲外・過長・切り詰め varint、magic 破壊、
//!    version 不一致、ヘッダ長不足を panic せず `Err` で弾く。

use std::collections::BTreeSet;

use denno_telemetry::{
    f32_to_f16_bits, get_varint_u32, get_varint_u64, kind, put_varint_u32, put_varint_u64, Frame,
    MAGIC, VERSION,
};

/// 全 17 kind を 1 枚ずつ。並列配列の長さは正規化済み。
fn sample_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno-model".into(),
            model_id: "m-1".into(),
            quant: "q4".into(),
            slots: 4,
            context: 32_768,
            layers: 24,
        },
        Frame::SessionAdmit {
            session: 7,
            slot: 2,
            prompt_tokens: 34,
        },
        Frame::SessionDone {
            session: 7,
            reason: denno_telemetry::done_reason::MAX_TOKENS,
            output_tokens: 26,
        },
        Frame::Prefill {
            session: 7,
            prompt_tokens: 34,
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
            entropy_f16: f32_to_f16_bits(1.25),
            entries: vec![(831, f32_to_f16_bits(0.5)), (12, f32_to_f16_bits(0.25))],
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
            layer: 12,
            attn: 0x3c00,
            gdn: 0,
            router: 0x3800,
            shex: 0x0001,
            ple: 0x7c00,
        },
        Frame::ExpertResidency {
            layer: 9,
            in_vram: vec![0, 3, 17, 255],
        },
        Frame::TierStats {
            vram_used_mb: 1_024,
            vram_total_mb: 8_192,
            ram_experts: 64,
            ssd_reads: 1_000_000,
        },
        Frame::RouterTopK {
            layer: 31,
            experts: vec![7, 42, 300],
            weights: vec![0x3c00, 0x3800, 0x3400],
        },
        Frame::ExpertSkip {
            layer: 31,
            experts: vec![5, 300],
        },
    ]
}

/// 値 `v` を u32 varint にしたときのバイト数。
fn encoded_len_u32(v: u32) -> usize {
    let mut b = Vec::new();
    put_varint_u32(&mut b, v);
    b.len()
}

/// 値 `v` を u64 varint にしたときのバイト数。
fn encoded_len_u64(v: u64) -> usize {
    let mut b = Vec::new();
    put_varint_u64(&mut b, v);
    b.len()
}

// ---------- 全 kind 往復 ----------

#[test]
fn all_kinds_roundtrip_binary_identity() {
    let frames = sample_frames();
    assert_eq!(frames.len(), 17, "全 17 variant を網羅していない");

    for f in &frames {
        let bytes = f.encode();
        assert_eq!(&bytes[..4], &MAGIC, "magic が DNTL でない: {f:?}");
        assert_eq!(bytes[4], VERSION, "version が一致しない: {f:?}");
        assert_eq!(bytes[5], f.kind(), "ヘッダの kind が違う: {f:?}");

        let back = Frame::decode(&bytes).expect("decode が失敗した");
        assert_eq!(&back, f, "往復で構造が変わった: {f:?}");
        assert_eq!(back.kind(), f.kind(), "往復で kind が変わった: {f:?}");
        assert_eq!(back.encode(), bytes, "再 encode がバイト一致しない: {f:?}");
    }
}

#[test]
fn kind_constants_are_unique_and_contiguous() {
    let frames = sample_frames();
    let seen: BTreeSet<u8> = frames.iter().map(Frame::kind).collect();
    assert_eq!(seen.len(), frames.len(), "kind が重複している: {seen:?}");
    assert_eq!(
        seen,
        (1u8..=17).collect::<BTreeSet<_>>(),
        "kind 定数が 1..=17 を覆っていない: {seen:?}"
    );
    assert_eq!(kind::EXPERT_SKIP, 17);
}

// ---------- varint 長境界 ----------

#[test]
fn varint_u32_length_boundaries() {
    // (値, 期待バイト数)。各長の下限と上限を両方含める。
    let cases: [(u32, usize); 10] = [
        (0, 1),
        (127, 1),
        (128, 2),
        (16_383, 2),
        (16_384, 3),
        (2_097_151, 3),
        (2_097_152, 4),
        (268_435_455, 4),
        (268_435_456, 5),
        (u32::MAX, 5),
    ];
    for (v, want_len) in cases {
        let mut b = Vec::new();
        put_varint_u32(&mut b, v);
        assert_eq!(b.len(), want_len, "u32 {v} の encode 長");
        assert_eq!(encoded_len_u32(v), want_len);
        let (got, n) = get_varint_u32(&b).expect("decode が失敗した");
        assert_eq!(got, v, "u32 {v} の往復値");
        assert_eq!(n, want_len, "u32 {v} の消費バイト数");
    }
}

#[test]
fn varint_u64_length_boundaries() {
    // 1/2/4/8 バイトを明示的に含む、各長の遷移値。
    let cases: [(u64, usize); 11] = [
        (0, 1),
        (127, 1),
        (128, 2),
        (16_383, 2),
        (16_384, 3),
        (2_097_152, 4),
        (268_435_456, 5),
        (34_359_738_368, 6),
        (4_398_046_511_104, 7),
        (u64::MAX, 10),
        (1u64 << 63, 10),
    ];
    for (v, want_len) in cases {
        let mut b = Vec::new();
        put_varint_u64(&mut b, v);
        assert_eq!(b.len(), want_len, "u64 {v} の encode 長");
        assert_eq!(encoded_len_u64(v), want_len);
        let (got, n) = get_varint_u64(&b).expect("decode が失敗した");
        assert_eq!(got, v, "u64 {v} の往復値");
        assert_eq!(n, want_len, "u64 {v} の消費バイト数");
    }
}

#[test]
fn varint_u32_accepts_eight_byte_wide_values_up_to_max() {
    // 8 バイト幅の u64 エンコードでも、u32 範囲内なら u32 として通る。
    for v in [0u32, 127, 16_384, 2_097_152, u32::MAX] {
        let mut b = Vec::new();
        put_varint_u64(&mut b, u64::from(v));
        let (got, _) = get_varint_u32(&b).expect("u32 範囲内の u64 varint を弾いた");
        assert_eq!(got, v);
    }
}

// ---------- フレーム payload 内の varint 境界 ----------

#[test]
fn frame_payload_varint_boundaries_roundtrip() {
    let boundaries: [u32; 6] = [0, 127, 128, 16_384, 2_097_152, u32::MAX];
    for v in boundaries {
        let frames = [
            Frame::Gap { lost: v },
            Frame::Token {
                session: v,
                token: v,
                pos: v,
            },
            Frame::TierStats {
                vram_used_mb: v,
                vram_total_mb: v,
                ram_experts: v,
                ssd_reads: v,
            },
            Frame::SessionAdmit {
                session: v,
                slot: v,
                prompt_tokens: v,
            },
        ];
        for f in frames {
            let back = Frame::decode(&f.encode()).expect("decode が失敗した");
            assert_eq!(back, f, "u32 境界 {v} で往復が崩れた: {f:?}");
        }
    }

    // u64 側 (Step.ns / Prefill.ns) の 1/2/4/8 バイト境界。
    for ns in [
        0u64,
        127,
        128,
        16_383,
        2_097_152,
        u64::from(u32::MAX),
        u64::MAX,
    ] {
        let step = Frame::Step { width: 1, ns };
        assert_eq!(Frame::decode(&step.encode()).expect("Step decode"), step);

        let prefill = Frame::Prefill {
            session: 1,
            prompt_tokens: 1,
            ns,
            tokens: vec![1, 2, 3],
        };
        assert_eq!(
            Frame::decode(&prefill.encode()).expect("Prefill decode"),
            prefill
        );
    }
}

// ---------- 不正な varint ----------

#[test]
fn varint_rejects_u32_overflow() {
    // u32::MAX + 1 は 5 バイト varint として表現できるが u32 には収まらない。
    let mut b = Vec::new();
    put_varint_u64(&mut b, u64::from(u32::MAX) + 1);
    assert_eq!(get_varint_u32(&b), Err("varint overflows u32".to_string()));
}

#[test]
fn varint_rejects_truncated_and_overlong() {
    assert_eq!(get_varint_u64(&[0x80]), Err("varint truncated".to_string()));
    assert_eq!(get_varint_u64(&[]), Err("varint truncated".to_string()));
    assert_eq!(
        get_varint_u32(&[0xff, 0xff, 0xff]),
        Err("varint truncated".to_string())
    );

    // 11 バイトの継続 varint は shift >= 64 で過長。
    let overlong = [0x80u8; 11];
    assert_eq!(
        get_varint_u64(&overlong),
        Err("varint too long".to_string())
    );
}

// ---------- 不正な magic / version ----------

#[test]
fn invalid_magic_rejected() {
    let bytes = sample_frames()[4].encode(); // Token

    // 4 バイトの magic を 1 バイトずつ壊す。
    for i in 0..4 {
        let mut bad = bytes.clone();
        bad[i] ^= 0xff;
        assert_eq!(
            Frame::decode(&bad),
            Err("bad magic".to_string()),
            "magic[{i}] 破壊"
        );
    }

    // ヘッダ長不足 (0..=5 バイト) は magic エラーで弾く。
    for n in 0..6 {
        assert_eq!(
            Frame::decode(&bytes[..n]),
            Err("bad magic".to_string()),
            "ヘッダ {n} バイトで通ってしまった"
        );
    }
}

#[test]
fn invalid_version_rejected() {
    let bytes = sample_frames()[4].encode(); // Token
    for bad_version in [0u8, 2, 0x7f, 0xff] {
        let mut bad = bytes.clone();
        bad[4] = bad_version;
        assert_eq!(
            Frame::decode(&bad),
            Err(format!("unsupported version: {bad_version}")),
            "version {bad_version} で通ってしまった"
        );
    }
    // 正しい version のままなら通る (対照)。
    assert!(Frame::decode(&bytes).is_ok());
}

#[test]
fn unknown_kind_rejected() {
    let bytes = sample_frames()[4].encode(); // Token
    for unknown in [0u8, 18, 255] {
        let mut bad = bytes.clone();
        bad[5] = unknown;
        assert!(
            Frame::decode(&bad).is_err(),
            "未知 kind {unknown} が通ってしまった"
        );
    }
}
