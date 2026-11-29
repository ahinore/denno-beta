//! task 3181: 全 17 Frame variant の DNTL / NDJSON 往復を、境界値
//! (0 / u32::MAX / u64::MAX / u16::MAX / 空列 / 空文字列 / 長大文字列 /
//! f16 の -0.0・非正規・Inf・NaN ビット) で網羅する。
//!
//! 検証すること (公開 API だけで完結する):
//!
//! 1. **variant ごとの最小 / 最大フレーム**: 全 17 kind について「全部 0 /
//!    空」のフレームと「全部 u32::MAX / u64::MAX / u16::MAX / 上限本数」の
//!    フレームを用意し、`encode -> decode` が構造一致 + 再 encode バイト一致、
//!    `frame_to_ndjson -> parse_frame_line` が構造一致、両形式の結果と再
//!    encode が一致することを固定する。
//! 2. **f16 ビットの網羅往復**: u16 全 65536 値について
//!    `f16_bits_to_f32 -> f32_to_f16_bits` がビット一致 (NaN は NaN + 符号
//!    保存) することを確認し、境界 f32 値 (-0.0 / 最小非正規 / 2^-25 /
//!    最小正規 / 65504 / 65520 / Inf / NaN) の期待ビットを固定する。
//! 3. **フレーム内の f16 境界ビット**: TopK / LayerAct / RoleAct /
//!    RouterTopK に -0.0 (0x8000)、最小非正規 (0x0001)、±Inf、NaN、u16::MAX
//!    を入れても両形式で往復する。
//! 4. **文字列の境界**: 空文字列・制御文字・非 ASCII・長大 (1 MiB / 64 KiB
//!    マルチバイト) が両形式で往復し、1 フレーム上限 (MAX_FRAME_BYTES) と
//!    NDJSON 1 行上限 (MAX_NDJSON_LINE_BYTES) を超えたものは panic せず
//!    `Err` になる。
//! 5. **u64 の精度**: `ns = u64::MAX` が NDJSON を f64 経由せず 10 進の
//!    まま往復する (桁落ちしない)。

use std::collections::BTreeSet;
use std::io::BufReader;

use denno_telemetry::{
    expert_residency_frame, expert_skip_frame, f16_bits_to_f32, f32_to_f16_bits, frame_to_ndjson,
    layer_act_frame, parse_frame_line, read_frames_ndjson, role_act_frame, router_topk_frame,
    Frame, MAX_FRAME_BYTES, MAX_NDJSON_LINE_BYTES, RESIDENCY_MAX,
};

/// f16 ビットの境界 (0x0000 = +0, 0x8000 = -0, 0x0001 = 最小非正規,
/// 0x03ff = 最大非正規, 0x0400 = 最小正規, 0x7bff = 最大有限,
/// 0x7c00 = +Inf, 0xfc00 = -Inf, 0x7e00 = quiet NaN, 0xffff = NaN 全ビット)。
const F16_EDGE_BITS: [u16; 10] = [
    0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0xffff,
];

/// 全 17 variant の「最小」フレーム (数値は 0、列と文字列は空)。
fn minimal_frames() -> Vec<Frame> {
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

/// 全 17 variant の「最大」フレーム (整数は型の上限、列は上限本数)。
fn maximal_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "M".repeat(64),
            model_id: "m".repeat(64),
            quant: "q".repeat(64),
            slots: u32::MAX,
            context: u32::MAX,
            layers: u32::MAX,
        },
        Frame::SessionAdmit {
            session: u32::MAX,
            slot: u32::MAX,
            prompt_tokens: u32::MAX,
        },
        Frame::SessionDone {
            session: u32::MAX,
            reason: u8::MAX,
            output_tokens: u32::MAX,
        },
        Frame::Prefill {
            session: u32::MAX,
            prompt_tokens: u32::MAX,
            ns: u64::MAX,
            tokens: vec![0, u32::MAX, u32::MAX, 1],
        },
        Frame::Token {
            session: u32::MAX,
            token: u32::MAX,
            pos: u32::MAX,
        },
        Frame::Step {
            width: u32::MAX,
            ns: u64::MAX,
        },
        Frame::OpSummary {
            ops: vec![(0, 0), (u8::MAX, u64::MAX), (7, u64::MAX)],
        },
        Frame::KvUsage {
            busy: vec![true; 4],
            t_lens: vec![u32::MAX; 4],
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TopK {
            session: u32::MAX,
            chosen: u32::MAX,
            entropy_f16: u16::MAX,
            entries: vec![(0, 0), (u32::MAX, u16::MAX), (u32::MAX, 0x8000)],
        },
        Frame::LayerRun {
            layer: u16::MAX,
            ops: vec![(u8::MAX, u64::MAX), (0, 0)],
        },
        Frame::LayerAct {
            layer: u16::MAX,
            idx: vec![0, u32::MAX, u32::MAX - 1, 1],
            val: vec![0x8000, 0x0001, 0x7c00, u16::MAX],
        },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: 0x8000,
            gdn: 0x0001,
            router: 0x7bff,
            shex: 0x7c00,
            ple: u16::MAX,
        },
        Frame::ExpertResidency {
            layer: u16::MAX,
            in_vram: (0..RESIDENCY_MAX).map(|_| u16::MAX).collect(),
        },
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: u32::MAX,
            ram_experts: u32::MAX,
            ssd_reads: u32::MAX,
        },
        Frame::RouterTopK {
            layer: u16::MAX,
            experts: vec![0, 1, u16::MAX, u16::MAX - 1],
            weights: vec![0x8000, 0x0001, 0x7c00, u16::MAX],
        },
        Frame::ExpertSkip {
            layer: u16::MAX,
            experts: vec![0, 1, u16::MAX],
        },
    ]
}

/// 1 フレームを両形式で往復させ、構造・再 encode バイトの一致を確かめる。
fn assert_roundtrip(f: &Frame) {
    let bytes = f.encode();
    let via_dntl = Frame::decode(&bytes).unwrap_or_else(|e| panic!("DNTL decode 失敗 {f:?}: {e}"));
    assert_eq!(&via_dntl, f, "DNTL 往復で構造が変わった: {f:?}");
    assert_eq!(
        via_dntl.encode(),
        bytes,
        "DNTL 再 encode がバイト一致しない: {f:?}"
    );

    let line = frame_to_ndjson(f);
    assert!(!line.contains('\n'), "NDJSON 1 行に改行が混ざった: {line}");
    let via_ndjson =
        parse_frame_line(&line).unwrap_or_else(|e| panic!("NDJSON parse 失敗 {f:?} / {line}: {e}"));
    assert_eq!(
        &via_ndjson, f,
        "NDJSON 往復で構造が変わった: {f:?} / {line}"
    );
    assert_eq!(
        via_ndjson.encode(),
        bytes,
        "NDJSON 経由の再 encode が DNTL と食い違う: {f:?} / {line}"
    );

    // 逆方向 (NDJSON -> Frame -> DNTL -> Frame) も一致する。
    let re_dntl = Frame::decode(&via_ndjson.encode()).expect("逆方向 DNTL decode");
    assert_eq!(&re_dntl, f, "逆方向の往復が崩れた: {f:?}");
}

// ---------- 1. variant ごとの最小 / 最大フレーム ----------

#[test]
fn minimal_frames_cover_all_kinds_and_roundtrip() {
    let frames = minimal_frames();
    let kinds: BTreeSet<u8> = frames.iter().map(Frame::kind).collect();
    assert_eq!(frames.len(), 17, "最小フレームが 17 個でない");
    assert_eq!(
        kinds,
        (1u8..=17).collect(),
        "最小フレームが 1..=17 を覆っていない"
    );
    for f in &frames {
        assert_roundtrip(f);
    }
}

#[test]
fn maximal_frames_cover_all_kinds_and_roundtrip() {
    let frames = maximal_frames();
    let kinds: BTreeSet<u8> = frames.iter().map(Frame::kind).collect();
    assert_eq!(frames.len(), 17, "最大フレームが 17 個でない");
    assert_eq!(
        kinds,
        (1u8..=17).collect(),
        "最大フレームが 1..=17 を覆っていない"
    );
    for f in &frames {
        assert_roundtrip(f);
    }
}

#[test]
fn every_u32_boundary_roundtrips_in_uint_fields() {
    // varint の各長の遷移値 + u32::MAX を、u32 を運ぶ全 kind に入れる。
    let values = [
        0u32,
        1,
        127,
        128,
        16_383,
        16_384,
        2_097_151,
        2_097_152,
        u32::MAX,
    ];
    for v in values {
        let frames = [
            Frame::SessionAdmit {
                session: v,
                slot: v,
                prompt_tokens: v,
            },
            Frame::SessionDone {
                session: v,
                reason: (v & 0xff) as u8,
                output_tokens: v,
            },
            Frame::Token {
                session: v,
                token: v,
                pos: v,
            },
            Frame::Step {
                width: v,
                ns: u64::from(v),
            },
            Frame::Gap { lost: v },
            Frame::TierStats {
                vram_used_mb: v,
                vram_total_mb: v,
                ram_experts: v,
                ssd_reads: v,
            },
            Frame::Prefill {
                session: v,
                prompt_tokens: v,
                ns: u64::from(v),
                tokens: vec![v, v],
            },
        ];
        for f in frames {
            assert_roundtrip(&f);
        }
    }
}

#[test]
fn every_u64_boundary_roundtrips_in_ns_fields() {
    let values = [
        0u64,
        1,
        127,
        128,
        16_384,
        2_097_152,
        34_359_738_368,
        u64::from(u32::MAX),
        u64::MAX,
        1u64 << 63,
    ];
    for ns in values {
        for f in [
            Frame::Step { width: 1, ns },
            Frame::Prefill {
                session: 1,
                prompt_tokens: 1,
                ns,
                tokens: vec![1],
            },
            Frame::OpSummary {
                ops: vec![(1, ns), (2, 0)],
            },
            Frame::LayerRun {
                layer: 1,
                ops: vec![(3, ns)],
            },
        ] {
            assert_roundtrip(&f);
        }
    }
}

#[test]
fn every_u16_boundary_roundtrips_in_layer_and_expert_fields() {
    let values = [0u16, 1, 255, 256, 0x7fff, u16::MAX - 1, u16::MAX];
    for v in values {
        for f in [
            Frame::LayerRun {
                layer: v,
                ops: vec![(0, 0)],
            },
            Frame::LayerAct {
                layer: v,
                idx: vec![u32::from(v)],
                val: vec![v],
            },
            Frame::RoleAct {
                layer: v,
                attn: v,
                gdn: v,
                router: v,
                shex: v,
                ple: v,
            },
            Frame::ExpertResidency {
                layer: v,
                in_vram: vec![v, 0],
            },
            Frame::RouterTopK {
                layer: v,
                experts: vec![v],
                weights: vec![v],
            },
            Frame::ExpertSkip {
                layer: v,
                experts: vec![v],
            },
        ] {
            assert_roundtrip(&f);
        }
    }
}

// ---------- 2. f16 ビットの網羅往復 ----------

#[test]
fn f16_bits_roundtrip_for_every_u16_value() {
    let mut nan = 0usize;
    for h in 0u16..=u16::MAX {
        let f = f16_bits_to_f32(h);
        let exp = (h >> 10) & 0x1f;
        let mant = h & 0x03ff;
        if exp == 0x1f && mant != 0 {
            // NaN はペイロードが保存されない (quiet に正規化) ので、
            // NaN であることと符号だけを固定する。
            nan += 1;
            assert!(f.is_nan(), "h={h:#06x} が NaN にならない");
            assert_eq!(
                f.is_sign_negative(),
                (h & 0x8000) != 0,
                "h={h:#06x} の NaN 符号が落ちた"
            );
            assert_eq!(
                f32_to_f16_bits(f),
                0x7e00 | (h & 0x8000),
                "h={h:#06x} の NaN 再エンコード"
            );
            continue;
        }
        assert_eq!(f32_to_f16_bits(f), h, "h={h:#06x} の往復でビットが変わった");
    }
    // 指数 31 + 非ゼロ仮数 = 2 符号 × 1023 通り。
    assert_eq!(nan, 2 * 1023, "NaN の個数が想定外");
}

#[test]
fn f16_bits_are_monotonic_for_non_negative_finite_values() {
    let mut prev: Option<(u16, f32)> = None;
    for h in 0u16..0x7c00 {
        let f = f16_bits_to_f32(h);
        assert!(f.is_finite(), "h={h:#06x} が有限でない");
        if let Some((ph, pf)) = prev {
            assert!(
                pf <= f,
                "単調性が崩れた: {ph:#06x} -> {h:#06x} ({pf} -> {f})"
            );
        }
        prev = Some((h, f));
    }
}

#[test]
fn f32_boundary_values_map_to_expected_f16_bits() {
    // (入力, 期待ビット)。丸めは round-to-nearest-even。
    let cases: [(f32, u16); 20] = [
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (1.0, 0x3c00),
        (-1.0, 0xbc00),
        // f16 の最小非正規 = 2^-24 ちょうど
        (f32::from_bits(0x3380_0000), 0x0001),
        // その半分 2^-25 は RNE で 0 (偶数側)
        (f32::from_bits(0x3300_0000), 0x0000),
        (-0.0 - f32::from_bits(0x3300_0000), 0x8000),
        // 2^-25 より 1ulp 大きい値は最小非正規へ切り上がる
        (f32::from_bits(0x3300_0001), 0x0001),
        // f16 の最小正規 = 2^-14
        (f32::from_bits(0x3880_0000), 0x0400),
        // 最大非正規 (0x03ff) とその上の 2^-14
        (f32::from_bits(0x387f_c000), 0x03ff),
        // 最大有限 = 65504
        (65504.0, 0x7bff),
        // 65519 はまだ 65504 に丸まる (中間点 65520 の手前)
        (65519.0, 0x7bff),
        // 65520 は中間点 (偶数側 = Inf)
        (65520.0, 0x7c00),
        (f32::MAX, 0x7c00),
        (-f32::MAX, 0xfc00),
        (f32::INFINITY, 0x7c00),
        (f32::NEG_INFINITY, 0xfc00),
        // f32 の最小非正規 (2^-149) は f16 では 0 (符号は残る)
        (f32::from_bits(0x0000_0001), 0x0000),
        (f32::from_bits(0x8000_0001), 0x8000),
        (f32::MIN_POSITIVE, 0x0000),
    ];
    for (x, want) in cases {
        assert_eq!(
            f32_to_f16_bits(x),
            want,
            "f32 {x:e} ({:#010x}) の f16 ビット",
            x.to_bits()
        );
    }

    // NaN は quiet NaN に正規化され、符号は保存される。
    assert_eq!(f32_to_f16_bits(f32::NAN), 0x7e00);
    assert_eq!(f32_to_f16_bits(-f32::NAN), 0xfe00);
}

#[test]
fn negative_zero_and_subnormals_survive_f16_roundtrip() {
    for h in F16_EDGE_BITS {
        let f = f16_bits_to_f32(h);
        let back = f32_to_f16_bits(f);
        if f.is_nan() {
            assert_eq!((back >> 10) & 0x1f, 0x1f, "h={h:#06x} が NaN に戻らない");
            assert_ne!(back & 0x03ff, 0, "h={h:#06x} が NaN に戻らない");
            assert_eq!(back & 0x8000, h & 0x8000, "h={h:#06x} の符号");
        } else {
            assert_eq!(back, h, "h={h:#06x} の往復");
        }
    }
    // -0.0 は f32 でも符号が残り、f16 ビットでも 0x8000 に戻る。
    let neg_zero = f16_bits_to_f32(0x8000);
    assert_eq!(neg_zero, 0.0);
    assert!(neg_zero.is_sign_negative(), "-0.0 の符号が落ちた");
    assert_eq!(f32_to_f16_bits(neg_zero), 0x8000);
}

// ---------- 3. フレーム内の f16 境界ビット ----------

#[test]
fn f16_edge_bits_roundtrip_inside_every_f16_frame() {
    // TopK の entropy / entries、LayerAct の val、RoleAct の 5 値、
    // RouterTopK の weights はすべて f16 ビット (u16) を運ぶ。
    for &b in &F16_EDGE_BITS {
        assert_roundtrip(&Frame::TopK {
            session: 1,
            chosen: 1,
            entropy_f16: b,
            entries: vec![(1, b), (2, b ^ 0x8000)],
        });
        assert_roundtrip(&Frame::LayerAct {
            layer: 3,
            idx: vec![1, 2],
            val: vec![b, b ^ 0x8000],
        });
        assert_roundtrip(&Frame::RoleAct {
            layer: 3,
            attn: b,
            gdn: b,
            router: b,
            shex: b,
            ple: b ^ 0x8000,
        });
        assert_roundtrip(&Frame::RouterTopK {
            layer: 3,
            experts: vec![1, 2],
            weights: vec![b, b ^ 0x8000],
        });
    }
}

// ---------- 4. 文字列の境界 ----------

#[test]
fn string_edges_roundtrip_in_both_formats() {
    // 制御文字 (0x00..=0x1f) 全部 + 引用符 + backslash + DEL + 非 ASCII。
    let mut ctl = String::new();
    for c in 0u8..0x20 {
        ctl.push(c as char);
    }
    let tricky = format!("{ctl}\"q\"\\b\\ \"\u{7f}日本語🎯é\u{2028}\u{2029}");
    assert_roundtrip(&Frame::ServerInfo {
        model: tricky.clone(),
        model_id: tricky.clone(),
        quant: tricky,
        slots: 1,
        context: 2,
        layers: 3,
    });

    // 長大な ASCII (1 MiB) とマルチバイト (64 KiB 文字 = 192 KiB)。
    let long_ascii = "a".repeat(1024 * 1024);
    assert_roundtrip(&Frame::ServerInfo {
        model: long_ascii.clone(),
        model_id: String::new(),
        quant: "q".into(),
        slots: 0,
        context: 0,
        layers: 0,
    });
    let long_mb = "あ".repeat(64 * 1024);
    assert_roundtrip(&Frame::ServerInfo {
        model: long_mb.clone(),
        model_id: long_mb.clone(),
        quant: String::new(),
        slots: u32::MAX,
        context: 0,
        layers: u32::MAX,
    });

    // 同じ長大文字列を NDJSON ストリーム経由でも読める。
    let text = format!(
        "{}\n",
        frame_to_ndjson(&Frame::ServerInfo {
            model: long_ascii,
            model_id: String::new(),
            quant: "q".into(),
            slots: 0,
            context: 0,
            layers: 0,
        })
    );
    let (frames, errors) = read_frames_ndjson(BufReader::new(text.as_bytes()));
    assert!(
        errors.is_empty(),
        "長大文字列の NDJSON でエラー: {errors:?}"
    );
    assert_eq!(frames.len(), 1);
    assert_eq!(
        frames[0].encode(),
        Frame::decode(&frames[0].encode()).unwrap().encode()
    );
}

#[test]
fn oversized_string_frame_is_rejected_without_panic() {
    // 1 フレーム上限ちょうどの文字列は encode できるが、全体が上限を超える
    // ので decode は Err (panic しない)。
    let huge = "x".repeat(MAX_FRAME_BYTES);
    let f = Frame::ServerInfo {
        model: huge.clone(),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    };
    let bytes = f.encode();
    assert!(
        bytes.len() > MAX_FRAME_BYTES,
        "上限を超えるフレームを作れていない"
    );
    let err = Frame::decode(&bytes).expect_err("上限超過フレームが通ってしまった");
    assert!(err.contains("too large"), "想定外のエラー: {err}");

    // NDJSON 側は行長上限で落ちる。
    let line = frame_to_ndjson(&f);
    assert!(line.len() > MAX_NDJSON_LINE_BYTES);
    let err = parse_frame_line(&line).expect_err("上限超過の NDJSON 行が通ってしまった");
    assert!(err.contains("line too long"), "想定外のエラー: {err}");

    // 上限内 (1 MiB) なら両形式とも通る (対照)。
    let ok = Frame::ServerInfo {
        model: "x".repeat(1024 * 1024),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    };
    assert_roundtrip(&ok);
}

// ---------- 5. u64 の精度 (NDJSON は f64 を経由しない) ----------

#[test]
fn u64_max_is_written_as_exact_decimal_in_ndjson() {
    let f = Frame::Step {
        width: u32::MAX,
        ns: u64::MAX,
    };
    let line = frame_to_ndjson(&f);
    assert!(
        line.contains("\"ns\":18446744073709551615"),
        "u64::MAX が 10 進のまま書かれていない: {line}"
    );
    assert!(
        line.contains("\"width\":4294967295"),
        "u32::MAX が 10 進のまま書かれていない: {line}"
    );
    assert_eq!(parse_frame_line(&line).expect("parse"), f);

    // u64::MAX の隣の値でも 1 の位が落ちない (f64 経由なら 2^64 に丸まる)。
    for ns in [u64::MAX, u64::MAX - 1, 1u64 << 63, (1u64 << 63) - 1] {
        let f = Frame::Step { width: 0, ns };
        let line = frame_to_ndjson(&f);
        assert!(
            line.contains(&format!("\"ns\":{ns}")),
            "ns={ns} の表記が違う: {line}"
        );
        assert_eq!(parse_frame_line(&line).expect("parse"), f, "ns={ns} の往復");
    }
}

// ---------- 6. 生成関数 (実経路) の出力を境界 float で往復 ----------

#[test]
fn constructor_frames_from_boundary_floats_roundtrip() {
    // role_act_frame: -0.0 / 最小非正規 / 最小正規 / Inf を混ぜる。
    let roles = [
        -0.0,
        f32::from_bits(0x0000_0001), // 最小非正規
        f32::MIN_POSITIVE,           // 最小正規
        f32::INFINITY,
        1.0,
    ];
    assert_roundtrip(&role_act_frame(0, roles));
    assert_roundtrip(&role_act_frame(u16::MAX, [0.0; 5]));
    // 全部 -0.0 でも 0 に落ちて往復する。
    assert_roundtrip(&role_act_frame(1, [-0.0; 5]));

    // layer_act_frame: 非有限は捨て、-0.0 と非正規は |x| が 0 でないので残る。
    let x = [
        -0.0,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x8000_0001),
        f32::NAN,
        f32::INFINITY,
        2.0,
        -3.0,
    ];
    let mut scratch = Vec::new();
    let f = layer_act_frame(7, &x, 64, &mut scratch);
    assert_roundtrip(&f);
    match &f {
        Frame::LayerAct { idx, val, .. } => {
            assert!(!idx.contains(&3), "NaN が idx に混ざった: {idx:?}");
            assert!(!idx.contains(&4), "Inf が idx に混ざった: {idx:?}");
            assert!(
                idx.contains(&5) && idx.contains(&6),
                "有限値が落ちた: {idx:?}"
            );
            assert_eq!(idx.len(), val.len(), "idx と val の長さが違う");
            // 最大は 3.0 なので 3.0 -> 1.0 (0x3c00) が入る。
            assert!(val.contains(&0x3c00), "正規化最大が 1.0 でない: {val:?}");
        }
        other => panic!("LayerAct でない: {other:?}"),
    }

    // router_topk_frame: 重みの境界 (NaN は total_cmp で最上位、Inf は f16 の Inf)。
    let sel = [0usize, 1, 2, 3, 70000];
    let w = [
        -0.0f32,
        f32::from_bits(0x0000_0001),
        f32::INFINITY,
        0.5,
        f32::NAN,
    ];
    assert_roundtrip(&router_topk_frame(9, &sel, &w));
    assert_roundtrip(&router_topk_frame(9, &[], &[]));

    // expert_residency_frame / expert_skip_frame: 上限本数と u16 飽和。
    let many: Vec<u16> = (0..(RESIDENCY_MAX as u16 + 8)).collect();
    assert_roundtrip(&expert_residency_frame(3, &many));
    assert_roundtrip(&expert_skip_frame(3, &[0usize, 70000, 65535]).expect("skip frame"));
    assert!(expert_skip_frame(3, &[]).is_none());
}
