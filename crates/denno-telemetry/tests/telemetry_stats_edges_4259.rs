//! task 4259: `denno-telemetry` の統計集計 (ローリング統計) と、
//! varint / f16 / NDJSON / DNTL の境界値・切り詰め入力の契約を固定する。
//!
//! 既存の `telemetry_contract_4039.rs` は「公開 API 全体の契約」を広く覆う。
//! 本ファイルはそのうち統計と直列化の**境界**に絞り、次を確かめる:
//!
//! - 空 / 1 サンプル / 全同値 / 未ソート / f32 極値 (0, -0, 非正規, MAX/MIN) /
//!   NaN・±Inf の棄却を `RollingLayerStats` が panic せず正しく集計すること。
//! - 集計補助 (`rms` / `normalize_roles` / `layer_act_frame` / `topk_softmax`) が
//!   極値でも有限値または明示的な 0 に落ち、panic しないこと。
//! - varint の全ビット長の往復と、切り詰め / u64 超過 / u32 超過が
//!   すべて `Err` (panic も整数オーバーフローもしない) であること。
//! - f16 の非正規〜正規〜無限大の境界帯で有限値がビット完全に往復すること。
//! - DNTL / NDJSON が境界値フレームを往復し、全プレフィックス切り詰めと
//!   壊れた行が panic せず `Err` になること。
//!
//! すべて決定的 (乱数は固定種 LCG)。CPU-only・外部依存なし。
//! プロセスグローバルなハブ / メトリクスには触れない (純関数のみ) ので、
//! 並列実行でも他のテストと干渉しない。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_telemetry::{
    expert_residency_frame, f16_bits_to_f32, f32_to_f16_bits, frame_to_ndjson, get_varint_u32,
    get_varint_u64, layer_act_frame, normalize_roles, parse_frame_line, put_varint_u32,
    put_varint_u64, rms, router_topk_frame, topk_softmax, Frame, LayerWindowStats,
    RollingLayerStats, MAX_NDJSON_LINE_BYTES,
};

/// 決定的な擬似乱数 (テスト内のみ)。
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

// ---------------------------------------------------------------------------
// RollingLayerStats: 空 / 単一 / 同値 / 未ソート
// ---------------------------------------------------------------------------

#[test]
fn rolling_stats_empty_single_and_identical() {
    // 空の窓は count 0 / min=max=mean=0。
    let mut s = RollingLayerStats::new(2, 4);
    assert_eq!(s.stats(0), Some(LayerWindowStats::default()));
    assert_eq!(s.stats(1), Some(LayerWindowStats::default()));
    assert_eq!(s.total_samples(), 0);
    // 範囲外 layer は None。
    assert_eq!(s.stats(2), None);

    // 1 サンプルは min=max=mean=その値。
    assert!(s.push(0, -7.5));
    let st = s.stats(0).unwrap();
    assert_eq!(
        st,
        LayerWindowStats {
            count: 1,
            min: -7.5,
            max: -7.5,
            mean: -7.5
        }
    );

    // 全同値は count が窓長に達しても min=max=mean が一定。
    for _ in 0..10 {
        assert!(s.push(1, 3.25));
    }
    let st = s.stats(1).unwrap();
    assert_eq!(st.count, 4, "窓長で頭打ち");
    assert_eq!(st.min, 3.25);
    assert_eq!(st.max, 3.25);
    assert_eq!(st.mean, 3.25);
    assert_eq!(s.total_samples(), 5);
}

#[test]
fn rolling_stats_unsorted_inputs_and_exact_window() {
    // 未ソートの並びでも min/max/mean は挿入順に依らない。
    let mut s = RollingLayerStats::new(1, 5);
    for v in [5.0f32, -2.0, 11.0, 0.0, 3.0] {
        assert!(s.push(0, v));
    }
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 5);
    assert_eq!(st.min, -2.0);
    assert_eq!(st.max, 11.0);
    assert_eq!(st.mean, 3.4); // (5-2+11+0+3)/5

    // 窓を 1 つ超えると最古の 1 個だけが落ちる (リングのラップ)。
    assert!(s.push(0, -100.0));
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 5);
    assert_eq!(st.min, -100.0);
    assert_eq!(st.max, 11.0);
    assert_eq!(st.mean, (-2.0 - 100.0 + 11.0 + 0.0 + 3.0) / 5.0);
    assert_eq!(s.total_samples(), 5);

    // window == 1 は常に最後の 1 個。
    let mut w1 = RollingLayerStats::new(1, 0); // 0 は 1 に切り上げ
    assert_eq!(w1.window(), 1);
    assert!(w1.push(0, 1.0));
    assert!(w1.push(0, 2.0));
    assert_eq!(
        w1.stats(0).unwrap(),
        LayerWindowStats {
            count: 1,
            min: 2.0,
            max: 2.0,
            mean: 2.0
        }
    );

    // push_slice は空スライスで 0 を返し、状態を変えない。
    let mut sl = RollingLayerStats::new(1, 4);
    assert_eq!(sl.push_slice(0, &[]), 0);
    assert_eq!(sl.total_samples(), 0);
    assert_eq!(sl.push_slice(0, &[1.0, 2.0, 3.0]), 3);
    assert_eq!(sl.stats(0).unwrap().count, 3);
}

// ---------------------------------------------------------------------------
// RollingLayerStats: f32 極値と非有限の棄却
// ---------------------------------------------------------------------------

#[test]
fn rolling_stats_extreme_f32_values() {
    let subnormal = f32::from_bits(1); // 最小非正規 ~1.4e-45
    let mut s = RollingLayerStats::new(1, 8);

    // 0 と -0 は別のビットだが数値としては等しい。
    assert!(s.push(0, 0.0));
    assert!(s.push(0, -0.0));
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 2);
    assert_eq!(st.min, 0.0);
    assert_eq!(st.max, 0.0);
    assert_eq!(st.mean, 0.0);

    // 非正規数もそのまま集計できる (f64 合計で潰れない)。
    let mut sub = RollingLayerStats::new(1, 2);
    assert!(sub.push(0, subnormal));
    assert!(sub.push(0, subnormal));
    let st = sub.stats(0).unwrap();
    assert_eq!(st.min.to_bits(), subnormal.to_bits());
    assert_eq!(st.max.to_bits(), subnormal.to_bits());
    assert_eq!(st.mean.to_bits(), subnormal.to_bits());

    // f32::MAX / f32::MIN は f64 合計なので mean が有限に収まる。
    let mut ext = RollingLayerStats::new(1, 2);
    assert!(ext.push(0, f32::MAX));
    assert!(ext.push(0, f32::MIN));
    let st = ext.stats(0).unwrap();
    assert_eq!(st.min, f32::MIN);
    assert_eq!(st.max, f32::MAX);
    assert!(st.mean.is_finite(), "mean={}", st.mean);
    assert_eq!(st.mean, 0.0);

    // 非有限は記録せず、棄却カウンタだけ増える。窓の中身は変わらない。
    let mut bad = RollingLayerStats::new(1, 3);
    assert!(bad.push(0, 1.0));
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!bad.push(0, v), "{v} は棄却");
    }
    assert_eq!(bad.rejected(0), Some(3));
    assert_eq!(bad.stats(0).unwrap().count, 1);
    assert_eq!(bad.stats(0).unwrap().mean, 1.0);

    // 大量 push でも count は窓長、min/max は直近窓の範囲。
    let mut big = RollingLayerStats::new(1, 16);
    for i in 0..100_000u32 {
        assert!(big.push(0, i as f32));
    }
    let st = big.stats(0).unwrap();
    assert_eq!(st.count, 16);
    assert_eq!(st.min, (100_000u32 - 16) as f32);
    assert_eq!(st.max, 99_999.0);
    assert_eq!(big.total_samples(), 16);
    // 拒否は 1 度も無い。
    assert_eq!(big.rejected_total(), 0);
}

#[test]
fn rolling_stats_reset_clears_window_and_rejections() {
    let mut s = RollingLayerStats::new(2, 4);
    assert!(s.push(0, 1.0));
    assert!(!s.push(0, f32::NAN)); // 非有限は棄却
    assert!(s.push(1, 2.0));
    assert_eq!(s.rejected_total(), 1);

    assert!(s.reset_layer(0));
    assert_eq!(s.stats(0).unwrap(), LayerWindowStats::default());
    assert_eq!(s.rejected(0), Some(0));
    // 他層は残る。
    assert_eq!(s.stats(1).unwrap().count, 1);

    s.reset();
    assert_eq!(s.total_samples(), 0);
    assert_eq!(s.rejected_total(), 0);
    assert!(!s.reset_layer(2), "範囲外は false");
}

// ---------------------------------------------------------------------------
// 集計補助: rms / normalize_roles / layer_act_frame / topk_softmax
// ---------------------------------------------------------------------------

#[test]
fn aggregate_helpers_extreme_values_are_guarded() {
    // rms: 空 / 単一 / 同値 / 未ソート / 極値。
    assert_eq!(rms(&[]), 0.0);
    assert_eq!(rms(&[5.0]), 5.0);
    assert_eq!(rms(&[2.0, 2.0, 2.0]), 2.0);
    assert!((rms(&[3.0, 4.0]) - 12.5f32.sqrt()).abs() < 1e-6);
    // 二乗和を f64 で持つので f32::MAX でも Inf に潰れない。
    assert_eq!(rms(&[f32::MAX]), f32::MAX);
    assert_eq!(rms(&[f32::MIN]), f32::MAX);
    let sub = f32::from_bits(1);
    assert_eq!(rms(&[sub]).to_bits(), sub.to_bits());
    // 非有限は伝播する (既存契約) が panic はしない。
    assert!(rms(&[f32::NAN]).is_nan());
    assert!(rms(&[f32::INFINITY]).is_infinite());

    // normalize_roles: 最大で割る。負・0・非有限は 0 に落ちる。
    assert_eq!(normalize_roles([0.0; 5]), [0.0; 5]);
    assert_eq!(normalize_roles([-1.0, -2.0, -3.0, -4.0, -5.0]), [0.0; 5]);
    assert_eq!(normalize_roles([f32::NAN; 5]), [0.0; 5]);
    assert_eq!(normalize_roles([f32::INFINITY; 5]), [0.0; 5]);
    let n = normalize_roles([f32::MAX, f32::MAX / 2.0, 0.0, -1.0, f32::NAN]);
    assert_eq!(n[0], 1.0);
    assert!((n[1] - 0.5).abs() < 1e-6);
    assert_eq!(n[2], 0.0);
    assert_eq!(n[3], 0.0);
    assert_eq!(n[4], 0.0);

    // layer_act_frame: k == 0 / 空 / 全 0 / 非有限のみは空。
    let mut scratch = vec![(9.0f32, 9u32); 8];
    for (x, k) in [
        (vec![1.0f32, 2.0], 0usize),
        (vec![], 4),
        (vec![0.0, -0.0], 4),
        (vec![f32::NAN, f32::INFINITY], 4),
    ] {
        let f = catch_unwind(AssertUnwindSafe(|| layer_act_frame(0, &x, k, &mut scratch)))
            .expect("layer_act_frame panicked");
        assert!(
            matches!(f, Frame::LayerAct { ref idx, ref val, .. } if idx.is_empty() && val.is_empty())
        );
    }
    // 極値でも val は [0,1] の f16。最大 |x| が 1.0。
    let x = [f32::MAX, -f32::MIN, 0.0, f32::from_bits(1)];
    let f = layer_act_frame(3, &x, usize::MAX, &mut scratch);
    let Frame::LayerAct { layer, idx, val } = f else {
        panic!("variant");
    };
    assert_eq!(layer, 3);
    assert_eq!(idx, vec![0, 1, 3]); // |0| は送らない
    assert_eq!(val.len(), idx.len());
    for &h in &val {
        let v = f16_bits_to_f32(h);
        assert!(v.is_finite() && (0.0..=1.0).contains(&v), "val={v}");
    }

    // topk_softmax: 空 / 単一 / 同値 / 非有限。確率とエントロピーは有限。
    assert_eq!(topk_softmax(&[], 8).entries.len(), 0);
    let one = topk_softmax(&[42.0], 8);
    assert_eq!(one.entries.len(), 1);
    assert!(one.entropy.is_finite());
    let ties = topk_softmax(&[1.0, 1.0, 1.0, 1.0], 4);
    assert!(ties.entropy.is_finite() && ties.entropy >= 0.0);
    for (_, p) in &ties.entries {
        assert!(p.is_finite() && (0.0..=1.0).contains(p), "p={p}");
    }
    let bad = topk_softmax(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0], 8);
    assert!(bad.entropy.is_finite() && bad.entropy >= 0.0);
    for (_, p) in &bad.entries {
        assert!(p.is_finite() && (0.0..=1.0).contains(p), "p={p}");
    }

    // 追加の補助 (expert_residency / router_topk) の極値も panic しない。
    let Frame::ExpertResidency { in_vram, .. } = expert_residency_frame(0, &[]) else {
        panic!("variant");
    };
    assert!(in_vram.is_empty());
    let Frame::RouterTopK {
        experts, weights, ..
    } = router_topk_frame(0, &[], &[])
    else {
        panic!("variant");
    };
    assert!(experts.is_empty() && weights.is_empty());
}

// ---------------------------------------------------------------------------
// varint: 境界の往復と切り詰め / オーバーフロー
// ---------------------------------------------------------------------------

#[test]
fn varint_all_bit_lengths_roundtrip() {
    // 各ビット長の最小・最大 (1..=64 bit) を往復する。
    let mut vals: Vec<u64> = vec![0, 1, 127, 128, 16383, 16384, u32::MAX as u64, u64::MAX];
    for bits in 1..=64u32 {
        let hi = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        vals.push(hi);
        vals.push(hi / 2);
    }
    vals.sort_unstable();
    vals.dedup();
    for v in vals {
        let mut b = Vec::new();
        put_varint_u64(&mut b, v);
        assert_eq!(get_varint_u64(&b).unwrap(), (v, b.len()), "u64 {v}");

        if v <= u32::MAX as u64 {
            let mut b32 = Vec::new();
            put_varint_u32(&mut b32, v as u32);
            assert_eq!(
                get_varint_u32(&b32).unwrap(),
                (v as u32, b32.len()),
                "u32 {v}"
            );
        }
    }
}

#[test]
fn varint_truncated_and_overflow_are_clean_err() {
    // u64::MAX の符号化 (10 バイト) の全プレフィックスは Err。
    let mut full = Vec::new();
    put_varint_u64(&mut full, u64::MAX);
    assert_eq!(full.len(), 10);
    for len in 0..full.len() {
        let r = catch_unwind(AssertUnwindSafe(|| get_varint_u64(&full[..len])));
        let r = r.expect("get_varint_u64 panicked on truncation");
        assert!(r.is_err(), "prefix {len} should be Err");
        assert!(get_varint_u32(&full[..len]).is_err(), "u32 prefix {len}");
    }

    // 10 バイト目で u64 を超える値 / 11 バイト以上は Err。
    assert!(get_varint_u64(&[0xff; 10]).is_err());
    assert!(get_varint_u64(&[0x80; 11]).is_err());
    assert!(get_varint_u64(&[0x80; 10]).is_err()); // 継続ビットのまま終わる

    // u32 を 1 だけ超える値は u32 版が拒否、u64 版は受理する。
    let mut over = Vec::new();
    put_varint_u64(&mut over, u32::MAX as u64 + 1);
    assert!(get_varint_u32(&over).is_err());
    assert_eq!(get_varint_u64(&over).unwrap().0, u32::MAX as u64 + 1);

    // 完全なランダムバイト列でも panic しない。
    let mut rng = Lcg::new(0x4259_0001);
    for _ in 0..5_000 {
        let n = (rng.next_u32() % 16) as usize;
        let mut b = vec![0u8; n];
        for x in b.iter_mut() {
            *x = rng.next_u32() as u8;
        }
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _ = get_varint_u64(&b);
            let _ = get_varint_u32(&b);
        }));
        assert!(r.is_ok(), "varint panicked on {b:?}");
    }
}

// ---------------------------------------------------------------------------
// f16: 境界帯のビット完全往復
// ---------------------------------------------------------------------------

#[test]
fn f16_boundary_bands_roundtrip_finite_bits() {
    let mut bands: Vec<u16> = Vec::new();
    bands.extend(0x0000..=0x07ff); // ±0, 非正規, 最小正規の手前まで
    bands.extend(0x3800..=0x3c10); // 0.5〜1 付近
    bands.extend(0x7b00..=0x7c10); // 最大正規〜Inf
    bands.extend(0xfb00..=0xfc10); // 負側
    for h in bands {
        let f = f16_bits_to_f32(h);
        let exp = (h >> 10) & 0x1f;
        if exp != 0x1f {
            assert_eq!(
                f32_to_f16_bits(f),
                h,
                "finite {h:#06x} -> {f} -> {:?}",
                f32_to_f16_bits(f)
            );
        } else if (h & 0x03ff) == 0 {
            assert_eq!(f32_to_f16_bits(f), h, "inf {h:#06x}");
        } else {
            // NaN は quiet NaN に正規化されるが、panic せず NaN のまま。
            assert!(f.is_nan(), "{h:#06x}");
        }
    }

    // 固定種のランダム f32 でも panic しない。
    let mut rng = Lcg::new(0x4259_f16f);
    for _ in 0..20_000 {
        let x = f32::from_bits(rng.next_u32());
        let h = catch_unwind(AssertUnwindSafe(|| f32_to_f16_bits(x)))
            .expect("f32_to_f16_bits panicked");
        let back = f16_bits_to_f32(h);
        if x.is_nan() {
            assert!(back.is_nan());
        } else if x.is_infinite() {
            assert_eq!(back, x);
        } else {
            assert!(back.is_finite() || back.is_infinite());
        }
    }
}

// ---------------------------------------------------------------------------
// DNTL: 境界値フレームの往復と全プレフィックス切り詰め
// ---------------------------------------------------------------------------

/// 各数値フィールドを u8/u16/u32/u64 の上限にしたフレーム。
fn boundary_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: String::new(),
            model_id: "m".repeat(1),
            quant: "q".to_string(),
            slots: u32::MAX,
            context: u32::MAX,
            layers: u32::MAX,
        },
        Frame::SessionAdmit {
            session: 0,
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
            tokens: vec![0, u32::MAX],
        },
        Frame::Token {
            session: 0,
            token: u32::MAX,
            pos: u32::MAX,
        },
        Frame::Step {
            width: u32::MAX,
            ns: u64::MAX,
        },
        Frame::OpSummary {
            ops: vec![(0, 0), (u8::MAX, u64::MAX)],
        },
        Frame::KvUsage {
            busy: vec![true, false],
            t_lens: vec![0, u32::MAX],
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TopK {
            session: u32::MAX,
            chosen: u32::MAX,
            entropy_f16: u16::MAX,
            entries: vec![(0, 0), (u32::MAX, u16::MAX)],
        },
        Frame::LayerRun {
            layer: u16::MAX,
            ops: vec![(u8::MAX, u64::MAX)],
        },
        Frame::LayerAct {
            layer: u16::MAX,
            idx: vec![0, u32::MAX],
            val: vec![0, u16::MAX],
        },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: u16::MAX,
            gdn: u16::MAX,
            router: u16::MAX,
            shex: u16::MAX,
            ple: u16::MAX,
        },
        Frame::ExpertResidency {
            layer: u16::MAX,
            in_vram: vec![0, u16::MAX],
        },
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: u32::MAX,
            ram_experts: u32::MAX,
            ssd_reads: u32::MAX,
        },
        Frame::RouterTopK {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
            weights: vec![0, u16::MAX],
        },
        Frame::ExpertSkip {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
        },
    ]
}

#[test]
fn dntl_boundary_frames_roundtrip_and_truncation_is_err() {
    for f in boundary_frames() {
        let enc = f.encode();
        assert_eq!(&enc[..4], &denno_telemetry::MAGIC);
        assert_eq!(enc[4], denno_telemetry::VERSION);
        assert_eq!(enc[5], f.kind());

        let dec = Frame::decode(&enc).unwrap_or_else(|e| panic!("{f:?}: {e}"));
        assert_eq!(dec, f, "{f:?}");
        assert_eq!(dec.encode(), enc, "canonical re-encode {f:?}");

        let (pfx, used) = Frame::decode_prefix(&enc).unwrap();
        assert_eq!(pfx, f);
        assert_eq!(used, enc.len());

        // 全プレフィックス: panic せず、完全長以外は Err。
        for len in 0..enc.len() {
            let r = catch_unwind(AssertUnwindSafe(|| Frame::decode_prefix(&enc[..len])));
            let r = r.expect("decode_prefix panicked on truncation");
            assert!(r.is_err(), "{f:?}: prefix {len} should be Err");
            assert!(
                Frame::decode(&enc[..len]).is_err(),
                "{f:?}: strict prefix {len}"
            );
        }
    }
}

#[test]
fn dntl_malformed_inputs_are_clean_err() {
    let cases: Vec<Vec<u8>> = vec![
        vec![],
        b"DNTL".to_vec(),
        b"DNTL\x01".to_vec(),
        b"XXXX\x01\x01".to_vec(),     // bad magic
        b"DNTL\x02\x01".to_vec(),     // bad version
        b"DNTL\x01\xff".to_vec(),     // unknown kind
        b"DNTL\x01\x09\x80".to_vec(), // gap の varint 切り詰め
    ];
    for b in cases {
        let r = catch_unwind(AssertUnwindSafe(|| Frame::decode(&b)));
        let r = r.expect("Frame::decode panicked");
        assert!(r.is_err(), "malformed should be Err: {b:?}");
    }

    // 巨大な長さ宣言は本体を読む前に拒否。
    let mut b = Vec::new();
    b.extend_from_slice(&denno_telemetry::MAGIC);
    b.push(denno_telemetry::VERSION);
    b.push(denno_telemetry::kind::SERVER_INFO);
    put_varint_u32(&mut b, u32::MAX);
    assert!(Frame::decode(&b).is_err());

    // 完全なランダムバイト列でも panic しない。
    let mut rng = Lcg::new(0x4259_d17);
    for _ in 0..2_000 {
        let n = (rng.next_u32() % 64) as usize;
        let mut b = vec![0u8; n];
        for x in b.iter_mut() {
            *x = rng.next_u32() as u8;
        }
        let r = catch_unwind(AssertUnwindSafe(|| Frame::decode_prefix(&b)));
        assert!(r.is_ok(), "random bytes panicked: {b:?}");
    }
}

// ---------------------------------------------------------------------------
// NDJSON: 境界値の往復と切り詰め / 壊れた行
// ---------------------------------------------------------------------------

#[test]
fn ndjson_boundary_frames_roundtrip() {
    for f in boundary_frames() {
        let line = frame_to_ndjson(&f);
        // 1 行で生の制御文字を含まない。
        assert!(!line.contains('\n') && !line.contains('\r'), "{line}");
        assert!(
            !line.chars().any(|c| (c as u32) < 0x20),
            "control in {line}"
        );

        let back = parse_frame_line(&line).unwrap_or_else(|e| panic!("{f:?}: {e}\n{line}"));
        let canonical = Frame::decode(&f.encode()).unwrap();
        assert_eq!(back, canonical, "{f:?}");
        assert_eq!(frame_to_ndjson(&back), line, "{f:?}");
    }
}

#[test]
fn ndjson_truncated_and_malformed_lines_are_clean_err() {
    for f in boundary_frames() {
        let line = frame_to_ndjson(&f);
        // 全バイトプレフィックスで panic しない (境界は char 単位でなくバイト)。
        let bytes = line.as_bytes();
        for len in 0..bytes.len() {
            // UTF-8 の途中で切れるプレフィックスは &str にできないので飛ばす。
            let Ok(cut) = std::str::from_utf8(&bytes[..len]) else {
                continue;
            };
            let r = catch_unwind(AssertUnwindSafe(|| parse_frame_line(cut)));
            let r = r.expect("parse_frame_line panicked on truncation");
            // 切り詰め行は Err (完全一致以外は受理しない)。
            assert!(r.is_err(), "{f:?}: prefix {len} should be Err: {cut:?}");
        }
    }

    // 明らかに壊れた行。
    let malformed = [
        "",
        " ",
        "{}",
        "null",
        "[]",
        "\"str\"",
        "{\"kind\":\"nope\"}",
        "{\"kind\":\"token\"}",
        "{\"kind\":\"gap\",\"lost\":-1}",
        "{\"kind\":\"gap\",\"lost\":1.5}",
        "{\"kind\":\"gap\",\"lost\":1e3}",
        "{\"kind\":\"gap\",\"lost\":18446744073709551616}",
        "{\"kind\":\"gap\",\"lost\":3}x",
        "{\"kind\":\"token\",\"session\":1,\"token\":2,\"pos\":3,}",
        "{\"kind\":\"role_act\",\"layer\":70000}",
        "{\"kind\":\"\u{1}\"}",
        "{\"kind\":\"gap\",\"lost\":1",
        "[1,2,3]",
        "not json",
    ];
    for s in malformed {
        let r = catch_unwind(AssertUnwindSafe(|| parse_frame_line(s)));
        let r = r.expect("parse_frame_line panicked on malformed input");
        assert!(r.is_err(), "should be Err: {s:?}");
    }

    // 深すぎるネストは panic せず Err (再帰爆発の歯止め)。
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    assert!(catch_unwind(AssertUnwindSafe(|| parse_frame_line(&deep)))
        .expect("panicked")
        .is_err());

    // 上限を超える行は JSON として解釈する前に Err。
    let huge = "x".repeat(MAX_NDJSON_LINE_BYTES + 1);
    let r = catch_unwind(AssertUnwindSafe(|| parse_frame_line(&huge)));
    assert!(r.expect("panicked on huge line").is_err());
}
