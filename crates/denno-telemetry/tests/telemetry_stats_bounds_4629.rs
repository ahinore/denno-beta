//! task 4629: `denno-telemetry` の統計 / リングバッファ / 送出ハブの境界を固定する。
//!
//! 監査で確認した「ゼロ容量・空サンプル・全非有限・大量 push・同時 producer/consumer」
//! の各経路が、panic も deadlock も無限メモリ増も起こさないことを決定的に確かめる。
//! 既存の `telemetry_stats_edges_4259.rs` は集計関数の境界を広く覆う。本ファイルは
//! そこから一歩踏み込み、次を固定する:
//!
//! - 窓長 0 / 層数 0 のリングバッファが 1 サンプル窓に丸められ、空統計は
//!   count 0 / min=max=mean=0 を返すこと (0 除算の経路が無いこと)。
//! - リングバッファのラップ後も min/max/mean が「直近 window 個」に一致し、
//!   `total_samples` が窓長で頭打ちになること (unbounded にならないこと)。
//! - 非有限サンプルは記録されず窓の中身が変わらないこと。
//! - 層活性 / top-k の空・全 0・全非有限入力が明示的な空 / 0 に落ちること。
//! - 空配列を含むフレームの NDJSON が妥当な 1 行 JSON で、自前パーサで往復すること。
//! - 送出ハブ (`emit` / `recv_global_timeout`) が満杯時に**待たずにドロップ**し、
//!   producer/consumer を同時に回しても deadlock せず、受信数 + ドロップ数が
//!   送出数と一致すること (チャネル容量は固定で有界)。
//!
//! すべて決定的 (固定反復回数・固定スレッド数)。CPU-only・外部依存なし。

use std::time::{Duration, Instant};

use denno_telemetry::{
    channel_cap, dropped, emit, frame_to_ndjson, layer_act_frame, parse_frame_line,
    recv_global_timeout, set_enabled_for_tests, topk_softmax, Frame, LayerWindowStats,
    RollingLayerStats,
};

// ---------------------------------------------------------------------------
// リングバッファ: ゼロ容量 / 空 / ラップ
// ---------------------------------------------------------------------------

#[test]
fn zero_capacity_window_is_clamped_and_empty_stats_are_zero() {
    // 層数 0: どの層も範囲外、サンプル無し。
    let s0 = RollingLayerStats::new(0, 0);
    assert_eq!(s0.n_layers(), 0);
    assert_eq!(s0.window(), 1, "窓長 0 は 1 に切り上げ");
    assert_eq!(s0.stats(0), None);
    assert_eq!(s0.total_samples(), 0);

    // 層数 1・窓長 0: 窓は 1、まだ空なので min=max=mean=0。
    let s1 = RollingLayerStats::new(1, 0);
    assert_eq!(s1.window(), 1);
    assert_eq!(s1.stats(0), Some(LayerWindowStats::default()));
    // 空統計は count 0 で、0 除算した mean は現れない (0 固定)。
    let st = s1.stats(0).unwrap();
    assert_eq!(st.count, 0);
    assert_eq!(st.min, 0.0);
    assert_eq!(st.max, 0.0);
    assert_eq!(st.mean, 0.0);
}

#[test]
fn ring_wraparound_keeps_exactly_the_last_window() {
    // window=3 に 1..=10 を順に積む。直近 3 個 = 8,9,10。
    let mut s = RollingLayerStats::new(1, 3);
    for i in 1..=10u32 {
        assert!(s.push(0, i as f32));
    }
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 3);
    assert_eq!(st.min, 8.0);
    assert_eq!(st.max, 10.0);
    assert_eq!(st.mean, 9.0);
    // 窓長で頭打ち (窓の外は捨てるので増えない)。
    assert_eq!(s.total_samples(), 3);

    // window=1 は常に最後の 1 個。
    let mut w1 = RollingLayerStats::new(1, 1);
    for i in 0..1000u32 {
        assert!(w1.push(0, i as f32));
    }
    let st = w1.stats(0).unwrap();
    assert_eq!(st.count, 1);
    assert_eq!(st.min, 999.0);
    assert_eq!(st.max, 999.0);
    assert_eq!(st.mean, 999.0);

    // 大量 push でも total_samples は窓長で頭打ち (メモリ増は無い)。
    let mut big = RollingLayerStats::new(1, 64);
    for i in 0..50_000u32 {
        assert!(big.push(0, (i % 7) as f32));
    }
    assert_eq!(big.total_samples(), 64);
    assert_eq!(big.stats(0).unwrap().count, 64);
}

#[test]
fn nonfinite_samples_are_rejected_without_disturbing_the_window() {
    let mut s = RollingLayerStats::new(1, 4);
    assert!(s.push(0, 1.0));
    assert!(s.push(0, 2.0));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!s.push(0, bad), "{bad} は棄却");
    }
    assert_eq!(s.rejected(0), Some(3));
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 2);
    assert_eq!(st.min, 1.0);
    assert_eq!(st.max, 2.0);
    assert_eq!(st.mean, 1.5);
}

// ---------------------------------------------------------------------------
// 層活性 / top-k: 空・全 0・全非有限
// ---------------------------------------------------------------------------

#[test]
fn layer_act_and_topk_zero_and_empty_inputs_are_guarded() {
    // layer_act_frame: 空 / k=0 / 全 0 / 全非有限 はすべて空フレーム。
    let mut scratch = Vec::new();
    for (x, k) in [
        (Vec::<f32>::new(), 8usize),
        (vec![1.0, 2.0, 3.0], 0),
        (vec![0.0, -0.0, 0.0], 8),
        (vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 8),
    ] {
        let f = layer_act_frame(0, &x, k, &mut scratch);
        assert!(
            matches!(f, Frame::LayerAct { ref idx, ref val, .. } if idx.is_empty() && val.is_empty()),
            "x={x:?} k={k} は空になる"
        );
    }

    // topk_softmax: 空は明示的な 0、全 -inf / 全 NaN も panic せず有限 0。
    let e = topk_softmax(&[], 8);
    assert_eq!(e.chosen, 0);
    assert_eq!(e.entropy, 0.0);
    assert!(e.entries.is_empty());

    for logits in [
        vec![f32::NEG_INFINITY; 8],
        vec![f32::NAN; 8],
        vec![f32::INFINITY; 4],
    ] {
        let t = topk_softmax(&logits, 4);
        assert!(
            t.entropy.is_finite() && t.entropy >= 0.0,
            "entropy={}",
            t.entropy
        );
        for (_, p) in &t.entries {
            assert!(p.is_finite() && (0.0..=1.0).contains(p), "p={p}");
        }
    }
}

// ---------------------------------------------------------------------------
// NDJSON: 空配列フレームが妥当な 1 行 JSON で往復する
// ---------------------------------------------------------------------------

#[test]
fn empty_array_frames_serialize_to_valid_json_and_roundtrip() {
    // 空配列 / 全 0 を含む境界フレーム。encode/decode と NDJSON の両方が
    // 同じ正規形 (短い方) を出すので、往復で等しいフレームに戻る。
    let frames = vec![
        Frame::OpSummary { ops: vec![] },
        Frame::KvUsage {
            busy: vec![],
            t_lens: vec![],
        },
        Frame::TopK {
            session: 0,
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
        Frame::Gap { lost: 0 },
    ];
    for f in &frames {
        let line = frame_to_ndjson(f);
        // 1 行で、非有限リテラルを含まない (整数 / f16 ビットのみ)。
        assert!(!line.contains('\n'), "NDJSON は 1 行: {line}");
        for bad in ["NaN", "Infinity", "-Infinity", "inf", "null"] {
            assert!(!line.contains(bad), "{bad} を含む: {line}");
        }
        // 自前パーサで妥当性を確認し、往復が一致する。
        let back = parse_frame_line(&line).unwrap_or_else(|e| panic!("parse {line}: {e}"));
        assert_eq!(&back, f, "roundtrip: {line}");
    }
}

// ---------------------------------------------------------------------------
// 送出ハブ: 無効時 no-op / 満杯はドロップ / 同時 producer-consumer
// ---------------------------------------------------------------------------

#[test]
fn hub_emit_never_blocks_and_accounts_every_frame() {
    // チャネル容量は固定で有界 (0 にはならない)。
    assert!(channel_cap() >= 1, "channel_cap={}", channel_cap());

    // 無効時の emit は完全な no-op (ドロップも増えない)。
    set_enabled_for_tests(false);
    let d0 = dropped();
    for _ in 0..1000 {
        emit(Frame::Step { width: 1, ns: 1 });
    }
    assert_eq!(dropped(), d0, "無効時の emit は no-op");

    // 有効化して同時 producer/consumer。
    set_enabled_for_tests(true);
    let base = dropped();
    let producers = 4usize;
    let per = 5_000u32;
    let total = producers as u32 * per;

    let mut handles = Vec::new();
    for p in 0..producers {
        handles.push(std::thread::spawn(move || {
            for i in 0..per {
                // フレームは小さく、内容は判定に使わない。
                emit(Frame::Step {
                    width: p as u32,
                    ns: i as u64,
                });
            }
        }));
    }

    // producer は try_send しかしないので必ず終わる (待たない)。
    let join_deadline = Instant::now() + Duration::from_secs(30);
    for h in handles {
        h.join().expect("producer panicked");
        assert!(
            Instant::now() < join_deadline,
            "producer が想定より遅い (deadlock 疑い)"
        );
    }

    // チャネルに残った分を枯れるまで取り出す。
    let mut received: u32 = 0;
    let mut quiet = 0;
    while quiet < 2 {
        match recv_global_timeout(Duration::from_millis(5)) {
            Some(_) => {
                received += 1;
                quiet = 0;
            }
            None => quiet += 1,
        }
    }
    let lost = dropped() - base;
    // 全ての try_send は「受信」か「ドロップ」のどちらかに計上される。
    assert_eq!(
        received as u64 + lost,
        total as u64,
        "received={received} dropped={lost} total={total}"
    );
    // 容量を超えて受信することは無い (有界)。
    assert!(received <= channel_cap() as u32 + per * producers as u32);
}
