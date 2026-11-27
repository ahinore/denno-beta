//! task 1904: denno-telemetry のリングバッファ周回・並行 producer・reset 不変条件。
//!
//! 検証すること:
//!
//! - [`RollingLayerStats`] の固定長リングを容量の何周も超えて回しても、
//!   保持サンプル数が `層数 * 窓長` で頭打ちになり (有界メモリ)、
//!   `count` / `min` / `max` / `mean` が「直近 `window` 個」だけを反映する。
//! - 保持中のエントリから作ったフレーム列が単調な並び順のまま
//!   バイナリ encode -> decode を往復し、壊れた (torn) フレームにならない。
//! - 並行 producer が op 累積 (`add_op`) / 層 op 列 (`layer_begin` ..
//!   `layer_flush`) / リング push を同時に行い、別スレッドが
//!   snapshot (`stats`) と drain (`take_ops` / フレーム受信) を繰り返しても
//!   panic せず、torn フレーム 0 枚、op 時間の会計が保存される。
//! - 最後に `take_ops` が空になり、[`RollingLayerStats::reset`] /
//!   `reset_layer` で全層が空に戻る (clean reset)。
//! - 0 ops / 最大長文字列 / 0 ns / `u64::MAX` などの端ペイロードが往復する。
//!
//! 公開 API のみを使う。ハブはプロセス全体で 1 本なので、ハブを触るテストは
//! このファイル内の Mutex で直列化する。

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use denno_telemetry as telem;
use denno_telemetry::{Frame, RollingLayerStats, N_OPS};

/// グローバルハブを共有するテストを直列化する。
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// ハブに溜まっているフレームを全部取り出す (非ブロッキング)。
fn drain_all() -> Vec<Frame> {
    let mut out = Vec::new();
    while let Some(f) = telem::try_recv_nowait() {
        out.push(f);
    }
    out
}

/// 1 フレームをバイナリ往復し、ヘッダ・内容・再エンコードの一致を確かめる。
fn assert_frame_roundtrip(f: &Frame) {
    let enc = f.encode();
    assert!(enc.len() >= 6, "フレームが短すぎる: {enc:?}");
    assert_eq!(&enc[..4], &telem::MAGIC, "magic が違う");
    assert_eq!(enc[4], telem::VERSION, "version が違う");
    assert_eq!(enc[5], f.kind(), "kind バイトが違う");
    let dec = Frame::decode(&enc).unwrap_or_else(|e| panic!("decode 失敗: {e}"));
    assert_eq!(&dec, f, "バイナリ往復で内容が変わった");
    assert_eq!(dec.encode(), enc, "再エンコードでバイト列が変わった");
}

/// 層 `layer` の `i` 番目のサンプル値 (0.5 刻みなので f32 で厳密)。
fn sample(layer: usize, i: usize) -> f32 {
    layer as f32 * 10.0 + i as f32 * 0.5 - 100.0
}

/// リングを容量の何周も回しても有界で、直近窓だけを反映すること。
#[test]
fn ring_wraparound_many_cycles_is_bounded_and_keeps_latest_window() {
    const LAYERS: usize = 5;
    const WINDOW: usize = 12;
    const CYCLES: usize = 7;
    const PER_CYCLE: usize = WINDOW * 3;

    let mut ring = RollingLayerStats::new(LAYERS, WINDOW);
    assert_eq!(ring.n_layers(), LAYERS);
    assert_eq!(ring.window(), WINDOW);

    let mut retained: Vec<VecDeque<(usize, f32)>> = (0..LAYERS)
        .map(|_| VecDeque::with_capacity(WINDOW))
        .collect();
    let mut pushed = vec![0usize; LAYERS];

    for _cycle in 0..CYCLES {
        for _step in 0..PER_CYCLE {
            for layer in 0..LAYERS {
                let i = pushed[layer];
                let v = sample(layer, i);
                assert!(
                    ring.push(layer as u16, v),
                    "layer {layer} の push が拒否された"
                );
                pushed[layer] += 1;

                let dq = &mut retained[layer];
                if dq.len() == WINDOW {
                    dq.pop_front();
                }
                dq.push_back((i, v));

                // 有界メモリ: 保持数は 層数 * 窓長 を超えない。
                assert!(
                    ring.total_samples() <= LAYERS * WINDOW,
                    "リングが容量を超えて増えた: {}",
                    ring.total_samples()
                );
                let expected_total: usize = pushed.iter().map(|&n| n.min(WINDOW)).sum();
                assert_eq!(
                    ring.total_samples(),
                    expected_total,
                    "保持サンプル数の会計が違う"
                );
            }
        }
    }

    // 十分に回したので全層が満杯。
    assert_eq!(
        ring.total_samples(),
        LAYERS * WINDOW,
        "全層が窓長ぶん埋まっていない"
    );

    for layer in 0..LAYERS {
        let st = ring.stats(layer as u16).expect("層が範囲外");
        assert_eq!(st.count, WINDOW, "窓内サンプル数が違う");
        assert_eq!(
            ring.rejected(layer as u16),
            Some(0),
            "有限値だけなのに棄却された"
        );

        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        for &(_, v) in &retained[layer] {
            min = min.min(v);
            max = max.max(v);
            sum += v as f64;
        }
        assert_eq!(st.min, min, "layer {layer}: min が直近窓と違う");
        assert_eq!(st.max, max, "layer {layer}: max が直近窓と違う");
        let mean = (sum / WINDOW as f64) as f32;
        assert_eq!(st.mean, mean, "layer {layer}: mean が直近窓と違う");

        // 直近窓からフレームを作り、単調な並び順とバイナリ往復を確かめる。
        let mut wire = Vec::new();
        let mut frames = Vec::new();
        for &(i, v) in &retained[layer] {
            let f = Frame::Token {
                session: layer as u32,
                token: telem::f32_to_f16_bits(v) as u32,
                pos: i as u32,
            };
            wire.extend_from_slice(&f.encode());
            frames.push(f);
        }
        let mut off = 0usize;
        let mut prev: Option<u32> = None;
        for (n, expected) in frames.iter().enumerate() {
            let end = off + expected.encode().len();
            assert!(end <= wire.len(), "wire が途中で切れた (frame {n})");
            let dec = Frame::decode(&wire[off..end]).unwrap_or_else(|e| panic!("decode: {e}"));
            assert_eq!(&dec, expected, "保持エントリの復号が違う");
            let Frame::Token { pos, .. } = dec else {
                panic!("Token 以外に化けた");
            };
            if let Some(p) = prev {
                assert!(pos > p, "並び順が単調でない: {p} -> {pos}");
            }
            prev = Some(pos);
            off = end;
        }
        assert_eq!(off, wire.len(), "wire の末尾に余りがある");

        // LayerAct も保持エントリ数ぶん往復する (idx 昇順・val 同数)。
        let idx: Vec<u32> = retained[layer].iter().map(|&(i, _)| i as u32).collect();
        let val: Vec<u16> = retained[layer]
            .iter()
            .map(|&(_, v)| telem::f32_to_f16_bits(v))
            .collect();
        let act = Frame::LayerAct {
            layer: layer as u16,
            idx,
            val,
        };
        assert_frame_roundtrip(&act);
    }

    // 非有限値は記録せず棄却回数だけ増やし、保持数は変わらない。
    let before = ring.total_samples();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!ring.push(0, bad), "非有限値を受け付けた: {bad}");
    }
    assert_eq!(ring.rejected(0), Some(3));
    assert_eq!(ring.rejected_total(), 3);
    assert_eq!(ring.total_samples(), before, "非有限値で保持数が増えた");

    // 範囲外の層は push false / stats None。
    assert!(!ring.push(LAYERS as u16, 1.0));
    assert!(ring.stats(LAYERS as u16).is_none());

    // 窓長 0 は 1 に切り上がる。
    let tiny = RollingLayerStats::new(1, 0);
    assert_eq!(tiny.window(), 1);
}

/// 並行 producer の op / 層 op 列 / リング push と snapshot / drain 読み。
#[test]
fn concurrent_producers_snapshot_and_drain_keep_invariants() {
    let _s = serial();
    telem::set_enabled_for_tests(true);
    assert!(telem::enabled(), "テレメトリを有効化できていない");
    let _ = drain_all();

    const THREADS: usize = 4;
    const ROUNDS: usize = 400;
    const OPS_PER_LAYER: usize = 6;
    const WINDOW: usize = 32;

    let total_frames = THREADS * ROUNDS;
    assert!(
        total_frames < telem::channel_cap(),
        "ハブ容量を超える枚数を出すとドロップする (total {total_frames})"
    );

    let ring = Arc::new(Mutex::new(RollingLayerStats::new(THREADS, WINDOW)));
    let done = Arc::new(AtomicBool::new(false));
    let d0 = telem::dropped();

    let (acc, snapshots) = thread::scope(|s| {
        let reader = {
            let ring = Arc::clone(&ring);
            let done = Arc::clone(&done);
            s.spawn(move || {
                // op 累積の drain とリングの snapshot を producer と並行に回す。
                let mut acc = [0u64; N_OPS];
                let mut snapshots = 0usize;
                loop {
                    for (op, ns) in telem::take_ops() {
                        assert!((op as usize) < N_OPS, "範囲外の op id: {op}");
                        acc[op as usize] = acc[op as usize]
                            .checked_add(ns)
                            .expect("op 累積が u64 を超えた");
                    }
                    {
                        let r = ring.lock().unwrap_or_else(|e| e.into_inner());
                        assert!(r.total_samples() <= THREADS * WINDOW, "リングが有界でない");
                        for layer in 0..THREADS {
                            let st = r.stats(layer as u16).expect("層が範囲外");
                            assert!(st.count <= WINDOW, "窓内サンプル数が窓長を超えた");
                        }
                        snapshots += 1;
                    }
                    if done.load(Ordering::Relaxed) {
                        // 最後の 1 回で取り残しを回収する。
                        for (op, ns) in telem::take_ops() {
                            acc[op as usize] = acc[op as usize]
                                .checked_add(ns)
                                .expect("op 累積が u64 を超えた");
                        }
                        break;
                    }
                    thread::sleep(Duration::from_micros(50));
                }
                (acc, snapshots)
            })
        };

        let mut producers = Vec::new();
        for t in 0..THREADS {
            let ring = Arc::clone(&ring);
            producers.push(s.spawn(move || {
                for r in 0..ROUNDS {
                    telem::layer_begin(t as u16);
                    for o in 0..OPS_PER_LAYER {
                        telem::record_layer_op(o, (r * OPS_PER_LAYER + o) as u64);
                    }
                    telem::add_op(t, 1);
                    telem::layer_flush();
                    let mut g = ring.lock().unwrap_or_else(|e| e.into_inner());
                    assert!(g.push(t as u16, r as f32), "リング push が拒否された");
                }
            }));
        }
        for p in producers {
            p.join().expect("producer が panic した");
        }
        done.store(true, Ordering::Relaxed);
        reader.join().expect("reader が panic した")
    });

    // op 時間の会計: 各 producer が 1 ずつ ROUNDS 回足したので、drain 合計は
    // op < THREADS が ROUNDS、それ以外は 0。取りこぼし・二重計上は無い。
    for (op, &ns) in acc.iter().enumerate() {
        let expected = if op < THREADS { ROUNDS as u64 } else { 0 };
        assert_eq!(ns, expected, "op {op} の会計が違う");
    }
    assert!(snapshots > 0, "snapshot が 1 回も走っていない");

    // フレームを drain し、torn 0 枚・producer ごとの順序を確かめる。
    let frames = drain_all();
    assert_eq!(frames.len(), total_frames, "受信枚数が違う");
    assert_eq!(telem::dropped(), d0, "容量内なのにドロップした");
    assert!(drain_all().is_empty(), "drain 後にフレームが残っている");

    let mut last_seq: Vec<Option<u64>> = vec![None; THREADS];
    for f in &frames {
        // バイナリ往復して torn が無いことを確かめる。
        assert_frame_roundtrip(f);
        let Frame::LayerRun { layer, ops } = f else {
            panic!("想定外のフレーム: {f:?}");
        };
        let layer = *layer as usize;
        assert!(layer < THREADS, "範囲外の層: {layer}");
        assert_eq!(
            ops.len(),
            OPS_PER_LAYER,
            "op 列が途中で切れている (torn frame)"
        );
        assert!(ops.iter().all(|&(op, _)| (op as usize) < N_OPS));
        let seq = ops[0].1 / OPS_PER_LAYER as u64;
        if let Some(prev) = last_seq[layer] {
            assert!(
                seq > prev,
                "producer {layer} の順序が崩れた: {prev} -> {seq}"
            );
        }
        last_seq[layer] = Some(seq);
    }
    assert!(
        last_seq.iter().all(|s| s.is_some()),
        "全 producer のフレームが届いていない"
    );

    // clean reset: op 累積は空、リングは全層 0 に戻る。
    assert!(
        telem::take_ops().is_empty(),
        "reset 後も op 累積が残っている"
    );
    {
        let mut r = ring.lock().unwrap_or_else(|e| e.into_inner());
        r.reset();
        assert_eq!(r.total_samples(), 0, "reset でサンプルが残った");
        assert_eq!(r.rejected_total(), 0, "reset で棄却カウンタが残った");
        for layer in 0..THREADS {
            assert_eq!(
                r.stats(layer as u16),
                Some(denno_telemetry::LayerWindowStats::default()),
                "reset 後も層 {layer} の統計が残っている"
            );
        }
        // reset_layer も 1 層だけ空にし、範囲外は false。
        assert!(r.push(1, 3.0));
        assert!(r.reset_layer(1));
        assert_eq!(r.total_samples(), 0);
        assert!(!r.reset_layer(THREADS as u16));
    }

    telem::set_enabled_for_tests(false);
}

/// 端ペイロード (0 ops / 最大長文字列 / 0 ns / u64::MAX) の往復。
#[test]
fn edge_payloads_roundtrip_without_loss() {
    // 0 要素のペイロード。
    let empty_frames = [
        Frame::OpSummary { ops: vec![] },
        Frame::LayerRun {
            layer: 0,
            ops: vec![],
        },
        Frame::LayerAct {
            layer: 0,
            idx: vec![],
            val: vec![],
        },
        Frame::Prefill {
            session: 0,
            prompt_tokens: 0,
            ns: 0,
            tokens: vec![],
        },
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
        Frame::RouterTopK {
            layer: 0,
            experts: vec![],
            weights: vec![],
        },
        Frame::ExpertResidency {
            layer: 0,
            in_vram: vec![],
        },
        Frame::ExpertSkip {
            layer: 0,
            experts: vec![],
        },
    ];
    for f in &empty_frames {
        assert_frame_roundtrip(f);
    }
    // 0 ops の OpSummary はヘッダ + count 0 の 7 バイト。
    assert_eq!(Frame::OpSummary { ops: vec![] }.encode().len(), 7);

    // 最大長に近い文字列 (u32 長プレフィクスで運ぶ)。マルチバイトも混ぜる。
    let long_ascii = "m".repeat(64 * 1024);
    let long_utf8 = "モデル".repeat(8 * 1024); // 3 バイト/文字
    let info = Frame::ServerInfo {
        model: format!("{long_ascii}{long_utf8}"),
        model_id: long_ascii.clone(),
        quant: long_utf8.clone(),
        slots: u32::MAX,
        context: u32::MAX,
        layers: u32::MAX,
    };
    assert_frame_roundtrip(&info);
    let Frame::ServerInfo {
        model,
        model_id,
        quant,
        ..
    } = Frame::decode(&info.encode()).expect("ServerInfo の復号")
    else {
        panic!("ServerInfo に化けた");
    };
    assert_eq!(model, format!("{long_ascii}{long_utf8}"));
    assert_eq!(model_id, long_ascii);
    assert_eq!(quant, long_utf8);

    // 0 ns (ゼロ所要時間) と u64::MAX カウンタ。
    let timing_frames = [
        Frame::Step { width: 0, ns: 0 },
        Frame::Step {
            width: 1,
            ns: u64::MAX,
        },
        Frame::Prefill {
            session: u32::MAX,
            prompt_tokens: 0,
            ns: 0,
            tokens: vec![0, u32::MAX],
        },
        Frame::Prefill {
            session: 1,
            prompt_tokens: 1,
            ns: u64::MAX,
            tokens: vec![u32::MAX],
        },
        Frame::OpSummary {
            ops: vec![(0, 0), (31, u64::MAX)],
        },
        Frame::LayerRun {
            layer: u16::MAX,
            ops: vec![(0, 0), (255, u64::MAX)],
        },
        Frame::SessionDone {
            session: u32::MAX,
            reason: u8::MAX,
            output_tokens: u32::MAX,
        },
        Frame::SessionAdmit {
            session: u32::MAX,
            slot: u32::MAX,
            prompt_tokens: u32::MAX,
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: u32::MAX,
            ram_experts: u32::MAX,
            ssd_reads: u32::MAX,
        },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: u16::MAX,
            gdn: u16::MAX,
            router: u16::MAX,
            shex: u16::MAX,
            ple: u16::MAX,
        },
        Frame::TopK {
            session: u32::MAX,
            chosen: u32::MAX,
            entropy_f16: u16::MAX,
            entries: vec![(u32::MAX, u16::MAX), (0, 0)],
        },
    ];
    for f in &timing_frames {
        assert_frame_roundtrip(f);
    }

    // 切り詰めは panic せず Err (最大長文字列の途中で切る)。
    let enc = info.encode();
    for cut in [0usize, 4, 6, enc.len() / 2, enc.len() - 1] {
        assert!(
            Frame::decode(&enc[..cut]).is_err(),
            "切り詰め ({cut} バイト) を成功扱いした"
        );
    }
}
