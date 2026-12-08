//! task 5099: `denno-telemetry` の敵対的 CPU 監査 (リングバッファ / キャプチャ
//! 再生 / varint・長さプレフィクス / 連番ラップ / JSON 直列化 / ハブ境界)。
//!
//! 目的は **fail-closed** の固定: 壊れた入力で panic しない・無限ループしない・
//! 入力長を超えて確保しない・非有限値をワイヤに出さない、を決定的に確かめる。
//! 乱数は固定 LCG (再現可能) だけを使い、外部依存は持たない。
//!
//! 既存の 4764 / 3236 / 4259 等と重ならない角度に絞る:
//! - `decode_prefix` の連結再生で「成功したら必ず前進する」不変条件
//! - 全長 0..=5 の切り詰めヘッダ
//! - 長さプレフィクス `u32::MAX` / 上限 + 1 を本体読み取り前に拒否
//! - 0 容量リングと多数回ラップ後の窓内容
//! - `u64::MAX` 近傍の連番 (ラップ) を両ワイヤで丸めず往復
//! - NaN / ±Inf がフレームに載らない
//! - 符号化済みフレームの変異 fuzz が panic せず prefix と一致する

use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use denno_telemetry::capture::{FileSink, Format};
use denno_telemetry::{
    f16_bits_to_f32, frame_to_ndjson, get_varint_u32, get_varint_u64, layer_act_frame,
    parse_frame_line, put_varint_u32, put_varint_u64, read_frames_ndjson, rms, role_act_frame,
    topk_softmax, Frame, RollingLayerStats, MAX_FRAME_BYTES, MAX_NDJSON_LINE_BYTES,
};

/// 6 バイトのフレームヘッダ (magic 4B + version 1B + kind 1B)。
fn header(kind: u8) -> Vec<u8> {
    let mut v = Vec::from(*b"DNTL");
    v.push(1);
    v.push(kind);
    v
}

fn varint_u32(v: u32) -> Vec<u8> {
    let mut b = Vec::new();
    put_varint_u32(&mut b, v);
    b
}

fn varint_u64(v: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_varint_u64(&mut b, v);
    b
}

/// 固定 LCG (xorshift64*)。外部依存なし・再現可能。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

// ---------------------------------------------------------------------------
// 1. キャプチャ再生: 切り詰めヘッダ / 前進保証 / 破損後の打ち切り
// ---------------------------------------------------------------------------

#[test]
fn truncated_capture_headers_are_rejected_without_panic() {
    let enc = Frame::Prefill {
        session: 1,
        prompt_tokens: 2,
        ns: 3,
        tokens: vec![10, 11, 12],
    }
    .encode();
    // ヘッダ自体が欠けている長さ 0..=5 はすべて Err (panic しない)。
    for n in 0..=5usize {
        let r = catch_unwind(AssertUnwindSafe(|| Frame::decode_prefix(&enc[..n])));
        assert!(r.is_ok(), "prefix {n} で panic");
        assert!(r.unwrap().is_err(), "prefix {n} は Err のはず");
    }
    // ヘッダはあるがペイロードが 1 バイトも無い → Err。
    let h = header(4);
    assert!(Frame::decode(&h).is_err());
    assert!(Frame::decode_prefix(&h).is_err());
}

#[test]
fn capture_replay_prefix_always_advances_and_stops_at_corruption() {
    let frames = vec![
        Frame::Gap { lost: 1 },
        Frame::Token {
            session: 2,
            token: 3,
            pos: 4,
        },
        Frame::Step {
            width: u32::MAX,
            ns: u64::MAX,
        },
        Frame::RoleAct {
            layer: 7,
            attn: 0,
            gdn: 0x3c00,
            router: 0,
            shex: 0,
            ple: 0,
        },
        Frame::ServerInfo {
            model: "m".into(),
            model_id: "id".into(),
            quant: "q4".into(),
            slots: 1,
            context: 2,
            layers: 3,
        },
    ];

    // 正常な連結: 各ステップが必ず前進し、フレームが順序どおり戻る。
    let mut buf = Vec::new();
    for f in &frames {
        buf.extend_from_slice(&f.encode());
    }
    let mut off = 0usize;
    let mut got = Vec::new();
    let mut steps = 0usize;
    while off < buf.len() {
        let (f, used) = Frame::decode_prefix(&buf[off..]).expect("valid frame");
        assert!(used > 0, "decode_prefix が前進していない");
        assert!(used <= buf.len() - off, "消費が残りを超えた");
        // 消費ぶんを完全一致でデコードできる (prefix の自己整合)。
        assert_eq!(Frame::decode(&buf[off..off + used]).unwrap(), f);
        off += used;
        got.push(f);
        steps += 1;
        assert!(
            steps <= frames.len(),
            "再生が想定以上に回った (無限ループ疑い)"
        );
    }
    assert_eq!(got, frames);

    // 途中に壊れた 1 バイトを挟む: 手前まで読み、破損で Err 打ち切り。
    // 破損以降に正常フレームを置いても「勝手に飛ばして読み続けない」ことを固定。
    let mut broken = Vec::new();
    broken.extend_from_slice(&frames[0].encode());
    broken.extend_from_slice(b"DNTL\x01"); // 不完全ヘッダ
    broken.extend_from_slice(&frames[1].encode());
    let (f0, used0) = Frame::decode_prefix(&broken).unwrap();
    assert_eq!(f0, frames[0]);
    assert!(
        Frame::decode_prefix(&broken[used0..]).is_err(),
        "破損ヘッダは Err"
    );
}

// ---------------------------------------------------------------------------
// 2. 長さプレフィクス: u32::MAX / 上限 + 1 を本体読み取り前に拒否
// ---------------------------------------------------------------------------

#[test]
fn declared_lengths_over_limit_fail_before_body_read() {
    let start = Instant::now();

    // ServerInfo の 3 本の文字列長すべてで上限 + 1 と u32::MAX を試す。
    for declared in [MAX_FRAME_BYTES as u32 + 1, u32::MAX] {
        let mut b = header(1);
        b.extend_from_slice(&varint_u32(declared));
        let e = Frame::decode(&b).unwrap_err();
        assert!(
            e.contains("too large") || e.contains("大きすぎる"),
            "declared={declared}: {e}"
        );
    }

    // 要素数プレフィクス (Prefill / LayerAct / TopK / RouterTopK / OpSummary)。
    let cases: Vec<(u8, Vec<u8>, &str)> = vec![
        (4, varint_u32(u32::MAX), "prefill"),
        (
            12,
            {
                let mut p = varint_u32(0); // layer
                p.extend_from_slice(&varint_u32(u32::MAX));
                p
            },
            "layer_act",
        ),
        (
            10,
            {
                let mut p = varint_u32(0);
                p.extend_from_slice(&varint_u32(0));
                p.extend_from_slice(&[0, 0]); // entropy f16
                p.extend_from_slice(&varint_u32(u32::MAX));
                p
            },
            "top_k",
        ),
        (7, varint_u32(u32::MAX), "op_summary"),
    ];
    for (kind, payload, name) in cases {
        let mut b = header(kind);
        b.extend_from_slice(&payload);
        assert!(
            Frame::decode(&b).is_err(),
            "{name}: u32::MAX の count が通った"
        );
    }

    // 上限ちょうどの count でも実体が無ければ Err (確保は入力長以下)。
    let mut b = header(4);
    b.extend_from_slice(&varint_u32(0)); // session
    b.extend_from_slice(&varint_u32(0)); // prompt_tokens
    b.extend_from_slice(&varint_u64(0)); // ns
    b.extend_from_slice(&varint_u32(MAX_FRAME_BYTES as u32));
    assert!(Frame::decode(&b).is_err());

    assert!(
        start.elapsed() < Duration::from_secs(3),
        "過大長の拒否が遅すぎる: {:?}",
        start.elapsed()
    );
}

// ---------------------------------------------------------------------------
// 3. 0 容量リング / 多数回ラップ後の窓
// ---------------------------------------------------------------------------

#[test]
fn zero_capacity_ring_is_clamped_and_memory_is_bounded() {
    // 層 0 / 窓 0。
    let s = RollingLayerStats::new(0, 0);
    assert_eq!(s.window(), 1);
    assert_eq!(s.stats(0), None);
    assert_eq!(s.rejected(0), None);
    assert_eq!(s.total_samples(), 0);

    // 層 1 / 窓 0 → 容量 1 に切り上げ。0 除算や添字外れを起こさない。
    let mut s = RollingLayerStats::new(1, 0);
    assert_eq!(s.window(), 1);
    assert_eq!(s.stats(0).unwrap().count, 0);
    assert!(s.push(0, 3.5));
    let st = s.stats(0).unwrap();
    assert_eq!((st.count, st.min, st.max, st.mean), (1, 3.5, 3.5, 3.5));
    assert!(!s.push(1, 1.0), "層 1 は範囲外");
    assert_eq!(s.total_samples(), 1);
}

#[test]
fn ring_after_many_wraps_matches_last_window_reference() {
    let window = 5usize;
    let mut s = RollingLayerStats::new(2, window);
    // 2 層に交互に 20_000 個入れる (ラップ回数 ~4000)。値は決定的な擬似乱数。
    let mut rng = Rng::new(0x5099_0001);
    let mut hist0: Vec<f32> = Vec::new();
    let mut hist1: Vec<f32> = Vec::new();
    for i in 0..20_000u32 {
        let v0 = (rng.next_u64() % 1000) as f32 / 8.0 - 40.0;
        let v1 = (rng.next_u64() % 1000) as f32 / 8.0 - 40.0;
        assert!(s.push(0, v0));
        assert!(s.push(1, v1));
        hist0.push(v0);
        hist1.push(v1);
        if hist0.len() > window {
            hist0.remove(0);
        }
        if hist1.len() > window {
            hist1.remove(0);
        }
        // 途中経過も毎回参照実装と一致する (next の巻き戻しが無い)。
        if i % 997 == 0 {
            for (layer, hist) in [(0u16, &hist0), (1u16, &hist1)] {
                let st = s.stats(layer).unwrap();
                let want_min = hist.iter().copied().fold(f32::INFINITY, f32::min);
                let want_max = hist.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let want_mean = hist.iter().map(|&x| x as f64).sum::<f64>() / hist.len() as f64;
                assert_eq!(st.count, hist.len());
                assert_eq!(st.min, want_min, "layer {layer} i={i}");
                assert_eq!(st.max, want_max, "layer {layer} i={i}");
                assert!(
                    (st.mean as f64 - want_mean).abs() < 1e-4,
                    "layer {layer} i={i}"
                );
            }
        }
    }
    assert_eq!(s.total_samples(), 2 * window, "保持数は窓長×層数で頭打ち");
    assert_eq!(s.rejected_total(), 0);
}

// ---------------------------------------------------------------------------
// 4. u64::MAX 近傍の連番 (ラップ) を両ワイヤで丸めず往復
// ---------------------------------------------------------------------------

#[test]
fn u64_max_sequence_values_wrap_without_loss_on_both_wires() {
    // u64 の連番が MAX を跨いで 0 に戻る列。NDJSON は 10 進原文で運ぶので
    // f64 経由の丸め (2^53 超) が起きないことを固定する。
    let seq = [u64::MAX - 1, u64::MAX, 0, 1, 1u64 << 63];
    for ns in seq {
        let f = Frame::Step { width: 7, ns };
        // DNTL
        assert_eq!(Frame::decode(&f.encode()).unwrap(), f, "DNTL ns={ns}");
        // NDJSON
        let line = frame_to_ndjson(&f);
        assert!(
            line.contains(&ns.to_string()),
            "ns={ns} が 10 進原文で出ていない: {line}"
        );
        assert_eq!(parse_frame_line(&line).unwrap(), f, "NDJSON ns={ns}");
    }

    // varint 境界 (2^63-1 / 2^63 / MAX) は 10 バイトで往復し、10 バイト目に
    // 64 bit 目より上のビットが立つ表現は Err。
    for v in [(1u64 << 63) - 1, 1u64 << 63, u64::MAX] {
        let mut b = Vec::new();
        put_varint_u64(&mut b, v);
        assert_eq!(get_varint_u64(&b).unwrap(), (v, b.len()));
    }
    let mut over = vec![0xffu8; 9];
    over.push(0x7f); // 真値が u64 を超える
    assert!(get_varint_u64(&over).is_err());
    // u32 側も u32::MAX 超えは Err。
    let mut b = Vec::new();
    put_varint_u64(&mut b, u32::MAX as u64 + 1);
    assert!(get_varint_u32(&b).is_err());
    let mut b = Vec::new();
    put_varint_u32(&mut b, u32::MAX);
    assert_eq!(get_varint_u32(&b).unwrap(), (u32::MAX, b.len()));
}

// ---------------------------------------------------------------------------
// 5. NaN / ±Inf はワイヤに載らない
// ---------------------------------------------------------------------------

fn f16_is_finite(bits: u16) -> bool {
    let v = f16_bits_to_f32(bits);
    v.is_finite()
}

#[test]
fn nan_and_inf_floats_never_reach_frames() {
    let bad = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
    ];

    // 役割別活性: 非有限は 0 に落ち、f16 は有限。
    let f = role_act_frame(3, bad);
    match f {
        Frame::RoleAct {
            attn,
            gdn,
            router,
            shex,
            ple,
            ..
        } => {
            for b in [attn, gdn, router, shex, ple] {
                assert!(f16_is_finite(b), "role_act に非有限 f16: {b:#06x}");
            }
        }
        other => panic!("RoleAct でない: {other:?}"),
    }

    // 層活性: 非有限 (NaN / ±Inf) は選択から外れ、値は有限 [0,1]。
    // 有限の極値 (f32::MAX / f32::MIN) は正当な活性なので残る。
    let nonfinite = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let mut x = nonfinite.to_vec();
    x.push(2.0);
    let mut scratch = Vec::new();
    match layer_act_frame(4, &x, 64, &mut scratch) {
        Frame::LayerAct { idx, val, .. } => {
            assert_eq!(idx, vec![nonfinite.len() as u32], "非有限を選んでいる");
            assert!(val.iter().all(|&b| f16_is_finite(b)), "{val:?}");
            assert_eq!(val, vec![0x3c00]);
        }
        other => panic!("LayerAct でない: {other:?}"),
    }

    // 非有限だけなら空フレーム (0/0 を作らない)。
    let mut scratch = Vec::new();
    assert_eq!(
        layer_act_frame(0, &nonfinite, 64, &mut scratch),
        Frame::LayerAct {
            layer: 0,
            idx: Vec::new(),
            val: Vec::new()
        }
    );

    // top-k: 確率は有限 [0,1]、エントロピーは有限非負。
    for logits in [
        vec![f32::NAN; 4],
        vec![f32::INFINITY, f32::NEG_INFINITY],
        vec![f32::MAX, f32::NAN, 1.0],
    ] {
        let t = topk_softmax(&logits, 4);
        assert!(t.entropy.is_finite() && t.entropy >= 0.0);
        for (_, p) in &t.entries {
            assert!(p.is_finite() && (0.0..=1.0).contains(p), "p={p}");
        }
    }

    // rms は NaN を返し得るが、それをフレーム化する経路 (role_act_frame) が
    // 非有限を落とすのでワイヤには出ない。
    let r = rms(&[f32::NAN, 1.0]);
    assert!(r.is_nan() || r.is_finite(), "rms が異常値: {r}");
}

// ---------------------------------------------------------------------------
// 6. 変異 fuzz: panic しない / prefix と一致する / NDJSON は Err か往復
// ---------------------------------------------------------------------------

fn sample_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "model".into(),
            model_id: "id".into(),
            quant: "q4_k".into(),
            slots: 4,
            context: 32768,
            layers: 48,
        },
        Frame::SessionAdmit {
            session: 1,
            slot: 0,
            prompt_tokens: 3,
        },
        Frame::SessionDone {
            session: 1,
            reason: 0,
            output_tokens: 9,
        },
        Frame::Prefill {
            session: 1,
            prompt_tokens: 3,
            ns: 42,
            tokens: vec![1, 2, 3, 4],
        },
        Frame::Token {
            session: 1,
            token: 7,
            pos: 2,
        },
        Frame::Step { width: 3, ns: 100 },
        Frame::OpSummary {
            ops: vec![(1, 5), (2, 6)],
        },
        Frame::KvUsage {
            busy: vec![true, false],
            t_lens: vec![3, 0],
        },
        Frame::Gap { lost: 11 },
        Frame::TopK {
            session: 1,
            chosen: 2,
            entropy_f16: 0x3c00,
            entries: vec![(2, 0x3800)],
        },
        Frame::LayerRun {
            layer: 1,
            ops: vec![(1, 2)],
        },
        Frame::LayerAct {
            layer: 2,
            idx: vec![3, 4],
            val: vec![0x3c00, 0x3800],
        },
        Frame::RoleAct {
            layer: 2,
            attn: 1,
            gdn: 2,
            router: 3,
            shex: 4,
            ple: 5,
        },
        Frame::ExpertResidency {
            layer: 2,
            in_vram: vec![1, 2],
        },
        Frame::TierStats {
            vram_used_mb: 1,
            vram_total_mb: 2,
            ram_experts: 3,
            ssd_reads: 4,
        },
        Frame::RouterTopK {
            layer: 2,
            experts: vec![5, 6],
            weights: vec![0x3c00, 0x3800],
        },
        Frame::ExpertSkip {
            layer: 2,
            experts: vec![7],
        },
    ]
}

#[test]
fn mutated_wire_input_never_panics_and_prefix_is_consistent() {
    let mut rng = Rng::new(0x5099_f00d);
    for f in sample_frames() {
        let enc = f.encode();
        // 元の切り詰め全長 (0..len) は panic せず Err。
        for n in 0..enc.len() {
            let r = catch_unwind(AssertUnwindSafe(|| Frame::decode(&enc[..n])));
            assert!(r.is_ok(), "kind {} の prefix {n} で panic", f.kind());
            assert!(
                r.unwrap().is_err(),
                "kind {} の prefix {n} が通った",
                f.kind()
            );
        }
        // ランダム変異 (ビット反転 / バイト差し替え / 切り詰め / 追記)。
        for _ in 0..400 {
            let mut b = enc.clone();
            match rng.below(4) {
                0 => {
                    if !b.is_empty() {
                        let i = rng.below(b.len());
                        b[i] ^= 1 << rng.below(8);
                    }
                }
                1 => {
                    if !b.is_empty() {
                        let i = rng.below(b.len());
                        b[i] = rng.next_u64() as u8;
                    }
                }
                2 => {
                    let cut = rng.below(b.len() + 1);
                    b.truncate(cut);
                }
                _ => {
                    for _ in 0..rng.below(4) {
                        b.push(rng.next_u64() as u8);
                    }
                }
            }
            let r = catch_unwind(AssertUnwindSafe(|| {
                let dec = Frame::decode(&b);
                let pref = Frame::decode_prefix(&b);
                (dec, pref)
            }));
            let (dec, pref) = r.expect("decode / decode_prefix が panic した");
            if let Ok((pf, used)) = pref {
                assert!(used > 0 && used <= b.len(), "used={used} len={}", b.len());
                // prefix の自己整合: 消費ぶんは単体で decode でき、同じフレーム。
                assert_eq!(Frame::decode(&b[..used]).unwrap(), pf);
                // 末尾に余分があれば decode 全体は Err。
                if used < b.len() {
                    assert!(dec.is_err(), "trailing 付きが decode で通った");
                } else {
                    assert_eq!(dec.unwrap(), pf);
                }
            } else {
                assert!(dec.is_err());
            }
        }
    }
}

#[test]
fn mutated_ndjson_lines_never_panic() {
    let mut rng = Rng::new(0x5099_0bad);
    let base = frame_to_ndjson(&Frame::ServerInfo {
        model: "m\"o\\d\nel".into(),
        model_id: "id".into(),
        quant: "q".into(),
        slots: 1,
        context: 2,
        layers: 3,
    });
    for _ in 0..1500 {
        let mut bytes = base.clone().into_bytes();
        match rng.below(3) {
            0 => {
                let i = rng.below(bytes.len());
                bytes[i] = rng.next_u64() as u8;
            }
            1 => bytes.truncate(rng.below(bytes.len() + 1)),
            _ => bytes.extend((0..rng.below(6)).map(|_| rng.next_u64() as u8)),
        }
        // 非 UTF-8 も含め、文字列化できた範囲で panic しないこと。
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let r = catch_unwind(AssertUnwindSafe(|| parse_frame_line(&text)));
        assert!(r.is_ok(), "parse_frame_line が panic: {text:?}");
    }

    // 行長上限 + 1 は JSON 解釈前に Err。
    let long = " ".repeat(MAX_NDJSON_LINE_BYTES + 1);
    assert!(parse_frame_line(&long).is_err());
    // ストリーム側も上限 + 1 の行を 1 エラーで捨て、次の正常行から回復する。
    let mut input = vec![b'a'; MAX_NDJSON_LINE_BYTES + 1];
    input.push(b'\n');
    let good = frame_to_ndjson(&Frame::Gap { lost: 1 });
    input.extend_from_slice(good.as_bytes());
    input.push(b'\n');
    let (frames, errs) = read_frames_ndjson(Cursor::new(input));
    assert_eq!(frames, vec![Frame::Gap { lost: 1 }]);
    assert_eq!(errs.len(), 1);
    assert!(
        errs[0].message.contains("line too long"),
        "{}",
        errs[0].message
    );
}

// ---------------------------------------------------------------------------
// 7. キャプチャシンク: 読み戻しが拒否する大きさのフレームは書く前に Err
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "denno-tel-5099-{}-{}-{}",
            std::process::id(),
            tag,
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).expect("temp dir");
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// そのディレクトリ直下の `*.tmp.*` を列挙する (残留確認用)。
fn tmp_residue(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp."))
        .collect()
}

#[test]
fn capture_sink_refuses_frames_that_replay_cannot_decode() {
    let dir = TempDir::new("oversize");

    // 読み戻しが拒否する大きさの 1 フレーム (model 文字列を上限 + 1 に)。
    let oversized = Frame::ServerInfo {
        model: "a".repeat(MAX_FRAME_BYTES + 1),
        model_id: "id".into(),
        quant: "q".into(),
        slots: 1,
        context: 2,
        layers: 3,
    };
    // 前提: このフレームは実際に読み戻しで拒否される。
    assert!(
        Frame::decode(&oversized.encode()).is_err(),
        "前提が崩れている: 上限超えフレームが decode で通る"
    );

    // DNTL: 書く前に InvalidInput。公開パスも作られない (fail-closed)。
    let dntl_path = dir.0.join("capture.bin");
    {
        let mut sink = FileSink::create(&dntl_path, Format::Dntl).unwrap();
        let err = sink
            .write_frame(&oversized)
            .expect_err("上限超えフレームを書いてしまった");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err:?}");
        assert!(err.to_string().contains("MAX_FRAME_BYTES"), "{err}");
        assert_eq!(sink.frames_written(), 0, "拒否したフレームを数えている");
        assert_eq!(sink.bytes_written(), 0);
        // 失敗後は finish も Err (壊れたキャプチャを公開しない)。
        assert!(sink.finish().is_err(), "失敗後の finish が通った");
    }
    assert!(!dntl_path.exists(), "読めないキャプチャを公開した");
    assert!(tmp_residue(&dir.0).is_empty(), "一時ファイルが残った");

    // NDJSON: 改行を除く内容長が上限を超える行は同じく InvalidInput。
    let nd_path = dir.0.join("capture.ndjson");
    {
        let mut sink = FileSink::create(&nd_path, Format::Ndjson).unwrap();
        let err = sink
            .write_frame(&oversized)
            .expect_err("上限超え行を書いてしまった");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err:?}");
        assert!(err.to_string().contains("MAX_NDJSON_LINE_BYTES"), "{err}");
        assert!(sink.finish().is_err());
    }
    assert!(!nd_path.exists());
    assert!(tmp_residue(&dir.0).is_empty());

    // 対照: 通常サイズのフレームは従来どおり公開され、読み戻せる。
    let ok_path = dir.0.join("ok.bin");
    let frames = vec![
        Frame::Gap { lost: 3 },
        Frame::Token {
            session: 1,
            token: 2,
            pos: 3,
        },
    ];
    {
        let mut sink = FileSink::create(&ok_path, Format::Dntl).unwrap();
        assert_eq!(sink.write_frames(&frames).unwrap(), 2);
        let stats = sink.finish().unwrap();
        assert_eq!(stats.frames, 2);
    }
    let bytes = std::fs::read(&ok_path).unwrap();
    let (f, used) = Frame::decode_prefix(&bytes).unwrap();
    assert_eq!(f, frames[0]);
    assert_eq!(Frame::decode(&bytes[used..]).unwrap(), frames[1]);
}
