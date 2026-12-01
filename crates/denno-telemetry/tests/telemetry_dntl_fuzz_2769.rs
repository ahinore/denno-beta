//! task 2769: DNTL バイナリフレームの部分読み込み・切り詰めヘッダ・
//! 最大フレーム長ガード・決定的ファズ耐性を固定する。
//!
//! 検証すること:
//!
//! 1. **ストリーミング復元**: 複数フレームを連結した 1 本のバイト列を、
//!    1 バイトずつ / 乱数チャンク (1..17 B) で流し込んでも、一括で読んだ
//!    フレーム列とバイト一致で復元できること。
//! 2. **切り詰めヘッダ**: ヘッダ (magic/version/kind) が途中で切れた入力は
//!    panic せず `Err` になり、ストリーム末尾の不完全フレームも検出できること。
//! 3. **決定的ファズ**: magic/version を正しく保ったまま長さ・varint・
//!    ペイロードを壊した 2,000 本で panic せず、確保ピークが上限未満で、
//!    デコード時間が有界であること。
//! 4. **最大フレーム長ガード**: 8 MiB を超える長さプレフィクスは本体を読む前に
//!    `Err` になり、正常な大きめフレームは通ること。
//!
//! 「panic しない」は catch_unwind ではなく素で呼んで落ちたらテストが落ちる
//! ことで検証する (既存 `dntl_fuzz_1719.rs` / `codec_fuzz_1204.rs` と同じ方針)。

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use denno_telemetry::{
    kind, put_varint_u32, Frame, MAX_FRAME_BYTES, MAGIC, VERSION,
};

// ---------- 確保ピークの計測 ----------
//
// 壊れた長さプレフィクスを素通しする回帰は GB 級の確保を試みる。テスト中だけ
// 単一確保の最大サイズを記録し、上限未満であることを検証する。

struct PeakAlloc;

static TRACK: AtomicBool = AtomicBool::new(false);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: 実装は System アロケータへそのまま委譲し、追加で行うのは
// アトミックなピーク記録のみ。確保/解放の契約 (有効な layout / ptr) は
// System のものと同一で、ここでは何も変更しない。
unsafe impl GlobalAlloc for PeakAlloc {
    // SAFETY: 呼び出し元は GlobalAlloc の契約 (有効な layout) を守る。
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            PEAK.fetch_max(layout.size(), Ordering::Relaxed);
        }
        System.alloc(layout)
    }
    // SAFETY: 呼び出し元は GlobalAlloc の契約 (alloc が返した ptr と
    // 同じ layout) を守る。
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    // SAFETY: 呼び出し元は GlobalAlloc の契約 (有効な ptr / layout /
    // new_size) を守る。
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            PEAK.fetch_max(new_size, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: PeakAlloc = PeakAlloc;

/// グローバルな確保計測とテストを直列化する (計測窓に他テストの確保が
/// 混ざらないようにする)。
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn decode_tracked(buf: &[u8]) -> Result<Frame, String> {
    TRACK.store(true, Ordering::SeqCst);
    let res = Frame::decode_prefix(buf);
    TRACK.store(false, Ordering::SeqCst);
    res.map(|(f, _)| f)
}

/// 入力 1 本あたりの単一確保の上限。正当な decode は入力長しか確保しない。
const ALLOC_LIMIT: usize = 1024 * 1024;

// ---------- 決定的な擬似乱数 ----------

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u32() as usize) % n
        }
    }
}

// ---------- サンプル (全 17 kind) ----------

fn sample_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno-dev".into(),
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
            reason: 1,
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
            entropy_f16: 0x3c00,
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
            in_vram: vec![0, 1, 2, 3, 300, 511],
        },
        Frame::TierStats {
            vram_used_mb: 4_096,
            vram_total_mb: 8_192,
            ram_experts: 64,
            ssd_reads: 1_234_567,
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

/// サンプルを巡回させつつ、一部のフィールドを index で変えて重複を避ける。
/// 空ベクタのフレーム (OpSummary 等) も混ぜるため、周期的に空にする。
fn varied_frames(n: usize) -> Vec<Frame> {
    let base = sample_frames();
    (0..n)
        .map(|i| {
            let mut f = base[i % base.len()].clone();
            match &mut f {
                Frame::Token { session, pos, .. } => {
                    *session = (i % 7) as u32;
                    *pos = i as u32;
                }
                Frame::Step { width, .. } => {
                    *width = (i % 5) as u32;
                }
                Frame::Gap { lost } => {
                    *lost = (i % 300) as u32;
                }
                Frame::OpSummary { ops } if i % 5 == 0 => ops.clear(),
                Frame::KvUsage { busy, t_lens } if i % 5 == 0 => {
                    busy.clear();
                    t_lens.clear();
                }
                Frame::LayerRun { ops, .. } if i % 5 == 0 => ops.clear(),
                Frame::LayerAct { idx, val, .. } if i % 5 == 0 => {
                    idx.clear();
                    val.clear();
                }
                Frame::ExpertResidency { in_vram, .. } if i % 5 == 0 => in_vram.clear(),
                Frame::RouterTopK {
                    experts, weights, ..
                } if i % 5 == 0 => {
                    experts.clear();
                    weights.clear();
                }
                Frame::ExpertSkip { experts, .. } if i % 5 == 0 => experts.clear(),
                Frame::Prefill { tokens, .. } if i % 5 == 0 => tokens.clear(),
                _ => {}
            }
            f
        })
        .collect()
}

fn concatenate(frames: &[Frame]) -> Vec<u8> {
    let mut stream = Vec::new();
    for f in frames {
        stream.extend_from_slice(&f.encode());
    }
    stream
}

/// 一括読み (基準): 連結ストリームを先頭から 1 枚ずつ復元する。
fn decode_all(stream: &[u8]) -> Vec<Frame> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < stream.len() {
        let (f, used) = Frame::decode_prefix(&stream[off..]).unwrap_or_else(|e| {
            panic!("frame at {off} failed to decode: {e} (total {} B)", stream.len())
        });
        assert!(used >= 6, "consumed too few bytes at {off}");
        assert_eq!(
            &stream[off..off + used],
            f.encode().as_slice(),
            "frame at {off} is not the canonical encoding"
        );
        off += used;
        out.push(f);
    }
    assert_eq!(off, stream.len(), "trailing bytes after last frame");
    out
}

// ---------- ストリーミング復元 ----------

/// チャンクを流し込むたびに復元できたフレームを返す増分デコーダ。
///
/// `decode_prefix` は不完全入力を `Err` で返すので、`Err` は「もっとバイトが
/// 必要」としてバッファに残す。`finish` で未消費バイトが残れば、そのストリーム
/// は不完全 (切り詰め) と判定する。
struct StreamDecoder {
    buf: Vec<u8>,
    off: usize,
}

impl StreamDecoder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            off: 0,
        }
    }

    fn push(&mut self, chunk: &[u8]) -> Vec<Frame> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        loop {
            let avail = &self.buf[self.off..];
            if avail.len() < 6 {
                break;
            }
            match Frame::decode_prefix(avail) {
                Ok((f, used)) => {
                    assert_eq!(
                        &avail[..used],
                        f.encode().as_slice(),
                        "streamed frame at {} is not canonical",
                        self.off
                    );
                    self.off += used;
                    out.push(f);
                }
                // 不完全 (または壊れた) フレーム: 次のチャンクを待つ。
                Err(_) => break,
            }
        }
        out
    }

    /// 未消費バイト数。0 なら全フレームを復元済み。
    fn pending(&self) -> usize {
        self.buf.len() - self.off
    }
}

fn stream_with_chunks(stream: &[u8], mut chunk_sizes: impl FnMut() -> usize) -> (Vec<Frame>, usize) {
    let mut dec = StreamDecoder::new();
    let mut got = Vec::new();
    let mut off = 0usize;
    while off < stream.len() {
        let n = chunk_sizes().clamp(1, 17).min(stream.len() - off);
        got.extend(dec.push(&stream[off..off + n]));
        off += n;
    }
    (got, dec.pending())
}

/// 1 バイトずつ流しても一括読みとバイト一致で復元できること。
#[test]
fn byte_by_byte_stream_matches_single_buffer_decode() {
    let _g = serial();
    let frames = varied_frames(200);
    let stream = concatenate(&frames);
    let want = decode_all(&stream);

    let (got, pending) = stream_with_chunks(&stream, || 1);
    assert_eq!(pending, 0, "未消費バイトが残った");
    assert_eq!(got, want, "1 バイトずつ流した結果が一括読みと違う");
    assert_eq!(got.len(), frames.len());
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(a, b, "#{i}: フレームが違う");
        assert_eq!(a.encode(), b.encode(), "#{i}: 再 encode が違う");
    }

    // 復元したフレームの encode を繋ぐと元のストリームに戻る (bit-for-bit)。
    let rebuilt = concatenate(&got);
    assert_eq!(rebuilt, stream, "復元フレームの連結が元ストリームと違う");
}

/// 乱数チャンク (1..17 B) でも一括読みと一致すること。複数 seed で確認する。
#[test]
fn random_chunk_stream_matches_single_buffer_decode() {
    let _g = serial();
    let frames = varied_frames(200);
    let stream = concatenate(&frames);
    let want = decode_all(&stream);

    for seed in [0x2769_0001u64, 0x2769_7f3a, 0x2769_c0de, 0x2769_5eed] {
        let mut rng = Lcg::new(seed);
        let (got, pending) = stream_with_chunks(&stream, || 1 + rng.below(17));
        assert_eq!(pending, 0, "seed {seed:#x}: 未消費バイトが残った");
        assert_eq!(got, want, "seed {seed:#x}: 乱数チャンクの結果が違う");
        assert_eq!(
            concatenate(&got),
            stream,
            "seed {seed:#x}: 復元フレームの連結が元と違う"
        );
    }
}

/// 1 枚ずつ別々のバッファとして流しても同じ結果になること (WS メッセージ相当)。
#[test]
fn frame_at_a_time_stream_matches_single_buffer_decode() {
    let _g = serial();
    let frames = varied_frames(120);
    let stream = concatenate(&frames);

    let mut dec = StreamDecoder::new();
    let mut got = Vec::new();
    for f in &frames {
        let enc = f.encode();
        got.extend(dec.push(&enc));
    }
    assert_eq!(dec.pending(), 0, "未消費バイトが残った");
    assert_eq!(got, frames, "1 枚ずつ流した結果が元のフレーム列と違う");
    assert_eq!(concatenate(&got), stream);
}

// ---------- 切り詰めヘッダ / 末尾 ----------

/// ヘッダ (0..6 B) が切れた入力は panic せず `Err` になること。
#[test]
fn truncated_headers_are_rejected_without_panic() {
    let _g = serial();
    let full = sample_frames()[4].encode(); // Token
    for n in 0..6 {
        let res = Frame::decode(&full[..n]);
        assert!(res.is_err(), "ヘッダ {n} バイトが通った");
    }
    // magic は正しいが version/kind が無い。
    let mut v = Vec::new();
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    assert!(Frame::decode(&v).is_err(), "kind 無しのヘッダが通った");
}

/// ストリーム末尾の不完全フレームは、その手前まで復元して未消費を報告すること。
#[test]
fn truncated_stream_tail_is_detected() {
    let _g = serial();
    let frames = varied_frames(12);
    let stream = concatenate(&frames);
    let last_start = stream.len() - frames.last().unwrap().encode().len();

    // 最終フレームの全プレフィクス長で切る。
    let last_len = stream.len() - last_start;
    for cut in 1..last_len {
        let truncated = &stream[..stream.len() - cut];
        let mut dec = StreamDecoder::new();
        let got = dec.push(truncated);
        assert_eq!(got.len(), frames.len() - 1, "cut {cut}: 復元数が違う");
        for (i, f) in got.iter().enumerate() {
            assert_eq!(f, &frames[i], "cut {cut}: #{i} が違う");
        }
        assert_eq!(dec.pending(), last_len - cut, "cut {cut}: 未消費長が違う");
        assert!(
            Frame::decode_prefix(&truncated[last_start..]).is_err(),
            "cut {cut}: 切り詰めフレームが通った"
        );
    }
}

// ---------- 決定的ファズ (2,000 本) ----------

/// magic/version を正しく保ったまま、長さ・varint・ペイロードを壊す。
fn mutate_valid_header(buf: Vec<u8>, rng: &mut Lcg) -> Vec<u8> {
    let mut b = buf;
    if b.len() < 6 {
        return b;
    }
    // magic/version は必ず正しいまま (ヘッダ検査を通過させる)。
    b[..4].copy_from_slice(&MAGIC);
    b[4] = VERSION;

    match rng.below(4) {
        0 => {
            // 1..=4 バイトをランダムに反転。
            let flips = 1 + rng.below(4);
            for _ in 0..flips {
                let pos = rng.below(b.len());
                b[pos] ^= (rng.next_u32() & 0xff) as u8;
            }
            // 反転で壊れた magic/version を戻す。
            b[..4].copy_from_slice(&MAGIC);
            b[4] = VERSION;
        }
        1 => {
            // 末尾を切る (切り詰め)。
            let cut = rng.below(b.len() + 1);
            b.truncate(cut.max(6));
        }
        2 => {
            // kind を全 kind の範囲 + 範囲外に振る。
            b[5] = (rng.next_u32() % 20) as u8;
        }
        _ => {
            // payload の途中に長さ/varint らしい極端値を置く。
            let pos = 6 + rng.below(b.len().saturating_sub(6) + 1);
            let injected = match rng.below(4) {
                0 => vec![0xff, 0xff, 0xff, 0xff, 0x0f], // u32::MAX
                1 => vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
                2 => vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
                _ => vec![0x00],
            };
            b.splice(pos..pos, injected);
        }
    }
    b
}

/// 2,000 本: panic せず、確保ピークが上限未満で、デコード時間が有界。
#[test]
fn deterministic_fuzz_2000_no_panic_no_oom_bounded_time() {
    let _g = serial();
    let base = sample_frames();
    let mut rng = Lcg::new(0x2769_f022_1e55_u64);
    let inputs: Vec<Vec<u8>> = (0..2_000usize)
        .map(|i| mutate_valid_header(base[i % base.len()].encode(), &mut rng))
        .collect();

    PEAK.store(0, Ordering::SeqCst);
    let mut ok = 0usize;
    let mut err = 0usize;
    let mut slowest = Duration::ZERO;
    let started = Instant::now();

    for (i, buf) in inputs.iter().enumerate() {
        let t0 = Instant::now();
        match decode_tracked(buf) {
            Err(_) => err += 1,
            Ok(got) => {
                ok += 1;
                // 通ったものは再 encode が安定 (境界の復元が決定的)。
                let re = got.encode();
                let again = Frame::decode(&re)
                    .unwrap_or_else(|e| panic!("#{i}: 再 encode した kind {} が decode できない: {e}", got.kind()));
                assert_eq!(again, got, "#{i}: 再 encode で値が変わる");
                assert_eq!(again.encode(), re, "#{i}: 再 encode が非決定的");
            }
        }
        slowest = slowest.max(t0.elapsed());
    }

    let elapsed = started.elapsed();
    assert_eq!(ok + err, inputs.len(), "集計が合わない");
    assert!(ok > 0, "Ok が 1 本も無い (壊し方が強すぎる)");
    assert!(err > 0, "Err が 1 本も無い (壊し方が弱すぎる)");

    let peak = PEAK.load(Ordering::SeqCst);
    assert!(
        peak < ALLOC_LIMIT,
        "decode 中に巨大な確保が起きた: peak={peak} B / limit={ALLOC_LIMIT} B"
    );

    // 有界時間: 1 本あたり 250 ms、全体で 30 s を超えない (release では遥かに速い)。
    assert!(
        slowest < Duration::from_millis(250),
        "1 本の decode が遅すぎる: {slowest:?}"
    );
    assert!(
        elapsed < Duration::from_secs(30),
        "2,000 本の decode が遅すぎる: {elapsed:?}"
    );
}

// ---------- 最大フレーム長ガード ----------

fn header(k: u8) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    v.push(k);
    v
}

/// 8 MiB を超える長さプレフィクスは、本体が無くても「切り詰め」ではなく
/// 「フレームが大きすぎる」として即座に弾かれること。
#[test]
fn absurd_length_prefixes_rejected_before_body() {
    let _g = serial();
    let over = (MAX_FRAME_BYTES as u32) + 1;

    // ServerInfo の文字列長 (3 つとも同じ経路)。
    for idx in 0..3 {
        let mut v = header(kind::SERVER_INFO);
        for _ in 0..idx {
            put_varint_u32(&mut v, 0); // 手前の文字列は長さ 0
        }
        put_varint_u32(&mut v, over);
        let err = Frame::decode(&v).expect_err("過大な文字列長が通った");
        assert!(
            err.contains("frame too large"),
            "文字列長 {idx}: 即時拒否でない: {err}"
        );
    }

    // 各 count 系 kind の要素数。固定部のプレフィクスを置いてから過大 count。
    let count_cases: Vec<(u8, Vec<u8>)> = vec![
        (kind::PREFILL, vec![1, 1, 0]),
        (kind::OP_SUMMARY, vec![]),
        (kind::KV_USAGE, vec![]),
        (kind::TOP_K, vec![1, 1, 0, 0]),
        (kind::LAYER_RUN, vec![0]),
        (kind::LAYER_ACT, vec![0]),
        (kind::EXPERT_RESIDENCY, vec![0]),
        (kind::ROUTER_TOPK, vec![0]),
        (kind::EXPERT_SKIP, vec![0]),
    ];
    for (k, prefix) in count_cases {
        let mut v = header(k);
        v.extend_from_slice(&prefix);
        put_varint_u32(&mut v, over);
        let err = Frame::decode(&v).expect_err("過大な count が通った");
        assert!(
            err.contains("大きすぎる") || err.contains("frame too large"),
            "kind {k}: 即時拒否でない: {err}"
        );
    }

    // 上限ちょうどは「大きすぎる」ではなく「切り詰め」(境界の確認)。
    let mut v = header(kind::SERVER_INFO);
    put_varint_u32(&mut v, MAX_FRAME_BYTES as u32);
    let err = Frame::decode(&v).expect_err("本体なしの長さ宣言が通った");
    assert!(
        !err.contains("frame too large"),
        "上限ちょうどを弾いた: {err}"
    );
    assert!(err.contains("truncated"), "切り詰めエラーでない: {err}");

    // u32::MAX も同じ。
    let mut v = header(kind::OP_SUMMARY);
    put_varint_u32(&mut v, u32::MAX);
    let err = Frame::decode(&v).expect_err("u32::MAX count が通った");
    assert!(
        err.contains("大きすぎる") || err.contains("frame too large"),
        "u32::MAX が即時拒否でない: {err}"
    );
}

/// 上限未満の大きめフレームは正常に往復すること (ガードが正常系を壊さない)。
#[test]
fn large_frame_below_limit_still_decodes() {
    let _g = serial();
    // 100,000 token × 5 B ≈ 500 KiB。上限 8 MiB の内側。
    let tokens: Vec<u32> = (0..100_000u32).map(|i| u32::MAX - i).collect();
    let f = Frame::Prefill {
        session: 1,
        prompt_tokens: tokens.len() as u32,
        ns: 42,
        tokens,
    };
    let enc = f.encode();
    assert!(enc.len() < MAX_FRAME_BYTES, "テストフレームが上限以上: {}", enc.len());

    let back = Frame::decode(&enc).expect("上限未満の大きめフレームが decode できない");
    assert_eq!(back, f, "大きめフレームの往復が崩れた");
    assert_eq!(back.encode(), enc, "再 encode がバイト一致しない");
}

/// ガードの定数が現実のフレームより十分大きいこと (回帰の歯止め)。
#[test]
fn max_frame_bytes_is_generous_but_bounded() {
    assert_eq!(MAX_FRAME_BYTES, 8 * 1024 * 1024);
    // 32k コンテキストの prefill token 列 (5 B/token) の 16 倍以上。
    assert!(MAX_FRAME_BYTES > 32_768 * 5 * 16);
}
