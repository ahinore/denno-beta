//! task 1719: DNTL フレーム codec のファズ回帰と多フレーム連結ストリームの
//! 境界復元テスト。
//!
//! 検証すること:
//! - 決定的な擬似乱数で作った 1,200 本の壊れた入力を `Frame::decode` に通し、
//!   panic しないこと・通ったものは再 encode が安定であること。
//! - 上記の decode 中に**巨大な確保が起きない**こと。専用の global allocator で
//!   単一確保のピークを測り、上限未満であることを確認する (count ヘッダの
//!   過大値を `Vec::with_capacity(huge)` で確保して落ちる回帰を捕まえる)。
//! - 複数フレームを連結した 1 本のバイト列から、ちょうどの境界で 1 枚ずつ
//!   復元できること (canonical な encode は末尾バイトを残さないので、decode が
//!   Ok になる最短の接頭辞が真の境界になる)。
//! - 末尾が切れたストリームでは、壊れた最終フレームの手前までを復元して止まる
//!   こと。途中にごみがあれば、その手前で止まり、ごみを捨てれば再同期できること。
//!
//! 「panic しない」は catch_unwind ではなく、素で呼んで落ちたらテストが落ちる
//! ことで検証する (既存 `codec_robustness.rs` / `codec_fuzz_1204.rs` と同じ方針)。

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_telemetry::{kind, put_varint_u32, Frame, MAGIC, VERSION};

// ---------- 確保ピークの計測 ----------
//
// decode が宣言された count をそのまま `Vec::with_capacity` に渡すと、壊れた
// 入力 1 本で GB 級の確保を試みて落ちる。テスト中だけ単一確保の最大サイズを
// 記録し、上限未満であることを検証する。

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

/// decode 1 回の確保ピークを測る。`PEAK` は累積最大なので、呼び出し側で
/// ループ前に 0 に戻しておく。
fn decode_tracked(buf: &[u8]) -> Result<Frame, String> {
    TRACK.store(true, Ordering::SeqCst);
    let res = Frame::decode(buf);
    TRACK.store(false, Ordering::SeqCst);
    res
}

/// 入力 1 本あたりの単一確保の上限。正当な decode は入力長 (数百 B) しか
/// 確保しないため、1 MiB でも十分に余裕がある。壊れた count を素通しする
/// 回帰は桁違い (GB 級) なので、この上限で確実に捕まる。
const ALLOC_LIMIT: usize = 1024 * 1024;

/// グローバルな確保計測とテストを直列化する (テストは並列スレッドで走るため、
/// 計測窓に他のテストの確保が混ざらないようにする)。
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------- 決定的な擬似乱数 (外部 crate を使わない) ----------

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
                _ => {}
            }
            f
        })
        .collect()
}

// ---------- 連結ストリームの境界復元 ----------

/// 連結されたフレーム列を、ちょうどの境界で 1 枚ずつ切り出す。
///
/// canonical な encode は末尾バイトを残さないため、`decode` が Ok になる最短の
/// 接頭辞が真の境界になる。戻り値は (復元フレームと [start,end) の列, 未消費の
/// 先頭オフセット)。復元できなくなった位置で止まる (panic しない)。
fn recover_frames(stream: &[u8]) -> (Vec<(Frame, usize, usize)>, usize) {
    let mut out = Vec::new();
    let mut start = 0usize;
    'outer: while start < stream.len() {
        let mut end = start + 6;
        while end <= stream.len() {
            if let Ok(f) = Frame::decode(&stream[start..end]) {
                out.push((f, start, end));
                start = end;
                continue 'outer;
            }
            end += 1;
        }
        break;
    }
    (out, start)
}

/// 200 枚の連結ストリームから、元のフレームと境界が完全一致で復元できること。
#[test]
fn concatenated_stream_recovers_exact_frame_boundaries() {
    let _g = serial();
    let frames = varied_frames(200);

    let mut stream = Vec::new();
    let mut bounds = Vec::new();
    for f in &frames {
        let start = stream.len();
        stream.extend_from_slice(&f.encode());
        bounds.push((start, stream.len()));
    }

    let (got, consumed) = recover_frames(&stream);
    assert_eq!(consumed, stream.len(), "未消費バイトが残った");
    assert_eq!(got.len(), frames.len(), "復元したフレーム数が違う");

    for (i, ((f, s, e), orig)) in got.iter().zip(frames.iter()).enumerate() {
        assert_eq!(f, orig, "#{i}: 復元したフレームが違う");
        assert_eq!((*s, *e), bounds[i], "#{i}: 境界が違う");
        assert_eq!(
            &stream[*s..*e],
            orig.encode().as_slice(),
            "#{i}: 元のバイト列と違う"
        );
    }
}

/// 末尾が切れたストリームでは、壊れた最終フレームの手前まで復元して止まること。
#[test]
fn truncated_stream_tail_recovers_prefix_then_stops() {
    let _g = serial();
    let frames = varied_frames(12);

    let mut stream = Vec::new();
    let mut last_start = 0usize;
    for f in &frames {
        last_start = stream.len();
        stream.extend_from_slice(&f.encode());
    }
    let full_len = stream.len();
    let last_len = full_len - last_start;
    assert!(last_len > 1, "最終フレームが短すぎる: {last_len}");

    for cut in 1..last_len {
        let truncated = &stream[..full_len - cut];
        let (got, consumed) = recover_frames(truncated);

        assert_eq!(got.len(), frames.len() - 1, "cut {cut}: 復元数が違う");
        for (i, (f, _, _)) in got.iter().enumerate() {
            assert_eq!(f, &frames[i], "cut {cut}: #{i} が違う");
        }
        assert_eq!(consumed, last_start, "cut {cut}: 停止位置が違う");
        // 残り (最終フレームの切り詰め) は単体でも decode できない。
        assert!(
            Frame::decode(&truncated[consumed..]).is_err(),
            "cut {cut}: 切り詰めフレームが通った"
        );
    }
}

/// フレーム間にごみがあれば、その手前で止まる。ごみを捨てれば後続へ再同期できる。
#[test]
fn garbage_between_frames_halts_recovery_cleanly() {
    let _g = serial();
    let a = varied_frames(5);
    let b = varied_frames(5);

    let mut stream = Vec::new();
    for f in &a {
        stream.extend_from_slice(&f.encode());
    }
    let garbage_start = stream.len();
    let garbage: [u8; 7] = [0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22];
    stream.extend_from_slice(&garbage);
    let resume_start = stream.len();
    for f in &b {
        stream.extend_from_slice(&f.encode());
    }

    let (got, consumed) = recover_frames(&stream);
    assert_eq!(got.len(), a.len(), "ごみの手前まで復元できていない");
    assert_eq!(consumed, garbage_start, "ごみの手前で止まっていない");
    for (i, (f, _, _)) in got.iter().enumerate() {
        assert_eq!(f, &a[i], "ごみ前 #{i}");
    }
    assert!(
        Frame::decode(&stream[garbage_start..]).is_err(),
        "ごみ付きの残りが decode できてしまう"
    );

    // ごみを捨てた位置から再同期できる。
    let (rest, consumed2) = recover_frames(&stream[resume_start..]);
    assert_eq!(rest.len(), b.len(), "再同期できていない");
    assert_eq!(consumed2, stream.len() - resume_start, "再同期後の未消費");
    for (i, (f, _, _)) in rest.iter().enumerate() {
        assert_eq!(f, &b[i], "再同期 #{i}");
    }
}

// ---------- 変異入力 (1,200 本) ----------

fn mutate(mut b: Vec<u8>, rng: &mut Lcg, flips: usize) -> Vec<u8> {
    for _ in 0..flips {
        if b.is_empty() {
            break;
        }
        let pos = rng.below(b.len());
        b[pos] ^= (rng.next_u32() & 0xff) as u8;
    }
    b
}

fn truncate(b: Vec<u8>, rng: &mut Lcg) -> Vec<u8> {
    let cut = rng.below(b.len() + 1);
    b[..cut].to_vec()
}

fn corrupt_header(mut b: Vec<u8>, rng: &mut Lcg) -> Vec<u8> {
    if b.len() >= 6 {
        let pos = rng.below(6);
        b[pos] = (rng.next_u32() & 0xff) as u8;
    }
    b
}

/// magic / version は正しく、kind と中身がでたらめな入力。
fn random_payload(rng: &mut Lcg) -> Vec<u8> {
    let len = rng.below(96);
    let mut b = Vec::with_capacity(len + 6);
    b.extend_from_slice(&MAGIC);
    b.push(VERSION);
    b.push((rng.next_u32() % 18) as u8);
    for _ in 0..len {
        b.push((rng.next_u32() & 0xff) as u8);
    }
    b
}

/// 1,200 本の変異入力: panic せず、通ったものは再 encode が安定。
/// かつ decode 中の単一確保が上限未満であること。
#[test]
fn mutations_500plus_never_panic_or_overallocate() {
    let _g = serial();
    let frames = sample_frames();
    let mut rng = Lcg::new(0x1719_0bad_c0de_5eed);

    PEAK.store(0, Ordering::SeqCst);
    let mut ok = 0usize;
    let mut err = 0usize;
    let mut inputs = 0usize;

    for i in 0..1_200usize {
        let buf: Vec<u8> = match i % 4 {
            0 => {
                let flips = 1 + rng.below(4);
                mutate(frames[i % frames.len()].encode(), &mut rng, flips)
            }
            1 => truncate(frames[i % frames.len()].encode(), &mut rng),
            2 => corrupt_header(frames[i % frames.len()].encode(), &mut rng),
            _ => random_payload(&mut rng),
        };
        inputs += 1;

        match decode_tracked(&buf) {
            Err(_) => err += 1,
            Ok(got) => {
                ok += 1;
                let re = got.encode();
                let again = Frame::decode(&re).unwrap_or_else(|e| {
                    panic!(
                        "#{i}: 再 encode した kind {} が decode できない: {e}",
                        got.kind()
                    )
                });
                assert_eq!(again, got, "#{i}: 再 encode で値が変わる");
                assert_eq!(again.encode(), re, "#{i}: 再 encode が非決定的");
            }
        }

        // 一部の入力を連結ストリーム分割にも通す (ごみ入力で panic しないこと)。
        if i % 40 == 0 {
            let _ = recover_frames(&buf);
        }
    }

    assert!(inputs >= 500, "入力本数が 500 未満: {inputs}");
    assert_eq!(ok + err, inputs, "集計が合わない");
    assert!(err > 300, "Err が少なすぎる (壊し方が弱い): {err}/{inputs}");
    assert!(ok > 0, "Ok が 1 本も無い (壊し方が強すぎる)");

    let peak = PEAK.load(Ordering::SeqCst);
    assert!(
        peak < ALLOC_LIMIT,
        "decode 中に巨大な確保が起きた: peak={peak} B / limit={ALLOC_LIMIT} B"
    );
}

/// 過大な count / 文字列長を宣言する入力が、確保せず Err になること。
#[test]
fn oversized_counts_never_trigger_huge_allocation() {
    let _g = serial();
    PEAK.store(0, Ordering::SeqCst);

    // (kind, 固定部のプレフィクス) の後ろに count = u32::MAX を置く。
    let count_cases: Vec<(u8, Vec<u8>)> = vec![
        // Prefill: session, prompt_tokens, ns(u64=0)
        (kind::PREFILL, vec![1, 1, 0]),
        (kind::OP_SUMMARY, vec![]),
        (kind::KV_USAGE, vec![]),
        // TopK: session, chosen, entropy f16 (2B)
        (kind::TOP_K, vec![1, 1, 0, 0]),
        (kind::LAYER_RUN, vec![0]),
        (kind::LAYER_ACT, vec![0]),
        (kind::EXPERT_RESIDENCY, vec![0]),
        (kind::ROUTER_TOPK, vec![0]),
        (kind::EXPERT_SKIP, vec![0]),
    ];

    let mut inputs = 0usize;
    for (k, prefix) in count_cases {
        let mut v = Vec::new();
        v.extend_from_slice(&MAGIC);
        v.push(VERSION);
        v.push(k);
        v.extend_from_slice(&prefix);
        put_varint_u32(&mut v, u32::MAX);
        inputs += 1;
        assert!(decode_tracked(&v).is_err(), "kind {k}: 過大 count が通った");
    }

    // ServerInfo の文字列長 = u32::MAX、本体なし。
    let mut v = Vec::new();
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    v.push(kind::SERVER_INFO);
    put_varint_u32(&mut v, u32::MAX);
    inputs += 1;
    assert!(decode_tracked(&v).is_err(), "過大な文字列長が通った");

    // 文字列長 5 と言いながら 2 バイトしか無い。
    let mut v = Vec::new();
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    v.push(kind::SERVER_INFO);
    put_varint_u32(&mut v, 5);
    v.extend_from_slice(b"ab");
    inputs += 1;
    assert!(
        decode_tracked(&v).is_err(),
        "実データ不足の文字列長が通った"
    );

    assert!(inputs >= 10, "過大入力のケースが少なすぎる: {inputs}");
    let peak = PEAK.load(Ordering::SeqCst);
    assert!(
        peak < ALLOC_LIMIT,
        "過大 count で巨大な確保が起きた: peak={peak} B / limit={ALLOC_LIMIT} B"
    );
}
