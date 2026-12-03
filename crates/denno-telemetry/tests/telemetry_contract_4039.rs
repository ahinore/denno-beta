//! task 4039: `denno-telemetry` の公開 API 契約を 1 か所で固定する。
//!
//! 対象 (src/lib.rs + src/env_parse.rs + src/capture.rs の pub 面):
//! - `env_parse`: bool / 数値の境界・敵対的入力 (空・空白・大小・負・桁あふれ・
//!   NaN / Inf・NUL・UTF-8・末尾ゴミ) が panic せず既定へ落ちること
//! - f16 変換: 全 65536 ビットパターンと f32 極値で panic せず、有限値は往復すること
//! - varint: 境界値の往復と壊れた入力の `Err`
//! - `Frame` の DNTL encode / decode: 全 variant・極値・切り詰め・バイト変異で panic せず、
//!   正規形が安定していること (encode → decode → encode が一致)
//! - NDJSON: 出力が妥当な UTF-8 / 制御文字を含まない・読み戻しが DNTL と同じ正規形・
//!   壊れた入力で panic しないこと
//! - `RollingLayerStats`: 空状態・容量ラップ・非有限の棄却・範囲外 layer
//! - `topk_softmax` / `layer_act_frame` / `normalize_roles` / `rms` /
//!   `expert_residency_frame` / `router_topk_frame` の極値
//! - `capture::FileSink`: 原子的公開・エラー時の panic なし
//! - 並行性: 複数スレッドの `emit` + ドレインがデッドロックせず、`ClientsGuard` の
//!   全 drop 後に基底値へ戻ること
//!
//! すべて決定的 (乱数は固定種の LCG) で、外部依存は無い。

use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use denno_telemetry::capture::{FileSink, Format};
use denno_telemetry::env_parse::{
    bool_or, parse_bool, parse_f32, parse_f64, parse_num_opt, parse_u64, parse_usize,
    FALSE_SPELLINGS, TRUE_SPELLINGS,
};
use denno_telemetry::{
    expert_residency_frame, f16_bits_to_f32, f32_to_f16_bits, frame_to_ndjson, get_varint_u32,
    get_varint_u64, layer_act_frame, normalize_roles, parse_frame_line, put_varint_u32,
    put_varint_u64, read_frames_ndjson, rms, role_act_frame, router_topk_frame, topk_softmax,
    ClientsGuard, Frame, LayerWindowStats, RollingLayerStats, MAX_FRAME_BYTES, RESIDENCY_MAX,
};

/// 決定的な擬似乱数 (テスト内のみ。外部依存を増やさない)。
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

/// グローバルハブ / 購読者数 / 有効フラグを共有するテストを直列化する。
static GLOBAL: Mutex<()> = Mutex::new(());

fn global_lock() -> MutexGuard<'static, ()> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// env_parse
// ---------------------------------------------------------------------------

#[test]
fn env_parse_bool_all_spellings_and_adversarial_inputs() {
    // 定義済みの on / off 表記 (前後空白・大小混在を含む)。
    for (base, want) in TRUE_SPELLINGS
        .iter()
        .map(|s| (*s, true))
        .chain(FALSE_SPELLINGS.iter().map(|s| (*s, false)))
    {
        for cand in [
            base.to_string(),
            format!(" {base} "),
            format!("\t{base}\n"),
            base.to_ascii_uppercase(),
            format!("{}{}", &base[..1].to_ascii_uppercase(), &base[1..]),
        ] {
            assert_eq!(parse_bool(Some(&cand)), Some(want), "{cand:?}");
            assert_eq!(bool_or(Some(&cand), !want), want, "{cand:?}");
        }
    }

    // 「未設定」と同じ扱い。
    for v in [None, Some(""), Some(" "), Some("\t\r\n")] {
        assert_eq!(parse_bool(v), None, "{v:?}");
    }

    // 未知の綴り・単位付き・負号・NUL・UTF-8・部分一致は None。
    for v in [
        "2",
        "-1",
        "+1",
        "1.0",
        "1k",
        "0x1",
        "truee",
        "true please",
        "yesplease",
        "on1",
        "of",
        "nope",
        "y",
        "n",
        "TRUE!",
        "a\0b",
        "\0",
        "１",
        "真",
        "オン",
        "オフ",
        "  ",
    ] {
        assert_eq!(parse_bool(Some(v)), None, "{v:?}");
    }

    // 既定値は未知/未設定でのみ使われる。
    for default in [false, true] {
        assert_eq!(bool_or(None, default), default);
        assert_eq!(bool_or(Some("2"), default), default);
        assert_eq!(bool_or(Some(" ON "), default), true);
        assert_eq!(bool_or(Some(" off "), default), false);
    }
}

#[test]
fn env_parse_numbers_boundaries_and_adversarial_inputs() {
    // usize: 前後空白は無視、'+' は受理、境界はそのまま。
    assert_eq!(parse_usize("T4039_A", Some(" 0 "), 9), 0);
    assert_eq!(parse_usize("T4039_A", Some("+42"), 9), 42);
    assert_eq!(
        parse_usize("T4039_A", Some(" 18446744073709551615 "), 9),
        usize::MAX
    );

    // 読めない値は既定 (負・小数・桁あふれ・末尾ゴミ・NUL・UTF-8・全角)。
    for v in [
        "-1",
        "1.5",
        "18446744073709551616",
        "99999999999999999999999999",
        "8k",
        "0x10",
        "1_000",
        " 8 8 ",
        "a\0b",
        "\0",
        "８",
        "八",
        "1e3",
        "inf",
        "NaN",
        "--1",
        "+-1",
    ] {
        assert_eq!(parse_usize("T4039_B", Some(v), 7), 7, "{v:?}");
        assert_eq!(parse_u64("T4039_C", Some(v), 7), 7, "{v:?}");
    }

    // u64: 上限と上限+1。
    assert_eq!(
        parse_u64("T4039_D", Some("18446744073709551615"), 0),
        u64::MAX
    );
    assert_eq!(parse_u64("T4039_D", Some("18446744073709551616"), 5), 5);

    // f32 / f64: 有限値は通り、NaN / ±Inf は既定。
    assert_eq!(
        parse_f32("T4039_E", Some(" -0.0 "), 1.0).to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(parse_f32("T4039_E", Some("3.5e2"), 1.0), 350.0);
    assert_eq!(parse_f32("T4039_E", Some("1e400"), 1.0), 1.0); // +Inf に丸まる
    assert_eq!(parse_f32("T4039_E", Some("-1e400"), 1.0), 1.0);
    for v in [
        "NaN", "nan", "NAN", "inf", "Inf", "-inf", "infinity", "1e9999",
    ] {
        assert_eq!(parse_f32("T4039_F", Some(v), 2.5), 2.5, "{v:?}");
        assert_eq!(parse_f64("T4039_G", Some(v), 2.5), 2.5, "{v:?}");
    }
    assert_eq!(parse_f64("T4039_H", Some("1e308"), 0.0), 1e308);
    assert_eq!(parse_f64("T4039_H", Some("5e-324"), 0.0), 5e-324);

    // parse_num_opt は型の受理をそのまま返す (非有限の filter は parse_f32/f64 の責務)。
    assert!(parse_num_opt::<f64>("T4039_I", Some("NaN"))
        .unwrap()
        .is_nan());
    assert_eq!(parse_num_opt::<u64>("T4039_I", Some("")), None);
    assert_eq!(parse_num_opt::<u64>("T4039_I", None), None);
    assert_eq!(parse_num_opt::<u64>("T4039_I", Some("x")), None);
}

#[test]
fn env_parse_warn_path_is_thread_safe_and_panic_free() {
    // 読めない値は env 名ごとに 1 回 stderr へ出す。同じ名前へ並行に叩いても
    // Mutex 経由で panic / デッドロックしないこと。
    let mut handles = Vec::new();
    for t in 0..8 {
        handles.push(std::thread::spawn(move || {
            for i in 0..200u64 {
                let v = format!("bad-{t}-{i}");
                assert_eq!(parse_usize("T4039_WARN_ONCE", Some(&v), 3), 3);
                assert_eq!(parse_u64("T4039_WARN_ONCE", Some(&v), 3), 3);
                assert_eq!(parse_bool(Some(&v)), None);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

// ---------------------------------------------------------------------------
// f16 / varint
// ---------------------------------------------------------------------------

#[test]
fn f16_all_bit_patterns_are_total_and_roundtrip_finite() {
    for h in 0..=u16::MAX {
        let f = f16_bits_to_f32(h);
        // 変換は常に「有限 / ±Inf / NaN」のいずれかで、panic しない。
        assert!(f.is_finite() || f.is_infinite() || f.is_nan(), "{h:#06x}");
        let back = f32_to_f16_bits(f);
        let exp = (h >> 10) & 0x1f;
        let mant = h & 0x03ff;
        if exp != 0x1f {
            // 有限 (非正規含む) はビット完全に往復する。
            assert_eq!(back, h, "finite {h:#06x} -> {f} -> {back:#06x}");
        } else if mant == 0 {
            // ±Inf はそのまま。
            assert_eq!(back, h, "inf {h:#06x}");
        } else {
            // NaN は quiet NaN に正規化されるが符号は保つ。
            assert!(f.is_nan(), "{h:#06x}");
            assert!(f16_bits_to_f32(back).is_nan(), "{h:#06x}");
            assert_eq!(back & 0x8000, h & 0x8000, "nan sign {h:#06x}");
        }
    }
}

#[test]
fn f16_extreme_f32_inputs() {
    // 期待値 (f16 の表現)。
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(f32::MAX), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::MIN), 0xfc00);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
    assert_eq!(f32_to_f16_bits(f32::NAN), 0x7e00);
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xffc0_0000)), 0xfe00);
    // 正規下限より下は 0、最小非正規 f32 も 0。
    assert_eq!(f32_to_f16_bits(f32::MIN_POSITIVE), 0x0000);
    assert_eq!(f32_to_f16_bits(f32::from_bits(1)), 0x0000);
    // f16 最大と、RNE で Inf になる直前/直後。
    assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
    assert_eq!(f32_to_f16_bits(65519.996), 0x7bff);
    assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);

    // 固定種のランダムな f32 ビットパターンでも panic せず、結果は整合する。
    let mut rng = Lcg::new(0x4039_0f16);
    for _ in 0..20_000 {
        let x = f32::from_bits(rng.next_u32());
        let h = f32_to_f16_bits(x);
        let back = f16_bits_to_f32(h);
        if x.is_nan() {
            assert!(back.is_nan());
        } else if x.is_infinite() {
            assert_eq!(back, x);
        } else {
            // 有限入力の結果は有限または ±Inf (アンダーフローは 0)。
            assert!(back.is_finite() || back.is_infinite());
        }
    }
}

#[test]
fn varint_boundaries_and_malformed_inputs() {
    for v in [
        0u64,
        1,
        127,
        128,
        16383,
        16384,
        1 << 32,
        u32::MAX as u64,
        u64::MAX,
    ] {
        let mut b = Vec::new();
        put_varint_u64(&mut b, v);
        let (got, n) = get_varint_u64(&b).unwrap();
        assert_eq!((got, n), (v, b.len()));

        let mut b32 = Vec::new();
        put_varint_u32(&mut b32, v as u32);
        let (got32, n32) = get_varint_u32(&b32).unwrap();
        assert_eq!((got32, n32), (v as u32, b32.len()));
    }

    // 切り詰め・空。
    assert!(get_varint_u64(&[]).is_err());
    assert!(get_varint_u32(&[]).is_err());
    assert!(get_varint_u64(&[0x80]).is_err());
    assert!(get_varint_u64(&[0xff; 10]).is_err()); // 10 バイト目で u64 超過
    assert!(get_varint_u64(&[0x80; 11]).is_err()); // 長すぎる
    assert!(get_varint_u64(&[0x80; 10]).is_err()); // 継続ビットのまま終わる
    let mut overlong_zero = [0x80u8; 10];
    overlong_zero[9] = 0x00;
    assert_eq!(get_varint_u64(&overlong_zero).unwrap(), (0, 10)); // 非正規だが現行は受理

    // u32 を超える u64 は u32 版が拒否する。
    let mut b = Vec::new();
    put_varint_u64(&mut b, u32::MAX as u64 + 1);
    assert!(get_varint_u32(&b).is_err());
    let mut b = Vec::new();
    put_varint_u64(&mut b, u32::MAX as u64);
    assert_eq!(get_varint_u32(&b).unwrap().0, u32::MAX);
}

// ---------------------------------------------------------------------------
// Frame: DNTL / NDJSON
// ---------------------------------------------------------------------------

/// 全 variant を極値付きで 1 個ずつ。文字列は JSON / UTF-8 の敵対的入り。
fn sample_frames() -> Vec<Frame> {
    let nasty = "m\"o\\d\n\t\r\0\u{1}\u{7f}日本語\u{2028}\u{2029}🦀";
    vec![
        Frame::ServerInfo {
            model: nasty.to_string(),
            model_id: String::new(),
            quant: "q4_k_m".to_string(),
            slots: 0,
            context: u32::MAX,
            layers: 1,
        },
        Frame::SessionAdmit {
            session: 0,
            slot: u32::MAX,
            prompt_tokens: 0,
        },
        Frame::SessionDone {
            session: u32::MAX,
            reason: u8::MAX,
            output_tokens: 0,
        },
        Frame::Prefill {
            session: 1,
            prompt_tokens: 0,
            ns: 0,
            tokens: Vec::new(),
        },
        Frame::Prefill {
            session: u32::MAX,
            prompt_tokens: u32::MAX,
            ns: u64::MAX,
            tokens: vec![0, u32::MAX],
        },
        Frame::Token {
            session: 0,
            token: 0,
            pos: u32::MAX,
        },
        Frame::Step {
            width: 0,
            ns: u64::MAX,
        },
        Frame::OpSummary { ops: Vec::new() },
        Frame::OpSummary {
            ops: vec![(0, 0), (u8::MAX, u64::MAX)],
        },
        Frame::KvUsage {
            busy: Vec::new(),
            t_lens: Vec::new(),
        },
        Frame::KvUsage {
            busy: vec![false, true, true],
            t_lens: vec![0, 1, u32::MAX],
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TopK {
            session: 0,
            chosen: 0,
            entropy_f16: 0,
            entries: Vec::new(),
        },
        Frame::TopK {
            session: u32::MAX,
            chosen: u32::MAX,
            entropy_f16: u16::MAX,
            entries: vec![(0, 0), (u32::MAX, u16::MAX)],
        },
        Frame::LayerRun {
            layer: 0,
            ops: Vec::new(),
        },
        Frame::LayerRun {
            layer: u16::MAX,
            ops: vec![(1, 1), (u8::MAX, u64::MAX)],
        },
        Frame::LayerAct {
            layer: 0,
            idx: Vec::new(),
            val: Vec::new(),
        },
        Frame::LayerAct {
            layer: u16::MAX,
            idx: vec![0, u32::MAX],
            val: vec![0, u16::MAX],
        },
        Frame::RoleAct {
            layer: u16::MAX,
            attn: 0,
            gdn: u16::MAX,
            router: 1,
            shex: 2,
            ple: 3,
        },
        Frame::ExpertResidency {
            layer: 0,
            in_vram: Vec::new(),
        },
        Frame::ExpertResidency {
            layer: 3,
            in_vram: (0..=u16::MAX).step_by(97).collect(),
        },
        Frame::TierStats {
            vram_used_mb: 0,
            vram_total_mb: u32::MAX,
            ram_experts: 1,
            ssd_reads: u32::MAX,
        },
        Frame::RouterTopK {
            layer: 0,
            experts: Vec::new(),
            weights: Vec::new(),
        },
        Frame::RouterTopK {
            layer: u16::MAX,
            experts: vec![u16::MAX],
            weights: vec![u16::MAX],
        },
        Frame::ExpertSkip {
            layer: 0,
            experts: Vec::new(),
        },
        Frame::ExpertSkip {
            layer: u16::MAX,
            experts: vec![0, u16::MAX],
        },
    ]
}

#[test]
fn frame_dntl_roundtrip_is_canonical_for_all_variants() {
    for f in sample_frames() {
        let enc = f.encode();
        let dec = Frame::decode(&enc).unwrap_or_else(|e| panic!("{f:?}: {e}"));
        assert_eq!(dec, f, "{f:?}");
        assert_eq!(dec.encode(), enc, "canonical re-encode {f:?}");
        assert_eq!(dec.kind(), f.kind());

        // 連結ストリームの先頭 1 個として読んでも同じで、消費長は全長。
        let (pfx, used) = Frame::decode_prefix(&enc).unwrap();
        assert_eq!(pfx, f);
        assert_eq!(used, enc.len());
    }
}

/// 並列配列の長さが食い違うフレームは「短い方」に切り揃えた正規形で
/// 運ばれる (DNTL / NDJSON の両方で同じ)。復号結果は元のフレームと
/// 一致しないが、再エンコードは安定し、両形式で同じフレームになる。
#[test]
fn frame_parallel_array_length_mismatch_normalizes_consistently() {
    let cases = vec![
        Frame::KvUsage {
            busy: vec![true, false],
            t_lens: vec![7],
        },
        Frame::LayerAct {
            layer: 5,
            idx: vec![1, 2, 3],
            val: vec![9],
        },
        Frame::RouterTopK {
            layer: 2,
            experts: vec![0, 1, 2],
            weights: vec![1, 2],
        },
        Frame::KvUsage {
            busy: vec![],
            t_lens: vec![1, 2, 3],
        },
        Frame::LayerAct {
            layer: 0,
            idx: vec![4],
            val: vec![],
        },
        Frame::RouterTopK {
            layer: 0,
            experts: vec![],
            weights: vec![3, 4],
        },
    ];
    for f in cases {
        let enc = f.encode();
        let dec = Frame::decode(&enc).unwrap();
        assert_eq!(dec.encode(), enc, "canonical re-encode {f:?}");
        let line = frame_to_ndjson(&f);
        let from_json = parse_frame_line(&line).unwrap();
        assert_eq!(from_json, dec, "cross-format canonical {f:?}");
        assert_eq!(frame_to_ndjson(&from_json), line);
        // 正規形は自分自身で安定。
        assert_eq!(Frame::decode(&dec.encode()).unwrap(), dec);
    }
}

#[test]
fn frame_decode_truncation_and_mutation_never_panics() {
    for f in sample_frames() {
        let enc = f.encode();
        assert!(enc.len() >= 6);
        assert_eq!(&enc[..4], &denno_telemetry::MAGIC);
        assert_eq!(enc[4], denno_telemetry::VERSION);

        // 全プレフィックス: panic しない。完全長だけが成功する。
        for len in 0..enc.len() {
            let r = catch_unwind(AssertUnwindSafe(|| Frame::decode_prefix(&enc[..len])));
            let r = r.expect("decode_prefix panicked on truncation");
            if let Ok((g, used)) = r {
                assert!(used <= len, "used {used} > len {len}");
                assert_eq!(g.encode(), enc[..used].to_vec(), "prefix canonical");
            }
            assert!(
                Frame::decode(&enc[..len]).is_err(),
                "truncated decode must fail"
            );
        }

        // 各バイトを代表値へ変異: panic せず、成功したら消費長は入力内。
        for i in 0..enc.len() {
            for b in [0x00u8, 0x01, 0x7f, 0x80, 0xff] {
                let mut m = enc.clone();
                m[i] = b;
                let r = catch_unwind(AssertUnwindSafe(|| Frame::decode_prefix(&m)));
                let r = r.expect("decode_prefix panicked on mutation");
                if let Ok((g, used)) = r {
                    assert!(used <= m.len());
                    // 成功したフレームは再エンコードしても panic しない。
                    let _ = g.encode();
                }
            }
        }

        // 途中に余分なバイトを足すと decode (厳密) は Err。
        let mut extra = enc.clone();
        extra.push(0);
        assert!(Frame::decode(&extra).is_err());
    }

    // 完全なランダムバイト列。
    let mut rng = Lcg::new(0x4039_0d17);
    for _ in 0..2_000 {
        let n = (rng.next_u32() % 80) as usize;
        let mut b = vec![0u8; n];
        for x in b.iter_mut() {
            *x = rng.next_u32() as u8;
        }
        let r = catch_unwind(AssertUnwindSafe(|| Frame::decode_prefix(&b)));
        assert!(r.is_ok(), "random bytes panicked: {b:?}");
    }
}

#[test]
fn frame_oversized_length_prefix_is_rejected_without_allocation() {
    // ServerInfo の model 長だけを MAX_FRAME_BYTES+1 と宣言する。
    let mut b = Vec::new();
    b.extend_from_slice(&denno_telemetry::MAGIC);
    b.push(denno_telemetry::VERSION);
    b.push(denno_telemetry::kind::SERVER_INFO);
    put_varint_u32(&mut b, (MAX_FRAME_BYTES as u32) + 1);
    assert!(Frame::decode(&b).is_err());
    // count 側 (Prefill の要素数) も上限で拒否。
    let mut b = Vec::new();
    b.extend_from_slice(&denno_telemetry::MAGIC);
    b.push(denno_telemetry::VERSION);
    b.push(denno_telemetry::kind::PREFILL);
    put_varint_u32(&mut b, 1);
    put_varint_u32(&mut b, 1);
    put_varint_u64(&mut b, 1);
    put_varint_u32(&mut b, u32::MAX);
    assert!(Frame::decode(&b).is_err());
}

#[test]
fn ndjson_output_is_valid_text_and_roundtrips_to_same_canonical_frame() {
    for f in sample_frames() {
        let line = frame_to_ndjson(&f);
        // 1 行で、生の制御文字 (改行・NUL 等) を含まない。
        assert!(!line.contains('\n'), "raw newline in {line}");
        assert!(!line.contains('\r'), "raw CR in {line}");
        assert!(
            !line.chars().any(|c| (c as u32) < 0x20),
            "raw control in {line}"
        );

        // NDJSON → Frame は DNTL の正規形と一致する。
        let from_json = parse_frame_line(&line).unwrap_or_else(|e| panic!("{f:?}: {e}\n{line}"));
        let from_bin = Frame::decode(&f.encode()).unwrap();
        assert_eq!(from_json, from_bin, "{f:?}");
        // 再出力はバイト一致 (キー順も決定的)。
        assert_eq!(frame_to_ndjson(&from_json), line, "{f:?}");
    }
}

#[test]
fn ndjson_parser_never_panics_on_malformed_input() {
    for f in sample_frames() {
        let line = frame_to_ndjson(&f);
        // 全 char 境界のプレフィックス。
        for (i, _) in line.char_indices() {
            let _ = parse_frame_line(&line[..i]);
        }
        assert!(parse_frame_line(&line[..line.len() - 1]).is_err());

        // 各バイトを変異 (ASCII 文字列の範囲で) しても panic しない。
        let bytes = line.as_bytes();
        for i in 0..bytes.len() {
            let mut m = bytes.to_vec();
            m[i] = 0x22; // 引用符
            if let Ok(s) = std::str::from_utf8(&m) {
                let _ = parse_frame_line(s);
            }
        }
    }

    // 完全なランダムな文字列 (lossy で常に正当な UTF-8) と生バイト列。
    let mut rng = Lcg::new(0x4039_0dd5);
    for _ in 0..2_000 {
        let n = (rng.next_u32() % 64) as usize;
        let mut b = vec![0u8; n];
        for x in b.iter_mut() {
            *x = rng.next_u32() as u8;
        }
        let s = String::from_utf8_lossy(&b);
        let r = catch_unwind(AssertUnwindSafe(|| parse_frame_line(&s)));
        assert!(r.is_ok(), "parse_frame_line panicked on {s:?}");

        let (frames, errors) = read_frames_ndjson(Cursor::new(&b));
        // 行数が合わなくても panic しないことだけを固定する。
        assert!(frames.len() + errors.len() <= b.len() + 1);
    }

    // 空行・空白行はスキップされ、壊れた行は行番号付きで返る。
    let text =
        "\n  \r\n{\"kind\":\"nope\"}\n{\"kind\":\"token\",\"session\":1,\"token\":2,\"pos\":3}\n";
    let (frames, errors) = read_frames_ndjson(Cursor::new(text.as_bytes()));
    assert_eq!(frames.len(), 1);
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].line, 3);
    assert!(errors[0].message.contains("nope"));
}

#[test]
fn ndjson_reader_rejects_invalid_utf8_and_overlong_lines() {
    let (frames, errors) = read_frames_ndjson(Cursor::new(&[0xff, 0xfe, b'\n'][..]));
    assert!(frames.is_empty());
    assert_eq!(errors.len(), 1);
    assert!(errors[0].message.contains("utf-8"), "{}", errors[0].message);

    // 上限を超える行は内容を保持せず 1 個のエラーになり、次の行から読める。
    let mut data = vec![b'a'; denno_telemetry::MAX_NDJSON_LINE_BYTES + 1];
    data.push(b'\n');
    data.extend_from_slice(b"{\"kind\":\"gap\",\"lost\":1}\n");
    let (frames, errors) = read_frames_ndjson(Cursor::new(data));
    assert_eq!(frames, vec![Frame::Gap { lost: 1 }]);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].message.contains("too long"));
}

// ---------------------------------------------------------------------------
// RollingLayerStats (リングバッファ)
// ---------------------------------------------------------------------------

#[test]
fn rolling_stats_empty_state_and_window_clamp() {
    let s = RollingLayerStats::new(3, 0);
    assert_eq!(s.n_layers(), 3);
    assert_eq!(s.window(), 1, "window 0 は 1 に切り上げ");
    assert_eq!(s.total_samples(), 0);
    for layer in 0..3u16 {
        assert_eq!(s.stats(layer), Some(LayerWindowStats::default()));
        assert_eq!(s.rejected(layer), Some(0));
    }
    assert_eq!(s.stats(3), None);
    assert_eq!(s.rejected(3), None);
    assert_eq!(s.rejected_total(), 0);

    // 層 0 本でも panic しない。
    let empty = RollingLayerStats::new(0, 8);
    assert_eq!(empty.n_layers(), 0);
    assert_eq!(empty.window(), 8);
    assert_eq!(empty.total_samples(), 0);
    assert_eq!(empty.stats(0), None);
    let mut e = empty;
    assert!(!e.push(0, 1.0));
    assert!(!e.reset_layer(0));
}

#[test]
fn rolling_stats_wraps_around_and_reports_exact_window() {
    let mut s = RollingLayerStats::new(2, 4);
    for i in 1..=6u32 {
        assert!(s.push(0, i as f32));
    }
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 4);
    assert_eq!(st.min, 3.0);
    assert_eq!(st.max, 6.0);
    assert_eq!(st.mean, 4.5);
    assert_eq!(s.total_samples(), 4);

    // 別 layer は独立。
    assert!(s.push(1, -1.0));
    assert_eq!(s.stats(1).unwrap().count, 1);
    assert_eq!(s.stats(1).unwrap().mean, -1.0);
    assert_eq!(s.total_samples(), 5);

    // reset_layer は対象だけ空にする。
    assert!(s.reset_layer(0));
    assert_eq!(s.stats(0).unwrap().count, 0);
    assert_eq!(s.stats(1).unwrap().count, 1);
    // reset は全層。
    s.reset();
    assert_eq!(s.total_samples(), 0);

    // 極値 (f32::MIN/MAX) でも有限に集計できる。
    let mut s = RollingLayerStats::new(1, 2);
    assert!(s.push(0, f32::MAX));
    assert!(s.push(0, f32::MIN));
    let st = s.stats(0).unwrap();
    assert_eq!(st.count, 2);
    assert_eq!(st.min, f32::MIN);
    assert_eq!(st.max, f32::MAX);
    assert!(st.mean.is_finite());
}

#[test]
fn rolling_stats_rejects_non_finite_and_out_of_range_layers() {
    let mut s = RollingLayerStats::new(2, 3);
    assert!(!s.push(0, f32::NAN));
    assert!(!s.push(0, f32::INFINITY));
    assert!(!s.push(0, f32::NEG_INFINITY));
    assert!(!s.push(2, 1.0)); // 範囲外
    assert_eq!(s.stats(0).unwrap().count, 0);
    assert_eq!(s.rejected(0), Some(3));
    assert_eq!(s.rejected_total(), 3);

    // push_slice は受理した個数だけを返す。
    let accepted = s.push_slice(1, &[1.0, f32::NAN, 2.0, f32::INFINITY, 3.0]);
    assert_eq!(accepted, 3);
    assert_eq!(s.stats(1).unwrap().count, 3);
    assert_eq!(s.rejected(1), Some(2));

    // reset_layer は拒否カウンタも戻す。
    assert!(s.reset_layer(1));
    assert_eq!(s.rejected(1), Some(0));
    assert_eq!(s.rejected_total(), 3);

    // 窓を超える push を大量に行っても count は窓長で頭打ち。
    let mut s = RollingLayerStats::new(1, 8);
    for i in 0..10_000 {
        assert!(s.push(0, i as f32));
    }
    assert_eq!(s.stats(0).unwrap().count, 8);
    assert_eq!(s.stats(0).unwrap().min, 9_992.0);
    assert_eq!(s.stats(0).unwrap().max, 9_999.0);
    assert_eq!(s.total_samples(), 8);
}

// ---------------------------------------------------------------------------
// 統計 / 活性 / ルーティング
// ---------------------------------------------------------------------------

#[test]
fn topk_softmax_boundaries_and_non_finite_logits() {
    assert_eq!(
        topk_softmax(&[], 0),
        denno_telemetry::TopK {
            chosen: 0,
            entropy: 0.0,
            entries: Vec::new()
        }
    );
    assert_eq!(topk_softmax(&[], 10).entries.len(), 0);

    let l = [1.0f32, 2.0, 3.0];
    assert!(topk_softmax(&l, 0).entries.is_empty());
    let all = topk_softmax(&l, usize::MAX);
    assert_eq!(all.entries.len(), 3);
    assert!(all
        .entries
        .iter()
        .all(|&(_, p)| p.is_finite() && (0.0..=1.0).contains(&p)));

    // 同点は id 昇順 (決定的)。
    let ties = [1.0f32, 1.0, 1.0, 0.0];
    let a = topk_softmax(&ties, 3);
    let b = topk_softmax(&ties, 3);
    assert_eq!(a, b);
    assert_eq!(
        a.entries.iter().map(|e| e.0).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // NaN / ±Inf が混じっても確率とエントロピーは有限で [0,1]。
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0];
    let tk = topk_softmax(&bad, 10);
    assert!(tk.entropy.is_finite() && tk.entropy >= 0.0);
    assert_eq!(tk.entries.len(), 5);
    for (_, p) in &tk.entries {
        assert!(p.is_finite(), "p={p}");
        assert!((0.0..=1.0).contains(p), "p={p}");
    }

    // 確率和は 1 を超えない (丸め誤差込み)。
    let sum: f32 = tk.entries.iter().map(|e| e.1).sum();
    assert!(sum <= 1.0 + 1e-5, "sum={sum}");
}

#[test]
fn layer_act_frame_boundaries_and_determinism() {
    let mut scratch = vec![(123.0f32, 999u32)];

    // k == 0 / 空 / 全部 0 / 非有限のみ → 空。
    assert!(matches!(layer_act_frame(0, &[1.0, 2.0], 0, &mut scratch),
        Frame::LayerAct { idx, val, .. } if idx.is_empty() && val.is_empty()));
    assert!(matches!(layer_act_frame(0, &[], 8, &mut scratch),
        Frame::LayerAct { idx, val, .. } if idx.is_empty() && val.is_empty()));
    assert!(
        matches!(layer_act_frame(0, &[0.0, -0.0, 0.0], 8, &mut scratch),
        Frame::LayerAct { idx, val, .. } if idx.is_empty() && val.is_empty())
    );
    assert!(
        matches!(layer_act_frame(0, &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], 8, &mut scratch),
        Frame::LayerAct { idx, val, .. } if idx.is_empty() && val.is_empty())
    );

    // k > len は len 個まで。idx は昇順、val は [0,1] の f16。
    let x = [1.0f32, -3.0, 2.0, f32::NAN, 0.5];
    let f = layer_act_frame(7, &x, 100, &mut scratch);
    let Frame::LayerAct { layer, idx, val } = f else {
        panic!("variant")
    };
    assert_eq!(layer, 7);
    assert_eq!(idx, vec![0, 1, 2, 4]);
    assert_eq!(val.len(), idx.len());
    for (i, &h) in val.iter().enumerate() {
        let v = f16_bits_to_f32(h);
        assert!(v.is_finite() && (0.0..=1.0).contains(&v), "idx {i} v {v}");
    }
    // 最大 |x| の index 1 が 1.0。
    assert_eq!(val[1], f32_to_f16_bits(1.0));

    // 同値の |x| は index 昇順で決定的。
    let tie = [1.0f32, -1.0, 1.0];
    let a = layer_act_frame(1, &tie, 2, &mut scratch);
    let b = layer_act_frame(1, &tie, 2, &mut scratch);
    assert_eq!(a, b);
    let Frame::LayerAct { idx, .. } = a else {
        panic!("variant")
    };
    assert_eq!(idx, vec![0, 1]);

    // scratch は前回の内容を引き継がない。
    let mut dirty = vec![(9.0f32, 9u32); 32];
    let f = layer_act_frame(0, &[2.0], 1, &mut dirty);
    let Frame::LayerAct { idx, .. } = f else {
        panic!("variant")
    };
    assert_eq!(idx, vec![0]);
}

#[test]
fn normalize_roles_and_rms_boundaries() {
    assert_eq!(normalize_roles([0.0; 5]), [0.0; 5]);
    assert_eq!(normalize_roles([-1.0, -2.0, -3.0, -4.0, -5.0]), [0.0; 5]);
    assert_eq!(normalize_roles([f32::NAN; 5]), [0.0; 5]);
    assert_eq!(normalize_roles([f32::INFINITY; 5]), [0.0; 5]);
    assert_eq!(normalize_roles([f32::NEG_INFINITY; 5]), [0.0; 5]);

    let n = normalize_roles([1.0, 2.0, f32::NAN, 0.0, f32::INFINITY]);
    assert_eq!(n, [0.5, 1.0, 0.0, 0.0, 0.0]);
    for &v in &n {
        assert!(v.is_finite() && (0.0..=1.0).contains(&v));
    }

    // role_act_frame は正規化値の f16。
    let f = role_act_frame(4, [2.0, 1.0, 0.0, 0.0, 0.0]);
    let Frame::RoleAct {
        layer,
        attn,
        gdn,
        router,
        shex,
        ple,
    } = f
    else {
        panic!("variant")
    };
    assert_eq!(layer, 4);
    assert_eq!(f16_bits_to_f32(attn), 1.0);
    assert_eq!(f16_bits_to_f32(gdn), 0.5);
    assert_eq!((router, shex, ple), (0, 0, 0));

    // rms: 空は 0。非有限はそのまま伝播する (既存の契約)。
    assert_eq!(rms(&[]), 0.0);
    assert_eq!(rms(&[0.0, 0.0]), 0.0);
    assert!((rms(&[3.0, 4.0]) - (12.5f32).sqrt()).abs() < 1e-6);
    assert!(rms(&[f32::NAN]).is_nan());
    assert!(rms(&[f32::INFINITY]).is_infinite());
    // 有限入力の二乗和は f64 で持つので、f32::MAX でも Inf に潰れない。
    assert_eq!(rms(&[f32::MAX]), f32::MAX);
    assert_eq!(rms(&[f32::MIN]), f32::MAX);
}

#[test]
fn expert_residency_and_router_topk_boundaries() {
    // 1000 個 (重複あり・未ソート) → 昇順・重複なし・RESIDENCY_MAX 本。
    // 13 と 700 は互いに素なので 700 種すべてが出る。
    let raw: Vec<u16> = (0..1000u32).map(|i| ((i * 13) % 700) as u16).collect();
    let Frame::ExpertResidency { layer, in_vram } = expert_residency_frame(5, &raw) else {
        panic!("variant")
    };
    assert_eq!(layer, 5);
    assert_eq!(in_vram.len(), RESIDENCY_MAX);
    assert!(in_vram.windows(2).all(|w| w[0] < w[1]), "昇順・重複なし");
    assert_eq!(in_vram[0], 0);
    assert_eq!(in_vram[RESIDENCY_MAX - 1], 511);

    assert!(matches!(expert_residency_frame(0, &[]),
        Frame::ExpertResidency { in_vram, .. } if in_vram.is_empty()));

    // router_topk: 重み降順・同値は index 昇順。
    let Frame::RouterTopK {
        layer,
        experts,
        weights,
    } = router_topk_frame(9, &[0, 1, 2, 3], &[0.1, 0.9, 0.5, 0.5])
    else {
        panic!("variant")
    };
    assert_eq!(layer, 9);
    assert_eq!(experts, vec![1, 2, 3, 0]);
    assert_eq!(weights.len(), 4);
    assert_eq!(
        f16_bits_to_f32(weights[0]),
        f16_bits_to_f32(f32_to_f16_bits(0.9))
    );

    // 長さ不一致は短い方に揃える。
    let Frame::RouterTopK {
        experts, weights, ..
    } = router_topk_frame(1, &[0, 1, 2], &[0.2])
    else {
        panic!("variant")
    };
    assert_eq!((experts.len(), weights.len()), (1, 1));

    // usize::MAX は u16::MAX に飽和する。
    let Frame::RouterTopK { experts, .. } = router_topk_frame(0, &[usize::MAX], &[1.0]) else {
        panic!("variant")
    };
    assert_eq!(experts, vec![u16::MAX]);

    // 空は空。
    let Frame::RouterTopK {
        experts, weights, ..
    } = router_topk_frame(0, &[], &[])
    else {
        panic!("variant")
    };
    assert!(experts.is_empty() && weights.is_empty());
}

// ---------------------------------------------------------------------------
// capture::FileSink
// ---------------------------------------------------------------------------

static SINK_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(tag: &str) -> std::path::PathBuf {
    let seq = SINK_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "denno-telemetry-4039-{tag}-{}-{seq}.cap",
        std::process::id()
    ))
}

#[test]
fn capture_sink_writes_atomically_and_reports_errors() {
    let frames = sample_frames();

    // DNTL: 連結フレームとして読み戻せる。
    let path = unique_temp_path("dntl");
    {
        let mut sink = FileSink::create(&path, Format::Dntl).unwrap();
        assert_eq!(sink.format(), Format::Dntl);
        assert_eq!(sink.path(), path.as_path());
        assert_eq!(sink.write_frames(&frames).unwrap(), frames.len());
        assert_eq!(sink.frames_written(), frames.len() as u64);
        assert!(sink.bytes_written() > 0);
        sink.flush().unwrap();
        let stats = sink.finish().unwrap();
        assert_eq!(stats.frames, frames.len() as u64);
        assert_eq!(stats.bytes, std::fs::metadata(&path).unwrap().len());
    }
    let data = std::fs::read(&path).unwrap();
    let mut off = 0;
    let mut got = Vec::new();
    while off < data.len() {
        let (f, used) = Frame::decode_prefix(&data[off..]).unwrap();
        got.push(f);
        off += used;
    }
    assert_eq!(got, frames);
    std::fs::remove_file(&path).unwrap();

    // NDJSON: 行数と内容。
    let path = unique_temp_path("ndjson");
    {
        let mut sink = FileSink::create(&path, Format::Ndjson).unwrap();
        assert_eq!(sink.format().name(), "ndjson");
        sink.write_frame(&frames[0]).unwrap();
        sink.write_frame(&frames[1]).unwrap();
        let stats = sink.finish().unwrap();
        assert_eq!(stats.frames, 2);
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(
        parse_frame_line(lines[0]).unwrap(),
        Frame::decode(&frames[0].encode()).unwrap()
    );
    std::fs::remove_file(&path).unwrap();

    // Drop だけでも公開される (best-effort commit)。
    let path = unique_temp_path("drop");
    {
        let mut sink = FileSink::create(&path, Format::Dntl).unwrap();
        sink.write_frame(&Frame::Gap { lost: 3 }).unwrap();
    }
    let data = std::fs::read(&path).unwrap();
    let (f, used) = Frame::decode_prefix(&data).unwrap();
    assert_eq!(f, Frame::Gap { lost: 3 });
    assert_eq!(used, data.len());
    std::fs::remove_file(&path).unwrap();

    // エラー系は Err を返し panic しない。
    assert!(FileSink::create("", Format::Dntl).is_err());
    let dir = std::env::temp_dir();
    assert!(FileSink::create(&dir, Format::Dntl).is_err());
    let missing_parent = dir.join("denno-4039-missing-dir").join("x.cap");
    assert!(FileSink::create(&missing_parent, Format::Dntl).is_err());
}

// ---------------------------------------------------------------------------
// 並行性
// ---------------------------------------------------------------------------

#[test]
fn concurrent_emit_and_drain_does_not_deadlock_or_lose_frames() {
    let _g = global_lock();
    let was_enabled = denno_telemetry::enabled();
    denno_telemetry::set_enabled_for_tests(true);
    // 前のテストが残したフレームを捨てる。
    while denno_telemetry::try_recv_nowait().is_some() {}
    let dropped_before = denno_telemetry::dropped();

    let producers = 4usize;
    let per_thread = 500u64;
    let total = producers as u64 * per_thread;
    assert!(
        total <= denno_telemetry::channel_cap() as u64,
        "容量内で試す"
    );

    let done = Arc::new(AtomicBool::new(false));
    let drainer = {
        let done = Arc::clone(&done);
        std::thread::spawn(move || {
            let mut got = Vec::new();
            while !done.load(Ordering::Acquire) {
                if let Some(f) = denno_telemetry::try_recv_timeout(Duration::from_millis(2)) {
                    got.push(f);
                }
            }
            while let Some(f) = denno_telemetry::try_recv_nowait() {
                got.push(f);
            }
            got
        })
    };

    let mut handles = Vec::new();
    for t in 0..producers {
        handles.push(std::thread::spawn(move || {
            for i in 0..per_thread {
                denno_telemetry::emit(Frame::Token {
                    session: t as u32,
                    token: i as u32,
                    pos: (t as u32) << 20 | i as u32,
                });
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    done.store(true, Ordering::Release);
    let got = drainer.join().unwrap();

    assert_eq!(got.len() as u64, total, "取りこぼし");
    assert_eq!(
        denno_telemetry::dropped(),
        dropped_before,
        "容量内なのにドロップ"
    );
    // 各 producer のフレームが過不足なく届く。
    for t in 0..producers {
        let n = got
            .iter()
            .filter(|f| matches!(f, Frame::Token { session, .. } if *session == t as u32))
            .count();
        assert_eq!(n as u64, per_thread, "producer {t}");
    }
    // 届いたフレームはどれも正規形で往復できる。
    for f in got.iter().take(16) {
        assert_eq!(Frame::decode(&f.encode()).unwrap(), *f);
    }

    denno_telemetry::set_enabled_for_tests(was_enabled);
}

#[test]
fn concurrent_clients_guard_churn_restores_base_value() {
    let _g = global_lock();
    denno_telemetry::set_clients(7);
    assert_eq!(denno_telemetry::clients(), 7);

    // 単一スレッドの入れ子: 全 drop 後に基底へ戻る。
    {
        let g1 = ClientsGuard::new(2);
        assert_eq!(denno_telemetry::clients(), 2);
        {
            let g2 = ClientsGuard::new(5);
            assert_eq!(denno_telemetry::clients(), 5);
            drop(g2);
        }
        drop(g1);
    }
    assert_eq!(denno_telemetry::clients(), 7);

    // 並行 churn: panic / デッドロックせず、全 drop 後に基底へ戻る。
    let mut handles = Vec::new();
    for t in 0..8usize {
        handles.push(std::thread::spawn(move || {
            for i in 0..200 {
                let g = ClientsGuard::new(t + 1);
                // 誰かの guard が生きている間は 0 にはならない。
                assert!(denno_telemetry::clients() > 0);
                if i % 3 == 0 {
                    std::thread::yield_now();
                }
                drop(g);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(denno_telemetry::clients(), 7, "基底値に戻っていない");
}

#[test]
fn concurrent_pure_codec_roundtrip_has_no_panic() {
    // グローバル状態に触れない純関数を複数スレッドで回す。
    let frames = Arc::new(sample_frames());
    let mut handles = Vec::new();
    for _ in 0..4 {
        let frames = Arc::clone(&frames);
        handles.push(std::thread::spawn(move || {
            for _ in 0..200 {
                for f in frames.iter() {
                    let enc = f.encode();
                    assert_eq!(Frame::decode(&enc).unwrap(), *f);
                    let line = frame_to_ndjson(f);
                    assert_eq!(
                        parse_frame_line(&line).unwrap(),
                        Frame::decode(&enc).unwrap()
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}
