//! task 3399: `Frame::decode_prefix` のチャンク境界とスライス安全性。
//!
//! 検証すること:
//!
//! 1. **全チャンク分割 (1..=64 B)**: 混在フレーム列を 1..=64 バイトずつ供給し、
//!    各フレームが完全に揃った時点でだけ `Ok` になり、`consumed` がその
//!    フレームのエンコード長と厳密に一致する。読み切り時の消費バイト合計は
//!    連結長と一致する (余り・欠けなし)。
//! 2. **全切断点**: 各フレームの全前方部分スライス (0..len) は必ず `Err` で、
//!    `Ok` を返して中途半端なフレームを通すことはない。完全長でのみ `Ok`。
//! 3. **Incomplete と Error の区別**: 有効フレームの切り詰めは「不完全」
//!    (truncated / varint truncated / 残りバイトに対して count 過大) に分類でき、
//!    壊れた入力 (bad magic / bad version / unknown kind / 過大宣言) は
//!    「破損」に分類できる。両者を取り違えない。
//! 4. **ゼロコピー・スライス安全**: 完全長スライスと、後続フレームを繋いだ
//!    長いバッファの先頭、どちらを渡しても結果と `consumed` は同じ。`consumed`
//!    はフレーム末尾で止まり、後続バイトを読まない。
//!
//! 「panic しない」は catch_unwind ではなく素で呼んで落ちたらテストが落ちる
//! ことで検証する (既存の DNTL テストと同じ方針)。

use denno_telemetry::{kind, put_varint_u32, Frame, MAGIC, VERSION};

/// 全 17 kind を網羅する混在フレーム列。varint が複数バイトになる値・
/// 64 バイトを超える長めのフレームも含める。
fn mixed_frames() -> Vec<Frame> {
    vec![
        Frame::ServerInfo {
            model: "denno-test".into(),
            model_id: "sha-0123456789abcdef".into(),
            quant: "q4_k_m".into(),
            slots: 300,
            context: 4096,
            layers: 48,
        },
        Frame::SessionAdmit {
            session: 70000,
            slot: 3,
            prompt_tokens: 128,
        },
        Frame::SessionDone {
            session: 70000,
            reason: 2,
            output_tokens: 65535,
        },
        Frame::Prefill {
            session: 1,
            prompt_tokens: 5,
            ns: u64::MAX - 1,
            tokens: vec![1, 300, 70000, 4, 5],
        },
        Frame::Token {
            session: 1,
            token: 70000,
            pos: 123456,
        },
        Frame::Step {
            width: 32,
            ns: 987654321,
        },
        Frame::OpSummary {
            ops: vec![(0, 1200), (3, 0), (7, 999_999)],
        },
        Frame::KvUsage {
            busy: vec![true, false, true],
            t_lens: vec![0, 300, 70000],
        },
        Frame::Gap { lost: u32::MAX },
        Frame::TopK {
            session: 9,
            chosen: 3,
            entropy_f16: 0x3c00,
            entries: vec![(70000, 0x3c00), (300, 0x3800), (4, 0)],
        },
        Frame::LayerRun {
            layer: 300,
            ops: vec![(1, 5), (2, 70000)],
        },
        Frame::LayerAct {
            layer: 47,
            idx: vec![0, 300, 70000, 123456],
            val: vec![0x3c00, 0x3800, 0, 0x3c00],
        },
        Frame::RoleAct {
            layer: 12,
            attn: 1,
            gdn: 2,
            router: 3,
            shex: 4,
            ple: 5,
        },
        Frame::ExpertResidency {
            layer: 3,
            in_vram: vec![0, 1, 2, 300, 65535],
        },
        Frame::TierStats {
            vram_used_mb: 1024,
            vram_total_mb: 2048,
            ram_experts: 300,
            ssd_reads: u32::MAX,
        },
        Frame::RouterTopK {
            layer: 9,
            experts: vec![300, 30000, 65535],
            weights: vec![0x3c00, 0x3800, 0],
        },
        Frame::ExpertSkip {
            layer: 21,
            experts: vec![0, 300, 60000],
        },
    ]
}

/// 切り詰め由来のエラーか (= Incomplete)。破損 (Corrupt) と区別する。
///
/// - 6 バイト未満はヘッダ自体が未完成なので Incomplete。
/// - ペイロード読みの境界超過は `truncated:` / `varint truncated` /
///   `cursor out of range`。
/// - 要素数宣言は読めたが本体が残りに収まらない場合は count 過大の文言。
fn is_incomplete(buf: &[u8], err: &str) -> bool {
    if buf.len() < 6 {
        return true;
    }
    err.contains("truncated") || err == "cursor out of range" || err.contains("大きすぎる")
}

fn assert_all_kinds_covered(frames: &[Frame]) {
    let mut seen = [false; 256];
    for f in frames {
        seen[f.kind() as usize] = true;
    }
    let expected = [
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
    ];
    for k in expected {
        assert!(seen[k as usize], "kind {k} が混在列に無い");
    }
    assert_eq!(expected.len(), 17, "kind 数が変わったら列も更新する");
}

#[test]
fn mixed_frame_set_covers_all_kinds_and_roundtrips() {
    let frames = mixed_frames();
    assert_all_kinds_covered(&frames);
    for f in &frames {
        let enc = f.encode();
        let (back, used) = Frame::decode_prefix(&enc)
            .unwrap_or_else(|e| panic!("kind {} の完全フレームが復号できない: {e}", f.kind()));
        assert_eq!(back, *f, "kind {} の往復が違う", f.kind());
        assert_eq!(
            used,
            enc.len(),
            "kind {} の consumed が長さと違う",
            f.kind()
        );
    }
}

#[test]
fn every_truncation_is_incomplete_and_only_full_length_is_ok() {
    for f in mixed_frames() {
        let enc = f.encode();
        for k in 0..enc.len() {
            let part = &enc[..k];
            match Frame::decode_prefix(part) {
                Ok((got, used)) => panic!(
                    "kind {}: {k}/{} B の切り詰めで Ok({:?}, {used}) を返した",
                    f.kind(),
                    enc.len(),
                    got
                ),
                Err(e) => assert!(
                    is_incomplete(part, &e),
                    "kind {}: {k}/{} B の切り詰めが Incomplete でない: {e}",
                    f.kind(),
                    enc.len()
                ),
            }
        }
        let (back, used) = Frame::decode_prefix(&enc).expect("完全フレームは復号できる");
        assert_eq!(back, f);
        assert_eq!(used, enc.len());
    }
}

#[test]
fn chunk_sizes_one_to_sixty_four_consume_exact_bytes() {
    let frames = mixed_frames();
    let mut blob = Vec::new();
    let lens: Vec<usize> = frames
        .iter()
        .map(|f| {
            let e = f.encode();
            let n = e.len();
            blob.extend_from_slice(&e);
            n
        })
        .collect();

    for chunk in 1..=64usize {
        let mut off = 0usize;
        let mut got = 0usize;
        while off < blob.len() {
            let want = &frames[got];
            let flen = lens[got];
            let mut avail = 0usize;
            loop {
                let end = (off + avail + chunk).min(blob.len());
                let slice = &blob[off..end];
                avail = slice.len();
                match Frame::decode_prefix(slice) {
                    Ok((f, used)) => {
                        assert_eq!(f, *want, "chunk {chunk}: frame {got} が違う");
                        assert_eq!(
                            used, flen,
                            "chunk {chunk}: frame {got} の consumed {used} != {flen}"
                        );
                        off += used;
                        got += 1;
                        break;
                    }
                    Err(e) => {
                        assert!(
                            avail < flen,
                            "chunk {chunk}: frame {got} は全 {flen} B 揃っているのに失敗: {e}"
                        );
                        assert!(
                            is_incomplete(slice, &e),
                            "chunk {chunk}: frame {got} の途中失敗が Incomplete でない: {e}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            off,
            blob.len(),
            "chunk {chunk}: 消費バイト合計が連結長と違う"
        );
        assert_eq!(got, frames.len(), "chunk {chunk}: 読めたフレーム数が違う");
    }
}

#[test]
fn corrupt_headers_are_errors_not_incomplete() {
    let f = Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    };
    let enc = f.encode();

    let mut bad_magic = enc.clone();
    bad_magic[0] ^= 0xff;
    let e = Frame::decode_prefix(&bad_magic).expect_err("bad magic が通った");
    assert!(
        !is_incomplete(&bad_magic, &e),
        "bad magic を Incomplete 扱い: {e}"
    );

    let mut bad_version = enc.clone();
    bad_version[4] = VERSION.wrapping_add(1);
    let e = Frame::decode_prefix(&bad_version).expect_err("bad version が通った");
    assert!(
        !is_incomplete(&bad_version, &e),
        "bad version を Incomplete 扱い: {e}"
    );

    let mut unknown_kind = enc.clone();
    unknown_kind[5] = 0xfe;
    let e = Frame::decode_prefix(&unknown_kind).expect_err("unknown kind が通った");
    assert!(
        !is_incomplete(&unknown_kind, &e),
        "unknown kind を Incomplete 扱い: {e}"
    );

    // 長さ宣言だけ過大な ServerInfo (本体は無い)。破損であり Incomplete ではない。
    let mut oversized = Vec::new();
    oversized.extend_from_slice(&MAGIC);
    oversized.push(VERSION);
    oversized.push(kind::SERVER_INFO);
    put_varint_u32(&mut oversized, denno_telemetry::MAX_FRAME_BYTES as u32 + 1);
    let e = Frame::decode_prefix(&oversized).expect_err("過大宣言が通った");
    assert!(
        !is_incomplete(&oversized, &e),
        "過大宣言を Incomplete 扱い: {e}"
    );
}

#[test]
fn exact_slice_and_embedded_buffer_agree() {
    let frames = mixed_frames();
    for (i, f) in frames.iter().enumerate() {
        let enc = f.encode();
        // 後続フレーム + 番兵を繋いだ長いバッファ。
        let mut host = enc.clone();
        host.extend_from_slice(&[0xaa; 37]);
        if let Some(next) = frames.get(i + 1) {
            host.extend_from_slice(&next.encode());
        }

        let (a, used_a) = Frame::decode_prefix(&enc).expect("完全長スライスが失敗");
        let (b, used_b) = Frame::decode_prefix(&host).expect("埋め込みバッファが失敗");
        assert_eq!(a, *f);
        assert_eq!(b, *f);
        assert_eq!(used_a, enc.len());
        assert_eq!(
            used_b,
            enc.len(),
            "後続バイトまで消費した: kind {}",
            f.kind()
        );
        assert_eq!(used_a, used_b);

        // 先頭から enc.len() だけの部分スライスも同じ結果 (境界で止まる)。
        let (c, used_c) = Frame::decode_prefix(&host[..enc.len()]).expect("部分スライスが失敗");
        assert_eq!(c, *f);
        assert_eq!(used_c, enc.len());
    }
}

#[test]
fn stream_offsets_stop_exactly_at_frame_boundaries() {
    let frames = mixed_frames();
    let mut blob = Vec::new();
    for f in &frames {
        blob.extend_from_slice(&f.encode());
    }

    let mut off = 0usize;
    for (i, f) in frames.iter().enumerate() {
        // 残り全体を渡しても、1 フレーム分だけ消費して止まる。
        let (got, used) = Frame::decode_prefix(&blob[off..]).expect("連結の復号が失敗");
        assert_eq!(got, *f);
        assert_eq!(used, f.encode().len());
        off += used;

        // 先頭から境界ちょうどのスライスを読み直すと、ちょうど i+1 個で
        // 消費合計が off に一致する (スライス長が消費バイトを規定する)。
        let mut p = 0usize;
        for (j, g) in frames[..=i].iter().enumerate() {
            let (back, n) = Frame::decode_prefix(&blob[p..off])
                .unwrap_or_else(|e| panic!("境界スライス {} B で frame {j} が失敗: {e}", off));
            assert_eq!(back, *g, "境界スライスで frame {j} が違う");
            p += n;
        }
        assert_eq!(p, off, "境界スライス {off} B の消費合計が違う");
    }
    assert_eq!(
        off,
        blob.len(),
        "全フレーム消費後のオフセットが連結長と違う"
    );
}
