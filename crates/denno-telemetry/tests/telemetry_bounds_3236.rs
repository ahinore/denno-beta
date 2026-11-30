//! task 3236: フレームの時刻 / 連番の極値、巨大メタデータ、末尾の改行なし
//! 切り詰め行、そしてエラー報告の清潔さを固定する。
//!
//! 検証すること:
//!
//! 1. **極値の連番 / 時刻**: `Token.pos` の u32::MAX、`Prefill.ns` / `Step.ns` の
//!    u64::MAX、`Gap.lost` の u32::MAX が両ワイヤ (DNTL / NDJSON) で 1 ビットも
//!    変わらず戻る。単調増加の列 (pos / ns) がストリーム往復後も狭義単調のまま。
//! 2. **varint の極値**: u64::MAX は 10 バイト (末尾 0x01) で往復し、10 バイト目に
//!    1 ビットを超える値を持つ varint (真値が u64 を超える) は黙って切り詰めず
//!    `Err`、11 バイト以上は `varint too long`、途中で切れた varint は
//!    `varint truncated`。u32 の varint も u32::MAX 超で `Err`。
//! 3. **巨大メタデータ**: 合計が 1 フレーム上限を超える ServerInfo (各文字列は
//!    上限未満) は DNTL で `frame too large`、NDJSON で `line too long` になり、
//!    panic せず、ストリームは次の行から復帰する。上限内の大きな文字列は往復する。
//! 4. **改行なしの切り詰め最終行**: 末尾に改行の無い不完全な JSON 行は行番号付きの
//!    1 エラーになり、直前までの有効フレームは失われない。不完全な UTF-8 も同様。
//! 5. **行長上限の境界**: 内容 (改行を除く) がちょうど
//!    [`MAX_NDJSON_LINE_BYTES`] の正当な行はストリームでも通る
//!    (`parse_frame_line` と同じ判定)。1 バイト超えは `line too long`。
//!
//! 「panic しない」は catch_unwind ではなく素で呼んで落ちたらテストが落ちる
//! ことで検証する (既存の NDJSON/DNTL テストと同じ方針)。

use denno_telemetry::{
    frame_to_ndjson, get_varint_u32, get_varint_u64, kind, next_session_id, parse_frame_line,
    put_varint_u32, put_varint_u64, read_frames_ndjson, write_frame_ndjson, Frame, NdjsonFrames,
    MAX_FRAME_BYTES, MAX_NDJSON_LINE_BYTES, MAGIC, VERSION,
};
use std::io::Cursor;

/// DNTL と NDJSON の両方で厳密往復することを確かめる。
fn assert_roundtrip_both(f: &Frame) {
    let enc = f.encode();
    assert_eq!(
        Frame::decode(&enc).unwrap_or_else(|e| panic!("DNTL 復号失敗 kind {}: {e}", f.kind())),
        *f,
        "DNTL 往復で変わった: {f:?}"
    );
    let line = frame_to_ndjson(f);
    assert_eq!(
        parse_frame_line(&line).unwrap_or_else(|e| panic!("NDJSON 復号失敗: {e}")),
        *f,
        "NDJSON 往復で変わった: {line}"
    );
    let mut out = Vec::new();
    write_frame_ndjson(&mut out, f).unwrap();
    let (got, errs) = read_frames_ndjson(Cursor::new(out));
    assert!(errs.is_empty(), "ストリーム往復でエラー: {errs:?}");
    assert_eq!(got, vec![f.clone()], "ストリーム往復で変わった");
}

// ---------- 1. 極値の連番 / 時刻 ----------

#[test]
fn extreme_sequence_and_timestamp_values_roundtrip() {
    let frames = vec![
        Frame::Token {
            session: u32::MAX,
            token: u32::MAX,
            pos: u32::MAX,
        },
        Frame::Prefill {
            session: 1,
            prompt_tokens: u32::MAX,
            ns: u64::MAX,
            tokens: vec![u32::MAX],
        },
        Frame::Step {
            width: u32::MAX,
            ns: u64::MAX,
        },
        Frame::OpSummary {
            ops: vec![(u8::MAX, u64::MAX)],
        },
        Frame::Gap { lost: u32::MAX },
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
        Frame::TierStats {
            vram_used_mb: u32::MAX,
            vram_total_mb: u32::MAX,
            ram_experts: u32::MAX,
            ssd_reads: u32::MAX,
        },
    ];
    for f in &frames {
        assert_roundtrip_both(f);
    }

    // u64::MAX の ns は 10 バイト varint で載り、末尾バイトは 0x01。
    let mut v = Vec::new();
    put_varint_u64(&mut v, u64::MAX);
    assert_eq!(v.len(), 10, "u64::MAX の varint 長が違う: {v:?}");
    assert_eq!(*v.last().unwrap(), 0x01, "最終バイトが違う: {v:?}");
    assert_eq!(get_varint_u64(&v).expect("u64::MAX の読み戻し"), (u64::MAX, 10));
}

#[test]
fn monotonic_sequence_is_preserved_through_stream_roundtrip() {
    // pos は 1e6 刻みで u32 の上限近くまで、ns は 2^40 刻みで u64 の上限近くまで。
    let mut frames = Vec::new();
    let mut pos: u32 = 0;
    let mut ns: u64 = 0;
    for i in 0..500u32 {
        frames.push(Frame::Token {
            session: 3,
            token: i,
            pos,
        });
        frames.push(Frame::Prefill {
            session: 3,
            prompt_tokens: i,
            ns,
            tokens: vec![i],
        });
        if i % 50 == 0 {
            frames.push(Frame::Gap { lost: i });
        }
        pos = pos.saturating_add(1_000_000);
        ns = ns.saturating_add(1u64 << 40);
    }
    assert!(pos < u32::MAX && ns < u64::MAX, "上限に張り付いた");

    let mut bytes = Vec::new();
    for f in &frames {
        write_frame_ndjson(&mut bytes, f).unwrap();
    }
    let (got, errs) = read_frames_ndjson(Cursor::new(bytes));
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(got, frames, "順序 / 内容が変わった");

    let mut last_pos: Option<u32> = None;
    let mut last_ns: Option<u64> = None;
    for f in &got {
        match f {
            Frame::Token { pos, .. } => {
                if let Some(p) = last_pos {
                    assert!(*pos > p, "pos が単調増加でない: {p} -> {pos}");
                }
                last_pos = Some(*pos);
            }
            Frame::Prefill { ns, .. } => {
                if let Some(n) = last_ns {
                    assert!(*ns > n, "ns が単調増加でない: {n} -> {ns}");
                }
                last_ns = Some(*ns);
            }
            _ => {}
        }
    }

    // DNTL でも同じ列がそのまま戻る (ns の u64 精度が落ちない)。
    let mut blob = Vec::new();
    for f in &frames {
        blob.extend_from_slice(&f.encode());
    }
    let mut off = 0usize;
    let mut n = 0usize;
    while off < blob.len() {
        let (f, used) = Frame::decode_prefix(&blob[off..]).expect("DNTL 連結の復号");
        assert_eq!(f, frames[n], "DNTL 連結の {n} 番目が違う");
        off += used;
        n += 1;
    }
    assert_eq!(n, frames.len(), "DNTL 連結の要素数が違う");
    assert_eq!(off, blob.len(), "DNTL 連結の消費バイトが違う");
}

#[test]
fn session_sequence_is_strictly_increasing() {
    let a = next_session_id();
    let b = next_session_id();
    assert_eq!(b, a.wrapping_add(1), "セッション連番が 1 ずつ増えない: {a} -> {b}");
    let c = next_session_id();
    assert!(c > b || (b == u32::MAX && c == 0), "連番が単調でない: {b} -> {c}");
}

// ---------- 2. varint の極値 ----------

#[test]
fn varint_extremes_roundtrip_and_overflow_is_rejected() {
    for v in [0u64, 1, 127, 128, 1 << 63, u64::MAX - 1, u64::MAX] {
        let mut buf = Vec::new();
        put_varint_u64(&mut buf, v);
        assert_eq!(get_varint_u64(&buf).expect("読み戻し"), (v, buf.len()));
    }
    for v in [0u32, 1, 127, 128, u32::MAX] {
        let mut buf = Vec::new();
        put_varint_u32(&mut buf, v);
        assert_eq!(get_varint_u32(&buf).expect("読み戻し"), (v, buf.len()));
    }

    // 真値が u64 を超える 10 バイト varint は黙って u64::MAX に潰さず Err。
    let mut overflow = vec![0xffu8; 9];
    overflow.push(0x7f);
    let err = get_varint_u64(&overflow).expect_err("u64 を超える varint が通った");
    assert!(err.contains("overflows u64"), "分類語が無い: {err}");

    // 11 バイト以上は長さで Err。
    let too_long = vec![0x80u8; 11];
    let err = get_varint_u64(&too_long).expect_err("11 バイト varint が通った");
    assert!(err.contains("too long"), "分類語が無い: {err}");

    // 継続ビットが立ったまま終端 → 切り詰め。
    let err = get_varint_u64(&[0x80, 0x80]).expect_err("切り詰め varint が通った");
    assert!(err.contains("truncated"), "分類語が無い: {err}");

    // u32 は u32::MAX を超える varint で Err。
    let mut over32 = Vec::new();
    put_varint_u64(&mut over32, u32::MAX as u64 + 1);
    let err = get_varint_u32(&over32).expect_err("u32 を超える varint が通った");
    assert!(err.contains("u32"), "分類語が無い: {err}");

    // 壊れた varint はフレーム復号でも Err (panic しない)。
    let mut bad = Frame::Gap { lost: 1 }.encode();
    bad.truncate(bad.len() - 1);
    bad.push(0x80);
    let err = Frame::decode(&bad).expect_err("壊れた varint のフレームが通った");
    assert!(!err.is_empty());

    // フレーム内の u64 フィールド (Step.ns) でも u64 を超える varint は Err。
    let mut over = Vec::new();
    over.extend_from_slice(&MAGIC);
    over.push(VERSION);
    over.push(kind::STEP);
    put_varint_u32(&mut over, 1); // width
    over.extend_from_slice(&[0x80u8; 9]);
    over.push(0x7f); // ns: 真値が u64 を超える
    let err = Frame::decode(&over).expect_err("u64 を超える ns のフレームが通った");
    assert!(err.contains("overflows u64"), "分類語が無い: {err}");
}

// ---------- 3. 巨大メタデータ ----------

#[test]
fn oversized_metadata_errors_cleanly_and_stream_recovers() {
    // 各文字列は上限未満、合計が 1 フレーム上限を超える ServerInfo。
    let chunk = "m".repeat(MAX_FRAME_BYTES / 2 - 64);
    let big = Frame::ServerInfo {
        model: chunk.clone(),
        model_id: chunk.clone(),
        quant: chunk.clone(),
        slots: 1,
        context: 2,
        layers: 3,
    };
    let enc = big.encode();
    assert!(enc.len() > MAX_FRAME_BYTES, "テスト前提が崩れた: {}", enc.len());
    let err = Frame::decode(&enc).expect_err("上限超えのフレームが通った");
    assert!(err.contains("frame too large"), "分類語が無い: {err}");
    assert!(
        err.contains(&enc.len().to_string()),
        "実際の長さが文言に無い: {err}"
    );

    // NDJSON 側は走査前に line too long で弾く。
    let line = frame_to_ndjson(&big);
    assert!(line.len() > MAX_NDJSON_LINE_BYTES);
    let err = parse_frame_line(&line).expect_err("上限超えの行が通った");
    assert!(err.contains("line too long"), "分類語が無い: {err}");

    // ストリーム: 有効行 → 上限超え行 → 有効行。1 エラーで復帰する。
    let before = Frame::Gap { lost: 1 };
    let after = Frame::Gap { lost: 2 };
    let mut bytes = Vec::new();
    write_frame_ndjson(&mut bytes, &before).unwrap();
    bytes.extend_from_slice(line.as_bytes());
    bytes.push(b'\n');
    write_frame_ndjson(&mut bytes, &after).unwrap();
    let (got, errs) = read_frames_ndjson(Cursor::new(bytes));
    assert_eq!(got, vec![before, after], "巨大行の後で復帰できていない");
    assert_eq!(errs.len(), 1, "エラー数が違う: {errs:?}");
    assert_eq!(errs[0].line, 2);
    assert!(errs[0].message.contains("line too long"), "{}", errs[0].message);
}

#[test]
fn large_but_legal_metadata_roundtrips() {
    // 1 MiB の文字列は両ワイヤで往復する (上限の 1/8)。
    let model = "z".repeat(1024 * 1024);
    let f = Frame::ServerInfo {
        model: model.clone(),
        model_id: "id".to_string(),
        quant: "q4_k_m".to_string(),
        slots: 4,
        context: 131072,
        layers: 48,
    };
    assert_roundtrip_both(&f);
    assert_eq!(f.encode().len(), Frame::decode(&f.encode()).unwrap().encode().len());
}

// ---------- 4. 改行なしの切り詰め最終行 ----------

#[test]
fn truncated_trailing_line_without_newline_is_reported_once() {
    let good = Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    };
    let mut bytes = Vec::new();
    write_frame_ndjson(&mut bytes, &good).unwrap();
    // 改行なし・閉じ括弧なしの最終行。
    bytes.extend_from_slice(br#"{"kind":"token","session":1,"token":2,"po"#);

    let mut it = NdjsonFrames::new(Cursor::new(bytes));
    let first = it.next().expect("1 個目が無い").expect("有効行が Err");
    assert_eq!(first, good);
    let err = it.next().expect("切り詰め行の結果が無い").expect_err("切り詰め行が通った");
    assert_eq!(err.line, 2, "行番号が違う: {err:?}");
    assert!(
        err.message.contains("unexpected end") || err.message.contains("unterminated"),
        "文言が違う: {}",
        err.message
    );
    assert!(err.to_string().starts_with("line 2: "), "{err}");
    assert!(it.next().is_none(), "EOF 後も要素を返した");
    assert_eq!(it.line_no(), 2);

    // 不完全な UTF-8 で終わる最終行も 1 エラー。
    let mut bytes = Vec::new();
    write_frame_ndjson(&mut bytes, &good).unwrap();
    bytes.extend_from_slice(br#"{"kind":"gap","lost":"#);
    bytes.push(0xc3); // 2 バイト列の 1 バイト目で切れている
    let (frames, errs) = read_frames_ndjson(Cursor::new(bytes));
    assert_eq!(frames, vec![good.clone()]);
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert_eq!(errs[0].line, 2);
    assert!(errs[0].message.contains("utf-8"), "{}", errs[0].message);

    // 空白だけで終わる最終行 (改行なし) は空行として読み飛ばす。
    let mut bytes = Vec::new();
    write_frame_ndjson(&mut bytes, &good).unwrap();
    bytes.extend_from_slice(b"   ");
    let (frames, errs) = read_frames_ndjson(Cursor::new(bytes));
    assert_eq!(frames, vec![good]);
    assert!(errs.is_empty(), "{errs:?}");
}

// ---------- 5. 行長上限の境界 ----------

/// 内容 (改行を除く) がちょうど上限の正当な NDJSON 行を作る。
fn line_at_cap() -> Frame {
    let probe = Frame::ServerInfo {
        model: String::new(),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    };
    let base = frame_to_ndjson(&probe).len();
    assert!(base < MAX_NDJSON_LINE_BYTES);
    Frame::ServerInfo {
        model: "a".repeat(MAX_NDJSON_LINE_BYTES - base),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    }
}

#[test]
fn line_exactly_at_cap_is_accepted_by_stream() {
    let f = line_at_cap();
    let line = frame_to_ndjson(&f);
    assert_eq!(line.len(), MAX_NDJSON_LINE_BYTES, "テスト前提が崩れた");

    // parse_frame_line は「上限ちょうど」を通す。
    assert_eq!(parse_frame_line(&line).expect("上限ちょうどの行が弾かれた"), f);

    // ストリームも同じ判定で通す (改行は上限に数えない)。
    let mut bytes = line.into_bytes();
    bytes.push(b'\n');
    let (got, errs) = read_frames_ndjson(Cursor::new(bytes));
    assert!(errs.is_empty(), "上限ちょうどの行をストリームが弾いた: {errs:?}");
    assert_eq!(got, vec![f]);
}

#[test]
fn line_one_byte_over_cap_is_rejected_by_stream() {
    let f = line_at_cap();
    let line = frame_to_ndjson(&f);
    let mut over = line.clone().into_bytes();
    // 1 バイト伸ばす: 文字列の中に 1 文字足す。
    let idx = over.iter().position(|&b| b == b'a').unwrap();
    over.insert(idx, b'a');
    assert_eq!(over.len(), MAX_NDJSON_LINE_BYTES + 1);
    over.push(b'\n');
    let (got, errs) = read_frames_ndjson(Cursor::new(over));
    assert!(got.is_empty(), "上限超えの行が通った");
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].message.contains("line too long"), "{}", errs[0].message);
}

// ---------- 6. エラー文言 ----------

#[test]
fn bound_errors_are_nonempty_and_classified() {
    let cases: Vec<(&str, String)> = vec![
        (
            "line too long",
            parse_frame_line(&"x".repeat(MAX_NDJSON_LINE_BYTES + 1)).unwrap_err(),
        ),
        (
            "not a non-negative integer",
            parse_frame_line(r#"{"kind":"step","width":1,"ns":18446744073709551616}"#)
                .unwrap_err(),
        ),
        (
            "overflows u32",
            parse_frame_line(r#"{"kind":"token","session":1,"token":2,"pos":4294967296}"#)
                .unwrap_err(),
        ),
        (
            "overflows u16",
            parse_frame_line(r#"{"kind":"expert_skip","layer":65536,"experts":[]}"#).unwrap_err(),
        ),
        (
            "unexpected end",
            parse_frame_line(r#"{"kind":"gap","lost":"#).unwrap_err(),
        ),
        (
            "unknown kind",
            parse_frame_line(r#"{"kind":"nope"}"#).unwrap_err(),
        ),
        (
            "frame too large",
            Frame::decode(&{
                let f = Frame::ServerInfo {
                    model: "m".repeat(MAX_FRAME_BYTES),
                    model_id: String::new(),
                    quant: String::new(),
                    slots: 0,
                    context: 0,
                    layers: 0,
                };
                f.encode()
            })
            .unwrap_err(),
        ),
        ("bad magic", Frame::decode(b"XXXX\x01\x05").unwrap_err()),
        (
            "truncated",
            Frame::decode(&{
                let mut b = Frame::Gap { lost: 1 }.encode();
                b.truncate(b.len() - 1);
                b
            })
            .unwrap_err(),
        ),
    ];
    for (want, msg) in cases {
        assert!(!msg.is_empty(), "{want}: 文言が空");
        assert!(msg.contains(want), "{want}: 分類語が無い: {msg}");
    }
}
