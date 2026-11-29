//! task 3089: DNTL バイナリデコーダのバージョン不一致・未知タグ・
//! ゼロ長ペイロード・最大長境界を固定する。
//!
//! 検証すること:
//!
//! 1. **未対応バージョン**: version バイト 0..=255 のうち現行 (1) 以外は全て
//!    `unsupported version` で Err になり、宣言された値を文言に含む。ペイロードが
//!    後ろに付いていてもバージョン判定が先に効き、本体は読まない。
//! 2. **未知フレームタグ**: kind 0 と 18..=255 (有効タグは 1..=17) は全て
//!    `unknown kind` で Err。有効タグは弾かれない (切り詰めペイロードでも
//!    `unknown kind` にはならない)。
//! 3. **ゼロ長文字列 / ベクトル**: 空文字列の ServerInfo と、全ベクトル持ち
//!    フレームの空ベクトルが往復し、count 0 が 1 バイトで載る。
//! 4. **最大長境界**: ちょうど [`MAX_FRAME_BYTES`] のフレームは通り、1 バイト
//!    超えは本体を読む前に `frame too large` で Err。宣言長 `MAX+1` も同様。
//! 5. **panic しない / エラー文言が空でない**: 全境界ケースを素で呼び、落ちない
//!    ことと、Err 文言が非空で分類語を含むことを確認する。
//!
//! 「panic しない」は catch_unwind ではなく素で呼んで落ちたらテストが落ちる
//! ことで検証する (既存 `dntl_edge_1444.rs` / `telemetry_dntl_fuzz_2769.rs` と
//! 同じ方針)。

use denno_telemetry::{kind, put_varint_u32, Frame, MAGIC, MAX_FRAME_BYTES, VERSION};

/// magic + version + kind の 6 バイトヘッダ。
fn header(k: u8) -> Vec<u8> {
    let mut v = Vec::with_capacity(6);
    v.extend_from_slice(&MAGIC);
    v.push(VERSION);
    v.push(k);
    v
}

/// 全ベクトル持ちフレームを空ベクトルで作る (kind と期待値の対応)。
fn empty_vector_frames() -> Vec<Frame> {
    vec![
        Frame::Prefill {
            session: 0,
            prompt_tokens: 0,
            ns: 0,
            tokens: Vec::new(),
        },
        Frame::OpSummary { ops: Vec::new() },
        Frame::KvUsage {
            busy: Vec::new(),
            t_lens: Vec::new(),
        },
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
        Frame::ExpertResidency {
            layer: 0,
            in_vram: Vec::new(),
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

/// 全 kind の有効範囲。1..=17 が定義済みタグ。
fn is_valid_kind(k: u8) -> bool {
    (kind::SERVER_INFO..=kind::EXPERT_SKIP).contains(&k)
}

// ---------- 1. 未対応バージョン ----------

/// version 0..=255 のうち 1 以外は全て拒否し、値と分類語を文言に含むこと。
#[test]
fn every_unsupported_version_is_rejected_with_value() {
    let mut checked = 0usize;
    for v in 0u16..=255 {
        let v = v as u8;
        if v == VERSION {
            continue;
        }
        let mut buf = header(kind::TOKEN);
        buf[4] = v;
        // 正しい Token のペイロードを後ろに付けても、バージョン判定が先。
        buf.extend_from_slice(&[1, 2, 3]);

        let err = Frame::decode(&buf).expect_err(&format!("version {v} が通った"));
        assert!(!err.is_empty(), "version {v}: エラー文言が空");
        assert!(
            err.contains("unsupported version"),
            "version {v}: 分類語が無い: {err}"
        );
        assert!(
            err.contains(&v.to_string()),
            "version {v}: 文言に値が無い: {err}"
        );

        // decode_prefix も同じ判定で、消費バイトを返さない。
        assert!(
            Frame::decode_prefix(&buf).is_err(),
            "version {v}: decode_prefix が通った"
        );
        checked += 1;
    }
    assert_eq!(checked, 255, "検査したバージョン数が違う");
}

/// 現行バージョンは通り、version 判定がペイロードより先であること。
#[test]
fn current_version_passes_and_is_checked_before_payload() {
    let f = Frame::Token {
        session: 1,
        token: 2,
        pos: 3,
    };
    let enc = f.encode();
    assert_eq!(enc[4], VERSION);
    assert_eq!(Frame::decode(&enc).expect("現行 version の復号"), f);

    // 現行 version + 壊れたペイロード → バージョンではなく切り詰めで Err。
    let mut bad = header(kind::TOKEN);
    bad.push(0x80); // varint 途中
    let err = Frame::decode(&bad).expect_err("壊れたペイロードが通った");
    assert!(
        !err.contains("version"),
        "version 以外の理由であるべき: {err}"
    );

    // 不正 version + 壊れたペイロード → バージョンで Err (本体を読まない)。
    let mut bad_ver = bad.clone();
    bad_ver[4] = 2;
    let err = Frame::decode(&bad_ver).expect_err("不正 version が通った");
    assert!(err.contains("unsupported version"), "{err}");
}

// ---------- 2. 未知フレームタグ ----------

/// kind 0 と 18..=255 は全て unknown kind で拒否し、値と分類語を含むこと。
#[test]
fn every_unknown_kind_is_rejected_with_value() {
    let mut checked = 0usize;
    for k in 0u16..=255 {
        let k = k as u8;
        if is_valid_kind(k) {
            continue;
        }
        let buf = header(k);
        let err = Frame::decode(&buf).expect_err(&format!("kind {k} が通った"));
        assert!(!err.is_empty(), "kind {k}: エラー文言が空");
        assert!(
            err.contains("unknown kind"),
            "kind {k}: 分類語が無い: {err}"
        );
        assert!(
            err.contains(&k.to_string()),
            "kind {k}: 文言に値が無い: {err}"
        );
        checked += 1;
    }
    assert_eq!(checked, 239, "未知 kind の検査数が違う (0,18..=255)");
}

/// 有効タグは切り詰めペイロードでも unknown kind にはならないこと。
#[test]
fn valid_kinds_are_not_reported_as_unknown() {
    for k in kind::SERVER_INFO..=kind::EXPERT_SKIP {
        // ヘッダだけ (ペイロード無し) → 切り詰め Err だが unknown kind ではない。
        let err = Frame::decode(&header(k)).expect_err(&format!("kind {k} が通った"));
        assert!(
            !err.contains("unknown kind"),
            "kind {k}: 有効タグが unknown 扱い: {err}"
        );
        assert!(!err.is_empty(), "kind {k}: エラー文言が空");
    }
}

// ---------- 3. ゼロ長文字列 / ベクトル ----------

/// 空文字列の ServerInfo が往復し、長さ 0 が 1 バイトで載ること。
#[test]
fn zero_length_strings_roundtrip() {
    let f = Frame::ServerInfo {
        model: String::new(),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    };
    let enc = f.encode();
    // magic 4 + version 1 + kind 1 + 3 個の長さ 0 (各 1B) + 3 個の u32 0 (各 1B)。
    assert_eq!(enc.len(), 6 + 3 + 3, "空文字列のバイト数が違う: {enc:?}");
    assert_eq!(&enc[6..9], &[0, 0, 0], "3 つの長さ 0 が連続していない");

    let dec = Frame::decode(&enc).expect("空文字列 ServerInfo の復号");
    assert_eq!(dec, f);
    assert_eq!(dec.encode(), enc, "再 encode が非正規");

    // 一部だけ空でも往復する。
    let f2 = Frame::ServerInfo {
        model: "m".into(),
        model_id: String::new(),
        quant: "q4".into(),
        slots: 1,
        context: 2,
        layers: 3,
    };
    assert_eq!(Frame::decode(&f2.encode()).expect("混在の復号"), f2);
}

/// 全ベクトル持ちフレームが空ベクトルで往復し、count 0 が 1 バイトで載ること。
#[test]
fn zero_length_vectors_roundtrip() {
    let frames = empty_vector_frames();
    // 9 種類 (Prefill / OpSummary / KvUsage / TopK / LayerRun / LayerAct /
    // ExpertResidency / RouterTopK / ExpertSkip) を網羅していること。
    let kinds: std::collections::BTreeSet<u8> = frames.iter().map(|f| f.kind()).collect();
    assert_eq!(kinds.len(), 9, "空ベクトル網羅が足りない: {kinds:?}");

    for f in frames {
        let enc = f.encode();
        let dec = Frame::decode(&enc)
            .unwrap_or_else(|e| panic!("kind {}: 空ベクトルの復号失敗: {e}", f.kind()));
        assert_eq!(dec, f, "kind {}: 空ベクトルの往復が違う", f.kind());
        assert_eq!(dec.encode(), enc, "kind {}: 再 encode が非正規", f.kind());

        // 空ベクトルのフレームはヘッダ + 固定フィールド + count 0 のみ。
        // count 0 は 1 バイト (0x00) で、複数バイトに膨らまない。
        assert!(enc.len() >= 7, "kind {}: 短すぎる", f.kind());
        assert_eq!(
            *enc.last().expect("空でない"),
            0x00,
            "kind {}: 末尾が count 0 でない",
            f.kind()
        );
    }
}

/// 空ベクトルと非空ベクトルが同じ kind で往復し、取り違えないこと。
#[test]
fn empty_and_nonempty_vectors_are_distinct() {
    let pairs = [
        (
            Frame::Prefill {
                session: 1,
                prompt_tokens: 1,
                ns: 1,
                tokens: Vec::new(),
            },
            Frame::Prefill {
                session: 1,
                prompt_tokens: 1,
                ns: 1,
                tokens: vec![7],
            },
        ),
        (
            Frame::LayerAct {
                layer: 1,
                idx: Vec::new(),
                val: Vec::new(),
            },
            Frame::LayerAct {
                layer: 1,
                idx: vec![2],
                val: vec![0x3c00],
            },
        ),
        (
            Frame::RouterTopK {
                layer: 1,
                experts: Vec::new(),
                weights: Vec::new(),
            },
            Frame::RouterTopK {
                layer: 1,
                experts: vec![3],
                weights: vec![0x3800],
            },
        ),
    ];
    for (empty, nonempty) in pairs {
        assert_eq!(empty.kind(), nonempty.kind());
        assert_ne!(
            empty.encode(),
            nonempty.encode(),
            "空と非空のバイト列が同じ"
        );
        assert_eq!(Frame::decode(&empty.encode()).expect("空の復号"), empty);
        assert_eq!(
            Frame::decode(&nonempty.encode()).expect("非空の復号"),
            nonempty
        );
    }
}

// ---------- 4. 最大長境界 ----------

/// ちょうど MAX_FRAME_BYTES のフレームは通り、1 バイト超えは Err。
///
/// ServerInfo の model 長で全長を調整する。ヘッダ (6B) + model 長 varint (4B) +
/// model 本体 + model_id 長 0 (1B) + quant 長 0 (1B) + slots/context/layers (各 1B)。
#[test]
fn max_frame_bytes_boundary_is_inclusive() {
    // 固定オーバーヘッド: 6 + 4 (model 長 varint) + 1 + 1 + 1 + 1 + 1 = 15。
    const OVERHEAD: usize = 15;
    let model_len = MAX_FRAME_BYTES - OVERHEAD;
    let model = "a".repeat(model_len);

    let at_limit = Frame::ServerInfo {
        model: model.clone(),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    };
    let enc = at_limit.encode();
    assert_eq!(enc.len(), MAX_FRAME_BYTES, "境界フレームの長さが違う");
    let dec = Frame::decode(&enc).expect("ちょうど MAX_FRAME_BYTES が通らない");
    assert_eq!(dec, at_limit);
    assert_eq!(dec.encode(), enc);

    // 1 バイト増やすと本体を読み切った後の長さ検査で Err。
    let over = Frame::ServerInfo {
        model: "a".repeat(model_len + 1),
        model_id: String::new(),
        quant: String::new(),
        slots: 0,
        context: 0,
        layers: 0,
    };
    let over_enc = over.encode();
    assert_eq!(over_enc.len(), MAX_FRAME_BYTES + 1);
    let err = Frame::decode(&over_enc).expect_err("MAX+1 バイトが通った");
    assert!(err.contains("frame too large"), "分類語が無い: {err}");
    assert!(
        err.contains(&(MAX_FRAME_BYTES + 1).to_string()),
        "長さが文言に無い: {err}"
    );
}

/// 宣言長が MAX_FRAME_BYTES+1 なら本体を読む前に Err (確保もしない)。
#[test]
fn declared_length_above_max_is_rejected_before_body() {
    let mut buf = header(kind::SERVER_INFO);
    put_varint_u32(&mut buf, (MAX_FRAME_BYTES + 1) as u32);
    // 本体は一切付けない。
    let err = Frame::decode(&buf).expect_err("過大な宣言長が通った");
    assert!(err.contains("frame too large"), "分類語が無い: {err}");
    assert!(err.contains("declared length"), "宣言長の文言が無い: {err}");
    assert!(
        !err.contains("truncated"),
        "本体読み取りに進んでいる: {err}"
    );
}

/// 宣言長ちょうど MAX_FRAME_BYTES でも本体が無ければ切り詰めで Err
/// (上限そのものは弾かない = 正常な大きいフレームを拒否しない)。
#[test]
fn declared_length_at_max_without_body_is_truncated() {
    let mut buf = header(kind::SERVER_INFO);
    put_varint_u32(&mut buf, MAX_FRAME_BYTES as u32);
    let err = Frame::decode(&buf).expect_err("本体無しが通った");
    assert!(err.contains("truncated"), "切り詰めでない: {err}");
    assert!(!err.contains("frame too large"), "上限で弾いている: {err}");
}

/// 要素数 count の境界: 残りバイト数ちょうどは通り、1 超えは Err。
#[test]
fn element_count_boundary_is_checked_against_remaining() {
    // Prefill: session, prompt_tokens, ns, count, tokens (各 1B varint)。
    let mut ok = header(kind::PREFILL);
    put_varint_u32(&mut ok, 0); // session
    put_varint_u32(&mut ok, 0); // prompt_tokens
    put_varint_u32(&mut ok, 0); // ns
    put_varint_u32(&mut ok, 3); // count
    ok.extend_from_slice(&[1, 2, 3]);
    let dec = Frame::decode(&ok).expect("count == remaining が通らない");
    assert_eq!(
        dec,
        Frame::Prefill {
            session: 0,
            prompt_tokens: 0,
            ns: 0,
            tokens: vec![1, 2, 3]
        }
    );

    // count 4 / 実データ 3 → 残りバイト数で先に弾く。
    let mut bad = header(kind::PREFILL);
    put_varint_u32(&mut bad, 0);
    put_varint_u32(&mut bad, 0);
    put_varint_u32(&mut bad, 0);
    put_varint_u32(&mut bad, 4);
    bad.extend_from_slice(&[1, 2, 3]);
    let err = Frame::decode(&bad).expect_err("過大 count が通った");
    assert!(err.contains("count"), "分類語が無い: {err}");
}

// ---------- 5. panic しない / エラー文言 ----------

/// 境界入力の全カテゴリで Err 文言が非空で、分類語を持つこと (素で呼ぶ)。
#[test]
fn boundary_errors_are_clean_and_descriptive() {
    // バージョン不一致
    let mut v = header(kind::TOKEN);
    v[4] = 7;
    // 未知タグ
    let u = header(200);
    // ゼロ長宣言だが本体不足
    let mut z = header(kind::SERVER_INFO);
    put_varint_u32(&mut z, 5);
    // 過大宣言長
    let mut big = header(kind::SERVER_INFO);
    put_varint_u32(&mut big, (MAX_FRAME_BYTES + 1) as u32);
    // magic 破損
    let mut m = Frame::Gap { lost: 1 }.encode();
    m[0] = b'X';
    // 切り詰めヘッダ
    let t = MAGIC.to_vec();

    let cases: [(&str, &[u8]); 6] = [
        ("version", &v),
        ("kind", &u),
        ("zero-len-body", &z),
        ("declared-len", &big),
        ("magic", &m),
        ("header", &t),
    ];
    for (label, buf) in cases {
        let err = Frame::decode(buf).expect_err(&format!("{label}: 予期しない成功"));
        assert!(!err.is_empty(), "{label}: エラー文言が空");
    }
}

/// 各カテゴリのエラー文言が空でなく、期待する分類語を含むこと。
#[test]
fn error_messages_are_nonempty_and_classified() {
    let mut v = header(kind::TOKEN);
    v[4] = 7;
    let e = Frame::decode(&v).expect_err("version");
    assert!(!e.is_empty() && e.contains("unsupported version"), "{e}");

    let e = Frame::decode(&header(200)).expect_err("kind");
    assert!(!e.is_empty() && e.contains("unknown kind"), "{e}");

    let mut big = header(kind::SERVER_INFO);
    put_varint_u32(&mut big, (MAX_FRAME_BYTES + 1) as u32);
    let e = Frame::decode(&big).expect_err("len");
    assert!(!e.is_empty() && e.contains("frame too large"), "{e}");

    let mut m = Frame::Gap { lost: 1 }.encode();
    m[0] = b'X';
    let e = Frame::decode(&m).expect_err("magic");
    assert!(!e.is_empty() && e.contains("magic"), "{e}");

    // 空 / 5 バイト未満は magic 判定で Err。
    for short in [&[][..], b"DNT", &MAGIC[..]] {
        let e = Frame::decode(short).expect_err("short");
        assert!(!e.is_empty() && e.contains("magic"), "{e}");
    }
}
