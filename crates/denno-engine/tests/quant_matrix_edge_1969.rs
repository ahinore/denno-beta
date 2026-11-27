//! task 1969: `denno_engine::quant_matrix` の 25 型レジストリと MXFP4 の
//! 17 バイトブロック不変条件を固定する公開 API テスト (CPU のみ)。
//!
//! `ALL_TYPES` は「GgmlType の全型」を 1 か所に集めた唯一の定義で、文書
//! (`docs/QUANT_SUPPORT_MATRIX.md`) と GPU 表の突き合わせの基準になる。
//! ここでは値の並びを写すのではなく、次を検査する:
//!
//! - `ALL_TYPES` の重複なし・名前が空でない・ブロック寸法が正
//! - `GgmlType::Mxfp4` の `block_mxfp4` がちょうど 17 バイト (e 1 + qs 16)
//! - `dequant_supported` が true の型は `dequant_block_into` で
//!   ゼロ / 決定的な模様ブロックを panic せず復元でき、有限 f32 しか出さない
//!   (`dequant_row_into` の 1 ブロック分とビット一致することも見る)
//!
//! 型を足した / 消したときに、表・公開 API・ブロック定義のどれかを直し忘れると
//! 落ちることが目的。GPU も外部モデルファイルも使わない。

use denno_engine::kquant::{dequant_block_into, dequant_row_into, dequant_supported, GgmlType};
use denno_engine::quant_matrix::ALL_TYPES;

/// 全ゼロブロックと、f16 スケールが必ず有限になる決定的な模様ブロック。
///
/// 各バイトを 6 bit に抑えると、どのオフセットから読んでも f16 の指数部が
/// 0x1f にならない (Inf / NaN を作らない)。ブロック内の全フィールドを一様に
/// 埋めるので、スケール配置が型ごとに違っても特別扱いが要らない。
fn pattern_block(len: usize) -> Vec<u8> {
    let mut s = 0x1969_1969u32;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(((s >> 16) as u8) & 0x3f);
    }
    out
}

#[test]
fn all_types_registry_is_unique_and_well_formed() {
    assert_eq!(ALL_TYPES.len(), 25, "GgmlType は 25 型");

    let mut seen: Vec<GgmlType> = Vec::with_capacity(ALL_TYPES.len());
    let mut names: Vec<&str> = Vec::with_capacity(ALL_TYPES.len());
    let mut ids: Vec<u32> = Vec::with_capacity(ALL_TYPES.len());
    for ty in ALL_TYPES {
        assert!(
            !seen.contains(ty),
            "{ty:?}: ALL_TYPES に重複がある (登録漏れではなく二重登録)"
        );
        seen.push(*ty);

        let name = ty.name();
        assert!(!name.is_empty(), "{ty:?}: name() が空");
        assert!(
            name.bytes().all(|b| b.is_ascii_graphic()),
            "{ty:?}: name() に空白 / 非 ASCII が混じる: {name:?}"
        );
        assert!(!names.contains(&name), "{ty:?}: name {name:?} が重複");
        names.push(name);

        assert!(!ids.contains(&ty.id()), "{ty:?}: id {} が重複", ty.id());
        ids.push(ty.id());

        assert_eq!(
            GgmlType::from_id(ty.id()),
            Some(*ty),
            "{ty:?}: id {} の往復が壊れている",
            ty.id()
        );

        let bs = ty.blck_size();
        let ts = ty.type_size();
        assert!(bs > 0, "{ty:?}: blck_size が 0");
        assert!(ts > 0, "{ty:?}: type_size が 0");
        // 1 要素あたり 1 bit 未満にはならない (ggml の圧縮型の下限)。
        assert!(
            ts * 8 >= bs,
            "{ty:?}: type_size {ts} が blck_size {bs} に対して小さすぎる"
        );
    }

    // `from_id` が返す型の集合と ALL_TYPES が完全に一致する (enum 追加の検出)。
    let from_ids: Vec<GgmlType> = (0u32..=64).filter_map(GgmlType::from_id).collect();
    assert_eq!(
        from_ids.len(),
        ALL_TYPES.len(),
        "from_id が返す型数が ALL_TYPES と違う"
    );
    for ty in &from_ids {
        assert!(
            ALL_TYPES.contains(ty),
            "{ty:?}: from_id にはあるが ALL_TYPES に無い"
        );
    }
}

#[test]
fn mxfp4_block_is_exactly_seventeen_bytes() {
    // ggml-common.h: block_mxfp4 = e(E8M0, 1 バイト) + qs[16] = 17、
    // QK_MXFP4 = 32 要素。P1587 でデコードを実装したときの契約。
    assert_eq!(GgmlType::Mxfp4.blck_size(), 32, "QK_MXFP4");
    assert_eq!(GgmlType::Mxfp4.type_size(), 17, "sizeof(block_mxfp4)");
    assert_eq!(
        GgmlType::Mxfp4.type_size(),
        1 + 16,
        "block_mxfp4 は e(1) + qs(16) の 17 バイト"
    );
    assert_eq!(GgmlType::Mxfp4.name(), "MXFP4");
    assert_eq!(GgmlType::Mxfp4.id(), 39);

    // 17 バイトという寸法は MXFP4 だけのもの (取り違えの検出)。
    for ty in ALL_TYPES.iter().filter(|t| **t != GgmlType::Mxfp4) {
        assert_ne!(
            (ty.blck_size(), ty.type_size()),
            (32, 17),
            "{ty:?}: MXFP4 と同じ (32, 17) のブロック寸法"
        );
    }

    // 1 ブロック = 17 バイトでちょうど 32 要素に開ける。
    let block = pattern_block(17);
    let mut out = vec![f32::NAN; 32];
    dequant_block_into(GgmlType::Mxfp4, &block, &mut out);
    assert!(
        out.iter().all(|v| v.is_finite()),
        "MXFP4 の 17 バイトブロックが非有限値を出した"
    );
    // 同じ 17 バイトブロックを 3 つ並べた行は 3 * 17 バイトを消費し、
    // 96 要素になる。各ブロックは単体デコードと一致する。
    let row = [block.clone(), block.clone(), block.clone()].concat();
    let mut row_out = vec![f32::NAN; 3 * 32];
    dequant_row_into(GgmlType::Mxfp4, &row, &mut row_out);
    assert!(row_out.iter().all(|v| v.is_finite()), "MXFP4 の行デコード");
    for i in 0..3 {
        assert_eq!(
            &row_out[i * 32..(i + 1) * 32],
            &out[..],
            "MXFP4: 行の {i} 番目ブロックが単体デコードと違う"
        );
    }

    // E8M0 の全 256 値は有限スケール (e=0xff も 2^127)。
    for e in 0u16..=255 {
        let mut block = vec![0u8; 17];
        block[0] = e as u8;
        let mut out = vec![f32::NAN; 32];
        dequant_block_into(GgmlType::Mxfp4, &block, &mut out);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "MXFP4: E8M0 = {e} のスケールが非有限値を出した"
        );
    }
}

#[test]
fn dequant_supported_matches_dequant_block_for_every_type() {
    // 全 25 型が `dequant_supported` の対象 (表と公開 API の主張が一致)。
    let supported: Vec<GgmlType> = ALL_TYPES
        .iter()
        .copied()
        .filter(|t| dequant_supported(*t))
        .collect();
    assert_eq!(
        supported.len(),
        ALL_TYPES.len(),
        "dequant_supported が false の型がある"
    );

    for ty in &supported {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        for block in [vec![0u8; ts], pattern_block(ts)] {
            let mut out = vec![f32::NAN; bs];
            dequant_block_into(*ty, &block, &mut out);
            assert_eq!(out.len(), bs, "{ty:?}: 出力長");
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{ty:?}: dequant_block_into が NaN / Inf を出した"
            );

            // `dequant_row_into` の 1 ブロック分とビット一致する
            // (公開 API が同じ `dequant_block` を通っていること)。
            let mut row = vec![f32::NAN; bs];
            dequant_row_into(*ty, &block, &mut row);
            assert_eq!(row.len(), bs, "{ty:?}: 行の出力長");
            for (i, (a, b)) in row.iter().zip(out.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{ty:?}[{i}]: dequant_row_into と dequant_block_into が不一致"
                );
            }
        }
    }
}
