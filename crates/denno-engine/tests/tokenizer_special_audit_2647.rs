//! Task P2647: `crates/denno-engine/src/tokenizer.rs` の長入力 (32K 文字)・
//! 特殊トークン連続・空文字列・ASCII/CJK/emoji 混在列を監査し、不変条件を固定する。
//!
//! 対象は公開 API (`DennoTokenizer::{from_json_str, encode, decode, piece_bytes,
//! vocab_size}`) のみ。ファイル I/O なし・CPU のみ・決定的。
//!
//! 監査で確認した挙動 (テストで固定する):
//! - 空文字列の encode は空 id 列、空 id 列の decode は空文字列 (複数の語彙構成で)
//! - byte-level (BPE・マージ無し = 1 バイト 1 トークン) では任意の UTF-8 文字列の
//!   encode→decode が恒等で、id 数 = UTF-8 バイト数、piece_bytes の連結 = 元バイト列
//! - 32K 文字 (ASCII / CJK / emoji 混在) でも同じ不変条件が成立し、決定論的
//! - added token (special=true) は連続・長入力中でも 1 個 1 トークンに照合され、
//!   decode は全て落とす (特殊トークンはデコード空間に出ない)
//! - added token (special=false) は decode に残る (長い連続でも)
//! - 32K 文字の連続特殊トークンでもパニックしない

use denno_engine::tokenizer::DennoTokenizer;

// ===== byte-level 語彙の組み立て (テスト側の独立実装) =====

/// GPT-2 byte_encoder と同一規則で 1 バイトを 1 文字へエスケープする。
/// 本番の `byte_level_unescape` とは逆方向を独立に構成する。
fn byte_level_escape(b: u8) -> char {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let b = b as u32;
    if is_bs(b) {
        return char::from_u32(b).unwrap();
    }
    // エスケープ対象外のバイトを 256 から順に割り当てる (GPT-2 と同一の順序)
    let mut n = 0u32;
    for x in 0..256u32 {
        if !is_bs(x) {
            if x == b {
                return char::from_u32(256 + n).unwrap();
            }
            n += 1;
        }
    }
    unreachable!("byte {b} not assigned");
}

/// 全 256 バイトを 1 文字ずつ持つ byte-level BPE 語彙 (マージ無し = 1 バイト 1 トークン)
/// の tokenizer.json を組み立てる。`added` は (content, id, special) の追加トークン。
fn byte_level_bpe_json(added: &[(&str, u32, bool)]) -> String {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(
            byte_level_escape(b).to_string(),
            serde_json::json!(b as u32),
        );
    }
    // 追加トークンは実 tokenizer.json と同様にモデル語彙へも登録する
    // (id は 256 以降。語彙に無い id の added token は照合されない)。
    for (content, id, _special) in added {
        vocab.insert((*content).to_string(), serde_json::json!(id));
    }
    let added_json: Vec<serde_json::Value> = added
        .iter()
        .map(|(content, id, special)| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false,
                "special": special
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "added_tokens": added_json,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true
        },
        "model": {
            "type": "BPE", "dropout": null,
            "unk_token": "[UNK]",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string()
}

/// 全 256 バイトを 1 文字ずつ持つ byte-level BPE トークナイザ。
fn byte_level_tokenizer(added: &[(&str, u32, bool)]) -> DennoTokenizer {
    DennoTokenizer::from_json_str(&byte_level_bpe_json(added), None).unwrap()
}

/// Whitespace + WordLevel の素朴なトークナイザ (単語完全一致)。
fn wordlevel_tokenizer() -> DennoTokenizer {
    let json = r#"{
      "version": "1.0",
      "added_tokens": [],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {"type": "WordLevel", "vocab": {"t0": 0, "t1": 1, "[UNK]": 2}, "unk_token": "[UNK]"}
    }"#;
    DennoTokenizer::from_json_str(json, None).unwrap()
}

// ===== 空文字列 =====

#[test]
fn empty_string_encodes_to_no_ids_and_decodes_to_empty() {
    for tok in [byte_level_tokenizer(&[]), wordlevel_tokenizer()] {
        assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
        assert_eq!(tok.decode(&[]).unwrap(), "");
    }
}

#[test]
fn empty_string_with_special_added_tokens_is_still_empty() {
    let tok = byte_level_tokenizer(&[("<|im_end|>", 300, true)]);
    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    assert_eq!(tok.decode(&[]).unwrap(), "");
    // 特殊トークンだけの列は decode で空になる (special=true は落とす)
    assert_eq!(tok.decode(&[300, 300, 300]).unwrap(), "");
}

// ===== byte-level の恒等性 (短い混在列) =====

#[test]
fn mixed_ascii_cjk_emoji_roundtrip_is_exact() {
    let tok = byte_level_tokenizer(&[]);
    let samples = [
        "abc",
        "日本語のテキスト",
        "😀🎉🚀",
        "mixed 日本語 😀 ASCII 123",
        "e\u{0301}\u{0327}",                // 結合文字
        "👨\u{200d}👩\u{200d}👧\u{200d}👦", // ZWJ 絵文字
        "\u{0}\u{1}\t\n\r",                 // 制御文字
        "\u{FFFD}",                         // 置換文字そのもの
        "ｭ",                                // 0xAD を含む (byte-level の飛び番)
    ];
    for s in samples {
        let ids = tok.encode(s).unwrap();
        // マージ無し byte-level: id 数 = UTF-8 バイト数
        assert_eq!(ids.len(), s.len(), "id count for {s:?}");
        assert_eq!(tok.decode(&ids).unwrap(), s, "decode of {s:?}");
        // piece_bytes の連結 = 元の UTF-8 バイト列
        let mut bytes = Vec::new();
        for &id in &ids {
            bytes.extend_from_slice(&tok.piece_bytes(id).unwrap());
        }
        assert_eq!(bytes, s.as_bytes(), "piece_bytes for {s:?}");
    }
}

// ===== 32K 文字の長入力 =====

/// ASCII / CJK / emoji を混ぜた約 32K 文字の文字列を作る (決定的)。
fn long_mixed_text() -> String {
    let unit = "Hello 世界 0123 😀 かなカナ 한글 \u{0301} ";
    let mut s = String::new();
    while s.chars().count() < 32 * 1024 {
        s.push_str(unit);
    }
    s
}

#[test]
fn long_32k_mixed_roundtrip_is_exact_and_deterministic() {
    let tok = byte_level_tokenizer(&[]);
    let text = long_mixed_text();
    assert!(
        text.chars().count() >= 32 * 1024,
        "text must reach 32K chars"
    );

    let ids = tok.encode(&text).unwrap();
    // 1 バイト 1 トークン (マージ無し byte-level)
    assert_eq!(
        ids.len(),
        text.len(),
        "id count must equal UTF-8 byte length"
    );
    assert_eq!(tok.decode(&ids).unwrap(), text, "32K decode must be exact");
    // 決定論: 2 回の encode が同一
    assert_eq!(
        tok.encode(&text).unwrap(),
        ids,
        "encode must be deterministic"
    );
    // piece_bytes 連結 = 元バイト列
    let mut bytes = Vec::with_capacity(text.len());
    for &id in &ids {
        bytes.extend_from_slice(&tok.piece_bytes(id).unwrap());
    }
    assert_eq!(bytes, text.as_bytes(), "32K piece_bytes must rebuild input");
}

#[test]
fn long_32k_ascii_wordlevel_roundtrip_is_exact() {
    let tok = wordlevel_tokenizer();
    // 32K 文字ぶんの "t0 t1" を繰り返す (語彙内の単語のみ)
    let mut text = String::new();
    while text.len() < 32 * 1024 {
        text.push_str("t0 t1 ");
    }
    let ids = tok.encode(&text).unwrap();
    assert_eq!(ids.len(), text.split_whitespace().count());
    assert!(ids.iter().all(|&i| i == 0 || i == 1));
    assert_eq!(
        tok.decode(&ids).unwrap(),
        "t0 t1 ".repeat(ids.len() / 2).trim_end()
    );
}

// ===== 特殊トークンの連続 =====

#[test]
fn repeated_special_tokens_map_to_one_id_each_and_vanish_from_decode() {
    let tok = byte_level_tokenizer(&[("<|im_end|>", 300, true)]);
    const N: usize = 1000;
    let text = "<|im_end|>".repeat(N);
    let ids = tok.encode(&text).unwrap();
    assert_eq!(ids.len(), N, "each special token must be exactly one id");
    assert!(ids.iter().all(|&i| i == 300));
    // decode は special=true を全て落とす
    assert_eq!(tok.decode(&ids).unwrap(), "");
}

#[test]
fn special_tokens_mixed_with_text_drop_only_the_markers() {
    let tok = byte_level_tokenizer(&[("<|im_end|>", 300, true)]);
    const N: usize = 500;
    let text = "A<|im_end|>B".repeat(N);
    let ids = tok.encode(&text).unwrap();
    // A(1) + special(1) + B(1) が N 回
    assert_eq!(ids.len(), 3 * N);
    let a = tok.encode("A").unwrap()[0];
    let b = tok.encode("B").unwrap()[0];
    for i in 0..N {
        assert_eq!(ids[3 * i], a);
        assert_eq!(ids[3 * i + 1], 300);
        assert_eq!(ids[3 * i + 2], b);
    }
    assert_eq!(tok.decode(&ids).unwrap(), "AB".repeat(N));
}

#[test]
fn long_32k_run_of_special_tokens_does_not_panic() {
    let tok = byte_level_tokenizer(&[("<|im_end|>", 300, true)]);
    let mut text = String::new();
    while text.len() < 32 * 1024 {
        text.push_str("<|im_end|>");
    }
    let expected = text.matches("<|im_end|>").count();
    let ids = tok.encode(&text).unwrap();
    assert_eq!(ids.len(), expected);
    assert!(ids.iter().all(|&i| i == 300));
    assert_eq!(tok.decode(&ids).unwrap(), "");
}

#[test]
fn non_special_added_token_survives_decode_in_long_run() {
    let tok = byte_level_tokenizer(&[("<|endoftext|>", 301, false)]);
    const N: usize = 800;
    let text = "<|endoftext|>".repeat(N);
    let ids = tok.encode(&text).unwrap();
    assert_eq!(ids.len(), N);
    assert!(ids.iter().all(|&i| i == 301));
    // special=false は本文として残る
    assert_eq!(tok.decode(&ids).unwrap(), text);
}

// ===== 語彙サイズと未知 id の扱い (安全側の不変条件) =====

#[test]
fn vocab_size_counts_byte_tokens_plus_added_tokens() {
    let bare = byte_level_tokenizer(&[]);
    assert_eq!(bare.vocab_size(), 256, "byte-level 語彙は 256 (全バイト)");
    let with_added =
        byte_level_tokenizer(&[("<|im_end|>", 256, true), ("<|im_start|>", 257, true)]);
    assert_eq!(with_added.vocab_size(), 258, "added token も語彙数に数える");
}

#[test]
fn out_of_range_id_is_silently_dropped_by_decode_and_none_by_piece_bytes() {
    // 語彙外 id は panic も Err も出さず decode で空、piece_bytes は None。
    // (サーバ層が KV 不整合等で語彙外 id を渡しても落ちないことの担保)
    let tok = byte_level_tokenizer(&[("<|im_end|>", 256, true)]);
    assert_eq!(tok.decode(&[9999]).unwrap(), "");
    assert_eq!(tok.decode(&[0, 9999, 1]).unwrap(), "\u{0}\u{1}");
    assert_eq!(tok.piece_bytes(9999), None);
    // 特殊トークンの content バイト列は取れる (toolmask / 拘束デコード用)
    assert_eq!(tok.piece_bytes(256), Some(b"<|im_end|>".to_vec()));
}
