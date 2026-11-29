//! task 3057: `DennoTokenizer` の BPE / SPM(Unigram) 経路で、特殊トークンの
//! 分割・BOS/EOS 挿入規則・空文字列・空白のみ・CJK/emoji・反復決定性を監査し、
//! 観測した契約を固定する。
//!
//! 対象は公開 API (`from_json_str` / `encode` / `decode` / `piece_bytes` /
//! `vocab_size`) のみ。CPU のみ・外部ファイル無し・決定的。
//!
//! 監査で確認した挙動 (すべて本ファイルで固定する):
//!
//! BOS/EOS
//! - `encode` は `add_special_tokens=false` 固定。post_processor が
//!   TemplateProcessing で BOS/EOS を付ける設定でも 1 個も注入しない (BPE/SPM 共通)
//! - `decode` は `skip_special_tokens=true` 固定。BOS/EOS/added special は
//!   文字列から落ち、前後の本文は残る (列の途中にあっても落ちる)
//!
//! 特殊トークンの分割
//! - 重複しない特殊トークンは、連続・本文中でも 1 個 1 id に一致し、余分な id を
//!   生まない (BPE/SPM 共通)
//! - 語彙に短い接頭辞 (<|im 等) と長い特殊トークン (<|im_end|> 等) の両方が
//!   登録されている場合、**最長一致**が勝つ
//! - 接頭辞だけが登録されている場合、本文中の部分一致 (<|im_end 等) が
//!   特殊トークンとして切り取られ、残りが通常トークンになる (仕様上の危険)。
//!   BPE は残りが生バイト、SPM は残りが Metaspace の ▁ + unk になる
//! - SPM(Metaspace) は特殊トークンの直後のチャンクに ▁ を前置するため、
//!   「本文 + 特殊 + 本文」の decode は特殊トークンが消えた分だけ空白が
//!   1 個増える (decode は encode の厳密な逆写像ではない)
//!
//! 空文字列・空白のみ
//! - BPE (byte-level) は空文字列 → 空 id 列、空白のみ → バイト数ぶんの id で
//!   完全往復する (空白・タブ・改行・CR を保持)
//! - SPM (Metaspace) は空文字列 → 空 id 列。空白のみは ▁ トークン列になり、
//!   decode は末尾空白を落とすため完全往復しない (空白 n 個 → n-1 個の空白)。
//!   改行・タブは空白扱いされず unk になる
//!
//! CJK/emoji
//! - BPE は UTF-8 バイト列の恒等往復 (id 数 = バイト数、piece_bytes 連結 = 元)
//! - SPM は語彙にある範囲で完全往復し、先頭に ▁ が付く
//!
//! 決定性
//! - 同一インスタンスの反復呼び出し、別インスタンス、長い反復列のいずれでも
//!   encode の id 列と decode の文字列は毎回同一

use denno_engine::tokenizer::DennoTokenizer;

// ===== テスト用トークナイザの組み立て (本番実装に依存しない独立構成) =====

/// GPT-2 byte_encoder と同一規則で 1 バイトを 1 文字へエスケープする。
fn byte_level_escape(b: u8) -> char {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let b = b as u32;
    if is_bs(b) {
        return char::from_u32(b).unwrap();
    }
    let mut n = 0u32;
    for x in 0..256u32 {
        if !is_bs(x) {
            if x == b {
                return char::from_u32(256 + n).unwrap();
            }
            n += 1;
        }
    }
    unreachable!("byte {b} not assigned")
}

/// byte-level BPE (マージ無し = 1 バイト 1 トークン) + added special tokens。
/// `added` は (content, id)。id は 256 以降を渡す。
/// post_processor は BOS(<s>) を先頭・EOS(</s>) を末尾に付ける設定にしてある
/// (encode が注入しないことの検証用。BOS/EOS は added_tokens にも登録する)。
fn byte_level_bpe_json(added: &[(&str, u32)]) -> String {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(
            byte_level_escape(b).to_string(),
            serde_json::json!(b as u32),
        );
    }
    // BOS/EOS は id 3000/3001 (added token として語彙にも登録)
    let mut all: Vec<(&str, u32)> = vec![("<s>", 3000), ("</s>", 3001)];
    all.extend_from_slice(added);
    for (c, id) in &all {
        vocab.insert((*c).to_string(), serde_json::json!(id));
    }
    let added_json: Vec<serde_json::Value> = all
        .iter()
        .map(|(c, id)| {
            serde_json::json!({
                "id": id, "content": c, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false,
                "special": true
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
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}}
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [3000], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [3001], "tokens": ["</s>"]}
            }
        },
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

fn bpe_tokenizer(added: &[(&str, u32)]) -> DennoTokenizer {
    DennoTokenizer::from_json_str(&byte_level_bpe_json(added), None).unwrap()
}

// SPM (Unigram + Metaspace) の固定語彙 id
const SPM_UNK: u32 = 0;
const SPM_BOS: u32 = 1;
const SPM_EOS: u32 = 2;
const SPM_HELLO: u32 = 3;
const SPM_WORLD: u32 = 4;
const SPM_SPACE: u32 = 5; // "▁"
const SPM_NIHON: u32 = 6; // "日本"
const SPM_GO: u32 = 7; // "語"
const SPM_EMOJI: u32 = 8; // "😀"

/// SentencePiece 相当 (Unigram + Metaspace) の tokenizer.json。
/// `added` は (content, id) で id は 11 以降。BOS/EOS は added_tokens にも
/// 登録し (special=true)、TemplateProcessing が付ける設定にしてあるが、
/// encode は add_special_tokens=false なので注入されない。
fn spm_unigram_json(added: &[(&str, u32)]) -> String {
    let mut vocab: Vec<serde_json::Value> = vec![
        serde_json::json!(["<unk>", 0.0]),
        serde_json::json!(["<s>", 0.0]),
        serde_json::json!(["</s>", 0.0]),
        serde_json::json!(["▁Hello", -1.0]),
        serde_json::json!(["▁world", -1.2]),
        serde_json::json!(["▁", -2.0]),
        serde_json::json!(["日本", -1.5]),
        serde_json::json!(["語", -1.6]),
        serde_json::json!(["😀", -1.8]),
        serde_json::json!(["a", -2.5]),
        serde_json::json!(["b", -2.6]),
    ];
    let mut added_json: Vec<serde_json::Value> = vec![
        serde_json::json!({
            "id": SPM_BOS, "content": "<s>", "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }),
        serde_json::json!({
            "id": SPM_EOS, "content": "</s>", "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }),
    ];
    for (c, id) in added {
        vocab.push(serde_json::json!([c, 0.0]));
        added_json.push(serde_json::json!({
            "id": id, "content": c, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false,
            "special": true
        }));
    }
    serde_json::json!({
        "version": "1.0",
        "added_tokens": added_json,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Metaspace", "replacement": "▁",
            "prepend_scheme": "always", "split": true
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}}
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [SPM_BOS], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [SPM_EOS], "tokens": ["</s>"]}
            }
        },
        "decoder": {
            "type": "Metaspace", "replacement": "▁",
            "prepend_scheme": "always", "split": true
        },
        "model": {
            "type": "Unigram", "unk_id": SPM_UNK,
            "byte_fallback": false, "vocab": vocab
        }
    })
    .to_string()
}

fn spm_tokenizer(added: &[(&str, u32)]) -> DennoTokenizer {
    DennoTokenizer::from_json_str(&spm_unigram_json(added), None).unwrap()
}

// ===== 空文字列 =====

#[test]
fn empty_string_is_empty_on_both_paths() {
    for tok in [bpe_tokenizer(&[]), spm_tokenizer(&[])] {
        assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
        assert_eq!(tok.decode(&[]).unwrap(), "");
        // encode → decode の往復も空
        assert_eq!(tok.decode(&tok.encode("").unwrap()).unwrap(), "");
    }
}

// ===== 空白のみ =====

#[test]
fn bpe_whitespace_only_roundtrips_exactly() {
    let tok = bpe_tokenizer(&[]);
    for s in [" ", "  ", "\n", "\n\n", "\t", "\r\n", " \t\n\r\n "] {
        let ids = tok.encode(s).unwrap();
        // byte-level BPE: 空白もバイトごとに 1 id
        assert_eq!(ids.len(), s.len(), "id count for {s:?}");
        assert_eq!(tok.decode(&ids).unwrap(), s, "roundtrip for {s:?}");
    }
}

#[test]
fn spm_pure_whitespace_is_lossy_but_deterministic() {
    let tok = spm_tokenizer(&[]);
    // 半角スペース 1 個は ▁ 1 個になる (空にはならない)
    assert_eq!(tok.encode(" ").unwrap(), vec![SPM_SPACE]);
    // Metaspace の decoder は末尾/単独の ▁ を落とすので完全往復しない
    assert_eq!(tok.decode(&[SPM_SPACE]).unwrap(), "");
    assert_eq!(tok.decode(&tok.encode(" ").unwrap()).unwrap(), "");
    // 空白 2 個 → ▁ 2 個 → decode は 1 個の空白 (末尾だけ落ちる)
    assert_eq!(tok.encode("  ").unwrap(), vec![SPM_SPACE, SPM_SPACE]);
    assert_eq!(tok.decode(&tok.encode("  ").unwrap()).unwrap(), " ");
    // 改行・タブは Metaspace の空白扱いにならず unk になる (▁ + unk)
    for s in ["\n", "\t", "\r"] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(ids, vec![SPM_SPACE, SPM_UNK], "encode for {s:?}");
        assert_eq!(tok.decode(&ids).unwrap(), "<unk>", "decode for {s:?}");
    }
    // 反復しても同じ (lossy だが決定的)
    for s in ["", " ", "  ", "\n", " \n\t "] {
        let first = tok.encode(s).unwrap();
        assert_eq!(tok.encode(s).unwrap(), first, "non-deterministic: {s:?}");
    }
}

// ===== CJK / emoji =====

#[test]
fn bpe_cjk_and_emoji_roundtrip_is_byte_exact() {
    let tok = bpe_tokenizer(&[]);
    let samples = [
        "日本語",
        "😀",
        "😀😀",
        "日本語とemoji😀の混在",
        "👨\u{200d}👩\u{200d}👧\u{200d}👦", // ZWJ 絵文字
        "\u{0301}\u{0327}",                 // 結合文字
    ];
    for s in samples {
        let ids = tok.encode(s).unwrap();
        assert_eq!(ids.len(), s.len(), "id count for {s:?}");
        assert_eq!(tok.decode(&ids).unwrap(), s, "decode for {s:?}");
        let mut bytes = Vec::new();
        for &id in &ids {
            bytes.extend_from_slice(&tok.piece_bytes(id).unwrap());
        }
        assert_eq!(bytes, s.as_bytes(), "piece_bytes for {s:?}");
    }
}

#[test]
fn spm_cjk_and_emoji_roundtrip_with_leading_space_marker() {
    let tok = spm_tokenizer(&[]);
    // 語彙内の CJK は ▁ を前置して 3 id、decode は ▁ を落として元に戻る
    assert_eq!(
        tok.encode("日本語").unwrap(),
        vec![SPM_SPACE, SPM_NIHON, SPM_GO]
    );
    assert_eq!(
        tok.decode(&tok.encode("日本語").unwrap()).unwrap(),
        "日本語"
    );
    // emoji も同様 (4 バイト UTF-8 が 1 トークン)
    assert_eq!(tok.encode("😀").unwrap(), vec![SPM_SPACE, SPM_EMOJI]);
    assert_eq!(tok.decode(&tok.encode("😀").unwrap()).unwrap(), "😀");
    // 語彙にある piece の piece_bytes は UTF-8 そのまま (byte-level 変換しない)
    assert_eq!(
        tok.piece_bytes(SPM_NIHON).unwrap(),
        "日本".as_bytes().to_vec()
    );
    assert_eq!(
        tok.piece_bytes(SPM_EMOJI).unwrap(),
        vec![0xF0, 0x9F, 0x98, 0x80]
    );
    // スペース区切りの 2 語は 2 id で完全往復
    assert_eq!(
        tok.encode("Hello world").unwrap(),
        vec![SPM_HELLO, SPM_WORLD]
    );
    assert_eq!(
        tok.decode(&tok.encode("Hello world").unwrap()).unwrap(),
        "Hello world"
    );
}

// ===== BOS/EOS 挿入規則 =====

#[test]
fn encode_never_injects_bos_eos_on_either_path() {
    // どちらの tokenizer も post_processor が BOS/EOS を付ける設定
    let bpe = bpe_tokenizer(&[]);
    let spm = spm_tokenizer(&[]);
    for (tok, bos, eos) in [(&bpe, 3000u32, 3001u32), (&spm, SPM_BOS, SPM_EOS)] {
        for s in ["", "a", "Hello world", "日本語", "😀", " ", "a b"] {
            let ids = tok.encode(s).unwrap();
            assert!(
                !ids.contains(&bos),
                "encode({s:?}) に BOS が注入された: {ids:?}"
            );
            assert!(
                !ids.contains(&eos),
                "encode({s:?}) に EOS が注入された: {ids:?}"
            );
        }
        // 明示的に本文として書いた場合だけ BOS/EOS id が現れる
        assert_eq!(tok.encode("<s>").unwrap(), vec![bos]);
        assert_eq!(tok.encode("</s>").unwrap(), vec![eos]);
        assert_eq!(tok.encode("<s></s>").unwrap(), vec![bos, eos]);
        // 空文字列にも付かない
        assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    }
}

#[test]
fn decode_strips_bos_eos_and_added_specials() {
    let bpe = bpe_tokenizer(&[]);
    // BOS/EOS だけ → 空文字列
    assert_eq!(bpe.decode(&[3000]).unwrap(), "");
    assert_eq!(bpe.decode(&[3001]).unwrap(), "");
    assert_eq!(bpe.decode(&[3000, 3001]).unwrap(), "");
    // 本文は残り、BOS/EOS は列の途中でも落ちる
    assert_eq!(bpe.decode(&[3000, 97, 3001]).unwrap(), "a");
    assert_eq!(bpe.decode(&[3000, 97, 3001, 3000, 98]).unwrap(), "ab");

    let spm = spm_tokenizer(&[]);
    assert_eq!(spm.decode(&[SPM_BOS, SPM_EOS]).unwrap(), "");
    assert_eq!(spm.decode(&[SPM_BOS, SPM_HELLO, SPM_EOS]).unwrap(), "Hello");
    // unk は特殊トークンではないので残る
    assert_eq!(spm.decode(&[SPM_UNK]).unwrap(), "<unk>");
}

// ===== 特殊トークンの分割: 重複なし =====

#[test]
fn non_overlapping_specials_split_into_exactly_one_id_each() {
    const N: usize = 1000;
    // BPE: 連続する特殊トークンは 1 個 1 id、余分な id なし
    let bpe = bpe_tokenizer(&[("<|im_end|>", 256)]);
    let ids = bpe.encode(&"<|im_end|>".repeat(N)).unwrap();
    assert_eq!(ids.len(), N);
    assert!(ids.iter().all(|&i| i == 256));
    assert_eq!(bpe.decode(&ids).unwrap(), "");

    // BPE: 異なる特殊トークンの隣接も余分な id を生まない
    let bpe2 = bpe_tokenizer(&[("<|im_end|>", 256), ("<|im_start|>", 257)]);
    assert_eq!(
        bpe2.encode("<|im_start|><|im_end|>").unwrap(),
        vec![257, 256]
    );
    assert_eq!(bpe2.encode("a<|im_end|>b").unwrap(), vec![97, 256, 98]);
    assert_eq!(bpe2.decode(&[257, 256]).unwrap(), "");

    // SPM: 連続・隣接・本文中のいずれも 1 個 1 id
    let spm = spm_tokenizer(&[("<|im_end|>", 11), ("<|im_start|>", 12)]);
    let ids = spm.encode(&"<|im_end|>".repeat(N)).unwrap();
    assert_eq!(ids.len(), N);
    assert!(ids.iter().all(|&i| i == 11));
    assert_eq!(spm.decode(&ids).unwrap(), "");
    assert_eq!(spm.encode("<|im_start|><|im_end|>").unwrap(), vec![12, 11]);
    assert_eq!(
        spm.encode("Hello<|im_end|>world").unwrap(),
        vec![SPM_HELLO, 11, SPM_WORLD]
    );
}

#[test]
fn decode_is_not_the_inverse_when_a_special_sits_between_words() {
    // SPM: 特殊トークンの直後のチャンクに ▁ が付くので、特殊を消した位置に
    // 空白が 1 個残る (「Hello  world」の 2 個空白)。この非可逆性を固定する。
    let spm = spm_tokenizer(&[("<|im_end|>", 11)]);
    let ids = spm.encode("Hello <|im_end|> world").unwrap();
    assert_eq!(ids, vec![SPM_HELLO, SPM_SPACE, 11, SPM_WORLD]);
    assert_eq!(spm.decode(&ids).unwrap(), "Hello  world");

    // BPE は特殊トークンを単に落とすので空白は増えない
    let bpe = bpe_tokenizer(&[("<|im_end|>", 256)]);
    assert_eq!(
        bpe.decode(&bpe.encode("Hello <|im_end|> world").unwrap())
            .unwrap(),
        "Hello  world"
    );
    assert_eq!(
        bpe.decode(&bpe.encode("a<|im_end|>b").unwrap()).unwrap(),
        "ab"
    );
}

// ===== 特殊トークンの分割: 重複 (接頭辞) =====

#[test]
fn longest_special_token_wins_when_a_prefix_is_also_registered() {
    // BPE: <|im / <|im_end|> / <|im_end|>! を登録 → 最長一致
    let bpe = bpe_tokenizer(&[("<|im", 256), ("<|im_end|>", 257), ("<|im_end|>!", 258)]);
    assert_eq!(bpe.encode("<|im").unwrap(), vec![256]);
    assert_eq!(bpe.encode("<|im_end|>").unwrap(), vec![257]);
    assert_eq!(bpe.encode("<|im_end|>!").unwrap(), vec![258]);
    // 長い方に一致した残りは通常トークン (余分な特殊 id は出ない)
    assert_eq!(bpe.encode("<|im_end|>x").unwrap(), vec![257, 120]);
    assert_eq!(bpe.decode(&[257, 120]).unwrap(), "x");

    // SPM も同じ規則 (最長一致)。残りは ▁ + unk になる
    let spm = spm_tokenizer(&[("<|im", 11), ("<|im_end|>", 12), ("<|im_end|>!", 13)]);
    assert_eq!(spm.encode("<|im").unwrap(), vec![11]);
    assert_eq!(spm.encode("<|im_end|>").unwrap(), vec![12]);
    assert_eq!(spm.encode("<|im_end|>!").unwrap(), vec![13]);
    assert_eq!(
        spm.encode("<|im_end|>x").unwrap(),
        vec![12, SPM_SPACE, SPM_UNK]
    );
}

#[test]
fn registered_prefix_hijacks_longer_text() {
    // 危険側の契約: 短い接頭辞だけが特殊トークンとして登録されていると、
    // 本文中の部分一致がそこだけで切られ、残りは通常トークン化される。
    let bpe = bpe_tokenizer(&[("<|im", 256)]);
    let ids = bpe.encode("<|im_end").unwrap();
    // "<|im" が特殊 id、残り "_end" は生バイト
    assert_eq!(ids, vec![256, 95, 101, 110, 100]);
    assert_eq!(bpe.decode(&ids).unwrap(), "_end");

    // SPM も接頭辞で切れ、残りは ▁ + unk
    let spm = spm_tokenizer(&[("<|im", 11)]);
    let ids = spm.encode("<|im_end").unwrap();
    assert_eq!(ids, vec![11, SPM_SPACE, SPM_UNK]);
    assert_eq!(spm.decode(&ids).unwrap(), "<unk>");
}

#[test]
fn overlapping_special_prefixes_stay_deterministic() {
    // 接頭辞関係にある特殊トークンを並べると、最長一致で選ばれた id の間に
    // Metaspace の ▁ + unk が挟まることがある (上流 tokenizers の分割挙動)。
    // ここでは「id 列が毎回同一」「特殊 id が順序どおり現れる」「decode に
    // 特殊トークンの文字列が出ない」を固定し、余分 id の個数には依存しない。
    let spm = spm_tokenizer(&[("<|im|>", 11), ("<|im_end|>", 12)]);
    let text = "<|im|><|im_end|><|im|>";
    let first = spm.encode(text).unwrap();
    for _ in 0..4 {
        assert_eq!(spm.encode(text).unwrap(), first, "encode が非決定的");
    }
    // 特殊 id が 11, 12, 11 の順で部分列として現れる
    let specials: Vec<u32> = first
        .iter()
        .copied()
        .filter(|&i| i == 11 || i == 12)
        .collect();
    assert_eq!(specials, vec![11, 12, 11]);
    let decoded = spm.decode(&first).unwrap();
    assert!(
        !decoded.contains("<|im"),
        "decode に特殊文字列が残った: {decoded:?}"
    );
    // decode も反復で同一
    for _ in 0..4 {
        assert_eq!(spm.decode(&first).unwrap(), decoded, "decode が非決定的");
    }
}

// ===== 反復決定性 (BPE / SPM 共通) =====

#[test]
fn repeated_encode_decode_is_deterministic_across_instances() {
    let added_bpe: &[(&str, u32)] = &[("<|im_end|>", 256), ("<|im_start|>", 257)];
    let added_spm: &[(&str, u32)] = &[("<|im_end|>", 11), ("<|im_start|>", 12)];
    let pairs = [
        (bpe_tokenizer(added_bpe), bpe_tokenizer(added_bpe)),
        (spm_tokenizer(added_spm), spm_tokenizer(added_spm)),
    ];
    let inputs = [
        "",
        " ",
        "  ",
        "\n\t",
        "a",
        "Hello world",
        "日本語",
        "😀😀",
        "<|im_end|>",
        "<|im_start|>Hello<|im_end|>",
        "mixed 日本語 😀 <|im_end|> x",
    ];
    for (a, b) in &pairs {
        for s in inputs {
            let ids_a = a.encode(s).unwrap();
            // 同一インスタンスの反復
            for _ in 0..4 {
                assert_eq!(a.encode(s).unwrap(), ids_a, "encode が非決定的: {s:?}");
            }
            // 別インスタンスでも同一
            assert_eq!(b.encode(s).unwrap(), ids_a, "インスタンス間不一致: {s:?}");
            let dec = a.decode(&ids_a).unwrap();
            for _ in 0..4 {
                assert_eq!(a.decode(&ids_a).unwrap(), dec, "decode が非決定的: {s:?}");
            }
            assert_eq!(
                b.decode(&ids_a).unwrap(),
                dec,
                "インスタンス間不一致: {s:?}"
            );
            // decode(encode(s)) は反復しても同じ (可逆でなくても決定的)
            assert_eq!(a.decode(&a.encode(s).unwrap()).unwrap(), dec);
        }
    }
}
