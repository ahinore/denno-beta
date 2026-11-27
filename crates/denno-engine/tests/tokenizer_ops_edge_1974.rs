//! task 1974: tokenizer の特殊トークン・マルチバイト UTF-8・語彙外 ID の境界テスト。
//!
//! 公開 API (`encode` / `decode` / `piece_bytes` / `vocab_size`) だけで観測できる
//! 契約を固定する。対象は:
//! - 空文字列・空白/改行/タブの encode/decode 往復
//! - 3 バイト UTF-8 (日本語) と 4 バイト UTF-8 (絵文字) の完全往復
//! - 制御文字 (BEL/NUL/ESC) が空白として捨てられずに往復すること
//! - special 付き added token の preserve (encode で 1 トークンに一致) と
//!   skip (decode が特殊トークンを出力しない) の両モード
//! - encode が add_special_tokens=false 固定であること (post_processor の BOS を
//!   注入しない)
//! - 語彙外 / 範囲外 ID の decode が panic も Err もしないこと
//! - 同一入力の繰り返し呼び出しが決定的であること
//!
//! CPU-only・外部モデルファイル不要・ネットワーク不要。

use denno_engine::testutil::{dummy_tokenizer, qwen_style_tokenizer};
use denno_engine::tokenizer::DennoTokenizer;

/// 境界テスト用の語彙。
///
/// - `pre_tokenizer` は Whitespace (語は空白区切り、空白自体は捨てられる)
/// - `added_tokens` に special=true の `<|endoftext|>` / `<|pad|>` / `<|bos|>` を持つ
///   (special=true でもテキスト中の一致は行われ、decode では skip される)
/// - `post_processor` は TemplateProcessing で先頭に BOS を付ける設定。
///   `encode` は add_special_tokens=false 固定なので、この BOS は付かない
/// - 語彙には 3 バイト UTF-8 (日本語)、4 バイト UTF-8 (絵文字)、制御文字を
///   そのまま入れてある (完全往復を観測するため)
const EDGE_TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 6, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 7, "content": "<|pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 8, "content": "<|bos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": {"type": "TemplateProcessing",
    "single": [{"SpecialToken": {"id": "<|bos|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"SpecialToken": {"id": "<|bos|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {"<|bos|>": {"id": "<|bos|>", "ids": [8], "tokens": ["<|bos|>"]}}},
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {
    "a": 0, "b": 1, "ab": 2,
    "こんにちは": 3, "日本語": 4, "🙂": 5,
    "<|endoftext|>": 6, "<|pad|>": 7, "<|bos|>": 8,
    "\u0007": 9, "\u0000": 10, "\u001b": 11,
    "[UNK]": 12
  }, "unk_token": "[UNK]"}
}"#;

/// 語彙の [UNK] id
const UNK: u32 = 12;
/// `<|endoftext|>` の id (special=true の added token)
const EOT: u32 = 6;
/// `<|bos|>` の id (post_processor が指す special token)
const BOS: u32 = 8;

fn edge_tokenizer() -> DennoTokenizer {
    DennoTokenizer::from_json_str(EDGE_TOKENIZER_JSON, None).expect("境界テスト用語彙の構築に失敗")
}

// ------------------------------------------------------------ 空入力 / 空白

#[test]
fn empty_string_roundtrips_to_empty_string() {
    let tok = edge_tokenizer();
    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    assert_eq!(tok.decode(&[]).unwrap(), "");
    // encode の出力をそのまま decode に戻す往復でも空のまま
    assert_eq!(tok.decode(&tok.encode("").unwrap()).unwrap(), "");
}

#[test]
fn whitespace_only_input_is_dropped_but_stable() {
    let tok = edge_tokenizer();
    // Whitespace 前処理は空白/改行/タブ/CR を捨てる
    for s in [" ", "\t", "\n", "\r\n", " \t\n\r\n ", "\n\n\n"] {
        assert_eq!(
            tok.encode(s).unwrap(),
            Vec::<u32>::new(),
            "空白のみの入力 {s:?}"
        );
        assert_eq!(tok.decode(&[]).unwrap(), "");
    }
}

#[test]
fn words_separated_by_whitespace_roundtrip_as_space_joined() {
    let tok = edge_tokenizer();
    // 空白の種類 (space/tab/LF/CRLF) は encode で潰され、decode は単一空白で連結する
    for s in ["a b", "a\tb", "a\nb", "a\r\nb", "a \t\n b"] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(ids, vec![0, 1], "入力 {s:?}");
        assert_eq!(tok.decode(&ids).unwrap(), "a b", "入力 {s:?}");
    }
}

// ------------------------------------------------------------ マルチバイト UTF-8

#[test]
fn three_byte_utf8_japanese_roundtrips_exactly() {
    let tok = edge_tokenizer();
    // "こんにちは" = 5 文字 x 3 バイト = 15 バイト
    let ids = tok.encode("こんにちは").unwrap();
    assert_eq!(ids, vec![3]);
    assert_eq!(tok.decode(&ids).unwrap(), "こんにちは");
    let bytes = tok
        .piece_bytes(3)
        .expect("日本語トークンの piece_bytes が None");
    assert_eq!(bytes, "こんにちは".as_bytes());
    assert_eq!(bytes.len(), 15, "3 バイト UTF-8 のバイト長が想定外");

    // 空白区切りの複数語でも語単位で一致し、順序が保たれる
    let ids = tok.encode("日本語 こんにちは").unwrap();
    assert_eq!(ids, vec![4, 3]);
    assert_eq!(tok.decode(&ids).unwrap(), "日本語 こんにちは");
}

#[test]
fn four_byte_utf8_emoji_roundtrips_exactly() {
    let tok = edge_tokenizer();
    // "🙂" = U+1F642 = F0 9F 99 82 (4 バイト)
    let ids = tok.encode("🙂").unwrap();
    assert_eq!(ids, vec![5]);
    assert_eq!(tok.decode(&ids).unwrap(), "🙂");
    let bytes = tok
        .piece_bytes(5)
        .expect("絵文字トークンの piece_bytes が None");
    assert_eq!(bytes, vec![0xF0, 0x9F, 0x99, 0x82]);
    assert_eq!(bytes.len(), 4, "4 バイト UTF-8 のバイト長が想定外");

    // 同一絵文字の繰り返しは語ごとに 1 トークン
    let ids = tok.encode("🙂 🙂").unwrap();
    assert_eq!(ids, vec![5, 5]);
    assert_eq!(tok.decode(&ids).unwrap(), "🙂 🙂");
}

// ------------------------------------------------------------ 制御文字

#[test]
fn control_chars_are_not_treated_as_whitespace() {
    let tok = edge_tokenizer();
    // BEL(0x07) / NUL(0x00) / ESC(0x1B) は空白ではないので捨てられず 1 トークンになる
    for (s, id, byte) in [
        ("\u{7}", 9u32, 0x07u8),
        ("\u{0}", 10, 0x00),
        ("\u{1b}", 11, 0x1b),
    ] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(ids, vec![id], "制御文字 {byte:#04x} の encode");
        assert_eq!(
            tok.decode(&ids).unwrap(),
            s,
            "制御文字 {byte:#04x} の roundtrip"
        );
        assert_eq!(
            tok.piece_bytes(id)
                .expect("制御文字トークンの piece_bytes が None"),
            vec![byte],
            "制御文字 {byte:#04x} の piece_bytes"
        );
    }
}

#[test]
fn control_char_embedded_between_words_keeps_its_token() {
    let tok = edge_tokenizer();
    // "a\x07b" は空白で区切られていないため、added token でも語彙語でもない
    // 3 つの塊に分かれる: "a" / BEL / "b"
    let ids = tok.encode("a\u{7}b").unwrap();
    assert_eq!(ids, vec![0, 9, 1]);
    assert_eq!(tok.decode(&ids).unwrap(), "a \u{7} b");
}

// ------------------------------------------------------------ 特殊トークン: preserve

#[test]
fn special_added_token_is_matched_in_text_preserve_mode() {
    let tok = edge_tokenizer();
    // special=true の added token でもテキスト中の表記は 1 トークンに一致する
    assert_eq!(tok.encode("<|endoftext|>").unwrap(), vec![EOT]);
    // 語に埋め込まれていても added token 照合が前処理より先に走る
    assert_eq!(tok.encode("a<|endoftext|>b").unwrap(), vec![0, EOT, 1]);
    // トークン空間では内容が保持される (piece_bytes)
    assert_eq!(
        tok.piece_bytes(EOT)
            .expect("special token の piece_bytes が None"),
        "<|endoftext|>".as_bytes()
    );
    // 特殊トークンだけを encode した結果も決定的 (id 列が同じ)
    assert_eq!(
        tok.encode("<|endoftext|>").unwrap(),
        tok.encode("<|endoftext|>").unwrap()
    );
}

#[test]
fn unregistered_special_looking_text_degrades_to_unk() {
    let tok = edge_tokenizer();
    // added_tokens に無い表記は special 扱いされず語彙外 -> [UNK] の並びになる
    for s in ["<|unknown|>", "a<|unknown|>b"] {
        let ids = tok.encode(s).unwrap();
        assert!(!ids.is_empty(), "語彙外表記 {s:?} の encode が空");
        assert!(
            ids.contains(&UNK),
            "語彙外表記 {s:?} が [UNK] に縮退していない: {ids:?}"
        );
    }
    // 先頭語 "a" は既知なので保たれる (未知部分だけが [UNK])
    assert_eq!(
        tok.encode("a<|unknown|>b").unwrap().first().copied(),
        Some(0)
    );
}

// ------------------------------------------------------------ 特殊トークン: skip

#[test]
fn decode_skips_special_tokens_and_keeps_normal_tokens() {
    let tok = edge_tokenizer();
    // decode は skip_special_tokens=true 固定 -> 特殊トークンは文字列に出ない
    assert_eq!(tok.decode(&[EOT]).unwrap(), "");
    assert_eq!(tok.decode(&[BOS]).unwrap(), "");
    assert_eq!(tok.decode(&[0, EOT, 1]).unwrap(), "a b");
    // [UNK] は特殊トークンではないので skip されず内容が残る
    assert_eq!(tok.decode(&[UNK]).unwrap(), "[UNK]");
    // 特殊トークンだけの列は空文字列 (Err ではない)
    assert_eq!(tok.decode(&[EOT, BOS]).unwrap(), "");
}

#[test]
fn encode_does_not_inject_post_processor_special_tokens() {
    let tok = edge_tokenizer();
    // post_processor は BOS を先頭に付ける設定だが、encode は
    // add_special_tokens=false 固定なので付かない
    assert_eq!(tok.encode("a").unwrap(), vec![0]);
    assert_eq!(tok.encode("a b").unwrap(), vec![0, 1]);
    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    // 念のため: どの encode 結果にも BOS id は現れない
    for s in ["a", "a b", "こんにちは", "🙂", "<|endoftext|>"] {
        let ids = tok.encode(s).unwrap();
        assert!(
            !ids.contains(&BOS),
            "encode({s:?}) に BOS が注入された: {ids:?}"
        );
    }
}

// ------------------------------------------------------------ 語彙外 / 範囲外 ID

#[test]
fn decode_of_out_of_range_ids_is_empty_and_never_panics() {
    let tok = edge_tokenizer();
    // vocab_size は 13 (有効 ID 0..=12)。範囲外は空文字列へ縮退し Err にしない
    assert_eq!(tok.vocab_size(), 13);
    for id in [13u32, 40, 1_000, 9_999, u32::MAX] {
        assert_eq!(tok.decode(&[id]).unwrap(), "", "範囲外 ID {id}");
        assert_eq!(tok.piece_bytes(id), None, "範囲外 ID {id} の piece_bytes");
    }
    // 有効 ID と範囲外が混在しても有効部分だけが残る
    assert_eq!(tok.decode(&[0, 9_999, 1]).unwrap(), "a b");
    assert_eq!(tok.decode(&[u32::MAX, 0]).unwrap(), "a");
}

#[test]
fn decode_id_sweep_never_panics_on_any_tokenizer() {
    // 疎な語彙 (欠番 ID) や added token を含む語彙でも、decode / piece_bytes が
    // panic も Err もしないことを全 ID 走査で固定する
    for tok in [
        edge_tokenizer(),
        dummy_tokenizer().unwrap(),
        qwen_style_tokenizer().unwrap(),
    ] {
        for id in (0u32..=64).chain([1_000, 1_000_000, u32::MAX]) {
            let _ = tok.decode(&[id]).expect("decode が Err を返した");
            let _ = tok.piece_bytes(id);
        }
        // 長い列・空列・重複 ID の組み合わせも安全
        let _ = tok.decode(&[]).expect("空列の decode が Err");
        let _ = tok
            .decode(&[0, 0, 0, u32::MAX, 1])
            .expect("混在列の decode が Err");
    }
}

// ------------------------------------------------------------ 決定性

#[test]
fn encode_decode_are_deterministic_across_calls() {
    let tok = edge_tokenizer();
    let inputs = [
        "",
        "a b",
        " \t\n",
        "こんにちは",
        "日本語 こんにちは",
        "🙂",
        "a\u{7}b",
        "<|endoftext|>",
    ];
    for s in inputs {
        let first = tok.encode(s).unwrap();
        for _ in 0..4 {
            assert_eq!(tok.encode(s).unwrap(), first, "encode が非決定的: {s:?}");
        }
        let decoded = tok.decode(&first).unwrap();
        for _ in 0..4 {
            assert_eq!(
                tok.decode(&first).unwrap(),
                decoded,
                "decode が非決定的: {s:?}"
            );
        }
    }
}

#[test]
fn fresh_tokenizer_instances_agree_on_same_input() {
    // 同じ JSON から作った別インスタンスでも id 列・復元文字列が一致する
    let a = edge_tokenizer();
    let b = edge_tokenizer();
    for s in [
        "a b",
        "こんにちは",
        "🙂",
        "\u{1b}",
        "a<|endoftext|>b",
        "<|unknown|>",
    ] {
        let ids_a = a.encode(s).unwrap();
        assert_eq!(
            ids_a,
            b.encode(s).unwrap(),
            "インスタンス間で encode が不一致: {s:?}"
        );
        assert_eq!(
            a.decode(&ids_a).unwrap(),
            b.decode(&ids_a).unwrap(),
            "インスタンス間で decode が不一致: {s:?}"
        );
    }
}
