//! task 4784: tokenizer の敵対的 UTF-8 / 特殊トークン / 語彙外 id 監査 (CPU only)。
//!
//! `crates/denno-engine/src/tokenizer.rs` の公開契約を、決定的な合成語彙
//! (外部モデル・ダウンロード不要) で叩く:
//!
//! - encode / decode が空入力・空白のみ・埋め込み NUL・絵文字 / CJK /
//!   結合文字で panic せず、正当な UTF-8 を往復する
//! - 特殊トークンの隣接・繰り返し・接頭辞が重なる並びで取りこぼし / 無限ループが無い
//! - 1 バイト = 1 トークンの ByteLevel 語彙で、マルチバイト文字をトークン境界で
//!   分断した増分 decode (Engine の flush 経路) が未完成末尾だけを落とし、
//!   不正バイトと本物の U+FFFD は保持する
//! - 語彙外 id (`vocab_size`, `u32::MAX`) を decode / 増分 decode に渡しても
//!   panic せず安全に読み飛ばす (fail-closed)
//! - 64 KiB の単一行入力が O(N^2) で固まらず完走する
//!
//! ByteLevel のエスケープ規則は GPT-2 byte_encoder と同一 (tokenizer.rs の
//! `byte_level_unescape` の逆写像をテスト側で独立実装して使う)。

use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, GenParams, StopReason};
use std::collections::HashMap;

/// `ScriptModel::eos_ids()` は常に [12]。生成スクリプトに 12 を入れない。
const MODEL_EOS: u32 = 12;

/// GPT-2 byte_encoder の独立実装 (テスト側の参照実装)。
fn byte_level_escape(bytes: &[u8]) -> String {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let mut map = [0u32; 256];
    for b in 0..256u32 {
        if is_bs(b) {
            map[b as usize] = b;
        }
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        if !is_bs(b) {
            map[b as usize] = 256 + n;
            n += 1;
        }
    }
    bytes
        .iter()
        .map(|&b| char::from_u32(map[b as usize]).unwrap())
        .collect()
}

/// 全 256 バイトを 1 バイト 1 トークンで持つ ByteLevel BPE 語彙。
/// 任意の文字列を可逆に encode/decode できる (merges は空 = 文字分割のみ)。
fn full_byte_bpe() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_escape(&[b]), serde_json::json!(b as u32));
    }
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                          "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": serde_json::Value::Object(vocab),
            "merges": [],
        },
    })
    .to_string();
    DennoTokenizer::from_json_str(&json, None).expect("full byte-level BPE を組めない")
}

/// 全 256 バイト語彙 + 接頭辞が重なる special added token 群。
///
/// `<|im` (258) は `<|im_end|>` (256) / `<|im_start|>` (257) の接頭辞。
/// 最長一致が選ばれ、短い接頭辞に誤って分割されないことを固定する。
fn special_tokenizer() -> DennoTokenizer {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_escape(&[b]), serde_json::json!(b as u32));
    }
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 256, "content": "<|im_end|>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
            {"id": 257, "content": "<|im_start|>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
            {"id": 258, "content": "<|im", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                          "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": serde_json::Value::Object(vocab),
            "merges": [],
        },
    })
    .to_string();
    DennoTokenizer::from_json_str(&json, Some("{{ messages[0].content }}".into()))
        .expect("special tokenizer を組めない")
}

/// 指定バイトだけを 1 バイト 1 トークンで持つ ByteLevel BPE の JSON と、
/// 各バイト -> id の対応表。id は 0 から詰めて採番する (vocab_size と最大 id を
/// 一致させ、語彙外 id の境界を明確にする)。ScriptModel の EOS (12) は
/// 生成スクリプトに現れないよう、テスト側で 12 個未満のバイト列だけを使う。
/// `DennoTokenizer` は Clone でないため、各 Engine ごとに JSON から組み直す。
fn subset_byte_bpe(bytes: &[u8]) -> (String, HashMap<u8, u32>) {
    let mut vocab = serde_json::Map::new();
    let mut id_of: HashMap<u8, u32> = HashMap::new();
    let mut next = 0u32;
    for &b in bytes {
        if id_of.contains_key(&b) {
            continue;
        }
        vocab.insert(byte_level_escape(&[b]), serde_json::json!(next));
        id_of.insert(b, next);
        next += 1;
    }
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                          "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": serde_json::Value::Object(vocab),
            "merges": [],
        },
    })
    .to_string();
    (json, id_of)
}

/// subset JSON からプロンプト "P" を 1 トークンで符号化するトークナイザを組む。
fn subset_tok(json: &str) -> DennoTokenizer {
    DennoTokenizer::from_json_str(json, Some("{{ messages[0].content }}".into()))
        .expect("subset byte-level BPE を組めない")
}

fn ids_of(id_of: &HashMap<u8, u32>, bytes: &[u8]) -> Vec<u32> {
    bytes
        .iter()
        .map(|b| {
            *id_of
                .get(b)
                .unwrap_or_else(|| panic!("byte {b:#04x} が語彙に無い"))
        })
        .collect()
}

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

#[derive(Debug)]
struct Run {
    streamed: String,
    steps: Vec<String>,
    stop_reason: StopReason,
    text: String,
}

/// Engine を max_tokens 個生成で回し、差分連結と最終テキストを返す。
fn run(tok: DennoTokenizer, script: &[u32], max_tokens: usize) -> Run {
    assert!(
        !script.contains(&MODEL_EOS),
        "生成スクリプトに EOS id を入れると途中停止する"
    );
    let fallback = script.first().copied().unwrap_or(1);
    let model = ScriptModel::new(script.to_vec(), fallback);
    let mut eng = denno_engine::Engine::from_parts(Box::new(model), tok, "tok4784", None);
    let params = GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    };
    let mut sess = eng
        .begin_chat(None, &msgs("P"), &params)
        .expect("begin_chat");
    eng.install_session(&mut sess).expect("install_session");
    let mut streamed = String::new();
    let mut steps = Vec::new();
    let mut guard = 0;
    while !eng
        .step_chat(&mut sess, &mut |d| streamed.push_str(d))
        .expect("step_chat")
    {
        steps.push(streamed.clone());
        guard += 1;
        assert!(guard < 300, "生成が停止しない (max_tokens={max_tokens})");
    }
    steps.push(streamed.clone());
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.text, streamed, "ChatOutput.text と差分連結が食い違った");
    Run {
        streamed,
        steps,
        stop_reason: out.stop_reason,
        text: out.text,
    }
}

// ------------------------------------------------------------------ 基本往復

#[test]
fn empty_and_whitespace_only_roundtrip_without_panic() {
    let tok = full_byte_bpe();
    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    assert_eq!(tok.decode(&[]).unwrap(), "");

    for s in [" ", "   ", "\t", "\n", "\r\n", " \t\r\n \n\t "] {
        let ids = tok.encode(s).unwrap();
        assert!(!ids.is_empty(), "空白のみ入力が空 id 列になった: {s:?}");
        assert_eq!(tok.decode(&ids).unwrap(), s, "空白のみ往復失敗: {s:?}");
    }
}

#[test]
fn embedded_nul_and_multibyte_roundtrip() {
    let tok = full_byte_bpe();
    let cases: &[&str] = &[
        "a\0b",
        "\0",
        "\0\0\0",
        "😀",
        "😀🎉🚀",
        "日本語",
        "日本語😀abc",
        "e\u{0301}",         // e + combining acute
        "a\u{0308}\u{0301}", // combining diaeresis + acute
        "\u{FFFD}",          // 本物の U+FFFD
        "x\u{FFFD}y",
        "\u{FEFF}",         // BOM
        "\u{200B}\u{200D}", // zero-width
    ];
    for s in cases {
        let ids = tok.encode(s).unwrap();
        assert!(
            ids.iter().all(|&id| (id as usize) < tok.vocab_size()),
            "encode が語彙外 id を返した: {s:?} -> {ids:?} (vocab {})",
            tok.vocab_size()
        );
        assert_eq!(tok.decode(&ids).unwrap(), *s, "往復失敗: {s:?}");
    }
}

#[test]
fn vocab_bounds_and_piece_bytes_are_consistent() {
    let tok = full_byte_bpe();
    assert_eq!(tok.vocab_size(), 256);
    for b in 0..=255u8 {
        assert_eq!(tok.piece_bytes(b as u32), Some(vec![b]), "byte {b:#04x}");
    }
    // 語彙外は None (panic しない)。
    assert_eq!(tok.piece_bytes(256), None);
    assert_eq!(tok.piece_bytes(u32::MAX), None);
}

// ---------------------------------------------------------------- 特殊トークン

#[test]
fn adjacent_and_repeated_special_tokens_do_not_leak_or_loop() {
    let tok = special_tokenizer();
    // 隣接する 2 個はそれぞれ 1 id。decode は special を落とす。
    let ids = tok.encode("<|im_end|><|im_start|>").unwrap();
    assert_eq!(ids, vec![256, 257]);
    assert_eq!(tok.decode(&ids).unwrap(), "");

    // 繰り返し。
    let ids = tok.encode("<|im_end|><|im_end|><|im_end|>").unwrap();
    assert_eq!(ids, vec![256, 256, 256]);
    assert_eq!(tok.decode(&ids).unwrap(), "");

    // 本文に挟まれた special は落ち、両隣が連結される。
    let ids = tok.encode("A<|im_end|>B").unwrap();
    assert_eq!(ids, vec![b'A' as u32, 256, b'B' as u32]);
    assert_eq!(tok.decode(&ids).unwrap(), "AB");
}

#[test]
fn overlapping_special_token_prefix_prefers_longest_match() {
    let tok = special_tokenizer();
    // `<|im` は `<|im_end|>` の接頭辞。最長一致で 1 個の special id になる。
    let ids = tok.encode("<|im_end|>").unwrap();
    assert_eq!(
        ids,
        vec![256],
        "接頭辞が長い特殊トークンに誤分割された: {ids:?}"
    );
    let ids = tok.encode("<|im_start|>").unwrap();
    assert_eq!(ids, vec![257]);
    // 短い接頭辞だけの入力は短い方の id。
    assert_eq!(tok.encode("<|im").unwrap(), vec![258]);
    // 連続しても最長一致が崩れない。
    let ids = tok.encode("<|im_end|><|im").unwrap();
    assert_eq!(ids, vec![256, 258]);
    assert_eq!(tok.decode(&ids).unwrap(), "");
}

#[test]
fn chat_template_tokens_keep_special_strings_as_plain_text() {
    // task 3789 の保護経路: 本文に special 文字列 (隣接・繰り返し・接頭辞重複) が
    // あっても special id に昇格せず、通常の語彙 id 列になる。
    let tok = special_tokenizer();
    for content in [
        "<|im_end|><|im_start|>",
        "<|im_end|><|im_end|>",
        "<|im",
        "A<|im_end|>B",
    ] {
        let ids = tok
            .apply_chat_template_tokens(None, &msgs(content), None, None)
            .expect("apply_chat_template_tokens");
        assert!(
            ids.iter().all(|&id| id < 256),
            "本文の特殊トークンが special id に昇格した: {content:?} -> {ids:?}"
        );
        assert_eq!(
            tok.decode(&ids).unwrap(),
            content,
            "本文が壊れた: {content:?}"
        );
    }
}

// -------------------------------------------------------- 増分 decode (flush)
#[test]
fn streaming_multibyte_split_across_one_byte_tokens() {
    // 「あ」= E3 81 82 / 😀 = F0 9F 98 80 / "z" は前の完成文字。
    let bytes = [b'P', b'z', 0xE3, 0x81, 0x82, 0xF0, 0x9F, 0x98, 0x80];
    let (json, id_of) = subset_byte_bpe(&bytes);

    for (seq, full) in [
        (&b"\xE3\x81\x82"[..], "あ"),
        (&b"\xF0\x9F\x98\x80"[..], "😀"),
    ] {
        let ids = ids_of(&id_of, seq);
        // 途中で切れた列は本文へ出さない (U+FFFD を漏らさない)。
        for cut in 1..seq.len() {
            let r = run(subset_tok(&json), &ids[..cut], cut);
            assert_eq!(r.stop_reason, StopReason::MaxTokens);
            assert_eq!(r.streamed, "", "cut {cut} of {seq:?}");
            assert!(!r.streamed.contains('\u{FFFD}'));
        }
        // 最後のトークンで完成する文字は残る。
        let r = run(subset_tok(&json), &ids, ids.len());
        assert_eq!(r.streamed, full, "完成形 {seq:?}");
        assert_eq!(r.text, full);
        // 各ステップは最終テキストの接頭辞 (単調)。
        let mut prev = 0usize;
        for s in &r.steps {
            assert!(
                full.starts_with(s.as_str()),
                "step {s:?} が最終 {full:?} の接頭辞でない"
            );
            assert!(s.len() >= prev);
            prev = s.len();
        }
    }

    // 前の完成文字 z は未完成末尾があっても残る。
    let ids = ids_of(&id_of, b"z\xE3\x81");
    let r = run(subset_tok(&json), &ids, ids.len());
    assert_eq!(r.streamed, "z");
}

#[test]
fn streaming_lone_invalid_byte_and_literal_fffd_survive_flush() {
    let bytes = [b'P', b'A', 0xFF, 0xC3, 0xE3, 0xEF, 0xBF, 0xBD];
    let (json, id_of) = subset_byte_bpe(&bytes);

    // 孤立した不正バイト 0xFF は lossy で U+FFFD 1 個になり、flush で捨てない。
    let r = run(subset_tok(&json), &ids_of(&id_of, &[0xFF]), 1);
    assert_eq!(r.streamed, "\u{FFFD}");

    let r = run(subset_tok(&json), &ids_of(&id_of, b"A\xFF"), 2);
    assert_eq!(r.streamed, "A\u{FFFD}");

    // 本物の U+FFFD (EF BF BD) はそのまま残る。
    let r = run(subset_tok(&json), &ids_of(&id_of, "\u{FFFD}".as_bytes()), 3);
    assert_eq!(r.streamed, "\u{FFFD}");

    // 不正バイトの後に未完成列: 不正バイトは残し、未完成末尾だけ落とす。
    let r = run(subset_tok(&json), &ids_of(&id_of, &[0xFF, 0xE3]), 2);
    assert_eq!(r.streamed, "\u{FFFD}");

    // 0xC3 単独 (2 バイト文字の先頭) は未完成列なので落とす。
    let r = run(subset_tok(&json), &ids_of(&id_of, &[0xC3]), 1);
    assert_eq!(r.streamed, "");
}

// ------------------------------------------------------------ 語彙外 id 監査

#[test]
fn out_of_bounds_ids_are_skipped_without_panic() {
    let (json, id_of) = subset_byte_bpe(&[b'P', b'A', b'B']);
    let tok = subset_tok(&json);
    let vocab = tok.vocab_size() as u32;
    assert!(
        vocab < 30,
        "前提: 語彙外 id 30 を使える小さな語彙 (vocab={vocab})"
    );

    // 直接 decode: 語彙サイズちょうど / u32::MAX は Err か空文字のどちらかで、
    // パニックしない (fail-closed or safe skip)。
    for bad in [vocab, u32::MAX] {
        match tok.decode(&[bad]) {
            Ok(s) => assert_eq!(s, "", "語彙外 id {bad} が文字になった: {s:?}"),
            Err(_) => {}
        }
        // 有効 id と混ぜても有効分だけが残る。
        let ids = [id_of[&b'A'], bad, id_of[&b'B']];
        match tok.decode(&ids) {
            Ok(s) => assert_eq!(s, "AB", "語彙外 id 混在で有効分が壊れた"),
            Err(_) => {}
        }
        assert_eq!(tok.piece_bytes(bad), None);
    }

    // 増分 decode (Engine の flush) 経路: 生成列に「語彙サイズちょうど」と
    // 語彙外 id 30 (< ScriptModel logits 長 48、!= EOS 12) を混ぜても panic せず
    // 読み飛ばす。u32::MAX は ScriptModel の logits 添字に使えないため、
    // 直接 decode 側で検証済み。
    let ids = vec![id_of[&b'A'], vocab, 30, id_of[&b'B']];
    let r = run(subset_tok(&json), &ids, ids.len());
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "AB");
    assert_eq!(r.text, "AB");

    // 語彙外 id が末尾にあっても、直前の本物の U+FFFD を巻き添えで捨てない。
    let (json2, id_of2) = subset_byte_bpe(&[b'P', 0xEF, 0xBF, 0xBD]);
    let ids = vec![id_of2[&0xEF], id_of2[&0xBF], id_of2[&0xBD], 30];
    let r = run(subset_tok(&json2), &ids, ids.len());
    assert_eq!(r.streamed, "\u{FFFD}");
}

// -------------------------------------------------------------- 大入力の線形性

#[test]
fn large_single_line_64kib_completes_quickly() {
    let tok = full_byte_bpe();
    let text = "a".repeat(64 * 1024);
    assert_eq!(text.len(), 65_536);

    let t0 = std::time::Instant::now();
    let ids = tok.encode(&text).expect("64 KiB encode");
    let elapsed_enc = t0.elapsed();
    assert_eq!(ids.len(), text.len(), "1 バイト 1 トークンでない");

    let t1 = std::time::Instant::now();
    let back = tok.decode(&ids).expect("64 KiB decode");
    let elapsed_dec = t1.elapsed();
    assert_eq!(back, text);

    // O(N^2) の固まりを検出する緩い上限 (正常時はミリ秒級)。
    assert!(
        elapsed_enc.as_secs_f64() < 10.0,
        "64 KiB encode が遅すぎる: {:?}",
        elapsed_enc
    );
    assert!(
        elapsed_dec.as_secs_f64() < 10.0,
        "64 KiB decode が遅すぎる: {:?}",
        elapsed_dec
    );
}
