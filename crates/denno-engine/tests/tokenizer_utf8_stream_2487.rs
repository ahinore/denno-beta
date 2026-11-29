//! task 2487: 増分 detokenize (トークン逐次 decode + holdback) の UTF-8 監査。
//!
//! `Engine::step_chat` の差分ストリーミング (`emit_delta_and_check_stop` /
//! `flush_stream`) は「生成済み id 列を毎回 decode し、末尾が U+FFFD の間だけ
//! 末尾トークンを落として decode し直す」規則で未完成バイト列を外へ出さない。
//! ここでは実 Engine (ScriptModel + バイト単位トークナイザ) を回して、次の
//! 不変条件を固定する:
//!
//! - 送信済みテキストは常に最終テキストの接頭辞 (巻き戻し・重複・欠落が無い)
//! - 完成した文字までしか送らない (未完成バイト列は U+FFFD として漏れない)
//! - CJK (3 バイト) / 絵文字 (4 バイト) / ZWJ 連結 / 結合文字がトークン境界で
//!   分断されても、最終テキストは「完成した文字まで」の lossy decode と一致する
//! - 無効バイトは 1 個の U+FFFD に潰れる。**末尾で切れた不完全列は終了時
//!   (flush) に捨てる** (task 3066 の U+FFFD 非漏出契約)。本物の U+FFFD と
//!   不正バイトは不完全列ではないので残す (task 3062)。切り位置の全走査と
//!   フラッシュ境界は tests/detok_utf8_streaming_3062.rs が担う。
//! - `piece_bytes` は decode 空間のバイト列と一致する (拘束デコードの前提)
//!
//! CPU-only・外部モデルファイル不要・決定的 (temperature 0 の greedy)。

use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, GenParams};

/// `ScriptModel::eos_ids()` は常に [12] を返す。生成列にはこの id を使わない。
const MODEL_EOS: u32 = 12;
/// プロンプト ("P") の id。生成列とは別 id にして decode 対象を混ぜない。
const PROMPT_ID: u32 = 1;
/// [UNK] は生成列に出ないので logits 長の外に置く (ScriptModel は 48)。
const UNK_ID: u32 = 1000;

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// GPT-2 byte_encoder の独立実装 (単体テストの参照実装と同じ規則)。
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

/// 各バイト列を「1 バイト = 1 トークン」に割った語彙 JSON と、対応する id 列を
/// 作る。同じバイトは同じ id を共有する (決定的な採番)。
fn vocab_json(seqs: &[&[u8]]) -> (String, Vec<Vec<u32>>) {
    let mut vocab: Vec<(String, u32)> = vec![("P".to_string(), PROMPT_ID)];
    let mut next_id = PROMPT_ID + 1;
    let mut ids_for: Vec<Vec<u32>> = Vec::new();
    for seq in seqs {
        let mut ids = Vec::new();
        for &b in seq.iter() {
            let esc = byte_level_escape(&[b]);
            let id = match vocab.iter().find(|(t, _)| *t == esc) {
                Some((_, id)) => *id,
                None => {
                    if next_id == MODEL_EOS {
                        next_id += 1; // ScriptModel の EOS id は生成に使わない
                    }
                    let id = next_id;
                    next_id += 1;
                    vocab.push((esc, id));
                    id
                }
            };
            ids.push(id);
        }
        ids_for.push(ids);
    }
    let mut map = serde_json::Map::new();
    for (t, id) in &vocab {
        map.insert(t.clone(), serde_json::json!(id));
    }
    map.insert("[UNK]".into(), serde_json::json!(UNK_ID));
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": true},
        "model": {"type": "WordLevel", "vocab": serde_json::Value::Object(map),
                  "unk_token": "[UNK]"},
    })
    .to_string();
    (json, ids_for)
}

/// 語彙 JSON から ByteLevel トークナイザを作る。
fn tok_of(json: &str) -> DennoTokenizer {
    DennoTokenizer::from_json_str(json, None).unwrap()
}

/// 1 バイト = 1 トークンの ByteLevel トークナイザと、対応する id 列を作る。
/// Engine 経路で使うので id は ScriptModel の logits 長に収める。
fn byte_tokenizer(seqs: &[&[u8]]) -> (DennoTokenizer, Vec<Vec<u32>>) {
    let (json, ids_for) = vocab_json(seqs);
    assert!(
        ids_for
            .iter()
            .all(|v| v.iter().all(|id| (*id as usize) < 48)),
        "ScriptModel の logits 長 (48) を超える id を採番した"
    );
    (tok_of(&json), ids_for)
}

/// 実 Engine で `script` を生成し、送出された差分の連結と、各ステップ後の
/// 累積送出テキストを返す。
///
/// `ScriptModel` は forward 呼び出しごとに `script` を 1 つずつ進めるため、
/// `max_tokens = script.len()` で script 全体がそのまま生成列になる。
/// 戻り値の `steps[k]` は「k トークン生成した直後」の累積送出テキスト
/// (steps[0] は prefill 直後 = まだ 1 トークンも生成していない状態)。
fn run_stream(tok: DennoTokenizer, script: &[u32]) -> (String, Vec<String>) {
    let model = ScriptModel::new(script.to_vec(), PROMPT_ID);
    let mut eng = denno_engine::Engine::from_parts(Box::new(model), tok, "utf8s2487", None);
    let params = GenParams {
        max_tokens: script.len(),
        temperature: Some(0.0),
        ..Default::default()
    };
    let mut sess = eng
        .begin_chat(None, &msgs("P"), &params)
        .expect("begin_chat");
    eng.install_session(&mut sess).expect("install_session");
    let mut streamed = String::new();
    let mut steps = Vec::new();
    while !eng
        .step_chat(&mut sess, &mut |d| streamed.push_str(d))
        .expect("step_chat")
    {
        steps.push(streamed.clone());
    }
    steps.push(streamed.clone());
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.text, streamed, "ChatOutput.text と差分連結が食い違った");
    assert_eq!(
        out.output_tokens as usize,
        script.len(),
        "生成数が script と違う"
    );
    assert_eq!(steps.len(), script.len() + 1, "ステップ数が生成数と違う");
    (streamed, steps)
}

/// 先頭 `cut` バイトのうち「完成している文字」のバイト長。
fn complete_len(seq: &[u8], cut: usize) -> usize {
    match std::str::from_utf8(&seq[..cut]) {
        Ok(_) => cut,
        Err(e) => e.valid_up_to(),
    }
}

/// 末尾の「完成し得るが終端で切れている」UTF-8 列の開始位置 (task 3062)。
/// 不正バイトは読み飛ばす (lossy で U+FFFD として残る)。
fn trailing_incomplete_start(bytes: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(_) => return None,
            Err(e) => {
                let valid = e.valid_up_to();
                match e.error_len() {
                    Some(n) => i += valid + n,
                    None => return Some(i + valid),
                }
            }
        }
    }
    None
}

/// 1 バイト = 1 トークンの列をストリームし、不変条件を検証する。
///
/// - 最終テキスト = バイト列の lossy decode (末尾の未完成列だけ落とす。task 3066)
/// - 各ステップ後の送出テキストは最終テキストの接頭辞
/// - 各ステップ後の送出テキストは「完成した文字まで」(holdback 遅延は許す)
/// - `expect_no_holdback` なら停止マーカー由来の holdback 遅延も無いこと
fn check_byte_sequence(seq: &[u8], expect_no_holdback: bool) {
    let refs: [&[u8]; 1] = [seq];
    let (tok, ids) = byte_tokenizer(&refs);
    let idv = &ids[0];
    let (streamed, steps) = run_stream(tok, idv);
    let want = String::from_utf8_lossy(seq).into_owned();
    assert_eq!(streamed, want, "最終テキストが一括 decode と違う: {seq:?}");
    let mut prev = 0usize;
    for (k, s) in steps.iter().enumerate() {
        assert!(
            want.starts_with(s.as_str()),
            "ステップ {k} の送出 {s:?} が最終 {want:?} の接頭辞でない"
        );
        assert!(s.len() >= prev, "ステップ {k} で送出長が巻き戻った");
        prev = s.len();
        // 送出済みは完成した文字の範囲に収まる (未完成バイトを送っていない)。
        let done = complete_len(seq, k);
        assert!(
            s.len() <= done,
            "ステップ {k}: 送出 {} バイト > 完成 {done} バイト ({seq:?})",
            s.len()
        );
        if expect_no_holdback && std::str::from_utf8(seq).is_ok() {
            // 停止マーカーに無関係なテキストでは holdback の遅延も無い。
            assert_eq!(s.len(), done, "ステップ {k}: holdback で遅延した ({seq:?})");
        }
    }
}

// ---------------------------------------------------------------- CJK (3 バイト)

#[test]
fn cjk_three_byte_chars_stream_without_loss() {
    // 「あ」= E3 81 82 / 「日」= E6 97 A5 / 全角「!」= EF BC 81
    check_byte_sequence("あ日!".as_bytes(), true);
    check_byte_sequence("日本語".as_bytes(), true);
    // 半角カナ「ｭ」(EF BD AD = 0xAD を含む = byte-level の飛び番) も同様。
    check_byte_sequence("\u{FF6D}!".as_bytes(), true);
}

#[test]
fn cjk_final_text_equals_lossy_decode_of_complete_prefix_for_every_cut() {
    // すべての切り位置で「ストリーム結果」=「完成した文字までの lossy decode」。
    // 未完成の末尾は終了時に捨てる (task 3066)。不正バイトは lossy で残る。
    let seq = "あ日!".as_bytes();
    let (json, ids) = vocab_json(&[seq]);
    let idv = &ids[0];
    for cut in 1..=idv.len() {
        let (streamed, _) = run_stream(tok_of(&json), &idv[..cut]);
        assert_eq!(
            streamed,
            String::from_utf8_lossy(&seq[..complete_len(seq, cut)]),
            "cut {cut} のストリーム結果が完成分の lossy decode と違う"
        );
    }
}

// ---------------------------------------------------------------- 4 バイト絵文字

#[test]
fn four_byte_emoji_streams_byte_by_byte() {
    // 😀 = F0 9F 98 80 / 🎉 = F0 9F 8E 89
    check_byte_sequence("😀".as_bytes(), true);
    check_byte_sequence("z😀b".as_bytes(), true);
    check_byte_sequence("🎉😀".as_bytes(), true);
}

// ---------------------------------------------------------------- ZWJ 連結

#[test]
fn zwj_family_sequence_is_preserved_exactly() {
    // 👨‍👩‍👧 = 👨(4) + ZWJ(3) + 👩(4) + ZWJ(3) + 👧(4) の 18 バイト。
    let s = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
    check_byte_sequence(s.as_bytes(), true);
    let (tok, ids) = byte_tokenizer(&[s.as_bytes()]);
    let (streamed, _) = run_stream(tok, &ids[0]);
    assert_eq!(streamed, s);
    assert_eq!(
        streamed.matches('\u{200D}').count(),
        2,
        "ZWJ が欠落/重複した: {streamed:?}"
    );
    // 肌の色 (絵文字修飾子) 付きの連結も同様に壊れない。
    let thumbs = "\u{1F44D}\u{1F3FD}";
    check_byte_sequence(thumbs.as_bytes(), true);
}

// ---------------------------------------------------------------- 結合文字

#[test]
fn combining_marks_are_not_split_from_base() {
    // e + U+0301 (CC 81) と あ + U+3099 (E3 82 99)。
    check_byte_sequence("e\u{301}".as_bytes(), true);
    check_byte_sequence("\u{3042}\u{3099}".as_bytes(), true);
    check_byte_sequence("z\u{301}\u{308}b".as_bytes(), true);
}

// ---------------------------------------------------------------- 無効バイト

#[test]
fn invalid_byte_becomes_single_replacement_char() {
    // 0xFF は単独で不正。1 個の U+FFFD に潰れる。
    let seq = b"z\xFFb";
    let (tok, ids) = byte_tokenizer(&[seq]);
    let (streamed, steps) = run_stream(tok, &ids[0]);
    assert_eq!(streamed, "z\u{FFFD}b");
    assert_eq!(streamed.matches('\u{FFFD}').count(), 1, "{streamed:?}");
    // 0xFF が届いた直後は末尾が U+FFFD になるため holdback され、
    // 次の 'b' で確定して流れる (遅延はあるが欠落しない)。
    assert_eq!(steps[1], "z", "1 トークン目で 'z' が出ていない");
    assert_eq!(steps[2], "z", "無効バイト直後に U+FFFD を送った");
    assert_eq!(steps[3], "z\u{FFFD}b");
}

#[test]
fn truncated_tail_is_held_until_flush_then_dropped() {
    // 「あ」の先頭 2 バイトで終わる列: 途中でも flush でも何も送らない
    // (task 3066: 終了時に未完成バイトを U+FFFD として漏らさない)。
    let seq = &"あ".as_bytes()[..2];
    let (tok, ids) = byte_tokenizer(&[seq]);
    let (streamed, steps) = run_stream(tok, &ids[0]);
    assert_eq!(streamed, "");
    for (k, s) in steps.iter().enumerate() {
        assert_eq!(s, "", "ステップ {k} で未完成列を送った: {s:?}");
    }
}

#[test]
fn literal_replacement_char_is_held_then_emitted_once() {
    // 語彙に U+FFFD そのもの (EF BF BD) がある場合も、末尾 FFFD の holdback に
    // 掛かって次のトークンで確定する (欠落も重複もしない)。
    let (tok, ids) = byte_tokenizer(&["\u{FFFD}b".as_bytes()]);
    let (streamed, steps) = run_stream(tok, &ids[0]);
    assert_eq!(streamed, "\u{FFFD}b");
    assert_eq!(steps[3], "", "U+FFFD トークンが確定前に送られた");
    assert_eq!(steps[4], "\u{FFFD}b");
}

// ---------------------------------------------------------------- 停止マーカー holdback

#[test]
fn line_that_diverges_from_a_label_is_released_immediately() {
    // 最終行の先頭が "assistant" の接頭辞 ("a", "as", ...) の間だけ holdback され、
    // 2 文字目で分岐したら (= もうマーカーになり得ない) 即座に送出される。
    // 旧実装は「行頭が ラベルの 1 文字目と一致」だけで行全体を保持し、改行まで
    // 何も流れなかった (応答が "a" で始まると最初の行が丸ごと遅延する)。
    let seq = "apple\n".as_bytes();
    let (tok, ids) = byte_tokenizer(&[seq]);
    let (streamed, steps) = run_stream(tok, &ids[0]);
    assert_eq!(streamed, "apple\n");
    // steps[0] = prefill 直後 / steps[k] = k バイト消費後
    assert_eq!(steps[1], "", "'a' はラベル接頭辞なので保持される");
    assert_eq!(steps[2], "ap", "分岐したのに保持され続けた");
    assert_eq!(steps[5], "apple");
    assert_eq!(steps[6], "apple\n");
}

#[test]
fn real_marker_prefix_is_still_held_until_resolved() {
    // 逆方向の不変条件: 本物のマーカー接頭辞は確定まで漏れない。
    // "assis" はまだ "assistant" になり得るので送出しない。
    let seq = "assis!".as_bytes();
    let (tok, ids) = byte_tokenizer(&[seq]);
    let (streamed, steps) = run_stream(tok, &ids[0]);
    assert_eq!(streamed, "assis!");
    for (k, s) in steps.iter().enumerate().take(5) {
        assert_eq!(s, "", "ステップ {k} でマーカー接頭辞が漏れた: {s:?}");
    }
    assert_eq!(steps[6], "assis!", "'!' で分岐したら即座に送出する");
}

// ---------------------------------------------------------------- 乱数列

/// 決定的な xorshift (テスト内で完結・外部乱数クレート無し)。
fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn random_byte_streams_are_prefix_monotone_and_lossless() {
    // バイト列を 1 トークンずつ流し、送出テキストが常に最終テキストの接頭辞で
    // あること (= 巻き戻し・重複・欠落が無い) を確かめる。
    // 停止マーカー ("user" 行など) に当たらないよう、ASCII は記号と数字だけを
    // 使う (文字種の網羅は上の各テストが担う)。
    let alphabet: &[u8] = b"0123456789 !?.,;:-_+*/()[]\xE3\x81\x82\xF0\x9F\x98\x80\xFF\xCC\x81";
    let mut state = 0x2487_2487_2487_2487u64;
    for case in 0..64 {
        let len = 1 + (xorshift(&mut state) % 12) as usize;
        let seq: Vec<u8> = (0..len)
            .map(|_| alphabet[(xorshift(&mut state) % alphabet.len() as u64) as usize])
            .collect();
        let refs: [&[u8]; 1] = [&seq];
        let (tok, ids) = byte_tokenizer(&refs);
        let (streamed, steps) = run_stream(tok, &ids[0]);
        // 終了時は末尾の未完成 UTF-8 列だけを落とす (task 3066/3062)。
        let want = match trailing_incomplete_start(&seq) {
            Some(cut) => String::from_utf8_lossy(&seq[..cut]).into_owned(),
            None => String::from_utf8_lossy(&seq).into_owned(),
        };
        assert_eq!(streamed, want, "case {case}: {seq:?}");
        for (k, s) in steps.iter().enumerate() {
            assert!(
                want.starts_with(s.as_str()),
                "case {case} step {k}: {s:?} が {want:?} の接頭辞でない"
            );
            // 送出済みは消費済みバイトだけで説明できる (先読みしていない)。
            let part = String::from_utf8_lossy(&seq[..k]).into_owned();
            assert!(
                part.starts_with(s.as_str()),
                "case {case} step {k}: {s:?} は消費 {k} バイトの decode {part:?} に無い"
            );
        }
    }
}

// ---------------------------------------------------------------- トークナイザ単体

#[test]
fn piece_bytes_matches_decode_space_for_all_256_bytes() {
    // 拘束デコード (piece_bytes の許容集合) は「decode([id]) のバイト列」と
    // 一致していなければならない。全 256 バイトで固定する。
    let all: Vec<u8> = (0..=255u8).collect();
    let refs: [&[u8]; 1] = [&all];
    let (json, ids) = vocab_json(&refs);
    let tok = tok_of(&json);
    for (i, &b) in all.iter().enumerate() {
        let id = ids[0][i];
        assert_eq!(tok.piece_bytes(id), Some(vec![b]), "byte {b:#04x}");
        assert_eq!(
            tok.decode(&[id]).unwrap(),
            String::from_utf8_lossy(&[b]),
            "byte {b:#04x}"
        );
    }
}

#[test]
fn partial_decode_ends_with_replacement_char_contract() {
    // エンジンの holdback は「末尾が U+FFFD の間だけ末尾トークンを落とす」に
    // 依存している。多バイト文字のどの切り位置でも、decode は成功し、かつ
    // 不完全な接頭辞は必ず U+FFFD で終わる (エラーにならない)。
    let seqs: [&[u8]; 4] = [
        "あ日".as_bytes(),
        "😀x".as_bytes(),
        "\u{1F468}\u{200D}\u{1F469}".as_bytes(),
        "e\u{301}z".as_bytes(),
    ];
    let (tok, ids) = byte_tokenizer(&seqs);
    for (seq, idv) in seqs.iter().zip(ids.iter()) {
        for cut in 1..seq.len() {
            if complete_len(seq, cut) == cut {
                continue; // 文字境界ちょうど = 完成している
            }
            let part = tok.decode(&idv[..cut]).expect("decode が失敗した");
            assert!(
                part.ends_with('\u{FFFD}'),
                "cut {cut} of {seq:?} が U+FFFD で終わらない: {part:?}"
            );
        }
    }
}
