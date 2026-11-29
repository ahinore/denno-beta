//! task 3062: 増分 detokenize の「終了時 flush」境界監査 (CPU only)。
//!
//! `Engine::step_chat` / `step_chat_batch` は生成終了時に `flush_stream` を呼び、
//! 保留分 (未完成 UTF-8 / 停止マーカーの holdback) を確定させる。task 3066 で
//! 「終了時にマルチバイト文字の途中なら U+FFFD を本文へ漏らさない」契約が入った。
//! 本ファイルはその契約の境界を固定する:
//!
//! - 2/3/4 バイト文字がトークン境界で分断され、max_tokens / EOS が途中に来ても
//!   未完成の末尾は本文に出ない (欠落は「その未完成列だけ」)
//! - 完成した文字は最後のトークンちょうどでも残る
//! - **不正バイト** (lossy で U+FFFD) と**本物の U+FFFD** は未完成列ではないので
//!   終了時も捨てない (task 3062 で修正したデータ欠落)
//! - EOS は decode 対象から除外される (exclude_last = 1)
//! - 停止マーカーの holdback は終了時に解放される (未完成列があっても)
//! - 送出テキストは常に単調・最終テキストの接頭辞・文字境界のみ
//!
//! 1 バイト = 1 トークンの ByteLevel 語彙 (ScriptModel) で、トークン境界と
//! バイト境界を一致させる。CPU-only・外部モデルファイル不要・決定的 (greedy)。

use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, GenParams, StopReason};

/// `ScriptModel::eos_ids()` は常に [12] を返す。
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

/// GPT-2 byte_encoder の独立実装 (GPT-2 byte-level のエスケープ規則)。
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

/// 各バイト列を「1 バイト = 1 トークン」に割った語彙 JSON と、対応する id 列。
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

/// 1 バイト = 1 トークンの ByteLevel トークナイザと、対応する id 列を作る。
fn byte_tokenizer(seqs: &[&[u8]]) -> (DennoTokenizer, Vec<Vec<u32>>) {
    let (json, ids_for) = vocab_json(seqs);
    assert!(
        ids_for
            .iter()
            .all(|v| v.iter().all(|id| (*id as usize) < 48)),
        "ScriptModel の logits 長 (48) を超える id を採番した"
    );
    (
        DennoTokenizer::from_json_str(&json, None).unwrap(),
        ids_for,
    )
}

/// 1 本のバイト列を id 列にしたもの。
fn tokenize(seq: &[u8]) -> (DennoTokenizer, Vec<u32>) {
    let refs: [&[u8]; 1] = [seq];
    let (tok, mut ids) = byte_tokenizer(&refs);
    (tok, ids.remove(0))
}

/// 仕様 (task 3066 + 3062): 終了時テキストは「末尾の未完成 UTF-8 列だけを落とし、
/// 残りは lossy decode」したもの。不正バイトは U+FFFD として残る。
fn expected_terminated(bytes: &[u8]) -> String {
    match incomplete_tail_start(bytes) {
        Some(cut) => String::from_utf8_lossy(&bytes[..cut]).into_owned(),
        None => String::from_utf8_lossy(bytes).into_owned(),
    }
}

/// 末尾の「完成し得るが終端で切れている」UTF-8 列の開始位置。
/// 不正バイト (error_len == Some) は読み飛ばす。
fn incomplete_tail_start(bytes: &[u8]) -> Option<usize> {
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


#[derive(Debug)]
struct Run {
    streamed: String,
    steps: Vec<String>,
    stop_reason: StopReason,
    text: String,
}

/// Engine を回して script を生成し、送出差分とステップ毎の累積を返す。
/// `steps[k]` は k トークン生成した直後の累積送出テキスト (steps[0] = prefill 直後)。
fn run(tok: DennoTokenizer, script: &[u32], max_tokens: usize, stops: &[&str]) -> Run {
    let model = ScriptModel::new(script.to_vec(), PROMPT_ID);
    let mut eng = denno_engine::Engine::from_parts(Box::new(model), tok, "detok3062", None);
    let params = GenParams {
        max_tokens,
        temperature: Some(0.0),
        stop_sequences: stops.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    let mut sess = eng.begin_chat(None, &msgs("P"), &params).expect("begin_chat");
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
        assert!(guard < 200, "生成が停止しない (max_tokens={max_tokens})");
    }
    steps.push(streamed.clone());
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(
        out.text, streamed,
        "ChatOutput.text と差分連結が食い違った"
    );
    Run {
        streamed,
        steps,
        stop_reason: out.stop_reason,
        text: out.text,
    }
}

/// 1 本のバイト列を max_tokens = 全長で流し、終了時契約を検証する。
fn check_termination(seq: &[u8], want_reason: StopReason) -> Run {
    let (tok, ids) = tokenize(seq);
    let r = run(tok, &ids, seq.len(), &[]);
    assert_eq!(r.stop_reason, want_reason, "stop_reason: {seq:?}");
    let want = expected_terminated(seq);
    assert_eq!(r.streamed, want, "終了時テキストが契約と違う: {seq:?}");
    assert_eq!(r.text, want, "ChatOutput.text: {seq:?}");
    // 各ステップ: 最終テキストの接頭辞・単調・消費済みバイトで説明できる。
    let mut prev = 0usize;
    for (k, s) in r.steps.iter().enumerate() {
        assert!(
            want.starts_with(s.as_str()),
            "step {k} の送出 {s:?} が最終 {want:?} の接頭辞でない ({seq:?})"
        );
        assert!(s.len() >= prev, "step {k} で送出長が巻き戻った ({seq:?})");
        prev = s.len();
        let part = expected_terminated(&seq[..k.min(seq.len())]);
        assert!(
            part.starts_with(s.as_str()),
            "step {k}: {s:?} は消費 {k} バイトの完成分 {part:?} に無い ({seq:?})"
        );
    }
    r
}

// ---------------------------------------------------------------- 未完成末尾

#[test]
fn incomplete_two_byte_char_tail_is_dropped_at_max_tokens() {
    // 「あ」= E3 81 82。途中で切れた列は 1 バイトも本文に出さない。
    assert_eq!(check_termination(&[0xE3], StopReason::MaxTokens).streamed, "");
    assert_eq!(
        check_termination(&[0xE3, 0x81], StopReason::MaxTokens).streamed,
        ""
    );
    // 前の完成文字は残る。
    let r = check_termination(b"z\xE3\x81", StopReason::MaxTokens);
    assert_eq!(r.streamed, "z");
    assert!(!r.streamed.contains('\u{FFFD}'), "U+FFFD が漏れた: {r:?}");
}

#[test]
fn incomplete_three_byte_char_tail_is_dropped_at_max_tokens() {
    // 「日」= E6 97 A5、「語」= E8 AA 9E。
    for cut in 1..3 {
        let seq = &"日".as_bytes()[..cut];
        assert_eq!(
            check_termination(seq, StopReason::MaxTokens).streamed,
            "",
            "cut {cut}"
        );
    }
    assert_eq!(
        check_termination(&"日本".as_bytes()[..5], StopReason::MaxTokens).streamed,
        "日"
    );
}

#[test]
fn incomplete_four_byte_emoji_tail_is_dropped_at_max_tokens() {
    // 😀 = F0 9F 98 80
    for cut in 1..4 {
        let seq = &"😀".as_bytes()[..cut];
        assert_eq!(
            check_termination(seq, StopReason::MaxTokens).streamed,
            "",
            "cut {cut}"
        );
    }
    let r = check_termination(&"z😀".as_bytes()[..4], StopReason::MaxTokens);
    assert_eq!(r.streamed, "z");
}

#[test]
fn complete_char_on_the_last_allowed_token_is_kept() {
    assert_eq!(
        check_termination("あ".as_bytes(), StopReason::MaxTokens).streamed,
        "あ"
    );
    assert_eq!(
        check_termination("😀".as_bytes(), StopReason::MaxTokens).streamed,
        "😀"
    );
    assert_eq!(
        check_termination("日本語".as_bytes(), StopReason::MaxTokens).streamed,
        "日本語"
    );
}

// ---------------------------------------------------------------- EOS flush

#[test]
fn eos_is_excluded_and_complete_prefix_is_kept() {
    // 生成列 [あ, EOS] → EOS を除いた decode = "あ"。
    let seq = "あ".as_bytes();
    let (tok, mut ids) = tokenize(seq);
    ids.push(MODEL_EOS);
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.streamed, "あ");
    assert_eq!(r.text, "あ");

    // 未完成 + EOS → 未完成分は落とす。
    let (tok, mut ids) = tokenize(&[0xE3, 0x81]);
    ids.push(MODEL_EOS);
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.streamed, "");
}

#[test]
fn eos_after_ascii_and_partial_char_keeps_ascii_only() {
    let (tok, mut ids) = tokenize(b"A\xE5");
    ids.push(MODEL_EOS);
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.streamed, "A");
    assert!(!r.streamed.contains('\u{FFFD}'), "{r:?}");
}

// ---------------------------------------------------------------- 不正バイト / 本物 U+FFFD

#[test]
fn trailing_literal_replacement_char_is_kept_at_flush() {
    // 本物の U+FFFD (EF BF BD) は「未完成列」ではない。task 3066 の
    // 末尾 U+FFFD 除去はこれを黙って捨てていた (task 3062 で修正)。
    let r = check_termination("\u{FFFD}".as_bytes(), StopReason::MaxTokens);
    assert_eq!(r.streamed, "\u{FFFD}");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 1);

    let r = check_termination("z\u{FFFD}".as_bytes(), StopReason::MaxTokens);
    assert_eq!(r.streamed, "z\u{FFFD}");
}

#[test]
fn trailing_invalid_byte_is_lossy_replaced_at_flush() {
    // 0xFF / 単独の継続バイト 0x81 は「完成し得ない不正バイト」= lossy で U+FFFD。
    // 未完成列 (E3 81) とは違い、終了時も捨てない (bulk decode と同じ)。
    let r = check_termination(b"z\xFF", StopReason::MaxTokens);
    assert_eq!(r.streamed, "z\u{FFFD}");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 1);

    let r = check_termination(&[0x81], StopReason::MaxTokens);
    assert_eq!(r.streamed, "\u{FFFD}");

    // 0xE5 の次が継続バイトでない 'b' → 不正 (Some(1)) なので lossy で残る。
    let r = check_termination(&[0xE5, b'b'], StopReason::MaxTokens);
    assert_eq!(r.streamed, "\u{FFFD}b");
}

#[test]
fn invalid_byte_mid_stream_is_replaced_exactly_once() {
    let r = check_termination(b"z\xFFb", StopReason::MaxTokens);
    assert_eq!(r.streamed, "z\u{FFFD}b");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 1);
    // 不正バイト直後は末尾 U+FFFD の holdback で 1 トークン遅れるだけ (欠落しない)。
    assert_eq!(r.steps[2], "z");
    assert_eq!(r.steps[3], "z\u{FFFD}b");
}

// ---------------------------------------------------------------- 停止マーカーとの相互作用

#[test]
fn stop_prefix_holdback_is_released_when_tail_is_incomplete() {
    // 停止語 "天気" の接頭辞 "天" を holdback 中に EOS。holdback は解放する。
    let ten = "天".as_bytes();
    let (tok, mut ids) = tokenize(ten);
    ids.push(MODEL_EOS);
    let r = run(tok, &ids, ids.len(), &["天気"]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.streamed, "天");

    // "天" の 2 バイト目で EOS → 未完成列は落とし、holdback も解放 (何も出さない)。
    let (tok, mut ids) = tokenize(&ten[..2]);
    ids.push(MODEL_EOS);
    let r = run(tok, &ids, ids.len(), &["天気"]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.streamed, "");
}

#[test]
fn max_tokens_on_a_stop_prefix_releases_it() {
    // 停止語の接頭辞 "天" ちょうどで max_tokens。holdback 分は flush で出る。
    let (tok, ids) = tokenize("天".as_bytes());
    let r = run(tok, &ids, ids.len(), &["天気"]);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "天");
}

// ---------------------------------------------------------------- 切り位置の全走査

#[test]
fn every_cut_matches_termination_contract() {
    let seqs: [&[u8]; 6] = [
        "あ日!".as_bytes(),
        "😀".as_bytes(),
        "e\u{301}z".as_bytes(),
        "\u{1F468}\u{200D}\u{1F469}".as_bytes(),
        b"z\xFFb",
        "\u{FFFD}b".as_bytes(),
    ];
    for seq in seqs {
        for cut in 0..=seq.len() {
            let (tok, ids) = tokenize(&seq[..cut]);
            let r = run(tok, &ids, cut, &[]);
            let want = expected_terminated(&seq[..cut]);
            // 終了時テキストが「その切り位置で完成している文字まで」と一致する
            // (= 未完成バイトを先読みして送っていない)。
            assert_eq!(r.streamed, want, "cut {cut} of {seq:?}");
        }
    }
}

// ---------------------------------------------------------------- 乱数列

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn random_byte_streams_match_termination_contract() {
    // 多バイト文字の部品・不正バイト・本物 U+FFFD の部品を混ぜる。
    let alphabet: &[u8] = b"0123456789 !?.,;:-_+*/()[]\
        \xE3\x81\x82\xE6\x97\xA5\xF0\x9F\x98\x80\xFF\x81\xCC\xEF\xBF\xBD";
    let mut state = 0x3062_3062_3062_3062u64;
    for case in 0..96 {
        let len = 1 + (xorshift(&mut state) % 12) as usize;
        let seq: Vec<u8> = (0..len)
            .map(|_| alphabet[(xorshift(&mut state) % alphabet.len() as u64) as usize])
            .collect();
        let (tok, ids) = tokenize(&seq);
        let r = run(tok, &ids, seq.len(), &[]);
        let want = expected_terminated(&seq);
        assert_eq!(r.streamed, want, "case {case}: {seq:?}");
        // 送出は消費済みバイトの完成分だけ (先読みしない)。
        for (k, s) in r.steps.iter().enumerate() {
            let part = expected_terminated(&seq[..k.min(seq.len())]);
            assert!(
                part.starts_with(s.as_str()),
                "case {case} step {k}: {s:?} が {part:?} の接頭辞でない ({seq:?})"
            );
        }
    }
}

// ---------------------------------------------------------------- max_tokens = 0

#[test]
fn max_tokens_zero_flushes_nothing() {
    let (tok, ids) = tokenize("あ".as_bytes());
    let r = run(tok, &ids, 0, &[]);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "");
    // prefill の step と max_tokens 判定の step の 2 回で終わる (どちらも送出なし)。
    assert_eq!(r.steps.len(), 2, "steps = {:?}", r.steps);
    assert!(r.steps.iter().all(|s| s.is_empty()), "steps = {:?}", r.steps);
}

// ---------------------------------------------------------------- 非 byte-level 経路

/// ByteLevel decoder を持たない語彙 (SPM 等) では、トークン文字列は常に妥当な
/// UTF-8 なので「生バイトの完成度」が取れない。SPM の byte_fallback のように
/// decode が未完成バイトを生む語彙もあるため、従来の「末尾 U+FFFD を落とす」
/// 規則を維持する (この分岐が発火することの確認。byte-level 側の修正とは別)。
#[test]
fn non_byte_level_vocab_keeps_trailing_replacement_fallback() {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel",
                  "vocab": {"P": 1, "z": 2, "\u{FFFD}": 3, "[UNK]": 4},
                  "unk_token": "[UNK]"},
    })
    .to_string();
    let tok = DennoTokenizer::from_json_str(&tok_json, None).unwrap();
    // decode([z, U+FFFD]) = "z�" は末尾 U+FFFD → フォールバックが 1 トークン落とす。
    let r = run(tok, &[2, 3], 2, &[]);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "z");
}
