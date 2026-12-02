//! task 3904: トークナイザ / 増分 UTF-8 / stop-sequence 境界の不変条件 (CPU only)。
//!
//! 本ファイルはストリーミング生成で問題になりやすい 3 つの境界を固定する:
//!
//! 1. トークナイザの空入力・ASCII・NUL・長い繰り返し・4 バイト文字の往復
//! 2. 増分 UTF-8 デコード: 2/3/4 バイト文字を 1 バイトずつ、または
//!    トークン境界が文字の途中に落ちる形で供給したときの厳密な往復
//!    (有効な分割では U+FFFD を一切出さない / EOF の不正・切り詰めは
//!    置換 or 未完成分だけ破棄)
//! 3. stop_sequence が 2/3 トークンにまたがる場合、接頭辞が重複する場合、
//!    空文字列を含む場合、Unicode の場合: 部分的な停止語 suffix を漏らさず、
//!    停止語より前の有効な本文を保持する
//!
//! 1 トークン = 任意バイト列の ByteLevel 語彙 (ScriptModel) を使い、
//! トークン境界と文字境界を独立に動かせるようにする。CPU-only・外部モデル
//! ファイル不要・決定的 (greedy)。

use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, GenParams, StopReason};

/// `ScriptModel::eos_ids()` は常に [12] を返す。
const MODEL_EOS: u32 = 12;
/// プロンプト (\"P\") の id。生成列とは別 id にして decode 対象を混ぜない。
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

/// 与えたバイト列をそれぞれ 1 トークンに割った ByteLevel 語彙を作り、
/// 同じ並びの id 列も返す (同じバイト列は同じ id に畳む)。
fn vocab_tokenizer(tokens: &[&[u8]]) -> (DennoTokenizer, Vec<u32>) {
    let mut vocab: Vec<(String, u32)> = vec![("P".to_string(), PROMPT_ID)];
    let mut next_id = PROMPT_ID + 1;
    let mut ids = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let esc = byte_level_escape(tok);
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
    assert!(
        ids.iter().all(|id| (*id as usize) < 48),
        "ScriptModel の logits 長 (48) を超える id を採番した"
    );
    (DennoTokenizer::from_json_str(&json, None).unwrap(), ids)
}

/// バイト列を 1 バイト = 1 トークンに割る (増分 UTF-8 の最小単位)。
fn byte_tokens(bytes: &[u8]) -> Vec<&[u8]> {
    bytes.chunks(1).collect()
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
    stop_sequence: Option<String>,
    text: String,
}

/// Engine を回して script を生成し、送出差分とステップ毎の累積を返す。
/// `steps[k]` は k トークン生成した直後の累積送出テキスト。
fn run(tok: DennoTokenizer, script: &[u32], max_tokens: usize, stops: &[&str]) -> Run {
    let model = ScriptModel::new(script.to_vec(), PROMPT_ID);
    let mut eng = denno_engine::Engine::from_parts(Box::new(model), tok, "tok3904", None);
    let params = GenParams {
        max_tokens,
        temperature: Some(0.0),
        stop_sequences: stops.iter().map(|s| s.to_string()).collect(),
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
        assert!(guard < 400, "生成が停止しない (max_tokens={max_tokens})");
    }
    steps.push(streamed.clone());
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.text, streamed, "ChatOutput.text と差分連結が食い違った");
    Run {
        streamed,
        steps,
        stop_reason: out.stop_reason,
        stop_sequence: out.stop_sequence,
        text: out.text,
    }
}

// ---------------------------------------------------------------- トークナイザ往復

#[test]
fn empty_and_ascii_roundtrip() {
    let (tok, ids) = vocab_tokenizer(&[]);
    assert_eq!(tok.decode(&[]).unwrap(), "");
    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());
    // 空 script を max_tokens=0 で回しても何も出ない (panic しない)。
    let r = run(tok, &ids, 0, &[]);
    assert_eq!(r.streamed, "");
    assert_eq!(r.stop_reason, StopReason::MaxTokens);

    let (tok, ids) = vocab_tokenizer(&byte_tokens(b"Hello, world!"));
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.streamed, "Hello, world!");
}

#[test]
fn nul_and_long_repeats_roundtrip() {
    // NUL (0x00) は byte-level で U+0100 にエスケープされる。往復で消えない。
    let mut seq = vec![b'a', 0x00, b'b', 0x00, 0x00, b'c'];
    let (tok, ids) = vocab_tokenizer(&byte_tokens(&seq));
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.streamed.as_bytes(), seq.as_slice());
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 0);

    // 長い繰り返し (同一トークン id を多数回)。ScriptModel の文脈長 (64) に
    // 収まる長さで、1 文字も欠けないことを見る。
    seq = vec![b'z'; 48];
    let (tok, ids) = vocab_tokenizer(&byte_tokens(&seq));
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.streamed, "z".repeat(48));
}

#[test]
fn four_byte_and_combining_roundtrip() {
    // 😀 (F0 9F 98 80) / e + U+0301 / ZWJ 家族絵文字。
    for s in ["😀", "e\u{301}", "👨\u{200D}👩", "𝕏"] {
        let bytes = s.as_bytes();
        let (tok, ids) = vocab_tokenizer(&byte_tokens(bytes));
        let r = run(tok, &ids, ids.len(), &[]);
        assert_eq!(r.streamed, s, "入力 {s:?}");
        assert_eq!(r.streamed.matches('\u{FFFD}').count(), 0, "入力 {s:?}");
    }
}

// ---------------------------------------------------------------- 増分 UTF-8

/// バイト列を 1 バイトずつ流し、各ステップの送出が「消費済みバイトの完成分」に
/// 一致する (= 先読みせず・U+FFFD を混ぜない) ことを検証する。
fn check_incremental(bytes: &[u8]) -> Run {
    let tokens = byte_tokens(bytes);
    let (tok, ids) = vocab_tokenizer(&tokens);
    let r = run(tok, &ids, ids.len(), &[]);
    let want = expected_terminated(bytes);
    assert_eq!(r.streamed, want, "終了時テキスト: {bytes:?}");
    for (k, s) in r.steps.iter().enumerate() {
        let part = expected_terminated(&bytes[..k.min(bytes.len())]);
        assert!(
            part.starts_with(s.as_str()),
            "step {k}: 送出 {s:?} は消費 {k} バイトの完成分 {part:?} に無い ({bytes:?})"
        );
        assert!(
            !s.contains('\u{FFFD}'),
            "step {k}: 有効な分割なのに U+FFFD が出た: {s:?} ({bytes:?})"
        );
    }
    r
}

#[test]
fn incremental_two_byte_sequences() {
    // é = C3 A9 / « = C2 AB / あ = E3 81 82 は 2/3 バイト。
    for s in ["é", "«", "あ", "日", "aé«b"] {
        let r = check_incremental(s.as_bytes());
        assert_eq!(r.streamed, s);
    }
}

#[test]
fn incremental_three_and_four_byte_sequences() {
    for s in ["日本語", "😀", "😀😁", "a😀日e\u{301}z"] {
        let r = check_incremental(s.as_bytes());
        assert_eq!(r.streamed, s);
    }
}

#[test]
fn split_token_mid_character_roundtrip() {
    // トークン境界が文字の途中に落ちる分割を全て試す。
    let cases: &[(&str, &[usize])] = &[
        ("é", &[1, 1]),               // C3 | A9
        ("あ", &[1, 2]),              // E3 | 81 82
        ("あ", &[2, 1]),              // E3 81 | 82
        ("日本語", &[1, 2, 3, 2, 1]), // 文字を跨いで細切れ
        ("😀", &[1, 1, 2]),           // F0 | 9F | 98 80
        ("😀x", &[3, 2]),             // F0 9F 98 | 80 78
    ];
    for (s, lens) in cases {
        let bytes = s.as_bytes();
        let mut off = 0usize;
        let mut tokens: Vec<&[u8]> = Vec::new();
        for &l in lens.iter() {
            let end = (off + l).min(bytes.len());
            tokens.push(&bytes[off..end]);
            off = end;
        }
        if off < bytes.len() {
            tokens.push(&bytes[off..]);
        }
        let (tok, ids) = vocab_tokenizer(&tokens);
        let r = run(tok, &ids, ids.len(), &[]);
        assert_eq!(r.streamed, *s, "分割 {lens:?} of {s:?}");
        assert_eq!(r.streamed.matches('\u{FFFD}').count(), 0, "分割 {lens:?}");
    }
}

#[test]
fn lone_continuation_and_truncated_at_eof() {
    // 途中まで有効な多バイト列は EOF で未完成分だけ落とす (有効な分割なので
    // 途中ステップで U+FFFD を出さない)。
    let r = check_incremental(b"z\xE3\x81");
    assert_eq!(r.streamed, "z");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 0);

    let r = check_incremental(b"z\xF0\x9F\x98");
    assert_eq!(r.streamed, "z");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 0);

    // 単独の継続バイト 0x81 は lossy で U+FFFD 1 個 (欠落しない)。
    let (tok, ids) = vocab_tokenizer(&byte_tokens(&[0x81]));
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.streamed, "\u{FFFD}");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 1);

    // 不正バイト (0xFF / 継続でない後続) は lossy で残る。
    let (tok, ids) = vocab_tokenizer(&byte_tokens(b"z\xFF"));
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.streamed, "z\u{FFFD}");
    let (tok, ids) = vocab_tokenizer(&byte_tokens(&[0xE5, b'b']));
    let r = run(tok, &ids, ids.len(), &[]);
    assert_eq!(r.streamed, "\u{FFFD}b");
}

// ---------------------------------------------------------------- stop sequence

/// 送出自体が停止語の「真の接頭辞」で終わっていないことを各ステップで確認する
/// (= 後で停止語が完成しても、その接頭辞は既に漏れていない)。
fn assert_no_stop_prefix_leak(steps: &[String], stops: &[&str]) {
    for (k, s) in steps.iter().enumerate() {
        for stop in stops.iter().filter(|s| !s.is_empty()) {
            for (i, _) in s.char_indices() {
                let tail = &s[i..];
                assert!(
                    !(tail.len() < stop.len() && stop.starts_with(tail)),
                    "step {k}: 停止語 {stop:?} の接頭辞 {tail:?} が漏れた ({s:?})"
                );
            }
        }
    }
}

fn check_stop(tokens: &[&[u8]], stops: &[&str], want_text: &str, want_stop: &str) -> Run {
    let (tok, ids) = vocab_tokenizer(tokens);
    let r = run(tok, &ids, ids.len(), stops);
    assert_eq!(r.stop_reason, StopReason::StopSequence, "stops={stops:?}");
    assert_eq!(
        r.stop_sequence.as_deref(),
        Some(want_stop),
        "stops={stops:?}"
    );
    assert_eq!(r.streamed, want_text, "stops={stops:?}");
    assert_eq!(r.text, want_text, "stops={stops:?}");
    // 停止語そのものが本文に漏れていない。
    assert!(!r.streamed.contains(want_stop), "停止語が漏れた: {r:?}");
    assert_no_stop_prefix_leak(&r.steps, stops);
    r
}

#[test]
fn stop_split_across_two_tokens() {
    // \"AB\" + \"hel\" + \"lo\" + \"CD\" → 停止語 \"hello\" は 2 トークンにまたがる。
    check_stop(&[b"AB", b"hel", b"lo", b"CD"], &["hello"], "AB", "hello");
}

#[test]
fn stop_split_across_three_tokens() {
    check_stop(
        &[b"AB", b"he", b"ll", b"o", b"CD"],
        &["hello"],
        "AB",
        "hello",
    );
}

#[test]
fn stop_at_the_very_start_emits_nothing() {
    check_stop(&[b"he", b"llo", b"tail"], &["hello"], "", "hello");
}

#[test]
fn overlapping_stop_prefixes_do_not_leak() {
    // "abc" は "ab" の延長。短い方 ("ab") が先に完成したらそこで止まる。
    let r = check_stop(&[b"x", b"ab", b"c", b"y"], &["abc", "ab"], "x", "ab");
    assert!(!r.streamed.contains("ab"));

    // 接頭辞のまま分岐したら保持を解いて本文へ出す (欠落しない)。
    let (tok, ids) = vocab_tokenizer(&[b"x", b"a", b"b", b"d"]);
    let r = run(tok, &ids, ids.len(), &["abc"]);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "xabd");

    // "abc" と "ab" が同一 decode ステップで同時に完成するときは、
    // 同位置 tie を stop_sequences の順序で決定的に解決する (本文は同じ "x")。
    let (tok, ids) = vocab_tokenizer(&[b"x", b"a", b"bc"]);
    let r = run(tok, &ids, ids.len(), &["abc", "ab"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.stop_sequence.as_deref(), Some("abc"));
    assert_eq!(r.streamed, "x");
    let (tok, ids) = vocab_tokenizer(&[b"x", b"a", b"bc"]);
    let r = run(tok, &ids, ids.len(), &["ab", "abc"]);
    assert_eq!(r.stop_sequence.as_deref(), Some("ab"));
    assert_eq!(r.streamed, "x");
    assert_no_stop_prefix_leak(&r.steps, &["ab", "abc"]);
}

#[test]
fn empty_stop_strings_are_ignored() {
    // 空文字列は停止語として扱わない (find が先頭一致して即停止しない)。
    let (tok, ids) = vocab_tokenizer(&[b"a", b"b", b"c", b"Z", b"d", b"e", b"f"]);
    let r = run(tok, &ids, ids.len(), &["", "Z"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.stop_sequence.as_deref(), Some("Z"));
    assert_eq!(r.streamed, "abc");

    // 空だけなら停止せず max_tokens まで流れる。
    let (tok, ids) = vocab_tokenizer(&byte_tokens(b"abc"));
    let r = run(tok, &ids, ids.len(), &["", ""]);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "abc");
}

#[test]
fn unicode_stop_sequence_preserves_preceding_text() {
    // 停止語 \"日本\" がトークン境界 (文字境界) で 2 分割される。
    let (tok, ids) = vocab_tokenizer(&[b"A", "日".as_bytes(), "本".as_bytes(), b"B"]);
    let r = run(tok, &ids, ids.len(), &["日本"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.stop_sequence.as_deref(), Some("日本"));
    assert_eq!(r.streamed, "A");
    assert!(!r.streamed.contains('日'));
    assert_no_stop_prefix_leak(&r.steps, &["日本"]);
}

#[test]
fn unicode_stop_split_mid_codepoint_across_tokens() {
    // トークン境界が「日」の途中 (先頭 1 バイト / 残り) に落ちる。
    let seq = "前日本後".as_bytes();
    // 前 = 0..3 / 日 = 3..6 / 本 = 6..9 / 後 = 9..12
    let tokens: Vec<&[u8]> = vec![&seq[0..3], &seq[3..4], &seq[4..9], &seq[9..12]];
    let (tok, ids) = vocab_tokenizer(&tokens);
    let r = run(tok, &ids, ids.len(), &["日本"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.stop_sequence.as_deref(), Some("日本"));
    assert_eq!(r.streamed, "前");
    assert_eq!(r.streamed.matches('\u{FFFD}').count(), 0);
    assert_no_stop_prefix_leak(&r.steps, &["日本"]);
}

#[test]
fn stop_prefix_at_eof_is_released_not_dropped() {
    // 停止語の接頭辞で終わったまま max_tokens → 保留分は flush で本文に出る。
    let (tok, ids) = vocab_tokenizer(&[b"A", b"hel", b"lo"]);
    let r = run(tok, &ids, ids.len(), &["hello!"]);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed, "Ahello");
}

#[test]
fn stop_completed_inside_token_with_incomplete_tail_is_caught_at_flush() {
    // 停止語 "AB" が、末尾に未完成 UTF-8 を抱えたトークン内で完成する。
    // 通常ステップではトークン全体が保留されるが、終了時 flush で
    // decode_complete_prefix が完成分 "AB" を復元して停止を検出する。
    let mut t2 = b"AB".to_vec();
    t2.push(0xE6); // 「日」の先頭バイト (未完成)
    let (tok, ids) = vocab_tokenizer(&[b"x", &t2]);
    let r = run(tok, &ids, ids.len(), &["AB"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.stop_sequence.as_deref(), Some("AB"));
    assert_eq!(r.streamed, "x");
    assert!(!r.streamed.contains('A'));

    // 不正バイト (0xFF) を抱えたトークンでも、その手前の停止語は flush で検出。
    let mut t2 = b"AB".to_vec();
    t2.push(0xFF);
    let (tok, ids) = vocab_tokenizer(&[b"x", &t2]);
    let r = run(tok, &ids, ids.len(), &["AB"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.streamed, "x");
}

// ---------------------------------------------------------------- 差分 (乱数)

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// 停止語の独立オラクル (増分意味論): 1 トークン = 1 バイトで進め、各ステップで
/// 見えているテキストに停止語が現れた瞬間に、その最も早い出現位置で切り詰める。
/// 停止語は「将来テキストの最も早い位置」ではなく「観測できた最早ステップ」で
/// 決まる (短い停止語が先に完成すればそちらが勝つ)。
fn oracle_truncate(bytes: &[u8], stops: &[&str]) -> (String, bool) {
    let active: Vec<&str> = stops.iter().copied().filter(|s| !s.is_empty()).collect();
    for k in 1..=bytes.len() {
        let visible = expected_terminated(&bytes[..k]);
        let hit = active.iter().filter_map(|s| visible.find(s)).min();
        if let Some(at) = hit {
            return (visible[..at].to_string(), true);
        }
    }
    (expected_terminated(bytes), false)
}

#[test]
fn random_tokenizations_and_stops_match_oracle() {
    // 行頭ラベル (user/assistant/system) と特殊マーカーを偶然作らない文字だけ。
    let alphabet: &[&str] = &[
        "a", "b", "c", "x", "y", "z", " ", "\n", "日", "あ", "😀", "e\u{301}",
    ];
    let mut state = 0x3904_3904_3904_3904u64;
    for case in 0..120 {
        let len = 1 + (xorshift(&mut state) % 10) as usize;
        let mut full = String::new();
        for _ in 0..len {
            full.push_str(alphabet[(xorshift(&mut state) % alphabet.len() as u64) as usize]);
        }
        let bytes = full.as_bytes();
        // 1 バイト = 1 トークン (多バイト文字は複数トークンに分断される)。
        let tokens = byte_tokens(bytes);
        let (tok, ids) = vocab_tokenizer(&tokens);

        // 停止語: テキストの char 境界部分列 (1..=3 文字) を最大 3 個 +
        // 出現しない文字列を 1 個。空文字列も混ぜて無視されることを見る。
        let bounds: Vec<usize> = full.char_indices().map(|(i, _)| i).collect();
        let mut stops: Vec<String> = vec![String::new()];
        for _ in 0..3 {
            if bounds.len() < 2 {
                break;
            }
            let a = (xorshift(&mut state) as usize) % (bounds.len() - 1);
            let b = a + 1 + (xorshift(&mut state) as usize) % (bounds.len() - a - 1).min(3);
            let start = bounds[a];
            let end = bounds[b.min(bounds.len() - 1)];
            if start < end {
                stops.push(full[start..end].to_string());
            }
        }
        stops.push("QQ".to_string());
        let stop_refs: Vec<&str> = stops.iter().map(|s| s.as_str()).collect();

        let r = run(tok, &ids, ids.len(), &stop_refs);
        let (want, hit) = oracle_truncate(bytes, &stop_refs);
        assert_eq!(
            r.streamed, want,
            "case {case}: full={full:?} stops={stops:?}"
        );
        assert_eq!(r.text, want, "case {case}");
        assert_eq!(
            r.stop_reason,
            if hit {
                StopReason::StopSequence
            } else {
                StopReason::MaxTokens
            },
            "case {case}: full={full:?} stops={stops:?}"
        );
        // 停止語そのものが本文へ漏れていない (部分接頭辞は、別の停止語が先に
        // 完成した場合には正当な本文なので、ここでは完全一致だけを見る)。
        for stop in stop_refs.iter().filter(|s| !s.is_empty()) {
            assert!(
                !r.streamed.contains(stop),
                "case {case}: 停止語 {stop:?} が漏れた (streamed={:?})",
                r.streamed
            );
        }
        // 送出は常に最終テキストの接頭辞。
        for s in &r.steps {
            assert!(
                want.starts_with(s.as_str()),
                "case {case}: step {s:?} が {want:?} の接頭辞でない"
            );
        }
    }
}
