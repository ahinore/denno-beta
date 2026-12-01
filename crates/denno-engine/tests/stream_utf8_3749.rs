//! task 3749: ストリーム本文が UTF-8 文字を分断しないことの監査 (CPU only)。
//!
//! 1 トークンが多バイト文字の途中で終わり得る (日本語・絵文字・結合文字)。
//! 5 つの API 形式 (OpenAI chat / OpenAI completions / Anthropic messages /
//! Ollama chat / Ollama generate) はすべて engine の差分コールバック
//! (`step_chat` の `on_delta`) を各形式の SSE / NDJSON 行に包むだけなので、
//! 「delta が常に完成した文字だけ」「delta 連結 = 非ストリーム本文」「終了理由が
//! 一致」を engine 側で固定すれば 5 形式すべてに効く。ここでは各形式の
//! ワイヤ行を実際に組み立てて JSON を往復させ、行のバイト列が UTF-8 であること
//! まで確認する (形式ごとの包み方は crates/denno-server/src/{openai,ollama}.rs と
//! lib.rs の SSE 組み立てに合わせる)。
//!
//! トークン境界をバイト境界から自由にずらすため、語彙は ByteLevel の
//! エスケープ済み文字列で作り、1 トークン = 任意長のバイト列にする
//! (既存の tokenizer_utf8_stream_2487.rs は 1 バイト = 1 トークン)。
//!
//! 参照実装 (非ストリーム本文の契約): 生成バイト列の lossy decode。ただし
//! **末尾が「完成し得るが終端で切れている」UTF-8 列** のときだけその列を落とす
//! (task 3066)。不正バイトは 1 個の U+FFFD として残す (task 3062 と同じ)。
//!
//! CPU-only・外部モデルファイル不要・決定的 (greedy)。

use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, GenParams, StopReason};
use serde_json::{json, Value};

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

/// スクリプト化したトークン列。`pieces[i]` は `ids[i]` の生バイト列。
struct Script {
    /// 語彙 JSON (DennoTokenizer は Clone できないため毎回組み立て直す)。
    tok_json: String,
    ids: Vec<u32>,
    pieces: Vec<Vec<u8>>,
}

/// トークン境界 `cuts` (昇順・len 以下) で `seq` を分割した語彙を作る。
/// 同じチャンクは同じ id を共有する。
fn script_for(seq: &[u8], cuts: &[usize]) -> Script {
    let mut bounds = vec![0usize];
    bounds.extend(cuts.iter().copied().filter(|&c| c < seq.len()));
    bounds.push(seq.len());
    let mut vocab: Vec<(String, u32)> = vec![("P".to_string(), PROMPT_ID)];
    let mut next_id = PROMPT_ID + 1;
    let mut ids = Vec::new();
    let mut pieces = Vec::new();
    for w in bounds.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a == b {
            continue;
        }
        let chunk = &seq[a..b];
        let esc = byte_level_escape(chunk);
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
        pieces.push(chunk.to_vec());
    }
    assert!(
        ids.iter().all(|id| (*id as usize) < 48),
        "ScriptModel の logits 長 (48) を超える id を採番した"
    );
    let mut map = serde_json::Map::new();
    for (t, id) in &vocab {
        map.insert(t.clone(), serde_json::json!(id));
    }
    map.insert("[UNK]".into(), serde_json::json!(UNK_ID));
    let json = json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": true},
        "model": {"type": "WordLevel", "vocab": Value::Object(map),
                  "unk_token": "[UNK]"},
    })
    .to_string();
    DennoTokenizer::from_json_str(&json, None).expect("tokenizer");
    Script {
        tok_json: json,
        ids,
        pieces,
    }
}

/// 1 バイトずつ = 1 トークン。
fn per_byte(seq: &[u8]) -> Script {
    let cuts: Vec<usize> = (1..seq.len()).collect();
    script_for(seq, &cuts)
}

/// 末尾の「完成し得るが終端で切れている」UTF-8 列の開始位置 (task 3062)。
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

/// 非ストリーム本文の契約: 末尾の未完成列だけ落として lossy decode。
fn expected_text(bytes: &[u8]) -> String {
    match trailing_incomplete_start(bytes) {
        Some(cut) => String::from_utf8_lossy(&bytes[..cut]).into_owned(),
        None => String::from_utf8_lossy(bytes).into_owned(),
    }
}

// ---------------------------------------------------------------- 5 API 形式

/// 5 つの API 形式。engine の delta を各形式の行に包む。
#[derive(Clone, Copy, Debug)]
enum Style {
    OpenAiChat,
    OpenAiCompletions,
    Anthropic,
    OllamaChat,
    OllamaGenerate,
}

const STYLES: [Style; 5] = [
    Style::OpenAiChat,
    Style::OpenAiCompletions,
    Style::Anthropic,
    Style::OllamaChat,
    Style::OllamaGenerate,
];

impl Style {
    fn name(self) -> &'static str {
        match self {
            Style::OpenAiChat => "openai.chat",
            Style::OpenAiCompletions => "openai.completions",
            Style::Anthropic => "anthropic.messages",
            Style::OllamaChat => "ollama.chat",
            Style::OllamaGenerate => "ollama.generate",
        }
    }

    /// 本文 delta の 1 行 (SSE は `data: ...\n\n`、NDJSON は `...\n`)。
    fn delta_line(self, text: &str) -> Vec<u8> {
        match self {
            Style::OpenAiChat => sse(json!({
                "id": "chatcmpl-x", "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": text},
                             "finish_reason": Value::Null}],
            })),
            Style::OpenAiCompletions => sse(json!({
                "id": "cmpl-x", "object": "text_completion",
                "choices": [{"index": 0, "text": text,
                             "finish_reason": Value::Null}],
            })),
            Style::Anthropic => {
                let mut out = b"event: content_block_delta\n".to_vec();
                out.extend(sse(json!({
                    "type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": text},
                })));
                out
            }
            Style::OllamaChat => ndjson(json!({
                "model": "m", "message": {"role": "assistant", "content": text},
                "done": false,
            })),
            Style::OllamaGenerate => ndjson(json!({
                "model": "m", "response": text, "done": false,
            })),
        }
    }

    /// 終了行 (finish_reason / stop_reason / done_reason)。
    fn finish_line(self, reason: StopReason) -> Vec<u8> {
        match self {
            Style::OpenAiChat => sse(json!({
                "id": "chatcmpl-x", "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {},
                             "finish_reason": short_reason(reason)}],
            })),
            Style::OpenAiCompletions => sse(json!({
                "id": "cmpl-x", "object": "text_completion",
                "choices": [{"index": 0, "text": "",
                             "finish_reason": short_reason(reason)}],
            })),
            Style::Anthropic => {
                let mut out = b"event: message_delta\n".to_vec();
                out.extend(sse(json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": reason.as_str(), "stop_sequence": Value::Null},
                })));
                out
            }
            Style::OllamaChat => ndjson(json!({
                "model": "m", "message": {"role": "assistant", "content": ""},
                "done": true, "done_reason": short_reason(reason),
            })),
            Style::OllamaGenerate => ndjson(json!({
                "model": "m", "response": "", "done": true,
                "done_reason": short_reason(reason),
            })),
        }
    }

    /// 行のバイト列を UTF-8 として読み、JSON にして本文 delta を取り出す。
    fn parse_delta(self, line: &[u8]) -> String {
        let v = parse_line(self, line);
        let s = match self {
            Style::OpenAiChat => &v["choices"][0]["delta"]["content"],
            Style::OpenAiCompletions => &v["choices"][0]["text"],
            Style::Anthropic => &v["delta"]["text"],
            Style::OllamaChat => &v["message"]["content"],
            Style::OllamaGenerate => &v["response"],
        };
        s.as_str().expect("delta text が文字列でない").to_string()
    }

    /// 終了行から終了理由を取り出す。
    fn parse_finish(self, line: &[u8]) -> String {
        let v = parse_line(self, line);
        let s = match self {
            Style::OpenAiChat | Style::OpenAiCompletions => &v["choices"][0]["finish_reason"],
            Style::Anthropic => &v["delta"]["stop_reason"],
            Style::OllamaChat | Style::OllamaGenerate => &v["done_reason"],
        };
        s.as_str()
            .expect("finish reason が文字列でない")
            .to_string()
    }
}

/// OpenAI / Ollama の終了理由写像 (`max_tokens` だけ `length`)。
fn short_reason(reason: StopReason) -> &'static str {
    match reason {
        StopReason::MaxTokens => "length",
        _ => "stop",
    }
}

fn sse(v: Value) -> Vec<u8> {
    format!("data: {}\n\n", serde_json::to_string(&v).unwrap()).into_bytes()
}

fn ndjson(v: Value) -> Vec<u8> {
    format!("{}\n", serde_json::to_string(&v).unwrap()).into_bytes()
}

/// 行のバイト列が UTF-8 であることを確かめてから JSON 化する。
fn parse_line(style: Style, line: &[u8]) -> Value {
    let s = std::str::from_utf8(line)
        .unwrap_or_else(|e| panic!("{}: 行が UTF-8 でない: {e}", style.name()));
    let payload = match style {
        Style::Anthropic => s
            .strip_prefix("event: content_block_delta\n")
            .or_else(|| s.strip_prefix("event: message_delta\n"))
            .unwrap_or_else(|| panic!("{}: event 行が無い: {s:?}", style.name())),
        _ => s,
    };
    let payload = match payload.strip_prefix("data: ") {
        Some(rest) => rest.trim_end_matches('\n'),
        None => payload.trim_end_matches('\n'),
    };
    serde_json::from_str(payload)
        .unwrap_or_else(|e| panic!("{}: JSON でない {payload:?}: {e}", style.name()))
}

// ---------------------------------------------------------------- engine 実行

struct Run {
    deltas: Vec<String>,
    out_text: String,
    stop_reason: StopReason,
    output_tokens: usize,
}

/// Engine を回して script を生成し、送出 delta と結果を返す。
fn execute(script: &Script, max_tokens: usize, stops: &[&str]) -> Run {
    let model = ScriptModel::new(script.ids.clone(), PROMPT_ID);
    let tok = DennoTokenizer::from_json_str(&script.tok_json, None).expect("tokenizer");
    let mut eng = denno_engine::Engine::from_parts(Box::new(model), tok, "utf8_3749", None);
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
    let mut deltas = Vec::new();
    let mut guard = 0;
    while !eng
        .step_chat(&mut sess, &mut |d| deltas.push(d.to_string()))
        .expect("step_chat")
    {
        guard += 1;
        assert!(guard < 400, "生成が停止しない (max_tokens={max_tokens})");
    }
    eng.release_session(&mut sess);
    let out = sess.into_output();
    Run {
        deltas,
        out_text: out.text,
        stop_reason: out.stop_reason,
        output_tokens: out.output_tokens,
    }
}

/// `step_chat_batch` 経由で同じ script を流す (サーバのスケジューラ経路)。
fn execute_batch(script: &Script, max_tokens: usize, stops: &[&str]) -> Run {
    use std::cell::RefCell;
    let model = ScriptModel::new(script.ids.clone(), PROMPT_ID);
    let tok = DennoTokenizer::from_json_str(&script.tok_json, None).expect("tokenizer");
    let mut eng = denno_engine::Engine::from_parts(Box::new(model), tok, "utf8_3749", None);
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
    // サーバのスケジューラは prefill を step_chat で済ませてから batch に入る
    // (`prefill_done()` を見て振り分ける)。ここでも同じ順序にする。
    assert!(
        !eng.step_chat(&mut sess, &mut |_| {}).expect("prefill"),
        "prefill だけで 1 トークン生成された"
    );
    let deltas: RefCell<Vec<String>> = RefCell::new(Vec::new());
    let mut guard = 0;
    loop {
        let done = {
            let f: Box<dyn FnMut(&str) + '_> =
                Box::new(|d: &str| deltas.borrow_mut().push(d.to_string()));
            let mut batch = [&mut sess];
            let mut cbs = [f];
            eng.step_chat_batch(&mut batch, &mut cbs)
                .expect("step_chat_batch")[0]
        };
        if done {
            break;
        }
        guard += 1;
        assert!(guard < 400, "生成が停止しない (max_tokens={max_tokens})");
    }
    eng.release_session(&mut sess);
    let out = sess.into_output();
    Run {
        deltas: deltas.into_inner(),
        out_text: out.text,
        stop_reason: out.stop_reason,
        output_tokens: out.output_tokens,
    }
}

// ---------------------------------------------------------------- 検証

/// 全形式で「delta 行が UTF-8」「JSON 往復で本文不変」「連結 = 非ストリーム本文」
/// 「終了理由一致」を検証する。`want_reason` は engine の停止理由。
fn check(script: &Script, max_tokens: usize, stops: &[&str], want_reason: StopReason) {
    let run = execute(script, max_tokens, stops);
    verify(script, &run, stops, want_reason);
}

/// `step_chat_batch` (スケジューラ経路) でも同じ不変条件を検証する。
fn check_batch(script: &Script, max_tokens: usize, stops: &[&str], want_reason: StopReason) {
    let run = execute_batch(script, max_tokens, stops);
    verify(script, &run, stops, want_reason);
}

fn verify(script: &Script, run: &Run, stops: &[&str], want_reason: StopReason) {
    // 生成されたトークン数 (EOS を含む)。EOS は末尾にだけ現れる。
    let n = run.output_tokens;
    let n_content = if n > 0 && script.ids[n - 1] == MODEL_EOS {
        n - 1
    } else {
        n
    };
    let gen_bytes: Vec<u8> = script.pieces[..n_content].concat();

    // 非ストリーム本文の契約 (停止語があるときは最初の一致で切る)。
    let full = expected_text(&gen_bytes);
    let want = match stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| full.find(s))
        .min()
    {
        Some(i) => full[..i].to_string(),
        None => full,
    };
    assert_eq!(
        run.out_text, want,
        "非ストリーム本文が契約と違う: pieces={:?} stops={stops:?}",
        script.pieces
    );
    assert_eq!(
        run.stop_reason, want_reason,
        "stop_reason が違う: pieces={:?} stops={stops:?}",
        script.pieces
    );

    for style in STYLES {
        let mut joined = String::new();
        let mut prev = 0usize;
        for (k, d) in run.deltas.iter().enumerate() {
            let line = style.delta_line(d);
            assert!(
                std::str::from_utf8(&line).is_ok(),
                "{}: delta 行が UTF-8 でない (step {k})",
                style.name()
            );
            let back = style.parse_delta(&line);
            assert_eq!(
                &back,
                d,
                "{}: JSON 往復で delta が変わった (step {k})",
                style.name()
            );
            joined.push_str(&back);
            assert!(
                want.starts_with(joined.as_str()),
                "{}: step {k} の累積送出 {joined:?} が最終 {want:?} の接頭辞でない",
                style.name()
            );
            assert!(
                joined.len() >= prev,
                "{}: step {k} で送出が巻き戻った",
                style.name()
            );
            prev = joined.len();
        }
        assert_eq!(
            joined.as_bytes(),
            run.out_text.as_bytes(),
            "{}: delta 連結が非ストリーム本文とバイト不一致 (pieces={:?})",
            style.name(),
            script.pieces
        );

        let fline = style.finish_line(run.stop_reason);
        assert!(
            std::str::from_utf8(&fline).is_ok(),
            "{}: 終了行が UTF-8 でない",
            style.name()
        );
        let got = style.parse_finish(&fline);
        let expect = match style {
            Style::Anthropic => run.stop_reason.as_str().to_string(),
            _ => short_reason(run.stop_reason).to_string(),
        };
        assert_eq!(got, expect, "{}: 終了理由が違う", style.name());
    }

    // 停止語がある場合、本文に停止語が残っていないこと。
    for s in stops.iter().filter(|s| !s.is_empty()) {
        assert!(
            !run.out_text.contains(s),
            "停止語 {s:?} が本文に残った: {:?}",
            run.out_text
        );
    }
}

// ---------------------------------------------------------------- 2 バイト文字

#[test]
fn two_byte_chars_split_at_every_position() {
    // é = C3 A9 / ñ = C3 B1
    for s in ["é", "ñ", "aé", "éa"] {
        let bytes = s.as_bytes();
        for cut in 1..bytes.len() {
            let script = script_for(bytes, &[cut]);
            check(&script, script.ids.len(), &[], StopReason::MaxTokens);
        }
        // 1 バイトずつ = 何度も分割が続く
        let script = per_byte(bytes);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
}

// ---------------------------------------------------------------- 3 バイト文字

#[test]
fn three_byte_chars_split_at_every_position() {
    // あ = E3 81 82 / 日 = E6 97 A5 / 語 = E8 AA 9E
    for s in ["あ", "日", "語", "あ日語"] {
        let bytes = s.as_bytes();
        for cut in 1..bytes.len() {
            let script = script_for(bytes, &[cut]);
            check(&script, script.ids.len(), &[], StopReason::MaxTokens);
        }
        let script = per_byte(bytes);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
}

#[test]
fn three_byte_char_crosses_many_tokens() {
    // 2 バイト + 1 バイト、1 バイト + 2 バイト、1+1+1 の各分割。
    let s = "日本語".as_bytes();
    for cuts in [
        vec![2, 4],
        vec![1, 3, 5],
        vec![1, 2, 4, 5],
        vec![2, 3, 5, 7],
        vec![4, 5],
    ] {
        let script = script_for(s, &cuts);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
}

// ---------------------------------------------------------------- 4 バイト絵文字

#[test]
fn four_byte_emoji_split_at_every_position() {
    // 😀 = F0 9F 98 80 / 🎉 = F0 9F 8E 89
    for s in ["😀", "🎉", "z😀", "😀z"] {
        let bytes = s.as_bytes();
        for cut in 1..bytes.len() {
            let script = script_for(bytes, &[cut]);
            check(&script, script.ids.len(), &[], StopReason::MaxTokens);
        }
        let script = per_byte(bytes);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
}

#[test]
fn several_splits_in_a_row() {
    // 4 バイト文字を 1 バイトずつ = 3 連続の分割。その後に別の多バイト文字。
    let s = "😀あ日é".as_bytes();
    let script = per_byte(s);
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);

    // 2 バイトずつ。3 バイト文字と 4 バイト文字の境界がずれ続ける。
    let cuts: Vec<usize> = (2..s.len()).step_by(2).collect();
    let script = script_for(s, &cuts);
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
}

// ---------------------------------------------------------------- 無効バイト

#[test]
fn invalid_bytes_become_one_replacement_char_and_are_consistent() {
    // 0xFF は単独で不正。1 個の U+FFFD に潰れる (bulk decode と同じ)。
    let script = per_byte(b"z\xFFb");
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    let run = execute(&script, script.ids.len(), &[]);
    assert_eq!(run.out_text, "z\u{FFFD}b");
    assert_eq!(run.out_text.matches('\u{FFFD}').count(), 1);

    // 孤立した継続バイト 0x81 も 1 個の U+FFFD。
    let script = per_byte(b"a\x81b");
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);

    // 3 バイト文字の途中に不正バイト: E5 b は 1 個の U+FFFD + 'b'。
    let script = per_byte(b"\xE5b");
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    let run = execute(&script, script.ids.len(), &[]);
    assert_eq!(run.out_text, "\u{FFFD}b");

    // 不正バイトを含む 1 トークン (1 バイト区切りでない) でも同じ規則。
    let script = script_for(b"z\xFFb", &[2]);
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
}

// ---------------------------------------------------------------- 終了境界

#[test]
fn eos_right_after_partial_character_drops_only_the_partial() {
    // 「あ」の 1・2 バイト目で EOS。未完成分は本文に出ない。
    for cut in 1..3 {
        let bytes = "あ".as_bytes();
        let mut script = per_byte(&bytes[..cut]);
        script.ids.push(MODEL_EOS);
        script.pieces.push(Vec::new());
        check(&script, script.ids.len(), &[], StopReason::EndTurn);
    }
    // 完成文字 + 未完成分: 完成分だけ残る。
    let mut script = per_byte(b"z\xE3\x81");
    script.ids.push(MODEL_EOS);
    script.pieces.push(Vec::new());
    check(&script, script.ids.len(), &[], StopReason::EndTurn);
    let run = execute(&script, script.ids.len(), &[]);
    assert_eq!(run.out_text, "z");
}

#[test]
fn max_tokens_right_after_partial_character_drops_only_the_partial() {
    let bytes = "日".as_bytes();
    for cut in 1..3 {
        let script = per_byte(&bytes[..cut]);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
    for cut in 1..4 {
        let script = script_for("😀".as_bytes(), &[cut]);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
    // 直前の完成文字は残る。
    let script = per_byte(b"z\xE6\x97");
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    let run = execute(&script, script.ids.len(), &[]);
    assert_eq!(run.out_text, "z");
}

// ---------------------------------------------------------------- 停止語

#[test]
fn stop_string_that_starts_inside_a_multibyte_char() {
    // 本文 "あい" の「い」を停止語にする。「あ」は 2 トークンに割り、
    // 停止語の 1 文字目もトークン境界の直後 (文字の途中ではない) に置く。
    // 停止語の判定は文字列 (char 境界) で行われ、途中バイトは漏れない。
    let s = "あい".as_bytes();
    let script = script_for(s, &[2]); // あ = [0..2), [2..3) に割れる
    let run = execute(&script, script.ids.len(), &["い"]);
    assert_eq!(run.stop_reason, StopReason::StopSequence);
    assert_eq!(run.out_text, "あ");

    // 停止語の末尾の文字がトークン境界で分断される場合 (「い」が 1+1 バイト)。
    let script = script_for(s, &[2, 4]);
    let run = execute(&script, script.ids.len(), &["い"]);
    assert_eq!(run.stop_reason, StopReason::StopSequence);
    assert_eq!(run.out_text, "あ");
}

#[test]
fn stop_string_ending_at_a_partially_generated_character() {
    // 停止語 "天気" を生成途中で EOS。接頭辞 "天" だけ生成された状態で
    // 止まっても、holdback は解放され本文に "天" が残る (停止語は残らない)。
    let mut script = per_byte("天".as_bytes());
    script.ids.push(MODEL_EOS);
    script.pieces.push(Vec::new());
    let run = execute(&script, script.ids.len(), &["天気"]);
    assert_eq!(run.stop_reason, StopReason::EndTurn);
    assert_eq!(run.out_text, "天");

    // "天" の 2 バイト目で EOS → 未完成列は落ち、本文は空。
    let mut script = per_byte(&"天".as_bytes()[..2]);
    script.ids.push(MODEL_EOS);
    script.pieces.push(Vec::new());
    let run = execute(&script, script.ids.len(), &["天気"]);
    assert_eq!(run.stop_reason, StopReason::EndTurn);
    assert_eq!(run.out_text, "");
}

#[test]
fn stop_string_match_after_a_split_multibyte_char() {
    // "天気" の「気」が 1+1+1 バイトに割れても、完成した時点で停止する。
    let s = "天気".as_bytes();
    let script = per_byte(s);
    let run = execute(&script, script.ids.len(), &["天気"]);
    assert_eq!(run.stop_reason, StopReason::StopSequence);
    assert_eq!(run.out_text, "");
    assert_eq!(run.deltas.concat(), "");

    // 手前の本文は残り、停止語は 1 バイトも漏れない。
    let s = "今日は天気".as_bytes();
    let script = per_byte(s);
    let run = execute(&script, script.ids.len(), &["天気"]);
    assert_eq!(run.stop_reason, StopReason::StopSequence);
    assert_eq!(run.out_text, "今日は");
    assert!(run.deltas.iter().all(|d| !d.contains('天')));
}

// ---------------------------------------------------------------- ZWJ 絵文字

#[test]
fn zwj_emoji_sequences_are_preserved_across_token_boundaries() {
    // 👨‍👩‍👧 = 👨(4) + ZWJ(3) + 👩(4) + ZWJ(3) + 👧(4) の 18 バイト。
    let s = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
    let script = per_byte(s.as_bytes());
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    let run = execute(&script, script.ids.len(), &[]);
    assert_eq!(run.out_text, s);
    assert_eq!(run.out_text.matches('\u{200D}').count(), 2);

    // 肌の色 (絵文字修飾子) 付き。
    let s = "\u{1F44D}\u{1F3FD}";
    let script = per_byte(s.as_bytes());
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);

    // 2 バイトずつ = 4 バイト文字と ZWJ の境界がずれる。
    let s = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
    let cuts: Vec<usize> = (2..s.len()).step_by(2).collect();
    let script = script_for(s.as_bytes(), &cuts);
    check(&script, script.ids.len(), &[], StopReason::MaxTokens);
}

// ---------------------------------------------------------------- 結合文字

#[test]
fn combining_marks_are_not_split_from_their_base() {
    for s in ["e\u{301}", "\u{3042}\u{3099}", "z\u{301}\u{308}b"] {
        let script = per_byte(s.as_bytes());
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
}

// ---------------------------------------------------------------- 全切り位置

#[test]
fn every_cut_matches_the_contract_for_every_script() {
    // 2/3/4 バイト文字・ZWJ・無効バイト・本物 U+FFFD を混ぜた列を、
    // すべての 1 箇所分割で確認する。
    let seqs: [&[u8]; 6] = [
        "あ日!".as_bytes(),
        "😀".as_bytes(),
        "e\u{301}z".as_bytes(),
        "\u{1F468}\u{200D}\u{1F469}".as_bytes(),
        b"z\xFFb",
        "\u{FFFD}b".as_bytes(),
    ];
    for seq in seqs {
        for cut in 1..seq.len() {
            let script = script_for(seq, &[cut]);
            check(&script, script.ids.len(), &[], StopReason::MaxTokens);
        }
    }
}

// ---------------------------------------------------------------- 乱数分割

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
fn random_chunkings_match_the_contract() {
    // 多バイト文字の部品・不正バイト・本物 U+FFFD を混ぜ、トークン長も 1..4 で
    // ばらけさせる (1 トークンが文字の途中で終わる状況を無数に作る)。
    let alphabet: &[u8] = b"0123456789 !?.,;:-_+*/()[]\
        \xE3\x81\x82\xE6\x97\xA5\xE8\xAA\x9E\xF0\x9F\x98\x80\xFF\x81\xCC\xEF\xBF\xBD";
    let mut state = 0x3749_3749_3749_3749u64;
    for case in 0..200 {
        let len = 1 + (xorshift(&mut state) % 14) as usize;
        let seq: Vec<u8> = (0..len)
            .map(|_| alphabet[(xorshift(&mut state) % alphabet.len() as u64) as usize])
            .collect();
        let mut cuts = Vec::new();
        let mut i = 0usize;
        while i < seq.len() {
            i += 1 + (xorshift(&mut state) % 4) as usize;
            if i < seq.len() {
                cuts.push(i);
            }
        }
        let script = script_for(&seq, &cuts);
        check(&script, script.ids.len(), &[], StopReason::MaxTokens);
        assert_eq!(
            execute(&script, script.ids.len(), &[]).out_text,
            expected_text(&seq),
            "case {case}: {seq:?} cuts={cuts:?}"
        );
    }
}

#[test]
fn batch_path_holds_back_incomplete_utf8_like_single_step() {
    // サーバのスケジューラは step_chat_batch を通る。代表ケースで同じ契約。
    let cases: [&[u8]; 5] = [
        "あ日".as_bytes(),
        "😀".as_bytes(),
        "\u{1F468}\u{200D}\u{1F469}".as_bytes(),
        b"z\xFFb",
        "é".as_bytes(),
    ];
    for seq in cases {
        for cut in 1..seq.len() {
            let script = script_for(seq, &[cut]);
            check_batch(&script, script.ids.len(), &[], StopReason::MaxTokens);
        }
        let script = per_byte(seq);
        check_batch(&script, script.ids.len(), &[], StopReason::MaxTokens);
    }
    // EOS / 停止語も batch 経路で確認する。
    let mut script = per_byte("あ".as_bytes());
    script.ids.push(MODEL_EOS);
    script.pieces.push(Vec::new());
    check_batch(&script, script.ids.len(), &[], StopReason::EndTurn);
    let script = per_byte("今日は天気".as_bytes());
    check_batch(
        &script,
        script.ids.len(),
        &["天気"],
        StopReason::StopSequence,
    );
}

#[test]
fn stop_completed_before_a_partial_tail_is_honored_at_termination() {
    // 1 トークン = "あ" + 「日」の 1 バイト目。停止語 "あ" はそのトークンの
    // 途中で完成している。末尾が未完成 UTF-8 というだけでトークン全体を
    // 保留すると、EOS / max_tokens の解放時に停止語の判定が走らず本文へ漏れる。
    let seq = &"あ日".as_bytes()[..4]; // E3 81 82 E6
    let script = script_for(seq, &[4]);
    let r = execute(&script, script.ids.len(), &["あ"]);
    assert_eq!(
        r.stop_reason,
        StopReason::StopSequence,
        "停止語を見落とした"
    );
    assert_eq!(r.out_text, "");
    assert_eq!(r.deltas.concat(), "");

    // max_tokens でも同じ (生成終了時の解放経路)。
    let r = execute(&script, 1, &["あ"]);
    assert_eq!(
        r.stop_reason,
        StopReason::StopSequence,
        "停止語を見落とした"
    );
    assert_eq!(r.out_text, "");

    // EOS でも同じ (生成終了時の解放経路)。
    let mut script = script_for(&"あ日".as_bytes()[..4], &[4]);
    script.ids.push(MODEL_EOS);
    script.pieces.push(Vec::new());
    let r = execute(&script, script.ids.len(), &["あ"]);
    assert_eq!(
        r.stop_reason,
        StopReason::StopSequence,
        "停止語を見落とした"
    );
    assert_eq!(r.out_text, "");

    // 停止語が無ければ、完成している "あ" は EOS で解放される。
    let r = execute(&script, script.ids.len(), &[]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.out_text, "あ");
}

#[test]
fn stop_string_ending_at_a_split_multibyte_char() {
    // 停止語 "本" (E6 9C AC) 自体がトークン境界で 1+2 バイトに分断される。
    let seq = "日本".as_bytes(); // 日 = E6 97 A5 / 本 = E6 9C AC
    let script = script_for(seq, &[4, 5]); // 日+E6 | 9C | AC
    let r = execute(&script, script.ids.len(), &["本"]);
    assert_eq!(r.stop_reason, StopReason::StopSequence);
    assert_eq!(r.out_text, "日");
    assert!(r.deltas.concat().ends_with('日'));

    // 「本」の 1 バイト目で EOS → 未完成なので停止語は成立せず、日 だけが残る。
    let mut script = script_for(&seq[..4], &[4]); // 日+E6
    script.ids.push(MODEL_EOS);
    script.pieces.push(Vec::new());
    let r = execute(&script, script.ids.len(), &["本"]);
    assert_eq!(r.stop_reason, StopReason::EndTurn);
    assert_eq!(r.out_text, "日");
    assert!(!r.out_text.contains('\u{FFFD}'));
}
