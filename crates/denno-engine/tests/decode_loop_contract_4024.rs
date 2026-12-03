//! task 4024: decode ループの停止条件 (EOS / max_tokens / stop sequence) の契約固定。
//!
//! 対象は `Engine::step_chat` (逐次) と `Engine::step_chat_batch` (バッチ) の
//! 停止判定。すべて CPU のみ・モデルファイル不要 (`ScriptModel` 相当の
//! インメモリ決定論モデル + テスト用トークナイザ)。生成は greedy
//! (temperature 0) で完全に決定的。
//!
//! 固定する不変条件:
//! 1. 最初の生成トークンが EOS なら可視トークン 0・`EndTurn`・`stop_sequence` なし
//!    (EOS 自体は `output_tokens` に 1 個として数える既存会計は変えない)。
//! 2. `max_tokens = 1` / `max_tokens = N` はちょうど N 個で停止し `MaxTokens`。
//! 3. EOS が `max_tokens` ちょうどのトークンで出たら EOS が勝つ (`EndTurn`)。
//! 4. 複数の EOS トークン ID (主 EOS + 副 EOT) のどちらでも本文に出さず停止する。
//! 5. stop sequence が `max_tokens` 境界と同じステップで完成したら stop sequence が
//!    勝つ (`StopSequence`)。EOS まで到達しない長い生成は `max_tokens` で厳密に止まる。
//! 6. 逐次経路とバッチ経路で同じ停止結果になる。
//!
//! `src/` の数値経路・既定値には触れない。

use anyhow::Result;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams, StopReason};

/// `TOOL_VOCAB` の "eos" トークン ID。
const EOS: u32 = 12;

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn greedy(max_tokens: usize, stops: &[&str]) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        stop_sequences: stops.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

/// 固定語彙に無い piece を出現順 (重複除去) で返す。
fn extras(pieces: &[&str]) -> Vec<String> {
    let mut extra: Vec<String> = Vec::new();
    for p in pieces {
        if TOOL_VOCAB.iter().any(|(t, _)| t == p) {
            continue;
        }
        if !extra.iter().any(|e| e == p) {
            extra.push((*p).to_string());
        }
    }
    extra
}

fn piece_id(extra: &[String], p: &str) -> u32 {
    if let Some((_, id)) = TOOL_VOCAB.iter().find(|(t, _)| *t == p) {
        return *id;
    }
    let mut next = 40u32;
    for e in extra {
        if e == p {
            return next;
        }
        next += 1;
    }
    panic!("vocab missing: {p}");
}

/// `eos_ids()` を差し替えられる固定トークン列モデル (複数 EOS ID 用)。
struct MultiEosModel {
    script: Vec<u32>,
    eos: Vec<u32>,
    calls: usize,
}

impl MultiEosModel {
    fn new(script: Vec<u32>, eos: Vec<u32>) -> Self {
        Self {
            script,
            eos,
            calls: 0,
        }
    }
}

impl Model for MultiEosModel {
    fn context(&self) -> usize {
        64
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.script.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; 48];
        if let Some(t) = self.script.get(idx) {
            logits[*t as usize] = 5.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 64)
    }
}

fn engine_for(ids: &[u32], extra: &[String], eos: Option<Vec<u32>>) -> Engine {
    let refs: Vec<&str> = extra.iter().map(String::as_str).collect();
    let tok = tool_tokenizer_with(&refs).expect("tokenizer");
    let model: Box<dyn Model> = match eos {
        Some(e) => Box::new(MultiEosModel::new(ids.to_vec(), e)),
        None => Box::new(ScriptModel::new(ids.to_vec(), 0)),
    };
    Engine::from_parts(model, tok, "decode4024", None)
}

/// piece 列を greedy で 1 セッション回し、出力と送出 delta を返す。
fn run_pieces(
    pieces: &[&str],
    stops: &[&str],
    max_tokens: usize,
    eos: Option<Vec<u32>>,
) -> (ChatOutput, Vec<String>) {
    let extra = extras(pieces);
    let ids: Vec<u32> = pieces.iter().map(|p| piece_id(&extra, p)).collect();
    let mut e = engine_for(&ids, &extra, eos);
    let params = greedy(max_tokens, stops);
    let mut sess = e
        .begin_chat(None, &msgs("t0"), &params)
        .expect("begin_chat");
    e.install_session(&mut sess).expect("install_session");
    let mut deltas: Vec<String> = Vec::new();
    while !e
        .step_chat(&mut sess, &mut |d: &str| deltas.push(d.to_string()))
        .expect("step_chat")
    {}
    e.release_session(&mut sess);
    (sess.into_output(), deltas)
}

/// 同じ piece 列を batch 経路 (`step_chat_batch`) で 1 セッション回す。
fn run_pieces_batch(
    pieces: &[&str],
    stops: &[&str],
    max_tokens: usize,
) -> (ChatOutput, Vec<String>) {
    let extra = extras(pieces);
    let ids: Vec<u32> = pieces.iter().map(|p| piece_id(&extra, p)).collect();
    let mut e = engine_for(&ids, &extra, None);
    let params = greedy(max_tokens, stops);
    let mut sess = e
        .begin_chat(None, &msgs("t0"), &params)
        .expect("begin_chat");
    e.install_session(&mut sess).expect("install_session");
    // scheduler と同じ分担: prefill は step_chat、decode は step_chat_batch。
    while !sess.prefill_done() {
        assert!(!e.step_chat(&mut sess, &mut |_| {}).expect("prefill step"));
    }
    let mut deltas: Vec<String> = Vec::new();
    loop {
        let mut collected: Vec<String> = Vec::new();
        let done = {
            let cb = Box::new(|d: &str| collected.push(d.to_string()));
            let mut batch: Vec<&mut denno_engine::ChatSession> = vec![&mut sess];
            let mut cbs: Vec<Box<dyn FnMut(&str) + '_>> = vec![cb];
            e.step_chat_batch(&mut batch, &mut cbs)
                .expect("step_chat_batch")[0]
        };
        deltas.extend(collected);
        if done {
            break;
        }
    }
    e.release_session(&mut sess);
    (sess.into_output(), deltas)
}

// ---------------------------------------------------------------------------
// 1. 最初のトークンが EOS
// ---------------------------------------------------------------------------

#[test]
fn immediate_eos_on_first_token_is_clean_stop() {
    let (out, deltas) = run_pieces(&["eos"], &[], 16, None);
    assert_eq!(out.text, "", "EOS が本文に漏れた: {:?}", out.text);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
    assert_eq!(
        out.output_tokens, 1,
        "EOS 自体は 1 トークンとして数える既存会計"
    );
    assert!(deltas.is_empty(), "deltas = {deltas:?}");
}

#[test]
fn immediate_eos_with_max_tokens_one_is_end_turn_not_length() {
    let (out, deltas) = run_pieces(&["eos"], &[], 1, None);
    assert_eq!(out.text, "");
    assert_eq!(
        out.stop_reason,
        StopReason::EndTurn,
        "EOS が max_tokens より優先"
    );
    assert_eq!(out.stop_sequence, None);
    assert_eq!(out.output_tokens, 1);
    assert!(deltas.is_empty());
}

// ---------------------------------------------------------------------------
// 2. max_tokens = 1 / N
// ---------------------------------------------------------------------------

#[test]
fn max_tokens_one_stops_after_exactly_one_visible_token() {
    let (out, deltas) = run_pieces(&["Hello", "World", "eos"], &[], 1, None);
    assert_eq!(out.text, "Hello");
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 1);
    assert_eq!(deltas.concat(), out.text);
}

#[test]
fn max_tokens_n_stops_after_exactly_n_visible_tokens() {
    let (out, deltas) = run_pieces(&["Hello", "World", "Again", "eos"], &[], 3, None);
    assert_eq!(out.text, "HelloWorldAgain");
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 3);
    assert_eq!(deltas.concat(), out.text);
}

#[test]
fn max_tokens_zero_generates_nothing_and_reports_max_tokens() {
    let (out, deltas) = run_pieces(&["Hello", "eos"], &[], 0, None);
    assert_eq!(out.text, "");
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(out.output_tokens, 0);
    assert!(deltas.is_empty());
}

// ---------------------------------------------------------------------------
// 3. EOS が max_tokens ちょうどのトークン
// ---------------------------------------------------------------------------

#[test]
fn eos_on_exact_max_tokens_token_wins_tiebreak() {
    // 3 トークン目 (max_tokens ちょうど) が EOS。EOS 判定が max_tokens 判定より先。
    let (out, deltas) = run_pieces(&["Hello", "World", "eos"], &[], 3, None);
    assert_eq!(out.text, "HelloWorld", "EOS は本文に出ない");
    assert_eq!(
        out.stop_reason,
        StopReason::EndTurn,
        "EOS が max_tokens に勝つ"
    );
    assert_eq!(out.stop_sequence, None);
    assert_eq!(out.output_tokens, 3);
    assert_eq!(deltas.concat(), out.text);
}

#[test]
fn eos_on_exact_max_tokens_token_is_deterministic_across_runs() {
    let a = run_pieces(&["Hello", "World", "eos"], &[], 3, None).0;
    let b = run_pieces(&["Hello", "World", "eos"], &[], 3, None).0;
    assert_eq!(a.text, b.text);
    assert_eq!(a.stop_reason, b.stop_reason);
    assert_eq!(a.stop_sequence, b.stop_sequence);
    assert_eq!(a.output_tokens, b.output_tokens);
}

// ---------------------------------------------------------------------------
// 4. 複数 EOS トークン ID
// ---------------------------------------------------------------------------

#[test]
fn secondary_eos_id_stops_without_emitting_raw_text() {
    // 副 EOT id 14 (piece "<") を EOS 集合に含める。
    let extra = extras(&["Hello"]);
    let ids = vec![piece_id(&extra, "Hello"), 14u32];
    let mut e = engine_for(&ids, &extra, Some(vec![EOS, 14]));
    let params = greedy(8, &[]);
    let mut sess = e
        .begin_chat(None, &msgs("t0"), &params)
        .expect("begin_chat");
    e.install_session(&mut sess).expect("install_session");
    let mut deltas: Vec<String> = Vec::new();
    while !e
        .step_chat(&mut sess, &mut |d: &str| deltas.push(d.to_string()))
        .expect("step_chat")
    {}
    e.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(
        out.text, "Hello",
        "副 EOS の生テキストが漏れた: {:?}",
        out.text
    );
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
    assert_eq!(out.output_tokens, 2);
    assert_eq!(deltas.concat(), "Hello");
}

#[test]
fn both_eos_ids_stop_cleanly_and_identically() {
    let extra = extras(&["Hello"]);
    let hello = piece_id(&extra, "Hello");

    let mut results = Vec::new();
    for eos_id in [EOS, 14u32] {
        let ids = vec![hello, eos_id];
        let mut e = engine_for(&ids, &extra, Some(vec![EOS, 14]));
        let params = greedy(8, &[]);
        let mut sess = e
            .begin_chat(None, &msgs("t0"), &params)
            .expect("begin_chat");
        e.install_session(&mut sess).expect("install_session");
        while !e.step_chat(&mut sess, &mut |_| {}).expect("step_chat") {}
        e.release_session(&mut sess);
        results.push(sess.into_output());
    }
    for out in &results {
        assert_eq!(out.text, "Hello");
        assert_eq!(out.stop_reason, StopReason::EndTurn);
        assert_eq!(out.stop_sequence, None);
    }
    assert_eq!(results[0].text, results[1].text);
    assert_eq!(results[0].output_tokens, results[1].output_tokens);
}

// ---------------------------------------------------------------------------
// 5. stop sequence と max_tokens / EOS の競合
// ---------------------------------------------------------------------------

#[test]
fn stop_sequence_completed_on_exact_max_tokens_token_wins() {
    let (out, deltas) = run_pieces(&["Hello", "STOP", "eos"], &["STOP"], 2, None);
    assert_eq!(
        out.text, "Hello",
        "stop 文字列が本文に漏れた: {:?}",
        out.text
    );
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("STOP"));
    assert_eq!(deltas.concat(), "Hello");
}

#[test]
fn stop_sequence_before_eos_wins_over_end_turn() {
    // stop 文字列は EOS の手前で完成する。EOS まで走らず StopSequence。
    let (out, deltas) = run_pieces(&["Hello", "STOP", "World", "eos"], &["STOP"], 8, None);
    assert_eq!(out.text, "Hello");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("STOP"));
    assert_eq!(deltas.concat(), "Hello");
}

#[test]
fn long_generation_without_eos_stops_strictly_at_max_tokens() {
    let pieces = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8"];
    let (out, deltas) = run_pieces(&pieces, &[], 5, None);
    assert_eq!(out.text, "a1a2a3a4a5");
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(
        out.output_tokens, 5,
        "max_tokens を 1 個でも超えた/下回った"
    );
    assert_eq!(deltas.concat(), out.text);
}

// ---------------------------------------------------------------------------
// 6. 逐次とバッチの一致
// ---------------------------------------------------------------------------

#[test]
fn batch_path_matches_sequential_for_eos_at_max_boundary() {
    let pieces = ["Hello", "World", "eos"];
    let seq = run_pieces(&pieces, &[], 3, None).0;
    let bat = run_pieces_batch(&pieces, &[], 3).0;
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.stop_reason, seq.stop_reason);
    assert_eq!(bat.stop_sequence, seq.stop_sequence);
    assert_eq!(bat.output_tokens, seq.output_tokens);
    assert_eq!(bat.stop_reason, StopReason::EndTurn);
}

#[test]
fn batch_path_matches_sequential_for_max_tokens_cutoff() {
    let pieces = ["Hello", "World", "Again", "eos"];
    let seq = run_pieces(&pieces, &[], 2, None).0;
    let bat = run_pieces_batch(&pieces, &[], 2).0;
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.stop_reason, seq.stop_reason);
    assert_eq!(bat.output_tokens, seq.output_tokens);
    assert_eq!(bat.stop_reason, StopReason::MaxTokens);
}

#[test]
fn batch_path_matches_sequential_for_stop_sequence_at_max_boundary() {
    let pieces = ["Hello", "STOP", "eos"];
    let seq = run_pieces(&pieces, &["STOP"], 2, None).0;
    let bat = run_pieces_batch(&pieces, &["STOP"], 2).0;
    assert_eq!(bat.text, seq.text);
    assert_eq!(bat.stop_reason, seq.stop_reason);
    assert_eq!(bat.stop_sequence, seq.stop_sequence);
    assert_eq!(bat.output_tokens, seq.output_tokens);
    assert_eq!(bat.stop_reason, StopReason::StopSequence);
    assert_eq!(bat.stop_sequence.as_deref(), Some("STOP"));
}
