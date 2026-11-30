//! task 3277: engine の停止条件の相互作用監査 (CPU-only)。
//!
//! 対象: 停止トークン ID (= `Model::eos_ids()` の EOS 集合) とクライアント指定
//! stop 文字列が同時に有効なときの評価順・空文字列・重複・トークン境界をまたぐ
//! stop 文字列・prefix holdback の解放。
//!
//! すべて `testutil` のダミーモデル / トークナイザで完結し、GPU・ネットワーク・
//! 外部モデルファイルを使わない。生成は greedy (temperature 0) で決定的。

use anyhow::Result;
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{tool_tokenizer_with, ScriptModel, TOOL_VOCAB};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams, StopReason};

/// TOOL_VOCAB / 追加語彙の "eos" トークン id。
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

/// piece 列のうち固定語彙に無いものを出現順 (重複除去) で返す。
/// `tool_tokenizer_with` は 40 以降をこの順に割り当てる。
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

/// 固定 EOS (id 12) の `ScriptModel` で 1 セッションを回し、
/// 出力と送出 delta 列を返す。
fn run_pieces(pieces: &[&str], stops: &[&str], max_tokens: usize) -> (ChatOutput, Vec<String>) {
    let extra = extras(pieces);
    let ids: Vec<u32> = pieces.iter().map(|p| piece_id(&extra, p)).collect();
    run_ids(&ids, &extra, stops, max_tokens, None)
}

/// `eos_ids` を差し替えられるスクリプトモデル (複数停止トークン ID の監査用)。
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

fn run_ids(
    ids: &[u32],
    extra: &[String],
    stops: &[&str],
    max_tokens: usize,
    eos: Option<Vec<u32>>,
) -> (ChatOutput, Vec<String>) {
    let refs: Vec<&str> = extra.iter().map(String::as_str).collect();
    let tok = tool_tokenizer_with(&refs).expect("tokenizer");
    let model: Box<dyn Model> = match eos {
        Some(e) => Box::new(MultiEosModel::new(ids.to_vec(), e)),
        None => Box::new(ScriptModel::new(ids.to_vec(), 0)),
    };
    let mut e = Engine::from_parts(model, tok, "stop3277", None);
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

// ============================================ EOS (停止トークン ID) 単独

/// stop 文字列が一切現れなければ EOS で EndTurn。stop 指定は理由を変えない。
#[test]
fn eos_wins_when_no_stop_string_appears() {
    let (out, deltas) = run_pieces(&["Hello", "Ċ", "World", "eos"], &["ZZZ", "###"], 16);
    assert_eq!(out.text, "Hello\nWorld");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
    assert_eq!(deltas.concat(), out.text, "deltas と text がずれた");
}

/// 複数の停止トークン ID のうち「主でない」ID でも EndTurn になる。
#[test]
fn secondary_eos_id_stops_generation() {
    let extra = extras(&["E", "N"]);
    let ids = vec![piece_id(&extra, "E"), piece_id(&extra, "N"), 14u32]; // 2 番目の EOS id
    let (out, deltas) = run_ids(&ids, &extra, &[], 16, Some(vec![EOS, 14]));
    assert_eq!(out.text, "EN");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
    assert_eq!(deltas.concat(), "EN");
}

// ============================================ stop 文字列と EOS の併用

/// stop 文字列が EOS より先に完成すれば StopSequence で EOS まで走らない。
#[test]
fn stop_string_stops_before_eos() {
    let (out, deltas) = run_pieces(&["Hello", "STOP", "World", "eos"], &["STOP"], 16);
    assert_eq!(out.text, "Hello");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("STOP"));
    assert_eq!(out.output_tokens, 2, "stop 後もトークンが生成された");
    assert_eq!(deltas.concat(), "Hello", "deltas = {deltas:?}");
}

/// stop 文字列が生成テキストに現れなければ EOS まで走り、本文は完全。
#[test]
fn unmatched_stop_string_does_not_disturb_eos_path() {
    let (out, deltas) = run_pieces(&["Hello", "Ċ", "World", "eos"], &["STOP"], 16);
    assert_eq!(out.text, "Hello\nWorld");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(deltas.concat(), out.text);
}

/// stop 文字列はプロンプトには適用しない (生成テキストだけが対象)。
#[test]
fn stop_string_is_not_matched_against_prompt() {
    let (out, _) = run_pieces(&["t5", "eos"], &["t2"], 8);
    assert_eq!(out.text, "t5");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
}

// ============================================ 空文字列・重複

/// 空文字列の stop は無視され、同じリスト内の実 stop は効く。
#[test]
fn empty_entries_are_ignored_while_real_stop_fires() {
    let (out, _) = run_pieces(&["Hello", "STOP", "eos"], &["", "STOP", ""], 16);
    assert_eq!(out.text, "Hello");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("STOP"));
}

/// 空文字列だけの stop リストは既定 (EOS まで) と同一。
#[test]
fn only_empty_stop_entries_match_default_path() {
    let (a, da) = run_pieces(&["Hello", "Ċ", "World", "eos"], &["", ""], 16);
    let (b, db) = run_pieces(&["Hello", "Ċ", "World", "eos"], &[], 16);
    assert_eq!(a.text, b.text);
    assert_eq!(a.stop_reason, b.stop_reason);
    assert_eq!(da, db);
}

/// 重複エントリでも停止位置・報告文字列・送出 delta が決定的。
#[test]
fn duplicate_stop_entries_are_deterministic() {
    let (a, da) = run_pieces(&["Hello", "STOP", "eos"], &["STOP", "STOP"], 16);
    let (b, db) = run_pieces(&["Hello", "STOP", "eos"], &["STOP", "STOP"], 16);
    assert_eq!(a.text, "Hello");
    assert_eq!(a.stop_sequence.as_deref(), Some("STOP"));
    assert_eq!(a.text, b.text);
    assert_eq!(a.stop_sequence, b.stop_sequence);
    assert_eq!(da, db);
}

/// 複数 stop はテキスト上で最も早い出現で止まる (リスト順ではない)。
#[test]
fn earliest_stop_across_entries_wins() {
    let (out, _) = run_pieces(&["Hello", "Ċ", "World", "eos"], &["World", "Hello"], 16);
    assert_eq!(out.text, "");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("Hello"));
}

// ============================================ トークン境界をまたぐ stop

/// マルチバイト stop "天気" は 2 トークン ("天" / "気") にまたがる。
#[test]
fn multibyte_stop_spans_token_boundary() {
    let (out, deltas) = run_pieces(&["Checking.", "天", "気", "eos"], &["天気"], 8);
    assert_eq!(out.text, "Checking.");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("天気"));
    assert_eq!(deltas.concat(), "Checking.");
}

/// 改行を含む stop "Hello\nWorld" は 3 トークンにまたがる。
#[test]
fn newline_stop_spans_three_tokens() {
    let (out, deltas) = run_pieces(&["Hello", "Ċ", "World", "eos"], &["Hello\nWorld"], 8);
    assert_eq!(out.text, "");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("Hello\nWorld"));
    assert!(deltas.is_empty(), "deltas = {deltas:?}");
}

// ============================================ prefix holdback の解放

/// 保持した stop prefix が外れたら、欠落なく本文として流れる。
#[test]
fn held_stop_prefix_releases_when_it_stops_matching() {
    let (out, deltas) = run_pieces(&["E", "N", "X", "eos"], &["END"], 8);
    assert_eq!(out.text, "ENX");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(deltas.concat(), "ENX", "deltas = {deltas:?}");
}

/// stop prefix を保持したまま EOS に達したら、保持分は捨てずに流す。
#[test]
fn held_stop_prefix_flushes_on_eos() {
    let (out, deltas) = run_pieces(&["E", "N", "eos"], &["END"], 8);
    assert_eq!(out.text, "EN");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
    assert_eq!(deltas.concat(), "EN", "deltas = {deltas:?}");
}

/// 保持 prefix の解放は「主でない」停止トークン ID でも同じ。
#[test]
fn held_stop_prefix_flushes_on_secondary_eos() {
    let extra = extras(&["E", "N"]);
    let ids = vec![piece_id(&extra, "E"), piece_id(&extra, "N"), 14u32];
    let (out, deltas) = run_ids(&ids, &extra, &["END"], 8, Some(vec![EOS, 14]));
    assert_eq!(out.text, "EN");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(deltas.concat(), "EN");
}

/// max_tokens 到達で停止語が未完成なら保持分を流して終わる。
#[test]
fn held_stop_prefix_flushes_at_max_tokens() {
    let (out, deltas) = run_pieces(&["E", "N", "D", "eos"], &["END"], 2);
    assert_eq!(out.text, "EN");
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
    assert_eq!(deltas.concat(), "EN");
}

/// max_tokens の最終トークンで stop が完成したら stop が優先 (MaxTokens ではない)。
#[test]
fn stop_completed_on_last_max_token_wins() {
    let (out, _) = run_pieces(&["E", "N", "D", "eos"], &["END"], 3);
    assert_eq!(out.text, "");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("END"));
}

// ============================================ 組込マーカーとの相互作用

/// クライアント stop が組込の行ラベルより手前なら、手前で止まる。
#[test]
fn client_stop_before_role_label_wins() {
    let (out, deltas) = run_pieces(
        &["Hello", "Ċ", "STOP", "Ċ", "user", "Ċ", "x", "eos"],
        &["STOP"],
        16,
    );
    assert_eq!(
        out.text, "Hello\n",
        "stop 文字列が本文に漏れた: {:?}",
        out.text
    );
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("STOP"));
    assert_eq!(deltas.concat(), "Hello\n");
}

/// クライアント stop が特殊トークン文字列より手前なら、手前で止まる。
#[test]
fn client_stop_before_special_marker_wins() {
    let (out, deltas) = run_pieces(&["Hello", "STOP", "<|im_end|>", "eos"], &["STOP"], 16);
    assert_eq!(
        out.text, "Hello",
        "stop 文字列が本文に漏れた: {:?}",
        out.text
    );
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("STOP"));
    assert_eq!(deltas.concat(), "Hello");
}

/// 同一位置で組込マーカーとクライアント stop が競合したら組込を優先する
/// (停止位置は同じなので本文は変わらない)。
#[test]
fn marker_wins_tie_at_same_position() {
    let (out, _) = run_pieces(&["Hello", "Ċ", "user", "Ċ", "eos"], &["user\n"], 16);
    assert_eq!(out.text, "Hello\n");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("user"));
}

/// クライアント stop と行ラベルが **同じ decode ステップで** 確定し、stop の
/// 開始位置が手前なら stop が勝つ (手前の停止位置で打ち切る)。
#[test]
fn client_stop_wins_over_role_label_in_same_step() {
    let (out, deltas) = run_pieces(
        &["Hello", "END", "Ċ", "user", "Ċ", "eos"],
        &["END\nuser"],
        16,
    );
    assert_eq!(out.text, "Hello", "stop 文字列が本文に漏れた: {:?}", out.text);
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("END\nuser"));
    assert_eq!(deltas.concat(), "Hello", "deltas = {deltas:?}");
}

/// クライアント stop と特殊トークン文字列が同じステップで確定しても、
/// stop の開始位置が手前なら stop が勝つ。
#[test]
fn client_stop_wins_over_special_marker_in_same_step() {
    let (out, deltas) = run_pieces(
        &["Hello", "END", "<|im_end|>", "eos"],
        &["END<|im_end|>"],
        16,
    );
    assert_eq!(out.text, "Hello", "stop 文字列が本文に漏れた: {:?}", out.text);
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("END<|im_end|>"));
    assert_eq!(deltas.concat(), "Hello");
}
