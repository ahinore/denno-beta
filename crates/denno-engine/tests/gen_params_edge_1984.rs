//! task 1984: `denno_engine::engine` の公開 API 境界テスト (CPU-only)。
//!
//! 対象: `GenParams` の既定値、`max_tokens = 0 / 1`、`stop_sequences` の
//! 空・複数・マルチバイト UTF-8、および同一 seed の生成決定論。
//!
//! すべてダミーモデル (`testutil`) で完結し、GPU・ネットワーク・外部モデル
//! ファイルを使わない。生成は決定的 (greedy) か固定 seed のサンプリングのみ。

use denno_engine::testutil::{dummy_engine, tool_script_engine};
use denno_engine::{ChatMessage, ChatOutput, GenParams, StopReason};

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

/// ダミーモデル + ダミートークナイザの greedy 基準列 ("t5" 以降)。
/// プロンプト "t0" は t1..t4 に展開され、DummyModel は t_n の次を t_{n+1} と
/// 予測するため、t5..t11 を出した後 EOS (id 12) で停止する。
const GREEDY_FULL: &str = "t5 t6 t7 t8 t9 t10 t11";

/// 1 セッションを最後まで駆動し、生成トークン id 列と出力を返す。
///
/// `enable_logprobs(1)` を有効化して、`ChatOutput` からは見えない生成トークン
/// id を公開 API (`ChatSession::logprobs`) 経由で取得する (EOS は記録されない)。
fn run_session(engine: &mut denno_engine::Engine, params: &GenParams) -> (Vec<u32>, ChatOutput) {
    let mut sess = engine
        .begin_chat(None, &msgs("t0"), params)
        .expect("begin_chat");
    sess.enable_logprobs(1);
    engine.install_session(&mut sess).expect("install_session");
    while !engine.step_chat(&mut sess, &mut |_| {}).expect("step_chat") {}
    let ids: Vec<u32> = sess.logprobs().iter().map(|t| t.token).collect();
    engine.release_session(&mut sess);
    (ids, sess.into_output())
}

// ==================================================== GenParams::default()

#[test]
fn gen_params_default_invariants() {
    let p = GenParams::default();
    assert_eq!(p.max_tokens, 256, "既定 max_tokens が変わった");
    assert_eq!(p.temperature, Some(1.0), "既定 temperature が変わった");
    assert_eq!(p.top_p, None, "既定 top_p は無効のはず");
    assert_eq!(p.top_k, None, "既定 top_k は無効のはず");
    assert!(
        p.stop_sequences.is_empty(),
        "既定 stop_sequences は空のはず"
    );
    assert_eq!(p.seed, None, "既定 seed は未指定のはず");
    assert_eq!(p.repetition_penalty, None);
    assert_eq!(p.frequency_penalty, None);
    assert_eq!(p.presence_penalty, None);
    assert_eq!(p.no_repeat_ngram_size, None);
}

#[test]
fn stop_reason_strings_are_stable_and_distinct() {
    assert_eq!(StopReason::EndTurn.as_str(), "end_turn");
    assert_eq!(StopReason::MaxTokens.as_str(), "max_tokens");
    assert_eq!(StopReason::StopSequence.as_str(), "stop_sequence");
    assert_ne!(StopReason::EndTurn, StopReason::MaxTokens);
    assert_ne!(StopReason::MaxTokens, StopReason::StopSequence);
    assert_ne!(StopReason::EndTurn, StopReason::StopSequence);
}

// ==================================================== max_tokens = 0 / 1

#[test]
fn max_tokens_zero_is_prefill_only() {
    let mut eng = dummy_engine("mt0", None).expect("engine");
    let out = eng
        .chat(None, &msgs("t0"), &greedy(0), |_| {})
        .expect("chat");
    assert_eq!(out.output_tokens, 0, "max_tokens=0 でトークンが出た");
    assert_eq!(out.text, "", "max_tokens=0 で本文が出た");
    assert_eq!(
        out.stop_reason,
        StopReason::MaxTokens,
        "max_tokens=0 の停止理由"
    );
    assert_eq!(
        out.stop_sequence, None,
        "max_tokens=0 で stop_sequence が立った"
    );
    assert!(out.input_tokens > 0, "prefill 自体は行われているはず");
}

#[test]
fn max_tokens_zero_stops_after_single_prefill_step() {
    let mut eng = dummy_engine("mt0step", None).expect("engine");
    let params = greedy(0);
    let mut sess = eng
        .begin_chat(None, &msgs("t0"), &params)
        .expect("begin_chat");
    assert!(!sess.prefill_done(), "begin_chat 直後は prefill 前");
    eng.install_session(&mut sess).expect("install_session");
    // 1 回目 = prefill のみ (まだ生成しない)
    assert!(!eng.step_chat(&mut sess, &mut |_| {}).expect("prefill step"));
    assert!(sess.prefill_done(), "prefill が完了していない");
    // 2 回目で max_tokens=0 の完了判定
    assert!(eng.step_chat(&mut sess, &mut |_| {}).expect("finish step"));
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.output_tokens, 0);
    assert_eq!(out.stop_reason, StopReason::MaxTokens);
}

#[test]
fn max_tokens_one_emits_exactly_one_token() {
    let mut eng = dummy_engine("mt1", None).expect("engine");
    let out = eng
        .chat(None, &msgs("t0"), &greedy(1), |_| {})
        .expect("chat");
    assert_eq!(out.output_tokens, 1, "max_tokens=1 の生成数");
    assert_eq!(out.text, "t5", "max_tokens=1 の先頭トークン");
    assert_eq!(out.stop_reason, StopReason::MaxTokens, "上限到達の停止理由");
    assert_eq!(out.stop_sequence, None);
}

// ==================================================== stop_sequences

#[test]
fn empty_stop_sequences_do_not_stop_early() {
    let mut eng = dummy_engine("stopnone", None).expect("engine");
    let out = eng
        .chat(None, &msgs("t0"), &greedy(20), |_| {})
        .expect("chat");
    assert_eq!(out.text, GREEDY_FULL, "stop 無しで EOS まで生成しない");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
}

#[test]
fn empty_string_stop_entries_are_ignored() {
    // 空文字列の stop は「即停止」ではなく無視される (engine の filter 契約)。
    let mut eng = dummy_engine("stopempty", None).expect("engine");
    let params = GenParams {
        max_tokens: 20,
        temperature: Some(0.0),
        stop_sequences: vec!["".to_string(), String::new()],
        ..Default::default()
    };
    let out = eng.chat(None, &msgs("t0"), &params, |_| {}).expect("chat");
    assert_eq!(out.text, GREEDY_FULL, "空 stop で打ち切られた");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
}

#[test]
fn multi_entry_stop_sequences_use_earliest_match() {
    let mut eng = dummy_engine("stopmulti", None).expect("engine");
    let params = GenParams {
        max_tokens: 20,
        temperature: Some(0.0),
        // リスト順は "t8" が先だが、テキスト上で早く現れる "t7" で止まる。
        stop_sequences: vec!["t8".to_string(), "t7".to_string()],
        ..Default::default()
    };
    let out = eng.chat(None, &msgs("t0"), &params, |_| {}).expect("chat");
    // デコード列は "t5 t6 t7 ..." (単語間は空白)。"t7" の手前の空白は本文に残る。
    assert_eq!(out.text, "t5 t6 ", "stop 列が本文に残った/位置が違う");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(
        out.stop_sequence.as_deref(),
        Some("t7"),
        "最も早い stop が選ばれない"
    );
}

#[test]
fn multi_entry_stop_sequences_without_match_run_to_eos() {
    let mut eng = dummy_engine("stopnomatch", None).expect("engine");
    let params = GenParams {
        max_tokens: 20,
        temperature: Some(0.0),
        stop_sequences: vec!["zzz".to_string(), "t99".to_string()],
        ..Default::default()
    };
    let out = eng.chat(None, &msgs("t0"), &params, |_| {}).expect("chat");
    assert_eq!(out.text, GREEDY_FULL);
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.stop_sequence, None);
}

#[test]
fn multibyte_utf8_stop_sequence_across_token_boundary() {
    // tool トークナイザ: id 28="Checking." / 29="天" / 30="気" (ByteLevel decoder)。
    // stop "天気" は 2 トークンにまたがるため、トークン単位ではなくテキスト単位で
    // 判定されていることを固定する。
    let mut eng = tool_script_engine("stopmb", None, vec![28, 29, 30, 31], 13).expect("engine");
    let params = GenParams {
        max_tokens: 4,
        temperature: Some(0.0),
        stop_sequences: vec!["天気".to_string()],
        ..Default::default()
    };
    let out = eng.chat(None, &msgs("t0"), &params, |_| {}).expect("chat");
    assert_eq!(out.stop_reason, StopReason::StopSequence);
    assert_eq!(out.stop_sequence.as_deref(), Some("天気"));
    assert_eq!(out.text, "Checking.", "マルチバイト stop が本文に残った");
}

#[test]
fn multibyte_utf8_stop_sequence_partial_prefix_does_not_stop() {
    // "天X" は生成テキストに現れない → 途中で止まらず上限まで生成する。
    let mut eng = tool_script_engine("stopmbmiss", None, vec![28, 29, 30, 31], 13).expect("engine");
    let params = GenParams {
        max_tokens: 4,
        temperature: Some(0.0),
        stop_sequences: vec!["天X".to_string()],
        ..Default::default()
    };
    let out = eng.chat(None, &msgs("t0"), &params, |_| {}).expect("chat");
    assert_eq!(
        out.stop_reason,
        StopReason::MaxTokens,
        "存在しない stop で止まった"
    );
    assert_eq!(out.stop_sequence, None);
    assert_eq!(out.output_tokens, 4);
    assert!(
        out.text.starts_with("Checking."),
        "本文の先頭が欠けた: {:?}",
        out.text
    );
}

// ==================================================== seed 決定論

fn seeded(max_tokens: usize, seed: u64) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(1.0),
        seed: Some(seed),
        ..Default::default()
    }
}

#[test]
fn same_seed_is_bitwise_identical_across_fresh_engines() {
    let params = seeded(12, 0x1984_0001);
    let mut a = dummy_engine("seedA", None).expect("engine A");
    let mut b = dummy_engine("seedB", None).expect("engine B");
    let (ids_a, out_a) = run_session(&mut a, &params);
    let (ids_b, out_b) = run_session(&mut b, &params);

    assert!(!ids_a.is_empty(), "生成トークンが空 (logprobs 未取得)");
    assert_eq!(ids_a, ids_b, "同一 seed で生成トークン列が一致しない");
    assert_eq!(out_a.text, out_b.text, "同一 seed で本文が一致しない");
    assert_eq!(out_a.output_tokens, out_b.output_tokens);
    assert_eq!(
        out_a.stop_reason, out_b.stop_reason,
        "同一 seed で StopReason が割れた"
    );
    assert_eq!(out_a.stop_sequence, out_b.stop_sequence);
}

#[test]
fn same_seed_is_bitwise_identical_across_sessions_of_one_engine() {
    let params = seeded(12, 0x1984_0002);
    let mut eng = dummy_engine("seedSessions", None).expect("engine");
    let (ids1, out1) = run_session(&mut eng, &params);
    let (ids2, out2) = run_session(&mut eng, &params);
    assert_eq!(ids1, ids2, "同一エンジンの別セッションでトークン列が割れた");
    assert_eq!(out1.text, out2.text);
    assert_eq!(out1.output_tokens, out2.output_tokens);
    assert_eq!(out1.stop_reason, out2.stop_reason);
}

#[test]
fn engine_default_seed_matches_explicit_seed() {
    // params.seed 未指定時は Engine の default_seed が使われる。
    let implicit = seeded(12, 0x1984_0003);
    let explicit = GenParams {
        seed: None,
        ..implicit.clone()
    };
    let mut a = dummy_engine("seedDefault", Some(0x1984_0003)).expect("engine");
    let mut b = dummy_engine("seedExplicit", None).expect("engine");
    let (ids_a, out_a) = run_session(&mut a, &explicit);
    let (ids_b, out_b) = run_session(&mut b, &implicit);
    assert_eq!(ids_a, ids_b, "default_seed と明示 seed でトークン列が違う");
    assert_eq!(out_a.stop_reason, out_b.stop_reason);
}
