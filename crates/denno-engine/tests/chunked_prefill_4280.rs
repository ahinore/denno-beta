//! task 4280: チャンク prefill (`Engine::step_chat_budget`) の契約テスト。
//!
//! 固定する不変条件:
//!
//! 1. **ビット一致**: prefill を `chunk` トークンずつに分割しても、生成テキストと
//!    prefill 直後の logits は分割しない場合 (`chunk == 0`) と完全に一致する
//!    (非 recurrent / recurrent + generation prompt 境界の両経路)。
//! 2. **カーソル**: `chunk < 残り` の間は `prefill_done()` が false のまま
//!    `Ok(false)` を返し、`chunk` ごとに KV 行が `chunk` 本ずつ増える。
//! 3. **中止**: prefill の途中で `release_session` してもスロット会計 (busy /
//!    予約) が漏れず、同じ prompt の次のセッションはフル prefill と同じ出力に
//!    なる (部分 KV 行を壊れた接頭辞として再利用しない)。
//!
//! すべて CPU のみ (ダミーモデル / ダミートークナイザ)。実モデルは使わない。

use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{
    dummy_engine, dummy_tokenizer, RecurStateModel, DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB,
};
use denno_engine::{ChatMessage, ChatOutput, Engine, GenParams};

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// `t0 t1 t2 ...` を繰り返してプロンプト長を伸ばす (ダミートークナイザは
/// "tN" を 1 トークンにする)。
fn long_prompt(n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("t{}", i % 20));
    }
    s
}

/// 再帰状態つきモデル (GDN スロット) のエンジン。generation prompt 境界が
/// 検出されると base 境界スナップショット + 2 区間 prefill の経路になる。
fn recurrent_engine(name: &str) -> Engine {
    Engine::from_parts(
        Box::new(RecurStateModel),
        dummy_tokenizer().unwrap(),
        name,
        None,
    )
}

/// `chunk` で最後まで走らせ、(出力, prefill 直後の logits, 中間 step 数) を返す。
fn run_chunked(
    e: &mut Engine,
    prompt: &str,
    max_tokens: usize,
    chunk: usize,
) -> (ChatOutput, Vec<f32>, usize) {
    let mut s = e.begin_chat(None, &msgs(prompt), &params(max_tokens)).unwrap();
    e.install_session(&mut s).unwrap();
    let mut steps = 0usize;
    // prefill が終わるまで (chunk == 0 なら 1 回で終わる)
    while !e.step_chat_budget(&mut s, chunk, &mut |_| {}).unwrap() {
        steps += 1;
        if s.prefill_done() {
            break;
        }
        assert!(steps < 100_000, "prefill が終わらない (chunk={chunk})");
    }
    assert!(s.prefill_done(), "prefill が完了していない (chunk={chunk})");
    let logits = s.logits().to_vec();
    while !e.step_chat(&mut s, &mut |_| {}).unwrap() {}
    let out = s.into_output();
    (out, logits, steps)
}

fn assert_logits_bit_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: logits 長が違う");
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: logits[{i}] {a} vs {b} (ビット不一致)"
        );
    }
}

/// 1. 非 recurrent: chunk 分割で出力も logits もビット一致。
#[test]
fn chunked_prefill_matches_unchunked_dense() {
    let prompt = long_prompt(40);
    let mut base = dummy_engine("chunk-base", None).unwrap();
    let (want, want_logits, steps0) = run_chunked(&mut base, &prompt, 6, 0);
    assert_eq!(steps0, 1, "chunk=0 は 1 step で prefill が終わる");

    for chunk in [1usize, 2, 3, 7, 13, 39, 40, 1000] {
        let mut e = dummy_engine("chunk-dense", None).unwrap();
        let (got, got_logits, steps) = run_chunked(&mut e, &prompt, 6, chunk);
        assert_eq!(got.text, want.text, "chunk={chunk}: テキストが違う");
        assert_eq!(
            got.output_tokens, want.output_tokens,
            "chunk={chunk}: 出力トークン数が違う"
        );
        assert_logits_bit_eq(&got_logits, &want_logits, &format!("chunk={chunk}"));
        let expect_steps = prompt_tokens(&prompt).div_ceil(chunk);
        assert_eq!(
            steps, expect_steps,
            "chunk={chunk}: prefill step 数 (チャンク分割が発火していない)"
        );
    }
}

/// 1b. recurrent + generation prompt 境界 (base 境界スナップショット) でも
///     ビット一致。
#[test]
fn chunked_prefill_matches_unchunked_recurrent_split() {
    let prompt = long_prompt(30);
    let mut base = recurrent_engine("chunk-rec-base");
    let (want, want_logits, _) = run_chunked(&mut base, &prompt, 4, 0);

    for chunk in [1usize, 2, 5, 16, 31, 1000] {
        let mut e = recurrent_engine("chunk-rec");
        let (got, got_logits, _) = run_chunked(&mut e, &prompt, 4, chunk);
        assert_eq!(got.text, want.text, "chunk={chunk}: テキストが違う");
        assert_logits_bit_eq(&got_logits, &want_logits, &format!("chunk={chunk}"));
    }
}

/// 2. 途中では prefill_done が false のまま、KV 行が chunk 本ずつ増える。
#[test]
fn chunked_prefill_advances_cursor_and_keeps_prefill_open() {
    let prompt = long_prompt(20);
    let total = prompt_tokens(&prompt);
    let mut e = dummy_engine("chunk-cursor", None).unwrap();
    let mut s = e.begin_chat(None, &msgs(&prompt), &params(4)).unwrap();
    e.install_session(&mut s).unwrap();
    // 空のエンジンで最初に install したセッションはスロット 0 を取る
    assert_eq!(e.slot_busy_count(), 1);
    let slot = 0usize;

    let mut fed = 0usize;
    while fed + 7 < total {
        assert!(!e.step_chat_budget(&mut s, 7, &mut |_| {}).unwrap());
        assert!(!s.prefill_done(), "途中で prefill_done が立った");
        fed += 7;
        assert_eq!(
            e.slot_kv_len(slot),
            fed,
            "chunk=7 で KV 行が 7 本ずつ増えていない"
        );
    }
    // 残り (端数) を流すと完了する
    assert!(!e.step_chat_budget(&mut s, 7, &mut |_| {}).unwrap());
    assert!(s.prefill_done(), "最後のチャンクで prefill が完了しない");
    assert_eq!(e.slot_kv_len(slot), total, "prefill 完了時の KV 行数が違う");
}

/// 3. prefill 途中で解放してもスロット会計が漏れず、次のセッションが
///    フル prefill と同じ出力になる。
#[test]
fn abort_mid_chunk_releases_slot_without_leak() {
    let prompt = long_prompt(20);
    let total = prompt_tokens(&prompt);
    let mut e = dummy_engine("chunk-abort", None).unwrap();

    {
        let mut s = e.begin_chat(None, &msgs(&prompt), &params(4)).unwrap();
        e.install_session(&mut s).unwrap();
        // 3 チャンクだけ進めて中止 (クライアント切断相当)
        for _ in 0..3 {
            assert!(!e.step_chat_budget(&mut s, 4, &mut |_| {}).unwrap());
            assert!(!s.prefill_done());
        }
        let slot = 0usize;
        assert!(e.slot_kv_len(slot) > 0, "前提: 部分 prefill の KV 行が残っている");
        assert!(e.slot_kv_len(slot) < total, "前提: prefill は途中で止まっている");
        e.release_session(&mut s);
    }
    assert_eq!(e.slot_busy_count(), 0, "中止後にスロットが busy のまま");
    assert_eq!(e.slot_reserved_total(), 0, "中止後に予約が残っている");

    // 同じ prompt を最初から。フル prefill の基準と一致する。
    let mut fresh = dummy_engine("chunk-abort-ref", None).unwrap();
    let (want, _, _) = run_chunked(&mut fresh, &prompt, 4, 0);
    let (got, _, _) = run_chunked(&mut e, &prompt, 4, 0);
    assert_eq!(
        got.text, want.text,
        "中止残骸を再利用して出力が変わった (KV 行と cached_prompts の食い違い)"
    );
}

// ---------------------------------------------------------------------------
// ダミートークナイザでのプロンプト長 ("tN" 1 個 = 1 トークン + テンプレート分)
// ---------------------------------------------------------------------------

/// 実際のプロンプト長をエンジンから測る (テンプレート分を推測しない)。
fn prompt_tokens(prompt: &str) -> usize {
    let e = dummy_engine("chunk-len", None).unwrap();
    let s = e.begin_chat(None, &msgs(prompt), &params(1)).unwrap();
    s.input_tokens()
}

/// 念のため: 上のヘルパが使う Model trait / KvCache が想定どおりであること。
#[test]
fn dummy_model_contract_smoke() {
    let m = RecurStateModel;
    assert_eq!(m.context(), DUMMY_CONTEXT);
    assert_eq!(m.eos_ids(), &[DUMMY_EOS]);
    let c: KvCache = m.new_cache();
    assert_eq!(c.len(), 0);
    let _ = DUMMY_VOCAB;
}
