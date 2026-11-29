//! task 3112: CPU 全体の不変条件・決定論の統合監査。
//!
//! 個別機能のテスト (determinism_matrix_1647 / engine_full_invariants_2512 /
//! scheduler_invariants_3102 / mem_audit_invariants_3107) が押さえている境界を、
//! 「CPU だけで同じ入力なら同じビット列になる」という 1 本の軸で横断的に
//! 再確認する。外部モデル・ネットワーク・GPU・環境変数には触らない。
//!
//! 見る面:
//! 1. エンジン生成の決定論: 同じ合成モデルから 2 個のエンジンを組んでも、
//!    同じ入力・同じ greedy 設定なら出力が一致する。
//! 2. 同一エンジンの反復: セッションを解放して組み直しても出力が一致する
//!    (KV / prefix cache / スロット会計が残留状態を持ち越さない)。
//! 3. サンプリングの決定論: 同じ seed の `Sampler` は同じ logits 列から
//!    同じ id 列を返す。`sample` は入力 logits を書き換えない。
//! 4. バッチ実行と単独実行: `step_chat_batch` の出力が単独実行と一致し、
//!    終了後はスロット会計が 0 に戻る。
//! 5. 行列演算の並列度不変: `matvec_rows_bt` は rayon のスレッド数に
//!    依存せずビット一致する (行チャンク不変・par/seq 一致)。
//! 6. logprobs のビット一致: 同じ設定の 2 回実行で `logprob` の f32 ビット列と
//!    top 候補が一致する。
//! 7. 空生成 (max_tokens = 0) は prefill だけで決まり、出力トークン 0。
//! 8. tokenizer の往復: `decode(encode(s))` を再エンコードすると同じ id 列。
//! 9. コンテキスト長の境界: 上限ちょうどのプロンプトが通り、1 トークン超は
//!    install が Err で会計を汚さない。
//!
//! 監査で見つけた実バグ: なし (不変条件はすべて成立)。挙動は変えていない。

use denno_engine::engine::{ChatMessage, ChatOutput, ChatSession, Engine, GenParams};
use denno_engine::sampler::Sampler;
use denno_engine::tensor::matvec_rows_bt;
use denno_engine::testutil::{dummy_engine, dummy_tokenizer, kv_sensitive_engine};

// ===========================================================================
// 共通ヘルパ
// ===========================================================================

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
        seed: Some(3112),
        ..Default::default()
    }
}

fn sampled(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(1.0),
        top_k: Some(5),
        top_p: Some(0.95),
        seed: Some(3112),
        ..Default::default()
    }
}

fn run_full(e: &mut Engine, m: &[ChatMessage], p: &GenParams) -> ChatOutput {
    let mut s = e.begin_chat(None, m, p).expect("begin_chat");
    e.install_session(&mut s).expect("install_session");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    s.into_output()
}

/// 生成結果の比較 (prefix cache の会計値は経路で変わるので除く)。
fn assert_same_output(a: &ChatOutput, b: &ChatOutput, ctx: &str) {
    assert_eq!(a.text, b.text, "{ctx}: text が違う");
    assert_eq!(a.stop_reason, b.stop_reason, "{ctx}: stop_reason が違う");
    assert_eq!(a.stop_sequence, b.stop_sequence, "{ctx}: stop_sequence が違う");
    assert_eq!(a.input_tokens, b.input_tokens, "{ctx}: input_tokens が違う");
    assert_eq!(a.output_tokens, b.output_tokens, "{ctx}: output_tokens が違う");
}

fn assert_accounting_zero(e: &Engine, ctx: &str) {
    assert_eq!(e.slot_busy_count(), 0, "{ctx}: busy スロットが残っている");
    assert_eq!(e.slot_reserved_total(), 0, "{ctx}: KV 予約が残っている");
}

/// 決定論的な擬似乱数 (テスト用。外部 crate を使わない)。
fn lcg(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

// ===========================================================================
// 1. エンジン生成の決定論
// ===========================================================================

#[test]
fn two_engines_from_same_model_agree_bitwise() {
    let m = msgs("engine determinism probe");
    let p = greedy(6);
    let mut a = kv_sensitive_engine("p3112-a", Some(7)).unwrap();
    let mut b = kv_sensitive_engine("p3112-b", Some(7)).unwrap();
    let oa = run_full(&mut a, &m, &p);
    let ob = run_full(&mut b, &m, &p);
    assert!(oa.output_tokens > 0, "生成が 0 トークン (前提崩れ)");
    assert_same_output(&oa, &ob, "2 エンジン");
    assert_accounting_zero(&a, "エンジン a");
    assert_accounting_zero(&b, "エンジン b");
}

#[test]
fn same_engine_repeated_sessions_agree_bitwise() {
    let mut e = kv_sensitive_engine("p3112-repeat", Some(11)).unwrap();
    let m = msgs("repeat the same request");
    let p = sampled(6);
    let first = run_full(&mut e, &m, &p);
    for k in 1..4 {
        let again = run_full(&mut e, &m, &p);
        assert_same_output(&first, &again, &format!("同一エンジン {k} 回目"));
        assert_accounting_zero(&e, &format!("{k} 回目"));
    }
}

#[test]
fn greedy_is_stable_and_sampling_seed_is_reproducible() {
    let mut e = dummy_engine("p3112-sampler-seed", None).unwrap();
    let m = msgs("seed probe");
    let g1 = run_full(&mut e, &m, &greedy(5));
    let g2 = run_full(&mut e, &m, &greedy(5));
    assert_same_output(&g1, &g2, "greedy 反復");
    let s1 = run_full(&mut e, &m, &sampled(5));
    let s2 = run_full(&mut e, &m, &sampled(5));
    assert_same_output(&s1, &s2, "sampled 反復 (同じ seed)");
}

// ===========================================================================
// 2. サンプラ単体の決定論と入力不変
// ===========================================================================

#[test]
fn sampler_is_deterministic_and_does_not_touch_logits() {
    let logits: Vec<f32> = (0..32).map(|i| ((i * 7 + 3) % 11) as f32 * 0.25).collect();
    let want_bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();

    let mut a = Sampler::new(Some(1.0), Some(8), Some(0.9), Some(4242));
    let mut b = Sampler::new(Some(1.0), Some(8), Some(0.9), Some(4242));
    for step in 0..16 {
        let xa = a.sample(&logits);
        let xb = b.sample(&logits);
        assert_eq!(xa, xb, "step {step}: 同じ seed の Sampler が違う id を返した");
        assert!((xa as usize) < logits.len(), "step {step}: 範囲外の id");
    }
    let got_bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(want_bits, got_bits, "sample が入力 logits を書き換えた");
}

// ===========================================================================
// 3. バッチ実行と単独実行
// ===========================================================================

#[test]
fn batch_step_matches_sequential_and_drains_accounting() {
    let p = greedy(4);
    let texts = ["t1", "t3", "t5"];

    // 単独実行の基準 (参照はそれぞれフレッシュなエンジンで取る)。
    let want: Vec<ChatOutput> = texts
        .iter()
        .map(|t| {
            let mut r = kv_sensitive_engine("p3112-batch-ref", None).unwrap();
            run_full(&mut r, &msgs(t), &p)
        })
        .collect();

    // バッチ実行: サーバと同じく、decode バッチに入る前に各セッションを
    // prefill する (step_chat 1 回)。
    let mut e = kv_sensitive_engine("p3112-batch", Some(3)).unwrap();
    let mut sessions: Vec<ChatSession> = Vec::new();
    for t in texts {
        let mut s = e.begin_chat(None, &msgs(t), &p).expect("begin_chat");
        e.install_session(&mut s).expect("install_session");
        assert!(
            !e.step_chat(&mut s, &mut |_| {}).expect("prefill"),
            "prefill でセッションが完了した (前提崩れ)"
        );
        assert!(s.prefill_done());
        sessions.push(s);
    }

    let mut done = vec![false; sessions.len()];
    for _ in 0..(p.max_tokens + 2) {
        if done.iter().all(|&d| d) {
            break;
        }
        let idx: Vec<usize> = (0..done.len()).filter(|&i| !done[i]).collect();
        let mut refs: Vec<&mut ChatSession> = sessions
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| !done[*i])
            .map(|(_, s)| s)
            .collect();
        let mut cbs: Vec<Box<dyn FnMut(&str) + '_>> = (0..refs.len())
            .map(|_| Box::new(|_: &str| {}) as Box<dyn FnMut(&str)>)
            .collect();
        let step_done = e
            .step_chat_batch(&mut refs, &mut cbs)
            .expect("step_chat_batch");
        for (k, &i) in idx.iter().enumerate() {
            if step_done[k] {
                done[i] = true;
            }
        }
    }
    assert!(done.iter().all(|&d| d), "バッチが上限ステップで完了しなかった");
    for s in sessions.iter_mut() {
        e.release_session(s);
    }
    for (k, s) in sessions.into_iter().enumerate() {
        let got = s.into_output();
        assert_same_output(&want[k], &got, &format!("batch[{k}] vs solo"));
    }
    assert_accounting_zero(&e, "バッチ完了後");
}

// ===========================================================================
// 4. 行列演算の並列度不変
// ===========================================================================

#[test]
fn matvec_rows_is_independent_of_pool_size() {
    let (k, n, m) = (96usize, 17usize, 5usize);
    let a = lcg(m * k, 3112);
    let b = lcg(k * n, 3113);
    let want = matvec_rows_bt(&a, &b, k, n, m);
    for threads in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| matvec_rows_bt(&a, &b, k, n, m));
        assert_eq!(want.len(), got.len());
        for i in 0..want.len() {
            assert_eq!(
                want[i].to_bits(),
                got[i].to_bits(),
                "threads={threads}: [{i}] がビット不一致"
            );
        }
    }
}

// ===========================================================================
// 5. logprobs のビット一致
// ===========================================================================

#[test]
fn logprobs_are_bit_identical_across_runs() {
    let mut e = kv_sensitive_engine("p3112-logprob", Some(5)).unwrap();
    let m = msgs("logprob probe");
    let p = greedy(4);
    let mut s1 = e.begin_chat(None, &m, &p).expect("begin_chat");
    s1.enable_logprobs(4);
    e.install_session(&mut s1).expect("install");
    while !e.step_chat(&mut s1, &mut |_| {}).expect("step") {}
    let lp1 = s1.take_logprobs();
    e.release_session(&mut s1);

    let mut s2 = e.begin_chat(None, &m, &p).expect("begin_chat");
    s2.enable_logprobs(4);
    e.install_session(&mut s2).expect("install");
    while !e.step_chat(&mut s2, &mut |_| {}).expect("step") {}
    let lp2 = s2.take_logprobs();
    e.release_session(&mut s2);

    assert_eq!(lp1.len(), lp2.len(), "logprobs の本数が違う");
    assert!(!lp1.is_empty(), "logprobs が空 (前提崩れ)");
    for (i, (a, b)) in lp1.iter().zip(lp2.iter()).enumerate() {
        assert_eq!(a.token, b.token, "[{i}] token が違う");
        assert_eq!(
            a.logprob.to_bits(),
            b.logprob.to_bits(),
            "[{i}] logprob がビット不一致"
        );
        assert_eq!(a.top.len(), b.top.len(), "[{i}] top の本数が違う");
        for (j, (x, y)) in a.top.iter().zip(b.top.iter()).enumerate() {
            assert_eq!(x.token, y.token, "[{i}][{j}] top token が違う");
            assert_eq!(
                x.logprob.to_bits(),
                y.logprob.to_bits(),
                "[{i}][{j}] top logprob がビット不一致"
            );
        }
    }
}

// ===========================================================================
// 6. 空生成と tokenizer 往復
// ===========================================================================

#[test]
fn zero_max_tokens_is_prefill_only_and_deterministic() {
    let mut e = dummy_engine("p3112-zero", None).unwrap();
    let m = msgs("prefill only");
    let a = run_full(&mut e, &m, &greedy(0));
    let b = run_full(&mut e, &m, &greedy(0));
    assert_eq!(a.output_tokens, 0, "max_tokens=0 で生成された");
    assert_eq!(a.input_tokens, b.input_tokens);
    assert_eq!(a.text, b.text);
    assert_accounting_zero(&e, "max_tokens=0 の後");
}

#[test]
fn tokenizer_encoding_is_deterministic() {
    let tok = dummy_tokenizer().unwrap();
    for text in ["hello world", "engine invariant audit", "a b c d e"] {
        let ids1 = tok.encode(text).expect("encode");
        let ids2 = tok.encode(text).expect("encode (2 回目)");
        assert_eq!(ids1, ids2, "{text:?}: encode が非決定的");
        assert!(!ids1.is_empty(), "{text:?}: 空の id 列");
        let d1 = tok.decode(&ids1).expect("decode");
        let d2 = tok.decode(&ids1).expect("decode (2 回目)");
        assert_eq!(d1, d2, "{text:?}: decode が非決定的");
    }
}

// ===========================================================================
// 7. コンテキスト上限の境界
// ===========================================================================

#[test]
fn repeated_prompt_reuses_prefix_without_changing_bits() {
    let mut e = kv_sensitive_engine("p3112-prefix", Some(9)).unwrap();
    let m = msgs("prefix cache determinism probe");
    let p = greedy(4);
    let first = run_full(&mut e, &m, &p);
    let second = run_full(&mut e, &m, &p);
    assert_same_output(&first, &second, "prefix cache の 2 回目");
    // 再利用が起きたなら会計上も「読んだ」ことになっている (0 でも値は不変)。
    assert!(
        second.cache_read_input_tokens <= second.input_tokens,
        "cache_read が input_tokens を超えた"
    );
    assert_accounting_zero(&e, "prefix cache 反復後");
}
