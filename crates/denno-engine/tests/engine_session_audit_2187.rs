//! task 2187: `engine.rs` のセッションライフサイクル監査
//! (generate / cancel / reset / stop-token / slot 再利用)。
//!
//! 見る不変条件 (すべて公開 API + `testutil` の合成モデルで観測する):
//!
//! 1. **打ち切り (cancel)**: decode 途中でセッションを解放するとスロットの
//!    busy / KV 予約が 0 に戻る。KV 行は次セッションの live 再利用のため残る
//!    (設計) が、次のセッションの出力はフレッシュなエンジンと一致する。
//! 2. **サンプラ状態**: seed 付きサンプリングでも 2 回目以降のセッションが
//!    フレッシュ実行と同じ列になる (RNG はセッション所有で持ち越さない)。
//! 3. **再帰モデル**: decode 分の KV + GDN 状態が残っていても live 再利用は
//!    行われず (truncate 不可)、出力はフレッシュ実行と一致する。
//! 4. **prefill 前の cancel**: KV に一切触れず、会計だけ戻る。
//! 5. **停止トークン**: stop_sequence / EOS で終わったセッションの後始末も
//!    同じで、再実行がフレッシュ実行と一致する。
//! 6. **slot 再利用の繰り返し**: cancel を挟んだ生成を繰り返しても
//!    スロット / 予約が漏れず、KV 長が累積しない。
//!
//! 監査で見つけた実バグは 1 件 (`install_session` の Entry 復元が
//! `cached_prompts` を更新せず、prefill 前に解放されたセッションの後で
//! 別プロンプトの KV 行を live 再利用していた)。修正と回帰テストは
//! `engine.rs` の `entry_restore_then_cancel_keeps_cached_prompt_consistent`。
//!
//! CPU-only・外部ファイル不要・決定的。環境変数と GPU には触らない。

use denno_engine::engine::Engine;
use denno_engine::testutil::{dummy_engine, kv_sensitive_engine, recurrent_engine};
use denno_engine::{ChatMessage, ChatOutput, GenParams, PrefixHit};

// ===========================================================================
// 共通ヘルパ
// ===========================================================================

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

/// greedy (temperature 0)。seed は渡すが greedy では使われない。
fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        seed: Some(7),
        ..Default::default()
    }
}

/// seed 付きサンプリング (セッション毎の RNG 初期化を確認する用)。
fn sampled(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(1.0),
        top_k: Some(5),
        seed: Some(1234),
        ..Default::default()
    }
}

/// 比較用の生成結果。prefix cache の再利用量 (`cache_read_input_tokens`) は
/// 経路で変わるのが正常なので比較から外す。
#[derive(Debug, PartialEq, Eq)]
struct Run {
    text: String,
    stop_reason: String,
    stop_sequence: Option<String>,
    output_tokens: usize,
    input_tokens: usize,
    /// 生成トークン (EOS は logprobs に出ないため含まれない)
    tokens: Vec<u32>,
    /// 各トークンの logprob の f32 ビット (logits のビット一致の代理)
    bits: Vec<u32>,
}

fn snapshot(out: ChatOutput) -> Run {
    let tokens: Vec<u32> = out.logprobs.iter().map(|l| l.token).collect();
    let bits: Vec<u32> = out.logprobs.iter().map(|l| l.logprob.to_bits()).collect();
    Run {
        text: out.text,
        stop_reason: format!("{:?}", out.stop_reason),
        stop_sequence: out.stop_sequence,
        output_tokens: out.output_tokens,
        input_tokens: out.input_tokens,
        tokens,
        bits,
    }
}

/// 1 セッションを最後まで流す。
fn run(e: &mut Engine, m: &[ChatMessage], p: &GenParams) -> Run {
    let mut s = e.begin_chat(None, m, p).expect("begin_chat");
    s.enable_logprobs(1);
    e.install_session(&mut s).expect("install_session");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    snapshot(s.into_output())
}

/// `steps` ステップだけ進めて解放する (クライアント切断相当の cancel)。
/// 戻り値は (prompt トークン数, 解放時点の KV 行数, 使ったスロット)。
fn cancel_after(
    e: &mut Engine,
    m: &[ChatMessage],
    p: &GenParams,
    steps: usize,
) -> (usize, usize, usize) {
    let mut s = e.begin_chat(None, m, p).expect("begin_chat");
    e.install_session(&mut s).expect("install_session");
    let prompt_len = s.input_tokens();
    for _ in 0..steps {
        if e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {
            break;
        }
    }
    let slot = written_slots(e)
        .first()
        .copied()
        .expect("install したセッションのスロットが無い");
    let leftover = e.caches[slot].len();
    e.release_session(&mut s);
    (prompt_len, leftover, slot)
}

/// KV 行が書かれているスロット (空でないキャッシュ) の一覧。
fn written_slots(e: &Engine) -> Vec<usize> {
    e.caches
        .iter()
        .enumerate()
        .filter(|(_, c)| c.len() > 0)
        .map(|(i, _)| i)
        .collect()
}

/// 解放後の会計が 0 に戻っていること (全テスト共通)。
fn assert_slot_accounting_zero(e: &Engine, ctx: &str) {
    assert_eq!(e.slot_busy_count(), 0, "{ctx}: busy スロットが残っている");
    assert_eq!(e.slot_reserved_total(), 0, "{ctx}: KV 予約が残っている");
    for (i, c) in e.caches.iter().enumerate() {
        assert_eq!(e.slot_reserved(i), 0, "{ctx}: slot {i} の予約が残っている");
        let _ = c.len(); // 読み取りのみ (会計とは独立)
    }
}

// ===========================================================================
// 1. decode 途中の cancel (非再帰モデル)
// ===========================================================================

#[test]
fn cancel_mid_decode_releases_slot_and_matches_fresh_engine() {
    // "t2" はこの合成モデルで greedy 10 トークン生成する (EOS に当たらない)
    let m = msgs("t2");
    let p = greedy(10);

    let mut fresh = kv_sensitive_engine("p2187-fresh", None).unwrap();
    let want = run(&mut fresh, &m, &p);

    let mut e = kv_sensitive_engine("p2187-cancel", None).unwrap();
    let (prompt_len, leftover, slot) = cancel_after(&mut e, &m, &p, 3);
    assert!(
        leftover > prompt_len,
        "前提: decode 分の KV 行が残っていない ({leftover} <= {prompt_len})"
    );
    assert_slot_accounting_zero(&e, "cancel 直後");
    assert_eq!(
        written_slots(&e),
        vec![slot],
        "cancel 後に KV 行を持つスロットが 1 つでない"
    );

    // 同一 prompt の再実行: 残留 KV の live 再利用経路が発火し、出力は不変
    let got = run(&mut e, &m, &p);
    assert_eq!(
        e.last_prefix_hit(),
        PrefixHit::Live,
        "残留 KV の live 再利用経路が発火していない (テストが空回り)"
    );
    assert_eq!(got, want, "cancel 後の再実行がフレッシュ実行と不一致");
    assert_slot_accounting_zero(&e, "再実行後");

    // KV 長は prompt + 生成分以内 (最終トークンは forward されないため -1 があり得る)。
    // ここを超えると残留行が累積している。
    assert!(
        e.caches[slot].len() <= prompt_len + want.output_tokens,
        "KV 行数が prompt + 生成分を超えている (累積): {} > {}",
        e.caches[slot].len(),
        prompt_len + want.output_tokens
    );

    // 2 周目 (同じスロットの再利用) も同じ
    let again = run(&mut e, &m, &p);
    assert_eq!(again, want, "2 周目の再実行がフレッシュ実行と不一致");
    assert_slot_accounting_zero(&e, "2 周目");
}

#[test]
fn cancel_mid_decode_sampled_matches_fresh_engine() {
    let m = msgs("t3");
    let p = sampled(8);

    let mut fresh = kv_sensitive_engine("p2187-samp-fresh", None).unwrap();
    let want = run(&mut fresh, &m, &p);

    let mut e = kv_sensitive_engine("p2187-samp", None).unwrap();
    let (prompt_len, leftover, _slot) = cancel_after(&mut e, &m, &p, 2);
    assert!(
        leftover > prompt_len,
        "前提: decode 分の KV 行が残っていない"
    );
    assert_slot_accounting_zero(&e, "sampled cancel 直後");

    let got = run(&mut e, &m, &p);
    assert_eq!(
        got, want,
        "sampled: cancel 後の再実行がフレッシュ実行と不一致 (RNG 状態の持ち越し)"
    );
    assert_slot_accounting_zero(&e, "sampled 再実行後");
}

// ===========================================================================
// 2. decode 途中の cancel (再帰モデル: KV + GDN 状態)
// ===========================================================================

#[test]
fn cancel_mid_decode_recurrent_discards_state_and_matches_fresh_engine() {
    // "t0" は再帰モデルでも greedy 10 トークン生成する (EOS に当たらない)
    let m = msgs("t0");
    let p = greedy(10);

    let mut fresh = recurrent_engine("p2187-recur-fresh", None).unwrap();
    let want = run(&mut fresh, &m, &p);

    let mut e = recurrent_engine("p2187-recur", None).unwrap();
    let (prompt_len, leftover, _slot) = cancel_after(&mut e, &m, &p, 2);
    assert!(
        leftover > prompt_len,
        "前提: decode 分の KV 行が残っていない ({leftover} <= {prompt_len})"
    );
    assert_slot_accounting_zero(&e, "再帰 cancel 直後");

    let got = run(&mut e, &m, &p);
    // 再帰モデルは live truncate できないため、残留行をそのまま使う Live 経路は禁止。
    assert_ne!(
        e.last_prefix_hit(),
        PrefixHit::Live,
        "再帰モデルが cancel 残骸の KV を live 再利用した"
    );
    assert_eq!(
        got, want,
        "再帰モデル: cancel 後の再実行がフレッシュ実行と不一致 (GDN 状態の残留)"
    );
    assert_slot_accounting_zero(&e, "再帰 再実行後");
}

// ===========================================================================
// 3. prefill 前の cancel
// ===========================================================================

#[test]
fn cancel_before_prefill_leaves_slot_clean() {
    let m = msgs("t1");
    let p = greedy(8);

    let mut fresh = kv_sensitive_engine("p2187-pre-fresh", None).unwrap();
    let want = run(&mut fresh, &m, &p);

    let mut e = kv_sensitive_engine("p2187-pre", None).unwrap();
    let mut s = e.begin_chat(None, &m, &p).expect("begin_chat");
    e.install_session(&mut s).expect("install_session");
    assert_eq!(
        e.slot_busy_count(),
        1,
        "前提: install でスロットが busy になっていない"
    );
    // prefill を 1 度も実行せずに解放する
    e.release_session(&mut s);
    assert_slot_accounting_zero(&e, "prefill 前 cancel");
    assert!(
        written_slots(&e).is_empty(),
        "prefill 前の解放で KV 行が書かれた"
    );

    let got = run(&mut e, &m, &p);
    assert_eq!(
        e.last_prefix_hit(),
        PrefixHit::None,
        "prefill 前 cancel の後にヒット経路が発火した (KV が汚れている)"
    );
    assert_eq!(got, want, "prefill 前 cancel 後の実行がフレッシュと不一致");
}

// ===========================================================================
// 4. 停止トークン (stop_sequence / EOS) の後始末
// ===========================================================================

#[test]
fn stop_token_and_eos_release_cleanly_and_match_fresh_engine() {
    // DummyModel: t0 → t5 → t6 → ... → t11 → EOS
    let m = msgs("t0");
    let mut stopped = greedy(20);
    stopped.stop_sequences = vec!["t7".into()];

    let mut fresh = dummy_engine("p2187-stop-fresh", None).unwrap();
    let want = run(&mut fresh, &m, &stopped);
    assert_eq!(
        want.stop_reason, "StopSequence",
        "前提: stop_sequence で止まらない"
    );
    assert_eq!(want.stop_sequence.as_deref(), Some("t7"));
    assert!(!want.text.contains("t7"), "停止列が本文に漏れている");

    let mut e = dummy_engine("p2187-stop", None).unwrap();
    let got = run(&mut e, &m, &stopped);
    assert_eq!(got, want);
    assert_slot_accounting_zero(&e, "stop_sequence 停止後");

    // 同じエンジンの再実行 (slot 再利用) も同じ
    let again = run(&mut e, &m, &stopped);
    assert_eq!(
        again, want,
        "stop_sequence 停止後の再実行がフレッシュと不一致"
    );
    assert_slot_accounting_zero(&e, "stop_sequence 再実行後");

    // EOS 停止 (t11 の次が EOS)
    let eos_p = greedy(20);
    let mut fresh_eos = dummy_engine("p2187-eos-fresh", None).unwrap();
    let want_eos = run(&mut fresh_eos, &m, &eos_p);
    assert_eq!(want_eos.stop_reason, "EndTurn", "前提: EOS で止まらない");
    let got_eos = run(&mut e, &m, &eos_p);
    assert_eq!(got_eos, want_eos, "EOS 停止後の実行がフレッシュと不一致");
    assert_slot_accounting_zero(&e, "EOS 停止後");
}

// ===========================================================================
// 5. cancel / reset の繰り返しでスロットと KV が漏れない
// ===========================================================================

#[test]
fn repeated_cancel_reset_cycles_do_not_leak_slots_or_kv() {
    const PROMPTS: [&str; 3] = ["t0 t1", "t2 t3 t4", "t0 t1 t5"];
    const MAX_TOKENS: usize = 6;
    let p = greedy(MAX_TOKENS);

    let mut e = kv_sensitive_engine("p2187-cycles", None).unwrap();
    let slot_count = e.slot_count();

    for i in 0..12 {
        let m = msgs(PROMPTS[i % PROMPTS.len()]);
        let steps = 1 + i % 3;
        let (prompt_len, leftover, slot) = cancel_after(&mut e, &m, &p, steps);
        assert_eq!(
            e.slot_busy_count(),
            0,
            "cycle {i}: cancel 後も busy スロットが残った"
        );
        assert_eq!(
            e.slot_reserved_total(),
            0,
            "cycle {i}: cancel 後も KV 予約が残った"
        );
        assert_eq!(
            written_slots(&e),
            vec![slot],
            "cycle {i}: KV 行を持つスロットが 1 つでない"
        );
        assert!(
            leftover <= prompt_len + MAX_TOKENS,
            "cycle {i}: KV 行が累積している ({leftover} > {prompt_len} + {MAX_TOKENS})"
        );
        assert_eq!(e.slot_count(), slot_count, "cycle {i}: スロット数が増えた");
    }

    // 最後に各プロンプトを完走させ、フレッシュなエンジンと一致すること
    for text in PROMPTS {
        let m = msgs(text);
        let mut fresh = kv_sensitive_engine("p2187-cycles-fresh", None).unwrap();
        let want = run(&mut fresh, &m, &p);
        let got = run(&mut e, &m, &p);
        assert_eq!(
            got, want,
            "12 サイクル後の {text:?} がフレッシュ実行と不一致"
        );
        assert_slot_accounting_zero(&e, "サイクル後の完走");
    }
}
