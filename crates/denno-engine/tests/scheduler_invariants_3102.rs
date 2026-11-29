//! task 3102: スケジューラが依拠する engine 側の不変条件を固定する監査テスト。
//!
//! denno-server の `Scheduler` (有界キュー + 1 ワーカー) は、engine の次の契約に
//! 寄りかかっている。ここでは公開 API + `testutil` の合成モデルだけで、その
//! 契約を直接観測する (CPU のみ・外部ファイル無し・GPU/環境変数に触らない)。
//!
//! 1. **同時実行数の上限 = スロット数**: `install_session` は空きスロットが
//!    無ければ必ず Err を返し、busy 数をスロット数より増やさない。失敗した
//!    install は会計 (busy / 予約) を汚さない。同じセッションの二重 install は
//!    冪等 (予約を二重計上しない)。
//! 2. **待ち行列の上限 = KV 予約予算**: `prompt + max_tokens` の予約合計が予算を
//!    超える install は Err を返し、予約合計は変わらない。1 本解放すれば通る。
//!    境界は「ちょうど予算」まで許し、1 バイト下回ると拒否する。
//! 3. **token 上限の厳守**: `max_tokens = N` で生成トークンは N を超えない。
//!    0 は prefill だけで確定する。EOS は上限より先に止まる。上限が
//!    コンテキストを超える要求はクランプされ、install の KV 上限検査も通る。
//! 4. **cancel (prefill 前 / decode 途中)**: 解放で busy / 予約が 0 に戻り、
//!    残留 KV を次のセッションが live 再利用しても出力はフレッシュ実行と一致する。
//! 5. **同時投入のゼロ詰まり**: 全スロットを埋めた不均一な max_tokens の
//!    セッション群をバッチで回し、途中で新規を差し込んでも、全て有界ステップで
//!    完了し、会計が 0 に戻り、各出力が単独実行と一致する。
//! 6. **step 失敗時の全解放**: バッチ forward が失敗したら、参加した全スロットが
//!    解放され、エンジンは次のリクエストを正常に処理できる (詰まらない)。
//!
//! 監査で見つけた実バグ: なし (不変条件はすべて成立)。挙動は変えていない。

use denno_engine::engine::{ChatMessage, ChatOutput, ChatSession, Engine, GenParams, StopReason};
use denno_engine::kv_cache::KvCache;
use denno_engine::model::Model;
use denno_engine::testutil::{dummy_engine, kv_sensitive_engine, long_context_engine};
use denno_engine::testutil::{DUMMY_CONTEXT, DUMMY_EOS, DUMMY_VOCAB};

// ===========================================================================
// 共通ヘルパ
// ===========================================================================

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage { role: "user".into(), content: text.into() }]
}

/// greedy (temperature 0)。seed は greedy では使われない (決定論)。
fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        seed: Some(3102),
        ..Default::default()
    }
}

/// 1 セッションを通しで流す (install → 完了まで step → release)。
fn run_full(e: &mut Engine, m: &[ChatMessage], p: &GenParams) -> ChatOutput {
    let mut s = e.begin_chat(None, m, p).expect("begin_chat");
    e.install_session(&mut s).expect("install_session");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    s.into_output()
}

/// raw prompt (begin_completion) を 1 本通しで流す。
fn run_full_completion(e: &mut Engine, prompt: &str, p: &GenParams) -> ChatOutput {
    let mut s = e.begin_completion(prompt, p).expect("begin_completion");
    e.install_session(&mut s).expect("install_session");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    s.into_output()
}

/// 会計が 0 に戻り、スロットが 1 つも busy でないこと (全テスト共通)。
fn assert_accounting_zero(e: &Engine, ctx: &str) {
    assert_eq!(e.slot_busy_count(), 0, "{ctx}: busy スロットが残っている");
    assert_eq!(e.slot_reserved_total(), 0, "{ctx}: KV 予約が残っている");
    for s in 0..e.slot_count() {
        assert_eq!(e.slot_reserved(s), 0, "{ctx}: slot {s} の予約が残っている");
    }
}

/// 生成結果の比較用 (prefix cache の会計値は経路で変わるので除外)。
fn same_output(a: &ChatOutput, b: &ChatOutput) -> bool {
    a.text == b.text
        && a.stop_reason == b.stop_reason
        && a.stop_sequence == b.stop_sequence
        && a.input_tokens == b.input_tokens
        && a.output_tokens == b.output_tokens
}

// ===========================================================================
// 1. 同時実行数の上限 = スロット数
// ===========================================================================

#[test]
fn slot_pool_is_a_hard_concurrency_bound() {
    let mut e = dummy_engine("p3102-cap", None).unwrap();
    let n = e.slot_count();
    assert!(n >= 1, "スロット数が 0 (前提崩れ)");

    // max_tokens = 0 なので予約はプロンプト長だけ = 予算に余裕で収まる。
    let p = greedy(0);
    let mut sessions: Vec<ChatSession> = Vec::with_capacity(n);
    for k in 0..n {
        let mut s = e
            .begin_chat(None, &msgs(&format!("t{}", k % 16)), &p)
            .expect("begin_chat");
        e.install_session(&mut s).expect("空きがあるのに install が失敗した");
        assert_eq!(e.slot_busy_count(), k + 1, "busy 数の増え方が 1 ずつでない");
        sessions.push(s);
    }
    assert_eq!(e.slot_busy_count(), n, "全スロットが busy でない");
    assert!(e.slot_reserved_total() > 0);

    // (n+1) 本目: 空きスロットが無いので必ず Err。会計は汚れない。
    let reserved_before = e.slot_reserved_total();
    let mut extra = e.begin_chat(None, &msgs("t0"), &p).expect("begin_chat");
    let err = e.install_session(&mut extra).expect_err("スロット超過の install が通った");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("no free KV cache slot"),
        "想定外のエラー文言: {msg}"
    );
    assert_eq!(e.slot_busy_count(), n, "失敗した install が busy を増やした");
    assert_eq!(
        e.slot_reserved_total(),
        reserved_before,
        "失敗した install が予約を増やした"
    );
    // 失敗セッションの release は no-op (他のスロットを巻き込まない)
    e.release_session(&mut extra);
    assert_eq!(e.slot_busy_count(), n, "失敗セッションの release が他を解放した");

    // 全解放で会計が 0 に戻り、再び install できる (スロットが詰まらない)
    for s in sessions.iter_mut() {
        e.release_session(s);
    }
    assert_accounting_zero(&e, "全解放後");
    let out = run_full(&mut e, &msgs("t2"), &greedy(3));
    assert!(out.output_tokens > 0);
    assert_accounting_zero(&e, "解放後の再実行");
}

#[test]
fn installing_a_resident_session_twice_is_idempotent() {
    let mut e = dummy_engine("p3102-idem", None).unwrap();
    let mut s = e.begin_chat(None, &msgs("t0"), &greedy(4)).expect("begin_chat");
    e.install_session(&mut s).expect("install 1 回目");
    let busy = e.slot_busy_count();
    let reserved = e.slot_reserved_total();
    e.install_session(&mut s).expect("install 2 回目 (冪等のはず)");
    assert_eq!(e.slot_busy_count(), busy, "二重 install で busy が増えた");
    assert_eq!(e.slot_reserved_total(), reserved, "二重 install で予約が二重計上された");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    assert_accounting_zero(&e, "二重 install 後");
}

// ===========================================================================
// 2. 待ち行列の上限 = KV 予約予算
// ===========================================================================

#[test]
fn kv_budget_is_a_hard_admission_bound() {
    let mut e = dummy_engine("p3102-budget", None).unwrap();
    let bpt = e.caches[0].bytes_per_token();
    assert!(bpt > 0);
    let p = greedy(2);
    // need = prompt + max_tokens (dummy の ctx 64 では 2 はクランプされない)
    let probe = e.begin_chat(None, &msgs("t1"), &p).expect("begin_chat");
    let need = probe.input_tokens() + 2;
    drop(probe);

    // --- ちょうど 1 本分: 1 本目は通り、2 本目は予算超過で拒否 ---
    e.set_kv_budget_bytes(Some(need * bpt));
    let mut a = e.begin_chat(None, &msgs("t1"), &p).expect("begin_chat");
    e.install_session(&mut a).expect("予算ちょうどの 1 本目が通らない");
    assert_eq!(e.slot_reserved_total(), need);
    let mut b = e.begin_chat(None, &msgs("t1"), &p).expect("begin_chat");
    let err = e.install_session(&mut b).expect_err("予算超過の 2 本目が通った");
    assert!(
        format!("{err:#}").contains("KV 予算超過"),
        "想定外のエラー文言: {err:#}"
    );
    assert_eq!(e.slot_reserved_total(), need, "拒否された install が予約を増やした");
    // 拒否されたセッションはスロットを持たない → release は no-op
    e.release_session(&mut b);
    assert_eq!(e.slot_busy_count(), 1);
    e.release_session(&mut a);
    assert_accounting_zero(&e, "1 本解放後");

    // 解放で予約が戻っているので、同じセッションが今度は通る (再試行可能性)
    let out = run_full(&mut e, &msgs("t1"), &p);
    assert!(out.output_tokens > 0);
    assert_accounting_zero(&e, "再試行後");

    // --- 1 バイト下回る予算: 1 本目から拒否 ---
    e.set_kv_budget_bytes(Some(need * bpt - 1));
    let mut c = e.begin_chat(None, &msgs("t1"), &p).expect("begin_chat");
    let err = e.install_session(&mut c).expect_err("予算 1 バイト不足の install が通った");
    assert!(format!("{err:#}").contains("KV 予算超過"), "{err:#}");
    assert_accounting_zero(&e, "不足予算の拒否後");

    // --- 3 本分: 3 本通り 4 本目が拒否。1 本解放すると 4 本目が通る ---
    e.set_kv_budget_bytes(Some(need * bpt * 3));
    let mut held: Vec<ChatSession> = Vec::new();
    for _ in 0..3 {
        let mut s = e.begin_chat(None, &msgs("t1"), &p).expect("begin_chat");
        e.install_session(&mut s).expect("予算内の install が失敗した");
        held.push(s);
    }
    assert_eq!(e.slot_reserved_total(), need * 3);
    let mut fourth = e.begin_chat(None, &msgs("t1"), &p).expect("begin_chat");
    assert!(
        e.install_session(&mut fourth).is_err(),
        "予算超過の 4 本目が通った"
    );
    e.release_session(&mut held[0]);
    e.install_session(&mut fourth).expect("1 本解放後の 4 本目が通らない");
    assert_eq!(e.slot_reserved_total(), need * 3);
    for s in held.iter_mut().skip(1) {
        e.release_session(s);
    }
    e.release_session(&mut fourth);
    assert_accounting_zero(&e, "予算 3 本の解放後");
}

// ===========================================================================
// 3. token 上限の厳守
// ===========================================================================

#[test]
fn max_tokens_is_enforced_exactly_at_the_boundary() {
    // DummyModel: プロンプト末尾 [UNK]=20 の次は greedy で 5,6,7,8,9,10,11,EOS(12)。
    // = EOS まで 8 トークン。上限 N <= 8 ではちょうど N 個で止まる。
    for mt in 0..=8usize {
        let mut e = dummy_engine(&format!("p3102-lim{mt}"), None).unwrap();
        let out = run_full(&mut e, &msgs("t0"), &greedy(mt));
        assert_eq!(
            out.output_tokens, mt,
            "max_tokens={mt} で生成数が {} (上限違反 or 早期停止)",
            out.output_tokens
        );
        let want = if mt < 8 { StopReason::MaxTokens } else { StopReason::EndTurn };
        assert_eq!(out.stop_reason, want, "max_tokens={mt} の停止理由が違う");
        assert_accounting_zero(&e, &format!("max_tokens={mt}"));
    }

    // 上限が EOS より大きい: EOS が先に止め、上限を超えない。
    let mut e = dummy_engine("p3102-lim-eos", None).unwrap();
    let out = run_full(&mut e, &msgs("t0"), &greedy(1_000));
    assert_eq!(out.output_tokens, 8, "EOS で止まらず上限まで走った");
    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_accounting_zero(&e, "EOS 停止後");
}

#[test]
fn oversized_max_tokens_is_clamped_to_context_and_install_succeeds() {
    // ctx 4096 のモデルで、コンテキストを超える max_tokens を要求する。
    let ctx = 4096usize;
    let mut e = long_context_engine("p3102-clamp", None).unwrap();
    assert_eq!(e.context(), ctx);

    let probe = e.begin_chat(None, &msgs("t0"), &greedy(0)).expect("begin_chat");
    let prompt = probe.input_tokens();
    drop(probe);

    // 明示的に「ちょうど ctx - prompt」を要求した場合と、巨大値を要求した場合が
    // 同じ結果になる (= クランプされている)。install の KV 上限検査 (need <= max_len)
    // も通る (通らなければここで Err)。
    let mut a = long_context_engine("p3102-clamp-ref", None).unwrap();
    let want = run_full(&mut a, &msgs("t0"), &greedy(ctx - prompt));
    let got = run_full(&mut e, &msgs("t0"), &greedy(1_000_000));

    assert!(same_output(&got, &want), "巨大 max_tokens の結果がクランプ後の値と違う");
    assert!(
        got.input_tokens + got.output_tokens <= ctx,
        "prompt + 生成がコンテキストを超えた: {} + {} > {ctx}",
        got.input_tokens,
        got.output_tokens
    );
    assert_accounting_zero(&e, "クランプ実行後");
}

// ===========================================================================
// 4. cancel (prefill 前 / decode 途中)
// ===========================================================================

#[test]
fn cancel_before_prefill_releases_everything_and_next_run_is_bit_exact() {
    let m = msgs("t3");
    let p = greedy(6);
    let mut fresh = kv_sensitive_engine("p3102-pre-fresh", None).unwrap();
    let want = run_full(&mut fresh, &m, &p);

    let mut e = kv_sensitive_engine("p3102-pre", None).unwrap();
    let mut s = e.begin_chat(None, &m, &p).expect("begin_chat");
    e.install_session(&mut s).expect("install_session");
    assert_eq!(e.slot_busy_count(), 1);
    // prefill を 1 度も実行しない (キューに入ったままのクライアント切断相当)
    e.release_session(&mut s);
    assert_accounting_zero(&e, "prefill 前 cancel");
    assert!(
        e.caches.iter().all(|c| c.len() == 0),
        "prefill 前の解放で KV 行が書かれた"
    );

    let got = run_full(&mut e, &m, &p);
    assert!(same_output(&got, &want), "prefill 前 cancel 後の出力がフレッシュと不一致");
    assert_accounting_zero(&e, "prefill 前 cancel の再実行後");
}

#[test]
fn cancel_at_every_decode_step_leaves_no_stuck_slot_and_is_bit_exact() {
    // 各ステップ位置で cancel し、そのたびに同一 prompt を完走させて
    // フレッシュ実行と一致することを見る (残留 KV の live 再利用経路を含む)。
    let m = msgs("t5");
    let p = greedy(8);
    let mut fresh = kv_sensitive_engine("p3102-step-fresh", None).unwrap();
    let want = run_full(&mut fresh, &m, &p);
    assert!(want.output_tokens >= 4, "前提: 十分な長さの生成でない");

    let mut e = kv_sensitive_engine("p3102-step", None).unwrap();
    for steps in 0..want.output_tokens {
        // prefill 1 回 + decode `steps` 回まで進めて解放する。
        let mut s = e.begin_chat(None, &m, &p).expect("begin_chat");
        e.install_session(&mut s).expect("install_session");
        let mut advanced = 0usize;
        while advanced <= steps {
            if e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {
                break;
            }
            advanced += 1;
        }
        assert_eq!(e.slot_busy_count(), 1, "steps={steps}: 実行中の busy が 1 でない");
        e.release_session(&mut s);
        assert_accounting_zero(&e, &format!("steps={steps} の cancel 直後"));

        let got = run_full(&mut e, &m, &p);
        assert!(
            same_output(&got, &want),
            "steps={steps} で cancel した後の完走がフレッシュと不一致"
        );
        assert_accounting_zero(&e, &format!("steps={steps} の完走後"));
    }
}

// ===========================================================================
// 4b. 打ち切り後のスロット再利用 (preempt → 接頭辞拡張の新規投入)
// ===========================================================================

#[test]
fn preempted_slot_live_reuse_with_prefix_extension_is_bit_exact() {
    // raw prompt 経路 (begin_completion) なら「B のプロンプトは A の純拡張」を
    // トークン列で作れる。A を decode 途中で打ち切り、B を同じスロットに
    // 入れると live 再利用 (truncate) が発火する — 出力はフレッシュと一致すべき。
    let pa = greedy(8);
    let pb = greedy(4);
    let a_prompt = "t1 t2 t3";
    let b_prompt = "t1 t2 t3 t4";

    let mut fresh_b = kv_sensitive_engine("p3102-ext-fresh", None).unwrap();
    let want = run_full_completion(&mut fresh_b, b_prompt, &pb);

    let mut e = kv_sensitive_engine("p3102-ext", None).unwrap();
    let mut a = e.begin_completion(a_prompt, &pa).expect("begin_completion A");
    e.install_session(&mut a).expect("install A");
    assert!(!e.step_chat(&mut a, &mut |_| {}).expect("prefill A"));
    for _ in 0..2 {
        if e.step_chat(&mut a, &mut |_| {}).expect("decode A") {
            break;
        }
    }
    e.release_session(&mut a);
    assert_accounting_zero(&e, "A の打ち切り後");

    let mut b = e.begin_completion(b_prompt, &pb).expect("begin_completion B");
    e.install_session(&mut b).expect("install B");
    assert!(
        b.reused_prefix_tokens() > 0,
        "前提: 打ち切り残骸の live 再利用が発火していない"
    );
    while !e.step_chat(&mut b, &mut |_| {}).expect("step B") {}
    e.release_session(&mut b);
    assert_accounting_zero(&e, "B の完了後");
    assert!(
        same_output(&b.into_output(), &want),
        "打ち切り残骸の live 再利用で出力がフレッシュと不一致"
    );
}

// ===========================================================================
// 5. 同時投入のゼロ詰まり (バッチ + 途中の新規投入)
// ===========================================================================
#[test]
fn concurrent_batch_submissions_all_finish_without_stuck_slots() {
    let mut e = kv_sensitive_engine("p3102-batch", None).unwrap();
    let n = e.slot_count().min(8).max(2);
    assert!(e.slot_count() >= n);

    // 不均一な max_tokens (0..=6) と別プロンプト。
    let specs: Vec<(String, usize)> = (0..n)
        .map(|k| (format!("t{}", k % 16), k % 7))
        .collect();

    // 単独実行の参照 (フレッシュエンジン)。
    let mut want: Vec<ChatOutput> = specs
        .iter()
        .map(|(t, mt)| {
            let mut r = kv_sensitive_engine("p3102-batch-ref", None).unwrap();
            run_full(&mut r, &msgs(t), &greedy(*mt))
        })
        .collect();

    // 全スロットを埋める (同時受け付け)。サーバと同じく、decode バッチに入る前に
    // 各セッションを prefill する (step_chat 1 回)。
    let mut sessions: Vec<ChatSession> = Vec::new();
    for (t, mt) in &specs {
        let mut s = e.begin_chat(None, &msgs(t), &greedy(*mt)).expect("begin_chat");
        e.install_session(&mut s).expect("install_session");
        assert!(
            !e.step_chat(&mut s, &mut |_| {}).expect("prefill"),
            "prefill でセッションが完了した (前提崩れ)"
        );
        assert!(s.prefill_done());
        sessions.push(s);
    }
    assert_eq!(e.slot_busy_count(), n, "全スロットが busy でない");

    let mut done = vec![false; n];
    let mut released = vec![false; n];
    let mut submitted_extra = false;
    let mut rounds = 0usize;
    while done.iter().any(|d| !d) {
        rounds += 1;
        assert!(rounds <= 64, "{} ラウンドで完了しない (詰まり)", rounds);

        let idx: Vec<usize> = (0..done.len()).filter(|&i| !done[i]).collect();
        let mut refs: Vec<&mut ChatSession> = sessions
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| !done[*i])
            .map(|(_, s)| s)
            .collect();
        assert_eq!(refs.len(), idx.len());
        let mut cbs: Vec<Box<dyn FnMut(&str)>> = (0..idx.len())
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
        // 完了したセッションを即座に解放する (サーバの完了処理と同じ順序)。
        for i in 0..sessions.len() {
            if done[i] && !released[i] {
                e.release_session(&mut sessions[i]);
                released[i] = true;
            }
        }

        // 途中投入: 空きスロットがあれば新規セッションを差し込む (1 回だけ)。
        if !submitted_extra && e.slot_busy_count() < e.slot_count() {
            let t = "t9".to_string();
            let mt = 5usize;
            let mut r = kv_sensitive_engine("p3102-batch-late-ref", None).unwrap();
            want.push(run_full(&mut r, &msgs(&t), &greedy(mt)));
            let mut s = e.begin_chat(None, &msgs(&t), &greedy(mt)).expect("begin_chat");
            e.install_session(&mut s).expect("途中投入の install が失敗した");
            assert!(
                !e.step_chat(&mut s, &mut |_| {}).expect("途中投入の prefill"),
                "途中投入の prefill でセッションが完了した (前提崩れ)"
            );
            sessions.push(s);
            done.push(false);
            released.push(false);
            submitted_extra = true;
        }
    }

    assert!(submitted_extra, "途中投入が発火していない (テストが空回り)");
    assert!(rounds <= 8, "完了までのラウンド数が想定より多い: {rounds}");
    assert_accounting_zero(&e, "バッチ完了後");

    for (i, s) in sessions.into_iter().enumerate() {
        let got = s.into_output();
        assert!(
            same_output(&got, &want[i]),
            "セッション {i} のバッチ出力が単独実行と不一致"
        );
    }
}

// ===========================================================================
// 6. step 失敗時の全解放 (詰まらない)
// ===========================================================================

/// 指定した forward 回数目で 1 回だけ失敗するモデル。
/// 実機の「残差チェーン失敗」相当 (失敗前に KV 行を書いて len を進める)。
struct FailOnCall {
    fail_at: usize,
    calls: usize,
}

impl Model for FailOnCall {
    fn context(&self) -> usize {
        DUMMY_CONTEXT
    }

    fn eos_ids(&self) -> &[u32] {
        &[DUMMY_EOS]
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        self.calls += 1;
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        if self.calls == self.fail_at {
            anyhow::bail!("injected forward failure (p3102 probe)");
        }
        let last = tokens.last().copied().unwrap_or(0) as usize;
        let mut logits = vec![0.0f32; DUMMY_VOCAB];
        logits[(last + 1) % DUMMY_VOCAB] = 5.0;
        logits[(last + 2) % DUMMY_VOCAB] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, DUMMY_CONTEXT)
    }
}

#[test]
fn failed_batch_step_frees_all_slots_and_engine_stays_serviceable() {
    let tok = denno_engine::testutil::dummy_tokenizer().unwrap();
    // prefill 2 回 (2 forward) の後のバッチ forward (3 回目) で失敗させる。
    let mut e = Engine::from_parts(
        Box::new(FailOnCall { fail_at: 3, calls: 0 }),
        tok,
        "p3102-fail",
        None,
    );

    let mut s0 = e.begin_chat(None, &msgs("t0"), &greedy(6)).expect("begin_chat");
    let mut s1 = e.begin_chat(None, &msgs("t3"), &greedy(6)).expect("begin_chat");
    e.install_session(&mut s0).expect("install s0");
    e.install_session(&mut s1).expect("install s1");
    // prefill は各 1 forward (失敗しない)。
    assert!(!e.step_chat(&mut s0, &mut |_| {}).expect("prefill s0"));
    assert!(!e.step_chat(&mut s1, &mut |_| {}).expect("prefill s1"));
    assert_eq!(e.slot_busy_count(), 2);

    // バッチ forward が失敗 → 参加した全スロットが解放される。
    let mut refs: Vec<&mut ChatSession> = vec![&mut s0, &mut s1];
    let mut cbs: Vec<Box<dyn FnMut(&str)>> =
        (0..2).map(|_| Box::new(|_: &str| {}) as Box<dyn FnMut(&str)>).collect();
    let err = e.step_chat_batch(&mut refs, &mut cbs).expect_err("バッチ失敗が伝播しない");
    assert!(format!("{err:#}").contains("injected"), "想定外のエラー: {err:#}");

    // エンジンは参加セッションのスロットを解放済み。サーバは続けて release_session を呼ぶ。
    e.release_session(&mut s0);
    e.release_session(&mut s1);
    assert_accounting_zero(&e, "バッチ失敗の後始末後");
    assert!(
        e.caches.iter().all(|c| c.len() == 0),
        "失敗したバッチの部分 KV が残っている"
    );

    // 以後のリクエストは正常に処理できる (詰まらない)。モデルは 1 回だけ失敗する。
    let out = run_full(&mut e, &msgs("t0"), &greedy(4));
    assert!(out.output_tokens > 0, "失敗後のリクエストが生成できていない");
    assert_accounting_zero(&e, "失敗後の正常リクエスト");
}
