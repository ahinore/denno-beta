//! task 3884: KV-radix / prefix-cache の境界 (0 一致・完全一致・index 0 /
//! index N-1 の分岐・同一トークンの反復・打ち切り後のロールバック・上限下の
//! 同時 eviction) を決定的な CPU テストで pin する。
//!
//! 対象は公開 API のみ (`PrefixCache` / `KvCache` / `Engine` の
//! begin_completion → install_session → step_chat → release_session)。
//! GPU・外部モデル・ネットワーク・環境変数は使わない。トークン列は
//! `t0`..`t15` の生プロンプト (`begin_completion` は chat template を通さない)
//! で厳密に組み立てる。
//!
//! 固定する不変条件:
//!
//! I1. **LCP の 2 段クランプ**。`PrefixCache::best_match` / `best_full_match` の
//!     生 LCP は `min(entry.prompt.len(), query.len())` 以下 (完全一致なら
//!     query 全長を返す)。エンジンは「最後の 1 トークンは logits のために必ず
//!     forward する」ので `cap = prompt_len - 1` でクランプし、再利用長
//!     (`ChatOutput::cache_read_input_tokens` / `reused_prefix_tokens`) は
//!     **必ず `prompt_len - 1` 以下**になる。cache 側と engine 側を別々に pin する。
//! I2. **出力の exactness**。Entry / Live / None のどの経路でも、出力は
//!     キャッシュ無しのフレッシュ実行と完全一致する。KV 内容に依存する
//!     `kv_sensitive_engine` を使うので、KV 行の復元・巻き戻しが 1 行でも
//!     ずれれば greedy 列が変わる。
//! I3. **打ち切り後のロールバック**。decode 途中で release したセッションは
//!     busy / 予約トークンを残さず、次の実行は reset + full prefill で
//!     長さ・状態 (GDN) を戻し、出力はフレッシュ実行と一致する。
//!     インストール自体が拒否された場合も予約を残さない。
//! I4. **上限下の同時 eviction**。複数セッションを交互に挿入しても
//!     `total_weight <= max_tokens` を破らず、直近に挿入したエントリを
//!     自分で追い出さない。
//!
//! 監査結果: 境界・会計の不具合は見つからなかった (実装変更なし)。下記が
//! 現在の契約である。

use denno_engine::engine::Engine;
use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::PrefixCache;
use denno_engine::testutil::{dummy_engine, kv_sensitive_engine, recurrent_engine};
use denno_engine::{ChatOutput, GenParams, PrefixHit};

// ---------------------------------------------------------------------------
// ヘルパ
// ---------------------------------------------------------------------------

fn params(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0), // greedy (決定的)
        ..Default::default()
    }
}

/// 生プロンプトを最後まで流し、出力を返す。prefill は必ず 1 回で終わらない
/// (= 最後のトークンまで forward してから decode に入る) ことを前提にする。
fn run(e: &mut Engine, prompt: &str, max_tokens: usize) -> ChatOutput {
    let mut s = e
        .begin_completion(prompt, &params(max_tokens))
        .expect("begin_completion");
    e.install_session(&mut s).expect("install_session");
    assert!(
        !e.step_chat(&mut s, &mut |_| {}).expect("prefill step"),
        "prefill で完了した (max_tokens の前提が崩れた)"
    );
    while !e.step_chat(&mut s, &mut |_| {}).expect("decode step") {}
    e.release_session(&mut s);
    s.into_output()
}

/// キャッシュ無しのフレッシュ実行 (参照値)。
fn fresh_ref(prompt: &str, max_tokens: usize) -> ChatOutput {
    let mut e = kv_sensitive_engine("edges3884-ref", None).expect("reference engine");
    run(&mut e, prompt, max_tokens)
}

/// 1 層 × kv_dim 2 の KvCache。bytes_per_token = 1*2*2*4 = 16。
fn cache_with(len: usize) -> KvCache {
    let mut c = KvCache::new(1, 2, 64);
    let _ = c.kv_bufs(0, len);
    c.advance(len);
    c
}

/// cache_with の KvCache に合わせた bytes_per_token = 16 の PrefixCache。
fn pc(max_tokens: usize) -> PrefixCache {
    PrefixCache::new(max_tokens, 16)
}

/// 決定的な擬似乱数 (xorshift64*)。テストの再現性のためだけに使う。
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, m: usize) -> usize {
        (self.next() % m as u64) as usize
    }
}

/// token id 列を生プロンプト文字列へ (t0..t15 のみ)。
fn tokens_to_text(ids: &[u32]) -> String {
    ids.iter()
        .map(|t| format!("t{t}"))
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// 1. cache 側の生 LCP: 0 一致 / 完全一致 / index 0 / N-1 / 反復トークン
// ---------------------------------------------------------------------------

/// `best_match` は生の LCP (完全一致なら query 全長) を返す。エンジン側の
/// `prompt_len - 1` クランプはこの上に乗る別の契約 (下のエンジン試験で pin)。
#[test]
fn cache_boundary_lcps_are_exact() {
    let mut store = pc(100);
    store.insert(vec![1, 2, 3, 4], &cache_with(4), 4);

    // 0 一致 = index 0 で分岐。LCP 0 のエントリは候補にならない。
    assert_eq!(store.best_match(&[9, 2, 3, 4]), None);
    // index N-1 で分岐: N-1 = 3 まで一致。
    assert_eq!(store.best_match(&[1, 2, 3, 9]), Some((0, 3)));
    // 完全一致: 生 LCP は query 全長 (4)。ここを 3 に切り詰めるのはエンジンの責務。
    assert_eq!(store.best_match(&[1, 2, 3, 4]), Some((0, 4)));
    // query がエントリより長い: エントリ全長で頭打ち。
    assert_eq!(store.best_match(&[1, 2, 3, 4, 5]), Some((0, 4)));

    // 反復トークンは「位置ごと」に数える (出現回数では数えない)。
    store.insert(vec![5, 5, 5, 5], &cache_with(4), 4);
    assert_eq!(
        store.best_match(&[5, 5, 5, 6]),
        Some((1, 3)),
        "末尾だけ不一致"
    );
    assert_eq!(
        store.best_match(&[5, 5, 6, 5]),
        Some((1, 2)),
        "index 2 で不一致"
    );
    assert_eq!(
        store.best_match(&[5, 6, 5, 5]),
        Some((1, 1)),
        "index 1 で不一致"
    );
    assert_eq!(store.best_match(&[5, 5, 5, 5]), Some((1, 4)), "完全一致");

    // best_full_match は「エントリ全長が query の接頭辞」のときだけ。
    assert_eq!(store.best_full_match(&[1, 2, 3, 4, 5]), Some((0, 4)));
    assert_eq!(
        store.best_full_match(&[1, 2, 3, 9]),
        None,
        "N-1 分岐は完全一致でない"
    );
    assert_eq!(
        store.best_full_match(&[1, 2, 3, 4]),
        Some((0, 4)),
        "同一列も完全一致"
    );
    assert_eq!(store.best_full_match(&[5, 5, 5, 5, 5]), Some((1, 4)));
}

/// `restore_into` は成功時に長さを n ちょうどにし、拒否時は復元先を一切
/// 変えない (打ち切りロールバックの土台)。
#[test]
fn cache_restore_sets_exact_length_and_rejects_without_mutation() {
    let mut src = KvCache::new(1, 2, 64);
    {
        let (k, v) = src.kv_bufs(0, 6);
        for (i, x) in k.iter_mut().enumerate() {
            *x = i as f32;
        }
        for (i, x) in v.iter_mut().enumerate() {
            *x = 100.0 + i as f32;
        }
    }
    src.advance(6);
    let mut store = pc(100);
    store.insert(vec![1, 2, 3, 4, 5, 6], &src, 6);
    let src_k = src.kv_bufs_ref(0).0.to_vec();

    // 復元先には 5 行のゴミを入れておく。
    let mut dst = KvCache::new(1, 2, 64);
    {
        let (k, v) = dst.kv_bufs(0, 5);
        k.fill(-1.0);
        v.fill(-2.0);
    }
    dst.advance(5);

    assert!(store.restore_into(0, 4, &mut dst));
    assert_eq!(
        dst.len(),
        4,
        "復元後の長さは n ちょうど (古い 5 行は残らない)"
    );
    assert_eq!(
        &dst.kv_bufs_ref(0).0[0..8],
        &src_k[0..8],
        "先頭 4 行はエントリと一致"
    );

    // n = 0 / n > prompt.len は拒否。長さも行内容も変わらない。
    let before_len = dst.len();
    let before = dst.kv_bufs_ref(0).0[..8].to_vec();
    assert!(
        !store.restore_into(0, 0, &mut dst),
        "n=0 は復元でなく reset"
    );
    assert!(!store.restore_into(0, 7, &mut dst), "prompt 全長を超える n");
    assert_eq!(dst.len(), before_len, "拒否で長さが変わった");
    assert_eq!(
        &dst.kv_bufs_ref(0).0[..8],
        &before[..],
        "拒否で行が変わった"
    );
}

// ---------------------------------------------------------------------------
// 2. エンジン: LCP は prompt_len - 1 を超えない
// ---------------------------------------------------------------------------

/// 完全一致の再送でも最後の 1 トークンは forward される (cap = len-1)。
#[test]
fn engine_clamps_exact_full_match_to_len_minus_one() {
    let mut e = kv_sensitive_engine("edges3884-exact", None).expect("engine");
    let first = run(&mut e, "t0 t1 t2 t3", 3);
    assert_eq!(first.cache_read_input_tokens, 0, "初回はフル prefill");

    let again = run(&mut e, "t0 t1 t2 t3", 3);
    assert_eq!(again.input_tokens, 4);
    assert_eq!(
        again.cache_read_input_tokens, 3,
        "完全一致でも prompt_len - 1 までしか再利用しない"
    );
    assert!(
        again.cache_read_input_tokens <= again.input_tokens - 1,
        "cached LCP が prompt_len - 1 を超えた"
    );
    assert_eq!(again, first, "再利用しても出力は一致");
    assert!(matches!(
        e.last_prefix_hit(),
        PrefixHit::Live | PrefixHit::Entry
    ));

    // 1 トークンのプロンプトは cap = 0 なので再利用は常に 0。
    let mut e1 = dummy_engine("edges3884-one", None).expect("engine");
    let a = run(&mut e1, "t3", 3);
    let b = run(&mut e1, "t3", 3);
    assert_eq!(b.cache_read_input_tokens, 0, "1 トークンでは再利用できない");
    assert_eq!(b, a);
}

/// index N-1 の分岐は最大の再利用 (len-1)、index 0 の分岐は 0。
/// どちらも出力はフレッシュ実行と一致する (KV 依存モデルで行の正しさも見る)。
#[test]
fn engine_divergence_at_index0_and_last_index() {
    let mut e = kv_sensitive_engine("edges3884-diverge", None).expect("engine");
    let first = run(&mut e, "t1 t2 t3 t4", 3);
    assert_eq!(first.cache_read_input_tokens, 0);

    // index N-1 (最後) だけ不一致 → 3 = len-1 を再利用。
    let last = run(&mut e, "t1 t2 t3 t9", 3);
    assert_eq!(last.cache_read_input_tokens, 3, "N-1 分岐で最大の再利用");
    assert_eq!(last, fresh_ref("t1 t2 t3 t9", 3), "N-1 分岐の出力が不一致");
    assert!(matches!(
        e.last_prefix_hit(),
        PrefixHit::Live | PrefixHit::Entry
    ));

    // index 0 で不一致 → 0 (full prefill)。
    let zero = run(&mut e, "t9 t2 t3 t4", 3);
    assert_eq!(
        zero.cache_read_input_tokens, 0,
        "index 0 分岐は再利用しない"
    );
    assert_eq!(e.last_prefix_hit(), PrefixHit::None);
    assert_eq!(zero, fresh_ref("t9 t2 t3 t4", 3));
}

/// 同一トークンの反復でも LCP は位置で数え、再利用長は len-1 以下。
#[test]
fn engine_repeated_tokens_count_positionally() {
    let mut e = kv_sensitive_engine("edges3884-repeat", None).expect("engine");
    let _ = run(&mut e, "t5 t5 t5 t5", 3);

    let exact = run(&mut e, "t5 t5 t5 t5", 3);
    assert_eq!(exact.cache_read_input_tokens, 3, "完全一致でも len-1");
    assert_eq!(exact, fresh_ref("t5 t5 t5 t5", 3));

    let last = run(&mut e, "t5 t5 t5 t6", 3);
    assert_eq!(last.cache_read_input_tokens, 3, "末尾だけ不一致");
    assert_eq!(last, fresh_ref("t5 t5 t5 t6", 3));

    let mid = run(&mut e, "t5 t5 t6 t5", 3);
    assert_eq!(mid.cache_read_input_tokens, 2, "index 2 で不一致 → LCP 2");
    assert_eq!(mid, fresh_ref("t5 t5 t6 t5", 3));

    let head = run(&mut e, "t5 t6 t5 t5", 3);
    assert_eq!(head.cache_read_input_tokens, 1, "index 1 で不一致 → LCP 1");
    assert_eq!(head, fresh_ref("t5 t6 t5 t5", 3));
}

// ---------------------------------------------------------------------------
// 3. 打ち切り (abort) / 拒否後のロールバック: 長さ・状態・スロット会計
// ---------------------------------------------------------------------------

/// decode 途中で release しても busy / 予約が残らず、次の実行は reset +
/// full prefill で KV 長と GDN 状態を戻す (スロットリーク無し)。
#[test]
fn aborted_generation_rolls_back_length_state_and_slot_accounting() {
    let mut e = recurrent_engine("edges3884-abort", None).expect("engine");
    let prompt = "t0 t1 t2 t3";
    let prompt_len = 4;
    let max_tokens = 8;

    let mut s = e
        .begin_completion(prompt, &params(max_tokens))
        .expect("begin_completion");
    e.install_session(&mut s).expect("install_session");
    assert_eq!(e.slot_busy_count(), 1);
    assert_eq!(e.slot_reserved_total(), prompt_len + max_tokens);

    assert!(!e.step_chat(&mut s, &mut |_| {}).expect("prefill"));
    assert_eq!(
        e.caches.iter().map(|c| c.len()).max(),
        Some(prompt_len),
        "prefill 直後の KV 長"
    );
    // 1..=2 decode ステップ (モデルが EOS を出したらそこで止まる)。
    let mut steps = 0;
    while steps < 2 {
        steps += 1;
        if e.step_chat(&mut s, &mut |_| {}).expect("decode") {
            break;
        }
    }
    assert!(steps >= 1, "decode が 1 ステップも進まなかった");
    assert!(
        e.caches.iter().any(|c| c.len() > prompt_len),
        "decode 行が残っていない (前提が崩れた)"
    );

    // 打ち切り (クライアント切断相当)。
    e.release_session(&mut s);
    assert_eq!(e.slot_busy_count(), 0, "打ち切りで busy スロットが漏れた");
    assert_eq!(e.slot_reserved_total(), 0, "打ち切りで予約トークンが漏れた");
    for slot in 0..e.slot_count() {
        assert_eq!(e.slot_reserved(slot), 0, "slot {slot} の予約が残っている");
    }
    assert!(
        e.caches.iter().any(|c| c.len() > prompt_len),
        "解放で decode 行まで消えた (live 再利用の前提が崩れた)"
    );

    // 同一 prompt の再実行: 再帰モデルは decode 残骸を再利用できないので
    // reset + full prefill。KV 長・GDN 状態が戻り、出力はフレッシュと一致。
    let mut s2 = e
        .begin_completion(prompt, &params(3))
        .expect("begin_completion 2");
    e.install_session(&mut s2).expect("install_session 2");
    assert!(!e.step_chat(&mut s2, &mut |_| {}).expect("prefill 2"));
    assert_eq!(
        e.caches.iter().map(|c| c.len()).max(),
        Some(prompt_len),
        "abort の decode 行が reset で消えていない (長さが戻らない)"
    );
    while !e.step_chat(&mut s2, &mut |_| {}).expect("decode 2") {}
    e.release_session(&mut s2);
    let out = s2.into_output();
    assert_eq!(out.cache_read_input_tokens, 0, "abort 残骸を再利用した");
    assert_eq!(e.last_prefix_hit(), PrefixHit::None);

    let mut fresh = recurrent_engine("edges3884-abort-ref", None).expect("reference engine");
    assert_eq!(
        out,
        run(&mut fresh, prompt, 3),
        "abort 後の出力がフレッシュと不一致"
    );

    // 後始末後も会計はゼロのまま。
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}

/// インストールが予算で拒否された場合も、予約 / busy を残さない。
#[test]
fn rejected_install_leaves_no_slot_reservation() {
    let mut e = dummy_engine("edges3884-reject", None).expect("engine");
    let mut s = e
        .begin_completion("t0 t1", &params(2))
        .expect("begin_completion");

    e.set_kv_budget_bytes(Some(0));
    let err = e
        .install_session(&mut s)
        .expect_err("予算 0 では拒否される");
    assert!(
        err.to_string().contains("KV 予算超過"),
        "想定外のエラー: {err}"
    );
    assert_eq!(e.slot_busy_count(), 0, "拒否で busy スロットが漏れた");
    assert_eq!(e.slot_reserved_total(), 0, "拒否で予約トークンが漏れた");

    // 予算を戻せば同じセッションを普通に常駐できる (失敗が状態を汚していない)。
    e.set_kv_budget_bytes(None);
    e.install_session(&mut s)
        .expect("install after budget restore");
    assert_eq!(e.slot_busy_count(), 1);
    while !e.step_chat(&mut s, &mut |_| {}).expect("decode") {}
    e.release_session(&mut s);
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}

// ---------------------------------------------------------------------------
// 4. 上限下の同時 eviction
// ---------------------------------------------------------------------------

/// 6 セッションを交互に挿入 + touch しても重みが上限を超えず、直近に
/// 挿入したエントリを自分で追い出さない (予算 12 / 各 4 → 最大 3 本)。
#[test]
fn interleaved_inserts_respect_cap_and_keep_newest() {
    let mut store = pc(12);
    let prompts: Vec<Vec<u32>> = (1..=6u32).map(|i| vec![i; 4]).collect();
    for round in 0..5usize {
        for p in &prompts {
            store.insert(p.clone(), &cache_with(4), 4);
            assert!(
                store.total_weight() <= store.max_tokens(),
                "round {round}: 重みが上限を超えた"
            );
            assert_eq!(store.len(), store.entries().len());
            assert!(store.len() <= 3, "各エントリの重み 4 / 上限 12 で 3 本超え");
            assert!(
                store.contains_prompt(p),
                "round {round}: 直近の挿入が自分自身の eviction で消えた"
            );
            if store.len() > 1 {
                store.touch((round + p[0] as usize) % store.len());
            }
            assert!(
                store.total_weight() <= store.max_tokens(),
                "round {round}: touch 後に上限を超えた"
            );
        }
    }
    assert_eq!(store.total_weight(), 12, "上限ちょうどまで使えていない");
    // 残ったエントリはどれも自分自身に完全一致する (索引が壊れていない)。
    for entry in store.entries() {
        assert_eq!(
            store.best_match(&entry.prompt).map(|(_, l)| l),
            Some(entry.prompt.len())
        );
    }
}

/// エンジンで予算を絞って複数セッションを交互に流しても、出力はフレッシュと
/// 一致し、エントリ数が予算を超えない。上限 0 で全捨て → full prefill。
#[test]
fn engine_budget_eviction_never_corrupts_output() {
    let mut e = kv_sensitive_engine("edges3884-evict", None).expect("engine");
    e.set_prefix_cache_max_tokens(8); // 4 トークンのエントリは 2 本まで

    let prompts = [
        "t0 t1 t2 t3",
        "t4 t5 t6 t7",
        "t0 t1 t2 t9",
        "t8 t8 t8 t8",
        "t0 t1 t2 t3",
        "t4 t5 t6 t7",
    ];
    for p in prompts {
        let out = run(&mut e, p, 3);
        assert!(
            out.cache_read_input_tokens <= out.input_tokens - 1,
            "{p}: cap 違反"
        );
        assert!(
            e.prefix_cache_entries() <= 2,
            "{p}: 予算 8 / 重み 4 で 2 本を超えた ({})",
            e.prefix_cache_entries()
        );
        assert_eq!(out, fresh_ref(p, 3), "{p}: eviction 後の出力が不一致");
    }

    // 上限 0 は全 eviction。次の実行は full prefill で一致する。
    e.set_prefix_cache_max_tokens(0);
    assert_eq!(e.prefix_cache_entries(), 0);
    let out = run(&mut e, "t0 t1 t2 t3", 3);
    assert_eq!(out.cache_read_input_tokens, 0);
    assert_eq!(out, fresh_ref("t0 t1 t2 t3", 3));
}

// ---------------------------------------------------------------------------
// 5. 決定的な混在 fuzz: 交互実行 + 予算変更でも exactness と cap を保つ
// ---------------------------------------------------------------------------

/// 160 ステップの交互実行 (末尾 1 トークン変更 / 延長 / 無関係) と予算変更を
/// 混ぜても、各ステップの出力はフレッシュ実行と一致し、再利用長は
/// `prompt_len - 1` 以下、エントリ数は予算以下。
#[test]
fn randomized_interleaving_matches_fresh_and_respects_cap() {
    let mut e = kv_sensitive_engine("edges3884-fuzz", None).expect("engine");
    let mut rng = Rng::new(0x3884_0000_0000_0001);
    let budgets = [0usize, 4, 8, 16, 64];
    let mut budget = 64usize;
    e.set_prefix_cache_max_tokens(budget);

    for step in 0..160usize {
        let n = 2 + rng.below(9); // 2..=10 トークン
        let base: Vec<u32> = (0..n).map(|_| rng.below(10) as u32).collect();
        let prompt: Vec<u32> = match step % 3 {
            // 末尾 1 トークンだけ変える (LCP = len-1)
            0 => {
                let mut p = base.clone();
                let last = p.len() - 1;
                p[last] = (p[last] + 1) % 10;
                p
            }
            // 1 トークン延長 (前回の完全接頭辞)
            1 => {
                let mut p = base.clone();
                p.push(rng.below(10) as u32);
                p
            }
            // 無関係
            _ => base,
        };
        let text = tokens_to_text(&prompt);

        let out = run(&mut e, &text, 2);
        assert!(
            out.cache_read_input_tokens <= out.input_tokens.saturating_sub(1),
            "step {step}: cached LCP {} が prompt_len - 1 を超えた ({prompt:?})",
            out.cache_read_input_tokens
        );
        assert_eq!(
            out,
            fresh_ref(&text, 2),
            "step {step}: 出力がフレッシュと不一致 ({prompt:?})"
        );

        if step % 17 == 0 {
            budget = budgets[rng.below(budgets.len())];
            e.set_prefix_cache_max_tokens(budget);
        }
        if budget == 0 {
            assert_eq!(
                e.prefix_cache_entries(),
                0,
                "step {step}: 予算 0 でエントリが残る"
            );
        } else {
            assert!(
                e.prefix_cache_entries() <= budget,
                "step {step}: エントリ数 {} が予算 {budget} を超えた",
                e.prefix_cache_entries()
            );
        }
    }
}
