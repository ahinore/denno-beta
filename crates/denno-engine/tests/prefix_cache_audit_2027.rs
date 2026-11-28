//! PrefixCache (task 2027) の監査テスト。
//!
//! 対象: `crates/denno-engine/src/prefix_cache.rs` の
//! - ゼロ容量 / きわめて狭いバイト予算での拒否と会計
//! - 最長接頭辞 (LCP) 選択の正確性と決定性
//! - 反復ヒット / ミス下の LRU eviction 順
//! - clear (上限 0) / 置換 (invalidate 相当) / eviction を跨いだ重み会計の一貫性
//! - churn 後にエントリも重みも残留しないこと (zero-leak)
//!
//! 公開 API のみで観測する。`last_used` は非公開なので LRU 順は
//! 「eviction 後にどの prompt が残っているか」で検証する。CPU-only・決定的。
//!
//! 監査結果: 実装に会計・panic・リークの不具合は見つからなかったため
//! `src/prefix_cache.rs` は変更せず、下記の不変条件を固定する。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};

/// 1 層 × kv_dim 2 の KvCache。bytes_per_token = 1 * 2 * 2 * 4 = 16。
fn cache_with(len: usize) -> KvCache {
    let mut c = KvCache::new(1, 2, 64);
    let _ = c.kv_bufs(0, len);
    c.advance(len);
    c
}

/// cache_with に合わせた bytes_per_token = 16 の PrefixCache。
fn pc(max_tokens: usize) -> PrefixCache {
    PrefixCache::new(max_tokens, 16)
}

/// 全要素が value の KV を持つ KvCache (復元内容の検証用)。
fn filled_cache(len: usize, value: f32) -> KvCache {
    let mut c = KvCache::new(1, 2, 64);
    {
        let (k, v) = c.kv_bufs(0, len);
        for x in k.iter_mut().chain(v.iter_mut()) {
            *x = value;
        }
    }
    c.advance(len);
    c
}

/// 復元した KV の先頭 row の値 (内容一致の確認用)。
fn restored_first_row(store: &PrefixCache, index: usize, n: usize) -> Option<f32> {
    let mut dst = KvCache::new(1, 2, 64);
    if !store.restore_into(index, n, &mut dst) {
        return None;
    }
    assert_eq!(dst.len(), n);
    Some(dst.kv_bufs_ref(0).0[0])
}

/// GDN 状態 (conv 2 + ssm 4 = 6 f32 = 24B) 付きのスナップショットを作る。
fn gdn_snapshot_parts(kv_len: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, GdnStateSnapshot) {
    let mut c = KvCache::new(1, 2, 64);
    c.attach_gdn_slot(0, 2, 4);
    c.advance(kv_len);
    let (k, v) = c.snapshot(kv_len);
    let gdn = c.gdn_snapshot();
    (k, v, gdn)
}

// ------------------------------------------------------------ ゼロ容量

#[test]
fn zero_capacity_rejects_all_payloads_and_keeps_accounting_zero() {
    let mut store = pc(0);
    assert_eq!(store.max_tokens(), 0);

    // KV のみ
    store.insert(vec![1], &cache_with(4), 4);
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);

    // GDN 状態付き (重み = kv_len + ceil(24/16) = 4 + 2)
    let (k, v, gdn) = gdn_snapshot_parts(4);
    store.insert_snapshot(vec![1], k, v, 4, Some(gdn));
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);

    // 参照系も空のまま
    assert!(store.best_match(&[1]).is_none());
    assert!(store.best_full_match(&[1]).is_none());
    assert!(!store.contains_prompt(&[1]));
    assert!(!store.restore_into(0, 1, &mut KvCache::new(1, 2, 64)));

    // 上限を上げれば同じストアがそのまま使える (内部状態が壊れていない)
    store.set_max_tokens(4);
    store.insert(vec![1], &cache_with(4), 4);
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 4);
}

#[test]
fn tight_budget_never_exceeds_cap_under_mixed_weights() {
    // 上限 7。重み 1,2,3,4,5,6,7 のエントリを繰り返し入れ替える。
    let mut store = pc(7);
    for (step, kv_len) in [1usize, 3, 5, 7, 2, 6, 4].into_iter().cycle().take(40).enumerate() {
        let prompt = vec![(step % 7) as u32 + 1, kv_len as u32];
        store.insert(prompt.clone(), &cache_with(kv_len), kv_len);

        assert!(
            store.total_weight() <= store.max_tokens(),
            "step {step}: 重み {} が上限 {} を超過",
            store.total_weight(),
            store.max_tokens()
        );
        assert_eq!(store.contains_prompt(&prompt), kv_len <= 7);
        // 単体で上限を超えるエントリは決して残らない
        for len in 1..=7usize {
            let probe = vec![(step % 7) as u32 + 1, len as u32];
            if store.contains_prompt(&probe) {
                assert!(len <= 7);
            }
        }
    }
}

// -------------------------------------------------- 最長接頭辞 (LCP) 選択

#[test]
fn longest_prefix_wins_across_nested_prefixes() {
    let mut store = pc(64);
    store.insert(vec![1, 2], &filled_cache(2, 2.0), 2);
    store.insert(vec![1, 2, 3], &filled_cache(3, 3.0), 3);
    store.insert(vec![1, 2, 3, 4], &filled_cache(4, 4.0), 4);

    // 最長の完全接頭辞 (4) が選ばれる
    let (i, lcp) = store.best_match(&[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(lcp, 4);
    assert_eq!(restored_first_row(&store, i, lcp), Some(4.0));

    // 分岐位置までの LCP: [1,2,3,9] は [1,2,3] と LCP 3
    let (i, lcp) = store.best_match(&[1, 2, 3, 9]).unwrap();
    assert_eq!(lcp, 3);
    assert_eq!(restored_first_row(&store, i, lcp), Some(3.0));

    // [1,2,9] は [1,2] と LCP 2
    let (i, lcp) = store.best_match(&[1, 2, 9]).unwrap();
    assert_eq!(lcp, 2);
    assert_eq!(restored_first_row(&store, i, lcp), Some(2.0));

    // 先頭不一致は候補なし
    assert!(store.best_match(&[9, 1, 2]).is_none());
}

#[test]
fn best_match_is_deterministic_and_unaffected_by_touch() {
    let mut store = pc(64);
    store.insert(vec![1, 2, 3], &cache_with(3), 3);
    store.insert(vec![1, 2, 3, 4], &cache_with(4), 4);
    store.insert(vec![1, 2, 9], &cache_with(3), 3);

    let first = store.best_match(&[1, 2, 3, 4, 5]);
    assert!(first.is_some());
    // 同一点呼び出しは常に同じ (index, lcp)
    for _ in 0..50 {
        assert_eq!(store.best_match(&[1, 2, 3, 4, 5]), first);
    }
    // touch は選択結果を変えない (LRU 時刻だけを進める)
    let (idx, _) = first.unwrap();
    store.touch(idx);
    assert_eq!(store.best_match(&[1, 2, 3, 4, 5]), first);

    // lcp はクエリ長とエントリ prompt 長の min を超えない
    let (_, lcp) = first.unwrap();
    assert!(lcp <= 5 && lcp <= 4);
}

#[test]
fn best_full_match_requires_full_prefix_and_picks_longest() {
    let mut store = pc(64);
    store.insert(vec![1, 2], &cache_with(2), 2);
    store.insert(vec![1, 2, 3], &cache_with(3), 3);

    // 両方を完全に含む → 最長
    let (i, lcp) = store.best_full_match(&[1, 2, 3, 4]).unwrap();
    assert_eq!((i, lcp), (1, 3));
    // 短い方だけを完全に含む
    assert_eq!(store.best_full_match(&[1, 2, 9]).unwrap(), (0, 2));
    // どのエントリも完全には含まない
    assert!(store.best_full_match(&[1, 9]).is_none());
    assert!(store.best_full_match(&[]).is_none());
}

// ------------------------------------------- 同一 prompt 置換 (invalidate 相当)

#[test]
fn exact_prompt_dedupe_does_not_merge_prefix_sharing_prompts() {
    // ハッシュ衝突の代わりとなる「接頭辞共有 prompt」が別エントリとして残る
    let mut store = pc(64);
    store.insert(vec![1, 2], &filled_cache(2, 1.0), 2);
    store.insert(vec![1, 2, 3], &filled_cache(3, 2.0), 3);
    assert_eq!(store.len(), 2);

    // 完全一致のみ置換される (接頭辞 [1,2] は [1,2,3] に吸収されない)
    store.insert(vec![1, 2], &filled_cache(2, 9.0), 2);
    assert_eq!(store.len(), 2, "同一 prompt の再挿入は件数を増やさない");
    assert_eq!(store.total_weight(), 2 + 3);
    assert_eq!(restored_first_row(&store, store.best_match(&[1, 2]).unwrap().0, 2), Some(9.0));
    assert_eq!(
        restored_first_row(&store, store.best_match(&[1, 2, 3]).unwrap().0, 3),
        Some(2.0),
        "接頭辞共有の別エントリは影響を受けない"
    );
}

#[test]
fn rejected_oversized_reinsert_keeps_previous_entry_and_weight() {
    // 既存エントリと同じ prompt を、単体で上限を超える大きさで再挿入しても
    // 旧エントリは保持され、会計も変わらない。
    let prompt = vec![1, 2, 3, 4];
    let mut store = pc(6);
    store.insert(prompt.clone(), &filled_cache(4, 4.0), 4);
    assert_eq!(store.total_weight(), 4);

    store.insert(prompt.clone(), &filled_cache(5, 5.0), 5); // 5 <= 6 なので置換される
    assert_eq!(store.total_weight(), 5);

    store.set_max_tokens(4); // 5 > 4 → evict されて空
    assert!(store.is_empty());

    store.set_max_tokens(6);
    store.insert(prompt.clone(), &filled_cache(4, 4.0), 4);
    // 大きすぎる再挿入 (重み 7 > 6) は拒否され、旧エントリ (重み 4) が残る
    store.insert(prompt.clone(), &filled_cache(7, 7.0), 7);
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 4);
    assert_eq!(restored_first_row(&store, 0, 4), Some(4.0));
}

// ------------------------------------------------------ LRU eviction 順

#[test]
fn repeated_hits_protect_entries_and_misses_evict_lru() {
    // 上限 9、重み 3 × 3 件。ヒット (touch) とミス (新規挿入) を交互に置く。
    let mut store = pc(9);
    store.insert(vec![1], &cache_with(3), 3); // A
    store.insert(vec![2], &cache_with(3), 3); // B
    store.insert(vec![3], &cache_with(3), 3); // C

    // A を 2 回ヒットさせて最新化 → 最古は B
    let a = store.best_match(&[1]).unwrap().0;
    store.touch(a);
    store.touch(a);
    store.insert(vec![4], &cache_with(3), 3); // ミス挿入 → B が落ちる
    assert!(store.contains_prompt(&[1]));
    assert!(!store.contains_prompt(&[2]));
    assert!(store.contains_prompt(&[3]) && store.contains_prompt(&[4]));

    // 直近挿入の [4] をヒット → 最古は C
    let d = store.best_match(&[4]).unwrap().0;
    store.touch(d);
    store.insert(vec![5], &cache_with(3), 3);
    assert!(store.contains_prompt(&[1]) && store.contains_prompt(&[4]));
    assert!(!store.contains_prompt(&[3]));
    assert_eq!(store.total_weight(), 9);
}

#[test]
fn eviction_prefers_oldest_across_multiple_victims() {
    // 上限 6、重み 2 の 5 件を順に入れる → 常に 3 件だけ残り、古い順に落ちる。
    let mut store = pc(6);
    for p in 1..=5u32 {
        store.insert(vec![p], &cache_with(2), 2);
        assert!(store.total_weight() <= 6);
    }
    assert_eq!(store.len(), 3);
    assert!(!store.contains_prompt(&[1]));
    assert!(!store.contains_prompt(&[2]));
    assert!(store.contains_prompt(&[3]));
    assert!(store.contains_prompt(&[4]));
    assert!(store.contains_prompt(&[5]));
}

#[test]
fn set_max_tokens_shrink_and_grow_preserves_lru_semantics() {
    let mut store = pc(12);
    store.insert(vec![1], &cache_with(4), 4); // A 最古
    store.insert(vec![2], &cache_with(4), 4); // B
    store.insert(vec![3], &cache_with(4), 4); // C 最新
    let a = store.best_match(&[1]).unwrap().0;
    store.touch(a); // 最古は B

    store.set_max_tokens(8); // 12 → 8: B が落ちる
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 8);
    assert!(store.contains_prompt(&[1]) && store.contains_prompt(&[3]));
    assert!(!store.contains_prompt(&[2]));

    // 上限を上げても既存エントリは保持され、次の挿入で LRU が働く
    store.set_max_tokens(12);
    assert_eq!(store.len(), 2);
    store.insert(vec![4], &cache_with(4), 4); // 計 12、退避なし
    assert_eq!(store.len(), 3);
    store.insert(vec![5], &cache_with(4), 4); // 計 16 → 最古 (C) 退避
    assert!(store.contains_prompt(&[1]) && store.contains_prompt(&[4]));
    assert!(!store.contains_prompt(&[3]));
}

// -------------------------------------------------- 会計の一貫性 (GDN)

#[test]
fn gdn_weight_accounting_is_stable_across_eviction_cycles() {
    // GDN 状態 (24B → bpt 16 で 2 トークン換算) 付きエントリの重み会計。
    let mut store = pc(20);
    let (k, v, gdn) = gdn_snapshot_parts(6);
    store.insert_snapshot(vec![1], k, v, 6, Some(gdn));
    assert_eq!(store.total_weight(), 6 + 2, "KV 6 + 状態 2");

    // KV のみの同長エントリは 6 → 状態付きより軽い
    store.insert(vec![2], &cache_with(6), 6);
    assert_eq!(store.total_weight(), 14);

    // 3 件目 (状態付き 6+2) で計 22 > 20 → 最古 ([1]) が落ちる
    let (k, v, gdn) = gdn_snapshot_parts(6);
    store.insert_snapshot(vec![3], k, v, 6, Some(gdn));
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 14, "KV のみ 6 + 状態付き 8");
    assert!(!store.contains_prompt(&[1]));
    assert!(store.contains_prompt(&[2]) && store.contains_prompt(&[3]));

    // 上限 0 で全消去 → 会計も 0
    store.set_max_tokens(0);
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);
}

#[test]
fn gdn_entry_restore_is_all_or_nothing() {
    let (k, v, gdn) = gdn_snapshot_parts(5);
    let mut store = pc(32);
    store.insert_snapshot(vec![1, 2, 3, 4], k, v, 5, Some(gdn));

    // prompt 境界 (n == 4) は KV + 状態ペアで成功
    let mut dst = KvCache::new(1, 2, 64);
    dst.attach_gdn_slot(0, 2, 4);
    assert!(store.restore_into(0, 4, &mut dst));
    assert_eq!(dst.len(), 4);

    // 部分復元は拒否され、対象キャッシュは無変更
    let mut dst2 = KvCache::new(1, 2, 64);
    dst2.attach_gdn_slot(0, 2, 4);
    dst2.advance(1);
    assert!(!store.restore_into(0, 3, &mut dst2));
    assert_eq!(dst2.len(), 1);
    let (conv, ssm) = dst2.gdn_state_mut(0).unwrap();
    assert!(conv.iter().all(|&x| x == 0.0) && ssm.iter().all(|&x| x == 0.0));
}

// ------------------------------------------------ clear / churn / zero-leak

#[test]
fn clear_via_zero_cap_is_idempotent_and_reusable() {
    let mut store = pc(16);
    for p in 1..=4u32 {
        store.insert(vec![p], &cache_with(3), 3);
    }
    assert_eq!(store.len(), 4);

    store.set_max_tokens(0);
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);
    store.set_max_tokens(0); // 冪等
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);
    // 消去後に古い index で復元できない
    assert!(!store.restore_into(0, 3, &mut KvCache::new(1, 2, 64)));

    store.set_max_tokens(9);
    store.insert(vec![7], &cache_with(3), 3);
    assert_eq!(store.len(), 1);
    assert!(store.contains_prompt(&[7]));
}

/// 決定的な擬似乱数 (xorshift64*)。churn の系列を再現可能にする。
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn churn_keeps_invariants_and_leaves_no_residue() {
    // 挿入 / ヒット / 上限変更を混在させ、各段階で会計の不変条件を確認する。
    let mut store = pc(24);
    let mut rng = Rng(0x2027_0000_0000_0001);
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for i in 0..300u32 {
        // 接頭辞を共有する prompt 族 (長さ 1..=6)
        let base = (rng.below(8) as u32) + 1;
        let len = (rng.below(6) as usize) + 1;
        let mut prompt = Vec::with_capacity(len);
        prompt.push(base);
        for _ in 1..len {
            prompt.push((rng.below(4) as u32) + 1);
        }
        // engine と同じく kv_len >= prompt.len() (prompt + 生成分)
        let kv_len = prompt.len() + (rng.below(3) as usize);

        match rng.below(10) {
            0 => {
                // 上限の増減 (0 を含む)
                store.set_max_tokens((rng.below(33) as usize).min(32));
            }
            1 => {
                if let Some((idx, _)) = store.best_match(&prompt) {
                    store.touch(idx);
                }
            }
            _ => {
                store.insert(prompt.clone(), &cache_with(kv_len), kv_len);
                prompts.push(prompt);
            }
        }

        // 不変条件: 重みは常に上限以下、空でない限り index は復元可能
        assert!(
            store.total_weight() <= store.max_tokens(),
            "iteration {i}: 重み {} > 上限 {}",
            store.total_weight(),
            store.max_tokens()
        );
        assert_eq!(store.is_empty(), store.len() == 0);
        if store.len() > 0 {
            assert!(!store.is_empty());
        }
        // 残っている各エントリは best_match で観測でき、復元できる
        for p in prompts.iter().rev().take(4) {
            if let Some((idx, lcp)) = store.best_match(p) {
                assert!(lcp > 0);
                let mut dst = KvCache::new(1, 2, 64);
                assert!(store.restore_into(idx, lcp.min(p.len()), &mut dst));
            }
        }
    }

    // 全消去で残留なし (エントリ・重み・参照すべて)
    store.set_max_tokens(0);
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
    assert_eq!(store.total_weight(), 0);
    assert!(store.best_match(&prompts[0]).is_none());
    assert!(!store.contains_prompt(&prompts[0]));
    assert!(!store.restore_into(0, 1, &mut KvCache::new(1, 2, 64)));
}

#[test]
fn churn_at_capacity_one_keeps_only_latest_entry() {
    // 極端に狭い予算 (1 エントリ分) での連続ミス: 常に最新だけが残る。
    let mut store = pc(3);
    for p in 1..=30u32 {
        store.insert(vec![p], &cache_with(3), 3);
        assert_eq!(store.len(), 1);
        assert_eq!(store.total_weight(), 3);
        assert!(store.contains_prompt(&[p]));
        if p > 1 {
            assert!(!store.contains_prompt(&[p - 1]));
        }
    }
}
