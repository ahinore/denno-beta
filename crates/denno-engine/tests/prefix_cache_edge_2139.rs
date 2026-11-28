//! `denno_engine::prefix_cache::PrefixCache` の公開 API 境界テスト (task 2139)。
//!
//! 対象: マルチセッション共有 (複数 prompt の交互保持)・完全一致と部分一致の
//! 長さ・空 prompt の照会・同一キーの反復挿入/上書き・clear/reset 相当
//! (`set_max_tokens(0)`) の統計不変条件・容量上限下の LRU eviction。
//!
//! `src/prefix_cache.rs` の単体テスト (P917) と `prefix_cache_edge_1429.rs` を
//! 補完し、公開 API だけで観測できる振る舞いを固定する。CPU-only・決定的。
//!
//! `last_used` は非公開なので、LRU 順序は eviction 後に残ったエントリを
//! `contains_prompt` / `best_match` / `len` / `total_weight` で観測する。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::PrefixCache;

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

/// 全 K/V を value で埋めた KvCache (復元内容の検証用)。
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

// ------------------------------------------------ 完全一致 vs 部分一致の長さ

#[test]
fn exact_and_partial_match_report_lcp_lengths() {
    let mut store = pc(64);
    // セッション A: [1,2,3,4] / セッション B: [1,2,9] (共通接頭辞 1,2)
    store.insert(vec![1, 2, 3, 4], &cache_with(4), 4);
    store.insert(vec![1, 2, 9], &cache_with(3), 3);

    // 完全一致クエリ: best_match は自身の長さ、best_full_match も同長
    assert_eq!(store.best_match(&[1, 2, 3, 4]).unwrap(), (0, 4));
    assert_eq!(store.best_full_match(&[1, 2, 3, 4]).unwrap(), (0, 4));
    assert_eq!(store.best_match(&[1, 2, 9]).unwrap(), (1, 3));
    assert_eq!(store.best_full_match(&[1, 2, 9]).unwrap(), (1, 3));

    // 部分一致 (末尾が食い違う): LCP は食い違い手前まで
    assert_eq!(store.best_match(&[1, 2, 3, 8]).unwrap(), (0, 3));
    assert_eq!(store.best_match(&[1, 2, 8]).unwrap(), (0, 2));
    // 部分一致では best_full_match は返らない (エントリ全長を含まない)
    assert!(store.best_full_match(&[1, 2, 3, 8]).is_none());
    assert!(store.best_full_match(&[1, 2, 8]).is_none());
}

#[test]
fn exact_match_wins_over_shorter_partial_candidate() {
    let mut store = pc(64);
    store.insert(vec![1, 2, 3], &cache_with(3), 3);
    store.insert(vec![1, 2, 3, 4, 5], &cache_with(5), 5);

    // [1,2,3,4,5] は長い方と LCP 5、短い方とは 3 → 長い方が選ばれる
    assert_eq!(store.best_match(&[1, 2, 3, 4, 5]).unwrap(), (1, 5));
    // best_full_match も最長の完全一致を返す
    assert_eq!(store.best_full_match(&[1, 2, 3, 4, 5]).unwrap(), (1, 5));

    // 長い方を含まないクエリは短い方の部分一致のみ
    assert_eq!(store.best_match(&[1, 2, 3, 9]).unwrap(), (0, 3));
    // 短い方のエントリ全長は含むので best_full_match は短い方を返す
    assert_eq!(store.best_full_match(&[1, 2, 3, 9]).unwrap(), (0, 3));
}

#[test]
fn query_longer_than_entry_clamps_lcp_to_entry_len() {
    let mut store = pc(64);
    store.insert(vec![7, 8], &cache_with(2), 2);

    // クエリが長くても LCP はエントリ長で頭打ち
    assert_eq!(store.best_match(&[7, 8, 1, 2, 3]).unwrap(), (0, 2));
    assert_eq!(store.best_full_match(&[7, 8, 1, 2, 3]).unwrap(), (0, 2));
    // 先頭から食い違えば候補外
    assert!(store.best_match(&[8, 7]).is_none());
    assert!(store.best_full_match(&[8, 7]).is_none());
}

// ------------------------------------------------------------ 空 prompt 照会

#[test]
fn empty_prompt_lookups_never_match() {
    let mut store = pc(64);
    store.insert(vec![1, 2, 3], &cache_with(3), 3);

    // 空クエリは LCP 0 扱いでどのエントリにも一致しない
    assert!(store.best_match(&[]).is_none());
    assert!(store.best_full_match(&[]).is_none());
    // 空 prompt は格納されないので contains も false
    assert!(!store.contains_prompt(&[]));
    // 空クエリでストアの状態は変化しない
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 3);
}

#[test]
fn empty_prompt_insert_is_rejected_without_touching_stats() {
    let mut store = pc(64);
    store.insert(vec![1], &cache_with(2), 2);

    store.insert(Vec::new(), &cache_with(2), 2);
    store.insert_snapshot(Vec::new(), vec![vec![0.0; 4]], vec![vec![0.0; 4]], 2, None);
    // 既存エントリの統計は不変、空 prompt は追加されない
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 2);
    assert!(store.contains_prompt(&[1]));
}

// ---------------------------------------------- 同一キーの反復挿入 / 上書き

#[test]
fn repeated_identical_inserts_keep_single_entry_with_latest_payload() {
    let mut store = pc(64);
    // 同じ prompt を 5 回、kv_len を 2..6 と変えながら挿入する
    for kv_len in 2..=6 {
        store.insert(vec![5, 5, 5], &filled_cache(kv_len, kv_len as f32), kv_len);
        assert_eq!(store.len(), 1, "同一 prompt は常に 1 件に集約される");
        assert_eq!(store.total_weight(), kv_len, "重みは最後の kv_len");
    }

    // 復元内容は最後の挿入 (kv_len 6, 値 6.0) のもの
    let mut dst = KvCache::new(1, 2, 64);
    assert!(store.restore_into(0, 3, &mut dst));
    assert_eq!(dst.len(), 3);
    let (k, v) = dst.kv_bufs_ref(0);
    assert_eq!(k[0..6], [6.0; 6]);
    assert_eq!(v[0..6], [6.0; 6]);
}

#[test]
fn repeated_insert_does_not_duplicate_but_refreshes_lru_clock() {
    // 上限 8、重み 4 → 2 件。同一キーの再挿入が LRU 時刻を更新することを確認
    let mut store = pc(8);
    store.insert(vec![1], &cache_with(4), 4); // A 古い
    store.insert(vec![2], &cache_with(4), 4); // B 新しい

    // A を再挿入 → 件数不変・A が最新化
    store.insert(vec![1], &cache_with(4), 4);
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 8);

    // 3 件目で最古 (B) が退避され、A は残る
    store.insert(vec![3], &cache_with(4), 4);
    assert_eq!(store.len(), 2);
    assert!(store.contains_prompt(&[1]), "再挿入で最新化された A は残る");
    assert!(!store.contains_prompt(&[2]), "最古の B が退避される");
    assert!(store.contains_prompt(&[3]));
}

// ------------------------------------- clear/reset 相当の統計不変条件

#[test]
fn clear_via_zero_capacity_restores_empty_stats() {
    let mut store = pc(32);
    store.insert(vec![1, 2], &cache_with(4), 4);
    store.insert(vec![3, 4], &cache_with(6), 6);
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 10);
    assert!(!store.is_empty());

    // 上限 0 への引き下げは全エントリを退避させ、統計が空に戻る
    store.set_max_tokens(0);
    assert_eq!(store.max_tokens(), 0);
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
    assert_eq!(store.total_weight(), 0);
    assert!(store.best_match(&[1, 2]).is_none());
    assert!(store.best_full_match(&[1, 2]).is_none());
    assert!(!store.contains_prompt(&[1, 2]));

    // 空になった後も上限を戻せば再び格納でき、統計は積み上がらない
    store.set_max_tokens(8);
    store.insert(vec![9], &cache_with(5), 5);
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 5);
    assert!(store.contains_prompt(&[9]));
}

#[test]
fn total_weight_equals_sum_of_individual_entries() {
    let mut store = pc(64);
    let lens = [2usize, 5, 3, 7];
    let mut expected = 0;
    for (i, &len) in lens.iter().enumerate() {
        store.insert(vec![i as u32], &cache_with(len), len);
        expected += len;
        // 各挿入後に len と total_weight が整合する
        assert_eq!(store.len(), i + 1);
        assert_eq!(store.total_weight(), expected);
    }
    // clear 後の再構築でも合計が一致する
    store.set_max_tokens(0);
    assert_eq!(store.total_weight(), 0);
    store.set_max_tokens(64);
    store.insert(vec![1, 1], &cache_with(9), 9);
    assert_eq!(store.total_weight(), 9);
    assert_eq!(store.len(), 1);
}

// ------------------------------------------------- 容量上限下の LRU eviction

#[test]
fn bounded_capacity_never_exceeds_budget_and_keeps_newest() {
    // 上限 12、各エントリ重み 3 → 最大 4 件
    let mut store = pc(12);
    for p in 0..10u32 {
        store.insert(vec![p], &cache_with(3), 3);
        assert!(
            store.total_weight() <= store.max_tokens(),
            "合計重みが上限を超えてはならない"
        );
        assert!(store.len() <= 4);
    }

    // 最後の 4 件 (6,7,8,9) が残り、それ以前は退避されている
    assert_eq!(store.len(), 4);
    assert_eq!(store.total_weight(), 12);
    for p in 6..10u32 {
        assert!(store.contains_prompt(&[p]), "直近の {p} は残る");
        assert!(store.best_match(&[p]).is_some());
    }
    for p in 0..6u32 {
        assert!(!store.contains_prompt(&[p]), "古い {p} は退避される");
    }
}

#[test]
fn oversized_insert_is_rejected_and_does_not_evict_existing() {
    let mut store = pc(10);
    store.insert(vec![1], &cache_with(4), 4);
    store.insert(vec![2], &cache_with(4), 4);
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 8);

    // 単体で上限を超えるエントリは格納されず、既存も退避されない
    store.insert(vec![3], &cache_with(11), 11);
    assert_eq!(store.len(), 2, "拒否された挿入で既存件数は不変");
    assert_eq!(store.total_weight(), 8);
    assert!(store.contains_prompt(&[1]));
    assert!(store.contains_prompt(&[2]));
    assert!(!store.contains_prompt(&[3]));

    // 上限ちょうどのエントリは入り、既存が LRU で 1 件退避される
    store.insert(vec![4], &cache_with(10), 10);
    assert_eq!(store.len(), 1, "計 18 > 10 → 上限内に収まるまで退避");
    assert_eq!(store.total_weight(), 10);
    assert!(store.contains_prompt(&[4]));
    assert!(!store.contains_prompt(&[1]), "最古の A が退避される");
}

#[test]
fn multi_session_interleaved_entries_remain_independently_matchable() {
    // 3 セッションの prompt を交互に挿入し、どれも独立に一致することを確認
    let mut store = pc(64);
    let s1 = vec![1, 2, 3];
    let s2 = vec![4, 5, 6];
    let s3 = vec![7, 8, 9];

    store.insert(s1.clone(), &cache_with(3), 3);
    store.insert(s2.clone(), &cache_with(3), 3);
    store.insert(s3.clone(), &cache_with(3), 3);
    // 交互に再挿入しても件数は増えない (マルチセッション共有の核)
    store.insert(s1.clone(), &cache_with(3), 3);
    store.insert(s2.clone(), &cache_with(3), 3);

    assert_eq!(store.len(), 3);
    assert_eq!(store.total_weight(), 9);
    for (i, s) in [&s1, &s2, &s3].iter().enumerate() {
        assert!(store.contains_prompt(s));
        assert_eq!(store.best_full_match(s).unwrap(), (i, 3));
        let mut extended = (*s).clone();
        extended.push(100);
        assert_eq!(store.best_match(&extended).unwrap(), (i, 3));
    }
}
