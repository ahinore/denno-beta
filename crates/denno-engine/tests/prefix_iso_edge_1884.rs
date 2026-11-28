//! PrefixCache の予算ゼロ・単体超過・ちょうど上限・1 トークン超過時の
//! eviction 順序、最長接頭辞 / 完全一致ルックアップの境界、そして
//! マルチセッション分離 (復元後の KV/GDN 状態の変更がキャッシュ
//! スナップショットや他セッションを壊さないこと) の公開 API テスト
//! (task 1884)。
//!
//! CPU-only・決定的・高速。`last_used` は非公開なので LRU 順序は
//! eviction 後に残ったエントリ (`contains_prompt` / `total_weight` /
//! `best_match`) で観測する。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::PrefixCache;

/// 1 層 × kv_dim 2 の KvCache。bytes_per_token = 1*2*2*4 = 16。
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

/// 行ごとに区別できる値を持つ KvCache。行 i の K は i+1、V は 100+i。
fn ramp_cache(len: usize) -> KvCache {
    let mut c = KvCache::new(1, 2, 64);
    {
        let (k, v) = c.kv_bufs(0, len);
        for i in 0..len {
            k[i * 2] = (i + 1) as f32;
            k[i * 2 + 1] = (i + 1) as f32;
            v[i * 2] = (100 + i) as f32;
            v[i * 2 + 1] = (100 + i) as f32;
        }
    }
    c.advance(len);
    c
}

/// KV 層 (層 0) + GDN 層 (層 1) の KvCache。GDN 状態は既知の非ゼロ値。
fn gdn_cache(len: usize) -> KvCache {
    let mut c = KvCache::new(2, 2, 64);
    c.attach_gdn_slot(1, 3, 5);
    {
        let (k, v) = c.kv_bufs(0, len);
        for i in 0..len {
            k[i * 2] = (i + 1) as f32;
            k[i * 2 + 1] = (i + 1) as f32;
            v[i * 2] = (100 + i) as f32;
            v[i * 2 + 1] = (100 + i) as f32;
        }
        let (cv, ssm) = c.gdn_state_mut(1).unwrap();
        cv.copy_from_slice(&[9.0, 8.0, 7.0]);
        ssm.copy_from_slice(&[0.5, 0.25, -0.5, -0.25, 1.0]);
    }
    c.advance(len);
    c
}

fn assert_ramp(cache: &KvCache, len: usize) {
    let (k, v) = cache.kv_bufs_ref(0);
    for i in 0..len {
        assert_eq!(k[i * 2], (i + 1) as f32, "K row {i}");
        assert_eq!(k[i * 2 + 1], (i + 1) as f32, "K row {i}");
        assert_eq!(v[i * 2], (100 + i) as f32, "V row {i}");
        assert_eq!(v[i * 2 + 1], (100 + i) as f32, "V row {i}");
    }
}

fn assert_gdn_original(cache: &KvCache) {
    let (cv, ssm) = {
        let mut probe = cache.gdn_snapshot();
        probe[1].take().expect("GDN 層スナップショット")
    };
    assert_eq!(cv, vec![9.0, 8.0, 7.0]);
    assert_eq!(ssm, vec![0.5, 0.25, -0.5, -0.25, 1.0]);
}

// ------------------------------------------------------------ 予算ゼロ

#[test]
fn budget_zero_accepts_no_entry_and_set_zero_evicts_all() {
    let mut store = pc(0);
    assert_eq!(store.max_tokens(), 0);

    // KV のみ・1 トークンでも保持しない
    store.insert(vec![1], &cache_with(1), 1);
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);
    assert!(store.best_match(&[1]).is_none());
    assert!(!store.contains_prompt(&[1]));

    // GDN 状態付きでも同じ (重みが必ず 1 以上になる)
    let src = gdn_cache(4);
    let (k, v) = src.snapshot(4);
    let gdn = src.gdn_snapshot();
    store.insert_snapshot(vec![1, 2, 3, 4], k, v, 4, Some(gdn));
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);

    // 予算 0 から引き上げれば格納できる
    store.set_max_tokens(4);
    store.insert(vec![2], &cache_with(4), 4);
    assert_eq!(store.len(), 1);
    assert_eq!(store.total_weight(), 4);

    // 逆に 0 へ引き下げると全退避
    store.set_max_tokens(0);
    assert!(store.is_empty());
    assert_eq!(store.total_weight(), 0);
    assert!(store.best_match(&[2]).is_none());
}

// ------------------------------------------- 単体超過 / ちょうど / 1 超過

#[test]
fn entry_budget_boundaries_reject_one_over_and_keep_existing() {
    // 予算 3 に重み 4 のエントリは入らない
    let mut store = pc(3);
    store.insert(vec![1, 2, 3, 4], &cache_with(4), 4);
    assert!(store.is_empty());

    // 予算ちょうど (4) は入る
    let mut exact = pc(4);
    exact.insert(vec![1, 2, 3, 4], &cache_with(4), 4);
    assert_eq!(exact.len(), 1);
    assert_eq!(exact.total_weight(), 4);
    let mut dst = KvCache::new(1, 2, 64);
    assert!(exact.restore_into(0, 4, &mut dst));
    assert_eq!(dst.len(), 4);

    // 既存エントリがある状態で単体超過の挿入を試みても既存は無傷
    let mut store2 = pc(4);
    store2.insert(vec![7], &cache_with(2), 2);
    assert_eq!(store2.len(), 1);
    store2.insert(vec![8, 9, 10], &cache_with(5), 5); // 重み 5 > 4
    assert_eq!(store2.len(), 1, "単体超過は格納されない");
    assert_eq!(store2.total_weight(), 2, "既存の重みも不変");
    assert!(store2.contains_prompt(&[7]));
    assert!(!store2.contains_prompt(&[8, 9, 10]));
}

#[test]
fn exact_fit_does_not_evict_but_one_token_over_cascades() {
    // 3 + 3 = 6 ちょうど: 退避は起きない
    let mut store = pc(6);
    store.insert(vec![1], &cache_with(3), 3); // A
    store.insert(vec![2], &cache_with(3), 3); // B
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 6);

    // さらに 3 追加 (計 9 > 6) で最古の A だけが落ちる
    store.insert(vec![3], &cache_with(3), 3); // C
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 6);
    assert!(!store.contains_prompt(&[1]));
    assert!(store.contains_prompt(&[2]));
    assert!(store.contains_prompt(&[3]));

    // 1 トークン超過のケース: A(3) + B(3) = 6 に重み 4 を入れると
    // 計 10 > 6。最古 A を落としても 7 > 6 なので B も続けて落ちる
    let mut store2 = pc(6);
    store2.insert(vec![1], &cache_with(3), 3); // A (最古)
    store2.insert(vec![2], &cache_with(3), 3); // B
    store2.insert(vec![3], &cache_with(4), 4); // C: 1 トークン超過
    assert_eq!(store2.len(), 1, "超過分の解消まで連鎖 eviction");
    assert_eq!(store2.total_weight(), 4);
    assert!(store2.contains_prompt(&[3]));
    assert!(!store2.contains_prompt(&[1]));
    assert!(!store2.contains_prompt(&[2]));
}

#[test]
fn lru_touch_promotes_entry_and_prevents_premature_eviction() {
    // 各重み 3、予算 9 → 3 件ちょうど
    let mut store = pc(9);
    store.insert(vec![1], &cache_with(3), 3); // A (最古)
    store.insert(vec![2], &cache_with(3), 3); // B
    store.insert(vec![3], &cache_with(3), 3); // C (最新)

    // A を touch して最新化 → 最古は B になる
    store.touch(0);
    store.insert(vec![4], &cache_with(3), 3); // 計 12 > 9 → B のみ退避
    assert_eq!(store.len(), 3);
    assert_eq!(store.total_weight(), 9);
    assert!(store.contains_prompt(&[1]), "touch 済みの A は残る");
    assert!(!store.contains_prompt(&[2]), "最古の B が退避される");
    assert!(store.contains_prompt(&[3]));
    assert!(store.contains_prompt(&[4]));

    // 残り [A, C, D] のうち C を touch → 最古は A になる
    let c_idx = store.best_match(&[3]).unwrap().0;
    store.touch(c_idx);
    store.insert(vec![5], &cache_with(3), 3); // 計 12 > 9 → A のみ退避
    assert_eq!(store.len(), 3);
    assert!(!store.contains_prompt(&[1]), "touch されなかった A が退避");
    assert!(store.contains_prompt(&[3]));
    assert!(store.contains_prompt(&[4]));
    assert!(store.contains_prompt(&[5]));
}

#[test]
fn touch_before_first_eviction_keeps_the_touched_entry_only() {
    // 予算 3 で 2 件は同時に持てないが、touch の有無で残る方が変わる
    let mut store = pc(3);
    store.insert(vec![1], &cache_with(3), 3);
    store.touch(0); // 直後に挿入する新規エントリより前に時刻が進む
    store.insert(vec![2], &cache_with(3), 3); // 計 6 > 3 → 最古 (A) が退避
    assert_eq!(store.len(), 1);
    assert!(store.contains_prompt(&[2]));
    assert!(!store.contains_prompt(&[1]));
}

// ------------------------------------------------- 最長接頭辞ルックアップ

#[test]
fn best_match_boundaries_empty_one_token_and_divergence_positions() {
    let mut store = pc(64);
    store.insert(vec![1], &cache_with(1), 1); // idx 0: 1 トークン
    store.insert(vec![1, 2, 3], &cache_with(3), 3); // idx 1
    store.insert(vec![1, 2, 4], &cache_with(3), 3); // idx 2

    // 空 prompt は LCP 0 なので一致なし
    assert!(store.best_match(&[]).is_none());

    // 1 トークン prompt: 全エントリが LCP 1 の同点 → 走査順で先頭
    assert_eq!(store.best_match(&[1]).unwrap(), (0, 1));

    // 先頭で分岐 (index 0): 一致なし
    assert!(store.best_match(&[9, 1, 2]).is_none());

    // 中間で分岐 (index 2): [1,2,3] と [1,2,4] が LCP 2 の同点 → 走査順で idx 1
    assert_eq!(store.best_match(&[1, 2, 9]).unwrap(), (1, 2));

    // 末尾で分岐: [1,2,4] は完全一致 (LCP 3) で最長
    assert_eq!(store.best_match(&[1, 2, 4]).unwrap(), (2, 3));
    // 末尾が一致しない場合 ([1,2,5]) は LCP 2 の同点 → idx 1
    assert_eq!(store.best_match(&[1, 2, 5]).unwrap(), (1, 2));

    // クエリがエントリより長い場合はエントリ長で頭打ち
    assert_eq!(store.best_match(&[1, 2, 3, 7, 8]).unwrap(), (1, 3));
}

#[test]
fn best_full_match_boundaries_empty_one_token_and_divergence_positions() {
    let mut store = pc(64);
    store.insert(vec![5], &cache_with(1), 1); // idx 0: 1 トークン
    store.insert(vec![5, 6, 7], &cache_with(3), 3); // idx 1

    // 空 prompt は完全一致候補にならない
    assert!(store.best_full_match(&[]).is_none());

    // 1 トークン prompt はエントリ全長一致
    assert_eq!(store.best_full_match(&[5]).unwrap(), (0, 1));

    // 先頭で分岐 (index 0)
    assert!(store.best_full_match(&[9, 5]).is_none());

    // 中間で分岐 (index 1): 長い方 [5,6,7] は不一致、短い [5] だけが完全一致
    assert_eq!(store.best_full_match(&[5, 9, 7]).unwrap(), (0, 1));

    // 末尾で分岐 (index 2) は [5] だけが完全一致 → 最長の idx 0
    assert_eq!(store.best_full_match(&[5, 6, 8]).unwrap(), (0, 1));

    // 完全一致候補が複数ある場合は最長を選ぶ
    assert_eq!(store.best_full_match(&[5, 6, 7]).unwrap(), (1, 3));
    assert_eq!(store.best_full_match(&[5, 6, 7, 8]).unwrap(), (1, 3));
}

// ------------------------------------------------------ マルチセッション分離

#[test]
fn mutating_restored_session_never_corrupts_snapshot_or_other_session() {
    let src = gdn_cache(4);
    let (k, v) = src.snapshot(4);
    let gdn = src.gdn_snapshot();
    let mut store = pc(100);
    store.insert_snapshot(vec![1, 2, 3, 4], k, v, 4, Some(gdn));
    // KV 4 + GDN 状態 (3+5)*4B/16 = 2 → 6
    assert_eq!(store.total_weight(), 6);

    // セッション A: 復元してから KV と GDN 状態を破壊する
    let mut a = gdn_cache(0);
    assert!(store.restore_into(0, 4, &mut a));
    assert_eq!(a.len(), 4);
    assert_ramp(&a, 4);
    assert_gdn_original(&a);
    {
        let (k, _) = a.kv_bufs(0, 0);
        k[0..8].fill(-1.0);
        let (cv, ssm) = a.gdn_state_mut(1).unwrap();
        cv.fill(-9.0);
        ssm.fill(-9.0);
    }
    a.advance(2);
    assert_eq!(a.len(), 6);

    // セッション B: 独立に復元すると元のスナップショットが見える
    let mut b = gdn_cache(0);
    assert!(store.restore_into(0, 4, &mut b));
    assert_eq!(b.len(), 4);
    assert_ramp(&b, 4);
    assert_gdn_original(&b);
    assert_eq!(a.len(), 6, "B の復元は A の len に影響しない");
    assert_eq!(
        store.total_weight(),
        6,
        "A の変更はキャッシュ重みに影響しない"
    );

    // A を reset してもキャッシュと B は無傷
    a.reset();
    assert_eq!(a.len(), 0);
    assert_eq!(b.len(), 4);
    assert_ramp(&b, 4);

    // 3 セッション目も元の内容を復元できる
    let mut c = gdn_cache(0);
    assert!(store.restore_into(0, 4, &mut c));
    assert_ramp(&c, 4);
    assert_gdn_original(&c);
}

#[test]
fn mutating_source_cache_after_insert_does_not_change_snapshot() {
    let mut src = ramp_cache(4);
    let mut store = pc(64);
    store.insert(vec![1, 2, 3, 4], &src, 4);

    // 挿入後に元キャッシュを上書き・縮小してもスナップショットは不変
    {
        let (k, v) = src.kv_bufs(0, 0);
        k[0..8].fill(0.0);
        v[0..8].fill(0.0);
    }
    src.truncate(1);
    src.reset();

    let mut dst = KvCache::new(1, 2, 64);
    assert!(store.restore_into(0, 4, &mut dst));
    assert_eq!(dst.len(), 4);
    assert_ramp(&dst, 4);
}

#[test]
fn sessions_restored_from_shared_prefix_entries_are_independent() {
    // 接頭辞を共有する 2 エントリ (A: 長さ 2 / B: 長さ 4)
    let mut store = pc(64);
    store.insert(vec![1, 2], &ramp_cache(2), 2); // A: K=1,2 / V=100,101
    store.insert(vec![1, 2, 3, 4], &ramp_cache(4), 4); // B: K=1..4

    // A を復元して KV を破壊
    let mut a = KvCache::new(1, 2, 64);
    assert!(store.restore_into(0, 2, &mut a));
    {
        let (k, _) = a.kv_bufs(0, 0);
        k[0..4].fill(42.0);
    }

    // B は元の 4 行のまま
    let mut b = KvCache::new(1, 2, 64);
    assert!(store.restore_into(1, 4, &mut b));
    assert_eq!(b.len(), 4);
    assert_ramp(&b, 4);

    // A も再復元すれば元の 2 行に戻る
    let mut a2 = KvCache::new(1, 2, 64);
    assert!(store.restore_into(0, 2, &mut a2));
    assert_ramp(&a2, 2);
    assert_eq!(store.len(), 2);
    assert_eq!(store.total_weight(), 6);
}
