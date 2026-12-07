//! task 4839: KV cache / radix index / prefix cache の敵対的 CPU 監査
//! (決定的・GPU 非依存・環境変数を書き換えない)。
//!
//! 対象と読み替え (このツリーの実装に合わせる):
//!
//! - **KV cache**: `denno_engine::kv_cache::KvCache`。0 容量 / 1 ブロック /
//!   `usize::MAX` 相当の容量境界、`checked_mul` / `saturating_*` の溢れ耐性、
//!   `try_*` 経路が状態を変えずに `Err` を返すことを固定する。
//! - **RadixAttention**: 実装は `crates/denno-cli/src/kv_radix.rs` のパス圧縮
//!   トライ `KvRadix`。denno-cli は bin クレートなので lib 経由で取り込めない。
//!   `kv_radix_stress_4319.rs` と同じく `#[path]` で実ファイルそのものを
//!   取り込み、写しではなく実装を叩く。空列 / 1 トークン / 同一列の重複挿入 /
//!   厳密な接頭辞・厳密な拡張 / 辺の分割 (split-node) を固定する。
//! - **PagedKvPool / fork + CoW**: このツリーには該当する型・関数は存在しない
//!   (`grep` で `PagedKvPool` / `fork` / `block_table` / `copy_on_write` は
//!   ヒットしない)。等価な不変条件を次の読み替えで固定する:
//!   * 「pool 枯渇」= `PrefixCache` の予算 (`max_tokens`) 超過。単体で予算を
//!     超えるエントリは**リークせず**受理されない (store は無変更)。
//!   * 「fork + CoW 書き込み分離」= `restore_into` はエントリから KV を
//!     **コピー**する。復元先 (子) の書き換えはエントリ (親) を変えず、別の
//!     復元先へ同じ内容が戻る (エイリアスなし)。
//!   * 「pinned / in-use を evict しない」= 復元はコピーなので、復元後に
//!     エントリを evict しても走行中スロットの KV 行は不変。KvRadix は
//!     リクエストごとにスロット列から作り直す索引で、スロットを変更しない。
//! - **混成 GDN + full attention**: `KvCache` に full 層と GDN 層を混ぜ、
//!   短い列と長い列を交互に reset / 再利用しても、reset が len と GDN 状態を
//!   零化し、再帰状態を持つキャッシュの truncate 巻き戻しが拒否されることを
//!   固定する。KV + GDN 状態の復元は `restore_into` がペアでのみ行う。
//!
//! 乱数・時刻・環境変数・GPU に依存しない。KV 次元は合成した最小形状のみ。

#[path = "../../denno-cli/src/kv_radix.rs"]
mod kv_radix;

use denno_engine::kv_cache::{KvCache, KvCacheError, TruncateError, TruncateOutcome};
use denno_engine::prefix_cache::PrefixCache;
use kv_radix::{evict_victim, kv_radix_enabled, KvRadix};

/// 1 層 kv_dim 2 の KvCache の bytes_per_token (2 * 2 * 4)。
const BPT: usize = 16;

/// `n` 行ぶんのバッファを確保して len を `n` に進めた空の KvCache。
fn cache_with(n: usize) -> KvCache {
    let mut c = KvCache::new(1, 2, 64);
    let _ = c.kv_bufs(0, n);
    c.advance(n);
    c
}

/// 現在の len 行目から `n` 行を層 `layer` に書き、len を進める。
/// K の行 r 要素 j は `base + r*kv_dim + j`、V は `base - (r*kv_dim + j)`。
fn append_rows(c: &mut KvCache, layer: usize, n: usize, base: f32) {
    let dim = c.kv_dim();
    let start = c.len() * dim;
    {
        let (k, v) = c.kv_bufs(layer, n);
        for i in 0..n * dim {
            k[start + i] = base + i as f32;
            v[start + i] = base - i as f32;
        }
    }
    c.advance(n);
}

/// 最長共通接頭辞 (総当り参照)。
fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// ---------------------------------------------------------------------------
// 1. KV cache: 0 容量 / 1 ブロック / usize::MAX の容量・演算境界
// ---------------------------------------------------------------------------

#[test]
fn kv_cache_zero_and_one_block_boundaries() {
    // 0 容量: どんな追記も panic せず CapacityExceeded。0 は成功する。
    let mut z = KvCache::new(2, 4, 0);
    assert_eq!(z.max_len(), 0);
    assert_eq!(z.capacity(), 0);
    assert!(z.try_advance(0).is_ok());
    assert_eq!(
        z.try_advance(1),
        Err(KvCacheError::CapacityExceeded { need: 1, max_len: 0 })
    );
    assert!(matches!(
        z.try_kv_bufs(0, 1),
        Err(KvCacheError::CapacityExceeded { .. })
    ));
    assert_eq!(z.len(), 0, "失敗した追記が len を動かしてはならない");

    // 1 ブロックちょうど: 1 トークンだけ書ける。2 トークン目は clean に Err。
    let mut one = KvCache::new(1, 3, 1);
    {
        let (k, v) = one.try_kv_bufs(0, 1).expect("1 ブロックは確保できる");
        k[0..3].copy_from_slice(&[1.0, 2.0, 3.0]);
        v[0..3].copy_from_slice(&[4.0, 5.0, 6.0]);
    }
    one.try_advance(1).unwrap();
    assert_eq!(one.len(), 1);
    assert!(matches!(
        one.try_kv_bufs(0, 1),
        Err(KvCacheError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        one.try_advance(1),
        Err(KvCacheError::CapacityExceeded { .. })
    ));
    assert_eq!(one.len(), 1, "溢れ試行後も len は不変");

    // snapshot / restore は 1 ブロックでも正しく往復する。
    let (sk, sv) = one.snapshot(1);
    let mut dst = KvCache::new(1, 3, 1);
    dst.restore(&sk, &sv, 1);
    assert_eq!(dst.len(), 1);
    assert_eq!(dst.kv_bufs_ref(0).0[0..3], [1.0, 2.0, 3.0]);
    assert_eq!(dst.kv_bufs_ref(0).1[0..3], [4.0, 5.0, 6.0]);
}

#[test]
fn kv_cache_usize_max_arithmetic_does_not_wrap() {
    // 容量 usize::MAX で 2 要素/トークン: `new_cap * kv_dim` が溢れるので
    // release のラップで短いバッファを確保してはならない (checked_mul)。
    let mut c = KvCache::new(1, 2, usize::MAX);
    assert_eq!(
        c.try_kv_bufs(0, usize::MAX),
        Err(KvCacheError::Overflow)
    );
    assert_eq!(c.capacity(), 0, "溢れ検出時は容量を増やさない");
    assert_eq!(c.len(), 0);

    // len 加算の溢れ: usize::MAX まで進めた後 +1 は Overflow。
    let mut d = KvCache::new(1, 2, usize::MAX);
    assert!(d.try_advance(usize::MAX).is_ok());
    assert_eq!(d.len(), usize::MAX);
    assert_eq!(d.try_advance(1), Err(KvCacheError::Overflow));
    assert_eq!(d.len(), usize::MAX, "溢れ試行後も len は不変");
}

#[test]
fn kv_cache_bytes_per_token_saturates_without_wrap() {
    // kv_dim を usize::MAX にすると素の乗算はラップする。飽和演算で
    // usize::MAX に張り付くことを固定する (GDN 層は除外)。
    let mut c = KvCache::new(3, usize::MAX, 8);
    c.attach_gdn_slot(0, 1, 1);
    assert_eq!(c.bytes_per_token(), usize::MAX);

    // 全層 GDN は KV を持たないので 0。
    let mut all_gdn = KvCache::new(1, 4, 8);
    all_gdn.attach_gdn_slot(0, 1, 1);
    assert_eq!(all_gdn.bytes_per_token(), 0);
}

// ---------------------------------------------------------------------------
// 2. Radix index: 空列 / 1 トークン / 重複 / 厳密な接頭辞・拡張 / 分割
// ---------------------------------------------------------------------------

#[test]
fn radix_empty_and_single_token() {
    let mut r = KvRadix::new();
    assert!(r.lcps(&[], 0).is_empty());
    assert!(r.lcps(&[1, 2], 0).is_empty());

    // 空列は根のスロットとして索引され、どのプロンプトとも lcp 0。
    r.insert(&[], 0);
    assert_eq!(r.node_count(), 1, "空列はノードを増やさない");
    assert_eq!(r.lcps(&[1, 2], 1), vec![0]);
    assert_eq!(r.lcps(&[], 1), vec![0]);

    // 1 トークン列。
    let mut s = KvRadix::new();
    s.insert(&[5], 0);
    assert_eq!(s.node_count(), 2);
    assert_eq!(s.lcps(&[5, 6], 1), vec![1]);
    assert_eq!(s.lcps(&[6], 1), vec![0]);
    assert_eq!(s.lcps(&[], 1), vec![0]);
}

#[test]
fn radix_identical_prefix_and_strict_prefix_extension() {
    let mut r = KvRadix::new();
    // 同一列を別スロットとして繰り返し挿入してもノードは増えない。
    r.insert(&[1, 2, 3], 0);
    r.insert(&[1, 2, 3], 1);
    assert_eq!(r.node_count(), 2);
    assert_eq!(r.total_tokens(), 3, "共有した列は 1 回だけ数える");
    assert_eq!(r.lcps(&[1, 2, 3], 2), vec![3, 3]);
    assert_eq!(r.lcps(&[1, 2], 2), vec![2, 2]);

    // 厳密な拡張 (既存ノードの先に伸びる) は子ノードを足す。
    r.insert(&[1, 2, 3, 4], 2);
    assert_eq!(r.node_count(), 3);
    assert_eq!(r.lcps(&[1, 2, 3, 4, 5], 3), vec![3, 3, 4]);

    // 厳密な接頭辞 (既存の辺の途中で終わる) は辺を分割する。
    r.insert(&[1, 2], 3);
    assert_eq!(r.node_count(), 4, "[1,2,3] の辺が [1,2]+[3] に割れる");
    assert_eq!(r.total_tokens(), 2 + 1 + 1);
    assert_eq!(r.lcps(&[1, 2, 9], 4), vec![2, 2, 2, 2]);
    assert_eq!(r.lcps(&[1], 4), vec![1, 1, 1, 1]);
    assert_eq!(r.lcps(&[1, 2, 3, 4], 4), vec![3, 3, 4, 2]);
}

#[test]
fn radix_split_and_rebuild_are_stable() {
    let seqs: Vec<Vec<u32>> = vec![
        vec![1, 2, 3, 4],
        vec![1, 2, 3, 5],
        vec![1, 2, 9],
        vec![1, 2],
        vec![7, 8],
    ];
    let r = KvRadix::from_slots(seqs.iter().map(|s| Some(s.as_slice())));
    let prompts: Vec<Vec<u32>> = vec![
        vec![],
        vec![1],
        vec![1, 2],
        vec![1, 2, 3],
        vec![1, 2, 3, 4, 5],
        vec![1, 2, 9, 9],
        vec![7, 8, 9],
        vec![9],
    ];
    for p in &prompts {
        let want: Vec<usize> = seqs.iter().map(|s| lcp(s, p)).collect();
        assert_eq!(r.lcps(p, seqs.len()), want, "prompt {p:?}");
    }

    // 索引はスロット列から作り直すので、同じ入力からは同じ木になる (純粋)。
    let r2 = KvRadix::from_slots(seqs.iter().map(|s| Some(s.as_slice())));
    assert_eq!(r2.node_count(), r.node_count());
    assert_eq!(r2.total_tokens(), r.total_tokens());

    // 1 本を追い出した (スロットが空いた) 後の再構築: 残りスロットの lcp は
    // 参照計算と一致し、消えたスロットの枝が残骸として残らない。
    let kept: Vec<&Vec<u32>> = seqs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, s)| s)
        .collect();
    let r3 = KvRadix::from_slots(kept.iter().map(|s| Some(s.as_slice())));
    for p in &prompts {
        let want: Vec<usize> = kept.iter().map(|s| lcp(s, p)).collect();
        assert_eq!(r3.lcps(p, kept.len()), want, "evict 後 prompt {p:?}");
    }
}

#[test]
fn radix_evict_victim_ordering_and_no_hidden_state() {
    // 前置きが一番短い -> 最終使用が最古 -> index 最小。
    assert_eq!(evict_victim(&[], &[]), None);
    assert_eq!(evict_victim(&[3], &[9]), Some(0));
    assert_eq!(evict_victim(&[5, 0, 5], &[1, 2, 3]), Some(1));
    assert_eq!(evict_victim(&[4, 4, 4], &[9, 2, 5]), Some(1));
    assert_eq!(evict_victim(&[4, 4], &[7, 7]), Some(0));

    // KvRadix は pin/refcount を持たない索引で、スロットを変更しない。
    // lcps を何度呼んでも結果は同一 (隠れ状態なし) = 「live ノードを勝手に
    // 追い出さない」ことの構造的な担保。
    let seqs: Vec<Vec<u32>> = vec![vec![1, 2, 3], vec![1, 2, 4], vec![9]];
    let r = KvRadix::from_slots(seqs.iter().map(|s| Some(s.as_slice())));
    let a = r.lcps(&[1, 2, 5], 3);
    let b = r.lcps(&[1, 2, 5], 3);
    assert_eq!(a, b);
    assert_eq!(a, vec![2, 2, 0]);

    // 既定 on / 明示 off の読み方 (純関数。プロセスの env は触らない)。
    assert!(kv_radix_enabled(None));
    assert!(!kv_radix_enabled(Some("off")));
}

// ---------------------------------------------------------------------------
// 3. Prefix cache / pool 相当: 空キー / 重複 / 枯渇 / CoW 分離 / in-use 保護
// ---------------------------------------------------------------------------

#[test]
fn prefix_cache_empty_and_single_token_keys() {
    let mut pc = PrefixCache::new(100, BPT);
    pc.insert(vec![], &cache_with(1), 1); // 空 prompt は拒否
    assert!(pc.is_empty());
    pc.insert_snapshot(vec![], vec![], vec![], 0, None);
    assert!(pc.is_empty(), "空 prompt / kv_len 0 は受理しない");

    pc.insert(vec![7], &cache_with(1), 1);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.best_match(&[7, 8]), Some((0, 1)));
    assert_eq!(pc.best_full_match(&[7, 8]), Some((0, 1)));
    assert!(pc.best_full_match(&[8]).is_none(), "完全一致しない");
    assert!(pc.best_match(&[]).is_none(), "空プロンプトは LCP 0");
}

#[test]
fn prefix_cache_duplicate_prefix_no_leak() {
    let mut pc = PrefixCache::new(100, BPT);
    pc.insert(vec![1, 2], &cache_with(2), 2);
    pc.insert(vec![1, 2], &cache_with(2), 2);
    assert_eq!(pc.len(), 1, "同一 prompt は重複計上しない");
    assert_eq!(pc.total_weight(), 2);

    // 置き換えで重みは最新の値だけになる (旧重みが残らない)。
    pc.insert(vec![1, 2], &cache_with(5), 5);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.total_weight(), 5);
    assert!(pc.total_weight() <= pc.max_tokens());
}

#[test]
fn prefix_cache_budget_exhaustion_is_clean() {
    // 予算 0: 何も受理せず、合計も 0 のまま (リークなし)。
    let mut zero = PrefixCache::new(0, BPT);
    zero.insert(vec![1], &cache_with(1), 1);
    assert!(zero.is_empty());
    assert_eq!(zero.total_weight(), 0);
    zero.set_max_tokens(0);
    assert_eq!(zero.total_weight(), 0);

    // 予算ちょうど 3: 2 本目で LRU evict、常に合計 <= 予算。
    let mut pc = PrefixCache::new(3, BPT);
    pc.insert(vec![1], &cache_with(3), 3);
    assert_eq!(pc.total_weight(), 3);
    pc.insert(vec![2], &cache_with(3), 3);
    assert_eq!(pc.len(), 1);
    assert!(pc.contains_prompt(&[2]));
    assert!(!pc.contains_prompt(&[1]), "LRU が古い方を追い出す");
    assert!(pc.total_weight() <= pc.max_tokens());

    // 単体で予算を超えるエントリは受理されず、store は無変更 (ブロック漏れなし)。
    let before_len = pc.len();
    let before_weight = pc.total_weight();
    pc.insert(vec![9, 9, 9, 9], &cache_with(4), 4);
    assert_eq!(pc.len(), before_len);
    assert_eq!(pc.total_weight(), before_weight);

    // 予算を下げると超過分が evict され、その後は小さいエントリが入る。
    pc.set_max_tokens(1);
    assert!(pc.total_weight() <= 1);
    pc.insert(vec![5], &cache_with(1), 1);
    assert!(pc.total_weight() <= pc.max_tokens());
}

#[test]
fn prefix_cache_restore_is_copy_not_alias() {
    // 「fork + CoW」の読み替え: restore_into はエントリからコピーする。
    let mut src = KvCache::new(1, 2, 8);
    append_rows(&mut src, 0, 4, 1.0);
    let (sk, sv) = src.snapshot(4);
    let mut pc = PrefixCache::new(100, BPT);
    pc.insert(vec![1, 2, 3, 4], &src, 4);

    // 子 1 へ復元して書き換える。
    let mut child1 = KvCache::new(1, 2, 8);
    assert!(pc.restore_into(0, 4, &mut child1));
    {
        let (k, v) = child1.kv_bufs(0, 0);
        k[0] = 999.0;
        v[0] = -999.0;
    }

    // 子 2 へ復元すると親 (エントリ) は書き換わっていない = エイリアスなし。
    let mut child2 = KvCache::new(1, 2, 8);
    assert!(pc.restore_into(0, 4, &mut child2));
    assert_eq!(&child2.kv_bufs_ref(0).0[0..8], &sk[0][0..8]);
    assert_eq!(&child2.kv_bufs_ref(0).1[0..8], &sv[0][0..8]);
    assert_eq!(child1.kv_bufs_ref(0).0[0], 999.0, "子 1 の変更は子 1 だけ");
}

#[test]
fn prefix_cache_evict_does_not_touch_live_slot() {
    // 「pinned / in-use を evict しない」の読み替え: 復元はコピーなので、
    // エントリを全追い出ししても走行中スロットの KV 行は不変。
    let mut src = KvCache::new(1, 2, 8);
    append_rows(&mut src, 0, 4, 2.0);
    let (sk, sv) = src.snapshot(4);
    let mut pc = PrefixCache::new(100, BPT);
    pc.insert(vec![1, 2, 3, 4], &src, 4);

    let mut live = KvCache::new(1, 2, 8);
    assert!(pc.restore_into(0, 4, &mut live));

    pc.set_max_tokens(0);
    assert!(pc.is_empty(), "予算 0 で全追い出し");
    assert_eq!(live.len(), 4, "走行中スロットの len は不変");
    assert_eq!(&live.kv_bufs_ref(0).0[0..8], &sk[0][0..8]);
    assert_eq!(&live.kv_bufs_ref(0).1[0..8], &sv[0][0..8]);
}

#[test]
fn prefix_cache_rejects_out_of_range_restore_without_mutation() {
    let mut pc = PrefixCache::new(100, BPT);
    pc.insert(vec![1, 2, 3], &cache_with(3), 3);
    let mut dst = KvCache::new(1, 2, 8);
    append_rows(&mut dst, 0, 1, 7.0);
    let before = dst.kv_bufs_ref(0).0.to_vec();
    let before_len = dst.len();

    assert!(!pc.restore_into(99, 1, &mut dst), "存在しない index");
    assert!(!pc.restore_into(0, 0, &mut dst), "n = 0 は拒否");
    assert!(!pc.restore_into(0, 99, &mut dst), "kv_len 超過");
    assert_eq!(dst.len(), before_len);
    assert_eq!(dst.kv_bufs_ref(0).0, &before[..], "拒否時に状態を変えない");
}

// ---------------------------------------------------------------------------
// 4. 混成 GDN + full attention: 交互の短/長列で reset / 再利用
// ---------------------------------------------------------------------------

#[test]
fn mixed_gdn_full_reset_and_reuse_alternating() {
    // 層 0 = full attention (KV)、層 1 = GDN (conv 2 / ssm 3)。
    let mut c = KvCache::new(2, 2, 16);
    c.attach_gdn_slot(1, 2, 3);

    // 短い列。
    append_rows(&mut c, 0, 2, 1.0);
    {
        let (cv, ssm) = c.gdn_state_mut(1).unwrap();
        cv.copy_from_slice(&[1.0, 2.0]);
        ssm.copy_from_slice(&[3.0, 4.0, 5.0]);
    }
    assert_eq!(c.len(), 2);
    let cap_short = c.capacity();

    // reset は len と GDN 状態を零化し、容量は保持する。
    c.reset();
    assert_eq!(c.len(), 0);
    assert!(c.capacity() >= cap_short);
    {
        let (cv, ssm) = c.gdn_state_mut(1).unwrap();
        assert!(cv.iter().all(|&x| x == 0.0));
        assert!(ssm.iter().all(|&x| x == 0.0));
    }

    // 長い列 (倍々成長)。
    append_rows(&mut c, 0, 8, 2.0);
    {
        let (cv, ssm) = c.gdn_state_mut(1).unwrap();
        cv.copy_from_slice(&[-1.0, -2.0]);
        ssm.copy_from_slice(&[6.0, 7.0, 8.0]);
    }
    assert_eq!(c.len(), 8);
    assert_eq!(c.capacity(), 8);
    let (sk, _sv) = c.snapshot(8);
    assert_eq!(sk[0][0], 2.0, "長い列の先頭行が書けている");
    assert!(sk[1].is_empty(), "GDN 層は snapshot 対象外 (空)");

    // 再び短い列: reset 後の行 0 は新しい値で上書きされる。
    c.reset();
    append_rows(&mut c, 0, 1, 5.0);
    assert_eq!(c.len(), 1);
    assert_eq!(c.kv_bufs_ref(0).0[0], 5.0);
    {
        let (cv, ssm) = c.gdn_state_mut(1).unwrap();
        assert!(cv.iter().all(|&x| x == 0.0));
        assert!(ssm.iter().all(|&x| x == 0.0));
    }
}

#[test]
fn mixed_gdn_truncate_rejects_rewind_without_mutation() {
    let mut c = KvCache::new(2, 2, 16);
    c.attach_gdn_slot(1, 2, 3);
    append_rows(&mut c, 0, 4, 1.0);
    {
        let (cv, ssm) = c.gdn_state_mut(1).unwrap();
        cv.copy_from_slice(&[0.5, -0.5]);
        ssm.copy_from_slice(&[1.0, 2.0, 3.0]);
    }
    let before_len = c.len();
    let before_gdn = c.gdn_snapshot();
    let before_rows = c.kv_bufs_ref(0).0.to_vec();

    // GDN 状態は位置スライスできないので、縮める truncate は拒否され状態不変。
    assert_eq!(
        c.try_truncate(2),
        Err(TruncateError::RewindUnsupported {
            current: 4,
            requested: 2
        })
    );
    assert_eq!(c.len(), before_len);
    assert_eq!(c.gdn_snapshot(), before_gdn);
    assert_eq!(c.kv_bufs_ref(0).0, &before_rows[..]);

    // 同長は no-op、長い目標は現在長へクランプ (どちらも状態不変)。
    assert_eq!(c.try_truncate(4).unwrap(), TruncateOutcome::Applied(4));
    assert_eq!(c.try_truncate(9).unwrap(), TruncateOutcome::Clamped(4));
    assert_eq!(c.len(), 4);
}

#[test]
fn mixed_gdn_prefix_restore_pairs_kv_and_state() {
    // 元キャッシュ: full 層 0 + GDN 層 1。
    let mut src = KvCache::new(2, 2, 16);
    src.attach_gdn_slot(1, 2, 3);
    append_rows(&mut src, 0, 4, 3.0);
    {
        let (cv, ssm) = src.gdn_state_mut(1).unwrap();
        cv.copy_from_slice(&[7.0, 8.0]);
        ssm.copy_from_slice(&[9.0, 10.0, 11.0]);
    }
    let (k, v) = src.snapshot(4);
    let gdn = src.gdn_snapshot();

    let mut pc = PrefixCache::new(100, BPT);
    pc.insert_snapshot(vec![1, 2, 3, 4], k, v, 4, Some(gdn));

    // prompt 境界 (n == 4): KV と GDN 状態がペアで復元される。
    let mut dst = KvCache::new(2, 2, 16);
    dst.attach_gdn_slot(1, 2, 3);
    assert!(pc.restore_into(0, 4, &mut dst));
    assert_eq!(dst.len(), 4);
    assert_eq!(
        &dst.kv_bufs_ref(0).0[0..8],
        &src.kv_bufs_ref(0).0[0..8]
    );
    {
        let (cv, ssm) = dst.gdn_state_mut(1).unwrap();
        assert_eq!(cv, [7.0, 8.0]);
        assert_eq!(ssm, [9.0, 10.0, 11.0]);
    }

    // 部分復元 (n < prompt.len) は拒否され、KV も状態も変更されない。
    let mut dst2 = KvCache::new(2, 2, 16);
    dst2.attach_gdn_slot(1, 2, 3);
    append_rows(&mut dst2, 0, 1, 99.0);
    let len_before = dst2.len();
    assert!(!pc.restore_into(0, 2, &mut dst2));
    assert_eq!(dst2.len(), len_before);
    {
        let (cv, ssm) = dst2.gdn_state_mut(1).unwrap();
        assert!(cv.iter().all(|&x| x == 0.0));
        assert!(ssm.iter().all(|&x| x == 0.0));
    }
}
