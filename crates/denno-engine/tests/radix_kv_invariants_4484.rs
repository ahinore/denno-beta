//! task 4484: prefix / radix KV-cache の不変条件監査 (CPU のみ・決定的)。
//!
//! 対象は `denno_engine::prefix_cache` (KV を実際に保持・復元するマルチエントリ
//! LRU) と `denno_engine::kv_cache` の snapshot/restore 境界。engine の
//! `install_session` が使う経路そのもの (best_match / best_full_match /
//! restore_into / touch / insert_snapshot / set_max_tokens) を固定する。
//!
//! この実装はパス圧縮トライではなく **フラットなエントリ列 + LRU 時刻** なので、
//! 監査する不変条件は次の読み替えになる:
//!
//! - radix の「中間ノード分割」→ エントリ prompt の部分接頭辞 (LCP < 全長) からの
//!   `restore_into(n)` が先頭 n 行だけを復元し、以降の行を混ぜないこと
//! - radix の「兄弟分岐の追い出し」→ 接頭辞を共有する複数エントリを様々な順で
//!   evict しても、会計 (合計重み・エントリ列) が参照モデルと完全一致すること
//! - refcount / pin → この実装には pin API が無い。in-flight の安全性は
//!   **restore が KV をスロットへコピーする** ことで構造的に保証される
//!   (エントリを evict しても走行中スロットの KV 行は変わらない)。本ファイルは
//!   その性質と、LRU touch による「直近使用エントリの保護」を固定する。
//! - clear → 公開 API では `set_max_tokens(0)` (+ 元の予算へ戻す) が
//!   server の `DELETE /v1/cache` と同じ経路。これも検証する。
//!
//! 乱数は固定 seed の LCG のみ。環境変数・GPU・時刻に依存しない。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};

/// 1 層 kv_dim 2 の KvCache の bytes_per_token (2*2*4)。全テストでこの値を使う。
const BPT: usize = 16;

// ---------------------------------------------------------------------------
// 決定的な KV 内容
// ---------------------------------------------------------------------------

/// prompt から安定なタグを作る (同じ prompt は常に同じ KV 内容になる)。
fn tag_of(prompt: &[u32]) -> u32 {
    prompt
        .iter()
        .fold(17u32, |a, &b| a.wrapping_mul(31).wrapping_add(b))
        % 900
}

/// (tag, layer, 要素 index) → f32。f32 で正確に表現できる範囲に収める。
fn fill_value(tag: u32, layer: usize, i: usize) -> f32 {
    (tag * 1000 + layer as u32 * 100 + i as u32) as f32 + 0.5
}

/// prompt の KV を tag 由来の値で埋めた KvCache を作る (GDN 層は飛ばす)。
fn make_cache(n_layers: usize, kv_dim: usize, max_len: usize, len: usize, tag: u32) -> KvCache {
    let mut c = KvCache::new(n_layers, kv_dim, max_len);
    for l in 0..n_layers {
        if c.has_gdn_slot(l) {
            continue;
        }
        let (k, v) = c.kv_bufs(l, len);
        let take = len * kv_dim;
        for i in 0..take {
            k[i] = fill_value(tag, l, i);
            v[i] = -fill_value(tag, l, i);
        }
    }
    c.advance(len);
    c
}

/// KV のみ (GDN なし) のスナップショット。
fn kv_only_snapshot(
    prompt: &[u32],
    kv_len: usize,
    n_layers: usize,
    kv_dim: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let c = make_cache(n_layers, kv_dim, kv_len.max(1), kv_len, tag_of(prompt));
    c.snapshot(kv_len)
}

/// hybrid (GDN 層 1 本 + full attention 層 1 本) のスナップショット。
/// 戻り値の 4 番目は GDN 状態のトークン換算重み (切り上げ)。
fn hybrid_snapshot(
    prompt: &[u32],
    kv_len: usize,
    conv_len: usize,
    ssm_len: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, GdnStateSnapshot, usize) {
    let tag = tag_of(prompt);
    let mut c = KvCache::new(2, 2, kv_len.max(1));
    c.attach_gdn_slot(1, conv_len, ssm_len);
    {
        let (k, v) = c.kv_bufs(0, kv_len);
        let take = kv_len * 2;
        for i in 0..take {
            k[i] = fill_value(tag, 0, i);
            v[i] = -fill_value(tag, 0, i);
        }
        let (cv, ssm) = c.gdn_state_mut(1).expect("GDN スロット");
        for (i, x) in cv.iter_mut().enumerate() {
            *x = 100.0 + i as f32;
        }
        for (i, x) in ssm.iter_mut().enumerate() {
            *x = -200.0 - i as f32;
        }
    }
    c.advance(kv_len);
    let (k, v) = c.snapshot(kv_len);
    let gdn = c.gdn_snapshot();
    let bytes = (conv_len + ssm_len) * std::mem::size_of::<f32>();
    let tokens = (bytes + BPT - 1) / BPT;
    (k, v, gdn, tokens)
}

fn insert_kv_only(pc: &mut PrefixCache, prompt: &[u32], kv_len: usize, n_layers: usize) {
    let (k, v) = kv_only_snapshot(prompt, kv_len, n_layers, 2);
    pc.insert_snapshot(prompt.to_vec(), k, v, kv_len, None);
}

fn insert_hybrid(
    pc: &mut PrefixCache,
    prompt: &[u32],
    kv_len: usize,
    conv_len: usize,
    ssm_len: usize,
) {
    let (k, v, gdn, _) = hybrid_snapshot(prompt, kv_len, conv_len, ssm_len);
    pc.insert_snapshot(prompt.to_vec(), k, v, kv_len, Some(gdn));
}

fn assert_rows_eq(actual: &[f32], prompt: &[u32], layer: usize, upto: usize) {
    let tag = tag_of(prompt);
    for i in 0..upto {
        assert_eq!(
            actual[i],
            fill_value(tag, layer, i),
            "row mismatch layer {layer} i {i} prompt {prompt:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 参照モデル (LRU セマンティクスの写し)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RefEntry {
    prompt: Vec<u32>,
    kv_len: usize,
    /// GDN 状態のトークン換算 (None は 0)
    gdn_tokens: usize,
    last_used: u64,
}

#[derive(Default)]
struct RefModel {
    entries: Vec<RefEntry>,
    max: usize,
    clock: u64,
}

impl RefModel {
    fn new(max: usize) -> Self {
        RefModel {
            entries: Vec::new(),
            max,
            clock: 0,
        }
    }

    fn total(&self) -> usize {
        self.entries.iter().map(|e| e.kv_len + e.gdn_tokens).sum()
    }

    fn insert(&mut self, prompt: Vec<u32>, kv_len: usize, gdn_tokens: usize) {
        if prompt.is_empty() || kv_len == 0 || kv_len + gdn_tokens > self.max {
            return;
        }
        self.clock += 1;
        let last_used = self.clock;
        if let Some(e) = self.entries.iter_mut().find(|e| e.prompt == prompt) {
            e.kv_len = kv_len;
            e.gdn_tokens = gdn_tokens;
            e.last_used = last_used;
        } else {
            self.entries.push(RefEntry {
                prompt,
                kv_len,
                gdn_tokens,
                last_used,
            });
        }
        self.evict();
    }

    fn evict(&mut self) {
        while self.total() > self.max {
            let mut victim = 0usize;
            for i in 1..self.entries.len() {
                if self.entries[i].last_used < self.entries[victim].last_used {
                    victim = i;
                }
            }
            self.entries.remove(victim);
        }
    }

    fn touch(&mut self, i: usize) {
        self.clock += 1;
        if let Some(e) = self.entries.get_mut(i) {
            e.last_used = self.clock;
        }
    }

    fn set_max(&mut self, max: usize) {
        self.max = max;
        self.evict();
    }

    fn lcp(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
    }

    fn best_match(&self, q: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let lcp = Self::lcp(&e.prompt, q);
            if lcp == 0 {
                continue;
            }
            if best.map(|(_, bl)| lcp > bl).unwrap_or(true) {
                best = Some((i, lcp));
            }
        }
        best
    }

    fn best_full_match(&self, q: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.prompt.is_empty() || Self::lcp(&e.prompt, q) != e.prompt.len() {
                continue;
            }
            if best.map(|(_, bl)| e.prompt.len() > bl).unwrap_or(true) {
                best = Some((i, e.prompt.len()));
            }
        }
        best
    }
}

/// 実装と参照モデルの完全一致 (エントリ列・会計・KV 内容) を検査する。
fn assert_state_eq(pc: &PrefixCache, m: &RefModel, ctx: &str) {
    assert_eq!(pc.len(), m.entries.len(), "{ctx}: entry count");
    assert_eq!(pc.total_weight(), m.total(), "{ctx}: total weight");
    assert_eq!(pc.max_tokens(), m.max, "{ctx}: max_tokens");
    for (i, (e, r)) in pc.entries().iter().zip(m.entries.iter()).enumerate() {
        assert_eq!(e.prompt, r.prompt, "{ctx}: entry {i} prompt");
        assert_eq!(e.kv_len, r.kv_len, "{ctx}: entry {i} kv_len");
        assert_eq!(
            e.kv_len + r.gdn_tokens,
            {
                let gdn_tokens = match &e.gdn {
                    None => 0,
                    Some(states) => {
                        let bytes: usize = states
                            .iter()
                            .flatten()
                            .map(|(c, s)| (c.len() + s.len()) * std::mem::size_of::<f32>())
                            .sum();
                        (bytes + BPT - 1) / BPT
                    }
                };
                e.kv_len + gdn_tokens
            },
            "{ctx}: entry {i} weight"
        );
        assert_eq!(
            e.gdn.is_some(),
            r.gdn_tokens > 0,
            "{ctx}: entry {i} gdn presence"
        );
        assert_eq!(e.k.len(), e.v.len(), "{ctx}: entry {i} K/V layer count");
        for l in 0..e.k.len() {
            let is_gdn = e.gdn.as_ref().map(|g| g[l].is_some()).unwrap_or(false);
            if is_gdn {
                assert!(
                    e.k[l].is_empty() && e.v[l].is_empty(),
                    "{ctx}: entry {i} layer {l} GDN 層の KV は空"
                );
            } else {
                assert_eq!(
                    e.k[l].len(),
                    e.kv_len * 2,
                    "{ctx}: entry {i} layer {l} K 長"
                );
                assert_rows_eq(&e.k[l], &e.prompt, l, e.k[l].len());
                for (j, x) in e.v[l].iter().enumerate() {
                    assert_eq!(
                        *x,
                        -fill_value(tag_of(&e.prompt), l, j),
                        "{ctx}: entry {i} layer {l} V[{j}]"
                    );
                }
            }
        }
        if let Some(states) = &e.gdn {
            for (l, st) in states.iter().enumerate() {
                if st.is_none() {
                    continue;
                }
                let (cv, ssm) = st.as_ref().unwrap();
                for (j, x) in cv.iter().enumerate() {
                    assert_eq!(*x, 100.0 + j as f32, "{ctx}: entry {i} layer {l} conv[{j}]");
                }
                for (j, x) in ssm.iter().enumerate() {
                    assert_eq!(*x, -200.0 - j as f32, "{ctx}: entry {i} layer {l} ssm[{j}]");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 空 / 単一トークン / 重複
// ---------------------------------------------------------------------------

#[test]
fn empty_and_single_token_sequences() {
    let mut pc = PrefixCache::new(8, BPT);
    assert!(pc.is_empty());

    // 空 prompt・kv_len 0 はどちらも格納しない (会計に痕跡を残さない)
    let (k, v) = kv_only_snapshot(&[], 1, 1, 2);
    pc.insert_snapshot(vec![], k, v, 1, None);
    assert!(pc.is_empty());
    let (k, v) = kv_only_snapshot(&[1], 0, 1, 2);
    pc.insert_snapshot(vec![1], k, v, 0, None);
    assert!(pc.is_empty());
    assert_eq!(pc.total_weight(), 0);

    // 空クエリは LCP 0 なのでどのエントリにも一致しない
    assert!(pc.best_match(&[]).is_none());
    assert!(pc.best_full_match(&[]).is_none());

    // 単一トークン
    insert_kv_only(&mut pc, &[5], 1, 1);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.total_weight(), 1);
    assert_eq!(pc.best_match(&[5]), Some((0, 1)));
    assert_eq!(pc.best_match(&[5, 6, 7]), Some((0, 1)));
    assert_eq!(pc.best_full_match(&[5, 6, 7]), Some((0, 1)));
    assert_eq!(pc.best_match(&[6]), None);
    assert_eq!(pc.best_full_match(&[6, 5]), None);
    assert!(pc.contains_prompt(&[5]));
    assert!(!pc.contains_prompt(&[5, 6]));

    // 単一トークンの復元は先頭 1 行だけをコピーする
    let mut dst = KvCache::new(1, 2, 4);
    assert!(pc.restore_into(0, 1, &mut dst));
    assert_eq!(dst.len(), 1);
    let (dk, dv) = dst.kv_bufs_ref(0);
    assert_rows_eq(dk, &[5], 0, 2);
    assert_eq!(dv[0], -fill_value(tag_of(&[5]), 0, 0));
}

#[test]
fn duplicate_insert_replaces_in_place_and_refreshes_lru() {
    let mut pc = PrefixCache::new(10, BPT);
    insert_kv_only(&mut pc, &[1, 2], 2, 1);
    insert_kv_only(&mut pc, &[3, 4], 2, 1);
    assert_eq!(pc.len(), 2);
    assert_eq!(pc.total_weight(), 4);

    // 同一 prompt は置き換え (位置は不変・重みは新しい kv_len)
    insert_kv_only(&mut pc, &[1, 2], 5, 1);
    assert_eq!(pc.len(), 2, "重複挿入でエントリは増えない");
    assert_eq!(pc.total_weight(), 7);
    assert_eq!(pc.entries()[0].prompt, vec![1, 2]);
    assert_eq!(pc.entries()[0].kv_len, 5);
    assert_eq!(pc.entries()[1].prompt, vec![3, 4]);
    // 内容も置き換わる (古い kv_len の行が残らない)
    assert_eq!(pc.entries()[0].k[0].len(), 5 * 2);

    // 置き換えは LRU 時刻を最新にする → 予算を詰めると [3,4] が先に落ちる
    pc.set_max_tokens(5);
    assert_eq!(pc.len(), 1);
    assert!(pc.contains_prompt(&[1, 2]));
    assert!(!pc.contains_prompt(&[3, 4]));
    assert_eq!(pc.total_weight(), 5);
}

// ---------------------------------------------------------------------------
// 2. 部分接頭辞 (中間ノード相当) の復元
// ---------------------------------------------------------------------------

#[test]
fn partial_prefix_restore_copies_only_first_n_rows() {
    let prompt = [1u32, 2, 3, 4, 5];
    let mut pc = PrefixCache::new(100, BPT);
    insert_kv_only(&mut pc, &prompt, 5, 1);

    // LCP 3 (プロンプトは entry を完全には含まない) → best_full_match は None
    assert_eq!(pc.best_match(&[1, 2, 3, 9]), Some((0, 3)));
    assert_eq!(pc.best_full_match(&[1, 2, 3, 9]), None);
    // 完全包含なら best_full_match が全長を返す
    assert_eq!(pc.best_full_match(&[1, 2, 3, 4, 5, 6]), Some((0, 5)));

    let mut dst = make_cache(1, 2, 16, 6, 777); // 6 行を sentinel で埋めておく
    assert!(pc.restore_into(0, 3, &mut dst));
    assert_eq!(dst.len(), 3);
    let (dk, dv) = dst.kv_bufs_ref(0);
    assert_rows_eq(dk, &prompt, 0, 3 * 2);
    for (j, x) in dv.iter().take(3 * 2).enumerate() {
        assert_eq!(*x, -fill_value(tag_of(&prompt), 0, j));
    }
    // 復元していない行は sentinel のまま (n 行より後を書いてはならない)
    for j in 3 * 2..6 * 2 {
        assert_eq!(
            dk[j],
            fill_value(777, 0, j),
            "restore が n 行より後を上書きした (K[{j}])"
        );
        assert_eq!(
            dv[j],
            -fill_value(777, 0, j),
            "restore が V[{j}] を上書きした"
        );
    }

    // n が kv_len / prompt 長 / dst 容量を超える要求は false (状態不変)
    let mut dst2 = KvCache::new(1, 2, 4); // max_len 4 < 5
    assert!(!pc.restore_into(0, 5, &mut dst2));
    assert_eq!(dst2.len(), 0);
    assert!(dst2.kv_bufs_ref(0).0.iter().all(|&x| x == 0.0));
    assert!(!pc.restore_into(0, 6, &mut dst2), "prompt 長を超える n");
    assert!(!pc.restore_into(0, 0, &mut dst2), "n = 0 は復元ではない");
    assert!(!pc.restore_into(9, 1, &mut dst2), "範囲外 index");
}

// ---------------------------------------------------------------------------
// 3. 深い分岐 + 追い出し順序 + 会計の厳密一致
// ---------------------------------------------------------------------------

#[test]
fn branching_tree_eviction_orders_match_reference_and_leave_no_stale_rows() {
    // 接頭辞を共有する分岐 (radix の兄弟分岐に相当)
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 2, 3, 4],
        vec![1, 2, 3, 4, 10],
        vec![1, 2, 3, 4, 11],
        vec![1, 2, 3, 4, 10, 12],
        vec![1, 2, 9],
        vec![1, 2, 3],
        vec![7, 8],
        vec![1, 2, 3, 4, 10, 12, 13],
    ];
    let kv_lens = [4usize, 5, 5, 6, 3, 3, 2, 7];

    let mut pc = PrefixCache::new(64, BPT);
    let mut m = RefModel::new(64);
    for (p, &n) in prompts.iter().zip(kv_lens.iter()) {
        insert_kv_only(&mut pc, p, n, 1);
        m.insert(p.clone(), n, 0);
        assert_state_eq(&pc, &m, "insert");
    }
    assert_eq!(pc.len(), prompts.len());

    // 触る順を変えながら予算を段階的に詰める
    let touches = [
        (3usize, 40usize),
        (0, 36),
        (5, 30),
        (6, 24),
        (1, 18),
        (2, 12),
        (4, 6),
        (0, 0),
    ];
    for (idx, max) in touches {
        pc.touch(idx);
        m.touch(idx);
        pc.set_max_tokens(max);
        m.set_max(max);
        assert_state_eq(&pc, &m, &format!("shrink to {max} after touch {idx}"));
        assert!(
            pc.total_weight() <= max,
            "会計が予算を超えている: {} > {max}",
            pc.total_weight()
        );
    }
    assert!(pc.is_empty(), "予算 0 で全エントリが落ちる");

    // 予算を戻しても復活しない (clear の意味論)
    pc.set_max_tokens(64);
    m.set_max(64);
    assert!(pc.is_empty());
    assert_state_eq(&pc, &m, "budget restored");

    // 再挿入したエントリが古い行を引きずらない
    insert_kv_only(&mut pc, &prompts[3], kv_lens[3], 1);
    let mut dst = KvCache::new(1, 2, 32);
    assert!(pc.restore_into(0, kv_lens[3], &mut dst));
    let (dk, _) = dst.kv_bufs_ref(0);
    assert_rows_eq(dk, &prompts[3], 0, kv_lens[3] * 2);
}

#[test]
fn evicted_prefix_is_not_resurrected_and_index_reuse_is_current_occupant() {
    let a = vec![10u32, 11, 12];
    let b = vec![20u32, 21, 22];
    let mut pc = PrefixCache::new(6, BPT);
    insert_kv_only(&mut pc, &a, 3, 1);
    insert_kv_only(&mut pc, &b, 3, 1);
    assert_eq!(pc.len(), 2);

    // a を落とす (a が古い)。b が index 0 へ詰まる。
    pc.set_max_tokens(3);
    assert_eq!(pc.len(), 1);
    assert!(pc.contains_prompt(&b));
    assert!(!pc.contains_prompt(&a));
    assert_eq!(pc.entries()[0].prompt, b);

    // 旧 index 0 への復元は「現在の occupant」= b の行を返す (a の残骸ではない)
    let mut dst = KvCache::new(1, 2, 16);
    assert!(pc.restore_into(0, 3, &mut dst));
    let (dk, _) = dst.kv_bufs_ref(0);
    assert_rows_eq(dk, &b, 0, 6);
    assert_ne!(
        dk[0],
        fill_value(tag_of(&a), 0, 0),
        "evict 済みエントリの行が残っている"
    );

    // a と接頭辞を共有しないので a のクエリは一致なし
    assert!(pc.best_match(&a).is_none());
    assert!(pc.best_full_match(&a).is_none());
}

// ---------------------------------------------------------------------------
// 4. 予算超過エントリの拒否と既存状態の非破壊
// ---------------------------------------------------------------------------

#[test]
fn oversized_insert_is_rejected_without_corrupting_existing_entries() {
    let mut pc = PrefixCache::new(10, BPT);
    insert_kv_only(&mut pc, &[1, 1], 4, 1);
    insert_kv_only(&mut pc, &[2, 2], 5, 1);
    assert_eq!(pc.total_weight(), 9);

    let snapshot = |pc: &PrefixCache| -> Vec<(Vec<u32>, usize, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        pc.entries()
            .iter()
            .map(|e| (e.prompt.clone(), e.kv_len, e.k.clone(), e.v.clone()))
            .collect()
    };
    let before = snapshot(&pc);

    // KV 単体で上限超過
    let (k, v) = kv_only_snapshot(&[3, 3], 11, 1, 2);
    pc.insert_snapshot(vec![3, 3], k, v, 11, None);
    // GDN 状態込みで上限超過 (kv 4 + 状態 (12+13)*4B = 100B → 7 トークン = 11 > 10)
    let (k, v, gdn, tokens) = hybrid_snapshot(&[4, 4], 4, 12, 13);
    assert_eq!(tokens, 7, "(12+13) f32 = 100B → 切り上げ 7 トークン");
    pc.insert_snapshot(vec![4, 4], k, v, 4, Some(gdn));
    // kv_len が usize 近傍 (飽和演算で必ず上限超過になる)
    pc.insert_snapshot(
        vec![5, 5],
        vec![Vec::new()],
        vec![Vec::new()],
        usize::MAX,
        None,
    );
    // 空 prompt + 巨大 kv_len
    pc.insert_snapshot(
        vec![],
        vec![Vec::new()],
        vec![Vec::new()],
        usize::MAX - 1,
        None,
    );

    assert_eq!(pc.len(), 2, "拒否された挿入でエントリが増えてはならない");
    assert_eq!(
        pc.total_weight(),
        9,
        "拒否された挿入で会計が動いてはならない"
    );
    let after = snapshot(&pc);
    assert_eq!(before.len(), after.len());
    for (b, a) in before.iter().zip(after.iter()) {
        assert_eq!(b.0, a.0);
        assert_eq!(b.1, a.1);
        assert_eq!(b.2, a.2, "既存エントリの K が書き換わった");
        assert_eq!(b.3, a.3, "既存エントリの V が書き換わった");
    }
}

// ---------------------------------------------------------------------------
// 5. in-flight 安全性 (restore はコピー) と LRU touch 保護
// ---------------------------------------------------------------------------

#[test]
fn restored_slot_survives_eviction_and_cache_clear() {
    let b = vec![30u32, 31, 32];
    let mut pc = PrefixCache::new(6, BPT);
    insert_kv_only(&mut pc, &[40, 41, 42], 3, 1);
    insert_kv_only(&mut pc, &b, 3, 1);

    // 走行中セッションのスロットへ復元 (KV はコピーされる)
    let mut slot = KvCache::new(1, 2, 16);
    assert!(pc.restore_into(1, 3, &mut slot));
    let expected: Vec<f32> = (0..6).map(|i| fill_value(tag_of(&b), 0, i)).collect();

    // ストアを全消去しても走行中スロットの KV は無傷
    pc.set_max_tokens(0);
    assert!(pc.is_empty());
    assert_eq!(slot.len(), 3);
    let (sk, _) = slot.kv_bufs_ref(0);
    assert_eq!(&sk[..6], &expected[..], "evict が in-flight KV を壊した");

    // 走行中スロットはそのまま継続できる (次の 1 トークンを追記)
    {
        let (k, v) = slot.kv_bufs(0, 1);
        k[6] = 7.5;
        v[6] = -7.5;
    }
    slot.advance(1);
    assert_eq!(slot.len(), 4);
    let (sk, _) = slot.kv_bufs_ref(0);
    assert_eq!(&sk[..6], &expected[..]);
    assert_eq!(sk[6], 7.5);

    // ストア側は空のまま (slot の追記はストアへ漏れない)
    assert!(pc.is_empty());
    assert!(
        pc.restore_into(0, 1, &mut slot) == false,
        "空ストアは復元不可"
    );
}

#[test]
fn lru_touch_protects_recently_used_entry_under_tight_budget() {
    let mut pc = PrefixCache::new(6, BPT);
    insert_kv_only(&mut pc, &[1, 1, 1], 3, 1);
    insert_kv_only(&mut pc, &[2, 2, 2], 3, 1);
    // 直近使用を [1,1,1] にする → 予算 3 では [2,2,2] が落ちる
    pc.touch(0);
    pc.set_max_tokens(3);
    assert_eq!(pc.len(), 1);
    assert!(pc.contains_prompt(&[1, 1, 1]));
    assert!(!pc.contains_prompt(&[2, 2, 2]));

    // さらに詰めると今度は [1,1,1] も落ちる (保護は「相対」だけ)
    pc.set_max_tokens(2);
    assert!(pc.is_empty());
}

// ---------------------------------------------------------------------------
// 6. GDN + full のペア復元 (hybrid)
// ---------------------------------------------------------------------------

#[test]
fn gdn_state_is_paired_with_kv_and_partial_or_mismatched_restore_is_refused() {
    let prompt = [1u32, 2, 3, 4];
    let mut pc = PrefixCache::new(20, BPT);
    insert_hybrid(&mut pc, &prompt, 4, 2, 3);
    assert_eq!(pc.total_weight(), 4 + 2, "kv 4 + 状態 (20B→2)");
    // GDN 層の KV は空・full 層だけ kv_len 行
    let e = &pc.entries()[0];
    assert!(e.k[1].is_empty() && e.v[1].is_empty());
    assert_eq!(e.k[0].len(), 8);

    // 境界一致: KV + 状態がペアで復元される
    let mut dst = KvCache::new(2, 2, 8);
    dst.attach_gdn_slot(1, 2, 3);
    assert!(pc.restore_into(0, 4, &mut dst));
    assert_eq!(dst.len(), 4);
    assert_rows_eq(dst.kv_bufs_ref(0).0, &prompt, 0, 8);
    let (cv, ssm) = dst.gdn_state_ref(1).unwrap();
    assert_eq!(cv, &[100.0, 101.0]);
    assert_eq!(ssm, &[-200.0, -201.0, -202.0]);

    // 部分復元 (n < prompt 長) は拒否され、復元先は無変更
    let mut dst2 = KvCache::new(2, 2, 8);
    dst2.attach_gdn_slot(1, 2, 3);
    dst2.advance(1);
    assert!(!pc.restore_into(0, 2, &mut dst2));
    assert_eq!(dst2.len(), 1, "拒否時に len を変えてはならない");
    let (cv2, ssm2) = dst2.gdn_state_ref(1).unwrap();
    assert!(cv2.iter().all(|&x| x == 0.0) && ssm2.iter().all(|&x| x == 0.0));

    // 形状不一致 (conv/ssm 長が違う) も拒否・無変更
    let mut dst3 = KvCache::new(2, 2, 8);
    dst3.attach_gdn_slot(1, 3, 5);
    assert!(!pc.restore_into(0, 4, &mut dst3));
    assert_eq!(dst3.len(), 0);
    assert!(dst3.gdn_state_ref(1).unwrap().0.iter().all(|&x| x == 0.0));

    // GDN スロットを持たない復元先へは状態付きエントリを復元しない
    let mut plain = KvCache::new(2, 2, 8);
    assert!(!pc.restore_into(0, 4, &mut plain));
    assert_eq!(plain.len(), 0);

    // KV のみのエントリを GDN スロット持ちの復元先へ入れるのも拒否
    insert_kv_only(&mut pc, &[9, 9], 2, 2);
    let mut dst4 = KvCache::new(2, 2, 8);
    dst4.attach_gdn_slot(1, 2, 3);
    let kv_only_idx = pc
        .entries()
        .iter()
        .position(|e| e.prompt == vec![9, 9])
        .unwrap();
    assert!(!pc.restore_into(kv_only_idx, 2, &mut dst4));
    assert_eq!(dst4.len(), 0);
}

#[test]
fn gdn_snapshot_weight_uses_ceiling_and_rejects_over_budget() {
    // (2,2): 16B → 1 トークン / (3,5): 32B → 2 トークン
    let mut pc = PrefixCache::new(5, BPT);
    insert_hybrid(&mut pc, &[1], 4, 2, 2);
    assert_eq!(pc.total_weight(), 5);
    insert_hybrid(&mut pc, &[2], 3, 3, 5);
    // 5 + 3 + 2 = 10 > 5 → 古い [1] が落ちて 5 に収まる
    assert_eq!(pc.len(), 1);
    assert!(pc.contains_prompt(&[2]));
    assert_eq!(pc.total_weight(), 5);

    // 単体で予算超過の状態付きエントリは格納されない
    let mut pc2 = PrefixCache::new(4, BPT);
    insert_hybrid(&mut pc2, &[3], 3, 3, 5); // 3 + 2 = 5 > 4
    assert!(pc2.is_empty());
}

// ---------------------------------------------------------------------------
// 7. 予算 0 (clear) と復帰
// ---------------------------------------------------------------------------

#[test]
fn set_max_tokens_zero_clears_and_budget_restore_does_not_resurrect() {
    let mut pc = PrefixCache::new(12, BPT);
    insert_kv_only(&mut pc, &[1], 4, 1);
    insert_kv_only(&mut pc, &[2], 4, 1);
    assert_eq!(pc.len(), 2);

    pc.set_max_tokens(0);
    assert!(pc.is_empty());
    assert_eq!(pc.total_weight(), 0);
    assert_eq!(pc.max_tokens(), 0);

    pc.set_max_tokens(12);
    assert!(
        pc.is_empty(),
        "clear 後に予算を戻してもエントリは復活しない"
    );
    assert_eq!(pc.max_tokens(), 12);

    // 予算 0 では挿入も拒否される (重み > 0 のため)
    pc.set_max_tokens(0);
    insert_kv_only(&mut pc, &[3], 1, 1);
    assert!(pc.is_empty());
    pc.set_max_tokens(12);
    insert_kv_only(&mut pc, &[3], 1, 1);
    assert_eq!(pc.len(), 1);
}

// ---------------------------------------------------------------------------
// 8. 決定的ランダム fuzz (参照モデルとの厳密一致)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(2) | 1)
    }
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        (self.next() as usize) % n
    }
}

fn fuzz_pool() -> Vec<Vec<u32>> {
    vec![
        vec![1],
        vec![1, 2],
        vec![1, 2, 3],
        vec![1, 2, 3, 4],
        vec![1, 2, 9],
        vec![1, 5],
        vec![2, 2, 2],
        vec![7, 8, 9, 10],
        vec![7, 8],
        vec![3],
    ]
}

/// 1 seed 分の fuzz を実行し、各 op 後の (len, total_weight, max_tokens) 列を返す。
fn run_fuzz(seed: u64) -> Vec<(usize, usize, usize)> {
    let pool = fuzz_pool();
    let mut rng = Rng::new(seed);
    let mut pc = PrefixCache::new(20, BPT);
    let mut m = RefModel::new(20);
    let mut trace = Vec::with_capacity(600);

    for op in 0..600 {
        match rng.below(100) {
            // insert (45%)
            0..=44 => {
                let prompt: Vec<u32> = if rng.below(10) < 6 {
                    pool[rng.below(pool.len())].clone()
                } else {
                    let len = 1 + rng.below(8);
                    (0..len).map(|_| 1 + rng.below(6) as u32).collect()
                };
                // 10% は kv_len < prompt 長 (部分スナップショット)
                let kv_len = if rng.below(10) == 0 {
                    1 + rng.below(prompt.len())
                } else {
                    prompt.len()
                };
                match rng.below(3) {
                    0 => {
                        insert_hybrid(&mut pc, &prompt, kv_len, 2, 2);
                        m.insert(prompt, kv_len, 1);
                    }
                    1 => {
                        insert_hybrid(&mut pc, &prompt, kv_len, 3, 5);
                        m.insert(prompt, kv_len, 2);
                    }
                    _ => {
                        insert_kv_only(&mut pc, &prompt, kv_len, 1);
                        m.insert(prompt, kv_len, 0);
                    }
                }
            }
            // lookup (20%)
            45..=64 => {
                let len = rng.below(9);
                let q: Vec<u32> = (0..len).map(|_| 1 + rng.below(6) as u32).collect();
                assert_eq!(
                    pc.best_match(&q),
                    m.best_match(&q),
                    "seed {seed} op {op}: best_match({q:?})"
                );
                assert_eq!(
                    pc.best_full_match(&q),
                    m.best_full_match(&q),
                    "seed {seed} op {op}: best_full_match({q:?})"
                );
                assert_eq!(
                    pc.contains_prompt(&q),
                    m.entries.iter().any(|e| e.prompt == q),
                    "seed {seed} op {op}: contains_prompt({q:?})"
                );
            }
            // touch (15%): 範囲外 index も含める (clock だけ進む)
            65..=79 => {
                let i = rng.below(pc.len() + 2);
                pc.touch(i);
                m.touch(i);
            }
            // set_max_tokens (10%)
            80..=89 => {
                let max = rng.below(31);
                pc.set_max_tokens(max);
                m.set_max(max);
            }
            // clear (10%): server の DELETE /v1/cache と同じ経路
            _ => {
                let saved = pc.max_tokens();
                pc.set_max_tokens(0);
                pc.set_max_tokens(saved);
                m.set_max(0);
                m.set_max(saved);
            }
        }
        assert_state_eq(&pc, &m, &format!("seed {seed} op {op}"));
        trace.push((pc.len(), pc.total_weight(), pc.max_tokens()));
    }
    trace
}

#[test]
fn randomized_model_check_matches_reference_model() {
    for seed in [1u64, 0x5EED_4484, 0xDEAD_BEEF_1234] {
        let trace = run_fuzz(seed);
        assert_eq!(trace.len(), 600);
        // 会計は常にその時点の予算内・負にならない
        for (len, total, max) in &trace {
            assert!(*total <= *max, "seed {seed}: total {total} > max {max}");
            assert!(*len <= 600, "seed {seed}: エントリ数が操作数を超えた");
        }
    }
}

// ---------------------------------------------------------------------------
// 9. 合計重みの飽和 (P4484 回帰)
// ---------------------------------------------------------------------------

/// エントリ単体の重みは P4264 で飽和加算になったが、**合計** を素の `sum()` で
/// 取ると、極端な kv_len を持つ複数エントリで usize がラップし、合計が小さく
/// 見えて LRU eviction が走らない (予算超過のエントリが残る)。
/// 飽和なら合計は必ず上限を超え、eviction が機能する。
#[test]
fn total_weight_saturates_instead_of_wrapping() {
    // 単体では上限以下 (usize::MAX) なので受理される。k/v は空でも
    // insert_snapshot は kv_len だけを会計に使う (壊れた/外部由来スナップショット)。
    let huge = usize::MAX / 2 + 1;
    let mut pc = PrefixCache::new(usize::MAX, BPT);
    pc.insert_snapshot(vec![1], vec![vec![]], vec![vec![]], huge, None);
    pc.insert_snapshot(vec![2], vec![vec![]], vec![vec![]], huge, None);
    assert_eq!(pc.len(), 2);
    // 素の sum なら 2 * huge が usize でラップして 1 になる。
    assert_eq!(
        pc.total_weight(),
        usize::MAX,
        "合計重みは飽和しなければならない (ラップすると会計が小さく見える)"
    );

    // 予算を huge 未満へ下げると、単体で予算を超えるエントリは必ず落ちる。
    pc.set_max_tokens(usize::MAX / 2);
    assert!(
        pc.is_empty(),
        "飽和していないと eviction が走らず予算超過のエントリが残る"
    );
    assert_eq!(pc.total_weight(), 0);
}

#[test]
fn fuzz_is_deterministic_for_fixed_seed() {
    assert_eq!(run_fuzz(0x4484), run_fuzz(0x4484));
}
