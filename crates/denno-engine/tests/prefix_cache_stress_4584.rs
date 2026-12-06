//! task 4584: prefix cache の敵対的プロンプト木ストレス監査 (CPU のみ・決定的)。
//!
//! `denno_engine::prefix_cache::PrefixCache` の会計 (`total_weight`) と LRU
//! eviction を、`radix_kv_invariants_4484.rs` より広い入力で叩く。
//!
//! 対象はフラットなエントリ列 + LRU 時刻の実装なので、radix 木の
//! 「中間ノード / 兄弟分岐」は「長さ 1..512 の共有接頭辞を持つエントリ群」に
//! 読み替える。監査する不変条件:
//!
//! 1. 会計保存: 各操作後 `total_weight() <= max_tokens()`、合計は各エントリ重みの
//!    厳密な和と一致し (checked 加算で溢れない)、重みは負にならない。
//! 2. 孤児なし: 空 prompt / kv_len 0 のエントリは存在せず、同一 prompt を二重に
//!    持たない。予算 0 へ落とすと空になり、予算を戻しても復活しない。
//! 3. 挿入境界: 予算 0・予算 1・単体で予算超過 (`entry_weight > budget`) の挿入は
//!    既存エントリを一切変えずに拒否される (fail-closed)。
//! 4. 重複 / 空 / LCP: 同一 prompt の再挿入は in-place 置換、空 prompt `[]` は
//!    拒否、`best_match` (LCP 最大・`lcp <= prompt.len()`) と `best_full_match`
//!    (`lcp == entry.prompt.len()` の完全一致のみ) は総当たりと一致する。
//!
//! 乱数は固定 seed の xorshift のみ。時刻・環境変数・GPU に依存しない。

use std::collections::HashSet;

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};

/// 1 層 kv_dim 2 の KvCache の bytes_per_token (2*2*4)。hybrid (2 層・1 層 GDN)
/// も KV 層 1 本なので同じ 16 になる。
const BPT: usize = 16;
/// プロンプト接頭辞を共有させる語彙ベース。token[i] は i だけで決まるので、
/// 長い stem の先頭 l トークンは短い stem と完全一致する。
const STEM_LENS: [usize; 11] = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512];

// ---------------------------------------------------------------------------
// 決定的 RNG
// ---------------------------------------------------------------------------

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

    fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        (self.next() as usize) % n
    }
}

// ---------------------------------------------------------------------------
// 合成データ
// ---------------------------------------------------------------------------

fn stems() -> Vec<Vec<u32>> {
    STEM_LENS
        .iter()
        .map(|&l| (0..l).map(|i| ((i as u32) * 13 + 7) % 100).collect())
        .collect()
}

/// 層 0 に `kv_len` 行を書き、len = `kv_len` にした 1 層キャッシュ。
fn kv_only_snapshot(kv_len: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut c = KvCache::new(1, 2, kv_len.max(1));
    {
        let (k, v) = c.kv_bufs(0, kv_len);
        for i in 0..kv_len * 2 {
            k[i] = i as f32 + 0.5;
            v[i] = -(i as f32);
        }
    }
    c.advance(kv_len);
    c.snapshot(kv_len)
}

/// 2 層 (層 1 が GDN) のスナップショット。戻り値の 4 番目は GDN 状態の
/// トークン換算重み (切り上げ)。
fn hybrid_snapshot(
    kv_len: usize,
    conv_len: usize,
    ssm_len: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, GdnStateSnapshot, usize) {
    let mut c = KvCache::new(2, 2, kv_len.max(1));
    c.attach_gdn_slot(1, conv_len, ssm_len);
    {
        let (k, v) = c.kv_bufs(0, kv_len);
        for i in 0..kv_len * 2 {
            k[i] = i as f32 + 0.25;
            v[i] = -(i as f32);
        }
        let (cv, ssm) = c.gdn_state_mut(1).expect("GDN スロット");
        for (i, x) in cv.iter_mut().enumerate() {
            *x = i as f32;
        }
        for (i, x) in ssm.iter_mut().enumerate() {
            *x = -(i as f32);
        }
    }
    c.advance(kv_len);
    let (k, v) = c.snapshot(kv_len);
    let gdn = c.gdn_snapshot();
    let bytes = (conv_len + ssm_len) * std::mem::size_of::<f32>();
    let tokens = (bytes + BPT - 1) / BPT;
    (k, v, gdn, tokens)
}

/// エントリ 1 本の重み (prefix_cache の式と同じ)。
fn entry_weight(kv_len: usize, gdn: &Option<GdnStateSnapshot>, bpt: usize) -> usize {
    let gdn_bytes = match gdn {
        None => 0,
        Some(states) => states
            .iter()
            .flatten()
            .map(|(c, s)| (c.len() + s.len()) * std::mem::size_of::<f32>())
            .sum::<usize>(),
    };
    kv_len + (gdn_bytes + bpt - 1) / bpt
}

// ---------------------------------------------------------------------------
// 参照モデル (LRU セマンティクスの写し)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RefEntry {
    prompt: Vec<u32>,
    kv_len: usize,
    gdn_tokens: usize,
    last_used: u64,
}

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
            if best.map_or(true, |(_, bl)| lcp > bl) {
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
            if best.map_or(true, |(_, bl)| e.prompt.len() > bl) {
                best = Some((i, e.prompt.len()));
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// 不変条件
// ---------------------------------------------------------------------------

fn check_invariants(pc: &PrefixCache, bpt: usize, ctx: &str) {
    assert!(
        pc.total_weight() <= pc.max_tokens(),
        "{ctx}: total_weight {} > max_tokens {}",
        pc.total_weight(),
        pc.max_tokens()
    );
    assert_eq!(pc.len(), pc.entries().len(), "{ctx}: len と entries");

    let mut sum = 0usize;
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    for (i, e) in pc.entries().iter().enumerate() {
        assert!(!e.prompt.is_empty(), "{ctx}: 空 prompt のエントリ {i}");
        assert!(e.kv_len >= 1, "{ctx}: kv_len 0 のエントリ {i}");
        assert!(
            e.kv_len <= pc.max_tokens(),
            "{ctx}: kv_len {} が予算 {} を超えるエントリ {i}",
            e.kv_len,
            pc.max_tokens()
        );
        assert!(seen.insert(e.prompt.clone()), "{ctx}: 重複 prompt {i}");
        assert_eq!(e.k.len(), e.v.len(), "{ctx}: K/V の層数 {i}");

        let w = entry_weight(e.kv_len, &e.gdn, bpt);
        assert!(
            w <= pc.max_tokens(),
            "{ctx}: エントリ {i} の重み {w} が予算超過"
        );
        sum = sum
            .checked_add(w)
            .unwrap_or_else(|| panic!("{ctx}: 重み合計が usize で溢れた"));

        for layer in 0..e.k.len() {
            let gdn_layer = e
                .gdn
                .as_ref()
                .map_or(false, |g| g.get(layer).map_or(false, |s| s.is_some()));
            if gdn_layer {
                assert!(
                    e.k[layer].is_empty() && e.v[layer].is_empty(),
                    "{ctx}: GDN 層 {layer} に KV がある (エントリ {i})"
                );
            } else {
                assert_eq!(
                    e.k[layer].len(),
                    e.kv_len * 2,
                    "{ctx}: K 行長 (エントリ {i} 層 {layer})"
                );
                assert_eq!(
                    e.v[layer].len(),
                    e.kv_len * 2,
                    "{ctx}: V 行長 (エントリ {i} 層 {layer})"
                );
            }
        }
        if let Some(g) = &e.gdn {
            assert_eq!(g.len(), e.k.len(), "{ctx}: GDN 状態の層数 {i}");
        }
    }
    assert_eq!(sum, pc.total_weight(), "{ctx}: 重み合計の再計算");
}

// ---------------------------------------------------------------------------
// 1. 深い / 広いプロンプト木の会計保存 (1,000+ 挿入・退避)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_prompt_tree_conserves_accounting_over_1000_inserts() {
    let stems = stems();
    let mut rng = Rng::new(0x4584_0001);
    let mut pc = PrefixCache::new(1024, BPT);
    let mut m = RefModel::new(1024);

    let mut insert_ops = 0usize;
    let mut evicted = 0usize;

    for step in 0..1800usize {
        let ctx = format!("step {step}");
        let before = pc.len();
        match rng.below(100) {
            // insert (60%)
            0..=59 => {
                insert_ops += 1;
                let prompt = gen_prompt(&mut rng, &stems, pc.entries());
                let plen = prompt.len();
                let kv_len = match rng.below(100) {
                    0..=79 => plen,
                    80..=94 => 1 + rng.below(plen),
                    _ => plen + rng.below(4),
                };
                if rng.below(100) < 40 {
                    let (cl, sl) = match rng.below(3) {
                        0 => (2, 2),
                        1 => (3, 5),
                        _ => (4, 4),
                    };
                    let (k, v, gdn, tokens) = hybrid_snapshot(kv_len, cl, sl);
                    pc.insert_snapshot(prompt.clone(), k, v, kv_len, Some(gdn));
                    m.insert(prompt, kv_len, tokens);
                } else {
                    let (k, v) = kv_only_snapshot(kv_len);
                    pc.insert_snapshot(prompt.clone(), k, v, kv_len, None);
                    m.insert(prompt, kv_len, 0);
                }
            }
            // lookup (20%): 総当たりと一致・LCP の境界を検査
            60..=79 => {
                let q = gen_query(&mut rng, &stems, pc.entries());
                let got = pc.best_match(&q);
                assert_eq!(got, m.best_match(&q), "{ctx}: best_match({q:?})");
                if let Some((i, lcp)) = got {
                    let e = &pc.entries()[i];
                    assert!(lcp > 0, "{ctx}: LCP 0 が返った");
                    assert!(lcp <= e.prompt.len(), "{ctx}: LCP > エントリ長");
                    assert!(lcp <= q.len(), "{ctx}: LCP > query 長");
                    assert_eq!(q[..lcp], e.prompt[..lcp], "{ctx}: LCP が一致しない");
                }
                let got_full = pc.best_full_match(&q);
                assert_eq!(
                    got_full,
                    m.best_full_match(&q),
                    "{ctx}: best_full_match({q:?})"
                );
                if let Some((i, lcp)) = got_full {
                    let e = &pc.entries()[i];
                    assert_eq!(lcp, e.prompt.len(), "{ctx}: 完全一致の LCP が全長でない");
                    assert_eq!(q[..lcp], e.prompt[..], "{ctx}: 完全一致が崩れている");
                }
            }
            // touch (12%): 範囲外 index も含める
            80..=91 => {
                let i = rng.below(pc.len() + 2);
                pc.touch(i);
                m.touch(i);
            }
            // set_max_tokens (16%): 予算 0 / 1 を含む
            92..=97 => {
                let max = [0usize, 1, 2, 8, 64, 256, 1024, 4096][rng.below(8)];
                pc.set_max_tokens(max);
                m.set_max(max);
            }
            // clear (2%): server の DELETE /v1/cache と同じ経路
            _ => {
                let saved = pc.max_tokens();
                pc.set_max_tokens(0);
                pc.set_max_tokens(saved);
                m.set_max(0);
                m.set_max(saved);
            }
        }
        evicted += before.saturating_sub(pc.len());
        assert_eq!(pc.len(), m.entries.len(), "{ctx}: エントリ数");
        assert_eq!(pc.total_weight(), m.total(), "{ctx}: 合計重み");
        assert_eq!(pc.max_tokens(), m.max, "{ctx}: max_tokens");
        for (e, r) in pc.entries().iter().zip(m.entries.iter()) {
            assert_eq!(e.prompt, r.prompt, "{ctx}: エントリ順序");
            assert_eq!(e.kv_len, r.kv_len, "{ctx}: kv_len");
        }
        check_invariants(&pc, BPT, &ctx);
    }

    assert!(insert_ops > 1000, "挿入操作が 1,000 回未満: {insert_ops}");
    assert!(evicted > 100, "退避が十分に起きていない: {evicted}");
}

/// 既存エントリから派生 (延長 / 切り詰め / 完全重複) させるか、共有接頭辞の
/// stem から新規生成する。
fn gen_prompt(
    rng: &mut Rng,
    stems: &[Vec<u32>],
    existing: &[denno_engine::prefix_cache::PrefixEntry],
) -> Vec<u32> {
    if !existing.is_empty() && rng.below(100) < 30 {
        let base = &existing[rng.below(existing.len())].prompt;
        let mut p = base.clone();
        match rng.below(3) {
            0 => {
                if p.len() > 1 {
                    let cut = 1 + rng.below(p.len() - 1);
                    p.truncate(cut);
                }
            }
            1 => {
                let n = 1 + rng.below(3);
                for _ in 0..n {
                    p.push(200 + rng.below(16) as u32);
                }
            }
            _ => {} // 完全重複
        }
        return p;
    }
    let mut p = stems[rng.below(stems.len())].clone();
    let extra = rng.below(4);
    for _ in 0..extra {
        p.push(200 + rng.below(16) as u32);
    }
    p
}

fn gen_query(
    rng: &mut Rng,
    stems: &[Vec<u32>],
    existing: &[denno_engine::prefix_cache::PrefixEntry],
) -> Vec<u32> {
    match rng.below(4) {
        0 => Vec::new(), // 空クエリ
        1 if !existing.is_empty() => {
            let mut p = existing[rng.below(existing.len())].prompt.clone();
            if rng.below(2) == 0 && p.len() > 1 {
                let cut = 1 + rng.below(p.len() - 1);
                p.truncate(cut);
            } else {
                p.push(200 + rng.below(16) as u32);
            }
            p
        }
        _ => {
            let mut p = stems[rng.below(stems.len())].clone();
            if rng.below(2) == 0 {
                let cut = 1 + rng.below(p.len());
                p.truncate(cut);
            }
            p
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 予算 0 / 予算 1 / 過大エントリの fail-closed
// ---------------------------------------------------------------------------

#[test]
fn zero_one_token_budget_and_oversized_inserts_fail_closed() {
    // 予算 0: 何も入らない。
    let mut zero = PrefixCache::new(0, BPT);
    let (k, v) = kv_only_snapshot(1);
    zero.insert_snapshot(vec![1], k, v, 1, None);
    assert!(zero.is_empty(), "予算 0 でエントリが入った");
    check_invariants(&zero, BPT, "budget 0");

    // 予算 1: 1 トークンの KV のみ入り、2 本目で最古が落ちる。
    let mut one = PrefixCache::new(1, BPT);
    let (k, v) = kv_only_snapshot(1);
    one.insert_snapshot(vec![1], k, v, 1, None);
    assert_eq!(one.len(), 1);
    assert_eq!(one.total_weight(), 1);
    let (k, v) = kv_only_snapshot(1);
    one.insert_snapshot(vec![2], k, v, 1, None);
    assert_eq!(one.len(), 1, "予算 1 で 2 本残った");
    assert!(one.contains_prompt(&[2]), "最新が残っていない");
    assert!(!one.contains_prompt(&[1]), "最古が落ちていない");
    assert_eq!(one.total_weight(), 1);
    // 予算 1 では 2 トークン以上は単体で超過 → 既存を壊さず拒否。
    let before_k = one.entries()[0].k[0].clone();
    let (k, v) = kv_only_snapshot(2);
    one.insert_snapshot(vec![3], k, v, 2, None);
    assert_eq!(one.len(), 1);
    assert_eq!(one.entries()[0].k[0], before_k, "拒否が既存を書き換えた");
    // GDN 換算で 2 になるエントリも予算 1 では拒否。
    let (k, v, gdn, tokens) = hybrid_snapshot(1, 2, 2);
    assert_eq!(tokens, 1); // 16B → 1
    let mut one_gdn = PrefixCache::new(1, BPT);
    one_gdn.insert_snapshot(vec![9], k, v, 1, Some(gdn));
    assert!(one_gdn.is_empty(), "kv 1 + gdn 1 = 2 > 1 が入った");
    check_invariants(&one, BPT, "budget 1");

    // 過大エントリ (kv_len 11 > 予算 10) は既存 2 本を巻き込まず拒否。
    let mut pc = PrefixCache::new(10, BPT);
    let (k, v) = kv_only_snapshot(4);
    pc.insert_snapshot(vec![1, 1], k, v, 4, None);
    let (k, v) = kv_only_snapshot(5);
    pc.insert_snapshot(vec![2, 2], k, v, 5, None);
    assert_eq!(pc.total_weight(), 9);
    let snapshot = pc
        .entries()
        .iter()
        .map(|e| (e.prompt.clone(), e.kv_len, e.k.clone(), e.v.clone()))
        .collect::<Vec<_>>();
    let (k, v) = kv_only_snapshot(11);
    pc.insert_snapshot(vec![3, 3], k, v, 11, None);
    let (k, v, gdn, tokens) = hybrid_snapshot(4, 12, 13);
    assert_eq!(tokens, 7); // (12+13)*4=100B → 7、kv 4 + 7 = 11 > 10
    pc.insert_snapshot(vec![4, 4], k, v, 4, Some(gdn));
    assert_eq!(pc.len(), 2, "拒否された挿入で本数が増えた");
    assert_eq!(pc.total_weight(), 9, "拒否された挿入で会計が動いた");
    for (b, a) in snapshot.iter().zip(pc.entries().iter()) {
        assert_eq!(b.0, a.prompt);
        assert_eq!(b.1, a.kv_len);
        assert_eq!(b.2, a.k, "既存エントリの K が書き換わった");
        assert_eq!(b.3, a.v, "既存エントリの V が書き換わった");
    }
    check_invariants(&pc, BPT, "oversized rejects");
}

// ---------------------------------------------------------------------------
// 3. 重複 / 空 / 完全一致 vs strict prefix
// ---------------------------------------------------------------------------

#[test]
fn duplicate_empty_and_lcp_consistency() {
    let mut pc = PrefixCache::new(100, BPT);

    // 空 prompt は拒否 (会計に痕跡を残さない)。
    let (k, v) = kv_only_snapshot(1);
    pc.insert_snapshot(Vec::new(), k, v, 1, None);
    assert!(pc.is_empty());
    assert!(pc.best_match(&[]).is_none());
    assert!(pc.best_full_match(&[]).is_none());

    // 長さ 4 のエントリ。
    let (k, v) = kv_only_snapshot(4);
    pc.insert_snapshot(vec![1, 2, 3, 4], k, v, 4, None);
    assert_eq!(pc.total_weight(), 4);

    // 重複挿入は in-place 置換 (index 不変・本数不変・kv_len 更新)。
    let (k, v) = kv_only_snapshot(6);
    pc.insert_snapshot(vec![1, 2, 3, 4], k, v, 6, None);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.entries()[0].kv_len, 6);
    assert_eq!(pc.total_weight(), 6);
    check_invariants(&pc, BPT, "after dedupe");

    // exact match: query == prompt 全長。
    assert_eq!(pc.best_match(&[1, 2, 3, 4]), Some((0, 4)));
    assert_eq!(pc.best_full_match(&[1, 2, 3, 4]), Some((0, 4)));

    // strict prefix (query が長い): best_match は全長 4、full も 4。
    assert_eq!(pc.best_match(&[1, 2, 3, 4, 9]), Some((0, 4)));
    assert_eq!(pc.best_full_match(&[1, 2, 3, 4, 9]), Some((0, 4)));

    // strict prefix (query が短い): best_match は query 長、full は None。
    assert_eq!(pc.best_match(&[1, 2]), Some((0, 2)));
    assert_eq!(pc.best_full_match(&[1, 2]), None);

    // 途中で分岐: LCP は分岐位置で止まる。
    assert_eq!(pc.best_match(&[1, 2, 9]), Some((0, 2)));
    assert_eq!(pc.best_full_match(&[1, 2, 9]), None);

    // 全長一致候補が複数なら最長を返す (turn base の選択)。
    let (k, v) = kv_only_snapshot(2);
    pc.insert_snapshot(vec![1, 2], k, v, 2, None);
    assert_eq!(pc.best_full_match(&[1, 2, 3, 4, 5]), Some((0, 4)));
    assert_eq!(pc.best_full_match(&[1, 2, 8]), Some((1, 2)));
    check_invariants(&pc, BPT, "lcp consistency");

    // 512 トークン共有接頭辞でも LCP が正確 (予算を 512 以上にした別ストア)。
    let stem: Vec<u32> = (0..512).map(|i| i as u32).collect();
    let mut big = PrefixCache::new(1024, BPT);
    let (k, v) = kv_only_snapshot(512);
    big.insert_snapshot(stem.clone(), k, v, 512, None);
    let idx = big.entries().iter().position(|e| e.prompt == stem).unwrap();
    let mut longer = stem.clone();
    longer.push(9999);
    assert_eq!(big.best_match(&longer), Some((idx, 512)));
    assert_eq!(big.best_full_match(&longer), Some((idx, 512)));
    assert_eq!(big.best_match(&stem[..511]), Some((idx, 511)));
    assert_eq!(big.best_full_match(&stem[..511]), None);
    check_invariants(&big, BPT, "512 stem");
}
