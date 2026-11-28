//! task 2632: `denno_engine::prefix_cache` の高頻度入れ替え監査。
//!
//! 公開 API (`PrefixCache` / `KvCache`) だけで 1,000 回の混在操作
//! (insert / lookup / evict(resize) / touch / restore) を流し、次を固定する。
//!
//! 1. どの操作の直後でも `total_weight() <= max_tokens`。
//! 2. `total_weight()` は各エントリの重み (KV トークン数 + GDN 状態の
//!    トークン換算) の総和に一致し、KV の実バイト数と整合する。
//! 3. `best_match` / `best_full_match` は総当たりの期待値と完全一致する
//!    (同点は挿入順で先のエントリ = 決定性)。
//! 4. 復元した KV 行はエントリのスナップショットとビット一致し、
//!    行数は要求した n に一致する (n = 0 / n > prompt 長 / n > kv_len は拒否)。
//! 5. LRU 退避は `touch` 後の最終使用時刻順で、予算ちょうどまで残す。
//! 6. 復元先と形の合わないスナップショット (層数・GDN マスク・行長・
//!    スロット形状・上限超過の n) は panic せず false を返し、
//!    復元先を一切変更しない (P2632 の修正点)。
//! 7. 壊れた `kv_len` (usize 飽和域) は重みが飽和して必ず拒否される
//!    (ラップで予算超過エントリが受理されない)。
//!
//! CPU-only・合成した小さな次元のみ・外部モデル不要。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache};

/// `KvCache::new(1, 2, _)` の K/V (1 層 × kv_dim 2 × f32 × K,V)。
const BPT_1L: usize = 1 * 2 * 2 * std::mem::size_of::<f32>();
const KV_DIM: usize = 2;

/// 決定論的な xorshift64*。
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

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// プロンプトのタグ (prompt[0] / 100) から決まる決定的な KV 行を作る。
/// 値は小さい整数とその半分だけなので f32 で厳密。
fn fill_cache(cache: &mut KvCache, tag: u32, len: usize) {
    let (k, v) = cache.kv_bufs(0, len);
    for i in 0..len {
        k[i * KV_DIM] = tag as f32 + 0.5;
        k[i * KV_DIM + 1] = i as f32;
        v[i * KV_DIM] = -(i as f32);
        v[i * KV_DIM + 1] = tag as f32;
    }
    cache.advance(len);
}

/// 行 i の期待値 (K, V)。`fill_cache` と同じ式。
fn expected_row(tag: u32, i: usize) -> ([f32; KV_DIM], [f32; KV_DIM]) {
    ([tag as f32 + 0.5, i as f32], [-(i as f32), tag as f32])
}

/// プロンプトの先頭トークンからタグを復元する (token = tag * 100 + i)。
fn tag_of(prompt: &[u32]) -> u32 {
    prompt[0] / 100
}

fn make_prompt(tag: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| tag * 100 + i as u32).collect()
}

/// エントリ 1 つの重み (prefix_cache の `weight_of_parts` と同じ式)。
fn weight_of(kv_len: usize, gdn: &Option<GdnStateSnapshot>, bpt: usize) -> usize {
    let gdn_bytes: usize = match gdn {
        None => 0,
        Some(states) => states
            .iter()
            .flatten()
            .map(|(c, s)| (c.len() + s.len()) * std::mem::size_of::<f32>())
            .sum(),
    };
    kv_len + (gdn_bytes + bpt - 1) / bpt
}

/// 総当たりの LCP 最大エントリ (同点は走査順で先)。
fn brute_best_match(pc: &PrefixCache, query: &[u32]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, e) in pc.entries().iter().enumerate() {
        let lcp = e
            .prompt
            .iter()
            .zip(query.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 {
            continue;
        }
        if best.map_or(true, |(_, bl)| lcp > bl) {
            best = Some((i, lcp));
        }
    }
    best
}

/// 総当たりの「query がエントリ prompt 全長を接頭辞として含む」最長エントリ。
fn brute_best_full_match(pc: &PrefixCache, query: &[u32]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, e) in pc.entries().iter().enumerate() {
        if e.prompt.is_empty() || e.prompt.len() > query.len() {
            continue;
        }
        if query[..e.prompt.len()] != e.prompt[..] {
            continue;
        }
        if best.map_or(true, |(_, bl)| e.prompt.len() > bl) {
            best = Some((i, e.prompt.len()));
        }
    }
    best
}

/// どの操作の直後でも成り立つべき不変条件。
fn check_invariants(pc: &PrefixCache, bpt: usize, ctx: &str) {
    assert!(
        pc.total_weight() <= pc.max_tokens(),
        "{ctx}: total_weight {} > max_tokens {}",
        pc.total_weight(),
        pc.max_tokens()
    );
    assert_eq!(
        pc.len(),
        pc.entries().len(),
        "{ctx}: len と entries が不一致"
    );

    let mut sum = 0usize;
    for (i, e) in pc.entries().iter().enumerate() {
        assert!(!e.prompt.is_empty(), "{ctx}: 空 prompt のエントリ {i}");
        assert!(e.kv_len >= 1, "{ctx}: kv_len 0 のエントリ {i}");
        let w = weight_of(e.kv_len, &e.gdn, bpt);
        assert_eq!(w, {
            let mut got = e.kv_len;
            if let Some(states) = &e.gdn {
                let bytes: usize = states
                    .iter()
                    .flatten()
                    .map(|(c, s)| (c.len() + s.len()) * std::mem::size_of::<f32>())
                    .sum();
                got += (bytes + bpt - 1) / bpt;
            }
            got
        });
        sum += w;

        // メモリ計上: KV 層の実バイト数 = kv_len * bpt (GDN 層は KV を持たない)。
        let gdn = e.gdn.clone().unwrap_or_default();
        assert_eq!(e.k.len(), 1, "{ctx}: 層数");
        assert_eq!(e.v.len(), 1, "{ctx}: 層数");
        let gdn_layer = gdn.first().map(|s| s.is_some()).unwrap_or(false);
        if gdn_layer {
            assert!(e.k[0].is_empty() && e.v[0].is_empty(), "{ctx}: GDN 層に KV");
        } else {
            assert_eq!(e.k[0].len(), e.kv_len * KV_DIM, "{ctx}: K 行長");
            assert_eq!(e.v[0].len(), e.kv_len * KV_DIM, "{ctx}: V 行長");
        }
    }
    assert_eq!(sum, pc.total_weight(), "{ctx}: 重み合計の再計算不一致");

    // 同一 prompt の重複エントリは持たない。
    for a in 0..pc.entries().len() {
        for b in (a + 1)..pc.entries().len() {
            assert_ne!(
                pc.entries()[a].prompt,
                pc.entries()[b].prompt,
                "{ctx}: 重複 prompt ({a}, {b})"
            );
        }
    }
}

/// 1,000 回の混在操作。全操作種が発火したことを数えて確認する。
#[test]
fn churn_1000_interleaved_keeps_budget_and_exact_prefixes() {
    let bpt = KvCache::new(1, 2, 64).bytes_per_token();
    assert_eq!(bpt, BPT_1L, "前提: bytes_per_token");

    let mut pc = PrefixCache::new(48, bpt);
    let mut rng = Rng::new(0x2632_0001);
    // insert / lookup / resize / touch / restore の発火回数
    let mut fired = [0usize; 5];
    let mut evictions_seen = 0usize;

    for step in 0..1000usize {
        let before = pc.len();
        let before_w = pc.total_weight();
        let op = rng.below(100);
        let ctx = format!("step {step} (op {op})");
        match op {
            // --- insert ---
            0..=39 => {
                let tag = rng.below(24) as u32;
                let plen = 1 + rng.below(10) as usize;
                let kv_len = plen + rng.below(4) as usize;
                let prompt = make_prompt(tag, plen);
                let mut c = KvCache::new(1, 2, 64);
                fill_cache(&mut c, tag, kv_len);
                let (k, v) = c.snapshot(kv_len);
                pc.insert_snapshot(prompt, k, v, kv_len, None);
                fired[0] += 1;
            }
            // --- lookup: 総当たりと一致すること ---
            40..=64 => {
                let tag = rng.below(30) as u32;
                let qlen = 1 + rng.below(12) as usize;
                let q = make_prompt(tag, qlen);
                assert_eq!(
                    pc.best_match(&q),
                    brute_best_match(&pc, &q),
                    "{ctx}: best_match が総当たりと不一致"
                );
                assert_eq!(
                    pc.best_full_match(&q),
                    brute_best_full_match(&pc, &q),
                    "{ctx}: best_full_match が総当たりと不一致"
                );
                fired[1] += 1;
            }
            // --- resize (evict) ---
            65..=79 => {
                let budget = rng.below(70) as usize;
                pc.set_max_tokens(budget);
                assert!(pc.total_weight() <= budget, "{ctx}: resize 後に予算超過");
                fired[2] += 1;
            }
            // --- touch (空ストアでは範囲外 index を渡す) ---
            80..=89 => {
                let idx = if pc.is_empty() {
                    0
                } else {
                    rng.below(pc.len() as u64) as usize
                };
                pc.touch(idx);
                fired[3] += 1;
            }
            // --- restore: 行のビット一致と行数 ---
            _ => {
                let tag = rng.below(30) as u32;
                let qlen = 1 + rng.below(12) as usize;
                let q = make_prompt(tag, qlen);
                if let Some((idx, lcp)) = pc.best_match(&q) {
                    let n = 1 + rng.below(lcp as u64) as usize;
                    let mut dst = KvCache::new(1, 2, 64);
                    assert!(
                        pc.restore_into(idx, n, &mut dst),
                        "{ctx}: 正常なエントリの復元が拒否された"
                    );
                    assert_eq!(dst.len(), n, "{ctx}: 復元行数");
                    let e = &pc.entries()[idx];
                    let (dk, dv) = dst.kv_bufs_ref(0);
                    assert_eq!(&dk[..n * KV_DIM], &e.k[0][..n * KV_DIM], "{ctx}: K 行");
                    assert_eq!(&dv[..n * KV_DIM], &e.v[0][..n * KV_DIM], "{ctx}: V 行");
                    // 独立した期待値 (fill_cache の式) とも一致
                    let tag = tag_of(&e.prompt);
                    for i in 0..n {
                        let (want_k, want_v) = expected_row(tag, i);
                        assert_eq!(
                            &dk[i * KV_DIM..(i + 1) * KV_DIM],
                            &want_k,
                            "{ctx}: K 行 {i}"
                        );
                        assert_eq!(
                            &dv[i * KV_DIM..(i + 1) * KV_DIM],
                            &want_v,
                            "{ctx}: V 行 {i}"
                        );
                    }
                    // 範囲外の n は拒否
                    assert!(!pc.restore_into(idx, 0, &mut dst), "{ctx}: n = 0");
                    assert!(
                        !pc.restore_into(idx, e.prompt.len() + 1, &mut dst),
                        "{ctx}: n > prompt 長"
                    );
                    assert!(
                        !pc.restore_into(idx, e.kv_len + 1, &mut dst),
                        "{ctx}: n > kv_len"
                    );
                } else {
                    // 共通接頭辞なし → best_match は None。存在しない index は拒否。
                    let mut dst = KvCache::new(1, 2, 64);
                    assert!(
                        !pc.restore_into(pc.len(), 1, &mut dst),
                        "{ctx}: 存在しない index の復元が通った"
                    );
                    assert_eq!(dst.len(), 0);
                }
                fired[4] += 1;
            }
        }
        if pc.len() < before || pc.total_weight() < before_w {
            evictions_seen += 1;
        }
        check_invariants(&pc, bpt, &ctx);
    }

    assert!(
        fired.iter().all(|&c| c > 0),
        "1000 回の中で発火しなかった操作種がある: {fired:?}"
    );
    assert!(evictions_seen > 0, "退避が一度も起きていない");
    assert!(pc.total_weight() <= pc.max_tokens());
}

/// LRU: touch したエントリが残り、最も古いものが捨てられる。
#[test]
fn lru_eviction_follows_last_use_not_insertion_order() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(30, bpt);
    let tags = [1u32, 2, 3, 4];
    for &t in &tags {
        let mut c = KvCache::new(1, 2, 64);
        fill_cache(&mut c, t, 5);
        let (k, v) = c.snapshot(5);
        pc.insert_snapshot(make_prompt(t, 5), k, v, 5, None);
    }
    assert_eq!(pc.total_weight(), 20);
    // 挿入順の最終使用時刻: A < B < C < D。B と D を最近使った状態にする。
    pc.touch(1);
    pc.touch(3);
    pc.set_max_tokens(12); // 2 本 (10) まで → 古い A, C が落ちる
    assert_eq!(pc.len(), 2);
    assert_eq!(pc.total_weight(), 10);
    assert!(pc.contains_prompt(&make_prompt(2, 5)), "B が残っていない");
    assert!(pc.contains_prompt(&make_prompt(4, 5)), "D が残っていない");
    assert!(!pc.contains_prompt(&make_prompt(1, 5)), "A が残っている");
    assert!(!pc.contains_prompt(&make_prompt(3, 5)), "C が残っている");

    // 予算 0 は全捨て (空でも panic しない)。0 予算では新規も入らない。
    pc.set_max_tokens(0);
    assert!(pc.is_empty());
    assert_eq!(pc.total_weight(), 0);
    let mut c = KvCache::new(1, 2, 64);
    fill_cache(&mut c, 9, 5);
    pc.insert_snapshot(make_prompt(9, 5), c.snapshot(5).0, c.snapshot(5).1, 5, None);
    assert!(pc.is_empty(), "予算 0 でエントリが入った");

    // 上限ちょうどは入る / 1 超過は入らない
    pc.set_max_tokens(5);
    pc.insert_snapshot(make_prompt(9, 5), c.snapshot(5).0, c.snapshot(5).1, 5, None);
    assert_eq!(pc.len(), 1);
    pc.set_max_tokens(4);
    assert!(pc.is_empty(), "上限を下回ったのに残っている");
}

/// GDN 状態の重み計上と、prompt 境界でのみ KV + 状態が復元されること。
#[test]
fn gdn_state_weight_and_boundary_restore() {
    // 2 層のうち層 1 が GDN → bytes_per_token は KV 層 1 本ぶん (16B)。
    let mut src = KvCache::new(2, 2, 64);
    src.attach_gdn_slot(1, 3, 5); // 8 f32 = 32B → 2 トークン換算
    assert_eq!(src.bytes_per_token(), BPT_1L);
    fill_cache(&mut src, 3, 4);
    {
        let (conv, ssm) = src.gdn_state_mut(1).expect("GDN スロット");
        conv.copy_from_slice(&[1.0, 2.0, 3.0]);
        ssm.copy_from_slice(&[0.5, -0.5, 1.5, -1.5, 2.5]);
    }
    let (k, v) = src.snapshot(4);
    let gdn = src.gdn_snapshot();
    assert!(gdn[1].is_some() && gdn[0].is_none());

    let bpt = src.bytes_per_token();
    let mut pc = PrefixCache::new(10, bpt);
    pc.insert_snapshot(make_prompt(3, 4), k, v, 4, Some(gdn.clone()));
    assert_eq!(pc.total_weight(), 6, "KV 4 + 状態 2");
    assert_eq!(
        pc.entries()[0].gdn.as_ref().map(|g| g.len()),
        Some(2),
        "層数ぶんの状態"
    );

    // prompt 境界 (n == 4) は KV + 状態がペアで復元される
    let mut dst = KvCache::new(2, 2, 64);
    dst.attach_gdn_slot(1, 3, 5);
    assert!(pc.restore_into(0, 4, &mut dst));
    assert_eq!(dst.len(), 4);
    let (conv, ssm) = dst.gdn_state_mut(1).expect("GDN スロット");
    assert_eq!(conv, [1.0, 2.0, 3.0]);
    assert_eq!(ssm, [0.5, -0.5, 1.5, -1.5, 2.5]);

    // 部分復元 (n < prompt 長) は拒否され、復元先は無変更
    let mut dst2 = KvCache::new(2, 2, 64);
    dst2.attach_gdn_slot(1, 3, 5);
    fill_cache(&mut dst2, 8, 2);
    let (before_k, _) = dst2.kv_bufs_ref(0);
    let before_k = before_k.to_vec();
    assert!(!pc.restore_into(0, 2, &mut dst2));
    assert_eq!(dst2.len(), 2, "拒否時に len が変わった");
    assert_eq!(
        dst2.kv_bufs_ref(0).0,
        &before_k[..],
        "拒否時に KV が変わった"
    );
    let (conv2, ssm2) = dst2.gdn_state_mut(1).expect("GDN スロット");
    assert!(
        conv2.iter().all(|&x| x == 0.0),
        "拒否時に GDN 状態が変わった"
    );
    assert!(
        ssm2.iter().all(|&x| x == 0.0),
        "拒否時に GDN 状態が変わった"
    );

    // 状態込みで上限を超えるエントリは受理しない (計上が効いている証拠)
    let mut small = PrefixCache::new(5, bpt);
    small.insert_snapshot(
        make_prompt(3, 4),
        src.snapshot(4).0,
        src.snapshot(4).1,
        4,
        Some(gdn),
    );
    assert!(small.is_empty(), "状態込みの重み 6 > 5 が受理された");
}

/// 形の合わないスナップショットは panic せず false を返し、復元先を変えない。
#[test]
fn malformed_snapshot_is_rejected_without_mutating_destination() {
    let bpt = BPT_1L;

    // 復元先の既知状態 (len 3・決定的な行・GDN 状態はゼロ)
    let mut dst = KvCache::new(1, 2, 64);
    fill_cache(&mut dst, 7, 3);
    let (dst_k, dst_v) = dst.kv_bufs_ref(0);
    let (dst_k, dst_v) = (dst_k.to_vec(), dst_v.to_vec());

    let assert_dst_untouched = |dst: &KvCache| {
        assert_eq!(dst.len(), 3, "拒否時に len が変わった");
        let (k, v) = dst.kv_bufs_ref(0);
        assert_eq!(k, &dst_k[..], "拒否時に K が変わった");
        assert_eq!(v, &dst_v[..], "拒否時に V が変わった");
    };

    let mut pc = PrefixCache::new(100, bpt);

    // (1) 層数違い (2 層のスナップショットを 1 層の復元先へ)
    pc.insert_snapshot(
        make_prompt(1, 3),
        vec![vec![1.0; 3 * KV_DIM], vec![1.0; 3 * KV_DIM]],
        vec![vec![2.0; 3 * KV_DIM], vec![2.0; 3 * KV_DIM]],
        3,
        None,
    );
    assert!(!pc.restore_into(0, 3, &mut dst));
    assert_dst_untouched(&dst);

    // (2) 行長不足 (n = 3 に 6 要素必要だが 4 要素しかない)
    let mut pc2 = PrefixCache::new(100, bpt);
    pc2.insert_snapshot(
        make_prompt(2, 3),
        vec![vec![1.0; 4]],
        vec![vec![2.0; 6]],
        3,
        None,
    );
    assert!(!pc2.restore_into(0, 3, &mut dst));
    assert_dst_untouched(&dst);

    // (3) 復元先の max_len を超える n
    let mut pc_short = PrefixCache::new(100, bpt);
    pc_short.insert_snapshot(
        make_prompt(4, 3),
        vec![vec![1.0; 3 * KV_DIM]],
        vec![vec![2.0; 3 * KV_DIM]],
        3,
        None,
    );
    let mut short = KvCache::new(1, 2, 2);
    assert!(!pc_short.restore_into(0, 3, &mut short));
    assert_eq!(short.len(), 0, "拒否時に len が変わった");
    // 同じエントリでも上限内の n なら通る (拒否が過剰でないことの対照)
    assert!(pc_short.restore_into(0, 2, &mut short));
    assert_eq!(short.len(), 2);

    // (4) GDN マスク不一致: 状態付きエントリ → スロット無しの復元先
    let mut pc3 = PrefixCache::new(100, bpt);
    pc3.insert_snapshot(
        make_prompt(3, 3),
        vec![vec![1.0; 3 * KV_DIM]],
        vec![vec![2.0; 3 * KV_DIM]],
        3,
        Some(vec![Some((vec![0.0; 3], vec![0.0; 5]))]),
    );
    assert!(!pc3.restore_into(0, 3, &mut dst));
    assert_dst_untouched(&dst);

    // (5) GDN マスク不一致: 状態なしエントリ → スロット有りの復元先
    let mut gdn_dst = KvCache::new(1, 2, 64);
    gdn_dst.attach_gdn_slot(0, 3, 5);
    assert!(!pc2.restore_into(0, 2, &mut gdn_dst));
    assert_eq!(gdn_dst.len(), 0, "拒否時に len が変わった");
    let (conv, ssm) = gdn_dst.gdn_state_mut(0).expect("GDN スロット");
    assert!(conv.iter().all(|&x| x == 0.0) && ssm.iter().all(|&x| x == 0.0));

    // (6) スロット形状違い (conv/ssm 長が違う)
    let mut gdn_dst2 = KvCache::new(1, 2, 64);
    gdn_dst2.attach_gdn_slot(0, 2, 5);
    assert!(!pc3.restore_into(0, 3, &mut gdn_dst2));
    assert_eq!(gdn_dst2.len(), 0, "拒否時に len が変わった");
    let (conv, ssm) = gdn_dst2.gdn_state_mut(0).expect("GDN スロット");
    assert!(conv.iter().all(|&x| x == 0.0) && ssm.iter().all(|&x| x == 0.0));

    // 正常な形なら同じ経路で復元できる (拒否が過剰でないことの対照)
    let mut ok_dst = KvCache::new(1, 2, 64);
    assert!(
        pc2.restore_into(0, 2, &mut ok_dst),
        "正常な部分復元が拒否された"
    );
    assert_eq!(ok_dst.len(), 2);
}

/// 重みの飽和: 壊れた kv_len でラップして予算内に見えることがない。
#[test]
fn weight_saturates_instead_of_wrapping() {
    let mut pc = PrefixCache::new(1000, BPT_1L);
    // 素の加算なら (usize::MAX - 5) + 6 = 0 にラップして重み 0 に見える。
    // GDN 状態 6 トークン換算 (24 f32 = 96B / 16B) を足して再現する。
    let gdn: GdnStateSnapshot = vec![Some((vec![0.0; 12], vec![0.0; 12]))];
    pc.insert_snapshot(
        make_prompt(1, 1),
        vec![vec![0.0; 2]],
        vec![vec![0.0; 2]],
        usize::MAX - 5,
        Some(gdn),
    );
    assert!(
        pc.is_empty(),
        "usize 飽和域の kv_len がラップして受理された"
    );
    assert_eq!(pc.total_weight(), 0);
    assert_eq!(pc.max_tokens(), 1000);

    // 飽和域でなくても、単体で上限を超える重みは拒否される (対照)
    let mut pc2 = PrefixCache::new(1000, BPT_1L);
    pc2.insert_snapshot(
        make_prompt(2, 1),
        vec![vec![0.0; 2]],
        vec![vec![0.0; 2]],
        1001,
        None,
    );
    assert!(pc2.is_empty());
    // ちょうど上限は入る
    pc2.insert_snapshot(
        make_prompt(2, 1),
        vec![vec![0.0; 2]],
        vec![vec![0.0; 2]],
        1000,
        None,
    );
    assert_eq!(pc2.len(), 1);
    assert_eq!(pc2.total_weight(), 1000);
}
