//! task 4214: `denno_engine::prefix_cache` のマルチターン境界・退避順序・
//! 並行読み書き不変条件を、公開 API (`PrefixCache` / `KvCache`) だけで固定する。
//!
//! CPU-only・合成した小さな次元のみ・外部モデル不要。
//!
//! 1. マルチターンの共有接頭辞チェーン (turn1 -> turn2 -> turn3 の分岐) で
//!    最長接頭辞 (LCP) が厳密に一致すること・分岐間で KV 状態が混ざらないこと・
//!    ヒット/ミス集計が期待どおりであること。
//! 2. 容量境界 (予算 0 / 1 / 2) の退避、`touch` による「使用中」保護、
//!    insert/clear の反復サイクルでエントリ数・重みのリークが無いこと。
//! 3. 4 スレッド × 100 操作の並行 lookup / insert / invalidate(clear) で
//!    デッドロック・panic が無く、静止後の内部カウンタが整合すること。
//!
//! `clear`/`invalidate` は本 API では「予算を 0 に下げて全捨て」で表現する
//! (`set_max_tokens(0)` は全エントリを LRU 退避する)。

use denno_engine::kv_cache::KvCache;
use denno_engine::prefix_cache::PrefixCache;

/// `KvCache::new(1, 2, _)` の K/V (1 層 × kv_dim 2 × f32 × K,V)。
const KV_DIM: usize = 2;
const BPT: usize = 1 * KV_DIM * 2 * std::mem::size_of::<f32>();

/// トークン列から決定的な KV 行を書き込む (値は小さい整数 + 1/4 刻みで f32 厳密)。
fn fill_tokens(cache: &mut KvCache, tokens: &[u32]) {
    for &t in tokens {
        let base = cache.len() * KV_DIM;
        let (k, v) = cache.kv_bufs(0, 1);
        k[base] = t as f32;
        k[base + 1] = t as f32 + 0.25;
        v[base] = -(t as f32);
        v[base + 1] = -(t as f32) - 0.5;
        cache.advance(1);
    }
}

/// 行 i の期待値 (K, V)。`fill_tokens` と同じ式。
fn expected_row(t: u32) -> ([f32; KV_DIM], [f32; KV_DIM]) {
    (
        [t as f32, t as f32 + 0.25],
        [-(t as f32), -(t as f32) - 0.5],
    )
}

/// トークン列の KvCache を作り、その全長スナップショットを返す。
fn snapshot_of(tokens: &[u32]) -> (KvCache, usize) {
    let mut c = KvCache::new(1, KV_DIM, 256);
    fill_tokens(&mut c, tokens);
    let n = c.len();
    (c, n)
}

/// `dst` の先頭 n 行が `tokens[..n]` の期待行とビット一致することを検査する。
fn assert_rows_match(dst: &KvCache, tokens: &[u32], n: usize, ctx: &str) {
    assert_eq!(dst.len(), n, "{ctx}: 復元行数");
    let (k, v) = dst.kv_bufs_ref(0);
    for i in 0..n {
        let (want_k, want_v) = expected_row(tokens[i]);
        assert_eq!(&k[i * KV_DIM..(i + 1) * KV_DIM], &want_k, "{ctx}: K 行 {i}");
        assert_eq!(&v[i * KV_DIM..(i + 1) * KV_DIM], &want_v, "{ctx}: V 行 {i}");
    }
}

/// 1 エントリを (prompt, kv_len=prompt.len()) で挿入する。
fn insert_prompt(pc: &mut PrefixCache, tokens: &[u32]) {
    let (c, n) = snapshot_of(tokens);
    pc.insert(tokens.to_vec(), &c, n);
}

// ===========================================================================
// 1. マルチターンの共有接頭辞チェーンと分岐
// ===========================================================================

#[test]
fn multiturn_branch_chain_lcp_and_cross_branch_isolation() {
    // 共通 base 4 トークン。turn1..turn3 はこれを丸ごと含む。
    let base: Vec<u32> = vec![100, 101, 102, 103];
    let turn1: Vec<u32> = [&base[..], &[200, 201]].concat(); // len 6
    let turn2: Vec<u32> = [&turn1[..], &[210, 211]].concat(); // len 8
    let turn3a: Vec<u32> = [&turn2[..], &[220]].concat(); // len 9
    let turn3b: Vec<u32> = [&turn2[..], &[230]].concat(); // len 9 (turn3 で分岐)

    let mut pc = PrefixCache::new(1000, BPT);
    insert_prompt(&mut pc, &turn1);
    insert_prompt(&mut pc, &turn2);
    insert_prompt(&mut pc, &turn3a);
    insert_prompt(&mut pc, &turn3b);

    assert_eq!(pc.len(), 4);
    assert_eq!(pc.total_weight(), 6 + 8 + 9 + 9);

    // --- 最長接頭辞の厳密一致 ---
    assert_eq!(pc.best_match(&turn3a), Some((2, 9)), "turn3a 完全一致");
    assert_eq!(pc.best_match(&turn3b), Some((3, 9)), "turn3b 完全一致");
    // base + turn1 分岐の別トークン: LCP 6 = turn1 が最長 (同点は挿入順先頭)
    let q_branch1: Vec<u32> = [&base[..], &[200, 201, 999]].concat();
    assert_eq!(pc.best_match(&q_branch1), Some((0, 6)));
    // base 直後で分岐: LCP 4 (全エントリ同点 → 挿入順先頭)
    let q_base: Vec<u32> = [&base[..], &[999]].concat();
    assert_eq!(pc.best_match(&q_base), Some((0, 4)));
    // 共通接頭辞ゼロはミス
    assert_eq!(pc.best_match(&[1, 2]), None);

    // --- 完全一致 (再帰モデル向け) は最長のものだけ ---
    assert_eq!(pc.best_full_match(&turn3b), Some((3, 9)));
    let q_turn3a_ext: Vec<u32> = [&turn3a[..], &[7]].concat();
    assert_eq!(pc.best_full_match(&q_turn3a_ext), Some((2, 9)));
    let q_not_full: Vec<u32> = [&base[..], &[200, 999]].concat();
    assert_eq!(pc.best_full_match(&q_not_full), None);
    assert_eq!(
        pc.best_full_match(&base),
        None,
        "base はどのエントリの全長でもない"
    );

    // --- ヒット/ミス集計 ---
    let queries: [(&[u32], Option<(usize, usize)>); 7] = [
        (&turn1, Some((0, 6))),
        (&turn2, Some((1, 8))),
        (&turn3a, Some((2, 9))),
        (&turn3b, Some((3, 9))),
        (&q_branch1, Some((0, 6))),
        (&q_base, Some((0, 4))),
        (&[1, 2], None),
    ];
    let mut hits = 0usize;
    let mut misses = 0usize;
    for (q, want) in queries {
        match pc.best_match(q) {
            Some(hit) => {
                hits += 1;
                assert_eq!(Some(hit), want, "ヒット内容が期待と不一致: {q:?}");
            }
            None => {
                misses += 1;
                assert_eq!(want, None, "ミスのはずがヒット: {q:?}");
            }
        }
    }
    assert_eq!((hits, misses), (6, 1), "ヒット/ミス集計");

    // --- 分岐間で KV 行が混ざらないこと ---
    // 同じ復元先へ turn2 -> turn3a -> turn3b -> turn1 の順に復元し、
    // 毎回その枝の期待行とビット一致すること (前の枝の残骸が読まれない)。
    let mut dst = KvCache::new(1, KV_DIM, 64);

    assert!(pc.restore_into(1, turn2.len(), &mut dst));
    assert_rows_match(&dst, &turn2, turn2.len(), "turn2 復元");

    assert!(pc.restore_into(2, turn3a.len(), &mut dst));
    assert_rows_match(&dst, &turn3a, turn3a.len(), "turn3a 復元");

    assert!(pc.restore_into(3, turn3b.len(), &mut dst));
    assert_rows_match(&dst, &turn3b, turn3b.len(), "turn3b 復元");

    // 分岐点 (最終行) だけが異なり、共有接頭辞は同一であること。
    assert_eq!(turn3a[..8], turn3b[..8], "前提: 共有接頭辞");
    assert_ne!(turn3a[8], turn3b[8], "前提: 分岐点");
    let (k_after, _) = dst.kv_bufs_ref(0);
    assert_eq!(
        &k_after[8 * KV_DIM..9 * KV_DIM],
        &expected_row(230).0,
        "turn3b 復元後に turn3a の分岐トークンが残った (枝汚染)"
    );

    // 短い枝への巻き戻し復元でも行数と内容がその枝に一致する。
    assert!(pc.restore_into(0, turn1.len(), &mut dst));
    assert_rows_match(&dst, &turn1, turn1.len(), "turn1 復元");
}

// ===========================================================================
// 2. 容量・退避の境界と反復サイクル
// ===========================================================================

#[test]
fn tiny_budget_zero_one_two_boundaries() {
    // --- 予算 0: 何も入らない・全捨てで空 ---
    let mut pc0 = PrefixCache::new(0, BPT);
    insert_prompt(&mut pc0, &[10]);
    assert!(pc0.is_empty(), "予算 0 でエントリが入った");
    assert_eq!(pc0.total_weight(), 0);
    // set_max_tokens(0) は clear として機能する
    pc0.set_max_tokens(0);
    assert!(pc0.is_empty());

    // --- 予算 1: kv_len 1 は入り、2 は入らない ---
    let mut pc1 = PrefixCache::new(1, BPT);
    insert_prompt(&mut pc1, &[11]);
    assert_eq!(pc1.len(), 1);
    assert_eq!(pc1.total_weight(), 1);
    insert_prompt(&mut pc1, &[12, 13]); // 重み 2 > 1 → 拒否
    assert_eq!(pc1.len(), 1, "単体で予算超過のエントリが入った");
    assert_eq!(pc1.total_weight(), 1);
    // 上限ちょうどは入る (置き換えも含む)
    insert_prompt(&mut pc1, &[14]);
    assert_eq!(pc1.len(), 1);

    // --- 予算 2: 2 本入り、3 本目で LRU 退避 ---
    let mut pc2 = PrefixCache::new(2, BPT);
    insert_prompt(&mut pc2, &[20]);
    insert_prompt(&mut pc2, &[21]);
    assert_eq!((pc2.len(), pc2.total_weight()), (2, 2));
    insert_prompt(&mut pc2, &[22]); // 3 本目 → 最も古い [20] が落ちる
    assert_eq!((pc2.len(), pc2.total_weight()), (2, 2));
    assert!(!pc2.contains_prompt(&[20]), "最古が残った");
    assert!(pc2.contains_prompt(&[21]) && pc2.contains_prompt(&[22]));

    // --- touch による「使用中」保護 ---
    // 予算 3 に 3 本。A を touch して最近使用にし、D を足すと B (最古) が落ちる。
    let mut pc3 = PrefixCache::new(3, BPT);
    insert_prompt(&mut pc3, &[30]); // A
    insert_prompt(&mut pc3, &[31]); // B
    insert_prompt(&mut pc3, &[32]); // C
    pc3.touch(0); // A を最近使用に
    insert_prompt(&mut pc3, &[33]); // D → 最古 B が落ちる
    assert_eq!((pc3.len(), pc3.total_weight()), (3, 3));
    assert!(pc3.contains_prompt(&[30]), "使用中の A が落ちた");
    assert!(!pc3.contains_prompt(&[31]), "最古の B が残った");
    assert!(pc3.contains_prompt(&[32]) && pc3.contains_prompt(&[33]));
}

#[test]
fn repeated_insert_and_clear_cycles_leak_nothing() {
    let mut pc = PrefixCache::new(10, BPT);
    for i in 0..100u32 {
        // 数本入れてから全捨て (flush) を繰り返す。
        insert_prompt(&mut pc, &[i, i + 1]);
        insert_prompt(&mut pc, &[i + 2]);
        assert!(pc.len() >= 1);
        pc.set_max_tokens(0);
        assert!(pc.is_empty(), "cycle {i}: clear 後もエントリが残る");
        assert_eq!(pc.total_weight(), 0, "cycle {i}: clear 後に重みが残る");
        assert!(pc.entries().is_empty(), "cycle {i}: entries が空でない");
        pc.set_max_tokens(10);
    }
    // 反復後も正常に 1 本入り、カウンタが整合する。
    insert_prompt(&mut pc, &[7, 8, 9]);
    assert_eq!(pc.len(), 1);
    assert_eq!(pc.entries().len(), 1);
    assert_eq!(pc.total_weight(), 3);
    assert!(pc.total_weight() <= pc.max_tokens());

    // 同一 prompt の反復挿入は置き換えで、エントリ数が増えない (リーク無し)。
    for _ in 0..50 {
        insert_prompt(&mut pc, &[7, 8, 9]);
    }
    assert_eq!(pc.len(), 1, "同一 prompt の反復挿入でエントリが増えた");
    assert_eq!(pc.total_weight(), 3);

    // bytes_per_token = 0 でも 0 除算で panic しない (内部で 1 にクランプ)。
    let mut pc0 = PrefixCache::new(4, 0);
    insert_prompt(&mut pc0, &[1, 2]);
    assert_eq!(pc0.len(), 1);
    assert_eq!(pc0.total_weight(), 2);
}

// ===========================================================================
// 3. 並行 lookup / insert / invalidate
// ===========================================================================

#[test]
fn concurrent_lookup_insert_invalidate_is_safe_and_consistent() {
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    let pc = Arc::new(Mutex::new(PrefixCache::new(64, BPT)));
    // 挿入用のスナップショットはスレッド間で共有 (読み取り専用)。
    let (cache, n) = snapshot_of(&[1, 2, 3, 4]);
    let cache = Arc::new(cache);

    const THREADS: usize = 4;
    const OPS: usize = 100;

    let (tx, rx) = mpsc::channel::<()>();
    let mut handles = Vec::with_capacity(THREADS);
    for t in 0..THREADS {
        let pc = Arc::clone(&pc);
        let cache = Arc::clone(&cache);
        let tx = tx.clone();
        handles.push(std::thread::spawn(move || {
            // スレッドごとに異なる prompt を使い、退避も起こす。
            let prompt: Vec<u32> = vec![(t as u32) + 1, 2, 3, 4];
            let query: Vec<u32> = vec![(t as u32) + 1, 2, 3, 4, 9];
            for i in 0..OPS {
                let mut g = pc.lock().expect("mutex poisoned");
                match (t + i) % 4 {
                    0 => {
                        // 読み取り (ヒット/ミスどちらでもよい)
                        let _ = g.best_match(&query);
                        let _ = g.best_full_match(&query);
                    }
                    1 => {
                        // 挿入
                        g.insert(prompt.clone(), &cache, n);
                    }
                    2 => {
                        // invalidate / clear (全捨て)
                        g.set_max_tokens(0);
                    }
                    _ => {
                        // 予算を戻す
                        g.set_max_tokens(64);
                    }
                }
            }
            tx.send(()).ok();
        }));
    }
    drop(tx);

    // デッドロック検知: 全ワーカーの完了通知をタイムアウト付きで待つ。
    for _ in 0..THREADS {
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(()) => {}
            Err(e) => panic!("並行操作が完了しない (デッドロック/panic の疑い): {e:?}"),
        }
    }
    for h in handles {
        h.join().expect("ワーカースレッドが panic した");
    }

    // --- 静止後の内部カウンタ整合 ---
    let mut g = pc.lock().expect("mutex poisoned");
    g.set_max_tokens(0);
    assert!(g.is_empty(), "clear 後もエントリが残る");
    assert_eq!(g.total_weight(), 0);
    g.set_max_tokens(64);
    g.insert(vec![1, 2, 3, 4], &cache, n);
    assert_eq!(g.len(), 1);
    assert_eq!(g.entries().len(), g.len());
    assert_eq!(g.total_weight(), n);
    assert!(g.total_weight() <= g.max_tokens());
    assert_eq!(g.max_tokens(), 64);
    assert_eq!(g.best_match(&[1, 2, 3, 4, 9]), Some((0, 4)));
    // 保存された行がスナップショットと一致する
    let mut dst = KvCache::new(1, KV_DIM, 64);
    assert!(g.restore_into(0, n, &mut dst));
    assert_rows_match(&dst, &[1, 2, 3, 4], n, "並行後の復元");
}
