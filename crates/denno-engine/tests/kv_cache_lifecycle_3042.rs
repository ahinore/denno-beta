//! task 3042: KV キャッシュのライフサイクル監査 (ページ的確保・部分接頭辞の
//! 切り詰め・容量枯渇・複数スロット分離) を**ランダム化した決定的系列**で固定する。
//!
//! 対象は公開 API のみ。CPU-only・外部モデル不要・合成した小さな次元のみ。
//! 乱数は xorshift64* の固定 seed で、失敗時は同じ系列を再現できる。
//!
//! 見る不変条件:
//!
//! 1. **ページ的確保 (需要ベース・倍々成長)**: `len <= cap <= max_len`、
//!    容量は reset / truncate / restore で解放されず単調非減少、全 KV 層の
//!    バッファ長が `cap * kv_dim` に一致する。append した行はビット一致で残る。
//! 2. **部分接頭辞の切り詰め**: truncate は `[0, n)` を保存し `len` だけを縮める
//!    (容量・epoch 不変)。縮めた位置からの再追記は末尾だけを上書きする。
//! 3. **容量枯渇**: 満杯後の append / 確保 / 復元 / snapshot / truncate 超過は
//!    panic し、**キャッシュ状態を一切変えない**。
//! 4. **prefix cache の部分復元**: `restore_into(n)` は先頭 n 行だけを復元し、
//!    エントリのスナップショットとビット一致。範囲外・GDN 境界外は `false` を
//!    返し復元先を変えない。
//! 5. **複数スロット分離**: `KvCache` 間でバッファがエイリアスせず (`kv_id` も
//!    一意)、1 本への書き込み・reset が他へ漏れない。
//! 6. **エンジンのスロット会計**: install / release / 二重解放 / 容量枯渇で
//!    busy 数と予約トークンがモデルと一致し、KV 行はスロット間で混ざらない。

use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::engine::{ChatSession, Engine};
use denno_engine::kv_cache::KvCache;
use denno_engine::kv_slot_audit::audit_no_alias;
use denno_engine::prefix_cache::PrefixCache;
use denno_engine::testutil::{dummy_engine, kv_sensitive_engine};
use denno_engine::{ChatMessage, GenParams};

// ===========================================================================
// 決定的な擬似乱数 (xorshift64*)
// ===========================================================================

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// `0..n` (n > 0)。
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn usize_below(&mut self, n: usize) -> usize {
        (self.below(n as u64)) as usize
    }
}

// ===========================================================================
// KvCache ヘルパ
// ===========================================================================

/// 行・列から決まる厳密に表現可能な f32 (コピーでビットが変わらない)。
fn value(row: usize, i: usize, salt: u32) -> f32 {
    let j = ((row as u32) << 8) ^ (i as u32) ^ salt;
    (j % 4096) as f32 * 0.25 - 512.0
}

fn kv_layer_indices(c: &KvCache) -> Vec<usize> {
    (0..c.n_layers())
        .filter(|l| !c.has_gdn_slot(*l))
        .collect()
}

/// KV 層だけに n 行書き、`advance(n)` する。`salts[row]` を更新する。
fn append_rows(c: &mut KvCache, n: usize, salt: u32, salts: &mut Vec<u32>) {
    let start = c.len();
    let dim = c.kv_dim();
    for layer in kv_layer_indices(c) {
        let (kb, vb) = c.kv_bufs(layer, n);
        for r in 0..n {
            let row = start + r;
            for i in 0..dim {
                kb[row * dim + i] = value(row, i, salt);
                vb[row * dim + i] = value(row, i, salt ^ 0x00ff);
            }
        }
    }
    c.advance(n);
    if salts.len() < start + n {
        salts.resize(start + n, 0);
    }
    for r in start..start + n {
        salts[r] = salt;
    }
}

fn row_bits(c: &KvCache, layer: usize, row: usize) -> (Vec<u32>, Vec<u32>) {
    let dim = c.kv_dim();
    let (k, v) = c.kv_bufs_ref(layer);
    let s = row * dim;
    (
        k[s..s + dim].iter().map(|x| x.to_bits()).collect(),
        v[s..s + dim].iter().map(|x| x.to_bits()).collect(),
    )
}

fn expected_row(row: usize, dim: usize, salt: u32) -> (Vec<u32>, Vec<u32>) {
    (
        (0..dim)
            .map(|i| value(row, i, salt).to_bits())
            .collect(),
        (0..dim)
            .map(|i| value(row, i, salt ^ 0x00ff).to_bits())
            .collect(),
    )
}

/// `[0, up_to)` 行が、最後に書いた salt の期待ビット列と一致すること。
fn assert_rows_match(c: &KvCache, up_to: usize, salts: &[u32]) {
    let dim = c.kv_dim();
    for layer in kv_layer_indices(c) {
        for row in 0..up_to {
            assert_eq!(
                row_bits(c, layer, row),
                expected_row(row, dim, salts[row]),
                "layer {layer} row {row} (salt {:#x}) が期待値と違う",
                salts[row]
            );
        }
    }
}

type RowBits = (Vec<u32>, Vec<u32>);

/// len / cap / epoch / 全確保行ビット / GDN 状態ビット。
#[derive(Debug, PartialEq, Eq)]
struct FullState {
    len: usize,
    cap: usize,
    epoch: u64,
    rows: Vec<Vec<RowBits>>,
    gdn: Vec<Option<(Vec<u32>, Vec<u32>)>>,
}

fn full_state(c: &KvCache) -> FullState {
    let cap = c.capacity();
    let rows = (0..c.n_layers())
        .map(|layer| {
            if c.has_gdn_slot(layer) {
                Vec::new()
            } else {
                (0..cap).map(|row| row_bits(c, layer, row)).collect()
            }
        })
        .collect();
    let gdn = (0..c.n_layers())
        .map(|layer| {
            c.gdn_state_ref(layer).map(|(cv, s)| {
                (
                    cv.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
                    s.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
                )
            })
        })
        .collect();
    FullState {
        len: c.len(),
        cap,
        epoch: c.epoch(),
        rows,
        gdn,
    }
}

/// 追記・復元後の容量 (実際の成長則 `min(max_len, max(need, cap*2))`)。
fn grown_cap(max_len: usize, need: usize, cap: usize) -> usize {
    if need <= cap {
        cap
    } else {
        max_len.min(need.max(cap.saturating_mul(2)))
    }
}

/// 確保則の不変条件 (全 KV 層のバッファ長 == cap*dim)。
fn assert_allocation_invariants(c: &KvCache, max_len: usize) {
    let cap = c.capacity();
    assert!(c.len() <= cap, "len {} > cap {cap}", c.len());
    assert!(cap <= max_len, "cap {cap} > max_len {max_len}");
    let dim = c.kv_dim();
    for layer in 0..c.n_layers() {
        let (k, v) = c.kv_bufs_ref(layer);
        if c.has_gdn_slot(layer) {
            assert!(k.is_empty() && v.is_empty(), "GDN 層 {layer} に KV が確保された");
        } else {
            assert_eq!(k.len(), cap * dim, "layer {layer} K 長");
            assert_eq!(v.len(), cap * dim, "layer {layer} V 長");
        }
    }
}

// ===========================================================================
// 1. ランダムな allocate / truncate / reset / restore 系列
// ===========================================================================

#[test]
fn randomized_kvcache_lifecycle_keeps_allocation_and_prefix_invariants() {
    let configs = [(2usize, 3usize, 17usize), (1, 1, 1), (3, 2, 10), (4, 1, 23)];
    for (ci, &(layers, dim, max_len)) in configs.iter().enumerate() {
        let mut rng = Rng::new(0x3042_0001_0000_0000 ^ ci as u64);
        let mut c = KvCache::new(layers, dim, max_len);
        let mut salts = vec![0u32; max_len];
        let mut epoch = 0u64;
        let mut prev_cap = 0usize;
        let mut expected_capacity = 0usize;
        let mut append_ops = 0usize;
        let mut truncate_ops = 0usize;
        let mut reset_ops = 0usize;
        let mut restore_ops = 0usize;

        for step in 0..400 {
            match rng.usize_below(10) {
                // 0..=4: append 1..=3 行 (満杯なら truncate に読み替え)
                0..=4 => {
                    let room = max_len - c.len();
                    if room == 0 {
                        let n = rng.usize_below(c.len() + 1);
                        c.truncate(n);
                        truncate_ops += 1;
                    } else {
                        let n = 1 + rng.usize_below(room.min(3));
                        let salt = 0x1000 + step as u32;
                        append_rows(&mut c, n, salt, &mut salts);
                        expected_capacity = grown_cap(max_len, c.len(), expected_capacity);
                        append_ops += 1;
                    }
                }
                // 5..=7: truncate
                5..=7 => {
                    let n = rng.usize_below(c.len() + 1);
                    let cap_before = c.capacity();
                    c.truncate(n);
                    assert_eq!(c.capacity(), cap_before, "truncate が容量を解放した");
                    assert_eq!(c.epoch(), epoch, "truncate が epoch を進めた");
                    truncate_ops += 1;
                }
                // 8: reset
                8 => {
                    c.reset();
                    epoch += 1;
                    reset_ops += 1;
                }
                // 9: snapshot → 同じキャッシュへ restore (部分復元)
                _ => {
                    if c.len() > 0 {
                        let n = 1 + rng.usize_below(c.len());
                        let (sk, sv) = c.snapshot(n);
                        c.restore(&sk, &sv, n);
                        expected_capacity = grown_cap(max_len, n, expected_capacity);
                        epoch += 1;
                        assert_eq!(c.len(), n, "restore 後の len");
                        restore_ops += 1;
                    }
                }
            }

            assert_allocation_invariants(&c, max_len);
            assert_eq!(c.epoch(), epoch, "step {step}: epoch の更新則が違う");
            assert!(
                c.capacity() >= prev_cap,
                "step {step}: 容量が縮んだ ({} -> {})",
                prev_cap,
                c.capacity()
            );
            prev_cap = c.capacity();
            // 先頭 len 行は最後に書いた内容のまま (reset 後は 0 から書き直される)。
            assert_rows_match(&c, c.len(), &salts);
            // 容量は実際の成長則 `min(max_len, max(need, cap*2))` に一致する。
            assert_eq!(
                c.capacity(),
                expected_capacity,
                "step {step}: 成長則から外れた容量"
            );
        }

        // どの分岐も実際に発火したことを数える (緑 = 分岐が走った証拠ではない)。
        assert!(append_ops > 0, "append 分岐が一度も走っていない");
        assert!(truncate_ops > 0, "truncate 分岐が一度も走っていない");
        assert!(reset_ops > 0, "reset 分岐が一度も走っていない");
        assert!(restore_ops > 0, "restore 分岐が一度も走っていない");
    }
}

// ===========================================================================
// 2. 部分接頭辞の切り詰め: 接頭辞保存・末尾上書き・容量/epoch 不変
// ===========================================================================

#[test]
fn randomized_partial_truncation_preserves_prefix_and_overwrites_tail() {
    let max_len = 14;
    let mut rng = Rng::new(0x3042_0002_0000_0000);
    let mut c = KvCache::new(2, 2, max_len);
    let mut salts = vec![0u32; max_len];
    append_rows(&mut c, max_len, 0xa0, &mut salts);
    let cap = c.capacity();
    let epoch = c.epoch();
    assert_eq!(cap, max_len);

    let mut truncations = 0usize;
    for cycle in 0..80 {
        let n = rng.usize_below(c.len() + 1);
        let kept: Vec<u32> = salts[..n].to_vec();
        c.truncate(n);
        truncations += 1;
        assert_eq!(c.len(), n);
        assert_eq!(c.capacity(), cap, "truncate が容量を解放した");
        assert_eq!(c.epoch(), epoch, "truncate が epoch を進めた");
        // 巻き戻しで残る接頭辞は直前の内容のまま。
        assert_rows_match(&c, n, &kept);

        let salt = 0xb0 + cycle as u32;
        while c.len() < max_len {
            append_rows(&mut c, 1, salt, &mut salts);
        }
        assert_eq!(c.len(), max_len);
        assert_eq!(c.capacity(), cap, "再追記で再確保した");
        assert_eq!(c.epoch(), epoch, "append が epoch を進めた");
        // 接頭辞は保存され、末尾は新しい salt で上書きされている。
        assert_rows_match(&c, max_len, &salts);
    }
    assert!(truncations > 0);
}

// ===========================================================================
// 3. 容量枯渇: 全経路が状態を変えずに拒否する
// ===========================================================================

#[test]
fn randomized_capacity_exhaustion_rejects_without_mutation() {
    let max_len = 6;
    let mut rng = Rng::new(0x3042_0003_0000_0000);
    let mut c = KvCache::new(2, 3, max_len);
    let mut salts = vec![0u32; max_len];
    append_rows(&mut c, max_len, 0xc0, &mut salts);
    let mut src = KvCache::new(2, 3, max_len);
    let mut src_salts = vec![0u32; max_len];
    append_rows(&mut src, max_len, 0xc1, &mut src_salts);
    let (sk, sv) = src.snapshot(max_len);

    let mut rejected = [0usize; 7];
    for _ in 0..70 {
        let before = full_state(&c);
        let op = rng.usize_below(rejected.len());
        let r = catch_unwind(AssertUnwindSafe(|| match op {
            0 => {
                let _ = c.kv_bufs(0, 1);
            }
            1 => {
                let _ = c.k_buf(0, 1);
            }
            2 => {
                let _ = c.v_buf(1, 1);
            }
            3 => c.advance(1),
            4 => c.restore(&sk, &sv, max_len + 1),
            5 => {
                let _ = c.snapshot(c.len() + 1);
            }
            _ => c.truncate(c.len() + 1),
        }));
        assert!(r.is_err(), "満杯後の操作 {op} が panic しなかった");
        rejected[op] += 1;
        assert_eq!(
            full_state(&c),
            before,
            "拒否された操作 {op} がキャッシュ状態を変えた"
        );
    }
    // 7 経路すべてが少なくとも一度は試された (系列が空回りしていない)。
    assert!(rejected.iter().all(|&n| n > 0), "未発火の拒否経路: {rejected:?}");

    // 巻き戻してからは再び満杯まで書ける。
    let n = rng.usize_below(max_len + 1);
    c.truncate(n);
    let salt = 0xc2;
    while c.len() < max_len {
        append_rows(&mut c, 1, salt, &mut salts);
    }
    assert_eq!(c.len(), max_len);
    assert_rows_match(&c, max_len, &salts);
}

// ===========================================================================
// 4. prefix cache: ランダムな部分復元がエントリのスナップショットと一致
// ===========================================================================

#[test]
fn randomized_prefix_cache_partial_restore_matches_entry_snapshot() {
    let layers = 2usize;
    let dim = 3usize;
    let max_len = 16usize;
    let mut rng = Rng::new(0x3042_0004_0000_0000);
    let mut pc = PrefixCache::new(1000, layers * dim * 2 * 4);

    // 接頭辞を共有するエントリ群。末尾の id で一意化する。
    let mut shadows: Vec<(Vec<u32>, usize, Vec<Vec<f32>>, Vec<Vec<f32>>)> = Vec::new();
    for i in 0..12u32 {
        let kv_len = 3 + (i as usize % 4);
        let mut src = KvCache::new(layers, dim, max_len);
        let mut salts = vec![0u32; kv_len];
        append_rows(&mut src, kv_len, 0xd0 + i, &mut salts);
        let prompt = vec![1 + i % 3, 2 + i % 2, 100 + i];
        let (k, v) = src.snapshot(kv_len);
        pc.insert_snapshot(prompt.clone(), k.clone(), v.clone(), kv_len, None);
        shadows.push((prompt, kv_len, k, v));
    }
    assert_eq!(pc.len(), shadows.len(), "エントリが脱落した");

    let mut partial = 0usize;
    let mut rejected = 0usize;
    for _ in 0..200 {
        let (prompt, _kv_len, k, v) = &shadows[rng.usize_below(shadows.len())];
        // 完全一致クエリ (末尾に 1 トークン足す) → LCP はエントリ長。
        let mut query = prompt.clone();
        query.push(999);
        let (idx, lcp) = pc.best_match(&query).expect("best_match が None");
        assert!(lcp <= prompt.len());
        let (sprompt, skv_len, sk, sv) = &shadows[idx];
        assert_eq!(sk, k, "復元対象のエントリが想定と違う (prompt {sprompt:?})");
        assert_eq!(sv, v);

        match rng.usize_below(6) {
            // 部分復元 (1..=lcp)
            0..=3 => {
                let n = 1 + rng.usize_below(lcp);
                let mut dst = KvCache::new(layers, dim, max_len);
                let e0 = dst.epoch();
                assert!(
                    pc.restore_into(idx, n, &mut dst),
                    "範囲内の部分復元が拒否された (n={n}, lcp={lcp})"
                );
                partial += 1;
                assert_eq!(dst.len(), n);
                assert!(dst.capacity() >= n);
                assert_eq!(dst.epoch(), e0 + 1, "restore は epoch を 1 回だけ進める");
                let take = n * dim;
                for layer in 0..layers {
                    assert_eq!(
                        dst.kv_bufs_ref(layer).0[..take],
                        sk[layer][..take],
                        "layer {layer} の復元接頭辞が違う (n={n})"
                    );
                    assert_eq!(dst.kv_bufs_ref(layer).1[..take], sv[layer][..take]);
                }
                // 復元後に続きを書ける (len + 1 <= max_len)。
                let extra = max_len - n;
                if extra > 0 {
                    let mut salts = vec![0u32; n + 1];
                    append_rows(&mut dst, 1, 0xe0, &mut salts);
                    assert_eq!(dst.len(), n + 1);
                }
                let _ = skv_len;
            }
            // 範囲外 (n == 0 / n > prompt.len / n > kv_len) は false + 状態不変
            _ => {
                let n = match rng.usize_below(3) {
                    0 => 0,
                    1 => prompt.len() + 1 + rng.usize_below(2),
                    _ => skv_len + 1 + rng.usize_below(2),
                };
                let mut dst = KvCache::new(layers, dim, max_len);
                let before = full_state(&dst);
                assert!(
                    !pc.restore_into(idx, n, &mut dst),
                    "範囲外の復元 n={n} が成功した"
                );
                rejected += 1;
                assert_eq!(full_state(&dst), before, "拒否された復元が状態を変えた");
            }
        }
    }
    assert!(partial > 0, "部分復元の分岐が走っていない");
    assert!(rejected > 0, "拒否の分岐が走っていない");

    // 不正な index も状態不変。
    let mut dst = KvCache::new(layers, dim, max_len);
    let before = full_state(&dst);
    assert!(!pc.restore_into(pc.len(), 1, &mut dst));
    assert_eq!(full_state(&dst), before);
}

// ===========================================================================
// 5. GDN 状態つきエントリの部分復元は全か無か
// ===========================================================================

#[test]
fn randomized_gdn_prefix_restore_is_all_or_nothing() {
    let layers = 3usize;
    let dim = 2usize;
    let max_len = 16usize;
    let mut rng = Rng::new(0x3042_0005_0000_0000);
    let mut pc = PrefixCache::new(1000, 2 * dim * 2 * 4); // KV 層 2 本ぶん

    let prompt = vec![1u32, 2, 3];
    let kv_len = 5usize;
    let mut src = KvCache::new(layers, dim, max_len);
    src.attach_gdn_slot(1, 4, 6);
    let mut salts = vec![0u32; kv_len];
    append_rows(&mut src, kv_len, 0xf0, &mut salts);
    {
        let (cv, ssm) = src.gdn_state_mut(1).unwrap();
        for (i, x) in cv.iter_mut().enumerate() {
            *x = (i as f32 + 1.0) * 0.5;
        }
        for (i, x) in ssm.iter_mut().enumerate() {
            *x = -(i as f32) * 0.25;
        }
    }
    let (sk, sv) = src.snapshot(kv_len);
    let gdn = src.gdn_snapshot();
    pc.insert_snapshot(prompt.clone(), sk.clone(), sv.clone(), kv_len, Some(gdn.clone()));

    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for _ in 0..120 {
        let n = rng.usize_below(kv_len + 3); // 0..=kv_len+2
        let mut dst = KvCache::new(layers, dim, max_len);
        dst.attach_gdn_slot(1, 4, 6);
        let before = full_state(&dst);
        let ok = pc.restore_into(0, n, &mut dst);
        if n == prompt.len() {
            assert!(ok, "prompt 境界の復元が拒否された");
            accepted += 1;
            assert_eq!(dst.len(), n);
            let take = n * dim;
            for layer in [0usize, 2] {
                assert_eq!(dst.kv_bufs_ref(layer).0[..take], sk[layer][..take]);
                assert_eq!(dst.kv_bufs_ref(layer).1[..take], sv[layer][..take]);
            }
            let got = dst.gdn_snapshot();
            let bits = |g: &Vec<Option<(Vec<f32>, Vec<f32>)>>| {
                g.iter()
                    .map(|o| {
                        o.as_ref().map(|(a, b)| {
                            (
                                a.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
                                b.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
                            )
                        })
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&got), bits(&gdn), "GDN 状態が bit 一致で復元されない");
        } else {
            assert!(!ok, "GDN 境界外 n={n} の復元が成功した");
            rejected += 1;
            assert_eq!(
                full_state(&dst),
                before,
                "拒否された GDN 復元 n={n} が状態を変えた"
            );
        }
    }
    assert!(accepted > 0 && rejected > 0, "分岐が空回り: {accepted}/{rejected}");
}

// ===========================================================================
// 6. 複数 KvCache のエイリアス監査 (ランダム書き込みで漏れない)
// ===========================================================================

#[test]
fn randomized_multi_cache_writes_never_alias_or_leak() {
    let layers = 4usize;
    let dim = 2usize;
    let max_len = 12usize;
    let mut rng = Rng::new(0x3042_0006_0000_0000);
    let mut caches: Vec<KvCache> = (0..6).map(|_| KvCache::new(layers, dim, max_len)).collect();
    // 偶数スロットは GDN 層 0,2 を持つ混在マスク。
    for i in (0..caches.len()).step_by(2) {
        caches[i].attach_gdn_slot(0, 3, 5);
        caches[i].attach_gdn_slot(2, 3, 5);
    }
    let mut salts: Vec<Vec<u32>> = vec![vec![0u32; max_len]; caches.len()];

    let ids: HashSet<u64> = caches.iter().map(|c| c.kv_id()).collect();
    assert_eq!(ids.len(), caches.len(), "kv_id が重複している");

    let mut writes = 0usize;
    for step in 0..150 {
        let target = rng.usize_below(caches.len());
        let others_before: Vec<FullState> = caches
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != target)
            .map(|(_, c)| full_state(c))
            .collect();

        match rng.usize_below(5) {
            0..=2 => {
                let room = max_len - caches[target].len();
                if room > 0 {
                    let n = 1 + rng.usize_below(room.min(3));
                    let salt = 0x2000 + step as u32;
                    append_rows(&mut caches[target], n, salt, &mut salts[target]);
                }
            }
            3 => {
                let n = rng.usize_below(caches[target].len() + 1);
                let gdn = (0..layers).any(|l| caches[target].has_gdn_slot(l));
                if gdn && n < caches[target].len() {
                    // task 3262: GDN 状態スロットを持つキャッシュは巻き戻せない
                    // (SSM 状態は位置スライス不可)。API は短い truncate を panic で
                    // 拒否するので、テストは同じ長さへの no-op truncate だけを回す。
                    let len = caches[target].len();
                    caches[target].truncate(len);
                } else {
                    caches[target].truncate(n);
                }
            }
            _ => caches[target].reset(),
        }
        writes += 1;

        // 他スロットは一切変わらない。
        let others_after: Vec<FullState> = caches
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != target)
            .map(|(_, c)| full_state(c))
            .collect();
        assert_eq!(
            others_before, others_after,
            "step {step}: slot {target} への操作が他スロットへ漏れた"
        );

        let refs: Vec<&KvCache> = caches.iter().collect();
        audit_no_alias(&refs).unwrap_or_else(|e| panic!("step {step}: {e}"));
        for (i, c) in caches.iter().enumerate() {
            assert_allocation_invariants(c, max_len);
            assert_rows_match(c, c.len(), &salts[i]);
        }
    }
    assert!(writes > 0);

    // 全バッファ (KV + GDN) が互いに素であることは各ステップの
    // audit_no_alias で確認済み。ここでは GDN スロットを持つキャッシュの
    // 状態バッファがエイリアスしていないことをもう一度だけ固定する。
    let gdn_refs: Vec<&KvCache> = caches.iter().filter(|c| c.has_gdn_slot(0)).collect();
    if gdn_refs.len() >= 2 {
        let a = gdn_refs[0].gdn_state_ref(0).unwrap();
        let b = gdn_refs[1].gdn_state_ref(0).unwrap();
        assert_ne!(
            a.0.as_ptr() as usize,
            b.0.as_ptr() as usize,
            "GDN conv バッファがスロット間で共有されている"
        );
        assert_ne!(
            a.1.as_ptr() as usize,
            b.1.as_ptr() as usize,
            "GDN ssm バッファがスロット間で共有されている"
        );
    }
}

// ===========================================================================
// エンジン (複数スロット) ヘルパ
// ===========================================================================

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        seed: Some(3042),
        ..Default::default()
    }
}

/// 32 スロットぶんの一意なプロンプト (語彙は t0..t15 の 2 語)。
fn unique_prompt(i: usize) -> String {
    format!("t{} t{}", i % 16, (i / 16) % 16)
}

fn reserved_snapshot(e: &Engine) -> Vec<usize> {
    (0..e.slot_count()).map(|i| e.slot_reserved(i)).collect()
}

/// install 前後の予約差分から、割り当てられたスロットを特定する。
fn slot_changed(before: &[usize], after: &[usize]) -> usize {
    let changed: Vec<usize> = (0..before.len()).filter(|&i| before[i] != after[i]).collect();
    assert_eq!(changed.len(), 1, "予約が変化したスロットが 1 つでない: {changed:?}");
    changed[0]
}

fn install(e: &mut Engine, prompt: &str, max_tokens: usize) -> (ChatSession, usize, usize) {
    let mut s = e.begin_chat(None, &msgs(prompt), &greedy(max_tokens)).expect("begin_chat");
    let need = s.input_tokens() + max_tokens;
    let before = reserved_snapshot(e);
    e.install_session(&mut s).expect("install_session");
    let after = reserved_snapshot(e);
    let slot = slot_changed(&before, &after);
    assert_eq!(after[slot], need, "予約トークンが prompt + max_tokens と違う");
    (s, slot, need)
}

fn step_once(e: &mut Engine, s: &mut ChatSession) -> bool {
    e.step_chat(s, &mut |_| {}).expect("step_chat")
}

// ===========================================================================
// 7. エンジン: ランダムな install / release / step で会計が漏れない
// ===========================================================================

#[test]
fn randomized_engine_slot_allocate_free_accounting_is_exact() {
    let mut rng = Rng::new(0x3042_0007_0000_0000);
    let mut e = kv_sensitive_engine("p3042-random-slots", None).unwrap();
    let slots = e.slot_count();
    assert!(slots >= 2, "前提: スロットが 2 個以上");
    let mut live: Vec<(ChatSession, usize, usize, bool)> = Vec::new(); // (sess, slot, need, done)
    let mut next_prompt = 0usize;
    let mut installs = 0usize;
    let mut releases = 0usize;
    let mut double_releases = 0usize;

    for step in 0..250 {
        let want_install = live.len() < slots && (live.is_empty() || rng.usize_below(3) == 0);
        if want_install {
            let (s, slot, need) = install(&mut e, &unique_prompt(next_prompt), 4);
            next_prompt += 1;
            live.push((s, slot, need, false));
            installs += 1;
        } else if !live.is_empty() {
            let idx = rng.usize_below(live.len());
            if !live[idx].3 && rng.usize_below(2) == 0 {
                let done = step_once(&mut e, &mut live[idx].0);
                live[idx].3 = done;
            } else {
                let (mut s, slot, _need, _done) = live.swap_remove(idx);
                e.release_session(&mut s);
                releases += 1;
                // 二重解放は no-op (会計を動かさない)。
                if rng.usize_below(3) == 0 {
                    let busy_before = e.slot_busy_count();
                    let reserved_before = e.slot_reserved_total();
                    e.release_session(&mut s);
                    double_releases += 1;
                    assert_eq!(e.slot_busy_count(), busy_before, "二重解放で busy が動いた");
                    assert_eq!(
                        e.slot_reserved_total(),
                        reserved_before,
                        "二重解放で予約が動いた"
                    );
                }
                assert_eq!(e.slot_reserved(slot), 0, "解放した slot {slot} の予約が残る");
            }
        }

        // 会計の不変条件。
        assert_eq!(e.slot_busy_count(), live.len(), "step {step}: busy 数");
        let expected: usize = live.iter().map(|(_, _, need, _)| *need).sum();
        assert_eq!(e.slot_reserved_total(), expected, "step {step}: 予約合計");
        let live_slots: HashSet<usize> = live.iter().map(|(_, s, _, _)| *s).collect();
        assert_eq!(live_slots.len(), live.len(), "step {step}: スロットの二重使用");
        for slot in 0..slots {
            if !live_slots.contains(&slot) {
                assert_eq!(e.slot_reserved(slot), 0, "step {step}: 空き slot {slot} の予約");
            }
        }
        let refs: Vec<&KvCache> = e.caches.iter().collect();
        audit_no_alias(&refs).unwrap_or_else(|err| panic!("step {step}: {err}"));
        let ids: HashSet<u64> = e.caches.iter().map(|c| c.kv_id()).collect();
        assert_eq!(ids.len(), e.caches.len(), "step {step}: kv_id 重複");
    }

    for (mut s, slot, _need, _done) in live.drain(..) {
        e.release_session(&mut s);
        assert_eq!(e.slot_reserved(slot), 0);
    }
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
    assert!(installs > 0 && releases > 0, "install/release が空回り");
    assert!(double_releases > 0, "二重解放の分岐が走っていない");
}

// ===========================================================================
// 8. エンジン: スロット容量枯渇と解放後の再利用
// ===========================================================================

#[test]
fn engine_slot_capacity_exhaustion_and_reuse_are_exact() {
    let mut e = dummy_engine("p3042-exhaust", None).unwrap();
    let slots = e.slot_count();
    assert!(slots >= 4, "前提: スロットが 4 個以上");

    let mut held: Vec<(ChatSession, usize, usize)> = Vec::new();
    for i in 0..slots {
        let (s, slot, need) = install(&mut e, &unique_prompt(i), 4);
        held.push((s, slot, need));
    }
    assert_eq!(e.slot_busy_count(), slots);
    let reserved_all = e.slot_reserved_total();
    assert!(reserved_all > 0);

    // 1 本も空いていない → 新しい install はエラーで、会計は変わらない。
    let mut extra = e
        .begin_chat(None, &msgs(&unique_prompt(slots)), &greedy(4))
        .expect("begin_chat");
    let err = e.install_session(&mut extra).expect_err("満杯なのに install が成功した");
    assert!(
        err.to_string().contains("no free KV cache slot"),
        "枯渇メッセージが不明: {err}"
    );
    assert_eq!(e.slot_busy_count(), slots, "失敗した install が busy を変えた");
    assert_eq!(
        e.slot_reserved_total(),
        reserved_all,
        "失敗した install が予約を変えた"
    );
    // 失敗セッションの解放も会計を壊さない。
    e.release_session(&mut extra);
    assert_eq!(e.slot_busy_count(), slots);
    assert_eq!(e.slot_reserved_total(), reserved_all);

    // 1 本解放すると、そのスロットだけが再利用される。
    let (mut freed_sess, freed_slot, freed_need) = held.remove(slots / 2);
    e.release_session(&mut freed_sess);
    assert_eq!(e.slot_busy_count(), slots - 1);
    assert_eq!(e.slot_reserved_total(), reserved_all - freed_need);
    assert_eq!(e.slot_reserved(freed_slot), 0);

    let (new_sess, new_slot, new_need) = install(&mut e, &unique_prompt(slots + 1), 4);
    assert_eq!(new_slot, freed_slot, "解放したスロット以外が再利用された");
    assert_eq!(e.slot_busy_count(), slots);
    assert_eq!(e.slot_reserved_total(), reserved_all - freed_need + new_need);
    held.push((new_sess, new_slot, new_need));

    let refs: Vec<&KvCache> = e.caches.iter().collect();
    audit_no_alias(&refs).unwrap();

    for (mut s, slot, _) in held.drain(..) {
        e.release_session(&mut s);
        assert_eq!(e.slot_reserved(slot), 0);
    }
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}

// ===========================================================================
// 9. エンジン: KV 予算・最大長による枯渇も会計を変えない
// ===========================================================================

#[test]
fn engine_kv_budget_and_max_len_rejections_leave_accounting_clean() {
    let mut e = dummy_engine("p3042-budget", None).unwrap();
    let bpt = e.caches[0].bytes_per_token();
    let max_len = e.caches[0].max_len();

    // 1 本だけ通る予算に絞る (環境変数を汚さずに上限経路を踏む)。
    let mut first = e
        .begin_chat(None, &msgs(&unique_prompt(0)), &greedy(4))
        .expect("begin_chat");
    let need = first.input_tokens() + 4;
    e.set_kv_budget_bytes(Some(need * bpt));
    e.install_session(&mut first).expect("1 本目は予算内");
    assert_eq!(e.slot_busy_count(), 1);

    let mut second = e
        .begin_chat(None, &msgs(&unique_prompt(1)), &greedy(4))
        .expect("begin_chat");
    let err = e
        .install_session(&mut second)
        .expect_err("予算超過なのに install が成功した");
    assert!(
        err.to_string().contains("KV 予算超過"),
        "予算超過メッセージが不明: {err}"
    );
    assert_eq!(e.slot_busy_count(), 1, "予算超過で busy が増えた");
    assert_eq!(e.slot_reserved_total(), need, "予算超過で予約が増えた");
    e.release_session(&mut second); // no-op
    assert_eq!(e.slot_busy_count(), 1);

    // 最大長ちょうど: begin_chat が max_tokens をコンテキストに収まる範囲へ
    // クランプするので `prompt + max_tokens == max_len` の境界は受理される。
    e.set_kv_budget_bytes(None);
    let mut at_boundary = e
        .begin_chat(None, &msgs(&unique_prompt(2)), &greedy(max_len + 1))
        .expect("begin_chat");
    let before = reserved_snapshot(&e);
    e.install_session(&mut at_boundary)
        .expect("max_len ちょうどの install が拒否された");
    let after = reserved_snapshot(&e);
    let slot = slot_changed(&before, &after);
    assert_eq!(after[slot], max_len, "クランプ後の予約が max_len でない");
    assert_eq!(e.slot_busy_count(), 2, "境界の install で busy が増えない");
    assert_eq!(
        e.slot_reserved_total(),
        need + max_len,
        "境界の install で予約が入らない"
    );
    e.release_session(&mut at_boundary);
    assert_eq!(e.slot_busy_count(), 1);
    assert_eq!(e.slot_reserved_total(), need);

    e.release_session(&mut first);
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}

// ===========================================================================
// 10. エンジン: スロット間の KV 分離 (交互 step で他スロットが動かない)
// ===========================================================================

#[test]
fn engine_multi_slot_kv_isolation_under_interleaved_steps() {
    let mut e = kv_sensitive_engine("p3042-isolation", None).unwrap();
    let prompts = ["t0 t1", "t2 t3", "t4 t5"];
    let mut sessions: Vec<(ChatSession, usize)> = Vec::new();
    for p in prompts {
        let (s, slot, _need) = install(&mut e, p, 4);
        sessions.push((s, slot));
    }
    let slots: Vec<usize> = sessions.iter().map(|(_, s)| *s).collect();
    assert_eq!(
        slots.iter().collect::<HashSet<_>>().len(),
        3,
        "同一スロットに 2 セッション"
    );

    let mut lengths = vec![e.caches[slots[0]].len(); 3];
    let mut done = [false; 3];
    let mut stepped = 0usize;
    for round in 0..30usize {
        let who = round % 3;
        if done[who] {
            continue;
        }
        let before: Vec<FullState> = (0..3)
            .filter(|&i| i != who)
            .map(|i| full_state(&e.caches[slots[i]]))
            .collect();
        let finished = step_once(&mut e, &mut sessions[who].0);
        stepped += 1;
        // 対象スロットだけが伸び、他はビット一致で不変。
        assert!(
            e.caches[slots[who]].len() >= lengths[who],
            "round {round}: 対象スロットの KV が縮んだ"
        );
        lengths[who] = e.caches[slots[who]].len();
        let after: Vec<FullState> = (0..3)
            .filter(|&i| i != who)
            .map(|i| full_state(&e.caches[slots[i]]))
            .collect();
        assert_eq!(
            before, after,
            "round {round}: session {who} の step が他スロットの KV を変えた"
        );
        let refs: Vec<&KvCache> = e.caches.iter().collect();
        audit_no_alias(&refs).unwrap();
        done[who] = finished;
    }
    assert!(stepped >= 6, "step が空回り ({stepped})");
    assert!(done.iter().all(|d| *d), "全セッションが完走していない: {done:?}");

    for (mut s, slot) in sessions.drain(..) {
        e.release_session(&mut s);
        assert_eq!(e.slot_reserved(slot), 0);
    }
    assert_eq!(e.slot_busy_count(), 0);
    assert_eq!(e.slot_reserved_total(), 0);
}
