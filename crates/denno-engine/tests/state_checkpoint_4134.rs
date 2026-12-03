//! task 4134: KV キャッシュと GDN (SSM) 再帰状態のチェックポイント不変条件。
//!
//! 対象は `denno_engine::kv_cache::KvCache` /
//! `denno_engine::prefix_cache::PrefixCache` の公開 API のみ。CPU-only・
//! 合成した小さな次元・外部モデル不要・乱数は決定的 (固定 LCG)。
//!
//! 固定する不変条件:
//! 1. 初期状態: len / capacity は 0、epoch は初期値、GDN スロットは零。
//!    `reset` は冪等 (2 回呼んでも len=0・全 GDN 零、容量は保持)。
//! 2. snapshot / restore 往復: KV 行と GDN conv/ssm が f32 ビット一致で復元され、
//!    系列位置 (`len`) も一致する。snapshot は所有コピーで、取得後に live を
//!    書き換えても保存側は壊れない (エイリアスしない)。
//! 3. truncate / rollback: 現在長 (no-op)・中間位置・0 のいずれも先頭行を
//!    壊さず縮む。現在長を超える目標は **panic せず現在長へクランプ**され、
//!    GDN スロットを持つキャッシュの巻き戻しは **panic せず Err** になる。
//! 4. マルチスロット分離と LRU: 容量を埋めてから LRU を追い出し、同じ prompt を
//!    再挿入しても `total_weight() <= max_tokens` が厳密に保たれる。別々の
//!    `KvCache` スロットはバッファを共有しない (書き込みが漏れない)。
//! 5. 0 容量・極小容量: 追加・advance は `Err`、truncate はクランプで返り、
//!    panic も OOB もしない (`try_*` 経路)。

use denno_engine::kv_cache::{KvCache, KvCacheError, TruncateError, TruncateOutcome};
use denno_engine::prefix_cache::PrefixCache;

/// 1 層 × kv_dim 2 × f32 × (K, V)。
const BPT_1L: usize = 2 * 2 * std::mem::size_of::<f32>();
const KV_DIM: usize = 2;

/// 行・列から決まる厳密に表現可能な f32 (コピーでビットが変わらない)。
fn value(row: usize, i: usize, salt: u32) -> f32 {
    let j = ((row as u32) << 8) ^ (i as u32) ^ salt;
    (j % 4096) as f32 * 0.25 - 512.0
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// GDN スロットを持つ層は飛ばし、全 KV 層に 1 行書いて `advance(1)` する。
fn append_one(c: &mut KvCache, salt: u32) {
    let dim = c.kv_dim();
    let row = c.len();
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        let (kb, vb) = c.kv_bufs(layer, 1);
        for i in 0..dim {
            kb[row * dim + i] = value(row, i, salt);
            vb[row * dim + i] = value(row, i, salt ^ 0x00ff);
        }
    }
    c.advance(1);
}

/// KV 層の行 `row` のビット列 (K, V)。
fn row_bits(c: &KvCache, layer: usize, row: usize) -> (Vec<u32>, Vec<u32>) {
    let dim = c.kv_dim();
    let (k, v) = c.kv_bufs_ref(layer);
    let s = row * dim;
    (
        k[s..s + dim].iter().map(|x| x.to_bits()).collect(),
        v[s..s + dim].iter().map(|x| x.to_bits()).collect(),
    )
}

fn expected_row(c: &KvCache, row: usize, salt: u32) -> (Vec<u32>, Vec<u32>) {
    let dim = c.kv_dim();
    (
        (0..dim)
            .map(|i| value(row, i, salt).to_bits())
            .collect::<Vec<u32>>(),
        (0..dim)
            .map(|i| value(row, i, salt ^ 0x00ff).to_bits())
            .collect::<Vec<u32>>(),
    )
}

fn assert_prefix(c: &KvCache, up_to: usize, salt: u32) {
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        for row in 0..up_to {
            assert_eq!(
                row_bits(c, layer, row),
                expected_row(c, row, salt),
                "layer {layer} row {row} が期待値と違う"
            );
        }
    }
}

/// GDN 状態全体のビット列 (層 index 順、`None` = full attention 層)。
fn gdn_bits(c: &KvCache) -> Vec<Option<(Vec<u32>, Vec<u32>)>> {
    c.gdn_snapshot()
        .iter()
        .map(|o| o.as_ref().map(|(conv, ssm)| (bits(conv), bits(ssm))))
        .collect()
}

fn all_zero(v: &[f32]) -> bool {
    v.iter().all(|x| x.to_bits() == 0)
}

/// 4 層のうち 1, 3 が GDN スロットの混在キャッシュ。
fn mixed_cache(kv_dim: usize, max_len: usize) -> KvCache {
    let mut c = KvCache::new(4, kv_dim, max_len);
    c.attach_gdn_slot(1, 4, 6);
    c.attach_gdn_slot(3, 4, 6);
    c
}

// ---- 1. 初期状態と reset の冪等性 -----------------------------------------

#[test]
fn fresh_state_is_zeroed_and_reset_is_idempotent() {
    let mut c = KvCache::new(3, 4, 12);
    assert_eq!(c.len(), 0);
    assert!(c.is_empty());
    assert_eq!(c.capacity(), 0, "初期確保は 0");
    assert_eq!(c.epoch(), 0);
    assert_eq!(c.max_len(), 12);
    assert_eq!(c.kv_dim(), 4);
    assert_eq!(c.n_layers(), 3);
    assert_eq!(c.bytes_per_token(), 3 * 4 * 2 * 4);

    // GDN スロットを足すと KV 対象層から外れる。
    c.attach_gdn_slot(1, 3, 5);
    assert!(c.has_gdn_slot(1));
    assert_eq!(c.gdn_slot_len(1), Some((3, 5)));
    assert_eq!(c.bytes_per_token(), 2 * 4 * 2 * 4);
    let (conv, ssm) = c.gdn_state_ref(1).expect("GDN スロット");
    assert!(all_zero(conv) && all_zero(ssm), "初期 GDN 状態は零");
    assert_eq!((conv.len(), ssm.len()), (3, 5));

    // 初期状態への reset は冪等 (len 0・全 GDN 零・容量 0 のまま)。
    let e0 = c.epoch();
    c.reset();
    c.reset();
    assert_eq!(c.epoch(), e0 + 2, "reset は毎回 epoch を進める");
    assert_eq!(c.len(), 0);
    assert_eq!(c.capacity(), 0);
    for layer in 0..c.n_layers() {
        if let Some((conv, ssm)) = c.gdn_state_ref(layer) {
            assert!(all_zero(conv) && all_zero(ssm), "layer {layer} が零でない");
        }
    }

    // 一度育ててから reset しても容量は保持し、状態だけ零に戻る。
    append_one(&mut c, 0x11);
    append_one(&mut c, 0x11);
    let cap = c.capacity();
    assert!(cap >= 2);
    assert_prefix(&c, 2, 0x11);
    c.reset();
    assert_eq!(c.len(), 0);
    assert_eq!(c.capacity(), cap, "reset は容量を解放しない");
    let (conv, ssm) = c.gdn_state_ref(1).expect("GDN スロット");
    assert!(all_zero(conv) && all_zero(ssm));

    // prefix cache の 0 容量は「空・重み 0」で整合する。
    let pc = PrefixCache::new(0, BPT_1L);
    assert_eq!(pc.max_tokens(), 0);
    assert_eq!(pc.total_weight(), 0);
    assert_eq!(pc.len(), 0);
}

// ---- 2. snapshot / restore のビット一致と非エイリアス ----------------------

#[test]
fn snapshot_restore_roundtrip_is_bit_exact_and_does_not_alias() {
    let mut src = mixed_cache(3, 16);
    for _ in 0..5 {
        append_one(&mut src, 0x20);
    }
    // GDN 状態に NaN / -0.0 / 通常値を混ぜる (ビット保存の検査)。
    for layer in [1usize, 3] {
        let (conv, ssm) = src.gdn_state_mut(layer).expect("GDN スロット");
        conv.copy_from_slice(&[
            f32::from_bits(0x7fc0_1234),
            -0.0,
            1.5,
            f32::from_bits(0x8000_0001),
        ]);
        for (i, v) in ssm.iter_mut().enumerate() {
            *v = (i as f32 + 1.0) * -0.25;
        }
    }

    let (sk, sv) = src.snapshot(5);
    let gs = src.gdn_snapshot();
    let want_kv: Vec<(Vec<u32>, Vec<u32>)> = (0..src.n_layers())
        .map(|l| {
            if src.has_gdn_slot(l) {
                (Vec::new(), Vec::new())
            } else {
                let dim = src.kv_dim();
                let s = 5 * dim;
                (
                    bits(&src.kv_bufs_ref(l).0[..s]),
                    bits(&src.kv_bufs_ref(l).1[..s]),
                )
            }
        })
        .collect();
    let want_gdn = gdn_bits(&src);
    assert_eq!(src.len(), 5, "snapshot は len を変えない");

    // 復元先 (同形状・空) へ戻す → 位置・KV・GDN が一致する。
    let mut dst = mixed_cache(3, 16);
    dst.restore(&sk, &sv, 5);
    dst.gdn_restore(&gs);
    assert_eq!(dst.len(), 5, "復元で系列位置が戻る");
    for layer in 0..dst.n_layers() {
        if dst.has_gdn_slot(layer) {
            continue;
        }
        for row in 0..5 {
            assert_eq!(
                row_bits(&dst, layer, row),
                expected_row(&dst, row, 0x20),
                "layer {layer} row {row}"
            );
        }
    }
    assert_eq!(gdn_bits(&dst), want_gdn, "GDN 状態がビット一致しない");

    // snapshot 取得後に live を書き換えても保存側は変わらない (所有コピー)。
    for layer in 0..src.n_layers() {
        if src.has_gdn_slot(layer) {
            continue;
        }
        let dim = src.kv_dim();
        let (k, v) = src.kv_bufs(layer, 0);
        k[..dim].fill(999.0);
        v[..dim].fill(-999.0);
    }
    {
        let (conv, ssm) = src.gdn_state_mut(1).expect("GDN スロット");
        conv.fill(7.0);
        ssm.fill(-7.0);
    }
    for layer in 0..src.n_layers() {
        if src.has_gdn_slot(layer) {
            assert!(sk[layer].is_empty() && sv[layer].is_empty());
        } else {
            assert_eq!((bits(&sk[layer]), bits(&sv[layer])), want_kv[layer]);
        }
    }
    let gs_bits: Vec<Option<(Vec<u32>, Vec<u32>)>> = gs
        .iter()
        .map(|o| o.as_ref().map(|(conv, ssm)| (bits(conv), bits(ssm))))
        .collect();
    assert_eq!(gs_bits, want_gdn, "live 書き換えが snapshot を壊した");

    // もう一度 (壊していない) snapshot から復元しても同じ結果。
    let mut dst2 = mixed_cache(3, 16);
    dst2.restore(&sk, &sv, 5);
    dst2.gdn_restore(&gs);
    assert_eq!(gdn_bits(&dst2), want_gdn);
    assert_eq!(row_bits(&dst2, 0, 0), expected_row(&dst2, 0, 0x20));
}

// ---- 3. truncate / rollback の境界 ----------------------------------------

#[test]
fn truncation_handles_current_middle_zero_and_out_of_range_without_panic() {
    let mut c = KvCache::new(2, 2, 8);
    for _ in 0..6 {
        append_one(&mut c, 0x30);
    }
    assert_eq!(c.len(), 6);
    let full: Vec<(Vec<u32>, Vec<u32>)> = (0..6).map(|r| expected_row(&c, r, 0x30)).collect();

    // 現在長への truncate は no-op (行・len とも不変)。
    assert_eq!(c.try_truncate(6), Ok(TruncateOutcome::Applied(6)));
    assert_eq!(c.len(), 6);
    for (r, want) in full.iter().enumerate() {
        assert_eq!(&row_bits(&c, 0, r), want, "row {r}");
    }

    // 中間位置: 先頭 4 行はビット一致のまま残る。
    assert_eq!(c.try_truncate(4), Ok(TruncateOutcome::Applied(4)));
    assert_eq!(c.len(), 4);
    for (r, want) in full.iter().take(4).enumerate() {
        assert_eq!(&row_bits(&c, 0, r), want, "row {r}");
    }

    // 0 への巻き戻し → 空。そのまま再追記できる。
    assert_eq!(c.try_truncate(0), Ok(TruncateOutcome::Applied(0)));
    assert!(c.is_empty());
    append_one(&mut c, 0x31);
    append_one(&mut c, 0x31);
    append_one(&mut c, 0x31);
    assert_eq!(c.len(), 3);
    assert_prefix(&c, 3, 0x31);

    // 現在長より大きい目標はクランプされ、状態は変わらない (panic / OOB なし)。
    let before: Vec<(Vec<u32>, Vec<u32>)> = (0..3).map(|r| row_bits(&c, 0, r)).collect();
    assert_eq!(c.try_truncate(99), Ok(TruncateOutcome::Clamped(3)));
    assert_eq!(c.try_truncate(usize::MAX), Ok(TruncateOutcome::Clamped(3)));
    assert_eq!(c.len(), 3);
    for (r, want) in before.iter().enumerate() {
        assert_eq!(&row_bits(&c, 0, r), want);
    }

    // 再帰 (GDN) キャッシュ: 縮める巻き戻しは Err、同長・超過は安全。
    let mut g = mixed_cache(2, 16);
    for _ in 0..4 {
        append_one(&mut g, 0x32);
    }
    let gdn_before = gdn_bits(&g);
    let row_before = row_bits(&g, 0, 0);
    assert_eq!(g.try_truncate(4), Ok(TruncateOutcome::Applied(4)));
    assert_eq!(
        g.try_truncate(2),
        Err(TruncateError::RewindUnsupported {
            current: 4,
            requested: 2,
        })
    );
    assert_eq!(g.len(), 4, "Err 時に len が変わった");
    assert_eq!(gdn_bits(&g), gdn_before, "Err 時に GDN 状態が変わった");
    assert_eq!(row_bits(&g, 0, 0), row_before);
    assert_eq!(g.try_truncate(10), Ok(TruncateOutcome::Clamped(4)));
    assert_eq!(g.len(), 4);
}

// ---- 4. マルチスロット LRU と会計 ----------------------------------------

/// prefix cache の 1 エントリの重み (GDN なし = kv_len)。
fn entry_weight(kv_len: usize) -> usize {
    kv_len
}

/// 1 層 KV のスナップショット (タグで値を決める)。
fn entry_snapshot(tag: u32, kv_len: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut c = KvCache::new(1, KV_DIM, 64);
    {
        let (k, v) = c.kv_bufs(0, kv_len);
        for i in 0..kv_len {
            k[i * KV_DIM] = tag as f32 + 0.5;
            k[i * KV_DIM + 1] = i as f32;
            v[i * KV_DIM] = -(i as f32);
            v[i * KV_DIM + 1] = tag as f32;
        }
    }
    c.advance(kv_len);
    c.snapshot(kv_len)
}

fn make_prompt(tag: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| tag * 100 + i as u32).collect()
}

fn check_prefix_accounting(pc: &PrefixCache, ctx: &str) {
    assert!(
        pc.total_weight() <= pc.max_tokens(),
        "{ctx}: total_weight {} > max_tokens {}",
        pc.total_weight(),
        pc.max_tokens()
    );
    assert_eq!(pc.len(), pc.entries().len(), "{ctx}: len と entries");
    let mut sum = 0usize;
    for e in pc.entries() {
        assert!(!e.prompt.is_empty(), "{ctx}: 空 prompt");
        assert!(e.kv_len >= 1, "{ctx}: kv_len 0");
        assert!(e.gdn.is_none(), "{ctx}: このテストは GDN なし");
        sum += entry_weight(e.kv_len);
    }
    assert_eq!(sum, pc.total_weight(), "{ctx}: 重み合計の再計算");
}

#[test]
fn multi_slot_lru_churn_keeps_accounting_exact() {
    let bpt = BPT_1L;
    let mut pc = PrefixCache::new(12, bpt);
    // 4 トークン × 3 本 = 12 でちょうど満杯。
    for tag in 1..=3u32 {
        let (k, v) = entry_snapshot(tag, 4);
        pc.insert_snapshot(make_prompt(tag, 4), k, v, 4, None);
    }
    assert_eq!(pc.len(), 3);
    assert_eq!(pc.total_weight(), 12);
    check_prefix_accounting(&pc, "fill");

    // A と B を最近使った → 最古は C。D の挿入で C が落ちる。
    pc.touch(0);
    pc.touch(1);
    let (k, v) = entry_snapshot(4, 4);
    pc.insert_snapshot(make_prompt(4, 4), k, v, 4, None);
    assert_eq!(pc.len(), 3);
    assert_eq!(pc.total_weight(), 12, "LRU 退避後も上限ちょうど");
    assert!(pc.contains_prompt(&make_prompt(1, 4)));
    assert!(pc.contains_prompt(&make_prompt(2, 4)));
    assert!(pc.contains_prompt(&make_prompt(4, 4)));
    assert!(!pc.contains_prompt(&make_prompt(3, 4)), "LRU の C が残った");
    check_prefix_accounting(&pc, "evict C");

    // 追い出した C を再挿入 → 今度は最古の A が落ちる。
    let (k, v) = entry_snapshot(3, 4);
    pc.insert_snapshot(make_prompt(3, 4), k, v, 4, None);
    assert_eq!(pc.len(), 3);
    assert_eq!(pc.total_weight(), 12);
    assert!(
        !pc.contains_prompt(&make_prompt(1, 4)),
        "再挿入で A が残った"
    );
    assert!(pc.contains_prompt(&make_prompt(3, 4)));
    check_prefix_accounting(&pc, "reinsert C");

    // 決定的な LCG で 200 回の churn。どの時点でも会計が厳密。
    let mut state = 0x4134_0001u64;
    let mut evictions = 0usize;
    for step in 0..200usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let tag = 1 + (state >> 33) as u32 % 6;
        let before: Vec<Vec<u32>> = pc.entries().iter().map(|e| e.prompt.clone()).collect();
        let (k, v) = entry_snapshot(tag, 4);
        pc.insert_snapshot(make_prompt(tag, 4), k, v, 4, None);
        // 直前まで存在した prompt が消えていれば LRU 退避が起きた。
        if before.iter().any(|p| !pc.contains_prompt(p)) {
            evictions += 1;
        }
        if !pc.is_empty() {
            let idx = (state >> 17) as usize % pc.len();
            pc.touch(idx);
        }
        check_prefix_accounting(&pc, &format!("churn step {step}"));
        assert!(
            pc.len() <= 3,
            "step {step}: 容量 12 に 4 トークン × {} 本",
            pc.len()
        );
    }
    assert!(evictions > 0, "churn 中に退避が起きていない");
}

#[test]
fn kv_cache_slots_are_isolated_and_do_not_share_buffers() {
    let mut a = mixed_cache(4, 16);
    let b = mixed_cache(4, 16);
    assert_ne!(a.kv_id(), b.kv_id(), "スロットごとに kv_id は一意");

    for _ in 0..3 {
        append_one(&mut a, 0x50);
    }
    {
        let (conv, ssm) = a.gdn_state_mut(1).expect("GDN スロット");
        conv.fill(2.5);
        ssm.fill(-1.5);
    }

    // b は零のまま (書き込みが漏れない)。
    for layer in 0..b.n_layers() {
        if b.has_gdn_slot(layer) {
            continue;
        }
        let (k, v) = b.kv_bufs_ref(layer);
        assert!(all_zero(k) && all_zero(v), "layer {layer} に漏れた");
    }
    for layer in [1usize, 3] {
        let (conv, ssm) = b.gdn_state_ref(layer).expect("GDN スロット");
        assert!(
            all_zero(conv) && all_zero(ssm),
            "layer {layer} の GDN に漏れた"
        );
    }
    // ポインタ範囲の監査でも非エイリアス。
    denno_engine::kv_slot_audit::audit_no_alias(&[&a, &b]).expect("スロットがエイリアス");
}

// ---- 5. 0 容量・極小容量の安全な縮退 --------------------------------------

#[test]
fn zero_and_tiny_capacity_degrade_without_panic() {
    // 0 容量: 追加系は Err、長さ 0 の操作は成功、truncate はクランプ。
    let mut z = KvCache::new(2, 2, 0);
    assert_eq!(z.len(), 0);
    assert_eq!(z.capacity(), 0);
    match z.try_kv_bufs(0, 1) {
        Err(KvCacheError::CapacityExceeded { need, max_len }) => {
            assert_eq!((need, max_len), (1, 0));
        }
        other => panic!("0 容量の try_kv_bufs が Err でない: {other:?}"),
    }
    assert_eq!(
        z.try_advance(1),
        Err(KvCacheError::CapacityExceeded {
            need: 1,
            max_len: 0
        })
    );
    assert_eq!(z.try_advance(0), Ok(()));
    assert_eq!(z.try_truncate(5), Ok(TruncateOutcome::Clamped(0)));
    let (sk, sv) = z.snapshot(0);
    assert_eq!(sk.len(), z.n_layers());
    assert!(sk.iter().all(Vec::is_empty) && sv.iter().all(Vec::is_empty));
    z.reset();
    assert_eq!(z.len(), 0);

    // 極小 (max_len = 1): 1 行だけ入り、2 行目は Err。状態は変わらない。
    let mut t = KvCache::new(1, 2, 1);
    {
        let (k, v) = t.try_kv_bufs(0, 1).expect("1 行目は確保できる");
        k[..2].copy_from_slice(&[1.0, 2.0]);
        v[..2].copy_from_slice(&[3.0, 4.0]);
    }
    assert_eq!(t.try_advance(1), Ok(()));
    assert_eq!(t.len(), 1);
    assert_eq!(t.capacity(), 1);
    match t.try_kv_bufs(0, 1) {
        Err(KvCacheError::CapacityExceeded { need, max_len }) => {
            assert_eq!((need, max_len), (2, 1));
        }
        other => panic!("極小容量の 2 行目が Err でない: {other:?}"),
    }
    assert_eq!(
        t.try_advance(1),
        Err(KvCacheError::CapacityExceeded {
            need: 2,
            max_len: 1
        })
    );
    assert_eq!(t.len(), 1, "Err 時に len が進んだ");
    assert_eq!(t.try_truncate(1), Ok(TruncateOutcome::Applied(1)));
    assert_eq!(t.try_truncate(0), Ok(TruncateOutcome::Applied(0)));

    // 異常形状 (トークン数 × 次元の溢れ) はラップせず Overflow で返す。
    let mut huge = KvCache::new(1, usize::MAX / 2 + 1, 2);
    assert_eq!(huge.try_kv_bufs(0, 2), Err(KvCacheError::Overflow));
    assert_eq!(huge.capacity(), 0, "溢れ時に容量を確保した");

    // prefix cache の 0 / 1 容量はエントリを拒否するだけで panic しない。
    let bpt = BPT_1L;
    let mut pc0 = PrefixCache::new(0, bpt);
    let (k, v) = entry_snapshot(9, 1);
    pc0.insert_snapshot(make_prompt(9, 1), k.clone(), v.clone(), 1, None);
    assert!(pc0.is_empty(), "0 容量でエントリが入った");
    assert_eq!(pc0.total_weight(), 0);
    pc0.set_max_tokens(0);
    assert_eq!(pc0.total_weight(), 0);

    let mut pc1 = PrefixCache::new(1, bpt);
    let (k2, v2) = entry_snapshot(9, 2);
    pc1.insert_snapshot(make_prompt(9, 2), k2, v2, 2, None);
    assert!(pc1.is_empty(), "重み 2 > 上限 1 のエントリが入った");
    let (k3, v3) = entry_snapshot(9, 1);
    pc1.insert_snapshot(make_prompt(9, 1), k3, v3, 1, None);
    assert_eq!(pc1.len(), 1);
    assert_eq!(pc1.total_weight(), 1);
    let mut dst = KvCache::new(1, 2, 4);
    assert!(pc1.restore_into(0, 1, &mut dst));
    assert_eq!(dst.len(), 1);
    // 存在しない index / n=0 は false (panic しない)。
    assert!(!pc1.restore_into(5, 1, &mut dst));
    assert!(!pc1.restore_into(0, 0, &mut dst));
}
