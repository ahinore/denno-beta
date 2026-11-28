//! task 2447: `denno_engine::kv_cache::KvCache` の巻き戻し (truncate)・
//! 部分復元 (restore)・full attention / SSM (GDN) 混在マスク・容量成長の
//! 境界を監査し、不変条件を固定する。
//!
//! 対象は公開 API のみ。合成した小さな次元・CPU-only・外部モデル不要。
//!
//! - 部分復元: 壊れた (短い / マスク不一致) スナップショットを渡したとき、
//!   panic するだけでなく **キャッシュ状態 (len / capacity / epoch / 行内容) を
//!   一切変えない** (旧実装は先行層を書き換えてから落ちていた)。
//! - 混在マスク: GDN 層は snapshot で空ベクタ、restore で skip。空/非空の
//!   食い違いは明示メッセージで拒否する。
//! - 巻き戻し: 満杯 → 過去位置へ truncate → 再追記を繰り返しても、接頭辞は
//!   ビット一致のまま残り、上書き行は新値になり、容量・epoch は不変。
//! - 容量成長: `min(max_len, max(need, cap*2))` の倍々則、max_len ちょうどで
//!   頭打ち、復元による成長、上限超過の拒否 (状態不変)。
//! - snapshot は確保済み容量の範囲内でのみ成功する (未確保で len だけ進めた
//!   状態では明示的に落ちる)。

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::kv_cache::KvCache;

/// 行・列から決まる厳密に表現可能な f32 (コピーでビットが変わらない)。
fn value(row: usize, i: usize, salt: u32) -> f32 {
    let j = ((row as u32) << 8) ^ (i as u32) ^ salt;
    (j % 4096) as f32 * 0.25 - 512.0
}

/// GDN スロットを持たない (KV を書く) 層だけに 1 行書き、`advance(1)` する。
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

/// 0..up_to 行 (KV 層のみ) が期待ビット列と一致すること。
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

/// lo..hi 行 (KV 層のみ) が、各行を最後に書いた salt の期待ビット列と一致すること。
fn assert_rows(c: &KvCache, lo: usize, hi: usize, salts: &[u32]) {
    for layer in 0..c.n_layers() {
        if c.has_gdn_slot(layer) {
            continue;
        }
        for row in lo..hi {
            assert_eq!(
                row_bits(c, layer, row),
                expected_row(c, row, salts[row]),
                "layer {layer} row {row} (salt {:#x}) が期待値と違う",
                salts[row]
            );
        }
    }
}

/// 追記 n 回後の容量を成長則から計算する。
fn expected_cap(max_len: usize, n: usize) -> usize {
    let mut cap = 0usize;
    for k in 1..=n {
        if k <= cap {
            continue;
        }
        cap = max_len.min(k.max(cap.saturating_mul(2)));
    }
    cap
}

type RowBits = (Vec<u32>, Vec<u32>);

/// 状態スナップショット (len / cap / epoch / 全 KV 層の全確保行ビット列)。
fn state_snapshot(c: &KvCache) -> (usize, usize, u64, Vec<Vec<RowBits>>) {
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
    (c.len(), cap, c.epoch(), rows)
}

/// `catch_unwind` の結果から panic メッセージ (&str / String) を取り出す。
fn panic_message<T>(r: &Result<T, Box<dyn Any + Send>>) -> &str {
    let e = r.as_ref().err().expect("panic していない");
    if let Some(s) = e.downcast_ref::<&str>() {
        s
    } else {
        e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("")
    }
}

#[test]
fn short_snapshot_is_rejected_without_partial_restore() {
    // 3 層すべて KV。dst を先に埋めてから、途中層だけ短いスナップショットを渡す。
    let mut dst = KvCache::new(3, 2, 8);
    for _ in 0..4 {
        append_one(&mut dst, 0x30);
    }
    let before = state_snapshot(&dst);

    // 正しいスナップショットを作り、layer 1 の K だけを短く壊す。
    let mut src = KvCache::new(3, 2, 8);
    for _ in 0..4 {
        append_one(&mut src, 0x40);
    }
    let (mut sk, sv) = src.snapshot(4);
    sk[1].truncate(1); // take = 4*2 = 8 に対して 1 要素 → 不足

    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&sk, &sv, 4)));
    assert!(r.is_err(), "短いスナップショットで panic しなかった");
    assert!(
        panic_message(&r).contains("snapshot too short"),
        "不足メッセージが不明瞭: {}",
        panic_message(&r)
    );
    assert_eq!(
        state_snapshot(&dst),
        before,
        "復元失敗でキャッシュ状態が変わった (部分復元)"
    );
    // 失敗後も通常どおり書き込みを続けられる。
    append_one(&mut dst, 0x31);
    assert_eq!(dst.len(), 5);
}

#[test]
fn mixed_mask_mismatch_is_rejected_without_mutation() {
    // (a) スナップショットは非空だが復元先が GDN 層 → 拒否。
    let mut dst = KvCache::new(2, 2, 8);
    dst.attach_gdn_slot(0, 3, 5);
    append_one(&mut dst, 0x50);
    let before = state_snapshot(&dst);

    let mut plain = KvCache::new(2, 2, 8);
    for _ in 0..2 {
        append_one(&mut plain, 0x51);
    }
    let (pk, pv) = plain.snapshot(2); // 両層とも非空
    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&pk, &pv, 2)));
    assert!(
        r.is_err(),
        "GDN 層への非空スナップショットが panic しなかった"
    );
    assert!(
        panic_message(&r).contains("GDN 層 0"),
        "マスク不一致のメッセージが不明瞭: {}",
        panic_message(&r)
    );
    assert_eq!(
        state_snapshot(&dst),
        before,
        "マスク不一致の復元失敗で状態が変わった"
    );

    // (b) スナップショットは空だが復元先が KV 層 → 拒否。
    let mut gsrc = KvCache::new(2, 2, 8);
    gsrc.attach_gdn_slot(1, 3, 5);
    for _ in 0..2 {
        append_one(&mut gsrc, 0x52);
    }
    let (gk, gv) = gsrc.snapshot(2); // layer 1 は空
    let mut kvdst = KvCache::new(2, 2, 8);
    append_one(&mut kvdst, 0x53);
    let before2 = state_snapshot(&kvdst);
    let r2 = catch_unwind(AssertUnwindSafe(|| kvdst.restore(&gk, &gv, 2)));
    assert!(r2.is_err(), "空スナップショット層の復元が panic しなかった");
    assert!(
        panic_message(&r2).contains("空スナップショット層"),
        "空層メッセージが不明瞭: {}",
        panic_message(&r2)
    );
    assert_eq!(
        state_snapshot(&kvdst),
        before2,
        "空スナップショット層の拒否で状態が変わった"
    );
}

#[test]
fn mixed_full_attention_and_ssm_roundtrip_is_bit_exact() {
    // 偶数層 KV / 奇数層 GDN の混在マスク。
    let mut src = KvCache::new(4, 3, 16);
    src.attach_gdn_slot(1, 4, 6);
    src.attach_gdn_slot(3, 4, 6);
    for _ in 0..5 {
        append_one(&mut src, 0x60);
    }
    // GDN 層のバッファは確保されない。
    assert!(src.kv_bufs_ref(1).0.is_empty());
    assert!(src.kv_bufs_ref(3).1.is_empty());

    let (sk, sv) = src.snapshot(5);
    assert!(
        sk[1].is_empty() && sk[3].is_empty(),
        "GDN 層は空スナップショット"
    );
    assert!(!sk[0].is_empty() && !sk[2].is_empty());

    // 同じマスクの空キャッシュへ復元 → KV 層はビット一致、GDN 層は空のまま。
    let mut dst = KvCache::new(4, 3, 16);
    dst.attach_gdn_slot(1, 4, 6);
    dst.attach_gdn_slot(3, 4, 6);
    dst.restore(&sk, &sv, 5);
    assert_eq!(dst.len(), 5);
    assert_eq!(dst.capacity(), 5, "初回復元は need ちょうどまで確保");
    assert!(dst.kv_bufs_ref(1).0.is_empty());
    assert!(dst.kv_bufs_ref(3).0.is_empty());
    for layer in [0usize, 2] {
        for row in 0..5 {
            assert_eq!(
                row_bits(&dst, layer, row),
                expected_row(&dst, row, 0x60),
                "layer {layer} row {row}"
            );
        }
    }
    // 復元後も続きから追記できる。
    append_one(&mut dst, 0x61);
    assert_eq!(dst.len(), 6);
}

#[test]
fn repeated_truncate_append_cycles_keep_prefix_capacity_and_epoch() {
    let max_len = 10;
    let mut c = KvCache::new(2, 2, max_len);
    for _ in 0..max_len {
        append_one(&mut c, 0x70);
    }
    let cap = c.capacity();
    let epoch = c.epoch();
    assert_eq!(cap, max_len);
    // 各行を最後に書いた salt (巻き戻しで消えない接頭辞の追跡)。
    let mut salts = vec![0x70u32; max_len];
    assert_rows(&c, 0, max_len, &salts);

    // 何度も過去位置へ巻き戻して満杯まで戻す。
    for (cycle, rollback) in [6usize, 2, 9, 0, 5].into_iter().enumerate() {
        c.truncate(rollback);
        assert_eq!(c.len(), rollback, "cycle {cycle}: truncate 後の len");
        assert_eq!(
            c.capacity(),
            cap,
            "cycle {cycle}: truncate は容量を解放しない"
        );
        assert_eq!(
            c.epoch(),
            epoch,
            "cycle {cycle}: truncate は epoch を進めない"
        );
        // 巻き戻しで残る接頭辞は truncate 直前の内容のまま (壊れない)。
        assert_rows(&c, 0, rollback, &salts);

        let salt = 0x71 + cycle as u32;
        while c.len() < c.max_len() {
            let row = c.len();
            append_one(&mut c, salt);
            salts[row] = salt;
        }
        assert_eq!(c.len(), max_len);
        assert_eq!(c.capacity(), cap, "cycle {cycle}: 再追記で再確保しない");
        assert_eq!(
            c.epoch(),
            epoch,
            "cycle {cycle}: append は epoch を進めない"
        );
        // 全行が最後に書いた salt と一致する (接頭辞は保存・末尾は上書き)。
        assert_rows(&c, 0, max_len, &salts);
    }
}

#[test]
fn capacity_growth_rule_is_exact_and_clamped_at_max_len() {
    for &(layers, dim, max_len) in &[(2usize, 2usize, 10usize), (1, 1, 1), (2, 3, 7)] {
        let mut c = KvCache::new(layers, dim, max_len);
        assert_eq!(c.capacity(), 0);
        let mut prev = 0usize;
        for n in 1..=max_len {
            append_one(&mut c, 0x80);
            let cap = c.capacity();
            assert_eq!(cap, expected_cap(max_len, n), "max_len={max_len} n={n}");
            assert!(cap >= prev, "容量が縮んだ");
            assert!(cap <= max_len, "容量が max_len を超えた");
            assert!(c.len() <= cap, "len が確保量を超えた");
            for layer in 0..layers {
                assert_eq!(c.kv_bufs_ref(layer).0.len(), cap * dim);
                assert_eq!(c.kv_bufs_ref(layer).1.len(), cap * dim);
            }
            prev = cap;
        }
        assert_eq!(c.capacity(), max_len);
    }
}

#[test]
fn restore_grows_capacity_to_need_then_max_len() {
    let max_len = 6;
    let mut src = KvCache::new(2, 2, max_len);
    for _ in 0..max_len {
        append_one(&mut src, 0x90);
    }
    let (sk, sv) = src.snapshot(max_len);

    // 空 → need ちょうど。
    let mut dst = KvCache::new(2, 2, max_len);
    assert_eq!(dst.capacity(), 0);
    dst.restore(&sk, &sv, 3);
    assert_eq!(dst.capacity(), 3);
    assert_eq!(dst.len(), 3);
    assert_prefix(&dst, 3, 0x90);

    // 続けて大きい復元 → 倍々則で max_len まで。
    dst.restore(&sk, &sv, max_len);
    assert_eq!(dst.capacity(), max_len);
    assert_eq!(dst.len(), max_len);
    assert_prefix(&dst, max_len, 0x90);

    // 小さい復元は容量を解放しない。
    dst.restore(&sk, &sv, 2);
    assert_eq!(dst.capacity(), max_len, "restore は容量を解放しない");
    assert_eq!(dst.len(), 2);
}

#[test]
fn restore_beyond_max_len_is_rejected_without_mutation() {
    let max_len = 5;
    let mut src = KvCache::new(2, 2, max_len);
    for _ in 0..max_len {
        append_one(&mut src, 0xa0);
    }
    let (sk, sv) = src.snapshot(max_len);

    let mut dst = KvCache::new(2, 2, max_len);
    for _ in 0..3 {
        append_one(&mut dst, 0xa1);
    }
    let before = state_snapshot(&dst);
    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&sk, &sv, max_len + 1)));
    assert!(r.is_err(), "max_len 超過の restore が panic しなかった");
    assert_eq!(
        state_snapshot(&dst),
        before,
        "上限超過の restore 失敗で状態が変わった"
    );
}

#[test]
fn snapshot_requires_allocated_capacity() {
    // advance を単独で呼ぶと len だけ進み容量は 0 のまま。
    // snapshot は slice 境界 panic ではなく明示メッセージで落ちる。
    let mut c = KvCache::new(1, 2, 8);
    c.advance(3);
    assert_eq!(c.len(), 3);
    assert_eq!(c.capacity(), 0);
    let r = catch_unwind(AssertUnwindSafe(|| c.snapshot(3)));
    assert!(r.is_err(), "未確保容量での snapshot が panic しなかった");
    assert!(
        panic_message(&r).contains("capacity 0 < 3"),
        "容量不足メッセージが不明瞭: {}",
        panic_message(&r)
    );
    // 確保すれば成功する (kv_bufs は ensure(len+n) を呼ぶ)。
    let _ = c.kv_bufs(0, 0);
    assert_eq!(c.capacity(), 3);
    let (sk, sv) = c.snapshot(3);
    assert_eq!(sk[0].len(), 6);
    assert_eq!(sv[0].len(), 6);
}
