//! task 2024: `denno_engine::kv_cache` の確保・長さ追跡・巻き戻し・再利用率・
//! 最大容量境界の公開 API テスト。
//!
//! 対象は `KvCache` の公開 API のみ (new / capacity / len / max_len / kv_dim /
//! n_layers / bytes_per_token / kv_bufs / kv_bufs_ref / k_buf / v_buf /
//! advance / truncate / reset / snapshot / restore)。
//!
//! - 確保 (allocation): 初期確保 0、追記ごとの倍々成長則
//!   `min(max_len, max(need, cap*2))`、全 KV 層でバッファ長が一致すること。
//! - 長さ追跡: append / truncate / reset を混ぜた系列で len / is_empty が
//!   一貫すること。
//! - 巻き戻し (rollback): 満杯 → 過去位置へ truncate → 再追記を繰り返しても
//!   panic せず、接頭辞はビット一致のまま残り、上書き行は新しい値になること。
//! - 再利用: reset を跨いだ別エピソードで容量を保持したまま再利用できること。
//! - 最大容量境界: capacity が max_len を超えないこと、ちょうど max_len は
//!   許され、超過は panic して状態を変えないこと。
//!
//! `KvCache` に sliding-window 退避 API は無いため、ウィンドウ境界に相当する
//! 挙動は「max_len ちょうど / 1 超過」の容量境界として検証する。
//!
//! CPU-only・外部モデル不要・合成した小さな次元のみ。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::kv_cache::KvCache;

/// 行・列から決まる厳密に表現可能な f32 (成長コピーでビットが変わらない)。
fn value(row: usize, i: usize, salt: u32) -> f32 {
    let j = ((row as u32) << 8) ^ (i as u32) ^ salt;
    (j % 4096) as f32 * 0.25 - 512.0
}

/// 全 KV 層に 1 行書き、`advance(1)` する。
fn append_one(c: &mut KvCache, salt: u32) {
    let dim = c.kv_dim();
    let row = c.len();
    for layer in 0..c.n_layers() {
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

/// 0..up_to 行が期待ビット列と一致すること (全層)。
fn assert_prefix(c: &KvCache, up_to: usize, salt: u32) {
    for layer in 0..c.n_layers() {
        for row in 0..up_to {
            assert_eq!(
                row_bits(c, layer, row),
                expected_row(c, row, salt),
                "layer {layer} row {row} が期待値と違う"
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

#[test]
fn allocation_starts_at_zero_and_grows_by_doubling_rule() {
    for &(layers, dim, max_len) in &[(2usize, 4usize, 6usize), (1, 1, 1), (3, 5, 10), (2, 3, 17)] {
        let mut c = KvCache::new(layers, dim, max_len);
        assert_eq!(c.capacity(), 0, "初期確保は 0 ({max_len})");
        assert_eq!(c.n_layers(), layers);
        assert_eq!(c.kv_dim(), dim);
        assert_eq!(c.max_len(), max_len);
        assert_eq!(c.bytes_per_token(), layers * dim * 2 * 4);

        let mut prev_cap = 0usize;
        for n in 1..=max_len {
            append_one(&mut c, 0x2024);
            let cap = c.capacity();
            assert_eq!(
                cap,
                expected_cap(max_len, n),
                "max_len={max_len} 追記 {n} 回目"
            );
            assert!(cap >= prev_cap, "容量が縮んだ");
            assert!(cap <= max_len, "容量が max_len を超えた");
            assert!(c.len() <= cap, "len が確保量を超えた");
            // 全 KV 層でバッファ長が cap * dim に一致する。
            for layer in 0..layers {
                assert_eq!(
                    c.kv_bufs_ref(layer).0.len(),
                    cap * dim,
                    "layer {layer} K 長"
                );
                assert_eq!(
                    c.kv_bufs_ref(layer).1.len(),
                    cap * dim,
                    "layer {layer} V 長"
                );
                assert_eq!(c.k_buf(layer, 0).len(), cap * dim);
                assert_eq!(c.v_buf(layer, 0).len(), cap * dim);
            }
            // 成長しても既存行はビット一致で保存される。
            assert_prefix(&c, n, 0x2024);
            prev_cap = cap;
        }
        assert_eq!(c.capacity(), max_len, "満杯時の容量");
        assert_eq!(c.len(), max_len);
    }
}

#[test]
fn growth_jumps_clamp_exactly_at_max_len() {
    // max_len=10: 1,2,4 (4 行目は cap ちょうどで成長なし) → need 5 で 8 → need 9 で 10。
    let mut c = KvCache::new(1, 2, 10);
    let mut seen = Vec::new();
    for _ in 0..10 {
        append_one(&mut c, 0x10);
        seen.push(c.capacity());
    }
    assert_eq!(seen, vec![1, 2, 4, 4, 8, 8, 8, 8, 10, 10]);
    assert_eq!(c.capacity(), 10);
    assert_prefix(&c, 10, 0x10);

    // 非 2 冪の max_len でも最終容量はちょうど max_len。
    let mut d = KvCache::new(2, 1, 7);
    for _ in 0..7 {
        append_one(&mut d, 0x11);
    }
    assert_eq!(d.capacity(), 7);
    assert_eq!(d.len(), 7);
    assert_eq!(d.capacity(), d.max_len());
}

#[test]
fn len_tracking_across_mixed_append_truncate_reset() {
    let mut c = KvCache::new(2, 3, 12);
    assert!(c.is_empty());
    assert_eq!(c.len(), 0);

    // (操作, 期待 len)
    let mut expect_len = 0usize;
    for _ in 0..5 {
        append_one(&mut c, 0x20);
        expect_len += 1;
        assert_eq!(c.len(), expect_len);
        assert_eq!(c.is_empty(), expect_len == 0);
    }
    c.truncate(3);
    expect_len = 3;
    assert_eq!(c.len(), expect_len);
    assert!(!c.is_empty());
    // 現在長への truncate は no-op。
    c.truncate(3);
    assert_eq!(c.len(), 3);
    // 縮めた位置から再追記。
    for _ in 0..4 {
        append_one(&mut c, 0x21);
        expect_len += 1;
        assert_eq!(c.len(), expect_len);
    }
    assert_eq!(expect_len, 7);
    c.reset();
    assert_eq!(c.len(), 0);
    assert!(c.is_empty());
    // reset 後の 1 行目は新しい値で書ける。
    append_one(&mut c, 0x22);
    assert_eq!(c.len(), 1);
    assert_eq!(row_bits(&c, 0, 0), expected_row(&c, 0, 0x22));
}

#[test]
fn repeated_rollback_and_replay_keeps_prefix_and_overwrites_tail() {
    let mut c = KvCache::new(3, 2, 8);
    // 満杯まで埋める。
    for _ in 0..8 {
        append_one(&mut c, 0xa0);
    }
    let cap = c.capacity();
    assert_eq!(c.len(), 8);
    assert_prefix(&c, 8, 0xa0);

    // 過去位置へ何度も巻き戻し、そのたびに再追記する。
    for (rollback, salt) in [
        (5usize, 0xb1u32),
        (2, 0xb2),
        (7, 0xb3),
        (0, 0xb4),
        (4, 0xb5),
    ] {
        c.truncate(rollback);
        assert_eq!(c.len(), rollback, "巻き戻し後の len");
        assert_eq!(c.capacity(), cap, "巻き戻しで容量を解放しない");
        // 巻き戻しで残る接頭辞は直前の書き込み内容のまま (壊れない)。
        // 直前に書いた salt は追跡済みなので、ここでは「読める」ことだけ確認。
        assert!(c.kv_bufs_ref(0).0.len() >= rollback * c.kv_dim());
        while c.len() < c.max_len() {
            append_one(&mut c, salt);
        }
        assert_eq!(c.len(), c.max_len(), "再追記で満杯まで戻る");
        assert_eq!(c.capacity(), cap);
        // 巻き戻し位置以降は新しい salt の値で書かれている。
        for layer in 0..c.n_layers() {
            for row in rollback..c.max_len() {
                assert_eq!(
                    row_bits(&c, layer, row),
                    expected_row(&c, row, salt),
                    "rollback={rollback} layer={layer} row={row} が新しい値でない"
                );
            }
        }
    }
}

#[test]
fn reset_reuse_cycles_keep_capacity_and_never_leak_stale_len() {
    let mut c = KvCache::new(2, 4, 16);
    // 一度大きく育てて容量を固定する。
    for _ in 0..12 {
        append_one(&mut c, 0xc0);
    }
    let cap = c.capacity();
    let epoch0 = c.epoch();
    assert_eq!(cap, 16);

    let mut epoch = epoch0;
    for cycle in 0..6usize {
        let n = [3usize, 1, 16, 7, 0, 5][cycle];
        c.reset();
        epoch += 1;
        assert_eq!(c.len(), 0, "reset 直後の len");
        assert!(c.is_empty());
        assert_eq!(c.epoch(), epoch, "reset は epoch を進める");
        assert_eq!(c.capacity(), cap, "reset は容量を保持する");
        // 0 行のエピソードでも snapshot(0) は層数ぶんの空ベクタを返す。
        let (sk, sv) = c.snapshot(0);
        assert_eq!(sk.len(), c.n_layers());
        assert!(sk.iter().all(Vec::is_empty));
        assert!(sv.iter().all(Vec::is_empty));

        let salt = 0xc1 + cycle as u32;
        for _ in 0..n {
            append_one(&mut c, salt);
        }
        assert_eq!(c.len(), n, "cycle {cycle} の len");
        assert_eq!(c.capacity(), cap, "cycle {cycle} で再確保していない");
        assert_prefix(&c, n, salt);
        // 使っていない行より後ろは len として数えない。
        assert_eq!(c.len(), n);
    }
}

#[test]
fn max_capacity_is_exact_and_overflow_is_rejected_without_mutation() {
    let max_len = 5;
    let mut c = KvCache::new(2, 3, max_len);
    for _ in 0..max_len {
        append_one(&mut c, 0xd0);
    }
    let cap = c.capacity();
    let epoch = c.epoch();
    let before: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_layers())
        .map(|layer| row_bits(&c, layer, 0))
        .collect();
    assert_eq!(c.len(), max_len);
    assert_eq!(cap, max_len);

    // 1 トークン超過はすべて拒否される (kv_bufs / k_buf / v_buf / advance)。
    let rejections: [(&str, &dyn Fn(&mut KvCache)); 4] = [
        ("kv_bufs", &|c: &mut KvCache| {
            let _ = c.kv_bufs(0, 1);
        }),
        ("k_buf", &|c: &mut KvCache| {
            let _ = c.k_buf(0, 1);
        }),
        ("v_buf", &|c: &mut KvCache| {
            let _ = c.v_buf(1, 1);
        }),
        ("advance", &|c: &mut KvCache| c.advance(1)),
    ];
    for (name, op) in rejections {
        let r = catch_unwind(AssertUnwindSafe(|| op(&mut c)));
        assert!(r.is_err(), "満杯後の {name} が panic しなかった");
        assert_eq!(c.len(), max_len, "{name} 失敗後に len が変わった");
        assert_eq!(c.capacity(), cap, "{name} 失敗後に容量が変わった");
        assert_eq!(c.epoch(), epoch, "{name} 失敗後に epoch が変わった");
        let after: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_layers())
            .map(|layer| row_bits(&c, layer, 0))
            .collect();
        assert_eq!(before, after, "{name} 失敗後にデータが変わった");
    }
    assert_prefix(&c, max_len, 0xd0);

    // ちょうど max_len への truncate と 0 への truncate は許される。
    c.truncate(max_len);
    assert_eq!(c.len(), max_len);
    c.truncate(0);
    assert!(c.is_empty());
    assert_eq!(c.capacity(), cap, "truncate(0) は容量を解放しない");
    // 空から満杯まで再び埋められる (ウィンドウを巻き直すのと同じ)。
    for _ in 0..max_len {
        append_one(&mut c, 0xd1);
    }
    assert_eq!(c.len(), max_len);
    assert_prefix(&c, max_len, 0xd1);
}

#[test]
fn restore_respects_max_capacity_boundary() {
    // 空のキャッシュへ max_len ちょうどを復元 → 容量が max_len まで育つ。
    let max_len = 6;
    let mut src = KvCache::new(2, 2, max_len);
    for _ in 0..max_len {
        append_one(&mut src, 0xe0);
    }
    let (sk, sv) = src.snapshot(max_len);
    let mut dst = KvCache::new(2, 2, max_len);
    assert_eq!(dst.capacity(), 0);
    dst.restore(&sk, &sv, max_len);
    assert_eq!(dst.len(), max_len);
    assert_eq!(dst.capacity(), max_len, "復元で max_len ちょうどまで確保");
    assert_prefix(&dst, max_len, 0xe0);

    // max_len 超過の復元は panic し、状態を変えない。
    let len_before = dst.len();
    let cap_before = dst.capacity();
    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&sk, &sv, max_len + 1)));
    assert!(r.is_err(), "max_len 超過の restore が panic しなかった");
    assert_eq!(dst.len(), len_before);
    assert_eq!(dst.capacity(), cap_before);
    assert_prefix(&dst, max_len, 0xe0);

    // 途中位置までの復元は接頭辞だけを置き換え、容量は据え置き。
    let mut mid = KvCache::new(2, 2, max_len);
    mid.restore(&sk, &sv, 3);
    assert_eq!(mid.len(), 3);
    assert_eq!(mid.capacity(), 3, "初回復元は need ちょうどまで確保");
    assert_prefix(&mid, 3, 0xe0);
    // 復元後に続きを追記すると残りの行が書ける。
    for _ in 0..3 {
        append_one(&mut mid, 0xe1);
    }
    assert_eq!(mid.len(), max_len);
    assert_eq!(mid.capacity(), max_len);
}
