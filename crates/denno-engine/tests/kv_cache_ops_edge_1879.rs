//! task 1879: `denno_engine::kv_cache` の公開 API 境界テスト。
//!
//! 対象は `KvCache` の公開 API のみ (new / kv_bufs / kv_bufs_ref / k_buf /
//! v_buf / advance / truncate / reset / snapshot / restore / capacity など)。
//! - 複数層への追記を容量ちょうどまで行い、逐次読みが層ごとに独立して
//!   ビット一致することを確認する。
//! - truncate を 0 / 中間 / 現在長で行い、reset 後の別エピソード再利用で
//!   stale 値が読まれないことを確認する。
//! - 境界形状 (1 層 / 1 KV head / 奇数 head_dim / max_ctx=1) と容量超過の
//!   拒否 (状態不変) を確認する。
//! - -0.0・非正規化数・inf・quiet NaN を含む f32 のビット一致保存を確認する。
//!
//! CPU-only・外部モデル不要・合成した小さな次元のみ。

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::kv_cache::KvCache;

/// テスト用の f32 ビット列。特殊値 (符号付きゼロ・非正規化・inf・quiet NaN)
/// を周期的に混ぜ、残りは layer / row / 列 / salt で変化させる。
fn value_bits(layer: usize, row: usize, i: usize, salt: u32) -> u32 {
    let j = (layer << 20) ^ (row << 10) ^ i;
    match j % 10 {
        0 => 0x8000_0000,                        // -0.0
        1 => 0x0000_0001,                        // 最小の正の非正規化数
        2 => 0x007f_ffff,                        // 最大の非正規化数
        3 => 0x8000_0001,                        // 負の非正規化数
        4 => 0x7f80_0000,                        // +inf
        5 => 0xff80_0000,                        // -inf
        6 => 0x7fc0_0000 | (salt & 0x003f_ffff), // quiet NaN (payload 付き)
        7 => 0x3f80_0000u32.wrapping_add(salt).wrapping_add(j as u32),
        _ => 0x4000_0000u32.wrapping_add((j as u32).wrapping_mul(0x0001_0001)) ^ salt,
    }
}

fn expected_row(layer: usize, row: usize, dim: usize, salt: u32) -> (Vec<u32>, Vec<u32>) {
    let k = (0..dim).map(|i| value_bits(layer, row, i, salt)).collect();
    let v = (0..dim)
        .map(|i| value_bits(layer ^ 0x5a, row, i, salt ^ 0x1111))
        .collect();
    (k, v)
}

/// 1 トークン分を全層に書き、`advance(1)` する (実際の prefill/decode と同じ順)。
fn append_one(c: &mut KvCache, salt: u32) {
    let dim = c.kv_dim();
    let row = c.len();
    for layer in 0..c.n_layers() {
        let (kb, vb) = c.kv_bufs(layer, 1);
        for i in 0..dim {
            kb[row * dim + i] = f32::from_bits(value_bits(layer, row, i, salt));
            vb[row * dim + i] = f32::from_bits(value_bits(layer ^ 0x5a, row, i, salt ^ 0x1111));
        }
    }
    c.advance(1);
}

/// `rows` トークン分をまとめて全層に書き、`advance(rows)` する。
fn fill_rows(c: &mut KvCache, rows: usize, salt: u32) {
    let dim = c.kv_dim();
    let start = c.len();
    for layer in 0..c.n_layers() {
        let (kb, vb) = c.kv_bufs(layer, rows);
        for r in 0..rows {
            let row = start + r;
            for i in 0..dim {
                kb[row * dim + i] = f32::from_bits(value_bits(layer, row, i, salt));
                vb[row * dim + i] = f32::from_bits(value_bits(layer ^ 0x5a, row, i, salt ^ 0x1111));
            }
        }
    }
    c.advance(rows);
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

/// 層ごとに 0..up_to 行が期待ビット列と一致することを確認する。
fn assert_rows(c: &KvCache, salt: u32, up_to: usize) {
    for layer in 0..c.n_layers() {
        for row in 0..up_to {
            assert_eq!(
                row_bits(c, layer, row),
                expected_row(layer, row, c.kv_dim(), salt),
                "layer {layer} row {row} が期待値と違う"
            );
        }
    }
}

#[test]
fn multi_layer_append_to_exact_capacity_and_sequential_reads() {
    let layers = 4;
    let dim = 3;
    let max_len = 6;
    let mut c = KvCache::new(layers, dim, max_len);
    assert_eq!(c.capacity(), 0, "初期確保は 0");
    assert_eq!(c.bytes_per_token(), layers * dim * 2 * 4);

    // 倍々成長: need.max(cap*2) を max_len で頭切り。
    let expected_caps = [1usize, 2, 4, 4, 6, 6];
    for (n, expected_cap) in expected_caps.iter().enumerate() {
        append_one(&mut c, 0x100);
        assert_eq!(c.len(), n + 1, "追記後の len");
        assert_eq!(c.capacity(), *expected_cap, "追記 {} 回目の容量", n + 1);
        // 逐次読み: 書いた行が全層でビット一致のまま残る。
        assert_rows(&c, 0x100, n + 1);
        for layer in 0..layers {
            let (k, v) = c.kv_bufs_ref(layer);
            assert_eq!(k.len(), c.capacity() * dim, "layer {layer} K 長");
            assert_eq!(v.len(), c.capacity() * dim, "layer {layer} V 長");
        }
    }

    // 容量ちょうど = max_len に到達している。
    assert_eq!(c.len(), max_len);
    assert_eq!(c.capacity(), max_len);
    assert_eq!(c.capacity(), c.max_len());

    // n=0 のバッファ取得は成長もデータ変更もしない。
    let before = row_bits(&c, 0, 0);
    for layer in 0..layers {
        let _ = c.kv_bufs(layer, 0);
    }
    assert_eq!(c.capacity(), max_len);
    assert_eq!(row_bits(&c, 0, 0), before);

    // k_buf / v_buf は全容量のビューを返す。
    assert_eq!(c.k_buf(0, 0).len(), max_len * dim);
    assert_eq!(c.v_buf(0, 0).len(), max_len * dim);
    assert_rows(&c, 0x100, max_len);
}

#[test]
fn truncate_to_zero_mid_and_current_len() {
    let mut c = KvCache::new(2, 4, 8);
    let salt = 0x200;
    fill_rows(&mut c, 5, salt);
    let cap = c.capacity();
    let epoch = c.epoch();
    assert_eq!(c.len(), 5);

    // 現在長への truncate は no-op。
    c.truncate(5);
    assert_eq!(c.len(), 5);
    assert_eq!(c.epoch(), epoch, "truncate は epoch を進めない");
    assert_rows(&c, salt, 5);

    // 中間まで縮める。先頭行はビット一致のまま、容量は保持。
    c.truncate(2);
    assert_eq!(c.len(), 2);
    assert_eq!(c.capacity(), cap);
    assert_eq!(c.epoch(), epoch);
    assert_rows(&c, salt, 2);

    // 縮めた位置から追記すると新しい値で上書きされる (stale を読まない)。
    append_one(&mut c, 0x201);
    assert_eq!(c.len(), 3);
    assert_eq!(
        row_bits(&c, 0, 2),
        expected_row(0, 2, c.kv_dim(), 0x201),
        "追記行が新しい値になっていない"
    );
    assert_ne!(
        row_bits(&c, 0, 2),
        expected_row(0, 2, c.kv_dim(), salt),
        "追記行に旧エピソードの値が残っている"
    );
    assert_rows(&c, salt, 2);

    // 0 まで縮める → 空。snapshot(0) は層数ぶんの空ベクタ。
    c.truncate(0);
    assert!(c.is_empty());
    assert_eq!(c.len(), 0);
    assert_eq!(c.capacity(), cap, "truncate は容量を解放しない");
    let (sk, sv) = c.snapshot(0);
    assert_eq!(sk.len(), 2);
    assert_eq!(sv.len(), 2);
    assert!(sk.iter().all(Vec::is_empty));
    assert!(sv.iter().all(Vec::is_empty));

    // 空から再利用できる。
    append_one(&mut c, 0x202);
    assert_eq!(c.len(), 1);
    assert_eq!(row_bits(&c, 1, 0), expected_row(1, 0, c.kv_dim(), 0x202));
}

#[test]
fn reset_and_reuse_across_episodes_has_no_stale_leakage() {
    let mut c = KvCache::new(3, 2, 8);
    fill_rows(&mut c, 5, 0x300);
    let epoch0 = c.epoch();
    let cap = c.capacity();
    let old: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_layers())
        .map(|layer| row_bits(&c, layer, 1))
        .collect();

    c.reset();
    assert_eq!(c.len(), 0);
    assert!(c.is_empty());
    assert_eq!(c.epoch(), epoch0 + 1, "reset は epoch を進める");
    assert_eq!(c.capacity(), cap, "reset は容量を保持する (再確保しない)");

    // 別エピソード (短い) を同じキャッシュに書く。
    fill_rows(&mut c, 2, 0x301);
    assert_eq!(c.len(), 2);
    assert_eq!(c.capacity(), cap, "再利用時に再確保していない");
    assert_rows(&c, 0x301, 2);

    // 旧エピソードの値がどこかで読めていないこと (全層・全行で比較)。
    let new: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_layers())
        .map(|layer| row_bits(&c, layer, 1))
        .collect();
    assert_ne!(old, new, "新エピソードの行が旧エピソードと同一");

    // 3 行目まで伸ばしても、その行は新エピソードの値で書かれる。
    append_one(&mut c, 0x301);
    assert_eq!(c.len(), 3);
    assert_rows(&c, 0x301, 3);

    // snapshot は使用中の先頭 len 行だけを返す。
    let (sk, sv) = c.snapshot(c.len());
    assert_eq!(sk[0].len(), 3 * 2);
    assert_eq!(sv[0].len(), 3 * 2);
}

#[test]
fn boundary_geometries_single_layer_single_head_and_odd_head_dim() {
    // 1 層・1 KV head (kv_dim = head_dim = 64)。
    let mut one = KvCache::new(1, 64, 2);
    fill_rows(&mut one, 2, 0x400);
    assert_eq!(one.n_layers(), 1);
    assert_eq!(one.len(), 2);
    assert_eq!(one.capacity(), 2);
    assert_eq!(one.bytes_per_token(), 64 * 2 * 4);
    assert_eq!(one.kv_bufs_ref(0).0.len(), 2 * 64);
    assert_rows(&one, 0x400, 2);

    // 奇数 head_dim (kv_dim = 5) でも行境界がずれない。
    let mut odd = KvCache::new(2, 5, 3);
    fill_rows(&mut odd, 3, 0x401);
    assert_eq!(odd.capacity(), 3);
    assert_eq!(odd.k_buf(0, 0).len(), 3 * 5, "奇数 dim のバッファ長");
    assert_eq!(odd.v_buf(1, 0).len(), 3 * 5);
    assert_rows(&odd, 0x401, 3);
    let (sk, sv) = odd.snapshot(3);
    assert_eq!(sk[0].len(), 3 * 5);
    assert_eq!(sv[0].len(), 3 * 5);

    // 退化形状 kv_dim = 1 でも 1 要素/行で保持される。
    let mut unit = KvCache::new(1, 1, 4);
    fill_rows(&mut unit, 4, 0x402);
    assert_eq!(unit.capacity(), 4);
    assert_rows(&unit, 0x402, 4);
    assert_eq!(unit.snapshot(4).0[0].len(), 4);
}

#[test]
fn max_ctx_one_allows_exactly_one_token() {
    let mut c = KvCache::new(2, 3, 1);
    assert_eq!(c.max_len(), 1);
    assert_eq!(c.capacity(), 0);

    append_one(&mut c, 0x500);
    assert_eq!(c.len(), 1);
    assert_eq!(c.capacity(), 1, "max_ctx=1 で容量は 1");
    assert_eq!(c.bytes_per_token(), 2 * 3 * 2 * 4);
    assert_rows(&c, 0x500, 1);

    // 現在長 1 への truncate と 0 への truncate はどちらも許される。
    c.truncate(1);
    assert_eq!(c.len(), 1);
    c.truncate(0);
    assert!(c.is_empty());
    assert_eq!(c.capacity(), 1);

    // 同じ 1 行を別エピソードで上書きできる。
    append_one(&mut c, 0x501);
    assert_eq!(c.len(), 1);
    assert_eq!(row_bits(&c, 0, 0), expected_row(0, 0, 3, 0x501));
    assert_eq!(c.epoch(), 0, "append は epoch を進めない");
}

#[test]
fn out_of_capacity_is_rejected_without_mutating_state() {
    let mut c = KvCache::new(2, 2, 4);
    fill_rows(&mut c, 3, 0x600);
    let cap = c.capacity();
    let epoch = c.epoch();
    let before: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_layers())
        .map(|layer| row_bits(&c, layer, 0))
        .collect();
    assert_eq!(c.len(), 3);

    // len + n > max_len の kv_bufs は panic し、状態を変えない。
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = c.kv_bufs(0, 2);
    }));
    assert!(r.is_err(), "容量超過の kv_bufs が panic しなかった");
    assert_eq!(c.len(), 3);
    assert_eq!(c.capacity(), cap);
    assert_eq!(c.epoch(), epoch);
    let after: Vec<(Vec<u32>, Vec<u32>)> = (0..c.n_layers())
        .map(|layer| row_bits(&c, layer, 0))
        .collect();
    assert_eq!(before, after, "失敗した kv_bufs がデータを書き換えた");

    // 容量超過の advance も同様。
    let r = catch_unwind(AssertUnwindSafe(|| c.advance(2)));
    assert!(r.is_err(), "容量超過の advance が panic しなかった");
    assert_eq!(c.len(), 3);
    assert_eq!(c.capacity(), cap);

    // 現在長を超える truncate も拒否される。
    let r = catch_unwind(AssertUnwindSafe(|| c.truncate(4)));
    assert!(r.is_err(), "len 超過の truncate が panic しなかった");
    assert_eq!(c.len(), 3);

    // ちょうど max_len は許される境界。
    let _ = c.kv_bufs(0, 1);
    assert_eq!(c.capacity(), 4);
    c.advance(1);
    assert_eq!(c.len(), 4);
    assert_eq!(c.len(), c.max_len());

    // 満杯後の 1 トークン追記は拒否される。
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _ = c.k_buf(0, 1);
    }));
    assert!(r.is_err(), "満杯後の k_buf が panic しなかった");
    assert_eq!(c.len(), 4);
}

#[test]
#[should_panic(expected = "KV cache overflow")]
fn kv_bufs_beyond_max_len_panics() {
    let mut c = KvCache::new(1, 4, 4);
    let _ = c.kv_bufs(0, 5);
}

#[test]
#[should_panic(expected = "KV cache overflow")]
fn advance_beyond_max_len_panics() {
    let mut c = KvCache::new(1, 4, 3);
    c.advance(2);
    c.advance(2); // 2 + 2 > 3
}

#[test]
#[should_panic(expected = "KV cache truncate")]
fn truncate_beyond_len_panics() {
    let mut c = KvCache::new(1, 4, 8);
    c.advance(2);
    c.truncate(3);
}

#[test]
fn special_float_bits_survive_append_truncate_and_restore() {
    let layers = 2;
    let dim = 8;
    let max_len = 4;
    let mut c = KvCache::new(layers, dim, max_len);
    let salt = 0x700;
    fill_rows(&mut c, max_len, salt);
    assert_eq!(c.len(), max_len);
    assert_eq!(c.capacity(), max_len);

    // 全要素がビット一致 (-0.0 / 非正規化 / inf / quiet NaN を含む)。
    assert_rows(&c, salt, max_len);
    let (k0, v0) = c.kv_bufs_ref(0);
    assert_eq!(k0[0].to_bits(), 0x8000_0000, "先頭は -0.0");
    assert!(k0[0].is_sign_negative(), "-0.0 の符号が落ちた");
    assert_eq!(k0[1].to_bits(), 0x0000_0001, "最小非正規化数");
    assert_eq!(k0[2].to_bits(), 0x007f_ffff, "最大非正規化数");
    assert_eq!(k0[3].to_bits(), 0x8000_0001, "負の非正規化数");
    assert_eq!(k0[4].to_bits(), 0x7f80_0000, "+inf");
    assert_eq!(k0[5].to_bits(), 0xff80_0000, "-inf");
    assert_eq!(
        k0[6].to_bits(),
        0x7fc0_0000 | (salt & 0x003f_ffff),
        "NaN payload"
    );
    assert!(k0[6].is_nan());
    // V 側も同じビット列生成器を通っている。
    assert_eq!(v0[0].to_bits(), value_bits(0 ^ 0x5a, 0, 0, salt ^ 0x1111));

    // snapshot → restore でビット一致のまま別キャッシュへ移せる。
    let (sk, sv) = c.snapshot(max_len);
    let mut dst = KvCache::new(layers, dim, max_len);
    dst.restore(&sk, &sv, max_len);
    assert_eq!(dst.len(), max_len);
    assert_rows(&dst, salt, max_len);

    // truncate は先頭行を保存する (データを壊さない)。
    c.truncate(2);
    assert_eq!(c.len(), 2);
    assert_rows(&c, salt, 2);
    let (sk2, _) = c.snapshot(2);
    let sk2_bits: Vec<u32> = sk2[0].iter().map(|x| x.to_bits()).collect();
    assert_eq!(sk2_bits[..dim], expected_row(0, 0, dim, salt).0[..]);
    assert_eq!(sk2[0].len(), 2 * dim);
}
