//! P3262: ハイブリッド層 (full attention + GDN/SSM) の KV 長と SSM 状態位置の
//! 整合監査 (CPU 専用・合成小次元・外部モデルなし)。
//!
//! 固定する不変条件:
//! 1. 層マスクは層 index に固定される。GDN スロットを持つ層は KV バッファを
//!    持たず (`kv_bufs_ref` が空)、`snapshot` はその層だけ空ベクタを返す。
//!    `gdn_snapshot` は層 index 順で、1 つもずれない。
//! 2. スナップショット/復元は「KV 行 [0..n) と GDN 状態 = 位置 n」を常に
//!    ペアで扱う。`restore` に層マスクと食い違うスナップショット (GDN 層に
//!    KV データ / full 層に空) を渡すと panic し、復元先は無変更。
//! 3. 巻き戻し (rollback) は再帰モデルでは不可。`truncate` は GDN スロットを
//!    持つキャッシュで len を縮めようとすると panic する (SSM 状態は位置
//!    スライスできず、KV 行だけ縮めると状態位置と食い違うため)。
//!    KV のみのキャッシュの rollback は従来どおり動く (既定経路は不変)。
//! 4. `gdn_restore` は全層を検証してからコピーする (後方層の形状不一致で
//!    先行層だけ復元された半端な状態を残さない)。
//! 5. 途中位置での capture → restore → 継続は中断なしの forward と f32
//!    ビット一致。SSM 位置だけを 1 トークンずらすと継続が変わる (= テストが
//!    状態位置を実際に見ている)。
//! 6. ディスクスナップショット (`encode` / `load`) も層マスクが違う復元先を
//!    拒否し、復元先を変更しない。
//!
//! 監査結果: 実装に数値経路のバグは見つからなかった。API に 2 つの穴
//! (再帰キャッシュの `truncate` が素通り / `gdn_restore` の部分復元) が
//! あったので塞いだ。既定のビット一致経路は変更しない。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{encode, load, SnapshotError};
use denno_engine::model::Model;
use denno_engine::prefix_cache::PrefixCache;
use denno_engine::testutil::RecurStateModel;

// ---- 補助 ------------------------------------------------------------------

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// GDN スロット全体を層 index 付きでビット列にする (`None` = full attention 層)。
fn gdn_bits(c: &KvCache) -> Vec<Option<(Vec<u32>, Vec<u32>)>> {
    c.gdn_snapshot()
        .iter()
        .map(|o| o.as_ref().map(|(conv, ssm)| (bits(conv), bits(ssm))))
        .collect()
}

/// 全 GDN スロットが +0.0 のままか (未復元の確認)。
fn gdn_all_zero(c: &KvCache) -> bool {
    c.gdn_snapshot().iter().all(|o| match o {
        None => true,
        Some((conv, ssm)) => conv.iter().chain(ssm.iter()).all(|x| x.to_bits() == 0),
    })
}

/// KV 層の行 `row` を `salt` から決まる値で埋める (層ごとに違う値)。
fn fill_row(c: &mut KvCache, layer: usize, row: usize, salt: f32) {
    let dim = c.kv_dim();
    let (k, v) = c.kv_bufs(layer, row + 1);
    for d in 0..dim {
        k[row * dim + d] = salt + (layer as f32) * 0.5 + d as f32 * 0.25;
        v[row * dim + d] = -salt - (layer as f32) * 0.5 - d as f32 * 0.25;
    }
}

fn row_bits(c: &KvCache, layer: usize, row: usize) -> Vec<u32> {
    let dim = c.kv_dim();
    let (k, _) = c.kv_bufs_ref(layer);
    bits(&k[row * dim..(row + 1) * dim])
}

/// 6 層のうち 1,3,5 が GDN スロット (3:1 インターバルの後ろ寄り)。
fn hybrid_cache(kv_dim: usize, max_len: usize) -> KvCache {
    let mut c = KvCache::new(6, kv_dim, max_len);
    for l in [1usize, 3, 5] {
        c.attach_gdn_slot(l, 2, 3);
    }
    c
}

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_hybrid_align_3262_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("一時ディレクトリを作れない");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---- 1. 層マスクと層 index ------------------------------------------------

#[test]
fn hybrid_mask_is_layer_indexed_and_kv_buffers_skip_gdn_layers() {
    let kv_dim = 4;
    let mut c = hybrid_cache(kv_dim, 16);
    for l in 0..6 {
        let expect_gdn = l % 2 == 1;
        assert_eq!(
            c.has_gdn_slot(l),
            expect_gdn,
            "層 {l} の GDN マスクが層 index とずれている"
        );
        assert_eq!(c.gdn_slot_len(l), expect_gdn.then_some((2, 3)));
        assert_eq!(
            c.gdn_state_mut(l).is_some(),
            expect_gdn,
            "層 {l} の状態スロット有無がマスクとずれている"
        );
    }

    // 1 行書くと全 KV 層の容量が伸びるが、GDN 層の K/V は空のまま。
    fill_row(&mut c, 0, 0, 1.0);
    c.advance(1);
    assert_eq!(c.capacity(), 1);
    for l in 0..6 {
        let (k, v) = c.kv_bufs_ref(l);
        if c.has_gdn_slot(l) {
            assert!(
                k.is_empty() && v.is_empty(),
                "GDN 層 {l} に KV バッファが確保された (mask 破れ)"
            );
        } else {
            assert_eq!(k.len(), kv_dim, "KV 層 {l} の確保長が違う");
            assert_eq!(v.len(), kv_dim);
        }
    }

    // bytes_per_token は KV 層だけを数える (GDN 層は KV 非保持)。
    let kv_layers = (0..6).filter(|&l| !c.has_gdn_slot(l)).count();
    assert_eq!(kv_layers, 3);
    assert_eq!(c.bytes_per_token(), kv_layers * kv_dim * 2 * 4);
}

#[test]
fn snapshot_marks_gdn_layers_empty_and_kv_layers_full() {
    let kv_dim = 3;
    let mut c = hybrid_cache(kv_dim, 8);
    for row in 0..4 {
        for l in [0usize, 2, 4] {
            fill_row(&mut c, l, row, 10.0 + row as f32);
        }
    }
    c.advance(4);

    let (sk, sv) = c.snapshot(4);
    assert_eq!(sk.len(), 6);
    assert_eq!(sv.len(), 6);
    for l in 0..6 {
        if c.has_gdn_slot(l) {
            assert!(
                sk[l].is_empty(),
                "GDN 層 {l} の K スナップショットが空でない"
            );
            assert!(
                sv[l].is_empty(),
                "GDN 層 {l} の V スナップショットが空でない"
            );
        } else {
            assert_eq!(sk[l].len(), 4 * kv_dim, "KV 層 {l} の行長が違う");
            assert_eq!(sv[l].len(), 4 * kv_dim);
            for row in 0..4 {
                assert_eq!(
                    bits(&sk[l][row * kv_dim..(row + 1) * kv_dim]),
                    row_bits(&c, l, row),
                    "KV 層 {l} 行 {row} のスナップショットがビット一致しない"
                );
            }
        }
    }
}

#[test]
fn gdn_snapshot_roundtrip_is_layer_indexed_and_bit_exact() {
    let mut c = hybrid_cache(2, 8);
    for l in [1usize, 3, 5] {
        let (conv, ssm) = c.gdn_state_mut(l).unwrap();
        for (i, x) in conv.iter_mut().enumerate() {
            *x = (l as f32) * 100.0 + i as f32;
        }
        for (i, x) in ssm.iter_mut().enumerate() {
            *x = -((l as f32) * 10.0 + i as f32);
        }
    }
    let snap = c.gdn_snapshot();
    assert_eq!(snap.len(), 6);
    for l in 0..6 {
        if c.has_gdn_slot(l) {
            let (conv, ssm) = snap[l].as_ref().expect("GDN 層の状態が None");
            assert_eq!(conv.len(), 2);
            assert_eq!(ssm.len(), 3);
            assert_eq!(
                conv[0],
                (l as f32) * 100.0,
                "層 {l} の状態が別層の値になっている (index ずれ)"
            );
        } else {
            assert!(snap[l].is_none(), "full 層 {l} に GDN 状態が入っている");
        }
    }

    // 別キャッシュへ復元しても層 index は動かない (ビット一致)。
    let mut d = hybrid_cache(2, 8);
    d.gdn_restore(&snap);
    assert_eq!(gdn_bits(&c), gdn_bits(&d));
}

// ---- 2. 復元時のマスク検査 (失敗時は復元先を変えない) ----------------------

#[test]
fn restore_rejects_kv_data_on_gdn_layer_without_mutation() {
    let mut src = hybrid_cache(2, 8);
    for row in 0..3 {
        for l in [0usize, 2, 4] {
            fill_row(&mut src, l, row, 1.0);
        }
    }
    src.advance(3);
    let (mut sk, sv) = src.snapshot(3);
    // マスクを食い違わせる: GDN 層 (index 1) に KV データを置く。
    sk[1] = sk[0].clone();

    let mut dst = hybrid_cache(2, 8);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dst.restore(&sk, &sv, 3);
    }));
    assert!(r.is_err(), "GDN 層に KV データを渡した復元が通った");
    assert_eq!(dst.len(), 0, "失敗した復元で len が進んだ");
    assert!(dst.capacity() == 0, "失敗した復元で容量が確保された");
    assert!(gdn_all_zero(&dst), "失敗した復元が状態を書いた");
}

#[test]
fn restore_rejects_empty_layer_on_full_attn_without_mutation() {
    let mut src = hybrid_cache(2, 8);
    for row in 0..3 {
        for l in [0usize, 2, 4] {
            fill_row(&mut src, l, row, 2.0);
        }
    }
    src.advance(3);
    let (sk, mut sv) = src.snapshot(3);
    // マスクを食い違わせる: full 層 (index 0) を空にする。
    sv[0] = Vec::new();

    let mut dst = hybrid_cache(2, 8);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dst.restore(&sk, &sv, 3);
    }));
    assert!(r.is_err(), "full 層が空のスナップショットが通った");
    assert_eq!(dst.len(), 0);
    assert!(dst.capacity() == 0);
}

// ---- 3. 巻き戻し (rollback) の不変条件 ------------------------------------

#[test]
#[should_panic(expected = "GDN 状態スロットを持つキャッシュは巻き戻せない")]
fn truncate_rejects_rollback_on_recurrent_cache() {
    let mut c = hybrid_cache(2, 8);
    fill_row(&mut c, 0, 0, 1.0);
    fill_row(&mut c, 0, 1, 1.0);
    c.advance(2);
    // SSM 状態は位置 2 のもの。ここで KV 行だけ 1 に縮めると状態位置がずれる。
    c.truncate(1);
}

#[test]
fn truncate_to_current_len_is_allowed_on_recurrent_cache() {
    let mut c = hybrid_cache(2, 8);
    fill_row(&mut c, 0, 0, 1.0);
    c.advance(1);
    let epoch = c.epoch();
    let before = row_bits(&c, 0, 0);
    c.truncate(1); // no-op
    assert_eq!(c.len(), 1);
    assert_eq!(c.epoch(), epoch);
    assert_eq!(row_bits(&c, 0, 0), before);
}

#[test]
fn truncate_kv_only_cache_rollback_still_works() {
    // 既定経路 (非再帰モデル) の rollback は従来どおり。先頭行は保存される。
    let mut c = KvCache::new(2, 2, 16);
    for row in 0..5 {
        fill_row(&mut c, 0, row, 3.0);
    }
    c.advance(5);
    let before: Vec<Vec<u32>> = (0..3).map(|r| row_bits(&c, 0, r)).collect();
    c.truncate(3);
    assert_eq!(c.len(), 3);
    for (r, want) in before.iter().enumerate() {
        assert_eq!(&row_bits(&c, 0, r), want, "truncate が先頭行を壊した");
    }
}

// ---- 4. gdn_restore の原子性 ----------------------------------------------

#[test]
fn gdn_restore_is_atomic_on_late_shape_mismatch() {
    let mut c = KvCache::new(3, 2, 8);
    c.attach_gdn_slot(0, 2, 3);
    c.attach_gdn_slot(2, 2, 3);
    for l in [0usize, 2] {
        let (conv, ssm) = c.gdn_state_mut(l).unwrap();
        conv.fill(7.0);
        ssm.fill(8.0);
    }
    let before = gdn_bits(&c);

    // 層 0 は正しいが層 2 の ssm 長が違う → 全体を拒否し、層 0 も変えない。
    let states = vec![
        Some((vec![1.0, 2.0], vec![3.0, 4.0, 5.0])),
        None,
        Some((vec![1.0, 2.0], vec![3.0, 4.0])),
    ];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        c.gdn_restore(&states);
    }));
    assert!(r.is_err(), "形状不一致の gdn_restore が通った");
    assert_eq!(
        gdn_bits(&c),
        before,
        "失敗した gdn_restore が先行層だけ書き換えた (部分復元)"
    );
}

// ---- 5. 位置整合 (capture → restore → 継続) -------------------------------

#[test]
fn capture_restore_keeps_kv_len_and_ssm_position_aligned() {
    let mut m = RecurStateModel;
    let toks: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
    let cont: Vec<u32> = vec![5];

    // 基準: 途中で止めずに最後まで流す。
    let mut c_full = m.new_cache();
    let l_full = m.forward(&toks, &mut c_full).expect("forward");
    assert_eq!(c_full.len(), toks.len());
    let l_next = m.forward(&cont, &mut c_full).expect("forward");

    // 位置 5 で capture (KV 行 [0..5) + その位置の SSM 状態)。
    let mut c_a = m.new_cache();
    m.forward(&toks[..5], &mut c_a).expect("forward");
    assert_eq!(c_a.len(), 5, "prefill 後の KV 長がトークン数と違う");
    assert_eq!(
        c_a.gdn_snapshot().iter().filter(|s| s.is_some()).count(),
        1,
        "GDN スロットが 1 層だけのはず"
    );
    let (k, v) = c_a.snapshot(5);
    let g = c_a.gdn_snapshot();

    // restore: KV 長 5 と SSM 位置 5 をペアで戻す。
    let mut c_b = m.new_cache();
    c_b.gdn_restore(&g);
    c_b.restore(&k, &v, 5);
    assert_eq!(
        c_b.len(),
        5,
        "restore 後の KV 長がスナップショット位置と違う"
    );
    assert_eq!(gdn_bits(&c_a), gdn_bits(&c_b), "SSM 状態がビット一致しない");

    // 継続 (残り 3 トークン + 次トークン) が中断なしとビット一致。
    let l_tail = m.forward(&toks[5..], &mut c_b).expect("forward");
    assert_eq!(bits(&l_tail), bits(&l_full), "途中復元後の継続が不一致");
    let l_next_b = m.forward(&cont, &mut c_b).expect("forward");
    assert_eq!(
        bits(&l_next_b),
        bits(&l_next),
        "1 トークン先の logits が不一致"
    );
    assert_eq!(c_b.len(), c_full.len());
    assert_eq!(gdn_bits(&c_b), gdn_bits(&c_full), "最終状態が不一致");
}

#[test]
fn misaligned_ssm_position_changes_continuation() {
    // 負のコントロール: KV 長 5 に対して SSM 位置 4 の状態を戻すと継続が変わる。
    let mut m = RecurStateModel;
    let toks: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];

    let mut c_full = m.new_cache();
    let l_full = m.forward(&toks, &mut c_full).expect("forward");

    let mut c5 = m.new_cache();
    m.forward(&toks[..5], &mut c5).expect("forward");
    let (k, v) = c5.snapshot(5);

    let mut c4 = m.new_cache();
    m.forward(&toks[..4], &mut c4).expect("forward");
    let g4 = c4.gdn_snapshot();

    let mut c_bad = m.new_cache();
    c_bad.gdn_restore(&g4); // 位置 4 の状態
    c_bad.restore(&k, &v, 5); // 位置 5 の KV
    assert_eq!(c_bad.len(), 5);
    let l_tail = m.forward(&toks[5..], &mut c_bad).expect("forward");
    assert_ne!(
        bits(&l_tail),
        bits(&l_full),
        "SSM 位置を 1 トークンずらしても出力が同じ (テストが状態位置を見ていない)"
    );
}

// ---- 6. ディスクスナップショットの層マスク検査 ----------------------------

#[test]
fn kv_snapshot_rejects_gdn_mask_drift_without_mutation() {
    // 復元元: 層 0 = GDN、層 1 = KV (index を入れ替えたハイブリッド)。
    let mut src = KvCache::new(2, 4, 32);
    src.attach_gdn_slot(0, 2, 1);
    for row in 0..3 {
        fill_row(&mut src, 1, row, 4.0);
    }
    {
        let (conv, ssm) = src.gdn_state_mut(0).unwrap();
        conv.copy_from_slice(&[0.5, -0.25]);
        ssm[0] = 1.75;
    }
    src.advance(3);
    let prompt: Vec<u32> = vec![11, 12, 13];
    let fp = 0x3262_0000_0000_0001u64;
    let bytes = encode(&src, 3, fp, &prompt).expect("encode");

    let dir = TempDir::new("mask");
    let path = dir.path().join("snap.kvsnap");
    fs::write(&path, &bytes).expect("write");

    // 復元先: 同じ層数・kv_dim だが GDN スロットが層 1 (マスクが違う)。
    let mut dst = KvCache::new(2, 4, 32);
    dst.attach_gdn_slot(1, 2, 1);
    let err = load(&mut dst, &path, fp, &prompt).expect_err("マスク違いの復元が通った");
    assert!(
        matches!(err, SnapshotError::ShapeMismatch(_)),
        "期待は ShapeMismatch、実際は {err:?}"
    );
    assert_eq!(dst.len(), 0, "失敗した load が len を進めた");
    assert!(gdn_all_zero(&dst), "失敗した load が状態を書いた");
    let (k, _) = dst.kv_bufs_ref(0);
    assert!(k.is_empty(), "失敗した load が KV を確保した");

    // 正のコントロール: 同じマスクの復元先なら通り、位置と状態が揃う。
    let mut ok = KvCache::new(2, 4, 32);
    ok.attach_gdn_slot(0, 2, 1);
    load(&mut ok, &path, fp, &prompt).expect("同マスクの復元が失敗した");
    assert_eq!(ok.len(), 3);
    assert_eq!(gdn_bits(&ok), gdn_bits(&src));
    for row in 0..3 {
        assert_eq!(row_bits(&ok, 1, row), row_bits(&src, 1, row));
    }
}

// ---- 7. prefix cache の位置境界 ------------------------------------------

#[test]
fn prefix_restore_requires_prompt_boundary_for_recurrent_entries() {
    let mut src = KvCache::new(2, 4, 32);
    src.attach_gdn_slot(1, 2, 1);
    for row in 0..4 {
        fill_row(&mut src, 0, row, 9.0);
    }
    {
        let (conv, ssm) = src.gdn_state_mut(1).unwrap();
        conv.copy_from_slice(&[1.0, 2.0]);
        ssm[0] = 3.0;
    }
    src.advance(4);
    let (k, v) = src.snapshot(4);
    let prompt: Vec<u32> = vec![21, 22, 23, 24];

    let mut pc = PrefixCache::new(10_000, src.bytes_per_token().max(1));
    pc.insert_snapshot(prompt.clone(), k, v, 4, Some(src.gdn_snapshot()));

    // prompt 全長 (状態の取得位置) より手前への復元は拒否し、復元先を変えない。
    let mut dst = KvCache::new(2, 4, 32);
    dst.attach_gdn_slot(1, 2, 1);
    assert!(
        !pc.restore_into(0, 2, &mut dst),
        "状態位置でない 2 トークンへの復元が通った"
    );
    assert_eq!(dst.len(), 0);
    assert!(gdn_all_zero(&dst), "失敗した復元が状態を書いた");

    // prompt 境界なら KV と状態がペアで戻る。
    assert!(pc.restore_into(0, 4, &mut dst), "境界復元が拒否された");
    assert_eq!(dst.len(), 4);
    assert_eq!(gdn_bits(&dst), gdn_bits(&src));
    for row in 0..4 {
        assert_eq!(row_bits(&dst, 0, row), row_bits(&src, 0, row));
    }
}
