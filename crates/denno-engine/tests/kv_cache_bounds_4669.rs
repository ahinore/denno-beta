//! task 4669: KV cache & snapshot truncate/restore/max_ctx boundary invariants.
//!
//! CPU-only, deterministic, synthetic dimensions only. Exercises the public
//! `KvCache` API and `kv_snapshot::encode` at the boundaries the audit calls
//! out:
//!
//! 1. `truncate(0)` / `truncate(current_len)` / `truncate(current_len + 100)`
//!    (clamp vs error, no panic on the `try_*` path, append still works).
//! 2. `reset()` reuse across sequences of different lengths without stale data
//!    bleeding into the live `[0..len)` region.
//! 3. Snapshot capture + restore at `len == 0`, `len == 1`, `len == max_len`,
//!    and rejection of mismatched layer / head dimensions without panic on the
//!    *caller* side and without corrupting the destination.
//! 4. Byte-size / length accounting with extreme dimensions: no integer
//!    overflow panic in debug or release.

use std::panic::{catch_unwind, AssertUnwindSafe};

use denno_engine::kv_cache::{KvCache, TruncateError, TruncateOutcome};
use denno_engine::kv_snapshot;

/// Write one row into every KV layer and `advance(1)`.
fn append_row(c: &mut KvCache, salt: f32) {
    let dim = c.kv_dim();
    let row = c.len();
    for layer in 0..c.n_layers() {
        let (k, v) = c.kv_bufs(layer, 1);
        for i in 0..dim {
            k[row * dim + i] = salt + (row * dim + i) as f32 * 0.5;
            v[row * dim + i] = -salt - (row * dim + i) as f32 * 0.25;
        }
    }
    c.advance(1);
}

/// Snapshot the live rows and assert the destination matches bit-for-bit.
fn assert_roundtrip(src: &KvCache, n: usize) {
    let (sk, sv) = src.snapshot(n);
    let mut dst = KvCache::new(src.n_layers(), src.kv_dim(), src.max_len());
    dst.restore(&sk, &sv, n);
    assert_eq!(dst.len(), n, "restore 後の len");
    let (dk, dv) = dst.snapshot(n);
    for layer in 0..src.n_layers() {
        let a: Vec<u32> = sk[layer].iter().map(|x| x.to_bits()).collect();
        let b: Vec<u32> = dk[layer].iter().map(|x| x.to_bits()).collect();
        assert_eq!(a, b, "K layer {layer} が bit 一致しない");
        let a: Vec<u32> = sv[layer].iter().map(|x| x.to_bits()).collect();
        let b: Vec<u32> = dv[layer].iter().map(|x| x.to_bits()).collect();
        assert_eq!(a, b, "V layer {layer} が bit 一致しない");
    }
}

#[test]
fn truncate_zero_self_and_beyond_len() {
    let mut c = KvCache::new(2, 3, 16);
    for _ in 0..5 {
        append_row(&mut c, 1.0);
    }
    assert_eq!(c.len(), 5);

    // truncate(current_len) is a no-op.
    c.truncate(5);
    assert_eq!(c.len(), 5);

    // truncate(current_len + 100): strict API clamps? No — it panics by contract,
    // but the state must be unchanged and try_truncate must clamp cleanly.
    let r = catch_unwind(AssertUnwindSafe(|| c.truncate(105)));
    assert!(r.is_err(), "truncate(current_len + 100) は panic する契約");
    assert_eq!(c.len(), 5, "panic 後に len が変わった");
    assert_eq!(
        c.try_truncate(105),
        Ok(TruncateOutcome::Clamped(5)),
        "try_truncate は現在長へクランプする"
    );
    assert_eq!(c.len(), 5, "クランプで状態が変わった");

    // truncate(0) empties, and appending afterwards works cleanly.
    c.truncate(0);
    assert_eq!(c.len(), 0);
    assert!(c.is_empty());
    append_row(&mut c, 2.0);
    assert_eq!(c.len(), 1);
    append_row(&mut c, 3.0);
    assert_eq!(c.len(), 2);
    // The two rows we just wrote are the live region.
    let (sk, _) = c.snapshot(2);
    assert_eq!(sk[0][0], 2.0);
    assert_eq!(sk[0][c.kv_dim()], 3.0 + c.kv_dim() as f32 * 0.5);
}

#[test]
fn truncate_on_gdn_cache_is_rejected_without_mutation() {
    // GDN (recurrent) state cannot be position-sliced, so shrinking truncate
    // must fail closed. Same-length truncate stays a no-op.
    let mut c = KvCache::new(2, 3, 8);
    c.attach_gdn_slot(0, 2, 3);
    c.advance(4);
    assert_eq!(c.len(), 4);

    // same length: allowed no-op even with a GDN slot.
    assert_eq!(c.try_truncate(4), Ok(TruncateOutcome::Applied(4)));
    assert_eq!(c.len(), 4);

    // shorter: rejected, state unchanged.
    assert_eq!(
        c.try_truncate(2),
        Err(TruncateError::RewindUnsupported {
            current: 4,
            requested: 2
        })
    );
    assert_eq!(c.len(), 4, "拒否後に len が変わった");

    // longer: clamped, state unchanged.
    assert_eq!(c.try_truncate(9), Ok(TruncateOutcome::Clamped(4)));
    assert_eq!(c.len(), 4);
}

#[test]
fn reset_reuse_does_not_bleed_stale_rows() {
    let mut c = KvCache::new(2, 2, 16);
    // Long episode fills 10 rows.
    for _ in 0..10 {
        append_row(&mut c, 100.0);
    }
    assert_eq!(c.len(), 10);
    let cap = c.capacity();

    // Reuse for a shorter episode. Rows [0..3) must be the *new* values, not a
    // stale prefix of the previous longer sequence.
    c.reset();
    assert_eq!(c.len(), 0);
    assert_eq!(c.capacity(), cap, "reset は容量を保持する");
    for _ in 0..3 {
        append_row(&mut c, 7.0);
    }
    assert_eq!(c.len(), 3);
    let (sk, sv) = c.snapshot(3);
    for layer in 0..c.n_layers() {
        // Every live element is finite and derived from the new salt.
        assert!(sk[layer].iter().all(|x| x.is_finite()));
        assert!(sv[layer].iter().all(|x| x.is_finite()));
        assert_eq!(sk[layer][0], 7.0, "layer {layer} 先頭行が stale");
    }
    // Only 3 rows are live; snapshot(0) after another reset is empty.
    c.reset();
    let (sk0, sv0) = c.snapshot(0);
    assert_eq!(sk0.len(), c.n_layers());
    assert!(sk0.iter().all(Vec::is_empty));
    assert!(sv0.iter().all(Vec::is_empty));
}

#[test]
fn snapshot_restore_len_zero_roundtrip() {
    // A len==0 snapshot is all-empty per layer. Restoring 0 rows must be a clean
    // no-op (len stays 0), never a panic, even for a plain KV (no GDN) cache.
    let src = KvCache::new(2, 3, 8);
    let (sk, sv) = src.snapshot(0);
    assert!(sk.iter().all(Vec::is_empty));

    let mut dst = KvCache::new(2, 3, 8);
    append_row(&mut dst, 9.0);
    dst.advance(2);
    // Restoring 0 rows resets len to 0 and copies nothing.
    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&sk, &sv, 0)));
    assert!(r.is_ok(), "len==0 の restore が panic した");
    assert_eq!(dst.len(), 0);
    // Still usable afterwards.
    append_row(&mut dst, 5.0);
    assert_eq!(dst.len(), 1);
}

#[test]
fn snapshot_restore_len_one_roundtrip() {
    let mut src = KvCache::new(3, 2, 8);
    append_row(&mut src, 1.5);
    assert_eq!(src.len(), 1);
    assert_roundtrip(&src, 1);
}

#[test]
fn snapshot_restore_max_ctx_roundtrip() {
    let max_len = 7;
    let mut src = KvCache::new(2, 4, max_len);
    for _ in 0..max_len {
        append_row(&mut src, 2.5);
    }
    assert_eq!(src.len(), max_len);
    assert_eq!(src.capacity(), max_len);

    let (sk, sv) = src.snapshot(max_len);
    let mut dst = KvCache::new(2, 4, max_len);
    assert_eq!(dst.capacity(), 0);
    dst.restore(&sk, &sv, max_len);
    assert_eq!(dst.len(), max_len);
    assert_eq!(dst.capacity(), max_len, "max_ctx 復元で容量が満ちる");
    assert_roundtrip(&src, max_len);
}

#[test]
fn restore_rejects_layer_count_mismatch_without_mutation() {
    let mut src = KvCache::new(2, 2, 8);
    append_row(&mut src, 1.0);
    let (sk, sv) = src.snapshot(1);

    let mut dst = KvCache::new(3, 2, 8);
    append_row(&mut dst, 4.0);
    let len_before = dst.len();
    let (k_before, v_before) = dst.snapshot(len_before);
    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&sk, &sv, 1)));
    assert!(r.is_err(), "層数不一致の restore が panic しなかった");
    assert_eq!(dst.len(), len_before, "拒否後に len が変わった");
    let (k_after, v_after) = dst.snapshot(len_before);
    assert_eq!(k_before, k_after, "拒否後に K が変わった");
    assert_eq!(v_before, v_after, "拒否後に V が変わった");
}

#[test]
fn restore_rejects_undersized_head_dim_without_mutation() {
    // Snapshot captured with kv_dim=2, restored into a kv_dim=4 cache: the
    // per-row source is too short. Must fail closed (no OOB copy, no partial
    // write, destination unchanged).
    let mut src = KvCache::new(1, 2, 8);
    append_row(&mut src, 1.0);
    let (sk, sv) = src.snapshot(1);

    let mut dst = KvCache::new(1, 4, 8);
    append_row(&mut dst, 6.0);
    let (k_before, v_before) = dst.snapshot(1);
    let r = catch_unwind(AssertUnwindSafe(|| dst.restore(&sk, &sv, 1)));
    assert!(r.is_err(), "head dim 不足の restore が panic しなかった");
    assert_eq!(dst.len(), 1, "拒否後に len が変わった");
    let (k_after, v_after) = dst.snapshot(1);
    assert_eq!(k_before, k_after, "拒否後に K が変わった");
    assert_eq!(v_before, v_after, "拒否後に V が変わった");
}

#[test]
fn bytes_per_token_saturates_on_extreme_dims() {
    // 1 layer * huge kv_dim * 2 (K,V) * 4 bytes overflows usize. Must saturate
    // instead of panicking in debug / wrapping in release.
    let huge_dim = usize::MAX / 2 + 1;
    let c = KvCache::new(1, huge_dim, 1);
    let r = catch_unwind(AssertUnwindSafe(|| c.bytes_per_token()));
    let bytes = r.expect("bytes_per_token が極端次元で panic した");
    assert_eq!(bytes, usize::MAX, "溢れは usize::MAX に飽和する");
}

#[test]
fn try_ensure_reports_overflow_on_extreme_dims() {
    // 2 rows * (usize::MAX/2 + 1) overflows; try_kv_bufs must return Overflow
    // without allocating or panicking.
    let huge_dim = usize::MAX / 2 + 1;
    let mut c = KvCache::new(1, huge_dim, 4);
    let mut captured: Option<Result<(), denno_engine::kv_cache::KvCacheError>> = None;
    let r = catch_unwind(AssertUnwindSafe(|| {
        captured = Some(c.try_kv_bufs(0, 2).map(|_| ()));
    }));
    r.expect("try_kv_bufs が極端次元で panic した");
    let res = captured.expect("closure が実行されていない");
    assert!(
        matches!(res, Err(denno_engine::kv_cache::KvCacheError::Overflow)),
        "try_kv_bufs は Overflow を返すべき: {res:?}"
    );
}

#[test]
fn encode_reports_overflow_on_extreme_dims() {
    // Advance len without allocating buffers, then ask encode for n_tokens*kv_dim
    // that overflows: it must return ShapeMismatch, not panic.
    let huge_dim = usize::MAX / 2 + 1;
    let mut c = KvCache::new(1, huge_dim, usize::MAX);
    c.try_advance(2).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| {
        kv_snapshot::encode(&c, 2, 0x1234, &[1, 2])
    }));
    let res = r.expect("encode が極端次元で panic した");
    assert!(res.is_err(), "encode は溢れを Err で返すべき");
}
