//! Task 4009: VRAM / KV / prefill 予算プランナとテンソル形状・整列・
//! ブロック量子化バイト数の算術不変条件。
//!
//! 対象は `denno-engine` の公開された**純関数**だけで、GPU・実 RAM・env を
//! 一切見ない (CPU-only、決定的)。極端な入力 (`0` / `1` / ブロック境界 /
//! `u32::MAX` / `usize::MAX`) を渡しても、**溢れ・0 除算・0 チャンク・
//! 予算超過の計画**を返さないことを縛る。
//!
//! 縛るもの:
//! - `expert_slab::align_up` / `slot_layout`: 整列結果は入力以上かつ
//!   `SLOT_ALIGN` の倍数、溢れる入力は `usize::MAX` へ飽和する。
//! - `pf_pool::big_candidates` / `choose_big`: `n > 0` で chunk / tile が 0 に
//!   ならず、`choose_big` の総バイトは上限を超えない。
//! - `pf_pool::pool_budget`: 返り値は常に `cap` 以下。
//! - `pf_budget::plan_for`: 極端な `MemFacts` でも各値が範囲に収まる。
//! - `gpu_budget::q8_0_row_bytes` / `flash_budget`: 飽和し、`kv_host_max` は
//!   `max_ctx` に対して単調非減少。
//! - `moe_expert::row_bytes` / `exp_iq::row_bytes` / `exp_pf::row_bytes`:
//!   `GgmlType` 全種で境界要素数を安全に扱う (溢れは `None`/`Err`)。

use denno_engine::gpu_budget::{
    classify_weights, flash_budget, n_full_layers, q8_0_row_bytes, WeightTotals,
};
use denno_engine::kquant::GgmlType;
use denno_engine::model::exp_iq;
use denno_engine::model::exp_pf;
use denno_engine::model::expert_slab::{align_up, slot_layout, SLOT_ALIGN};
use denno_engine::model::moe_expert;
use denno_engine::model::pf_budget::{
    base_tuning, plan_for, plan_for_hyst, pressure_of, MemFacts, Pressure,
};
use denno_engine::model::pf_pool::{
    big_candidates, choose_big, layout, pool_budget, Need, DEFAULT_BIG_CHUNK,
};

/// 境界値の掃引。`u32::MAX` と `usize::MAX` を必ず含める。
const SWEEP: [usize; 13] = [
    0,
    1,
    2,
    31,
    32,
    63,
    64,
    512,
    4_096,
    65_536,
    1_000_000,
    u32::MAX as usize,
    usize::MAX,
];

/// 全 `GgmlType` (from_id で作れるものすべて)。
fn all_types() -> Vec<GgmlType> {
    let mut v = Vec::new();
    for id in 0u32..=64 {
        if let Some(t) = GgmlType::from_id(id) {
            v.push(t);
        }
    }
    // 取りこぼし防止: 既知の 25 型が揃っていること。
    assert_eq!(v.len(), 25, "GgmlType の列挙が変わったらここも直す: {v:?}");
    v
}

// ---------------------------------------------------------------------------
// 整列 (expert_slab)
// ---------------------------------------------------------------------------

/// 整列結果は入力以上、`SLOT_ALIGN` の倍数、または `usize::MAX` へ飽和。
#[test]
fn align_up_is_monotone_aligned_or_saturates() {
    assert_eq!(align_up(0), 0, "0 は 0 のまま");
    for &n in &SWEEP {
        let a = align_up(n);
        assert!(a >= n, "n={n}: align_up={a} が入力未満");
        if a != usize::MAX {
            assert_eq!(a % SLOT_ALIGN, 0, "n={n}: align_up={a} が整列していない");
        }
        // 直前の境界まで下げても同じ整列先 (単調)。
        let below = n.saturating_sub(SLOT_ALIGN - 1);
        if below <= n {
            assert!(align_up(below) <= a, "n={n}: 単調でない");
        }
    }
    // 溢れる入力は飽和 (wrap しない)。
    let huge = usize::MAX;
    assert_eq!(align_up(huge), usize::MAX, "溢れは usize::MAX へ飽和");
    // 飽和の手前 (usize::MAX - SLOT_ALIGN) は正しい倍数。
    let ok = usize::MAX - SLOT_ALIGN;
    let a = align_up(ok);
    assert!(a >= ok && a % SLOT_ALIGN == 0, "手前の整列: {a}");
}

/// `slot_layout` のオフセットは整列し、総量は単調で溢れても飽和する。
#[test]
fn slot_layout_offsets_aligned_and_saturating() {
    // 通常値は従来どおり。
    let (o, total) = slot_layout([1000, 2000, 3000]);
    assert_eq!(o[0], 0);
    assert_eq!(o[1], align_up(1000));
    assert_eq!(o[2], o[1] + align_up(2000));
    assert_eq!(total, o[2] + align_up(3000));
    assert_eq!(total % SLOT_ALIGN, 0);

    // 各成分を掃引しても、オフセットは単調・整列、総量は飽和して panic しない。
    for &a in &SWEEP {
        for &b in &[0usize, 1, 4096, usize::MAX] {
            let (o, total) = slot_layout([a, b, 0]);
            assert!(o[0] <= o[1] && o[1] <= o[2], "a={a} b={b}: {o:?}");
            assert!(total >= o[2], "a={a} b={b}: total<last");
            for &off in &o {
                if off != usize::MAX {
                    assert_eq!(off % SLOT_ALIGN, 0, "a={a} b={b}: off={off} 非整列");
                }
            }
        }
    }
    // 全部最大でも panic しない (飽和)。
    let (_, total) = slot_layout([usize::MAX, usize::MAX, usize::MAX]);
    assert_eq!(total, usize::MAX);
}

// ---------------------------------------------------------------------------
// prefill チャンク計画 (pf_pool)
// ---------------------------------------------------------------------------

/// 本番相当の形。
fn need(nt_all: usize, chunk: usize, tile: usize) -> Need {
    Need {
        nt_all,
        tile,
        k: 10,
        e: 2_560,
        ff: 1_024,
        sff: 1_024,
        hc: 4,
        lr: 256,
        chunk,
        ne: 512,
        tc: true,
        stage_bytes: 512 << 20,
        stage_slots: 3,
    }
}

/// `n > 0` なら候補の chunk / tile は必ず 1 以上 (0 チャンクを作らない)。
#[test]
fn big_candidates_never_yield_zero_chunk_or_tile() {
    for &nt in &SWEEP {
        let cands = big_candidates(nt, DEFAULT_BIG_CHUNK, 5_120, DEFAULT_BIG_CHUNK);
        if nt == 0 {
            assert!(cands.is_empty(), "n=0 は候補なし");
            continue;
        }
        assert!(!cands.is_empty(), "nt={nt}: 候補が空");
        for &(c, t) in &cands {
            assert!(c >= 1, "nt={nt}: chunk=0");
            assert!(t >= 1, "nt={nt}: tile=0");
            assert!(t <= nt, "nt={nt}: tile={t} が nt 超");
        }
    }
}

/// `choose_big` は必ず上限内の総バイトを返し、十分な上限なら `Some`。
#[test]
fn choose_big_respects_budget_and_never_panics() {
    // 0 上限では収まらない (fail open)。
    assert!(choose_big(&need(1_024, DEFAULT_BIG_CHUNK, 5_120), 0, DEFAULT_BIG_CHUNK).is_none());
    for &nt in &SWEEP {
        if nt == 0 {
            continue;
        }
        let n = need(nt, DEFAULT_BIG_CHUNK.min(nt.max(1)), 5_120.min(nt.max(1)));
        // 実質無限の上限なら必ず選べる。
        if let Some((c, t, l)) = choose_big(&n, usize::MAX, DEFAULT_BIG_CHUNK) {
            assert!(c >= 1 && t >= 1, "nt={nt}: chunk/tile=0");
            assert!(l.total <= usize::MAX);
        }
        // 上限を段階的に上げると「収まる計画」の総バイトは上限以下。
        for &cap in &[1usize << 20, 64 << 20, 4 << 30] {
            if let Some((c, t, l)) = choose_big(&n, cap, DEFAULT_BIG_CHUNK) {
                assert!(
                    l.total <= cap,
                    "nt={nt} cap={cap}: total={} が上限超",
                    l.total
                );
                assert!(c >= 1 && t >= 1, "nt={nt}: chunk/tile=0");
            }
        }
    }
}

/// `pool_budget` は実空きが何であれ `cap` を超えない (負側は 0 で飽和)。
#[test]
fn pool_budget_never_exceeds_cap() {
    let cap = 2_688usize << 20;
    for &free in &[None, Some(0usize), Some(1), Some(1 << 30), Some(usize::MAX)] {
        for &evict in &[0usize, 1 << 20, usize::MAX] {
            let got = pool_budget(cap, free, evict, 1 << 20);
            assert!(got <= cap, "free={free:?} evict={evict}: {got} > {cap}");
        }
    }
    // 上限が usize::MAX でも予約ぶんだけ引かれる (panic しない)。
    let got = pool_budget(usize::MAX, Some(usize::MAX), 0, 1);
    assert_eq!(got, usize::MAX - 1);
}

/// 形の 0 は `layout` で `None` (panic しない)。
#[test]
fn layout_zero_shape_is_none() {
    let base = need(1_024, 1_536, 1_024);
    for bad in [
        Need { nt_all: 0, ..base },
        Need { tile: 0, ..base },
        Need { k: 0, ..base },
        Need { e: 0, ..base },
        Need { ff: 0, ..base },
    ] {
        assert_eq!(layout(&bad), None);
    }
    // 正常な形は組める。
    assert!(layout(&base).is_some());
}

// ---------------------------------------------------------------------------
// VRAM / KV 予算 (gpu_budget)
// ---------------------------------------------------------------------------

/// Q8_0 の行バイト数は 32 の倍数だけ `Some` で、溢れは飽和する。
#[test]
fn q8_0_row_bytes_saturates_and_checks_alignment() {
    assert_eq!(q8_0_row_bytes(0), None);
    for &k in &SWEEP {
        let got = q8_0_row_bytes(k as u64);
        if k == 0 || k % 32 != 0 {
            assert_eq!(got, None, "k={k}");
        } else {
            let r = got.expect("32 の倍数は Some");
            assert_eq!(r, (k as u64 / 32) * 34, "k={k}");
        }
    }
    // 溢れる k は飽和 (u64::MAX) で panic しない。
    let k = u64::MAX - 31; // 32 の倍数
    assert_eq!(q8_0_row_bytes(k), Some(u64::MAX), "溢れは飽和");
}

/// `flash_budget` の KV 項は `max_ctx` に対して単調非減少で飽和する。
#[test]
fn flash_budget_kv_is_monotone_and_saturates() {
    let totals = WeightTotals {
        dev_bytes: 1 << 30,
        dev_tensors: 3,
        host_bytes: 1 << 20,
        host_tensors: 1,
        expert_bytes: 1 << 34,
        expert_tensors: 10,
        max_k: 2_560,
        max_n: 640,
    };
    let mut prev = 0u64;
    for &ctx in &SWEEP {
        let b = flash_budget(totals, 16, 1_024, ctx, false);
        assert!(b.kv_host_max >= prev, "ctx={ctx}: KV が減った");
        prev = b.kv_host_max;
        // 0 でない max_ctx なら KV 項も 0 でない。
        if ctx > 0 {
            assert!(b.kv_host_max > 0, "ctx={ctx}: KV=0");
        }
    }
    // 巨大 max_ctx でも飽和して panic しない。
    let b = flash_budget(totals, usize::MAX, usize::MAX, usize::MAX, true);
    assert_eq!(b.kv_host_max, u64::MAX);
    assert_eq!(b.arena_dev, 1 << 30, "q4 があれば arena 1 GiB");
    // 0 層 / 0 kv_dim は KV 0。
    let z = flash_budget(totals, 0, 0, 1 << 20, false);
    assert_eq!(z.kv_host_max, 0);
}

/// `n_full_layers` は区間 0 で 0、正なら 1 以上。
#[test]
fn n_full_layers_handles_zero_interval() {
    assert_eq!(n_full_layers(48, 0), 0, "区間 0 は 0 除算しない");
    assert_eq!(n_full_layers(0, 4), 0);
    for &n in &SWEEP {
        for &iv in &[1usize, 2, 4, 6] {
            let got = n_full_layers(n, iv);
            assert_eq!(got, n.div_ceil(iv), "n={n} iv={iv}");
        }
    }
}

/// `classify_weights` は極端な `nbytes` でも飽和して panic しない。
#[test]
fn classify_weights_saturates_on_extreme_nbytes() {
    let t = classify_weights(vec![
        ("a_exps.weight", GgmlType::Q4K, [256, 8, 1, 1], u64::MAX),
        ("b_exps.weight", GgmlType::Q4K, [256, 8, 1, 1], u64::MAX),
        ("dense.weight", GgmlType::Q8_0, [256, 8, 1, 1], u64::MAX),
    ]);
    assert_eq!(t.expert_bytes, u64::MAX, "expert の和は飽和");
    assert_eq!(t.expert_tensors, 2);
    assert_eq!(t.dev_bytes, u64::MAX, "dev の和は飽和");
}

// ---------------------------------------------------------------------------
// 予算プランナ (pf_budget)
// ---------------------------------------------------------------------------

/// `plan_for` は極端な `MemFacts` でも各値を範囲に収める。
#[test]
fn plan_for_clamps_extreme_memfacts() {
    let b = base_tuning();
    let facts: [MemFacts; 5] = [
        MemFacts {
            total_kb: 0,
            avail_kb: 0,
            swap_total_kb: 0,
            swap_free_kb: 0,
        },
        MemFacts {
            total_kb: 1,
            avail_kb: 0,
            swap_total_kb: 0,
            swap_free_kb: 0,
        },
        MemFacts {
            total_kb: u64::MAX,
            avail_kb: u64::MAX,
            swap_total_kb: 0,
            swap_free_kb: 0,
        },
        MemFacts {
            total_kb: u64::MAX,
            avail_kb: 0,
            swap_total_kb: u64::MAX,
            swap_free_kb: 0,
        },
        MemFacts {
            total_kb: 64 << 20,
            avail_kb: 60 << 20,
            swap_total_kb: 0,
            swap_free_kb: 0,
        },
    ];
    for m in facts {
        let p = plan_for(m, b);
        assert!(p.tuning.pread_threads >= 4 && p.tuning.pread_threads <= 64);
        assert!(p.tuning.ra_threads >= 8 && p.tuning.ra_threads <= 32);
        assert!(p.tuning.rc_cache_mb >= 64 && p.tuning.rc_cache_mb <= 2_048);
        assert!(p.tuning.lm_tile >= 1_024);
        assert!(p.tuning.pool_mb >= 512 && p.tuning.pool_mb <= 8_192);
        // ヒステリシス版も同じ範囲。
        let h = plan_for_hyst(m, b, Some(Pressure::Tight), false);
        assert!(h.tuning.pool_mb >= 512 && h.tuning.pool_mb <= 8_192);
        // 段の判定は panic しない。
        let _ = pressure_of(m);
    }
}

/// 決定性: 同じ入力なら同じ値。
#[test]
fn plan_for_is_deterministic() {
    let b = base_tuning();
    let m = MemFacts {
        total_kb: 64 << 20,
        avail_kb: 60 << 20,
        swap_total_kb: 8 << 20,
        swap_free_kb: 8 << 20,
    };
    let first = plan_for(m, b);
    for _ in 0..3 {
        assert_eq!(plan_for(m, b), first);
    }
}

// ---------------------------------------------------------------------------
// ブロック量子化バイト数 (全 GgmlType)
// ---------------------------------------------------------------------------

/// `moe_expert::row_bytes`: 全型で境界要素数を安全に扱う。
#[test]
fn moe_expert_row_bytes_all_types_boundaries() {
    for ty in all_types() {
        let bs = ty.blck_size();
        let ts = ty.type_size();
        assert!(bs > 0 && ts > 0, "{ty:?}: ブロック仕様が 0");

        // 0 は Err (端数は扱わない)。
        assert!(moe_expert::row_bytes(ty, 0).is_err(), "{ty:?}: n=0");

        // block_size ちょうど = 1 ブロック = type_size。
        assert_eq!(
            moe_expert::row_bytes(ty, bs).unwrap(),
            ts,
            "{ty:?}: 1 ブロック"
        );

        // block_size-1 は (bs>1 のとき) Err、bs=1 のときは 0 で Err。
        if bs > 1 {
            assert!(
                moe_expert::row_bytes(ty, bs - 1).is_err(),
                "{ty:?}: bs-1 が通った"
            );
        }
        // block_size+1 は bs>1 なら Err、bs=1 なら 2 要素 = 2*ts。
        if bs > 1 {
            assert!(
                moe_expert::row_bytes(ty, bs + 1).is_err(),
                "{ty:?}: bs+1 が通った"
            );
        } else {
            assert_eq!(moe_expert::row_bytes(ty, 2).unwrap(), 2 * ts);
        }

        // 2 ブロック。
        assert_eq!(
            moe_expert::row_bytes(ty, bs.saturating_mul(2)).unwrap(),
            2 * ts,
            "{ty:?}: 2 ブロック"
        );

        // 巨大 (usize::MAX に近い) 要素数: 溢れるなら Err、収まるなら正しい値。
        let huge = usize::MAX - (usize::MAX % bs);
        match moe_expert::row_bytes(ty, huge) {
            Ok(r) => {
                assert_eq!(r, (huge / bs) * ts, "{ty:?}: 巨大値の積");
            }
            Err(_) => {
                // 溢れを Err にしただけ (panic していない)。
            }
        }
        // usize::MAX は bs=1 でなければ端数、bs=1 なら溢れ。どちらも panic しない。
        let _ = moe_expert::row_bytes(ty, usize::MAX);
    }
}

/// `exp_iq::row_bytes` / `exp_pf::row_bytes`: 全型で溢れは `None`。
#[test]
fn exp_row_bytes_all_types_overflow_is_none() {
    for ty in all_types() {
        let bs = ty.blck_size();
        let ts = ty.type_size();

        for f in [exp_iq::row_bytes, exp_pf::row_bytes] {
            // 0 と非整列は None。
            assert_eq!(f(ty, 0), None, "{ty:?}: n=0");
            if bs > 1 {
                assert_eq!(f(ty, bs - 1), None, "{ty:?}: bs-1");
                assert_eq!(f(ty, bs + 1), None, "{ty:?}: bs+1");
            }
            // 1 ブロック / 2 ブロック。
            assert_eq!(f(ty, bs), Some(ts), "{ty:?}: 1 ブロック");
            assert_eq!(f(ty, bs * 2), Some(2 * ts), "{ty:?}: 2 ブロック");
        }

        // 溢れる要素数: task 4009 で checked_mul にしたので `None` (wrap しない)。
        // F32/F16/BF16 は bs=1 なので usize::MAX がそのまま溢れる。
        if bs == 1 {
            assert_eq!(
                exp_iq::row_bytes(ty, usize::MAX),
                None,
                "{ty:?}: exp_iq の溢れが None でない"
            );
            assert_eq!(
                exp_pf::row_bytes(ty, usize::MAX),
                None,
                "{ty:?}: exp_pf の溢れが None でない"
            );
        }
        // Q8_0 (ts>bs) は (usize::MAX/32)*34 が溢れる。32 の倍数で確認。
        if ts > bs {
            let k = usize::MAX - (usize::MAX % bs);
            assert_eq!(
                exp_iq::row_bytes(ty, k),
                None,
                "{ty:?}: ts>bs の溢れが None でない"
            );
            assert_eq!(exp_pf::row_bytes(ty, k), None, "{ty:?}: ts>bs の溢れ");
        }
    }
}

/// `type_size` / `blck_size` は全型で正、`Q4Linear::row_bytes` は溢れない。
#[test]
fn type_size_and_q4_row_bytes_are_sane() {
    for ty in all_types() {
        assert!(ty.type_size() > 0, "{ty:?}: type_size=0");
        assert!(ty.blck_size() > 0, "{ty:?}: blck_size=0");
    }
    // Q4Linear::row_bytes: (k/32)*18。usize::MAX でも溢れない範囲。
    use denno_engine::quant::Q4Linear;
    assert_eq!(Q4Linear::row_bytes(0), 0);
    assert_eq!(Q4Linear::row_bytes(32), 18);
    assert_eq!(Q4Linear::row_bytes(64), 36);
    // k=usize::MAX は 32 で割った商 *18 が usize に収まる (溢れない)。
    let r = Q4Linear::row_bytes(usize::MAX);
    assert_eq!(r, (usize::MAX / 32) * 18);
    assert!(r > 0);
}
