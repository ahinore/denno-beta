//! task 2229: `gpu_budget` の極端 VRAM・0 層・単調確保の境界テスト。
//!
//! 対象は公開されている純ロジックだけで、GPU も実 VRAM も env も読まない
//! (CPU-only・決定的)。`WeightLru` はデバイスに触らない記帳構造なので、
//! ここでは「確保の記帳が単調で、飽和しても負に回り込まない」ことだけを縛る。
//!
//! 縛るもの:
//! - 0 MiB / 1 バイト / 1 MiB 未満 / 通常 / 1 TiB / u64::MAX の重み入力が、
//!   見積りでも報告 (MiB) でも桁落ちせず、単調に増える。
//! - 0 層 / 巨大層数 / 0 文脈長で KV が 0 または飽和し、他項を巻き込まない。
//! - 同じ入力の繰り返し呼び出しが同じ値を返す (決定的)。
//! - 上限なし LRU の `used_bytes` が確保のたびに単調非減少で、和と一致する。
//! - 極端なバイト数を積んでも `used_bytes` が 0 へ回り込まない。
//!
//! `cargo test --release -p denno-engine --test gpu_budget_edge_2229`。

use denno_engine::gpu_budget::{
    budget_line, classify_weights, flash_budget, n_full_layers, plan_weight_evictions, WeightLru,
    WeightTotals,
};
use denno_engine::kquant::GgmlType;

/// 1 MiB (バイト)。
const MB: u64 = 1 << 20;

/// `budget_line` の MiB 丸め (0.5 で切り上げ・飽和) を写した参照実装。
fn mib_half_up(bytes: u64) -> u64 {
    bytes.saturating_add(1 << 19) >> 20
}

/// `flash_budget` の KV 項を u128 で厳密に計算し、飽和させた参照値。
///
/// `usize::MAX` 同士の積は u128 でも溢れる (2^192 オーダー) ので、
/// 途中の乗算をすべて飽和させる (テスト側の参照実装のバグだった)。
fn kv_reference(full_layers: usize, kv_dim: usize, max_ctx: usize) -> u64 {
    let exact = (full_layers as u128)
        .saturating_mul(max_ctx as u128)
        .saturating_mul(kv_dim as u128)
        .saturating_mul(2)
        .saturating_mul(4);
    exact.min(u64::MAX as u128) as u64
}

/// `flash_budget` の staging 項を u128 で厳密に計算し、飽和させた参照値。
fn staging_reference(max_k: u64, max_n: u64) -> u64 {
    let exact = (max_k as u128 + max_n as u128).saturating_mul(4);
    exact.min(u64::MAX as u128) as u64
}

/// 空でない予算 (全項が互いに素な値)。
fn totals(dev: u64, host: u64, expert: u64, max_k: u64, max_n: u64) -> WeightTotals {
    WeightTotals {
        dev_bytes: dev,
        dev_tensors: 1,
        host_bytes: host,
        host_tensors: 2,
        expert_bytes: expert,
        expert_tensors: 3,
        max_k,
        max_n,
    }
}

// ---------------------------------------------------------------------------
// VRAM 入力の大きさ: 0 / 小 / 通常 / 巨大
// ---------------------------------------------------------------------------

/// 0 MiB から u64::MAX まで、重み入力は見積りにそのまま写り、報告 MiB は
/// 単調非減少で 0.5 MiB の丸め境界に従う。
#[test]
fn vram_scale_ladder_is_exact_and_monotone() {
    let gib = 1u64 << 30;
    let sizes = [
        0u64,
        1,
        MB - 1,
        MB,
        300 * MB,
        4 * gib,
        1_024 * gib,
        u64::MAX,
    ];
    let mut prev_mib = 0u64;
    for bytes in sizes {
        let b = flash_budget(totals(bytes, 0, 0, 4_096, 1_024), 12, 512, 8_192, false);
        assert_eq!(b.weights_dev, bytes, "bytes={bytes}: 重みが切り詰められた");
        assert_eq!(b.weights_dev_tensors, 1);
        assert_eq!(b.kv_host_max, kv_reference(12, 512, 8_192));
        assert_eq!(b.staging_peak, staging_reference(4_096, 1_024));
        assert_eq!(b.host_weights, 0);
        assert_eq!(b.experts_ram, 0);

        let want = mib_half_up(bytes);
        assert!(
            want >= prev_mib,
            "bytes={bytes}: 報告 MiB {want} が前の {prev_mib} より小さい"
        );
        prev_mib = want;
        let line = budget_line(&b);
        assert!(
            line.contains(&format!("weights={want} MiB (1 本)")),
            "bytes={bytes} want={want}: {line}"
        );
        assert!(!line.contains('\n'), "1 行でない: {line}");
    }
    // 1 TiB が MiB で桁落ちしない。
    assert_eq!(mib_half_up(1_024 * gib), 1_048_576);
}

/// 0 重みでも KV / staging は独立に残り、デバイス項だけが 0 になる。
#[test]
fn zero_vram_keeps_kv_and_staging_terms() {
    let b = flash_budget(totals(0, 0, 0, 5_120, 1_280), 8, 256, 32_768, false);
    assert_eq!(b.weights_dev, 0);
    assert_eq!(b.weights_dev_tensors, 1, "本数は入力のまま");
    assert_eq!(b.arena_dev, 0);
    assert_eq!(b.staging_peak, staging_reference(5_120, 1_280));
    assert_eq!(b.kv_host_max, kv_reference(8, 256, 32_768));
    let line = budget_line(&b);
    assert!(line.contains("weights=0 MiB (1 本)"), "{line}");
    assert!(line.contains("arena=0 MiB"), "{line}");
}

// ---------------------------------------------------------------------------
// 0 層 / 巨大層数 / 0 文脈長
// ---------------------------------------------------------------------------

/// 0 層は KV 0 で、重み・staging・host・expert は動かない。
#[test]
fn zero_layers_zero_the_kv_term_only() {
    let t = totals(3 * MB, 2 * MB, 5 * MB, 4_096, 1_024);
    let b = flash_budget(t, 0, 512, 65_536, false);
    assert_eq!(b.kv_host_max, 0, "full 層 0 で KV が残った");
    assert_eq!(b.weights_dev, t.dev_bytes);
    assert_eq!(b.host_weights, t.host_bytes);
    assert_eq!(b.experts_ram, t.expert_bytes);
    assert_eq!(b.staging_peak, staging_reference(t.max_k, t.max_n));
    assert_eq!(b.max_ctx, 65_536, "max_ctx はそのまま記録する");
    assert!(budget_line(&b).contains("kv=0 MiB"), "{}", budget_line(&b));

    // 0 層 + 区間 0 でも 0 除算しない。
    assert_eq!(n_full_layers(0, 0), 0);
    assert_eq!(n_full_layers(0, 4), 0);
}

/// 層数を増やすと KV は単調非減少で、参照式と一致する。巨大層数は飽和する。
#[test]
fn large_layer_counts_are_monotone_and_saturate() {
    let t = totals(1, 2, 3, 64, 32);
    let mut prev = 0u64;
    for layers in [0usize, 1, 2, 7, 64, 1_024, 1 << 20] {
        let b = flash_budget(t, layers, 1_024, 4_096, false);
        let want = kv_reference(layers, 1_024, 4_096);
        assert_eq!(b.kv_host_max, want, "layers={layers}");
        assert!(b.kv_host_max >= prev, "layers={layers} で KV が減った");
        prev = b.kv_host_max;
        assert_eq!(b.weights_dev, 1, "layers={layers} で重みが動いた");
        assert_eq!(b.staging_peak, (64 + 32) * 4);
    }

    assert_eq!(
        n_full_layers(usize::MAX, 4),
        usize::MAX.div_ceil(4),
        "巨大層数で切り上げが壊れた"
    );
    let huge = flash_budget(t, usize::MAX, usize::MAX, usize::MAX, false);
    assert_eq!(huge.kv_host_max, u64::MAX, "巨大入力で飽和していない");
    assert_eq!(huge.weights_dev, 1, "飽和が他項を巻き込んだ");
    assert_eq!(huge.staging_peak, (64 + 32) * 4);
    assert_eq!(huge.arena_dev, 0);
}

/// 文脈長 0 は KV 0、2 倍は 2 倍、極端値は飽和して負に回り込まない。
#[test]
fn context_length_edges_are_zero_two_x_and_saturating() {
    let t = totals(1, 2, 3, 16, 8);
    assert_eq!(flash_budget(t, 12, 512, 0, false).kv_host_max, 0);

    let base = flash_budget(t, 12, 512, 4_096, false).kv_host_max;
    let double = flash_budget(t, 12, 512, 8_192, false).kv_host_max;
    assert_eq!(double, base * 2, "ctx 2 倍で KV 2 倍");

    let huge = flash_budget(t, 12, 512, usize::MAX, false).kv_host_max;
    assert_eq!(huge, u64::MAX);
    assert!(huge > double, "飽和値が通常値より小さい");
}

// ---------------------------------------------------------------------------
// 決定性と非負 (飽和) の一貫性
// ---------------------------------------------------------------------------

/// 同じ入力の繰り返し呼び出しは同じ予算・同じ 1 行を返す。
#[test]
fn budget_outputs_are_deterministic() {
    let cases = [
        totals(0, 0, 0, 0, 0),
        totals(7 * MB, 3 * MB, 11 * MB, 4_096, 1_024),
        WeightTotals {
            dev_bytes: u64::MAX,
            dev_tensors: usize::MAX,
            host_bytes: u64::MAX,
            host_tensors: usize::MAX,
            expert_bytes: u64::MAX,
            expert_tensors: usize::MAX,
            max_k: u64::MAX,
            max_n: u64::MAX,
        },
    ];
    for t in cases {
        for (layers, kv, ctx, q4) in [
            (0usize, 0usize, 0usize, false),
            (12, 512, 8_192, false),
            (usize::MAX, usize::MAX, usize::MAX, true),
        ] {
            let a = flash_budget(t, layers, kv, ctx, q4);
            let b = flash_budget(t, layers, kv, ctx, q4);
            assert_eq!(a, b, "同じ入力で予算が変わった");
            assert_eq!(
                budget_line(&a),
                budget_line(&b),
                "同じ入力で 1 行が変わった"
            );
            // 飽和は u64::MAX を超えない (回り込んで小さくならない)。
            assert_eq!(a.weights_dev, t.dev_bytes);
            assert_eq!(a.host_weights, t.host_bytes);
            assert_eq!(a.experts_ram, t.expert_bytes);
            assert_eq!(a.kv_host_max, kv_reference(layers, kv, ctx));
            assert_eq!(a.staging_peak, staging_reference(t.max_k, t.max_n));
        }
    }
}

/// 集計は入力順に依らず、同じ集合なら同じ予算になる (決定的)。
#[test]
fn classification_is_deterministic_and_order_independent() {
    let rows = [
        (
            "blk.0.attn_q.weight",
            GgmlType::Q8_0,
            [4_096u64, 4_096, 1, 1],
            10,
        ),
        (
            "blk.0.attn_k.weight",
            GgmlType::IQ3S,
            [4_096, 1_024, 1, 1],
            20,
        ),
        (
            "blk.0.ffn_gate_exps.weight",
            GgmlType::Q4K,
            [4_096, 8, 1, 1],
            30,
        ),
        (
            "blk.0.ffn_gate_inp.weight",
            GgmlType::F32,
            [4_096, 8, 1, 1],
            40,
        ),
    ];
    let forward = classify_weights(rows.iter().map(|r| (r.0, r.1, r.2, r.3)));
    let mut reversed = rows;
    reversed.reverse();
    let backward = classify_weights(reversed.iter().map(|r| (r.0, r.1, r.2, r.3)));
    assert_eq!(forward, backward, "入力順で集計が変わった");
    assert_eq!(
        classify_weights(rows.iter().map(|r| (r.0, r.1, r.2, r.3))),
        forward,
        "同じ入力で集計が変わった"
    );
    let a = flash_budget(forward, 12, 512, 8_192, false);
    let b = flash_budget(backward, 12, 512, 8_192, false);
    assert_eq!(a, b);
    assert_eq!(budget_line(&a), budget_line(&b));
}

// ---------------------------------------------------------------------------
// 単調確保: 上限なし LRU の会計
// ---------------------------------------------------------------------------

/// 上限なし (cap 0) では確保のたびに `used_bytes` が単調非減少で、
/// 記帳したバイト数の和と一致し、1 本も退避しない。
#[test]
fn unlimited_lru_allocation_is_monotone_and_exact() {
    let mut lru = WeightLru::new(0);
    let mut want = 0u64;
    let mut prev = 0u64;
    for uid in 0..256u64 {
        let bytes = (uid % 13 + 1) * MB;
        assert!(
            lru.note_insert(uid, bytes).is_empty(),
            "uid={uid}: 上限なしで退避した"
        );
        want += bytes;
        assert_eq!(lru.used_bytes(), want, "uid={uid}: 記帳の和と違う");
        assert!(lru.used_bytes() >= prev, "uid={uid}: used_bytes が減った");
        assert_eq!(lru.len() as u64, uid + 1);
        prev = lru.used_bytes();
    }
    assert_eq!(lru.evicted_tensors(), 0);
    assert_eq!(lru.evicted_bytes(), 0);

    // 上限なしの plan も空き VRAM に関係なく 1 本も落とさない。
    assert!(plan_weight_evictions(&mut lru, 999, 8 * MB, 0, Some(0)).is_empty());
    assert_eq!(lru.used_bytes(), want + 8 * MB, "plan が記帳を変えた");
    assert_eq!(lru.evicted_tensors(), 0);
}

/// 極端なバイト数を積んでも `used_bytes` は u64::MAX で飽和し、
/// 0 へ回り込まない (負の残量を作らない)。
#[test]
fn lru_used_bytes_saturates_instead_of_wrapping() {
    let mut lru = WeightLru::new(0);
    assert!(lru.note_insert(1, u64::MAX).is_empty());
    assert_eq!(lru.used_bytes(), u64::MAX, "単発の極端値が切り詰められた");

    // 2 本目で和が u64 を超える。飽和して u64::MAX のまま (0 へ回り込まない)。
    assert!(lru.note_insert(2, 1).is_empty());
    assert_eq!(lru.used_bytes(), u64::MAX, "和が回り込んだ");
    assert_eq!(lru.len(), 2);
    assert!(lru.contains(1) && lru.contains(2));

    // さらに積んでも飽和したまま。
    assert!(lru.note_insert(3, MB).is_empty());
    assert_eq!(lru.used_bytes(), u64::MAX);
    assert_eq!(lru.evicted_tensors(), 0, "上限なしで退避した");
    assert_eq!(lru.evicted_bytes(), 0);
}
