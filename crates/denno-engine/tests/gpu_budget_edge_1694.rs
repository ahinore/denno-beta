//! task 1694: GPU 予算見積り (`gpu_budget`) の公開 API 境界テスト。
//!
//! 対象は公開されている純ロジックだけで、GPU も実 VRAM も env も読まない
//! (CPU-only・決定的)。`WeightLru` はデバイスに触らない記帳構造なので、
//! 退避の可否と会計だけをここで縛る。
//!
//! 縛るもの:
//! - `WeightLru` の pin / unpin (未登録 uid・二重 pin・0 未満へ落とさない)。
//! - 上限 0 (無制限) が 1 本も落とさないこと。
//! - 1 本だけで上限を超える登録が、登録時に落とされないこと (次の登録で初めて
//!   候補になる)。同じ uid の入れ直しでバイト数が二重計上されないこと。
//! - `flash_budget` の単調性 (層数 / kv_dim / max_ctx で KV だけが増える、
//!   staging は max_k + max_n だけで決まる、飽和して panic しない)。
//! - `classify_weights` の分割不変条件 (本数の保存、expert は接尾辞のみ、
//!   requant は Q8_0 行長、max_k / max_n に host / expert を混ぜない)。
//!
//! `cargo test --release -p denno-engine --test gpu_budget_edge_1694`。

use denno_engine::gpu_budget::{
    classify_weights, flash_budget, is_device_weight, is_expert_weight, is_requantized_to_q8,
    n_full_layers, plan_weight_evictions, q8_0_row_bytes, WeightLru, WeightTotals,
    GPU_W_RESERVE_MB, SCRATCH_ARENA_CHUNK,
};
use denno_engine::kquant::GgmlType;

/// 1 MiB (バイト)。
const MB: u64 = 1 << 20;

/// `classify_weights` に渡す 1 行を作る (dims = [k, n, 1, 1])。
fn row(name: &str, ty: GgmlType, k: u64, n: u64, nbytes: u64) -> (String, GgmlType, [u64; 4], u64) {
    (name.to_string(), ty, [k, n, 1, 1], nbytes)
}

/// 空でない予算 (全項が互いに素な値) を作る。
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
// WeightLru: pin / unpin の境界
// ---------------------------------------------------------------------------

/// 未登録 uid への pin は失敗し、表を汚さない。unpin / pins も同様に無害。
#[test]
fn pin_of_unknown_uid_is_rejected_without_side_effects() {
    let mut lru = WeightLru::new(100 * MB);
    assert!(!lru.pin(42), "未登録 uid の pin は false");
    assert_eq!(lru.len(), 0, "pin の失敗で表が増えない");
    assert_eq!(lru.used_bytes(), 0);
    assert_eq!(lru.pins(42), 0, "未登録の pins は 0");
    lru.unpin(42); // 未登録への unpin は no-op (panic しない)
    assert_eq!(lru.pins(42), 0);
    assert_eq!(lru.note_remove(42), 0, "未登録の削除は 0 バイト");
}

/// pin は加算、unpin は飽和して 0 未満にならない。二重 pin 中は退避されない。
#[test]
fn pin_counts_saturate_and_protect_until_fully_unpinned() {
    let mut lru = WeightLru::new(100 * MB);
    lru.note_insert(1, 60 * MB);
    assert!(lru.pin(1));
    assert!(lru.pin(1), "二重 pin も成功する");
    assert_eq!(lru.pins(1), 2);

    // 上限を超える登録。1 は pin 中なので、未使用の相手がいなければ落とせない。
    assert!(lru.note_insert(2, 60 * MB).is_empty(), "pin 中は落とさない");
    assert_eq!(lru.used_bytes(), 120 * MB, "上限は一時的に超過してよい");
    assert!(lru.contains(1) && lru.contains(2));

    lru.unpin(1);
    assert_eq!(lru.pins(1), 1, "1 回の unpin ではまだ使用中");
    lru.unpin(1);
    lru.unpin(1);
    lru.unpin(1); // 0 未満へは落とさない
    assert_eq!(lru.pins(1), 0, "unpin は飽和する");

    // 使用をやめた 1 が最古なので、次の登録で退避候補になる。
    assert_eq!(lru.oldest_unpinned(2), Some(1));
    assert_eq!(
        lru.note_insert(3, 60 * MB),
        vec![1, 2],
        "古い順に上限まで落とす"
    );
    assert_eq!(lru.used_bytes(), 60 * MB);
    assert!(lru.contains(3) && !lru.contains(1) && !lru.contains(2));
    assert_eq!(lru.evicted_tensors(), 2);
    assert_eq!(lru.evicted_bytes(), 120 * MB);
}

/// 全員 pin 中なら上限超過のまま止まる (候補が尽きたら break する)。
#[test]
fn all_pinned_entries_stay_over_the_cap() {
    let mut lru = WeightLru::new(100 * MB);
    lru.note_insert(1, 60 * MB);
    assert!(lru.pin(1), "先に使用中にしておく");
    lru.note_insert(2, 60 * MB);
    assert!(lru.pin(2), "両方を使用中にする");
    // 3 本目: 自分以外は全員 pin 中なので 1 本も返らない。
    assert!(lru.note_insert(3, 60 * MB).is_empty());
    assert_eq!(lru.len(), 3);
    assert_eq!(lru.used_bytes(), 180 * MB);
    assert_eq!(lru.evicted_tensors(), 0);
    assert_eq!(lru.oldest_unpinned(3), None, "未使用中の候補がいない");
}

/// touch は最終使用時刻だけを進め、バイト数・pin 数・本数を変えない。
#[test]
fn touch_only_reorders_without_touching_accounting() {
    let mut lru = WeightLru::new(100 * MB);
    lru.note_insert(1, 30 * MB);
    lru.note_insert(2, 30 * MB);
    lru.touch(1);
    assert_eq!(lru.used_bytes(), 60 * MB);
    assert_eq!(lru.len(), 2);
    assert_eq!(lru.oldest_unpinned(1), Some(2), "触っていない 2 が古い");
    lru.pin(2);
    assert_eq!(lru.pins(2), 1, "touch は pin を変えない");
    assert_eq!(lru.oldest_unpinned(1), None, "使用中の 2 は候補にならない");
    lru.touch(999); // 未登録の touch は no-op
    assert_eq!(lru.len(), 2);
}

// ---------------------------------------------------------------------------
// WeightLru: 上限 0 (無制限)
// ---------------------------------------------------------------------------

/// 上限 0 は `cap_bytes() == 0` で、いくら積んでも退避しない。
#[test]
fn zero_capacity_is_unlimited_and_keeps_exact_accounting() {
    let mut lru = WeightLru::new(0);
    assert_eq!(lru.cap_bytes(), 0);
    assert!(lru.is_empty());
    let mut want = 0u64;
    for uid in 0..500u64 {
        let bytes = (uid % 7 + 1) * MB;
        assert!(lru.note_insert(uid, bytes).is_empty(), "uid={uid}");
        want += bytes;
        assert_eq!(lru.used_bytes(), want, "uid={uid}");
    }
    assert_eq!(lru.len(), 500);
    assert_eq!(lru.evicted_tensors(), 0);
    assert_eq!(lru.evicted_bytes(), 0);
    // 上限 0 では空き VRAM が分かっても plan は 1 本も落とさない。
    assert!(plan_weight_evictions(&mut lru, 9_999, 1 << 30, 0, Some(0)).is_empty());
    assert_eq!(lru.len(), 501);
    assert_eq!(lru.evicted_tensors(), 0);
}

/// `WeightLru::new(0)` と `plan_weight_evictions(..., cap_bytes=0, ...)` は
/// 空き 0 MiB でも同じく何もしない (既定経路の挙動不変)。
#[test]
fn zero_cap_plan_is_a_noop_even_with_no_free_vram() {
    let mut lru = WeightLru::new(0);
    lru.note_insert(1, 200 * MB);
    lru.note_insert(2, 200 * MB);
    let victims = plan_weight_evictions(&mut lru, 3, 400 * MB, 0, Some(0));
    assert!(victims.is_empty());
    assert_eq!(lru.len(), 3);
    assert_eq!(lru.used_bytes(), 800 * MB);
    assert_eq!(lru.evicted_tensors(), 0);
}

// ---------------------------------------------------------------------------
// WeightLru: 上限を超える 1 本・同じ uid の入れ直し
// ---------------------------------------------------------------------------

/// 1 本だけで上限を超える登録は、その場では落とされない (上限は超過したまま)。
/// 次の登録で、その 1 本が最古なら候補になる。
#[test]
fn oversize_insert_is_kept_then_becomes_an_eviction_candidate() {
    let mut lru = WeightLru::new(100 * MB);
    assert!(lru.note_insert(1, 250 * MB).is_empty(), "自分は落とさない");
    assert!(lru.contains(1));
    assert_eq!(lru.len(), 1);
    assert_eq!(lru.used_bytes(), 250 * MB, "上限は一時的に超過してよい");
    assert_eq!(lru.evicted_tensors(), 0);
    assert_eq!(lru.evicted_bytes(), 0);

    // 2 本目を入れると、超過を解消するために 1 が落ちる (2 は自分なので残る)。
    assert_eq!(lru.note_insert(2, 10 * MB), vec![1]);
    assert_eq!(lru.used_bytes(), 10 * MB);
    assert!(lru.contains(2) && !lru.contains(1));
    assert_eq!(lru.evicted_bytes(), 250 * MB);
}

/// 同じ uid の入れ直しは「置換」であって加算ではない (バイト数が二重計上されない)。
#[test]
fn reinsert_same_uid_replaces_bytes_instead_of_accumulating() {
    let mut lru = WeightLru::new(100 * MB);
    lru.note_insert(1, 80 * MB);
    lru.note_insert(1, 20 * MB);
    assert_eq!(lru.len(), 1, "同じ uid は 1 本のまま");
    assert_eq!(lru.used_bytes(), 20 * MB, "旧バイト数を引いてから足す");
    assert_eq!(lru.evicted_tensors(), 0);

    // 置換で小さくなったので、次の登録は上限内に収まる。
    assert!(
        lru.note_insert(2, 80 * MB).is_empty(),
        "20 + 80 = 100 は上限ちょうど"
    );
    assert_eq!(lru.used_bytes(), 100 * MB);
    assert_eq!(lru.len(), 2);
}

/// 上限ちょうどは収まり、1 バイト超えると最古が落ちる (境界)。
#[test]
fn cap_boundary_is_inclusive() {
    let cap = 100 * MB;
    let mut lru = WeightLru::new(cap);
    assert!(lru.note_insert(1, cap).is_empty(), "上限ちょうどは収まる");
    assert_eq!(lru.used_bytes(), cap);
    assert_eq!(lru.note_insert(2, 1), vec![1], "1 バイト超過で最古が落ちる");
    assert_eq!(lru.used_bytes(), 1);
}

/// `note_remove` は記帳から外すだけで、退避の集計には数えない。
#[test]
fn note_remove_is_not_counted_as_eviction() {
    let mut lru = WeightLru::new(100 * MB);
    lru.note_insert(1, 40 * MB);
    lru.note_insert(2, 40 * MB);
    assert_eq!(lru.note_remove(1), 40 * MB);
    assert_eq!(lru.note_remove(1), 0, "2 回目は 0");
    assert_eq!(lru.used_bytes(), 40 * MB);
    assert_eq!(lru.len(), 1);
    assert_eq!(lru.evicted_tensors(), 0, "削除は退避ではない");
    assert_eq!(lru.evicted_bytes(), 0);
}

/// `evict` は未登録 uid では 0 を返し、集計を増やさない。
#[test]
fn evict_of_missing_uid_reports_zero() {
    let mut lru = WeightLru::new(100 * MB);
    assert_eq!(lru.evict(7), 0);
    assert_eq!(lru.evicted_tensors(), 0);
    assert_eq!(lru.evicted_bytes(), 0);
}

/// `plan_weight_evictions` の戻り値は古い順で、自分と使用中を含まない。
#[test]
fn plan_returns_oldest_first_and_never_the_newcomer() {
    let mut lru = WeightLru::new(1_000 * MB);
    for uid in 1..=4u64 {
        lru.note_insert(uid, 100 * MB);
    }
    lru.pin(2);
    // 上限 1000 のまま 900 MiB を足す → 300 MiB 超える。古い順に 1, 3, 4 だが
    // 2 は使用中なので飛ばす。空き VRAM は十分 (Some(8 GiB)) なので上限だけ。
    let victims = plan_weight_evictions(&mut lru, 9, 900 * MB, 1_000 * MB, Some(8 * 1024));
    assert_eq!(victims, vec![1, 3, 4]);
    assert!(lru.contains(2) && lru.contains(9), "使用中と自分は残る");
    assert_eq!(lru.used_bytes(), 1_000 * MB);
    assert!(lru.used_bytes() <= 1_000 * MB);
    assert!(!victims.contains(&9), "登録した本人を返さない");
}

// ---------------------------------------------------------------------------
// flash_budget: 単調性と飽和
// ---------------------------------------------------------------------------

/// KV (host) は層数 / kv_dim / max_ctx のそれぞれに単調で、他項は動かない。
#[test]
fn kv_term_is_monotone_in_each_factor_and_isolated() {
    let t = totals(7 * MB, 3 * MB, 11 * MB, 4_096, 1_024);
    let base = flash_budget(t, 4, 128, 4_096, false);
    assert_eq!(base.kv_host_max, 4 * 4_096 * 128 * 2 * 4);

    let more_layers = flash_budget(t, 8, 128, 4_096, false);
    let more_kv = flash_budget(t, 4, 256, 4_096, false);
    let more_ctx = flash_budget(t, 4, 128, 8_192, false);
    for b in [more_layers, more_kv, more_ctx] {
        assert!(b.kv_host_max >= base.kv_host_max);
        assert_eq!(
            b.kv_host_max,
            base.kv_host_max * 2,
            "1 因子の 2 倍は KV の 2 倍"
        );
        assert_eq!(b.weights_dev, base.weights_dev);
        assert_eq!(b.staging_peak, base.staging_peak);
        assert_eq!(b.arena_dev, base.arena_dev);
        assert_eq!(b.host_weights, base.host_weights);
        assert_eq!(b.experts_ram, base.experts_ram);
    }

    // 層数 0 / kv_dim 0 / ctx 0 は KV 0。
    assert_eq!(flash_budget(t, 0, 128, 4_096, false).kv_host_max, 0);
    assert_eq!(flash_budget(t, 4, 0, 4_096, false).kv_host_max, 0);
    assert_eq!(flash_budget(t, 4, 128, 0, false).kv_host_max, 0);
}

/// staging は max_k + max_n だけで決まり、層数 / kv_dim / max_ctx / q4 に依らない。
#[test]
fn staging_depends_only_on_weight_dims() {
    let t = totals(1, 2, 3, 5_120, 1_280);
    let want = (5_120 + 1_280) * 4;
    for (layers, kv, ctx, q4) in [
        (0usize, 0usize, 0usize, false),
        (1, 64, 1_024, false),
        (12, 512, 65_536, true),
    ] {
        assert_eq!(flash_budget(t, layers, kv, ctx, q4).staging_peak, want);
    }
    // max_k / max_n を増やすと単調に増える。
    let bigger = flash_budget(totals(1, 2, 3, 5_120, 2_560), 1, 1, 1, false);
    assert_eq!(bigger.staging_peak, want + 1_280 * 4);
    // 重みが無ければ staging 0。
    let empty = flash_budget(WeightTotals::default(), 4, 128, 4_096, false);
    assert_eq!(empty.staging_peak, 0);
}

/// バイト項は totals をそのまま写し、arena は q4 フラグだけで決まる。
#[test]
fn budget_copies_totals_and_gates_arena_on_q4() {
    let t = totals(123, 456, 789, 64, 32);
    let no_q4 = flash_budget(t, 1, 1, 1, false);
    assert_eq!(no_q4.weights_dev, 123);
    assert_eq!(no_q4.weights_dev_tensors, t.dev_tensors);
    assert_eq!(no_q4.host_weights, 456);
    assert_eq!(no_q4.experts_ram, 789);
    assert_eq!(no_q4.arena_dev, 0);
    assert_eq!(no_q4.max_ctx, 1);
    let with_q4 = flash_budget(t, 1, 1, 1, true);
    assert_eq!(with_q4.arena_dev, SCRATCH_ARENA_CHUNK);
    assert_eq!(with_q4.arena_dev, 1 << 30, "arena は 1 GiB チャンク");
    // arena 以外は q4 フラグで変わらない。
    assert_eq!(with_q4.weights_dev, no_q4.weights_dev);
    assert_eq!(with_q4.staging_peak, no_q4.staging_peak);
    assert_eq!(with_q4.kv_host_max, no_q4.kv_host_max);
}

/// 巨大入力でも飽和して panic しない (usize::MAX 級の max_ctx / 層数)。
#[test]
fn budget_saturates_on_extreme_inputs() {
    let huge = WeightTotals {
        dev_bytes: u64::MAX,
        dev_tensors: usize::MAX,
        host_bytes: u64::MAX,
        host_tensors: usize::MAX,
        expert_bytes: u64::MAX,
        expert_tensors: usize::MAX,
        max_k: u64::MAX,
        max_n: 1,
    };
    let b = flash_budget(huge, usize::MAX, usize::MAX, usize::MAX, true);
    assert_eq!(b.kv_host_max, u64::MAX, "掛け算は飽和する");
    assert_eq!(b.staging_peak, u64::MAX, "足し算と 4 倍も飽和する");
    assert_eq!(b.weights_dev, u64::MAX);
    assert_eq!(b.host_weights, u64::MAX);
    assert_eq!(b.experts_ram, u64::MAX);
    assert_eq!(b.arena_dev, SCRATCH_ARENA_CHUNK);
}

/// `n_full_layers` は切り上げで単調、区間 0 は 0 除算にしない。
#[test]
fn n_full_layers_is_monotone_and_handles_zero_interval() {
    let mut prev = 0;
    for n_layer in 0..=64usize {
        let v = n_full_layers(n_layer, 4);
        assert!(v >= prev, "n_layer={n_layer} で減った");
        prev = v;
    }
    assert_eq!(n_full_layers(64, 4), 16);
    assert_eq!(n_full_layers(65, 4), 17, "切り上げ");
    assert_eq!(n_full_layers(1, 8), 1);
    assert_eq!(n_full_layers(0, 4), 0);
    assert_eq!(n_full_layers(48, 0), 0);
    // 区間を広げると full 層は減る (単調非増加)。
    let mut prev = usize::MAX;
    for interval in 1..=16usize {
        let v = n_full_layers(48, interval);
        assert!(v <= prev, "interval={interval} で増えた");
        prev = v;
    }
}

// ---------------------------------------------------------------------------
// classify_weights: 分割の不変条件
// ---------------------------------------------------------------------------

/// 空入力は全 0。本数は常に保存される (dev + host + expert = 入力数)。
#[test]
fn classify_empty_and_conserves_counts() {
    let empty = classify_weights(std::iter::empty::<(&str, GgmlType, [u64; 4], u64)>());
    assert_eq!(empty, WeightTotals::default());

    let rows = vec![
        row("blk.0.attn_q.weight", GgmlType::Q8_0, 4_096, 4_096, 1_000),
        row("blk.0.attn_k.weight", GgmlType::IQ3S, 4_096, 1_024, 900),
        row(
            "blk.0.ffn_gate_exps.weight",
            GgmlType::Q4K,
            4_096,
            2_048,
            800,
        ),
        row(
            "blk.0.ffn_down_exps.weight",
            GgmlType::Q5K,
            4_096,
            2_048,
            700,
        ),
        row("blk.0.ffn_gate_inp.weight", GgmlType::F32, 4_096, 8, 600),
        row("output_norm.weight", GgmlType::Bf16, 4_096, 1, 500),
    ];
    let w = classify_weights(rows.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(
        w.dev_tensors + w.host_tensors + w.expert_tensors,
        rows.len(),
        "分類は本数を保存する"
    );
    assert_eq!((w.dev_tensors, w.host_tensors, w.expert_tensors), (2, 2, 2));
    assert_eq!(
        w.dev_bytes,
        1_000 + 1_024 * (4_096 / 32 * 34),
        "Q8_0 は nbytes のまま + IQ3S は Q8_0 行長"
    );
    assert_eq!(w.host_bytes, 1_100, "F32 + BF16 の nbytes");
    assert_eq!(w.expert_bytes, 1_500);
}

/// expert 判定は `_exps.weight` の接尾辞だけ。接尾辞違いは通常の重みとして扱う。
#[test]
fn expert_detection_is_suffix_only() {
    for name in ["blk.0.ffn_gate_exps.weight", "ffn_down_exps.weight"] {
        assert!(is_expert_weight(name), "{name}");
    }
    for name in [
        "blk.0.ffn_gate_exps.weight.bak",
        "blk.0.ffn_gate_exps.weight0",
        "blk.0.attn_q.weight",
        "exps.weight",
    ] {
        assert!(!is_expert_weight(name), "{name}");
    }
    // expert は量子型でもデバイス側へ行かない (Q8_0 でも expert が優先)。
    let w = classify_weights([(
        "blk.0.ffn_gate_exps.weight",
        GgmlType::Q8_0,
        [4_096, 8, 1, 1],
        77,
    )]);
    assert_eq!((w.expert_tensors, w.expert_bytes), (1, 77));
    assert_eq!((w.dev_tensors, w.dev_bytes), (0, 0));
    assert_eq!(
        (w.max_k, w.max_n),
        (0, 0),
        "expert の次元は staging に入らない"
    );
    // 接尾辞違いは Q6K → Q8_0 行長でデバイス側。
    let bak = classify_weights([(
        "blk.0.ffn_gate_exps.weight.bak",
        GgmlType::Q6K,
        [4_096, 8, 1, 1],
        1,
    )]);
    assert_eq!((bak.expert_tensors, bak.dev_tensors), (0, 1));
    assert_eq!(bak.dev_bytes, 8 * (4_096 / 32 * 34));
}

/// デバイス型 4 種は nbytes をそのまま、host 型 3 種は nbytes をそのまま数える。
#[test]
fn device_and_host_types_use_their_own_accounting() {
    for ty in [GgmlType::Q8_0, GgmlType::Q5_1, GgmlType::Q4K, GgmlType::Q5K] {
        assert!(is_device_weight(ty), "{ty:?}");
        assert!(!is_requantized_to_q8(ty), "{ty:?}");
        let w = classify_weights([("w", ty, [256, 3, 1, 1], 555)]);
        assert_eq!((w.dev_tensors, w.dev_bytes), (1, 555), "{ty:?}");
        assert_eq!((w.host_tensors, w.host_bytes), (0, 0), "{ty:?}");
    }
    for ty in [GgmlType::F32, GgmlType::F16, GgmlType::Bf16] {
        assert!(!is_device_weight(ty), "{ty:?}");
        assert!(!is_requantized_to_q8(ty), "{ty:?}");
        let w = classify_weights([("w", ty, [256, 3, 1, 1], 555)]);
        assert_eq!((w.host_tensors, w.host_bytes), (1, 555), "{ty:?}");
        assert_eq!((w.dev_tensors, w.dev_bytes), (0, 0), "{ty:?}");
    }
}

/// requant 型は Q8_0 の行長で見積り、k が 32 の倍数でない / n=0 なら host へ落ちる。
#[test]
fn requant_estimate_uses_q8_row_bytes_and_falls_back_to_host() {
    for ty in [GgmlType::Q4_0, GgmlType::Q6K, GgmlType::IQ3S] {
        assert!(is_requantized_to_q8(ty), "{ty:?}");
        let k = 2_048u64;
        let n = 5u64;
        let w = classify_weights([("w", ty, [k, n, 1, 1], 1)]);
        assert_eq!(w.dev_tensors, 1, "{ty:?}");
        assert_eq!(w.dev_bytes, n * (k / 32 * 34), "{ty:?} は Q8_0 行長");
        assert_eq!(w.host_bytes, 0, "{ty:?}: 元の nbytes を二重計上しない");
        assert_eq!((w.max_k, w.max_n), (k, n), "{ty:?}");
    }
    // k が 32 の倍数でない → 作り直せないので host (元の nbytes)。
    let odd = classify_weights([("w", GgmlType::IQ3S, [1_000, 8, 1, 1], 12_345)]);
    assert_eq!((odd.host_tensors, odd.host_bytes), (1, 12_345));
    assert_eq!((odd.dev_tensors, odd.dev_bytes), (0, 0));
    // n = 0 も host 側 (0 バイトの見積りを作らない)。
    let zero_n = classify_weights([("w", GgmlType::Q6K, [2_048, 0, 1, 1], 12_345)]);
    assert_eq!((zero_n.host_tensors, zero_n.host_bytes), (1, 12_345));
    assert_eq!((zero_n.dev_tensors, zero_n.dev_bytes), (0, 0));
}

/// `max_k` / `max_n` はデバイス側 (requant 含む) の次元だけから取る。
#[test]
fn max_dims_come_only_from_device_side_tensors() {
    let rows = vec![
        row("blk.0.attn_q.weight", GgmlType::Q8_0, 1_024, 4_096, 1),
        row("blk.0.attn_k.weight", GgmlType::IQ3S, 8_192, 512, 1),
        row(
            "blk.0.ffn_gate_inp.weight",
            GgmlType::F32,
            65_536,
            65_536,
            1,
        ),
        row(
            "blk.0.ffn_gate_exps.weight",
            GgmlType::Q4K,
            65_536,
            65_536,
            1,
        ),
    ];
    let w = classify_weights(rows.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(w.max_k, 8_192, "host / expert の 65536 を混ぜない");
    assert_eq!(w.max_n, 4_096);
    // デバイス側が 1 本も無ければ 0。
    let host_only = classify_weights([
        ("a", GgmlType::F32, [1_000, 2_000, 1, 1], 1),
        ("b", GgmlType::IQ3S, [1_000, 2_000, 1, 1], 1), // k%32!=0 → host
    ]);
    assert_eq!((host_only.max_k, host_only.max_n), (0, 0));
}

/// 分類は入力順に依存しない (同じ集合なら同じ合計)。
#[test]
fn classify_is_order_independent() {
    let mut rows = vec![
        row("a.weight", GgmlType::Q8_0, 4_096, 4_096, 10),
        row("b.weight", GgmlType::IQ3S, 2_048, 1_024, 20),
        row("c_exps.weight", GgmlType::Q5K, 4_096, 8, 30),
        row("d.weight", GgmlType::F32, 4_096, 16, 40),
    ];
    let forward = classify_weights(rows.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    rows.reverse();
    let backward = classify_weights(rows.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(forward, backward);
    assert_eq!(forward.dev_tensors, 2);
    assert_eq!(forward.host_tensors, 1);
    assert_eq!(forward.expert_tensors, 1);
    assert_eq!(forward.max_k, 4_096);
    assert_eq!(forward.max_n, 4_096);
}

/// `q8_0_row_bytes` の境界 (0 / 32 未満 / 32 の倍数)。
#[test]
fn q8_row_bytes_boundaries() {
    assert_eq!(q8_0_row_bytes(0), None);
    assert_eq!(q8_0_row_bytes(1), None);
    assert_eq!(q8_0_row_bytes(31), None);
    assert_eq!(q8_0_row_bytes(32), Some(34));
    assert_eq!(q8_0_row_bytes(64), Some(68));
    assert_eq!(q8_0_row_bytes(4_096), Some(4_352));
    assert_eq!(q8_0_row_bytes(33), None, "端数は切り捨てない (None)");
}

/// 予約余裕は 0 でない (空き VRAM 計算の床が消えない)。
#[test]
fn reserve_margin_is_positive() {
    assert!(GPU_W_RESERVE_MB > 0);
    assert_eq!(GPU_W_RESERVE_MB, 256);
}
