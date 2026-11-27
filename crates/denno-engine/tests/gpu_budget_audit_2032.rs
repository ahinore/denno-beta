//! task 2032: `gpu_budget` / `mem_audit` の VRAM・RAM 会計の極端予算監査。
//!
//! 対象は公開されている純ロジックだけで、GPU も実 VRAM も env も読まない
//! (CPU-only・決定的)。`WeightLru` はデバイスに触らない記帳構造なので、
//! ここでは「極端な上限・極端なバイト数でも溢れない・停止する」ことだけを縛る。
//!
//! 縛るもの:
//! - u64 / usize の溢れ無し: 重み集計 (`classify_weights` / `merge_totals`)、
//!   Q8_0 行長、予算 1 行、台帳 1 表。
//! - 0 MiB VRAM / 1 GiB 未満 / 512 GiB 超の予算が、桁落ちせず単調に報告される。
//! - 0 層 / 巨大層数 / 極端な文脈長で 0 除算せず、飽和して panic しない。
//! - 見積り (`FlashBudget` の項) と報告 (`budget_line` / `table_lines` の MiB) が
//!   同じ丸め規則で一致する。
//! - expert 予算 (`card_expert_cap*`) が 0 空き・余裕超過・巨大値で単調。
//!
//! `cargo test --release -p denno-engine --test gpu_budget_audit_2032`。

use denno_engine::gpu_budget::{
    budget_line, classify_weights, flash_budget, merge_totals, n_full_layers, parse_weight_cap_mb,
    plan_weight_evictions, q8_0_row_bytes, WeightLru, WeightTotals, SCRATCH_ARENA_CHUNK,
};
use denno_engine::kquant::GgmlType;
use denno_engine::mem_audit::{
    card_expert_cap, card_expert_cap_from_free, card_expert_cap_from_free_with, parse_card_budget,
    parse_fill_free, table_lines, VRAM_RESERVE_MB_DEFAULT,
};

/// 1 MiB (バイト)。
const MB: u64 = 1 << 20;

/// `budget_line` の MiB 丸め (0.5 で切り上げ・飽和) を写した参照実装。
fn mib_half_up(bytes: u64) -> u64 {
    bytes.saturating_add(1 << 19) >> 20
}

/// `mem_audit` の MiB 丸め (切り上げ。0 は 0) を写した参照実装。
fn mib_ceil(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(1 << 20)
    }
}

/// `classify_weights` に渡す 1 行 (dims = [k, n, 1, 1])。
fn row(name: &str, ty: GgmlType, k: u64, n: u64, nbytes: u64) -> (String, GgmlType, [u64; 4], u64) {
    (name.to_string(), ty, [k, n, 1, 1], nbytes)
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
// u64 の溢れ無し: 重み集計
// ---------------------------------------------------------------------------

/// 極端な `nbytes` を積んでもデバイス / ホスト / expert の各合計は飽和し、
/// 回り込まない (飽和しなければ `u64::MAX + u64::MAX` は `u64::MAX - 1` になる)。
#[test]
fn classify_weight_totals_saturate_instead_of_wrapping() {
    let dev = vec![
        row("blk.0.attn_q.weight", GgmlType::Q8_0, 32, 1, u64::MAX),
        row("blk.1.attn_q.weight", GgmlType::Q5K, 32, 1, u64::MAX),
    ];
    let w = classify_weights(dev.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(w.dev_tensors, 2);
    assert_eq!(w.dev_bytes, u64::MAX, "デバイス側の合計が回り込んだ");

    let host = vec![
        row("blk.0.ffn_gate_inp.weight", GgmlType::F32, 32, 1, u64::MAX),
        row("output_norm.weight", GgmlType::Bf16, 32, 1, u64::MAX),
    ];
    let w = classify_weights(host.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(w.host_tensors, 2);
    assert_eq!(w.host_bytes, u64::MAX, "ホスト側の合計が回り込んだ");

    let experts = vec![
        row("blk.0.ffn_gate_exps.weight", GgmlType::Q4K, 32, 1, u64::MAX),
        row("blk.1.ffn_down_exps.weight", GgmlType::Q4K, 32, 1, u64::MAX),
    ];
    let w = classify_weights(experts.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(w.expert_tensors, 2);
    assert_eq!(w.expert_bytes, u64::MAX, "expert 側の合計が回り込んだ");

    // 通常の値では従来どおりの和 (飽和が既定経路を変えない)。
    let normal = vec![
        row("a.weight", GgmlType::Q8_0, 32, 1, 1_000),
        row("b.weight", GgmlType::Q8_0, 32, 1, 2_000),
    ];
    let w = classify_weights(normal.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    assert_eq!(w.dev_bytes, 3_000);
}

/// Q8_0 行長は k が 32 の倍数で u64 の上限付近でも飽和し、無効な k は None。
#[test]
fn q8_row_bytes_saturates_and_rejects_invalid_k() {
    assert_eq!(q8_0_row_bytes(0), None, "k=0 は行長を定義しない");
    assert_eq!(q8_0_row_bytes(31), None, "32 の倍数でない");
    assert_eq!(q8_0_row_bytes(32), Some(34));
    assert_eq!(q8_0_row_bytes(2_048), Some(64 * 34));

    // 2^64 - 32 は 32 の倍数。34 * (2^59 - 1) は u64 を超える。
    let k = u64::MAX - 31;
    assert_eq!(k % 32, 0, "検査の前提");
    assert_eq!(
        q8_0_row_bytes(k),
        Some(u64::MAX),
        "行長の積が回り込んだ (飽和していない)"
    );

    // 32 の倍数の範囲で単調非減少。
    let mut prev = 0u64;
    for k in (32..=1 << 16).step_by(32) {
        let v = q8_0_row_bytes(k).expect("32 の倍数");
        assert!(v >= prev, "k={k} で行長が減った");
        prev = v;
    }
}

/// `merge_totals` のバイト和も飽和し、飽和しない範囲では結合順に依らない。
#[test]
fn merge_totals_saturates_and_is_order_independent() {
    let a = totals(u64::MAX, 1, 7, 64, 32);
    let b = totals(1, u64::MAX, 7, 128, 16);
    let m = merge_totals(a, b);
    assert_eq!(m.dev_bytes, u64::MAX, "dev の和が回り込んだ");
    assert_eq!(m.host_bytes, u64::MAX, "host の和が回り込んだ");
    assert_eq!(m.expert_bytes, 14, "通常の和は従来どおり");
    assert_eq!(m.dev_tensors, 2);
    assert_eq!((m.max_k, m.max_n), (128, 32), "max は最大値");

    // 結合順に依らない (通常値)。
    let (x, y, z) = (
        totals(100, 10, 1_000, 256, 64),
        totals(50, 5, 2_000, 128, 128),
        totals(25, 2, 4_000, 512, 32),
    );
    let left = merge_totals(merge_totals(x, y), z);
    let right = merge_totals(x, merge_totals(y, z));
    assert_eq!(left, right, "結合順で集計が変わった");
    assert_eq!(left.dev_bytes, 175);
    assert_eq!(left.expert_bytes, 7_000);
    assert_eq!(left.expert_tensors, 9);
}

// ---------------------------------------------------------------------------
// 0 MiB / 1 GiB 未満 / 512 GiB 超の VRAM
// ---------------------------------------------------------------------------

/// 重み 0 (VRAM 0 MiB 相当) の予算はデバイス項がすべて 0 で、1 行が崩れない。
#[test]
fn zero_vram_budget_has_zero_device_terms() {
    let b = flash_budget(WeightTotals::default(), 12, 512, 4_096, false);
    assert_eq!(b.weights_dev, 0);
    assert_eq!(b.weights_dev_tensors, 0);
    assert_eq!(b.staging_peak, 0);
    assert_eq!(b.arena_dev, 0);
    assert_eq!(b.host_weights, 0);
    assert_eq!(b.experts_ram, 0);
    // KV はホスト RAM 側なので、重み 0 でも文脈長に比例して残る。
    assert_eq!(b.kv_host_max, 12 * 4_096 * 512 * 2 * 4);

    let line = budget_line(&b);
    assert!(line.contains("weights=0 MiB (0 本)"), "{line}");
    assert!(line.contains("staging=0 MiB"), "{line}");
    assert!(line.contains("arena=0 MiB"), "{line}");
    assert!(line.contains("host_weights=0 MiB"), "{line}");
    assert!(line.contains("experts=0 MiB (mmap)"), "{line}");
}

/// 1 GiB 未満の重みでも丸めは 0.5 MiB 境界で切り上がり、値が落ちない。
#[test]
fn sub_gib_vram_rounds_at_the_half_mib_boundary() {
    for bytes in [0u64, 1, 524_287, 524_288, 300 * MB, 1_023 * MB] {
        let b = flash_budget(totals(bytes, 0, 0, 1, 1), 1, 1, 1, false);
        assert_eq!(b.weights_dev, bytes, "予算の項が値を変えた");
        let line = budget_line(&b);
        let want = mib_half_up(bytes);
        assert!(
            line.contains(&format!("weights={want} MiB (1 本)")),
            "bytes={bytes} want={want}: {line}"
        );
    }
}

/// 512 GiB 超 (600 GiB / 1 TiB) の重みが桁落ちせず、単調に報告される。
#[test]
fn over_512_gib_vram_is_reported_consistently() {
    let gib = 1u64 << 30;
    let mut prev = 0u64;
    for bytes in [512 * gib, 600 * gib, 1_024 * gib] {
        let b = flash_budget(totals(bytes, 0, 0, 1, 1), 12, 512, 65_536, false);
        assert_eq!(b.weights_dev, bytes, "大きい重みが切り詰められた");
        let want = mib_half_up(bytes);
        assert!(want >= prev, "報告 MiB が単調でない");
        prev = want;
        let line = budget_line(&b);
        assert!(
            line.contains(&format!("weights={want} MiB (1 本)")),
            "bytes={bytes} want={want}: {line}"
        );
    }
    // 1 TiB = 1,048,576 MiB。桁が落ちていないこと。
    assert_eq!(mib_half_up(1_024 * gib), 1_048_576);
}

/// 全項が u64::MAX でも予算 1 行は飽和して panic しない。
#[test]
fn budget_line_saturates_on_maximal_terms() {
    let b = flash_budget(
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
        usize::MAX,
        usize::MAX,
        usize::MAX,
        true,
    );
    assert_eq!(b.weights_dev, u64::MAX);
    assert_eq!(b.staging_peak, u64::MAX);
    assert_eq!(b.kv_host_max, u64::MAX);
    assert_eq!(b.arena_dev, SCRATCH_ARENA_CHUNK);
    let line = budget_line(&b);
    let m = mib_half_up(u64::MAX);
    assert!(line.contains(&format!("weights={m} MiB")), "{line}");
    assert!(line.contains(&format!("staging={m} MiB")), "{line}");
    assert!(line.contains(&format!("kv={m} MiB")), "{line}");
    assert!(!line.contains('\n'), "1 行でない: {line}");
}

// ---------------------------------------------------------------------------
// 0 層 / 巨大層数 / 極端な文脈長 (0 除算と飽和)
// ---------------------------------------------------------------------------

/// `n_full_layers` は 0 層で 0、区間 0 で 0 除算せず、巨大層数でも飽和しない。
#[test]
fn n_full_layers_handles_zero_and_huge_layer_counts() {
    assert_eq!(n_full_layers(0, 4), 0);
    assert_eq!(n_full_layers(0, 0), 0, "0 層 + 区間 0");
    for n in [1usize, 47, 48, 49, 1_024] {
        assert_eq!(n_full_layers(n, 0), 0, "区間 0 は 0 除算にしない");
        assert_eq!(n_full_layers(n, 1), n, "区間 1 は全層 full");
    }
    assert_eq!(n_full_layers(usize::MAX, 4), usize::MAX.div_ceil(4));
    assert_eq!(n_full_layers(usize::MAX, 1), usize::MAX);
}

/// 0 層 / 巨大層数で KV は 0 / 飽和し、他項は動かない。
#[test]
fn flash_budget_handles_zero_and_huge_layer_counts() {
    let t = totals(123, 456, 789, 64, 32);
    let zero = flash_budget(t, 0, 512, 65_536, false);
    assert_eq!(zero.kv_host_max, 0, "full 層 0 で KV が残った");
    assert_eq!(zero.weights_dev, 123);
    assert_eq!(zero.staging_peak, (64 + 32) * 4);

    let huge = flash_budget(t, usize::MAX, usize::MAX, usize::MAX, false);
    assert_eq!(huge.kv_host_max, u64::MAX, "巨大層数で飽和していない");
    assert_eq!(huge.weights_dev, 123, "KV 以外の項が動いた");
    assert_eq!(huge.staging_peak, (64 + 32) * 4);
}

/// 極端な文脈長: 0 は 0、2 倍は 2 倍、usize::MAX は飽和。単調。
#[test]
fn extreme_context_lengths_saturate_and_stay_monotone() {
    let t = totals(1, 2, 3, 16, 8);
    assert_eq!(flash_budget(t, 12, 512, 0, false).kv_host_max, 0);
    let a = flash_budget(t, 12, 512, 16_384, false);
    let b = flash_budget(t, 12, 512, 32_768, false);
    assert_eq!(b.kv_host_max, a.kv_host_max * 2, "ctx 2 倍で KV 2 倍");

    let huge = flash_budget(t, 12, 512, usize::MAX, false);
    assert_eq!(huge.kv_host_max, u64::MAX, "極端な ctx で飽和していない");

    // 0 から 2^40 まで単調非減少。
    let mut prev = 0u64;
    for shift in 0..=40u32 {
        let ctx = 1usize << shift;
        let v = flash_budget(t, 12, 512, ctx, false).kv_host_max;
        assert!(v >= prev, "ctx=2^{shift} で KV が減った");
        prev = v;
    }
}

// ---------------------------------------------------------------------------
// 見積りと報告の一致
// ---------------------------------------------------------------------------

/// `flash_budget` は集計をそのまま写し、`budget_line` の MiB は同じ丸めで一致する。
#[test]
fn estimate_and_reported_line_agree() {
    let rows = vec![
        row("blk.0.attn_q.weight", GgmlType::Q8_0, 5_120, 6_144, 10_444_800),
        row("blk.0.attn_k.weight", GgmlType::IQ3S, 5_120, 1_024, 900_000),
        row(
            "blk.0.ffn_gate_inp.weight",
            GgmlType::F32,
            5_120,
            256,
            5_242_880,
        ),
        row(
            "blk.0.ffn_gate_exps.weight",
            GgmlType::Q4K,
            5_120,
            1_024,
            2_000_000,
        ),
    ];
    let w = classify_weights(rows.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    let b = flash_budget(w, 12, 512, 8_192, false);

    assert_eq!(b.weights_dev, w.dev_bytes, "重みの見積りが集計と違う");
    assert_eq!(b.weights_dev_tensors, w.dev_tensors);
    assert_eq!(b.host_weights, w.host_bytes);
    assert_eq!(b.experts_ram, w.expert_bytes);
    assert_eq!(
        b.staging_peak,
        w.max_k.saturating_add(w.max_n) * 4,
        "staging は (max_k + max_n) * 4"
    );
    assert_eq!(b.kv_host_max, 12 * 8_192 * 512 * 2 * 4);

    let line = budget_line(&b);
    let pairs = [
        ("weights", mib_half_up(w.dev_bytes)),
        ("staging", mib_half_up(b.staging_peak)),
        ("arena", mib_half_up(b.arena_dev)),
        ("kv", mib_half_up(b.kv_host_max)),
        ("host_weights", mib_half_up(w.host_bytes)),
        ("experts", mib_half_up(w.expert_bytes)),
    ];
    for (name, want) in pairs {
        assert!(
            line.contains(&format!("{name}={want} MiB")),
            "{name} の報告 {want} MiB が行に無い: {line}"
        );
    }
    assert!(line.contains(&format!("weights={} MiB ({} 本)", mib_half_up(w.dev_bytes), w.dev_tensors)));
}

/// パート分割しても合計は 1 回集計と一致する (会計の分割不変)。
#[test]
fn split_parts_sum_to_the_single_shot_total() {
    let all = vec![
        row("a.weight", GgmlType::Q8_0, 4_096, 4_096, 1_000_000),
        row("b.weight", GgmlType::IQ3S, 4_096, 1_024, 900_000),
        row("c_exps.weight", GgmlType::Q4K, 4_096, 2_048, 800_000),
        row("d.weight", GgmlType::F32, 4_096, 8, 700_000),
    ];
    let one = classify_weights(all.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    let (p1, p2) = all.split_at(2);
    let a = classify_weights(p1.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    let b = classify_weights(p2.iter().map(|r| (r.0.as_str(), r.1, r.2, r.3)));
    let merged = merge_totals(a, b);
    assert_eq!(merged, one, "パート分割で集計が変わった");
}

// ---------------------------------------------------------------------------
// mem_audit: 台帳 1 表の溢れ無しと会計の一致
// ---------------------------------------------------------------------------

/// 極端な総 VRAM でも `table_lines` は溢れず、dev used / ledger / sum が一致する。
#[test]
fn table_lines_saturates_on_extreme_device_and_rows() {
    // 総 MiB が usize::MAX >> 20 を超えると MiB -> バイト変換が溢れる。
    let tot_mib = (usize::MAX >> 20) + 1;
    let lines = table_lines("huge", Some((0, tot_mib)), &[]);
    let want = mib_ceil(usize::MAX);
    assert!(
        lines[0].contains(&format!("dev used {want} MiB")),
        "dev used が飽和していない: {:?}",
        lines[0]
    );
    assert!(
        !lines[0].contains("dev used 0 MiB"),
        "溢れて 0 に回り込んだ: {:?}",
        lines[0]
    );
    assert!(
        lines[0].contains(&format!("residual {want} MiB")),
        "residual が飽和していない: {:?}",
        lines[0]
    );

    // 2 行のバイト和が usize を超える: 合計は飽和し、回り込まない。
    let half = (usize::MAX >> 1) + 1;
    let rows = [("t2032:a", 1usize, half), ("t2032:b", 1usize, half)];
    let lines = table_lines("sum", None, &rows);
    let want = mib_ceil(usize::MAX);
    assert!(
        lines[0].contains(&format!("ledger {want} MiB (2 本)")),
        "合計が回り込んだ: {:?}",
        lines[0]
    );
    let sum = lines.last().expect("sum 行");
    assert!(
        sum.contains(&format!("{want} MiB")),
        "sum 行が合計と一致しない: {sum:?}"
    );
}

/// 512 GiB / 1 TiB 級のデバイス総量でも residual の会計が破綻しない。
#[test]
fn table_lines_handles_over_512_gib_device() {
    let gib_mib = 1_024usize; // 1 GiB = 1024 MiB
    for tot_mib in [512 * gib_mib, 600 * gib_mib, 1_024 * gib_mib] {
        let rows = [("t2032:w", 1usize, 8 * gib_mib << 20)];
        let lines = table_lines("big", Some((0, tot_mib)), &rows);
        assert!(
            lines[0].contains(&format!("total {tot_mib} MiB")),
            "{:?}",
            lines[0]
        );
        assert!(
            lines[0].contains(&format!("dev used {tot_mib} MiB")),
            "空き 0 で used が総量と一致しない: {:?}",
            lines[0]
        );
        // ledger 8 GiB は used より小さいので residual = used - ledger。
        let residual_mib = tot_mib - 8 * gib_mib;
        assert!(
            lines[0].contains(&format!("residual {residual_mib} MiB")),
            "{:?}",
            lines[0]
        );
    }
}

/// 台帳がデバイス使用量を超えても residual は 0 で止まる (アンダーフローしない)。
#[test]
fn table_lines_residual_saturates_at_zero() {
    let rows = [("t2032:big", 1usize, 16 * MB as usize)];
    let lines = table_lines("over", Some((1024, 1024)), &rows);
    assert!(lines[0].contains("dev used 0 MiB"), "{:?}", lines[0]);
    assert!(lines[0].contains("residual 0 MiB"), "{:?}", lines[0]);
    assert!(lines[0].contains("ledger 16 MiB (1 本)"), "{:?}", lines[0]);
}

// ---------------------------------------------------------------------------
// expert 予算 (カード実容量からの上限)
// ---------------------------------------------------------------------------

/// 0 空き・余裕超過・巨大値でも expert 上限は飽和して単調。
#[test]
fn expert_cap_edges_are_saturating_and_monotone() {
    let reserve = VRAM_RESERVE_MB_DEFAULT as usize * (1 << 20);
    let live = 10usize << 30;

    // 空き 0: 現在の expert 常駐より下がらない。
    assert_eq!(
        card_expert_cap_from_free(0, live, 0, reserve),
        live,
        "空き 0 で上限が live を割った"
    );
    // 空きが余裕未満: 増えない。
    assert_eq!(
        card_expert_cap_from_free_with(0, live, reserve / 2, reserve, true),
        live
    );
    // 空きが余裕ちょうど: 増えない。余裕 + 2 GiB: 2 GiB 増える。
    assert_eq!(
        card_expert_cap_from_free_with(0, live, reserve, reserve, true),
        live
    );
    assert_eq!(
        card_expert_cap_from_free_with(0, live, reserve + (2 << 30), reserve, true),
        live + (2 << 30)
    );

    // 総量が余裕未満: 0 で止まる (アンダーフローしない)。
    assert_eq!(card_expert_cap(0, reserve / 2, reserve, 0), 0);
    assert_eq!(card_expert_cap(1, 0, reserve, 0), 0, "env があっても 0");
    // 他者が総量を超えても 0。
    assert_eq!(card_expert_cap(0, 1 << 30, 0, usize::MAX), 0);
    // 巨大値は飽和する。
    assert_eq!(
        card_expert_cap(usize::MAX, usize::MAX, 0, 0),
        usize::MAX
    );
    assert_eq!(
        card_expert_cap_from_free_with(usize::MAX, usize::MAX, usize::MAX, 0, true),
        usize::MAX
    );

    // 空きに対して単調非減少。
    let mut prev = 0usize;
    for free in [0usize, reserve / 2, reserve, reserve + (1 << 30), 32usize << 30] {
        let cap = card_expert_cap_from_free_with(0, live, free, reserve, true);
        assert!(cap >= prev, "free={free} で上限が減った");
        prev = cap;
    }
}

/// 予算 env の解釈: 読めない値は既定、極端な数値はそのまま返す (飽和は呼び側)。
#[test]
fn budget_env_parsing_handles_extremes() {
    assert_eq!(parse_weight_cap_mb(None), 0);
    assert_eq!(parse_weight_cap_mb(Some("")), 0);
    assert_eq!(parse_weight_cap_mb(Some("-1")), 0, "負は無制限に倒す");
    assert_eq!(parse_weight_cap_mb(Some("8G")), 0, "読めない値は無制限");
    assert_eq!(parse_weight_cap_mb(Some(&u64::MAX.to_string())), u64::MAX);

    assert!(parse_card_budget(None, true));
    assert!(!parse_card_budget(None, false));
    assert!(parse_card_budget(Some("なにか"), true), "読めない値は既定");
    assert!(parse_fill_free(None, true));
    assert!(!parse_fill_free(Some("0"), true));
}

// ---------------------------------------------------------------------------
// WeightLru: 極端な上限・バイト数でも停止して会計が合う
// ---------------------------------------------------------------------------

/// 上限 1 バイト / 巨大バイト数でも記帳は飽和し、退避ループが停止する。
#[test]
fn lru_extreme_caps_terminate_and_keep_accounting() {
    // 上限 1 B に 2^62 B を入れる: 自分は落とさない (上限は超過のまま)。
    let giant = 1u64 << 62;
    let mut lru = WeightLru::new(1);
    assert!(lru.note_insert(1, giant).is_empty());
    assert_eq!(lru.used_bytes(), giant);
    // 2 本目で 1 が落ちる。ループは 1 回で止まる。
    assert_eq!(lru.note_insert(2, 1), vec![1]);
    assert_eq!(lru.used_bytes(), 1, "退避で巨大分が引かれていない");
    assert_eq!(lru.len(), 1);
    assert_eq!(lru.evicted_bytes(), giant);

    // 上限 u64::MAX: 和は飽和し、上限を超えないので 1 本も落ちない。
    let mut lru = WeightLru::new(u64::MAX);
    assert!(lru.note_insert(1, u64::MAX).is_empty());
    assert!(lru.note_insert(2, 1).is_empty(), "飽和した和が上限を超えた");
    assert_eq!(lru.used_bytes(), u64::MAX);
    assert_eq!(lru.len(), 2);
    assert_eq!(lru.evicted_tensors(), 0);

    // 0 バイトの記帳は合計を動かさない。
    let mut lru = WeightLru::new(0);
    lru.note_insert(7, 0);
    assert_eq!(lru.used_bytes(), 0);
    assert_eq!(lru.len(), 1);
    assert_eq!(lru.oldest_unpinned(7), None, "自分以外に候補がいない");
}

/// `plan_weight_evictions` は巨大な確保要求・0 空きでも停止し、自分を残す。
#[test]
fn plan_with_extreme_want_bytes_terminates() {
    // 上限は十分 (u64::MAX) なので、退避は空き VRAM の条件だけで決まる。
    let mut lru = WeightLru::new(u64::MAX);
    for uid in 1..=4u64 {
        assert!(lru.note_insert(uid, 10).is_empty());
    }
    // 確保要求 u64::MAX で floor は飽和し、空き 0 では全候補を落としても
    // 足りない。候補が尽きたら break する (無限ループにしない)。
    let victims = plan_weight_evictions(&mut lru, 99, u64::MAX, u64::MAX, Some(0));
    assert_eq!(victims, vec![1, 2, 3, 4], "古い順に全部落ちる: {victims:?}");
    assert!(lru.contains(99), "登録した本人を落とした");
    assert_eq!(lru.len(), 1);
    assert_eq!(
        lru.used_bytes(),
        u64::MAX - 40,
        "退避した 4 本 x 10 B が引かれていない"
    );
}
