//! task 3087: MTP draft head の予算計画 ([`plan_mtp_budget`]) を
//! 4 GiB..192 GiB の VRAM 段で掃き、[`plan_gpu_config`] との相互作用を監査する。
//!
//! 対象は `denno_engine::auto_config` の純関数だけ (env も GPU も読まない)。
//! 実モデル・実カードは使わず、MiB の整数だけで回すので決定的・高速。
//!
//! 固定する不変条件:
//!
//! 1. MTP は dense / expert の予算を 1 MiB も動かさない
//!    (`dense_mb` / `expert_mb` は [`plan_gpu_config`] の値と一致)。
//!    つまり draft head の配分が dense を飢えさせない。
//! 2. `head + kv + headroom == free`、`free = usable - dense - expert` (飽和)。
//!    `headroom` は常に 0 以上 (引き算はすべて飽和)。
//! 3. `head_mb` は 0 か `head_need_mb` のどちらか (部分常駐しない)。
//! 4. `dense` / `free` / `head` は VRAM に対して単調非減少。
//!    `expert` の減少は dense のワーキングセット床が発火する 7,680 MiB の
//!    1 段だけ (既存の計画の既知の例外。ここでは値をアンカーで縛る)。
//! 5. 予算の和は「使える VRAM の 112%」(40% + 72%) を超えない。
//! 6. u64 の極端な入力でも panic / overflow しない (release でも debug でも)。

use denno_engine::auto_config::{
    plan_gpu_config, plan_mtp_budget, ModelQuant, MtpBudget, DENSE_WORKING_SET_MB, EXPERT_CAP_MB,
    MIN_EXPERT_MB, PLAN_RESERVE_MB, WEIGHT_CAP_MB,
};
use denno_engine::model::mtp::{expected_tensor_shapes, MtpConfig};

const GIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const RAM_64G: u64 = 64 * GIB;

/// UD-Q4_K_XL (111 GB) と UD-IQ3_XXS (84 GB) のファイル長。
const M_Q4: u64 = 111_000_000_000;
const M_Q3: u64 = 84_000_000_000;

/// 実形 `mtp.safetensors` のホスト f32 (expert を除く) 常駐量。
const HEAD_BYTES: u64 = 362_273_792;
/// その MiB 切り上げ = 346。
const HEAD_MB: u64 = (HEAD_BYTES + MIB - 1) / MIB;
/// `MtpConfig::qwen38_flash_next` の KV 1 位置 (k + v、f32)。
const KV_ROW_BYTES: u64 = 4096;

fn models() -> [(u64, ModelQuant); 2] {
    [(M_Q4, ModelQuant::Q4), (M_Q3, ModelQuant::Q3)]
}

/// 4 GiB..192 GiB を 256 MiB 刻み。7,680 MiB (dense 床の段) を含む。
fn tiers() -> Vec<u64> {
    (4 * GIB..=192 * GIB).step_by(256).collect()
}

fn plan(vram: u64, bytes: u64, q: ModelQuant) -> MtpBudget {
    plan_mtp_budget(vram, RAM_64G, bytes, q, HEAD_MB, KV_ROW_BYTES, 8192)
}

/// 全段で成り立つべき会計の恒等式。
fn check_accounting(b: &MtpBudget, ctx: &str) {
    assert_eq!(
        b.usable_mb,
        b.vram_mb.saturating_sub(PLAN_RESERVE_MB),
        "{ctx}: usable"
    );
    let planned = b.dense_mb.saturating_add(b.expert_mb);
    assert_eq!(
        b.free_mb,
        b.usable_mb.saturating_sub(planned),
        "{ctx}: free = usable - dense - expert (飽和)"
    );
    assert_eq!(
        b.overcommit_mb,
        planned.saturating_sub(b.usable_mb),
        "{ctx}: overcommit"
    );
    assert_eq!(
        b.head_mb
            .saturating_add(b.kv_mb)
            .saturating_add(b.headroom_mb),
        b.free_mb,
        "{ctx}: head + kv + headroom == free"
    );
    assert!(
        b.head_mb == 0 || b.head_mb == b.head_need_mb,
        "{ctx}: head は all-or-nothing ({} / {})",
        b.head_mb,
        b.head_need_mb
    );
    assert!(b.kv_mb <= b.kv_need_mb, "{ctx}: kv > kv_need");
    assert_eq!(
        b.planned_mb(),
        planned.saturating_add(b.head_mb).saturating_add(b.kv_mb),
        "{ctx}: planned_mb"
    );
    // 予算の和は式の係数 40% + 72% = 112% 以内。
    assert!(
        planned <= b.usable_mb.saturating_mul(112) / 100,
        "{ctx}: dense+expert={planned} > usable*1.12"
    );
    // 空きを超えて要求しない。
    assert!(
        b.head_mb.saturating_add(b.kv_mb) <= b.free_mb,
        "{ctx}: MTP が空きを超えた"
    );
}

#[test]
fn sweep_4gib_to_192gib_holds_plan_invariants() {
    let mut n = 0;
    let mut tight_tiers = 0;
    for (bytes, q) in models() {
        let mut prev: Option<MtpBudget> = None;
        for vram in tiers() {
            let ctx = format!("vram={vram} {q:?}");
            let b = plan(vram, bytes, q);
            let base = plan_gpu_config(vram, RAM_64G, bytes, q);

            // 1. MTP は dense / expert を動かさない。
            assert_eq!(b.dense_mb, base.gpu_weight_mb, "{ctx}: dense");
            assert_eq!(b.expert_mb, base.expert_vram_mb, "{ctx}: expert");
            assert!(b.dense_mb <= WEIGHT_CAP_MB, "{ctx}: dense cap");
            assert!(b.expert_mb <= EXPERT_CAP_MB, "{ctx}: expert cap");
            assert!(
                b.expert_mb == 0 || b.expert_mb >= MIN_EXPERT_MB,
                "{ctx}: expert が中途半端"
            );

            // 2. 会計の恒等式と非負の headroom。
            check_accounting(&b, &ctx);

            // 3. dense の飢餓なし: ワーキングセットが物理的に収まる段では
            //    必ずワーキングセット以上。収まらない段でも式 (40%) を下回らない。
            let usable = b.usable_mb;
            assert!(
                b.dense_mb >= DENSE_WORKING_SET_MB.min(usable)
                    || b.dense_mb >= usable.saturating_mul(40) / 100,
                "{ctx}: dense={} が床も式も下回る (usable={usable})",
                b.dense_mb
            );
            if usable >= DENSE_WORKING_SET_MB + MIN_EXPERT_MB && b.vram_mb <= 16 * GIB + 256 {
                // 既存の dense ワーキングセット床が効く段 (8 GiB..16.25 GiB)。
                assert!(
                    b.dense_mb >= DENSE_WORKING_SET_MB,
                    "{ctx}: 床の段で dense がワーキングセット未満"
                );
                tight_tiers += 1;
            }

            // 4. 単調性。expert の減少は 7,680 MiB の 1 段だけ。
            if let Some(p) = prev.as_ref() {
                assert!(
                    b.dense_mb >= p.dense_mb,
                    "{ctx}: dense が {} -> {} で減った",
                    p.dense_mb,
                    b.dense_mb
                );
                assert!(
                    b.free_mb >= p.free_mb,
                    "{ctx}: free が {} -> {} で減った",
                    p.free_mb,
                    b.free_mb
                );
                assert!(
                    b.head_mb >= p.head_mb,
                    "{ctx}: head が減った ({} -> {})",
                    p.head_mb,
                    b.head_mb
                );
                if b.expert_mb < p.expert_mb {
                    assert_eq!(
                        vram,
                        DENSE_WORKING_SET_MB + MIN_EXPERT_MB + PLAN_RESERVE_MB,
                        "{ctx}: expert の減少は 7,680 MiB だけ ({} -> {})",
                        p.expert_mb,
                        b.expert_mb
                    );
                    assert!(
                        b.dense_mb >= DENSE_WORKING_SET_MB,
                        "{ctx}: 床の発火後は dense がワーキングセット以上"
                    );
                    assert!(
                        b.expert_mb >= MIN_EXPERT_MB,
                        "{ctx}: 床の発火後も expert は下限以上"
                    );
                }
            }
            prev = Some(b);
            n += 1;
        }
    }
    assert!(n >= 1500, "監査点が少なすぎる: {n}");
    assert!(tight_tiers > 0, "dense 床の分岐が一度も発火していない");
}

#[test]
fn mtp_head_is_all_or_nothing_and_appears_at_34_75_gib() {
    for (bytes, q) in models() {
        let mut prev_head = 0;
        for vram in tiers() {
            let b = plan(vram, bytes, q);
            assert!(b.head_mb >= prev_head, "vram={vram} {q:?}: head 非単調");
            prev_head = b.head_mb;
            if vram < 35_584 {
                assert_eq!(b.head_mb, 0, "vram={vram} {q:?}: 空きが無いのに head");
                assert!(!b.head_resident(), "vram={vram} {q:?}: resident フラグ");
            } else {
                assert_eq!(b.head_mb, HEAD_MB, "vram={vram} {q:?}: head が載る");
                assert!(b.head_resident(), "vram={vram} {q:?}: resident フラグ");
            }
        }
    }
    // 35,584 MiB は 34.75 GiB。ここが「head 346 MiB が載る最初の段」。
    let first = plan(35_584, M_Q4, ModelQuant::Q4);
    assert_eq!(first.free_mb, 560);
    assert_eq!(first.head_mb, HEAD_MB);
    // 4096 B/位置 * 8192 位置 = 32 MiB。
    assert_eq!(first.kv_mb, 32);
    assert_eq!(first.headroom_mb, 560 - HEAD_MB - 32);
    let before = plan(35_584 - 256, M_Q4, ModelQuant::Q4);
    assert_eq!(before.free_mb, 304);
    assert_eq!(before.head_mb, 0);

    // head が要らない (0) なら常に 0。
    let zero = plan_mtp_budget(
        48 * GIB,
        RAM_64G,
        M_Q4,
        ModelQuant::Q4,
        0,
        KV_ROW_BYTES,
        8192,
    );
    assert_eq!(zero.head_mb, 0);
    assert!(!zero.head_resident());
    // 大きすぎる head は部分常駐しない (0 のまま、空きは KV へ)。
    let huge = plan_mtp_budget(
        48 * GIB,
        RAM_64G,
        M_Q4,
        ModelQuant::Q4,
        u64::MAX,
        KV_ROW_BYTES,
        8192,
    );
    assert_eq!(huge.head_mb, 0);
    assert_eq!(huge.kv_mb, 32);
    assert_eq!(huge.headroom_mb, huge.free_mb - 32);
}

#[test]
fn kv_budget_fills_the_leftover_after_head() {
    let b = plan_mtp_budget(
        48 * GIB,
        RAM_64G,
        M_Q4,
        ModelQuant::Q4,
        HEAD_MB,
        KV_ROW_BYTES,
        131_072,
    );
    assert_eq!(b.usable_mb, 48 * GIB - PLAN_RESERVE_MB);
    assert_eq!(b.dense_mb, 12_000);
    assert_eq!(b.expert_mb, 22_000);
    assert_eq!(b.free_mb, 14_128);
    assert_eq!(b.head_mb, HEAD_MB);
    // 4096 B/位置 * 131,072 位置 = 512 MiB。
    assert_eq!(b.kv_need_mb, 512);
    assert_eq!(b.kv_mb, 512);
    assert_eq!(b.headroom_mb, 14_128 - HEAD_MB - 512);

    // KV が空きより大きい: 空きの残りだけ (head を優先)。
    let capped = plan_mtp_budget(
        48 * GIB,
        RAM_64G,
        M_Q4,
        ModelQuant::Q4,
        HEAD_MB,
        KV_ROW_BYTES,
        u64::MAX,
    );
    assert_eq!(capped.kv_mb, capped.free_mb - HEAD_MB);
    assert_eq!(capped.headroom_mb, 0);
    assert!(capped.kv_need_mb > capped.kv_mb);

    // 0 入力: KV 不要 / 行長 0。
    for (row, ctx) in [(KV_ROW_BYTES, 0u64), (0, 131_072)] {
        let z = plan_mtp_budget(48 * GIB, RAM_64G, M_Q4, ModelQuant::Q4, HEAD_MB, row, ctx);
        assert_eq!(z.kv_need_mb, 0, "row={row} ctx={ctx}");
        assert_eq!(z.kv_mb, 0, "row={row} ctx={ctx}");
        assert_eq!(z.headroom_mb, z.free_mb - HEAD_MB);
    }
    // 1 バイトでも 1 MiB に切り上げる (0 と数えない)。
    let tiny = plan_mtp_budget(48 * GIB, RAM_64G, M_Q4, ModelQuant::Q4, HEAD_MB, 1, 1);
    assert_eq!(tiny.kv_need_mb, 1);
    assert_eq!(tiny.kv_mb, 1);
}

#[test]
fn documented_7680_expert_step_is_preserved() {
    let before = plan_mtp_budget(
        DENSE_WORKING_SET_MB + MIN_EXPERT_MB + PLAN_RESERVE_MB - 1,
        RAM_64G,
        M_Q4,
        ModelQuant::Q4,
        HEAD_MB,
        KV_ROW_BYTES,
        8192,
    );
    let after = plan_mtp_budget(
        DENSE_WORKING_SET_MB + MIN_EXPERT_MB + PLAN_RESERVE_MB,
        RAM_64G,
        M_Q4,
        ModelQuant::Q4,
        HEAD_MB,
        KV_ROW_BYTES,
        8192,
    );
    assert_eq!(before.dense_mb, 2_662);
    assert_eq!(before.expert_mb, 4_791);
    assert_eq!(after.dense_mb, DENSE_WORKING_SET_MB);
    assert_eq!(after.expert_mb, MIN_EXPERT_MB);
    // 段の両側とも空きは 0 (MTP は入れない)。
    assert_eq!(before.free_mb, 0);
    assert_eq!(after.free_mb, 0);
    assert_eq!(before.head_mb, 0);
    assert_eq!(after.head_mb, 0);
}

#[test]
fn extreme_inputs_saturate_and_stay_deterministic() {
    let vrams = [0u64, 1, 1024, 4096, u64::MAX];
    let rams = [0u64, u64::MAX];
    let model_bytes = [0u64, 1, u64::MAX];
    let heads = [0u64, 1, HEAD_MB, u64::MAX];
    let rows = [0u64, 1, KV_ROW_BYTES, u64::MAX];
    let ctxs = [0u64, 1, 8192, u64::MAX];
    let mut n = 0;
    for &vram in &vrams {
        for &ram in &rams {
            for &mb in &model_bytes {
                for &head in &heads {
                    for &row in &rows {
                        for &ctx in &ctxs {
                            let b = plan_mtp_budget(vram, ram, mb, ModelQuant::Q3, head, row, ctx);
                            let ctxs_fmt =
                                format!("v={vram} r={ram} m={mb} h={head} row={row} c={ctx}");
                            check_accounting(&b, &ctxs_fmt);
                            // 同じ入力なら同じ計画 (決定性)。
                            assert_eq!(
                                b,
                                plan_mtp_budget(vram, ram, mb, ModelQuant::Q3, head, row, ctx),
                                "{ctxs_fmt}: 非決定的"
                            );
                            n += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(n, 5 * 2 * 3 * 4 * 4 * 4);
}

#[test]
fn mtp_config_sizes_match_the_reference_shapes() {
    let cfg = MtpConfig::qwen38_flash_next();
    assert_eq!(cfg.resident_f32_bytes(), HEAD_BYTES);
    assert_eq!((HEAD_BYTES + MIB - 1) / MIB, 346);
    assert_eq!(cfg.kv_row_bytes(), KV_ROW_BYTES);
    // 2 (k+v) * n_head_kv * head_dim * 4。
    assert_eq!(
        cfg.kv_row_bytes(),
        2 * cfg.n_head_kv as u64 * cfg.head_dim as u64 * 4
    );

    // expert を除いた集合なので、全テンソルより必ず小さい。
    let all: u64 = expected_tensor_shapes(&cfg)
        .iter()
        .map(|(_, s)| s.iter().map(|&d| d as u64).product::<u64>() * 4)
        .sum();
    assert!(
        cfg.resident_f32_bytes() < all,
        "expert を除いていない ({} >= {all})",
        cfg.resident_f32_bytes()
    );
    // expert 2 本 (gate_up / down) を引いた差が実形の expert 分。
    let expert: u64 = expected_tensor_shapes(&cfg)
        .iter()
        .filter(|(name, _)| name.contains(".experts."))
        .map(|(_, s)| s.iter().map(|&d| d as u64).product::<u64>() * 4)
        .sum();
    assert_eq!(cfg.resident_f32_bytes() + expert, all);
    assert!(expert > 0, "expert テンソルが shape に無い");
}

#[test]
fn mtp_budget_does_not_change_gpu_weight_or_expert_env_values() {
    // auto_config の env 語彙 (plan_env_pairs) と突き合わせ、MTP 計画が
    // dense / expert の値を書き換えないことを代表段で確かめる。
    for gb in [4u64, 8, 12, 16, 24, 32, 48, 96, 192] {
        let vram = gb * GIB;
        let base = plan_gpu_config(vram, RAM_64G, M_Q4, ModelQuant::Q4);
        let b = plan_mtp_budget(
            vram,
            RAM_64G,
            M_Q4,
            ModelQuant::Q4,
            HEAD_MB,
            KV_ROW_BYTES,
            8192,
        );
        assert_eq!(b.dense_mb, base.gpu_weight_mb, "{gb} GiB: dense");
        assert_eq!(b.expert_mb, base.expert_vram_mb, "{gb} GiB: expert");
        assert_eq!(
            b.free_mb,
            b.usable_mb
                .saturating_sub(base.gpu_weight_mb + base.expert_vram_mb)
        );
    }
}
