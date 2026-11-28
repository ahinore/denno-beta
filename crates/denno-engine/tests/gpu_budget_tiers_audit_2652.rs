//! task 2652: `gpu_budget` と `auto_config` の**相互作用**の監査 (1 GiB..1 TiB)。
//!
//! 対象は公開の純ロジックだけで、GPU・実 VRAM・env を読まない (CPU-only・決定的)。
//!
//! 監査の軸:
//! - VRAM は 1 GiB 未満 / 1 GiB / 8-16 GiB の密な段 / 実カードの実測値 /
//!   180 GiB 以上 / 192-512 GiB / 1 TiB。`plan_gpu_config` の予算が
//!   `gpu_budget` の語彙 (MiB の env 文字列 → バイト上限 → LRU) へ**損失なく**
//!   渡り、その上限で LRU がカードを溢れさせないことを縛る。
//! - 量子は Q3 (dense 68%) / Q4 (dense 51%) の 2 種と、モデル未知 (0) /
//!   100 MB / 20 GB / 実モデル 2 種 (84 GB / 111 GB)。
//! - P2482 の回帰 (180 GiB 以上で expert が絶対上限 22,000 MiB に張り付く) を
//!   このファイルでも値で固定する。
//!
//! 監査で分かったこと (実バグでは無いが、境界の意味を縛る):
//! - `DENNO_GPU_WEIGHT_MB=0` は `gpu_budget` では「無制限」の sentinel で、
//!   `auto_config` が 0 を書くのは「使える VRAM が 0」の段だけ (vram <= 1,024 MiB)。
//!   つまり plan が 0 を書く段以外で、上限が黙って無制限になることは無い。
//!   この 1 段だけは LRU が退避しない (テストで明示)。
//! - 192-512 GiB のカードでも dense 12,000 / expert 22,000 MiB の絶対上限は
//!   動かない (P2482 は 12% 下限の誤爆だけを直した)。したがって実モデルの
//!   dense 56,794 MiB は巨大カードでも LRU の上限に切り詰められる。ここは
//!   **仕様**として縛り、変更は lab 実測が要るので REPORT に書く。
//!
//! `cargo test --release -p denno-engine --test gpu_budget_tiers_audit_2652`。

use denno_engine::auto_config::{
    plan_env_pairs, plan_gpu_config, GpuConfig, ModelQuant, DENSE_WORKING_SET_MB, EXPERT_CAP_MB,
    EXPERT_PCT, MID_VRAM_MB, MIN_EXPERT_MB, MIN_HIT_ZERO_FROM_MB, PLAN_RESERVE_MB,
    RAM_TIER_MAX_VRAM_MB, RAM_TIER_MIN_RAM_MB, SMALL_VRAM_MB, VRAM_TIER_SLACK_MB, WEIGHT_CAP_MB,
    WEIGHT_PCT,
};
use denno_engine::gpu_budget::{
    budget_line, parse_weight_cap_mb, plan_weight_evictions, FlashBudget, WeightLru,
    GPU_W_RESERVE_MB,
};

const GIB: u64 = 1024;
const MIB: u64 = 1 << 20;
const RAM_64G: u64 = 64 * GIB;
const M_Q3: u64 = 84_000_000_000;
const M_Q4: u64 = 111_000_000_000;

/// 実モデルの dense 側の本数 (auto_config の doc: UD-Q4_K_XL の dense 56,794 MiB が 499 本)。
const DENSE_TENSORS: usize = 499;

fn usable_of(vram: u64) -> u64 {
    vram.saturating_sub(PLAN_RESERVE_MB)
}

/// plan が `DENNO_GPU_WEIGHT_MB` に書く文字列 (env 経路の唯一の出口)。
fn weight_env(c: &GpuConfig) -> String {
    plan_env_pairs(c)
        .into_iter()
        .find(|(k, _)| *k == "DENNO_GPU_WEIGHT_MB")
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("DENNO_GPU_WEIGHT_MB が出ていない: vram={}", c.vram_mb))
}

/// `gpu_budget` が読むバイト上限 (plan の MiB 文字列 → `parse_weight_cap_mb` → バイト)。
fn cap_bytes(c: &GpuConfig) -> u64 {
    let raw = weight_env(c);
    parse_weight_cap_mb(Some(&raw)).saturating_mul(MIB)
}

/// 監査する VRAM の段 (MiB)。境界の前後 1 MiB と実カードの実測値を含める。
fn vram_tiers() -> Vec<u64> {
    let mut v = vec![
        0,
        1,
        255,
        256,
        512,
        1023,
        1024, // 使える VRAM が 0 になる最後の段
        1025, // ここから 1 MiB の予算が立つ
        2047,
        2048,
        2447,
        2448,
        4096,
        5631,
        5632,
        6655,
        6656,
        7679,
        7680,
        8191,
        8192,
        8192 + VRAM_TIER_SLACK_MB,
        9216,
        10240,
        10240 + VRAM_TIER_SLACK_MB,
        11264,
        12282,
        12288,
        16303,
        16376,
        16384,
        16639,
        16640,
        16641,
        17408,
        24564,
        24576,
        32607,
        32768,
        33000,
        49152,
        65536,
        81920,
        98304,
        131072,
        184320,
        184368,
        192 * GIB,
        196608,
        262144,
        512 * GIB,
        1024 * GIB,
    ];
    v.sort_unstable();
    v.dedup();
    v
}

fn models() -> [(u64, ModelQuant); 5] {
    [
        (0, ModelQuant::Q3),
        (100_000_000, ModelQuant::Q4),
        (20_000_000_000, ModelQuant::Q4),
        (M_Q3, ModelQuant::Q3),
        (M_Q4, ModelQuant::Q4),
    ]
}

/// 合成の dense デバイステンソル表 `(uid, bytes)`。
///
/// 本数と最大 1 本の比率だけを実モデル (499 本) に合わせ、バイト数は
/// 引数の合計から作る (実 GGUF は読まない)。最大 1 本 = 全体の 1.4%
/// (`token_embd` 級) で、残りを等分する。
fn dense_tensors(total_mb: u64) -> Vec<(u64, u64)> {
    let total = total_mb * MIB;
    if total == 0 {
        return Vec::new();
    }
    let largest = total * 14 / 1000;
    let n = DENSE_TENSORS as u64;
    let each = (total - largest) / (n - 1);
    let mut v = Vec::with_capacity(DENSE_TENSORS);
    v.push((0u64, largest));
    for i in 1..n {
        v.push((i, each));
    }
    // 端数は最大の 1 本へ寄せて合計を total に一致させる。
    let sum: u64 = v.iter().map(|(_, b)| b).sum();
    if sum < total {
        v[0].1 += total - sum;
    }
    v
}

/// LRU の 1 回の模擬結果。
struct Sim {
    used: u64,
    evicted_tensors: u64,
    evicted_bytes: u64,
    len: usize,
    pinned_alive: bool,
}

/// plan の上限 (`DENNO_GPU_WEIGHT_MB`) で dense テンソルを 1 本ずつ登録する模擬。
///
/// `plan_weight_evictions` は cuda.rs の登録経路と同じ関数で、空き VRAM も
/// 見る。`free_mb` は「カード総量 − LRU 記帳」で渡す (確保前の空きの近似)。
fn simulate(c: &GpuConfig, tensors: &[(u64, u64)], pin_first: bool) -> Sim {
    let cap = cap_bytes(c);
    let mut lru = WeightLru::new(cap);
    let mut pinned = false;
    for (uid, bytes) in tensors {
        let used_mb = lru.used_bytes() >> 20;
        let free_mb = c.vram_mb.saturating_sub(used_mb);
        let _victims = plan_weight_evictions(&mut lru, *uid, *bytes, cap, Some(free_mb));
        if pin_first && !pinned && lru.contains(*uid) {
            pinned = lru.pin(*uid);
        }
    }
    Sim {
        used: lru.used_bytes(),
        evicted_tensors: lru.evicted_tensors(),
        evicted_bytes: lru.evicted_bytes(),
        len: lru.len(),
        pinned_alive: !pin_first || (pinned && lru.contains(0)),
    }
}

/// plan の 1 段ぶんの不変条件 (gpu_budget との語彙の一致を含む)。
fn check_plan_bounded(c: &GpuConfig, ctx: &str) {
    let usable = usable_of(c.vram_mb);
    assert!(c.gpu_weight_mb <= usable, "{ctx}: weight > usable");
    assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB, "{ctx}: weight > cap");
    assert!(c.expert_vram_mb <= usable, "{ctx}: expert > usable");
    assert!(c.expert_vram_mb <= EXPERT_CAP_MB, "{ctx}: expert > cap");
    assert!(
        c.expert_vram_mb == 0 || c.expert_vram_mb >= MIN_EXPERT_MB,
        "{ctx}: expert が 0 でも下限以上でもない"
    );
    // plan の MiB は gpu_budget の env 解釈と往復して一致する (丸め・飽和なし)。
    let raw = weight_env(c);
    assert_eq!(
        parse_weight_cap_mb(Some(&raw)),
        c.gpu_weight_mb,
        "{ctx}: env 文字列 {raw} が往復しない"
    );
    assert_eq!(cap_bytes(c), c.gpu_weight_mb * MIB, "{ctx}: バイト換算");
    // 0 は gpu_budget では「無制限」の sentinel。書いてよいのは使える VRAM が 0 の段だけ。
    if c.gpu_weight_mb == 0 {
        assert_eq!(
            usable, 0,
            "{ctx}: usable={usable} なのに無制限 sentinel を書いた"
        );
    } else {
        assert!(usable > 0, "{ctx}: usable=0 なのに予算を書いた");
    }
    // 予算の和は式の係数 40% + 72% = 112% 以内。
    let sum = c.gpu_weight_mb + c.expert_vram_mb;
    assert!(
        sum <= usable.saturating_mul(WEIGHT_PCT + EXPERT_PCT) / 100,
        "{ctx}: sum={sum} > usable*1.12"
    );
    // 段のフラグは公称 (slack 込み) で決まる。
    assert_eq!(
        c.expert_gpu_min_hit,
        if c.expert_vram_mb > 0
            && c.vram_mb.saturating_add(VRAM_TIER_SLACK_MB) >= MIN_HIT_ZERO_FROM_MB
        {
            Some(0.0)
        } else {
            None
        },
        "{ctx}: min_hit"
    );
    assert_eq!(
        c.expert_ram,
        if c.vram_mb <= RAM_TIER_MAX_VRAM_MB + VRAM_TIER_SLACK_MB && c.ram_mb >= RAM_TIER_MIN_RAM_MB
        {
            Some("auto")
        } else {
            None
        },
        "{ctx}: ram_tier"
    );
    let want_prefill = if c.vram_mb <= SMALL_VRAM_MB + VRAM_TIER_SLACK_MB {
        (Some(8), Some(1024))
    } else if c.vram_mb <= MID_VRAM_MB + VRAM_TIER_SLACK_MB {
        (Some(12), Some(1536))
    } else {
        (None, None)
    };
    assert_eq!(
        (c.pread_threads, c.pf_chunk),
        want_prefill,
        "{ctx}: prefill"
    );
}

/// 段の表 × モデル × RAM で、plan の予算が gpu_budget の語彙に損失なく渡る。
#[test]
fn plan_budget_round_trips_into_gpu_budget_vocabulary_across_1gib_to_1tib() {
    let mut n = 0;
    for vram in vram_tiers() {
        for (bytes, q) in models() {
            for ram in [0u64, 16 * GIB, RAM_64G, 1024 * GIB] {
                let c = plan_gpu_config(vram, ram, bytes, q);
                let ctx = format!("vram={vram} ram={ram} bytes={bytes} {q:?}");
                check_plan_bounded(&c, &ctx);
                // 同じ入力なら同じ計画 (決定性)。
                assert_eq!(c, plan_gpu_config(vram, ram, bytes, q), "{ctx}: 非決定的");
                n += 1;
            }
        }
    }
    assert!(n >= 1000, "監査点が少なすぎる: {n}");
}

/// 1 GiB..1 TiB を掃いて、単調性 (既知の 1 段を除く) と単項の上限を確かめる。
#[test]
fn budget_sweep_is_monotone_except_the_documented_floor_step() {
    let mut sizes: Vec<u64> = (0..64 * GIB).step_by(1).collect();
    let mut v = 64 * GIB;
    while v <= 1024 * GIB {
        sizes.push(v);
        v += 256;
    }
    for (bytes, q) in [(M_Q3, ModelQuant::Q3), (M_Q4, ModelQuant::Q4)] {
        let mut prev: Option<(u64, GpuConfig)> = None;
        for &vram in &sizes {
            let c = plan_gpu_config(vram, RAM_64G, bytes, q);
            assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB, "{q:?} {vram}: weight");
            assert!(c.expert_vram_mb <= EXPERT_CAP_MB, "{q:?} {vram}: expert");
            assert!(
                c.expert_vram_mb == 0 || c.expert_vram_mb >= MIN_EXPERT_MB,
                "{q:?} {vram}: expert が中途半端"
            );
            if let Some((pv, p)) = prev.as_ref() {
                assert!(
                    c.gpu_weight_mb >= p.gpu_weight_mb,
                    "{q:?}: weight が {pv}->{vram} で減った"
                );
                if c.expert_vram_mb < p.expert_vram_mb {
                    // 唯一許す段: dense のワーキングセット床が発火する 1 点。
                    assert_eq!(
                        vram,
                        DENSE_WORKING_SET_MB + MIN_EXPERT_MB + PLAN_RESERVE_MB,
                        "{q:?}: {pv}->{vram} で expert が減った"
                    );
                }
            }
            prev = Some((vram, c));
        }
    }
}

/// 実モデル級の dense (56,794 MiB) を plan の上限で LRU に入れる。
/// 1 GiB から 1 TiB まで、カードを溢れさせず、記帳が合う。
#[test]
fn lru_with_plan_cap_never_overcommits_the_card() {
    // Q4 111 GB の dense 推定 = model_mb * 51% (式の値。実測の 56,794 MiB は
    // 51% より少し大きいが、ここは式との一致を縛る)。
    let q4 = plan_gpu_config(32 * GIB, RAM_64G, M_Q4, ModelQuant::Q4);
    assert_eq!(
        q4.dense_est_mb,
        (M_Q4 >> 20) * 51 / 100,
        "dense 推定のアンカー"
    );
    assert!(
        q4.dense_est_mb > WEIGHT_CAP_MB,
        "32 GiB で dense が上限を超えない"
    );
    let tensors = dense_tensors(q4.dense_est_mb);
    let total: u64 = tensors.iter().map(|(_, b)| b).sum();
    let largest = tensors.iter().map(|(_, b)| *b).max().unwrap();
    assert_eq!(total, q4.dense_est_mb * MIB);

    for vram in vram_tiers() {
        if vram <= PLAN_RESERVE_MB {
            // 使える VRAM 0: plan は 0 (= gpu_budget では無制限) を書く。
            continue;
        }
        let c = plan_gpu_config(vram, RAM_64G, M_Q4, ModelQuant::Q4);
        let cap = cap_bytes(&c);
        let sim = simulate(&c, &tensors, false);
        let ctx = format!("vram={vram}");
        // 単発で上限を超える 1 本だけは残る (WeightLru の規約) ので、上限は
        // max(cap, 最大テンソル) で縛る。
        assert!(
            sim.used <= cap.max(largest),
            "{ctx}: used={} > max(cap={cap}, largest={largest})",
            sim.used
        );
        // カードの総量は溢れない (LRU 記帳の意味で)。
        assert!(sim.used <= vram * MIB, "{ctx}: used > vram");
        // 登録した総バイト = 残っている + 退避した (会計の恒等式)。
        assert_eq!(
            sim.used + sim.evicted_bytes,
            total,
            "{ctx}: 会計が合わない (used={} evicted={})",
            sim.used,
            sim.evicted_bytes
        );
        if total <= cap {
            assert_eq!(sim.evicted_tensors, 0, "{ctx}: 収まるのに退避した");
            assert_eq!(sim.len, DENSE_TENSORS, "{ctx}: 本数");
        } else if largest <= cap {
            assert!(sim.evicted_tensors > 0, "{ctx}: 溢れるのに退避 0");
            assert!(sim.used <= cap, "{ctx}: 上限超過");
        }
        // 上限の直下まで使う (無駄に小さく見積もっていない)。
        if largest <= cap {
            assert!(
                sim.used + largest >= cap,
                "{ctx}: used={} が cap={cap} より最大 1 本以上少ない",
                sim.used
            );
        }
    }
}

/// 使用中 (pin) の重みは上限超過でも退避しない (登録直後に使うため)。
#[test]
fn pinned_tensor_survives_cap_pressure() {
    let c = plan_gpu_config(8 * GIB, RAM_64G, M_Q4, ModelQuant::Q4);
    let tensors = dense_tensors(c.dense_est_mb);
    let sim = simulate(&c, &tensors, true);
    assert!(sim.pinned_alive, "pin した 0 番が消えた");
    assert!(
        sim.used <= cap_bytes(&c).max(tensors[0].1),
        "pin で上限が壊れた"
    );
    // 8 GiB は dense のワーキングセット床 (5,632 MiB) が効く段。
    assert_eq!(c.gpu_weight_mb, DENSE_WORKING_SET_MB);
    assert!(sim.evicted_tensors > 0, "8 GiB で dense が収まってしまった");
}

/// 8-16 GiB の密な段: 上限はワーキングセット床以上・実 dense 以下で、
/// 最大 1 本より大きい (単発テンソルで上限を飛び越えない)。
#[test]
fn tight_tiers_cap_covers_working_set_and_largest_tensor() {
    let tensors = dense_tensors(56_794);
    let largest = tensors.iter().map(|(_, b)| *b).max().unwrap();
    for gb in [8u64, 10, 12, 16] {
        let c = plan_gpu_config(gb * GIB, RAM_64G, M_Q4, ModelQuant::Q4);
        let cap = cap_bytes(&c);
        assert!(
            c.gpu_weight_mb >= DENSE_WORKING_SET_MB,
            "{gb} GiB: 上限がワーキングセット未満 (崖の側)"
        );
        assert!(c.gpu_weight_mb <= c.dense_est_mb, "{gb} GiB: 実 dense 超え");
        assert!(
            cap >= largest,
            "{gb} GiB: cap={} < 最大テンソル {}",
            cap,
            largest
        );
        // 診断 1 行も同じ MiB で報告する (見積りとログの単位が揃っている)。
        let b = FlashBudget {
            max_ctx: 8192,
            weights_dev: cap,
            weights_dev_tensors: DENSE_TENSORS,
            staging_peak: 0,
            arena_dev: 0,
            kv_host_max: 0,
            host_weights: 0,
            experts_ram: 0,
        };
        let line = budget_line(&b);
        assert!(
            line.contains(&format!("weights={} MiB", c.gpu_weight_mb)),
            "{gb} GiB: {line}"
        );
        // tight 段は dense + expert が使える VRAM に一致する。
        assert_eq!(
            c.gpu_weight_mb + c.expert_vram_mb,
            usable_of(c.vram_mb),
            "{gb} GiB: 和が使える VRAM と違う"
        );
    }
}

/// 量子の軸: dense の割合 (Q3 68% / Q4 51%) が上限に効き、小さいモデルでは
/// 実 dense まで下がって LRU が 1 本も退避しない。dense が絶対上限を超える
/// モデルでは上限 (12,000 MiB) で頭打ちになる。
#[test]
fn small_model_cap_equals_dense_and_lru_evicts_nothing() {
    // 8 GB 級モデル: dense 推定 (Q3 で約 5.2 GiB) が絶対上限 12,000 MiB 未満。
    let q3 = plan_gpu_config(48 * GIB, RAM_64G, 8_000_000_000, ModelQuant::Q3);
    let q4 = plan_gpu_config(48 * GIB, RAM_64G, 8_000_000_000, ModelQuant::Q4);
    assert!(q3.dense_est_mb > q4.dense_est_mb, "Q3 の dense が多くない");
    assert!(q3.dense_est_mb < WEIGHT_CAP_MB, "Q3 が上限に当たってしまう");
    for c in [q3, q4] {
        assert_eq!(
            c.gpu_weight_mb, c.dense_est_mb,
            "{:?}: 実 dense で頭打ちでない",
            c.quant
        );
        let tensors = dense_tensors(c.dense_est_mb);
        for vram in [
            24 * GIB,
            32 * GIB,
            48 * GIB,
            192 * GIB,
            512 * GIB,
            1024 * GIB,
        ] {
            let c2 = plan_gpu_config(vram, RAM_64G, 8_000_000_000, c.quant);
            let sim = simulate(&c2, &tensors, false);
            assert_eq!(sim.evicted_tensors, 0, "{:?} {vram}: 退避した", c.quant);
            assert_eq!(sim.len, DENSE_TENSORS, "{:?} {vram}: 本数", c.quant);
            assert_eq!(
                sim.used,
                c2.dense_est_mb * MIB,
                "{:?} {vram}: 全載り",
                c.quant
            );
        }
    }
    // 20 GB 級 (Q3) は dense 推定 12,969 MiB > 絶対上限なので 12,000 で頭打ち。
    let big = plan_gpu_config(48 * GIB, RAM_64G, 20_000_000_000, ModelQuant::Q3);
    assert!(
        big.dense_est_mb > WEIGHT_CAP_MB,
        "20 GB 級の dense が上限未満"
    );
    assert_eq!(big.gpu_weight_mb, WEIGHT_CAP_MB, "絶対上限で頭打ちでない");
    // Q4 は 9,728 MiB なので頭打ちしない (量子で上限の当たり方が変わる)。
    let big4 = plan_gpu_config(48 * GIB, RAM_64G, 20_000_000_000, ModelQuant::Q4);
    assert!(big4.gpu_weight_mb < WEIGHT_CAP_MB, "Q4 も上限に当たった");
    assert_eq!(big4.gpu_weight_mb, big4.dense_est_mb);
}

/// P2482 の回帰: 180 GiB 以上でも expert は絶対上限に張り付く。
/// 巨大カードでも上限は動かない (12,000 / 22,000 MiB) ことを値で縛る。
#[test]
fn huge_vram_192_to_512_gib_keeps_the_absolute_caps() {
    for vram in [
        180 * GIB,
        184_320,
        184_368,
        192 * GIB,
        196_608,
        262_144,
        512 * GIB,
        1024 * GIB,
    ] {
        for (bytes, q) in [(M_Q3, ModelQuant::Q3), (M_Q4, ModelQuant::Q4)] {
            let c = plan_gpu_config(vram, RAM_64G, bytes, q);
            let ctx = format!("vram={vram} {q:?}");
            assert_eq!(c.gpu_weight_mb, WEIGHT_CAP_MB, "{ctx}: dense");
            assert_eq!(c.expert_vram_mb, EXPERT_CAP_MB, "{ctx}: expert");
            assert!(c.experts_on_gpu(), "{ctx}: expert を切った (P2482 の回帰)");
            assert_eq!(c.expert_gpu_min_hit, Some(0.0), "{ctx}");
            assert_eq!(c.expert_ram, None, "{ctx}");
            assert_eq!(c.pread_threads, None, "{ctx}");
            assert_eq!(c.pf_chunk, None, "{ctx}");
            // 上限の和はカードに収まる (この段では overcommit が起きない)。
            assert!(
                (c.gpu_weight_mb + c.expert_vram_mb) * MIB <= vram * MIB,
                "{ctx}: 和が VRAM を超えた"
            );
            check_plan_bounded(&c, &ctx);
        }
    }
    // 巨大カードでは dense 56,794 MiB が上限 12,000 MiB に切り詰められる
    // (仕様。変更は lab 実測が要る)。LRU は上限ちょうどまで使って退避する。
    let c = plan_gpu_config(512 * GIB, RAM_64G, M_Q4, ModelQuant::Q4);
    let tensors = dense_tensors(c.dense_est_mb);
    let sim = simulate(&c, &tensors, false);
    let cap = cap_bytes(&c);
    let largest = tensors.iter().map(|(_, b)| *b).max().unwrap();
    assert!(sim.used <= cap, "512 GiB: used={} > cap", sim.used);
    assert!(sim.used + largest >= cap, "512 GiB: 上限まで使っていない");
    assert!(sim.evicted_tensors > 0, "512 GiB: 上限で退避しない");
}

/// 1 GiB 以下 (使える VRAM 0) だけが `DENNO_GPU_WEIGHT_MB=0` を書き、
/// その 0 は gpu_budget では無制限 (退避しない) になる。境界を値で縛る。
#[test]
fn zero_weight_budget_is_emitted_only_when_no_vram_is_usable() {
    for vram in [0u64, 1, 512, PLAN_RESERVE_MB] {
        let c = plan_gpu_config(vram, RAM_64G, M_Q4, ModelQuant::Q4);
        assert_eq!(c.gpu_weight_mb, 0, "vram={vram}");
        assert_eq!(weight_env(&c), "0", "vram={vram}");
        assert_eq!(c.expert_vram_mb, 0, "vram={vram}");
        assert!(!c.experts_on_gpu(), "vram={vram}");
        assert_eq!(parse_weight_cap_mb(Some("0")), 0, "0 は無制限の sentinel");
        let mut lru = WeightLru::new(0);
        assert!(plan_weight_evictions(&mut lru, 1, 4096 * MIB, 0, Some(0)).is_empty());
        assert_eq!(lru.used_bytes(), 4096 * MIB, "無制限は退避しない");
    }
    // 1 MiB でも使えれば plan は 1 以上を書き、無制限 sentinel にはならない。
    for vram in [PLAN_RESERVE_MB + 1, PLAN_RESERVE_MB + 2, 1025, 2048, 2448] {
        let c = plan_gpu_config(vram, RAM_64G, M_Q4, ModelQuant::Q4);
        assert!(c.gpu_weight_mb >= 1, "vram={vram}: {}", c.gpu_weight_mb);
        assert_ne!(parse_weight_cap_mb(Some(&weight_env(&c))), 0, "vram={vram}");
    }
}

/// 空き VRAM の余裕 (GPU_W_RESERVE_MB) は plan の上限でも守られる。
/// 32 GiB の expert 上限 22,000 MiB で、空きが足りないときに古い順から落とす。
#[test]
fn free_vram_reserve_is_honoured_with_plan_caps() {
    let c = plan_gpu_config(32 * GIB, RAM_64G, M_Q4, ModelQuant::Q4);
    assert_eq!(c.expert_vram_mb, 22_000);
    let cap = c.expert_vram_mb * MIB;
    let mut lru = WeightLru::new(cap);
    for uid in 0..5u64 {
        let free_mb = c.vram_mb.saturating_sub(lru.used_bytes() >> 20);
        let victims = plan_weight_evictions(&mut lru, uid, 4_000 * MIB, cap, Some(free_mb));
        assert!(victims.is_empty(), "上限内で退避した");
    }
    assert_eq!(lru.used_bytes(), 20_000 * MIB);
    // 空き 100 MiB で 4,000 MiB を登録: 4,000 + 1 + 256 を残せるまで落とす。
    let want = 4_000 * MIB;
    let victims = plan_weight_evictions(&mut lru, 99, want, cap, Some(100));
    assert_eq!(victims.len(), 2, "余裕を作る退避数が違う: {victims:?}");
    let free_after = 100u64 + (lru.evicted_bytes() >> 20);
    let floor = (want >> 20) + 1 + GPU_W_RESERVE_MB;
    assert!(free_after >= floor, "free={free_after} < floor={floor}");
    // 古い順 (0, 1) が落ちる。
    assert_eq!(victims, vec![0, 1]);
    assert!(lru.used_bytes() <= cap);
    // すべて pin されていれば 1 本も落とさない (上限超過は一時的に許す)。
    let mut pinned = WeightLru::new(cap);
    for uid in 0..5u64 {
        plan_weight_evictions(&mut pinned, uid, 4_000 * MIB, cap, Some(100));
        assert!(pinned.pin(uid));
    }
    let none = plan_weight_evictions(&mut pinned, 99, want, cap, Some(0));
    assert!(none.is_empty(), "pin 中を退避した: {none:?}");
    assert_eq!(pinned.used_bytes(), 24_000 * MIB, "記帳は正直に超過する");
}
