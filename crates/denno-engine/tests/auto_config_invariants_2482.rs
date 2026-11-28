//! task 2482: `auto_config` の VRAM / 量子 / ホスト RAM 行列を 0 MiB から
//! 1 TiB まで網羅し、予算の上限・単調性・env 列の妥当性・panic 不在を縛る。
//!
//! 対象は純関数 `plan_gpu_config` / `plan_env_pairs` / `apply_env_pairs`。
//! - VRAM は 53 点 (0 / 境界の前後 1 MiB / 実カードの実測値 / 48-1024 GiB) を
//!   含む表で回す。量子は Q3 (84 GB 級) と Q4 (111 GB 級)、モデルは
//!   未知 (0) / 100 MB / 20 GB / 実モデル 2 種。ホスト RAM は 0 / 16 / 32 /
//!   64 / 1024 GiB。
//! - 予算の単調性は 0-64 GiB を 1 MiB 刻み、64 GiB-1 TiB を 256 MiB 刻みで
//!   掃く。非単調は **1 か所だけ** (vram=7,680 MiB で dense のワーキングセット
//!   床が発火し、expert が「使える VRAM の 72%」から「床の残り」へ切り替わる)
//!   なので、その 1 段を名指しで許し、他はすべて非減少を要求する。
//! - `plan_gpu_config` は**コンテキスト長を入力に取らない** (署名に無い)。
//!   したがって「コンテキスト長の軸」はこの関数には存在しない。代わりに
//!   RAM 軸を回し、env 列に CTX / CONTEXT 系のキーを出さないことを縛る
//!   (コンテキスト長は別モジュールの担当で、auto 計画が触ると二重管理になる)。
//!
//! 監査で見つけて直した実バグ (task 2482): `expert < usable * 12 / 100` の
//! 下限が 180 GiB 以上のカードで誤爆し、絶対上限 22,000 MiB が 12% を下回る
//! ため expert=0 に落ちていた (1 TiB で dense 12 GB しか使わない)。
//! 12% の意図 (2 GB 級の断片化) は `MIN_EXPERT_MB` が担うので削除した。
//! 回帰は `large_cards_keep_experts_at_the_absolute_cap` が縛る。
//!
//! CPU-only・純関数のみ (env を触るテストは 1 本だけで、自前の錠を持つ)。

use std::collections::HashSet;
use std::sync::Mutex;

use denno_engine::auto_config::{
    apply_env_pairs, plan_env_pairs, plan_gpu_config, GpuConfig, ModelQuant, DENSE_WORKING_SET_MB,
    EXPERT_CAP_MB, MID_VRAM_MB, MIN_EXPERT_MB, MIN_HIT_ZERO_FROM_MB, PLAN_RESERVE_MB,
    RAM_TIER_MAX_VRAM_MB, RAM_TIER_MIN_RAM_MB, SMALL_VRAM_MB, VRAM_TIER_SLACK_MB, WEIGHT_CAP_MB,
};

const GIB: u64 = 1024;
const RAM_64G: u64 = 64 * GIB;
const M_Q3: u64 = 84_000_000_000;
const M_Q4: u64 = 111_000_000_000;

/// env を触るテストを直列化する錠 (このバイナリ内で 1 本だけ使う)。
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// 監査する VRAM の表 (MiB)。0 から 1 TiB まで 53 点。
/// 境界 (`+slack` / `-1`) と実カードの実測値を必ず含める。
fn vram_matrix() -> Vec<u64> {
    vec![
        0,
        1,
        512,
        1023,
        1024,
        2047,
        2048,
        2447,
        2448, // expert が 0 から立ち上がる境界の前後
        3072,
        4096,
        5631,
        5632, // dense ワーキングセット床そのもの
        6655,
        6656, // 床 + expert 下限の直前 / 直後
        7679,
        7680, // 単調性の唯一の切り替わり (下のテストで名指し)
        8191,
        8192,
        8192 + VRAM_TIER_SLACK_MB,
        9216,
        9728,
        9984,
        10240,
        10240 + VRAM_TIER_SLACK_MB,
        10241,
        11264,
        12282, // RTX 4070 の実測
        12287,
        12288,
        16303, // RTX 5070 Ti の実測
        16376, // RTX 4080 の実測
        16384,
        16639,
        16640, // MID + slack
        16641,
        17408,
        20480,
        24564, // RTX 4090 の実測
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
        184368, // 12% 下限が誤爆していた境界 (修正済み)
        196608,
        262144,
        524288,
        1024 * GIB,
    ]
}

/// 監査する (model_bytes, quant) の表。
fn models() -> Vec<(u64, ModelQuant)> {
    vec![
        (0, ModelQuant::Q3),              // モデル未知
        (100_000_000, ModelQuant::Q4),    // 100 MB 級 (dense 推定 < 256 MiB の床)
        (20_000_000_000, ModelQuant::Q4), // 20 GB 級 (dense 推定 < 絶対上限)
        (M_Q3, ModelQuant::Q3),
        (M_Q4, ModelQuant::Q4),
    ]
}

fn rams() -> [u64; 5] {
    [0, 16 * GIB, 32 * GIB, RAM_64G, 1024 * GIB]
}

fn usable_of(vram: u64) -> u64 {
    vram.saturating_sub(PLAN_RESERVE_MB)
}

/// 1 計画の不変条件。`ctx` は失敗メッセージ用。
fn check_invariants(c: &GpuConfig, ctx: &str) {
    let usable = usable_of(c.vram_mb);
    // 入力のエコー
    assert_eq!(c.reserve_mb, PLAN_RESERVE_MB, "{ctx}: reserve");
    assert_eq!(
        c.dense_est_mb,
        c.model_mb.saturating_mul(c.quant.dense_pct()) / 100,
        "{ctx}: dense_est"
    );
    // 単一項は使える VRAM と絶対上限の範囲。負値は u64 で出ない。
    assert!(c.gpu_weight_mb <= usable, "{ctx}: weight > usable");
    assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB, "{ctx}: weight > cap");
    assert!(c.expert_vram_mb <= usable, "{ctx}: expert > usable");
    assert!(c.expert_vram_mb <= EXPERT_CAP_MB, "{ctx}: expert > cap");
    // 0 に潰さない / 下限未満の中途半端な常駐を作らない。
    if usable >= 256 && c.model_mb == 0 {
        // モデル未知でも dense の床 256 は置く。
        assert!(c.gpu_weight_mb >= 256, "{ctx}: weight が床未満");
    }
    assert!(
        c.expert_vram_mb == 0 || c.expert_vram_mb >= MIN_EXPERT_MB,
        "{ctx}: expert が 0 でも下限以上でもない"
    );
    // 実在する dense を超えて要求しない (256 MiB の床だけが例外)。
    if c.model_mb > 0 {
        assert!(
            c.gpu_weight_mb <= c.model_mb.max(256),
            "{ctx}: weight={} > model={}",
            c.gpu_weight_mb,
            c.model_mb
        );
        assert!(c.expert_vram_mb <= c.model_mb, "{ctx}: expert > model");
    }
    // 和の上限は式の係数 40% + 72% = 112%。飽和して比較する。
    let sum = c.gpu_weight_mb + c.expert_vram_mb;
    assert!(
        sum <= usable.saturating_mul(112) / 100,
        "{ctx}: sum={sum} > usable*1.12"
    );
    // 16 GiB 以下 (slack 込み) は、モデルの dense / expert がその配分に足りる
    // かぎり dense + expert が使える VRAM に一致する。
    let expert_total = c.model_mb.saturating_sub(c.dense_est_mb);
    if c.vram_mb <= MID_VRAM_MB + VRAM_TIER_SLACK_MB
        && usable >= DENSE_WORKING_SET_MB + MIN_EXPERT_MB
        && c.dense_est_mb >= DENSE_WORKING_SET_MB
        && expert_total >= usable.saturating_sub(c.gpu_weight_mb)
    {
        assert_eq!(sum, usable, "{ctx}: 和が使える VRAM と違う");
    }
    // フラグは公称の段 (slack 込み) で決まる。
    assert_eq!(
        c.expert_gpu,
        c.expert_vram_mb > 0,
        "{ctx}: expert_gpu と expert_vram_mb が食い違う"
    );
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

/// 1 計画の env 列の妥当性 + config との 1 対 1。
fn check_env_pairs(c: &GpuConfig, ctx: &str) {
    let pairs = plan_env_pairs(c);
    assert!(!pairs.is_empty(), "{ctx}: env 列が空");
    let mut seen: HashSet<&'static str> = HashSet::new();
    for (k, v) in &pairs {
        assert!(k.starts_with("DENNO_"), "{ctx}: {k} が DENNO_ でない");
        assert!(seen.insert(*k), "{ctx}: {k} が重複");
        assert!(!v.is_empty(), "{ctx}: {k} の値が空");
        assert_eq!(v.trim(), v.as_str(), "{ctx}: {k} の値に空白");
        // コンテキスト長は auto 計画の担当外 (触ると別モジュールと二重管理)。
        assert!(
            !k.contains("CTX") && !k.contains("CONTEXT"),
            "{ctx}: コンテキスト系のキー {k} を出した"
        );
        if *k == "DENNO_EXPERT_RAM_MB" {
            assert_eq!(v, "auto", "{ctx}: RAM tier の値");
        } else if *k == "DENNO_EXPERT_GPU_MIN_HIT" {
            let f: f32 = v
                .parse()
                .unwrap_or_else(|_| panic!("{ctx}: {k}={v} が f32 でない"));
            assert!(
                f.is_finite() && (0.0..=1.0).contains(&f),
                "{ctx}: min_hit={f}"
            );
        } else if *k == "DENNO_EXPERT_GPU"
            || *k == "DENNO_EXPERT_IQ_GPU"
            || *k == "DENNO_MIX_GPU"
            || *k == "DENNO_ROUTER_GPU"
        {
            assert_eq!(v, "1", "{ctx}: {k} の値");
        } else {
            assert!(v.parse::<u64>().is_ok(), "{ctx}: {k}={v} が u64 でない");
        }
    }
    let get = |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
    assert_eq!(
        get("DENNO_VRAM_RESERVE_MB"),
        Some(PLAN_RESERVE_MB.to_string()),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_GPU_WEIGHT_MB"),
        Some(c.gpu_weight_mb.to_string()),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_EXPERT_VRAM_MB"),
        Some(c.expert_vram_mb.to_string()),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_EXPERT_GPU"),
        c.experts_on_gpu().then(|| "1".to_string()),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_EXPERT_IQ_GPU"),
        c.experts_on_gpu().then(|| "1".to_string()),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_EXPERT_GPU_MIN_HIT"),
        c.expert_gpu_min_hit.map(|m| format!("{m}")),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_EXPERT_RAM_MB"),
        c.expert_ram.map(str::to_string),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_PF_PREAD_THREADS"),
        c.pread_threads.map(|n| n.to_string()),
        "{ctx}"
    );
    assert_eq!(
        get("DENNO_PF_CHUNK"),
        c.pf_chunk.map(|n| n.to_string()),
        "{ctx}"
    );
    // GPU 経路の 2 本は常に 1 で立てる (task 1377)。
    assert_eq!(get("DENNO_MIX_GPU").as_deref(), Some("1"), "{ctx}");
    assert_eq!(get("DENNO_ROUTER_GPU").as_deref(), Some("1"), "{ctx}");
}

#[test]
fn matrix_53_vram_sizes_x_5_models_x_5_rams_is_bounded_and_valid() {
    let sizes = vram_matrix();
    assert!(sizes.len() >= 50, "監査点が 50 未満: {}", sizes.len());
    let mut n = 0;
    for &vram in &sizes {
        for (bytes, q) in models() {
            for ram in rams() {
                let c = plan_gpu_config(vram, ram, bytes, q);
                let ctx = format!("vram={vram} ram={ram} bytes={bytes} {q:?}");
                assert_eq!(c.vram_mb, vram, "{ctx}");
                assert_eq!(c.ram_mb, ram, "{ctx}");
                assert_eq!(c.model_mb, bytes >> 20, "{ctx}");
                assert_eq!(c.quant, q, "{ctx}");
                check_invariants(&c, &ctx);
                check_env_pairs(&c, &ctx);
                // 同じ入力なら同じ計画 (決定性)。
                assert_eq!(c, plan_gpu_config(vram, ram, bytes, q), "{ctx}: 非決定的");
                n += 1;
            }
        }
    }
    assert_eq!(n, sizes.len() * 5 * 5, "組み合わせ数");
}

#[test]
fn budgets_are_monotone_from_0_to_1_tib_except_the_7680_floor_step() {
    // 0-64 GiB は 1 MiB 刻み、64 GiB-1 TiB は 256 MiB 刻み。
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
            if let Some((pv, p)) = prev.as_ref() {
                assert!(
                    c.gpu_weight_mb >= p.gpu_weight_mb,
                    "{q:?}: weight が {pv}->{vram} MiB で減った ({}->{})",
                    p.gpu_weight_mb,
                    c.gpu_weight_mb
                );
                let sum = c.gpu_weight_mb + c.expert_vram_mb;
                let psum = p.gpu_weight_mb + p.expert_vram_mb;
                if c.expert_vram_mb < p.expert_vram_mb || sum < psum {
                    // 唯一許す段: dense のワーキングセット床が発火する 7,680 MiB。
                    assert_eq!(
                        vram,
                        DENSE_WORKING_SET_MB + MIN_EXPERT_MB + PLAN_RESERVE_MB,
                        "{q:?}: {pv}->{vram} MiB で expert/sum が減った ({}->{}, {psum}->{sum})",
                        p.expert_vram_mb,
                        c.expert_vram_mb
                    );
                    assert!(
                        c.expert_vram_mb >= MIN_EXPERT_MB,
                        "{q:?}: 床の切り替え後も expert は下限以上"
                    );
                    assert!(
                        c.gpu_weight_mb >= DENSE_WORKING_SET_MB,
                        "{q:?}: 床の切り替え後は dense がワーキングセット以上"
                    );
                }
            }
            prev = Some((vram, c));
        }
    }
}

/// 単調性の唯一の例外を値で縛る (床が発火する 1 段だけ)。
#[test]
fn dense_floor_step_at_7680_is_the_only_expert_drop() {
    let before = plan_gpu_config(7679, RAM_64G, M_Q4, ModelQuant::Q4);
    let after = plan_gpu_config(7680, RAM_64G, M_Q4, ModelQuant::Q4);
    // 直前は式のとおり (床がまだ入らない)。
    assert_eq!(before.gpu_weight_mb, usable_of(7679) * 40 / 100);
    assert_eq!(before.expert_vram_mb, usable_of(7679) * 72 / 100);
    // 直後は dense がワーキングセット床、expert はその残り。
    assert_eq!(after.gpu_weight_mb, DENSE_WORKING_SET_MB);
    assert_eq!(after.expert_vram_mb, usable_of(7680) - DENSE_WORKING_SET_MB);
    assert!(after.expert_vram_mb >= MIN_EXPERT_MB);
    // ここだけ expert が減る (dense の崖を避ける優先順位の切り替え)。
    assert!(after.expert_vram_mb < before.expert_vram_mb);
    // 8 GiB 以降は再び非減少 (9 / 10 GiB で増える)。
    let e8 = plan_gpu_config(8 * GIB, RAM_64G, M_Q4, ModelQuant::Q4).expert_vram_mb;
    let e9 = plan_gpu_config(9 * GIB, RAM_64G, M_Q4, ModelQuant::Q4).expert_vram_mb;
    let e10 = plan_gpu_config(10 * GIB, RAM_64G, M_Q4, ModelQuant::Q4).expert_vram_mb;
    assert!(after.expert_vram_mb <= e8 && e8 < e9 && e9 < e10);
}

/// 監査で直した回帰: 180 GiB 以上のカードでも expert は絶対上限に張り付く
/// (以前は「使える VRAM の 12% 未満」の下限が誤爆して 0 になっていた)。
#[test]
fn large_cards_keep_experts_at_the_absolute_cap() {
    for vram in [
        180 * GIB,
        184_320,
        184_368,
        192 * GIB,
        256 * GIB,
        512 * GIB,
        1024 * GIB,
    ] {
        for (bytes, q) in [(M_Q3, ModelQuant::Q3), (M_Q4, ModelQuant::Q4)] {
            let c = plan_gpu_config(vram, RAM_64G, bytes, q);
            assert_eq!(c.gpu_weight_mb, WEIGHT_CAP_MB, "{vram} {q:?}: dense");
            assert_eq!(c.expert_vram_mb, EXPERT_CAP_MB, "{vram} {q:?}: expert");
            assert!(c.experts_on_gpu(), "{vram} {q:?}: expert を切った");
            assert_eq!(c.expert_gpu_min_hit, Some(0.0), "{vram} {q:?}");
            assert_eq!(c.expert_ram, None, "{vram} {q:?}");
            assert_eq!(c.pread_threads, None, "{vram} {q:?}");
        }
    }
}

/// 32 GB (RTX 5090 実測 32,110) は手動ピークと同じ値 (アンカー)。
#[test]
fn anchor_5090_matches_manual_peak() {
    for vram in [32_110u64, 32_607] {
        let c = plan_gpu_config(vram, RAM_64G, M_Q4, ModelQuant::Q4);
        assert_eq!(c.gpu_weight_mb, 12_000, "{vram}");
        assert_eq!(c.expert_vram_mb, 22_000, "{vram}");
        assert_eq!(c.expert_gpu_min_hit, Some(0.0), "{vram}");
        assert_eq!(c.expert_ram, None, "{vram}");
        check_invariants(&c, "5090");
        check_env_pairs(&c, "5090");
    }
}

/// u64 全域・退化入力でも panic せず、飽和した上限に収まる。
#[test]
fn extreme_and_degenerate_inputs_do_not_panic() {
    let max = u64::MAX;
    for vram in [
        0u64,
        1,
        PLAN_RESERVE_MB - 1,
        PLAN_RESERVE_MB,
        PLAN_RESERVE_MB + 1,
        max,
    ] {
        for (bytes, q) in [
            (0u64, ModelQuant::Q3),
            (max, ModelQuant::Q4),
            (M_Q4, ModelQuant::Q4),
        ] {
            for ram in [0u64, max] {
                let c = plan_gpu_config(vram, ram, bytes, q);
                assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB);
                assert!(c.expert_vram_mb <= EXPERT_CAP_MB);
                assert_eq!(c.expert_gpu, c.expert_vram_mb > 0);
                check_env_pairs(&c, "extreme");
            }
        }
    }
    // VRAM 未知 (0) と 1 MiB は何も要求しない。
    for vram in [0u64, 1, PLAN_RESERVE_MB - 1] {
        let z = plan_gpu_config(vram, 0, 0, ModelQuant::Q3);
        assert_eq!(z.gpu_weight_mb, 0, "{vram}");
        assert_eq!(z.expert_vram_mb, 0, "{vram}");
        assert!(!z.experts_on_gpu(), "{vram}");
        assert_eq!(z.expert_gpu_min_hit, None, "{vram}");
    }
}

/// 明示 env は auto に勝ち、`auto` / 空は置き換えられる。値は元に戻す。
#[test]
fn explicit_env_wins_over_auto_across_tiers() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const KEYS: [&str; 11] = [
        "DENNO_VRAM_RESERVE_MB",
        "DENNO_GPU_WEIGHT_MB",
        "DENNO_EXPERT_VRAM_MB",
        "DENNO_EXPERT_GPU",
        "DENNO_EXPERT_IQ_GPU",
        "DENNO_EXPERT_GPU_MIN_HIT",
        "DENNO_EXPERT_RAM_MB",
        "DENNO_PF_PREAD_THREADS",
        "DENNO_PF_CHUNK",
        "DENNO_MIX_GPU",
        "DENNO_ROUTER_GPU",
    ];
    let saved: Vec<(&str, Option<String>)> =
        KEYS.iter().map(|k| (*k, std::env::var(k).ok())).collect();
    for k in KEYS {
        std::env::remove_var(k);
    }
    for vram in [0u64, 2048, 7680, 12_288, 32_110, 196_608, 1024 * GIB] {
        for k in KEYS {
            std::env::remove_var(k);
        }
        let c = plan_gpu_config(vram, RAM_64G, M_Q4, ModelQuant::Q4);
        let pairs = plan_env_pairs(&c);
        // 未設定: 全キーを書く。
        let (applied, kept) = apply_env_pairs(&pairs);
        assert_eq!(applied.len(), pairs.len(), "{vram}");
        assert!(kept.is_empty(), "{vram}");
        // 明示値を 2 本入れる: その 2 本だけ kept。
        std::env::set_var("DENNO_GPU_WEIGHT_MB", "777");
        std::env::set_var("DENNO_EXPERT_VRAM_MB", "0");
        let (applied2, kept2) = apply_env_pairs(&pairs);
        assert!(!applied2.contains(&"DENNO_GPU_WEIGHT_MB"), "{vram}");
        assert!(!applied2.contains(&"DENNO_EXPERT_VRAM_MB"), "{vram}");
        assert!(kept2.contains(&"DENNO_GPU_WEIGHT_MB"), "{vram}");
        assert!(kept2.contains(&"DENNO_EXPERT_VRAM_MB"), "{vram}");
        assert_eq!(std::env::var("DENNO_GPU_WEIGHT_MB").unwrap(), "777");
        assert_eq!(std::env::var("DENNO_EXPERT_VRAM_MB").unwrap(), "0");
        // `auto` は「この変数だけ auto に任せる」= 書く。
        std::env::set_var("DENNO_EXPERT_VRAM_MB", "AUTO");
        let (applied3, kept3) = apply_env_pairs(&pairs);
        assert!(applied3.contains(&"DENNO_EXPERT_VRAM_MB"), "{vram}");
        assert!(!kept3.contains(&"DENNO_EXPERT_VRAM_MB"), "{vram}");
        assert_eq!(
            std::env::var("DENNO_EXPERT_VRAM_MB").unwrap(),
            c.expert_vram_mb.to_string(),
            "{vram}"
        );
    }
    for k in KEYS {
        std::env::remove_var(k);
    }
    for (k, v) in saved {
        if let Some(v) = v {
            std::env::set_var(k, v);
        }
    }
}
