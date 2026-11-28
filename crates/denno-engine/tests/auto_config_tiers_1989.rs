//! task 1989: `auto_config` の VRAM tier 単調性と境界計画の公開 API テスト。
//!
//! 対象は純関数 `plan_gpu_config` / `plan_env_pairs` だけ (env は触らない)。
//! - 0 / 4 / 8 / 16 / 24 / 32 / 48 / 80 / 192 / 512 GiB を回して panic・
//!   オーバーフローが無いこと、予算が負値・上限外にならないことを縛る。
//! - VRAM 増加に対する dense 予算の単調非減少、および 8-80 GiB の expert の
//!   単調非減少を縛る。4→8 GiB の 1 か所は式の都合で expert が減る (dense の
//!   ワーキングセット床) ので、その境界を明示的に表で縛る。180 GiB 以上の
//!   expert は絶対上限で頭打ち (task 2482 で 12% 下限の誤爆を修正)。
//! - `plan_env_pairs` はキー・値が空でないこと、1 計画内でキーが重複しない
//!   ことを構造的に縛る (キー数・順序の完全一致には縛らない)。
//! - 同じ入力で `GpuConfig` / env 列が決定的であることを縛る。
//!
//! CPU-only・高速。`cargo test --release -p denno-engine --test auto_config_tiers_1989`。

use std::collections::HashSet;

use denno_engine::auto_config::{
    plan_env_pairs, plan_gpu_config, GpuConfig, ModelQuant, DENSE_WORKING_SET_MB, EXPERT_CAP_MB,
    MIN_EXPERT_MB, PLAN_RESERVE_MB, RAM_TIER_MAX_VRAM_MB, SMALL_VRAM_MB, VRAM_TIER_SLACK_MB,
    WEIGHT_CAP_MB,
};

/// MiB per GiB。
const GIB: u64 = 1024;
/// 実カードを想定したホスト RAM (64 GiB)。
const RAM_64G: u64 = 64 * GIB;

/// 検証対象の VRAM 段 (MiB)。0 / 4 / 8 / 16 / 24 / 32 / 48 / 80 / 192 / 512 GiB。
fn tiers() -> [u64; 10] {
    [0, 4, 8, 16, 24, 32, 48, 80, 192, 512].map(|g| g * GIB)
}

/// 実モデル相当の重み合計バイト数。
fn model_bytes(q: ModelQuant) -> u64 {
    match q {
        ModelQuant::Q3 => 84_000_000_000,
        ModelQuant::Q4 => 111_000_000_000,
    }
}

/// 計画を組む (同じ引数なら同じ値になることの確認にも使う)。
fn plan(vram_mb: u64, bytes: u64, q: ModelQuant) -> GpuConfig {
    plan_gpu_config(vram_mb, RAM_64G, bytes, q)
}

/// 予算の共通不変条件。`usable` は計画の分母 (飽和済み)。
fn assert_invariants(c: &GpuConfig, usable: u64) {
    // 単一項は必ず「使える VRAM」以下。負値は u64 の型で出ない。
    assert!(
        c.gpu_weight_mb <= usable,
        "weight={} > usable={usable}",
        c.gpu_weight_mb
    );
    assert!(
        c.expert_vram_mb <= usable,
        "expert={} > usable={usable}",
        c.expert_vram_mb
    );
    // 絶対上限も超えない。
    assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB);
    assert!(c.expert_vram_mb <= EXPERT_CAP_MB);
    // 和は「上限の和」なので 40% + 72% = 112% まで。120% を超えたら丸めの暴走。
    assert!(
        c.gpu_weight_mb + c.expert_vram_mb <= usable.saturating_mul(120) / 100,
        "sum={} > usable*1.2={}",
        c.gpu_weight_mb + c.expert_vram_mb,
        usable.saturating_mul(120) / 100
    );
    assert_eq!(c.reserve_mb, PLAN_RESERVE_MB);
    assert_eq!(
        c.dense_est_mb,
        c.model_mb.saturating_mul(c.quant.dense_pct()) / 100
    );
    // expert_gpu は expert_vram_mb > 0 と同値。
    assert_eq!(c.expert_gpu, c.expert_vram_mb > 0);
    assert_eq!(c.experts_on_gpu(), c.expert_vram_mb > 0 && c.expert_gpu);
    // expert を切った計画はゲートを出さない。出すなら有限で [0, 1]。
    if c.expert_vram_mb == 0 {
        assert_eq!(c.expert_gpu_min_hit, None, "expert 無しで min_hit を出した");
    }
    if let Some(h) = c.expert_gpu_min_hit {
        assert!(h.is_finite(), "min_hit が有限でない: {h}");
        assert!((0.0..=1.0).contains(&h), "min_hit が範囲外: {h}");
    }
}

/// env 列の構造的な妥当性 (キー数・順序には縛らない)。
fn assert_env_pairs_well_formed(c: &GpuConfig) {
    let pairs = plan_env_pairs(c);
    assert!(!pairs.is_empty(), "env 列が空");
    let mut seen: HashSet<&'static str> = HashSet::new();
    for (k, v) in &pairs {
        assert!(!k.is_empty(), "空のキー");
        assert!(k.starts_with("DENNO_"), "DENNO_ 以外のキー: {k}");
        assert!(!v.is_empty(), "{k} の値が空");
        assert_eq!(v.trim(), v.as_str(), "{k} の値に前後空白: {v:?}");
        assert!(
            seen.insert(*k),
            "{k} が 1 計画内で重複 (vram={})",
            c.vram_mb
        );
    }
    // 必須 3 本は必ず出す。
    for required in [
        "DENNO_VRAM_RESERVE_MB",
        "DENNO_GPU_WEIGHT_MB",
        "DENNO_EXPERT_VRAM_MB",
    ] {
        assert!(
            pairs.iter().any(|(k, _)| *k == required),
            "必須キー {required} が無い"
        );
    }
    // expert を切った計画は GPU フラグを出さない。
    if !c.experts_on_gpu() {
        for k in ["DENNO_EXPERT_GPU", "DENNO_EXPERT_IQ_GPU"] {
            assert!(
                pairs.iter().all(|(n, _)| *n != k),
                "expert 無しで {k} を出した"
            );
        }
    }
}

#[test]
fn plan_all_tiers_no_panic_and_bounded() {
    for vram in tiers() {
        let usable = vram.saturating_sub(PLAN_RESERVE_MB);
        for q in [ModelQuant::Q3, ModelQuant::Q4] {
            let bytes = model_bytes(q);
            let c = plan(vram, bytes, q);
            assert_eq!(c.vram_mb, vram);
            assert_eq!(c.ram_mb, RAM_64G);
            assert_eq!(c.quant, q);
            assert_eq!(c.model_mb, bytes >> 20);
            assert_invariants(&c, usable);
            assert_env_pairs_well_formed(&c);
            // 8 GiB 以上は dense を 0 に潰さない (256 MiB の床)。
            if vram >= 8 * GIB {
                assert!(
                    c.gpu_weight_mb >= 256,
                    "{vram} MiB {q:?}: weight={} が床未満",
                    c.gpu_weight_mb
                );
            }
        }
    }
}

#[test]
fn plan_dense_budget_monotone_with_vram() {
    for q in [ModelQuant::Q3, ModelQuant::Q4] {
        let mut prev: Option<GpuConfig> = None;
        for vram in tiers() {
            let c = plan(vram, model_bytes(q), q);
            if let Some(p) = prev.as_ref() {
                assert!(
                    c.gpu_weight_mb >= p.gpu_weight_mb,
                    "{q:?}: weight が VRAM 増加で減った ({} -> {})",
                    p.gpu_weight_mb,
                    c.gpu_weight_mb
                );
                assert!(
                    c.dense_est_mb == p.dense_est_mb,
                    "{q:?}: dense 推定が揺れた"
                );
            }
            prev = Some(c);
        }
    }
}

#[test]
fn plan_expert_budget_monotone_above_dense_floor() {
    // 8 GiB から 80 GiB までは expert も単調非減少 (dense のワーキングセット床を
    // 積んだ後は式の割合で増えるだけ)。
    let band = [8u64, 16, 24, 32, 48, 80];
    for q in [ModelQuant::Q3, ModelQuant::Q4] {
        let mut prev: Option<u64> = None;
        for gb in band {
            let e = plan(gb * GIB, model_bytes(q), q).expert_vram_mb;
            if let Some(p) = prev {
                assert!(e >= p, "{q:?}: {gb} GiB で expert が減った ({p} -> {e})");
            }
            prev = Some(e);
        }
    }
    // 8 GiB では dense のワーキングセット床が効き、expert は「使える VRAM - 床」。
    for q in [ModelQuant::Q3, ModelQuant::Q4] {
        let c = plan(8 * GIB, model_bytes(q), q);
        assert_eq!(c.gpu_weight_mb, DENSE_WORKING_SET_MB);
        assert_eq!(
            c.expert_vram_mb,
            (8 * GIB - PLAN_RESERVE_MB) - DENSE_WORKING_SET_MB
        );
        assert!(c.expert_vram_mb >= MIN_EXPERT_MB);
    }
}

/// 4→8 GiB の 1 か所だけは式の都合で expert が減る (dense のワーキング
/// セット床を優先するため)。「単調」を素朴に全段へ広げると誤検出するので、
/// 境界の挙動を明示的に縛る。180 GiB 以上は task 2482 で修正済み: 絶対上限
/// (22,000 MiB) が効くので expert は切らず、dense 側だけが頭打ちになる。
#[test]
fn plan_expert_step_boundaries_are_pinned() {
    for q in [ModelQuant::Q3, ModelQuant::Q4] {
        // 4 GiB は tight budget の外なので expert = usable * 72% (床を積まない)。
        let c4 = plan(4 * GIB, model_bytes(q), q);
        let usable4 = 4 * GIB - PLAN_RESERVE_MB;
        assert_eq!(c4.expert_vram_mb, usable4 * 72 / 100, "{q:?} 4 GiB");
        // 8 GiB は dense のワーキングセット床を優先するため expert が減る。
        let c8 = plan(8 * GIB, model_bytes(q), q);
        assert!(
            c8.expert_vram_mb < c4.expert_vram_mb,
            "{q:?}: 4->8 GiB の床優先が崩れた ({} -> {})",
            c4.expert_vram_mb,
            c8.expert_vram_mb
        );
        // 80 GiB では expert は絶対上限に張り付く。
        let c80 = plan(80 * GIB, model_bytes(q), q);
        assert_eq!(c80.expert_vram_mb, EXPERT_CAP_MB, "{q:?} 80 GiB");
        // 192 / 512 GiB も絶対上限のまま (task 2482: 以前は「使える VRAM の
        // 12% 未満」の下限が誤爆して expert=0 になっていた)。
        for gb in [192u64, 512] {
            let c = plan(gb * GIB, model_bytes(q), q);
            assert_eq!(
                c.expert_vram_mb, EXPERT_CAP_MB,
                "{q:?}: {gb} GiB で expert が上限に張り付いていない"
            );
            assert!(c.experts_on_gpu(), "{q:?}: {gb} GiB");
            assert_eq!(c.expert_gpu_min_hit, Some(0.0), "{q:?}: {gb} GiB");
            // dense 側は絶対上限で頭打ち。
            assert_eq!(c.gpu_weight_mb, WEIGHT_CAP_MB, "{q:?}: {gb} GiB");
        }
    }
}

#[test]
fn plan_tier_flags_follow_nominal_boundaries() {
    for vram in tiers() {
        let c = plan(vram, model_bytes(ModelQuant::Q4), ModelQuant::Q4);
        // prefill 資源は 10 GiB / 16 GiB の上限境界 (slack 込み) で切り替わる。
        if vram <= SMALL_VRAM_MB + VRAM_TIER_SLACK_MB {
            assert_eq!(
                (c.pread_threads, c.pf_chunk),
                (Some(8), Some(1024)),
                "{vram} MiB"
            );
        } else if vram <= 16 * GIB + VRAM_TIER_SLACK_MB {
            assert_eq!(
                (c.pread_threads, c.pf_chunk),
                (Some(12), Some(1536)),
                "{vram} MiB"
            );
        } else {
            assert_eq!((c.pread_threads, c.pf_chunk), (None, None), "{vram} MiB");
        }
        // RAM tier は 16 GiB 以下のカードだけ (64 GiB ホストなので RAM 条件は満たす)。
        assert_eq!(
            c.expert_ram.is_some(),
            vram <= RAM_TIER_MAX_VRAM_MB + VRAM_TIER_SLACK_MB,
            "{vram} MiB"
        );
        // 大きいカードは P45 ゲートを 0 にする (expert を載せている場合のみ)。
        if c.expert_vram_mb > 0 && vram >= 12 * GIB {
            assert_eq!(c.expert_gpu_min_hit, Some(0.0), "{vram} MiB");
        }
    }
}

#[test]
fn plan_and_env_pairs_are_deterministic() {
    for vram in tiers() {
        for q in [ModelQuant::Q3, ModelQuant::Q4] {
            let a = plan(vram, model_bytes(q), q);
            let b = plan(vram, model_bytes(q), q);
            assert_eq!(a, b, "{vram} MiB {q:?}: 同じ入力で値が変わった");
            assert_eq!(
                plan_env_pairs(&a),
                plan_env_pairs(&b),
                "{vram} MiB {q:?}: env 列が非決定的"
            );
            // 値を文字列化しても決定的 (同じ config から同じ値)。
            assert_eq!(
                plan_env_pairs(&a),
                plan_env_pairs(&a),
                "{vram} MiB {q:?}: 連続呼び出しで env 列が変わった"
            );
        }
    }
}

#[test]
fn plan_env_pairs_values_match_config_fields() {
    for vram in tiers() {
        for q in [ModelQuant::Q3, ModelQuant::Q4] {
            let c = plan(vram, model_bytes(q), q);
            let pairs = plan_env_pairs(&c);
            let get = |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.as_str());
            assert_eq!(
                get("DENNO_VRAM_RESERVE_MB"),
                Some(c.reserve_mb.to_string().as_str())
            );
            assert_eq!(
                get("DENNO_GPU_WEIGHT_MB"),
                Some(c.gpu_weight_mb.to_string().as_str()),
                "{vram} MiB {q:?}"
            );
            assert_eq!(
                get("DENNO_EXPERT_VRAM_MB"),
                Some(c.expert_vram_mb.to_string().as_str()),
                "{vram} MiB {q:?}"
            );
            // 数値はすべて u64 として読める (壊れた書式を出さない)。
            for (k, v) in &pairs {
                if *k == "DENNO_EXPERT_RAM_MB" {
                    assert_eq!(v, "auto", "{vram} MiB: RAM tier の値");
                } else {
                    assert!(v.parse::<u64>().is_ok(), "{vram} MiB: {k}={v} が数値でない");
                }
            }
        }
    }
}
