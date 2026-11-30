//! task 3282: `auto_config` の**量子型 × モデル規模 (1B..120B) 行列**の監査。
//!
//! 対象は純関数 `quant_from_expert_types` / `plan_gpu_config` / `plan_env_pairs`
//! / `apply_env_pairs` だけ (GPU・実 VRAM・実モデルは読まない。CPU-only・決定的)。
//!
//! 縛るもの:
//! - 対応量子型 (IQ2 / IQ3 / IQ4 / Q4_K / Q6_K / Q8_0 と、その同族の
//!   Q5_K / Q5_1 / Q4_0 / Q4_1 / Q5_0 / Q2_K / Q3_K) の分類が規則どおりで、
//!   混在は「1 本でも 4 bit 以上なら Q4」になること。
//! - モデル規模 1B..120B × 量子 9 種 × VRAM 段 (0 / 4 / 8 / 12 / 16 / 24 / 32 /
//!   48 / 80 / 192 GiB) の全組み合わせで、予算が上限内・0 に潰さない・
//!   モデル総量を超えない・和が式の係数 (40+72=112%) 以内であること。
//! - VRAM を 64 MiB 刻みで上げたときの単調性。dense ワーキングセット床が
//!   発火する vram=7,680 MiB の 1 段だけ expert / 和が減る (床優先の設計) ので、
//!   その 1 段を名指しで許し、他はすべて非減少を要求する。
//! - モデル規模を上げたときの単調性: dense 予算と和は常に非減少。expert は
//!   tight budget (16 GiB 以下) のカードでだけ減り得る (床が dense を優先する
//!   ため)。大きいカードでは非減少。
//! - env 列の直列化: キーの重複なし・`DENNO_` 接頭辞・値の空白なし・数値の
//!   再解釈一致・config との 1 対 1。適用すると env から同じ計画が読めること。
//! - `u64::MAX` 級の入力で panic / overflow せず、飽和して上限に張り付くこと。
//!
//! 監査で見つけて直した実バグ (task 3282): `quant_from_expert_types` が
//! Q8_0 を「それ以外」の枝に落として Q3 (dense 68%) 扱いにしていた。Q8_0 は
//! 8 bit で expert が 4 bit 系より重いので、dense の割合は Q4 側 (51%) のほうが
//! 近い。Q8_0 の expert を持つモデルで dense を過大評価し、expert 予算を実際
//! より小さく見積もっていた。回帰は
//! `q8_0_experts_use_the_q4_bucket_after_the_fix` が縛る。IQ2 / IQ3 / IQ4 /
//! Q4_K / Q6_K の分類は変えていない (下の表が固定する)。
//!
//! `cargo test --release -p denno-engine --test auto_config_quant_matrix_3282
//! -- --test-threads=1`。

use std::collections::BTreeSet;

use denno_engine::auto_config::{
    apply_env_pairs, plan_env_pairs, plan_gpu_config, plan_line, quant_from_expert_types,
    GpuConfig, ModelQuant, EXPERT_CAP_MB, MID_VRAM_MB, MIN_EXPERT_MB, MIN_HIT_ZERO_FROM_MB,
    PLAN_RESERVE_MB, RAM_TIER_MAX_VRAM_MB, RAM_TIER_MIN_RAM_MB, SMALL_VRAM_MB, VRAM_TIER_SLACK_MB,
    WEIGHT_CAP_MB,
};
use denno_engine::kquant::GgmlType;

/// 1 GiB (MiB 単位)。
const GIB: u64 = 1024;
/// 実カードを想定したホスト RAM (64 GiB)。
const RAM_64G: u64 = 64 * GIB;

/// 監査するモデル規模 (10 億パラメータ単位)。1B から 120B まで。
const PARAMS_B: [u64; 11] = [1, 2, 3, 4, 7, 8, 14, 20, 32, 70, 120];

/// 監査する VRAM 段 (MiB)。0 (未知) から 192 GiB まで。
const VRAM_TIERS_MB: [u64; 10] = [
    0,
    4 * GIB,
    8 * GIB,
    12 * GIB,
    16 * GIB,
    24 * GIB,
    32 * GIB,
    48 * GIB,
    80 * GIB,
    192 * GIB,
];

/// 量子型ごとの監査ケース。
///
/// `bits_x100` は平均ビット/重みの**推定** (GGUF のブロック量子の実効値から
/// 丸めた値)。実測ではない。`class` は `quant_from_expert_types` が返すべき
/// 分類で、表と実装の食い違いをテストで検出する。
struct QuantCase {
    name: &'static str,
    ty: GgmlType,
    bits_x100: u64,
    class: ModelQuant,
}

/// 対応量子型 (タスク指定の 6 種 + 同族 3 種)。
const QUANT_CASES: [QuantCase; 9] = [
    QuantCase {
        name: "IQ2_S",
        ty: GgmlType::IQ2S,
        bits_x100: 250,
        class: ModelQuant::Q3,
    },
    QuantCase {
        name: "IQ2_XXS",
        ty: GgmlType::IQ2Xxs,
        bits_x100: 206,
        class: ModelQuant::Q3,
    },
    QuantCase {
        name: "IQ3_XXS",
        ty: GgmlType::IQ3Xxs,
        bits_x100: 306,
        class: ModelQuant::Q3,
    },
    QuantCase {
        name: "IQ3_S",
        ty: GgmlType::IQ3S,
        bits_x100: 344,
        class: ModelQuant::Q3,
    },
    QuantCase {
        name: "IQ4_NL",
        ty: GgmlType::IQ4Nl,
        bits_x100: 450,
        class: ModelQuant::Q3,
    },
    QuantCase {
        name: "IQ4_XS",
        ty: GgmlType::IQ4Xs,
        bits_x100: 425,
        class: ModelQuant::Q3,
    },
    QuantCase {
        name: "Q4_K",
        ty: GgmlType::Q4K,
        bits_x100: 450,
        class: ModelQuant::Q4,
    },
    QuantCase {
        name: "Q6_K",
        ty: GgmlType::Q6K,
        bits_x100: 656,
        class: ModelQuant::Q4,
    },
    QuantCase {
        name: "Q8_0",
        ty: GgmlType::Q8_0,
        bits_x100: 850,
        class: ModelQuant::Q4,
    },
];

/// `params_b` 十億パラメータのモデルの重み合計バイト数 (推定)。
fn model_bytes(params_b: u64, bits_x100: u64) -> u64 {
    params_b
        .saturating_mul(1_000_000_000)
        .saturating_mul(bits_x100)
        / 800
}

/// 1 計画の共通不変条件。
fn check_plan(c: &GpuConfig, ctx: &str) {
    let usable = c.vram_mb.saturating_sub(PLAN_RESERVE_MB);
    assert_eq!(c.reserve_mb, PLAN_RESERVE_MB, "{ctx}: reserve");
    assert_eq!(
        c.dense_est_mb,
        c.model_mb.saturating_mul(c.quant.dense_pct()) / 100,
        "{ctx}: dense_est"
    );
    // 単一項は使える VRAM と絶対上限の範囲。
    assert!(
        c.gpu_weight_mb <= usable,
        "{ctx}: weight={} > usable={usable}",
        c.gpu_weight_mb
    );
    assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB, "{ctx}: weight > cap");
    assert!(
        c.expert_vram_mb <= usable,
        "{ctx}: expert={} > usable={usable}",
        c.expert_vram_mb
    );
    assert!(c.expert_vram_mb <= EXPERT_CAP_MB, "{ctx}: expert > cap");
    // 0 に潰さない / 下限未満の中途半端な常駐を作らない。
    assert!(c.gpu_weight_mb >= 256.min(usable), "{ctx}: weight が床未満");
    assert!(
        c.expert_vram_mb == 0 || c.expert_vram_mb >= MIN_EXPERT_MB,
        "{ctx}: expert={} が 0 でも下限以上でもない",
        c.expert_vram_mb
    );
    // 実在する重みを超えて要求しない。
    if c.model_mb > 0 {
        assert!(
            c.gpu_weight_mb <= c.model_mb.max(256),
            "{ctx}: weight={} > model={}",
            c.gpu_weight_mb,
            c.model_mb
        );
        let expert_total = c.model_mb.saturating_sub(c.dense_est_mb);
        assert!(
            c.expert_vram_mb <= expert_total,
            "{ctx}: expert={} > expert_total={expert_total}",
            c.expert_vram_mb
        );
    }
    // 和の上限は式の係数 40% + 72% = 112% (飽和して比較)。
    let sum = c.gpu_weight_mb.saturating_add(c.expert_vram_mb);
    assert!(
        sum <= usable.saturating_mul(112) / 100,
        "{ctx}: sum={sum} > usable*1.12"
    );
    // フラグは値と一致する。
    assert_eq!(c.expert_gpu, c.expert_vram_mb > 0, "{ctx}: expert_gpu");
    assert_eq!(
        c.experts_on_gpu(),
        c.expert_vram_mb > 0,
        "{ctx}: experts_on_gpu"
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

/// 量子型の分類が規則どおりであること (実装とこの表を突き合わせる)。
#[test]
fn supported_quant_types_classify_like_the_rule() {
    // 単独。
    for case in &QUANT_CASES {
        assert_eq!(
            quant_from_expert_types([case.ty]),
            Some(case.class),
            "{} の分類",
            case.name
        );
    }
    // 4 bit 以上 (Q4 側) と IQ/低位 (Q3 側) の全 2 元混在は必ず Q4。
    let q4_side = [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q5_1,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
    ];
    let q3_side = [
        GgmlType::IQ2Xxs,
        GgmlType::IQ2Xs,
        GgmlType::IQ2S,
        GgmlType::IQ3Xxs,
        GgmlType::IQ3S,
        GgmlType::IQ4Nl,
        GgmlType::IQ4Xs,
        GgmlType::Q2K,
        GgmlType::Q3K,
    ];
    for a in q4_side {
        for b in q3_side {
            assert_eq!(
                quant_from_expert_types([a, b]),
                Some(ModelQuant::Q4),
                "{a:?}+{b:?} は Q4"
            );
            assert_eq!(
                quant_from_expert_types([b, a]),
                Some(ModelQuant::Q4),
                "{b:?}+{a:?} は Q4"
            );
        }
    }
    // 低位どうしは Q3。
    for a in q3_side {
        for b in q3_side {
            assert_eq!(
                quant_from_expert_types([a, b]),
                Some(ModelQuant::Q3),
                "{a:?}+{b:?} は Q3"
            );
        }
    }
    // expert が無い (空) モデルは None。
    assert_eq!(quant_from_expert_types(Vec::<GgmlType>::new()), None);
}

/// task 3282 の回帰: Q8_0 の expert は Q4 側 (dense 51%) で見積もる。
///
/// 修正前は Q8_0 が「それ以外」に落ちて Q3 (dense 68%) だった。7B 級の
/// Q8_0 モデル + 16 GiB カードで expert 予算が 2,260 MiB → 3,460 MiB に増える
/// (dense の過大評価が取れる)。
#[test]
fn q8_0_experts_use_the_q4_bucket_after_the_fix() {
    assert_eq!(
        quant_from_expert_types([GgmlType::Q8_0]),
        Some(ModelQuant::Q4)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ3Xxs, GgmlType::Q8_0]),
        Some(ModelQuant::Q4),
        "Q8_0 が 1 本でもあれば dense の割合は小さい側 (Q4)"
    );
    // IQ2 / IQ3 / IQ4 / Q4_K / Q6_K の分類は据え置き。
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ2S]),
        Some(ModelQuant::Q3)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ3Xxs]),
        Some(ModelQuant::Q3)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::IQ4Nl]),
        Some(ModelQuant::Q3)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::Q4K]),
        Some(ModelQuant::Q4)
    );
    assert_eq!(
        quant_from_expert_types([GgmlType::Q6K]),
        Some(ModelQuant::Q4)
    );

    // 7B Q8_0 (8.5 bit) の計画: 16 GiB で expert が dense 推定の残りまで載る。
    let bytes = model_bytes(7, 850);
    let c = plan_gpu_config(16 * GIB, RAM_64G, bytes, ModelQuant::Q4);
    check_plan(&c, "7B Q8_0 16GiB");
    assert_eq!(c.expert_vram_mb, 3_476, "expert 予算 (修正前は 2,270)");
    // Q3 扱いのままなら dense 推定が 68% になり、expert が減る。
    let q3 = plan_gpu_config(16 * GIB, RAM_64G, bytes, ModelQuant::Q3);
    assert!(q3.expert_vram_mb < c.expert_vram_mb);
    assert_eq!(q3.expert_vram_mb, 2_270);
}

/// 1B..120B × 量子 9 種 × VRAM 10 段の全組み合わせで予算が妥当。
#[test]
fn plan_matrix_1b_to_120b_keeps_budgets_valid() {
    let mut plans = 0usize;
    for case in &QUANT_CASES {
        // 分類は実装から引く (表と実装の一致は別テストで縛る)。
        let class = quant_from_expert_types([case.ty]).expect("量子型の分類");
        assert_eq!(class, case.class, "{} の分類", case.name);
        for &params_b in &PARAMS_B {
            let bytes = model_bytes(params_b, case.bits_x100);
            for &vram in &VRAM_TIERS_MB {
                let c = plan_gpu_config(vram, RAM_64G, bytes, class);
                check_plan(&c, &format!("{} {}B {} MiB", case.name, params_b, vram));
                assert_eq!(c.vram_mb, vram);
                assert_eq!(c.ram_mb, RAM_64G);
                assert_eq!(c.model_mb, bytes >> 20);
                assert_eq!(c.quant, class);
                plans += 1;
            }
        }
    }
    assert_eq!(
        plans,
        QUANT_CASES.len() * PARAMS_B.len() * VRAM_TIERS_MB.len()
    );
}

/// VRAM を 64 MiB 刻みで上げたときの単調性。
///
/// 許す減りは vram=7,680 MiB の 1 段だけ (dense のワーキングセット床が
/// 発火し、expert と和が「使える VRAM の 112%」から「使える VRAM ちょうど」へ
/// 切り替わる)。それ以外の段で減ったら設計の崩れ。
#[test]
fn vram_sweep_is_monotone_except_the_working_set_step() {
    let mut sweep = Vec::new();
    let mut v = 0u64;
    while v <= 16 * GIB + VRAM_TIER_SLACK_MB + 1 {
        sweep.push(v);
        v += 64;
    }
    sweep.extend_from_slice(&[
        17_408,
        20_480,
        24_564,
        32_607,
        49_152,
        65_536,
        98_304,
        131_072,
        262_144,
        1024 * GIB,
    ]);

    for case in &QUANT_CASES {
        let class = quant_from_expert_types([case.ty]).expect("量子型の分類");
        for &params_b in &[1u64, 7, 32, 120] {
            let bytes = model_bytes(params_b, case.bits_x100);
            let mut prev: Option<(u64, u64, u64)> = None;
            for &vram in &sweep {
                let c = plan_gpu_config(vram, RAM_64G, bytes, class);
                let sum = c.gpu_weight_mb.saturating_add(c.expert_vram_mb);
                if let Some((pw, pe, ps)) = prev {
                    assert!(
                        c.gpu_weight_mb >= pw,
                        "{} {}B: vram={vram} で dense が減った ({pw} -> {})",
                        case.name,
                        params_b,
                        c.gpu_weight_mb
                    );
                    if vram != 7_680 {
                        assert!(
                            c.expert_vram_mb >= pe,
                            "{} {}B: vram={vram} で expert が減った ({pe} -> {})",
                            case.name,
                            params_b,
                            c.expert_vram_mb
                        );
                        assert!(
                            sum >= ps,
                            "{} {}B: vram={vram} で和が減った ({ps} -> {sum})",
                            case.name,
                            params_b
                        );
                    }
                }
                prev = Some((c.gpu_weight_mb, c.expert_vram_mb, sum));
            }
        }
    }
}

/// モデル規模を 1B から 120B へ上げたときの単調性。
///
/// dense 予算と和は常に非減少。expert は tight budget (16 GiB 以下 + slack) の
/// カードでだけ減り得る: 床が dense を優先するので、dense 推定が床を超えると
/// 残りが expert から取られる。大きいカードでは非減少。
#[test]
fn model_size_sweep_is_monotone() {
    let mut tight_expert_drops = 0usize;
    for case in &QUANT_CASES {
        let class = quant_from_expert_types([case.ty]).expect("量子型の分類");
        for &vram in &VRAM_TIERS_MB {
            let tight = vram <= MID_VRAM_MB + VRAM_TIER_SLACK_MB;
            let mut prev: Option<(u64, u64, u64)> = None;
            for &params_b in &PARAMS_B {
                let bytes = model_bytes(params_b, case.bits_x100);
                let c = plan_gpu_config(vram, RAM_64G, bytes, class);
                let sum = c.gpu_weight_mb.saturating_add(c.expert_vram_mb);
                if let Some((pw, pe, ps)) = prev {
                    assert!(
                        c.gpu_weight_mb >= pw,
                        "{} vram={vram}: {params_b}B で dense が減った ({pw} -> {})",
                        case.name,
                        c.gpu_weight_mb
                    );
                    assert!(
                        sum >= ps,
                        "{} vram={vram}: {params_b}B で和が減った ({ps} -> {sum})",
                        case.name
                    );
                    if !tight {
                        assert!(
                            c.expert_vram_mb >= pe,
                            "{} vram={vram}: {params_b}B で expert が減った ({pe} -> {})",
                            case.name,
                            c.expert_vram_mb
                        );
                    } else if c.expert_vram_mb < pe {
                        tight_expert_drops += 1;
                    }
                }
                prev = Some((c.gpu_weight_mb, c.expert_vram_mb, sum));
            }
        }
    }
    // 減るのは「dense 床が発火する小さいカード」だけ。0 件だと分岐が
    // 死んでいるので、1 件以上あること (= この緩和が実際に効いている) を縛る。
    assert!(tight_expert_drops > 0, "tight カードの expert 減少が 0 件");
}

/// env 列の直列化が config と 1 対 1 で、適用すると env から同じ計画が読める。
#[test]
fn env_pairs_serialize_plan_faithfully() {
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
    for k in KEYS {
        std::env::remove_var(k);
    }

    for case in &QUANT_CASES {
        let class = quant_from_expert_types([case.ty]).expect("量子型の分類");
        for &params_b in &[1u64, 7, 32, 120] {
            let bytes = model_bytes(params_b, case.bits_x100);
            for &vram in &[
                2_048u64,
                8 * GIB,
                12 * GIB,
                16 * GIB + 256,
                32_607,
                64 * GIB,
            ] {
                let c = plan_gpu_config(vram, RAM_64G, bytes, class);
                let ctx = format!("{} {}B {vram} MiB", case.name, params_b);
                let pairs = plan_env_pairs(&c);

                // 構造: キーの重複なし・接頭辞・値の形。
                let mut seen = BTreeSet::new();
                for (k, v) in &pairs {
                    assert!(k.starts_with("DENNO_"), "{ctx}: {k} が DENNO_ でない");
                    assert!(seen.insert(*k), "{ctx}: {k} が重複");
                    assert!(!v.is_empty(), "{ctx}: {k} の値が空");
                    assert_eq!(v.trim(), v.as_str(), "{ctx}: {k} の値に空白");
                    match *k {
                        "DENNO_EXPERT_GPU_MIN_HIT" => {
                            let f: f32 = v.parse().unwrap_or_else(|_| panic!("{ctx}: {k}={v}"));
                            assert!(f.is_finite() && (0.0..=1.0).contains(&f), "{ctx}: {k}={v}");
                        }
                        "DENNO_EXPERT_RAM_MB" => assert_eq!(v, "auto", "{ctx}: {k}"),
                        "DENNO_EXPERT_GPU"
                        | "DENNO_EXPERT_IQ_GPU"
                        | "DENNO_MIX_GPU"
                        | "DENNO_ROUTER_GPU" => assert_eq!(v, "1", "{ctx}: {k}"),
                        _ => {
                            let n: u64 = v.parse().unwrap_or_else(|_| panic!("{ctx}: {k}={v}"));
                            assert!(n <= u64::from(u32::MAX), "{ctx}: {k}={v} が大きすぎる");
                        }
                    }
                }

                // config との 1 対 1 (出るキーがちょうど計画の内容と一致する)。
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
                    get("DENNO_EXPERT_GPU").is_some(),
                    c.experts_on_gpu(),
                    "{ctx}"
                );
                assert_eq!(
                    get("DENNO_EXPERT_IQ_GPU").is_some(),
                    c.experts_on_gpu(),
                    "{ctx}"
                );
                assert_eq!(
                    get("DENNO_EXPERT_GPU_MIN_HIT").is_some(),
                    c.expert_gpu_min_hit.is_some(),
                    "{ctx}"
                );
                assert_eq!(
                    get("DENNO_EXPERT_RAM_MB").is_some(),
                    c.expert_ram.is_some(),
                    "{ctx}"
                );
                assert_eq!(
                    get("DENNO_PF_PREAD_THREADS").is_some(),
                    c.pread_threads.is_some(),
                    "{ctx}"
                );
                assert_eq!(
                    get("DENNO_PF_CHUNK").is_some(),
                    c.pf_chunk.is_some(),
                    "{ctx}"
                );
                // GPU 経路の 2 本は常に出る (task 1377)。
                assert_eq!(get("DENNO_MIX_GPU"), Some("1".to_string()), "{ctx}");
                assert_eq!(get("DENNO_ROUTER_GPU"), Some("1".to_string()), "{ctx}");

                // 適用: 未設定の env には全部書く。
                let (applied, kept) = apply_env_pairs(&pairs);
                assert_eq!(applied.len(), pairs.len(), "{ctx}: applied");
                assert!(kept.is_empty(), "{ctx}: kept");
                for (k, v) in &pairs {
                    assert_eq!(&std::env::var(k).unwrap(), v, "{ctx}: {k} の適用値");
                }
                // 2 回目: 既に値があるので、`auto` の 1 本だけ書き直す。
                let (applied2, kept2) = apply_env_pairs(&pairs);
                let auto_keys: Vec<&str> = pairs
                    .iter()
                    .filter(|(_, v)| v == "auto")
                    .map(|(k, _)| *k)
                    .collect();
                assert_eq!(applied2, auto_keys, "{ctx}: 2 回目");
                assert_eq!(
                    kept2.len(),
                    pairs.len() - auto_keys.len(),
                    "{ctx}: 2 回目 kept"
                );

                // 直列化は決定的 (同じ入力 → 同じ列)。
                assert_eq!(plan_env_pairs(&c), pairs, "{ctx}: 非決定的");

                for k in KEYS {
                    std::env::remove_var(k);
                }
            }
        }
    }
}

/// `u64::MAX` 級の入力でも panic / overflow せず、飽和して上限に張り付く。
#[test]
fn extreme_inputs_saturate_without_panic() {
    let inputs = [
        (u64::MAX, u64::MAX, u64::MAX),
        (u64::MAX, 0, u64::MAX),
        (0, u64::MAX, u64::MAX),
        (0, 0, 0),
        (1, 1, 1),
        (u64::MAX / 2, 1, u64::MAX),
    ];
    for (vram, ram, bytes) in inputs {
        for q in [ModelQuant::Q3, ModelQuant::Q4] {
            let c = plan_gpu_config(vram, ram, bytes, q);
            check_plan(
                &c,
                &format!("extreme vram={vram} ram={ram} bytes={bytes} {q:?}"),
            );
            assert_eq!(c.model_mb, bytes >> 20);
            // 巨大入力でも絶対上限を超えない。
            assert!(c.gpu_weight_mb <= WEIGHT_CAP_MB);
            assert!(c.expert_vram_mb <= EXPERT_CAP_MB);
            // ログ行も 1 行で作れる。
            let line = plan_line(&c, &[], &[]);
            assert!(line.starts_with("[auto-config] plan"));
            assert!(!line.contains('\n'));
            // env 列の値も再解釈できる。
            for (k, v) in plan_env_pairs(&c) {
                assert!(!v.is_empty(), "{k}");
            }
        }
    }
    // モデル未知 (0 バイト) は dense 推定も expert 総量も 0 なので、割合の式の
    // 上限 (32 GiB で dense 12,000 / expert 22,000 MiB) がそのまま出る。予算は
    // 上限であって予約ではないので、これは異常ではない (実効はカードの空きで
    // 丸められる)。0 バイトでも 256 MiB の床は下回らない。
    let zero = plan_gpu_config(32 * GIB, RAM_64G, 0, ModelQuant::Q4);
    assert_eq!(zero.gpu_weight_mb, 12_000);
    assert_eq!(zero.expert_vram_mb, 22_000);
    assert!(zero.gpu_weight_mb >= 256);
    // 1 バイトでも MiB 切り捨てで 0 になり、同じ計画になる。
    let one = plan_gpu_config(32 * GIB, RAM_64G, 1, ModelQuant::Q4);
    assert_eq!(one.model_mb, 0);
    assert_eq!(one.gpu_weight_mb, zero.gpu_weight_mb);
    assert_eq!(one.expert_vram_mb, zero.expert_vram_mb);
}
