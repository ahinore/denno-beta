//! task 4449: ステアリング / 介入ベクトルと `logit_bias` の数値安定性・境界監査。
//!
//! CPU のみ・ネットワーク無し・決定論。対象:
//!
//! - `denno_engine::model::steer` の公開 API (`init` / `import_snapshot` /
//!   `set_apply` / `set_rules` / `snapshot`) と `Apply::apply_one`。
//! - `denno_engine::sampler` の `apply_logit_bias` と `Sampler::sample`。
//!
//! `logit_bias` は現状 server が受理して無視する (engine に index 経路が無い)。
//! このファイルは、将来 bias map を engine に配線しても語彙外 id / 非有限値 /
//! 極端な有限値でパニック・OOB・NaN 伝染を起こさないことを、正規の安全経路
//! [`apply_logit_bias`] と sampler の実コードで固定する。
//!
//! 各テストは固有の `DENNO_STEER_DIR` を使い、`--test-threads=1` 前提で
//! プロセス env を共有する。終了時に一時ディレクトリを消す。

use std::path::PathBuf;

use denno_engine::model::steer::{self, Mode, RuleSpec, Shape, Snapshot, Term};
use denno_engine::sampler::{apply_logit_bias, Sampler, MAX_BIAS_LOGIT};

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn shape() -> Shape {
    Shape {
        n_layer: 3,
        n_hc: 2,
        n_embd: 4,
    }
}

/// テストごとに固有のディレクトリを作り、ステアリングのグローバルを初期化する。
fn setup(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("denno-4449-{}-{tag}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("一時ディレクトリ");
    std::env::set_var("DENNO_STEER_DIR", &dir);
    // 記録・正規直交化の env ゲートを既定に戻す (プロセス共有)。
    std::env::remove_var("DENNO_STEER_ORTHO");
    std::env::remove_var("DENNO_STEER_RECORD");
    steer::reset_for_test();
    steer::init(shape(), "test-model");
    dir
}

fn cleanup(dir: &PathBuf) {
    let _ = std::fs::remove_dir_all(dir);
}

/// 決定的な平均ベクトルを持つスナップショット。
fn snapshot(s: &Shape, name: &str, f: impl Fn(usize) -> f32) -> Snapshot {
    Snapshot {
        name: name.to_string(),
        tokens: 4,
        created: 1,
        model: "test-model".to_string(),
        layers: s.n_layer,
        n_hc: s.n_hc,
        n_embd: s.n_embd,
        mean: (0..s.len()).map(f).collect(),
    }
}

/// 全要素が有限か。
fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn work_row(s: &Shape) -> Vec<f32> {
    (0..s.stride())
        .map(|i| ((i * 7) % 11) as f32 * 0.375 - 1.5)
        .collect()
}

// ---------------------------------------------------------------------------
// logit_bias: 語彙外 id
// ---------------------------------------------------------------------------

#[test]
fn logit_bias_out_of_vocab_ids_are_ignored_without_panic() {
    let mut logits = vec![0.5f32, -1.0, 2.0, 0.0, 3.5, -0.25, 1.0, -2.0];
    let before = logits.clone();
    let n = logits.len();

    let bias: Vec<(usize, f32)> = vec![
        ((-1i64) as usize, 5.0), // 負値を usize にキャストした巨大値
        (n, 7.0),                // ちょうど vocab_size
        (n + 1, 7.0),
        (u32::MAX as usize, 1.0),
        (usize::MAX, 1.0),
    ];
    let applied = apply_logit_bias(&mut logits, &bias);

    assert_eq!(applied, 0, "語彙外 id は 1 件も適用しない");
    assert!(bit_eq(&logits, &before), "語彙外 id で logits が変わった");
}

#[test]
fn logit_bias_in_range_id_is_applied() {
    let mut logits = vec![0.0f32; 4];
    let applied = apply_logit_bias(&mut logits, &[(2, 1.5), (0, -2.0)]);
    assert_eq!(applied, 2);
    assert_eq!(logits, vec![-2.0, 0.0, 1.5, 0.0]);
}

// ---------------------------------------------------------------------------
// logit_bias: 非有限値 / 極端な有限値
// ---------------------------------------------------------------------------

#[test]
fn logit_bias_non_finite_values_are_ignored() {
    let mut logits = vec![1.0f32, 2.0, 3.0, 4.0];
    let before = logits.clone();
    let bias = vec![
        (0, f32::NAN),
        (1, f32::INFINITY),
        (2, f32::NEG_INFINITY),
        (3, f32::NAN),
    ];
    let applied = apply_logit_bias(&mut logits, &bias);
    assert_eq!(applied, 0, "NaN / +Inf / -Inf は適用しない");
    assert!(bit_eq(&logits, &before), "非有限 bias で logits が変わった");
    assert!(all_finite(&logits));
}

#[test]
fn logit_bias_extreme_finite_values_clamp_to_finite() {
    let mut logits = vec![f32::MAX, f32::MIN, 0.0, 1.0];
    let bias = vec![(0, f32::MAX), (1, f32::MIN), (2, f32::MAX), (3, -f32::MAX)];
    let applied = apply_logit_bias(&mut logits, &bias);
    assert_eq!(applied, 4);
    assert!(
        all_finite(&logits),
        "極端な有限 bias で非有限になった: {logits:?}"
    );
    for &x in &logits {
        assert!(
            x.abs() <= MAX_BIAS_LOGIT,
            "クランプ上限を超えた: {x} > {MAX_BIAS_LOGIT}"
        );
    }
    // 正負の向きは保たれる。
    assert!(logits[0] > 0.0 && logits[2] > 0.0);
    assert!(logits[1] < 0.0 && logits[3] < 0.0);
}

#[test]
fn logit_bias_empty_is_bit_identical_even_with_odd_logits() {
    let mut logits = vec![f32::NAN, -0.0, 0.0, f32::INFINITY, 1.25];
    let before = logits.clone();
    let applied = apply_logit_bias(&mut logits, &[]);
    assert_eq!(applied, 0);
    assert!(bit_eq(&logits, &before), "空 bias が logits を変えた");
}

#[test]
fn logit_bias_huge_map_with_duplicates_and_oob_stays_finite() {
    let n = 16usize;
    let mut logits = vec![0.0f32; n];
    let mut bias = Vec::with_capacity(100_000);
    for i in 0..100_000usize {
        // 8 割は語彙内、2 割は語彙外 (負キャスト含む)。
        if i % 5 == 0 {
            bias.push((n + i, 1.0));
        } else if i % 7 == 0 {
            bias.push((usize::MAX - i, 1.0));
        } else {
            bias.push((i % n, 0.001));
        }
    }
    let applied = apply_logit_bias(&mut logits, &bias);
    assert!(applied > 0);
    assert!(all_finite(&logits), "巨大 map で非有限になった");
}

// ---------------------------------------------------------------------------
// logit_bias の後段 (sampler) が NaN / Inf で壊れない
// ---------------------------------------------------------------------------

#[test]
fn sampler_survives_direct_non_finite_logits() {
    // bias 適用を経由せず、生 logits に NaN / ±Inf が混ざっても sampler は
    // パニックせず範囲内の添字を返す (既存の防御の回帰)。
    let logits = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0];
    for seed in 0..16u64 {
        let mut s = Sampler::new(Some(1.0), Some(5), Some(0.95), Some(seed));
        let idx = s.sample(&logits);
        assert!(idx < logits.len(), "seed {seed}: OOB 添字 {idx}");
    }
    let mut greedy = Sampler::new(Some(0.0), None, None, Some(0));
    assert!(greedy.sample(&logits) < logits.len());
    // 空 logits でも 0 を返す (契約外入力の防御)。
    assert_eq!(greedy.sample(&[]), 0);
}

#[test]
fn sampler_after_adversarial_bias_is_finite_and_in_range() {
    let mut logits = vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let bias = vec![
        (0, f32::NAN),
        (1, f32::INFINITY),
        (2, f32::NEG_INFINITY),
        (3, f32::MAX),
        (4, f32::MIN),
        (5, 1e38),
        (6, -1e38),
        (1000, 9.0), // 語彙外
        (usize::MAX, 9.0),
    ];
    let applied = apply_logit_bias(&mut logits, &bias);
    assert_eq!(applied, 4, "語彙内の有限 bias (3,4,5,6) だけ適用");
    assert!(
        all_finite(&logits),
        "bias 適用後に非有限が残った: {logits:?}"
    );

    for seed in 0..32u64 {
        let mut s = Sampler::new(Some(0.8), Some(8), Some(0.9), Some(seed));
        let idx = s.sample(&logits);
        assert!(idx < logits.len(), "seed {seed}: OOB 添字 {idx}");
    }
}

// ---------------------------------------------------------------------------
// ステアリング: 0.0 / 空 = 厳密な恒等
// ---------------------------------------------------------------------------

#[test]
fn steering_zero_alpha_is_bit_identical() {
    let dir = setup("alpha0");
    let s = shape();
    steer::import_snapshot(snapshot(&s, "A", |i| (i as f32) * 0.125 - 1.0), None)
        .expect("import A");
    let h0 = work_row(&s);

    for mode in [Mode::Subtract, Mode::Project] {
        let st = steer::set_apply(
            vec![Term {
                snapshot: "A".into(),
                coef: 1.0,
            }],
            0,
            s.n_layer,
            0.0,
            mode,
        )
        .expect("set_apply alpha 0");
        let apply = st.apply.clone().expect("apply が付いている");
        for il in 0..s.n_layer {
            let mut h = h0.clone();
            apply.apply_one(il, &mut h);
            assert!(
                bit_eq(&h, &h0),
                "{}: alpha 0 で層 {il} の値が変わった",
                mode.name()
            );
        }
    }
    steer::clear_apply();
    cleanup(&dir);
}

#[test]
fn steering_empty_terms_and_empty_rules_are_rejected() {
    let dir = setup("empty");
    assert!(
        steer::set_apply(vec![], 0, 1, 1.0, Mode::Subtract).is_err(),
        "空 terms の set_apply が通った"
    );
    assert!(
        steer::set_rules(vec![]).is_err(),
        "空 rules の set_rules が通った"
    );
    assert!(
        steer::set_rules(vec![RuleSpec {
            terms: vec![],
            from: 0,
            to: 1,
            alpha: 1.0,
            mode: Mode::Subtract,
        }])
        .is_err(),
        "terms が空の規則が通った"
    );
    cleanup(&dir);
}

// ---------------------------------------------------------------------------
// ステアリング: 非有限 / 極端な倍率 / 次元不一致
// ---------------------------------------------------------------------------

#[test]
fn steering_non_finite_snapshot_mean_is_rejected() {
    let dir = setup("nonfinite-mean");
    let s = shape();
    for (tag, bad) in [
        ("nan", f32::NAN),
        ("inf", f32::INFINITY),
        ("ninf", f32::NEG_INFINITY),
    ] {
        let snap = snapshot(&s, "A", move |_| bad);
        let r = steer::import_snapshot(snap, None);
        assert!(r.is_err(), "{tag} の平均を持つスナップショットが受理された");
    }
    cleanup(&dir);
}

#[test]
fn steering_mismatched_dimension_snapshot_is_rejected() {
    let dir = setup("mismatch");
    let s = shape();
    let good = snapshot(&s, "A", |i| i as f32);
    // 層数 / ストリーム数 / 埋め込み次元をそれぞれずらす。
    for (layers, n_hc, n_embd) in [
        (s.n_layer + 1, s.n_hc, s.n_embd),
        (s.n_layer, s.n_hc + 1, s.n_embd),
        (s.n_layer, s.n_hc, s.n_embd + 1),
    ] {
        let mut bad = good.clone();
        bad.name = format!("bad-{layers}-{n_hc}-{n_embd}");
        bad.layers = layers;
        bad.n_hc = n_hc;
        bad.n_embd = n_embd;
        // 平均の長さは元のまま (形だけ違う)。
        let r = steer::import_snapshot(bad, None);
        assert!(
            r.is_err(),
            "次元不一致 ({layers}x{n_hc}x{n_embd}) が受理された"
        );
    }
    // 平均の長さだけ違う場合も拒否。
    let mut bad = good;
    bad.mean.pop();
    assert!(steer::import_snapshot(bad, None).is_err());
    cleanup(&dir);
}

#[test]
fn steering_non_finite_or_extreme_scale_is_rejected() {
    let dir = setup("scale");
    let s = shape();
    steer::import_snapshot(snapshot(&s, "A", |i| i as f32 * 0.01), None).expect("import A");

    let term = vec![Term {
        snapshot: "A".into(),
        coef: 1.0,
    }];
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e38,
        -1e38,
        f32::MAX,
    ] {
        let r = steer::set_apply(term.clone(), 0, s.n_layer, bad, Mode::Subtract);
        assert!(r.is_err(), "alpha {bad} が受理された");
    }
    for bad in [f32::NAN, f32::INFINITY, 1e38, -1e38] {
        let r = steer::set_apply(
            vec![Term {
                snapshot: "A".into(),
                coef: bad,
            }],
            0,
            s.n_layer,
            1.0,
            Mode::Subtract,
        );
        assert!(r.is_err(), "coef {bad} が受理された");
    }
    // 有限の通常値は通る。
    assert!(steer::set_apply(term, 0, s.n_layer, 1.0, Mode::Subtract).is_ok());
    cleanup(&dir);
}

// ---------------------------------------------------------------------------
// ステアリング: ゼロノルム / 範囲外層
// ---------------------------------------------------------------------------

#[test]
fn steering_zero_norm_vector_is_safe_and_bit_identical() {
    let dir = setup("zeronorm");
    let s = shape();
    steer::import_snapshot(snapshot(&s, "Z", |_| 0.0), None).expect("import Z");
    let h0 = work_row(&s);

    for mode in [Mode::Subtract, Mode::Project] {
        let st = steer::set_apply(
            vec![Term {
                snapshot: "Z".into(),
                coef: 1.0,
            }],
            0,
            s.n_layer,
            1.0,
            mode,
        )
        .expect("set_apply zero-norm");
        let apply = st.apply.clone().expect("apply");
        for il in 0..s.n_layer {
            let mut h = h0.clone();
            apply.apply_one(il, &mut h);
            assert!(all_finite(&h), "{}: ゼロノルムで非有限", mode.name());
            assert!(
                bit_eq(&h, &h0),
                "{}: ゼロノルムが層 {il} の値を変えた",
                mode.name()
            );
        }
    }
    cleanup(&dir);
}

#[test]
fn steering_out_of_range_layers_are_untouched() {
    let dir = setup("range");
    let s = shape();
    steer::import_snapshot(snapshot(&s, "A", |i| (i as f32) * 0.25), None).expect("import A");
    let st = steer::set_apply(
        vec![Term {
            snapshot: "A".into(),
            coef: 1.0,
        }],
        1,
        2,
        1.0,
        Mode::Subtract,
    )
    .expect("set_apply");
    let apply = st.apply.clone().expect("apply");
    let h0 = work_row(&s);
    for il in [0usize, 2] {
        let mut h = h0.clone();
        apply.apply_one(il, &mut h);
        assert!(bit_eq(&h, &h0), "範囲外の層 {il} が変わった");
    }
    // 範囲内の層 1 は変わる (v が非ゼロ)。
    let mut h = h0.clone();
    apply.apply_one(1, &mut h);
    assert!(!bit_eq(&h, &h0), "範囲内の層 1 が変わらなかった");
    cleanup(&dir);
}

// ---------------------------------------------------------------------------
// ステアリング: 多層・重なり
// ---------------------------------------------------------------------------

#[test]
fn steering_overlapping_multilayer_rules_are_deterministic_and_finite() {
    let dir = setup("overlap");
    let s = shape();
    steer::import_snapshot(
        snapshot(&s, "A", |i| ((i * 3) % 7) as f32 * 0.2 - 0.4),
        None,
    )
    .expect("import A");
    steer::import_snapshot(
        snapshot(&s, "B", |i| ((i * 5) % 9) as f32 * -0.15 + 0.3),
        None,
    )
    .expect("import B");

    let specs = vec![
        RuleSpec {
            terms: vec![Term {
                snapshot: "A".into(),
                coef: 1.0,
            }],
            from: 0,
            to: 2,
            alpha: 0.5,
            mode: Mode::Subtract,
        },
        RuleSpec {
            terms: vec![Term {
                snapshot: "B".into(),
                coef: -0.75,
            }],
            from: 1,
            to: 3,
            alpha: 0.75,
            mode: Mode::Project,
        },
        RuleSpec {
            terms: vec![
                Term {
                    snapshot: "A".into(),
                    coef: 0.5,
                },
                Term {
                    snapshot: "B".into(),
                    coef: 0.25,
                },
            ],
            from: 0,
            to: 3,
            alpha: 1.25,
            mode: Mode::Subtract,
        },
    ];
    let st = steer::set_rules(specs).expect("set_rules");
    let apply = st.apply.clone().expect("apply");
    assert_eq!(apply.rules.len(), 3);
    assert_eq!((apply.from, apply.to), (0, 3));

    let h0 = work_row(&s);
    // 2 回独立に適用してビット一致 (決定論)。
    let mut first: Vec<Vec<f32>> = Vec::new();
    for il in 0..s.n_layer {
        let mut h = h0.clone();
        apply.apply_one(il, &mut h);
        assert!(all_finite(&h), "層 {il} で非有限");
        first.push(h);
    }
    for il in 0..s.n_layer {
        let mut h = h0.clone();
        apply.apply_one(il, &mut h);
        assert!(bit_eq(&h, &first[il]), "層 {il} の重ね掛けが再現しない");
    }

    // 独立参照: 規則を順に、公開フィールド v / vhat から素朴に適用する。
    for il in 0..s.n_layer {
        let mut want = h0.clone();
        for r in &apply.rules {
            if !r.covers(il) {
                continue;
            }
            let base = il * s.stride();
            match r.mode {
                Mode::Subtract => {
                    for d in 0..s.stride() {
                        want[d] -= r.alpha * r.v[base + d];
                    }
                }
                Mode::Project => {
                    for st_i in 0..s.n_hc {
                        let off = st_i * s.n_embd;
                        let mut dot = 0.0f32;
                        for d in 0..s.n_embd {
                            dot += want[off + d] * r.vhat[base + off + d];
                        }
                        let c = r.alpha * dot;
                        for d in 0..s.n_embd {
                            want[off + d] -= c * r.vhat[base + off + d];
                        }
                    }
                }
            }
        }
        for d in 0..s.stride() {
            let (g, w) = (first[il][d], want[d]);
            assert!(
                (g - w).abs() <= 2e-5,
                "層 {il} 要素 {d}: 重ね掛け {g} が参照 {w} と違う"
            );
        }
    }
    cleanup(&dir);
}

// ---------------------------------------------------------------------------
// 介入設定 (intervention) の境界
// ---------------------------------------------------------------------------

#[test]
fn intervene_validate_rejects_out_of_range_and_accepts_valid() {
    use denno_engine::model::intervene::{self, Block, Shape as IvShape};

    let sh = IvShape {
        n_layer: 3,
        n_expert: 8,
        n_expert_used: 2,
        n_hc: 2,
    };
    // 範囲外の層 / expert / ストリームは拒否。
    assert!(intervene::validate(&sh, vec![(3, 0)], vec![], vec![]).is_err());
    assert!(intervene::validate(&sh, vec![(0, 8)], vec![], vec![]).is_err());
    assert!(intervene::validate(&sh, vec![], vec![(3, Block::Moe)], vec![]).is_err());
    assert!(intervene::validate(&sh, vec![], vec![], vec![(0, 2)]).is_err());
    // 残り expert が top-k 未満になる指定は拒否。
    assert!(intervene::validate(
        &sh,
        vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)],
        vec![],
        vec![]
    )
    .is_err());

    // 正常な指定は重複を畳んで通る。
    let (e, b, s) = intervene::validate(
        &sh,
        vec![(1, 3), (1, 3), (0, 2)],
        vec![(2, Block::Moe), (2, Block::Moe)],
        vec![(0, 1), (0, 1)],
    )
    .expect("valid");
    assert_eq!(e, vec![(0, 2), (1, 3)]);
    assert_eq!(b, vec![(2, Block::Moe)]);
    assert_eq!(s, vec![(0, 1)]);
}
