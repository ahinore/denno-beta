//! task 2202: 活性化ステアリング / abliteration の境界監査。
//!
//! 対象は `denno_engine::model::steer` の公開 API だけ
//! (`init` / `start_record` / `acc_host` / `stop_record` / `set_apply` /
//! `set_rules` / `clear_apply` / `apply_status` / `apply_on` / `active` /
//! `import_snapshot` / `Apply::apply_one`)。CPU-only・決定的・高速。
//!
//! 固定する不変条件:
//!
//! 1. alpha 0 は無効時と 1 ビットも変わらない。subtract / project / 重ね掛けの
//!    すべてで、残差に `-0.0` が入っていても符号が反転しない (規則を掛けない)。
//!    非ゼロ alpha は実際に値を変える (テストが空でないことの確認)。
//! 2. 非有限の alpha / coef は適用を組む前に `Err`。拒否後に適用状態は残らない。
//! 3. 非有限の平均ベクトル (NaN / Inf / 有限どうしの積の桁あふれ) は残差へ
//!    伝染する前に `Err`。単一規則と重ね掛けの両方で閉じる。
//! 4. 層範囲の外 (to > n_layer、from > to) は `Err`。有効な適用でも範囲外の層と
//!    短いスライスには何もしない (`usize::MAX` でも panic しない)。
//! 5. 何も設定していない既定経路は `apply_on()` が偽で、入口で何も掛からない。

use std::path::PathBuf;
use std::sync::Mutex;

use denno_engine::model::steer::{self, Mode, RuleSpec, Shape, Snapshot, Term};

/// グローバル (env / スナップショット / 適用) を触るテストの直列化。
static LOCK: Mutex<()> = Mutex::new(());

const MODEL: &str = "audit-2202";

fn shape() -> Shape {
    Shape {
        n_layer: 3,
        n_hc: 2,
        n_embd: 4,
    }
}

fn setup(tag: &str) -> (PathBuf, Shape) {
    let dir = std::env::temp_dir().join(format!(
        "denno-steer-audit-2202-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("一時ディレクトリ");
    std::env::set_var("DENNO_STEER_DIR", &dir);
    // 環境変数で記録/適用が勝手に始まらないようにする。
    std::env::remove_var("DENNO_STEER_APPLY");
    std::env::remove_var("DENNO_STEER_RECORD");
    steer::reset_for_test();
    let s = shape();
    steer::init(s, MODEL);
    (dir, s)
}

fn term(name: &str, coef: f32) -> Term {
    Term {
        snapshot: name.to_string(),
        coef,
    }
}

/// 1 トークンぶんの行を全層に記録する。
fn record(name: &str, s: &Shape, row: &[f32]) {
    assert_eq!(row.len(), s.stride(), "行の長さ");
    steer::start_record(name).expect("記録開始");
    for il in 0..s.n_layer {
        steer::acc_host(il, row);
    }
    steer::stop_record().expect("記録停止");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 1. alpha 0 は無効時と 1 ビットも変わらない。
#[test]
fn alpha_zero_is_bit_identical_to_disabled() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("alpha0");
    // 平均が負になるように記録する (`0.0 * v[d]` が -0.0 になる条件)。
    let row: Vec<f32> = (0..s.stride()).map(|i| -0.25 - i as f32 * 0.5).collect();
    record("A", &s, &row);

    // 残差に -0.0 と +0.0 を混ぜる。alpha 0 の掛け算を素通りさせると
    // `-0.0 - (-0.0) = +0.0` で符号が変わる。
    let mut h0 = vec![0.0f32; s.stride()];
    h0[0] = -0.0f32;
    h0[1] = 0.0f32;
    for (i, x) in h0.iter_mut().enumerate().skip(2) {
        *x = i as f32 * 0.375 - 1.0;
    }

    for mode in [Mode::Subtract, Mode::Project] {
        let st = steer::set_apply(vec![term("A", 1.0)], 0, s.n_layer, 0.0, mode).expect("適用");
        let a = st.apply.as_ref().expect("適用がある");
        for il in 0..s.n_layer {
            let mut h = h0.clone();
            a.apply_one(il, &mut h);
            assert_eq!(
                bits(&h),
                bits(&h0),
                "alpha 0 ({}) 層 {il} で値が変わった",
                mode.name()
            );
        }
    }

    // 重ね掛けでも全規則 alpha 0 なら 1 ビットも変えない。
    let st = steer::set_rules(vec![
        RuleSpec {
            terms: vec![term("A", 1.0)],
            from: 0,
            to: 2,
            alpha: 0.0,
            mode: Mode::Subtract,
        },
        RuleSpec {
            terms: vec![term("A", -1.0)],
            from: 1,
            to: 3,
            alpha: 0.0,
            mode: Mode::Project,
        },
    ])
    .expect("重ね掛け");
    let a = st.apply.as_ref().expect("適用がある");
    for il in 0..s.n_layer {
        let mut h = h0.clone();
        a.apply_one(il, &mut h);
        assert_eq!(bits(&h), bits(&h0), "重ね掛け alpha 0 層 {il}");
    }

    // 非ゼロ alpha は実際に値を変える (上の一致が「何もしない実装」のせいでない)。
    let st =
        steer::set_apply(vec![term("A", 1.0)], 0, s.n_layer, 0.5, Mode::Subtract).expect("適用");
    let a = st.apply.as_ref().expect("適用がある");
    let mut h = h0.clone();
    for il in 0..s.n_layer {
        a.apply_one(il, &mut h);
    }
    assert_ne!(bits(&h), bits(&h0), "非ゼロ alpha が値を変えない");
    std::fs::remove_dir_all(&dir).ok();
}

/// 2. 非有限の alpha / coef は適用を組む前に拒否する。
#[test]
fn non_finite_scales_are_rejected() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("scales");
    record("A", &s, &vec![0.25f32; s.stride()]);
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    for a in bad {
        let r = steer::set_apply(vec![term("A", 1.0)], 0, s.n_layer, a, Mode::Subtract);
        assert!(r.is_err(), "alpha {a} の適用が通った");
        assert!(
            steer::apply_status().is_none(),
            "alpha {a} の拒否後に適用が残った"
        );
    }
    for c in bad {
        let r = steer::set_apply(vec![term("A", c)], 0, s.n_layer, 1.0, Mode::Subtract);
        assert!(r.is_err(), "coef {c} の適用が通った");
        assert!(
            steer::apply_status().is_none(),
            "coef {c} の拒否後に適用が残った"
        );
    }
    for a in bad {
        let r = steer::set_rules(vec![RuleSpec {
            terms: vec![term("A", 1.0)],
            from: 0,
            to: 1,
            alpha: a,
            mode: Mode::Subtract,
        }]);
        assert!(r.is_err(), "規則 alpha {a} が通った");
        assert!(
            steer::apply_status().is_none(),
            "規則 alpha {a} の拒否後に適用が残った"
        );
    }
    for c in bad {
        let r = steer::set_rules(vec![RuleSpec {
            terms: vec![term("A", c)],
            from: 0,
            to: 1,
            alpha: 1.0,
            mode: Mode::Subtract,
        }]);
        assert!(r.is_err(), "規則 coef {c} が通った");
        assert!(
            steer::apply_status().is_none(),
            "規則 coef {c} の拒否後に適用が残った"
        );
    }

    // 有限の組は通る (拒否が過剰でないこと)。
    steer::set_apply(vec![term("A", 1.0)], 0, s.n_layer, 1.0, Mode::Subtract).expect("有限の適用");
    assert!(steer::apply_status().is_some());
    steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

/// 3. 非有限の平均ベクトルは残差へ伝染する前に拒否する。
#[test]
fn non_finite_vectors_are_rejected_before_apply() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("vectors");

    // NaN を含む残差を記録する (モデルが NaN を出した状況)。
    let mut nan_row = vec![0.5f32; s.stride()];
    nan_row[2] = f32::NAN;
    record("nan", &s, &nan_row);
    let nan_snap = steer::snapshots()
        .iter()
        .find(|x| x.name == "nan")
        .cloned()
        .expect("nan スナップショット");
    assert!(
        nan_snap.mean.iter().any(|x| !x.is_finite()),
        "NaN が平均に残っていない (前提が崩れた)"
    );
    assert!(
        steer::set_apply(vec![term("nan", 1.0)], 0, s.n_layer, 1.0, Mode::Subtract).is_err(),
        "NaN の平均で単一規則の適用が通った"
    );
    assert!(
        steer::set_rules(vec![RuleSpec {
            terms: vec![term("nan", 1.0)],
            from: 0,
            to: 1,
            alpha: 1.0,
            mode: Mode::Subtract,
        }])
        .is_err(),
        "NaN の平均で重ね掛けが通った"
    );
    assert!(
        steer::apply_status().is_none(),
        "NaN の拒否後に適用が残った"
    );

    // Inf も同じ。
    let mut inf_row = vec![0.5f32; s.stride()];
    inf_row[0] = f32::INFINITY;
    record("inf", &s, &inf_row);
    assert!(
        steer::set_apply(vec![term("inf", 1.0)], 0, s.n_layer, 1.0, Mode::Subtract).is_err(),
        "Inf の平均で適用が通った"
    );
    assert!(steer::apply_status().is_none());

    // 平均も coef も有限でも、積が f32 の範囲を超えたら閉じる。
    let mut big_row = vec![1.0f32; s.stride()];
    big_row[0] = 1e38;
    record("big", &s, &big_row);
    assert!(
        steer::set_apply(vec![term("big", 1e38)], 0, s.n_layer, 1.0, Mode::Subtract).is_err(),
        "coef * 平均の桁あふれが通った"
    );
    assert!(steer::apply_status().is_none());

    // import 経路の非有限拒否も固定する (既存の防御)。
    let bad = Snapshot {
        name: "imported".to_string(),
        tokens: 1,
        created: 0,
        model: MODEL.to_string(),
        layers: s.n_layer,
        n_hc: s.n_hc,
        n_embd: s.n_embd,
        mean: vec![f32::NAN; s.len()],
    };
    assert!(
        steer::import_snapshot(bad, None).is_err(),
        "import が NaN を通した"
    );

    // 有限の平均なら同じ経路が通る。
    steer::set_apply(vec![term("big", 1.0)], 0, s.n_layer, 1.0, Mode::Subtract)
        .expect("有限の平均で適用");
    steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

/// 4. 層範囲の外は組む前に拒否し、有効な適用でも範囲外の層は触らない。
#[test]
fn layer_bounds_fail_closed() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("bounds");
    record("A", &s, &vec![0.5f32; s.stride()]);

    // to > n_layer
    assert!(
        steer::set_apply(vec![term("A", 1.0)], 0, s.n_layer + 1, 1.0, Mode::Subtract).is_err(),
        "to が層数を超えた適用が通った"
    );
    // from > to
    assert!(
        steer::set_apply(vec![term("A", 1.0)], 2, 1, 1.0, Mode::Subtract).is_err(),
        "from > to の適用が通った"
    );
    // 重ね掛けも同じ。
    assert!(
        steer::set_rules(vec![RuleSpec {
            terms: vec![term("A", 1.0)],
            from: 0,
            to: s.n_layer + 1,
            alpha: 1.0,
            mode: Mode::Subtract,
        }])
        .is_err(),
        "規則の to が層数を超えて通った"
    );
    assert!(
        steer::set_rules(vec![RuleSpec {
            terms: vec![term("A", 1.0)],
            from: 2,
            to: 1,
            alpha: 1.0,
            mode: Mode::Subtract,
        }])
        .is_err(),
        "規則の from > to が通った"
    );
    assert!(steer::set_rules(Vec::new()).is_err(), "空の rules が通った");
    assert!(steer::apply_status().is_none(), "拒否後に適用が残った");

    // 有効な範囲 [1, 2) の適用。
    let st = steer::set_apply(vec![term("A", 1.0)], 1, 2, 1.0, Mode::Subtract).expect("適用");
    let a = st.apply.as_ref().expect("適用がある");
    let h0: Vec<f32> = (0..s.stride()).map(|i| i as f32 * 0.25 - 0.5).collect();

    // 範囲外の層は触らない。`usize::MAX` でも乗算で panic しない (covers が先)。
    for layer in [0usize, 2, s.n_layer, s.n_layer + 10, usize::MAX] {
        let mut h = h0.clone();
        a.apply_one(layer, &mut h);
        assert_eq!(bits(&h), bits(&h0), "範囲外の層 {layer} が変わった");
    }
    // 短いスライス (stride 未満) も触らない。
    let mut short = vec![1.0f32; s.stride() - 1];
    let short0 = short.clone();
    a.apply_one(1, &mut short);
    assert_eq!(bits(&short), bits(&short0), "短いスライスが変わった");
    // 範囲内は変わる。
    let mut h = h0.clone();
    a.apply_one(1, &mut h);
    assert_ne!(bits(&h), bits(&h0), "範囲内の層 1 が変わらない");
    steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

/// 5. 既定は不活性で、入口 (`active`) から何も掛からない。
#[test]
fn disabled_by_default_applies_nothing() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s) = setup("off");
    assert!(!steer::apply_on(), "初期状態で適用が立っている");
    assert!(steer::active().is_none(), "初期状態で active() が Some");
    assert!(steer::apply_status().is_none(), "初期状態で適用状態がある");

    let h0: Vec<f32> = (0..s.stride()).map(|i| i as f32 * 0.5 - 1.0).collect();
    let mut h = h0.clone();
    for il in 0..s.n_layer {
        // ホットパスと同じ形 (active() の分岐 1 個)。
        if let Some(st) = steer::active() {
            if let Some(a) = st.apply.as_ref() {
                a.apply_one(il, &mut h);
            }
        }
    }
    assert_eq!(bits(&h), bits(&h0), "無効時に残差が変わった");
    std::fs::remove_dir_all(&dir).ok();
}
