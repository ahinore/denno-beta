//! task 4829: denno-engine steer / abliteration / intervene の敵対入力と
//! 並行性の CPU 監査。
//!
//! 対象は `denno_engine::model::{steer, intervene}` の公開 API。CPU-only・決定的。
//! 固定する不変条件:
//!
//! 1. 層範囲の端: `from > to` / `to > n_layer` / `usize::MAX` / 空の規則列は
//!    適用を組む前に `Err`。`from == to` は既存契約どおり「有効な no-op」で
//!    どの層にも掛からない。重なる複数規則は各層で該当規則だけが掛かり、
//!    和集合が `covers` に出る。
//! 2. 数値の敵対入力: `NaN` / `±Inf` / `f32::MAX` の alpha と coef は拒否。
//!    全ゼロ方向の `project` はゼロ除算せず (vhat が全ゼロ) 残差を 1 ビットも
//!    変えない。長さの違うベクトルは import の入口で拒否。**複数項の合成が
//!    f32 で桁あふれする**指定は、`Inf`/`NaN` を残差へ伝染させる前に拒否する
//!    (task 4829 で見つけて直した実バグ)。
//! 3. 介入マスクの端: 範囲外の expert / 未知の block 名 / 範囲外の stream は
//!    `Err`。top-k を割る全 expert 無効化は fail-closed。`n_expert_used == 0` の
//!    モデルでは全 expert 無効化を許すが panic も NaN もしない。`clear` は
//!    空へ戻して epoch を進める。
//! 4. 並行性: 複数スレッドから record / stop / analyze / apply / clear を
//!    同時に叩いても deadlock も panic もしない。

use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;

use denno_engine::model::intervene::{self, Block, Shape as IvShape, View as IvView};
use denno_engine::model::steer::{self, Mode, RuleSpec, Shape, Snapshot, Term};

/// グローバル (env / スナップショット / 適用 / 介入設定) を触るテストの直列化。
static LOCK: Mutex<()> = Mutex::new(());

const MODEL: &str = "audit-4829";

const N_LAYER: usize = 4;
const N_EXPERT: usize = 8;
const N_USED: usize = 2;
const N_HC: usize = 2;
const N_EMBD: usize = 4;
const STRIDE: usize = N_HC * N_EMBD;

fn shape() -> Shape {
    Shape {
        n_layer: N_LAYER,
        n_hc: N_HC,
        n_embd: N_EMBD,
    }
}

fn iv_shape() -> IvShape {
    IvShape {
        n_layer: N_LAYER,
        n_expert: N_EXPERT,
        n_expert_used: N_USED,
        n_hc: N_HC,
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("denno-audit-4829-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("一時ディレクトリ");
    dir
}

fn setup(tag: &str) -> (PathBuf, Shape, IvShape) {
    let dir = tmpdir(tag);
    std::env::set_var("DENNO_STEER_DIR", &dir);
    std::env::remove_var("DENNO_STEER_APPLY");
    std::env::remove_var("DENNO_STEER_RECORD");
    std::env::remove_var("DENNO_STEER_ORTHO");
    std::env::remove_var("DENNO_INTERVENE");
    steer::reset_for_test();
    let s = shape();
    steer::init(s, MODEL);
    let ivs = iv_shape();
    intervene::reset_for_test(&ivs);
    (dir, s, ivs)
}

fn term(name: &str, coef: f32) -> Term {
    Term {
        snapshot: name.to_string(),
        coef,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn record(name: &str, s: &Shape, row: &[f32]) {
    assert_eq!(row.len(), s.stride(), "行の長さ");
    steer::start_record(name).expect("記録開始");
    for il in 0..s.n_layer {
        steer::acc_host(il, row);
    }
    steer::stop_record().expect("記録停止");
}

fn nonzero_row(s: &Shape, seed: f32) -> Vec<f32> {
    (0..s.stride()).map(|i| seed + 0.125 * i as f32).collect()
}

fn residual0() -> Vec<f32> {
    let mut h: Vec<f32> = (0..N_LAYER * STRIDE)
        .map(|i| 0.25 + 0.5 * i as f32)
        .collect();
    h[0] = -0.0;
    h[1] = 0.0;
    h
}

// ---------------------------------------------------------------------------
// 1. 層範囲の端
// ---------------------------------------------------------------------------

#[test]
fn layer_range_edges() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("range");
    record("A", &s, &nonzero_row(&s, 0.5));
    record("B", &s, &nonzero_row(&s, -0.25));

    // from > to / to > n_layer / usize::MAX / 空の規則列は拒否。
    for (from, to) in [
        (2, 1),
        (0, N_LAYER + 1),
        (N_LAYER, N_LAYER + 1),
        (usize::MAX, usize::MAX),
        (0, usize::MAX),
    ] {
        assert!(
            steer::set_apply(vec![term("A", 1.0)], from, to, 1.0, Mode::Subtract).is_err(),
            "set_apply {from}-{to} が通った"
        );
        assert!(
            steer::set_rules(vec![RuleSpec {
                terms: vec![term("A", 1.0)],
                from,
                to,
                alpha: 1.0,
                mode: Mode::Project,
            }])
            .is_err(),
            "set_rules {from}-{to} が通った"
        );
        assert!(steer::apply_status().is_none(), "拒否後に適用が残った");
    }
    assert!(steer::set_rules(Vec::new()).is_err(), "空の規則列が通った");
    assert!(steer::apply_status().is_none());

    // from == to は有効な no-op。どの層にも掛からない。
    let st = steer::set_apply(vec![term("A", 1.0)], 2, 2, 1.0, Mode::Project)
        .expect("空の層範囲は no-op として通る");
    let a = st.apply.as_ref().expect("適用がある");
    for il in 0..N_LAYER {
        assert!(!a.covers(il), "空の層範囲が層 {il} に掛かる");
    }
    let h0 = residual0();
    for il in 0..N_LAYER {
        let mut h = h0.clone();
        a.apply_one(il, &mut h);
        assert_eq!(bits(&h), bits(&h0), "空の層範囲が層 {il} を変えた");
    }
    let _ = steer::clear_apply();

    // 重なる複数規則: 各層で該当規則だけが掛かり、和集合が covers に出る。
    let st = steer::set_rules(vec![
        RuleSpec {
            terms: vec![term("A", 1.0)],
            from: 0,
            to: 3,
            alpha: 0.5,
            mode: Mode::Subtract,
        },
        RuleSpec {
            terms: vec![term("B", 1.0)],
            from: 2,
            to: 4,
            alpha: 0.25,
            mode: Mode::Project,
        },
    ])
    .expect("重なる規則が通った");
    let a = st.apply.as_ref().expect("適用がある");
    assert_eq!(a.rules.len(), 2, "規則数");
    for (il, want) in [(0, true), (1, true), (2, true), (3, true), (4, false)] {
        assert_eq!(a.covers(il), want, "covers({il})");
    }
    // 層 0 は規則 0 だけ、層 3 は規則 1 だけ。単独適用と一致する。
    for (il, ri) in [(0usize, 0usize), (3usize, 1usize)] {
        let mut got = h0.clone();
        a.apply_one(il, &mut got);
        let mut want = h0.clone();
        a.rules[ri].apply_one(il, &mut want, STRIDE, N_EMBD, N_HC);
        assert_eq!(bits(&got), bits(&want), "層 {il} の合成が規則 {ri} と違う");
        assert_ne!(bits(&want), bits(&h0), "層 {il} が実際には変わっていない");
    }
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 2. 数値の敵対入力
// ---------------------------------------------------------------------------

#[test]
fn numeric_adversarial_inputs() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("numeric");
    record("A", &s, &nonzero_row(&s, 0.5));

    // alpha の非有限 / 上限超えは拒否。上限内の負の巨大 alpha は通る。
    for a in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        steer::MAX_SCALE * 2.0,
    ] {
        assert!(
            steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, a, Mode::Subtract).is_err(),
            "alpha {a} の適用が通った"
        );
        assert!(
            steer::apply_status().is_none(),
            "alpha {a} の拒否後に適用が残った"
        );
    }
    steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, -1e30, Mode::Subtract)
        .expect("上限内の負の alpha は通る");
    let _ = steer::clear_apply();

    // 全ゼロ方向の project: ゼロ除算せず vhat は全ゼロ、残差は 1 ビットも変わらない。
    record("zero", &s, &vec![0.0f32; STRIDE]);
    let st = steer::set_apply(vec![term("zero", 1.0)], 0, N_LAYER, 1.0, Mode::Project)
        .expect("全ゼロ方向の project が通った");
    let a = st.apply.as_ref().expect("適用がある");
    assert!(
        a.vhat.iter().all(|&x| x == 0.0),
        "全ゼロ方向で vhat が非ゼロ (ゼロ除算の疑い)"
    );
    let h0 = residual0();
    for il in 0..N_LAYER {
        let mut h = h0.clone();
        a.apply_one(il, &mut h);
        assert_eq!(
            bits(&h),
            bits(&h0),
            "全ゼロ方向の project が層 {il} を変えた"
        );
        assert!(
            h.iter().all(|x| x.is_finite()),
            "全ゼロ方向で NaN/Inf が出た"
        );
    }
    let _ = steer::clear_apply();

    // 長さの違うベクトルは import の入口で拒否。
    let mk = |len: usize| Snapshot {
        name: "bad_len".to_string(),
        tokens: 1,
        created: 1,
        model: MODEL.to_string(),
        layers: N_LAYER,
        n_hc: N_HC,
        n_embd: N_EMBD,
        mean: vec![0.5; len],
    };
    assert!(
        steer::import_snapshot(mk(s.len() - 1), None).is_err(),
        "短い本体が通った"
    );
    assert!(
        steer::import_snapshot(mk(s.len() + 1), None).is_err(),
        "長い本体が通った"
    );

    // 桁あふれ: 各項の積は有限でも、合成の和が f32 を超える指定は拒否する。
    // (ここを素通しすると v が Inf になり、正規化で Inf*0 = NaN が残差へ伝染する)
    let big = vec![3e38f32; STRIDE];
    record("big1", &s, &big);
    record("big2", &s, &big);
    let e = steer::set_apply(
        vec![term("big1", 1.0), term("big2", 1.0)],
        0,
        N_LAYER,
        1.0,
        Mode::Project,
    )
    .expect_err("合成が桁あふれする適用が通った (NaN 伝染)");
    assert!(!e.is_empty());
    assert!(
        steer::apply_status().is_none(),
        "桁あふれの拒否後に適用が残った"
    );
    assert!(
        steer::set_rules(vec![RuleSpec {
            terms: vec![term("big1", 1.0), term("big2", 1.0)],
            from: 0,
            to: N_LAYER,
            alpha: 1.0,
            mode: Mode::Project,
        }])
        .is_err(),
        "桁あふれする規則が通った (NaN 伝染)"
    );
    assert!(steer::apply_status().is_none());
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 3. 介入マスクの端
// ---------------------------------------------------------------------------

#[test]
fn intervention_mask_edges() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, _s, ivs) = setup("mask");

    // 範囲外の expert / stream、未知の block 名は拒否。
    assert!(intervene::validate(&ivs, vec![(0, N_EXPERT)], vec![], vec![]).is_err());
    assert!(intervene::validate(&ivs, vec![(N_LAYER, 0)], vec![], vec![]).is_err());
    assert!(intervene::validate(&ivs, vec![], vec![], vec![(0, N_HC)]).is_err());
    assert!(intervene::validate(&ivs, vec![], vec![], vec![(N_LAYER, 0)]).is_err());
    assert!(
        intervene::parse_spec("b0-head", &ivs).is_err(),
        "未知の block 名が通った"
    );

    // top-k を割る全 expert 無効化は fail-closed。
    let all: Vec<(usize, usize)> = (0..N_EXPERT).map(|e| (0, e)).collect();
    let e = intervene::validate(&ivs, all.clone(), vec![], vec![])
        .expect_err("全 expert 無効化が通った");
    assert!(e.contains("n_expert_used"), "メッセージ: {e}");
    assert!(intervene::config_for_test(&ivs, all, vec![], vec![]).is_err());

    // n_expert_used == 0 のモデルは全 expert 無効化を許すが panic も NaN もしない。
    let zero_k = IvShape {
        n_layer: N_LAYER,
        n_expert: N_EXPERT,
        n_expert_used: 0,
        n_hc: N_HC,
    };
    let all0: Vec<(usize, usize)> = (0..N_EXPERT).map(|e| (0, e)).collect();
    let cfg = intervene::config_for_test(&zero_k, all0, vec![], vec![])
        .expect("n_expert_used=0 の全 expert 無効化が通った");
    let mask = cfg.expert_mask(0).expect("全 expert の mask が None");
    // N_EXPERT=8 は 1 ワードに収まるので、下位 8 ビットが全部立つ。
    assert_eq!(
        mask[0],
        (1u64 << N_EXPERT) - 1,
        "全 expert の mask が立っていない"
    );
    assert!(
        cfg.expert_mask(N_LAYER).is_none(),
        "範囲外の層で mask が出た"
    );
    let _ = IvView::of(&cfg);

    // clear は空へ戻して epoch を進める。
    intervene::set_config(&ivs, vec![(0, 1)], vec![(1, Block::Moe)], vec![(2, 0)]).expect("設定");
    let before = intervene::snapshot();
    assert!(!before.is_empty());
    let after = intervene::clear(&ivs);
    assert!(after.is_empty(), "clear 後も空でない");
    assert!(after.epoch() > before.epoch(), "clear で epoch が進まない");
    assert!(!IvView::of(&after).is_active(), "clear 後も View が活性");
    assert_eq!(
        IvView::of(&after).stream_keep(0, N_HC),
        0b11,
        "clear 後にストリームが残った"
    );
    assert!(intervene::snapshot().is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 4. 並行性
// ---------------------------------------------------------------------------

#[test]
fn concurrent_record_stop_analyze_apply_clear() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, ivs) = setup("concurrent");
    record("A", &s, &nonzero_row(&s, 0.5));
    record("B", &s, &nonzero_row(&s, -0.25));

    let iters = 200usize;
    let mut handles = Vec::new();

    // record / stop を交互に叩く。
    {
        let s = s;
        handles.push(thread::spawn(move || {
            let row = nonzero_row(&s, 0.125);
            for i in 0..iters {
                let name = format!("c{i}");
                if steer::start_record(&name).is_ok() {
                    for il in 0..s.n_layer {
                        steer::acc_host(il, &row);
                    }
                    let _ = steer::stop_record();
                }
            }
        }));
    }
    // apply / clear。
    handles.push(thread::spawn(move || {
        for i in 0..iters {
            let mode = if i % 2 == 0 {
                Mode::Subtract
            } else {
                Mode::Project
            };
            let _ = steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, 0.5, mode);
            if i % 3 == 0 {
                let _ = steer::clear_apply();
            }
        }
    }));
    // analyze / snapshots。
    handles.push(thread::spawn(move || {
        for _ in 0..iters {
            let _ = steer::analyze("A", "B");
            let _ = steer::snapshots();
        }
    }));
    // intervene の set / clear。
    {
        let ivs = ivs;
        handles.push(thread::spawn(move || {
            for i in 0..iters {
                let _ =
                    intervene::set_config(&ivs, vec![(i % N_LAYER, i % N_EXPERT)], vec![], vec![]);
                if i % 5 == 0 {
                    let _ = intervene::clear(&ivs);
                }
            }
        }));
    }
    // ホットパス相当の読み (snapshot / active / apply_one)。
    {
        let s = s;
        handles.push(thread::spawn(move || {
            let h0 = residual0();
            for _ in 0..iters {
                let _ = steer::apply_status();
                let _ = steer::active();
                if let Some(st) = steer::active() {
                    if let Some(a) = st.apply.as_ref() {
                        let mut h = h0.clone();
                        for il in 0..s.n_layer {
                            if a.covers(il) {
                                a.apply_one(il, &mut h);
                            }
                        }
                    }
                }
            }
        }));
    }

    for (i, h) in handles.into_iter().enumerate() {
        h.join()
            .unwrap_or_else(|_| panic!("スレッド {i} が panic した"));
    }

    // 終了状態は整合している (壊れた適用が残っていない)。
    let _ = steer::clear_apply();
    assert!(steer::apply_status().is_none(), "並行実行後に適用が残った");
    let _ = intervene::clear(&ivs);
    assert!(
        intervene::snapshot().is_empty(),
        "並行実行後に介入設定が残った"
    );
    std::fs::remove_dir_all(&dir).ok();
}
