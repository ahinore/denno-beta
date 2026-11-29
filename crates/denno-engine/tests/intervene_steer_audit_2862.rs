//! task 2862: 介入 (`intervene`) とステアリング (`steer`) の境界監査。
//!
//! 対象は `denno_engine::model::{intervene, steer}` の公開 API だけ。
//! CPU-only・決定的・高速。固定する不変条件:
//!
//! 1. スナップショット分離: グローバル設定を書き換えても、forward step の先頭で
//!    取った `Arc` の中身は 1 ビットも変わらない。リクエストのピン中は、別スレッド
//!    からの設定変更 (`set_config` / `clear` / `set_apply` / `clear_apply`) が
//!    `snapshot()` と `active()` の見え方に影響しない。
//! 2. 境界: 範囲外の層 / expert / stream、形の違うベクトル、NaN / 有限でも
//!    巨大な倍率は、適用を組む前に `Err`。拒否後に古い適用や設定が残らない
//!    (fail-closed)。空のステアリング ベクトル (terms 空 / 長さ 0 / 形違い) も
//!    入口で拒否し、合成結果が全ゼロになる指定 (coef 0 / 全ゼロ平均 / 空の層範囲)
//!    は既存契約どおり「有効な no-op」で 1 ビットも変えない。
//! 3. off 状態: 介入なしの `View` とステアリング無効の入口は残差を 1 ビットも
//!    変えず、記録も 0 件。分岐が本当に発火する側 (有効化) も同じテストで確かめる。
//!
//! 監査で見つけて直した実バグ: `steer::active()` がピンより先にグローバルの
//! `APPLY_ON` を見ていたため、生成中に `clear_apply()` が来ると、そのリクエストの
//! ステアリングが step の途中で黙って消えていた (task 2862 の分離違反)。

use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;

use denno_engine::model::intervene::{self, Block, Shape as IvShape, View as IvView};
use denno_engine::model::steer::{self, Mode, RuleSpec, Shape, Snapshot, Term};

/// グローバル (env / スナップショット / 適用 / 介入設定) を触るテストの直列化。
static LOCK: Mutex<()> = Mutex::new(());

const MODEL: &str = "audit-2862";

const N_LAYER: usize = 4;
const N_EXPERT: usize = 8;
const N_USED: usize = 2;
const N_HC: usize = 2;
const N_EMBD: usize = 4;
const STRIDE: usize = N_HC * N_EMBD;

fn iv_shape() -> IvShape {
    IvShape {
        n_layer: N_LAYER,
        n_expert: N_EXPERT,
        n_expert_used: N_USED,
        n_hc: N_HC,
    }
}

fn shape() -> Shape {
    Shape {
        n_layer: N_LAYER,
        n_hc: N_HC,
        n_embd: N_EMBD,
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "denno-audit-2862-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("一時ディレクトリ");
    dir
}

/// グローバルを初期化する。介入は空、ステアリングは適用なし・記録なし。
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

/// 1 トークンぶんの残差を全層に記録する。
fn record(name: &str, s: &Shape, row: &[f32]) {
    assert_eq!(row.len(), s.stride(), "行の長さ");
    steer::start_record(name).expect("記録開始");
    for il in 0..s.n_layer {
        steer::acc_host(il, row);
    }
    steer::stop_record().expect("記録停止");
}

fn nonzero_row(s: &Shape, seed: f32) -> Vec<f32> {
    (0..s.stride())
        .map(|i| seed + 0.125 * i as f32)
        .collect()
}

/// 介入のホットパス 1 step 相当 (残差のストリーム落としと expert mask の分岐)。
/// 実際の層ループではないが、`View` のメソッドを全部通す。
fn iv_step(cfg: &intervene::Config, h0: &[f32]) -> Vec<f32> {
    let v = IvView::of(cfg);
    let mut h = h0.to_vec();
    for il in 0..N_LAYER {
        if v.block_off(il, Block::Moe) {
            // MoE を切ると routed expert の寄与が 0 になる、の代用。
            h[il * STRIDE] -= 0.5;
        }
        let keep = v.stream_keep(il, N_HC);
        for st in 0..N_HC {
            if keep & (1u32 << st) == 0 {
                for d in 0..N_EMBD {
                    h[il * STRIDE + st * N_EMBD + d] = 0.0;
                }
            }
        }
        if let Some(mask) = v.expert_mask(il) {
            if mask[0] != 0 {
                // expert が 1 本でも切られていればルータの結果が変わる、の代用。
                h[il * STRIDE] += 1000.0;
            }
        }
    }
    h
}

/// ステアリングのホットパス 1 step 相当 (`active()` の入口 + 層ごとの `covers`)。
fn steer_step(h0: &[f32]) -> Vec<f32> {
    let mut h = h0.to_vec();
    if let Some(st) = steer::active() {
        if let Some(a) = st.apply.as_ref() {
            for il in 0..N_LAYER {
                if a.covers(il) {
                    a.apply_one(il, &mut h);
                }
            }
        }
    }
    h
}

fn residual0() -> Vec<f32> {
    // -0.0 を混ぜる (無効時の経路が符号を変えないことの確認)。
    let mut h: Vec<f32> = (0..N_LAYER * STRIDE)
        .map(|i| 0.25 + 0.5 * i as f32)
        .collect();
    h[0] = -0.0;
    h[1] = 0.0;
    h
}

// ---------------------------------------------------------------------------
// 1. スナップショット分離
// ---------------------------------------------------------------------------

/// 介入: グローバルを書き換えても、先に取った `Arc<Config>` の中身は変わらない。
/// ピン中は別スレッドの set/clear が `snapshot()` にも `current_epoch()` にも
/// 漏れない。
#[test]
fn intervene_snapshot_isolation_under_concurrent_updates() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, _s, ivs) = setup("iv-iso");

    intervene::set_config(
        &ivs,
        vec![(0, 1)],
        vec![(2, Block::Moe)],
        vec![(1, 0)],
    )
    .expect("初期設定");
    let pin = intervene::pin_request();
    let e = intervene::current_epoch();
    let first = intervene::snapshot();
    assert_eq!(first.epoch(), e, "ピンした epoch と snapshot が違う");
    let first_experts = first.experts_off().to_vec();
    let first_blocks = first.blocks_off().to_vec();
    let first_streams = first.streams_off().to_vec();

    let worker = thread::spawn(|| {
        for i in 0..400usize {
            let l = i % N_LAYER;
            let ex = (i * 3) % N_EXPERT;
            let _ = intervene::set_config(&iv_shape(), vec![(l, ex)], vec![], vec![]);
            if i % 5 == 0 {
                let _ = intervene::clear(&iv_shape());
            }
        }
    });

    for i in 0..400usize {
        let s = intervene::snapshot();
        assert_eq!(s.epoch(), e, "ピン中に snapshot の epoch が動いた (step {i})");
        assert_eq!(s.experts_off(), first_experts.as_slice(), "ピン中の experts が動いた");
        assert_eq!(s.blocks_off(), first_blocks.as_slice(), "ピン中の blocks が動いた");
        assert_eq!(s.streams_off(), first_streams.as_slice(), "ピン中の streams が動いた");
        assert_eq!(intervene::current_epoch(), e, "ピン中に current_epoch が動いた");
        assert!(s.block_off(2, Block::Moe), "ピン中の block が消えた");
        assert_eq!(
            s.expert_mask(0).map(|m| m[0]),
            Some(1u64 << 1),
            "ピン中の expert mask が動いた"
        );
    }
    worker.join().expect("worker");

    // 先に取った Arc 自体が書き換わっていない (Arc<Config> は不変)。
    assert_eq!(first.epoch(), e);
    assert_eq!(first.experts_off(), first_experts.as_slice());
    assert_eq!(first.blocks_off(), first_blocks.as_slice());

    drop(pin);
    let latest = intervene::snapshot();
    assert!(latest.epoch() > e, "ピン解除後に最新の設定が見えない");
    // ピンなしでは、取った Arc の後に設定を変えても中身は不変。
    let before = intervene::snapshot();
    let before_epoch = before.epoch();
    let before_experts = before.experts_off().to_vec();
    intervene::set_config(&ivs, vec![(3, 7)], vec![], vec![]).expect("更新");
    assert_eq!(before.epoch(), before_epoch, "保持中の Arc の epoch が動いた");
    assert_eq!(before.experts_off(), before_experts.as_slice());
    let _ = intervene::clear(&ivs);
    std::fs::remove_dir_all(&dir).ok();
}

/// ステアリング: ピン中は `set_apply` / `clear_apply` が `snapshot()` と
/// `active()` に漏れない。`intervene::pin_request()` は両方を固定する。
///
/// ここが本タスクで直したバグの回帰テスト: `active()` がグローバルの
/// `APPLY_ON` を先に見ていたので、ピン中に `clear_apply()` が走ると
/// `active()` が None になり、固定した適用が step の途中で消えていた。
#[test]
fn steer_snapshot_isolation_under_concurrent_updates() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("steer-iso");
    record("A", &s, &nonzero_row(&s, 0.5));
    steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, 0.5, Mode::Subtract).expect("適用");

    let pin = intervene::pin_request();
    let e = intervene::current_epoch();
    let first = steer::snapshot();
    let v0 = first
        .apply
        .as_ref()
        .expect("ピン時に適用がある")
        .v
        .clone();
    assert_eq!(intervene::current_epoch(), e, "ピンした epoch とずれた");

    let worker = thread::spawn(|| {
        for i in 0..400usize {
            let a = 0.25 + (i % 7) as f32 * 0.125;
            let mode = if i % 2 == 0 {
                Mode::Subtract
            } else {
                Mode::Project
            };
            let _ = steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, a, mode);
            if i % 3 == 0 {
                steer::clear_apply();
            }
        }
    });

    for i in 0..400usize {
        let st = steer::snapshot();
        assert_eq!(st.epoch, e, "ピン中に steer epoch が動いた (step {i})");
        let a = st.apply.as_ref().expect("ピン中の適用が消えた");
        assert_eq!(a.alpha, 0.5, "ピン中の alpha が動いた");
        assert_eq!(a.mode, Mode::Subtract, "ピン中の mode が動いた");
        assert_eq!(bits(&a.v), bits(&v0), "ピン中の v が動いた");
        // ホットパスの入口もピンを見る (clear_apply が来ても消えない)。
        let act = steer::active().expect("ピン中に active() が None");
        assert_eq!(act.epoch, e);
        assert_eq!(intervene::current_epoch(), e);
    }
    worker.join().expect("worker");
    drop(pin);

    let latest = steer::snapshot();
    assert!(latest.epoch > e, "ピン解除後に最新が見えない");
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

/// ピン時に適用が無ければ、後から設定されてもピン中の `active()` は None。
#[test]
fn steer_pin_freezes_the_absence_of_apply() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("steer-iso-off");
    record("A", &s, &nonzero_row(&s, 0.25));
    assert!(!steer::apply_on());

    let pin = intervene::pin_request();
    let e = intervene::current_epoch();
    // ステアリング側の epoch は steer の設定が進める独自の値で、介入セルの
    // epoch とずれ得る (既知の脆さ。serve_flash_synth のコメント参照)。
    // ここで見るのは「ピン中に動かないこと」だけ。
    let steer_epoch = steer::snapshot().epoch;
    steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, 1.0, Mode::Subtract).expect("適用");
    assert!(steer::apply_on(), "グローバルには適用が入った");
    assert!(steer::active().is_none(), "ピン中に後からの適用が見えた");
    assert_eq!(steer::snapshot().epoch, steer_epoch, "ピン中に steer epoch が動いた");
    assert_eq!(intervene::current_epoch(), e, "ピン中に介入 epoch が動いた");
    drop(pin);
    assert!(steer::active().is_some(), "ピン解除後に適用が見えない");
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 2. 境界 (層 / 次元 / 空ベクトル / 倍率)
// ---------------------------------------------------------------------------

/// 介入: 範囲外の層・expert・stream は設定時に `Err`。拒否は fail-closed で、
/// 既存の設定を壊さない。`View` の範囲外の層は panic しない。
#[test]
fn intervene_rejects_out_of_bounds_layers() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, _s, ivs) = setup("iv-bounds");

    let bad: Vec<(&str, Vec<(usize, usize)>, Vec<(usize, Block)>, Vec<(usize, usize)>)> = vec![
        ("expert の層", vec![(N_LAYER, 0)], vec![], vec![]),
        ("expert 番号", vec![(0, N_EXPERT)], vec![], vec![]),
        ("block の層", vec![], vec![(N_LAYER, Block::Moe)], vec![]),
        ("stream の層", vec![], vec![], vec![(N_LAYER, 0)]),
        ("stream 番号", vec![], vec![], vec![(0, N_HC)]),
        (
            "残り expert < top-k",
            (0..N_EXPERT - N_USED + 1).map(|e| (0, e)).collect(),
            vec![],
            vec![],
        ),
    ];
    for (what, ex, bl, st) in bad {
        let e = intervene::validate(&ivs, ex.clone(), bl.clone(), st.clone())
            .expect_err(&format!("{what}: validate が通った"));
        assert!(!e.is_empty());
        assert!(
            intervene::config_for_test(&ivs, ex, bl, st).is_err(),
            "{what}: config_for_test が通った"
        );
    }

    // spec 経由も同じ (範囲外・桁あふれ)。
    for spec in [
        "e4-0",
        "e0-8",
        "b4-moe",
        "s4-0",
        "s0-4",
        "e99999999999999999999-0",
        "e0-18446744073709551616",
    ] {
        assert!(
            intervene::parse_spec(spec, &ivs).is_err(),
            "spec {spec:?} が通った"
        );
    }
    // 妥当な spec は通る (拒否が過剰でないこと)。
    intervene::parse_spec("e0-1.b2-moe.s1-0", &ivs).expect("妥当な spec");

    // 拒否が既存の設定を壊さない。
    intervene::set_config(&ivs, vec![(0, 2)], vec![(1, Block::Ple)], vec![]).expect("設定");
    let before = intervene::snapshot();
    let before_epoch = before.epoch();
    assert!(intervene::set_config(&ivs, vec![(N_LAYER, 0)], vec![], vec![]).is_err());
    let after = intervene::snapshot();
    assert_eq!(after.epoch(), before_epoch, "拒否で epoch が進んだ");
    assert_eq!(after.experts_off(), before.experts_off());
    assert!(after.block_off(1, Block::Ple), "拒否で設定が消えた");

    // View の範囲外の層は panic せず「従来動作」を返す。
    let v = IvView::of(&after);
    assert!(!v.block_off(usize::MAX, Block::Moe));
    assert!(v.expert_mask(usize::MAX).is_none());
    assert_eq!(v.stream_keep(usize::MAX, N_HC), 0b11);
    assert_eq!(v.stream_keep(0, 0), 0);
    assert_eq!(v.stream_keep(0, 32), u32::MAX);
    let _ = intervene::clear(&ivs);
    std::fs::remove_dir_all(&dir).ok();
}

/// ステアリング: 範囲外の層 (usize::MAX を含む) は組む前に `Err`。
/// 有効な適用でも範囲外の層と短いスライスは 1 ビットも触らない。
#[test]
fn steer_rejects_out_of_bounds_layers() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("steer-bounds");
    record("A", &s, &nonzero_row(&s, 0.75));

    for (from, to) in [
        (0, N_LAYER + 1),
        (N_LAYER, N_LAYER + 1),
        (2, 1),
        (usize::MAX, usize::MAX),
        (0, usize::MAX),
    ] {
        assert!(
            steer::set_apply(vec![term("A", 1.0)], from, to, 1.0, Mode::Subtract).is_err(),
            "set_apply {from}-{to} が通った"
        );
        assert!(steer::apply_status().is_none(), "拒否後に適用が残った");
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
        assert!(steer::apply_status().is_none(), "拒否後に適用が残った (rules)");
    }

    let st = steer::set_apply(vec![term("A", 1.0)], 1, 2, 1.0, Mode::Subtract).expect("適用");
    let a = st.apply.as_ref().expect("適用がある");
    let h0 = residual0();
    for layer in [0usize, 2, N_LAYER, N_LAYER + 10, usize::MAX] {
        let mut h = h0.clone();
        a.apply_one(layer, &mut h);
        assert_eq!(bits(&h), bits(&h0), "範囲外の層 {layer} が変わった");
    }
    let mut short = vec![1.0f32; STRIDE - 1];
    let short0 = short.clone();
    a.apply_one(1, &mut short);
    assert_eq!(bits(&short), bits(&short0), "短いスライスが変わった");
    let mut h = h0.clone();
    a.apply_one(1, &mut h);
    assert_ne!(bits(&h), bits(&h0), "範囲内の層が変わらない (比較が空回り)");
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

/// 次元の食い違い: 形の違うスナップショットは import の入口で `Err`。
#[test]
fn mismatched_vector_dimensions_are_rejected() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("dims");

    let mk = |name: &str, layers: usize, hc: usize, embd: usize, len: usize| Snapshot {
        name: name.to_string(),
        tokens: 1,
        created: 1,
        model: MODEL.to_string(),
        layers,
        n_hc: hc,
        n_embd: embd,
        mean: vec![0.5; len],
    };

    // 各次元が 1 つずつ違う。
    for (name, snap) in [
        ("bad_layers", mk("bad_layers", N_LAYER + 1, N_HC, N_EMBD, s.len())),
        ("bad_hc", mk("bad_hc", N_LAYER, N_HC + 1, N_EMBD, s.len())),
        ("bad_embd", mk("bad_embd", N_LAYER, N_HC, N_EMBD + 1, s.len())),
        ("short_body", mk("short_body", N_LAYER, N_HC, N_EMBD, s.len() - 1)),
        ("long_body", mk("long_body", N_LAYER, N_HC, N_EMBD, s.len() + 1)),
        ("empty_body", mk("empty_body", N_LAYER, N_HC, N_EMBD, 0)),
    ] {
        let e = steer::import_snapshot(snap, None)
            .expect_err(&format!("{name}: 形の違うスナップショットが通った"));
        assert!(!e.is_empty());
    }
    assert!(steer::snapshots().is_empty(), "拒否したスナップショットが残った");

    // JSON 経由の mean 長も同じ。
    let mut obj = serde_json::json!({
        "layers": N_LAYER,
        "n_hc": N_HC,
        "n_embd": N_EMBD,
        "mean": vec![0.25f32; s.len() - 1],
    });
    assert!(steer::import_json(&obj).is_err(), "短い mean の JSON が通った");
    obj["mean"] = serde_json::json!(vec![0.25f32; s.len()]);
    obj["name"] = serde_json::json!("json_ok");
    steer::import_json(&obj).expect("正しい長さの JSON");
    assert_eq!(steer::snapshots().len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

/// 空のステアリング ベクトル: 入口で拒否されるのは `terms` が空のとき。
/// 合成結果が全ゼロになる指定 (coef 0 / 全ゼロ平均 / 空の層範囲) は既存契約
/// どおり「有効な no-op」で、残差を 1 ビットも変えない (alpha 0 と同じ)。
/// 長さ 0 / 形違いのベクトルは import の入口で拒否する (次元のテストで固定)。
#[test]
fn empty_steering_vectors_are_safe_noops() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("empty");

    // terms 空は適用を組む前に拒否。
    let e = steer::set_apply(Vec::new(), 0, N_LAYER, 1.0, Mode::Subtract)
        .expect_err("terms 空の適用が通った");
    assert!(e.contains("空"), "メッセージ: {e}");
    assert!(steer::set_rules(Vec::new()).is_err());
    assert!(steer::apply_status().is_none());

    let h0 = residual0();
    let unchanged = |a: &steer::Apply, what: &str| {
        for il in 0..N_LAYER {
            let mut h = h0.clone();
            a.apply_one(il, &mut h);
            assert_eq!(bits(&h), bits(&h0), "{what} の層 {il} が変わった");
        }
    };

    // 全ゼロの平均 (記録は成功する) は no-op。
    record("zero", &s, &vec![0.0f32; STRIDE]);
    let st = steer::set_apply(vec![term("zero", 1.0)], 0, N_LAYER, 1.0, Mode::Subtract)
        .expect("全ゼロ ベクトルは no-op として通る");
    let a = st.apply.as_ref().expect("適用がある");
    assert!(a.v.iter().all(|&x| x == 0.0), "v が全ゼロでない");
    unchanged(a, "全ゼロ ベクトル");
    let _ = steer::clear_apply();

    // coef 0 も no-op (v は全ゼロ)。
    record("A", &s, &nonzero_row(&s, 0.5));
    let st = steer::set_apply(vec![term("A", 0.0)], 0, N_LAYER, 1.0, Mode::Project)
        .expect("coef 0 は通る");
    let a = st.apply.as_ref().expect("適用がある");
    assert!(a.v.iter().all(|&x| x == 0.0), "coef 0 で v が非ゼロ");
    unchanged(a, "coef 0");
    let _ = steer::clear_apply();

    // 空の層範囲 (from == to) も no-op。どの層にも掛からない。
    let st = steer::set_apply(vec![term("A", 1.0)], 2, 2, 1.0, Mode::Project)
        .expect("空の層範囲は no-op として通る");
    let a = st.apply.as_ref().expect("適用がある");
    for il in 0..N_LAYER {
        assert!(!a.covers(il), "空の層範囲が層 {il} に掛かる");
    }
    unchanged(a, "空の層範囲");
    let _ = steer::clear_apply();

    // alpha 0 も no-op で、ベクトル自体は非ゼロ (比較が空回りでないこと)。
    let st = steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, 0.0, Mode::Subtract)
        .expect("alpha 0 は通る");
    assert!(steer::apply_on());
    let a = st.apply.as_ref().expect("適用がある");
    assert!(!a.v.iter().all(|&x| x == 0.0), "alpha 0 で v が全ゼロ");
    unchanged(a, "alpha 0");
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

/// NaN / Inf / 有限でも巨大な倍率は、適用を組む前に `Err`。
#[test]
fn non_finite_and_huge_scales_are_rejected() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, _ivs) = setup("scale");
    record("A", &s, &nonzero_row(&s, 0.5));

    let bad = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        steer::MAX_SCALE * 2.0,
        f32::MAX,
    ];
    for a in bad {
        let e = steer::set_apply(vec![term("A", 1.0)], 0, N_LAYER, a, Mode::Subtract)
            .expect_err(&format!("alpha {a} の適用が通った"));
        assert!(!e.is_empty());
        assert!(steer::apply_status().is_none(), "alpha {a} の拒否後に適用が残った");
        assert!(
            steer::set_rules(vec![RuleSpec {
                terms: vec![term("A", 1.0)],
                from: 0,
                to: N_LAYER,
                alpha: a,
                mode: Mode::Project,
            }])
            .is_err(),
            "規則 alpha {a} が通った"
        );
        assert!(steer::apply_status().is_none());
    }
    for c in bad {
        assert!(
            steer::set_apply(vec![term("A", c)], 0, N_LAYER, 1.0, Mode::Subtract).is_err(),
            "coef {c} の適用が通った"
        );
        assert!(steer::apply_status().is_none());
        assert!(
            steer::set_rules(vec![RuleSpec {
                terms: vec![term("A", c)],
                from: 0,
                to: N_LAYER,
                alpha: 1.0,
                mode: Mode::Subtract,
            }])
            .is_err(),
            "規則 coef {c} が通った"
        );
        assert!(steer::apply_status().is_none());
    }

    // 平均も coef も有限でも、積が f32 の範囲を超えるなら閉じる。
    let mut big = vec![0.5f32; STRIDE];
    big[0] = 1e38;
    record("big", &s, &big);
    assert!(
        steer::set_apply(vec![term("big", 1e30)], 0, N_LAYER, 1.0, Mode::Subtract).is_err(),
        "coef * 平均の桁あふれが通った"
    );
    assert!(steer::apply_status().is_none());

    // 上限の内側は通る (拒否が過剰でないこと)。
    steer::set_apply(vec![term("A", 1e6)], 0, N_LAYER, 1e6, Mode::Subtract)
        .expect("上限内の倍率");
    assert!(steer::apply_status().is_some());
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// 3. off 状態 (ビット一致・記録 0 件)
// ---------------------------------------------------------------------------

/// off 状態: 介入なしの `View` とステアリング無効の入口は残差を 1 ビットも
/// 変えず、記録も 0 件。有効化すると同じ経路が値を変える (分岐が発火する証拠)。
#[test]
fn off_state_is_bit_exact_and_records_nothing() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, s, ivs) = setup("off");

    // 介入: 空の設定は View が不活性で、ホットパス相当の step が無変化。
    let cfg = intervene::snapshot();
    assert!(cfg.is_empty());
    let v = IvView::of(&cfg);
    assert!(!v.is_active());
    assert!(v.resident_safe());
    assert!(v.expert_mask(0).is_none());
    assert!(!v.block_off(0, Block::Moe));
    assert_eq!(v.stream_keep(0, N_HC), 0b11);
    let h0 = residual0();
    assert_eq!(bits(&iv_step(&cfg, &h0)), bits(&h0), "介入 off で残差が変わった");
    assert!(IvView::<'_>::none().expert_mask(0).is_none());

    // ステアリング: 適用なし・記録なし。
    assert!(!steer::apply_on());
    assert!(steer::active().is_none());
    assert!(steer::apply_status().is_none());
    assert!(!steer::rec_on());
    assert!(steer::rec_status().is_none());
    assert_eq!(steer::capture_mode(), steer::CaptureMode::All);
    assert_eq!(bits(&steer_step(&h0)), bits(&h0), "ステアリング off で残差が変わった");

    // 記録 API を全部叩いても 0 件。
    let row = nonzero_row(&s, 0.5);
    steer::acc_host(0, &row);
    steer::acc_host_prefill(0, &row, 0, 1);
    let rows: [&[f32]; 2] = [&row, &row];
    steer::acc_host_rows(0, &rows, true);
    steer::note_dev_tokens(7);
    steer::merge_device();
    assert!(steer::rec_status().is_none(), "off で記録が始まった");
    assert!(steer::snapshots().is_empty(), "off でスナップショットが増えた");
    assert!(steer::flush().is_err(), "off の flush が通った");
    assert!(steer::stop_record().is_err(), "off の stop_record が通った");

    // 有効化: 介入のストリーム落としと expert 無効化が実際に値を変える。
    intervene::set_config(&ivs, vec![(0, 0)], vec![(1, Block::Moe)], vec![(2, 0)])
        .expect("介入を有効化");
    let cfg = intervene::snapshot();
    let stepped = iv_step(&cfg, &h0);
    assert_ne!(bits(&stepped), bits(&h0), "介入を有効にしても値が変わらない");
    // 落としたストリームだけが 0 になっている。
    assert_eq!(&stepped[2 * STRIDE..2 * STRIDE + N_EMBD], &[0.0f32; N_EMBD]);
    assert_eq!(stepped[2 * STRIDE + N_EMBD], h0[2 * STRIDE + N_EMBD]);
    let _ = intervene::clear(&ivs);

    // 有効化: ステアリングが値を変え、記録が 1 件増える。
    record("rec", &s, &row);
    assert_eq!(steer::snapshots().len(), 1, "記録が 1 件でない");
    assert_eq!(steer::snapshots()[0].tokens, 1);
    steer::set_apply(vec![term("rec", 1.0)], 0, N_LAYER, 1.0, Mode::Subtract).expect("適用");
    assert!(steer::apply_on());
    assert!(steer::active().is_some());
    assert_ne!(bits(&steer_step(&h0)), bits(&h0), "適用を有効にしても値が変わらない");
    let _ = steer::clear_apply();
    std::fs::remove_dir_all(&dir).ok();
}
